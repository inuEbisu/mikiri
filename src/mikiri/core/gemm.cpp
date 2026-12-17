#include "mikiri/core/gemm.hpp"

#include <stdexcept>

#if defined(MIKIRI_USE_ACCELERATE)
#include <Availability.h>
#if !defined(ACCELERATE_NEW_LAPACK) && defined(__MAC_13_3) && \
    (!defined(__MAC_OS_X_VERSION_MIN_REQUIRED) || __MAC_OS_X_VERSION_MIN_REQUIRED >= __MAC_13_3)
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <vector>
#elif defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace mikiri {
namespace {

#if defined(MIKIRI_USE_ACCELERATE)
void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    if (M <= 0 || N <= 0) return;
    if (K > 0) {
        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasTrans,
            M,
            N,
            K,
            1.0f,
            A,
            K,
            B,
            K,
            add_to_c ? 1.0f : 0.0f,
            C,
            N
        );
    } else if (!add_to_c) {
        std::memset(C, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float));
    }
    if (bias) {
        for (int32_t m = 0; m < M; ++m) {
            float* row = C + static_cast<size_t>(m) * static_cast<size_t>(N);
            vDSP_vadd(row, 1, bias, 1, row, 1, static_cast<vDSP_Length>(N));
        }
    }
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        gemm_nt_f32_f32_impl(M, N, K, A, nullptr, bias, C, add_to_c);
        return;
    }
    const size_t n_elems = static_cast<size_t>(N) * static_cast<size_t>(K);
    std::vector<float> tmp(n_elems);
    for (size_t i = 0; i < n_elems; ++i) {
        tmp[i] = bf16_to_f32(B[i]);
    }
    gemm_nt_f32_f32_impl(M, N, K, A, tmp.data(), bias, C, add_to_c);
}

#elif defined(__AVX512F__)
inline float hsum_f32x16(__m512 v) {
    return _mm512_reduce_add_ps(v);
}

void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            __m512 s0 = _mm512_setzero_ps();
            __m512 s1 = _mm512_setzero_ps();
            __m512 s2 = _mm512_setzero_ps();
            __m512 s3 = _mm512_setzero_ps();
            int32_t k = 0;
            for (; k + 16 <= K; k += 16) {
                __m512 bv = _mm512_loadu_ps(b + k);
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + k), bv, s0);
                s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a1 + k), bv, s1);
                s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a2 + k), bv, s2);
                s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a3 + k), bv, s3);
            }
            float r0 = hsum_f32x16(s0);
            float r1 = hsum_f32x16(s1);
            float r2 = hsum_f32x16(s2);
            float r3 = hsum_f32x16(s3);
            for (; k < K; ++k) {
                float bv = b[k];
                r0 += a0[k] * bv;
                r1 += a1[k] * bv;
                r2 += a2[k] * bv;
                r3 += a3[k] * bv;
            }
            float bv_bias = bias ? bias[n] : 0.0f;
            if (add_to_c) {
                c0[n] += r0 + bv_bias;
                c1[n] += r1 + bv_bias;
                c2[n] += r2 + bv_bias;
                c3[n] += r3 + bv_bias;
            } else {
                c0[n] = r0 + bv_bias;
                c1[n] = r1 + bv_bias;
                c2[n] = r2 + bv_bias;
                c3[n] = r3 + bv_bias;
            }
        }
    }
    for (; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            __m512 s0 = _mm512_setzero_ps();
            int32_t k = 0;
            for (; k + 16 <= K; k += 16) {
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + k), _mm512_loadu_ps(b + k), s0);
            }
            float r0 = hsum_f32x16(s0);
            for (; k < K; ++k) r0 += a0[k] * b[k];
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r0 + bv_bias) : (r0 + bv_bias);
        }
    }
}

// Each register holds the same 16 partial sums as a single dot product.
// Reuse each activation across Columns and each widened weight across Rows.
template<int Rows, int Columns>
inline void bf16_tile(
    int32_t N, int32_t K, const float* A, const uint16_t* B,
    const float* bias, float* C, bool add_to_c
) {
    __m512 sums[Rows][Columns] = {};
    int32_t k = 0;
    for (; k + 16 <= K; k += 16) {
        __m512 x[Rows];
        for (int i = 0; i < Rows; ++i) x[i] = _mm512_loadu_ps(A + static_cast<size_t>(i) * K + k);
        for (int j = 0; j < Columns; ++j) {
            const __m256i bits = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(B + static_cast<size_t>(j) * K + k));
            const __m512 w = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16));
            for (int i = 0; i < Rows; ++i) sums[i][j] = _mm512_fmadd_ps(x[i], w, sums[i][j]);
        }
    }
    // Unroll both reductions to keep the accumulators in registers on GCC.
    float dots[Rows][Columns];
#pragma GCC unroll 4
    for (int i = 0; i < Rows; ++i) {
#pragma GCC unroll 4
        for (int j = 0; j < Columns; ++j) dots[i][j] = hsum_f32x16(sums[i][j]);
    }
    for (; k < K; ++k) {
        for (int j = 0; j < Columns; ++j) {
            const float w = bf16_to_f32(B[static_cast<size_t>(j) * K + k]);
            for (int i = 0; i < Rows; ++i) dots[i][j] += A[static_cast<size_t>(i) * K + k] * w;
        }
    }
    for (int i = 0; i < Rows; ++i) {
        for (int j = 0; j < Columns; ++j) {
            const float dot = dots[i][j];
            const float offset = bias ? bias[j] : 0.0f;
            float& out = C[static_cast<size_t>(i) * N + j];
            // Preserve the order of residual and bias in the original four-row and tail kernels.
            if (!add_to_c) out = dot + offset;
            else if constexpr (Rows == 4) out += dot + offset;
            else out = out + dot + offset;
        }
    }
}

template<int Rows>
void bf16_rows(
    int32_t N, int32_t K, const float* A, const uint16_t* B,
    const float* bias, float* C, bool add_to_c
) {
    constexpr int columns = 4;
    int32_t n = 0;
    for (; n + columns <= N; n += columns) {
        bf16_tile<Rows, columns>(N, K, A, B + static_cast<size_t>(n) * K, bias ? bias + n : nullptr, C + n, add_to_c);
    }
    for (; n < N; ++n) {
        bf16_tile<Rows, 1>(N, K, A, B + static_cast<size_t>(n) * K, bias ? bias + n : nullptr, C + n, add_to_c);
    }
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    for (; M >= 4; M -= 4) {
        bf16_rows<4>(N, K, A, B, bias, C, add_to_c);
        A += 4 * static_cast<size_t>(K);
        C += 4 * static_cast<size_t>(N);
    }
    switch (M) {
        case 3: bf16_rows<3>(N, K, A, B, bias, C, add_to_c); break;
        case 2: bf16_rows<2>(N, K, A, B, bias, C, add_to_c); break;
        case 1: bf16_rows<1>(N, K, A, B, bias, C, add_to_c); break;
    }
}

#elif defined(__AVX2__) && defined(__FMA__)
inline float hsum_f32x8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    return _mm_cvtss_f32(_mm_add_ss(s, shuf));
}

void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            __m256 s0 = _mm256_setzero_ps();
            __m256 s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps();
            __m256 s3 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                __m256 bv = _mm256_loadu_ps(b + k);
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), bv, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), bv, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), bv, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), bv, s3);
            }
            float r0 = hsum_f32x8(s0);
            float r1 = hsum_f32x8(s1);
            float r2 = hsum_f32x8(s2);
            float r3 = hsum_f32x8(s3);
            for (; k < K; ++k) {
                float bv = b[k];
                r0 += a0[k] * bv;
                r1 += a1[k] * bv;
                r2 += a2[k] * bv;
                r3 += a3[k] * bv;
            }
            float bv_bias = bias ? bias[n] : 0.0f;
            if (add_to_c) {
                c0[n] += r0 + bv_bias;
                c1[n] += r1 + bv_bias;
                c2[n] += r2 + bv_bias;
                c3[n] += r3 + bv_bias;
            } else {
                c0[n] = r0 + bv_bias;
                c1[n] = r1 + bv_bias;
                c2[n] = r2 + bv_bias;
                c3[n] = r3 + bv_bias;
            }
        }
    }
    for (; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            __m256 s0 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), _mm256_loadu_ps(b + k), s0);
            }
            float r0 = hsum_f32x8(s0);
            for (; k < K; ++k) r0 += a0[k] * b[k];
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r0 + bv_bias) : (r0 + bv_bias);
        }
    }
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;
        for (int32_t n = 0; n < N; ++n) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            __m256 s0 = _mm256_setzero_ps();
            __m256 s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps();
            __m256 s3 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + k));
                __m256 bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16));
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), bv, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), bv, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), bv, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), bv, s3);
            }
            float r0 = hsum_f32x8(s0);
            float r1 = hsum_f32x8(s1);
            float r2 = hsum_f32x8(s2);
            float r3 = hsum_f32x8(s3);
            for (; k < K; ++k) {
                float bv = bf16_to_f32(b[k]);
                r0 += a0[k] * bv;
                r1 += a1[k] * bv;
                r2 += a2[k] * bv;
                r3 += a3[k] * bv;
            }
            float bv_bias = bias ? bias[n] : 0.0f;
            if (add_to_c) {
                c0[n] += r0 + bv_bias;
                c1[n] += r1 + bv_bias;
                c2[n] += r2 + bv_bias;
                c3[n] += r3 + bv_bias;
            } else {
                c0[n] = r0 + bv_bias;
                c1[n] = r1 + bv_bias;
                c2[n] = r2 + bv_bias;
                c3[n] = r3 + bv_bias;
            }
        }
    }
    for (; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            __m256 s0 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + k));
                __m256 bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16));
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), bv, s0);
            }
            float r0 = hsum_f32x8(s0);
            for (; k < K; ++k) r0 += a0[k] * bf16_to_f32(b[k]);
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r0 + bv_bias) : (r0 + bv_bias);
        }
    }
}

#elif defined(__wasm_simd128__)
inline float hsum_f32x4(v128_t v) {
    return wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1) +
           wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3);
}

void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    for (int32_t m = 0; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            v128_t s = wasm_f32x4_splat(0.0f);
            int32_t k = 0;
            for (; k + 4 <= K; k += 4) {
                s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(a0 + k), wasm_v128_load(b + k)));
            }
            float r = hsum_f32x4(s);
            for (; k < K; ++k) r += a0[k] * b[k];
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r + bv_bias) : (r + bv_bias);
        }
    }
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    for (int32_t m = 0; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            v128_t s = wasm_f32x4_splat(0.0f);
            int32_t k = 0;
            for (; k + 8 <= K; k += 8) {
                v128_t u16 = wasm_v128_load(b + k);
                v128_t lo = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(u16), 16);
                v128_t hi = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(u16), 16);
                s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(a0 + k), lo));
                s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(a0 + k + 4), hi));
            }
            float r = hsum_f32x4(s);
            for (; k < K; ++k) r += a0[k] * bf16_to_f32(b[k]);
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r + bv_bias) : (r + bv_bias);
        }
    }
}

#else
void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                float bv = b[k];
                r0 += a0[k] * bv;
                r1 += a1[k] * bv;
                r2 += a2[k] * bv;
                r3 += a3[k] * bv;
            }
            float bv_bias = bias ? bias[n] : 0.0f;
            if (add_to_c) {
                c0[n] += r0 + bv_bias;
                c1[n] += r1 + bv_bias;
                c2[n] += r2 + bv_bias;
                c3[n] += r3 + bv_bias;
            } else {
                c0[n] = r0 + bv_bias;
                c1[n] = r1 + bv_bias;
                c2[n] = r2 + bv_bias;
                c3[n] = r3 + bv_bias;
            }
        }
    }
    for (; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* b = B + static_cast<size_t>(n) * K;
            float r0 = 0.0f;
            for (int32_t k = 0; k < K; ++k) r0 += a0[k] * b[k];
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r0 + bv_bias) : (r0 + bv_bias);
        }
    }
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    int32_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;
        for (int32_t n = 0; n < N; ++n) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                float bv = bf16_to_f32(b[k]);
                r0 += a0[k] * bv;
                r1 += a1[k] * bv;
                r2 += a2[k] * bv;
                r3 += a3[k] * bv;
            }
            float bv_bias = bias ? bias[n] : 0.0f;
            if (add_to_c) {
                c0[n] += r0 + bv_bias;
                c1[n] += r1 + bv_bias;
                c2[n] += r2 + bv_bias;
                c3[n] += r3 + bv_bias;
            } else {
                c0[n] = r0 + bv_bias;
                c1[n] = r1 + bv_bias;
                c2[n] = r2 + bv_bias;
                c3[n] = r3 + bv_bias;
            }
        }
    }
    for (; m < M; ++m) {
        const float* a0 = A + static_cast<size_t>(m) * K;
        float* c0 = C + static_cast<size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const uint16_t* b = B + static_cast<size_t>(n) * K;
            float r0 = 0.0f;
            for (int32_t k = 0; k < K; ++k) r0 += a0[k] * bf16_to_f32(b[k]);
            float bv_bias = bias ? bias[n] : 0.0f;
            c0[n] = add_to_c ? (c0[n] + r0 + bv_bias) : (r0 + bv_bias);
        }
    }
}
#endif

}  // namespace

#ifndef MIKIRI_GEMM
#define MIKIRI_GEMM linear_f32
#endif

void MIKIRI_GEMM(
    int32_t M, int32_t N, int32_t K,
    const float* A, const TensorView& B, const float* bias, float* C, bool add_to_c
) {
    if (B.shape.size() != 2 || B.shape[0] != N || B.shape[1] != K) {
        throw std::runtime_error("mikiri: linear_f32 weight shape mismatch");
    }
    if (B.dtype == DType::BF16) {
#if defined(MIKIRI_USE_ACCELERATE)
        if (B.f32_unpacked != nullptr) {
            gemm_nt_f32_f32_impl(M, N, K, A, B.f32_unpacked, bias, C, add_to_c);
        } else {
            gemm_nt_f32_bf16_impl(M, N, K, A, B.bf16(), bias, C, add_to_c);
        }
#else
        gemm_nt_f32_bf16_impl(M, N, K, A, B.bf16(), bias, C, add_to_c);
#endif
    } else if (B.dtype == DType::F32) {
        gemm_nt_f32_f32_impl(M, N, K, A, B.f32(), bias, C, add_to_c);
    } else {
        throw std::runtime_error("mikiri: unsupported weight dtype in linear_f32");
    }
}

}  // namespace mikiri
