"""Native BF16/FP32 Triton CUDA kernels and exact PyTorch references for Mikiri.

Provides five fused kernels with mathematically equivalent PyTorch CPU/MPS/CUDA
fallbacks parameterized by manifest geometry (supporting both `riichi-4p-2612`
with `K=39, slots=72`, `riichi-3p-2612` with `K=31, slots=60`, and smaller
synthetic test manifests):

1. `build_frame_pos`:
   Zero-sync GPU construction of ragged `frame_pos: [N_frames]` from
   `(base_pos, cu_seqlens)`.
2. `fused_embed_cells`:
   Fused int16 cell embedding sum + key embedding + FP32 entry alpha RoPE.
3. `fused_spatial_qknorm_attn`:
   Fused per-head FP32 spatial QK-Norm + full `K`-key MHA in a single SRAM pass,
   registered as `mikiri_gpu_batch::spatial_qknorm_attn` for
   `torch.compile(fullgraph=True)` and CUDA Graph capture.
4. `fused_temporal_qknorm_rope`:
   Fused per-head FP32 temporal QK-Norm + temporal RoPE + optional BF16 KV
   rounding directly from packed `qkv`, returning `v` as a zero-copy view in
   native BF16 mode.
5. `paged_multiframe_temporal_attn`:
   Ragged multi-frame causal sliding-window paged ring-KV GQA attention with
   zero `index_select` KV copies, exact per-seat `base_pos`, exact ring
   wraparound, and single-CTA Phase 1 (past ring reads) -> Phase 2 (in-chunk
   causal reads) -> Phase 3 (ring commit) ordering.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

LOG2E = 1.4426950408889634


def _is_power_of_2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _next_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


# =============================================================================
# 1. Ragged Frame Position Builder (Zero-Sync GPU)
# =============================================================================

if HAS_TRITON:

    @triton.jit
    def _build_frame_pos_kernel(
        BasePos_ptr,
        CuSeqlens_ptr,
        FramePos_ptr,
        BLOCK_M: tl.constexpr,
    ):
        seat_i = tl.program_id(0)
        f_start = tl.load(CuSeqlens_ptr + seat_i)
        f_end = tl.load(CuSeqlens_ptr + seat_i + 1)
        M_i = f_end - f_start
        if M_i <= 0:
            return
        b_pos = tl.load(BasePos_ptr + seat_i)
        offs_base = tl.arange(0, BLOCK_M)
        for m_start in range(0, M_i, BLOCK_M):
            m_offs = m_start + offs_base
            mask = m_offs < M_i
            dst = (f_start + m_offs).to(tl.int64)
            tl.store(FramePos_ptr + dst, b_pos + m_offs, mask=mask)


def build_frame_pos_ref(
    base_pos: torch.Tensor,
    cu_seqlens: torch.Tensor,
    n_frames: int,
) -> torch.Tensor:
    """Exact PyTorch reference for building ragged `frame_pos` `[N_frames]` int32."""
    dev = base_pos.device
    if n_frames == 0:
        return torch.empty((0,), dtype=torch.int32, device=dev)
    S = base_pos.shape[0]
    cu_i64 = cu_seqlens.to(torch.long)
    seg_lens = cu_i64[1:] - cu_i64[:-1]
    seat_of_frame = torch.repeat_interleave(
        torch.arange(S, device=dev, dtype=torch.long),
        seg_lens,
        output_size=n_frames,
    )
    frame_idx = torch.arange(n_frames, device=dev, dtype=torch.long)
    return (base_pos.to(torch.long)[seat_of_frame] + (frame_idx - cu_i64[seat_of_frame])).to(torch.int32)


def build_frame_pos_triton(
    base_pos: torch.Tensor,
    cu_seqlens: torch.Tensor,
    n_frames: int,
) -> torch.Tensor:
    """Zero-sync Triton builder for ragged `frame_pos` `[N_frames]` int32."""
    assert HAS_TRITON and base_pos.is_cuda
    dev = base_pos.device
    if n_frames == 0:
        return torch.empty((0,), dtype=torch.int32, device=dev)
    S = base_pos.shape[0]
    bp = base_pos.contiguous().to(torch.int32)
    cu = cu_seqlens.contiguous().to(torch.int32)
    out = torch.empty((n_frames,), dtype=torch.int32, device=dev)
    _build_frame_pos_kernel[(S,)](bp, cu, out, BLOCK_M=32, num_warps=1)
    return out


def build_frame_pos(
    base_pos: torch.Tensor,
    cu_seqlens: torch.Tensor,
    n_frames: int,
    use_triton: bool = True,
) -> torch.Tensor:
    """Build per-frame logical positions from `(base_pos, cu_seqlens)`."""
    if use_triton and HAS_TRITON and base_pos.is_cuda:
        return build_frame_pos_triton(base_pos, cu_seqlens, n_frames)
    return build_frame_pos_ref(base_pos, cu_seqlens, n_frames)


# =============================================================================
# 2. Fused Cell Embedding + Key Embedding + Entry Alpha RoPE
# =============================================================================

if HAS_TRITON:

    @triton.jit
    def _fused_embed_cells_kernel(
        Cells_ptr,      # [N_frames, K, SLOTS] int16/int32
        EmbedCell_ptr,  # [cell_vocab, D] fp32
        EmbedKey_ptr,   # [K, D] fp32
        Cos_ptr,        # [D // 2] fp32
        Sin_ptr,        # [D // 2] fp32
        Out_ptr,        # [N_frames, K, D] bf16 or fp32
        stride_cf,
        stride_ck,
        stride_of,
        stride_ok,
        n_slots,        # runtime int32 (72 for 4P, 60 for 3P, etc.)
        D_MODEL: tl.constexpr,
        HALF_D: tl.constexpr,
        IS_BF16: tl.constexpr,
    ):
        f_idx = tl.program_id(0).to(tl.int64)
        k_idx = tl.program_id(1).to(tl.int64)
        d_offs = tl.arange(0, HALF_D)

        # Start from key embedding (FP32 accumulation matching runtime.cpp)
        key_base = EmbedKey_ptr + k_idx * D_MODEL
        acc_a = tl.load(key_base + d_offs)
        acc_b = tl.load(key_base + HALF_D + d_offs)

        # Sum non-empty cell slots (uniform scalar branch across CTA -> 0 divergence)
        cells_row = Cells_ptr + f_idx * stride_cf + k_idx * stride_ck
        for s in range(0, n_slots):
            cid = tl.load(cells_row + s).to(tl.int32)
            if cid >= 0:
                c_base = EmbedCell_ptr + cid.to(tl.int64) * D_MODEL
                acc_a = acc_a + tl.load(c_base + d_offs)
                acc_b = acc_b + tl.load(c_base + HALF_D + d_offs)

        # Apply fixed entry alpha half-split RoPE in FP32
        cos_v = tl.load(Cos_ptr + d_offs)
        sin_v = tl.load(Sin_ptr + d_offs)
        out_a = acc_a * cos_v - acc_b * sin_v
        out_b = acc_b * cos_v + acc_a * sin_v

        if IS_BF16:
            out_a = out_a.to(tl.bfloat16)
            out_b = out_b.to(tl.bfloat16)

        out_row = Out_ptr + f_idx * stride_of + k_idx * stride_ok
        tl.store(out_row + d_offs, out_a)
        tl.store(out_row + HALF_D + d_offs, out_b)


def _can_use_embed_triton(embed_key: torch.Tensor, out_dtype: torch.dtype) -> bool:
    if not (HAS_TRITON and embed_key.is_cuda):
        return False
    if out_dtype not in (torch.bfloat16, torch.float32):
        return False
    D = int(embed_key.shape[1])
    return D >= 32 and D % 2 == 0 and _is_power_of_2(D // 2)


def fused_embed_cells_ref(
    cells: torch.Tensor,
    embed_cell_shifted: torch.Tensor,
    embed_key: torch.Tensor,
    entry_cos: torch.Tensor,
    entry_sin: torch.Tensor,
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact PyTorch reference for cell + key embedding + entry alpha RoPE.

    `embed_cell_shifted` has shape `[cell_vocab + 1, D]` where row 0 is zeros
    and rows `1..cell_vocab` hold `actor.embed.cell`. This maps `-1 -> 0` via
    `(cells + 1).clamp_min(0)` with no branching.
    """
    dev = embed_key.device
    N_frames, K, SLOTS = cells.shape
    D = embed_key.shape[1]
    if N_frames == 0:
        if out is not None:
            return out
        return torch.empty((0, K, D), dtype=out_dtype, device=dev)

    idx = cells.to(dev, dtype=torch.int32, non_blocking=(dev.type == "cuda")) + 1
    idx = idx.clamp_min(0).to(torch.long)

    if dev.type in ("cuda", "cpu"):
        x = (
            F.embedding_bag(
                idx.reshape(-1, SLOTS),
                embed_cell_shifted,
                mode="sum",
                padding_idx=0,
            ).view(N_frames, K, D)
            + embed_key.unsqueeze(0)
        )
    else:
        # MPS path (embed_cell_shifted[0] == 0)
        x = embed_cell_shifted[idx].sum(dim=2) + embed_key.unsqueeze(0)

    half = D // 2
    a = x[..., :half]
    b = x[..., half:]
    rot = torch.cat([a * entry_cos - b * entry_sin, b * entry_cos + a * entry_sin], dim=-1).to(out_dtype)
    if out is not None:
        out.copy_(rot)
        return out
    return rot


def fused_embed_cells_triton(
    cells: torch.Tensor,
    embed_cell: torch.Tensor,
    embed_key: torch.Tensor,
    entry_cos: torch.Tensor,
    entry_sin: torch.Tensor,
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Triton int16 cell embedding + key add + FP32 entry RoPE."""
    assert HAS_TRITON and embed_key.is_cuda
    dev = embed_key.device
    N_frames, K, SLOTS = cells.shape
    D = int(embed_key.shape[1])
    if out is None:
        out = torch.empty((N_frames, K, D), dtype=out_dtype, device=dev)
    if N_frames == 0:
        return out

    # Keep cells in compact int16/int32 on GPU (4x smaller transfer than int64)
    c_dev = (
        cells
        if (cells.device == dev and cells.dtype in (torch.int16, torch.int32))
        else cells.to(dev, dtype=torch.int16, non_blocking=True)
    )
    if c_dev.stride(-1) != 1:
        c_dev = c_dev.contiguous()

    embed_cell = embed_cell.contiguous()
    embed_key = embed_key.contiguous()
    entry_cos = entry_cos.contiguous()
    entry_sin = entry_sin.contiguous()

    is_bf16 = out_dtype == torch.bfloat16
    assert out_dtype in (torch.bfloat16, torch.float32), f"Unsupported out_dtype: {out_dtype}"
    assert D % 2 == 0 and _is_power_of_2(D // 2), f"D/2 must be a power of 2, got {D // 2}"

    _fused_embed_cells_kernel[(N_frames, K)](
        c_dev,
        embed_cell,
        embed_key,
        entry_cos,
        entry_sin,
        out,
        c_dev.stride(0),
        c_dev.stride(1),
        out.stride(0),
        out.stride(1),
        SLOTS,
        D_MODEL=D,
        HALF_D=D // 2,
        IS_BF16=is_bf16,
        num_warps=4,
    )
    return out


def fused_embed_cells(
    cells: torch.Tensor,
    embed_cell_shifted: torch.Tensor,
    embed_key: torch.Tensor,
    entry_cos: torch.Tensor,
    entry_sin: torch.Tensor,
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Embed cell tokens + key embeddings + entry alpha RoPE."""
    if use_triton and _can_use_embed_triton(embed_key, out_dtype):
        # embed_cell_shifted[1:] is a zero-copy contiguous view of actor.embed.cell
        return fused_embed_cells_triton(
            cells, embed_cell_shifted[1:], embed_key, entry_cos, entry_sin, out_dtype, out=out
        )
    return fused_embed_cells_ref(
        cells, embed_cell_shifted, embed_key, entry_cos, entry_sin, out_dtype, out=out
    )


# =============================================================================
# 3. Fused Spatial QK-Norm + MHA + Custom Op for torch.compile
# =============================================================================

if HAS_TRITON:

    @triton.jit
    def _fused_spatial_qknorm_attn_kernel(
        QKV_ptr,        # [N, K, 3 * SDIM] bf16 or fp32
        QN_ptr,         # [HD] fp32
        KN_ptr,         # [HD] fp32
        Out_ptr,        # [N, K, SDIM] bf16 or fp32
        stride_qkv_f,
        stride_qkv_k,
        stride_out_f,
        stride_out_k,
        eps,
        qk_scale,       # (1 / sqrt(HD)) * LOG2E
        K_KEYS: tl.constexpr,    # e.g. 39 (4P) or 31 (3P)
        K_PAD: tl.constexpr,     # next_pow2(K_KEYS), >= 16 (64 for 4P, 32 for 3P)
        HEAD_DIM: tl.constexpr,  # >= 16, power of 2 (e.g. 64)
        SDIM: tl.constexpr,      # heads * HEAD_DIM
        IS_BF16: tl.constexpr,
    ):
        f_idx = tl.program_id(0).to(tl.int64)
        h_idx = tl.program_id(1).to(tl.int64)

        k_offs = tl.arange(0, K_PAD)
        d_offs = tl.arange(0, HEAD_DIM)
        k_mask = k_offs < K_KEYS

        qkv_frame = QKV_ptr + f_idx * stride_qkv_f
        row_offs = k_offs[:, None].to(tl.int64) * stride_qkv_k
        h_off = h_idx * HEAD_DIM

        # Load per-head FP32 RMSNorm gains
        qn = tl.load(QN_ptr + d_offs)
        kn = tl.load(KN_ptr + d_offs)

        # Load Q [K_PAD, HD], apply FP32 RMSNorm + gain
        q_ptrs = qkv_frame + row_offs + h_off + d_offs[None, :]
        q_f = tl.load(q_ptrs, mask=k_mask[:, None], other=0.0).to(tl.float32)
        q_inv = tl.math.rsqrt(tl.sum(q_f * q_f, axis=1) * (1.0 / HEAD_DIM) + eps)
        q_f = (q_f * q_inv[:, None]) * qn[None, :]

        # Load K [K_PAD, HD], apply FP32 RMSNorm + gain
        k_ptrs = qkv_frame + row_offs + SDIM + h_off + d_offs[None, :]
        k_f = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0).to(tl.float32)
        k_inv = tl.math.rsqrt(tl.sum(k_f * k_f, axis=1) * (1.0 / HEAD_DIM) + eps)
        k_f = (k_f * k_inv[:, None]) * kn[None, :]

        # Q @ K^T -> [K_PAD, K_PAD] FP32
        if IS_BF16:
            qk = tl.dot(q_f.to(tl.bfloat16), tl.trans(k_f.to(tl.bfloat16))) * qk_scale
        else:
            qk = tl.dot(q_f, tl.trans(k_f), input_precision="ieee") * qk_scale

        # Exact single-pass softmax over valid K_KEYS columns
        qk = tl.where(k_mask[None, :], qk, float("-inf"))
        row_max = tl.max(qk, axis=1)
        p = tl.math.exp2(qk - row_max[:, None])
        p = p / tl.sum(p, axis=1)[:, None]

        # Load V [K_PAD, HD] and compute P @ V -> [K_PAD, HD]
        v_ptrs = qkv_frame + row_offs + (2 * SDIM) + h_off + d_offs[None, :]
        v_t = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)
        if IS_BF16:
            out_t = tl.dot(p.to(tl.bfloat16), v_t).to(tl.bfloat16)
        else:
            out_t = tl.dot(p, v_t.to(tl.float32), input_precision="ieee")

        # Store directly to contiguous [N, K, SDIM] layout (zero transpose)
        out_ptrs = (
            Out_ptr
            + f_idx * stride_out_f
            + k_offs[:, None].to(tl.int64) * stride_out_k
            + h_off
            + d_offs[None, :]
        )
        tl.store(out_ptrs, out_t, mask=k_mask[:, None])


def _can_use_spatial_triton(qkv: torch.Tensor, heads: int) -> bool:
    if not (HAS_TRITON and qkv.is_cuda):
        return False
    if qkv.dtype not in (torch.bfloat16, torch.float32):
        return False
    three_sdim = int(qkv.shape[2])
    if three_sdim % 3 != 0:
        return False
    sdim = three_sdim // 3
    if heads <= 0 or sdim % heads != 0:
        return False
    hd = sdim // heads
    return hd >= 16 and _is_power_of_2(hd)


def fused_spatial_qknorm_attn_ref(
    qkv: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    eps: float,
    heads: int,
) -> torch.Tensor:
    """Exact PyTorch reference for Spatial QK-Norm + MHA."""
    N, K, three_sdim = qkv.shape
    sdim = three_sdim // 3
    hd = sdim // heads
    if N == 0:
        return torch.empty((0, K, sdim), dtype=qkv.dtype, device=qkv.device)
    q, k, v = qkv.split(sdim, dim=-1)
    qf = q.reshape(N, K, heads, hd).float()
    q = (qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps) * q_norm.float()).to(qkv.dtype).transpose(1, 2)
    kf = k.reshape(N, K, heads, hd).float()
    k = (kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps) * k_norm.float()).to(qkv.dtype).transpose(1, 2)
    v = v.reshape(N, K, heads, hd).transpose(1, 2)
    attn = F.scaled_dot_product_attention(q, k, v)
    return attn.transpose(1, 2).contiguous().view(N, K, sdim)


def fused_spatial_qknorm_attn_triton(
    qkv: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    eps: float,
    heads: int,
) -> torch.Tensor:
    """Fused Triton Spatial QK-Norm + MHA (1 kernel, zero Q/K/V materialization)."""
    assert HAS_TRITON and qkv.is_cuda
    N, K, three_sdim = qkv.shape
    sdim = three_sdim // 3
    hd = sdim // heads
    out = torch.empty((N, K, sdim), dtype=qkv.dtype, device=qkv.device)
    if N == 0:
        return out
    if qkv.stride(-1) != 1:
        qkv = qkv.contiguous()
    q_norm = q_norm.contiguous()
    k_norm = k_norm.contiguous()
    k_pad = max(16, _next_power_of_2(K))
    is_bf16 = qkv.dtype == torch.bfloat16
    assert qkv.dtype in (torch.bfloat16, torch.float32)
    assert hd >= 16 and _is_power_of_2(hd), f"Spatial Triton kernel requires pow2 head_dim >= 16, got {hd}"
    qk_scale = (1.0 / math.sqrt(hd)) * LOG2E
    _fused_spatial_qknorm_attn_kernel[(N, heads)](
        qkv,
        q_norm,
        k_norm,
        out,
        qkv.stride(0),
        qkv.stride(1),
        out.stride(0),
        out.stride(1),
        float(eps),
        qk_scale,
        K_KEYS=K,
        K_PAD=k_pad,
        HEAD_DIM=hd,
        SDIM=sdim,
        IS_BF16=is_bf16,
        num_warps=4,
        num_stages=2,
    )
    return out


# Register pure custom op so torch.compile(fullgraph=True) and CUDAGraphs capture it cleanly.
@torch.library.custom_op("mikiri_gpu_batch::spatial_qknorm_attn", mutates_args=())
def _spatial_qknorm_attn_op(
    qkv: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    eps: float,
    heads: int,
) -> torch.Tensor:
    if _can_use_spatial_triton(qkv, heads):
        return fused_spatial_qknorm_attn_triton(qkv, q_norm, k_norm, eps, heads)
    return fused_spatial_qknorm_attn_ref(qkv, q_norm, k_norm, eps, heads)


@_spatial_qknorm_attn_op.register_fake
def _(
    qkv: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    eps: float,
    heads: int,
) -> torch.Tensor:
    hd = q_norm.shape[0]
    return torch.empty((qkv.shape[0], qkv.shape[1], heads * hd), dtype=qkv.dtype, device=qkv.device)


def fused_spatial_qknorm_attn(
    qkv: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    eps: float,
    heads: int,
    use_triton: bool = True,
) -> torch.Tensor:
    """Apply per-head FP32 spatial QK-Norm and full K-key MHA."""
    if use_triton and _can_use_spatial_triton(qkv, heads):
        return _spatial_qknorm_attn_op(qkv, q_norm, k_norm, eps, heads)
    return fused_spatial_qknorm_attn_ref(qkv, q_norm, k_norm, eps, heads)


# =============================================================================
# 4. Fused Temporal QK-Norm + RoPE (+ Optional BF16 KV Rounding)
# =============================================================================

if HAS_TRITON:

    @triton.jit
    def _fused_temporal_qknorm_rope_kernel(
        QKV_ptr,        # [N_frames, K, q_dim + 2 * kv_dim] bf16 or fp32
        QN_ptr,         # [HEAD_DIM] fp32
        KN_ptr,         # [HEAD_DIM] fp32
        FramePos_ptr,   # [N_frames] int32
        InvFreq_ptr,    # [HALF_HD] fp32
        Q_out_ptr,      # [N_frames, K, t_kv, t_group, HEAD_DIM] (flat q_dim)
        K_out_ptr,      # [N_frames, K, t_kv, HEAD_DIM] (flat kv_dim)
        stride_qkv_f,
        stride_qkv_k,
        stride_qo_f,
        stride_qo_k,
        stride_ko_f,
        stride_ko_k,
        eps,
        T_HEADS: tl.constexpr,
        H_PAD: tl.constexpr,            # max(2, next_pow2(T_HEADS))
        T_KV: tl.constexpr,
        KV_PAD: tl.constexpr,           # max(2, next_pow2(T_KV))
        HEAD_DIM: tl.constexpr,
        HALF_HD: tl.constexpr,
        Q_DIM: tl.constexpr,
        OUT_IS_BF16: tl.constexpr,      # True in native BF16 compute/KV mode
        ROUND_KV_BF16: tl.constexpr,    # True when OUT_IS_BF16=False and kv_quant_bf16=True
    ):
        f_idx = tl.program_id(0).to(tl.int64)
        k_idx = tl.program_id(1).to(tl.int64)

        pos_f = tl.load(FramePos_ptr + f_idx).to(tl.float32)
        half_offs = tl.arange(0, HALF_HD)
        inv_f = tl.load(InvFreq_ptr + half_offs)
        ang = pos_f * inv_f
        cos_v = tl.cos(ang)
        sin_v = tl.sin(ang)

        qn_a = tl.load(QN_ptr + half_offs)
        qn_b = tl.load(QN_ptr + HALF_HD + half_offs)
        kn_a = tl.load(KN_ptr + half_offs)
        kn_b = tl.load(KN_ptr + HALF_HD + half_offs)

        qkv_row = QKV_ptr + f_idx * stride_qkv_f + k_idx * stride_qkv_k

        # --- Vectorized Q heads [H_PAD, HALF_HD] (masked to T_HEADS) ---
        qh_offs = tl.arange(0, H_PAD)
        qh_mask = qh_offs < T_HEADS
        q_off = qh_offs[:, None] * HEAD_DIM + half_offs[None, :]
        qa = tl.load(qkv_row + q_off, mask=qh_mask[:, None], other=0.0).to(tl.float32)
        qb = tl.load(qkv_row + q_off + HALF_HD, mask=qh_mask[:, None], other=0.0).to(tl.float32)

        q_ss = tl.sum(qa * qa + qb * qb, axis=1)
        q_inv = tl.math.rsqrt(q_ss * (1.0 / HEAD_DIM) + eps)
        qa = (qa * q_inv[:, None]) * qn_a[None, :]
        qb = (qb * q_inv[:, None]) * qn_b[None, :]

        qo_a = qa * cos_v[None, :] - qb * sin_v[None, :]
        qo_b = qb * cos_v[None, :] + qa * sin_v[None, :]
        if OUT_IS_BF16:
            qo_a = qo_a.to(tl.bfloat16)
            qo_b = qo_b.to(tl.bfloat16)

        q_out_row = Q_out_ptr + f_idx * stride_qo_f + k_idx * stride_qo_k
        tl.store(q_out_row + q_off, qo_a, mask=qh_mask[:, None])
        tl.store(q_out_row + q_off + HALF_HD, qo_b, mask=qh_mask[:, None])

        # --- Vectorized K heads [KV_PAD, HALF_HD] (masked to T_KV) ---
        kh_offs = tl.arange(0, KV_PAD)
        kh_mask = kh_offs < T_KV
        k_off = kh_offs[:, None] * HEAD_DIM + half_offs[None, :]
        ka = tl.load(qkv_row + Q_DIM + k_off, mask=kh_mask[:, None], other=0.0).to(tl.float32)
        kb = tl.load(qkv_row + Q_DIM + k_off + HALF_HD, mask=kh_mask[:, None], other=0.0).to(tl.float32)

        k_ss = tl.sum(ka * ka + kb * kb, axis=1)
        k_inv = tl.math.rsqrt(k_ss * (1.0 / HEAD_DIM) + eps)
        ka = (ka * k_inv[:, None]) * kn_a[None, :]
        kb = (kb * k_inv[:, None]) * kn_b[None, :]

        ko_a = ka * cos_v[None, :] - kb * sin_v[None, :]
        ko_b = kb * cos_v[None, :] + ka * sin_v[None, :]
        if OUT_IS_BF16:
            ko_a = ko_a.to(tl.bfloat16)
            ko_b = ko_b.to(tl.bfloat16)
        elif ROUND_KV_BF16:
            ko_a = ko_a.to(tl.bfloat16).to(tl.float32)
            ko_b = ko_b.to(tl.bfloat16).to(tl.float32)

        k_out_row = K_out_ptr + f_idx * stride_ko_f + k_idx * stride_ko_k
        tl.store(k_out_row + k_off, ko_a, mask=kh_mask[:, None])
        tl.store(k_out_row + k_off + HALF_HD, ko_b, mask=kh_mask[:, None])


def _can_use_temporal_qknorm_triton(
    qkv: torch.Tensor,
    t_heads: int,
    t_kv: int,
    t_hd: int,
    kv_dtype: torch.dtype,
) -> bool:
    if not (HAS_TRITON and qkv.is_cuda):
        return False
    if qkv.dtype not in (torch.bfloat16, torch.float32):
        return False
    if kv_dtype not in (torch.bfloat16, torch.float32):
        return False
    if t_heads <= 0 or t_kv <= 0 or t_heads % t_kv != 0:
        return False
    return t_hd >= 16 and t_hd % 2 == 0 and _is_power_of_2(t_hd // 2)


def fused_temporal_qknorm_rope_ref(
    qkv: torch.Tensor,
    t_q_norm: torch.Tensor,
    t_k_norm: torch.Tensor,
    frame_pos: torch.Tensor,
    inv_freq: torch.Tensor,
    eps: float,
    t_heads: int = 6,
    t_kv: int = 2,
    t_hd: int = 64,
    kv_dtype: torch.dtype = torch.bfloat16,
    kv_quant_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for temporal FP32 QK-Norm + RoPE + optional BF16 KV rounding.

    Returns:
      q_out: `[N_frames, K, t_kv, t_group, t_hd]` in `kv_dtype`
      k_out: `[N_frames, K, t_kv, t_hd]` in `kv_dtype`
      v_out: `[N_frames, K, t_kv, t_hd]` in `kv_dtype` (zero-copy view when already BF16)
    """
    N_frames, K, _ = qkv.shape
    t_group = t_heads // t_kv
    q_dim = t_heads * t_hd
    kv_dim = t_kv * t_hd
    if N_frames == 0:
        dev = qkv.device
        return (
            torch.empty((0, K, t_kv, t_group, t_hd), dtype=kv_dtype, device=dev),
            torch.empty((0, K, t_kv, t_hd), dtype=kv_dtype, device=dev),
            torch.empty((0, K, t_kv, t_hd), dtype=kv_dtype, device=dev),
        )

    q_raw, k_raw, v_raw = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)

    ang = frame_pos.float().unsqueeze(1) * inv_freq.unsqueeze(0)  # [N_frames, hd/2]
    cos = torch.cos(ang)[:, None, None, :]  # [N_frames, 1, 1, hd/2]
    sin = torch.sin(ang)[:, None, None, :]

    half = t_hd // 2

    qf = q_raw.reshape(N_frames, K, t_heads, t_hd).float()
    qf = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps) * t_q_norm.float()
    q_rot = torch.cat(
        [qf[..., :half] * cos - qf[..., half:] * sin, qf[..., half:] * cos + qf[..., :half] * sin],
        dim=-1,
    )
    q_out = q_rot.to(kv_dtype).view(N_frames, K, t_kv, t_group, t_hd)

    kf = k_raw.reshape(N_frames, K, t_kv, t_hd).float()
    kf = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps) * t_k_norm.float()
    k_rot = torch.cat(
        [kf[..., :half] * cos - kf[..., half:] * sin, kf[..., half:] * cos + kf[..., :half] * sin],
        dim=-1,
    )
    if kv_quant_bf16:
        k_out = k_rot.to(torch.bfloat16).to(kv_dtype)
    else:
        k_out = k_rot.to(kv_dtype)

    v_view = v_raw.reshape(N_frames, K, t_kv, t_hd)
    if v_view.dtype == kv_dtype and (not kv_quant_bf16 or kv_dtype == torch.bfloat16):
        v_out = v_view
    elif kv_quant_bf16:
        v_out = v_view.to(torch.bfloat16).to(kv_dtype)
    else:
        v_out = v_view.to(kv_dtype)

    return q_out, k_out, v_out


def fused_temporal_qknorm_rope_triton(
    qkv: torch.Tensor,
    t_q_norm: torch.Tensor,
    t_k_norm: torch.Tensor,
    frame_pos: torch.Tensor,
    inv_freq: torch.Tensor,
    eps: float,
    t_heads: int = 6,
    t_kv: int = 2,
    t_hd: int = 64,
    kv_dtype: torch.dtype = torch.bfloat16,
    kv_quant_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Triton per-head FP32 QK-norm + RoPE directly from packed `qkv`.

    `v_out` is returned as a zero-copy view into `qkv[:, :, q_dim + kv_dim:]`
    whenever `qkv.dtype == kv_dtype` and no extra BF16 rounding is needed.
    """
    assert HAS_TRITON and qkv.is_cuda
    N_frames, K, _ = qkv.shape
    t_group = t_heads // t_kv
    q_dim = t_heads * t_hd
    kv_dim = t_kv * t_hd
    dev = qkv.device

    if qkv.stride(-1) != 1:
        qkv = qkv.contiguous()

    q_out = torch.empty((N_frames, K, t_kv, t_group, t_hd), dtype=kv_dtype, device=dev)
    k_out = torch.empty((N_frames, K, t_kv, t_hd), dtype=kv_dtype, device=dev)

    v_slice = qkv[:, :, q_dim + kv_dim : q_dim + 2 * kv_dim].view(N_frames, K, t_kv, t_hd)
    if v_slice.dtype == kv_dtype and (not kv_quant_bf16 or kv_dtype == torch.bfloat16):
        v_out = v_slice
    elif kv_quant_bf16:
        v_out = v_slice.to(torch.bfloat16).to(kv_dtype)
    else:
        v_out = v_slice.to(kv_dtype)

    if N_frames == 0:
        return q_out, k_out, v_out

    fp_i32 = (
        frame_pos
        if (frame_pos.dtype == torch.int32 and frame_pos.is_contiguous())
        else frame_pos.to(torch.int32).contiguous()
    )
    t_q_norm = t_q_norm.contiguous()
    t_k_norm = t_k_norm.contiguous()
    inv_freq = inv_freq.contiguous()

    out_is_bf16 = kv_dtype == torch.bfloat16
    assert kv_dtype in (torch.bfloat16, torch.float32)
    h_pad = max(2, _next_power_of_2(t_heads))
    kv_pad = max(2, _next_power_of_2(t_kv))

    _fused_temporal_qknorm_rope_kernel[(N_frames, K)](
        qkv,
        t_q_norm,
        t_k_norm,
        fp_i32,
        inv_freq,
        q_out,
        k_out,
        qkv.stride(0),
        qkv.stride(1),
        K * q_dim,
        q_dim,
        K * kv_dim,
        kv_dim,
        float(eps),
        T_HEADS=t_heads,
        H_PAD=h_pad,
        T_KV=t_kv,
        KV_PAD=kv_pad,
        HEAD_DIM=t_hd,
        HALF_HD=t_hd // 2,
        Q_DIM=q_dim,
        OUT_IS_BF16=out_is_bf16,
        ROUND_KV_BF16=(not out_is_bf16 and kv_quant_bf16),
        num_warps=2,
    )
    return q_out, k_out, v_out


def fused_temporal_qknorm_rope(
    qkv: torch.Tensor,
    t_q_norm: torch.Tensor,
    t_k_norm: torch.Tensor,
    frame_pos: torch.Tensor,
    inv_freq: torch.Tensor,
    eps: float,
    t_heads: int = 6,
    t_kv: int = 2,
    t_hd: int = 64,
    kv_dtype: torch.dtype = torch.bfloat16,
    kv_quant_bf16: bool = True,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply temporal FP32 QK-Norm + RoPE and return `(q, k_new, v_new)`."""
    if use_triton and _can_use_temporal_qknorm_triton(qkv, t_heads, t_kv, t_hd, kv_dtype):
        return fused_temporal_qknorm_rope_triton(
            qkv, t_q_norm, t_k_norm, frame_pos, inv_freq, eps,
            t_heads=t_heads, t_kv=t_kv, t_hd=t_hd,
            kv_dtype=kv_dtype, kv_quant_bf16=kv_quant_bf16,
        )
    return fused_temporal_qknorm_rope_ref(
        qkv, t_q_norm, t_k_norm, frame_pos, inv_freq, eps,
        t_heads=t_heads, t_kv=t_kv, t_hd=t_hd,
        kv_dtype=kv_dtype, kv_quant_bf16=kv_quant_bf16,
    )


# =============================================================================
# 5. Ragged Multi-Frame Causal Paged Ring-KV Attention (Native BF16/FP32)
# =============================================================================

if HAS_TRITON:

    @triton.jit
    def _paged_multiframe_temporal_attn_kernel(
        Q_ptr,          # [N_frames, K, t_kv, t_group, HD]
        K_new_ptr,      # [N_frames, K, t_kv, HD]
        V_new_ptr,      # [N_frames, K, t_kv, HD] (supports strided view of qkv)
        CK_ptr,         # [N_seats, K, t_kv, W, HD]
        CV_ptr,         # [N_seats, K, t_kv, W, HD]
        Out_ptr,        # [N_frames, K, t_kv, t_group, HD]
        SeatSlots_ptr,  # [S] int32
        CuSeqlens_ptr,  # [S + 1] int32
        BasePos_ptr,    # [S] int32
        # Strides (in elements; last dim is contiguous == 1)
        stride_qf, stride_qk, stride_qh, stride_qg,
        stride_kf, stride_kk, stride_kh,
        stride_vf, stride_vk, stride_vh,
        stride_cks, stride_ckk, stride_ckh, stride_ckw,
        stride_cvs, stride_cvk, stride_cvh, stride_cvw,
        stride_of, stride_ok, stride_oh, stride_og,
        qk_scale,                       # (1 / sqrt(HD)) * LOG2E
        T_KV: tl.constexpr,
        T_GROUP: tl.constexpr,
        WINDOW: tl.constexpr,           # power of 2
        HEAD_DIM: tl.constexpr,         # >= 16, power of 2
        BLOCK_Q: tl.constexpr,          # >= 16, power of 2
        BLOCK_N: tl.constexpr,          # >= 16, power of 2
        WRITE_CACHE: tl.constexpr,
        IS_BF16: tl.constexpr,
    ):
        seat_i = tl.program_id(0)
        stream_s = tl.program_id(1)
        k_idx = stream_s // T_KV
        h_idx = stream_s % T_KV

        f_start = tl.load(CuSeqlens_ptr + seat_i)
        f_end = tl.load(CuSeqlens_ptr + seat_i + 1)
        M_i = f_end - f_start
        if M_i <= 0:
            return

        kv_slot = tl.load(SeatSlots_ptr + seat_i)
        b_pos = tl.load(BasePos_ptr + seat_i)

        # Upcast base offsets to int64 to prevent overflow at large N_seats / N_frames
        kv_slot_64 = kv_slot.to(tl.int64)
        f_start_64 = f_start.to(tl.int64)
        k_64 = k_idx.to(tl.int64)
        h_64 = h_idx.to(tl.int64)

        ck_base = CK_ptr + kv_slot_64 * stride_cks + k_64 * stride_ckk + h_64 * stride_ckh
        cv_base = CV_ptr + kv_slot_64 * stride_cvs + k_64 * stride_cvk + h_64 * stride_cvh

        q_base = Q_ptr + f_start_64 * stride_qf + k_64 * stride_qk + h_64 * stride_qh
        k_new_base = K_new_ptr + f_start_64 * stride_kf + k_64 * stride_kk + h_64 * stride_kh
        v_new_base = V_new_ptr + f_start_64 * stride_vf + k_64 * stride_vk + h_64 * stride_vh
        out_base = Out_ptr + f_start_64 * stride_of + k_64 * stride_ok + h_64 * stride_oh

        d_offs = tl.arange(0, HEAD_DIM)
        n_offs_base = tl.arange(0, BLOCK_N)
        q_offs_base = tl.arange(0, BLOCK_Q)
        W_MASK: tl.constexpr = WINDOW - 1

        past_limit = tl.minimum(b_pos, WINDOW)
        num_q = M_i * T_GROUP

        # Outer loop over packed (m, g) query tiles.
        # All query tiles complete Phase 1 BEFORE Phase 3 mutates cache_k/cache_v.
        for q_start in range(0, num_q, BLOCK_Q):
            q_row = q_start + q_offs_base
            q_valid = q_row < num_q
            q_m = q_row // T_GROUP
            q_g = q_row % T_GROUP

            q_ptrs = (
                q_base
                + q_m[:, None].to(tl.int64) * stride_qf
                + q_g[:, None].to(tl.int64) * stride_qg
                + d_offs[None, :]
            )
            q_tile = tl.load(q_ptrs, mask=q_valid[:, None], other=0.0)

            m_i = tl.full((BLOCK_Q,), float("-inf"), dtype=tl.float32)
            l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)
            acc = tl.zeros((BLOCK_Q, HEAD_DIM), dtype=tl.float32)

            q_m_min = q_start // T_GROUP
            q_m_max = tl.minimum((q_start + BLOCK_Q - 1) // T_GROUP, M_i - 1)

            # -----------------------------------------------------------------
            # Phase 1: Past KV from persistent ring buffer (0 reads if b_pos==0)
            # Flat loop bound enables Triton software pipelining.
            # -----------------------------------------------------------------
            p_end = tl.where(q_m_min < (WINDOW - 1), past_limit, 0)
            for p_start in range(0, p_end, BLOCK_N):
                p_offs = p_start + n_offs_base
                p_in_range = p_offs < p_end

                k_ptrs = ck_base + p_offs[:, None].to(tl.int64) * stride_ckw + d_offs[None, :]
                v_ptrs = cv_base + p_offs[:, None].to(tl.int64) * stride_cvw + d_offs[None, :]
                k_tile = tl.load(k_ptrs, mask=p_in_range[:, None], other=0.0)
                v_tile = tl.load(v_ptrs, mask=p_in_range[:, None], other=0.0)

                # Exact ring logical distance:
                # logical_t(p) = (b_pos - 1) - ((b_pos - 1 - p) & (W - 1))
                # q_t - logical_t(p) = q_m + 1 + ((b_pos - 1 - p) & (W - 1))
                age_from_prev = (b_pos - 1 - p_offs) & W_MASK
                dist = q_m[:, None] + 1 + age_from_prev[None, :]
                mask = p_in_range[None, :] & (dist < WINDOW)

                if IS_BF16:
                    qk = tl.dot(q_tile, tl.trans(k_tile))
                else:
                    qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee")
                qk = qk * qk_scale
                qk = tl.where(mask, qk, float("-inf"))

                # Safe online softmax (handles 100%-masked tiles with 0 NaNs)
                m_ij = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                m_new_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_new_safe))
                p = tl.math.exp2(qk - m_new_safe[:, None])

                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]
                if IS_BF16:
                    acc = tl.dot(p.to(tl.bfloat16), v_tile, acc)
                else:
                    acc = tl.dot(p, v_tile, acc, input_precision="ieee")
                m_i = m_new

            # -----------------------------------------------------------------
            # Phase 2: New KV from current ragged chunk (causal + W window)
            # -----------------------------------------------------------------
            j_min = tl.maximum(q_m_min - (WINDOW - 1), 0)
            j_end = q_m_max + 1
            for j_start in range(j_min, j_end, BLOCK_N):
                j_offs = j_start + n_offs_base
                j_in_range = j_offs < j_end

                k_ptrs = k_new_base + j_offs[:, None].to(tl.int64) * stride_kf + d_offs[None, :]
                v_ptrs = v_new_base + j_offs[:, None].to(tl.int64) * stride_vf + d_offs[None, :]
                k_tile = tl.load(k_ptrs, mask=j_in_range[:, None], other=0.0)
                v_tile = tl.load(v_ptrs, mask=j_in_range[:, None], other=0.0)

                diff = q_m[:, None] - j_offs[None, :]
                mask = j_in_range[None, :] & (diff >= 0) & (diff < WINDOW)

                if IS_BF16:
                    qk = tl.dot(q_tile, tl.trans(k_tile))
                else:
                    qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee")
                qk = qk * qk_scale
                qk = tl.where(mask, qk, float("-inf"))

                m_ij = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                m_new_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_new_safe))
                p = tl.math.exp2(qk - m_new_safe[:, None])

                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]
                if IS_BF16:
                    acc = tl.dot(p.to(tl.bfloat16), v_tile, acc)
                else:
                    acc = tl.dot(p, v_tile, acc, input_precision="ieee")
                m_i = m_new

            # Normalize and store output tile
            l_safe = tl.where(l_i > 0.0, l_i, 1.0)
            out_tile = acc / l_safe[:, None]
            if IS_BF16:
                out_tile = out_tile.to(tl.bfloat16)

            out_ptrs = (
                out_base
                + q_m[:, None].to(tl.int64) * stride_of
                + q_g[:, None].to(tl.int64) * stride_og
                + d_offs[None, :]
            )
            tl.store(out_ptrs, out_tile, mask=q_valid[:, None])

        # ---------------------------------------------------------------------
        # Phase 3: Commit last min(M_i, W) new frames to ring buffer
        # ---------------------------------------------------------------------
        if WRITE_CACHE:
            w_start = tl.maximum(M_i - WINDOW, 0)
            for j_start in range(w_start, M_i, BLOCK_N):
                j_offs = j_start + n_offs_base
                j_mask = j_offs < M_i
                dst_slots = (b_pos + j_offs) & W_MASK

                k_src = k_new_base + j_offs[:, None].to(tl.int64) * stride_kf + d_offs[None, :]
                v_src = v_new_base + j_offs[:, None].to(tl.int64) * stride_vf + d_offs[None, :]
                k_w = tl.load(k_src, mask=j_mask[:, None], other=0.0)
                v_w = tl.load(v_src, mask=j_mask[:, None], other=0.0)

                k_dst = ck_base + dst_slots[:, None].to(tl.int64) * stride_ckw + d_offs[None, :]
                v_dst = cv_base + dst_slots[:, None].to(tl.int64) * stride_cvw + d_offs[None, :]
                tl.store(k_dst, k_w, mask=j_mask[:, None])
                tl.store(v_dst, v_w, mask=j_mask[:, None])


def _can_use_temporal_attn_triton(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    block_q: int,
    block_n: int,
) -> bool:
    if not (HAS_TRITON and q.is_cuda):
        return False
    if not (q.dtype == k_new.dtype == v_new.dtype == cache_k.dtype == cache_v.dtype):
        return False
    if q.dtype not in (torch.bfloat16, torch.float32):
        return False
    W = int(cache_k.shape[3])
    hd = int(q.shape[4])
    return (
        _is_power_of_2(W)
        and hd >= 16
        and _is_power_of_2(hd)
        and block_q >= 16
        and _is_power_of_2(block_q)
        and block_n >= 16
        and _is_power_of_2(block_n)
    )


def paged_multiframe_temporal_attn_triton(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    seat_kv_slots: torch.Tensor,
    cu_seqlens: torch.Tensor,
    base_pos: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    write_cache: bool = True,
    block_q: int = 16,
    block_n: int = 32,
    num_warps: int = 2,
    num_stages: int = 2,
) -> torch.Tensor:
    """Launch ragged multi-frame causal paged ring-KV attention on CUDA via Triton.

    Shapes:
      q:             `[N_frames, K, t_kv, t_group, hd]` (bf16 or fp32)
      k_new, v_new:  `[N_frames, K, t_kv, hd]` (same dtype as cache_k/v; v_new may be strided)
      cache_k/v:     `[N_seats, K, t_kv, W, hd]` (contiguous in hd; mutated in-place if write_cache)
      seat_kv_slots: `[S]` int32/int64 (distinct slots for seats with `M_i > 0`)
      cu_seqlens:    `[S + 1]` int32/int64
      base_pos:      `[S]` int32/int64
    """
    assert HAS_TRITON and q.is_cuda
    N_frames, K, t_kv, t_group, hd = q.shape
    W = int(cache_k.shape[3])
    assert _is_power_of_2(W), f"Triton paged temporal attention requires power-of-2 window W, got {W}"
    assert hd >= 16 and _is_power_of_2(hd), f"Triton paged temporal attention requires pow2 hd >= 16, got {hd}"
    assert q.dtype == k_new.dtype == v_new.dtype == cache_k.dtype == cache_v.dtype, (
        f"Mismatched dtypes: q={q.dtype}, k={k_new.dtype}, v={v_new.dtype}, ck={cache_k.dtype}, cv={cache_v.dtype}"
    )
    assert q.dtype in (torch.bfloat16, torch.float32)

    if out is None:
        out = torch.empty((N_frames, K, t_kv, t_group, hd), dtype=q.dtype, device=q.device)
    else:
        assert out.dtype == q.dtype, f"out.dtype ({out.dtype}) must match q.dtype ({q.dtype})"
    S = seat_kv_slots.shape[0]
    if S == 0 or N_frames == 0:
        return out

    if q.stride(-1) != 1:
        q = q.contiguous()
    if k_new.stride(-1) != 1:
        k_new = k_new.contiguous()
    if v_new.stride(-1) != 1:
        v_new = v_new.contiguous()
    assert cache_k.stride(-1) == 1 and cache_v.stride(-1) == 1 and out.stride(-1) == 1

    slots_i32 = (
        seat_kv_slots
        if (seat_kv_slots.dtype == torch.int32 and seat_kv_slots.is_contiguous())
        else seat_kv_slots.to(torch.int32).contiguous()
    )
    cu_i32 = (
        cu_seqlens
        if (cu_seqlens.dtype == torch.int32 and cu_seqlens.is_contiguous())
        else cu_seqlens.to(torch.int32).contiguous()
    )
    bp_i32 = (
        base_pos
        if (base_pos.dtype == torch.int32 and base_pos.is_contiguous())
        else base_pos.to(torch.int32).contiguous()
    )

    is_bf16 = q.dtype == torch.bfloat16
    qk_scale = (1.0 / math.sqrt(hd)) * LOG2E

    _paged_multiframe_temporal_attn_kernel[(S, K * t_kv)](
        q,
        k_new,
        v_new,
        cache_k,
        cache_v,
        out,
        slots_i32,
        cu_i32,
        bp_i32,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k_new.stride(0), k_new.stride(1), k_new.stride(2),
        v_new.stride(0), v_new.stride(1), v_new.stride(2),
        cache_k.stride(0), cache_k.stride(1), cache_k.stride(2), cache_k.stride(3),
        cache_v.stride(0), cache_v.stride(1), cache_v.stride(2), cache_v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        qk_scale,
        T_KV=t_kv,
        T_GROUP=t_group,
        WINDOW=W,
        HEAD_DIM=hd,
        BLOCK_Q=block_q,
        BLOCK_N=block_n,
        WRITE_CACHE=write_cache,
        IS_BF16=is_bf16,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def paged_multiframe_temporal_attn_ref(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    seat_kv_slots: torch.Tensor,
    cu_seqlens: torch.Tensor,
    base_pos: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    write_cache: bool = True,
) -> torch.Tensor:
    """Exact chronological PyTorch reference matching `runtime.cpp`.

    Works for arbitrary manifest dimensions `(K, t_kv, t_group, W, hd)`,
    including non-power-of-2 `W` and small synthetic test dimensions.
    """
    N_frames, K, t_kv, t_group, hd = q.shape
    W = int(cache_k.shape[3])
    dev = q.device
    if out is None:
        out = torch.empty((N_frames, K, t_kv, t_group, hd), dtype=q.dtype, device=dev)
    S = seat_kv_slots.shape[0]
    if S == 0 or N_frames == 0:
        return out

    cu_cpu = cu_seqlens.detach().cpu().tolist()
    slots_cpu = seat_kv_slots.detach().cpu().tolist()
    bp_cpu = base_pos.detach().cpu().tolist()

    for i in range(S):
        f_start = int(cu_cpu[i])
        f_end = int(cu_cpu[i + 1])
        M_i = f_end - f_start
        if M_i <= 0:
            continue
        kv_slot = int(slots_cpu[i])
        b_pos = int(bp_cpu[i])

        # Chronological past KV (last min(b_pos, W - 1) frames)
        previous = min(b_pos, W - 1)
        k_new_i = k_new[f_start:f_end].permute(1, 2, 0, 3)  # [K, t_kv, M_i, hd]
        v_new_i = v_new[f_start:f_end].permute(1, 2, 0, 3)

        if previous > 0:
            past_t = torch.arange(b_pos - previous, b_pos, device=dev, dtype=torch.long)
            past_slots = torch.remainder(past_t, W)
            k_past = cache_k[kv_slot].index_select(2, past_slots)  # [K, t_kv, previous, hd]
            v_past = cache_v[kv_slot].index_select(2, past_slots)
            k_cat = torch.cat([k_past, k_new_i], dim=2)  # [K, t_kv, previous + M_i, hd]
            v_cat = torch.cat([v_past, v_new_i], dim=2)
        else:
            k_cat = k_new_i
            v_cat = v_new_i

        L_tot = previous + M_i
        # Causal + sliding-window W mask: query m attends to [max(0, previous+m+1-W), previous+m]
        m_idx = torch.arange(M_i, device=dev, dtype=torch.long)[:, None]    # [M_i, 1]
        k_idx = torch.arange(L_tot, device=dev, dtype=torch.long)[None, :]  # [1, L_tot]
        end_idx = previous + m_idx
        begin_idx = torch.clamp(end_idx + 1 - W, min=0)
        mask_m = (k_idx >= begin_idx) & (k_idx <= end_idx)                  # [M_i, L_tot]
        mask_q = mask_m[:, None, :].expand(M_i, t_group, L_tot).reshape(1, M_i * t_group, L_tot)

        q_i = q[f_start:f_end].permute(1, 2, 0, 3, 4).reshape(K * t_kv, M_i * t_group, hd)
        k_f = k_cat.reshape(K * t_kv, L_tot, hd)
        v_f = v_cat.reshape(K * t_kv, L_tot, hd)

        attn_i = F.scaled_dot_product_attention(q_i, k_f, v_f, attn_mask=mask_q)
        out[f_start:f_end] = attn_i.view(K, t_kv, M_i, t_group, hd).permute(2, 0, 1, 3, 4)

        if write_cache:
            w_start = max(0, M_i - W)
            j_idx = torch.arange(w_start, M_i, device=dev, dtype=torch.long)
            dst_slots = torch.remainder(b_pos + j_idx, W)
            cache_k[kv_slot].index_copy_(2, dst_slots, k_new[f_start + w_start : f_end].permute(1, 2, 0, 3))
            cache_v[kv_slot].index_copy_(2, dst_slots, v_new[f_start + w_start : f_end].permute(1, 2, 0, 3))

    return out


def paged_multiframe_temporal_attn_ring_ref(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    seat_kv_slots: torch.Tensor,
    cu_seqlens: torch.Tensor,
    base_pos: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    write_cache: bool = True,
    block_q: int = 16,
    block_n: int = 32,
) -> torch.Tensor:
    """Pure-PyTorch mirror of the exact Triton ring-slot + tiled online-softmax algorithm.

    Executes the identical Phase 1 (`age_from_prev = (b_pos - 1 - p) mod W`),
    Phase 2, `exp2` online softmax, and Phase 3 ring commit so the Triton
    algorithm can be verified locally on CPU or MPS without CUDA.
    """
    N_frames, K, t_kv, t_group, hd = q.shape
    W = int(cache_k.shape[3])
    dev = q.device
    if out is None:
        out = torch.empty((N_frames, K, t_kv, t_group, hd), dtype=q.dtype, device=dev)
    S = seat_kv_slots.shape[0]
    if S == 0 or N_frames == 0:
        return out

    is_bf16 = q.dtype == torch.bfloat16
    qk_scale = (1.0 / math.sqrt(hd)) * LOG2E
    cu_cpu = cu_seqlens.detach().cpu().tolist()
    slots_cpu = seat_kv_slots.detach().cpu().tolist()
    bp_cpu = base_pos.detach().cpu().tolist()

    for i in range(S):
        f_start = int(cu_cpu[i])
        f_end = int(cu_cpu[i + 1])
        M_i = f_end - f_start
        if M_i <= 0:
            continue
        kv_slot = int(slots_cpu[i])
        b_pos = int(bp_cpu[i])
        past_limit = min(b_pos, W)
        num_q = M_i * t_group

        ck_s = cache_k[kv_slot].reshape(K * t_kv, W, hd)
        cv_s = cache_v[kv_slot].reshape(K * t_kv, W, hd)
        q_s = q[f_start:f_end].permute(1, 2, 0, 3, 4).reshape(K * t_kv, num_q, hd)
        kn_s = k_new[f_start:f_end].permute(1, 2, 0, 3).reshape(K * t_kv, M_i, hd)
        vn_s = v_new[f_start:f_end].permute(1, 2, 0, 3).reshape(K * t_kv, M_i, hd)
        out_s = torch.empty((K * t_kv, num_q, hd), dtype=q.dtype, device=dev)

        for q_start in range(0, num_q, block_q):
            q_end_tile = min(q_start + block_q, num_q)
            q_rows = torch.arange(q_start, q_end_tile, device=dev, dtype=torch.long)
            q_m = q_rows // t_group
            q_tile = q_s[:, q_start:q_end_tile, :]
            bq = q_end_tile - q_start

            m_i = torch.full((K * t_kv, bq), float("-inf"), dtype=torch.float32, device=dev)
            l_i = torch.zeros((K * t_kv, bq), dtype=torch.float32, device=dev)
            acc = torch.zeros((K * t_kv, bq, hd), dtype=torch.float32, device=dev)

            q_m_min = q_start // t_group
            q_m_max = min((q_start + block_q - 1) // t_group, M_i - 1)

            # Phase 1: Past ring slots
            if past_limit > 0 and q_m_min < (W - 1):
                for p_start in range(0, past_limit, block_n):
                    p_end_tile = min(p_start + block_n, past_limit)
                    p_offs = torch.arange(p_start, p_end_tile, device=dev, dtype=torch.long)
                    k_tile = ck_s[:, p_start:p_end_tile, :]
                    v_tile = cv_s[:, p_start:p_end_tile, :]

                    age_from_prev = torch.remainder(b_pos - 1 - p_offs, W)
                    dist = q_m[:, None] + 1 + age_from_prev[None, :]
                    mask = dist < W

                    qk = torch.bmm(q_tile.float(), k_tile.float().transpose(1, 2)) * qk_scale
                    qk = qk.masked_fill(~mask[None, :, :], float("-inf"))

                    m_ij = qk.max(dim=-1).values
                    m_new = torch.maximum(m_i, m_ij)
                    m_new_safe = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), m_new)
                    alpha = torch.where(m_i == float("-inf"), torch.zeros_like(m_i), torch.exp2(m_i - m_new_safe))
                    p = torch.exp2(qk - m_new_safe.unsqueeze(-1))

                    l_i = l_i * alpha + p.sum(dim=-1)
                    acc = acc * alpha.unsqueeze(-1)
                    p_mat = p.to(torch.bfloat16).float() if is_bf16 else p
                    acc = acc + torch.bmm(p_mat, v_tile.float())
                    m_i = m_new

            # Phase 2: New chunk frames
            j_min = max(0, q_m_min - (W - 1))
            j_end = q_m_max + 1
            for j_start in range(j_min, j_end, block_n):
                j_end_tile = min(j_start + block_n, j_end)
                j_offs = torch.arange(j_start, j_end_tile, device=dev, dtype=torch.long)
                k_tile = kn_s[:, j_start:j_end_tile, :]
                v_tile = vn_s[:, j_start:j_end_tile, :]

                diff = q_m[:, None] - j_offs[None, :]
                mask = (diff >= 0) & (diff < W)

                qk = torch.bmm(q_tile.float(), k_tile.float().transpose(1, 2)) * qk_scale
                qk = qk.masked_fill(~mask[None, :, :], float("-inf"))

                m_ij = qk.max(dim=-1).values
                m_new = torch.maximum(m_i, m_ij)
                m_new_safe = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), m_new)
                alpha = torch.where(m_i == float("-inf"), torch.zeros_like(m_i), torch.exp2(m_i - m_new_safe))
                p = torch.exp2(qk - m_new_safe.unsqueeze(-1))

                l_i = l_i * alpha + p.sum(dim=-1)
                acc = acc * alpha.unsqueeze(-1)
                p_mat = p.to(torch.bfloat16).float() if is_bf16 else p
                acc = acc + torch.bmm(p_mat, v_tile.float())
                m_i = m_new

            l_safe = torch.where(l_i > 0.0, l_i, torch.ones_like(l_i))
            out_s[:, q_start:q_end_tile, :] = (acc / l_safe.unsqueeze(-1)).to(q.dtype)

        out[f_start:f_end] = out_s.view(K, t_kv, M_i, t_group, hd).permute(2, 0, 1, 3, 4)

        # Phase 3: Commit last min(M_i, W) new frames to ring
        if write_cache:
            w_start = max(0, M_i - W)
            j_idx = torch.arange(w_start, M_i, device=dev, dtype=torch.long)
            dst_slots = torch.remainder(b_pos + j_idx, W)
            cache_k[kv_slot].index_copy_(2, dst_slots, k_new[f_start + w_start : f_end].permute(1, 2, 0, 3))
            cache_v[kv_slot].index_copy_(2, dst_slots, v_new[f_start + w_start : f_end].permute(1, 2, 0, 3))

    return out


def paged_multiframe_temporal_attn(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    seat_kv_slots: torch.Tensor,
    cu_seqlens: torch.Tensor,
    base_pos: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    write_cache: bool = True,
    use_triton: bool = True,
    block_q: int = 16,
    block_n: int = 32,
    num_warps: int = 2,
    num_stages: int = 2,
) -> torch.Tensor:
    """Dispatch ragged paged ring-KV attention to Triton on CUDA or PyTorch fallback."""
    if use_triton and _can_use_temporal_attn_triton(q, k_new, v_new, cache_k, cache_v, block_q, block_n):
        return paged_multiframe_temporal_attn_triton(
            q, k_new, v_new, cache_k, cache_v,
            seat_kv_slots, cu_seqlens, base_pos,
            out=out, write_cache=write_cache,
            block_q=block_q, block_n=block_n,
            num_warps=num_warps, num_stages=num_stages,
        )
    return paged_multiframe_temporal_attn_ref(
        q, k_new, v_new, cache_k, cache_v,
        seat_kv_slots, cu_seqlens, base_pos,
        out=out, write_cache=write_cache,
    )
