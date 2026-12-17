# Optional PyTorch + Triton GPU-Batched Actor Runtime (`contrib/gpu_batch`)

`contrib/gpu_batch` is a standalone, optional PyTorch + Triton batched Actor runtime for high-throughput multi-seat Mikiri workloads (duplicate evaluation, self-play, and RL rollouts).

The core C++17 engine (`libmikiri_c`), CLI, WebAssembly/WebGPU bindings, and `bindings/python/mikiri` remain completely zero-dependency and untouched. This module reads the exact same `mikiri_v1` safetensors packages (both four-player `riichi-4p-2612` and three-player `riichi-3p-2612`) and pairs directly with `MikiriProjector` from `bindings/python/mikiri`.

## Requirements

- Python 3.10+
- `numpy`
- `torch >= 2.4` (`F.rms_norm`, `torch.library.custom_op`)
- `triton` (optional; automatically enabled on CUDA for fused kernels, with exact PyTorch fallbacks on CPU and Apple Silicon MPS)

## Quickstart

```python
import numpy as np
import torch
from mikiri import MikiriLibrary
from contrib.gpu_batch import MikiriTorchActor

# 1. Load official mikiri_v1 package in native BF16 on CUDA (or MPS/CPU)
actor = MikiriTorchActor.from_file(
    "riichi-4p-2612.safetensors",
    device="cuda",
    dtype=torch.bfloat16,
)
actor.compile_blocks(mode="default", use_buckets=False, fullgraph=True)

# 2. Allocate persistent sliding-window ring KV cache for N concurrent seats
num_seats = 128
cache_k, cache_v, pos = actor.allocate_kv_cache(num_seats)

# 3. Feed ragged multi-frame chunks collected from MikiriProjector across active seats
#    cells:        [N_frames, keys, slots] int16 (-1 for empty slots)
#    seat_slots:   [S] int32 ring slot index per active seat
#    cu_seqlens:   [S + 1] int32 cumulative frame boundaries (cu_seqlens[0]=0, [-1]=N_frames)
#    legal_masks:  [S, actions] uint8/bool legal mask for each seat's final decision frame
best_action_ids = actor.step_ragged_best_vocab(
    cells=cells,
    seat_kv_slots=seat_slots,
    cu_seqlens=cu_seqlens,
    legal_masks=legal_masks,
    cache_k=cache_k,
    cache_v=cache_v,
    pos=pos,
    max_micro_batch_frames=224,
)

# Or retrieve full FP32 masked logits for selected frames (or all frames if last_frame_indices=None):
logits = actor.step_ragged(
    cells=cells,
    seat_kv_slots=seat_slots,
    cu_seqlens=cu_seqlens,
    cache_k=cache_k,
    cache_v=cache_v,
    pos=pos,
    last_frame_indices=cu_seqlens[1:] - 1,
    legal_masks=legal_masks,
    write_cache=True,  # False for read-only probing
)
```

For single-frame stepping (`T = 1`), `actor.step_batch(cells, seat_kv_slots, cache_k, cache_v, pos, legal_masks)` wraps `step_ragged`.

## Architecture Highlights

1. **Strict Native BF16 / FP32 Precision Policy (Zero Extra Quantization):**
   Matches the native `mikiri_v1` `matrix_dtype` (`bf16` or `fp32`) directly, keeping cell/key embeddings, entry alpha RoPE, RMSNorms, temporal QK-Norm + RoPE, softmax/attention accumulators, and readout biases in FP32. (Empirically, Mikiri's ReLU² FFN activations exhibit heavy-tailed outliers exceeding FP8 E4M3 range — `absmax ~ 620 > 448` — so native BF16 is both exact and faster on Ada GPUs.)
2. **Exact Multi-Frame Causal Chunking (`T = M` Ragged Prefill):**
   Between two decisions of one viewer, Mikiri typically observes `~6` intermediate non-decision frames (median `8`). Because every sublayer outside temporal GQA acts per-frame and temporal GQA is strictly causal over the sliding window `W`, stepping all `M_i` pending frames of seat `i` in one ragged batch is mathematically equivalent to `M_i` sequential `T = 1` calls while amortizing past ring-KV HBM reads by `~M×` and skipping intermediate readouts via `last_frame_indices`.
3. **Zero-Copy Paged Ring-KV Triton Kernel (`paged_multiframe_temporal_attn`):**
   - Reads each seat's exact valid prefix `min(base_pos, W)` directly from the persistent `[N_seats, K, t_kv, W, hd]` ring buffer with zero `index_select` copies and zero batch `max_w` padding.
   - Packs `(m, g)` queries across the GQA group (`g = t_heads // t_kv`) into `BLOCK_Q` Tensor Core MMA tiles (`32 × 64` BF16).
   - Executes Phase 1 (past ring reads with exact wraparound distance recovery) across all query tiles before Phase 3 (ring commit) inside a single CTA per `(seat, key, kv_head)` stream, requiring zero cross-CTA synchronization.
4. **Fused Triton Front-End & Spatial Custom Op:**
   - `build_frame_pos` builds ragged logical positions on-device with zero host-device synchronization.
   - `fused_embed_cells` fuses `int16` cell embedding gather + key embedding + FP32 entry RoPE.
   - `fused_spatial_qknorm_attn` fuses spatial FP32 QK-Norm + full `K`-key MHA (`K=39` for 4P, `K=31` for 3P) into a single SRAM pass and registers as `mikiri_gpu_batch::spatial_qknorm_attn` for `torch.compile(fullgraph=True)` and CUDA Graph capture.
   - `fused_temporal_qknorm_rope` fuses temporal FP32 QK-Norm + RoPE directly from packed `qkv` while returning `V` as a zero-copy strided view in native BF16 mode.
5. **7-Stage Super-Block Factoring & L2-Resident Micro-Batching:**
   - `compile_blocks(...)` fuses adjacent post-temporal / pre-temporal sublayers across layer boundaries into `layers + 1` compiled dense stages (7 stages for 6-layer models), supporting both dynamic shapes (`mode="default"`) and static bucketed CUDA Graphs (`mode="reduce-overhead", use_buckets=True`).
   - `step_ragged_best_vocab(...)` stages host inputs through reusable pinned buffers on CUDA and partitions oversized batches at seat boundaries (`max_micro_batch_frames=224`) to keep peak live activations under NVIDIA L4's 48 MiB L2 cache (avoiding a measured ~2× throughput cliff above ~300 frames).

## Measured NVIDIA L4 (`sm_89`) Performance & Fidelity

Benchmarked on `riichi-4p-2612.safetensors` (`L=6, D=512, K=39, W=128`, native BF16) on NVIDIA L4 (`sm_89`, 72W TDP, 48 MiB L2, 24 GB GDDR6):

| Configuration (Native BF16) | Measured L4 (Shared/Contended GPU) | Uncontended L4 Estimate | Speedup vs Baseline |
|---|---:|---:|---:|
| Unfused PyTorch `T=1`, `index_select` KV (`B=128, w=120`) | `2,424 frames/s` | `~3,515 frames/s` | `1.00×` |
| Unfused PyTorch `T=1`, `index_select` KV (`B=128, w=64`) | `3,834 frames/s` | `~5,563 frames/s` | `1.58×` |
| `MikiriTorchActor` `T=1` Paged Triton KV (real `w_avg ~ 56`) | `7,654 frames/s` | `~11,100 frames/s` | `3.16×` |
| `MikiriTorchActor` Ragged (`M ~ 6.1`, `N=772`, L2 spill) | `8,785 frames/s` | `~12,700 frames/s` | `3.62×` |
| **`MikiriTorchActor` Ragged + L2 Micro-Batch (`N=192–267`)** | **`11,684–12,289 frames/s`** | **`~17,500–21,000 frames/s`** | **`~5.0×`** |

*Note: Contended L4 measurements were recorded while sharing the GPU with concurrent workloads at 55–72 W TDP; uncontended estimates scale from simultaneous apples-to-apples ratios measured on the same device.*

### Fidelity vs Official `libmikiri_c`

| Verification Suite (Native BF16 on CUDA Triton / MPS) | Top-1 Agreement | Logit Diff (Legal) | Blunder / Policy Loss |
|---|---:|---:|---:|
| NaN-poisoned stale-ring wraparound stress (`base_pos=0..195, M>W, M=0`) | Exact | `0.0039` (`0.5` BF16 ULP), `0` NaNs | Exact cache match |
| Real 149-frame ragged hand crossing `pos=128` (`24` decisions, `M=1..8`) | `100.00%` (`24/24`) | `max=0.116`, `mean=0.034` (`post128=0.109`) | `0` errors |
| Live 3-seat CUDA Triton games audited by `libmikiri_c` (Game 1: `582` dec) | `100.00%` (`582/582`) | — | `0.000%` blunder, `0.000000 pt` |
| Live 3-seat CUDA Triton games audited by `libmikiri_c` (Game 2: `565` dec) | `99.65%` (`563/565`) | `99.992%` prob agree | `0.000%` blunder, `0.000000 pt` |

## Testing & Verification

Run the standalone pytest suite (tests AST Triton kernel signatures, NaN-poisoned ring wraparound for 4P/3P/non-pow2 windows, and synthetic 4P FP32 + 3P BF16 parity against `libmikiri_c`):

```sh
PYTHONPATH=bindings/python:tests \
  MIKIRI_LIB=build/native/libmikiri_c.so \
  python3 -m pytest -v contrib/gpu_batch/test_gpu_batch.py
```

Verify and optionally benchmark against a real `mikiri_v1` model package (and optional MJAI replay):

```sh
PYTHONPATH=bindings/python \
  python3 contrib/gpu_batch/test_gpu_batch.py \
  --model /path/to/riichi-4p-2612.safetensors \
  --lib build/native/libmikiri_c.so \
  --replay-gz /path/to/replay.jsonl.gz --seat 0 \
  --bench
```
