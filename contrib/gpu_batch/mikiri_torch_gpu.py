"""PyTorch + Triton GPU-batched Actor runtime for Mikiri (`mikiri_v1`).

Implements `MikiriTorchActor(nn.Module)` in strictly native BF16 or FP32
(matching the `mikiri_v1` safetensors package with zero extra quantization) and
mathematically equivalent forward semantics to `libmikiri_c` (`runtime.cpp`):

- Supports both four-player (`riichi-4p-2612`) and three-player (`riichi-3p-2612`)
  manifests as well as small synthetic `mikiri_v1` test packages loaded from a
  file path or raw bytes.
- Exact per-head FP32 QK-Norm + temporal RoPE + BF16 KV rounding when the
  package `matrix_dtype == "bf16"`.
- Ragged multi-frame `step_ragged(...)` amortizing past ring-KV HBM reads across
  all pending frames per seat with zero `index_select` copies and exact sliding
  window wraparound.
- Decision-only readout (`last_frame_indices`) skipping intermediate frame
  readouts.
- L2-resident micro-batching (`step_ragged_best_vocab`, default
  `max_micro_batch_frames=224`) + reusable pinned host staging buffers + GPU
  argmax for high-throughput multi-seat rollouts and duplicate evaluation.
- 7-stage super-block factoring (`compile_blocks`) for `torch.compile`
  (dynamic shapes or static bucketed CUDA Graphs).
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_kv_attn import (
    HAS_TRITON,
    build_frame_pos,
    fused_embed_cells,
    fused_spatial_qknorm_attn,
    fused_temporal_qknorm_rope,
    paged_multiframe_temporal_attn,
    paged_multiframe_temporal_attn_ring_ref,
)

K_ALPHA = 0.003
MASKED_LOGIT = -1.0e30
DEFAULT_BUCKETS: tuple[int, ...] = (32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 512)


def _parse_safetensors_bytes(raw: bytes | bytearray | memoryview) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Parse a `mikiri_v1` safetensors payload without external dependencies."""
    mv = memoryview(raw)
    if len(mv) < 8:
        raise ValueError("Truncated safetensors payload: missing header length")
    header_len = struct.unpack_from("<Q", mv, 0)[0]
    header_end = 8 + header_len
    if header_end > len(mv):
        raise ValueError(f"Truncated safetensors header: need {header_end} bytes, got {len(mv)}")

    header = json.loads(bytes(mv[8:header_end]).decode("utf-8"))
    if "__metadata__" not in header or "mikiri" not in header["__metadata__"]:
        raise ValueError("Missing __metadata__.mikiri manifest in safetensors header")
    meta = json.loads(header["__metadata__"]["mikiri"])
    if meta.get("schema") != "mikiri_v1" or "actor" not in meta:
        raise ValueError(f"Unsupported Mikiri package schema: {meta.get('schema')!r}")

    data_mv = mv[header_end:]
    tensors: dict[str, torch.Tensor] = {}
    for name, info in header.items():
        if name == "__metadata__" or name.startswith("outcome."):
            continue
        start, end = info["data_offsets"]
        if start < 0 or end < start or end > len(data_mv):
            raise ValueError(f"Invalid data_offsets [{start}, {end}] for tensor {name}")
        shape = tuple(info["shape"])
        dt = info["dtype"]
        chunk = bytearray(data_mv[start:end])
        if dt == "F32":
            t = torch.frombuffer(chunk, dtype=torch.float32).reshape(shape).clone()
        elif dt == "BF16":
            t = torch.frombuffer(chunk, dtype=torch.bfloat16).reshape(shape).clone()
        else:
            raise ValueError(f"Unsupported dtype {dt} for {name}")
        tensors[name] = t
    return meta, tensors


def _load_safetensors_file(path: Path | str) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Load a `mikiri_v1` safetensors file without requiring the safetensors package."""
    return _parse_safetensors_bytes(Path(path).read_bytes())


def _build_inv_freq(dim: int, base: float) -> torch.Tensor:
    half = dim // 2
    i = torch.arange(half, dtype=torch.float64)
    return (1.0 / (base ** (i / float(half)))).to(torch.float32)


def _rms_norm_unit(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), eps=eps)


def _rms_norm_gain(x: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * gain.float()).to(x.dtype)


def _as_tensor(x: torch.Tensor | np.ndarray) -> torch.Tensor:
    return x if isinstance(x, torch.Tensor) else torch.from_numpy(np.asarray(x))


def _as_i32_numpy(x: torch.Tensor | np.ndarray | Sequence[int]) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.int32).numpy()
    return np.asarray(x, dtype=np.int32)


class _SpatialSublayer(nn.Module):
    def __init__(
        self,
        heads: int,
        hd: int,
        eps: float,
        w_qkv: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        w_out: torch.Tensor,
        use_fused_spatial: bool = False,
    ):
        super().__init__()
        self.heads = heads
        self.hd = hd
        self.sdim = heads * hd
        self.eps = eps
        self.use_fused_spatial = use_fused_spatial
        self.register_buffer("w_qkv", w_qkv)
        self.register_buffer("q_norm", q_norm)
        self.register_buffer("k_norm", k_norm)
        self.register_buffer("w_out", w_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, K, D]
        h = _rms_norm_unit(x, self.eps)
        qkv = F.linear(h, self.w_qkv)  # [N, K, 3 * sdim]
        if self.use_fused_spatial and HAS_TRITON and x.is_cuda:
            attn = fused_spatial_qknorm_attn(qkv, self.q_norm, self.k_norm, self.eps, self.heads, use_triton=True)
        else:
            N, K, _ = x.shape
            q, k, v = qkv.split(self.sdim, dim=-1)
            q = _rms_norm_gain(q.reshape(N, K, self.heads, self.hd), self.q_norm, self.eps).transpose(1, 2)
            k = _rms_norm_gain(k.reshape(N, K, self.heads, self.hd), self.k_norm, self.eps).transpose(1, 2)
            v = v.reshape(N, K, self.heads, self.hd).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v)
            attn = attn.transpose(1, 2).reshape(N, K, self.sdim)
        return x + F.linear(attn, self.w_out)


class _ReLU2FFN(nn.Module):
    def __init__(self, eps: float, w_up: torch.Tensor, w_down: torch.Tensor):
        super().__init__()
        self.eps = eps
        self.register_buffer("w_up", w_up)
        self.register_buffer("w_down", w_down)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = _rms_norm_unit(x, self.eps)
        h = F.relu(F.linear(h, self.w_up)).square()
        return x + F.linear(h, self.w_down)


class _ActorBlock(nn.Module):
    def __init__(
        self,
        spec: dict[str, Any],
        tensors: dict[str, torch.Tensor],
        layer: int,
        use_fused_spatial: bool = False,
    ):
        super().__init__()
        p = f"actor.blocks.{layer}."
        eps = float(spec["rms_eps"])
        sh, shd = int(spec["spatial_heads"]), int(spec["spatial_head_dim"])
        self.t_heads = int(spec["temporal_heads"])
        self.t_kv = int(spec["temporal_kv_heads"])
        self.t_hd = int(spec["temporal_head_dim"])
        self.t_group = self.t_heads // self.t_kv
        self.eps = eps

        self.pre_spatial = _SpatialSublayer(
            sh, shd, eps,
            tensors[p + "pre_spatial.qkv.weight"],
            tensors[p + "pre_spatial.q_norm"],
            tensors[p + "pre_spatial.k_norm"],
            tensors[p + "pre_spatial.output.weight"],
            use_fused_spatial=use_fused_spatial,
        )
        self.pre_ffn = _ReLU2FFN(eps, tensors[p + "pre_ffn.up.weight"], tensors[p + "pre_ffn.down.weight"])

        self.register_buffer("t_w_qkv", tensors[p + "temporal.qkv.weight"])
        self.register_buffer("t_q_norm", tensors[p + "temporal.q_norm"])
        self.register_buffer("t_k_norm", tensors[p + "temporal.k_norm"])
        self.register_buffer("t_w_out", tensors[p + "temporal.output.weight"])

        self.mid_ffn = _ReLU2FFN(eps, tensors[p + "mid_ffn.up.weight"], tensors[p + "mid_ffn.down.weight"])
        self.post_spatial = _SpatialSublayer(
            sh, shd, eps,
            tensors[p + "post_spatial.qkv.weight"],
            tensors[p + "post_spatial.q_norm"],
            tensors[p + "post_spatial.k_norm"],
            tensors[p + "post_spatial.output.weight"],
            use_fused_spatial=use_fused_spatial,
        )
        self.post_ffn = _ReLU2FFN(eps, tensors[p + "post_ffn.up.weight"], tensors[p + "post_ffn.down.weight"])

    def temporal_qkv(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(_rms_norm_unit(x, self.eps), self.t_w_qkv)

    def forward_pre(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.pre_spatial(x)
        x = self.pre_ffn(x)
        t_qkv = self.temporal_qkv(x)
        return x, t_qkv

    def forward_post(self, x: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
        x = x + F.linear(attn_out, self.t_w_out)
        x = self.mid_ffn(x)
        x = self.post_spatial(x)
        x = self.post_ffn(x)
        return x


class MikiriTorchActor(nn.Module):
    """GPU/MPS/CPU batched Actor matching `libmikiri_c` in native BF16 or FP32."""

    def __init__(
        self,
        weights: Path | str | bytes | bytearray | memoryview,
        device: str | torch.device = "cpu",
        dtype: Optional[torch.dtype] = None,
        use_triton: Optional[bool] = None,
        use_fused_spatial: Optional[bool] = None,
        block_q: int = 32,
        block_n: int = 64,
        num_warps: int = 4,
        num_stages: int = 2,
        max_micro_batch_frames: int = 224,
    ):
        super().__init__()
        if isinstance(weights, (bytes, bytearray, memoryview)):
            meta, tensors = _parse_safetensors_bytes(weights)
        else:
            meta, tensors = _load_safetensors_file(weights)

        if dtype is None:
            dtype = torch.bfloat16 if meta["matrix_dtype"] == "bf16" else torch.float32
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"MikiriTorchActor supports native bfloat16 or float32, got {dtype}")

        self.meta = meta
        self.spec = spec = meta["actor"]
        self.layers = int(spec["layers"])
        if self.layers < 1:
            raise ValueError(f"Actor manifest must have layers >= 1, got {self.layers}")
        self.width = int(spec["width"])
        self.keys = int(spec["keys"])
        self.tile_keys = int(spec["tile_keys"])
        self.slots = int(spec["slots"])
        self.cell_vocab = int(spec["cell_vocab"])
        self.tile_families = int(spec["tile_families"])
        self.global_actions = int(spec["global_actions"])
        self.actions = int(spec["actions"])
        self.window = int(spec["window"])
        self.t_heads = int(spec["temporal_heads"])
        self.t_kv = int(spec["temporal_kv_heads"])
        self.t_hd = int(spec["temporal_head_dim"])
        self.t_group = self.t_heads // self.t_kv
        self.t_q_dim = self.t_heads * self.t_hd
        self.eps = float(spec["rms_eps"])
        self.kv_is_bf16 = meta["matrix_dtype"] == "bf16"
        self.compute_dtype = dtype

        target_dev = torch.device(device)
        auto_triton = HAS_TRITON and target_dev.type == "cuda"
        self.use_triton = auto_triton if use_triton is None else (bool(use_triton) and HAS_TRITON)
        self.use_fused_spatial = (
            auto_triton if use_fused_spatial is None else (bool(use_fused_spatial) and HAS_TRITON)
        )

        # Temporal attention kernel tuning knobs (empirically tuned for Ada/sm_89)
        self.block_q = int(block_q)
        self.block_n = int(block_n)
        self.num_warps = int(num_warps)
        self.num_stages = int(num_stages)
        # L2-cache residency guard: split oversized ragged batches at seat boundaries
        # so live activations fit inside GPU L2 cache (e.g. 48 MiB on L4; 0 disables).
        self.max_micro_batch_frames = int(max_micro_batch_frames)
        # Optional test hook to force exact ring-formula PyTorch reference on CPU/MPS
        self._use_ring_ref_on_fallback = False

        # Shifted cell table: row 0 = zeros (for empty slot id == -1 -> 0), rows 1..cell_vocab = actor.embed.cell.
        # On CUDA/Triton, `embed_cell_shifted[1:]` is passed as a zero-copy view.
        cell_w = tensors["actor.embed.cell"].float()
        cell_shifted = torch.cat([torch.zeros(1, self.width, dtype=torch.float32), cell_w], dim=0)
        self.register_buffer("embed_cell_shifted", cell_shifted)
        self.register_buffer("embed_key", tensors["actor.embed.key"].float())

        # Precompute fixed entry alpha RoPE cos/sin (FP32)
        entry_inv = _build_inv_freq(self.width, float(spec["rope_base"]))
        entry_ang = math.log(K_ALPHA) * entry_inv
        self.register_buffer("entry_cos", torch.cos(entry_ang))
        self.register_buffer("entry_sin", torch.sin(entry_ang))

        # Precompute temporal RoPE inv_freq (FP32)
        self.register_buffer("temp_inv_freq", _build_inv_freq(self.t_hd, float(spec["rope_base"])))

        # Cast 2D linear weights to compute_dtype while keeping norms, biases, and embeddings FP32
        cast_tensors: dict[str, torch.Tensor] = {}
        for k, v in tensors.items():
            if v.ndim == 2 and not k.startswith("actor.embed."):
                cast_tensors[k] = v.to(dtype)
            else:
                cast_tensors[k] = v.float()

        self.blocks = nn.ModuleList(
            [_ActorBlock(spec, cast_tensors, i, use_fused_spatial=self.use_fused_spatial) for i in range(self.layers)]
        )
        self.register_buffer("output_norm", cast_tensors["actor.output_norm"])
        self.register_buffer("readout_tile_w", cast_tensors["actor.readout.tile.weight"])
        self.register_buffer("readout_tile_b", cast_tensors["actor.readout.tile.bias"])
        self.register_buffer("readout_global_w", cast_tensors["actor.readout.global.weight"])
        self.register_buffer("readout_global_b", cast_tensors["actor.readout.global.bias"])

        # Reusable pinned host staging buffers for zero-stall async H2D on CUDA
        self._pin_cap_frames: int = 0
        self._pin_cap_seats: int = 0
        self._pin_cells: Optional[torch.Tensor] = None
        self._pin_masks: Optional[torch.Tensor] = None
        self._pin_sidx: Optional[torch.Tensor] = None
        self._pin_cu: Optional[torch.Tensor] = None
        self._pin_lfi: Optional[torch.Tensor] = None

        self.to(target_dev)
        self.eval()

        # Build the (layers + 1) super-stages (7 stages for 6-layer production models).
        # Plain callables referencing self.blocks avoid duplicating any weight buffers.
        self._buckets: Optional[tuple[int, ...]] = None
        self._uses_cudagraphs: bool = False
        self._is_compiled: bool = False
        self._stage_entry: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
        self._stage_mids: list[Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]]
        self._stage_exit: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        self._readout_fn: Callable[[torch.Tensor], torch.Tensor]
        self._build_stages()

    @classmethod
    def from_file(
        cls,
        path: Path | str,
        device: str | torch.device = "cpu",
        dtype: Optional[torch.dtype] = None,
        **kwargs: Any,
    ) -> "MikiriTorchActor":
        """Load a `mikiri_v1` package from disk."""
        return cls(Path(path), device=device, dtype=dtype, **kwargs)

    @classmethod
    def from_bytes(
        cls,
        payload: bytes | bytearray | memoryview,
        device: str | torch.device = "cpu",
        dtype: Optional[torch.dtype] = None,
        **kwargs: Any,
    ) -> "MikiriTorchActor":
        """Load a `mikiri_v1` package from an in-memory safetensors byte buffer."""
        return cls(payload, device=device, dtype=dtype, **kwargs)

    def _build_stages(self) -> None:
        blk0 = self.blocks[0]

        def _entry(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return blk0.forward_pre(x)

        mids: list[Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]] = []
        for i in range(self.layers - 1):
            b_prev = self.blocks[i]
            b_next = self.blocks[i + 1]

            def _make_mid(bp: _ActorBlock, bn: _ActorBlock):
                def _mid(x: torch.Tensor, attn_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    x = bp.forward_post(x, attn_out)
                    return bn.forward_pre(x)
                return _mid

            mids.append(_make_mid(b_prev, b_next))

        blk_last = self.blocks[self.layers - 1]

        def _exit(x: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
            return blk_last.forward_post(x, attn_out)

        self._stage_entry = _entry
        self._stage_mids = mids
        self._stage_exit = _exit
        self._readout_fn = self._readout_impl

    def set_temporal_attn_config(
        self,
        block_q: int = 32,
        block_n: int = 64,
        num_warps: int = 4,
        num_stages: int = 2,
    ) -> None:
        """Update Triton tile and launch parameters for temporal paged attention."""
        self.block_q = int(block_q)
        self.block_n = int(block_n)
        self.num_warps = int(num_warps)
        self.num_stages = int(num_stages)

    def set_use_fused_spatial(self, enabled: bool) -> None:
        """Toggle fused Triton spatial QK-Norm + MHA (call before `compile_blocks`)."""
        flag = bool(enabled) and HAS_TRITON
        self.use_fused_spatial = flag
        for blk in self.blocks:
            blk.pre_spatial.use_fused_spatial = flag
            blk.post_spatial.use_fused_spatial = flag

    def allocate_kv_cache(self, num_seats: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Allocate persistent ring KV cache `(cache_k, cache_v, pos)` on the model device."""
        dev = self.embed_key.device
        kv_dtype = torch.bfloat16 if (self.kv_is_bf16 and self.compute_dtype == torch.bfloat16) else torch.float32
        cache_k = torch.zeros(
            (self.layers, num_seats, self.keys, self.t_kv, self.window, self.t_hd),
            dtype=kv_dtype,
            device=dev,
        )
        cache_v = torch.zeros(
            (self.layers, num_seats, self.keys, self.t_kv, self.window, self.t_hd),
            dtype=kv_dtype,
            device=dev,
        )
        pos = torch.zeros((num_seats,), dtype=torch.int32, device=dev)
        return cache_k, cache_v, pos

    def compile_blocks(
        self,
        mode: str = "default",
        use_buckets: bool = False,
        buckets: tuple[int, ...] = DEFAULT_BUCKETS,
        fullgraph: bool = True,
        compile_readout: bool = False,
    ) -> None:
        """Compile the dense super-stages with `torch.compile`.

        Recommended modes on CUDA:
        - `mode="default", use_buckets=False`: dynamic `N_frames`, 1 compilation, 0% padding waste.
        - `mode="reduce-overhead", use_buckets=True`: static `N_frames` buckets with CUDA Graphs.
        - `mode="max-autotune-no-cudagraphs"`: autotuned GEMMs without CUDA Graphs.
        """
        self._build_stages()
        dynamic = not use_buckets
        self._buckets = tuple(sorted(buckets)) if use_buckets else None
        self._uses_cudagraphs = mode in ("reduce-overhead", "max-autotune")

        self._stage_entry = torch.compile(self._stage_entry, dynamic=dynamic, mode=mode, fullgraph=fullgraph)
        self._stage_mids = [
            torch.compile(fn, dynamic=dynamic, mode=mode, fullgraph=fullgraph)
            for fn in self._stage_mids
        ]
        self._stage_exit = torch.compile(self._stage_exit, dynamic=dynamic, mode=mode, fullgraph=fullgraph)
        if compile_readout:
            self._readout_fn = torch.compile(
                self._readout_impl, dynamic=True, mode="default", fullgraph=fullgraph
            )
        self._is_compiled = True

    def _select_bucket(self, n_frames: int) -> int:
        if self._buckets is None or n_frames <= 0:
            return n_frames
        for b in self._buckets:
            if n_frames <= b:
                return b
        # Beyond largest bucket: round up to multiple of 256 to bound recompilations
        return ((n_frames + 255) // 256) * 256

    def _readout_impl(self, x_sel: torch.Tensor) -> torch.Tensor:
        # x_sel: [S_dec, K, D] -> [S_dec, actions] float32
        S_dec = x_sel.shape[0]
        h = _rms_norm_gain(x_sel.float(), self.output_norm, self.eps).to(self.compute_dtype)
        tile_logits = F.linear(h[:, : self.tile_keys, :], self.readout_tile_w).float() + self.readout_tile_b
        tile_logits = tile_logits.reshape(S_dec, self.tile_keys * self.tile_families)
        glob_logits = F.linear(h[:, self.keys - 1, :], self.readout_global_w).float() + self.readout_global_b
        return torch.cat([tile_logits, glob_logits], dim=-1)

    def _run_temporal_attn(
        self,
        layer_i: int,
        t_qkv: torch.Tensor,
        frame_pos: torch.Tensor,
        cache_k_layer: torch.Tensor,
        cache_v_layer: torch.Tensor,
        seat_slots_i32: torch.Tensor,
        cu_seqlens_i32: torch.Tensor,
        base_pos_i32: torch.Tensor,
        attn_out_buf: torch.Tensor,
        write_cache: bool,
    ) -> None:
        blk = self.blocks[layer_i]
        use_tr = self.use_triton and HAS_TRITON and t_qkv.is_cuda

        q, k_new, v_new = fused_temporal_qknorm_rope(
            t_qkv,
            blk.t_q_norm,
            blk.t_k_norm,
            frame_pos,
            self.temp_inv_freq,
            self.eps,
            t_heads=self.t_heads,
            t_kv=self.t_kv,
            t_hd=self.t_hd,
            kv_dtype=cache_k_layer.dtype,
            kv_quant_bf16=self.kv_is_bf16,
            use_triton=use_tr,
        )

        # Write directly into `attn_out_buf` whenever dtypes match
        N_frames = t_qkv.shape[0]
        direct_out = attn_out_buf.dtype == cache_k_layer.dtype
        out_target = (
            attn_out_buf.view(N_frames, self.keys, self.t_kv, self.t_group, self.t_hd)
            if direct_out
            else None
        )

        if use_tr:
            res = paged_multiframe_temporal_attn(
                q,
                k_new,
                v_new,
                cache_k_layer,
                cache_v_layer,
                seat_slots_i32,
                cu_seqlens_i32,
                base_pos_i32,
                out=out_target,
                write_cache=write_cache,
                use_triton=True,
                block_q=self.block_q,
                block_n=self.block_n,
                num_warps=self.num_warps,
                num_stages=self.num_stages,
            )
        elif self._use_ring_ref_on_fallback:
            res = paged_multiframe_temporal_attn_ring_ref(
                q,
                k_new,
                v_new,
                cache_k_layer,
                cache_v_layer,
                seat_slots_i32,
                cu_seqlens_i32,
                base_pos_i32,
                out=out_target,
                write_cache=write_cache,
                block_q=self.block_q,
                block_n=self.block_n,
            )
        else:
            res = paged_multiframe_temporal_attn(
                q,
                k_new,
                v_new,
                cache_k_layer,
                cache_v_layer,
                seat_slots_i32,
                cu_seqlens_i32,
                base_pos_i32,
                out=out_target,
                write_cache=write_cache,
                use_triton=False,
            )

        if not direct_out:
            attn_out_buf.copy_(res.reshape(N_frames, self.keys, self.t_q_dim).to(attn_out_buf.dtype))

    @torch.inference_mode()
    def step_ragged(
        self,
        cells: torch.Tensor,
        seat_kv_slots: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        pos: torch.Tensor,
        frame_pos: Optional[torch.Tensor] = None,
        last_frame_indices: Optional[torch.Tensor] = None,
        legal_masks: Optional[torch.Tensor] = None,
        write_cache: bool = True,
    ) -> torch.Tensor:
        """Advance a ragged multi-frame batch across `S` active seats.

        Args:
          cells:              `[N_frames, keys, slots]` int16/int32/int64 (`-1` for empty slots)
          seat_kv_slots:      `[S]` int32/int64 distinct ring cache indices in `0..N_seats-1`
          cu_seqlens:         `[S + 1]` int32/int64 ragged frame boundaries (`[0]=0`, `[-1]=N_frames`)
          cache_k, cache_v:   `[L, N_seats, keys, t_kv, window, t_hd]` persistent ring KV cache
          pos:                `[N_seats]` int32/int64 ring positions (updated in-place if `write_cache`)
          frame_pos:          optional `[N_frames]` int32 logical positions (derived zero-sync if `None`)
          last_frame_indices: optional `[S_dec]` int32/int64 frame indices to run readout on;
                              if `None`, runs readout on all `N_frames` frames.
          legal_masks:        optional `[N_out, actions]` bool/uint8 legal action mask
          write_cache:        if `True`, commits KV + advances `pos`; `False` is a read-only probe.

        Returns:
          logits: `[N_out, actions]` float32 (masked with `-1e30` where `legal_masks` is False)
        """
        dev = self.embed_key.device
        non_blocking = dev.type == "cuda"
        use_tr = self.use_triton and HAS_TRITON and dev.type == "cuda"

        if cells.ndim != 3 or cells.shape[1] != self.keys or cells.shape[2] != self.slots:
            raise ValueError(
                f"Expected cells shape [N_frames, {self.keys}, {self.slots}], got {tuple(cells.shape)}"
            )
        N_frames = int(cells.shape[0])
        if N_frames == 0:
            return torch.empty((0, self.actions), dtype=torch.float32, device=dev)

        if self._uses_cudagraphs and dev.type == "cuda":
            torch.compiler.cudagraph_mark_step_begin()

        seat_slots_dev = seat_kv_slots.to(dev, non_blocking=non_blocking)
        seat_slots_i32 = seat_slots_dev.to(torch.int32).contiguous()
        seat_slots_i64 = seat_slots_dev.to(torch.long)
        cu_i32 = cu_seqlens.to(dev, dtype=torch.int32, non_blocking=non_blocking).contiguous()

        base_pos_i32 = pos.index_select(0, seat_slots_i64).to(torch.int32).contiguous()
        if frame_pos is None:
            frame_pos_i32 = build_frame_pos(base_pos_i32, cu_i32, N_frames, use_triton=use_tr)
        else:
            frame_pos_i32 = frame_pos.to(dev, dtype=torch.int32, non_blocking=non_blocking).contiguous()

        # Optional static bucket padding only for compiled dense super-stages
        N_pad = self._select_bucket(N_frames)
        if N_pad > N_frames:
            x_pad = torch.empty((N_pad, self.keys, self.width), dtype=self.compute_dtype, device=dev)
            fused_embed_cells(
                cells,
                self.embed_cell_shifted,
                self.embed_key,
                self.entry_cos,
                self.entry_sin,
                self.compute_dtype,
                out=x_pad[:N_frames],
                use_triton=use_tr,
            )
            x_pad[N_frames:].zero_()
            attn_out_pad = torch.empty((N_pad, self.keys, self.t_q_dim), dtype=self.compute_dtype, device=dev)
            attn_out_pad[N_frames:].zero_()
        else:
            x_pad = fused_embed_cells(
                cells,
                self.embed_cell_shifted,
                self.embed_key,
                self.entry_cos,
                self.entry_sin,
                self.compute_dtype,
                use_triton=use_tr,
            )
            attn_out_pad = torch.empty((N_frames, self.keys, self.t_q_dim), dtype=self.compute_dtype, device=dev)

        # Stage 0: Layer 0 pre_spatial -> pre_ffn -> temporal_qkv
        x_pad, t_qkv_pad = self._stage_entry(x_pad)

        # Layers 0 .. L-2: temporal attn -> super-stage mid (post_i + pre_{i+1} + qkv_{i+1})
        for layer_i in range(self.layers - 1):
            self._run_temporal_attn(
                layer_i,
                t_qkv_pad[:N_frames],
                frame_pos_i32,
                cache_k[layer_i],
                cache_v[layer_i],
                seat_slots_i32,
                cu_i32,
                base_pos_i32,
                attn_out_pad[:N_frames],
                write_cache=write_cache,
            )
            x_pad, t_qkv_pad = self._stage_mids[layer_i](x_pad, attn_out_pad)

        # Last layer temporal attn -> Stage exit (post_{L-1})
        last_layer = self.layers - 1
        self._run_temporal_attn(
            last_layer,
            t_qkv_pad[:N_frames],
            frame_pos_i32,
            cache_k[last_layer],
            cache_v[last_layer],
            seat_slots_i32,
            cu_i32,
            base_pos_i32,
            attn_out_pad[:N_frames],
            write_cache=write_cache,
        )
        x_pad = self._stage_exit(x_pad, attn_out_pad)

        # Advance positions atomically after all L layers complete
        if write_cache:
            seg_lens = cu_i32[1:] - cu_i32[:-1]
            new_pos = (base_pos_i32 + seg_lens).to(pos.dtype)
            pos.index_copy_(0, seat_slots_i64, new_pos)

        # Decision-only readout (skip intermediate non-decision frames)
        x_valid = x_pad[:N_frames]
        if last_frame_indices is not None:
            lfi = last_frame_indices.to(dev, dtype=torch.long, non_blocking=non_blocking)
            if lfi.numel() == 0:
                return torch.empty((0, self.actions), dtype=torch.float32, device=dev)
            x_sel = x_valid.index_select(0, lfi)
        else:
            x_sel = x_valid

        logits = self._readout_fn(x_sel)
        if legal_masks is not None:
            if legal_masks.shape != (logits.shape[0], self.actions):
                raise ValueError(
                    f"Expected legal_masks shape {(logits.shape[0], self.actions)}, got {tuple(legal_masks.shape)}"
                )
            m = legal_masks.to(dev, dtype=torch.bool, non_blocking=non_blocking)
            logits = logits.masked_fill(~m, MASKED_LOGIT)
        return logits

    @torch.inference_mode()
    def step_ragged_best_vocab(
        self,
        cells: torch.Tensor | np.ndarray,
        seat_kv_slots: torch.Tensor | np.ndarray | Sequence[int],
        cu_seqlens: torch.Tensor | np.ndarray | Sequence[int],
        legal_masks: torch.Tensor | np.ndarray,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        pos: torch.Tensor,
        max_micro_batch_frames: Optional[int] = None,
    ) -> torch.Tensor:
        """Advance ragged decision chunks and return GPU argmax action IDs `[S]` int32.

        Automatically splits oversized ragged batches at seat boundaries into
        L2-resident micro-batches (`<= max_micro_batch_frames`, default
        `self.max_micro_batch_frames`) and stages CPU inputs through reusable
        pinned host buffers on CUDA.

        Every seat in `seat_kv_slots` must have `M_i >= 1`, with its final frame
        (`cu_seqlens[i + 1] - 1`) corresponding to `legal_masks[i]`. Action
        argmax is taken over `0 .. tile_keys * tile_families + min(2, global_actions)`
        (excluding trailing `DUMMY`/`NOOP` globals for both 4P and 3P).
        """
        dev = self.embed_key.device
        seat_kv_slots_np = _as_i32_numpy(seat_kv_slots)
        cu_seqlens_np = _as_i32_numpy(cu_seqlens)
        S = int(len(seat_kv_slots_np))
        if S == 0:
            return torch.empty((0,), dtype=torch.int32, device=dev)

        cells_t = _as_tensor(cells)
        masks_t = _as_tensor(legal_masks)
        N_frames = int(cu_seqlens_np[-1])
        limit = self.max_micro_batch_frames if max_micro_batch_frames is None else int(max_micro_batch_frames)
        dec_limit = self.tile_keys * self.tile_families + min(2, self.global_actions)

        def _ensure_pinned(nf: int, ns: int) -> None:
            if dev.type != "cuda":
                return
            if nf > self._pin_cap_frames:
                cap_f = max(512, ((nf + 255) // 256) * 256)
                self._pin_cells = torch.empty((cap_f, self.keys, self.slots), dtype=torch.int16, pin_memory=True)
                self._pin_cap_frames = cap_f
            if ns > self._pin_cap_seats:
                cap_s = max(128, ((ns + 63) // 64) * 64)
                self._pin_masks = torch.empty((cap_s, self.actions), dtype=torch.uint8, pin_memory=True)
                self._pin_sidx = torch.empty((cap_s,), dtype=torch.int32, pin_memory=True)
                self._pin_cu = torch.empty((cap_s + 1,), dtype=torch.int32, pin_memory=True)
                self._pin_lfi = torch.empty((cap_s,), dtype=torch.int32, pin_memory=True)
                self._pin_cap_seats = cap_s

        def _run_slice(s0: int, s1: int) -> torch.Tensor:
            f0 = int(cu_seqlens_np[s0])
            f1 = int(cu_seqlens_np[s1])
            nf_s = f1 - f0
            ns_s = s1 - s0
            cu_sub = np.asarray(cu_seqlens_np[s0 : s1 + 1], dtype=np.int32) - f0
            lfi_sub = cu_sub[1:] - 1
            sidx_sub = np.asarray(seat_kv_slots_np[s0:s1], dtype=np.int32)
            c_sub = cells_t[f0:f1]
            m_sub = masks_t[s0:s1]
            if dev.type == "cuda" and not c_sub.is_cuda:
                _ensure_pinned(nf_s, ns_s)
                assert self._pin_cells is not None and self._pin_masks is not None
                assert self._pin_sidx is not None and self._pin_cu is not None and self._pin_lfi is not None
                self._pin_cells[:nf_s].copy_(c_sub)
                self._pin_masks[:ns_s].copy_(m_sub)
                self._pin_sidx[:ns_s].copy_(torch.from_numpy(sidx_sub))
                self._pin_cu[: ns_s + 1].copy_(torch.from_numpy(cu_sub))
                self._pin_lfi[:ns_s].copy_(torch.from_numpy(lfi_sub))
                c_dev = self._pin_cells[:nf_s].to(dev, non_blocking=True)
                m_dev = self._pin_masks[:ns_s].to(dev, non_blocking=True)
                si_t = self._pin_sidx[:ns_s].to(dev, non_blocking=True)
                cu_t = self._pin_cu[: ns_s + 1].to(dev, non_blocking=True)
                lfi_t = self._pin_lfi[:ns_s].to(dev, non_blocking=True)
            else:
                si_t = torch.from_numpy(sidx_sub)
                cu_t = torch.from_numpy(cu_sub)
                lfi_t = torch.from_numpy(lfi_sub)
                c_dev = c_sub
                m_dev = m_sub
            lg = self.step_ragged(
                cells=c_dev,
                seat_kv_slots=si_t,
                cu_seqlens=cu_t,
                cache_k=cache_k,
                cache_v=cache_v,
                pos=pos,
                last_frame_indices=lfi_t,
                legal_masks=m_dev,
                write_cache=True,
            )
            return lg[:, :dec_limit].argmax(dim=-1).to(torch.int32)

        if limit <= 0 or N_frames <= limit or S <= 1:
            return _run_slice(0, S)

        # Partition seats cleanly into L2-resident micro-batches (never splitting a seat)
        out_chunks: list[torch.Tensor] = []
        s_start = 0
        while s_start < S:
            f_base = int(cu_seqlens_np[s_start])
            s_end = s_start + 1
            while s_end < S and int(cu_seqlens_np[s_end + 1]) - f_base <= limit:
                s_end += 1
            out_chunks.append(_run_slice(s_start, s_end))
            s_start = s_end
        return torch.cat(out_chunks, dim=0) if len(out_chunks) > 1 else out_chunks[0]

    @torch.inference_mode()
    def step_batch(
        self,
        cells: torch.Tensor,
        seat_kv_slots: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        pos: torch.Tensor,
        legal_masks: Optional[torch.Tensor] = None,
        write_cache: bool = True,
    ) -> torch.Tensor:
        """Convenient `T=1` batched wrapper over `step_ragged`."""
        B = int(cells.shape[0])
        dev = self.embed_key.device
        cu_seqlens = torch.arange(B + 1, dtype=torch.int32, device=dev)
        return self.step_ragged(
            cells=cells,
            seat_kv_slots=seat_kv_slots,
            cu_seqlens=cu_seqlens,
            cache_k=cache_k,
            cache_v=cache_v,
            pos=pos,
            legal_masks=legal_masks,
            write_cache=write_cache,
        )
