#!/usr/bin/env python3
"""Test suite and standalone CLI verifier/benchmark for `contrib/gpu_batch`.

Pytest usage (from repository root):
    PYTHONPATH=bindings/python:tests \\
      MIKIRI_LIB=build/native/libmikiri_c.so \\
      pytest -v contrib/gpu_batch/test_gpu_batch.py

Standalone real-weight CLI verification & benchmark:
    PYTHONPATH=bindings/python \\
      python3 contrib/gpu_batch/test_gpu_batch.py \\
      --model /path/to/riichi-4p-2612.safetensors \\
      --lib build/native/libmikiri_c.so \\
      --replay-gz /path/to/game.jsonl.gz --seat 0
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

if "pytest" in sys.modules:
    import pytest

    torch = pytest.importorskip("torch")
else:
    try:
        import pytest  # type: ignore[no-redef]
    except ImportError:
        pytest = None  # type: ignore[assignment]
    import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "bindings" / "python", REPO_ROOT / "tests"):
    _s = str(_p)
    if _p.exists() and _s not in sys.path:
        sys.path.insert(0, _s)

from contrib.gpu_batch import (  # noqa: E402
    HAS_TRITON,
    MikiriTorchActor,
    build_frame_pos,
    fused_embed_cells,
    fused_spatial_qknorm_attn,
    fused_temporal_qknorm_rope,
    paged_multiframe_temporal_attn,
)
from contrib.gpu_batch.triton_kv_attn import (  # noqa: E402
    paged_multiframe_temporal_attn_ref,
    paged_multiframe_temporal_attn_ring_ref,
)


def _parametrize(*args: Any, **kwargs: Any):
    if pytest is not None:
        return pytest.mark.parametrize(*args, **kwargs)
    return lambda fn: fn


def _detect_libmikiri_c(explicit: Optional[str] = None) -> Optional[Path]:
    """Locate `libmikiri_c` from CLI arg, `MIKIRI_LIB` env var, or repo build dirs."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_lib = os.environ.get("MIKIRI_LIB")
    if env_lib:
        candidates.append(Path(env_lib))
    for subdir in ("build/native", "build/tests", "build"):
        for fname in ("libmikiri_c.so", "libmikiri_c.dylib", "mikiri_c.dll"):
            candidates.append(REPO_ROOT / subdir / fname)
    for path in candidates:
        if path.is_file():
            return path
    return None


def _available_device_dtypes() -> list[tuple[str, torch.dtype]]:
    cases: list[tuple[str, torch.dtype]] = [("cpu", torch.float32)]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        cases.append(("mps", torch.bfloat16))
    if torch.cuda.is_available():
        cases.append(("cuda", torch.bfloat16))
        cases.append(("cuda", torch.float32))
    return cases


def _build_synthetic_sequence(
    keys: int,
    slots: int,
    actions: int,
    cell_vocab: int,
    tile_keys: int,
    tile_families: int,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic non-constant synthetic cells and legal masks."""
    cells = np.full((n_frames, keys, slots), -1, dtype=np.int16)
    idx = np.arange(n_frames * keys, dtype=np.int64).reshape(n_frames, keys)
    cells[:, :, 0] = (idx % cell_vocab).astype(np.int16)
    cells[:, :, 1] = ((idx * 3 + 7) % cell_vocab).astype(np.int16)
    cells[:, -1, 2] = (np.arange(n_frames, dtype=np.int64) % cell_vocab).astype(np.int16)

    masks = np.zeros((n_frames, actions), dtype=np.uint8)
    dec_limit = tile_keys * tile_families + 2
    for t in range(n_frames):
        # Pick several legal tile actions + PASS so argmax exercises real competition
        base = (t * 7) % tile_keys
        for fam in (0, 2, 5, min(11, tile_families - 1)):
            masks[t, base * tile_families + fam] = 1
        masks[t, tile_keys * tile_families] = 1  # PASS
        masks[t, (t * 13) % dec_limit] = 1
    return cells, masks


def _run_staggered_ragged_schedule(
    actor: MikiriTorchActor,
    cells_np: np.ndarray,
    masks_np: np.ndarray,
    ref_logits: np.ndarray,
    tol_dec: float,
) -> list[np.ndarray]:
    """Run 4 staggered seats simultaneously hitting pos=0, <W, crossing W, and >=W."""
    T = len(cells_np)
    W = actor.window
    dev = actor.embed_key.device
    legal = masks_np.astype(bool)

    N_seats = 6
    ck, cv, pos = actor.allocate_kv_cache(N_seats)
    # Poison slot 4 with random values before starting at pos=0 to verify O(1) reset safety
    ck[:, 4].normal_()
    cv[:, 4].normal_()

    kv_slots_map = [4, 1, 5, 2]

    # Build schedules guaranteed to hit (pos==0, 0<pos<W, pos<W<pos+m, pos>=W) in one batch
    # Works for any W >= 4 and T >= W + 6 (both W=4 synthetic and W=128 real weights).
    cross_start = max(1, W - 3)
    mid_start = max(1, W // 3)
    post_start = W + 2
    cross_m = min(7, T - cross_start)

    def _split_to_target(target: int, n_steps: int) -> list[int]:
        if target <= 0 or n_steps <= 0:
            return [0] * n_steps
        base, rem = divmod(target, n_steps)
        return [base + (1 if i < rem else 0) for i in range(n_steps)]

    prefix_steps = 4
    s0_pre = _split_to_target(cross_start, prefix_steps)
    s1_pre = [0] * prefix_steps
    s2_pre = _split_to_target(mid_start, prefix_steps)
    s3_pre = _split_to_target(min(post_start, T - 2), prefix_steps)

    schedules: list[list[int]] = [
        s0_pre + [cross_m],
        s1_pre + [min(3, T)],
        s2_pre + [min(max(1, W - mid_start), T - mid_start)],
        s3_pre + [min(2, T - sum(s3_pre))],
    ]
    rng = np.random.default_rng(12345)
    for si in range(4):
        tot = sum(schedules[si])
        while tot < T:
            take = min(int(rng.integers(1, max(3, min(12, W + 2)))), T - tot)
            schedules[si].append(take)
            tot += take

    cursors = [0, 0, 0, 0]
    got_seats = [np.empty((T, actor.actions), dtype=np.float32) for _ in range(4)]
    max_steps = max(len(s) for s in schedules)
    saw_mixed_boundary = False

    for step_i in range(max_steps):
        active_si: list[tuple[int, int, int]] = []
        batch_cells: list[np.ndarray] = []
        batch_masks: list[np.ndarray] = []
        cu = [0]
        last_idx: list[int] = []
        last_masks: list[np.ndarray] = []
        bp_m: list[tuple[int, int]] = []

        for si in range(4):
            m = schedules[si][step_i] if step_i < len(schedules[si]) else 0
            if m <= 0:
                continue
            cur = cursors[si]
            bp_m.append((cur, m))
            active_si.append((si, cur, m))
            batch_cells.append(cells_np[cur : cur + m])
            batch_masks.append(masks_np[cur : cur + m])
            cu.append(cu[-1] + m)
            last_idx.append(cu[-1] - 1)
            last_masks.append(masks_np[cur + m - 1])

        if not active_si:
            continue

        has_zero = any(bp == 0 for bp, _ in bp_m)
        has_mid = any(0 < bp < W and bp + m <= W for bp, m in bp_m)
        has_cross = any(bp < W < bp + m for bp, m in bp_m)
        has_post = any(bp >= W for bp, _ in bp_m)
        if has_zero and has_mid and has_cross and has_post:
            saw_mixed_boundary = True

        cells_cat = torch.from_numpy(np.concatenate(batch_cells, axis=0))
        masks_cat = torch.from_numpy(np.concatenate(batch_masks, axis=0))
        slots_t = torch.tensor([kv_slots_map[si] for si, _, _ in active_si], dtype=torch.int32, device=dev)
        cu_t = torch.tensor(cu, dtype=torch.int32, device=dev)

        # Verify read-only probe + decision-only `last_frame_indices` readout
        pos_before = pos.clone()
        lfi_t = torch.tensor(last_idx, dtype=torch.int32, device=dev)
        last_masks_t = torch.from_numpy(np.stack(last_masks, axis=0))
        lg_dec = actor.step_ragged(
            cells_cat,
            slots_t,
            cu_t,
            ck,
            cv,
            pos,
            last_frame_indices=lfi_t,
            legal_masks=last_masks_t,
            write_cache=False,
        ).cpu().numpy()
        assert torch.equal(pos, pos_before), "write_cache=False mutated pos!"

        # Commit full ragged batch
        lg_all = actor.step_ragged(
            cells_cat,
            slots_t,
            cu_t,
            ck,
            cv,
            pos,
            legal_masks=masks_cat,
            write_cache=True,
        ).cpu().numpy()

        for b_i, (si, cur, m) in enumerate(active_si):
            f0, f1 = cu[b_i], cu[b_i + 1]
            got_seats[si][cur : cur + m] = lg_all[f0:f1]
            frame_legal = legal[cur + m - 1]
            dec_diff = float(np.abs(lg_dec[b_i][frame_legal] - lg_all[f1 - 1][frame_legal]).max())
            assert dec_diff < tol_dec, f"last_frame_indices mismatch: {dec_diff} >= {tol_dec}"
            assert int(lg_dec[b_i].argmax()) == int(lg_all[f1 - 1].argmax())
            cursors[si] += m

    assert saw_mixed_boundary, "Schedule did not simultaneously cover pos=0, <W, cross-W, >=W!"
    for si in range(4):
        assert cursors[si] == T
        assert int(pos[kv_slots_map[si]].item()) == T
        assert np.array_equal(got_seats[si].argmax(axis=-1), ref_logits.argmax(axis=-1))
    return got_seats


# =============================================================================
# 1. Static AST Audit of Triton Kernels
# =============================================================================


def test_triton_ast_signature_audit() -> None:
    """Verify every `@triton.jit` kernel definition matches its launcher call 1-to-1."""
    src = (THIS_DIR / "triton_kv_attn.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="triton_kv_attn.py")

    kernels: dict[str, tuple[list[str], list[str]]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            is_jit = any(
                (isinstance(d, ast.Attribute) and d.attr == "jit")
                or (isinstance(d, ast.Name) and d.id == "jit")
                for d in node.decorator_list
            )
            if is_jit:
                pos_args = []
                constexpr_args = []
                for a in node.args.args:
                    ann = ast.unparse(a.annotation) if a.annotation else ""
                    if "constexpr" in ann:
                        constexpr_args.append(a.arg)
                    else:
                        pos_args.append(a.arg)
                kernels[node.name] = (pos_args, constexpr_args)

    assert len(kernels) == 5, f"Expected 5 Triton kernels, found {list(kernels.keys())}"

    launches = 0
    launch_meta_kw = {"num_warps", "num_stages", "num_ctas", "maxnreg"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
            if isinstance(node.func.value, ast.Name) and node.func.value.id in kernels:
                kname = node.func.value.id
                pos_params, const_params = kernels[kname]
                n_pos_call = len(node.args)
                kw_call = {kw.arg for kw in node.keywords if kw.arg not in launch_meta_kw}
                assert n_pos_call == len(pos_params), (
                    f"{kname}: expected {len(pos_params)} positional args ({pos_params}), got {n_pos_call}"
                )
                assert kw_call == set(const_params), (
                    f"{kname}: constexpr mismatch: expected {set(const_params)}, got {kw_call}"
                )
                launches += 1
    assert launches == len(kernels), f"Expected {len(kernels)} launches, checked {launches}"


# =============================================================================
# 2. NaN-Poisoned Stale-Ring Stress Test (4P, 3P, Non-Pow2 W)
# =============================================================================


@_parametrize(
    "K,t_kv,t_group,W,hd",
    [
        (39, 2, 3, 128, 64),  # 4P production geometry
        (31, 2, 3, 128, 64),  # 3P production geometry
        (31, 2, 3, 12, 16),   # Non-power-of-2 window fallback geometry
    ],
)
@_parametrize("device,dtype", _available_device_dtypes())
def test_paged_ring_attn_nan_poisoned(
    K: int,
    t_kv: int,
    t_group: int,
    W: int,
    hd: int,
    device: str,
    dtype: torch.dtype,
) -> None:
    """Verify ring-KV attention with NaN-poisoned stale slots across all wrap boundaries."""
    torch.manual_seed(42)
    dev = torch.device(device)
    N_seats = 10

    # 7 simultaneous seats hitting base_pos=0, <W, crossing W, exact W, >W with M>W, and M=0
    seat_specs = [
        (7, 0, 1),
        (2, 0, 5),
        (9, min(37, max(1, W // 3)), 8),
        (1, max(1, W - 3), 7),
        (5, W, 5),
        (3, W + 67, W + 12),
        (8, W // 2, 0),
    ]

    # Poison entire cache with NaN; populate ONLY valid past slots [0, min(b_pos, W))
    ck_init = torch.full((N_seats, K, t_kv, W, hd), float("nan"), dtype=dtype, device=dev)
    cv_init = torch.full((N_seats, K, t_kv, W, hd), float("nan"), dtype=dtype, device=dev)
    for kv_slot, b_pos, _ in seat_specs:
        past_n = min(b_pos, W)
        if past_n > 0:
            ck_init[kv_slot, :, :, :past_n, :] = torch.randn((K, t_kv, past_n, hd), device=dev).to(dtype)
            cv_init[kv_slot, :, :, :past_n, :] = torch.randn((K, t_kv, past_n, hd), device=dev).to(dtype)

    cu_list = [0]
    for _, _, m in seat_specs:
        cu_list.append(cu_list[-1] + m)
    N_frames = cu_list[-1]

    q = torch.randn((N_frames, K, t_kv, t_group, hd), device=dev).to(dtype)
    k_new = torch.randn((N_frames, K, t_kv, hd), device=dev).to(dtype)
    # Intentionally non-contiguous strided v_new mirroring zero-copy slice of qkv
    q_dim = t_kv * t_group * hd
    kv_dim = t_kv * hd
    qkv_parent = torch.randn((N_frames, K, q_dim + 2 * kv_dim), device=dev).to(dtype)
    v_new = qkv_parent[:, :, q_dim + kv_dim :].view(N_frames, K, t_kv, hd)
    assert not v_new.is_contiguous()

    seat_slots = torch.tensor([s[0] for s in seat_specs], dtype=torch.int32, device=dev)
    cu_seqlens = torch.tensor(cu_list, dtype=torch.int32, device=dev)
    base_pos = torch.tensor([s[1] for s in seat_specs], dtype=torch.int32, device=dev)

    # 1. Read-only probe (write_cache=False) must produce 0 NaNs and leave caches untouched
    ck_ref = ck_init.clone()
    cv_ref = cv_init.clone()
    ck_ring = ck_init.clone()
    cv_ring = cv_init.clone()
    out_probe_ref = paged_multiframe_temporal_attn_ref(
        q, k_new, v_new, ck_ref, cv_ref, seat_slots, cu_seqlens, base_pos, write_cache=False
    )
    out_probe_ring = paged_multiframe_temporal_attn_ring_ref(
        q, k_new, v_new, ck_ring, cv_ring, seat_slots, cu_seqlens, base_pos, write_cache=False
    )
    assert not torch.isnan(out_probe_ref).any()
    assert not torch.isnan(out_probe_ring).any()
    assert torch.equal(ck_ref.nan_to_num(-999.0), ck_init.nan_to_num(-999.0))
    assert torch.equal(ck_ring.nan_to_num(-999.0), ck_init.nan_to_num(-999.0))

    # 2. Live commit (write_cache=True): compare exact chronological ref vs ring_ref
    out_ref = paged_multiframe_temporal_attn_ref(
        q, k_new, v_new, ck_ref, cv_ref, seat_slots, cu_seqlens, base_pos, write_cache=True
    )
    out_ring = paged_multiframe_temporal_attn_ring_ref(
        q, k_new, v_new, ck_ring, cv_ring, seat_slots, cu_seqlens, base_pos, write_cache=True
    )
    assert not torch.isnan(out_ref).any()
    assert not torch.isnan(out_ring).any()

    tol = 2e-5 if dtype == torch.float32 else 2.5e-2
    max_diff = (out_ref.float() - out_ring.float()).abs().max().item()
    assert max_diff < tol, f"ring_ref vs ref mismatch: {max_diff} >= {tol}"
    assert torch.equal(ck_ref.nan_to_num(-999.0), ck_ring.nan_to_num(-999.0))
    assert torch.equal(cv_ref.nan_to_num(-999.0), cv_ring.nan_to_num(-999.0))

    # 3. On CUDA with Triton, verify dispatcher (uses Triton for pow2 W, fallback for non-pow2 W)
    if HAS_TRITON and dev.type == "cuda":
        ck_tr = ck_init.clone()
        cv_tr = cv_init.clone()
        out_tr = paged_multiframe_temporal_attn(
            q, k_new, v_new, ck_tr, cv_tr, seat_slots, cu_seqlens, base_pos, write_cache=True, use_triton=True
        )
        assert not torch.isnan(out_tr).any()
        tr_diff = (out_ref.float() - out_tr.float()).abs().max().item()
        assert tr_diff < tol, f"Triton vs ref mismatch: {tr_diff} >= {tol}"
        assert torch.equal(ck_ref.nan_to_num(-999.0), ck_tr.nan_to_num(-999.0))
        assert torch.equal(cv_ref.nan_to_num(-999.0), cv_tr.nan_to_num(-999.0))


# =============================================================================
# 3. Individual CUDA Triton Kernel Parity (4P + 3P)
# =============================================================================


@_parametrize("K,slots,cell_vocab", [(39, 72, 1451), (31, 60, 1265)])
def test_triton_auxiliary_kernels_cuda(K: int, slots: int, cell_vocab: int) -> None:
    """Verify build_frame_pos, embed, spatial QK-norm+MHA, and temporal QK-norm+RoPE on CUDA."""
    if not (HAS_TRITON and torch.cuda.is_available()):
        if pytest is not None:
            pytest.skip("CUDA + Triton required")
        return

    torch.manual_seed(7)
    dev = torch.device("cuda")

    # build_frame_pos
    bp = torch.tensor([0, 37, 125, 195, 12], dtype=torch.int32, device=dev)
    cu = torch.tensor([0, 1, 9, 16, 156, 156], dtype=torch.int32, device=dev)
    assert torch.equal(build_frame_pos(bp, cu, 156, use_triton=False), build_frame_pos(bp, cu, 156, use_triton=True))

    # fused_embed_cells
    cells = torch.randint(-1, cell_vocab, (16, K, slots), dtype=torch.int16, device=dev)
    ec = torch.cat([torch.zeros(1, 512, device=dev), torch.randn(cell_vocab, 512, device=dev) * 0.1], dim=0)
    ek = torch.randn(K, 512, device=dev) * 0.1
    ang = torch.randn(256, device=dev)
    c_v, s_v = torch.cos(ang), torch.sin(ang)
    em_ref = fused_embed_cells(cells, ec, ek, c_v, s_v, torch.bfloat16, use_triton=False)
    em_tr = fused_embed_cells(cells, ec, ek, c_v, s_v, torch.bfloat16, use_triton=True)
    assert (em_ref.float() - em_tr.float()).abs().max().item() < 2e-2

    # fused_spatial_qknorm_attn (covers both K=39 -> K_PAD=64 and K=31 -> K_PAD=32)
    qkv_s = torch.randn(16, K, 768, dtype=torch.bfloat16, device=dev)
    qn_s = torch.randn(64, dtype=torch.float32, device=dev)
    kn_s = torch.randn(64, dtype=torch.float32, device=dev)
    sp_ref = fused_spatial_qknorm_attn(qkv_s, qn_s, kn_s, 1e-6, 4, use_triton=False)
    sp_tr = fused_spatial_qknorm_attn(qkv_s, qn_s, kn_s, 1e-6, 4, use_triton=True)
    assert (sp_ref.float() - sp_tr.float()).abs().max().item() < 3e-2

    # fused_temporal_qknorm_rope (with zero-copy v_new check)
    qkv_t = torch.randn(16, K, 640, dtype=torch.bfloat16, device=dev)
    fpos = torch.arange(120, 136, dtype=torch.int32, device=dev)
    inv_f = (1.0 / (10000.0 ** (torch.arange(32, dtype=torch.float64) / 32.0))).float().to(dev)
    q_r, k_r, v_r = fused_temporal_qknorm_rope(qkv_t, qn_s, kn_s, fpos, inv_f, 1e-6, use_triton=False)
    q_t, k_t, v_t = fused_temporal_qknorm_rope(qkv_t, qn_s, kn_s, fpos, inv_f, 1e-6, use_triton=True)
    assert (q_r.float() - q_t.float()).abs().max().item() < 3e-2
    assert (k_r.float() - k_t.float()).abs().max().item() < 3e-2
    assert torch.equal(v_r, v_t) and v_t.data_ptr() == qkv_t[:, :, 512:].data_ptr()


# =============================================================================
# 4. Synthetic 4P & 3P Package Self-Consistency (Works Without libmikiri_c!)
# =============================================================================


@_parametrize("players,matrix_dtype", [(4, "fp32"), (3, "bf16"), (4, "bf16")])
@_parametrize("device,dtype", _available_device_dtypes())
def test_synthetic_package_pure_pytorch_consistency(
    players: int,
    matrix_dtype: str,
    device: str,
    dtype: torch.dtype,
) -> None:
    """Verify T=1, M=5, full-chunk, staggered ragged, ring_ref, and micro-batched argmax."""
    from packages import manifest, package

    raw = package(manifest(players, matrix_dtype=matrix_dtype, outcome=False))
    actor = MikiriTorchActor.from_bytes(raw, device=device, dtype=dtype)
    dev = torch.device(device)

    T = actor.window * 3 + 2  # 14 frames crossing window=4 multiple times
    cells_np, masks_np = _build_synthetic_sequence(
        actor.keys, actor.slots, actor.actions, actor.cell_vocab, actor.tile_keys, actor.tile_families, T
    )
    legal = masks_np.astype(bool)
    tol = 2e-5 if dtype == torch.float32 else 5e-2

    # Reference: sequential T=1 via step_batch
    ck, cv, pos = actor.allocate_kv_cache(1)
    sidx = torch.zeros(1, dtype=torch.int32, device=dev)
    got_t1 = np.empty((T, actor.actions), dtype=np.float32)
    for t in range(T):
        lg = actor.step_batch(
            torch.from_numpy(cells_np[t : t + 1]), sidx, ck, cv, pos,
            legal_masks=torch.from_numpy(masks_np[t : t + 1]),
        )
        got_t1[t] = lg[0].cpu().numpy()
    assert int(pos[0].item()) == T

    # Fixed chunks M=5 (crosses window=4 mid-chunk)
    ck, cv, pos = actor.allocate_kv_cache(1)
    got_m5 = np.empty((T, actor.actions), dtype=np.float32)
    for start in range(0, T, 5):
        end = min(start + 5, T)
        cu = torch.tensor([0, end - start], dtype=torch.int32, device=dev)
        lg = actor.step_ragged(
            torch.from_numpy(cells_np[start:end]), sidx, cu, ck, cv, pos,
            legal_masks=torch.from_numpy(masks_np[start:end]),
        )
        got_m5[start:end] = lg.cpu().numpy()
    assert float(np.abs(got_m5[legal] - got_t1[legal]).max()) < tol
    assert np.array_equal(got_m5.argmax(axis=-1), got_t1.argmax(axis=-1))

    # Full sequence in 1 single chunk (M=14 > window=4)
    ck, cv, pos = actor.allocate_kv_cache(1)
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
    got_full = actor.step_ragged(
        torch.from_numpy(cells_np), sidx, cu, ck, cv, pos, legal_masks=torch.from_numpy(masks_np)
    ).cpu().numpy()
    assert float(np.abs(got_full[legal] - got_t1[legal]).max()) < tol
    assert np.array_equal(got_full.argmax(axis=-1), got_t1.argmax(axis=-1))

    # Staggered multi-seat ragged chunks crossing window=4 simultaneously
    got_seats = _run_staggered_ragged_schedule(actor, cells_np, masks_np, got_t1, tol_dec=tol)
    for seat_out in got_seats:
        assert float(np.abs(seat_out[legal] - got_t1[legal]).max()) < tol

    # Ring-ref formula mirror + static bucket padding
    actor._use_ring_ref_on_fallback = True
    actor._buckets = (8, 16)
    ck, cv, pos = actor.allocate_kv_cache(1)
    got_ring = np.empty((T, actor.actions), dtype=np.float32)
    for start in range(0, T, 5):
        end = min(start + 5, T)
        cu = torch.tensor([0, end - start], dtype=torch.int32, device=dev)
        got_ring[start:end] = actor.step_ragged(
            torch.from_numpy(cells_np[start:end]), sidx, cu, ck, cv, pos,
            legal_masks=torch.from_numpy(masks_np[start:end]),
        ).cpu().numpy()
    actor._use_ring_ref_on_fallback = False
    actor._buckets = None
    assert float(np.abs(got_ring[legal] - got_t1[legal]).max()) < tol
    assert np.array_equal(got_ring.argmax(axis=-1), got_t1.argmax(axis=-1))

    # step_ragged_best_vocab with forced micro-batching (max_micro_batch_frames=4 across 4 seats)
    ck, cv, pos = actor.allocate_kv_cache(4)
    lens = [3, 5, 2, 6]
    cells_cat = np.concatenate([cells_np[:m] for m in lens], axis=0)
    masks_last = np.stack([masks_np[m - 1] for m in lens], axis=0)
    cu_np = np.array([0, 3, 8, 10, 16], dtype=np.int32)
    slots_np = np.array([2, 0, 3, 1], dtype=np.int32)
    best_ids = actor.step_ragged_best_vocab(
        cells_cat, slots_np, cu_np, masks_last, ck, cv, pos, max_micro_batch_frames=4
    ).cpu().numpy()
    dec_limit = actor.tile_keys * actor.tile_families + min(2, actor.global_actions)
    expected_ids = np.array([int(got_t1[m - 1, :dec_limit].argmax()) for m in lens], dtype=np.int32)
    assert np.array_equal(best_ids, expected_ids)
    for slot, m in zip(slots_np.tolist(), lens):
        assert int(pos[slot].item()) == m


def test_empty_batches_auto_dtype_and_file_load(tmp_path: Path) -> None:
    """Verify `from_file`, auto-dtype selection, empty inputs, and shape validation."""
    from packages import manifest, package

    raw_4p = package(manifest(4, matrix_dtype="fp32", outcome=False))
    raw_3p = package(manifest(3, matrix_dtype="bf16", outcome=False))

    p4 = tmp_path / "model_4p.safetensors"
    p4.write_bytes(raw_4p)

    a4 = MikiriTorchActor.from_file(p4, device="cpu", dtype=None)
    assert a4.compute_dtype == torch.float32
    assert (a4.keys, a4.slots, a4.actions) == (39, 72, 684)

    a3 = MikiriTorchActor.from_bytes(raw_3p, device="cpu", dtype=None)
    assert a3.compute_dtype == torch.bfloat16
    assert (a3.keys, a3.slots, a3.actions) == (31, 60, 409)

    ck, cv, pos = a4.allocate_kv_cache(2)
    empty_cells = torch.empty((0, a4.keys, a4.slots), dtype=torch.int16)
    empty_slots = torch.empty((0,), dtype=torch.int32)
    empty_cu = torch.zeros((1,), dtype=torch.int32)
    out_empty = a4.step_ragged(empty_cells, empty_slots, empty_cu, ck, cv, pos)
    assert out_empty.shape == (0, a4.actions)

    empty_masks = torch.empty((0, a4.actions), dtype=torch.uint8)
    best_empty = a4.step_ragged_best_vocab(empty_cells, empty_slots, empty_cu, empty_masks, ck, cv, pos)
    assert best_empty.shape == (0,) and best_empty.dtype == torch.int32

    # Empty last_frame_indices with non-empty frames still advances cache when write_cache=True
    one_cell = torch.full((1, a4.keys, a4.slots), -1, dtype=torch.int16)
    out_no_dec = a4.step_ragged(
        one_cell,
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        ck, cv, pos,
        last_frame_indices=torch.empty((0,), dtype=torch.int32),
        write_cache=True,
    )
    assert out_no_dec.shape == (0, a4.actions)
    assert int(pos[0].item()) == 1

    # Shape validation rejects mismatched 3P cells fed into a 4P model
    bad_cells = torch.full((1, a3.keys, a3.slots), -1, dtype=torch.int16)
    if pytest is not None:
        with pytest.raises(ValueError, match="Expected cells shape"):
            a4.step_batch(bad_cells, torch.tensor([0], dtype=torch.int32), ck, cv, pos)


# =============================================================================
# 5. Synthetic 4P & 3P Parity Directly Against Official `libmikiri_c`
# =============================================================================


@_parametrize("players,matrix_dtype", [(4, "fp32"), (3, "bf16"), (4, "bf16")])
@_parametrize("device,dtype", _available_device_dtypes())
def test_synthetic_package_parity_vs_libmikiri_c(
    players: int,
    matrix_dtype: str,
    device: str,
    dtype: torch.dtype,
) -> None:
    """Verify exact logit and top-1 parity against `libmikiri_c` for 4P and 3P packages."""
    lib_path = _detect_libmikiri_c()
    if lib_path is None:
        if pytest is not None:
            pytest.skip("libmikiri_c not found; set MIKIRI_LIB to enable C++ parity tests")
        return

    from mikiri import MikiriLibrary
    from packages import manifest, package

    raw = package(manifest(players, matrix_dtype=matrix_dtype, outcome=False))
    c_lib = MikiriLibrary(lib_path)
    c_model = c_lib.load_bytes(raw)
    try:
        info = c_model.info
        T = info.window * 3 + 2  # 14 frames crossing window=4 wraparound
        cells_np, masks_np = _build_synthetic_sequence(
            info.keys, info.slots, info.actions, info.cell_vocab, info.tile_keys, info.tile_families, T
        )
        legal = masks_np.astype(bool)

        ring = c_model.new_ring()
        ref_logits = c_model.advance(ring, cells_np, masks_np).logits
        ring.close()
    finally:
        c_model.close()

    actor = MikiriTorchActor.from_bytes(raw, device=device, dtype=dtype)
    dev = torch.device(device)
    # In FP32 mode, MikiriTorchActor matches libmikiri_c FP32 compute (including BF16 KV rounding) to ~1e-5.
    # In native BF16 mode, BF16 matmul activations vs C++ FP32 activations remain well within 0.15 logit diff.
    tol = 2e-4 if dtype == torch.float32 else 0.25

    # 1. T=1 sequential via step_batch
    ck, cv, pos = actor.allocate_kv_cache(1)
    sidx = torch.zeros(1, dtype=torch.int32, device=dev)
    got_t1 = np.empty((T, actor.actions), dtype=np.float32)
    for t in range(T):
        got_t1[t] = actor.step_batch(
            torch.from_numpy(cells_np[t : t + 1]), sidx, ck, cv, pos,
            legal_masks=torch.from_numpy(masks_np[t : t + 1]),
        )[0].cpu().numpy()
    assert float(np.abs(got_t1[legal] - ref_logits[legal]).max()) < tol
    assert np.array_equal(got_t1.argmax(axis=-1), ref_logits.argmax(axis=-1))

    # 2. Fixed chunks M=5 crossing window=4 mid-chunk
    ck, cv, pos = actor.allocate_kv_cache(1)
    got_m5 = np.empty((T, actor.actions), dtype=np.float32)
    for start in range(0, T, 5):
        end = min(start + 5, T)
        cu = torch.tensor([0, end - start], dtype=torch.int32, device=dev)
        got_m5[start:end] = actor.step_ragged(
            torch.from_numpy(cells_np[start:end]), sidx, cu, ck, cv, pos,
            legal_masks=torch.from_numpy(masks_np[start:end]),
        ).cpu().numpy()
    assert float(np.abs(got_m5[legal] - ref_logits[legal]).max()) < tol
    assert np.array_equal(got_m5.argmax(axis=-1), ref_logits.argmax(axis=-1))

    # 3. Full sequence in one chunk (M=14 > window=4)
    ck, cv, pos = actor.allocate_kv_cache(1)
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
    got_full = actor.step_ragged(
        torch.from_numpy(cells_np), sidx, cu, ck, cv, pos, legal_masks=torch.from_numpy(masks_np)
    ).cpu().numpy()
    assert float(np.abs(got_full[legal] - ref_logits[legal]).max()) < tol
    assert np.array_equal(got_full.argmax(axis=-1), ref_logits.argmax(axis=-1))

    # 4. Multi-seat staggered ragged chunks crossing window=4 simultaneously
    got_seats = _run_staggered_ragged_schedule(actor, cells_np, masks_np, ref_logits, tol_dec=tol)
    for seat_out in got_seats:
        assert float(np.abs(seat_out[legal] - ref_logits[legal]).max()) < tol


# =============================================================================
# 6. Optional Standalone CLI Verifier & Benchmark for Real Model Weights
# =============================================================================


def _project_first_hand(
    lib_path: Path,
    replay_path: Path,
    players: int,
    seat: int,
    bot: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Project the first hand of an MJAI `.jsonl` or `.jsonl.gz` replay using `MikiriProjector`."""
    from mikiri import MikiriLibrary

    opener = gzip.open if str(replay_path).endswith(".gz") else open
    with opener(replay_path, "rt", encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]
    starts = [i for i, e in enumerate(events) if e.get("type") == "start_kyoku"]
    if not starts:
        raise ValueError(f"No start_kyoku event found in {replay_path}")
    hand_events = events[starts[0] : (starts[1] if len(starts) > 1 else len(events))]

    c_lib = MikiriLibrary(lib_path)
    proj = c_lib.new_projector(players=players, seat=seat, east_only=False, bot=bot)
    cells_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    try:
        for ev in hand_events:
            if ev.get("type") == "start_kyoku":
                ev = dict(ev, tehais=[h if o == seat else ["?"] * len(h) for o, h in enumerate(ev["tehais"])])
            elif ev.get("type") == "tsumo" and ev.get("actor") != seat:
                ev = dict(ev, pai="?")
            fr = proj.apply(ev)
            if fr is not None:
                cells_list.append(fr.cells)
                masks_list.append(fr.mask)
    finally:
        proj.close()
    return np.stack(cells_list), np.stack(masks_list)


def _report_parity(label: str, got: np.ndarray, ref: np.ndarray, legal: np.ndarray, window: int) -> tuple[float, float]:
    T = len(ref)
    diff = np.abs(got[legal] - ref[legal])
    pre_s = slice(0, min(window, T))
    post_s = slice(min(window, T), T)
    pre_max = float(np.abs(got[pre_s][legal[pre_s]] - ref[pre_s][legal[pre_s]]).max()) if legal[pre_s].any() else 0.0
    post_max = float(np.abs(got[post_s][legal[post_s]] - ref[post_s][legal[post_s]]).max()) if legal[post_s].any() else 0.0
    top_ref = ref.argmax(axis=-1)
    top_got = got.argmax(axis=-1)
    top_match = float((top_ref == top_got).mean() * 100.0)
    print(
        f"  [{label:36s}] max_diff={diff.max():.6f} (preW={pre_max:.6f}, postW={post_max:.6f}) "
        f"| mean_diff={diff.mean():.6f} | top1={top_match:.2f}% ({int((top_ref == top_got).sum())}/{T})",
        flush=True,
    )
    return float(diff.max()), top_match


def _cli_main() -> None:
    ap = argparse.ArgumentParser(description="Verify and benchmark MikiriTorchActor on real `mikiri_v1` weights.")
    ap.add_argument("--model", type=Path, required=True, help="Path to a `mikiri_v1` .safetensors/.mikiri package.")
    ap.add_argument("--lib", type=str, default=None, help="Path to libmikiri_c shared library (optional).")
    ap.add_argument("--replay-gz", type=Path, default=None, help="Optional MJAI .jsonl/.jsonl.gz replay to project.")
    ap.add_argument("--seat", type=int, default=0, help="Viewer seat index for --replay-gz (default: 0).")
    ap.add_argument("--bot", type=str, default="C", help="Bot ID for --replay-gz projection (default: C).")
    ap.add_argument("--ref-npz", type=Path, default=None, help="Optional reference .npz containing `logits`.")
    ap.add_argument("--frames", type=int, default=140, help="Synthetic frame count if --replay-gz is omitted.")
    ap.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="auto")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on dense super-stages.")
    ap.add_argument("--bench", action="store_true", help="Run throughput benchmark after verification.")
    args = ap.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device

    dtype_map: dict[str, Optional[torch.dtype]] = {"auto": None, "bf16": torch.bfloat16, "fp32": torch.float32}
    actor = MikiriTorchActor.from_file(args.model, device=device, dtype=dtype_map[args.dtype])
    if args.compile:
        actor.compile_blocks(mode="default", use_buckets=False, fullgraph=True)

    players = int(actor.meta.get("riichi", {}).get("players", 4))
    print(
        f"Loaded {args.model.name} ({actor.meta.get('encoding')}, {players}P, L={actor.layers}, "
        f"K={actor.keys}, W={actor.window}) on {device} ({actor.compute_dtype}) | HAS_TRITON={HAS_TRITON}",
        flush=True,
    )

    lib_path = _detect_libmikiri_c(args.lib)
    if args.replay_gz is not None:
        if lib_path is None:
            raise RuntimeError("--replay-gz requires --lib or MIKIRI_LIB pointing to libmikiri_c")
        cells_np, masks_np = _project_first_hand(lib_path, args.replay_gz, players, args.seat, args.bot)
        print(f"Projected {len(cells_np)} real frames from {args.replay_gz.name} (seat={args.seat}, bot={args.bot})", flush=True)
    else:
        cells_np, masks_np = _build_synthetic_sequence(
            actor.keys, actor.slots, actor.actions, actor.cell_vocab, actor.tile_keys, actor.tile_families, args.frames
        )
        print(f"Generated {len(cells_np)} synthetic frames (W={actor.window})", flush=True)

    T = len(cells_np)
    legal = masks_np.astype(bool)
    dev = torch.device(device)

    ref_logits: Optional[np.ndarray] = None
    if args.ref_npz is not None:
        ref_logits = np.load(args.ref_npz)["logits"]
        assert len(ref_logits) == T, f"ref_npz has {len(ref_logits)} frames, projected {T}"
        print(f"Loaded reference logits {ref_logits.shape} from {args.ref_npz.name}", flush=True)

    c_logits: Optional[np.ndarray] = None
    if lib_path is not None:
        from mikiri import MikiriLibrary

        t0 = time.perf_counter()
        c_lib = MikiriLibrary(lib_path)
        c_model = c_lib.load_file(args.model)
        try:
            ring = c_model.new_ring()
            c_logits = c_model.advance(ring, cells_np, masks_np).logits
            ring.close()
        finally:
            c_model.close()
        dt_c = time.perf_counter() - t0
        print(f"Computed libmikiri_c reference ({T} frames in {dt_c:.2f}s)", flush=True)
        if ref_logits is not None:
            _report_parity("libmikiri_c vs ref_npz", c_logits, ref_logits, legal, actor.window)

    target_ref = c_logits if c_logits is not None else ref_logits

    # Pattern A: T=1
    ck, cv, pos = actor.allocate_kv_cache(1)
    sidx = torch.zeros(1, dtype=torch.int32, device=dev)
    got_t1 = np.empty((T, actor.actions), dtype=np.float32)
    t0 = time.perf_counter()
    for t in range(T):
        got_t1[t] = actor.step_batch(
            torch.from_numpy(cells_np[t : t + 1]), sidx, ck, cv, pos,
            legal_masks=torch.from_numpy(masks_np[t : t + 1]),
        )[0].cpu().numpy()
    dt_t1 = time.perf_counter() - t0
    if target_ref is None:
        target_ref = got_t1
    _, top_a = _report_parity(f"Pattern A: T=1 ({dt_t1:.2f}s)", got_t1, target_ref, legal, actor.window)

    # Pattern B: M=5 chunks crossing W mid-chunk
    ck, cv, pos = actor.allocate_kv_cache(1)
    got_m5 = np.empty((T, actor.actions), dtype=np.float32)
    t0 = time.perf_counter()
    for start in range(0, T, 5):
        end = min(start + 5, T)
        cu = torch.tensor([0, end - start], dtype=torch.int32, device=dev)
        got_m5[start:end] = actor.step_ragged(
            torch.from_numpy(cells_np[start:end]), sidx, cu, ck, cv, pos,
            legal_masks=torch.from_numpy(masks_np[start:end]),
        ).cpu().numpy()
    dt_m5 = time.perf_counter() - t0
    _, top_b = _report_parity(f"Pattern B: M=5 ({dt_m5:.2f}s)", got_m5, target_ref, legal, actor.window)

    # Pattern C: Full hand in one chunk (M > W)
    ck, cv, pos = actor.allocate_kv_cache(1)
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
    t0 = time.perf_counter()
    got_full = actor.step_ragged(
        torch.from_numpy(cells_np), sidx, cu, ck, cv, pos, legal_masks=torch.from_numpy(masks_np)
    ).cpu().numpy()
    dt_full = time.perf_counter() - t0
    _, top_c = _report_parity(f"Pattern C: M={T} ({dt_full:.2f}s)", got_full, target_ref, legal, actor.window)

    # Pattern D: Multi-seat staggered ragged crossing W simultaneously
    tol_dec = 1e-3 if actor.compute_dtype == torch.float32 else 0.15
    got_seats = _run_staggered_ragged_schedule(actor, cells_np, masks_np, target_ref, tol_dec=tol_dec)
    for si, seat_out in enumerate(got_seats):
        _, top_s = _report_parity(f"Pattern D: Staggered seat {si}", seat_out, target_ref, legal, actor.window)
        assert top_s == 100.0

    # Pattern E: Ring-formula mirror + static bucket padding
    actor._use_ring_ref_on_fallback = True
    actor._buckets = (16, 32, 64)
    ck, cv, pos = actor.allocate_kv_cache(1)
    got_ring = np.empty((T, actor.actions), dtype=np.float32)
    for start in range(0, T, 5):
        end = min(start + 5, T)
        cu = torch.tensor([0, end - start], dtype=torch.int32, device=dev)
        got_ring[start:end] = actor.step_ragged(
            torch.from_numpy(cells_np[start:end]), sidx, cu, ck, cv, pos,
            legal_masks=torch.from_numpy(masks_np[start:end]),
        ).cpu().numpy()
    actor._use_ring_ref_on_fallback = False
    actor._buckets = None
    _, top_e = _report_parity("Pattern E: RingRef+Buckets M=5", got_ring, target_ref, legal, actor.window)

    assert top_a == 100.0 and top_b == 100.0 and top_c == 100.0 and top_e == 100.0
    print("ALL REAL-WEIGHT VERIFICATION CHECKS PASSED (100.00% top-1 match)!", flush=True)

    if args.bench:
        S_bench = 36
        M_bench = 6
        N_bench = S_bench * M_bench
        ck_b, cv_b, pos_b = actor.allocate_kv_cache(S_bench)
        c_b = torch.randint(-1, actor.cell_vocab, (N_bench, actor.keys, actor.slots), dtype=torch.int16, device=dev)
        m_b = torch.ones((S_bench, actor.actions), dtype=torch.uint8, device=dev)
        sidx_b = torch.arange(S_bench, dtype=torch.int32, device=dev)
        cu_b = torch.arange(0, N_bench + 1, M_bench, dtype=torch.int32, device=dev)
        lfi_b = cu_b[1:] - 1
        pos_init = torch.linspace(0, actor.window - 1, S_bench, device=dev).to(torch.int32)

        def _sync() -> None:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            elif dev.type == "mps":
                torch.mps.synchronize()

        for _ in range(3):
            pos_b.copy_(pos_init)
            actor.step_ragged(c_b, sidx_b, cu_b, ck_b, cv_b, pos_b, last_frame_indices=lfi_b, legal_masks=m_b)
        _sync()
        iters = 20 if dev.type == "cuda" else 5
        t0 = time.perf_counter()
        for _ in range(iters):
            pos_b.copy_(pos_init)
            actor.step_ragged(c_b, sidx_b, cu_b, ck_b, cv_b, pos_b, last_frame_indices=lfi_b, legal_masks=m_b)
        _sync()
        ms = (time.perf_counter() - t0) * 1e3 / iters
        fps = N_bench / (ms / 1e3)
        print(f"Benchmark (S={S_bench}, M={M_bench}, N_frames={N_bench}): {ms:.2f} ms -> {fps:,.0f} frames/s", flush=True)


if __name__ == "__main__":
    _cli_main()
