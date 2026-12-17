"""Optional PyTorch + Triton GPU-batched Actor runtime for Mikiri.

Provides a native BF16/FP32 batched inference engine (`MikiriTorchActor`) and
fused Triton CUDA kernels with exact PyTorch CPU/MPS fallbacks for both
four-player (`riichi-4p-2612`) and three-player (`riichi-3p-2612`) `mikiri_v1`
packages.
"""

from .mikiri_torch_gpu import DEFAULT_BUCKETS, MikiriTorchActor
from .triton_kv_attn import (
    HAS_TRITON,
    build_frame_pos,
    fused_embed_cells,
    fused_spatial_qknorm_attn,
    fused_temporal_qknorm_rope,
    paged_multiframe_temporal_attn,
)

__all__ = [
    "MikiriTorchActor",
    "HAS_TRITON",
    "DEFAULT_BUCKETS",
    "paged_multiframe_temporal_attn",
    "fused_temporal_qknorm_rope",
    "fused_embed_cells",
    "fused_spatial_qknorm_attn",
    "build_frame_pos",
]
