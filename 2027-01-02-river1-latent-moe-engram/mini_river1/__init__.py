"""Mini-River-1: Local CPU recreation of River-1-Base's core architectural mechanisms."""

from .config import MiniRiver1Config
from .dsmhc import DSMHC, sinkhorn_knopp
from .engram import EngramMemory
from .latent_moe import LatentMoE
from .attention import HybridAttention, clipped_ssmax_scale, apply_xsa
from .model import MiniRiver1LM

__all__ = [
    "MiniRiver1Config",
    "DSMHC",
    "sinkhorn_knopp",
    "EngramMemory",
    "LatentMoE",
    "HybridAttention",
    "clipped_ssmax_scale",
    "apply_xsa",
    "MiniRiver1LM",
]
