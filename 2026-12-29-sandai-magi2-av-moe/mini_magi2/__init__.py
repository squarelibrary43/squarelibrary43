"""Mini-MAGI-2: a free, local, hybrid audio-video architecture recreation."""
from .config import Magi2Config
from .moe_dit import MiniMagi2DiT

__all__ = ["Magi2Config", "MiniMagi2DiT"]
