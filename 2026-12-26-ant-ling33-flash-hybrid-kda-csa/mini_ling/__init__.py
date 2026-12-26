"""Mini-Ling-3.3-Flash: Pure NumPy recreation of Ant Group Ling-3.3-flash.

Core capabilities recreated from inclusionAI/Ling-3.3-flash (MIT, 2026-12-25/26):
1. 7:1 Hybrid-Linear Attention (63 KDA + 9 CSA in 560B -> 7 KDA + 1 CSA here)
2. Kimi Delta Attention (KDA) with O(1) recurrent state & zero KV cache growth
3. Compressed Sparse Attention (CSA) with 4x Multi-Head Top-k Indexer & Low-Rank KV
4. Auxiliary-loss-free Sigmoid Sparse MoE (shared + routed experts with dynamic bias)
5. Visual Token Compression (2x2 spatial merge + salience pooling for multi-image TTFT)
"""

from .kda import KimiDeltaAttention, KDAState
from .csa import CompressedSparseAttention, FullCausalAttention, CSACache
from .moe import SigmoidSparseMoE
from .vision_compress import VisualTokenCompressor
from .model import MiniLingConfig, MiniLingModel

__all__ = [
    "KimiDeltaAttention",
    "KDAState",
    "CompressedSparseAttention",
    "FullCausalAttention",
    "CSACache",
    "SigmoidSparseMoE",
    "VisualTokenCompressor",
    "MiniLingConfig",
    "MiniLingModel",
]
