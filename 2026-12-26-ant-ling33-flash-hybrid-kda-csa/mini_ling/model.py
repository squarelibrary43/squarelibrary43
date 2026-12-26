"""Mini-Ling-3.3-Flash: 8-Layer Hybrid-Linear MoE Model (7 KDA + 1 CSA).

Supports exact comparison of three layer schedules at the SAME model scale:
- hybrid_7_1: [1, 1, 1, 1, 1, 1, 1, 0]  (Ling-3.3-flash exact 7:1 KDA:CSA ratio)
- full_attn:  [0, 0, 0, 0, 0, 0, 0, 0]  (Dense Full Causal Attention baseline)
- pure_kda:   [1, 1, 1, 1, 1, 1, 1, 1]  (Pure Linear Attention baseline)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .kda import KimiDeltaAttention, KDAState
from .csa import CompressedSparseAttention, FullCausalAttention, CSACache, FullKVCache
from .moe import SigmoidSparseMoE


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight


@dataclass
class MiniLingConfig:
    d_model: int = 64
    n_heads: int = 4
    layer_group_size: tuple[int, ...] = (1, 1, 1, 1, 1, 1, 1, 0)  # 1=KDA, 0=CSA/Full
    use_csa_indexer: bool = True
    kv_lora_rank: int = 16
    n_indexer_heads: int = 4
    d_indexer: int = 16
    indexer_compression_ratio: int = 4
    indexer_top_k: int = 32
    local_window: int = 16
    use_moe: bool = True
    n_experts: int = 8
    top_k_experts: int = 2
    d_expert: int = 48
    seed: int = 42


@dataclass
class LayerBlock:
    layer_type: str  # "kda", "csa", or "full"
    norm1_w: np.ndarray
    norm2_w: np.ndarray
    attn: KimiDeltaAttention | CompressedSparseAttention | FullCausalAttention
    ffn: SigmoidSparseMoE


@dataclass
class ModelCache:
    layer_states: list[KDAState | CSACache | FullKVCache] = field(default_factory=list)

    @property
    def total_nbytes(self) -> int:
        return sum(s.nbytes for s in self.layer_states)

    @property
    def kv_only_nbytes(self) -> int:
        return sum(s.nbytes for s in self.layer_states if isinstance(s, (CSACache, FullKVCache)))

    @property
    def recurrent_state_nbytes(self) -> int:
        return sum(s.nbytes for s in self.layer_states if isinstance(s, KDAState))


class MiniLingModel:
    """Pure NumPy 8-layer Hybrid-Linear MoE Transformer."""

    def __init__(self, cfg: MiniLingConfig) -> None:
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        self.layers: list[LayerBlock] = []

        for flag in cfg.layer_group_size:
            norm1 = np.ones((cfg.d_model,), dtype=np.float32)
            norm2 = np.ones((cfg.d_model,), dtype=np.float32)
            if flag == 1:
                attn = KimiDeltaAttention(cfg.d_model, cfg.n_heads, rng=rng, use_qk_norm=True)
                ltype = "kda"
            elif cfg.use_csa_indexer:
                attn = CompressedSparseAttention(
                    cfg.d_model,
                    cfg.n_heads,
                    rng=rng,
                    kv_lora_rank=cfg.kv_lora_rank,
                    n_indexer_heads=cfg.n_indexer_heads,
                    d_indexer=cfg.d_indexer,
                    compression_ratio=cfg.indexer_compression_ratio,
                    top_k_tokens=cfg.indexer_top_k,
                    local_window=cfg.local_window,
                    use_qk_norm=True,
                )
                ltype = "csa"
            else:
                attn = FullCausalAttention(cfg.d_model, cfg.n_heads, rng=rng, use_qk_norm=True)
                ltype = "full"

            ffn = SigmoidSparseMoE(
                d_model=cfg.d_model,
                d_expert=cfg.d_expert,
                n_experts=cfg.n_experts,
                top_k=cfg.top_k_experts,
                rng=rng,
            )
            self.layers.append(LayerBlock(ltype, norm1, norm2, attn, ffn))

        self.final_norm_w = np.ones((cfg.d_model,), dtype=np.float32)

    def prefill(self, x: np.ndarray) -> tuple[np.ndarray, ModelCache]:
        """Prefill hidden states x: (T, d_model) -> (h: (T, d_model), cache)."""
        h = x.astype(np.float32, copy=False)
        states = []
        for blk in self.layers:
            xn = rms_norm(h, blk.norm1_w)
            if isinstance(blk.attn, KimiDeltaAttention):
                attn_out, st = blk.attn.forward_sequence(xn)
            else:
                attn_out, st = blk.attn.prefill(xn)
            h = h + attn_out
            ffn_out, _ = blk.ffn.forward(rms_norm(h, blk.norm2_w))
            h = h + ffn_out
            states.append(st)
        return rms_norm(h, self.final_norm_w), ModelCache(layer_states=states)

    def decode_step(self, x_t: np.ndarray, cache: ModelCache) -> tuple[np.ndarray, ModelCache]:
        """Autoregressive single-token decode step."""
        h = x_t.astype(np.float32, copy=False)
        new_states = []
        for blk, st in zip(self.layers, cache.layer_states):
            xn = rms_norm(h, blk.norm1_w)
            attn_out, nst = blk.attn.step(xn, st)
            h = h + attn_out
            ffn_out, _ = blk.ffn.forward(rms_norm(h, blk.norm2_w))
            h = h + ffn_out
            new_states.append(nst)
        return rms_norm(h, self.final_norm_w), ModelCache(layer_states=new_states)
