"""Configuration for Mini-River-1 and River-1-Base scaling calculators."""

from dataclasses import dataclass


@dataclass
class MiniRiver1Config:
    vocab_size: int = 96
    d_model: int = 64
    d_latent: int = 32          # Half-width latent MoE space (2x dispatch reduction)
    n_layers: int = 4           # 3 local sliding-window GQA + 1 global MLA (3:1 ratio)
    n_heads: int = 4
    n_kv_heads: int = 2         # GQA for local layers
    d_mla_latent: int = 16      # Projected MLA KV latent dim for global layers
    window_size: int = 8        # Local sliding window W (River-1 uses W=2048)
    n_experts: int = 16         # Routed experts per layer (River-1 uses 1536)
    top_k: int = 2              # Active routed experts per token (River-1 uses 16)
    d_expert_hidden: int = 48   # SwiGLU hidden dim per expert
    n_streams: int = 4          # 4-stream DS-mHC residual streams
    sinkhorn_steps: int = 20    # 20-step Sinkhorn-Knopp projection
    use_engram: bool = True
    engram_layers: tuple[int, ...] = (0, 2)  # Early & mid layers (River-1: L1, L30)
    engram_primes: tuple[int, int, int] = (257, 509, 1009)  # 2-, 3-, 4-gram prime tables
    engram_dim: int = 16
    use_xsa: bool = True        # Exclusive Self-Attention
    use_ssmax: bool = True      # Global NoPE + Clipped 10th-root SSMax
    use_latent_moe: bool = True # Compress to d_latent before expert dispatch
    routing_mode: str = "loss_free"  # "loss_free" | "aux_loss" | "none"
    bias_lr: float = 0.05       # FP32 histogram bias update step size
    aux_loss_coef: float = 0.05 # Only used when routing_mode == "aux_loss"
    use_dsmhc: bool = True      # 4-stream doubly-stochastic hyper-connections
    seed: int = 42

    def layer_is_global(self, layer_idx: int) -> bool:
        """3:1 hybrid schedule: every 4th block plus the final layer is global MLA."""
        return ((layer_idx + 1) % 4 == 0) or (layer_idx == self.n_layers - 1)


def river1_kv_cache_bytes_per_token(
    d_mla_latent: int = 512,
    n_kv_heads_gqa: int = 32,
    head_dim: int = 128,
) -> dict[str, float]:
    """Compare River-1-Base FP8 Projected MLA global KV cache vs standard GQA."""
    # River-1-Base: 512B FP8 latent + 64B FP16 norm scales = 576 B/token/global-layer
    mla_fp8_bytes = d_mla_latent * 1 + 64
    # Standard 32-KV-head FP8 GQA: K + V = 2 * 32 * 128 * 1 = 8192 B/token/layer
    gqa_fp8_bytes = 2 * n_kv_heads_gqa * head_dim * 1
    return {
        "mla_fp8_bytes_per_token": float(mla_fp8_bytes),
        "gqa_fp8_bytes_per_token": float(gqa_fp8_bytes),
        "compression_ratio": float(gqa_fp8_bytes) / float(mla_fp8_bytes),
    }


def latent_moe_dispatch_savings(d_model: int = 8192, d_latent: int = 4096) -> dict[str, float]:
    """Compare all-to-all token dispatch bytes for full-width vs latent-space MoE."""
    return {
        "full_width_dim": float(d_model),
        "latent_dim": float(d_latent),
        "traffic_reduction_ratio": float(d_model) / float(d_latent),
        "traffic_saved_pct": (1.0 - float(d_latent) / float(d_model)) * 100.0,
    }
