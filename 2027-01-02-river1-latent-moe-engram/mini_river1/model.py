"""Full Mini-River-1 Language Model combining:
- 4-Stream Doubly-Stochastic Hyper-Connections (DS-mHC)
- Engram Conditional Memory (2-, 3-, 4-gram prime-hash tables + smooth gate)
- 3:1 Hybrid Attention (Local Sliding-Window GQA + Global Projected MLA with NoPE + Clipped SSMax + XSA)
- All-Layer Latent MoE with Loss-Free FP32 Histogram Routing
"""

from __future__ import annotations
import numpy as np

from .config import MiniRiver1Config
from .dsmhc import DSMHC
from .engram import EngramMemory
from .attention import HybridAttention
from .latent_moe import LatentMoE


class RMSNorm:
    """Standard RMSNorm with exact analytical backward."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        self.weight = np.ones(d_model, dtype=np.float64)
        self.eps = eps
        self.grads: dict[str, np.ndarray] = {}
        self._cache: dict = {}

    def params(self) -> dict[str, np.ndarray]:
        return {"weight": self.weight}

    def zero_grad(self) -> None:
        self.grads = {"weight": np.zeros_like(self.weight)}

    def forward(self, x: np.ndarray) -> np.ndarray:
        ms = np.mean(x * x, axis=-1, keepdims=True)
        inv_rms = 1.0 / np.sqrt(ms + self.eps)
        x_norm = x * inv_rms
        self._cache = {"x": x, "inv_rms": inv_rms, "x_norm": x_norm}
        return x_norm * self.weight

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        x = self._cache["x"]
        inv_rms = self._cache["inv_rms"]
        x_norm = self._cache["x_norm"]
        D = x.shape[-1]
        self.grads["weight"] += np.sum(d_out * x_norm, axis=(0, 1))
        d_xn = d_out * self.weight
        mean_dot = np.mean(d_xn * x_norm, axis=-1, keepdims=True)
        return inv_rms * (d_xn - x_norm * mean_dot)


class MiniRiver1Block:
    """One River-1 layer: optional Engram -> Attention -> Latent MoE with DS-mHC."""

    def __init__(self, cfg: MiniRiver1Config, layer_idx: int, rng: np.random.Generator):
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.is_global = cfg.layer_is_global(layer_idx)

        self.engram = (
            EngramMemory(cfg.d_model, primes=cfg.engram_primes, engram_dim=cfg.engram_dim, rng=rng)
            if (cfg.use_engram and layer_idx in cfg.engram_layers)
            else None
        )
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = HybridAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            d_mla_latent=cfg.d_mla_latent,
            window_size=cfg.window_size,
            is_global=self.is_global,
            use_xsa=cfg.use_xsa,
            use_ssmax=cfg.use_ssmax,
            rng=rng,
        )
        self.norm2 = RMSNorm(cfg.d_model)
        self.moe = LatentMoE(
            d_model=cfg.d_model,
            d_latent=cfg.d_latent,
            n_experts=cfg.n_experts,
            top_k=cfg.top_k,
            d_expert_hidden=cfg.d_expert_hidden,
            use_latent_moe=cfg.use_latent_moe,
            routing_mode=cfg.routing_mode,
            bias_lr=cfg.bias_lr,
            aux_loss_coef=cfg.aux_loss_coef,
            rng=rng,
        )
        if cfg.use_dsmhc:
            self.mhc_attn = DSMHC(cfg.n_streams, cfg.sinkhorn_steps, rng=rng)
            self.mhc_moe = DSMHC(cfg.n_streams, cfg.sinkhorn_steps, rng=rng)
        else:
            self.mhc_attn = None
            self.mhc_moe = None

    def submodules(self) -> list[tuple[str, object]]:
        mods: list[tuple[str, object]] = [
            ("norm1", self.norm1),
            ("attn", self.attn),
            ("norm2", self.norm2),
            ("moe", self.moe),
        ]
        if self.engram is not None:
            mods.append(("engram", self.engram))
        if self.mhc_attn is not None:
            mods.append(("mhc_attn", self.mhc_attn))
            mods.append(("mhc_moe", self.mhc_moe))
        return mods

    def forward(self, state: np.ndarray, tokens: np.ndarray) -> tuple[np.ndarray, float]:
        if self.cfg.use_dsmhc:
            # state: [B, T, S, D]
            h_in = self.mhc_attn.read_stream(state)
            if self.engram is not None:
                h_in = self.engram.forward(h_in, tokens)
            attn_out = self.attn.forward(self.norm1.forward(h_in))
            state = self.mhc_attn.mix_and_write(state, attn_out)

            h_moe_in = self.mhc_moe.read_stream(state)
            moe_out, aux_loss = self.moe.forward(self.norm2.forward(h_moe_in))
            state = self.mhc_moe.mix_and_write(state, moe_out)
            return state, aux_loss
        else:
            # Single-stream ablation: state is [B, T, D]
            h = state
            if self.engram is not None:
                h = self.engram.forward(h, tokens)
            h = h + self.attn.forward(self.norm1.forward(h))
            moe_out, aux_loss = self.moe.forward(self.norm2.forward(h))
            h = h + moe_out
            return h, aux_loss

    def backward(self, d_state: np.ndarray) -> np.ndarray:
        if self.cfg.use_dsmhc:
            d_s_mix, d_moe_out = self.mhc_moe.backward_mix_and_write(d_state)
            d_norm2 = self.moe.backward(d_moe_out)
            d_h_moe_in = self.norm2.backward(d_norm2)
            d_s_mid = d_s_mix + self.mhc_moe.backward_read_stream(d_h_moe_in)

            d_s_mix1, d_attn_out = self.mhc_attn.backward_mix_and_write(d_s_mid)
            d_norm1 = self.attn.backward(d_attn_out)
            d_h_in = self.norm1.backward(d_norm1)
            if self.engram is not None:
                d_h_in = self.engram.backward(d_h_in)
            return d_s_mix1 + self.mhc_attn.backward_read_stream(d_h_in)
        else:
            d_moe_in = self.norm2.backward(self.moe.backward(d_state))
            d_mid = d_state + d_moe_in
            d_attn_in = self.norm1.backward(self.attn.backward(d_mid))
            d_h = d_mid + d_attn_in
            if self.engram is not None:
                d_h = self.engram.backward(d_h)
            return d_h


class MiniRiver1LM:
    """Complete trainable Mini-River-1 causal language model."""

    def __init__(self, cfg: MiniRiver1Config):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        self.W_emb = rng.normal(0.0, 0.08, (cfg.vocab_size, cfg.d_model)).astype(np.float64)
        self.blocks = [MiniRiver1Block(cfg, i, rng) for i in range(cfg.n_layers)]
        self.final_norm = RMSNorm(cfg.d_model)
        self.W_head = rng.normal(0.0, 1.0 / np.sqrt(cfg.d_model), (cfg.d_model, cfg.vocab_size)).astype(np.float64)
        self.grads: dict[str, np.ndarray] = {}
        self._cache: dict = {}

        # AdamW moment buffers keyed by parameter name
        self._m: dict[str, np.ndarray] = {}
        self._v: dict[str, np.ndarray] = {}
        self._step = 0

    def all_named_params(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """Yield (name, param_array, grad_array) for every trainable tensor."""
        out: list[tuple[str, np.ndarray, np.ndarray]] = [
            ("W_emb", self.W_emb, self.grads["W_emb"]),
            ("W_head", self.W_head, self.grads["W_head"]),
            ("final_norm.weight", self.final_norm.weight, self.final_norm.grads["weight"]),
        ]
        for idx, blk in enumerate(self.blocks):
            for mname, mod in blk.submodules():
                pdict = mod.params()
                for pname, parr in pdict.items():
                    out.append((f"L{idx}.{mname}.{pname}", parr, mod.grads[pname]))
        return out

    def zero_grad(self) -> None:
        self.grads = {
            "W_emb": np.zeros_like(self.W_emb),
            "W_head": np.zeros_like(self.W_head),
        }
        self.final_norm.zero_grad()
        for blk in self.blocks:
            for _, mod in blk.submodules():
                mod.zero_grad()

    def parameter_counts(self) -> dict[str, int]:
        total = self.W_emb.size + self.W_head.size + self.final_norm.weight.size
        engram_total = 0
        moe_total = 0
        for blk in self.blocks:
            for mname, mod in blk.submodules():
                sz = sum(v.size for v in mod.params().values())
                total += sz
                if mname == "engram":
                    engram_total += sz
                elif mname == "moe":
                    moe_total += sz
        # Active parameters per token: non-sparse + top_k/n_experts of routed experts + active engram
        inactive_experts = 0
        inactive_engram = 0
        for blk in self.blocks:
            moe = blk.moe
            routed_sz = moe.E_w1.size + moe.E_w2.size + moe.E_w3.size
            inactive_experts += int(routed_sz * (1.0 - moe.top_k / moe.n_experts))
            if blk.engram is not None:
                inactive_engram += blk.engram.total_params() - blk.engram.active_params_per_token()
        active = total - inactive_experts - inactive_engram
        return {
            "total_params": int(total),
            "active_params": int(active),
            "sparsity_ratio": round(total / max(active, 1), 2),
            "engram_params": int(engram_total),
            "moe_params": int(moe_total),
        }

    def forward(self, tokens: np.ndarray) -> tuple[np.ndarray, float]:
        """tokens: [B, T] -> (logits [B, T, V], total_aux_loss)."""
        emb = self.W_emb[tokens]  # [B, T, D]
        if self.cfg.use_dsmhc:
            # Broadcast initial embedding across S parallel residual streams
            state = np.broadcast_to(emb[:, :, None, :], (emb.shape[0], emb.shape[1], self.cfg.n_streams, emb.shape[2])).copy()
        else:
            state = emb

        total_aux = 0.0
        for blk in self.blocks:
            state, aux = blk.forward(state, tokens)
            total_aux += aux

        if self.cfg.use_dsmhc:
            h_final = state.mean(axis=2)  # [B, T, D]
        else:
            h_final = state

        h_norm = self.final_norm.forward(h_final)
        logits = h_norm @ self.W_head
        self._cache = {"tokens": tokens, "h_norm": h_norm}
        return logits, total_aux

    def loss_and_backward(
        self,
        tokens: np.ndarray,
        targets: np.ndarray,
        loss_mask: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Run forward, compute masked cross-entropy + optional aux loss, and backpropagate."""
        self.zero_grad()
        logits, aux_loss = self.forward(tokens)
        B, T, V = logits.shape

        # Numerically stable softmax + cross-entropy
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(shifted)
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

        flat_probs = probs.reshape(B * T, V)
        flat_tgt = targets.reshape(B * T)
        nll = -np.log(np.clip(flat_probs[np.arange(B * T), flat_tgt], 1e-12, 1.0)).reshape(B, T)

        if loss_mask is None:
            mask = np.ones((B, T), dtype=np.float64)
        else:
            mask = loss_mask.astype(np.float64)
        denom = max(float(mask.sum()), 1.0)
        ce_loss = float(np.sum(nll * mask) / denom)

        preds = np.argmax(logits, axis=-1)
        acc = float(np.sum((preds == targets) * mask) / denom)

        # Gradient of CE wrt logits
        d_logits = probs.copy()
        d_logits[np.arange(B)[:, None], np.arange(T)[None, :], targets] -= 1.0
        d_logits *= (mask / denom)[:, :, None]

        # Backprop head & final norm
        h_norm = self._cache["h_norm"]
        self.grads["W_head"] += np.einsum("btd,btv->dv", h_norm, d_logits)
        d_h_norm = d_logits @ self.W_head.T
        d_h_final = self.final_norm.backward(d_h_norm)

        if self.cfg.use_dsmhc:
            S = self.cfg.n_streams
            d_state = np.broadcast_to(d_h_final[:, :, None, :] / float(S), (B, T, S, self.cfg.d_model)).copy()
        else:
            d_state = d_h_final

        for blk in reversed(self.blocks):
            d_state = blk.backward(d_state)

        d_emb = d_state.sum(axis=2) if self.cfg.use_dsmhc else d_state
        np.add.at(self.grads["W_emb"], tokens, d_emb)

        return {
            "ce_loss": ce_loss,
            "aux_loss": aux_loss,
            "total_loss": ce_loss + aux_loss,
            "accuracy": acc,
        }

    def step_optimizer(self, lr: float = 4e-3, weight_decay: float = 1e-2, grad_clip: float = 1.0) -> None:
        """AdamW step + River-1 Loss-Free FP32 histogram routing bias update."""
        self._step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        named = self.all_named_params()

        # Global gradient norm clipping
        total_sq = sum(float(np.sum(g * g)) for _, _, g in named)
        gnorm = np.sqrt(total_sq)
        scale = grad_clip / gnorm if gnorm > grad_clip else 1.0

        for name, param, grad in named:
            g = grad * scale
            if name not in self._m:
                self._m[name] = np.zeros_like(param)
                self._v[name] = np.zeros_like(param)
            m = self._m[name] = b1 * self._m[name] + (1.0 - b1) * g
            v = self._v[name] = b2 * self._v[name] + (1.0 - b2) * (g * g)
            m_hat = m / (1.0 - b1 ** self._step)
            v_hat = v / (1.0 - b2 ** self._step)
            if param.ndim >= 2 and not name.endswith(("E2", "E3", "E4")):
                param *= (1.0 - lr * weight_decay)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # Post-step FP32 histogram routing bias update (Loss-Free Routing)
        for blk in self.blocks:
            blk.moe.update_loss_free_bias()

    def expert_load_stats(self) -> dict[str, float]:
        """Compute routing load balance metrics across all MoE layers."""
        max_ratios = []
        cvs = []
        active_experts = []
        for blk in self.blocks:
            h = blk.moe.last_load_histogram
            mean = 1.0 / blk.moe.n_experts
            max_ratios.append(float(np.max(h) / mean))
            cvs.append(float(np.std(h) / mean))
            active_experts.append(int(np.sum(h > 0.0)))
        return {
            "max_to_mean_load": float(np.mean(max_ratios)),
            "load_cv": float(np.mean(cvs)),
            "active_experts_avg": float(np.mean(active_experts)),
            "n_experts": int(self.cfg.n_experts),
        }
