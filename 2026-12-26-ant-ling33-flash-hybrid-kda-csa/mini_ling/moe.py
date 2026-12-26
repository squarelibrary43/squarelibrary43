"""Auxiliary-Loss-Free Sigmoid Sparse MoE FFN (Ling-3.3-flash style).

Matches inclusionAI/Ling-3.3-flash config.json:
- score_function: "sigmoid"
- moe_router_enable_expert_bias: true (dynamic load-balancing bias, zero aux loss)
- 1 always-active shared expert + top-k routed experts (SwiGLU)
"""

from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


class SwiGLUExpert:
    def __init__(self, d_model: int, d_hidden: int, rng: np.random.Generator) -> None:
        s1 = np.float32(1.0 / np.sqrt(d_model))
        s2 = np.float32(1.0 / np.sqrt(d_hidden))
        self.W_gate = (rng.standard_normal((d_model, d_hidden)) * s1).astype(np.float32)
        self.W_up = (rng.standard_normal((d_model, d_hidden)) * s1).astype(np.float32)
        self.W_down = (rng.standard_normal((d_hidden, d_model)) * s2).astype(np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (_silu(x @ self.W_gate) * (x @ self.W_up)) @ self.W_down


class SigmoidSparseMoE:
    """1 Shared Expert + Top-k of N Routed Experts with dynamic load-balancing bias."""

    def __init__(
        self,
        d_model: int,
        d_expert: int,
        n_experts: int,
        top_k: int,
        rng: np.random.Generator,
        routed_scaling_factor: float = 1.0,
        bias_update_rate: float = 0.05,
    ) -> None:
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.routed_scaling_factor = np.float32(routed_scaling_factor)
        self.bias_update_rate = np.float32(bias_update_rate)

        scale = np.float32(1.0 / np.sqrt(d_model))
        self.W_router = (rng.standard_normal((d_model, n_experts)) * scale).astype(np.float32)
        self.expert_bias = np.zeros((n_experts,), dtype=np.float32)

        self.shared_expert = SwiGLUExpert(d_model, d_expert, rng)
        self.experts = [SwiGLUExpert(d_model, d_expert, rng) for _ in range(n_experts)]

    def forward(self, x: np.ndarray, update_bias: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Forward pass for x: (T, d_model) or (d_model,). Returns (y, expert_counts)."""
        single = x.ndim == 1
        x2d = x[None, :] if single else x
        T = x2d.shape[0]

        raw_scores = _sigmoid(x2d @ self.W_router)  # (T, n_experts)
        biased_scores = raw_scores + self.expert_bias[None, :]

        # Top-k routing per token
        top_idx = np.argpartition(biased_scores, -self.top_k, axis=-1)[:, -self.top_k:]
        # Weights come from unbiased sigmoid scores (auxiliary-loss-free formulation)
        top_w = np.take_along_axis(raw_scores, top_idx, axis=-1)
        top_w = (top_w / (top_w.sum(axis=-1, keepdims=True) + 1e-9)) * self.routed_scaling_factor

        y = self.shared_expert(x2d)
        counts = np.zeros((self.n_experts,), dtype=np.int64)

        for e in range(self.n_experts):
            tok_mask, slot_mask = np.where(top_idx == e)
            if len(tok_mask) == 0:
                continue
            counts[e] = len(tok_mask)
            e_out = self.experts[e](x2d[tok_mask])
            y[tok_mask] += e_out * top_w[tok_mask, slot_mask, None]

        if update_bias and T > 0:
            target = (T * self.top_k) / float(self.n_experts)
            # Decrease bias for overloaded experts, increase for underloaded experts
            self.expert_bias += self.bias_update_rate * np.clip((target - counts.astype(np.float32)) / max(target, 1.0), -1.0, 1.0)

        return (y[0] if single else y), counts
