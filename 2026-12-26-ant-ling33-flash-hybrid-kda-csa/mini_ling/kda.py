"""Kimi Delta Attention (KDA) - Gated Recurrent Delta-Rule Linear Attention.

Matches the linear attention layers (layer_group_size == 1, 63 of 72 layers)
in inclusionAI/Ling-3.3-flash (bailing_moe_v3_vl).

Key properties:
- Constant O(n_heads * d_head * d_head) recurrent state per layer (no KV growth).
- O(1) per-token decode complexity independent of sequence length L.
- Delta rule erases old value along k_t before writing v_t:
    S_t = alpha_t * S_{t-1} + beta_t * outer(k_t, v_t - k_t @ (alpha_t * S_{t-1}))
    o_t = q_t @ S_t
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _l2_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)


@dataclass
class KDAState:
    """Fixed-size recurrent state S of shape (n_heads, d_head, d_head)."""

    S: np.ndarray  # float32 (n_heads, d_head, d_head)

    @property
    def nbytes(self) -> int:
        return int(self.S.nbytes)


class KimiDeltaAttention:
    """Pure NumPy Kimi Delta Attention (KDA) with QK-norm and gated delta update."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: np.random.Generator,
        use_qk_norm: bool = True,
    ) -> None:
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_qk_norm = use_qk_norm

        scale = np.float32(1.0 / np.sqrt(d_model))
        self.W_q = (rng.standard_normal((d_model, d_model)) * scale).astype(np.float32)
        self.W_k = (rng.standard_normal((d_model, d_model)) * scale).astype(np.float32)
        self.W_v = (rng.standard_normal((d_model, d_model)) * scale).astype(np.float32)
        self.W_o = (rng.standard_normal((d_model, d_model)) * scale).astype(np.float32)
        # Channel-wise decay gate alpha (bias +3.0 => initial retention ~0.95)
        self.W_alpha = (rng.standard_normal((d_model, n_heads * self.d_head)) * scale * 0.25).astype(np.float32)
        self.b_alpha = np.full((n_heads, self.d_head), 3.0, dtype=np.float32)
        # Scalar per-head write-strength gate beta (bias +0.5 => ~0.62)
        self.W_beta = (rng.standard_normal((d_model, n_heads)) * scale * 0.25).astype(np.float32)
        self.b_beta = np.full((n_heads,), 0.5, dtype=np.float32)

    def init_state(self) -> KDAState:
        return KDAState(S=np.zeros((self.n_heads, self.d_head, self.d_head), dtype=np.float32))

    def _project(self, x: np.ndarray):
        # x: (T, d_model)
        T = x.shape[0]
        q = (x @ self.W_q).reshape(T, self.n_heads, self.d_head)
        k = (x @ self.W_k).reshape(T, self.n_heads, self.d_head)
        v = (x @ self.W_v).reshape(T, self.n_heads, self.d_head)
        if self.use_qk_norm:
            q = _l2_norm(q)
            k = _l2_norm(k)
        alpha = _sigmoid((x @ self.W_alpha).reshape(T, self.n_heads, self.d_head) + self.b_alpha)
        beta = _sigmoid((x @ self.W_beta) + self.b_beta)  # (T, n_heads)
        return q, k, v, alpha, beta

    def forward_sequence(
        self, x: np.ndarray, state: KDAState | None = None
    ) -> tuple[np.ndarray, KDAState]:
        """Run KDA over sequence x: (T, d_model) -> (out: (T, d_model), final_state)."""
        T = x.shape[0]
        q, k, v, alpha, beta = self._project(x)
        S = np.zeros((self.n_heads, self.d_head, self.d_head), dtype=np.float32) if state is None else state.S.copy()
        out = np.empty((T, self.n_heads, self.d_head), dtype=np.float32)

        for t in range(T):
            # Decay state per key-channel: S_decayed[h, i, j] = alpha[t, h, i] * S[h, i, j]
            S_dec = S * alpha[t, :, :, None]
            # Predicted old value along k_t: (n_heads, d_head)
            v_pred = np.einsum("hi,hij->hj", k[t], S_dec)
            delta = v[t] - v_pred
            # Delta-rule rank-1 write
            S = S_dec + (beta[t, :, None, None] * k[t, :, :, None]) * delta[:, None, :]
            # Readout along q_t
            out[t] = np.einsum("hi,hij->hj", q[t], S)

        y = out.reshape(T, self.d_model) @ self.W_o
        return y, KDAState(S=S)

    def step(self, x_t: np.ndarray, state: KDAState) -> tuple[np.ndarray, KDAState]:
        """O(1) single-token decode step. x_t: (d_model,) -> (y_t: (d_model,), new_state)."""
        y, new_state = self.forward_sequence(x_t[None, :], state=state)
        return y[0], new_state
