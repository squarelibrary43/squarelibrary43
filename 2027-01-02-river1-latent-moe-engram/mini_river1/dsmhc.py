"""4-Stream Doubly-Stochastic Hyper-Connections (DS-mHC) with 20-step Sinkhorn-Knopp.

River-1-Base maintains 4 parallel residual streams stabilized by projecting the
stream-mixing matrix onto the Birkhoff polytope (doubly-stochastic matrices) via
20 Sinkhorn-Knopp iterations in FP32, keeping stream mixing norm-preserving.
"""

from __future__ import annotations
import numpy as np


def sinkhorn_knopp(log_alpha: np.ndarray, steps: int = 20, eps: float = 1e-12) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Project a square matrix in log-space onto the doubly-stochastic manifold.

    Returns:
        P: Doubly-stochastic matrix (rows and columns sum to 1).
        history: Intermediate normalized states for exact reverse-mode differentiation.
    """
    # Shift for numerical stability
    shifted = log_alpha - np.max(log_alpha, axis=-1, keepdims=True)
    M = np.exp(shifted).astype(np.float64)
    history: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(steps):
        row_sums = M.sum(axis=-1, keepdims=True) + eps
        M_row = M / row_sums
        col_sums = M_row.sum(axis=-2, keepdims=True) + eps
        M_next = M_row / col_sums
        history.append((M, M_row))
        M = M_next
    return M, history


def sinkhorn_knopp_backward(
    dP: np.ndarray,
    P: np.ndarray,
    history: list[tuple[np.ndarray, np.ndarray]],
    eps: float = 1e-12,
) -> np.ndarray:
    """Exact analytical VJP through the unrolled Sinkhorn-Knopp iterations."""
    g = dP.astype(np.float64)
    M_cur = P
    for M_prev, M_row in reversed(history):
        # Backprop through col normalization: M_cur = M_row / col_sums
        col_sums = M_row.sum(axis=-2, keepdims=True) + eps
        g_row = (g - np.sum(g * M_cur, axis=-2, keepdims=True)) / col_sums
        # Backprop through row normalization: M_row = M_prev / row_sums
        row_sums = M_prev.sum(axis=-1, keepdims=True) + eps
        g = (g_row - np.sum(g_row * M_row, axis=-1, keepdims=True)) / row_sums
        M_cur = M_prev
    # Backprop through M_0 = exp(shifted)
    d_log_alpha = g * M_cur
    return d_log_alpha


class DSMHC:
    """4-stream Doubly-Stochastic Hyper-Connection residual mixer."""

    def __init__(self, n_streams: int = 4, sinkhorn_steps: int = 20, rng: np.random.Generator | None = None):
        self.n_streams = n_streams
        self.sinkhorn_steps = sinkhorn_steps
        rng = rng or np.random.default_rng(0)
        # Initialize near identity so training starts close to independent streams
        self.log_H = np.eye(n_streams, dtype=np.float64) * 2.5 + rng.normal(0.0, 0.05, (n_streams, n_streams))
        self.read_logits = np.zeros(n_streams, dtype=np.float64)
        self.write_logits = np.zeros(n_streams, dtype=np.float64)
        self.grads: dict[str, np.ndarray] = {}
        self._cache: dict = {}

    def params(self) -> dict[str, np.ndarray]:
        return {
            "log_H": self.log_H,
            "read_logits": self.read_logits,
            "write_logits": self.write_logits,
        }

    def zero_grad(self) -> None:
        self.grads = {k: np.zeros_like(v) for k, v in self.params().items()}

    def read_stream(self, streams: np.ndarray) -> np.ndarray:
        """Aggregate S parallel streams [B, T, S, D] into a single [B, T, D] layer input."""
        w = np.exp(self.read_logits - np.max(self.read_logits))
        w = w / np.sum(w)
        self._cache["read_w"] = w
        self._cache["streams_in"] = streams
        return np.einsum("s,btsd->btd", w, streams)

    def mix_and_write(self, streams: np.ndarray, sublayer_out: np.ndarray) -> np.ndarray:
        """Mix streams via doubly-stochastic P and inject sublayer output across streams."""
        P, hist = sinkhorn_knopp(self.log_H, steps=self.sinkhorn_steps)
        w_out = np.exp(self.write_logits - np.max(self.write_logits))
        w_out = w_out / np.sum(w_out)
        mixed = np.einsum("ij,btjd->btid", P, streams)
        injected = np.einsum("i,btd->btid", w_out, sublayer_out)
        self._cache["P"] = P
        self._cache["hist"] = hist
        self._cache["w_out"] = w_out
        self._cache["sublayer_out"] = sublayer_out
        return mixed + injected

    def backward_mix_and_write(self, d_streams_out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Backprop through mix_and_write -> (d_streams_from_mix, d_sublayer_out)."""
        P = self._cache["P"]
        hist = self._cache["hist"]
        w_out = self._cache["w_out"]
        streams = self._cache["streams_in"]
        sub_out = self._cache["sublayer_out"]

        d_streams_mix = np.einsum("ij,btid->btjd", P, d_streams_out)
        dP = np.einsum("btid,btjd->ij", d_streams_out, streams)
        self.grads["log_H"] += sinkhorn_knopp_backward(dP, P, hist)

        d_sub = np.einsum("i,btid->btd", w_out, d_streams_out)
        d_w_out = np.einsum("btid,btd->i", d_streams_out, sub_out)
        self.grads["write_logits"] += w_out * (d_w_out - np.sum(d_w_out * w_out))
        return d_streams_mix, d_sub

    def backward_read_stream(self, d_layer_in: np.ndarray) -> np.ndarray:
        """Backprop through read_stream -> d_streams_from_read."""
        w = self._cache["read_w"]
        streams = self._cache["streams_in"]
        d_streams = np.einsum("s,btd->btsd", w, d_layer_in)
        d_w = np.einsum("btd,btsd->s", d_layer_in, streams)
        self.grads["read_logits"] += w * (d_w - np.sum(d_w * w))
        return d_streams
