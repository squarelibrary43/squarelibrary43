"""Engram Conditional Memory: 2-, 3-, and 4-gram Prime-Hash Lookup with Smooth Gate.

In River-1-Base, Layers 1 and 30 prepend Engram conditional memory tables
indexed by hashed canonical 2-, 3-, and 4-grams and smoothly gated against
the layer's hidden state. This adds massive lexical/API recall capacity with
O(1) lookup cost and near-zero active FLOPs.
"""

from __future__ import annotations
import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def compute_ngram_hashes(tokens: np.ndarray, primes: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal 2-gram, 3-gram, and 4-gram prime-modulus hash indices for [B, T] tokens."""
    B, T = tokens.shape
    t0 = tokens.astype(np.int64)
    # Pad left with 0 for causal n-grams
    t1 = np.concatenate([np.zeros((B, 1), dtype=np.int64), t0[:, :-1]], axis=1)
    t2 = np.concatenate([np.zeros((B, 2), dtype=np.int64), t0[:, :-2]], axis=1)
    t3 = np.concatenate([np.zeros((B, 3), dtype=np.int64), t0[:, :-3]], axis=1)

    m2, m3, m4 = primes
    h2 = (t0 * 1315423911 + t1 * 2654435761 + 17) % m2
    h3 = (t0 * 1315423911 + t1 * 2654435761 + t2 * 97531 + 31) % m3
    h4 = (t0 * 1315423911 + t1 * 2654435761 + t2 * 97531 + t3 * 31337 + 53) % m4
    return h2, h3, h4


class EngramMemory:
    """Prime-hashed 2/3/4-gram conditional memory with context-dependent smooth gate."""

    def __init__(
        self,
        d_model: int,
        primes: tuple[int, int, int] = (257, 509, 1009),
        engram_dim: int = 16,
        rng: np.random.Generator | None = None,
    ):
        self.d_model = d_model
        self.primes = primes
        self.engram_dim = engram_dim
        rng = rng or np.random.default_rng(0)

        m2, m3, m4 = primes
        scale_e = 0.05
        self.E2 = rng.normal(0.0, scale_e, (m2, engram_dim)).astype(np.float64)
        self.E3 = rng.normal(0.0, scale_e, (m3, engram_dim)).astype(np.float64)
        self.E4 = rng.normal(0.0, scale_e, (m4, engram_dim)).astype(np.float64)

        concat_dim = 3 * engram_dim
        self.W_kv = rng.normal(0.0, 1.0 / np.sqrt(concat_dim), (concat_dim, d_model)).astype(np.float64)
        self.W_gate = rng.normal(0.0, 1.0 / np.sqrt(d_model), (d_model, d_model)).astype(np.float64)
        # Initialize gate slightly open so gradients flow smoothly from step 0
        self.b_gate = np.full(d_model, -0.5, dtype=np.float64)

        self.grads: dict[str, np.ndarray] = {}
        self._cache: dict = {}

    def params(self) -> dict[str, np.ndarray]:
        return {
            "E2": self.E2,
            "E3": self.E3,
            "E4": self.E4,
            "W_kv": self.W_kv,
            "W_gate": self.W_gate,
            "b_gate": self.b_gate,
        }

    def zero_grad(self) -> None:
        self.grads = {k: np.zeros_like(v) for k, v in self.params().items()}

    def total_params(self) -> int:
        return sum(v.size for v in self.params().values())

    def active_params_per_token(self) -> int:
        # Only 3 rows (one per n-gram table) + projection/gate weights are touched per token
        return 3 * self.engram_dim + self.W_kv.size + self.W_gate.size + self.b_gate.size

    def forward(self, h: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        """h: [B, T, D], tokens: [B, T] -> gated Engram residual [B, T, D]."""
        h2, h3, h4 = compute_ngram_hashes(tokens, self.primes)
        e2 = self.E2[h2]
        e3 = self.E3[h3]
        e4 = self.E4[h4]
        e_cat = np.concatenate([e2, e3, e4], axis=-1)  # [B, T, 3*engram_dim]
        mem = e_cat @ self.W_kv                         # [B, T, D]
        gate_logits = h @ self.W_gate + self.b_gate     # [B, T, D]
        gate = _sigmoid(gate_logits)
        out = h + gate * mem

        self._cache = {
            "h": h,
            "h2": h2,
            "h3": h3,
            "h4": h4,
            "e_cat": e_cat,
            "mem": mem,
            "gate": gate,
        }
        return out

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        h = self._cache["h"]
        h2, h3, h4 = self._cache["h2"], self._cache["h3"], self._cache["h4"]
        e_cat = self._cache["e_cat"]
        mem = self._cache["mem"]
        gate = self._cache["gate"]

        d_h = d_out.copy()
        d_gate = d_out * mem
        d_mem = d_out * gate

        d_gate_logits = d_gate * gate * (1.0 - gate)
        self.grads["W_gate"] += np.einsum("btd,bte->de", h, d_gate_logits)
        self.grads["b_gate"] += d_gate_logits.sum(axis=(0, 1))
        d_h += d_gate_logits @ self.W_gate.T

        self.grads["W_kv"] += np.einsum("btc,btd->cd", e_cat, d_mem)
        d_e_cat = d_mem @ self.W_kv.T

        d = self.engram_dim
        np.add.at(self.grads["E2"], h2, d_e_cat[..., :d])
        np.add.at(self.grads["E3"], h3, d_e_cat[..., d:2*d])
        np.add.at(self.grads["E4"], h4, d_e_cat[..., 2*d:])
        return d_h
