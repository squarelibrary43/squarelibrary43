"""3:1 Hybrid Attention: Local Sliding-Window GQA + Global Projected MLA with
NoPE + Clipped 10th-Root SSMax + Exclusive Self-Attention (XSA).

Exact River-1-Base formulas implemented:
- Clipped 10th-root SSMax (Global NoPE):
      s(p) = max(1.0, ((1 + (p + 1) / W) / 3) ** 0.1)
  stays 1.0 through 2*W tokens (4,096 when W=2048) and scales smoothly to 1M context.
- Exclusive Self-Attention (XSA):
      o_xsa = o - (<o, v_t> / (||v_t||^2 + eps)) * v_t
  projects out each head's own value vector so heads retrieve cross-token context.
- Projected MLA (Global layers):
      c_kv = x @ W_dkv  (compressed d_mla_latent vector cached instead of full K, V)
"""

from __future__ import annotations
import numpy as np


def clipped_ssmax_scale(positions: np.ndarray, window_size: int = 2048) -> np.ndarray:
    """River-1-Base exact Clipped 10th-root Scalable Softmax length scale s(p)."""
    p = positions.astype(np.float64)
    base = (1.0 + (p + 1.0) / float(window_size)) / 3.0
    return np.maximum(1.0, np.power(np.maximum(base, 1e-12), 0.1))


def apply_xsa(attn_out: np.ndarray, v: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project out each head's own value vector v_t from attention output o_t.

    attn_out, v: [B, H, T, Dh]
    Returns: (o_xsa, dot_ov, v_norm2)
    """
    dot_ov = np.sum(attn_out * v, axis=-1, keepdims=True)
    v_norm2 = np.sum(v * v, axis=-1, keepdims=True) + eps
    o_xsa = attn_out - (dot_ov / v_norm2) * v
    return o_xsa, dot_ov, v_norm2


def apply_xsa_backward(
    d_o_xsa: np.ndarray,
    attn_out: np.ndarray,
    v: np.ndarray,
    dot_ov: np.ndarray,
    v_norm2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical backward through Exclusive Self-Attention projection."""
    coeff = dot_ov / v_norm2  # [B, H, T, 1]
    dot_dv = np.sum(d_o_xsa * v, axis=-1, keepdims=True)
    d_coeff = -dot_dv  # dL/d(coeff)
    # dL/d(attn_out) = d_o_xsa + (d_coeff / v_norm2) * v
    d_attn_out = d_o_xsa + (d_coeff / v_norm2) * v
    # dL/dv = -coeff * d_o_xsa + (d_coeff / v_norm2) * attn_out - 2 * (d_coeff * coeff / v_norm2) * v
    d_v = -coeff * d_o_xsa + (d_coeff / v_norm2) * attn_out - 2.0 * (d_coeff * coeff / v_norm2) * v
    return d_attn_out, d_v


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


class HybridAttention:
    """Either Local Sliding-Window GQA or Global Projected MLA (NoPE + SSMax + XSA)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        d_mla_latent: int = 16,
        window_size: int = 8,
        is_global: bool = False,
        use_xsa: bool = True,
        use_ssmax: bool = True,
        rng: np.random.Generator | None = None,
    ):
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.d_mla_latent = d_mla_latent
        self.window_size = window_size
        self.is_global = is_global
        self.use_xsa = use_xsa
        self.use_ssmax = use_ssmax
        rng = rng or np.random.default_rng(0)

        s = 1.0 / np.sqrt(d_model)
        self.W_q = rng.normal(0.0, s, (d_model, d_model)).astype(np.float64)
        self.W_o = rng.normal(0.0, s, (d_model, d_model)).astype(np.float64)

        if is_global:
            # Projected Multi-Head Latent Attention (MLA): compress KV -> d_mla_latent
            self.W_dkv = rng.normal(0.0, s, (d_model, d_mla_latent)).astype(np.float64)
            s_c = 1.0 / np.sqrt(d_mla_latent)
            self.W_uk = rng.normal(0.0, s_c, (d_mla_latent, d_model)).astype(np.float64)
            self.W_uv = rng.normal(0.0, s_c, (d_mla_latent, d_model)).astype(np.float64)
            self.W_k = None
            self.W_v = None
        else:
            # Local Sliding-Window GQA
            kv_dim = n_kv_heads * self.head_dim
            self.W_k = rng.normal(0.0, s, (d_model, kv_dim)).astype(np.float64)
            self.W_v = rng.normal(0.0, s, (d_model, kv_dim)).astype(np.float64)
            self.W_dkv = None
            self.W_uk = None
            self.W_uv = None

        self.grads: dict[str, np.ndarray] = {}
        self._cache: dict = {}

    def params(self) -> dict[str, np.ndarray]:
        p = {"W_q": self.W_q, "W_o": self.W_o}
        if self.is_global:
            p["W_dkv"] = self.W_dkv
            p["W_uk"] = self.W_uk
            p["W_uv"] = self.W_uv
        else:
            p["W_k"] = self.W_k
            p["W_v"] = self.W_v
        return p

    def zero_grad(self) -> None:
        self.grads = {k: np.zeros_like(v) for k, v in self.params().items()}

    def kv_cache_floats_per_token(self) -> int:
        if self.is_global:
            return self.d_mla_latent  # Only the compressed latent c_kv is cached!
        return 2 * self.n_kv_heads * self.head_dim

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: [B, T, D] -> out: [B, T, D]."""
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        q = (x @ self.W_q).reshape(B, T, H, Dh).transpose(0, 2, 1, 3)  # [B, H, T, Dh]

        if self.is_global:
            c_kv = x @ self.W_dkv                                          # [B, T, d_mla_latent]
            k_full = (c_kv @ self.W_uk).reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
            v_full = (c_kv @ self.W_uv).reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
            k_raw = v_raw = None
        else:
            c_kv = None
            rep = H // self.n_kv_heads
            k_raw = (x @ self.W_k).reshape(B, T, self.n_kv_heads, Dh).transpose(0, 2, 1, 3)
            v_raw = (x @ self.W_v).reshape(B, T, self.n_kv_heads, Dh).transpose(0, 2, 1, 3)
            k_full = np.repeat(k_raw, rep, axis=1)
            v_full = np.repeat(v_raw, rep, axis=1)

        # Scaled dot-product logits
        inv_sqrt = 1.0 / np.sqrt(float(Dh))
        if self.is_global and self.use_ssmax:
            ss_scale = clipped_ssmax_scale(np.arange(T), window_size=self.window_size)  # [T]
            q_scaled = q * (ss_scale[None, None, :, None] * inv_sqrt)
        else:
            ss_scale = None
            q_scaled = q * inv_sqrt

        scores = np.einsum("bhtd,bhsd->bhts", q_scaled, k_full)

        # Causal mask (+ sliding window for local layers)
        idx = np.arange(T)
        mask = idx[None, :] > idx[:, None]  # future positions True
        if not self.is_global:
            mask = mask | ((idx[:, None] - idx[None, :]) >= self.window_size)
        scores = np.where(mask[None, None, :, :], -1e9, scores)

        attn = _softmax(scores, axis=-1)  # [B, H, T, T]
        attn_out = np.einsum("bhts,bhsd->bhtd", attn, v_full)

        # Exclusive Self-Attention (XSA): project out own value vector v_t
        if self.use_xsa:
            o_proj_in, dot_ov, v_norm2 = apply_xsa(attn_out, v_full)
        else:
            o_proj_in = attn_out
            dot_ov = v_norm2 = None

        o_merged = o_proj_in.transpose(0, 2, 1, 3).reshape(B, T, D)
        out = o_merged @ self.W_o

        self._cache = {
            "x": x,
            "q": q,
            "q_scaled": q_scaled,
            "c_kv": c_kv,
            "k_full": k_full,
            "v_full": v_full,
            "ss_scale": ss_scale,
            "attn": attn,
            "attn_out": attn_out,
            "dot_ov": dot_ov,
            "v_norm2": v_norm2,
            "o_merged": o_merged,
            "inv_sqrt": inv_sqrt,
        }
        return out

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        x = self._cache["x"]
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        q_scaled = self._cache["q_scaled"]
        c_kv = self._cache["c_kv"]
        k_full = self._cache["k_full"]
        v_full = self._cache["v_full"]
        ss_scale = self._cache["ss_scale"]
        attn = self._cache["attn"]
        attn_out = self._cache["attn_out"]
        dot_ov = self._cache["dot_ov"]
        v_norm2 = self._cache["v_norm2"]
        o_merged = self._cache["o_merged"]
        inv_sqrt = self._cache["inv_sqrt"]

        self.grads["W_o"] += np.einsum("btd,bte->de", o_merged, d_out)
        d_o_merged = d_out @ self.W_o.T
        d_o_proj_in = d_o_merged.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)

        if self.use_xsa:
            d_attn_out, d_v_xsa = apply_xsa_backward(d_o_proj_in, attn_out, v_full, dot_ov, v_norm2)
        else:
            d_attn_out = d_o_proj_in
            d_v_xsa = 0.0

        d_attn = np.einsum("bhtd,bhsd->bhts", d_attn_out, v_full)
        d_v_full = np.einsum("bhts,bhtd->bhsd", attn, d_attn_out) + d_v_xsa

        d_scores = attn * (d_attn - np.sum(d_attn * attn, axis=-1, keepdims=True))
        d_q_scaled = np.einsum("bhts,bhsd->bhtd", d_scores, k_full)
        d_k_full = np.einsum("bhts,bhtd->bhsd", d_scores, q_scaled)

        if ss_scale is not None:
            d_q = d_q_scaled * (ss_scale[None, None, :, None] * inv_sqrt)
        else:
            d_q = d_q_scaled * inv_sqrt

        d_q_flat = d_q.transpose(0, 2, 1, 3).reshape(B, T, D)
        self.grads["W_q"] += np.einsum("btd,bte->de", x, d_q_flat)
        d_x = d_q_flat @ self.W_q.T

        if self.is_global:
            d_k_flat = d_k_full.transpose(0, 2, 1, 3).reshape(B, T, D)
            d_v_flat = d_v_full.transpose(0, 2, 1, 3).reshape(B, T, D)
            self.grads["W_uk"] += np.einsum("btc,btd->cd", c_kv, d_k_flat)
            self.grads["W_uv"] += np.einsum("btc,btd->cd", c_kv, d_v_flat)
            d_c_kv = d_k_flat @ self.W_uk.T + d_v_flat @ self.W_uv.T
            self.grads["W_dkv"] += np.einsum("btd,btc->dc", x, d_c_kv)
            d_x += d_c_kv @ self.W_dkv.T
        else:
            rep = H // self.n_kv_heads
            d_k_raw = d_k_full.reshape(B, self.n_kv_heads, rep, T, Dh).sum(axis=2)
            d_v_raw = d_v_full.reshape(B, self.n_kv_heads, rep, T, Dh).sum(axis=2)
            kv_dim = self.n_kv_heads * Dh
            d_k_flat = d_k_raw.transpose(0, 2, 1, 3).reshape(B, T, kv_dim)
            d_v_flat = d_v_raw.transpose(0, 2, 1, 3).reshape(B, T, kv_dim)
            self.grads["W_k"] += np.einsum("btd,bte->de", x, d_k_flat)
            self.grads["W_v"] += np.einsum("btd,bte->de", x, d_v_flat)
            d_x += d_k_flat @ self.W_k.T + d_v_flat @ self.W_v.T

        return d_x
