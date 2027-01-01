"""Pure-NumPy Mini-LastKV Transformer with exact chunked analytical backpropagation.

Implements the architecture from "Last Layer KV Cache is All You Need" (Zefan Cai et al.):
  - Context is processed in chunks of C tokens across L Pre-Norm Transformer layers.
  - Inside active chunk c, every layer l runs standard causal attention over its own (K_c^l, V_c^l).
  - Once chunk c finishes all L layers, only its last-layer KV (K_c^{L-1}, V_c^{L-1}) is committed
    to the shared long-range history.
  - On the boundary chunk c-1, a learned per-layer, per-head sigmoid gate alpha_{l,h} blends
    layer-local KV and last-layer KV before the chunk retires into pure last-layer storage:
      K_tilde_{c-1}^{l,h} = (1 - alpha_{l,h}) * K_{c-1}^{l,h} + alpha_{l,h} * K_{c-1}^{L-1,h}
      V_tilde_{c-1}^{l,h} = (1 - alpha_{l,h}) * V_{c-1}^{l,h} + alpha_{l,h} * V_{c-1}^{L-1,h}
  - On retired chunks r < c-1, every layer l reads directly from the shared last-layer history.
  - Backward pass propagates exact gradients across chunks and depth, including the deep-to-shallow
    recurrent gradient path from shallow layers in chunk c back into layer L-1 of chunks r < c.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _rmsnorm_fwd(x: np.ndarray, w: np.ndarray, eps: float = 1e-6):
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    x_hat = x / rms
    return x_hat * w, (x_hat, rms, w)


def _rmsnorm_bwd(dy: np.ndarray, cache) -> Tuple[np.ndarray, np.ndarray]:
    x_hat, rms, w = cache
    dw = np.sum(dy * x_hat, axis=(0, 1))
    dx_hat = dy * w
    dx = (dx_hat - x_hat * np.mean(dx_hat * x_hat, axis=-1, keepdims=True)) / rms
    return dx, dw


def _rope_tables(max_len: int, d_head: int, base: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    half = d_head // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) / half))
    pos = np.arange(max_len, dtype=np.float64)[:, None]
    angles = pos * inv_freq[None, :]
    return np.cos(angles), np.sin(angles)


def _apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    # x: (B, H, C, d_h), cos/sin: (C, d_h/2)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def _apply_rope_bwd(dy: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = dy.shape[-1] // 2
    dy1, dy2 = dy[..., :half], dy[..., half:]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    return np.concatenate([dy1 * c + dy2 * s, -dy1 * s + dy2 * c], axis=-1)


@dataclass
class LastKVConfig:
    vocab_size: int = 23
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 8
    d_ff: int = 64
    chunk_size: int = 8
    max_seq_len: int = 4096
    seed: int = 7

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads


class MiniLastKV:
    """L-layer Pre-Norm Transformer supporting Full-KV, LastKV, and LastKV-NoBlend modes."""

    def __init__(self, cfg: LastKVConfig):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        D = cfg.d_model
        F = cfg.d_ff
        L = cfg.n_layers
        scale = 1.0 / np.sqrt(D)
        res_scale = 1.0 / np.sqrt(2.0 * L)

        self.params: Dict[str, np.ndarray] = {
            "tok_emb": rng.normal(0.0, 0.08, size=(cfg.vocab_size, D)),
            "ln_f": np.ones(D, dtype=np.float64),
            "lm_head": rng.normal(0.0, scale, size=(D, cfg.vocab_size)),
            # Per-layer, per-head boundary gate logits for layers 0..L-1 (layer L-1 is unused/identity)
            # Initialized at 0.0 -> alpha = sigmoid(0) = 0.5 (smooth 50/50 blend at start)
            "gate_logits": np.zeros((L, cfg.n_heads), dtype=np.float64),
        }

        for l in range(L):
            self.params[f"l{l}_ln1"] = np.ones(D, dtype=np.float64)
            self.params[f"l{l}_wq"] = rng.normal(0.0, scale, size=(D, D))
            self.params[f"l{l}_wk"] = rng.normal(0.0, scale, size=(D, D))
            self.params[f"l{l}_wv"] = rng.normal(0.0, scale, size=(D, D))
            self.params[f"l{l}_wo"] = rng.normal(0.0, scale * res_scale, size=(D, D))
            self.params[f"l{l}_ln2"] = np.ones(D, dtype=np.float64)
            self.params[f"l{l}_w1"] = rng.normal(0.0, scale, size=(D, F))
            self.params[f"l{l}_b1"] = np.zeros(F, dtype=np.float64)
            self.params[f"l{l}_w2"] = rng.normal(0.0, (1.0 / np.sqrt(F)) * res_scale, size=(F, D))
            self.params[f"l{l}_b2"] = np.zeros(D, dtype=np.float64)

        self.cos_table, self.sin_table = _rope_tables(cfg.max_seq_len, cfg.d_head)

    def num_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def clone(self) -> "MiniLastKV":
        copy = MiniLastKV(self.cfg)
        copy.params = {k: v.copy() for k, v in self.params.items()}
        return copy

    def save(self, path: str) -> None:
        np.savez(path, **self.params)

    def load(self, path: str) -> None:
        data = np.load(path)
        for k in self.params:
            if k in data:
                self.params[k] = data[k].astype(np.float64)

    def boundary_alphas(self) -> np.ndarray:
        """Return sigmoid boundary gate values alpha of shape (n_layers, n_heads)."""
        return _sigmoid(self.params["gate_logits"])

    def forward(
        self,
        tokens: np.ndarray,
        mode: str = "lastkv",
        return_cache: bool = False,
    ):
        """Chunked causal forward pass.

        Args:
            tokens: integer array of shape (B, T) where T is divisible by chunk_size.
            mode: "full_kv" | "lastkv" | "lastkv_no_blend"
            return_cache: if True, returns (logits, cache) for exact backward pass.
        """
        assert mode in ("full_kv", "lastkv", "lastkv_no_blend"), f"Unknown mode: {mode}"
        B, T = tokens.shape
        C = self.cfg.chunk_size
        assert T % C == 0, f"Sequence length {T} must be divisible by chunk_size {C}"
        n_chunks = T // C
        L = self.cfg.n_layers
        H = self.cfg.n_heads
        d_h = self.cfg.d_head
        D = self.cfg.d_model
        inv_sqrt_dh = 1.0 / np.sqrt(d_h)

        alphas = _sigmoid(self.params["gate_logits"])  # (L, H)
        # Active chunk causal mask: (C, C)
        local_causal = np.triu(np.full((C, C), -1e9, dtype=np.float64), k=1)

        # Own per-chunk, per-layer K/V (stored for backprop / full_kv / boundary chunk)
        K_own: List[List[Optional[np.ndarray]]] = [[None] * L for _ in range(n_chunks)]
        V_own: List[List[Optional[np.ndarray]]] = [[None] * L for _ in range(n_chunks)]

        chunk_logits: List[np.ndarray] = []
        chunk_caches = [] if return_cache else None

        for c in range(n_chunks):
            t0, t1 = c * C, (c + 1) * C
            tok_c = tokens[:, t0:t1]
            cos_c = self.cos_table[t0:t1]
            sin_c = self.sin_table[t0:t1]

            x = self.params["tok_emb"][tok_c]  # (B, C, D)
            layer_caches = [] if return_cache else None

            for l in range(L):
                h1, ln1_cache = _rmsnorm_fwd(x, self.params[f"l{l}_ln1"])
                q_lin = h1 @ self.params[f"l{l}_wq"]
                k_lin = h1 @ self.params[f"l{l}_wk"]
                v_lin = h1 @ self.params[f"l{l}_wv"]

                Q_pre = q_lin.reshape(B, C, H, d_h).transpose(0, 2, 1, 3)
                K_pre = k_lin.reshape(B, C, H, d_h).transpose(0, 2, 1, 3)
                V_c = v_lin.reshape(B, C, H, d_h).transpose(0, 2, 1, 3)

                Q_c = _apply_rope(Q_pre, cos_c, sin_c)
                K_c = _apply_rope(K_pre, cos_c, sin_c)
                K_own[c][l] = K_c
                V_own[c][l] = V_c

                # Assemble K_all, V_all over chunks 0..c
                k_parts: List[np.ndarray] = []
                v_parts: List[np.ndarray] = []
                for r in range(c):
                    if mode == "full_kv":
                        k_parts.append(K_own[r][l])
                        v_parts.append(V_own[r][l])
                    elif mode == "lastkv" and r == c - 1 and l < L - 1:
                        a = alphas[l][None, :, None, None]  # (1, H, 1, 1)
                        k_blend = (1.0 - a) * K_own[r][l] + a * K_own[r][L - 1]
                        v_blend = (1.0 - a) * V_own[r][l] + a * V_own[r][L - 1]
                        k_parts.append(k_blend)
                        v_parts.append(v_blend)
                    else:
                        # Retired chunks r < c-1, or lastkv_no_blend, or layer L-1
                        k_parts.append(K_own[r][L - 1])
                        v_parts.append(V_own[r][L - 1])

                k_parts.append(K_c)
                v_parts.append(V_c)
                K_all = np.concatenate(k_parts, axis=2)  # (B, H, (c+1)*C, d_h)
                V_all = np.concatenate(v_parts, axis=2)

                scores = np.matmul(Q_c, K_all.transpose(0, 1, 3, 2)) * inv_sqrt_dh  # (B, H, C, (c+1)*C)
                # Apply causal mask only on the active chunk slice
                scores[:, :, :, c * C :] += local_causal[None, None, :, :]
                attn = _softmax(scores, axis=-1)
                ctx = np.matmul(attn, V_all)  # (B, H, C, d_h)
                ctx_flat = ctx.transpose(0, 2, 1, 3).reshape(B, C, D)
                attn_out = ctx_flat @ self.params[f"l{l}_wo"]
                x_mid = x + attn_out

                # FFN block
                h2, ln2_cache = _rmsnorm_fwd(x_mid, self.params[f"l{l}_ln2"])
                ff_pre = h2 @ self.params[f"l{l}_w1"] + self.params[f"l{l}_b1"]
                ff_act = np.tanh(ff_pre)
                ff_out = ff_act @ self.params[f"l{l}_w2"] + self.params[f"l{l}_b2"]
                x = x_mid + ff_out

                if return_cache:
                    layer_caches.append((
                        ln1_cache, h1, Q_c, K_all, V_all, attn, ctx_flat,
                        ln2_cache, h2, ff_act,
                    ))

            xf, lnf_cache = _rmsnorm_fwd(x, self.params["ln_f"])
            logits_c = xf @ self.params["lm_head"]  # (B, C, V)
            chunk_logits.append(logits_c)
            if return_cache:
                chunk_caches.append((tok_c, cos_c, sin_c, layer_caches, lnf_cache, xf))

        logits = np.concatenate(chunk_logits, axis=1)  # (B, T, V)
        if not return_cache:
            return logits
        cache = {
            "mode": mode,
            "tokens": tokens,
            "alphas": alphas,
            "K_own": K_own,
            "V_own": V_own,
            "chunk_caches": chunk_caches,
        }
        return logits, cache

    def backward(self, dlogits: np.ndarray, cache: dict) -> Dict[str, np.ndarray]:
        """Exact analytical backward pass through chunked attention and deep-to-shallow LastKV recurrence."""
        mode = cache["mode"]
        alphas = cache["alphas"]
        K_own = cache["K_own"]
        V_own = cache["V_own"]
        chunk_caches = cache["chunk_caches"]

        B, T, _ = dlogits.shape
        C = self.cfg.chunk_size
        n_chunks = T // C
        L = self.cfg.n_layers
        H = self.cfg.n_heads
        d_h = self.cfg.d_head
        D = self.cfg.d_model
        inv_sqrt_dh = 1.0 / np.sqrt(d_h)

        grads: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}

        # Gradient buffers for each chunk's per-layer K and V
        dK_own = [[np.zeros((B, H, C, d_h), dtype=np.float64) for _ in range(L)] for _ in range(n_chunks)]
        dV_own = [[np.zeros((B, H, C, d_h), dtype=np.float64) for _ in range(L)] for _ in range(n_chunks)]

        # Traverse chunks in reverse so all future chunks deposit their gradients into K_own/V_own first
        for c in range(n_chunks - 1, -1, -1):
            t0, t1 = c * C, (c + 1) * C
            tok_c, cos_c, sin_c, layer_caches, lnf_cache, xf = chunk_caches[c]

            dl_c = dlogits[:, t0:t1, :]  # (B, C, V)
            grads["lm_head"] += np.einsum("btd,btv->dv", xf, dl_c)
            dxf = dl_c @ self.params["lm_head"].T
            dx, dlnf = _rmsnorm_bwd(dxf, lnf_cache)
            grads["ln_f"] += dlnf

            # Traverse layers in reverse L-1 .. 0
            for l in range(L - 1, -1, -1):
                (
                    ln1_cache, h1, Q_c, K_all, V_all, attn, ctx_flat,
                    ln2_cache, h2, ff_act,
                ) = layer_caches[l]

                # FFN backward
                grads[f"l{l}_w2"] += np.einsum("btf,btd->fd", ff_act, dx)
                grads[f"l{l}_b2"] += np.sum(dx, axis=(0, 1))
                dff_act = dx @ self.params[f"l{l}_w2"].T
                dff_pre = dff_act * (1.0 - ff_act * ff_act)
                grads[f"l{l}_w1"] += np.einsum("btd,btf->df", h2, dff_pre)
                grads[f"l{l}_b1"] += np.sum(dff_pre, axis=(0, 1))
                dh2 = dff_pre @ self.params[f"l{l}_w1"].T
                dx_ln2, dln2 = _rmsnorm_bwd(dh2, ln2_cache)
                grads[f"l{l}_ln2"] += dln2
                dx_mid = dx + dx_ln2

                # Attention output projection backward
                grads[f"l{l}_wo"] += np.einsum("btd,bte->de", ctx_flat, dx_mid)
                dctx_flat = dx_mid @ self.params[f"l{l}_wo"].T
                dctx = dctx_flat.reshape(B, C, H, d_h).transpose(0, 2, 1, 3)

                # Attention weights & V_all backward
                dattn = np.matmul(dctx, V_all.transpose(0, 1, 3, 2))
                dV_all = np.matmul(attn.transpose(0, 1, 3, 2), dctx)

                # Softmax backward
                dot = np.sum(dattn * attn, axis=-1, keepdims=True)
                dscores = attn * (dattn - dot) * inv_sqrt_dh

                dQ_c = np.matmul(dscores, K_all)
                dK_all = np.matmul(dscores.transpose(0, 1, 3, 2), Q_c)

                # Route dK_all, dV_all slices back to their source chunks and layers
                for r in range(c):
                    s0, s1 = r * C, (r + 1) * C
                    dk_r = dK_all[:, :, s0:s1, :]
                    dv_r = dV_all[:, :, s0:s1, :]
                    if mode == "full_kv":
                        dK_own[r][l] += dk_r
                        dV_own[r][l] += dv_r
                    elif mode == "lastkv" and r == c - 1 and l < L - 1:
                        a = alphas[l][None, :, None, None]
                        dK_own[r][l] += (1.0 - a) * dk_r
                        dK_own[r][L - 1] += a * dk_r
                        dV_own[r][l] += (1.0 - a) * dv_r
                        dV_own[r][L - 1] += a * dv_r
                        # Gate gradient
                        diff_k = K_own[r][L - 1] - K_own[r][l]
                        diff_v = V_own[r][L - 1] - V_own[r][l]
                        d_alpha = np.sum(dk_r * diff_k + dv_r * diff_v, axis=(0, 2, 3))  # (H,)
                        grads["gate_logits"][l] += d_alpha * alphas[l] * (1.0 - alphas[l])
                    else:
                        dK_own[r][L - 1] += dk_r
                        dV_own[r][L - 1] += dv_r

                # Active chunk slice
                dK_own[c][l] += dK_all[:, :, c * C :, :]
                dV_own[c][l] += dV_all[:, :, c * C :, :]

                # Backprop through RoPE and Q/K/V projections for chunk c, layer l
                dQ_pre = _apply_rope_bwd(dQ_c, cos_c, sin_c)
                dK_pre = _apply_rope_bwd(dK_own[c][l], cos_c, sin_c)
                dV_c = dV_own[c][l]

                dq_lin = dQ_pre.transpose(0, 2, 1, 3).reshape(B, C, D)
                dk_lin = dK_pre.transpose(0, 2, 1, 3).reshape(B, C, D)
                dv_lin = dV_c.transpose(0, 2, 1, 3).reshape(B, C, D)

                grads[f"l{l}_wq"] += np.einsum("btd,bte->de", h1, dq_lin)
                grads[f"l{l}_wk"] += np.einsum("btd,bte->de", h1, dk_lin)
                grads[f"l{l}_wv"] += np.einsum("btd,bte->de", h1, dv_lin)

                dh1 = (
                    dq_lin @ self.params[f"l{l}_wq"].T
                    + dk_lin @ self.params[f"l{l}_wk"].T
                    + dv_lin @ self.params[f"l{l}_wv"].T
                )
                dx_ln1, dln1 = _rmsnorm_bwd(dh1, ln1_cache)
                grads[f"l{l}_ln1"] += dln1
                dx = dx_mid + dx_ln1

            # Embedding gradient for chunk c
            np.add.at(grads["tok_emb"], tok_c, dx)

        return grads
