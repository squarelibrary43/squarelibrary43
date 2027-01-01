"""True streaming chunk-by-chunk KV-cache inference and real memory scaling measurement.

Unlike training forward passes that retain intermediate activations for backprop,
this module maintains ONLY the persistent KV tensors actually required at inference time:
  - Full-KV: stores K and V for EVERY layer (0..L-1) across ALL past chunks -> L * T entries.
  - LastKV:  immediately discards layers 0..L-2's KV once a chunk moves past the boundary,
             storing ONLY:
               1) Shared last-layer KV for all past chunks (1 * T_past entries), plus
               2) Layer-local KV for layers 0..L-2 of ONLY the single boundary chunk c-1 ((L-1) * C entries).
             Total persistent KV entries after chunk boundary T: T + (L - 1) * C -> approaches 1/L!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .model import MiniLastKV, _apply_rope, _rmsnorm_fwd, _sigmoid, _softmax


@dataclass
class StreamingResult:
    logits: np.ndarray
    persistent_kv_entries: int          # total (token * layer) KV pairs retained at end
    persistent_kv_floats: int           # total scalar elements across K and V tensors
    bf16_bytes: int                     # persistent_kv_floats * 2 bytes (BF16)
    fp32_bytes: int                     # persistent_kv_floats * 4 bytes (FP32)
    actual_numpy_bytes: int             # sum of .nbytes of live NumPy arrays in cache (float64)


def streaming_forward(
    model: MiniLastKV,
    tokens: np.ndarray,
    mode: str = "lastkv",
) -> StreamingResult:
    """Run true incremental chunk-by-chunk inference with explicit KV-cache eviction."""
    assert mode in ("full_kv", "lastkv", "lastkv_no_blend")
    B, T = tokens.shape
    C = model.cfg.chunk_size
    assert T % C == 0
    n_chunks = T // C
    L = model.cfg.n_layers
    H = model.cfg.n_heads
    d_h = model.cfg.d_head
    D = model.cfg.d_model
    inv_sqrt_dh = 1.0 / np.sqrt(d_h)
    alphas = _sigmoid(model.params["gate_logits"])
    local_causal = np.triu(np.full((C, C), -1e9, dtype=np.float64), k=1)

    # Persistent KV cache structures
    # For full_kv: per-layer concatenated K, V of shape (B, H, T_past, d_h)
    full_k: List[Optional[np.ndarray]] = [None] * L
    full_v: List[Optional[np.ndarray]] = [None] * L

    # For lastkv:
    #   shared_last_k/v: (B, H, T_past, d_h) from layer L-1 ONLY
    #   boundary_k/v:    list of length L-1, each (B, H, C, d_h) for chunk c-1 ONLY
    shared_last_k: Optional[np.ndarray] = None
    shared_last_v: Optional[np.ndarray] = None
    boundary_k: Optional[List[np.ndarray]] = None
    boundary_v: Optional[List[np.ndarray]] = None

    chunk_logits: List[np.ndarray] = []

    for c in range(n_chunks):
        t0, t1 = c * C, (c + 1) * C
        tok_c = tokens[:, t0:t1]
        cos_c = model.cos_table[t0:t1]
        sin_c = model.sin_table[t0:t1]
        x = model.params["tok_emb"][tok_c]

        cur_k: List[np.ndarray] = []
        cur_v: List[np.ndarray] = []

        for l in range(L):
            h1, _ = _rmsnorm_fwd(x, model.params[f"l{l}_ln1"])
            Q_pre = (h1 @ model.params[f"l{l}_wq"]).reshape(B, C, H, d_h).transpose(0, 2, 1, 3)
            K_pre = (h1 @ model.params[f"l{l}_wk"]).reshape(B, C, H, d_h).transpose(0, 2, 1, 3)
            V_c = (h1 @ model.params[f"l{l}_wv"]).reshape(B, C, H, d_h).transpose(0, 2, 1, 3)
            Q_c = _apply_rope(Q_pre, cos_c, sin_c)
            K_c = _apply_rope(K_pre, cos_c, sin_c)
            cur_k.append(K_c)
            cur_v.append(V_c)

            if c == 0:
                K_all, V_all = K_c, V_c
            elif mode == "full_kv":
                K_all = np.concatenate([full_k[l], K_c], axis=2)
                V_all = np.concatenate([full_v[l], V_c], axis=2)
            elif mode == "lastkv" and l < L - 1 and boundary_k is not None:
                a = alphas[l][None, :, None, None]
                k_prev_last = shared_last_k[:, :, -C:, :]
                v_prev_last = shared_last_v[:, :, -C:, :]
                k_bnd = (1.0 - a) * boundary_k[l] + a * k_prev_last
                v_bnd = (1.0 - a) * boundary_v[l] + a * v_prev_last
                if c > 1:
                    K_all = np.concatenate([shared_last_k[:, :, :-C, :], k_bnd, K_c], axis=2)
                    V_all = np.concatenate([shared_last_v[:, :, :-C, :], v_bnd, V_c], axis=2)
                else:
                    K_all = np.concatenate([k_bnd, K_c], axis=2)
                    V_all = np.concatenate([v_bnd, V_c], axis=2)
            else:
                K_all = np.concatenate([shared_last_k, K_c], axis=2)
                V_all = np.concatenate([shared_last_v, V_c], axis=2)

            scores = np.matmul(Q_c, K_all.transpose(0, 1, 3, 2)) * inv_sqrt_dh
            scores[:, :, :, c * C :] += local_causal[None, None, :, :]
            attn = _softmax(scores, axis=-1)
            ctx = np.matmul(attn, V_all).transpose(0, 2, 1, 3).reshape(B, C, D)
            x = x + ctx @ model.params[f"l{l}_wo"]

            h2, _ = _rmsnorm_fwd(x, model.params[f"l{l}_ln2"])
            ff = np.tanh(h2 @ model.params[f"l{l}_w1"] + model.params[f"l{l}_b1"])
            x = x + ff @ model.params[f"l{l}_w2"] + model.params[f"l{l}_b2"]

        xf, _ = _rmsnorm_fwd(x, model.params["ln_f"])
        chunk_logits.append(xf @ model.params["lm_head"])

        # Commit chunk c into persistent KV cache & evict retired per-layer KV!
        if mode == "full_kv":
            for l in range(L):
                full_k[l] = cur_k[l] if full_k[l] is None else np.concatenate([full_k[l], cur_k[l]], axis=2)
                full_v[l] = cur_v[l] if full_v[l] is None else np.concatenate([full_v[l], cur_v[l]], axis=2)
        else:
            shared_last_k = cur_k[L - 1] if shared_last_k is None else np.concatenate([shared_last_k, cur_k[L - 1]], axis=2)
            shared_last_v = cur_v[L - 1] if shared_last_v is None else np.concatenate([shared_last_v, cur_v[L - 1]], axis=2)
            if mode == "lastkv":
                # Keep ONLY the latest chunk's layers 0..L-2 as boundary cache; older boundary is evicted!
                boundary_k = cur_k[: L - 1]
                boundary_v = cur_v[: L - 1]

    # Measure exact live persistent KV arrays
    if mode == "full_kv":
        live_arrays = [a for a in full_k + full_v if a is not None]
        entries = L * T
    elif mode == "lastkv":
        live_arrays = [shared_last_k, shared_last_v] + list(boundary_k or []) + list(boundary_v or [])
        entries = T + (L - 1) * C
    else:
        live_arrays = [shared_last_k, shared_last_v]
        entries = T

    total_floats = int(sum(arr.size for arr in live_arrays))
    actual_bytes = int(sum(arr.nbytes for arr in live_arrays))

    return StreamingResult(
        logits=np.concatenate(chunk_logits, axis=1),
        persistent_kv_entries=entries,
        persistent_kv_floats=total_floats,
        bf16_bytes=total_floats * 2,
        fp32_bytes=total_floats * 4,
        actual_numpy_bytes=actual_bytes,
    )


def measure_kv_scaling(
    model: MiniLastKV,
    lengths: List[int] = [64, 256, 1024, 4096],
) -> List[Dict[str, float]]:
    """Measure real persistent KV-cache bytes for Full-KV vs LastKV across context lengths."""
    rows = []
    rng = np.random.default_rng(0)
    for T in lengths:
        toks = rng.integers(0, model.cfg.vocab_size, size=(1, T), dtype=np.int64)
        res_full = streaming_forward(model, toks, mode="full_kv")
        res_last = streaming_forward(model, toks, mode="lastkv")
        reduction_pct = (1.0 - res_last.bf16_bytes / res_full.bf16_bytes) * 100.0
        ratio = res_full.bf16_bytes / res_last.bf16_bytes
        rows.append({
            "seq_len": T,
            "full_kv_entries": res_full.persistent_kv_entries,
            "lastkv_entries": res_last.persistent_kv_entries,
            "full_kv_bf16_bytes": res_full.bf16_bytes,
            "lastkv_bf16_bytes": res_last.bf16_bytes,
            "reduction_pct": round(reduction_pct, 2),
            "compression_ratio": round(ratio, 2),
        })
    return rows
