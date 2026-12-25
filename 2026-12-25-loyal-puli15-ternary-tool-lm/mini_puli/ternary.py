"""Ternary (-1, 0, +1) quantization, 2-bit / 5-trit bit-packing, multiplication-free matmul, Q4 baseline, and Q8 KV cache."""

from __future__ import annotations

from typing import Tuple
import numpy as np


def absmean_ternary_quant(w: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-output-channel (row) absmean ternary quantization (BitNet b1.58 / Puli-style).

    Args:
        w: float32 weight matrix of shape (out_features, in_features).
    Returns:
        q: int8 array in {-1, 0, +1} of shape (out_features, in_features).
        scale: float32 per-row scale gamma of shape (out_features, 1).
        w_hat: dequantized float32 weights q * scale.
    """
    scale = np.mean(np.abs(w), axis=-1, keepdims=True).astype(np.float32)
    scale = np.maximum(scale, eps)
    q = np.clip(np.round(w / scale), -1.0, 1.0).astype(np.int8)
    w_hat = q.astype(np.float32) * scale
    return q, scale, w_hat


def int4_group_quant(w: np.ndarray, group_size: int = 16, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plain symmetric per-group INT4 (Q4) baseline quantization (values in [-7, +7])."""
    out_f, in_f = w.shape
    pad = (group_size - (in_f % group_size)) % group_size
    if pad > 0:
        w_pad = np.pad(w, ((0, 0), (0, pad)), mode="constant")
    else:
        w_pad = w
    n_groups = w_pad.shape[1] // group_size
    wg = w_pad.reshape(out_f, n_groups, group_size)
    max_abs = np.max(np.abs(wg), axis=-1, keepdims=True).astype(np.float32)
    scale = np.maximum(max_abs / 7.0, eps)
    q = np.clip(np.round(wg / scale), -7.0, 7.0).astype(np.int8)
    w_hat = (q.astype(np.float32) * scale).reshape(out_f, -1)[:, :in_f]
    return q, scale.astype(np.float16), w_hat


def pack_2bit(q: np.ndarray) -> bytes:
    """Pack int8 ternary array in {-1, 0, +1} into 2 bits per weight (4 weights/byte = 8.0x smaller than FP16).

    Encoding: -1 -> 0 (00), 0 -> 1 (01), +1 -> 2 (10).
    """
    flat = q.reshape(-1)
    u = (flat + 1).astype(np.uint8)  # 0, 1, 2
    pad = (4 - (u.size % 4)) % 4
    if pad:
        u = np.pad(u, (0, pad), constant_values=1)  # pad with 0 weight (encoded as 1)
    u4 = u.reshape(-1, 4)
    packed = (u4[:, 0] | (u4[:, 1] << 2) | (u4[:, 2] << 4) | (u4[:, 3] << 6)).astype(np.uint8)
    return packed.tobytes()


def unpack_2bit(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Losslessly unpack 2-bit packed ternary bytes back to int8 {-1, 0, +1}."""
    total = int(np.prod(shape))
    packed = np.frombuffer(data, dtype=np.uint8)
    u0 = packed & 0x03
    u1 = (packed >> 2) & 0x03
    u2 = (packed >> 4) & 0x03
    u3 = (packed >> 6) & 0x03
    u = np.stack([u0, u1, u2, u3], axis=-1).reshape(-1)[:total]
    return (u.astype(np.int8) - 1).reshape(shape)


def pack_5trit(q: np.ndarray) -> bytes:
    """Base-3 pack 5 ternary weights per byte (3^5 = 243 <= 255 -> 1.60 bits/weight = 10.0x smaller than FP16)."""
    flat = q.reshape(-1)
    u = (flat + 1).astype(np.uint16)  # 0, 1, 2
    pad = (5 - (u.size % 5)) % 5
    if pad:
        u = np.pad(u, (0, pad), constant_values=1)
    u5 = u.reshape(-1, 5)
    packed = (
        u5[:, 0]
        + u5[:, 1] * 3
        + u5[:, 2] * 9
        + u5[:, 3] * 27
        + u5[:, 4] * 81
    ).astype(np.uint8)
    return packed.tobytes()


def unpack_5trit(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Losslessly unpack 5-trit/byte base-3 packed bytes back to int8 {-1, 0, +1}."""
    total = int(np.prod(shape))
    p = np.frombuffer(data, dtype=np.uint8).astype(np.int16)
    d0 = p % 3
    p = p // 3
    d1 = p % 3
    p = p // 3
    d2 = p % 3
    p = p // 3
    d3 = p % 3
    d4 = p // 3
    u = np.stack([d0, d1, d2, d3, d4], axis=-1).reshape(-1)[:total]
    return (u.astype(np.int8) - 1).reshape(shape)


def ternary_linear_addsub(x: np.ndarray, q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Multiplication-free ternary linear projection y = (x @ q.T) * scale.T.

    Avoids float weight multiplication inside the inner product by splitting into
    positive (+1) and negative (-1) binary indicator masks and subtracting:
        acc = sum_{j: q[i,j]==+1} x[..., j] - sum_{j: q[i,j]==-1} x[..., j]
    Then scales each output channel once by gamma[i].
    """
    orig_shape = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1]).astype(np.float32)
    pos_mask = (q == 1).astype(np.float32)
    neg_mask = (q == -1).astype(np.float32)
    # Pure add/sub accumulation using binary masks (no float weight values)
    acc = (x2 @ pos_mask.T) - (x2 @ neg_mask.T)
    y = acc * scale.reshape(1, -1)
    return y.reshape(*orig_shape, q.shape[0])


def q8_kv_quant_dequant(t: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-token symmetric INT8 KV-cache quantization + dequantization (q8 KV cache)."""
    max_abs = np.max(np.abs(t), axis=-1, keepdims=True)
    scale = np.maximum(max_abs / 127.0, eps)
    q = np.clip(np.round(t / scale), -127.0, 127.0).astype(np.int8)
    return (q.astype(np.float32) * scale).astype(np.float32)


def ternary_sparsity_stats(q: np.ndarray) -> dict:
    total = int(q.size)
    n_neg = int(np.sum(q == -1))
    n_zero = int(np.sum(q == 0))
    n_pos = int(np.sum(q == 1))
    return {
        "total": total,
        "neg_frac": n_neg / total,
        "zero_frac": n_zero / total,
        "pos_frac": n_pos / total,
    }
