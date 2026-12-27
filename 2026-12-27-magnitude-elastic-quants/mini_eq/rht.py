"""RHT256：确定性块 256 随机 Hadamard 变换（输入旋转）。

对最后一维按 256 分块：y = H (s ⊙ x) / sqrt(256)，其中 s 为所有张量共享的
确定性 ±1 符号向量，H 为 Walsh-Hadamard 矩阵。H/sqrt(256) 正交且对称，
因此逆变换为 x = s ⊙ (H y / sqrt(256))。
"""
from __future__ import annotations

import numpy as np

BLOCK = 256
RHT_SEED = 20261225  # 确定性：所有张量共享同一符号向量


def shared_signs(seed: int = RHT_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=BLOCK)


def fwht(x: np.ndarray, dtype=np.float32) -> np.ndarray:
    """未归一化快速 Walsh-Hadamard 变换（最后一维长度须为 2 的幂）。"""
    a = np.array(x, dtype=dtype, copy=True)
    n = a.shape[-1]
    if n & (n - 1):
        raise ValueError("FWHT length must be a power of two")
    lead = a.shape[:-1]
    h = 1
    while h < n:
        a = a.reshape(*lead, n // (2 * h), 2, h)
        even = a[..., 0, :].copy()
        odd = a[..., 1, :].copy()
        a[..., 0, :] = even + odd
        a[..., 1, :] = even - odd
        a = a.reshape(*lead, n)
        h *= 2
    return a


def _blocks(x: np.ndarray, dtype=np.float32) -> np.ndarray:
    x = np.asarray(x, dtype=dtype)
    if x.shape[-1] % BLOCK:
        raise ValueError("last dimension must be a multiple of 256")
    return x.reshape(*x.shape[:-1], x.shape[-1] // BLOCK, BLOCK)


def rht_forward(x: np.ndarray, signs: np.ndarray | None = None, dtype=np.float32) -> np.ndarray:
    s = shared_signs() if signs is None else signs
    b = _blocks(x, dtype)
    y = fwht(b * np.asarray(s, dtype=dtype), dtype) / np.sqrt(BLOCK)
    return y.reshape(np.asarray(x).shape).astype(dtype)


def rht_inverse(y: np.ndarray, signs: np.ndarray | None = None, dtype=np.float32) -> np.ndarray:
    s = shared_signs() if signs is None else signs
    b = _blocks(y, dtype)
    x = fwht(b, dtype) / np.sqrt(BLOCK) * np.asarray(s, dtype=dtype)
    return x.reshape(np.asarray(y).shape).astype(dtype)


def outlier_stats(x: np.ndarray) -> dict:
    """max-abs、max-abs/RMS、超额峰度（高斯为 0）。"""
    v = np.asarray(x, dtype=np.float64).ravel()
    rms = float(np.sqrt(np.mean(v * v)))
    c = v - v.mean()
    var = float(np.mean(c * c))
    kurt = float(np.mean(c ** 4) / (var * var) - 3.0) if var > 0 else 0.0
    mx = float(np.max(np.abs(v)))
    return {"max_abs": mx, "rms": rms, "max_abs_over_rms": mx / rms if rms > 0 else 0.0,
            "excess_kurtosis": kurt}
