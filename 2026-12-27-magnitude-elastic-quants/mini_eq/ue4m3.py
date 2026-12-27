"""UE4M3：无符号 8 位浮点（4 位指数 + 3 位尾数）的量化 / 反量化。

本复刻采用的约定（公开资料未给出 UE4M3 的精确定义，此为合理模拟）：
- 8 位存储，位布局 0 eeee mmm。4 位指数 + 3 位尾数只用 7 位，因此最高位保留为 0，
  有效编码为 0..127；指数偏置 7；
- 指数 0：次正规数 (m/8) * 2^-6；
- 指数 1..15：正规数 (1 + m/8) * 2^(e-7)，指数 15 不作 NaN/Inf，
  因此最大值为 (1 + 7/8) * 2^8 = 480，最小正次正规数为 2^-9。
"""
from __future__ import annotations

import numpy as np

UE4M3_MAX = 480.0
N_CODES = 128


def ue4m3_decode_codes(codes: np.ndarray) -> np.ndarray:
    c = np.asarray(codes, dtype=np.int32) & 0x7F  # 最高位保留
    e = c >> 3
    m = c & 7
    normal = (1.0 + m / 8.0) * np.exp2(e - 7)
    sub = (m / 8.0) * np.exp2(-6)
    return np.where(e == 0, sub, normal).astype(np.float32)


UE4M3_TABLE = ue4m3_decode_codes(np.arange(N_CODES))


def ue4m3_quantize(x: np.ndarray) -> np.ndarray:
    """返回最近可表示值对应的 uint8 编码（并列时取较小编码）。"""
    v = np.clip(np.asarray(x, dtype=np.float32), 0.0, UE4M3_MAX)
    idx = np.searchsorted(UE4M3_TABLE, v)
    idx_hi = np.clip(idx, 0, N_CODES - 1)
    idx_lo = np.clip(idx - 1, 0, N_CODES - 1)
    d_hi = np.abs(UE4M3_TABLE[idx_hi] - v)
    d_lo = np.abs(UE4M3_TABLE[idx_lo] - v)
    codes = np.where(d_lo <= d_hi, idx_lo, idx_hi)
    return codes.astype(np.uint8)


def ue4m3_dequantize(codes: np.ndarray) -> np.ndarray:
    return UE4M3_TABLE[np.asarray(codes, dtype=np.uint8) & 0x7F]


def ue4m3_round(x: np.ndarray) -> np.ndarray:
    return ue4m3_dequantize(ue4m3_quantize(x))


def ue4m3_ceil(x: np.ndarray) -> np.ndarray:
    """向上取到不小于 x 的最小 UE4M3 值（超过 480 时截断为 480）。"""
    v = np.clip(np.asarray(x, dtype=np.float32), 0.0, UE4M3_MAX)
    idx = np.clip(np.searchsorted(UE4M3_TABLE, v, side="left"), 0, N_CODES - 1)
    return UE4M3_TABLE[idx]
