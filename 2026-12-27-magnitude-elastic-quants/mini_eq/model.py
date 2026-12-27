"""小 NumPy 教师模型：合成数据上的 MLP 分类器，输入带少量人为离群通道。"""
from __future__ import annotations

import numpy as np

SEED = 20261227
OUTLIER_DIMS = (3, 77, 200)


def make_data(n: int, rng: np.random.Generator, d: int = 256, n_classes: int = 8,
              centers: np.ndarray | None = None, outlier_dims=OUTLIER_DIMS,
              outlier_gain: float = 8.0, center_scale: float = 30.0):
    if centers is None:
        centers = rng.standard_normal((n_classes, d)).astype(np.float32)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        centers *= center_scale
    y = rng.integers(0, n_classes, size=n)
    x = centers[y] + rng.standard_normal((n, d)).astype(np.float32) * 1.5
    # 少量通道混入重尾离群值（与类别无关），模拟激活离群通道
    for j in outlier_dims:
        x[:, j] += outlier_gain * rng.standard_t(2.0, size=n).astype(np.float32)
    return x.astype(np.float32), y.astype(np.int64), centers


def init_mlp(rng, dims=(256, 256, 256, 8)):
    params = []
    for a, b in zip(dims[:-1], dims[1:]):
        w = rng.standard_normal((b, a)).astype(np.float32) * np.sqrt(2.0 / a)
        params.append([w, np.zeros(b, dtype=np.float32)])
    return params


def forward(params, x, weights=None, row_scales=None):
    """weights：替换的权重列表；row_scales：每层每输出行的私有缩放（可选）。"""
    ws = [p[0] for p in params] if weights is None else weights
    bs = [p[1] for p in params]
    h = x
    for i, (w, b) in enumerate(zip(ws, bs)):
        z = h @ w.T
        if row_scales is not None and row_scales[i] is not None:
            z = z * row_scales[i][None, :]
        z = z + b
        h = np.maximum(z, 0.0) if i < len(params) - 1 else z
    return h


def forward_acts(params, x, weights=None, row_scales=None):
    """返回每层输入激活列表（长度 = 层数）。"""
    ws = [p[0] for p in params] if weights is None else weights
    bs = [p[1] for p in params]
    h = x
    acts = []
    for i, (w, b) in enumerate(zip(ws, bs)):
        acts.append(h)
        z = h @ w.T
        if row_scales is not None and row_scales[i] is not None:
            z = z * row_scales[i][None, :]
        z = z + b
        h = np.maximum(z, 0.0) if i < len(params) - 1 else z
    return acts


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_mlp(steps=800, batch=128, lr=0.02, seed=SEED):
    rng = np.random.default_rng(seed)
    x, y, centers = make_data(4096, rng)
    params = init_mlp(rng)
    for t in range(steps):
        idx = rng.integers(0, len(x), size=batch)
        xb, yb = x[idx], y[idx]
        acts = forward_acts(params, xb)
        logits = forward(params, xb)
        p = softmax(logits)
        g = p.copy()
        g[np.arange(batch), yb] -= 1.0
        g /= batch
        cur_lr = lr * (0.2 + 0.8 * (1 - t / steps))
        for i in reversed(range(len(params))):
            w, b = params[i]
            gw = g.T @ acts[i]
            gb = g.sum(axis=0)
            if i > 0:
                gh = g @ w
                g = gh * (acts[i] > 0)
            w -= cur_lr * gw
            b -= cur_lr * gb
    return params, centers


def inject_weight_outliers(params, gain=3.0, cols=OUTLIER_DIMS):
    """训练后把每个权重矩阵的少数输入列放大，制造权重离群通道（FP32 参考即注入后的模型）。"""
    out = []
    for w, b in params:
        w2 = w.copy()
        for c in cols:
            if c < w2.shape[1]:
                w2[:, c] *= gain
        out.append([w2, b.copy()])
    return out


def accuracy(logits, y):
    return float(np.mean(np.argmax(logits, axis=1) == y))
