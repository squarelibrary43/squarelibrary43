"""QAD-lite：离散码冻结，每档各自用校准激活拟合私有 FP16 行缩放。

官方联合 QAD 会同时蒸馏每档私有的行缩放、norm 与 router；这里只做行缩放：
1) 逐层最小二乘：在该档量化网络自身的层输入上，令 s_o * (h·w_q[o]) + b_o 逼近
   FP32 权重在同一输入上的输出 h·w_fp[o] + b_o；
2) 少量全网络梯度步：以教师 softmax 为目标的 Forward KL，只更新行缩放（Adam）。
行缩放以 FP16 保存，与官方每档私有 FP16 row scale 对应。
"""
from __future__ import annotations

import numpy as np

from .model import forward, forward_acts, softmax


def fit_row_scales_ls(params, qweights, x_cal):
    n_layers = len(params)
    scales = [np.ones(p[0].shape[0], dtype=np.float32) for p in params]
    for i in range(n_layers):
        h_q = forward_acts(params, x_cal, weights=qweights, row_scales=scales)[i]
        w_fp, b = params[i]
        w_q = qweights[i]
        pred = h_q @ w_q.T
        target = h_q @ w_fp.T
        num = np.sum(pred * target, axis=0)
        den = np.sum(pred * pred, axis=0)
        s = np.where(den > 1e-20, num / np.where(den > 1e-20, den, 1.0), 1.0)
        scales[i] = s.astype(np.float16).astype(np.float32)
    return scales


def _kl_and_grad_logits(teacher_logits, student_logits):
    p = softmax(teacher_logits.astype(np.float64))
    q = softmax(student_logits.astype(np.float64))
    n = p.shape[0]
    kl = float(np.mean(np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12)), axis=1)))
    return kl, ((q - p) / n).astype(np.float32)


def refine_row_scales_kl(params, qweights, scales, x_cal, teacher_logits, steps=40, lr=0.02):
    scales = [s.copy() for s in scales]
    m = [np.zeros_like(s) for s in scales]
    v = [np.zeros_like(s) for s in scales]
    b1, b2, eps = 0.9, 0.999, 1e-8
    history = []
    for t in range(1, steps + 1):
        acts = forward_acts(params, x_cal, weights=qweights, row_scales=scales)
        # 前向并缓存每层缩放前的线性输出
        pre = []
        h = x_cal
        zs_post = []
        for i, (w, b) in enumerate(zip(qweights, [p[1] for p in params])):
            z = h @ w.T
            pre.append(z)
            z = z * scales[i][None, :] + b
            zs_post.append(z)
            h = np.maximum(z, 0.0) if i < len(params) - 1 else z
        logits = h
        kl, g = _kl_and_grad_logits(teacher_logits, logits)
        history.append(kl)
        grads = [None] * len(params)
        for i in reversed(range(len(params))):
            grads[i] = np.sum(g * pre[i], axis=0)
            if i > 0:
                gh = (g * scales[i][None, :]) @ qweights[i]
                g = gh * (zs_post[i - 1] > 0)
        for i in range(len(params)):
            m[i] = b1 * m[i] + (1 - b1) * grads[i]
            v[i] = b2 * v[i] + (1 - b2) * grads[i] ** 2
            mh = m[i] / (1 - b1 ** t)
            vh = v[i] / (1 - b2 ** t)
            scales[i] = scales[i] - lr * mh / (np.sqrt(vh) + eps)
    # 以 FP16 保存
    scales = [s.astype(np.float16).astype(np.float32) for s in scales]
    kl_final, _ = _kl_and_grad_logits(teacher_logits, forward(params, x_cal, weights=qweights, row_scales=scales))
    history.append(kl_final)
    return scales, history


def qad_lite(params, qweights, x_cal, teacher_logits, steps=40, lr=0.02):
    s0 = fit_row_scales_ls(params, qweights, x_cal)
    s1, hist = refine_row_scales_kl(params, qweights, s0, x_cal, teacher_logits, steps=steps, lr=lr)
    return s0, s1, hist
