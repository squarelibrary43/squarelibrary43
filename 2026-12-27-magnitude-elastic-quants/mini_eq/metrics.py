"""保真度指标：Forward KL、Top-1 一致率、EAR = 1 - 总变差。"""
from __future__ import annotations

import numpy as np

from .model import softmax


def fidelity(ref_logits: np.ndarray, q_logits: np.ndarray) -> dict:
    p = softmax(ref_logits.astype(np.float64))
    q = softmax(q_logits.astype(np.float64))
    eps = 1e-12
    kl = np.sum(p * (np.log(p + eps) - np.log(q + eps)), axis=1)
    tv = 0.5 * np.sum(np.abs(p - q), axis=1)
    top1 = np.mean(np.argmax(p, axis=1) == np.argmax(q, axis=1))
    return {"forward_kl": float(np.mean(kl)), "top1_agreement": float(top1),
            "ear": float(1.0 - np.mean(tv))}
