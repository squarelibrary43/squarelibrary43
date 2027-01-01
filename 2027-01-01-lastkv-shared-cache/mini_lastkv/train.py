"""Training, LastKV retrofitting, and evaluation utilities for Mini-LastKV."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from .data import (
    ALL_QUERY_POS,
    QUERY_POS_BOUNDARY,
    QUERY_POS_RETIRED,
    QUERY_POS_TWOHOP,
)
from .model import MiniLastKV, _softmax


def compute_loss_and_dlogits(
    logits: np.ndarray,
    tokens: np.ndarray,
    query_weight: float = 8.0,
) -> Tuple[float, float, np.ndarray]:
    """Compute weighted next-token cross-entropy loss (emphasizing query answer positions).

    Returns:
        (total_loss, query_only_loss, dlogits)
    """
    B, T, V = logits.shape
    pred_logits = logits[:, :-1, :]  # (B, T-1, V)
    targets = tokens[:, 1:]          # (B, T-1)

    probs = _softmax(pred_logits, axis=-1)
    b_idx = np.arange(B)[:, None]
    t_idx = np.arange(T - 1)[None, :]
    target_probs = np.clip(probs[b_idx, t_idx, targets], 1e-12, 1.0)
    nll = -np.log(target_probs)  # (B, T-1)

    # Weight query answer positions strongly while keeping mild LM loss on other positions
    weights = np.full((T - 1,), 0.15, dtype=np.float64)
    for pos in ALL_QUERY_POS:
        weights[pos] = query_weight
    weights = weights / np.sum(weights)  # normalize across positions

    total_loss = float(np.mean(np.sum(nll * weights[None, :], axis=1)))
    query_loss = float(np.mean(nll[:, ALL_QUERY_POS]))

    dpred = probs.copy()
    dpred[b_idx, t_idx, targets] -= 1.0
    dpred *= (weights[None, :, None] / B)

    dlogits = np.zeros_like(logits)
    dlogits[:, :-1, :] = dpred
    return total_loss, query_loss, dlogits


def evaluate_model(
    model: MiniLastKV,
    tokens: np.ndarray,
    mode: str,
    batch_size: int = 64,
) -> Dict[str, float]:
    """Evaluate query accuracy broken down by boundary, retired long-range, and 2-hop queries."""
    N = tokens.shape[0]
    all_preds = []
    q_losses = []
    tot_losses = []

    for i in range(0, N, batch_size):
        batch = tokens[i : i + batch_size]
        logits = model.forward(batch, mode=mode, return_cache=False)
        tl, ql, _ = compute_loss_and_dlogits(logits, batch)
        tot_losses.append(tl * len(batch))
        q_losses.append(ql * len(batch))
        preds = np.argmax(logits[:, :-1, :], axis=-1)  # (b, T-1)
        all_preds.append(preds)

    preds = np.concatenate(all_preds, axis=0)
    targets = tokens[:, 1:]

    def _acc(positions: List[int]) -> float:
        return float(np.mean(preds[:, positions] == targets[:, positions]))

    return {
        "overall_query_acc": _acc(ALL_QUERY_POS),
        "boundary_acc": _acc(QUERY_POS_BOUNDARY),
        "retired_long_range_acc": _acc(QUERY_POS_RETIRED),
        "two_hop_acc": _acc(QUERY_POS_TWOHOP),
        "query_loss": float(np.sum(q_losses) / N),
        "total_loss": float(np.sum(tot_losses) / N),
    }


def train_model(
    model: MiniLastKV,
    train_tokens: np.ndarray,
    test_tokens: np.ndarray,
    mode: str,
    steps: int = 240,
    batch_size: int = 32,
    lr: float = 4e-3,
    weight_decay: float = 1e-4,
    seed: int = 123,
    eval_every: int = 60,
) -> Dict[str, object]:
    """Train MiniLastKV with AdamW and cosine LR decay."""
    rng = np.random.default_rng(seed)
    m = {k: np.zeros_like(v) for k, v in model.params.items()}
    v = {k: np.zeros_like(val) for k, val in model.params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    history: List[Dict[str, float]] = []
    N = train_tokens.shape[0]

    for step in range(1, steps + 1):
        idx = rng.integers(0, N, size=batch_size)
        batch = train_tokens[idx]

        logits, cache = model.forward(batch, mode=mode, return_cache=True)
        total_loss, query_loss, dlogits = compute_loss_and_dlogits(logits, batch)
        grads = model.backward(dlogits, cache)

        # Global gradient norm clipping
        gnorm = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        clip_coef = min(1.0, 2.0 / (gnorm + 1e-12))

        # Cosine schedule with short warmup
        if step <= 15:
            cur_lr = lr * (step / 15.0)
        else:
            prog = (step - 15) / max(1, steps - 15)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * prog)))

        for k, param in model.params.items():
            g = grads[k] * clip_coef
            m[k] = beta1 * m[k] + (1.0 - beta1) * g
            v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
            m_hat = m[k] / (1.0 - beta1 ** step)
            v_hat = v[k] / (1.0 - beta2 ** step)
            if param.ndim >= 2:
                param *= (1.0 - cur_lr * weight_decay)
            param -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

        if step % eval_every == 0 or step == steps:
            metrics = evaluate_model(model, test_tokens, mode=mode)
            metrics["step"] = step
            metrics["train_query_loss"] = query_loss
            history.append(metrics)

    final_metrics = evaluate_model(model, test_tokens, mode=mode)
    return {
        "final": final_metrics,
        "history": history,
    }


def retrofit_to_lastkv(
    full_kv_model: MiniLastKV,
    train_tokens: np.ndarray,
    test_tokens: np.ndarray,
    retrofit_steps: int = 50,
    batch_size: int = 32,
    lr: float = 3e-3,
    seed: int = 999,
) -> Tuple[MiniLastKV, Dict[str, object]]:
    """Retrofit a pretrained Full-KV model into LastKV with a small fraction of compute."""
    retro = full_kv_model.clone()
    # Initialize boundary gate slightly toward local KV (alpha ~ 0.35) for smooth handoff
    retro.params["gate_logits"][:] = -0.6
    res = train_model(
        retro,
        train_tokens=train_tokens,
        test_tokens=test_tokens,
        mode="lastkv",
        steps=retrofit_steps,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        eval_every=max(10, retrofit_steps // 2),
    )
    return retro, res
