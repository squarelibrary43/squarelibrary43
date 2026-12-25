"""AdamW training, FP32 teacher pretraining, Ternary QAT + Teacher KL Distillation, and evaluation."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple
import numpy as np

from .data import Example, ID_TO_TOKEN, PAD_ID, evaluate_prediction
from .model import MiniPuliLM, softmax


class AdamW:
    def __init__(self, params: Dict[str, np.ndarray], lr: float = 3e-3, weight_decay: float = 1e-2):
        self.lr = lr
        self.wd = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray], lr: Optional[float] = None) -> None:
        self.t += 1
        step_lr = self.lr if lr is None else lr
        b1, b2, eps = 0.9, 0.999, 1e-8
        # Global gradient norm clip for stability
        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        norm = np.sqrt(total_sq)
        clip = 1.0 / norm if norm > 1.0 else 1.0

        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t
        for k, p in params.items():
            g = grads[k] * clip
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            if p.ndim >= 2:
                p *= 1.0 - step_lr * self.wd
            p -= step_lr * m_hat / (np.sqrt(v_hat) + eps)


def collate_batch(examples: List[Example]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (input_ids, target_ids, loss_mask) where loss_mask=1 only on target response tokens."""
    encoded = [ex.encode_full() for ex in examples]
    prompt_lens = [len(ex.encode_prompt()) for ex in examples]
    max_len = max(len(seq) for seq in encoded)
    B = len(examples)
    inp = np.full((B, max_len - 1), PAD_ID, dtype=np.int64)
    tgt = np.full((B, max_len - 1), PAD_ID, dtype=np.int64)
    mask = np.zeros((B, max_len - 1), dtype=np.float32)

    for i, (seq, plen) in enumerate(zip(encoded, prompt_lens)):
        L = len(seq) - 1
        inp[i, :L] = seq[:-1]
        tgt[i, :L] = seq[1:]
        # Supervise only response tokens (from prompt_len - 1 onward)
        mask[i, plen - 1 : L] = 1.0
    return inp, tgt, mask


def ce_and_kl_loss_grad(
    logits: np.ndarray,
    tgt: np.ndarray,
    mask: np.ndarray,
    teacher_probs: Optional[np.ndarray] = None,
    kl_alpha: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """Compute masked CE + optional forward KL(p_teacher || p_student) loss and dlogits."""
    B, T, V = logits.shape
    probs = softmax(logits, axis=-1)
    denom = float(np.sum(mask)) + 1e-8

    # Cross-entropy
    gold_probs = probs[np.arange(B)[:, None], np.arange(T)[None, :], tgt]
    ce_loss = -float(np.sum(np.log(np.maximum(gold_probs, 1e-12)) * mask)) / denom

    one_hot = np.zeros_like(probs)
    one_hot[np.arange(B)[:, None], np.arange(T)[None, :], tgt] = 1.0
    dlogits_ce = (probs - one_hot) * (mask[:, :, None] / denom)

    if teacher_probs is None or kl_alpha <= 0.0:
        return ce_loss, dlogits_ce

    # Forward KL: sum p_t * (log p_t - log p_s)
    kl_per_tok = np.sum(
        teacher_probs * (np.log(np.maximum(teacher_probs, 1e-12)) - np.log(np.maximum(probs, 1e-12))),
        axis=-1,
    )
    kl_loss = float(np.sum(kl_per_tok * mask)) / denom
    dlogits_kl = (probs - teacher_probs) * (mask[:, :, None] / denom)

    loss = (1.0 - kl_alpha) * ce_loss + kl_alpha * kl_loss
    dlogits = (1.0 - kl_alpha) * dlogits_ce + kl_alpha * dlogits_kl
    return loss, dlogits


def train_model(
    model: MiniPuliLM,
    train_data: List[Example],
    steps: int = 360,
    batch_size: int = 48,
    lr: float = 4e-3,
    quant_mode: str = "fp32",
    teacher: Optional[MiniPuliLM] = None,
    kl_alpha: float = 0.5,
    seed: int = 123,
) -> Dict[str, object]:
    """Train either the FP32 teacher or a STE Ternary QAT + Teacher KL distilled student."""
    rng = np.random.default_rng(seed)
    opt = AdamW(model.params, lr=lr, weight_decay=1e-2)
    t0 = time.perf_counter()
    losses: List[float] = []

    for step in range(1, steps + 1):
        idxs = rng.integers(0, len(train_data), size=batch_size)
        batch = [train_data[int(i)] for i in idxs]
        inp, tgt, mask = collate_batch(batch)

        teacher_probs = None
        if teacher is not None and kl_alpha > 0.0:
            t_logits, _ = teacher.forward(inp, quant_mode="fp32", need_cache=False)
            teacher_probs = softmax(t_logits, axis=-1)

        logits, cache = model.forward(inp, quant_mode=quant_mode, need_cache=True)
        loss, dlogits = ce_and_kl_loss_grad(logits, tgt, mask, teacher_probs=teacher_probs, kl_alpha=kl_alpha)
        grads = model.backward(dlogits, cache)

        # Cosine LR schedule with short warmup
        warmup = max(1, steps // 12)
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        opt.step(model.params, grads, lr=float(cur_lr))
        losses.append(float(loss))

    elapsed = time.perf_counter() - t0
    return {
        "steps": steps,
        "elapsed_sec": round(elapsed, 2),
        "initial_loss": round(losses[0], 4),
        "final_loss": round(float(np.mean(losses[-10:])), 4),
        "loss_curve": [round(losses[i], 4) for i in range(0, len(losses), max(1, len(losses) // 20))],
    }


def evaluate_model(
    model: MiniPuliLM,
    test_data: List[Example],
    quant_mode: str = "fp32",
    q8_kv: bool = False,
    use_addsub: bool = False,
) -> Dict[str, object]:
    """Evaluate exact match, tool-call accuracy, format compliance, and per-task scores."""
    t0 = time.perf_counter()
    prompts = [ex.encode_prompt() for ex in test_data]
    pred_ids_list = model.generate_batch(
        prompts,
        max_new_tokens=24,
        quant_mode=quant_mode,
        q8_kv=q8_kv,
        use_addsub=use_addsub,
    )
    elapsed = time.perf_counter() - t0

    by_task: Dict[str, List[Dict[str, bool]]] = {"TOOL": [], "RULE": [], "REASON": []}
    samples = []
    for ex, pred_ids in zip(test_data, pred_ids_list):
        pred_tokens = [ID_TO_TOKEN[i] for i in pred_ids]
        res = evaluate_prediction(ex, pred_tokens)
        by_task[ex.task].append(res)
        if len(samples) < 6:
            clean_pred = []
            for t in pred_tokens:
                if t == "<eos>":
                    break
                clean_pred.append(t)
            samples.append(
                {
                    "task": ex.task,
                    "prompt": " ".join(ex.prompt_tokens),
                    "gold": " ".join(ex.target_tokens),
                    "pred": " ".join(clean_pred),
                    "exact": res["exact"],
                    "tool_ok": res["tool_ok"],
                }
            )

    def agg(rows: List[Dict[str, bool]]) -> Dict[str, float]:
        n = max(1, len(rows))
        return {
            "exact_pct": round(100.0 * sum(r["exact"] for r in rows) / n, 1),
            "tool_pct": round(100.0 * sum(r["tool_ok"] for r in rows) / n, 1),
            "format_pct": round(100.0 * sum(r["format_ok"] for r in rows) / n, 1),
            "ans_pct": round(100.0 * sum(r["ans_ok"] for r in rows) / n, 1),
        }

    all_rows = by_task["TOOL"] + by_task["RULE"] + by_task["REASON"]
    return {
        "overall": agg(all_rows),
        "by_task": {k: agg(v) for k, v in by_task.items()},
        "eval_sec": round(elapsed, 2),
        "samples": samples,
    }
