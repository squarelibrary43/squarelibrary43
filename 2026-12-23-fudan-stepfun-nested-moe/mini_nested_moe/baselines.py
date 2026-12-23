"""Stage 1 and Stage 2 baselines for Nested-MoE comparison.

Stage 1 (training-free) baselines:
- Frequency Pruning (static): rank experts by activation frequency on calibration tokens
- Routing-Mass / Norm Pruning (static): rank experts by total weighted output norm ||u_{l,e,t}||
- Static Backward Ordering (ablation): Eq. (3) without recalibration and without Eq. (5)
- Width-Sliced Supernet: slice expert hidden width d_ff to 100%, 75%, 50%, 25% keeping all 16 experts

Stage 2 (lightweight recovery) baselines:
- Width-Sliced Supernet + Joint KD
- Conventional Sandwich / Joint KD (via stage2_distill with use_verifier_mask=False)
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np

from .data import ReasoningSample, Vocab, samples_to_arrays
from .model import AdamW, NestedMoEModel, evaluate_model, silu, softmax
from .stage1_ordering import (
    Stage1Result,
    compute_gram_matrices,
    output_retention,
    recalibrated_backward_ordering,
)
from .stage2_distill import TeacherCache, forward_kl_loss_and_grad


def frequency_ordering(
    teacher: NestedMoEModel,
    cal_samples: List[ReasoningSample],
    vocab: Vocab,
) -> List[List[int]]:
    """Static Frequency Pruning: keep experts with highest top-k activation frequency."""
    input_ids, _, _, _ = samples_to_arrays(cal_samples, vocab)
    _, cache = teacher.forward(input_ids, budget=teacher.cfg.n_experts, collect_moe_inputs=True)
    E = teacher.cfg.n_experts
    k = teacher.cfg.top_k
    orders: List[List[int]] = []
    for l in range(teacher.cfg.n_layers):
        h = cache["moe_inputs"][l].reshape(-1, teacher.cfg.d_model)
        logits = h @ teacher.params[f"l{l}.W_router"].T
        topk = np.argsort(-logits, axis=-1, kind="stable")[:, :k]
        counts = np.zeros((E,), dtype=np.float64)
        np.add.at(counts, topk.reshape(-1), 1.0)
        order = sorted(range(E), key=lambda e: (-counts[e], e))
        orders.append(order)
    return orders


def routing_norm_ordering(
    teacher: NestedMoEModel,
    cal_samples: List[ReasoningSample],
    vocab: Vocab,
) -> List[List[int]]:
    """Static Routing-Mass / Norm Pruning: keep experts with highest sum_t ||g_{e,t} f_e(h_t)||_2."""
    input_ids, _, _, _ = samples_to_arrays(cal_samples, vocab)
    _, cache = teacher.forward(input_ids, budget=teacher.cfg.n_experts, collect_moe_inputs=True)
    E = teacher.cfg.n_experts
    k = teacher.cfg.top_k
    orders: List[List[int]] = []
    for l in range(teacher.cfg.n_layers):
        h = cache["moe_inputs"][l].reshape(-1, teacher.cfg.d_model)
        W_router = teacher.params[f"l{l}.W_router"]
        W_gate = teacher.params[f"l{l}.W_gate"]
        W_up = teacher.params[f"l{l}.W_up"]
        W_down = teacher.params[f"l{l}.W_down"]

        logits = h @ W_router.T
        order_idx = np.argsort(-logits, axis=-1, kind="stable")
        topk = order_idx[:, :k]
        topk_gates = softmax(np.take_along_axis(logits, topk, axis=-1), axis=-1)

        scores = np.zeros((E,), dtype=np.float64)
        for e in range(E):
            tok_idx, slot_idx = np.where(topk == e)
            if tok_idx.size == 0:
                continue
            h_e = h[tok_idx]
            g_e = topk_gates[tok_idx, slot_idx]
            out_e = (silu(h_e @ W_gate[e]) * (h_e @ W_up[e])) @ W_down[e]
            scores[e] = float(np.sum(np.linalg.norm(g_e[:, None] * out_e, axis=-1)))
        order = sorted(range(E), key=lambda e: (-scores[e], e))
        orders.append(order)
    return orders


def static_backward_ordering(
    teacher: NestedMoEModel,
    cal_samples: List[ReasoningSample],
    vocab: Vocab,
    budget_ladder: Sequence[int] = (16, 12, 8, 4),
) -> Stage1Result:
    """Ablation: backward signed ordering WITHOUT recalibration and WITHOUT Eq. (5) constraint."""
    return recalibrated_backward_ordering(
        teacher=teacher,
        cal_samples=cal_samples,
        vocab=vocab,
        budget_ladder=budget_ladder,
        use_recalibration=False,
        use_end_constraint=False,
    )


def measure_order_end_retention(
    teacher: NestedMoEModel,
    cal_samples: List[ReasoningSample],
    vocab: Vocab,
    orders: Sequence[Sequence[int]],
    budget_ladder: Sequence[int] = (16, 12, 8, 4),
) -> Dict[int, float]:
    """Compute mean ending-position output retention R_end across layers for a given expert order."""
    input_ids, _, resp_mask, end_mask = samples_to_arrays(cal_samples, vocab)
    _, init_cache = teacher.forward(input_ids, budget=teacher.cfg.n_experts, collect_moe_inputs=True)
    L = teacher.cfg.n_layers
    grams_end = [
        compute_gram_matrices(teacher, l, init_cache["moe_inputs"][l], resp_mask, end_mask)[2]
        for l in range(L)
    ]
    out: Dict[int, float] = {}
    for b in budget_ladder:
        vals = []
        for l in range(L):
            deleted = list(orders[l][b:])
            vals.append(output_retention(grams_end[l], deleted))
        out[b] = float(np.mean(vals))
    return out


def evaluate_width_sliced_supernet(
    model: NestedMoEModel,
    test_samples: List[ReasoningSample],
    vocab: Vocab,
    budget_ladder: Sequence[int] = (16, 12, 8, 4),
) -> Dict[int, Dict[str, float]]:
    """Evaluate width-sliced supernet keeping all E experts and slicing d_ff to b/E."""
    E = model.cfg.n_experts
    full_bytes = model.routed_expert_bytes(budget=E, width_ratio=1.0)
    results: Dict[int, Dict[str, float]] = {}
    for b in budget_ladder:
        ratio = b / float(E)
        metrics = evaluate_model(model, test_samples, vocab, budget=E, width_ratio=ratio)
        r_bytes = model.routed_expert_bytes(budget=E, width_ratio=ratio)
        metrics["routed_kb"] = r_bytes / 1024.0
        metrics["routed_reduction_pct"] = 100.0 * (1.0 - r_bytes / full_bytes)
        metrics["end_retention"] = ratio  # nominal width fraction (not prefix expert retention)
        results[b] = metrics
    return results


def train_width_sliced_joint_kd(
    init_model: NestedMoEModel,
    teacher_cache: TeacherCache,
    budget_ladder: Sequence[int] = (16, 12, 8, 4),
    steps: int = 72,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    seed: int = 2026,
) -> NestedMoEModel:
    """Stage 2 baseline: Width-Sliced Supernet + Joint KD on identical steps/data."""
    model = init_model.clone()
    opt = AdamW(model.params, lr=lr, weight_decay=1e-4, grad_clip=1.5)
    rng = np.random.default_rng(seed)
    E = model.cfg.n_experts
    sorted_b = sorted(budget_ladder)
    pairs = [
        (sorted_b[i], sorted_b[j])
        for i in range(len(sorted_b))
        for j in range(i + 1, len(sorted_b))
    ]
    M = teacher_cache.input_ids.shape[0]

    for step in range(steps):
        b, bp = pairs[int(rng.integers(0, len(pairs)))]
        idx = rng.integers(0, M, size=batch_size)
        batch_in = teacher_cache.input_ids[idx]
        batch_mask = teacher_cache.resp_mask[idx]
        batch_p0 = teacher_cache.teacher_probs[idx]

        logits_b, cache_b = model.forward(batch_in, budget=E, width_ratio=b / float(E), return_cache=True)
        _, d_b = forward_kl_loss_and_grad(logits_b, batch_p0, batch_mask, batch_denom=2.0 * batch_size)
        grads_b = model.backward(d_b, cache_b)

        logits_bp, cache_bp = model.forward(batch_in, budget=E, width_ratio=bp / float(E), return_cache=True)
        _, d_bp = forward_kl_loss_and_grad(logits_bp, batch_p0, batch_mask, batch_denom=2.0 * batch_size)
        grads_bp = model.backward(d_bp, cache_bp)

        total_grads = {k: grads_b[k] + grads_bp[k] for k in model.params}
        cur_lr = lr * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * step / max(1, steps))))
        opt.step(model.params, total_grads, lr=float(cur_lr))
    return model
