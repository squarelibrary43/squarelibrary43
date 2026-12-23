"""Stage 1: Recalibrated Backward Expert Ordering (Eq. 2-5, training-free).

Faithfully implements:
- Eq. (2): E x E Gram matrices G_l^(j) over all calibration tokens C, response tokens C_resp,
           and ending-position tokens C_end, built from frozen parent top-k expert contributions.
- Eq. (3): Exact signed deletion margin Delta_l^(j)(e | D) = G_{ee} + 2 * sum_{e' in D} G_{ee'}.
- Eq. (4): Output retention R_m(D) = 1 - (sum_{e,e' in D} G^m_{ee'}) / (sum_{e,e'} G^m_{ee'}).
- Eq. (5): Ending-position retention constraint R_end(D U {e}) >= R_resp(D U {e}) with fallback
           to maximizing R_end(D U {e}) when no candidate is admissible.
- Recalibration at each budget boundary b_j in B = [16, 12, 8, 4].
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple
import numpy as np

from .data import ReasoningSample, Vocab, samples_to_arrays
from .model import NestedMoEModel, silu, softmax


def compute_gram_matrices(
    model: NestedMoEModel,
    layer_idx: int,
    h_layer: np.ndarray,
    resp_mask: np.ndarray,
    end_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Eq. (2) E x E Gram matrices (G_all, G_resp, G_end) using frozen parent router."""
    B, T, d = h_layer.shape
    N = B * T
    E = model.cfg.n_experts
    k = model.cfg.top_k

    h_flat = h_layer.reshape(N, d)
    W_router = model.params[f"l{layer_idx}.W_router"]  # (E, d)
    W_gate = model.params[f"l{layer_idx}.W_gate"]      # (E, d, d_ff)
    W_up = model.params[f"l{layer_idx}.W_up"]          # (E, d, d_ff)
    W_down = model.params[f"l{layer_idx}.W_down"]      # (E, d_ff, d)

    # Frozen parent router over ALL E experts
    router_logits = h_flat @ W_router.T  # (N, E)
    order = np.argsort(-router_logits, axis=-1, kind="stable")
    topk_idx = order[:, :k]
    topk_logits = np.take_along_axis(router_logits, topk_idx, axis=-1)
    topk_gates = softmax(topk_logits, axis=-1).astype(np.float32)

    # u[e, t, :] = g_{l,e,t} * f_{l,e}(h_{l,t}) if e in TopK else 0
    u = np.zeros((E, N, d), dtype=np.float64)
    for e in range(E):
        tok_idx, slot_idx = np.where(topk_idx == e)
        if tok_idx.size == 0:
            continue
        h_e = h_flat[tok_idx]
        g_e = topk_gates[tok_idx, slot_idx]
        hidden = silu(h_e @ W_gate[e]) * (h_e @ W_up[e])
        out_e = hidden @ W_down[e]
        u[e, tok_idx, :] = (g_e[:, None] * out_e).astype(np.float64)

    resp_flat = resp_mask.reshape(N).astype(np.float64)
    end_flat = end_mask.reshape(N).astype(np.float64)

    # Eq. (2): G_{ee'} = sum_{t in C} <u_{e,t}, u_{e',t}>
    # Compute via reshaped matmul for speed and float64 precision
    u_all = u.reshape(E, N * d)
    G_all = u_all @ u_all.T

    u_resp = (u * np.sqrt(resp_flat)[None, :, None]).reshape(E, N * d)
    G_resp = u_resp @ u_resp.T

    u_end = (u * np.sqrt(end_flat)[None, :, None]).reshape(E, N * d)
    G_end = u_end @ u_end.T

    return G_all, G_resp, G_end


def signed_deletion_margin(G: np.ndarray, candidate: int, deleted: Sequence[int]) -> float:
    """Exact Eq. (3) signed deletion margin:
        Delta(e | D) = G_{ee} + 2 * sum_{e' in D} G_{e, e'}
    """
    diag = float(G[candidate, candidate])
    if len(deleted) == 0:
        return diag
    cross = float(np.sum(G[candidate, list(deleted)]))
    return diag + 2.0 * cross


def output_retention(G: np.ndarray, deleted: Sequence[int]) -> float:
    """Exact Eq. (4) output retention:
        R(D) = 1 - (sum_{e, e' in D} G_{e, e'}) / (sum_{e, e' = 1}^E G_{e, e'})
    """
    total = float(np.sum(G))
    if total <= 1e-12:
        return 1.0
    if len(deleted) == 0:
        return 1.0
    idx = list(deleted)
    sub = float(np.sum(G[np.ix_(idx, idx)]))
    return float(1.0 - sub / total)


@dataclass
class Stage1LayerDiagnostics:
    layer: int
    order_pi: List[int]
    deletion_sequence: List[int]
    gram_initial: np.ndarray
    negative_offdiag_pairs: int
    fallback_steps: int
    retention_by_budget: Dict[int, Dict[str, float]] = field(default_factory=dict)


@dataclass
class Stage1Result:
    orders: List[List[int]]
    diagnostics: List[Stage1LayerDiagnostics]


def recalibrated_backward_ordering(
    teacher: NestedMoEModel,
    cal_samples: List[ReasoningSample],
    vocab: Vocab,
    budget_ladder: Sequence[int] = (16, 12, 8, 4),
    use_recalibration: bool = True,
    use_end_constraint: bool = True,
) -> Stage1Result:
    """Run Stage 1 Recalibrated Backward Expert Ordering (Eq. 2-5).

    Proceeds from b_0 = E down through budget_ladder (e.g. 16 -> 12 -> 8 -> 4 -> 0).
    At each budget boundary b_j, runs a recalibration pass using the current sub-model
    M_{b_j} to refresh h_{l,t}^{(j)}, then builds Eq. (2) Gram matrices using the frozen
    parent router over all E experts and deletes experts one by one using Eq. (3)-(5).
    """
    input_ids, _, resp_mask, end_mask = samples_to_arrays(cal_samples, vocab)
    L = teacher.cfg.n_layers
    E = teacher.cfg.n_experts

    # Ensure ladder starts at E and ends with 0 to order the final prefix core too
    ladder = list(budget_ladder)
    assert ladder[0] == E, f"Budget ladder must start at E={E}, got {ladder}"
    stages = [(ladder[j], ladder[j + 1]) for j in range(len(ladder) - 1)]
    if ladder[-1] > 0:
        stages.append((ladder[-1], 0))

    deleted_per_layer: List[List[int]] = [[] for _ in range(L)]
    fallback_counts = [0 for _ in range(L)]
    initial_grams: List[np.ndarray] = []
    retention_by_layer: List[Dict[int, Dict[str, float]]] = [{} for _ in range(L)]

    # Initial pass at b_0 = E
    _, init_cache = teacher.forward(input_ids, budget=E, collect_moe_inputs=True)
    cached_grams: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for l in range(L):
        G_all, G_resp, G_end = compute_gram_matrices(
            teacher, l, init_cache["moe_inputs"][l], resp_mask, end_mask
        )
        cached_grams.append((G_all, G_resp, G_end))
        initial_grams.append(G_all.copy())
        retention_by_layer[l][E] = {
            "R_resp": 1.0,
            "R_end": 1.0,
        }

    for stage_idx, (b_start, b_target) in enumerate(stages):
        # Recalibrate at each budget boundary b_j (for j > 0)
        if stage_idx > 0 and use_recalibration:
            active_per_layer = [
                [e for e in range(E) if e not in deleted_per_layer[l]]
                for l in range(L)
            ]
            _, recal_cache = teacher.forward(
                input_ids,
                active_experts_per_layer=active_per_layer,
                collect_moe_inputs=True,
            )
            cached_grams = [
                compute_gram_matrices(
                    teacher, l, recal_cache["moe_inputs"][l], resp_mask, end_mask
                )
                for l in range(L)
            ]

        n_remove = b_start - b_target
        for l in range(L):
            G_all, G_resp, G_end = cached_grams[l]
            D = deleted_per_layer[l]
            for _ in range(n_remove):
                remaining = [e for e in range(E) if e not in D]
                if not use_end_constraint:
                    best_e = min(
                        remaining,
                        key=lambda e: (signed_deletion_margin(G_all, e, D), e),
                    )
                else:
                    admissible: List[Tuple[float, int]] = []
                    fallback_scores: List[Tuple[float, float, int]] = []
                    for e in remaining:
                        D_plus = D + [e]
                        r_resp = output_retention(G_resp, D_plus)
                        r_end = output_retention(G_end, D_plus)
                        delta = signed_deletion_margin(G_all, e, D)
                        # Eq. (5): admissible iff R_end(D U {e}) >= R_resp(D U {e})
                        if r_end + 1e-12 >= r_resp:
                            admissible.append((delta, e))
                        fallback_scores.append((r_end, -delta, e))
                    if admissible:
                        admissible.sort(key=lambda x: (x[0], x[1]))
                        best_e = admissible[0][1]
                    else:
                        fallback_counts[l] += 1
                        # Fallback: remove e maximizing R_end(D U {e})
                        fallback_scores.sort(key=lambda x: (-x[0], -x[1], x[2]))
                        best_e = fallback_scores[0][2]
                D.append(best_e)

            if b_target in budget_ladder:
                retention_by_layer[l][b_target] = {
                    "R_resp": output_retention(G_resp, D),
                    "R_end": output_retention(G_end, D),
                }

    orders: List[List[int]] = []
    diagnostics: List[Stage1LayerDiagnostics] = []
    for l in range(L):
        del_seq = list(deleted_per_layer[l])
        pi_l = list(reversed(del_seq))
        G0 = initial_grams[l]
        triu_i, triu_j = np.triu_indices(E, k=1)
        neg_pairs = int(np.sum(G0[triu_i, triu_j] < -1e-6))
        orders.append(pi_l)
        diagnostics.append(
            Stage1LayerDiagnostics(
                layer=l,
                order_pi=pi_l,
                deletion_sequence=del_seq,
                gram_initial=G0,
                negative_offdiag_pairs=neg_pairs,
                fallback_steps=fallback_counts[l],
                retention_by_budget=retention_by_layer[l],
            )
        )
    return Stage1Result(orders=orders, diagnostics=diagnostics)


def apply_expert_permutation(model: NestedMoEModel, orders: Sequence[Sequence[int]]) -> NestedMoEModel:
    """Return a cloned model whose experts at each layer l are permuted into pi_l.

    After permutation, prefix S_l(b) = {0, 1, ..., b-1} corresponds exactly to
    {pi_l(1), ..., pi_l(b)} in memory, enabling zero-copy prefix slicing.
    """
    reordered = model.clone()
    for l, pi_l in enumerate(orders):
        idx = np.array(pi_l, dtype=np.int64)
        reordered.params[f"l{l}.W_router"] = reordered.params[f"l{l}.W_router"][idx].copy()
        reordered.params[f"l{l}.W_gate"] = reordered.params[f"l{l}.W_gate"][idx].copy()
        reordered.params[f"l{l}.W_up"] = reordered.params[f"l{l}.W_up"][idx].copy()
        reordered.params[f"l{l}.W_down"] = reordered.params[f"l{l}.W_down"][idx].copy()
    return reordered
