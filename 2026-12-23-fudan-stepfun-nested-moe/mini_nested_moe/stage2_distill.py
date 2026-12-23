"""Stage 2: Verifier-Protected Joint Distillation (Eq. 6-7).

Faithfully implements:
- Offline teacher response generation y_q^T and full-vocab distributions p_0(. | c_{q,t}^T)
- Uniform sampling of distinct budget pairs b < b' from B = {16, 12, 8, 4}
- Independent no-grad probe y_q^S from M_b and deterministic verifier v_q in {0, 1}
- Forward KL divergence L_b and L_{b'} over teacher response tokens (Eq. 6)
- Selective gradient masking (Eq. 7): for overlapping routed expert weights W in W_b,
  gradient is (1 / 2N) * sum_q [ g_q^(b) + (1 - v_q) * g_q^(b') ], preserving router,
  shared, input, and non-overlapping expert gradients, and keeping denominator at 2N.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np

from .data import ReasoningSample, Vocab, verify_response
from .model import AdamW, NestedMoEModel, softmax


@dataclass
class TeacherCache:
    samples: List[ReasoningSample]
    input_ids: np.ndarray     # (M, T)
    resp_mask: np.ndarray     # (M, T)
    teacher_probs: np.ndarray # (M, T, V)
    teacher_verified_rate: float


@dataclass
class Stage2Stats:
    steps: int
    first_loss: float
    final_loss: float
    mask_activation_rate: float
    total_probe_queries: int
    total_verified_probes: int
    small_budget_disruptions: int
    disruption_checks: int


def build_teacher_cache(
    teacher: NestedMoEModel,
    distill_samples: List[ReasoningSample],
    vocab: Vocab,
) -> TeacherCache:
    """Generate offline teacher responses y_q^T and full-vocab distributions p_0(. | c_{q,t}^T)."""
    prompts = [s.prompt_ids for s in distill_samples]
    resp_len = len(distill_samples[0].response_ids)
    teacher_resps = teacher.generate_greedy(
        prompts, max_new_tokens=resp_len, eos_id=vocab.eos_id, budget=teacher.cfg.n_experts
    )

    n_verified = 0
    full_seqs: List[List[int]] = []
    prompt_len = len(distill_samples[0].prompt_ids)
    target_full_len = prompt_len + resp_len

    for sample, pred in zip(distill_samples, teacher_resps):
        ok, _ = verify_response(pred, sample, vocab)
        if ok:
            n_verified += 1
            seq = list(sample.prompt_ids) + list(pred)
        else:
            # Fallback to ground-truth trace if teacher missed a rare example
            seq = list(sample.full_ids)
        if len(seq) < target_full_len:
            seq = seq + [vocab.pad_id] * (target_full_len - len(seq))
        seq = seq[:target_full_len]
        full_seqs.append(seq)

    full_arr = np.array(full_seqs, dtype=np.int64)
    input_ids = full_arr[:, :-1]
    target_ids = full_arr[:, 1:]
    resp_mask = np.zeros_like(target_ids, dtype=np.float32)
    resp_mask[:, prompt_len - 1 :] = (target_ids[:, prompt_len - 1 :] != vocab.pad_id).astype(np.float32)

    # Frozen teacher full-vocab distribution p_0(. | c_{q,t}^T)
    teacher_logits, _ = teacher.forward(input_ids, budget=teacher.cfg.n_experts, return_cache=False)
    teacher_probs = softmax(teacher_logits, axis=-1).astype(np.float32)

    return TeacherCache(
        samples=distill_samples,
        input_ids=input_ids,
        resp_mask=resp_mask,
        teacher_probs=teacher_probs,
        teacher_verified_rate=n_verified / max(1, len(distill_samples)),
    )


def forward_kl_loss_and_grad(
    student_logits: np.ndarray,
    teacher_probs: np.ndarray,
    resp_mask: np.ndarray,
    batch_denom: float,
) -> Tuple[float, np.ndarray]:
    """Forward KL divergence L_b = (1/N) sum_q (1/|y_q|) sum_t KL(p_0 || p_b) (Eq. 6).

    Gradient w.r.t. student_logits is scaled by (1 / batch_denom) so caller can pass
    batch_denom = 2 * N to enforce the exact Eq. (7) denominator 2N.
    """
    student_probs = softmax(student_logits, axis=-1)
    p0 = np.clip(teacher_probs, 1e-8, 1.0)
    ps = np.clip(student_probs, 1e-8, 1.0)

    kl_tok = np.sum(p0 * (np.log(p0) - np.log(ps)), axis=-1)  # (B, T)
    tok_counts = np.maximum(np.sum(resp_mask, axis=-1, keepdims=True), 1.0)  # (B, 1)
    per_sample_kl = np.sum(kl_tok * resp_mask, axis=-1) / tok_counts[:, 0]
    loss = float(np.mean(per_sample_kl))

    # d KL(p0 || ps) / d z = ps - p0
    d_logits = (student_probs - teacher_probs) * (resp_mask[:, :, None] / tok_counts[:, :, None])
    d_logits /= float(batch_denom)
    return loss, d_logits.astype(np.float32)


def verifier_protected_joint_distillation(
    init_model: NestedMoEModel,
    teacher_cache: TeacherCache,
    vocab: Vocab,
    budget_ladder: Sequence[int] = (16, 12, 8, 4),
    steps: int = 72,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    use_verifier_mask: bool = True,
    seed: int = 2026,
) -> Tuple[NestedMoEModel, Stage2Stats]:
    """Run Stage 2 Joint Distillation with or without Eq. (7) selective gradient masking.

    When use_verifier_mask=True:  Nested-MoE Stage 2 (Eq. 6-7)
    When use_verifier_mask=False: Conventional Sandwich / Joint KD baseline
    """
    model = init_model.clone()
    opt = AdamW(model.params, lr=lr, weight_decay=1e-4, grad_clip=1.5)
    rng = np.random.default_rng(seed)

    # All distinct pairs b < b'
    sorted_b = sorted(budget_ladder)
    pairs: List[Tuple[int, int]] = [
        (sorted_b[i], sorted_b[j])
        for i in range(len(sorted_b))
        for j in range(i + 1, len(sorted_b))
    ]

    M = teacher_cache.input_ids.shape[0]
    resp_len = len(teacher_cache.samples[0].response_ids)

    first_loss = 0.0
    last_loss = 0.0
    total_probes = 0
    total_verified = 0
    small_budget_disruptions = 0
    disruption_checks = 0

    for step in range(steps):
        b, bp = pairs[int(rng.integers(0, len(pairs)))]
        idx = rng.integers(0, M, size=batch_size)
        batch_samples = [teacher_cache.samples[int(i)] for i in idx]
        batch_in = teacher_cache.input_ids[idx]
        batch_mask = teacher_cache.resp_mask[idx]
        batch_p0 = teacher_cache.teacher_probs[idx]
        prompts = [s.prompt_ids for s in batch_samples]

        # Independent no-grad probe y_q^S from M_b + deterministic verifier v_q in {0, 1}
        probes = model.generate_greedy(
            prompts, max_new_tokens=resp_len, eos_id=vocab.eos_id, budget=b
        )
        v_q = np.zeros((batch_size,), dtype=np.float32)
        for q, (pred, samp) in enumerate(zip(probes, batch_samples)):
            ok, _ = verify_response(pred, samp, vocab)
            v_q[q] = 1.0 if ok else 0.0

        n_ver = int(np.sum(v_q))
        total_probes += batch_size
        total_verified += n_ver

        # Forward + backward for M_b (unmasked, denominator = 2N)
        logits_b, cache_b = model.forward(batch_in, budget=b, return_cache=True)
        loss_b, d_logits_b = forward_kl_loss_and_grad(
            logits_b, batch_p0, batch_mask, batch_denom=2.0 * batch_size
        )
        grads_b = model.backward(d_logits_b, cache_b)

        # Forward + backward for M_{b'} (denominator = 2N, selective masking on W_b if enabled)
        logits_bp, cache_bp = model.forward(batch_in, budget=bp, return_cache=True)
        loss_bp, d_logits_bp = forward_kl_loss_and_grad(
            logits_bp, batch_p0, batch_mask, batch_denom=2.0 * batch_size
        )
        if use_verifier_mask:
            grads_bp = model.backward(
                d_logits_bp,
                cache_bp,
                overlap_expert_prefix=b,
                overlap_sample_mask=(1.0 - v_q),
            )
        else:
            grads_bp = model.backward(d_logits_bp, cache_bp)

        total_grads = {k: grads_b[k] + grads_bp[k] for k in model.params}
        cur_lr = lr * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * step / max(1, steps))))
        opt.step(model.params, total_grads, lr=float(cur_lr))

        joint_loss = 0.5 * (loss_b + loss_bp)
        if step == 0:
            first_loss = joint_loss
        last_loss = joint_loss

        # Measure small-budget disruption on verified queries (every 2 steps to keep runtime fast)
        if step % 2 == 0 and n_ver > 0:
            ver_indices = [q for q in range(batch_size) if v_q[q] > 0.5]
            ver_prompts = [prompts[q] for q in ver_indices]
            post_probes = model.generate_greedy(
                ver_prompts, max_new_tokens=resp_len, eos_id=vocab.eos_id, budget=b
            )
            for q_idx, post_pred in zip(ver_indices, post_probes):
                ok_after, _ = verify_response(post_pred, batch_samples[q_idx], vocab)
                disruption_checks += 1
                if not ok_after:
                    small_budget_disruptions += 1

    stats = Stage2Stats(
        steps=steps,
        first_loss=float(first_loss),
        final_loss=float(last_loss),
        mask_activation_rate=float(total_verified / max(1, total_probes)) if use_verifier_mask else 0.0,
        total_probe_queries=total_probes,
        total_verified_probes=total_verified,
        small_budget_disruptions=small_budget_disruptions,
        disruption_checks=disruption_checks,
    )
    return model, stats
