"""On-policy SoloSpec LoRA trainer: Cross-Entropy vs Expected-Length objective + LiteTree head."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence

from .model import (
    CORPUS_SEQUENCES,
    FrozenARTransformer,
    LoRAAdapter,
    PrefixKVCache,
    SimpleTokenizer,
    softmax,
)


@dataclass
class TrainMetrics:
    objective: str
    epochs: int
    initial_expected_len: float
    final_expected_len: float
    initial_loss: float
    final_loss: float
    base_checksum_before: str
    base_checksum_after: str


def _expected_accepted_length(slot_alphas: Sequence[float]) -> float:
    total = 0.0
    prod = 1.0
    for a in slot_alphas:
        prod *= max(0.0, min(1.0, a))
        total += prod
    return total


def _slot_weights_for_expected_length(slot_alphas: Sequence[float]) -> List[float]:
    """Combine base CE weight with d(E[L])/d(alpha_m) so earlier prefix slots get extra leverage."""
    b = len(slot_alphas)
    weights: List[float] = []
    for m in range(b):
        deriv = 0.0
        for k in range(m, b):
            prod = 1.0
            for j in range(k + 1):
                if j != m:
                    prod *= max(0.15, min(1.0, slot_alphas[j]))
            deriv += prod
        weights.append(0.8 + 0.6 * deriv)
    mean_w = sum(weights) / max(1, len(weights))
    return [w / mean_w for w in weights]


def train_solospec_lora(
    base_model: FrozenARTransformer,
    tokenizer: SimpleTokenizer,
    lora: LoRAAdapter,
    sequences: Sequence[str] = CORPUS_SEQUENCES,
    block_size: int = 4,
    epochs: int = 35,
    lr: float = 0.22,
    objective: str = "expected_length_ce",
) -> TrainMetrics:
    """Train LoRA on-policy against the frozen base verifier's target distributions."""
    checksum_before = base_model.weight_checksum()
    encoded = [tokenizer.encode(s, add_bos=True, add_eos=True) for s in sequences]

    windows = []
    seen_prefixes = set()
    for seq in encoded:
        for start in range(2, max(2, len(seq) - 1)):
            prefix = seq[:start]
            key = tuple(prefix)
            if key in seen_prefixes:
                continue
            seen_prefixes.add(key)

            # Match exact decode-time cache layout: cache holds prefix[:-1], anchor = prefix[-1]
            cache = PrefixKVCache()
            base_model.forward_causal_verify(prefix[:-1], [], cache, update_cache=True)

            target_tokens: List[int] = []
            target_dists: List[List[float]] = []
            roll_prefix = list(prefix)
            roll_cache = cache.clone()
            first_logits, _, _ = base_model.forward_causal_verify(
                [prefix[-1]], prefix[:-1], roll_cache, update_cache=True
            )
            cur_logits = first_logits[-1]
            for _ in range(block_size):
                p = softmax(cur_logits, temperature=1.0)
                top_tok = p.index(max(p))
                target_dists.append(p)
                target_tokens.append(top_tok)
                roll_prefix.append(top_tok)
                nxt_logits, _, _ = base_model.forward_causal_verify(
                    [top_tok], roll_prefix[:-1], roll_cache, update_cache=True
                )
                cur_logits = nxt_logits[-1]

            windows.append((prefix, cache, target_tokens, target_dists))

    initial_loss = 0.0
    initial_exp_len = 0.0
    final_loss = 0.0
    final_exp_len = 0.0

    for ep in range(epochs):
        ep_loss = 0.0
        ep_exp_len = 0.0
        step_lr = lr * (0.96 ** ep)

        for prefix, cache, target_tokens, target_dists in windows:
            draft_logits, hiddens = base_model.forward_bidirectional_draft(
                block_size=block_size,
                prefix_ids=prefix,
                prefix_cache=cache,
                lora=lora,
                anchor_token_id=prefix[-1],
                carry_dists=None,
                lossy_draft=False,
            )
            draft_probs = [softmax(lg, temperature=1.0) for lg in draft_logits]
            alphas = [draft_probs[s][target_tokens[s]] for s in range(block_size)]
            exp_len = _expected_accepted_length(alphas)
            ep_exp_len += exp_len

            if objective == "expected_length_ce":
                slot_weights = _slot_weights_for_expected_length(alphas)
            else:
                slot_weights = [1.0 for _ in range(block_size)]

            for s in range(block_size):
                p_target = target_dists[s]
                q_draft = draft_probs[s]
                t_tok = target_tokens[s]
                ce = -math.log(max(q_draft[t_tok], 1e-7))
                ep_loss += ce / block_size

                w = slot_weights[s]
                h_norm = hiddens[s]
                s_idx = s % lora.max_block
                da = lora.slot_draft_a[s_idx]
                db = lora.slot_draft_b[s_idx]

                z = [sum(row[d] * h_norm[d] for d in range(lora.d_model)) for row in da]
                grad_logits = [w * (q_draft[v] - p_target[v]) for v in range(lora.vocab_size)]

                grad_z = [0.0 for _ in range(lora.rank)]
                for v in range(lora.vocab_size):
                    gl = grad_logits[v]
                    if abs(gl) < 1e-6:
                        continue
                    row_b = db[v]
                    for r in range(lora.rank):
                        grad_z[r] += gl * row_b[r]
                        row_b[r] -= step_lr * gl * z[r]

                grad_h = [0.0 for _ in range(lora.d_model)]
                for r in range(lora.rank):
                    gz = grad_z[r]
                    row_a = da[r]
                    for d in range(lora.d_model):
                        grad_h[d] += gz * row_a[d]
                        row_a[d] -= step_lr * 0.45 * gz * h_norm[d]

                se = lora.slot_emb[s_idx]
                for d in range(lora.d_model):
                    se[d] -= step_lr * 0.15 * grad_h[d]

                # Update LiteTree confidence head
                pred_ok = 1.0 if q_draft.index(max(q_draft)) == t_tok else 0.0
                conf = lora.score_litetree_branch(q_draft, s)
                err = conf - pred_ok
                sorted_p = sorted(q_draft, reverse=True)
                top1 = sorted_p[0]
                margin = top1 - (sorted_p[1] if len(sorted_p) > 1 else 0.0)
                slot_norm = s / max(1, lora.max_block - 1)
                lora.litetree_w[0] -= step_lr * 0.08 * err * top1
                lora.litetree_w[1] -= step_lr * 0.08 * err * margin
                lora.litetree_w[2] -= step_lr * 0.08 * err * slot_norm
                lora.litetree_b -= step_lr * 0.08 * err

        avg_loss = ep_loss / max(1, len(windows))
        avg_exp_len = ep_exp_len / max(1, len(windows))
        if ep == 0:
            initial_loss = avg_loss
            initial_exp_len = avg_exp_len
        final_loss = avg_loss
        final_exp_len = avg_exp_len

    checksum_after = base_model.weight_checksum()
    assert checksum_before == checksum_after, "Frozen AR base weights were modified!"
    return TrainMetrics(
        objective=objective,
        epochs=epochs,
        initial_expected_len=round(initial_exp_len, 4),
        final_expected_len=round(final_exp_len, 4),
        initial_loss=round(initial_loss, 4),
        final_loss=round(final_loss, 4),
        base_checksum_before=checksum_before,
        base_checksum_after=checksum_after,
    )
