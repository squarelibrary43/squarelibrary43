"""Lossless speculative decoders for Mini-SoloSpec."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .model import (
    FrozenARTransformer,
    LoRAAdapter,
    PrefixKVCache,
    SimpleTokenizer,
    softmax,
)


@dataclass
class DecodeStep:
    step_idx: int
    drafted_tokens: List[str]
    accepted_tokens: List[str]
    bonus_token: str
    accepted_count: int
    total_committed: int
    used_carry: bool
    used_litetree_branch: bool
    forward_passes_this_step: int


@dataclass
class DecodeResult:
    mode: str
    prompt: str
    generated_ids: List[int]
    generated_text: str
    tokens_generated: int
    forward_passes: int
    draft_passes: int
    verify_passes: int
    tokens_per_pass: float
    mean_accepted_draft_tokens: float
    wall_ms: float
    steps: List[DecodeStep] = field(default_factory=list)


def _sample_from_probs(probs: Sequence[float], rng: random.Random) -> int:
    u = rng.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if u <= acc:
            return i
    return len(probs) - 1


def _sample_residual(p: Sequence[float], q: Sequence[float], rng: random.Random) -> int:
    """Exact speculative rejection residual distribution: norm(max(0, p - q))."""
    diff = [max(0.0, pi - qi) for pi, qi in zip(p, q)]
    z = sum(diff)
    if z <= 1e-12:
        return _sample_from_probs(p, rng)
    normed = [d / z for d in diff]
    return _sample_from_probs(normed, rng)


def decode_ar(
    model: FrozenARTransformer,
    tokenizer: SimpleTokenizer,
    prompt: str,
    max_new_tokens: int = 10,
    temperature: float = 0.0,
    seed: int = 123,
) -> DecodeResult:
    """Standard autoregressive decoding: 1 token per forward pass."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    cache = PrefixKVCache()

    logits_list, _, _ = model.forward_causal_verify(ids, [], cache, update_cache=True)
    forward_passes = 1
    generated: List[int] = []

    last_logits = logits_list[-1]
    for _ in range(max_new_tokens):
        probs = softmax(last_logits, temperature=temperature)
        nxt = probs.index(max(probs)) if temperature <= 0.0 else _sample_from_probs(probs, rng)
        generated.append(nxt)
        ids.append(nxt)
        if nxt == tokenizer.eos_id or len(generated) >= max_new_tokens:
            break
        step_logits, _, _ = model.forward_causal_verify([nxt], ids[:-1], cache, update_cache=True)
        forward_passes += 1
        last_logits = step_logits[-1]

    wall_ms = (time.perf_counter() - t0) * 1000.0
    return DecodeResult(
        mode="ar_baseline",
        prompt=prompt,
        generated_ids=generated,
        generated_text=tokenizer.decode(generated),
        tokens_generated=len(generated),
        forward_passes=forward_passes,
        draft_passes=0,
        verify_passes=forward_passes,
        tokens_per_pass=round(len(generated) / max(1, forward_passes), 4),
        mean_accepted_draft_tokens=0.0,
        wall_ms=round(wall_ms, 3),
        steps=[],
    )


def decode_solospec(
    model: FrozenARTransformer,
    tokenizer: SimpleTokenizer,
    lora: LoRAAdapter,
    prompt: str,
    max_new_tokens: int = 10,
    block_size: int = 4,
    temperature: float = 0.0,
    use_prediction_carry: bool = False,
    use_litetree: bool = False,
    lossy_draft: bool = False,
    one_pass: bool = False,
    seed: int = 123,
    mode_name: str = "solospec",
) -> DecodeResult:
    """Lossless SoloSpec decoding with configurable SoloSpec techniques."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    cache = PrefixKVCache()

    prefill_logits, _, _ = model.forward_causal_verify(ids, [], cache, update_cache=True)
    verify_passes = 1
    draft_passes = 0
    forward_passes = 1

    first_probs = softmax(prefill_logits[-1], temperature=temperature)
    first_tok = (
        first_probs.index(max(first_probs))
        if temperature <= 0.0
        else _sample_from_probs(first_probs, rng)
    )
    generated: List[int] = [first_tok]
    ids.append(first_tok)
    if first_tok == tokenizer.eos_id or len(generated) >= max_new_tokens:
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return DecodeResult(
            mode=mode_name,
            prompt=prompt,
            generated_ids=generated,
            generated_text=tokenizer.decode(generated),
            tokens_generated=len(generated),
            forward_passes=forward_passes,
            draft_passes=draft_passes,
            verify_passes=verify_passes,
            tokens_per_pass=round(len(generated) / max(1, forward_passes), 4),
            mean_accepted_draft_tokens=0.0,
            wall_ms=round(wall_ms, 3),
            steps=[],
        )

    carry_dists: Optional[List[Optional[List[float]]]] = None
    pending_onepass_draft: Optional[Tuple[List[int], List[List[float]]]] = None

    steps: List[DecodeStep] = []
    accepted_counts: List[int] = []
    step_idx = 0

    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        b = min(block_size, remaining)
        step_passes = 0
        used_carry = bool(use_prediction_carry and carry_dists is not None)
        used_litetree_branch = False

        # 1) DRAFT PHASE (LoRA ON, bidirectional over B slots, shared prefix KV cache)
        if one_pass and pending_onepass_draft is not None:
            draft_ids, draft_probs = pending_onepass_draft
            draft_ids = draft_ids[:b]
            draft_probs = draft_probs[:b]
            pending_onepass_draft = None
        else:
            draft_logits, _ = model.forward_bidirectional_draft(
                block_size=b,
                prefix_ids=ids,
                prefix_cache=cache,
                lora=lora,
                anchor_token_id=ids[-1],
                carry_dists=carry_dists if use_prediction_carry else None,
                lossy_draft=lossy_draft,
            )
            draft_passes += 1
            forward_passes += 1
            step_passes += 1
            draft_probs = [softmax(lg, temperature=temperature if temperature > 0 else 1.0) for lg in draft_logits]
            if temperature <= 0.0:
                draft_ids = [dp.index(max(dp)) for dp in draft_probs]
            else:
                draft_ids = [_sample_from_probs(dp, rng) for dp in draft_probs]

        # 2) VERIFY PHASE (LoRA OFF, causal or LiteTree-masked, exact rejection sampling)
        anchor_tok = ids[-1]
        prefix_before_anchor = ids[:-1]

        if use_litetree and b >= 2:
            slot_confs = [lora.score_litetree_branch(draft_probs[s], s) for s in range(b)]
            branch_slot = slot_confs.index(min(slot_confs))
            ranked = sorted(range(tokenizer.vocab_size), key=lambda t: draft_probs[branch_slot][t], reverse=True)
            alt_tok = ranked[1] if len(ranked) > 1 else ranked[0]

            tree_tokens = [anchor_tok] + list(draft_ids)
            parents = [-1] + list(range(b))
            alt_node_idx = len(tree_tokens)
            tree_tokens.append(alt_tok)
            parents.append(branch_slot)
            if branch_slot + 1 < b:
                tree_tokens.append(draft_ids[branch_slot + 1])
                parents.append(alt_node_idx)

            tree_logits, tree_ks, tree_vs = model.forward_tree_verify(
                tree_tokens=tree_tokens,
                parent_indices=parents,
                prefix_ids=prefix_before_anchor,
                prefix_cache=cache,
            )
            verify_passes += 1
            forward_passes += 1
            step_passes += 1

            accepted_ids: List[int] = []
            accepted_node_indices: List[int] = [0]
            bonus_tok: Optional[int] = None
            next_carry: List[Optional[List[float]]] = []
            rejected = False

            for s in range(b):
                parent_node = accepted_node_indices[-1]
                p_verify = softmax(tree_logits[parent_node], temperature=temperature)
                cand = draft_ids[s]
                q_cand = draft_probs[s][cand]
                p_cand = p_verify[cand]

                if temperature <= 0.0:
                    ok = cand == p_verify.index(max(p_verify))
                else:
                    ok = rng.random() <= min(1.0, p_cand / max(q_cand, 1e-12))

                if ok:
                    accepted_ids.append(cand)
                    accepted_node_indices.append(s + 1)
                else:
                    if s == branch_slot and temperature <= 0.0 and alt_tok == p_verify.index(max(p_verify)):
                        used_litetree_branch = True
                        accepted_ids.append(alt_tok)
                        accepted_node_indices.append(alt_node_idx)
                        if alt_node_idx + 1 < len(tree_tokens):
                            p_after_alt = softmax(tree_logits[alt_node_idx], temperature=temperature)
                            cont_tok = tree_tokens[alt_node_idx + 1]
                            if cont_tok == p_after_alt.index(max(p_after_alt)):
                                accepted_ids.append(cont_tok)
                                accepted_node_indices.append(alt_node_idx + 1)
                                p_bonus = softmax(tree_logits[alt_node_idx + 1], temperature=temperature)
                                bonus_tok = p_bonus.index(max(p_bonus))
                            else:
                                bonus_tok = p_after_alt.index(max(p_after_alt))
                                next_carry.append(softmax(tree_logits[alt_node_idx], temperature=1.0))
                        else:
                            p_bonus = softmax(tree_logits[alt_node_idx], temperature=temperature)
                            bonus_tok = p_bonus.index(max(p_bonus))
                    else:
                        bonus_tok = (
                            p_verify.index(max(p_verify))
                            if temperature <= 0.0
                            else _sample_residual(p_verify, draft_probs[s], rng)
                        )
                        for rem_s in range(s + 1, b):
                            next_carry.append(softmax(tree_logits[rem_s], temperature=1.0))
                    rejected = True
                    break

            if not rejected:
                p_bonus = softmax(tree_logits[accepted_node_indices[-1]], temperature=temperature)
                bonus_tok = (
                    p_bonus.index(max(p_bonus))
                    if temperature <= 0.0
                    else _sample_from_probs(p_bonus, rng)
                )

            n_pref = cache.length()
            for depth_offset, node_i in enumerate(accepted_node_indices):
                cache.append(tree_ks[node_i], tree_vs[node_i], n_pref + depth_offset)

        else:
            verify_seq = [anchor_tok] + list(draft_ids)
            v_logits, v_ks, v_vs = model.forward_causal_verify(
                token_ids=verify_seq,
                prefix_ids=prefix_before_anchor,
                prefix_cache=cache,
                update_cache=False,
            )
            verify_passes += 1
            forward_passes += 1
            step_passes += 1

            accepted_ids = []
            bonus_tok = None
            next_carry = []
            rejected = False

            for s in range(b):
                p_verify = softmax(v_logits[s], temperature=temperature)
                cand = draft_ids[s]
                q_cand = draft_probs[s][cand]
                p_cand = p_verify[cand]

                if temperature <= 0.0:
                    ok = cand == p_verify.index(max(p_verify))
                else:
                    ok = rng.random() <= min(1.0, p_cand / max(q_cand, 1e-12))

                if ok:
                    accepted_ids.append(cand)
                else:
                    bonus_tok = (
                        p_verify.index(max(p_verify))
                        if temperature <= 0.0
                        else _sample_residual(p_verify, draft_probs[s], rng)
                    )
                    for rem_s in range(s + 1, b):
                        next_carry.append(softmax(v_logits[rem_s], temperature=1.0))
                    rejected = True
                    break

            if not rejected:
                p_bonus = softmax(v_logits[b], temperature=temperature)
                bonus_tok = (
                    p_bonus.index(max(p_bonus))
                    if temperature <= 0.0
                    else _sample_from_probs(p_bonus, rng)
                )

            n_pref = cache.length()
            for idx_commit in range(1 + len(accepted_ids)):
                cache.append(v_ks[idx_commit], v_vs[idx_commit], n_pref + idx_commit)

        committed_this_step: List[int] = []
        for tid in accepted_ids:
            if len(generated) >= max_new_tokens:
                break
            generated.append(tid)
            ids.append(tid)
            committed_this_step.append(tid)
            if tid == tokenizer.eos_id:
                break

        if (
            bonus_tok is not None
            and len(generated) < max_new_tokens
            and (not committed_this_step or committed_this_step[-1] != tokenizer.eos_id)
        ):
            generated.append(bonus_tok)
            ids.append(bonus_tok)
            committed_this_step.append(bonus_tok)

        accepted_counts.append(len(accepted_ids))
        carry_dists = next_carry if next_carry else None

        # 3) ONE-PASS SCHEDULE: fuse next block's draft into this verification pass
        if one_pass and len(generated) < max_new_tokens and ids[-1] != tokenizer.eos_id:
            next_b = min(block_size, max_new_tokens - len(generated))
            nd_logits, _ = model.forward_bidirectional_draft(
                block_size=next_b,
                prefix_ids=ids,
                prefix_cache=cache,
                lora=lora,
                anchor_token_id=ids[-1],
                carry_dists=carry_dists if use_prediction_carry else None,
                lossy_draft=lossy_draft,
            )
            nd_probs = [softmax(lg, temperature=temperature if temperature > 0 else 1.0) for lg in nd_logits]
            if temperature <= 0.0:
                nd_ids = [dp.index(max(dp)) for dp in nd_probs]
            else:
                nd_ids = [_sample_from_probs(dp, rng) for dp in nd_probs]
            pending_onepass_draft = (nd_ids, nd_probs)

        steps.append(
            DecodeStep(
                step_idx=step_idx,
                drafted_tokens=[tokenizer.id_to_tok[t] for t in draft_ids],
                accepted_tokens=[tokenizer.id_to_tok[t] for t in accepted_ids],
                bonus_token=tokenizer.id_to_tok[bonus_tok] if bonus_tok is not None else "",
                accepted_count=len(accepted_ids),
                total_committed=len(committed_this_step),
                used_carry=used_carry,
                used_litetree_branch=used_litetree_branch,
                forward_passes_this_step=step_passes,
            )
        )
        step_idx += 1
        if ids[-1] == tokenizer.eos_id:
            break

    wall_ms = (time.perf_counter() - t0) * 1000.0
    mean_acc = sum(accepted_counts) / max(1, len(accepted_counts))
    return DecodeResult(
        mode=mode_name,
        prompt=prompt,
        generated_ids=generated,
        generated_text=tokenizer.decode(generated),
        tokens_generated=len(generated),
        forward_passes=forward_passes,
        draft_passes=draft_passes,
        verify_passes=verify_passes,
        tokens_per_pass=round(len(generated) / max(1, forward_passes), 4),
        mean_accepted_draft_tokens=round(mean_acc, 4),
        wall_ms=round(wall_ms, 3),
        steps=steps,
    )
