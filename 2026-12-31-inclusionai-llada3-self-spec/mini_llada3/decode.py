"""Four decoding strategies sharing exactly the same trained weights."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import time

import numpy as np

from .data import GEN_LEN, MASK
from .model import MiniLLaDA3, block_anchors, sigmoid
from .train import ban_special

MODES = ("standard_ar", "naive_block_diffusion", "self_spec_base", "self_spec_full")


@dataclass
class DecodeResult:
    mode: str
    tokens: list[int]
    backbone_passes: int
    draft_passes: int
    verify_passes: int
    cycles: int
    accepted_draft_tokens: int
    proposed_draft_tokens: int
    correction_changes: int
    wall_clock_ms: float
    trace: list[dict] = field(default_factory=list)

    @property
    def tokens_per_backbone_pass(self) -> float:
        return len(self.tokens) / max(1, self.backbone_passes)

    @property
    def tokens_per_verify_cycle(self) -> float:
        if self.mode == "standard_ar" or self.mode == "naive_block_diffusion":
            return 0.0
        return len(self.tokens) / max(1, self.cycles)

    def to_dict(self):
        d = asdict(self)
        d["tokens_per_backbone_pass"] = self.tokens_per_backbone_pass
        d["tokens_per_verify_cycle"] = self.tokens_per_verify_cycle
        return d


def greedy(logits) -> int:
    return int(np.argmax(ban_special(logits), axis=-1))


def greedy_many(logits) -> list[int]:
    return [int(i) for i in np.argmax(ban_special(logits), axis=-1)]


def verify_draft(draft: list[int], ar_predictions: list[int]):
    """Accept the longest matching prefix, then emit one correction or bonus token."""
    if len(ar_predictions) != len(draft) + 1:
        raise ValueError("verification needs len(draft)+1 AR predictions")
    k = 0
    while k < len(draft) and int(draft[k]) == int(ar_predictions[k]):
        k += 1
    return k, [int(t) for t in draft[:k]] + [int(ar_predictions[k])]


def correct_draft(model: MiniLLaDA3, hidden, logits, initial: list[int],
                  previous: int, anchors=None):
    """Sequentially refine a block from left to right without the backbone."""
    result = list(initial)
    for i in range(len(initial)):
        prev = previous if i == 0 else result[i - 1]
        local = None
        if anchors is not None:
            local = tuple(a[0, i:i + 1] for a in anchors)
        corrected = model.correct(
            hidden[i:i + 1], logits[i:i + 1], np.asarray([prev]), anchors=local
        )
        result[i] = greedy(corrected[0])
    return result


def generate(model: MiniLLaDA3, prompt, mode: str = "self_spec_full",
             max_new_tokens: int = GEN_LEN, block_size: int | None = None,
             trace: bool = False, use_correction: bool = True,
             use_soldiff: bool = True, adaptive_redraft: bool = False,
             refine_threshold: float = 0.65) -> DecodeResult:
    if mode not in MODES:
        raise ValueError(f"unknown decoding mode: {mode}")
    prompt = [int(t) for t in prompt]
    if not prompt:
        raise ValueError("prompt must not be empty")

    if any(t < 0 or t >= model.cfg.vocab_size or t in (0, MASK) for t in prompt):
        raise ValueError("prompt contains invalid tokens")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    B = int(block_size or model.cfg.block_size)
    if B < 1 or B > model.cfg.block_size:
        raise ValueError(f"block_size must be in 1..{model.cfg.block_size}")
    if len(prompt) + max_new_tokens > model.cfg.max_len:
        raise ValueError("requested generation exceeds model context length")

    t0 = time.perf_counter()
    calls0 = model.forward_calls
    seq = list(prompt)
    target_len = len(prompt) + max_new_tokens
    draft_passes = verify_passes = cycles = 0
    accepted_total = proposed_total = changes_total = 0
    records: list[dict] = []

    while len(seq) < target_len:
        if mode == "standard_ar":
            out = model.forward(seq, mode="ar")
            tok = greedy(out["logits"][-1])
            seq.append(tok)
            if trace:
                records.append({"cycle": len(seq) - len(prompt), "position": len(seq) - 1,
                                "committed": [tok]})
            continue

        s = len(seq)
        remaining = target_len - s
        # When only one token remains, drafting would add an unnecessary pass.
        # This single exact AR pass still counts as a verification cycle.
        if remaining == 1 and mode != "naive_block_diffusion":
            out = model.forward(seq, mode="ar")
            tok = greedy(out["logits"][-1])
            seq.append(tok)
            verify_passes += 1
            cycles += 1
            if trace:
                records.append({"cycle": cycles, "position": s, "tail": True,
                                "committed": [tok], "accepted": 0})
            continue

        n = min(B, remaining)
        x = np.asarray(seq + [MASK] * n, dtype=np.int64)
        out = model.forward(x, mode="bd", prefix_len=s)
        draft_passes += 1
        h = out["hidden"][s:]
        logits = out["logits"][s:]
        initial = greedy_many(logits)
        draft = list(initial)
        rec = None
        if trace:
            rec = {"cycle": cycles + 1, "position": s, "initial_draft": list(initial)}

        if mode == "self_spec_full":
            anchors = None
            selected: list[int] = []
            second = False
            scores = sigmoid(model.reveal_scores(h))
            order = sorted(range(n), key=lambda i: (-float(scores[i]), i))

            if use_soldiff:
                anchors, selected_mask = block_anchors(
                    scores[None, :], np.asarray([draft], dtype=np.int64), dtype=h.dtype
                )
                selected = [int(i) for i in np.flatnonzero(selected_mask[0])]

                survival = 1.0
                expected = 0.0
                for value in scores:
                    survival *= float(value)
                    expected += survival

                # Optional second diffusion round for low-confidence blocks.
                if adaptive_redraft and n > 1 and expected / n < refine_threshold:
                    for i in selected:
                        x[s + i] = draft[i]
                    out2 = model.forward(x, mode="bd", prefix_len=s)
                    draft_passes += 1
                    second = True
                    h = out2["hidden"][s:]
                    logits = out2["logits"][s:]
                    draft = greedy_many(logits)
                    for i in selected:
                        draft[i] = int(x[s + i])
                    scores = sigmoid(model.reveal_scores(h))
                    order = sorted(range(n), key=lambda i: (-float(scores[i]), i))
                    anchors, selected_mask = block_anchors(
                        scores[None, :], np.asarray([draft], dtype=np.int64), dtype=h.dtype
                    )
                    selected = [int(i) for i in np.flatnonzero(selected_mask[0])]

            before_correction = list(draft)
            if use_correction:
                draft = correct_draft(model, h, logits, draft, seq[-1], anchors=anchors)
            fixes = [i for i in range(n) if draft[i] != before_correction[i]]
            changes_total += len(fixes)
            if trace:
                rec.update({
                    "scores": [float(v) for v in scores],
                    "reveal_order": order,
                    "anchors": sorted(selected, key=lambda i: order.index(i)),
                    "second_diffusion_pass": second,
                    "before_correction": before_correction,
                    "corrected": list(draft),
                    "fixes": fixes,
                })

        proposed_total += n
        cycles += 1

        if mode == "naive_block_diffusion":
            seq.extend(draft)
            if trace:
                rec["committed"] = list(draft)
                records.append(rec)
            continue

        # One causal pass over committed prefix + the entire draft.
        # Position s-1 predicts draft[0]; position s+i predicts draft[i+1].
        # The final draft position predicts the bonus token.
        verify = model.forward(seq + draft, mode="ar")
        verify_passes += 1
        predictions = greedy_many(verify["logits"][s - 1:s + n])
        k, emitted = verify_draft(draft, predictions)
        accepted = min(k, remaining)
        accepted_total += accepted
        seq.extend(emitted[:remaining])
        if trace:
            rec.update({
                "draft": list(draft),
                "ar_predictions": predictions,
                "accepted": accepted,
                "bonus": emitted[-1] if len(emitted) <= remaining else None,
                "committed": emitted[:remaining],
            })
            records.append(rec)

    elapsed = (time.perf_counter() - t0) * 1000.0
    passes = model.forward_calls - calls0
    return DecodeResult(
        mode=mode,
        tokens=seq[len(prompt):],
        backbone_passes=passes,
        draft_passes=draft_passes,
        verify_passes=verify_passes,
        cycles=cycles if mode != "standard_ar" else len(seq) - len(prompt),
        accepted_draft_tokens=accepted_total,
        proposed_draft_tokens=proposed_total,
        correction_changes=changes_total,
        wall_clock_ms=elapsed,
        trace=records,
    )
