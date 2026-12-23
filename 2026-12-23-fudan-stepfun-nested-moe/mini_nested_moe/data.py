"""Verifiable symbolic multi-step reasoning dataset with explicit reasoning closure.

Prompt format (7 tokens):
    <|im_start|> <op1> <a> <b> <op2> <c> <think>

Response format (13 tokens):
    s1 <op1> <v1> s2 <op2> <v2> chk <p1> <p2> </think> ans <v2> <|im_end|>

where:
    a, b, c in {0..5}
    op1, op2 in {ADD, SUB, MUL, MIX}
    v1 = apply(op1, a, b) mod 6
    v2 = apply(op2, v1, c) mod 6
    p1 = v1 % 3
    p2 = v2 % 3

Ending-position tokens (C_end) correspond to predicting </think> and <|im_end|>
(2 of 13 response tokens = 15.4%, mirroring the sparse closure regime in Nested-MoE).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


OPS = ("ADD", "SUB", "MUL", "MIX")
MODULUS = 6


def apply_op(op: str, x: int, y: int) -> int:
    if op == "ADD":
        return (x + y) % MODULUS
    if op == "SUB":
        return (x - y) % MODULUS
    if op == "MUL":
        return (x * y) % MODULUS
    if op == "MIX":
        return (2 * x + y + 1) % MODULUS
    raise ValueError(f"Unknown op: {op}")


class Vocab:
    """Compact fixed vocabulary for symbolic reasoning closure."""

    def __init__(self) -> None:
        tokens = [
            "<pad>",
            "<|im_start|>",
            "<think>",
            "</think>",
            "<|im_end|>",
            "s1",
            "s2",
            "chk",
            "ans",
            "ADD",
            "SUB",
            "MUL",
            "MIX",
        ] + [str(i) for i in range(MODULUS)]
        self.id_to_token: List[str] = tokens
        self.token_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(tokens)}

        self.pad_id = self.token_to_id["<pad>"]
        self.bos_id = self.token_to_id["<|im_start|>"]
        self.think_start_id = self.token_to_id["<think>"]
        self.think_end_id = self.token_to_id["</think>"]
        self.eos_id = self.token_to_id["<|im_end|>"]
        self.ans_id = self.token_to_id["ans"]
        self.digit_ids = [self.token_to_id[str(i)] for i in range(MODULUS)]

    @property
    def size(self) -> int:
        return len(self.id_to_token)

    def encode(self, toks: List[str]) -> List[int]:
        return [self.token_to_id[t] for t in toks]

    def decode(self, ids: List[int]) -> List[str]:
        return [self.id_to_token[int(i)] for i in ids]


@dataclass(frozen=True)
class ReasoningSample:
    op1: str
    a: int
    b: int
    op2: str
    c: int
    v1: int
    v2: int
    prompt_ids: Tuple[int, ...]
    response_ids: Tuple[int, ...]
    full_ids: Tuple[int, ...]
    answer_token_id: int


def make_sample(vocab: Vocab, op1: str, a: int, b: int, op2: str, c: int) -> ReasoningSample:
    v1 = apply_op(op1, a, b)
    v2 = apply_op(op2, v1, c)
    p1 = v1 % 3
    p2 = v2 % 3

    prompt_toks = ["<|im_start|>", op1, str(a), str(b), op2, str(c), "<think>"]
    resp_toks = [
        "s1", op1, str(v1),
        "s2", op2, str(v2),
        "chk", str(p1), str(p2),
        "</think>",
        "ans", str(v2), "<|im_end|>",
    ]
    prompt_ids = tuple(vocab.encode(prompt_toks))
    response_ids = tuple(vocab.encode(resp_toks))
    return ReasoningSample(
        op1=op1,
        a=a,
        b=b,
        op2=op2,
        c=c,
        v1=v1,
        v2=v2,
        prompt_ids=prompt_ids,
        response_ids=response_ids,
        full_ids=prompt_ids + response_ids,
        answer_token_id=vocab.token_to_id[str(v2)],
    )


def build_datasets(
    vocab: Vocab,
    n_train: int = 1800,
    n_cal: int = 128,
    n_distill: int = 640,
    n_test: int = 200,
    seed: int = 20261223,
) -> Dict[str, List[ReasoningSample]]:
    """Create disjoint train / calibration / distill / test splits from all 3,456 problems."""
    all_tuples = [
        (op1, a, b, op2, c)
        for op1 in OPS
        for a in range(MODULUS)
        for b in range(MODULUS)
        for op2 in OPS
        for c in range(MODULUS)
    ]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(all_tuples))
    total_needed = n_train + n_cal + n_distill + n_test
    assert total_needed <= len(all_tuples)

    idx = 0
    splits: Dict[str, List[ReasoningSample]] = {}
    for name, count in (
        ("train", n_train),
        ("cal", n_cal),
        ("distill", n_distill),
        ("test", n_test),
    ):
        chosen = [all_tuples[int(i)] for i in perm[idx : idx + count]]
        splits[name] = [make_sample(vocab, *t) for t in chosen]
        idx += count
    return splits


def verify_response(
    response_ids: List[int],
    sample: ReasoningSample,
    vocab: Vocab,
) -> Tuple[bool, bool]:
    """Deterministic verifier v_q in {0, 1} for reasoning closure + exact answer.

    Returns:
        (is_verified_correct, is_clean_closure)

    Checks (matching paper Section 3.3):
        (a) ends cleanly with <|im_end|>
        (b) contains exactly one </think> delimiter before <|im_end|>
        (c) non-empty final answer after </think> matching ground truth
    """
    if not response_ids:
        return False, False

    if vocab.eos_id not in response_ids:
        return False, False
    eos_pos = response_ids.index(vocab.eos_id)
    trimmed = response_ids[: eos_pos + 1]

    # (a) ends cleanly with <|im_end|>
    ends_cleanly = trimmed[-1] == vocab.eos_id
    # (b) exactly one </think> delimiter
    think_end_positions = [i for i, t in enumerate(trimmed) if t == vocab.think_end_id]
    if not ends_cleanly or len(think_end_positions) != 1:
        return False, False

    te_pos = think_end_positions[0]
    after_think = trimmed[te_pos + 1 : -1]
    if len(after_think) == 0:
        return False, False

    is_clean_closure = True

    # (c) non-empty final answer matching ground truth: expected ["ans", str(v2)]
    if len(after_think) == 2 and after_think[0] == vocab.ans_id and after_think[1] == sample.answer_token_id:
        return True, is_clean_closure
    return False, is_clean_closure


def samples_to_arrays(
    samples: List[ReasoningSample],
    vocab: Vocab,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert fixed-length samples to (input_ids, target_ids, resp_mask, end_mask).

    For autoregressive LM:
        input_ids  = full_ids[:, :-1]   shape (N, T)
        target_ids = full_ids[:, 1:]    shape (N, T)
        resp_mask  = 1 at positions predicting response tokens (all tokens after <think>)
        end_mask   = 1 at positions predicting </think> or <|im_end|> (C_end)
    """
    full = np.array([s.full_ids for s in samples], dtype=np.int64)
    input_ids = full[:, :-1]
    target_ids = full[:, 1:]

    prompt_len = len(samples[0].prompt_ids)
    resp_mask = np.zeros_like(target_ids, dtype=np.float32)
    resp_mask[:, prompt_len - 1 :] = 1.0

    end_mask = (
        (target_ids == vocab.think_end_id) | (target_ids == vocab.eos_id)
    ).astype(np.float32) * resp_mask
    return input_ids, target_ids, resp_mask, end_mask
