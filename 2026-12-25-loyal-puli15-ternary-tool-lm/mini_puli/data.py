"""Deterministic Think-Before-Answer + Multi-Tool Calling + Rule-Compliance dataset.

Mirrors the three core evaluation axes highlighted by Loyal Puli 1.5 (2026-12-24):
1. TOOL:   Multi-step tool calling (echoing Underdog Tool Bench)
2. RULE:   Policy-constrained customer support tool routing (echoing tau^2-bench)
3. REASON: Verifiable rule-following arithmetic reasoning (echoing IFEval / HumanEval+)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


SPECIAL_TOKENS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<think>",
    "</think>",
    "<call>",
    "</call>",
    "<ans>",
    "</ans>",
    ";",
]

TASK_TOKENS = [
    "TASK",
    "TOOL",
    "RULE",
    "REASON",
    "OP",
    "ADD",
    "SUB",
    "MUL",
    "MAX",
    "MIN",
    "TIER",
    "VIP",
    "STD",
    "NEW",
    "DAYS",
    "ITEM",
    "DIG",
    "PHY",
    "ACT",
    "REFUND",
    "EXCHANGE",
    "ESCALATE",
    "DENY",
    "FN",
    "calc_a",
    "calc_b",
    "verify",
    "route",
    "MOD",
    "STEP1",
    "STEP2",
]

NUM_TOKENS = [str(i) for i in range(16)]

VOCAB: List[str] = SPECIAL_TOKENS + TASK_TOKENS + NUM_TOKENS
TOKEN_TO_ID: Dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}
ID_TO_TOKEN: Dict[int, str] = {idx: tok for idx, tok in enumerate(VOCAB)}

PAD_ID = TOKEN_TO_ID["<pad>"]
BOS_ID = TOKEN_TO_ID["<bos>"]
EOS_ID = TOKEN_TO_ID["<eos>"]


@dataclass(frozen=True)
class Example:
    task: str
    prompt_tokens: List[str]
    target_tokens: List[str]

    @property
    def full_tokens(self) -> List[str]:
        return ["<bos>"] + self.prompt_tokens + self.target_tokens + ["<eos>"]

    def encode_prompt(self) -> List[int]:
        return [BOS_ID] + [TOKEN_TO_ID[t] for t in self.prompt_tokens]

    def encode_full(self) -> List[int]:
        return [TOKEN_TO_ID[t] for t in self.full_tokens]


def _apply_op(op: str, a: int, b: int) -> int:
    if op == "ADD":
        return (a + b) % 16
    if op == "SUB":
        return (a - b) % 16
    if op == "MUL":
        return (a * b) % 16
    if op == "MAX":
        return max(a, b)
    if op == "MIN":
        return min(a, b)
    raise ValueError(f"Unknown op: {op}")


def _make_tool_examples() -> List[Example]:
    """Two-tool chained invocation: calc_a(op1, a, b) -> r1; calc_b(op2, r1, c) -> r2."""
    examples: List[Example] = []
    ops1 = ["ADD", "SUB", "MAX"]
    ops2 = ["ADD", "MUL", "MIN"]
    for op1 in ops1:
        for op2 in ops2:
            for a in range(1, 9):
                for b in range(1, 9):
                    c = (a + 2 * b) % 8 + 1
                    r1 = _apply_op(op1, a, b)
                    r2 = _apply_op(op2, r1, c)
                    prompt = ["TASK", "TOOL", op1, str(a), str(b), op2, str(c)]
                    target = [
                        "<think>",
                        "STEP1",
                        str(r1),
                        "STEP2",
                        str(r2),
                        "</think>",
                        "<call>",
                        "calc_a",
                        op1,
                        str(a),
                        str(b),
                        ";",
                        "calc_b",
                        op2,
                        str(r1),
                        str(c),
                        "</call>",
                        "<ans>",
                        str(r2),
                        "</ans>",
                    ]
                    examples.append(Example(task="TOOL", prompt_tokens=prompt, target_tokens=target))
    return examples


def _make_rule_examples() -> List[Example]:
    """Policy-constrained customer support routing (echoing tau^2-bench)."""
    examples: List[Example] = []
    tiers = ["VIP", "STD", "NEW"]
    items = ["DIG", "PHY"]
    for tier in tiers:
        for item in items:
            for days in range(0, 16):
                for order_val in range(1, 16):
                    # Deterministic policy table:
                    # 1) VIP within 12 days -> REFUND (or ESCALATE if DIG and order_val >= 12)
                    # 2) STD within 7 days and PHY -> REFUND; within 7 days and DIG -> EXCHANGE
                    # 3) NEW within 3 days and PHY -> EXCHANGE; else DENY (or ESCALATE if order_val >= 13)
                    if tier == "VIP":
                        if days <= 12:
                            act = "ESCALATE" if (item == "DIG" and order_val >= 12) else "REFUND"
                        else:
                            act = "EXCHANGE" if item == "PHY" else "ESCALATE"
                    elif tier == "STD":
                        if days <= 7:
                            act = "REFUND" if item == "PHY" else "EXCHANGE"
                        elif days <= 11 and order_val >= 10:
                            act = "ESCALATE"
                        else:
                            act = "DENY"
                    else:  # NEW
                        if days <= 3 and item == "PHY":
                            act = "EXCHANGE"
                        elif order_val >= 13:
                            act = "ESCALATE"
                        else:
                            act = "DENY"

                    code = {"REFUND": 1, "EXCHANGE": 2, "ESCALATE": 3, "DENY": 0}[act]
                    prompt = ["TASK", "RULE", "TIER", tier, "ITEM", item, "DAYS", str(days), str(order_val)]
                    target = [
                        "<think>",
                        tier,
                        item,
                        act,
                        "</think>",
                        "<call>",
                        "route",
                        act,
                        str(code),
                        "</call>",
                        "<ans>",
                        act,
                        "</ans>",
                    ]
                    examples.append(Example(task="RULE", prompt_tokens=prompt, target_tokens=target))
    return examples


def _make_reason_examples() -> List[Example]:
    """Two-step modular arithmetic + parity verification (echoing IFEval/code logic)."""
    examples: List[Example] = []
    ops = ["ADD", "SUB", "MUL"]
    for op in ops:
        for a in range(0, 12):
            for b in range(1, 12):
                r1 = _apply_op(op, a, b)
                r2 = (r1 + (a % 4)) % 16
                parity = r2 % 2
                prompt = ["TASK", "REASON", op, str(a), str(b)]
                target = [
                    "<think>",
                    "STEP1",
                    str(r1),
                    "STEP2",
                    str(r2),
                    "</think>",
                    "<call>",
                    "verify",
                    str(r2),
                    str(parity),
                    "</call>",
                    "<ans>",
                    str(r2),
                    "</ans>",
                ]
                examples.append(Example(task="REASON", prompt_tokens=prompt, target_tokens=target))
    return examples


def build_datasets(seed: int = 20261225) -> Tuple[List[Example], List[Example]]:
    """Return disjoint (train_examples, test_examples) balanced across TOOL, RULE, REASON."""
    rng = random.Random(seed)
    all_groups = {
        "TOOL": _make_tool_examples(),
        "RULE": _make_rule_examples(),
        "REASON": _make_reason_examples(),
    }
    train: List[Example] = []
    test: List[Example] = []
    for task, items in all_groups.items():
        rng.shuffle(items)
        # Keep 70 unseen test items per task (210 total), up to 420 train items per task (1260 total)
        test.extend(items[:70])
        train.extend(items[70 : 70 + 420])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def parse_section(tokens: List[str], start_tag: str, end_tag: str) -> List[str] | None:
    try:
        i = tokens.index(start_tag)
        j = tokens.index(end_tag, i + 1)
        return tokens[i + 1 : j]
    except ValueError:
        return None


def evaluate_prediction(example: Example, pred_tokens: List[str]) -> Dict[str, bool]:
    """Check exact match, tool-call match, think-before-answer format, and final answer match."""
    # Strip trailing <eos> if present
    clean = []
    for t in pred_tokens:
        if t == "<eos>":
            break
        clean.append(t)

    exact = clean == example.target_tokens
    pred_call = parse_section(clean, "<call>", "</call>")
    gold_call = parse_section(example.target_tokens, "<call>", "</call>")
    pred_think = parse_section(clean, "<think>", "</think>")
    pred_ans = parse_section(clean, "<ans>", "</ans>")
    gold_ans = parse_section(example.target_tokens, "<ans>", "</ans>")

    format_ok = (pred_think is not None) and (pred_call is not None) and (pred_ans is not None)
    tool_ok = (pred_call is not None) and (pred_call == gold_call)
    ans_ok = (pred_ans is not None) and (pred_ans == gold_ans)
    return {
        "exact": exact,
        "tool_ok": tool_ok,
        "format_ok": format_ok,
        "ans_ok": ans_ok,
    }
