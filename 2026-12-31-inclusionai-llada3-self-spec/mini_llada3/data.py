"""Deterministic synthetic arithmetic, code-expression and JSON reasoning traces."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

TOKENS = [
    "<pad>", "<bos>", "<mask>",
    "calc", "json", "code",
    "0", "1", "2", "3", "4", "5", "6", "7",
    "(", ")", "[", "]", "{", "}",
    "+", "-", "=", ";", ",", ":", "x",
]
STOI = {t: i for i, t in enumerate(TOKENS)}
PAD, BOS, MASK = 0, 1, 2
PROMPT_LEN = 5
GEN_LEN = 24
BLOCK_SIZE = 8
SEQ_LEN = PROMPT_LEN + GEN_LEN


def encode(text: str | list[str]) -> list[int]:
    toks = text.split() if isinstance(text, str) else text
    return [STOI[t] for t in toks]


def decode(ids) -> str:
    return " ".join(TOKENS[int(i)] for i in ids)


@dataclass(frozen=True)
class Example:
    prompt: tuple[int, ...]
    target: tuple[int, ...]
    task: str

    @property
    def sequence(self) -> list[int]:
        return list(self.prompt + self.target)

    @property
    def prompt_text(self) -> str:
        return decode(self.prompt)

    @property
    def target_text(self) -> str:
        return decode(self.target)


def make_example(task: str, a: int, b: int, c: int) -> Example:
    """Create three 8-token reasoning steps. Numeric values are modulo 8.

    Prompt: <bos> task a b c
      a = initial value
      b = constant copied into each step
      c = increment applied along the value chain (0 means decrement by 1)

    Mirrored delimiters and repeated values allow either side of a step to
    reconstruct the other during masked block reconstruction.
    """
    out: list[str] = []
    v = a
    inc = 7 if c == 0 else c
    for step in range(3):
        v1 = (v + inc) % 8
        v2 = (v1 + inc) % 8
        v3 = (v2 + inc) % 8
        if task == "calc":
            left, right = ("(", ")") if c != 0 else ("[", "]")
            op = "+" if c != 0 else "-"
            block = [left, str(v), op, str(8 - inc if c == 0 else inc), "=", str(v1), str(v2), right]
            # v1 = v +/- k; v2 continues the same arithmetic step once more.
            last = v2
        elif task == "json":
            left, right = ("{", "}") if c != 0 else ("[", "]")
            block = [left, str(v), ":", str(v1), ",", str(v2), str(b), right]
            last = v2
        elif task == "code":
            left, right = ("{", "}") if c != 0 else ("(", ")")
            block = [left, str(v), str(v1), ";", str(v2), str(v3), str(b), right]
            last = v3
        else:
            raise ValueError(task)
        out.extend(block)
        v = (last + inc) % 8
    prompt = encode(["<bos>", task, str(a), str(b), str(c)])
    return Example(tuple(prompt), tuple(encode(out)), task)


def load_dataset(n_train: int = 400, n_test: int = 40, seed: int = 31):
    """Return deterministic train/test examples with disjoint prompts."""
    rng = np.random.default_rng(seed)
    prompts = [
        (task, a, b, c)
        for task in ("calc", "json", "code")
        for a in range(8)
        for b in range(8)
        for c in range(4)
    ]
    if n_train + n_test > len(prompts):
        raise ValueError("not enough distinct prompts")
    order = rng.permutation(len(prompts))

    def take(ids):
        return [make_example(*prompts[int(i)]) for i in ids]

    return take(order[n_test:n_test + n_train]), take(order[:n_test])


def stack_sequences(examples) -> np.ndarray:
    return np.asarray([e.sequence for e in examples], dtype=np.int64)
