"""Synthetic long-context multi-chunk recall and 2-hop pointer dataset for Mini-LastKV.

Each sequence has length T=64 (8 chunks of C=8 tokens):
  Chunk 0 (0..7):   k0 = vA ; k1 = vB ;
  Chunk 1 (8..15):  k2 = vC ; k3 = vD ;
  Chunk 2 (16..23): k4 = vE ; k5 = vF ;
  Chunk 3 (24..31): p0 -> kX ; p1 -> kY ;   (2-hop aliases pointing to keys in chunks 0..2)
  Chunk 4 (32..39): k6 = vG ; k7 = vH ;     (fresh facts right before chunk 5)
  Chunk 5 (40..47): ? k6 = vG ; ? kQ1 = v? ; (boundary recall + retired long-range recall)
  Chunk 6 (48..55): ? k7 = vH ; ? kQ2 = v? ; (retired recall + retired long-range recall)
  Chunk 7 (56..63): ? p0 = v? ; ? p1 = v? ;  (2-hop retired recall)

Query answer prediction positions (where input token is '=' and next token is the answer):
  - pos 42 -> target pos 43: boundary-chunk query (k6 from chunk 4, distance = 1 chunk)
  - pos 46 -> target pos 47: retired long-range query (kQ1 from chunks 0..2, distance = 3..5 chunks)
  - pos 50 -> target pos 51: retired query (k7 from chunk 4, distance = 2 chunks)
  - pos 54 -> target pos 55: retired long-range query (kQ2 from chunks 0..2, distance = 4..6 chunks)
  - pos 58 -> target pos 59: 2-hop retired query (p0 -> kX -> val)
  - pos 62 -> target pos 63: 2-hop retired query (p1 -> kY -> val)
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

KEYS = [f"k{i}" for i in range(8)]
ALIASES = ["p0", "p1"]
VALUES = [f"v{i}" for i in range(8)]
SYMBOLS = ["<pad>", "=", "->", "?", ";"]

VOCAB: List[str] = SYMBOLS + KEYS + ALIASES + VALUES
TOKEN_TO_ID: Dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}
ID_TO_TOKEN: Dict[int, str] = {idx: tok for idx, tok in enumerate(VOCAB)}

VALUE_IDS: List[int] = [TOKEN_TO_ID[v] for v in VALUES]

# Positions in input_ids (0..T-2) whose next-token target is a query answer
QUERY_POS_BOUNDARY = [42]
QUERY_POS_RETIRED = [46, 50, 54]
QUERY_POS_TWOHOP = [58, 62]
ALL_QUERY_POS = QUERY_POS_BOUNDARY + QUERY_POS_RETIRED + QUERY_POS_TWOHOP


def _generate_one(rng: np.random.Generator) -> Tuple[List[str], Tuple[int, ...]]:
    vals = [int(x) for x in rng.integers(0, len(VALUES), size=8)]
    # Pick 2 distinct keys from k0..k5 for p0, p1
    alias_targets = [int(x) for x in rng.choice(6, size=2, replace=False)]
    # Pick 2 distinct keys from k0..k5 for direct long-range queries
    direct_queries = [int(x) for x in rng.choice(6, size=2, replace=False)]

    # Use a deterministic signature to prevent train/test overlap
    sig = tuple(vals + alias_targets + direct_queries)

    toks: List[str] = []
    # Chunks 0..2: k0..k5
    for i in range(0, 6, 2):
        toks += [f"k{i}", "=", f"v{vals[i]}", ";", f"k{i+1}", "=", f"v{vals[i+1]}", ";"]
    # Chunk 3: p0 -> kX ; p1 -> kY ;
    toks += [
        "p0", "->", f"k{alias_targets[0]}", ";",
        "p1", "->", f"k{alias_targets[1]}", ";",
    ]
    # Chunk 4: k6, k7
    toks += ["k6", "=", f"v{vals[6]}", ";", "k7", "=", f"v{vals[7]}", ";"]
    # Chunk 5: ? k6 = v6 ; ? kQ1 = vQ1 ;
    q1, q2 = direct_queries[0], direct_queries[1]
    toks += ["?", "k6", "=", f"v{vals[6]}", ";", "?", f"k{q1}", "=", f"v{vals[q1]}"]
    # Wait: chunk 5 has 9 tokens above! Fix to exact 8 tokens per chunk:
    # Format for query chunks: ? k6 = v6 ? kQ1 = vQ1 (exact 8 tokens!)
    toks = toks[:-9]
    toks += ["?", "k6", "=", f"v{vals[6]}", "?", f"k{q1}", "=", f"v{vals[q1]}"]
    # Chunk 6 (48..55): ? k7 = v7 ? kQ2 = vQ2 (exact 8 tokens!)
    toks += ["?", "k7", "=", f"v{vals[7]}", "?", f"k{q2}", "=", f"v{vals[q2]}"]
    # Chunk 7 (56..63): ? p0 = v_p0 ? p1 = v_p1 (exact 8 tokens!)
    toks += [
        "?", "p0", "=", f"v{vals[alias_targets[0]]}",
        "?", "p1", "=", f"v{vals[alias_targets[1]]}",
    ]
    assert len(toks) == 64, f"Expected 64 tokens, got {len(toks)}"
    return toks, sig


def build_dataset(
    n_train: int = 800,
    n_test: int = 160,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Generate non-overlapping train/test token arrays of shape (N, 64)."""
    rng = np.random.default_rng(seed)
    seen = set()
    seqs: List[List[int]] = []
    total = n_train + n_test
    while len(seqs) < total:
        toks, sig = _generate_one(rng)
        if sig in seen:
            continue
        seen.add(sig)
        seqs.append([TOKEN_TO_ID[t] for t in toks])

    arr = np.asarray(seqs, dtype=np.int64)
    return {
        "train_tokens": arr[:n_train],
        "test_tokens": arr[n_train:],
    }


def decode_tokens(ids: np.ndarray | List[int]) -> str:
    return " ".join(ID_TO_TOKEN[int(i)] for i in ids)
