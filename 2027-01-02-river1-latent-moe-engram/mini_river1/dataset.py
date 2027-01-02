"""Synthetic Multi-Task Benchmark Dataset for Mini-River-1.

Combines two tasks that directly test River-1-Base's architectural claims:
1. Lexical / API N-gram Recall (Task A):
   Fixed deterministic mapping from 3-token API signatures (pkg, mod, fn) -> return_code,
   plus 4-token signatures -> error_code. Tests Engram Conditional Memory's ability
   to memorize static lexical/API mappings with near-zero active FLOPs.
2. Long-Range Cross-Token Associative Key-Value Retrieval (Task B):
   Context lays down key->value bindings separated by distractors, then queries
   an earlier key beyond the local sliding window (distance > W). Tests Global MLA +
   NoPE + Clipped SSMax + Exclusive Self-Attention (XSA).
"""

from __future__ import annotations
import numpy as np

# Reserved structural token IDs (vocab_size = 96)
TOK_BOS = 1
TOK_API_PREFIX = 2
TOK_KV_BIND = 3
TOK_KV_QUERY = 4
TOK_SEP = 5

# Token ranges
PKG_IDS = np.arange(8, 16)       # 8 packages
MOD_IDS = np.arange(16, 24)      # 8 modules
FN_IDS = np.arange(24, 32)       # 8 functions
RET_IDS = np.arange(32, 48)      # 16 return codes (targets for API recall)
KEY_IDS = np.arange(48, 64)      # 16 keys for associative retrieval
VAL_IDS = np.arange(64, 80)      # 16 values for associative retrieval
NOISE_IDS = np.arange(80, 96)    # 16 distractor tokens


def _api_return_code(pkg: int, mod: int, fn: int) -> int:
    """Deterministic pseudo-random lexical/API mapping (hard for small MLP, native to 3/4-gram Engram)."""
    h = (pkg * 73856093 ^ mod * 19349663 ^ fn * 83492791) % len(RET_IDS)
    return int(RET_IDS[h])


def generate_batch(
    batch_size: int,
    seq_len: int = 32,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a batch of mixed API-recall + long-range KV-retrieval sequences.

    Returns:
        x: [B, T] input tokens
        y: [B, T] next-token targets
        mask_all: [B, T] mask over all evaluated positions (API + KV)
        mask_api: [B, T] mask over API n-gram recall target positions
        mask_kv:  [B, T] mask over long-range KV retrieval target positions
    """
    assert seq_len >= 28, "seq_len must be >= 28 so KV retrieval exceeds local window W=8"
    rng = rng or np.random.default_rng(0)

    full = np.zeros((batch_size, seq_len + 1), dtype=np.int64)
    mask_api = np.zeros((batch_size, seq_len), dtype=np.float64)
    mask_kv = np.zeros((batch_size, seq_len), dtype=np.float64)

    for b in range(batch_size):
        seq = [TOK_BOS]
        # 1) Lay down 3 key-value bindings at the start of the sequence (positions 1..9)
        keys = rng.choice(KEY_IDS, size=3, replace=False)
        vals = rng.choice(VAL_IDS, size=3, replace=False)
        kv_map = {int(k): int(v) for k, v in zip(keys, vals)}
        for k, v in zip(keys, vals):
            seq.extend([TOK_KV_BIND, int(k), int(v)])

        # 2) Insert 2 API 3-gram recall queries + distractors in the middle (pushing KV past W=8)
        api_target_pos: list[int] = []
        for _ in range(2):
            pkg = int(rng.choice(PKG_IDS))
            mod = int(rng.choice(MOD_IDS))
            fn = int(rng.choice(FN_IDS))
            ret = _api_return_code(pkg, mod, fn)
            seq.extend([TOK_API_PREFIX, pkg, mod, fn])
            api_target_pos.append(len(seq) - 1)  # predicting ret from fn
            seq.append(ret)

        # Pad with distractor tokens until room for 2 KV queries at the end
        while len(seq) < seq_len + 1 - 6:
            seq.append(int(rng.choice(NOISE_IDS)))

        # 3) Query 2 of the earlier keys (distance >= 14 > local window W=8!)
        q_keys = rng.choice(keys, size=2, replace=False)
        kv_target_pos: list[int] = []
        for qk in q_keys:
            seq.extend([TOK_KV_QUERY, int(qk)])
            kv_target_pos.append(len(seq) - 1)  # predicting val from qk
            seq.append(kv_map[int(qk)])

        while len(seq) < seq_len + 1:
            seq.append(TOK_SEP)

        full[b] = np.array(seq[: seq_len + 1], dtype=np.int64)
        for pos in api_target_pos:
            if pos < seq_len:
                mask_api[b, pos] = 1.0
        for pos in kv_target_pos:
            if pos < seq_len:
                mask_kv[b, pos] = 1.0

    x = full[:, :-1]
    y = full[:, 1:]
    mask_all = np.clip(mask_api + mask_kv, 0.0, 1.0)
    return x, y, mask_all, mask_api, mask_kv
