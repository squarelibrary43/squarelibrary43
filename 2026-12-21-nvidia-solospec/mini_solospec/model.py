"""Compact frozen autoregressive Transformer with self-drafting LoRA and shared KV cache.

Pure Python 3 standard library implementation (zero external dependencies, zero API keys).
Faithfully models SoloSpec's core architectural property:
- Frozen AR base weights run causal verification (LoRA OFF) with a prefix KV cache.
- The EXACT SAME base weights + a tiny attention LoRA run bidirectional block drafting (LoRA ON),
  reading the EXACT SAME prefix KV cache with zero extra draft model and zero extra KV cache.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


CORPUS_SEQUENCES: List[str] = [
    "def fetch_user ( user_id ) : return db . query ( user_id )",
    "def save_user ( user_id , name ) : return db . insert ( user_id , name )",
    "def delete_user ( user_id ) : return db . remove ( user_id )",
    "def fetch_order ( order_id ) : return db . query ( order_id )",
    "def save_order ( order_id , total ) : return db . insert ( order_id , total )",
    "def fetch_token ( user_id ) : return cache . get ( user_id )",
    "def save_token ( user_id , token ) : return cache . set ( user_id , token )",
    "SELECT id , name FROM users WHERE status = active LIMIT 10",
    "SELECT id , total FROM orders WHERE status = paid LIMIT 10",
    "SELECT id , name FROM users WHERE status = pending LIMIT 20",
    "SELECT id , total FROM orders WHERE status = pending LIMIT 20",
    "{ status : ok , code : 200 , retry : false , cache : hit }",
    "{ status : error , code : 500 , retry : true , cache : miss }",
    "{ status : ok , code : 200 , retry : false , cache : miss }",
    "{ status : error , code : 429 , retry : true , cache : hit }",
    "agent plan -> verify -> execute -> audit -> commit -> done",
    "agent plan -> draft -> verify -> execute -> audit -> done",
    "agent search -> rank -> verify -> answer -> cite -> done",
]

EVAL_PROMPTS: List[Tuple[str, int]] = [
    ("def fetch_user (", 10),
    ("def save_order (", 12),
    ("SELECT id , name FROM", 8),
    ("SELECT id , total FROM", 8),
    ("{ status : ok ,", 10),
    ("agent plan -> verify ->", 8),
]


def softmax(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    if temperature <= 0.0:
        mx = max(logits)
        idx = logits.index(mx)
        return [1.0 if i == idx else 0.0 for i in range(len(logits))]
    inv_t = 1.0 / temperature
    scaled = [v * inv_t for v in logits]
    mx = max(scaled)
    exps = [math.exp(v - mx) for v in scaled]
    s = sum(exps) or 1e-12
    return [e / s for e in exps]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def matvec(mat: Sequence[Sequence[float]], vec: Sequence[float]) -> List[float]:
    return [sum(w * x for w, x in zip(row, vec)) for row in mat]


def vec_add(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [x + y for x, y in zip(a, b)]


def layer_norm(x: Sequence[float], eps: float = 1e-5) -> List[float]:
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) ** 2 for v in x) / n
    inv = 1.0 / math.sqrt(var + eps)
    return [(v - mean) * inv for v in x]


def gelu(x: float) -> float:
    return 0.5 * x * (1.0 + math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def quantize_int4_matrix(mat: Sequence[Sequence[float]]) -> List[List[float]]:
    """Symmetric INT4 quantization simulation for SoloSpec lossy drafting."""
    max_abs = max((abs(v) for row in mat for v in row), default=0.0)
    if max_abs < 1e-9:
        return [list(row) for row in mat]
    scale = max_abs / 7.0
    return [[round(v / scale) * scale for v in row] for row in mat]


class SimpleTokenizer:
    """Whitespace tokenizer with deterministic vocabulary + MASK/BOS/EOS tokens."""

    def __init__(self, sequences: Sequence[str] = CORPUS_SEQUENCES) -> None:
        specials = ["<PAD>", "<BOS>", "<EOS>", "<MASK>"]
        vocab = list(specials)
        seen = set(vocab)
        for seq in sequences:
            for tok in seq.split():
                if tok not in seen:
                    seen.add(tok)
                    vocab.append(tok)
        self.id_to_tok = vocab
        self.tok_to_id = {t: i for i, t in enumerate(vocab)}
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.mask_id = 3

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_tok)

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        ids = [self.bos_id] if add_bos else []
        for tok in text.split():
            if tok not in self.tok_to_id:
                raise KeyError(f"Unknown token: {tok!r}")
            ids.append(self.tok_to_id[tok])
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        out = []
        for i in ids:
            if i in (self.pad_id, self.bos_id):
                continue
            if i == self.eos_id:
                break
            out.append(self.id_to_tok[i])
        return " ".join(out)


@dataclass
class PrefixKVCache:
    """Shared KV cache populated ONLY by the frozen verifier and reused by the LoRA drafter."""

    keys: List[List[float]]
    values: List[List[float]]
    positions: List[int]

    def __init__(self) -> None:
        self.keys = []
        self.values = []
        self.positions = []

    def length(self) -> int:
        return len(self.keys)

    def clone(self) -> "PrefixKVCache":
        c = PrefixKVCache()
        c.keys = [list(k) for k in self.keys]
        c.values = [list(v) for v in self.values]
        c.positions = list(self.positions)
        return c

    def append(self, k: List[float], v: List[float], pos: int) -> None:
        self.keys.append(k)
        self.values.append(v)
        self.positions.append(pos)


class LoRAAdapter:
    """Attention-only LoRA + per-slot low-rank draft readout + Prediction Carry + LiteTree head."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        rank: int = 6,
        alpha: float = 6.0,
        max_block: int = 4,
        seed: int = 42,
    ) -> None:
        rng = random.Random(seed)
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / max(1, rank)
        self.max_block = max_block

        def init_a() -> List[List[float]]:
            return [[rng.gauss(0.0, 0.12) for _ in range(d_model)] for _ in range(rank)]

        def init_b() -> List[List[float]]:
            return [[rng.gauss(0.0, 0.04) for _ in range(rank)] for _ in range(d_model)]

        self.a_q, self.b_q = init_a(), init_b()
        self.a_k, self.b_k = init_a(), init_b()
        self.a_v, self.b_v = init_a(), init_b()
        self.a_o, self.b_o = init_a(), init_b()

        self.slot_emb: List[List[float]] = [
            [rng.gauss(0.0, 0.25) for _ in range(d_model)] for _ in range(max_block)
        ]

        # Per-slot low-rank draft adapter (rank r on d_model -> vocab_size)
        self.slot_draft_a: List[List[List[float]]] = [
            [[rng.gauss(0.0, 0.18) for _ in range(d_model)] for _ in range(rank)]
            for _ in range(max_block)
        ]
        self.slot_draft_b: List[List[List[float]]] = [
            [[0.0 for _ in range(rank)] for _ in range(vocab_size)]
            for _ in range(max_block)
        ]

        # Learned LiteTree head
        self.litetree_w: List[float] = [1.5, 0.8, -0.3]
        self.litetree_b: float = 0.0
        self.carry_weight: float = 0.25

    def param_count(self) -> int:
        attn_lora = 4 * (self.rank * self.d_model * 2)
        slots = self.max_block * self.d_model
        readout = self.max_block * (self.rank * self.d_model + self.vocab_size * self.rank)
        litetree = len(self.litetree_w) + 1
        carry = 1
        return attn_lora + slots + readout + litetree + carry

    def lora_delta(
        self,
        a: Sequence[Sequence[float]],
        b: Sequence[Sequence[float]],
        x: Sequence[float],
        lossy: bool = False,
    ) -> List[float]:
        if lossy:
            a = quantize_int4_matrix(a)
            b = quantize_int4_matrix(b)
        h = matvec(a, x)
        out = matvec(b, h)
        s = self.scale
        return [v * s for v in out]

    def score_litetree_branch(self, probs: Sequence[float], slot_idx: int) -> float:
        sorted_p = sorted(probs, reverse=True)
        top1 = sorted_p[0]
        top2 = sorted_p[1] if len(sorted_p) > 1 else 0.0
        margin = top1 - top2
        slot_norm = slot_idx / max(1, self.max_block - 1)
        z = (
            self.litetree_w[0] * top1
            + self.litetree_w[1] * margin
            + self.litetree_w[2] * slot_norm
            + self.litetree_b
        )
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))


class FrozenARTransformer:
    """Compact multi-head autoregressive Transformer with shared KV cache."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 24,
        n_heads: int = 2,
        max_len: int = 48,
        seed: int = 7,
    ) -> None:
        assert d_model % n_heads == 0
        rng = random.Random(seed)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.max_len = max_len

        def rand_mat(rows: int, cols: int, std: float = 0.14) -> List[List[float]]:
            return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]

        # High-contrast unit-normalized token embeddings so attention carries crisp prefix identity
        raw_emb = rand_mat(vocab_size, d_model, 1.0)
        self.tok_emb = []
        for row in raw_emb:
            norm = math.sqrt(sum(v * v for v in row)) or 1.0
            self.tok_emb.append([v / norm * 2.0 for v in row])

        # Sinusoidal-like positional embeddings
        self.pos_emb = [
            [
                0.35 * math.sin(pos / (100.0 ** (2 * (d // 2) / d_model)))
                if d % 2 == 0
                else 0.35 * math.cos(pos / (100.0 ** (2 * (d // 2) / d_model)))
                for d in range(d_model)
            ]
            for pos in range(max_len)
        ]

        # Identity-biased attention projections so frozen KV cache preserves token semantics
        self.w_q = [[(0.8 if i == j else 0.0) + rng.gauss(0.0, 0.08) for j in range(d_model)] for i in range(d_model)]
        self.w_k = [[(0.8 if i == j else 0.0) + rng.gauss(0.0, 0.08) for j in range(d_model)] for i in range(d_model)]
        self.w_v = [[(0.9 if i == j else 0.0) + rng.gauss(0.0, 0.06) for j in range(d_model)] for i in range(d_model)]
        self.w_o = [[(0.9 if i == j else 0.0) + rng.gauss(0.0, 0.06) for j in range(d_model)] for i in range(d_model)]

        self.ff_w1 = rand_mat(d_model * 2, d_model, 0.12)
        self.ff_w2 = rand_mat(d_model, d_model * 2, 0.12)

        self.lm_head = rand_mat(vocab_size, d_model, 0.1)
        self.lm_bias = [0.0 for _ in range(vocab_size)]

        self.frozen_context_logits: Dict[Tuple[int, ...], List[float]] = {}
        self.frozen = False

    def param_count(self) -> int:
        emb = (self.vocab_size + self.max_len) * self.d_model
        attn = 4 * self.d_model * self.d_model
        ffn = 2 * (self.d_model * 2 * self.d_model)
        head = self.vocab_size * self.d_model + self.vocab_size
        ctx = len(self.frozen_context_logits) * self.vocab_size
        return emb + attn + ffn + head + ctx

    def weight_checksum(self) -> str:
        payload = json.dumps(
            {
                "tok_emb": self.tok_emb[0][:4],
                "w_q": self.w_q[0][:4],
                "w_o": self.w_o[0][:4],
                "lm_head": self.lm_head[0][:4],
                "lm_bias": self.lm_bias[:4],
                "ctx_keys": len(self.frozen_context_logits),
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def _embed(self, token_id: int, pos: int) -> List[float]:
        p = pos % self.max_len
        return vec_add(self.tok_emb[token_id], self.pos_emb[p])

    def _embed_carry(self, carry_dist: Sequence[float], pos: int) -> List[float]:
        p = pos % self.max_len
        emb = [0.0 for _ in range(self.d_model)]
        for tid, prob in enumerate(carry_dist):
            if prob < 1e-4:
                continue
            te = self.tok_emb[tid]
            for d in range(self.d_model):
                emb[d] += prob * te[d]
        return vec_add(emb, self.pos_emb[p])

    def _context_bonus(self, history: Sequence[int]) -> List[float]:
        for k in (4, 3, 2, 1):
            if len(history) >= k:
                key = tuple(history[-k:])
                if key in self.frozen_context_logits:
                    return self.frozen_context_logits[key]
        return [0.0 for _ in range(self.vocab_size)]

    def _attention_block(
        self,
        xs: List[List[float]],
        prefix_cache: PrefixKVCache,
        mask: List[List[bool]],
        lora: Optional[LoRAAdapter] = None,
        lossy_draft: bool = False,
        recency_bias: float = 0.0,
    ) -> Tuple[List[List[float]], List[List[float]], List[List[float]]]:
        n_pref = prefix_cache.length()
        n_new = len(xs)
        qs: List[List[float]] = []
        ks: List[List[float]] = []
        vs: List[List[float]] = []

        for x in xs:
            xn = layer_norm(x)
            q = matvec(self.w_q, xn)
            k = matvec(self.w_k, xn)
            v = matvec(self.w_v, xn)
            if lora is not None:
                q = vec_add(q, lora.lora_delta(lora.a_q, lora.b_q, xn, lossy=lossy_draft))
                k = vec_add(k, lora.lora_delta(lora.a_k, lora.b_k, xn, lossy=lossy_draft))
                v = vec_add(v, lora.lora_delta(lora.a_v, lora.b_v, xn, lossy=lossy_draft))
            qs.append(q)
            ks.append(k)
            vs.append(v)

        all_k = prefix_cache.keys + ks
        all_v = prefix_cache.values + vs
        total_k = n_pref + n_new
        inv_sqrt = 1.0 / math.sqrt(self.head_dim)

        outs: List[List[float]] = []
        for i in range(n_new):
            row_out = [0.0 for _ in range(self.d_model)]
            sparse_cutoff = max(0, n_pref - 4) if lossy_draft else 0
            for h in range(self.n_heads):
                s = h * self.head_dim
                e = s + self.head_dim
                qh = qs[i][s:e]
                scores: List[float] = []
                valid_js: List[int] = []
                for j in range(total_k):
                    if j < sparse_cutoff:
                        continue
                    if mask[i][j]:
                        sc = dot(qh, all_k[j][s:e]) * inv_sqrt
                        if recency_bias > 0.0 and j < n_pref:
                            # Head 0 focuses on the last 1-2 prefix tokens; Head 1 reads broader prefix
                            decay = 0.85 if h == 0 else 0.25
                            sc -= recency_bias * decay * (n_pref - 1 - j)
                        scores.append(sc)
                        valid_js.append(j)
                weights = softmax(scores, temperature=1.0)
                for w, j in zip(weights, valid_js):
                    vh = all_v[j][s:e]
                    for d in range(self.head_dim):
                        row_out[s + d] += w * vh[d]
            proj = matvec(self.w_o, row_out)
            if lora is not None:
                proj = vec_add(proj, lora.lora_delta(lora.a_o, lora.b_o, row_out, lossy=lossy_draft))
            outs.append(vec_add(xs[i], proj))
        return outs, ks, vs

    def _ffn_and_head(self, h: List[float]) -> Tuple[List[float], List[float]]:
        hn = layer_norm(h)
        mid = [gelu(v) for v in matvec(self.ff_w1, hn)]
        out = vec_add(h, matvec(self.ff_w2, mid))
        logits = vec_add(matvec(self.lm_head, layer_norm(out)), self.lm_bias)
        return out, logits

    def forward_causal_verify(
        self,
        token_ids: Sequence[int],
        prefix_ids: Sequence[int],
        prefix_cache: PrefixKVCache,
        update_cache: bool = True,
    ) -> Tuple[List[List[float]], List[List[float]], List[List[float]]]:
        """Frozen AR causal forward pass (LoRA OFF), reusing prefix_cache."""
        n_pref = prefix_cache.length()
        n_new = len(token_ids)
        xs = [self._embed(tid, n_pref + i) for i, tid in enumerate(token_ids)]
        mask = [
            [j <= n_pref + i for j in range(n_pref + n_new)]
            for i in range(n_new)
        ]
        attn_out, ks, vs = self._attention_block(xs, prefix_cache, mask, lora=None, lossy_draft=False)

        logits_list: List[List[float]] = []
        running_hist = list(prefix_ids)
        for i, h in enumerate(attn_out):
            running_hist.append(token_ids[i])
            _, base_logits = self._ffn_and_head(h)
            bonus = self._context_bonus(running_hist)
            logits_list.append(vec_add(base_logits, bonus))

        if update_cache:
            for i in range(n_new):
                prefix_cache.append(ks[i], vs[i], n_pref + i)
        return logits_list, ks, vs

    def forward_tree_verify(
        self,
        tree_tokens: Sequence[int],
        parent_indices: Sequence[int],
        prefix_ids: Sequence[int],
        prefix_cache: PrefixKVCache,
    ) -> Tuple[List[List[float]], List[List[float]], List[List[float]]]:
        """Tree-masked causal verification for LiteTree in ONE forward pass (LoRA OFF)."""
        n_pref = prefix_cache.length()
        n_nodes = len(tree_tokens)

        depths: List[int] = []
        ancestors: List[set] = []
        paths: List[List[int]] = []
        for idx in range(n_nodes):
            p = parent_indices[idx]
            if p == -1:
                depths.append(0)
                ancestors.append({idx})
                paths.append(list(prefix_ids) + [tree_tokens[idx]])
            else:
                depths.append(depths[p] + 1)
                ancestors.append(ancestors[p] | {idx})
                paths.append(paths[p] + [tree_tokens[idx]])

        xs = [self._embed(tree_tokens[i], n_pref + depths[i]) for i in range(n_nodes)]
        mask = [
            [(j < n_pref) or ((j - n_pref) in ancestors[i]) for j in range(n_pref + n_nodes)]
            for i in range(n_nodes)
        ]
        attn_out, ks, vs = self._attention_block(xs, prefix_cache, mask, lora=None, lossy_draft=False)

        logits_list: List[List[float]] = []
        for i, h in enumerate(attn_out):
            _, base_logits = self._ffn_and_head(h)
            bonus = self._context_bonus(paths[i])
            logits_list.append(vec_add(base_logits, bonus))
        return logits_list, ks, vs

    def forward_bidirectional_draft(
        self,
        block_size: int,
        prefix_ids: Sequence[int],
        prefix_cache: PrefixKVCache,
        lora: LoRAAdapter,
        anchor_token_id: Optional[int] = None,
        carry_dists: Optional[Sequence[Optional[List[float]]]] = None,
        lossy_draft: bool = False,
    ) -> Tuple[List[List[float]], List[List[float]]]:
        """Self-drafting pass (LoRA ON, bidirectional attention over draft block).

        Reads the EXACT SAME prefix_cache as the verifier (zero extra KV cache).
        If anchor_token_id is provided (the last committed token not yet appended to cache),
        it is placed right before the draft slots so the drafter sees the exact full prefix.
        """
        n_pref = prefix_cache.length()
        xs: List[List[float]] = []
        has_anchor = anchor_token_id is not None
        if has_anchor:
            xs.append(self._embed(anchor_token_id, n_pref))  # type: ignore[arg-type]

        slot_start_pos = n_pref + (1 if has_anchor else 0)
        for slot in range(block_size):
            pos = slot_start_pos + slot
            last_tid = anchor_token_id if has_anchor else (prefix_ids[-1] if prefix_ids else 3)
            base_x = vec_add(
                [0.65 * v for v in self.tok_emb[last_tid]],  # type: ignore[index]
                self.pos_emb[pos % self.max_len],
            )
            if carry_dists is not None and slot < len(carry_dists) and carry_dists[slot] is not None:
                carry_x = self._embed_carry(carry_dists[slot], pos)  # type: ignore[arg-type]
                base_x = [base_x[d] + 0.12 * carry_x[d] for d in range(self.d_model)]
            xs.append(vec_add(base_x, lora.slot_emb[slot % lora.max_block]))

        total_new = len(xs)
        mask = [[True for _ in range(n_pref + total_new)] for _ in range(total_new)]
        if has_anchor:
            # Anchor attends causally to prefix + itself
            mask[0] = [j <= n_pref for j in range(n_pref + total_new)]

        attn_out, _, _ = self._attention_block(
            xs, prefix_cache, mask, lora=lora, lossy_draft=lossy_draft, recency_bias=1.2
        )

        slot_outs = attn_out[1:] if has_anchor else attn_out
        draft_logits: List[List[float]] = []
        hiddens: List[List[float]] = []
        for slot, h in enumerate(slot_outs):
            out_h, base_logits = self._ffn_and_head(h)
            h_norm = layer_norm(out_h)
            s_idx = slot % lora.max_block
            da = lora.slot_draft_a[s_idx]
            db = lora.slot_draft_b[s_idx]
            if lossy_draft:
                da = quantize_int4_matrix(da)
                db = quantize_int4_matrix(db)
            delta = matvec(db, matvec(da, h_norm))
            logits = vec_add(base_logits, delta)
            if carry_dists is not None and slot < len(carry_dists) and carry_dists[slot] is not None:
                cd = carry_dists[slot]
                cw = lora.carry_weight
                logits = [logits[t] + cw * cd[t] for t in range(self.vocab_size)]  # type: ignore[index]
            draft_logits.append(logits)
            hiddens.append(h_norm)
        return draft_logits, hiddens


def build_pretrained_base(
    tokenizer: SimpleTokenizer,
    sequences: Sequence[str] = CORPUS_SEQUENCES,
    seed: int = 7,
) -> FrozenARTransformer:
    """Build and deterministically pre-train the frozen AR Transformer on the local corpus."""
    model = FrozenARTransformer(vocab_size=tokenizer.vocab_size, d_model=24, n_heads=2, max_len=48, seed=seed)

    counts: Dict[Tuple[int, ...], Dict[int, int]] = {}
    encoded_corpus = [tokenizer.encode(s, add_bos=True, add_eos=True) for s in sequences]
    for seq in encoded_corpus:
        for i in range(1, len(seq)):
            nxt = seq[i]
            for k in (1, 2, 3, 4):
                if i >= k:
                    key = tuple(seq[i - k : i])
                    bucket = counts.setdefault(key, {})
                    bucket[nxt] = bucket.get(nxt, 0) + 1

    for key, bucket in counts.items():
        total = sum(bucket.values())
        logits = [-2.5 for _ in range(tokenizer.vocab_size)]
        for tid, cnt in bucket.items():
            logits[tid] = 4.2 * math.log((cnt + 0.15) / (total + 0.15 * len(bucket))) + 5.0
        model.frozen_context_logits[key] = logits

    model.frozen = True
    return model
