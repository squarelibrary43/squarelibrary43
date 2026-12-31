"""Unified pure-NumPy Transformer with exact analytical backpropagation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .data import STOI, TOKENS


@dataclass
class Config:
    vocab_size: int = len(TOKENS)
    max_len: int = 64
    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 96
    d_corr: int = 64
    block_size: int = 8
    eps: float = 1e-5


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def attention_mask(length: int, mode: str, prefix_len: int = 0, block_size: int = 8) -> np.ndarray:
    """Boolean mask [query, key]; True means the query may attend to the key.

    ar: standard causal attention.
    bd: committed prefix positions attend causally; the remaining positions are
        divided into blocks that are bidirectional internally and causal across
        blocks. Each block can read the whole committed prefix.
    """
    if mode not in ("ar", "bd"):
        raise ValueError(f"unknown attention mode: {mode}")
    if not 0 <= prefix_len <= length:
        raise ValueError("prefix_len out of range")
    i = np.arange(length)[:, None]
    j = np.arange(length)[None, :]
    if mode == "ar":
        return j <= i
    qi = np.where(i < prefix_len, -1, (i - prefix_len) // block_size)
    kj = np.where(j < prefix_len, -1, (j - prefix_len) // block_size)
    prefix_rows = (i < prefix_len) & (j <= i)
    block_rows = (i >= prefix_len) & (kj <= qi)
    return prefix_rows | block_rows


def _sum_batch(x: np.ndarray) -> np.ndarray:
    return x.reshape(-1, x.shape[-1]).sum(axis=0)


def _add_embedding_grad(grad: np.ndarray, ids: np.ndarray, dx: np.ndarray) -> None:
    flat = ids.reshape(-1)
    onehot = np.zeros((len(flat), grad.shape[0]), dtype=grad.dtype)
    onehot[np.arange(len(flat)), flat] = 1.0
    grad += onehot.T @ dx.reshape(len(flat), -1)


class MiniLLaDA3:
    def __init__(self, config: Config | None = None, seed: int = 7, dtype=np.float32):
        self.cfg = config or Config()
        c = self.cfg
        if c.d_model % c.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        rng = np.random.default_rng(seed)
        D, V, F, C = c.d_model, c.vocab_size, c.d_ff, c.d_corr
        p: dict[str, np.ndarray] = {}

        def mat(name, shape, scale=None):
            if scale is None:
                scale = 1.0 / np.sqrt(shape[0])
            p[name] = (rng.standard_normal(shape) * scale).astype(dtype)

        def zeros(name, *shape):
            p[name] = np.zeros(shape, dtype=dtype)

        mat("tok", (V, D), 0.3)
        mat("pos", (c.max_len, D), 0.2)
        mat("mode", (2, D), 0.1)
        for l in range(c.n_layers):
            p[f"l{l}.n1"] = np.ones(D, dtype)
            mat(f"l{l}.qkv", (D, 3 * D))
            mat(f"l{l}.o", (D, D), 0.5 / np.sqrt(D))
            p[f"l{l}.n2"] = np.ones(D, dtype)
            mat(f"l{l}.f1", (D, F))
            zeros(f"l{l}.b1", F)
            mat(f"l{l}.f2", (F, D), 0.5 / np.sqrt(F))
            zeros(f"l{l}.b2", D)
        p["nf"] = np.ones(D, dtype)
        mat("lm", (D, V))
        zeros("lm_b", V)

        # SOLDIFF-inspired reveal-order scorer (MLP -> one logit).
        mat("sol.w1", (D, 24))
        zeros("sol.b1", 24)
        mat("sol.w2", (24, 1))
        zeros("sol.b2", 1)

        # Correction head: [hidden state, normalized draft logits, previous draft embedding].
        mat("cor.emb", (V, 24), 0.3)
        mat("cor.w1", (D + V + 24, C), 1.0 / np.sqrt(D + V + 24))
        zeros("cor.b1", C)
        zeros("cor.w2", C, V)
        zeros("cor.b2", V)
        p["cor.gate"] = np.ones(1, dtype)
        zeros("cor.skip", V, V)
        zeros("cor.anchor_l", V, D)
        zeros("cor.anchor_r", V, D)

        self.p = p
        self.forward_calls = 0
        self.correction_calls = 0
        self.metadata: dict = {}
        self._mask_cache: dict = {}

    # ---------- parameter helpers ----------
    def num_params(self) -> int:
        return int(sum(v.size for v in self.p.values()))

    def save(self, path, metadata: dict | None = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if metadata is not None:
            self.metadata = metadata
        meta = {"config": asdict(self.cfg), "vocab": TOKENS, "metadata": self.metadata}
        arrays = {f"p::{k}": v for k, v in self.p.items()}
        with path.open("wb") as f:
            np.savez_compressed(f, __meta__=np.asarray(json.dumps(meta)), **arrays)

    @classmethod
    def load(cls, path) -> "MiniLLaDA3":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["__meta__"]))
            if meta["vocab"] != TOKENS:
                raise ValueError("checkpoint vocabulary does not match")
            m = cls(Config(**meta["config"]))
            m.p = {k[3:]: z[k].copy() for k in z.files if k.startswith("p::")}
            m.metadata = meta.get("metadata", {})
        return m

    def fingerprint(self) -> str:
        import hashlib
        h = hashlib.sha256()
        for k in sorted(self.p):
            h.update(k.encode())
            h.update(np.ascontiguousarray(self.p[k]).tobytes())
        return h.hexdigest()

    # ---------- backbone ----------
    def _rms(self, x, name):
        inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.cfg.eps)
        xn = x * inv
        return xn * self.p[name], (xn, inv)

    def _rms_back(self, dy, name, cache, g):
        xn, inv = cache
        g[name] += _sum_batch(dy * xn)
        dxn = dy * self.p[name]
        return inv * (dxn - xn * np.mean(dxn * xn, axis=-1, keepdims=True))

    def forward(self, ids, mode: str = "ar", prefix_len=0, cache: bool = False):
        """Run the shared backbone once.

        AR output at position t predicts token t+1.
        BD output at position t predicts the token at the same position t.
        """
        ids = np.asarray(ids, dtype=np.int64)
        single = ids.ndim == 1
        if single:
            ids = ids[None, :]
        N, T = ids.shape
        c, p = self.cfg, self.p
        if T == 0 or T > c.max_len:
            raise ValueError(f"sequence length {T} outside 1..{c.max_len}")
        D, H = c.d_model, c.n_heads
        dh = D // H

        if isinstance(prefix_len, np.ndarray):
            mask = np.stack([attention_mask(T, mode, int(s), c.block_size) for s in prefix_len])[:, None]
        else:
            key = (T, mode, int(prefix_len))
            mask = self._mask_cache.get(key)
            if mask is None:
                mask = attention_mask(T, mode, int(prefix_len), c.block_size)[None, None]
                self._mask_cache[key] = mask

        self.forward_calls += 1
        mi = 0 if mode == "ar" else 1
        x = p["tok"][ids] + p["pos"][:T][None] + p["mode"][mi]
        layers = []
        for l in range(c.n_layers):
            a, c1 = self._rms(x, f"l{l}.n1")
            qkv = (a @ p[f"l{l}.qkv"]).reshape(N, T, 3, H, dh)
            q, k, v = (qkv[:, :, n].transpose(0, 2, 1, 3) for n in range(3))
            scores = (q @ k.transpose(0, 1, 3, 2)) * np.float32(1.0 / np.sqrt(dh)).astype(x.dtype)
            scores = np.where(mask, scores, -1e9)
            att = softmax(scores)
            ctx = (att @ v).transpose(0, 2, 1, 3).reshape(N, T, D)
            x1 = x + ctx @ p[f"l{l}.o"]
            b, c2 = self._rms(x1, f"l{l}.n2")
            pre = b @ p[f"l{l}.f1"] + p[f"l{l}.b1"]
            act = np.tanh(pre)
            x = x1 + act @ p[f"l{l}.f2"] + p[f"l{l}.b2"]
            if cache:
                layers.append((c1, a, q, k, v, att, ctx, c2, b, act))
        h, cf = self._rms(x, "nf")
        logits = h @ p["lm"] + p["lm_b"]
        out = {"hidden": h, "logits": logits}
        if cache:
            out["cache"] = (ids, mi, layers, cf, h)
        if single:
            if cache:
                raise ValueError("cached forward requires a batch dimension")
            out = {"hidden": h[0], "logits": logits[0]}
        return out

    def new_grads(self):
        return {k: np.zeros_like(v) for k, v in self.p.items()}

    def backbone_backward(self, out, dlogits, g, dh_extra=None):
        p, c = self.p, self.cfg
        ids, mi, layers, cf, h = out["cache"]
        N, T = ids.shape
        D, H = c.d_model, c.n_heads
        dh = D // H
        h2 = h.reshape(-1, D)
        d2 = dlogits.reshape(-1, c.vocab_size)
        g["lm"] += h2.T @ d2
        g["lm_b"] += d2.sum(0)
        dhid = dlogits @ p["lm"].T
        if dh_extra is not None:
            dhid = dhid + dh_extra
        dx = self._rms_back(dhid, "nf", cf, g)
        scale = 1.0 / np.sqrt(dh)

        for l in reversed(range(c.n_layers)):
            c1, a, q, k, v, att, ctx, c2, b, act = layers[l]
            dx2 = dx.reshape(-1, D)
            g[f"l{l}.f2"] += act.reshape(-1, c.d_ff).T @ dx2
            g[f"l{l}.b2"] += dx2.sum(0)
            dact = dx @ p[f"l{l}.f2"].T
            dpre = dact * (1.0 - act * act)
            dp2 = dpre.reshape(-1, c.d_ff)
            g[f"l{l}.f1"] += b.reshape(-1, D).T @ dp2
            g[f"l{l}.b1"] += dp2.sum(0)
            db = dpre @ p[f"l{l}.f1"].T
            dx1 = dx + self._rms_back(db, f"l{l}.n2", c2, g)

            d1 = dx1.reshape(-1, D)
            g[f"l{l}.o"] += ctx.reshape(-1, D).T @ d1
            dctx = (dx1 @ p[f"l{l}.o"].T).reshape(N, T, H, dh).transpose(0, 2, 1, 3)
            datt = dctx @ v.transpose(0, 1, 3, 2)
            dv = att.transpose(0, 1, 3, 2) @ dctx
            ds = att * (datt - np.sum(datt * att, axis=-1, keepdims=True)) * scale
            dq = ds @ k
            dk = ds.transpose(0, 1, 3, 2) @ q
            dqkv = np.stack(
                [z.transpose(0, 2, 1, 3) for z in (dq, dk, dv)], axis=2
            ).reshape(N, T, 3 * D)
            g[f"l{l}.qkv"] += a.reshape(-1, D).T @ dqkv.reshape(-1, 3 * D)
            da = dqkv @ p[f"l{l}.qkv"].T
            dx = dx1 + self._rms_back(da, f"l{l}.n1", c1, g)

        _add_embedding_grad(g["tok"], ids, dx)
        g["pos"][:T] += dx.sum(0)
        g["mode"][mi] += _sum_batch(dx)

    # ---------- SOLDIFF reveal-order head ----------
    def reveal_scores(self, hidden, cache=False):
        p = self.p
        z = np.tanh(hidden @ p["sol.w1"] + p["sol.b1"])
        s = (z @ p["sol.w2"] + p["sol.b2"])[..., 0]
        return (s, z) if cache else s

    def reveal_backward(self, hidden, z, ds, g):
        p = self.p
        ds3 = ds[..., None]
        z2 = z.reshape(-1, z.shape[-1])
        d2 = ds3.reshape(-1, 1)
        g["sol.w2"] += z2.T @ d2
        g["sol.b2"] += d2.sum(0)
        dpre = (ds3 @ p["sol.w2"].T) * (1.0 - z * z)
        dpr = dpre.reshape(-1, dpre.shape[-1])
        g["sol.w1"] += hidden.reshape(-1, hidden.shape[-1]).T @ dpr
        g["sol.b1"] += dpr.sum(0)
        return dpre @ p["sol.w1"].T

    # ---------- lightweight correction head ----------
    def correct(self, hidden, draft_logits, prev_tokens, cache=False, anchors=None):
        """Refine logits using previously drafted tokens; no backbone call.

        anchors is an optional (left, right) tuple of vocabulary-weighted
        distributions over SOLDIFF-selected draft anchors on either side.
        """
        p = self.p
        prev_tokens = np.asarray(prev_tokens, dtype=np.int64)
        self.correction_calls += 1
        centered = draft_logits - draft_logits.mean(axis=-1, keepdims=True)
        normed = np.tanh(centered / 4.0)
        e = p["cor.emb"][prev_tokens]
        hh = hidden
        if anchors is not None:
            wl, wr = anchors
            hh = hidden + wl @ p["cor.anchor_l"] + wr @ p["cor.anchor_r"]
        feat = np.concatenate([hh, normed, e], axis=-1)
        z = np.tanh(feat @ p["cor.w1"] + p["cor.b1"])
        out = p["cor.gate"][0] * draft_logits + p["cor.skip"][prev_tokens] + z @ p["cor.w2"] + p["cor.b2"]
        if cache:
            return out, (hidden, draft_logits, prev_tokens, anchors, feat, z)
        return out

    def correct_backward(self, cc, dout, g):
        """Backprop into correction parameters; detach backbone inputs."""
        p = self.p
        _, draft_logits, prev, anchors, feat, z = cc
        g["cor.gate"][0] += np.sum(dout * draft_logits)
        _add_embedding_grad(g["cor.skip"], prev, dout)
        V = self.cfg.vocab_size
        C = z.shape[-1]
        d2 = dout.reshape(-1, V)
        g["cor.w2"] += z.reshape(-1, C).T @ d2
        g["cor.b2"] += d2.sum(0)
        dpre = (dout @ p["cor.w2"].T) * (1.0 - z * z)
        dp = dpre.reshape(-1, C)
        g["cor.w1"] += feat.reshape(-1, feat.shape[-1]).T @ dp
        g["cor.b1"] += dp.sum(0)
        dfeat = dpre @ p["cor.w1"].T
        D = self.cfg.d_model
        de = dfeat[..., D + V:]
        _add_embedding_grad(g["cor.emb"], prev, de)
        if anchors is not None:
            wl, wr = anchors
            dc = dfeat[..., :D].reshape(-1, D)
            V = self.cfg.vocab_size
            g["cor.anchor_l"] += wl.reshape(-1, V).T @ dc
            g["cor.anchor_r"] += wr.reshape(-1, V).T @ dc


def soldiff_anchor_weights(scores, drafts, dtype=np.float32):
    """Choose high-confidence anchors and build directional context weights.

    scores: [N, W] probabilities; drafts: [N, W] tokens.
    Numeric values carry the state of the synthetic trace, so confident numeric
    positions are preferred over structural delimiters. No token uses itself as
    its own anchor.
    """
    scores = np.asarray(scores, dtype=dtype)
    drafts = np.asarray(drafts)
    N, W = scores.shape
    content = (drafts >= STOI["0"]) & (drafts <= STOI["7"])
    priority = scores * np.where(content, 1.0, 0.25).astype(dtype)
    k = max(1, (W + 1) // 2)
    order = np.argsort(-priority, axis=-1, kind="stable")
    selected = np.zeros((N, W), dtype=dtype)
    np.put_along_axis(selected, order[:, :k], 1.0, axis=-1)
    base = selected * priority

    idx = np.arange(W)
    left = base[:, None, :] * (idx[None, None, :] < idx[None, :, None])
    right = base[:, None, :] * (idx[None, None, :] > idx[None, :, None])
    # Normalize each direction separately; absent directions remain zero.
    ls = left.sum(-1, keepdims=True)
    rs = right.sum(-1, keepdims=True)
    left = left / np.maximum(ls, 1e-8)
    right = right / np.maximum(rs, 1e-8)
    return left.astype(dtype), right.astype(dtype), selected.astype(bool)


def block_anchors(scores, drafts, dtype=np.float32):
    """Return vocabulary-weighted left/right anchor context and selected anchors."""
    drafts = np.asarray(drafts, dtype=np.int64)
    left, right, selected = soldiff_anchor_weights(scores, drafts, dtype)
    onehot = np.zeros(drafts.shape + (len(STOI),), dtype=dtype)
    np.put_along_axis(onehot, drafts[..., None], 1.0, axis=-1)
    return (left @ onehot, right @ onehot), selected
