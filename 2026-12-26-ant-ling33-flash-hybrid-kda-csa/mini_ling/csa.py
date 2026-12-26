"""Compressed Sparse Attention (CSA) with Multi-Head 4x Top-k Indexer & Low-Rank KV.

Matches the sparse attention layers (layer_group_size == 0, 9 of 72 layers)
in inclusionAI/Ling-3.3-flash:
- Indexer Compression Ratio: 4 (4 tokens compressed into 1 indexed block)
- Multi-Head Indexer: lightweight scoring heads over compressed key blocks
- Indexer Top-k: selects top-k compressed blocks + local causal window
- Low-Rank KV latent cache (kv_lora_rank): compresses stored KV per CSA layer
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _l2_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-9)


@dataclass
class CSACache:
    """Compressed KV cache for CSA (stores low-rank KV latent + compressed block keys)."""

    kv_latent: np.ndarray       # (L, kv_lora_rank)
    block_idx_keys: np.ndarray  # (n_blocks, n_idx_heads, d_idx)
    raw_idx_keys: np.ndarray    # (L, n_idx_heads, d_idx) for partial trailing block

    @property
    def nbytes(self) -> int:
        return int(self.kv_latent.nbytes + self.block_idx_keys.nbytes)


@dataclass
class FullKVCache:
    """Standard full KV cache for baseline FullCausalAttention."""

    K: np.ndarray  # (L, n_heads, d_head)
    V: np.ndarray  # (L, n_heads, d_head)

    @property
    def nbytes(self) -> int:
        return int(self.K.nbytes + self.V.nbytes)


class CompressedSparseAttention:
    """CSA with 4x Compressed Multi-Head Indexer + Top-k block selection + Low-Rank KV."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: np.random.Generator,
        kv_lora_rank: int | None = None,
        n_indexer_heads: int = 4,
        d_indexer: int = 16,
        compression_ratio: int = 4,
        top_k_tokens: int = 32,
        local_window: int = 16,
        use_qk_norm: bool = True,
        qk_gain: float = 1.0,
    ) -> None:
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qk_gain = np.float32(qk_gain)
        self.kv_lora_rank = kv_lora_rank or max(d_model // 4, 16)
        self.n_indexer_heads = n_indexer_heads
        self.d_indexer = d_indexer
        self.compression_ratio = compression_ratio
        self.top_k_tokens = top_k_tokens
        self.local_window = local_window
        self.use_qk_norm = use_qk_norm

        scale = np.float32(1.0 / np.sqrt(d_model))
        self.W_q = (rng.standard_normal((d_model, d_model)) * scale).astype(np.float32)
        # Low-rank KV compression (MLA-style, matches Ling-3.3-flash kv_lora_rank=512 vs 4096)
        self.W_kv_down = (rng.standard_normal((d_model, self.kv_lora_rank)) * scale).astype(np.float32)
        kv_up_scale = np.float32(1.0 / np.sqrt(self.kv_lora_rank))
        self.W_k_up = (rng.standard_normal((self.kv_lora_rank, d_model)) * kv_up_scale).astype(np.float32)
        self.W_v_up = (rng.standard_normal((self.kv_lora_rank, d_model)) * kv_up_scale).astype(np.float32)
        self.W_o = (rng.standard_normal((d_model, d_model)) * scale).astype(np.float32)

        # Lightweight multi-head indexer projections
        idx_dim = n_indexer_heads * d_indexer
        self.W_idx_q = (rng.standard_normal((d_model, idx_dim)) * scale).astype(np.float32)
        self.W_idx_k = (rng.standard_normal((d_model, idx_dim)) * scale).astype(np.float32)
        self.idx_head_weights = np.full((n_indexer_heads,), 1.0 / n_indexer_heads, dtype=np.float32)

    def _compress_blocks(self, raw_idx_k: np.ndarray) -> np.ndarray:
        """Compress (L, H_idx, D_idx) -> (n_blocks, H_idx, D_idx) by ratio R=4."""
        L = raw_idx_k.shape[0]
        R = self.compression_ratio
        n_blocks = (L + R - 1) // R
        padded_len = n_blocks * R
        if padded_len > L:
            pad = np.zeros((padded_len - L, self.n_indexer_heads, self.d_indexer), dtype=np.float32)
            arr = np.concatenate([raw_idx_k, pad], axis=0)
        else:
            arr = raw_idx_k
        blocks = arr.reshape(n_blocks, R, self.n_indexer_heads, self.d_indexer)
        # Mean + salience-preserving max-abs pooling (keeps sharp needle keys visible in block)
        mean_b = blocks.mean(axis=1)
        idx_max = np.argmax(np.abs(blocks), axis=1, keepdims=True)
        max_b = np.take_along_axis(blocks, idx_max, axis=1).squeeze(1)
        return _l2_norm(0.5 * mean_b + 0.5 * max_b)

    def select_topk_indices(
        self,
        q_idx_t: np.ndarray,
        block_idx_keys: np.ndarray,
        seq_len: int,
    ) -> np.ndarray:
        """Score compressed blocks with multi-head indexer and return selected token indices."""
        R = self.compression_ratio
        n_blocks = block_idx_keys.shape[0]
        # Score each block: sum over indexer heads of ReLU(q . k_block)
        # q_idx_t: (H_idx, D_idx), block_idx_keys: (n_blocks, H_idx, D_idx)
        dots = np.einsum("hd,bhd->bh", q_idx_t, block_idx_keys) / np.sqrt(self.d_indexer)
        block_scores = np.maximum(dots, 0.0) @ self.idx_head_weights  # (n_blocks,)

        k_blocks = max(1, min(n_blocks, self.top_k_tokens // R))
        if k_blocks < n_blocks:
            top_blocks = np.argpartition(block_scores, -k_blocks)[-k_blocks:]
        else:
            top_blocks = np.arange(n_blocks)

        # Expand top blocks to token indices
        offsets = np.arange(R, dtype=np.int64)
        sel = (top_blocks[:, None] * R + offsets[None, :]).reshape(-1)
        sel = sel[sel < seq_len]

        # Always include local causal window (recent tokens)
        local_start = max(0, seq_len - self.local_window)
        local_idx = np.arange(local_start, seq_len, dtype=np.int64)
        merged = np.unique(np.concatenate([sel, local_idx]))
        return merged

    def prefill(self, x: np.ndarray) -> tuple[np.ndarray, CSACache]:
        """Prefill sequence x: (T, d_model) -> (out: (T, d_model), cache)."""
        T = x.shape[0]
        Q = (x @ self.W_q).reshape(T, self.n_heads, self.d_head)
        kv_latent = x @ self.W_kv_down  # (T, kv_lora_rank)
        K = (kv_latent @ self.W_k_up).reshape(T, self.n_heads, self.d_head)
        V = (kv_latent @ self.W_v_up).reshape(T, self.n_heads, self.d_head)
        if self.use_qk_norm:
            Q = _l2_norm(Q)
            K = _l2_norm(K)

        raw_idx_k = _l2_norm((x @ self.W_idx_k).reshape(T, self.n_indexer_heads, self.d_indexer))
        q_idx = _l2_norm((x @ self.W_idx_q).reshape(T, self.n_indexer_heads, self.d_indexer))
        block_keys = self._compress_blocks(raw_idx_k)

        out = np.empty((T, self.n_heads, self.d_head), dtype=np.float32)
        scale = np.float32(self.qk_gain / np.sqrt(self.d_head))
        R = self.compression_ratio

        for t in range(T):
            seq_len = t + 1
            if seq_len <= self.top_k_tokens + self.local_window:
                # Short prefix: exact causal attention over 0..t
                k_sel = K[:seq_len]
                v_sel = V[:seq_len]
            else:
                n_avail_blocks = (seq_len + R - 1) // R
                idx = self.select_topk_indices(q_idx[t], block_keys[:n_avail_blocks], seq_len)
                k_sel = K[idx]
                v_sel = V[idx]
            scores = np.einsum("hd,shd->hs", Q[t], k_sel) * scale
            weights = _softmax(scores, axis=-1)
            out[t] = np.einsum("hs,shd->hd", weights, v_sel)

        y = out.reshape(T, self.d_model) @ self.W_o
        cache = CSACache(kv_latent=kv_latent, block_idx_keys=block_keys, raw_idx_keys=raw_idx_k)
        return y, cache

    def step(self, x_t: np.ndarray, cache: CSACache) -> tuple[np.ndarray, CSACache]:
        """Single-token decode with O(L/4 + top_k) attention cost via 4x compressed indexer."""
        q_t = (x_t @ self.W_q).reshape(self.n_heads, self.d_head)
        lat_t = (x_t @ self.W_kv_down)[None, :]  # (1, kv_lora_rank)
        kv_latent = np.concatenate([cache.kv_latent, lat_t], axis=0)
        seq_len = kv_latent.shape[0]

        q_idx_t = _l2_norm((x_t @ self.W_idx_q).reshape(self.n_indexer_heads, self.d_indexer))
        k_idx_t = _l2_norm((x_t @ self.W_idx_k).reshape(1, self.n_indexer_heads, self.d_indexer))
        raw_idx_keys = np.concatenate([cache.raw_idx_keys, k_idx_t], axis=0)

        # Incrementally update only the trailing compressed block
        R = self.compression_ratio
        n_blocks = (seq_len + R - 1) // R
        tail_start = (n_blocks - 1) * R
        tail_block = self._compress_blocks(raw_idx_keys[tail_start:])
        if n_blocks > cache.block_idx_keys.shape[0]:
            block_keys = np.concatenate([cache.block_idx_keys, tail_block], axis=0)
        else:
            block_keys = cache.block_idx_keys.copy()
            block_keys[-1:] = tail_block

        # Select ONLY top-k + local window indices before up-projecting K and V!
        if seq_len <= self.top_k_tokens + self.local_window:
            sel_idx = np.arange(seq_len, dtype=np.int64)
        else:
            sel_idx = self.select_topk_indices(q_idx_t, block_keys, seq_len)

        sel_lat = kv_latent[sel_idx]  # (S_sel, kv_lora_rank)
        k_sel = (sel_lat @ self.W_k_up).reshape(len(sel_idx), self.n_heads, self.d_head)
        v_sel = (sel_lat @ self.W_v_up).reshape(len(sel_idx), self.n_heads, self.d_head)
        if self.use_qk_norm:
            q_t = _l2_norm(q_t)
            k_sel = _l2_norm(k_sel)

        scale = np.float32(self.qk_gain / np.sqrt(self.d_head))
        scores = np.einsum("hd,shd->hs", q_t, k_sel) * scale
        weights = _softmax(scores, axis=-1)
        out_t = np.einsum("hs,shd->hd", weights, v_sel).reshape(self.d_model) @ self.W_o

        new_cache = CSACache(kv_latent=kv_latent, block_idx_keys=block_keys, raw_idx_keys=raw_idx_keys)
        return out_t, new_cache


class FullCausalAttention:
    """Standard Dense Full Causal Attention baseline (O(L) decode & O(L) full KV cache)."""

    def __init__(self, d_model: int, n_heads: int, rng: np.random.Generator, use_qk_norm: bool = True, qk_gain: float = 1.0) -> None:
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_qk_norm = use_qk_norm
        self.qk_gain = np.float32(qk_gain)

        scale = np.float32(1.0 / np.sqrt(d_model))
        self.W_q = (rng.standard_normal((d_model, d_model)) * scale).astype(np.float32)
        self.W_k = (rng.standard_normal((d_model, d_model)) * scale).astype(np.float32)
        self.W_v = (rng.standard_normal((d_model, d_model)) * scale).astype(np.float32)
        self.W_o = (rng.standard_normal((d_model, d_model)) * scale).astype(np.float32)

    def prefill(self, x: np.ndarray) -> tuple[np.ndarray, FullKVCache]:
        T = x.shape[0]
        Q = (x @ self.W_q).reshape(T, self.n_heads, self.d_head)
        K = (x @ self.W_k).reshape(T, self.n_heads, self.d_head)
        V = (x @ self.W_v).reshape(T, self.n_heads, self.d_head)
        if self.use_qk_norm:
            Q = _l2_norm(Q)
            K = _l2_norm(K)

        scale = np.float32(self.qk_gain / np.sqrt(self.d_head))
        # Causal attention over full sequence using BLAS matmul: (H, T, T)
        Qh = Q.transpose(1, 0, 2)  # (H, T, D)
        Kh = K.transpose(1, 2, 0)  # (H, D, T)
        Vh = V.transpose(1, 0, 2)  # (H, T, D)
        scores = (Qh @ Kh) * scale
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores[:, mask] = -1e9
        weights = _softmax(scores, axis=-1)
        out = (weights @ Vh).transpose(1, 0, 2).reshape(T, self.d_model) @ self.W_o
        return out, FullKVCache(K=K, V=V)

    def step(self, x_t: np.ndarray, cache: FullKVCache) -> tuple[np.ndarray, FullKVCache]:
        q_t = (x_t @ self.W_q).reshape(self.n_heads, self.d_head)
        k_t = (x_t @ self.W_k).reshape(1, self.n_heads, self.d_head)
        v_t = (x_t @ self.W_v).reshape(1, self.n_heads, self.d_head)
        if self.use_qk_norm:
            q_t = _l2_norm(q_t)
            k_t = _l2_norm(k_t)
        K = np.concatenate([cache.K, k_t], axis=0)
        V = np.concatenate([cache.V, v_t], axis=0)
        scale = np.float32(self.qk_gain / np.sqrt(self.d_head))
        scores = np.einsum("hd,shd->hs", q_t, K) * scale
        weights = _softmax(scores, axis=-1)
        out_t = np.einsum("hs,shd->hd", weights, V).reshape(self.d_model) @ self.W_o
        return out_t, FullKVCache(K=K, V=V)
