"""Generic, fixed pure-NumPy Decoder-Only Transformer inference engine.

Mirrors the Vals AI Loch Ericht setup:
- Byte-level + silent-token vocabulary
- Standard causal multi-head self-attention + ReLU FFN residual blocks
- NO positional embeddings
- NO LayerNorm / RMSNorm
- NO PyTorch, NO autograd, NO training loop, NO task-specific branches
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class AttentionHead:
    """Single causal self-attention head with explicit float32 weights.

    Computes:
      Q = H @ W_Q + b_Q        (T, d_k)
      K = H @ W_K + b_K        (T, d_k)
      V = H @ W_V + b_V        (T, d_v)
      scores = (Q @ K.T) * scale + causal_mask  (T, T)
      A = softmax(scores, axis=-1)
      out = (A @ V) @ W_O      (T, d_model)
    """

    name: str
    W_Q: np.ndarray  # (d_model, d_k) float32
    W_K: np.ndarray  # (d_model, d_k) float32
    W_V: np.ndarray  # (d_model, d_v) float32
    W_O: np.ndarray  # (d_v, d_model) float32
    b_Q: Optional[np.ndarray] = None  # (d_k,) float32
    b_K: Optional[np.ndarray] = None  # (d_k,) float32
    b_V: Optional[np.ndarray] = None  # (d_v,) float32
    scale: float = 1.0
    strictly_causal: bool = False  # If True, mask j >= t (except j=0 at t=0)

    def forward(self, H: np.ndarray) -> np.ndarray:
        T = H.shape[0]
        Q = H @ self.W_Q
        if self.b_Q is not None:
            Q = Q + self.b_Q
        K = H @ self.W_K
        if self.b_K is not None:
            K = K + self.b_K
        V = H @ self.W_V
        if self.b_V is not None:
            V = V + self.b_V

        scores = (Q @ K.T) * np.float32(self.scale)
        # Apply causal mask in float64 for numerical stability of large scores
        scores64 = scores.astype(np.float64)
        if self.strictly_causal:
            mask = np.triu(np.ones((T, T), dtype=bool), k=0)
            mask[0, 0] = False  # token 0 attends to itself (<BOS>)
        else:
            mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores64 = np.where(mask, -1e30, scores64)
        scores64 = scores64 - np.max(scores64, axis=-1, keepdims=True)
        weights = np.exp(scores64)
        weights = weights / np.sum(weights, axis=-1, keepdims=True)
        ctx = (weights.astype(np.float32) @ V)
        return ctx @ self.W_O

    def param_stats(self) -> Tuple[int, int]:
        arrays = [self.W_Q, self.W_K, self.W_V, self.W_O]
        for b in (self.b_Q, self.b_K, self.b_V):
            if b is not None:
                arrays.append(b)
        total = sum(a.size for a in arrays)
        nonzero = sum(int(np.count_nonzero(a)) for a in arrays)
        return total, nonzero


@dataclass
class FFNBlock:
    """Standard 2-layer ReLU FFN: W_2 @ ReLU(H @ W_1 + b_1) + b_2.

    Optional post_add_const / post_sub_const support IEEE-754 float32
    wash-out erasure (H = (H + M) - M) as used in Loch Ericht.
    """

    name: str
    W_1: np.ndarray  # (d_model, d_ff) float32
    b_1: np.ndarray  # (d_ff,) float32
    W_2: np.ndarray  # (d_ff, d_model) float32
    b_2: np.ndarray  # (d_model,) float32
    washout_bias: Optional[np.ndarray] = None  # (d_model,) float32, e.g. 2^124 on erased channels

    def forward(self, H: np.ndarray) -> np.ndarray:
        hidden = np.maximum(np.float32(0.0), H @ self.W_1 + self.b_1)
        delta = hidden @ self.W_2 + self.b_2
        out = (H + delta).astype(np.float32)
        if self.washout_bias is not None:
            # Exact IEEE-754 float32 wash-out: (x + 2^124) - 2^124 == 0.0 for |x| < 2^99
            M = self.washout_bias.astype(np.float32)
            out = ((out + M).astype(np.float32) - M).astype(np.float32)
        return out

    def param_stats(self) -> Tuple[int, int]:
        arrays = [self.W_1, self.b_1, self.W_2, self.b_2]
        if self.washout_bias is not None:
            arrays.append(self.washout_bias)
        total = sum(a.size for a in arrays)
        nonzero = sum(int(np.count_nonzero(a)) for a in arrays)
        return total, nonzero


@dataclass
class TransformerLayer:
    """One Decoder-Only Transformer layer: Multi-Head Causal Attention + ReLU FFN."""

    name: str
    heads: List[AttentionHead]
    ffn: Optional[FFNBlock] = None

    def forward(self, H: np.ndarray) -> np.ndarray:
        if self.heads:
            attn_sum = np.zeros_like(H, dtype=np.float32)
            for head in self.heads:
                attn_sum = (attn_sum + head.forward(H)).astype(np.float32)
            H = (H + attn_sum).astype(np.float32)
        if self.ffn is not None:
            H = self.ffn.forward(H)
        return H

    def param_stats(self) -> Tuple[int, int]:
        total = 0
        nonzero = 0
        for h in self.heads:
            t, nz = h.param_stats()
            total += t
            nonzero += nz
        if self.ffn is not None:
            t, nz = self.ffn.param_stats()
            total += t
            nonzero += nz
        return total, nonzero


class DecoderOnlyTransformer:
    """Fixed inference engine for a hand-compiled Decoder-Only Transformer."""

    def __init__(
        self,
        W_E: np.ndarray,  # (vocab_size, d_model) float32
        layers: List[TransformerLayer],
        W_U: np.ndarray,  # (d_model, vocab_size) float32
        b_U: np.ndarray,  # (vocab_size,) float32
    ) -> None:
        self.W_E = W_E.astype(np.float32)
        self.layers = layers
        self.W_U = W_U.astype(np.float32)
        self.b_U = b_U.astype(np.float32)
        self.vocab_size, self.d_model = self.W_E.shape

    def forward(self, tokens: List[int], return_hidden: bool = False):
        """Run standard forward pass on token IDs -> logits (T, vocab_size)."""
        idx = np.asarray(tokens, dtype=np.int64)
        H = self.W_E[idx].copy()  # (T, d_model) float32; NO positional embeddings
        hidden_states = [H.copy()] if return_hidden else None
        for layer in self.layers:
            H = layer.forward(H)
            if return_hidden:
                hidden_states.append(H.copy())
        logits = (H @ self.W_U + self.b_U).astype(np.float32)
        if return_hidden:
            return logits, hidden_states
        return logits

    def next_token_probs(self, tokens: List[int]) -> np.ndarray:
        """Return float64 probability distribution over next token at last position."""
        logits = self.forward(tokens)[-1].astype(np.float64)
        logits = logits - np.max(logits)
        exps = np.exp(logits)
        return exps / np.sum(exps)

    def byte_bpb(self, data: bytes) -> Tuple[float, List[float]]:
        """Compute exact bits-per-byte (bpb) for predicting bytes 0..N-1 from [<BOS>, b0, ..., b_{N-1}]."""
        from .compiler import BOS_TOKEN

        if len(data) == 0:
            return 0.0, []
        tokens = [BOS_TOKEN] + list(data)
        logits = self.forward(tokens)  # (N+1, vocab_size)
        # Restrict distribution to valid byte tokens 0..255 for byte-level language modeling
        byte_logits = logits[:-1, :256].astype(np.float64)
        byte_logits = byte_logits - np.max(byte_logits, axis=-1, keepdims=True)
        log_probs = byte_logits - np.log(np.sum(np.exp(byte_logits), axis=-1, keepdims=True))
        targets = np.asarray(list(data), dtype=np.int64)
        nll_nats = -log_probs[np.arange(len(data)), targets]
        bits_per_pos = (nll_nats / np.log(2.0)).tolist()
        return float(np.mean(bits_per_pos)), bits_per_pos

    def generate_greedy(self, prompt_tokens: List[int], max_new_tokens: int = 128, stop_token: int = 10) -> List[int]:
        """Autoregressive greedy decoding (including silent internal tokens)."""
        tokens = list(prompt_tokens)
        generated: List[int] = []
        for _ in range(max_new_tokens):
            logits = self.forward(tokens)[-1]
            nxt = int(np.argmax(logits))
            tokens.append(nxt)
            generated.append(nxt)
            if nxt == stop_token:
                break
        return generated

    def parameter_summary(self) -> Dict[str, object]:
        total = self.W_E.size + self.W_U.size + self.b_U.size
        nonzero = (
            int(np.count_nonzero(self.W_E))
            + int(np.count_nonzero(self.W_U))
            + int(np.count_nonzero(self.b_U))
        )
        per_layer = []
        for layer in self.layers:
            lt, lnz = layer.param_stats()
            total += lt
            nonzero += lnz
            per_layer.append(
                {
                    "name": layer.name,
                    "heads": len(layer.heads),
                    "total_params": lt,
                    "nonzero_params": lnz,
                    "sparsity_pct": round(100.0 * (1.0 - lnz / max(lt, 1)), 2),
                }
            )
        return {
            "d_model": self.d_model,
            "vocab_size": self.vocab_size,
            "num_layers": len(self.layers),
            "total_heads": sum(len(l.heads) for l in self.layers),
            "total_params": total,
            "nonzero_params": nonzero,
            "sparsity_pct": round(100.0 * (1.0 - nonzero / max(total, 1)), 2),
            "per_layer": per_layer,
        }
