"""Pure-NumPy dense Causal Transformer with BitNet/Puli-style Ternary QAT (STE), Q4 PTQ, Q8 KV cache, and packed 2-bit / 5-trit export."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .data import BOS_ID, EOS_ID, PAD_ID, VOCAB
from .ternary import (
    absmean_ternary_quant,
    int4_group_quant,
    pack_2bit,
    pack_5trit,
    q8_kv_quant_dequant,
    ternary_linear_addsub,
    ternary_sparsity_stats,
    unpack_2bit,
    unpack_5trit,
)


@dataclass
class ModelConfig:
    vocab_size: int = len(VOCAB)
    max_seq_len: int = 40
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 192
    eps: float = 1e-5


def rmsnorm_forward(x: np.ndarray, g: np.ndarray, eps: float) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    x_hat = x * inv_rms
    return x_hat * g, (x_hat, inv_rms)


def rmsnorm_backward(dy: np.ndarray, g: np.ndarray, cache: Tuple[np.ndarray, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    x_hat, inv_rms = cache
    dg = np.sum(dy * x_hat, axis=tuple(range(dy.ndim - 1)))
    dx_hat = dy * g
    mean_dot = np.mean(dx_hat * x_hat, axis=-1, keepdims=True)
    dx = inv_rms * (dx_hat - x_hat * mean_dot)
    return dx, dg


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


class MiniPuliLM:
    """Pure-NumPy Causal Transformer supporting FP32/FP16, PTQ INT4, PTQ Ternary, and STE QAT Ternary."""

    def __init__(self, cfg: ModelConfig, seed: int = 42):
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        D = cfg.d_model
        F = cfg.d_ff
        V = cfg.vocab_size
        T = cfg.max_seq_len

        self.params: Dict[str, np.ndarray] = {
            "tok_emb": (rng.standard_normal((V, D)) * 0.04).astype(np.float32),
            "pos_emb": (rng.standard_normal((T, D)) * 0.02).astype(np.float32),
            "ln_f": np.ones(D, dtype=np.float32),
            "lm_head": (rng.standard_normal((V, D)) * (1.0 / np.sqrt(D))).astype(np.float32),
        }

        self.ternary_linear_names: List[str] = []
        for l in range(cfg.n_layers):
            self.params[f"l{l}.ln1"] = np.ones(D, dtype=np.float32)
            self.params[f"l{l}.ln2"] = np.ones(D, dtype=np.float32)
            scale_att = 1.0 / np.sqrt(D)
            scale_ff = 1.0 / np.sqrt(D)
            scale_down = 1.0 / np.sqrt(F)
            for name, shape, sc in [
                (f"l{l}.wq", (D, D), scale_att),
                (f"l{l}.wk", (D, D), scale_att),
                (f"l{l}.wv", (D, D), scale_att),
                (f"l{l}.wo", (D, D), scale_att),
                (f"l{l}.w_gate", (F, D), scale_ff),
                (f"l{l}.w_up", (F, D), scale_ff),
                (f"l{l}.w_down", (D, F), scale_down),
            ]:
                self.params[name] = (rng.standard_normal(shape) * sc).astype(np.float32)
                self.ternary_linear_names.append(name)

        # Optional packed-weight cache for multiplication-free inference
        self.packed_ternary: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None

    def clone(self) -> "MiniPuliLM":
        other = MiniPuliLM(self.cfg, seed=0)
        other.params = {k: v.copy() for k, v in self.params.items()}
        if self.packed_ternary is not None:
            other.packed_ternary = {k: (q.copy(), s.copy()) for k, (q, s) in self.packed_ternary.items()}
        return other

    def _linear_weight(self, name: str, quant_mode: str) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, np.ndarray]]]:
        w = self.params[name]
        if quant_mode == "fp32" or name not in self.ternary_linear_names:
            return w, None
        if quant_mode == "fp16":
            return w.astype(np.float16).astype(np.float32), None
        if quant_mode == "ternary":
            if self.packed_ternary is not None and name in self.packed_ternary:
                q, scale = self.packed_ternary[name]
                return q.astype(np.float32) * scale, (q, scale)
            q, scale, w_hat = absmean_ternary_quant(w)
            return w_hat, (q, scale)
        if quant_mode == "int4":
            _, _, w_hat = int4_group_quant(w, group_size=16)
            return w_hat, None
        raise ValueError(f"Unknown quant_mode: {quant_mode}")

    def _linear_fwd(self, x: np.ndarray, name: str, quant_mode: str, use_addsub: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        w_eff, qs = self._linear_weight(name, quant_mode)
        if use_addsub and qs is not None:
            q, scale = qs
            y = ternary_linear_addsub(x, q, scale)
        else:
            y = x @ w_eff.T
        return y, w_eff

    def forward(
        self,
        tokens: np.ndarray,
        quant_mode: str = "fp32",
        q8_kv: bool = False,
        use_addsub: bool = False,
        need_cache: bool = False,
    ) -> Tuple[np.ndarray, Optional[dict]]:
        """Forward pass.

        Args:
            tokens: int array of shape (B, T).
        Returns:
            logits: float32 array of shape (B, T, V).
            cache: dict for backward if need_cache else None.
        """
        B, T = tokens.shape
        D = self.cfg.d_model
        H = self.cfg.n_heads
        dh = D // H

        x = self.params["tok_emb"][tokens] + self.params["pos_emb"][:T][None, :, :]
        causal_mask = np.triu(np.ones((T, T), dtype=bool), k=1)[None, None, :, :]

        layer_caches = []
        for l in range(self.cfg.n_layers):
            h1, ln1_c = rmsnorm_forward(x, self.params[f"l{l}.ln1"], self.cfg.eps)
            q_lin, wq_eff = self._linear_fwd(h1, f"l{l}.wq", quant_mode, use_addsub)
            k_lin, wk_eff = self._linear_fwd(h1, f"l{l}.wk", quant_mode, use_addsub)
            v_lin, wv_eff = self._linear_fwd(h1, f"l{l}.wv", quant_mode, use_addsub)

            if q8_kv:
                k_lin = q8_kv_quant_dequant(k_lin)
                v_lin = q8_kv_quant_dequant(v_lin)

            q = q_lin.reshape(B, T, H, dh).transpose(0, 2, 1, 3)  # (B, H, T, dh)
            k = k_lin.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            v = v_lin.reshape(B, T, H, dh).transpose(0, 2, 1, 3)

            scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(dh)
            scores = np.where(causal_mask, -1e9, scores)
            attn = softmax(scores, axis=-1)
            ctx = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
            att_out, wo_eff = self._linear_fwd(ctx, f"l{l}.wo", quant_mode, use_addsub)
            x_mid = x + att_out

            h2, ln2_c = rmsnorm_forward(x_mid, self.params[f"l{l}.ln2"], self.cfg.eps)
            u, wg_eff = self._linear_fwd(h2, f"l{l}.w_gate", quant_mode, use_addsub)
            v_ff, wu_eff = self._linear_fwd(h2, f"l{l}.w_up", quant_mode, use_addsub)
            sig_u = sigmoid(u)
            silu_u = u * sig_u
            ff_hid = silu_u * v_ff
            ff_out, wd_eff = self._linear_fwd(ff_hid, f"l{l}.w_down", quant_mode, use_addsub)
            x_next = x_mid + ff_out

            if need_cache:
                layer_caches.append(
                    {
                        "ln1_c": ln1_c,
                        "h1": h1,
                        "q": q,
                        "k": k,
                        "v": v,
                        "attn": attn,
                        "ctx": ctx,
                        "wq_eff": wq_eff,
                        "wk_eff": wk_eff,
                        "wv_eff": wv_eff,
                        "wo_eff": wo_eff,
                        "ln2_c": ln2_c,
                        "h2": h2,
                        "u": u,
                        "sig_u": sig_u,
                        "silu_u": silu_u,
                        "v_ff": v_ff,
                        "ff_hid": ff_hid,
                        "wg_eff": wg_eff,
                        "wu_eff": wu_eff,
                        "wd_eff": wd_eff,
                    }
                )
            x = x_next

        h_f, lnf_c = rmsnorm_forward(x, self.params["ln_f"], self.cfg.eps)
        w_head = self.params["lm_head"].astype(np.float16).astype(np.float32) if quant_mode == "fp16" else self.params["lm_head"]
        logits = h_f @ w_head.T

        if not need_cache:
            return logits, None
        return logits, {"tokens": tokens, "layer_caches": layer_caches, "lnf_c": lnf_c, "h_f": h_f, "w_head": w_head}

    def backward(self, dlogits: np.ndarray, cache: dict) -> Dict[str, np.ndarray]:
        """Exact analytic backprop (with Straight-Through Estimator for quantized Linear weights)."""
        tokens = cache["tokens"]
        B, T = tokens.shape
        D = self.cfg.d_model
        H = self.cfg.n_heads
        dh = D // H

        grads: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}

        h_f = cache["h_f"]
        w_head = cache["w_head"]
        grads["lm_head"] += dlogits.reshape(-1, self.cfg.vocab_size).T @ h_f.reshape(-1, D)
        dh_f = dlogits @ w_head
        dx, dln_f = rmsnorm_backward(dh_f, self.params["ln_f"], cache["lnf_c"])
        grads["ln_f"] += dln_f

        for l in reversed(range(self.cfg.n_layers)):
            lc = cache["layer_caches"][l]

            # FFN residual
            dff_out = dx
            grads[f"l{l}.w_down"] += dff_out.reshape(-1, D).T @ lc["ff_hid"].reshape(-1, self.cfg.d_ff)
            dff_hid = dff_out @ lc["wd_eff"]

            du_silu = dff_hid * lc["v_ff"]
            dv_ff = dff_hid * lc["silu_u"]
            dsig = lc["sig_u"] * (1.0 + lc["u"] * (1.0 - lc["sig_u"]))
            du = du_silu * dsig

            h2_flat = lc["h2"].reshape(-1, D)
            grads[f"l{l}.w_gate"] += du.reshape(-1, self.cfg.d_ff).T @ h2_flat
            grads[f"l{l}.w_up"] += dv_ff.reshape(-1, self.cfg.d_ff).T @ h2_flat
            dh2 = du @ lc["wg_eff"] + dv_ff @ lc["wu_eff"]

            dx_mid_ff, dln2 = rmsnorm_backward(dh2, self.params[f"l{l}.ln2"], lc["ln2_c"])
            grads[f"l{l}.ln2"] += dln2
            dx_mid = dx + dx_mid_ff

            # Attention residual
            datt_out = dx_mid
            grads[f"l{l}.wo"] += datt_out.reshape(-1, D).T @ lc["ctx"].reshape(-1, D)
            dctx = (datt_out @ lc["wo_eff"]).reshape(B, T, H, dh).transpose(0, 2, 1, 3)

            attn = lc["attn"]
            q, k, v = lc["q"], lc["k"], lc["v"]
            dattn = dctx @ v.transpose(0, 1, 3, 2)
            dv = attn.transpose(0, 1, 3, 2) @ dctx

            # Softmax backward
            dot = np.sum(dattn * attn, axis=-1, keepdims=True)
            dscores = attn * (dattn - dot) / np.sqrt(dh)

            dq = dscores @ k
            dk = dscores.transpose(0, 1, 3, 2) @ q

            dq_lin = dq.transpose(0, 2, 1, 3).reshape(B, T, D)
            dk_lin = dk.transpose(0, 2, 1, 3).reshape(B, T, D)
            dv_lin = dv.transpose(0, 2, 1, 3).reshape(B, T, D)

            h1_flat = lc["h1"].reshape(-1, D)
            grads[f"l{l}.wq"] += dq_lin.reshape(-1, D).T @ h1_flat
            grads[f"l{l}.wk"] += dk_lin.reshape(-1, D).T @ h1_flat
            grads[f"l{l}.wv"] += dv_lin.reshape(-1, D).T @ h1_flat

            dh1 = dq_lin @ lc["wq_eff"] + dk_lin @ lc["wk_eff"] + dv_lin @ lc["wv_eff"]
            dx_att, dln1 = rmsnorm_backward(dh1, self.params[f"l{l}.ln1"], lc["ln1_c"])
            grads[f"l{l}.ln1"] += dln1
            dx = dx_mid + dx_att

        np.add.at(grads["tok_emb"], tokens, dx)
        grads["pos_emb"][:T] += np.sum(dx, axis=0)
        return grads

    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 24,
        quant_mode: str = "fp32",
        q8_kv: bool = False,
        use_addsub: bool = False,
    ) -> List[int]:
        ids = list(prompt_ids)
        for _ in range(max_new_tokens):
            if len(ids) >= self.cfg.max_seq_len:
                break
            inp = np.array([ids], dtype=np.int64)
            logits, _ = self.forward(inp, quant_mode=quant_mode, q8_kv=q8_kv, use_addsub=use_addsub, need_cache=False)
            next_id = int(np.argmax(logits[0, -1]))
            ids.append(next_id)
            if next_id == EOS_ID:
                break
        return ids[len(prompt_ids) :]

    def generate_batch(
        self,
        prompts: List[List[int]],
        max_new_tokens: int = 24,
        quant_mode: str = "fp32",
        q8_kv: bool = False,
        use_addsub: bool = False,
    ) -> List[List[int]]:
        """Greedy batch decoding grouped by prompt length for fast CPU evaluation."""
        by_len: Dict[int, List[Tuple[int, List[int]]]] = {}
        for idx, p in enumerate(prompts):
            by_len.setdefault(len(p), []).append((idx, p))

        outputs: List[List[int]] = [[] for _ in prompts]
        for plen, group in by_len.items():
            B = len(group)
            seq = np.array([p for _, p in group], dtype=np.int64)
            finished = np.zeros(B, dtype=bool)
            steps = min(max_new_tokens, self.cfg.max_seq_len - plen)
            for _ in range(steps):
                logits, _ = self.forward(seq, quant_mode=quant_mode, q8_kv=q8_kv, use_addsub=use_addsub, need_cache=False)
                nxt = np.argmax(logits[:, -1, :], axis=-1).astype(np.int64)
                nxt = np.where(finished, PAD_ID, nxt)
                seq = np.concatenate([seq, nxt[:, None]], axis=1)
                finished |= nxt == EOS_ID
                if np.all(finished):
                    break
            for row_i, (orig_i, _) in enumerate(group):
                outputs[orig_i] = seq[row_i, plen:].tolist()
        return outputs

    def parameter_breakdown(self) -> Dict[str, int]:
        ternary_params = sum(int(self.params[k].size) for k in self.ternary_linear_names)
        other_params = sum(int(v.size) for k, v in self.params.items() if k not in self.ternary_linear_names)
        return {
            "total_params": ternary_params + other_params,
            "ternary_linear_params": ternary_params,
            "non_ternary_params": other_params,
            "ternary_share_pct": round(100.0 * ternary_params / (ternary_params + other_params), 2),
        }

    def sparsity_report(self) -> Dict[str, dict]:
        per_layer = {}
        total_neg = total_zero = total_pos = total_all = 0
        for name in self.ternary_linear_names:
            q, _, _ = absmean_ternary_quant(self.params[name])
            st = ternary_sparsity_stats(q)
            per_layer[name] = st
            total_neg += int(np.sum(q == -1))
            total_zero += int(np.sum(q == 0))
            total_pos += int(np.sum(q == 1))
            total_all += int(q.size)
        return {
            "overall": {
                "total": total_all,
                "neg_frac": total_neg / total_all,
                "zero_frac": total_zero / total_all,
                "pos_frac": total_pos / total_all,
            },
            "per_tensor": per_layer,
        }

    # --- Binary checkpoint export & load ---
    def export_fp16(self, path: str) -> int:
        """Export all weights in FP16 binary format and return exact byte size."""
        meta = {
            "format": "fp16",
            "cfg": self.cfg.__dict__,
            "tensors": {k: list(v.shape) for k, v in self.params.items()},
        }
        header = json.dumps(meta).encode("utf-8")
        payload = bytearray()
        payload += struct.pack("<I", len(header)) + header
        for k, v in self.params.items():
            payload += v.astype(np.float16).tobytes()
        with open(path, "wb") as f:
            f.write(payload)
        return len(payload)

    def export_q4(self, path: str, group_size: int = 16) -> int:
        """Export linear weights in 4-bit packed Q4 (2 weights/byte + FP16 group scales), others FP16."""
        meta = {
            "format": "q4",
            "group_size": group_size,
            "cfg": self.cfg.__dict__,
            "tensors": {k: list(v.shape) for k, v in self.params.items()},
        }
        header = json.dumps(meta).encode("utf-8")
        payload = bytearray()
        payload += struct.pack("<I", len(header)) + header
        for k, v in self.params.items():
            if k in self.ternary_linear_names:
                q, sc, _ = int4_group_quant(v, group_size=group_size)
                # Pack two 4-bit signed values (shifted by +8 -> 0..15) per byte
                u = (q.reshape(-1) + 8).astype(np.uint8)
                if u.size % 2:
                    u = np.pad(u, (0, 1), constant_values=8)
                packed = ((u[0::2] & 0x0F) | ((u[1::2] & 0x0F) << 4)).astype(np.uint8).tobytes()
                sc_bytes = sc.astype(np.float16).tobytes()
                payload += struct.pack("<II", len(packed), len(sc_bytes)) + packed + sc_bytes
            else:
                b = v.astype(np.float16).tobytes()
                payload += struct.pack("<I", len(b)) + b
        with open(path, "wb") as f:
            f.write(payload)
        return len(payload)

    def export_ternary(self, path: str, packing: str = "2bit") -> int:
        """Export ternary linear weights in 2-bit (8x) or 5-trit/byte (10x) packed format + FP16 scales."""
        if packing not in ("2bit", "5trit"):
            raise ValueError(f"Unsupported packing: {packing}")
        packer = pack_2bit if packing == "2bit" else pack_5trit
        meta = {
            "format": f"puli_{packing}",
            "packing": packing,
            "cfg": self.cfg.__dict__,
            "ternary_linear_names": self.ternary_linear_names,
            "tensors": {k: list(v.shape) for k, v in self.params.items()},
        }
        header = json.dumps(meta).encode("utf-8")
        payload = bytearray()
        payload += struct.pack("<I", len(header)) + header
        for k, v in self.params.items():
            if k in self.ternary_linear_names:
                q, scale, _ = absmean_ternary_quant(v)
                p_bytes = packer(q)
                s_bytes = scale.astype(np.float16).tobytes()
                payload += struct.pack("<II", len(p_bytes), len(s_bytes)) + p_bytes + s_bytes
            else:
                b = v.astype(np.float16).tobytes()
                payload += struct.pack("<I", len(b)) + b
        with open(path, "wb") as f:
            f.write(payload)
        return len(payload)

    @classmethod
    def load_ternary(cls, path: str) -> "MiniPuliLM":
        """Load a packed .puli2b or .puli5t checkpoint back into a runnable MiniPuliLM."""
        with open(path, "rb") as f:
            raw = f.read()
        (hdr_len,) = struct.unpack_from("<I", raw, 0)
        offset = 4
        meta = json.loads(raw[offset : offset + hdr_len].decode("utf-8"))
        offset += hdr_len

        cfg = ModelConfig(**meta["cfg"])
        model = cls(cfg, seed=0)
        packing = meta["packing"]
        unpacker = unpack_2bit if packing == "2bit" else unpack_5trit
        ternary_set = set(meta["ternary_linear_names"])
        packed_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        for k, shape in meta["tensors"].items():
            if k in ternary_set:
                p_len, s_len = struct.unpack_from("<II", raw, offset)
                offset += 8
                p_bytes = raw[offset : offset + p_len]
                offset += p_len
                s_bytes = raw[offset : offset + s_len]
                offset += s_len
                q = unpacker(p_bytes, tuple(shape))
                scale = np.frombuffer(s_bytes, dtype=np.float16).astype(np.float32).reshape(shape[0], 1)
                packed_cache[k] = (q, scale)
                model.params[k] = q.astype(np.float32) * scale
            else:
                (b_len,) = struct.unpack_from("<I", raw, offset)
                offset += 4
                arr = np.frombuffer(raw[offset : offset + b_len], dtype=np.float16).astype(np.float32).reshape(tuple(shape))
                offset += b_len
                model.params[k] = arr.copy()

        model.packed_ternary = packed_cache
        return model
