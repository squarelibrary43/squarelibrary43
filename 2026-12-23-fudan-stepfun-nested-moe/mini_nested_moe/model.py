"""Pure-NumPy float32 Sparse MoE Transformer with nested prefix budgets (Eq. 1).

Implements:
- Multi-layer (L=3) causal Transformer with E=16 SwiGLU routed experts per layer, top-k=2 routing
- Always-active shared attention + residual path + LM head
- Strict prefix sub-model M_b retaining S_l(b) = {0, ..., b-1} and corresponding router rows
- Optional width slicing (for Width-Sliced Supernet baseline)
- Exact analytical backprop with per-sample selective gradient masking on W_b (Eq. 7)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import copy
import numpy as np

from .data import ReasoningSample, Vocab, samples_to_arrays, verify_response


def silu(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return x * (1.0 / (1.0 + np.exp(-x_clip)))


def silu_grad(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    sig = 1.0 / (1.0 + np.exp(-x_clip))
    return sig * (1.0 + x * (1.0 - sig))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def rms_norm_forward(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> Tuple[np.ndarray, np.ndarray]:
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    y = x * inv_rms * weight
    return y.astype(np.float32), inv_rms.astype(np.float32)


def rms_norm_backward(
    dy: np.ndarray, x: np.ndarray, weight: np.ndarray, inv_rms: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    # y = x * inv_rms * weight
    d_weight = np.sum(dy * x * inv_rms, axis=tuple(range(dy.ndim - 1)))
    dx_hat = dy * weight
    d = x.shape[-1]
    mean_term = np.mean(dx_hat * x, axis=-1, keepdims=True)
    dx = inv_rms * (dx_hat - x * (inv_rms * inv_rms) * mean_term)
    return dx.astype(np.float32), d_weight.astype(np.float32)


@dataclass
class NestedMoEConfig:
    vocab_size: int = 21
    max_seq_len: int = 24
    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 3
    n_experts: int = 16
    top_k: int = 2
    d_ff: int = 32
    budget_ladder: Tuple[int, ...] = (16, 12, 8, 4)


class NestedMoEModel:
    """Multi-layer Sparse MoE sequence model in pure NumPy float32."""

    def __init__(self, cfg: NestedMoEConfig, seed: int = 42) -> None:
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        d = cfg.d_model
        E = cfg.n_experts
        dff = cfg.d_ff

        self.params: Dict[str, np.ndarray] = {}
        self.params["tok_emb"] = (rng.standard_normal((cfg.vocab_size, d)) * 0.08).astype(np.float32)
        self.params["pos_emb"] = (rng.standard_normal((cfg.max_seq_len, d)) * 0.04).astype(np.float32)

        attn_scale = np.float32(1.0 / np.sqrt(d))
        ff_in_scale = np.float32(1.0 / np.sqrt(d))
        ff_out_scale = np.float32(1.0 / np.sqrt(dff))

        for l in range(cfg.n_layers):
            self.params[f"l{l}.rms1"] = np.ones((d,), dtype=np.float32)
            self.params[f"l{l}.Wq"] = (rng.standard_normal((d, d)) * attn_scale).astype(np.float32)
            self.params[f"l{l}.Wk"] = (rng.standard_normal((d, d)) * attn_scale).astype(np.float32)
            self.params[f"l{l}.Wv"] = (rng.standard_normal((d, d)) * attn_scale).astype(np.float32)
            self.params[f"l{l}.Wo"] = (rng.standard_normal((d, d)) * attn_scale * 0.5).astype(np.float32)

            self.params[f"l{l}.rms2"] = np.ones((d,), dtype=np.float32)
            self.params[f"l{l}.W_router"] = (rng.standard_normal((E, d)) * 0.15).astype(np.float32)
            self.params[f"l{l}.W_gate"] = (rng.standard_normal((E, d, dff)) * ff_in_scale).astype(np.float32)
            self.params[f"l{l}.W_up"] = (rng.standard_normal((E, d, dff)) * ff_in_scale).astype(np.float32)
            self.params[f"l{l}.W_down"] = (rng.standard_normal((E, dff, d)) * ff_out_scale * 0.5).astype(np.float32)

        self.params["rms_final"] = np.ones((d,), dtype=np.float32)
        self.params["W_lm"] = (rng.standard_normal((d, cfg.vocab_size)) * attn_scale).astype(np.float32)
        self.params["b_lm"] = np.zeros((cfg.vocab_size,), dtype=np.float32)

    def clone(self) -> "NestedMoEModel":
        m = NestedMoEModel.__new__(NestedMoEModel)
        m.cfg = copy.deepcopy(self.cfg)
        m.params = {k: v.copy() for k, v in self.params.items()}
        return m

    def routed_expert_bytes(self, budget: Optional[int] = None, width_ratio: float = 1.0) -> int:
        """Exact float32 bytes of routed experts + active router rows for a budget."""
        b = self.cfg.n_experts if budget is None else budget
        d = self.cfg.d_model
        dff = max(1, int(round(self.cfg.d_ff * width_ratio)))
        per_layer_params = b * (3 * d * dff + d)
        return self.cfg.n_layers * per_layer_params * 4

    def total_bytes(self, budget: Optional[int] = None, width_ratio: float = 1.0) -> int:
        b = self.cfg.n_experts if budget is None else budget
        d = self.cfg.d_model
        dff = max(1, int(round(self.cfg.d_ff * width_ratio)))
        shared = (
            self.cfg.vocab_size * d
            + self.cfg.max_seq_len * d
            + self.cfg.n_layers * (2 * d + 4 * d * d)
            + d
            + d * self.cfg.vocab_size
            + self.cfg.vocab_size
        )
        routed = self.cfg.n_layers * b * (3 * d * dff + d)
        return (shared + routed) * 4

    def forward(
        self,
        input_ids: np.ndarray,
        budget: Optional[int] = None,
        active_experts_per_layer: Optional[List[List[int]]] = None,
        width_ratio: float = 1.0,
        return_cache: bool = False,
        collect_moe_inputs: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Forward pass of M_b (Eq. 1).

        Args:
            input_ids: int64 array of shape (B, T)
            budget: prefix budget b in {1..E}; ignored if active_experts_per_layer is given
            active_experts_per_layer: optional explicit list of active expert indices per layer
            width_ratio: fraction of d_ff retained per expert (1.0 for Nested-MoE, <1.0 for width-sliced baseline)
            return_cache: store intermediates for analytical backprop
            collect_moe_inputs: store normalized MoE layer inputs h_{l,t} for Stage 1 recalibration
        """
        B, T = input_ids.shape
        d = self.cfg.d_model
        H = self.cfg.n_heads
        dh = d // H
        k = self.cfg.top_k
        dff_sub = max(1, int(round(self.cfg.d_ff * width_ratio)))

        x = self.params["tok_emb"][input_ids] + self.params["pos_emb"][:T][None, :, :]
        x = x.astype(np.float32)

        causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)

        cache: Dict[str, Any] = {
            "input_ids": input_ids,
            "width_ratio": width_ratio,
            "dff_sub": dff_sub,
            "layers": [],
            "aux_loss": 0.0,
        }
        if collect_moe_inputs:
            cache["moe_inputs"] = []

        for l in range(self.cfg.n_layers):
            if active_experts_per_layer is not None:
                active = np.array(active_experts_per_layer[l], dtype=np.int64)
            else:
                b_l = self.cfg.n_experts if budget is None else budget
                active = np.arange(b_l, dtype=np.int64)
            n_act = len(active)

            # 1. Causal Multi-Head Self-Attention (always active shared path)
            rms1_w = self.params[f"l{l}.rms1"]
            h1, inv_rms1 = rms_norm_forward(x, rms1_w)

            Wq = self.params[f"l{l}.Wq"]
            Wk = self.params[f"l{l}.Wk"]
            Wv = self.params[f"l{l}.Wv"]
            Wo = self.params[f"l{l}.Wo"]

            Q = (h1 @ Wq).reshape(B, T, H, dh).transpose(0, 2, 1, 3)  # (B, H, T, dh)
            K = (h1 @ Wk).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            V = (h1 @ Wv).reshape(B, T, H, dh).transpose(0, 2, 1, 3)

            scale = np.float32(1.0 / np.sqrt(dh))
            scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) * scale + causal_mask[None, None, :, :]
            attn = softmax(scores, axis=-1).astype(np.float32)
            ctx = np.matmul(attn, V).transpose(0, 2, 1, 3).reshape(B, T, d)
            attn_out = ctx @ Wo
            h_mid = x + attn_out

            # 2. Sparse MoE FFN over active experts S_l(b)
            rms2_w = self.params[f"l{l}.rms2"]
            h2, inv_rms2 = rms_norm_forward(h_mid, rms2_w)
            h2_flat = h2.reshape(B * T, d)

            if collect_moe_inputs:
                cache["moe_inputs"].append(h2.copy())

            W_router_act = self.params[f"l{l}.W_router"][active]  # (n_act, d)
            router_logits = h2_flat @ W_router_act.T  # (N, n_act)
            N = B * T

            # Top-k within S_l(b)
            k_eff = min(k, n_act)
            # Deterministic argsort descending for exact tie-breaking
            order = np.argsort(-router_logits, axis=-1, kind="stable")
            topk_local = order[:, :k_eff]  # indices in 0..n_act-1
            topk_logits = np.take_along_axis(router_logits, topk_local, axis=-1)
            topk_gates = softmax(topk_logits, axis=-1).astype(np.float32)  # (N, k_eff)
            topk_experts = active[topk_local]  # global expert ids (N, k_eff)

            # Switch-style auxiliary load-balancing loss (used only during teacher pretraining)
            full_probs = softmax(router_logits, axis=-1)
            mean_probs = np.mean(full_probs, axis=0)
            counts = np.zeros((n_act,), dtype=np.float32)
            np.add.at(counts, topk_local.reshape(-1), 1.0)
            frac_tokens = counts / float(N * k_eff)
            aux_l = float(n_act * np.sum(frac_tokens * mean_probs))
            cache["aux_loss"] += aux_l

            # Compute routed expert outputs
            W_gate = self.params[f"l{l}.W_gate"][:, :, :dff_sub]
            W_up = self.params[f"l{l}.W_up"][:, :, :dff_sub]
            W_down = self.params[f"l{l}.W_down"][:, :dff_sub, :]

            moe_out_flat = np.zeros((N, d), dtype=np.float32)
            expert_caches: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

            for e_local in range(n_act):
                e_global = int(active[e_local])
                tok_idx, slot_idx = np.where(topk_local == e_local)
                if tok_idx.size == 0:
                    continue
                h_e = h2_flat[tok_idx]  # (m, d)
                g_e = topk_gates[tok_idx, slot_idx]  # (m,)
                z_gate = h_e @ W_gate[e_global]  # (m, dff_sub)
                z_up = h_e @ W_up[e_global]      # (m, dff_sub)
                act_gate = silu(z_gate)
                hidden = act_gate * z_up         # (m, dff_sub)
                out_e = hidden @ W_down[e_global]  # (m, d)
                moe_out_flat[tok_idx] += g_e[:, None] * out_e
                if return_cache:
                    expert_caches[e_global] = (tok_idx, slot_idx, h_e, g_e, z_gate, z_up, hidden, out_e)

            x = h_mid + moe_out_flat.reshape(B, T, d)

            if return_cache:
                cache["layers"].append({
                    "x_in": h_mid - attn_out,
                    "h1": h1,
                    "inv_rms1": inv_rms1,
                    "Q": Q,
                    "K": K,
                    "V": V,
                    "attn": attn,
                    "ctx": ctx,
                    "h_mid": h_mid,
                    "h2": h2,
                    "inv_rms2": inv_rms2,
                    "active": active,
                    "router_logits": router_logits,
                    "full_probs": full_probs,
                    "frac_tokens": frac_tokens,
                    "topk_local": topk_local,
                    "topk_experts": topk_experts,
                    "topk_gates": topk_gates,
                    "expert_caches": expert_caches,
                })

        h_final, inv_rms_final = rms_norm_forward(x, self.params["rms_final"])
        logits = h_final @ self.params["W_lm"] + self.params["b_lm"]

        if return_cache:
            cache["x_final"] = x
            cache["h_final"] = h_final
            cache["inv_rms_final"] = inv_rms_final

        return logits.astype(np.float32), cache

    def backward(
        self,
        d_logits: np.ndarray,
        cache: Dict[str, Any],
        aux_coef: float = 0.0,
        overlap_expert_prefix: Optional[int] = None,
        overlap_sample_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Exact analytical backward pass.

        For Stage 2 Eq. (7) selective gradient masking on M_{b'}:
            overlap_expert_prefix = b (the smaller budget)
            overlap_sample_mask   = (1 - v_q) of shape (B,) in {0.0, 1.0}
        When provided, for any routed expert e < overlap_expert_prefix, its weight gradients
        (W_gate[e], W_up[e], W_down[e]) multiply each token's contribution by
        overlap_sample_mask[sample_idx], while leaving input gradients, router gradients,
        shared parameters, and non-overlapping experts (e >= b) completely unmasked.
        """
        input_ids = cache["input_ids"]
        B, T = input_ids.shape
        d = self.cfg.d_model
        H = self.cfg.n_heads
        dh = d // H
        dff_sub = cache["dff_sub"]

        grads: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}

        # LM head
        h_final = cache["h_final"]  # (B, T, d)
        grads["W_lm"] = np.einsum("btd,btv->dv", h_final, d_logits).astype(np.float32)
        grads["b_lm"] = np.sum(d_logits, axis=(0, 1)).astype(np.float32)
        dh_final = d_logits @ self.params["W_lm"].T

        dx, d_rms_final = rms_norm_backward(
            dh_final, cache["x_final"], self.params["rms_final"], cache["inv_rms_final"]
        )
        grads["rms_final"] = d_rms_final

        # Precompute per-token mask if selective masking is active
        tok_overlap_mask: Optional[np.ndarray] = None
        if overlap_expert_prefix is not None and overlap_sample_mask is not None:
            tok_overlap_mask = np.repeat(overlap_sample_mask.astype(np.float32), T)  # (B*T,)

        for l in range(self.cfg.n_layers - 1, -1, -1):
            lc = cache["layers"][l]
            active = lc["active"]
            n_act = len(active)
            N = B * T

            d_moe_out_flat = dx.reshape(N, d)
            dh2_flat = np.zeros((N, d), dtype=np.float32)
            d_topk_gates = np.zeros_like(lc["topk_gates"])

            W_gate_full = self.params[f"l{l}.W_gate"]
            W_up_full = self.params[f"l{l}.W_up"]
            W_down_full = self.params[f"l{l}.W_down"]

            for e_global, ec in lc["expert_caches"].items():
                tok_idx, slot_idx, h_e, g_e, z_gate, z_up, hidden, out_e = ec
                dy_e = d_moe_out_flat[tok_idx]  # (m, d)

                # Gradient to gate (ALWAYS unmasked per Eq. 7)
                d_topk_gates[tok_idx, slot_idx] += np.sum(dy_e * out_e, axis=-1)

                # Gradient flowing into expert output
                dout_e = dy_e * g_e[:, None]  # (m, d)
                dhidden = dout_e @ W_down_full[e_global, :dff_sub, :].T  # (m, dff_sub)
                dact_gate = dhidden * z_up
                dz_up = dhidden * silu(z_gate)
                dz_gate = dact_gate * silu_grad(z_gate)

                # Input gradient to h2 (ALWAYS unmasked per Eq. 7)
                dh2_flat[tok_idx] += (
                    dz_gate @ W_gate_full[e_global, :, :dff_sub].T
                    + dz_up @ W_up_full[e_global, :, :dff_sub].T
                )

                # Weight gradients: selectively masked if e_global < overlap_expert_prefix
                if tok_overlap_mask is not None and e_global < overlap_expert_prefix:
                    m_w = tok_overlap_mask[tok_idx][:, None]  # (m, 1)
                    grads[f"l{l}.W_down"][e_global, :dff_sub, :] += (hidden * m_w).T @ dout_e
                    grads[f"l{l}.W_gate"][e_global, :, :dff_sub] += (h_e * m_w).T @ dz_gate
                    grads[f"l{l}.W_up"][e_global, :, :dff_sub] += (h_e * m_w).T @ dz_up
                else:
                    grads[f"l{l}.W_down"][e_global, :dff_sub, :] += hidden.T @ dout_e
                    grads[f"l{l}.W_gate"][e_global, :, :dff_sub] += h_e.T @ dz_gate
                    grads[f"l{l}.W_up"][e_global, :, :dff_sub] += h_e.T @ dz_up

            # Backprop through top-k softmax gates to router logits
            topk_gates = lc["topk_gates"]
            dot_g = np.sum(d_topk_gates * topk_gates, axis=-1, keepdims=True)
            d_topk_logits = topk_gates * (d_topk_gates - dot_g)  # (N, k_eff)

            d_router_logits = np.zeros((N, n_act), dtype=np.float32)
            np.add.at(
                d_router_logits,
                (np.repeat(np.arange(N), topk_gates.shape[1]), lc["topk_local"].reshape(-1)),
                d_topk_logits.reshape(-1),
            )

            # Optional Switch aux load-balancing gradient (during teacher pretraining)
            if aux_coef > 0.0:
                full_probs = lc["full_probs"]
                frac_tokens = lc["frac_tokens"]
                d_probs = (aux_coef * n_act / float(N)) * frac_tokens[None, :]  # (1, n_act)
                dot_p = np.sum(d_probs * full_probs, axis=-1, keepdims=True)
                d_router_logits += full_probs * (d_probs - dot_p)

            h2_flat = lc["h2"].reshape(N, d)
            W_router_act = self.params[f"l{l}.W_router"][active]
            grads[f"l{l}.W_router"][active] += d_router_logits.T @ h2_flat
            dh2_flat += d_router_logits @ W_router_act

            dh_mid_from_moe, d_rms2 = rms_norm_backward(
                dh2_flat.reshape(B, T, d), lc["h_mid"], self.params[f"l{l}.rms2"], lc["inv_rms2"]
            )
            grads[f"l{l}.rms2"] += d_rms2
            dh_mid = dx + dh_mid_from_moe

            # Backprop through Causal Self-Attention
            d_attn_out = dh_mid
            grads[f"l{l}.Wo"] += np.einsum("btd,bte->de", lc["ctx"], d_attn_out)
            d_ctx = d_attn_out @ self.params[f"l{l}.Wo"].T
            d_ctx_h = d_ctx.reshape(B, T, H, dh).transpose(0, 2, 1, 3)  # (B, H, T, dh)

            attn = lc["attn"]
            Q, K, V = lc["Q"], lc["K"], lc["V"]
            d_attn = np.matmul(d_ctx_h, V.transpose(0, 1, 3, 2))
            d_V = np.matmul(attn.transpose(0, 1, 3, 2), d_ctx_h)

            dot_a = np.sum(d_attn * attn, axis=-1, keepdims=True)
            d_scores = attn * (d_attn - dot_a) * np.float32(1.0 / np.sqrt(dh))

            d_Q = np.matmul(d_scores, K)
            d_K = np.matmul(d_scores.transpose(0, 1, 3, 2), Q)

            d_Q_flat = d_Q.transpose(0, 2, 1, 3).reshape(B, T, d)
            d_K_flat = d_K.transpose(0, 2, 1, 3).reshape(B, T, d)
            d_V_flat = d_V.transpose(0, 2, 1, 3).reshape(B, T, d)

            h1 = lc["h1"]
            grads[f"l{l}.Wq"] += np.einsum("btd,bte->de", h1, d_Q_flat)
            grads[f"l{l}.Wk"] += np.einsum("btd,bte->de", h1, d_K_flat)
            grads[f"l{l}.Wv"] += np.einsum("btd,bte->de", h1, d_V_flat)

            dh1 = (
                d_Q_flat @ self.params[f"l{l}.Wq"].T
                + d_K_flat @ self.params[f"l{l}.Wk"].T
                + d_V_flat @ self.params[f"l{l}.Wv"].T
            )
            dx_from_attn, d_rms1 = rms_norm_backward(
                dh1, lc["x_in"], self.params[f"l{l}.rms1"], lc["inv_rms1"]
            )
            grads[f"l{l}.rms1"] += d_rms1
            dx = dh_mid + dx_from_attn

        # Embeddings
        np.add.at(grads["tok_emb"], input_ids, dx)
        grads["pos_emb"][:T] += np.sum(dx, axis=0)
        return grads

    def generate_greedy(
        self,
        prompts: Sequence[Sequence[int]],
        max_new_tokens: int,
        eos_id: int,
        budget: Optional[int] = None,
        active_experts_per_layer: Optional[List[List[int]]] = None,
        width_ratio: float = 1.0,
    ) -> List[List[int]]:
        """Batched greedy autoregressive generation for prompts of equal length."""
        cur = np.array(prompts, dtype=np.int64)
        B = cur.shape[0]
        generated: List[List[int]] = [[] for _ in range(B)]
        finished = np.zeros((B,), dtype=bool)

        for _ in range(max_new_tokens):
            logits, _ = self.forward(
                cur,
                budget=budget,
                active_experts_per_layer=active_experts_per_layer,
                width_ratio=width_ratio,
                return_cache=False,
            )
            next_tok = np.argmax(logits[:, -1, :], axis=-1)
            for i in range(B):
                if not finished[i]:
                    t_id = int(next_tok[i])
                    generated[i].append(t_id)
                    if t_id == eos_id:
                        finished[i] = True
            if bool(np.all(finished)):
                break
            cur = np.concatenate([cur, next_tok[:, None]], axis=1)
        return generated


class AdamW:
    """Simple pure-NumPy AdamW optimizer."""

    def __init__(
        self,
        params: Dict[str, np.ndarray],
        lr: float = 3e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
    ) -> None:
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.grad_clip = grad_clip
        self.step_num = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray], lr: Optional[float] = None) -> None:
        self.step_num += 1
        cur_lr = self.lr if lr is None else lr

        # Global gradient norm clip
        total_sq = 0.0
        for g in grads.values():
            total_sq += float(np.sum(g * g))
        norm = np.sqrt(total_sq)
        clip_coef = min(1.0, self.grad_clip / (norm + 1e-6))

        bc1 = 1.0 - (self.b1 ** self.step_num)
        bc2 = 1.0 - (self.b2 ** self.step_num)

        for k, p in params.items():
            g = grads[k] * clip_coef
            self.m[k] = self.b1 * self.m[k] + (1.0 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1.0 - self.b2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            if self.wd > 0.0 and p.ndim >= 2:
                p *= (1.0 - cur_lr * self.wd)
            p -= cur_lr * m_hat / (np.sqrt(v_hat) + self.eps)


def cross_entropy_loss_and_grad(
    logits: np.ndarray, targets: np.ndarray, mask: np.ndarray
) -> Tuple[float, np.ndarray]:
    """Masked cross-entropy loss over response tokens."""
    B, T, V = logits.shape
    probs = softmax(logits, axis=-1)
    idx_b = np.arange(B)[:, None]
    idx_t = np.arange(T)[None, :]
    p_true = np.clip(probs[idx_b, idx_t, targets], 1e-9, 1.0)
    denom = float(np.sum(mask)) + 1e-9
    loss = float(-np.sum(np.log(p_true) * mask) / denom)

    d_logits = probs.copy()
    d_logits[idx_b, idx_t, targets] -= 1.0
    d_logits *= (mask[:, :, None] / denom)
    return loss, d_logits.astype(np.float32)


def train_teacher(
    model: NestedMoEModel,
    train_samples: List[ReasoningSample],
    vocab: Vocab,
    steps: int = 380,
    batch_size: int = 64,
    lr: float = 4e-3,
    aux_coef: float = 0.03,
    seed: int = 123,
) -> Dict[str, float]:
    """Pretrain full-capacity teacher MoE T_0 (E=16, k=2) on reasoning closure task."""
    input_ids, target_ids, resp_mask, _ = samples_to_arrays(train_samples, vocab)
    N = input_ids.shape[0]
    rng = np.random.default_rng(seed)
    opt = AdamW(model.params, lr=lr, weight_decay=1e-4, grad_clip=1.5)

    first_loss = 0.0
    last_loss = 0.0
    for step in range(steps):
        idx = rng.integers(0, N, size=batch_size)
        logits, cache = model.forward(input_ids[idx], return_cache=True)
        loss, d_logits = cross_entropy_loss_and_grad(logits, target_ids[idx], resp_mask[idx])
        if step == 0:
            first_loss = loss
        last_loss = loss
        grads = model.backward(d_logits, cache, aux_coef=aux_coef)
        # Cosine LR decay
        cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * step / max(1, steps))))
        opt.step(model.params, grads, lr=float(cur_lr))

    return {"first_loss": float(first_loss), "final_loss": float(last_loss), "steps": steps}


def evaluate_model(
    model: NestedMoEModel,
    samples: List[ReasoningSample],
    vocab: Vocab,
    budget: Optional[int] = None,
    active_experts_per_layer: Optional[List[List[int]]] = None,
    width_ratio: float = 1.0,
) -> Dict[str, float]:
    """Evaluate exact-match accuracy and reasoning closure rate via greedy generation."""
    prompts = [s.prompt_ids for s in samples]
    max_new = len(samples[0].response_ids) + 2
    preds = model.generate_greedy(
        prompts,
        max_new_tokens=max_new,
        eos_id=vocab.eos_id,
        budget=budget,
        active_experts_per_layer=active_experts_per_layer,
        width_ratio=width_ratio,
    )
    n_correct = 0
    n_closed = 0
    for pred, sample in zip(preds, samples):
        ok, closed = verify_response(pred, sample, vocab)
        n_correct += int(ok)
        n_closed += int(closed)
    n = len(samples)
    return {
        "exact_match": n_correct / n,
        "closure_rate": n_closed / n,
        "n_correct": n_correct,
        "n_closed": n_closed,
        "n_total": n,
    }
