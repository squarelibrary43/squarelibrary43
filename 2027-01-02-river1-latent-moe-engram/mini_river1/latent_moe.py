"""All-Layer Latent MoE with Loss-Free FP32 Histogram Routing.

River-1-Base's MoE design:
1. Full-width router reads d_model state to pick top-k of E SwiGLU experts.
2. Separate latent projection compresses tokens from d_model -> d_latent (d_model/2)
   before expert execution, cutting all-to-all dispatch bandwidth by 2.0x.
3. Shared expert runs in parallel for universal capacity.
4. Loss-Free Routing: zero auxiliary loss; after each step, updates per-expert
   selection biases in FP32 from the global expert load histogram.
"""

from __future__ import annotations
import numpy as np


def _silu(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_clip = np.clip(x, -30.0, 30.0)
    sig = 1.0 / (1.0 + np.exp(-x_clip))
    return x * sig, sig


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


class LatentMoE:
    """Sparse Latent-Space SwiGLU MoE with Shared Expert and Loss-Free Routing."""

    def __init__(
        self,
        d_model: int,
        d_latent: int,
        n_experts: int = 16,
        top_k: int = 2,
        d_expert_hidden: int = 48,
        use_latent_moe: bool = True,
        routing_mode: str = "loss_free",
        bias_lr: float = 0.05,
        aux_loss_coef: float = 0.05,
        rng: np.random.Generator | None = None,
    ):
        self.d_model = d_model
        self.use_latent_moe = use_latent_moe
        self.d_exec = d_latent if use_latent_moe else d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.d_hidden = d_expert_hidden
        self.routing_mode = routing_mode
        self.bias_lr = bias_lr
        self.aux_loss_coef = aux_loss_coef
        rng = rng or np.random.default_rng(0)

        # Full-width router in FP64 (mirrors River-1 FP32 router precision)
        self.W_router = rng.normal(0.0, 1.0 / np.sqrt(d_model), (d_model, n_experts)).astype(np.float64)
        # Non-differentiable load-balancing bias updated from global histogram
        self.routing_bias = np.zeros(n_experts, dtype=np.float64)

        # Latent compression & decompression projections
        if self.use_latent_moe:
            self.W_lat_down = rng.normal(0.0, 1.0 / np.sqrt(d_model), (d_model, self.d_exec)).astype(np.float64)
            self.W_lat_up = rng.normal(0.0, 1.0 / np.sqrt(self.d_exec), (self.d_exec, d_model)).astype(np.float64)
        else:
            self.W_lat_down = None
            self.W_lat_up = None

        # Routed SwiGLU experts operating in d_exec space
        s_in = 1.0 / np.sqrt(self.d_exec)
        s_out = 1.0 / np.sqrt(d_expert_hidden)
        self.E_w1 = rng.normal(0.0, s_in, (n_experts, self.d_exec, d_expert_hidden)).astype(np.float64)
        self.E_w3 = rng.normal(0.0, s_in, (n_experts, self.d_exec, d_expert_hidden)).astype(np.float64)
        self.E_w2 = rng.normal(0.0, s_out, (n_experts, d_expert_hidden, self.d_exec)).astype(np.float64)

        # Shared SwiGLU expert operating on full d_model
        s_sh_in = 1.0 / np.sqrt(d_model)
        self.S_w1 = rng.normal(0.0, s_sh_in, (d_model, d_expert_hidden)).astype(np.float64)
        self.S_w3 = rng.normal(0.0, s_sh_in, (d_model, d_expert_hidden)).astype(np.float64)
        self.S_w2 = rng.normal(0.0, s_out, (d_expert_hidden, d_model)).astype(np.float64)

        self.grads: dict[str, np.ndarray] = {}
        self._cache: dict = {}
        self.last_load_histogram = np.zeros(n_experts, dtype=np.float64)
        self.last_aux_loss = 0.0

    def params(self) -> dict[str, np.ndarray]:
        p = {
            "W_router": self.W_router,
            "E_w1": self.E_w1,
            "E_w3": self.E_w3,
            "E_w2": self.E_w2,
            "S_w1": self.S_w1,
            "S_w3": self.S_w3,
            "S_w2": self.S_w2,
        }
        if self.use_latent_moe:
            p["W_lat_down"] = self.W_lat_down
            p["W_lat_up"] = self.W_lat_up
        return p

    def zero_grad(self) -> None:
        self.grads = {k: np.zeros_like(v) for k, v in self.params().items()}

    def dispatch_bytes_per_token(self, bytes_per_elem: int = 2) -> int:
        """All-to-all dispatch + combine payload per token per top-k route."""
        return 2 * self.top_k * self.d_exec * bytes_per_elem

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """x: [B, T, D] -> (out [B, T, D], aux_loss)."""
        B, T, D = x.shape
        N = B * T
        x_flat = x.reshape(N, D)

        # 1. Router reads full d_model state
        raw_logits = x_flat @ self.W_router  # [N, E]
        if self.routing_mode == "loss_free":
            select_scores = raw_logits + self.routing_bias[None, :]
        else:
            select_scores = raw_logits

        # Select top-k experts per token
        top_idx = np.argpartition(-select_scores, self.top_k - 1, axis=-1)[:, :self.top_k]  # [N, k]
        # Gather raw (unbiased) logits for gating weights
        row_ids = np.arange(N)[:, None]
        top_logits = raw_logits[row_ids, top_idx]  # [N, k]
        gate_w = _softmax(top_logits, axis=-1)     # [N, k]

        # Record global FP32 load histogram (fraction of tokens routed to each expert)
        counts = np.bincount(top_idx.ravel(), minlength=self.n_experts).astype(np.float64)
        load_frac = counts / float(N * self.top_k)
        self.last_load_histogram = load_frac

        # Auxiliary load-balancing loss (only active in "aux_loss" ablation mode)
        aux_loss = 0.0
        probs_full = None
        if self.routing_mode == "aux_loss":
            probs_full = _softmax(raw_logits, axis=-1)
            mean_p = probs_full.mean(axis=0)  # [E]
            aux_loss = float(self.aux_loss_coef * self.n_experts * np.sum(load_frac * mean_p))
        self.last_aux_loss = aux_loss

        # 2. Optional latent down-projection (cuts dispatch bandwidth by 2x)
        if self.use_latent_moe:
            z_flat = x_flat @ self.W_lat_down  # [N, d_exec]
        else:
            z_flat = x_flat

        # 3. Execute routed SwiGLU experts in d_exec space
        y_lat = np.zeros_like(z_flat)
        expert_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for e in range(self.n_experts):
            tok_mask, slot_mask = np.where(top_idx == e)
            if tok_mask.size == 0:
                continue
            ze = z_flat[tok_mask]               # [M, d_exec]
            we = gate_w[tok_mask, slot_mask]    # [M]
            a1 = ze @ self.E_w1[e]              # [M, H]
            a3 = ze @ self.E_w3[e]              # [M, H]
            silu1, sig1 = _silu(a1)
            h_e = silu1 * a3                    # [M, H]
            out_e = h_e @ self.E_w2[e]          # [M, d_exec]
            y_lat[tok_mask] += we[:, None] * out_e
            expert_cache[e] = (tok_mask, slot_mask, ze, a1, sig1, a3, h_e, out_e)

        # 4. Optional latent up-projection back to d_model
        if self.use_latent_moe:
            y_routed = y_lat @ self.W_lat_up
        else:
            y_routed = y_lat

        # 5. Shared SwiGLU expert on full d_model
        sa1 = x_flat @ self.S_w1
        sa3 = x_flat @ self.S_w3
        s_silu1, s_sig1 = _silu(sa1)
        sh = s_silu1 * sa3
        y_shared = sh @ self.S_w2

        out = (y_routed + y_shared).reshape(B, T, D)
        self._cache = {
            "shape": (B, T, D),
            "x_flat": x_flat,
            "z_flat": z_flat,
            "y_lat": y_lat,
            "top_idx": top_idx,
            "gate_w": gate_w,
            "expert_cache": expert_cache,
            "probs_full": probs_full,
            "load_frac": load_frac,
            "sa1": sa1,
            "s_sig1": s_sig1,
            "sa3": sa3,
            "sh": sh,
        }
        return out, aux_loss

    def update_loss_free_bias(self) -> None:
        """River-1 Loss-Free Routing: shift expert bias by sign(target - load) in FP32."""
        if self.routing_mode != "loss_free":
            return
        target = 1.0 / float(self.n_experts)
        diff = self.last_load_histogram - target
        # Deadzone of 1% around uniform prevents chatter
        step = np.where(np.abs(diff) > 0.01 * target, np.sign(diff), 0.0)
        self.routing_bias -= self.bias_lr * step
        # Zero-center bias so it never drifts
        self.routing_bias -= np.mean(self.routing_bias)

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        B, T, D = self._cache["shape"]
        N = B * T
        d_flat = d_out.reshape(N, D)
        x_flat = self._cache["x_flat"]
        z_flat = self._cache["z_flat"]
        y_lat = self._cache["y_lat"]
        top_idx = self._cache["top_idx"]
        gate_w = self._cache["gate_w"]
        expert_cache = self._cache["expert_cache"]

        # Shared expert backward
        sa1 = self._cache["sa1"]
        s_sig1 = self._cache["s_sig1"]
        sa3 = self._cache["sa3"]
        sh = self._cache["sh"]
        self.grads["S_w2"] += sh.T @ d_flat
        d_sh = d_flat @ self.S_w2.T
        d_s_silu1 = d_sh * sa3
        d_sa3 = d_sh * (sa1 * s_sig1)
        d_sa1 = d_s_silu1 * (s_sig1 * (1.0 + sa1 * (1.0 - s_sig1)))
        self.grads["S_w1"] += x_flat.T @ d_sa1
        self.grads["S_w3"] += x_flat.T @ d_sa3
        d_x_flat = d_sa1 @ self.S_w1.T + d_sa3 @ self.S_w3.T

        # Latent up-projection backward
        if self.use_latent_moe:
            self.grads["W_lat_up"] += y_lat.T @ d_flat
            d_y_lat = d_flat @ self.W_lat_up.T
        else:
            d_y_lat = d_flat

        # Routed experts backward
        d_z_flat = np.zeros_like(z_flat)
        d_gate_w = np.zeros_like(gate_w)
        for e, (tok_mask, slot_mask, ze, a1, sig1, a3, h_e, out_e) in expert_cache.items():
            d_ye = d_y_lat[tok_mask]                       # [M, d_exec]
            we = gate_w[tok_mask, slot_mask]               # [M]
            d_gate_w[tok_mask, slot_mask] += np.sum(d_ye * out_e, axis=-1)
            d_out_e = d_ye * we[:, None]                   # [M, d_exec]
            self.grads["E_w2"][e] += h_e.T @ d_out_e
            d_he = d_out_e @ self.E_w2[e].T
            d_silu1 = d_he * a3
            d_a3 = d_he * (a1 * sig1)
            d_a1 = d_silu1 * (sig1 * (1.0 + a1 * (1.0 - sig1)))
            self.grads["E_w1"][e] += ze.T @ d_a1
            self.grads["E_w3"][e] += ze.T @ d_a3
            d_z_flat[tok_mask] += d_a1 @ self.E_w1[e].T + d_a3 @ self.E_w3[e].T

        if self.use_latent_moe:
            self.grads["W_lat_down"] += x_flat.T @ d_z_flat
            d_x_flat += d_z_flat @ self.W_lat_down.T
        else:
            d_x_flat += d_z_flat

        # Router top-k softmax backward
        dot = np.sum(d_gate_w * gate_w, axis=-1, keepdims=True)
        d_top_logits = gate_w * (d_gate_w - dot)  # [N, k]
        d_raw_logits = np.zeros((N, self.n_experts), dtype=np.float64)
        np.add.at(d_raw_logits, (np.arange(N)[:, None], top_idx), d_top_logits)

        # Optional aux_loss gradient (only in "aux_loss" ablation mode)
        if self.routing_mode == "aux_loss" and self._cache["probs_full"] is not None:
            probs = self._cache["probs_full"]
            load_frac = self._cache["load_frac"]
            # d(aux_loss)/d(probs) = (aux_coef * E / N) * load_frac
            d_probs = (self.aux_loss_coef * self.n_experts / float(N)) * load_frac[None, :]
            d_aux_logits = probs * (d_probs - np.sum(d_probs * probs, axis=-1, keepdims=True))
            d_raw_logits += d_aux_logits

        self.grads["W_router"] += x_flat.T @ d_raw_logits
        d_x_flat += d_raw_logits @ self.W_router.T
        return d_x_flat.reshape(B, T, D)
