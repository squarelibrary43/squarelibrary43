"""Unified-sequence grouped-query attention and multi-head mixture-of-experts DiT."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config import AUDIO, MODALITIES, VIDEO, Magi2Config
from .rope_and_mhc import HyperConnection, MultimodalRoPE, rms_norm, sigmoid, softmax


def weight(rng, *shape, scale=1.0):
    fan_in = shape[-2] if len(shape) >= 2 else shape[0]
    return (rng.standard_normal(shape) * scale / np.sqrt(fan_in)).astype(np.float32)


def silu(x):
    return x * sigmoid(x)


class SwiGLU:
    def __init__(self, rng, dim, intermediate, groups=1):
        self.groups = groups
        self.gate = weight(rng, groups, dim, intermediate)
        self.up = weight(rng, groups, dim, intermediate)
        self.down = weight(rng, groups, intermediate, dim)

    def run_group(self, x, g=0):
        return (silu(x @ self.gate[g]) * (x @ self.up[g])) @ self.down[g]

    def __call__(self, x, modalities=None):
        if self.groups == 1:
            return self.run_group(x, 0)
        out = np.empty_like(x)
        for g in range(self.groups):
            mask = modalities == g
            if np.any(mask):
                out[mask] = self.run_group(x[mask], g)
        return out

    @property
    def group_params(self):
        return (self.gate.size + self.up.size + self.down.size) // self.groups


class GroupedQueryAttention:
    def __init__(self, rng, cfg: Magi2Config, groups=1):
        self.cfg = cfg
        self.groups = groups
        h = cfg.hidden_size
        self.qdim = cfg.num_heads_q * cfg.head_dim
        self.kvdim = cfg.num_heads_kv * cfg.head_dim
        self.wqkv = weight(rng, groups, h, self.qdim + 2 * self.kvdim)
        self.wo = weight(rng, groups, self.qdim, h)
        self.wg = weight(rng, groups, h, cfg.num_heads_q, scale=0.2)
        self.sinks = np.full(cfg.num_heads_q, -2.0, np.float32)
        self.rope = MultimodalRoPE(cfg.head_dim)

    def attend(self, q, k, v, cache=None, use_sinks=True):
        c = self.cfg
        if c.use_multimodal_rope and cache is not None:
            q = self.rope(q, cache=cache)
            k = self.rope(k, cache=cache)
        rep = c.num_heads_q // c.num_heads_kv
        # [G, repeat, S, D] avoids materializing repeated K/V heads.
        s = len(q)
        qg = q.reshape(s, c.num_heads_kv, rep, c.head_dim).transpose(1, 2, 0, 3)
        kg = k.transpose(1, 2, 0)[:, None]
        vg = v.transpose(1, 0, 2)[:, None]
        scores = np.matmul(qg, kg) / np.sqrt(c.head_dim)
        if use_sinks:
            sinks = np.broadcast_to(self.sinks.reshape(c.num_heads_kv, rep, 1, 1),
                                    (*scores.shape[:-1], 1))
            probs = softmax(np.concatenate([scores, sinks], axis=-1), axis=-1)[..., :-1]
        else:
            probs = softmax(scores, axis=-1)
        out = np.matmul(probs, vg).transpose(2, 0, 1, 3).reshape(s, self.qdim)
        return out.astype(np.float32), probs.reshape(c.num_heads_q, s, s)

    def __call__(self, x, modalities, cache, return_attention=False):
        c = self.cfg
        s = len(x)
        if self.groups == 1:
            qkv = x @ self.wqkv[0]
            gates = sigmoid(x @ self.wg[0] + 1.0)
        else:
            qkv = np.empty((s, self.qdim + 2 * self.kvdim), np.float32)
            gates = np.empty((s, c.num_heads_q), np.float32)
            for g in range(self.groups):
                m = modalities == g
                if np.any(m):
                    qkv[m] = x[m] @ self.wqkv[g]
                    gates[m] = sigmoid(x[m] @ self.wg[g] + 1.0)
        q = qkv[:, :self.qdim].reshape(s, c.num_heads_q, c.head_dim)
        k = qkv[:, self.qdim:self.qdim + self.kvdim].reshape(s, c.num_heads_kv, c.head_dim)
        v = qkv[:, self.qdim + self.kvdim:].reshape(s, c.num_heads_kv, c.head_dim)
        # Scale normalized Q/K so fixed temporal embeddings materially affect attention.
        q = rms_norm(q) * 1.5
        k = rms_norm(k) * 1.5
        out, probs = self.attend(q, k, v, cache)
        out = (out.reshape(s, c.num_heads_q, c.head_dim) * gates[..., None]).reshape(s, self.qdim)
        if self.groups == 1:
            result = out @ self.wo[0]
        else:
            result = np.empty((s, c.hidden_size), np.float32)
            for g in range(self.groups):
                m = modalities == g
                if np.any(m):
                    result[m] = out[m] @ self.wo[g]
        return result, (probs if return_attention else None)


class DenseMultimodalLayer(SwiGLU):
    """Dense SwiGLU FFN with separate text, video and audio weights."""

    def __init__(self, rng, cfg):
        super().__init__(rng, cfg.hidden_size, cfg.intermediate_size, groups=3)


class MultiHeadMoE:
    def __init__(self, rng, cfg: Magi2Config):
        self.cfg = cfg
        h, mid = cfg.hidden_size, cfg.split_merge_intermediate_size
        self.heads, self.experts, self.top_k = cfg.moe_num_heads, cfg.num_experts, cfg.top_k
        self.d = mid // self.heads
        f = cfg.expert_intermediate_size
        self.split_linear = weight(rng, h, mid)
        self.merge_linear = weight(rng, mid, h)
        self.router = weight(rng, self.heads, self.d, self.experts)
        self.router_bias = np.zeros((self.heads, self.experts), np.float32)
        # Flatten head and expert axes for sparse dispatch.
        self.gate = weight(rng, self.heads * self.experts, self.d, f)
        self.up = weight(rng, self.heads * self.experts, self.d, f)
        self.down = weight(rng, self.heads * self.experts, f, self.d)
        self.shared_expert = SwiGLU(rng, h, cfg.shared_expert_intermediate_size)
        self.modality_specific_expert = SwiGLU(
            rng, h, cfg.modality_specific_expert_intermediate_size, groups=3)

    @property
    def expert_params(self):
        return (self.gate.size + self.up.size + self.down.size) // (self.heads * self.experts)

    def route(self, z):
        x = z.reshape(len(z), self.heads, self.d).transpose(1, 0, 2)
        scores = sigmoid(np.matmul(x, self.router))
        ids = np.argsort(-(scores + self.router_bias[:, None, :]), axis=-1, kind="stable")[..., :self.top_k]
        chosen = np.take_along_axis(scores, ids, axis=-1)
        probs = chosen / np.maximum(chosen.sum(axis=-1, keepdims=True), 1e-12)
        return (probs * self.cfg.route_scale).astype(np.float32), ids

    def __call__(self, x, modalities):
        z = (x @ self.split_linear).reshape(len(x), self.heads, self.d)
        probs, ids = self.route(z.reshape(len(x), -1))
        s = len(x)
        offsets = np.arange(self.heads)[:, None, None] * self.experts
        flat = (ids + offsets).reshape(-1)
        token = np.broadcast_to(np.arange(s)[None, :, None], ids.shape).reshape(-1)
        head = np.broadcast_to(np.arange(self.heads)[:, None, None], ids.shape).reshape(-1)
        order = np.argsort(flat, kind="stable")
        counts = np.bincount(flat, minlength=self.heads * self.experts)
        out = np.zeros((self.heads * s, self.d), np.float32)
        weights = probs.reshape(-1)
        start = 0
        # Only selected experts are executed.
        for e in np.flatnonzero(counts):
            end = start + int(counts[e])
            idx = order[start:end]
            inp = z[token[idx], head[idx]]
            y = (silu(inp @ self.gate[e]) * (inp @ self.up[e])) @ self.down[e]
            out[head[idx] * s + token[idx]] += y * weights[idx, None]
            start = end
        routed = out.reshape(self.heads, s, self.d).transpose(1, 0, 2).reshape(s, -1)
        result = (routed @ self.merge_linear) / self.cfg.route_scale
        result += self.shared_expert(x)
        result += self.modality_specific_expert(x, modalities)
        load = counts.reshape(self.heads, self.experts)
        return result.astype(np.float32), load


def collect_parameters(obj):
    """Collect ndarray weights recursively, avoiding duplicate objects."""
    found = []
    seen = set()

    def visit(o):
        if id(o) in seen:
            return
        seen.add(id(o))
        if isinstance(o, np.ndarray):
            found.append(o)
        elif isinstance(o, (list, tuple)):
            for v in o:
                visit(v)
        elif isinstance(o, dict):
            for v in o.values():
                visit(v)
        elif hasattr(o, "__dict__") and o.__class__.__module__.startswith("mini_magi2"):
            if isinstance(o, (Magi2Config, MultimodalRoPE)):
                return
            for k, v in vars(o).items():
                visit(v)

    visit(obj)
    return found


def count_parameters(obj):
    return int(sum(p.size for p in collect_parameters(obj)))


@dataclass
class Conditions:
    text: np.ndarray
    video_times: np.ndarray
    audio_times: np.ndarray
    ref_video: np.ndarray | None = None
    ref_audio: np.ndarray | None = None
    ref_video_times: np.ndarray | None = None
    ref_audio_times: np.ndarray | None = None

    def unconditional(self):
        return Conditions(np.zeros_like(self.text), self.video_times, self.audio_times)


class TransformerBlock:
    def __init__(self, rng, cfg, index):
        self.index = index
        self.is_moe = index in cfg.moe_layers
        self.attention = GroupedQueryAttention(rng, cfg, groups=3 if index in cfg.mm_layers else 1)
        self.mlp = MultiHeadMoE(rng, cfg) if self.is_moe else DenseMultimodalLayer(rng, cfg)
        self.hc_attn = HyperConnection(rng, cfg.mhc_num_streams, cfg.hidden_size, cfg.constrained_mhc)
        self.hc_mlp = HyperConnection(rng, cfg.mhc_num_streams, cfg.hidden_size, cfg.constrained_mhc)
        self.norm1 = np.ones((3 if not self.is_moe else 1, cfg.hidden_size), np.float32)
        self.norm2 = np.ones((3 if not self.is_moe else 1, cfg.hidden_size), np.float32)

    def __call__(self, streams, modalities, cache, time_emb, return_attention=False):
        def norm(x, w):
            return rms_norm(x) * (w[0] if len(w) == 1 else w[modalities]) + 0.1 * time_emb

        inp, post, mix = self.hc_attn.pre(streams)
        a, probs = self.attention(norm(inp, self.norm1), modalities, cache, return_attention)
        streams = self.hc_attn.post(streams, a, post, mix)
        inp, post, mix = self.hc_mlp.pre(streams)
        inp = norm(inp, self.norm2)
        if self.is_moe:
            m, load = self.mlp(inp, modalities)
        else:
            m, load = self.mlp(inp, modalities), None
        streams = self.hc_mlp.post(streams, m, post, mix)
        return streams, load, probs


@dataclass
class DiTOutput:
    v_video: np.ndarray
    v_audio: np.ndarray
    telemetry: dict
    attention: list | None = None

    def __iter__(self):
        yield self.v_video
        yield self.v_audio
        yield self.telemetry


class MiniMagi2DiT:
    def __init__(self, cfg: Magi2Config | None = None):
        self.cfg = cfg or Magi2Config.mini()
        c = self.cfg
        if c.analytical_accounting()["total_params"] > 100_000_000:
            raise ValueError("Official-size configuration is for accounting only; use Magi2Config.mini()")
        rng = np.random.default_rng(c.seed)
        h = c.hidden_size
        self.video_in = weight(rng, c.video_in_channels, h)
        self.audio_in = weight(rng, c.audio_in_channels, h)
        self.text_in = weight(rng, c.text_in_channels, h)
        self.modality_emb = (rng.standard_normal((3, h)) * 0.1).astype(np.float32)
        self.reference_emb = (rng.standard_normal((2, h)) * 0.1).astype(np.float32)
        self.time1 = weight(rng, 32, h)
        self.time2 = weight(rng, h, h)
        self.blocks = [TransformerBlock(rng, c, i) for i in range(c.num_layers)]
        self.video_out = weight(rng, h, c.video_in_channels, scale=0.5)
        self.audio_out = weight(rng, h, c.audio_in_channels, scale=0.5)
        self.rope = MultimodalRoPE(c.head_dim)
        self._accounting = self.parameter_accounting()

    def parameter_accounting(self):
        c = self.cfg
        total = count_parameters(self)
        # Adapters always stored; count only adapters used by the token's modality.
        common = sum(count_parameters(p) for p in [self.time1, self.time2, self.reference_emb])
        # reference embeddings are small and shared-accessible; count one vector later.
        common -= self.reference_emb.size
        active = {}
        for m, name in enumerate(MODALITIES):
            inp = (self.text_in, self.video_in, self.audio_in)[m]
            a = inp.size + self.modality_emb[m].size + common
            if m == VIDEO:
                a += self.video_out.size
            elif m == AUDIO:
                a += self.audio_out.size
            for b in self.blocks:
                at = b.attention
                a += sum(p.size for p in [at.wqkv, at.wo, at.wg]) // at.groups + at.sinks.size
                a += sum(p.size for p in [b.norm1, b.norm2]) // len(b.norm1)
                a += count_parameters(b.hc_attn) + count_parameters(b.hc_mlp)
                if b.is_moe:
                    mo = b.mlp
                    a += sum(p.size for p in [mo.split_linear, mo.merge_linear, mo.router, mo.router_bias])
                    a += c.moe_num_heads * c.top_k * mo.expert_params
                    a += count_parameters(mo.shared_expert)
                    a += mo.modality_specific_expert.group_params
                else:
                    a += b.mlp.group_params
            active[name] = int(a)
        avg = float(np.mean(list(active.values())))
        return {
            "total_params": total,
            "weight_bytes": int(sum(p.nbytes for p in collect_parameters(self))),
            "active_params_by_modality": active,
            "active_params_per_token": avg,
            "active_ratio": avg / total,
        }

    def coordinates(self, cond: Conditions, video):
        from .rope_and_mhc import build_coordinates
        rv = 0 if cond.ref_video is None else len(cond.ref_video)
        ra = 0 if cond.ref_audio is None else len(cond.ref_audio)
        rvt = np.zeros(rv, np.float32) if cond.ref_video_times is None else cond.ref_video_times
        rat = np.zeros(ra, np.float32) if cond.ref_audio_times is None else cond.ref_audio_times
        return build_coordinates(cond.video_times, video.shape[1], video.shape[2],
                                 cond.audio_times, len(cond.text),
                                 self.cfg.align_time_axis, rvt, rat)

    def __call__(self, video, audio, t, cond: Conditions, return_attention=False):
        c = self.cfg
        video = np.asarray(video, np.float32)
        audio = np.asarray(audio, np.float32)
        if video.ndim != 4 or video.shape[-1] != c.video_in_channels:
            raise ValueError("video must be [latent_frames, h, w, 48]")
        if audio.ndim != 2 or audio.shape[-1] != c.audio_in_channels:
            raise ValueError("audio must be [audio_frames, 64]")
        if (len(cond.video_times) != video.shape[0] or len(cond.audio_times) != len(audio)):
            raise ValueError("Condition timestamps do not match latent lengths")
        parts = [cond.text @ self.text_in,
                 video.reshape(-1, c.video_in_channels) @ self.video_in]
        if cond.ref_video is not None:
            parts.append(cond.ref_video @ self.video_in + self.reference_emb[0])
        parts.append(audio @ self.audio_in)
        if cond.ref_audio is not None:
            parts.append(cond.ref_audio @ self.audio_in + self.reference_emb[1])
        coords, mod = self.coordinates(cond, video)
        x = np.concatenate(parts).astype(np.float32) + self.modality_emb[mod]
        freq = np.exp(np.linspace(0, np.log(100.0), 16)).astype(np.float32)
        temb = np.concatenate([np.sin(t * freq), np.cos(t * freq)]).astype(np.float32)
        temb = silu(temb @ self.time1) @ self.time2
        cache = self.rope.cache(coords)
        streams = np.repeat(x[:, None, :], c.mhc_num_streams, axis=1)
        loads, attentions = [], []
        for b in self.blocks:
            streams, load, probs = b(streams, mod, cache, temb, return_attention)
            if load is not None:
                loads.append(load)
            if return_attention:
                attentions.append(probs)
        out = rms_norm(streams.mean(axis=1))
        nt = len(cond.text)
        nv = int(np.prod(video.shape[:3]))
        nr = 0 if cond.ref_video is None else len(cond.ref_video)
        na = len(audio)
        vs = nt
        aus = nt + nv + nr
        vv = out[vs:vs + nv] @ self.video_out
        va = out[aus:aus + na] @ self.audio_out
        load_arr = np.stack(loads) if loads else np.zeros((0, c.moe_num_heads, c.num_experts), np.int64)
        counts = np.bincount(mod, minlength=3)
        active = self._accounting["active_params_by_modality"]
        weighted = sum(int(counts[i]) * active[n] for i, n in enumerate(MODALITIES)) / max(1, len(mod))
        telemetry = {
            "sequence_length": int(len(x)),
            "token_counts": {n: int(counts[i]) for i, n in enumerate(MODALITIES)},
            "reference_tokens": {"video": int(nr), "audio": 0 if cond.ref_audio is None else len(cond.ref_audio)},
            "expert_loads": load_arr,
            "active_params_per_token": float(weighted),
            "active_ratio": float(weighted / self._accounting["total_params"]),
            "residual_norm": float(np.linalg.norm(streams, axis=-1).mean()),
        }
        return DiTOutput(vv.reshape(video.shape).astype(np.float32),
                         va.astype(np.float32), telemetry,
                         attentions if return_attention else None)

    forward = __call__


def summarize_routing(loads, cfg: Magi2Config):
    a = np.asarray(loads, dtype=np.float64)
    total = float(a.sum())
    if total == 0:
        return {"total_assignments": 0}
    p = a / a.sum(axis=-1, keepdims=True)
    entropy = -np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-30)), 0), axis=-1)
    norm_entropy = float(np.mean(entropy / np.log(cfg.num_experts))) if cfg.num_experts > 1 else 1.0
    return {
        "total_assignments": int(total),
        "normalized_entropy": norm_entropy,
        "load_cv": float(np.mean(a.std(axis=-1) / np.maximum(a.mean(axis=-1), 1e-12))),
        "max_to_mean_load": float(np.max(a) / np.mean(a)),
        "dead_expert_fraction": float(np.mean(a == 0)),
        "expert_loads_by_layer": a.astype(np.int64).tolist(),
    }
