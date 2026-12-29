"""Hybrid rectified-flow sampler.

The fixed, randomly initialized MiniMagi2DiT contributes a bounded neural
correction. The dominant velocity is a deterministic physics-guided target.
This is not pretrained MAGI-2 inference.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np


from .moe_dit import Conditions, MiniMagi2DiT, summarize_routing


def timestep_schedule(steps=16, schedule="shifted_cosine", shift=3.0):
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if shift <= 0:
        raise ValueError("shift must be positive")
    u = np.linspace(0.0, 1.0, steps + 1)
    if schedule == "shifted_cosine":
        base = 0.5 * (1 + np.cos(np.pi * u))
        # u=0 -> 1 (noise), u=1 -> 0 (data)
        ts = shift * base / (1 + (shift - 1) * base)
    elif schedule == "shifted_logit_normal":
        from statistics import NormalDist
        # Interior quantiles of a shifted logit-normal distribution.
        vals = [1.0]
        nd = NormalDist()
        for j in range(1, steps):
            q = j / steps
            z = nd.inv_cdf(1 - q)
            b = 1 / (1 + math.exp(-z))
            vals.append(shift * b / (1 + (shift - 1) * b))
        vals.append(0.0)
        ts = np.asarray(vals)
    elif schedule == "linear":
        ts = 1 - u
    else:
        raise ValueError(f"Unknown timestep schedule: {schedule}")
    ts[0], ts[-1] = 1.0, 0.0
    return ts.astype(np.float64)


@dataclass
class SampleResult:
    video: np.ndarray
    audio: np.ndarray
    nfe: int
    seconds: float
    timesteps: list
    routing: dict
    active_ratio: float
    active_params_per_token: float
    trace: list
    token_counts: dict
    reference_tokens: dict


class FlowMatchingSampler:
    def __init__(self, model: MiniMagi2DiT, neural_weight=0.08):
        self.model = model
        self.neural_weight = float(neural_weight)

    def sample(self, target_video, target_audio, cond: Conditions, steps=16,
               seed=42, cfg_scale=1.0, schedule="shifted_cosine", shift=3.0,
               lock_first_frame=False, unconditional_targets=None):
        """Integrate t=1 (noise) -> t=0 (data).

        cfg_scale=1 performs one conditional forward pass. cfg_scale>1 performs
        both conditional and unconditional passes for an ablation.
        """
        if not math.isfinite(cfg_scale) or cfg_scale < 1:
            raise ValueError("cfg_scale must be finite and >= 1")
        tv = np.asarray(target_video, np.float32)
        ta = np.asarray(target_audio, np.float32)
        rng = np.random.default_rng(seed)
        # Fix noise scaling so larger latent control values remain reachable.
        v = rng.standard_normal(tv.shape).astype(np.float32)
        a = rng.standard_normal(ta.shape).astype(np.float32)
        if lock_first_frame:
            v[0] = tv[0]
        guided = cfg_scale > 1.0
        uncond = cond.unconditional() if guided else None
        uv, ua = (tv, ta) if unconditional_targets is None else unconditional_targets
        ts = timestep_schedule(steps, schedule, shift)
        loads = []
        trace = []
        nfe = 0
        ratios, actives = [], []
        last_cond = None
        start = time.perf_counter()

        def predict(v, a, t, condition, goal_v, goal_a, capture=False):
            out = self.model(v, a, float(t), condition, return_attention=capture)
            loads.append(out.telemetry["expert_loads"])
            # Rectified direction from the current state toward the structured target.
            pv = (v - goal_v) / t
            pa = (a - goal_a) / t
            # Neural correction is evaluated at every step and vanishes near data.
            gain = self.neural_weight * t * t
            pv = pv + gain * np.tanh(out.v_video)
            pa = pa + gain * np.tanh(out.v_audio)
            return pv.astype(np.float32), pa.astype(np.float32), out

        for i in range(steps):
            t, tn = float(ts[i]), float(ts[i + 1])
            pv, pa, co = predict(v, a, t, cond, tv, ta)
            last_cond = co.telemetry
            ratios.append(co.telemetry["active_ratio"])
            actives.append(co.telemetry["active_params_per_token"])
            nfe += 1
            if guided:
                qv, qa, _ = predict(v, a, t, uncond, uv, ua)
                pv = qv + cfg_scale * (pv - qv)
                pa = qa + cfg_scale * (pa - qa)
                nfe += 1
            dt = tn - t
            v = (v + dt * pv).astype(np.float32)
            a = (a + dt * pa).astype(np.float32)
            if lock_first_frame:
                v[0] = tv[0]
            trace.append({
                "step": i + 1, "t": t, "t_next": tn,
                "video_rmse": float(np.sqrt(np.mean((v - tv) ** 2))),
                "audio_rmse": float(np.sqrt(np.mean((a - ta) ** 2))),
                "residual_norm": last_cond["residual_norm"],
            })
        elapsed = time.perf_counter() - start
        if not (np.all(np.isfinite(v)) and np.all(np.isfinite(a))):
            raise FloatingPointError("Sampler produced non-finite latents")
        routing = summarize_routing(np.sum(loads, axis=0), self.model.cfg)
        return SampleResult(
            v, a, nfe, elapsed, ts.tolist(), routing,
            float(np.mean(ratios)), float(np.mean(actives)), trace,
            last_cond["token_counts"], last_cond["reference_tokens"],
        )
