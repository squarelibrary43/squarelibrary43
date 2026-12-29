#!/usr/bin/env python3
"""Generate a local synchronized audio-video clip without APIs or model downloads."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mini_magi2.config import Magi2Config
from mini_magi2.export import save_generation
from mini_magi2.pipeline import MiniMagi2Pipeline, create_demo_assets


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["t2v", "i2v", "r2v"], default="t2v")
    ap.add_argument("--prompt", default="a cyan neon orb bouncing fast from left to right")
    ap.add_argument("--image", help="I2V first-frame image")
    ap.add_argument("--ref-image", help="R2V ref_1 reference image")
    ap.add_argument("--ref-audio", help="R2V ref_2 reference WAV")
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--fps", type=float, choices=[12.5, 25.0], default=25.0)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--decoder", choices=["turbo", "standard"], default="turbo")
    ap.add_argument("--output", help="Output directory, or output media filename used as a prefix")
    ap.add_argument("--resolution", default="mini", help="mini, WIDTHxHEIGHT, 540p or 720p")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    ap.add_argument("--schedule", choices=["shifted_cosine", "shifted_logit_normal", "linear"],
                    default="shifted_cosine")
    ap.add_argument("--unaligned-time", action="store_true", help="Ablation: disable shared time axis")
    ap.add_argument("--unconstrained-hc", action="store_true", help="Ablation: disable Sinkhorn mHC")
    ap.add_argument("--make-assets", metavar="DIR", help="Only create sample input images and reference WAV")
    args = ap.parse_args(argv)
    if args.make_assets:
        assets = create_demo_assets(args.make_assets)
        print(json.dumps({k: str(v) for k, v in assets.items()}, indent=2))
        return 0
    if args.steps < 1:
        ap.error("--steps must be >= 1")
    try:
        cfg = Magi2Config.mini(seed=args.seed, align_time_axis=not args.unaligned_time,
                               constrained_mhc=not args.unconstrained_hc)
        grid = cfg.grid(seconds=args.seconds, fps=args.fps, resolution=args.resolution)
        if grid.video_tokens > 1600:
            ap.error(f"{grid.video_tokens} video tokens exceed the local CPU safety limit (1600); "
                     "reduce resolution or duration")
        start = time.perf_counter()
        pipe = MiniMagi2Pipeline(cfg)
        g = pipe.generate(mode=args.mode, prompt=args.prompt, image=args.image,
                          ref_image=args.ref_image, ref_audio=args.ref_audio,
                          seconds=args.seconds, fps=args.fps, resolution=args.resolution,
                          steps=args.steps, seed=args.seed, decoder=args.decoder,
                          cfg_scale=args.cfg_scale, schedule=args.schedule)
        paths = save_generation(g, args.output)
        g.summary["latency_seconds"]["total"] = time.perf_counter() - start
        paths["json"].write_text(json.dumps(g.summary, indent=2, ensure_ascii=False), encoding="utf-8")
    except (ValueError, OSError) as e:
        ap.error(str(e))
    brief = {k: g.summary[k] for k in
             ("mode", "width", "height", "frames", "fps", "nfe", "latency_seconds",
              "active_param_ratio", "av_sync_pearson", "files")}
    brief["moe_normalized_entropy"] = g.summary["moe_routing"].get("normalized_entropy")
    print(json.dumps(brief, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
