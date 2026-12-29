#!/usr/bin/env python3
"""Reproducible CPU benchmark for Mini-MAGI-2."""
from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import PIL
from PIL import Image, ImageDraw

from mini_magi2.av_codec import analyze_audio, av_sync, psnr
from mini_magi2.config import AUDIO, VIDEO, Magi2Config
from mini_magi2.export import font
from mini_magi2.pipeline import MiniMagi2Pipeline, create_demo_assets
from mini_magi2.rope_and_mhc import MultimodalRoPE, build_coordinates, rms_norm, sinkhorn_knopp, softmax


def video_palette_error(frames, primary, secondary):
    """Mean distance from bright pixels to the line segment between reference colors."""
    a = frames.astype(np.float32) / 255
    px = a.reshape(-1, 3)
    px = px[px.max(axis=1) > 0.35]
    if len(px) == 0:
        return 1.0
    # Compare chromaticity to reduce dependence on brightness.
    px = px / np.maximum(px.sum(axis=1, keepdims=True), 1e-8)
    p = np.asarray(primary, np.float32)
    q = np.asarray(secondary, np.float32)
    candidates = []
    for alpha in np.linspace(0, 1, 11):
        c = alpha * p + (1 - alpha) * q
        candidates.append(c / c.sum())
    # Specular highlights are white; include white and mixtures toward white.
    extra = [(c + 1 / 3) / 2 for c in candidates]
    candidates = np.asarray(candidates + extra + [np.ones(3) / 3], np.float32)
    dist = np.full(len(px), np.inf, np.float32)
    for c in candidates:
        dist = np.minimum(dist, np.linalg.norm(px - c, axis=1))
    return float(dist.mean())


def rope_benchmark(model, p):
    """Measure video-to-audio attention on identical content-matched positions."""
    cfg = model.cfg
    vt = p.conditions.video_times
    at = p.conditions.audio_times
    # Use audio/video pairs sampled at identical times for a controlled probe.
    count = len(vt)
    result = {}
    rope = MultimodalRoPE(cfg.head_dim)
    for aligned in (True, False):
        coords, mods = build_coordinates(vt, 1, 1, vt, 0, align_time_axis=aligned)
        # A single synthetic stream of probe queries: equal normalized content.
        q = np.zeros((len(coords), cfg.num_heads_q, cfg.head_dim), np.float32)
        k = np.zeros((len(coords), cfg.num_heads_kv, cfg.head_dim), np.float32)
        # Put most query/key energy into the temporal rotary pairs.
        half = cfg.head_dim // 2
        nt = rope.sections[0]
        q[..., :nt] = 1.0
        k[..., :nt] = 1.0
        q = rms_norm(q) * 1.5
        k = rms_norm(k) * 1.5
        qr = rope(q, coords)
        kr = rope(k, coords)
        scores = np.einsum("ihd,jhd->hij", qr, np.repeat(kr, cfg.num_heads_q // cfg.num_heads_kv, axis=1))
        scores /= np.sqrt(cfg.head_dim)
        # Condition on video-to-audio attention only.
        cross = softmax(scores[:, :count, count:], axis=-1).mean(axis=0)
        diag = float(np.mean(np.diag(cross)))
        expected_error = float(np.sum(cross * np.abs(vt[:, None] - vt[None, :])) / count)
        accuracy = float(np.mean(np.argmax(cross, axis=1) == np.arange(count)))
        result["aligned" if aligned else "unaligned"] = {
            "mean_same_time_attention": diag,
            "top1_same_time_accuracy": accuracy,
            "expected_time_error_seconds": expected_error,
        }

        # Also run the actual transformer and inspect its first-layer attention.
        original = cfg.align_time_axis
        cfg.align_time_axis = aligned
        try:
            out = model(p.video, p.audio, 0.5, p.conditions, return_attention=True)
        finally:
            cfg.align_time_axis = original
        coords, mods = model.coordinates(p.conditions, p.video)
        probs = out.attention[0].mean(axis=0)
        vi = np.flatnonzero(mods == VIDEO)
        ai = np.flatnonzero(mods == AUDIO)
        cross = probs[np.ix_(vi, ai)]
        cross = cross / np.maximum(cross.sum(axis=1, keepdims=True), 1e-12)
        true_t = np.zeros(len(mods), np.float32)
        nt_text = len(p.conditions.text)
        true_t[nt_text:nt_text + p.grid.video_tokens] = np.repeat(p.conditions.video_times, p.grid.latent_height * p.grid.latent_width)
        true_t[ai] = p.conditions.audio_times
        delta = np.abs(true_t[vi, None] - true_t[ai][None, :])
        result["aligned" if aligned else "unaligned"].update({
            "actual_dit_near_time_attention": float(np.sum(cross * (delta <= 0.081)) / len(vi)),
            "actual_dit_expected_time_error_seconds": float(np.sum(cross * delta) / len(vi)),
        })
    result["note"] = ("Controlled probe uses equal temporal query/key features; actual DiT values "
                      "come from layer 0 of the fixed random model. Audio token count differs in the actual DiT.")
    result["uniform_baseline"] = 1.0 / count
    return result


def mhc_benchmark():
    """Propagate the same initial streams through 40 paired residual mixers."""
    rng = np.random.default_rng(7)
    layers = 40
    n = 4
    x = rng.standard_normal((8, n, 16)).astype(np.float64)
    xs = {"constrained": x.copy(), "unconstrained": x.copy()}
    history = {k: [float(np.linalg.norm(v, axis=-1).mean())] for k, v in xs.items()}
    spectral = {k: [] for k in xs}
    max_row = max_col = 0.0
    for _ in range(layers):
        common = rng.standard_normal((n, n)) * 0.6
        constrained = sinkhorn_knopp(common)
        unconstrained = np.eye(n) + 0.025 * (1 + np.tanh(common))
        for key, mat in (("constrained", constrained), ("unconstrained", unconstrained)):
            xs[key] = np.matmul(mat, xs[key])
            history[key].append(float(np.linalg.norm(xs[key], axis=-1).mean()))
            spectral[key].append(float(np.linalg.norm(mat, ord=2)))
        max_row = max(max_row, float(np.max(np.abs(constrained.sum(-1) - 1))))
        max_col = max(max_col, float(np.max(np.abs(constrained.sum(-2) - 1))))
    return {
        "layers": layers,
        "norm_history": history,
        "constrained_final_norm": history["constrained"][-1],
        "unconstrained_final_norm": history["unconstrained"][-1],
        "initial_norm": history["constrained"][0],
        "constrained_growth": history["constrained"][-1] / history["constrained"][0],
        "unconstrained_growth": history["unconstrained"][-1] / history["unconstrained"][0],
        "constrained_max_spectral_norm": max(spectral["constrained"]),
        "unconstrained_max_spectral_norm": max(spectral["unconstrained"]),
        "max_row_sum_error": max_row,
        "max_column_sum_error": max_col,
    }


def render_card(r, path):
    W, H = 1500, 1120
    im = Image.new("RGB", (W, H), (11, 15, 28))
    d = ImageDraw.Draw(im)
    white, muted = (238, 242, 252), (158, 170, 195)
    cyan, pink, gold, green = (51, 218, 238), (244, 103, 190), (255, 207, 100), (115, 224, 154)
    d.text((36, 24), "Mini-MAGI-2  |  Local CPU Benchmark", font=font(36, True), fill=white)
    d.text((36, 74), f"{r['environment']['date']}   |   NumPy + Pillow   |   Hybrid untrained DiT + procedural AV decoder",
           font=font(18), fill=muted)

    def panel(box, title):
        d.rounded_rectangle(box, radius=14, fill=(21, 27, 46), outline=(43, 52, 78), width=1)
        d.text((box[0] + 20, box[1] + 14), title, font=font(22, True), fill=white)

    def bars(x, y, w, rows, fmt="{:.3f}"):
        maximum = max([abs(v) for _, v, _ in rows] + [1e-12])
        for i, (label, value, color) in enumerate(rows):
            yy = y + i * 48
            d.text((x, yy), label, font=font(16), fill=muted)
            bx = x + 190
            bw = max(2, int((w - 310) * abs(value) / maximum))
            d.rounded_rectangle((bx, yy + 1, bx + bw, yy + 24), radius=4, fill=color)
            d.text((bx + bw + 10, yy), fmt.format(value), font=font(16, True), fill=white)

    p = r["parameters"]
    panel((30, 112, 1470, 340), "1  Parameters and memory")
    rows = [
        ("Official MAGI-2", f"{p['official']['published_total_params']/1e9:.0f}B total",
         f"~{p['official']['published_active_params']/1e9:.0f}B active",
         f"{p['official']['published_weights_gb']} GB bf16", "8 GPUs x ~240 GB"),
        ("Mini-MAGI-2", f"{p['mini']['total_params']:,} total",
         f"{p['mini']['active_params_per_token']:,.0f} active",
         f"{p['mini']['weight_bytes']/1e6:.2f} MB fp32", f"{100*p['mini']['active_ratio']:.2f}% active / token"),
    ]
    for j, row in enumerate(rows):
        y = 165 + j * 65
        for x, text in zip([55, 320, 620, 920, 1150], row):
            d.text((x, y), text, font=font(20, j == 1), fill=cyan if j else white)
    d.text((55, 296), "Official figures are published values; mini figures are counted from allocated model weights.",
           font=font(16), fill=muted)

    c = r["cfg"]
    panel((30, 358, 740, 610), "2  16-step sampling: CFG comparison")
    bars(52, 408, 665, [
        ("CFG-free (s)", c["cfg_free"]["sampling_seconds"], cyan),
        ("CFG 3.0 (s)", c["cfg"]["sampling_seconds"], pink),
    ])
    d.text((52, 508), f"NFE: {c['cfg_free']['nfe']} vs {c['cfg']['nfe']}     Speedup: {c['speedup']:.2f}x",
           font=font(18), fill=white)
    d.text((52, 540), f"AV sync: {c['cfg_free']['av_sync_pearson']:.4f} vs {c['cfg']['av_sync_pearson']:.4f}",
           font=font(18), fill=white)
    d.text((52, 571), f"Video latent RMSE: {c['cfg_free']['video_rmse']:.5f} vs {c['cfg']['video_rmse']:.5f}",
           font=font(16), fill=muted)

    ro = r["rope"]
    panel((760, 358, 1470, 610), "3  Multimodal RoPE: shared time axis")
    bars(782, 408, 665, [
        ("Aligned probe", ro["aligned"]["mean_same_time_attention"], cyan),
        ("Unaligned probe", ro["unaligned"]["mean_same_time_attention"], pink),
        ("Aligned DiT nearby", ro["aligned"]["actual_dit_near_time_attention"], green),
        ("Unaligned DiT nearby", ro["unaligned"]["actual_dit_near_time_attention"], gold),
    ], fmt="{:.3f}")

    m = r["mhc"]
    panel((30, 628, 740, 1088), "4  Residual norm growth over 40 layers")
    x0, x1, y0, y1 = 105, 700, 700, 1000
    hist = m["norm_history"]
    ymax = max(max(hist["constrained"]), max(hist["unconstrained"])) * 1.08
    for j in range(5):
        yy = y1 - (y1-y0) * j / 4
        d.line((x0, yy, x1, yy), fill=(48, 57, 82))
        d.text((48, yy-9), f"{ymax*j/4:.1f}", font=font(14), fill=muted)
    for key, color in (("constrained", cyan), ("unconstrained", pink)):
        pts = [(x0+(x1-x0)*i/40, y1-(y1-y0)*v/ymax) for i, v in enumerate(hist[key])]
        d.line(pts, fill=color, width=3)
    d.text((x0, y1+10), "0", font=font(14), fill=muted)
    d.text((x1-65, y1+10), "40 layers", font=font(14), fill=muted)
    d.text((55, 1040), f"Sinkhorn: {m['constrained_final_norm']:.3f}", font=font(17), fill=cyan)
    d.text((375, 1040), f"Unconstrained: {m['unconstrained_final_norm']:.3f}", font=font(17), fill=pink)

    panel((760, 628, 1470, 1088), "5  Generation modes and video decoders")
    modes = r["modes"]
    y = 680
    d.text((785, y), "Mode", font=font(17, True), fill=muted)
    d.text((920, y), "End-to-end", font=font(17, True), fill=muted)
    d.text((1090, y), "AV sync", font=font(17, True), fill=muted)
    d.text((1250, y), "NFE", font=font(17, True), fill=muted)
    for name in ("t2v", "i2v", "r2v"):
        y += 35
        a = modes[name]
        d.text((785, y), name.upper(), font=font(18, True), fill=cyan)
        d.text((920, y), f"{a['end_to_end_seconds']:.3f} s", font=font(18), fill=white)
        d.text((1090, y), f"{a['av_sync_pearson']:.4f}", font=font(18), fill=white)
        d.text((1250, y), str(a["nfe"]), font=font(18), fill=white)
    y += 48
    d.text((785, y), f"I2V frame 0: {modes['i2v']['frame0_psnr_db']:.2f} dB (99 = identical)",
           font=font(17), fill=white)
    y += 30
    d.text((785, y), f"R2V color error: {modes['r2v']['color_error']:.4f} vs T2V {modes['r2v']['baseline_color_error']:.4f}",
           font=font(17), fill=white)
    y += 30
    d.text((785, y), f"R2V spectral cosine: {modes['r2v']['spectral_cosine']:.4f} vs T2V {modes['r2v']['baseline_spectral_cosine']:.4f}",
           font=font(17), fill=white)
    dec = r["decoders"]
    bars(782, 960, 665, [
        ("Turbo decode (ms)", dec["turbo_seconds"]*1000, cyan),
        ("Standard decode (ms)", dec["standard_seconds"]*1000, pink),
    ], fmt="{:.1f}")
    d.text((785, 1055), f"Turbo speedup: {dec['speedup']:.2f}x", font=font(17), fill=white)
    im.save(path)


def harmonic_vector(info):
    return np.asarray(info["harmonics"], dtype=np.float64)


def cosine(a, b):
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))


def run(output_dir):
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    start_all = time.perf_counter()
    cfg = Magi2Config.mini()
    print("Initializing model...", flush=True)
    pipe = MiniMagi2Pipeline(cfg)
    model = pipe.model

    official = Magi2Config.official_482b()
    parameters = {
        "official": {
            "published_total_params": 482_000_000_000,
            "published_active_params": 27_000_000_000,
            "published_active_ratio": 27 / 482,
            "published_weights_gb": 965,
            "checkpoint_shards": 41,
            "gpus": 8, "gpu_memory_gb": 240,
            "weights_per_gpu_gb": 146, "peak_memory_per_gpu_gb": [195, 233],
            "analytical": official.analytical_accounting(),
        },
        "mini": model.parameter_accounting(),
        "parameter_reduction_factor": 482_000_000_000 / model.parameter_accounting()["total_params"],
    }
    prompt = "a cyan neon orb bouncing fast from left to right"
    p = pipe.prepare("t2v", prompt=prompt, seconds=1.0, fps=25)
    # Warm up once so timing does not include first-call overhead exclusively.
    model(p.video, p.audio, 1.0, p.conditions)

    print("Benchmarking CFG-free and CFG sampling...", flush=True)
    runs = {}
    generated = {}
    for name, scale in (("cfg_free", 1.0), ("cfg", 3.0)):
        g = pipe.generate_prepared(p, steps=16, seed=42, decoder="turbo", cfg_scale=scale)
        generated[name] = g
        runs[name] = {
            "cfg_scale": scale, "steps": 16, "nfe": g.sample.nfe,
            "sampling_seconds": g.sample.seconds,
            "av_sync_pearson": g.summary["av_sync_pearson"],
            "video_rmse": g.summary["final_video_latent_rmse"],
            "audio_rmse": g.summary["final_audio_latent_rmse"],
            "color_error": video_palette_error(g.frames, p.scene.primary, p.scene.secondary),
        }
    runs["speedup"] = runs["cfg"]["sampling_seconds"] / runs["cfg_free"]["sampling_seconds"]
    runs["decoded_frame_psnr_between_methods_db"] = psnr(generated["cfg_free"].frames, generated["cfg"].frames)

    print("Benchmarking RoPE and mHC...", flush=True)
    rope = rope_benchmark(model, p)
    mhc = mhc_benchmark()

    modes = {}
    with tempfile.TemporaryDirectory(prefix="mini-magi2-") as tmp:
        assets = create_demo_assets(tmp)
        cases = [
            ("t2v", dict(mode="t2v", prompt=prompt)),
            ("i2v", dict(mode="i2v", prompt=prompt, image=assets["image"])),
            ("r2v", dict(mode="r2v", prompt=prompt, ref_image=assets["ref_image"], ref_audio=assets["ref_audio"])),
        ]
        mode_gen = {}
        for name, kw in cases:
            print(f"Benchmarking {name.upper()}...", flush=True)
            t = time.perf_counter()
            g = pipe.generate(**kw, seconds=1.0, fps=25, steps=16, seed=42, decoder="turbo")
            elapsed = time.perf_counter() - t
            mode_gen[name] = g
            modes[name] = {
                "end_to_end_seconds": elapsed,
                "sampling_seconds": g.sample.seconds,
                "nfe": g.sample.nfe,
                "av_sync_pearson": g.summary["av_sync_pearson"],
                "active_param_ratio": g.summary["active_param_ratio"],
                "reference_tokens": g.summary["reference_tokens"],
                "moe_normalized_entropy": g.sample.routing["normalized_entropy"],
                "moe_load_cv": g.sample.routing["load_cv"],
            }
        ti, tr = mode_gen["t2v"], mode_gen["r2v"]
        modes["t2v"]["frame0_psnr_vs_i2v_image_db"] = psnr(ti.frames[0], mode_gen["i2v"].prepared.initial_image)
        for key in ("frame0_psnr_db", "frame0_exact", "frame0_coarse_latent_psnr_db"):
            modes["i2v"][key] = mode_gen["i2v"].summary[key]

        ref1, ref2 = tr.prepared.references["ref_1"], tr.prepared.references["ref_2"]
        base_audio = analyze_audio(ti.audio)
        ref_gen_audio = analyze_audio(tr.audio)
        hv = harmonic_vector(ref2)
        modes["r2v"].update({
            "color_error": video_palette_error(tr.frames, ref1["primary"], ref1["secondary"]),
            "baseline_color_error": video_palette_error(ti.frames, ref1["primary"], ref1["secondary"]),
            "reference_motif": ref1["motif_name"],
            "spectral_cosine": cosine(hv, harmonic_vector(ref_gen_audio)),
            "baseline_spectral_cosine": cosine(hv, harmonic_vector(base_audio)),
            "reference_frequency_hz": ref2["frequency"],
            "generated_frequency_hz": ref_gen_audio["frequency"],
            "baseline_frequency_hz": base_audio["frequency"],
            "reference_tempo_bps": ref2["tempo"],
            "generated_tempo_bps": ref_gen_audio["tempo"],
            "baseline_tempo_bps": base_audio["tempo"],
        })

    print("Benchmarking decoders...", flush=True)
    g = generated["cfg_free"]
    decoded, timings = {}, {}
    for decoder in ("turbo", "standard"):
        vals = []
        for _ in range(3):
            t = time.perf_counter()
            decoded[decoder] = p.video_codec.decode(g.sample.video, p.grid, decoder)
            vals.append(time.perf_counter() - t)
        timings[decoder] = float(np.median(vals))
    shifted = np.roll(g.audio, len(g.audio) // 4, axis=0)
    decoders = {
        "turbo_seconds": timings["turbo"],
        "standard_seconds": timings["standard"],
        "speedup": timings["standard"] / timings["turbo"],
        "repeats": 3, "aggregation": "median",
        "turbo_vs_standard_psnr_db": psnr(decoded["turbo"], decoded["standard"]),
    }
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes.
    peak_bytes = rss if sys.platform == "darwin" else rss * 1024
    parameters["mini"]["process_peak_rss_bytes"] = int(peak_bytes)
    report = {
        "environment": {
            "date": datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M UTC+8"),
            "python": platform.python_version(), "numpy": np.__version__, "pillow": PIL.__version__,
            "platform": platform.platform(), "device": "CPU", "seed": 42,
        },
        "settings": {"width": p.grid.width, "height": p.grid.height, "frames": p.grid.frames,
                     "fps": p.grid.fps, "steps": 16},
        "parameters": parameters,
        "cfg": runs,
        "rope": rope,
        "mhc": mhc,
        "modes": modes,
        "decoders": decoders,
        "sync_control": {
            "original": av_sync(g.frames, g.audio, p.grid.fps),
            "circularly_shifted_audio": av_sync(g.frames, shifted, p.grid.fps),
        },
        "total_seconds": time.perf_counter() - start_all,
    }
    (outdir / "benchmark_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    render_card(report, outdir / "benchmark_card.png")
    print(json.dumps({
        "cfg_speedup": runs["speedup"],
        "rope_aligned": rope["aligned"]["mean_same_time_attention"],
        "rope_unaligned": rope["unaligned"]["mean_same_time_attention"],
        "mhc_growth": [mhc["constrained_growth"], mhc["unconstrained_growth"]],
        "decoder_speedup": decoders["speedup"],
        "total_seconds": report["total_seconds"],
    }, indent=2))
    print(f"Wrote {outdir / 'benchmark_report.json'} and {outdir / 'benchmark_card.png'}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(ROOT / "outputs"))
    args = parser.parse_args()
    run(args.output_dir)
