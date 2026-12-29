"""End-to-end T2V, I2V and R2V generation."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .av_codec import (AudioCodec, Scene, VideoCodec,
                       analyze_audio, analyze_image, av_sync, latent_times,
                       load_image, parse_prompt, psnr, read_wav, text_tokens, write_wav)
from .config import Grid, Magi2Config
from .moe_dit import Conditions, MiniMagi2DiT
from .sampler import FlowMatchingSampler, SampleResult


def create_demo_assets(directory):
    """Create deterministic local input assets for I2V and R2V."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    w, h = 512, 320
    first = Image.new("RGB", (w, h), (10, 15, 40))
    d = ImageDraw.Draw(first)
    for y in range(h):
        d.line([(0, y), (w, y)], fill=(8 + y // 20, 15 + y // 12, 40 + y // 8))
    for i in range(35):
        x = (i * 137 + 29) % w
        y = (i * 71 + 13) % (h - 90)
        d.ellipse((x, y, x + 2, y + 2), fill=(170, 190, 230))
    d.polygon([(0, 250), (100, 150), (190, 230), (310, 120), (420, 225),
               (512, 155), (512, 320), (0, 320)], fill=(28, 45, 100))
    d.line([(0, 278), (w, 278)], fill=(30, 220, 240), width=4)
    d.ellipse((205, 185, 307, 280), fill=(20, 225, 245), outline=(180, 255, 255), width=3)
    d.ellipse((228, 201, 253, 224), fill=(235, 255, 255))
    first_path = directory / "first_frame.png"
    first.save(first_path)

    ref = Image.new("RGB", (w, h), (20, 8, 35))
    d = ImageDraw.Draw(ref)
    for x in range(0, w, 40):
        d.rectangle((x, 0, x + 17, h), fill=(255, 115, 20))
        d.rectangle((x + 18, 0, x + 29, h), fill=(235, 30, 150))
    ref_path = directory / "ref_1.png"
    ref.save(ref_path)

    rate = 44100
    t = np.arange(rate * 2, dtype=np.float64) / rate
    tempo = 2.5
    since = np.mod(t, 1 / tempo)
    env = np.exp(-since / 0.09) * np.minimum(1, since / 0.003)
    signal = np.zeros_like(t)
    for k, amp in enumerate([1.0, 0.15, 0.1, 0.7, 0.05, 0.4, 0.02, 0.2], 1):
        signal += amp * np.sin(2 * np.pi * 330.0 * k * t)
    signal *= 0.35 * env
    audio_path = directory / "ref_2.wav"
    write_wav(audio_path, np.stack([signal, signal], axis=1), rate)
    return {"image": first_path, "ref_image": ref_path, "ref_audio": audio_path}


@dataclass
class Prepared:
    mode: str
    prompt: str
    grid: Grid
    scene: Scene
    video: np.ndarray
    audio: np.ndarray
    conditions: Conditions
    residual: np.ndarray | None
    initial_image: np.ndarray | None
    references: dict
    video_codec: VideoCodec
    audio_codec: AudioCodec


@dataclass
class Generation:
    prepared: Prepared
    sample: SampleResult
    frames: np.ndarray
    audio: np.ndarray
    summary: dict


def _pool_reference(z, count=4):
    flat = np.asarray(z, np.float32).reshape(-1, z.shape[-1])
    if len(flat) <= count:
        return flat.copy()
    return np.stack([flat[g].mean(axis=0) for g in np.array_split(np.arange(len(flat)), count)])


class MiniMagi2Pipeline:
    def __init__(self, config: Magi2Config | None = None, model: MiniMagi2DiT | None = None):
        self.model = model or MiniMagi2DiT(config or Magi2Config.mini())
        self.cfg = self.model.cfg
        self.sampler = FlowMatchingSampler(self.model)

    def prepare(self, mode="t2v", prompt="a cyan neon orb bouncing from left to right",
                image=None, ref_image=None, ref_audio=None, seconds=1.0, fps=25,
                resolution="mini"):
        mode = mode.lower()
        if mode not in ("t2v", "i2v", "r2v"):
            raise ValueError("mode must be t2v, i2v or r2v")
        if mode == "i2v" and image is None:
            raise ValueError("I2V requires --image")
        if mode == "r2v" and ref_image is None and ref_audio is None:
            raise ValueError("R2V requires --ref-image and/or --ref-audio")
        if mode != "i2v" and image is not None:
            raise ValueError("--image is only valid in I2V mode")
        if mode != "r2v" and (ref_image is not None or ref_audio is not None):
            raise ValueError("reference inputs are only valid in R2V mode")
        cfg = self.cfg
        grid = cfg.grid(seconds=seconds, fps=fps, resolution=resolution)
        scene = parse_prompt(prompt)
        vc, ac = VideoCodec(), AudioCodec(cfg.sample_rate)
        vt, at = latent_times(grid, cfg.audio_latent_fps)
        initial = None
        refs = {}
        refv = refa = None

        if mode == "i2v":
            initial = load_image(image, grid.width, grid.height)
            info = analyze_image(initial)
            scene.primary = info["primary"]
            scene.secondary = info["secondary"]

        if mode == "r2v":
            if ref_image is not None:
                im = load_image(ref_image, grid.width, grid.height)
                info = analyze_image(im)
                refs["ref_1"] = info
                scene.primary = info["primary"]
                scene.secondary = info["secondary"]
                scene.motif = info["motif"]
                scene.reference = 1.0
                refv = _pool_reference(vc.encode(im[None], scene=scene, fps=fps), 4)
            if ref_audio is not None:
                wav, rate = read_wav(ref_audio)
                info = analyze_audio(wav, rate, fallback_tempo=scene.tempo)
                refs["ref_2"] = info
                if info["tempo_detected"]:
                    scene.tempo = info["tempo"]
                scene.frequency = info["frequency"]
                scene.harmonics = info["harmonics"]
                scene.timbre = "reference"
                ref_times = np.linspace(0, max(0, len(wav) / rate - 0.01), 4, dtype=np.float32)
                refa = ac.encode(wav, times=ref_times, sample_rate=rate)

        video = vc.from_scene(scene, grid, image=initial)
        audio = ac.from_scene(scene, grid, at)
        residual = None if initial is None else vc.first_frame_residual(initial, video)
        cond = Conditions(
            text=text_tokens(prompt, cfg.text_in_channels),
            video_times=vt, audio_times=at, ref_video=refv, ref_audio=refa,
            ref_video_times=None if refv is None else np.zeros(len(refv), np.float32),
            ref_audio_times=None if refa is None else np.linspace(0, vt[-1], len(refa), dtype=np.float32),
        )
        return Prepared(mode, prompt, grid, scene, video, audio, cond, residual,
                        initial, refs, vc, ac)

    def generate_prepared(self, p: Prepared, steps=16, seed=42, decoder="turbo",
                          cfg_scale=1.0, schedule="shifted_cosine"):
        if decoder not in ("turbo", "standard"):
            raise ValueError("decoder must be turbo or standard")
        start = time.perf_counter()
        # Both CFG branches share the structured target; only the model's
        # conditioning differs, avoiding an artificial distortion of the CFG output.
        unconditional = None
        sample = self.sampler.sample(
            p.video, p.audio, p.conditions, steps=steps, seed=seed, cfg_scale=cfg_scale,
            schedule=schedule, lock_first_frame=p.mode == "i2v",
            unconditional_targets=unconditional)
        td = time.perf_counter()
        frames = p.video_codec.decode(sample.video, p.grid, decoder, p.residual)
        video_decode = time.perf_counter() - td
        ta = time.perf_counter()
        audio = p.audio_codec.decode(sample.audio, p.grid)
        audio_decode = time.perf_counter() - ta
        sync = av_sync(frames, audio, p.grid.fps, self.cfg.sample_rate)
        summary = {
            "mode": p.mode, "prompt": p.prompt, "seed": seed,
            "width": p.grid.width, "height": p.grid.height, "fps": p.grid.fps,
            "frames": p.grid.frames, "duration_seconds": p.grid.duration,
            "latent_video_shape": list(sample.video.shape),
            "latent_audio_shape": list(sample.audio.shape),
            "decoder": decoder, "steps": steps, "cfg_scale": cfg_scale,
            "nfe": sample.nfe, "schedule": schedule,
            "latency_seconds": {
                "sampling": sample.seconds, "video_decode": video_decode,
                "audio_decode": audio_decode, "generation": time.perf_counter() - start,
            },
            "active_params_per_token": sample.active_params_per_token,
            "active_param_ratio": sample.active_ratio,
            "total_params": self.model._accounting["total_params"],
            "av_sync_pearson": sync,
            "moe_routing": sample.routing,
            "token_counts": sample.token_counts,
            "reference_tokens": sample.reference_tokens,
            "final_video_latent_rmse": sample.trace[-1]["video_rmse"],
            "final_audio_latent_rmse": sample.trace[-1]["audio_rmse"],
            "scene": p.scene.to_dict(),
            "references": p.references,
            "implementation": "hybrid: fixed random MiniMagi2DiT + deterministic physics-guided latent flow",
        }
        if p.initial_image is not None:
            summary["frame0_psnr_db"] = psnr(frames[0], p.initial_image)
            summary["frame0_exact"] = bool(np.array_equal(frames[0], p.initial_image))
            coarse = np.clip(np.rint(p.video_codec.unpack_colors(sample.video[0])), 0, 255)
            summary["frame0_coarse_latent_psnr_db"] = psnr(coarse, p.initial_image)
        return Generation(p, sample, frames, audio, summary)

    def generate(self, mode="t2v", prompt="a cyan neon orb bouncing from left to right",
                 image=None, ref_image=None, ref_audio=None, seconds=1.0, fps=25,
                 resolution="mini", steps=16, seed=42, decoder="turbo",
                 cfg_scale=1.0, schedule="shifted_cosine"):
        start = time.perf_counter()
        p = self.prepare(mode, prompt, image, ref_image, ref_audio, seconds, fps, resolution)
        prep = time.perf_counter() - start
        g = self.generate_prepared(p, steps, seed, decoder, cfg_scale, schedule)
        g.summary["latency_seconds"]["prepare"] = prep
        g.summary["latency_seconds"]["generation"] += prep
        return g
