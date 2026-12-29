"""Save media, contact sheets and run metadata."""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .av_codec import write_wav


def font(size=16, bold=False):
    names = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSans.ttf",
    ]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def output_paths(output, mode):
    out = Path(output) if output else Path("outputs") / mode
    if out.suffix.lower() in (".mp4", ".gif", ".wav", ".png"):
        out.parent.mkdir(parents=True, exist_ok=True)
        parent, stem = out.parent, out.stem
    else:
        out.mkdir(parents=True, exist_ok=True)
        parent, stem = out, mode
    return {
        "wav": parent / f"{stem}.wav",
        "gif": parent / f"{stem}.gif",
        "png": parent / f"{stem}_contact.png",
        "mp4": parent / f"{stem}.mp4",
        "json": parent / f"{stem}.json",
    }


def contact_sheet(g, path):
    p = g.prepared
    grid = p.grid
    n = 6
    tw, th = 240, max(80, int(round(240 * grid.height / grid.width)))
    margin, gap = 24, 12
    width = margin * 2 + n * tw + (n - 1) * gap
    height = 78 + th + 350
    im = Image.new("RGB", (width, height), (12, 15, 27))
    d = ImageDraw.Draw(im)
    d.text((margin, 16), f"Mini-MAGI-2  |  {p.mode.upper()}  |  {p.scene.kind}", font=font(27, True), fill=(240, 244, 255))
    d.text((margin, 50), f"{grid.width}x{grid.height}   {grid.frames} frames   {grid.fps:g} fps   "
           f"{g.sample.nfe} NFE   AV sync r={g.summary['av_sync_pearson']:.3f}",
           font=font(16), fill=(165, 177, 202))
    indices = np.linspace(0, len(g.frames) - 1, n).round().astype(int)
    for j, idx in enumerate(indices):
        x = margin + j * (tw + gap)
        fr = Image.fromarray(g.frames[idx]).resize((tw, th), Image.Resampling.LANCZOS)
        im.paste(fr, (x, 78))
        d.rectangle((x, 78, x + 112, 100), fill=(10, 12, 22))
        d.text((x + 6, 80), f"#{idx}  {idx / grid.fps:.2f}s", font=font(14), fill=(255, 255, 255))

    top = 78 + th + 24
    left, right = margin + 44, width - margin
    audio = g.audio
    rate = 44100 if not hasattr(p.audio_codec, "sample_rate") else p.audio_codec.sample_rate
    plotw = right - left
    edges = np.linspace(0, len(audio), plotw + 1).astype(int)
    colors = [(50, 220, 245), (245, 100, 200)]
    visual = g.frames.astype(np.float32).mean(axis=(1, 2, 3))
    peak = max(float(np.max(np.abs(audio))), 1e-6)

    for ch in range(2):
        y0 = top + ch * 140
        cy = y0 + 66
        d.rectangle((left, y0, right, y0 + 130), fill=(20, 25, 43))
        d.text((margin, cy - 12), "L" if ch == 0 else "R", font=font(22, True), fill=colors[ch])
        d.line((left, cy, right, cy), fill=(55, 63, 85))
        envelope = []
        for x in range(plotw):
            seg = audio[edges[x]:max(edges[x + 1], edges[x] + 1), ch]
            if len(seg) == 0:
                continue
            lo, hi = float(seg.min()) / peak, float(seg.max()) / peak
            d.line((left + x, cy - hi * 58, left + x, cy - lo * 58), fill=colors[ch])
            envelope.append(max(abs(lo), abs(hi)))
        if len(envelope) > 1:
            env = np.asarray(envelope)
            # Smoothed amplitude envelope.
            kernel = np.ones(9) / 9
            env = np.convolve(np.pad(env, (4, 4), mode="edge"), kernel, mode="valid")
            d.line([(left + x, cy - float(e) * 58) for x, e in enumerate(env)], fill=(255, 225, 130), width=2)

        if len(visual) > 1:
            vn = (visual - visual.min()) / max(float(visual.max() - visual.min()), 1e-8)
            pts = [(left + (i / grid.fps) / grid.duration * plotw, y0 + 122 - float(v) * 112)
                   for i, v in enumerate(vn)]
            d.line(pts, fill=(235, 235, 235), width=1)
        for idx in indices:
            x = left + (idx / grid.fps) / grid.duration * plotw
            d.line((x, y0, x, y0 + 130), fill=(85, 94, 120))
    d.text((left, height - 37),
           "Stereo 44.1 kHz   |   cyan/pink: waveform   yellow: amplitude envelope   white: normalized video brightness",
           font=font(15), fill=(180, 190, 211))
    im.save(path)


def save_generation(g, output=None):
    start = time.perf_counter()
    paths = output_paths(output, g.prepared.mode)
    grid = g.prepared.grid
    write_wav(paths["wav"], g.audio, g.prepared.audio_codec.sample_rate)

    # GIF stores delays in centiseconds. Use cumulative rounding to preserve timing.
    gif_frames = [Image.fromarray(f).resize((grid.width * 2, grid.height * 2), Image.Resampling.NEAREST)
                  if grid.width <= 320 else Image.fromarray(f) for f in g.frames]
    ticks = [int(round(i * 100 / grid.fps)) for i in range(len(g.frames) + 1)]
    durations = [max(10, (ticks[i + 1] - ticks[i]) * 10) for i in range(len(g.frames))]
    gif_frames[0].save(paths["gif"], save_all=True, append_images=gif_frames[1:],
                       duration=durations, loop=0, optimize=False)
    contact_sheet(g, paths["png"])

    ffmpeg = shutil.which("ffmpeg")
    mp4_written = False
    mp4_error = None
    if ffmpeg:
        fps = Fraction(grid.fps).limit_denominator()
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{grid.width}x{grid.height}",
            "-r", f"{fps.numerator}/{fps.denominator}", "-i", "pipe:0",
            "-i", str(paths["wav"]),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", str(g.prepared.audio_codec.sample_rate), "-ac", "2",
            "-movflags", "+faststart", "-shortest", str(paths["mp4"]),
        ]
        proc = subprocess.run(cmd, input=np.ascontiguousarray(g.frames).tobytes(),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode == 0:
            mp4_written = True
        else:
            mp4_error = proc.stderr.decode("utf-8", errors="replace")
    files = {k: str(v) for k, v in paths.items() if k != "mp4" or mp4_written}
    if not mp4_written:
        files["mp4"] = None
    g.summary["files"] = files
    g.summary["mp4_status"] = "written" if mp4_written else ("ffmpeg error" if ffmpeg else "ffmpeg not available")
    if mp4_error:
        g.summary["mp4_error"] = mp4_error
    g.summary["latency_seconds"]["export"] = time.perf_counter() - start
    paths["json"].write_text(json.dumps(g.summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return paths
