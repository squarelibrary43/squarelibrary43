"""Render the benchmark comparison card with Pillow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_DIRS = [
    Path("/usr/share/fonts/truetype/dejavu"),
    Path("/usr/share/fonts/dejavu"),
    Path("/usr/share/fonts/TTF"),
    Path("/Library/Fonts"),
    Path("C:/Windows/Fonts"),
]


def font(size: int, bold: bool = False, mono: bool = False):
    if mono:
        names = ["DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf", "consola.ttf"]
    else:
        names = ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "arialbd.ttf" if bold else "arial.ttf"]
    for d in FONT_DIRS:
        for name in names:
            p = d / name
            if p.exists():
                return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default(size=size)


def render_card(results: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    S = 1
    W, H = 1800 * S, 1300 * S
    bg = "#F3F5F8"
    ink = "#142033"
    muted = "#526075"
    line = "#DCE2EA"
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)

    colors = {
        "standard_ar": "#64748B",
        "naive_block_diffusion": "#E08A2C",
        "self_spec_base": "#3978D4",
        "self_spec_full": "#0F9D78",
    }
    labels = {
        "standard_ar": "Standard AR",
        "naive_block_diffusion": "Naive block diffusion",
        "self_spec_base": "Self-Spec base",
        "self_spec_full": "Self-Spec full",
    }
    modes = list(labels)
    m = results["modes"]

    d.rectangle([0, 0, W, 180], fill="#122038")
    d.text((64, 36), "Mini-LLaDA3  |  Block-Diffusion Self-Spec", font=font(54, True), fill="#FFFFFF")
    subtitle = (
        f"Local CPU benchmark   |   {results['test_prompts']} held-out prompts   |   "
        f"{results['max_new_tokens']} generated tokens / prompt   |   block size {results['block_size']}"
    )
    d.text((66, 112), subtitle, font=font(28), fill="#C9D5E7")

    panels = [
        ("Exact AR Match", "Sequence-level token-for-token equality", "exact_ar_match_rate", 100.0, "{:.1f}%"),
        ("Tokens / Backbone Pass", "Includes every draft and verification pass", "tokens_per_backbone_pass", 1.0, "{:.2f}"),
        ("Mean Accepted Tokens / Cycle", "Accepted draft tokens, excluding bonus tokens", "mean_accepted_tokens_per_cycle", 1.0, "{:.2f}"),
        ("Wall-Clock Speedup", "Standard AR decoding time / mode decoding time", "wall_clock_speedup", 1.0, "{:.2f}x"),
    ]

    for idx, (title, desc, key, mult, fmt) in enumerate(panels):
        col, row = idx % 2, idx // 2
        x0 = 64 + col * 852
        y0 = 220 + row * 478
        x1, y1 = x0 + 820, y0 + 450
        d.rounded_rectangle([x0, y0, x1, y1], radius=20, fill="#FFFFFF", outline=line, width=2)
        d.text((x0 + 32, y0 + 26), title, font=font(35, True), fill=ink)
        d.text((x0 + 32, y0 + 76), desc, font=font(23), fill=muted)

        values = [float(m[mode].get(key) or 0.0) * mult for mode in modes]
        if key == "exact_ar_match_rate":
            maximum = 100.0
        else:
            maximum = max(max(values), 1e-9)

        label_x = x0 + 32
        bar_x = x0 + 290
        bar_max = 355
        for j, mode in enumerate(modes):
            yy = y0 + 137 + j * 74
            d.text((label_x, yy + 7), labels[mode], font=font(23, mode == "self_spec_full"), fill=ink)
            d.rounded_rectangle([bar_x, yy, bar_x + bar_max, yy + 42], radius=8, fill="#EDF0F4")
            val = values[j]
            width = int(round(bar_max * val / maximum))
            if width > 0:
                d.rounded_rectangle([bar_x, yy, bar_x + max(width, 8), yy + 42], radius=8, fill=colors[mode])
            verified = mode in ("self_spec_base", "self_spec_full")
            text = "N/A" if key == "mean_accepted_tokens_per_cycle" and not verified else fmt.format(val)
            d.text((x1 - 32, yy + 21), text, font=font(25, True), fill=ink, anchor="rm")

    full = m["self_spec_full"]
    base = m["standard_ar"]
    footer1 = (
        f"Total decoding time: standard AR {base['wall_clock_ms']:.1f} ms   |   "
        f"Self-Spec full {full['wall_clock_ms']:.1f} ms   |   "
        f"Self-Spec full backbone passes: {full['backbone_passes']}"
    )
    d.text((66, 1186), footer1, font=font(25), fill=ink)
    d.text(
        (66, 1232),
        "Toy synthetic model trained from scratch. These local measurements are not official LLaDA3.0 results.",
        font=font(23), fill=muted,
    )
    img.save(path, format="PNG", dpi=(160, 160))
    return path


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Render Mini-LLaDA3 benchmark card")
    ap.add_argument("--results", type=Path, default=root / "outputs" / "benchmark_results.json")
    ap.add_argument("--output", type=Path, default=root / "outputs" / "benchmark_card.png")
    args = ap.parse_args()
    print(render_card(json.loads(args.results.read_text(encoding="utf-8")), args.output))


if __name__ == "__main__":
    main()
