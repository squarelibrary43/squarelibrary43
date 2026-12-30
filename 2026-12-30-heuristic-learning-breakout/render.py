"""根据评测结果生成对比图和最佳策略的游戏动图。"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate import ROOT, load_policy, make_env, run_episode


LABELS = {
    "random": "Random",
    "v0_chase_ball": "v0 追球",
    "v1_predict_landing": "v1 预测落点",
    "v2_stable_velocity": "v2 平均速度",
    "v3_paddle_momentum": "v3 挡板惯性",
    "v3b_combined": "v3b 合并方案",
    "v4_break_loops": "v4 打破循环",
    "v5_fractional_paddle": "v5 精确预测与挡板修正",
}


def font_path():
    import subprocess
    try:
        found = subprocess.check_output(["fc-list", ":lang=zh", "file"], text=True)
        files = [line.split(":")[0] for line in found.splitlines() if line.strip()]
        sans = [f for f in files if "Sans" in f]
        return (sans or files or [None])[0]
    except (OSError, subprocess.SubprocessError):
        return None


def chart(data, path):
    fp = font_path()
    prop = None
    if fp:
        from matplotlib import font_manager
        font_manager.fontManager.addfont(fp)
        prop = font_manager.FontProperties(fname=fp)
        plt.rcParams["font.family"] = prop.get_name()
    plt.rcParams["axes.unicode_minus"] = False
    results = data["results"]
    keys = list(results)
    labels = [LABELS.get(k, k) if fp else k for k in keys]
    means = [results[k]["summary"]["mean"] for k in keys]
    best = best_key(data)
    colors = ["#9aa0a6" if k == "random" else "#e4572e" if k == best else "#3d7ea6" for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1.65, 1]}, sharey=True)
    y = np.arange(len(keys))
    ax = axes[0]
    ax.barh(y, means, color=colors, height=0.64)
    for i, k in enumerate(keys):
        scores = [e["score"] for e in results[k]["episodes"]]
        offsets = np.linspace(-0.2, 0.2, len(scores)) if len(scores) > 1 else [0]
        ax.scatter(scores, i + np.array(offsets), s=9, color="#1f2933", alpha=0.28, zorder=3)
        ax.text(880, i, f"{means[i]:.1f}", va="center", ha="left", fontsize=10, fontweight="bold")
    ax.axvline(432, color="#555555", ls="--", lw=1)
    ax.axvline(864, color="#555555", ls=":", lw=1)
    ax.set_xlim(0, 980)
    ax.set_xticks([0, 200, 432, 600, 864])
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title("平均得分（点为每局得分）" if fp else "Mean score (dots: episodes)")
    ax.set_xlabel("得分；432 = 一面墙，864 = 两面墙" if fp else "Score")

    ax = axes[1]
    sizes = [results[k]["bytes"] for k in keys]
    ax.barh(y, sizes, color=colors, height=0.64)
    for i, (k, size) in enumerate(zip(keys, sizes)):
        ax.text(size + max(sizes) * 0.015, i, "—" if k == "random" else f"{size:,} B", va="center", fontsize=10)
    ax.set_xlim(0, max(sizes) * 1.25)
    ax.set_title("策略源文件大小（含注释）" if fp else "Policy file size")
    ax.set_xlabel("字节" if fp else "Bytes")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="x", alpha=0.2)
        a.set_axisbelow(True)
    n = len(data["config"]["seeds"])
    fig.suptitle(f"Atari Breakout：纯代码策略，不使用神经网络（每种策略 {n} 局）" if fp else f"Atari Breakout heuristic policies ({n} episodes each)",
                 fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def best_key(data):
    keys = [k for k, v in data["results"].items() if v["file"]]
    return max(keys, key=lambda k: (data["results"][k]["summary"]["mean"], -data["results"][k]["bytes"]))


def gameplay(data, path, seed=None):
    key = best_key(data)
    result = data["results"][key]
    if seed is None:
        # 选取分数最接近平均分的一局，避免只展示最好成绩。
        mean = result["summary"]["mean"]
        seed = min(result["episodes"], key=lambda e: (abs(e["score"] - mean), e["seed"]))["seed"]
    env = make_env(True)
    P = load_policy(ROOT / result["file"]).Policy
    frames = []
    total = [0]

    def capture(e, obs, score, frame):
        total[0] = frame
        # 开场较慢，后半程加快，展示完整一局。
        interval = 4 if frame <= 1200 else 100
        if frame % interval == 0:
            im = Image.fromarray(e.render()).resize((320, 420), Image.Resampling.NEAREST)
            canvas = Image.new("RGB", (320, 450), (15, 15, 18))
            canvas.paste(im, (0, 30))
            d = ImageDraw.Draw(canvas)
            speed = "1x" if frame <= 1200 else "25x"
            d.text((8, 9), f"{key.split('_')[0]} | seed {seed} | score {score} | {speed}", fill=(255, 255, 255))
            frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=64))

    ep = run_episode(env, P, seed, capture, diverse=data["config"].get("diverse_initial_moves", False))
    final = Image.fromarray(env.render()).resize((320, 420), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (320, 450), (15, 15, 18))
    canvas.paste(final, (0, 30))
    ImageDraw.Draw(canvas).text((8, 9), f"{key.split('_')[0]} | seed {seed} | final score {ep['score']}", fill=(255, 255, 255))
    frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=64))
    env.close()
    # 控制总帧数，保持文件较小。
    if len(frames) > 550:
        stride = int(np.ceil(len(frames) / 550))
        frames = frames[:-1:stride] + frames[-1:]
    durations = [66] * len(frames)
    durations[-1] = 1500
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"GIF: {key}, seed={seed}, score={ep['score']}, frames={len(frames)}, bytes={path.stat().st_size}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=str(ROOT / "outputs" / "results.json"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    with open(args.results, encoding="utf-8") as f:
        data = json.load(f)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    chart(data, out / "benchmark_card.png")
    gameplay(data, out / "gameplay.gif", args.seed)


if __name__ == "__main__":
    main()
