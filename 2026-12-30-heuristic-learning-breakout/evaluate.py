"""统一评测：所有策略使用相同的固定种子和开局随机空动作。"""
import argparse
import importlib.util
import json
import os
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np

gym.register_envs(ale_py)

ROOT = Path(__file__).resolve().parent
MAX_FRAMES = 108000
_ENV = None
_CACHE = {}


def load_policy(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("policy_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_env(render=False):
    return gym.make(
        "ALE/Breakout-v5",
        obs_type="ram",
        frameskip=1,
        repeat_action_probability=0.0,
        render_mode="rgb_array" if render else None,
    )


def reset_episode(env, seed, diverse=False):
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    noops = int(rng.integers(0, 31))
    for _ in range(noops):
        obs, _, term, trunc, info = env.step(0)
        if term or trunc:
            break
    if diverse:
        # 补充评测：开局再随机移动挡板，产生更多不同的起始状态。
        moves = int(rng.integers(0, 21))
        direction = int(rng.choice([2, 3]))
        for _ in range(moves):
            obs, _, term, trunc, info = env.step(direction)
            if term or trunc:
                break
    return obs, noops, info


def run_episode(env, Policy, seed, callback=None, max_frames=MAX_FRAMES, diverse=False):
    obs, noops, info = reset_episode(env, seed, diverse)
    policy = None
    rng = np.random.default_rng(100000 + seed)
    if Policy is not None:
        policy = Policy()
        policy.reset()
    score = 0
    bricks = 0
    frames = 0
    lives = int(info.get("lives", 5))
    life_losses = []
    last_score_frame = 0
    max_gap = 0
    clears = []
    done_reason = "frame_limit"
    while frames < max_frames:
        action = int(rng.integers(0, 4)) if policy is None else int(policy.act(obs, frames))
        obs, reward, term, trunc, info = env.step(action)
        frames += 1
        if reward:
            score += int(reward)
            bricks += 1
            max_gap = max(max_gap, frames - last_score_frame)
            last_score_frame = frames
            # 每面墙有 6 × 18 = 108 块砖。
            if bricks % 108 == 0:
                clears.append({"frame": frames, "score": score})
        new_lives = info.get("lives", lives)
        if new_lives < lives:
            life_losses.append({"frame": frames, "score": score, "lives": int(new_lives),
                                "ball_x": int(obs[99]), "paddle_x": int(obs[72])})
        lives = new_lives
        if callback is not None:
            if callback(env, obs, score, frames) is False:
                break
        if term or trunc:
            done_reason = "terminated" if term else "truncated"
            break
    max_gap = max(max_gap, frames - last_score_frame)
    return {
        "seed": seed,
        "noops": noops,
        "score": score,
        "bricks": bricks,
        "frames": frames,
        "end": done_reason,
        "lives_left": int(lives),
        "life_losses": life_losses,
        "board_clears": clears,
        "last_score_frame": last_score_frame,
        "max_frames_without_score": max_gap,
    }


def _init():
    global _ENV
    _ENV = make_env(False)


def _work(job):
    key, path, seed, diverse = job
    if path is None:
        P = None
    else:
        if path not in _CACHE:
            _CACHE[path] = load_policy(path).Policy
        P = _CACHE[path]
    return key, run_episode(_ENV, P, seed, diverse=diverse)


def summarize(episodes):
    scores = [e["score"] for e in episodes]
    return {
        "n": len(scores),
        "mean": round(statistics.mean(scores), 2),
        "median": statistics.median(scores),
        "std": round(statistics.pstdev(scores), 2),
        "min": min(scores),
        "max": max(scores),
        "mean_frames": round(statistics.mean(e["frames"] for e in episodes), 1),
        "terminated": sum(e["end"] == "terminated" for e in episodes),
        "truncated": sum(e["end"] == "truncated" for e in episodes),
        "frame_limit": sum(e["end"] == "frame_limit" for e in episodes),
         "episodes_with_first_clear": sum(len(e["board_clears"]) >= 1 for e in episodes),
        "episodes_with_second_clear": sum(len(e["board_clears"]) >= 2 for e in episodes),
        "full_scores": sum(e["score"] == 864 for e in episodes),
    }


def start_key(seed, diverse=False):
    rng = np.random.default_rng(seed)
    noops = int(rng.integers(0, 31))
    if diverse:
        moves = int(rng.integers(0, 21))
        direction = int(rng.choice([2, 3]))
        return (noops, moves, direction if moves else 0)
    return (noops,)


def run_all(targets, seeds, workers=8, diverse=False):
    # 确定性策略在完全相同的开局动作下结果相同，只计算一次并复制结果。
    jobs = []
    representatives = {}
    members = {}
    for k, path in targets.items():
        for s in seeds:
            if path is None:
                job_key = (k, s)
            else:
                gk = (k, start_key(s, diverse))
                if gk in representatives:
                    members[representatives[gk]].append(s)
                    continue
                job_key = (k, s)
                representatives[gk] = job_key
            members[job_key] = [s]
            jobs.append((k, path, s, diverse))
    results = {k: [] for k in targets}

    def collect(k, ep):
        group = members[(k, ep["seed"])]
        for s in group:
            copied = json.loads(json.dumps(ep))
            copied["seed"] = s
            results[k].append(copied)

    if workers <= 1:
        _init()
        for count, (k, ep) in enumerate(map(_work, jobs), 1):
            collect(k, ep)
    else:
        with Pool(workers, initializer=_init) as pool:
            for count, (k, ep) in enumerate(pool.imap_unordered(_work, jobs, chunksize=1), 1):
                collect(k, ep)
                if count % 20 == 0 or count == len(jobs):
                    print(f"进度：{count}/{len(jobs)}", file=sys.stderr, flush=True)
    out = {}
    for k, path in targets.items():
        episodes = sorted(results[k], key=lambda e: e["seed"])
        out[k] = {
            "file": None if path is None else os.path.relpath(path, ROOT),
            "bytes": 0 if path is None else Path(path).stat().st_size,
            "summary": summarize(episodes),
            "episodes": episodes,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0, help="起始种子")
    parser.add_argument("--policies", nargs="*", help="只评测指定策略文件")
    parser.add_argument("--no-random", action="store_true")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--output", default=str(ROOT / "outputs" / "results.json"))
    parser.add_argument("--diverse", action="store_true", help="开局额外随机移动挡板的补充评测")
    args = parser.parse_args()
    paths = [Path(p).resolve() for p in args.policies] if args.policies else sorted((ROOT / "policies").glob("v*.py"))
    targets = {} if args.no_random else {"random": None}
    for p in paths:
        targets[p.stem] = str(p)
    seeds = list(range(args.seed, args.seed + args.episodes))
    results = run_all(targets, seeds, args.workers, args.diverse)
    data = {
        "config": {
            "env": "ALE/Breakout-v5",
            "obs_type": "ram",
            "frameskip": 1,
            "repeat_action_probability": 0.0,
             "random_noops": [0, 30],
            "diverse_initial_moves": args.diverse,
            "seeds": seeds,
            "max_frames": MAX_FRAMES,
            "gymnasium": gym.__version__,
            "ale_py": __import__("importlib.metadata", fromlist=["version"]).version("ale-py"),
        },
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{'policy':30s} {'bytes':>6s} {'mean':>8s} {'median':>8s} {'min':>6s} {'max':>6s}")
    for k, v in results.items():
        s = v["summary"]
        print(f"{k:30s} {v['bytes']:6d} {s['mean']:8.2f} {s['median']:8.1f} {s['min']:6d} {s['max']:6d}"
               f"  ended={s['terminated']} truncated={s['truncated']} limit={s['frame_limit']} first_clear={s['episodes_with_first_clear']}")


if __name__ == "__main__":
    main()
