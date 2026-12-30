import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import load_policy, make_env, run_episode

POLICIES = sorted((ROOT / "policies").glob("v*.py"))
ALLOWED_IMPORTS = set()  # 所有策略只使用 Python 内置功能


def make(path):
    p = load_policy(path).Policy()
    p.reset()
    return p


@pytest.fixture(scope="module")
def env():
    e = make_env()
    yield e
    e.close()


def test_all_versions_exist():
    assert [p.name.split("_")[0] for p in POLICIES] == ["v0", "v1", "v2", "v3", "v3b", "v4", "v5"]


@pytest.mark.parametrize("path", POLICIES, ids=lambda p: p.stem)
def test_pure_python_and_valid_actions(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert not imports, "策略应只使用 Python 内置功能"
    p = make(path)
    ram = np.zeros(128, dtype=np.uint8)
    ram[57] = 5
    assert p.act(ram, 0) == 1
    for step, (x, y) in enumerate([(80, 100), (82, 102), (84, 104), (86, 106)], 1):
        ram[99], ram[101], ram[72], ram[108] = x, y, 120, 8
        assert p.act(ram, step) in (0, 1, 2, 3)


@pytest.mark.parametrize("path", [p for p in POLICIES if not p.name.startswith("v0")], ids=lambda p: p.stem)
def test_prediction_and_wall_reflection(path):
    predict = load_policy(path).predict_landing
    assert predict(100, 100, 1, -1) is None
    direct = predict(100, 167, 1, 1)
    assert 109 <= direct <= 112
    reflected = predict(198, 167, 1, 1)
    assert 56 <= reflected < 200


@pytest.mark.parametrize("path", POLICIES, ids=lambda p: p.stem)
def test_policy_beats_random_in_short_run(path, env):
    ep = run_episode(env, load_policy(path).Policy, 0, max_frames=1500)
    assert ep["score"] >= 10
    assert ep["frames"] == 1500


def test_deterministic_replay(env):
    P = load_policy(ROOT / "policies" / "v5_fractional_paddle.py").Policy
    a = run_episode(env, P, 3, max_frames=3000)
    b = run_episode(env, P, 3, max_frames=3000)
    assert a == b


def test_final_policy_escapes_loop(env):
    P = load_policy(ROOT / "policies" / "v5_fractional_paddle.py").Policy
    ep = run_episode(env, P, 2, max_frames=20000)
    assert ep["score"] > 432
    assert ep["board_clears"][0]["score"] > 0
    assert ep["board_clears"][0]["score"] == 432


def test_random_baseline_reproducible(env):
    a = run_episode(env, None, 1)
    b = run_episode(env, None, 1)
    assert a == b
    assert a["end"] in ("terminated", "truncated", "frame_limit")


def test_saved_results_are_consistent():
    path = ROOT / "outputs" / "results.json"
    if not path.exists():
        pytest.skip("尚未生成完整评测结果")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "random" in data["results"]
    for p in POLICIES:
        result = data["results"][p.stem]
        assert result["bytes"] == p.stat().st_size
        assert len(result["episodes"]) >= 30
        scores = [e["score"] for e in result["episodes"]]
        assert result["summary"]["mean"] == pytest.approx(float(np.mean(scores)), abs=0.01)


def test_visual_outputs():
    from PIL import Image
    card = ROOT / "outputs" / "benchmark_card.png"
    gif = ROOT / "outputs" / "gameplay.gif"
    if not card.exists() or not gif.exists():
        pytest.skip("尚未生成图像")
    with Image.open(card) as im:
        assert im.size[0] > 500
    with Image.open(gif) as im:
        assert im.format == "GIF" and im.n_frames > 1
    assert gif.stat().st_size < 5_000_000
