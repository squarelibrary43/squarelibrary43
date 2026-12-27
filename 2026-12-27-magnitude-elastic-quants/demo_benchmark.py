#!/usr/bin/env python3
"""Mini-Elastic-Quants：零 API Key、纯 NumPy CPU 的 Elastic Quants（EQ1–EQ4）嵌套位平面复刻基准。

运行：python3 demo_benchmark.py
输出：runs/latest_report.json、runs/latest_report.md、runs/packed/ 下的打包文件。
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mini_eq.codec import (BLOCK, TIER_BLOCK_BYTES, TIER_BPW, decode_blocks, decode_nested,  # noqa: E402
                           encode_nested, read_nested_file, rtn_dequantize, rtn_quantize,
                           write_nested_files, write_rtn_file)
from mini_eq.metrics import fidelity  # noqa: E402
from mini_eq.model import (SEED, accuracy, forward, inject_weight_outliers, make_data,  # noqa: E402
                           train_mlp)
from mini_eq.qad import qad_lite  # noqa: E402
from mini_eq.rht import outlier_stats, rht_forward, rht_inverse  # noqa: E402

RUNS = HERE / "runs"
PACKED = RUNS / "packed"


def bench_rht(weights, x_eval):
    rng = np.random.default_rng(SEED)
    g = rng.standard_normal((512, 256)).astype(np.float32)
    g[:, [5, 100]] *= 25.0
    w_all = np.concatenate([w.reshape(-1, w.shape[-1]) for w in weights], axis=0)
    out = {
        "gaussian_with_outliers": {"before": outlier_stats(g), "after": outlier_stats(rht_forward(g))},
        "teacher_weights": {"before": outlier_stats(w_all), "after": outlier_stats(rht_forward(w_all))},
        "eval_activations": {"before": outlier_stats(x_eval), "after": outlier_stats(rht_forward(x_eval))},
        "roundtrip_max_abs_err_weights": float(np.max(np.abs(rht_inverse(rht_forward(w_all)) - w_all))),
        "roundtrip_max_abs_err_activations": float(np.max(np.abs(rht_inverse(rht_forward(x_eval)) - x_eval))),
        "roundtrip_max_abs_err_activations_float64": float(np.max(np.abs(
            rht_inverse(rht_forward(x_eval, dtype=np.float64), dtype=np.float64) - x_eval.astype(np.float64)))),
    }
    return out


def weight_mse(weights, qw):
    num = sum(float(np.sum((a - b) ** 2)) for a, b in zip(weights, qw))
    den = sum(float(np.sum(a ** 2)) for a in weights)
    n = sum(a.size for a in weights)
    return num / n, num / den


def evaluate(params, qw, x, y, ref_logits, row_scales=None):
    logits = forward(params, x, weights=qw, row_scales=row_scales)
    f = fidelity(ref_logits, logits)
    f["accuracy"] = accuracy(logits, y)
    return f


def prefix_check(code_list, paths):
    blobs = {k: Path(paths[k]).read_bytes() for k in range(1, 5)}
    res = {"file_bytes": {f"EQ{k}": len(blobs[k]) for k in blobs}, "prefix": {},
           "decode_from_file_matches": {}}
    for k in range(1, 4):
        res["prefix"][f"EQ{k}_is_byte_prefix_of_EQ{k + 1}"] = blobs[k + 1][:len(blobs[k])] == blobs[k]
    for k in range(1, 4):
        res["prefix"][f"EQ{k}_is_byte_prefix_of_EQ4"] = blobs[4][:len(blobs[k])] == blobs[k]
    nblocks = sum(c.nblocks for c in code_list)
    res["blocks_total"] = nblocks
    res["bytes_per_block_measured"] = {}
    res["bpw_measured"] = {}
    for k in range(1, 5):
        res["bytes_per_block_measured"][f"EQ{k}"] = len(blobs[k]) / nblocks
        res["bpw_measured"][f"EQ{k}"] = len(blobs[k]) * 8 / (nblocks * BLOCK)
        parts = read_nested_file(paths[k], code_list, k)
        ok = True
        for c, (sc, inits, planes) in zip(code_list, parts):
            a = decode_blocks(sc, inits, planes, k)
            b = decode_blocks(c.scale_codes, c.inits, c.planes, k)
            ok = ok and bool(np.array_equal(a, b))
        res["decode_from_file_matches"][f"EQ{k}"] = ok
    res["upgrade_by_appending_planes"] = {
        "EQ1_bytes": len(blobs[1]),
        "append_plane1_bytes": len(blobs[2]) - len(blobs[1]),
        "append_plane2_bytes": len(blobs[3]) - len(blobs[2]),
        "append_plane3_bytes": len(blobs[4]) - len(blobs[3]),
    }
    res["companion_bytes"] = {name: (PACKED / f"nested.{name}").stat().st_size
                              for name in ("scale.f32", "row_scale.f16")}
    return res


def pct(x):
    return f"{100 * x:.2f}%"


def main():
    t0 = time.time()
    RUNS.mkdir(exist_ok=True)
    PACKED.mkdir(exist_ok=True)

    params, centers = train_mlp()
    params = inject_weight_outliers(params)
    weights = [p[0] for p in params]
    rng = np.random.default_rng(SEED + 1)
    x_cal, y_cal, _ = make_data(1024, rng, centers=centers)
    x_eval, y_eval, _ = make_data(2048, rng, centers=centers)
    ref_logits = forward(params, x_eval)
    ref_acc = accuracy(ref_logits, y_eval)
    teacher_cal_logits = forward(params, x_cal)
    t_train = time.time() - t0

    report = {
        "task": "Mini-Elastic-Quants recreation of Magnitude Elastic Quants EQ1-EQ4 nested planes",
        "date": "2026-12-27",
        "seed": SEED,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "teacher": {
            "architecture": "MLP 256-256-256-8 (ReLU), synthetic 8-class data, 3 input outlier channels",
            "params": int(sum(w.size for w in weights)),
            "fp32_eval_accuracy": ref_acc,
            "eval_samples": int(len(x_eval)),
            "calibration_samples": int(len(x_cal)),
        },
        "official_block_layout": {f"EQ{k}": {"bytes_per_256_block": TIER_BLOCK_BYTES[k],
                                             "bpw": round(TIER_BPW[k], 4)} for k in range(1, 5)},
    }
    report["rht256"] = bench_rht(weights, x_eval)

    results = {}
    packed_info = {}
    for use_rht in (True, False):
        tag = "rht" if use_rht else "no_rht"
        nested = [encode_nested(w, use_rht=use_rht) for w in weights]
        paths = write_nested_files(nested, str(PACKED / f"nested_{tag}"))
        if use_rht:
            for ext in ("scale.f32", "row_scale.f16"):
                (PACKED / f"nested.{ext}").write_bytes((PACKED / f"nested_{tag}.{ext}").read_bytes())
            packed_info["nested_prefix_check"] = prefix_check(nested, paths)
        rtn_states, rtn_bytes = {}, {}
        for b in range(1, 5):
            st = [rtn_quantize(w, b, use_rht=use_rht) for w in weights]
            rtn_states[b] = st
            rtn_bytes[b] = write_rtn_file(st, str(PACKED / f"rtn_{tag}_{b}bit.rtn"))
        packed_info[f"rtn_separate_file_bytes_{tag}"] = {f"{b}bit": rtn_bytes[b] for b in rtn_bytes}
        packed_info[f"rtn_separate_total_bytes_{tag}"] = int(sum(rtn_bytes.values()))
        packed_info[f"nested_single_EQ4_file_bytes_{tag}"] = Path(paths[4]).stat().st_size

        for k in range(1, 5):
            qw = [decode_nested(c, k) for c in nested]
            mse, rel = weight_mse(weights, qw)
            row = {"weight_mse": mse, "weight_rel_mse": rel}
            row["before_qad"] = evaluate(params, qw, x_eval, y_eval, ref_logits)
            s_ls, s_kl, hist = qad_lite(params, qw, x_cal, teacher_cal_logits)
            row["after_qad_ls"] = evaluate(params, qw, x_eval, y_eval, ref_logits, row_scales=s_ls)
            row["after_qad_ls_kl"] = evaluate(params, qw, x_eval, y_eval, ref_logits, row_scales=s_kl)
            row["qad_private_row_scale_bytes_fp16"] = int(2 * sum(len(s) for s in s_kl))
            row["qad_row_scale_mean"] = [float(np.mean(s)) for s in s_kl]
            results[f"nested_EQ{k}_{tag}"] = row

            rb = [rtn_dequantize(st) for st in rtn_states[k]]
            mse, rel = weight_mse(weights, rb)
            results[f"rtn_{k}bit_{tag}"] = {"weight_mse": mse, "weight_rel_mse": rel,
                                            "metrics": evaluate(params, rb, x_eval, y_eval, ref_logits),
                                            "file_bytes": rtn_bytes[k]}
    report["results"] = results
    report["storage"] = packed_info

    # ---------------- markdown ----------------
    L = []
    L.append("# Mini-Elastic-Quants 实测报告（2026-12-27）\n")
    L.append(f"Python {platform.python_version()}，NumPy {np.__version__}，纯 CPU，随机种子 {SEED}。\n")
    L.append(f"教师模型：{report['teacher']['architecture']}，参数量 {report['teacher']['params']}，"
             f"FP32 测试准确率 {pct(ref_acc)}（测试 {len(x_eval)} 条，校准 {len(x_cal)} 条）。\n")
    L.append("## RHT256\n")
    L.append("| 对象 | max-abs 前 | max-abs 后 | max/RMS 前 | max/RMS 后 | 超额峰度 前 | 超额峰度 后 |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key, name in (("gaussian_with_outliers", "高斯 + 2 个离群列"), ("teacher_weights", "教师权重"),
                      ("eval_activations", "测试激活")):
        b = report["rht256"][key]["before"]
        a = report["rht256"][key]["after"]
        L.append(f"| {name} | {b['max_abs']:.4f} | {a['max_abs']:.4f} | {b['max_abs_over_rms']:.2f} | "
                 f"{a['max_abs_over_rms']:.2f} | {b['excess_kurtosis']:.2f} | {a['excess_kurtosis']:.2f} |")
    L.append(f"\nRHT256 往返最大绝对误差：权重 {report['rht256']['roundtrip_max_abs_err_weights']:.3e}，"
             f"激活 {report['rht256']['roundtrip_max_abs_err_activations']:.3e}（激活幅度最大 "
             f"{np.max(np.abs(x_eval)):.1f}，float32 舍入所致）；float64 下激活往返误差 "
             f"{report['rht256']['roundtrip_max_abs_err_activations_float64']:.3e}。\n")

    for tag, title in (("rht", "有 RHT256"), ("no_rht", "无 RHT256")):
        L.append(f"## 基准（{title}）\n")
        L.append("| 方案 | 权重 MSE | 相对 MSE | Forward KL ↓ | Top-1 一致率 ↑ | EAR ↑ | 任务准确率 |")
        L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        L.append(f"| FP32 参考 | 0 | 0 | 0 | 100.00% | 100.00% | {pct(ref_acc)} |")
        for k in range(1, 5):
            r = results[f"nested_EQ{k}_{tag}"]
            for stage, label in (("before_qad", "未拟合行缩放"), ("after_qad_ls", "+QAD-lite 最小二乘"),
                                 ("after_qad_ls_kl", "+QAD-lite 最小二乘+KL 梯度")):
                m = r[stage]
                L.append(f"| 嵌套 EQ{k} {label} | {r['weight_mse']:.6f} | {r['weight_rel_mse']:.5f} | "
                         f"{m['forward_kl']:.4f} | {pct(m['top1_agreement'])} | {pct(m['ear'])} | "
                         f"{pct(m['accuracy'])} |")
        for k in range(1, 5):
            r = results[f"rtn_{k}bit_{tag}"]
            m = r["metrics"]
            L.append(f"| 独立 RTN {k}-bit | {r['weight_mse']:.6f} | {r['weight_rel_mse']:.5f} | "
                     f"{m['forward_kl']:.4f} | {pct(m['top1_agreement'])} | {pct(m['ear'])} | "
                     f"{pct(m['accuracy'])} |")
        L.append("")

    pc = packed_info["nested_prefix_check"]
    L.append("## 存储与前缀检查（有 RHT 的嵌套编码）\n")
    L.append("| 档位 | 文件字节 | 实测字节/256 块 | 实测 bpw | 官方布局字节/块 | 官方 bpw |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for k in range(1, 5):
        L.append(f"| EQ{k} | {pc['file_bytes'][f'EQ{k}']} | {pc['bytes_per_block_measured'][f'EQ{k}']:.0f} | "
                 f"{pc['bpw_measured'][f'EQ{k}']:.4f} | {TIER_BLOCK_BYTES[k]} | {TIER_BPW[k]:.4f} |")
    L.append("")
    L.append(f"- 前缀检查：{json.dumps(pc['prefix'], ensure_ascii=False)}")
    L.append(f"- 从文件读回解码与内存解码一致：{json.dumps(pc['decode_from_file_matches'], ensure_ascii=False)}")
    L.append(f"- 升级追加字节：{json.dumps(pc['upgrade_by_appending_planes'], ensure_ascii=False)}")
    L.append(f"- 伴随文件字节：{json.dumps(pc['companion_bytes'], ensure_ascii=False)}")
    for tag in ("rht", "no_rht"):
        sep = packed_info[f"rtn_separate_total_bytes_{tag}"]
        one = packed_info[f"nested_single_EQ4_file_bytes_{tag}"]
        L.append(f"- [{tag}] 独立 RTN 四份文件：{json.dumps(packed_info[f'rtn_separate_file_bytes_{tag}'])}，"
                 f"合计 {sep} B；嵌套只需一份 EQ4 文件 {one} B（四档之和/嵌套 = {sep / one:.3f}×）")
    L.append("")
    elapsed = time.time() - t0
    report["timing_seconds"] = {"train": round(t_train, 3), "total": round(elapsed, 3)}
    L.append(f"总耗时：{elapsed:.2f} 秒。\n")
    md = "\n".join(L)
    (RUNS / "latest_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (RUNS / "latest_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
