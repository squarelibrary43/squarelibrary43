#!/usr/bin/env python3
"""Mini-RLM 对比演示：直接提示截断 vs 迷你递归语言模型。

用法：
  python3 demo_benchmark.py                     # 默认 LocalRulePlanner，零 API Key
  python3 demo_benchmark.py --ollama-model NAME # 可选：用本机 Ollama 模型写检查/切分代码
  python3 demo_benchmark.py --budget 8000 --docs-per-chunk 2

输出 runs/latest_trace.json（完整结构化轨迹）。仅用 Python 标准库。
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rlm import MiniRLMEngine, LocalRulePlanner, OllamaPlanner, run_baseline  # noqa: E402
from data.generate_corpus import build  # noqa: E402


def norm(x) -> str:
    return "" if x is None else str(x).strip().lower()


def grade(answers, qa):
    gold = {q["id"]: q for q in qa}
    rows = []
    for a in answers:
        q = gold[a["id"]]
        rows.append({
            "id": q["id"], "location": q["location"], "doc_index": q["doc_index"],
            "char_start": q["char_start"], "question": q["question"], "expected": q["answer"],
            "answer": a["answer"], "correct": norm(a["answer"]) == norm(q["answer"]),
            "evidence": a.get("evidence"), "source_chunk": a.get("source_chunk"),
        })
    return rows


def stats(rows):
    n = len(rows)
    c = sum(r["correct"] for r in rows)
    by_loc = {}
    for loc in ("beginning", "middle", "end"):
        sub = [r for r in rows if r["location"] == loc]
        by_loc[loc] = f"{sum(r['correct'] for r in sub)}/{len(sub)}"
    return {"correct": c, "total": n, "accuracy": round(c / n, 4) if n else 0.0, "by_location": by_loc}


def fmt_table(headers, rows):
    widths = [len(h) for h in headers]
    for r in rows:
        for i, v in enumerate(r):
            widths[i] = max(widths[i], len(str(v)))
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    def fmt(r):
        return "| " + " | ".join(str(v).ljust(widths[i]) for i, v in enumerate(r)) + " |"
    return "\n".join([line, fmt(headers), line] + [fmt(r) for r in rows] + [line])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Mini-RLM benchmark (free, no API key, stdlib only)")
    ap.add_argument("--budget", type=int, default=8000, help="工作上下文预算（字符），默认 8000")
    ap.add_argument("--docs-per-chunk", type=int, default=2, help="每个子代理分片包含的文档数，默认 2")
    ap.add_argument("--ollama-model", default=None, help="可选：本机 Ollama 模型名（零 API Key）")
    ap.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    ap.add_argument("--trace", default=os.path.join(HERE, "runs", "latest_trace.json"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    t_all = time.perf_counter()
    corpus, truth = build()
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    with open(os.path.join(HERE, "data", "corpus.txt"), "w", encoding="utf-8") as f:
        f.write(corpus)
    with open(os.path.join(HERE, "data", "ground_truth.json"), "w", encoding="utf-8") as f:
        json.dump(truth, f, ensure_ascii=False, indent=2)
    qa = truth["qa"]
    questions = [{"id": q["id"], "question": q["question"]} for q in qa]

    planner = LocalRulePlanner()
    if args.ollama_model:
        planner = OllamaPlanner(args.ollama_model, host=args.ollama_host)
        if not planner.available():
            print(f"[warn] 本机 Ollama ({args.ollama_host}) 不可用，规划器会回退到规则代码。")

    baseline = run_baseline(corpus, questions, budget_chars=args.budget)
    engine = MiniRLMEngine(planner=planner, budget_chars=args.budget, docs_per_chunk=args.docs_per_chunk)
    rlm = engine.run(corpus, questions)

    b_rows = grade(baseline["answers"], qa)
    r_rows = grade(rlm["answers"], qa)
    b_stats, r_stats = stats(b_rows), stats(r_rows)

    qa_results = []
    for b, r, q in zip(b_rows, r_rows, qa):
        qa_results.append({
            "id": q["id"], "location": q["location"], "doc_index": q["doc_index"],
            "char_start": q["char_start"], "question": q["question"], "expected": q["answer"],
            "baseline_answer": b["answer"], "baseline_correct": b["correct"],
            "rlm_answer": r["answer"], "rlm_correct": r["correct"],
            "rlm_evidence": r["evidence"], "rlm_source_chunk": r["source_chunk"],
        })

    summary = {
        "title": "Mini-RLM recreation of the INTELLECT-4 Recursive Language Model runtime",
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "corpus_chars": len(corpus),
        "documents": truth["documents"],
        "questions": len(qa),
        "budget_chars": args.budget,
        "docs_per_chunk": args.docs_per_chunk,
        "planner": rlm["planner"],
        "baseline_accuracy": b_stats["accuracy"],
        "rlm_accuracy": r_stats["accuracy"],
        "baseline_correct": f"{b_stats['correct']}/{b_stats['total']}",
        "rlm_correct": f"{r_stats['correct']}/{r_stats['total']}",
        "rlm_repl_steps": rlm["repl_steps"],
        "rlm_subagent_calls": rlm["subagent_calls"],
        "rlm_compactions": rlm["compactions"],
        "rlm_peak_working_context_chars": rlm["peak_working_context_chars"],
        "rlm_final_working_context_chars": rlm["final_working_context_chars"],
        "baseline_runtime_ms": baseline["runtime_ms"],
        "rlm_runtime_ms": rlm["runtime_ms"],
        "total_runtime_ms": round((time.perf_counter() - t_all) * 1000, 3),
        "free": True,
        "api_key_required": False,
    }

    trace = {
        "summary": summary,
        "baseline": {**{k: v for k, v in baseline.items() if k != "answers"}, "answers": b_rows,
                     "stats": b_stats},
        "rlm": {**{k: v for k, v in rlm.items()}, "answers_graded": r_rows, "stats": r_stats},
        "steps": engine.steps,
        "subagent_calls": engine.subagent_calls,
        "compactions": engine.compactions,
        "qa_results": qa_results,
        "corpus_meta": {"documents": truth["documents"], "doc_offsets": truth["doc_offsets"],
                        "planted_facts": [{k: q[k] for k in ("id", "location", "doc_index", "char_start",
                                                              "char_end", "evidence")} for q in qa]},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.trace)), exist_ok=True)
    with open(args.trace, "w", encoding="utf-8") as f:
        json.dump(trace, f, ensure_ascii=False, indent=2)

    if not args.quiet:
        print("=" * 78)
        print("Mini-RLM 演示：INTELLECT-4 递归语言模型（RLM）运行机制复刻")
        print("完全免费 · 零 API Key · 仅 Python 标准库 · Python", platform.python_version())
        print("=" * 78)
        print(f"语料：{len(corpus):,} 字符，{truth['documents']} 份文档；问题 {len(qa)} 个；"
              f"工作上下文预算 {args.budget:,} 字符；规划器 {rlm['planner']}")
        for note in rlm["planner_notes"]:
            print("  [planner]", note)
        print()
        headers = ["Metric", "Baseline (Direct Truncation)", "Mini-RLM"]
        rows = [
            ["Accuracy", f"{b_stats['accuracy'] * 100:.1f}%", f"{r_stats['accuracy'] * 100:.1f}%"],
            ["Facts found (correct)", f"{b_stats['correct']}/{b_stats['total']}",
             f"{r_stats['correct']}/{r_stats['total']}"],
            ["  beginning facts", b_stats["by_location"]["beginning"], r_stats["by_location"]["beginning"]],
            ["  middle facts", b_stats["by_location"]["middle"], r_stats["by_location"]["middle"]],
            ["  end facts", b_stats["by_location"]["end"], r_stats["by_location"]["end"]],
            ["Input chars visible", f"{baseline['visible_chars']:,} / {len(corpus):,}",
             f"{len(corpus):,} / {len(corpus):,} (in REPL)"],
            ["REPL steps", "-", str(rlm["repl_steps"])],
            ["Sub-agent calls", "-", str(rlm["subagent_calls"])],
            ["Compactions", "-", str(rlm["compactions"])],
            ["Peak working context (chars)", f"{baseline['visible_chars']:,}",
             f"{rlm['peak_working_context_chars']:,}"],
            ["Final working context (chars)", f"{baseline['visible_chars']:,}",
             f"{rlm['final_working_context_chars']:,}"],
            ["Runtime (ms)", f"{baseline['runtime_ms']:.1f}", f"{rlm['runtime_ms']:.1f}"],
        ]
        print(fmt_table(headers, rows))
        print()
        print(fmt_table(["Q", "Location", "Char pos", "Expected", "Baseline", "Mini-RLM"],
                        [[q["id"], q["location"], f"{q['char_start']:,}", q["expected"],
                          ("OK " if q["baseline_correct"] else "MISS ") + str(q["baseline_answer"]),
                          ("OK " if q["rlm_correct"] else "MISS ") + str(q["rlm_answer"])]
                         for q in qa_results]))
        if engine.compactions:
            print()
            print(fmt_table(["Compaction", "At step", "Before chars", "After chars", "Before tok~", "After tok~",
                             "Reduction", "Facts kept"],
                            [[c["index"], c["at_step"], f"{c['before_chars']:,}", f"{c['after_chars']:,}",
                              f"{c['before_tokens_est']:,}", f"{c['after_tokens_est']:,}",
                              f"{c['reduction_pct']}%", c["facts_preserved"]] for c in engine.compactions]))
        print()
        print(f"轨迹已保存：{os.path.relpath(args.trace, HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
