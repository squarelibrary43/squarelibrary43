#!/usr/bin/env python3
"""Benchmark Mini-DT-OCR two-stage pipeline vs a naive single-stage baseline."""
from __future__ import annotations

import html
import json
import os
import platform
import re
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from mini_dt_ocr import synthetic_docs as S
from mini_dt_ocr.pipeline import parse_document, naive_parse_document, recognize_region, save_layout_overlay
from mini_dt_ocr.table_parser import teds, teds_s, ned, parse_html_table
from mini_dt_ocr.formula_parser import formula_similarity

RUNS = os.path.join(HERE, "runs")


def gt_markdown(doc):
    parts = []
    for r in doc["regions"]:
        if r["kind"] == "title":
            parts.append("# " + r["text"])
        elif r["kind"] == "formula":
            parts.append("$$" + r["latex"] + "$$")
        elif r["kind"] == "table":
            parts.append(r["html"])
        else:
            parts.append(r["text"])
    return "\n\n".join(parts)


def plain(md: str) -> str:
    s = re.sub(r"<[^>]+>", " ", md)
    s = html.unescape(s)
    s = s.replace("#", " ").replace("$", " ").replace("\\frac", " frac ")
    s = s.replace("{", " ").replace("}", " ").replace("^", " ").replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def anchors(doc):
    out = []
    for r in doc["regions"]:
        if r["kind"] == "table":
            rows = parse_html_table(r["html"])
            txt = rows[0][0]["text"] if rows and rows[0] else "table"
        elif r["kind"] == "formula":
            txt = r["latex"]
        else:
            txt = r["text"].split("\n")[0]
        out.append(txt)
    return out


def _norm_formula_token(s):
    return re.sub(r"\s+", "", s)


def find_anchor(stream: str, anchor: str, kind: str) -> int:
    if kind == "formula":
        a = _norm_formula_token(anchor)
        st = _norm_formula_token(stream)
        # map back approximately by searching simplified
        i = st.find(a)
        if i >= 0:
            return i
        # flattened forms: drop latex markup
        a2 = re.sub(r"[\\{}^_]", "", a).replace("frac", "")
        st2 = re.sub(r"[\\{}^_]", "", st).replace("frac", "")
        return st2.find(a2)
    return stream.find(anchor)


def reading_order_accuracy(doc, stream: str) -> float:
    pos = []
    for r, a in zip(doc["regions"], anchors(doc)):
        p = find_anchor(stream, a, r["kind"])
        pos.append(p)
    n = len(pos)
    if n < 2:
        return 1.0
    ok = 0
    tot = 0
    for i in range(n):
        for j in range(i + 1, n):
            tot += 1
            if pos[i] < 0 or pos[j] < 0:
                continue
            if pos[i] < pos[j]:
                ok += 1
    return ok / tot if tot else 1.0


def extract_tables(md: str):
    return re.findall(r"<table>.*?</table>", md, flags=re.S)


def table_scores(doc, md: str, naive=False):
    gts = [r["html"] for r in doc["regions"] if r["kind"] == "table"]
    if not gts:
        return None
    preds = extract_tables(md)
    ss, sf = [], []
    for i, gt in enumerate(gts):
        pred = preds[i] if i < len(preds) else ""
        if naive and not pred:
            # naive baseline emits no HTML: represent its flat lines as a single-column table
            lines = [ln.strip() for ln in md.splitlines() if ln.strip()]
            pred = "<table>" + "".join("<tr><td>" + html.escape(ln) + "</td></tr>" for ln in lines) + "</table>"
        ss.append(teds_s(pred, gt))
        sf.append(teds(pred, gt))
    return float(np.mean(ss)), float(np.mean(sf))


def extract_formulas(md: str):
    return re.findall(r"\$\$(.+?)\$\$", md, flags=re.S)


def formula_score(doc, md: str, naive=False):
    gts = [r["latex"] for r in doc["regions"] if r["kind"] == "formula"]
    if not gts:
        return None
    if not naive:
        preds = extract_formulas(md)
        vals = []
        for i, gt in enumerate(gts):
            pred = preds[i] if i < len(preds) else ""
            vals.append(formula_similarity(pred, gt))
        return float(np.mean(vals))
    # naive: formulas appear as plain lines; compare each GT against best matching window of naive lines
    lines = [ln.strip() for ln in md.splitlines() if ln.strip()]
    vals = []
    for gt in gts:
        best = 0.0
        for i in range(len(lines)):
            for j in range(i + 1, min(len(lines), i + 3) + 1):
                cand = " ".join(lines[i:j])
                best = max(best, formula_similarity(cand, gt))
        vals.append(best)
    return float(np.mean(vals))


def main():
    os.makedirs(RUNS, exist_ok=True)
    docs = S.all_documents()
    # warmup template cache
    parse_document(docs[0]["image"])

    rows = []
    t_two = 0.0
    t_naive = 0.0
    for doc in docs:
        name = doc["name"]
        Image.fromarray(doc["image"]).save(os.path.join(RUNS, f"{name}.png"))
        gt_md = gt_markdown(doc)
        t0 = time.perf_counter()
        res = parse_document(doc["image"])
        t_two += time.perf_counter() - t0
        t0 = time.perf_counter()
        nv = naive_parse_document(doc["image"])
        t_naive += time.perf_counter() - t0
        save_layout_overlay(doc["image"], res, os.path.join(RUNS, f"annotated_{name}.png"))
        with open(os.path.join(RUNS, f"parsed_{name}.md"), "w") as f:
            f.write(res.markdown + "\n")
        with open(os.path.join(RUNS, f"naive_{name}.md"), "w") as f:
            f.write(nv.markdown + "\n")
        with open(os.path.join(RUNS, f"parsed_{name}.json"), "w") as f:
            json.dump(res.json, f, ensure_ascii=False, indent=2)
        row = {"document": name}
        for label, out, is_naive in (("two_stage", res, False), ("naive", nv, True)):
            ts = table_scores(doc, out.markdown, naive=is_naive)
            fs = formula_score(doc, out.markdown, naive=is_naive)
            row[label] = {
                "reading_order": reading_order_accuracy(doc, out.markdown),
                "text_ned": ned(plain(out.markdown), plain(gt_md)),
                "table_teds_s": None if ts is None else ts[0],
                "table_teds": None if ts is None else ts[1],
                "formula_similarity": fs,
                "seconds": out.timing,
            }
        rows.append(row)

    # region mode
    region_results = []
    crops = S.region_crops()
    fin_gt = [r for r in S.doc_financial_merged_table()["regions"] if r["kind"] == "table"][0]["html"]
    for c in crops:
        Image.fromarray(c["image"]).save(os.path.join(RUNS, f"{c['name']}.png"))
        out = recognize_region(c["image"], c["kind"])
        item = {"name": c["name"], "kind": c["kind"], "output": out}
        if c["kind"] == "table":
            item["teds_s"] = teds_s(out, fin_gt)
            item["teds"] = teds(out, fin_gt)
        elif c["kind"] == "formula":
            item["formula_similarity"] = formula_similarity(out, S.F1_TEX)
            item["ground_truth"] = S.F1_TEX
        else:
            item["text_ned"] = ned(out, c["text"])
            item["ground_truth"] = c["text"]
        region_results.append(item)

    def avg(label, key):
        vals = [r[label][key] for r in rows if r[label][key] is not None]
        return float(np.mean(vals)) if vals else None

    n = len(docs)
    summary = {
        "documents": rows,
        "region_mode": region_results,
        "aggregate": {
            "two_stage": {
                "reading_order": avg("two_stage", "reading_order"),
                "text_ned": avg("two_stage", "text_ned"),
                "table_teds_s": avg("two_stage", "table_teds_s"),
                "table_teds": avg("two_stage", "table_teds"),
                "formula_similarity": avg("two_stage", "formula_similarity"),
                "pages_per_second": n / t_two,
                "total_seconds": t_two,
            },
            "naive": {
                "reading_order": avg("naive", "reading_order"),
                "text_ned": avg("naive", "text_ned"),
                "table_teds_s": avg("naive", "table_teds_s"),
                "table_teds": avg("naive", "table_teds"),
                "formula_similarity": avg("naive", "formula_similarity"),
                "pages_per_second": n / t_naive,
                "total_seconds": t_naive,
            },
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pillow": Image.__version__ if hasattr(Image, "__version__") else ""},
    }
    try:
        import PIL
        summary["environment"]["pillow"] = PIL.__version__
    except Exception:
        pass
    with open(os.path.join(RUNS, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    def fmt(v, pct=False):
        if v is None:
            return "  -  "
        return f"{v * 100:6.2f}%" if pct else f"{v:6.4f}"

    print()
    print("Mini-DT-OCR benchmark (synthetic pages, CPU)")
    print(f"{'document':28} {'system':10} {'order':>8} {'NED':>8} {'TEDS-S':>8} {'TEDS':>8} {'formula':>8}")
    for r in rows:
        for label in ("two_stage", "naive"):
            m = r[label]
            print(f"{r['document']:28} {label:10} {fmt(m['reading_order'], True):>8} {fmt(m['text_ned']):>8} "
                  f"{fmt(m['table_teds_s'], True):>8} {fmt(m['table_teds'], True):>8} {fmt(m['formula_similarity'], True):>8}")
    print("-" * 86)
    for label in ("two_stage", "naive"):
        m = summary["aggregate"][label]
        print(f"{'AVERAGE':28} {label:10} {fmt(m['reading_order'], True):>8} {fmt(m['text_ned']):>8} "
              f"{fmt(m['table_teds_s'], True):>8} {fmt(m['table_teds'], True):>8} {fmt(m['formula_similarity'], True):>8} "
              f"{m['pages_per_second']:.2f} pages/s")
    print()
    print("Region-recognition mode:")
    for it in region_results:
        extra = {k: round(v, 4) for k, v in it.items() if isinstance(v, float)}
        print(f"  {it['name']:16} {it['kind']:8} {extra} -> {it['output'][:90]!r}")

    write_html(summary)
    print(f"\nSaved runs/summary.json, overlays, markdown and visualizer.html")


def write_html(summary):
    agg = summary["aggregate"]
    def cell(v, pct=False):
        if v is None:
            return "-"
        return f"{v*100:.2f}%" if pct else f"{v:.4f}"
    trs = []
    for r in summary["documents"]:
        for label in ("two_stage", "naive"):
            m = r[label]
            trs.append("<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                html.escape(r["document"]), label, cell(m["reading_order"], True), cell(m["text_ned"]),
                cell(m["table_teds_s"], True), cell(m["table_teds"], True), cell(m["formula_similarity"], True)))
    for label in ("two_stage", "naive"):
        m = agg[label]
        trs.append("<tr class='avg'><td>AVERAGE</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            label, cell(m["reading_order"], True), cell(m["text_ned"]), cell(m["table_teds_s"], True),
            cell(m["table_teds"], True), cell(m["formula_similarity"], True)))
    cards = []
    for r in summary["documents"]:
        name = r["document"]
        md = open(os.path.join(RUNS, f"parsed_{name}.md")).read()
        cards.append(f"<section><h3>{html.escape(name)}</h3><div class='pair'><figure><img src='runs/{name}.png'><figcaption>input</figcaption></figure>"
                     f"<figure><img src='runs/annotated_{name}.png'><figcaption>layout + reading order</figcaption></figure></div>"
                     f"<pre>{html.escape(md)}</pre></section>")
    regs = "".join(f"<li><b>{html.escape(it['name'])}</b> ({it['kind']}): <code>{html.escape(it['output'])}</code></li>" for it in summary["region_mode"])
    page = f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>Mini-DT-OCR benchmark</title>
<style>body{{font-family:sans-serif;margin:24px;background:#fafafa;color:#222}}table{{border-collapse:collapse;background:#fff}}
td,th{{border:1px solid #ccc;padding:6px 10px;text-align:right}}td:first-child,td:nth-child(2){{text-align:left}}
.avg{{font-weight:bold;background:#eef}}.pair{{display:flex;gap:12px;flex-wrap:wrap}}figure{{margin:0}}img{{max-width:460px;border:1px solid #ddd}}
pre{{background:#fff;border:1px solid #ddd;padding:10px;overflow:auto;white-space:pre-wrap}}</style></head><body>
<h1>Mini-DT-OCR：DT-OCR-1.0 两阶段文档解析本地复刻</h1>
<p>Two-Stage Mini-DT-OCR vs Naive Single-Stage Baseline。阅读顺序准确率、TEDS、公式相似度越高越好；文本 NED 越低越好。</p>
<table><tr><th>document</th><th>system</th><th>reading order</th><th>text NED</th><th>TEDS-S</th><th>TEDS</th><th>formula</th></tr>
{''.join(trs)}</table>
<p>吞吐：two-stage {agg['two_stage']['pages_per_second']:.2f} pages/s，naive {agg['naive']['pages_per_second']:.2f} pages/s（CPU，含本机实测）。</p>
<h2>Region mode</h2><ul>{regs}</ul>
{''.join(cards)}
</body></html>"""
    with open(os.path.join(HERE, "visualizer.html"), "w") as f:
        f.write(page)


if __name__ == "__main__":
    main()
