#!/usr/bin/env python3
"""确定性地生成约 12 万字符的多文档语料和带标准答案的问答。

48 份 2026 年的“AI 发布 / 基础设施事故”报告，关键事实分别埋在开头、中间和结尾。
只用 Python 标准库，固定随机种子，重复运行结果完全一致。

用法：python3 data/generate_corpus.py
输出：data/corpus.txt、data/ground_truth.json
"""
from __future__ import annotations

import json
import os
import random

SEED = 20261219
N_DOCS = 48
TARGET_CHARS = 120_000
HERE = os.path.dirname(os.path.abspath(__file__))

# (doc_index 从 1 开始, 位置, 事实句子, 问题, 答案, 抽取正则)
PLANTED = [
    (2, "beginning",
     "Audit marker: during incident INC-2026-0142 the p99 latency on the Atlas inference gateway spiked to 1840 ms.",
     "During incident INC-2026-0142, to how many milliseconds did the p99 latency on the Atlas inference gateway spike?",
     "1840",
     r"incident (INC-\d{4}-\d{4}) the p99 latency on the Atlas inference gateway spiked to (\d+) ms"),
    (3, "beginning",
     "Audit marker: the Helios-3 release cut median time-to-first-token to 92 ms across all regions.",
     "In the Helios-3 release, to how many milliseconds was the median time-to-first-token cut?",
     "92",
     r"the (Helios-\d+) release cut median time-to-first-token to (\d+) ms"),
    (23, "middle",
     "Audit marker: after the quantized KV-cache migration, serving cost fell by 37.5 percent (incident INC-2026-0733).",
     "After the quantized KV-cache migration, by what percent did serving cost fall?",
     "37.5",
     r"quantized KV-cache migration, serving cost fell by ([\d.]+) percent"),
    (25, "middle",
     "Audit marker: the regional outage INC-2026-0811 lasted 46 minutes in region eu-west.",
     "Which incident ID identifies the regional outage that lasted 46 minutes in region eu-west?",
     "INC-2026-0811",
     r"regional outage (INC-\d{4}-\d{4}) lasted 46 minutes in region eu-west"),
    (46, "end",
     "Audit marker: on 2026-11-28, model Nimbus-7 reached the 1M-token context milestone.",
     "Which model reached the 1M-token context milestone on 2026-11-28?",
     "Nimbus-7",
     r"model ([A-Z][A-Za-z]+-\d+) reached the 1M-token context milestone"),
    (48, "end",
     "Audit marker: in the final audit, checkpoint Aurora-12 recovered 99.2 percent of dropped requests.",
     "In the final audit, what percent of dropped requests did checkpoint Aurora-12 recover?",
     "99.2",
     r"checkpoint (Aurora-\d+) recovered ([\d.]+) percent of dropped requests"),
]

PRODUCTS = ["Orion", "Lyra", "Vega", "Draco", "Cygnus", "Aquila", "Pegasus", "Phoenix", "Hydra", "Corvus"]
REGIONS = ["us-east", "us-west", "eu-west", "eu-north", "ap-south", "ap-northeast", "sa-east"]
TEAMS = ["inference platform", "capacity planning", "model serving", "storage reliability", "release engineering",
         "evaluation", "networking", "developer experience"]
KINDS = ["AI release report", "Infrastructure incident report", "Capacity review", "Model evaluation digest"]
VERBS = ["rolled out", "validated", "benchmarked", "rebalanced", "drained", "replicated", "profiled", "patched",
         "shadow-tested", "canaried", "archived", "re-indexed"]
OBJECTS = ["the request router", "the embedding cache", "the batch scheduler", "the tokenizer service",
           "the checkpoint store", "the metrics pipeline", "the autoscaler", "the vector index",
           "the feature store", "the quota manager", "the log shipper", "the warmup pool"]
TAILS = ["without customer-visible impact.", "after a short soak period.", "while traffic stayed within budget.",
         "and recorded the outcome in the weekly review.", "ahead of the planned maintenance window.",
         "with no rollback required.", "as part of routine operations.", "before peak evening traffic."]


def _sentence(rng: random.Random) -> str:
    return (f"The {rng.choice(TEAMS)} team {rng.choice(VERBS)} {rng.choice(OBJECTS)} in {rng.choice(REGIONS)} "
            f"{rng.choice(TAILS)} Notes: queue depth {rng.randint(3, 900)}, shard {rng.randint(1, 64)}, "
            f"retry budget {rng.randint(1, 9)}.")


def build():
    rng = random.Random(SEED)
    planted_by_doc = {}
    for p in PLANTED:
        planted_by_doc.setdefault(p[0], []).append(p[2])

    docs = []
    for i in range(1, N_DOCS + 1):
        month = 1 + (i - 1) * 12 // N_DOCS
        day = 1 + (i * 7) % 27
        date = f"2026-{month:02d}-{day:02d}"
        header = (f"=== DOC {i:02d} | {date} | {KINDS[i % len(KINDS)]} | project {rng.choice(PRODUCTS)}-"
                  f"{rng.randint(1, 9)} ===")
        docs.append({"index": i, "header": header, "planted": planted_by_doc.get(i, []), "body": []})

    def render(d):
        lines = [d["header"]] + d["planted"] + d["body"]
        return "\n".join(lines)

    def total():
        return len("\n\n".join(render(d) for d in docs))

    # 轮流给每份报告加句子，直到达到目标长度
    k = 0
    while total() < TARGET_CHARS:
        docs[k % N_DOCS]["body"].append(_sentence(rng))
        k += 1

    corpus = "\n\n".join(render(d) for d in docs)

    # 文档边界（字符偏移）
    offsets, pos = [], 0
    for d in docs:
        text = render(d)
        offsets.append((d["index"], pos, pos + len(text)))
        pos += len(text) + 2

    qa = []
    for n, (doc_idx, location, sentence, question, answer, pattern) in enumerate(PLANTED, 1):
        start = corpus.index(sentence)
        qa.append({
            "id": f"q{n}",
            "question": question,
            "answer": answer,
            "location": location,
            "doc_index": doc_idx,
            "char_start": start,
            "char_end": start + len(sentence),
            "evidence": sentence,
            "extract_regex": pattern,
        })
    truth = {
        "seed": SEED,
        "documents": N_DOCS,
        "corpus_chars": len(corpus),
        "doc_offsets": [{"doc_index": a, "start": b, "end": c} for a, b, c in offsets],
        "qa": qa,
    }
    return corpus, truth


def main():
    corpus, truth = build()
    with open(os.path.join(HERE, "corpus.txt"), "w", encoding="utf-8") as f:
        f.write(corpus)
    with open(os.path.join(HERE, "ground_truth.json"), "w", encoding="utf-8") as f:
        json.dump(truth, f, ensure_ascii=False, indent=2)
    print(f"corpus.txt: {len(corpus)} chars, {truth['documents']} documents")
    for q in truth["qa"]:
        print(f"  {q['id']} [{q['location']:9s}] doc {q['doc_index']:02d} @ char {q['char_start']:>6d} -> {q['answer']}")


if __name__ == "__main__":
    main()
