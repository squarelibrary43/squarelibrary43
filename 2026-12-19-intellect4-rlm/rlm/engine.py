"""MiniRLMEngine：INTELLECT-4 递归语言模型（RLM）运行机制的迷你复刻。

四个基本要素：
  (a) 超长输入存放在持久 Python REPL 的变量 CONTEXT 中；
  (b) 迭代执行代码，检查、索引、切分语料；
  (c) 子代理委派（SubAgentWorker / delegate_subagent）：各子代理只看一个分片，返回结构化发现；
  (d) 自动上下文压缩（compact_context）：工作上下文超过预算时，把较早步骤压成摘要，并记录压缩前后的 token 估计。

默认规划器 LocalRulePlanner 完全免费、零 API Key、零第三方依赖；
可选 OllamaPlanner 通过 urllib 调用本机免费的 Ollama HTTP 接口（同样零 API Key）。
"""
from __future__ import annotations

import json
import math
import re
import time
import urllib.request

from .repl import PersistentPythonREPL


def estimate_tokens(text: str) -> int:
    """粗略 token 估计：约 4 个字符 = 1 个 token。"""
    return math.ceil(len(text) / 4)


# ------------------------------------------------------------------ sub-agents
FACT_PATTERNS = [
    ("latency_spike", r"incident (INC-\d{4}-\d{4}) the p99 latency on the Atlas inference gateway spiked to (\d+) ms",
     lambda m: m.group(2)),
    ("ttft", r"the (Helios-\d+) release cut median time-to-first-token to (\d+) ms", lambda m: m.group(2)),
    ("cost_reduction", r"quantized KV-cache migration, serving cost fell by ([\d.]+) percent", lambda m: m.group(1)),
    ("outage_id", r"regional outage (INC-\d{4}-\d{4}) lasted (\d+) minutes in region ([\w-]+)", lambda m: m.group(1)),
    ("context_milestone", r"model ([A-Z][A-Za-z]+-\d+) reached the 1M-token context milestone", lambda m: m.group(1)),
    ("recovery", r"checkpoint (Aurora-\d+) recovered ([\d.]+) percent of dropped requests", lambda m: m.group(2)),
]


def extract_facts(text: str, chunk_id: int, doc_range: str) -> list:
    findings = []
    for line in text.splitlines():
        if "Audit marker:" not in line:
            continue
        for kind, pattern, pick in FACT_PATTERNS:
            m = re.search(pattern, line)
            if m:
                findings.append({
                    "kind": kind,
                    "value": pick(m),
                    "groups": list(m.groups()),
                    "evidence": line.strip(),
                    "chunk_id": chunk_id,
                    "doc_range": doc_range,
                })
    return findings


class SubAgentWorker:
    """子代理：只拿到一个隔离的语料分片，返回结构化发现（看不到完整 CONTEXT）。"""

    def __init__(self, worker_id: str):
        self.worker_id = worker_id

    def run(self, chunk_id: int, chunk_text: str, char_offset: int, doc_range: str) -> dict:
        return {
            "worker_id": self.worker_id,
            "chunk_id": chunk_id,
            "doc_range": doc_range,
            "char_offset": char_offset,
            "chunk_chars": len(chunk_text),
            "lines_scanned": len(chunk_text.splitlines()),
            "extractor": "rules",
            "findings": extract_facts(chunk_text, chunk_id, doc_range),
        }


class OllamaSubAgent(SubAgentWorker):
    """可选：让本机 Ollama 模型阅读分片并列出 Audit marker 行；结构化取值仍由规则完成。"""

    def __init__(self, worker_id: str, planner: "OllamaPlanner"):
        super().__init__(worker_id)
        self.planner = planner

    def run(self, chunk_id, chunk_text, char_offset, doc_range) -> dict:
        base = super().run(chunk_id, chunk_text, char_offset, doc_range)
        prompt = ("List every line that contains 'Audit marker:' from the document chunk below, verbatim, "
                  "one per line, or reply NONE.\n\n" + chunk_text)
        try:
            base["ollama_reply"] = self.planner.generate(prompt).strip()[:2000]
            base["extractor"] = "ollama(" + self.planner.model + ") listing + rules"
        except Exception as e:  # noqa: BLE001
            base["extractor"] = "rules (ollama unavailable: %s)" % e
        return base


# ------------------------------------------------------------------ planners
SYSTEM_PROMPT = (
    "You are a Recursive Language Model (RLM) controller. A very long corpus is stored in the persistent "
    "Python REPL variable CONTEXT; you never read it directly. You inspect, index and slice it by writing "
    "Python code, delegate isolated chunks to sub-agents, and finally answer the questions.\n"
)


class LocalRulePlanner:
    """默认规划器：确定性的规则规划器，驱动真实的 REPL 代码执行、切分、子代理调用与压缩。"""

    name = "LocalRulePlanner"

    def inspect_code(self) -> str:
        return (
            "import re\n"
            "doc_starts = [m.start() for m in re.finditer(r'^=== DOC (\\d+) \\|', CONTEXT, flags=re.M)]\n"
            "print(f'CONTEXT chars={len(CONTEXT)}, documents={len(doc_starts)}')\n"
            "print('first header:', CONTEXT.splitlines()[0])\n"
            "print('audit markers:', CONTEXT.count('Audit marker:'))\n"
        )

    def chunk_code(self, docs_per_chunk: int) -> str:
        return (
            f"DOCS_PER_CHUNK = {docs_per_chunk}\n"
            "bounds = doc_starts + [len(CONTEXT)]\n"
            "CHUNKS = []\n"
            "for i in range(0, len(doc_starts), DOCS_PER_CHUNK):\n"
            "    j = min(i + DOCS_PER_CHUNK, len(doc_starts))\n"
            "    CHUNKS.append({'chunk_id': len(CHUNKS), 'start': bounds[i], 'end': bounds[j],\n"
            "                   'doc_range': f'DOC {i + 1:02d}-DOC {j:02d}'})\n"
            "for c in CHUNKS:\n"
            "    print(c['chunk_id'], c['doc_range'], c['start'], c['end'], c['end'] - c['start'])\n"
        )

    def slice_code(self, chunk_id: int) -> str:
        return (
            f"c = CHUNKS[{chunk_id}]\n"
            "chunk_text = CONTEXT[c['start']:c['end']]\n"
            "print(f\"chunk {c['chunk_id']} {c['doc_range']}: {len(chunk_text)} chars, \"\n"
            "      f\"{chunk_text.count('Audit marker:')} audit markers\")\n"
        )


class OllamaPlanner(LocalRulePlanner):
    """可选规划器：调用本机 Ollama（默认 http://127.0.0.1:11434），零 API Key。

    让本地模型为“检查语料”和“切分语料”两步编写 Python 代码；若 Ollama 不可用或生成的
    代码执行失败，则回退到 LocalRulePlanner 的代码，并在轨迹中记录原因。
    """

    def __init__(self, model: str, host: str = "http://127.0.0.1:11434", timeout: float = 120.0):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.name = f"OllamaPlanner({model})"
        self.notes: list = []

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=3) as r:
                return r.status == 200
        except Exception:
            return False

    def generate(self, prompt: str) -> str:
        body = json.dumps({"model": self.model, "prompt": prompt, "stream": False}).encode()
        req = urllib.request.Request(self.host + "/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode()).get("response", "")

    @staticmethod
    def _extract_code(text: str) -> str:
        m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
        return (m.group(1) if m else text).strip() + "\n"

    def propose(self, instruction: str, fallback: str) -> str:
        try:
            code = self._extract_code(self.generate(SYSTEM_PROMPT + instruction))
            compile(code, "<ollama>", "exec")
            return code
        except Exception as e:  # noqa: BLE001
            self.notes.append(f"fallback to rule code: {type(e).__name__}: {e}")
            return fallback

    def inspect_code(self) -> str:
        return self.propose(
            "Write Python code that uses the variable CONTEXT (a str) and prints its length, the number of "
            "documents (headers look like '=== DOC 01 | ...'), and the count of 'Audit marker:'.",
            super().inspect_code())

    def chunk_code(self, docs_per_chunk: int) -> str:
        return self.propose(
            "doc_starts is a list of document start offsets in CONTEXT. Write Python code that builds a list "
            f"named CHUNKS of dicts with keys chunk_id, start, end, doc_range, grouping {docs_per_chunk} "
            "documents per chunk, and prints each chunk.",
            super().chunk_code(docs_per_chunk))


# ------------------------------------------------------------------ working context
class WorkingContext:
    """模型“看得到”的工作上下文：系统提示 + 问题 + 压缩摘要 + 最近步骤。"""

    def __init__(self, budget_chars: int, header: str):
        self.budget_chars = budget_chars
        self.header = header
        self.summary = ""
        self.entries: list = []  # [(step_index, text)]

    def render(self) -> str:
        parts = [self.header]
        if self.summary:
            parts.append(self.summary)
        parts.extend(t for _, t in self.entries)
        return "\n".join(parts)

    def size(self) -> int:
        return len(self.render())


# ------------------------------------------------------------------ engine
class MiniRLMEngine:
    def __init__(self, planner=None, budget_chars: int = 8000, docs_per_chunk: int = 2,
                 repl_timeout: float = 10.0, keep_recent: int = 2):
        self.planner = planner or LocalRulePlanner()
        self.budget_chars = budget_chars
        self.docs_per_chunk = docs_per_chunk
        self.repl_timeout = repl_timeout
        self.keep_recent = keep_recent
        self.steps: list = []
        self.subagent_calls: list = []
        self.compactions: list = []
        self.peak_working_chars = 0
        self.findings: list = []
        self.wc: WorkingContext | None = None
        self.working_context_curve: list = []

    # -- trace helpers
    def _observe(self) -> int:
        size = self.wc.size()
        self.peak_working_chars = max(self.peak_working_chars, size)
        return size

    def _add_entry(self, text: str) -> None:
        self.wc.entries.append((len(self.steps), text))
        self._observe()
        self.working_context_curve.append({"after_step": len(self.steps), "chars": self.wc.size(),
                                           "event": "append"})
        if self.wc.size() > self.budget_chars:
            self.compact_context()

    def compact_context(self):
        """把较早的步骤压缩成摘要，保留关键事实与最近 keep_recent 条记录。"""
        wc = self.wc
        if len(wc.entries) <= self.keep_recent:
            return None
        before = wc.render()
        old, wc.entries = wc.entries[:-self.keep_recent], wc.entries[-self.keep_recent:]
        kinds: dict = {}
        for s in self.steps:
            kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
        facts = [f"- [{f['kind']}] {f['evidence']} (from {f['doc_range']})" for f in self.findings]
        lines = [
            f"[COMPACTED SUMMARY #{len(self.compactions) + 1}] {len(old)} earlier trajectory entries "
            f"(steps {old[0][0]}..{old[-1][0]}) were compacted"
            + ("; includes the previous compacted summary." if wc.summary else "."),
            "Progress: " + ", ".join(f"{k}={v}" for k, v in sorted(kinds.items()))
            + f"; sub-agent calls={len(self.subagent_calls)}.",
            f"Key facts preserved ({len(facts)}):",
        ] + (facts or ["- (none yet)"])
        wc.summary = "\n".join(lines)
        after = wc.render()
        event = {
            "index": len(self.compactions) + 1,
            "at_step": len(self.steps),
            "entries_compacted": len(old),
            "entries_kept": len(wc.entries),
            "before_chars": len(before),
            "after_chars": len(after),
            "before_tokens_est": estimate_tokens(before),
            "after_tokens_est": estimate_tokens(after),
            "reduction_pct": round(100 * (1 - len(after) / len(before)), 1) if before else 0.0,
            "budget_chars": self.budget_chars,
            "facts_preserved": len(facts),
            "summary": wc.summary,
        }
        self.compactions.append(event)
        self.steps.append({"index": len(self.steps) + 1, "kind": "compaction",
                           "title": f"上下文压缩 #{event['index']}",
                           "detail": {k: v for k, v in event.items() if k != "summary"},
                           "summary": wc.summary,
                           "working_context_chars": len(after),
                           "working_context_tokens_est": estimate_tokens(after)})
        self.working_context_curve.append({"after_step": len(self.steps), "chars": len(after),
                                           "event": "compaction"})
        self._observe()
        return event

    def _record_repl(self, title: str, res) -> None:
        d = res.to_dict()
        step = {"index": len(self.steps) + 1, "kind": "repl", "title": title,
                "repl_step": d["step"], "code": d["code"], "stdout": d["stdout"],
                "stderr": d["stderr"][-1500:], "ok": d["ok"], "error": d["error"],
                "timed_out": d["timed_out"], "duration_ms": d["duration_ms"],
                "variables": d["variables"]}
        self.steps.append(step)
        out = d["stdout"].strip() if d["ok"] else f"ERROR: {d['error']}"
        self._add_entry(f"[REPL step {d['step']}] {title}\n>>> code:\n{d['code'].rstrip()}\n<<< output:\n{out}")
        step["working_context_chars"] = self.wc.size()

    def delegate_subagent(self, worker: SubAgentWorker, chunk: dict, chunk_text: str) -> dict:
        t0 = time.perf_counter()
        result = worker.run(chunk["chunk_id"], chunk_text, chunk["start"], chunk["doc_range"])
        result["duration_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        result["call_index"] = len(self.subagent_calls) + 1
        self.subagent_calls.append(result)
        self.findings.extend(result["findings"])
        step = {"index": len(self.steps) + 1, "kind": "subagent",
                "title": f"子代理 {worker.worker_id} 处理分片 {chunk['chunk_id']} ({chunk['doc_range']})",
                "call_index": result["call_index"], "chunk_id": chunk["chunk_id"],
                "doc_range": chunk["doc_range"], "chunk_chars": len(chunk_text),
                "findings": result["findings"], "duration_ms": result["duration_ms"]}
        self.steps.append(step)
        found = "; ".join(f"{f['kind']}={f['value']}" for f in result["findings"]) or "no key facts"
        self._add_entry(f"[SUBAGENT {result['call_index']}] chunk {chunk['chunk_id']} ({chunk['doc_range']}, "
                        f"{len(chunk_text)} chars) -> {found}")
        step["working_context_chars"] = self.wc.size()
        return result

    # -- synthesis
    _STOP = {"the", "to", "a", "of", "in", "on", "did", "what", "which", "how", "many", "was", "by", "during"}

    @classmethod
    def _tokens(cls, text: str) -> set:
        return {t.lower().rstrip(".") for t in re.findall(r"[A-Za-z0-9][\w.\-]*", text)} - cls._STOP

    def synthesize(self, questions: list) -> list:
        answers = []
        for q in questions:
            qt = self._tokens(q["question"])
            best, best_score = None, 0.0
            for f in self.findings:
                ft = self._tokens(f["evidence"])
                score = len(qt & ft) / max(1, len(qt))
                if score > best_score:
                    best, best_score = f, score
            hit = best is not None and best_score >= 0.5
            answers.append({
                "id": q["id"],
                "question": q["question"],
                "answer": best["value"] if hit else None,
                "evidence": best["evidence"] if hit else None,
                "source_chunk": best["chunk_id"] if hit else None,
                "match_score": round(best_score, 3),
            })
        return answers

    # -- main loop
    def run(self, corpus: str, questions: list) -> dict:
        t0 = time.perf_counter()
        qtext = "\n".join(f"{q['id']}: {q['question']}" for q in questions)
        self.wc = WorkingContext(self.budget_chars, SYSTEM_PROMPT + f"\nQuestions:\n{qtext}\n\nTrajectory:")
        self.steps.append({"index": 1, "kind": "load_context",
                           "title": "把完整语料载入 REPL 变量 CONTEXT",
                           "corpus_chars": len(corpus),
                           "note": "语料不进入工作上下文，只作为 Python 变量存在"})
        self._add_entry(f"[LOAD] corpus of {len(corpus)} chars stored as REPL variable CONTEXT "
                        f"(not copied into the prompt).")
        repl = PersistentPythonREPL(timeout=self.repl_timeout)
        try:
            repl.load_context(corpus)
            # (b) 迭代代码执行：检查
            res = repl.execute(self.planner.inspect_code())
            self._record_repl("检查 CONTEXT：长度、文档数、标记数", res)
            # (b) 切分
            res = repl.execute(self.planner.chunk_code(self.docs_per_chunk))
            self._record_repl(f"按每片 {self.docs_per_chunk} 份文档切分语料", res)
            chunks = repl.get_variable("CHUNKS") or []
            # (b)+(c) 逐片切片并交给子代理
            for chunk in chunks:
                res = repl.execute(self.planner.slice_code(chunk["chunk_id"]))
                self._record_repl(f"切片 chunk {chunk['chunk_id']} ({chunk['doc_range']})", res)
                chunk_text = repl.get_variable("chunk_text") or ""
                if isinstance(self.planner, OllamaPlanner):
                    worker = OllamaSubAgent(f"sub-{chunk['chunk_id']:02d}", self.planner)
                else:
                    worker = SubAgentWorker(f"sub-{chunk['chunk_id']:02d}")
                self.delegate_subagent(worker, chunk, chunk_text)
            res = repl.execute(
                "print('chunks processed:', len(CHUNKS))\n"
                "print('total chars covered:', sum(c['end'] - c['start'] for c in CHUNKS))\n")
            self._record_repl("确认所有分片都已处理", res)
        finally:
            repl_steps = repl.step_count
            repl.close()
        answers = self.synthesize(questions)
        final = "\n".join(f"{a['id']}: {a['answer']}" for a in answers)
        self.steps.append({"index": len(self.steps) + 1, "kind": "synthesis", "title": "汇总子代理发现并作答",
                           "answers": answers})
        self._add_entry("[SYNTHESIS]\n" + final)
        self.steps[-1]["working_context_chars"] = self.wc.size()
        return {
            "planner": self.planner.name,
            "planner_notes": list(getattr(self.planner, "notes", [])),
            "budget_chars": self.budget_chars,
            "corpus_chars": len(corpus),
            "repl_steps": repl_steps,
            "subagent_calls": len(self.subagent_calls),
            "compactions": len(self.compactions),
            "peak_working_context_chars": self.peak_working_chars,
            "final_working_context_chars": self.wc.size(),
            "findings": self.findings,
            "answers": answers,
            "runtime_ms": round((time.perf_counter() - t0) * 1000, 3),
            "final_working_context": self.wc.render(),
            "working_context_curve": self.working_context_curve,
        }


# ------------------------------------------------------------------ baseline
def run_baseline(corpus: str, questions: list, budget_chars: int = 8000) -> dict:
    """直接提示 + 截断：只把前 budget_chars 个字符放进提示词，然后用同样的抽取与匹配规则作答。"""
    t0 = time.perf_counter()
    visible = corpus[:budget_chars]
    found = extract_facts(visible, 0, "truncated prompt")
    helper = MiniRLMEngine()
    helper.findings = found
    answers = helper.synthesize(questions)
    return {
        "method": "Direct Prompt Truncation",
        "budget_chars": budget_chars,
        "visible_chars": len(visible),
        "corpus_chars": len(corpus),
        "visible_fraction": round(len(visible) / len(corpus), 4),
        "findings": found,
        "answers": answers,
        "runtime_ms": round((time.perf_counter() - t0) * 1000, 3),
    }
