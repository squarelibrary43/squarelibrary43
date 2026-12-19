"""Mini-RLM 单元测试：python3 -m unittest discover -s tests -v"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from rlm import MiniRLMEngine, PersistentPythonREPL, SubAgentWorker, run_baseline  # noqa: E402
from data.generate_corpus import build  # noqa: E402


class TestPersistentREPL(unittest.TestCase):
    def test_state_persists_across_steps(self):
        with PersistentPythonREPL(timeout=5) as r:
            r.load_context("abc" * 1000)
            a = r.execute("n = len(CONTEXT)\nacc = [n]\nprint(n)")
            b = r.execute("acc.append(n * 2)\nprint(acc)")
            c = r.execute("import math\nprint(len(acc), math.floor(n / 7))")
            self.assertTrue(a.ok and b.ok and c.ok)
            self.assertEqual(a.stdout.strip(), "3000")
            self.assertEqual(b.stdout.strip(), "[3000, 6000]")
            self.assertEqual(c.stdout.strip(), "2 428")
            self.assertEqual(r.get_variable("acc"), [3000, 6000])
            self.assertIn("CONTEXT", c.variables)

    def test_captures_stdout_stderr_and_errors(self):
        with PersistentPythonREPL(timeout=5) as r:
            res = r.execute("import sys\nprint('out')\nprint('err', file=sys.stderr)")
            self.assertEqual(res.stdout, "out\n")
            self.assertEqual(res.stderr, "err\n")
            bad = r.execute("1 / 0")
            self.assertFalse(bad.ok)
            self.assertIn("ZeroDivisionError", bad.error)
            ok = r.execute("print('still alive')")
            self.assertEqual(ok.stdout.strip(), "still alive")

    def test_timeout_is_enforced_and_state_restored(self):
        with PersistentPythonREPL(timeout=5) as r:
            r.load_context("xyz")
            r.execute("keep = CONTEXT.upper()")
            t = r.execute("while True:\n    pass", timeout=0.5)
            self.assertTrue(t.timed_out)
            self.assertFalse(t.ok)
            self.assertTrue(t.state_restored)
            self.assertLess(t.duration_ms, 4000)
            after = r.execute("print(keep, len(CONTEXT))")
            self.assertEqual(after.stdout.strip(), "XYZ 3")


class TestSubAgentDelegation(unittest.TestCase):
    def test_subagent_sees_only_its_chunk(self):
        corpus, truth = build()
        chunks = [(0, 30000), (30000, 90000), (90000, len(corpus))]
        results = [SubAgentWorker(f"s{i}").run(i, corpus[a:b], a, f"chunk{i}") for i, (a, b) in enumerate(chunks)]
        values = [[f["value"] for f in r["findings"]] for r in results]
        self.assertEqual(values[0], ["1840", "92"])
        self.assertEqual(values[1], ["37.5", "INC-2026-0811"])
        self.assertEqual(values[2], ["Nimbus-7", "99.2"])
        for r, (a, b) in zip(results, chunks):
            self.assertEqual(r["chunk_chars"], b - a)
            self.assertLess(r["chunk_chars"], len(corpus))

    def test_engine_delegates_every_chunk(self):
        corpus, truth = build()
        eng = MiniRLMEngine()
        out = eng.run(corpus, [{"id": q["id"], "question": q["question"]} for q in truth["qa"]])
        self.assertEqual(out["subagent_calls"], 24)
        self.assertEqual(sum(c["chunk_chars"] for c in eng.subagent_calls), len(corpus))
        self.assertEqual(len(out["findings"]), 6)
        self.assertEqual(len({c["worker_id"] for c in eng.subagent_calls}), 24)


class TestCompaction(unittest.TestCase):
    def test_compaction_triggers_and_reduces(self):
        corpus, truth = build()
        eng = MiniRLMEngine(budget_chars=8000)
        out = eng.run(corpus, [{"id": q["id"], "question": q["question"]} for q in truth["qa"]])
        self.assertGreaterEqual(out["compactions"], 1)
        for c in eng.compactions:
            self.assertGreater(c["before_chars"], 8000)
            self.assertLess(c["after_chars"], c["before_chars"])
            self.assertLess(c["after_tokens_est"], c["before_tokens_est"])
            self.assertLessEqual(c["after_chars"], 8000)
        self.assertLessEqual(out["final_working_context_chars"], 8000)
        # 压缩摘要保留了压缩前已发现的关键事实
        self.assertIn("1840", eng.compactions[0]["summary"])
        self.assertTrue(any(s["kind"] == "compaction" for s in eng.steps))

    def test_no_compaction_when_budget_is_large(self):
        corpus, truth = build()
        eng = MiniRLMEngine(budget_chars=10_000_000)
        out = eng.run(corpus, [{"id": q["id"], "question": q["question"]} for q in truth["qa"]])
        self.assertEqual(out["compactions"], 0)


class TestCorpus(unittest.TestCase):
    def test_deterministic_and_large(self):
        c1, t1 = build()
        c2, t2 = build()
        self.assertEqual(c1, c2)
        self.assertEqual(t1, t2)
        self.assertGreaterEqual(len(c1), 120_000)
        self.assertEqual(t1["documents"], 48)
        locs = [q["location"] for q in t1["qa"]]
        self.assertEqual(locs.count("beginning"), 2)
        self.assertEqual(locs.count("middle"), 2)
        self.assertEqual(locs.count("end"), 2)
        for q in t1["qa"]:
            self.assertEqual(c1[q["char_start"]:q["char_end"]], q["evidence"])
        self.assertTrue(all(q["char_start"] < 8000 for q in t1["qa"] if q["location"] == "beginning"))
        self.assertTrue(all(q["char_start"] > 8000 for q in t1["qa"] if q["location"] != "beginning"))


class TestEndToEndBenchmark(unittest.TestCase):
    def test_baseline_misses_and_rlm_is_perfect(self):
        corpus, truth = build()
        qs = [{"id": q["id"], "question": q["question"]} for q in truth["qa"]]
        gold = {q["id"]: q["answer"] for q in truth["qa"]}
        b = run_baseline(corpus, qs, 8000)
        b_correct = sum(a["answer"] == gold[a["id"]] for a in b["answers"])
        self.assertEqual(b_correct, 2)
        r = MiniRLMEngine(budget_chars=8000).run(corpus, qs)
        r_correct = sum(a["answer"] == gold[a["id"]] for a in r["answers"])
        self.assertEqual(r_correct, len(qs))
        self.assertGreaterEqual(r["compactions"], 1)

    def test_cli_writes_valid_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = os.path.join(tmp, "trace.json")
            p = subprocess.run([sys.executable, os.path.join(HERE, "demo_benchmark.py"), "--trace", trace],
                               cwd=HERE, capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("Mini-RLM", p.stdout)
            with open(trace, encoding="utf-8") as f:
                data = json.load(f)
        for key in ("summary", "baseline", "rlm", "steps", "subagent_calls", "compactions", "qa_results"):
            self.assertIn(key, data)
        self.assertEqual(data["summary"]["rlm_accuracy"], 1.0)
        self.assertLess(data["summary"]["baseline_accuracy"], 1.0)
        self.assertGreaterEqual(len(data["compactions"]), 1)


if __name__ == "__main__":
    unittest.main()
