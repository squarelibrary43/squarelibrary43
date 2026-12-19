# Mini-RLM：复刻 INTELLECT-4 的递归语言模型（RLM）运行机制

日期：2026-12-19（北京时间）

## 复刻对象与公开来源

- 复刻对象：Prime Intellect 于 2026-12-18 发布的 **INTELLECT-4**。这是一个 284B 参数（激活 13B）的 MoE 模型，按“递归语言模型（RLM）”的方式原生训练，配套运行框架是 Prime Agent。
- 官方博客：https://www.primeintellect.ai/blog/intellect-4
- Prime Agent：https://github.com/PrimeIntellect-ai/prime-agent

官方博客对 RLM 运行方式的描述是：模型在持久 Python kernel 里写 Python，从代码中调用工具，把子任务交给子代理，并压缩自己的上下文，从而在超出上下文窗口之后继续工作。本项目复刻的就是这套**运行机制**。

## 特点

- **完全免费**：不需要 API Key，不调用任何付费服务，不联网（可选的 Ollama 模式也只访问本机）。
- **只用 Python 3 标准库**：不需要 `pip install`，Python 3.9+ 即可（本机实测 Python 3.13.5）。
- 默认规划器 `LocalRulePlanner` 是确定性的规则规划器，但它驱动的是**真实的** Python 代码执行、真实的切分、真实的子代理调用和真实的上下文压缩。

## 一行命令运行

在本目录下执行：

```bash
python3 demo_benchmark.py              # 对比演示，并生成 runs/latest_trace.json
python3 -m unittest discover -s tests  # 运行测试
```

其他可选命令：

```bash
python3 data/generate_corpus.py                              # 重新生成语料（固定种子，结果不变）
python3 demo_benchmark.py --budget 8000 --docs-per-chunk 2   # 调整预算和分片大小
python3 demo_benchmark.py --ollama-model <本机模型名>          # 可选：让本机 Ollama 编写检查/切分代码
```

## 实现了什么

| RLM 要素 | 本项目实现 |
| --- | --- |
| (a) 超长输入放进 REPL 变量 | `PersistentPythonREPL.load_context()` 把完整的 120,014 字符语料存为子进程里的变量 `CONTEXT`，不放进提示词 |
| (b) 迭代执行代码来检查、索引、切分 | 规划器依次执行“检查长度/文档数/标记数”“按文档边界建立 `CHUNKS` 索引”“逐片切出 `chunk_text`”“确认覆盖全部字符”等代码，变量跨步骤保留 |
| (c) 子代理委派 | `delegate_subagent()` 把每个分片交给一个独立的 `SubAgentWorker`；子代理只看到自己的分片，返回结构化发现（类型、取值、证据原句、来源分片） |
| (d) 自动上下文压缩 | 工作上下文超过 `--budget`（默认 8,000 字符）时触发 `compact_context()`，把较早的轨迹压成摘要，保留已发现的关键事实，并记录压缩前后的字符数和 token 估计（约 4 字符 = 1 token） |

`PersistentPythonREPL` 在一个常驻子进程中执行代码，能捕获 stdout/stderr。每步都有超时限制；超时后会终止并重启子进程，再用上一次成功执行后的 pickle 快照恢复命名空间。注意：超时后无法恢复不可 pickle 的对象（例如打开的文件句柄）。这只是超时保护，**不是安全沙箱**。

对比的两种方法：

- **Baseline（直接提示截断）**：只把语料前 8,000 个字符放进提示词，再用与 Mini-RLM 相同的抽取和匹配规则回答全部 6 个问题。
- **Mini-RLM**：把完整语料载入 REPL，写代码扫描并切成 24 片（每片 2 份文档），逐片交给子代理，工作上下文超预算时自动压缩，最后汇总作答。

语料由 `data/generate_corpus.py` 确定性生成：48 份 2026 年的 AI 发布 / 基础设施事故报告，共 120,014 字符。6 条可核对的事实分别埋在开头（第 2,676、5,389 字符）、中间（第 55,221、60,234 字符）和结尾（第 112,430、117,502 字符）。标准答案在 `data/ground_truth.json`。

## 实际运行结果

以下是本机实际运行 `python3 demo_benchmark.py` 的输出：

```
语料：120,014 字符，48 份文档；问题 6 个；工作上下文预算 8,000 字符；规划器 LocalRulePlanner

+-------------------------------+------------------------------+-----------------------------+
| Metric                        | Baseline (Direct Truncation) | Mini-RLM                    |
+-------------------------------+------------------------------+-----------------------------+
| Accuracy                      | 33.3%                        | 100.0%                      |
| Facts found (correct)         | 2/6                          | 6/6                         |
|   beginning facts             | 2/2                          | 2/2                         |
|   middle facts                | 0/2                          | 2/2                         |
|   end facts                   | 0/2                          | 2/2                         |
| Input chars visible           | 8,000 / 120,014              | 120,014 / 120,014 (in REPL) |
| REPL steps                    | -                            | 27                          |
| Sub-agent calls               | -                            | 24                          |
| Compactions                   | -                            | 1                           |
| Peak working context (chars)  | 8,000                        | 8,242                       |
| Final working context (chars) | 8,000                        | 5,717                       |
| Runtime (ms)                  | 0.8                          | 60.1                        |
+-------------------------------+------------------------------+-----------------------------+

+----+-----------+----------+---------------+-----------+------------------+
| Q  | Location  | Char pos | Expected      | Baseline  | Mini-RLM         |
+----+-----------+----------+---------------+-----------+------------------+
| q1 | beginning | 2,676    | 1840          | OK 1840   | OK 1840          |
| q2 | beginning | 5,389    | 92            | OK 92     | OK 92            |
| q3 | middle    | 55,221   | 37.5          | MISS None | OK 37.5          |
| q4 | middle    | 60,234   | INC-2026-0811 | MISS None | OK INC-2026-0811 |
| q5 | end       | 112,430  | Nimbus-7      | MISS None | OK Nimbus-7      |
| q6 | end       | 117,502  | 99.2          | MISS None | OK 99.2          |
+----+-----------+----------+---------------+-----------+------------------+

+------------+---------+--------------+-------------+-------------+------------+-----------+------------+
| Compaction | At step | Before chars | After chars | Before tok~ | After tok~ | Reduction | Facts kept |
+------------+---------+--------------+-------------+-------------+------------+-----------+------------+
| 1          | 32      | 8,242        | 1,963       | 2,061       | 491        | 76.2%     | 4          |
+------------+---------+--------------+-------------+-------------+------------+-----------+------------+
```

结论：在 8,000 字符预算下，直接截断只能看到开头的 2 条事实（33.3%）；Mini-RLM 通过 REPL 变量 + 分片 + 子代理 + 上下文压缩找到了全部 6 条（100%）。运行时间每次略有波动。

测试：`python3 -m unittest discover -s tests -v` 共 10 项，全部通过。覆盖内容：REPL 跨步骤保留状态、stdout/stderr 捕获、超时与状态恢复、子代理只处理自己的分片、引擎委派全部分片、压缩触发并缩小上下文、语料确定性、端到端对比（Baseline 2/6，Mini-RLM 6/6），以及命令行生成合法轨迹。

## 做到了哪一步，哪些做不到

**做到了：**
- 复刻了 RLM 的运行机制：持久 REPL 变量承载超长输入、迭代代码执行、子代理分片处理、自动上下文压缩，以及完整的可追踪轨迹。
- 在一个可核对的长文检索问答任务上，展示了 RLM 相比“直接截断提示”的优势。

**做不到 / 局限（诚实说明）：**
- 没有复刻 INTELLECT-4 这个 284B 模型本身。默认规划器是规则程序，不是经过端到端训练的大模型，执行的代码步骤是预先设计好的流程。
- 子代理用规则抽取“Audit marker”事实，回答时按问题与证据的词重合度匹配，因此只适用于本演示这类格式固定的事实；换成开放式问题需要真正的语言模型。
- 可选的 `OllamaPlanner` 可以让本机免费的 Ollama 模型为“检查”和“切分”两步编写代码，子代理也会请它列出标记行；但本机没有安装 Ollama，所以这一模式**没有用真实模型验证过**。已验证的是：Ollama 不可用时会自动回退到规则代码，并在输出和轨迹中记录原因。
- 上下文压缩由固定规则完成（保留关键事实和最近 2 条记录），不是模型自主决定何时、如何压缩。
- 这里的 token 数是按字符数估算的，不是真实分词结果。

## `runs/latest_trace.json` 结构说明

供后续制作交互式网页轨迹可视化使用。顶层键：

| 键 | 内容 |
| --- | --- |
| `summary` | 总览：语料长度、文档数、预算、规划器、双方准确率与答对数、REPL 步数、子代理调用数、压缩次数、峰值/最终工作上下文大小、运行时间、生成时间 |
| `baseline` | 截断基线：可见字符数、可见比例、发现的事实、逐题答案（含是否正确）、统计 |
| `rlm` | Mini-RLM 运行结果：规划器及备注、各项计数、所有发现、答案、最终工作上下文全文 `final_working_context`、工作上下文大小曲线 `working_context_curve`（每项含 `after_step`、`chars`、`event`=append/compaction，适合画折线图）、评分与统计 |
| `steps` | 按时间顺序的全部步骤，`kind` 为 `load_context` / `repl` / `subagent` / `compaction` / `synthesis`。`repl` 步骤含代码、stdout、stderr、是否成功、耗时、当前变量名；每步含执行后的 `working_context_chars` |
| `subagent_calls` | 每次子代理调用：`worker_id`、`chunk_id`、`doc_range`、`char_offset`、`chunk_chars`、扫描行数、`findings`、耗时 |
| `compactions` | 每次压缩：发生在哪一步、压缩/保留的条目数、压缩前后字符数与 token 估计、缩减比例、保留的事实数、摘要全文 |
| `qa_results` | 逐题对比：位置（beginning/middle/end）、文档编号、字符位置、问题、标准答案、Baseline 与 Mini-RLM 的答案和是否正确、Mini-RLM 的证据原句与来源分片 |
| `corpus_meta` | 文档边界偏移和埋入事实的位置，可用于在语料条上标出事实位置 |

## 文件列表

```
rlm/__init__.py          包入口
rlm/repl.py              PersistentPythonREPL（持久子进程 REPL，含超时与状态恢复）
rlm/engine.py            MiniRLMEngine、SubAgentWorker、LocalRulePlanner、OllamaPlanner、上下文压缩、截断基线
data/generate_corpus.py  确定性语料与标准答案生成
data/corpus.txt          生成的 120,014 字符语料
data/ground_truth.json   标准答案与事实位置
demo_benchmark.py        对比演示 CLI，输出 runs/latest_trace.json
tests/test_rlm.py        unittest 测试
runs/latest_trace.json   最近一次运行的完整轨迹
README.md                本说明
```

## 交互式可视化页面

`visualizer.html` 是纯静态单文件页面（免费、零 API Key、无需构建），展示基线 vs Mini-RLM 对比、工作上下文曲线（含自动压缩标注）、可按类型筛选的步骤/子代理时间线，以及 6 道题的逐题对比。两种打开方式：

```bash
# 方式一：在本目录起静态服务，页面会自动加载 ./runs/latest_trace.json
python3 -m http.server 8000
# 然后在浏览器打开 http://localhost:8000/visualizer.html
```

方式二：直接双击打开 `visualizer.html`，再点页面上的「选择 latest_trace.json」按钮手动选择 `runs/latest_trace.json`（也可以把该文件拖到页面上）即可渲染。
