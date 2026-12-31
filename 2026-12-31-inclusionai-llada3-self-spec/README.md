# Mini-LLaDA3：纯 Python + NumPy + Pillow 本地复刻 LLaDA3.0-Air-Preview Self-Spec

日期：2026-12-31（UTC+8）

## 复刻对象与公开信息

Ant Group inclusionAI 于 2026-12-30 至 2026-12-31 开源 **LLaDA3.0-Air-Preview**，采用 MIT License。它是基于 Ling-3.2-Air 的 MoE 视觉语言模型，总参数 124B，激活参数 5.5B，联合继续训练了下一 token 预测（AR）和掩码块重建（Block Diffusion）。

Self-Spec 使用同一个骨干网络完成草稿生成和验证，不需要独立的草稿模型：

- AR 模式使用因果注意力进行验证；Block Diffusion 模式使用 BiKDA 风格掩码，已提交块之间保持因果性，当前草稿块内部双向可见。
- SOLDIFF 启发的揭晓顺序评分器预测每个位置的解掩优先级，优先揭晓较容易的锚点 token。
- 轻量 Correction Head 利用块内较早的草稿 token 修正后续 token，无需再次运行主干。
- 单次 AR 前向验证整个草稿块，接受最长匹配前缀，并追加一个纠正 token 或 bonus token，使输出与标准贪心 AR 解码一致。

**官方报告的加速数据**（与下方本地实测分开）：通用任务端到端 3.27×，智能体任务每步 2.44×，VLM 任务 2.58×；LiveCodeBench v6 为 2.29×，MATH-500 为 4.05×。

本目录的 **Mini-LLaDA3** 是在纯 CPU 上从零训练的小型文本复刻。完全免费，不需要 API Key，不下载模型，运行时不联网；依赖只有 NumPy 和 Pillow。

## 怎么运行

在本目录（`2026-12-31-inclusionai-llada3-self-spec/`）下执行：

```bash
python3 -m pip install -r requirements.txt   # 仅首次安装依赖

python3 run_demo.py --train                  # 重新训练并展示逐步解码过程
python3 run_demo.py                          # 使用已有检查点展示默认示例
python3 run_demo.py --prompt-idx 3 --compare
python3 run_demo.py --prompt "calc 2 3 1" --compare

python3 benchmark.py                         # 评测全部 40 个留出提示
python3 benchmark.py --train                 # 先训练，再评测
python3 -m unittest discover -s tests -v
```

如果检查点不存在，演示和基准脚本会自动训练。`--mode` 可选择四种解码模式；`--block-size`、`--max-new-tokens` 控制生成块大小和长度；`--adaptive-redraft` 启用可选的第二轮扩散草稿；`--save-trace` 保存逐步轨迹。使用 `python3 run_demo.py --help` 查看全部参数。

## 实现说明

### 数据

训练集 400 条，留出测试集 40 条，两者提示互不重叠。提示格式为 `<bos> task a b c`：`a` 是初始值（0–7），`b` 是常量（0–7），`c` 决定步长（1、2、3，或 0 表示每次减 1）。所有数值运算均对 8 取模。每条样本生成 24 个 token，分为三段：

| 任务 | 示例 | 规则 |
| --- | --- | --- |
| calc | `( 2 + 3 = 5 0 )` | `2 + 3 = 5`；后一个数 `0` 是再次加 3 后对 8 取模的结果 |
| json | `{ 3 : 6 , 1 2 }` | 依次记录当前值、下一步值、再下一步值和常量 `b`（此例步长为 3） |
| code | `{ 7 1 ; 3 5 4 }` | 记录连续四个状态值和常量 `b` |

连续数值形成局部依赖；成对括号和重复出现的结构提供双向重建线索。生成、训练和测试的数据划分都由固定随机种子决定。

### 模型与训练

- 统一的 2 层 Pre-Norm Transformer，`d_model=48`、4 个注意力头、FFN 宽度 96，包含 RMSNorm、多头注意力和 tanh FFN。全部参数共 56,505 个，其中两个辅助头共 13,326 个。
- 前向和反向传播均由 NumPy 手写解析梯度实现，使用 Adam 优化。
- `mode="ar"`：位置 `t` 只看不晚于 `t` 的 token，预测下一个 token。
- `mode="bd"`：已提交前缀内部保持因果注意力；草稿块可读整个前缀并可在块内双向读取，不能读取后续块。
- 前 450 步联合训练 AR 下一 token 预测、掩码块扩散、SOLDIFF 置信度和 Correction Head。之后冻结主干，再用 400 步优化两个辅助头；这一步只用训练集，Correction Head 以同一模型的 AR 贪心预测为目标。
- 检查点保存到 `outputs/mini_llada3_ckpt.npz`。

### 四种解码模式

四种模式使用完全相同的权重。

1. `standard_ar`：每次主干前向生成 1 个 token。
2. `naive_block_diffusion`：每次并行揭晓一个 8-token 块，不做 AR 验证。
3. `self_spec_base`：1 次 BiKDA 块草稿 + 1 次 AR 精确验证。
4. `self_spec_full`：先做 1 次 BiKDA 块草稿；SOLDIFF 对位置排序，选出一半位置作为锚点（优先选择置信的数值 token）。Correction Head 从左到右读取主干隐藏状态、原始草稿 logits、前一个草稿 token，以及左右两侧的锚点信息，修正草稿。最后做 1 次 AR 精确验证。锚点本身也必须通过验证。

验证时，一次 AR 前向输入“已提交前缀 + 全部草稿”。接受 `k` 个草稿 token 后，再输出第 1 个不匹配位置的 AR token；若全部接受，则输出 bonus token。因此每轮最多生成 9 个 token。只剩最后一个 token 时，直接执行 1 次 AR 前向，该次也计入验证次数。

默认完整模式不增加第二轮扩散，以保持较少的主干调用。加上 `--adaptive-redraft` 后，低置信度块会先揭晓 SOLDIFF 锚点，再运行一次扩散；额外调用同样计入统计。本模型上，额外一轮不一定能提高总体效率。

## 本机实测结果

2026-12-31 19:56（UTC+8），Python 3.13.5、NumPy 2.5.5、Pillow 13.0.0，纯 CPU。训练耗时 **14.47 秒**。联合训练的总损失从第一步的 10.701 降至最后 50 步平均的 0.393。

40 个留出提示，每个生成 24 个 token，共 960 个 token，块大小 8。耗时为主基准重复 3 次的中位数，不含训练时间。

| 模式 | 与 AR 完全一致 | Tokens / Backbone Pass | Tokens / Verify Cycle | 平均接受草稿数 / 轮 | 主干前向次数 | 总耗时 (ms) | 实际耗时加速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| standard_ar | 100.0% | 1.000 | — | — | 960 | 186.3 | 1.00× |
| naive_block_diffusion | 10.0% | 8.000 | — | — | 120 | 25.5 | 7.31× |
| self_spec_base | 100.0% | 2.799 | 5.486 | 4.629 | 343 | 74.2 | 2.51× |
| self_spec_full | 100.0% | 3.127 | 6.115 | 5.280 | 307 | 139.9 | 1.33× |
| 消融：关闭 SOLDIFF，仅保留修正 | 100.0% | 3.048 | 5.926 | 5.068 | 315 | 98.4 | 1.89× |

- `Tokens / Backbone Pass` 统计所有草稿前向和验证前向。
- “平均接受草稿数”不包含每轮额外产生的纠正或 bonus token。
- 无损指与**同一模型的标准贪心 AR 输出**逐 token 一致。该小模型自身与数据集标准答案相比，完整序列正确率为 85.0%，逐 token 正确率为 96.46%；未经验证的并行扩散与标准答案的逐 token 正确率为 82.71%。
- 消融实验只计时 1 次，耗时波动较大，比较时以接受率和前向次数为主。

`python3 -m unittest discover -s tests -v`：**24/24 通过**。

![基准结果](outputs/benchmark_card.png)

## 局限

- 这是纯文本的小型教学复刻，没有加载官方权重，也没有实现 124B MoE、Ling 骨干、真实的 KDA 线性注意力或视觉输入。
- SOLDIFF 和 Correction Head 只是受公开机制启发的本地简化实现。
- 模型每次前向都会重新计算整个序列，没有 KV cache。
- `self_spec_full` 减少了主干前向次数，但逐位置运行 Correction Head 带来 Python/NumPy 开销，因此在这个微小模型上，实际耗时虽仍快于标准 AR，却慢于 `self_spec_base`。
- 本地指标来自合成数据，不能代表官方模型的质量或速度。

## 目录结构

```text
mini_llada3/
  data.py              合成数据与训练/测试划分
  model.py             统一 Transformer、双注意力掩码和辅助头
  train.py             联合训练与辅助头优化
  decode.py            四种解码模式
  render.py            Pillow 基准图
run_demo.py            逐步解码演示
benchmark.py           留出集基准测试
tests/test_self_spec.py
outputs/
  mini_llada3_ckpt.npz
  benchmark_results.json
  benchmark_card.png
  demo_trace.json
HOTSPOTS.md            2026-12-31 AI/科技热点
requirements.txt
```

## 参考来源与核验日期 2026-12-31

- Hugging Face：https://huggingface.co/inclusionAI/LLaDA3.0-Air-Preview
- LavX News（2026-12-31）：https://news.lavx.hu/article/ant-group-s-inclusionai-open-sources-124b-llada3-0-air-preview-vlm-with-self-spec-decoding
- DataLearnerAI（2026-12-30）：https://www.datalearner.com/ai-models/pretrained-models/llada3-0-air-preview
