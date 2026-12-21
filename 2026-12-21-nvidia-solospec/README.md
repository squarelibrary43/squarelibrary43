# Mini-SoloSpec：复刻 NVIDIA Research SoloSpec“单模型自草稿”无损推测解码

日期：2026-12-21（北京时间）

## 复刻对象与公开来源

- **选题说明**：2026-12-21 过去 24 小时未见主流实验室发布新的模型核心能力，按约定从近 7 天最火且本仓库尚未复刻过的模型新能力中挑选 **NVIDIA Research SoloSpec** 进行完整本地复刻。
- **论文**：*SoloSpec: Turning Any LLM into Its Own Diffusion Drafter*（arXiv:2612.23239，2026-12-14 提交）— https://arxiv.org/abs/2612.23239
- **项目主页**：https://nvlabs.github.io/SoloSpec/
- **X 热点讨论**：https://x.com/i/trending/2132293939931803722

SoloSpec 的核心想法是：**不需要额外训练或部署第二个小模型（Draft Model），也不需要第二份 KV Cache**。只要在冻结的自回归（AR）主模型注意力层上挂一个极小的 LoRA：
- **开 LoRA（Draft 模式）**：用双向注意力一次并行草稿 $B$ 个 token；
- **关 LoRA（Verify 模式）**：用同一套冻结权重、复用同一份前缀 KV Cache 做因果验证，并通过严格推测拒绝采样保证输出分布与原 AR 模型 **100% 无损等价**。

## 特点

- **完全免费、零 API Key**：不调用任何付费或外部模型 API，不联网，纯本地可复现。
- **零外部依赖**：仅使用 Python 3 标准库，无需 `pip install`，无需 GPU。
- **覆盖论文 5 项核心机制 + 完整消融实验**：可一键对比 AR 基线、未训练 LoRA、CE-only LoRA、Expected-Length LoRA、Prediction Carry + LiteTree、Lossy INT4 草稿与 One-Pass 融合调度。

## 一行命令运行

在本目录（`2026-12-21-nvidia-solospec`）下执行：

```bash
python3 demo_benchmark.py              # 训练自草稿 LoRA、运行 7 组消融对比，并生成 runs/latest_trace.json
python3 -m unittest discover -s tests  # 运行 6 项单元测试（冻结权重校验、共享 KV 一致性、贪心/随机无损等价等）
```

可选：在浏览器查看逐块草稿与验证 Trace 可视化页面：

```bash
python3 -m http.server 8765
# 然后打开 http://localhost:8765/visualizer.html
```

## 实现了什么（SoloSpec 论文核心机制对照）

| SoloSpec 论文机制 | 本项目对应实现 | 说明 |
| --- | --- | --- |
| 1. 注意力层自草稿 LoRA + 共享前缀 KV Cache | `FrozenARTransformer` + `LoRAAdapter` + `PrefixKVCache` | 基座权重严格冻结（SHA-256 校验 `8f73b54330008964` 全程不变），LoRA 仅占基座参数 **8.51%**（比外挂同尺寸草稿模型少 **11.8x** 参数） |
| 2. Expected-Length 训练目标 | `train_solospec_lora(..., objective="expected_length_ce")` | 相比均匀 CE-only，对前缀早期位置施加基于 $\partial \mathbb{E}[L]/\partial \alpha_m$ 的期望接收长度加权 |
| 3. Prediction Carry | `_embed_carry` + 柔和残差注入 | 复盘验证器在拒绝位置之后的预测分布，为下一块草稿提供先验引导 |
| 4. LiteTree 树验证 | `score_litetree_branch` + `forward_tree_verify` | 轻量置信度头定位草稿块中最不确定的槽位，分叉出 Top-2 候选并在单次树掩码因果前向中同步验证 |
| 5. Lossy Drafting + One-Pass 调度 | `quantize_int4_matrix` + 稀疏前缀注意力 + `one_pass=True` | 草稿阶段使用 INT4 量化 LoRA 与稀疏前缀注意力，验证阶段保持精确浮点，依然 **100% 无损**；One-Pass 将当前块验证与下一块草稿融合 |

## 本机实测结果（2026-12-21，Python 3.13.5，CPU）

- 冻结 AR 基座参数：**41,250**（训练前后 SHA-256 校验一致：`8f73b54330008964`）
- 自草稿 LoRA 参数：**3,509**（仅占基座 **8.51%**，无额外 KV Cache）
- 评测集：6 条结构化代码/SQL/JSON/Agent 规划提示，共生成 **54 tokens**（贪心解码）

| 模式 | 生成 Token | 总前向次数 | Tok/Pass | 前向加速比 | 平均草稿接收数 | 与 AR 逐 Token 完全一致 |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| AR Baseline (1 tok/pass) | 54 | 54 | 1.00 | 1.00x | 0.00 | 6/6 |
| SoloSpec (Untrained LoRA) | 54 | 98 | 0.55 | 0.55x | 0.06 | 6/6 |
| SoloSpec (CE-only LoRA) | 54 | 52 | 1.04 | 1.04x | 1.87 | 6/6 |
| SoloSpec (ExpLen LoRA) | 54 | 48 | 1.12 | 1.12x | 1.71 | 6/6 |
| SoloSpec + PredCarry + LiteTree | 54 | 48 | 1.12 | 1.12x | 1.80 | 6/6 |
| SoloSpec + Lossy INT4 Draft | 54 | 54 | 1.00 | 1.00x | 1.57 | 6/6 |
| **SoloSpec One-Pass (Full)** | **54** | **33** | **1.64** | **1.64x** | **1.80** | **6/6** |

6 项单元测试全部通过（包括 `temperature=1.0` 随机采样下拒绝采样分布与目标 AR 分布的统计一致性验证）。

## 客观能力边界（哪些做到了，哪些做不到）

- **做到了**：
  - 完整复现了 SoloSpec 的“同一冻结 AR 基座 + 轻量 LoRA 开关切换双向草稿 / 因果验证 + 共享前缀 KV Cache”架构；
  - 证明了无论 LoRA 未训练、量化（INT4 Lossy Draft）还是树验证（LiteTree），在严格验证下输出均与原 AR 模型 100% 一致；
  - 复现了 Expected-Length 加权训练、Prediction Carry、LiteTree、Lossy Drafting 与 One-Pass 融合调度，并在本地可观测到前向次数从 54 降至 33（1.64x）。
- **做不到 / 与原论文差异**：
  - 本项目是纯 Python 标准库、41K 参数的教学/验证级小型 Transformer 实现，**不是**在 GPU 上加载 Qwen3-8B / Gemma-4-26B 权重或 SGLang / vLLM 算子级吞吐复现；
  - 论文在 GPU batch=1 下报告最高 3.7x 墙钟加速依赖显存带宽瓶颈特性与融合 CUDA kernel；本项目在纯 Python CPU 上以“前向次数（Forward Passes）”作为核心加速指标。

## 执行说明

- 本轮全部代码、基准评测、单元测试与可视化页面均在本地 Linux 环境完成并验证，未分配给 Muse。
