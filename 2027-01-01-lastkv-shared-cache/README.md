# Mini-LastKV：纯 NumPy 零依赖复刻 LastKV（10 层共享最后一层 KV Cache）

本项目是对 **LastKV（"Last Layer KV Cache is All You Need"）** 核心架构机制的免费、零 API Key、纯 NumPy 本地可运行复刻。

## 复刻对象与公开依据

- **复刻能力**：LastKV 的分块共享最后一层 KV Cache 机制、边界块可学习 sigmoid 门控融合（Boundary Blending Gate）、跨块深层到浅层的端到端可微梯度回传，以及从标准 Full-KV 模型低算力改造（Retrofit）为 LastKV 的完整流程。
- **公开信息依据**：
  - 作者技术博客（Zefan Cai, UW-Madison & Adobe）：https://zefancai.com/en/blog/lastkv/
  - X 公开热点归档：https://x.com/i/trending/2138176580283503005
  - 媒体评测报道：https://mlq.ai/news/lastkv-claims-a-10x-kv-cache-cut-by-keeping-only-last-layer-memory/

## 核心机制实现

在一个 **10 层 Pre-Norm Transformer**（48,448 参数，RoPE 位置编码，RMSNorm，块大小 $C=8$）上，完整实现了原论文的注意力与缓存方程：

1. **当前活跃块 $c$**：每层 $\ell \in \{0, \dots, L-1\}$ 在块内执行标准并行因果注意力，使用自己的 $(K_c^\ell, V_c^\ell)$。
2. **边界块 $c-1$（平滑过渡）**：保留前一块各层 KV 仅一个块周期，并通过每层每头可学习的 sigmoid 门控 $\alpha_{\ell,h} = \sigma(g_{\ell,h})$ 与最后一层 KV 融合：
   $$\tilde{K}_{c-1}^{\ell,h} = (1 - \alpha_{\ell,h}) K_{c-1}^{\ell,h} + \alpha_{\ell,h} K_{c-1}^{L-1,h}, \qquad \tilde{V}_{c-1}^{\ell,h} = (1 - \alpha_{\ell,h}) V_{c-1}^{\ell,h} + \alpha_{\ell,h} V_{c-1}^{L-1,h}$$
3. **退役历史块 $r < c-1$**：彻底丢弃第 $0 \dots L-2$ 层的 KV，仅保留第 $L-1$ 层（最后一层）的 KV $(K_r^{L-1}, V_r^{L-1})$ 并由后续块的所有层共享。
4. **深层 → 浅层跨块反向传播**：手写解析反向传播（`mini_lastkv/model.py`），精确回传后续块浅层注意力经由共享历史流向前序块第 $L-1$ 层的梯度，以及边界门控 $g_{\ell,h}$ 的梯度（所有模式均通过中心有限差分检验，相对误差 $< 10^{-6}$）。
5. **真实增量流式推理（`mini_lastkv/cache_sim.py`）**：按块推理并在块退役时立即释放旧层 KV 张量，持久缓存条目从 $L \cdot T$ 降至 $T + (L-1)C$，且与训练前向输出的最大绝对误差仅 `1.07e-14`。

## 快速运行（完全免费、零 API Key）

只需 Python 3 与 NumPy（无需 PyTorch、无需 GPU、无需任何 API Key）：

```bash
pip install -r requirements.txt

# 1. 运行单元测试（有限差分梯度校验 + 流式等价性校验 + KV 显存公式校验）
python3 -m unittest discover -s tests -v

# 2. 运行完整 10 层对比基准（训练 Full-KV / Naive Drop / LastKV Retrofit / LastKV Scratch / No-Blend 消融 + 长上下文 KV 缩放）
python3 benchmark.py

# 3. 查看单条留出测试样本的流式推理预测对比
python3 run_demo.py
```

## 实测结果（10 层 Transformer，48,448 参数，留出测试集 180 条 / 1,080 个查询）

测试任务包含长度 $T=64$（8 块 × 8 token）的多块键值记忆检索、跨边界查询与两跳指针检索（8 选 1 分类，随机猜测基线 **12.5%**）：

| 模型模式 | 总查询准确率 | 边界块查询 | 退役长程查询 | 两跳指针查询 | 查询交叉熵 | 说明 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Full-KV（10 层独立 KV）** | **55.8%** | 100.0% | 57.0% | 31.9% | 1.243 | 440 步基线（97.3s CPU） |
| **Naive Zero-Shot Drop** | **8.5%** | 2.8% | 9.3% | 10.3% | 4.641 | 直接丢弃 Full-KV 前 9 层历史缓存，几乎完全崩盘 |
| **LastKV Retrofit（25% 算力）** | **44.3%** | 100.0% | 39.3% | 23.9% | 1.446 | 从 Full-KV 权重仅微调 110 步（24.0s CPU），保留 79.3% 精度，学到均值 $\alpha=0.350$ |
| **LastKV From Scratch** | **52.9%** | 100.0% | 53.9% | 27.8% | 1.239 | 原生 440 步训练（96.5s CPU），保留 Full-KV **94.7%** 精度，查询损失持平 |
| **LastKV No-Blend（消融）** | **54.5%** | 100.0% | 58.7% | 25.6% | 1.122 | 关闭边界门控（$\alpha=1.0$），直接检索略高但两跳推理略低（25.6% vs 27.8%） |

### 真实流式持久 KV Cache 显存缩放（10 层，$C=8$，BF16）

| 上下文长度 $T$ | Full-KV 持久条目 | LastKV 持久条目 | Full-KV (BF16) | LastKV (BF16) | 显存降幅 | 压缩倍率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 640 | 136 | 60.0 KiB | 12.8 KiB | **−78.75%** | **4.71×** |
| 256 | 2,560 | 328 | 240.0 KiB | 30.8 KiB | **−87.19%** | **7.80×** |
| 1,024 | 10,240 | 1,096 | 960.0 KiB | 102.8 KiB | **−89.30%** | **9.34×** |
| 4,096 | 40,960 | 4,168 | 3,840.0 KiB | 390.8 KiB | **−89.82%** | **9.83×** |

随着上下文长度增长，持久 KV Cache 占用严格收敛至理论极限 $1/L = 1/10$（**−90.0% / 10×**）。完整图表见 `outputs/kv_scaling.svg`，原始指标见 `outputs/benchmark_results.json`。

## 做到了哪一步 & 客观能力边界

**已真实做到：**
- 完整复现 LastKV 的分块共享最后一层 KV、每层每头可学习 sigmoid 边界门控、跨块深层到浅层可微反向传播与 Full-KV → LastKV 低算力改造；
- 中心有限差分验证全部权重与边界门控梯度（误差 $<10^{-6}$）；
- 真实增量流式缓存推理在块退役时释放前 $L-1$ 层张量，输出与分块前向数值完全等价（最大误差 `1.07e-14`）；
- 实测验证了「零样本直接丢弃旧层 KV 会崩盘（55.8% → 8.5%），必须架构级训练或 Retrofit 才能恢复（44.3% / 52.9%）」的核心结论。

**客观做不到（与原版大模型的边界）：**
- 本复刻是纯 NumPy CPU 上的 4.8 万参数教学级模型，不包含原版 LastKV-Qwen4-Preview（35B-A3B MoE、100 万上下文）的权重、自然语言知识或 CUDA / FlashAttention 推理核；
- 与原论文一致，LastKV 压缩的是 **KV Cache 显存占用**（从而支持更大并发 batch），但单请求的注意力计算复杂度依然是 $O(T^2)$，不会加速单条短请求；
- 在短块（$C=8$）的合成任务上，No-Blend 消融与带门控版本差距很小，边界门控在更长块与自然语言分布上的平滑收益需在更大规模语料下才能充分体现。
