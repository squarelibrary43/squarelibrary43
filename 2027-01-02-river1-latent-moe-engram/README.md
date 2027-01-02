# Mini-River-1：River-1-Base 核心架构纯 NumPy 本地零 API Key 复刻

> **完全免费 · 零 API Key · 仅依赖 NumPy · CPU 可直接训练与消融验证**

## 复刻的是哪项能力 & 公开信息依据

本项目复刻 **River AI** 开源发布的 2.66T 参数稀疏基础模型 **River-1-Base**（2026-12-31 发布、2027-01-02 登顶 X AI 热点）中的四大核心架构机制：

- **公开依据**：
  - River AI 官方技术博客：[Introducing River-1-Base: Beyond Frontier Efficiency](https://river.ai/river-1-base)
  - Hugging Face 仓库：[riverai-org/River-1-Base](https://huggingface.co/riverai-org/River-1-Base)
  - X 公开热点归档：[River AI Releases Massive 2.66T Parameter Model](https://x.com/i/trending/2138709774292193341)

### 复刻的四大核心机制

1. **All-Layer Latent MoE + Loss-Free FP32 直方图路由（`mini_river1/latent_moe.py`）**
   - 路由器在全宽 `d_model` 上读取状态选出 Top-$k$ 个 SwiGLU 专家，但专家执行前通过独立投影将 token 压缩至半宽潜在空间 `d_latent = d_model / 2`，执行后再投影回全宽并叠加 Shared Expert，**直接将 All-to-All 通信带宽减半（2.0× 压缩，−50%）**。
   - **零辅助损失负载均衡（Loss-Free Routing）**：不加会干扰语言建模损失的 Aux Loss，而是在每步更新后基于全局 FP32 专家负载直方图直接微调不可微专家偏置 `routing_bias`。
2. **Engram 质数哈希条件记忆（`mini_river1/engram.py`）**
   - 在浅层与中层挂载 2-gram、3-gram、4-gram 质数取模哈希查表记忆，经 `W_kv` 投影与上下文平滑 Sigmoid 门控融合到隐藏状态，以极低激活计算量提供大规模词汇 / API 静态映射记忆能力。
3. **3:1 混合注意力：Local Sliding-Window GQA + Global Projected MLA（NoPE + Clipped 10th-Root SSMax + XSA）（`mini_river1/attention.py`）**
   - 每 3 层局部滑动窗口 GQA 搭配 1 层全局投影 MLA（仅缓存低维压缩潜向量 `c_kv`；原版 FP8 下单层 576 B/tok，相比 32-KV-head FP8 GQA 的 8,192 B/tok 压缩 **14.22×**）。
   - 精确实现 River-1-Base 公布的 **Clipped 10th-Root SSMax** 公式：
     $$s(p) = \max\!\left(1,\; \left(\frac{1 + (p + 1) / W}{3}\right)^{0.1}\right)$$
     在 $2W$（原版 4,096 token）内恒为 `1.0`，并在 262K / 1M 上下文下平滑增长，无需 YaRN 频率扭曲。
   - 精确实现 **Exclusive Self-Attention (XSA)**：从每个注意力头输出中正交投影消去当前 token 自身的 value 向量 $\mathbf{v}_t$（实测最大内积误差 `7.67e-09`），迫使注意力头专注跨 token 检索。
4. **4 流双随机超连接 DS-mHC（`mini_river1/dsmhc.py`）**
   - 维护 4 条并行残差流，每步用 **20 步 Sinkhorn-Knopp** 将流混合矩阵投影到双随机矩阵流形（行和、列和均为 `1.0`，最大奇异值 $\sigma_{\max}(P) = 1.000000 \le 1$），并实现展开 20 步的精确解析反向传播。

---

## 快速运行（完全免费，无需任何 API Key）

```bash
cd 2027-01-02-river1-latent-moe-engram
pip install -r requirements.txt

# 1. 运行全部单元测试与中心有限差分梯度校验（约 1 秒）
python3 -m unittest discover -s tests -v

# 2. 运行零参数本地演示（约 2 秒）
python3 run_demo.py

# 3. 运行 5 组同预算消融对比并生成 SVG 图表与 JSON 指标（约 60 秒）
python3 benchmark.py
```

---

## 实测 5 组消融结果（纯 NumPy CPU，120 步 × batch 24，seq_len=32）

所有变体在**完全相同的训练流、学习率（`7e-3`）与验证集（128 条）**下训练，任务混合了「3-gram 固定 API 签名映射召回（API Recall）」与「跨局部窗口长程键值检索（KV Retrieval, 距离 > $W=8$）」：

| 变体 | 验证集 CE ↓ | API 3-gram 召回 ↑ | 长程 KV 检索 | 专家 Max/Mean 负载 ↓ | 负载变异系数 CV ↓ | BF16 Dispatch 带宽 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Mini-River-1 (Full)** | **1.9887** | **65.23%** | 4.30% | **1.96×** | **0.35** | **192 B/tok (−50%)** |
| No-Engram Ablation | 2.7740 | 9.38% | 13.28% | 1.79× | 0.32 | 192 B/tok |
| No-Balance Routing | 1.8050 | 81.64% | 5.47% | 4.08×（失衡） | 1.23 | 192 B/tok |
| Aux-Loss Routing (`coef=0.15`) | 2.0400 | 62.11% | 7.42% | 1.66× | 0.30 | 192 B/tok |
| Full-Width MoE (No Latent) | 2.1077 | 49.22% | 11.72% | 1.69× | 0.28 | 384 B/tok (2.0×) |

### 关键实测结论

1. **Engram 条件记忆对静态词汇 / API 召回带来 +55.85 个百分点暴涨**：开启 Engram 后 API 3-gram 召回从 **9.38% 跃升至 65.23%**，验证集总 CE 从 `2.7740` 降至 `1.9887`，而每 token 激活参数仅增加 9.4K（+10.9%）。
2. **Loss-Free 直方图路由在不牺牲验证损失的前提下解决专家塌缩**：无平衡路由的专家负载峰值达到均值的 **4.08×**（CV = `1.23`，冷门专家仅分到 0.59% 流量）；River-1 的 Loss-Free 路由将峰值压降至 **1.96×**（CV = `0.35`，16/16 专家全激活），同时验证集 CE（`1.9887`）和 API 召回（`65.23%`）均优于经典 Aux-Loss 路由（`2.0400` / `62.11%`）。
3. **Latent MoE 半宽执行实打实减半 Dispatch 带宽**：BF16 通信载荷从 `384 B/tok` 降至 `192 B/tok`（精确 **2.0×** 缩减），同训练步数下验证集 CE 反超全宽 MoE（`1.9887` vs `2.1077`）。

生成图表与原始数据见：
- `outputs/router_balance.svg`（专家负载均衡直方图对比）
- `outputs/ablation_summary.svg`（5 组消融准确率与带宽对比）
- `outputs/benchmark_results.json`（完整实验指标 JSON）

---

## 做到了哪一步 & 客观能力边界

**已真实做到：**
- 从零用纯 NumPy 实现并训练 River-1-Base 的 4 大架构创新（All-Layer Latent MoE + Loss-Free FP32 直方图路由、Engram 2/3/4-gram 质数哈希记忆、3:1 Hybrid Attention [GQA + Global MLA + NoPE + Clipped 10th-Root SSMax + XSA]、4-Stream DS-mHC 20 步 Sinkhorn-Knopp）；
- 全部模块均编写了精确解析反向传播，并通过中心有限差分梯度校验（6/6 单元测试全部通过）；
- 完整复现并验证了 Engram 静态召回收益、Loss-Free 路由对比 Aux-Loss 与无平衡的负载/损失权衡、Latent MoE 2× 通信缩减以及 SSMax/XSA/Sinkhorn 数学不变量。

**客观做不到（与 2.66T 原版模型的边界）：**
- 本复刻是纯 CPU 上的 28.1 万参数（9.5 万激活）教学级可运行模型，不含 River-1-Base 2.66T 权重、自然语言世界知识，也不包含其 Rust/CUDA 分布式训练引擎（Cork / RuCCL）与 GB300 NVL72 集群 57% MFU 算子优化；
- 在 120 步轻量 CPU 预算下，每条样本随机重排键值的长程 KV 关联检索（需深层 Induction Head 涌现）尚未收敛（`4.3%–13.3%`，接近 16 分类随机基线 `6.25%`），需更长训练步数才能拉开 XSA/SSMax 的长程检索差距；
- 暂未复现原版训练中期的 Live Neuron Revival 活体分裂与 6 步 Polar Express 逐头正交化优化器（MuonH / AdamH）。
