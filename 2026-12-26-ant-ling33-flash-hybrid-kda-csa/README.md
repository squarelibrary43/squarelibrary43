# Mini-Ling-3.3-Flash：纯 NumPy 本地复刻蚂蚁 Ling-3.3-flash 7:1 混合线性注意力（KDA + CSA 4× 索引器）与视觉 Token 压缩

日期：2026-12-26（UTC+8）

## 复刻对象与公开来源

- **复刻对象**：蚂蚁集团 inclusionAI 于 2026 年 12 月 25–26 日以 MIT 协议开源的 **Ling-3.3-flash**（560B 总参 / 25B 激活、1M 上下文原生多模态 MoE）。在同参数规模下，该模型长上下文（128K–256K）吞吐最高达 Ling-3.2-flash 的 **2.75×**，32 图输入平均 TTFT 经视觉 Token 压缩降低 **50.9%**（25.11s → 12.34s）。
- **核心架构依据（直接核验自官方 Hugging Face `config.json`）**：
  - `layer_group_size` 为重复的 `[1, 1, 1, 1, 1, 1, 1, 0]`，即 **63 层 KDA（Kimi Delta Attention 线性注意力）+ 9 层 CSA（Compressed Sparse Attention 压缩稀疏注意力）**，严格 **7:1** 比例。
  - CSA 层配备 **4× 压缩率多头 Top-k 索引器**（32 heads、compression ratio 4、top-k 2048）与 **低秩 KV 缓存**（`kv_lora_rank=512`）。
  - MoE 层采用 **无辅助损失 Sigmoid 路由**（`score_function="sigmoid"`, `moe_router_enable_expert_bias=true`，1 共享专家 + 路由 Top-k 专家）。
  - 视觉侧采用 `spatial_merge_size=2`（2×2 空间合并 = 4× 视觉 Token 压缩）降低多图预填充 TTFT。
- **公开来源**：
  - Hugging Face 模型卡：https://huggingface.co/inclusionAI/Ling-3.3-flash
  - 官方 `config.json`：https://huggingface.co/inclusionAI/Ling-3.3-flash/raw/main/config.json
  - AFP 官方新闻稿：https://www.afp.com/en/external-communications/ant-group-open-sources-ling-33-flash-major-agentic-gains-and-275x
  - X News 热点页：https://x.com/i/trending/2136474853406609866
  - 当日完整热点归档：见本目录 [HOTSPOTS.md](./HOTSPOTS.md)

## 特点

- **完全免费、零 API Key、零 PyTorch**：仅依赖 Python 3 + NumPy（float32），纯 CPU 约 **4.8 秒** 跑完全部 4 组基准测试。
- **1:1 比例复刻 4 项核心机制**：
  1. **KDA（Kimi Delta Attention）**：门控增量规则（Gated Delta-Rule）线性注意力，固定 $O(H \cdot d^2)$ 循环状态、单步解码 $O(1)$、零 KV Cache 增长；单元测试验证序列前向与逐步解码误差 `< 1e-5`。
  2. **CSA（Compressed Sparse Attention）**：4× 块压缩多头索引器（均值+显著性最大池化）+ Top-k 块检索 + 局部因果窗口 + 低秩 KV 潜空间缓存（MLA 风格）。
  3. **7:1 混合调度对比（同规模 8 层模型）**：在相同隐藏维度与 MoE 参数规模下，直接横向对比 `Full-Attn (0:8)`、`Hybrid 7:1 (Mini-Ling-3.3-Flash)` 与 `Pure-KDA (8:0)`。
  4. **32 图视觉 Token 压缩 & 无辅助损失 Sigmoid MoE**：复现 `2×2` 空间合并（4×）+ 显著性保留（8×）对 32 图预填充 TTFT 的大幅压缩，以及动态 `expert_bias` 的负载均衡效果。

## 一行命令运行

在本目录（`2026-12-26-ant-ling33-flash-hybrid-kda-csa`）下执行：

```bash
python3 demo_benchmark.py                 # 运行 4 组实测基准并生成 runs/latest_report.json（约 5 秒）
python3 -m unittest discover -s tests -v  # 运行 8 项单元测试（零 PyTorch、KDA 等价性、CSA 因果性、缓存削减等）
```

可选：打开零依赖交互式可视化面板查看结果曲线：

```bash
python3 -m http.server 8765
# 浏览器访问 http://localhost:8765/visualizer.html
```

## 本机实测结果（2026-12-26，Python 3.13.5，NumPy 2.5.5，纯 CPU）

### 1. 长上下文解码吞吐与缓存占用（8 层模型，`d_model=64`，同参数规模）

| 上下文长度 | Full-Attn (0:8) tok/s | Hybrid 7:1 (Mini-Ling) tok/s | 解码加速比 | Full 缓存 (KB) | Hybrid 7:1 缓存 (KB) | 缓存削减 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 662.8 | 687.9 | 1.04× | 1,152.0 | 64.0 | -94.4% |
| 512 | 542.2 | 677.4 | 1.25× | 2,176.0 | 96.0 | -95.6% |
| 1024 | 349.9 | 680.3 | 1.94× | 4,224.0 | 160.0 | -96.2% |
| **2048** | **220.2** | **614.7** | **2.79×** | **8,320.0** | **288.0** | **-96.5%** |

### 2. 多键大海捞针（Multi-Key Needle-in-a-Haystack）召回对比

| 上下文长度 | 埋入针数 | Pure-KDA (8:0) | Hybrid 7:1 (CSA Top-32) | Full-Attn (0:8) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 6 | 16.7% | **100.0%** | 100.0% |
| 512 | 16 | 12.5% | **56.2%** | 100.0% |
| 1024 | 32 | 6.2% | **71.9%** | 100.0% |
| 2048 | 48 | 8.3% | **64.6%** | 100.0% |

> **关键观察**：纯线性注意力（Pure-KDA 8:0）在长上下文干扰 Token 与多针写入下因固定状态容量产生严重干涉（召回跌至 6%–17%）；仅保留 1/8 的 CSA 压缩稀疏注意力层即可在削减 **96.5%** 缓存的同时将 2048 长度召回从 **8.3%** 拉回 **64.6%**。

### 3. 32 图多模态预填充 TTFT（视觉 Token 压缩）

| 方案 | 输入 Token | 输出 Token | 压缩比 | 预填充 TTFT | TTFT 降幅 | 显著视觉针保留率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 无压缩基线 (1×) | 2,048 | 2,048 | 1.0× | 322.1 ms | 0.0% | 100.0% |
| 2×2 空间合并 (4×) | 2,048 | 512 | 4.0× | 88.4 ms | **-72.5%** | 100.0% |
| 2×2 合并 + 显著性保留 (8×) | 2,048 | 256 | 8.0× | 66.5 ms | **-79.3%** | 100.0% |

### 4. 无辅助损失 Sigmoid MoE 负载均衡

- 初始路由偏斜最大/均值比：**3.28×** → 经 40 步动态 `expert_bias` 更新后降至 **1.22×**（全程零辅助损失项）。

## 做到了哪一步 & 客观能力边界

- **已做到**：完整手写并验证了 Ling-3.3-flash 的 7:1 KDA+CSA 混合注意力调度、4× 压缩多头 Top-k 索引器、低秩 KV 缓存、无辅助损失 Sigmoid MoE 与 2×2 视觉 Token 压缩，8 项单元测试全通过，并产出可复现的 JSON 基准报告与可视化页面。
- **做不到 / 边界**：
  - 本项目为 **微型架构机制复刻**（8 层、`d_model=64`、纯 NumPy CPU），不包含原版 560B（566.7 GB FP8）预训练权重、真实自然语言理解或 3D 游戏/代码生成能力。
  - 基准 2 中的 4× 块压缩索引器使用解析对齐权重而非大规模端到端训练，因此在 2048 长度 48 针 + Top-32 预算下召回率为 **64.6%**（低于 Full-Attn 的 100%），真实大模型需经长上下文预训练与 SFT 联合优化索引器权重。
  - 未包含多卡 GPU 推理引擎优化（如官方 SGLang + DSpark 投机解码与 HiCache L2/L3）。
- **关于 Muse 委派说明**：本轮自动化运行直接在本地完成全部架构实现、单元测试、基准运行与可视化页面构建，未委派给网页端 Muse。
