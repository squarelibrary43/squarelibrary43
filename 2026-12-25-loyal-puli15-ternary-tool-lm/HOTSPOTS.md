# 2026-12-25 AI 与科技热点归档（UTC+8）

来源：X 公开趋势（Worldwide WOEID=1）、X 公开新闻（`search_news`）与公开检索（全部条目均为 2026-12-24 至 2026-12-25 实际查证并附原始链接）。

## 当日模型新能力与重点开源动态（过去 24–48 小时）

1. **Loyal AI 发布三值量化本地大模型 Loyal Puli 1.5（本期复刻选题）**
   - 摘要：2026 年 12 月 24 日发布，基于 Meta 开源的 Muse Glimmer 1.5 30B，将几乎所有线性层权重压缩为 `{-1, 0, +1}` 三值，下载体积从 16-bit 原版的 **55.71 GB** 压缩 **8.0×** 至 **6.9 GB**，保留 131K 上下文、先思考再回答（think-before-answer）与多步工具调用；7 项官方评测平均保留 16-bit 原版 **90%** 得分（Underdog Tool Bench 91.0 vs 92.0，保留 99%；τ²-bench 82.4 vs 91.0；IFEval 88.2 vs 93.7；HumanEval+ 82.9 vs 93.9），可在基础款 MacBook Air 本地运行（搭配 q8 KV Cache 峰值内存低于 10 GB）。
   - 链接：
     - 官方发布页：https://loyal.ai/puli1.5
     - X News 热点页：https://x.com/i/trending/2136145082575130751
     - 社区实测参考（CPU/NPU + q8 KV）：https://x.com/i/status/2136404673984876551

2. **腾讯开源 Hy4.1 Flash（220B 总参 / 12B 激活，1M 上下文）**
   - 摘要：2026 年 12 月 24–25 日腾讯混元开源 Hy4.1 Flash 及 INT4 版本，总参数 220B、单 Token 激活 12B，支持 1M 上下文与多模态生产力任务（编程、视频制作等），API 定价保持不变。
   - 链接：
     - X News 热点页：https://x.com/i/trending/2136306629461361050
     - 媒体报道：https://pandaily.com/tencent-hunyuan-hy4-1-flash-open-weight-220b-parameters-1m-context

3. **SpaceXAI 将 Grok 4.8 升级为 1.8T 参数循环架构模型（Looped Model）**
   - 摘要：12 月 25 日 X News 聚焦 SpaceXAI 将 Grok 4.8 升级至 1.8 万亿参数循环架构模型（注：循环 Transformer 机制本仓库已于 12 月 24 日复刻）。
   - 链接：https://x.com/i/trending/2135299316491137181

4. **OpenAI GPT-Ada（Voyager 计划）面向 Unreal Engine / Blender 生成可编辑 3D 世界**
   - 摘要：OpenAI 邀请制 Voyager 计划首个模型 GPT-Ada，通过编写 Unreal Engine 与 Blender 代码生成可编辑 3D 场景与动画。
   - 链接：https://x.com/i/trending/2135422742119985446

5. **GPT-6.3 Astra 与 Claude Opus 5.6 榜单与 Agent 编程对决**
   - 摘要：圣诞节期间 X 社区热议 GPT-6.3 Astra 领跑 Text Arena，而 Anthropic 12 月 21 日发布的 Claude Opus 5.6 / Sonnet 5.6 在 Agent 编程与安全边界讨论中持续发酵。
   - 链接：
     - https://x.com/i/trending/2136419026687447227
     - https://x.com/i/trending/2135464696300089586

6. **12 月 30B 级开源权重模型推动本地推理普及（Sebastian Raschka 点评）**
   - 摘要：研究者 Sebastian Raschka 总结 12 月三款 30B 级开源权重模型（Nemotron Cascade 3、Qwen4、Meta Muse Glimmer 1.5）及其差异化注意力设计。
   - 链接：https://x.com/i/trending/2136145088203935981

## 选题结论

今日（2026-12-25）选择 **Loyal Puli 1.5 的三值权重（`-1, 0, +1`）压缩、STE QAT + KL 蒸馏、2-bit / 5-trit 紧凑打包、无浮点权重乘法推理与 Q8 KV Cache** 作为本地免费开源复刻对象：该能力发布于过去 24 小时内、在 X 上讨论热度极高，且其核心算法与二进制打包机制完全可以用纯 Python 3 + NumPy 在本地 CPU 上端到端复现并量化验证（同时直接对比社区关心的 Plain Q4 基线与朴素 PTQ 三值坍塌现象）。
