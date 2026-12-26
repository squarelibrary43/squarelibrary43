# 2026-12-26 AI 与科技热点归档（UTC+8）

来源：X 公开趋势（Worldwide WOEID=1）、X 公开新闻（`search_news`）与公开检索（全部条目均为 2026-12-25 至 2026-12-26 实际查证并附原始链接）。

## 当日模型新能力与重点开源动态（过去 24–48 小时）

1. **蚂蚁集团 inclusionAI 开源 Ling-3.3-flash（本期复刻选题）**
   - 摘要：2026 年 12 月 25–26 日以 MIT 协议开源原生多模态混合线性 MoE 模型 **Ling-3.3-flash**（总参 560B、单 Token 激活 25B、FP8 权重 566.7 GB、1M 上下文，支持文本/图像/视频）。同参数规模下 Artificial Analysis Intelligence Index v5.1.1 从 Ling-3.2-flash 的 30 跃升至 41（+11 分）；长上下文（128K–256K）吞吐最高达 Ling-3.2-flash 的 **2.75×**，32 图输入的平均 TTFT 经视觉 Token 压缩从 25.11s 降至 12.34s（**-50.9%**）。核心架构来自 `config.json`（`bailing_moe_v3_vl`）：72 层采用 **63 层 KDA 线性注意力 + 9 层 CSA 压缩稀疏注意力（严格 7:1）**、4× 压缩率多头 Top-k 索引器（32 heads, top-k=2048）、低秩 KV 压缩（`kv_lora_rank=512`）、无辅助损失 Sigmoid MoE 路由（512 专家选 8 + 1 共享专家），以及 `spatial_merge_size=2` 视觉 Token 压缩。
   - 链接：
     - Hugging Face 模型页：https://huggingface.co/inclusionAI/Ling-3.3-flash
     - Hugging Face `config.json`：https://huggingface.co/inclusionAI/Ling-3.3-flash/raw/main/config.json
     - AFP 官方新闻稿：https://www.afp.com/en/external-communications/ant-group-open-sources-ling-33-flash-major-agentic-gains-and-275x
     - X News 热点页：https://x.com/i/trending/2136474853406609866
     - 独立权重与配置审计（DEV Community）：https://dev.to/frankchu/5667-gb-25b-active-ling-33-flash-audited-3df1

2. **腾讯开源 Hy4.1 Flash（220B MoE / 12B 激活，含 63.5B Engram N-gram 参数）**
   - 摘要：12 月 24–25 日发布开放权重模型 Hy4.1 Flash，总参 220B（其中 63.5B 为基于多头哈希查找的 Bigram/Trigram Engram 参数），单 Token 激活 12B，支持图像输入与 1M 上下文，OSWorld 2.1 得分 74.9%。
   - 链接：
     - Hugging Face 模型页：https://huggingface.co/tencent/Hy4.1-flash
     - X News 热点页：https://x.com/i/trending/2136306629461361050

3. **Moonshot AI 推出 Kimi K3.2 Flash（1M 上下文原生图文视频）**
   - 摘要：12 月 25 日上线 OpenRouter，支持 1M 上下文与原生图像/视频输入，定位低成本编程与 Agent 场景。
   - 链接：
     - X News 热点页：https://x.com/i/trending/2136493848578633928

4. **vLLM v0.36.0 发布（支持 Qwen4 MoE、原生 FP8-KV FlashAttention 4 与 Rubin SM107）**
   - 摘要：12 月 25 日发布，包含 1,055 个提交，新增 Qwen4 MoE、原生 FP8-KV FlashAttention 4 及最高 3.4× Humming 加速。
   - 链接：
     - Model Pulse #46 汇总：https://agentdex.app/news/2026-12-26/

5. **社区围绕 Meta Muse Glimmer 1.5 30B 推出本地 Agent 提速微调与评测**
   - 摘要：12 月 25 日 X News 持续发酵 Meta Muse Glimmer 1.5 30B（支持视频输入与 1M 上下文）的社区端侧提速优化。
   - 链接：
     - X News 热点页：https://x.com/i/trending/2136442516765540715

6. **NVIDIA Dory 2.0（4B 共享 24 层块 1–4 次动态循环）持续热议**
   - 摘要：12 月 26 日 X News 热度上升，通过 4B 共享层循环提升有效深度（注：循环 Transformer 机制本仓库已于 12 月 24 日复刻）。
   - 链接：
     - X News 热点页：https://x.com/i/trending/2136641759128027564

## X 全球趋势抽样（Worldwide WOEID=1，2026-12-26 19:40 UTC+8）

- Boxing Day（125,370）https://x.com/search?q=Boxing%20Day
- 有馬記念（118,068）https://x.com/search?q=%E6%9C%89%E9%A6%AC%E8%A8%98%E5%BF%B5
- 東京ドーム（82,935）https://x.com/search?q=%E6%9D%B1%E4%BA%AC%E3%83%89%E3%83%BC%E3%83%A0
