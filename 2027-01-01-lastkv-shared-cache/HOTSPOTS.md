# 2027-01-01 AI 与科技热点扫描

扫描时间：2027-01-01（UTC+8）
数据来源：X 公开新闻（`search_news`）、X 全球趋势（`get_trends_by_woeid`）及对应公开项目页。

## 当日 / 近期重点 AI 与科技热点

1. **LastKV：仅保留最后一层 KV Cache，将长上下文 KV 显存压缩 10 倍（−90%）**
   - 公开来源：
     - X 热点：https://x.com/i/trending/2138176580283503005
     - 作者技术博客（Zefan Cai, UW-Madison & Adobe）：https://zefancai.com/en/blog/lastkv/
     - 报道摘要：https://mlq.ai/news/lastkv-claims-a-10x-kv-cache-cut-by-keeping-only-last-layer-memory/
   - 核心能力：将上下文按 $C$ 个 token 分块处理；当前块内各层运行标准因果注意力，整块走完 $L$ 层后，历史块仅保留最后一层（第 $L$ 层）的 KV 并供后续块的所有层共享；边界块 $c-1$ 通过可学习的每层每头 sigmoid 门控 $\alpha_{\ell,h}$ 在本层 KV 与最后一层 KV 之间平滑过渡。作者在 Qwen4-35B-A3B（10 层全局注意力）上以不到 0.1% 预训练算力改造出 LastKV-Qwen4-Preview，全局 KV 从 20.0 KiB/tok 降至 2.0 KiB/tok（−90%），16 项基准均分保留 95.5%（62.0% vs 64.9%）。

2. **Telegram 开源 TinyASR：34 MB / 60M 参数离线多语言语音识别模型**
   - 公开来源：
     - X 热点：https://x.com/i/trending/2138442827151348151
     - 报道：https://www.marktechpost.com/2026/12/29/telegram-tinyasr-apache-2-on-device-speech-recognition/
   - 摘要：Apache-2.0 协议，无需 GPU、完全本地离线运行，通过 38 个 Rust 轻量包覆盖 75 种语言。

3. **Grok 5 进入 Beta，工程与终端编程基准领先**
   - 公开来源：https://x.com/i/trending/2137772752492781849
   - 摘要：在 Artificial Analysis Intelligence Index 达到 60，在 TeslaBench 达到 85.3%。

4. **Alibaba Qwen-Audio-4 系列发布（Live 全双工、153 语种 ASR、138 语种 TTS）**
   - 公开来源：https://x.com/i/trending/2138179282321195121

5. **OpenBMB 发布 MiniCPM-o 5.5（35B-A3B 开源全双工多模态智能体）**
   - 公开来源：https://x.com/i/trending/2137940971560337640

6. **PewDiePie 发布本地离线模型 Ajax（基于 Qwen 3.5 的 9B 定制模型）**
   - 公开来源：https://x.com/i/trending/2138890509846516221

7. **中国全国人大常委会发布《人工智能法（草案）》征求意见（共 81 条）**
   - 公开来源：https://x.com/i/trending/2138705487696920835

## 今日复刻选题理由

选择 **LastKV**（`2027-01-01-lastkv-shared-cache`）：
- 仓库此前尚未复刻过跨层共享 KV Cache 架构机制；
- 其核心创新（分块因果注意力 + 历史块仅存最后一层 KV + 边界块可学习 sigmoid 门控混合 + 跨块深层到浅层的可微反向传播 + 从 Full-KV 权重低算力 Retrofit）结构极其清晰，可以用**纯 NumPy、零外部 API Key、10 层 Transformer**在本地 CPU 上完整复现并做严格的数学梯度校验与真实流式显存实测。
