# 2026-12-23 每日 AI 与科技热点归档

扫描时间：2026-12-23（UTC+8）  
来源：arXiv、AI Weekly、AI.info 与 X 公开趋势。

## 过去 24 小时重点 AI / 模型能力动态

1. **复旦大学 × 阶跃星辰（StepFun）× 香港中文大学上海创新研究院：Nested-MoE**（本轮选定复刻对象）
   - 论文原文（arXiv:2612.37744）：https://arxiv.org/abs/2612.37744
   - 报道解读（AI Weekly）：https://aiweekly.co/alerts/fudan-stepfun-nested-moe-fits-one-moe-to-memory-budgets
   - 官方仓库：https://github.com/Transl9/Nested-MoE
   - 要点：从单个预训练稀疏 MoE 模型出发，通过两阶段方法——**Stage 1 重校准反向专家排序（Recalibrated Backward Expert Ordering，含带符号跨专家交互与推理收尾位置保持约束）** + **Stage 2 验证器保护的联合蒸馏（Verifier-Protected Joint Distillation，选择性梯度掩码）**——在共享同一套权重前缀的前提下，一次性训练出适配多档内存预算（100% / 75% / 50% / 25% 专家）的嵌套 MoE 模型族，并支持零拷贝导出独立前缀权重。

2. **Zyphra 发布开源 61B 全能音频 MoE 模型 ZONOS3-Small**
   - X 趋势：https://x.com/i/trending/2135540724791709789
   - 要点：61B 参数稀疏 MoE 架构，统一支持语音合成（TTS）、语音识别（ASR）与通用音频理解，主打开源一体化音频底座。

3. **月之暗面（Moonshot AI）发布 Kimi K3.2 Flash**
   - 每日汇总（AI.info）：https://ai.info/daily/2026-12-23
   - 要点：支持 1M 上下文窗口与原生图像/视频输入，主打高速推理，并计划开放权重。

4. **Anthropic Model 8 开展 14 天自我改进冷静期试验与 METR 监督报告**
   - 每日汇总（AI.info）：https://ai.info/daily/2026-12-23
   - 要点：针对高自主性模型的自我改进流程引入 14 天等待审查窗口，并同步公布 METR 第三方安全评估报告。

5. **OpenAI GPT-Ada / Voyager 计划持续推进 3D 游戏与 Blender 场景生成**
   - X 趋势：https://x.com/i/trending/2135422742119985446
   - 要点：围绕 Voyager 计划展示基于 GPT-Ada 的复杂 3D 场景与可交互游戏资产自动构建能力。

6. **Google 发布 Gemini Helium**
   - X 趋势：https://x.com/i/trending/2135694283101622481
   - 要点：主打高效简洁输出，输出 Token 数量减少 40%+，编程任务速度最高提升 2 倍。

7. **剪枝 97% 神经元揭示 AI 模型内部的微型推理核心**
   - X 趋势：https://x.com/i/trending/2135275345251303918
   - 要点：实证研究显示移除大模型约 97% 神经元后仍可保留核心符号/逻辑推理回路，引发对稀疏子网与推理电路本质的广泛讨论。
