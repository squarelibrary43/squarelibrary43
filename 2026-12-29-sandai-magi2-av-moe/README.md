# Mini-MAGI-2：纯 Python + NumPy + Pillow 本地复刻 SandAI MAGI-2 音视频生成

日期：2026-12-29（UTC+8）

## 复刻对象与公开信息依据

SandAI 于 2026-12-29 开源 **MAGI-2**，相关链接见文末。官方公开信息：

- 总计约 482B 参数，每个 token 激活约 27B（约 5.6%）；bf16 Transformer 权重约 965 GB，分为 41 个分片。
- 官方要求 8 张约 240 GB 显存的 GPU，每张约存放 146 GB 权重，峰值约 195–233 GB；80 GB H100 和 141 GB H200 无法放下这些权重。
- 一次生成视频和同步的 44.1 kHz 双声道音频，直接输出 540p 或 720p，帧率为 25 或 12.5 fps，不需要单独的超分辨率或插帧阶段。
- 16 步去噪，不使用无分类器引导（CFG）。支持 T2V（文本）、I2V（文本 + 首帧）和 R2V（文本 + 参考素材）。
- 音频潜变量使用 `audio_latent_stats` 归一化；默认视频解码器为蒸馏的 Turbo-VAED，也可选择较慢的 Wan2.2 VAE。

本目录的 **Mini-MAGI-2** 是缩小版架构复刻。采样使用**混合前向过程**：每一步都实际运行固定随机初始化的 `MiniMagi2DiT`，但主要速度场来自确定性的物理引导潜变量目标。没有加载官方预训练权重。

## 特点

- **完全免费、零 API Key、零 PyTorch、运行时零网络、零模型下载**：只需 Python 3 标准库、NumPy 和 Pillow，纯 CPU 运行。
- 系统中有 `ffmpeg` 时，额外输出 H.264 + AAC 的 MP4；没有 `ffmpeg` 时仍会生成 WAV、GIF、PNG 和 JSON。
- 三种程序化场景：霓虹光球弹跳（同步低频打击与多普勒音高变化）、谐波波场（双声道和弦扫频）、星爆脉冲（同步低音与闪烁音色）。
- 中英文关键词提示词可控制场景、配色、节奏、左右移动和音色。

## 架构复刻对照表

| 项目 | 官方 MAGI-2（482B） | Mini-MAGI-2 |
| --- | --- | --- |
| Transformer | 40 层，hidden 6144 | 6 层，hidden 64 |
| 注意力 | GQA，64 个 Q 头 / 8 个 KV 头，head dim 128 | GQA，8 个 Q 头 / 2 个 KV 头，head dim 16 |
| 层类型 | 第 0、1、38、39 层为稠密多模态层；2–37 层为 MoE | 第 0、5 层为稠密多模态 SwiGLU；1–4 层为 MoE |
| 多头 MoE | 16 个子头，每个子头 256 个专家，选 8 个，route scale 5.16 | 4 个子头，每个子头 16 个专家，选 2 个，route scale 5.16 |
| 其他专家 | 共享专家、视频/音频/文本模态专家、split/merge 投影 | 同类结构的缩小版，只计算被选中的专家 |
| 残差连接 | 4 流 mHC，Sinkhorn 双随机混合 | 4 流 mHC，Sinkhorn 双随机混合；可切换为无约束对照 |
| 位置编码 | 视频、音频、文本位于统一序列和共同时间轴 | `[text | video | audio]`；视频 `(t, y, x)`，音频 `(t, 0, 0)`，文本 `(0, 0, 0)` |
| 输入通道 | 视频 48、音频 64、文本 5120 | 视频 48、音频 64、文本 256（确定性哈希词向量） |
| 时空网格 | 空间步长 16，时间步长 4，1 + 4k 帧 | 相同步长；默认 128×80、1 秒、25 fps、25 帧 |
| 采样 | 16 步，无 CFG | 16 步偏移余弦时间表的 Rectified Flow；另提供偏移 logit-normal 和线性时间表及 CFG 对照 |
| 解码 | 学习得到的 Turbo-VAED / Wan2.2 VAE / 音频 VAE | 解析式场景解码器：turbo 单次渲染，standard 为 2 倍超采样加泛光；音频为参数化合成与 z-score 归一化 |

## 怎么运行

在本目录（`2026-12-29-sandai-magi2-av-moe/`）下执行：

```bash
python3 -m pip install numpy pillow    # 仅首次安装依赖

# T2V
python3 demo.py --mode t2v --prompt "a cyan neon orb bouncing fast from left to right" --output outputs/t2v

# 生成示例输入：首帧 PNG、参考图片、参考 WAV
python3 demo.py --make-assets outputs/assets

# I2V
python3 demo.py --mode i2v --image outputs/assets/first_frame.png --output outputs/i2v

# R2V
python3 demo.py --mode r2v --prompt "starburst pulse with ref_1 and ref_2" \
  --ref-image outputs/assets/ref_1.png --ref-audio outputs/assets/ref_2.wav --output outputs/r2v

# 其他场景、帧率和解码器
python3 demo.py --mode t2v --prompt "缓慢 绿色 波" --seconds 2 --fps 12.5 --decoder standard --output outputs/wave

python3 benchmark.py
python3 -m unittest discover -s tests -v
```

主要参数：`--mode t2v|i2v|r2v`、`--prompt`、`--image`、`--ref-image`、`--ref-audio`、`--seconds`、`--fps 12.5|25`、`--steps`（默认 16）、`--decoder turbo|standard`、`--output`。另外支持 `--resolution`、`--seed`、`--cfg-scale`、`--schedule`、`--unaligned-time` 和 `--unconstrained-hc`。为避免 CPU 长时间运行，CLI 限制视频潜变量 token 数不超过 1600。

每次运行输出：双声道 44.1 kHz `.wav`、动画 `.gif`、关键帧与立体声波形合成图 `_contact.png`、MP4（需要 ffmpeg），以及包含延迟、激活参数比例、音视频同步 Pearson 相关系数和 MoE 路由统计的 JSON。

## 实现说明

- **坐标与注意力**：所有模态拼接为一个序列。消融模式 `align_time_axis=False` 让各模态使用各自的 token 索引，并把音频放在视频索引之后。
- **采样**：从噪声 `t=1` 积分到数据 `t=0`。速度为 ` (x_t - target) / t + 0.08 * t² * tanh(DiT(...)) `，随后做 Euler 更新。默认每步 1 次网络前向；`cfg_scale > 1` 时增加一次无条件前向。无条件分支会清零文本并移除参考 token，两个分支共用同一个物理目标，只对神经网络修正做引导。接近终点时神经网络修正很小，因此最终结果主要由结构化目标决定。
- **I2V**：首帧编码为固定的初始视频潜变量，采样过程中锁定。48 通道潜变量本身是有损的，额外保存一份首帧高频残差，使解码后的第 0 帧与缩放后的输入图完全一致，再平滑过渡到生成场景。完全相同图像的 PSNR 为无穷大，JSON 中记为 99 dB，并设置 `frame0_exact=true`。
- **R2V**：`ref_1` 图片提取配色和纹理，`ref_2` WAV 提取节拍、基频和谐波；两者的潜变量 token 也会加入统一序列。
- **同步指标**：解码后逐帧平均亮度与对应音频 RMS 的 Pearson 相关系数。

## 本机实测结果（2026-12-29 19:42 UTC+8，Python 3.13.5，NumPy 2.5.5，Pillow 13.0.0，纯 CPU）

来自 `python3 benchmark.py` 写出的 `outputs/benchmark_report.json`，基准总耗时 17.90 秒。默认设置为 128×80、25 帧、25 fps、16 步。

### 参数与内存

| 模型 | 总参数 | 每 token 激活参数 | 激活比例 | 权重内存 |
| --- | ---: | ---: | ---: | ---: |
| 官方公布值 | 482B | ~27B | 5.60% | ~965 GB bf16 |
| 按官方配置估算的主要权重 | 482.237B | 26.827B | 5.56% | 964.47 GB bf16 |
| Mini-MAGI-2 | 1,096,848 | 450,960 | 41.11% | 4.39 MB fp32 |

Mini 模型缩小得较多，共享部分占比较高，因此激活比例高于官方模型。基准进程峰值 RSS 为 163.6 MB。

### 16 步无 CFG 与 CFG

| 方法 | NFE | 采样耗时 | 音视频同步 Pearson | 视频潜变量 RMSE |
| --- | ---: | ---: | ---: | ---: |
| 无 CFG | 16 | 2.806 s | 0.9163 | 6.962e-07 |
| CFG 3.0 | 32 | 4.989 s | 0.9163 | 7.293e-07 |

无 CFG 加速 **1.78×**，两种方法解码画面之间的 PSNR 为 94.43 dB。对照：将同一段音频循环移位 1/4 后，同步相关系数从 0.9163 变为 -0.1792。

### 多模态 RoPE 时间轴消融

| 设置 | 控制探针：同时刻注意力 | 探针预期时间误差 | 实际 DiT 第 0 层：邻近时刻注意力 | 实际 DiT 预期时间误差 |
| --- | ---: | ---: | ---: | ---: |
| 对齐 | 0.6994 | 0.0493 s | 0.1373 | 0.3298 s |
| 不对齐 | 0.0275 | 0.3609 s | 0.1743 | 0.3235 s |

控制探针中，对齐时间轴明显提高跨模态同步注意力。实际随机初始化 DiT 的内容投影占主导，本次未显示同样的优势；解码音视频的同步主要由共享的物理目标产生。

### 4 流 mHC：40 层残差传播

| 混合方式 | 初始平均范数 | 40 层后平均范数 | 增长倍数 | 最大谱范数 |
| --- | ---: | ---: | ---: | ---: |
| Sinkhorn mHC | 3.7338 | 1.9064 | 0.5106 | 1.000000 |
| 无约束 | 3.7338 | 82.1910 | 22.0129 | 1.122988 |

Sinkhorn 矩阵最大行和误差 5.97e-13，最大列和误差 2.22e-16。此消融只传播残差混合矩阵。

### 三种生成模式与解码器

| 模式 | 端到端生成耗时（不含导出） | 音视频同步 Pearson | 参考 token |
| --- | ---: | ---: | --- |
| T2V | 2.967 s | 0.9163 | 无 |
| I2V | 2.527 s | 0.4536 | 首帧锁定 |
| R2V | 2.713 s | 0.9717 | 图片 4 + 音频 4 |

- **I2V 第 0 帧 PSNR**：99.00 dB（逐像素一致）；仅用粗粒度潜变量重建为 23.21 dB；T2V 第 0 帧与同一输入图相比为 16.77 dB。I2V 开头由输入图片渐变，会改变整体亮度，因此同步相关系数较低。
- **R2V 颜色误差**（越低越好）：0.0724，同提示词 T2V 为 0.2526；参考纹理识别为 `stripes`。
- **R2V 音频**：谐波向量余弦相似度 0.9539，T2V 基线 0.8448；基频参考值 330.06 Hz，R2V 输出 329.73 Hz，T2V 输出 197.16 Hz；检测到的节奏参考值 2.50 拍/秒，R2V 输出 2.50 拍/秒。
- **解码器**（3 次中位数）：turbo 60.69 ms，standard 274.13 ms，turbo 快 **4.52×**；两者画面 PSNR 31.00 dB。

另外实际运行了三条默认演示命令，包含导出的总耗时分别为 T2V 3.291 s、I2V 3.609 s、R2V 3.742 s。耗时会随机器负载变化。

`python3 -m unittest discover -s tests -v`：**21/21 通过**。

![基准结果](outputs/benchmark_card.png)

## 做到了哪一步 & 哪些做不到

- **已做到**：统一音视频序列、多模态 RoPE、4 流 mHC、GQA、多头 MoE、16 步无 CFG 流匹配采样，以及 T2V / I2V / R2V 从输入到音视频文件的完整闭环。
- **做不到**：未加载 965 GB 预训练权重，DiT 权重是固定随机值。不能理解任意文本，不能生成真实世界的照片级复杂视频、人物动作或人声；只能生成三种程序化场景和合成音效。
- 本地视频与音频编解码器是解析式替代实现，不是训练或蒸馏过的 Turbo-VAED、Wan2.2 VAE 或 εar-VAE。R2V 本地接口只接收参考图片和 PCM WAV，不支持官方的参考视频输入。
- 官方 25 fps 导出时还会追加一帧末帧副本；本地实现直接保存 1 + 4k 帧网格。本地统计不能代表官方 MAGI-2 的生成质量或性能。

## 目录结构

```text
mini_magi2/
  config.py          配置、帧网格与参数估算
  rope_and_mhc.py    多模态 RoPE 与 4 流 mHC
  moe_dit.py         GQA、多头 MoE、稠密层与 DiT
  av_codec.py        提示词解析、视频与音频潜变量编解码
  sampler.py         流匹配采样
  pipeline.py        T2V / I2V / R2V 流水线
  export.py          媒体与摘要导出
demo.py              命令行生成
benchmark.py         基准测试
tests/test_mini_magi2.py
outputs/             演示与基准输出
```

## 参考来源与核验日期 2026-12-29

- 官方 GitHub：https://github.com/SandAI-org/MAGI-2
- 官方 Hugging Face：https://huggingface.co/sand-ai/MAGI-2
- 官方配置：https://huggingface.co/sand-ai/MAGI-2/blob/main/config.json
- X 帖：https://x.com/SandAI_HQ/status/2137579376325886436
