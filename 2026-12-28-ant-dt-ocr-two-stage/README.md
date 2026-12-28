# Mini-DT-OCR：纯 Python + NumPy + Pillow 本地复刻蚂蚁数科 DT-OCR-1.0 两阶段文档解析

日期：2026-12-28（UTC+8）

## 复刻对象

蚂蚁数科（Ant Digital Technologies）于 2026-12-28 发布的 **DT-OCR-1.0**：

- 0.8B 参数，基于 Qwen3.5 微调，Apache 2.0 许可证。
- **两阶段流水线**：
  - Stage 1：PP-DocLayoutV4 分析页面版面，定位并分类区域（标题、正文、表格、公式），并排出阅读顺序（含多栏版面）。
  - Stage 2：DT-OCR-1.0 逐个读取裁剪区域（也支持跳过版面检测的区域识别模式），把文档组装成 Markdown（表格输出带 rowspan/colspan 的 HTML `<table>`，公式输出 LaTeX）或结构化 JSON。
- 官方基准：
  - OmniDocBench v1.6（1,651 页）：总分 97.83（公式 CDM 98.90，表格 TEDS 97.11，表格 TEDS-S 98.75，文本 Edit 0.0251）。
  - Real5-OmniDocBench：总分 94.07（文本 96.18，公式 CDM 91.20，表格 TEDS 94.81，表格 TEDS-S 97.14）。
  - 吞吐：单张 A800、并发 160 时 4.09 页/秒（两基准平均 95.95）；开启 HPS 后 6.77 页/秒（平均 95.94）。

本目录的 **Mini-DT-OCR** 只复刻这条流水线的**结构和可验证行为**，不加载任何神经网络权重。

## 特点

- **完全免费、零 API Key、零 PyTorch、运行时零网络、零模型下载**：只用 Python 3 标准库 + NumPy + Pillow，纯 CPU。
- **像素级识别**：OCR、版面检测、表格网格/跨行跨列解析、公式解析都只分析 PNG 渲染出的灰度像素数组，不把标注文本传给识别器。
- **glyph_ocr.py**：用系统 DejaVu Sans Mono 字体在多个像素尺寸上渲染 ASCII 可打印字符和少量数学符号模板；水平投影切行，连通域 + 等宽字距分组切字（处理 i/j 的点、引号、等号、百分号，以及粘连的 VW）；按原始像素尺寸做归一化互相关（NCC），并用基线相对位置区分 `-`/`_`、`.`/`,`。
- **layout.py（Stage 1）**：用长水平/垂直暗色游程找表格线并给出表格框；遮掉表格后，对剩余墨迹做递归 XY-Cut（先按水平投影空白切横带，再按垂直投影空白切栏）；按行高判定标题，按分数线、上标/下标判定公式；阅读顺序先切横带，再把列边界对齐的相邻多栏横带合并，从而左栏自上而下、再右栏自上而下。
- **table_parser.py（Stage 2）**：从裁剪表格中提取横纵表格线坐标；对每个原子格检查右边界和下边界像素是否存在，缺失则合并相邻原子格，恢复 rowspan/colspan；再对合并后的单元格内部做 OCR；输出 HTML。表头按笔画粗细（粗体）判断 `th`/`td`。同时实现 TEDS-S 与 TEDS（Zhang-Shasha 树编辑距离）。
- **formula_parser.py（Stage 2）**：连通域中找细长水平分数线（上下都有内容），递归解析分子分母为 `\frac{num}{den}`；其余符号从左到右排列，按相对基线的高度与大小识别上标 `^{...}` 和下标 `_{...}`。
- **pipeline.py**：`parse_document` 两阶段解析；`recognize_region(crop, kind)` 区域识别模式；`naive_parse_document` 单阶段基线（整页自上而下逐行扫描，忽略分栏、表格跨度和二维公式）；`save_layout_overlay` 画彩色框和阅读顺序编号。
- **synthetic_docs.py**：用 Pillow 渲染 5 页合成文档和 3 个独立区域裁剪，并给出仅用于评分的标注。

## 一行命令运行

在本目录（`2026-12-28-ant-dt-ocr-two-stage`）下执行：

```bash
python3 demo_benchmark.py                 # 5 页基准 + 3 个区域模式检查，写出 runs/ 与 visualizer.html
python3 -m unittest discover -s tests -v  # 14 项单元测试
python3 -m unittest -v                    # 通过根目录 test_mini_dt_ocr.py 包装，同样运行这 14 项
```

本机没有安装 pytest，因此用 unittest 验证。

## 本机实测结果（2026-12-28，Python 3.13.5，NumPy 2.5.5，Pillow 13.0.0，纯 CPU）

以下为本次 `python3 demo_benchmark.py` 的真实输出（退出码 0）：

```
document                     system        order      NED   TEDS-S     TEDS  formula
two_column_paper             two_stage   100.00%   0.0000      -        -    100.00%
two_column_paper             naive        60.00%   0.6235      -        -     50.00%
financial_merged_table       two_stage   100.00%   0.0000  100.00%  100.00%      -
financial_merged_table       naive       100.00%   0.1101   23.08%   17.14%      -
delivery_slip_rowspan        two_stage   100.00%   0.0000  100.00%  100.00%      -
delivery_slip_rowspan        naive       100.00%   0.1938   34.38%   22.49%      -
mixed_table_and_columns      two_stage   100.00%   0.0000  100.00%  100.00%      -
mixed_table_and_columns      naive       100.00%   0.4836   21.74%   10.41%      -
math_formula_sheet           two_stage   100.00%   0.0192      -        -    100.00%
math_formula_sheet           naive        10.00%   0.1827      -        -     30.92%
AVERAGE                      two_stage   100.00%   0.0038  100.00%  100.00%  100.00% 4.00 pages/s
AVERAGE                      naive        74.00%   0.3187   26.40%   16.68%   40.46% 3.59 pages/s
```

区域识别模式：表格 TEDS-S 1.0 / TEDS 1.0；公式相似度 1.0（输出 `\frac{a+b}{c}`）；文本 NED 0.0。

单元测试：`python3 -m unittest discover -s tests -v` 与 `python3 -m unittest -v` 均为 14/14 通过。

### 结果解读（如实记录）

- 两阶段在 5 页合成文档上阅读顺序 100%，三张含合并单元格的表格 TEDS-S 与 TEDS 均为 100%，公式相似度 100%。文本 NED 平均 0.0038；公式页的 0.0192 来自输出 `\frac{a+b}{c}` 与标注 `\frac{a + b}{c}` 的空格差异，去掉空白后一致。
- 朴素基线在双栏页把左右栏逐行拼在一起，阅读顺序 60%；公式被压成一行或拆成多行（上标变成普通字符，分数线被认成 `÷`），公式相似度 50% / 30.92%。
- 朴素基线在三张表格页上的阅读顺序仍是 100%，因为这些页本身是单栏，顺序没有被打乱；它的损失体现在表格结构：rowspan 的店名/类别落到相邻行，TEDS-S 平均 26.40%，TEDS 平均 16.68%。基线会先去掉长表格线，否则线条会被当成字符；它仍然不恢复跨行跨列。
- 朴素基线在公式页的阅读顺序只有 10%，部分原因是公式锚点在被压平的文本里找不到，找不到的区域对按错误计。
- 吞吐是本机 CPU 上 5 页的计时，受机器负载影响，前后几次运行大约在 1.7–4.0 页/秒之间波动；上表是最后一次运行的 4.00 页/秒（两阶段）和 3.59 页/秒（朴素）。这与官方 A800 上的 4.09 / 6.77 页/秒不是同一硬件和同一数据，不能直接对比。

## 做到了哪一步 & 做不到的

- **已做到**：模板字形 OCR；表格线检测；XY-Cut 分块；标题/正文/表格/公式分类；双栏阅读顺序；rowspan/colspan 的 HTML 还原；分数、上标、下标的 LaTeX 还原；区域识别模式；Markdown 与 JSON 导出；版面叠加图；TEDS-S、TEDS、NED；与朴素单阶段基线的对照；14 项单元测试。
- **做不到 / 边界**：
  - 没有 DT-OCR-1.0 的 0.8B VLM 权重，也没有 PP-DocLayoutV4 模型；全部是规则 + 字形模板。
  - 只适合干净的印刷体、与 DejaVu Sans Mono 接近的字体和接近水平的页面。倾斜拍照、透视、噪声、手写、复杂背景都不在能力范围内。
  - 不支持密集中文段落；字符集是 ASCII 可打印字符加少量数学符号。
  - 公式只覆盖分数、上标、下标和常见运算符，不支持根号、矩阵、多层嵌套或任意 TeX 宏。
  - 表格依赖可见的横纵表格线；无线表格无法靠这套规则还原。
  - 合成页是自渲染的干净样本，分数不能外推到 OmniDocBench。

## 目录结构

```
demo_benchmark.py          基准入口
mini_dt_ocr/               glyph_ocr / layout / table_parser / formula_parser / pipeline / synthetic_docs
tests/test_mini_dt_ocr.py  单元测试
test_mini_dt_ocr.py        根目录 unittest 包装
runs/                      合成页、叠加图、解析 Markdown/JSON、summary.json
visualizer.html            结果对照页
HOTSPOTS.md                当日热点归档
```

## 参考来源与核验日期 2026-12-28

- 官方 GitHub：https://github.com/ant-research/DT-OCR
- 官方 Hugging Face：https://huggingface.co/inclusionAI/DT-OCR-1.0
- X 帖：https://x.com/ZaGo0o0/status/2137512306997088435
