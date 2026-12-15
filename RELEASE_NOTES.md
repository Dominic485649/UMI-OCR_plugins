# PaddleOCR-VL 插件 v3.2.5 · Windows x64

**修复部分扫描书籍解析到第 22 页后提前结束的问题。** 旧版会累计已渲染页面的像素，达到上限后跳过剩余页面。新版按页处理，前面识别过的页面不再占用后续页面的像素额度。[查看问题 #5](https://github.com/Dominic485649/UMI-OCR/issues/5#issuecomment-7732658578)

在反馈的 240 页扫描 PDF 上，旧版完成 22 页后停止。本次本机 GPU 复测完成全部 **240 页**，生成 **525 张插图**，没有失败页或未完成区域。含跨页处理共耗时约 30 分 17 秒。实际耗时取决于文档内容、模型配置和硬件。

## 长文档与插图

- 「文档解析」默认每个任务最多处理 **2,000 页**，任务时限 **3,600 秒**。本地导出插图默认最多 **5,000 张**，合计 **1 GiB**。以上四项都可以在文档解析的高级设置中调整。
- 导出插图统一使用 **JPEGli，质量 95**，文件扩展名为 `.jpg`。识别前的页面和裁图保持无损，双层 PDF 保留原页面。
- 插图达到数量或体积上限时，保留已保存的插图，提示超限原因，并继续识别后续正文。个别页面无法渲染时，记录具体页码与失败原因。
- HTTP 结构化文档任务默认不限插图张数，插图合计受下载额度约束。可通过请求参数调整页数、时限和插图额度。

## 升级

**请先安装 Umi-OCR 本体 v3.2.4 或更新版本。** 本体提供 JPEGli 编码支持和统一日志。原有模型可以继续使用，升级时优先复用校验通过的 GPU 运行库。

离线新装时，请将插件程序包、配套的 `_gpu.tar.xz` 和 `release.json` 放在同一目录，在首页「离线安装」中选择该清单。

---

# PaddleOCR-VL 插件 v3.2.4 · Windows x64

「文档解析」导出的**文字版 PDF 现在会在原位置保留插图**。阅读电路图、流程图或软件截图时，可以直接搜索和复制图中识别出的文字。

## 两种 PDF 怎么选

在「文档解析 → 设置 → 导出设置 → 保存文件类型」中，可单独选择一种，也可同时勾选两种。

| 导出格式 | 适用场景 | 页面效果 |
| --- | --- | --- |
| 文字版 PDF（保留插图） `.text.pdf` | 阅读正文、复制段落、查找图中标注 | 正文按版面块重新排版。插图区域显示原图，识别出的图中文字写入透明文字层。 |
| 双层可搜索 PDF `.layered.pdf` | 保留扫描件原貌、对照原文 | 保留整页原始画面，叠加可搜索、可复制的透明文字层。 |

处理扫描件时，请在解析前开启「识别插图中的文字」（默认开启）。即使没有识别出文字，插图也会保留。如果模型只返回整张插图的位置，搜索高亮可以定位到图内，但可能无法精确对齐每个字。

## 排版与导出性能

- 正文会根据版面块的宽高**自动换行并尽量放大字号**，避免文字越界。表格按单元格排版，支持合并单元格。旋转页和裁剪页上的文字位置也已修正。
- **PDF 导出转到后台执行**，等待时可以继续阅读。同时生成两种 PDF 只需排版一次。按钮会显示「导出中…」，完成后可在通知中查看保存位置。
- 打开预览时，程序会推迟渲染 Markdown 源码、JSON 和结构块列表，直到你切换到对应标签。

**同时导出两种 PDF 的实测耗时缩短约 72%**，从 v3.2.3 的 **9.42 秒**降至 **2.60 秒**。

测试在同一台电脑上进行，复用同一份 33 页扫描文档的解析结果（695 个版面块、14 张插图）。每版各测 3 次，取导出耗时的中位数，不含 OCR 识别时间。实际耗时随硬件和文档内容而异。

## 兼容性变更 · 移除 CSV 导出

「文档解析」已移除 CSV 选项。需要表格结构时请选择「结构化 JSON」，需要按页处理结果时请选择「逐页 JSONL」。

## 安装与升级

在 Umi-OCR 首页「当前版本」更新 PaddleOCR-VL。建议同时更新 **Umi-OCR 本体 v3.2.3**，以使用按需加载的 Web 预览和修复后的应用内通知。已有模型可继续使用，升级时会优先复用通过校验的 GPU 运行库。

离线新装时，将插件程序包、配套 GPU 运行包（`_gpu.tar.xz`）和 `release.json` 放在同一目录，从首页「离线安装」选择该清单。

---

# PaddleOCR-VL 插件 v3.2.3 · Windows x64

本版改善扫描 PDF 的版面与内容识别，减少插图文字识别因重复输出造成的长时间等待。

## 本次更新

- **插图文字识别**。「文档解析 → 高级」新增「插图文字最大输出 token」，默认 4096，可独立调整，实际值还受文档输出上限限制。「识别插图中的文字」开关继续可用。
- **识别重试与进度**。插图文字触及上限时分段重试一次，两段共用一次识别的输出预算，并抑制重复输出。重试仍失败时保留图片，提示实际页码与区域并继续解析后续页面。识别进度同时显示页码、区域和尝试次数。
- **代码清单**。修复部分扫描页的长代码清单被截成半个表格的问题，识别后保留代码换行。
- **行内公式**。修复正文和图注中的部分箭头显示为红色公式源码的问题。

## 安装与升级

在 Umi-OCR 首页「当前版本」更新 PaddleOCR-VL。上述解析修复可在 Umi-OCR 3.2.1 使用。预览位置修复需同时更新Umi-OCR 本体 3.2.2。升级时可继续使用已配置的模型及校验通过的 GPU 运行库。

离线新装时，将插件程序包、配套 GPU 运行包和 `release.json` 放在同一目录，从首页「离线安装」选择该清单。

| 组件 | 文件 |
| --- | --- |
| PaddleOCR-VL 插件程序 | `Umi-OCR-Plugin_PaddleVL_v3.2.3_Windows_x64.tar.xz` |
| PaddleOCR-VL GPU 运行库 | `Umi-OCR-Plugin_PaddleVL_v3.2.3_Windows_x64_gpu.tar.xz` |

## SHA-256 校验值

```text
260fe2049545e8ec0ee564381df61925c6a8076bfe23cbfc5544838ecd79d466  Umi-OCR-Plugin_PaddleVL_v3.2.3_Windows_x64.tar.xz
a0ec13f3392858383b344b065d1dad97b2b3ba7256b249aed1a392c46ed03e27  Umi-OCR-Plugin_PaddleVL_v3.2.3_Windows_x64_gpu.tar.xz
```

附件摘要见发布时随包提供的 `SHA256SUMS.txt`，组件信息见 `release.json`。

[配套 Umi-OCR 本体 3.2.2](https://github.com/Dominic485649/UMI-OCR/releases/tag/v3.2.2)

---

# PaddleOCR-VL 插件 v3.2.2 · Windows x64

本版配套 Umi-OCR v3.2.1，适用于 Windows x64。CUDA 推理需要兼容的 NVIDIA 显卡和驱动，已在 GeForce RTX 4060 Laptop GPU（8 GB）上验证。

- **文字识别**。PaddleOCR-VL 升级至 1.8，可识别图片中的文字并标出位置。llama.cpp 按设置的上下文和批次启动。
- **文档解析**。PP-DocLayoutV4 通过 Windows ML 检测版面，输出区域四点坐标和阅读顺序。插件内置跨页处理模型，可在 CPU 上离线合并表格、整理标题层级、衔接段落。「页面形变矫正」、图表识别、印章文字和插图文字识别默认开启。文档每个区域最多输出 16384 个 token。解析时可指定起止页，默认从第 1 页到末页（max）。解析页的识别选项、页码和导出设置只在本次运行中生效，重启软件后恢复默认值。

- **结果导出**。解析后可同时勾选双层可搜索 PDF、单层纯文本 PDF、Markdown、结构化 JSON、CSV 和逐页 JSONL。默认勾选 Markdown 和 JSON，相关图片随文档保存。CSV 中的表格按行列展开。导出默认忽略空白页，并保存在原文件旁的同名文件夹。

## 安装

在本体首页「当前版本」找到 PaddleOCR-VL，选择「下载安装」或「检查更新」。从 3.2.1 升级时，已有 GPU 运行库校验通过即可复用。离线新装时，将下表两个归档与 `release.json` 放在同一目录，点击「离线安装」并选择该清单。[下载本体 v3.2.1](https://github.com/Dominic485649/UMI-OCR/releases/tag/v3.2.1)

安装或升级后，在「全局设置 → 插件管理」下载或重新选择以下模型。旧模型和已有设置会保留。

| 用途 | 选择的文件或目录 |
| --- | --- |
| 文字识别 | 主模型 `PaddleOCR-VL-1.8-GGUF.gguf` 和视觉投影 `PaddleOCR-VL-1.8-GGUF-mmproj.gguf` |
| 完整文档解析 | 另选 `PP-DocLayoutV4-ONNX` 目录，其中应含 `document_layout/inference.onnx` |

1.6 和 1.8 的视觉投影大小相同，插件会通过 SHA-256 检查所选版本。[官方 GGUF 与视觉投影](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF/tree/160d75aebaf1c56c6bd3b8b195e14d2a2b9b52a2) · [官方 V4 版面模型](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx/tree/70eac53301e3c064b848e7c9ec89b30a6f8d65ff)

## 下载与校验

| 用途 | 归档 |
| --- | --- |
| 插件程序（安装与更新） | `Umi-OCR-Plugin_PaddleVL_v3.2.2_Windows_x64.tar.xz` |
| GPU 运行库（llama.cpp、CUDA、cuBLAS） | `Umi-OCR-Plugin_PaddleVL_v3.2.2_Windows_x64_gpu.tar.xz` |

各附件的 SHA-256 见 `SHA256SUMS.txt`，第三方许可见 `licenses.tar`。[插件源码](https://github.com/Dominic485649/UMI-OCR_plugins/tree/paddlevl-v3.2.2) · [构建说明](https://github.com/Dominic485649/UMI-OCR/blob/v3.2.1/docs/BUILD_WINDOWS_WINML.md)

---

# 3.2.1

PP-OCR 和 PaddleVL 分别使用 ppocr-v3.2.1 和 paddlevl-v3.2.1，兼容本体 Host API 2.11、Python 3.15。PP-OCR 完整包、PaddleVL 程序包与配套 GPU 运行库、许可和清单统一放在本体仓库的 `release/v3.2.1/ppocr/` 和 `release/v3.2.1/paddlevl/`。GitHub 分发仍使用插件仓库的对应标签。详细安装和迁移步骤见 [README](README.md)。

## 旧版发布记录

# Release Notes

## 3.2.0（开发中，未发布）

- 普通档使用精简 cu126；RTX 50 档使用 cu129。同一插件择一安装。Paddle 与 llama.cpp 的显卡支持分别核对，不把架构静态检查写成实机通过。
- llama.cpp 改用经审阅的外部成品，只分发自身 EXE、DLL 及必要许可。Microsoft Visual C++ x64 和 NVIDIA CUDA 13 cuBLAS 由系统提供，不随这套运行时分发，也不替代 Paddle 自己的依赖。
- 新组合及 RTX 50 真机结果以本轮实际归档验收为准；上述说明不代表已有可发布产物。

## 3.1.5（本地 GPU 兼容修复候选，未发布）

- 在 3.1.4 精简基线上迁入 Paddle GPU 3.3.1 / CUDA 12.9 私有闭包及核心架构覆盖记录；共用明确的设备/自检诊断，MX250（sm61）提前拒绝，不回退 CPU。
- 保留派生 OpenCV、ModelScope 下载子集、科学计算子集和 Stored-ZIP；按真实 RECORD 与 PEP 639 许可路径绑定新 NVIDIA 输入。共享命名空间不冒认归属，未恢复可选 future 包。
- llama CUDA 13.4 原生载荷和对应来源按原摘要复用，模型/量化精度不变。两个插件仍独立安装，不借用宿主或另一插件私有依赖。
- RTX 4060 Laptop 上真实 Spotting、文档 HTTP、共享服务、标题 KMeans、表格及导出通过；RTX50 实机、截图捕获/HDR/混屏继续 NOT_RUN。本次归档及固定安装结果以独立最终回执为准。
- NVIDIA/源码/组合许可及当次程序和文案审查门禁保留；本地提交或构建不授权 GitHub 推送、标签或 Release。

## 3.1.2（本地候选，未发布）

- 需要 Umi-OCR 3.1.2／Host API 2.9；复用宿主统一图片解码和受限离线富 Markdown 预览。
- 修复 PDF 推理／预览分辨率及图片 DPI 差异导致的版面框偏移；以结果页尺寸映射到实际预览像素，不重复乘视图缩放。
- 原始块内容仅在最终输出时格式化，修复跨页重组图片块被重复生成；保留合法跨页图片、原始块顺序及官方重组语义，补全重组资源别名映射。
- 补齐官方跨页表格合并所需的 Beautiful Soup／SoupSieve 纯 Python 依赖和原始许可；增加实际官方表格路径的构建门禁，避免多页文档因延迟导入缺失而仅部分完成。
- 文档输入与图片 OCR 共用 JPEG、PNG、WebP、AVIF、JXL、JPEG XR、BMP、TIFF 等解码能力，保留原文件身份、EXIF 方向、透明白底、TIFF 逐页及预算限制。
- 默认显示预览，保留 Markdown 源码、JSON 和结构块；默认导出 Markdown／JSON 和图片，TXT 仅作同内容 `.md.txt` 兼容适配。
- Spotting 明确声明不提供识别置信度；部分完成显示具体原因，不伪装整篇成功。
- GGUF、mmproj、版面模型和量化精度不变，不下载或修改权重；本次不重建 CUDA 插件，也不包含 GitHub 发布授权。

## 3.0.0（仅本地，未发布）

- PaddleVL 独立升级至 3.0.0，适配 Umi-OCR 3.x 对已知旧插件的迁移检查，保留 Host API 2.8 契约。
- 默认 llama.cpp 服务端口统一为 9931，覆盖设置、端点缺省回退及真实验收脚本；保留用户显式指定的其他端口。
- 本次构建和安装仅供本地使用，不推送、创建标签或 Release，后续合并到下一次发布。
- 模型、llama-server、GGUF/mmproj 与 PP-DocLayoutV3 仍由用户自备，不随插件分发。

## 2.8.1 (unreleased)

- Added the PaddleOCR-VL 1.6 **文字识别** capability for the existing OCR
  workflow, with official Spotting coordinates/polygons and nullable VLM
  confidence.
- Kept **文档解析** as an independent full Pipeline capability; it preserves
  layout blocks, official IDs/order, Markdown, JSON, table/formula metadata and
  exported image resources.
- Added one shared, globally managed local llama.cpp service for both modes.
  Its CLI capabilities are checked at runtime; paths and resource settings are
  supplied by the user and no model asset is modified.
- This note documents source changes only. It is not a packaged or published
  release, and real PP-DocLayoutV3/GPU acceptance remains environment-specific.

## 1.0.0

- Migrated the structured document adapter, its QML page, build scripts,
  dependency locks, and mock regression out of the Umi-OCR base repository.
- Established this independent AGPL-3.0-or-later source-delivery project.
- No model weights, runtime servers, GGUF files, mmproj files, or layout-model
  assets are included in this release.
