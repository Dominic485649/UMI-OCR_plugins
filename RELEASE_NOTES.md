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
