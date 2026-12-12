# PaddleOCR-VL 插件 3.2.4

本次更新文档解析结果的显示和 PDF 导出，移除 CSV 输出。模型和上游依赖不变，GPU 运行库沿用 3.2.3 的原包。

## 3.2.3

本次更新本地文档流程中的区域识别预算、重试、长代码清单和 Markdown 转换。上游 PaddleX 源码、模型来源和授权记录沿用 3.2.2，GPU 附件与 3.2.2 的运行库使用相同字节。

插件保留 Python 3.15 和 Host API 2.11。文档流程取自 PaddleX 3.8.0，来源、上游文件摘要与离线模型包摘要见 `win32_PaddleOCRVL_1_6/doc_core/UPSTREAM.json`。文档后处理在插件内执行，三份用户模型通过插件清单中的固定官方修订获取。

在 Windows x64 CPython 3.15 环境，PaddleX 3.8.0 官方 wheel 要求 NumPy <2.4，该范围缺少匹配的 cp315 wheel。故沿用宿主兼容层并对齐官方 3.8.0 文档代码。

构建使用 3.2.1 已校验的 Windows ML 和 llama.cpp 输入。从 PyPI 获取 `tools/vl-postprocess-wheels.json` 列出的 Windows wheels，将它们和上游 `docPostprocess.bundle`（本地名 `postprocess.tar.gz`）放到独立暂存目录的 `inputs/`。在已有干净 3.2.1 暂存树上运行 `python tools/build_portable.py paddlevl <stage> --refresh`。程序包和 GPU 包由本体仓库的 `build/tools/release_component.py` 生成。保留 PaddleX 的 Apache-2.0 文件头，附带各 wheel 自带的许可。下文保留先前版本的来源说明。

# 3.2.1 源码与依赖

本体源码位于 [UMI-OCR](https://github.com/Dominic485649/UMI-OCR)，插件源码位于 [UMI-OCR_plugins](https://github.com/Dominic485649/UMI-OCR_plugins)。各组件对应源码见各自发布标签。本体提供共享的 [zimg 3.0.6](https://github.com/sekrit-twc/zimg/tree/release-3.0.6) Spline36，桥接代码和锁定构建步骤见本体 build/windows/Build-Spline.ps1。Windows x64 共用 Python 3.15.2，Host API 2.11。下载与构建输入见本体 build/portable-windows.lock、插件 portable-windows.lock 和原生依赖锁。可用同版本 PyPI 项目页查阅 wheel 的上游源码链接。

PDF 使用 PyMuPDF 1.28.2 官方 wheel，包含 MuPDF 1.28.2 原生库和上游声明。按项目约定原样分发，未作专项核验或许可处理。VL 使用 WinML、llama.cpp 和提取自 PaddleX 的文档处理代码。来源和修改记录见插件 doc_core/UPSTREAM.json。完整 PaddleX 和 PaddlePaddle 不属于运行依赖。保留原有适用的第三方来源记录，历史归档摘要不适用于本轮。

---

## 以下为 3.2.0 历史记录

# PaddleVL 3.2.0 对应源码

3.2.0 的适配器、必要 QML、构建脚本、依赖锁、修改及适用的第三方源码和许可属于对应源码材料。适配器与独立运行包按版本和 SHA-256 绑定；模型由用户导入或确认下载，不嵌入运行归档。

项目源码精简快照及其原验收映射见主仓库 `build/audit/winml-320-cutover-r1/source-review-clean-20261129-r1/README.md`。当前运行包依赖的 llama.cpp 来源与构建输入、科学计算依赖源码和构建输入已另行保留并校验；精简项目快照本身不证明全部第三方对应源码已验收。

3.2.0 仅使用同版 Windows ML 运行归档和 PP-OCR 候选封存适配器；旧 Paddle 闭包构建入口已退役。公开分发前仍须核对实际运行载荷、对应源码、模型和各组件许可；本地候选与测试结果不代表公开发布授权。
