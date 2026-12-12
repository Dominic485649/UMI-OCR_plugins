# PaddleOCR-VL 插件 3.2.4 · Windows x64

适用于 Umi-OCR 3.2.1。图片文字识别和区域识别升级至 PaddleOCR-VL 1.8，文档版面升级至 PP-DocLayoutV4，可输出四点框及阅读顺序。「页面形变矫正」、图表识别、印章文字和插图文字识别默认开启。文档输出上限默认 16384 token，插图文字上限默认 4096 token，可在文档解析的「高级」设置中调整。建议配合 Umi-OCR 3.2.3 使用按需加载的整篇预览。解析页码默认从第 1 页到末页（max）。跨页表格、标题层级和段落处理使用内置模型，可离线运行。

一次解析后可勾选双层可搜索 PDF、文字版 PDF、Markdown、JSON 和逐页 JSONL，默认保存至原文件旁的同名文件夹。双层 PDF 保留整页原貌。文字版 PDF 重新排版正文，按原位置保留插图，图中识别出的文字可搜索和复制。重启软件后，解析页的识别选项、页码和导出设置恢复默认值。

## 从 3.2.1 升级

1. 保存当前工作，从首页更新 PaddleOCR-VL，或在同一文件夹放好程序包、配套 GPU 包及 `release.json`，选择「离线安装」。
2. 重启后进入「全局设置 → 插件管理 → PaddleOCR-VL 1.8」，分别下载或选择 `PaddleOCR-VL-1.8-GGUF.gguf` 和 `PaddleOCR-VL-1.8-GGUF-mmproj.gguf`。旧投影与新版字节数相同，插件会核验 SHA-256。
3. 文档解析还需下载或选择 PP-DocLayoutV4 的模型根目录，其中应含 `document_layout/inference.onnx`。方向识别、去扭曲及跨页增强已内置。升级保留旧模型、设置和解锁文件。

程序安装和更新共用一个包。完整 llama.cpp、CUDA 与 cuBLAS 随同一版本的 GPU 附件提供，更新器优先复用校验通过的本地运行库。


[官方主模型和视觉投影](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF/tree/160d75aebaf1c56c6bd3b8b195e14d2a2b9b52a2) · [官方 V4 版面模型](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx/tree/70eac53301e3c064b848e7c9ec89b30a6f8d65ff)

---

# Umi-OCR 3.2.1 · Windows x64

把本体解压到空目录并运行 Umi-OCR.exe。在首页“当前版本”选择插件下载安装，也可逐项检查更新。请在安装前导出结果，安装完成会重启。富文本预览需要系统 WebView2。

离线安装时，把可信的插件 release.json 与对应程序包放在一起，从首页“离线安装”选中该清单。PP-OCR 只需一个含模型的完整包。PaddleOCR-VL 首次安装还需配套的 _gpu.tar.xz，后续校验通过即可复用已有运行库。已手动解压 VL 程序包的用户可在首页下载或导入运行库。VL 主模型、视觉投影和版面模型在设置中从官方仓库下载或手动导入。

从 3.2.0 迁移时，先退出旧版。在新目录放好原先安装的全部插件，运行 `.\UmiOCR-data\runtime\python.exe -I -B .\UmiOCR-data\updater.py migrate`，选择旧目录并确认。迁移后继续使用原目录。日常可在“关于”手动检查并勾选组件。启动时会在距上次检查超过 6 小时后查询，未经确认不会下载安装。

[本体](https://github.com/Dominic485649/UMI-OCR)使用 v 标签，[两个插件](https://github.com/Dominic485649/UMI-OCR_plugins)分别使用 ppocr-v 和 paddlevl-v 标签。版本可不同，安装组合须满足 Host API、Python ABI 和共享库声明。运行包保留必要声明，其余材料见各发行版的 licenses.tar。

---

## 以下为 3.2.0 历史记录

# PaddleOCR-VL 1.6 Windows ML 插件

当前 **3.2.0 Windows x64 本地交付**要求 Host API `>=2.10,<3.0` 和宿主 CPython 3.13；本次与宿主及 PP-OCR WinML 同版。本地交付不代表公开发布。[主项目](https://github.com/Dominic485649/UMI-OCR) · [公开插件](https://github.com/Dominic485649/UMI-OCR_plugins)

## 能力与模型

- 图片 OCR 使用官方 v1.6 Spotting，保留文字和四点多边形；模型不提供置信度时保持未知，不伪造百分比。Spotting 不加载额外版面模型。
- 完整文档的版面由 Windows ML 执行官方 PP-DocLayoutV3 ONNX，可选 CPU 或 DirectML；沿用 PaddleX 3.7.2 文档后处理、区域提示、跨页重组、Markdown、结构化 JSON 和资源。默认通过 HTTP 使用，文档任务 UI 默认不展示。
- 两项能力共用既有 llama.cpp，默认端口 9931，仅监听回环，不接管外部服务。配置和授权仍由宿主管理。
- 主 GGUF、视觉投影 GGUF 与版面 ONNX 可手动导入或确认下载。文档模型根须含 `document_layout/inference.onnx`，旧 Paddle 版面目录不自动转换。下载落在当前插件的 `model/`，校验完成才回填，不覆盖冲突，不搬迁外部模型，不在启动时自动下载。

## 安装

完整解压同版纯本体，把 `Umi-OCR-Plugin_PaddleVL_v3.2.0_Windows_x64.tar.xz` 与 `Umi-OCR-Plugin_PaddleVL_Runtime_v3.2.0_Windows_x64.tar.xz` **都**解压到同一本体根目录。插件位于 `UmiOCR-data/plugins/win32_PaddleOCRVL_1_6/`，内部 ID 保持不变。不与旧 Paddle 运行包混装。更新前正常退出；保留设置、任务资源和模型。

适配器和运行包按摘要配对。Runtime 包含 PaddleX 文档编排、WinML 与已锁定的 llama.cpp 组件，不包含 PaddlePaddle、旧 PaddleOCR 推理包、Paddle 专用 CUDA 12.x/cuDNN、GGUF、mmproj 或版面权重。保留 llama.cpp 自身所需的兼容 CUDA 13 runtime、cuBLAS、驱动和 VC++ 运行条件；版面选择 CPU 不会取消 llama.cpp 的 GPU 前提。配套运行与对应源码、审计材料分开，见 [SOURCE-CODE.md](SOURCE-CODE.md)。

## 构建与验证

`Build-Plugin.ps1 -LocalCandidate` 使用新 `-StagingRoot`、宿主 `-Python`、已核验的 `-WinMLRuntimeArchive`、同版 `-WinMLNativeCandidate` 和 `-RepositoryAllocatedBytes`。运行档按 [独立锁](tools/winml-paddlevl-runtime.lock.json) 原字节复用；当前构建不读取旧固定安装，不使用旧 `cu126/cu129` 路径。通过宿主的本地封存链生成匹配归档，再从归档重装并验证实际流程；不把摘要、旧平台记录或仅 Spotting 当作完整文档通过。

截图/HDR/混屏、Windows 10、Turing 和 RTX 50 实机不能从本机结果推定。现有 llama.cpp 成品只验应用衔接，不主动复核上游；其历史来源见 [EXTERNAL_LLAMA_INPUT.md](EXTERNAL_LLAMA_INPUT.md)。公开前仍需当次程序与文案审批及对应许可、源码、模型权利审查。

## 许可

插件适配器采用 AGPL-3.0-or-later，保留 [LICENSE](LICENSE)、[COPYING](COPYING) 与第三方声明。收费交付或支持不限制接收者复制、修改及再分发覆盖内容的权利。运行库、NVIDIA 和模型各受其条款约束，不主张新增模型或商标授权。
