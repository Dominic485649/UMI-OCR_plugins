# Umi-OCR 插件 3.2.1 · Windows x64

本仓库维护 PP-OCRv6 Windows ML 和 PaddleOCR-VL 1.6。两个插件都需要 [Umi-OCR 本体](https://github.com/Dominic485649/UMI-OCR)，可以单独安装，也可以同时使用。

## 从首页安装插件

1. 打开[本体 3.2.1 正式版](https://github.com/Dominic485649/UMI-OCR/releases/tag/v3.2.1)，在 **Assets** 中下载 `Umi-OCR_v3.2.1_Windows_x64.tar.xz`。完整解压到可写的空文件夹，运行 `Umi-OCR.exe`。
2. 在最左侧的 **新标签页 → 当前版本**，点所需插件右侧的 **下载安装**。在“组件更新”中确认勾选项。安装完成会重启软件，请先导出未保存的结果。
3. 重启后，该行会显示已安装的版本号。可按同样步骤安装另一个插件。使用时在 OCR 功能页选择 **识别模型**。

| 插件 | 装好后还需要什么 |
| --- | --- |
| [PP-OCR](https://github.com/Dominic485649/UMI-OCR_plugins/releases/tag/ppocr-v3.2.1) | 完整包已含识别、方向和去扭曲模型，可直接识别。 |
| [PaddleOCR-VL](https://github.com/Dominic485649/UMI-OCR_plugins/releases/tag/paddlevl-v3.2.1) | 方向和去扭曲模型已内置。首次在线安装会按需下载 GPU 运行库。还需配置下文的 VL 模型。 |

各组件独立更新。点 **检查更新** 可手动检查。已安装组件有兼容新版时，版本号旁显示红点，按钮变为 **点击更新**。自动检查只在启动时进行，两次间隔超过 6 小时。安装前仍需确认。

## 离线安装插件

从上表中对应的正式版页面下载附件。每个插件用单独的文件夹，保留文件原名，避免两个 `release.json` 相互覆盖。

| 文件夹 | 放在一起的文件 |
| --- | --- |
| PP-OCR | `release.json`、`Umi-OCR-Plugin_PPOCR_v3.2.1_Windows_x64.tar.xz` |
| PaddleOCR-VL | `release.json`、`Umi-OCR-Plugin_PaddleVL_v3.2.1_Windows_x64.tar.xz`、`Umi-OCR-Plugin_PaddleVL_v3.2.1_Windows_x64_gpu.tar.xz` |

按各自的 `SHA256SUMS.txt` 核对文件。保持插件包压缩状态，在 **当前版本 → 离线安装** 中选一个插件的 **`release.json`**，确认安装。重启后可继续安装另一个插件。

## 下载或导入 VL 运行库

安装 VL 后，首页 **当前版本 → VL 运行库** 提供以下操作。运行库包含 llama.cpp、CUDA 和 cuBLAS。VL 推理需要兼容的 NVIDIA 显卡和驱动。

- **在线** — 缺少运行库时点 **下载**。已有运行库时点 **校验修复**。升级或修复会优先复用本地文件，只有缺失、损坏或不兼容时才下载。
- **离线** — 点 **导入**，直接选择与已装 VL 同一 Release 的 **`_gpu.tar.xz`** 文件，无需解压。确认后按提示重启。

## 下载或导入 VL 模型

从首页点 **插件管理**，或打开 **全局设置 → 插件管理 → PaddleOCR-VL 1.6**。图片文字识别需要前两项，完整文档解析还需要第三项。

| 设置项 | 离线时选择什么 |
| --- | --- |
| 主 GGUF | [PaddleOCR-VL-1.6-GGUF.gguf](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/tree/511b09642bb324401f15f97cc23bc67e8f0a291d) |
| 视觉投影 GGUF | 同一仓库中配套的 `PaddleOCR-VL-1.6-GGUF-mmproj.gguf` |
| 版面检测模型目录 | 含 `document_layout/inference.onnx` 的文件夹。权重取自 [PP-DocLayoutV3 ONNX](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_onnx/tree/46bbdf188bb0a772c08aed74882ce7e51a8f1ea6)。 |

- **在线** — 逐项点 **下载**，核对大小和保存位置后确认。软件从 PaddlePaddle 官方模型仓库下载到当前插件的 `model/`，校验成功后自动填入路径。
- **离线** — 点各行的文件夹按钮，分别选择两个 GGUF 文件。将版面模型放在 `PP-DocLayoutV3-ONNX/document_layout/inference.onnx`，第三项选 **`PP-DocLayoutV3-ONNX`**。外部模型保留在原处，请保持路径可用。

两个 GGUF 合计约 1.69 GiB，版面模型约 124.5 MiB。模型不会随软件启动自动下载。若提示“文档解析界面未解锁”，可按弹窗中的 **查看配置解锁方法** 操作。

## 获取对应源码

各插件独立发布，版本号可以不同。复现本次发布时，分别使用 [ppocr-v3.2.1](https://github.com/Dominic485649/UMI-OCR_plugins/tree/ppocr-v3.2.1) 和 [paddlevl-v3.2.1](https://github.com/Dominic485649/UMI-OCR_plugins/tree/paddlevl-v3.2.1)。两个标签的共享 Windows ML 模块略有不同，主分支采用 VL 标签中的版本。

[模型获取说明](https://github.com/Dominic485649/UMI-OCR/blob/main/docs/MODEL_DOWNLOADS.md) · [源码说明](SOURCE-CODE.md) · [llama.cpp 构建输入](EXTERNAL_LLAMA_INPUT.md) · [第三方声明](NOTICE.md)

## 许可

插件适配器采用 AGPL-3.0-or-later，保留 [LICENSE](LICENSE)、[COPYING](COPYING) 与第三方声明。收费交付或支持不限制接收者复制、修改及再分发覆盖内容的权利。运行库、NVIDIA 和模型各受其条款约束，不主张新增模型或商标授权。
