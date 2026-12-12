<h1 align="center">
  <img src="docs/images/icon-256.png" width="74" alt=""><br>
  Umi-OCR 插件
</h1>

<p align="center"><strong>日常提字用 PP-OCR，文档版面、表格与插图交给 PaddleOCR-VL。</strong></p>

<p align="center">
  <a href="https://github.com/Dominic485649/UMI-OCR_plugins/releases/tag/ppocr-v3.2.1"><img alt="PP-OCR 3.2.1" src="https://img.shields.io/badge/PP--OCR-3.2.1-087F73?style=flat-square"></a>
  <a href="https://github.com/Dominic485649/UMI-OCR_plugins/releases/tag/paddlevl-v3.2.4"><img alt="PaddleOCR-VL 3.2.4" src="https://img.shields.io/badge/PaddleOCR--VL-3.2.4-25638B?style=flat-square"></a>
  <a href="https://github.com/Dominic485649/UMI-OCR/releases/tag/v3.2.3"><img alt="Umi-OCR 3.2.3" src="https://img.shields.io/badge/Umi--OCR-3.2.3-465967?style=flat-square"></a>
</p>

<p align="center">
  <a href="https://github.com/Dominic485649/UMI-OCR/releases/tag/v3.2.3"><strong>下载本体</strong></a>　·　<a href="https://github.com/Dominic485649/UMI-OCR/blob/main/docs/INSTALL.md">离线安装</a>　·　<a href="https://github.com/Dominic485649/UMI-OCR/blob/main/docs/MODEL_DOWNLOADS_VL18.md">模型下载</a>　·　<a href="RELEASE_NOTES.md">更新记录</a>
</p>

![Umi-OCR 工作台。右侧列出本体、两个插件的独立版本以及 VL 运行库](docs/images/workbench.png)

## 选哪个插件

| [PP-OCRv6 Windows ML](https://github.com/Dominic485649/UMI-OCR_plugins/releases/tag/ppocr-v3.2.1) | [PaddleOCR-VL 1.8](https://github.com/Dominic485649/UMI-OCR_plugins/releases/tag/paddlevl-v3.2.4) |
| :--- | :--- |
| ![PP-OCR 在截图OCR页定位文字](docs/images/ocr.png) | ![VL 解析出标题、插图与表格](docs/images/preview.png) |
| **文字识别**　截图、批量图片、普通文档 OCR。完整包包含检测、识别、方向与去扭曲模型。 | **文字识别与文档解析**　检测版面和阅读顺序，处理表格、图表和插图，导出 Markdown、JSON 或可搜索 PDF。 |
| CPU 或 DirectML GPU。没有兼容显卡时可以手动选 CPU。[调整推理设备](https://github.com/Dominic485649/UMI-OCR/blob/main/docs/SETTINGS_PP_OCRV6.md) | 需要兼容的 NVIDIA 显卡、驱动与 GPU 运行库。版面检测可单独选 CPU 或 DirectML。[查看 PDF 实例](https://github.com/Dominic485649/UMI-OCR/blob/main/docs/PDF_EXPORT.md) |

## 三步装好

1. **打开本体**　将 [Umi-OCR 3.2.3 Windows x64](https://github.com/Dominic485649/UMI-OCR/releases/tag/v3.2.3) 完整解压到可写目录，运行 `Umi-OCR.exe`。
2. **添加插件**　在「新标签页 → 当前版本」点击所需插件的「下载安装」，确认并重启。两个插件可同时安装。VL 会按需下载 GPU 运行库。
3. **检查模型**　PP-OCR 可以直接粘贴图片测试。VL 请到「全局设置 → 插件管理」配置 1.8 主 GGUF 和配套视觉投影。解析文档还要配置 PP-DocLayoutV4，使用图形界面时请[启用文档解析页](https://github.com/Dominic485649/UMI-OCR/blob/main/docs/UI_UNLOCK.md)。

[图解安装和迁移](https://github.com/Dominic485649/UMI-OCR/blob/main/docs/INSTALL.md) · [VL 1.8 模型文件与目录](https://github.com/Dominic485649/UMI-OCR/blob/main/docs/MODEL_DOWNLOADS_VL18.md) · [旧版 VL 1.6](https://github.com/Dominic485649/UMI-OCR/blob/main/docs/MODEL_DOWNLOADS.md) · [结构化 HTTP API](https://github.com/Dominic485649/UMI-OCR/blob/main/docs/http/api_document.md)

<details>
<summary><strong>离线电脑要带哪些文件？</strong></summary>

按发布标签分别建目录，核对各自的 `SHA256SUMS.txt`，保留文件原名和压缩格式。在本体「当前版本 → 离线安装」中选择对应的 `release.json`。

- [PP-OCR 3.2.1](https://github.com/Dominic485649/UMI-OCR_plugins/releases/tag/ppocr-v3.2.1)　`release.json` 与 `Umi-OCR-Plugin_PPOCR_v3.2.1_Windows_x64.tar.xz`。安装与更新共用完整包。
- [PaddleOCR-VL 3.2.4](https://github.com/Dominic485649/UMI-OCR_plugins/releases/tag/paddlevl-v3.2.4)　`release.json`、`Umi-OCR-Plugin_PaddleVL_v3.2.4_Windows_x64.tar.xz` 与同版 `Umi-OCR-Plugin_PaddleVL_v3.2.4_Windows_x64_gpu.tar.xz`。主模型、投影和版面模型另行准备。

已安装 VL 时，可以在首页的「VL 运行库 → 导入」直接选择同版 `_gpu.tar.xz`。程序会复用通过校验的文件。

</details>

## 对应源码

Windows x64 插件使用 Host API `>=2.11,<3.0` 和 CPython 3.15。复现某一正式版本时，分别检出 [ppocr-v3.2.1](https://github.com/Dominic485649/UMI-OCR_plugins/tree/ppocr-v3.2.1) 和 [paddlevl-v3.2.4](https://github.com/Dominic485649/UMI-OCR_plugins/tree/paddlevl-v3.2.4)。`main` 合入了较新的共享模块。为兼容原有配置，VL 1.8 沿用 `win32_PaddleOCRVL_1_6` 目录及插件 ID。

[开发接口](https://github.com/Dominic485649/UMI-OCR/blob/main/docs/PLUGIN_API.md) · [构建指南](https://github.com/Dominic485649/UMI-OCR/blob/main/docs/BUILD_WINDOWS_WINML.md) · [源码说明](SOURCE-CODE.md) · [llama.cpp 构建输入](EXTERNAL_LLAMA_INPUT.md) · [第三方声明](NOTICE.md)

由 [Dominic485649](https://github.com/Dominic485649) 维护。感谢 [hiroi-sora/Umi-OCR_plugins](https://github.com/hiroi-sora/Umi-OCR_plugins) 及上游贡献者。[问题反馈](https://github.com/Dominic485649/UMI-OCR_plugins/issues) · [QQ 群「AWJ | Umi-OCR」](https://qm.qq.com/q/5XHoXCOU26)

插件适配器采用 [AGPL-3.0-or-later](COPYING)，保留 [LICENSE](LICENSE)。运行库、NVIDIA 组件和模型按各自条款使用。收费交付或支持不限制接收者复制、修改和再分发许可覆盖内容的权利。
