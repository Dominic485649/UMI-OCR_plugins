# PaddleVL：导入外部 llama.cpp 成品

从 3.1.6 开始，本项目不编译 llama.cpp。`Build-Plugin.ps1` 的 `-LlamaRuntimeBundle` 接收已审阅的外部运行与源码输入目录，`-LlamaManifestSha256` 钉住该目录内 `external-llama-input.json` 的**完整内容摘要**。输入不够完整时停止，不回退到旧自建包、`bin.rollback`、用户目录内的任意 EXE 或外部 HTTP 服务。

## 成品与来源

- `runtime/` 只含 `llama-server.exe`、同次编译的 llama.cpp/ggml/mtmd DLL、原许可证及 `runtime-manifest.json`（schema 2）。其中 `identity` 记录实际 commit、CUDA Toolkit 版本、已核对的架构和 CMake 构建选项；`files` 逐项记录 `path`、`size`、`sha256`。`externalDependencies` 是从实际 PE 普通和延迟导入得到的外部 DLL 文件名，按字典序，不重复、不含路径；这些文件**不入包**。
- `source/` 保留本次实际构建的 `CMakeCache.txt`、`build.ninja`、`original-build-result.json`、`build-provenance.json`、`provider-inspection.json`，以及同一 commit 的 `llama.cpp-<commit>-runtime-source.tar`。归档保留构建与多模态对应源码，不混入模型、链接或编译结果。`build-provenance.json` 需要把干净源码、原始成功构建结果、实际构建选项、源归档 SHA-256 和全体原生输出 SHA-256 绑定起来。不能仅凭现在的 Git HEAD 和 CMake 配置补写一个声称成功的原始构建结果。
- `external-llama-input.json` 使用 `format: umi-external-llama-input-v2`；`runtimeManifestSha256` 指向运行清单，`sourceFiles` 将每个来源路径映射到 `{size, sha256}`。审阅输入后才固定索引 SHA-256。
- `tools/inspect_external_llama.py` 只读检查候选 `build/bin`、PE 普通与延迟导入及 `ggml-cuda.dll` 的实际 cubin/PTX。交付的 `provider-inspection.json` 用不传 `--redist` 的观察结果；其中 `missingPrivateImports` 必须恰好匹配已声明的已知运行前置依赖。单独传 `--redist` 的检查只作诊断，既不替代该观察，也不决定分发载荷。

## 通过标准

同一外部编译运行时用于两个 PaddleVL 档位时，至少要保持普通档所需的 `sm75/80/86/89` 覆盖，并有实际 RTX 50 代码目标。普通 PTX 和专用的 `a/f` 目标不是一回事。源代码中含 PaddleOCR 多模态入口，也不等于运行已经验证。

导入器核验随包 PE 闭包和所有外部前置依赖的声明，在新候选中重查文件角色、SHA-256 和导入结果。不接受未知外部导入，也不搜索 `PATH` 补打包文件。运行不依赖外部项目或构建目录，但要求 Windows 已安装可加载的 x64 VC++ 与兼容的 NVIDIA CUDA 13 cuBLAS；只写入声明，不替用户安装。排除的是运行库二进制，仍保留原组件和工具链许可材料。Paddle 的私有依赖不受这一规则影响。

交付前须在不带这些库的候选目录中，用实际安装的前置库验证 `--mmproj`、回环、GPU offload 及归档重装，再核对对应源码和许可。导入器本身不授予公开发布权限。旧摘要和原始构建记录仅用于核对历史版本，不当作新版本通过。
