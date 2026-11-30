# PP-OCRv6 CPU Plugin

`win32_PaddleOCRv6_CPU` is the optional Umi-OCR host API 2.7 OCR plugin for a
fully local CPU path.  It uses `PaddleOCR(engine="onnxruntime", device="cpu")`
with ONNX Runtime `CPUExecutionProvider`; it does not bundle CUDA, cuDNN,
Paddle Inference, or a GPU fallback.

The released artifact must contain exactly these five local PaddlePaddle ONNX
models, each with its model card, Hugging Face metadata snapshot, revision, and
SHA-256 lock:

- `PP-LCNet_x1_0_doc_ori`
- `UVDoc`
- `PP-LCNet_x1_0_textline_ori`
- `PP-OCRv6_medium_det`
- `PP-OCRv6_medium_rec`

`Build-CpuPlugin.ps1` creates verified staging and, after the strict public gate,
can create a new archive with `-CreateArchive`. It copies the reviewed
vendor tree, model snapshots, MPL/LGPL source archives, and full license texts;
then it applies the offline PaddleX patch, records every final file hash, runs
the real adapter E2E test against the portable Umi-OCR host, and invokes the
artifact verifier. Placeholder manifests, auto-download clients, CUDA/NVIDIA
files, missing source forms, or an unsuccessful E2E make the build fail.

PaddleX retains `pypdfium2` as an OCR-core dependency.  The builder therefore
does not treat its `pdfium.dll` as a generic wheel payload: it requires the
exact pypdfium2 Windows wheel/source distribution, PyPI provenance snapshot,
PDFium `chromium/7947` release asset, release/commit snapshots, byte-for-byte
DLL comparison, and the complete embedded notice inventory in the source
mirror.  A changed pypdfium2/PDFium version is fail-closed until reviewed.

```powershell
pwsh -File .\Build-CpuPlugin.ps1 `
  -VendorRoot D:\approved\cpu-onnx-vendor `
  -ModelsRoot D:\approved\ppocrv6-onnx-models `
  -SourceAssetsRoot D:\approved\cpu-source-assets `
  -HostDataRoot D:\Umi-OCR\UmiOCR-data `
  -E2EInput D:\Umi-OCR\docs\images\Umi-OCR-截图页1.png `
  -RootRepo D:\Code\Python\Umi-OCR
```

The archive path is fail-closed: `-CreateArchive` runs the CPU verifier and
package audit before creating the public archive. GPU AGPL/NVIDIA, FFmpeg, and
document-model gates are not included in this CPU artifact and remain
independent release records.
