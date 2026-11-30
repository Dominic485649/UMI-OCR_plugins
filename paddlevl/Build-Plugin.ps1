[CmdletBinding()]
param(
    [string]$StagingRoot = "",
    [string]$OutputRoot = "",
    [string]$Python = "",
    [string]$VendorRoot = "",
    [ValidateSet("cu126", "cu129")][string]$GpuTier = "cu126",
    [string]$ReviewedSeedArchive = "",
    [long]$RepositoryAllocatedBytes = 0,
    [string]$PaddleOCRWheel = "",
    [string]$PaddleXWheel = "",
    [string]$RuntimeLock = "",
    [string]$GpuSupportProfile = "",
    [string]$RuntimeInheritanceProfile = "",
    [string]$DerivedOpenCvWheel = "",
    [string]$ModelScopeWheel = "",
    [string]$RuntimeSubsetProfile = "",
    [string]$DependencyToolsRoot = "",
    [string]$DependencyAuditRoot = "",
    [string]$LlamaRuntimeBundle = "",
    [string]$LlamaManifestSha256 = "",
    [ValidateSet("loose", "stored")][string]$RuntimeLayout = "loose",
    [ValidateSet("minimal", "complete")][string]$DistributionLayout = "minimal",
    [string]$MinimalRoot = "",
    [string]$DistributionRecord = "",
    [switch]$SkipTests,
    [switch]$SkipArchive,
    [switch]$LocalCandidate,
    [string]$SharedRuntimeHostStage = '',
    [switch]$WinMLCandidate,
    [string]$WinMLLegacyPluginRoot = '',
    [string]$WinMLLegacyLockSha256 = '',
    [string]$WinMLNativeCandidate = '',
    [string]$WinMLNativeCandidateSha256 = '',
    [string]$WinMLRuntimeArchive = ''
)

$ErrorActionPreference = "Stop"
$productVersion = (Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'VERSION')).Trim()
if ($productVersion -eq '3.2.0') {
    if (-not $LocalCandidate -or -not $StagingRoot -or -not $Python -or -not $WinMLRuntimeArchive -or
        -not $WinMLNativeCandidate -or $WinMLLegacyPluginRoot -or $WinMLLegacyLockSha256 -or $WinMLNativeCandidateSha256) {
        throw '3.2.0 只从同版 WinML 运行归档和 PP-OCR WinML 候选生成适配器，请指定 -LocalCandidate。旧 Paddle 构建入口已退役。'
    }
    & $Python -I -B -S -X utf8 (Join-Path $PSScriptRoot 'tools/build_winml_variant.py') `
        --output $StagingRoot --runtime-archive $WinMLRuntimeArchive `
        --winml $WinMLNativeCandidate --allocated $RepositoryAllocatedBytes
    if ($LASTEXITCODE -ne 0) { throw 'WinML 适配器封存失败。' }
    return
}
if ($WinMLCandidate) {
    if (-not $LocalCandidate -or -not $StagingRoot -or -not $Python -or -not $WinMLLegacyPluginRoot -or
        -not $WinMLLegacyLockSha256 -or -not $WinMLNativeCandidate -or -not $WinMLNativeCandidateSha256) {
        throw 'WinML 本地构建需明确指定暂存目录、宿主 Python、已核验的旧闭包和 WinML 原生候选摘要。'
    }
    & $Python -I -B -S -X utf8 (Join-Path $PSScriptRoot 'tools/build_winml_variant.py') `
        --output $StagingRoot --legacy $WinMLLegacyPluginRoot --legacy-sha256 $WinMLLegacyLockSha256 `
        --winml $WinMLNativeCandidate --winml-sha256 $WinMLNativeCandidateSha256 --allocated $RepositoryAllocatedBytes
    if ($LASTEXITCODE -ne 0) { throw 'WinML 适配器/运行包投影失败。保留失败证据，不能安装。' }
    return
}
if ($SharedRuntimeHostStage -and ($DistributionLayout -ne 'minimal' -or (-not $LocalCandidate -and -not $SkipArchive))) {
    throw '共享运行时目前仅支持本地最简候选，不能绕过正式分发门禁。'
}
$RepoRoot = (Resolve-Path $PSScriptRoot).Path
$BuildRoot = [IO.Path]::GetFullPath((Join-Path $RepoRoot "build"))
if (-not $LlamaRuntimeBundle) {
    throw "LlamaRuntimeBundle is required. Provide the reviewed local llama.cpp runtime bundle; no external-server fallback or download is allowed."
}
$LlamaRuntimeBundle = [IO.Path]::GetFullPath($LlamaRuntimeBundle)
$llamaExternal = Test-Path -LiteralPath (Join-Path $LlamaRuntimeBundle 'external-llama-input.json') -PathType Leaf
$llamaIndexName = if ($llamaExternal) { 'external-llama-input.json' } else { 'runtime-manifest.json' }
$llamaIndex = Join-Path $LlamaRuntimeBundle $llamaIndexName
if (-not (Test-Path -LiteralPath $llamaIndex -PathType Leaf)) {
    throw "Bundled llama.cpp runtime manifest is missing: $LlamaRuntimeBundle"
}
if ($LlamaManifestSha256 -notmatch '^[0-9a-fA-F]{64}$') { throw "LlamaManifestSha256 is required: explicitly review the full input manifest SHA-256, not a publisher signature." }
$LlamaManifestSha256 = $LlamaManifestSha256.ToLowerInvariant()
if ((Get-FileHash -LiteralPath $llamaIndex -Algorithm SHA256).Hash.ToLowerInvariant() -ne $LlamaManifestSha256) { throw "Reviewed full llama manifest SHA-256 mismatch." }
$llamaBundleTool = Join-Path $RepoRoot "tools\bundle_llama_runtime.py"
if (-not (Test-Path -LiteralPath $llamaBundleTool -PathType Leaf)) {
    throw "llama.cpp bundle validator is missing: $llamaBundleTool"
}
$HostRepoRoot = [IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $RepoRoot) "Umi-OCR"))
$LicenseRoot = Join-Path $HostRepoRoot "LICENSES"
$LicenseFiles = @(
    "THIRD_PARTY_NOTICES.md", "THIRD_PARTY_COMPONENTS.md",
    "LGPL-2.1.txt", "LGPL-3.0.txt", "GPL-3.0.txt", "PyMuPDF-AGPL-3.0.txt"
)
$PluginLicenseFiles = @("VL_EXTRA_THIRD_PARTY_NOTICES.md")
$pluginName = 'win32_PaddleOCRVL_1_6'
$Version = (Get-Content -Raw -LiteralPath (Join-Path $RepoRoot 'VERSION')).Trim()
$manifest = Get-Content -Raw -LiteralPath (Join-Path $RepoRoot "$pluginName/umi-plugin.json") | ConvertFrom-Json
if ($Version -cnotmatch '^\d+\.\d+\.\d+$' -or $manifest.id -cne $pluginName -or $manifest.version -cne $Version) {
    throw 'PaddleVL 的 VERSION 与 umi-plugin.json 必须声明相同的独立发行版本。'
}
if ([version]$Version -ge [version]'3.1.6' -and -not $llamaExternal) {
    throw 'PaddleVL 3.1.6 及以后仅导入已审的外部 llama 成品和对应源码，不可回退到旧自建包或 bin.rollback。'
}
if ($llamaExternal -and -not ($LocalCandidate -or $SkipArchive)) {
    throw '外部 llama 目前只能生成本地候选，不能把导入验证当作公开发布批准。'
}
if (-not $StagingRoot) { $StagingRoot = Join-Path $BuildRoot "staging\structured-document-plugin" }
if (-not $OutputRoot) { $OutputRoot = Join-Path $RepoRoot "release" }
$StagingRoot = [IO.Path]::GetFullPath($StagingRoot)
$OutputRoot = [IO.Path]::GetFullPath($OutputRoot)
$GpuTier = $GpuTier.ToLowerInvariant()
$ReuseReviewedSeed = $GpuTier -eq 'cu126'
$RuntimeCudaVersion = if ($ReuseReviewedSeed) { '12.6' } else { '12.9' }
$RuntimeArchiveLabel = if ($ReuseReviewedSeed) { 'PaddleVL' } else { 'PaddleVL_RTX50' }
if ($ReuseReviewedSeed) {
    if ($VendorRoot -or ($PSBoundParameters.ContainsKey('RuntimeLayout') -and $RuntimeLayout -ne 'stored')) {
        throw '普通档从同组件核验归档继承精简依赖，不接受混用松散 vendor 或重新聚合。'
    }
    if (-not $ReviewedSeedArchive -or $RepositoryAllocatedBytes -le 0) { throw '普通档需要 -ReviewedSeedArchive 与实测 -RepositoryAllocatedBytes。' }
    $ReviewedSeedArchive = [IO.Path]::GetFullPath($ReviewedSeedArchive)
    $RuntimeLayout = 'stored'
} else {
    if ($ReviewedSeedArchive -or -not $VendorRoot) { throw 'RTX 50 档需要独立的 cu129 VendorRoot；不允许普通档种子。' }
    $VendorRoot = [IO.Path]::GetFullPath($VendorRoot)
    if (-not (Test-Path -LiteralPath $VendorRoot -PathType Container)) { throw "VendorRoot does not exist: $VendorRoot" }
}
function Resolve-GpuLock([string]$Supplied, [string]$Expected) {
    $Expected = [IO.Path]::GetFullPath($Expected)
    if (($Supplied -and [IO.Path]::GetFullPath($Supplied) -ne $Expected) -or -not (Test-Path -LiteralPath $Expected -PathType Leaf)) {
        throw "GpuTier $GpuTier 必须使用随对应源码导出的固定锁：$Expected"
    }
    $node = Get-Item -Force -LiteralPath $Expected
    while ($null -ne $node) {
        if ($node.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "GPU 锁及其祖先不允许链接：$($node.FullName)" }
        $node = if ($node -is [IO.FileInfo]) { $node.Directory } else { $node.Parent }
    }
    return $Expected
}
$RuntimeLock = Resolve-GpuLock $RuntimeLock (Join-Path $HostRepoRoot "build/requirements-gpu-plugin-windows-$GpuTier.lock")
$GpuSourcesLock = Resolve-GpuLock '' (Join-Path $HostRepoRoot "build/sources-windows-$GpuTier.lock.json")
$GpuSupportProfile = Resolve-GpuLock $GpuSupportProfile (Join-Path $HostRepoRoot "build/cuda-support-$GpuTier.lock.json")
$inheritanceName = if ($ReuseReviewedSeed) { 'runtime-seed-windows-cu126.lock.json' } else { 'runtime_inheritance_vl_cu129.lock.json' }
$inheritanceRoot = if ($ReuseReviewedSeed) { Join-Path $HostRepoRoot 'build' } else { Join-Path $RepoRoot 'tools' }
$RuntimeInheritanceProfile = Resolve-GpuLock $RuntimeInheritanceProfile (Join-Path $inheritanceRoot $inheritanceName)
$support = Get-Content -Raw -LiteralPath $GpuSupportProfile | ConvertFrom-Json
$gpuSource = Get-Content -Raw -LiteralPath $GpuSourcesLock | ConvertFrom-Json
$lockedCuda = if ($gpuSource.gpuRuntime.cuda) { [string]$gpuSource.gpuRuntime.cuda } else { '12.6' }
if ($lockedCuda -cne $RuntimeCudaVersion -or $support.cuda_version -cne $RuntimeCudaVersion -or
    $support.wheel_sha256 -cnotmatch '^[0-9a-f]{64}$' -or
    -not (Get-Content -Raw -LiteralPath $RuntimeLock).Contains("sha256:$($support.wheel_sha256)")) {
    throw 'PaddleVL 的 GPU 支持、来源与依赖锁没有绑定同一 CUDA 档。'
}
if (-not (Test-Path -LiteralPath $LicenseRoot -PathType Container)) {
    throw "LicenseRoot does not exist: $LicenseRoot"
}

# The GPU OCR closure is intentionally stripped of the optional PaddleOCR-VL
# API.  The document plugin restores the exact PaddleOCR 3.7.0 wheel files
# needed by PaddleOCRVL, keeping this package independent while preserving the
# hash-pinned third-party closure.
$PaddleOCRWheelSha256 = "c0f0a81ad4112727f30c6fcf986ac0ef6a120d31ee0991a01fae0357ee32d338"
$PaddleXWheelSha256 = "f1678bf650bbaccfd8f0d4e49d0ae631b4685c829fdae6e802ccd90d4fcb9a7f"
if (-not $PaddleOCRWheel) {
    $PaddleOCRWheel = Join-Path $BuildRoot "paddleocr-wheel-inspect\paddleocr-3.7.0-py3-none-any.whl"
}
if (-not $PaddleXWheel) {
    $PaddleXWheel = Join-Path $BuildRoot "cpu-onnx-wheels-20260808\paddlex-3.7.2-py3-none-any.whl"
}
$PaddleOCRWheel = [IO.Path]::GetFullPath($PaddleOCRWheel)
$PaddleXWheel = [IO.Path]::GetFullPath($PaddleXWheel)
if (-not (Test-Path -LiteralPath $PaddleOCRWheel -PathType Leaf)) {
    throw "PaddleOCR 3.7.0 wheel is required to restore PaddleOCRVL: $PaddleOCRWheel"
}
if (-not (Test-Path -LiteralPath $PaddleXWheel -PathType Leaf)) {
    throw "PaddleX 3.7.2 wheel is required to restore PaddleOCRVL: $PaddleXWheel"
}
$actualPaddleOCRWheelSha256 = (Get-FileHash -LiteralPath $PaddleOCRWheel -Algorithm SHA256).Hash.ToLower()
$actualPaddleXWheelSha256 = (Get-FileHash -LiteralPath $PaddleXWheel -Algorithm SHA256).Hash.ToLower()
if ($actualPaddleOCRWheelSha256 -ne $PaddleOCRWheelSha256) {
    throw "PaddleOCR wheel SHA-256 mismatch: expected $PaddleOCRWheelSha256, got $actualPaddleOCRWheelSha256"
}
if ($actualPaddleXWheelSha256 -ne $PaddleXWheelSha256) {
    throw "PaddleX wheel SHA-256 mismatch: expected $PaddleXWheelSha256, got $actualPaddleXWheelSha256"
}

if (-not $StagingRoot.StartsWith($BuildRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw "StagingRoot must stay inside this plugin project's build/: $StagingRoot"
}
if (Test-Path -LiteralPath $StagingRoot) {
    throw "Use a new staging directory; existing builds are never deleted: $StagingRoot"
}
$WheelInputsRoot = "${StagingRoot}-wheel-inputs"
if (Test-Path -LiteralPath $WheelInputsRoot) {
    throw "Use a new wheel extraction directory; existing inputs are never deleted: $WheelInputsRoot"
}
$pluginRoot = Join-Path $StagingRoot "UmiOCR-data\\plugins\\$pluginName"
$sourceRoot = Join-Path $StagingRoot "source"
if (-not $SkipArchive -and $DistributionLayout -ne 'minimal') { throw 'PaddleVL 新运行归档必须使用源码与运行载荷分离的最简布局。' }
New-Item -ItemType Directory -Force -Path $StagingRoot,$OutputRoot | Out-Null
$sourceFiles = @(
    "Build-Plugin.ps1", "Resolve-Lock.ps1", "README.md", "RELEASE_NOTES.md",
    "LICENSE", "COPYING", "NOTICE.md", "VERSION", "requirements.in",
    "requirements.lock", "requirements-vendor.lock", "requirements-vl-extra.lock", "tests\test_plugin.py", "tests\test_vl_table_closure.py",
    "tools\report_to_lock.py", "tools\patch_paddlex_vl_3_7_2.py", "tools\project_vl_dependencies.py", "tools\runtime_subsets_vl.json", "tests\test_project_vl_dependencies.py", "tools\bundle_llama_runtime.py", "tools\project_llama_source_delivery.py", "tests\test_project_llama_source_delivery.py", "tests\test_bundle_llama_runtime.py", "tests\test_model_settings_vl.py", "tests\test_cuda_runtime_check.py", "tests\test_inherited_vl_runtime.py", "SOURCE-CODE.md"
)
if ($llamaExternal) {
    $sourceFiles += @('tools/import_external_llama.py', 'tools/inspect_external_llama.py', 'tests/test_external_llama_import.py', 'EXTERNAL_LLAMA_INPUT.md')
} else {
    # 历史版本的原始配方只用于复现，不进入外部成品的新源码交付。
    $sourceFiles += @('tools/build_trimmed_llama.ps1', 'tools/bundle_trimmed_llama.py')
}
foreach ($relative in $sourceFiles) {
    $source = Join-Path $RepoRoot $relative
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { continue }
    $target = Join-Path $sourceRoot $relative
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
    Copy-Item -Force -LiteralPath $source -Destination $target
}
Copy-Item -Recurse -Force -LiteralPath (Join-Path $RepoRoot $pluginName) -Destination $pluginRoot
$sourcePluginRoot = Join-Path $sourceRoot $pluginName
New-Item -ItemType Directory -Force -Path $sourcePluginRoot | Out-Null
# tracked files may already have created source/<pluginName>; merge its contents
# instead of Copy-Item nesting a second source/<pluginName>/<pluginName> level.
Copy-Item -Recurse -Force -Path (Join-Path $RepoRoot "$pluginName\*") -Destination $sourcePluginRoot
$vendorLock = Join-Path $RepoRoot "requirements-vendor.lock"
$vlExtraLock = Join-Path $RepoRoot "requirements-vl-extra.lock"
$pipBootstrap = Join-Path $HostRepoRoot "build\cache\pip-bootstrap"
$pipRunner = Join-Path $HostRepoRoot "build\tools\run_pip.py"
$hostPython = Join-Path $HostRepoRoot "build\staging\Umi-OCR_Windows_x64\UmiOCR-data\runtime\python.exe"
$vendorPython = if ($Python) {
    $Python
} elseif (Test-Path -LiteralPath $hostPython -PathType Leaf) {
    # The plugin worker inherits this portable interpreter at runtime.  Using
    # it for wheel installation keeps native extensions on the same CPython
    # ABI instead of silently selecting the developer machine's Python.
    $hostPython
} else {
    (Get-Command python.exe -ErrorAction Stop).Source
}
$vendorPython = [IO.Path]::GetFullPath($vendorPython)
if (-not (Test-Path -LiteralPath $vendorPython -PathType Leaf)) {
    throw "Python interpreter does not exist: $vendorPython"
}
$pythonVersion = (& $vendorPython -I -S -c "import sys; print('%d.%d' % sys.version_info[:2])").Trim()
if ($LASTEXITCODE -ne 0 -or $pythonVersion -notmatch '^3\.\d+$') {
    throw "Unable to determine the selected Python interpreter version: $vendorPython"
}
$expectedAbi = $pythonVersion.Replace('.', '')
if ($ReuseReviewedSeed -and $expectedAbi -ne '313') { throw '普通档精简种子只绑定 CPython 3.13 Windows x64。' }
$abiTags = @(
    if (-not $ReuseReviewedSeed) {
        Get-ChildItem -Recurse -File -LiteralPath $VendorRoot -Filter "*.pyd" -ErrorAction SilentlyContinue |
            ForEach-Object {
                if ($_.Name -match 'cp(?<abi>\d{2,3})-win_amd64\.pyd$') { $Matches.abi }
            } | Sort-Object -Unique
    }
)
if ($abiTags.Count -and $abiTags -notcontains $expectedAbi) {
    throw "VendorRoot contains CPython ABI cp$($abiTags -join ', cp'), but selected Python is $pythonVersion. Provide a matching -Python interpreter and vendor closure."
}
Write-Host "Using Python $pythonVersion for PaddleOCR-VL vendor installation."
# Keep every subsequent patch and regression step on the same interpreter;
# otherwise an empty -Python parameter would silently switch back to the
# developer machine's Python after the vendor install.
$Python = $vendorPython
$llamaBundleTool = Join-Path $sourceRoot "tools/bundle_llama_runtime.py"
$llamaSourceProjector = Join-Path $sourceRoot "tools/project_llama_source_delivery.py"
$llamaSourceRoot = Join-Path $sourceRoot "llama-runtime-source"
$llamaRuntimeTarget = Join-Path $pluginRoot "resources\llama.cpp"
if ($llamaExternal) {
    $llamaImporter = Join-Path $sourceRoot 'tools/import_external_llama.py'
    $llamaImportArgs = @('--input', $LlamaRuntimeBundle, '--project', $RepoRoot, '--stage', $StagingRoot,
        '--index-sha256', $LlamaManifestSha256)
    & $vendorPython -I -B -S -X utf8 $llamaImporter @llamaImportArgs
    if ($LASTEXITCODE -ne 0) { throw '已审外部 llama 成品或源码绑定不合格。' }
} else {
    & $vendorPython -I -S $llamaBundleTool --bundle $LlamaRuntimeBundle --copy-to $llamaRuntimeTarget
    if ($LASTEXITCODE -ne 0) { throw "Bundled llama.cpp manifest/hash/dependency closure verification failed." }
}
$llamaManifestHash = (Get-FileHash -LiteralPath (Join-Path $llamaRuntimeTarget "runtime-manifest.json") -Algorithm SHA256).Hash.ToLowerInvariant()
$vendorTarget = Join-Path $pluginRoot "vendor"
# Restore both loose and Stored-ZIP seed members. Derived inputs are explicit;
# never silently fall back to a full OpenCV wheel or host runtime dependencies.
if (-not $ReuseReviewedSeed -and -not $DerivedOpenCvWheel) { throw "DerivedOpenCvWheel is required; use the SHA-pinned OpenCV core/imgproc/imgcodecs wheel." }
if (-not $ReuseReviewedSeed -and -not $ModelScopeWheel) { throw "ModelScopeWheel is required; use the SHA-pinned download-only derived wheel." }
if (-not $RuntimeSubsetProfile) { $RuntimeSubsetProfile = Join-Path $RepoRoot "tools/runtime_subsets_vl.json" }
if (-not $DependencyToolsRoot) { $DependencyToolsRoot = Join-Path $HostRepoRoot "build/tools" }
if (-not $DependencyAuditRoot) { $DependencyAuditRoot = Join-Path $BuildRoot "audit/dependency-vl-$([guid]::NewGuid().ToString('N'))" }
$DependencyAuditRoot = [IO.Path]::GetFullPath($DependencyAuditRoot)
if (-not $DependencyAuditRoot.StartsWith((Join-Path $BuildRoot "audit") + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw "DependencyAuditRoot must stay inside plugin build/audit." }
if (Test-Path -LiteralPath $DependencyAuditRoot) { throw "Use a fresh dependency audit directory: $DependencyAuditRoot" }
New-Item -ItemType Directory -Path $DependencyAuditRoot | Out-Null
$subsetProfile = Get-Content -Raw -LiteralPath $RuntimeSubsetProfile | ConvertFrom-Json
$dependencySnapshot = Join-Path $sourceRoot "host-dependency-tools"
New-Item -ItemType Directory -Path $dependencySnapshot | Out-Null
foreach ($entry in $subsetProfile.buildTools.PSObject.Properties) {
    $tool = Join-Path $DependencyToolsRoot $entry.Name
    if ((Get-FileHash -LiteralPath $tool -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.Value) { throw "VL dependency build helper SHA mismatch: $($entry.Name)" }
    Copy-Item -LiteralPath $tool -Destination $dependencySnapshot
}
foreach ($name in @("COPYING", "LICENSE")) { Copy-Item -LiteralPath (Join-Path $HostRepoRoot $name) -Destination $dependencySnapshot }
Copy-Item -LiteralPath $RuntimeSubsetProfile -Destination (Join-Path $sourceRoot "tools/runtime_subsets_vl.json") -Force
$gpuSupportSource = Join-Path $sourceRoot 'tools/cuda-support-input.lock.json'
Copy-Item -LiteralPath $GpuSupportProfile -Destination $gpuSupportSource
$inheritanceSource = Join-Path $sourceRoot "tools/$inheritanceName"
Copy-Item -LiteralPath $RuntimeInheritanceProfile -Destination $inheritanceSource
$gpuInputs = Join-Path $sourceRoot 'tools/gpu-inputs'
New-Item -ItemType Directory -Path $gpuInputs | Out-Null
Copy-Item -LiteralPath $RuntimeLock,$GpuSourcesLock -Destination $gpuInputs
$supportBinder = Join-Path $dependencySnapshot 'freeze_gpu_runtime.py'
Copy-Item -LiteralPath (Join-Path $DependencyToolsRoot 'freeze_gpu_runtime.py') -Destination $supportBinder
$RuntimeSubsetProfile = Join-Path $sourceRoot "tools/runtime_subsets_vl.json"
# 使用源码快照中的工具；普通档只继承已裁切的最终 vendor，不再重放补丁。
$dependencyProjector = Join-Path $sourceRoot "tools/project_vl_dependencies.py"
$dependencySeedReceipt = Join-Path $DependencyAuditRoot "seed-projection.json"
if ($ReuseReviewedSeed) {
    $seedTool = Join-Path $dependencySnapshot 'reviewed_gpu_seed.py'
    Copy-Item -LiteralPath (Join-Path $DependencyToolsRoot 'reviewed_gpu_seed.py') -Destination $seedTool
    & $vendorPython -I -B -S -X utf8 $seedTool --component vl --archive $ReviewedSeedArchive --destination $pluginRoot `
        --project $RepoRoot --lock $inheritanceSource --requirements (Join-Path $gpuInputs (Split-Path -Leaf $RuntimeLock)) `
        --sources (Join-Path $gpuInputs (Split-Path -Leaf $GpuSourcesLock)) --allocated-bytes $RepositoryAllocatedBytes `
        --report $dependencySeedReceipt
    if ($LASTEXITCODE -ne 0) { throw 'PaddleVL 普通档精简依赖种子核对失败。' }
} else {
    & $vendorPython -I -B -S $dependencyProjector seed --source (Split-Path -Parent $VendorRoot) --destination $vendorTarget --project-root $RepoRoot --profile $RuntimeSubsetProfile --helpers $dependencySnapshot --opencv-wheel $DerivedOpenCvWheel --modelscope-wheel $ModelScopeWheel --receipt $dependencySeedReceipt
    if ($LASTEXITCODE -ne 0) { throw "PaddleVL private dependency/OpenCV projection failed." }
}
& $vendorPython -I -B -S $supportBinder $pluginRoot --support-profile $gpuSupportSource --support-only
if ($LASTEXITCODE -ne 0) { throw 'PaddleVL GPU 核心与支持记录绑定失败。' }
Copy-Item -LiteralPath (Join-Path $pluginRoot 'cuda-support.json') -Destination (Join-Path $sourcePluginRoot 'cuda-support.json')
# cu126 的客户端、PaddleOCR/PaddleX 和科学库均由同组件精简种子提供。
if (-not $ReuseReviewedSeed) {
if (-not (Test-Path -LiteralPath $vendorLock -PathType Leaf) -or
    -not (Test-Path -LiteralPath $vlExtraLock -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $pipBootstrap "pip\__init__.py") -PathType Leaf) -or
    -not (Test-Path -LiteralPath $pipRunner -PathType Leaf)) {
    throw "PaddleOCR-VL vendor lock bootstrap is incomplete."
}
# 精确继承锁保留 pip 安装生成的原始 RECORD。Distro 的开发入口虽不分发，
# 其 ZIP 时间戳仍影响 RECORD 摘要；只对这次固定客户端依赖安装稳定该时间戳。
$previousSourceDateEpoch = [Environment]::GetEnvironmentVariable('SOURCE_DATE_EPOCH', 'Process')
try {
    $env:SOURCE_DATE_EPOCH = '1794963600'  # 2026-11-18 01:00 UTC：审定入口的 ZIP 时间戳。
    & $vendorPython -I -S $pipRunner $pipBootstrap install --require-hashes --no-deps --no-compile --target $vendorTarget -r $vendorLock
    if ($LASTEXITCODE -ne 0) { throw "PaddleOCR-VL client dependency installation failed." }
}
finally {
    [Environment]::SetEnvironmentVariable('SOURCE_DATE_EPOCH', $previousSourceDateEpoch, 'Process')
}
& $vendorPython -I -S $pipRunner $pipBootstrap install --require-hashes --no-deps --no-compile --target $vendorTarget -r $vlExtraLock
if ($LASTEXITCODE -ne 0) { throw "PaddleOCR-VL title/table restructuring dependency installation failed." }
# 官方跨页表格合并会延迟导入 bs4；构建时验证闭包，而非等整篇文档才失败。
& $vendorPython -I -B -S -c "import sys; sys.path.insert(0,sys.argv[1]); from bs4 import BeautifulSoup; import soupsieve; table=BeautifulSoup('<table><tr><td>closure</td></tr></table>','html.parser'); assert table.select_one('td').get_text() == 'closure'; print('HTML table dependency closure verified')" $vendorTarget
if ($LASTEXITCODE -ne 0) { throw "PaddleOCR-VL cross-page HTML dependency closure failed." }

$wheelExtract = Join-Path $WheelInputsRoot "paddleocr-wheel"
New-Item -ItemType Directory -Force -Path $wheelExtract | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
[IO.Compression.ZipFile]::ExtractToDirectory($PaddleOCRWheel, $wheelExtract)
$wheelPaddleOCR = Join-Path $wheelExtract "paddleocr"
if (-not (Test-Path -LiteralPath $wheelPaddleOCR -PathType Container)) {
    throw "PaddleOCR wheel has no paddleocr package: $PaddleOCRWheel"
}
$paddleOCRVLFiles = @(
    "__init__.py",
    "_pipelines\__init__.py",
    "_pipelines\paddleocr_vl.py",
    "_api_client\__init__.py",
    "_api_client\_async_http.py",
    "_api_client\_async_poller.py",
    "_api_client\_core.py",
    "_api_client\_http.py",
    "_api_client\_naming.py",
    "_api_client\_poller.py",
    "_api_client\_resources.py",
    "_api_client\async_client.py",
    "_api_client\cli.py",
    "_api_client\client.py",
    "_api_client\errors.py",
    "_api_client\models.py",
    "_api_client\results.py"
)
foreach ($relative in $paddleOCRVLFiles) {
    $source = Join-Path $wheelPaddleOCR $relative
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
        throw "PaddleOCRVL wheel file is missing: $relative"
    }
    $target = Join-Path $vendorTarget (Join-Path "paddleocr" $relative)
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
    Copy-Item -Force -LiteralPath $source -Destination $target
}

$paddlexExtract = Join-Path $WheelInputsRoot "paddlex-wheel"
New-Item -ItemType Directory -Force -Path $paddlexExtract | Out-Null
[IO.Compression.ZipFile]::ExtractToDirectory($PaddleXWheel, $paddlexExtract)
$wheelPaddleX = Join-Path $paddlexExtract "paddlex"
if (-not (Test-Path -LiteralPath $wheelPaddleX -PathType Container)) {
    throw "PaddleX wheel has no paddlex package: $PaddleXWheel"
}
$existingPaddleX = Join-Path $vendorTarget "paddlex"
if (Test-Path -LiteralPath $existingPaddleX) {
    Remove-Item -Recurse -Force -LiteralPath $existingPaddleX
}
Copy-Item -Recurse -Force -LiteralPath $wheelPaddleX -Destination $existingPaddleX
$bundledLayoutConfigs = Get-ChildItem -Recurse -File -LiteralPath $existingPaddleX |
    Where-Object { $_.Name -like "PP-DocLayoutV3*" }
foreach ($file in $bundledLayoutConfigs) {
    Remove-Item -Force -LiteralPath $file.FullName
}
$patchPaddleX = Join-Path $HostRepoRoot "build\tools\patch_paddlex_3_7_2.py"
if (Test-Path -LiteralPath $patchPaddleX -PathType Leaf) {
    $patchPython = if ($Python) { $Python } else { (Get-Command python.exe -ErrorAction Stop).Source }
    & $patchPython -I -S $patchPaddleX $vendorTarget
    if ($LASTEXITCODE -ne 0) { throw "PaddleX compatibility patch failed after VL restore." }
}
$patchPaddleXVL = Join-Path $RepoRoot "tools\patch_paddlex_vl_3_7_2.py"
& $vendorPython -I -S $patchPaddleXVL $vendorTarget
if ($LASTEXITCODE -ne 0) { throw "PaddleX VL dependency-scope patch failed." }
# Only this newly owned candidate is modified; full original inputs stay intact.
$dependencyScienceReceipt = Join-Path $DependencyAuditRoot "science-projection.json"
& $vendorPython -I -B -S $dependencyProjector science --destination $vendorTarget --project-root $RepoRoot --profile $RuntimeSubsetProfile --helpers $dependencySnapshot --receipt $dependencyScienceReceipt --ownership-receipt $dependencySeedReceipt
if ($LASTEXITCODE -ne 0) { throw "PaddleVL scientific dependency physical projection failed." }
}
# 历史成品才需要拆开原全量输入；新外部成品已按不同根校验运行和源码。
if (-not $llamaExternal) {
    & $vendorPython -I -B -S $llamaBundleTool --validate $llamaRuntimeTarget
    if ($LASTEXITCODE -ne 0) { throw "Complete llama input validation before source split failed." }
    & $vendorPython -I -B -S $llamaSourceProjector split --runtime-root $llamaRuntimeTarget --source-root $llamaSourceRoot --project-root $RepoRoot --original-manifest-sha256 $LlamaManifestSha256 --ownership-receipt $dependencySeedReceipt --receipt (Join-Path $DependencyAuditRoot "llama-source-projection.json")
    if ($LASTEXITCODE -ne 0) { throw "Exact llama source externalization failed." }
}
$llamaManifestHash = (Get-FileHash -LiteralPath (Join-Path $llamaRuntimeTarget "runtime-manifest.json") -Algorithm SHA256).Hash.ToLowerInvariant()
$paddleXVLPath = Join-Path $vendorTarget "paddlex\inference\pipelines\paddleocr_vl\pipeline.py"
$paddleXVLHash = (Get-FileHash -LiteralPath $paddleXVLPath -Algorithm SHA256).Hash.ToLower()
& $vendorPython -I -B -S (Join-Path $RepoRoot "tests/test_vl_table_closure.py") $vendorTarget
if ($LASTEXITCODE -ne 0) { throw "PaddleX cross-page table merge dependency verification failed." }
# 小文件聚合本身不裁头文件、类型或源码；最终逐文件边界由独立精确继承锁约束，
# 不按目录名或后缀泛化裁切。下列具名模型配置仍属于原有独立运行闭包。
if (-not $ReuseReviewedSeed) {
    foreach ($pattern in @("*PP-OCRv2*", "*PP-OCRv3*", "*PP-OCRv4*", "*PP-OCRv5*", "*PP-OCRv6_small*", "*PP-OCRv6_tiny*", "PP-DocLayoutV3*")) {
        Get-ChildItem -Recurse -Force -LiteralPath $vendorTarget -Filter $pattern -ErrorAction SilentlyContinue |
            Remove-Item -Force
    }
    # 使用本次实际复制的 helper 和精确锁；不按 tests/include/src 目录名推定无用。
    & $vendorPython -I -B -S (Join-Path $dependencySnapshot 'project_inherited_runtime.py') `
        --vendor $vendorTarget --profile $inheritanceSource --ownership-receipt $dependencySeedReceipt `
        --project-root $RepoRoot --work (Join-Path $DependencyAuditRoot 'exact-inheritance') --component vl
    if ($LASTEXITCODE -ne 0) { throw 'VL 精简终态逐文件边界验证失败。' }
}
Copy-Item -Force -LiteralPath $RuntimeLock -Destination (Join-Path $pluginRoot "runtime-requirements.lock")
Copy-Item -Force -LiteralPath $vlExtraLock -Destination (Join-Path $pluginRoot "runtime-vl-extra.lock")
foreach ($name in @("COPYING", "LICENSE", "NOTICE.md")) {
    Copy-Item -Force -LiteralPath (Join-Path $RepoRoot $name) -Destination $StagingRoot
}
New-Item -ItemType Directory -Force -Path (Join-Path $StagingRoot "LICENSES"), (Join-Path $sourceRoot "LICENSES") | Out-Null
foreach ($name in $LicenseFiles) {
    Copy-Item -Force -LiteralPath (Join-Path $LicenseRoot $name) -Destination (Join-Path $StagingRoot "LICENSES")
    Copy-Item -Force -LiteralPath (Join-Path $LicenseRoot $name) -Destination (Join-Path $sourceRoot "LICENSES")
}
foreach ($name in $PluginLicenseFiles) {
    $source = Join-Path $RepoRoot $name
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw "Plugin license notice is missing: $name" }
    Copy-Item -Force -LiteralPath $source -Destination (Join-Path $StagingRoot "LICENSES")
    Copy-Item -Force -LiteralPath $source -Destination (Join-Path $sourceRoot "LICENSES")
}

$commit = (& git -C $RepoRoot rev-parse HEAD).Trim()
$sourceWorktreeDirty = [bool](& git -C $RepoRoot status --porcelain=v1)
# 未打发行标签的本地候选允许 pending；Stop 下 native 无输出可为 Null，必须先判空。
$tag = & git -C $RepoRoot describe --tags --exact-match HEAD 2>$null
if ($null -ne $tag) { $tag = $tag.Trim() }
if (-not $tag) { $tag = "v$Version (local tag pending at build time)" }
$lockHash = (Get-FileHash -LiteralPath $RuntimeLock -Algorithm SHA256).Hash.ToLower()
$llamaInputLabel = if ($llamaExternal) { '外部 llama.cpp 输入索引' } else { '历史 llama.cpp 完整输入清单' }
$llamaPrerequisites = if ($llamaExternal) { 'llama.cpp 不附带 VC++ 或 cuBLAS；这些运行库由系统另行提供。' } else { '' }
@"
# PaddleOCR-VL $Version local-candidate source notice

This archive retains the minimal corresponding plugin source under source/;
it does not contain GGUF, mmproj, or PP-DocLayoutV3 weights.
Only the fixed llama.cpp native runtime and original licenses are included in
``$pluginName/resources/llama.cpp/`` inside the installable plugin. Exact reviewed source, provenance, and the input binding are preserved under ``source/llama-runtime-source/`` in the independent corresponding source.
$llamaPrerequisites

- Plugin repository commit: $commit
- Uncommitted source changes included: $sourceWorktreeDirty. The commit alone is not the artifact identity; retained source files and runtime hashes bind this local candidate.
- Local tag: $tag
- Upstream/reference repository: https://github.com/Dominic485649/Umi-OCR-Plugin
- Public source URL: **PENDING** (no user-owned $Version remote is published)
- Build entry: Build-Plugin.ps1 -LocalCandidate
- Runtime lock SHA-256: $lockHash
- ${llamaInputLabel} SHA-256: $LlamaManifestSha256
- 随包 llama.cpp 运行清单 SHA-256: $llamaManifestHash
- No publisher signature was supplied or verified; these are explicit input and per-file integrity hashes.
- llama.cpp exact source, original full manifest, build inputs/results, actual producer and explicit adaptation (when applicable):
  ``source/llama-runtime-source/`` in corresponding source; copyright/license originals remain under runtime ``resources/llama.cpp/LICENSES/``.
- VL extra lock SHA-256: $((Get-FileHash -LiteralPath $vlExtraLock -Algorithm SHA256).Hash.ToLower())
- Private runtime subset profile SHA-256: $((Get-FileHash -LiteralPath $RuntimeSubsetProfile -Algorithm SHA256).Hash.ToLower()). Upstream requirements locks record original inputs, not the derived runtime identity.
- OpenCV derived wheel: $($subsetProfile.opencv.version), SHA-256 $($subsetProfile.opencv.sha256); not the full official contrib API.
- ModelScope derived download client: $($subsetProfile.modelscope.version), SHA-256 $($subsetProfile.modelscope.sha256); download parameters/cache/error compatibility retained, no model framework/training/upload/CLI surface.
- SciPy/scikit-learn private runtime versions: $($subsetProfile.scientific.version -join ', '); local METADATA/RECORD and UMI_RUNTIME_SUBSET.json identify the actual partial payload. KMeans and StandardScaler roots are retained; unrelated scientific APIs are not a plugin contract.
- Immutable build helper snapshots and licenses: source/host-dependency-tools. Complete input/output/deletion/patch receipts are external at $DependencyAuditRoot; no source seed is modified.
- PaddleOCR 3.7.0 wheel: https://pypi.org/project/paddleocr/3.7.0/
  (SHA-256: $PaddleOCRWheelSha256); restored PaddleOCRVL files come from this
  exact wheel.
- PaddleX 3.7.2 wheel: https://pypi.org/project/paddlex/3.7.2/
  (SHA-256: $PaddleXWheelSha256); the VL package contains this independent
  locked PaddleX runtime after the recorded compatibility patch.
- PaddleX VL source patch: tools/patch_paddlex_vl_3_7_2.py narrows the upstream
  ``ocr`` gate to the bundled ``ocr-core`` feature for the llama.cpp-server
  path; patched file SHA-256: $paddleXVLHash.
- Other third-party source URLs/revisions/hashes: recorded by the included
  lock and package metadata; no unpinned source is implied.

The candidate is not approved for public release until the exact source URL is
available without an additional fee.
"@ | Set-Content -Encoding utf8 (Join-Path $StagingRoot "SOURCE-CODE.md")
Copy-Item -Force -LiteralPath (Join-Path $StagingRoot "SOURCE-CODE.md") -Destination (Join-Path $sourceRoot "SOURCE-CODE.md")

# Reject links before canonicalizing paths; only the exact verified bundle executable is allowed.
$ancestor = Get-Item -Force -LiteralPath $StagingRoot
while ($null -ne $ancestor) {
    if ($ancestor.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Reparse point in staging ancestry: $($ancestor.FullName)" }
    $ancestor = $ancestor.Parent
}
$stagingEntries = @(Get-ChildItem -Recurse -Force -LiteralPath $StagingRoot)
$linkedEntries = @($stagingEntries | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint })
if ($linkedEntries) { throw "Reparse point in plugin staging: $($linkedEntries.FullName -join ', ')" }
$forbidden = $stagingEntries | Where-Object {
    $_.Name -like "*.gguf" -or $_.Name -like "*.mmproj" -or $_.Name -like "PP-DocLayoutV3*"
}
if ($forbidden) { throw "Model asset found in plugin staging: $($forbidden.FullName -join ', ')" }
$expectedServer = [IO.Path]::GetFullPath((Join-Path $llamaRuntimeTarget "llama-server.exe"))
$unexpectedServers = $stagingEntries | Where-Object { -not $_.PSIsContainer -and $_.Name -ieq "llama-server.exe" } | Where-Object {
    -not ([IO.Path]::GetFullPath($_.FullName)).Equals($expectedServer, [StringComparison]::OrdinalIgnoreCase)
}
if ($unexpectedServers) { throw "llama-server outside verified runtime bundle: $($unexpectedServers.FullName -join ', ')" }
if ($llamaExternal) {
    & $vendorPython -I -B -S -X utf8 $llamaImporter @llamaImportArgs --verify
} else {
    & $vendorPython -I -B -S $llamaSourceProjector verify --runtime-root $llamaRuntimeTarget --source-root $llamaSourceRoot --project-root $RepoRoot --original-manifest-sha256 $LlamaManifestSha256
}
if ($LASTEXITCODE -ne 0) { throw "Installed runtime/source derivation pair validation failed." }
$sourceRequired = $sourceFiles + @(
    "tools/$inheritanceName", 'host-dependency-tools/project_inherited_runtime.py',
    'host-dependency-tools/merge_runtime.py', 'host-dependency-tools/fixed_installation_update.py'
)
if ($ReuseReviewedSeed) { $sourceRequired += 'host-dependency-tools/reviewed_gpu_seed.py' }
foreach ($relative in $sourceRequired) {
    if (-not (Test-Path -LiteralPath (Join-Path $sourceRoot $relative) -PathType Leaf)) {
        throw "Required plugin source-delivery file is missing: $relative"
    }
}
$pluginRequired = @(
    "__init__.py", "umi-plugin.json", "i18n.csv", "api.py", "ocr_api.py", "worker.py", "runtime.py",
    "checks.py", "health.py", "page.py", "service.py", "cuda_runtime_check.py", "cuda-support.json", "runtime-subset.json", "StructuredDocument.qml", "runtime-requirements.lock", "runtime-vl-extra.lock"
)
foreach ($relative in $pluginRequired) {
    if (-not (Test-Path -LiteralPath (Join-Path $pluginRoot $relative) -PathType Leaf)) {
        throw "Required installable plugin file is missing: $relative"
    }
}

if (-not $SkipTests) {
    if (-not $Python) { $Python = (Get-Command python.exe -ErrorAction Stop).Source }
    & $Python -B (Join-Path $RepoRoot "tests\test_plugin.py") $pluginRoot
    if ($LASTEXITCODE -ne 0) { throw "Plugin mock regression failed." }
    & $vendorPython -I -B -S (Join-Path $sourceRoot 'tests/test_inherited_vl_runtime.py') `
        --helpers $dependencySnapshot --work (Join-Path $DependencyAuditRoot 'inherited-snapshot-unit')
    if ($LASTEXITCODE -ne 0) { throw 'VL 精确继承 helper 快照回归失败。' }
}

# Runtime/export scratch files are never part of the installable plugin or its
# corresponding source.  Tests may exercise asset materialization before the
# runtime lock is generated, and a developer tree may already contain ignored
# temp_doc output from real acceptance runs.
foreach ($runtimeTemp in @(
    (Join-Path $pluginRoot "temp_doc"),
    (Join-Path $sourcePluginRoot "temp_doc")
)) {
    $fullRuntimeTemp = [IO.Path]::GetFullPath($runtimeTemp)
    if (-not $fullRuntimeTemp.StartsWith($StagingRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to remove runtime scratch outside staging: $fullRuntimeTemp"
    }
    if (Test-Path -LiteralPath $fullRuntimeTemp) {
        Remove-Item -Recurse -Force -LiteralPath $fullRuntimeTemp
    }
}

Get-ChildItem -Recurse -Directory -LiteralPath $pluginRoot -Filter "__pycache__" |
    Sort-Object { $_.FullName.Length } -Descending |
    Remove-Item -Recurse -Force
Get-ChildItem -Recurse -File -LiteralPath $pluginRoot -Filter "*.pyc" | Remove-Item -Force
Get-ChildItem -Recurse -Directory -LiteralPath $sourceRoot -Filter "__pycache__" |
    Sort-Object { $_.FullName.Length } -Descending |
    Remove-Item -Recurse -Force
Get-ChildItem -Recurse -File -LiteralPath $sourceRoot -Filter "*.pyc" | Remove-Item -Force

# 私有依赖只在本项目新候选中聚合；源工具与策略随对应源码保留。
if ($RuntimeLayout -eq "stored") {
    $archiveTools = Join-Path $HostRepoRoot "build/tools"
    $archiveSource = Join-Path $sourceRoot "host-archive-tools"
    New-Item -ItemType Directory -Path $archiveSource | Out-Null
    foreach ($name in @("merge_runtime.py", "runtime_archive_layout.py", "audit_runtime_archives.py")) {
        $tool = Join-Path $archiveTools $name
        if (-not (Test-Path -LiteralPath $tool -PathType Leaf)) { throw "Missing archive tool: $tool" }
        Copy-Item -LiteralPath $tool -Destination $archiveSource
    }
    foreach ($name in @("COPYING", "LICENSE")) {
        Copy-Item -LiteralPath (Join-Path $HostRepoRoot $name) -Destination $archiveSource
    }
    $archivePolicy = Join-Path $RepoRoot "tools/runtime_archives_vl.json"
    Copy-Item -LiteralPath $archivePolicy -Destination (Join-Path $sourceRoot "tools/runtime_archives_vl.json")
    if (-not $ReuseReviewedSeed) {
        & $vendorPython -I -B -S -X utf8 (Join-Path $archiveTools "merge_runtime.py") $pluginRoot `
            --kind plugin --policy $archivePolicy --project-root $RepoRoot
        if ($LASTEXITCODE -ne 0) { throw "PaddleVL Stored-ZIP aggregation failed." }
    }
    & $vendorPython -I -B -S -X utf8 (Join-Path $archiveTools "audit_runtime_archives.py") --root $pluginRoot
    if ($LASTEXITCODE -ne 0) { throw "PaddleVL Stored-ZIP source verification failed." }
}

# PaddleVL锁覆盖聚合后的全部实际文件，不借用CUDA的native-only锁语义。
$runtimeFiles = Get-ChildItem -Recurse -File -LiteralPath $pluginRoot | ForEach-Object {
    [pscustomobject]@{
        path = [IO.Path]::GetRelativePath($pluginRoot, $_.FullName).Replace("\", "/")
        sha256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLower()
    }
}
@{ pluginId = $pluginName; files = @($runtimeFiles) } |
    ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 (Join-Path $pluginRoot "runtime.lock.json")

if ($DistributionLayout -eq "minimal") {
    if (-not $MinimalRoot) { $MinimalRoot = "$StagingRoot-runtime" }
    if (-not $DistributionRecord) { $DistributionRecord = Join-Path $BuildRoot "audit/minimal-vl-$([guid]::NewGuid().ToString('N')).json" }
    $sharedArgs = @()
    $projectionHashes = @{}
    if ($SharedRuntimeHostStage) {
        $sharedArgs = @('--shared-runtime', '--host-stage', $SharedRuntimeHostStage)
        # 保留共享/裁剪投影所用的宿主工具和规则；保持相对布局以便复核与重建。
        $projectionSource = Join-Path $sourceRoot 'host-runtime-projection'
        $projectionFiles = @('COPYING', 'LICENSE', 'UmiOCR-data/shared_runtime_bootstrap.py',
            'build/requirements-base-windows.lock', 'build/runtime-development-strip.lock.json',
            'tests/test_runtime_development_strip.py') + (@(
            'prepare_minimal_distribution.py', 'shared_runtime_projection.py', 'runtime_development_strip.py',
            'freeze_gpu_runtime.py', 'runtime_archive_layout.py', 'merge_runtime.py', 'gpu_package_tier.py',
            'verify_release_evidence.py', 'release_gate_inputs.py', 'chunked_files.py',
            'release312_directed_evidence.py', 'release313_directed_evidence.py',
            'package_tar_xz.py', 'package_local_review.py', 'package_local_review_fast.py'
        ) | ForEach-Object { "build/tools/$_" })
        New-Item -ItemType Directory -Path $projectionSource | Out-Null
        foreach ($relative in $projectionFiles) {
            $hostFile = Join-Path $HostRepoRoot $relative
            $target = Join-Path $projectionSource $relative
            if (-not (Test-Path -LiteralPath $hostFile -PathType Leaf) -or
                ((Get-Item -LiteralPath $hostFile -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                throw "共享运行投影源码缺失或不是普通文件：$relative"
            }
            $projectionHashes[$relative] = (Get-FileHash -LiteralPath $hostFile -Algorithm SHA256).Hash
            [IO.Directory]::CreateDirectory((Split-Path -Parent $target)) | Out-Null
            Copy-Item -LiteralPath $hostFile -Destination $target
            if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -cne $projectionHashes[$relative]) {
                throw "共享运行投影源码在复制时改变：$relative"
            }
        }
    }
    & $Python -I -B (Join-Path $HostRepoRoot "build/tools/prepare_minimal_distribution.py") prepare --component vl --root $StagingRoot --output $MinimalRoot --report $DistributionRecord @sharedArgs
    if ($LASTEXITCODE -ne 0) { throw "PaddleVL 最简运行覆盖层或外置材料绑定失败。" }
    foreach ($relative in $projectionHashes.Keys) {
        if ((Get-FileHash -LiteralPath (Join-Path $HostRepoRoot $relative) -Algorithm SHA256).Hash -cne $projectionHashes[$relative]) {
            throw "共享运行投影源码在分包时改变：$relative"
        }
    }
    if (-not $SkipArchive) {
        $candidateSuffix = if ($LocalCandidate) { "-local-candidate" } else { "" }
        $archive = Join-Path $OutputRoot "Umi-OCR-Plugin_v${Version}${candidateSuffix}_Windows_x64_${RuntimeArchiveLabel}.tar.xz"
        & $Python -I -B (Join-Path $HostRepoRoot "build/tools/package_tar_xz.py") create --root $MinimalRoot --output $archive --integrity-output "$archive.integrity.json"
        if ($LASTEXITCODE -ne 0) { throw "最简 PaddleVL 归档失败。" }
    }
    Write-Host "最简运行目录：$MinimalRoot；完整源码/证据目录：$StagingRoot；清单：$DistributionRecord"
}

Write-Host "Plugin staging ready: $StagingRoot"
