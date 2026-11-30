[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$VendorRoot,
    [Parameter(Mandatory)][string]$ModelsRoot,
    [Parameter(Mandatory)][string]$SourceAssetsRoot,
    [Parameter(Mandatory)][string]$HostDataRoot,
    [Parameter(Mandatory)][string]$E2EInput,
    [string]$RootRepo = "",
    [string]$LicenseRoot = "",
    [string]$Python = "",
    [string]$StagingRoot = "",
    [string]$OutputRoot = "",
    [switch]$SkipTests,
    [switch]$CreateArchive,
    [switch]$LocalCandidate
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path $PSScriptRoot).Path
$BuildRoot = [IO.Path]::GetFullPath((Join-Path $RepoRoot "build"))
$PluginId = "win32_PaddleOCRv6_CPU"
$Manifest = Get-Content -Raw (Join-Path $RepoRoot "$PluginId\umi-plugin.json") | ConvertFrom-Json
$Version = [string]$Manifest.version
$RequiredModels = @(
    "PP-LCNet_x1_0_doc_ori",
    "UVDoc",
    "PP-LCNet_x1_0_textline_ori",
    "PP-OCRv6_medium_det",
    "PP-OCRv6_medium_rec"
)
$RequiredSourceAssets = @(
    "certifi-2026.7.22.tar.gz", "python_bidi-0.6.11.tar.gz", "geos-3.13.1.tar.bz2", "MPL-2.0.txt",
    "pypdfium2-5.12.1-py3-none-win_amd64.whl", "pypdfium2-5.12.1.tar.gz",
    "pypdfium2-pypi-5.12.1.json", "pypdfium2-pypi-wheel-provenance-5.12.1.json",
    "pypdfium2-release-5.12.1.github.json", "pypdfium2-wheel-source-4a2636051ff4a841966be01484f4a70b4309b55c.github.json",
    "pypdfium2-tag-5.12.1.github.json", "pdfium-binaries-chromium-7947.github.json",
    "pdfium-binaries-commit-a068e5317bb780d0afdf00d8b341938d9f36d2fe.github.json", "pdfium-win-x64.tgz"
)

function RequireDirectory([string]$Path, [string]$Label) {
    $full = [IO.Path]::GetFullPath($Path)
    if (-not (Test-Path -LiteralPath $full -PathType Container)) { throw "$Label does not exist: $full" }
    return $full
}

function RequireFile([string]$Path, [string]$Label) {
    $full = [IO.Path]::GetFullPath($Path)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) { throw "$Label does not exist: $full" }
    return $full
}

function Remove-BuildTree([string]$Path) {
    $full = [IO.Path]::GetFullPath($Path)
    if (-not $full.StartsWith($BuildRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to remove a path outside build/: $full"
    }
    if (Test-Path -LiteralPath $full) { Remove-Item -Recurse -Force -LiteralPath $full }
}

function Copy-TreeContents([string]$Source, [string]$Destination) {
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    Get-ChildItem -Force -LiteralPath $Source | ForEach-Object {
        Copy-Item -Recurse -Force -LiteralPath $_.FullName -Destination $Destination
    }
}

function Copy-CleanTree([string]$Source, [string]$Destination) {
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    Get-ChildItem -Recurse -File -LiteralPath $Source | ForEach-Object {
        $relative = [IO.Path]::GetRelativePath($Source, $_.FullName)
        if ($relative -match '(^|\\)__pycache__(\\|$)' -or $_.Extension -eq ".pyc") { return }
        $target = Join-Path $Destination $relative
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
        Copy-Item -Force -LiteralPath $_.FullName -Destination $target
    }
}

function Run-Python([string[]]$Arguments) {
    & $Python -I -S @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python step failed: $($Arguments -join ' ')" }
}

$VendorRoot = RequireDirectory $VendorRoot "VendorRoot"
$ModelsRoot = RequireDirectory $ModelsRoot "ModelsRoot"
$SourceAssetsRoot = RequireDirectory $SourceAssetsRoot "SourceAssetsRoot"
$HostDataRoot = RequireDirectory $HostDataRoot "HostDataRoot"
$E2EInput = RequireFile $E2EInput "E2EInput"
if (-not $RootRepo) { $RootRepo = Join-Path (Split-Path -Parent $RepoRoot) "Umi-OCR" }
$RootRepo = RequireDirectory $RootRepo "RootRepo"
if (-not $LicenseRoot) { $LicenseRoot = Join-Path $RootRepo "LICENSES" }
$LicenseRoot = RequireDirectory $LicenseRoot "LicenseRoot"
if (-not $Python) { $Python = Join-Path $HostDataRoot "runtime\python.exe" }
$Python = RequireFile $Python "Python"
if (-not $StagingRoot) { $StagingRoot = Join-Path $BuildRoot "staging\Umi-OCR-Plugin_CPU-OCR_Windows_x64" }
$StagingRoot = [IO.Path]::GetFullPath($StagingRoot)
if (-not $OutputRoot) { $OutputRoot = Join-Path $RepoRoot "release" }
$OutputRoot = [IO.Path]::GetFullPath($OutputRoot)

foreach ($model in $RequiredModels) {
    foreach ($name in "inference.onnx", "README.md", "huggingface-api.json") {
        RequireFile (Join-Path $ModelsRoot "$model\$name") "official CPU model artifact"
    }
}
foreach ($asset in $RequiredSourceAssets) { RequireFile (Join-Path $SourceAssetsRoot $asset) "reviewed CPU source asset" }
foreach ($license in "Apache-2.0.txt", "LGPL-2.1.txt", "LGPL-3.0.txt", "GPL-3.0.txt") {
    RequireFile (Join-Path $LicenseRoot $license) "license text"
}

Remove-BuildTree $StagingRoot
$PluginRoot = Join-Path $StagingRoot "UmiOCR-data\plugins\$PluginId"
$SourceRoot = Join-Path $StagingRoot "source"
$LicenseTarget = Join-Path $StagingRoot "LICENSES"
New-Item -ItemType Directory -Force -Path $PluginRoot,$SourceRoot,$LicenseTarget,(Join-Path $SourceRoot "third_party"),(Join-Path $SourceRoot "tools") | Out-Null

Copy-CleanTree (Join-Path $RepoRoot $PluginId) $PluginRoot
Copy-CleanTree (Join-Path $RepoRoot $PluginId) (Join-Path $SourceRoot $PluginId)
Copy-TreeContents $VendorRoot (Join-Path $PluginRoot "vendor")
Copy-TreeContents $ModelsRoot (Join-Path $PluginRoot "models")
foreach ($license in "Apache-2.0.txt", "LGPL-2.1.txt", "LGPL-3.0.txt", "GPL-3.0.txt") {
    Copy-Item -Force -LiteralPath (Join-Path $LicenseRoot $license) -Destination $LicenseTarget
}
Copy-Item -Force -LiteralPath (Join-Path $SourceAssetsRoot "MPL-2.0.txt") -Destination (Join-Path $LicenseTarget "MPL-2.0.txt")
foreach ($asset in $RequiredSourceAssets | Where-Object { $_ -ne "MPL-2.0.txt" }) {
    Copy-Item -Force -LiteralPath (Join-Path $SourceAssetsRoot $asset) -Destination (Join-Path $SourceRoot "third_party")
}
foreach ($name in "Build-CpuPlugin.ps1", "README_CPU.md", "COPYING", "LICENSE", "NOTICE.md") {
    Copy-Item -Force -LiteralPath (Join-Path $RepoRoot $name) -Destination $SourceRoot
}
foreach ($name in "patch_paddlex_cpu_offline.py", "prune_cpu_vendor.py", "generate_cpu_model_rights.py", "generate_cpu_runtime_requirements.py", "generate_cpu_source_closure.py", "generate_runtime_lock.py", "run_cpu_e2e.py") {
    Copy-Item -Force -LiteralPath (Join-Path $RepoRoot "tools\$name") -Destination (Join-Path $SourceRoot "tools")
}
Copy-CleanTree (Join-Path $RepoRoot "tests") (Join-Path $SourceRoot "tests")
foreach ($name in "COPYING", "LICENSE", "NOTICE.md") { Copy-Item -Force -LiteralPath (Join-Path $RepoRoot $name) -Destination $StagingRoot }

$commit = (& git -C $RepoRoot rev-parse HEAD).Trim()
$tag = (& git -C $RepoRoot describe --tags --exact-match HEAD 2>$null).Trim()
if (-not $tag) { $tag = "v2.8.0 (local tag pending at build time)" }
$runtimeLockHash = if (Test-Path -LiteralPath (Join-Path $PluginRoot "runtime-requirements.lock") -PathType Leaf) {
    (Get-FileHash -LiteralPath (Join-Path $PluginRoot "runtime-requirements.lock") -Algorithm SHA256).Hash.ToLower()
} else { "generated after runtime closure assembly" }
@"
# CPU PP-OCR 2.8.0 local-candidate source notice

This archive retains only the CPU plugin's corresponding source under source/;
it contains no GPU Paddle runtime, CUDA libraries, or PaddleOCR-VL assets.

- Plugin repository commit: $commit
- Local tag: $tag
- Upstream/reference repository: https://github.com/Dominic485649/Umi-OCR-Plugin
- Public source URL: **PENDING** (no user-owned 2.8.0 remote is published)
- Build entry: Build-CpuPlugin.ps1 -LocalCandidate
- Runtime lock SHA-256: $runtimeLockHash
- Model/source rights: `model-rights.json`, `cpu-source-closure.json`, and the
  included immutable third-party source records.

The candidate is not approved for public release until the exact source URL is
available without an additional fee.
"@ | Set-Content -Encoding utf8 (Join-Path $StagingRoot "SOURCE-CODE.md")
Copy-Item -Force -LiteralPath (Join-Path $StagingRoot "SOURCE-CODE.md") -Destination (Join-Path $SourceRoot "SOURCE-CODE.md")

Run-Python @((Join-Path $RepoRoot "tools\prune_cpu_vendor.py"), "--vendor", (Join-Path $PluginRoot "vendor"), "--manifest", (Join-Path $PluginRoot "vendor-prune.json"))
Run-Python @((Join-Path $RepoRoot "tools\patch_paddlex_cpu_offline.py"), (Join-Path $PluginRoot "vendor"), "--manifest", (Join-Path $PluginRoot "paddlex-offline-patch.json"))
$cpuVendor = [IO.Path]::GetFullPath((Join-Path $PluginRoot "vendor"))
$cpuVendorPrefix = $cpuVendor + [IO.Path]::DirectorySeparatorChar
foreach ($directory in (Get-ChildItem -Recurse -Directory -Force -LiteralPath $cpuVendor -Filter "src" |
        Sort-Object { $_.FullName.Length } -Descending)) {
    $full = [IO.Path]::GetFullPath($directory.FullName)
    if (-not $full.StartsWith($cpuVendorPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to trim src outside CPU vendor: $full"
    }
    if (Test-Path -LiteralPath $full) { Remove-Item -Recurse -Force -LiteralPath $full }
}
# Keep model-rights records aligned with the immutable NVIDIA/license evidence
# snapshot date used by verify_release_evidence.py for this local candidate.
Run-Python @((Join-Path $RepoRoot "tools\generate_cpu_model_rights.py"), $PluginRoot, "--output", (Join-Path $PluginRoot "model-rights.json"), "--verification-date", "2026-08-09")
Run-Python @((Join-Path $RepoRoot "tools\generate_cpu_runtime_requirements.py"), (Join-Path $PluginRoot "vendor"), "--output", (Join-Path $PluginRoot "runtime-requirements.lock"))
Run-Python @((Join-Path $RepoRoot "tools\generate_cpu_source_closure.py"), "--staging-root", $StagingRoot, "--vendor", (Join-Path $PluginRoot "vendor"), "--assets-root", $SourceAssetsRoot, "--output", (Join-Path $SourceRoot "cpu-source-closure.json"))
$runtimeLockHash = (Get-FileHash -LiteralPath (Join-Path $PluginRoot "runtime-requirements.lock") -Algorithm SHA256).Hash.ToLower()
$noticePath = Join-Path $StagingRoot "SOURCE-CODE.md"
(Get-Content -Raw $noticePath).Replace("generated after runtime closure assembly", $runtimeLockHash) | Set-Content -Encoding utf8 $noticePath
Copy-Item -Force -LiteralPath $noticePath -Destination (Join-Path $SourceRoot "SOURCE-CODE.md")

if (-not $SkipTests) {
    & $Python -B (Join-Path $RepoRoot "tests\test_cpu_plugin.py")
    if ($LASTEXITCODE -ne 0) { throw "CPU plugin static regression failed." }
}
Run-Python @((Join-Path $RepoRoot "tools\run_cpu_e2e.py"), "--plugin-root", $PluginRoot, "--host-data-root", $HostDataRoot, "--input", $E2EInput, "--output", (Join-Path $PluginRoot "e2e-evidence.json"))
Run-Python @((Join-Path $RepoRoot "tools\generate_runtime_lock.py"), $PluginRoot, "--clean-compiled")
foreach ($name in "vendor-prune.json", "paddlex-offline-patch.json", "model-rights.json", "runtime-requirements.lock", "runtime.lock.json", "e2e-evidence.json") {
    Copy-Item -Force -LiteralPath (Join-Path $PluginRoot $name) -Destination (Join-Path $SourceRoot "$PluginId\$name")
}

$Verifier = RequireFile (Join-Path $RootRepo "build\tools\verify_release_evidence.py") "CPU artifact evidence verifier"
if ($LocalCandidate) {
    Run-Python @($Verifier, "--repo-root", $RootRepo, "--staging-root", $StagingRoot, "--kind", "cpu")
}
else {
    Run-Python @($Verifier, "--repo-root", $RootRepo, "--staging-root", $StagingRoot, "--kind", "cpu", "--require-public-release")
}
$evidencePath = Join-Path $StagingRoot "LICENSES\RELEASE_EVIDENCE.json"
if ($LocalCandidate -and (Test-Path -LiteralPath $evidencePath -PathType Leaf)) {
    $evidence = Get-Content -Raw $evidencePath | ConvertFrom-Json
    $evidence | Add-Member -NotePropertyName local_candidate -NotePropertyValue $true -Force
    $evidence | Add-Member -NotePropertyName source_delivery -NotePropertyValue ([pscustomobject]@{
        status = "BLOCK"
        public_source_url = "PENDING"
        source_tree = "included under source/ for this plugin only"
        reason = "No user-owned public 2.8.0 source repository is available yet."
    }) -Force
    $evidence.public_prerelease_allowed = $false
    $evidence | ConvertTo-Json -Depth 20 | Set-Content -Encoding utf8 $evidencePath
}
Copy-TreeContents $LicenseTarget (Join-Path $SourceRoot "LICENSES")

if ($CreateArchive) {
    # CPU has no CUDA/cuDNN/document payload. Its strict verifier therefore
    # passes with those gates NOT_INCLUDED; still require both verifier and
    # package audit before creating the public archive.
    $audit = Join-Path $RootRepo "build\windows\Audit-Package.ps1"
    if ($LocalCandidate) { & $audit -PackageRoot $StagingRoot -Kind plugin -LocalCandidate }
    else { & $audit -PackageRoot $StagingRoot -Kind plugin -RequirePublicRelease }
    if ($LASTEXITCODE -ne 0) { throw "CPU package audit/public gate failed; no archive was created." }
    New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null
    $candidateSuffix = if ($LocalCandidate) { "-local-candidate" } else { "" }
    $archive = Join-Path $OutputRoot "Umi-OCR-Plugin_CPU-OCR_v${Version}${candidateSuffix}_Windows_x64.7z"
    if (Test-Path -LiteralPath $archive) { throw "Refusing to overwrite existing CPU archive: $archive" }
    $seven = (Get-Command 7z.exe -ErrorAction Stop).Source
    Push-Location $StagingRoot
    try {
        & $seven a -t7z -mx=7 $archive "*"
        $archiveExit = $LASTEXITCODE
    }
    finally { Pop-Location }
    if ($archiveExit -ne 0) { throw "CPU archive creation failed." }
    & $seven t $archive
    if ($LASTEXITCODE -ne 0) { throw "CPU archive integrity check failed." }
    Write-Host "CPU OCR archive: $archive"
}

Write-Host "CPU OCR staging verified: $StagingRoot"
