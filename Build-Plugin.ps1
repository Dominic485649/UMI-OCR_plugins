[CmdletBinding()]
param(
    [string]$StagingRoot = "",
    [string]$Python = "",
    [long]$RepositoryAllocatedBytes = 0,
    [switch]$LocalCandidate,
    [string]$WinMLNativeCandidate = '',
    [string]$WinMLRuntimeArchive = ''
)

$ErrorActionPreference = "Stop"
$productVersion = (Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'VERSION')).Trim()
if ($productVersion -ne '3.2.0') { throw '此构建入口仅支持 3.2.0。' }
if (-not $LocalCandidate -or -not $StagingRoot -or -not $Python -or -not $WinMLRuntimeArchive -or -not $WinMLNativeCandidate) {
    throw '3.2.0 只从同版 WinML 运行归档和 PP-OCR WinML 候选生成适配器，请指定 -LocalCandidate。旧 Paddle 构建入口已退役。'
}
& $Python -I -B -S -X utf8 (Join-Path $PSScriptRoot 'tools/build_winml_variant.py') `
    --output $StagingRoot --runtime-archive $WinMLRuntimeArchive `
    --winml $WinMLNativeCandidate --allocated $RepositoryAllocatedBytes
if ($LASTEXITCODE -ne 0) { throw 'WinML 适配器封存失败。' }
