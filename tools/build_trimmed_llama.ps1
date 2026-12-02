#requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$SourceRoot,
    [Parameter(Mandatory)][string]$WorkRoot,
    [Parameter(Mandatory)][string]$AuditRoot,
    [Parameter(Mandatory)][string]$CudaRoot,
    [ValidateRange(1,2)][int]$Jobs=2
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$project=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$commit='74bca3950054eed1795f525cb9cf06bfe796492d'
function Assert-Within([string]$Path,[string]$Parent) {
    if (-not $Path.StartsWith($Parent+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)) { throw "Outside authorized build root: $Path" }
    $cursor=$Path
    while ($cursor) {
        if ((Test-Path -LiteralPath $cursor) -and ((Get-Item -Force -LiteralPath $cursor).Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw "Reparse point: $cursor" }
        $cursor=Split-Path -Parent $cursor
    }
}
$SourceRoot=[IO.Path]::GetFullPath($SourceRoot)
$WorkRoot=[IO.Path]::GetFullPath($WorkRoot)
$AuditRoot=[IO.Path]::GetFullPath($AuditRoot)
$CudaRoot=[IO.Path]::GetFullPath($CudaRoot)
Assert-Within $WorkRoot 'E:\Umi-OCR-build\dependency-trim-20261114-r1\build'
Assert-Within $AuditRoot (Join-Path $project 'build\audit')
foreach ($path in @($WorkRoot,$AuditRoot)) { if (Test-Path -LiteralPath $path) { throw "Fresh directory required: $path" } }
if ((& git -C $SourceRoot rev-parse HEAD).Trim() -ne $commit -or (& git -C $SourceRoot status --porcelain --untracked-files=no)) { throw 'Read-only fixed tracked source mismatch' }
$nvcc=Join-Path $CudaRoot 'bin\nvcc.exe'
$nvccVersion=(& $nvcc --version) -join "`n"
if ($LASTEXITCODE -ne 0 -or $nvccVersion -notmatch 'V13\.4\.92\b') { throw 'Original CUDA 13.4.92 is required' }
$vs='D:\Microsoft Visual Studio\2026'
Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -Arch x64 -HostArch x64 -SkipAutomaticLocation
$cmake=(Get-Command cmake.exe).Source
$ninja=(Get-Command ninja.exe).Source
$cl=(Get-Command cl.exe).Source
$architectures=@('75','80','86','89','90','120a','121a')
$options=[ordered]@{
    CMAKE_BUILD_TYPE='Release'; CMAKE_MAKE_PROGRAM=$ninja; CMAKE_CUDA_COMPILER=$nvcc
    CUDAToolkit_ROOT=$CudaRoot; CMAKE_CUDA_ARCHITECTURES=($architectures -join ';')
    BUILD_SHARED_LIBS='ON'; GGML_CUDA='ON'; GGML_NATIVE='OFF'; GGML_BACKEND_DL='OFF'
    GGML_CCACHE='OFF'; GGML_OPENMP_FETCH='OFF'; GGML_CUDA_NCCL='OFF'; GGML_LTO='OFF'
    LLAMA_BUILD_COMMON='ON'; LLAMA_BUILD_TOOLS='ON'; LLAMA_BUILD_SERVER='ON'
    LLAMA_BUILD_APP='OFF'; LLAMA_BUILD_TESTS='OFF'; LLAMA_BUILD_EXAMPLES='OFF'
    LLAMA_BUILD_UI='OFF'; LLAMA_USE_PREBUILT_UI='OFF'; LLAMA_UI_GZIP='OFF'; LLAMA_CONNECT='OFF'
    LLAMA_OPENSSL='OFF'; LLAMA_BUILD_BORINGSSL='OFF'; LLAMA_BUILD_LIBRESSL='OFF'; LLAMA_LLGUIDANCE='OFF'
    LLAMA_SUBPROCESS='OFF'; FETCHCONTENT_FULLY_DISCONNECTED='ON'; FETCHCONTENT_UPDATES_DISCONNECTED='ON'
}
$build=Join-Path $WorkRoot 'cmake'
$config=@('-S',$SourceRoot,'-B',$build,'-G','Ninja')
foreach ($key in $options.Keys) { $config+="-D${key}=$($options[$key])" }
$compile=@('--build',$build,'--target','llama-server','--parallel',"$Jobs")
New-Item -ItemType Directory -Path $WorkRoot,$AuditRoot | Out-Null
Start-Transcript -Path (Join-Path $AuditRoot 'transcript.log') -UseMinimalHeader | Out-Null
try {
    Copy-Item -LiteralPath $PSCommandPath -Destination $AuditRoot
    $archive=Join-Path $AuditRoot "llama.cpp-$commit.tar"
    & git -C $SourceRoot archive --format=tar "--output=$archive" $commit
    if ($LASTEXITCODE -ne 0) { throw 'Corresponding source archive failed' }
    [ordered]@{schemaVersion=1;commit=$commit;sourceRoot=$SourceRoot;sourceArchive=$archive;sourceArchiveSha256=(Get-FileHash $archive -Algorithm SHA256).Hash.ToLowerInvariant();architectures=$architectures;buildOptions=$options;cudaToolkit='13.4.92';nvccVersion=$nvccVersion;nvccSha256=(Get-FileHash $nvcc -Algorithm SHA256).Hash.ToLowerInvariant();msvc=$cl;msvcSha256=(Get-FileHash $cl -Algorithm SHA256).Hash.ToLowerInvariant();configureArgv=@($cmake)+$config;buildArgv=@($cmake)+$compile;startedAt=(Get-Date -Format o);cxxBaseline='C++17 upstream targets unchanged';scope='Disable unused server tool/router subprocess support only. Host-owned llama-server child, multimodal/model family, quantization, CPU fallback code and CUDA architecture coverage retained. LTO not changed.'} | ConvertTo-Json -Depth 7 | Set-Content -Encoding utf8NoBOM (Join-Path $AuditRoot 'inputs.json')
    & $cmake @config 2>&1 | Tee-Object -FilePath (Join-Path $AuditRoot 'configure.log')
    if ($LASTEXITCODE -ne 0) { throw 'llama configure failed' }
    $cache=Get-Content -Raw (Join-Path $build 'CMakeCache.txt')
    foreach ($key in @('LLAMA_SUBPROCESS','GGML_LTO','GGML_CUDA_NCCL')) { if ($cache -notmatch "(?m)^${key}:BOOL=OFF\r?$") { throw "Unexpected cache option $key" } }
    & $cmake @compile 2>&1 | Tee-Object -FilePath (Join-Path $AuditRoot 'compile.log')
    if ($LASTEXITCODE -ne 0) { throw 'llama build failed' }
    if ((& git -C $SourceRoot rev-parse HEAD).Trim() -ne $commit -or (& git -C $SourceRoot status --porcelain --untracked-files=no)) { throw 'Fixed source changed during build' }
    Copy-Item -LiteralPath (Join-Path $build 'CMakeCache.txt') -Destination $AuditRoot
    $binaries=Get-ChildItem (Join-Path $build 'bin') -File | Where-Object Extension -In @('.dll','.exe') | ForEach-Object {[ordered]@{path=$_.FullName;bytes=$_.Length;sha256=(Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()}}
    [ordered]@{status='BUILT_NOT_BUNDLED_OR_CONSUMER_ACCEPTED';finishedAt=(Get-Date -Format o);exitCode=0;binaries=@($binaries);sourceTrackedClean=$true} | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8NoBOM (Join-Path $AuditRoot 'result.json')
} catch {
    [ordered]@{status='FAILED';finishedAt=(Get-Date -Format o);error=$_.Exception.Message} | ConvertTo-Json | Set-Content -Encoding utf8NoBOM (Join-Path $AuditRoot 'failure.json')
    throw
} finally { Stop-Transcript | Out-Null }
