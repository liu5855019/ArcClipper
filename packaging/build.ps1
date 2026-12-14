# packaging/build.ps1
# 打 onedir 包，产物在 packaging\dist\ArcClipper\
# 默认执行 --clean（每次清 PyInstaller 缓存，更可靠）；要复用缓存加 -NoClean。
# 使用 setup.ps1 创建的 .venv（可用 -VenvName 指定其它名字）
param(
    [switch]$NoClean,
    [string]$VenvName = ".venv"
)

$ErrorActionPreference = "Stop"

$Clean = -not $NoClean

$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root "$VenvName\Scripts\python.exe"
$Spec = Join-Path $PSScriptRoot "app.spec"

if (-not (Test-Path $Python)) {
    throw "找不到 $Python，请先运行 .\setup.ps1"
}

# Release 建议自带 ffmpeg，避免用户还要自己安装；
$FfmpegBin = Join-Path $PSScriptRoot "ffmpeg\bin"
if (-not (Test-Path (Join-Path $FfmpegBin "ffmpeg.exe")) -or
    -not (Test-Path (Join-Path $FfmpegBin "ffprobe.exe"))) {
    Write-Warning "找不到 $FfmpegBin\ffmpeg.exe / ffprobe.exe，打出的包不自带 ffmpeg，用户需要自己安装。请把 FFmpeg shared 构建解压到 packaging\ffmpeg（保留 bin 和 DLL）"
}

$PyInstallerArgs = @("--noconfirm", "--distpath", (Join-Path $PSScriptRoot "dist"), "--workpath", (Join-Path $PSScriptRoot "build"))
if ($Clean) {
    $PyInstallerArgs += "--clean"
}
$PyInstallerArgs += $Spec

# PyInstaller 会把 INFO 写到 stderr；PowerShell 5.1 在 Stop 模式下会把它当成
# 终止错误，所以这里临时放宽，再靠 exit code 判断成败。
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $Python -m PyInstaller @PyInstallerArgs 2>&1 | ForEach-Object { "$_" }
$code = $LASTEXITCODE
$ErrorActionPreference = $prev

if ($code -ne 0) {
    throw "PyInstaller 失败，exit=$code"
}

Write-Host ""
Write-Host "打包完成: $(Join-Path $PSScriptRoot 'dist\ArcClipper\ArcClipper.exe')"
