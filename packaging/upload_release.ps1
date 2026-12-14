# ==========================================
# upload_release.ps1
# ArcClipper Release Upload Script
# Token 只从 .env 读取（GITHUB_TOKEN=...），不读取系统环境变量。
# .env 默认放在本脚本目录（packaging/.env），也兼容项目根目录；已被 .gitignore 忽略。
# Edit $Tag and $FilePath below before running.
# .\gh.exe release upload v1.1.0 "C:\WorkSpace\github\ArcClipper1\packaging\dist\ArcClipper_win_c_v1.1.0.zip" --clobber -R liu5855019/ArcClipper --verbose
# ==========================================


# --- 1. CONFIGURATION (Edit these) ---
$Tag      = "v1.1.0"  
$FilePath = "C:\WorkSpace\github\ArcClipper1\packaging\dist\ArcClipper_win_ps_v1.1.0.zip" 


# --- 2. FIXED SETTINGS ---
$Repo     = "liu5855019/ArcClipper"

# ==========================================
# LOGIC START
# ==========================================

# 0. Read token from .env（只读 .env，不读系统环境变量）
function Get-DotEnvValue {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Name
    )

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $null }

    foreach ($line in Get-Content -LiteralPath $Path -Encoding UTF8) {
        $trimmed = $line.Trim()
        if ([string]::IsNullOrWhiteSpace($trimmed) -or $trimmed.StartsWith('#')) { continue }
        if ($trimmed -notmatch '^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') { continue }
        if ($Matches[1] -ne $Name) { continue }

        $value = $Matches[2].Trim()

        # 去掉成对引号；未加引号时支持行尾 # 注释
        $doubleQuoted = $value.Length -ge 2 -and $value.StartsWith('"') -and $value.EndsWith('"')
        $singleQuoted = $value.Length -ge 2 -and $value.StartsWith("'") -and $value.EndsWith("'")
        if ($doubleQuoted -or $singleQuoted) {
            $value = $value.Substring(1, $value.Length - 2)
        } else {
            $value = ($value -split '\s+#', 2)[0].Trim()
        }

        return $value
    }

    return $null
}

# 1. Handle Token
$Token = $null
foreach ($envFile in @(
        (Join-Path $PSScriptRoot '.env'),
        (Join-Path (Split-Path -Parent $PSScriptRoot) '.env'))) {
    $Token = Get-DotEnvValue -Path $envFile -Name 'GITHUB_TOKEN'
    if (-not [string]::IsNullOrWhiteSpace($Token)) { break }
}
if ([string]::IsNullOrWhiteSpace($Token)) {
    Write-Error "未在 .env 中找到 GITHUB_TOKEN。请在项目根目录或 packaging 目录创建 .env，内容示例：GITHUB_TOKEN=github_pat_xxx"
    exit 1
}

# 2. Prepare Headers
$Headers = @{ 
    Authorization = "Bearer $Token"
    Accept        = "application/vnd.github+json"
}

# 3. Check File
$FileName = [System.IO.Path]::GetFileName($FilePath)
if (-not (Test-Path $FilePath)) { 
    Write-Error "File not found: $FilePath"
    exit 1 
}

Write-Host "Processing Release: $Tag ..." -ForegroundColor Cyan

# 4. Get Release ID
try {
    $rel = Invoke-RestMethod -Headers $Headers -Uri "https://api.github.com/repos/$Repo/releases/tags/$Tag"
    $ReleaseId = $rel.id
    Write-Host "Found Release ID: $ReleaseId" -ForegroundColor Green
} catch {
    Write-Error "Failed to get Release ID. Check Tag and Token permissions."
    exit 1
}

# 5. Delete Old Asset (Override)
Write-Host "Checking for old assets..." -ForegroundColor Yellow
try {
    $assets = Invoke-RestMethod -Headers $Headers -Uri "https://api.github.com/repos/$Repo/releases/$ReleaseId/assets"
    $oldAsset = $assets | Where-Object { $_.name -eq $FileName }
    
    if ($oldAsset) {
        Write-Host "Deleting old asset: $($oldAsset.name)"
        Invoke-RestMethod -Method Delete -Headers $Headers -Uri "https://api.github.com/repos/$Repo/releases/assets/$($oldAsset.id)"
        Write-Host "Old asset deleted." -ForegroundColor Green
    }
} catch {
    Write-Warning "Failed to check/delete old assets. Proceeding anyway."
}

# 6. Upload with curl
$sizeMB = [math]::Round((Get-Item $FilePath).Length / 1MB, 1)
Write-Host "Uploading $FileName ($sizeMB MB) ..." -ForegroundColor Cyan
$uploadUrl = "https://uploads.github.com/repos/$Repo/releases/$ReleaseId/assets?name=$FileName"
$responsePath = Join-Path $env:TEMP "arcclipper_upload_response_$PID.json"

# 不用 -s/-# 静默模式，保留 curl 默认进度条（百分比/速度/剩余时间）；输出到控制台
& curl.exe -L --fail-with-body -X POST `
    -H "Authorization: Bearer $Token" `
    -H "Accept: application/vnd.github+json" `
    -H "Content-Type: application/zip" `
    -H "X-GitHub-Api-Version: 2022-11-28" `
    --data-binary "@$FilePath" `
    -o $responsePath `
    $uploadUrl

# 7. Result
if ($LASTEXITCODE -eq 0) {
    Write-Host "`nUpload Success!" -ForegroundColor Green
    Write-Host "URL: https://github.com/$Repo/releases/tag/$Tag" -ForegroundColor Blue
} else {
    if (Test-Path $responsePath) {
        Write-Host "`nServer response:" -ForegroundColor Yellow
        Get-Content $responsePath -Raw
    }
    Write-Error "Upload Failed. Exit Code: $LASTEXITCODE"
}
Remove-Item $responsePath -Force -ErrorAction SilentlyContinue
