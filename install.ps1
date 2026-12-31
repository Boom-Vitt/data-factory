# PanyaForge 1-line installer for Windows PowerShell (fail-closed SHA-256 + archive safety verification)
# Usage: irm https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.ps1 | iex
$ErrorActionPreference = 'Stop'

# Ensure TLS 1.2+ on Windows PowerShell 5.1
try {
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch {
  # Ignore on runtimes where TLS is OS-managed
}

$Repo = if ($env:PANYAFORGE_REPO) { $env:PANYAFORGE_REPO.Trim() } else { 'Boom-Vitt/panyaforge' }
$InstallDir = if ($env:PANYAFORGE_INSTALL_DIR) { $env:PANYAFORGE_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA 'panyaforge\bin' }
$Version = if ($env:PANYAFORGE_VERSION) { $env:PANYAFORGE_VERSION.Trim() } else { 'latest' }
$ReleaseBaseUrl = if ($env:PANYAFORGE_RELEASE_BASE_URL) { $env:PANYAFORGE_RELEASE_BASE_URL.Trim().TrimEnd('/') } else { '' }
$NoCargoFallback = ($env:PANYAFORGE_NO_CARGO_FALLBACK -eq '1')
$Target = 'x86_64-pc-windows-msvc'
$AssetName = "panyaforge-$Target.zip"

if ($Repo -notmatch '^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?/[A-Za-z0-9_.-]{1,100}$' -or $Repo.Contains('..') -or $Repo.EndsWith('/.')) {
  throw "[panyaforge] Invalid PANYAFORGE_REPO value: $Repo"
}

if ($Version -ne 'latest') {
  if ($Version.Contains('..') -or $Version.Contains('/') -or $Version -notmatch '^v?[0-9A-Za-z._-]+$') {
    throw "[panyaforge] Invalid PANYAFORGE_VERSION value: $Version"
  }
  if (-not $Version.StartsWith('v')) {
    $Version = "v$Version"
  }
}

if ($ReleaseBaseUrl) {
  if (-not ($ReleaseBaseUrl.StartsWith('https://') -or $ReleaseBaseUrl.StartsWith('file://'))) {
    throw "[panyaforge] Refusing insecure PANYAFORGE_RELEASE_BASE_URL scheme: $ReleaseBaseUrl"
  }
  $BaseUrl = $ReleaseBaseUrl
} elseif ($Version -eq 'latest') {
  $BaseUrl = "https://github.com/$Repo/releases/latest/download"
} else {
  $BaseUrl = "https://github.com/$Repo/releases/download/$Version"
}

$Url = "$BaseUrl/$AssetName"
$SumsUrl = "$BaseUrl/SHA256SUMS.txt"

function Download-ReleaseFile {
  param(
    [Parameter(Mandatory = $true)][string]$Uri,
    [Parameter(Mandatory = $true)][string]$OutFile
  )
  if ($Uri.StartsWith('file://')) {
    $LocalPath = [System.Uri]::new($Uri).LocalPath
    if (-not (Test-Path -LiteralPath $LocalPath -PathType Leaf)) {
      throw "Local file not found: $LocalPath"
    }
    Copy-Item -LiteralPath $LocalPath -Destination $OutFile -Force
    return
  }
  if (-not $Uri.StartsWith('https://')) {
    throw "[panyaforge] Refusing insecure download URL scheme: $Uri"
  }
  Invoke-WebRequest -Uri $Uri -OutFile $OutFile -UseBasicParsing
}

function Get-ExpectedSha256 {
  param(
    [Parameter(Mandatory = $true)][string]$SumsPath,
    [Parameter(Mandatory = $true)][string]$TargetAsset
  )
  foreach ($rawLine in (Get-Content -LiteralPath $SumsPath -Encoding UTF8)) {
    $line = $rawLine.Trim()
    if (-not $line -or $line.StartsWith('#')) { continue }
    if ($line -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
      $hash = $Matches[1].ToLowerInvariant()
      $name = $Matches[2].Trim()
      if ($name.StartsWith('./')) { $name = $name.Substring(2) }
      if (-not $name -or $name.Contains('/') -or $name.Contains('\') -or $name.Contains('..')) {
        continue
      }
      if ($name -eq $TargetAsset) {
        return $hash
      }
    }
  }
  return $null
}

function Assert-SafeZipArchive {
  param(
    [Parameter(Mandatory = $true)][string]$ZipPath,
    [Parameter(Mandatory = $true)][string]$ExtractRoot
  )
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  $ExtractFull = [System.IO.Path]::GetFullPath($ExtractRoot)
  if (-not $ExtractFull.EndsWith([System.IO.Path]::DirectorySeparatorChar)) {
    $ExtractFull += [System.IO.Path]::DirectorySeparatorChar
  }

  $zip = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
  try {
    if ($zip.Entries.Count -eq 0) {
      throw "[panyaforge] Refusing empty zip archive."
    }
    foreach ($entry in $zip.Entries) {
      $name = $entry.FullName
      if (-not $name -or $name -match '[\x00-\x1F\x7F]') {
        throw "[panyaforge] Refusing zip archive with invalid entry name."
      }
      if ($name.StartsWith('/') -or $name.StartsWith('\') -or $name -match '^[A-Za-z]:') {
        throw "[panyaforge] Refusing unsafe zip entry path: $name"
      }
      foreach ($seg in ($name -split '[/\\]')) {
        if ($seg -eq '..') {
          throw "[panyaforge] Refusing zip-slip traversal entry: $name"
        }
      }
      # Reject Unix symlinks (S_IFLNK = 0o120000 << 16 = 0xA0000000) and Windows reparse points (0x0400)
      $extAttr = [int64]([uint32]$entry.ExternalAttributes)
      if ((($extAttr -band 0xF0000000L) -eq 0xA0000000L) -or (($extAttr -band 0x0400L) -ne 0)) {
        throw "[panyaforge] Refusing symlink/reparse-point zip entry: $name"
      }
      $destFull = [System.IO.Path]::GetFullPath((Join-Path $ExtractFull $name))
      if (-not $destFull.StartsWith($ExtractFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "[panyaforge] Refusing zip entry escaping extraction directory: $name"
      }
    }
  } finally {
    $zip.Dispose()
  }
}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("panyaforge-" + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

$Installed = $false
try {
  $SumsPath = Join-Path $TmpDir 'SHA256SUMS.txt'
  $ZipPath = Join-Path $TmpDir $AssetName
  $ExtractDir = Join-Path $TmpDir 'extract'
  $Downloaded = $false

  Write-Host "[panyaforge] Downloading $SumsUrl ..."
  try {
    Download-ReleaseFile -Uri $SumsUrl -OutFile $SumsPath
    $SumsDownloaded = $true
  } catch {
    Write-Warning "[panyaforge] Refusing unverified binary: could not download SHA256SUMS.txt from $SumsUrl."
    $SumsDownloaded = $false
  }

  if ($SumsDownloaded) {
    $ExpectedHash = Get-ExpectedSha256 -SumsPath $SumsPath -TargetAsset $AssetName
    if (-not $ExpectedHash) {
      throw "[panyaforge] Refusing unverified binary: $AssetName not found in SHA256SUMS.txt."
    }

    Write-Host "[panyaforge] Downloading $Url ..."
    try {
      Download-ReleaseFile -Uri $Url -OutFile $ZipPath
      $Downloaded = $true
    } catch {
      Write-Warning "[panyaforge] Could not download $AssetName from $Url."
      $Downloaded = $false
    }
  }

  if ($Downloaded) {
    $ActualHash = (Get-FileHash -LiteralPath $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualHash -ne $ExpectedHash) {
      throw "[panyaforge] SHA-256 mismatch for $AssetName: expected $ExpectedHash, got $ActualHash. Aborting."
    }
    Write-Host "[panyaforge] Verified SHA-256 ($ActualHash)"

    New-Item -ItemType Directory -Force -Path $ExtractDir | Out-Null
    Assert-SafeZipArchive -ZipPath $ZipPath -ExtractRoot $ExtractDir

    Expand-Archive -LiteralPath $ZipPath -DestinationPath $ExtractDir -Force
    $Bin = Get-ChildItem -LiteralPath $ExtractDir -Filter 'panyaforge.exe' -Recurse -File | Select-Object -First 1
    if (-not $Bin -or (($Bin.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
      throw "[panyaforge] Verified archive did not contain a regular 'panyaforge.exe' binary."
    }
    $ExtractFull = [System.IO.Path]::GetFullPath($ExtractDir)
    if (-not $ExtractFull.EndsWith([System.IO.Path]::DirectorySeparatorChar)) {
      $ExtractFull += [System.IO.Path]::DirectorySeparatorChar
    }
    if (-not ([System.IO.Path]::GetFullPath($Bin.FullName)).StartsWith($ExtractFull, [System.StringComparison]::OrdinalIgnoreCase)) {
      throw "[panyaforge] Refusing extracted binary outside extraction directory."
    }

    Copy-Item -LiteralPath $Bin.FullName -Destination (Join-Path $InstallDir 'panyaforge.exe') -Force
    Write-Host "[panyaforge] Installed SHA-256 verified binary to $(Join-Path $InstallDir 'panyaforge.exe')"
    $Installed = $true
  }

  if (-not $Installed) {
    if ((-not $NoCargoFallback) -and (Get-Command cargo -ErrorAction SilentlyContinue)) {
      Write-Host "[panyaforge] Prebuilt release unavailable; compiling from source with cargo..."
      & cargo install --git "https://github.com/$Repo.git" --bin panyaforge --locked
      $Installed = $true
    } else {
      throw "[panyaforge] Could not download verified prebuilt binary and 'cargo' fallback is unavailable. Install Rust from https://rustup.rs then run: cargo install --locked --git https://github.com/$Repo"
    }
  }
} finally {
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $TmpDir
}

$UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if ($UserPath -notlike "*$InstallDir*") {
  [Environment]::SetEnvironmentVariable('Path', "$InstallDir;$UserPath", 'User')
  Write-Host "[panyaforge] Added $InstallDir to your User PATH (reopen terminal to apply)."
}

Write-Host ""
Write-Host "PanyaForge is ready! Just run:"
Write-Host "  panyaforge                         # Launch Studio Web UI + MCP (/mcp) + OpenAI API (/v1)"
Write-Host "  panyaforge install --all-clients   # Auto-connect Claude, Codex, Cursor, Gemini CLI"
