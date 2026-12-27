# PanyaForge 1-line installer for Windows PowerShell
# Usage: irm https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.ps1 | iex
$ErrorActionPreference = 'Stop'

$Repo = if ($env:PANYAFORGE_REPO) { $env:PANYAFORGE_REPO } else { 'Boom-Vitt/panyaforge' }
$InstallDir = if ($env:PANYAFORGE_INSTALL_DIR) { $env:PANYAFORGE_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA 'panyaforge\bin' }
$Target = 'x86_64-pc-windows-msvc'
$Url = "https://github.com/$Repo/releases/latest/download/panyaforge-$Target.zip"

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("panyaforge-" + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

$Installed = $false
try {
  $ZipPath = Join-Path $TmpDir 'panyaforge.zip'
  Write-Host "[panyaforge] Downloading $Url ..."
  try {
    Invoke-WebRequest -Uri $Url -OutFile $ZipPath -UseBasicParsing
    Expand-Archive -Path $ZipPath -DestinationPath $TmpDir -Force
    $Bin = Get-ChildItem -Path $TmpDir -Filter 'panyaforge.exe' -Recurse | Select-Object -First 1
    if ($Bin) {
      Copy-Item -Path $Bin.FullName -Destination (Join-Path $InstallDir 'panyaforge.exe') -Force
      $Installed = $true
    }
  } catch {
    $Installed = $false
  }

  if (-not $Installed) {
    if (Get-Command cargo -ErrorAction SilentlyContinue) {
      Write-Host "[panyaforge] Prebuilt release not found yet; compiling from source with cargo..."
      & cargo install --git "https://github.com/$Repo.git" --bin panyaforge --locked
      $Installed = $true
    } else {
      Write-Error "Could not download prebuilt binary and 'cargo' is not installed. Install Rust from https://rustup.rs or run: npx panyaforge"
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
