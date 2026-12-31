#!/usr/bin/env sh
# PanyaForge 1-line installer for macOS & Linux (fail-closed SHA-256 + archive safety verification)
# Usage: curl -fsSL https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.sh | sh
set -eu

REPO="${PANYAFORGE_REPO:-Boom-Vitt/panyaforge}"
INSTALL_DIR="${PANYAFORGE_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${PANYAFORGE_VERSION:-latest}"
RELEASE_BASE_URL="${PANYAFORGE_RELEASE_BASE_URL:-}"
NO_CARGO_FALLBACK="${PANYAFORGE_NO_CARGO_FALLBACK:-0}"

log_err() {
  printf '[panyaforge] %s\n' "$*" >&2
}

is_valid_repo() {
  printf '%s\n' "$1" | awk '
    BEGIN { ok = 0 }
    NR == 1 && index($0, "..") == 0 && $0 ~ /^[A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?\/[A-Za-z0-9_.-]+$/ {
      split($0, p, "/")
      if (length(p[1]) <= 39 && length(p[2]) <= 100 && p[2] != "." && p[2] != "..") ok = 1
    }
    END { exit(ok ? 0 : 1) }
  '
}

is_valid_version() {
  if [ "$1" = "latest" ]; then
    return 0
  fi
  printf '%s\n' "$1" | awk '
    BEGIN { ok = 0 }
    NR == 1 && index($0, "..") == 0 && index($0, "/") == 0 && $0 ~ /^v?[0-9A-Za-z._-]+$/ { ok = 1 }
    END { exit(ok ? 0 : 1) }
  '
}

compute_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -- "$1" | awk '{print tolower($1)}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -- "$1" | awk '{print tolower($1)}'
  elif command -v openssl >/dev/null 2>&1; then
    openssl dgst -sha256 "$1" | awk '{print tolower($NF)}'
  else
    log_err "Refusing unverified binary: neither sha256sum, shasum, nor openssl is installed."
    return 1
  fi
}

extract_expected_sha256() {
  awk -v asset="$2" '
    BEGIN { found = 0 }
    {
      sub(/\r$/, "")
      if ($0 == "" || $0 ~ /^[ \t]*#/) next
      if (match($0, /^[0-9a-fA-F]+[ \t]+/)) {
        h = $1
        if (length(h) != 64 || h !~ /^[0-9a-fA-F]+$/) next
        rest = substr($0, RLENGTH + 1)
        sub(/^\*/, "", rest)
        sub(/^\.\//, "", rest)
        if (rest == "" || index(rest, "/") > 0 || index(rest, "\\") > 0 || index(rest, "..") > 0) next
        if (rest == asset) {
          print tolower(h)
          found = 1
          exit 0
        }
      }
    }
    END { if (!found) exit 1 }
  ' "$1"
}

validate_tar_archive() {
  tar -tzf "$1" | awk '
    BEGIN { count = 0; bad = 0 }
    {
      sub(/\r$/, "")
      if ($0 == "") next
      count++
      if (substr($0, 1, 1) == "/" || substr($0, 1, 1) == "\\") bad = 1
      if (index($0, "\\") > 0) bad = 1
      if ($0 ~ /^[A-Za-z]:/) bad = 1
      if ($0 == ".." || $0 ~ /^\.\.\// || $0 ~ /\/\.\.$/ || index($0, "/../") > 0) bad = 1
      if ($0 ~ /[\001-\037\177]/) bad = 1
    }
    END { exit((count > 0 && bad == 0) ? 0 : 1) }
  ' || return 1

  tar -tvzf "$1" | awk '
    BEGIN { count = 0; bad = 0 }
    {
      if ($0 == "") next
      count++
      c = substr($0, 1, 1)
      if (c != "-" && c != "d") bad = 1
    }
    END { exit((count > 0 && bad == 0) ? 0 : 1) }
  ' || return 1

  return 0
}

download_file() {
  url="$1"
  dest="$2"
  case "$url" in
    file://*)
      src_path="${url#file://}"
      if [ ! -f "$src_path" ]; then
        return 1
      fi
      cp -- "$src_path" "$dest"
      return 0
      ;;
    https://*)
      if command -v curl >/dev/null 2>&1; then
        curl -fsSL --proto '=https' --tlsv1.2 --retry 2 --connect-timeout 15 "$url" -o "$dest" 2>/dev/null
      elif command -v wget >/dev/null 2>&1; then
        wget -q --https-only --timeout=15 -O "$dest" "$url" 2>/dev/null
      else
        log_err "Neither curl nor wget is installed."
        return 1
      fi
      ;;
    *)
      log_err "Refusing insecure download URL scheme: $url"
      return 1
      ;;
  esac
}

if ! is_valid_repo "$REPO"; then
  log_err "Invalid PANYAFORGE_REPO value: $REPO"
  exit 1
fi

if ! is_valid_version "$VERSION"; then
  log_err "Invalid PANYAFORGE_VERSION value: $VERSION"
  exit 1
fi

if [ -n "$RELEASE_BASE_URL" ]; then
  case "$RELEASE_BASE_URL" in
    https://*|file://*) ;;
    *)
      log_err "Refusing insecure PANYAFORGE_RELEASE_BASE_URL scheme: $RELEASE_BASE_URL"
      exit 1
      ;;
  esac
fi

case "$VERSION" in
  latest|v*) ;;
  *) VERSION="v$VERSION" ;;
esac

OS=$(uname -s | tr '[:upper:]' '[:lower:]')
ARCH=$(uname -m)

case "$OS" in
  darwin)
    case "$ARCH" in
      arm64|aarch64) TARGET="aarch64-apple-darwin" ;;
      x86_64|amd64)  TARGET="x86_64-apple-darwin" ;;
      *) log_err "Unsupported macOS arch: $ARCH"; exit 1 ;;
    esac
    ;;
  linux)
    case "$ARCH" in
      x86_64|amd64)  TARGET="x86_64-unknown-linux-gnu" ;;
      aarch64|arm64) TARGET="aarch64-unknown-linux-gnu" ;;
      *) log_err "Unsupported Linux arch: $ARCH"; exit 1 ;;
    esac
    ;;
  *)
    log_err "Unsupported OS: $OS (on Windows use install.ps1)"
    exit 1
    ;;
esac

mkdir -p "$INSTALL_DIR"
TMPDIR=$(mktemp -d 2>/dev/null || mktemp -d -t panyaforge)
trap 'rm -rf "$TMPDIR"' EXIT

ASSET_NAME="panyaforge-$TARGET.tar.gz"
if [ -n "$RELEASE_BASE_URL" ]; then
  BASE_URL="${RELEASE_BASE_URL%/}"
elif [ "$VERSION" = "latest" ]; then
  BASE_URL="https://github.com/$REPO/releases/latest/download"
else
  BASE_URL="https://github.com/$REPO/releases/download/$VERSION"
fi

URL="$BASE_URL/$ASSET_NAME"
SUMS_URL="$BASE_URL/SHA256SUMS.txt"
ARCHIVE_PATH="$TMPDIR/$ASSET_NAME"
SUMS_PATH="$TMPDIR/SHA256SUMS.txt"
EXTRACT_DIR="$TMPDIR/extract"

echo "[panyaforge] Installing for $TARGET -> $INSTALL_DIR/panyaforge"

DOWNLOADED=0
if download_file "$SUMS_URL" "$SUMS_PATH"; then
  if ! EXPECTED_HASH=$(extract_expected_sha256 "$SUMS_PATH" "$ASSET_NAME"); then
    log_err "Refusing unverified binary: $ASSET_NAME not found in SHA256SUMS.txt."
    exit 1
  fi
  if download_file "$URL" "$ARCHIVE_PATH"; then
    DOWNLOADED=1
  else
    log_err "Could not download $ASSET_NAME from $URL."
  fi
else
  log_err "Refusing unverified binary: could not download SHA256SUMS.txt from $SUMS_URL."
fi

if [ "$DOWNLOADED" = "1" ]; then
  ACTUAL_HASH=$(compute_sha256 "$ARCHIVE_PATH") || exit 1
  if [ "$ACTUAL_HASH" != "$EXPECTED_HASH" ]; then
    log_err "SHA-256 mismatch for $ASSET_NAME: expected $EXPECTED_HASH, got $ACTUAL_HASH. Aborting."
    exit 1
  fi
  echo "[panyaforge] Verified SHA-256 ($ACTUAL_HASH)"

  if ! validate_tar_archive "$ARCHIVE_PATH"; then
    log_err "Refusing unsafe archive $ASSET_NAME (path traversal or symlink entry detected)."
    exit 1
  fi

  mkdir -p "$EXTRACT_DIR"
  tar -xzf "$ARCHIVE_PATH" -C "$EXTRACT_DIR"
  BIN_SRC=$(find "$EXTRACT_DIR" -type f -name panyaforge | head -n 1)
  if [ -z "$BIN_SRC" ] || [ -L "$BIN_SRC" ] || [ ! -f "$BIN_SRC" ]; then
    log_err "Verified archive did not contain a regular 'panyaforge' binary."
    exit 1
  fi

  TMP_INSTALL="$INSTALL_DIR/panyaforge.tmp.$$"
  install -m 755 "$BIN_SRC" "$TMP_INSTALL"
  mv -f "$TMP_INSTALL" "$INSTALL_DIR/panyaforge"
  echo "[panyaforge] Installed SHA-256 verified binary to $INSTALL_DIR/panyaforge"
fi

if [ "$DOWNLOADED" = "0" ]; then
  if [ "$NO_CARGO_FALLBACK" != "1" ] && command -v cargo >/dev/null 2>&1; then
    echo "[panyaforge] Prebuilt release unavailable; compiling from source with cargo..."
    cargo install --git "https://github.com/$REPO.git" --bin panyaforge --locked --root "$HOME/.local"
  else
    log_err "Could not download verified prebuilt binary and 'cargo' fallback is unavailable."
    log_err "Install Rust (https://rustup.rs) then run: cargo install --locked --git https://github.com/$REPO"
    exit 1
  fi
fi

case ":$PATH:" in
  *":$INSTALL_DIR:"*) ;;
  *)
    echo ""
    echo "[panyaforge] Add this to your shell profile (~/.zshrc or ~/.bashrc):"
    echo "  export PATH=\"$INSTALL_DIR:\$PATH\""
    ;;
esac

echo ""
echo "✅ PanyaForge is ready! Just run:"
echo "  panyaforge                 # Launch Studio Web UI + MCP (/mcp) + OpenAI API (/v1)"
echo "  panyaforge install --all-clients   # Auto-connect Claude, Codex, Cursor, Gemini CLI"
