#!/usr/bin/env sh
# PanyaForge 1-line installer for macOS & Linux
# Usage: curl -fsSL https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.sh | sh
set -eu

REPO="${PANYAFORGE_REPO:-Boom-Vitt/panyaforge}"
INSTALL_DIR="${PANYAFORGE_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${PANYAFORGE_VERSION:-latest}"

OS=$(uname -s | tr '[:upper:]' '[:lower:]')
ARCH=$(uname -m)

case "$OS" in
  darwin)
    case "$ARCH" in
      arm64|aarch64) TARGET="aarch64-apple-darwin" ;;
      x86_64|amd64)  TARGET="x86_64-apple-darwin" ;;
      *) echo "[panyaforge] Unsupported macOS arch: $ARCH" >&2; exit 1 ;;
    esac
    ;;
  linux)
    case "$ARCH" in
      x86_64|amd64)  TARGET="x86_64-unknown-linux-gnu" ;;
      aarch64|arm64) TARGET="aarch64-unknown-linux-gnu" ;;
      *) echo "[panyaforge] Unsupported Linux arch: $ARCH" >&2; exit 1 ;;
    esac
    ;;
  *)
    echo "[panyaforge] Unsupported OS: $OS (on Windows use install.ps1)" >&2
    exit 1
    ;;
esac

mkdir -p "$INSTALL_DIR"
TMPDIR=$(mktemp -d 2>/dev/null || mktemp -d -t panyaforge)
trap 'rm -rf "$TMPDIR"' EXIT

if [ "$VERSION" = "latest" ]; then
  URL="https://github.com/$REPO/releases/latest/download/panyaforge-$TARGET.tar.gz"
else
  URL="https://github.com/$REPO/releases/download/$VERSION/panyaforge-$TARGET.tar.gz"
fi

echo "[panyaforge] Installing for $TARGET -> $INSTALL_DIR/panyaforge"

DOWNLOADED=0
if command -v curl >/dev/null 2>&1; then
  if curl -fsSL "$URL" -o "$TMPDIR/panyaforge.tar.gz" 2>/dev/null; then
    DOWNLOADED=1
  fi
elif command -v wget >/dev/null 2>&1; then
  if wget -qO "$TMPDIR/panyaforge.tar.gz" "$URL" 2>/dev/null; then
    DOWNLOADED=1
  fi
fi

if [ "$DOWNLOADED" = "1" ]; then
  tar -xzf "$TMPDIR/panyaforge.tar.gz" -C "$TMPDIR"
  BIN_SRC=$(find "$TMPDIR" -type f -name panyaforge | head -n 1)
  if [ -n "$BIN_SRC" ]; then
    install -m 755 "$BIN_SRC" "$INSTALL_DIR/panyaforge"
    echo "[panyaforge] Installed prebuilt binary to $INSTALL_DIR/panyaforge"
  else
    DOWNLOADED=0
  fi
fi

if [ "$DOWNLOADED" = "0" ]; then
  if command -v cargo >/dev/null 2>&1; then
    echo "[panyaforge] Prebuilt release not found yet; compiling from source with cargo..."
    cargo install --git "https://github.com/$REPO.git" --bin panyaforge --locked --root "$HOME/.local"
  else
    echo "[panyaforge] Could not download prebuilt binary and 'cargo' is not installed." >&2
    echo "[panyaforge] Install Rust (https://rustup.rs) or run: npx panyaforge" >&2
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
