#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

for candidate in \
  "${REPO_ROOT}/target/release/panyaforge" \
  "${REPO_ROOT}/target/debug/panyaforge" \
  "${HOME}/.local/bin/panyaforge" \
  "$(command -v panyaforge 2>/dev/null || true)"; do
  if [[ -n "${candidate}" && -x "${candidate}" ]]; then
    exec "${candidate}" mcp
  fi
done

echo "panyaforge binary not found. Build with: cargo build --release --bin panyaforge" >&2
exit 1
