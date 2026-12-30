#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SELF_PATH="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"

DEFAULT_REPO="Boom-Vitt/panyaforge"
REPO="${PANYAFORGE_REPO:-${DEFAULT_REPO}}"
CACHE_ROOT="${PANYAFORGE_CACHE_DIR:-${HOME}/.cache/panyaforge}"
CACHE_BIN="${CACHE_ROOT}/bin/panyaforge"
CACHE_STAMP="${CACHE_ROOT}/bin/.version"

log_err() {
  printf '[panyaforge] %s\n' "$*" >&2
}

is_valid_repo() {
  local repo="$1"
  [[ "${repo}" =~ ^[A-Za-z0-9]([A-Za-z0-9-]{0,37}[A-Za-z0-9])?/[A-Za-z0-9_.-]{1,100}$ ]] || return 1
  [[ "${repo}" != *".."* ]] || return 1
  return 0
}

normalize_version_tag() {
  local raw="$1"
  if [[ -z "${raw}" ]]; then
    printf ''
    return 0
  fi
  if [[ "${raw}" == *".."* || "${raw}" == *"/"* || ! "${raw}" =~ ^v?[0-9A-Za-z._-]+$ ]]; then
    log_err "Invalid PANYAFORGE_VERSION value: ${raw}"
    return 1
  fi
  if [[ "${raw}" == v* ]]; then
    printf '%s' "${raw}"
  else
    printf 'v%s' "${raw}"
  fi
}

detect_target_triple() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  case "${os}/${arch}" in
    Darwin/arm64|Darwin/aarch64)
      printf 'aarch64-apple-darwin'
      ;;
    Darwin/x86_64)
      printf 'x86_64-apple-darwin'
      ;;
    Linux/x86_64|Linux/amd64)
      printf 'x86_64-unknown-linux-gnu'
      ;;
    Linux/aarch64|Linux/arm64)
      printf 'aarch64-unknown-linux-gnu'
      ;;
    *)
      log_err "Unsupported OS/arch for auto-bootstrap: ${os}/${arch}"
      return 1
      ;;
  esac
}

compute_sha256() {
  local file_path="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -- "${file_path}" | awk '{print tolower($1)}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -- "${file_path}" | awk '{print tolower($1)}'
  else
    log_err "Refusing unverified binary: neither sha256sum nor shasum is installed."
    return 1
  fi
}

extract_expected_sha256() {
  local sums_file="$1"
  local asset_name="$2"
  local line hash name

  if [[ ! -f "${sums_file}" ]]; then
    return 1
  fi

  while IFS= read -r line || [[ -n "${line}" ]]; do
    line="${line%$'\r'}"
    [[ -z "${line}" || "${line}" == \#* ]] && continue
    if [[ "${line}" =~ ^([0-9a-fA-F]{64})[[:space:]]+\*?(.+)$ ]]; then
      hash="$(printf '%s' "${BASH_REMATCH[1]}" | tr '[:upper:]' '[:lower:]')"
      name="${BASH_REMATCH[2]}"
      name="${name#./}"
      # Reject path separators or traversal in checksum filenames.
      if [[ "${name}" == *"/"* || "${name}" == *"\\"* || "${name}" == *".."* ]]; then
        continue
      fi
      if [[ "${name}" == "${asset_name}" ]]; then
        printf '%s' "${hash}"
        return 0
      fi
    fi
  done < "${sums_file}"

  return 1
}

verify_sha256_file() {
  local file_path="$1"
  local sums_file="$2"
  local asset_name="$3"
  local expected actual

  if [[ ! -f "${file_path}" ]]; then
    log_err "Checksum verification failed: file not found (${file_path})."
    return 1
  fi
  if [[ ! -f "${sums_file}" ]]; then
    log_err "Refusing unverified binary: SHA256SUMS.txt missing (${sums_file})."
    return 1
  fi

  if ! expected="$(extract_expected_sha256 "${sums_file}" "${asset_name}")"; then
    log_err "Refusing unverified binary: ${asset_name} not found in SHA256SUMS.txt."
    return 1
  fi
  if [[ ! "${expected}" =~ ^[0-9a-f]{64}$ ]]; then
    log_err "Refusing unverified binary: malformed SHA-256 entry for ${asset_name}."
    return 1
  fi

  actual="$(compute_sha256 "${file_path}")" || return 1
  if [[ ! "${actual}" =~ ^[0-9a-f]{64}$ ]]; then
    log_err "Refusing unverified binary: failed to compute SHA-256 digest."
    return 1
  fi

  if [[ "${actual}" != "${expected}" ]]; then
    log_err "SHA-256 mismatch for ${asset_name}: expected ${expected}, got ${actual}. Refusing to execute."
    return 1
  fi

  return 0
}

validate_tar_archive() {
  local archive_path="$1"
  local entry line mode_char

  local list_output verbose_output
  list_output="$(tar -tzf "${archive_path}")" || return 1
  [[ -n "${list_output}" ]] || return 1

  while IFS= read -r entry; do
    [[ -z "${entry}" ]] && continue
    if [[ "${entry}" == /* || "${entry}" == \\* || "${entry}" == ".." || "${entry}" == */.. || "${entry}" == ../* || "${entry}" == */../* ]]; then
      log_err "Refusing unsafe tar entry path: ${entry}"
      return 1
    fi
  done <<< "${list_output}"

  verbose_output="$(tar -tvzf "${archive_path}")" || return 1
  [[ -n "${verbose_output}" ]] || return 1

  while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    mode_char="${line:0:1}"
    if [[ "${mode_char}" != "-" && "${mode_char}" != "d" ]]; then
      log_err "Refusing unsafe tar entry type (${mode_char}) in archive."
      return 1
    fi
  done <<< "${verbose_output}"

  return 0
}

download_url() {
  local url="$1"
  local dest="$2"

  if [[ "${url}" == file://* ]]; then
    local src_path="${url#file://}"
    if [[ ! -f "${src_path}" ]]; then
      log_err "Download failed: local file not found (${src_path})."
      return 1
    fi
    cp -- "${src_path}" "${dest}"
    return 0
  fi

  if [[ "${url}" != https://* ]]; then
    log_err "Refusing insecure download URL scheme: ${url}"
    return 1
  fi

  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --proto '=https' --tlsv1.2 --retry 2 --connect-timeout 15 -o "${dest}" "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget -q --https-only --timeout=15 -O "${dest}" "${url}"
  else
    log_err "Cannot auto-bootstrap panyaforge: neither curl nor wget is installed."
    return 1
  fi
}

is_usable_binary() {
  local candidate="$1"
  [[ -n "${candidate}" && -f "${candidate}" && -x "${candidate}" ]] || return 1
  if [[ "${candidate}" == "${SELF_PATH}" ]]; then
    return 1
  fi
  return 0
}

cached_binary_matches() {
  is_usable_binary "${CACHE_BIN}" || return 1
  local pinned="${PANYAFORGE_VERSION:-}"
  if [[ -n "${pinned}" ]]; then
    local tag
    tag="$(normalize_version_tag "${pinned}")" || return 1
    [[ -f "${CACHE_STAMP}" ]] || return 1
    local stamp
    stamp="$(cat "${CACHE_STAMP}" 2>/dev/null || true)"
    [[ "${stamp}" == "${tag}:"* ]] || return 1
  fi
  return 0
}

_PANYAFORGE_TMP_DIR=""
cleanup_tmp_dir() {
  if [[ -n "${_PANYAFORGE_TMP_DIR:-}" && -d "${_PANYAFORGE_TMP_DIR}" ]]; then
    rm -rf -- "${_PANYAFORGE_TMP_DIR}"
    _PANYAFORGE_TMP_DIR=""
  fi
}
trap cleanup_tmp_dir EXIT

find_local_binary() {
  if is_usable_binary "${PANYAFORGE_BIN:-}"; then
    printf '%s' "${PANYAFORGE_BIN}"
    return 0
  fi

  if [[ "${PANYAFORGE_SKIP_LOCAL_SEARCH:-0}" != "1" ]]; then
    local path_bin=""
    path_bin="$(command -v panyaforge 2>/dev/null || true)"

    local candidate
    for candidate in \
      "${REPO_ROOT}/target/release/panyaforge" \
      "${REPO_ROOT}/target/debug/panyaforge" \
      "${HOME}/.local/bin/panyaforge" \
      "${HOME}/.cargo/bin/panyaforge" \
      "${path_bin}"; do
      if is_usable_binary "${candidate}"; then
        printf '%s' "${candidate}"
        return 0
      fi
    done
  fi

  if cached_binary_matches; then
    printf '%s' "${CACHE_BIN}"
    return 0
  fi

  return 1
}

bootstrap_binary() {
  local target tag version_label base_url asset_name archive_url sums_url
  local tmp_dir archive_path sums_path extract_dir extracted_bin expected_hash tmp_install

  if ! is_valid_repo "${REPO}"; then
    log_err "Refusing auto-bootstrap: invalid PANYAFORGE_REPO value '${REPO}'."
    return 1
  fi

  target="$(detect_target_triple)" || return 1
  tag="$(normalize_version_tag "${PANYAFORGE_VERSION:-}")" || return 1

  if [[ -n "${PANYAFORGE_RELEASE_BASE_URL:-}" ]]; then
    base_url="${PANYAFORGE_RELEASE_BASE_URL%/}"
    version_label="${tag:-custom}"
  elif [[ -n "${tag}" ]]; then
    base_url="https://github.com/${REPO}/releases/download/${tag}"
    version_label="${tag}"
  else
    base_url="https://github.com/${REPO}/releases/latest/download"
    version_label="latest"
  fi

  asset_name="panyaforge-${target}.tar.gz"
  archive_url="${base_url}/${asset_name}"
  sums_url="${base_url}/SHA256SUMS.txt"

  tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/panyaforge-bootstrap.XXXXXX")"
  _PANYAFORGE_TMP_DIR="${tmp_dir}"

  archive_path="${tmp_dir}/${asset_name}"
  sums_path="${tmp_dir}/SHA256SUMS.txt"
  extract_dir="${tmp_dir}/extract"

  log_err "No local panyaforge binary found; auto-bootstrapping ${asset_name} (${version_label})..."

  if ! download_url "${sums_url}" "${sums_path}"; then
    log_err "Auto-bootstrap aborted: failed to download SHA256SUMS.txt from ${sums_url}."
    cleanup_tmp_dir
    return 1
  fi

  if ! download_url "${archive_url}" "${archive_path}"; then
    log_err "Auto-bootstrap aborted: failed to download ${asset_name} from ${archive_url}."
    cleanup_tmp_dir
    return 1
  fi

  if ! verify_sha256_file "${archive_path}" "${sums_path}" "${asset_name}"; then
    cleanup_tmp_dir
    return 1
  fi
  expected_hash="$(extract_expected_sha256 "${sums_path}" "${asset_name}")"

  if ! validate_tar_archive "${archive_path}"; then
    log_err "Auto-bootstrap aborted: archive ${asset_name} failed safety validation."
    cleanup_tmp_dir
    return 1
  fi

  mkdir -p "${extract_dir}"
  if ! tar -xzf "${archive_path}" -C "${extract_dir}"; then
    log_err "Auto-bootstrap aborted: failed to extract ${asset_name}."
    cleanup_tmp_dir
    return 1
  fi

  extracted_bin="${extract_dir}/panyaforge"
  if [[ -L "${extracted_bin}" || ! -f "${extracted_bin}" ]]; then
    log_err "Auto-bootstrap aborted: verified archive did not contain regular binary 'panyaforge'."
    cleanup_tmp_dir
    return 1
  fi

  mkdir -p "$(dirname "${CACHE_BIN}")"
  tmp_install="${CACHE_BIN}.tmp.$$"
  cp -- "${extracted_bin}" "${tmp_install}"
  chmod 0755 "${tmp_install}"
  mv -f -- "${tmp_install}" "${CACHE_BIN}"
  printf '%s:%s:%s\n' "${version_label}" "${target}" "${expected_hash}" > "${CACHE_STAMP}"

  cleanup_tmp_dir
  printf '%s' "${CACHE_BIN}"
  return 0
}

resolve_binary() {
  local bin
  if bin="$(find_local_binary)"; then
    printf '%s' "${bin}"
    return 0
  fi

  if [[ "${PANYAFORGE_AUTO_BOOTSTRAP:-1}" == "0" ]]; then
    log_err "panyaforge binary not found and PANYAFORGE_AUTO_BOOTSTRAP=0. Build with: cargo build --release --bin panyaforge"
    return 1
  fi

  bootstrap_binary
}

main() {
  case "${1:-}" in
    --verify-sha256)
      if [[ $# -ne 4 ]]; then
        log_err "Usage: $0 --verify-sha256 <archive_path> <sums_file> <asset_name>"
        exit 2
      fi
      verify_sha256_file "$2" "$3" "$4"
      exit $?
      ;;
    --resolve-only)
      local resolved
      resolved="$(resolve_binary)"
      printf '%s\n' "${resolved}"
      exit 0
      ;;
    *)
      local resolved
      resolved="$(resolve_binary)"
      exec "${resolved}" mcp "$@"
      ;;
  esac
}

main "$@"
