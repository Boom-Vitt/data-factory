//! GitHub Release self-updater for PanyaForge.
//!
//! Security guarantees:
//! - Hardcoded `Boom-Vitt/panyaforge` HTTPS GitHub API and release download URLs only;
//!   callers can never inject arbitrary URLs.
//! - Fails closed on missing or mismatched `SHA256SUMS.txt` checksums BEFORE extraction.
//! - Safe archive extraction inside an isolated temporary directory with strict
//!   path-traversal (`..`, absolute paths, drive prefixes) and symlink/hardlink checks.
//! - Atomic executable replacement in the same parent directory (`0755` + `rename` on Unix;
//!   running-exe rename swap with clean fallback guidance on Windows).

use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};
use tokio::sync::Mutex;
use uuid::Uuid;
use walkdir::WalkDir;

use crate::brand;

pub const GITHUB_REPO: &str = "Boom-Vitt/panyaforge";
pub const GITHUB_RELEASES_API_URL: &str =
    "https://api.github.com/repos/Boom-Vitt/panyaforge/releases/latest";
pub const GITHUB_RELEASES_PAGE_URL: &str = "https://github.com/Boom-Vitt/panyaforge/releases";
const GITHUB_DOWNLOAD_BASE_URL: &str =
    "https://github.com/Boom-Vitt/panyaforge/releases/download";

const VERSION_CACHE_TTL: Duration = Duration::from_secs(15 * 60);
const OFFLINE_CACHE_TTL: Duration = Duration::from_secs(60);
const API_TIMEOUT: Duration = Duration::from_secs(5);
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_ARCHIVE_BYTES: usize = 256 * 1024 * 1024;
const MAX_SHA256SUMS_BYTES: usize = 1024 * 1024;
const MAX_RELEASE_NOTES_CHARS: usize = 2000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetAsset {
    pub target: &'static str,
    pub asset_name: String,
    pub bin_name: &'static str,
    pub is_zip: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Option<String>,
}

impl SemVer {
    pub fn canonical_string(&self) -> String {
        match &self.pre {
            Some(pre) => format!("{}.{}.{}-{}", self.major, self.minor, self.patch, pre),
            None => format!("{}.{}.{}", self.major, self.minor, self.patch),
        }
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (&self.pre, &other.pre) {
                (None, None) => Ordering::Equal,
                (None, Some(_)) => Ordering::Greater,
                (Some(_), None) => Ordering::Less,
                (Some(a), Some(b)) => compare_prerelease(a, b),
            })
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn compare_prerelease(a: &str, b: &str) -> Ordering {
    let mut a_parts = a.split('.');
    let mut b_parts = b.split('.');
    loop {
        match (a_parts.next(), b_parts.next()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(ap), Some(bp)) => {
                let ord = match (ap.parse::<u64>(), bp.parse::<u64>()) {
                    (Ok(an), Ok(bn)) => an.cmp(&bn),
                    (Ok(_), Err(_)) => Ordering::Less,
                    (Err(_), Ok(_)) => Ordering::Greater,
                    (Err(_), Err(_)) => ap.cmp(bp),
                };
                if ord != Ordering::Equal {
                    return ord;
                }
            }
        }
    }
}

/// Parses a semantic version string such as `v0.3.1`, `0.4.0-rc.1`, or `1.2.3+build.5`.
pub fn parse_semver(raw: &str) -> Option<SemVer> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_v = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let without_build = without_v.split('+').next().unwrap_or(without_v);
    let (core, pre) = match without_build.split_once('-') {
        Some((c, p)) => {
            if p.is_empty()
                || !p
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
            {
                return None;
            }
            (c, Some(p.to_string()))
        }
        None => (without_build, None),
    };
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next()?.parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(SemVer {
        major,
        minor,
        patch,
        pre,
    })
}

/// Returns `true` strictly when `latest` is a valid semver greater than `current`.
pub fn is_newer_version(current: &str, latest: &str) -> bool {
    match (parse_semver(current), parse_semver(latest)) {
        (Some(cur), Some(lat)) => lat > cur,
        _ => false,
    }
}

/// Returns the release target asset matching the current compiled OS/architecture.
pub fn current_target_asset() -> Option<TargetAsset> {
    target_asset_for(std::env::consts::OS, std::env::consts::ARCH)
}

pub fn target_asset_for(os: &str, arch: &str) -> Option<TargetAsset> {
    let (target, ext, bin_name, is_zip) = match (os, arch) {
        ("macos", "aarch64") => ("aarch64-apple-darwin", "tar.gz", "panyaforge", false),
        ("macos", "x86_64") => ("x86_64-apple-darwin", "tar.gz", "panyaforge", false),
        ("linux", "x86_64") => ("x86_64-unknown-linux-gnu", "tar.gz", "panyaforge", false),
        ("linux", "aarch64") => ("aarch64-unknown-linux-gnu", "tar.gz", "panyaforge", false),
        ("windows", "x86_64") => ("x86_64-pc-windows-msvc", "zip", "panyaforge.exe", true),
        _ => return None,
    };
    Some(TargetAsset {
        target,
        asset_name: format!("panyaforge-{target}.{ext}"),
        bin_name,
        is_zip,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VersionInfo {
    pub current_version: String,
    pub latest_version: Option<String>,
    pub update_available: bool,
    pub release_url: String,
    pub release_notes: String,
    pub asset_name: Option<String>,
    pub can_self_update: bool,
    #[serde(default)]
    pub offline: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tag_name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UpdateResult {
    pub ok: bool,
    pub from_version: String,
    pub to_version: String,
    pub restart_required: bool,
    pub already_up_to_date: bool,
    pub release_url: String,
    pub message: String,
}

#[derive(Debug, Deserialize)]
struct GithubLatestRelease {
    tag_name: String,
    #[serde(default)]
    html_url: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
}

#[derive(Debug, Clone)]
enum UpdateEndpoints {
    Production,
    #[cfg(test)]
    TestLocal {
        api_url: String,
        download_base_url: String,
    },
}

impl UpdateEndpoints {
    fn api_url(&self) -> &str {
        match self {
            Self::Production => GITHUB_RELEASES_API_URL,
            #[cfg(test)]
            Self::TestLocal { api_url, .. } => api_url,
        }
    }

    fn download_url(&self, tag: &str, filename: &str) -> Result<String> {
        let safe_tag = validate_release_tag(tag)?;
        let safe_file = validate_asset_filename(filename)?;
        let base = match self {
            Self::Production => GITHUB_DOWNLOAD_BASE_URL,
            #[cfg(test)]
            Self::TestLocal {
                download_base_url, ..
            } => download_base_url.trim_end_matches('/'),
        };
        Ok(format!("{base}/{safe_tag}/{safe_file}"))
    }

    fn allow_http_in_redirects(&self) -> bool {
        match self {
            Self::Production => false,
            #[cfg(test)]
            Self::TestLocal { .. } => true,
        }
    }
}

#[derive(Debug, Clone)]
struct CachedVersion {
    fetched_at: Instant,
    ttl: Duration,
    info: VersionInfo,
}

pub struct UpdateManager {
    endpoints: UpdateEndpoints,
    current_version: String,
    cache: Mutex<Option<CachedVersion>>,
    update_lock: Mutex<()>,
}

impl Default for UpdateManager {
    fn default() -> Self {
        Self::new()
    }
}

impl UpdateManager {
    pub fn new() -> Self {
        Self {
            endpoints: UpdateEndpoints::Production,
            current_version: brand::VERSION.to_string(),
            cache: Mutex::new(None),
            update_lock: Mutex::new(()),
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        current_version: impl Into<String>,
        api_url: impl Into<String>,
        download_base_url: impl Into<String>,
    ) -> Self {
        Self {
            endpoints: UpdateEndpoints::TestLocal {
                api_url: api_url.into(),
                download_base_url: download_base_url.into(),
            },
            current_version: current_version.into(),
            cache: Mutex::new(None),
            update_lock: Mutex::new(()),
        }
    }

    pub fn offline_fallback_info(&self) -> VersionInfo {
        let target = current_target_asset();
        VersionInfo {
            current_version: self.current_version.clone(),
            latest_version: None,
            update_available: false,
            release_url: GITHUB_RELEASES_PAGE_URL.to_string(),
            release_notes: String::new(),
            asset_name: target.as_ref().map(|t| t.asset_name.clone()),
            can_self_update: target.is_some() && std::env::current_exe().is_ok(),
            offline: true,
            tag_name: None,
        }
    }

    /// Checks current version against the latest GitHub Release with a 15-minute
    /// in-memory cache and graceful offline fallback (never fails page load).
    pub async fn check_version(&self, force_refresh: bool) -> VersionInfo {
        if !force_refresh {
            let guard = self.cache.lock().await;
            if let Some(cached) = guard.as_ref() {
                if cached.fetched_at.elapsed() < cached.ttl {
                    return cached.info.clone();
                }
            }
        }

        let (info, ttl) = match self.fetch_latest_version_uncached().await {
            Ok(info) => (info, VERSION_CACHE_TTL),
            Err(_) => (self.offline_fallback_info(), OFFLINE_CACHE_TTL),
        };

        let mut guard = self.cache.lock().await;
        *guard = Some(CachedVersion {
            fetched_at: Instant::now(),
            ttl,
            info: info.clone(),
        });
        info
    }

    async fn fetch_latest_version_uncached(&self) -> Result<VersionInfo> {
        let client = build_http_client(API_TIMEOUT, self.endpoints.allow_http_in_redirects())?;
        let resp = client
            .get(self.endpoints.api_url())
            .header(reqwest::header::ACCEPT, "application/vnd.github+json")
            .send()
            .await
            .context("failed to reach GitHub Releases API")?;

        if !resp.status().is_success() {
            bail!("GitHub Releases API returned HTTP {}", resp.status());
        }

        let release: GithubLatestRelease = resp
            .json()
            .await
            .context("failed to parse GitHub release JSON")?;

        if release.draft || release.prerelease {
            bail!("latest release is a draft or prerelease");
        }

        let safe_tag = validate_release_tag(&release.tag_name)?;
        let parsed = parse_semver(&safe_tag)
            .ok_or_else(|| anyhow!("invalid semver tag from GitHub: {safe_tag}"))?;
        let latest_ver = parsed.canonical_string();
        let update_available = is_newer_version(&self.current_version, &latest_ver);
        let release_url = sanitize_release_url(release.html_url.as_deref(), Some(&safe_tag));
        let release_notes = truncate_notes(release.body.as_deref().unwrap_or(""));
        let target = current_target_asset();

        Ok(VersionInfo {
            current_version: self.current_version.clone(),
            latest_version: Some(latest_ver),
            update_available,
            release_url,
            release_notes,
            asset_name: target.as_ref().map(|t| t.asset_name.clone()),
            can_self_update: target.is_some() && std::env::current_exe().is_ok(),
            offline: false,
            tag_name: Some(safe_tag),
        })
    }

    /// Downloads, SHA-256 verifies, safely extracts, and atomically replaces the running
    /// `panyaforge` executable with the latest GitHub Release.
    pub async fn perform_self_update(&self) -> Result<UpdateResult> {
        let exe_path = std::env::current_exe()
            .context("failed to resolve current executable path for self-update")?;
        self.perform_self_update_into(&exe_path).await
    }

    pub(crate) async fn perform_self_update_into(&self, target_exe: &Path) -> Result<UpdateResult> {
        let _lock = self.update_lock.lock().await;

        let info = self.fetch_latest_version_uncached().await.context(
            "unable to check latest GitHub Release (offline or GitHub API unreachable)",
        )?;

        let latest_version = info
            .latest_version
            .clone()
            .ok_or_else(|| anyhow!("latest release version missing"))?;
        let tag = info
            .tag_name
            .clone()
            .ok_or_else(|| anyhow!("latest release tag missing"))?;

        if !info.update_available {
            return Ok(UpdateResult {
                ok: true,
                from_version: self.current_version.clone(),
                to_version: latest_version.clone(),
                restart_required: false,
                already_up_to_date: true,
                release_url: info.release_url,
                message: format!("PanyaForge v{} is already up to date.", self.current_version),
            });
        }

        let target = current_target_asset().ok_or_else(|| {
            anyhow!(
                "self-update is not supported for platform {}/{}; download manually from {}",
                std::env::consts::OS,
                std::env::consts::ARCH,
                info.release_url
            )
        })?;

        let sums_url = self.endpoints.download_url(&tag, "SHA256SUMS.txt")?;
        let asset_url = self.endpoints.download_url(&tag, &target.asset_name)?;

        let client = build_http_client(DOWNLOAD_TIMEOUT, self.endpoints.allow_http_in_redirects())?;

        // 1. Download SHA256SUMS.txt from the exact same release tag (fail closed if missing).
        let sums_bytes = download_capped(&client, &sums_url, MAX_SHA256SUMS_BYTES)
            .await
            .with_context(|| {
                format!(
                    "failed to download SHA256SUMS.txt for release {tag}; refusing unverified update"
                )
            })?;
        let sums_text = String::from_utf8(sums_bytes)
            .context("SHA256SUMS.txt is not valid UTF-8; refusing unverified update")?;
        let expected_sha256 = parse_sha256sums(&sums_text, &target.asset_name)?;

        // 2. Download the release archive into an isolated temp directory.
        let temp_dir = TempDirGuard::create()?;
        let archive_path = temp_dir.path().join(&target.asset_name);
        let archive_bytes = download_capped(&client, &asset_url, MAX_ARCHIVE_BYTES)
            .await
            .with_context(|| format!("failed to download release asset {}", target.asset_name))?;

        // 3. Verify exact SHA-256 hash BEFORE writing/extracting anything (fail closed!).
        verify_sha256_bytes(&archive_bytes, &expected_sha256)?;

        fs::write(&archive_path, &archive_bytes)
            .with_context(|| format!("failed to write archive to {}", archive_path.display()))?;

        // 4. Safely extract inside temp_dir with path-traversal and symlink checks.
        let extract_dir = temp_dir.path().join("extracted");
        fs::create_dir_all(&extract_dir).context("failed to create extraction temp directory")?;
        let extracted_bin = if target.is_zip {
            extract_binary_from_zip(&archive_path, &extract_dir, target.bin_name)?
        } else {
            extract_binary_from_tar_gz(&archive_path, &extract_dir, target.bin_name)?
        };

        // 5. Atomically replace the target executable.
        atomic_replace_binary(&extracted_bin, target_exe, &info.release_url)?;

        // Clear version cache so subsequent checks reflect the update cleanly.
        {
            let mut guard = self.cache.lock().await;
            *guard = None;
        }

        Ok(UpdateResult {
            ok: true,
            from_version: self.current_version.clone(),
            to_version: latest_version.clone(),
            restart_required: true,
            already_up_to_date: false,
            release_url: info.release_url,
            message: format!(
                "Updated PanyaForge from v{} to v{}. Restart PanyaForge to run the new version.",
                self.current_version, latest_version
            ),
        })
    }
}

fn build_http_client(timeout: Duration, allow_http_redirects: bool) -> Result<reqwest::Client> {
    let policy = reqwest::redirect::Policy::custom(move |attempt| {
        if attempt.previous().len() >= 5 {
            attempt.error("too many HTTP redirects")
        } else if !allow_http_redirects && attempt.url().scheme() != "https" {
            attempt.error("refusing non-HTTPS redirect during self-update")
        } else {
            attempt.follow()
        }
    });

    reqwest::Client::builder()
        .user_agent(format!("panyaforge/{}", brand::VERSION))
        .timeout(timeout)
        .connect_timeout(Duration::from_secs(5))
        .redirect(policy)
        .build()
        .context("failed to build HTTP client")
}

async fn download_capped(
    client: &reqwest::Client,
    url: &str,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    let resp = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("HTTP request failed for {url}"))?;
    if !resp.status().is_success() {
        bail!("HTTP {} while downloading {url}", resp.status());
    }
    if let Some(len) = resp.content_length() {
        if len > max_bytes as u64 {
            bail!(
                "response size {len} bytes exceeds safety limit of {max_bytes} bytes for {url}"
            );
        }
    }

    let mut out = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.with_context(|| format!("stream read failed for {url}"))?;
        if out.len().saturating_add(chunk.len()) > max_bytes {
            bail!("downloaded payload exceeds safety limit of {max_bytes} bytes for {url}");
        }
        out.extend_from_slice(&chunk);
    }
    if out.is_empty() {
        bail!("downloaded empty response from {url}");
    }
    Ok(out)
}

pub fn validate_release_tag(tag: &str) -> Result<String> {
    let trimmed = tag.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        bail!("invalid release tag length: {trimmed:?}");
    }
    if trimmed.contains("..")
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    {
        bail!("release tag contains forbidden characters: {trimmed:?}");
    }
    if parse_semver(trimmed).is_none() {
        bail!("release tag is not valid semver: {trimmed:?}");
    }
    Ok(trimmed.to_string())
}

fn validate_asset_filename(filename: &str) -> Result<String> {
    let trimmed = filename.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        bail!("invalid asset filename: {trimmed:?}");
    }
    if trimmed.contains("..")
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    {
        bail!("asset filename contains forbidden characters: {trimmed:?}");
    }
    Ok(trimmed.to_string())
}

fn sanitize_release_url(api_html_url: Option<&str>, safe_tag: Option<&str>) -> String {
    let expected_prefix = format!("https://github.com/{GITHUB_REPO}/releases/");
    if let Some(raw) = api_html_url.map(str::trim) {
        if raw.starts_with(&expected_prefix)
            && !raw.chars().any(|c| c.is_control() || c.is_whitespace())
        {
            return raw.to_string();
        }
    }
    match safe_tag {
        Some(tag) => format!("https://github.com/{GITHUB_REPO}/releases/tag/{tag}"),
        None => GITHUB_RELEASES_PAGE_URL.to_string(),
    }
}

fn truncate_notes(raw: &str) -> String {
    let trimmed = raw.trim();
    let count = trimmed.chars().count();
    if count <= MAX_RELEASE_NOTES_CHARS {
        trimmed.to_string()
    } else {
        let mut s: String = trimmed.chars().take(MAX_RELEASE_NOTES_CHARS).collect();
        s.push('…');
        s
    }
}

/// Parses standard `sha256sum` output (`<64-hex>  <filename>` or `<64-hex> *<filename>`)
/// and returns the expected lowercase 64-char SHA-256 hex digest for `expected_asset`.
/// Fails closed if the manifest is missing, malformed, ambiguous, or lacks `expected_asset`.
pub fn parse_sha256sums(content: &str, expected_asset: &str) -> Result<String> {
    let mut found: Option<String> = None;

    for (line_idx, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut split = line.splitn(2, |c: char| c.is_ascii_whitespace());
        let hash_part = split.next().unwrap_or("").trim();
        let file_part = split
            .next()
            .ok_or_else(|| anyhow!("malformed SHA256SUMS.txt entry on line {}", line_idx + 1))?
            .trim();

        if hash_part.len() != 64 || !hash_part.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!(
                "invalid SHA-256 digest in SHA256SUMS.txt on line {}",
                line_idx + 1
            );
        }

        let normalized_file = file_part
            .strip_prefix('*')
            .unwrap_or(file_part)
            .strip_prefix("./")
            .unwrap_or_else(|| file_part.strip_prefix('*').unwrap_or(file_part));

        if normalized_file == expected_asset {
            let lower_hash = hash_part.to_ascii_lowercase();
            if let Some(prev) = &found {
                if prev != &lower_hash {
                    bail!("conflicting SHA256SUMS.txt digests for asset {expected_asset}");
                }
            }
            found = Some(lower_hash);
        }
    }

    found.ok_or_else(|| {
        anyhow!(
            "asset {expected_asset:?} not found in SHA256SUMS.txt; refusing unverified binary"
        )
    })
}

/// Verifies `bytes` against a 64-char lowercase hex SHA-256 digest. Fails closed on mismatch.
pub fn verify_sha256_bytes(bytes: &[u8], expected_hex: &str) -> Result<()> {
    let expected = expected_hex.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("invalid expected SHA-256 digest");
    }
    let actual = hex::encode(Sha256::digest(bytes));
    if actual != expected {
        bail!(
            "SHA-256 checksum mismatch! expected {expected}, got {actual}; aborting update"
        );
    }
    Ok(())
}

/// Rejects path traversal (`..`), absolute paths, Windows drive prefixes, backslashes, and NUL bytes.
pub fn validate_safe_archive_path(raw: &str) -> Result<PathBuf> {
    if raw.is_empty() || raw.contains('\0') || raw.contains('\\') || raw.starts_with('/') {
        bail!("unsafe archive member path rejected: {raw:?}");
    }
    let mut clean = PathBuf::new();
    for comp in Path::new(raw).components() {
        match comp {
            Component::Normal(seg) => {
                if seg.to_string_lossy().contains(':') {
                    bail!("unsafe drive/colon component in archive path: {raw:?}");
                }
                clean.push(seg);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("path traversal detected in archive member: {raw:?}");
            }
        }
    }
    if clean.as_os_str().is_empty() {
        bail!("empty normalized archive member path: {raw:?}");
    }
    Ok(clean)
}

/// Safely extracts `bin_name` from a `.zip` archive into `extract_dir`, rejecting
/// zip-slip paths, symlinks, and oversized payloads.
pub fn extract_binary_from_zip(
    archive_path: &Path,
    extract_dir: &Path,
    bin_name: &str,
) -> Result<PathBuf> {
    let file = File::open(archive_path)
        .with_context(|| format!("failed to open zip archive {}", archive_path.display()))?;
    let mut archive = zip::ZipArchive::new(file).context("invalid zip archive")?;

    let mut extracted_bin: Option<PathBuf> = None;

    for idx in 0..archive.len() {
        let entry = archive
            .by_index(idx)
            .with_context(|| format!("failed to read zip entry #{idx}"))?;

        let raw_name = entry
            .name()
            .with_context(|| format!("invalid zip entry name #{idx}"))?
            .into_owned();
        if entry.is_symlink() {
            bail!("refusing zip archive containing symlink entry: {raw_name:?}");
        }
        if let Some(mode) = entry.unix_mode() {
            if (mode & 0o170000) == 0o120000 {
                bail!("refusing zip archive containing unix symlink entry: {raw_name:?}");
            }
        }
        if entry.enclosed_name().is_none() {
            bail!("zip-slip path rejected in archive: {raw_name:?}");
        }
        let safe_rel = validate_safe_archive_path(&raw_name)?;

        if entry.is_dir() {
            continue;
        }
        if safe_rel.file_name() != Some(OsStr::new(bin_name)) {
            continue;
        }

        let dest_path = extract_dir.join(bin_name);
        let mut limited = entry.take((MAX_ARCHIVE_BYTES as u64) + 1);
        let mut buf = Vec::new();
        limited
            .read_to_end(&mut buf)
            .context("failed to read binary from zip archive")?;
        if buf.len() > MAX_ARCHIVE_BYTES {
            bail!("extracted binary exceeds safety size limit ({MAX_ARCHIVE_BYTES} bytes)");
        }
        if buf.is_empty() {
            bail!("extracted binary {bin_name:?} is empty");
        }
        fs::write(&dest_path, &buf)
            .with_context(|| format!("failed to write extracted binary {}", dest_path.display()))?;
        extracted_bin = Some(dest_path);
    }

    let bin = extracted_bin
        .ok_or_else(|| anyhow!("binary {bin_name:?} not found inside downloaded zip archive"))?;
    verify_extracted_inside_dir(&bin, extract_dir)
}

/// Safely extracts `bin_name` from a `.tar.gz` archive into `extract_dir` after
/// inspecting every archive entry for path traversal, symlinks, and hardlinks.
pub fn extract_binary_from_tar_gz(
    archive_path: &Path,
    extract_dir: &Path,
    bin_name: &str,
) -> Result<PathBuf> {
    // 1. Inspect entry types via `tar -tvzf` (reject symlinks, hardlinks, devices, FIFOs).
    let verbose = Command::new("tar")
        .arg("-tvzf")
        .arg(archive_path)
        .output()
        .context("failed to execute `tar -tvzf` to inspect release archive")?;
    if !verbose.status.success() {
        let stderr = String::from_utf8_lossy(&verbose.stderr);
        bail!("failed to inspect tar.gz archive: {}", stderr.trim());
    }
    let verbose_text = String::from_utf8(verbose.stdout)
        .context("tar -tvzf output contained invalid UTF-8")?;
    for raw_line in verbose_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let first = line.chars().next().unwrap_or('?');
        if first != '-' && first != 'd' {
            bail!("refusing tar.gz archive with non-regular member (type '{first}'): {line}");
        }
        if line.contains(" -> ") || line.contains(" link to ") {
            bail!("refusing tar.gz archive with link member: {line}");
        }
    }

    // 2. Inspect exact paths via `tar -tzf` (reject `..`, absolute paths, drive prefixes).
    let list = Command::new("tar")
        .arg("-tzf")
        .arg(archive_path)
        .output()
        .context("failed to execute `tar -tzf` to list release archive")?;
    if !list.status.success() {
        let stderr = String::from_utf8_lossy(&list.stderr);
        bail!("failed to list tar.gz archive: {}", stderr.trim());
    }
    let list_text =
        String::from_utf8(list.stdout).context("tar -tzf output contained invalid UTF-8")?;
    let mut found_bin_member = false;
    for raw_line in list_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line == "." || line == "./" {
            continue;
        }
        let normalized_entry = line.trim_end_matches('/');
        if normalized_entry.is_empty() || normalized_entry == "." {
            continue;
        }
        let safe_rel = validate_safe_archive_path(normalized_entry)?;
        if safe_rel.file_name() == Some(OsStr::new(bin_name)) {
            found_bin_member = true;
        }
    }
    if !found_bin_member {
        bail!("binary {bin_name:?} not found inside downloaded tar.gz archive");
    }

    // 3. Extract into isolated temp directory.
    let extract = Command::new("tar")
        .arg("-xzf")
        .arg(archive_path)
        .arg("-C")
        .arg(extract_dir)
        .output()
        .context("failed to execute `tar -xzf` to extract release archive")?;
    if !extract.status.success() {
        let stderr = String::from_utf8_lossy(&extract.stderr);
        bail!("failed to extract tar.gz archive: {}", stderr.trim());
    }

    // 4. Post-extraction audit: reject any symlink anywhere in extract_dir and verify containment.
    let mut found_path: Option<PathBuf> = None;
    for entry in WalkDir::new(extract_dir).follow_links(false) {
        let entry = entry.context("failed to walk extracted archive directory")?;
        let meta = fs::symlink_metadata(entry.path()).with_context(|| {
            format!("failed to stat extracted entry {}", entry.path().display())
        })?;
        if meta.file_type().is_symlink() {
            bail!(
                "refusing extracted symlink in update archive: {}",
                entry.path().display()
            );
        }
        if meta.is_file() && entry.file_name() == OsStr::new(bin_name) {
            if meta.len() == 0 || meta.len() > MAX_ARCHIVE_BYTES as u64 {
                bail!("extracted binary has invalid size ({} bytes)", meta.len());
            }
            found_path = Some(entry.into_path());
        }
    }

    let bin = found_path
        .ok_or_else(|| anyhow!("extracted binary {bin_name:?} not found after extraction"))?;
    verify_extracted_inside_dir(&bin, extract_dir)
}

fn verify_extracted_inside_dir(bin: &Path, extract_dir: &Path) -> Result<PathBuf> {
    let meta = fs::symlink_metadata(bin)
        .with_context(|| format!("failed to inspect extracted binary {}", bin.display()))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        bail!("extracted target is not a regular file: {}", bin.display());
    }
    let canon_dir = fs::canonicalize(extract_dir)
        .with_context(|| format!("failed to canonicalize {}", extract_dir.display()))?;
    let canon_bin = fs::canonicalize(bin)
        .with_context(|| format!("failed to canonicalize {}", bin.display()))?;
    if !canon_bin.starts_with(&canon_dir) {
        bail!(
            "extracted binary escapes temp directory: {}",
            canon_bin.display()
        );
    }
    Ok(canon_bin)
}

/// Atomically replaces `target_exe` with `new_binary`.
///
/// - Unix: stages a temp file inside the target binary's directory, sets `0755`,
///   and atomically swaps via `fs::rename`.
/// - Windows: stages in the same directory and swaps the running `.exe` via a `.exe.old`
///   backup rename, or returns a clear fallback instruction if locked.
pub fn atomic_replace_binary(
    new_binary: &Path,
    target_exe: &Path,
    release_url: &str,
) -> Result<()> {
    let resolved_target = fs::canonicalize(target_exe).unwrap_or_else(|_| target_exe.to_path_buf());
    let parent_dir = resolved_target.parent().ok_or_else(|| {
        anyhow!(
            "cannot determine parent directory of executable {}",
            resolved_target.display()
        )
    })?;

    let staged_path = parent_dir.join(format!(".panyaforge-update-{}.tmp", Uuid::new_v4()));

    // Copy into staged path in the SAME directory so rename is atomic on the same filesystem.
    let copy_res = (|| -> Result<()> {
        let mut src = File::open(new_binary).with_context(|| {
            format!("failed to open extracted binary {}", new_binary.display())
        })?;
        let mut dst = File::create(&staged_path).with_context(|| {
            format!(
                "cannot write staged update in {} (check write permissions or download from {release_url})",
                parent_dir.display()
            )
        })?;
        std::io::copy(&mut src, &mut dst).context("failed to stage new binary")?;
        dst.flush().context("failed to flush staged binary")?;
        dst.sync_all().context("failed to sync staged binary")?;
        Ok(())
    })();

    if let Err(err) = copy_res {
        let _ = fs::remove_file(&staged_path);
        return Err(err);
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(err) = fs::set_permissions(&staged_path, fs::Permissions::from_mode(0o755)) {
            let _ = fs::remove_file(&staged_path);
            return Err(err).context("failed to chmod 0755 staged binary");
        }
        if let Err(err) = fs::rename(&staged_path, &resolved_target) {
            let _ = fs::remove_file(&staged_path);
            return Err(err).with_context(|| {
                format!(
                    "failed to atomically replace {} (check directory permissions or update manually from {release_url})",
                    resolved_target.display()
                )
            });
        }
        Ok(())
    }

    #[cfg(windows)]
    {
        let backup_path = resolved_target.with_extension("exe.old");
        let _ = fs::remove_file(&backup_path);
        if resolved_target.exists() {
            if let Err(err) = fs::rename(&resolved_target, &backup_path) {
                let _ = fs::remove_file(&staged_path);
                bail!(
                    "Windows could not move the running executable ({err}). Stop PanyaForge, run `panyaforge update` in your terminal, or download the release from {release_url}"
                );
            }
        }
        if let Err(err) = fs::rename(&staged_path, &resolved_target) {
            let _ = fs::rename(&backup_path, &resolved_target);
            let _ = fs::remove_file(&staged_path);
            bail!(
                "Windows could not swap the updated executable ({err}). Stop PanyaForge, run `panyaforge update` in your terminal, or download the release from {release_url}"
            );
        }
        Ok(())
    }
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn create() -> Result<Self> {
        let dir = std::env::temp_dir().join(format!("panyaforge-update-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create temp dir {}", dir.display()))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::Path as AxumPath;
    use axum::http::StatusCode;
    use axum::routing::get;
    use axum::{Json, Router};
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use std::sync::Arc;
    use tokio::net::TcpListener;

    #[test]
    fn test_semver_parsing_and_comparison() {
        assert!(is_newer_version("0.3.0", "0.3.1"));
        assert!(is_newer_version("0.3.0", "v0.3.1"));
        assert!(is_newer_version("0.3.0", "0.4.0"));
        assert!(is_newer_version("0.3.0", "1.0.0"));
        assert!(is_newer_version("0.9.9", "0.10.0"));
        assert!(is_newer_version("0.3.0-rc.1", "0.3.0"));
        assert!(is_newer_version("0.3.0-alpha.2", "0.3.0-alpha.10"));
        assert!(is_newer_version("0.3.0-alpha.1", "0.3.0-beta.1"));

        assert!(!is_newer_version("0.3.0", "0.3.0"));
        assert!(!is_newer_version("v0.3.0", "0.3.0"));
        assert!(!is_newer_version("0.3.1", "0.3.0"));
        assert!(!is_newer_version("1.0.0", "0.99.99"));
        assert!(!is_newer_version("0.3.0", "0.3.0-rc.1"));
        assert!(!is_newer_version("0.3.0", "not-a-version"));
        assert!(!is_newer_version("bad", "0.3.1"));
        assert!(parse_semver("0.3.0+meta").is_some());
        assert!(parse_semver("0.3").is_none());
        assert!(parse_semver("0.3.0.1").is_none());
    }

    #[test]
    fn test_sha256sums_parsing_and_mismatch_rejection() {
        let sample_bytes = b"panyaforge-release-binary-payload";
        let valid_hash = hex::encode(Sha256::digest(sample_bytes));
        let other_hash = "0".repeat(64);
        let sums = format!(
            "# checksums\n\
             {other_hash}  panyaforge-aarch64-apple-darwin.tar.gz\n\
             {valid_hash}  panyaforge-x86_64-unknown-linux-gnu.tar.gz\n\
             {other_hash} *./panyaforge-x86_64-pc-windows-msvc.zip\n"
        );

        let parsed = parse_sha256sums(&sums, "panyaforge-x86_64-unknown-linux-gnu.tar.gz")
            .expect("should find matching linux asset");
        assert_eq!(parsed, valid_hash);

        let parsed_win = parse_sha256sums(&sums, "panyaforge-x86_64-pc-windows-msvc.zip")
            .expect("should parse binary-mode *./ prefix");
        assert_eq!(parsed_win, other_hash);

        verify_sha256_bytes(sample_bytes, &parsed).expect("valid payload must verify");

        // Tampered bytes must be rejected (fail closed)
        let mismatch = verify_sha256_bytes(b"tampered-payload", &parsed);
        assert!(mismatch.is_err(), "mismatched SHA-256 must fail closed");

        // Missing asset in SHA256SUMS.txt must fail closed
        let missing = parse_sha256sums(&sums, "panyaforge-nonexistent.tar.gz");
        assert!(missing.is_err(), "missing asset entry must fail closed");

        // Malformed digest length must fail closed
        let bad_len = parse_sha256sums("deadbeef  panyaforge-x86_64-unknown-linux-gnu.tar.gz", "panyaforge-x86_64-unknown-linux-gnu.tar.gz");
        assert!(bad_len.is_err(), "short hex digest must fail closed");

        // Conflicting duplicate entries must fail closed
        let conflicting = format!(
            "{valid_hash}  panyaforge-x86_64-unknown-linux-gnu.tar.gz\n\
             {other_hash}  panyaforge-x86_64-unknown-linux-gnu.tar.gz\n"
        );
        assert!(
            parse_sha256sums(&conflicting, "panyaforge-x86_64-unknown-linux-gnu.tar.gz").is_err(),
            "conflicting duplicate hashes must fail closed"
        );
    }

    #[test]
    fn test_validate_safe_archive_path_rejects_traversal() {
        assert!(validate_safe_archive_path("panyaforge").is_ok());
        assert!(validate_safe_archive_path("./panyaforge").is_ok());
        assert!(validate_safe_archive_path("bin/panyaforge").is_ok());

        for bad in [
            "../panyaforge",
            "a/../../panyaforge",
            "/etc/passwd",
            "\\windows\\system32\\cmd.exe",
            "C:panyaforge.exe",
            "",
            "bad\0name",
        ] {
            assert!(
                validate_safe_archive_path(bad).is_err(),
                "expected unsafe path {bad:?} to be rejected"
            );
        }
    }

    #[test]
    fn test_zip_extraction_rejects_zip_slip_and_symlinks() {
        let tmp = tempfile::tempdir().unwrap();
        let extract_dir = tmp.path().join("out");
        fs::create_dir_all(&extract_dir).unwrap();

        // 1. Zip-slip entry (`../evil`)
        let bad_zip = tmp.path().join("slip.zip");
        {
            let f = File::create(&bad_zip).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("../evil", opts).unwrap();
            zw.write_all(b"evil").unwrap();
            zw.finish().unwrap();
        }
        assert!(
            extract_binary_from_zip(&bad_zip, &extract_dir, "panyaforge.exe").is_err(),
            "zip-slip archive must be rejected"
        );

        // 2. Valid zip archive extracts cleanly
        let good_zip = tmp.path().join("good.zip");
        {
            let f = File::create(&good_zip).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("panyaforge.exe", opts).unwrap();
            zw.write_all(b"MZ-fake-binary-bytes").unwrap();
            zw.finish().unwrap();
        }
        let extracted = extract_binary_from_zip(&good_zip, &extract_dir, "panyaforge.exe")
            .expect("valid zip should extract");
        assert_eq!(fs::read(&extracted).unwrap(), b"MZ-fake-binary-bytes");
    }

    #[cfg(unix)]
    #[test]
    fn test_tar_gz_rejects_symlinks_and_atomic_replace_works() {
        let tmp = tempfile::tempdir().unwrap();

        // Build a malicious tar.gz containing a symlink
        let sym_src = tmp.path().join("sym_src");
        fs::create_dir_all(&sym_src).unwrap();
        std::os::unix::fs::symlink("/etc/passwd", sym_src.join("panyaforge")).unwrap();
        let sym_tar = tmp.path().join("symlink.tar.gz");
        let status = Command::new("tar")
            .arg("-czf")
            .arg(&sym_tar)
            .arg("-C")
            .arg(&sym_src)
            .arg("panyaforge")
            .status()
            .unwrap();
        assert!(status.success());

        let extract_dir = tmp.path().join("extract_sym");
        fs::create_dir_all(&extract_dir).unwrap();
        assert!(
            extract_binary_from_tar_gz(&sym_tar, &extract_dir, "panyaforge").is_err(),
            "tar.gz containing symlink must be rejected"
        );

        // Build a valid tar.gz and verify extraction + atomic replacement
        let ok_src = tmp.path().join("ok_src");
        fs::create_dir_all(&ok_src).unwrap();
        fs::write(ok_src.join("panyaforge"), b"#!/bin/sh\necho v0.4.0\n").unwrap();
        let ok_tar = tmp.path().join("ok.tar.gz");
        let status = Command::new("tar")
            .arg("-czf")
            .arg(&ok_tar)
            .arg("-C")
            .arg(&ok_src)
            .arg("panyaforge")
            .status()
            .unwrap();
        assert!(status.success());

        let ok_extract = tmp.path().join("extract_ok");
        fs::create_dir_all(&ok_extract).unwrap();
        let extracted = extract_binary_from_tar_gz(&ok_tar, &ok_extract, "panyaforge")
            .expect("valid tar.gz must extract");

        let fake_exe = tmp.path().join("installed-panyaforge");
        fs::write(&fake_exe, b"old-binary").unwrap();
        atomic_replace_binary(&extracted, &fake_exe, GITHUB_RELEASES_PAGE_URL)
            .expect("atomic replacement must succeed");
        assert_eq!(fs::read(&fake_exe).unwrap(), b"#!/bin/sh\necho v0.4.0\n");

        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&fake_exe).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o755);
    }

    #[tokio::test]
    async fn test_offline_graceful_fallback_never_fails() {
        // Bind and immediately drop a loopback port so connection is refused offline.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);

        let mgr = UpdateManager::for_test(
            "0.3.0",
            format!("http://{addr}/releases/latest"),
            format!("http://{addr}/download"),
        );

        let info = mgr.check_version(true).await;
        assert_eq!(info.current_version, "0.3.0");
        assert_eq!(info.latest_version, None);
        assert!(!info.update_available);
        assert!(info.offline);
        assert_eq!(info.release_url, GITHUB_RELEASES_PAGE_URL);
    }

    #[tokio::test]
    async fn test_version_cache_and_mock_self_update_end_to_end() {
        let Some(target) = current_target_asset() else {
            return;
        };

        let tmp = tempfile::tempdir().unwrap();
        let payload_dir = tmp.path().join("payload");
        fs::create_dir_all(&payload_dir).unwrap();
        fs::write(payload_dir.join(target.bin_name), b"NEW-BINARY-V0.9.0").unwrap();

        let archive_path = tmp.path().join(&target.asset_name);
        if target.is_zip {
            let f = File::create(&archive_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            zw.start_file(target.bin_name, zip::write::SimpleFileOptions::default())
                .unwrap();
            zw.write_all(b"NEW-BINARY-V0.9.0").unwrap();
            zw.finish().unwrap();
        } else {
            let status = Command::new("tar")
                .arg("-czf")
                .arg(&archive_path)
                .arg("-C")
                .arg(&payload_dir)
                .arg(target.bin_name)
                .status()
                .unwrap();
            assert!(status.success());
        }

        let archive_bytes = Arc::new(fs::read(&archive_path).unwrap());
        let expected_sha = hex::encode(Sha256::digest(&*archive_bytes));
        let sums_body = Arc::new(format!("{expected_sha}  {}\n", target.asset_name));
        let asset_name = Arc::new(target.asset_name.clone());
        let hits = Arc::new(AtomicUsize::new(0));

        let hits_clone = Arc::clone(&hits);
        let archive_clone = Arc::clone(&archive_bytes);
        let sums_clone = Arc::clone(&sums_body);
        let asset_name_clone = Arc::clone(&asset_name);

        let app = Router::new()
            .route(
                "/api/releases/latest",
                get(move || {
                    let hits = Arc::clone(&hits_clone);
                    async move {
                        hits.fetch_add(1, AtomicOrdering::SeqCst);
                        Json(json!({
                            "tag_name": "v0.9.0",
                            "html_url": "https://github.com/Boom-Vitt/panyaforge/releases/tag/v0.9.0",
                            "body": "Release v0.9.0 notes",
                            "draft": false,
                            "prerelease": false
                        }))
                    }
                }),
            )
            .route(
                "/download/{tag}/{file}",
                get(move |AxumPath((tag, file)): AxumPath<(String, String)>| {
                    let archive = Arc::clone(&archive_clone);
                    let sums = Arc::clone(&sums_clone);
                    let expected_asset = Arc::clone(&asset_name_clone);
                    async move {
                        if tag != "v0.9.0" {
                            return (StatusCode::NOT_FOUND, Vec::new());
                        }
                        if file == "SHA256SUMS.txt" {
                            (StatusCode::OK, sums.as_bytes().to_vec())
                        } else if file == *expected_asset {
                            (StatusCode::OK, archive.as_ref().clone())
                        } else {
                            (StatusCode::NOT_FOUND, Vec::new())
                        }
                    }
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mgr = UpdateManager::for_test(
            "0.3.0",
            format!("http://{addr}/api/releases/latest"),
            format!("http://{addr}/download"),
        );

        // First check fetches from API; second check hits 15-min cache.
        let v1 = mgr.check_version(false).await;
        let v2 = mgr.check_version(false).await;
        assert_eq!(hits.load(AtomicOrdering::SeqCst), 1, "expected cache hit");
        assert_eq!(v1, v2);
        assert!(v1.update_available);
        assert_eq!(v1.latest_version.as_deref(), Some("0.9.0"));
        assert!(!v1.offline);

        // Self-update into a fake installed binary verifies SHA-256, extracts, and atomically replaces.
        let fake_exe = tmp.path().join("panyaforge-installed");
        fs::write(&fake_exe, b"OLD-BINARY-V0.3.0").unwrap();
        let res = mgr.perform_self_update_into(&fake_exe).await.unwrap();
        assert!(res.ok);
        assert_eq!(res.from_version, "0.3.0");
        assert_eq!(res.to_version, "0.9.0");
        assert!(res.restart_required);
        assert_eq!(fs::read(&fake_exe).unwrap(), b"NEW-BINARY-V0.9.0");

        server.abort();
    }
}
