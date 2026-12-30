//! Pure-Rust Hybrid Vector & Embedding Engine for PanyaForge RAG.
//!
//! Provides deterministic offline signed feature hashing (`local_hash`) over both
//! tokenizer output (`tokenize_with_ngrams`) and NFC-normalized character 3/4-grams,
//! plus optional OpenAI-compatible remote embeddings (`openai_compat`) with automatic
//! fallback to `local_hash`.

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use reqwest::Url;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::ErrorKind;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::PathBuf;
use std::time::Duration;
use unicode_normalization::UnicodeNormalization;

use crate::brain::types::{BrainChunk, EmbeddingConfig, RetrievalMode};
use crate::config::{atomic_write, StorePaths};
use crate::rag::tokenizer::tokenize_with_ngrams;

const MIN_DIM: usize = 32;
const MAX_DIM: usize = 2048;
pub const MAX_OPENAI_COMPAT_DIM: usize = 8192;
const DEFAULT_DIM: usize = 256;

const TOKEN_WEIGHT: f64 = 1.0;
const CHAR_NGRAM_WEIGHT: f64 = 0.5;

const LOCAL_PROVIDER: &str = "local_hash";
const OPENAI_COMPAT_PROVIDER: &str = "openai_compat";
const DEFAULT_OPENAI_EMBED_MODEL: &str = "text-embedding-3-small";
const ALLOW_REMOTE_EMBEDDINGS_ENV: &str = "PANYAFORGE_ALLOW_REMOTE_EMBEDDINGS";
const EMBEDDING_CONFIG_FILENAME: &str = "embedding_config.json";
const ENV_EMBED_PROVIDER: &str = "PANYAFORGE_EMBEDDING_PROVIDER";
const ENV_EMBED_ENDPOINT: &str = "PANYAFORGE_EMBEDDING_ENDPOINT";
const ENV_EMBED_ENDPOINT_URL: &str = "PANYAFORGE_EMBEDDING_ENDPOINT_URL";
const ENV_EMBED_MODEL: &str = "PANYAFORGE_EMBEDDING_MODEL";
const ENV_EMBED_API_KEY_ENV: &str = "PANYAFORGE_EMBEDDING_API_KEY_ENV";
const ENV_EMBED_DIM: &str = "PANYAFORGE_EMBEDDING_DIM";

const BLOCKED_METADATA_HOSTS: &[&str] = &[
    "metadata",
    "metadata.google.internal",
    "metadata.goog",
    "instance-data",
    "instance-data.ec2.internal",
    "metadata.azure.internal",
    "metadata.tencentyun.com",
    "metadata.aliyun.internal",
];

const EMBED_BATCH_SIZE: usize = 32;
const EMBED_TIMEOUT_SECS: u64 = 15;

const FNV_OFFSET_BUCKET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_OFFSET_SIGN: u64 = 0x8422_2325_cbf2_9ce4;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Return the canonical on-disk path for the serialized vector index.
pub fn vector_index_path(paths: &StorePaths) -> PathBuf {
    paths.rag.join("vectors.json")
}

/// Return the canonical on-disk path for the persisted non-secret embedding config.
pub fn embedding_config_path(paths: &StorePaths) -> PathBuf {
    paths.rag.join(EMBEDDING_CONFIG_FILENAME)
}

/// Deterministic, zero-dependency, offline embedding using Weinberger signed
/// feature hashing over both `tokenize_with_ngrams(text)` tokens (weight 1.0)
/// and NFC-normalized lowercased character 3-grams and 4-grams (weight 0.5).
///
/// Output length is clamped to `[32, 2048]` and L2-normalized to unit length
/// (or all zeros for empty/whitespace-only input).
pub fn embed_local_hash(text: &str, dim: usize) -> Vec<f32> {
    let dim = dim.clamp(MIN_DIM, MAX_DIM);
    let mut acc = vec![0.0_f64; dim];
    let nfc_text: String = text.nfc().collect();

    for token in tokenize_with_ngrams(&nfc_text) {
        let tok: &str = token.as_ref();
        if !tok.is_empty() {
            let (h_bucket, sign) = hash_bytes_dual(b"tok:", tok.as_bytes());
            let idx = (h_bucket % (dim as u64)) as usize;
            acc[idx] += sign * TOKEN_WEIGHT;
        }
    }

    let chars = normalized_chars(&nfc_text);
    for window in chars.windows(3) {
        let (h_bucket, sign) = hash_chars_dual(b"cg3:", window);
        let idx = (h_bucket % (dim as u64)) as usize;
        acc[idx] += sign * CHAR_NGRAM_WEIGHT;
    }
    for window in chars.windows(4) {
        let (h_bucket, sign) = hash_chars_dual(b"cg4:", window);
        let idx = (h_bucket % (dim as u64)) as usize;
        acc[idx] += sign * CHAR_NGRAM_WEIGHT;
    }

    let norm_sq: f64 = acc.iter().map(|&v| v * v).sum();
    if norm_sq <= f64::MIN_POSITIVE || !norm_sq.is_finite() {
        return vec![0.0_f32; dim];
    }
    let inv_norm = norm_sq.sqrt().recip();
    acc.into_iter().map(|v| (v * inv_norm) as f32).collect()
}

/// Safe cosine similarity between two `f32` vectors.
///
/// Returns `0.0` for empty vectors, mismatched lengths, zero vectors, or
/// non-finite values. Always returns a finite value clamped to `[-1.0, 1.0]`.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }

    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        if !xf.is_finite() || !yf.is_finite() {
            return 0.0;
        }
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }

    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= f64::MIN_POSITIVE || !denom.is_finite() {
        return 0.0;
    }

    let sim = dot / denom;
    if !sim.is_finite() {
        return 0.0;
    }
    sim.clamp(-1.0, 1.0)
}

/// Symmetrically quantize a `f32` embedding vector to `i8` (`[-127, 127]`),
/// returning `(quantized, scale)` where `vec[i] ≈ f32::from(quantized[i]) * scale`.
///
/// Provides a 4x memory reduction over `f32`. Empty, all-zero, or non-finite
/// inputs safely return zeroed `i8` values with scale `0.0`.
pub fn quantize_i8(vec: &[f32]) -> (Vec<i8>, f32) {
    if vec.is_empty() || !vec.iter().all(|v| v.is_finite()) {
        return (vec![0_i8; vec.len()], 0.0);
    }

    let max_abs = vec.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
    if max_abs <= f32::MIN_POSITIVE {
        return (vec![0_i8; vec.len()], 0.0);
    }

    let scale = max_abs / 127.0_f32;
    let inv_scale = 127.0_f64 / f64::from(max_abs);
    let quantized = vec
        .iter()
        .map(|&v| (f64::from(v) * inv_scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (quantized, scale)
}

/// Fast integer-accumulated cosine similarity between two `i8`-quantized vectors.
///
/// Returns `0.0` for empty vectors, mismatched lengths, or zero vectors.
/// Always returns a finite value clamped to `[-1.0, 1.0]`.
pub fn cosine_i8(a: &[i8], b: &[i8]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }

    let mut dot: i64 = 0;
    let mut norm_a: i64 = 0;
    let mut norm_b: i64 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xi = i64::from(x);
        let yi = i64::from(y);
        dot += xi * yi;
        norm_a += xi * xi;
        norm_b += yi * yi;
    }

    if norm_a == 0 || norm_b == 0 {
        return 0.0;
    }

    let denom = (norm_a as f64).sqrt() * (norm_b as f64).sqrt();
    if denom <= f64::MIN_POSITIVE || !denom.is_finite() {
        return 0.0;
    }

    let sim = (dot as f64) / denom;
    if !sim.is_finite() {
        return 0.0;
    }
    sim.clamp(-1.0, 1.0)
}

/// Compute the L2-normalized centroid vector across a cluster of embeddings.
///
/// Returns an empty `Vec` when `vectors` is empty or contains only empty slices.
/// Vectors whose length does not match the first non-empty vector or that contain
/// non-finite values are skipped. Returns an all-zero vector of the target
/// dimensionality if no valid vectors remain or their sum cancels to zero.
pub fn centroid(vectors: &[&[f32]]) -> Vec<f32> {
    let Some(dim) = vectors.iter().map(|v| v.len()).find(|&len| len > 0) else {
        return Vec::new();
    };

    let mut acc = vec![0.0_f64; dim];
    for vec in vectors {
        if vec.len() != dim || !vec.iter().all(|v| v.is_finite()) {
            continue;
        }
        for (slot, &val) in acc.iter_mut().zip(vec.iter()) {
            *slot += f64::from(val);
        }
    }

    let norm_sq: f64 = acc.iter().map(|&v| v * v).sum();
    if norm_sq <= f64::MIN_POSITIVE || !norm_sq.is_finite() {
        return vec![0.0_f32; dim];
    }

    let inv_norm = norm_sq.sqrt().recip();
    acc.into_iter().map(|v| (v * inv_norm) as f32).collect()
}

/// Validate and normalize a remote OpenAI-compatible embedding endpoint URL.
///
/// Enforces:
/// - `http` or `https` scheme only (explicit `http://` or `https://` authority)
/// - No embedded credentials (`username` / `password` / `@`), backslashes, percent-encoding,
///   query, fragment, whitespace, or control chars
/// - Loopback-only hosts (`localhost`, `127.0.0.0/8`, `::1`, `::ffff:127.0.0.1`) unless
///   `allow_remote` is `true` (controlled at runtime via `PANYAFORGE_ALLOW_REMOTE_EMBEDDINGS=1`)
/// - Rejects non-canonical / alternate IPv4 encodings (decimal integer, hex, octal, short IPv4)
/// - Always blocks cloud metadata, private, link-local, CGNAT, ULA, unspecified, multicast,
///   broadcast, and internal/local targets (`169.254.0.0/16`, `100.64.0.0/10`, `10.0.0.0/8`,
///   `172.16.0.0/12`, `192.168.0.0/16`, `0.0.0.0/8`, `224.0.0.0/4`, `240.0.0.0/4`, `::`,
///   `fe80::/10`, `fec0::/10`, `fc00::/7`, `ff00::/8`, IPv4-mapped/compatible/NAT64 equivalents,
///   and metadata / `*.internal` / `*.local` hostnames) even when `allow_remote` is `true`.
pub fn validate_embedding_endpoint(url: &str, allow_remote: bool) -> Result<String> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        bail!("embedding endpoint URL cannot be empty");
    }
    if trimmed
        .chars()
        .any(|c| c.is_control() || c.is_whitespace())
    {
        bail!("embedding endpoint URL must not contain control or whitespace characters");
    }

    let parsed = Url::parse(trimmed)
        .with_context(|| format!("invalid embedding endpoint URL: {trimmed:?}"))?;

    match parsed.scheme() {
        "http" | "https" => {}
        other => {
            bail!(
                "unsupported embedding endpoint URL scheme {other:?}; only http and https are allowed"
            );
        }
    }

    let after_scheme = if trimmed
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http://"))
    {
        &trimmed[7..]
    } else if trimmed
        .get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
    {
        &trimmed[8..]
    } else {
        bail!("embedding endpoint URL must use an explicit http:// or https:// authority");
    };

    let raw_authority = after_scheme.split(['/', '?', '#']).next().unwrap_or("");
    if raw_authority.is_empty() {
        bail!("embedding endpoint URL is missing a host");
    }
    if raw_authority.contains('\\') {
        bail!("embedding endpoint URL authority must not contain backslashes");
    }
    if raw_authority.contains('@') || !parsed.username().is_empty() || parsed.password().is_some() {
        bail!("embedding endpoint URL must not contain embedded credentials");
    }
    if raw_authority.contains('%') {
        bail!("embedding endpoint URL authority must not contain percent-encoding");
    }

    if parsed.query().is_some() || parsed.fragment().is_some() {
        bail!("embedding endpoint URL must not contain query parameters or fragments");
    }

    let raw_host = if let Some(rest) = raw_authority.strip_prefix('[') {
        let Some(end) = rest.find(']') else {
            bail!("embedding endpoint URL has malformed IPv6 host");
        };
        &rest[..end]
    } else {
        raw_authority.split(':').next().unwrap_or("")
    };
    if raw_host.is_empty() {
        bail!("embedding endpoint URL host is empty");
    }

    let Some(parsed_raw_host) = parsed.host_str() else {
        bail!("embedding endpoint URL is missing a host");
    };
    let host = parsed_raw_host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(parsed_raw_host);
    if host.is_empty() {
        bail!("embedding endpoint URL host is empty");
    }

    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => {
            if raw_host != v4.to_string() {
                bail!(
                    "embedding endpoint host {raw_host:?} is blocked (non-canonical / alternate IPv4 representation)"
                );
            }
            validate_embedding_ipv4(v4, allow_remote)?;
        }
        Ok(IpAddr::V6(v6)) => validate_embedding_ipv6(v6, allow_remote)?,
        Err(_) => {
            if is_numeric_or_alternate_ipv4_host(raw_host)
                || is_numeric_or_alternate_ipv4_host(host)
            {
                bail!(
                    "embedding endpoint host {raw_host:?} is blocked (numeric / alternate IPv4 representation)"
                );
            }
            validate_embedding_hostname(host, allow_remote)?;
        }
    }

    Ok(parsed.as_str().trim_end_matches('/').to_string())
}

fn is_numeric_or_alternate_ipv4_host(host: &str) -> bool {
    let stripped = host.trim_end_matches('.');
    if stripped.is_empty() {
        return false;
    }
    let mut count = 0_usize;
    for part in stripped.split('.') {
        count += 1;
        if count > 4 || part.is_empty() {
            return false;
        }
        let is_num = if let Some(hex) = part
            .strip_prefix("0x")
            .or_else(|| part.strip_prefix("0X"))
        {
            !hex.is_empty() && hex.as_bytes().iter().all(u8::is_ascii_hexdigit)
        } else {
            part.as_bytes().iter().all(u8::is_ascii_digit)
        };
        if !is_num {
            return false;
        }
    }
    true
}

fn validate_embedding_ipv4(v4: Ipv4Addr, allow_remote: bool) -> Result<()> {
    let octets = v4.octets();
    if octets[0] == 0 {
        bail!("embedding endpoint host {v4} is blocked (unspecified range 0.0.0.0/8)");
    }
    if v4.is_link_local() {
        bail!(
            "embedding endpoint host {v4} is blocked (link-local / cloud metadata range 169.254.0.0/16)"
        );
    }
    if octets[0] == 100 && (octets[1] & 0xc0) == 0x40 {
        bail!(
            "embedding endpoint host {v4} is blocked (CGNAT / cloud metadata range 100.64.0.0/10)"
        );
    }
    if v4.is_private() {
        bail!("embedding endpoint host {v4} is blocked (RFC1918 private network)");
    }
    if v4.is_broadcast() || v4.is_multicast() || octets[0] >= 240 {
        bail!("embedding endpoint host {v4} is not a valid unicast target");
    }
    if v4.is_loopback() {
        return Ok(());
    }
    if !allow_remote {
        bail!(
            "embedding endpoint host {v4} is non-loopback; set {ALLOW_REMOTE_EMBEDDINGS_ENV}=1 to allow remote embedding endpoints"
        );
    }
    Ok(())
}

fn validate_embedding_ipv6(v6: Ipv6Addr, allow_remote: bool) -> Result<()> {
    let segs = v6.segments();
    // Unwrap IPv4-mapped IPv6 addresses (::ffff:a.b.c.d) so SSRF rules apply uniformly.
    if segs[..6] == [0, 0, 0, 0, 0, 0xffff] {
        let [a, b] = segs[6].to_be_bytes();
        let [c, d] = segs[7].to_be_bytes();
        return validate_embedding_ipv4(Ipv4Addr::new(a, b, c, d), allow_remote);
    }
    // Block IPv4-translated IPv6 addresses (::ffff:0:a.b.c.d, RFC 2765).
    if segs[..6] == [0, 0, 0, 0, 0xffff, 0] {
        bail!("embedding endpoint host {v6} is blocked (IPv4-translated IPv6 address)");
    }
    if v6.is_unspecified() {
        bail!("embedding endpoint host {v6} is blocked (unspecified :: is not loopback)");
    }
    if v6.is_loopback() {
        return Ok(());
    }
    // Block deprecated IPv4-compatible IPv6 addresses (::a.b.c.d, RFC 4291).
    if segs[..6] == [0, 0, 0, 0, 0, 0] {
        bail!("embedding endpoint host {v6} is blocked (deprecated IPv4-compatible IPv6 address)");
    }
    if v6.is_multicast() {
        bail!("embedding endpoint host {v6} is not a valid unicast target");
    }
    // Block IPv6 link-local (fe80::/10).
    if (segs[0] & 0xffc0) == 0xfe80 {
        bail!("embedding endpoint host {v6} is blocked (IPv6 link-local range fe80::/10)");
    }
    // Block deprecated IPv6 site-local (fec0::/10).
    if (segs[0] & 0xffc0) == 0xfec0 {
        bail!("embedding endpoint host {v6} is blocked (IPv6 site-local range fec0::/10)");
    }
    // Block IPv6 Unique Local Addresses (ULA, fc00::/7), including AWS EC2 IMDSv2 (fd00:ec2::254).
    if (segs[0] & 0xfe00) == 0xfc00 {
        bail!(
            "embedding endpoint host {v6} is blocked (IPv6 unique local / private range fc00::/7)"
        );
    }
    // Block NAT64 well-known (64:ff9b::/96) and local-use (64:ff9b:1::/48) prefixes.
    if segs[0] == 0x0064 && segs[1] == 0xff9b {
        if segs[2] == 0x0001 {
            bail!("embedding endpoint host {v6} is blocked (NAT64 local-use range 64:ff9b:1::/48)");
        }
        if segs[2..6] == [0, 0, 0, 0] {
            let [a, b] = segs[6].to_be_bytes();
            let [c, d] = segs[7].to_be_bytes();
            let embedded = Ipv4Addr::new(a, b, c, d);
            if embedded.is_loopback() {
                bail!(
                    "embedding endpoint host {v6} is blocked (NAT64 embedded loopback {embedded})"
                );
            }
            return validate_embedding_ipv4(embedded, allow_remote);
        }
    }
    if !allow_remote {
        bail!(
            "embedding endpoint host {v6} is non-loopback; set {ALLOW_REMOTE_EMBEDDINGS_ENV}=1 to allow remote embedding endpoints"
        );
    }
    Ok(())
}

fn validate_embedding_hostname(host: &str, allow_remote: bool) -> Result<()> {
    let normalized = host.trim_end_matches('.').to_ascii_lowercase();
    if normalized.is_empty() {
        bail!("embedding endpoint URL host is empty");
    }
    if BLOCKED_METADATA_HOSTS.contains(&normalized.as_str())
        || normalized.ends_with(".metadata.goog")
    {
        bail!("embedding endpoint host {normalized:?} is blocked (cloud metadata hostname)");
    }
    if normalized == "internal" || normalized.ends_with(".internal") {
        bail!("embedding endpoint host {normalized:?} is blocked (internal hostname *.internal)");
    }
    if normalized == "local" || normalized.ends_with(".local") {
        bail!("embedding endpoint host {normalized:?} is blocked (mDNS / local hostname *.local)");
    }
    if normalized == "localhost" {
        return Ok(());
    }
    if !allow_remote {
        bail!(
            "embedding endpoint host {normalized:?} is non-loopback; set {ALLOW_REMOTE_EMBEDDINGS_ENV}=1 to allow remote embedding endpoints"
        );
    }
    Ok(())
}

pub fn allow_remote_embeddings_from_env() -> bool {
    std::env::var(ALLOW_REMOTE_EMBEDDINGS_ENV)
        .ok()
        .is_some_and(|v| {
            let trimmed = v.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
        })
}

/// Strictly validate `api_key_env` as a shell environment variable identifier
/// (`^[A-Za-z_][A-Za-z0-9_]{0,127}$`), rejecting raw API keys/secrets such as `sk-...`.
pub fn validate_api_key_env(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let bytes = trimmed.as_bytes();
    let valid = !bytes.is_empty()
        && bytes.len() <= 128
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_');
    if !valid {
        bail!(
            "invalid api_key_env: must be an environment variable identifier matching ^[A-Za-z_][A-Za-z0-9_]{{0,127}}$ (pass an env var name, never a raw secret)"
        );
    }
    Ok(trimmed.to_string())
}

/// Validate and normalize an [`EmbeddingConfig`] for safe persistence or use.
///
/// Enforces:
/// - `provider` is `"local_hash"` or `"openai_compat"`
/// - `api_key_env` (when non-empty) matches `^[A-Za-z_][A-Za-z0-9_]{0,127}$`
/// - `endpoint_url` (when non-empty) passes SSRF validation via [`validate_embedding_endpoint`]
/// - `dim` is in `1..=2048` for `local_hash` or `1..=8192` for `openai_compat`
/// - Switching to `local_hash` clears remote-only fields (`endpoint_url`, `model`, `api_key_env`).
pub fn normalize_and_validate_embedding_config(cfg: &EmbeddingConfig) -> Result<EmbeddingConfig> {
    let provider = cfg.provider.trim().to_ascii_lowercase();
    if provider != LOCAL_PROVIDER && provider != OPENAI_COMPAT_PROVIDER {
        bail!(
            "unsupported embedding provider {provider:?}; expected \"local_hash\" or \"openai_compat\""
        );
    }

    let api_key_env = match cfg
        .api_key_env
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => Some(validate_api_key_env(raw)?),
        None => None,
    };

    if provider == LOCAL_PROVIDER {
        let dim = if cfg.dim == 0 {
            DEFAULT_DIM
        } else {
            cfg.dim.clamp(MIN_DIM, MAX_DIM)
        };
        return Ok(EmbeddingConfig {
            provider: LOCAL_PROVIDER.to_string(),
            dim,
            endpoint_url: None,
            model: None,
            api_key_env: None,
        });
    }

    if cfg.dim == 0 || cfg.dim > MAX_OPENAI_COMPAT_DIM {
        bail!(
            "embedding dim for openai_compat must be between 1 and {MAX_OPENAI_COMPAT_DIM} (got {})",
            cfg.dim
        );
    }

    let allow_remote = allow_remote_embeddings_from_env();
    let endpoint_url = match cfg
        .endpoint_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => Some(validate_embedding_endpoint(raw, allow_remote)?),
        None => None,
    };
    let model = cfg
        .model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .map(str::to_string);

    Ok(EmbeddingConfig {
        provider: OPENAI_COMPAT_PROVIDER.to_string(),
        dim: cfg.dim,
        endpoint_url,
        model,
        api_key_env,
    })
}

/// Atomically persist non-secret embedding config to `<store>/rag/embedding_config.json`
/// with `0o600` permissions on Unix.
pub fn save_embedding_config(paths: &StorePaths, cfg: &EmbeddingConfig) -> Result<()> {
    let clean = normalize_and_validate_embedding_config(cfg)?;
    let path = embedding_config_path(paths);
    let bytes =
        serde_json::to_vec_pretty(&clean).context("failed to serialize embedding config")?;
    atomic_write_restricted(&path, &bytes)
        .with_context(|| format!("failed to write embedding config to {}", path.display()))
}

/// Load `<store>/rag/embedding_config.json`, re-validating `api_key_env` and SSRF
/// endpoint rules on every load. Returns `Ok(None)` if the file does not exist.
pub fn load_embedding_config(paths: &StorePaths) -> Result<Option<EmbeddingConfig>> {
    let path = embedding_config_path(paths);
    let bytes = match fs::read(&path) {
        Ok(data) => data,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| {
                format!("failed to read embedding config from {}", path.display())
            });
        }
    };
    let parsed: EmbeddingConfig = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse embedding config from {}", path.display()))?;
    let clean = normalize_and_validate_embedding_config(&parsed)?;
    Ok(Some(clean))
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// Build an optional [`EmbeddingConfig`] from `PANYAFORGE_EMBEDDING_*` environment variables.
pub fn embedding_config_from_env() -> Option<EmbeddingConfig> {
    let provider_env = non_empty_env(ENV_EMBED_PROVIDER);
    let endpoint_url = non_empty_env(ENV_EMBED_ENDPOINT)
        .or_else(|| non_empty_env(ENV_EMBED_ENDPOINT_URL));
    let model = non_empty_env(ENV_EMBED_MODEL);
    let api_key_env = non_empty_env(ENV_EMBED_API_KEY_ENV);
    let dim_env = non_empty_env(ENV_EMBED_DIM).and_then(|v| v.parse::<usize>().ok());

    if provider_env.is_none()
        && endpoint_url.is_none()
        && model.is_none()
        && api_key_env.is_none()
        && dim_env.is_none()
    {
        return None;
    }

    let provider = provider_env.unwrap_or_else(|| {
        if endpoint_url.is_some() {
            OPENAI_COMPAT_PROVIDER.to_string()
        } else {
            LOCAL_PROVIDER.to_string()
        }
    });
    let dim = dim_env.unwrap_or(DEFAULT_DIM);
    Some(EmbeddingConfig {
        provider,
        dim,
        endpoint_url,
        model,
        api_key_env,
    })
}

/// Checked variant of [`resolve_effective_embedding_config`] that propagates
/// validation/SSRF errors from persisted config, index metadata, or env vars.
pub fn resolve_effective_embedding_config_checked(
    paths: &StorePaths,
    existing_index: Option<&VectorIndex>,
) -> Result<EmbeddingConfig> {
    if let Some(cfg) = load_embedding_config(paths)? {
        return Ok(cfg);
    }

    if let Some(idx) = existing_index.filter(|idx| !idx.provider().trim().is_empty()) {
        let env_cfg = embedding_config_from_env();
        let mut cfg = EmbeddingConfig {
            provider: idx.provider().to_string(),
            dim: if idx.dim() > 0 { idx.dim() } else { DEFAULT_DIM },
            endpoint_url: idx.endpoint_url().map(str::to_string),
            model: idx.model().map(str::to_string),
            api_key_env: idx.api_key_env().map(str::to_string),
        };
        if idx.is_openai_compat() {
            if let Some(env_cfg) = env_cfg {
                if cfg.endpoint_url.is_none() {
                    cfg.endpoint_url = env_cfg.endpoint_url;
                }
                if cfg.model.is_none() {
                    cfg.model = env_cfg.model;
                }
                if cfg.api_key_env.is_none() {
                    cfg.api_key_env = env_cfg.api_key_env;
                }
            }
        }
        return normalize_and_validate_embedding_config(&cfg);
    }

    if let Some(env_cfg) = embedding_config_from_env() {
        return normalize_and_validate_embedding_config(&env_cfg);
    }

    Ok(EmbeddingConfig::default())
}

/// Resolve the effective [`EmbeddingConfig`] with precedence:
/// `rag/embedding_config.json` -> `existing_index` metadata -> `PANYAFORGE_EMBEDDING_*` env vars
/// -> `EmbeddingConfig::default()`.
pub fn resolve_effective_embedding_config(
    paths: &StorePaths,
    existing_index: Option<&VectorIndex>,
) -> EmbeddingConfig {
    resolve_effective_embedding_config_checked(paths, existing_index)
        .unwrap_or_else(|_| EmbeddingConfig::default())
}

/// Resolve the validated `openai_compat` config needed to embed queries or incremental
/// chunks against an existing `openai_compat` [`VectorIndex`].
pub(crate) fn resolve_openai_compat_config_for_index(
    paths: &StorePaths,
    existing_index: &VectorIndex,
) -> Result<EmbeddingConfig> {
    let mut cfg = match load_embedding_config(paths)? {
        Some(persisted) if persisted.provider.eq_ignore_ascii_case(OPENAI_COMPAT_PROVIDER) => {
            persisted
        }
        _ => EmbeddingConfig {
            provider: OPENAI_COMPAT_PROVIDER.to_string(),
            dim: if existing_index.dim() > 0 {
                existing_index.dim()
            } else {
                DEFAULT_DIM
            },
            endpoint_url: existing_index.endpoint_url().map(str::to_string),
            model: existing_index.model().map(str::to_string),
            api_key_env: existing_index.api_key_env().map(str::to_string),
        },
    };

    if cfg.endpoint_url.is_none() {
        cfg.endpoint_url = existing_index.endpoint_url().map(str::to_string);
    }
    if cfg.model.is_none() {
        cfg.model = existing_index.model().map(str::to_string);
    }
    if cfg.api_key_env.is_none() {
        cfg.api_key_env = existing_index.api_key_env().map(str::to_string);
    }
    if let Some(env_cfg) = embedding_config_from_env() {
        if cfg.endpoint_url.is_none() {
            cfg.endpoint_url = env_cfg.endpoint_url;
        }
        if cfg.model.is_none() {
            cfg.model = env_cfg.model;
        }
        if cfg.api_key_env.is_none() {
            cfg.api_key_env = env_cfg.api_key_env;
        }
    }

    let clean = normalize_and_validate_embedding_config(&cfg)?;
    if clean.endpoint_url.is_none() {
        bail!(
            "openai_compat vector index has no configured embedding endpoint_url (set via `panyaforge rag index --provider openai_compat --endpoint <URL>` or PANYAFORGE_EMBEDDING_ENDPOINT)"
        );
    }
    Ok(clean)
}

#[cfg(unix)]
fn atomic_write_restricted(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    use std::fs::{OpenOptions, Permissions};
    use std::io::Write;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create parent dir {}", parent.display()))?;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(EMBEDDING_CONFIG_FILENAME);
    let tmp_name = format!(".{}.{}.tmp", file_name, uuid::Uuid::new_v4().simple());
    let tmp_path = path.with_file_name(tmp_name);

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp_path)
        .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;

    if let Err(err) = file
        .set_permissions(Permissions::from_mode(0o600))
        .with_context(|| format!("failed to set 0600 permissions on {}", tmp_path.display()))
        .and_then(|()| {
            file.write_all(bytes)
                .with_context(|| format!("failed to write temp file {}", tmp_path.display()))
        })
        .and_then(|()| {
            file.sync_all()
                .with_context(|| format!("failed to sync temp file {}", tmp_path.display()))
        })
    {
        drop(file);
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    drop(file);

    if let Err(err) = fs::rename(&tmp_path, path)
        .with_context(|| format!("failed to rename {} -> {}", tmp_path.display(), path.display()))
    {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

#[cfg(not(unix))]
fn atomic_write_restricted(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    atomic_write(path, bytes)
}

/// Strictly embed `texts` via an OpenAI-compatible `/embeddings` endpoint with NO
/// `local_hash` fallback. Re-validates `api_key_env` and SSRF endpoint rules on every call.
pub async fn embed_texts_openai_compat_strict(
    texts: &[String],
    cfg: &EmbeddingConfig,
) -> Result<Vec<Vec<f32>>> {
    if !cfg
        .provider
        .trim()
        .eq_ignore_ascii_case(OPENAI_COMPAT_PROVIDER)
    {
        bail!(
            "embed_texts_openai_compat_strict requires provider \"openai_compat\" (got {:?})",
            cfg.provider
        );
    }

    let allow_remote = allow_remote_embeddings_from_env();
    let raw_endpoint = cfg
        .endpoint_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("openai_compat embedding endpoint_url is not configured"))?;
    let base_url = validate_embedding_endpoint(raw_endpoint, allow_remote)?;
    let url = resolve_embeddings_endpoint(&base_url)
        .ok_or_else(|| anyhow::anyhow!("invalid openai_compat embedding endpoint_url"))?;

    let api_key_env = match cfg
        .api_key_env
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(name) => Some(validate_api_key_env(name)?),
        None => None,
    };

    if texts.is_empty() {
        return Ok(Vec::new());
    }

    let model = cfg
        .model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .unwrap_or(DEFAULT_OPENAI_EMBED_MODEL);

    let bearer = api_key_env
        .as_deref()
        .and_then(|name| std::env::var(name).ok())
        .map(|val| val.trim().to_string())
        .filter(|val| !val.is_empty());

    let parsed = reqwest::Url::parse(&url)
        .with_context(|| format!("invalid resolved embeddings URL: {url:?}"))?;
    let mut client_builder = reqwest::Client::builder()
        .timeout(Duration::from_secs(EMBED_TIMEOUT_SECS))
        .redirect(reqwest::redirect::Policy::none());

    // Post-DNS SSRF validation + socket address pinning prevents DNS-rebinding attacks
    // when connecting to hostnames under `PANYAFORGE_ALLOW_REMOTE_EMBEDDINGS=1`.
    if let (Some(url_host), Some(port)) = (parsed.host_str(), parsed.port_or_known_default()) {
        let trimmed_host = url_host.trim_matches(|c| c == '[' || c == ']');
        if trimmed_host.parse::<IpAddr>().is_err() {
            let resolved: Vec<std::net::SocketAddr> = tokio::net::lookup_host((url_host, port))
                .await
                .with_context(|| format!("failed to resolve embedding host {url_host:?}"))?
                .collect();
            if resolved.is_empty() {
                bail!("embedding host {url_host:?} resolved to no socket addresses");
            }
            for addr in &resolved {
                match addr.ip() {
                    IpAddr::V4(v4) => validate_embedding_ipv4(v4, allow_remote)?,
                    IpAddr::V6(v6) => validate_embedding_ipv6(v6, allow_remote)?,
                }
            }
            client_builder = client_builder.resolve_to_addrs(url_host, &resolved);
        }
    }

    let client = client_builder
        .build()
        .context("failed to build HTTP client for openai_compat embeddings")?;

    let mut all_vectors: Vec<Vec<f32>> = Vec::with_capacity(texts.len());
    let mut expected_dim: Option<usize> = None;

    for batch in texts.chunks(EMBED_BATCH_SIZE) {
        let payload = OpenAiEmbeddingRequest {
            model,
            input: batch,
        };
        let mut req = client.post(&url).json(&payload);
        if let Some(ref token) = bearer {
            req = req.bearer_auth(token);
        }

        let resp = req
            .send()
            .await
            .with_context(|| format!("openai_compat embedding request to {url} failed"))?;
        if !resp.status().is_success() {
            bail!(
                "openai_compat embedding endpoint {url} returned HTTP {}",
                resp.status()
            );
        }
        let parsed: OpenAiEmbeddingResponse = resp
            .json()
            .await
            .with_context(|| format!("failed to decode openai_compat embedding response from {url}"))?;
        if parsed.data.len() != batch.len() {
            bail!(
                "openai_compat embedding endpoint returned {} vectors for batch of {}",
                parsed.data.len(),
                batch.len()
            );
        }

        let mut indexed: Vec<(usize, Vec<f32>)> = parsed
            .data
            .into_iter()
            .enumerate()
            .map(|(pos, item)| (item.index.unwrap_or(pos), item.embedding))
            .collect();
        indexed.sort_by_key(|(idx, _)| *idx);

        for (_, mut vec) in indexed {
            if vec.is_empty() || vec.len() > MAX_OPENAI_COMPAT_DIM {
                bail!(
                    "openai_compat embedding vector length {} out of allowed range 1..={MAX_OPENAI_COMPAT_DIM}",
                    vec.len()
                );
            }
            if !vec.iter().all(|v| v.is_finite()) {
                bail!("openai_compat embedding vector contains non-finite (NaN/Inf) value");
            }
            match expected_dim {
                Some(dim) if dim != vec.len() => {
                    bail!(
                        "openai_compat embedding response returned inconsistent dimensions ({dim} vs {})",
                        vec.len()
                    );
                }
                None => expected_dim = Some(vec.len()),
                _ => {}
            }
            l2_normalize_in_place(&mut vec);
            all_vectors.push(vec);
        }
    }

    if all_vectors.len() != texts.len() {
        bail!(
            "openai_compat embedding count mismatch: expected {}, got {}",
            texts.len(),
            all_vectors.len()
        );
    }

    Ok(all_vectors)
}

/// Blocking wrapper around [`embed_texts_openai_compat_strict`] that is safe to call
/// from synchronous code, multi-thread Tokio runtimes, `spawn_blocking` threads, AND
/// `current_thread` `#[tokio::test]` contexts.
pub fn embed_texts_openai_compat_strict_blocking(
    texts: &[String],
    cfg: &EmbeddingConfig,
) -> Result<Vec<Vec<f32>>> {
    if tokio::runtime::Handle::try_current().is_ok() {
        let texts_owned = texts.to_vec();
        let cfg_owned = cfg.clone();
        let handle = std::thread::Builder::new()
            .name("pf-embed-blocking".to_string())
            .spawn(move || -> Result<Vec<Vec<f32>>> {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .context("failed to build temporary tokio runtime for embeddings")?;
                rt.block_on(embed_texts_openai_compat_strict(&texts_owned, &cfg_owned))
            })
            .context("failed to spawn embedding worker thread")?;
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("embedding worker thread panicked"))?
    } else {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("failed to build tokio runtime for embeddings")?;
        rt.block_on(embed_texts_openai_compat_strict(texts, cfg))
    }
}

/// Resolve a dense query vector for `query` when `vectors` is an `openai_compat` index.
///
/// - Returns `Ok(None)` for non-vector modes (`Bm25`, graph modes), empty queries,
///   empty indexes, or `local_hash` indexes.
/// - For `openai_compat` indexes in `Vector` or `Hybrid` mode, embeds `[query]`
///   strictly against the configured endpoint and verifies `qvec.len() == vectors.dim()`.
/// - On remote error or dimension mismatch: returns `Err` in `RetrievalMode::Vector`,
///   and logs a warning + degrades cleanly to `Ok(None)` (BM25-only) in `RetrievalMode::Hybrid`.
pub fn resolve_query_vector(
    paths: &StorePaths,
    vectors: &VectorIndex,
    query: &str,
    mode: RetrievalMode,
) -> Result<Option<Vec<f32>>> {
    if !matches!(mode, RetrievalMode::Vector | RetrievalMode::Hybrid) {
        return Ok(None);
    }
    if query.trim().is_empty() || vectors.is_empty() || !vectors.is_openai_compat() {
        return Ok(None);
    }

    let embed_result: Result<Vec<f32>> = (|| {
        let cfg = resolve_openai_compat_config_for_index(paths, vectors)?;
        let mut vecs = embed_texts_openai_compat_strict_blocking(&[query.to_string()], &cfg)?;
        let qvec = vecs
            .pop()
            .ok_or_else(|| anyhow::anyhow!("openai_compat endpoint returned no query vector"))?;
        if vectors.dim() > 0 && qvec.len() != vectors.dim() {
            bail!(
                "embedding dimension mismatch: index expects {}d vectors, but endpoint returned {}d",
                vectors.dim(),
                qvec.len()
            );
        }
        Ok(qvec)
    })();

    match embed_result {
        Ok(qvec) => Ok(Some(qvec)),
        Err(err) => match mode {
            RetrievalMode::Vector => Err(err),
            RetrievalMode::Hybrid => {
                let safe_err = crate::redact::redact(&err.to_string());
                eprintln!(
                    "panyaforge warning: remote query embedding unavailable ({safe_err}); degrading hybrid search to BM25-only"
                );
                Ok(None)
            }
            _ => Ok(None),
        },
    }
}

/// Embed a batch of texts using the configured embedding provider.
///
/// When `cfg.provider == "openai_compat"` and `cfg.endpoint_url` passes SSRF
/// validation via [`validate_embedding_endpoint`], POSTs batches of up to 32
/// texts to `<endpoint>/embeddings` (or `<endpoint>` if it already ends with
/// `/embeddings`) with a 15s timeout and optional bearer token resolved from
/// `cfg.api_key_env`. On any validation rejection, request failure, empty
/// response, or unconfigured endpoint, cleanly falls back to `embed_local_hash`
/// and returns `(vecs, "local_hash".to_string())`.
pub async fn embed_texts_async(
    texts: &[String],
    cfg: &EmbeddingConfig,
) -> (Vec<Vec<f32>>, String) {
    if texts.is_empty() {
        return (Vec::new(), LOCAL_PROVIDER.to_string());
    }

    if cfg.provider.trim().eq_ignore_ascii_case(OPENAI_COMPAT_PROVIDER) {
        if let Ok(remote_vecs) = embed_texts_openai_compat_strict(texts, cfg).await {
            return (remote_vecs, OPENAI_COMPAT_PROVIDER.to_string());
        }
    }

    let dim = cfg.dim.clamp(MIN_DIM, MAX_DIM);
    let local_vecs: Vec<Vec<f32>> = texts
        .par_iter()
        .map(|text| embed_local_hash(text, dim))
        .collect();
    (local_vecs, LOCAL_PROVIDER.to_string())
}

/// Diagnostic health summary for a `VectorIndex`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorIndexHealth {
    pub count: usize,
    pub dim: usize,
    pub provider: String,
    pub zero_vectors: usize,
    pub mean_l2_norm: f64,
    pub approx_ram_bytes: usize,
}

fn serialize_finite_vectors<S>(
    vectors: &BTreeMap<String, Vec<f32>>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    if let Some((chunk_id, _)) = vectors
        .iter()
        .find(|(_, vec)| !vec.iter().all(|v| v.is_finite()))
    {
        return Err(serde::ser::Error::custom(format!(
            "vector for chunk {chunk_id:?} contains non-finite (NaN/Inf) value"
        )));
    }
    vectors.serialize(serializer)
}

fn deserialize_finite_vectors<'de, D>(
    deserializer: D,
) -> std::result::Result<BTreeMap<String, Vec<f32>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let vectors = BTreeMap::<String, Vec<f32>>::deserialize(deserializer)?;
    if let Some((chunk_id, _)) = vectors
        .iter()
        .find(|(_, vec)| !vec.iter().all(|v| v.is_finite()))
    {
        return Err(serde::de::Error::custom(format!(
            "vector for chunk {chunk_id:?} contains non-finite (NaN/Inf) value"
        )));
    }
    Ok(vectors)
}

/// Persistent dense vector index mapping `chunk_id -> unit embedding vector`.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VectorIndex {
    #[serde(default)]
    dim: usize,
    #[serde(default)]
    provider: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    endpoint_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    api_key_env: Option<String>,
    #[serde(
        default,
        serialize_with = "serialize_finite_vectors",
        deserialize_with = "deserialize_finite_vectors"
    )]
    vectors: BTreeMap<String, Vec<f32>>,
}

impl VectorIndex {
    /// Build a `local_hash` vector index in parallel using `rayon`.
    pub fn build_local(chunks: &[BrainChunk], dim: usize) -> Self {
        let effective_dim = dim.clamp(MIN_DIM, MAX_DIM);
        let entries: Vec<(String, Vec<f32>)> = chunks
            .par_iter()
            .map(|chunk| {
                let text = chunk_embedding_text(chunk);
                (chunk.id.clone(), embed_local_hash(&text, effective_dim))
            })
            .collect();

        let vectors: BTreeMap<String, Vec<f32>> = entries.into_iter().collect();
        Self {
            dim: effective_dim,
            provider: LOCAL_PROVIDER.to_string(),
            endpoint_url: None,
            model: None,
            api_key_env: None,
            vectors,
        }
    }

    /// Build a vector index using `cfg` (`openai_compat` with automatic fallback
    /// to `local_hash`).
    pub async fn build_with_config(chunks: &[BrainChunk], cfg: &EmbeddingConfig) -> Self {
        let allow_remote = allow_remote_embeddings_from_env();
        let validated_endpoint = cfg
            .endpoint_url
            .as_deref()
            .and_then(|raw| validate_embedding_endpoint(raw, allow_remote).ok())
            .filter(|base| resolve_embeddings_endpoint(base).is_some());
        let wants_remote = cfg
            .provider
            .trim()
            .eq_ignore_ascii_case(OPENAI_COMPAT_PROVIDER)
            && validated_endpoint.is_some();

        if chunks.is_empty() || !wants_remote {
            return Self::build_local(chunks, cfg.dim);
        }

        let texts: Vec<String> = chunks.par_iter().map(chunk_embedding_text).collect();
        let (vecs, provider) = embed_texts_async(&texts, cfg).await;
        let dim = vecs
            .first()
            .map_or_else(|| cfg.dim.clamp(MIN_DIM, MAX_DIM), Vec::len);

        let vectors: BTreeMap<String, Vec<f32>> = chunks
            .iter()
            .zip(vecs)
            .map(|(chunk, vec)| (chunk.id.clone(), vec))
            .collect();

        let is_remote = provider.eq_ignore_ascii_case(OPENAI_COMPAT_PROVIDER);
        let api_key_env = if is_remote {
            cfg.api_key_env
                .as_deref()
                .and_then(|raw| validate_api_key_env(raw).ok())
        } else {
            None
        };
        Self {
            dim,
            provider,
            endpoint_url: if is_remote { validated_endpoint } else { None },
            model: if is_remote {
                cfg.model
                    .as_deref()
                    .map(str::trim)
                    .filter(|m| !m.is_empty())
                    .map(str::to_string)
            } else {
                None
            },
            api_key_env,
            vectors,
        }
    }

    /// Build a vector index using `cfg` with strict error reporting whenever an explicit
    /// `openai_compat` `endpoint_url` is configured (no silent downgrade to `local_hash`).
    /// When `provider == "openai_compat"` and `endpoint_url` is `None`, cleanly falls back
    /// to `local_hash` with `cfg.dim`.
    pub async fn build_with_config_strict(
        chunks: &[BrainChunk],
        cfg: &EmbeddingConfig,
    ) -> Result<Self> {
        let clean = normalize_and_validate_embedding_config(cfg)?;
        if clean.provider == LOCAL_PROVIDER {
            return Ok(Self::build_local(chunks, clean.dim));
        }

        if clean.endpoint_url.is_none() {
            return Ok(Self::build_local(chunks, clean.dim));
        }

        if chunks.is_empty() {
            return Ok(Self {
                dim: clean.dim,
                provider: OPENAI_COMPAT_PROVIDER.to_string(),
                endpoint_url: clean.endpoint_url,
                model: clean.model,
                api_key_env: clean.api_key_env,
                vectors: BTreeMap::new(),
            });
        }

        let texts: Vec<String> = chunks.par_iter().map(chunk_embedding_text).collect();
        let vecs = embed_texts_openai_compat_strict(&texts, &clean).await?;
        let dim = vecs
            .first()
            .map(Vec::len)
            .filter(|&d| d > 0)
            .ok_or_else(|| anyhow::anyhow!("openai_compat endpoint returned empty vectors"))?;

        let vectors: BTreeMap<String, Vec<f32>> = chunks
            .iter()
            .zip(vecs)
            .map(|(chunk, vec)| (chunk.id.clone(), vec))
            .collect();

        Ok(Self {
            dim,
            provider: OPENAI_COMPAT_PROVIDER.to_string(),
            endpoint_url: clean.endpoint_url,
            model: clean.model,
            api_key_env: clean.api_key_env,
            vectors,
        })
    }

    /// Synchronous strict builder for `openai_compat` re-indexing from sync callers
    /// such as `crate::rag::index_brain`.
    pub(crate) fn build_openai_compat_blocking(
        chunks: &[BrainChunk],
        cfg: &EmbeddingConfig,
    ) -> Result<Self> {
        let clean = normalize_and_validate_embedding_config(cfg)?;
        if clean.provider != OPENAI_COMPAT_PROVIDER || clean.endpoint_url.is_none() {
            bail!(
                "openai_compat re-index requires provider=\"openai_compat\" and a valid endpoint_url"
            );
        }

        if chunks.is_empty() {
            return Ok(Self {
                dim: clean.dim,
                provider: OPENAI_COMPAT_PROVIDER.to_string(),
                endpoint_url: clean.endpoint_url,
                model: clean.model,
                api_key_env: clean.api_key_env,
                vectors: BTreeMap::new(),
            });
        }

        let texts: Vec<String> = chunks.par_iter().map(chunk_embedding_text).collect();
        let vecs = embed_texts_openai_compat_strict_blocking(&texts, &clean)?;
        let dim = vecs
            .first()
            .map(Vec::len)
            .filter(|&d| d > 0)
            .ok_or_else(|| anyhow::anyhow!("openai_compat endpoint returned empty vectors"))?;

        let vectors: BTreeMap<String, Vec<f32>> = chunks
            .iter()
            .zip(vecs)
            .map(|(chunk, vec)| (chunk.id.clone(), vec))
            .collect();

        Ok(Self {
            dim,
            provider: OPENAI_COMPAT_PROVIDER.to_string(),
            endpoint_url: clean.endpoint_url,
            model: clean.model,
            api_key_env: clean.api_key_env,
            vectors,
        })
    }

    /// Persist this vector index atomically to `paths.rag/vectors.json`.
    pub fn save(&self, paths: &StorePaths) -> Result<()> {
        let path = vector_index_path(paths);
        let bytes = serde_json::to_vec(self).context("failed to serialize vector index")?;
        atomic_write(&path, &bytes)
            .with_context(|| format!("failed to write vector index to {}", path.display()))
    }

    /// Load a previously saved vector index from `paths.rag/vectors.json`.
    /// Returns `Ok(None)` when no index file exists yet.
    pub fn load(paths: &StorePaths) -> Result<Option<Self>> {
        let path = vector_index_path(paths);
        let bytes = match fs::read(&path) {
            Ok(data) => data,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to read vector index from {}", path.display())
                });
            }
        };
        let index: Self = serde_json::from_slice(&bytes)
            .with_context(|| format!("failed to parse vector index from {}", path.display()))?;
        Ok(Some(index))
    }

    /// Rank indexed chunks by cosine similarity against `query_vec`.
    pub fn search_vector(&self, query_vec: &[f32], top_k: usize) -> Vec<(String, f64)> {
        if top_k == 0
            || self.vectors.is_empty()
            || query_vec.is_empty()
            || (self.dim > 0 && query_vec.len() != self.dim)
            || !query_vec.iter().all(|v| v.is_finite())
            || !query_vec.iter().any(|&v| v != 0.0)
        {
            return Vec::new();
        }

        let mut scored: Vec<(String, f64)> = self
            .vectors
            .iter()
            .filter(|(_, vec)| vec.len() == query_vec.len() && vec.iter().all(|v| v.is_finite()))
            .map(|(chunk_id, vec)| (chunk_id.clone(), cosine_similarity(query_vec, vec)))
            .collect();

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        scored
    }

    /// Embed `query` locally using this index's dimensionality and search.
    pub fn search_text_local(&self, query: &str, top_k: usize) -> Vec<(String, f64)> {
        if top_k == 0 || self.vectors.is_empty() || query.trim().is_empty() {
            return Vec::new();
        }
        if !self.provider.is_empty() && !self.provider.eq_ignore_ascii_case(LOCAL_PROVIDER) {
            return Vec::new();
        }
        let dim = if self.dim > 0 {
            self.dim
        } else {
            self.vectors.values().next().map_or(DEFAULT_DIM, Vec::len)
        };
        if dim > MAX_DIM {
            return Vec::new();
        }
        let query_vec = embed_local_hash(query, dim);
        self.search_vector(&query_vec, top_k)
    }

    /// Find the top-`top_k` most semantically similar other chunks to `chunk_id`
    /// with cosine similarity at least `min_similarity`, sorted descending by score.
    pub fn similar_chunks(
        &self,
        chunk_id: &str,
        top_k: usize,
        min_similarity: f64,
    ) -> Vec<(String, f64)> {
        if top_k == 0 || min_similarity.is_nan() {
            return Vec::new();
        }
        let Some(query_vec) = self.vectors.get(chunk_id) else {
            return Vec::new();
        };
        if query_vec.is_empty()
            || !query_vec.iter().all(|v| v.is_finite())
            || !query_vec.iter().any(|&v| v != 0.0)
        {
            return Vec::new();
        }

        let mut scored: Vec<(String, f64)> = self
            .vectors
            .iter()
            .filter(|(id, vec)| {
                id.as_str() != chunk_id
                    && vec.len() == query_vec.len()
                    && vec.iter().all(|v| v.is_finite())
            })
            .filter_map(|(id, vec)| {
                let sim = cosine_similarity(query_vec, vec);
                (sim >= min_similarity).then(|| (id.clone(), sim))
            })
            .collect();

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        scored
    }

    /// Recompute the `local_hash` embedding for `chunk` and insert or replace
    /// its vector in-place.
    pub fn upsert_local(&mut self, chunk: &BrainChunk) {
        let effective_dim = if self.dim > 0 {
            self.dim.clamp(MIN_DIM, MAX_DIM)
        } else {
            self.vectors
                .values()
                .next()
                .map_or(DEFAULT_DIM, Vec::len)
                .clamp(MIN_DIM, MAX_DIM)
        };
        if self.dim == 0 {
            self.dim = effective_dim;
        }
        if self.provider.is_empty() {
            self.provider = LOCAL_PROVIDER.to_string();
        }
        let text = chunk_embedding_text(chunk);
        let vec = embed_local_hash(&text, effective_dim);
        self.vectors.insert(chunk.id.clone(), vec);
    }

    /// Incrementally removes `removed_chunk_ids` (plus any IDs superseded by `added_chunks`)
    /// and embeds/inserts `added_chunks` via `embed_local_hash` using the index's configured `dim`
    /// (clamped to `MIN_DIM..=MAX_DIM`, defaulting to `DEFAULT_DIM` when `self.dim == 0`),
    /// without re-embedding untouched chunks.
    ///
    /// Because `VectorIndex` stores canonical `f32` vectors in a `BTreeMap` and builds
    /// `QuantizedVectorIndex` on demand via [`Self::to_quantized_i8`], quantized views remain
    /// consistent automatically. Returns the total number of chunks removed + added.
    pub fn upsert_local_chunks(
        &mut self,
        removed_chunk_ids: &HashSet<String>,
        added_chunks: &[BrainChunk],
    ) -> usize {
        if removed_chunk_ids.is_empty() && added_chunks.is_empty() {
            return 0;
        }

        let effective_dim = if self.dim > 0 {
            self.dim.clamp(MIN_DIM, MAX_DIM)
        } else {
            self.vectors
                .values()
                .find(|vec| !vec.is_empty())
                .map_or(DEFAULT_DIM, Vec::len)
                .clamp(MIN_DIM, MAX_DIM)
        };

        let mut removed = 0_usize;
        for chunk_id in removed_chunk_ids {
            if self.vectors.remove(chunk_id).is_some() {
                removed += 1;
            }
        }
        for chunk in added_chunks {
            if self.vectors.remove(&chunk.id).is_some() {
                removed += 1;
            }
        }

        if added_chunks.is_empty() {
            return removed;
        }

        self.dim = effective_dim;
        if self.provider.is_empty() {
            self.provider = LOCAL_PROVIDER.to_string();
        }

        let entries: Vec<(String, Vec<f32>)> = added_chunks
            .par_iter()
            .map(|chunk| {
                let text = chunk_embedding_text(chunk);
                (chunk.id.clone(), embed_local_hash(&text, effective_dim))
            })
            .collect();

        let mut added = 0_usize;
        for (chunk_id, vec) in entries {
            if self.vectors.insert(chunk_id, vec).is_none() {
                added += 1;
            }
        }

        removed + added
    }

    /// Remove a chunk's embedding vector from the index, returning `true` if
    /// the chunk was present.
    pub fn remove_chunk(&mut self, chunk_id: &str) -> bool {
        self.vectors.remove(chunk_id).is_some()
    }

    /// Return the stored embedding vector for `chunk_id`, if present.
    pub fn vector_for(&self, chunk_id: &str) -> Option<&[f32]> {
        self.vectors.get(chunk_id).map(Vec::as_slice)
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn provider(&self) -> &str {
        &self.provider
    }

    pub fn endpoint_url(&self) -> Option<&str> {
        self.endpoint_url.as_deref()
    }

    pub fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    pub fn api_key_env(&self) -> Option<&str> {
        self.api_key_env.as_deref()
    }

    pub fn is_openai_compat(&self) -> bool {
        self.provider
            .trim()
            .eq_ignore_ascii_case(OPENAI_COMPAT_PROVIDER)
    }

    /// Insert a precomputed embedding vector for `chunk_id`, verifying finiteness and
    /// matching index dimensionality while preserving `provider`, `dim`, and non-secret metadata.
    pub fn insert_vector(&mut self, chunk_id: String, vec: Vec<f32>) -> Result<()> {
        if vec.is_empty() || vec.len() > MAX_OPENAI_COMPAT_DIM {
            bail!(
                "cannot insert vector of length {} (expected 1..={MAX_OPENAI_COMPAT_DIM})",
                vec.len()
            );
        }
        if !vec.iter().all(|v| v.is_finite()) {
            bail!("cannot insert vector containing non-finite (NaN/Inf) values");
        }
        if self.dim > 0 && vec.len() != self.dim {
            bail!(
                "vector dimension mismatch: index expects {}d, got {}d",
                self.dim,
                vec.len()
            );
        }
        if self.dim == 0 {
            self.dim = vec.len();
        }
        self.vectors.insert(chunk_id, vec);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    /// Return a scoped diagnostic health summary restricted to `allowed_chunk_ids`,
    /// preserving this index's actual `provider` and `dim` without leaking out-of-scope stats.
    pub fn health_for_chunk_ids(&self, allowed_chunk_ids: &HashSet<&str>) -> VectorIndexHealth {
        let mut count = 0_usize;
        let mut zero_vectors = 0_usize;
        let mut norm_sum = 0.0_f64;
        let mut approx_ram_bytes =
            std::mem::size_of::<Self>().saturating_add(self.provider.capacity());

        for (id, vec) in &self.vectors {
            if !allowed_chunk_ids.contains(id.as_str()) {
                continue;
            }
            count += 1;
            approx_ram_bytes = approx_ram_bytes
                .saturating_add(std::mem::size_of::<String>())
                .saturating_add(id.capacity())
                .saturating_add(std::mem::size_of::<Vec<f32>>())
                .saturating_add(vec.capacity().saturating_mul(std::mem::size_of::<f32>()));

            if vec.is_empty() || !vec.iter().all(|v| v.is_finite()) {
                zero_vectors += 1;
                continue;
            }

            let norm_sq: f64 = vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            if norm_sq <= f64::MIN_POSITIVE || !norm_sq.is_finite() {
                zero_vectors += 1;
            } else {
                norm_sum += norm_sq.sqrt();
            }
        }

        let mean_l2_norm = if count == 0 {
            0.0
        } else {
            let mean = norm_sum / (count as f64);
            if mean.is_finite() {
                mean
            } else {
                0.0
            }
        };

        VectorIndexHealth {
            count,
            dim: self.dim,
            provider: self.provider.clone(),
            zero_vectors,
            mean_l2_norm,
            approx_ram_bytes,
        }
    }

    /// Return a diagnostic health summary of this vector index.
    pub fn health(&self) -> VectorIndexHealth {
        let mut zero_vectors = 0_usize;
        let mut norm_sum = 0.0_f64;
        let mut approx_ram_bytes =
            std::mem::size_of::<Self>().saturating_add(self.provider.capacity());

        for (id, vec) in &self.vectors {
            approx_ram_bytes = approx_ram_bytes
                .saturating_add(std::mem::size_of::<String>())
                .saturating_add(id.capacity())
                .saturating_add(std::mem::size_of::<Vec<f32>>())
                .saturating_add(vec.capacity().saturating_mul(std::mem::size_of::<f32>()));

            if vec.is_empty() || !vec.iter().all(|v| v.is_finite()) {
                zero_vectors += 1;
                continue;
            }

            let norm_sq: f64 = vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            if norm_sq <= f64::MIN_POSITIVE || !norm_sq.is_finite() {
                zero_vectors += 1;
            } else {
                norm_sum += norm_sq.sqrt();
            }
        }

        let count = self.vectors.len();
        let mean_l2_norm = if count == 0 {
            0.0
        } else {
            let mean = norm_sum / (count as f64);
            if mean.is_finite() {
                mean
            } else {
                0.0
            }
        };

        VectorIndexHealth {
            count,
            dim: self.dim,
            provider: self.provider.clone(),
            zero_vectors,
            mean_l2_norm,
            approx_ram_bytes,
        }
    }

    /// Convert this `f32` index into a compact `i8`-quantized index for fast,
    /// low-memory cosine search (~4x smaller vector payload).
    pub fn to_quantized_i8(&self) -> QuantizedVectorIndex {
        let mut ids = Vec::with_capacity(self.vectors.len());
        let mut vectors = Vec::with_capacity(self.vectors.len());

        for (id, vec) in &self.vectors {
            let (quantized, _scale) = quantize_i8(vec);
            ids.push(id.clone());
            vectors.push(quantized);
        }

        let dim = if self.dim > 0 {
            self.dim
        } else {
            vectors.first().map_or(0, Vec::len)
        };

        QuantizedVectorIndex {
            dim,
            provider: self.provider.clone(),
            ids,
            vectors,
        }
    }
}

/// Compact int8-quantized dense vector index for fast, low-memory cosine search.
///
/// Stores parallel `ids` and `i8`-quantized vectors (~4x smaller vector payload
/// than `f32` `VectorIndex`), enabling integer-accumulated cosine search via
/// [`cosine_i8`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizedVectorIndex {
    pub dim: usize,
    pub provider: String,
    pub ids: Vec<String>,
    pub vectors: Vec<Vec<i8>>,
}

impl QuantizedVectorIndex {
    /// Embed `query` locally using this index's dimensionality, quantize it to
    /// `i8`, and rank indexed chunks by integer-accumulated cosine similarity.
    pub fn search_text_local(&self, query: &str, top_k: usize) -> Vec<(String, f64)> {
        if top_k == 0 || self.ids.is_empty() || self.vectors.is_empty() || query.trim().is_empty() {
            return Vec::new();
        }
        if !self.provider.is_empty() && !self.provider.eq_ignore_ascii_case(LOCAL_PROVIDER) {
            return Vec::new();
        }

        let dim = if self.dim > 0 {
            self.dim
        } else {
            self.vectors
                .iter()
                .map(Vec::len)
                .find(|&len| len > 0)
                .unwrap_or(DEFAULT_DIM)
        };
        if dim > MAX_DIM {
            return Vec::new();
        }

        let query_f32 = embed_local_hash(query, dim);
        let (query_i8, scale) = quantize_i8(&query_f32);
        if !scale.is_finite() || scale <= 0.0 || query_i8.is_empty() {
            return Vec::new();
        }

        let mut scored: Vec<(String, f64)> = self
            .ids
            .iter()
            .zip(self.vectors.iter())
            .map(|(chunk_id, vec)| (chunk_id.clone(), cosine_i8(&query_i8, vec)))
            .collect();

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        scored
    }

    /// Estimate stack and heap RAM usage of this quantized index in bytes.
    pub fn approx_ram_bytes(&self) -> usize {
        let ids_bytes = self
            .ids
            .capacity()
            .saturating_mul(std::mem::size_of::<String>())
            .saturating_add(
                self.ids
                    .iter()
                    .fold(0_usize, |acc, id| acc.saturating_add(id.capacity())),
            );

        let vecs_bytes = self
            .vectors
            .capacity()
            .saturating_mul(std::mem::size_of::<Vec<i8>>())
            .saturating_add(self.vectors.iter().fold(0_usize, |acc, vec| {
                acc.saturating_add(vec.capacity().saturating_mul(std::mem::size_of::<i8>()))
            }));

        std::mem::size_of::<Self>()
            .saturating_add(self.provider.capacity())
            .saturating_add(ids_bytes)
            .saturating_add(vecs_bytes)
    }
}

#[derive(Serialize)]
struct OpenAiEmbeddingRequest<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Deserialize)]
struct OpenAiEmbeddingResponse {
    data: Vec<OpenAiEmbeddingItem>,
}

#[derive(Deserialize)]
struct OpenAiEmbeddingItem {
    #[serde(default)]
    index: Option<usize>,
    embedding: Vec<f32>,
}

fn resolve_embeddings_endpoint(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.ends_with("/embeddings") {
        Some(trimmed.to_string())
    } else {
        Some(format!("{trimmed}/embeddings"))
    }
}

fn l2_normalize_in_place(vec: &mut [f32]) {
    if !vec.iter().all(|v| v.is_finite()) {
        vec.fill(0.0);
        return;
    }
    let norm_sq: f64 = vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if norm_sq <= f64::MIN_POSITIVE || !norm_sq.is_finite() {
        vec.fill(0.0);
        return;
    }
    let inv_norm = norm_sq.sqrt().recip();
    for v in vec {
        *v = (f64::from(*v) * inv_norm) as f32;
    }
}

pub(crate) fn chunk_embedding_text(chunk: &BrainChunk) -> String {
    let mut parts: Vec<&str> = Vec::with_capacity(3);
    let title = chunk.doc_title.trim();
    if !title.is_empty() {
        parts.push(title);
    }
    let section = chunk.section.trim();
    if !section.is_empty() && section != title {
        parts.push(section);
    }
    let body = chunk.text.trim();
    if !body.is_empty() {
        parts.push(body);
    }

    let mut out = parts.join("\n");
    for tag in &chunk.tags {
        let t = tag.trim();
        if !t.is_empty() {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(t);
        }
    }
    if !chunk.created_at.trim().is_empty() {
        for (_, iso) in
            crate::brain::chunker::annotate_relative_date_anchors(body, &chunk.created_at)
        {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&iso);
        }
    }
    out
}

fn normalized_chars(nfc_text: &str) -> Vec<char> {
    let mut out = Vec::with_capacity(nfc_text.len());
    let mut prev_space = true;
    for ch in nfc_text.chars() {
        if ch.is_whitespace() || ch.is_control() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
            prev_space = false;
        }
    }
    if out.last() == Some(&' ') {
        out.pop();
    }
    out
}

#[inline]
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_bytes_dual(domain: &[u8], bytes: &[u8]) -> (u64, f64) {
    let h_bucket = splitmix64(fnv1a_update(fnv1a_update(FNV_OFFSET_BUCKET, domain), bytes));
    let h_sign = splitmix64(fnv1a_update(fnv1a_update(FNV_OFFSET_SIGN, domain), bytes));
    let sign = if (h_sign & 1) == 0 { 1.0 } else { -1.0 };
    (h_bucket, sign)
}

#[inline]
fn hash_chars_dual(domain: &[u8], chars: &[char]) -> (u64, f64) {
    let mut h_bucket = fnv1a_update(FNV_OFFSET_BUCKET, domain);
    let mut h_sign = fnv1a_update(FNV_OFFSET_SIGN, domain);
    let mut buf = [0_u8; 4];
    for &ch in chars {
        let encoded = ch.encode_utf8(&mut buf).as_bytes();
        h_bucket = fnv1a_update(h_bucket, encoded);
        h_sign = fnv1a_update(h_sign, encoded);
    }
    let bucket = splitmix64(h_bucket);
    let sign = if (splitmix64(h_sign) & 1) == 0 {
        1.0
    } else {
        -1.0
    };
    (bucket, sign)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::BrainDocKind;
    use tempfile::tempdir;

    fn make_chunk(id: &str, title: &str, text: &str) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: format!("doc-{id}"),
            doc_title: title.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: "default".to_string(),
            source: "unit-test".to_string(),
            source_path: None,
            section: String::new(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: 16,
            char_start: 0,
            char_end: text.len(),
            tags: Vec::new(),
            created_at: "2026-01-01T00:00:00Z".to_string(),
            content_hash: String::new(),
        }
    }

    #[test]
    fn test_cosine_similarity_edges() {
        let v1 = [1.0_f32, 0.0, 0.0];
        let v2 = [0.0_f32, 1.0, 0.0];
        let v3 = [-1.0_f32, 0.0, 0.0];
        let scaled = [3.0_f32, 4.0, 0.0];
        let unit = [0.6_f32, 0.8, 0.0];

        assert!((cosine_similarity(&v1, &v1) - 1.0).abs() < 1e-6);
        assert!(cosine_similarity(&v1, &v2).abs() < 1e-6);
        assert!((cosine_similarity(&v1, &v3) + 1.0).abs() < 1e-6);
        assert!((cosine_similarity(&scaled, &unit) - 1.0).abs() < 1e-6);

        // Mismatched lengths, empty, zero, and non-finite inputs are safe and return 0.0.
        assert!(cosine_similarity(&[1.0, 2.0], &[1.0]).abs() < 1e-12);
        assert!(cosine_similarity(&[], &[]).abs() < 1e-12);
        assert!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]).abs() < 1e-12);
        assert!(cosine_similarity(&[f32::NAN, 1.0], &[1.0, 1.0]).abs() < 1e-12);
        assert!(cosine_similarity(&[f32::INFINITY, 1.0], &[1.0, 1.0]).abs() < 1e-12);
    }

    #[test]
    fn test_embed_local_hash_deterministic_clamped_and_nfc() {
        let a = embed_local_hash("PanyaForge โรงงานปัญญา", 256);
        let b = embed_local_hash("PanyaForge โรงงานปัญญา", 256);
        assert_eq!(a.len(), 256);
        assert_eq!(a, b);

        let norm: f64 = a.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "expected unit norm, got {norm}");

        // Clamping bounds.
        assert_eq!(embed_local_hash("hello", 8).len(), MIN_DIM);
        assert_eq!(embed_local_hash("hello", 4096).len(), MAX_DIM);

        // Empty / whitespace input produces an all-zero vector without NaN.
        let empty = embed_local_hash("   \n\t  ", 64);
        assert_eq!(empty.len(), 64);
        assert!(empty.iter().all(|&v| v == 0.0));

        // NFC vs NFD equivalence.
        let nfc = embed_local_hash("caf\u{00e9} guide", 128);
        let nfd = embed_local_hash("caf\u{0065}\u{0301} guide", 128);
        assert_eq!(nfc, nfd);
    }

    #[test]
    fn test_thai_and_english_semantic_similarity() {
        let query = embed_local_hash("การ fine-tune โมเดลภาษาไทยด้วย LoRA บน Apple Silicon", 256);
        let related = embed_local_hash(
            "คู่มือ fine-tuning โมเดลภาษาไทย LoRA และ MLX บน Apple Silicon",
            256,
        );
        let unrelated = embed_local_hash(
            "สูตรต้มยำกุ้งน้ำข้นใส่ตะไคร้ใบมะกรูดและพริกขี้หนูสด",
            256,
        );

        let sim_related = cosine_similarity(&query, &related);
        let sim_unrelated = cosine_similarity(&query, &unrelated);
        assert!(
            sim_related > sim_unrelated + 0.2,
            "expected Thai+EN related ({sim_related}) >> unrelated ({sim_unrelated})"
        );

        // Typo / morphology sharing via char 3/4-grams.
        let typo_q = embed_local_hash("kuberntes deploymnt cluster", 256);
        let clean_doc = embed_local_hash("kubernetes deployment clusters guide", 256);
        let other_doc = embed_local_hash("chocolate banana pancake recipe", 256);
        assert!(
            cosine_similarity(&typo_q, &clean_doc) > cosine_similarity(&typo_q, &other_doc),
            "char n-grams should preserve similarity under minor typos"
        );
    }

    #[test]
    fn test_vector_index_save_load_roundtrip_and_search() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        assert_eq!(vector_index_path(&paths), paths.rag.join("vectors.json"));
        assert!(VectorIndex::load(&paths).expect("load missing").is_none());

        let chunks = vec![
            make_chunk(
                "c1",
                "Rust Hybrid RAG",
                "ระบบค้นหาข้อมูลแบบ Hybrid RAG ด้วย BM25 และ Vector Embeddings ในภาษา Rust",
            ),
            make_chunk(
                "c2",
                "Thai Cooking",
                "วิธีทำผัดกะเพราหมูสับไข่ดาวกรอบและน้ำปลาพริก",
            ),
            make_chunk(
                "c3",
                "MLX LoRA Training",
                "การเทรนโมเดลภาษาไทยด้วย MLX LoRA บนเครื่อง Mac Apple Silicon",
            ),
        ];

        let index = VectorIndex::build_local(&chunks, 128);
        assert_eq!(index.dim(), 128);
        assert_eq!(index.provider(), LOCAL_PROVIDER);
        assert_eq!(index.len(), 3);
        assert!(!index.is_empty());
        assert!(index.vector_for("c1").is_some());
        assert!(index.vector_for("missing").is_none());

        index.save(&paths).expect("save index");
        assert!(vector_index_path(&paths).is_file());

        let loaded = VectorIndex::load(&paths)
            .expect("load saved")
            .expect("index should exist");
        assert_eq!(loaded.dim(), index.dim());
        assert_eq!(loaded.provider(), index.provider());
        assert_eq!(loaded.len(), index.len());
        assert_eq!(loaded.vector_for("c1"), index.vector_for("c1"));

        let hits = loaded.search_text_local("ค้นหา Hybrid RAG Vector ใน Rust", 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, "c1");
        assert!(hits[0].1 > hits[1].1);

        assert!(loaded.search_text_local("   ", 5).is_empty());
        assert!(loaded.search_vector(&[0.0; 128], 5).is_empty());
        assert!(loaded.search_text_local("Rust", 0).is_empty());
    }

    #[test]
    fn test_resolve_embeddings_endpoint() {
        assert_eq!(
            resolve_embeddings_endpoint("http://localhost:11434/v1"),
            Some("http://localhost:11434/v1/embeddings".to_string())
        );
        assert_eq!(
            resolve_embeddings_endpoint("http://localhost:11434/v1/"),
            Some("http://localhost:11434/v1/embeddings".to_string())
        );
        assert_eq!(
            resolve_embeddings_endpoint("http://localhost:11434/v1/embeddings"),
            Some("http://localhost:11434/v1/embeddings".to_string())
        );
        assert_eq!(
            resolve_embeddings_endpoint("http://localhost:11434/v1/embeddings/"),
            Some("http://localhost:11434/v1/embeddings".to_string())
        );
        assert_eq!(resolve_embeddings_endpoint("   "), None);
    }

    #[tokio::test]
    async fn test_embed_texts_async_and_build_with_config_fallback() {
        let texts = vec![
            "PanyaForge local AI".to_string(),
            "ระบบความจำและการค้นหาภาษาไทย".to_string(),
        ];

        // 1. Unconfigured endpoint falls back to local_hash.
        let unconfigured = EmbeddingConfig {
            provider: OPENAI_COMPAT_PROVIDER.to_string(),
            dim: 128,
            endpoint_url: None,
            model: Some("nomic-embed-text".to_string()),
            api_key_env: None,
        };
        let (vecs, provider) = embed_texts_async(&texts, &unconfigured).await;
        assert_eq!(provider, LOCAL_PROVIDER);
        assert_eq!(vecs.len(), 2);
        assert_eq!(vecs[0], embed_local_hash(&texts[0], 128));

        // 2. Unreachable / invalid endpoint cleanly falls back to local_hash.
        let bad_endpoint = EmbeddingConfig {
            provider: OPENAI_COMPAT_PROVIDER.to_string(),
            dim: 96,
            endpoint_url: Some("invalid://not-a-real-host".to_string()),
            model: Some("text-embedding-3-small".to_string()),
            api_key_env: Some("NONEXISTENT_EMBED_API_KEY_ENV".to_string()),
        };
        let (vecs2, provider2) = embed_texts_async(&texts, &bad_endpoint).await;
        assert_eq!(provider2, LOCAL_PROVIDER);
        assert_eq!(vecs2.len(), 2);
        assert_eq!(vecs2[1], embed_local_hash(&texts[1], 96));

        // 3. build_with_config uses the same fallback cleanly.
        let chunks = vec![make_chunk("k1", "Fallback", "testing remote fallback")];
        let idx = VectorIndex::build_with_config(&chunks, &bad_endpoint).await;
        assert_eq!(idx.provider(), LOCAL_PROVIDER);
        assert_eq!(idx.dim(), 96);
        assert_eq!(idx.len(), 1);
    }

    #[test]
    fn test_validate_embedding_endpoint_loopback_and_malformed() {
        // Loopback targets are accepted even with allow_remote == false.
        assert_eq!(
            validate_embedding_endpoint("http://127.0.0.1:11434/v1", false)
                .expect("loopback IPv4 should be accepted"),
            "http://127.0.0.1:11434/v1"
        );
        assert_eq!(
            validate_embedding_endpoint("http://127.0.0.1:11434/v1/", false)
                .expect("trailing slash should normalize"),
            "http://127.0.0.1:11434/v1"
        );
        assert_eq!(
            validate_embedding_endpoint("http://localhost:11434/v1/embeddings", false)
                .expect("localhost should be accepted"),
            "http://localhost:11434/v1/embeddings"
        );
        assert_eq!(
            validate_embedding_endpoint("https://localhost:8443/v1", false)
                .expect("https localhost should be accepted"),
            "https://localhost:8443/v1"
        );
        assert_eq!(
            validate_embedding_endpoint("http://[::1]:11434/v1", false)
                .expect("IPv6 loopback should be accepted"),
            "http://[::1]:11434/v1"
        );

        // Non-http(s) schemes, credentials, query/fragment, control chars, and empty URLs are always rejected.
        for bad in [
            "",
            "   ",
            "ftp://127.0.0.1:11434/v1",
            "file:///etc/passwd",
            "gopher://127.0.0.1:11434/v1",
            "http://user:pass@127.0.0.1:11434/v1",
            "http://secret@localhost:11434/v1",
            "http://127.0.0.1:11434/v1?foo=bar",
            "http://127.0.0.1:11434/v1#section",
            "http://127.0.0.1:11434/v1\nX-Injected: 1",
        ] {
            assert!(
                validate_embedding_endpoint(bad, false).is_err(),
                "expected rejection (allow_remote=false) for {bad:?}"
            );
            assert!(
                validate_embedding_endpoint(bad, true).is_err(),
                "expected rejection (allow_remote=true) for {bad:?}"
            );
        }
    }

    #[test]
    fn test_validate_embedding_endpoint_ssrf_and_remote_gating() {
        // Public remote endpoints are rejected when allow_remote == false and allowed when true.
        for remote in [
            "https://api.openai.com/v1",
            "https://api.voyageai.com/v1",
            "https://1.1.1.1/v1",
        ] {
            assert!(
                validate_embedding_endpoint(remote, false).is_err(),
                "expected non-loopback rejection for {remote:?}"
            );
            assert_eq!(
                validate_embedding_endpoint(remote, true)
                    .expect("public remote endpoint should be accepted when allow_remote=true"),
                remote
            );
        }

        // Cloud metadata, private networks, link-local, CGNAT, ULA, and unspecified addresses are ALWAYS rejected.
        for ssrf in [
            "http://169.254.169.254/latest/meta-data/",
            "http://169.254.170.2/v2/credentials",
            "http://169.254.0.1/v1",
            "http://192.168.1.50:11434/v1",
            "http://10.0.0.8:8000/v1",
            "http://172.16.0.1:8000/v1",
            "http://0.0.0.0:11434/v1",
            "http://[::]:11434/v1",
            "http://[::ffff:169.254.169.254]/v1",
            "http://[::ffff:0.0.0.0]:11434/v1",
            "http://[fe80::1]:11434/v1",
            "http://[fd00:ec2::254]/latest/meta-data/",
            "http://100.100.100.200/latest/meta-data/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://metadata.goog/",
            "http://instance-data/latest/",
        ] {
            assert!(
                validate_embedding_endpoint(ssrf, false).is_err(),
                "expected SSRF rejection (allow_remote=false) for {ssrf:?}"
            );
            assert!(
                validate_embedding_endpoint(ssrf, true).is_err(),
                "expected SSRF rejection (allow_remote=true) for {ssrf:?}"
            );
        }
    }

    #[test]
    fn test_validate_embedding_endpoint_schemes_and_userinfo_smuggling() {
        // Legitimate localhost endpoints work regardless of allow_remote.
        for local in [
            "http://127.0.0.1:11434",
            "http://localhost:8000",
            "http://[::1]:8080",
            "http://[::ffff:127.0.0.1]:11434/v1",
            "http://LOCALHOST:8000/v1",
        ] {
            assert!(
                validate_embedding_endpoint(local, false).is_ok(),
                "expected localhost acceptance (allow_remote=false) for {local:?}"
            );
            assert!(
                validate_embedding_endpoint(local, true).is_ok(),
                "expected localhost acceptance (allow_remote=true) for {local:?}"
            );
        }

        // Non-http(s) schemes, backslash tricks, and userinfo credential smuggling are always blocked.
        for blocked in [
            "file:///etc/passwd",
            "ftp://127.0.0.1:11434/v1",
            "gopher://127.0.0.1:11434/_GET",
            "javascript:alert(1)",
            "data:text/plain;base64,SGVsbG8=",
            "ws://127.0.0.1:11434/v1",
            "http:127.0.0.1:11434/v1",
            "http:\\\\127.0.0.1:11434/v1",
            "http://user:pass@127.0.0.1:11434/v1",
            "https://user:pass@api.openai.com/v1",
            "http://127.0.0.1@169.254.169.254/latest/meta-data/",
            "http://localhost:80@169.254.169.254/latest/meta-data/",
            "http://@127.0.0.1:11434/v1",
            "http://:@localhost:8000/v1",
            "http://127.0.0.1\\@169.254.169.254/v1",
            "http://127.0.0.1%40169.254.169.254/v1",
            "http://127.0.0.1:11434/v1 extra",
        ] {
            assert!(
                validate_embedding_endpoint(blocked, false).is_err(),
                "expected rejection (allow_remote=false) for {blocked:?}"
            );
            assert!(
                validate_embedding_endpoint(blocked, true).is_err(),
                "expected rejection (allow_remote=true) for {blocked:?}"
            );
        }
    }

    #[test]
    fn test_validate_embedding_endpoint_ipv4_private_cgnat_and_alternate_encodings() {
        // Blocked IPv4 ranges: link-local, CGNAT, RFC1918, 0.0.0.0/8, multicast, broadcast, reserved.
        for blocked_ipv4 in [
            "http://169.254.0.1/v1",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/v1",
            "http://100.100.100.200/latest/meta-data/",
            "http://100.127.255.254/v1",
            "http://10.0.0.1:8000/v1",
            "http://10.255.255.254/v1",
            "http://172.16.0.1:8000/v1",
            "http://172.31.255.254/v1",
            "http://192.168.0.1/v1",
            "http://192.168.1.50:11434/v1",
            "http://0.0.0.0:11434/v1",
            "http://0.0.0.1:11434/v1",
            "http://0.1.2.3/v1",
            "http://224.0.0.1/v1",
            "http://239.255.255.250/v1",
            "http://240.0.0.1/v1",
            "http://255.255.255.255/v1",
        ] {
            assert!(
                validate_embedding_endpoint(blocked_ipv4, false).is_err(),
                "expected IPv4 SSRF rejection (allow_remote=false) for {blocked_ipv4:?}"
            );
            assert!(
                validate_embedding_endpoint(blocked_ipv4, true).is_err(),
                "expected IPv4 SSRF rejection (allow_remote=true) for {blocked_ipv4:?}"
            );
        }

        // Numeric / alternate IPv4 representations must always be rejected (even when mapping to loopback).
        for alternate in [
            "http://2130706433:11434/v1",
            "http://2852039166/latest/meta-data/",
            "http://167772161/v1",
            "http://0x7f000001:11434/v1",
            "http://0X7F000001:11434/v1",
            "http://0xa9fea9fe/latest/meta-data/",
            "http://0x7f.0.0.1:11434/v1",
            "http://0x7f.0x0.0x0.0x1:11434/v1",
            "http://0177.0.0.1:11434/v1",
            "http://0177.0000.0000.0001:11434/v1",
            "http://0251.0376.0251.0376/latest/meta-data/",
            "http://169.254.43518/latest/meta-data/",
            "http://127.1:11434/v1",
            "http://127.0.1:11434/v1",
            "http://10.1/v1",
            "http://127.0.0.1.:11434/v1",
        ] {
            assert!(
                validate_embedding_endpoint(alternate, false).is_err(),
                "expected alternate IPv4 rejection (allow_remote=false) for {alternate:?}"
            );
            assert!(
                validate_embedding_endpoint(alternate, true).is_err(),
                "expected alternate IPv4 rejection (allow_remote=true) for {alternate:?}"
            );
        }

        // Public IPv4 boundary addresses outside CGNAT/RFC1918 remain valid when allow_remote=true.
        for public_boundary in [
            "https://100.63.255.255/v1",
            "https://100.128.0.1/v1",
            "https://172.15.255.255/v1",
            "https://172.32.0.1/v1",
        ] {
            assert!(validate_embedding_endpoint(public_boundary, false).is_err());
            assert_eq!(
                validate_embedding_endpoint(public_boundary, true)
                    .expect("public boundary IPv4 should pass when allow_remote=true"),
                public_boundary
            );
        }
    }

    #[test]
    fn test_validate_embedding_endpoint_ipv6_and_metadata_hostnames() {
        // Blocked IPv6: link-local, site-local, ULA, unspecified, multicast, IPv4-mapped private/metadata,
        // IPv4-compatible, IPv4-translated, and NAT64 internal targets.
        for blocked_v6 in [
            "http://[fe80::1]:8080/v1",
            "http://[febf::1234]:8080/v1",
            "http://[fec0::1]:8080/v1",
            "http://[fc00::1]:8080/v1",
            "http://[fd12:3456:789a::1]:8080/v1",
            "http://[fd00:ec2::254]/latest/meta-data/",
            "http://[::]:8080/v1",
            "http://[ff02::1]:8080/v1",
            "http://[::ffff:169.254.169.254]/latest/meta-data/",
            "http://[::ffff:a9fe:a9fe]/latest/meta-data/",
            "http://[::ffff:10.0.0.1]:8000/v1",
            "http://[::ffff:172.16.0.1]:8000/v1",
            "http://[::ffff:192.168.1.10]:8000/v1",
            "http://[::ffff:100.100.100.200]/v1",
            "http://[::ffff:0.0.0.0]:8000/v1",
            "http://[::169.254.169.254]/v1",
            "http://[::10.0.0.1]/v1",
            "http://[::ffff:0:169.254.169.254]/v1",
            "http://[64:ff9b::169.254.169.254]/v1",
            "http://[64:ff9b::10.0.0.1]/v1",
            "http://[64:ff9b::127.0.0.1]/v1",
            "http://[64:ff9b:1::1]/v1",
        ] {
            assert!(
                validate_embedding_endpoint(blocked_v6, false).is_err(),
                "expected IPv6 SSRF rejection (allow_remote=false) for {blocked_v6:?}"
            );
            assert!(
                validate_embedding_endpoint(blocked_v6, true).is_err(),
                "expected IPv6 SSRF rejection (allow_remote=true) for {blocked_v6:?}"
            );
        }

        // Global unicast IPv6 works when allow_remote=true.
        assert!(validate_embedding_endpoint("https://[2606:4700:4700::1111]/v1", false).is_err());
        assert!(validate_embedding_endpoint("https://[2606:4700:4700::1111]/v1", true).is_ok());

        // Blocked metadata, *.internal, and *.local hostnames (except localhost).
        for blocked_host in [
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://METADATA.GOOGLE.INTERNAL./computeMetadata/v1/",
            "http://metadata.goog/computeMetadata/v1/",
            "http://sub.metadata.goog/v1",
            "http://metadata/latest/",
            "http://instance-data/latest/",
            "http://service.internal/v1",
            "http://db.corp.internal:8080/v1",
            "http://internal/v1",
            "http://mybox.local:11434/v1",
            "http://PRINTER.LOCAL./v1",
            "http://local/v1",
        ] {
            assert!(
                validate_embedding_endpoint(blocked_host, false).is_err(),
                "expected hostname SSRF rejection (allow_remote=false) for {blocked_host:?}"
            );
            assert!(
                validate_embedding_endpoint(blocked_host, true).is_err(),
                "expected hostname SSRF rejection (allow_remote=true) for {blocked_host:?}"
            );
        }
    }

    #[tokio::test]
    async fn test_embed_texts_async_rejects_ssrf_and_falls_back_to_local_hash() {
        let texts = vec!["SSRF protection fallback verification".to_string()];

        for blocked_url in [
            "http://169.254.169.254/latest/meta-data",
            "http://metadata.google.internal/computeMetadata/v1",
            "http://user:pass@127.0.0.1:11434/v1",
        ] {
            let cfg = EmbeddingConfig {
                provider: OPENAI_COMPAT_PROVIDER.to_string(),
                dim: 64,
                endpoint_url: Some(blocked_url.to_string()),
                model: Some("text-embedding-3-small".to_string()),
                api_key_env: None,
            };
            let (vecs, provider) = embed_texts_async(&texts, &cfg).await;
            assert_eq!(provider, LOCAL_PROVIDER, "expected local_hash fallback for {blocked_url}");
            assert_eq!(vecs.len(), 1);
            assert_eq!(vecs[0], embed_local_hash(&texts[0], 64));
        }

        let ssrf_cfg = EmbeddingConfig {
            provider: OPENAI_COMPAT_PROVIDER.to_string(),
            dim: 64,
            endpoint_url: Some("http://169.254.169.254/latest/meta-data".to_string()),
            model: None,
            api_key_env: None,
        };
        let chunks = vec![make_chunk("s1", "SSRF Guard", "local fallback chunk")];
        let idx = VectorIndex::build_with_config(&chunks, &ssrf_cfg).await;
        assert_eq!(idx.provider(), LOCAL_PROVIDER);
        assert_eq!(idx.dim(), 64);
        assert_eq!(idx.len(), 1);
    }

    #[test]
    fn test_similar_chunks_semantic_backlinks() {
        let chunks = vec![
            make_chunk(
                "c1",
                "Rust Hybrid RAG",
                "Hybrid RAG search combining BM25 lexical scoring and dense vector embeddings in Rust",
            ),
            make_chunk(
                "c2",
                "Vector Search in Rust",
                "Dense vector embeddings with BM25 hybrid RAG retrieval pipeline written in Rust",
            ),
            make_chunk(
                "c3",
                "MLX LoRA Fine-Tuning",
                "Fine-tuning Thai language models with MLX LoRA on Apple Silicon GPUs",
            ),
            make_chunk(
                "c4",
                "Thai Cooking Recipe",
                "สูตรต้มยำกุ้งน้ำข้นใส่ตะไคร้ใบมะกรูดและพริกขี้หนูสด",
            ),
            make_chunk("c_empty", "", "   "),
        ];

        let index = VectorIndex::build_local(&chunks, 256);

        let all_related = index.similar_chunks("c1", 5, -1.0);
        assert_eq!(all_related.len(), 4);
        assert!(!all_related.iter().any(|(id, _)| id == "c1"));
        assert_eq!(all_related[0].0, "c2");
        assert!(all_related.windows(2).all(|w| w[0].1 >= w[1].1));

        // Threshold filters out less-similar notes.
        let top_score = all_related[0].1;
        let unrelated_score = all_related
            .iter()
            .find(|(id, _)| id == "c4")
            .expect("c4 present")
            .1;
        assert!(top_score > unrelated_score + 0.15);

        let cutoff = (top_score + unrelated_score) * 0.5;
        let filtered = index.similar_chunks("c1", 5, cutoff);
        assert!(filtered.iter().any(|(id, _)| id == "c2"));
        assert!(!filtered.iter().any(|(id, _)| id == "c4"));
        assert!(filtered.iter().all(|(_, sim)| *sim >= cutoff));

        // top_k cap and boundary inputs.
        assert_eq!(index.similar_chunks("c1", 1, -1.0).len(), 1);
        assert!(index.similar_chunks("c1", 0, -1.0).is_empty());
        assert!(index.similar_chunks("c1", 5, 1.1).is_empty());
        assert!(index.similar_chunks("c1", 5, f64::NAN).is_empty());
        assert!(index.similar_chunks("missing", 5, 0.0).is_empty());
        assert!(index.similar_chunks("c_empty", 5, -1.0).is_empty());
    }

    #[test]
    fn test_upsert_local_and_remove_chunk() {
        let initial = vec![
            make_chunk(
                "c1",
                "Rust Hybrid RAG",
                "BM25 and dense vector embeddings in Rust",
            ),
            make_chunk(
                "c2",
                "MLX LoRA",
                "Apple Silicon LoRA model fine-tuning workflow",
            ),
        ];
        let mut index = VectorIndex::build_local(&initial, 128);
        assert_eq!(index.len(), 2);

        // Insert a brand-new chunk.
        let added = make_chunk(
            "c3",
            "Thai Cooking",
            "วิธีทำผัดกะเพราหมูสับไข่ดาวกรอบและน้ำปลาพริก",
        );
        index.upsert_local(&added);
        assert_eq!(index.len(), 3);
        let expected_c3 = embed_local_hash(&chunk_embedding_text(&added), 128);
        assert_eq!(index.vector_for("c3"), Some(expected_c3.as_slice()));

        // Replace an existing chunk in-place.
        let prev_c1 = index.vector_for("c1").expect("c1 exists").to_vec();
        let updated_c1 = make_chunk(
            "c1",
            "Kubernetes Ops",
            "Kubernetes pod autoscaling and helm deployment charts",
        );
        index.upsert_local(&updated_c1);
        assert_eq!(index.len(), 3);
        assert_ne!(index.vector_for("c1"), Some(prev_c1.as_slice()));
        let hits = index.search_text_local("kubernetes helm pod deployment", 1);
        assert_eq!(hits[0].0, "c1");

        // Remove existing and missing chunks.
        assert!(index.remove_chunk("c1"));
        assert_eq!(index.len(), 2);
        assert!(index.vector_for("c1").is_none());
        assert!(!index.remove_chunk("c1"));
        assert!(!index.remove_chunk("never-existed"));

        // Upsert into a fresh default index initializes dim and provider.
        let mut fresh = VectorIndex::default();
        fresh.upsert_local(&added);
        assert_eq!(fresh.dim(), DEFAULT_DIM);
        assert_eq!(fresh.provider(), LOCAL_PROVIDER);
        assert_eq!(fresh.len(), 1);
        assert_eq!(fresh.vector_for("c3").map(<[f32]>::len), Some(DEFAULT_DIM));
    }

    #[test]
    fn test_centroid_normalization_and_edges() {
        let a = [1.0_f32, 0.0, 0.0];
        let b = [0.0_f32, 1.0, 0.0];
        let c = centroid(&[a.as_slice(), b.as_slice()]);
        assert_eq!(c.len(), 3);
        let expected_xy = std::f32::consts::FRAC_1_SQRT_2;
        assert!((c[0] - expected_xy).abs() < 1e-6);
        assert!((c[1] - expected_xy).abs() < 1e-6);
        assert!(c[2].abs() < 1e-6);
        let norm: f64 = c
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
        assert!((cosine_similarity(&c, &a) - cosine_similarity(&c, &b)).abs() < 1e-6);

        // Single unnormalized vector is L2-normalized.
        let scaled = [3.0_f32, 4.0];
        let single = centroid(&[scaled.as_slice()]);
        assert!((single[0] - 0.6).abs() < 1e-6);
        assert!((single[1] - 0.8).abs() < 1e-6);

        // Cluster centroid stays closer to cluster members than to unrelated text.
        let v_rag1 = embed_local_hash("Rust hybrid RAG BM25 vector search engine", 256);
        let v_rag2 = embed_local_hash("Rust vector embeddings and BM25 hybrid retrieval", 256);
        let v_other = embed_local_hash("สูตรผัดไทยกุ้งสดเส้นจันท์และน้ำมะขามเปียก", 256);
        let cluster = centroid(&[v_rag1.as_slice(), v_rag2.as_slice()]);
        let cluster_norm: f64 = cluster
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        assert!((cluster_norm - 1.0).abs() < 1e-5);
        assert!(cosine_similarity(&cluster, &v_rag1) > cosine_similarity(&cluster, &v_other) + 0.3);
        assert!(cosine_similarity(&cluster, &v_rag2) > cosine_similarity(&cluster, &v_other) + 0.3);

        // Edge cases: empty inputs, canceling vectors, and invalid/mismatched slices.
        assert!(centroid(&[]).is_empty());
        let empty: &[f32] = &[];
        assert!(centroid(&[empty]).is_empty());

        let pos = [1.0_f32, 0.0];
        let neg = [-1.0_f32, 0.0];
        assert_eq!(
            centroid(&[pos.as_slice(), neg.as_slice()]),
            vec![0.0_f32, 0.0]
        );

        let short = [1.0_f32];
        let nan_vec = [f32::NAN, 1.0_f32];
        let filtered = centroid(&[pos.as_slice(), short.as_slice(), nan_vec.as_slice()]);
        assert!((filtered[0] - 1.0).abs() < 1e-6);
        assert!(filtered[1].abs() < 1e-6);
    }

    #[test]
    fn test_quantize_i8_and_cosine_i8_accuracy_and_edges() {
        let samples = [
            "Rust hybrid RAG BM25 dense vector embeddings search",
            "Dense vector embeddings with BM25 hybrid retrieval in Rust",
            "การ fine-tune โมเดลภาษาไทยด้วย MLX LoRA บน Apple Silicon",
            "สูตรต้มยำกุ้งน้ำข้นใส่ตะไคร้ใบมะกรูดและพริกขี้หนูสด",
        ];

        let f32_vecs: Vec<Vec<f32>> = samples
            .iter()
            .map(|text| embed_local_hash(text, 256))
            .collect();
        let quantized: Vec<(Vec<i8>, f32)> = f32_vecs.iter().map(|v| quantize_i8(v)).collect();

        for (orig, (q, scale)) in f32_vecs.iter().zip(quantized.iter()) {
            assert_eq!(q.len(), orig.len());
            assert!(*scale > 0.0);
            assert!(q.iter().all(|&v| v != i8::MIN));
            for (&o, &qv) in orig.iter().zip(q.iter()) {
                let reconstructed = f32::from(qv) * *scale;
                assert!(
                    (reconstructed - o).abs() <= *scale * 0.5 + 1e-6,
                    "reconstruction error too large: orig={o}, recon={reconstructed}, scale={scale}"
                );
            }
        }

        // Pairwise cosine similarity between quantized vectors must stay within 0.02 of f32 cosine.
        for (i, va) in f32_vecs.iter().enumerate() {
            for (j, vb) in f32_vecs.iter().enumerate() {
                let exact = cosine_similarity(va, vb);
                let approx = cosine_i8(&quantized[i].0, &quantized[j].0);
                let err = (exact - approx).abs();
                assert!(
                    err < 0.02,
                    "pair ({i}, {j}) quantization error too high: exact={exact}, approx={approx}, err={err}"
                );
            }
        }

        // Analytic unit vectors.
        let (qx, _) = quantize_i8(&[1.0, 0.0, 0.0]);
        let (qy, _) = quantize_i8(&[0.0, 1.0, 0.0]);
        let (qneg, _) = quantize_i8(&[-1.0, 0.0, 0.0]);
        let (qdiag, _) = quantize_i8(&[0.6, 0.8, 0.0]);
        assert!((cosine_i8(&qx, &qx) - 1.0).abs() < 1e-12);
        assert!(cosine_i8(&qx, &qy).abs() < 1e-12);
        assert!((cosine_i8(&qx, &qneg) + 1.0).abs() < 1e-12);
        assert!((cosine_i8(&qx, &qdiag) - 0.6).abs() < 0.02);

        // Edge cases: empty, zero, non-finite, mismatched lengths, and i8::MIN safety.
        let (q_empty, s_empty) = quantize_i8(&[]);
        assert!(q_empty.is_empty());
        assert!(s_empty.abs() < 1e-12);

        let (q_zero, s_zero) = quantize_i8(&[0.0, 0.0, 0.0]);
        assert_eq!(q_zero, vec![0_i8; 3]);
        assert!(s_zero.abs() < 1e-12);

        let (q_nan, s_nan) = quantize_i8(&[f32::NAN, 1.0]);
        assert_eq!(q_nan, vec![0_i8; 2]);
        assert!(s_nan.abs() < 1e-12);

        let (q_inf, s_inf) = quantize_i8(&[f32::INFINITY, 1.0]);
        assert_eq!(q_inf, vec![0_i8; 2]);
        assert!(s_inf.abs() < 1e-12);

        assert!(cosine_i8(&[], &[]).abs() < 1e-12);
        assert!(cosine_i8(&[1, 2], &[1]).abs() < 1e-12);
        assert!(cosine_i8(&[0, 0], &[10, 20]).abs() < 1e-12);
        assert!((cosine_i8(&[i8::MIN, 0], &[i8::MIN, 0]) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_vector_index_health() {
        let empty = VectorIndex::default();
        let empty_health = empty.health();
        assert_eq!(empty_health.count, 0);
        assert_eq!(empty_health.dim, 0);
        assert!(empty_health.provider.is_empty());
        assert_eq!(empty_health.zero_vectors, 0);
        assert!(empty_health.mean_l2_norm.abs() < 1e-12);
        assert!(empty_health.approx_ram_bytes >= std::mem::size_of::<VectorIndex>());

        let chunks = vec![
            make_chunk("c1", "Rust RAG", "BM25 and dense vector embeddings in Rust"),
            make_chunk("c2", "MLX LoRA", "Fine-tuning Thai models on Apple Silicon"),
            make_chunk("c3", "Thai Food", "สูตรผัดกะเพราหมูสับไข่ดาวกรอบ"),
            make_chunk("c_zero", "", "   \t\n  "),
        ];
        let mut index = VectorIndex::build_local(&chunks, 128);

        let health = index.health();
        assert_eq!(health.count, 4);
        assert_eq!(health.dim, 128);
        assert_eq!(health.provider, LOCAL_PROVIDER);
        assert_eq!(health.zero_vectors, 1);
        assert!(
            (health.mean_l2_norm - 0.75).abs() < 1e-4,
            "expected mean_l2_norm ~0.75, got {}",
            health.mean_l2_norm
        );
        assert!(health.approx_ram_bytes >= 4 * 128 * std::mem::size_of::<f32>());

        // Serialization roundtrip.
        let json = serde_json::to_string(&health).expect("serialize health");
        let parsed: VectorIndexHealth = serde_json::from_str(&json).expect("deserialize health");
        assert_eq!(parsed.count, health.count);
        assert_eq!(parsed.dim, health.dim);
        assert_eq!(parsed.provider, health.provider);
        assert_eq!(parsed.zero_vectors, health.zero_vectors);
        assert!((parsed.mean_l2_norm - health.mean_l2_norm).abs() < 1e-12);
        assert_eq!(parsed.approx_ram_bytes, health.approx_ram_bytes);

        // Removing the zero vector brings zero_vectors to 0 and mean_l2_norm to ~1.0.
        assert!(index.remove_chunk("c_zero"));
        let clean_health = index.health();
        assert_eq!(clean_health.count, 3);
        assert_eq!(clean_health.zero_vectors, 0);
        assert!(
            (clean_health.mean_l2_norm - 1.0).abs() < 1e-4,
            "expected mean_l2_norm ~1.0, got {}",
            clean_health.mean_l2_norm
        );
        assert!(clean_health.approx_ram_bytes < health.approx_ram_bytes);
    }

    #[test]
    fn test_quantized_vector_index_memory_and_recall_parity() {
        let chunks = vec![
            make_chunk(
                "rag_1",
                "Rust Hybrid RAG Architecture",
                "ระบบค้นหาข้อมูลแบบ Hybrid RAG ผสมผสาน BM25 และ dense vector embeddings ในภาษา Rust",
            ),
            make_chunk(
                "rag_2",
                "Vector Search Engine in Rust",
                "การทำ vector search ด้วย cosine similarity และ RRF ranking สำหรับ Second Brain ใน Rust",
            ),
            make_chunk(
                "rag_3",
                "Thai Tokenizer for RAG",
                "ตัวตัดคำภาษาไทยและ character n-grams สำหรับระบบค้นหา Hybrid RAG และ BM25",
            ),
            make_chunk(
                "mlx_1",
                "MLX LoRA Thai Fine-Tuning",
                "การ fine-tune โมเดลภาษาไทยด้วย MLX LoRA บนเครื่อง Mac Apple Silicon GPU",
            ),
            make_chunk(
                "mlx_2",
                "Apple Silicon Local LLM Training",
                "คู่มือเทรนโมเดล LLM ภาษาไทยแบบ QLoRA และ MLX บน Apple Silicon unified memory",
            ),
            make_chunk(
                "mlx_3",
                "Dataset Curation for LoRA",
                "การเตรียมชุดข้อมูล JSONL สำหรับ fine-tuning โมเดลภาษาไทยด้วย LoRA adapter",
            ),
            make_chunk(
                "food_1",
                "สูตรต้มยำกุ้งน้ำข้น",
                "ต้มยำกุ้งแม่น้ำน้ำข้นใส่ข่าตะไคร้ใบมะกรูดพริกขี้หนูสวนและนมสดรสแซ่บ",
            ),
            make_chunk(
                "food_2",
                "ผัดกะเพราหมูสับไข่ดาว",
                "วิธีทำผัดกะเพราหมูสับพริกกระเทียมใบกะเพราแท้เสิร์ฟพร้อมไข่ดาวกรอบและน้ำปลาพริก",
            ),
            make_chunk(
                "food_3",
                "ส้มตำไทยรสเด็ด",
                "สูตรส้มตำไทยมะละกอสับถั่วลิสงคั่วกุ้งแห้งมะนาวสดน้ำปลาและน้ำตาลปี๊บ",
            ),
            make_chunk(
                "k8s_1",
                "Kubernetes Cluster Deployment",
                "Kubernetes pod autoscaling, rolling deployment strategies, and Helm charts for microservices",
            ),
            make_chunk(
                "k8s_2",
                "Docker Container Networking",
                "Docker container networking, multi-stage builds, and Kubernetes ingress controller setup",
            ),
            make_chunk(
                "k8s_3",
                "DevOps Observability Stack",
                "Prometheus metrics, Grafana dashboards, and Kubernetes cluster health monitoring",
            ),
            make_chunk(
                "fin_1",
                "ภาษีมูลค่าเพิ่มและบัญชีธุรกิจ",
                "คู่มือการยื่นภาษีมูลค่าเพิ่ม VAT 7% การออกใบกำกับภาษีและสรุปรายรับรายจ่ายบริษัท",
            ),
            make_chunk(
                "fin_2",
                "การวิเคราะห์งบการเงินและกระแสเงินสด",
                "วิธีอ่านงบกำไรขาดทุน งบดุล และงบกระแสเงินสด cashflow เพื่อวางแผนการเงินธุรกิจ",
            ),
            make_chunk(
                "fin_3",
                "วางแผนภาษีนิติบุคคล",
                "เทคนิคการวางแผนภาษีเงินได้นิติบุคคลและค่าใช้จ่ายลดหย่อนทางบัญชีในประเทศไทย",
            ),
        ];

        let index = VectorIndex::build_local(&chunks, 256);
        let q_index = index.to_quantized_i8();

        assert_eq!(q_index.dim, 256);
        assert_eq!(q_index.provider, LOCAL_PROVIDER);
        assert_eq!(q_index.ids.len(), chunks.len());
        assert_eq!(q_index.vectors.len(), chunks.len());

        // Exact 4x vector payload reduction (f32 = 4 bytes/elem vs i8 = 1 byte/elem).
        let f32_payload_bytes: usize = chunks
            .iter()
            .filter_map(|c| index.vector_for(&c.id))
            .map(std::mem::size_of_val)
            .sum();
        let i8_payload_bytes: usize = q_index
            .vectors
            .iter()
            .map(|v| v.len() * std::mem::size_of::<i8>())
            .sum();
        assert_eq!(f32_payload_bytes, i8_payload_bytes * 4);

        // End-to-end RAM estimate reflects major memory savings (~3.4x at dim=256).
        let f32_ram = index.health().approx_ram_bytes;
        let i8_ram = q_index.approx_ram_bytes();
        assert!(i8_ram >= i8_payload_bytes);
        assert!(i8_ram < f32_ram);
        let ram_ratio = (f32_ram as f64) / (i8_ram as f64);
        assert!(
            ram_ratio > 3.0,
            "expected >3.0x total RAM reduction at dim=256, got {ram_ratio:.2}x (f32={f32_ram}, i8={i8_ram})"
        );

        // High top-3 recall parity (>= 80% overlap) across Thai + English queries.
        let queries = [
            "ค้นหาข้อมูล Hybrid RAG BM25 และ vector embeddings ในภาษา Rust",
            "การ fine-tune โมเดลภาษาไทยด้วย MLX LoRA บน Apple Silicon",
            "สูตรอาหารไทย ต้มยำกุ้ง ผัดกะเพรา ใบมะกรูด พริกขี้หนู",
            "Kubernetes pod deployment Docker container Helm charts",
            "ภาษีมูลค่าเพิ่ม งบการเงิน กระแสเงินสด และบัญชีธุรกิจ",
            "Thai tokenizer vector search cosine similarity Rust",
        ];

        let mut total_overlap = 0_usize;
        let mut total_expected = 0_usize;

        for query in queries {
            let exact = index.search_text_local(query, 3);
            let quant = q_index.search_text_local(query, 3);
            assert_eq!(exact.len(), 3);
            assert_eq!(quant.len(), 3);
            assert!(quant.windows(2).all(|w| w[0].1 >= w[1].1));

            let exact_ids: HashSet<&str> = exact.iter().map(|(id, _)| id.as_str()).collect();
            let overlap = quant
                .iter()
                .filter(|(id, _)| exact_ids.contains(id.as_str()))
                .count();
            total_overlap += overlap;
            total_expected += 3;

            for (id, q_score) in &quant {
                if let Some((_, f_score)) = exact.iter().find(|(eid, _)| eid == id) {
                    assert!(
                        (f_score - q_score).abs() < 0.03,
                        "score drift too large for query '{query}', id '{id}': f32={f_score}, i8={q_score}"
                    );
                }
            }
        }

        let recall = (total_overlap as f64) / (total_expected as f64);
        assert!(
            recall >= 0.80,
            "expected >= 80% top-3 recall parity, got {:.1}% ({total_overlap}/{total_expected})",
            recall * 100.0
        );
    }

    #[test]
    fn test_quantized_vector_index_edges_and_serde_roundtrip() {
        let empty = VectorIndex::default().to_quantized_i8();
        assert_eq!(empty.dim, 0);
        assert!(empty.ids.is_empty());
        assert!(empty.vectors.is_empty());
        assert!(empty.search_text_local("Rust RAG", 3).is_empty());
        assert!(empty.approx_ram_bytes() >= std::mem::size_of::<QuantizedVectorIndex>());

        let chunks = vec![
            make_chunk("c1", "Rust RAG", "Hybrid RAG BM25 vector search in Rust"),
            make_chunk("c2", "Thai Food", "สูตรผัดกะเพราหมูสับไข่ดาวกรอบ"),
            make_chunk("c_zero", "", "   \t\n  "),
        ];
        let q_index = VectorIndex::build_local(&chunks, 128).to_quantized_i8();

        // Empty query / zero top_k edge cases.
        assert!(q_index.search_text_local("   ", 3).is_empty());
        assert!(q_index.search_text_local("Rust", 0).is_empty());

        // Serde JSON roundtrip preserves structure and search output.
        let json = serde_json::to_string(&q_index).expect("serialize quantized index");
        let parsed: QuantizedVectorIndex =
            serde_json::from_str(&json).expect("deserialize quantized index");
        assert_eq!(parsed.dim, q_index.dim);
        assert_eq!(parsed.provider, q_index.provider);
        assert_eq!(parsed.ids, q_index.ids);
        assert_eq!(parsed.vectors, q_index.vectors);

        let before = q_index.search_text_local("Rust vector search", 3);
        let after = parsed.search_text_local("Rust vector search", 3);
        assert_eq!(before.len(), 3);
        assert_eq!(before.len(), after.len());
        assert_eq!(before[0].0, "c1");
        for ((id_a, score_a), (id_b, score_b)) in before.iter().zip(after.iter()) {
            assert_eq!(id_a, id_b);
            assert!((score_a - score_b).abs() < 1e-12);
        }
    }

    #[test]
    fn test_vector_index_and_quantized_nan_inf_safety() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let mut vectors = BTreeMap::new();
        vectors.insert("good_a".to_string(), vec![1.0_f32, 0.0, 0.0]);
        vectors.insert("good_b".to_string(), vec![0.6_f32, 0.8, 0.0]);
        vectors.insert("bad_nan".to_string(), vec![f32::NAN, 1.0, 0.0]);
        vectors.insert("bad_pos_inf".to_string(), vec![f32::INFINITY, 1.0, 0.0]);
        vectors.insert("bad_neg_inf".to_string(), vec![f32::NEG_INFINITY, 1.0, 0.0]);

        let corrupted = VectorIndex {
            dim: 3,
            provider: LOCAL_PROVIDER.to_string(),
            vectors,
            ..Default::default()
        };

        // Query vectors with any NaN or Inf element return empty results (even with finite elements present).
        assert!(corrupted.search_vector(&[f32::NAN, 1.0, 0.0], 5).is_empty());
        assert!(corrupted
            .search_vector(&[f32::INFINITY, 1.0, 0.0], 5)
            .is_empty());
        assert!(corrupted
            .search_vector(&[f32::NEG_INFINITY, 1.0, 0.0], 5)
            .is_empty());

        // Valid query skips corrupted stored vectors and returns only finite scores.
        let hits = corrupted.search_vector(&[1.0, 0.0, 0.0], 5);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, "good_a");
        assert_eq!(hits[1].0, "good_b");
        assert!(hits.iter().all(|(_, score)| score.is_finite()));

        // similar_chunks returns empty for corrupted source chunks and skips corrupted peers.
        assert!(corrupted.similar_chunks("bad_nan", 5, -1.0).is_empty());
        assert!(corrupted.similar_chunks("bad_pos_inf", 5, -1.0).is_empty());
        let peers = corrupted.similar_chunks("good_a", 5, -1.0);
        assert_eq!(peers.len(), 1);
        assert_eq!(peers[0].0, "good_b");
        assert!(peers[0].1.is_finite());

        // Health summary counts corrupted vectors as zero_vectors and stays finite.
        let health = corrupted.health();
        assert_eq!(health.count, 5);
        assert_eq!(health.zero_vectors, 3);
        assert!(health.mean_l2_norm.is_finite());

        // Serialization and save() must refuse non-finite vectors rather than emitting JSON nulls.
        assert!(serde_json::to_string(&corrupted).is_err());
        assert!(corrupted.save(&paths).is_err());
        assert!(!vector_index_path(&paths).exists());

        // Deserialization and load() reject JSON null or f32-overflowing values (which become Inf).
        let null_json = r#"{"dim":2,"provider":"local_hash","vectors":{"bad":[null,1.0]}}"#;
        assert!(serde_json::from_str::<VectorIndex>(null_json).is_err());
        let inf_json = r#"{"dim":2,"provider":"local_hash","vectors":{"bad":[1e40,1.0]}}"#;
        assert!(serde_json::from_str::<VectorIndex>(inf_json).is_err());
        atomic_write(&vector_index_path(&paths), inf_json.as_bytes()).expect("write inf fixture");
        assert!(VectorIndex::load(&paths).is_err());

        // QuantizedVectorIndex safely quantizes non-finite vectors to zeros and serializes cleanly.
        let q_index = corrupted.to_quantized_i8();
        assert_eq!(q_index.ids.len(), 5);
        for (id, qv) in q_index.ids.iter().zip(q_index.vectors.iter()) {
            if id.starts_with("bad_") {
                assert_eq!(qv.as_slice(), &[0_i8; 3]);
            }
        }
        let q_json = serde_json::to_string(&q_index).expect("quantized index should serialize");
        let q_roundtrip: QuantizedVectorIndex =
            serde_json::from_str(&q_json).expect("quantized index should deserialize");
        assert_eq!(q_roundtrip.vectors, q_index.vectors);
        let q_hits = q_roundtrip.search_text_local("test query", 5);
        assert!(q_hits.iter().all(|(_, score)| score.is_finite()));

        // l2_normalize_in_place zeroes out non-finite vectors cleanly.
        let mut bad_vec = [f32::NAN, 1.0, f32::INFINITY];
        l2_normalize_in_place(&mut bad_vec);
        assert_eq!(bad_vec, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_vector_upsert_local_chunks_matches_full_build_cosine_scores() {
        let c1 = make_chunk(
            "c1",
            "Rust Hybrid RAG",
            "BM25 and dense vector cosine similarity in Rust",
        );
        let c2 = make_chunk(
            "c2",
            "Deprecated Legacy Guide",
            "Old configuration steps to be removed from the corpus",
        );
        let c3_old = make_chunk(
            "c3",
            "MLX Notes",
            "Initial draft notes for Apple Silicon training",
        );
        let c4 = make_chunk(
            "c4",
            "Thai Street Food",
            "สูตรผัดกะเพราหมูสับไข่ดาวกรอบและพริกน้ำปลา",
        );

        let initial = [c1.clone(), c2, c3_old, c4.clone()];
        let mut incremental = VectorIndex::build_local(&initial, 128);
        let before_c1 = incremental.vector_for("c1").expect("c1 exists").to_vec();
        let before_c4 = incremental.vector_for("c4").expect("c4 exists").to_vec();

        let c3_new = make_chunk(
            "c3",
            "MLX LoRA Fine-Tuning",
            "การ fine-tune โมเดลภาษาไทยด้วย LoRA บน Apple Silicon MLX",
        );
        let c5 = make_chunk(
            "c5",
            "Kubernetes Autoscaling",
            "Horizontal pod autoscaler and helm deployment cluster guide",
        );

        let removed = HashSet::from(["c2".to_string(), "does-not-exist".to_string()]);
        let added = [c3_new.clone(), c5.clone()];
        let touched = incremental.upsert_local_chunks(&removed, &added);

        // c2 removed (1) + c3 superseded (1) + c3_new added (1) + c5 added (1) = 4.
        assert_eq!(touched, 4);
        assert!(incremental.vector_for("c2").is_none());
        assert_eq!(incremental.vector_for("c1"), Some(before_c1.as_slice()));
        assert_eq!(incremental.vector_for("c4"), Some(before_c4.as_slice()));

        let final_chunks = [c1, c3_new, c4, c5];
        let full = VectorIndex::build_local(&final_chunks, 128);

        assert_eq!(incremental.len(), full.len());
        assert_eq!(incremental.dim(), full.dim());
        assert_eq!(incremental.provider(), full.provider());
        for chunk in &final_chunks {
            assert_eq!(
                incremental.vector_for(&chunk.id),
                full.vector_for(&chunk.id)
            );
        }

        let queries = [
            "Rust hybrid vector cosine search",
            "fine-tune โมเดลภาษาไทย LoRA MLX",
            "kubernetes helm pod autoscaler",
            "ผัดกะเพราหมูสับไข่ดาว",
        ];
        for query in queries {
            let inc_hits = incremental.search_text_local(query, 10);
            let full_hits = full.search_text_local(query, 10);
            assert_eq!(inc_hits.len(), full_hits.len());
            assert!(!inc_hits.is_empty());
            for ((inc_id, inc_score), (full_id, full_score)) in
                inc_hits.iter().zip(full_hits.iter())
            {
                assert_eq!(inc_id, full_id);
                assert!(
                    (inc_score - full_score).abs() < 1e-12,
                    "score mismatch for query {query:?} chunk {inc_id}: {inc_score} vs {full_score}"
                );
            }
        }
    }

    #[test]
    fn test_vector_upsert_local_chunks_replaces_existing_chunk_without_duplicates() {
        let initial = [
            make_chunk(
                "c1",
                "Old Topic",
                "Original content about gardening and tomato plants",
            ),
            make_chunk("c2", "Rust RAG", "Dense embeddings and BM25 fusion in Rust"),
        ];
        let mut index = VectorIndex::build_local(&initial, 128);
        let prev_c1 = index.vector_for("c1").expect("c1 exists").to_vec();

        // Supersede c1 without listing it in removed_chunk_ids.
        let c1_v2 = make_chunk(
            "c1",
            "Kubernetes Ops",
            "Kubernetes pod autoscaling and helm deployment charts",
        );
        let touched = index.upsert_local_chunks(&HashSet::new(), std::slice::from_ref(&c1_v2));
        assert_eq!(touched, 2);
        assert_eq!(index.len(), 2);
        assert_ne!(index.vector_for("c1"), Some(prev_c1.as_slice()));
        let expected_v2 = embed_local_hash(&chunk_embedding_text(&c1_v2), 128);
        assert_eq!(index.vector_for("c1"), Some(expected_v2.as_slice()));
        assert_eq!(
            index.search_text_local("kubernetes helm deployment", 1)[0].0,
            "c1"
        );

        // Supersede c1 while ALSO listing c1 in removed_chunk_ids (no double removal count).
        let c1_v3 = make_chunk(
            "c1",
            "PostgreSQL Indexing",
            "B-tree and GIN index tuning for PostgreSQL queries",
        );
        let removed_c1 = HashSet::from(["c1".to_string()]);
        let touched_again = index.upsert_local_chunks(&removed_c1, std::slice::from_ref(&c1_v3));
        assert_eq!(touched_again, 2);
        assert_eq!(index.len(), 2);
        let expected_v3 = embed_local_hash(&chunk_embedding_text(&c1_v3), 128);
        assert_eq!(index.vector_for("c1"), Some(expected_v3.as_slice()));

        // Duplicate chunk IDs within the same added_chunks batch: last entry wins, no duplicates.
        let c2_v2 = make_chunk("c2", "Draft", "Temporary draft text that gets superseded");
        let c2_v3 = make_chunk(
            "c2",
            "Thai NLP",
            "การตัดคำภาษาไทยและ character n-gram hashing",
        );
        let touched_dup = index.upsert_local_chunks(&HashSet::new(), &[c2_v2, c2_v3.clone()]);
        assert_eq!(touched_dup, 2);
        assert_eq!(index.len(), 2);
        let expected_c2 = embed_local_hash(&chunk_embedding_text(&c2_v3), 128);
        assert_eq!(index.vector_for("c2"), Some(expected_c2.as_slice()));

        let q = index.to_quantized_i8();
        assert_eq!(q.ids.len(), 2);
        assert_eq!(q.vectors.len(), 2);
        assert_eq!(q.ids, ["c1", "c2"]);
    }

    #[test]
    fn test_vector_upsert_local_chunks_handles_empty_index_and_noop() {
        let mut index = VectorIndex::default();

        // Empty no-op and missing removals on an empty index.
        assert_eq!(index.upsert_local_chunks(&HashSet::new(), &[]), 0);
        assert!(index.is_empty());

        let missing = HashSet::from(["missing-1".to_string(), "missing-2".to_string()]);
        assert_eq!(index.upsert_local_chunks(&missing, &[]), 0);
        assert!(index.is_empty());

        // First upsert into default index initializes dim to DEFAULT_DIM and provider to LOCAL_PROVIDER.
        let batch = [
            make_chunk("c1", "Rust RAG", "Hybrid BM25 and dense vector retrieval"),
            make_chunk("c2", "Thai Food", "ต้มยำกุ้งน้ำข้นใส่ตะไคร้ใบมะกรูด"),
        ];
        assert_eq!(index.upsert_local_chunks(&HashSet::new(), &batch), 2);
        assert_eq!(index.dim(), DEFAULT_DIM);
        assert_eq!(index.provider(), LOCAL_PROVIDER);
        assert_eq!(index.len(), 2);
        assert_eq!(index.vector_for("c1").map(<[f32]>::len), Some(DEFAULT_DIM));
        assert_eq!(index.vector_for("c2").map(<[f32]>::len), Some(DEFAULT_DIM));

        // No-op on a populated index preserves all entries.
        let snap_c1 = index.vector_for("c1").expect("c1 exists").to_vec();
        assert_eq!(index.upsert_local_chunks(&HashSet::new(), &[]), 0);
        assert_eq!(index.len(), 2);
        assert_eq!(index.vector_for("c1"), Some(snap_c1.as_slice()));

        // Removal-only batch empties the index cleanly.
        let remove_all = HashSet::from(["c1".to_string(), "c2".to_string()]);
        assert_eq!(index.upsert_local_chunks(&remove_all, &[]), 2);
        assert!(index.is_empty());
        assert!(index.search_text_local("Rust RAG", 5).is_empty());

        // Out-of-bounds dim values are clamped to MIN_DIM..=MAX_DIM and empty provider defaults.
        let mut too_small = VectorIndex {
            dim: 8,
            provider: String::new(),
            vectors: BTreeMap::new(),
            ..Default::default()
        };
        assert_eq!(
            too_small.upsert_local_chunks(&HashSet::new(), std::slice::from_ref(&batch[0])),
            1
        );
        assert_eq!(too_small.dim(), MIN_DIM);
        assert_eq!(too_small.provider(), LOCAL_PROVIDER);
        assert_eq!(too_small.vector_for("c1").map(<[f32]>::len), Some(MIN_DIM));

        let mut too_large = VectorIndex {
            dim: 4096,
            provider: String::new(),
            vectors: BTreeMap::new(),
            ..Default::default()
        };
        assert_eq!(
            too_large.upsert_local_chunks(&HashSet::new(), std::slice::from_ref(&batch[0])),
            1
        );
        assert_eq!(too_large.dim(), MAX_DIM);
        assert_eq!(too_large.provider(), LOCAL_PROVIDER);
        assert_eq!(too_large.vector_for("c1").map(<[f32]>::len), Some(MAX_DIM));
    }

    #[test]
    fn test_vector_upsert_local_chunks_keeps_quantized_parity() {
        let c1 = make_chunk(
            "c1",
            "Rust Vector Engine",
            "Pure Rust int8 quantization and cosine similarity search",
        );
        let c2 = make_chunk(
            "c2",
            "Obsolete Doc",
            "Stale documentation slated for incremental deletion",
        );
        let c3_old = make_chunk(
            "c3",
            "Old MLX Stub",
            "Placeholder note before updating with Thai LoRA instructions",
        );
        let c4 = make_chunk(
            "c4",
            "Thai Recipe",
            "แกงเขียวหวานไก่ใส่มะเขือเปราะและใบโหระพาหอมๆ",
        );

        let initial = [c1.clone(), c2, c3_old, c4.clone()];
        let mut incremental = VectorIndex::build_local(&initial, 128);

        let c3_new = make_chunk(
            "c3",
            "MLX Thai LoRA",
            "คู่มือ fine-tune โมเดลภาษาไทยด้วย LoRA และ MLX บน Apple Silicon",
        );
        let c5 = make_chunk(
            "c5",
            "GraphRAG Entities",
            "Knowledge graph entity extraction and community summaries",
        );

        let removed = HashSet::from(["c2".to_string()]);
        let added = [c3_new.clone(), c5.clone()];
        let touched = incremental.upsert_local_chunks(&removed, &added);
        assert_eq!(touched, 4);

        let final_chunks = [c1, c3_new, c4, c5];
        let full = VectorIndex::build_local(&final_chunks, 128);

        let q_inc = incremental.to_quantized_i8();
        let q_full = full.to_quantized_i8();

        assert_eq!(q_inc.dim, q_full.dim);
        assert_eq!(q_inc.provider, q_full.provider);
        assert_eq!(q_inc.ids.len(), q_inc.vectors.len());
        assert_eq!(q_inc.ids, q_full.ids);
        assert_eq!(q_inc.vectors, q_full.vectors);
        assert!(!q_inc.ids.iter().any(|id| id == "c2"));

        let queries = [
            "Rust int8 quantization cosine search",
            "fine-tune โมเดลภาษาไทย LoRA MLX",
            "knowledge graph entity extraction",
            "แกงเขียวหวานไก่ใบโหระพา",
        ];
        for query in queries {
            let q_inc_hits = q_inc.search_text_local(query, 5);
            let q_full_hits = q_full.search_text_local(query, 5);
            let f32_hits = incremental.search_text_local(query, 5);

            assert_eq!(q_inc_hits.len(), q_full_hits.len());
            assert!(!q_inc_hits.is_empty());
            assert_eq!(q_inc_hits[0].0, f32_hits[0].0);
            assert!(
                (q_inc_hits[0].1 - f32_hits[0].1).abs() < 0.03,
                "quantized top-1 cosine diverged too far for {query:?}: q={} vs f32={}",
                q_inc_hits[0].1,
                f32_hits[0].1
            );

            for ((id_a, score_a), (id_b, score_b)) in q_inc_hits.iter().zip(q_full_hits.iter()) {
                assert_eq!(id_a, id_b);
                assert!((score_a - score_b).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_vector_scale_1000_chunks_int8_quantized_upsert_and_evict_parity() {
        let domains = [
            (
                "Rust Hybrid RAG",
                "ระบบค้นหาข้อมูลแบบ Hybrid RAG ผสมผสาน BM25 และ dense vector embeddings ในภาษา Rust สำหรับคลังความรู้",
            ),
            (
                "MLX Apple Silicon LoRA",
                "คู่มือ fine-tune โมเดลภาษาไทยด้วย MLX LoRA และ QLoRA บนเครื่อง Mac Apple Silicon unified memory",
            ),
            (
                "Thai Culinary Guide",
                "สูตรอาหารไทยต้นตำรับ ต้มยำกุ้งน้ำข้น ผัดกะเพราหมูสับไข่ดาวกรอบ ใบมะกรูด ตะไคร้ และพริกขี้หนู",
            ),
            (
                "Kubernetes DevOps",
                "การจัดการคลัสเตอร์ Kubernetes pod autoscaling rolling deployment Helm charts และ Prometheus observability",
            ),
            (
                "Thai Tax & Finance",
                "คู่มือภาษีมูลค่าเพิ่ม VAT 7% งบการเงิน งบดุล กระแสเงินสด และวางแผนบัญชีนิติบุคคลในประเทศไทย",
            ),
        ];

        let mut initial_chunks = Vec::with_capacity(1_000);
        for i in 0..1_000_usize {
            let id = format!("chunk-{i:04}");
            let (domain_title, domain_body) = domains[i % domains.len()];
            let extra = match i {
                0 => " anchor_untouched_rust_rag_0000 คลังความรู้หลักระบบเวกเตอร์ไม่เปลี่ยนแปลง",
                120 => " evicted_sentinel_omega_0120 เอกสารเก่าที่ถูกถอดถอนถาวร",
                247 => " evicted_sentinel_sigma_0247 บันทึกโบราณที่ถูกลบออกแล้ว",
                350 => " legacy_before_update_0350 เนื้อหาเวอร์ชันเดิมก่อนปรับปรุง",
                399 => " legacy_single_update_0399 บันทึกเดิมก่อนแทนที่ด้วยข้อมูลใหม่",
                700..=704 => " oceanographic_sonar_reef ปะการังน้ำลึกและโซนาร์สำรวจสมุทรศาสตร์",
                _ => "",
            };
            let title = format!("{domain_title} #{i:04}");
            let text = format!("{domain_body} section-{} record-{i:04}{extra}", i / 25);
            initial_chunks.push(make_chunk(&id, &title, &text));
        }

        let mut incremental = VectorIndex::build_local(&initial_chunks, 256);
        assert_eq!(incremental.len(), 1_000);
        assert_eq!(incremental.dim(), 256);
        assert_eq!(incremental.provider(), LOCAL_PROVIDER);

        let initial_health = incremental.health();
        assert_eq!(initial_health.count, 1_000);
        assert_eq!(initial_health.zero_vectors, 0);
        assert!(initial_health.mean_l2_norm.is_finite());
        assert!((initial_health.mean_l2_norm - 1.0).abs() < 1e-4);

        // Snapshot untouched and pre-update vectors for post-mutation verification.
        let snap_0000 = incremental
            .vector_for("chunk-0000")
            .expect("chunk-0000 exists")
            .to_vec();
        let snap_0500 = incremental
            .vector_for("chunk-0500")
            .expect("chunk-0500 exists")
            .to_vec();
        let snap_0999 = incremental
            .vector_for("chunk-0999")
            .expect("chunk-0999 exists")
            .to_vec();
        let prev_0350 = incremental
            .vector_for("chunk-0350")
            .expect("chunk-0350 exists")
            .to_vec();
        let prev_0399 = incremental
            .vector_for("chunk-0399")
            .expect("chunk-0399 exists")
            .to_vec();

        // Evict 150 chunks (145 via upsert_local_chunks + 5 via remove_chunk),
        // update 100 chunks in-place (99 via upsert_local_chunks + 1 via upsert_local),
        // and add 150 brand-new bilingual chunks (final size stays 1,000).
        let evicted_ids: HashSet<String> = (100..250_usize)
            .map(|i| format!("chunk-{i:04}"))
            .collect();
        let mut bulk_removed: HashSet<String> = (100..245_usize)
            .map(|i| format!("chunk-{i:04}"))
            .collect();
        bulk_removed.insert("chunk-nonexistent-a".to_string());
        bulk_removed.insert("chunk-nonexistent-b".to_string());

        let mut bulk_upserted = Vec::with_capacity(249);
        for i in 300..399_usize {
            let id = format!("chunk-{i:04}");
            let (title, text) = if i == 350 {
                (
                    "Updated Quantum Vector Pipeline #0350".to_string(),
                    "quantum_updated_beacon_alpha ระบบค้นหาควอนตัมเวกเตอร์อัปเดตใหม่ล่าสุดสำหรับองค์กร enterprise semantic indexing"
                        .to_string(),
                )
            } else {
                let (domain_title, domain_body) = domains[(i + 2) % domains.len()];
                (
                    format!("Updated {domain_title} #{i:04}"),
                    format!(
                        "{domain_body} revised_v2 อัปเดตเนื้อหาใหม่รอบที่สอง batch-{} record-{i:04}",
                        i / 20
                    ),
                )
            };
            bulk_upserted.push(make_chunk(&id, &title, &text));
        }

        for i in 1_000..1_150_usize {
            let id = format!("chunk-{i:04}");
            let (title, text) = if i == 1_042 {
                (
                    "Fresh Bilingual Foundry Guide #1042".to_string(),
                    "panyaforge_fresh_beacon_zeta สถาปัตยกรรมโรงงานปัญญาสำหรับการค้นหาเวกเตอร์แบบ Int8 quantization"
                        .to_string(),
                )
            } else {
                let (domain_title, domain_body) = domains[i % domains.len()];
                let cluster_tag = if (1_100..=1_104).contains(&i) {
                    " solar_microgrid_inverter ระบบไมโครกริดพลังงานแสงอาทิตย์และอินเวอร์เตอร์"
                } else {
                    ""
                };
                (
                    format!("New {domain_title} #{i:04}"),
                    format!(
                        "{domain_body} fresh_ingest ข้อมูลนำเข้าใหม่ batch-{} record-{i:04}{cluster_tag}",
                        i / 25
                    ),
                )
            };
            bulk_upserted.push(make_chunk(&id, &title, &text));
        }

        let touched = incremental.upsert_local_chunks(&bulk_removed, &bulk_upserted);
        // 145 bulk removals + 99 superseded + 249 inserted (99 updated + 150 new) = 493.
        assert_eq!(touched, 493);

        for i in 245..250_usize {
            let id = format!("chunk-{i:04}");
            assert!(incremental.remove_chunk(&id));
            assert!(!incremental.remove_chunk(&id));
        }

        let updated_399 = make_chunk(
            "chunk-0399",
            "Updated Single GraphRAG Sync #0399",
            "single_upsert_beacon_delta ระบบซิงค์กราฟความรู้ภาษาไทยเวอร์ชันใหม่บน Rust vector engine",
        );
        incremental.upsert_local(&updated_399);

        assert_eq!(incremental.len(), 1_000);
        assert_eq!(incremental.dim(), 256);
        assert_eq!(incremental.provider(), LOCAL_PROVIDER);

        // Untouched chunks must remain bit-for-bit identical; updated chunks must change.
        assert_eq!(incremental.vector_for("chunk-0000"), Some(snap_0000.as_slice()));
        assert_eq!(incremental.vector_for("chunk-0500"), Some(snap_0500.as_slice()));
        assert_eq!(incremental.vector_for("chunk-0999"), Some(snap_0999.as_slice()));
        assert_ne!(incremental.vector_for("chunk-0350"), Some(prev_0350.as_slice()));
        assert_ne!(incremental.vector_for("chunk-0399"), Some(prev_0399.as_slice()));

        // Every evicted chunk must be completely absent from the f32 index.
        for evicted_id in &evicted_ids {
            assert!(
                incremental.vector_for(evicted_id).is_none(),
                "evicted chunk {evicted_id} must not remain in f32 index"
            );
        }

        // Ground-truth full rebuild from the exact final 1,000 chunks.
        let mut expected_final_chunks = Vec::with_capacity(1_000);
        for (i, chunk) in initial_chunks.iter().enumerate() {
            if (100..250).contains(&i) || (300..400).contains(&i) {
                continue;
            }
            expected_final_chunks.push(chunk.clone());
        }
        expected_final_chunks.extend(bulk_upserted);
        expected_final_chunks.push(updated_399);
        assert_eq!(expected_final_chunks.len(), 1_000);

        let full = VectorIndex::build_local(&expected_final_chunks, 256);
        assert_eq!(incremental.len(), full.len());
        for chunk in &expected_final_chunks {
            assert_eq!(
                incremental.vector_for(&chunk.id),
                full.vector_for(&chunk.id),
                "f32 vector drift on {}",
                chunk.id
            );
        }

        // Quantize both incremental and full-rebuild indices to Int8 and verify bit-for-bit parity.
        let q_inc = incremental.to_quantized_i8();
        let q_full = full.to_quantized_i8();
        assert_eq!(q_inc.dim, 256);
        assert_eq!(q_inc.provider, LOCAL_PROVIDER);
        assert_eq!(q_inc.ids.len(), 1_000);
        assert_eq!(q_inc.vectors.len(), 1_000);
        assert_eq!(q_inc.ids, q_full.ids);
        assert_eq!(q_inc.vectors, q_full.vectors);
        assert!(
            q_inc.ids.iter().all(|id| !evicted_ids.contains(id)),
            "quantized index must contain zero evicted chunk IDs"
        );

        // Verify Int8 memory savings at 1,000-chunk scale.
        let f32_health = incremental.health();
        assert_eq!(f32_health.count, 1_000);
        assert_eq!(f32_health.zero_vectors, 0);
        assert!(f32_health.mean_l2_norm.is_finite());
        let i8_ram = q_inc.approx_ram_bytes();
        let ram_ratio = (f32_health.approx_ram_bytes as f64) / (i8_ram as f64);
        assert!(
            ram_ratio > 3.0,
            "expected >3.0x RAM reduction at 1,000 chunks (dim=256), got {ram_ratio:.2}x"
        );

        // Verify updated chunk aligns strongly with new content and not stale legacy text.
        let vec_0350 = incremental
            .vector_for("chunk-0350")
            .expect("chunk-0350 exists");
        let new_q_0350 = embed_local_hash(
            "quantum_updated_beacon_alpha ระบบค้นหาควอนตัมเวกเตอร์อัปเดตใหม่ล่าสุด",
            256,
        );
        let old_q_0350 = embed_local_hash(
            "legacy_before_update_0350 เนื้อหาเวอร์ชันเดิมก่อนปรับปรุง",
            256,
        );
        assert!(
            cosine_similarity(vec_0350, &new_q_0350)
                > cosine_similarity(vec_0350, &old_q_0350) + 0.3
        );

        // Search parity suite across untouched, updated, newly added, cluster, and evicted-beacon queries.
        let anchored_queries = [
            (
                "anchor_untouched_rust_rag_0000 คลังความรู้หลักระบบเวกเตอร์ไม่เปลี่ยนแปลง",
                Some("chunk-0000"),
            ),
            (
                "quantum_updated_beacon_alpha ระบบค้นหาควอนตัมเวกเตอร์อัปเดตใหม่ล่าสุด",
                Some("chunk-0350"),
            ),
            (
                "single_upsert_beacon_delta ระบบซิงค์กราฟความรู้ภาษาไทยเวอร์ชันใหม่",
                Some("chunk-0399"),
            ),
            (
                "panyaforge_fresh_beacon_zeta สถาปัตยกรรมโรงงานปัญญา Int8 quantization",
                Some("chunk-1042"),
            ),
            (
                "evicted_sentinel_omega_0120 เอกสารเก่าที่ถูกถอดถอนถาวร",
                None,
            ),
            (
                "evicted_sentinel_sigma_0247 บันทึกโบราณที่ถูกลบออกแล้ว",
                None,
            ),
            (
                "oceanographic_sonar_reef ปะการังน้ำลึกและโซนาร์สำรวจสมุทรศาสตร์",
                None,
            ),
            (
                "solar_microgrid_inverter ระบบไมโครกริดพลังงานแสงอาทิตย์และอินเวอร์เตอร์",
                None,
            ),
        ];

        for (query, expected_top1) in anchored_queries {
            let f32_inc = incremental.search_text_local(query, 20);
            let f32_full = full.search_text_local(query, 20);
            let q_inc_hits = q_inc.search_text_local(query, 20);
            let q_full_hits = q_full.search_text_local(query, 20);

            assert_eq!(f32_inc.len(), 20);
            assert_eq!(f32_full.len(), 20);
            assert_eq!(q_inc_hits.len(), 20);
            assert_eq!(q_full_hits.len(), 20);

            // Exact parity between incremental and full rebuild for both f32 and Int8.
            for ((inc_id, inc_score), (full_id, full_score)) in
                f32_inc.iter().zip(f32_full.iter())
            {
                assert_eq!(inc_id, full_id);
                assert!((inc_score - full_score).abs() < 1e-12);
            }
            for ((inc_id, inc_score), (full_id, full_score)) in
                q_inc_hits.iter().zip(q_full_hits.iter())
            {
                assert_eq!(inc_id, full_id);
                assert!((inc_score - full_score).abs() < 1e-12);
            }

            // Finite, bounded, descending scores with zero duplicates and zero evicted IDs.
            for hits in [&f32_inc, &q_inc_hits] {
                assert!(hits.windows(2).all(|w| w[0].1 >= w[1].1));
                let mut seen = HashSet::with_capacity(hits.len());
                for (id, score) in hits {
                    assert!(score.is_finite(), "non-finite score for {id} on {query:?}");
                    assert!(
                        (-1.0..=1.0).contains(score),
                        "out-of-range cosine score {score} for {id}"
                    );
                    assert!(
                        !evicted_ids.contains(id),
                        "stale evicted chunk {id} leaked into search results for {query:?}"
                    );
                    assert!(seen.insert(id.as_str()), "duplicate hit {id} for {query:?}");
                }
            }

            // Quantized scores must stay within 0.03 of exact f32 cosine for every returned hit.
            let query_vec = embed_local_hash(query, 256);
            for (id, q_score) in &q_inc_hits {
                let stored = incremental
                    .vector_for(id)
                    .expect("returned quantized hit must exist in f32 index");
                let exact_score = cosine_similarity(&query_vec, stored);
                assert!(
                    (exact_score - q_score).abs() < 0.03,
                    "Int8 score drift too high for {id} on {query:?}: exact={exact_score}, i8={q_score}"
                );
            }

            if let Some(target_id) = expected_top1 {
                assert_eq!(f32_inc[0].0, target_id, "f32 top-1 mismatch for {query:?}");
                assert_eq!(q_inc_hits[0].0, target_id, "Int8 top-1 mismatch for {query:?}");
                assert!((f32_inc[0].1 - q_inc_hits[0].1).abs() < 0.03);
            }
        }

        // Verify top-5 cluster recall parity (100% overlap) on both untouched and newly added clusters.
        for (cluster_query, expected_members) in [
            (
                "oceanographic_sonar_reef ปะการังน้ำลึกและโซนาร์สำรวจสมุทรศาสตร์",
                ["chunk-0700", "chunk-0701", "chunk-0702", "chunk-0703", "chunk-0704"],
            ),
            (
                "solar_microgrid_inverter ระบบไมโครกริดพลังงานแสงอาทิตย์และอินเวอร์เตอร์",
                ["chunk-1100", "chunk-1101", "chunk-1102", "chunk-1103", "chunk-1104"],
            ),
        ] {
            let f32_top5: HashSet<String> = incremental
                .search_text_local(cluster_query, 5)
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            let i8_top5: HashSet<String> = q_inc
                .search_text_local(cluster_query, 5)
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            assert_eq!(f32_top5.len(), 5);
            assert_eq!(i8_top5.len(), 5);
            for id in expected_members {
                assert!(f32_top5.contains(id));
                assert!(i8_top5.contains(id));
            }
        }

        // Semantic neighbor lookup also stays finite and returns zero evicted IDs.
        let neighbors = incremental.similar_chunks("chunk-0000", 20, -1.0);
        assert_eq!(neighbors.len(), 20);
        assert!(neighbors
            .iter()
            .all(|(id, score)| score.is_finite() && !evicted_ids.contains(id)));
    }
}
