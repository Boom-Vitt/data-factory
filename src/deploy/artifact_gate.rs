//! Phase 79: Pure Rust GGUF / Safetensors Binary Metadata Inspector & Deployment Readiness Gate.
//!
//! Zero external ML crates, zero Python, strict bounds checking against corrupted,
//! truncated, or maliciously oversized headers, fail-closed symlink boundary validation,
//! automatic secret redaction on embedded metadata, and deterministic bilingual (EN+TH)
//! hardware-fit readiness reports.

use crate::redact::redact_secrets;
use crate::types::{DeployEngine, HardwareInfo};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Safety & DoS Bounds Constants
// ---------------------------------------------------------------------------

/// GGUF magic header bytes (`"GGUF"`).
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// Minimum supported GGUF format version.
pub const GGUF_MIN_VERSION: u32 = 2;
/// Maximum supported GGUF format version.
pub const GGUF_MAX_VERSION: u32 = 3;
/// Maximum number of GGUF metadata key-value entries allowed (DoS protection).
pub const MAX_GGUF_METADATA_KV: u64 = 65_536;
/// Maximum number of tensors allowed in a GGUF file header (DoS protection).
pub const MAX_GGUF_TENSORS: u64 = 1_000_000;
/// Maximum byte length of a single GGUF metadata key string.
pub const MAX_GGUF_KEY_LEN: u64 = 1024;
/// Maximum byte length of a single GGUF string value (4 MiB).
pub const MAX_GGUF_STRING_LEN: u64 = 4 * 1024 * 1024;
/// Maximum number of elements in a single GGUF metadata array (DoS protection).
pub const MAX_GGUF_ARRAY_LEN: u64 = 524_288;
/// Maximum total GGUF metadata header bytes read before rejecting (64 MiB).
pub const MAX_GGUF_HEADER_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum nested array depth in GGUF metadata values.
pub const MAX_GGUF_ARRAY_DEPTH: usize = 2;
/// Maximum number of preview elements retained per GGUF metadata array.
pub const MAX_GGUF_ARRAY_PREVIEW: usize = 16;

/// Maximum Safetensors JSON header byte length allowed (64 MiB, OOM DoS protection).
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum number of tensors allowed in a single Safetensors header.
pub const MAX_SAFETENSORS_TENSORS: usize = 500_000;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

// ---------------------------------------------------------------------------
// GGUF Metadata Types
// ---------------------------------------------------------------------------

/// Typed GGUF metadata value extracted from a GGUF v2/v3 header.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum GgufValue {
    UInt(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    String(String),
    Array {
        elem_type: String,
        len: u64,
        preview: Vec<GgufValue>,
    },
}

impl GgufValue {
    /// Extract as `u64` if this value is a non-negative integer.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::UInt(v) => Some(*v),
            Self::Int(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    /// Extract as `&str` if this value is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Parsed GGUF v2/v3 binary header metadata and integrity summary.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GgufMetadata {
    pub path: String,
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
    pub file_size_bytes: u64,
    pub header_size_bytes: u64,
    pub header_sha256: String,
    pub architecture: Option<String>,
    pub model_name: Option<String>,
    pub file_type: Option<u32>,
    pub quantization_hint: Option<String>,
    pub context_length: Option<u64>,
    pub embedding_length: Option<u64>,
    pub block_count: Option<u64>,
    pub attention_head_count: Option<u64>,
    pub attention_head_count_kv: Option<u64>,
    pub metadata: BTreeMap<String, GgufValue>,
    pub redacted_secret_count: usize,
}

// ---------------------------------------------------------------------------
// Safetensors Metadata Types
// ---------------------------------------------------------------------------

/// Single tensor descriptor parsed from a Safetensors JSON header.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SafetensorsTensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub data_offsets: [u64; 2],
}

/// Parsed Safetensors header metadata, tensor inventory, and integrity summary.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SafetensorsMetadata {
    pub path: String,
    pub file_size_bytes: u64,
    pub header_size_bytes: u64,
    pub header_sha256: String,
    pub tensor_count: usize,
    pub total_parameters: u64,
    pub total_tensor_bytes: u64,
    pub dtype_breakdown: BTreeMap<String, usize>,
    pub dtype_param_breakdown: BTreeMap<String, u64>,
    pub metadata: BTreeMap<String, String>,
    pub redacted_secret_count: usize,
    pub tensors: Vec<SafetensorsTensorInfo>,
}

// ---------------------------------------------------------------------------
// Readiness Gate Types
// ---------------------------------------------------------------------------

/// Unified model artifact summary passed into the deployment readiness gate.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ArtifactSummary {
    Gguf(GgufMetadata),
    Safetensors(SafetensorsMetadata),
    Corrupt {
        path: String,
        format_hint: String,
        error: String,
    },
}

/// Target host hardware budget for deployment readiness evaluation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HardwareBudget {
    pub total_ram_gb: f64,
    pub total_vram_gb: f64,
    pub cpu_cores: usize,
    pub target_context_len: u64,
}

impl HardwareBudget {
    /// Construct a `HardwareBudget` from detected `HardwareInfo`.
    pub fn from_hardware_info(hw: &HardwareInfo, target_context_len: u64) -> Self {
        let total_vram_gb: f64 = hw
            .gpus
            .iter()
            .filter(|g| g.vram_gb.is_finite() && g.vram_gb > 0.0)
            .map(|g| g.vram_gb)
            .sum();
        Self {
            total_ram_gb: if hw.system_ram_gb.is_finite() && hw.system_ram_gb > 0.0 {
                hw.system_ram_gb
            } else {
                0.0
            },
            total_vram_gb: round2(total_vram_gb),
            cpu_cores: hw.cpu_cores.max(1),
            target_context_len,
        }
    }
}

/// Overall deployment readiness verdict.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReadinessVerdict {
    Ready,
    ReadyWithQuantWarning,
    BlockedInsufficientMemory,
    BlockedCorruptArtifact,
}

/// Status of an individual readiness checklist item.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
}

/// Deterministic, bilingual (EN+TH) readiness checklist entry.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReadinessCheck {
    pub id: String,
    pub status: CheckStatus,
    pub message_en: String,
    pub message_th: String,
}

/// Deterministic deployment readiness gate report.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeploymentReadinessReport {
    pub verdict: ReadinessVerdict,
    pub estimated_memory_gb: f64,
    pub weights_memory_gb: f64,
    pub kv_cache_memory_gb: f64,
    pub runtime_margin_gb: f64,
    pub available_budget_gb: f64,
    pub recommended_engine: DeployEngine,
    pub checks: Vec<ReadinessCheck>,
    pub summary_en: String,
    pub summary_th: String,
}

// ---------------------------------------------------------------------------
// Safe Path & Symlink Validation
// ---------------------------------------------------------------------------

/// Validate that `path` points to a readable regular file and does not escape
/// `allowed_root` (or its immediate parent directory when `allowed_root` is `None`)
/// via symlinks.
fn validate_safe_artifact_file(path: &Path, allowed_root: Option<&Path>) -> Result<(PathBuf, u64)> {
    if path.as_os_str().is_empty() {
        bail!("artifact path is empty");
    }

    let sym_meta = fs::symlink_metadata(path)
        .with_context(|| format!("failed to inspect artifact path {}", path.display()))?;

    let boundary = match allowed_root {
        Some(root) => fs::canonicalize(root).with_context(|| {
            format!("failed to canonicalize allowed root {}", root.display())
        })?,
        None => {
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            fs::canonicalize(parent).with_context(|| {
                format!(
                    "failed to canonicalize parent directory for {}",
                    path.display()
                )
            })?
        }
    };

    let canonical_target = fs::canonicalize(path)
        .with_context(|| format!("failed to resolve artifact path {}", path.display()))?;

    if sym_meta.file_type().is_symlink() && !canonical_target.starts_with(&boundary) {
        bail!(
            "refusing to read symlink escaping safe boundary: {} -> {} (allowed root: {})",
            path.display(),
            canonical_target.display(),
            boundary.display()
        );
    }

    if allowed_root.is_some() && !canonical_target.starts_with(&boundary) {
        bail!(
            "artifact path escapes allowed root: {} (allowed root: {})",
            canonical_target.display(),
            boundary.display()
        );
    }

    let target_meta = fs::metadata(&canonical_target).with_context(|| {
        format!(
            "failed to read metadata for artifact {}",
            canonical_target.display()
        )
    })?;

    if !target_meta.is_file() {
        bail!(
            "artifact path is not a regular file: {}",
            canonical_target.display()
        );
    }

    let file_size = target_meta.len();
    if file_size == 0 {
        bail!("artifact file is empty (0 bytes): {}", path.display());
    }

    Ok((canonical_target, file_size))
}

// ---------------------------------------------------------------------------
// GGUF v2/v3 Binary Header Parser
// ---------------------------------------------------------------------------

struct HeaderReader<R: Read> {
    inner: R,
    file_size: u64,
    max_header_bytes: u64,
    bytes_read: u64,
    hasher: Sha256,
}

impl<R: Read> HeaderReader<R> {
    fn new(inner: R, file_size: u64, max_header_bytes: u64) -> Self {
        Self {
            inner,
            file_size,
            max_header_bytes,
            bytes_read: 0,
            hasher: Sha256::new(),
        }
    }

    fn remaining_file_bytes(&self) -> u64 {
        self.file_size.saturating_sub(self.bytes_read)
    }

    fn remaining_header_budget(&self) -> u64 {
        self.max_header_bytes.saturating_sub(self.bytes_read)
    }

    fn ensure_available(&self, needed: u64, context_label: &str) -> Result<()> {
        if needed > self.remaining_header_budget() {
            bail!(
                "GGUF {context_label} ({needed} bytes) exceeds maximum safe header budget ({} bytes)",
                self.max_header_bytes
            );
        }
        if needed > self.remaining_file_bytes() {
            bail!(
                "GGUF {context_label} requires {needed} bytes but only {} bytes remain (truncated or corrupted file)",
                self.remaining_file_bytes()
            );
        }
        Ok(())
    }

    fn read_exact_checked(&mut self, buf: &mut [u8], label: &str) -> Result<()> {
        let len = buf.len() as u64;
        self.ensure_available(len, label)?;
        self.inner
            .read_exact(buf)
            .with_context(|| format!("unexpected EOF while reading GGUF {label}"))?;
        self.hasher.update(&*buf);
        self.bytes_read = self
            .bytes_read
            .checked_add(len)
            .ok_or_else(|| anyhow!("GGUF byte counter overflow"))?;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8> {
        let mut b = [0u8; 1];
        self.read_exact_checked(&mut b, "u8")?;
        Ok(b[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        let mut b = [0u8; 2];
        self.read_exact_checked(&mut b, "u16")?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_i16(&mut self) -> Result<i16> {
        let mut b = [0u8; 2];
        self.read_exact_checked(&mut b, "i16")?;
        Ok(i16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact_checked(&mut b, "u32")?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let mut b = [0u8; 4];
        self.read_exact_checked(&mut b, "i32")?;
        Ok(i32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let mut b = [0u8; 8];
        self.read_exact_checked(&mut b, "u64")?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_i64(&mut self) -> Result<i64> {
        let mut b = [0u8; 8];
        self.read_exact_checked(&mut b, "i64")?;
        Ok(i64::from_le_bytes(b))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let mut b = [0u8; 4];
        self.read_exact_checked(&mut b, "f32")?;
        Ok(f32::from_le_bytes(b))
    }

    fn read_f64(&mut self) -> Result<f64> {
        let mut b = [0u8; 8];
        self.read_exact_checked(&mut b, "f64")?;
        Ok(f64::from_le_bytes(b))
    }

    fn read_bool(&mut self) -> Result<bool> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => bail!("invalid GGUF bool byte value {other} (expected 0 or 1)"),
        }
    }

    fn read_string(&mut self, max_len: u64, label: &str) -> Result<String> {
        let len = self.read_u64()?;
        if len > max_len {
            bail!(
                "GGUF {label} length {len} exceeds maximum safe limit {max_len}"
            );
        }
        self.ensure_available(len, label)?;
        let len_usize = usize::try_from(len)
            .with_context(|| format!("GGUF {label} length {len} overflows platform usize"))?;
        let mut buf = vec![0u8; len_usize];
        self.read_exact_checked(&mut buf, label)?;
        String::from_utf8(buf).with_context(|| format!("invalid UTF-8 in GGUF {label}"))
    }

    fn skip_string_validated(&mut self, max_len: u64, scratch: &mut Vec<u8>) -> Result<()> {
        let len = self.read_u64()?;
        if len > max_len {
            bail!(
                "GGUF array string element length {len} exceeds maximum safe limit {max_len}"
            );
        }
        self.ensure_available(len, "array string element")?;
        let len_usize = usize::try_from(len)
            .with_context(|| format!("GGUF string length {len} overflows platform usize"))?;
        scratch.resize(len_usize, 0);
        self.read_exact_checked(&mut scratch[..len_usize], "array string element")?;
        std::str::from_utf8(&scratch[..len_usize])
            .context("invalid UTF-8 in GGUF array string element")?;
        Ok(())
    }

    fn finish(self) -> (u64, String) {
        let digest = hex::encode(self.hasher.finalize());
        (self.bytes_read, digest)
    }
}

fn gguf_type_name(ty: u32) -> Result<&'static str> {
    match ty {
        0 => Ok("uint8"),
        1 => Ok("int8"),
        2 => Ok("uint16"),
        3 => Ok("int16"),
        4 => Ok("uint32"),
        5 => Ok("int32"),
        6 => Ok("float32"),
        7 => Ok("bool"),
        8 => Ok("string"),
        9 => Ok("array"),
        10 => Ok("uint64"),
        11 => Ok("int64"),
        12 => Ok("float64"),
        other => bail!("unsupported or corrupted GGUF metadata value type: {other}"),
    }
}

fn gguf_type_min_bytes(ty: u32) -> Result<u64> {
    match ty {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        8 | 10..=12 => Ok(8),
        9 => Ok(12),
        other => bail!("unsupported or corrupted GGUF metadata value type: {other}"),
    }
}

fn read_gguf_value<R: Read>(
    reader: &mut HeaderReader<R>,
    val_type: u32,
    depth: usize,
    redacted_count: &mut usize,
    scratch: &mut Vec<u8>,
) -> Result<GgufValue> {
    match val_type {
        0 => Ok(GgufValue::UInt(u64::from(reader.read_u8()?))),
        1 => Ok(GgufValue::Int(i64::from(reader.read_i8()?))),
        2 => Ok(GgufValue::UInt(u64::from(reader.read_u16()?))),
        3 => Ok(GgufValue::Int(i64::from(reader.read_i16()?))),
        4 => Ok(GgufValue::UInt(u64::from(reader.read_u32()?))),
        5 => Ok(GgufValue::Int(i64::from(reader.read_i32()?))),
        6 => Ok(GgufValue::Float(f64::from(reader.read_f32()?))),
        7 => Ok(GgufValue::Bool(reader.read_bool()?)),
        8 => {
            let raw = reader.read_string(MAX_GGUF_STRING_LEN, "metadata string value")?;
            let (clean, n) = redact_secrets(&raw);
            *redacted_count += n;
            Ok(GgufValue::String(clean))
        }
        9 => {
            if depth >= MAX_GGUF_ARRAY_DEPTH {
                bail!("GGUF nested array depth exceeds safe limit ({MAX_GGUF_ARRAY_DEPTH})");
            }
            let elem_type = reader.read_u32()?;
            let elem_type_name = gguf_type_name(elem_type)?;
            let min_bytes = gguf_type_min_bytes(elem_type)?;
            let len = reader.read_u64()?;
            if len > MAX_GGUF_ARRAY_LEN {
                bail!(
                    "GGUF array length {len} exceeds maximum safe limit {MAX_GGUF_ARRAY_LEN}"
                );
            }
            let min_total = len
                .checked_mul(min_bytes)
                .ok_or_else(|| anyhow!("GGUF array byte length overflow"))?;
            reader.ensure_available(min_total, "metadata array payload")?;

            let preview_cap = usize::try_from(len.min(MAX_GGUF_ARRAY_PREVIEW as u64)).unwrap_or(0);
            let mut preview = Vec::with_capacity(preview_cap);
            for idx in 0..len {
                if (idx as usize) < MAX_GGUF_ARRAY_PREVIEW {
                    let elem = read_gguf_value(reader, elem_type, depth + 1, redacted_count, scratch)?;
                    preview.push(elem);
                } else {
                    skip_gguf_value(reader, elem_type, depth + 1, scratch)?;
                }
            }
            Ok(GgufValue::Array {
                elem_type: elem_type_name.to_string(),
                len,
                preview,
            })
        }
        10 => Ok(GgufValue::UInt(reader.read_u64()?)),
        11 => Ok(GgufValue::Int(reader.read_i64()?)),
        12 => Ok(GgufValue::Float(reader.read_f64()?)),
        other => bail!("unsupported or corrupted GGUF metadata value type: {other}"),
    }
}

fn skip_gguf_value<R: Read>(
    reader: &mut HeaderReader<R>,
    val_type: u32,
    depth: usize,
    scratch: &mut Vec<u8>,
) -> Result<()> {
    match val_type {
        0 => {
            let _ = reader.read_u8()?;
            Ok(())
        }
        1 => {
            let _ = reader.read_i8()?;
            Ok(())
        }
        2 => {
            let _ = reader.read_u16()?;
            Ok(())
        }
        3 => {
            let _ = reader.read_i16()?;
            Ok(())
        }
        4 => {
            let _ = reader.read_u32()?;
            Ok(())
        }
        5 => {
            let _ = reader.read_i32()?;
            Ok(())
        }
        6 => {
            let _ = reader.read_f32()?;
            Ok(())
        }
        7 => {
            let _ = reader.read_bool()?;
            Ok(())
        }
        8 => reader.skip_string_validated(MAX_GGUF_STRING_LEN, scratch),
        9 => {
            if depth >= MAX_GGUF_ARRAY_DEPTH {
                bail!("GGUF nested array depth exceeds safe limit ({MAX_GGUF_ARRAY_DEPTH})");
            }
            let elem_type = reader.read_u32()?;
            let min_bytes = gguf_type_min_bytes(elem_type)?;
            let len = reader.read_u64()?;
            if len > MAX_GGUF_ARRAY_LEN {
                bail!(
                    "GGUF nested array length {len} exceeds maximum safe limit {MAX_GGUF_ARRAY_LEN}"
                );
            }
            let min_total = len
                .checked_mul(min_bytes)
                .ok_or_else(|| anyhow!("GGUF nested array byte length overflow"))?;
            reader.ensure_available(min_total, "nested metadata array payload")?;
            for _ in 0..len {
                skip_gguf_value(reader, elem_type, depth + 1, scratch)?;
            }
            Ok(())
        }
        10 => {
            let _ = reader.read_u64()?;
            Ok(())
        }
        11 => {
            let _ = reader.read_i64()?;
            Ok(())
        }
        12 => {
            let _ = reader.read_f64()?;
            Ok(())
        }
        other => bail!("unsupported or corrupted GGUF metadata value type: {other}"),
    }
}

/// Map a standard GGUF `general.file_type` code to its human-readable quantization label.
pub fn gguf_file_type_name(file_type: u32) -> String {
    match file_type {
        0 => "F32".to_string(),
        1 => "F16".to_string(),
        2 => "Q4_0".to_string(),
        3 => "Q4_1".to_string(),
        7 => "Q8_0".to_string(),
        8 => "Q5_0".to_string(),
        9 => "Q5_1".to_string(),
        10 => "Q2_K".to_string(),
        11 => "Q3_K_S".to_string(),
        12 => "Q3_K_M".to_string(),
        13 => "Q3_K_L".to_string(),
        14 => "Q4_K_S".to_string(),
        15 => "Q4_K_M".to_string(),
        16 => "Q5_K_S".to_string(),
        17 => "Q5_K_M".to_string(),
        18 => "Q6_K".to_string(),
        19 => "IQ2_XXS".to_string(),
        20 => "IQ2_XS".to_string(),
        21 => "Q2_K_S".to_string(),
        22 => "IQ3_XS".to_string(),
        23 => "IQ3_XXS".to_string(),
        24 => "IQ1_S".to_string(),
        25 => "IQ4_NL".to_string(),
        26 => "IQ3_S".to_string(),
        27 => "IQ3_M".to_string(),
        28 => "IQ2_S".to_string(),
        29 => "IQ2_M".to_string(),
        30 => "IQ4_XS".to_string(),
        31 => "IQ1_M".to_string(),
        32 => "BF16".to_string(),
        36 => "TQ1_0".to_string(),
        37 => "TQ2_0".to_string(),
        other => format!("UNKNOWN({other})"),
    }
}

fn gguf_file_type_bytes_per_param(file_type: Option<u32>) -> f64 {
    match file_type {
        Some(0) => 4.0,
        Some(1 | 32) => 2.0,
        Some(7) => 1.06,
        Some(18) => 0.82,
        Some(8 | 9 | 16 | 17) => 0.70,
        Some(2 | 3 | 14 | 15 | 25 | 30) => 0.57,
        Some(11..=13 | 22 | 23 | 26 | 27) => 0.45,
        Some(10 | 19..=21 | 28 | 29 | 37) => 0.31,
        Some(24 | 31 | 36) => 0.21,
        _ => 0.58,
    }
}

fn gguf_is_ultra_low_quant(file_type: Option<u32>) -> bool {
    matches!(
        file_type,
        Some(10 | 19..=21 | 24 | 28 | 29 | 31 | 36 | 37)
    )
}

fn lookup_arch_or_suffix_u64(
    metadata: &BTreeMap<String, GgufValue>,
    arch: Option<&str>,
    suffix: &str,
) -> Option<u64> {
    if let Some(a) = arch {
        let exact = format!("{a}.{suffix}");
        if let Some(v) = metadata.get(&exact).and_then(GgufValue::as_u64) {
            return Some(v);
        }
    }
    let dot_suffix = format!(".{suffix}");
    metadata
        .iter()
        .find(|(k, _)| k.ends_with(&dot_suffix))
        .and_then(|(_, v)| v.as_u64())
}

/// Inspect a GGUF v2/v3 file header in Pure Rust with strict DoS bounds and symlink protection.
pub fn inspect_gguf_file(path: &Path) -> Result<GgufMetadata> {
    inspect_gguf_file_inner(path, None)
}

/// Inspect a GGUF v2/v3 file confined within `allowed_root`.
pub fn inspect_gguf_file_under(path: &Path, allowed_root: &Path) -> Result<GgufMetadata> {
    inspect_gguf_file_inner(path, Some(allowed_root))
}

fn inspect_gguf_file_inner(path: &Path, allowed_root: Option<&Path>) -> Result<GgufMetadata> {
    let (canonical_path, file_size_bytes) = validate_safe_artifact_file(path, allowed_root)?;
    if file_size_bytes < 24 {
        bail!(
            "GGUF file is too small ({file_size_bytes} bytes; minimum header is 24 bytes): {}",
            path.display()
        );
    }

    let file = File::open(&canonical_path)
        .with_context(|| format!("failed to open GGUF file {}", canonical_path.display()))?;
    let mut reader = HeaderReader::new(
        BufReader::new(file),
        file_size_bytes,
        MAX_GGUF_HEADER_BYTES,
    );

    let mut magic = [0u8; 4];
    reader.read_exact_checked(&mut magic, "magic")?;
    if magic != GGUF_MAGIC {
        bail!(
            "invalid GGUF magic bytes {:?} (expected b\"GGUF\") in {}",
            magic,
            path.display()
        );
    }

    let version = reader.read_u32()?;
    if !(GGUF_MIN_VERSION..=GGUF_MAX_VERSION).contains(&version) {
        bail!(
            "unsupported GGUF version {version} (supported: v{GGUF_MIN_VERSION}..=v{GGUF_MAX_VERSION})"
        );
    }

    let tensor_count = reader.read_u64()?;
    if tensor_count > MAX_GGUF_TENSORS {
        bail!(
            "GGUF tensor_count {tensor_count} exceeds maximum safe limit {MAX_GGUF_TENSORS}"
        );
    }

    let metadata_kv_count = reader.read_u64()?;
    if metadata_kv_count > MAX_GGUF_METADATA_KV {
        bail!(
            "GGUF metadata_kv_count {metadata_kv_count} exceeds maximum safe limit {MAX_GGUF_METADATA_KV}"
        );
    }

    // Each KV entry takes at least 13 bytes (8-byte key len + 1-byte key + 4-byte type).
    let min_kv_bytes = metadata_kv_count
        .checked_mul(12)
        .ok_or_else(|| anyhow!("GGUF metadata_kv_count byte calculation overflow"))?;
    reader.ensure_available(min_kv_bytes, "metadata key-value table")?;

    let mut metadata = BTreeMap::new();
    let mut redacted_secret_count = 0usize;
    let mut scratch = Vec::new();

    for idx in 0..metadata_kv_count {
        let key = reader
            .read_string(MAX_GGUF_KEY_LEN, "metadata key")
            .with_context(|| format!("failed reading GGUF metadata key #{idx}"))?;
        if key.is_empty() {
            bail!("GGUF metadata key #{idx} is empty");
        }
        let val_type = reader
            .read_u32()
            .with_context(|| format!("failed reading GGUF metadata value type for key {key:?}"))?;
        let val = read_gguf_value(&mut reader, val_type, 0, &mut redacted_secret_count, &mut scratch)
            .with_context(|| format!("failed reading GGUF metadata value for key {key:?}"))?;
        metadata.insert(key, val);
    }

    let (header_size_bytes, header_sha256) = reader.finish();

    let architecture = metadata
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .map(str::to_string);
    let model_name = metadata
        .get("general.name")
        .and_then(GgufValue::as_str)
        .map(str::to_string);
    let file_type = metadata
        .get("general.file_type")
        .and_then(GgufValue::as_u64)
        .and_then(|v| u32::try_from(v).ok());
    let quantization_hint = file_type.map(gguf_file_type_name).or_else(|| {
        metadata
            .get("general.quantization_version")
            .and_then(GgufValue::as_u64)
            .map(|v| format!("quant_v{v}"))
    });

    let arch_ref = architecture.as_deref();
    let context_length = lookup_arch_or_suffix_u64(&metadata, arch_ref, "context_length");
    let embedding_length = lookup_arch_or_suffix_u64(&metadata, arch_ref, "embedding_length");
    let block_count = lookup_arch_or_suffix_u64(&metadata, arch_ref, "block_count");
    let attention_head_count =
        lookup_arch_or_suffix_u64(&metadata, arch_ref, "attention.head_count");
    let attention_head_count_kv =
        lookup_arch_or_suffix_u64(&metadata, arch_ref, "attention.head_count_kv");

    Ok(GgufMetadata {
        path: path.display().to_string(),
        version,
        tensor_count,
        metadata_kv_count,
        file_size_bytes,
        header_size_bytes,
        header_sha256,
        architecture,
        model_name,
        file_type,
        quantization_hint,
        context_length,
        embedding_length,
        block_count,
        attention_head_count,
        attention_head_count_kv,
        metadata,
        redacted_secret_count,
    })
}

// ---------------------------------------------------------------------------
// Safetensors Binary Header Parser
// ---------------------------------------------------------------------------

fn safetensors_dtype_bits(dtype: &str) -> Option<u64> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" => Some(8),
        "I16" | "U16" | "F16" | "BF16" => Some(16),
        "I32" | "U32" | "F32" => Some(32),
        "I64" | "U64" | "F64" => Some(64),
        "F4" | "U4" => Some(4),
        _ => None,
    }
}

fn expected_tensor_byte_len(elem_count: u64, bits: u64) -> Result<u64> {
    if bits % 8 == 0 {
        let bytes_per_elem = bits / 8;
        elem_count
            .checked_mul(bytes_per_elem)
            .ok_or_else(|| anyhow!("Safetensors tensor byte size overflow"))
    } else if bits == 4 {
        Ok(elem_count.div_ceil(2))
    } else {
        bail!("unsupported Safetensors bit-width {bits}")
    }
}

/// Inspect a Safetensors file header in Pure Rust with strict bounds, monotonic/in-bounds
/// `data_offsets` verification, and automatic secret redaction on `__metadata__`.
pub fn inspect_safetensors_file(path: &Path) -> Result<SafetensorsMetadata> {
    inspect_safetensors_file_inner(path, None)
}

/// Inspect a Safetensors file confined within `allowed_root`.
pub fn inspect_safetensors_file_under(
    path: &Path,
    allowed_root: &Path,
) -> Result<SafetensorsMetadata> {
    inspect_safetensors_file_inner(path, Some(allowed_root))
}

fn inspect_safetensors_file_inner(
    path: &Path,
    allowed_root: Option<&Path>,
) -> Result<SafetensorsMetadata> {
    let (canonical_path, file_size_bytes) = validate_safe_artifact_file(path, allowed_root)?;
    if file_size_bytes < 10 {
        bail!(
            "Safetensors file is too small ({file_size_bytes} bytes; minimum is 10 bytes): {}",
            path.display()
        );
    }

    let file = File::open(&canonical_path)
        .with_context(|| format!("failed to open Safetensors file {}", canonical_path.display()))?;
    let mut reader = BufReader::new(file);

    let mut len_bytes = [0u8; 8];
    reader
        .read_exact(&mut len_bytes)
        .context("failed to read 8-byte Safetensors header length")?;
    let header_len = u64::from_le_bytes(len_bytes);

    if header_len < 2 {
        bail!("invalid Safetensors header length {header_len} (minimum valid JSON object is 2 bytes)");
    }
    if header_len > MAX_SAFETENSORS_HEADER_BYTES {
        bail!(
            "Safetensors header length {header_len} exceeds safe limit {MAX_SAFETENSORS_HEADER_BYTES} bytes"
        );
    }

    let header_end = 8u64
        .checked_add(header_len)
        .ok_or_else(|| anyhow!("Safetensors header length arithmetic overflow"))?;
    if header_end > file_size_bytes {
        bail!(
            "Safetensors header length ({header_len} bytes + 8) exceeds file size ({file_size_bytes} bytes)"
        );
    }

    let header_len_usize = usize::try_from(header_len)
        .with_context(|| format!("Safetensors header length {header_len} overflows usize"))?;
    let mut header_bytes = vec![0u8; header_len_usize];
    reader
        .read_exact(&mut header_bytes)
        .context("unexpected EOF while reading Safetensors JSON header")?;

    let mut hasher = Sha256::new();
    hasher.update(len_bytes);
    hasher.update(&header_bytes);
    let header_sha256 = hex::encode(hasher.finalize());

    let header_str =
        std::str::from_utf8(&header_bytes).context("Safetensors header is not valid UTF-8")?;
    let parsed: serde_json::Value =
        serde_json::from_str(header_str).context("Safetensors header is not valid JSON")?;
    let obj = parsed
        .as_object()
        .ok_or_else(|| anyhow!("Safetensors header top-level JSON value must be an object"))?;

    let data_section_len = file_size_bytes - header_end;
    let mut metadata = BTreeMap::new();
    let mut redacted_secret_count = 0usize;
    let mut dtype_breakdown: BTreeMap<String, usize> = BTreeMap::new();
    let mut dtype_param_breakdown: BTreeMap<String, u64> = BTreeMap::new();
    let mut tensors: Vec<SafetensorsTensorInfo> = Vec::new();
    let mut total_parameters = 0u64;
    let mut total_tensor_bytes = 0u64;

    for (key, val) in obj {
        if key == "__metadata__" {
            let meta_obj = val.as_object().ok_or_else(|| {
                anyhow!("Safetensors __metadata__ entry must be a JSON object")
            })?;
            for (mk, mv) in meta_obj {
                let raw_val = match mv {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                let (redacted_val, n) = redact_secrets(&raw_val);
                redacted_secret_count += n;
                metadata.insert(mk.clone(), redacted_val);
            }
            continue;
        }

        if tensors.len() >= MAX_SAFETENSORS_TENSORS {
            bail!(
                "Safetensors tensor count exceeds maximum safe limit {MAX_SAFETENSORS_TENSORS}"
            );
        }

        let t_obj = val.as_object().ok_or_else(|| {
            anyhow!("Safetensors tensor entry {key:?} must be a JSON object")
        })?;

        let dtype = t_obj
            .get("dtype")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| anyhow!("Safetensors tensor {key:?} missing string field 'dtype'"))?;
        let dtype_bits = safetensors_dtype_bits(dtype)
            .ok_or_else(|| anyhow!("Safetensors tensor {key:?} has unsupported dtype {dtype:?}"))?;

        let shape_arr = t_obj
            .get("shape")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| anyhow!("Safetensors tensor {key:?} missing array field 'shape'"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut elem_count: u64 = 1;
        for dim_val in shape_arr {
            let dim = dim_val.as_u64().ok_or_else(|| {
                anyhow!("Safetensors tensor {key:?} has non-u64 dimension in 'shape'")
            })?;
            shape.push(dim);
            elem_count = elem_count
                .checked_mul(dim)
                .ok_or_else(|| anyhow!("Safetensors tensor {key:?} shape element count overflow"))?;
        }

        let offsets_arr = t_obj
            .get("data_offsets")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| {
                anyhow!("Safetensors tensor {key:?} missing array field 'data_offsets'")
            })?;
        if offsets_arr.len() != 2 {
            bail!(
                "Safetensors tensor {key:?} 'data_offsets' must contain exactly 2 integers, got {}",
                offsets_arr.len()
            );
        }
        let begin = offsets_arr[0].as_u64().ok_or_else(|| {
            anyhow!("Safetensors tensor {key:?} 'data_offsets[0]' must be a non-negative integer")
        })?;
        let end = offsets_arr[1].as_u64().ok_or_else(|| {
            anyhow!("Safetensors tensor {key:?} 'data_offsets[1]' must be a non-negative integer")
        })?;

        if begin > end {
            bail!(
                "Safetensors tensor {key:?} has non-monotonic data_offsets [{begin}, {end}]"
            );
        }
        if end > data_section_len {
            bail!(
                "Safetensors tensor {key:?} data_offsets [{begin}, {end}] exceed data section length {data_section_len}"
            );
        }

        let byte_span = end - begin;
        let expected_bytes = expected_tensor_byte_len(elem_count, dtype_bits)?;
        if byte_span != expected_bytes {
            bail!(
                "Safetensors tensor {key:?} byte span {byte_span} does not match expected {expected_bytes} bytes for dtype {dtype} and shape {shape:?}"
            );
        }

        total_parameters = total_parameters
            .checked_add(elem_count)
            .ok_or_else(|| anyhow!("Safetensors total parameter count overflow"))?;
        total_tensor_bytes = total_tensor_bytes
            .checked_add(byte_span)
            .ok_or_else(|| anyhow!("Safetensors total tensor byte count overflow"))?;

        *dtype_breakdown.entry(dtype.to_string()).or_insert(0) += 1;
        *dtype_param_breakdown.entry(dtype.to_string()).or_insert(0) += elem_count;

        tensors.push(SafetensorsTensorInfo {
            name: key.clone(),
            dtype: dtype.to_string(),
            shape,
            data_offsets: [begin, end],
        });
    }

    // Sort deterministically by (begin, end, name) and verify strict non-overlapping monotonic offsets.
    tensors.sort_by(|a, b| {
        a.data_offsets[0]
            .cmp(&b.data_offsets[0])
            .then_with(|| a.data_offsets[1].cmp(&b.data_offsets[1]))
            .then_with(|| a.name.cmp(&b.name))
    });

    for pair in tensors.windows(2) {
        let prev = &pair[0];
        let curr = &pair[1];
        if curr.data_offsets[0] < prev.data_offsets[1] {
            bail!(
                "Safetensors overlapping data_offsets between {:?} ({:?}) and {:?} ({:?})",
                prev.name,
                prev.data_offsets,
                curr.name,
                curr.data_offsets
            );
        }
    }

    Ok(SafetensorsMetadata {
        path: path.display().to_string(),
        file_size_bytes,
        header_size_bytes: header_end,
        header_sha256,
        tensor_count: tensors.len(),
        total_parameters,
        total_tensor_bytes,
        dtype_breakdown,
        dtype_param_breakdown,
        metadata,
        redacted_secret_count,
        tensors,
    })
}

/// Auto-detect GGUF vs Safetensors format for `path` and inspect it, converting
/// parse/validation errors into `ArtifactSummary::Corrupt` for direct gate evaluation.
pub fn inspect_artifact_file(path: &Path) -> ArtifactSummary {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    if ext == "gguf" {
        return match inspect_gguf_file(path) {
            Ok(meta) => ArtifactSummary::Gguf(meta),
            Err(err) => ArtifactSummary::Corrupt {
                path: path.display().to_string(),
                format_hint: "gguf".to_string(),
                error: err.to_string(),
            },
        };
    }

    if ext == "safetensors" {
        return match inspect_safetensors_file(path) {
            Ok(meta) => ArtifactSummary::Safetensors(meta),
            Err(err) => ArtifactSummary::Corrupt {
                path: path.display().to_string(),
                format_hint: "safetensors".to_string(),
                error: err.to_string(),
            },
        };
    }

    // Fallback: sniff first 4 bytes safely if the file passes boundary checks.
    if let Ok((canonical, size)) = validate_safe_artifact_file(path, None) {
        if size >= 4 {
            if let Ok(mut f) = File::open(&canonical) {
                let mut magic = [0u8; 4];
                if f.read_exact(&mut magic).is_ok() && magic == GGUF_MAGIC {
                    return match inspect_gguf_file(path) {
                        Ok(meta) => ArtifactSummary::Gguf(meta),
                        Err(err) => ArtifactSummary::Corrupt {
                            path: path.display().to_string(),
                            format_hint: "gguf".to_string(),
                            error: err.to_string(),
                        },
                    };
                }
            }
        }
    }

    match inspect_safetensors_file(path) {
        Ok(meta) => ArtifactSummary::Safetensors(meta),
        Err(err) => ArtifactSummary::Corrupt {
            path: path.display().to_string(),
            format_hint: if ext.is_empty() {
                "unknown".to_string()
            } else {
                ext
            },
            error: err.to_string(),
        },
    }
}

// ---------------------------------------------------------------------------
// Hardware Fit & Deployment Readiness Gate
// ---------------------------------------------------------------------------

fn round2(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 100.0).round() / 100.0
}

fn sanitize_non_neg(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        0.0
    }
}

fn estimate_gguf_kv_cache_gb(meta: &GgufMetadata, weights_gb: f64, target_ctx: u64) -> f64 {
    let ctx = target_ctx.max(512);
    if let (Some(layers), Some(d_model), Some(heads)) = (
        meta.block_count,
        meta.embedding_length,
        meta.attention_head_count,
    ) {
        if layers > 0 && d_model > 0 && heads > 0 {
            let head_dim = (d_model as f64) / (heads as f64);
            let kv_heads = meta.attention_head_count_kv.unwrap_or(heads).max(1) as f64;
            let kv_dim = head_dim * kv_heads;
            // K + V tensors in FP16 (2 bytes each) => 4 bytes per layer * kv_dim * ctx
            let bytes = 4.0 * (layers as f64) * kv_dim * (ctx as f64);
            return round2(bytes / GIB);
        }
    }

    let bpp = gguf_file_type_bytes_per_param(meta.file_type);
    let est_params_b = if bpp > 0.0 { weights_gb / bpp } else { 0.0 };
    estimate_generic_kv_cache_gb(est_params_b, ctx)
}

fn estimate_generic_kv_cache_gb(est_params_b: f64, target_ctx: u64) -> f64 {
    let ctx_scale = (target_ctx.max(512) as f64) / 4096.0;
    if est_params_b <= 0.01 {
        return round2((0.02 * ctx_scale).max(0.01));
    }
    round2((est_params_b * 0.075 * ctx_scale).max(0.05))
}

fn build_corrupt_report(
    budget: &HardwareBudget,
    reason_en: String,
    reason_th: String,
) -> DeploymentReadinessReport {
    let usable_vram = round2(sanitize_non_neg(budget.total_vram_gb) * 0.92);
    let usable_ram = round2(sanitize_non_neg(budget.total_ram_gb) * 0.85);
    let available_budget_gb = if usable_vram > 0.0 {
        usable_vram
    } else {
        usable_ram
    };

    let check = ReadinessCheck {
        id: "artifact_integrity".to_string(),
        status: CheckStatus::Fail,
        message_en: reason_en.clone(),
        message_th: reason_th.clone(),
    };

    DeploymentReadinessReport {
        verdict: ReadinessVerdict::BlockedCorruptArtifact,
        estimated_memory_gb: 0.0,
        weights_memory_gb: 0.0,
        kv_cache_memory_gb: 0.0,
        runtime_margin_gb: 0.0,
        available_budget_gb,
        recommended_engine: DeployEngine::LlamaCpp,
        checks: vec![check],
        summary_en: format!("Blocked: corrupt or invalid model artifact — {reason_en}"),
        summary_th: format!("บล็อกการดีพลอย: ไฟล์โมเดลเสียหายหรือไม่สมบูรณ์ — {reason_th}"),
    }
}

/// Evaluate whether a parsed model artifact is structurally sound and fits the target
/// hardware budget, returning a deterministic bilingual (EN+TH) readiness report.
pub fn evaluate_deployment_readiness(
    artifact: &ArtifactSummary,
    budget: &HardwareBudget,
) -> DeploymentReadinessReport {
    match artifact {
        ArtifactSummary::Corrupt {
            path,
            format_hint,
            error,
        } => {
            let reason_en = format!(
                "Failed to verify {format_hint} artifact ({path}): {error}"
            );
            let reason_th = format!(
                "ตรวจสอบไฟล์โมเดลรูปแบบ {format_hint} ({path}) ไม่ผ่าน: {error}"
            );
            build_corrupt_report(budget, reason_en, reason_th)
        }
        ArtifactSummary::Gguf(meta) => evaluate_gguf_readiness(meta, budget),
        ArtifactSummary::Safetensors(meta) => evaluate_safetensors_readiness(meta, budget),
    }
}

fn evaluate_gguf_readiness(
    meta: &GgufMetadata,
    budget: &HardwareBudget,
) -> DeploymentReadinessReport {
    // Structural sanity checks for manually constructed or degenerate metadata.
    if !(GGUF_MIN_VERSION..=GGUF_MAX_VERSION).contains(&meta.version)
        || meta.tensor_count == 0
        || meta.file_size_bytes < 24
        || meta.header_sha256.is_empty()
    {
        return build_corrupt_report(
            budget,
            format!(
                "GGUF metadata failed structural validation (version={}, tensors={}, size={} bytes).",
                meta.version, meta.tensor_count, meta.file_size_bytes
            ),
            format!(
                "ข้อมูลหัวไฟล์ GGUF ไม่ผ่านการตรวจสอบโครงสร้าง (เวอร์ชัน={}, จำนวนเทนเซอร์={}, ขนาด={} ไบต์)",
                meta.version, meta.tensor_count, meta.file_size_bytes
            ),
        );
    }

    let mut checks = Vec::new();
    let mut has_warning = false;

    checks.push(ReadinessCheck {
        id: "artifact_integrity".to_string(),
        status: CheckStatus::Pass,
        message_en: format!(
            "Valid GGUF v{} artifact ({} tensors, header SHA-256: {}...).",
            meta.version,
            meta.tensor_count,
            &meta.header_sha256[..meta.header_sha256.len().min(12)]
        ),
        message_th: format!(
            "ไฟล์ GGUF v{} ถูกต้อง ({} เทนเซอร์, ลายนิ้วมือหัวไฟล์ SHA-256: {}...)",
            meta.version,
            meta.tensor_count,
            &meta.header_sha256[..meta.header_sha256.len().min(12)]
        ),
    });

    let target_ctx = if budget.target_context_len > 0 {
        budget.target_context_len
    } else {
        meta.context_length.unwrap_or(4096)
    };

    let data_bytes = meta.file_size_bytes.saturating_sub(meta.header_size_bytes);
    let weights_memory_gb = round2((data_bytes as f64) / GIB);
    let kv_cache_memory_gb = estimate_gguf_kv_cache_gb(meta, weights_memory_gb, target_ctx);
    let runtime_margin_gb = round2(0.5 + (weights_memory_gb * 0.08));
    let estimated_memory_gb = round2(weights_memory_gb + kv_cache_memory_gb + runtime_margin_gb);

    let usable_vram_gb = round2(sanitize_non_neg(budget.total_vram_gb) * 0.92);
    let usable_ram_gb = round2(sanitize_non_neg(budget.total_ram_gb) * 0.85);

    let recommended_engine = DeployEngine::LlamaCpp;

    // Determine available memory budget & GPU/CPU placement for GGUF (llama.cpp supports partial offload).
    let (available_budget_gb, insufficient_memory) = if usable_vram_gb > 0.0 {
        if estimated_memory_gb <= usable_vram_gb {
            (usable_vram_gb, false)
        } else if estimated_memory_gb <= round2(usable_vram_gb + usable_ram_gb) {
            has_warning = true;
            checks.push(ReadinessCheck {
                id: "gpu_offload_partial".to_string(),
                status: CheckStatus::Warn,
                message_en: format!(
                    "Estimated memory ({estimated_memory_gb:.2} GB) exceeds usable VRAM ({usable_vram_gb:.2} GB); layers will spill to system RAM, reducing throughput. Consider stronger quantization (e.g. Q4_K_M)."
                ),
                message_th: format!(
                    "หน่วยความจำที่คาดว่าจะใช้ ({estimated_memory_gb:.2} GB) เกิน VRAM ที่ใช้ได้ ({usable_vram_gb:.2} GB) ระบบจะแบ่งเลเยอร์ไปรันบน RAM ซึ่งความเร็วจะลดลง แนะนำให้ควอนไทซ์เพิ่ม (เช่น Q4_K_M)"
                ),
            });
            (round2(usable_vram_gb + usable_ram_gb), false)
        } else {
            (round2(usable_vram_gb + usable_ram_gb), true)
        }
    } else if usable_ram_gb > 0.0 {
        if estimated_memory_gb <= usable_ram_gb {
            (usable_ram_gb, false)
        } else {
            (usable_ram_gb, true)
        }
    } else {
        (0.0, true)
    };

    if insufficient_memory {
        checks.push(ReadinessCheck {
            id: "memory_fit".to_string(),
            status: CheckStatus::Fail,
            message_en: format!(
                "Insufficient memory: estimated {estimated_memory_gb:.2} GB (weights {weights_memory_gb:.2} + KV {kv_cache_memory_gb:.2} + margin {runtime_margin_gb:.2} GB) exceeds available budget {available_budget_gb:.2} GB."
            ),
            message_th: format!(
                "หน่วยความจำไม่เพียงพอ: คาดว่าจะใช้ {estimated_memory_gb:.2} GB (น้ำหนัก {weights_memory_gb:.2} + KV {kv_cache_memory_gb:.2} + สำรองระบบ {runtime_margin_gb:.2} GB) เกินงบหน่วยความจำที่มี {available_budget_gb:.2} GB"
            ),
        });
    } else {
        let util_ratio = if available_budget_gb > 0.0 {
            estimated_memory_gb / available_budget_gb
        } else {
            1.0
        };
        if util_ratio >= 0.85 {
            has_warning = true;
            checks.push(ReadinessCheck {
                id: "memory_fit".to_string(),
                status: CheckStatus::Warn,
                message_en: format!(
                    "Tight memory headroom: {estimated_memory_gb:.2} GB / {available_budget_gb:.2} GB ({:.0}% utilization). Quantizing lower or shortening context is recommended.",
                    util_ratio * 100.0
                ),
                message_th: format!(
                    "พื้นที่หน่วยความจำเหลือค่อนข้างจำกัด: {estimated_memory_gb:.2} GB / {available_budget_gb:.2} GB (ใช้งาน {:.0}%) แนะนำให้ลดบิตควอนไทซ์หรือลดความยาวบริบท",
                    util_ratio * 100.0
                ),
            });
        } else {
            checks.push(ReadinessCheck {
                id: "memory_fit".to_string(),
                status: CheckStatus::Pass,
                message_en: format!(
                    "Memory fits comfortably: {estimated_memory_gb:.2} GB / {available_budget_gb:.2} GB ({:.0}% utilization).",
                    util_ratio * 100.0
                ),
                message_th: format!(
                    "หน่วยความจำเพียงพอ: {estimated_memory_gb:.2} GB / {available_budget_gb:.2} GB (ใช้งาน {:.0}%)",
                    util_ratio * 100.0
                ),
            });
        }
    }

    // Quantization quality / efficiency check.
    if meta.file_type == Some(0) {
        has_warning = true;
        checks.push(ReadinessCheck {
            id: "quantization_profile".to_string(),
            status: CheckStatus::Warn,
            message_en: "Artifact uses full FP32 weights (F32); quantizing to F16, Q8_0, or Q4_K_M will cut memory usage by 2x-7x with minimal quality loss.".to_string(),
            message_th: "ไฟล์โมเดลใช้ค่าน้ำหนักแบบ FP32 เต็มรูปแบบ (F32) แนะนำให้ควอนไทซ์เป็น F16, Q8_0 หรือ Q4_K_M เพื่อลดการใช้หน่วยความจำ 2-7 เท่าโดยคุณภาพแทบไม่ลดลง".to_string(),
        });
    } else if gguf_is_ultra_low_quant(meta.file_type) {
        has_warning = true;
        let qname = meta
            .quantization_hint
            .as_deref()
            .unwrap_or("low-bit");
        checks.push(ReadinessCheck {
            id: "quantization_profile".to_string(),
            status: CheckStatus::Warn,
            message_en: format!(
                "Aggressive ultra-low-bit quantization ({qname}) detected; reasoning and Thai accuracy may degrade. Prefer Q4_K_M or Q5_K_M when memory permits."
            ),
            message_th: format!(
                "ตรวจพบการควอนไทซ์บิตต่ำมาก ({qname}) อาจทำให้ความแม่นยำภาษาไทยและการให้เหตุผลลดลง แนะนำให้ใช้ Q4_K_M หรือ Q5_K_M หากหน่วยความจำพอ"
            ),
        });
    } else {
        let qname = meta
            .quantization_hint
            .as_deref()
            .unwrap_or("standard");
        checks.push(ReadinessCheck {
            id: "quantization_profile".to_string(),
            status: CheckStatus::Pass,
            message_en: format!("Quantization profile ({qname}) is well-balanced for serving."),
            message_th: format!("รูปแบบการควอนไทซ์ ({qname}) สมดุลและเหมาะสำหรับการเสิร์ฟโมเดล"),
        });
    }

    // Context length compatibility check.
    if let Some(native_ctx) = meta.context_length {
        if target_ctx > native_ctx {
            has_warning = true;
            checks.push(ReadinessCheck {
                id: "context_window".to_string(),
                status: CheckStatus::Warn,
                message_en: format!(
                    "Requested context length ({target_ctx}) exceeds model native context ({native_ctx}); RoPE scaling or a shorter context is required."
                ),
                message_th: format!(
                    "ความยาวบริบทที่ต้องการ ({target_ctx}) เกินความยาวบริบทดั้งเดิมของโมเดล ({native_ctx}) ต้องเปิด RoPE scaling หรือลดความยาวบริบท"
                ),
            });
        } else {
            checks.push(ReadinessCheck {
                id: "context_window".to_string(),
                status: CheckStatus::Pass,
                message_en: format!(
                    "Target context length ({target_ctx}) is within model native limit ({native_ctx})."
                ),
                message_th: format!(
                    "ความยาวบริบทที่ต้องการ ({target_ctx}) อยู่ภายในขีดจำกัดดั้งเดิมของโมเดล ({native_ctx})"
                ),
            });
        }
    }

    // Secret redaction hygiene check.
    if meta.redacted_secret_count > 0 {
        has_warning = true;
        checks.push(ReadinessCheck {
            id: "metadata_hygiene".to_string(),
            status: CheckStatus::Warn,
            message_en: format!(
                "Redacted {} secret-like token(s) embedded in GGUF metadata; scrub metadata before sharing the artifact.",
                meta.redacted_secret_count
            ),
            message_th: format!(
                "ตรวจพบและปกปิดข้อความคล้ายคีย์ลับจำนวน {} รายการในเมตาดาต้า GGUF ควรทำความสะอาดเมตาดาต้าก่อนเผยแพร่ไฟล์",
                meta.redacted_secret_count
            ),
        });
    }

    let verdict = if insufficient_memory {
        ReadinessVerdict::BlockedInsufficientMemory
    } else if has_warning {
        ReadinessVerdict::ReadyWithQuantWarning
    } else {
        ReadinessVerdict::Ready
    };

    let (summary_en, summary_th) = format_readiness_summaries(
        verdict,
        "GGUF",
        estimated_memory_gb,
        available_budget_gb,
        recommended_engine,
    );

    DeploymentReadinessReport {
        verdict,
        estimated_memory_gb,
        weights_memory_gb,
        kv_cache_memory_gb,
        runtime_margin_gb,
        available_budget_gb,
        recommended_engine,
        checks,
        summary_en,
        summary_th,
    }
}

fn evaluate_safetensors_readiness(
    meta: &SafetensorsMetadata,
    budget: &HardwareBudget,
) -> DeploymentReadinessReport {
    if meta.tensor_count == 0
        || meta.file_size_bytes < 10
        || meta.header_sha256.is_empty()
    {
        return build_corrupt_report(
            budget,
            format!(
                "Safetensors metadata failed structural validation (tensors={}, size={} bytes).",
                meta.tensor_count, meta.file_size_bytes
            ),
            format!(
                "ข้อมูลหัวไฟล์ Safetensors ไม่ผ่านการตรวจสอบโครงสร้าง (จำนวนเทนเซอร์={}, ขนาด={} ไบต์)",
                meta.tensor_count, meta.file_size_bytes
            ),
        );
    }

    let mut checks = Vec::new();
    let mut has_warning = false;

    checks.push(ReadinessCheck {
        id: "artifact_integrity".to_string(),
        status: CheckStatus::Pass,
        message_en: format!(
            "Valid Safetensors artifact ({} tensors, {} parameters, header SHA-256: {}...).",
            meta.tensor_count,
            meta.total_parameters,
            &meta.header_sha256[..meta.header_sha256.len().min(12)]
        ),
        message_th: format!(
            "ไฟล์ Safetensors ถูกต้อง ({} เทนเซอร์, {} พารามิเตอร์, ลายนิ้วมือหัวไฟล์ SHA-256: {}...)",
            meta.tensor_count,
            meta.total_parameters,
            &meta.header_sha256[..meta.header_sha256.len().min(12)]
        ),
    });

    let target_ctx = if budget.target_context_len > 0 {
        budget.target_context_len
    } else {
        4096
    };

    let weight_bytes = if meta.total_tensor_bytes > 0 {
        meta.total_tensor_bytes
    } else {
        meta.total_parameters.saturating_mul(2)
    };
    let weights_memory_gb = round2((weight_bytes as f64) / GIB);
    let est_params_b = (meta.total_parameters as f64) / 1_000_000_000.0;
    let kv_cache_memory_gb = estimate_generic_kv_cache_gb(est_params_b, target_ctx);
    let runtime_margin_gb = round2(0.5 + (weights_memory_gb * 0.08));
    let estimated_memory_gb = round2(weights_memory_gb + kv_cache_memory_gb + runtime_margin_gb);

    let usable_vram_gb = round2(sanitize_non_neg(budget.total_vram_gb) * 0.92);
    let usable_ram_gb = round2(sanitize_non_neg(budget.total_ram_gb) * 0.85);

    let (recommended_engine, available_budget_gb, insufficient_memory) = if usable_vram_gb > 0.0 {
        let engine = if budget.total_vram_gb >= 24.0 && target_ctx >= 8192 {
            DeployEngine::Sglang
        } else {
            DeployEngine::Vllm
        };
        (engine, usable_vram_gb, estimated_memory_gb > usable_vram_gb)
    } else if usable_ram_gb > 0.0 {
        has_warning = true;
        checks.push(ReadinessCheck {
            id: "accelerator_match".to_string(),
            status: CheckStatus::Warn,
            message_en: "No GPU VRAM detected for Safetensors serving; convert and quantize to GGUF (Q4_K_M) for efficient CPU inference with llama.cpp.".to_string(),
            message_th: "ไม่พบ VRAM การ์ดจอสำหรับเสิร์ฟ Safetensors แนะนำให้แปลงและควอนไทซ์เป็น GGUF (Q4_K_M) เพื่อรันบน CPU ด้วย llama.cpp อย่างมีประสิทธิภาพ".to_string(),
        });
        (
            DeployEngine::LlamaCpp,
            usable_ram_gb,
            estimated_memory_gb > usable_ram_gb,
        )
    } else {
        (DeployEngine::Vllm, 0.0, true)
    };

    if insufficient_memory {
        checks.push(ReadinessCheck {
            id: "memory_fit".to_string(),
            status: CheckStatus::Fail,
            message_en: format!(
                "Insufficient memory: estimated {estimated_memory_gb:.2} GB (weights {weights_memory_gb:.2} + KV {kv_cache_memory_gb:.2} + margin {runtime_margin_gb:.2} GB) exceeds available budget {available_budget_gb:.2} GB."
            ),
            message_th: format!(
                "หน่วยความจำไม่เพียงพอ: คาดว่าจะใช้ {estimated_memory_gb:.2} GB (น้ำหนัก {weights_memory_gb:.2} + KV {kv_cache_memory_gb:.2} + สำรองระบบ {runtime_margin_gb:.2} GB) เกินงบหน่วยความจำที่มี {available_budget_gb:.2} GB"
            ),
        });
    } else {
        let util_ratio = if available_budget_gb > 0.0 {
            estimated_memory_gb / available_budget_gb
        } else {
            1.0
        };
        if util_ratio >= 0.85 {
            has_warning = true;
            checks.push(ReadinessCheck {
                id: "memory_fit".to_string(),
                status: CheckStatus::Warn,
                message_en: format!(
                    "Tight memory headroom: {estimated_memory_gb:.2} GB / {available_budget_gb:.2} GB ({:.0}% utilization). Consider FP8/AWQ quantization or reducing max context.",
                    util_ratio * 100.0
                ),
                message_th: format!(
                    "พื้นที่หน่วยความจำเหลือค่อนข้างจำกัด: {estimated_memory_gb:.2} GB / {available_budget_gb:.2} GB (ใช้งาน {:.0}%) แนะนำให้ใช้ควอนไทซ์ FP8/AWQ หรือลดความยาวบริบทสูงสุด",
                    util_ratio * 100.0
                ),
            });
        } else {
            checks.push(ReadinessCheck {
                id: "memory_fit".to_string(),
                status: CheckStatus::Pass,
                message_en: format!(
                    "Memory fits comfortably: {estimated_memory_gb:.2} GB / {available_budget_gb:.2} GB ({:.0}% utilization).",
                    util_ratio * 100.0
                ),
                message_th: format!(
                    "หน่วยความจำเพียงพอ: {estimated_memory_gb:.2} GB / {available_budget_gb:.2} GB (ใช้งาน {:.0}%)",
                    util_ratio * 100.0
                ),
            });
        }
    }

    // Check FP32 / F64 unquantized dominance.
    let fp32_or_64_params: u64 = meta.dtype_param_breakdown.get("F32").copied().unwrap_or(0)
        + meta.dtype_param_breakdown.get("F64").copied().unwrap_or(0);
    if meta.total_parameters > 0 && fp32_or_64_params * 2 > meta.total_parameters {
        has_warning = true;
        checks.push(ReadinessCheck {
            id: "dtype_precision".to_string(),
            status: CheckStatus::Warn,
            message_en: "Majority of Safetensors weights are FP32/FP64; casting to BF16/FP16 or quantizing to FP8/AWQ will halve or quarter VRAM consumption.".to_string(),
            message_th: "น้ำหนักส่วนใหญ่ในไฟล์ Safetensors เป็น FP32/FP64 แนะนำให้แปลงเป็น BF16/FP16 หรือควอนไทซ์ FP8/AWQ เพื่อลดการใช้ VRAM ลง 2-4 เท่า".to_string(),
        });
    } else {
        let dtypes: Vec<&str> = meta.dtype_breakdown.keys().map(String::as_str).collect();
        checks.push(ReadinessCheck {
            id: "dtype_precision".to_string(),
            status: CheckStatus::Pass,
            message_en: format!("Tensor dtypes ({}) are serving-ready.", dtypes.join(", ")),
            message_th: format!("ชนิดข้อมูลเทนเซอร์ ({}) พร้อมสำหรับการเสิร์ฟโมเดล", dtypes.join(", ")),
        });
    }

    // Secret redaction hygiene check.
    if meta.redacted_secret_count > 0 {
        has_warning = true;
        checks.push(ReadinessCheck {
            id: "metadata_hygiene".to_string(),
            status: CheckStatus::Warn,
            message_en: format!(
                "Redacted {} secret-like token(s) in Safetensors __metadata__; scrub metadata before distributing weights.",
                meta.redacted_secret_count
            ),
            message_th: format!(
                "ตรวจพบและปกปิดข้อความคล้ายคีย์ลับจำนวน {} รายการใน __metadata__ ของ Safetensors ควรทำความสะอาดเมตาดาต้าก่อนแจกจ่ายไฟล์",
                meta.redacted_secret_count
            ),
        });
    }

    let verdict = if insufficient_memory {
        ReadinessVerdict::BlockedInsufficientMemory
    } else if has_warning {
        ReadinessVerdict::ReadyWithQuantWarning
    } else {
        ReadinessVerdict::Ready
    };

    let (summary_en, summary_th) = format_readiness_summaries(
        verdict,
        "Safetensors",
        estimated_memory_gb,
        available_budget_gb,
        recommended_engine,
    );

    DeploymentReadinessReport {
        verdict,
        estimated_memory_gb,
        weights_memory_gb,
        kv_cache_memory_gb,
        runtime_margin_gb,
        available_budget_gb,
        recommended_engine,
        checks,
        summary_en,
        summary_th,
    }
}

fn format_readiness_summaries(
    verdict: ReadinessVerdict,
    format_label: &str,
    estimated_gb: f64,
    available_gb: f64,
    engine: DeployEngine,
) -> (String, String) {
    let eng = engine.as_str();
    match verdict {
        ReadinessVerdict::Ready => (
            format!(
                "Ready to deploy {format_label} artifact on {eng}: estimated {estimated_gb:.2} GB within {available_gb:.2} GB budget."
            ),
            format!(
                "พร้อมดีพลอยไฟล์ {format_label} บนเอนจิน {eng}: คาดว่าจะใช้หน่วยความจำ {estimated_gb:.2} GB จากงบที่ใช้ได้ {available_gb:.2} GB"
            ),
        ),
        ReadinessVerdict::ReadyWithQuantWarning => (
            format!(
                "Ready with warning for {format_label} artifact on {eng}: estimated {estimated_gb:.2} GB within {available_gb:.2} GB budget; review quantization/headroom advisories."
            ),
            format!(
                "พร้อมดีพลอยแบบมีคำเตือนสำหรับไฟล์ {format_label} บนเอนจิน {eng}: คาดว่าจะใช้หน่วยความจำ {estimated_gb:.2} GB จากงบ {available_gb:.2} GB โปรดตรวจสอบคำแนะนำด้านการควอนไทซ์และหน่วยความจำ"
            ),
        ),
        ReadinessVerdict::BlockedInsufficientMemory => (
            format!(
                "Blocked: {format_label} artifact requires ~{estimated_gb:.2} GB but only {available_gb:.2} GB is available (recommended engine: {eng})."
            ),
            format!(
                "บล็อกการดีพลอย: ไฟล์ {format_label} ต้องใช้หน่วยความจำประมาณ {estimated_gb:.2} GB แต่มีพื้นที่ใช้ได้เพียง {available_gb:.2} GB (เอนจินแนะนำ: {eng})"
            ),
        ),
        ReadinessVerdict::BlockedCorruptArtifact => (
            format!("Blocked: {format_label} artifact is corrupt or invalid."),
            format!("บล็อกการดีพลอย: ไฟล์ {format_label} เสียหายหรือไม่ถูกต้อง"),
        ),
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::tempdir;

    fn write_gguf_string(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn build_minimal_gguf_v3(file_type: u32, ctx_len: u32) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&12u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&4u64.to_le_bytes()); // metadata_kv_count

        // 1. general.architecture = "llama"
        write_gguf_string(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_string(&mut buf, "llama");

        // 2. general.name = "panya-test-7b"
        write_gguf_string(&mut buf, "general.name");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_string(&mut buf, "panya-test-7b");

        // 3. general.file_type = file_type
        write_gguf_string(&mut buf, "general.file_type");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&file_type.to_le_bytes());

        // 4. llama.context_length = ctx_len
        write_gguf_string(&mut buf, "llama.context_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&ctx_len.to_le_bytes());

        // Append minimal dummy tensor payload bytes.
        buf.extend_from_slice(&[0u8; 64]);
        buf
    }

    #[test]
    fn unit_parse_valid_gguf_v3_and_fingerprint_determinism() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let raw = build_minimal_gguf_v3(15, 8192);
        fs::write(&path, &raw).unwrap();

        let m1 = inspect_gguf_file(&path).unwrap();
        let m2 = inspect_gguf_file(&path).unwrap();
        assert_eq!(m1, m2);
        assert_eq!(m1.version, 3);
        assert_eq!(m1.tensor_count, 12);
        assert_eq!(m1.metadata_kv_count, 4);
        assert_eq!(m1.architecture.as_deref(), Some("llama"));
        assert_eq!(m1.model_name.as_deref(), Some("panya-test-7b"));
        assert_eq!(m1.file_type, Some(15));
        assert_eq!(m1.quantization_hint.as_deref(), Some("Q4_K_M"));
        assert_eq!(m1.context_length, Some(8192));
        assert_eq!(m1.header_sha256.len(), 64);
    }

    #[test]
    fn unit_reject_corrupted_gguf_magic_and_dos_kv_count() {
        let dir = tempdir().unwrap();

        let bad_magic = dir.path().join("bad_magic.gguf");
        fs::write(&bad_magic, b"NOPE\x03\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00").unwrap();
        assert!(inspect_gguf_file(&bad_magic).is_err());

        let dos_kv = dir.path().join("dos_kv.gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&(MAX_GGUF_METADATA_KV + 1).to_le_bytes());
        fs::write(&dos_kv, &buf).unwrap();
        let err = inspect_gguf_file(&dos_kv).unwrap_err().to_string();
        assert!(err.contains("exceeds maximum safe limit"));
    }

    #[test]
    fn unit_safetensors_monotonic_and_oom_header_guard() {
        let dir = tempdir().unwrap();

        // Oversized header_len DoS (128 MiB declared in 16-byte file)
        let oom_path = dir.path().join("oom.safetensors");
        let mut f = File::create(&oom_path).unwrap();
        f.write_all(&(128u64 * 1024 * 1024).to_le_bytes()).unwrap();
        f.write_all(b"{}").unwrap();
        let err = inspect_safetensors_file(&oom_path).unwrap_err().to_string();
        assert!(err.contains("exceeds safe limit"));

        // Non-monotonic offsets [16, 8]
        let bad_off = dir.path().join("bad_offsets.safetensors");
        let header = r#"{"w":{"dtype":"F16","shape":[4],"data_offsets":[16,8]}}"#;
        let mut raw = Vec::new();
        raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
        raw.extend_from_slice(header.as_bytes());
        raw.extend_from_slice(&[0u8; 32]);
        fs::write(&bad_off, &raw).unwrap();
        let err = inspect_safetensors_file(&bad_off).unwrap_err().to_string();
        assert!(err.contains("non-monotonic"));
    }

    #[test]
    fn unit_gate_verdicts_and_bilingual_output() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("tiny_q4.gguf");
        fs::write(&path, build_minimal_gguf_v3(15, 8192)).unwrap();
        let meta = inspect_gguf_file(&path).unwrap();

        let report = evaluate_deployment_readiness(
            &ArtifactSummary::Gguf(meta),
            &HardwareBudget {
                total_ram_gb: 32.0,
                total_vram_gb: 16.0,
                cpu_cores: 8,
                target_context_len: 4096,
            },
        );
        assert_eq!(report.verdict, ReadinessVerdict::Ready);
        assert_eq!(report.recommended_engine, DeployEngine::LlamaCpp);
        assert!(report.summary_en.contains("Ready"));
        assert!(report.summary_th.contains("พร้อมดีพลอย"));
    }
}
