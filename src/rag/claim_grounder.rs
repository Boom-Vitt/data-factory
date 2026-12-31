//! Phase 65: Pure-Rust Fine-Grained Claim Decomposition & Span Grounding.
//!
//! Deterministically decomposes candidate answers (English and Thai) into atomic
//! [`AtomicClaim`] units with extracted numbers, file paths, and semver versions,
//! aligns each claim to exact UTF-8 byte and 1-based line [`SpanAnchor`] offsets
//! within scoped [`EvidenceChunk`] slices, flags fabricated or mismatched numbers,
//! versions, paths, and unverified claims via [`GroundingIssue`], redacts secrets
//! via [`crate::redact::redact_secrets`], and enforces fail-closed guest scope
//! isolation via [`crate::brain::tokens::narrow_scopes`].

use crate::brain::tokens::narrow_scopes;
use crate::rag::crosslingual::{extract_crosslingual_concept_tags, has_thai_script};
use crate::rag::tokenizer::{char_ngrams, is_stopword, stem_english_token, tokenize};
use crate::redact::redact_secrets;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};

/// Minimum non-whitespace characters required to retain a split atomic claim.
const MIN_CLAIM_NON_WS_CHARS: usize = 4;

/// Default maximum claims processed per answer.
pub const DEFAULT_MAX_CLAIMS: usize = 200;

/// Default maximum evidence chunks scanned per grounding pass.
pub const DEFAULT_MAX_CHUNKS: usize = 128;

/// Default minimum overlap score required to attach a [`SpanAnchor`].
pub const DEFAULT_MIN_ANCHOR_OVERLAP: f64 = 0.20;

/// Default minimum overlap score required to consider a claim lexically grounded.
pub const DEFAULT_MIN_GROUNDED_OVERLAP: f64 = 0.35;

/// Common abbreviations that must not trigger English sentence splits.
const ABBREVIATIONS: &[&str] = &[
    "e.g.", "i.e.", "etc.", "vs.", "dr.", "mr.", "mrs.", "ms.", "prof.", "inc.", "ltd.", "jr.",
    "sr.", "st.", "no.", "fig.", "eq.", "al.", "u.s.", "u.k.", "approx.", "min.", "max.", "dept.",
    "ref.", "vol.", "ch.", "sec.",
];

/// Thai sentence-level transition markers that split multi-clause sentences when
/// preceded by whitespace and both sides carry substantial clause text.
const THAI_CLAUSE_TRANSITIONS: &[&str] = &[
    "นอกจากนี้",
    "อย่างไรก็ตาม",
    "ทั้งนี้",
    "ต่อมา",
    "ในทางกลับกัน",
];

/// Known code, config, and documentation file extensions recognized for path extraction
/// (explicitly excluding common web TLDs such as `.com`, `.org`, `.net`, `.io`, `.th`, `.ai`).
const KNOWN_FILE_EXTENSIONS: &[&str] = &[
    "rs", "toml", "json", "jsonl", "yaml", "yml", "md", "txt", "sql", "sh", "bash", "zsh", "env",
    "conf", "cfg", "ini", "log", "lock", "csv", "tsv", "xml", "html", "htm", "css", "scss",
    "proto", "wasm", "bin", "db", "sqlite", "sqlite3", "pem", "crt", "cer", "key", "service",
    "socket", "timer", "dockerfile", "makefile", "cmake", "gradle", "go", "c", "h", "cc", "cpp",
    "hpp", "java", "kt", "swift", "rb", "php", "ts", "tsx", "jsx", "js", "mjs", "cjs", "py",
    "parquet", "arrow", "avro", "gguf", "safetensors",
];

/// Keywords immediately preceding a 2-part version number (e.g. `version 2.4`, `เวอร์ชัน 1.8`).
const VERSION_LEAD_KEYWORDS: &[&str] = &[
    "version",
    "ver",
    "release",
    "rel",
    "postgres",
    "postgresql",
    "mysql",
    "mariadb",
    "redis",
    "sqlite",
    "rust",
    "rustc",
    "cargo",
    "python",
    "node",
    "nodejs",
    "golang",
    "go",
    "docker",
    "kubernetes",
    "k8s",
    "nginx",
    "ubuntu",
    "debian",
    "linux",
    "cuda",
    "vllm",
    "ollama",
    "llama",
    "panyaforge",
    "เวอร์ชัน",
    "เวอร์ชั่น",
    "รุ่น",
];

/// An evidence chunk against which atomic claims are aligned and grounded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceChunk {
    pub chunk_id: String,
    pub doc_id: String,
    pub text: String,
    #[serde(default)]
    pub scope: String,
}

/// An atomic factual claim decomposed from a candidate answer (EN and/or TH).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtomicClaim {
    /// Deterministic sequential identifier (`claim-001`, `claim-002`, ...).
    pub claim_id: String,
    /// Secret-redacted atomic claim text.
    pub text: String,
    /// Deterministically sorted, deduplicated numeric facts (ports, timeouts, percentages, sizes).
    pub extracted_numbers: Vec<String>,
    /// Deterministically sorted, deduplicated file paths referenced by the claim.
    pub extracted_paths: Vec<String>,
    /// Deterministically sorted, deduplicated canonical version strings (e.g. `1.2.3`, `0.6.1`).
    pub extracted_versions: Vec<String>,
}

/// Exact UTF-8 byte-offset and 1-based line-number span inside an [`EvidenceChunk`]
/// that best supports an [`AtomicClaim`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpanAnchor {
    pub chunk_id: String,
    pub doc_id: String,
    /// UTF-8 char-boundary-aligned inclusive byte start offset in `EvidenceChunk::text`.
    pub byte_start: usize,
    /// UTF-8 char-boundary-aligned exclusive byte end offset in `EvidenceChunk::text`.
    pub byte_end: usize,
    /// 1-based inclusive starting line number in `EvidenceChunk::text`.
    pub line_start: usize,
    /// 1-based inclusive ending line number in `EvidenceChunk::text`.
    pub line_end: usize,
    /// Deterministic overlap score in `0.0..=1.0`.
    pub overlap_score: f64,
}

/// Explicit grounding issue detected for an atomic claim.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GroundingIssue {
    UnsupportedNumber {
        claim_id: String,
        value: String,
        expected_candidates: Vec<String>,
        detail_en: String,
        detail_th: String,
    },
    MismatchedVersion {
        claim_id: String,
        claimed_version: String,
        evidence_versions: Vec<String>,
        detail_en: String,
        detail_th: String,
    },
    UnsupportedPath {
        claim_id: String,
        path: String,
        detail_en: String,
        detail_th: String,
    },
    UnverifiedClaim {
        claim_id: String,
        reason_en: String,
        reason_th: String,
    },
}

/// Per-claim grounding evaluation result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClaimGrounding {
    pub claim: AtomicClaim,
    pub grounded: bool,
    pub anchor: Option<SpanAnchor>,
    pub issues: Vec<GroundingIssue>,
}

/// Configuration for fine-grained claim decomposition and span grounding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundingConfig {
    pub min_anchor_overlap: f64,
    pub min_grounded_overlap: f64,
    pub max_claims: usize,
    pub max_chunks: usize,
}

impl Default for GroundingConfig {
    fn default() -> Self {
        Self {
            min_anchor_overlap: DEFAULT_MIN_ANCHOR_OVERLAP,
            min_grounded_overlap: DEFAULT_MIN_GROUNDED_OVERLAP,
            max_claims: DEFAULT_MAX_CLAIMS,
            max_chunks: DEFAULT_MAX_CHUNKS,
        }
    }
}

impl GroundingConfig {
    fn sanitized(&self) -> Self {
        let min_anchor = if self.min_anchor_overlap.is_finite() {
            self.min_anchor_overlap.clamp(0.0, 1.0)
        } else {
            DEFAULT_MIN_ANCHOR_OVERLAP
        };
        let min_grounded = if self.min_grounded_overlap.is_finite() {
            self.min_grounded_overlap.clamp(min_anchor, 1.0)
        } else {
            DEFAULT_MIN_GROUNDED_OVERLAP.max(min_anchor)
        };
        Self {
            min_anchor_overlap: min_anchor,
            min_grounded_overlap: min_grounded,
            max_claims: self.max_claims.clamp(1, 1_000),
            max_chunks: self.max_chunks.clamp(1, 1_024),
        }
    }
}

/// Deterministic grounding scorecard emitted by Phase 65.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundingScorecard {
    /// Ratio of supported claims to total claims in `0.0..=1.0` (`0.0` when `total_claims == 0`).
    pub grounded_ratio: f64,
    pub total_claims: usize,
    pub supported_claims: usize,
    pub unsupported_claims: usize,
    pub claim_results: Vec<ClaimGrounding>,
    pub issues: Vec<GroundingIssue>,
    pub summary_en: String,
    pub summary_th: String,
    pub redacted_secret_count: usize,
}

// ============================================================================
// Public Entrypoints
// ============================================================================

/// Decomposes a candidate answer (EN and/or TH) into deterministic [`AtomicClaim`]
/// units with secret redaction and extracted numbers, paths, and versions.
pub fn decompose_atomic_claims(answer: &str) -> Vec<AtomicClaim> {
    let (redacted, _) = redact_secrets(answer);
    decompose_redacted_claims(&redacted, DEFAULT_MAX_CLAIMS)
}

/// Extracts deterministically sorted, deduplicated file paths from `text`.
pub fn extract_paths(text: &str) -> Vec<String> {
    let (redacted, _) = redact_secrets(text);
    extract_paths_with_ranges(&redacted).0
}

/// Extracts deterministically sorted, deduplicated canonical version strings from `text`.
pub fn extract_versions(text: &str) -> Vec<String> {
    let (redacted, _) = redact_secrets(text);
    let (_, path_ranges) = extract_paths_with_ranges(&redacted);
    extract_versions_with_ranges(&redacted, &path_ranges).0
}

/// Extracts deterministically sorted, deduplicated numeric facts (ports, timeouts,
/// percentages, sizes, integers/decimals) from `text`, excluding paths, versions,
/// and inline citation markers (`[1]`).
pub fn extract_numbers(text: &str) -> Vec<String> {
    let (redacted, _) = redact_secrets(text);
    let (_, path_ranges) = extract_paths_with_ranges(&redacted);
    let (_, version_ranges) = extract_versions_with_ranges(&redacted, &path_ranges);
    extract_numbers_excluding(&redacted, &path_ranges, &version_ranges)
}

/// Finds the best supporting [`SpanAnchor`] for a single [`AtomicClaim`] across
/// the provided [`EvidenceChunk`] slice using default thresholds.
pub fn find_best_span_anchor(claim: &AtomicClaim, chunks: &[EvidenceChunk]) -> Option<SpanAnchor> {
    let cfg = GroundingConfig::default();
    let prepared: Vec<PreparedChunk<'_>> = chunks
        .iter()
        .take(cfg.max_chunks)
        .map(PreparedChunk::new)
        .collect();
    let prepared_claim = PreparedClaim::new(claim);
    best_anchor_across_prepared(&prepared_claim, &prepared, cfg.min_anchor_overlap)
        .map(|(anchor, _)| anchor)
}

/// Runs deterministic Phase 65 claim decomposition, span grounding, and fact
/// verification over `answer` against `chunks` using default configuration.
pub fn ground_answer(answer: &str, chunks: &[EvidenceChunk]) -> GroundingScorecard {
    ground_answer_with_config(answer, chunks, &GroundingConfig::default())
}

/// Runs deterministic Phase 65 claim grounding using custom [`GroundingConfig`].
pub fn ground_answer_with_config(
    answer: &str,
    chunks: &[EvidenceChunk],
    config: &GroundingConfig,
) -> GroundingScorecard {
    let cfg = config.sanitized();
    let (redacted_answer, answer_secret_count) = redact_secrets(answer);
    let claims = decompose_redacted_claims(&redacted_answer, cfg.max_claims);

    if claims.is_empty() {
        return GroundingScorecard {
            grounded_ratio: 0.0,
            total_claims: 0,
            supported_claims: 0,
            unsupported_claims: 0,
            claim_results: Vec::new(),
            issues: Vec::new(),
            summary_en: "No verifiable atomic claims extracted from candidate answer.".to_string(),
            summary_th: "ไม่พบข้อความอ้างอิงระดับอะตอมที่ตรวจสอบได้จากคำตอบผู้สมัคร".to_string(),
            redacted_secret_count: answer_secret_count,
        };
    }

    // Sort chunks deterministically by (chunk_id, doc_id, scope) without mutating caller order
    // so identical sets of chunks always produce bit-identical scorecards.
    let mut chunk_refs: Vec<&EvidenceChunk> = chunks.iter().take(cfg.max_chunks).collect();
    chunk_refs.sort_by(|a, b| {
        a.chunk_id
            .cmp(&b.chunk_id)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
            .then_with(|| a.scope.cmp(&b.scope))
    });

    let prepared_chunks: Vec<PreparedChunk<'_>> =
        chunk_refs.into_iter().map(PreparedChunk::new).collect();

    let mut claim_results = Vec::with_capacity(claims.len());
    let mut all_issues = Vec::new();
    let mut supported_claims = 0usize;
    let mut unsupported_claims = 0usize;
    let mut total_redacted_secrets = answer_secret_count;

    for chunk in &prepared_chunks {
        total_redacted_secrets += chunk.redacted_secret_count;
    }

    for claim in claims {
        let prepared_claim = PreparedClaim::new(&claim);
        let scored_chunks = score_chunks_for_claim(&prepared_claim, &prepared_chunks);
        let best_match = scored_chunks.first().cloned();

        let anchor = best_match
            .as_ref()
            .filter(|m| m.anchor.overlap_score >= cfg.min_anchor_overlap)
            .map(|m| m.anchor.clone());

        // Build supporting chunk pool: the best anchored chunk plus any other chunk
        // with strong topical overlap close to the top chunk.
        let supporting_pool: Vec<&PreparedChunk<'_>> = if let Some(top) = best_match.as_ref() {
            if top.anchor.overlap_score >= cfg.min_anchor_overlap {
                let cutoff = (top.anchor.overlap_score - 0.15).max(cfg.min_grounded_overlap);
                scored_chunks
                    .iter()
                    .filter(|m| {
                        m.chunk_idx == top.chunk_idx || m.anchor.overlap_score >= cutoff
                    })
                    .map(|m| &prepared_chunks[m.chunk_idx])
                    .collect()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let mut claim_issues = Vec::new();

        // 1. Check semver / version consistency.
        for claimed_ver in &claim.extracted_versions {
            if !pool_supports_version(&supporting_pool, claimed_ver) {
                let evidence_versions = collect_pool_versions(&supporting_pool);
                let detail_en = if evidence_versions.is_empty() {
                    format!(
                        "Claim {} cites version '{}' which is not present in supporting evidence.",
                        claim.claim_id, claimed_ver
                    )
                } else {
                    format!(
                        "Claim {} cites version '{}' which mismatches evidence version(s): {}.",
                        claim.claim_id,
                        claimed_ver,
                        evidence_versions.join(", ")
                    )
                };
                let detail_th = if evidence_versions.is_empty() {
                    format!(
                        "ข้อกล่าวอ้าง {} ระบุเวอร์ชัน '{}' ซึ่งไม่พบในหลักฐานอ้างอิง",
                        claim.claim_id, claimed_ver
                    )
                } else {
                    format!(
                        "ข้อกล่าวอ้าง {} ระบุเวอร์ชัน '{}' ไม่ตรงกับเวอร์ชันในหลักฐาน ({})",
                        claim.claim_id,
                        claimed_ver,
                        evidence_versions.join(", ")
                    )
                };
                claim_issues.push(GroundingIssue::MismatchedVersion {
                    claim_id: claim.claim_id.clone(),
                    claimed_version: claimed_ver.clone(),
                    evidence_versions,
                    detail_en,
                    detail_th,
                });
            }
        }

        // 2. Check file path support.
        for claimed_path in &claim.extracted_paths {
            if !pool_supports_path(&supporting_pool, claimed_path) {
                let detail_en = format!(
                    "Claim {} references file path '{}' not found in supporting evidence.",
                    claim.claim_id, claimed_path
                );
                let detail_th = format!(
                    "ข้อกล่าวอ้าง {} อ้างถึงพาธไฟล์ '{}' ซึ่งไม่พบในหลักฐานอ้างอิง",
                    claim.claim_id, claimed_path
                );
                claim_issues.push(GroundingIssue::UnsupportedPath {
                    claim_id: claim.claim_id.clone(),
                    path: claimed_path.clone(),
                    detail_en,
                    detail_th,
                });
            }
        }

        // 3. Check numeric values (ports, timeouts, percentages, sizes).
        for claimed_num in &claim.extracted_numbers {
            if !pool_supports_number(&supporting_pool, claimed_num) {
                let expected_candidates = collect_pool_numbers(&supporting_pool);
                let detail_en = if expected_candidates.is_empty() {
                    format!(
                        "Claim {} states numeric value '{}' without support in evidence.",
                        claim.claim_id, claimed_num
                    )
                } else {
                    format!(
                        "Claim {} states numeric value '{}' not found in supporting evidence (evidence numbers: {}).",
                        claim.claim_id,
                        claimed_num,
                        expected_candidates.join(", ")
                    )
                };
                let detail_th = if expected_candidates.is_empty() {
                    format!(
                        "ข้อกล่าวอ้าง {} ระบุค่าตัวเลข '{}' โดยไม่มีหลักฐานรองรับ",
                        claim.claim_id, claimed_num
                    )
                } else {
                    format!(
                        "ข้อกล่าวอ้าง {} ระบุค่าตัวเลข '{}' ไม่ตรงกับตัวเลขในหลักฐาน ({})",
                        claim.claim_id,
                        claimed_num,
                        expected_candidates.join(", ")
                    )
                };
                claim_issues.push(GroundingIssue::UnsupportedNumber {
                    claim_id: claim.claim_id.clone(),
                    value: claimed_num.clone(),
                    expected_candidates,
                    detail_en,
                    detail_th,
                });
            }
        }

        // 4. Check overall lexical/span grounding threshold.
        let meets_overlap = anchor
            .as_ref()
            .is_some_and(|a| a.overlap_score >= cfg.min_grounded_overlap);
        if !meets_overlap {
            let best_score = best_match
                .as_ref()
                .map_or(0.0, |m| m.anchor.overlap_score);
            let reason_en = if prepared_chunks.is_empty() {
                format!(
                    "Claim {} cannot be verified because no accessible evidence chunks were provided.",
                    claim.claim_id
                )
            } else {
                format!(
                    "Claim {} has insufficient evidence overlap ({:.2} < {:.2}).",
                    claim.claim_id, best_score, cfg.min_grounded_overlap
                )
            };
            let reason_th = if prepared_chunks.is_empty() {
                format!(
                    "ไม่สามารถตรวจสอบข้อกล่าวอ้าง {} ได้เนื่องจากไม่มีชิ้นส่วนหลักฐานที่เข้าถึงได้",
                    claim.claim_id
                )
            } else {
                format!(
                    "ข้อกล่าวอ้าง {} มีคะแนนความสอดคล้องกับหลักฐานต่ำเกินไป ({:.2} < {:.2})",
                    claim.claim_id, best_score, cfg.min_grounded_overlap
                )
            };
            claim_issues.push(GroundingIssue::UnverifiedClaim {
                claim_id: claim.claim_id.clone(),
                reason_en,
                reason_th,
            });
        }

        let grounded = meets_overlap && claim_issues.is_empty();
        if grounded {
            supported_claims += 1;
        } else {
            unsupported_claims += 1;
        }

        all_issues.extend(claim_issues.iter().cloned());
        claim_results.push(ClaimGrounding {
            claim,
            grounded,
            anchor,
            issues: claim_issues,
        });
    }

    let total_claims = claim_results.len();
    let grounded_ratio = if total_claims == 0 {
        0.0
    } else {
        round4((supported_claims as f64 / total_claims as f64).clamp(0.0, 1.0))
    };

    let (summary_en, summary_th) = build_bilingual_summary(
        total_claims,
        supported_claims,
        unsupported_claims,
        grounded_ratio,
        &all_issues,
    );

    GroundingScorecard {
        grounded_ratio,
        total_claims,
        supported_claims,
        unsupported_claims,
        claim_results,
        issues: all_issues,
        summary_en,
        summary_th,
        redacted_secret_count: total_redacted_secrets,
    }
}

/// Fail-closed scoped variant of [`ground_answer_with_config`].
///
/// - Rejects NUL bytes in `answer`.
/// - Enforces namespace allowlist narrowing via [`narrow_scopes`].
/// - Filters `chunks` strictly to scopes permitted by the narrowed allowlist
///   before decomposing and grounding claims.
pub fn ground_answer_scoped(
    answer: &str,
    chunks: &[EvidenceChunk],
    requested_scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
    config: Option<&GroundingConfig>,
) -> Result<GroundingScorecard> {
    if answer.contains('\0') {
        bail!("candidate answer must not contain NUL bytes");
    }
    let effective_scopes = narrow_scopes(requested_scope, allowed_scopes)?;
    let filtered_chunks: Vec<EvidenceChunk> = chunks
        .iter()
        .filter(|chunk| scope_allows(effective_scopes.as_deref(), &chunk.scope))
        .cloned()
        .collect();
    let cfg = config.cloned().unwrap_or_default();
    Ok(ground_answer_with_config(answer, &filtered_chunks, &cfg))
}

// ============================================================================
// Scope Guard Helper
// ============================================================================

fn scope_allows(allowed_scopes: Option<&[String]>, chunk_scope: &str) -> bool {
    let Some(scopes) = allowed_scopes else {
        return true;
    };
    if scopes.is_empty() {
        return false;
    }
    let trimmed = chunk_scope.trim();
    if trimmed.is_empty() {
        return false;
    }
    scopes
        .iter()
        .any(|allowed| allowed.eq_ignore_ascii_case(trimmed))
}

// ============================================================================
// Atomic Claim Decomposition (EN + TH)
// ============================================================================

fn decompose_redacted_claims(redacted_answer: &str, max_claims: usize) -> Vec<AtomicClaim> {
    let raw_claims = split_bilingual_claims(redacted_answer, max_claims);
    raw_claims
        .into_iter()
        .enumerate()
        .map(|(idx, text)| {
            let (extracted_paths, path_ranges) = extract_paths_with_ranges(&text);
            let (extracted_versions, version_ranges) =
                extract_versions_with_ranges(&text, &path_ranges);
            let extracted_numbers =
                extract_numbers_excluding(&text, &path_ranges, &version_ranges);
            AtomicClaim {
                claim_id: format!("claim-{:03}", idx + 1),
                text,
                extracted_numbers,
                extracted_paths,
                extracted_versions,
            }
        })
        .collect()
}

fn split_bilingual_claims(text: &str, max_claims: usize) -> Vec<String> {
    if max_claims == 0 {
        return Vec::new();
    }
    let mut claims = Vec::new();
    let mut in_fenced_code = false;

    for raw_line in text.lines() {
        if claims.len() >= max_claims {
            break;
        }
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fenced_code = !in_fenced_code;
            continue;
        }
        if trimmed.is_empty() || is_horizontal_rule(trimmed) {
            continue;
        }
        if in_fenced_code {
            push_if_nontrivial(&mut claims, trimmed);
            continue;
        }
        let cleaned = strip_markdown_line_prefix(trimmed);
        if cleaned.is_empty() {
            continue;
        }
        split_line_bilingual(cleaned, &mut claims, max_claims);
    }

    claims
}

fn is_horizontal_rule(line: &str) -> bool {
    let mut count = 0usize;
    let mut rule_ch = None;
    for ch in line.chars() {
        if ch.is_whitespace() {
            continue;
        }
        if matches!(ch, '-' | '*' | '_' | '=') {
            match rule_ch {
                None => rule_ch = Some(ch),
                Some(prev) if prev != ch => return false,
                _ => {}
            }
            count += 1;
        } else {
            return false;
        }
    }
    count >= 3
}

fn strip_markdown_line_prefix(line: &str) -> &str {
    let mut s = line.trim();
    while let Some(rest) = s.strip_prefix('>') {
        s = rest.trim_start();
    }
    let hash_count = s.bytes().take_while(|&b| b == b'#').count();
    if hash_count > 0 && hash_count <= 6 {
        if let Some(rest) = s[hash_count..].strip_prefix(' ') {
            s = rest.trim_start();
        }
    }
    for prefix in ["- [ ] ", "- [x] ", "- [X] ", "- ", "* ", "+ ", "• ", "▪ "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            return rest.trim();
        }
    }
    let digit_len = s.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digit_len > 0 && digit_len <= 4 {
        let after_digits = &s[digit_len..];
        if let Some(rest) = after_digits
            .strip_prefix(". ")
            .or_else(|| after_digits.strip_prefix(") "))
        {
            return rest.trim();
        }
    }
    s
}

fn split_line_bilingual(line: &str, out: &mut Vec<String>, max_claims: usize) {
    if out.len() >= max_claims {
        return;
    }

    let mut start_byte = 0usize;
    let mut in_backtick = false;
    let mut left_has_thai = false;
    let mut prev_ch: Option<char> = None;
    let mut byte_idx = 0usize;

    while byte_idx < line.len() {
        let Some(ch) = line[byte_idx..].chars().next() else {
            break;
        };
        let next_byte = byte_idx + ch.len_utf8();
        let next_ch = line[next_byte..].chars().next();

        if is_thai_char(ch) {
            left_has_thai = true;
        }

        if ch == '`' {
            in_backtick = !in_backtick;
            prev_ch = Some(ch);
            byte_idx = next_byte;
            continue;
        }
        if in_backtick {
            prev_ch = Some(ch);
            byte_idx = next_byte;
            continue;
        }

        // Fullwidth CJK/Thai terminators.
        if matches!(ch, '。' | '！' | '？') {
            push_if_nontrivial(out, &line[start_byte..next_byte]);
            if out.len() >= max_claims {
                return;
            }
            start_byte = next_byte;
            left_has_thai = false;
            prev_ch = Some(ch);
            byte_idx = next_byte;
            continue;
        }

        // Semicolon boundary outside backticks.
        if ch == ';' && next_ch.is_some_and(char::is_whitespace) {
            push_if_nontrivial(out, &line[start_byte..byte_idx]);
            if out.len() >= max_claims {
                return;
            }
            start_byte = next_byte;
            left_has_thai = false;
            prev_ch = Some(ch);
            byte_idx = next_byte;
            continue;
        }

        // Thai whitespace clause boundaries:
        // 1) Two or more spaces separating Thai-containing clauses.
        // 2) Single space immediately before an explicit Thai sentence transition marker.
        if ch == ' ' {
            if next_ch == Some(' ') {
                let left = &line[start_byte..byte_idx];
                let mut j_byte = next_byte;
                while line.as_bytes().get(j_byte) == Some(&b' ') {
                    j_byte += 1;
                }
                if j_byte < line.len() {
                    let right = &line[j_byte..];
                    if (left_has_thai || contains_thai_prefix(right, 256))
                        && has_min_non_ws_chars(left, MIN_CLAIM_NON_WS_CHARS)
                        && has_min_non_ws_chars(right, MIN_CLAIM_NON_WS_CHARS)
                    {
                        push_if_nontrivial(out, left);
                        if out.len() >= max_claims {
                            return;
                        }
                        start_byte = j_byte;
                        left_has_thai = false;
                        prev_ch = Some(' ');
                        byte_idx = j_byte;
                        continue;
                    }
                }
                prev_ch = Some(' ');
                byte_idx = j_byte;
                continue;
            }

            let right = &line[next_byte..];
            let left = &line[start_byte..byte_idx];
            if (left_has_thai || contains_thai_prefix(right, 64))
                && starts_with_thai_transition(right)
                && has_min_non_ws_chars(left, 8)
                && has_min_non_ws_chars(right, 8)
            {
                push_if_nontrivial(out, left);
                if out.len() >= max_claims {
                    return;
                }
                start_byte = next_byte;
                left_has_thai = false;
                prev_ch = Some(' ');
                byte_idx = next_byte;
                continue;
            }
        }

        // Standard English sentence boundary: `. `, `! `, `? `.
        if matches!(ch, '.' | '!' | '?') {
            let next_is_ws = next_ch.is_some_and(char::is_whitespace);
            let is_decimal_or_version = ch == '.'
                && prev_ch.is_some_and(|c| c.is_ascii_digit())
                && next_ch.is_some_and(|c| c.is_ascii_digit());

            if next_is_ws && !is_decimal_or_version {
                let candidate = &line[start_byte..next_byte];
                if ch != '.' || !ends_with_abbreviation(candidate) {
                    push_if_nontrivial(out, candidate);
                    if out.len() >= max_claims {
                        return;
                    }
                    start_byte = next_byte;
                    left_has_thai = false;
                    prev_ch = Some(ch);
                    byte_idx = next_byte;
                    continue;
                }
            }
        }

        prev_ch = Some(ch);
        byte_idx = next_byte;
    }

    if out.len() < max_claims && start_byte < line.len() {
        push_if_nontrivial(out, &line[start_byte..]);
    }
}

fn starts_with_thai_transition(s: &str) -> bool {
    THAI_CLAUSE_TRANSITIONS
        .iter()
        .any(|marker| s.starts_with(marker))
}

fn ends_with_abbreviation(segment: &str) -> bool {
    let trimmed = segment.trim_end();
    if !trimmed.ends_with('.') {
        return false;
    }
    let last_token = trimmed
        .rsplit(|c: char| c.is_whitespace())
        .next()
        .unwrap_or("")
        .trim_start_matches(['(', '[', '"', '\'', '{']);
    if last_token.is_empty() {
        return false;
    }
    let lower = last_token.to_ascii_lowercase();
    if ABBREVIATIONS.contains(&lower.as_str()) {
        return true;
    }
    let bytes = lower.as_bytes();
    if bytes.len() == 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b'.' {
        return true;
    }
    if bytes.len() <= 6
        && bytes.iter().filter(|&&b| b == b'.').count() >= 2
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphabetic() || b == b'.')
    {
        return true;
    }
    false
}

fn push_if_nontrivial(out: &mut Vec<String>, segment: &str) {
    let trimmed = segment.trim();
    if has_min_non_ws_chars(trimmed, MIN_CLAIM_NON_WS_CHARS) {
        out.push(trimmed.to_string());
    }
}

#[inline]
fn has_min_non_ws_chars(s: &str, min: usize) -> bool {
    s.chars().filter(|c| !c.is_whitespace()).take(min).count() == min
}

#[inline]
fn contains_thai_prefix(s: &str, max_chars: usize) -> bool {
    s.chars().take(max_chars).any(is_thai_char)
}

#[inline]
fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

// ============================================================================
// Fact Extractors: File Paths, Semver Versions, and Numbers
// ============================================================================

/// Token span `(byte_start, byte_end, slice)` split on whitespace/brackets and
/// Thai <-> ASCII transitions so Thai-adjacent paths/versions/numbers are isolated cleanly.
fn scan_candidate_tokens(text: &str) -> Vec<(usize, usize, &str)> {
    let mut tokens = Vec::new();
    let mut start: Option<usize> = None;

    for (idx, ch) in text.char_indices() {
        let is_delim = ch.is_whitespace()
            || matches!(
                ch,
                '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '`' | '<' | '>' | '|' | ';'
            );
        if is_delim {
            if let Some(s) = start.take() {
                push_script_split_tokens(text, s, idx, &mut tokens);
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        push_script_split_tokens(text, s, text.len(), &mut tokens);
    }
    tokens
}

fn push_script_split_tokens<'a>(
    full: &'a str,
    seg_start: usize,
    seg_end: usize,
    out: &mut Vec<(usize, usize, &'a str)>,
) {
    let seg = &full[seg_start..seg_end];
    if seg.is_ascii() {
        out.push((seg_start, seg_end, seg));
        return;
    }

    let mut cur_start = 0usize;
    let mut prev_thai: Option<bool> = None;
    for (rel_idx, ch) in seg.char_indices() {
        let curr_thai = is_thai_char(ch);
        let is_ascii_content =
            ch.is_ascii_alphanumeric() || matches!(ch, '/' | '.' | '~' | ':' | '%' | '$' | '-');
        if let Some(was_thai) = prev_thai {
            if (was_thai && !curr_thai && is_ascii_content) || (!was_thai && curr_thai) {
                if rel_idx > cur_start {
                    let abs_s = seg_start + cur_start;
                    let abs_e = seg_start + rel_idx;
                    out.push((abs_s, abs_e, &full[abs_s..abs_e]));
                }
                cur_start = rel_idx;
            }
        }
        if curr_thai || is_ascii_content {
            prev_thai = Some(curr_thai);
        }
    }
    if cur_start < seg.len() {
        let abs_s = seg_start + cur_start;
        out.push((abs_s, seg_end, &full[abs_s..seg_end]));
    }
}

fn trim_token_punct(tok: &str, byte_start: usize) -> (usize, usize, &str) {
    let mut s = tok;
    let mut start = byte_start;

    while let Some(ch) = s.chars().next() {
        if matches!(ch, ',' | ';' | ':' | '!' | '?' | '"' | '\'' | '`') {
            start += ch.len_utf8();
            s = &s[ch.len_utf8()..];
        } else {
            break;
        }
    }
    while let Some(ch) = s.chars().next_back() {
        if matches!(ch, '.' | ',' | ';' | ':' | '!' | '?' | '"' | '\'' | '`') {
            s = &s[..s.len() - ch.len_utf8()];
        } else {
            break;
        }
    }
    (start, start + s.len(), s)
}

fn range_overlaps(start: usize, end: usize, ranges: &[(usize, usize)]) -> bool {
    ranges.iter().any(|&(rs, re)| start < re && end > rs)
}

fn strip_path_line_col_suffix(s: &str) -> &str {
    // Strip trailing `:123` or `:123:45` from `src/rag/mod.rs:42:10`
    let mut cur = s;
    for _ in 0..2 {
        if let Some((lhs, rhs)) = cur.rsplit_once(':') {
            if !lhs.is_empty()
                && !rhs.is_empty()
                && rhs.len() <= 6
                && rhs.bytes().all(|b| b.is_ascii_digit())
            {
                // Preserve Windows drive letter `C:` if lhs is single letter
                if lhs.len() == 1 && lhs.bytes().all(|b| b.is_ascii_alphabetic()) {
                    break;
                }
                cur = lhs;
                continue;
            }
        }
        break;
    }
    cur
}

fn is_known_file_extension(ext: &str) -> bool {
    let lower = ext.to_ascii_lowercase();
    KNOWN_FILE_EXTENSIONS.contains(&lower.as_str())
}

fn is_valid_path_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg.len() <= 128
        && seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+'))
}

fn looks_like_file_path(raw: &str) -> Option<String> {
    if raw.len() < 3 || raw.len() > 256 || !raw.is_ascii() {
        return None;
    }
    if raw.contains("://") || raw.contains('@') {
        return None;
    }

    let candidate = strip_path_line_col_suffix(raw);
    if candidate.len() < 3 {
        return None;
    }

    let normalized_slash = candidate.replace('\\', "/");

    if normalized_slash.contains('/') {
        let explicit_root = normalized_slash.starts_with('/')
            || normalized_slash.starts_with("./")
            || normalized_slash.starts_with("../")
            || normalized_slash.starts_with("~/")
            || (candidate.len() >= 3
                && candidate.as_bytes()[0].is_ascii_alphabetic()
                && candidate.as_bytes()[1] == b':'
                && matches!(candidate.as_bytes()[2], b'/' | b'\\'));

        let trimmed_path = normalized_slash
            .trim_start_matches("./")
            .trim_start_matches("../")
            .trim_start_matches("~/")
            .trim_start_matches('/');
        let segments: Vec<&str> = trimmed_path.split('/').filter(|s| !s.is_empty()).collect();
        if segments.is_empty() {
            return None;
        }
        if !segments.iter().all(|seg| {
            is_valid_path_segment(seg)
                || (seg.len() == 2
                    && seg.as_bytes()[0].is_ascii_alphabetic()
                    && seg.as_bytes()[1] == b':')
        }) {
            return None;
        }

        // Reject dates like `2026/12/31` or numeric ratios like `10/20/30`.
        if segments
            .iter()
            .all(|seg| seg.bytes().all(|b| b.is_ascii_digit()))
        {
            return None;
        }

        let last = *segments.last()?;
        let has_known_ext = last
            .rsplit_once('.')
            .is_some_and(|(stem, ext)| !stem.is_empty() && is_known_file_extension(ext));

        // Accept if explicit root (`/etc/hosts`, `./Cargo.toml`), or known file extension
        // (`src/rag/mod.rs`), or >= 3 path segments (`var/lib/panyaforge`).
        if explicit_root || has_known_ext || segments.len() >= 3 {
            // Avoid matching trivial prose slashes like `a/b` even if prefixed.
            if !explicit_root && !has_known_ext && segments.len() < 3 {
                return None;
            }
            return Some(normalized_slash);
        }
        return None;
    }

    // Standalone filename without `/` (e.g. `Cargo.toml`, `settings.yaml`, `main.rs`).
    if let Some((stem, ext)) = candidate.rsplit_once('.') {
        if !stem.is_empty()
            && stem
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
            && stem
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
            && is_known_file_extension(ext)
        {
            return Some(candidate.to_string());
        }
    }

    None
}

fn extract_paths_with_ranges(text: &str) -> (Vec<String>, Vec<(usize, usize)>) {
    let mut set = BTreeSet::new();
    let mut ranges = Vec::new();

    for (raw_s, _raw_e, raw_tok) in scan_candidate_tokens(text) {
        let (s, e, tok) = trim_token_punct(raw_tok, raw_s);
        if tok.is_empty() {
            continue;
        }
        if let Some(path) = looks_like_file_path(tok) {
            set.insert(path);
            ranges.push((s, e));
        }
    }

    (set.into_iter().collect(), ranges)
}

fn parse_semver_token(raw: &str, allow_two_part_bare: bool) -> Option<String> {
    if raw.len() < 2 || raw.len() > 64 || !raw.is_ascii() {
        return None;
    }
    let (has_v, rest) = if raw.starts_with(['v', 'V'])
        && raw.len() >= 2
        && raw.as_bytes()[1].is_ascii_digit()
    {
        (true, &raw[1..])
    } else {
        (false, raw)
    };

    // Split optional `+build` and `-prerelease`.
    let (before_build, build_part) = match rest.split_once('+') {
        Some((a, b)) if !b.is_empty() => (a, Some(b)),
        Some(_) => return None,
        None => (rest, None),
    };
    let (core, pre_part) = match before_build.split_once('-') {
        Some((a, b)) if !b.is_empty() => (a, Some(b)),
        Some(_) => return None,
        None => (before_build, None),
    };

    let parts: Vec<&str> = core.split('.').collect();
    if parts.len() == 4 {
        // Reject IPv4 addresses (`127.0.0.1`) unless explicitly prefixed with `v` AND has prerelease.
        if !has_v {
            return None;
        }
    }
    if parts.len() < 2 || parts.len() > 3 {
        return None;
    }
    if !parts
        .iter()
        .all(|p| !p.is_empty() && p.len() <= 5 && p.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    if let Some(pre) = pre_part {
        if !pre
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        {
            return None;
        }
    }
    if let Some(build) = build_part {
        if !build
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        {
            return None;
        }
    }

    // Require either:
    // - 3-part semver (`0.6.1`, `1.2.3-rc.1`), OR
    // - explicit `v` prefix (`v2.0`, `v1.2`), OR
    // - preceded by a version keyword (`version 2.4`, `PostgreSQL 16.2`, `เวอร์ชัน 2.4`).
    if parts.len() == 2 && !has_v && !allow_two_part_bare {
        return None;
    }

    let mut canonical = core.to_string();
    if let Some(pre) = pre_part {
        canonical.push('-');
        canonical.push_str(&pre.to_ascii_lowercase());
    }
    if let Some(build) = build_part {
        canonical.push('+');
        canonical.push_str(&build.to_ascii_lowercase());
    }
    Some(canonical)
}

fn is_version_lead_word(word: &str) -> bool {
    let cleaned = word
        .trim_matches(|c: char| !c.is_alphanumeric() && !is_thai_char(c))
        .to_lowercase();
    VERSION_LEAD_KEYWORDS.contains(&cleaned.as_str())
}

fn extract_versions_with_ranges(
    text: &str,
    path_ranges: &[(usize, usize)],
) -> (Vec<String>, Vec<(usize, usize)>) {
    let tokens = scan_candidate_tokens(text);
    let mut versions = BTreeSet::new();
    let mut ranges = Vec::new();

    for (idx, &(raw_s, _raw_e, raw_tok)) in tokens.iter().enumerate() {
        let (s, e, tok) = trim_token_punct(raw_tok, raw_s);
        if tok.is_empty() || range_overlaps(s, e, path_ranges) {
            continue;
        }

        let prev_is_ver_kw = idx
            .checked_sub(1)
            .and_then(|p| tokens.get(p))
            .is_some_and(|(_, _, prev_tok)| is_version_lead_word(prev_tok));

        // Handle `key=v1.2.3` or `version:1.2.3`.
        if let Some((lhs, rhs)) = tok.split_once(['=', ':']) {
            if !rhs.is_empty() {
                let allow_two = is_version_lead_word(lhs);
                if let Some(ver) = parse_semver_token(rhs, allow_two) {
                    let rhs_start = s + lhs.len() + 1;
                    versions.insert(ver);
                    ranges.push((rhs_start, e));
                    continue;
                }
            }
        }

        if let Some(ver) = parse_semver_token(tok, prev_is_ver_kw) {
            versions.insert(ver);
            ranges.push((s, e));
        }
    }

    (versions.into_iter().collect(), ranges)
}

fn is_ipv4_literal(s: &str) -> bool {
    let mut count = 0usize;
    for part in s.split('.') {
        if part.is_empty() || part.len() > 3 || part.parse::<u8>().is_err() {
            return false;
        }
        count += 1;
    }
    count == 4
}

fn is_valid_comma_grouped(s: &str) -> bool {
    if !s.contains(',') {
        return !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    }
    let mut parts = s.split(',');
    let Some(first) = parts.next() else {
        return false;
    };
    if first.is_empty() || first.len() > 3 || !first.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let mut has_rest = false;
    for part in parts {
        has_rest = true;
        if part.len() != 3 || !part.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
    }
    has_rest
}

fn normalize_unit_word(raw: &str) -> Option<&'static str> {
    let cleaned = raw
        .trim_matches(|c: char| !c.is_alphanumeric() && !is_thai_char(c) && c != '%')
        .to_lowercase();
    match cleaned.as_str() {
        "ms" | "msec" | "msecs" | "millisecond" | "milliseconds" | "มิลลิวินาที" => Some("ms"),
        "us" | "µs" | "μs" | "microsecond" | "microseconds" => Some("us"),
        "ns" | "nanosecond" | "nanoseconds" => Some("ns"),
        "s" | "sec" | "secs" | "second" | "seconds" | "วินาที" => Some("s"),
        "m" | "min" | "mins" | "minute" | "minutes" | "นาที" => Some("m"),
        "h" | "hr" | "hrs" | "hour" | "hours" | "ชั่วโมง" => Some("h"),
        "d" | "day" | "days" | "วัน" => Some("d"),
        "%" | "percent" | "pct" | "เปอร์เซ็นต์" | "ร้อยละ" => Some("%"),
        "kb" => Some("kb"),
        "mb" => Some("mb"),
        "gb" => Some("gb"),
        "tb" => Some("tb"),
        "kib" => Some("kib"),
        "mib" => Some("mib"),
        "gib" => Some("gib"),
        "tib" => Some("tib"),
        "hz" => Some("hz"),
        "khz" => Some("khz"),
        "mhz" => Some("mhz"),
        "ghz" => Some("ghz"),
        "bps" => Some("bps"),
        "kbps" => Some("kbps"),
        "mbps" => Some("mbps"),
        "gbps" => Some("gbps"),
        "x" => Some("x"),
        "k" => Some("k"),
        _ => None,
    }
}

fn normalize_attached_unit(suffix: &str) -> Option<&'static str> {
    match suffix.to_ascii_lowercase().as_str() {
        "ms" => Some("ms"),
        "us" | "µs" | "μs" => Some("us"),
        "ns" => Some("ns"),
        "s" | "sec" | "secs" => Some("s"),
        "m" | "min" | "mins" => Some("m"),
        "h" | "hr" | "hrs" => Some("h"),
        "d" => Some("d"),
        "b" => Some("b"),
        "kb" => Some("kb"),
        "mb" => Some("mb"),
        "gb" => Some("gb"),
        "tb" => Some("tb"),
        "pb" => Some("pb"),
        "kib" => Some("kib"),
        "mib" => Some("mib"),
        "gib" => Some("gib"),
        "tib" => Some("tib"),
        "hz" => Some("hz"),
        "khz" => Some("khz"),
        "mhz" => Some("mhz"),
        "ghz" => Some("ghz"),
        "bps" => Some("bps"),
        "kbps" => Some("kbps"),
        "mbps" => Some("mbps"),
        "gbps" => Some("gbps"),
        "px" => Some("px"),
        "x" => Some("x"),
        "k" => Some("k"),
        _ => None,
    }
}

fn parse_number_token(tok: &str) -> Option<(String, Option<&'static str>)> {
    let s = tok.trim_start_matches(['~', '#']);
    if s.is_empty() || is_ipv4_literal(s) {
        return None;
    }

    let (pct, body) = match s.strip_suffix('%') {
        Some(b) => (true, b),
        None => (false, s),
    };
    if body.is_empty() {
        return None;
    }

    let digit_end = body
        .bytes()
        .position(|b| !(b.is_ascii_digit() || b == b'.' || b == b','))
        .unwrap_or(body.len());
    if digit_end == 0 {
        return None;
    }

    let num_part = &body[..digit_end];
    let tail = &body[digit_end..];

    let unit = if pct {
        if !tail.is_empty() {
            return None;
        }
        Some("%")
    } else if tail.is_empty() {
        None
    } else {
        Some(normalize_attached_unit(tail)?)
    };

    // Validate number format (integer, comma-grouped integer, or decimal).
    if num_part.contains('.') {
        let (int_part, frac_part) = num_part.split_once('.')?;
        if frac_part.is_empty()
            || frac_part.contains('.')
            || !frac_part.bytes().all(|b| b.is_ascii_digit())
            || !is_valid_comma_grouped(int_part)
        {
            return None;
        }
    } else if !is_valid_comma_grouped(num_part) {
        return None;
    }

    let clean_digits: String = num_part.chars().filter(|&c| c != ',').collect();
    Some((clean_digits, unit))
}

fn find_inline_citation_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut in_backtick = false;

    while i < bytes.len() {
        if bytes[i] == b'`' {
            in_backtick = !in_backtick;
            i += 1;
            continue;
        }
        if !in_backtick && bytes[i] == b'[' {
            if let Some(rel_close) = text[i + 1..].find(']') {
                let end = i + 1 + rel_close;
                let inner = text[i + 1..end].trim();
                let is_cit = !inner.is_empty()
                    && inner.split(',').all(|part| {
                        let p = part.trim();
                        !p.is_empty() && p.len() <= 5 && p.bytes().all(|b| b.is_ascii_digit())
                    });
                if is_cit {
                    ranges.push((i, end + 1));
                    i = end + 1;
                    continue;
                }
            }
        }
        i += 1;
    }

    ranges
}

fn extract_numbers_excluding(
    text: &str,
    path_ranges: &[(usize, usize)],
    version_ranges: &[(usize, usize)],
) -> Vec<String> {
    let citation_ranges = find_inline_citation_ranges(text);
    let tokens = scan_candidate_tokens(text);
    let mut numbers = BTreeSet::new();

    for (idx, &(raw_s, _raw_e, raw_tok)) in tokens.iter().enumerate() {
        let (s, e, tok) = trim_token_punct(raw_tok, raw_s);
        if tok.is_empty()
            || range_overlaps(s, e, path_ranges)
            || range_overlaps(s, e, version_ranges)
            || range_overlaps(s, e, &citation_ranges)
        {
            continue;
        }

        // Check `host:5432` or `timeout=30s` or `timeout_ms=500` or `port:8080`.
        if let Some((lhs, rhs)) = tok.rsplit_once([':', '=']) {
            if !rhs.is_empty() && !lhs.is_empty() {
                if let Some((digits, attached_unit)) = parse_number_token(rhs) {
                    let inferred_unit = attached_unit.or_else(|| infer_unit_from_key(lhs));
                    numbers.insert(format_number_with_unit(&digits, inferred_unit));
                    continue;
                }
                // Handle DB URL host:port/db like `db.internal:5432/app`
                if let Some((port_part, _rest)) = rhs.split_once('/') {
                    if port_part.len() >= 2
                        && port_part.len() <= 5
                        && port_part.bytes().all(|b| b.is_ascii_digit())
                    {
                        numbers.insert(port_part.to_string());
                        continue;
                    }
                }
            }
        }

        if let Some((digits, attached_unit)) = parse_number_token(tok) {
            let mut unit = attached_unit;
            if unit.is_none() {
                // Check following token for unit word (e.g. `30 seconds`, `500 มิลลิวินาที`, `95 เปอร์เซ็นต์`).
                if let Some(&(_, _, next_tok)) = tokens.get(idx + 1) {
                    unit = normalize_unit_word(next_tok);
                }
                // Check preceding Thai `ร้อยละ 95`.
                if unit.is_none() {
                    if let Some(&(_, _, prev_tok)) = idx.checked_sub(1).and_then(|p| tokens.get(p))
                    {
                        if prev_tok.trim() == "ร้อยละ" {
                            unit = Some("%");
                        } else if let Some(u) = infer_unit_from_key(prev_tok) {
                            unit = Some(u);
                        }
                    }
                }
            }
            numbers.insert(format_number_with_unit(&digits, unit));
        }
    }

    numbers.into_iter().collect()
}

fn infer_unit_from_key(key: &str) -> Option<&'static str> {
    let lower = key
        .trim_matches(|c: char| !c.is_alphanumeric() && c != '_')
        .to_ascii_lowercase();
    if lower.ends_with("_ms") || lower.ends_with("millis") || lower.ends_with("milliseconds") {
        Some("ms")
    } else if lower.ends_with("_sec")
        || lower.ends_with("_secs")
        || lower.ends_with("_seconds")
        || lower.ends_with("_s")
    {
        Some("s")
    } else if lower.ends_with("_min") || lower.ends_with("_mins") || lower.ends_with("_minutes") {
        Some("m")
    } else if lower.ends_with("_hr") || lower.ends_with("_hrs") || lower.ends_with("_hours") {
        Some("h")
    } else if lower.ends_with("_pct") || lower.ends_with("_percent") {
        Some("%")
    } else if lower.ends_with("_mb") {
        Some("mb")
    } else if lower.ends_with("_gb") {
        Some("gb")
    } else {
        None
    }
}

fn format_number_with_unit(digits: &str, unit: Option<&str>) -> String {
    match unit {
        Some(u) => format!("{digits}{u}"),
        None => digits.to_string(),
    }
}

// ============================================================================
// Evidence Preparation & Span Anchoring
// ============================================================================

struct CandidateSpan {
    byte_start: usize,
    byte_end: usize,
    line_start: usize,
    line_end: usize,
    line_count: usize,
    tokens: HashSet<String>,
    thai_trigrams: HashSet<String>,
    xl_concepts: HashSet<String>,
    numbers: Vec<String>,
    paths: Vec<String>,
    versions: Vec<String>,
    lower_text: String,
}

struct PreparedChunk<'a> {
    chunk: &'a EvidenceChunk,
    redacted_secret_count: usize,
    spans: Vec<CandidateSpan>,
    numbers: Vec<String>,
    paths: Vec<String>,
    versions: Vec<String>,
    lower_text: String,
}

impl<'a> PreparedChunk<'a> {
    fn new(chunk: &'a EvidenceChunk) -> Self {
        let (redacted, secret_count) = redact_secrets(&chunk.text);
        let (paths, path_ranges) = extract_paths_with_ranges(&redacted);
        let (versions, version_ranges) = extract_versions_with_ranges(&redacted, &path_ranges);
        let numbers = extract_numbers_excluding(&redacted, &path_ranges, &version_ranges);
        let spans = build_candidate_spans(&chunk.text);

        Self {
            chunk,
            redacted_secret_count: secret_count,
            spans,
            numbers,
            paths,
            versions,
            lower_text: redacted.to_lowercase(),
        }
    }
}

struct PreparedClaim<'a> {
    claim: &'a AtomicClaim,
    tokens: HashSet<String>,
    thai_trigrams: HashSet<String>,
    xl_concepts: HashSet<String>,
    has_thai: bool,
}

impl<'a> PreparedClaim<'a> {
    fn new(claim: &'a AtomicClaim) -> Self {
        Self {
            claim,
            tokens: extract_meaningful_tokens(&claim.text),
            thai_trigrams: extract_thai_trigrams(&claim.text),
            xl_concepts: extract_crosslingual_concept_tags(&claim.text)
                .into_iter()
                .collect(),
            has_thai: has_thai_script(&claim.text),
        }
    }
}

#[derive(Clone)]
struct ChunkAnchorMatch {
    chunk_idx: usize,
    anchor: SpanAnchor,
}

struct LineSlice {
    line_num: usize,
    byte_start: usize,
    byte_end: usize,
}

fn build_candidate_spans(text: &str) -> Vec<CandidateSpan> {
    if text.is_empty() {
        return Vec::new();
    }

    let mut lines = Vec::new();
    let mut offset = 0usize;

    for (line_num, raw_line) in (1usize..).zip(text.split('\n')) {
        let line_len = raw_line.len();
        let clean_line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let trimmed_start = clean_line.len() - clean_line.trim_start().len();
        let trimmed = clean_line.trim();
        if !trimmed.is_empty() {
            let b_start = offset + trimmed_start;
            let b_end = b_start + trimmed.len();
            lines.push(LineSlice {
                line_num,
                byte_start: b_start,
                byte_end: b_end,
            });
        }
        offset += line_len + 1;
    }

    if lines.is_empty() {
        return Vec::new();
    }

    let mut spans = Vec::new();

    // 1. Single lines + sentence sub-spans for long lines.
    for line in &lines {
        let slice = &text[line.byte_start..line.byte_end];
        spans.push(make_candidate_span(
            slice,
            line.byte_start,
            line.byte_end,
            line.line_num,
            line.line_num,
            1,
        ));

        if slice.len() > 140 {
            for (sub_s, sub_e) in split_sentence_subspans(slice) {
                let abs_s = line.byte_start + sub_s;
                let abs_e = line.byte_start + sub_e;
                if abs_s < abs_e && (abs_e - abs_s) < slice.len() {
                    spans.push(make_candidate_span(
                        &text[abs_s..abs_e],
                        abs_s,
                        abs_e,
                        line.line_num,
                        line.line_num,
                        1,
                    ));
                }
            }
        }
    }

    // 2. Contiguous 2-line and 3-line windows for multi-line evidence.
    for win_size in [2usize, 3usize] {
        if lines.len() >= win_size {
            for window in lines.windows(win_size) {
                let first = &window[0];
                let last = &window[win_size - 1];
                // Only merge nearby lines (skip huge gaps of blank lines).
                if last.line_num - first.line_num <= win_size + 1 {
                    let b_start = first.byte_start;
                    let b_end = last.byte_end;
                    spans.push(make_candidate_span(
                        &text[b_start..b_end],
                        b_start,
                        b_end,
                        first.line_num,
                        last.line_num,
                        win_size,
                    ));
                }
            }
        }
    }

    spans
}

fn split_sentence_subspans(line: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = 0usize;
    let mut byte_idx = 0usize;
    let mut prev_ch: Option<char> = None;

    while byte_idx < line.len() {
        let Some(ch) = line[byte_idx..].chars().next() else {
            break;
        };
        let next_byte = byte_idx + ch.len_utf8();
        let next_ch = line[next_byte..].chars().next();

        let is_sentence_break = (matches!(ch, '.' | '!' | '?')
            && next_ch.is_some_and(char::is_whitespace)
            && !(ch == '.'
                && prev_ch.is_some_and(|c| c.is_ascii_digit())
                && next_ch.is_some_and(|c| c.is_ascii_digit()))
            && (ch != '.' || !ends_with_abbreviation(&line[start..next_byte])))
            || (ch == ';' && next_ch.is_some_and(char::is_whitespace));

        if is_sentence_break {
            push_trimmed_subspan(line, start, next_byte, &mut spans);
            start = next_byte;
        }
        prev_ch = Some(ch);
        byte_idx = next_byte;
    }

    if start < line.len() {
        push_trimmed_subspan(line, start, line.len(), &mut spans);
    }
    spans
}

fn push_trimmed_subspan(line: &str, start: usize, end: usize, out: &mut Vec<(usize, usize)>) {
    if start >= end || end > line.len() {
        return;
    }
    let slice = &line[start..end];
    let trimmed = slice.trim();
    if trimmed.len() >= 12 {
        let lead = slice.len() - slice.trim_start().len();
        let s = start + lead;
        let e = s + trimmed.len();
        out.push((s, e));
    }
}

fn make_candidate_span(
    slice: &str,
    byte_start: usize,
    byte_end: usize,
    line_start: usize,
    line_end: usize,
    line_count: usize,
) -> CandidateSpan {
    let (redacted, _) = redact_secrets(slice);
    let (paths, path_ranges) = extract_paths_with_ranges(&redacted);
    let (versions, version_ranges) = extract_versions_with_ranges(&redacted, &path_ranges);
    let numbers = extract_numbers_excluding(&redacted, &path_ranges, &version_ranges);

    CandidateSpan {
        byte_start,
        byte_end,
        line_start,
        line_end,
        line_count,
        tokens: extract_meaningful_tokens(&redacted),
        thai_trigrams: extract_thai_trigrams(&redacted),
        xl_concepts: extract_crosslingual_concept_tags(&redacted)
            .into_iter()
            .collect(),
        numbers,
        paths,
        versions,
        lower_text: redacted.to_lowercase(),
    }
}

fn extract_meaningful_tokens(text: &str) -> HashSet<String> {
    tokenize(text)
        .into_iter()
        .filter(|tok| {
            !tok.is_empty()
                && !is_stopword(tok)
                && (tok.chars().count() >= 2
                    || tok.chars().any(|c| c.is_ascii_digit() || is_thai_char(c)))
        })
        .collect()
}

fn extract_thai_trigrams(text: &str) -> HashSet<String> {
    let mut grams = HashSet::new();
    let mut start: Option<usize> = None;

    for (idx, ch) in text.char_indices() {
        if is_thai_char(ch) {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            let run = &text[s..idx];
            if run.chars().count() >= 2 {
                for g in char_ngrams(run, 3) {
                    grams.insert(g);
                }
            }
        }
    }
    if let Some(s) = start {
        let run = &text[s..];
        if run.chars().count() >= 2 {
            for g in char_ngrams(run, 3) {
                grams.insert(g);
            }
        }
    }
    grams
}

fn score_claim_against_span(claim: &PreparedClaim<'_>, span: &CandidateSpan) -> f64 {
    let token_recall = if claim.tokens.is_empty() {
        0.0
    } else {
        let mut matched = 0.0f64;
        for tok in &claim.tokens {
            if span.tokens.contains(tok) {
                matched += 1.0;
            } else if tok.is_ascii() && tok.len() >= 4 {
                let stem = stem_english_token(tok);
                if span.tokens.contains(&stem)
                    || span
                        .tokens
                        .iter()
                        .any(|st| st.is_ascii() && st.len() >= 4 && stem_english_token(st) == stem)
                {
                    matched += 0.80;
                }
            }
        }
        (matched / claim.tokens.len() as f64).clamp(0.0, 1.0)
    };

    let thai_recall = if claim.thai_trigrams.is_empty() {
        0.0
    } else {
        let hits = claim
            .thai_trigrams
            .iter()
            .filter(|g| span.thai_trigrams.contains(*g))
            .count();
        (hits as f64 / claim.thai_trigrams.len() as f64).clamp(0.0, 1.0)
    };

    let xl_recall = if !claim.xl_concepts.is_empty() && !span.xl_concepts.is_empty() {
        let hits = claim
            .xl_concepts
            .iter()
            .filter(|c| span.xl_concepts.contains(*c))
            .count();
        (hits as f64 / claim.xl_concepts.len() as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let lexical_score = match (!claim.tokens.is_empty(), claim.has_thai && !claim.thai_trigrams.is_empty()) {
        (true, true) => (0.55 * token_recall + 0.45 * thai_recall).max(0.70 * xl_recall),
        (true, false) => token_recall.max(0.70 * xl_recall),
        (false, true) => thai_recall.max(0.70 * xl_recall),
        (false, false) => 0.0,
    };

    // Fact alignment ratio across extracted paths, versions, and numbers.
    let total_facts = claim.claim.extracted_paths.len()
        + claim.claim.extracted_versions.len()
        + claim.claim.extracted_numbers.len();

    let combined = if total_facts > 0 {
        let mut matched_facts = 0usize;
        for p in &claim.claim.extracted_paths {
            if span_supports_path(span, p) {
                matched_facts += 1;
            }
        }
        for v in &claim.claim.extracted_versions {
            if span_supports_version(span, v) {
                matched_facts += 1;
            }
        }
        for n in &claim.claim.extracted_numbers {
            if span_supports_number(span, n) {
                matched_facts += 1;
            }
        }
        let fact_recall = matched_facts as f64 / total_facts as f64;
        0.72 * lexical_score + 0.28 * fact_recall
    } else {
        lexical_score
    };

    // Slight specificity bias so tighter single-line spans beat broader windows with identical overlap.
    let window_penalty = (span.line_count.saturating_sub(1) as f64) * 0.015;
    round4((combined - window_penalty).clamp(0.0, 1.0))
}

fn score_chunks_for_claim(
    claim: &PreparedClaim<'_>,
    chunks: &[PreparedChunk<'_>],
) -> Vec<ChunkAnchorMatch> {
    let mut best_per_chunk = Vec::with_capacity(chunks.len());

    for (chunk_idx, prepared) in chunks.iter().enumerate() {
        let mut best_span: Option<(&CandidateSpan, f64)> = None;
        for span in &prepared.spans {
            let score = score_claim_against_span(claim, span);
            let replace = match best_span {
                None => true,
                Some((prev_span, prev_score)) => {
                    match score.total_cmp(&prev_score) {
                        std::cmp::Ordering::Greater => true,
                        std::cmp::Ordering::Less => false,
                        std::cmp::Ordering::Equal => {
                            let cur_len = span.byte_end.saturating_sub(span.byte_start);
                            let prev_len = prev_span.byte_end.saturating_sub(prev_span.byte_start);
                            cur_len < prev_len
                                || (cur_len == prev_len && span.byte_start < prev_span.byte_start)
                        }
                    }
                }
            };
            if replace {
                best_span = Some((span, score));
            }
        }

        if let Some((span, score)) = best_span {
            best_per_chunk.push(ChunkAnchorMatch {
                chunk_idx,
                anchor: SpanAnchor {
                    chunk_id: prepared.chunk.chunk_id.clone(),
                    doc_id: prepared.chunk.doc_id.clone(),
                    byte_start: span.byte_start,
                    byte_end: span.byte_end,
                    line_start: span.line_start,
                    line_end: span.line_end,
                    overlap_score: score,
                },
            });
        }
    }

    best_per_chunk.sort_by(|a, b| {
        b.anchor
            .overlap_score
            .total_cmp(&a.anchor.overlap_score)
            .then_with(|| a.anchor.chunk_id.cmp(&b.anchor.chunk_id))
            .then_with(|| a.anchor.doc_id.cmp(&b.anchor.doc_id))
            .then_with(|| a.anchor.byte_start.cmp(&b.anchor.byte_start))
            .then_with(|| a.anchor.byte_end.cmp(&b.anchor.byte_end))
    });

    best_per_chunk
}

fn best_anchor_across_prepared(
    claim: &PreparedClaim<'_>,
    chunks: &[PreparedChunk<'_>],
    min_overlap: f64,
) -> Option<(SpanAnchor, usize)> {
    let ranked = score_chunks_for_claim(claim, chunks);
    ranked
        .into_iter()
        .next()
        .filter(|m| m.anchor.overlap_score >= min_overlap)
        .map(|m| (m.anchor, m.chunk_idx))
}

// ============================================================================
// Fact Verification Helpers
// ============================================================================

fn span_supports_version(span: &CandidateSpan, claimed_ver: &str) -> bool {
    span.versions
        .iter()
        .any(|ev| versions_match(claimed_ver, ev))
}

fn pool_supports_version(pool: &[&PreparedChunk<'_>], claimed_ver: &str) -> bool {
    pool.iter()
        .any(|chunk| chunk.versions.iter().any(|ev| versions_match(claimed_ver, ev)))
}

fn versions_match(claimed: &str, evidence: &str) -> bool {
    if claimed.eq_ignore_ascii_case(evidence) {
        return true;
    }
    // Allow `2.0` to match `2.0.0` (only when patch is `.0` and no prerelease differs).
    let (c_base, c_pre) = claimed.split_once('-').unwrap_or((claimed, ""));
    let (e_base, e_pre) = evidence.split_once('-').unwrap_or((evidence, ""));
    if !c_pre.eq_ignore_ascii_case(e_pre) {
        return false;
    }
    normalize_version_triple(c_base) == normalize_version_triple(e_base)
}

fn normalize_version_triple(base: &str) -> Option<(u32, u32, u32)> {
    let mut parts = base.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next()?.parse().ok()?;
    let patch: u32 = match parts.next() {
        Some(p) => p.parse().ok()?,
        None => 0,
    };
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

fn collect_pool_versions(pool: &[&PreparedChunk<'_>]) -> Vec<String> {
    let mut set = BTreeSet::new();
    for chunk in pool {
        for v in &chunk.versions {
            set.insert(v.clone());
        }
    }
    set.into_iter().collect()
}

fn normalize_path_for_compare(path: &str) -> String {
    path.replace('\\', "/")
        .trim_start_matches("./")
        .to_ascii_lowercase()
}

fn span_supports_path(span: &CandidateSpan, claimed_path: &str) -> bool {
    let target = normalize_path_for_compare(claimed_path);
    span.paths
        .iter()
        .any(|ep| normalize_path_for_compare(ep) == target)
        || span.lower_text.contains(&target)
}

fn pool_supports_path(pool: &[&PreparedChunk<'_>], claimed_path: &str) -> bool {
    let target = normalize_path_for_compare(claimed_path);
    pool.iter().any(|chunk| {
        chunk
            .paths
            .iter()
            .any(|ep| normalize_path_for_compare(ep) == target)
            || chunk.lower_text.contains(&target)
    })
}

fn split_numeric_and_unit(val: &str) -> Option<(f64, &str)> {
    let idx = val
        .bytes()
        .position(|b| !(b.is_ascii_digit() || b == b'.'))
        .unwrap_or(val.len());
    if idx == 0 {
        return None;
    }
    let num: f64 = val[..idx].parse().ok()?;
    if !num.is_finite() {
        return None;
    }
    Some((num, &val[idx..]))
}

fn time_unit_seconds(unit: &str) -> Option<f64> {
    match unit {
        "ns" => Some(1e-9),
        "us" => Some(1e-6),
        "ms" => Some(1e-3),
        "s" => Some(1.0),
        "m" => Some(60.0),
        "h" => Some(3600.0),
        "d" => Some(86400.0),
        _ => None,
    }
}

fn numbers_match(claimed: &str, evidence: &str) -> bool {
    if claimed.eq_ignore_ascii_case(evidence) {
        return true;
    }
    let Some((c_num, c_unit)) = split_numeric_and_unit(claimed) else {
        return false;
    };
    let Some((e_num, e_unit)) = split_numeric_and_unit(evidence) else {
        return false;
    };

    // Exact unit match (or one side omits unit when numeric magnitude matches exactly,
    // e.g. claim says `30` and evidence says `30s`, or vice versa when config uses bare `30`).
    if c_unit.eq_ignore_ascii_case(e_unit) {
        return (c_num - e_num).abs() < 1e-9;
    }

    // Compatible time-unit conversion (e.g. `1000ms` == `1s`, `60s` == `1m`).
    if let (Some(cs), Some(es)) = (time_unit_seconds(c_unit), time_unit_seconds(e_unit)) {
        return ((c_num * cs) - (e_num * es)).abs() < 1e-6;
    }

    // Bare number matching a unit-bearing evidence number (only if the other side has NO unit).
    (c_unit.is_empty() || e_unit.is_empty()) && (c_num - e_num).abs() < 1e-9
}

fn span_supports_number(span: &CandidateSpan, claimed_num: &str) -> bool {
    span.numbers
        .iter()
        .any(|ev| numbers_match(claimed_num, ev))
}

fn pool_supports_number(pool: &[&PreparedChunk<'_>], claimed_num: &str) -> bool {
    pool.iter()
        .any(|chunk| chunk.numbers.iter().any(|ev| numbers_match(claimed_num, ev)))
}

fn collect_pool_numbers(pool: &[&PreparedChunk<'_>]) -> Vec<String> {
    let mut set = BTreeSet::new();
    for chunk in pool {
        for n in &chunk.numbers {
            set.insert(n.clone());
        }
    }
    set.into_iter().collect()
}

// ============================================================================
// Bilingual Summary & Formatting
// ============================================================================

fn build_bilingual_summary(
    total_claims: usize,
    supported_claims: usize,
    unsupported_claims: usize,
    grounded_ratio: f64,
    issues: &[GroundingIssue],
) -> (String, String) {
    let pct = (grounded_ratio * 100.0).round() as u32;
    let mut unsupported_numbers = 0usize;
    let mut mismatched_versions = 0usize;
    let mut unsupported_paths = 0usize;
    let mut unverified_claims = 0usize;

    for issue in issues {
        match issue {
            GroundingIssue::UnsupportedNumber { .. } => unsupported_numbers += 1,
            GroundingIssue::MismatchedVersion { .. } => mismatched_versions += 1,
            GroundingIssue::UnsupportedPath { .. } => unsupported_paths += 1,
            GroundingIssue::UnverifiedClaim { .. } => unverified_claims += 1,
        }
    }

    let summary_en = if issues.is_empty() {
        format!(
            "All {supported_claims}/{total_claims} claims ({pct}%) are grounded with exact evidence span anchors."
        )
    } else {
        format!(
            "Grounded {supported_claims}/{total_claims} claims ({pct}%); {unsupported_claims} claim(s) flagged with {} issue(s) (numbers={unsupported_numbers}, versions={mismatched_versions}, paths={unsupported_paths}, unverified={unverified_claims}).",
            issues.len()
        )
    };

    let summary_th = if issues.is_empty() {
        format!(
            "ยืนยันข้อกล่าวอ้างทั้งหมด {supported_claims}/{total_claims} รายการ ({pct}%) สำเร็จพร้อมตำแหน่งช่วงหลักฐานที่ตรงกัน"
        )
    } else {
        format!(
            "ยืนยันข้อกล่าวอ้างได้ {supported_claims}/{total_claims} รายการ ({pct}%) พบข้อกล่าวอ้างที่ยังไม่ผ่าน {unsupported_claims} รายการ จากทั้งหมด {} ประเด็น (ตัวเลข={unsupported_numbers}, เวอร์ชัน={mismatched_versions}, พาธ={unsupported_paths}, ไม่มีหลักฐาน={unverified_claims})",
            issues.len()
        )
    };

    (summary_en, summary_th)
}

#[inline]
fn round4(val: f64) -> f64 {
    if !val.is_finite() {
        return 0.0;
    }
    (val * 10_000.0).round() / 10_000.0
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_en_and_th_atomic_claims_with_extracted_facts() {
        let answer = concat!(
            "The API listens on port 8080 with a 30s timeout in src/server/mod.rs. ",
            "It runs PanyaForge v0.6.1 at 99.9% uptime.\n",
            "- เซิร์ฟเวอร์ฐานข้อมูลใช้พอร์ต 5432  นอกจากนี้ระบบตั้งค่าไว้ใน config/db.toml รุ่น 16.2"
        );
        let claims = decompose_atomic_claims(answer);
        assert_eq!(claims.len(), 4);

        assert_eq!(claims[0].claim_id, "claim-001");
        assert!(claims[0].extracted_numbers.contains(&"8080".to_string()));
        assert!(claims[0].extracted_numbers.contains(&"30s".to_string()));
        assert!(claims[0]
            .extracted_paths
            .contains(&"src/server/mod.rs".to_string()));

        assert_eq!(claims[1].claim_id, "claim-002");
        assert!(claims[1].extracted_versions.contains(&"0.6.1".to_string()));
        assert!(claims[1].extracted_numbers.contains(&"99.9%".to_string()));
        assert!(!claims[1].extracted_numbers.contains(&"0.6.1".to_string()));

        assert!(claims[2].extracted_numbers.contains(&"5432".to_string()));
        assert!(claims[3]
            .extracted_paths
            .contains(&"config/db.toml".to_string()));
        assert!(claims[3].extracted_versions.contains(&"16.2".to_string()));
    }

    #[test]
    fn computes_exact_utf8_byte_and_line_span_anchors() {
        let chunk = EvidenceChunk {
            chunk_id: "c1".into(),
            doc_id: "doc-ops".into(),
            scope: "ops".into(),
            text: "Header line\nเซิร์ฟเวอร์ API เปิดพอร์ต 8080 พร้อม timeout 30s ใน src/server/mod.rs\nFooter line".into(),
        };
        let claims = decompose_atomic_claims(
            "เซิร์ฟเวอร์ API ใช้พอร์ต 8080 และ timeout 30s ใน src/server/mod.rs",
        );
        assert_eq!(claims.len(), 1);
        let anchor = find_best_span_anchor(&claims[0], std::slice::from_ref(&chunk))
            .expect("should anchor to line 2");
        assert_eq!(anchor.chunk_id, "c1");
        assert_eq!(anchor.doc_id, "doc-ops");
        assert_eq!(anchor.line_start, 2);
        assert_eq!(anchor.line_end, 2);
        assert!(chunk.text.is_char_boundary(anchor.byte_start));
        assert!(chunk.text.is_char_boundary(anchor.byte_end));
        let slice = &chunk.text[anchor.byte_start..anchor.byte_end];
        assert!(slice.contains("8080"));
        assert!(slice.contains("src/server/mod.rs"));
    }

    #[test]
    fn detects_fabricated_number_version_and_path() {
        let chunks = vec![EvidenceChunk {
            chunk_id: "c1".into(),
            doc_id: "doc-1".into(),
            scope: "default".into(),
            text: "PanyaForge v0.6.1 runs the HTTP server on port 8080 with timeout 30s configured in src/server/mod.rs.".into(),
        }];
        let answer = "PanyaForge v0.9.5 runs the HTTP server on port 9090 with timeout 30s configured in src/server/fake.rs.";
        let card = ground_answer(answer, &chunks);

        assert_eq!(card.total_claims, 1);
        assert_eq!(card.supported_claims, 0);
        assert_eq!(card.unsupported_claims, 1);
        assert_eq!(card.grounded_ratio, 0.0);
        assert!(card
            .issues
            .iter()
            .any(|i| matches!(i, GroundingIssue::MismatchedVersion { claimed_version, .. } if claimed_version == "0.9.5")));
        assert!(card
            .issues
            .iter()
            .any(|i| matches!(i, GroundingIssue::UnsupportedNumber { value, .. } if value == "9090")));
        assert!(card
            .issues
            .iter()
            .any(|i| matches!(i, GroundingIssue::UnsupportedPath { path, .. } if path == "src/server/fake.rs")));
    }

    #[test]
    fn redacts_secrets_and_enforces_fail_closed_scope() {
        let secret = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
        let chunks = vec![EvidenceChunk {
            chunk_id: "c-secret".into(),
            doc_id: "doc-sec".into(),
            scope: "private".into(),
            text: format!("Private API uses port 8443 and key {secret} in src/auth/mod.rs."),
        }];
        let answer = format!("Private API uses port 8443 with {secret} in src/auth/mod.rs.");

        // Forbidden requested scope fails closed with Err.
        let allowed = vec!["public".to_string()];
        let err = ground_answer_scoped(&answer, &chunks, Some("private"), Some(&allowed), None);
        assert!(err.is_err());

        // Allowed scope "public" cannot see "private" chunk -> unverified, and secret is redacted.
        let scoped = ground_answer_scoped(&answer, &chunks, None, Some(&allowed), None)
            .expect("valid scope filter");
        assert_eq!(scoped.supported_claims, 0);
        assert!(scoped.redacted_secret_count >= 1);
        assert!(!scoped.claim_results[0].claim.text.contains(secret));
        assert!(scoped.claim_results[0].claim.text.contains("[REDACTED]"));
    }

    #[test]
    fn deterministic_output_independent_of_chunk_order() {
        let c1 = EvidenceChunk {
            chunk_id: "chunk-a".into(),
            doc_id: "doc-1".into(),
            scope: "default".into(),
            text: "Worker timeout is 45s in src/rag/mod.rs.".into(),
        };
        let c2 = EvidenceChunk {
            chunk_id: "chunk-b".into(),
            doc_id: "doc-2".into(),
            scope: "default".into(),
            text: "Cache listens on port 6379 at version 7.2.4.".into(),
        };
        let answer = "Worker timeout is 45s in src/rag/mod.rs. Cache listens on port 6379 at v7.2.4.";

        let card_ab = ground_answer(answer, &[c1.clone(), c2.clone()]);
        let card_ba = ground_answer(answer, &[c2, c1]);
        assert_eq!(card_ab, card_ba);
        assert_eq!(card_ab.grounded_ratio, 1.0);
        assert!(card_ab.issues.is_empty());
    }
}
