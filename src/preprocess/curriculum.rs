//! Phase 71: Curriculum Learning & Difficulty-Stratified Dataset Builder.
//!
//! Pure-Rust deterministic curriculum construction pipeline:
//! - Deterministic difficulty scoring combining script-aware lexical diversity,
//!   reasoning-step markers (code blocks, multi-step logic, EN+TH causal connectors),
//!   prompt/completion length balance, and domain complexity (`English`, `Thai`,
//!   `Bilingual`, `Code`).
//! - Four-stage curriculum stratification (`Stage1Foundation`, `Stage2Intermediate`,
//!   `Stage3AdvancedReasoning`, `Stage4ExpertEdge`).
//! - Mandatory hygiene & safety gates prior to emission: fail-closed scope isolation,
//!   Unicode/Thai normalization, secret redaction (+ optional reject-on-secret gate),
//!   optional PII scrubbing, refusal/repetition/quality floor filtering, and exact +
//!   normalized near-duplicate elimination.
//! - Stratified domain-quota balancing with deterministic ordering and reproducible
//!   `manifest_sha256`.
//! - Atomic shard JSONL exporter (`stage1_foundation.jsonl` .. `stage4_expert.jsonl`)
//!   with `curriculum_manifest.json` SHA-256 checksums and bilingual EN+TH summaries.

use crate::brain::tokens::narrow_scopes;
use crate::config::atomic_write;
use crate::preprocess::{dedup, normalize, quality, ProcessedPair};
use crate::redact;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

/// Canonical manifest schema version for Phase 71 curriculum exports.
pub const CURRICULUM_SCHEMA_VERSION: &str = "panyaforge.curriculum.v1";

const DEFAULT_STAGE2_MIN: f64 = 0.32;
const DEFAULT_STAGE3_MIN: f64 = 0.56;
const DEFAULT_STAGE4_MIN: f64 = 0.82;
const DEFAULT_MIN_QUALITY_SCORE: f64 = 0.35;
const DEFAULT_MAX_REPETITION_RATIO: f64 = 0.55;
const DEFAULT_NEAR_DEDUP_THRESHOLD: f64 = 0.90;

const CODE_LINE_PREFIXES: &[&str] = &[
    "fn ",
    "pub fn ",
    "async fn ",
    "pub async fn ",
    "struct ",
    "pub struct ",
    "enum ",
    "pub enum ",
    "impl ",
    "trait ",
    "def ",
    "async def ",
    "class ",
    "import ",
    "from ",
    "const ",
    "let ",
    "use ",
    "select ",
    "create table ",
];

const FORMAL_CODE_MARKERS: &[&str] = &[
    "fn ",
    "impl ",
    "struct ",
    "enum ",
    "trait ",
    "async ",
    "await",
    "def ",
    "class ",
    "select ",
    "join ",
    "o(",
    "=>",
    "->",
    "::",
    "&&",
    "||",
    "∀",
    "∃",
    "∑",
    "∏",
    "≤",
    "≥",
    "≠",
    "→",
    "⇒",
    "⇔",
];

const EN_STEP_MARKERS: &[&str] = &[
    "step 1",
    "step 2",
    "step 3",
    "first,",
    "second,",
    "third,",
    "finally,",
    "in summary",
    "base case",
    "inductive step",
    "edge case",
    "invariant",
    "complexity",
    "algorithm",
    "hypothesis",
    "conclusion",
    "counterexample",
    "proof",
    "verify",
    "linearizable",
];

const TH_STEP_MARKERS: &[&str] = &[
    "ขั้นตอนที่",
    "ขั้นที่",
    "ประการแรก",
    "ประการที่สอง",
    "ประการที่สาม",
    "อันดับแรก",
    "ต่อมา",
    "จากนั้น",
    "สุดท้าย",
    "สรุปได้ว่า",
    "กรณีฐาน",
    "กรณีขอบ",
    "ความซับซ้อน",
    "พิสูจน์",
    "สมมติฐาน",
    "ข้อสรุป",
    "ตรวจสอบ",
    "อัลกอริทึม",
];

const EN_CAUSAL_CONNECTORS: &[&str] = &[
    "because",
    "therefore",
    "consequently",
    "thus",
    "hence",
    "however",
    "whereas",
    "although",
    "nevertheless",
    "implies",
    "if and only if",
    "given that",
    "assuming",
    "provided that",
    "trade-off",
    "tradeoff",
    "in contrast",
    "as a result",
    "leads to",
    "causes",
    "prevents",
    "ensures",
    "bottleneck",
    "deadlock",
    "race condition",
    "constraint",
];

const TH_CAUSAL_CONNECTORS: &[&str] = &[
    "เพราะว่า",
    "เพราะ",
    "เนื่องจาก",
    "ดังนั้น",
    "ส่งผลให้",
    "ทำให้เกิด",
    "อย่างไรก็ตาม",
    "ในทางกลับกัน",
    "ถึงแม้ว่า",
    "แม้ว่า",
    "เงื่อนไข",
    "เปรียบเทียบ",
    "วิเคราะห์",
    "สาเหตุ",
    "ผลลัพธ์",
    "ข้อดีข้อเสีย",
    "ข้อจำกัด",
    "สมมติว่า",
    "เพื่อป้องกัน",
    "รับประกัน",
    "สอดคล้องกับ",
    "ขัดแย้งกับ",
];

/// Script and domain classification for curriculum stratification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DomainClass {
    English,
    Thai,
    Bilingual,
    Code,
}

impl DomainClass {
    /// All curriculum domain classes in canonical order.
    pub const ALL: [DomainClass; 4] = [
        DomainClass::English,
        DomainClass::Thai,
        DomainClass::Bilingual,
        DomainClass::Code,
    ];

    /// Canonical snake_case identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::English => "english",
            Self::Thai => "thai",
            Self::Bilingual => "bilingual",
            Self::Code => "code",
        }
    }

    /// English display label.
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::English => "English",
            Self::Thai => "Thai",
            Self::Bilingual => "Bilingual (EN+TH)",
            Self::Code => "Code",
        }
    }

    /// Thai display label.
    pub const fn label_th(self) -> &'static str {
        match self {
            Self::English => "ภาษาอังกฤษ",
            Self::Thai => "ภาษาไทย",
            Self::Bilingual => "สองภาษา (ไทย-อังกฤษ)",
            Self::Code => "โค้ดและตรรกะเชิงระบบ",
        }
    }

    /// Relative baseline domain complexity weight in `[0.0, 1.0]`.
    pub const fn complexity_weight(self) -> f64 {
        match self {
            Self::English => 0.25,
            Self::Thai => 0.35,
            Self::Bilingual => 0.60,
            Self::Code => 0.80,
        }
    }
}

/// Progressive four-stage curriculum difficulty tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurriculumStage {
    Stage1Foundation,
    Stage2Intermediate,
    Stage3AdvancedReasoning,
    Stage4ExpertEdge,
}

impl CurriculumStage {
    /// All four curriculum stages in progressive training order.
    pub const ALL: [CurriculumStage; 4] = [
        CurriculumStage::Stage1Foundation,
        CurriculumStage::Stage2Intermediate,
        CurriculumStage::Stage3AdvancedReasoning,
        CurriculumStage::Stage4ExpertEdge,
    ];

    /// Canonical snake_case stage key.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stage1Foundation => "stage1_foundation",
            Self::Stage2Intermediate => "stage2_intermediate",
            Self::Stage3AdvancedReasoning => "stage3_advanced_reasoning",
            Self::Stage4ExpertEdge => "stage4_expert_edge",
        }
    }

    /// Deterministic JSONL shard filename for this curriculum stage.
    pub const fn shard_filename(self) -> &'static str {
        match self {
            Self::Stage1Foundation => "stage1_foundation.jsonl",
            Self::Stage2Intermediate => "stage2_intermediate.jsonl",
            Self::Stage3AdvancedReasoning => "stage3_advanced.jsonl",
            Self::Stage4ExpertEdge => "stage4_expert.jsonl",
        }
    }

    /// English display title for manifest and bilingual reports.
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Stage1Foundation => "Stage 1: Foundation",
            Self::Stage2Intermediate => "Stage 2: Intermediate",
            Self::Stage3AdvancedReasoning => "Stage 3: Advanced Reasoning",
            Self::Stage4ExpertEdge => "Stage 4: Expert & Edge Cases",
        }
    }

    /// Thai display title for manifest and bilingual reports.
    pub const fn label_th(self) -> &'static str {
        match self {
            Self::Stage1Foundation => "ระยะที่ 1: พื้นฐาน (Foundation)",
            Self::Stage2Intermediate => "ระยะที่ 2: ระดับกลาง (Intermediate)",
            Self::Stage3AdvancedReasoning => "ระยะที่ 3: การให้เหตุผลขั้นสูง (Advanced Reasoning)",
            Self::Stage4ExpertEdge => "ระยะที่ 4: ผู้เชี่ยวชาญและกรณีขอบ (Expert Edge)",
        }
    }
}

/// Raw input sample fed into the Phase 71 curriculum builder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurriculumSample {
    pub id: String,
    pub prompt: String,
    pub completion: String,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub session: Option<String>,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub quality_score: Option<f64>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

impl CurriculumSample {
    /// Creates a minimal curriculum sample with required `id`, `prompt`, and `completion`.
    pub fn new(
        id: impl Into<String>,
        prompt: impl Into<String>,
        completion: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            prompt: prompt.into(),
            completion: completion.into(),
            source: None,
            session: None,
            scope: None,
            quality_score: None,
            metadata: BTreeMap::new(),
        }
    }

    /// Converts a [`ProcessedPair`] from the preprocessing pipeline into a [`CurriculumSample`].
    pub fn from_processed_pair(id: impl Into<String>, pair: &ProcessedPair) -> Self {
        let mut metadata = BTreeMap::new();
        metadata.insert("language".to_string(), pair.language.clone());
        metadata.insert("split".to_string(), pair.split.clone());
        if let Some(model) = &pair.model {
            metadata.insert("model".to_string(), model.clone());
        }
        Self {
            id: id.into(),
            prompt: pair.prompt.clone(),
            completion: pair.answer.clone(),
            source: Some(pair.source.clone()),
            session: Some(pair.session.clone()),
            scope: None,
            quality_score: Some(pair.quality_score),
            metadata,
        }
    }
}

/// Configurable stage score cutoffs mapping a `[0.0, 1.0]` difficulty score to a [`CurriculumStage`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StageThresholds {
    pub stage2_min: f64,
    pub stage3_min: f64,
    pub stage4_min: f64,
}

impl Default for StageThresholds {
    fn default() -> Self {
        Self {
            stage2_min: DEFAULT_STAGE2_MIN,
            stage3_min: DEFAULT_STAGE3_MIN,
            stage4_min: DEFAULT_STAGE4_MIN,
        }
    }
}

impl StageThresholds {
    /// Validates that thresholds are finite, strictly increasing, and within `(0.0, 1.0)`.
    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("stage2_min", self.stage2_min),
            ("stage3_min", self.stage3_min),
            ("stage4_min", self.stage4_min),
        ] {
            if !v.is_finite() || v <= 0.0 || v >= 1.0 {
                bail!("invalid curriculum threshold {name}: {v} (must be finite in (0.0, 1.0))");
            }
        }
        if !(self.stage2_min < self.stage3_min && self.stage3_min < self.stage4_min) {
            bail!(
                "curriculum thresholds must be strictly increasing: stage2_min={}, stage3_min={}, stage4_min={}",
                self.stage2_min,
                self.stage3_min,
                self.stage4_min
            );
        }
        Ok(())
    }

    /// Maps a difficulty score to its corresponding [`CurriculumStage`].
    pub fn classify(&self, score: f64) -> CurriculumStage {
        let s = sanitize_unit_score(score);
        if s >= self.stage4_min {
            CurriculumStage::Stage4ExpertEdge
        } else if s >= self.stage3_min {
            CurriculumStage::Stage3AdvancedReasoning
        } else if s >= self.stage2_min {
            CurriculumStage::Stage2Intermediate
        } else {
            CurriculumStage::Stage1Foundation
        }
    }
}

/// Deterministic difficulty breakdown for a single curriculum sample.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DifficultyScore {
    pub score: f64,
    pub stage: CurriculumStage,
    pub domain: DomainClass,
    pub lexical_diversity: f64,
    pub reasoning_score: f64,
    pub length_balance: f64,
    pub domain_complexity: f64,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub code_markers: usize,
    pub reasoning_step_markers: usize,
    pub causal_connectors: usize,
}

/// Configuration for building a hygiene-gated, difficulty-stratified curriculum plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurriculumConfig {
    pub min_quality_score: f64,
    pub reject_on_secret: bool,
    pub scrub_pii: bool,
    pub drop_refusals: bool,
    pub max_repetition_ratio: f64,
    pub normalize_unicode: bool,
    pub normalize_thai: bool,
    pub enable_near_dedup: bool,
    pub near_dedup_threshold: f64,
    pub stage_thresholds: StageThresholds,
    pub max_samples_per_stage: Option<usize>,
    pub stage_caps: BTreeMap<CurriculumStage, usize>,
    pub domain_quotas: BTreeMap<DomainClass, f64>,
    pub strict_quotas: bool,
    pub requested_scope: Option<String>,
    pub allowed_scopes: Option<Vec<String>>,
}

impl Default for CurriculumConfig {
    fn default() -> Self {
        let mut domain_quotas = BTreeMap::new();
        for domain in DomainClass::ALL {
            domain_quotas.insert(domain, 0.25);
        }
        Self {
            min_quality_score: DEFAULT_MIN_QUALITY_SCORE,
            reject_on_secret: false,
            scrub_pii: false,
            drop_refusals: true,
            max_repetition_ratio: DEFAULT_MAX_REPETITION_RATIO,
            normalize_unicode: true,
            normalize_thai: true,
            enable_near_dedup: true,
            near_dedup_threshold: DEFAULT_NEAR_DEDUP_THRESHOLD,
            stage_thresholds: StageThresholds::default(),
            max_samples_per_stage: None,
            stage_caps: BTreeMap::new(),
            domain_quotas,
            strict_quotas: false,
            requested_scope: None,
            allowed_scopes: None,
        }
    }
}

impl CurriculumConfig {
    /// Validates configuration parameters and returns normalized domain quota weights.
    pub fn validate(&self) -> Result<BTreeMap<DomainClass, f64>> {
        if !self.min_quality_score.is_finite()
            || !(0.0..=1.0).contains(&self.min_quality_score)
        {
            bail!(
                "invalid min_quality_score: {} (must be finite in [0.0, 1.0])",
                self.min_quality_score
            );
        }
        if !self.max_repetition_ratio.is_finite()
            || !(0.0..=1.0).contains(&self.max_repetition_ratio)
        {
            bail!(
                "invalid max_repetition_ratio: {} (must be finite in [0.0, 1.0])",
                self.max_repetition_ratio
            );
        }
        if !self.near_dedup_threshold.is_finite()
            || !(0.5..=1.0).contains(&self.near_dedup_threshold)
        {
            bail!(
                "invalid near_dedup_threshold: {} (must be finite in [0.5, 1.0])",
                self.near_dedup_threshold
            );
        }
        self.stage_thresholds.validate()?;
        normalize_domain_quotas(&self.domain_quotas)
    }
}

/// Cleaned, scored, and safety-checked record emitted into a curriculum stage shard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurriculumRecord {
    pub id: String,
    pub prompt: String,
    pub completion: String,
    pub stage: CurriculumStage,
    pub domain: DomainClass,
    pub difficulty: DifficultyScore,
    pub quality_score: f64,
    pub normalized_sha256: String,
    pub secrets_redacted: usize,
    pub pii_scrubbed: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
}

/// Counters tracking every hygiene, safety, deduplication, and balancing decision.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HygieneStats {
    pub input_samples: usize,
    pub emitted_samples: usize,
    pub removed_empty: usize,
    pub removed_scope: usize,
    pub removed_secret_rejected: usize,
    pub removed_refusal: usize,
    pub removed_low_quality: usize,
    pub removed_exact_dup: usize,
    pub removed_near_dup: usize,
    pub removed_quota_trimmed: usize,
    pub redacted_secret_matches: usize,
    pub redacted_samples: usize,
    pub pii_redactions: usize,
    pub thai_normalizations: usize,
}

/// Planned contents and statistics for a single curriculum stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StagePlan {
    pub stage: CurriculumStage,
    pub records: Vec<CurriculumRecord>,
    pub domain_counts: BTreeMap<DomainClass, usize>,
    pub avg_difficulty: f64,
    pub avg_quality: f64,
    pub shard_sha256: String,
}

/// Complete deterministic curriculum plan across all four stages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurriculumPlan {
    pub schema_version: String,
    pub stages: BTreeMap<CurriculumStage, StagePlan>,
    pub hygiene: HygieneStats,
    pub domain_totals: BTreeMap<DomainClass, usize>,
    pub effective_quotas: BTreeMap<DomainClass, f64>,
    pub manifest_sha256: String,
    pub summary_en: String,
    pub summary_th: String,
}

/// Per-shard checksum and summary entry persisted in `curriculum_manifest.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardManifestEntry {
    pub stage: CurriculumStage,
    pub filename: String,
    pub title_en: String,
    pub title_th: String,
    pub sample_count: usize,
    pub byte_size: usize,
    pub sha256: String,
    pub avg_difficulty: f64,
    pub avg_quality: f64,
    pub domain_counts: BTreeMap<DomainClass, usize>,
}

/// Persisted `curriculum_manifest.json` written alongside the four stage JSONL shards.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurriculumManifest {
    pub schema_version: String,
    pub manifest_sha256: String,
    pub total_input_samples: usize,
    pub total_emitted_samples: usize,
    pub hygiene: HygieneStats,
    pub domain_totals: BTreeMap<DomainClass, usize>,
    pub effective_quotas: BTreeMap<DomainClass, f64>,
    pub shards: Vec<ShardManifestEntry>,
    pub summary_en: String,
    pub summary_th: String,
}

#[inline]
fn is_thai_char(c: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&c)
}

#[inline]
fn sanitize_unit_score(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn round_6(value: f64) -> f64 {
    if !value.is_finite() {
        return 0.0;
    }
    (value * 1_000_000.0).round() / 1_000_000.0
}

#[inline]
fn score_to_micros(value: f64) -> u64 {
    (sanitize_unit_score(value) * 1_000_000.0).round() as u64
}

/// Normalizes text into a canonical lowercase, markdown/punctuation-stripped token stream
/// suitable for deterministic normalized-key deduplication.
fn canonical_dedup_text(text: &str) -> String {
    let (cleaned, _) = normalize::clean_text(text, true, true);
    let mut out = String::with_capacity(cleaned.len());
    let mut last_was_space = true;

    for ch in cleaned.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
            last_was_space = false;
        } else if !last_was_space {
            out.push(' ');
            last_was_space = true;
        }
    }

    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Computes the deterministic SHA-256 hex key over normalized `(prompt, completion)`.
///
/// Normalizes Unicode NFC, Thai text order/zero-width noise, case, punctuation wrappers,
/// and whitespace so formatting-only variations map to the exact same 64-char hex digest.
pub fn normalized_sha256(prompt: &str, completion: &str) -> String {
    let norm_prompt = canonical_dedup_text(prompt);
    let norm_completion = canonical_dedup_text(completion);
    let mut hasher = Sha256::new();
    hasher.update(norm_prompt.as_bytes());
    hasher.update([0u8]);
    hasher.update(norm_completion.as_bytes());
    hex::encode(hasher.finalize())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Classifies a `(prompt, completion)` pair into [`DomainClass::English`],
/// [`DomainClass::Thai`], [`DomainClass::Bilingual`], or [`DomainClass::Code`].
pub fn classify_domain(prompt: &str, completion: &str) -> DomainClass {
    let mut combined = String::with_capacity(prompt.len() + completion.len() + 1);
    combined.push_str(prompt);
    combined.push('\n');
    combined.push_str(completion);

    let mut thai_chars = 0usize;
    let mut ascii_letters = 0usize;
    let mut other_letters = 0usize;
    for ch in combined.chars() {
        if is_thai_char(ch) {
            thai_chars += 1;
        } else if ch.is_ascii_alphabetic() {
            ascii_letters += 1;
        } else if ch.is_alphabetic() {
            other_letters += 1;
        }
    }

    let total_letters = thai_chars + ascii_letters + other_letters;
    let thai_ratio = if total_letters > 0 {
        thai_chars as f64 / total_letters as f64
    } else {
        0.0
    };
    let ascii_ratio = if total_letters > 0 {
        ascii_letters as f64 / total_letters as f64
    } else {
        0.0
    };

    if has_code_domain_signal(&combined, thai_chars >= 12 && thai_ratio >= 0.30) {
        return DomainClass::Code;
    }

    if thai_chars >= 8 && ascii_letters >= 12 && thai_ratio >= 0.15 && ascii_ratio >= 0.25 {
        return DomainClass::Bilingual;
    }

    if thai_chars >= 4 && thai_ratio >= 0.35 {
        return DomainClass::Thai;
    }

    if thai_chars >= 6 && ascii_letters >= 6 && thai_ratio >= 0.12 && ascii_ratio >= 0.15 {
        return DomainClass::Bilingual;
    }

    DomainClass::English
}

fn has_code_domain_signal(text: &str, thai_prose_dominant: bool) -> bool {
    if text.matches("```").count() >= 2 {
        return true;
    }

    let code_lines = text
        .lines()
        .filter(|line| {
            let trimmed = line.trim_start().to_ascii_lowercase();
            CODE_LINE_PREFIXES
                .iter()
                .any(|prefix| trimmed.starts_with(prefix))
        })
        .count();
    if code_lines >= 2 {
        return true;
    }

    if thai_prose_dominant && code_lines == 0 {
        return false;
    }

    let lowered = text.to_ascii_lowercase();
    let strong_hits = ["fn ", "pub fn ", "def ", "impl ", "struct ", "class ", "=>"]
        .iter()
        .filter(|m| lowered.contains(**m))
        .count();
    let has_code_punct = (text.contains('{') && text.contains('}'))
        || text.contains("();")
        || text.contains("():")
        || text.contains("::")
        || text.contains(";\n");

    (strong_hits >= 1 && has_code_punct) || strong_hits >= 3
}

/// Extracts script-aware lexical tokens:
/// - Latin/alphanumeric words for English and Code
/// - 3-character Thai shingles for contiguous Thai script runs (scriptio continua)
fn extract_lexical_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut latin_buf = String::new();
    let mut thai_buf: Vec<char> = Vec::new();

    let flush_latin = |buf: &mut String, out: &mut Vec<String>| {
        if !buf.is_empty() {
            out.push(std::mem::take(buf));
        }
    };

    let flush_thai = |buf: &mut Vec<char>, out: &mut Vec<String>| {
        if buf.is_empty() {
            return;
        }
        if buf.len() >= 3 {
            for win in buf.windows(3) {
                out.push(win.iter().collect());
            }
        } else {
            out.push(buf.iter().collect());
        }
        buf.clear();
    };

    for ch in text.chars() {
        if is_thai_char(ch) {
            flush_latin(&mut latin_buf, &mut tokens);
            thai_buf.push(ch);
        } else if ch.is_alphanumeric() || ch == '_' {
            flush_thai(&mut thai_buf, &mut tokens);
            for lower in ch.to_lowercase() {
                latin_buf.push(lower);
            }
        } else {
            flush_latin(&mut latin_buf, &mut tokens);
            flush_thai(&mut thai_buf, &mut tokens);
        }
    }
    flush_latin(&mut latin_buf, &mut tokens);
    flush_thai(&mut thai_buf, &mut tokens);

    tokens
}

fn compute_lexical_diversity(prompt: &str, completion: &str) -> f64 {
    let mut combined = String::with_capacity(prompt.len() + completion.len() + 1);
    combined.push_str(prompt);
    combined.push('\n');
    combined.push_str(completion);

    let tokens = extract_lexical_tokens(&combined);
    if tokens.is_empty() {
        return 0.0;
    }

    let unique_all: BTreeSet<&str> = tokens.iter().map(String::as_str).collect();
    let unique_count = unique_all.len();

    // Moving-Average Type-Token Ratio (window = 40) avoids penalizing long rich documents
    // while accurately catching repetition loops.
    const WINDOW: usize = 40;
    let mattr = if tokens.len() <= WINDOW {
        unique_count as f64 / tokens.len() as f64
    } else {
        let mut sum = 0.0f64;
        let window_count = tokens.len() - WINDOW + 1;
        for start in 0..window_count {
            let slice = &tokens[start..start + WINDOW];
            let uniq: BTreeSet<&str> = slice.iter().map(String::as_str).collect();
            sum += uniq.len() as f64 / WINDOW as f64;
        }
        sum / window_count as f64
    };

    // Normalize unique vocabulary volume to word-equivalents across scripts:
    // contiguous Thai runs emit overlapping 3-char shingles (~4 shingles per Thai word),
    // whereas Latin/code emits 1 token per word.
    let mut unique_thai = 0usize;
    let mut unique_non_thai = 0usize;
    for tok in &unique_all {
        if tok.chars().next().is_some_and(is_thai_char) {
            unique_thai += 1;
        } else {
            unique_non_thai += 1;
        }
    }
    let effective_unique_words = (unique_non_thai as f64) + (unique_thai as f64) / 4.0;

    // Vocabulary maturity ramp prevents 3-word trivial pairs from scoring 1.0.
    let maturity = 1.0 - (-effective_unique_words / 35.0).exp();

    // Modest bonus for longer technical terms (>= 8 ASCII chars).
    let long_tech_terms = unique_all
        .iter()
        .filter(|tok| tok.is_ascii() && tok.len() >= 8)
        .count();
    let tech_bonus = ((long_tech_terms as f64) / 25.0).min(1.0) * 0.12;

    sanitize_unit_score(mattr * maturity + tech_bonus)
}

fn count_numbered_steps(text: &str) -> usize {
    text.lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            let digits = trimmed
                .bytes()
                .take_while(|b| b.is_ascii_digit())
                .count();
            if digits == 0 || digits > 3 {
                return false;
            }
            let rest = &trimmed[digits..];
            rest.starts_with(". ") || rest.starts_with(") ")
        })
        .count()
}

fn count_headings(text: &str) -> usize {
    text.lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
            (1..=4).contains(&hashes) && trimmed[hashes..].starts_with(' ')
        })
        .count()
}

fn count_paragraphs(text: &str) -> usize {
    text.split("\n\n")
        .filter(|p| !p.trim().is_empty())
        .count()
}

fn contains_ascii_phrase(haystack_lower: &str, needle: &str) -> bool {
    if !needle.is_ascii() {
        return haystack_lower.contains(needle);
    }
    let bytes = haystack_lower.as_bytes();
    let nbytes = needle.as_bytes();
    if nbytes.is_empty() || nbytes.len() > bytes.len() {
        return false;
    }

    let first_alnum = nbytes[0].is_ascii_alphanumeric();
    let last_alnum = nbytes[nbytes.len() - 1].is_ascii_alphanumeric();

    let mut offset = 0usize;
    while let Some(pos) = haystack_lower[offset..].find(needle) {
        let start = offset + pos;
        let end = start + nbytes.len();
        let left_ok = !first_alnum || start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let right_ok = !last_alnum || end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        offset = start + 1;
    }
    false
}

struct ReasoningMetrics {
    score: f64,
    code_markers: usize,
    step_markers: usize,
    causal_connectors: usize,
}

fn compute_reasoning_metrics(prompt: &str, completion: &str) -> ReasoningMetrics {
    let mut combined = String::with_capacity(prompt.len() + completion.len() + 1);
    combined.push_str(prompt);
    combined.push('\n');
    combined.push_str(completion);
    let lowered = combined.to_lowercase();

    let fenced_blocks = combined.matches("```").count() / 2;
    let distinct_formal = FORMAL_CODE_MARKERS
        .iter()
        .filter(|marker| lowered.contains(**marker))
        .count();
    let code_markers = fenced_blocks.saturating_mul(2) + distinct_formal;

    let en_steps = EN_STEP_MARKERS
        .iter()
        .filter(|m| contains_ascii_phrase(&lowered, m))
        .count();
    let th_steps = TH_STEP_MARKERS
        .iter()
        .filter(|m| combined.contains(**m))
        .count();
    let numbered_steps = count_numbered_steps(completion);
    let step_markers = en_steps + th_steps + numbered_steps.min(6);

    let en_causal = EN_CAUSAL_CONNECTORS
        .iter()
        .filter(|m| contains_ascii_phrase(&lowered, m))
        .count();
    let th_causal = TH_CAUSAL_CONNECTORS
        .iter()
        .filter(|m| combined.contains(**m))
        .count();
    let causal_connectors = en_causal + th_causal;

    let paragraphs = count_paragraphs(completion);
    let headings = count_headings(completion);

    let causal_component = (causal_connectors as f64 / 5.0).min(1.0) * 0.35;
    let step_component = (step_markers as f64 / 6.0).min(1.0) * 0.30;
    let code_component = (code_markers as f64 / 6.0).min(1.0) * 0.25;
    let structure_component =
        ((paragraphs.saturating_sub(1).min(4) + headings.min(2)) as f64 / 5.0).min(1.0) * 0.10;

    let score =
        sanitize_unit_score(causal_component + step_component + code_component + structure_component);

    ReasoningMetrics {
        score,
        code_markers,
        step_markers,
        causal_connectors,
    }
}

fn compute_length_balance(prompt_tokens: usize, completion_tokens: usize) -> f64 {
    let total_tokens = prompt_tokens.saturating_add(completion_tokens);
    if total_tokens == 0 || completion_tokens == 0 {
        return 0.0;
    }

    let depth_score = ((total_tokens.saturating_sub(6) as f64) / 240.0)
        .max(0.0)
        .sqrt()
        .clamp(0.0, 1.0);

    let prompt_richness = (prompt_tokens as f64 / 24.0).clamp(0.0, 1.0);
    let ratio = completion_tokens as f64 / (prompt_tokens.max(1) as f64);
    let ratio_quality = if ratio < 0.5 {
        (ratio / 0.5) * 0.4
    } else if ratio <= 1.5 {
        0.4 + ((ratio - 0.5) / 1.0) * 0.5
    } else if ratio <= 12.0 {
        1.0
    } else if ratio <= 30.0 {
        1.0 - ((ratio - 12.0) / 18.0) * 0.35
    } else {
        0.60
    };

    let balance_score = 0.5 * prompt_richness + 0.5 * ratio_quality;
    sanitize_unit_score(0.65 * depth_score + 0.35 * balance_score)
}

/// Deterministically scores a [`CurriculumSample`]'s difficulty using default stage thresholds.
pub fn score_sample_difficulty(sample: &CurriculumSample) -> DifficultyScore {
    score_sample_difficulty_with_thresholds(sample, &StageThresholds::default())
}

/// Deterministically scores a [`CurriculumSample`]'s difficulty using custom [`StageThresholds`].
pub fn score_sample_difficulty_with_thresholds(
    sample: &CurriculumSample,
    thresholds: &StageThresholds,
) -> DifficultyScore {
    let domain = classify_domain(&sample.prompt, &sample.completion);
    let domain_complexity = domain.complexity_weight();
    let prompt_tokens = quality::estimate_tokens(&sample.prompt);
    let completion_tokens = quality::estimate_tokens(&sample.completion);

    let lexical_diversity = round_6(compute_lexical_diversity(&sample.prompt, &sample.completion));
    let reasoning = compute_reasoning_metrics(&sample.prompt, &sample.completion);
    let reasoning_score = round_6(reasoning.score);
    let length_balance = round_6(compute_length_balance(prompt_tokens, completion_tokens));

    let composite = round_6(sanitize_unit_score(
        0.25 * lexical_diversity
            + 0.40 * reasoning_score
            + 0.25 * length_balance
            + 0.10 * domain_complexity,
    ));
    let stage = thresholds.classify(composite);

    DifficultyScore {
        score: composite,
        stage,
        domain,
        lexical_diversity,
        reasoning_score,
        length_balance,
        domain_complexity: round_6(domain_complexity),
        prompt_tokens,
        completion_tokens,
        code_markers: reasoning.code_markers,
        reasoning_step_markers: reasoning.step_markers,
        causal_connectors: reasoning.causal_connectors,
    }
}

fn normalize_domain_quotas(
    raw: &BTreeMap<DomainClass, f64>,
) -> Result<BTreeMap<DomainClass, f64>> {
    let mut normalized = BTreeMap::new();
    if raw.is_empty() {
        for domain in DomainClass::ALL {
            normalized.insert(domain, 0.25);
        }
        return Ok(normalized);
    }

    let mut sum = 0.0f64;
    for (&domain, &weight) in raw {
        if !weight.is_finite() || weight < 0.0 {
            bail!(
                "invalid domain quota for {:?}: {weight} (must be finite and >= 0.0)",
                domain
            );
        }
        sum += weight;
    }
    if sum <= 0.0 || !sum.is_finite() {
        bail!("domain_quotas must have a positive finite sum");
    }

    for domain in DomainClass::ALL {
        let w = raw.get(&domain).copied().unwrap_or(0.0);
        normalized.insert(domain, round_6(w / sum));
    }
    Ok(normalized)
}

fn scope_matches_allowlist(sample_scope: Option<&str>, effective_scopes: &[String]) -> bool {
    let Some(raw) = sample_scope.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    effective_scopes
        .iter()
        .any(|allowed| allowed.eq_ignore_ascii_case(raw))
}

fn allocate_domain_counts(
    avail: &BTreeMap<DomainClass, usize>,
    quotas: &BTreeMap<DomainClass, f64>,
    stage_cap: Option<usize>,
    strict_quotas: bool,
) -> BTreeMap<DomainClass, usize> {
    let mut alloc: BTreeMap<DomainClass, usize> = DomainClass::ALL
        .into_iter()
        .map(|d| (d, 0usize))
        .collect();

    let total_avail: usize = avail.values().copied().sum();
    if total_avail == 0 {
        return alloc;
    }

    // Without a stage cap and without strict quota trimming, retain all available samples.
    if stage_cap.is_none() && !strict_quotas {
        for domain in DomainClass::ALL {
            let count = avail.get(&domain).copied().unwrap_or(0);
            let q = quotas.get(&domain).copied().unwrap_or(0.0);
            alloc.insert(domain, if q > 0.0 { count } else { 0 });
        }
        return alloc;
    }

    // Determine effective budget for stratified quota allocation.
    let budget = match stage_cap {
        Some(cap) => cap.min(total_avail),
        None => {
            // strict_quotas == true with no explicit cap: find the largest total budget
            // supported by all positive-quota domains that have samples present.
            let active_domains: Vec<(DomainClass, usize, f64)> = DomainClass::ALL
                .into_iter()
                .filter_map(|d| {
                    let count = avail.get(&d).copied().unwrap_or(0);
                    let q = quotas.get(&d).copied().unwrap_or(0.0);
                    if count > 0 && q > 0.0 {
                        Some((d, count, q))
                    } else {
                        None
                    }
                })
                .collect();
            if active_domains.is_empty() {
                return alloc;
            }
            let active_q_sum: f64 = active_domains.iter().map(|(_, _, q)| *q).sum();
            let max_balanced = active_domains
                .iter()
                .map(|(_, count, q)| {
                    let norm_q = *q / active_q_sum;
                    (*count as f64) / norm_q
                })
                .fold(f64::INFINITY, f64::min);
            if max_balanced.is_finite() && max_balanced >= 1.0 {
                (max_balanced.floor() as usize).min(total_avail)
            } else {
                active_domains.len().min(total_avail)
            }
        }
    };

    if budget == 0 {
        return alloc;
    }

    // Renormalize quotas across active (positive-quota) domains for largest-remainder rounding.
    let positive_domains: Vec<DomainClass> = DomainClass::ALL
        .into_iter()
        .filter(|d| quotas.get(d).copied().unwrap_or(0.0) > 0.0)
        .collect();
    let active_domains_for_norm: Vec<DomainClass> = if strict_quotas && stage_cap.is_none() {
        positive_domains
            .iter()
            .copied()
            .filter(|d| avail.get(d).copied().unwrap_or(0) > 0)
            .collect()
    } else {
        positive_domains.clone()
    };

    let q_sum: f64 = active_domains_for_norm
        .iter()
        .map(|d| quotas.get(d).copied().unwrap_or(0.0))
        .sum();
    if q_sum <= 0.0 {
        return alloc;
    }

    // Step 1: Hamilton / largest-remainder quota targets.
    let mut targets: BTreeMap<DomainClass, usize> = BTreeMap::new();
    let mut remainders: Vec<(DomainClass, u64)> = Vec::new();
    let mut assigned = 0usize;

    for &domain in &active_domains_for_norm {
        let q = quotas.get(&domain).copied().unwrap_or(0.0) / q_sum;
        let exact = (budget as f64) * q;
        let floor_val = exact.floor() as usize;
        let rem_micros = ((exact - (floor_val as f64)) * 1_000_000.0).round() as u64;
        targets.insert(domain, floor_val);
        remainders.push((domain, rem_micros));
        assigned += floor_val;
    }

    remainders.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut leftover = budget.saturating_sub(assigned);
    for (domain, _) in remainders {
        if leftover == 0 {
            break;
        }
        *targets.entry(domain).or_insert(0) += 1;
        leftover -= 1;
    }

    // Step 2: Assign up to each domain's available count.
    let mut used = 0usize;
    for domain in DomainClass::ALL {
        let want = targets.get(&domain).copied().unwrap_or(0);
        let have = avail.get(&domain).copied().unwrap_or(0);
        let take = want.min(have);
        alloc.insert(domain, take);
        used += take;
    }

    // Step 3: If not strict_quotas, redistribute unused slots from under-supplied domains
    // deterministically to domains with surplus capacity proportional to quota weight.
    if !strict_quotas && used < budget {
        let mut remaining = budget - used;
        while remaining > 0 {
            let mut candidates: Vec<(DomainClass, u64)> = positive_domains
                .iter()
                .copied()
                .filter(|d| {
                    let cur = alloc.get(d).copied().unwrap_or(0);
                    let have = avail.get(d).copied().unwrap_or(0);
                    cur < have
                })
                .map(|d| (d, score_to_micros(quotas.get(&d).copied().unwrap_or(0.0))))
                .collect();
            if candidates.is_empty() {
                break;
            }
            // Prefer domains furthest below their quota share, then higher quota weight, then DomainClass order.
            candidates.sort_by(|a, b| {
                let cur_a = alloc.get(&a.0).copied().unwrap_or(0);
                let cur_b = alloc.get(&b.0).copied().unwrap_or(0);
                cur_a
                    .cmp(&cur_b)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| a.0.cmp(&b.0))
            });
            for (domain, _) in candidates {
                if remaining == 0 {
                    break;
                }
                let entry = alloc.entry(domain).or_insert(0);
                let have = avail.get(&domain).copied().unwrap_or(0);
                if *entry < have {
                    *entry += 1;
                    remaining -= 1;
                }
            }
        }
    }

    alloc
}

fn serialize_stage_jsonl(records: &[CurriculumRecord]) -> Result<Vec<u8>> {
    let mut buf = String::new();
    for rec in records {
        let line = serde_json::to_string(rec)
            .with_context(|| format!("failed to serialize curriculum record {}", rec.id))?;
        buf.push_str(&line);
        buf.push('\n');
    }
    Ok(buf.into_bytes())
}

fn compute_manifest_sha256(
    schema_version: &str,
    stages: &BTreeMap<CurriculumStage, StagePlan>,
    hygiene: &HygieneStats,
    effective_quotas: &BTreeMap<DomainClass, f64>,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(schema_version.as_bytes());
    hasher.update(b"\n");
    hasher.update(
        format!(
            "hygiene:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}\n",
            hygiene.input_samples,
            hygiene.emitted_samples,
            hygiene.removed_empty,
            hygiene.removed_scope,
            hygiene.removed_secret_rejected,
            hygiene.removed_refusal,
            hygiene.removed_low_quality,
            hygiene.removed_exact_dup,
            hygiene.removed_near_dup,
            hygiene.removed_quota_trimmed,
            hygiene.redacted_secret_matches,
            hygiene.redacted_samples,
            hygiene.pii_redactions,
            hygiene.thai_normalizations,
        )
        .as_bytes(),
    );
    for domain in DomainClass::ALL {
        let q = effective_quotas.get(&domain).copied().unwrap_or(0.0);
        hasher.update(format!("quota:{}={}\n", domain.as_str(), score_to_micros(q)).as_bytes());
    }
    for stage in CurriculumStage::ALL {
        if let Some(plan) = stages.get(&stage) {
            hasher.update(
                format!(
                    "stage:{}:{}:{}:{}\n",
                    stage.as_str(),
                    stage.shard_filename(),
                    plan.records.len(),
                    plan.shard_sha256
                )
                .as_bytes(),
            );
        }
    }
    hex::encode(hasher.finalize())
}

fn compute_manifest_sha256_from_entries(
    schema_version: &str,
    shards: &[ShardManifestEntry],
    hygiene: &HygieneStats,
    effective_quotas: &BTreeMap<DomainClass, f64>,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(schema_version.as_bytes());
    hasher.update(b"\n");
    hasher.update(
        format!(
            "hygiene:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}\n",
            hygiene.input_samples,
            hygiene.emitted_samples,
            hygiene.removed_empty,
            hygiene.removed_scope,
            hygiene.removed_secret_rejected,
            hygiene.removed_refusal,
            hygiene.removed_low_quality,
            hygiene.removed_exact_dup,
            hygiene.removed_near_dup,
            hygiene.removed_quota_trimmed,
            hygiene.redacted_secret_matches,
            hygiene.redacted_samples,
            hygiene.pii_redactions,
            hygiene.thai_normalizations,
        )
        .as_bytes(),
    );
    for domain in DomainClass::ALL {
        let q = effective_quotas.get(&domain).copied().unwrap_or(0.0);
        hasher.update(format!("quota:{}={}\n", domain.as_str(), score_to_micros(q)).as_bytes());
    }
    for stage in CurriculumStage::ALL {
        if let Some(entry) = shards.iter().find(|s| s.stage == stage) {
            hasher.update(
                format!(
                    "stage:{}:{}:{}:{}\n",
                    stage.as_str(),
                    entry.filename,
                    entry.sample_count,
                    entry.sha256
                )
                .as_bytes(),
            );
        }
    }
    hex::encode(hasher.finalize())
}

fn build_bilingual_summaries(
    stages: &BTreeMap<CurriculumStage, StagePlan>,
    hygiene: &HygieneStats,
    domain_totals: &BTreeMap<DomainClass, usize>,
    manifest_sha256: &str,
) -> (String, String) {
    let s1 = stages
        .get(&CurriculumStage::Stage1Foundation)
        .map_or(0, |s| s.records.len());
    let s2 = stages
        .get(&CurriculumStage::Stage2Intermediate)
        .map_or(0, |s| s.records.len());
    let s3 = stages
        .get(&CurriculumStage::Stage3AdvancedReasoning)
        .map_or(0, |s| s.records.len());
    let s4 = stages
        .get(&CurriculumStage::Stage4ExpertEdge)
        .map_or(0, |s| s.records.len());

    let en_cnt = domain_totals.get(&DomainClass::English).copied().unwrap_or(0);
    let th_cnt = domain_totals.get(&DomainClass::Thai).copied().unwrap_or(0);
    let bi_cnt = domain_totals
        .get(&DomainClass::Bilingual)
        .copied()
        .unwrap_or(0);
    let code_cnt = domain_totals.get(&DomainClass::Code).copied().unwrap_or(0);

    let short_hash = &manifest_sha256[..12.min(manifest_sha256.len())];

    let summary_en = format!(
        "Curriculum plan built {emitted}/{input} samples across 4 stages \
         [Stage1={s1}, Stage2={s2}, Stage3={s3}, Stage4={s4}] and domains \
         [English={en_cnt}, Thai={th_cnt}, Bilingual={bi_cnt}, Code={code_cnt}]. \
         Hygiene: exact_dup={exact_dup}, near_dup={near_dup}, secrets_redacted={sec_red}, \
         secrets_rejected={sec_rej}, low_quality={low_q}, scope_filtered={scope_rej}. \
         Manifest SHA-256 prefix: {short_hash}.",
        emitted = hygiene.emitted_samples,
        input = hygiene.input_samples,
        exact_dup = hygiene.removed_exact_dup,
        near_dup = hygiene.removed_near_dup,
        sec_red = hygiene.redacted_secret_matches,
        sec_rej = hygiene.removed_secret_rejected,
        low_q = hygiene.removed_low_quality,
        scope_rej = hygiene.removed_scope,
    );

    let summary_th = format!(
        "สร้างแผนหลักสูตรฝึกโมเดลจำนวน {emitted}/{input} ตัวอย่าง แบ่งเป็น 4 ระยะ \
         [พื้นฐาน={s1}, กลาง={s2}, ให้เหตุผลขั้นสูง={s3}, ผู้เชี่ยวชาญ={s4}] \
         จำแนกตามโดเมน [อังกฤษ={en_cnt}, ไทย={th_cnt}, สองภาษา={bi_cnt}, โค้ด={code_cnt}] \
         คัดกรองความปลอดภัยและคุณภาพ: ลบซ้ำตรงตัว={exact_dup}, ซ้ำใกล้เคียง={near_dup}, \
         ปิดบังความลับ={sec_red}, ปฏิเสธความลับ={sec_rej}, คุณภาพต่ำ={low_q}, นอกขอบเขตสิทธิ์={scope_rej} \
         รหัสตรวจสอบ Manifest SHA-256: {short_hash}",
        emitted = hygiene.emitted_samples,
        input = hygiene.input_samples,
        exact_dup = hygiene.removed_exact_dup,
        near_dup = hygiene.removed_near_dup,
        sec_red = hygiene.redacted_secret_matches,
        sec_rej = hygiene.removed_secret_rejected,
        low_q = hygiene.removed_low_quality,
        scope_rej = hygiene.removed_scope,
    );

    (summary_en, summary_th)
}

/// Runs the mandatory safety & hygiene pipeline, difficulty scoring, 4-stage classification,
/// and stratified domain-quota balancing to produce a deterministic [`CurriculumPlan`].
pub fn build_curriculum_plan(
    samples: &[CurriculumSample],
    cfg: &CurriculumConfig,
) -> Result<CurriculumPlan> {
    let effective_quotas = cfg.validate()?;

    // Fail-closed scope isolation via shared token scope narrowing.
    let effective_scopes =
        narrow_scopes(cfg.requested_scope.as_deref(), cfg.allowed_scopes.as_deref())?;

    let mut hygiene = HygieneStats {
        input_samples: samples.len(),
        ..Default::default()
    };

    let mut exact_seen: BTreeSet<String> = BTreeSet::new();
    let mut normalized_seen: BTreeSet<String> = BTreeSet::new();
    let mut simhash_dedup =
        dedup::Deduplicator::new(false, cfg.enable_near_dedup, cfg.near_dedup_threshold);

    let mut stage_buckets: BTreeMap<CurriculumStage, BTreeMap<DomainClass, Vec<CurriculumRecord>>> =
        BTreeMap::new();
    for stage in CurriculumStage::ALL {
        let mut by_domain = BTreeMap::new();
        for domain in DomainClass::ALL {
            by_domain.insert(domain, Vec::new());
        }
        stage_buckets.insert(stage, by_domain);
    }

    for sample in samples {
        // 1. Fail-closed scope check.
        if let Some(allowed) = &effective_scopes {
            if !scope_matches_allowlist(sample.scope.as_deref(), allowed) {
                hygiene.removed_scope += 1;
                continue;
            }
        }

        // 2. Unicode NFC & Thai normalization.
        let (mut prompt, p_fixes) =
            normalize::clean_text(&sample.prompt, cfg.normalize_unicode, cfg.normalize_thai);
        let (mut completion, c_fixes) =
            normalize::clean_text(&sample.completion, cfg.normalize_unicode, cfg.normalize_thai);
        hygiene.thai_normalizations += p_fixes + c_fixes;

        // 3. Mandatory secret redaction across prompt, completion, and metadata (+ optional reject gate).
        let (red_prompt, p_sec) = redact::redact_secrets(&prompt);
        let (red_completion, c_sec) = redact::redact_secrets(&completion);
        let mut clean_metadata = BTreeMap::new();
        let mut meta_sec = 0usize;
        for (k, v) in &sample.metadata {
            let (rv, n) = redact::redact_secrets(v);
            meta_sec += n;
            clean_metadata.insert(k.clone(), rv);
        }
        let total_sec = p_sec + c_sec + meta_sec;
        if total_sec > 0 {
            if cfg.reject_on_secret {
                hygiene.removed_secret_rejected += 1;
                continue;
            }
            hygiene.redacted_secret_matches += total_sec;
            hygiene.redacted_samples += 1;
        }
        prompt = red_prompt;
        completion = red_completion;

        // 4. Optional PII scrubbing.
        let mut pii_scrubbed = 0usize;
        if cfg.scrub_pii {
            let (sp, pn) = redact::scrub_pii(&prompt);
            let (sc, cn) = redact::scrub_pii(&completion);
            prompt = sp;
            completion = sc;
            pii_scrubbed = pn + cn;
            for v in clean_metadata.values_mut() {
                let (sv, mn) = redact::scrub_pii(v);
                *v = sv;
                pii_scrubbed += mn;
            }
            hygiene.pii_redactions += pii_scrubbed;
        }

        // 5. Empty check after cleaning/redaction.
        if prompt.trim().is_empty() || completion.trim().is_empty() {
            hygiene.removed_empty += 1;
            continue;
        }

        // 6. Refusal gate.
        if cfg.drop_refusals && quality::is_refusal(&completion) {
            hygiene.removed_refusal += 1;
            continue;
        }

        // 7. Repetition & quality floor gate.
        let rep_ratio = quality::repetition_ratio(&completion);
        let computed_quality = sanitize_unit_score(quality::score_pair(&prompt, &completion));
        let quality_score = round_6(
            sample
                .quality_score
                .filter(|v| v.is_finite())
                .map(sanitize_unit_score)
                .unwrap_or(computed_quality),
        );
        if (cfg.max_repetition_ratio > 0.0
            && rep_ratio.is_finite()
            && rep_ratio > cfg.max_repetition_ratio)
            || quality_score < cfg.min_quality_score
        {
            hygiene.removed_low_quality += 1;
            continue;
        }

        // 8. Exact & normalized near-duplicate elimination (`sha256` normalized key + optional SimHash).
        let exact_key = dedup::exact_hash(&prompt, &completion);
        if !exact_seen.insert(exact_key) {
            hygiene.removed_exact_dup += 1;
            continue;
        }

        let norm_key = normalized_sha256(&prompt, &completion);
        if !normalized_seen.insert(norm_key.clone()) {
            hygiene.removed_near_dup += 1;
            continue;
        }

        if cfg.enable_near_dedup
            && simhash_dedup.check_and_insert(&prompt, &completion)
                != dedup::DedupDecision::Keep
        {
            hygiene.removed_near_dup += 1;
            continue;
        }

        // 9. Deterministic difficulty scoring & 4-stage assignment.
        let cleaned_sample = CurriculumSample {
            id: sample.id.clone(),
            prompt: prompt.clone(),
            completion: completion.clone(),
            source: sample.source.clone(),
            session: sample.session.clone(),
            scope: sample.scope.clone(),
            quality_score: Some(quality_score),
            metadata: clean_metadata.clone(),
        };
        let difficulty =
            score_sample_difficulty_with_thresholds(&cleaned_sample, &cfg.stage_thresholds);
        let stage = difficulty.stage;
        let domain = difficulty.domain;

        let record = CurriculumRecord {
            id: sample.id.clone(),
            prompt,
            completion,
            stage,
            domain,
            difficulty,
            quality_score,
            normalized_sha256: norm_key,
            secrets_redacted: total_sec,
            pii_scrubbed,
            source: sample.source.clone(),
            session: sample.session.clone(),
            scope: sample.scope.clone(),
            metadata: clean_metadata,
        };

        if let Some(domain_map) = stage_buckets.get_mut(&stage) {
            if let Some(vec) = domain_map.get_mut(&domain) {
                vec.push(record);
            }
        }
    }

    // 10. Stratified domain-quota balancing per stage with deterministic ordering.
    let mut stages: BTreeMap<CurriculumStage, StagePlan> = BTreeMap::new();
    let mut domain_totals: BTreeMap<DomainClass, usize> = DomainClass::ALL
        .into_iter()
        .map(|d| (d, 0usize))
        .collect();

    for stage in CurriculumStage::ALL {
        let mut by_domain = stage_buckets.remove(&stage).unwrap_or_default();
        let mut avail = BTreeMap::new();

        for domain in DomainClass::ALL {
            let bucket = by_domain.entry(domain).or_default();
            // Selection priority: highest quality first, then higher difficulty, then deterministic hash & id.
            bucket.sort_by(|a, b| {
                score_to_micros(b.quality_score)
                    .cmp(&score_to_micros(a.quality_score))
                    .then_with(|| {
                        score_to_micros(b.difficulty.score)
                            .cmp(&score_to_micros(a.difficulty.score))
                    })
                    .then_with(|| a.normalized_sha256.cmp(&b.normalized_sha256))
                    .then_with(|| a.id.cmp(&b.id))
            });
            avail.insert(domain, bucket.len());
        }

        let stage_cap = cfg.stage_caps.get(&stage).copied().or(cfg.max_samples_per_stage);
        let allocations =
            allocate_domain_counts(&avail, &effective_quotas, stage_cap, cfg.strict_quotas);

        let mut selected = Vec::new();
        let mut domain_counts: BTreeMap<DomainClass, usize> = DomainClass::ALL
            .into_iter()
            .map(|d| (d, 0usize))
            .collect();

        for domain in DomainClass::ALL {
            let take = allocations.get(&domain).copied().unwrap_or(0);
            let bucket = by_domain.remove(&domain).unwrap_or_default();
            let trimmed = bucket.len().saturating_sub(take);
            hygiene.removed_quota_trimmed += trimmed;
            domain_counts.insert(domain, take);
            *domain_totals.entry(domain).or_insert(0) += take;
            selected.extend(bucket.into_iter().take(take));
        }

        // Emission order within a stage: ascending difficulty (curriculum progression),
        // tie-breaking deterministically by domain, normalized_sha256, and id.
        selected.sort_by(|a, b| {
            score_to_micros(a.difficulty.score)
                .cmp(&score_to_micros(b.difficulty.score))
                .then_with(|| a.domain.cmp(&b.domain))
                .then_with(|| a.normalized_sha256.cmp(&b.normalized_sha256))
                .then_with(|| a.id.cmp(&b.id))
        });

        let (avg_difficulty, avg_quality) = if selected.is_empty() {
            (0.0, 0.0)
        } else {
            let n = selected.len() as f64;
            let diff_sum: f64 = selected.iter().map(|r| r.difficulty.score).sum();
            let qual_sum: f64 = selected.iter().map(|r| r.quality_score).sum();
            (round_6(diff_sum / n), round_6(qual_sum / n))
        };

        let shard_bytes = serialize_stage_jsonl(&selected)?;
        let shard_sha256 = sha256_hex(&shard_bytes);
        hygiene.emitted_samples += selected.len();

        stages.insert(
            stage,
            StagePlan {
                stage,
                records: selected,
                domain_counts,
                avg_difficulty,
                avg_quality,
                shard_sha256,
            },
        );
    }

    let manifest_sha256 = compute_manifest_sha256(
        CURRICULUM_SCHEMA_VERSION,
        &stages,
        &hygiene,
        &effective_quotas,
    );
    let (summary_en, summary_th) =
        build_bilingual_summaries(&stages, &hygiene, &domain_totals, &manifest_sha256);

    Ok(CurriculumPlan {
        schema_version: CURRICULUM_SCHEMA_VERSION.to_string(),
        stages,
        hygiene,
        domain_totals,
        effective_quotas,
        manifest_sha256,
        summary_en,
        summary_th,
    })
}

/// Atomically exports all four curriculum stage JSONL shards (`stage1_foundation.jsonl` ..
/// `stage4_expert.jsonl`) and `curriculum_manifest.json` with per-shard SHA-256 checksums
/// and bilingual EN+TH summaries.
pub fn export_curriculum_shards(
    plan: &CurriculumPlan,
    out_dir: &Path,
) -> Result<CurriculumManifest> {
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create curriculum output dir {}", out_dir.display()))?;

    let mut shards = Vec::with_capacity(CurriculumStage::ALL.len());
    for stage in CurriculumStage::ALL {
        let stage_plan = plan
            .stages
            .get(&stage)
            .ok_or_else(|| anyhow!("curriculum plan is missing stage {}", stage.as_str()))?;
        let filename = stage.shard_filename().to_string();
        let shard_bytes = serialize_stage_jsonl(&stage_plan.records)?;
        let sha256 = sha256_hex(&shard_bytes);
        let shard_path = out_dir.join(&filename);
        atomic_write(&shard_path, &shard_bytes)?;

        shards.push(ShardManifestEntry {
            stage,
            filename,
            title_en: stage.label_en().to_string(),
            title_th: stage.label_th().to_string(),
            sample_count: stage_plan.records.len(),
            byte_size: shard_bytes.len(),
            sha256,
            avg_difficulty: stage_plan.avg_difficulty,
            avg_quality: stage_plan.avg_quality,
            domain_counts: stage_plan.domain_counts.clone(),
        });
    }

    let recomputed_manifest_sha256 = compute_manifest_sha256_from_entries(
        &plan.schema_version,
        &shards,
        &plan.hygiene,
        &plan.effective_quotas,
    );

    let manifest = CurriculumManifest {
        schema_version: plan.schema_version.clone(),
        manifest_sha256: recomputed_manifest_sha256,
        total_input_samples: plan.hygiene.input_samples,
        total_emitted_samples: plan.hygiene.emitted_samples,
        hygiene: plan.hygiene.clone(),
        domain_totals: plan.domain_totals.clone(),
        effective_quotas: plan.effective_quotas.clone(),
        shards,
        summary_en: plan.summary_en.clone(),
        summary_th: plan.summary_th.clone(),
    };

    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .context("failed to serialize curriculum_manifest.json")?;
    atomic_write(&out_dir.join("curriculum_manifest.json"), &manifest_bytes)?;

    Ok(manifest)
}

/// Reads `curriculum_manifest.json` from `out_dir` and verifies every shard's presence,
/// byte length, JSONL record count, SHA-256 digest, and the overall `manifest_sha256`.
pub fn verify_curriculum_export(out_dir: &Path) -> Result<CurriculumManifest> {
    let manifest_path = out_dir.join("curriculum_manifest.json");
    let raw = fs::read_to_string(&manifest_path)
        .with_context(|| format!("failed to read {}", manifest_path.display()))?;
    let manifest: CurriculumManifest = serde_json::from_str(&raw)
        .with_context(|| format!("invalid JSON in {}", manifest_path.display()))?;

    if manifest.shards.len() != CurriculumStage::ALL.len() {
        bail!(
            "expected {} curriculum shards, found {}",
            CurriculumStage::ALL.len(),
            manifest.shards.len()
        );
    }

    for entry in &manifest.shards {
        let expected_name = entry.stage.shard_filename();
        if entry.filename != expected_name {
            bail!(
                "shard filename mismatch for {}: expected {}, got {}",
                entry.stage.as_str(),
                expected_name,
                entry.filename
            );
        }
        let shard_path = out_dir.join(&entry.filename);
        let bytes = fs::read(&shard_path)
            .with_context(|| format!("missing curriculum shard {}", shard_path.display()))?;
        if bytes.len() != entry.byte_size {
            bail!(
                "byte size mismatch for {}: manifest={}, actual={}",
                entry.filename,
                entry.byte_size,
                bytes.len()
            );
        }
        let actual_sha = sha256_hex(&bytes);
        if actual_sha != entry.sha256 {
            bail!(
                "SHA-256 mismatch for {}: manifest={}, actual={}",
                entry.filename,
                entry.sha256,
                actual_sha
            );
        }
        let text = std::str::from_utf8(&bytes)
            .with_context(|| format!("non-UTF-8 shard {}", entry.filename))?;
        let mut parsed_count = 0usize;
        for (idx, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let rec: CurriculumRecord = serde_json::from_str(line).with_context(|| {
                format!("invalid JSONL record at {}:{}", entry.filename, idx + 1)
            })?;
            if rec.stage != entry.stage {
                bail!(
                    "record {} in {} has mismatched stage {:?}",
                    rec.id,
                    entry.filename,
                    rec.stage
                );
            }
            parsed_count += 1;
        }
        if parsed_count != entry.sample_count {
            bail!(
                "record count mismatch for {}: manifest={}, actual={}",
                entry.filename,
                entry.sample_count,
                parsed_count
            );
        }
    }

    let expected_manifest_sha = compute_manifest_sha256_from_entries(
        &manifest.schema_version,
        &manifest.shards,
        &manifest.hygiene,
        &manifest.effective_quotas,
    );
    if expected_manifest_sha != manifest.manifest_sha256 {
        bail!(
            "manifest_sha256 mismatch: manifest={}, recomputed={}",
            manifest.manifest_sha256,
            expected_manifest_sha
        );
    }

    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_sha256_collapses_case_punctuation_and_thai_zero_width() {
        let a = normalized_sha256(
            "  Explain **B-Tree** indexing! ",
            "ระบบ\u{200B}ฐานข้อมูล   ทำงานเร็วขึ้น.",
        );
        let b = normalized_sha256("explain b-tree indexing", "ระบบฐานข้อมูล ทำงานเร็วขึ้น");
        assert_eq!(a, b);
        assert_eq!(a.len(), 64);
        assert_ne!(
            normalized_sha256("a b", "c"),
            normalized_sha256("a", "b c")
        );
    }

    #[test]
    fn domain_classification_distinguishes_all_four_classes() {
        assert_eq!(
            classify_domain(
                "What is photosynthesis?",
                "Plants convert sunlight into chemical energy."
            ),
            DomainClass::English
        );
        assert_eq!(
            classify_domain(
                "อธิบายหลักการทำงานของระบบฐานข้อมูลเชิงสัมพันธ์",
                "ระบบฐานข้อมูลเชิงสัมพันธ์เก็บข้อมูลในรูปแบบตารางที่เชื่อมโยงกันด้วยคีย์หลักและคีย์นอก"
            ),
            DomainClass::Thai
        );
        assert_eq!(
            classify_domain(
                "Compare B-Tree and LSM-Tree indexing strategies in storage engines.",
                "เปรียบเทียบดัชนีแบบ B-Tree และ LSM-Tree ในระบบจัดเก็บข้อมูล โดยพิจารณาความเร็วในการอ่านและเขียน"
            ),
            DomainClass::Bilingual
        );
        assert_eq!(
            classify_domain(
                "Write a checked factorial helper in Rust.",
                "```rust\npub fn factorial(n: u64) -> Option<u64> {\n    (1..=n).try_fold(1u64, |acc, x| acc.checked_mul(x))\n}\n```"
            ),
            DomainClass::Code
        );
    }

    #[test]
    fn difficulty_monotonicity_from_trivial_to_expert() {
        let trivial = CurriculumSample::new(
            "trivial-1",
            "What is the capital of Thailand?",
            "The capital of Thailand is Bangkok.",
        );
        let expert = CurriculumSample::new(
            "expert-1",
            "Design a lock-striped Rust LRU cache with bounded memory invariants, analyze worst-case time complexity, and prove deadlock freedom across edge cases.",
            "## Architecture & Invariants\n\n\
             1. First, partition keys across power-of-two shards because independent mutexes reduce contention under concurrent workloads.\n\
             2. Second, maintain an intrusive doubly-linked list per shard; therefore, lookup, promotion, and eviction run in O(1) worst-case time.\n\
             3. Third, never acquire two shard locks simultaneously; consequently, a circular wait cycle is impossible, which prevents deadlock.\n\n\
             However, if a key's serialized size exceeds the shard byte cap, reject insertion cleanly as an edge case instead of evicting the entire shard.\n\n\
             ```rust\n\
             pub struct Shard<K, V> {\n\
                 pub capacity: usize,\n\
                 pub entries: std::collections::BTreeMap<K, V>,\n\
             }\n\
             impl<K: Ord, V> Shard<K, V> {\n\
                 pub fn insert(&mut self, key: K, val: V) -> Option<V> {\n\
                     self.entries.insert(key, val)\n\
                 }\n\
             }\n\
             ```",
        );

        let d_trivial = score_sample_difficulty(&trivial);
        let d_expert = score_sample_difficulty(&expert);

        assert_eq!(d_trivial.stage, CurriculumStage::Stage1Foundation);
        assert_eq!(d_expert.stage, CurriculumStage::Stage4ExpertEdge);
        assert!(d_expert.score > d_trivial.score + 0.5);
        assert!(d_expert.code_markers >= 4);
        assert!(d_expert.reasoning_step_markers >= 4);
        assert!(d_expert.causal_connectors >= 4);
    }

    #[test]
    fn config_validation_rejects_invalid_thresholds_and_quotas() {
        let cfg = CurriculumConfig {
            stage_thresholds: StageThresholds {
                stage2_min: 0.60,
                stage3_min: 0.50,
                stage4_min: 0.80,
            },
            ..Default::default()
        };
        assert!(cfg.validate().is_err());

        let mut cfg2 = CurriculumConfig::default();
        cfg2.domain_quotas.insert(DomainClass::English, -0.1);
        assert!(cfg2.validate().is_err());

        let cfg3 = CurriculumConfig {
            min_quality_score: f64::NAN,
            ..Default::default()
        };
        assert!(cfg3.validate().is_err());
    }

    #[test]
    fn scope_isolation_fails_closed_for_unauthorized_and_unscoped_samples() {
        let mut s_allowed = CurriculumSample::new(
            "s-allowed",
            "Explain how Rust ownership prevents double free errors.",
            "Rust tracks a single owner per heap allocation, because dropping a value occurs deterministically when its owning scope exits.",
        );
        s_allowed.scope = Some("team-alpha".to_string());

        let mut s_other = CurriculumSample::new(
            "s-other",
            "Explain how PostgreSQL MVCC handles concurrent readers.",
            "MVCC retains row versions so readers do not block writers, therefore consistent snapshots remain fast under load.",
        );
        s_other.scope = Some("team-beta".to_string());

        let s_missing = CurriculumSample::new(
            "s-missing",
            "Explain how TCP congestion control adapts window size.",
            "Slow start grows the congestion window exponentially until packet loss triggers multiplicative decrease.",
        );

        let cfg = CurriculumConfig {
            allowed_scopes: Some(vec!["team-alpha".to_string()]),
            ..Default::default()
        };
        let plan = build_curriculum_plan(&[s_allowed.clone(), s_other.clone(), s_missing], &cfg)
            .expect("allowed scope build succeeds");
        assert_eq!(plan.hygiene.emitted_samples, 1);
        assert_eq!(plan.hygiene.removed_scope, 2);

        // Requesting a scope outside allowed_scopes must fail closed with an error.
        let forbidden_cfg = CurriculumConfig {
            requested_scope: Some("team-beta".to_string()),
            allowed_scopes: Some(vec!["team-alpha".to_string()]),
            ..Default::default()
        };
        let err = build_curriculum_plan(&[s_allowed, s_other], &forbidden_cfg).unwrap_err();
        assert!(err.to_string().contains("forbidden scope"));
    }
}
