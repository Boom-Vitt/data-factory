//! Phase 64: Dynamic Synonym & Domain Glossary Auto-Expansion Engine.
//!
//! Provides a Pure Rust bilingual (EN + TH) domain glossary, acronym expansion,
//! and corpus auto-mining engine with:
//! - Optional atomic persistence under `<store>/brain/glossary.json`.
//! - Curated built-in bilingual technical glossary (`k8s↔kubernetes`,
//!   `pg↔postgresql↔ฐานข้อมูล`, `auth↔authentication↔ยืนยันตัวตน`,
//!   `llm↔โมเดลภาษา`, `rag↔ค้นคืนข้อมูล`, `ci↔continuous integration`,
//!   `pr↔pull request`, and 40+ additional engineering groups).
//! - Corpus auto-mining (`mine_glossary_candidates`) extracting inline
//!   parenthetical definitions (`"Foo Bar (FB)"`, `"ความจำระยะสั้น (working memory)"`)
//!   and explicit definitions (`"API = Application Programming Interface"`).
//! - Query expansion (`expand_query_with_glossary`) integrated with Phase 63
//!   (`crate::rag::thai_morph::segment_thai_en`), enforcing strict `max_expansions`
//!   query-drift caps, per-hop weight decay (`1.0` original -> `0.65` direct alias),
//!   explicit provenance tagging (`Builtin`, `Mined`, `UserCustom`), secret redaction
//!   (`crate::redact::redact_secrets`), deterministic ordering (`BTreeMap`/`BTreeSet`),
//!   and fail-closed scope isolation (`crate::brain::tokens::narrow_scopes`).

use crate::brain::tokens::narrow_scopes;
use crate::config::{atomic_write, StorePaths};
use crate::rag::thai_morph::{normalize_thai_en_text, segment_thai_en};
use crate::redact::redact_secrets;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

/// Current on-disk JSON schema version for `<store>/brain/glossary.json`.
pub const GLOSSARY_SCHEMA_VERSION: u32 = 1;

/// Maximum glossary file size accepted from disk (8 MiB).
const MAX_GLOSSARY_FILE_BYTES: u64 = 8 * 1024 * 1024;

/// Maximum characters allowed for a single glossary term or alias.
const MAX_TERM_CHARS: usize = 96;

/// Default weight assigned to original query terms (hop 0).
pub const DEFAULT_ORIGINAL_WEIGHT: f64 = 1.0;

/// Default per-hop weight decay multiplier (`1.0` -> `0.65` for direct aliases).
pub const DEFAULT_HOP_DECAY: f64 = 0.65;

/// Default maximum expansion terms added beyond original query terms.
pub const DEFAULT_MAX_EXPANSIONS: usize = 12;

/// Canonical storage path for persisted dynamic glossary entries:
/// `<store>/brain/glossary.json`.
pub fn glossary_path(paths: &StorePaths) -> PathBuf {
    paths.brain.join("glossary.json")
}

/// Origin provenance of a glossary entry or expanded query term.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlossaryProvenance {
    /// Custom user-supplied domain term (highest precedence on tie).
    UserCustom,
    /// Automatically mined from corpus inline definitions.
    Mined,
    /// Curated built-in bilingual technical glossary entry.
    Builtin,
}

fn default_confidence() -> f64 {
    1.0
}

/// A single glossary equivalence group linking a canonical term with its aliases.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlossaryEntry {
    pub canonical: String,
    pub aliases: Vec<String>,
    pub provenance: GlossaryProvenance,
    /// Optional namespace scope for fail-closed tenant/guest isolation.
    /// `None` is only visible to unrestricted callers (or for `Builtin` entries);
    /// scoped guests strictly see entries matching their narrowed allowlist.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description_en: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description_th: Option<String>,
}

/// On-disk persisted glossary document (`<store>/brain/glossary.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlossaryStore {
    pub schema_version: u32,
    pub entries: Vec<GlossaryEntry>,
}

impl Default for GlossaryStore {
    fn default() -> Self {
        Self {
            schema_version: GLOSSARY_SCHEMA_VERSION,
            entries: Vec::new(),
        }
    }
}

/// Configuration controlling query-drift limits and hop-decay scoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlossaryExpandConfig {
    /// Hard upper bound on added expansion terms beyond original query terms.
    pub max_expansions: usize,
    /// Weight assigned to original query terms (default `1.0`).
    pub original_weight: f64,
    /// Multiplicative weight decay per expansion hop (default `0.65`).
    pub hop_decay: f64,
    /// Maximum expansion hops (clamped to `1..=2`; default `1`).
    pub max_hops: u8,
    /// Whether to include the built-in bilingual technical glossary (default `true`).
    pub include_builtin: bool,
}

impl Default for GlossaryExpandConfig {
    fn default() -> Self {
        Self {
            max_expansions: DEFAULT_MAX_EXPANSIONS,
            original_weight: DEFAULT_ORIGINAL_WEIGHT,
            hop_decay: DEFAULT_HOP_DECAY,
            max_hops: 1,
            include_builtin: true,
        }
    }
}

/// A weighted term emitted by [`expand_query_with_glossary`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpandedTerm {
    pub term: String,
    pub weight: f64,
    pub hop: u8,
    pub provenance: GlossaryProvenance,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_term: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
}

/// Full deterministic result of glossary-based query expansion with bilingual diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryExpansionResult {
    pub redacted_query: String,
    pub original_terms: Vec<String>,
    pub expanded_terms: Vec<ExpandedTerm>,
    pub all_terms: Vec<ExpandedTerm>,
    pub truncated_by_drift_cap: bool,
    pub redacted_secret_count: usize,
    pub summary_en: String,
    pub summary_th: String,
}

struct BuiltinGlossarySeed {
    canonical: &'static str,
    aliases: &'static [&'static str],
    desc_en: &'static str,
    desc_th: &'static str,
}

/// Curated built-in bilingual technical glossary covering cloud, databases,
/// security, AI/LLM/RAG, DevOps, and Second Brain terminology.
const BUILTIN_GLOSSARY_SEEDS: &[BuiltinGlossarySeed] = &[
    BuiltinGlossarySeed {
        canonical: "kubernetes",
        aliases: &["k8s", "คูเบอร์เนติส", "คลัสเตอร์"],
        desc_en: "Container orchestration platform",
        desc_th: "ระบบจัดการคอนเทนเนอร์คูเบอร์เนติส",
    },
    BuiltinGlossarySeed {
        canonical: "postgresql",
        aliases: &["pg", "postgres", "ฐานข้อมูล"],
        desc_en: "PostgreSQL relational database",
        desc_th: "ฐานข้อมูลเชิงสัมพันธ์ PostgreSQL",
    },
    BuiltinGlossarySeed {
        canonical: "database",
        aliases: &["db", "rdbms", "ฐานข้อมูล", "ดาต้าเบส"],
        desc_en: "Structured database storage",
        desc_th: "ระบบฐานข้อมูล",
    },
    BuiltinGlossarySeed {
        canonical: "authentication",
        aliases: &["auth", "authorization", "ยืนยันตัวตน", "ล็อกอิน"],
        desc_en: "Identity verification and access auth",
        desc_th: "การยืนยันตัวตนและสิทธิ์การเข้าถึง",
    },
    BuiltinGlossarySeed {
        canonical: "llm",
        aliases: &["large language model", "โมเดลภาษา", "เอไอ"],
        desc_en: "Large Language Model",
        desc_th: "โมเดลภาษาขนาดใหญ่",
    },
    BuiltinGlossarySeed {
        canonical: "rag",
        aliases: &[
            "retrieval augmented generation",
            "ค้นคืนข้อมูล",
            "ระบบค้นหา",
        ],
        desc_en: "Retrieval-Augmented Generation",
        desc_th: "การค้นคืนข้อมูลเพื่อช่วยสร้างคำตอบ",
    },
    BuiltinGlossarySeed {
        canonical: "continuous integration",
        aliases: &["ci", "บูรณาการต่อเนื่อง", "ไปป์ไลน์"],
        desc_en: "Automated build and test integration",
        desc_th: "การรวมโค้ดและทดสอบอัตโนมัติต่อเนื่อง",
    },
    BuiltinGlossarySeed {
        canonical: "continuous deployment",
        aliases: &["cd", "continuous delivery", "ดีพลอยอัตโนมัติ"],
        desc_en: "Automated software delivery and deployment",
        desc_th: "การส่งมอบและดีพลอยซอฟต์แวร์อัตโนมัติ",
    },
    BuiltinGlossarySeed {
        canonical: "pull request",
        aliases: &["pr", "merge request", "mr", "รวมโค้ด"],
        desc_en: "Code review and branch merge proposal",
        desc_th: "คำขอตรวจสอบและรวมโค้ดเข้าสู่แบรนช์หลัก",
    },
    BuiltinGlossarySeed {
        canonical: "application programming interface",
        aliases: &["api", "เอพีไอ", "เอ็นด์พอยต์"],
        desc_en: "Software programming interface",
        desc_th: "ส่วนเชื่อมต่อโปรแกรมประยุกต์",
    },
    BuiltinGlossarySeed {
        canonical: "artificial intelligence",
        aliases: &["ai", "ปัญญาประดิษฐ์", "เอไอ"],
        desc_en: "Artificial intelligence systems",
        desc_th: "ระบบปัญญาประดิษฐ์",
    },
    BuiltinGlossarySeed {
        canonical: "machine learning",
        aliases: &["ml", "การเรียนรู้ของเครื่อง"],
        desc_en: "Statistical and neural machine learning",
        desc_th: "การเรียนรู้ของเครื่อง",
    },
    BuiltinGlossarySeed {
        canonical: "working memory",
        aliases: &["wm", "ความจำระยะสั้น"],
        desc_en: "Active short-term working memory",
        desc_th: "ความจำระยะสั้นสำหรับงานปัจจุบัน",
    },
    BuiltinGlossarySeed {
        canonical: "long term memory",
        aliases: &["ltm", "ความจำระยะยาว", "ความจำ"],
        desc_en: "Persistent long-term memory store",
        desc_th: "ความจำระยะยาวของระบบสมองที่สอง",
    },
    BuiltinGlossarySeed {
        canonical: "knowledge graph",
        aliases: &["kg", "graphrag", "กราฟความรู้"],
        desc_en: "Entity-relation knowledge graph",
        desc_th: "กราฟความรู้เชื่อมโยงความสัมพันธ์ข้อมูล",
    },
    BuiltinGlossarySeed {
        canonical: "json web token",
        aliases: &["jwt", "โทเคน", "โทเค็น"],
        desc_en: "Signed JSON Web Token credential",
        desc_th: "โทเคนยืนยันตัวตนมาตรฐาน JWT",
    },
    BuiltinGlossarySeed {
        canonical: "single sign on",
        aliases: &["sso", "ล็อกอินครั้งเดียว"],
        desc_en: "Unified Single Sign-On authentication",
        desc_th: "ระบบเข้าสู่ระบบครั้งเดียวสำหรับหลายบริการ",
    },
    BuiltinGlossarySeed {
        canonical: "role based access control",
        aliases: &["rbac", "สิทธิ์การเข้าถึง"],
        desc_en: "Role-Based Access Control",
        desc_th: "การควบคุมสิทธิ์ตามบทบาท",
    },
    BuiltinGlossarySeed {
        canonical: "transport layer security",
        aliases: &["tls", "ssl", "https", "เข้ารหัส"],
        desc_en: "Encrypted network transport",
        desc_th: "การเข้ารหัสการเชื่อมต่อเครือข่าย",
    },
    BuiltinGlossarySeed {
        canonical: "graphics processing unit",
        aliases: &["gpu", "cuda", "การ์ดจอ"],
        desc_en: "GPU compute accelerator",
        desc_th: "หน่วยประมวลผลกราฟิกและการ์ดจอ",
    },
    BuiltinGlossarySeed {
        canonical: "central processing unit",
        aliases: &["cpu", "ซีพียู"],
        desc_en: "Central processor",
        desc_th: "หน่วยประมวลผลกลาง",
    },
    BuiltinGlossarySeed {
        canonical: "memory",
        aliases: &["ram", "หน่วยความจำ", "ความจำ"],
        desc_en: "System or brain memory",
        desc_th: "หน่วยความจำและระบบความจำ",
    },
    BuiltinGlossarySeed {
        canonical: "kv cache",
        aliases: &["kv", "cache", "แคช"],
        desc_en: "Key-Value cache for fast inference/lookup",
        desc_th: "หน่วยความจำแคชแบบคีย์-แวลู",
    },
    BuiltinGlossarySeed {
        canonical: "model context protocol",
        aliases: &["mcp", "โปรโตคอลบริบท"],
        desc_en: "Model Context Protocol for AI tool integration",
        desc_th: "โปรโตคอลเชื่อมต่อเครื่องมือและบริบทของเอไอ",
    },
    BuiltinGlossarySeed {
        canonical: "command line interface",
        aliases: &["cli", "คำสั่ง"],
        desc_en: "Terminal command-line interface",
        desc_th: "ส่วนติดต่อแบบบรรทัดคำสั่ง",
    },
    BuiltinGlossarySeed {
        canonical: "software development kit",
        aliases: &["sdk", "ชุดพัฒนาซอฟต์แวร์"],
        desc_en: "Developer SDK libraries and tools",
        desc_th: "ชุดเครื่องมือพัฒนาซอฟต์แวร์",
    },
    BuiltinGlossarySeed {
        canonical: "structured query language",
        aliases: &["sql", "sqlite", "ฐานข้อมูล"],
        desc_en: "SQL database query language",
        desc_th: "ภาษาคิวรีฐานข้อมูล SQL",
    },
    BuiltinGlossarySeed {
        canonical: "object relational mapping",
        aliases: &["orm"],
        desc_en: "Object-Relational Mapping layer",
        desc_th: "ชั้นเชื่อมโยงอ็อบเจกต์กับฐานข้อมูล",
    },
    BuiltinGlossarySeed {
        canonical: "out of memory",
        aliases: &["oom", "หน่วยความจำเต็ม"],
        desc_en: "Out-of-memory failure condition",
        desc_th: "ข้อผิดพลาดหน่วยความจำเต็ม",
    },
    BuiltinGlossarySeed {
        canonical: "root cause analysis",
        aliases: &["rca", "สาเหตุ", "วิเคราะห์"],
        desc_en: "Incident root cause analysis",
        desc_th: "การวิเคราะห์สาเหตุรากเหง้าของปัญหา",
    },
    BuiltinGlossarySeed {
        canonical: "service level agreement",
        aliases: &["sla", "ความพร้อมใช้งาน"],
        desc_en: "Uptime and reliability SLA target",
        desc_th: "ข้อตกลงระดับความพร้อมใช้งานของบริการ",
    },
    BuiltinGlossarySeed {
        canonical: "site reliability engineering",
        aliases: &["sre", "ความเสถียร"],
        desc_en: "Site reliability and operations engineering",
        desc_th: "วิศวกรรมความเสถียรของระบบ",
    },
    BuiltinGlossarySeed {
        canonical: "time to live",
        aliases: &["ttl", "หมดเวลา"],
        desc_en: "Expiration lifetime duration",
        desc_th: "ระยะเวลาหมดอายุของข้อมูลหรือโทเคน",
    },
    BuiltinGlossarySeed {
        canonical: "write ahead log",
        aliases: &["wal", "ล็อก"],
        desc_en: "Crash-safe write-ahead transaction log",
        desc_th: "บันทึกล็อกล่วงหน้าเพื่อความปลอดภัยของธุรกรรม",
    },
    BuiltinGlossarySeed {
        canonical: "end to end",
        aliases: &["e2e", "ทดสอบ"],
        desc_en: "End-to-end integration verification",
        desc_th: "การทดสอบครบวงจรตั้งแต่ต้นจนจบ",
    },
    BuiltinGlossarySeed {
        canonical: "quality assurance",
        aliases: &["qa", "คุณภาพ", "ทดสอบ"],
        desc_en: "Software quality assurance",
        desc_th: "การประกันคุณภาพซอฟต์แวร์",
    },
    BuiltinGlossarySeed {
        canonical: "user interface",
        aliases: &["ui", "อินเทอร์เฟซ"],
        desc_en: "Frontend user interface",
        desc_th: "ส่วนติดต่อผู้ใช้งาน",
    },
    BuiltinGlossarySeed {
        canonical: "user experience",
        aliases: &["ux"],
        desc_en: "User experience design",
        desc_th: "ประสบการณ์ผู้ใช้งาน",
    },
    BuiltinGlossarySeed {
        canonical: "low rank adaptation",
        aliases: &["lora", "qlora", "การเทรน", "เทรน"],
        desc_en: "Parameter-efficient LoRA fine-tuning",
        desc_th: "การเทรนปรับแต่งโมเดลด้วย LoRA",
    },
    BuiltinGlossarySeed {
        canonical: "personally identifiable information",
        aliases: &["pii", "pdpa", "ข้อมูลส่วนบุคคล", "ความเป็นส่วนตัว"],
        desc_en: "Protected personal data and privacy",
        desc_th: "ข้อมูลส่วนบุคคลและความเป็นส่วนตัว",
    },
    BuiltinGlossarySeed {
        canonical: "latency",
        aliases: &["p95", "p99", "ความหน่วง", "ช้า"],
        desc_en: "Tail latency and response delay",
        desc_th: "ความหน่วงและเวลาตอบสนองของระบบ",
    },
    BuiltinGlossarySeed {
        canonical: "bm25",
        aliases: &["lexical search", "ค้นหา"],
        desc_en: "BM25 probabilistic lexical retrieval",
        desc_th: "การค้นหาคำสำคัญด้วยอัลกอริทึม BM25",
    },
    BuiltinGlossarySeed {
        canonical: "vector",
        aliases: &["hnsw", "embedding", "เวกเตอร์", "เอ็มเบดดิง"],
        desc_en: "Dense vector embedding and ANN search",
        desc_th: "เวกเตอร์เอ็มเบดดิงและการค้นหาความคล้าย",
    },
    BuiltinGlossarySeed {
        canonical: "domain name system",
        aliases: &["dns", "เครือข่าย"],
        desc_en: "DNS hostname resolution",
        desc_th: "ระบบแปลงชื่อโดเมนเครือข่าย",
    },
    BuiltinGlossarySeed {
        canonical: "virtual private cloud",
        aliases: &["vpc", "คลาวด์", "เครือข่าย"],
        desc_en: "Isolated virtual private cloud network",
        desc_th: "เครือข่ายคลาวด์ส่วนตัวแบบแยกส่วน",
    },
];

/// Returns the deterministic list of curated built-in bilingual glossary entries.
pub fn builtin_glossary() -> Vec<GlossaryEntry> {
    let mut entries: Vec<GlossaryEntry> = BUILTIN_GLOSSARY_SEEDS
        .iter()
        .map(|seed| GlossaryEntry {
            canonical: normalize_term(seed.canonical),
            aliases: seed
                .aliases
                .iter()
                .map(|a| normalize_term(a))
                .filter(|a| !a.is_empty())
                .collect(),
            provenance: GlossaryProvenance::Builtin,
            scope: None,
            confidence: 1.0,
            description_en: Some(seed.desc_en.to_string()),
            description_th: Some(seed.desc_th.to_string()),
        })
        .collect();
    canonicalize_entries(&mut entries);
    entries
}

/// Normalize a glossary term cleanly: strip zero-width/BiDi stealth chars,
/// apply Unicode NFC + Sara Am composition, collapse ASCII whitespace, and
/// lowercase ASCII/Latin characters while preserving Thai script intact.
fn normalize_term(raw: &str) -> String {
    let cleaned = normalize_thai_en_text(raw);
    let mut out = String::with_capacity(cleaned.len());
    let mut prev_space = true;
    for ch in cleaned.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else if !ch.is_control() {
            if ch.is_ascii() {
                out.push(ch.to_ascii_lowercase());
            } else {
                out.push(ch);
            }
            prev_space = false;
        }
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

#[inline]
fn contains_thai(s: &str) -> bool {
    s.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c))
}

#[inline]
fn contains_latin_alpha(s: &str) -> bool {
    s.chars().any(|c| c.is_ascii_alphabetic())
}

#[inline]
fn is_valid_glossary_term(term: &str) -> bool {
    let trimmed = term.trim();
    if trimmed.is_empty() {
        return false;
    }
    let char_len = trimmed.chars().count();
    if !(2..=MAX_TERM_CHARS).contains(&char_len) {
        return false;
    }
    if trimmed.contains("[REDACTED]") || trimmed.contains("[redacted]") {
        return false;
    }
    if trimmed.contains("http://") || trimmed.contains("https://") {
        return false;
    }
    // Must contain at least one Thai or Latin letter (not pure numbers/punctuation).
    contains_thai(trimmed) || contains_latin_alpha(trimmed)
}

/// Redact secrets from a single term and normalize it, returning `None` if empty,
/// redacted, or invalid.
fn sanitize_glossary_term(raw: &str) -> Option<String> {
    let (redacted, count) = redact_secrets(raw);
    if count > 0 || redacted.contains("[REDACTED]") {
        return None;
    }
    let norm = normalize_term(&redacted);
    if is_valid_glossary_term(&norm) {
        Some(norm)
    } else {
        None
    }
}

fn sanitize_optional_description(desc: Option<&str>) -> Option<String> {
    let raw = desc?.trim();
    if raw.is_empty() {
        return None;
    }
    let (redacted, _) = redact_secrets(raw);
    let cleaned = normalize_thai_en_text(&redacted);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Deterministically normalize, deduplicate, and sort entries and their aliases.
fn canonicalize_entries(entries: &mut Vec<GlossaryEntry>) {
    for entry in entries.iter_mut() {
        entry.canonical = normalize_term(&entry.canonical);
        let mut alias_set: BTreeSet<String> = BTreeSet::new();
        for alias in &entry.aliases {
            let norm = normalize_term(alias);
            if is_valid_glossary_term(&norm) && norm != entry.canonical {
                alias_set.insert(norm);
            }
        }
        entry.aliases = alias_set.into_iter().collect();
        if !entry.confidence.is_finite() {
            entry.confidence = 1.0;
        } else {
            entry.confidence = entry.confidence.clamp(0.0, 1.0);
        }
    }
    entries.retain(|e| is_valid_glossary_term(&e.canonical) && !e.aliases.is_empty());
    entries.sort_by(|a, b| {
        a.provenance
            .cmp(&b.provenance)
            .then_with(|| a.scope.cmp(&b.scope))
            .then_with(|| a.canonical.cmp(&b.canonical))
    });
}

/// Load persisted glossary entries from `<store>/brain/glossary.json`.
///
/// Returns an empty [`GlossaryStore`] when the file does not exist yet.
pub fn load_glossary(paths: &StorePaths) -> Result<GlossaryStore> {
    let path = glossary_path(paths);
    if !path.exists() {
        return Ok(GlossaryStore::default());
    }
    let meta = fs::metadata(&path)
        .with_context(|| format!("failed to stat glossary file {}", path.display()))?;
    if meta.len() > MAX_GLOSSARY_FILE_BYTES {
        bail!(
            "glossary file {} exceeds maximum size limit ({} bytes > {} bytes)",
            path.display(),
            meta.len(),
            MAX_GLOSSARY_FILE_BYTES
        );
    }
    let raw = fs::read_to_string(&path)
        .with_context(|| format!("failed to read glossary file {}", path.display()))?;
    let mut store: GlossaryStore = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse glossary JSON at {}", path.display()))?;
    canonicalize_entries(&mut store.entries);
    Ok(store)
}

/// Atomically persist `store` to `<store>/brain/glossary.json` after secret
/// redaction and deterministic sorting.
pub fn save_glossary(paths: &StorePaths, store: &GlossaryStore) -> Result<()> {
    let mut sanitized = GlossaryStore {
        schema_version: GLOSSARY_SCHEMA_VERSION,
        entries: Vec::with_capacity(store.entries.len()),
    };

    for entry in &store.entries {
        let Some(canonical) = sanitize_glossary_term(&entry.canonical) else {
            continue;
        };
        let aliases: Vec<String> = entry
            .aliases
            .iter()
            .filter_map(|a| sanitize_glossary_term(a))
            .filter(|a| a != &canonical)
            .collect();
        if aliases.is_empty() {
            continue;
        }
        let validated_scope = match entry.scope.as_deref() {
            Some(s) => narrow_scopes(Some(s), None)?.and_then(|mut v| v.pop()),
            None => None,
        };
        sanitized.entries.push(GlossaryEntry {
            canonical,
            aliases,
            provenance: entry.provenance,
            scope: validated_scope,
            confidence: if entry.confidence.is_finite() {
                entry.confidence.clamp(0.0, 1.0)
            } else {
                1.0
            },
            description_en: sanitize_optional_description(entry.description_en.as_deref()),
            description_th: sanitize_optional_description(entry.description_th.as_deref()),
        });
    }

    canonicalize_entries(&mut sanitized.entries);
    let bytes =
        serde_json::to_vec_pretty(&sanitized).context("failed to serialize glossary store")?;
    let path = glossary_path(paths);
    atomic_write(&path, &bytes)
        .with_context(|| format!("failed to write glossary store to {}", path.display()))
}

/// Upsert a user-custom (or mined) glossary entry into `<store>/brain/glossary.json`
/// with fail-closed scope enforcement and secret redaction.
///
/// - Calls [`narrow_scopes`] to validate `requested_scope` against `allowed_scopes`.
/// - When `allowed_scopes` is `Some(...)` (scoped guest), the entry MUST be bound to
///   a single valid allowed scope (if `requested_scope` is omitted and the guest has
///   exactly one scope, that scope is used; if the guest has multiple scopes and omits
///   `requested_scope`, returns `Err` fail-closed).
/// - Rejects any entry whose canonical term or all aliases contain redacted secrets.
pub fn upsert_custom_entry_scoped(
    paths: &StorePaths,
    mut entry: GlossaryEntry,
    requested_scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<GlossaryEntry> {
    let effective_req = requested_scope.or(entry.scope.as_deref());
    let narrowed = narrow_scopes(effective_req, allowed_scopes)?;

    let resolved_scope: Option<String> = match (allowed_scopes, narrowed) {
        (Some(_), Some(mut scopes)) => {
            if scopes.len() == 1 {
                scopes.pop()
            } else {
                bail!(
                    "scoped caller with multiple allowed scopes must specify an explicit target scope for custom glossary writes"
                );
            }
        }
        (Some(_), None) => {
            bail!("forbidden scope: scoped caller cannot write unscoped global glossary entries");
        }
        (None, Some(mut scopes)) => scopes.pop(),
        (None, None) => None,
    };

    let canonical = sanitize_glossary_term(&entry.canonical).ok_or_else(|| {
        anyhow!("glossary canonical term is empty, invalid, or contained a redacted secret")
    })?;
    let mut alias_set: BTreeSet<String> = BTreeSet::new();
    for raw_alias in &entry.aliases {
        if let Some(clean_alias) = sanitize_glossary_term(raw_alias) {
            if clean_alias != canonical {
                alias_set.insert(clean_alias);
            }
        }
    }
    if alias_set.is_empty() {
        bail!("glossary entry must contain at least one valid non-secret alias distinct from canonical");
    }

    entry.canonical = canonical;
    entry.aliases = alias_set.into_iter().collect();
    entry.scope = resolved_scope;
    entry.provenance = match entry.provenance {
        GlossaryProvenance::Builtin => GlossaryProvenance::UserCustom,
        other => other,
    };
    entry.description_en = sanitize_optional_description(entry.description_en.as_deref());
    entry.description_th = sanitize_optional_description(entry.description_th.as_deref());
    entry.confidence = if entry.confidence.is_finite() {
        entry.confidence.clamp(0.0, 1.0)
    } else {
        1.0
    };

    let mut store = load_glossary(paths)?;
    if let Some(existing) = store.entries.iter_mut().find(|existing| {
        existing.canonical == entry.canonical
            && existing.provenance == entry.provenance
            && scope_eq_opt(existing.scope.as_deref(), entry.scope.as_deref())
    }) {
        let mut merged: BTreeSet<String> = existing.aliases.iter().cloned().collect();
        merged.extend(entry.aliases.iter().cloned());
        existing.aliases = merged.into_iter().collect();
        existing.confidence = existing.confidence.max(entry.confidence);
        if entry.description_en.is_some() {
            existing.description_en = entry.description_en.clone();
        }
        if entry.description_th.is_some() {
            existing.description_th = entry.description_th.clone();
        }
        let updated = existing.clone();
        save_glossary(paths, &store)?;
        return Ok(updated);
    }

    store.entries.push(entry.clone());
    save_glossary(paths, &store)?;
    Ok(entry)
}

fn scope_eq_opt(a: Option<&str>, b: Option<&str>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(sa), Some(sb)) => sa.eq_ignore_ascii_case(sb),
        _ => false,
    }
}

/// Check whether `entry` is visible under `effective_scopes` (computed fail-closed
/// via [`narrow_scopes`]).
///
/// - `Builtin` entries are visible whenever `include_builtin` is `true`.
/// - `UserCustom` and `Mined` entries:
///   - When `effective_scopes` is `None` (unrestricted caller with no filter), all
///     entries are visible.
///   - When `effective_scopes` is `Some(scopes)`, ONLY entries whose `entry.scope`
///     is `Some(s)` matching `scopes` (ASCII case-insensitively) are visible.
///     Unscoped (`scope: None`) custom/mined entries are hidden fail-closed from
///     scoped callers.
fn entry_visible_in_scopes(
    entry: &GlossaryEntry,
    effective_scopes: Option<&[String]>,
    include_builtin: bool,
) -> bool {
    if entry.provenance == GlossaryProvenance::Builtin {
        return include_builtin;
    }
    match effective_scopes {
        None => true,
        Some(scopes) => match entry.scope.as_deref() {
            Some(entry_scope) => scopes
                .iter()
                .any(|allowed| allowed.eq_ignore_ascii_case(entry_scope)),
            None => false,
        },
    }
}

// ---------------------------------------------------------------------------
// Corpus Auto-Mining (`mine_glossary_candidates`)
// ---------------------------------------------------------------------------

fn is_minor_connector(word: &str) -> bool {
    matches!(
        word.to_ascii_lowercase().as_str(),
        "of" | "for" | "and" | "the" | "in" | "to" | "on" | "with" | "by" | "a" | "an" | "as"
    )
}

fn is_generic_parenthetical_noise(s: &str) -> bool {
    let lower = s.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "e.g."
            | "eg"
            | "i.e."
            | "ie"
            | "etc."
            | "etc"
            | "note"
            | "optional"
            | "default"
            | "example"
            | "ตัวอย่าง"
            | "เช่น"
            | "หมายเหตุ"
    ) || lower.starts_with("e.g.")
        || lower.starts_with("i.e.")
        || lower.starts_with("see ")
        || lower.starts_with("http://")
        || lower.starts_with("https://")
}

/// Check if `short` is a valid numeronym for `long` (e.g., `k8s` <-> `kubernetes`,
/// `i18n` <-> `internationalization`).
fn is_numeronym_match(short: &str, long: &str) -> bool {
    let s_chars: Vec<char> = short.chars().collect();
    let l_chars: Vec<char> = long.chars().collect();
    if s_chars.len() < 3 || l_chars.len() < 4 {
        return false;
    }
    let first = s_chars[0];
    let last = s_chars[s_chars.len() - 1];
    if !first.is_ascii_alphabetic() || !last.is_ascii_alphabetic() {
        return false;
    }
    let mid: String = s_chars[1..s_chars.len() - 1].iter().collect();
    if mid.is_empty() || !mid.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    let Ok(skipped) = mid.parse::<usize>() else {
        return false;
    };
    first.eq_ignore_ascii_case(&l_chars[0])
        && last.eq_ignore_ascii_case(&l_chars[l_chars.len() - 1])
        && l_chars.len() == skipped + 2
}

/// Check whether `abbr` matches the initials of `phrase` (splitting on spaces and
/// hyphens, allowing optional minor connector words like `of`, `for`, `and`, `to`).
fn is_acronym_for_phrase(abbr: &str, phrase: &str) -> bool {
    let abbr_clean: String = abbr
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if !(2..=10).contains(&abbr_clean.len()) || !abbr_clean.chars().any(|c| c.is_ascii_alphabetic())
    {
        return false;
    }

    let words: Vec<&str> = phrase
        .split(|c: char| c.is_whitespace() || c == '-' || c == '/')
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() || words.len() > 8 {
        return false;
    }

    if words.len() == 1 {
        return is_numeronym_match(&abbr_clean, words[0]);
    }

    // Collect initials of all words and content-only words.
    let all_initials: String = words
        .iter()
        .filter_map(|w| w.chars().next())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if all_initials == abbr_clean {
        return true;
    }

    let content_initials: String = words
        .iter()
        .filter(|w| !is_minor_connector(w))
        .filter_map(|w| w.chars().next())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if content_initials == abbr_clean && words.len() <= abbr_clean.len() + 2 {
        return true;
    }

    // Allow a greedy subsequence where first and last words MUST match first/last
    // acronym letters and every word contributes at most its initial (handles e.g.
    // "Role-Based Access Control" -> "RBAC", "Retrieval Augmented Generation" -> "RAG").
    let first_matches = words
        .first()
        .and_then(|w| w.chars().next())
        .is_some_and(|c| abbr_clean.starts_with(c.to_ascii_lowercase()));
    let last_matches = words
        .last()
        .and_then(|w| w.chars().next())
        .is_some_and(|c| abbr_clean.ends_with(c.to_ascii_lowercase()));
    if !first_matches || !last_matches {
        return false;
    }

    let abbr_bytes = abbr_clean.as_bytes();
    let mut ai = 0usize;
    let mut skipped_non_connectors = 0usize;
    for w in &words {
        let Some(first_ch) = w.chars().next() else {
            continue;
        };
        if ai < abbr_bytes.len() && first_ch.to_ascii_lowercase() as u8 == abbr_bytes[ai] {
            ai += 1;
        } else if !is_minor_connector(w) {
            skipped_non_connectors += 1;
        }
    }
    ai == abbr_bytes.len() && skipped_non_connectors == 0
}

fn looks_like_acronym_token(s: &str) -> bool {
    let trimmed = s.trim();
    let len = trimmed.chars().count();
    if !(2..=12).contains(&len) || trimmed.contains(char::is_whitespace) {
        return false;
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '-' | '+'))
    {
        return false;
    }
    let upper_count = trimmed.chars().filter(|c| c.is_ascii_uppercase()).count();
    let alpha_count = trimmed.chars().filter(|c| c.is_ascii_alphabetic()).count();
    if alpha_count == 0 {
        return false;
    }
    // Either mostly uppercase (API, FB, RAG, QoS, CI/CD) or numeronym shape (K8s, i18n).
    upper_count * 2 >= alpha_count || (trimmed.chars().any(|c| c.is_ascii_digit()) && len <= 6)
}

fn trim_clause_before_paren(before: &str) -> &str {
    let trimmed = before.trim_end();
    let boundary_idx = trimmed
        .rfind(['\n', '.', ';', ':', ',', '!', '?', '(', ')', '[', ']', '"', '\''])
        .map(|idx| idx + 1)
        .unwrap_or(0);
    trimmed[boundary_idx..].trim()
}

fn extract_trailing_thai_concept(clause: &str) -> Option<String> {
    let trimmed = clause.trim();
    if trimmed.is_empty() || !contains_thai(trimmed) {
        return None;
    }
    // Prefer the final whitespace-separated Thai chunk if whitespace is present.
    let candidate = trimmed
        .rsplit_once(char::is_whitespace)
        .map(|(_, tail)| tail)
        .unwrap_or(trimmed)
        .trim_matches(|c: char| !c.is_alphanumeric() && !('\u{0E00}'..='\u{0E7F}').contains(&c));

    if candidate.is_empty() || !contains_thai(candidate) {
        return None;
    }

    // If the candidate is a single Thai span prefixed by common Thai lead-in words
    // (e.g., "ใช้ความจำระยะสั้น"), trim leading functional words via Phase 63 tokenizer.
    let tokens = segment_thai_en(candidate);
    if tokens.len() <= 1 {
        return Some(candidate.to_string());
    }
    let mut start_idx = 0usize;
    while start_idx + 1 < tokens.len()
        && matches!(
            tokens[start_idx].text.as_str(),
            "ใช้"
                | "คือ"
                | "เป็น"
                | "มี"
                | "ใน"
                | "ของ"
                | "ที่"
                | "และ"
                | "หรือ"
                | "เพื่อ"
                | "สำหรับ"
                | "เกี่ยวกับ"
                | "ด้วย"
                | "จาก"
                | "กับ"
                | "เรา"
                | "ระบบ"
        )
    {
        // Keep "ระบบ" when the remaining tokens are empty or very short like "ค้นหา".
        if tokens[start_idx].text == "ระบบ" {
            break;
        }
        start_idx += 1;
    }
    let byte_start = tokens[start_idx].byte_start;
    let byte_end = tokens[tokens.len() - 1].byte_end;
    if candidate.is_char_boundary(byte_start) && candidate.is_char_boundary(byte_end) {
        Some(candidate[byte_start..byte_end].to_string())
    } else {
        Some(candidate.to_string())
    }
}

fn extract_trailing_en_concept(clause: &str) -> Option<String> {
    let words: Vec<&str> = clause
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-'))
        .filter(|w| !w.is_empty() && contains_latin_alpha(w))
        .collect();
    if words.is_empty() {
        return None;
    }
    // Take up to 4 trailing words, stopping before common lead-in stopwords.
    let mut start = words.len().saturating_sub(4);
    for idx in (start..words.len().saturating_sub(1)).rev() {
        let lower = words[idx].to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "the"
                | "a"
                | "an"
                | "is"
                | "are"
                | "was"
                | "were"
                | "use"
                | "uses"
                | "using"
                | "with"
                | "for"
                | "in"
                | "on"
                | "of"
                | "to"
                | "from"
                | "we"
                | "our"
                | "this"
                | "that"
                | "called"
        ) {
            start = idx + 1;
            break;
        }
    }
    let phrase = words[start..].join(" ");
    if phrase.is_empty() {
        None
    } else {
        Some(phrase)
    }
}

/// Extract parenthetical definitions such as `"Foo Bar (FB)"`,
/// `"Application Programming Interface (API)"`, `"Kubernetes (K8s)"`,
/// `"ความจำระยะสั้น (working memory)"`, and `"working memory (ความจำระยะสั้น)"`.
fn mine_parenthetical_pairs(text: &str, out: &mut Vec<(String, String)>) {
    let bytes = text.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] != b'(' {
            i += 1;
            continue;
        }
        let open = i;
        let Some(rel_close) = text[open + 1..].find([')', '(', '\n']) else {
            break;
        };
        let close = open + 1 + rel_close;
        if bytes[close] != b')' {
            i = close;
            continue;
        }

        let inner = text[open + 1..close]
            .trim()
            .trim_matches(['.', ',', ';', ':', '"', '\'']);
        i = close + 1;

        if inner.is_empty()
            || inner.chars().count() > 80
            || inner.contains("[REDACTED]")
            || is_generic_parenthetical_noise(inner)
        {
            continue;
        }

        let clause = trim_clause_before_paren(&text[..open]);
        if clause.is_empty() || clause.contains("[REDACTED]") {
            continue;
        }

        // Case 1: Acronym or numeronym in parentheses matching preceding English words.
        if looks_like_acronym_token(inner) {
            let words: Vec<&str> = clause.split_whitespace().collect();
            let max_span = words.len().min(7);
            let mut matched_phrase: Option<String> = None;
            for span in 1..=max_span {
                let candidate = words[words.len() - span..]
                    .join(" ")
                    .trim_matches(|c: char| !c.is_alphanumeric() && c != '-')
                    .to_string();
                if is_acronym_for_phrase(inner, &candidate) {
                    matched_phrase = Some(candidate);
                    break;
                }
            }
            if let Some(phrase) = matched_phrase {
                out.push((phrase, inner.to_string()));
                continue;
            }
        }

        // Case 2: Bilingual Thai (English) gloss.
        let inner_has_thai = contains_thai(inner);
        let inner_has_latin = contains_latin_alpha(inner);
        let clause_has_thai = contains_thai(clause);
        let clause_has_latin = contains_latin_alpha(clause);

        if clause_has_thai && !inner_has_thai && inner_has_latin {
            let word_count = inner.split_whitespace().count();
            if (1..=6).contains(&word_count) {
                if let Some(thai_phrase) = extract_trailing_thai_concept(clause) {
                    out.push((thai_phrase, inner.to_string()));
                    continue;
                }
            }
        }

        // Case 3: Bilingual English (Thai) gloss.
        if clause_has_latin && inner_has_thai && !inner_has_latin {
            if let Some(en_phrase) = extract_trailing_en_concept(clause) {
                out.push((en_phrase, inner.to_string()));
            }
        }
    }
}

fn is_code_assignment_prefix(lhs: &str) -> bool {
    let lower = lhs.trim_start().to_ascii_lowercase();
    for kw in [
        "let ", "const ", "var ", "mut ", "pub ", "fn ", "if ", "while ", "for ", "return ",
        "export ", "set ", "def ", "class ",
    ] {
        if lower.starts_with(kw) {
            return true;
        }
    }
    false
}

fn strip_list_bullet_prefix(s: &str) -> &str {
    let mut cur = s.trim();
    for prefix in ["- ", "* ", "• ", "– ", "— "] {
        if let Some(rest) = cur.strip_prefix(prefix) {
            cur = rest.trim();
        }
    }
    // Strip leading numeric list prefix like "1. " or "2) ".
    let bytes = cur.as_bytes();
    let mut d = 0usize;
    while d < bytes.len() && bytes[d].is_ascii_digit() {
        d += 1;
    }
    if d > 0 && d + 1 < bytes.len() && matches!(bytes[d], b'.' | b')') && bytes[d + 1] == b' ' {
        cur = cur[d + 2..].trim();
    }
    cur
}

fn is_clean_definition_side(s: &str, max_words: usize) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.contains("[REDACTED]") {
        return false;
    }
    let char_len = trimmed.chars().count();
    if !(2..=MAX_TERM_CHARS).contains(&char_len) {
        return false;
    }
    if trimmed.contains("http://")
        || trimmed.contains("https://")
        || trimmed.contains('{')
        || trimmed.contains('}')
        || trimmed.contains('(')
        || trimmed.contains(')')
        || trimmed.contains('[')
        || trimmed.contains(']')
        || trimmed.contains("=>")
        || trimmed.contains("==")
        || trimmed.contains("!=")
    {
        return false;
    }
    let words = trimmed.split_whitespace().count();
    if words == 0 || words > max_words {
        return false;
    }
    contains_thai(trimmed) || contains_latin_alpha(trimmed)
}

/// Extract explicit inline definitions such as
/// `"API = Application Programming Interface"`, `"K8s = Kubernetes"`,
/// `"ความจำระยะสั้น = working memory"`, or `"RAG คือ ระบบค้นคืนข้อมูล"`.
fn mine_equality_pairs(text: &str, out: &mut Vec<(String, String)>) {
    for raw_line in text.lines() {
        for segment in raw_line.split(';') {
            let cleaned_seg = strip_list_bullet_prefix(segment);
            if cleaned_seg.is_empty() || cleaned_seg.contains("[REDACTED]") {
                continue;
            }

            // Look for a single `=` separator (not `==`, `!=`, `<=`, `>=`, `=>`, `:=`).
            let eq_positions: Vec<usize> = cleaned_seg
                .match_indices('=')
                .map(|(idx, _)| idx)
                .filter(|&idx| {
                    let bytes = cleaned_seg.as_bytes();
                    let prev = idx.checked_sub(1).and_then(|p| bytes.get(p)).copied();
                    let next = bytes.get(idx + 1).copied();
                    !matches!(prev, Some(b'=' | b'!' | b'<' | b'>' | b':'))
                        && !matches!(next, Some(b'=' | b'>'))
                })
                .collect();

            if eq_positions.len() == 1 {
                let eq_idx = eq_positions[0];
                let lhs = cleaned_seg[..eq_idx]
                    .trim()
                    .trim_matches(['"', '\'', '`']);
                let rhs = cleaned_seg[eq_idx + 1..]
                    .trim()
                    .trim_end_matches(['.', ',', '"', '\'', '`'])
                    .trim_start_matches(['"', '\'', '`']);

                if is_code_assignment_prefix(lhs) {
                    continue;
                }
                if !is_clean_definition_side(lhs, 5) || !is_clean_definition_side(rhs, 8) {
                    continue;
                }

                // Reject ALL_CAPS_SNAKE env assignments unless they clearly define an acronym or bilingual term.
                let lhs_is_env_var = lhs.contains('_')
                    && lhs
                        .chars()
                        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
                if lhs_is_env_var {
                    continue;
                }

                let cross_lingual = (contains_thai(lhs) && contains_latin_alpha(rhs))
                    || (contains_latin_alpha(lhs) && contains_thai(rhs));
                let acronym_pair =
                    is_acronym_for_phrase(lhs, rhs) || is_acronym_for_phrase(rhs, lhs);
                let concise_alias = lhs.chars().count() <= 20
                    && lhs.split_whitespace().count() <= 2
                    && rhs.split_whitespace().count() <= 6;

                if cross_lingual || acronym_pair || concise_alias {
                    out.push((lhs.to_string(), rhs.to_string()));
                }
                continue;
            }

            // Secondary Thai inline definition marker: `"X คือ Y"` (concise clause only).
            if let Some((raw_lhs, raw_rhs)) = cleaned_seg.split_once(" คือ ") {
                let lhs = raw_lhs
                    .trim()
                    .trim_matches(['"', '\'', '`']);
                let rhs = raw_rhs
                    .trim()
                    .trim_end_matches(['.', ',', '"', '\'', '`']);
                if is_clean_definition_side(lhs, 3) && is_clean_definition_side(rhs, 6) {
                    out.push((lhs.to_string(), rhs.to_string()));
                }
            }
        }
    }
}

/// Auto-mine candidate bilingual & acronym glossary entries from a slice of corpus
/// texts.
///
/// - Redacts secrets via [`crate::redact::redact_secrets`] before extraction so
///   secrets never leak into mined candidates.
/// - Extracts inline parenthetical definitions (`"Foo Bar (FB)"`,
///   `"ความจำระยะสั้น (working memory)"`) and explicit definitions
///   (`"API = Application Programming Interface"`).
/// - Deduplicates and orders candidates deterministically with provenance
///   [`GlossaryProvenance::Mined`].
pub fn mine_glossary_candidates<S: AsRef<str>>(texts: &[S]) -> Vec<GlossaryEntry> {
    mine_glossary_candidates_internal(texts, None)
}

/// Scoped variant of [`mine_glossary_candidates`] that validates `scope` fail-closed
/// against `allowed_scopes` via [`narrow_scopes`] and tags every mined entry with
/// the narrowed scope.
pub fn mine_glossary_candidates_scoped<S: AsRef<str>>(
    texts: &[S],
    requested_scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<GlossaryEntry>> {
    let narrowed = narrow_scopes(requested_scope, allowed_scopes)?;
    let entry_scope = match (allowed_scopes, narrowed) {
        (Some(_), Some(mut scopes)) if scopes.len() == 1 => scopes.pop(),
        (Some(_), _) => {
            bail!(
                "scoped caller must resolve to a single allowed scope when tagging mined glossary candidates"
            );
        }
        (None, Some(mut scopes)) => scopes.pop(),
        (None, None) => None,
    };
    Ok(mine_glossary_candidates_internal(texts, entry_scope))
}

fn mine_glossary_candidates_internal<S: AsRef<str>>(
    texts: &[S],
    scope: Option<String>,
) -> Vec<GlossaryEntry> {
    // Map canonical term -> (set of aliases, observation count).
    let mut grouped: BTreeMap<String, (BTreeSet<String>, usize)> = BTreeMap::new();

    for item in texts {
        let (redacted, _) = redact_secrets(item.as_ref());
        let normalized_text = normalize_thai_en_text(&redacted);
        let mut raw_pairs: Vec<(String, String)> = Vec::new();
        mine_parenthetical_pairs(&normalized_text, &mut raw_pairs);
        mine_equality_pairs(&normalized_text, &mut raw_pairs);

        for (raw_a, raw_b) in raw_pairs {
            let Some(a) = sanitize_glossary_term(&raw_a) else {
                continue;
            };
            let Some(b) = sanitize_glossary_term(&raw_b) else {
                continue;
            };
            if a == b {
                continue;
            }
            // Choose the longer / full-phrase form as canonical so e.g.
            // `"API = Application Programming Interface"` and
            // `"Application Programming Interface (API)"` merge identically.
            let (canonical, alias) = if b.chars().count() > a.chars().count() {
                (b, a)
            } else {
                (a, b)
            };
            let entry = grouped.entry(canonical).or_default();
            entry.0.insert(alias);
            entry.1 = entry.1.saturating_add(1);
        }
    }

    let mut entries: Vec<GlossaryEntry> = grouped
        .into_iter()
        .filter(|(_, (aliases, _))| !aliases.is_empty())
        .map(|(canonical, (aliases, count))| {
            // Smooth bounded confidence scaling with repeated corpus evidence.
            let confidence = (0.75 + 0.05 * (count.min(5) as f64)).min(0.98);
            GlossaryEntry {
                canonical,
                aliases: aliases.into_iter().collect(),
                provenance: GlossaryProvenance::Mined,
                scope: scope.clone(),
                confidence,
                description_en: Some(format!("Auto-mined from corpus ({count} occurrence(s))")),
                description_th: Some(format!("สกัดอัตโนมัติจากคลังข้อมูล ({count} ครั้ง)")),
            }
        })
        .collect();

    canonicalize_entries(&mut entries);
    entries
}

// ---------------------------------------------------------------------------
// Query Expansion Engine (`expand_query_with_glossary`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct GraphEdge {
    target: String,
    provenance: GlossaryProvenance,
    scope: Option<String>,
}

/// Build a deterministic bidirectional adjacency list from visible glossary entries.
fn build_expansion_graph(
    entries: &[GlossaryEntry],
    effective_scopes: Option<&[String]>,
    include_builtin: bool,
) -> BTreeMap<String, Vec<GraphEdge>> {
    let mut adj: BTreeMap<String, Vec<GraphEdge>> = BTreeMap::new();

    for entry in entries {
        if !entry_visible_in_scopes(entry, effective_scopes, include_builtin) {
            continue;
        }
        let Some(canonical) = sanitize_glossary_term(&entry.canonical) else {
            continue;
        };
        let mut members: BTreeSet<String> = BTreeSet::new();
        members.insert(canonical);
        for raw_alias in &entry.aliases {
            if let Some(clean) = sanitize_glossary_term(raw_alias) {
                members.insert(clean);
            }
        }
        if members.len() < 2 {
            continue;
        }
        let member_vec: Vec<String> = members.into_iter().collect();
        for src in &member_vec {
            let bucket = adj.entry(src.clone()).or_default();
            for dst in &member_vec {
                if src == dst {
                    continue;
                }
                bucket.push(GraphEdge {
                    target: dst.clone(),
                    provenance: entry.provenance,
                    scope: entry.scope.clone(),
                });
            }
        }
    }

    // Deduplicate and sort edges deterministically (UserCustom > Mined > Builtin, then lexical).
    for edges in adj.values_mut() {
        edges.sort_by(|a, b| {
            a.target
                .cmp(&b.target)
                .then_with(|| a.provenance.cmp(&b.provenance))
                .then_with(|| a.scope.cmp(&b.scope))
        });
        edges.dedup_by(|a, b| a.target == b.target);
        edges.sort_by(|a, b| {
            a.provenance
                .cmp(&b.provenance)
                .then_with(|| a.target.cmp(&b.target))
        });
    }

    adj
}

/// Extract normalized query tokens and adjacent multi-word phrases (up to 4 tokens)
/// that match keys in the active glossary graph.
fn extract_query_seed_terms(
    redacted_query: &str,
    adj: &BTreeMap<String, Vec<GraphEdge>>,
) -> Vec<String> {
    let morph_tokens = segment_thai_en(redacted_query);
    let norm_tokens: Vec<String> = morph_tokens
        .iter()
        .map(|t| normalize_term(&t.text))
        .filter(|t| !t.is_empty() && !t.contains("[redacted]"))
        .collect();

    let mut seeds: Vec<String> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();

    // First capture matching multi-word phrases (2..=4 tokens) so phrases like
    // `"pull request"` or `"continuous integration"` trigger their exact glossary entry.
    for window_len in (2..=4).rev() {
        if norm_tokens.len() < window_len {
            continue;
        }
        for window in norm_tokens.windows(window_len) {
            let joined_space = window.join(" ");
            if adj.contains_key(&joined_space) && seen.insert(joined_space.clone()) {
                seeds.push(joined_space);
            }
            // Also check concatenated Thai compounds (e.g., if segmented into parts).
            if window.iter().all(|w| contains_thai(w)) {
                let joined_thai = window.concat();
                if adj.contains_key(&joined_thai) && seen.insert(joined_thai.clone()) {
                    seeds.push(joined_thai);
                }
            }
        }
    }

    // Add every individual normalized token in query order.
    for tok in &norm_tokens {
        if seen.insert(tok.clone()) {
            seeds.push(tok.clone());
        }
    }

    seeds
}

/// Expand a bilingual EN/TH query against the built-in glossary plus any custom or
/// mined glossary entries while enforcing:
/// - Fail-closed scope isolation via [`narrow_scopes`].
/// - Secret redaction via [`redact_secrets`] on the query and all terms.
/// - Per-hop weight decay (`original_weight` = `1.0` -> direct alias `0.65`).
/// - Strict `max_expansions` query-drift cap.
/// - Provenance tagging (`Builtin`, `Mined`, `UserCustom`) and deterministic sorting.
pub fn expand_query_with_glossary(
    query: &str,
    custom_entries: &[GlossaryEntry],
    config: &GlossaryExpandConfig,
    requested_scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<QueryExpansionResult> {
    let effective_scopes = narrow_scopes(requested_scope, allowed_scopes)?;
    let (redacted_query, redacted_secret_count) = redact_secrets(query);

    let original_weight = if config.original_weight.is_finite() {
        config.original_weight.clamp(0.0, 10.0)
    } else {
        DEFAULT_ORIGINAL_WEIGHT
    };
    let hop_decay = if config.hop_decay.is_finite() {
        config.hop_decay.clamp(0.0, 1.0)
    } else {
        DEFAULT_HOP_DECAY
    };
    let max_hops = config.max_hops.clamp(1, 2);

    // Combine custom/mined entries with built-in entries (custom/mined take priority
    // on tie via GlossaryProvenance ordering: UserCustom < Mined < Builtin).
    let mut combined_entries: Vec<GlossaryEntry> = Vec::with_capacity(
        custom_entries.len()
            + if config.include_builtin {
                BUILTIN_GLOSSARY_SEEDS.len()
            } else {
                0
            },
    );
    combined_entries.extend(custom_entries.iter().cloned());
    if config.include_builtin {
        combined_entries.extend(builtin_glossary());
    }

    let adj = build_expansion_graph(
        &combined_entries,
        effective_scopes.as_deref(),
        config.include_builtin,
    );
    let original_terms = extract_query_seed_terms(&redacted_query, &adj);
    let original_set: BTreeSet<String> = original_terms.iter().cloned().collect();

    // BFS up to `max_hops` tracking best (highest weight, lowest hop, highest provenance).
    let mut best_candidates: BTreeMap<String, ExpandedTerm> = BTreeMap::new();
    let mut frontier: Vec<(String, f64)> = original_terms
        .iter()
        .map(|t| (t.clone(), original_weight))
        .collect();

    for hop in 1..=max_hops {
        let mut next_frontier: BTreeMap<String, f64> = BTreeMap::new();
        for (src, src_weight) in &frontier {
            let Some(edges) = adj.get(src) else {
                continue;
            };
            let cand_weight = src_weight * hop_decay;
            for edge in edges {
                if original_set.contains(&edge.target) {
                    continue;
                }
                let replace = match best_candidates.get(&edge.target) {
                    None => true,
                    Some(existing) => {
                        cand_weight.total_cmp(&existing.weight).is_gt()
                            || (cand_weight.total_cmp(&existing.weight).is_eq()
                                && (hop, edge.provenance) < (existing.hop, existing.provenance))
                    }
                };
                if replace {
                    best_candidates.insert(
                        edge.target.clone(),
                        ExpandedTerm {
                            term: edge.target.clone(),
                            weight: cand_weight,
                            hop,
                            provenance: edge.provenance,
                            source_term: Some(src.clone()),
                            scope: edge.scope.clone(),
                        },
                    );
                }
                let prev_f = next_frontier.get(&edge.target).copied().unwrap_or(0.0);
                if cand_weight > prev_f {
                    next_frontier.insert(edge.target.clone(), cand_weight);
                }
            }
        }
        frontier = next_frontier.into_iter().collect();
    }

    // Deterministic ranking before enforcing strict `max_expansions` query-drift cap.
    let mut ranked: Vec<ExpandedTerm> = best_candidates.into_values().collect();
    ranked.sort_by(|a, b| {
        b.weight
            .total_cmp(&a.weight)
            .then_with(|| a.hop.cmp(&b.hop))
            .then_with(|| a.provenance.cmp(&b.provenance))
            .then_with(|| a.term.cmp(&b.term))
    });

    let total_candidates = ranked.len();
    let truncated_by_drift_cap = total_candidates > config.max_expansions;
    ranked.truncate(config.max_expansions);

    let mut all_terms: Vec<ExpandedTerm> = original_terms
        .iter()
        .map(|term| ExpandedTerm {
            term: term.clone(),
            weight: original_weight,
            hop: 0,
            provenance: GlossaryProvenance::UserCustom,
            source_term: None,
            scope: None,
        })
        .collect();
    all_terms.extend(ranked.iter().cloned());

    let summary_en = format!(
        "Expanded {} query term(s) with {} glossary alias(es) (cap={}, truncated={}, redacted_secrets={}).",
        original_terms.len(),
        ranked.len(),
        config.max_expansions,
        truncated_by_drift_cap,
        redacted_secret_count
    );
    let summary_th = format!(
        "ขยายคำค้นหา {} คำ เพิ่มคำพ้องความหมาย {} คำ (เพดาน={}, ตัดตามเพดาน={}, ปกปิดความลับ={})",
        original_terms.len(),
        ranked.len(),
        config.max_expansions,
        truncated_by_drift_cap,
        redacted_secret_count
    );

    Ok(QueryExpansionResult {
        redacted_query,
        original_terms,
        expanded_terms: ranked,
        all_terms,
        truncated_by_drift_cap,
        redacted_secret_count,
        summary_en,
        summary_th,
    })
}

/// Load `<store>/brain/glossary.json` (if present) and expand `query` with
/// fail-closed scope isolation and secret redaction.
pub fn expand_query_from_store_scoped(
    paths: &StorePaths,
    query: &str,
    config: &GlossaryExpandConfig,
    requested_scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<QueryExpansionResult> {
    // Validate scope fail-closed before touching disk.
    let _ = narrow_scopes(requested_scope, allowed_scopes)?;
    let store = load_glossary(paths)?;
    expand_query_with_glossary(
        query,
        &store.entries,
        config,
        requested_scope,
        allowed_scopes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn expands_builtin_bilingual_acronyms_with_decay_and_provenance() {
        let cfg = GlossaryExpandConfig::default();
        let res = expand_query_with_glossary("แก้authในpgและk8s", &[], &cfg, None, None)
            .expect("expand succeeds");

        assert!(res.original_terms.contains(&"auth".to_string()));
        assert!(res.original_terms.contains(&"pg".to_string()));
        assert!(res.original_terms.contains(&"k8s".to_string()));

        let find_exp = |term: &str| res.expanded_terms.iter().find(|e| e.term == term);
        let auth_exp = find_exp("authentication").expect("authentication alias");
        assert_eq!(auth_exp.hop, 1);
        assert!((auth_exp.weight - 0.65).abs() < 1e-9);
        assert_eq!(auth_exp.provenance, GlossaryProvenance::Builtin);

        assert!(find_exp("ยืนยันตัวตน").is_some());
        assert!(find_exp("postgresql").is_some());
        assert!(find_exp("kubernetes").is_some());
        assert!(find_exp("ฐานข้อมูล").is_some());
        assert!(res.summary_en.contains("Expanded"));
        assert!(res.summary_th.contains("ขยายคำค้นหา"));
    }

    #[test]
    fn mines_parenthetical_equality_and_bilingual_glossary_candidates() {
        let corpus = [
            "We built Foo Bar (FB) to accelerate local search.",
            "API = Application Programming Interface",
            "ระบบใช้ ความจำระยะสั้น (working memory) สำหรับบริบทปัจจุบัน",
            "Deploy workloads onto Kubernetes (K8s) clusters.",
            concat!("OPENAI_API_KEY = sk-", "proj-abcdefghijklmnopqrstuvwxyz123456"),
        ];
        let mined = mine_glossary_candidates(&corpus);

        let has_pair = |a: &str, b: &str| {
            mined.iter().any(|e| {
                e.provenance == GlossaryProvenance::Mined
                    && ((e.canonical == a && e.aliases.iter().any(|x| x == b))
                        || (e.canonical == b && e.aliases.iter().any(|x| x == a)))
            })
        };

        assert!(has_pair("foo bar", "fb"), "missing Foo Bar (FB): {mined:?}");
        assert!(
            has_pair("application programming interface", "api"),
            "missing API definition: {mined:?}"
        );
        assert!(
            has_pair("ความจำระยะสั้น", "working memory"),
            "missing bilingual Thai-EN gloss: {mined:?}"
        );
        assert!(
            has_pair("kubernetes", "k8s"),
            "missing numeronym K8s: {mined:?}"
        );
        // Secrets must never appear in mined entries.
        for entry in &mined {
            assert!(!entry.canonical.contains("sk-"));
            assert!(!entry.canonical.contains("redacted"));
            for alias in &entry.aliases {
                assert!(!alias.contains("sk-"));
                assert!(!alias.contains("redacted"));
            }
        }
    }

    #[test]
    fn enforces_drift_cap_secret_redaction_and_fail_closed_scope_isolation() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().expect("ensure dirs");

        let team_a_entry = GlossaryEntry {
            canonical: "zephyr".to_string(),
            aliases: vec!["โครงการลับเอ".to_string(), "alpha-engine".to_string()],
            provenance: GlossaryProvenance::UserCustom,
            scope: Some("team-a".to_string()),
            confidence: 1.0,
            description_en: Some("Internal codename A".to_string()),
            description_th: Some("รหัสโครงการเอ".to_string()),
        };
        let team_b_entry = GlossaryEntry {
            canonical: "zephyr".to_string(),
            aliases: vec!["โครงการลับบี".to_string(), "beta-engine".to_string()],
            provenance: GlossaryProvenance::UserCustom,
            scope: Some("team-b".to_string()),
            confidence: 1.0,
            description_en: Some("Internal codename B".to_string()),
            description_th: None,
        };
        let owner_unscoped = GlossaryEntry {
            canonical: "zephyr".to_string(),
            aliases: vec!["owner-private-alias".to_string()],
            provenance: GlossaryProvenance::UserCustom,
            scope: None,
            confidence: 1.0,
            description_en: None,
            description_th: None,
        };

        upsert_custom_entry_scoped(&paths, team_a_entry, Some("team-a"), None).expect("save a");
        upsert_custom_entry_scoped(&paths, team_b_entry, Some("team-b"), None).expect("save b");
        upsert_custom_entry_scoped(&paths, owner_unscoped, None, None).expect("save owner");

        let cfg = GlossaryExpandConfig {
            max_expansions: 2,
            ..GlossaryExpandConfig::default()
        };

        // Guest scoped to team-a sees ONLY team-a entries (never team-b or owner unscoped).
        let guest_a_scopes = vec!["team-a".to_string()];
        let res_a = expand_query_from_store_scoped(
            &paths,
            concat!("zephyr sk-", "proj-abcdefghijklmnopqrstuvwxyz123456"),
            &cfg,
            None,
            Some(&guest_a_scopes),
        )
        .expect("guest a query");

        assert_eq!(res_a.redacted_secret_count, 1);
        assert!(!res_a.redacted_query.contains("sk-"));
        assert!(res_a.expanded_terms.len() <= 2);
        let terms_a: Vec<&str> = res_a
            .expanded_terms
            .iter()
            .map(|e| e.term.as_str())
            .collect();
        assert!(terms_a.contains(&"alpha-engine"));
        assert!(terms_a.contains(&"โครงการลับเอ"));
        assert!(!terms_a.contains(&"beta-engine"));
        assert!(!terms_a.contains(&"owner-private-alias"));

        // Cross-scope request by guest-a for team-b must fail closed.
        let err = expand_query_from_store_scoped(
            &paths,
            "zephyr",
            &cfg,
            Some("team-b"),
            Some(&guest_a_scopes),
        )
        .expect_err("cross-scope query must fail closed");
        assert!(err.to_string().contains("forbidden scope"));

        // Drift cap enforcement when many expansions exist.
        let strict_cap = GlossaryExpandConfig {
            max_expansions: 2,
            ..GlossaryExpandConfig::default()
        };
        let capped = expand_query_with_glossary("k8s pg auth llm rag ci pr", &[], &strict_cap, None, None)
            .expect("capped expand");
        assert_eq!(capped.expanded_terms.len(), 2);
        assert!(capped.truncated_by_drift_cap);
    }
}
