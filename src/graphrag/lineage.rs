//! Causal Decision-Lineage & Counterfactual "Why?" Provenance Engine for PanyaForge.
//!
//! Reconstructs why architectural and engineering decisions were made — linking
//! triggering problems (`BugFix` memories and inline incident cues), supporting
//! rationale and quotes, rejected counterfactual alternatives, affected code
//! artifacts, and current active/superseded/disputed status across explicit
//! memories, ingested ADR/architecture documents, and the persisted bi-temporal
//! Knowledge Graph — in 100% Pure Rust (English + Thai native, zero LLM required).

use crate::brain::ingest::load_documents;
use crate::brain::memory::load_all_memories;
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::{BrainDocKind, BrainDocument, MemoryItem, MemoryKind};
use crate::config::{truncate_chars, StorePaths};
use crate::graphrag::load_graph_snapshot_scoped;
use crate::graphrag::temporal::{
    analyze_bitemporal_graph, BiTemporalAnalysis, FactStatus, TemporalFact,
};
use crate::rag::tokenizer::{is_stopword, tokenize};
use anyhow::Result;
use chrono::{DateTime, NaiveDate, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::OnceLock;

const DEFAULT_SCOPE: &str = "default";
const MAX_EXPLAIN_DECISIONS: usize = 5;
const SUMMARY_MAX_CHARS: usize = 240;
const TITLE_MAX_CHARS: usize = 100;
const CLAUSE_MAX_CHARS: usize = 220;
const MAX_CUES_PER_FIELD: usize = 6;
const MAX_RELATED_FILES: usize = 32;
const MIN_BUGFIX_SHARED_TOKENS: usize = 2;
const RECENCY_HALF_LIFE_DAYS: f64 = 90.0;
const THAI_NGRAM_MIN_OVERLAP: f64 = 0.35;

/// Tags that qualify any memory (regardless of [`MemoryKind`]) as a decision record.
const DECISION_TAGS: &[&str] = &[
    "adr",
    "decision",
    "standing_rule",
    "standing-rule",
    "architecture",
];

/// Longer document markers checked by substring match on title, path, or tags.
const ADR_SUBSTRING_MARKERS: &[&str] = &[
    "decision",
    "architecture",
    "postmortem",
    "migration",
    "การตัดสินใจ",
];

/// Short ASCII document markers checked on segment/word boundaries to avoid false positives
/// such as `address.md` or `surface.md`.
const ADR_SEGMENT_MARKERS: &[&str] = &["adr", "rfc"];

/// English rationale cues matched ASCII case-insensitively on word boundaries.
const EN_RATIONALE_CUES: &[&str] = &[
    "rationale:",
    "reason:",
    "in order to",
    "to avoid",
    "so that",
    "because",
    "since",
    "trade-off",
    "trade off",
    "tradeoff",
];

/// Thai rationale cues matched as UTF-8 substrings.
const TH_RATIONALE_CUES: &[&str] = &["เนื่องจาก", "เหตุผล", "เพราะ", "เพื่อ"];

/// English rejected-alternative / counterfactual cues matched ASCII case-insensitively.
const EN_REJECTED_CUES: &[&str] = &[
    "instead of",
    "rather than",
    "not using",
    "rejected",
    "avoided",
    "dropped",
    "over ",
];

/// Choice verbs that validate `"over "` as a rejected-alternative comparison rather than
/// a temporal/numeric preposition (e.g. `"over 100ms"` or `"over time"`).
const EN_OVER_CHOICE_VERBS: &[&str] = &[
    "chose",
    "choose",
    "chosen",
    "picked",
    "pick",
    "selected",
    "select",
    "preferred",
    "prefer",
    "favored",
    "favor",
    "opted",
    "adopted",
    "adopt",
    "used",
    "use",
    "using",
];

/// Thai rejected-alternative / counterfactual cues matched as UTF-8 substrings.
const TH_REJECTED_CUES: &[&str] = &["แทนที่จะ", "ไม่เลือก", "ไม่ใช้", "ปฏิเสธ", "เลิกใช้"];

/// English inline problem cues matched ASCII case-insensitively on word boundaries.
const EN_PROBLEM_CUES: &[&str] = &[
    "bug",
    "bugs",
    "crash",
    "crashes",
    "crashed",
    "overflow",
    "overflows",
    "timeout",
    "timeouts",
    "leak",
    "leaks",
    "leaked",
    "issue",
    "issues",
    "failed",
    "failure",
    "oom",
    "deadlock",
    "panic",
    "corruption",
    "bottleneck",
];

/// Thai inline problem cues matched as UTF-8 substrings.
const TH_PROBLEM_CUES: &[&str] = &["บั๊ก", "พัง", "ช้า", "ปัญหา"];

/// English question/intent words stripped when tokenizing a "Why?" topic.
const EN_TOPIC_QUESTION_WORDS: &[&str] = &[
    "why",
    "did",
    "do",
    "does",
    "we",
    "us",
    "our",
    "i",
    "you",
    "they",
    "choose",
    "chose",
    "chosen",
    "pick",
    "picked",
    "select",
    "selected",
    "use",
    "used",
    "using",
    "decide",
    "decided",
    "adopt",
    "adopted",
    "switch",
    "switched",
    "migrate",
    "migrated",
    "what",
    "how",
    "when",
    "where",
    "which",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "the",
    "a",
    "an",
    "to",
    "for",
    "of",
    "in",
    "on",
    "with",
    "about",
    "over",
    "instead",
    "reason",
    "rationale",
    "decision",
];

/// Thai question/intent prefixes stripped from the start of whitespace-delimited topic
/// segments (ordered longest-first so compound prefixes strip cleanly without corrupting
/// inner nouns like `ผู้ใช้` or `เข้าถึง`).
const TH_TOPIC_PREFIXES: &[&str] = &[
    "ทำไมถึงเลือกใช้",
    "ทำไมถึงไม่เลือก",
    "ทำไมถึงไม่ใช้",
    "ทำไมถึงตัดสินใจ",
    "ทำไมเราถึง",
    "ทำไมถึง",
    "ตัดสินใจใช้",
    "เปลี่ยนมาใช้",
    "เลือกใช้",
    "ไม่เลือก",
    "ไม่ใช้",
    "ตัดสินใจ",
    "ทำไม",
    "เหตุผล",
    "เลือก",
    "ถึง",
    "ใช้",
    "เรา",
    "จึง",
];

/// Standalone Thai question/filler tokens excluded after tokenization.
const TH_TOPIC_STOPWORDS: &[&str] = &[
    "ทำไม",
    "ถึง",
    "เลือก",
    "ใช้",
    "ตัดสินใจ",
    "เปลี่ยน",
    "เพราะ",
    "อะไร",
    "เหตุผล",
    "เรื่อง",
    "ของ",
    "ที่",
    "ใน",
    "กับ",
    "แทน",
    "ไม่",
    "เรา",
    "จึง",
    "ครับ",
    "ค่ะ",
    "คะ",
    "นะ",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LineageNodeKind {
    Problem,
    Evidence,
    #[default]
    Decision,
    AlternativeRejected,
    CodeArtifact,
    Outcome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineageLink {
    pub kind: LineageNodeKind,
    pub label: String,
    pub detail: String,
    pub source_id: String,
    pub timestamp: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionRecord {
    pub id: String,
    pub title: String,
    pub scope: String,
    pub summary: String,
    pub rationale: Vec<String>,
    pub rejected_alternatives: Vec<String>,
    pub triggered_by_problems: Vec<String>,
    pub related_files: Vec<String>,
    pub status: String, // "active" | "superseded" | "disputed"
    pub superseded_by: Option<String>,
    pub quote: Option<String>,
    pub timestamp: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct WhyExplanation {
    pub topic: String,
    pub scope: Option<String>,
    pub matched_decisions: Vec<DecisionRecord>,
    pub causal_chain: Vec<LineageLink>,
    pub active_count: usize,
    pub superseded_count: usize,
    pub answer_en: String,
    pub answer_th: String,
    pub confidence: f64,
}

#[derive(Debug, Clone)]
struct LinkedBugFix {
    id: String,
    label: String,
    detail: String,
    timestamp: String,
}

#[derive(Debug, Clone)]
struct IndexedDecision {
    record: DecisionRecord,
    parsed_ts: Option<DateTime<Utc>>,
    raw_text: String,
    tags: Vec<String>,
    is_explicit_decision: bool,
    is_bugfix: bool,
    supersedes_id: Option<String>,
    superseded_by_timestamp: Option<String>,
    superseded_by_title: Option<String>,
    linked_bugfixes: Vec<LinkedBugFix>,
    graph_evidence: Vec<(String, String, String)>, // (label, detail, timestamp)
}

#[derive(Debug, Clone)]
struct BugFixEntry<'a> {
    item: &'a MemoryItem,
    title: String,
    summary: String,
    timestamp: String,
    parsed_ts: Option<DateTime<Utc>>,
}

struct BugFixIndex<'a> {
    entries: Vec<BugFixEntry<'a>>,
    postings_by_scope: HashMap<String, HashMap<String, Vec<usize>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MarkdownSection {
    General,
    Problem,
    Rationale,
    Alternatives,
}

/// Build a newest-first chronological timeline of scoped architectural and engineering
/// decisions extracted from Second Brain memories, ADR/architecture documents, and the
/// persisted bi-temporal Knowledge Graph.
///
/// Enforces fail-closed scoping via [`crate::brain::tokens::narrow_scopes`]: passing an
/// empty guest allowlist (`Some(&[])`) or requesting a scope outside `allowed_scopes`
/// always returns an error.
pub fn build_decision_timeline_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    limit: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<DecisionRecord>> {
    let effective_scopes = narrow_scopes(scope, allowed_scopes)?;
    if limit == 0 {
        return Ok(Vec::new());
    }

    let mut indexed = collect_indexed_decisions(paths, effective_scopes.as_deref())?;
    indexed.sort_by(|a, b| {
        compare_parsed_timestamps_desc(
            a.parsed_ts,
            &a.record.timestamp,
            b.parsed_ts,
            &b.record.timestamp,
        )
        .then_with(|| a.record.id.cmp(&b.record.id))
    });
    indexed.truncate(limit);
    Ok(indexed.into_iter().map(|entry| entry.record).collect())
}

/// Answer *"WHY did we decide `<topic>`?"* strictly within `scope` / `allowed_scopes`.
///
/// Ranks candidate [`DecisionRecord`]s by bilingual token overlap, title match, recency,
/// and active-status preference; reconstructs a chronological causal lineage chain
/// (`Problem -> Evidence -> Decision -> AlternativeRejected -> CodeArtifact -> Outcome`);
/// and synthesizes grounded English and Thai explanations with zero hallucination.
pub fn explain_why_scoped(
    paths: &StorePaths,
    topic: &str,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<WhyExplanation> {
    let effective_scopes = narrow_scopes(scope, allowed_scopes)?;
    let resolved_scope = resolve_explanation_scope(scope, effective_scopes.as_deref());
    let clean_topic = topic.trim().to_string();

    let query = TopicQuery::parse(&clean_topic);
    if query.is_empty() {
        return Ok(empty_why_explanation(clean_topic, resolved_scope));
    }

    let indexed = collect_indexed_decisions(paths, effective_scopes.as_deref())?;
    if indexed.is_empty() {
        return Ok(empty_why_explanation(clean_topic, resolved_scope));
    }

    let now = Utc::now();
    let mut scored: Vec<(f64, f64, IndexedDecision)> = indexed
        .into_iter()
        .filter_map(|candidate| {
            let (score, overlap_ratio) = score_decision_for_topic(&candidate, &query, now)?;
            Some((score, overlap_ratio, candidate))
        })
        .collect();

    if scored.is_empty() {
        return Ok(empty_why_explanation(clean_topic, resolved_scope));
    }

    scored.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| status_rank(&a.2.record.status).cmp(&status_rank(&b.2.record.status)))
            .then_with(|| {
                compare_parsed_timestamps_desc(
                    a.2.parsed_ts,
                    &a.2.record.timestamp,
                    b.2.parsed_ts,
                    &b.2.record.timestamp,
                )
            })
            .then_with(|| a.2.record.id.cmp(&b.2.record.id))
    });
    scored.truncate(MAX_EXPLAIN_DECISIONS);

    let top_overlap = scored[0].1;
    let selected: Vec<IndexedDecision> = scored.into_iter().map(|(_, _, item)| item).collect();
    let matched_decisions: Vec<DecisionRecord> = selected.iter().map(|s| s.record.clone()).collect();
    let causal_chain = build_causal_chain(&selected);

    let active_count = matched_decisions
        .iter()
        .filter(|d| d.status == "active")
        .count();
    let superseded_count = matched_decisions
        .iter()
        .filter(|d| d.status == "superseded")
        .count();
    let confidence = compute_confidence(&matched_decisions, top_overlap);

    let answer_en = render_answer_en(
        &clean_topic,
        resolved_scope.as_deref(),
        &matched_decisions,
        active_count,
        superseded_count,
    );
    let answer_th = render_answer_th(
        &clean_topic,
        resolved_scope.as_deref(),
        &matched_decisions,
        active_count,
        superseded_count,
    );

    Ok(WhyExplanation {
        topic: clean_topic,
        scope: resolved_scope,
        matched_decisions,
        causal_chain,
        active_count,
        superseded_count,
        answer_en,
        answer_th,
        confidence,
    })
}

fn resolve_explanation_scope(
    requested: Option<&str>,
    effective_scopes: Option<&[String]>,
) -> Option<String> {
    let trimmed_req = requested.map(str::trim).filter(|s| !s.is_empty());
    if trimmed_req.is_some() {
        effective_scopes
            .and_then(|scopes| scopes.first().cloned())
            .or_else(|| trimmed_req.map(ToString::to_string))
    } else {
        effective_scopes.and_then(|scopes| {
            if scopes.len() == 1 {
                Some(scopes[0].clone())
            } else {
                None
            }
        })
    }
}

fn empty_why_explanation(topic: String, scope: Option<String>) -> WhyExplanation {
    let answer_en = match scope.as_deref() {
        Some(sc) => format!("No recorded decisions found for '{topic}' in scope '{sc}'."),
        None => format!("No recorded decisions found for '{topic}'."),
    };
    let answer_th = match scope.as_deref() {
        Some(sc) => format!("ไม่พบการตัดสินใจที่บันทึกไว้สำหรับ '{topic}' ในขอบเขต '{sc}'"),
        None => format!("ไม่พบการตัดสินใจที่บันทึกไว้สำหรับ '{topic}'"),
    };
    WhyExplanation {
        topic,
        scope,
        matched_decisions: Vec::new(),
        causal_chain: Vec::new(),
        active_count: 0,
        superseded_count: 0,
        answer_en,
        answer_th,
        confidence: 0.0,
    }
}

fn collect_indexed_decisions(
    paths: &StorePaths,
    effective_scopes: Option<&[String]>,
) -> Result<Vec<IndexedDecision>> {
    let all_memories: Vec<MemoryItem> = load_all_memories(paths)?
        .into_iter()
        .filter(|m| namespace_matches(&m.namespace, effective_scopes))
        .collect();

    let all_docs: Vec<BrainDocument> = load_documents(paths)?
        .into_iter()
        .filter(|d| namespace_matches(&d.namespace, effective_scopes))
        .collect();

    // Read-only consult of the persisted Knowledge Graph snapshot (never triggers a rebuild).
    let bitemporal = load_graph_snapshot_scoped(paths, effective_scopes)?
        .filter(|snap| !snap.edges.is_empty())
        .map(|snap| analyze_bitemporal_graph(&snap));

    let superseded_by_map = build_superseded_by_map(&all_memories);
    let bugfixes = BugFixIndex::build(&all_memories);

    let mut entries = Vec::new();

    for mem in &all_memories {
        if !is_decision_memory(mem) {
            continue;
        }
        let entry = build_decision_from_memory(mem, &superseded_by_map, &bugfixes);
        entries.push(entry);
    }

    for doc in &all_docs {
        if !is_decision_document(doc) {
            continue;
        }
        let entry = build_decision_from_document(doc, &bugfixes);
        entries.push(entry);
    }

    if let Some(ref analysis) = bitemporal {
        apply_bitemporal_status(&mut entries, analysis);
    }

    Ok(entries)
}

fn normalize_scope_str(scope: &str) -> &str {
    let trimmed = scope.trim();
    if trimmed.is_empty() {
        DEFAULT_SCOPE
    } else {
        trimmed
    }
}

fn normalize_scope(scope: &str) -> String {
    normalize_scope_str(scope).to_string()
}

fn namespace_matches(namespace: &str, allowed: Option<&[String]>) -> bool {
    let Some(scopes) = allowed else {
        return true;
    };
    let ns = normalize_scope_str(namespace);
    scopes.iter().any(|s| s.eq_ignore_ascii_case(ns))
}

fn is_decision_memory(mem: &MemoryItem) -> bool {
    if matches!(
        mem.kind,
        MemoryKind::Decision | MemoryKind::Preference | MemoryKind::BugFix | MemoryKind::ProjectFact
    ) {
        return true;
    }
    mem.tags.iter().any(|tag| {
        let lower = tag.trim().to_ascii_lowercase();
        DECISION_TAGS.iter().any(|expected| lower == *expected)
    })
}

fn is_decision_document(doc: &BrainDocument) -> bool {
    // Avoid duplicating explicit memories synced into documents.jsonl.
    if doc.kind == BrainDocKind::Memory {
        return false;
    }

    let mut candidates: Vec<&str> = Vec::with_capacity(doc.tags.len() + 3);
    candidates.push(&doc.title);
    candidates.push(&doc.source);
    if let Some(ref path) = doc.source_path {
        candidates.push(path);
    }
    for tag in &doc.tags {
        candidates.push(tag);
    }

    candidates.into_iter().any(text_indicates_adr_doc)
}

fn text_indicates_adr_doc(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_lowercase();
    if ADR_SUBSTRING_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
    {
        return true;
    }
    lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|seg| !seg.is_empty() && ADR_SEGMENT_MARKERS.contains(&seg))
}

fn build_superseded_by_map(memories: &[MemoryItem]) -> HashMap<String, &MemoryItem> {
    let mut map: HashMap<String, &MemoryItem> = HashMap::new();
    for mem in memories {
        let Some(old_id) = mem
            .supersedes
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        if old_id == mem.id {
            continue;
        }
        let replace = match map.get(old_id) {
            None => true,
            Some(existing) => {
                compare_timestamps_desc(memory_timestamp(mem), memory_timestamp(existing))
                    .then_with(|| mem.id.cmp(&existing.id))
                    == Ordering::Less
            }
        };
        if replace {
            map.insert(old_id.to_string(), mem);
        }
    }
    map
}

impl<'a> BugFixIndex<'a> {
    fn build(memories: &'a [MemoryItem]) -> Self {
        let mut entries = Vec::new();
        let mut postings_by_scope: HashMap<String, HashMap<String, Vec<usize>>> = HashMap::new();

        for item in memories {
            if item.kind != MemoryKind::BugFix {
                continue;
            }
            let scope_lower = normalize_scope_str(&item.namespace).to_ascii_lowercase();
            let title = derive_memory_title(item);
            let summary = summarize_text(&item.content, SUMMARY_MAX_CHARS);
            let timestamp = memory_timestamp(item).to_string();
            let parsed_ts = parse_flexible_ts(&timestamp);
            let combined = format!("{} {} {}", title, item.content, item.tags.join(" "));
            let tokens = extract_non_stopword_tokens(&combined);

            let entry_idx = entries.len();
            entries.push(BugFixEntry {
                item,
                title,
                summary,
                timestamp,
                parsed_ts,
            });

            if !tokens.is_empty() {
                let scope_postings = postings_by_scope.entry(scope_lower).or_default();
                for tok in tokens {
                    scope_postings.entry(tok).or_default().push(entry_idx);
                }
            }
        }

        Self {
            entries,
            postings_by_scope,
        }
    }

    fn has_scope(&self, scope_lower: &str) -> bool {
        self.postings_by_scope.contains_key(scope_lower)
    }

    fn match_related(
        &self,
        decision_id: &str,
        scope_lower: &str,
        decision_tokens: &HashSet<String>,
    ) -> Vec<LinkedBugFix> {
        if decision_tokens.is_empty() {
            return Vec::new();
        }
        let Some(scope_postings) = self.postings_by_scope.get(scope_lower) else {
            return Vec::new();
        };

        let mut shared_counts: HashMap<usize, usize> = HashMap::new();
        for tok in decision_tokens {
            if let Some(posting_list) = scope_postings.get(tok) {
                for &bug_idx in posting_list {
                    if self.entries[bug_idx].item.id != decision_id {
                        *shared_counts.entry(bug_idx).or_insert(0) += 1;
                    }
                }
            }
        }

        let mut matches: Vec<(usize, &BugFixEntry<'a>)> = shared_counts
            .into_iter()
            .filter_map(|(bug_idx, shared)| {
                (shared >= MIN_BUGFIX_SHARED_TOKENS).then_some((shared, &self.entries[bug_idx]))
            })
            .collect();

        matches.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| {
                    compare_parsed_timestamps_desc(
                        a.1.parsed_ts,
                        &a.1.timestamp,
                        b.1.parsed_ts,
                        &b.1.timestamp,
                    )
                })
                .then_with(|| a.1.item.id.cmp(&b.1.item.id))
        });
        matches.truncate(MAX_CUES_PER_FIELD);

        matches
            .into_iter()
            .map(|(_, bug)| LinkedBugFix {
                id: bug.item.id.clone(),
                label: bug.title.clone(),
                detail: bug.summary.clone(),
                timestamp: bug.timestamp.clone(),
            })
            .collect()
    }
}

fn build_decision_from_memory(
    mem: &MemoryItem,
    superseded_by_map: &HashMap<String, &MemoryItem>,
    bugfixes: &BugFixIndex<'_>,
) -> IndexedDecision {
    let scope = normalize_scope(&mem.namespace);
    let scope_lower = scope.to_ascii_lowercase();
    let title = derive_memory_title(mem);
    let summary = summarize_text(&mem.content, SUMMARY_MAX_CHARS);
    let timestamp = memory_timestamp(mem).to_string();
    let parsed_ts = parse_flexible_ts(&timestamp);
    let raw_text = format!("{title}\n{}", mem.content);

    let extracted = extract_causal_cues(&mem.content, false);
    let mut related_files = extracted.related_files;
    if let Some(ref src_ref) = mem.source_ref {
        for path in extract_related_files(src_ref) {
            if related_files.len() >= MAX_RELATED_FILES {
                break;
            }
            push_unique_ci(&mut related_files, path);
        }
    }
    related_files.truncate(MAX_RELATED_FILES);

    let linked_bugfixes = if bugfixes.has_scope(&scope_lower) {
        let decision_tokens = extract_non_stopword_tokens(&format!(
            "{title} {} {}",
            mem.content,
            mem.tags.join(" ")
        ));
        bugfixes.match_related(&mem.id, &scope_lower, &decision_tokens)
    } else {
        Vec::new()
    };

    let mut triggered_by_problems = Vec::new();
    for bug in &linked_bugfixes {
        push_unique_ci(&mut triggered_by_problems, bug.label.clone());
    }
    for prob in extracted.problems {
        push_unique_ci(&mut triggered_by_problems, prob);
    }
    triggered_by_problems.truncate(MAX_CUES_PER_FIELD);

    let (status, superseded_by, superseded_by_timestamp, superseded_by_title) =
        if let Some(newer) = superseded_by_map.get(&mem.id) {
            (
                "superseded".to_string(),
                Some(newer.id.clone()),
                Some(memory_timestamp(newer).to_string()),
                Some(derive_memory_title(newer)),
            )
        } else {
            ("active".to_string(), None, None, None)
        };

    let quote = mem
        .metadata
        .get("quote")
        .map(String::as_str)
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .map(ToString::to_string);

    let record = DecisionRecord {
        id: mem.id.clone(),
        title,
        scope,
        summary,
        rationale: extracted.rationale,
        rejected_alternatives: extracted.rejected_alternatives,
        triggered_by_problems,
        related_files,
        status,
        superseded_by,
        quote,
        timestamp,
    };

    IndexedDecision {
        record,
        parsed_ts,
        raw_text,
        tags: mem.tags.clone(),
        is_explicit_decision: mem.kind == MemoryKind::Decision
            || mem
                .tags
                .iter()
                .any(|t| t.eq_ignore_ascii_case("adr") || t.eq_ignore_ascii_case("decision")),
        is_bugfix: mem.kind == MemoryKind::BugFix,
        supersedes_id: mem
            .supersedes
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string),
        superseded_by_timestamp,
        superseded_by_title,
        linked_bugfixes,
        graph_evidence: Vec::new(),
    }
}

fn build_decision_from_document(
    doc: &BrainDocument,
    bugfixes: &BugFixIndex<'_>,
) -> IndexedDecision {
    let scope = normalize_scope(&doc.namespace);
    let scope_lower = scope.to_ascii_lowercase();
    let title = derive_document_title(doc);
    let summary = summarize_markdown_document(&doc.content, SUMMARY_MAX_CHARS);
    let timestamp = document_timestamp(doc).to_string();
    let parsed_ts = parse_flexible_ts(&timestamp);
    let raw_text = format!("{title}\n{}", doc.content);

    let extracted = extract_causal_cues(&doc.content, true);
    let mut related_files = extracted.related_files;
    if let Some(ref src_path) = doc.source_path {
        let trimmed = src_path.trim();
        if !trimmed.is_empty() && related_files.len() < MAX_RELATED_FILES {
            let paths = extract_related_files(trimmed);
            if paths.is_empty() {
                push_unique_ci(&mut related_files, trimmed.to_string());
            } else {
                for p in paths {
                    if related_files.len() >= MAX_RELATED_FILES {
                        break;
                    }
                    push_unique_ci(&mut related_files, p);
                }
            }
        }
    }
    related_files.truncate(MAX_RELATED_FILES);

    let linked_bugfixes = if bugfixes.has_scope(&scope_lower) {
        let decision_tokens = extract_non_stopword_tokens(&format!(
            "{title} {} {}",
            doc.content,
            doc.tags.join(" ")
        ));
        bugfixes.match_related(&doc.id, &scope_lower, &decision_tokens)
    } else {
        Vec::new()
    };

    let mut triggered_by_problems = Vec::new();
    for bug in &linked_bugfixes {
        push_unique_ci(&mut triggered_by_problems, bug.label.clone());
    }
    for prob in extracted.problems {
        push_unique_ci(&mut triggered_by_problems, prob);
    }
    triggered_by_problems.truncate(MAX_CUES_PER_FIELD);

    let quote = doc
        .metadata
        .get("quote")
        .map(String::as_str)
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .map(ToString::to_string)
        .or_else(|| extract_markdown_blockquote(&doc.content));

    let record = DecisionRecord {
        id: doc.id.clone(),
        title,
        scope,
        summary,
        rationale: extracted.rationale,
        rejected_alternatives: extracted.rejected_alternatives,
        triggered_by_problems,
        related_files,
        status: "active".to_string(),
        superseded_by: None,
        quote,
        timestamp,
    };

    IndexedDecision {
        record,
        parsed_ts,
        raw_text,
        tags: doc.tags.clone(),
        is_explicit_decision: true,
        is_bugfix: false,
        supersedes_id: None,
        superseded_by_timestamp: None,
        superseded_by_title: None,
        linked_bugfixes,
        graph_evidence: Vec::new(),
    }
}

enum PreparedEntity {
    Ascii(String),
    Unicode(String),
}

impl PreparedEntity {
    fn from_raw(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.chars().count() < 2 {
            return None;
        }
        if trimmed.is_ascii() {
            Some(Self::Ascii(trimmed.to_ascii_lowercase()))
        } else {
            Some(Self::Unicode(trimmed.to_string()))
        }
    }

    fn matches(&self, haystack: &str) -> bool {
        match self {
            Self::Ascii(lower) => find_ascii_phrase_ci(haystack, lower).is_some(),
            Self::Unicode(needle) => !haystack.is_ascii() && haystack.contains(needle.as_str()),
        }
    }

    fn requires_unicode(&self) -> bool {
        matches!(self, Self::Unicode(_))
    }

    fn anchor_word(&self) -> Option<&str> {
        match self {
            Self::Ascii(lower) => extract_ascii_anchor_word(lower),
            Self::Unicode(_) => None,
        }
    }
}

fn extract_ascii_anchor_word(needle_lower: &str) -> Option<&str> {
    let bytes = needle_lower.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let first_is_alnum = bytes[0].is_ascii_alphanumeric();
    let last_is_alnum = bytes[bytes.len() - 1].is_ascii_alphanumeric();

    let mut best: Option<&str> = None;
    let mut i = 0;
    while i < bytes.len() {
        if !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let end = i;

        let left_bounded = start > 0 || first_is_alnum;
        let right_bounded = end < bytes.len() || last_is_alnum;
        if left_bounded && right_bounded {
            let word = &needle_lower[start..end];
            if best.is_none_or(|prev| word.len() > prev.len()) {
                best = Some(word);
            }
        }
    }
    best
}

struct PreparedFact<'a> {
    fact: &'a TemporalFact,
    source: PreparedEntity,
    target: PreparedEntity,
}

fn apply_bitemporal_status(entries: &mut [IndexedDecision], analysis: &BiTemporalAnalysis) {
    if analysis.facts.is_empty() || entries.is_empty() {
        return;
    }

    let facts_by_edge_id: HashMap<&str, &TemporalFact> = analysis
        .facts
        .iter()
        .map(|f| (f.edge_id.as_str(), f))
        .collect();

    let mut prepared_facts: Vec<PreparedFact<'_>> = Vec::with_capacity(analysis.facts.len());
    let mut facts_by_anchor: HashMap<String, Vec<usize>> = HashMap::new();
    let mut fallback_facts: Vec<usize> = Vec::new();

    for fact in &analysis.facts {
        let (Some(source), Some(target)) = (
            PreparedEntity::from_raw(&fact.source_name),
            PreparedEntity::from_raw(&fact.target_name),
        ) else {
            continue;
        };

        let anchor = match (source.anchor_word(), target.anchor_word()) {
            (Some(a), Some(b)) => Some(if a.len() >= b.len() { a } else { b }.to_string()),
            (Some(a), None) => Some(a.to_string()),
            (None, Some(b)) => Some(b.to_string()),
            (None, None) => None,
        };

        let idx = prepared_facts.len();
        prepared_facts.push(PreparedFact {
            fact,
            source,
            target,
        });

        if let Some(word) = anchor {
            facts_by_anchor.entry(word).or_default().push(idx);
        } else {
            fallback_facts.push(idx);
        }
    }

    if prepared_facts.is_empty() {
        return;
    }

    let mut visited_epoch = vec![0u32; prepared_facts.len()];
    let mut epoch = 0u32;
    let mut candidate_indices: Vec<usize> = Vec::new();
    let mut word_buf = String::new();

    for entry in entries {
        epoch = epoch.wrapping_add(1);
        if epoch == 0 {
            visited_epoch.fill(0);
            epoch = 1;
        }
        candidate_indices.clear();

        if !facts_by_anchor.is_empty() {
            let bytes = entry.raw_text.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                if !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                    continue;
                }
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                word_buf.clear();
                for &b in &bytes[start..i] {
                    word_buf.push(char::from(b.to_ascii_lowercase()));
                }
                if let Some(indices) = facts_by_anchor.get(word_buf.as_str()) {
                    for &idx in indices {
                        if visited_epoch[idx] != epoch {
                            visited_epoch[idx] = epoch;
                            candidate_indices.push(idx);
                        }
                    }
                }
            }
        }

        if !fallback_facts.is_empty() {
            let raw_is_ascii = entry.raw_text.is_ascii();
            for &idx in &fallback_facts {
                let pf = &prepared_facts[idx];
                if raw_is_ascii && (pf.source.requires_unicode() || pf.target.requires_unicode()) {
                    continue;
                }
                if visited_epoch[idx] != epoch {
                    visited_epoch[idx] = epoch;
                    candidate_indices.push(idx);
                }
            }
        }

        if candidate_indices.is_empty() {
            continue;
        }
        // Restore deterministic `analysis.facts` order.
        candidate_indices.sort_unstable();

        let mut rejected_joined: Option<String> = None;
        let mut active_text: Option<String> = None;

        for &idx in &candidate_indices {
            let pf = &prepared_facts[idx];
            if !pf.source.matches(&entry.raw_text) || !pf.target.matches(&entry.raw_text) {
                continue;
            }
            let fact = pf.fact;

            if let Some(ev) = fact.evidence.first() {
                let label = format!("{} {} {}", fact.source_name, fact.relation, fact.target_name);
                if entry.graph_evidence.len() < 2
                    && !entry.graph_evidence.iter().any(|(l, _, _)| l == &label)
                {
                    entry.graph_evidence.push((
                        label,
                        truncate_chars(ev.trim(), CLAUSE_MAX_CHARS),
                        fact.valid_from.clone(),
                    ));
                }
            }

            // Do not override an explicit memory-level supersede chain.
            if entry.record.status == "superseded" && entry.record.superseded_by.is_some() {
                continue;
            }

            match fact.status {
                FactStatus::Superseded => {
                    let newer_fact = fact
                        .superseded_by_edge_id
                        .as_deref()
                        .and_then(|eid| facts_by_edge_id.get(eid).copied());

                    // If this decision is actually the NEWER migration decision that rejects the
                    // older target and adopts the newer target, do not mark it superseded.
                    let rej = rejected_joined
                        .get_or_insert_with(|| entry.record.rejected_alternatives.join(" "));
                    let act = active_text.get_or_insert_with(|| {
                        format!("{}\n{}", entry.record.title, entry.record.summary)
                    });
                    let is_newer_migration = newer_fact.is_some_and(|nf| {
                        PreparedEntity::from_raw(&nf.target_name)
                            .is_some_and(|target| target.matches(act))
                            && pf.target.matches(rej)
                    });
                    if is_newer_migration {
                        continue;
                    }

                    entry.record.status = "superseded".to_string();
                    if let Some(nf) = newer_fact {
                        entry.record.superseded_by = Some(format!(
                            "{} ({} {} {})",
                            nf.edge_id, nf.source_name, nf.relation, nf.target_name
                        ));
                        entry.superseded_by_timestamp = Some(nf.valid_from.clone());
                        entry.superseded_by_title =
                            Some(format!("{} {} {}", nf.source_name, nf.relation, nf.target_name));
                    } else {
                        entry.record.superseded_by = fact.superseded_by_edge_id.clone();
                    }
                }
                FactStatus::Disputed => {
                    let rej = rejected_joined
                        .get_or_insert_with(|| entry.record.rejected_alternatives.join(" "));
                    if entry.record.status == "active" && !pf.target.matches(rej) {
                        entry.record.status = "disputed".to_string();
                    }
                }
                FactStatus::Active => {}
            }
        }
    }
}

struct ExtractedCues {
    rationale: Vec<String>,
    rejected_alternatives: Vec<String>,
    problems: Vec<String>,
    related_files: Vec<String>,
}

fn extract_causal_cues(text: &str, parse_markdown_sections: bool) -> ExtractedCues {
    let mut rationale = Vec::new();
    let mut rejected_alternatives = Vec::new();
    let mut problems = Vec::new();
    let related_files = extract_related_files(text);

    let mut current_section = MarkdownSection::General;

    for raw_line in text.lines() {
        if rationale.len() >= MAX_CUES_PER_FIELD
            && rejected_alternatives.len() >= MAX_CUES_PER_FIELD
            && problems.len() >= MAX_CUES_PER_FIELD
        {
            break;
        }

        let trimmed_line = raw_line.trim();
        if trimmed_line.is_empty() {
            continue;
        }

        if parse_markdown_sections && trimmed_line.starts_with('#') {
            current_section = classify_markdown_heading(trimmed_line);
            continue;
        }

        let cleaned_line = strip_list_prefix(trimmed_line);
        if cleaned_line.is_empty() {
            continue;
        }

        let mut line_had_rationale = false;
        let mut line_had_rejected = false;
        let mut line_had_problem = false;

        for sentence in split_sentences_utf8(cleaned_line) {
            if rationale.len() >= MAX_CUES_PER_FIELD
                && rejected_alternatives.len() >= MAX_CUES_PER_FIELD
                && problems.len() >= MAX_CUES_PER_FIELD
            {
                break;
            }

            let trimmed = sentence.trim();
            if trimmed.chars().count() < 4 {
                continue;
            }

            if let Some(clause) = (rationale.len() < MAX_CUES_PER_FIELD)
                .then(|| extract_rationale_clause(trimmed))
                .flatten()
            {
                push_unique_ci(&mut rationale, clause);
                line_had_rationale = true;
            }
            if let Some(clause) = (rejected_alternatives.len() < MAX_CUES_PER_FIELD)
                .then(|| extract_rejected_clause(trimmed))
                .flatten()
            {
                push_unique_ci(&mut rejected_alternatives, clause);
                line_had_rejected = true;
            }
            if problems.len() < MAX_CUES_PER_FIELD && contains_problem_cue(trimmed) {
                push_unique_ci(&mut problems, truncate_chars(trimmed, CLAUSE_MAX_CHARS));
                line_had_problem = true;
            }
        }

        if parse_markdown_sections {
            match current_section {
                MarkdownSection::Rationale
                    if !line_had_rationale && rationale.len() < MAX_CUES_PER_FIELD =>
                {
                    push_unique_ci(&mut rationale, truncate_chars(cleaned_line, CLAUSE_MAX_CHARS));
                }
                MarkdownSection::Alternatives
                    if !line_had_rejected && rejected_alternatives.len() < MAX_CUES_PER_FIELD =>
                {
                    push_unique_ci(
                        &mut rejected_alternatives,
                        truncate_chars(cleaned_line, CLAUSE_MAX_CHARS),
                    );
                }
                MarkdownSection::Problem
                    if !line_had_problem && problems.len() < MAX_CUES_PER_FIELD =>
                {
                    push_unique_ci(&mut problems, truncate_chars(cleaned_line, CLAUSE_MAX_CHARS));
                }
                _ => {}
            }
        }
    }

    rationale.truncate(MAX_CUES_PER_FIELD);
    rejected_alternatives.truncate(MAX_CUES_PER_FIELD);
    problems.truncate(MAX_CUES_PER_FIELD);

    ExtractedCues {
        rationale,
        rejected_alternatives,
        problems,
        related_files,
    }
}

fn classify_markdown_heading(line: &str) -> MarkdownSection {
    let heading = line.trim_start_matches('#').trim().to_lowercase();
    if heading.contains("alternative")
        || heading.contains("rejected")
        || heading.contains("counterfactual")
        || heading.contains("ทางเลือก")
        || heading.contains("ไม่เลือก")
    {
        MarkdownSection::Alternatives
    } else if heading.contains("rationale")
        || heading.contains("reason")
        || heading.contains("why")
        || heading.contains("motivation")
        || heading.contains("tradeoff")
        || heading.contains("trade-off")
        || heading.contains("เหตุผล")
    {
        MarkdownSection::Rationale
    } else if heading.contains("problem")
        || heading.contains("incident")
        || heading.contains("symptom")
        || heading.contains("root cause")
        || heading.contains("ปัญหา")
    {
        MarkdownSection::Problem
    } else {
        MarkdownSection::General
    }
}

fn strip_list_prefix(line: &str) -> &str {
    let trimmed = line.trim();
    if let Some(rest) = trimmed
        .strip_prefix("- ")
        .or_else(|| trimmed.strip_prefix("* "))
        .or_else(|| trimmed.strip_prefix("• "))
        .or_else(|| trimmed.strip_prefix("> "))
    {
        return rest.trim();
    }
    // Handle numbered lists like "1. foo" or "12) foo".
    let bytes = trimmed.as_bytes();
    let mut digits = 0;
    while digits < bytes.len() && bytes[digits].is_ascii_digit() {
        digits += 1;
    }
    if digits > 0
        && digits + 1 < bytes.len()
        && (bytes[digits] == b'.' || bytes[digits] == b')')
        && bytes[digits + 1].is_ascii_whitespace()
    {
        return trimmed[digits + 1..].trim();
    }
    trimmed
}

/// Split a single line into UTF-8-safe sentences without breaking inside file paths
/// (`src/graphrag/lineage.rs`) or decimal/version numbers (`v0.2.0`).
fn split_sentences_utf8(line: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let chars: Vec<(usize, char)> = line.char_indices().collect();

    for (idx, &(byte_pos, ch)) in chars.iter().enumerate() {
        let next_char = chars.get(idx + 1).map(|&(_, c)| c);
        let prev_char = idx
            .checked_sub(1)
            .and_then(|i| chars.get(i))
            .map(|&(_, c)| c);

        let is_break = match ch {
            ';' | '!' | '?' | '。' => true,
            '.' => {
                let followed_by_space_or_end = next_char.is_none_or(char::is_whitespace);
                let preceded_by_digit_and_followed_by_digit =
                    prev_char.is_some_and(|c| c.is_ascii_digit())
                        && next_char.is_some_and(|c| c.is_ascii_digit());
                followed_by_space_or_end && !preceded_by_digit_and_followed_by_digit
            }
            _ => false,
        };

        if is_break {
            let segment = line[start..byte_pos].trim();
            if !segment.is_empty() {
                parts.push(segment);
            }
            start = byte_pos + ch.len_utf8();
        }
    }

    if start < line.len() {
        let tail = line[start..].trim();
        if !tail.is_empty() {
            parts.push(tail);
        }
    }

    if parts.is_empty() && !line.trim().is_empty() {
        parts.push(line.trim());
    }
    parts
}

fn find_earliest_rationale_cue(sentence: &str) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;

    for cue in EN_RATIONALE_CUES {
        if let Some(span) = find_ascii_phrase_ci(sentence, cue) {
            if best.is_none_or(|b| span.0 < b.0) {
                best = Some(span);
            }
        }
    }
    for cue in TH_RATIONALE_CUES {
        if let Some(start) = sentence.find(cue) {
            let span = (start, start + cue.len());
            if best.is_none_or(|b| span.0 < b.0) {
                best = Some(span);
            }
        }
    }
    best
}

fn find_earliest_rejected_cue(sentence: &str) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;

    for cue in EN_REJECTED_CUES {
        let span = if *cue == "over " {
            find_valid_over_cue(sentence)
        } else {
            find_ascii_phrase_ci(sentence, cue)
        };
        if let Some(span) = span {
            if best.is_none_or(|b| span.0 < b.0) {
                best = Some(span);
            }
        }
    }
    for cue in TH_REJECTED_CUES {
        if let Some(start) = sentence.find(cue) {
            let span = (start, start + cue.len());
            if best.is_none_or(|b| span.0 < b.0) {
                best = Some(span);
            }
        }
    }
    best
}

fn find_valid_over_cue(sentence: &str) -> Option<(usize, usize)> {
    let (start, end) = find_ascii_phrase_ci(sentence, "over ")?;
    let before = &sentence[..start];
    let after = sentence[end..].trim_start();
    if after.is_empty() {
        return None;
    }
    let after_first = after.chars().next()?;
    if after_first.is_ascii_digit() {
        return None;
    }
    let has_choice_verb = EN_OVER_CHOICE_VERBS
        .iter()
        .any(|verb| find_ascii_phrase_ci(before, verb).is_some());
    if has_choice_verb {
        Some((start, end))
    } else {
        None
    }
}

fn extract_rationale_clause(sentence: &str) -> Option<String> {
    let (start, end) = find_earliest_rationale_cue(sentence)?;
    let tail = sentence[start..].trim().trim_end_matches(['.', ',', ';']);
    let after_cue = sentence[end..].trim();

    let chosen = if after_cue.chars().count() < 4 {
        sentence.trim()
    } else {
        tail
    };
    let clean = truncate_chars(chosen, CLAUSE_MAX_CHARS);
    if clean.is_empty() {
        None
    } else {
        Some(clean)
    }
}

fn extract_rejected_clause(sentence: &str) -> Option<String> {
    let (start, end) = find_earliest_rejected_cue(sentence)?;

    // Stop the rejected-alternative slice before a subsequent rationale cue in the same sentence
    // (e.g. "chose Rust instead of Python because ..." -> "instead of Python").
    let slice_end = find_earliest_rationale_cue(&sentence[end..])
        .map_or(sentence.len(), |(rel_start, _)| end + rel_start);

    let raw_clause = sentence[start..slice_end]
        .trim()
        .trim_end_matches([',', ';', '.']);
    let after_cue = sentence[end..slice_end]
        .trim()
        .trim_end_matches([',', ';', '.']);

    // If the cue appears at the end (e.g. "Postgres was rejected"), keep the full clause
    // preceding any rationale cue so the rejected option name is preserved.
    let chosen = if after_cue.chars().count() < 2 {
        sentence[..slice_end]
            .trim()
            .trim_end_matches([',', ';', '.'])
    } else {
        raw_clause
    };

    let clean = truncate_chars(chosen, CLAUSE_MAX_CHARS);
    if clean.is_empty() {
        None
    } else {
        Some(clean)
    }
}

fn contains_problem_cue(sentence: &str) -> bool {
    if EN_PROBLEM_CUES
        .iter()
        .any(|cue| find_ascii_phrase_ci(sentence, cue).is_some())
    {
        return true;
    }
    TH_PROBLEM_CUES.iter().any(|cue| sentence.contains(cue))
}

/// ASCII case-insensitive phrase search returning exact UTF-8 byte bounds in `haystack`,
/// respecting ASCII word boundaries at the start and end of alphanumeric cues.
fn find_ascii_phrase_ci(haystack: &str, needle_lower: &str) -> Option<(usize, usize)> {
    debug_assert!(needle_lower.is_ascii());
    let needle_bytes = needle_lower.as_bytes();
    let hay_bytes = haystack.as_bytes();
    if needle_bytes.is_empty() || needle_bytes.len() > hay_bytes.len() {
        return None;
    }

    let first_is_word = needle_bytes[0].is_ascii_alphanumeric();
    let last_is_word = needle_bytes[needle_bytes.len() - 1].is_ascii_alphanumeric();

    for (byte_idx, _) in haystack.char_indices() {
        let end = byte_idx + needle_bytes.len();
        if end > hay_bytes.len() {
            break;
        }
        if !hay_bytes[byte_idx..end]
            .iter()
            .zip(needle_bytes.iter())
            .all(|(h, n)| h.to_ascii_lowercase() == *n)
        {
            continue;
        }

        if first_is_word && byte_idx > 0 {
            let prev = hay_bytes[byte_idx - 1];
            if prev.is_ascii_alphanumeric() || prev == b'_' {
                continue;
            }
        }
        if last_is_word && end < hay_bytes.len() {
            let next = hay_bytes[end];
            if next.is_ascii_alphanumeric() || next == b'_' {
                continue;
            }
        }
        return Some((byte_idx, end));
    }

    None
}

fn file_path_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:^|[^A-Za-z0-9_/-])([A-Za-z0-9_/-]+(?:\.[A-Za-z0-9_-]+)*\.(?:rs|py|ts|tsx|js|go|md|toml|yaml|yml|json))(?:\b|$)",
        )
        .expect("valid file path regex")
    })
}

fn extract_related_files(text: &str) -> Vec<String> {
    let mut files = Vec::new();
    let re = file_path_regex();

    for caps in re.captures_iter(text) {
        if files.len() >= MAX_RELATED_FILES {
            break;
        }
        let Some(m) = caps.get(1) else {
            continue;
        };
        let start = m.start();
        // Skip URL paths such as "https://example.com/config.json" (UTF-8 safe).
        let prefix_token = text[..start]
            .rsplit_once(char::is_whitespace)
            .map_or(&text[..start], |(_, tail)| tail);
        if prefix_token.contains("://") {
            continue;
        }
        let raw = m.as_str().trim_start_matches("./");
        if raw.is_empty() {
            continue;
        }
        push_unique_ci(&mut files, raw.to_string());
    }

    files
}

fn extract_markdown_blockquote(content: &str) -> Option<String> {
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix('>') {
            let clean = rest.trim();
            if clean.chars().count() >= 8 {
                return Some(truncate_chars(clean, CLAUSE_MAX_CHARS));
            }
        }
    }
    None
}

fn memory_timestamp(mem: &MemoryItem) -> &str {
    if !mem.updated_at.trim().is_empty() {
        mem.updated_at.trim()
    } else {
        mem.created_at.trim()
    }
}

fn document_timestamp(doc: &BrainDocument) -> &str {
    if !doc.updated_at.trim().is_empty() {
        doc.updated_at.trim()
    } else {
        doc.created_at.trim()
    }
}

fn derive_memory_title(mem: &MemoryItem) -> String {
    let trimmed = mem.title.trim();
    if !trimmed.is_empty() {
        return truncate_chars(trimmed, TITLE_MAX_CHARS);
    }
    let first_line = mem
        .content
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("Untitled decision");
    truncate_chars(first_line.trim_start_matches('#').trim(), TITLE_MAX_CHARS)
}

fn derive_document_title(doc: &BrainDocument) -> String {
    let trimmed = doc.title.trim();
    if !trimmed.is_empty() {
        return truncate_chars(trimmed, TITLE_MAX_CHARS);
    }
    if let Some(heading) = doc
        .content
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with('#'))
    {
        let clean = heading.trim_start_matches('#').trim();
        if !clean.is_empty() {
            return truncate_chars(clean, TITLE_MAX_CHARS);
        }
    }
    doc.source_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(
            || "Untitled ADR".to_string(),
            |p| truncate_chars(p, TITLE_MAX_CHARS),
        )
}

fn summarize_text(text: &str, max_chars: usize) -> String {
    let collapsed: String = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    truncate_chars(&collapsed, max_chars)
}

fn summarize_markdown_document(content: &str, max_chars: usize) -> String {
    let body_lines: Vec<&str> = content
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(strip_list_prefix)
        .filter(|l| !l.is_empty())
        .collect();
    if body_lines.is_empty() {
        summarize_text(content, max_chars)
    } else {
        truncate_chars(&body_lines.join(" "), max_chars)
    }
}

fn push_unique_ci(list: &mut Vec<String>, item: String) {
    let clean = item.trim().to_string();
    if clean.is_empty() {
        return;
    }
    if !list.iter().any(|existing| existing.eq_ignore_ascii_case(&clean)) {
        list.push(clean);
    }
}

fn extract_non_stopword_tokens(text: &str) -> HashSet<String> {
    tokenize(text)
        .into_iter()
        .filter(|tok| {
            !tok.is_empty()
                && !is_stopword(tok)
                && !EN_TOPIC_QUESTION_WORDS.contains(&tok.as_str())
                && !TH_TOPIC_STOPWORDS.contains(&tok.as_str())
                && tok.chars().count() >= 2
        })
        .collect()
}

struct TopicQuery {
    cleaned_phrase_lower: String,
    cleaned_phrase_chars: usize,
    whole_terms: Vec<String>,
    all_tokens: Vec<String>,
}

impl TopicQuery {
    fn parse(raw_topic: &str) -> Self {
        let mut cleaned_segments = Vec::new();
        for segment in raw_topic.split_whitespace() {
            let trimmed = segment.trim_matches(|c: char| {
                c.is_ascii_punctuation() || matches!(c, '“' | '”' | '‘' | '’' | '？' | '！')
            });
            if trimmed.is_empty() {
                continue;
            }
            let lower_ascii = trimmed.to_ascii_lowercase();
            if trimmed.is_ascii() && EN_TOPIC_QUESTION_WORDS.contains(&lower_ascii.as_str()) {
                continue;
            }

            let stripped_th = strip_thai_question_prefixes(trimmed);
            if stripped_th.is_empty() || TH_TOPIC_STOPWORDS.contains(&stripped_th) {
                continue;
            }
            let stripped_lower = stripped_th.to_ascii_lowercase();
            if stripped_th.is_ascii() && EN_TOPIC_QUESTION_WORDS.contains(&stripped_lower.as_str())
            {
                continue;
            }
            cleaned_segments.push(stripped_th.to_string());
        }

        let cleaned_phrase = cleaned_segments.join(" ");
        let cleaned_phrase_chars = cleaned_phrase.chars().count();
        let cleaned_phrase_lower = cleaned_phrase.to_lowercase();
        let mut whole_terms = Vec::new();
        for seg in &cleaned_segments {
            let lower = seg.to_lowercase();
            if lower.chars().count() >= 2 && !whole_terms.contains(&lower) {
                whole_terms.push(lower);
            }
        }

        let mut all_tokens = Vec::new();
        for tok in tokenize(&cleaned_phrase) {
            if tok.chars().count() < 2
                || is_stopword(&tok)
                || EN_TOPIC_QUESTION_WORDS.contains(&tok.as_str())
                || TH_TOPIC_STOPWORDS.contains(&tok.as_str())
            {
                continue;
            }
            if !all_tokens.contains(&tok) {
                all_tokens.push(tok);
            }
        }

        Self {
            cleaned_phrase_lower,
            cleaned_phrase_chars,
            whole_terms,
            all_tokens,
        }
    }

    fn is_empty(&self) -> bool {
        self.whole_terms.is_empty() && self.all_tokens.is_empty()
    }
}

fn strip_thai_question_prefixes(mut s: &str) -> &str {
    loop {
        let mut matched = false;
        for prefix in TH_TOPIC_PREFIXES {
            if let Some(rest) = s.strip_prefix(prefix) {
                s = rest.trim();
                matched = true;
                break;
            }
        }
        if !matched || s.is_empty() {
            break;
        }
    }
    s
}

fn is_thai_token(tok: &str) -> bool {
    tok.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c))
}

fn score_decision_for_topic(
    candidate: &IndexedDecision,
    query: &TopicQuery,
    now: DateTime<Utc>,
) -> Option<(f64, f64)> {
    let full_text = format!(
        "{}\n{}\n{}\n{}",
        candidate.raw_text,
        candidate.tags.join(" "),
        candidate.record.related_files.join(" "),
        candidate.record.triggered_by_problems.join(" ")
    );
    let full_lower = full_text.to_lowercase();
    let body_tokens: HashSet<String> = tokenize(&full_text).into_iter().collect();

    let mut exact_whole_hits = 0usize;
    for term in &query.whole_terms {
        let in_body = if term.is_ascii() {
            body_tokens.contains(term) || find_ascii_phrase_ci(&full_text, term).is_some()
        } else {
            full_lower.contains(term.as_str())
        };
        if in_body {
            exact_whole_hits += 1;
        }
    }

    let mut token_hits = 0usize;
    let mut non_thai_token_hits = 0usize;
    for tok in &query.all_tokens {
        if body_tokens.contains(tok) {
            token_hits += 1;
            if !is_thai_token(tok) {
                non_thai_token_hits += 1;
            }
        }
    }

    let total_tokens = query.all_tokens.len().max(1);
    let total_whole = query.whole_terms.len().max(1);
    let token_overlap = token_hits as f64 / total_tokens as f64;
    let whole_overlap = exact_whole_hits as f64 / total_whole as f64;

    // Require grounded overlap: either an exact whole-term / ASCII token hit,
    // or sufficient Thai n-gram overlap (>= 2 tokens and >= 35%) to prevent accidental hits.
    let matched = exact_whole_hits > 0
        || non_thai_token_hits > 0
        || (token_hits >= 2 && token_overlap >= THAI_NGRAM_MIN_OVERLAP);
    if !matched {
        return None;
    }

    let title_lower = candidate.record.title.to_lowercase();
    let title_tokens: HashSet<String> = tokenize(&candidate.record.title).into_iter().collect();

    let mut title_whole_hits = 0usize;
    for term in &query.whole_terms {
        let in_title = if term.is_ascii() {
            title_tokens.contains(term)
                || find_ascii_phrase_ci(&candidate.record.title, term).is_some()
        } else {
            title_lower.contains(term.as_str())
        };
        if in_title {
            title_whole_hits += 1;
        }
    }

    let mut title_token_hits = 0usize;
    for tok in &query.all_tokens {
        if title_tokens.contains(tok) {
            title_token_hits += 1;
        }
    }

    let overlap_ratio = token_overlap.max(whole_overlap);
    let title_ratio = (title_token_hits as f64 / total_tokens as f64)
        .max(title_whole_hits as f64 / total_whole as f64);

    let phrase_boost = if query.cleaned_phrase_chars >= 3
        && full_lower.contains(&query.cleaned_phrase_lower)
    {
        0.20
    } else {
        0.0
    };

    let recency_boost = recency_score(candidate.parsed_ts, now) * 0.15;
    let status_boost = match candidate.record.status.as_str() {
        "active" => 0.15,
        "disputed" => 0.05,
        _ => 0.0,
    };
    let kind_boost = if candidate.is_explicit_decision {
        0.10
    } else if candidate.is_bugfix {
        0.02
    } else {
        0.05
    };
    let richness_boost = if !candidate.record.rationale.is_empty()
        || !candidate.record.rejected_alternatives.is_empty()
    {
        0.05
    } else {
        0.0
    };

    let total_score =
        overlap_ratio + (title_ratio * 0.35) + phrase_boost + recency_boost + status_boost
            + kind_boost
            + richness_boost;

    Some((total_score, overlap_ratio))
}

fn recency_score(parsed_ts: Option<DateTime<Utc>>, now: DateTime<Utc>) -> f64 {
    let Some(ts) = parsed_ts else {
        return 0.35;
    };
    let age_days = (now - ts).num_seconds().max(0) as f64 / 86_400.0;
    0.5_f64.powf(age_days / RECENCY_HALF_LIFE_DAYS)
}

fn status_rank(status: &str) -> u8 {
    match status {
        "active" => 0,
        "disputed" => 1,
        "superseded" => 2,
        _ => 3,
    }
}

fn build_causal_chain(selected: &[IndexedDecision]) -> Vec<LineageLink> {
    let mut links = Vec::new();
    let mut seen: HashSet<(LineageNodeKind, String, String)> = HashSet::new();

    let mut push_link = |link: LineageLink| {
        let key = (
            link.kind,
            link.label.to_lowercase(),
            link.source_id.clone(),
        );
        if seen.insert(key) {
            links.push(link);
        }
    };

    for entry in selected {
        let rec = &entry.record;

        // 1. Triggering Problems (linked BugFix memories + inline problem cues)
        for bug in &entry.linked_bugfixes {
            push_link(LineageLink {
                kind: LineageNodeKind::Problem,
                label: bug.label.clone(),
                detail: bug.detail.clone(),
                source_id: bug.id.clone(),
                timestamp: bug.timestamp.clone(),
            });
        }
        for prob in &rec.triggered_by_problems {
            if entry
                .linked_bugfixes
                .iter()
                .any(|b| b.label.eq_ignore_ascii_case(prob))
            {
                continue;
            }
            push_link(LineageLink {
                kind: LineageNodeKind::Problem,
                label: truncate_chars(prob, TITLE_MAX_CHARS),
                detail: prob.clone(),
                source_id: rec.id.clone(),
                timestamp: rec.timestamp.clone(),
            });
        }

        // 2. Evidence (quotes, rationale clauses, and persisted graph evidence)
        if let Some(ref quote) = rec.quote {
            push_link(LineageLink {
                kind: LineageNodeKind::Evidence,
                label: format!("Quote: {}", truncate_chars(quote, 72)),
                detail: quote.clone(),
                source_id: rec.id.clone(),
                timestamp: rec.timestamp.clone(),
            });
        }
        for rat in rec.rationale.iter().take(3) {
            push_link(LineageLink {
                kind: LineageNodeKind::Evidence,
                label: truncate_chars(rat, TITLE_MAX_CHARS),
                detail: rat.clone(),
                source_id: rec.id.clone(),
                timestamp: rec.timestamp.clone(),
            });
        }
        for (label, detail, ts) in &entry.graph_evidence {
            push_link(LineageLink {
                kind: LineageNodeKind::Evidence,
                label: label.clone(),
                detail: detail.clone(),
                source_id: rec.id.clone(),
                timestamp: ts.clone(),
            });
        }

        // 3. Decision itself
        push_link(LineageLink {
            kind: LineageNodeKind::Decision,
            label: rec.title.clone(),
            detail: rec.summary.clone(),
            source_id: rec.id.clone(),
            timestamp: rec.timestamp.clone(),
        });

        // 4. Rejected Alternatives / Counterfactuals
        for alt in &rec.rejected_alternatives {
            push_link(LineageLink {
                kind: LineageNodeKind::AlternativeRejected,
                label: truncate_chars(alt, TITLE_MAX_CHARS),
                detail: alt.clone(),
                source_id: rec.id.clone(),
                timestamp: rec.timestamp.clone(),
            });
        }

        // 5. Related Code Artifacts
        for file in &rec.related_files {
            push_link(LineageLink {
                kind: LineageNodeKind::CodeArtifact,
                label: file.clone(),
                detail: format!("Referenced by decision '{}'", rec.title),
                source_id: rec.id.clone(),
                timestamp: rec.timestamp.clone(),
            });
        }

        // 6. Outcome (active, superseded, or disputed)
        let (outcome_label, outcome_detail, outcome_ts) = match rec.status.as_str() {
            "superseded" => {
                let target = rec.superseded_by.as_deref().unwrap_or("a newer decision");
                let detail = match entry.superseded_by_title.as_deref() {
                    Some(newer_title) => {
                        format!("Superseded by {target} ({newer_title})")
                    }
                    None => format!("Superseded by {target}"),
                };
                (
                    format!("Superseded by {target}"),
                    detail,
                    entry
                        .superseded_by_timestamp
                        .clone()
                        .unwrap_or_else(|| rec.timestamp.clone()),
                )
            }
            "disputed" => (
                format!("Disputed: {}", truncate_chars(&rec.title, 64)),
                "Bi-temporal knowledge graph flagged conflicting beliefs for this decision."
                    .to_string(),
                rec.timestamp.clone(),
            ),
            _ => match entry.supersedes_id.as_deref() {
                Some(old_id) => (
                    format!("Active (supersedes {old_id})"),
                    format!("Current active decision replacing {old_id}."),
                    rec.timestamp.clone(),
                ),
                None => (
                    format!("Active: {}", truncate_chars(&rec.title, 64)),
                    "Decision remains active with no recorded supersession.".to_string(),
                    rec.timestamp.clone(),
                ),
            },
        };

        push_link(LineageLink {
            kind: LineageNodeKind::Outcome,
            label: outcome_label,
            detail: outcome_detail,
            source_id: rec.id.clone(),
            timestamp: outcome_ts,
        });
    }

    links.sort_by(|a, b| {
        compare_timestamps_asc(&a.timestamp, &b.timestamp)
            .then_with(|| node_stage_order(a.kind).cmp(&node_stage_order(b.kind)))
            .then_with(|| a.source_id.cmp(&b.source_id))
            .then_with(|| a.label.cmp(&b.label))
    });

    links
}

fn node_stage_order(kind: LineageNodeKind) -> u8 {
    match kind {
        LineageNodeKind::Problem => 0,
        LineageNodeKind::Evidence => 1,
        LineageNodeKind::Decision => 2,
        LineageNodeKind::AlternativeRejected => 3,
        LineageNodeKind::CodeArtifact => 4,
        LineageNodeKind::Outcome => 5,
    }
}

fn compute_confidence(decisions: &[DecisionRecord], top_overlap: f64) -> f64 {
    if decisions.is_empty() {
        return 0.0;
    }

    let mut score = 0.35 + (0.35 * top_overlap.clamp(0.0, 1.0));
    if decisions.iter().any(|d| !d.rationale.is_empty()) {
        score += 0.12;
    }
    if decisions
        .iter()
        .any(|d| !d.rejected_alternatives.is_empty() || !d.triggered_by_problems.is_empty())
    {
        score += 0.08;
    }
    if decisions
        .iter()
        .any(|d| d.quote.is_some() || !d.related_files.is_empty())
    {
        score += 0.05;
    }
    if decisions.iter().all(|d| d.status != "active") {
        score -= 0.10;
    }

    let clamped = score.clamp(0.15, 0.98);
    (clamped * 100.0).round() / 100.0
}

fn render_answer_en(
    topic: &str,
    scope: Option<&str>,
    decisions: &[DecisionRecord],
    active_count: usize,
    superseded_count: usize,
) -> String {
    let mut out = String::new();
    let disputed_count = decisions
        .iter()
        .filter(|d| d.status == "disputed")
        .count();

    match scope {
        Some(sc) => {
            let _ = writeln!(
                out,
                "Found {} recorded decision(s) for '{topic}' in scope '{sc}' ({active_count} active, {superseded_count} superseded, {disputed_count} disputed).",
                decisions.len()
            );
        }
        None => {
            let _ = writeln!(
                out,
                "Found {} recorded decision(s) for '{topic}' ({active_count} active, {superseded_count} superseded, {disputed_count} disputed).",
                decisions.len()
            );
        }
    }

    for (idx, rec) in decisions.iter().enumerate() {
        let _ = writeln!(
            out,
            "\n{}. {} [{}] (scope: {}, id: {}, timestamp: {})",
            idx + 1,
            rec.title,
            rec.status,
            rec.scope,
            rec.id,
            rec.timestamp
        );
        if !rec.summary.is_empty() {
            let _ = writeln!(out, "   Summary: {}", rec.summary);
        }
        if !rec.triggered_by_problems.is_empty() {
            let _ = writeln!(
                out,
                "   Triggered by problem(s): {}",
                rec.triggered_by_problems.join(" | ")
            );
        }
        if !rec.rationale.is_empty() {
            let _ = writeln!(out, "   Rationale: {}", rec.rationale.join(" | "));
        }
        if !rec.rejected_alternatives.is_empty() {
            let _ = writeln!(
                out,
                "   Rejected alternatives: {}",
                rec.rejected_alternatives.join(" | ")
            );
        }
        if !rec.related_files.is_empty() {
            let _ = writeln!(out, "   Related files: {}", rec.related_files.join(", "));
        }
        if let Some(ref quote) = rec.quote {
            let _ = writeln!(out, "   Quote: \"{quote}\"");
        }
        if rec.status == "superseded" {
            let replacement = rec.superseded_by.as_deref().unwrap_or("a newer decision");
            let _ = writeln!(
                out,
                "   Warning: SUPERSEDED by {replacement} — do not treat as current standing rule."
            );
        } else if rec.status == "disputed" {
            let _ = writeln!(
                out,
                "   Warning: DISPUTED — conflicting beliefs detected in the knowledge graph."
            );
        }
    }

    out.trim_end().to_string()
}

fn render_answer_th(
    topic: &str,
    scope: Option<&str>,
    decisions: &[DecisionRecord],
    active_count: usize,
    superseded_count: usize,
) -> String {
    let mut out = String::new();
    let disputed_count = decisions
        .iter()
        .filter(|d| d.status == "disputed")
        .count();

    match scope {
        Some(sc) => {
            let _ = writeln!(
                out,
                "พบการตัดสินใจที่บันทึกไว้ {} รายการสำหรับ '{topic}' ในขอบเขต '{sc}' (ใช้งานอยู่ {active_count}, ถูกแทนที่แล้ว {superseded_count}, มีข้อขัดแย้ง {disputed_count})",
                decisions.len()
            );
        }
        None => {
            let _ = writeln!(
                out,
                "พบการตัดสินใจที่บันทึกไว้ {} รายการสำหรับ '{topic}' (ใช้งานอยู่ {active_count}, ถูกแทนที่แล้ว {superseded_count}, มีข้อขัดแย้ง {disputed_count})",
                decisions.len()
            );
        }
    }

    for (idx, rec) in decisions.iter().enumerate() {
        let status_th = match rec.status.as_str() {
            "active" => "ใช้งานอยู่",
            "superseded" => "ถูกแทนที่แล้ว",
            "disputed" => "มีข้อขัดแย้ง",
            other => other,
        };
        let _ = writeln!(
            out,
            "\n{}. {} [{}] (ขอบเขต: {}, รหัส: {}, เวลา: {})",
            idx + 1,
            rec.title,
            status_th,
            rec.scope,
            rec.id,
            rec.timestamp
        );
        if !rec.summary.is_empty() {
            let _ = writeln!(out, "   สรุป: {}", rec.summary);
        }
        if !rec.triggered_by_problems.is_empty() {
            let _ = writeln!(
                out,
                "   ปัญหาที่กระตุ้นให้ตัดสินใจ: {}",
                rec.triggered_by_problems.join(" | ")
            );
        }
        if !rec.rationale.is_empty() {
            let _ = writeln!(out, "   เหตุผล: {}", rec.rationale.join(" | "));
        }
        if !rec.rejected_alternatives.is_empty() {
            let _ = writeln!(
                out,
                "   ทางเลือกที่ปฏิเสธ/ไม่เลือก: {}",
                rec.rejected_alternatives.join(" | ")
            );
        }
        if !rec.related_files.is_empty() {
            let _ = writeln!(out, "   ไฟล์ที่เกี่ยวข้อง: {}", rec.related_files.join(", "));
        }
        if let Some(ref quote) = rec.quote {
            let _ = writeln!(out, "   ข้อความอ้างอิง: \"{quote}\"");
        }
        if rec.status == "superseded" {
            let replacement = rec
                .superseded_by
                .as_deref()
                .unwrap_or("การตัดสินใจใหม่กว่า");
            let _ = writeln!(
                out,
                "   คำเตือน: การตัดสินใจนี้ถูกแทนที่แล้วโดย {replacement} — ไม่ควรยึดเป็นกฎปัจจุบัน"
            );
        } else if rec.status == "disputed" {
            let _ = writeln!(
                out,
                "   คำเตือน: พบข้อขัดแย้งในกราฟความรู้ กรุณาตรวจสอบข้อมูลล่าสุด"
            );
        }
    }

    out.trim_end().to_string()
}

fn parse_flexible_ts(raw: &str) -> Option<DateTime<Utc>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.with_timezone(&Utc));
    }
    if let Ok(date) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        return date.and_hms_opt(0, 0, 0).map(|dt| dt.and_utc());
    }
    None
}

fn compare_parsed_timestamps_desc(
    a_parsed: Option<DateTime<Utc>>,
    a_raw: &str,
    b_parsed: Option<DateTime<Utc>>,
    b_raw: &str,
) -> Ordering {
    match (a_parsed, b_parsed) {
        (Some(ta), Some(tb)) => tb.cmp(&ta),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => b_raw.cmp(a_raw),
    }
}

fn compare_timestamps_desc(a: &str, b: &str) -> Ordering {
    compare_parsed_timestamps_desc(parse_flexible_ts(a), a, parse_flexible_ts(b), b)
}

fn compare_timestamps_asc(a: &str, b: &str) -> Ordering {
    match (parse_flexible_ts(a), parse_flexible_ts(b)) {
        (Some(ta), Some(tb)) => ta.cmp(&tb),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => a.cmp(b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::ingest::ingest_single_path;
    use crate::brain::memory::remember;
    use crate::brain::types::RememberRequest;
    use std::collections::BTreeMap;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn test_explain_why_reconstructs_problem_rationale_alternatives_and_files_en() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let bug = remember(
            &paths,
            RememberRequest {
                title: Some("SQLite write lock timeout during concurrent ingestion".to_string()),
                content: "Concurrent batch writes caused database timeout and crash in src/brain/ingest.rs when journal mode was rollback.".to_string(),
                kind: Some(MemoryKind::BugFix),
                namespace: Some("eng".to_string()),
                tags: vec!["sqlite".to_string(), "ingestion".to_string()],
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let mut metadata = BTreeMap::new();
        metadata.insert(
            "quote".to_string(),
            "Enable WAL mode so readers never block writers during local indexing.".to_string(),
        );

        let dec = remember(
            &paths,
            RememberRequest {
                title: Some("Adopt SQLite WAL mode for local ingestion".to_string()),
                content: "We chose SQLite WAL mode instead of PostgreSQL because zero-config embedded storage avoids daemon overhead and prevents write timeout issues. Rejected MongoDB rather than adding an external server. Updated src/brain/ingest.rs and Cargo.toml.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("eng".to_string()),
                tags: vec!["adr".to_string(), "sqlite".to_string()],
                metadata,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let why = explain_why_scoped(
            &paths,
            "why did we choose SQLite WAL",
            Some("eng"),
            None,
        )
        .unwrap();

        assert_eq!(why.scope.as_deref(), Some("eng"));
        assert!(why.active_count >= 1);
        assert_eq!(why.superseded_count, 0);
        assert!(why.confidence > 0.5);

        let matched = why
            .matched_decisions
            .iter()
            .find(|d| d.id == dec.id)
            .expect("decision should be matched");

        assert!(
            matched
                .rationale
                .iter()
                .any(|r| r.to_lowercase().contains("because zero-config")),
            "expected English rationale, got {:?}",
            matched.rationale
        );
        assert!(
            matched
                .rejected_alternatives
                .iter()
                .any(|a| a.to_lowercase().contains("postgresql")),
            "expected rejected PostgreSQL alternative, got {:?}",
            matched.rejected_alternatives
        );
        assert!(
            matched
                .triggered_by_problems
                .iter()
                .any(|p| p.contains("SQLite write lock timeout")),
            "expected linked BugFix problem, got {:?}",
            matched.triggered_by_problems
        );
        assert!(matched.related_files.iter().any(|f| f == "src/brain/ingest.rs"));
        assert!(matched.related_files.iter().any(|f| f == "Cargo.toml"));
        assert_eq!(
            matched.quote.as_deref(),
            Some("Enable WAL mode so readers never block writers during local indexing.")
        );

        assert!(why
            .causal_chain
            .iter()
            .any(|l| l.kind == LineageNodeKind::Problem && l.source_id == bug.id));
        assert!(why
            .causal_chain
            .iter()
            .any(|l| l.kind == LineageNodeKind::Evidence));
        assert!(why
            .causal_chain
            .iter()
            .any(|l| l.kind == LineageNodeKind::Decision && l.source_id == dec.id));
        assert!(why
            .causal_chain
            .iter()
            .any(|l| l.kind == LineageNodeKind::AlternativeRejected));
        assert!(why
            .causal_chain
            .iter()
            .any(|l| l.kind == LineageNodeKind::CodeArtifact && l.label == "src/brain/ingest.rs"));
        assert!(why
            .causal_chain
            .iter()
            .any(|l| l.kind == LineageNodeKind::Outcome));

        assert!(why.answer_en.contains("Adopt SQLite WAL mode"));
        assert!(why.answer_en.contains("PostgreSQL"));
        assert!(why.answer_th.contains("Adopt SQLite WAL mode"));
    }

    #[test]
    fn test_explain_why_thai_rationale_and_rejected_alternatives() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        remember(
            &paths,
            RememberRequest {
                title: Some("เลือกใช้ Rust สำหรับเอนจินค้นหากราฟ".to_string()),
                content: "ระบบเดิมเจอปัญหาช้าและพังเมื่อเอกสารใหญ่. ทีมตัดสินใจเลือกใช้ Rust แทนที่จะใช้ Python เพราะต้องการความเร็วสูงและจัดการหน่วยความจำได้แม่นยำ. ไม่เลือกใช้ Elasticsearch เนื่องจากต้องดูแลเซิร์ฟเวอร์แยก แก้ไขใน src/graphrag/lineage.rs".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("thai-lab".to_string()),
                tags: vec!["architecture".to_string(), "rust".to_string()],
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let why = explain_why_scoped(
            &paths,
            "ทำไมถึงเลือกใช้ Rust",
            Some("thai-lab"),
            None,
        )
        .unwrap();

        assert_eq!(why.matched_decisions.len(), 1);
        let rec = &why.matched_decisions[0];
        assert!(
            rec.rationale
                .iter()
                .any(|r| r.contains("เพราะต้องการความเร็วสูง") || r.contains("เนื่องจาก")),
            "expected Thai rationale, got {:?}",
            rec.rationale
        );
        assert!(
            rec.rejected_alternatives
                .iter()
                .any(|a| a.contains("Python") || a.contains("Elasticsearch")),
            "expected Thai rejected alternatives, got {:?}",
            rec.rejected_alternatives
        );
        assert!(
            rec.triggered_by_problems
                .iter()
                .any(|p| p.contains("ปัญหา") || p.contains("ช้า") || p.contains("พัง")),
            "expected Thai problem cue, got {:?}",
            rec.triggered_by_problems
        );
        assert!(rec
            .related_files
            .iter()
            .any(|f| f == "src/graphrag/lineage.rs"));
        assert!(why.answer_th.contains("เหตุผล:"));
        assert!(why.answer_th.contains("ทางเลือกที่ปฏิเสธ/ไม่เลือก:"));
        assert!(why.answer_en.contains("เลือกใช้ Rust"));
    }

    #[test]
    fn test_decision_timeline_marks_superseded_and_links_newer_decision() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let old_dec = remember(
            &paths,
            RememberRequest {
                title: Some("Store RAG index as flat JSON".to_string()),
                content: "Initially used flat JSON for RAG index because prototyping was fast."
                    .to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("core".to_string()),
                tags: vec!["rag".to_string(), "decision".to_string()],
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let new_dec = remember(
            &paths,
            RememberRequest {
                title: Some("Migrate RAG index to compact binary store".to_string()),
                content: "Migrated RAG index to compact binary store instead of flat JSON because parsing large JSON files caused startup timeout.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("core".to_string()),
                tags: vec!["rag".to_string(), "decision".to_string()],
                supersedes: Some(old_dec.id.clone()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let timeline = build_decision_timeline_scoped(&paths, Some("core"), 10, None).unwrap();
        assert_eq!(timeline.len(), 2);

        let old_rec = timeline
            .iter()
            .find(|r| r.id == old_dec.id)
            .expect("old decision present");
        let new_rec = timeline
            .iter()
            .find(|r| r.id == new_dec.id)
            .expect("new decision present");

        assert_eq!(old_rec.status, "superseded");
        assert_eq!(old_rec.superseded_by.as_deref(), Some(new_dec.id.as_str()));
        assert_eq!(new_rec.status, "active");
        assert_eq!(new_rec.superseded_by, None);

        let why = explain_why_scoped(&paths, "RAG index", Some("core"), None).unwrap();
        assert_eq!(why.active_count, 1);
        assert_eq!(why.superseded_count, 1);
        assert!(why.answer_en.contains("SUPERSEDED"));
        assert!(why.answer_en.contains(&new_dec.id));
        assert!(why.answer_th.contains("ถูกแทนที่แล้ว"));
        assert!(why.causal_chain.iter().any(|l| {
            l.kind == LineageNodeKind::Outcome
                && l.source_id == old_dec.id
                && l.label.contains(&new_dec.id)
        }));
    }

    #[test]
    fn test_explain_why_and_timeline_enforce_fail_closed_guest_scopes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        remember(
            &paths,
            RememberRequest {
                title: Some("Public cache uses LRU".to_string()),
                content: "We chose LRU cache instead of FIFO because hot keys stay resident."
                    .to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("team-a".to_string()),
                tags: vec!["cache".to_string()],
                ..RememberRequest::default()
            },
        )
        .unwrap();

        remember(
            &paths,
            RememberRequest {
                title: Some("Secret cache uses Vault-KMS".to_string()),
                content: "We chose Vault-KMS cache encryption instead of plaintext because compliance requires HSM keys in secret-b.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("secret-b".to_string()),
                tags: vec!["cache".to_string()],
                ..RememberRequest::default()
            },
        )
        .unwrap();

        remember(
            &paths,
            RememberRequest {
                title: Some("Secret cache leak incident".to_string()),
                content: "Vault-KMS LRU cache key leak occurred in secret-b.".to_string(),
                kind: Some(MemoryKind::BugFix),
                namespace: Some("secret-b".to_string()),
                tags: vec!["cache".to_string()],
                ..RememberRequest::default()
            },
        )
        .unwrap();

        // Empty guest allowlist must fail closed.
        let empty_allowlist: Vec<String> = Vec::new();
        assert!(build_decision_timeline_scoped(&paths, None, 10, Some(&empty_allowlist)).is_err());
        assert!(explain_why_scoped(&paths, "cache", None, Some(&empty_allowlist)).is_err());

        // Requesting a forbidden scope must fail closed.
        let guest_allowlist = vec!["team-a".to_string()];
        assert!(build_decision_timeline_scoped(
            &paths,
            Some("secret-b"),
            10,
            Some(&guest_allowlist)
        )
        .is_err());
        assert!(explain_why_scoped(
            &paths,
            "cache",
            Some("secret-b"),
            Some(&guest_allowlist)
        )
        .is_err());

        // Omitting scope with a guest allowlist only returns allowed-scope records with zero leaks.
        let timeline =
            build_decision_timeline_scoped(&paths, None, 10, Some(&guest_allowlist)).unwrap();
        assert_eq!(timeline.len(), 1);
        assert_eq!(timeline[0].scope, "team-a");
        assert!(!timeline[0].title.contains("Vault-KMS"));

        let why = explain_why_scoped(&paths, "cache", None, Some(&guest_allowlist)).unwrap();
        assert_eq!(why.matched_decisions.len(), 1);
        assert_eq!(why.matched_decisions[0].scope, "team-a");
        assert!(!why.answer_en.contains("Vault-KMS"));
        assert!(!why.answer_en.contains("secret-b"));
        assert!(!why.answer_th.contains("Vault-KMS"));
        assert!(why
            .causal_chain
            .iter()
            .all(|l| !l.detail.contains("Vault-KMS") && !l.label.contains("Secret")));
    }

    #[test]
    fn test_explain_why_ingests_adr_markdown_docs_alongside_memories() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let docs_dir = dir.path().join("docs");
        fs::create_dir_all(&docs_dir).unwrap();

        let adr_path = docs_dir.join("ADR-004-hybrid-search.md");
        fs::write(
            &adr_path,
            "# ADR-004: Hybrid BM25 + Dense Vector Search\n\n\
             > Keep retrieval deterministic and offline-capable.\n\n\
             ## Problem\n\
             Pure vector search missed exact Rust symbol names and error codes.\n\n\
             ## Rationale\n\
             We combine BM25 and vector RRF because exact identifier recall is critical for code search.\n\n\
             ## Rejected Alternatives\n\
             - Pure embedding search without lexical fallback\n\
             - External OpenSearch cluster instead of embedded local index\n\n\
             ## Implementation\n\
             Wired in src/rag/mod.rs and src/rag/tokenizer.rs.\n",
        )
        .unwrap();

        // A non-ADR regular note should not be included as a decision record.
        let note_path = docs_dir.join("weekly-standup.md");
        fs::write(
            &note_path,
            "# Weekly Standup\n\nDiscussed hybrid search progress and lunch plans.\n",
        )
        .unwrap();

        ingest_single_path(&paths, &adr_path, "arch", false).unwrap();
        ingest_single_path(&paths, &note_path, "arch", false).unwrap();

        remember(
            &paths,
            RememberRequest {
                title: Some("Tune RRF k=60 for hybrid search".to_string()),
                content: "Selected RRF k=60 over linear score averaging because rank fusion is scale-invariant across BM25 and cosine similarity.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                tags: vec!["hybrid".to_string(), "rag".to_string()],
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let timeline = build_decision_timeline_scoped(&paths, Some("arch"), 10, None).unwrap();
        assert_eq!(
            timeline.len(),
            2,
            "expected ADR doc + explicit memory, excluding non-ADR standup note: {timeline:?}"
        );

        let why = explain_why_scoped(
            &paths,
            "why hybrid search BM25 RRF",
            Some("arch"),
            None,
        )
        .unwrap();
        assert_eq!(why.matched_decisions.len(), 2);

        let adr_rec = why
            .matched_decisions
            .iter()
            .find(|d| d.title.contains("ADR-004") || d.title.contains("Hybrid BM25"))
            .expect("ingested ADR document should appear in matched decisions");
        assert!(!adr_rec.rationale.is_empty());
        assert!(!adr_rec.rejected_alternatives.is_empty());
        assert!(adr_rec.related_files.iter().any(|f| f == "src/rag/mod.rs"));
        assert!(adr_rec
            .related_files
            .iter()
            .any(|f| f == "src/rag/tokenizer.rs"));
        assert_eq!(
            adr_rec.quote.as_deref(),
            Some("Keep retrieval deterministic and offline-capable.")
        );
    }

    #[test]
    fn test_explain_why_empty_store_and_unmatched_topic_safe() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Empty store: timeline and explain_why return cleanly without creating errors.
        let empty_timeline = build_decision_timeline_scoped(&paths, None, 10, None).unwrap();
        assert!(empty_timeline.is_empty());

        let empty_why =
            explain_why_scoped(&paths, "why did we choose Kubernetes", None, None).unwrap();
        assert!(empty_why.matched_decisions.is_empty());
        assert!(empty_why.causal_chain.is_empty());
        assert_eq!(empty_why.active_count, 0);
        assert_eq!(empty_why.superseded_count, 0);
        assert_eq!(empty_why.confidence, 0.0);
        assert!(empty_why
            .answer_en
            .contains("No recorded decisions found for 'why did we choose Kubernetes'"));
        assert!(empty_why
            .answer_th
            .contains("ไม่พบการตัดสินใจที่บันทึกไว้สำหรับ 'why did we choose Kubernetes'"));

        // Blank topic is safe.
        let blank_why = explain_why_scoped(&paths, "   ", None, None).unwrap();
        assert!(blank_why.matched_decisions.is_empty());
        assert_eq!(blank_why.confidence, 0.0);

        // Populated store with an unrelated topic must still return 0 matches (zero hallucination).
        remember(
            &paths,
            RememberRequest {
                title: Some("Use Tokio async runtime".to_string()),
                content: "Adopted Tokio instead of async-std because axum requires Tokio."
                    .to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("default".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let unmatched = explain_why_scoped(&paths, "GraphQL federation", None, None).unwrap();
        assert!(unmatched.matched_decisions.is_empty());
        assert!(unmatched.causal_chain.is_empty());
        assert_eq!(unmatched.confidence, 0.0);
        assert!(unmatched
            .answer_en
            .contains("No recorded decisions found for 'GraphQL federation'"));
    }

    #[test]
    fn test_causal_lineage_scale_300_decisions_deterministic_and_scoped() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        fs::create_dir_all(&paths.brain).unwrap();

        let docs_dir = dir.path().join("adrs");
        fs::create_dir_all(&docs_dir).unwrap();

        let namespaces = ["alpha", "beta", "gamma"];
        let mut lines = Vec::with_capacity(297);

        // Create 297 decision memories (99 per namespace) in interleaved, non-chronological
        // order with deliberate timestamp ties to exercise deterministic sorting and tie-breaking.
        for i in 0..297usize {
            let ns = namespaces[i % 3];
            let seq = i / 3; // 0..99 within each namespace
            let id = format!("dec-{ns}-{seq:03}");
            let day_group = (seq * 7) % 50;
            let month = 1 + (day_group / 28);
            let day = 1 + (day_group % 28);
            let default_ts = format!("2026-{month:02}-{day:02}T10:00:00Z");

            let (title, content, tags, supersedes, ts) = match (ns, seq) {
                ("alpha", 10) => (
                    "Prototype alpha telemetry on SQLite B-tree".to_string(),
                    "Initially used SQLite B-tree for alpha telemetry because prototyping was fast."
                        .to_string(),
                    vec!["adr".to_string(), "telemetry".to_string()],
                    None,
                    "2026-01-05T12:00:00Z".to_string(),
                ),
                ("alpha", 77) => (
                    "Adopt RocksDB LSM engine for alpha telemetry".to_string(),
                    "We chose RocksDB LSM engine instead of SQLite B-tree because write amplification caused throughput bottleneck on alpha telemetry bursts. Updated src/storage/rocks.rs."
                        .to_string(),
                    vec!["adr".to_string(), "rocksdb".to_string(), "telemetry".to_string()],
                    Some("dec-alpha-010".to_string()),
                    "2026-03-10T12:00:00Z".to_string(),
                ),
                ("beta", 42) => (
                    "Adopt QuicTransport for beta edge replication".to_string(),
                    "We chose QuicTransport instead of TCP keepalive because head-of-line blocking caused timeout failures on beta links. Updated src/net/quic.rs."
                        .to_string(),
                    vec!["adr".to_string(), "quic".to_string(), "replication".to_string()],
                    None,
                    "2026-03-11T12:00:00Z".to_string(),
                ),
                ("gamma", 88) => (
                    "Secret VaultHSM envelope encryption for gamma ledger".to_string(),
                    "We chose VaultHSM envelope encryption instead of software AES because gamma compliance mandates FIPS hardware keys alongside RocksDB LSM storage. Updated src/sec/hsm.rs."
                        .to_string(),
                    vec!["adr".to_string(), "vaulthsm".to_string(), "rocksdb".to_string()],
                    None,
                    "2026-03-15T12:00:00Z".to_string(),
                ),
                _ => (
                    format!("Decision {ns}-{seq:03} adopts worker-pool-{seq:03}"),
                    format!(
                        "Selected worker-pool-{seq:03} instead of legacy-queue-{seq:03} because {ns} batch-{seq:03} avoids contention."
                    ),
                    vec!["decision".to_string(), format!("batch-{seq:03}")],
                    None,
                    default_ts,
                ),
            };

            let item = MemoryItem {
                id: id.clone(),
                content,
                title,
                kind: MemoryKind::Decision,
                namespace: ns.to_string(),
                tags,
                source_agent: "test".to_string(),
                source_ref: None,
                importance: 0.7,
                pinned: false,
                created_at: ts.clone(),
                updated_at: ts,
                last_accessed_at: None,
                access_count: 0,
                expires_at: None,
                supersedes,
                content_hash: format!("hash-{id}"),
                metadata: BTreeMap::new(),
                ..Default::default()
            };
            lines.push(serde_json::to_string(&item).unwrap());
        }

        fs::write(paths.brain.join("memories.jsonl"), lines.join("\n") + "\n").unwrap();

        // Add 1 ADR document per namespace (3 docs) for exactly 300 decisions across 3 namespaces.
        let adr_specs = [
            (
                "alpha",
                "ADR-alpha-arrow-ipc.md",
                "# ADR-Alpha: Zero-Copy Arrow IPC Framing\n\n## Rationale\nWe chose Arrow IPC instead of JSON lines because zero-copy columnar reads eliminate decode latency.\n\n## Implementation\nWired in src/ipc/arrow.rs.\n",
            ),
            (
                "beta",
                "ADR-beta-consistent-hash.md",
                "# ADR-Beta: Jump Consistent Hash Sharding\n\n## Rationale\nWe chose Jump Consistent Hash instead of modulo hashing because shard rebalancing moves minimal keys.\n",
            ),
            (
                "gamma",
                "ADR-gamma-vault-rotation.md",
                "# ADR-Gamma: VaultHSM Automated Key Rotation\n\n## Rationale\nWe chose VaultHSM automated rotation instead of manual key swaps because gamma audit policies forbid static keys.\n",
            ),
        ];

        for (ns, filename, body) in adr_specs {
            let path = docs_dir.join(filename);
            fs::write(&path, body).unwrap();
            ingest_single_path(&paths, &path, ns, false).unwrap();
        }

        // 1. Full 300-decision timeline is complete, strictly ordered, and 100% deterministic.
        let timeline_first = build_decision_timeline_scoped(&paths, None, 400, None).unwrap();
        let timeline_second = build_decision_timeline_scoped(&paths, None, 400, None).unwrap();
        assert_eq!(timeline_first.len(), 300);

        let ids_first: Vec<&str> = timeline_first.iter().map(|r| r.id.as_str()).collect();
        let ids_second: Vec<&str> = timeline_second.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids_first, ids_second);

        for window in timeline_first.windows(2) {
            let ord = compare_timestamps_desc(&window[0].timestamp, &window[1].timestamp)
                .then_with(|| window[0].id.cmp(&window[1].id));
            assert_eq!(
                ord,
                Ordering::Less,
                "expected strict deterministic ordering between {:?} and {:?}",
                (&window[0].id, &window[0].timestamp),
                (&window[1].id, &window[1].timestamp)
            );
        }

        for ns in namespaces {
            let count = timeline_first.iter().filter(|r| r.scope == ns).count();
            assert_eq!(count, 100, "expected 100 decisions in namespace {ns}");
        }

        let top_25 = build_decision_timeline_scoped(&paths, None, 25, None).unwrap();
        let top_25_ids: Vec<&str> = top_25.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(top_25_ids, ids_first[..25]);

        // Verify explicit supersede chain was resolved accurately among 300 records.
        let old_alpha = timeline_first
            .iter()
            .find(|r| r.id == "dec-alpha-010")
            .expect("superseded alpha decision present");
        assert_eq!(old_alpha.status, "superseded");
        assert_eq!(old_alpha.superseded_by.as_deref(), Some("dec-alpha-077"));

        // 2. Accurate, deterministic top explanations across memories and ADR docs at scale.
        let why_alpha_1 = explain_why_scoped(
            &paths,
            "why did we choose RocksDB LSM engine",
            Some("alpha"),
            None,
        )
        .unwrap();
        let why_alpha_2 = explain_why_scoped(
            &paths,
            "why did we choose RocksDB LSM engine",
            Some("alpha"),
            None,
        )
        .unwrap();
        assert!(!why_alpha_1.matched_decisions.is_empty());
        assert!(why_alpha_1.matched_decisions.len() <= MAX_EXPLAIN_DECISIONS);
        assert_eq!(why_alpha_1.matched_decisions[0].id, "dec-alpha-077");
        assert_eq!(why_alpha_1.matched_decisions[0].status, "active");
        assert!(why_alpha_1.matched_decisions[0]
            .related_files
            .iter()
            .any(|f| f == "src/storage/rocks.rs"));
        assert_eq!(
            why_alpha_1
                .matched_decisions
                .iter()
                .map(|d| d.id.as_str())
                .collect::<Vec<_>>(),
            why_alpha_2
                .matched_decisions
                .iter()
                .map(|d| d.id.as_str())
                .collect::<Vec<_>>()
        );

        let why_adr = explain_why_scoped(
            &paths,
            "why Zero-Copy Arrow IPC framing",
            Some("alpha"),
            None,
        )
        .unwrap();
        assert!(!why_adr.matched_decisions.is_empty());
        assert!(
            why_adr.matched_decisions[0].title.contains("Arrow IPC")
                || why_adr.matched_decisions[0]
                    .title
                    .contains("ADR-alpha-arrow-ipc")
        );
        assert!(why_adr.matched_decisions[0]
            .related_files
            .iter()
            .any(|f| f == "src/ipc/arrow.rs"));

        let why_beta = explain_why_scoped(
            &paths,
            "why QuicTransport edge replication",
            Some("beta"),
            None,
        )
        .unwrap();
        assert_eq!(why_beta.matched_decisions[0].id, "dec-beta-042");
        assert!(why_beta
            .matched_decisions
            .iter()
            .all(|d| d.scope == "beta"));

        // 3. Guest scopes isolate strictly with fail-closed enforcement and zero cross-scope leaks.
        let guest_alpha = vec!["alpha".to_string()];
        let guest_alpha_timeline =
            build_decision_timeline_scoped(&paths, None, 400, Some(&guest_alpha)).unwrap();
        assert_eq!(guest_alpha_timeline.len(), 100);
        assert!(guest_alpha_timeline
            .iter()
            .all(|r| r.scope == "alpha" && !r.title.contains("VaultHSM")));

        // Even though gamma has a newer decision mentioning "RocksDB LSM", guest_alpha never sees it.
        let guest_why_rocks = explain_why_scoped(
            &paths,
            "why did we choose RocksDB LSM",
            None,
            Some(&guest_alpha),
        )
        .unwrap();
        assert_eq!(guest_why_rocks.matched_decisions[0].id, "dec-alpha-077");
        assert!(guest_why_rocks
            .matched_decisions
            .iter()
            .all(|d| d.scope == "alpha"));
        assert!(!guest_why_rocks.answer_en.contains("VaultHSM"));
        assert!(!guest_why_rocks.answer_en.contains("gamma"));
        assert!(!guest_why_rocks.answer_th.contains("VaultHSM"));
        assert!(guest_why_rocks
            .causal_chain
            .iter()
            .all(|l| !l.label.contains("VaultHSM") && !l.detail.contains("VaultHSM")));

        // Querying a secret gamma-only topic under guest_alpha returns zero matches.
        let guest_why_secret = explain_why_scoped(
            &paths,
            "VaultHSM envelope encryption",
            None,
            Some(&guest_alpha),
        )
        .unwrap();
        assert!(guest_why_secret.matched_decisions.is_empty());
        assert_eq!(guest_why_secret.confidence, 0.0);

        // Multi-scope guest allowlist returns exactly alpha + beta (200) with zero gamma records.
        let guest_ab = vec!["alpha".to_string(), "beta".to_string()];
        let guest_ab_timeline =
            build_decision_timeline_scoped(&paths, None, 400, Some(&guest_ab)).unwrap();
        assert_eq!(guest_ab_timeline.len(), 200);
        assert!(guest_ab_timeline
            .iter()
            .all(|r| r.scope == "alpha" || r.scope == "beta"));

        // Forbidden scope and empty guest allowlist must fail closed.
        let empty_allowlist: Vec<String> = Vec::new();
        assert!(build_decision_timeline_scoped(
            &paths,
            Some("gamma"),
            50,
            Some(&guest_alpha)
        )
        .is_err());
        assert!(explain_why_scoped(
            &paths,
            "VaultHSM",
            Some("gamma"),
            Some(&guest_alpha)
        )
        .is_err());
        assert!(build_decision_timeline_scoped(&paths, None, 50, Some(&empty_allowlist)).is_err());
        assert!(explain_why_scoped(&paths, "RocksDB", None, Some(&empty_allowlist)).is_err());
    }
}
