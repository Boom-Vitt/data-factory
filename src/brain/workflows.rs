//! Zero-LLM Recurring Workflow Miner & Actionable Cross-Session Knowledge Gap Detector.
//!
//! Operates 100% deterministically in offline Pure Rust with zero LLM calls, strict
//! secret redaction (`crate::redact::redact_secrets`), UTF-8/Thai safety, and
//! fail-closed scope isolation (`crate::brain::tokens::narrow_scopes`).

use crate::brain::blackboard::{list_blackboard_scoped, MAX_BLACKBOARD_ENTRIES};
use crate::brain::ingest::{load_chunks, load_documents};
use crate::brain::memory::list_active_memories_scoped;
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::{BrainDocKind, MemoryKind};
use crate::bridge::flywheel::{list_retrieval_feedback_scoped, FeedbackKind};
use crate::config::{truncate_chars, StorePaths};
use crate::graphrag::code_impact::{
    compute_repo_hotspots, find_orphan_symbols, load_code_impact,
};
use crate::graphrag::load_graph_snapshot_scoped;
use crate::graphrag::temporal::{analyze_bitemporal_graph, FactStatus};
use crate::rag::retriever::chunk_allowed_in_scopes;
use crate::rag::tokenizer::{is_stopword, tokenize};
use crate::redact::redact_secrets;
use anyhow::Result;
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;

const DEFAULT_NAMESPACE: &str = "default";
const ID_HEX_CHARS: usize = 12;
const MIN_WORKFLOW_STEPS: usize = 2;
const MAX_WORKFLOW_STEPS: usize = 4;
const MAX_STEPS_PER_SOURCE: usize = 256;
const MAX_CHAIN_KEYS: usize = 4096;
const MAX_STEP_CHARS: usize = 96;
const MAX_WORKFLOW_NAME_CHARS: usize = 80;
const MAX_SAMPLE_SOURCES: usize = 5;
const MAX_ERROR_SIG_CHARS: usize = 160;
const MAX_FIX_SUMMARY_CHARS: usize = 240;
const MAX_ERROR_FIX_LINE_GAP: usize = 6;
const FEEDBACK_SCAN_LIMIT: usize = 500;
const HOTSPOT_TOP_K: usize = 15;
const ORPHAN_SYMBOL_LIMIT: usize = 200;
const MIN_ORPHAN_SURFACE_COUNT: usize = 3;

const EN_ERROR_CUES: &[&str] = &[
    "error:",
    "failed:",
    "failure:",
    "panicked",
    "panic:",
    "exception:",
];

const TH_ERROR_CUES: &[&str] = &["ข้อผิดพลาด", "พัง", "ล้มเหลว"];

const EN_FIX_CUES: &[&str] = &[
    "fixed by",
    "resolved by",
    "solution:",
    "workaround:",
    "fixed:",
    "fix:",
];

const TH_FIX_CUES: &[&str] = &["แก้ไขโดย", "วิธีแก้", "แก้โดย", "แก้ไข"];

const GENERIC_FILE_STEMS: &[&str] = &["mod", "lib", "main", "index", "init", "__init__"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MinedWorkflow {
    pub id: String,
    pub name: String,
    pub namespace: String,
    pub steps: Vec<String>,
    pub occurrences: usize,
    pub confidence: f64,
    pub sample_sources: Vec<String>,
    pub suggested_skill_markdown: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecurringErrorFix {
    pub id: String,
    pub namespace: String,
    pub error_signature: String,
    pub fix_summary: String,
    pub occurrences: usize,
    pub sources: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowMiningReport {
    pub scanned_chunks: usize,
    pub scanned_blackboard: usize,
    pub workflows: Vec<MinedWorkflow>,
    pub error_fix_patterns: Vec<RecurringErrorFix>,
    pub summary_en: String,
    pub summary_th: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GapCategory {
    #[serde(rename = "retrieval_miss_cluster")]
    RetrievalMissCluster,
    #[serde(rename = "undocumented_code_hotspot")]
    UndocumentedCodeHotspot,
    #[serde(rename = "disputed_or_stale_belief")]
    DisputedOrStaleBelief,
    #[serde(rename = "orphan_code_surface")]
    OrphanCodeSurface,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeGap {
    pub id: String,
    pub category: GapCategory,
    pub severity: String,
    pub namespace: String,
    pub topic: String,
    pub evidence_count: usize,
    pub rationale_en: String,
    pub rationale_th: String,
    pub recommended_doc_title: String,
    pub suggested_action: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeGapReport {
    pub total_gaps: usize,
    pub high_severity_count: usize,
    pub gaps: Vec<KnowledgeGap>,
    pub summary_en: String,
    pub summary_th: String,
}

struct WorkflowSource {
    namespace: String,
    source_label: String,
    text: String,
}

struct ChainAccum {
    namespace: String,
    steps: Vec<String>,
    occurrences: usize,
    sources: Vec<String>,
    seen_sources: HashSet<String>,
}

struct ErrorFixAccum {
    namespace: String,
    display_error: String,
    fix_counts: BTreeMap<String, usize>,
    occurrences: usize,
    sources: Vec<String>,
    seen_sources: HashSet<String>,
}

fn numbered_line_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:\s*[-*•]\s*)?(?:(?:step|ขั้นตอนที่?)\s*)?(\d{1,2})[.):]\s+(.+)$")
            .expect("valid numbered line regex")
    })
}

fn backtick_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"`([^`\r\n]{2,160})`").expect("valid backtick regex"))
}

fn hex_addr_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b0x[0-9a-fA-F]{4,}\b").expect("valid hex address regex"))
}

fn uuid_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
            .expect("valid uuid regex")
    })
}

fn line_col_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r":\d+(?::\d+)?").expect("valid line-col regex"))
}

fn long_num_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b\d{4,}\b").expect("valid long number regex"))
}

fn redact_clean(text: &str) -> String {
    redact_secrets(text).0
}

fn deterministic_id(prefix: &str, seed: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(prefix.as_bytes());
    hasher.update(b"|");
    hasher.update(seed.as_bytes());
    let digest = hex::encode(hasher.finalize());
    format!("{prefix}_{}", &digest[..ID_HEX_CHARS])
}

fn normalize_namespace(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        DEFAULT_NAMESPACE.to_string()
    } else {
        redact_clean(trimmed)
    }
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Mine recurring developer workflows (2-to-4-step sequential command/procedure chains)
/// and recurring bilingual `Error -> Fix` patterns strictly within `allowed_scopes`.
pub fn mine_recurring_workflows_scoped(
    paths: &StorePaths,
    namespace: Option<&str>,
    min_occurrences: usize,
    max_results: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<WorkflowMiningReport> {
    let effective_scopes = narrow_scopes(namespace, allowed_scopes)?;
    let min_occ = min_occurrences.clamp(1, 50);
    let max_res = max_results.clamp(1, 100);

    let all_chunks = load_chunks(paths)?;
    let scoped_chunks: Vec<_> = all_chunks
        .into_iter()
        .filter(|chunk| {
            effective_scopes
                .as_deref()
                .is_none_or(|scopes| chunk_allowed_in_scopes(chunk, scopes))
        })
        .collect();
    let scanned_chunks = scoped_chunks.len();

    let blackboard_entries =
        list_blackboard_scoped(paths, namespace, true, MAX_BLACKBOARD_ENTRIES, allowed_scopes)?;
    let scanned_blackboard = blackboard_entries.len();

    let mut synced_memory_ids: HashSet<String> = HashSet::new();
    let mut sources: Vec<WorkflowSource> = Vec::with_capacity(scanned_chunks + scanned_blackboard);

    for chunk in scoped_chunks {
        if let Some(mem_id) = chunk.doc_id.strip_prefix("memdoc:") {
            synced_memory_ids.insert(mem_id.to_string());
        }
        let ns = normalize_namespace(&chunk.namespace);
        let raw_label = if !chunk.doc_title.trim().is_empty() {
            chunk.doc_title.trim().to_string()
        } else if !chunk.source.trim().is_empty() {
            chunk.source.trim().to_string()
        } else {
            chunk.id.clone()
        };
        let combined = if chunk.section.trim().is_empty() {
            chunk.text
        } else {
            format!("{}\n{}", chunk.section, chunk.text)
        };
        sources.push(WorkflowSource {
            namespace: ns,
            source_label: truncate_chars(&redact_clean(&raw_label), 96),
            text: redact_clean(&combined),
        });
    }

    for entry in blackboard_entries {
        let ns = normalize_namespace(&entry.scope);
        let raw_label = format!("blackboard:{}:{}", entry.id, entry.title.trim());
        let combined = format!("{}\n{}", entry.title, entry.content);
        sources.push(WorkflowSource {
            namespace: ns,
            source_label: truncate_chars(&redact_clean(&raw_label), 96),
            text: redact_clean(&combined),
        });
    }

    for mem in list_active_memories_scoped(paths, effective_scopes.as_deref())? {
        if synced_memory_ids.contains(&mem.id) {
            continue;
        }
        let ns = normalize_namespace(&mem.namespace);
        let raw_label = if mem.title.trim().is_empty() {
            format!("memory:{}", mem.id)
        } else {
            format!("memory:{}:{}", mem.id, mem.title.trim())
        };
        let combined = if mem.title.trim().is_empty() {
            mem.content
        } else {
            format!("{}\n{}", mem.title, mem.content)
        };
        sources.push(WorkflowSource {
            namespace: ns,
            source_label: truncate_chars(&redact_clean(&raw_label), 96),
            text: redact_clean(&combined),
        });
    }

    let mut chain_map: HashMap<(String, Vec<String>), ChainAccum> = HashMap::new();
    let mut error_fix_map: HashMap<(String, String), ErrorFixAccum> = HashMap::new();

    for src in &sources {
        let ns_key = src.namespace.to_ascii_lowercase();

        // 1. Mine contiguous 2..=4 step chains (supporting repeated chains in session logs).
        let steps = extract_normalized_steps(&src.text);
        if steps.len() >= MIN_WORKFLOW_STEPS {
            for win_len in MIN_WORKFLOW_STEPS..=MAX_WORKFLOW_STEPS.min(steps.len()) {
                let mut per_source_counts: HashMap<Vec<String>, usize> = HashMap::new();
                let mut last_end_by_chain: HashMap<Vec<String>, usize> = HashMap::new();
                for start in 0..=(steps.len() - win_len) {
                    let window = steps[start..start + win_len].to_vec();
                    if !has_multiple_distinct_steps(&window) {
                        continue;
                    }
                    // Count non-overlapping occurrences within the same source.
                    if last_end_by_chain
                        .get(&window)
                        .is_some_and(|&prev_end| start < prev_end)
                    {
                        continue;
                    }
                    last_end_by_chain.insert(window.clone(), start + win_len);
                    *per_source_counts.entry(window).or_insert(0) += 1;
                }

                for (chain, count) in per_source_counts {
                    let key = (ns_key.clone(), chain);
                    let at_capacity = chain_map.len() >= MAX_CHAIN_KEYS;
                    match chain_map.entry(key) {
                        Entry::Occupied(mut entry) => {
                            let acc = entry.get_mut();
                            acc.occurrences += count;
                            if acc.sources.len() < MAX_SAMPLE_SOURCES
                                && acc.seen_sources.insert(src.source_label.clone())
                            {
                                acc.sources.push(src.source_label.clone());
                            }
                        }
                        Entry::Vacant(entry) if !at_capacity => {
                            let steps = entry.key().1.clone();
                            let mut seen_sources = HashSet::new();
                            seen_sources.insert(src.source_label.clone());
                            entry.insert(ChainAccum {
                                namespace: src.namespace.clone(),
                                steps,
                                occurrences: count,
                                sources: vec![src.source_label.clone()],
                                seen_sources,
                            });
                        }
                        Entry::Vacant(_) => {}
                    }
                }
            }
        }

        // 2. Mine bilingual Error -> Fix pairs.
        for (raw_err, raw_fix) in extract_error_fix_pairs(&src.text) {
            let norm_key = normalize_error_signature_key(&raw_err);
            if norm_key.chars().count() < 4 {
                continue;
            }
            let display_err = truncate_chars(&redact_clean(&collapse_ws(&raw_err)), MAX_ERROR_SIG_CHARS);
            let display_fix = truncate_chars(&redact_clean(&collapse_ws(&raw_fix)), MAX_FIX_SUMMARY_CHARS);
            if display_err.is_empty() || display_fix.is_empty() {
                continue;
            }

            let key = (ns_key.clone(), norm_key);
            let at_capacity = error_fix_map.len() >= MAX_CHAIN_KEYS;
            match error_fix_map.entry(key) {
                Entry::Occupied(mut entry) => {
                    let acc = entry.get_mut();
                    acc.occurrences += 1;
                    *acc.fix_counts.entry(display_fix).or_insert(0) += 1;
                    if acc.sources.len() < MAX_SAMPLE_SOURCES
                        && acc.seen_sources.insert(src.source_label.clone())
                    {
                        acc.sources.push(src.source_label.clone());
                    }
                }
                Entry::Vacant(entry) if !at_capacity => {
                    let mut fix_counts = BTreeMap::new();
                    fix_counts.insert(display_fix, 1);
                    let mut seen_sources = HashSet::new();
                    seen_sources.insert(src.source_label.clone());
                    entry.insert(ErrorFixAccum {
                        namespace: src.namespace.clone(),
                        display_error: display_err,
                        fix_counts,
                        occurrences: 1,
                        sources: vec![src.source_label.clone()],
                        seen_sources,
                    });
                }
                Entry::Vacant(_) => {}
            }
        }
    }

    // Filter candidate chains by min_occ and prune redundant strict sub-chains that only
    // appear inside a longer workflow with at least as many occurrences.
    let mut candidate_chains: Vec<ChainAccum> = chain_map
        .into_values()
        .filter(|acc| acc.occurrences >= min_occ)
        .collect();
    candidate_chains.sort_by(|a, b| {
        b.steps
            .len()
            .cmp(&a.steps.len())
            .then_with(|| b.occurrences.cmp(&a.occurrences))
            .then_with(|| a.namespace.cmp(&b.namespace))
            .then_with(|| a.steps.cmp(&b.steps))
    });

    let mut kept_chains: Vec<ChainAccum> = Vec::new();
    for cand in candidate_chains {
        let subsumed = kept_chains.iter().any(|longer| {
            longer.namespace.eq_ignore_ascii_case(&cand.namespace)
                && longer.steps.len() > cand.steps.len()
                && longer.occurrences >= cand.occurrences
                && is_contiguous_subslice(&longer.steps, &cand.steps)
        });
        if !subsumed {
            kept_chains.push(cand);
        }
    }

    let mut workflows: Vec<MinedWorkflow> = kept_chains
        .into_iter()
        .map(|acc| {
            let ns = redact_clean(&acc.namespace);
            let steps: Vec<String> = acc.steps.into_iter().map(|s| redact_clean(&s)).collect();
            let id = deterministic_id("wf", &format!("{ns}|{}", steps.join("\u{1f}")));
            let name = truncate_chars(&redact_clean(&steps.join(" -> ")), MAX_WORKFLOW_NAME_CHARS);
            let occ_f = acc.occurrences as f64;
            let confidence = (occ_f / (occ_f + 2.0)).clamp(0.0, 1.0);
            let sample_sources: Vec<String> = acc
                .sources
                .into_iter()
                .map(|s| redact_clean(&s))
                .collect();
            let suggested_skill_markdown =
                render_skill_markdown(&id, &name, &ns, &steps, acc.occurrences, confidence, &sample_sources);
            MinedWorkflow {
                id,
                name,
                namespace: ns,
                steps,
                occurrences: acc.occurrences,
                confidence,
                sample_sources,
                suggested_skill_markdown,
            }
        })
        .collect();

    workflows.sort_by(|a, b| {
        b.occurrences
            .cmp(&a.occurrences)
            .then_with(|| b.steps.len().cmp(&a.steps.len()))
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.id.cmp(&b.id))
    });
    workflows.truncate(max_res);

    let mut error_fix_patterns: Vec<RecurringErrorFix> = error_fix_map
        .into_iter()
        .filter(|(_, acc)| acc.occurrences >= min_occ)
        .map(|((ns_key, norm_err_key), acc)| {
            let ns = redact_clean(&acc.namespace);
            let id = deterministic_id("ef", &format!("{ns_key}|{norm_err_key}"));
            let fix_summary = acc
                .fix_counts
                .into_iter()
                .max_by(|(fix_a, cnt_a), (fix_b, cnt_b)| {
                    cnt_a
                        .cmp(cnt_b)
                        .then_with(|| fix_a.chars().count().cmp(&fix_b.chars().count()))
                })
                .map(|(fix, _)| redact_clean(&fix))
                .unwrap_or_default();
            let sources: Vec<String> = acc
                .sources
                .into_iter()
                .map(|s| redact_clean(&s))
                .collect();
            RecurringErrorFix {
                id,
                namespace: ns,
                error_signature: redact_clean(&acc.display_error),
                fix_summary,
                occurrences: acc.occurrences,
                sources,
            }
        })
        .collect();

    error_fix_patterns.sort_by(|a, b| {
        b.occurrences
            .cmp(&a.occurrences)
            .then_with(|| a.error_signature.cmp(&b.error_signature))
            .then_with(|| a.id.cmp(&b.id))
    });
    error_fix_patterns.truncate(max_res);

    let summary_en = redact_clean(&format!(
        "Scanned {scanned_chunks} chunks and {scanned_blackboard} blackboard entries; mined {} recurring workflows and {} recurring error-fix patterns (min_occurrences={min_occ}).",
        workflows.len(),
        error_fix_patterns.len()
    ));
    let summary_th = redact_clean(&format!(
        "สแกน {scanned_chunks} ชังก์ และ {scanned_blackboard} รายการกระดานร่วม พบเวิร์กโฟลว์ซ้ำ {} รูปแบบ และรูปแบบข้อผิดพลาดพร้อมวิธีแก้ {} รายการ (ขั้นต่ำ {min_occ} ครั้ง)",
        workflows.len(),
        error_fix_patterns.len()
    ));

    Ok(WorkflowMiningReport {
        scanned_chunks,
        scanned_blackboard,
        workflows,
        error_fix_patterns,
        summary_en,
        summary_th,
    })
}

/// Detect actionable cross-session knowledge gaps strictly within `allowed_scopes`.
///
/// Combines three zero-LLM signals:
/// 1. `RetrievalMissCluster` from scoped retrieval feedback (`LowConfidenceMiss`,
///    `WrongCitation`, `UserCorrection`).
/// 2. `UndocumentedCodeHotspot` & `OrphanCodeSurface` from `code_impact.json` —
///    **strictly only when `allowed_scopes.is_none()`** so host repo paths never
///    leak to scoped guest tokens.
/// 3. `DisputedOrStaleBelief` from bi-temporal analysis of the scoped knowledge graph.
pub fn detect_knowledge_gaps_scoped(
    paths: &StorePaths,
    namespace: Option<&str>,
    max_gaps: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<KnowledgeGapReport> {
    let effective_scopes = narrow_scopes(namespace, allowed_scopes)?;
    let cap = max_gaps.clamp(1, 100);
    let default_ns = namespace
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(redact_clean)
        .unwrap_or_else(|| DEFAULT_NAMESPACE.to_string());

    let mut gaps: Vec<KnowledgeGap> = Vec::new();

    // Signal 1: RetrievalMissCluster
    collect_retrieval_miss_gaps(paths, namespace, allowed_scopes, &mut gaps)?;

    // Signal 2: UndocumentedCodeHotspot & OrphanCodeSurface (STRICTLY Master/unscoped ONLY!)
    if allowed_scopes.is_none() {
        collect_code_surface_gaps(paths, &default_ns, &mut gaps)?;
    }

    // Signal 3: DisputedOrStaleBelief
    collect_bitemporal_belief_gaps(
        paths,
        effective_scopes.as_deref(),
        &default_ns,
        &mut gaps,
    )?;

    gaps.sort_by(|a, b| {
        severity_rank(&a.severity)
            .cmp(&severity_rank(&b.severity))
            .then_with(|| b.evidence_count.cmp(&a.evidence_count))
            .then_with(|| a.topic.cmp(&b.topic))
            .then_with(|| a.id.cmp(&b.id))
    });
    gaps.truncate(cap);

    let total_gaps = gaps.len();
    let high_severity_count = gaps.iter().filter(|g| g.severity == "high").count();

    let summary_en = redact_clean(&format!(
        "Detected {total_gaps} actionable knowledge gaps ({high_severity_count} high severity)."
    ));
    let summary_th = redact_clean(&format!(
        "ตรวจพบช่องว่างความรู้ที่ควรดำเนินการ {total_gaps} รายการ (ระดับความสำคัญสูง {high_severity_count} รายการ)"
    ));

    Ok(KnowledgeGapReport {
        total_gaps,
        high_severity_count,
        gaps,
        summary_en,
        summary_th,
    })
}

fn collect_retrieval_miss_gaps(
    paths: &StorePaths,
    namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
    out: &mut Vec<KnowledgeGap>,
) -> Result<()> {
    let feedback = list_retrieval_feedback_scoped(
        paths,
        namespace,
        None,
        FEEDBACK_SCAN_LIMIT,
        allowed_scopes,
    )?;

    let misses: Vec<_> = feedback
        .into_iter()
        .filter(|ev| {
            matches!(
                ev.kind,
                FeedbackKind::LowConfidenceMiss
                    | FeedbackKind::WrongCitation
                    | FeedbackKind::UserCorrection
            )
        })
        .collect();

    if misses.is_empty() {
        return Ok(());
    }

    // Compute per-namespace salient keyword frequencies across miss queries so related
    // misses naturally cluster around their shared top keywords.
    let mut ns_token_freq: HashMap<String, HashMap<String, usize>> = HashMap::new();
    let mut per_event_tokens: Vec<(String, String, Vec<String>)> = Vec::with_capacity(misses.len());

    for ev in &misses {
        let ns = normalize_namespace(&ev.namespace);
        let ns_key = ns.to_ascii_lowercase();
        let redacted_q = redact_clean(&ev.query);
        let salient = extract_salient_keywords(&redacted_q);
        let unique: HashSet<String> = salient.iter().cloned().collect();
        let freq_map = ns_token_freq.entry(ns_key).or_default();
        for tok in unique {
            *freq_map.entry(tok).or_insert(0) += 1;
        }
        per_event_tokens.push((ns, redacted_q, salient));
    }

    struct MissCluster {
        namespace: String,
        topic: String,
        count: usize,
        sample_query: String,
    }

    let mut clusters: HashMap<(String, String), MissCluster> = HashMap::new();

    for (ns, redacted_q, salient) in per_event_tokens {
        let ns_key = ns.to_ascii_lowercase();
        let freq_map = ns_token_freq.get(&ns_key);

        let cluster_topic = if salient.is_empty() {
            let fallback = collapse_ws(&redacted_q).to_lowercase();
            truncate_chars(&fallback, 48)
        } else {
            let mut dedup: Vec<String> = Vec::new();
            let mut seen: HashSet<String> = HashSet::new();
            for tok in salient {
                if seen.insert(tok.clone()) {
                    dedup.push(tok);
                }
            }
            dedup.sort_by(|a, b| {
                let fa = freq_map.and_then(|m| m.get(a)).copied().unwrap_or(0);
                let fb = freq_map.and_then(|m| m.get(b)).copied().unwrap_or(0);
                fb.cmp(&fa)
                    .then_with(|| b.chars().count().cmp(&a.chars().count()))
                    .then_with(|| a.cmp(b))
            });
            let mut top: Vec<String> = dedup.into_iter().take(2).collect();
            top.sort();
            top.join(" ")
        };

        if cluster_topic.is_empty() {
            continue;
        }

        let key = (ns_key, cluster_topic.clone());
        let entry = clusters.entry(key).or_insert_with(|| MissCluster {
            namespace: ns.clone(),
            topic: cluster_topic.clone(),
            count: 0,
            sample_query: truncate_chars(&collapse_ws(&redacted_q), 120),
        });
        entry.count += 1;
    }

    for ((ns_key, _), cluster) in clusters {
        let severity = if cluster.count >= 2 { "high" } else { "medium" }.to_string();
        let topic = redact_clean(&cluster.topic);
        let sample = redact_clean(&cluster.sample_query);
        let ns = redact_clean(&cluster.namespace);
        let id = deterministic_id("gap", &format!("miss|{ns_key}|{topic}"));
        let recommended_doc_title = redact_clean(&format!("Reference Guide: {}", title_preview(&topic)));
        let rationale_en = redact_clean(&format!(
            "{} retrieval miss/correction event(s) clustered around \"{}\" (e.g. \"{}\").",
            cluster.count, topic, sample
        ));
        let rationale_th = redact_clean(&format!(
            "พบเหตุการณ์ค้นหาไม่พบหรือการแก้ไขคำตอบ {} ครั้งในหัวข้อ \"{}\" (เช่น \"{}\")",
            cluster.count, topic, sample
        ));
        let suggested_action = redact_clean(&format!(
            "Write a canonical guide or memory for \"{}\" and ingest it into namespace \"{}\".",
            topic, ns
        ));

        out.push(KnowledgeGap {
            id,
            category: GapCategory::RetrievalMissCluster,
            severity,
            namespace: ns,
            topic,
            evidence_count: cluster.count,
            rationale_en,
            rationale_th,
            recommended_doc_title,
            suggested_action,
        });
    }

    Ok(())
}

fn collect_code_surface_gaps(
    paths: &StorePaths,
    default_ns: &str,
    out: &mut Vec<KnowledgeGap>,
) -> Result<()> {
    let Some(index) = load_code_impact(paths)? else {
        return Ok(());
    };

    let hotspot_report = compute_repo_hotspots(&index, HOTSPOT_TOP_K);

    // Gather all non-code Markdown/Obsidian docs and active Decision memories to verify
    // whether each high-impact hotspot file is documented.
    let docs = load_documents(paths)?;
    let decision_memories = list_active_memories_scoped(paths, None)?;

    let mut doc_haystacks: Vec<String> = Vec::new();
    for doc in docs {
        if matches!(doc.kind, BrainDocKind::Markdown | BrainDocKind::ObsidianNote) {
            let combined = format!(
                "{}\n{}\n{}",
                doc.title,
                doc.tags.join(" "),
                doc.content
            )
            .to_lowercase();
            doc_haystacks.push(combined);
        }
    }
    for mem in decision_memories {
        if mem.kind == MemoryKind::Decision {
            let combined = format!(
                "{}\n{}\n{}",
                mem.title,
                mem.tags.join(" "),
                mem.content
            )
            .to_lowercase();
            doc_haystacks.push(combined);
        }
    }

    let ns = redact_clean(default_ns);
    for hotspot in &hotspot_report.hotspots {
        let is_high_risk = matches!(hotspot.risk_tier.as_str(), "high" | "critical");
        if hotspot.fan_in < 2 && !is_high_risk {
            continue;
        }
        if is_code_file_documented(&hotspot.file, &doc_haystacks) {
            continue;
        }

        let severity = if is_high_risk { "high" } else { "medium" }.to_string();
        let topic = redact_clean(&hotspot.file);
        let id = deterministic_id("gap", &format!("hotspot|{ns}|{topic}"));
        let basename = Path::new(&hotspot.file)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&hotspot.file);
        let evidence_count = hotspot.fan_in.max(1);
        let rationale_en = redact_clean(&format!(
            "Code hotspot \"{}\" (fan_in={}, fan_out={}, risk_tier={}) is not referenced in any Markdown doc or active Decision memory.",
            topic, hotspot.fan_in, hotspot.fan_out, hotspot.risk_tier
        ));
        let rationale_th = redact_clean(&format!(
            "ไฟล์โค้ดที่มีการพึ่งพาสูง \"{}\" (fan_in={}, fan_out={}, ระดับความเสี่ยง={}) ยังไม่ถูกอ้างอิงในเอกสาร Markdown หรือความจำประเภท Decision",
            topic, hotspot.fan_in, hotspot.fan_out, hotspot.risk_tier
        ));
        let recommended_doc_title = redact_clean(&format!("Architecture Note: {basename}"));
        let suggested_action = redact_clean(&format!(
            "Document invariants, caller contracts, and failure modes of \"{}\" in a Markdown doc or Decision memory.",
            topic
        ));

        out.push(KnowledgeGap {
            id,
            category: GapCategory::UndocumentedCodeHotspot,
            severity,
            namespace: ns.clone(),
            topic,
            evidence_count,
            rationale_en,
            rationale_th,
            recommended_doc_title,
            suggested_action,
        });
    }

    let orphans = find_orphan_symbols(&index, ORPHAN_SYMBOL_LIMIT);
    if orphans.len() >= MIN_ORPHAN_SURFACE_COUNT {
        let sample_names: Vec<String> = orphans
            .iter()
            .take(5)
            .map(|sym| redact_clean(&format!("{} ({})", sym.name, sym.file_path)))
            .collect();
        let samples_joined = sample_names.join(", ");
        let topic = redact_clean(&format!("{} unreferenced code symbols", orphans.len()));
        let id = deterministic_id("gap", &format!("orphan|{ns}|{}", orphans.len()));
        let rationale_en = redact_clean(&format!(
            "Found {} symbols with no cross-file callers (e.g. {}). They may represent undocumented public APIs or dead code.",
            orphans.len(),
            samples_joined
        ));
        let rationale_th = redact_clean(&format!(
            "พบสัญลักษณ์โค้ดที่ไม่มีไฟล์อื่นเรียกใช้จำนวน {} รายการ (เช่น {}) อาจเป็น API ที่ยังไม่มีเอกสารหรือโค้ดที่ไม่ได้ใช้งานแล้ว",
            orphans.len(),
            samples_joined
        ));

        out.push(KnowledgeGap {
            id,
            category: GapCategory::OrphanCodeSurface,
            severity: "low".to_string(),
            namespace: ns,
            topic,
            evidence_count: orphans.len(),
            rationale_en,
            rationale_th,
            recommended_doc_title: "Public API Surface & Dead-Code Audit".to_string(),
            suggested_action: redact_clean(
                "Audit unreferenced symbols: document intentional entrypoints or prune obsolete helpers.",
            ),
        });
    }

    Ok(())
}

fn collect_bitemporal_belief_gaps(
    paths: &StorePaths,
    effective_scopes: Option<&[String]>,
    default_ns: &str,
    out: &mut Vec<KnowledgeGap>,
) -> Result<()> {
    let Some(snapshot) = load_graph_snapshot_scoped(paths, effective_scopes)? else {
        return Ok(());
    };

    let analysis = analyze_bitemporal_graph(&snapshot);
    let entity_ns_map: HashMap<&str, String> = snapshot
        .entities
        .iter()
        .map(|ent| {
            let resolved = ent
                .namespaces
                .iter()
                .find(|ns| {
                    effective_scopes.is_none_or(|scopes| {
                        scopes.iter().any(|s| s.eq_ignore_ascii_case(ns.trim()))
                    })
                })
                .or_else(|| ent.namespaces.first())
                .map(|s| normalize_namespace(s))
                .unwrap_or_else(|| default_ns.to_string());
            (ent.id.as_str(), resolved)
        })
        .collect();

    let mut emitted_disputed_subjects: HashSet<(String, String)> = HashSet::new();

    // 1. Active contradictions (`resolution == "disputed"`) -> severity "high"
    for contradiction in &analysis.contradictions {
        if !contradiction.resolution.eq_ignore_ascii_case("disputed") {
            continue;
        }
        let ns = entity_ns_map
            .get(contradiction.subject_id.as_str())
            .cloned()
            .unwrap_or_else(|| default_ns.to_string());
        let topic = redact_clean(&format!(
            "{}: {} vs {}",
            contradiction.subject_name, contradiction.older_target, contradiction.newer_target
        ));
        let id = deterministic_id("gap", &format!("disputed|{ns}|{}", contradiction.id));
        emitted_disputed_subjects.insert((
            contradiction.subject_id.clone(),
            contradiction.older_edge_id.clone(),
        ));
        emitted_disputed_subjects.insert((
            contradiction.subject_id.clone(),
            contradiction.newer_edge_id.clone(),
        ));

        let rationale_en = if contradiction.explanation_en.trim().is_empty() {
            redact_clean(&format!(
                "Disputed belief for \"{}\" in family \"{}\": conflicting targets \"{}\" and \"{}\".",
                contradiction.subject_name,
                contradiction.relation_family,
                contradiction.older_target,
                contradiction.newer_target
            ))
        } else {
            redact_clean(&contradiction.explanation_en)
        };
        let rationale_th = if contradiction.explanation_th.trim().is_empty() {
            redact_clean(&format!(
                "พบความเชื่อที่ขัดแย้งกันของ \"{}\" ระหว่าง \"{}\" และ \"{}\"",
                contradiction.subject_name, contradiction.older_target, contradiction.newer_target
            ))
        } else {
            redact_clean(&contradiction.explanation_th)
        };
        let recommended_doc_title = redact_clean(&format!(
            "ADR: Resolve {} ({})",
            contradiction.subject_name, contradiction.relation_family
        ));
        let suggested_action = redact_clean(&format!(
            "Record an authoritative Decision memory resolving whether \"{}\" uses \"{}\" or \"{}\".",
            contradiction.subject_name, contradiction.older_target, contradiction.newer_target
        ));

        out.push(KnowledgeGap {
            id,
            category: GapCategory::DisputedOrStaleBelief,
            severity: "high".to_string(),
            namespace: redact_clean(&ns),
            topic,
            evidence_count: 2,
            rationale_en,
            rationale_th,
            recommended_doc_title,
            suggested_action,
        });
    }

    // 2. Superseded beliefs lacking a fresh active assertive replacement -> severity "medium"
    for fact in &analysis.facts {
        if fact.status != FactStatus::Superseded {
            continue;
        }
        if emitted_disputed_subjects.contains(&(fact.source_id.clone(), fact.edge_id.clone())) {
            continue;
        }
        let has_fresh_active_replacement = analysis.facts.iter().any(|other| {
            other.status == FactStatus::Active
                && other.source_id == fact.source_id
                && other.target_id != fact.target_id
                && !is_negation_relation(&other.relation)
        });
        if has_fresh_active_replacement {
            continue;
        }

        let ns = entity_ns_map
            .get(fact.source_id.as_str())
            .cloned()
            .unwrap_or_else(|| default_ns.to_string());
        let topic = redact_clean(&format!(
            "{} {} {} (stale)",
            fact.source_name, fact.relation, fact.target_name
        ));
        let id = deterministic_id("gap", &format!("stale|{ns}|{}", fact.edge_id));
        let rationale_en = redact_clean(&format!(
            "Belief \"{} {} {}\" was superseded/deprecated with no fresh active replacement recorded.",
            fact.source_name, fact.relation, fact.target_name
        ));
        let rationale_th = redact_clean(&format!(
            "ข้อมูล \"{} {} {}\" ถูกยกเลิกหรือแทนที่แล้ว แต่ยังไม่มีข้อมูลปัจจุบันที่ใช้งานจริงมาแทนที่",
            fact.source_name, fact.relation, fact.target_name
        ));
        let recommended_doc_title =
            redact_clean(&format!("Status Update: {} Replacement", fact.source_name));
        let suggested_action = redact_clean(&format!(
            "Document the current active replacement or retirement status for \"{}\" (previously \"{}\").",
            fact.source_name, fact.target_name
        ));

        out.push(KnowledgeGap {
            id,
            category: GapCategory::DisputedOrStaleBelief,
            severity: "medium".to_string(),
            namespace: redact_clean(&ns),
            topic,
            evidence_count: fact.evidence.len().max(1),
            rationale_en,
            rationale_th,
            recommended_doc_title,
            suggested_action,
        });
    }

    Ok(())
}

fn is_negation_relation(rel: &str) -> bool {
    let norm = rel.trim().to_ascii_uppercase().replace(['-', ' '], "_");
    matches!(norm.as_str(), "DEPRECATED" | "REPLACED_BY")
}

fn severity_rank(severity: &str) -> u8 {
    match severity {
        "high" => 0,
        "medium" => 1,
        "low" => 2,
        _ => 3,
    }
}

fn title_preview(topic: &str) -> String {
    let mut words = Vec::new();
    for part in topic.split_whitespace() {
        let mut chars = part.chars();
        if let Some(first) = chars.next() {
            let mut word = String::new();
            for up in first.to_uppercase() {
                word.push(up);
            }
            word.push_str(chars.as_str());
            words.push(word);
        }
    }
    truncate_chars(&words.join(" "), 64)
}

fn extract_salient_keywords(text: &str) -> Vec<String> {
    tokenize(text)
        .into_iter()
        .filter(|tok| {
            tok.chars().count() >= 2
                && !is_stopword(tok)
                && !tok.chars().all(|c| c.is_ascii_digit())
        })
        .collect()
}

fn is_code_file_documented(file_path: &str, doc_haystacks: &[String]) -> bool {
    if doc_haystacks.is_empty() {
        return false;
    }
    let normalized_path = file_path.replace('\\', "/").to_lowercase();
    let path = Path::new(&normalized_path);
    let basename = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");

    // Also compute `<parent>/<basename>` for disambiguating generic stems like `mod.rs`.
    let parent_and_file = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|p| p.to_str())
        .map(|parent| format!("{parent}/{basename}"));

    let is_generic_stem = GENERIC_FILE_STEMS.contains(&stem) || stem.len() < 3;

    for haystack in doc_haystacks {
        if !normalized_path.is_empty() && haystack.contains(&normalized_path) {
            return true;
        }
        if parent_and_file
            .as_deref()
            .is_some_and(|pf| haystack.contains(pf))
        {
            return true;
        }
        if !is_generic_stem {
            if !basename.is_empty() && contains_identifier(haystack, basename) {
                return true;
            }
            if !stem.is_empty() && contains_identifier(haystack, stem) {
                return true;
            }
        }
    }

    false
}

fn contains_identifier(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let mut start = 0usize;
    while let Some(rel_idx) = haystack[start..].find(needle) {
        let abs_idx = start + rel_idx;
        let end_idx = abs_idx + needle.len();
        let before_ok = abs_idx == 0 || !is_ident_byte(bytes[abs_idx - 1]);
        let after_ok = end_idx >= bytes.len() || !is_ident_byte(bytes[end_idx]);
        if before_ok && after_ok {
            return true;
        }
        start = abs_idx + needle.len();
    }
    false
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn has_multiple_distinct_steps(steps: &[String]) -> bool {
    let Some(first) = steps.first() else {
        return false;
    };
    steps.iter().any(|s| s != first)
}

fn is_contiguous_subslice(haystack: &[String], needle: &[String]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|win| win == needle)
}

fn push_step(out: &mut Vec<String>, step: String) {
    if out.len() >= MAX_STEPS_PER_SOURCE {
        return;
    }
    let trimmed = step.trim();
    if trimmed.is_empty() {
        return;
    }
    if out.last().is_some_and(|prev| prev == trimmed) {
        return;
    }
    out.push(truncate_chars(trimmed, MAX_STEP_CHARS));
}

/// Extract normalized sequential developer command/workflow steps from redacted text.
fn extract_normalized_steps(text: &str) -> Vec<String> {
    let mut steps: Vec<String> = Vec::new();
    // Lazily detect whether the source has >= 2 numbered lines so non-command prose
    // steps are only emitted for multi-item sequences without scanning huge logs eagerly.
    let mut has_multi_numbered: Option<bool> = None;

    for raw_line in text.lines() {
        if steps.len() >= MAX_STEPS_PER_SOURCE {
            break;
        }
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("```") {
            continue;
        }

        // Skip lines that are explicit Error -> Fix annotations so they don't pollute workflows.
        if find_error_cue(line).is_some() && find_fix_cue(line).is_some() {
            continue;
        }

        // 1. Arrow chains: `A -> B -> C`, `A → B → C`, `A => B => C`
        let arrow_steps = extract_arrow_chain_steps(line);
        if arrow_steps.len() >= 2 {
            for s in arrow_steps {
                push_step(&mut steps, s);
            }
            continue;
        }

        // 2. Numbered step list items (`1. ...`, `Step 2: ...`)
        if let Some(body) = numbered_line_re()
            .captures(raw_line)
            .and_then(|caps| caps.get(2))
            .map(|m| m.as_str().trim())
        {
            let cmd_steps = extract_commands_from_line(body);
            if !cmd_steps.is_empty() {
                for s in cmd_steps {
                    push_step(&mut steps, s);
                }
            } else if *has_multi_numbered.get_or_insert_with(|| {
                text.lines()
                    .filter(|l| numbered_line_re().is_match(l))
                    .take(2)
                    .count()
                    >= 2
            }) {
                if let Some(norm) = normalize_prose_step(body) {
                    push_step(&mut steps, norm);
                }
            }
            continue;
        }

        // 3. Shell / CLI commands (bare lines, `$ cmd`, `cmd1 && cmd2`, or backticked commands)
        let cmd_steps = extract_commands_from_line(line);
        for s in cmd_steps {
            push_step(&mut steps, s);
        }
    }

    steps
}

fn extract_arrow_chain_steps(line: &str) -> Vec<String> {
    let trimmed = line.trim();
    // Guard against Rust/TypeScript/code signatures and match arms.
    if looks_like_code_signature(trimmed) {
        return Vec::new();
    }

    let (sep, require_three_or_cmd) = if trimmed.contains("->") {
        ("->", false)
    } else if trimmed.contains('→') {
        ("→", false)
    } else if trimmed.contains("=>") {
        ("=>", true)
    } else {
        return Vec::new();
    };

    let raw_parts: Vec<&str> = trimmed.split(sep).map(str::trim).collect();
    if raw_parts.len() < 2 {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut has_canonical_cmd = false;

    for (idx, part) in raw_parts.iter().enumerate() {
        let mut candidate = *part;
        // Strip short heading label before `:` on the first segment (e.g. "Flow: cargo clippy")
        if idx == 0 {
            if let Some((prefix, rest)) = candidate.split_once(':') {
                let prefix_trim = prefix.trim();
                let rest_trim = rest.trim();
                if !rest_trim.is_empty()
                    && prefix_trim.chars().count() <= 32
                    && canonicalize_single_command(prefix_trim).is_none()
                    && find_error_cue(candidate).is_none()
                {
                    candidate = rest_trim;
                }
            }
        }
        candidate = candidate.trim_matches(|c: char| c == '`' || c == '"' || c == '\'' || c.is_whitespace());
        if candidate.is_empty() {
            continue;
        }
        if find_error_cue(candidate).is_some() || find_fix_cue(candidate).is_some() {
            return Vec::new();
        }
        if let Some(cmd) = canonicalize_single_command(candidate) {
            has_canonical_cmd = true;
            out.push(cmd);
        } else if let Some(prose) = normalize_prose_step(candidate) {
            out.push(prose);
        }
    }

    if out.len() < 2 {
        return Vec::new();
    }
    if require_three_or_cmd && out.len() < 3 && !has_canonical_cmd {
        return Vec::new();
    }

    out
}

fn looks_like_code_signature(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    lower.starts_with("fn ")
        || lower.starts_with("pub fn ")
        || lower.starts_with("async fn ")
        || lower.starts_with("pub async fn ")
        || lower.starts_with("pub(crate) fn ")
        || lower.contains(") -> ")
        || lower.contains("-> result")
        || lower.contains("-> option")
        || lower.contains("-> self")
        || lower.contains("-> vec<")
        || line.contains('{')
        || line.contains('}')
        || line.contains("::")
}

fn normalize_prose_step(raw: &str) -> Option<String> {
    let cleaned = collapse_ws(
        raw.trim_matches(|c: char| {
            matches!(c, '`' | '"' | '\'' | '-' | '*' | '•' | ';' | ',' | '.')
        }),
    );
    let char_len = cleaned.chars().count();
    if !(3..=80).contains(&char_len) {
        return None;
    }
    // Lowercase ASCII letters while preserving Thai/Unicode characters intact.
    let normalized: String = cleaned
        .chars()
        .map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c })
        .collect();
    Some(truncate_chars(&normalized, MAX_STEP_CHARS))
}

fn extract_commands_from_line(line: &str) -> Vec<String> {
    let mut found = Vec::new();
    let stripped = strip_line_chrome(line);

    // Try direct shell command chain (`cmd1 && cmd2`, `cmd1 ; cmd2`, `cmd1 || cmd2`)
    let segments = split_shell_chain(stripped);
    for seg in segments {
        if let Some(cmd) = canonicalize_single_command(seg) {
            found.push(cmd);
        }
    }

    if !found.is_empty() {
        return found;
    }

    // Fall back to inline backticked commands in prose (e.g., "Run `cargo clippy` then `cargo test`")
    for caps in backtick_re().captures_iter(line) {
        if let Some(inner) = caps.get(1) {
            for seg in split_shell_chain(strip_line_chrome(inner.as_str())) {
                if let Some(cmd) = canonicalize_single_command(seg) {
                    found.push(cmd);
                }
            }
        }
    }

    if !found.is_empty() {
        return found;
    }

    // Check common bilingual prose action prefixes (`run cargo test`, `รัน cargo clippy`)
    let lower = stripped.to_ascii_lowercase();
    for prefix in [
        "run ",
        "execute ",
        "check ",
        "then ",
        "รัน ",
        "ตรวจสอบ ",
        "เรียก ",
        "ส่ง ",
    ] {
        if lower.starts_with(prefix) {
            if let Some(rest) = stripped.get(prefix.len()..) {
                for seg in split_shell_chain(rest) {
                    if let Some(cmd) = canonicalize_single_command(seg) {
                        found.push(cmd);
                    }
                }
                if !found.is_empty() {
                    return found;
                }
            }
        }
    }

    found
}

fn strip_line_chrome(line: &str) -> &str {
    let mut s = line.trim();
    loop {
        let next = if let Some(rest) = s.strip_prefix("$ ") {
            rest.trim_start()
        } else if let Some(rest) = s.strip_prefix("> ") {
            rest.trim_start()
        } else if let Some(rest) = s.strip_prefix("% ") {
            rest.trim_start()
        } else if let Some(rest) = s.strip_prefix("- ") {
            rest.trim_start()
        } else if let Some(rest) = s.strip_prefix("* ") {
            rest.trim_start()
        } else if let Some(rest) = s.strip_prefix("• ") {
            rest.trim_start()
        } else {
            s
        };
        if next.len() == s.len() {
            break;
        }
        s = next;
    }
    s.trim_matches('`').trim()
}

fn split_shell_chain(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for part in s.split("&&") {
        for sub in part.split("||") {
            for item in sub.split(';') {
                let t = item.trim().trim_matches('`').trim();
                if !t.is_empty() {
                    out.push(t);
                }
            }
        }
    }
    out
}

fn canonicalize_single_command(raw: &str) -> Option<String> {
    let trimmed = strip_line_chrome(raw);
    if trimmed.is_empty() {
        return None;
    }

    // Skip leading env assignments like `RUST_LOG=debug cargo test` or `sudo`
    let mut tokens: Vec<&str> = trimmed.split_whitespace().collect();
    while let Some(&first) = tokens.first() {
        let is_env_var = first.contains('=')
            && !first.starts_with('-')
            && first
                .split_once('=')
                .is_some_and(|(k, _)| !k.is_empty() && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'));
        if is_env_var || first.eq_ignore_ascii_case("sudo") || first.eq_ignore_ascii_case("env") {
            tokens.remove(0);
        } else {
            break;
        }
    }

    let first = (*tokens.first()?).to_ascii_lowercase();
    let sub1 = tokens.get(1).map(|s| s.to_ascii_lowercase());
    let sub2 = tokens.get(2).map(|s| s.to_ascii_lowercase());

    match first.as_str() {
        "cargo" => match sub1.as_deref() {
            Some(
                sub @ ("clippy" | "test" | "build" | "check" | "fmt" | "run" | "doc"
                | "nextest" | "bench" | "audit" | "update" | "publish"),
            ) => Some(format!("cargo {sub}")),
            _ => None,
        },
        "git" => match sub1.as_deref() {
            Some(
                sub @ ("status" | "diff" | "commit" | "add" | "push" | "pull" | "fetch"
                | "checkout" | "switch" | "rebase" | "merge" | "log" | "stash" | "branch"
                | "reset" | "cherry-pick" | "tag"),
            ) => Some(format!("git {sub}")),
            _ => None,
        },
        "pytest" => Some("pytest".to_string()),
        "ruff" => match sub1.as_deref() {
            Some(sub @ ("check" | "format")) => Some(format!("ruff {sub}")),
            _ => Some("ruff".to_string()),
        },
        "mypy" => Some("mypy".to_string()),
        "flake8" => Some("flake8".to_string()),
        "npm" | "pnpm" | "yarn" | "bun" => match sub1.as_deref() {
            Some("run") => sub2
                .as_deref()
                .filter(|s| is_clean_subcommand(s))
                .map(|script| format!("{first} run {script}")),
            Some(sub @ ("test" | "build" | "lint" | "dev" | "ci" | "install" | "start")) => {
                Some(format!("{first} {sub}"))
            }
            _ => None,
        },
        "docker" => match sub1.as_deref() {
            Some("compose") => match sub2.as_deref() {
                Some(sub @ ("up" | "down" | "build" | "logs" | "ps" | "restart" | "pull")) => {
                    Some(format!("docker compose {sub}"))
                }
                _ => Some("docker compose".to_string()),
            },
            Some(sub @ ("build" | "run" | "push" | "pull" | "ps" | "logs" | "exec")) => {
                Some(format!("docker {sub}"))
            }
            _ => None,
        },
        "docker-compose" => match sub1.as_deref() {
            Some(sub @ ("up" | "down" | "build" | "logs" | "ps" | "restart" | "pull")) => {
                Some(format!("docker compose {sub}"))
            }
            _ => Some("docker compose".to_string()),
        },
        "panyaforge" => {
            let mut parts = vec!["panyaforge".to_string()];
            for tok in tokens.iter().skip(1) {
                let lower = tok.to_ascii_lowercase();
                if is_clean_subcommand(&lower) && parts.len() < 3 {
                    parts.push(lower);
                } else {
                    break;
                }
            }
            if parts.len() >= 2 {
                Some(parts.join(" "))
            } else {
                None
            }
        }
        "python" | "python3" => match sub1.as_deref() {
            Some("-m") => {
                let module = sub2.as_deref()?;
                if module == "pytest" {
                    return Some("pytest".to_string());
                }
                if module == "ruff" {
                    return Some("ruff".to_string());
                }
                if is_clean_module_name(module) {
                    Some(format!("python3 -m {module}"))
                } else {
                    None
                }
            }
            Some(arg) if !arg.starts_with('-') => {
                let clean_arg = arg.trim_matches(|c| c == '"' || c == '\'');
                let basename = Path::new(clean_arg)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(clean_arg);
                if basename.ends_with(".py") && basename.len() <= 64 {
                    Some(format!("python3 {basename}"))
                } else {
                    None
                }
            }
            _ => None,
        },
        "go" => match sub1.as_deref() {
            Some(sub @ ("test" | "build" | "vet" | "fmt" | "run")) => Some(format!("go {sub}")),
            _ => None,
        },
        "make" => match sub1.as_deref() {
            Some(target) if is_clean_subcommand(target) => Some(format!("make {target}")),
            _ => Some("make".to_string()),
        },
        "uv" => match sub1.as_deref() {
            Some("run") => {
                if let Some(tool) = sub2.as_deref().filter(|s| is_clean_subcommand(s)) {
                    Some(format!("uv run {tool}"))
                } else {
                    Some("uv run".to_string())
                }
            }
            Some(sub @ ("sync" | "pip" | "venv")) => Some(format!("uv {sub}")),
            _ => None,
        },
        "kubectl" => match sub1.as_deref() {
            Some(sub @ ("apply" | "get" | "describe" | "logs" | "rollout" | "delete")) => {
                Some(format!("kubectl {sub}"))
            }
            _ => None,
        },
        "terraform" => match sub1.as_deref() {
            Some(sub @ ("init" | "plan" | "apply" | "validate" | "fmt")) => {
                Some(format!("terraform {sub}"))
            }
            _ => None,
        },
        _ => None,
    }
}

fn is_clean_subcommand(tok: &str) -> bool {
    !tok.is_empty()
        && tok.len() <= 32
        && !tok.starts_with('-')
        && tok
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn is_clean_module_name(tok: &str) -> bool {
    !tok.is_empty()
        && tok.len() <= 48
        && !tok.starts_with('-')
        && tok
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '-')
}

fn render_skill_markdown(
    id: &str,
    name: &str,
    namespace: &str,
    steps: &[String],
    occurrences: usize,
    confidence: f64,
    sample_sources: &[String],
) -> String {
    let mut md = String::new();
    md.push_str("---\n");
    md.push_str(&format!("id: {id}\n"));
    md.push_str(&format!("name: \"{}\"\n", name.replace('"', "'")));
    md.push_str(&format!("namespace: {namespace}\n"));
    md.push_str(&format!("occurrences: {occurrences}\n"));
    md.push_str(&format!("confidence: {confidence:.2}\n"));
    md.push_str("generated_by: panyaforge-zero-llm-miner\n");
    md.push_str("---\n\n");
    md.push_str(&format!("# Workflow: {name}\n\n"));
    md.push_str("## Steps\n");
    for (idx, step) in steps.iter().enumerate() {
        md.push_str(&format!("{}. `{step}`\n", idx + 1));
    }
    if !sample_sources.is_empty() {
        md.push_str("\n## Sample Sources\n");
        for src in sample_sources {
            md.push_str(&format!("- {src}\n"));
        }
    }
    redact_clean(&md)
}

/// Extract `(error_text, fix_text)` pairs from redacted text supporting English and Thai cues.
fn extract_error_fix_pairs(text: &str) -> Vec<(String, String)> {
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let mut pairs: Vec<(String, String)> = Vec::new();
    let mut i = 0usize;

    while i < lines.len() && pairs.len() < MAX_STEPS_PER_SOURCE {
        let line = lines[i];
        let Some((err_start, err_end)) = find_error_cue(line) else {
            i += 1;
            continue;
        };

        // Case A: Both error cue and fix cue appear on the same line.
        if let Some((fix_start, fix_end)) = find_fix_cue(line) {
            if fix_start > err_start {
                let raw_err = clean_cue_payload(&line[err_end..fix_start]);
                let raw_fix = clean_cue_payload(&line[fix_end..]);
                if !raw_err.is_empty() && !raw_fix.is_empty() {
                    pairs.push((raw_err, raw_fix));
                }
                i += 1;
                continue;
            }
        }

        // Case B: Fix cue appears within the next MAX_ERROR_FIX_LINE_GAP lines.
        let raw_err = clean_cue_payload(&line[err_end..]);
        if raw_err.is_empty() {
            i += 1;
            continue;
        }

        let end_j = (i + 1 + MAX_ERROR_FIX_LINE_GAP).min(lines.len());
        let mut matched_j: Option<usize> = None;
        for (offset, candidate) in lines[(i + 1)..end_j].iter().enumerate() {
            let j = i + 1 + offset;
            if let Some((_, fix_end)) = find_fix_cue(candidate) {
                let raw_fix = clean_cue_payload(&candidate[fix_end..]);
                if !raw_fix.is_empty() {
                    pairs.push((raw_err.clone(), raw_fix));
                    matched_j = Some(j);
                    break;
                }
            }
            // Stop scanning forward if a brand-new unrelated error begins before a fix.
            if find_error_cue(candidate).is_some() {
                break;
            }
        }

        i = matched_j.map_or(i + 1, |j| j + 1);
    }

    pairs
}

fn find_error_cue(line: &str) -> Option<(usize, usize)> {
    find_earliest_cue(line, EN_ERROR_CUES, TH_ERROR_CUES)
}

fn find_fix_cue(line: &str) -> Option<(usize, usize)> {
    find_earliest_cue(line, EN_FIX_CUES, TH_FIX_CUES)
}

/// Finds the earliest matching English (ASCII case-insensitive) or Thai cue in `line`,
/// returning `(start_byte, end_byte)` valid for slicing `line`.
fn find_earliest_cue(
    line: &str,
    en_cues: &[&str],
    th_cues: &[&str],
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;

    // ASCII-only lowercasing preserves byte length 1:1 with `line`!
    let ascii_lower: String = line
        .chars()
        .map(|c| {
            if c.is_ascii_uppercase() {
                c.to_ascii_lowercase()
            } else {
                c
            }
        })
        .collect();

    for &cue in en_cues {
        if let Some(pos) = ascii_lower.find(cue) {
            let before_ok = pos == 0 || !line.as_bytes()[pos - 1].is_ascii_alphabetic();
            if before_ok {
                let span = (pos, pos + cue.len());
                if best.is_none_or(|b| span.0 < b.0) {
                    best = Some(span);
                }
            }
        }
    }

    for &cue in th_cues {
        if let Some(pos) = line.find(cue) {
            let span = (pos, pos + cue.len());
            if best.is_none_or(|b| span.0 < b.0) {
                best = Some(span);
            }
        }
    }

    best
}

fn clean_cue_payload(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_start_matches([':', '-', '>', '→', '—', '–', ';', ' '])
        .trim_end_matches(['-', '>', '→', '—', '–', ';', ',', ' ']);
    collapse_ws(trimmed)
}

fn normalize_error_signature_key(raw_err: &str) -> String {
    let redacted = redact_clean(raw_err);
    let no_uuid = uuid_re().replace_all(&redacted, "<uuid>");
    let no_hex = hex_addr_re().replace_all(&no_uuid, "<hex>");
    let no_lc = line_col_re().replace_all(&no_hex, ":<n>");
    let no_num = long_num_re().replace_all(&no_lc, "<num>");
    let collapsed = collapse_ws(&no_num);
    let lowered: String = collapsed
        .chars()
        .map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c })
        .collect();
    truncate_chars(&lowered, MAX_ERROR_SIG_CHARS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::blackboard::{post_blackboard, BlackboardKind, BlackboardPostRequest};
    use crate::brain::ingest::{chunks_file, documents_file};
    use crate::brain::memory::remember;
    use crate::brain::types::{
        BrainChunk, BrainDocument, EntityType, GraphEdge, GraphEntity, KnowledgeGraphSnapshot,
        RememberRequest,
    };
    use crate::bridge::flywheel::{log_retrieval_feedback, LogFeedbackRequest};
    use crate::graphrag::code_impact::{
        save_code_impact, CodeEdge, CodeImpactIndex, CodeLanguage, CodeSymbol,
    };
    use crate::graphrag::graph::save_graph;
    use std::fs;
    use tempfile::TempDir;

    fn test_paths() -> (TempDir, StorePaths) {
        let dir = TempDir::new().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().expect("ensure_dirs");
        (dir, paths)
    }

    fn write_chunks(paths: &StorePaths, chunks: &[BrainChunk]) {
        let mut body = String::new();
        for c in chunks {
            body.push_str(&serde_json::to_string(c).expect("serialize chunk"));
            body.push('\n');
        }
        fs::write(chunks_file(paths), body).expect("write chunks");
    }

    fn write_docs(paths: &StorePaths, docs: &[BrainDocument]) {
        let mut body = String::new();
        for d in docs {
            body.push_str(&serde_json::to_string(d).expect("serialize doc"));
            body.push('\n');
        }
        fs::write(documents_file(paths), body).expect("write docs");
    }

    fn make_chunk(id: &str, namespace: &str, title: &str, text: &str) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: format!("doc_{id}"),
            doc_title: title.to_string(),
            kind: BrainDocKind::Session,
            namespace: namespace.to_string(),
            source: title.to_string(),
            source_path: None,
            section: String::new(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: 32,
            char_start: 0,
            char_end: text.len(),
            tags: Vec::new(),
            created_at: "2026-03-01T00:00:00Z".to_string(),
            content_hash: id.to_string(),
        }
    }

    fn make_doc(id: &str, namespace: &str, kind: BrainDocKind, title: &str, content: &str) -> BrainDocument {
        BrainDocument {
            id: id.to_string(),
            title: title.to_string(),
            content: content.to_string(),
            kind,
            namespace: namespace.to_string(),
            source: title.to_string(),
            source_path: None,
            tags: Vec::new(),
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-03-01T00:00:00Z".to_string(),
            updated_at: "2026-03-01T00:00:00Z".to_string(),
            content_hash: id.to_string(),
            metadata: BTreeMap::new(),
        }
    }

    fn make_entity(id: &str, name: &str, ns: &str) -> GraphEntity {
        GraphEntity {
            id: id.to_string(),
            name: name.to_string(),
            canonical_key: format!("tool:{}", name.to_lowercase()),
            entity_type: EntityType::Tool,
            aliases: Vec::new(),
            description: String::new(),
            namespaces: vec![ns.to_string()],
            source_doc_ids: Vec::new(),
            source_chunk_ids: Vec::new(),
            mention_count: 1,
            degree: 1,
            pagerank: 0.1,
            community_id: None,
            first_seen: "2026-01-01T00:00:00Z".to_string(),
            last_seen: "2026-01-01T00:00:00Z".to_string(),
        }
    }

    #[test]
    fn mine_workflows_extracts_cli_chains_and_redacts_secrets() {
        let (_dir, paths) = test_paths();
        let fake_secret = concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz1234");
        write_chunks(
            &paths,
            &[
                make_chunk(
                    "c1",
                    "eng",
                    "session_1",
                    &format!(
                        "$ cargo clippy --all-targets -- -D warnings\n$ cargo test --lib\n$ git commit -m \"token {fake_secret}\""
                    ),
                ),
                make_chunk(
                    "c2",
                    "eng",
                    "session_2",
                    "$ cargo clippy && cargo test\n$ git commit -m \"clean\"",
                ),
            ],
        );
        post_blackboard(
            &paths,
            BlackboardPostRequest {
                scope: Some("eng".to_string()),
                agent: Some("claude".to_string()),
                kind: Some(BlackboardKind::Finding),
                title: "Release flow".to_string(),
                content: "Always run `cargo clippy` then `cargo test` then `git commit`.".to_string(),
                tags: Vec::new(),
                ttl_minutes: Some(60),
            },
        )
        .expect("post blackboard");

        let report =
            mine_recurring_workflows_scoped(&paths, Some("eng"), 2, 10, None).expect("mine");
        assert_eq!(report.scanned_chunks, 2);
        assert_eq!(report.scanned_blackboard, 1);

        let wf = report
            .workflows
            .iter()
            .find(|w| w.steps == vec!["cargo clippy", "cargo test", "git commit"])
            .expect("expected 3-step rust workflow");
        assert!(wf.id.starts_with("wf_"));
        assert_eq!(wf.id.len(), 3 + ID_HEX_CHARS);
        assert_eq!(wf.occurrences, 3);
        let expected_conf = 3.0 / 5.0;
        assert!((wf.confidence - expected_conf).abs() < 1e-9);
        assert!(wf.suggested_skill_markdown.contains("## Steps"));
        assert!(wf.suggested_skill_markdown.contains("cargo clippy"));
        assert!(!wf.suggested_skill_markdown.contains(fake_secret));
    }

    #[test]
    fn mine_workflows_detects_bilingual_error_fix_patterns() {
        let (_dir, paths) = test_paths();
        let fake_secret = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz1234567890");
        write_chunks(
            &paths,
            &[
                make_chunk(
                    "e1",
                    "ops",
                    "log_en_1",
                    &format!(
                        "error: sqlite database is locked at db.rs:42:10\nfixed by: enabling WAL mode with busy_timeout {fake_secret}"
                    ),
                ),
                make_chunk(
                    "e2",
                    "ops",
                    "log_en_2",
                    "error: sqlite database is locked at db.rs:99:4\nfixed by: enabling WAL mode with busy_timeout",
                ),
                make_chunk(
                    "t1",
                    "ops",
                    "log_th_1",
                    "ข้อผิดพลาด: พอร์ต 8080 ถูกใช้งานอยู่แล้ว -> แก้โดย: เปลี่ยนไปใช้พอร์ต 8081",
                ),
                make_chunk(
                    "t2",
                    "ops",
                    "log_th_2",
                    "ข้อผิดพลาด: พอร์ต 9090 ถูกใช้งานอยู่แล้ว\nแก้โดย: เปลี่ยนไปใช้พอร์ต 8081",
                ),
            ],
        );

        let report =
            mine_recurring_workflows_scoped(&paths, Some("ops"), 2, 10, None).expect("mine");
        assert!(
            report.error_fix_patterns.len() >= 2,
            "expected both EN and TH recurring error-fix patterns, got {:?}",
            report.error_fix_patterns
        );

        let en_pat = report
            .error_fix_patterns
            .iter()
            .find(|p| p.error_signature.to_lowercase().contains("sqlite database is locked"))
            .expect("missing EN error-fix pattern");
        assert!(en_pat.id.starts_with("ef_"));
        assert_eq!(en_pat.occurrences, 2);
        assert!(!en_pat.fix_summary.contains(fake_secret));

        let th_pat = report
            .error_fix_patterns
            .iter()
            .find(|p| p.error_signature.contains("ถูกใช้งานอยู่แล้ว"))
            .expect("missing TH error-fix pattern");
        assert_eq!(th_pat.occurrences, 2);
        assert!(th_pat.fix_summary.contains("8081"));
    }

    #[test]
    fn mine_workflows_enforces_fail_closed_scope_isolation() {
        let (_dir, paths) = test_paths();
        write_chunks(
            &paths,
            &[
                make_chunk("a1", "alpha", "a1", "$ pytest\n$ ruff check"),
                make_chunk("a2", "alpha", "a2", "$ pytest\n$ ruff check"),
                make_chunk("b1", "secret_beta", "b1", "$ docker build .\n$ docker compose up"),
                make_chunk("b2", "secret_beta", "b2", "$ docker build .\n$ docker compose up"),
            ],
        );

        let allowed = vec!["alpha".to_string()];
        let report = mine_recurring_workflows_scoped(&paths, None, 2, 10, Some(&allowed))
            .expect("scoped mine");
        assert_eq!(report.scanned_chunks, 2);
        assert!(report.workflows.iter().all(|w| w.namespace == "alpha"));
        assert!(!report.workflows.iter().any(|w| w.steps.iter().any(|s| s.contains("docker"))));

        // Out-of-scope namespace must fail closed.
        assert!(mine_recurring_workflows_scoped(
            &paths,
            Some("secret_beta"),
            2,
            10,
            Some(&allowed)
        )
        .is_err());

        // Empty allowlist must fail closed.
        let empty: Vec<String> = Vec::new();
        assert!(mine_recurring_workflows_scoped(&paths, None, 2, 10, Some(&empty)).is_err());
    }

    #[test]
    fn mine_workflows_supports_arrow_and_numbered_chains_without_code_false_positives() {
        let (_dir, paths) = test_paths();
        write_chunks(
            &paths,
            &[
                make_chunk(
                    "n1",
                    "dev",
                    "runbook_1",
                    "Flow: panyaforge brain ingest -> panyaforge doctor -> git status\npub fn parse(x: &str) -> Result<String> { Ok(x.to_string()) }",
                ),
                make_chunk(
                    "n2",
                    "dev",
                    "runbook_2",
                    "1. Run `panyaforge brain ingest ./docs`\n2. Run `panyaforge doctor`\n3. Run `git status`",
                ),
            ],
        );

        let report =
            mine_recurring_workflows_scoped(&paths, Some("dev"), 2, 10, None).expect("mine");
        let wf = report
            .workflows
            .iter()
            .find(|w| {
                w.steps == vec!["panyaforge brain ingest", "panyaforge doctor", "git status"]
            })
            .expect("expected normalized arrow+numbered workflow");
        assert_eq!(wf.occurrences, 2);
        assert!(
            !report
                .workflows
                .iter()
                .any(|w| w.steps.iter().any(|s| s.contains("pub fn")))
        );
    }

    #[test]
    fn detect_knowledge_gaps_clusters_retrieval_misses_and_enforces_scopes() {
        let (_dir, paths) = test_paths();
        for (q, kind, ns) in [
            ("How do we configure Redis eviction policy?", FeedbackKind::LowConfidenceMiss, "alpha"),
            ("Redis eviction TTL settings not found", FeedbackKind::WrongCitation, "alpha"),
            ("Kubernetes ingress TLS renewal steps", FeedbackKind::UserCorrection, "alpha"),
            ("Redis eviction worked great", FeedbackKind::PositiveSignal, "alpha"),
            ("Secret beta billing credentials", FeedbackKind::LowConfidenceMiss, "beta"),
        ] {
            log_retrieval_feedback(
                &paths,
                LogFeedbackRequest {
                    kind,
                    query: q.to_string(),
                    namespace: Some(ns.to_string()),
                    expected_answer: None,
                    correct_chunk_ids: Vec::new(),
                    wrong_chunk_ids: Vec::new(),
                    bad_answer: None,
                    top_score: Some(0.1),
                    agent_id: Some("tester".to_string()),
                    note: None,
                },
            )
            .expect("log feedback");
        }

        let allowed = vec!["alpha".to_string()];
        let report = detect_knowledge_gaps_scoped(&paths, None, 20, Some(&allowed))
            .expect("scoped gaps");
        assert_eq!(report.total_gaps, 2);
        assert_eq!(report.high_severity_count, 1);

        let top = &report.gaps[0];
        assert_eq!(top.category, GapCategory::RetrievalMissCluster);
        assert_eq!(top.severity, "high");
        assert_eq!(top.evidence_count, 2);
        assert!(top.topic.contains("redis") || top.topic.contains("eviction"));
        assert!(report.gaps.iter().all(|g| g.namespace == "alpha"));

        // Out-of-scope request must fail closed.
        assert!(detect_knowledge_gaps_scoped(&paths, Some("beta"), 10, Some(&allowed)).is_err());
    }

    #[test]
    fn detect_knowledge_gaps_flags_hotspots_and_orphans_only_for_master() {
        let (_dir, paths) = test_paths();

        // Document `auth.rs` via Markdown doc and `ledger.rs` via active Decision memory;
        // leave `billing.rs` completely undocumented.
        write_docs(
            &paths,
            &[make_doc(
                "d1",
                "default",
                BrainDocKind::Markdown,
                "Auth Architecture",
                "Token validation lives in auth.rs and enforces strict scopes.",
            )],
        );
        remember(
            &paths,
            RememberRequest {
                content: "All accounting writes flow through ledger.rs invariants.".to_string(),
                title: Some("Ledger ADR".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("default".to_string()),
                ..RememberRequest::default()
            },
        )
        .expect("remember decision");

        let index = CodeImpactIndex {
            version: 1,
            built_at: "2026-03-01T00:00:00Z".to_string(),
            root_dir: Some("/repo".to_string()),
            files_indexed: vec![
                "src/core/billing.rs".to_string(),
                "src/core/auth.rs".to_string(),
                "src/core/ledger.rs".to_string(),
                "src/api/a.rs".to_string(),
                "src/api/b.rs".to_string(),
                "src/api/c.rs".to_string(),
            ],
            symbols: vec![
                CodeSymbol {
                    id: "s1".to_string(),
                    name: "orphan_alpha_helper".to_string(),
                    kind: "fn".to_string(),
                    file_path: "src/core/billing.rs".to_string(),
                    line: 10,
                    language: CodeLanguage::Rust,
                    exported: true,
                },
                CodeSymbol {
                    id: "s2".to_string(),
                    name: "orphan_beta_helper".to_string(),
                    kind: "fn".to_string(),
                    file_path: "src/core/billing.rs".to_string(),
                    line: 20,
                    language: CodeLanguage::Rust,
                    exported: true,
                },
                CodeSymbol {
                    id: "s3".to_string(),
                    name: "orphan_gamma_helper".to_string(),
                    kind: "fn".to_string(),
                    file_path: "src/core/billing.rs".to_string(),
                    line: 30,
                    language: CodeLanguage::Rust,
                    exported: true,
                },
            ],
            edges: vec![
                CodeEdge {
                    from_file: "src/api/a.rs".to_string(),
                    to_file: "src/core/billing.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "billing".to_string(),
                },
                CodeEdge {
                    from_file: "src/api/b.rs".to_string(),
                    to_file: "src/core/billing.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "billing".to_string(),
                },
                CodeEdge {
                    from_file: "src/api/c.rs".to_string(),
                    to_file: "src/core/billing.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "billing".to_string(),
                },
                CodeEdge {
                    from_file: "src/api/a.rs".to_string(),
                    to_file: "src/core/auth.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "auth".to_string(),
                },
                CodeEdge {
                    from_file: "src/api/b.rs".to_string(),
                    to_file: "src/core/auth.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "auth".to_string(),
                },
                CodeEdge {
                    from_file: "src/api/a.rs".to_string(),
                    to_file: "src/core/ledger.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "ledger".to_string(),
                },
                CodeEdge {
                    from_file: "src/api/b.rs".to_string(),
                    to_file: "src/core/ledger.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "ledger".to_string(),
                },
            ],
            routes: Vec::new(),
            mcp_tools: Vec::new(),
        };
        save_code_impact(&paths, &index).expect("save code impact");

        // Master/unscoped sees undocumented `billing.rs` and orphan symbols, NOT `auth.rs` or `ledger.rs`.
        let master = detect_knowledge_gaps_scoped(&paths, None, 20, None).expect("master gaps");
        assert!(master.gaps.iter().any(|g| {
            g.category == GapCategory::UndocumentedCodeHotspot && g.topic.contains("billing.rs")
        }));
        assert!(!master.gaps.iter().any(|g| {
            g.category == GapCategory::UndocumentedCodeHotspot
                && (g.topic.contains("auth.rs") || g.topic.contains("ledger.rs"))
        }));
        assert!(master
            .gaps
            .iter()
            .any(|g| g.category == GapCategory::OrphanCodeSurface && g.severity == "low"));

        // Scoped guest MUST NEVER receive host repo hotspots or orphan surfaces!
        let guest_scopes = vec!["default".to_string()];
        let guest = detect_knowledge_gaps_scoped(&paths, None, 20, Some(&guest_scopes))
            .expect("guest gaps");
        assert!(!guest.gaps.iter().any(|g| {
            matches!(
                g.category,
                GapCategory::UndocumentedCodeHotspot | GapCategory::OrphanCodeSurface
            )
        }));
    }

    #[test]
    fn detect_knowledge_gaps_flags_disputed_and_stale_bitemporal_beliefs() {
        let (_dir, paths) = test_paths();
        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-03-01T00:00:00Z".to_string(),
            entities: vec![
                make_entity("svc_a", "SearchAPI", "core"),
                make_entity("db_pg", "Postgres", "core"),
                make_entity("db_sqlite", "SQLite", "core"),
                make_entity("svc_b", "LegacyWorker", "core"),
                make_entity("q_rabbit", "RabbitMQ", "core"),
                make_entity("svc_c", "ModernService", "core"),
                make_entity("q_old", "OldQueue", "core"),
                make_entity("q_new", "NATS", "core"),
            ],
            edges: vec![
                // Disputed pair (simultaneous conflicting migration -> severity "high")
                GraphEdge {
                    id: "ed_1".to_string(),
                    source_id: "svc_a".to_string(),
                    target_id: "db_pg".to_string(),
                    relation: "USES".to_string(),
                    weight: 1.0,
                    evidence: vec!["SearchAPI uses Postgres".to_string()],
                    source_chunk_ids: Vec::new(),
                    first_seen: "2026-02-10T10:00:00Z".to_string(),
                    last_seen: "2026-02-10T10:00:00Z".to_string(),
                },
                GraphEdge {
                    id: "ed_2".to_string(),
                    source_id: "svc_a".to_string(),
                    target_id: "db_sqlite".to_string(),
                    relation: "MIGRATED_TO".to_string(),
                    weight: 1.0,
                    evidence: vec!["SearchAPI migrated from Postgres to SQLite".to_string()],
                    source_chunk_ids: Vec::new(),
                    first_seen: "2026-02-10T11:00:00Z".to_string(),
                    last_seen: "2026-02-10T11:00:00Z".to_string(),
                },
                // Superseded/deprecated without fresh active replacement -> severity "medium"
                GraphEdge {
                    id: "ed_3".to_string(),
                    source_id: "svc_b".to_string(),
                    target_id: "q_rabbit".to_string(),
                    relation: "USES".to_string(),
                    weight: 1.0,
                    evidence: vec!["LegacyWorker uses RabbitMQ".to_string()],
                    source_chunk_ids: Vec::new(),
                    first_seen: "2026-01-01T00:00:00Z".to_string(),
                    last_seen: "2026-01-01T00:00:00Z".to_string(),
                },
                GraphEdge {
                    id: "ed_4".to_string(),
                    source_id: "svc_b".to_string(),
                    target_id: "q_rabbit".to_string(),
                    relation: "DEPRECATED".to_string(),
                    weight: 1.0,
                    evidence: vec!["LegacyWorker deprecated RabbitMQ".to_string()],
                    source_chunk_ids: Vec::new(),
                    first_seen: "2026-02-01T00:00:00Z".to_string(),
                    last_seen: "2026-02-01T00:00:00Z".to_string(),
                },
                // Cleanly migrated service WITH active replacement -> should NOT be flagged!
                GraphEdge {
                    id: "ed_5".to_string(),
                    source_id: "svc_c".to_string(),
                    target_id: "q_old".to_string(),
                    relation: "USES".to_string(),
                    weight: 1.0,
                    evidence: vec!["ModernService uses OldQueue".to_string()],
                    source_chunk_ids: Vec::new(),
                    first_seen: "2026-01-01T00:00:00Z".to_string(),
                    last_seen: "2026-01-01T00:00:00Z".to_string(),
                },
                GraphEdge {
                    id: "ed_6".to_string(),
                    source_id: "svc_c".to_string(),
                    target_id: "q_new".to_string(),
                    relation: "MIGRATED_TO".to_string(),
                    weight: 1.0,
                    evidence: vec!["ModernService migrated from OldQueue to NATS".to_string()],
                    source_chunk_ids: Vec::new(),
                    first_seen: "2026-02-15T00:00:00Z".to_string(),
                    last_seen: "2026-02-15T00:00:00Z".to_string(),
                },
            ],
            claims: Vec::new(),
            communities: Vec::new(),
        };
        save_graph(&paths, &snapshot).expect("save graph");

        let report = detect_knowledge_gaps_scoped(&paths, None, 20, None).expect("graph gaps");
        assert_eq!(report.total_gaps, 2);
        assert_eq!(report.high_severity_count, 1);

        // High severity disputed belief must sort before medium severity stale belief.
        assert_eq!(report.gaps[0].category, GapCategory::DisputedOrStaleBelief);
        assert_eq!(report.gaps[0].severity, "high");
        assert!(report.gaps[0].topic.contains("SearchAPI"));

        assert_eq!(report.gaps[1].category, GapCategory::DisputedOrStaleBelief);
        assert_eq!(report.gaps[1].severity, "medium");
        assert!(report.gaps[1].topic.contains("LegacyWorker"));

        assert!(!report.gaps.iter().any(|g| g.topic.contains("ModernService")));
    }

    #[test]
    fn test_workflow_miner_handles_100kb_session_log_cleanly_and_bounded() {
        use std::fmt::Write as _;

        let (_dir, paths) = test_paths();
        let mut transcript = String::with_capacity(112 * 1024);
        let mut idx = 0usize;
        while transcript.len() < 105 * 1024 {
            let _ = writeln!(
                transcript,
                "[session #{idx:04}] กำลังตรวจสอบ build และรันชุดทดสอบ\n\
                 $ cargo clippy --all-targets -- -D warnings\n\
                 $ cargo test --lib\n\
                 $ git commit -m \"checkpoint {idx:04}\"\n\
                 error: transient lock timeout at worker.rs:{idx}:1 -> fixed by: retry with backoff"
            );
            idx += 1;
        }
        assert!(transcript.len() >= 100 * 1024);

        let extracted = extract_normalized_steps(&transcript);
        assert_eq!(extracted.len(), MAX_STEPS_PER_SOURCE);

        write_chunks(
            &paths,
            &[make_chunk(
                "huge_100kb",
                "eng",
                "huge_session.log",
                &transcript,
            )],
        );

        let report = mine_recurring_workflows_scoped(&paths, Some("eng"), 2, 10, None)
            .expect("mine 100kb session log");
        assert_eq!(report.scanned_chunks, 1);
        assert!(!report.workflows.is_empty());
        assert!(report.workflows.len() <= 10);

        let wf = report
            .workflows
            .iter()
            .find(|w| w.steps == vec!["cargo clippy", "cargo test", "git commit"])
            .expect("expected recurring 3-step workflow from 100kb log");
        assert_eq!(wf.occurrences, MAX_STEPS_PER_SOURCE / 3);
        assert!(wf.occurrences >= 2 && wf.occurrences < idx);

        let ef = report
            .error_fix_patterns
            .iter()
            .find(|p| p.error_signature.contains("transient lock timeout"))
            .expect("expected bounded recurring error-fix pattern from 100kb log");
        assert_eq!(ef.occurrences, MAX_STEPS_PER_SOURCE);
    }
}
