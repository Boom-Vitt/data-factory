//! Evolving Concept, New Idea & Algorithm Lineage Graph and Dead-End Prevention Guard.
//!
//! Tracks the lifecycle of research hypotheses, architectural experiments, and
//! algorithms (`Hypothesis | Exploring | Benchmarked | Proven | Falsified | Evolved`)
//! connected by typed concept edges (`Refines`, `Falsifies`, `AnalogousTo`,
//! `BenchmarkedAgainst`), and automatically surfaces `Falsified` dead-ends with
//! their exact `falsified_reason` whenever an agent queries or plans around a
//! matching concept — 100% Pure Rust, zero LLM calls, fail-closed scoped, and
//! zero disk writes on read.

use crate::brain::memory::load_all_memories;
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::{
    ConceptEdgeKind, FalsifiedIdeaWarning, IdeaStatus, MemoryItem, MemoryKind,
};
use crate::config::{truncate_chars, StorePaths};
use crate::rag::tokenizer::{is_stopword, tokenize};
use crate::redact::redact_secrets;
use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

const TITLE_MAX_CHARS: usize = 120;
const REASON_MAX_CHARS: usize = 320;
const DEFAULT_DEAD_END_TOP_K: usize = 5;
const MAX_DEAD_END_TOP_K: usize = 25;

/// A concept, idea, or algorithm node inside the typed concept-lineage graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConceptLineageNode {
    pub id: String,
    pub title: String,
    pub namespace: String,
    pub kind: MemoryKind,
    pub idea_status: IdeaStatus,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub derived_from: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub falsified_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub benchmark_delta: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    pub created_at: String,
    pub updated_at: String,
}

/// Directed typed edge connecting two concepts/ideas in the lineage graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConceptLineageEdge {
    pub source_id: String,
    pub target_id: String,
    pub kind: ConceptEdgeKind,
    pub relation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Scoped snapshot of evolving concepts, algorithms, and typed lineage edges.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ConceptLineageGraph {
    pub nodes: Vec<ConceptLineageNode>,
    pub edges: Vec<ConceptLineageEdge>,
    pub status_counts: BTreeMap<String, usize>,
    pub falsified_count: usize,
    pub proven_count: usize,
    pub evolved_count: usize,
}

fn scope_allows_namespace(effective_scopes: Option<&[String]>, namespace: &str) -> bool {
    let Some(scopes) = effective_scopes else {
        return true;
    };
    let ns = namespace.trim();
    if ns.is_empty() {
        return false;
    }
    let ns_lower = ns.to_ascii_lowercase();
    scopes.iter().any(|raw| {
        let scope = raw.trim();
        if scope.is_empty() {
            return false;
        }
        if scope == "*" {
            return true;
        }
        let scope_lower = scope.to_ascii_lowercase();
        ns_lower
            .strip_prefix(&scope_lower)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(':') || rest.starts_with('/'))
    })
}

fn is_expired(item: &MemoryItem, now: DateTime<Utc>) -> bool {
    item.expires_at
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|raw| DateTime::parse_from_rfc3339(raw).ok())
        .is_some_and(|dt| dt.with_timezone(&Utc) <= now)
}

fn clean_redacted(raw: &str) -> String {
    let (redacted, _) = redact_secrets(raw);
    redacted
        .chars()
        .map(|c| if matches!(c, '\n' | '\r' | '\t') { ' ' } else { c })
        .filter(|&c| !c.is_control() && c != '\0')
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn effective_idea_status(item: &MemoryItem) -> Option<IdeaStatus> {
    if let Some(status) = item.idea_status {
        return Some(status);
    }
    if item
        .falsified_reason
        .as_deref()
        .is_some_and(|r| !r.trim().is_empty())
    {
        return Some(IdeaStatus::Falsified);
    }
    if item
        .benchmark_delta
        .as_deref()
        .is_some_and(|b| !b.trim().is_empty())
    {
        return Some(IdeaStatus::Benchmarked);
    }
    if !item.derived_from.is_empty() || !item.concept_edges.is_empty() {
        return Some(IdeaStatus::Hypothesis);
    }
    None
}

fn is_thai_char(c: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&c)
}

fn char_trigrams(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 3 {
        return if chars.is_empty() {
            Vec::new()
        } else {
            vec![text.to_string()]
        };
    }
    chars
        .windows(3)
        .map(|w| w.iter().collect::<String>())
        .collect()
}

fn extract_bilingual_terms(text: &str) -> HashSet<String> {
    let mut terms = HashSet::new();
    for tok in tokenize(text) {
        let char_count = tok.chars().count();
        if tok.is_ascii() {
            if char_count >= 2 && !is_stopword(&tok) {
                terms.insert(tok);
            }
        } else if char_count >= 2 {
            if tok.chars().any(is_thai_char) && char_count >= 3 {
                for tri in char_trigrams(&tok) {
                    terms.insert(tri);
                }
            }
            terms.insert(tok);
        }
    }
    terms
}

/// Builds the typed Concept / Idea / Algorithm Lineage Graph strictly within
/// `namespace` and fail-closed `allowed_scopes` (zero disk writes).
pub fn build_concept_lineage_graph_scoped(
    paths: &StorePaths,
    namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<ConceptLineageGraph> {
    let effective_scopes = narrow_scopes(namespace, allowed_scopes)?;
    let all_items = load_all_memories(paths)?;
    let now = Utc::now();

    let mut nodes: Vec<ConceptLineageNode> = Vec::new();
    let mut edges: Vec<ConceptLineageEdge> = Vec::new();
    let mut seen_edges: HashSet<(String, String, ConceptEdgeKind)> = HashSet::new();
    let mut status_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut falsified_count = 0usize;
    let mut proven_count = 0usize;
    let mut evolved_count = 0usize;

    let mut scoped_items: Vec<&MemoryItem> = all_items
        .iter()
        .filter(|item| {
            !is_expired(item, now) && scope_allows_namespace(effective_scopes.as_deref(), &item.namespace)
        })
        .collect();
    scoped_items.sort_by(|a, b| a.id.cmp(&b.id));

    for item in scoped_items {
        let Some(status) = effective_idea_status(item) else {
            continue;
        };

        *status_counts
            .entry(status.as_str().to_string())
            .or_insert(0) += 1;
        match status {
            IdeaStatus::Falsified => falsified_count += 1,
            IdeaStatus::Proven => proven_count += 1,
            IdeaStatus::Evolved => evolved_count += 1,
            _ => {}
        }

        let title = {
            let clean = clean_redacted(&item.title);
            if clean.is_empty() {
                truncate_chars(&clean_redacted(&item.content), TITLE_MAX_CHARS)
            } else {
                truncate_chars(&clean, TITLE_MAX_CHARS)
            }
        };

        let derived_from: Vec<String> = item
            .derived_from
            .iter()
            .map(|id| clean_redacted(id))
            .filter(|id| !id.is_empty())
            .collect();
        let falsified_reason = item
            .falsified_reason
            .as_deref()
            .map(clean_redacted)
            .filter(|s| !s.is_empty())
            .map(|s| truncate_chars(&s, REASON_MAX_CHARS));
        let benchmark_delta = item
            .benchmark_delta
            .as_deref()
            .map(clean_redacted)
            .filter(|s| !s.is_empty())
            .map(|s| truncate_chars(&s, REASON_MAX_CHARS));

        // Explicit typed concept edges first.
        for edge in &item.concept_edges {
            let target = clean_redacted(&edge.target_id);
            if target.is_empty() || target == item.id {
                continue;
            }
            if seen_edges.insert((item.id.clone(), target.clone(), edge.kind)) {
                edges.push(ConceptLineageEdge {
                    source_id: item.id.clone(),
                    target_id: target,
                    kind: edge.kind,
                    relation: edge.kind.relation_label().to_string(),
                    note: edge
                        .note
                        .as_deref()
                        .map(clean_redacted)
                        .filter(|s| !s.is_empty()),
                });
            }
        }

        // Implicit `derived_from` -> `Refines` edges.
        for parent_id in &derived_from {
            if parent_id == &item.id {
                continue;
            }
            if seen_edges.insert((item.id.clone(), parent_id.clone(), ConceptEdgeKind::Refines)) {
                edges.push(ConceptLineageEdge {
                    source_id: item.id.clone(),
                    target_id: parent_id.clone(),
                    kind: ConceptEdgeKind::Refines,
                    relation: ConceptEdgeKind::Refines.relation_label().to_string(),
                    note: Some("derived_from".to_string()),
                });
            }
        }

        nodes.push(ConceptLineageNode {
            id: item.id.clone(),
            title,
            namespace: clean_redacted(&item.namespace),
            kind: item.kind,
            idea_status: status,
            derived_from,
            falsified_reason,
            benchmark_delta,
            tags: item.tags.iter().map(|t| clean_redacted(t)).collect(),
            created_at: item.created_at.clone(),
            updated_at: item.updated_at.clone(),
        });
    }

    edges.sort_by(|a, b| {
        a.source_id
            .cmp(&b.source_id)
            .then_with(|| a.target_id.cmp(&b.target_id))
            .then_with(|| a.kind.cmp(&b.kind))
    });

    Ok(ConceptLineageGraph {
        nodes,
        edges,
        status_counts,
        falsified_count,
        proven_count,
        evolved_count,
    })
}

/// Dead-End Prevention Guard: surfaces matching `Falsified` ideas/algorithms
/// together with their exact `falsified_reason` (and any `Evolved` successors)
/// strictly within `namespace` and fail-closed `allowed_scopes` (zero disk writes).
pub fn find_falsified_dead_ends_scoped(
    paths: &StorePaths,
    query: &str,
    namespace: Option<&str>,
    top_k: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<FalsifiedIdeaWarning>> {
    let effective_scopes = narrow_scopes(namespace, allowed_scopes)?;
    let limit = if top_k == 0 {
        DEFAULT_DEAD_END_TOP_K
    } else {
        top_k.min(MAX_DEAD_END_TOP_K)
    };

    let all_items = load_all_memories(paths)?;
    if all_items.is_empty() {
        return Ok(Vec::new());
    }

    let now = Utc::now();
    let scoped_items: Vec<&MemoryItem> = all_items
        .iter()
        .filter(|item| {
            !is_expired(item, now)
                && scope_allows_namespace(effective_scopes.as_deref(), &item.namespace)
        })
        .collect();

    // Map ancestor_id -> evolved/refining successor IDs within the same allowed scopes.
    let mut evolved_successors: HashMap<&str, BTreeSet<String>> = HashMap::new();
    for item in &scoped_items {
        let is_successor_status = matches!(
            item.idea_status,
            Some(IdeaStatus::Evolved | IdeaStatus::Proven | IdeaStatus::Benchmarked)
        );
        for parent in &item.derived_from {
            let p = parent.trim();
            if !p.is_empty() && (is_successor_status || item.idea_status != Some(IdeaStatus::Falsified)) {
                evolved_successors
                    .entry(p)
                    .or_default()
                    .insert(item.id.clone());
            }
        }
        if let Some(sup) = item.supersedes.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if item.idea_status != Some(IdeaStatus::Falsified) {
                evolved_successors
                    .entry(sup)
                    .or_default()
                    .insert(item.id.clone());
            }
        }
        for edge in &item.concept_edges {
            if edge.kind == ConceptEdgeKind::Refines && item.idea_status != Some(IdeaStatus::Falsified)
            {
                let target = edge.target_id.trim();
                if !target.is_empty() {
                    evolved_successors
                        .entry(target)
                        .or_default()
                        .insert(item.id.clone());
                }
            }
        }
    }

    let clean_query = query.trim();
    let query_lower = clean_query.to_lowercase();
    let query_terms = extract_bilingual_terms(clean_query);
    let has_query = !clean_query.is_empty();

    let mut warnings: Vec<FalsifiedIdeaWarning> = Vec::new();

    for item in &scoped_items {
        let is_falsified = item.idea_status == Some(IdeaStatus::Falsified)
            || item
                .falsified_reason
                .as_deref()
                .is_some_and(|r| !r.trim().is_empty());
        if !is_falsified {
            continue;
        }

        let title = {
            let clean = clean_redacted(&item.title);
            if clean.is_empty() {
                truncate_chars(&clean_redacted(&item.content), TITLE_MAX_CHARS)
            } else {
                truncate_chars(&clean, TITLE_MAX_CHARS)
            }
        };

        let falsified_reason = item
            .falsified_reason
            .as_deref()
            .map(clean_redacted)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| truncate_chars(&clean_redacted(&item.content), REASON_MAX_CHARS));
        let falsified_reason = truncate_chars(&falsified_reason, REASON_MAX_CHARS);

        let searchable = format!(
            "{} {} {} {}",
            item.title,
            item.content,
            item.tags.join(" "),
            falsified_reason
        );
        let searchable_lower = searchable.to_lowercase();
        let doc_terms = extract_bilingual_terms(&searchable);

        let (relevance_score, matched_terms) = if !has_query {
            (1.0, Vec::new())
        } else {
            let mut matched: BTreeSet<String> = BTreeSet::new();
            for term in &query_terms {
                if doc_terms.contains(term)
                    || (!term.is_ascii() && searchable_lower.contains(term.as_str()))
                {
                    matched.insert(term.clone());
                }
            }
            let phrase_hit =
                !query_lower.is_empty() && query_lower.chars().count() >= 3 && searchable_lower.contains(&query_lower);
            if matched.is_empty() && !phrase_hit {
                continue;
            }
            let overlap = if query_terms.is_empty() {
                if phrase_hit { 1.0 } else { 0.0 }
            } else {
                matched.len() as f64 / query_terms.len() as f64
            };
            let title_lower = title.to_lowercase();
            let title_boost = query_terms
                .iter()
                .filter(|t| title_lower.contains(t.as_str()))
                .count() as f64
                * 0.15;
            let score = ((overlap + if phrase_hit { 0.35 } else { 0.0 } + title_boost).clamp(0.0, 1.0)
                * 10_000.0)
                .round()
                / 10_000.0;
            (score, matched.into_iter().take(8).collect())
        };

        let benchmark_delta = item
            .benchmark_delta
            .as_deref()
            .map(clean_redacted)
            .filter(|s| !s.is_empty())
            .map(|s| truncate_chars(&s, REASON_MAX_CHARS));
        let derived_from: Vec<String> = item
            .derived_from
            .iter()
            .map(|id| clean_redacted(id))
            .filter(|id| !id.is_empty())
            .collect();
        let evolved_into: Vec<String> = evolved_successors
            .get(item.id.as_str())
            .map(|set| set.iter().cloned().collect())
            .unwrap_or_default();

        let evolved_suffix_en = if evolved_into.is_empty() {
            String::new()
        } else {
            format!(" | Evolved successor(s): {}", evolved_into.join(", "))
        };
        let evolved_suffix_th = if evolved_into.is_empty() {
            String::new()
        } else {
            format!(" | แนวทางที่พัฒนาต่อยอดแล้ว: {}", evolved_into.join(", "))
        };

        let warning_en = format!(
            "[DEAD-END FALSIFIED] {title} ({}): {falsified_reason}{evolved_suffix_en}",
            item.id
        );
        let warning_th = format!(
            "[เตือนทางตันที่พิสูจน์แล้วว่าผิด] {title} ({}): {falsified_reason}{evolved_suffix_th}",
            item.id
        );

        warnings.push(FalsifiedIdeaWarning {
            memory_id: item.id.clone(),
            title,
            namespace: clean_redacted(&item.namespace),
            idea_status: IdeaStatus::Falsified,
            falsified_reason,
            benchmark_delta,
            derived_from,
            evolved_into,
            relevance_score,
            matched_terms,
            warning_en,
            warning_th,
        });
    }

    warnings.sort_by(|a, b| {
        b.relevance_score
            .total_cmp(&a.relevance_score)
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    warnings.truncate(limit);
    Ok(warnings)
}

/// Formats dead-end prevention warnings into a concise deterministic block suitable
/// for Stratum 2 injection or prompt advisories.
pub fn format_dead_end_warnings_block(warnings: &[FalsifiedIdeaWarning]) -> String {
    if warnings.is_empty() {
        return String::new();
    }
    let mut lines = Vec::with_capacity(warnings.len() + 1);
    lines.push("### Dead-End Prevention Guard (Falsified Ideas)".to_string());
    for w in warnings {
        lines.push(format!("- {}", w.warning_en));
    }
    lines.join("\n")
}
