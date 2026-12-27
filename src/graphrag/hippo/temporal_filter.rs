//! Bi-temporal point-in-time (`as_of`) filtering and time-travel belief restoration
//! inside PanyaForge's Neuro-Hippocampal Bipartite Dual-Graph.
//!
//! Rewinds a [`HippoDualGraph`] to a historical cutoff timestamp by filtering out
//! future passages, triples, containment edges, phrases, and synonym links while
//! restoring passages and triples that were only superseded *after* the cutoff back
//! to `active` (`is_superseded = false`).

use anyhow::{anyhow, bail};
use chrono::{DateTime, NaiveDate, Utc};
use std::collections::{BTreeSet, HashMap, HashSet};

use super::types::{
    HippoContainmentEdge, HippoDualGraph, HippoDualGraphStats, HippoPassageNode, HippoPhraseNode,
    HippoSynonymEdge, HippoTriple,
};

fn days_in_month(year: i32, month: u32) -> Option<u32> {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        4 | 6 | 9 | 11 => Some(30),
        2 => {
            let is_leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
            Some(if is_leap { 29 } else { 28 })
        }
        _ => None,
    }
}

/// Parses an `as_of` upper-bound timestamp into UTC.
///
/// Supported formats:
/// - Full RFC3339 (e.g. `"2026-06-15T12:00:00Z"` or with offset)
/// - Calendar date `YYYY-MM-DD` (inclusive end-of-day `23:59:59.999999999Z`)
/// - Year-month `YYYY-MM` (inclusive last day of month `23:59:59.999999999Z`)
///
/// Rejects empty strings, control characters, and malformed calendar values.
pub fn parse_as_of_timestamp(raw: &str) -> anyhow::Result<DateTime<Utc>> {
    if raw.chars().any(char::is_control) {
        bail!("invalid as_of timestamp: contains control characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("invalid as_of timestamp: empty string");
    }

    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Ok(dt.with_timezone(&Utc));
    }

    if trimmed.is_ascii() {
        let bytes = trimmed.as_bytes();

        // YYYY-MM-DD -> end-of-day 23:59:59.999999999Z (inclusive).
        if bytes.len() == 10
            && bytes[4] == b'-'
            && bytes[7] == b'-'
            && bytes[0..4].iter().all(u8::is_ascii_digit)
            && bytes[5..7].iter().all(u8::is_ascii_digit)
            && bytes[8..10].iter().all(u8::is_ascii_digit)
        {
            let date = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d")
                .map_err(|_| anyhow!("invalid as_of calendar date: {trimmed:?}"))?;
            let naive_dt = date
                .and_hms_nano_opt(23, 59, 59, 999_999_999)
                .ok_or_else(|| anyhow!("failed to construct end-of-day timestamp for {trimmed:?}"))?;
            return Ok(naive_dt.and_utc());
        }

        // YYYY-MM -> last day of month 23:59:59.999999999Z (inclusive).
        if bytes.len() == 7
            && bytes[4] == b'-'
            && bytes[0..4].iter().all(u8::is_ascii_digit)
            && bytes[5..7].iter().all(u8::is_ascii_digit)
        {
            let year: i32 = trimmed[0..4]
                .parse()
                .map_err(|_| anyhow!("invalid as_of year in {trimmed:?}"))?;
            let month: u32 = trimmed[5..7]
                .parse()
                .map_err(|_| anyhow!("invalid as_of month in {trimmed:?}"))?;
            let last_day = days_in_month(year, month)
                .ok_or_else(|| anyhow!("invalid as_of month in {trimmed:?}: expected 01..=12"))?;
            let date = NaiveDate::from_ymd_opt(year, month, last_day)
                .ok_or_else(|| anyhow!("invalid as_of year-month: {trimmed:?}"))?;
            let naive_dt = date
                .and_hms_nano_opt(23, 59, 59, 999_999_999)
                .ok_or_else(|| {
                    anyhow!("failed to construct end-of-month timestamp for {trimmed:?}")
                })?;
            return Ok(naive_dt.and_utc());
        }
    }

    bail!(
        "invalid as_of timestamp {trimmed:?}: expected RFC3339 (YYYY-MM-DDTHH:MM:SSZ), YYYY-MM-DD, or YYYY-MM"
    )
}

/// Parses a passage/triple timestamp at start-of-period (`00:00:00Z` for date-only inputs)
/// so facts recorded on the `as_of` date compare `<= cutoff`.
fn parse_node_timestamp(raw: &str) -> Option<DateTime<Utc>> {
    if raw.chars().any(char::is_control) {
        return None;
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.with_timezone(&Utc));
    }
    if trimmed.is_ascii() {
        let bytes = trimmed.as_bytes();
        if bytes.len() == 10
            && bytes[4] == b'-'
            && bytes[7] == b'-'
            && bytes[0..4].iter().all(u8::is_ascii_digit)
            && bytes[5..7].iter().all(u8::is_ascii_digit)
            && bytes[8..10].iter().all(u8::is_ascii_digit)
        {
            return NaiveDate::parse_from_str(trimmed, "%Y-%m-%d")
                .ok()
                .and_then(|d| d.and_hms_opt(0, 0, 0))
                .map(|dt| dt.and_utc());
        }
        if bytes.len() == 7
            && bytes[4] == b'-'
            && bytes[0..4].iter().all(u8::is_ascii_digit)
            && bytes[5..7].iter().all(u8::is_ascii_digit)
        {
            let year: i32 = trimmed[0..4].parse().ok()?;
            let month: u32 = trimmed[5..7].parse().ok()?;
            let _ = days_in_month(year, month)?;
            return NaiveDate::from_ymd_opt(year, month, 1)
                .and_then(|d| d.and_hms_opt(0, 0, 0))
                .map(|dt| dt.and_utc());
        }
    }
    None
}

fn is_explicit_supersession_predicate(predicate: &str) -> bool {
    matches!(
        predicate,
        "MIGRATED_TO" | "REPLACED_BY" | "REPLACES" | "SUPERSEDES" | "DEPRECATED" | "SWITCHED_TO"
    )
}

fn is_intrinsic_legacy_predicate(predicate: &str) -> bool {
    matches!(predicate, "USED_LEGACY" | "REPLACED_BY" | "DEPRECATED")
}

fn is_exclusive_relation_family(family: &str) -> bool {
    matches!(family, "runtime_stack" | "ownership" | "status" | "causal")
}

fn triple_effective_ts(
    triple: &HippoTriple,
    passage_ts_by_id: &HashMap<&str, Option<DateTime<Utc>>>,
) -> Option<DateTime<Utc>> {
    triple
        .valid_from
        .as_deref()
        .and_then(parse_node_timestamp)
        .or_else(|| {
            passage_ts_by_id
                .get(triple.passage_id.as_str())
                .copied()
                .flatten()
        })
}

/// Returns `true` when `cand` represents a superseding fact that invalidates `target`.
fn triple_supersedes(
    cand: &HippoTriple,
    target: &HippoTriple,
    passage_ts_by_id: &HashMap<&str, Option<DateTime<Utc>>>,
) -> bool {
    if cand.id == target.id && cand.passage_id == target.passage_id {
        return false;
    }

    let cand_pred = cand.predicate.trim().to_ascii_uppercase();
    let target_pred = target.predicate.trim().to_ascii_uppercase();

    let cand_ts = triple_effective_ts(cand, passage_ts_by_id);
    let target_ts = triple_effective_ts(target, passage_ts_by_id);
    if let (Some(c_ts), Some(t_ts)) = (cand_ts, target_ts) {
        if c_ts < t_ts {
            return false;
        }
    }

    if is_explicit_supersession_predicate(&cand_pred) {
        if cand.subject_id == target.subject_id && cand.object_id != target.object_id {
            return true;
        }
        if cand.subject_id == target.object_id || cand.object_id == target.object_id {
            return true;
        }
    }

    if cand.passage_id != target.passage_id
        && cand.subject_id == target.subject_id
        && cand.object_id != target.object_id
    {
        let same_family = !cand.relation_family.is_empty()
            && cand.relation_family == target.relation_family
            && is_exclusive_relation_family(&cand.relation_family);
        let same_pred = !cand_pred.is_empty() && cand_pred == target_pred;
        if same_family || same_pred {
            return match (cand_ts, target_ts) {
                (Some(c_ts), Some(t_ts)) => c_ts > t_ts,
                _ => false,
            };
        }
    }

    false
}

/// Returns `true` when `cand` (from another passage) targets any phrase in `passage`
/// with an explicit supersession predicate without predating `passage`.
fn triple_supersedes_passage_phrases(
    cand: &HippoTriple,
    passage: &HippoPassageNode,
    passage_ts: Option<DateTime<Utc>>,
    passage_ts_by_id: &HashMap<&str, Option<DateTime<Utc>>>,
) -> bool {
    if cand.passage_id == passage.id {
        return false;
    }
    let cand_pred = cand.predicate.trim().to_ascii_uppercase();
    if !is_explicit_supersession_predicate(&cand_pred) {
        return false;
    }
    let cand_ts = triple_effective_ts(cand, passage_ts_by_id);
    if let (Some(c_ts), Some(p_ts)) = (cand_ts, passage_ts) {
        if c_ts < p_ts {
            return false;
        }
    }
    passage
        .phrase_ids
        .iter()
        .any(|pid| pid == &cand.subject_id || pid == &cand.object_id)
}

/// Returns `true` when a filtered future passage shares at least one entity/phrase
/// anchor or document ID with `triple`, preventing unrelated same-namespace facts
/// from resurrecting.
fn passage_shares_anchor_with_triple(fp: &HippoPassageNode, triple: &HippoTriple) -> bool {
    (!fp.doc_id.is_empty() && fp.doc_id == triple.doc_id)
        || fp.phrase_ids.iter().any(|pid| {
            !pid.is_empty() && (pid == &triple.subject_id || pid == &triple.object_id)
        })
}

/// Returns `true` when two passages share at least one phrase ID or document ID anchor.
fn passages_share_anchor(fp: &HippoPassageNode, target: &HippoPassageNode) -> bool {
    (!fp.doc_id.is_empty() && fp.doc_id == target.doc_id)
        || target
            .phrase_ids
            .iter()
            .any(|pid| !pid.is_empty() && fp.phrase_ids.iter().any(|fpid| fpid == pid))
}

/// Rewinds a [`HippoDualGraph`] to the point in time specified by `as_of`,
/// returning `(rewound_graph, filtered_out_passages)`.
///
/// - Passages with `timestamp > cutoff` are filtered out; undated passages are kept.
/// - Triples anchored to surviving passages with `valid_from <= cutoff` (or undated) are kept.
/// - **Time-travel restoration**: surviving triples and passages marked superseded *only*
///   because of a `valid_until > cutoff` or a superseding triple/passage filtered out after
///   `cutoff` are restored to `temporal_status = "active"` and `is_superseded = false`.
/// - Containment edges, phrase metadata (`passage_ids`, `doc_freq`, `idf_weight`,
///   `namespaces`), synonym edges, `adjacency`, and `stats` are rebuilt for the rewound graph.
pub fn filter_dual_graph_as_of(
    graph: &HippoDualGraph,
    as_of: &str,
) -> anyhow::Result<(HippoDualGraph, usize)> {
    let cutoff = parse_as_of_timestamp(as_of)?;

    // 1. Filter passages by `timestamp <= cutoff` (keeping undated passages) and record timestamps.
    let mut passage_ts_by_id: HashMap<&str, Option<DateTime<Utc>>> =
        HashMap::with_capacity(graph.passages.len());
    let passage_by_id: HashMap<&str, &HippoPassageNode> = graph
        .passages
        .iter()
        .map(|p| (p.id.as_str(), p))
        .collect();
    let mut surviving_passage_ids: BTreeSet<String> = BTreeSet::new();
    let mut passages: Vec<HippoPassageNode> = Vec::with_capacity(graph.passages.len());
    let mut filtered_passages: Vec<&HippoPassageNode> = Vec::new();
    let mut filtered_out_passages: usize = 0;

    for passage in &graph.passages {
        let ts = passage.timestamp.as_deref().and_then(parse_node_timestamp);
        passage_ts_by_id.insert(passage.id.as_str(), ts);
        if ts.is_none_or(|t| t <= cutoff) {
            surviving_passage_ids.insert(passage.id.clone());
            passages.push(passage.clone());
        } else {
            filtered_out_passages += 1;
            filtered_passages.push(passage);
        }
    }

    // 2. Partition triples into surviving (anchored to surviving passage & `valid_from <= cutoff`)
    //    and filtered-out future triples.
    let mut surviving_triple_refs: Vec<&HippoTriple> = Vec::with_capacity(graph.triples.len());
    let mut filtered_triples: Vec<&HippoTriple> = Vec::new();

    for triple in &graph.triples {
        let valid_from_ts = triple.valid_from.as_deref().and_then(parse_node_timestamp);
        if surviving_passage_ids.contains(&triple.passage_id)
            && valid_from_ts.is_none_or(|vf| vf <= cutoff)
        {
            surviving_triple_refs.push(triple);
        } else {
            filtered_triples.push(triple);
        }
    }

    // 3. Time-travel restoration on surviving triples.
    let mut triples: Vec<HippoTriple> = Vec::with_capacity(surviving_triple_refs.len());
    let mut restored_triple_passages: HashSet<String> = HashSet::new();
    let mut still_superseded_triple_passages: HashSet<String> = HashSet::new();

    for &orig in &surviving_triple_refs {
        let mut triple = orig.clone();
        if triple.temporal_status == "superseded" {
            let vf_ts = triple.valid_from.as_deref().and_then(parse_node_timestamp);
            let vu_ts = triple.valid_until.as_deref().and_then(parse_node_timestamp);
            let p_ts = passage_ts_by_id
                .get(triple.passage_id.as_str())
                .copied()
                .flatten();
            let origin_ts = vf_ts.or(p_ts);

            let restore = if vu_ts.is_some_and(|vu| vu > cutoff) {
                // Explicitly valid past the cutoff date.
                true
            } else {
                // `triples.rs` may stamp `valid_until == valid_from` (doc's `last_seen`);
                // only treat `valid_until <= cutoff` as a binding prior expiration when it
                // strictly postdates the fact's origin timestamp.
                let binding_past_expiry = match (vu_ts, origin_ts) {
                    (Some(vu), Some(orig_t)) => vu <= cutoff && vu > orig_t,
                    (Some(vu), None) => vu <= cutoff,
                    (None, _) => false,
                };

                if binding_past_expiry {
                    false
                } else {
                    let pred_upper = triple.predicate.trim().to_ascii_uppercase();
                    if is_intrinsic_legacy_predicate(&pred_upper) {
                        false
                    } else {
                        let has_surviving_superseder = surviving_triple_refs
                            .iter()
                            .any(|cand| triple_supersedes(cand, orig, &passage_ts_by_id));
                        if has_surviving_superseder {
                            false
                        } else {
                            let had_future_superseder = filtered_triples
                                .iter()
                                .any(|cand| triple_supersedes(cand, orig, &passage_ts_by_id));
                            // Also restore triples that were only marked superseded because their
                            // anchoring passage was superseded by a future post-cutoff document
                            // sharing a phrase/entity or document anchor (when no pre-cutoff
                            // triple or binding past expiry supersedes them).
                            let future_ns_superseding_passage = filtered_passages.iter().any(|fp| {
                                fp.namespace == triple.namespace
                                    && (passage_shares_anchor_with_triple(fp, orig)
                                        || passage_by_id
                                            .get(orig.passage_id.as_str())
                                            .is_some_and(|ap| passages_share_anchor(fp, ap)))
                                    && passage_ts_by_id
                                        .get(fp.id.as_str())
                                        .copied()
                                        .flatten()
                                        .is_some_and(|ft| origin_ts.is_none_or(|ot| ft > ot))
                            });
                            had_future_superseder || future_ns_superseding_passage
                        }
                    }
                }
            };

            if restore {
                triple.temporal_status = "active".to_string();
                triple.valid_until = None;
                restored_triple_passages.insert(triple.passage_id.clone());
            } else {
                still_superseded_triple_passages.insert(triple.passage_id.clone());
            }
        }
        triples.push(triple);
    }

    // 4. Time-travel restoration on surviving passages whose `is_superseded == true`.
    for passage in &mut passages {
        if !passage.is_superseded {
            continue;
        }
        if still_superseded_triple_passages.contains(&passage.id) {
            continue;
        }
        if restored_triple_passages.contains(&passage.id) {
            passage.is_superseded = false;
            continue;
        }

        // Passage had `is_superseded == true` with no surviving superseded triples restored for it.
        // Restore only if a newer related superseding triple/passage existed after `cutoff` and no
        // surviving triple at `<= cutoff` supersedes this passage.
        if filtered_out_passages > 0 || !filtered_triples.is_empty() {
            let p_ts = passage_ts_by_id
                .get(passage.id.as_str())
                .copied()
                .flatten();
            let has_surviving_superseder = surviving_triple_refs.iter().any(|cand| {
                triple_supersedes_passage_phrases(cand, passage, p_ts, &passage_ts_by_id)
            });
            if !has_surviving_superseder {
                let had_future_superseder = filtered_triples.iter().any(|cand| {
                    triple_supersedes_passage_phrases(cand, passage, p_ts, &passage_ts_by_id)
                }) || filtered_passages.iter().any(|fp| {
                    fp.namespace == passage.namespace
                        && passages_share_anchor(fp, passage)
                        && passage_ts_by_id
                            .get(fp.id.as_str())
                            .copied()
                            .flatten()
                            .is_some_and(|ft| p_ts.is_none_or(|pt| ft > pt))
                });
                if had_future_superseder {
                    passage.is_superseded = false;
                }
            }
        }
    }

    // 5. Filter containment edges strictly to surviving passages.
    let containment_edges: Vec<HippoContainmentEdge> = graph
        .containment_edges
        .iter()
        .filter(|edge| surviving_passage_ids.contains(&edge.passage_id))
        .cloned()
        .collect();

    // 6. Collect active phrase IDs from surviving containment edges, triples, and passages.
    let mut active_phrase_ids: BTreeSet<String> = BTreeSet::new();
    for edge in &containment_edges {
        active_phrase_ids.insert(edge.phrase_id.clone());
    }
    for triple in &triples {
        active_phrase_ids.insert(triple.subject_id.clone());
        active_phrase_ids.insert(triple.object_id.clone());
    }

    let passage_ns_by_id: HashMap<&str, &str> = passages
        .iter()
        .map(|p| (p.id.as_str(), p.namespace.as_str()))
        .collect();

    // 7. Rebuild surviving phrases, updating `passage_ids`, `namespaces`, `doc_freq`, `idf_weight`.
    let total_passages = passages.len();
    let mut phrases: Vec<HippoPhraseNode> = Vec::with_capacity(graph.phrases.len());
    let mut surviving_phrase_ids: BTreeSet<String> = BTreeSet::new();

    for phrase in &graph.phrases {
        let kept_passage_ids: Vec<String> = phrase
            .passage_ids
            .iter()
            .filter(|pid| surviving_passage_ids.contains(*pid))
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        if !active_phrase_ids.contains(&phrase.id) && kept_passage_ids.is_empty() {
            continue;
        }

        let mut kept_namespaces: BTreeSet<String> = BTreeSet::new();
        for pid in &kept_passage_ids {
            if let Some(&ns) = passage_ns_by_id.get(pid.as_str()) {
                let trimmed = ns.trim();
                if !trimmed.is_empty() {
                    kept_namespaces.insert(trimmed.to_string());
                }
            }
        }
        if kept_namespaces.is_empty() {
            for triple in &triples {
                if triple.subject_id == phrase.id || triple.object_id == phrase.id {
                    let trimmed = triple.namespace.trim();
                    if !trimmed.is_empty() {
                        kept_namespaces.insert(trimmed.to_string());
                    }
                }
            }
        }
        if kept_namespaces.is_empty() {
            for ns in &phrase.namespaces {
                let trimmed = ns.trim();
                if !trimmed.is_empty() {
                    kept_namespaces.insert(trimmed.to_string());
                }
            }
        }

        let df = kept_passage_ids.len();
        let idf_weight = super::phrase_index::compute_idf(total_passages, df);

        let mut rebuilt = phrase.clone();
        rebuilt.passage_ids = kept_passage_ids;
        rebuilt.namespaces = kept_namespaces.into_iter().collect();
        rebuilt.doc_freq = df;
        rebuilt.idf_weight = idf_weight;
        rebuilt.degree = 0;

        surviving_phrase_ids.insert(rebuilt.id.clone());
        phrases.push(rebuilt);
    }

    // Prune any phrase references that were dropped from surviving passages.
    for passage in &mut passages {
        passage
            .phrase_ids
            .retain(|pid| surviving_phrase_ids.contains(pid));
    }

    // 8. Filter synonym edges strictly to surviving phrase endpoints.
    let synonym_edges: Vec<HippoSynonymEdge> = graph
        .synonym_edges
        .iter()
        .filter(|edge| {
            surviving_phrase_ids.contains(&edge.phrase_a)
                && surviving_phrase_ids.contains(&edge.phrase_b)
        })
        .cloned()
        .collect();

    // 9. Rebuild deterministic adjacency (updating phrase degrees in place) and stats.
    let adjacency = super::adjacency::build_hippo_adjacency(
        &mut phrases,
        &passages,
        &triples,
        &synonym_edges,
        &containment_edges,
    );

    let mut rewound = HippoDualGraph {
        version: graph.version,
        built_at: graph.built_at.clone(),
        phrases,
        passages,
        triples,
        synonym_edges,
        containment_edges,
        adjacency,
        stats: HippoDualGraphStats::default(),
    };
    rewound.stats = super::builder::compute_dual_graph_stats(&rewound, 0);

    Ok((rewound, filtered_out_passages))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphrag::hippo::types::{HippoEdgeKind, HIPPO_DUAL_GRAPH_VERSION};

    fn make_phrase(
        id: &str,
        surface: &str,
        passage_ids: &[&str],
        total_passages: usize,
    ) -> HippoPhraseNode {
        let df = passage_ids.len();
        HippoPhraseNode {
            id: id.to_string(),
            surface: surface.to_string(),
            canonical: surface.to_lowercase(),
            aliases: vec![surface.to_string()],
            entity_type: "technology".to_string(),
            doc_freq: df,
            idf_weight: super::super::phrase_index::compute_idf(total_passages, df),
            namespaces: vec!["engineering".to_string()],
            passage_ids: passage_ids.iter().map(|s| (*s).to_string()).collect(),
            degree: 0,
        }
    }

    fn make_passage(
        id: &str,
        timestamp: Option<&str>,
        phrase_ids: &[&str],
        is_superseded: bool,
    ) -> HippoPassageNode {
        HippoPassageNode {
            id: id.to_string(),
            chunk_id: format!("chunk:{id}"),
            doc_id: format!("doc:{id}"),
            doc_title: format!("Doc {id}"),
            source_path: None,
            namespace: "engineering".to_string(),
            preview: format!("Preview {id}"),
            tokens: vec!["backend".to_string()],
            token_count: 8,
            timestamp: timestamp.map(ToString::to_string),
            phrase_ids: phrase_ids.iter().map(|s| (*s).to_string()).collect(),
            is_superseded,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_triple(
        id: &str,
        subject_id: &str,
        predicate: &str,
        object_id: &str,
        passage_id: &str,
        temporal_status: &str,
        valid_from: Option<&str>,
        valid_until: Option<&str>,
    ) -> HippoTriple {
        HippoTriple {
            id: id.to_string(),
            subject_id: subject_id.to_string(),
            subject: subject_id.to_string(),
            predicate: predicate.to_string(),
            object_id: object_id.to_string(),
            object: object_id.to_string(),
            passage_id: passage_id.to_string(),
            chunk_id: format!("chunk:{passage_id}"),
            doc_id: format!("doc:{passage_id}"),
            namespace: "engineering".to_string(),
            confidence: 0.9,
            relation_family: "runtime_stack".to_string(),
            temporal_status: temporal_status.to_string(),
            valid_from: valid_from.map(ToString::to_string),
            valid_until: valid_until.map(ToString::to_string),
        }
    }

    fn sample_fastapi_to_axum_graph(q1_valid_until: Option<&str>) -> HippoDualGraph {
        let passages = vec![
            make_passage(
                "passage:q1_fastapi",
                Some("2026-01-15T00:00:00Z"),
                &["phrase:backend", "phrase:fastapi"],
                true,
            ),
            make_passage(
                "passage:q4_axum",
                Some("2026-10-01T00:00:00Z"),
                &["phrase:backend", "phrase:axum"],
                false,
            ),
        ];
        let mut phrases = vec![
            make_phrase("phrase:axum", "Axum", &["passage:q4_axum"], 2),
            make_phrase(
                "phrase:backend",
                "Backend",
                &["passage:q1_fastapi", "passage:q4_axum"],
                2,
            ),
            make_phrase("phrase:fastapi", "FastAPI", &["passage:q1_fastapi"], 2),
        ];
        let triples = vec![
            make_triple(
                "triple:q1_uses_fastapi",
                "phrase:backend",
                "USES",
                "phrase:fastapi",
                "passage:q1_fastapi",
                "superseded",
                Some("2026-01-15T00:00:00Z"),
                q1_valid_until,
            ),
            make_triple(
                "triple:q4_migrated_axum",
                "phrase:backend",
                "MIGRATED_TO",
                "phrase:axum",
                "passage:q4_axum",
                "active",
                Some("2026-10-01T00:00:00Z"),
                None,
            ),
        ];
        let containment_edges = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:backend".to_string(),
                passage_id: "passage:q1_fastapi".to_string(),
                weight: 1.5,
                mentions: 1,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:fastapi".to_string(),
                passage_id: "passage:q1_fastapi".to_string(),
                weight: 2.0,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:backend".to_string(),
                passage_id: "passage:q4_axum".to_string(),
                weight: 1.5,
                mentions: 1,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:axum".to_string(),
                passage_id: "passage:q4_axum".to_string(),
                weight: 2.0,
                mentions: 2,
                in_title: true,
            },
        ];
        let synonym_edges = vec![HippoSynonymEdge {
            phrase_a: "phrase:fastapi".to_string(),
            phrase_b: "phrase:axum".to_string(),
            similarity: 0.7,
            reason: "framework_pair".to_string(),
        }];

        let adjacency = super::super::adjacency::build_hippo_adjacency(
            &mut phrases,
            &passages,
            &triples,
            &synonym_edges,
            &containment_edges,
        );
        let mut graph = HippoDualGraph {
            version: HIPPO_DUAL_GRAPH_VERSION,
            built_at: "2026-10-02T00:00:00Z".to_string(),
            phrases,
            passages,
            triples,
            synonym_edges,
            containment_edges,
            adjacency,
            stats: HippoDualGraphStats::default(),
        };
        graph.stats = super::super::builder::compute_dual_graph_stats(&graph, 0);
        graph
    }

    #[test]
    fn parse_as_of_timestamp_handles_rfc3339_date_and_year_month() {
        assert_eq!(
            parse_as_of_timestamp("2026-06-15T12:00:00Z")
                .unwrap()
                .to_rfc3339(),
            "2026-06-15T12:00:00+00:00"
        );
        assert_eq!(
            parse_as_of_timestamp("2026-03-15").unwrap().to_rfc3339(),
            "2026-03-15T23:59:59.999999999+00:00"
        );
        assert_eq!(
            parse_as_of_timestamp("2026-02").unwrap().to_rfc3339(),
            "2026-02-28T23:59:59.999999999+00:00"
        );
        assert_eq!(
            parse_as_of_timestamp("2024-02").unwrap().to_rfc3339(),
            "2024-02-29T23:59:59.999999999+00:00"
        );
        assert_eq!(
            parse_as_of_timestamp("2026-12").unwrap().to_rfc3339(),
            "2026-12-31T23:59:59.999999999+00:00"
        );
    }

    #[test]
    fn parse_as_of_timestamp_rejects_malformed_and_control_chars() {
        for bad in [
            "",
            "   ",
            "2026-03-15\0",
            "2026-03-15\n",
            "2026-03\t",
            "2026-13",
            "2026-00",
            "2026-02-30",
            "2026/03/15",
            "2026",
            "yesterday",
        ] {
            assert!(
                parse_as_of_timestamp(bad).is_err(),
                "expected error for invalid timestamp {bad:?}"
            );
        }
    }

    #[test]
    fn as_of_q1_filters_q4_axum_and_restores_q1_fastapi_while_year_end_keeps_both() {
        let graph = sample_fastapi_to_axum_graph(Some("2026-10-01T00:00:00Z"));

        // Rewind to Q1 (`2026-03-15`): Q4 Axum is dropped and Q1 FastAPI is restored to active.
        let (q1_graph, filtered_q1) =
            filter_dual_graph_as_of(&graph, "2026-03-15").expect("Q1 time-travel succeeds");
        assert_eq!(filtered_q1, 1);
        assert_eq!(q1_graph.passages.len(), 1);
        assert_eq!(q1_graph.passages[0].id, "passage:q1_fastapi");
        assert!(
            !q1_graph.passages[0].is_superseded,
            "Q1 FastAPI passage must be restored to active as of 2026-03-15"
        );

        assert_eq!(q1_graph.triples.len(), 1);
        assert_eq!(q1_graph.triples[0].id, "triple:q1_uses_fastapi");
        assert_eq!(q1_graph.triples[0].temporal_status, "active");
        assert!(q1_graph.triples[0].valid_until.is_none());

        // Q4 phrase & cross-era synonym edge are removed; surviving phrase IDF is updated.
        assert!(!q1_graph.phrases.iter().any(|p| p.id == "phrase:axum"));
        assert!(q1_graph.synonym_edges.is_empty());
        let backend = q1_graph
            .phrases
            .iter()
            .find(|p| p.id == "phrase:backend")
            .expect("backend phrase survives");
        assert_eq!(backend.passage_ids, vec!["passage:q1_fastapi"]);
        assert_eq!(backend.doc_freq, 1);
        let expected_idf = super::super::phrase_index::compute_idf(1, 1);
        assert!((backend.idf_weight - expected_idf).abs() < 1e-12);

        // Rebuilt adjacency marks restored Q1 edges as active (`is_superseded == false`).
        assert!(!q1_graph.adjacency.node_kinds.contains_key("passage:q4_axum"));
        assert!(!q1_graph.adjacency.node_kinds.contains_key("phrase:axum"));
        let causal_edge = q1_graph.adjacency.neighbors["phrase:backend"]
            .iter()
            .find(|e| e.target_id == "phrase:fastapi" && e.edge_kind == HippoEdgeKind::Causal)
            .expect("backend -> fastapi causal edge");
        assert!(!causal_edge.is_superseded);
        assert_eq!(q1_graph.stats.passage_count, 1);
        assert_eq!(q1_graph.stats.triple_count, 1);

        // At year-end (`2026-12-31`), both passages survive and Q1 remains superseded.
        let (eoy_graph, filtered_eoy) =
            filter_dual_graph_as_of(&graph, "2026-12-31").expect("year-end query succeeds");
        assert_eq!(filtered_eoy, 0);
        assert_eq!(eoy_graph.passages.len(), 2);
        let q1_eoy = eoy_graph
            .passages
            .iter()
            .find(|p| p.id == "passage:q1_fastapi")
            .unwrap();
        let q4_eoy = eoy_graph
            .passages
            .iter()
            .find(|p| p.id == "passage:q4_axum")
            .unwrap();
        assert!(q1_eoy.is_superseded);
        assert!(!q4_eoy.is_superseded);
        let q1_triple_eoy = eoy_graph
            .triples
            .iter()
            .find(|t| t.id == "triple:q1_uses_fastapi")
            .unwrap();
        assert_eq!(q1_triple_eoy.temporal_status, "superseded");
    }

    #[test]
    fn restores_superseded_fact_when_superseding_passage_filtered_even_if_valid_until_matches_origin()
    {
        // Mirrors `triples.rs` where `valid_until` equals Q1's own `last_seen` timestamp.
        let graph = sample_fastapi_to_axum_graph(Some("2026-01-15T00:00:00Z"));
        let (rewound, filtered) =
            filter_dual_graph_as_of(&graph, "2026-03-15").expect("rewind succeeds");
        assert_eq!(filtered, 1);
        assert!(!rewound.passages[0].is_superseded);
        assert_eq!(rewound.triples[0].temporal_status, "active");

        // At 2026-12-31, Q4 survives as superseder so Q1 stays superseded.
        let (eoy, filtered_eoy) =
            filter_dual_graph_as_of(&graph, "2026-12-31").expect("year-end succeeds");
        assert_eq!(filtered_eoy, 0);
        let q1 = eoy
            .passages
            .iter()
            .find(|p| p.id == "passage:q1_fastapi")
            .unwrap();
        assert!(q1.is_superseded);
    }

    #[test]
    fn chained_supersession_restores_q2_while_keeping_q1_superseded() {
        let passages = vec![
            make_passage(
                "passage:q1",
                Some("2026-01-10T00:00:00Z"),
                &["phrase:backend", "phrase:fastapi"],
                true,
            ),
            make_passage(
                "passage:q2",
                Some("2026-02-15T00:00:00Z"),
                &["phrase:backend", "phrase:actix"],
                true,
            ),
            make_passage(
                "passage:q4",
                Some("2026-10-01T00:00:00Z"),
                &["phrase:backend", "phrase:axum"],
                false,
            ),
        ];
        let mut phrases = vec![
            make_phrase("phrase:actix", "Actix", &["passage:q2"], 3),
            make_phrase("phrase:axum", "Axum", &["passage:q4"], 3),
            make_phrase(
                "phrase:backend",
                "Backend",
                &["passage:q1", "passage:q2", "passage:q4"],
                3,
            ),
            make_phrase("phrase:fastapi", "FastAPI", &["passage:q1"], 3),
        ];
        let triples = vec![
            make_triple(
                "triple:q1",
                "phrase:backend",
                "USES",
                "phrase:fastapi",
                "passage:q1",
                "superseded",
                Some("2026-01-10T00:00:00Z"),
                Some("2026-02-15T00:00:00Z"),
            ),
            make_triple(
                "triple:q2",
                "phrase:backend",
                "MIGRATED_TO",
                "phrase:actix",
                "passage:q2",
                "superseded",
                Some("2026-02-15T00:00:00Z"),
                Some("2026-10-01T00:00:00Z"),
            ),
            make_triple(
                "triple:q4",
                "phrase:backend",
                "MIGRATED_TO",
                "phrase:axum",
                "passage:q4",
                "active",
                Some("2026-10-01T00:00:00Z"),
                None,
            ),
        ];
        let adjacency = super::super::adjacency::build_hippo_adjacency(
            &mut phrases,
            &passages,
            &triples,
            &[],
            &[],
        );
        let graph = HippoDualGraph {
            version: HIPPO_DUAL_GRAPH_VERSION,
            built_at: "2026-10-02T00:00:00Z".to_string(),
            phrases,
            passages,
            triples,
            synonym_edges: Vec::new(),
            containment_edges: Vec::new(),
            adjacency,
            stats: HippoDualGraphStats::default(),
        };

        let (rewound, filtered) =
            filter_dual_graph_as_of(&graph, "2026-03-15").expect("rewind succeeds");
        assert_eq!(filtered, 1);
        let q1 = rewound.passages.iter().find(|p| p.id == "passage:q1").unwrap();
        let q2 = rewound.passages.iter().find(|p| p.id == "passage:q2").unwrap();
        assert!(q1.is_superseded, "Q1 was already superseded by Q2 before cutoff");
        assert!(!q2.is_superseded, "Q2 must be restored active before Q4");
        let t1 = rewound.triples.iter().find(|t| t.id == "triple:q1").unwrap();
        let t2 = rewound.triples.iter().find(|t| t.id == "triple:q2").unwrap();
        assert_eq!(t1.temporal_status, "superseded");
        assert_eq!(t2.temporal_status, "active");
    }
}
