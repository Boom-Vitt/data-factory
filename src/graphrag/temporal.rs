//! Bi-Temporal Knowledge Graph & Belief-Revision Engine for PanyaForge GraphRAG.
//!
//! Models every knowledge graph edge along two temporal axes — valid time
//! (`valid_from` / `valid_to`) and transaction/record time (`recorded_at`) — to detect
//! superseding migrations, surface simultaneous contradictions (`Disputed`), execute
//! point-in-time (`as_of`) graph time-travel queries, and compute belief diffs between
//! dates in 100% Pure Rust without an LLM.

use anyhow::{anyhow, bail, Result};
use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet};

use crate::brain::types::{
    GraphClaim, GraphCommunity, GraphEdge, GraphEntity, KnowledgeGraphSnapshot,
};

/// Window (in seconds) within which two explicitly contradicting edges neither clearly
/// postdate the other and are therefore marked `Disputed` (strictly less than 24 hours).
const DISPUTE_WINDOW_SECS: i64 = 24 * 60 * 60;

/// Bilingual evidence phrases signaling that an edge replaces or migrates away from a
/// prior target in the same relation family.
const MIGRATION_PHRASES: &[&str] = &[
    "replaced",
    "migrated from",
    "switched from",
    "instead of",
    "deprecated",
    "no longer",
    "superseded",
    "เปลี่ยนจาก",
    "เปลี่ยนมาใช้",
    "ย้ายจาก",
    "เลิกใช้",
    "แทนที่",
    "ไม่ใช้แล้ว",
];

/// Bilingual evidence phrases signaling direct negation or deprecation of the same
/// target entity.
const SELF_NEGATION_PHRASES: &[&str] = &[
    "deprecated",
    "no longer",
    "not used",
    "never uses",
    "does not use",
    "doesn't use",
    "เลิกใช้",
    "ไม่ใช้แล้ว",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FactStatus {
    #[default]
    Active,
    Superseded,
    Disputed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalFact {
    pub edge_id: String,
    pub source_id: String,
    pub source_name: String,
    pub relation: String,
    pub target_id: String,
    pub target_name: String,
    pub valid_from: String,
    #[serde(default)]
    pub valid_to: Option<String>,
    pub recorded_at: String,
    pub status: FactStatus,
    #[serde(default)]
    pub superseded_by_edge_id: Option<String>,
    pub confidence: f64,
    #[serde(default)]
    pub evidence: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeliefContradiction {
    pub id: String,
    pub subject_id: String,
    pub subject_name: String,
    pub relation_family: String,
    pub older_edge_id: String,
    pub older_target: String,
    pub newer_edge_id: String,
    pub newer_target: String,
    pub resolution: String, // "superseded" | "disputed"
    pub explanation_en: String,
    pub explanation_th: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BiTemporalAnalysis {
    pub total_facts: usize,
    pub active_facts: usize,
    pub superseded_facts: usize,
    pub disputed_facts: usize,
    pub facts: Vec<TemporalFact>,
    pub contradictions: Vec<BeliefContradiction>,
    pub analyzed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TemporalDiffReport {
    pub from_iso: String,
    pub to_iso: String,
    pub added_facts: Vec<TemporalFact>,
    pub superseded_facts: Vec<TemporalFact>,
    pub still_active_count: usize,
    pub summary_en: String,
    pub summary_th: String,
}

/// Parse a flexible ISO-8601 date or RFC3339 timestamp for `as_of` / upper-bound queries.
///
/// Accepts full RFC3339 timestamps (e.g. `"2026-02-01T00:00:00Z"`) and plain calendar
/// dates (`"2026-02-01"` -> `2026-02-01T23:59:59Z`) so date-only queries include facts
/// recorded on that date. Rejects empty strings, NUL bytes, and malformed dates.
pub fn parse_temporal_ts(raw: &str) -> Result<DateTime<Utc>> {
    parse_temporal_ts_with_bound(raw, true)
}

fn parse_fact_ts(raw: &str) -> Option<DateTime<Utc>> {
    parse_temporal_ts_with_bound(raw, false).ok()
}

fn parse_temporal_ts_with_bound(raw: &str, end_of_day: bool) -> Result<DateTime<Utc>> {
    if raw.contains('\0') {
        bail!("invalid temporal timestamp: contains NUL byte");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("invalid temporal timestamp: empty date string");
    }

    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Ok(dt.with_timezone(&Utc));
    }

    if trimmed.is_ascii()
        && trimmed.len() == 10
        && trimmed.as_bytes()[4] == b'-'
        && trimmed.as_bytes()[7] == b'-'
    {
        if let Ok(date) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
            let naive_dt = if end_of_day {
                date.and_hms_opt(23, 59, 59)
            } else {
                date.and_hms_opt(0, 0, 0)
            }
            .ok_or_else(|| anyhow!("failed to build timestamp for date {trimmed:?}"))?;
            return Ok(naive_dt.and_utc());
        }
    }

    bail!("invalid ISO-8601 temporal timestamp: {trimmed:?}")
}

fn normalize_relation(rel: &str) -> String {
    rel.trim().to_ascii_uppercase().replace(['-', ' '], "_")
}

fn relation_family(norm_rel: &str) -> Option<&'static str> {
    match norm_rel {
        "USES" | "DEPENDS_ON" | "BUILT_WITH" | "RUNS_ON" | "DEPLOYED_ON" | "MIGRATED_TO"
        | "REPLACED_BY" => Some("runtime_stack"),
        "OWNED_BY" | "MAINTAINED_BY" | "AUTHORED_BY" => Some("ownership"),
        "DEPRECATED" | "SUPERSEDES" | "REPLACES" => Some("status"),
        _ => None,
    }
}

fn is_assertive_relation(norm_rel: &str) -> bool {
    matches!(
        norm_rel,
        "USES"
            | "DEPENDS_ON"
            | "BUILT_WITH"
            | "RUNS_ON"
            | "DEPLOYED_ON"
            | "MIGRATED_TO"
            | "OWNED_BY"
            | "MAINTAINED_BY"
            | "AUTHORED_BY"
    )
}

fn is_explicit_supersede_relation(norm_rel: &str) -> bool {
    matches!(
        norm_rel,
        "MIGRATED_TO" | "REPLACED_BY" | "REPLACES" | "SUPERSEDES"
    )
}

fn contains_any_phrase(haystack_lower: &str, phrases: &[&str]) -> bool {
    !haystack_lower.is_empty() && phrases.iter().any(|p| haystack_lower.contains(p))
}

fn edge_confidence(edge: &GraphEdge) -> f64 {
    if !edge.weight.is_finite() || edge.weight <= 0.0 {
        return 0.5;
    }
    let ev_bonus = 0.05 * (edge.evidence.len().min(4) as f64);
    (0.55 + 0.15 * (1.0 + edge.weight).ln() + ev_bonus).clamp(0.1, 0.99)
}

fn resolve_entity_name(entities: &HashMap<&str, &GraphEntity>, id: &str) -> String {
    entities
        .get(id)
        .map(|e| e.name.trim())
        .filter(|n| !n.is_empty())
        .map_or_else(|| id.to_string(), ToString::to_string)
}

fn entity_match_needles(entities: &HashMap<&str, &GraphEntity>, id: &str) -> Vec<String> {
    let mut needles = Vec::new();
    if let Some(ent) = entities.get(id) {
        let name = ent.name.trim().to_lowercase();
        if name.chars().count() >= 2 {
            needles.push(name);
        }
        let key = ent.canonical_key.trim().to_lowercase();
        let bare_key = key.split_once(':').map_or(key.as_str(), |(_, rest)| rest);
        if bare_key.chars().count() >= 2 && !needles.iter().any(|n| n == bare_key) {
            needles.push(bare_key.to_string());
        }
        for alias in &ent.aliases {
            let trimmed = alias.trim().to_lowercase();
            if trimmed.chars().count() >= 2 && !needles.contains(&trimmed) {
                needles.push(trimmed);
            }
        }
    }
    if needles.is_empty() {
        let id_lower = id.trim().to_lowercase();
        if id_lower.chars().count() >= 2 {
            needles.push(id_lower);
        }
    }
    needles
}

fn evidence_mentions_entity(evidence_lower: &str, needles: &[String]) -> bool {
    !evidence_lower.is_empty()
        && needles
            .iter()
            .any(|needle| evidence_lower.contains(needle.as_str()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TemporalOrder {
    BPostdatesA,
    SimultaneousOrUndated,
    APostdatesB,
}

fn compare_edge_times(
    ts_a: Option<DateTime<Utc>>,
    ts_b: Option<DateTime<Utc>>,
) -> TemporalOrder {
    match (ts_a, ts_b) {
        (Some(ta), Some(tb)) => {
            let delta = (tb - ta).num_seconds();
            if delta >= DISPUTE_WINDOW_SECS {
                TemporalOrder::BPostdatesA
            } else if delta <= -DISPUTE_WINDOW_SECS {
                TemporalOrder::APostdatesB
            } else {
                TemporalOrder::SimultaneousOrUndated
            }
        }
        _ => TemporalOrder::SimultaneousOrUndated,
    }
}

struct EdgeMeta<'a> {
    idx: usize,
    edge: &'a GraphEdge,
    norm_rel: String,
    family: Option<&'static str>,
    valid_from_str: String,
    valid_from_ts: Option<DateTime<Utc>>,
    evidence_lower: String,
    has_migration_phrase: bool,
    has_self_negation_phrase: bool,
}

struct SupersedeCandidate {
    newer_idx: usize,
    family: &'static str,
    newer_target_name: String,
    valid_to: String,
}

struct DisputeCandidate {
    older_idx: usize,
    newer_idx: usize,
    family: &'static str,
    newer_target_name: String,
}

fn is_fact_valid_at(fact: &TemporalFact, as_of: DateTime<Utc>) -> bool {
    if parse_fact_ts(&fact.valid_from).is_some_and(|vf| vf > as_of) {
        return false;
    }
    if fact
        .valid_to
        .as_deref()
        .and_then(parse_fact_ts)
        .is_some_and(|vt| as_of >= vt)
    {
        return false;
    }
    true
}

/// Analyze a knowledge graph snapshot along valid-time and transaction-time axes.
///
/// Classifies each edge as `Active`, `Superseded` (with inferred `valid_to` and
/// `superseded_by_edge_id`), or `Disputed`, and emits structured bilingual
/// `BeliefContradiction` records.
pub fn analyze_bitemporal_graph(snapshot: &KnowledgeGraphSnapshot) -> BiTemporalAnalysis {
    let entities_by_id: HashMap<&str, &GraphEntity> = snapshot
        .entities
        .iter()
        .map(|e| (e.id.as_str(), e))
        .collect();

    let mut metas: Vec<EdgeMeta<'_>> = Vec::with_capacity(snapshot.edges.len());
    let mut facts: Vec<TemporalFact> = Vec::with_capacity(snapshot.edges.len());
    let mut by_source: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut by_target: HashMap<&str, Vec<usize>> = HashMap::new();

    for (idx, edge) in snapshot.edges.iter().enumerate() {
        let norm_rel = normalize_relation(&edge.relation);
        let family = relation_family(&norm_rel);

        let valid_from_str = if !edge.first_seen.trim().is_empty() {
            edge.first_seen.trim().to_string()
        } else if !edge.last_seen.trim().is_empty() {
            edge.last_seen.trim().to_string()
        } else {
            snapshot.built_at.trim().to_string()
        };

        let recorded_at_str = if !edge.last_seen.trim().is_empty() {
            edge.last_seen.trim().to_string()
        } else if !edge.first_seen.trim().is_empty() {
            edge.first_seen.trim().to_string()
        } else {
            snapshot.built_at.trim().to_string()
        };

        let valid_from_ts = parse_fact_ts(&valid_from_str);
        let evidence_lower = edge.evidence.join(" ").to_lowercase();
        let has_migration_phrase = contains_any_phrase(&evidence_lower, MIGRATION_PHRASES);
        let has_self_negation_phrase = contains_any_phrase(&evidence_lower, SELF_NEGATION_PHRASES);

        facts.push(TemporalFact {
            edge_id: edge.id.clone(),
            source_id: edge.source_id.clone(),
            source_name: resolve_entity_name(&entities_by_id, &edge.source_id),
            relation: edge.relation.clone(),
            target_id: edge.target_id.clone(),
            target_name: resolve_entity_name(&entities_by_id, &edge.target_id),
            valid_from: valid_from_str.clone(),
            valid_to: None,
            recorded_at: recorded_at_str,
            status: FactStatus::Active,
            superseded_by_edge_id: None,
            confidence: edge_confidence(edge),
            evidence: edge.evidence.clone(),
        });

        by_source.entry(edge.source_id.as_str()).or_default().push(idx);
        by_target.entry(edge.target_id.as_str()).or_default().push(idx);

        metas.push(EdgeMeta {
            idx,
            edge,
            norm_rel,
            family,
            valid_from_str,
            valid_from_ts,
            evidence_lower,
            has_migration_phrase,
            has_self_negation_phrase,
        });
    }

    let mut supersede_map: HashMap<usize, Vec<SupersedeCandidate>> = HashMap::new();
    let mut dispute_list: Vec<DisputeCandidate> = Vec::new();

    // Pass 1: Same-subject supersede and contradiction detection.
    for edges_of_subject in by_source.values() {
        for &b_idx in edges_of_subject {
            let b = &metas[b_idx];
            let b_is_explicit = is_explicit_supersede_relation(&b.norm_rel);
            let b_is_deprecated = b.norm_rel == "DEPRECATED";
            let b_is_evidence_trigger =
                matches!(b.family, Some("runtime_stack" | "ownership"))
                    && (b.has_migration_phrase || b.has_self_negation_phrase);

            if !b_is_explicit && !b_is_deprecated && !b_is_evidence_trigger {
                continue;
            }

            let b_target_name = resolve_entity_name(&entities_by_id, &b.edge.target_id);

            // 1a. Same subject, different target.
            if b_is_explicit || b_is_evidence_trigger {
                let mut eligible: Vec<usize> = Vec::new();
                for &a_idx in edges_of_subject {
                    if a_idx == b_idx {
                        continue;
                    }
                    let a = &metas[a_idx];
                    if a.edge.target_id == b.edge.target_id {
                        continue;
                    }
                    if !is_assertive_relation(&a.norm_rel) {
                        continue;
                    }
                    let family_matches = if b_is_explicit {
                        matches!(a.family, Some("runtime_stack" | "ownership"))
                    } else {
                        a.family == b.family
                            && matches!(a.family, Some("runtime_stack" | "ownership"))
                    };
                    if !family_matches {
                        continue;
                    }
                    if compare_edge_times(a.valid_from_ts, b.valid_from_ts)
                        == TemporalOrder::APostdatesB
                    {
                        continue;
                    }
                    eligible.push(a_idx);
                }

                // If B's evidence names specific sibling target(s), narrow to those targets
                // so unrelated stack dependencies stay Active. Otherwise, if B belongs to
                // `runtime_stack` and sibling `runtime_stack` candidates exist, keep `ownership`
                // edges untouched.
                let any_target_named = eligible.iter().any(|&a_idx| {
                    let needles =
                        entity_match_needles(&entities_by_id, &metas[a_idx].edge.target_id);
                    evidence_mentions_entity(&b.evidence_lower, &needles)
                });
                let prefer_runtime_stack = !any_target_named
                    && b.family == Some("runtime_stack")
                    && eligible
                        .iter()
                        .any(|&a_idx| metas[a_idx].family == Some("runtime_stack"));

                for a_idx in eligible {
                    let a = &metas[a_idx];
                    if any_target_named {
                        let needles = entity_match_needles(&entities_by_id, &a.edge.target_id);
                        if !evidence_mentions_entity(&b.evidence_lower, &needles) {
                            continue;
                        }
                    } else if prefer_runtime_stack && a.family != Some("runtime_stack") {
                        continue;
                    }

                    let family = a.family.unwrap_or("runtime_stack");
                    match compare_edge_times(a.valid_from_ts, b.valid_from_ts) {
                        TemporalOrder::BPostdatesA => {
                            supersede_map.entry(a_idx).or_default().push(SupersedeCandidate {
                                newer_idx: b_idx,
                                family,
                                newer_target_name: b_target_name.clone(),
                                valid_to: b.valid_from_str.clone(),
                            });
                        }
                        TemporalOrder::SimultaneousOrUndated => {
                            dispute_list.push(DisputeCandidate {
                                older_idx: a_idx,
                                newer_idx: b_idx,
                                family,
                                newer_target_name: b_target_name.clone(),
                            });
                        }
                        TemporalOrder::APostdatesB => {}
                    }
                }
            }

            // 1b. Same subject, same target explicit deprecation or negation.
            let b_negates_same_target =
                b_is_deprecated || b.norm_rel == "REPLACED_BY" || b.has_self_negation_phrase;
            if b_negates_same_target {
                for &a_idx in edges_of_subject {
                    if a_idx == b_idx {
                        continue;
                    }
                    let a = &metas[a_idx];
                    if a.edge.target_id != b.edge.target_id {
                        continue;
                    }
                    if !is_assertive_relation(&a.norm_rel) || a.has_self_negation_phrase {
                        continue;
                    }
                    let compatible = b_is_deprecated
                        || b.norm_rel == "REPLACED_BY"
                        || (a.family == b.family
                            && matches!(a.family, Some("runtime_stack" | "ownership")));
                    if !compatible {
                        continue;
                    }
                    let family = a.family.unwrap_or("status");
                    match compare_edge_times(a.valid_from_ts, b.valid_from_ts) {
                        TemporalOrder::BPostdatesA => {
                            supersede_map.entry(a_idx).or_default().push(SupersedeCandidate {
                                newer_idx: b_idx,
                                family,
                                newer_target_name: b_target_name.clone(),
                                valid_to: b.valid_from_str.clone(),
                            });
                        }
                        TemporalOrder::SimultaneousOrUndated => {
                            dispute_list.push(DisputeCandidate {
                                older_idx: a_idx,
                                newer_idx: b_idx,
                                family,
                                newer_target_name: b_target_name.clone(),
                            });
                        }
                        TemporalOrder::APostdatesB => {}
                    }
                }
            }
        }
    }

    // Pass 2: Indirect target replacement / deprecation:
    //   (OldTarget, REPLACED_BY | DEPRECATED, NewTarget)
    //   (NewTarget, REPLACES | SUPERSEDES, OldTarget)
    for b in &metas {
        let (old_target_id, new_target_name, require_diff_source) =
            if b.norm_rel == "REPLACED_BY" || b.norm_rel == "DEPRECATED" {
                (
                    b.edge.source_id.as_str(),
                    resolve_entity_name(&entities_by_id, &b.edge.target_id),
                    false,
                )
            } else if b.norm_rel == "REPLACES" || b.norm_rel == "SUPERSEDES" {
                (
                    b.edge.target_id.as_str(),
                    resolve_entity_name(&entities_by_id, &b.edge.source_id),
                    true,
                )
            } else {
                continue;
            };

        let Some(incoming) = by_target.get(old_target_id) else {
            continue;
        };

        for &a_idx in incoming {
            if a_idx == b.idx {
                continue;
            }
            let a = &metas[a_idx];
            if require_diff_source && a.edge.source_id == b.edge.source_id {
                continue;
            }
            if !is_assertive_relation(&a.norm_rel) {
                continue;
            }
            if !matches!(a.family, Some("runtime_stack" | "ownership")) {
                continue;
            }
            let family = a.family.unwrap_or("status");
            match compare_edge_times(a.valid_from_ts, b.valid_from_ts) {
                TemporalOrder::BPostdatesA => {
                    supersede_map.entry(a_idx).or_default().push(SupersedeCandidate {
                        newer_idx: b.idx,
                        family,
                        newer_target_name: new_target_name.clone(),
                        valid_to: b.valid_from_str.clone(),
                    });
                }
                TemporalOrder::SimultaneousOrUndated => {
                    dispute_list.push(DisputeCandidate {
                        older_idx: a_idx,
                        newer_idx: b.idx,
                        family,
                        newer_target_name: new_target_name.clone(),
                    });
                }
                TemporalOrder::APostdatesB => {}
            }
        }
    }

    let mut contradictions: Vec<BeliefContradiction> = Vec::new();
    let mut seen_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();

    // Resolve supersede winners deterministically (earliest superseding edge wins).
    let mut superseded_indices: Vec<usize> = supersede_map.keys().copied().collect();
    superseded_indices.sort_unstable();

    for older_idx in superseded_indices {
        let Some(mut candidates) = supersede_map.remove(&older_idx) else {
            continue;
        };
        candidates.sort_by(|x, y| {
            metas[x.newer_idx]
                .valid_from_ts
                .cmp(&metas[y.newer_idx].valid_from_ts)
                .then_with(|| metas[x.newer_idx].edge.id.cmp(&metas[y.newer_idx].edge.id))
        });

        let Some(winner) = candidates.into_iter().next() else {
            continue;
        };

        let newer_idx = winner.newer_idx;
        let older_edge = metas[older_idx].edge;
        let newer_edge = metas[newer_idx].edge;

        facts[older_idx].status = FactStatus::Superseded;
        facts[older_idx].valid_to = if winner.valid_to.is_empty() {
            None
        } else {
            Some(winner.valid_to.clone())
        };
        facts[older_idx].superseded_by_edge_id = Some(newer_edge.id.clone());

        let pair_key = (older_idx.min(newer_idx), older_idx.max(newer_idx));
        if seen_pairs.insert(pair_key) {
            let subject_name = facts[older_idx].source_name.clone();
            let older_target = facts[older_idx].target_name.clone();
            let effective_on = if winner.valid_to.is_empty() {
                "a later update"
            } else {
                winner.valid_to.as_str()
            };
            let effective_on_th = if winner.valid_to.is_empty() {
                "การอัปเดตภายหลัง"
            } else {
                winner.valid_to.as_str()
            };

            contradictions.push(BeliefContradiction {
                id: format!("contradiction-{}-{}", older_edge.id, newer_edge.id),
                subject_id: older_edge.source_id.clone(),
                subject_name: subject_name.clone(),
                relation_family: winner.family.to_string(),
                older_edge_id: older_edge.id.clone(),
                older_target: older_target.clone(),
                newer_edge_id: newer_edge.id.clone(),
                newer_target: winner.newer_target_name.clone(),
                resolution: "superseded".to_string(),
                explanation_en: format!(
                    "{subject_name}: {} -> {older_target} was superseded by {} -> {} on {effective_on}.",
                    older_edge.relation, newer_edge.relation, winner.newer_target_name
                ),
                explanation_th: format!(
                    "{subject_name}: ข้อมูลเดิม ({} -> {older_target}) ถูกแทนที่ด้วย {} -> {} เมื่อ {effective_on_th}",
                    older_edge.relation, newer_edge.relation, winner.newer_target_name
                ),
            });
        }
    }

    // Resolve simultaneous / within-24h disputes.
    dispute_list.sort_by(|x, y| {
        metas[x.older_idx]
            .edge
            .id
            .cmp(&metas[y.older_idx].edge.id)
            .then_with(|| metas[x.newer_idx].edge.id.cmp(&metas[y.newer_idx].edge.id))
    });

    for dispute in dispute_list {
        let pair_key = (
            dispute.older_idx.min(dispute.newer_idx),
            dispute.older_idx.max(dispute.newer_idx),
        );
        if !seen_pairs.insert(pair_key) {
            continue;
        }

        if facts[dispute.older_idx].status == FactStatus::Active {
            facts[dispute.older_idx].status = FactStatus::Disputed;
        }
        if facts[dispute.newer_idx].status == FactStatus::Active {
            facts[dispute.newer_idx].status = FactStatus::Disputed;
        }

        let older_edge = metas[dispute.older_idx].edge;
        let newer_edge = metas[dispute.newer_idx].edge;
        let subject_name = facts[dispute.older_idx].source_name.clone();
        let older_target = facts[dispute.older_idx].target_name.clone();

        contradictions.push(BeliefContradiction {
            id: format!("contradiction-{}-{}", older_edge.id, newer_edge.id),
            subject_id: older_edge.source_id.clone(),
            subject_name: subject_name.clone(),
            relation_family: dispute.family.to_string(),
            older_edge_id: older_edge.id.clone(),
            older_target: older_target.clone(),
            newer_edge_id: newer_edge.id.clone(),
            newer_target: dispute.newer_target_name.clone(),
            resolution: "disputed".to_string(),
            explanation_en: format!(
                "Conflicting {} beliefs for {subject_name}: {} -> {older_target} contradicts {} -> {} within the same 24h window.",
                dispute.family, older_edge.relation, newer_edge.relation, dispute.newer_target_name
            ),
            explanation_th: format!(
                "พบข้อมูลขัดแย้งในกลุ่ม {} ของ {subject_name}: {} -> {older_target} ขัดแย้งกับ {} -> {} ในช่วงเวลาเดียวกัน (ภายใน 24 ชม.)",
                dispute.family, older_edge.relation, newer_edge.relation, dispute.newer_target_name
            ),
        });
    }

    facts.sort_by(|a, b| {
        a.valid_from
            .cmp(&b.valid_from)
            .then_with(|| a.edge_id.cmp(&b.edge_id))
    });

    contradictions.sort_by(|a, b| {
        a.subject_id
            .cmp(&b.subject_id)
            .then_with(|| a.older_edge_id.cmp(&b.older_edge_id))
            .then_with(|| a.newer_edge_id.cmp(&b.newer_edge_id))
    });

    let total_facts = facts.len();
    let active_facts = facts
        .iter()
        .filter(|f| f.status == FactStatus::Active)
        .count();
    let superseded_facts = facts
        .iter()
        .filter(|f| f.status == FactStatus::Superseded)
        .count();
    let disputed_facts = facts
        .iter()
        .filter(|f| f.status == FactStatus::Disputed)
        .count();

    BiTemporalAnalysis {
        total_facts,
        active_facts,
        superseded_facts,
        disputed_facts,
        facts,
        contradictions,
        analyzed_at: Utc::now().to_rfc3339(),
    }
}

/// Detect all superseded and disputed belief contradictions in a knowledge graph snapshot.
pub fn detect_contradictions(snapshot: &KnowledgeGraphSnapshot) -> Vec<BeliefContradiction> {
    analyze_bitemporal_graph(snapshot).contradictions
}

/// Time-travel filter returning the point-in-time `KnowledgeGraphSnapshot` valid at `as_of_iso`.
///
/// Keeps only edges whose inferred valid interval covers `as_of` (`valid_from <= as_of` and
/// either `valid_to` is `None` or `as_of < valid_to`), keeps claims with `timestamp <= as_of`
/// (when parseable), retains entities referenced by surviving edges/claims or with
/// `first_seen <= as_of`, prunes communities, and recomputes entity degrees.
pub fn filter_snapshot_as_of(
    snapshot: &KnowledgeGraphSnapshot,
    as_of_iso: &str,
) -> Result<KnowledgeGraphSnapshot> {
    let as_of = parse_temporal_ts(as_of_iso)?;
    let analysis = analyze_bitemporal_graph(snapshot);

    let valid_edge_ids: HashSet<&str> = analysis
        .facts
        .iter()
        .filter(|fact| is_fact_valid_at(fact, as_of))
        .map(|fact| fact.edge_id.as_str())
        .collect();

    let edges: Vec<GraphEdge> = snapshot
        .edges
        .iter()
        .filter(|edge| valid_edge_ids.contains(edge.id.as_str()))
        .cloned()
        .collect();

    let claims: Vec<GraphClaim> = snapshot
        .claims
        .iter()
        .filter(|claim| !parse_fact_ts(&claim.timestamp).is_some_and(|ts| ts > as_of))
        .cloned()
        .collect();

    let mut referenced_entity_ids: HashSet<&str> = HashSet::new();
    let mut degrees: HashMap<&str, usize> = HashMap::new();
    for edge in &edges {
        referenced_entity_ids.insert(edge.source_id.as_str());
        referenced_entity_ids.insert(edge.target_id.as_str());
        *degrees.entry(edge.source_id.as_str()).or_insert(0) += 1;
        *degrees.entry(edge.target_id.as_str()).or_insert(0) += 1;
    }
    for claim in &claims {
        referenced_entity_ids.insert(claim.subject_id.as_str());
    }

    let mut entities: Vec<GraphEntity> = snapshot
        .entities
        .iter()
        .filter(|entity| {
            if referenced_entity_ids.contains(entity.id.as_str()) {
                return true;
            }
            match parse_fact_ts(&entity.first_seen) {
                Some(ts) => ts <= as_of,
                None => entity.first_seen.trim().is_empty(),
            }
        })
        .cloned()
        .collect();

    for entity in &mut entities {
        entity.degree = degrees.get(entity.id.as_str()).copied().unwrap_or(0);
    }

    let kept_entity_ids: HashSet<&str> = entities.iter().map(|e| e.id.as_str()).collect();
    let communities: Vec<GraphCommunity> = snapshot
        .communities
        .iter()
        .filter_map(|comm| {
            let remaining: Vec<String> = comm
                .entity_ids
                .iter()
                .filter(|id| kept_entity_ids.contains(id.as_str()))
                .cloned()
                .collect();
            if remaining.is_empty() {
                return None;
            }
            let mut updated = comm.clone();
            updated.entity_ids = remaining;
            Some(updated)
        })
        .collect();

    Ok(KnowledgeGraphSnapshot {
        version: snapshot.version,
        built_at: snapshot.built_at.clone(),
        entities,
        edges,
        claims,
        communities,
    })
}

/// Compare the set of valid beliefs at `from_iso` against `to_iso`.
///
/// Returns newly added facts valid at `to_iso` (not at `from_iso`), superseded facts valid
/// at `from_iso` (no longer valid at `to_iso`), the count of facts still active across both
/// points in time, and concise English/Thai summaries.
pub fn diff_beliefs_between(
    snapshot: &KnowledgeGraphSnapshot,
    from_iso: &str,
    to_iso: &str,
) -> Result<TemporalDiffReport> {
    let from_ts = parse_temporal_ts(from_iso)?;
    let to_ts = parse_temporal_ts(to_iso)?;

    let analysis = analyze_bitemporal_graph(snapshot);

    let mut added_facts = Vec::new();
    let mut superseded_facts = Vec::new();
    let mut still_active_count = 0usize;

    for fact in analysis.facts {
        let valid_from_point = is_fact_valid_at(&fact, from_ts);
        let valid_to_point = is_fact_valid_at(&fact, to_ts);
        match (valid_from_point, valid_to_point) {
            (false, true) => added_facts.push(fact),
            (true, false) => superseded_facts.push(fact),
            (true, true) => still_active_count += 1,
            (false, false) => {}
        }
    }

    let from_clean = from_iso.trim().to_string();
    let to_clean = to_iso.trim().to_string();
    let summary_en = format!(
        "Between {from_clean} and {to_clean}: {} fact(s) added, {} fact(s) superseded, {still_active_count} fact(s) remained active.",
        added_facts.len(),
        superseded_facts.len(),
    );
    let summary_th = format!(
        "ระหว่าง {from_clean} ถึง {to_clean}: เพิ่มข้อเท็จจริงใหม่ {} รายการ, ถูกแทนที่ {} รายการ, และยังคงเป็นจริง {still_active_count} รายการ",
        added_facts.len(),
        superseded_facts.len(),
    );

    Ok(TemporalDiffReport {
        from_iso: from_clean,
        to_iso: to_clean,
        added_facts,
        superseded_facts,
        still_active_count,
        summary_en,
        summary_th,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::EntityType;

    fn make_entity(id: &str, name: &str, entity_type: EntityType, first_seen: &str) -> GraphEntity {
        GraphEntity {
            id: id.to_string(),
            name: name.to_string(),
            canonical_key: format!("{}:{}", entity_type.as_str(), name.to_ascii_lowercase()),
            entity_type,
            aliases: Vec::new(),
            description: String::new(),
            namespaces: vec!["default".to_string()],
            source_doc_ids: vec!["doc-1".to_string()],
            source_chunk_ids: vec!["chunk-1".to_string()],
            mention_count: 1,
            degree: 1,
            pagerank: 0.1,
            community_id: None,
            first_seen: first_seen.to_string(),
            last_seen: first_seen.to_string(),
        }
    }

    fn make_edge(
        id: &str,
        source_id: &str,
        target_id: &str,
        relation: &str,
        first_seen: &str,
        evidence: &[&str],
    ) -> GraphEdge {
        GraphEdge {
            id: id.to_string(),
            source_id: source_id.to_string(),
            target_id: target_id.to_string(),
            relation: relation.to_string(),
            weight: 1.5,
            evidence: evidence.iter().map(|s| (*s).to_string()).collect(),
            source_chunk_ids: vec!["chunk-1".to_string()],
            first_seen: first_seen.to_string(),
            last_seen: first_seen.to_string(),
        }
    }

    fn make_claim(id: &str, subject_id: &str, text: &str, timestamp: &str) -> GraphClaim {
        GraphClaim {
            id: id.to_string(),
            subject_id: subject_id.to_string(),
            predicate: "uses".to_string(),
            object_text: text.to_string(),
            confidence: 0.9,
            source_chunk_id: "chunk-1".to_string(),
            timestamp: timestamp.to_string(),
        }
    }

    #[test]
    fn test_bitemporal_supersedes_old_stack_on_migration_en_and_thai() {
        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-04-01T00:00:00Z".to_string(),
            entities: vec![
                make_entity("app", "PanyaForge", EntityType::Project, "2026-01-01T00:00:00Z"),
                make_entity("fastapi", "FastAPI", EntityType::Tool, "2026-01-01T00:00:00Z"),
                make_entity("axum", "Axum", EntityType::Tool, "2026-03-01T00:00:00Z"),
                make_entity("redis", "Redis", EntityType::Tool, "2026-01-01T00:00:00Z"),
                make_entity("svc", "ThaiBackend", EntityType::Project, "2026-01-05T00:00:00Z"),
                make_entity("mongo", "MongoDB", EntityType::Tool, "2026-01-05T00:00:00Z"),
                make_entity("pg", "PostgreSQL", EntityType::Tool, "2026-03-10T00:00:00Z"),
                make_entity("diesel", "Diesel", EntityType::Tool, "2026-01-05T00:00:00Z"),
                make_entity("sqlx", "SQLx", EntityType::Tool, "2026-03-15T00:00:00Z"),
            ],
            edges: vec![
                // EN migration: FastAPI -> Axum while Redis stays untouched
                make_edge(
                    "e-fastapi",
                    "app",
                    "fastapi",
                    "USES",
                    "2026-01-10T00:00:00Z",
                    &["PanyaForge uses FastAPI for its HTTP API."],
                ),
                make_edge(
                    "e-redis",
                    "app",
                    "redis",
                    "USES",
                    "2026-01-10T00:00:00Z",
                    &["PanyaForge uses Redis for caching."],
                ),
                make_edge(
                    "e-axum",
                    "app",
                    "axum",
                    "MIGRATED_TO",
                    "2026-03-01T00:00:00Z",
                    &["PanyaForge replaced FastAPI with Axum for native Rust speed."],
                ),
                // Thai evidence migration: MongoDB -> PostgreSQL
                make_edge(
                    "e-mongo",
                    "svc",
                    "mongo",
                    "DEPENDS_ON",
                    "2026-01-15T00:00:00Z",
                    &["ThaiBackend ใช้ MongoDB เก็บข้อมูล"],
                ),
                make_edge(
                    "e-pg",
                    "svc",
                    "pg",
                    "DEPENDS_ON",
                    "2026-03-10T00:00:00Z",
                    &["ทีมเปลี่ยนจาก MongoDB มาใช้ PostgreSQL แทนที่ระบบเดิม"],
                ),
                // Indirect target replacement: (Diesel, REPLACED_BY, SQLx)
                make_edge(
                    "e-diesel",
                    "svc",
                    "diesel",
                    "USES",
                    "2026-01-15T00:00:00Z",
                    &["ThaiBackend uses Diesel."],
                ),
                make_edge(
                    "e-diesel-repl",
                    "diesel",
                    "sqlx",
                    "REPLACED_BY",
                    "2026-03-15T00:00:00Z",
                    &["Diesel was replaced by SQLx."],
                ),
            ],
            claims: Vec::new(),
            communities: Vec::new(),
        };

        let analysis = analyze_bitemporal_graph(&snapshot);
        assert_eq!(analysis.total_facts, 7);
        assert_eq!(analysis.superseded_facts, 3);
        assert_eq!(analysis.active_facts, 4);
        assert_eq!(analysis.disputed_facts, 0);

        let fact_by_id = |id: &str| {
            analysis
                .facts
                .iter()
                .find(|f| f.edge_id == id)
                .expect("expected fact")
        };

        let fastapi = fact_by_id("e-fastapi");
        assert_eq!(fastapi.status, FactStatus::Superseded);
        assert_eq!(fastapi.valid_to.as_deref(), Some("2026-03-01T00:00:00Z"));
        assert_eq!(fastapi.superseded_by_edge_id.as_deref(), Some("e-axum"));

        // Unmentioned sibling stack dependency stays Active.
        assert_eq!(fact_by_id("e-redis").status, FactStatus::Active);
        assert_eq!(fact_by_id("e-axum").status, FactStatus::Active);

        // Thai migration phrase supersedes MongoDB edge.
        let mongo = fact_by_id("e-mongo");
        assert_eq!(mongo.status, FactStatus::Superseded);
        assert_eq!(mongo.valid_to.as_deref(), Some("2026-03-10T00:00:00Z"));
        assert_eq!(mongo.superseded_by_edge_id.as_deref(), Some("e-pg"));
        assert_eq!(fact_by_id("e-pg").status, FactStatus::Active);

        // Indirect target replacement supersedes Diesel edge.
        let diesel = fact_by_id("e-diesel");
        assert_eq!(diesel.status, FactStatus::Superseded);
        assert_eq!(diesel.valid_to.as_deref(), Some("2026-03-15T00:00:00Z"));
        assert_eq!(
            diesel.superseded_by_edge_id.as_deref(),
            Some("e-diesel-repl")
        );

        let contradictions = detect_contradictions(&snapshot);
        assert_eq!(contradictions.len(), 3);
        assert!(contradictions.iter().all(|c| c.resolution == "superseded"));
        assert!(contradictions.iter().all(|c| !c.explanation_en.is_empty()));
        assert!(contradictions.iter().all(|c| !c.explanation_th.is_empty()));
    }

    #[test]
    fn test_bitemporal_time_travel_as_of_returns_historical_vs_current_truth() {
        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-04-01T00:00:00Z".to_string(),
            entities: vec![
                make_entity("app", "PanyaForge", EntityType::Project, "2026-01-01T00:00:00Z"),
                make_entity("py", "Python", EntityType::Tool, "2026-01-10T00:00:00Z"),
                make_entity("rs", "Rust", EntityType::Tool, "2026-03-01T00:00:00Z"),
                make_entity("future", "FutureModule", EntityType::Concept, "2026-05-01T00:00:00Z"),
            ],
            edges: vec![
                make_edge(
                    "e-py",
                    "app",
                    "py",
                    "USES",
                    "2026-01-10T00:00:00Z",
                    &["PanyaForge uses Python."],
                ),
                make_edge(
                    "e-rs",
                    "app",
                    "rs",
                    "MIGRATED_TO",
                    "2026-03-01T00:00:00Z",
                    &["Migrated from Python to Rust."],
                ),
            ],
            claims: vec![
                make_claim("c-jan", "app", "Python runtime", "2026-01-15T12:00:00Z"),
                make_claim("c-mar", "app", "Rust runtime", "2026-03-05T12:00:00Z"),
            ],
            communities: Vec::new(),
        };

        // Historical point-in-time using plain date upper bound (2026-02-01 -> 23:59:59Z).
        let feb = filter_snapshot_as_of(&snapshot, "2026-02-01").expect("feb snapshot");
        assert_eq!(feb.edges.len(), 1);
        assert_eq!(feb.edges[0].id, "e-py");
        assert_eq!(feb.claims.len(), 1);
        assert_eq!(feb.claims[0].id, "c-jan");
        assert!(feb.entities.iter().any(|e| e.id == "py"));
        assert!(!feb.entities.iter().any(|e| e.id == "rs"));
        assert!(!feb.entities.iter().any(|e| e.id == "future"));
        let app_feb = feb.entities.iter().find(|e| e.id == "app").unwrap();
        assert_eq!(app_feb.degree, 1);

        // Migration day plain date includes the migration and excludes the superseded Python edge.
        let mar = filter_snapshot_as_of(&snapshot, "2026-03-01").expect("mar snapshot");
        assert_eq!(mar.edges.len(), 1);
        assert_eq!(mar.edges[0].id, "e-rs");
        let app_mar = mar.entities.iter().find(|e| e.id == "app").unwrap();
        assert_eq!(app_mar.degree, 1);
        let py_mar = mar.entities.iter().find(|e| e.id == "py").unwrap();
        assert_eq!(py_mar.degree, 0);

        // Full RFC3339 current query keeps both claims and the active Rust edge.
        let apr = filter_snapshot_as_of(&snapshot, "2026-04-01T00:00:00Z").expect("apr snapshot");
        assert_eq!(apr.edges.len(), 1);
        assert_eq!(apr.edges[0].id, "e-rs");
        assert_eq!(apr.claims.len(), 2);
        assert!(!apr.entities.iter().any(|e| e.id == "future"));
    }

    #[test]
    fn test_bitemporal_disputed_same_timestamp_contradiction_detected() {
        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-02-10T12:00:00Z".to_string(),
            entities: vec![
                make_entity("app", "BillingAPI", EntityType::Project, "2026-02-10T10:00:00Z"),
                make_entity("pg", "Postgres", EntityType::Tool, "2026-02-10T10:00:00Z"),
                make_entity("mysql", "MySQL", EntityType::Tool, "2026-02-10T10:00:00Z"),
                make_entity("team_a", "CoreTeam", EntityType::Organization, "2026-02-10T10:00:00Z"),
                make_entity("team_b", "PlatformTeam", EntityType::Organization, "2026-02-10T10:00:00Z"),
            ],
            edges: vec![
                // Explicit REPLACED_BY vs active USES within 2 hours (< 24h)
                make_edge(
                    "e-uses-pg",
                    "app",
                    "pg",
                    "USES",
                    "2026-02-10T10:00:00Z",
                    &["BillingAPI uses Postgres."],
                ),
                make_edge(
                    "e-repl-mysql",
                    "app",
                    "mysql",
                    "REPLACED_BY",
                    "2026-02-10T12:00:00Z",
                    &["BillingAPI replaced Postgres with MySQL."],
                ),
                // Ownership contradiction with negation evidence at identical timestamp
                make_edge(
                    "e-own-a",
                    "app",
                    "team_a",
                    "OWNED_BY",
                    "2026-02-10T10:00:00Z",
                    &["BillingAPI is owned by CoreTeam."],
                ),
                make_edge(
                    "e-own-b",
                    "app",
                    "team_b",
                    "OWNED_BY",
                    "2026-02-10T10:00:00Z",
                    &["CoreTeam no longer owns BillingAPI; replaced by PlatformTeam."],
                ),
            ],
            claims: Vec::new(),
            communities: Vec::new(),
        };

        let analysis = analyze_bitemporal_graph(&snapshot);
        assert_eq!(analysis.total_facts, 4);
        assert_eq!(analysis.disputed_facts, 4);
        assert_eq!(analysis.superseded_facts, 0);
        assert!(analysis
            .facts
            .iter()
            .all(|f| f.status == FactStatus::Disputed));

        assert!(analysis.contradictions.len() >= 2);
        assert!(analysis
            .contradictions
            .iter()
            .all(|c| c.resolution == "disputed"));
        assert!(analysis
            .contradictions
            .iter()
            .any(|c| c.relation_family == "runtime_stack"));
        assert!(analysis
            .contradictions
            .iter()
            .any(|c| c.relation_family == "ownership"));
        assert!(analysis
            .contradictions
            .iter()
            .all(|c| !c.explanation_en.is_empty() && !c.explanation_th.is_empty()));
    }

    #[test]
    fn test_bitemporal_diff_beliefs_between_two_dates() {
        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-04-01T00:00:00Z".to_string(),
            entities: vec![
                make_entity("app", "PanyaForge", EntityType::Project, "2026-01-01T00:00:00Z"),
                make_entity("sqlite", "SQLite", EntityType::Tool, "2026-01-01T00:00:00Z"),
                make_entity("faiss", "FAISS", EntityType::Tool, "2026-01-01T00:00:00Z"),
                make_entity("hnsw", "PureRustHNSW", EntityType::Tool, "2026-03-01T00:00:00Z"),
            ],
            edges: vec![
                // Remains active across both dates
                make_edge(
                    "e-sqlite",
                    "app",
                    "sqlite",
                    "USES",
                    "2026-01-05T00:00:00Z",
                    &["PanyaForge uses SQLite for metadata."],
                ),
                // Valid in Feb, superseded in Mar
                make_edge(
                    "e-faiss",
                    "app",
                    "faiss",
                    "USES",
                    "2026-01-05T00:00:00Z",
                    &["PanyaForge uses FAISS for vectors."],
                ),
                // Added in Mar, superseding FAISS
                make_edge(
                    "e-hnsw",
                    "app",
                    "hnsw",
                    "MIGRATED_TO",
                    "2026-03-01T00:00:00Z",
                    &["Migrated from FAISS to PureRustHNSW."],
                ),
            ],
            claims: Vec::new(),
            communities: Vec::new(),
        };

        let diff = diff_beliefs_between(&snapshot, "2026-02-01", "2026-04-01")
            .expect("diff between dates");
        assert_eq!(diff.from_iso, "2026-02-01");
        assert_eq!(diff.to_iso, "2026-04-01");
        assert_eq!(diff.still_active_count, 1);
        assert_eq!(diff.added_facts.len(), 1);
        assert_eq!(diff.added_facts[0].edge_id, "e-hnsw");
        assert_eq!(diff.superseded_facts.len(), 1);
        assert_eq!(diff.superseded_facts[0].edge_id, "e-faiss");
        assert!(diff.summary_en.contains("1 fact(s) added"));
        assert!(diff.summary_en.contains("1 fact(s) superseded"));
        assert!(diff.summary_th.contains("เพิ่มข้อเท็จจริงใหม่ 1 รายการ"));
        assert!(diff.summary_th.contains("ถูกแทนที่ 1 รายการ"));
    }

    #[test]
    fn test_bitemporal_rejects_invalid_and_nul_dates() {
        let snapshot = KnowledgeGraphSnapshot::default();
        let bad_dates = [
            "",
            "   ",
            "not-a-date",
            "2026-02-30",
            "2026-13-01",
            "2026-02-01\0",
            "\0",
            "2026-02-01T00:00:00Z\0extra",
        ];

        for bad in bad_dates {
            assert!(
                filter_snapshot_as_of(&snapshot, bad).is_err(),
                "filter_snapshot_as_of must reject {bad:?}"
            );
            assert!(
                diff_beliefs_between(&snapshot, bad, "2026-03-01").is_err(),
                "diff_beliefs_between must reject invalid from_iso {bad:?}"
            );
            assert!(
                diff_beliefs_between(&snapshot, "2026-01-01", bad).is_err(),
                "diff_beliefs_between must reject invalid to_iso {bad:?}"
            );
        }
    }

    #[test]
    fn test_bitemporal_empty_and_undated_graph_safe() {
        let empty = KnowledgeGraphSnapshot::default();
        let empty_analysis = analyze_bitemporal_graph(&empty);
        assert_eq!(empty_analysis.total_facts, 0);
        assert_eq!(empty_analysis.active_facts, 0);
        assert_eq!(empty_analysis.superseded_facts, 0);
        assert_eq!(empty_analysis.disputed_facts, 0);
        assert!(empty_analysis.contradictions.is_empty());
        assert!(detect_contradictions(&empty).is_empty());

        let empty_as_of = filter_snapshot_as_of(&empty, "2026-02-01").expect("empty as_of");
        assert!(empty_as_of.entities.is_empty());
        assert!(empty_as_of.edges.is_empty());

        let empty_diff = diff_beliefs_between(&empty, "2026-01-01", "2026-02-01")
            .expect("empty diff");
        assert!(empty_diff.added_facts.is_empty());
        assert!(empty_diff.superseded_facts.is_empty());
        assert_eq!(empty_diff.still_active_count, 0);

        // Undated graph with ordinary edges must never panic or fabricate contradictions.
        let undated = KnowledgeGraphSnapshot {
            version: 1,
            built_at: String::new(),
            entities: vec![
                make_entity("a", "Alpha", EntityType::Project, ""),
                make_entity("b", "Rust", EntityType::Tool, ""),
                make_entity("c", "SQLite", EntityType::Tool, ""),
            ],
            edges: vec![
                make_edge("e1", "a", "b", "USES", "", &["Alpha uses Rust."]),
                make_edge("e2", "a", "c", "USES", "", &["Alpha uses SQLite."]),
            ],
            claims: vec![make_claim("cl1", "a", "uses Rust", "")],
            communities: Vec::new(),
        };

        let analysis = analyze_bitemporal_graph(&undated);
        assert_eq!(analysis.total_facts, 2);
        assert_eq!(analysis.active_facts, 2);
        assert_eq!(analysis.superseded_facts, 0);
        assert_eq!(analysis.disputed_facts, 0);
        assert!(analysis.contradictions.is_empty());

        let as_of = filter_snapshot_as_of(&undated, "2026-02-01").expect("undated as_of");
        assert_eq!(as_of.edges.len(), 2);
        assert_eq!(as_of.entities.len(), 3);
        assert_eq!(as_of.claims.len(), 1);
        let alpha = as_of.entities.iter().find(|e| e.id == "a").unwrap();
        assert_eq!(alpha.degree, 2);

        let diff = diff_beliefs_between(&undated, "2026-01-01", "2026-02-01")
            .expect("undated diff");
        assert!(diff.added_facts.is_empty());
        assert!(diff.superseded_facts.is_empty());
        assert_eq!(diff.still_active_count, 2);
    }
}
