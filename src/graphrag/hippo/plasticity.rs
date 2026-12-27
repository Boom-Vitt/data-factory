//! Hebbian Synaptic Plasticity math engine for PanyaForge's Neuro-Hippocampal
//! Dual-Graph (Phase 45).
//!
//! Implements soft-bounded BCM/Oja Long-Term Potentiation (LTP) and Long-Term
//! Depression (LTD), Ebbinghaus homeostatic exponential decay back toward the
//! neutral `1.0` baseline, deterministic eviction under `max_edges`, strict
//! fail-closed namespace scoping, and pure-Rust signal extraction from retrieval
//! feedback events and groundedness verification reports.

use anyhow::Result;
use chrono::{DateTime, Utc};
use std::collections::{BTreeSet, HashMap, HashSet};

use crate::brain::tokens::narrow_scopes;
use crate::bridge::flywheel::{FeedbackKind, RetrievalFeedbackEvent};
use crate::rag::verifier::{ClaimStatus, EvidencePassage, VerificationReport};
use crate::redact::redact_secrets;

use super::plasticity_types::{
    canonical_synaptic_edge_key, normalize_plasticity_namespace, PlasticityConfig,
    PlasticityDirection, PlasticitySignal, PlasticityUpdateSummary, SynapticEdgeRecord,
    SynapticPlasticityStats, SynapticWeightStore, MAX_SYNAPTIC_MULTIPLIER,
    MIN_SYNAPTIC_MULTIPLIER, NEUTRAL_SYNAPTIC_MULTIPLIER, SYNAPTIC_WEIGHT_STORE_VERSION,
};
use super::types::{HippoDualGraph, HippoPassageNode};

const DECAY_EPSILON: f64 = 1e-5;
const POTENTIATED_THRESHOLD: f64 = 1.005;
const DEPRESSED_THRESHOLD: f64 = 0.995;
const TOP_EDGES_LIMIT: usize = 10;
const MAX_FEEDBACK_PHRASES_PER_PASSAGE: usize = 16;
const MAX_FEEDBACK_COOCCURRENCE_PHRASES: usize = 4;
const MAX_VERIFIER_PHRASES_PER_PASSAGE: usize = 6;
const MILLIS_PER_DAY: f64 = 86_400_000.0;

#[inline]
fn round6(value: f64) -> f64 {
    if !value.is_finite() {
        return NEUTRAL_SYNAPTIC_MULTIPLIER;
    }
    (value * 1_000_000.0).round() / 1_000_000.0
}

fn parse_rfc3339_sort_key(raw: &str) -> (i64, i64) {
    match DateTime::parse_from_rfc3339(raw) {
        Ok(dt) => {
            let utc = dt.with_timezone(&Utc);
            (utc.timestamp(), i64::from(utc.timestamp_subsec_nanos()))
        }
        Err(_) => (i64::MIN, 0),
    }
}

/// Deterministically evicts excess synaptic edges closest to `1.0`
/// (tie-breaking by oldest `last_updated`, then `edge_key` ascending).
fn prune_excess_edges(store: &mut SynapticWeightStore, max_edges: usize) -> usize {
    if store.edges.len() <= max_edges {
        return 0;
    }
    let excess = store.edges.len() - max_edges;
    let mut ranked: Vec<(f64, i64, i64, String)> = store
        .edges
        .iter()
        .map(|(key, rec)| {
            let distance = if rec.multiplier.is_finite() {
                (rec.multiplier - NEUTRAL_SYNAPTIC_MULTIPLIER).abs()
            } else {
                0.0
            };
            let (ts_sec, ts_nano) = parse_rfc3339_sort_key(&rec.last_updated);
            (distance, ts_sec, ts_nano, key.clone())
        })
        .collect();

    ranked.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    let mut pruned = 0usize;
    for (_, _, _, key) in ranked.into_iter().take(excess) {
        if store.edges.remove(&key).is_some() {
            pruned += 1;
        }
    }
    pruned
}

fn lookup_clamped_multiplier(
    store: &SynapticWeightStore,
    edge_key: &str,
    ns: &str,
    node_a: &str,
    node_b: &str,
) -> Option<f64> {
    store.edges.get(edge_key).and_then(|rec| {
        if rec.namespace == ns
            && rec.node_a == node_a
            && rec.node_b == node_b
            && rec.multiplier.is_finite()
        {
            Some(
                rec.multiplier
                    .clamp(MIN_SYNAPTIC_MULTIPLIER, MAX_SYNAPTIC_MULTIPLIER),
            )
        } else {
            None
        }
    })
}

/// Applies Ebbinghaus exponential homeostatic decay toward the neutral `1.0`
/// baseline across all tracked synaptic edges based on elapsed wall-clock age.
///
/// Freshly decayed edges remain inspectable unless `store.edges.len() > cfg.max_edges`,
/// in which case excess edges closest to `1.0` are deterministically pruned.
pub fn apply_homeostatic_decay(
    store: &mut SynapticWeightStore,
    cfg: &PlasticityConfig,
    now: DateTime<Utc>,
) -> usize {
    if !cfg.enabled {
        return 0;
    }
    let cfg = cfg.sanitized();
    let now_str = now.to_rfc3339();
    let mut decayed = 0usize;

    for record in store.edges.values_mut() {
        let Ok(parsed) = DateTime::parse_from_rfc3339(&record.last_updated) else {
            continue;
        };
        let last_utc = parsed.with_timezone(&Utc);
        let age_ms = (now - last_utc).num_milliseconds();
        if age_ms <= 0 {
            continue;
        }
        let age_days = (age_ms as f64) / MILLIS_PER_DAY;
        let base_m = if record.multiplier.is_finite() {
            record.multiplier
        } else {
            NEUTRAL_SYNAPTIC_MULTIPLIER
        };
        let factor = 0.5_f64.powf(age_days / cfg.decay_half_life_days);
        let new_m = round6(
            (NEUTRAL_SYNAPTIC_MULTIPLIER + (base_m - NEUTRAL_SYNAPTIC_MULTIPLIER) * factor)
                .clamp(cfg.min_weight, cfg.max_weight),
        );
        if (new_m - record.multiplier).abs() >= DECAY_EPSILON || !record.multiplier.is_finite() {
            record.multiplier = new_m;
            record.last_updated = now_str.clone();
            decayed += 1;
        }
    }

    store.version = SYNAPTIC_WEIGHT_STORE_VERSION;
    store.total_decay_runs = store.total_decay_runs.saturating_add(1);
    store.updated_at = now_str;

    if store.edges.len() > cfg.max_edges {
        let _ = prune_excess_edges(store, cfg.max_edges);
    }

    decayed
}

/// Applies a batch of bounded Hebbian LTP/LTD plasticity signals to the store
/// using soft-bounded BCM/Oja headroom scaling and deterministic eviction.
pub fn apply_plasticity_signals(
    store: &mut SynapticWeightStore,
    signals: &[PlasticitySignal],
    cfg: &PlasticityConfig,
    now: DateTime<Utc>,
) -> PlasticityUpdateSummary {
    if !cfg.enabled {
        let trace_en = redact_secrets(
            "Hebbian plasticity is disabled by configuration; no synaptic weights were updated.",
        )
        .0;
        let trace_th = redact_secrets(
            "ปิดใช้งาน Hebbian plasticity ตามการตั้งค่า จึงไม่มีการปรับน้ำหนักไซแนปส์",
        )
        .0;
        return PlasticityUpdateSummary {
            signals_applied: 0,
            ltp_updates: 0,
            ltd_updates: 0,
            edges_decayed: 0,
            edges_pruned: 0,
            total_tracked_edges: store.edges.len(),
            persisted: false,
            trace_en,
            trace_th,
        };
    }

    let cfg = cfg.sanitized();
    let now_str = now.to_rfc3339();
    let mut signals_applied = 0usize;
    let mut ltp_updates = 0usize;
    let mut ltd_updates = 0usize;

    for raw_signal in signals {
        let Ok(sig) = raw_signal.sanitized() else {
            continue;
        };
        let (key, node_a, node_b) =
            canonical_synaptic_edge_key(&sig.namespace, &sig.src_id, &sig.dst_id);
        let ns = normalize_plasticity_namespace(&sig.namespace);

        let record = store
            .edges
            .entry(key.clone())
            .or_insert_with(|| SynapticEdgeRecord {
                edge_key: key,
                node_a,
                node_b,
                namespace: ns,
                multiplier: NEUTRAL_SYNAPTIC_MULTIPLIER,
                ltp_count: 0,
                ltd_count: 0,
                last_updated: now_str.clone(),
                last_reason: String::new(),
            });

        let w = if record.multiplier.is_finite() {
            record.multiplier.clamp(cfg.min_weight, cfg.max_weight)
        } else {
            NEUTRAL_SYNAPTIC_MULTIPLIER
        };

        let w_new = match sig.direction {
            PlasticityDirection::Ltp => {
                let headroom = ((cfg.max_weight - w) / (cfg.max_weight - 1.0).max(0.05))
                    .clamp(0.0, 1.0);
                record.ltp_count = record.ltp_count.saturating_add(1);
                store.total_ltp_events = store.total_ltp_events.saturating_add(1);
                ltp_updates += 1;
                round6(
                    (w + cfg.ltp_rate * sig.strength * headroom)
                        .clamp(cfg.min_weight, cfg.max_weight),
                )
            }
            PlasticityDirection::Ltd => {
                let headroom = ((w - cfg.min_weight) / (1.0 - cfg.min_weight).max(0.05))
                    .clamp(0.0, 1.0);
                record.ltd_count = record.ltd_count.saturating_add(1);
                store.total_ltd_events = store.total_ltd_events.saturating_add(1);
                ltd_updates += 1;
                round6(
                    (w - cfg.ltd_rate * sig.strength * headroom)
                        .clamp(cfg.min_weight, cfg.max_weight),
                )
            }
        };

        record.multiplier = w_new;
        record.last_updated = now_str.clone();
        record.last_reason = redact_secrets(&sig.reason).0;
        signals_applied += 1;
    }

    let edges_pruned = prune_excess_edges(store, cfg.max_edges);
    store.version = SYNAPTIC_WEIGHT_STORE_VERSION;
    store.updated_at = now_str;

    let total_tracked = store.edges.len();
    let trace_en = redact_secrets(&format!(
        "Applied {signals_applied} plasticity signal(s) (LTP: {ltp_updates}, LTD: {ltd_updates}, pruned: {edges_pruned}); tracking {total_tracked} synaptic edge(s)."
    ))
    .0;
    let trace_th = redact_secrets(&format!(
        "ประยุกต์สัญญาณ plasticity {signals_applied} รายการ (LTP: {ltp_updates}, LTD: {ltd_updates}, ตัดออก: {edges_pruned}); ติดตามเส้นเชื่อมไซแนปส์ทั้งหมด {total_tracked} เส้น"
    ))
    .0;

    PlasticityUpdateSummary {
        signals_applied,
        ltp_updates,
        ltd_updates,
        edges_decayed: 0,
        edges_pruned,
        total_tracked_edges: total_tracked,
        persisted: false,
        trace_en,
        trace_th,
    }
}

/// Resolves the learned synaptic multiplier for an undirected `(src_id, dst_id)`
/// edge under strict fail-closed namespace scoping.
///
/// Always returns `1.0` on empty/self-loop endpoints, empty or forbidden
/// `allowed_scopes`, or when no authorized weight record exists.
pub fn synaptic_edge_multiplier(
    store: &SynapticWeightStore,
    namespace: Option<&str>,
    src_id: &str,
    dst_id: &str,
    allowed_scopes: Option<&[String]>,
) -> f64 {
    let src = src_id.trim();
    let dst = dst_id.trim();
    if store.edges.is_empty() || src.is_empty() || dst.is_empty() || src == dst {
        return NEUTRAL_SYNAPTIC_MULTIPLIER;
    }

    let allowed_set: Option<BTreeSet<String>> = match allowed_scopes {
        None => None,
        Some(scopes) => {
            if scopes.is_empty() {
                return NEUTRAL_SYNAPTIC_MULTIPLIER;
            }
            let Ok(Some(validated)) = narrow_scopes(None, Some(scopes)) else {
                return NEUTRAL_SYNAPTIC_MULTIPLIER;
            };
            let set: BTreeSet<String> = validated
                .into_iter()
                .map(|s| normalize_plasticity_namespace(&s))
                .collect();
            if set.is_empty() {
                return NEUTRAL_SYNAPTIC_MULTIPLIER;
            }
            Some(set)
        }
    };

    if let Some(ns_raw) = namespace {
        let ns = normalize_plasticity_namespace(ns_raw);
        if allowed_set.as_ref().is_some_and(|set| !set.contains(&ns)) {
            return NEUTRAL_SYNAPTIC_MULTIPLIER;
        }
        let (key, node_a, node_b) = canonical_synaptic_edge_key(&ns, src, dst);
        return lookup_clamped_multiplier(store, &key, &ns, &node_a, &node_b)
            .unwrap_or(NEUTRAL_SYNAPTIC_MULTIPLIER);
    }

    if let Some(ref set) = allowed_set {
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for scope in set {
            let (key, node_a, node_b) = canonical_synaptic_edge_key(scope, src, dst);
            if let Some(mult) = lookup_clamped_multiplier(store, &key, scope, &node_a, &node_b) {
                sum += mult;
                count += 1;
            }
        }
        return if count == 0 {
            NEUTRAL_SYNAPTIC_MULTIPLIER
        } else {
            round6((sum / count as f64).clamp(MIN_SYNAPTIC_MULTIPLIER, MAX_SYNAPTIC_MULTIPLIER))
        };
    }

    let (default_key, node_a, node_b) = canonical_synaptic_edge_key("default", src, dst);
    if let Some(mult) =
        lookup_clamped_multiplier(store, &default_key, "default", &node_a, &node_b)
    {
        return mult;
    }

    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for rec in store.edges.values() {
        if rec.node_a == node_a && rec.node_b == node_b && rec.multiplier.is_finite() {
            sum += rec
                .multiplier
                .clamp(MIN_SYNAPTIC_MULTIPLIER, MAX_SYNAPTIC_MULTIPLIER);
            count += 1;
        }
    }
    if count == 0 {
        NEUTRAL_SYNAPTIC_MULTIPLIER
    } else {
        round6((sum / count as f64).clamp(MIN_SYNAPTIC_MULTIPLIER, MAX_SYNAPTIC_MULTIPLIER))
    }
}

/// Computes fail-closed, namespace-scoped statistics for the synaptic weight store.
pub fn compute_plasticity_stats_scoped(
    store: &SynapticWeightStore,
    allowed_scopes: Option<&[String]>,
) -> Result<SynapticPlasticityStats> {
    let effective_scopes = narrow_scopes(None, allowed_scopes)?;
    let allowed_set: Option<BTreeSet<String>> = effective_scopes.map(|scopes| {
        scopes
            .into_iter()
            .map(|s| normalize_plasticity_namespace(&s))
            .collect()
    });

    let permitted: Vec<&SynapticEdgeRecord> = store
        .edges
        .values()
        .filter(|edge| match &allowed_set {
            None => true,
            Some(set) => set.contains(&normalize_plasticity_namespace(&edge.namespace)),
        })
        .collect();

    let total_tracked_edges = permitted.len();
    let mut potentiated_edges = 0usize;
    let mut depressed_edges = 0usize;
    let mut neutral_edges = 0usize;
    let mut sum = 0.0_f64;
    let mut max_multiplier = f64::NEG_INFINITY;
    let mut min_multiplier = f64::INFINITY;
    let mut top_potentiated: Vec<SynapticEdgeRecord> = Vec::new();
    let mut top_depressed: Vec<SynapticEdgeRecord> = Vec::new();

    for edge in &permitted {
        let m = if edge.multiplier.is_finite() {
            edge.multiplier
                .clamp(MIN_SYNAPTIC_MULTIPLIER, MAX_SYNAPTIC_MULTIPLIER)
        } else {
            NEUTRAL_SYNAPTIC_MULTIPLIER
        };
        sum += m;
        if m > max_multiplier {
            max_multiplier = m;
        }
        if m < min_multiplier {
            min_multiplier = m;
        }
        if m > POTENTIATED_THRESHOLD {
            potentiated_edges += 1;
            let mut cloned = (*edge).clone();
            cloned.multiplier = round6(m);
            cloned.last_reason = redact_secrets(&cloned.last_reason).0;
            top_potentiated.push(cloned);
        } else if m < DEPRESSED_THRESHOLD {
            depressed_edges += 1;
            let mut cloned = (*edge).clone();
            cloned.multiplier = round6(m);
            cloned.last_reason = redact_secrets(&cloned.last_reason).0;
            top_depressed.push(cloned);
        } else {
            neutral_edges += 1;
        }
    }

    let (mean_multiplier, max_multiplier, min_multiplier) = if total_tracked_edges == 0 {
        (
            NEUTRAL_SYNAPTIC_MULTIPLIER,
            NEUTRAL_SYNAPTIC_MULTIPLIER,
            NEUTRAL_SYNAPTIC_MULTIPLIER,
        )
    } else {
        (
            round6(sum / total_tracked_edges as f64),
            round6(max_multiplier),
            round6(min_multiplier),
        )
    };

    top_potentiated.sort_by(|a, b| {
        b.multiplier
            .total_cmp(&a.multiplier)
            .then_with(|| a.edge_key.cmp(&b.edge_key))
    });
    top_potentiated.truncate(TOP_EDGES_LIMIT);

    top_depressed.sort_by(|a, b| {
        a.multiplier
            .total_cmp(&b.multiplier)
            .then_with(|| a.edge_key.cmp(&b.edge_key))
    });
    top_depressed.truncate(TOP_EDGES_LIMIT);

    let (total_ltp_events, total_ltd_events) = if allowed_set.is_none() {
        (store.total_ltp_events, store.total_ltd_events)
    } else {
        let ltp = permitted
            .iter()
            .fold(0u64, |acc, e| acc.saturating_add(e.ltp_count));
        let ltd = permitted
            .iter()
            .fold(0u64, |acc, e| acc.saturating_add(e.ltd_count));
        (ltp, ltd)
    };

    let trace_en = redact_secrets(&format!(
        "Tracked {total_tracked_edges} synaptic edge(s): {potentiated_edges} potentiated, {depressed_edges} depressed, {neutral_edges} neutral (mean={mean_multiplier:.3}, range=[{min_multiplier:.3}, {max_multiplier:.3}])."
    ))
    .0;
    let trace_th = redact_secrets(&format!(
        "ติดตามเส้นเชื่อมไซแนปส์ {total_tracked_edges} เส้น: เสริมแรง {potentiated_edges}, ลดแรง {depressed_edges}, ปกติ {neutral_edges} (เฉลี่ย={mean_multiplier:.3}, ช่วง=[{min_multiplier:.3}, {max_multiplier:.3}])"
    ))
    .0;

    Ok(SynapticPlasticityStats {
        version: store.version,
        updated_at: store.updated_at.clone(),
        total_tracked_edges,
        potentiated_edges,
        depressed_edges,
        neutral_edges,
        mean_multiplier,
        max_multiplier,
        min_multiplier,
        total_ltp_events,
        total_ltd_events,
        total_decay_runs: store.total_decay_runs,
        top_potentiated,
        top_depressed,
        trace_en,
        trace_th,
    })
}

fn build_passage_index(graph: &HippoDualGraph) -> HashMap<(String, String), &HippoPassageNode> {
    let mut index = HashMap::with_capacity(graph.passages.len().saturating_mul(2));
    for passage in &graph.passages {
        let ns = normalize_plasticity_namespace(&passage.namespace);
        let chunk_id = passage.chunk_id.trim();
        if !chunk_id.is_empty() {
            index
                .entry((ns.clone(), chunk_id.to_string()))
                .or_insert(passage);
        }
        let pid = passage.id.trim();
        if !pid.is_empty() {
            index.entry((ns, pid.to_string())).or_insert(passage);
        }
    }
    index
}

fn build_containment_phrase_fallback(graph: &HippoDualGraph) -> HashMap<&str, BTreeSet<&str>> {
    let mut map: HashMap<&str, BTreeSet<&str>> = HashMap::new();
    for edge in &graph.containment_edges {
        let pid = edge.passage_id.trim();
        let ph = edge.phrase_id.trim();
        if !pid.is_empty() && !ph.is_empty() && pid != ph {
            map.entry(pid).or_default().insert(ph);
        }
    }
    map
}

fn sorted_incident_phrases_for_query(
    passage: &HippoPassageNode,
    containment_fallback: &HashMap<&str, BTreeSet<&str>>,
    query_lower: &str,
    limit: usize,
) -> Vec<String> {
    let mut unique: BTreeSet<&str> = BTreeSet::new();
    for phrase_id in &passage.phrase_ids {
        let trimmed = phrase_id.trim();
        if !trimmed.is_empty() && trimmed != passage.id.as_str() {
            unique.insert(trimmed);
        }
    }
    if unique.is_empty() {
        for &phrase_id in containment_fallback
            .get(passage.id.as_str())
            .into_iter()
            .flatten()
        {
            unique.insert(phrase_id);
        }
    }
    let mut ordered: Vec<&str> = unique.into_iter().collect();
    if !query_lower.is_empty() {
        ordered.sort_by(|a, b| {
            let a_stem = a.strip_prefix("phrase:").unwrap_or(a).to_lowercase();
            let b_stem = b.strip_prefix("phrase:").unwrap_or(b).to_lowercase();
            let a_hit = !a_stem.is_empty() && query_lower.contains(&a_stem);
            let b_hit = !b_stem.is_empty() && query_lower.contains(&b_stem);
            b_hit.cmp(&a_hit).then_with(|| a.cmp(b))
        });
    }
    ordered
        .into_iter()
        .take(limit)
        .map(ToOwned::to_owned)
        .collect()
}

fn sorted_incident_phrases(
    passage: &HippoPassageNode,
    containment_fallback: &HashMap<&str, BTreeSet<&str>>,
    limit: usize,
) -> Vec<String> {
    sorted_incident_phrases_for_query(passage, containment_fallback, "", limit)
}

/// Extracts bounded, same-namespace Hebbian LTP/LTD signals from retrieval
/// feedback events mapped onto the dual-graph's passage and phrase nodes.
pub fn extract_feedback_plasticity_signals(
    graph: &HippoDualGraph,
    events: &[RetrievalFeedbackEvent],
) -> Vec<PlasticitySignal> {
    if graph.passages.is_empty() || events.is_empty() {
        return Vec::new();
    }

    let passage_index = build_passage_index(graph);
    let containment_fallback = build_containment_phrase_fallback(graph);
    let mut signals = Vec::new();

    for event in events {
        if event.kind == FeedbackKind::LowConfidenceMiss
            && event.correct_chunk_ids.is_empty()
            && event.wrong_chunk_ids.is_empty()
        {
            continue;
        }

        let ns = normalize_plasticity_namespace(&event.namespace);
        let reason = event.kind.as_str();
        let query_lower = event.query.to_lowercase();

        let ltp_strength = match event.kind {
            FeedbackKind::UserCorrection => 0.90,
            FeedbackKind::PositiveSignal => 0.75,
            FeedbackKind::WrongCitation | FeedbackKind::LowConfidenceMiss => 0.65,
        };
        let ltd_strength = match event.kind {
            FeedbackKind::WrongCitation | FeedbackKind::UserCorrection => 0.90,
            FeedbackKind::LowConfidenceMiss | FeedbackKind::PositiveSignal => 0.65,
        };

        let mut seen_correct: HashSet<&str> = HashSet::new();
        for cid in &event.correct_chunk_ids {
            let trimmed = cid.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some(&passage) = passage_index.get(&(ns.clone(), trimmed.to_string())) else {
                continue;
            };
            if !seen_correct.insert(passage.id.as_str()) {
                continue;
            }
            let phrases = sorted_incident_phrases_for_query(
                passage,
                &containment_fallback,
                &query_lower,
                MAX_FEEDBACK_PHRASES_PER_PASSAGE,
            );
            for phrase_id in &phrases {
                signals.push(PlasticitySignal {
                    src_id: passage.id.clone(),
                    dst_id: phrase_id.clone(),
                    direction: PlasticityDirection::Ltp,
                    strength: ltp_strength,
                    namespace: ns.clone(),
                    reason: reason.to_string(),
                });
            }
            let top_phrases = &phrases[..phrases.len().min(MAX_FEEDBACK_COOCCURRENCE_PHRASES)];
            for (i, left) in top_phrases.iter().enumerate() {
                for right in &top_phrases[(i + 1)..] {
                    signals.push(PlasticitySignal {
                        src_id: left.clone(),
                        dst_id: right.clone(),
                        direction: PlasticityDirection::Ltp,
                        strength: 0.50,
                        namespace: ns.clone(),
                        reason: reason.to_string(),
                    });
                }
            }
        }

        let mut seen_wrong: HashSet<&str> = HashSet::new();
        for cid in &event.wrong_chunk_ids {
            let trimmed = cid.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some(&passage) = passage_index.get(&(ns.clone(), trimmed.to_string())) else {
                continue;
            };
            if !seen_wrong.insert(passage.id.as_str()) {
                continue;
            }
            let phrases = sorted_incident_phrases(
                passage,
                &containment_fallback,
                MAX_FEEDBACK_PHRASES_PER_PASSAGE,
            );
            for phrase_id in phrases {
                signals.push(PlasticitySignal {
                    src_id: passage.id.clone(),
                    dst_id: phrase_id,
                    direction: PlasticityDirection::Ltd,
                    strength: ltd_strength,
                    namespace: ns.clone(),
                    reason: reason.to_string(),
                });
            }
        }
    }

    signals
}

/// Extracts bounded, same-namespace Hebbian LTP/LTD signals from groundedness
/// verification reports mapped through cited evidence passages.
pub fn extract_verification_plasticity_signals(
    graph: &HippoDualGraph,
    report: &VerificationReport,
    passages: &[EvidencePassage],
    namespace: &str,
) -> Vec<PlasticitySignal> {
    if graph.passages.is_empty() || report.claims.is_empty() || passages.is_empty() {
        return Vec::new();
    }

    let ns = normalize_plasticity_namespace(namespace);
    let passage_index = build_passage_index(graph);
    let containment_fallback = build_containment_phrase_fallback(graph);

    let mut index_to_passage: HashMap<usize, &HippoPassageNode> = HashMap::new();
    for evidence in passages {
        let Some(raw_cid) = evidence.chunk_id.as_deref() else {
            continue;
        };
        let cid = raw_cid.trim();
        if cid.is_empty() {
            continue;
        }
        if let Some(&hippo_passage) = passage_index.get(&(ns.clone(), cid.to_string())) {
            index_to_passage.insert(evidence.index, hippo_passage);
        }
    }

    if index_to_passage.is_empty() {
        return Vec::new();
    }

    let mut signals = Vec::new();
    for claim in &report.claims {
        match claim.status {
            ClaimStatus::Supported => {
                if let Some(passage) = claim
                    .best_passage_index
                    .and_then(|idx| index_to_passage.get(&idx).copied())
                {
                    let phrases = sorted_incident_phrases(
                        passage,
                        &containment_fallback,
                        MAX_VERIFIER_PHRASES_PER_PASSAGE,
                    );
                    for phrase_id in phrases {
                        signals.push(PlasticitySignal {
                            src_id: passage.id.clone(),
                            dst_id: phrase_id,
                            direction: PlasticityDirection::Ltp,
                            strength: 0.65,
                            namespace: ns.clone(),
                            reason: "verifier_supported".to_string(),
                        });
                    }
                }
            }
            ClaimStatus::ContradictsRule | ClaimStatus::MisattributedCitation => {
                let reason = if claim.status == ClaimStatus::ContradictsRule {
                    "verifier_contradicted"
                } else {
                    "verifier_misattributed"
                };
                let mut seen_indices: HashSet<usize> = HashSet::new();
                for &cited_idx in &claim.cited_indices {
                    if !seen_indices.insert(cited_idx) {
                        continue;
                    }
                    if let Some(&passage) = index_to_passage.get(&cited_idx) {
                        let phrases = sorted_incident_phrases(
                            passage,
                            &containment_fallback,
                            MAX_VERIFIER_PHRASES_PER_PASSAGE,
                        );
                        for phrase_id in phrases {
                            signals.push(PlasticitySignal {
                                src_id: passage.id.clone(),
                                dst_id: phrase_id,
                                direction: PlasticityDirection::Ltd,
                                strength: 0.85,
                                namespace: ns.clone(),
                                reason: reason.to_string(),
                            });
                        }
                    }
                }
            }
            ClaimStatus::PartiallySupported | ClaimStatus::Unsupported => {}
        }
    }

    signals
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::verifier::ClaimVerification;
    use chrono::{Duration, TimeZone};

    fn ts(year: i32, month: u32, day: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(year, month, day, 12, 0, 0)
            .single()
            .expect("valid UTC timestamp")
    }

    fn make_signal(
        ns: &str,
        src: &str,
        dst: &str,
        dir: PlasticityDirection,
        strength: f64,
        reason: &str,
    ) -> PlasticitySignal {
        PlasticitySignal {
            src_id: src.to_string(),
            dst_id: dst.to_string(),
            direction: dir,
            strength,
            namespace: ns.to_string(),
            reason: reason.to_string(),
        }
    }

    fn make_passage(chunk_id: &str, namespace: &str, phrase_ids: &[&str]) -> HippoPassageNode {
        HippoPassageNode {
            id: format!("passage:{chunk_id}"),
            chunk_id: chunk_id.to_string(),
            doc_id: format!("doc:{chunk_id}"),
            doc_title: format!("Title {chunk_id}"),
            source_path: None,
            namespace: namespace.to_string(),
            preview: "sample preview".to_string(),
            tokens: Vec::new(),
            token_count: 10,
            timestamp: None,
            phrase_ids: phrase_ids.iter().map(|s| (*s).to_string()).collect(),
            is_superseded: false,
        }
    }

    #[test]
    fn ltp_approaches_max_weight_monotonically_and_never_exceeds_cap() {
        let mut store = SynapticWeightStore::default();
        let cfg = PlasticityConfig::default();
        let now = ts(2026, 12, 1);
        let sig = make_signal(
            "work",
            "passage:c1",
            "phrase:rust",
            PlasticityDirection::Ltp,
            1.0,
            "positive_signal",
        );

        let mut prev = NEUTRAL_SYNAPTIC_MULTIPLIER;
        for step in 0..80 {
            let summary = apply_plasticity_signals(
                &mut store,
                std::slice::from_ref(&sig),
                &cfg,
                now + Duration::minutes(step),
            );
            assert_eq!(summary.signals_applied, 1);
            assert_eq!(summary.ltp_updates, 1);
            let cur = synaptic_edge_multiplier(&store, Some("work"), "passage:c1", "phrase:rust", None);
            assert!(cur >= prev, "step {step}: {cur} < {prev}");
            assert!(cur <= cfg.max_weight);
            assert!(cur <= MAX_SYNAPTIC_MULTIPLIER);
            prev = cur;
        }
        assert!(prev > 2.15, "expected asymptotic approach to max_weight, got {prev}");
        assert_eq!(store.total_ltp_events, 80);
    }

    #[test]
    fn ltd_approaches_min_weight_monotonically_and_never_drops_below_floor() {
        let mut store = SynapticWeightStore::default();
        let cfg = PlasticityConfig::default();
        let now = ts(2026, 12, 1);
        let sig = make_signal(
            "work",
            "passage:c2",
            "phrase:stale",
            PlasticityDirection::Ltd,
            1.0,
            "wrong_citation",
        );

        let mut prev = NEUTRAL_SYNAPTIC_MULTIPLIER;
        for step in 0..80 {
            let summary = apply_plasticity_signals(
                &mut store,
                std::slice::from_ref(&sig),
                &cfg,
                now + Duration::minutes(step),
            );
            assert_eq!(summary.signals_applied, 1);
            assert_eq!(summary.ltd_updates, 1);
            let cur = synaptic_edge_multiplier(&store, Some("work"), "passage:c2", "phrase:stale", None);
            assert!(cur <= prev, "step {step}: {cur} > {prev}");
            assert!(cur >= cfg.min_weight);
            assert!(cur >= MIN_SYNAPTIC_MULTIPLIER);
            prev = cur;
        }
        assert!(prev < 0.28, "expected asymptotic approach to min_weight, got {prev}");
        assert_eq!(store.total_ltd_events, 80);
    }

    #[test]
    fn ebbinghaus_decay_moves_potentiated_and_depressed_halfway_at_half_life() {
        let mut store = SynapticWeightStore::default();
        let cfg = PlasticityConfig {
            decay_half_life_days: 30.0,
            ..PlasticityConfig::default()
        };
        let t0 = ts(2026, 10, 1);
        let (k_hi, a_hi, b_hi) = canonical_synaptic_edge_key("work", "passage:p1", "phrase:a");
        let (k_lo, a_lo, b_lo) = canonical_synaptic_edge_key("work", "passage:p2", "phrase:b");
        store.edges.insert(
            k_hi.clone(),
            SynapticEdgeRecord {
                edge_key: k_hi.clone(),
                node_a: a_hi,
                node_b: b_hi,
                namespace: "work".to_string(),
                multiplier: 1.8,
                ltp_count: 3,
                ltd_count: 0,
                last_updated: t0.to_rfc3339(),
                last_reason: "positive_signal".to_string(),
            },
        );
        store.edges.insert(
            k_lo.clone(),
            SynapticEdgeRecord {
                edge_key: k_lo.clone(),
                node_a: a_lo,
                node_b: b_lo,
                namespace: "work".to_string(),
                multiplier: 0.4,
                ltp_count: 0,
                ltd_count: 3,
                last_updated: t0.to_rfc3339(),
                last_reason: "wrong_citation".to_string(),
            },
        );

        let t1 = t0 + Duration::days(30);
        let decayed = apply_homeostatic_decay(&mut store, &cfg, t1);
        assert_eq!(decayed, 2);
        assert_eq!(store.total_decay_runs, 1);

        let hi_after = store.edges.get(&k_hi).expect("high edge").multiplier;
        let lo_after = store.edges.get(&k_lo).expect("low edge").multiplier;
        assert!((hi_after - 1.4).abs() < 1e-6, "expected 1.4, got {hi_after}");
        assert!((lo_after - 0.7).abs() < 1e-6, "expected 0.7, got {lo_after}");
    }

    #[test]
    fn max_edges_eviction_removes_edges_closest_to_neutral_deterministically() {
        let mut store = SynapticWeightStore::default();
        let cfg = PlasticityConfig {
            max_edges: 2,
            ..PlasticityConfig::default()
        };
        let t0 = ts(2026, 12, 1);
        let signals = vec![
            // Weak signal -> closest to 1.0 (should be evicted)
            make_signal("work", "passage:weak", "phrase:x", PlasticityDirection::Ltp, 0.1, "weak"),
            // Strong LTP -> far from 1.0 (kept)
            make_signal("work", "passage:strong_hi", "phrase:y", PlasticityDirection::Ltp, 1.0, "strong_hi"),
            // Strong LTD -> far from 1.0 (kept)
            make_signal("work", "passage:strong_lo", "phrase:z", PlasticityDirection::Ltd, 1.0, "strong_lo"),
        ];

        let summary = apply_plasticity_signals(&mut store, &signals, &cfg, t0);
        assert_eq!(summary.signals_applied, 3);
        assert_eq!(summary.edges_pruned, 1);
        assert_eq!(summary.total_tracked_edges, 2);
        assert_eq!(store.edges.len(), 2);

        let (weak_key, _, _) = canonical_synaptic_edge_key("work", "passage:weak", "phrase:x");
        let (hi_key, _, _) = canonical_synaptic_edge_key("work", "passage:strong_hi", "phrase:y");
        let (lo_key, _, _) = canonical_synaptic_edge_key("work", "passage:strong_lo", "phrase:z");
        assert!(!store.edges.contains_key(&weak_key));
        assert!(store.edges.contains_key(&hi_key));
        assert!(store.edges.contains_key(&lo_key));
    }

    #[test]
    fn disabled_config_and_invalid_signals_are_handled_safely_with_secret_redaction() {
        let mut store = SynapticWeightStore::default();
        let disabled_cfg = PlasticityConfig {
            enabled: false,
            ..PlasticityConfig::default()
        };
        let now = ts(2026, 12, 5);
        let valid = make_signal("work", "passage:p1", "phrase:a", PlasticityDirection::Ltp, 0.8, "ok");
        let disabled_summary = apply_plasticity_signals(&mut store, &[valid], &disabled_cfg, now);
        assert_eq!(disabled_summary.signals_applied, 0);
        assert!(store.edges.is_empty());
        assert!(!disabled_summary.trace_en.is_empty());
        assert!(!disabled_summary.trace_th.is_empty());

        let fake_secret = format!("sk-{}", "a".repeat(24));
        let mixed_signals = vec![
            make_signal("work", "", "phrase:a", PlasticityDirection::Ltp, 0.5, "empty src"),
            make_signal("work", "phrase:a", "phrase:a", PlasticityDirection::Ltp, 0.5, "self loop"),
            make_signal("work", "passage:p1", "phrase:a", PlasticityDirection::Ltp, 0.0, "zero"),
            make_signal("work", "passage:p1", "phrase:a", PlasticityDirection::Ltp, f64::NAN, "nan"),
            make_signal(
                "work",
                "passage:p1",
                "phrase:a",
                PlasticityDirection::Ltp,
                0.8,
                &format!("token {fake_secret}"),
            ),
        ];
        let cfg = PlasticityConfig::default();
        let summary = apply_plasticity_signals(&mut store, &mixed_signals, &cfg, now);
        assert_eq!(summary.signals_applied, 1);
        let (key, _, _) = canonical_synaptic_edge_key("work", "passage:p1", "phrase:a");
        let rec = store.edges.get(&key).expect("valid edge recorded");
        assert!(!rec.last_reason.contains(&fake_secret));
    }

    #[test]
    fn strict_namespace_isolation_and_fail_closed_scopes() {
        let mut store = SynapticWeightStore::default();
        let cfg = PlasticityConfig::default();
        let now = ts(2026, 12, 10);
        let signals = vec![
            make_signal("work", "passage:p1", "phrase:rust", PlasticityDirection::Ltp, 1.0, "work_ltp"),
            make_signal("secret", "passage:p2", "phrase:vault", PlasticityDirection::Ltd, 1.0, "secret_ltd"),
        ];
        apply_plasticity_signals(&mut store, &signals, &cfg, now);

        // Fail-closed on empty scope list.
        let empty: Vec<String> = Vec::new();
        assert!(
            (synaptic_edge_multiplier(&store, Some("work"), "passage:p1", "phrase:rust", Some(&empty)) - 1.0).abs()
                < 1e-9
        );
        assert!(compute_plasticity_stats_scoped(&store, Some(&empty)).is_err());

        // Scoped to "work" cannot see "secret".
        let work_scopes = vec!["work".to_string()];
        let work_mult = synaptic_edge_multiplier(
            &store,
            Some("work"),
            "passage:p1",
            "phrase:rust",
            Some(&work_scopes),
        );
        assert!(work_mult > 1.2);
        let denied_mult = synaptic_edge_multiplier(
            &store,
            Some("secret"),
            "passage:p2",
            "phrase:vault",
            Some(&work_scopes),
        );
        assert!((denied_mult - 1.0).abs() < 1e-9);
        let none_ns_denied = synaptic_edge_multiplier(
            &store,
            None,
            "passage:p2",
            "phrase:vault",
            Some(&work_scopes),
        );
        assert!((none_ns_denied - 1.0).abs() < 1e-9);

        let stats = compute_plasticity_stats_scoped(&store, Some(&work_scopes))
            .expect("scoped stats for work");
        assert_eq!(stats.total_tracked_edges, 1);
        assert_eq!(stats.potentiated_edges, 1);
        assert_eq!(stats.depressed_edges, 0);
        assert_eq!(stats.top_potentiated.len(), 1);
        assert_eq!(stats.top_potentiated[0].namespace, "work");
        assert!(stats.top_depressed.is_empty());
        assert_eq!(stats.total_ltp_events, 1);
        assert_eq!(stats.total_ltd_events, 0);
    }

    #[test]
    fn extract_feedback_plasticity_signals_respects_namespace_and_unattributed_miss() {
        let graph = HippoDualGraph {
            passages: vec![
                make_passage(
                    "c_good",
                    "work",
                    &[
                        "phrase:d",
                        "phrase:a",
                        "phrase:c",
                        "phrase:b",
                        "phrase:e",
                    ],
                ),
                make_passage("c_bad", "work", &["phrase:stale1", "phrase:stale2"]),
                make_passage("c_foreign", "private", &["phrase:secret"]),
            ],
            ..HippoDualGraph::default()
        };

        let events = vec![
            RetrievalFeedbackEvent {
                id: "fb-1".to_string(),
                timestamp: ts(2026, 12, 11).to_rfc3339(),
                kind: FeedbackKind::UserCorrection,
                query: "how does rust ppr work?".to_string(),
                namespace: "work".to_string(),
                expected_answer: None,
                correct_chunk_ids: vec!["c_good".to_string(), "c_foreign".to_string()],
                wrong_chunk_ids: vec!["c_bad".to_string()],
                bad_answer: None,
                top_score: None,
                agent_id: None,
                note: None,
            },
            RetrievalFeedbackEvent {
                id: "fb-2".to_string(),
                timestamp: ts(2026, 12, 11).to_rfc3339(),
                kind: FeedbackKind::LowConfidenceMiss,
                query: "unattributed miss".to_string(),
                namespace: "work".to_string(),
                expected_answer: None,
                correct_chunk_ids: Vec::new(),
                wrong_chunk_ids: Vec::new(),
                bad_answer: None,
                top_score: Some(0.1),
                agent_id: None,
                note: None,
            },
        ];

        let signals = extract_feedback_plasticity_signals(&graph, &events);
        // 5 passage<->phrase LTP + C(4, 2)=6 phrase<->phrase LTP + 2 passage<->phrase LTD = 13
        assert_eq!(signals.len(), 13);
        assert!(signals.iter().all(|s| s.namespace == "work"));
        assert!(signals
            .iter()
            .all(|s| s.src_id != "passage:c_foreign" && s.dst_id != "phrase:secret"));

        let passage_ltp = signals
            .iter()
            .filter(|s| s.direction == PlasticityDirection::Ltp && s.src_id == "passage:c_good")
            .count();
        let cooc_ltp = signals
            .iter()
            .filter(|s| {
                s.direction == PlasticityDirection::Ltp
                    && s.src_id.starts_with("phrase:")
                    && s.dst_id.starts_with("phrase:")
            })
            .count();
        let passage_ltd = signals
            .iter()
            .filter(|s| s.direction == PlasticityDirection::Ltd && s.src_id == "passage:c_bad")
            .count();
        assert_eq!(passage_ltp, 5);
        assert_eq!(cooc_ltp, 6);
        assert_eq!(passage_ltd, 2);
    }

    #[test]
    fn extract_verification_plasticity_signals_maps_supported_and_flagged_claims() {
        let graph = HippoDualGraph {
            passages: vec![
                make_passage("c_ok", "research", &["phrase:alpha", "phrase:beta"]),
                make_passage("c_bad", "research", &["phrase:gamma"]),
                make_passage("c_other_ns", "work", &["phrase:leak"]),
            ],
            ..HippoDualGraph::default()
        };

        let evidence = vec![
            EvidencePassage {
                index: 1,
                chunk_id: Some("c_ok".to_string()),
                title: Some("OK".to_string()),
                text: "alpha beta".to_string(),
            },
            EvidencePassage {
                index: 2,
                chunk_id: Some("c_bad".to_string()),
                title: Some("Bad".to_string()),
                text: "gamma".to_string(),
            },
            EvidencePassage {
                index: 3,
                chunk_id: Some("c_other_ns".to_string()),
                title: Some("Other".to_string()),
                text: "leak".to_string(),
            },
        ];

        let report = VerificationReport {
            groundedness_score: 0.5,
            citation_precision: 0.5,
            verdict: "review".to_string(),
            total_claims: 3,
            supported_claims: 1,
            partially_supported_claims: 0,
            unsupported_claims: 0,
            misattributed_claims: 1,
            contradicted_claims: 1,
            passages_used: 3,
            claims: vec![
                ClaimVerification {
                    claim_index: 0,
                    claim: "Alpha works.".to_string(),
                    cited_indices: vec![1],
                    status: ClaimStatus::Supported,
                    support_score: 0.95,
                    best_passage_index: Some(1),
                    mismatched_numbers_or_symbols: Vec::new(),
                    contradiction_detail: None,
                    suggested_fix: None,
                },
                ClaimVerification {
                    claim_index: 1,
                    claim: "Gamma contradicts rule.".to_string(),
                    cited_indices: vec![2, 3],
                    status: ClaimStatus::ContradictsRule,
                    support_score: 0.1,
                    best_passage_index: None,
                    mismatched_numbers_or_symbols: Vec::new(),
                    contradiction_detail: Some("rule conflict".to_string()),
                    suggested_fix: None,
                },
                ClaimVerification {
                    claim_index: 2,
                    claim: "Misattributed.".to_string(),
                    cited_indices: vec![2],
                    status: ClaimStatus::MisattributedCitation,
                    support_score: 0.2,
                    best_passage_index: None,
                    mismatched_numbers_or_symbols: Vec::new(),
                    contradiction_detail: None,
                    suggested_fix: None,
                },
            ],
            flagged_claims: Vec::new(),
            latency_ms: 1.5,
        };

        let signals = extract_verification_plasticity_signals(&graph, &report, &evidence, "research");
        // Supported claim -> 2 LTP on c_ok; ContradictsRule -> 1 LTD on c_bad (c_other_ns filtered out!);
        // MisattributedCitation -> 1 LTD on c_bad.
        assert_eq!(signals.len(), 4);
        assert!(signals.iter().all(|s| s.namespace == "research"));
        assert_eq!(
            signals
                .iter()
                .filter(|s| s.direction == PlasticityDirection::Ltp && s.reason == "verifier_supported")
                .count(),
            2
        );
        assert_eq!(
            signals
                .iter()
                .filter(|s| s.direction == PlasticityDirection::Ltd && s.reason == "verifier_contradicted")
                .count(),
            1
        );
        assert_eq!(
            signals
                .iter()
                .filter(|s| s.direction == PlasticityDirection::Ltd && s.reason == "verifier_misattributed")
                .count(),
            1
        );
    }

    #[test]
    fn pipe_delimiter_is_rejected_and_aliased_keys_do_not_collide() {
        use crate::graphrag::hippo::plasticity_types::PlasticityTrainRequest;

        let mut store = SynapticWeightStore::default();
        let cfg = PlasticityConfig::default();
        let now = ts(2026, 12, 12);

        let pipe_signals = vec![
            make_signal("work|evil", "a", "b", PlasticityDirection::Ltp, 1.0, "ok"),
            make_signal("work", "a|x", "b", PlasticityDirection::Ltp, 1.0, "ok"),
            make_signal("work", "a", "b|y", PlasticityDirection::Ltp, 1.0, "ok"),
            make_signal("work", "a", "b", PlasticityDirection::Ltp, 1.0, "bad|reason"),
        ];
        for sig in &pipe_signals {
            assert!(sig.sanitized().is_err());
        }
        let summary = apply_plasticity_signals(&mut store, &pipe_signals, &cfg, now);
        assert_eq!(summary.signals_applied, 0);
        assert!(store.edges.is_empty());

        let bad_req = PlasticityTrainRequest {
            namespace: Some("work|evil".to_string()),
            ..PlasticityTrainRequest::default()
        };
        assert!(bad_req.sanitized().is_err());

        // Defense-in-depth: a forged record with colliding edge_key string but mismatched
        // (namespace, node_a, node_b) must not be returned by lookup_clamped_multiplier.
        store.edges.insert(
            "ns|a|b|c".to_string(),
            SynapticEdgeRecord {
                edge_key: "ns|a|b|c".to_string(),
                node_a: "a|b".to_string(),
                node_b: "c".to_string(),
                namespace: "ns".to_string(),
                multiplier: 2.0,
                ltp_count: 5,
                ltd_count: 0,
                last_updated: now.to_rfc3339(),
                last_reason: "forged".to_string(),
            },
        );
        let mult = synaptic_edge_multiplier(&store, Some("ns"), "a", "b|c", None);
        assert!((mult - NEUTRAL_SYNAPTIC_MULTIPLIER).abs() < 1e-9);
    }

    #[test]
    fn apply_homeostatic_decay_is_noop_when_disabled() {
        let mut store = SynapticWeightStore::default();
        let t0 = ts(2026, 10, 1);
        let (k1, a1, b1) = canonical_synaptic_edge_key("work", "passage:p1", "phrase:a");
        let (k2, a2, b2) = canonical_synaptic_edge_key("work", "passage:p2", "phrase:b");
        store.edges.insert(
            k1.clone(),
            SynapticEdgeRecord {
                edge_key: k1.clone(),
                node_a: a1,
                node_b: b1,
                namespace: "work".to_string(),
                multiplier: 1.8,
                ltp_count: 2,
                ltd_count: 0,
                last_updated: t0.to_rfc3339(),
                last_reason: "positive_signal".to_string(),
            },
        );
        store.edges.insert(
            k2.clone(),
            SynapticEdgeRecord {
                edge_key: k2.clone(),
                node_a: a2,
                node_b: b2,
                namespace: "work".to_string(),
                multiplier: 0.4,
                ltp_count: 0,
                ltd_count: 2,
                last_updated: t0.to_rfc3339(),
                last_reason: "wrong_citation".to_string(),
            },
        );

        let disabled_cfg = PlasticityConfig {
            enabled: false,
            max_edges: 1,
            ..PlasticityConfig::default()
        };
        let decayed = apply_homeostatic_decay(&mut store, &disabled_cfg, t0 + Duration::days(60));
        assert_eq!(decayed, 0);
        assert_eq!(store.total_decay_runs, 0);
        assert_eq!(store.edges.len(), 2);
        assert!((store.edges.get(&k1).expect("edge 1").multiplier - 1.8).abs() < 1e-9);
        assert!((store.edges.get(&k2).expect("edge 2").multiplier - 0.4).abs() < 1e-9);
    }
}
