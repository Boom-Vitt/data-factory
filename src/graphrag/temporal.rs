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
use std::collections::{HashMap, HashSet, VecDeque};

use crate::brain::types::{
    GraphClaim, GraphCommunity, GraphEdge, GraphEntity, KnowledgeGraphSnapshot,
};

/// Window (in seconds) within which two explicitly contradicting edges neither clearly
/// postdate the other and are therefore marked `Disputed` (strictly less than 24 hours).
const DISPUTE_WINDOW_SECS: i64 = 24 * 60 * 60;

/// Upper bound on emitted `BeliefContradiction` dispute records to prevent O(N^2) blowup
/// on simultaneous or undated hub graphs while still marking all conflicting facts `Disputed`.
const MAX_DISPUTE_RECORDS: usize = 1024;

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

fn is_parsed_fact_valid_at(
    valid_from: Option<DateTime<Utc>>,
    valid_to: Option<DateTime<Utc>>,
    as_of: DateTime<Utc>,
) -> bool {
    if valid_from.is_some_and(|vf| vf > as_of) {
        return false;
    }
    if valid_to.is_some_and(|vt| as_of >= vt) {
        return false;
    }
    true
}

fn is_fact_valid_at(fact: &TemporalFact, as_of: DateTime<Utc>) -> bool {
    is_parsed_fact_valid_at(
        parse_fact_ts(&fact.valid_from),
        fact.valid_to.as_deref().and_then(parse_fact_ts),
        as_of,
    )
}

#[derive(Default)]
struct TimeBucket {
    undated: Vec<usize>,
    dated: Vec<(DateTime<Utc>, usize)>,
    undated_disputed: bool,
    // Lazily allocated only after `MAX_DISPUTE_RECORDS` to mark dated slices in O(N) total.
    dated_next_unmarked: Vec<usize>,
}

impl TimeBucket {
    fn push(&mut self, idx: usize, ts: Option<DateTime<Utc>>) {
        match ts {
            Some(dt) => self.dated.push((dt, idx)),
            None => self.undated.push(idx),
        }
    }

    fn sort(&mut self) {
        self.dated.sort_unstable();
    }

    fn mark_undated_disputed(&mut self, sink: &mut ResolutionSink) {
        if self.undated_disputed {
            return;
        }
        for &a_idx in &self.undated {
            sink.mark_disputed(a_idx);
        }
        self.undated_disputed = true;
    }

    fn find_next_unmarked(&mut self, mut i: usize) -> usize {
        let n = self.dated_next_unmarked.len();
        let mut root = i;
        while root < n && self.dated_next_unmarked[root] != root {
            root = self.dated_next_unmarked[root];
        }
        while i < root {
            let next = self.dated_next_unmarked[i];
            self.dated_next_unmarked[i] = root;
            i = next;
        }
        root
    }

    fn mark_dated_range_disputed(&mut self, lo: usize, hi: usize, sink: &mut ResolutionSink) {
        if lo >= hi {
            return;
        }
        if self.dated_next_unmarked.is_empty() {
            self.dated_next_unmarked = (0..self.dated.len()).collect();
        }
        let mut i = self.find_next_unmarked(lo);
        while i < hi {
            sink.mark_disputed(self.dated[i].1);
            self.dated_next_unmarked[i] = i + 1;
            i = self.find_next_unmarked(i + 1);
        }
    }
}

struct ResolutionSink {
    best_supersede: Vec<Option<SupersedeCandidate>>,
    disputed_edges: Vec<bool>,
    dispute_list: Vec<DisputeCandidate>,
    seen_dispute_pairs: HashSet<(usize, usize)>,
}

impl ResolutionSink {
    fn new(len: usize) -> Self {
        let mut best_supersede = Vec::with_capacity(len);
        best_supersede.resize_with(len, || None);
        Self {
            best_supersede,
            disputed_edges: vec![false; len],
            dispute_list: Vec::new(),
            seen_dispute_pairs: HashSet::new(),
        }
    }

    #[inline]
    fn dispute_cap_reached(&self) -> bool {
        self.dispute_list.len() >= MAX_DISPUTE_RECORDS
    }

    #[inline]
    fn mark_disputed(&mut self, idx: usize) {
        self.disputed_edges[idx] = true;
    }

    fn consider_supersede(
        &mut self,
        metas: &[EdgeMeta<'_>],
        older_idx: usize,
        cand: SupersedeCandidate,
    ) {
        let replace = match &self.best_supersede[older_idx] {
            None => true,
            Some(cur) => {
                let cand_meta = &metas[cand.newer_idx];
                let cur_meta = &metas[cur.newer_idx];
                (cand_meta.valid_from_ts, cand_meta.edge.id.as_str())
                    < (cur_meta.valid_from_ts, cur_meta.edge.id.as_str())
            }
        };
        if replace {
            self.best_supersede[older_idx] = Some(cand);
        }
    }

    fn push_dispute(&mut self, dispute: DisputeCandidate) {
        self.disputed_edges[dispute.older_idx] = true;
        self.disputed_edges[dispute.newer_idx] = true;
        if self.dispute_list.len() >= MAX_DISPUTE_RECORDS {
            return;
        }
        let pair_key = (
            dispute.older_idx.min(dispute.newer_idx),
            dispute.older_idx.max(dispute.newer_idx),
        );
        if self.seen_dispute_pairs.insert(pair_key) {
            self.dispute_list.push(dispute);
        }
    }
}

#[derive(Default)]
struct AcNode {
    next: Vec<(u8, usize)>,
    fail: usize,
    outputs: Vec<usize>,
    dict_link: usize,
}

impl AcNode {
    fn child(&self, b: u8) -> Option<usize> {
        self.next
            .binary_search_by_key(&b, |&(k, _)| k)
            .ok()
            .map(|pos| self.next[pos].1)
    }

    fn insert_child(&mut self, b: u8, next_state: usize) {
        match self.next.binary_search_by_key(&b, |&(k, _)| k) {
            Ok(pos) => self.next[pos].1 = next_state,
            Err(pos) => self.next.insert(pos, (b, next_state)),
        }
    }
}

/// Compact byte-level Aho-Corasick automaton for matching entity target needles
/// against evidence text in `O(|evidence| + matches)` time on high-degree hub subjects.
struct NeedleAutomaton {
    nodes: Vec<AcNode>,
}

impl NeedleAutomaton {
    fn build(target_needles: &[&[String]]) -> Self {
        let mut nodes = vec![AcNode::default()];
        for (target_slot, needles) in target_needles.iter().enumerate() {
            for needle in *needles {
                if needle.is_empty() {
                    continue;
                }
                let mut state = 0usize;
                for &b in needle.as_bytes() {
                    if let Some(next_state) = nodes[state].child(b) {
                        state = next_state;
                    } else {
                        let next_state = nodes.len();
                        nodes.push(AcNode::default());
                        nodes[state].insert_child(b, next_state);
                        state = next_state;
                    }
                }
                if !nodes[state].outputs.contains(&target_slot) {
                    nodes[state].outputs.push(target_slot);
                }
            }
        }

        let mut queue = VecDeque::new();
        let root_children: Vec<(u8, usize)> = nodes[0].next.clone();
        for (_, child) in root_children {
            nodes[child].fail = 0;
            nodes[child].dict_link = 0;
            queue.push_back(child);
        }

        while let Some(u) = queue.pop_front() {
            let children: Vec<(u8, usize)> = nodes[u].next.clone();
            let u_fail = nodes[u].fail;
            for (b, v) in children {
                let mut f = u_fail;
                while f != 0 && nodes[f].child(b).is_none() {
                    f = nodes[f].fail;
                }
                let v_fail = nodes[f].child(b).unwrap_or(0);
                nodes[v].fail = v_fail;
                nodes[v].dict_link = if !nodes[v_fail].outputs.is_empty() {
                    v_fail
                } else {
                    nodes[v_fail].dict_link
                };
                queue.push_back(v);
            }
        }

        Self { nodes }
    }

    fn find_matching_targets(
        &self,
        haystack: &str,
        matched: &mut Vec<usize>,
        seen_stamp: &mut [usize],
        state_seen_stamp: &mut [u32],
        stamp: usize,
        state_stamp: u32,
    ) {
        matched.clear();
        if haystack.is_empty() || self.nodes.len() <= 1 {
            return;
        }
        let mut state = 0usize;
        for &b in haystack.as_bytes() {
            while state != 0 && self.nodes[state].child(b).is_none() {
                state = self.nodes[state].fail;
            }
            state = self.nodes[state].child(b).unwrap_or(0);

            let mut out_state = if !self.nodes[state].outputs.is_empty() {
                state
            } else {
                self.nodes[state].dict_link
            };
            while out_state != 0 {
                if state_seen_stamp[out_state] == state_stamp {
                    break;
                }
                state_seen_stamp[out_state] = state_stamp;
                for &slot in &self.nodes[out_state].outputs {
                    if seen_stamp[slot] != stamp {
                        seen_stamp[slot] = stamp;
                        matched.push(slot);
                    }
                }
                out_state = self.nodes[out_state].dict_link;
            }
        }
    }
}

struct RsTargetSummary<'a> {
    undated_first_target: Option<&'a str>,
    undated_has_two_targets: bool,
    dated_first: Option<(DateTime<Utc>, &'a str)>,
    dated_second_distinct: Option<DateTime<Utc>>,
}

impl<'a> RsTargetSummary<'a> {
    fn from_bucket(bucket: &TimeBucket, metas: &[EdgeMeta<'a>]) -> Self {
        let mut undated_first_target: Option<&'a str> = None;
        let mut undated_has_two_targets = false;
        for &idx in &bucket.undated {
            let tid = metas[idx].edge.target_id.as_str();
            match undated_first_target {
                None => undated_first_target = Some(tid),
                Some(first) if first != tid => {
                    undated_has_two_targets = true;
                    break;
                }
                Some(_) => {}
            }
        }

        let mut dated_first: Option<(DateTime<Utc>, &'a str)> = None;
        let mut dated_second_distinct: Option<DateTime<Utc>> = None;
        for &(ts, idx) in &bucket.dated {
            let tid = metas[idx].edge.target_id.as_str();
            match dated_first {
                None => dated_first = Some((ts, tid)),
                Some((_, first_tid)) if first_tid != tid => {
                    dated_second_distinct = Some(ts);
                    break;
                }
                Some(_) => {}
            }
        }

        Self {
            undated_first_target,
            undated_has_two_targets,
            dated_first,
            dated_second_distinct,
        }
    }

    fn has_eligible_other_target(&self, b_target: &str, b_ts: Option<DateTime<Utc>>) -> bool {
        if self.undated_has_two_targets
            || self.undated_first_target.is_some_and(|t0| t0 != b_target)
        {
            return true;
        }
        if let Some((ts0, t0)) = self.dated_first {
            if t0 != b_target {
                return compare_edge_times(Some(ts0), b_ts) != TemporalOrder::APostdatesB;
            }
            if let Some(ts1) = self.dated_second_distinct {
                return compare_edge_times(Some(ts1), b_ts) != TemporalOrder::APostdatesB;
            }
        }
        false
    }
}

fn apply_bucket_for_trigger(
    bucket: &mut TimeBucket,
    b: &EdgeMeta<'_>,
    family: &'static str,
    b_target_name: &str,
    metas: &[EdgeMeta<'_>],
    sink: &mut ResolutionSink,
) -> bool {
    let mut any_matched = false;

    if !bucket.undated.is_empty() {
        any_matched = true;
        if sink.dispute_cap_reached() {
            sink.mark_disputed(b.idx);
            bucket.mark_undated_disputed(sink);
        } else {
            let mut hit_cap = false;
            for &a_idx in &bucket.undated {
                sink.push_dispute(DisputeCandidate {
                    older_idx: a_idx,
                    newer_idx: b.idx,
                    family,
                    newer_target_name: b_target_name.to_string(),
                });
                if sink.dispute_cap_reached() {
                    hit_cap = true;
                    break;
                }
            }
            if hit_cap {
                bucket.mark_undated_disputed(sink);
            }
        }
    }

    match b.valid_from_ts {
        None => {
            if !bucket.dated.is_empty() {
                any_matched = true;
                if sink.dispute_cap_reached() {
                    sink.mark_disputed(b.idx);
                    bucket.mark_dated_range_disputed(0, bucket.dated.len(), sink);
                } else {
                    let len = bucket.dated.len();
                    let mut hit_cap_at = None;
                    for (pos, &(_, a_idx)) in bucket.dated.iter().enumerate() {
                        sink.push_dispute(DisputeCandidate {
                            older_idx: a_idx,
                            newer_idx: b.idx,
                            family,
                            newer_target_name: b_target_name.to_string(),
                        });
                        if sink.dispute_cap_reached() {
                            hit_cap_at = Some(pos + 1);
                            break;
                        }
                    }
                    if let Some(start) = hit_cap_at {
                        bucket.mark_dated_range_disputed(start, len, sink);
                    }
                }
            }
        }
        Some(tb) => {
            let sup_end = bucket.dated.partition_point(|&(ta, _)| {
                compare_edge_times(Some(ta), Some(tb)) == TemporalOrder::BPostdatesA
            });
            let disp_end = bucket.dated.partition_point(|&(ta, _)| {
                compare_edge_times(Some(ta), Some(tb)) != TemporalOrder::APostdatesB
            });
            if disp_end > 0 {
                any_matched = true;
            }
            for &(_, a_idx) in &bucket.dated[..sup_end] {
                sink.consider_supersede(
                    metas,
                    a_idx,
                    SupersedeCandidate {
                        newer_idx: b.idx,
                        family,
                        newer_target_name: b_target_name.to_string(),
                        valid_to: b.valid_from_str.clone(),
                    },
                );
            }
            if sup_end < disp_end {
                if sink.dispute_cap_reached() {
                    sink.mark_disputed(b.idx);
                    bucket.mark_dated_range_disputed(sup_end, disp_end, sink);
                } else {
                    let mut hit_cap_at = None;
                    for (offset, &(_, a_idx)) in
                        bucket.dated[sup_end..disp_end].iter().enumerate()
                    {
                        sink.push_dispute(DisputeCandidate {
                            older_idx: a_idx,
                            newer_idx: b.idx,
                            family,
                            newer_target_name: b_target_name.to_string(),
                        });
                        if sink.dispute_cap_reached() {
                            hit_cap_at = Some(sup_end + offset + 1);
                            break;
                        }
                    }
                    if let Some(start) = hit_cap_at {
                        bucket.mark_dated_range_disputed(start, disp_end, sink);
                    }
                }
            }
        }
    }

    any_matched
}

#[derive(Default)]
struct KeyDiversity<'a> {
    any_unfiltered: bool,
    first_key: Option<&'a str>,
    has_two_keys: bool,
}

impl<'a> KeyDiversity<'a> {
    fn add_key(&mut self, key: Option<&'a str>) {
        match key {
            None => self.any_unfiltered = true,
            Some(k) => match self.first_key {
                None => self.first_key = Some(k),
                Some(first) if first != k => self.has_two_keys = true,
                Some(_) => {}
            },
        }
    }

    fn has_other_than(&self, excluded: Option<&str>) -> bool {
        match excluded {
            None => self.any_unfiltered || self.first_key.is_some(),
            Some(k) => {
                self.any_unfiltered
                    || self.has_two_keys
                    || self.first_key.is_some_and(|first| first != k)
            }
        }
    }
}

struct FilteredDisputeTrigger<'a> {
    b_idx: usize,
    exclude_key: Option<&'a str>,
    newer_target_name: &'a str,
}

fn resolve_filtered_disputes<'meta, 'trig, FItemKey, FFamily>(
    bucket: &TimeBucket,
    triggers: &[FilteredDisputeTrigger<'trig>],
    metas: &[EdgeMeta<'meta>],
    item_key: FItemKey,
    family_for_older: FFamily,
    sink: &mut ResolutionSink,
) where
    FItemKey: Fn(usize) -> &'meta str,
    FFamily: Fn(usize) -> &'static str,
{
    if (bucket.undated.is_empty() && bucket.dated.is_empty()) || triggers.is_empty() {
        return;
    }

    // 1. Undated bucket items vs all triggers.
    if !bucket.undated.is_empty() {
        let mut undated_item_div = KeyDiversity::default();
        for &a_idx in &bucket.undated {
            undated_item_div.add_key(Some(item_key(a_idx)));
        }
        let mut all_trigger_div = KeyDiversity::default();
        for t in triggers {
            all_trigger_div.add_key(t.exclude_key);
        }

        if !sink.dispute_cap_reached() {
            'undated_pairs: for t in triggers {
                if !undated_item_div.has_other_than(t.exclude_key) {
                    continue;
                }
                for &a_idx in &bucket.undated {
                    if t.exclude_key.is_some_and(|k| k == item_key(a_idx)) {
                        continue;
                    }
                    sink.push_dispute(DisputeCandidate {
                        older_idx: a_idx,
                        newer_idx: t.b_idx,
                        family: family_for_older(a_idx),
                        newer_target_name: t.newer_target_name.to_string(),
                    });
                    if sink.dispute_cap_reached() {
                        break 'undated_pairs;
                    }
                }
            }
        }

        if sink.dispute_cap_reached() {
            for &a_idx in &bucket.undated {
                if all_trigger_div.has_other_than(Some(item_key(a_idx))) {
                    sink.mark_disputed(a_idx);
                }
            }
            for t in triggers {
                if undated_item_div.has_other_than(t.exclude_key) {
                    sink.mark_disputed(t.b_idx);
                }
            }
        }
    }

    if bucket.dated.is_empty() {
        return;
    }

    let mut undated_triggers: Vec<&FilteredDisputeTrigger<'trig>> = Vec::new();
    let mut dated_triggers: Vec<(DateTime<Utc>, &FilteredDisputeTrigger<'trig>)> = Vec::new();
    for t in triggers {
        match metas[t.b_idx].valid_from_ts {
            None => undated_triggers.push(t),
            Some(tb) => dated_triggers.push((tb, t)),
        }
    }

    // 2. Undated triggers vs all dated bucket items.
    if !undated_triggers.is_empty() {
        let mut dated_item_div = KeyDiversity::default();
        for &(_, a_idx) in &bucket.dated {
            dated_item_div.add_key(Some(item_key(a_idx)));
        }
        let mut undated_trig_div = KeyDiversity::default();
        for t in &undated_triggers {
            undated_trig_div.add_key(t.exclude_key);
        }

        if !sink.dispute_cap_reached() {
            'undated_trig_pairs: for t in &undated_triggers {
                if !dated_item_div.has_other_than(t.exclude_key) {
                    continue;
                }
                for &(_, a_idx) in &bucket.dated {
                    if t.exclude_key.is_some_and(|k| k == item_key(a_idx)) {
                        continue;
                    }
                    sink.push_dispute(DisputeCandidate {
                        older_idx: a_idx,
                        newer_idx: t.b_idx,
                        family: family_for_older(a_idx),
                        newer_target_name: t.newer_target_name.to_string(),
                    });
                    if sink.dispute_cap_reached() {
                        break 'undated_trig_pairs;
                    }
                }
            }
        }

        if sink.dispute_cap_reached() {
            for &(_, a_idx) in &bucket.dated {
                if undated_trig_div.has_other_than(Some(item_key(a_idx))) {
                    sink.mark_disputed(a_idx);
                }
            }
            for t in &undated_triggers {
                if dated_item_div.has_other_than(t.exclude_key) {
                    sink.mark_disputed(t.b_idx);
                }
            }
        }
    }

    // 3. Dated triggers vs dated bucket items within the 24h dispute window.
    if dated_triggers.is_empty() {
        return;
    }
    dated_triggers.sort_by(|&(ta, tx), &(tb, ty)| {
        ta.cmp(&tb)
            .then_with(|| metas[tx.b_idx].edge.id.cmp(&metas[ty.b_idx].edge.id))
    });

    if !sink.dispute_cap_reached() {
        let mut lo = 0usize;
        let mut hi = 0usize;
        let mut window_key_counts: HashMap<&'meta str, usize> = HashMap::new();

        'dated_pairs: for &(tb, t) in &dated_triggers {
            while hi < bucket.dated.len()
                && compare_edge_times(Some(bucket.dated[hi].0), Some(tb))
                    != TemporalOrder::APostdatesB
            {
                *window_key_counts
                    .entry(item_key(bucket.dated[hi].1))
                    .or_insert(0) += 1;
                hi += 1;
            }
            while lo < hi
                && compare_edge_times(Some(bucket.dated[lo].0), Some(tb))
                    == TemporalOrder::BPostdatesA
            {
                let k = item_key(bucket.dated[lo].1);
                if let Some(cnt) = window_key_counts.get_mut(k) {
                    *cnt -= 1;
                    if *cnt == 0 {
                        window_key_counts.remove(k);
                    }
                }
                lo += 1;
            }

            let window_len = hi - lo;
            let has_conflict = match t.exclude_key {
                None => window_len > 0,
                Some(k) => window_len > window_key_counts.get(k).copied().unwrap_or(0),
            };
            if !has_conflict {
                continue;
            }

            for &(_, a_idx) in &bucket.dated[lo..hi] {
                if t.exclude_key.is_some_and(|k| k == item_key(a_idx)) {
                    continue;
                }
                sink.push_dispute(DisputeCandidate {
                    older_idx: a_idx,
                    newer_idx: t.b_idx,
                    family: family_for_older(a_idx),
                    newer_target_name: t.newer_target_name.to_string(),
                });
                if sink.dispute_cap_reached() {
                    break 'dated_pairs;
                }
            }
        }
    }

    if sink.dispute_cap_reached() {
        // O(N + M) sliding-window pass 1: mark every conflicting dated trigger.
        let mut lo = 0usize;
        let mut hi = 0usize;
        let mut window_key_counts: HashMap<&'meta str, usize> = HashMap::new();
        for &(tb, t) in &dated_triggers {
            while hi < bucket.dated.len()
                && compare_edge_times(Some(bucket.dated[hi].0), Some(tb))
                    != TemporalOrder::APostdatesB
            {
                *window_key_counts
                    .entry(item_key(bucket.dated[hi].1))
                    .or_insert(0) += 1;
                hi += 1;
            }
            while lo < hi
                && compare_edge_times(Some(bucket.dated[lo].0), Some(tb))
                    == TemporalOrder::BPostdatesA
            {
                let k = item_key(bucket.dated[lo].1);
                if let Some(cnt) = window_key_counts.get_mut(k) {
                    *cnt -= 1;
                    if *cnt == 0 {
                        window_key_counts.remove(k);
                    }
                }
                lo += 1;
            }
            let window_len = hi - lo;
            let has_conflict = match t.exclude_key {
                None => window_len > 0,
                Some(k) => window_len > window_key_counts.get(k).copied().unwrap_or(0),
            };
            if has_conflict {
                sink.mark_disputed(t.b_idx);
            }
        }

        // O(N + M) sliding-window pass 2: mark every conflicting dated bucket item.
        let mut t_lo = 0usize;
        let mut t_hi = 0usize;
        let mut unfiltered_count = 0usize;
        let mut filtered_count = 0usize;
        let mut trig_key_counts: HashMap<&'trig str, usize> = HashMap::new();
        for &(ta, a_idx) in &bucket.dated {
            while t_hi < dated_triggers.len()
                && compare_edge_times(Some(ta), Some(dated_triggers[t_hi].0))
                    != TemporalOrder::BPostdatesA
            {
                match dated_triggers[t_hi].1.exclude_key {
                    None => unfiltered_count += 1,
                    Some(k) => {
                        filtered_count += 1;
                        *trig_key_counts.entry(k).or_insert(0) += 1;
                    }
                }
                t_hi += 1;
            }
            while t_lo < t_hi
                && compare_edge_times(Some(ta), Some(dated_triggers[t_lo].0))
                    == TemporalOrder::APostdatesB
            {
                match dated_triggers[t_lo].1.exclude_key {
                    None => unfiltered_count -= 1,
                    Some(k) => {
                        filtered_count -= 1;
                        if let Some(cnt) = trig_key_counts.get_mut(k) {
                            *cnt -= 1;
                            if *cnt == 0 {
                                trig_key_counts.remove(k);
                            }
                        }
                    }
                }
                t_lo += 1;
            }
            let ak = item_key(a_idx);
            if unfiltered_count > 0
                || filtered_count > trig_key_counts.get(ak).copied().unwrap_or(0)
            {
                sink.mark_disputed(a_idx);
            }
        }
    }
}

fn resolve_unnamed_dated_supersedes(
    bucket: &TimeBucket,
    trigger_indices: &mut [usize],
    family: &'static str,
    metas: &[EdgeMeta<'_>],
    facts: &[TemporalFact],
    sink: &mut ResolutionSink,
) {
    if bucket.dated.is_empty() || trigger_indices.is_empty() {
        return;
    }

    trigger_indices.sort_by(|&x, &y| {
        metas[x]
            .valid_from_ts
            .cmp(&metas[y].valid_from_ts)
            .then_with(|| metas[x].edge.id.cmp(&metas[y].edge.id))
    });

    // suffix_second[i] is the earliest index j > i with a different target_id than trigger_indices[i].
    let mut suffix_second: Vec<Option<usize>> = vec![None; trigger_indices.len()];
    for i in (0..trigger_indices.len().saturating_sub(1)).rev() {
        if metas[trigger_indices[i + 1]].edge.target_id != metas[trigger_indices[i]].edge.target_id
        {
            suffix_second[i] = Some(i + 1);
        } else {
            suffix_second[i] = suffix_second[i + 1];
        }
    }

    let mut ptr = 0usize;
    for &(ta, a_idx) in &bucket.dated {
        while ptr < trigger_indices.len()
            && compare_edge_times(Some(ta), metas[trigger_indices[ptr]].valid_from_ts)
                != TemporalOrder::BPostdatesA
        {
            ptr += 1;
        }
        if ptr >= trigger_indices.len() {
            break;
        }

        let a_target = metas[a_idx].edge.target_id.as_str();
        let winner_pos = if metas[trigger_indices[ptr]].edge.target_id.as_str() != a_target {
            Some(ptr)
        } else {
            suffix_second[ptr]
        };

        if let Some(pos) = winner_pos {
            let b_idx = trigger_indices[pos];
            sink.consider_supersede(
                metas,
                a_idx,
                SupersedeCandidate {
                    newer_idx: b_idx,
                    family,
                    newer_target_name: facts[b_idx].target_name.clone(),
                    valid_to: metas[b_idx].valid_from_str.clone(),
                },
            );
        }
    }
}

fn resolve_same_target_family(
    bucket: &mut TimeBucket,
    trigger_indices: &[usize],
    family: &'static str,
    metas: &[EdgeMeta<'_>],
    facts: &[TemporalFact],
    sink: &mut ResolutionSink,
) {
    if (bucket.undated.is_empty() && bucket.dated.is_empty()) || trigger_indices.is_empty() {
        return;
    }

    let mut dated_triggers: Vec<usize> = Vec::new();
    for &b_idx in trigger_indices {
        let b = &metas[b_idx];
        let b_target_name = &facts[b_idx].target_name;

        if !bucket.undated.is_empty() {
            if sink.dispute_cap_reached() {
                sink.mark_disputed(b_idx);
                bucket.mark_undated_disputed(sink);
            } else {
                let mut hit_cap = false;
                for &a_idx in &bucket.undated {
                    sink.push_dispute(DisputeCandidate {
                        older_idx: a_idx,
                        newer_idx: b_idx,
                        family,
                        newer_target_name: b_target_name.clone(),
                    });
                    if sink.dispute_cap_reached() {
                        hit_cap = true;
                        break;
                    }
                }
                if hit_cap {
                    bucket.mark_undated_disputed(sink);
                }
            }
        }

        match b.valid_from_ts {
            None => {
                if !bucket.dated.is_empty() {
                    if sink.dispute_cap_reached() {
                        sink.mark_disputed(b_idx);
                        bucket.mark_dated_range_disputed(0, bucket.dated.len(), sink);
                    } else {
                        let len = bucket.dated.len();
                        let mut hit_cap_at = None;
                        for (pos, &(_, a_idx)) in bucket.dated.iter().enumerate() {
                            sink.push_dispute(DisputeCandidate {
                                older_idx: a_idx,
                                newer_idx: b_idx,
                                family,
                                newer_target_name: b_target_name.clone(),
                            });
                            if sink.dispute_cap_reached() {
                                hit_cap_at = Some(pos + 1);
                                break;
                            }
                        }
                        if let Some(start) = hit_cap_at {
                            bucket.mark_dated_range_disputed(start, len, sink);
                        }
                    }
                }
            }
            Some(tb) => {
                dated_triggers.push(b_idx);
                let sup_end = bucket.dated.partition_point(|&(ta, _)| {
                    compare_edge_times(Some(ta), Some(tb)) == TemporalOrder::BPostdatesA
                });
                let disp_end = bucket.dated.partition_point(|&(ta, _)| {
                    compare_edge_times(Some(ta), Some(tb)) != TemporalOrder::APostdatesB
                });
                if sup_end < disp_end {
                    if sink.dispute_cap_reached() {
                        sink.mark_disputed(b_idx);
                        bucket.mark_dated_range_disputed(sup_end, disp_end, sink);
                    } else {
                        let mut hit_cap_at = None;
                        for (offset, &(_, a_idx)) in
                            bucket.dated[sup_end..disp_end].iter().enumerate()
                        {
                            sink.push_dispute(DisputeCandidate {
                                older_idx: a_idx,
                                newer_idx: b_idx,
                                family,
                                newer_target_name: b_target_name.clone(),
                            });
                            if sink.dispute_cap_reached() {
                                hit_cap_at = Some(sup_end + offset + 1);
                                break;
                            }
                        }
                        if let Some(start) = hit_cap_at {
                            bucket.mark_dated_range_disputed(start, disp_end, sink);
                        }
                    }
                }
            }
        }
    }

    if bucket.dated.is_empty() || dated_triggers.is_empty() {
        return;
    }

    dated_triggers.sort_by(|&x, &y| {
        metas[x]
            .valid_from_ts
            .cmp(&metas[y].valid_from_ts)
            .then_with(|| metas[x].edge.id.cmp(&metas[y].edge.id))
    });

    let mut ptr = 0usize;
    for &(ta, a_idx) in &bucket.dated {
        while ptr < dated_triggers.len()
            && compare_edge_times(Some(ta), metas[dated_triggers[ptr]].valid_from_ts)
                != TemporalOrder::BPostdatesA
        {
            ptr += 1;
        }
        if ptr >= dated_triggers.len() {
            break;
        }
        let b_idx = dated_triggers[ptr];
        sink.consider_supersede(
            metas,
            a_idx,
            SupersedeCandidate {
                newer_idx: b_idx,
                family,
                newer_target_name: facts[b_idx].target_name.clone(),
                valid_to: metas[b_idx].valid_from_str.clone(),
            },
        );
    }
}

#[derive(Default)]
struct FamilyBuckets {
    rs: TimeBucket,
    own: TimeBucket,
}

#[derive(Default)]
struct FamilyTriggers {
    rs: Vec<usize>,
    own: Vec<usize>,
}

struct Pass2Trigger {
    b_idx: usize,
    require_diff_source: bool,
    new_target_name: String,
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
    let mut assertive_by_target: HashMap<&str, TimeBucket> = HashMap::new();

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
        if is_assertive_relation(&norm_rel) && matches!(family, Some("runtime_stack" | "ownership"))
        {
            assertive_by_target
                .entry(edge.target_id.as_str())
                .or_default()
                .push(idx, valid_from_ts);
        }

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

    let mut sink = ResolutionSink::new(metas.len());
    let mut needles_cache: HashMap<&str, Vec<String>> = HashMap::new();

    // Pass 1: Same-subject supersede and contradiction detection (`O(E log E)` per hub).
    for edges_of_subject in by_source.values() {
        let mut pass1a_triggers: Vec<usize> = Vec::new();
        let mut pass1b_triggers: HashMap<&str, FamilyTriggers> = HashMap::new();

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

            if b_is_explicit || b_is_evidence_trigger {
                pass1a_triggers.push(b_idx);
            }

            if b_is_deprecated || b.norm_rel == "REPLACED_BY" {
                let entry = pass1b_triggers
                    .entry(b.edge.target_id.as_str())
                    .or_default();
                entry.rs.push(b_idx);
                entry.own.push(b_idx);
            } else if b.has_self_negation_phrase {
                match b.family {
                    Some("runtime_stack") => {
                        pass1b_triggers
                            .entry(b.edge.target_id.as_str())
                            .or_default()
                            .rs
                            .push(b_idx);
                    }
                    Some("ownership") => {
                        pass1b_triggers
                            .entry(b.edge.target_id.as_str())
                            .or_default()
                            .own
                            .push(b_idx);
                    }
                    _ => {}
                }
            }
        }

        if pass1a_triggers.is_empty() && pass1b_triggers.is_empty() {
            continue;
        }

        // 1a. Same subject, different target.
        if !pass1a_triggers.is_empty() {
            let mut rs_bucket = TimeBucket::default();
            let mut own_bucket = TimeBucket::default();
            let mut targets: Vec<&str> = Vec::new();
            let mut target_slot_by_id: HashMap<&str, usize> = HashMap::new();
            let mut per_target_rs: Vec<TimeBucket> = Vec::new();
            let mut per_target_own: Vec<TimeBucket> = Vec::new();

            for &a_idx in edges_of_subject {
                let a = &metas[a_idx];
                if !is_assertive_relation(&a.norm_rel) {
                    continue;
                }
                let family = match a.family {
                    Some(f @ ("runtime_stack" | "ownership")) => f,
                    _ => continue,
                };
                let tid = a.edge.target_id.as_str();
                let slot = *target_slot_by_id.entry(tid).or_insert_with(|| {
                    let s = targets.len();
                    targets.push(tid);
                    per_target_rs.push(TimeBucket::default());
                    per_target_own.push(TimeBucket::default());
                    s
                });
                if family == "runtime_stack" {
                    rs_bucket.push(a_idx, a.valid_from_ts);
                    per_target_rs[slot].push(a_idx, a.valid_from_ts);
                } else {
                    own_bucket.push(a_idx, a.valid_from_ts);
                    per_target_own[slot].push(a_idx, a.valid_from_ts);
                }
            }

            if !targets.is_empty() {
                rs_bucket.sort();
                own_bucket.sort();
                for bucket in &mut per_target_rs {
                    bucket.sort();
                }
                for bucket in &mut per_target_own {
                    bucket.sort();
                }

                let rs_summary = RsTargetSummary::from_bucket(&rs_bucket, &metas);

                for &tid in &targets {
                    needles_cache
                        .entry(tid)
                        .or_insert_with(|| entity_match_needles(&entities_by_id, tid));
                }

                let target_needles: Vec<&[String]> = targets
                    .iter()
                    .map(|tid| needles_cache[tid].as_slice())
                    .collect();
                let automaton = if pass1a_triggers.len() > 1 && targets.len() > 8 {
                    Some(NeedleAutomaton::build(&target_needles))
                } else {
                    None
                };

                let mut matched_slots: Vec<usize> = Vec::new();
                let mut seen_stamp: Vec<usize> = vec![0; targets.len()];
                let mut state_seen_stamp: Vec<u32> = automaton
                    .as_ref()
                    .map_or_else(Vec::new, |ac| vec![0; ac.nodes.len()]);
                let mut state_stamp: u32 = 0;
                let mut unnamed_rs_triggers: Vec<FilteredDisputeTrigger<'_>> = Vec::new();
                let mut unnamed_own_triggers: Vec<FilteredDisputeTrigger<'_>> = Vec::new();
                let mut unnamed_rs_dated_triggers: Vec<usize> = Vec::new();
                let mut unnamed_own_dated_triggers: Vec<usize> = Vec::new();

                for (trigger_seq, &b_idx) in pass1a_triggers.iter().enumerate() {
                    let b = &metas[b_idx];
                    let b_is_explicit = is_explicit_supersede_relation(&b.norm_rel);
                    let b_target_id = b.edge.target_id.as_str();
                    let b_target_name = &facts[b_idx].target_name;

                    let check_rs = b_is_explicit || b.family == Some("runtime_stack");
                    let check_own = b_is_explicit || b.family == Some("ownership");
                    // When B belongs to `runtime_stack` and sibling `runtime_stack` candidates
                    // exist, keep `ownership` edges untouched in both named and unnamed passes.
                    let prefer_runtime_stack = b.family == Some("runtime_stack")
                        && rs_summary.has_eligible_other_target(b_target_id, b.valid_from_ts);
                    let apply_rs = check_rs;
                    let apply_own = check_own && !prefer_runtime_stack;

                    if let Some(ac) = &automaton {
                        state_stamp = state_stamp.wrapping_add(1);
                        if state_stamp == 0 {
                            state_seen_stamp.fill(0);
                            state_stamp = 1;
                        }
                        ac.find_matching_targets(
                            &b.evidence_lower,
                            &mut matched_slots,
                            &mut seen_stamp,
                            &mut state_seen_stamp,
                            trigger_seq + 1,
                            state_stamp,
                        );
                    } else {
                        matched_slots.clear();
                        if !b.evidence_lower.is_empty() {
                            for (slot, needles) in target_needles.iter().enumerate() {
                                if evidence_mentions_entity(&b.evidence_lower, needles) {
                                    matched_slots.push(slot);
                                }
                            }
                        }
                    }

                    // If B's evidence names specific sibling target(s), narrow to those targets
                    // so unrelated stack dependencies stay Active.
                    let mut any_target_named = false;
                    for &slot in &matched_slots {
                        if targets[slot] == b_target_id {
                            continue;
                        }
                        if apply_rs
                            && apply_bucket_for_trigger(
                                &mut per_target_rs[slot],
                                b,
                                "runtime_stack",
                                b_target_name,
                                &metas,
                                &mut sink,
                            )
                        {
                            any_target_named = true;
                        }
                        if apply_own
                            && apply_bucket_for_trigger(
                                &mut per_target_own[slot],
                                b,
                                "ownership",
                                b_target_name,
                                &metas,
                                &mut sink,
                            )
                        {
                            any_target_named = true;
                        }
                    }

                    if any_target_named {
                        continue;
                    }

                    if apply_rs {
                        unnamed_rs_triggers.push(FilteredDisputeTrigger {
                            b_idx,
                            exclude_key: Some(b_target_id),
                            newer_target_name: b_target_name.as_str(),
                        });
                        if b.valid_from_ts.is_some() {
                            unnamed_rs_dated_triggers.push(b_idx);
                        }
                    }
                    if apply_own {
                        unnamed_own_triggers.push(FilteredDisputeTrigger {
                            b_idx,
                            exclude_key: Some(b_target_id),
                            newer_target_name: b_target_name.as_str(),
                        });
                        if b.valid_from_ts.is_some() {
                            unnamed_own_dated_triggers.push(b_idx);
                        }
                    }
                }

                resolve_filtered_disputes(
                    &rs_bucket,
                    &unnamed_rs_triggers,
                    &metas,
                    |a_idx| metas[a_idx].edge.target_id.as_str(),
                    |_| "runtime_stack",
                    &mut sink,
                );
                resolve_filtered_disputes(
                    &own_bucket,
                    &unnamed_own_triggers,
                    &metas,
                    |a_idx| metas[a_idx].edge.target_id.as_str(),
                    |_| "ownership",
                    &mut sink,
                );

                resolve_unnamed_dated_supersedes(
                    &rs_bucket,
                    &mut unnamed_rs_dated_triggers,
                    "runtime_stack",
                    &metas,
                    &facts,
                    &mut sink,
                );
                resolve_unnamed_dated_supersedes(
                    &own_bucket,
                    &mut unnamed_own_dated_triggers,
                    "ownership",
                    &metas,
                    &facts,
                    &mut sink,
                );
            }
        }

        // 1b. Same subject, same target explicit deprecation or negation (`O(1)` target lookup).
        if !pass1b_triggers.is_empty() {
            let mut same_target_buckets: HashMap<&str, FamilyBuckets> = HashMap::new();
            for &a_idx in edges_of_subject {
                let a = &metas[a_idx];
                if !is_assertive_relation(&a.norm_rel) || a.has_self_negation_phrase {
                    continue;
                }
                let tid = a.edge.target_id.as_str();
                if !pass1b_triggers.contains_key(tid) {
                    continue;
                }
                let buckets = same_target_buckets.entry(tid).or_default();
                match a.family {
                    Some("runtime_stack") => buckets.rs.push(a_idx, a.valid_from_ts),
                    Some("ownership") => buckets.own.push(a_idx, a.valid_from_ts),
                    _ => {}
                }
            }

            for (tid, mut buckets) in same_target_buckets {
                let Some(triggers) = pass1b_triggers.get(tid) else {
                    continue;
                };
                buckets.rs.sort();
                buckets.own.sort();
                resolve_same_target_family(
                    &mut buckets.rs,
                    &triggers.rs,
                    "runtime_stack",
                    &metas,
                    &facts,
                    &mut sink,
                );
                resolve_same_target_family(
                    &mut buckets.own,
                    &triggers.own,
                    "ownership",
                    &metas,
                    &facts,
                    &mut sink,
                );
            }
        }
    }

    // Pass 2: Indirect target replacement / deprecation (`O(E log E)` per hub target):
    //   (OldTarget, REPLACED_BY | DEPRECATED, NewTarget)
    //   (NewTarget, REPLACES | SUPERSEDES, OldTarget)
    let mut pass2_by_old_target: HashMap<&str, Vec<Pass2Trigger>> = HashMap::new();
    for b in &metas {
        if b.norm_rel == "REPLACED_BY" || b.norm_rel == "DEPRECATED" {
            let old_target_id = b.edge.source_id.as_str();
            if assertive_by_target.contains_key(old_target_id) {
                pass2_by_old_target
                    .entry(old_target_id)
                    .or_default()
                    .push(Pass2Trigger {
                        b_idx: b.idx,
                        require_diff_source: false,
                        new_target_name: facts[b.idx].target_name.clone(),
                    });
            }
        } else if b.norm_rel == "REPLACES" || b.norm_rel == "SUPERSEDES" {
            let old_target_id = b.edge.target_id.as_str();
            if assertive_by_target.contains_key(old_target_id) {
                pass2_by_old_target
                    .entry(old_target_id)
                    .or_default()
                    .push(Pass2Trigger {
                        b_idx: b.idx,
                        require_diff_source: true,
                        new_target_name: facts[b.idx].source_name.clone(),
                    });
            }
        }
    }

    for (old_target_id, triggers) in pass2_by_old_target {
        let Some(bucket) = assertive_by_target.get_mut(old_target_id) else {
            continue;
        };
        bucket.sort();

        let mut dated_trigger_slots: Vec<usize> = Vec::new();
        let mut dispute_triggers: Vec<FilteredDisputeTrigger<'_>> =
            Vec::with_capacity(triggers.len());
        for (slot, t) in triggers.iter().enumerate() {
            let b = &metas[t.b_idx];
            if b.valid_from_ts.is_some() {
                dated_trigger_slots.push(slot);
            }
            dispute_triggers.push(FilteredDisputeTrigger {
                b_idx: b.idx,
                exclude_key: t.require_diff_source.then_some(b.edge.source_id.as_str()),
                newer_target_name: t.new_target_name.as_str(),
            });
        }
        resolve_filtered_disputes(
            bucket,
            &dispute_triggers,
            &metas,
            |a_idx| metas[a_idx].edge.source_id.as_str(),
            |a_idx| metas[a_idx].family.unwrap_or("status"),
            &mut sink,
        );

        if bucket.dated.is_empty() || dated_trigger_slots.is_empty() {
            continue;
        }

        dated_trigger_slots.sort_by(|&x, &y| {
            let bx = &metas[triggers[x].b_idx];
            let by = &metas[triggers[y].b_idx];
            bx.valid_from_ts
                .cmp(&by.valid_from_ts)
                .then_with(|| bx.edge.id.cmp(&by.edge.id))
        });

        let mut suffix_alt: Vec<Option<usize>> = vec![None; dated_trigger_slots.len()];
        for i in (0..dated_trigger_slots.len().saturating_sub(1)).rev() {
            let ti = &triggers[dated_trigger_slots[i]];
            if !ti.require_diff_source {
                continue;
            }
            let tn = &triggers[dated_trigger_slots[i + 1]];
            if !tn.require_diff_source
                || metas[tn.b_idx].edge.source_id != metas[ti.b_idx].edge.source_id
            {
                suffix_alt[i] = Some(i + 1);
            } else {
                suffix_alt[i] = suffix_alt[i + 1];
            }
        }

        let mut ptr = 0usize;
        for &(ta, a_idx) in &bucket.dated {
            while ptr < dated_trigger_slots.len()
                && compare_edge_times(
                    Some(ta),
                    metas[triggers[dated_trigger_slots[ptr]].b_idx].valid_from_ts,
                ) != TemporalOrder::BPostdatesA
            {
                ptr += 1;
            }
            if ptr >= dated_trigger_slots.len() {
                break;
            }

            let t0 = &triggers[dated_trigger_slots[ptr]];
            let a_source = metas[a_idx].edge.source_id.as_str();
            let winner = if !t0.require_diff_source
                || metas[t0.b_idx].edge.source_id.as_str() != a_source
            {
                Some(t0)
            } else {
                suffix_alt[ptr].map(|alt_pos| &triggers[dated_trigger_slots[alt_pos]])
            };

            if let Some(win) = winner {
                sink.consider_supersede(
                    &metas,
                    a_idx,
                    SupersedeCandidate {
                        newer_idx: win.b_idx,
                        family: metas[a_idx].family.unwrap_or("status"),
                        newer_target_name: win.new_target_name.clone(),
                        valid_to: metas[win.b_idx].valid_from_str.clone(),
                    },
                );
            }
        }
    }

    let mut contradictions: Vec<BeliefContradiction> = Vec::new();
    let mut seen_pairs: HashSet<(usize, usize)> = HashSet::new();

    // Resolve supersede winners deterministically (earliest superseding edge wins).
    for (older_idx, winner_opt) in sink.best_supersede.into_iter().enumerate() {
        let Some(winner) = winner_opt else {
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
    let mut dispute_list = sink.dispute_list;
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

    // Mark every conflicting edge as `Disputed` even when dispute records hit `MAX_DISPUTE_RECORDS`.
    for (idx, &is_disputed) in sink.disputed_edges.iter().enumerate() {
        if is_disputed && facts[idx].status == FactStatus::Active {
            facts[idx].status = FactStatus::Disputed;
        }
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
    if from_ts > to_ts {
        bail!("invalid time range: from_ts ({from_ts}) must be <= to_ts ({to_ts})");
    }

    let analysis = analyze_bitemporal_graph(snapshot);

    let mut added_facts = Vec::new();
    let mut superseded_facts = Vec::new();
    let mut still_active_count = 0usize;

    for fact in analysis.facts {
        let valid_from_ts = parse_fact_ts(&fact.valid_from);
        let valid_to_ts = fact.valid_to.as_deref().and_then(parse_fact_ts);
        let valid_from_point = is_parsed_fact_valid_at(valid_from_ts, valid_to_ts, from_ts);
        let valid_to_point = is_parsed_fact_valid_at(valid_from_ts, valid_to_ts, to_ts);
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

    #[test]
    fn test_bitemporal_scale_2000_edges_deterministic_and_fast() {
        use std::time::{Duration, Instant};

        let mut entities = Vec::with_capacity(1804);
        let mut edges = Vec::with_capacity(2000);

        // Part A: High-degree hub subject with 1,200 edges (400 superseded + 400 migration
        // active + 200 steady active + 100 disputed pairs) to exercise hub O(E log E) paths.
        entities.push(make_entity(
            "hub",
            "HubMonorepo",
            EntityType::Project,
            "2026-01-01T00:00:00Z",
        ));

        for i in 0..400usize {
            let old_id = format!("legacy-{i:04}");
            let new_id = format!("modern-{i:04}");
            entities.push(make_entity(
                &old_id,
                &old_id,
                EntityType::Tool,
                "2026-01-01T00:00:00Z",
            ));
            entities.push(make_entity(
                &new_id,
                &new_id,
                EntityType::Tool,
                "2026-03-01T00:00:00Z",
            ));

            let old_ev = format!("HubMonorepo uses {old_id}.");
            edges.push(make_edge(
                &format!("e-hub-old-{i:04}"),
                "hub",
                &old_id,
                "USES",
                "2026-01-10T00:00:00Z",
                &[old_ev.as_str()],
            ));

            let mig_ev = format!("HubMonorepo migrated from {old_id} to {new_id}.");
            edges.push(make_edge(
                &format!("e-hub-mig-{i:04}"),
                "hub",
                &new_id,
                "MIGRATED_TO",
                "2026-03-01T00:00:00Z",
                &[mig_ev.as_str()],
            ));
        }

        for i in 0..200usize {
            let steady_id = format!("steady-{i:04}");
            entities.push(make_entity(
                &steady_id,
                &steady_id,
                EntityType::Tool,
                "2026-01-01T00:00:00Z",
            ));
            let ev = format!("HubMonorepo uses {steady_id}.");
            edges.push(make_edge(
                &format!("e-hub-steady-{i:04}"),
                "hub",
                &steady_id,
                "USES",
                "2026-01-10T00:00:00Z",
                &[ev.as_str()],
            ));
        }

        for i in 0..100usize {
            let disp_a = format!("hdisp-a-{i:04}");
            let disp_b = format!("hdisp-b-{i:04}");
            entities.push(make_entity(
                &disp_a,
                &disp_a,
                EntityType::Tool,
                "2026-02-15T10:00:00Z",
            ));
            entities.push(make_entity(
                &disp_b,
                &disp_b,
                EntityType::Tool,
                "2026-02-15T12:00:00Z",
            ));
            let ev_a = format!("HubMonorepo uses {disp_a}.");
            edges.push(make_edge(
                &format!("e-hub-disp-a-{i:04}"),
                "hub",
                &disp_a,
                "USES",
                "2026-02-15T10:00:00Z",
                &[ev_a.as_str()],
            ));
            let ev_b = format!("HubMonorepo replaced {disp_a} with {disp_b}.");
            edges.push(make_edge(
                &format!("e-hub-disp-b-{i:04}"),
                "hub",
                &disp_b,
                "MIGRATED_TO",
                "2026-02-15T12:00:00Z",
                &[ev_b.as_str()],
            ));
        }

        // Part B: 800 multi-subject edges (300 indirect supersedes + 1 replacement edge +
        // 299 steady active edges + 100 ownership disputed pairs).
        entities.push(make_entity(
            "shared-old-db",
            "SharedOldDB",
            EntityType::Tool,
            "2026-01-01T00:00:00Z",
        ));
        entities.push(make_entity(
            "shared-new-db",
            "SharedNewDB",
            EntityType::Tool,
            "2026-03-10T00:00:00Z",
        ));
        entities.push(make_entity(
            "shared-cache",
            "SharedCache",
            EntityType::Tool,
            "2026-01-01T00:00:00Z",
        ));
        edges.push(make_edge(
            "e-shared-db-repl",
            "shared-old-db",
            "shared-new-db",
            "REPLACED_BY",
            "2026-03-10T00:00:00Z",
            &["SharedOldDB was replaced by SharedNewDB."],
        ));

        for i in 0..300usize {
            let svc_id = format!("svc-{i:04}");
            entities.push(make_entity(
                &svc_id,
                &svc_id,
                EntityType::Project,
                "2026-01-01T00:00:00Z",
            ));
            let ev_db = format!("{svc_id} uses SharedOldDB.");
            edges.push(make_edge(
                &format!("e-svc-db-{i:04}"),
                &svc_id,
                "shared-old-db",
                "USES",
                "2026-01-15T00:00:00Z",
                &[ev_db.as_str()],
            ));
            if i < 299 {
                let ev_cache = format!("{svc_id} uses SharedCache.");
                edges.push(make_edge(
                    &format!("e-svc-cache-{i:04}"),
                    &svc_id,
                    "shared-cache",
                    "USES",
                    "2026-01-15T00:00:00Z",
                    &[ev_cache.as_str()],
                ));
            }
        }

        for i in 0..100usize {
            let dsvc = format!("dsvc-{i:04}");
            let team_a = format!("team-a-{i:04}");
            let team_b = format!("team-b-{i:04}");
            entities.push(make_entity(
                &dsvc,
                &dsvc,
                EntityType::Project,
                "2026-02-20T09:00:00Z",
            ));
            entities.push(make_entity(
                &team_a,
                &team_a,
                EntityType::Organization,
                "2026-02-20T09:00:00Z",
            ));
            entities.push(make_entity(
                &team_b,
                &team_b,
                EntityType::Organization,
                "2026-02-20T15:00:00Z",
            ));
            let ev_a = format!("{dsvc} is owned by {team_a}.");
            edges.push(make_edge(
                &format!("e-dsvc-own-a-{i:04}"),
                &dsvc,
                &team_a,
                "OWNED_BY",
                "2026-02-20T09:00:00Z",
                &[ev_a.as_str()],
            ));
            let ev_b = format!("{team_a} no longer owns {dsvc}; replaced by {team_b}.");
            edges.push(make_edge(
                &format!("e-dsvc-own-b-{i:04}"),
                &dsvc,
                &team_b,
                "OWNED_BY",
                "2026-02-20T15:00:00Z",
                &[ev_b.as_str()],
            ));
        }

        assert_eq!(edges.len(), 2000);

        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-04-01T00:00:00Z".to_string(),
            entities,
            edges,
            claims: Vec::new(),
            communities: Vec::new(),
        };

        let started = Instant::now();
        let analysis_a = analyze_bitemporal_graph(&snapshot);
        let analysis_b = analyze_bitemporal_graph(&snapshot);
        let diff = diff_beliefs_between(&snapshot, "2026-02-01", "2026-04-01")
            .expect("scale diff between dates");
        let elapsed = started.elapsed();

        assert!(
            elapsed < Duration::from_secs(5),
            "2,000-edge analyze x2 + diff took {elapsed:?}, expected non-quadratic fast execution"
        );

        assert_eq!(analysis_a.total_facts, 2000);
        assert_eq!(analysis_a.active_facts, 900);
        assert_eq!(analysis_a.superseded_facts, 700);
        assert_eq!(analysis_a.disputed_facts, 400);
        assert_eq!(analysis_a.contradictions.len(), 900);
        assert_eq!(
            analysis_a
                .contradictions
                .iter()
                .filter(|c| c.resolution == "superseded")
                .count(),
            700
        );
        assert_eq!(
            analysis_a
                .contradictions
                .iter()
                .filter(|c| c.resolution == "disputed")
                .count(),
            200
        );

        // Deterministic ordering and classification across repeated runs.
        assert_eq!(analysis_a.facts.len(), analysis_b.facts.len());
        for (fa, fb) in analysis_a.facts.iter().zip(analysis_b.facts.iter()) {
            assert_eq!(fa.edge_id, fb.edge_id);
            assert_eq!(fa.status, fb.status);
            assert_eq!(fa.valid_to, fb.valid_to);
            assert_eq!(fa.superseded_by_edge_id, fb.superseded_by_edge_id);
        }
        assert_eq!(
            analysis_a.contradictions.len(),
            analysis_b.contradictions.len()
        );
        for (ca, cb) in analysis_a
            .contradictions
            .iter()
            .zip(analysis_b.contradictions.iter())
        {
            assert_eq!(ca.id, cb.id);
            assert_eq!(ca.resolution, cb.resolution);
            assert_eq!(ca.older_edge_id, cb.older_edge_id);
            assert_eq!(ca.newer_edge_id, cb.newer_edge_id);
        }

        // Spot-check specific hub, indirect, and disputed outcomes.
        let fact_map: HashMap<&str, &TemporalFact> = analysis_a
            .facts
            .iter()
            .map(|f| (f.edge_id.as_str(), f))
            .collect();
        let hub_old = fact_map["e-hub-old-0042"];
        assert_eq!(hub_old.status, FactStatus::Superseded);
        assert_eq!(hub_old.valid_to.as_deref(), Some("2026-03-01T00:00:00Z"));
        assert_eq!(
            hub_old.superseded_by_edge_id.as_deref(),
            Some("e-hub-mig-0042")
        );
        assert_eq!(fact_map["e-hub-mig-0042"].status, FactStatus::Active);
        assert_eq!(fact_map["e-hub-steady-0042"].status, FactStatus::Active);
        assert_eq!(fact_map["e-hub-disp-a-0042"].status, FactStatus::Disputed);
        assert_eq!(fact_map["e-hub-disp-b-0042"].status, FactStatus::Disputed);
        let svc_db = fact_map["e-svc-db-0150"];
        assert_eq!(svc_db.status, FactStatus::Superseded);
        assert_eq!(svc_db.valid_to.as_deref(), Some("2026-03-10T00:00:00Z"));
        assert_eq!(
            svc_db.superseded_by_edge_id.as_deref(),
            Some("e-shared-db-repl")
        );

        // Diff counts between 2026-02-01 and 2026-04-01.
        assert_eq!(diff.added_facts.len(), 801);
        assert_eq!(diff.superseded_facts.len(), 700);
        assert_eq!(diff.still_active_count, 499);
        assert!(diff.summary_en.contains("801 fact(s) added"));
        assert!(diff.summary_en.contains("700 fact(s) superseded"));
        assert!(diff.summary_th.contains("เพิ่มข้อเท็จจริงใหม่ 801 รายการ"));
        assert!(diff.summary_th.contains("ถูกแทนที่ 700 รายการ"));
    }
}
