//! Phase 68: Temporal Graph Diff & Structural Drift Detector (100% Pure Rust).
//!
//! Compares two [`GraphSnapshot`] states — or two `as_of` point-in-time projections
//! over a bi-temporal [`KnowledgeGraphSnapshot`] — to produce a deterministic
//! [`GraphDiffReport`] containing:
//! - Added, removed, and attribute-modified nodes.
//! - Added, removed, and weight-drifted directed edges.
//! - Emergent hubs (nodes with the sharpest positive degree expansion).
//! - Broken bridges (removed cut-edges or removed articulation nodes that fragmented
//!   previously connected components).
//! - Knowledge decay hotspots (surviving nodes losing connectivity, weight, confidence,
//!   or incident edge strength).
//! - A bounded `[0.0, 1.0]` `structural_drift_score` and bilingual EN+TH executive summary.
//! - Fail-closed scope isolation via [`crate::brain::tokens::narrow_scopes`] and
//!   automatic secret redaction via [`crate::redact::redact_secrets`].

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::brain::tokens::narrow_scopes;
use crate::brain::types::KnowledgeGraphSnapshot;
use crate::graphrag::causal_reasoner::scope_allows;
use crate::graphrag::temporal::{filter_snapshot_as_of, parse_temporal_ts};
use crate::redact::redact_secrets;

const DEFAULT_WEIGHT_DRIFT_THRESHOLD: f64 = 0.10;
const DEFAULT_EMERGENT_HUB_MIN_DELTA: usize = 2;
const DEFAULT_MAX_HIGHLIGHTS: usize = 16;
const DEFAULT_DECAY_HOTSPOT_THRESHOLD: f64 = 0.15;
const FLOAT_EPSILON: f64 = 1e-9;

fn default_one() -> f64 {
    1.0
}

fn default_weight_drift_threshold() -> f64 {
    DEFAULT_WEIGHT_DRIFT_THRESHOLD
}

fn default_emergent_hub_min_delta() -> usize {
    DEFAULT_EMERGENT_HUB_MIN_DELTA
}

fn default_max_highlights() -> usize {
    DEFAULT_MAX_HIGHLIGHTS
}

fn default_decay_threshold() -> f64 {
    DEFAULT_DECAY_HOTSPOT_THRESHOLD
}

/// Node record inside a [`GraphSnapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotNode {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default = "default_one")]
    pub weight: f64,
    #[serde(default = "default_one")]
    pub confidence: f64,
    #[serde(default)]
    pub scope: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub last_updated: Option<String>,
    #[serde(default)]
    pub properties: BTreeMap<String, String>,
}

impl SnapshotNode {
    /// Creates a [`SnapshotNode`] with common defaults (`weight = 1.0`, `confidence = 1.0`).
    pub fn new(
        id: impl Into<String>,
        label: impl Into<String>,
        kind: impl Into<String>,
        scope: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            kind: kind.into(),
            weight: 1.0,
            confidence: 1.0,
            scope: scope.into(),
            description: String::new(),
            last_updated: None,
            properties: BTreeMap::new(),
        }
    }
}

/// Directed typed edge record inside a [`GraphSnapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotEdge {
    pub from: String,
    pub to: String,
    pub relation: String,
    #[serde(default = "default_one")]
    pub weight: f64,
    #[serde(default)]
    pub scope: String,
    #[serde(default)]
    pub evidence: Vec<String>,
}

impl SnapshotEdge {
    /// Creates a [`SnapshotEdge`] with explicit weight and scope.
    pub fn new(
        from: impl Into<String>,
        to: impl Into<String>,
        relation: impl Into<String>,
        weight: f64,
        scope: impl Into<String>,
    ) -> Self {
        Self {
            from: from.into(),
            to: to.into(),
            relation: relation.into(),
            weight,
            scope: scope.into(),
            evidence: Vec::new(),
        }
    }
}

/// Point-in-time graph snapshot suitable for deterministic structural diffing.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GraphSnapshot {
    pub nodes: BTreeMap<String, SnapshotNode>,
    pub edges: Vec<SnapshotEdge>,
    pub timestamp: String,
    #[serde(default)]
    pub scope: String,
}

impl GraphSnapshot {
    /// Creates an empty [`GraphSnapshot`] at `timestamp` with default `scope`.
    pub fn new(timestamp: impl Into<String>, scope: impl Into<String>) -> Self {
        Self {
            nodes: BTreeMap::new(),
            edges: Vec::new(),
            timestamp: timestamp.into(),
            scope: scope.into(),
        }
    }

    /// Inserts a node into the snapshot keyed by its trimmed ID.
    pub fn add_node(&mut self, mut node: SnapshotNode) {
        let id = node.id.trim().to_string();
        if id.is_empty() {
            return;
        }
        node.id = id.clone();
        if node.label.trim().is_empty() {
            node.label = id.clone();
        }
        if node.scope.trim().is_empty() && !self.scope.trim().is_empty() {
            node.scope = self.scope.trim().to_string();
        }
        self.nodes.insert(id, node);
    }

    /// Appends an edge to the snapshot.
    pub fn add_edge(&mut self, mut edge: SnapshotEdge) {
        if edge.scope.trim().is_empty() && !self.scope.trim().is_empty() {
            edge.scope = self.scope.trim().to_string();
        }
        self.edges.push(edge);
    }

    /// Converts a [`KnowledgeGraphSnapshot`] into a [`GraphSnapshot`].
    pub fn from_knowledge_graph(
        kg: &KnowledgeGraphSnapshot,
        timestamp: Option<&str>,
        default_scope: Option<&str>,
    ) -> Self {
        let fallback_scope = default_scope
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default")
            .to_string();
        let ts = timestamp
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| kg.built_at.clone());

        let mut snap = Self::new(ts, fallback_scope.clone());
        let mut entity_scope: BTreeMap<&str, String> = BTreeMap::new();

        for entity in &kg.entities {
            let scope = entity
                .namespaces
                .first()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| fallback_scope.clone());
            entity_scope.insert(entity.id.as_str(), scope.clone());

            let weight = if entity.pagerank.is_finite() && entity.pagerank > 0.0 {
                (entity.pagerank * 10.0).clamp(0.1, 10.0)
            } else {
                1.0
            };
            let confidence = (0.5 + 0.08 * (entity.mention_count.min(6) as f64)).clamp(0.1, 1.0);
            let mut properties = BTreeMap::new();
            properties.insert("canonical_key".to_string(), entity.canonical_key.clone());
            if let Some(cid) = entity.community_id {
                properties.insert("community_id".to_string(), cid.to_string());
            }

            snap.add_node(SnapshotNode {
                id: entity.id.clone(),
                label: if entity.name.trim().is_empty() {
                    entity.id.clone()
                } else {
                    entity.name.clone()
                },
                kind: entity.entity_type.as_str().to_string(),
                weight,
                confidence,
                scope,
                description: entity.description.clone(),
                last_updated: (!entity.last_seen.trim().is_empty())
                    .then(|| entity.last_seen.clone()),
                properties,
            });
        }

        for edge in &kg.edges {
            let scope = entity_scope
                .get(edge.source_id.as_str())
                .cloned()
                .or_else(|| entity_scope.get(edge.target_id.as_str()).cloned())
                .unwrap_or_else(|| fallback_scope.clone());
            let weight = if edge.weight.is_finite() && edge.weight > 0.0 {
                edge.weight
            } else {
                1.0
            };
            snap.add_edge(SnapshotEdge {
                from: edge.source_id.clone(),
                to: edge.target_id.clone(),
                relation: edge.relation.clone(),
                weight,
                scope,
                evidence: edge.evidence.clone(),
            });
        }

        snap
    }
}

/// Configuration knobs and fail-closed scope constraints for [`diff_graph_snapshots`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphDiffOptions {
    #[serde(default = "default_weight_drift_threshold")]
    pub weight_drift_threshold: f64,
    #[serde(default = "default_emergent_hub_min_delta")]
    pub emergent_hub_min_delta: usize,
    #[serde(default = "default_max_highlights")]
    pub max_highlights: usize,
    #[serde(default = "default_decay_threshold")]
    pub decay_hotspot_threshold: f64,
    #[serde(default)]
    pub requested_scope: Option<String>,
    #[serde(default)]
    pub allowed_scopes: Option<Vec<String>>,
}

impl Default for GraphDiffOptions {
    fn default() -> Self {
        Self {
            weight_drift_threshold: DEFAULT_WEIGHT_DRIFT_THRESHOLD,
            emergent_hub_min_delta: DEFAULT_EMERGENT_HUB_MIN_DELTA,
            max_highlights: DEFAULT_MAX_HIGHLIGHTS,
            decay_hotspot_threshold: DEFAULT_DECAY_HOTSPOT_THRESHOLD,
            requested_scope: None,
            allowed_scopes: None,
        }
    }
}

/// Qualitative severity band derived from `structural_drift_score`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DriftSeverity {
    Stable,
    Low,
    Moderate,
    High,
    Critical,
}

impl DriftSeverity {
    pub fn from_score(score: f64) -> Self {
        if score <= 0.01 {
            Self::Stable
        } else if score < 0.20 {
            Self::Low
        } else if score < 0.45 {
            Self::Moderate
        } else if score < 0.70 {
            Self::High
        } else {
            Self::Critical
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Stable => "stable",
            Self::Low => "low",
            Self::Moderate => "moderate",
            Self::High => "high",
            Self::Critical => "critical",
        }
    }

    pub fn label_th(&self) -> &'static str {
        match self {
            Self::Stable => "คงที่",
            Self::Low => "ต่ำ",
            Self::Moderate => "ปานกลาง",
            Self::High => "สูง",
            Self::Critical => "วิกฤต",
        }
    }
}

/// Attribute delta recorded for a node present in both snapshots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModifiedNode {
    pub node_id: String,
    pub before_label: String,
    pub after_label: String,
    pub before_weight: f64,
    pub after_weight: f64,
    pub before_confidence: f64,
    pub after_confidence: f64,
    pub scope: String,
    pub changed_fields: Vec<String>,
}

/// Edge whose weight drifted beyond `weight_drift_threshold` between snapshots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightDriftedEdge {
    pub from: String,
    pub to: String,
    pub relation: String,
    pub before_weight: f64,
    pub after_weight: f64,
    pub delta: f64,
    pub relative_delta: f64,
    pub scope: String,
}

/// Node whose connectivity grew sharpest between `before` and `after`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmergentHub {
    pub node_id: String,
    pub label: String,
    pub scope: String,
    pub before_degree: usize,
    pub after_degree: usize,
    pub degree_delta: usize,
    pub growth_ratio: f64,
}

/// Classification of a structural bridge fracture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrokenBridgeKind {
    RemovedEdge,
    RemovedArticulationNode,
}

/// Previously connecting edge or articulation node whose removal increased disconnect.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrokenBridge {
    pub kind: BrokenBridgeKind,
    pub from: Option<String>,
    pub to: Option<String>,
    pub relation: Option<String>,
    pub node_id: Option<String>,
    pub label: String,
    pub was_articulation_bridge: bool,
    pub endpoints_disconnected_after: bool,
    pub component_increase: usize,
    pub fragmented_neighbors: Vec<String>,
    pub explanation_en: String,
    pub explanation_th: String,
}

/// Surviving node experiencing measurable knowledge decay (connectivity, weight, or confidence drop).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnowledgeDecayHotspot {
    pub node_id: String,
    pub label: String,
    pub scope: String,
    pub decay_score: f64,
    pub degree_loss: usize,
    pub weight_drop: f64,
    pub confidence_drop: f64,
    pub avg_incident_edge_decay: f64,
    pub removed_incident_edges: usize,
    pub reason_en: String,
    pub reason_th: String,
}

/// Deterministic structural and temporal diff report between two graph snapshots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphDiffReport {
    pub before_timestamp: String,
    pub after_timestamp: String,
    pub scope: String,
    pub before_node_count: usize,
    pub after_node_count: usize,
    pub before_edge_count: usize,
    pub after_edge_count: usize,
    pub before_components: usize,
    pub after_components: usize,
    pub added_nodes: Vec<SnapshotNode>,
    pub removed_nodes: Vec<SnapshotNode>,
    pub modified_nodes: Vec<ModifiedNode>,
    pub added_edges: Vec<SnapshotEdge>,
    pub removed_edges: Vec<SnapshotEdge>,
    pub weight_drifted_edges: Vec<WeightDriftedEdge>,
    pub emergent_hubs: Vec<EmergentHub>,
    pub broken_bridges: Vec<BrokenBridge>,
    pub knowledge_decay_hotspots: Vec<KnowledgeDecayHotspot>,
    pub structural_drift_score: f64,
    pub drift_severity: DriftSeverity,
    pub redactions_applied: usize,
    pub summary_en: String,
    pub summary_th: String,
}

type EdgeKey = (String, String, String);

struct NormalizedGraph {
    nodes: BTreeMap<String, SnapshotNode>,
    edges: BTreeMap<EdgeKey, SnapshotEdge>,
    degrees: BTreeMap<String, usize>,
    undirected_adj: BTreeMap<String, BTreeMap<String, usize>>,
    component_of: BTreeMap<String, usize>,
    component_count: usize,
}

fn sanitize_positive_f64(val: f64, fallback: f64) -> f64 {
    if val.is_finite() && val >= 0.0 {
        val
    } else {
        fallback
    }
}

fn sanitize_unit_f64(val: f64, fallback: f64) -> f64 {
    if val.is_finite() {
        val.clamp(0.0, 1.0)
    } else {
        fallback
    }
}

fn effective_item_scope<'a>(item_scope: &'a str, snap_scope: &'a str) -> &'a str {
    let clean = item_scope.trim();
    if !clean.is_empty() {
        clean
    } else {
        snap_scope.trim()
    }
}

fn collect_disallowed_node_ids(
    snap: &GraphSnapshot,
    effective_scopes: Option<&[String]>,
    out: &mut BTreeSet<String>,
) {
    if effective_scopes.is_none() {
        return;
    }
    for (raw_key, node) in &snap.nodes {
        let id = if node.id.trim().is_empty() {
            raw_key.trim()
        } else {
            node.id.trim()
        };
        if id.is_empty() {
            continue;
        }
        let eff_scope = effective_item_scope(&node.scope, &snap.scope);
        if !scope_allows(eff_scope, effective_scopes) {
            out.insert(id.to_string());
        }
    }
}

fn normalize_snapshot(
    snap: &GraphSnapshot,
    effective_scopes: Option<&[String]>,
    global_disallowed_ids: &BTreeSet<String>,
) -> NormalizedGraph {
    let mut nodes: BTreeMap<String, SnapshotNode> = BTreeMap::new();
    let mut disallowed_node_ids: BTreeSet<String> = global_disallowed_ids.clone();

    for (raw_key, node) in &snap.nodes {
        let id = if node.id.trim().is_empty() {
            raw_key.trim().to_string()
        } else {
            node.id.trim().to_string()
        };
        if id.is_empty() {
            continue;
        }
        let eff_scope = effective_item_scope(&node.scope, &snap.scope);
        if disallowed_node_ids.contains(&id) || !scope_allows(eff_scope, effective_scopes) {
            disallowed_node_ids.insert(id);
            continue;
        }
        nodes.insert(
            id.clone(),
            SnapshotNode {
                id: id.clone(),
                label: if node.label.trim().is_empty() {
                    id
                } else {
                    node.label.trim().to_string()
                },
                kind: node.kind.trim().to_string(),
                weight: sanitize_positive_f64(node.weight, 1.0),
                confidence: sanitize_unit_f64(node.confidence, 1.0),
                scope: eff_scope.to_string(),
                description: node.description.trim().to_string(),
                last_updated: node
                    .last_updated
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string),
                properties: node.properties.clone(),
            },
        );
    }

    let mut edges: BTreeMap<EdgeKey, SnapshotEdge> = BTreeMap::new();
    for edge in &snap.edges {
        let from = edge.from.trim().to_string();
        let to = edge.to.trim().to_string();
        let relation = {
            let r = edge.relation.trim();
            if r.is_empty() {
                "related_to".to_string()
            } else {
                r.to_string()
            }
        };
        if from.is_empty() || to.is_empty() {
            continue;
        }
        let eff_scope = effective_item_scope(&edge.scope, &snap.scope);
        if !scope_allows(eff_scope, effective_scopes) {
            continue;
        }
        // Fail-closed: never allow an edge touching a disallowed node.
        if disallowed_node_ids.contains(&from) || disallowed_node_ids.contains(&to) {
            continue;
        }

        // Synthesize implicit nodes only when they were not excluded by scope.
        for endpoint in [&from, &to] {
            nodes.entry(endpoint.clone()).or_insert_with(|| SnapshotNode {
                id: endpoint.clone(),
                label: endpoint.clone(),
                kind: "entity".to_string(),
                weight: 1.0,
                confidence: 1.0,
                scope: eff_scope.to_string(),
                description: String::new(),
                last_updated: None,
                properties: BTreeMap::new(),
            });
        }

        let weight = sanitize_positive_f64(edge.weight, 1.0);
        let key = (from.clone(), to.clone(), relation.clone());
        match edges.get_mut(&key) {
            Some(existing) => {
                existing.weight += weight;
                for ev in &edge.evidence {
                    let clean = ev.trim();
                    if !clean.is_empty() && !existing.evidence.iter().any(|e| e == clean) {
                        existing.evidence.push(clean.to_string());
                    }
                }
                existing.evidence.sort();
            }
            None => {
                let mut evidence: Vec<String> = edge
                    .evidence
                    .iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                evidence.sort();
                evidence.dedup();
                edges.insert(
                    key,
                    SnapshotEdge {
                        from,
                        to,
                        relation,
                        weight,
                        scope: eff_scope.to_string(),
                        evidence,
                    },
                );
            }
        }
    }

    let mut degrees: BTreeMap<String, usize> = BTreeMap::new();
    let mut undirected_adj: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    for id in nodes.keys() {
        degrees.insert(id.clone(), 0);
        undirected_adj.insert(id.clone(), BTreeMap::new());
    }

    for edge in edges.values() {
        *degrees.entry(edge.from.clone()).or_insert(0) += 1;
        *degrees.entry(edge.to.clone()).or_insert(0) += 1;
        if edge.from != edge.to {
            *undirected_adj
                .entry(edge.from.clone())
                .or_default()
                .entry(edge.to.clone())
                .or_insert(0) += 1;
            *undirected_adj
                .entry(edge.to.clone())
                .or_default()
                .entry(edge.from.clone())
                .or_insert(0) += 1;
        }
    }

    let (component_of, component_count) = compute_connected_components(&nodes, &undirected_adj);

    NormalizedGraph {
        nodes,
        edges,
        degrees,
        undirected_adj,
        component_of,
        component_count,
    }
}

fn compute_connected_components(
    nodes: &BTreeMap<String, SnapshotNode>,
    undirected_adj: &BTreeMap<String, BTreeMap<String, usize>>,
) -> (BTreeMap<String, usize>, usize) {
    let mut comp_of: BTreeMap<String, usize> = BTreeMap::new();
    let mut comp_id = 0usize;

    for start in nodes.keys() {
        if comp_of.contains_key(start) {
            continue;
        }
        let mut queue = VecDeque::new();
        comp_of.insert(start.clone(), comp_id);
        queue.push_back(start.as_str());

        while let Some(curr) = queue.pop_front() {
            if let Some(neighbors) = undirected_adj.get(curr) {
                for next in neighbors.keys() {
                    if !comp_of.contains_key(next) {
                        comp_of.insert(next.clone(), comp_id);
                        queue.push_back(next.as_str());
                    }
                }
            }
        }
        comp_id += 1;
    }

    (comp_of, comp_id)
}

fn canonical_pair(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

/// Iterative Tarjan bridge detector over undirected simple/multi-edge projection.
/// Returns canonical `(min(u,v), max(u,v))` pairs that are single-edge cut bridges.
fn find_undirected_bridges(
    nodes: &BTreeMap<String, SnapshotNode>,
    undirected_adj: &BTreeMap<String, BTreeMap<String, usize>>,
) -> BTreeSet<(String, String)> {
    let ids: Vec<&str> = nodes.keys().map(String::as_str).collect();
    let n = ids.len();
    if n == 0 {
        return BTreeSet::new();
    }
    let id_to_idx: BTreeMap<&str, usize> = ids
        .iter()
        .enumerate()
        .map(|(idx, &id)| (id, idx))
        .collect();

    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (u_idx, &u_id) in ids.iter().enumerate() {
        if let Some(neighbors) = undirected_adj.get(u_id) {
            for (v_id, &mult) in neighbors {
                if let Some(&v_idx) = id_to_idx.get(v_id.as_str()) {
                    adj[u_idx].push((v_idx, mult));
                }
            }
        }
    }

    let mut disc: Vec<usize> = vec![usize::MAX; n];
    let mut low: Vec<usize> = vec![usize::MAX; n];
    let mut parent: Vec<Option<usize>> = vec![None; n];
    let mut timer = 0usize;
    let mut bridges: BTreeSet<(String, String)> = BTreeSet::new();

    // Iterative DFS stack: (node_idx, next_neighbor_cursor)
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for root in 0..n {
        if disc[root] != usize::MAX {
            continue;
        }
        disc[root] = timer;
        low[root] = timer;
        timer += 1;
        stack.push((root, 0));

        while let Some((u, cursor)) = stack.pop() {
            if cursor < adj[u].len() {
                stack.push((u, cursor + 1));
                let (v, mult) = adj[u][cursor];
                if disc[v] == usize::MAX {
                    parent[v] = Some(u);
                    disc[v] = timer;
                    low[v] = timer;
                    timer += 1;
                    stack.push((v, 0));
                } else if parent[u] != Some(v) {
                    low[u] = low[u].min(disc[v]);
                } else if mult > 1 {
                    // Parallel edge back to parent forms a 2-cycle so cannot be a cut bridge.
                    low[u] = low[u].min(disc[v]);
                }
            } else if let Some(p) = parent[u] {
                low[p] = low[p].min(low[u]);
                if low[u] > disc[p] {
                    // Verify edge multiplicity == 1 before marking as a single-edge bridge.
                    let mult = undirected_adj
                        .get(ids[p])
                        .and_then(|m| m.get(ids[u]))
                        .copied()
                        .unwrap_or(0);
                    if mult == 1 {
                        bridges.insert(canonical_pair(ids[p], ids[u]));
                    }
                }
            }
        }
    }

    bridges
}

fn redact_str(raw: &str, counter: &mut usize) -> String {
    let (out, n) = redact_secrets(raw);
    *counter = counter.saturating_add(n);
    out
}

fn redact_node(node: &SnapshotNode, counter: &mut usize) -> SnapshotNode {
    let mut properties = BTreeMap::new();
    for (k, v) in &node.properties {
        let rk = redact_str(k, counter);
        let rv = redact_str(v, counter);
        properties.insert(rk, rv);
    }
    SnapshotNode {
        id: redact_str(&node.id, counter),
        label: redact_str(&node.label, counter),
        kind: redact_str(&node.kind, counter),
        weight: node.weight,
        confidence: node.confidence,
        scope: redact_str(&node.scope, counter),
        description: redact_str(&node.description, counter),
        last_updated: node.last_updated.clone(),
        properties,
    }
}

fn redact_edge(edge: &SnapshotEdge, counter: &mut usize) -> SnapshotEdge {
    SnapshotEdge {
        from: redact_str(&edge.from, counter),
        to: redact_str(&edge.to, counter),
        relation: redact_str(&edge.relation, counter),
        weight: edge.weight,
        scope: redact_str(&edge.scope, counter),
        evidence: edge
            .evidence
            .iter()
            .map(|ev| redact_str(ev, counter))
            .collect(),
    }
}

/// Computes a deterministic structural & temporal diff between two [`GraphSnapshot`]s.
pub fn diff_graph_snapshots(
    before: &GraphSnapshot,
    after: &GraphSnapshot,
    opts: &GraphDiffOptions,
) -> Result<GraphDiffReport> {
    if !opts.weight_drift_threshold.is_finite() || opts.weight_drift_threshold < 0.0 {
        bail!(
            "weight_drift_threshold must be finite and >= 0.0, got {}",
            opts.weight_drift_threshold
        );
    }
    if !opts.decay_hotspot_threshold.is_finite()
        || !(0.0..=1.0).contains(&opts.decay_hotspot_threshold)
    {
        bail!(
            "decay_hotspot_threshold must be finite and within [0.0, 1.0], got {}",
            opts.decay_hotspot_threshold
        );
    }

    let effective_scopes = narrow_scopes(
        opts.requested_scope.as_deref(),
        opts.allowed_scopes.as_deref(),
    )?;

    // Fail-closed across both snapshots: any node explicitly belonging to a disallowed
    // scope in either `before` or `after` cannot be referenced or implicitly materialized
    // via a cross-scope edge in the other snapshot.
    let mut global_disallowed_ids: BTreeSet<String> = BTreeSet::new();
    collect_disallowed_node_ids(before, effective_scopes.as_deref(), &mut global_disallowed_ids);
    collect_disallowed_node_ids(after, effective_scopes.as_deref(), &mut global_disallowed_ids);

    let g_before = normalize_snapshot(before, effective_scopes.as_deref(), &global_disallowed_ids);
    let g_after = normalize_snapshot(after, effective_scopes.as_deref(), &global_disallowed_ids);

    let mut redactions_applied = 0usize;

    // 1. Node diff: added, removed, modified.
    let mut added_nodes: Vec<SnapshotNode> = Vec::new();
    let mut removed_nodes: Vec<SnapshotNode> = Vec::new();
    let mut modified_nodes: Vec<ModifiedNode> = Vec::new();

    for (id, node_a) in &g_after.nodes {
        if !g_before.nodes.contains_key(id) {
            added_nodes.push(redact_node(node_a, &mut redactions_applied));
        }
    }

    for (id, node_b) in &g_before.nodes {
        match g_after.nodes.get(id) {
            None => removed_nodes.push(redact_node(node_b, &mut redactions_applied)),
            Some(node_a) => {
                let mut changed_fields = Vec::new();
                if node_b.label != node_a.label {
                    changed_fields.push("label".to_string());
                }
                if node_b.kind != node_a.kind {
                    changed_fields.push("kind".to_string());
                }
                if (node_b.weight - node_a.weight).abs() > FLOAT_EPSILON {
                    changed_fields.push("weight".to_string());
                }
                if (node_b.confidence - node_a.confidence).abs() > FLOAT_EPSILON {
                    changed_fields.push("confidence".to_string());
                }
                if node_b.description != node_a.description {
                    changed_fields.push("description".to_string());
                }
                if node_b.scope != node_a.scope {
                    changed_fields.push("scope".to_string());
                }
                if node_b.properties != node_a.properties {
                    changed_fields.push("properties".to_string());
                }
                if !changed_fields.is_empty() {
                    modified_nodes.push(ModifiedNode {
                        node_id: redact_str(id, &mut redactions_applied),
                        before_label: redact_str(&node_b.label, &mut redactions_applied),
                        after_label: redact_str(&node_a.label, &mut redactions_applied),
                        before_weight: node_b.weight,
                        after_weight: node_a.weight,
                        before_confidence: node_b.confidence,
                        after_confidence: node_a.confidence,
                        scope: redact_str(&node_a.scope, &mut redactions_applied),
                        changed_fields,
                    });
                }
            }
        }
    }

    // 2. Edge diff: added, removed, weight_drifted.
    let mut added_edges: Vec<SnapshotEdge> = Vec::new();
    let mut removed_edges: Vec<SnapshotEdge> = Vec::new();
    let mut weight_drifted_edges: Vec<WeightDriftedEdge> = Vec::new();

    // Also track per-node incident edge decay stats for knowledge decay hotspots.
    let mut incident_common_count: BTreeMap<String, usize> = BTreeMap::new();
    let mut incident_decay_sum: BTreeMap<String, f64> = BTreeMap::new();
    let mut removed_incident_count: BTreeMap<String, usize> = BTreeMap::new();
    let mut common_edge_rel_drift_sum = 0.0_f64;
    let mut common_edge_count = 0usize;

    for (key, edge_a) in &g_after.edges {
        if !g_before.edges.contains_key(key) {
            added_edges.push(redact_edge(edge_a, &mut redactions_applied));
        }
    }

    for (key, edge_b) in &g_before.edges {
        match g_after.edges.get(key) {
            None => {
                removed_edges.push(redact_edge(edge_b, &mut redactions_applied));
                *removed_incident_count
                    .entry(edge_b.from.clone())
                    .or_insert(0) += 1;
                *removed_incident_count.entry(edge_b.to.clone()).or_insert(0) += 1;
            }
            Some(edge_a) => {
                common_edge_count += 1;
                let delta = edge_a.weight - edge_b.weight;
                let denom = edge_b.weight.abs().max(1e-9);
                let rel_delta = delta / denom;
                common_edge_rel_drift_sum += rel_delta.abs().min(1.0);

                *incident_common_count
                    .entry(edge_b.from.clone())
                    .or_insert(0) += 1;
                *incident_common_count.entry(edge_b.to.clone()).or_insert(0) += 1;
                if delta < -FLOAT_EPSILON {
                    let decay_frac = ((-delta) / denom).clamp(0.0, 1.0);
                    *incident_decay_sum.entry(edge_b.from.clone()).or_insert(0.0) += decay_frac;
                    *incident_decay_sum.entry(edge_b.to.clone()).or_insert(0.0) += decay_frac;
                }

                if delta.abs() >= opts.weight_drift_threshold {
                    weight_drifted_edges.push(WeightDriftedEdge {
                        from: redact_str(&edge_b.from, &mut redactions_applied),
                        to: redact_str(&edge_b.to, &mut redactions_applied),
                        relation: redact_str(&edge_b.relation, &mut redactions_applied),
                        before_weight: edge_b.weight,
                        after_weight: edge_a.weight,
                        delta,
                        relative_delta: rel_delta,
                        scope: redact_str(&edge_a.scope, &mut redactions_applied),
                    });
                }
            }
        }
    }

    weight_drifted_edges.sort_by(|a, b| {
        b.delta
            .abs()
            .total_cmp(&a.delta.abs())
            .then_with(|| a.from.cmp(&b.from))
            .then_with(|| a.to.cmp(&b.to))
            .then_with(|| a.relation.cmp(&b.relation))
    });

    // 3. Emergent hubs: nodes whose degree expanded sharpest.
    let mut emergent_hubs: Vec<EmergentHub> = Vec::new();
    for (id, node_a) in &g_after.nodes {
        let before_deg = g_before.degrees.get(id).copied().unwrap_or(0);
        let after_deg = g_after.degrees.get(id).copied().unwrap_or(0);
        let delta = after_deg.saturating_sub(before_deg);
        if delta >= opts.emergent_hub_min_delta {
            let growth_ratio = if before_deg == 0 {
                after_deg as f64
            } else {
                after_deg as f64 / before_deg as f64
            };
            emergent_hubs.push(EmergentHub {
                node_id: redact_str(id, &mut redactions_applied),
                label: redact_str(&node_a.label, &mut redactions_applied),
                scope: redact_str(&node_a.scope, &mut redactions_applied),
                before_degree: before_deg,
                after_degree: after_deg,
                degree_delta: delta,
                growth_ratio,
            });
        }
    }
    emergent_hubs.sort_by(|a, b| {
        b.degree_delta
            .cmp(&a.degree_delta)
            .then_with(|| b.after_degree.cmp(&a.after_degree))
            .then_with(|| b.growth_ratio.total_cmp(&a.growth_ratio))
            .then_with(|| a.node_id.cmp(&b.node_id))
    });
    if opts.max_highlights > 0 && emergent_hubs.len() > opts.max_highlights {
        emergent_hubs.truncate(opts.max_highlights);
    }

    // 4. Broken bridges: removed edges disconnecting surviving endpoints & removed articulation nodes.
    let before_bridges = find_undirected_bridges(&g_before.nodes, &g_before.undirected_adj);

    // Precompute how each before-component fragmented across after-components.
    let mut before_comp_to_after_comps: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for (id, &b_comp) in &g_before.component_of {
        if let Some(&a_comp) = g_after.component_of.get(id) {
            before_comp_to_after_comps
                .entry(b_comp)
                .or_default()
                .insert(a_comp);
        }
    }

    let mut broken_bridges: Vec<BrokenBridge> = Vec::new();
    let mut seen_broken_edge_pairs: BTreeSet<(String, String, String)> = BTreeSet::new();

    for (key, edge_b) in &g_before.edges {
        if g_after.edges.contains_key(key) || edge_b.from == edge_b.to {
            continue;
        }
        let pair = canonical_pair(&edge_b.from, &edge_b.to);
        let was_articulation_bridge = before_bridges.contains(&pair);

        let endpoints_disconnected_after = match (
            g_after.component_of.get(&edge_b.from),
            g_after.component_of.get(&edge_b.to),
        ) {
            (Some(&cu), Some(&cv)) => cu != cv,
            _ => false,
        };

        if !endpoints_disconnected_after {
            continue;
        }

        if !seen_broken_edge_pairs.insert(key.clone()) {
            continue;
        }

        let component_increase = g_before
            .component_of
            .get(&edge_b.from)
            .and_then(|bc| before_comp_to_after_comps.get(bc))
            .map_or(1, |set| set.len().saturating_sub(1))
            .max(1);

        let from_lbl = g_before
            .nodes
            .get(&edge_b.from)
            .map_or(edge_b.from.as_str(), |n| n.label.as_str());
        let to_lbl = g_before
            .nodes
            .get(&edge_b.to)
            .map_or(edge_b.to.as_str(), |n| n.label.as_str());

        let from_red = redact_str(&edge_b.from, &mut redactions_applied);
        let to_red = redact_str(&edge_b.to, &mut redactions_applied);
        let rel_red = redact_str(&edge_b.relation, &mut redactions_applied);
        let label_red = redact_str(
            &format!("{from_lbl} --[{}]--> {to_lbl}", edge_b.relation),
            &mut redactions_applied,
        );

        let explanation_en = format!(
            "Removed bridge edge {} disconnected '{}' and '{}' (+{} component split).",
            label_red, from_red, to_red, component_increase
        );
        let explanation_th = format!(
            "การลบเส้นเชื่อมสะพาน {} ทำให้ '{}' และ '{}' ขาดการเชื่อมต่อกัน (แยกเพิ่ม +{} กลุ่ม)",
            label_red, from_red, to_red, component_increase
        );

        broken_bridges.push(BrokenBridge {
            kind: BrokenBridgeKind::RemovedEdge,
            from: Some(from_red),
            to: Some(to_red),
            relation: Some(rel_red),
            node_id: None,
            label: label_red,
            was_articulation_bridge,
            endpoints_disconnected_after: true,
            component_increase,
            fragmented_neighbors: Vec::new(),
            explanation_en,
            explanation_th,
        });
    }

    // Check removed articulation nodes whose surviving neighbors fragmented across components.
    for (id, node_b) in &g_before.nodes {
        if g_after.nodes.contains_key(id) {
            continue;
        }
        let Some(neighbors) = g_before.undirected_adj.get(id) else {
            continue;
        };
        let mut surviving_neighbors: Vec<String> = Vec::new();
        let mut after_comps: BTreeSet<usize> = BTreeSet::new();
        for nbr in neighbors.keys() {
            if let Some(&ac) = g_after.component_of.get(nbr) {
                surviving_neighbors.push(nbr.clone());
                after_comps.insert(ac);
            }
        }
        if after_comps.len() >= 2 {
            let component_increase = after_comps.len() - 1;
            let node_red = redact_str(id, &mut redactions_applied);
            let label_red = redact_str(&node_b.label, &mut redactions_applied);
            let frag_red: Vec<String> = surviving_neighbors
                .iter()
                .map(|n| redact_str(n, &mut redactions_applied))
                .collect();

            let explanation_en = format!(
                "Removed bridge node '{}' ({}) fragmented {} surviving neighbors into {} components.",
                label_red,
                node_red,
                frag_red.len(),
                after_comps.len()
            );
            let explanation_th = format!(
                "การลบโหนดสะพาน '{}' ({}) ทำให้โหนดเพื่อนบ้านที่เหลือ {} โหนดแตกออกเป็น {} กลุ่มที่ไม่เชื่อมกัน",
                label_red,
                node_red,
                frag_red.len(),
                after_comps.len()
            );

            broken_bridges.push(BrokenBridge {
                kind: BrokenBridgeKind::RemovedArticulationNode,
                from: None,
                to: None,
                relation: None,
                node_id: Some(node_red),
                label: label_red,
                was_articulation_bridge: true,
                endpoints_disconnected_after: true,
                component_increase,
                fragmented_neighbors: frag_red,
                explanation_en,
                explanation_th,
            });
        }
    }

    broken_bridges.sort_by(|a, b| {
        b.component_increase
            .cmp(&a.component_increase)
            .then_with(|| a.kind.cmp(&b.kind))
            .then_with(|| a.label.cmp(&b.label))
            .then_with(|| a.node_id.cmp(&b.node_id))
            .then_with(|| a.from.cmp(&b.from))
            .then_with(|| a.to.cmp(&b.to))
    });

    // 5. Knowledge decay hotspots on surviving nodes.
    let mut knowledge_decay_hotspots: Vec<KnowledgeDecayHotspot> = Vec::new();
    for (id, node_b) in &g_before.nodes {
        let Some(node_a) = g_after.nodes.get(id) else {
            continue;
        };
        let before_deg = g_before.degrees.get(id).copied().unwrap_or(0);
        let after_deg = g_after.degrees.get(id).copied().unwrap_or(0);
        let degree_loss = before_deg.saturating_sub(after_deg);
        let degree_loss_ratio = if before_deg > 0 {
            (degree_loss as f64 / before_deg as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let weight_drop = (node_b.weight - node_a.weight).max(0.0);
        let weight_drop_ratio = if node_b.weight > FLOAT_EPSILON {
            (weight_drop / node_b.weight).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let confidence_drop = (node_b.confidence - node_a.confidence).max(0.0);
        let confidence_drop_ratio = if node_b.confidence > FLOAT_EPSILON {
            (confidence_drop / node_b.confidence).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let common_cnt = incident_common_count.get(id).copied().unwrap_or(0);
        let avg_incident_edge_decay = if common_cnt > 0 {
            (incident_decay_sum.get(id).copied().unwrap_or(0.0) / common_cnt as f64)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };

        let removed_incident_edges = removed_incident_count.get(id).copied().unwrap_or(0);

        let decay_score = (0.35 * degree_loss_ratio
            + 0.25 * weight_drop_ratio
            + 0.20 * confidence_drop_ratio
            + 0.20 * avg_incident_edge_decay)
            .clamp(0.0, 1.0);

        if decay_score >= opts.decay_hotspot_threshold && decay_score > FLOAT_EPSILON {
            let node_red = redact_str(id, &mut redactions_applied);
            let label_red = redact_str(&node_a.label, &mut redactions_applied);
            let scope_red = redact_str(&node_a.scope, &mut redactions_applied);

            let mut parts_en = Vec::new();
            let mut parts_th = Vec::new();
            if degree_loss > 0 {
                parts_en.push(format!("degree -{degree_loss} ({before_deg}->{after_deg})"));
                parts_th.push(format!(
                    "เส้นเชื่อมลดลง {degree_loss} ({before_deg}->{after_deg})"
                ));
            }
            if weight_drop > FLOAT_EPSILON {
                parts_en.push(format!("weight -{weight_drop:.2}"));
                parts_th.push(format!("น้ำหนักลดลง {weight_drop:.2}"));
            }
            if confidence_drop > FLOAT_EPSILON {
                parts_en.push(format!("confidence -{confidence_drop:.2}"));
                parts_th.push(format!("ความเชื่อมั่นลดลง {confidence_drop:.2}"));
            }
            if avg_incident_edge_decay > FLOAT_EPSILON {
                parts_en.push(format!(
                    "incident edge decay {:.0}%",
                    avg_incident_edge_decay * 100.0
                ));
                parts_th.push(format!(
                    "น้ำหนักเส้นเชื่อมข้างเคียงลดลง {:.0}%",
                    avg_incident_edge_decay * 100.0
                ));
            }

            let reason_en = format!(
                "'{}' decay {:.2}: {}",
                label_red,
                decay_score,
                parts_en.join(", ")
            );
            let reason_th = format!(
                "'{}' ค่าการเสื่อมถอย {:.2}: {}",
                label_red,
                decay_score,
                parts_th.join(", ")
            );

            knowledge_decay_hotspots.push(KnowledgeDecayHotspot {
                node_id: node_red,
                label: label_red,
                scope: scope_red,
                decay_score,
                degree_loss,
                weight_drop,
                confidence_drop,
                avg_incident_edge_decay,
                removed_incident_edges,
                reason_en,
                reason_th,
            });
        }
    }

    knowledge_decay_hotspots.sort_by(|a, b| {
        b.decay_score
            .total_cmp(&a.decay_score)
            .then_with(|| b.degree_loss.cmp(&a.degree_loss))
            .then_with(|| a.node_id.cmp(&b.node_id))
    });
    if opts.max_highlights > 0 && knowledge_decay_hotspots.len() > opts.max_highlights {
        knowledge_decay_hotspots.truncate(opts.max_highlights);
    }

    // 6. Composite bounded structural drift score in [0.0, 1.0].
    let union_nodes = g_before
        .nodes
        .keys()
        .chain(g_after.nodes.keys())
        .collect::<BTreeSet<_>>()
        .len();
    let union_edges = g_before
        .edges
        .keys()
        .chain(g_after.edges.keys())
        .collect::<BTreeSet<_>>()
        .len();

    let node_churn = if union_nodes == 0 {
        0.0
    } else {
        ((added_nodes.len() as f64
            + removed_nodes.len() as f64
            + 0.5 * modified_nodes.len() as f64)
            / union_nodes as f64)
            .clamp(0.0, 1.0)
    };

    let edge_churn = if union_edges == 0 {
        0.0
    } else {
        ((added_edges.len() as f64
            + removed_edges.len() as f64
            + 0.5 * weight_drifted_edges.len() as f64)
            / union_edges as f64)
            .clamp(0.0, 1.0)
    };

    let mean_weight_drift = if common_edge_count == 0 {
        0.0
    } else {
        (common_edge_rel_drift_sum / common_edge_count as f64).clamp(0.0, 1.0)
    };

    let comp_delta = g_after
        .component_count
        .abs_diff(g_before.component_count) as f64;
    let comp_denom = g_before.component_count.max(g_after.component_count).max(1) as f64;
    let bridge_pressure = if g_before.edges.is_empty() && g_before.nodes.is_empty() {
        0.0
    } else {
        (broken_bridges.len() as f64 / g_before.edges.len().max(1) as f64).clamp(0.0, 1.0)
    };
    let topo_disruption = (0.5 * (comp_delta / comp_denom) + 0.5 * bridge_pressure).clamp(0.0, 1.0);

    let structural_drift_score = if union_nodes == 0 && union_edges == 0 {
        0.0
    } else {
        let weighted = if union_edges == 0 {
            // Node-only graphs weight node churn directly.
            0.80 * node_churn + 0.20 * topo_disruption
        } else {
            0.35 * node_churn
                + 0.35 * edge_churn
                + 0.15 * mean_weight_drift
                + 0.15 * topo_disruption
        };
        if weighted.is_finite() {
            weighted.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };

    let drift_severity = DriftSeverity::from_score(structural_drift_score);

    let scope_label = match &effective_scopes {
        Some(scopes) => scopes.join(","),
        None => {
            if !after.scope.trim().is_empty() {
                after.scope.trim().to_string()
            } else if !before.scope.trim().is_empty() {
                before.scope.trim().to_string()
            } else {
                "all".to_string()
            }
        }
    };
    let scope_red = redact_str(&scope_label, &mut redactions_applied);

    let summary_en = format!(
        "Graph diff ({} -> {}, scope={}): drift {:.3} ({}) | nodes +{} -{} ~{} ({}->{}) | edges +{} -{} ~{} ({}->{}) | emergent hubs: {}, broken bridges: {}, decay hotspots: {}.",
        before.timestamp,
        after.timestamp,
        scope_red,
        structural_drift_score,
        drift_severity.as_str(),
        added_nodes.len(),
        removed_nodes.len(),
        modified_nodes.len(),
        g_before.nodes.len(),
        g_after.nodes.len(),
        added_edges.len(),
        removed_edges.len(),
        weight_drifted_edges.len(),
        g_before.edges.len(),
        g_after.edges.len(),
        emergent_hubs.len(),
        broken_bridges.len(),
        knowledge_decay_hotspots.len(),
    );

    let summary_th = format!(
        "ผลต่างกราฟความรู้ ({} -> {}, ขอบเขต={}): ค่าการเปลี่ยนแปลงโครงสร้าง {:.3} (ระดับ{}) | โหนด +{} -{} แก้ไข {} ({}->{}) | เส้นเชื่อม +{} -{} น้ำหนักเปลี่ยน {} ({}->{}) | ฮับเกิดใหม่: {}, สะพานขาด: {}, จุดความรู้เสื่อมถอย: {}",
        before.timestamp,
        after.timestamp,
        scope_red,
        structural_drift_score,
        drift_severity.label_th(),
        added_nodes.len(),
        removed_nodes.len(),
        modified_nodes.len(),
        g_before.nodes.len(),
        g_after.nodes.len(),
        added_edges.len(),
        removed_edges.len(),
        weight_drifted_edges.len(),
        g_before.edges.len(),
        g_after.edges.len(),
        emergent_hubs.len(),
        broken_bridges.len(),
        knowledge_decay_hotspots.len(),
    );

    Ok(GraphDiffReport {
        before_timestamp: before.timestamp.clone(),
        after_timestamp: after.timestamp.clone(),
        scope: scope_red,
        before_node_count: g_before.nodes.len(),
        after_node_count: g_after.nodes.len(),
        before_edge_count: g_before.edges.len(),
        after_edge_count: g_after.edges.len(),
        before_components: g_before.component_count,
        after_components: g_after.component_count,
        added_nodes,
        removed_nodes,
        modified_nodes,
        added_edges,
        removed_edges,
        weight_drifted_edges,
        emergent_hubs,
        broken_bridges,
        knowledge_decay_hotspots,
        structural_drift_score,
        drift_severity,
        redactions_applied,
        summary_en,
        summary_th,
    })
}

/// Computes a temporal & structural diff between two `as_of` timestamps over a
/// bi-temporal [`KnowledgeGraphSnapshot`].
pub fn diff_bitemporal_knowledge_graph(
    kg: &KnowledgeGraphSnapshot,
    from_as_of: &str,
    to_as_of: &str,
    opts: &GraphDiffOptions,
) -> Result<GraphDiffReport> {
    let from_dt = parse_temporal_ts(from_as_of)?;
    let to_dt = parse_temporal_ts(to_as_of)?;
    if to_dt < from_dt {
        bail!(
            "to_as_of ({to_as_of:?}) must be greater than or equal to from_as_of ({from_as_of:?})"
        );
    }

    let before_kg = filter_snapshot_as_of(kg, from_as_of)?;
    let after_kg = filter_snapshot_as_of(kg, to_as_of)?;

    let before_snap = GraphSnapshot::from_knowledge_graph(&before_kg, Some(from_as_of), None);
    let after_snap = GraphSnapshot::from_knowledge_graph(&after_kg, Some(to_as_of), None);

    diff_graph_snapshots(&before_snap, &after_snap, opts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_before_after() -> (GraphSnapshot, GraphSnapshot) {
        let mut before = GraphSnapshot::new("2026-01-01T00:00:00Z", "eng");
        for id in ["A", "B", "C", "D", "Legacy"] {
            before.add_node(SnapshotNode::new(id, id, "service", "eng"));
        }
        before.add_edge(SnapshotEdge::new("A", "B", "depends_on", 1.0, "eng"));
        before.add_edge(SnapshotEdge::new("B", "C", "depends_on", 1.0, "eng"));
        before.add_edge(SnapshotEdge::new("C", "D", "depends_on", 1.0, "eng"));
        before.add_edge(SnapshotEdge::new("Legacy", "A", "uses", 1.0, "eng"));

        let mut after = GraphSnapshot::new("2026-02-01T00:00:00Z", "eng");
        for id in ["A", "B", "C", "D", "E", "F"] {
            after.add_node(SnapshotNode::new(id, id, "service", "eng"));
        }
        // Keep A->B with drifted weight; remove bridge B->C (disconnecting {A,B} from {C,D})
        after.add_edge(SnapshotEdge::new("A", "B", "depends_on", 0.4, "eng"));
        after.add_edge(SnapshotEdge::new("C", "D", "depends_on", 1.0, "eng"));
        // Make A an emergent hub by adding new edges A->E, A->F
        after.add_edge(SnapshotEdge::new("A", "E", "impacts", 1.0, "eng"));
        after.add_edge(SnapshotEdge::new("A", "F", "impacts", 1.0, "eng"));
        // Also add a third new edge to A so delta is +2 (before deg 2 -> after deg 3..4)
        after.add_edge(SnapshotEdge::new("E", "A", "depends_on", 1.0, "eng"));

        (before, after)
    }

    #[test]
    fn identical_snapshots_have_zero_drift() {
        let (before, _) = sample_before_after();
        let report = diff_graph_snapshots(&before, &before, &GraphDiffOptions::default()).unwrap();
        assert_eq!(report.structural_drift_score, 0.0);
        assert_eq!(report.drift_severity, DriftSeverity::Stable);
        assert!(report.added_nodes.is_empty());
        assert!(report.removed_nodes.is_empty());
        assert!(report.modified_nodes.is_empty());
        assert!(report.added_edges.is_empty());
        assert!(report.removed_edges.is_empty());
        assert!(report.weight_drifted_edges.is_empty());
        assert!(report.emergent_hubs.is_empty());
        assert!(report.broken_bridges.is_empty());
        assert!(report.knowledge_decay_hotspots.is_empty());
    }

    #[test]
    fn detects_added_removed_drifted_emergent_hubs_and_broken_bridges() {
        let (before, after) = sample_before_after();
        let report = diff_graph_snapshots(&before, &after, &GraphDiffOptions::default()).unwrap();

        assert_eq!(report.added_nodes.len(), 2); // E, F
        assert_eq!(report.removed_nodes.len(), 1); // Legacy
        assert_eq!(report.weight_drifted_edges.len(), 1);
        assert_eq!(report.weight_drifted_edges[0].from, "A");
        assert_eq!(report.weight_drifted_edges[0].to, "B");
        assert!((report.weight_drifted_edges[0].delta - (-0.6)).abs() < 1e-9);

        assert!(!report.emergent_hubs.is_empty());
        assert_eq!(report.emergent_hubs[0].node_id, "A");

        assert_eq!(report.broken_bridges.len(), 1);
        assert_eq!(report.broken_bridges[0].kind, BrokenBridgeKind::RemovedEdge);
        assert_eq!(report.broken_bridges[0].from.as_deref(), Some("B"));
        assert_eq!(report.broken_bridges[0].to.as_deref(), Some("C"));
        assert!(report.broken_bridges[0].was_articulation_bridge);
        assert!(report.broken_bridges[0].endpoints_disconnected_after);

        assert!(report.structural_drift_score > 0.0 && report.structural_drift_score <= 1.0);
        assert!(report.summary_en.contains("Graph diff"));
        assert!(report.summary_th.contains("ผลต่างกราฟความรู้"));
    }

    #[test]
    fn enforces_fail_closed_scope_isolation_and_secret_redaction() {
        let mut before = GraphSnapshot::new("2026-01-01T00:00:00Z", "public");
        before.add_node(SnapshotNode::new("pub-1", "PublicNode", "concept", "public"));
        before.add_node(SnapshotNode::new(
            "sec-1",
            concat!("SecretNode sk-", "proj-abcdefghijklmnopqrstuvwxyz123456"),
            "concept",
            "secret",
        ));

        let mut after = GraphSnapshot::new("2026-02-01T00:00:00Z", "public");
        after.add_node(SnapshotNode::new(
            "pub-1",
            concat!("PublicNode ghp", "_1234567890abcdefghijklmnopqrstuvwxyz"),
            "concept",
            "public",
        ));
        after.add_node(SnapshotNode::new("pub-2", "NewPublic", "concept", "public"));
        after.add_edge(SnapshotEdge::new("pub-1", "pub-2", "impacts", 1.0, "public"));
        // Cross-scope edge attempting to leak sec-1
        after.add_edge(SnapshotEdge::new("pub-1", "sec-1", "impacts", 1.0, "public"));

        // Empty allowed_scopes fails closed.
        let empty_opts = GraphDiffOptions {
            allowed_scopes: Some(Vec::new()),
            ..GraphDiffOptions::default()
        };
        assert!(diff_graph_snapshots(&before, &after, &empty_opts).is_err());

        // Guest scoped to ["public"] sees only public nodes/edges and secrets are redacted.
        let guest_opts = GraphDiffOptions {
            allowed_scopes: Some(vec!["public".to_string()]),
            ..GraphDiffOptions::default()
        };
        let report = diff_graph_snapshots(&before, &after, &guest_opts).unwrap();
        assert_eq!(report.before_node_count, 1);
        assert_eq!(report.after_node_count, 2);
        assert_eq!(report.after_edge_count, 1);
        assert!(report.redactions_applied >= 1);
        let serialized = serde_json::to_string(&report).unwrap();
        assert!(!serialized.contains("sec-1"));
        assert!(!serialized.contains("SecretNode"));
        assert!(!serialized.contains("1234567890abcdefghijklmnopqrstuvwxyz"));
        assert!(serialized.contains("[REDACTED]"));
    }
}
