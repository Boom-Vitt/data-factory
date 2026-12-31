//! Phase 67: Causal & Dependency Multi-Hop Path Reasoner (100% Pure Rust).
//!
//! Performs deterministic, typed, directed multi-hop causal and dependency reasoning
//! over a [`CausalGraph`] (constructed explicitly from [`CausalEdge`] records or lifted
//! from a [`KnowledgeGraphSnapshot`]).
//!
//! Key guarantees:
//! - Typed causal & dependency relations (`CausedBy`, `DependsOn`, `Blocks`, `Supersedes`,
//!   `Fixes`, `Mitigates`, `Impacts`).
//! - Bounded multi-hop traversal (`1..=MAX_CAUSAL_HOPS`, where `MAX_CAUSAL_HOPS == 8`)
//!   supporting both forward downstream blast-radius search and backward upstream
//!   root-cause traversal, with optional target pinning.
//! - Path-scoped cycle guard (never revisits any node already on the active path) so
//!   cyclic graphs always terminate while diamond DAGs still enumerate all simple paths.
//! - Multiplicative confidence attenuation (`edge_conf * hop_decay` per hop) with
//!   deterministic ranking.
//! - Point-in-time `as_of` temporal filtering over `[valid_from, valid_until)`.
//! - Fail-closed scope isolation via [`crate::brain::tokens::narrow_scopes`].
//! - Automatic secret redaction via [`crate::redact::redact_secrets`] on all emitted
//!   labels, evidence references, and bilingual EN+TH explanations.

use anyhow::{anyhow, bail, Result};
use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use crate::brain::tokens::narrow_scopes;
use crate::brain::types::KnowledgeGraphSnapshot;
use crate::graphrag::temporal::{analyze_bitemporal_graph, parse_temporal_ts};
use crate::redact::redact_secrets;

/// Hard upper bound on multi-hop causal traversal depth.
pub const MAX_CAUSAL_HOPS: usize = 8;
/// Default multi-hop causal traversal depth.
pub const DEFAULT_CAUSAL_HOPS: usize = 4;
/// Default per-hop multiplicative confidence attenuation factor.
pub const DEFAULT_HOP_DECAY: f64 = 0.85;
/// Default maximum number of ranked causal chains returned.
pub const DEFAULT_MAX_PATHS: usize = 32;
/// Hard ceiling on returned paths to prevent unbounded output growth.
pub const MAX_RETURNED_PATHS: usize = 512;
/// Safety budget on expanded search states to guarantee termination on dense graphs.
const MAX_EXPLORED_STATES: usize = 32_768;

fn default_causal_hops() -> usize {
    DEFAULT_CAUSAL_HOPS
}

fn default_hop_decay() -> f64 {
    DEFAULT_HOP_DECAY
}

fn default_max_paths() -> usize {
    DEFAULT_MAX_PATHS
}

/// Typed directed causal or dependency relation between two graph entities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalRelation {
    CausedBy,
    DependsOn,
    Blocks,
    Supersedes,
    Fixes,
    Mitigates,
    Impacts,
}

impl CausalRelation {
    /// Canonical snake_case English relation identifier.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::CausedBy => "caused_by",
            Self::DependsOn => "depends_on",
            Self::Blocks => "blocks",
            Self::Supersedes => "supersedes",
            Self::Fixes => "fixes",
            Self::Mitigates => "mitigates",
            Self::Impacts => "impacts",
        }
    }

    /// Thai human-readable label for bilingual path explanations.
    pub fn label_th(&self) -> &'static str {
        match self {
            Self::CausedBy => "เกิดจาก",
            Self::DependsOn => "ขึ้นอยู่กับ",
            Self::Blocks => "บล็อก",
            Self::Supersedes => "แทนที่",
            Self::Fixes => "แก้ไข",
            Self::Mitigates => "บรรเทา",
            Self::Impacts => "ส่งผลกระทบต่อ",
        }
    }

    /// Parses a graph relation string (case/separator insensitive) into a [`CausalRelation`].
    pub fn from_relation_str(raw: &str) -> Option<Self> {
        let norm = raw.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        match norm.as_str() {
            "caused_by" | "causedby" | "root_cause" | "triggered_by" => Some(Self::CausedBy),
            "depends_on" | "dependson" | "requires" | "uses" | "built_with" | "runs_on" => {
                Some(Self::DependsOn)
            }
            "blocks" | "prevents" | "halts" => Some(Self::Blocks),
            "supersedes" | "replaces" | "migrated_to" => Some(Self::Supersedes),
            "fixes" | "resolves" | "patches" | "repairs" => Some(Self::Fixes),
            "mitigates" | "alleviates" | "reduces_risk" => Some(Self::Mitigates),
            "impacts" | "affects" | "causes" | "triggers" => Some(Self::Impacts),
            _ => None,
        }
    }
}

/// Traversal direction for multi-hop causal path reasoning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraversalDirection {
    /// Follow directed edges `from -> to` (downstream blast-radius / dependency fan-out).
    #[default]
    Forward,
    /// Follow directed edges in reverse `to -> from` (upstream root-cause / provenance search).
    Backward,
}

/// Node metadata inside a [`CausalGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalNode {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub scope: String,
}

impl CausalNode {
    /// Creates a new [`CausalNode`] with canonical id, label, kind, and scope.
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
            scope: scope.into(),
        }
    }
}

/// Typed, temporally-bounded, scope-tagged directed causal edge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CausalEdge {
    pub from: String,
    pub to: String,
    pub relation: CausalRelation,
    pub confidence: f64,
    #[serde(default)]
    pub valid_from: Option<String>,
    #[serde(default)]
    pub valid_until: Option<String>,
    #[serde(default)]
    pub scope: String,
    #[serde(default)]
    pub evidence_id: Option<String>,
}

/// Deterministic directed multi-graph of causal & dependency relationships.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CausalGraph {
    pub nodes: BTreeMap<String, CausalNode>,
    pub edges: Vec<CausalEdge>,
}

impl CausalGraph {
    /// Creates an empty [`CausalGraph`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or updates a node in the causal graph.
    pub fn add_node(&mut self, node: CausalNode) -> Result<()> {
        let id = node.id.trim().to_string();
        if id.is_empty() {
            bail!("causal node id must not be empty");
        }
        let label = if node.label.trim().is_empty() {
            id.clone()
        } else {
            node.label.trim().to_string()
        };
        self.nodes.insert(
            id.clone(),
            CausalNode {
                id,
                label,
                kind: node.kind.trim().to_string(),
                scope: node.scope.trim().to_string(),
            },
        );
        Ok(())
    }

    /// Adds a validated directed [`CausalEdge`] to the graph, registering missing endpoints.
    pub fn add_edge(&mut self, edge: CausalEdge) -> Result<()> {
        let from = edge.from.trim().to_string();
        let to = edge.to.trim().to_string();
        if from.is_empty() || to.is_empty() {
            bail!("causal edge endpoints `from` and `to` must not be empty");
        }
        if !edge.confidence.is_finite() || !(0.0..=1.0).contains(&edge.confidence) {
            bail!(
                "causal edge confidence must be finite and within [0.0, 1.0], got {}",
                edge.confidence
            );
        }
        let scope = edge.scope.trim().to_string();
        // Auto-registered endpoints leave node-level scope empty so their visibility
        // is governed fail-closed by the scopes of incident edges (order-independent).
        self.nodes.entry(from.clone()).or_insert_with(|| CausalNode {
            id: from.clone(),
            label: from.clone(),
            kind: "entity".to_string(),
            scope: String::new(),
        });
        self.nodes.entry(to.clone()).or_insert_with(|| CausalNode {
            id: to.clone(),
            label: to.clone(),
            kind: "entity".to_string(),
            scope: String::new(),
        });

        self.edges.push(CausalEdge {
            from,
            to,
            relation: edge.relation,
            confidence: edge.confidence,
            valid_from: edge
                .valid_from
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            valid_until: edge
                .valid_until
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            scope,
            evidence_id: edge
                .evidence_id
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
        });
        Ok(())
    }

    /// Builds a [`CausalGraph`] from an explicit list of [`CausalEdge`] entries.
    pub fn from_edges(edges: Vec<CausalEdge>) -> Result<Self> {
        let mut graph = Self::new();
        for edge in edges {
            graph.add_edge(edge)?;
        }
        Ok(graph)
    }

    /// Lifts a [`KnowledgeGraphSnapshot`] into a [`CausalGraph`], inferring `valid_until`
    /// bounds for superseded facts via the bi-temporal analyzer.
    pub fn from_knowledge_graph(snapshot: &KnowledgeGraphSnapshot) -> Self {
        let mut graph = Self::new();
        let analysis = analyze_bitemporal_graph(snapshot);
        let valid_to_by_edge: BTreeMap<&str, Option<&str>> = analysis
            .facts
            .iter()
            .map(|f| (f.edge_id.as_str(), f.valid_to.as_deref()))
            .collect();

        let mut entity_scope: BTreeMap<&str, String> = BTreeMap::new();
        for entity in &snapshot.entities {
            let scope = entity
                .namespaces
                .first()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "default".to_string());
            entity_scope.insert(entity.id.as_str(), scope.clone());
            let _ = graph.add_node(CausalNode {
                id: entity.id.clone(),
                label: if entity.name.trim().is_empty() {
                    entity.id.clone()
                } else {
                    entity.name.clone()
                },
                kind: entity.entity_type.as_str().to_string(),
                scope,
            });
        }

        for edge in &snapshot.edges {
            let Some(relation) = CausalRelation::from_relation_str(&edge.relation) else {
                continue;
            };
            let confidence = if edge.weight.is_finite() && edge.weight > 0.0 {
                let ev_bonus = 0.05 * (edge.evidence.len().min(4) as f64);
                (0.55 + 0.15 * (1.0 + edge.weight).ln() + ev_bonus).clamp(0.1, 0.99)
            } else {
                0.5
            };
            let scope = entity_scope
                .get(edge.source_id.as_str())
                .cloned()
                .or_else(|| entity_scope.get(edge.target_id.as_str()).cloned())
                .unwrap_or_else(|| "default".to_string());
            let valid_from = {
                let fs = edge.first_seen.trim();
                if fs.is_empty() {
                    None
                } else {
                    Some(fs.to_string())
                }
            };
            let valid_until = valid_to_by_edge
                .get(edge.id.as_str())
                .and_then(|opt| opt.map(ToString::to_string));
            let evidence_id = edge
                .source_chunk_ids
                .first()
                .cloned()
                .or_else(|| Some(edge.id.clone()));

            let _ = graph.add_edge(CausalEdge {
                from: edge.source_id.clone(),
                to: edge.target_id.clone(),
                relation,
                confidence,
                valid_from,
                valid_until,
                scope,
                evidence_id,
            });
        }

        graph
    }
}

/// Request parameters for multi-hop causal path reasoning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CausalQuery {
    pub source: String,
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub direction: TraversalDirection,
    #[serde(default = "default_causal_hops")]
    pub max_hops: usize,
    #[serde(default = "default_hop_decay")]
    pub hop_decay: f64,
    #[serde(default)]
    pub min_confidence: f64,
    #[serde(default)]
    pub as_of: Option<String>,
    #[serde(default)]
    pub requested_scope: Option<String>,
    #[serde(default)]
    pub allowed_scopes: Option<Vec<String>>,
    #[serde(default)]
    pub allowed_relations: Option<Vec<CausalRelation>>,
    #[serde(default = "default_max_paths")]
    pub max_paths: usize,
}

impl Default for CausalQuery {
    fn default() -> Self {
        Self {
            source: String::new(),
            target: None,
            direction: TraversalDirection::Forward,
            max_hops: DEFAULT_CAUSAL_HOPS,
            hop_decay: DEFAULT_HOP_DECAY,
            min_confidence: 0.0,
            as_of: None,
            requested_scope: None,
            allowed_scopes: None,
            allowed_relations: None,
            max_paths: DEFAULT_MAX_PATHS,
        }
    }
}

impl CausalQuery {
    /// Creates a targeted forward query between `source` and `target`.
    pub fn between(source: impl Into<String>, target: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            target: Some(target.into()),
            ..Self::default()
        }
    }

    /// Creates an open downstream blast-radius query from `source`.
    pub fn blast_radius(source: impl Into<String>, max_hops: usize) -> Self {
        Self {
            source: source.into(),
            target: None,
            direction: TraversalDirection::Forward,
            max_hops,
            ..Self::default()
        }
    }

    /// Creates an open upstream root-cause query starting at `symptom` and walking backward.
    pub fn root_causes(symptom: impl Into<String>, max_hops: usize) -> Self {
        Self {
            source: symptom.into(),
            target: None,
            direction: TraversalDirection::Backward,
            max_hops,
            ..Self::default()
        }
    }
}

/// One traversed hop within a [`CausalChain`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CausalStep {
    pub from: String,
    pub from_label: String,
    pub to: String,
    pub to_label: String,
    pub edge_from: String,
    pub edge_to: String,
    pub relation: CausalRelation,
    pub reversed: bool,
    pub edge_confidence: f64,
    pub cumulative_confidence: f64,
    pub scope: String,
    pub evidence_id: Option<String>,
    pub valid_from: Option<String>,
    pub valid_until: Option<String>,
}

/// A single ranked, cycle-free causal/dependency chain with bilingual explanations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CausalChain {
    pub node_ids: Vec<String>,
    pub node_labels: Vec<String>,
    pub steps: Vec<CausalStep>,
    pub hops: usize,
    pub confidence: f64,
    pub path_display_en: String,
    pub path_display_th: String,
    pub explanation_en: String,
    pub explanation_th: String,
}

/// Complete deterministic output of [`find_causal_paths`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CausalQueryResult {
    pub source: String,
    pub target: Option<String>,
    pub direction: TraversalDirection,
    pub max_hops: usize,
    pub as_of: Option<String>,
    pub chains: Vec<CausalChain>,
    pub reached_nodes: Vec<String>,
    pub terminal_nodes: Vec<String>,
    pub cycles_avoided: usize,
    pub truncated: bool,
    pub redactions_applied: usize,
    pub summary_en: String,
    pub summary_th: String,
}

/// Fail-closed scope check against an optional effective scope allowlist.
///
/// - When `effective_scopes` is `None` (unrestricted master/local caller), returns `true`.
/// - When `effective_scopes` is `Some(allowed)`, returns `false` if `allowed` is empty or
///   `item_scope` is empty/whitespace; otherwise matches ASCII case-insensitively.
pub fn scope_allows(item_scope: &str, effective_scopes: Option<&[String]>) -> bool {
    let Some(allowed) = effective_scopes else {
        return true;
    };
    if allowed.is_empty() {
        return false;
    }
    let clean = item_scope.trim();
    if clean.is_empty() {
        return false;
    }
    allowed.iter().any(|s| s.eq_ignore_ascii_case(clean))
}

fn parse_edge_bound_ts(raw: &str, end_of_day: bool) -> Option<DateTime<Utc>> {
    if raw.contains('\0') {
        return None;
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.with_timezone(&Utc));
    }
    if trimmed.is_ascii()
        && trimmed.len() == 10
        && trimmed.as_bytes()[4] == b'-'
        && trimmed.as_bytes()[7] == b'-'
    {
        if let Ok(date) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
            let naive = if end_of_day {
                date.and_hms_opt(23, 59, 59)
            } else {
                date.and_hms_opt(0, 0, 0)
            }?;
            return Some(naive.and_utc());
        }
    }
    None
}

fn edge_is_valid_at(edge: &CausalEdge, as_of: DateTime<Utc>) -> bool {
    if let Some(vf_raw) = edge.valid_from.as_deref() {
        let trimmed = vf_raw.trim();
        if !trimmed.is_empty() {
            let Some(vf) = parse_edge_bound_ts(trimmed, false) else {
                return false;
            };
            if vf > as_of {
                return false;
            }
        }
    }
    if let Some(vu_raw) = edge.valid_until.as_deref() {
        let trimmed = vu_raw.trim();
        if !trimmed.is_empty() {
            let Some(vu) = parse_edge_bound_ts(trimmed, false) else {
                return false;
            };
            if as_of >= vu {
                return false;
            }
        }
    }
    true
}

fn redact_field(text: &str, redaction_counter: &mut usize) -> String {
    let (redacted, count) = redact_secrets(text);
    *redaction_counter = redaction_counter.saturating_add(count);
    redacted
}

fn resolve_node_id(
    graph: &CausalGraph,
    visible_nodes: &BTreeSet<String>,
    query: &str,
) -> Option<String> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return None;
    }
    if visible_nodes.contains(trimmed) {
        return Some(trimmed.to_string());
    }
    let lowered = trimmed.to_lowercase();
    for id in visible_nodes {
        if id.to_lowercase() == lowered {
            return Some(id.clone());
        }
    }
    for id in visible_nodes {
        if let Some(node) = graph.nodes.get(id) {
            if node.label.trim().to_lowercase() == lowered {
                return Some(id.clone());
            }
        }
    }
    None
}

fn node_label(graph: &CausalGraph, id: &str) -> String {
    graph
        .nodes
        .get(id)
        .map(|n| n.label.trim())
        .filter(|l| !l.is_empty())
        .map_or_else(|| id.to_string(), ToString::to_string)
}

#[derive(Debug, Clone)]
struct AdjEdge<'a> {
    next_node: String,
    edge: &'a CausalEdge,
    reversed: bool,
}

fn format_chain_display_en(steps: &[CausalStep]) -> String {
    let Some(first) = steps.first() else {
        return String::new();
    };
    let mut out = first.from_label.clone();
    for step in steps {
        if step.reversed {
            out.push_str(&format!(
                " <--[{}]-- {}",
                step.relation.as_str(),
                step.to_label
            ));
        } else {
            out.push_str(&format!(
                " --[{}]--> {}",
                step.relation.as_str(),
                step.to_label
            ));
        }
    }
    out
}

fn format_chain_display_th(steps: &[CausalStep]) -> String {
    let Some(first) = steps.first() else {
        return String::new();
    };
    let mut out = first.from_label.clone();
    for step in steps {
        if step.reversed {
            out.push_str(&format!(
                " <--[{}]-- {}",
                step.relation.label_th(),
                step.to_label
            ));
        } else {
            out.push_str(&format!(
                " --[{}]--> {}",
                step.relation.label_th(),
                step.to_label
            ));
        }
    }
    out
}

fn chain_relation_key(chain: &CausalChain) -> Vec<(bool, CausalRelation)> {
    chain
        .steps
        .iter()
        .map(|s| (s.reversed, s.relation))
        .collect()
}

/// Executes deterministic typed multi-hop causal & dependency path reasoning over `graph`.
pub fn find_causal_paths(graph: &CausalGraph, req: &CausalQuery) -> Result<CausalQueryResult> {
    let source_raw = req.source.trim();
    if source_raw.is_empty() {
        bail!("causal query `source` must not be empty");
    }
    if req.max_hops == 0 || req.max_hops > MAX_CAUSAL_HOPS {
        bail!(
            "causal query `max_hops` must be within 1..={MAX_CAUSAL_HOPS}, got {}",
            req.max_hops
        );
    }
    if !req.hop_decay.is_finite() || req.hop_decay <= 0.0 || req.hop_decay > 1.0 {
        bail!(
            "causal query `hop_decay` must be finite and within (0.0, 1.0], got {}",
            req.hop_decay
        );
    }
    if !req.min_confidence.is_finite() || !(0.0..=1.0).contains(&req.min_confidence) {
        bail!(
            "causal query `min_confidence` must be finite and within [0.0, 1.0], got {}",
            req.min_confidence
        );
    }

    let effective_scopes = narrow_scopes(
        req.requested_scope.as_deref(),
        req.allowed_scopes.as_deref(),
    )?;

    let as_of_dt = match req.as_of.as_deref() {
        Some(raw) if !raw.trim().is_empty() => Some(parse_temporal_ts(raw)?),
        Some(_) => bail!("causal query `as_of` must not be blank when provided"),
        None => None,
    };

    let relation_filter: Option<BTreeSet<CausalRelation>> = req
        .allowed_relations
        .as_ref()
        .filter(|rels| !rels.is_empty())
        .map(|rels| rels.iter().copied().collect());

    let max_paths = req.max_paths.min(MAX_RETURNED_PATHS);

    // Partition explicitly-scoped nodes fail-closed by scope.
    // Nodes with an empty node-level scope (e.g. auto-registered from edges) become visible
    // only when connected by at least one scope-permitted edge (or for unrestricted callers).
    let mut visible_nodes: BTreeSet<String> = BTreeSet::new();
    let mut disallowed_nodes: BTreeSet<String> = BTreeSet::new();
    for (id, node) in &graph.nodes {
        let node_scope = node.scope.trim();
        if effective_scopes.is_none() {
            visible_nodes.insert(id.clone());
        } else if !node_scope.is_empty() {
            if scope_allows(node_scope, effective_scopes.as_deref()) {
                visible_nodes.insert(id.clone());
            } else {
                disallowed_nodes.insert(id.clone());
            }
        }
    }

    // Build deterministic adjacency list strictly from scope-permitted, temporally-valid edges.
    let mut adj: BTreeMap<String, Vec<AdjEdge<'_>>> = BTreeMap::new();
    for edge in &graph.edges {
        if !edge.confidence.is_finite() || !(0.0..=1.0).contains(&edge.confidence) {
            continue;
        }
        if !scope_allows(&edge.scope, effective_scopes.as_deref()) {
            continue;
        }
        if let Some(allowed_rels) = &relation_filter {
            if !allowed_rels.contains(&edge.relation) {
                continue;
            }
        }
        if let Some(as_of) = as_of_dt {
            if !edge_is_valid_at(edge, as_of) {
                continue;
            }
        }

        // Fail-closed: if either endpoint is explicitly scoped outside the allowlist,
        // drop the edge so cross-scope entities cannot leak.
        if disallowed_nodes.contains(&edge.from) || disallowed_nodes.contains(&edge.to) {
            continue;
        }
        visible_nodes.insert(edge.from.clone());
        visible_nodes.insert(edge.to.clone());

        match req.direction {
            TraversalDirection::Forward => {
                adj.entry(edge.from.clone()).or_default().push(AdjEdge {
                    next_node: edge.to.clone(),
                    edge,
                    reversed: false,
                });
            }
            TraversalDirection::Backward => {
                adj.entry(edge.to.clone()).or_default().push(AdjEdge {
                    next_node: edge.from.clone(),
                    edge,
                    reversed: true,
                });
            }
        }
    }

    for neighbors in adj.values_mut() {
        neighbors.sort_by(|a, b| {
            a.next_node
                .cmp(&b.next_node)
                .then_with(|| a.edge.relation.cmp(&b.edge.relation))
                .then_with(|| b.edge.confidence.total_cmp(&a.edge.confidence))
                .then_with(|| a.edge.scope.cmp(&b.edge.scope))
                .then_with(|| a.edge.evidence_id.cmp(&b.edge.evidence_id))
        });
    }

    let mut redactions_applied = 0usize;
    let source_display = redact_field(source_raw, &mut redactions_applied);
    let target_display = req
        .target
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| redact_field(s, &mut redactions_applied));

    let Some(start_id) = resolve_node_id(graph, &visible_nodes, source_raw) else {
        let summary_en = format!(
            "No visible causal paths found from '{}' within scope and temporal bounds.",
            source_display
        );
        let summary_th = format!(
            "ไม่พบเส้นทางเหตุและผลจาก '{}' ภายใต้ขอบเขตและช่วงเวลาที่กำหนด",
            source_display
        );
        return Ok(CausalQueryResult {
            source: source_display,
            target: target_display,
            direction: req.direction,
            max_hops: req.max_hops,
            as_of: req.as_of.clone(),
            chains: Vec::new(),
            reached_nodes: Vec::new(),
            terminal_nodes: Vec::new(),
            cycles_avoided: 0,
            truncated: false,
            redactions_applied,
            summary_en,
            summary_th,
        });
    };

    let resolved_target: Option<String> = match req
        .target
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(t_raw) => match resolve_node_id(graph, &visible_nodes, t_raw) {
            Some(tid) => Some(tid),
            None => {
                let target_red = target_display.clone().unwrap_or_default();
                let summary_en = format!(
                    "Target '{}' is not visible within scope and temporal bounds from '{}'.",
                    target_red, source_display
                );
                let summary_th = format!(
                    "ไม่พบปลายทาง '{}' ภายใต้ขอบเขตและช่วงเวลาที่กำหนดจาก '{}'",
                    target_red, source_display
                );
                return Ok(CausalQueryResult {
                    source: source_display,
                    target: target_display,
                    direction: req.direction,
                    max_hops: req.max_hops,
                    as_of: req.as_of.clone(),
                    chains: Vec::new(),
                    reached_nodes: Vec::new(),
                    terminal_nodes: Vec::new(),
                    cycles_avoided: 0,
                    truncated: false,
                    redactions_applied,
                    summary_en,
                    summary_th,
                });
            }
        },
        None => None,
    };

    // Bounded deterministic DFS with path-scoped cycle guard and confidence attenuation.
    struct SearchState<'a> {
        graph: &'a CausalGraph,
        adj: &'a BTreeMap<String, Vec<AdjEdge<'a>>>,
        target: Option<&'a str>,
        max_hops: usize,
        hop_decay: f64,
        min_confidence: f64,
        explored_states: usize,
        cycles_avoided: usize,
        truncated: bool,
        raw_chains: Vec<(Vec<String>, Vec<CausalStep>, f64)>,
        reached_nodes: BTreeSet<String>,
        terminal_nodes: BTreeSet<String>,
    }

    fn dfs(
        state: &mut SearchState<'_>,
        current: &str,
        current_conf: f64,
        path_nodes: &mut Vec<String>,
        path_steps: &mut Vec<CausalStep>,
        in_path: &mut BTreeSet<String>,
    ) {
        if state.explored_states >= MAX_EXPLORED_STATES {
            state.truncated = true;
            return;
        }
        state.explored_states += 1;

        let depth = path_steps.len();
        if depth > 0 {
            let matches_target = state.target.is_none_or(|t| t == current);
            if matches_target {
                state
                    .raw_chains
                    .push((path_nodes.clone(), path_steps.clone(), current_conf));
            }
            if state.target == Some(current) {
                return;
            }
        }

        if depth >= state.max_hops {
            if depth > 0 && state.target.is_none() {
                state.terminal_nodes.insert(current.to_string());
            }
            return;
        }

        let Some(neighbors) = state.adj.get(current) else {
            if depth > 0 && state.target.is_none() {
                state.terminal_nodes.insert(current.to_string());
            }
            return;
        };

        let mut expanded_any = false;
        for adj_edge in neighbors {
            let next = adj_edge.next_node.as_str();
            if in_path.contains(next) {
                state.cycles_avoided = state.cycles_avoided.saturating_add(1);
                continue;
            }

            let next_conf = current_conf * adj_edge.edge.confidence * state.hop_decay;
            if !next_conf.is_finite() || next_conf < state.min_confidence {
                continue;
            }

            expanded_any = true;
            state.reached_nodes.insert(next.to_string());

            let step = CausalStep {
                from: current.to_string(),
                from_label: node_label(state.graph, current),
                to: next.to_string(),
                to_label: node_label(state.graph, next),
                edge_from: adj_edge.edge.from.clone(),
                edge_to: adj_edge.edge.to.clone(),
                relation: adj_edge.edge.relation,
                reversed: adj_edge.reversed,
                edge_confidence: adj_edge.edge.confidence,
                cumulative_confidence: next_conf,
                scope: adj_edge.edge.scope.clone(),
                evidence_id: adj_edge.edge.evidence_id.clone(),
                valid_from: adj_edge.edge.valid_from.clone(),
                valid_until: adj_edge.edge.valid_until.clone(),
            };

            in_path.insert(next.to_string());
            path_nodes.push(next.to_string());
            path_steps.push(step);

            dfs(state, next, next_conf, path_nodes, path_steps, in_path);

            path_steps.pop();
            path_nodes.pop();
            in_path.remove(next);

            if state.truncated {
                break;
            }
        }

        if !expanded_any && depth > 0 && state.target.is_none() {
            state.terminal_nodes.insert(current.to_string());
        }
    }

    let mut search = SearchState {
        graph,
        adj: &adj,
        target: resolved_target.as_deref(),
        max_hops: req.max_hops,
        hop_decay: req.hop_decay,
        min_confidence: req.min_confidence,
        explored_states: 0,
        cycles_avoided: 0,
        truncated: false,
        raw_chains: Vec::new(),
        reached_nodes: BTreeSet::new(),
        terminal_nodes: BTreeSet::new(),
    };

    let mut path_nodes = vec![start_id.clone()];
    let mut path_steps = Vec::new();
    let mut in_path = BTreeSet::new();
    in_path.insert(start_id.clone());

    dfs(&mut search, &start_id, 1.0, &mut path_nodes, &mut path_steps, &mut in_path);

    // Materialize redacted, bilingual CausalChain entries.
    let mut chains: Vec<CausalChain> = Vec::with_capacity(search.raw_chains.len());
    for (nodes, steps, confidence) in search.raw_chains {
        let mut redacted_steps = Vec::with_capacity(steps.len());
        for step in steps {
            redacted_steps.push(CausalStep {
                from: redact_field(&step.from, &mut redactions_applied),
                from_label: redact_field(&step.from_label, &mut redactions_applied),
                to: redact_field(&step.to, &mut redactions_applied),
                to_label: redact_field(&step.to_label, &mut redactions_applied),
                edge_from: redact_field(&step.edge_from, &mut redactions_applied),
                edge_to: redact_field(&step.edge_to, &mut redactions_applied),
                relation: step.relation,
                reversed: step.reversed,
                edge_confidence: step.edge_confidence,
                cumulative_confidence: step.cumulative_confidence,
                scope: redact_field(&step.scope, &mut redactions_applied),
                evidence_id: step
                    .evidence_id
                    .as_deref()
                    .map(|ev| redact_field(ev, &mut redactions_applied)),
                valid_from: step.valid_from,
                valid_until: step.valid_until,
            });
        }

        let node_ids: Vec<String> = nodes
            .iter()
            .map(|id| redact_field(id, &mut redactions_applied))
            .collect();
        let node_labels: Vec<String> = nodes
            .iter()
            .map(|id| {
                let raw_label = node_label(graph, id);
                redact_field(&raw_label, &mut redactions_applied)
            })
            .collect();

        let hops = redacted_steps.len();
        let path_display_en = format_chain_display_en(&redacted_steps);
        let path_display_th = format_chain_display_th(&redacted_steps);
        let conf_pct = (confidence * 100.0).clamp(0.0, 100.0);

        let dir_label_en = match req.direction {
            TraversalDirection::Forward => "forward causal chain",
            TraversalDirection::Backward => "reverse root-cause chain",
        };
        let dir_label_th = match req.direction {
            TraversalDirection::Forward => "สายเหตุและผลไปข้างหน้า",
            TraversalDirection::Backward => "สายสืบย้อนต้นตอสาเหตุ",
        };

        let explanation_en = format!(
            "{} ({hops} hop{}, confidence {:.1}%): {}",
            dir_label_en,
            if hops == 1 { "" } else { "s" },
            conf_pct,
            path_display_en
        );
        let explanation_th = format!(
            "{} ({hops} ขั้น, ความเชื่อมั่น {:.1}%): {}",
            dir_label_th, conf_pct, path_display_th
        );

        chains.push(CausalChain {
            node_ids,
            node_labels,
            steps: redacted_steps,
            hops,
            confidence,
            path_display_en,
            path_display_th,
            explanation_en,
            explanation_th,
        });
    }

    // Deterministic ranking: highest attenuated confidence, fewest hops, lexicographic path.
    chains.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.hops.cmp(&b.hops))
            .then_with(|| a.node_ids.cmp(&b.node_ids))
            .then_with(|| chain_relation_key(a).cmp(&chain_relation_key(b)))
    });

    if chains.len() > max_paths {
        chains.truncate(max_paths);
        search.truncated = true;
    }

    let reached_nodes: Vec<String> = search
        .reached_nodes
        .into_iter()
        .map(|id| redact_field(&id, &mut redactions_applied))
        .collect();
    let terminal_nodes: Vec<String> = search
        .terminal_nodes
        .into_iter()
        .map(|id| redact_field(&id, &mut redactions_applied))
        .collect();

    let source_out = redact_field(&start_id, &mut redactions_applied);
    let target_out = resolved_target
        .as_deref()
        .map(|id| redact_field(id, &mut redactions_applied));

    let (summary_en, summary_th) = if let Some(top) = chains.first() {
        let dir_en = match req.direction {
            TraversalDirection::Forward => "downstream blast-radius",
            TraversalDirection::Backward => "upstream root-cause",
        };
        let dir_th = match req.direction {
            TraversalDirection::Forward => "ผลกระทบต่อเนื่องปลายทาง",
            TraversalDirection::Backward => "การสืบย้อนหาต้นตอสาเหตุ",
        };
        (
            format!(
                "Found {} {} causal path(s) from '{}' (top confidence {:.1}%: {}).",
                chains.len(),
                dir_en,
                source_out,
                (top.confidence * 100.0).clamp(0.0, 100.0),
                top.path_display_en
            ),
            format!(
                "พบ {} เส้นทาง{}จาก '{}' (ความเชื่อมั่นสูงสุด {:.1}%: {})",
                chains.len(),
                dir_th,
                source_out,
                (top.confidence * 100.0).clamp(0.0, 100.0),
                top.path_display_th
            ),
        )
    } else {
        (
            format!(
                "No causal paths matched query from '{}' within {} hop(s).",
                source_out, req.max_hops
            ),
            format!(
                "ไม่พบเส้นทางเหตุและผลจาก '{}' ภายใน {} ขั้น",
                source_out, req.max_hops
            ),
        )
    };

    Ok(CausalQueryResult {
        source: source_out,
        target: target_out,
        direction: req.direction,
        max_hops: req.max_hops,
        as_of: req.as_of.clone(),
        chains,
        reached_nodes,
        terminal_nodes,
        cycles_avoided: search.cycles_avoided,
        truncated: search.truncated,
        redactions_applied,
        summary_en,
        summary_th,
    })
}

/// Convenience helper for backward root-cause traversal from a symptom/incident node.
pub fn trace_root_causes(
    graph: &CausalGraph,
    symptom_id: &str,
    max_hops: usize,
    as_of: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<CausalQueryResult> {
    let req = CausalQuery {
        source: symptom_id.to_string(),
        target: None,
        direction: TraversalDirection::Backward,
        max_hops,
        as_of: as_of.map(ToString::to_string),
        allowed_scopes: allowed_scopes.map(<[String]>::to_vec),
        ..CausalQuery::default()
    };
    find_causal_paths(graph, &req)
}

/// Convenience helper for forward blast-radius traversal from a root change/failure node.
pub fn trace_blast_radius(
    graph: &CausalGraph,
    root_id: &str,
    max_hops: usize,
    as_of: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<CausalQueryResult> {
    let req = CausalQuery {
        source: root_id.to_string(),
        target: None,
        direction: TraversalDirection::Forward,
        max_hops,
        as_of: as_of.map(ToString::to_string),
        allowed_scopes: allowed_scopes.map(<[String]>::to_vec),
        ..CausalQuery::default()
    };
    find_causal_paths(graph, &req)
}

/// Formats a single [`CausalChain`] into a compact bilingual markdown line.
pub fn format_chain_bilingual(chain: &CausalChain) -> Result<String> {
    if chain.steps.is_empty() {
        return Err(anyhow!("cannot format empty causal chain"));
    }
    Ok(format!(
        "- EN: {}\n- TH: {}",
        chain.explanation_en, chain.explanation_th
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edge(
        from: &str,
        to: &str,
        relation: CausalRelation,
        confidence: f64,
        scope: &str,
    ) -> CausalEdge {
        CausalEdge {
            from: from.to_string(),
            to: to.to_string(),
            relation,
            confidence,
            valid_from: Some("2026-01-01T00:00:00Z".to_string()),
            valid_until: None,
            scope: scope.to_string(),
            evidence_id: Some(format!("ev-{from}-{to}")),
        }
    }

    #[test]
    fn finds_multi_hop_chain_and_formats_bilingual_explanation() {
        let mut graph = CausalGraph::new();
        graph
            .add_edge(edge("A", "B", CausalRelation::CausedBy, 0.9, "ops"))
            .unwrap();
        graph
            .add_edge(edge("B", "C", CausalRelation::Blocks, 0.8, "ops"))
            .unwrap();

        let res = find_causal_paths(&graph, &CausalQuery::between("A", "C")).unwrap();
        assert_eq!(res.chains.len(), 1);
        let chain = &res.chains[0];
        assert_eq!(chain.hops, 2);
        assert_eq!(chain.path_display_en, "A --[caused_by]--> B --[blocks]--> C");
        assert_eq!(chain.path_display_th, "A --[เกิดจาก]--> B --[บล็อก]--> C");
        let expected_conf = (0.9 * DEFAULT_HOP_DECAY) * (0.8 * DEFAULT_HOP_DECAY);
        assert!((chain.confidence - expected_conf).abs() < 1e-12);
    }

    #[test]
    fn cycle_guard_prevents_infinite_loop_and_records_avoided_cycles() {
        let mut graph = CausalGraph::new();
        graph
            .add_edge(edge("A", "B", CausalRelation::Impacts, 0.9, "ops"))
            .unwrap();
        graph
            .add_edge(edge("B", "C", CausalRelation::Impacts, 0.9, "ops"))
            .unwrap();
        graph
            .add_edge(edge("C", "A", CausalRelation::Impacts, 0.9, "ops"))
            .unwrap();
        graph
            .add_edge(edge("A", "A", CausalRelation::Blocks, 0.9, "ops"))
            .unwrap();

        let res = find_causal_paths(&graph, &CausalQuery::blast_radius("A", MAX_CAUSAL_HOPS))
            .unwrap();
        assert!(res.cycles_avoided >= 2);
        assert_eq!(res.chains.len(), 2); // A->B and A->B->C
        assert!(res
            .chains
            .iter()
            .all(|c| c.node_ids.iter().collect::<BTreeSet<_>>().len() == c.node_ids.len()));
    }

    #[test]
    fn enforces_max_hops_bound_and_fail_closed_scopes() {
        let graph = CausalGraph::from_edges(vec![
            edge("A", "B", CausalRelation::DependsOn, 0.9, "private"),
            edge("A", "C", CausalRelation::DependsOn, 0.9, "public"),
        ])
        .unwrap();

        // Exceeding MAX_CAUSAL_HOPS is rejected.
        let bad_hops = CausalQuery::blast_radius("A", MAX_CAUSAL_HOPS + 1);
        assert!(find_causal_paths(&graph, &bad_hops).is_err());

        // Empty allowed_scopes fails closed.
        let empty_scope_req = CausalQuery {
            source: "A".to_string(),
            allowed_scopes: Some(Vec::new()),
            ..CausalQuery::default()
        };
        assert!(find_causal_paths(&graph, &empty_scope_req).is_err());

        // Guest allowed only ["public"] cannot see "private" edge.
        let guest_req = CausalQuery {
            source: "A".to_string(),
            allowed_scopes: Some(vec!["public".to_string()]),
            ..CausalQuery::default()
        };
        let res = find_causal_paths(&graph, &guest_req).unwrap();
        assert_eq!(res.chains.len(), 1);
        assert_eq!(res.chains[0].node_ids, vec!["A", "C"]);
    }

    #[test]
    fn redacts_secrets_in_labels_and_evidence() {
        let mut graph = CausalGraph::new();
        graph
            .add_node(CausalNode::new(
                "svc-auth",
                concat!("AuthService sk-", "proj-abcdefghijklmnopqrstuvwxyz123456"),
                "service",
                "ops",
            ))
            .unwrap();
        graph
            .add_node(CausalNode::new("svc-db", "PostgresDB", "database", "ops"))
            .unwrap();
        graph
            .add_edge(CausalEdge {
                from: "svc-auth".to_string(),
                to: "svc-db".to_string(),
                relation: CausalRelation::DependsOn,
                confidence: 0.95,
                valid_from: None,
                valid_until: None,
                scope: "ops".to_string(),
                evidence_id: Some(
                    concat!("postgres", "://admin:s3cr3tPass@db.internal:5432/app").to_string(),
                ),
            })
            .unwrap();

        let res = find_causal_paths(&graph, &CausalQuery::between("svc-auth", "svc-db")).unwrap();
        assert_eq!(res.chains.len(), 1);
        assert!(res.redactions_applied >= 2);
        let chain = &res.chains[0];
        assert!(!chain.path_display_en.contains("abcdefghijklmnopqrstuvwxyz123456"));
        assert!(chain.path_display_en.contains("[REDACTED]"));
        let ev = chain.steps[0].evidence_id.as_deref().unwrap();
        assert!(!ev.contains("s3cr3tPass"));
        assert!(ev.contains("[REDACTED]"));
    }
}
