//! Shared data types for Phase 44: Multi-Resolution Community Supernodes
//! (`Entity <-> Passage <-> CommunitySupernode`) & Hippocampal CA3 Pattern Completion
//! (Zero-LLM Structural Latent Link Prediction).

use serde::{Deserialize, Serialize};

/// Hard caps for Phase 44 supernodes & latent bridges.
pub const MAX_COMMUNITY_SUPERNODES: usize = 512;
pub const MAX_LATENT_BRIDGES: usize = 2_048;
pub const MAX_WITNESSES_PER_BRIDGE: usize = 8;

/// Hierarchical community supernode injected into the Dual-Graph per namespace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommunitySupernode {
    /// Deterministic ID (`supernode:<namespace>:<cluster_hex>`).
    pub id: String,
    /// Strict owning namespace (supernodes NEVER span multiple namespaces).
    pub namespace: String,
    /// Human-readable extractive cluster label (redacted).
    pub label: String,
    /// Concise extractive summary of member passages (redacted).
    pub summary: String,
    /// Sorted unique member passage IDs (`passage:...`).
    #[serde(default)]
    pub member_passage_ids: Vec<String>,
    /// Top salient phrase IDs representing this cluster (`phrase:...`).
    #[serde(default)]
    pub top_phrase_ids: Vec<String>,
    /// Internal cohesion score in `(0.0, 1.0]`.
    pub cohesion_score: f64,
}

/// Predicted unwritten structural association between two phrase nodes (`phrase_a < phrase_b`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatentBridgeEdge {
    /// Deterministic ID (`latent:<16hex>`).
    pub id: String,
    pub phrase_a: String,
    pub surface_a: String,
    pub phrase_b: String,
    pub surface_b: String,
    /// Combined Adamic-Adar + Resource-Allocation + Synonym-Triangle score in `(0.0, 1.0]`.
    pub score: f64,
    /// Raw Adamic-Adar index contribution.
    pub adamic_adar: f64,
    /// Raw Resource Allocation index contribution.
    pub resource_allocation: f64,
    /// Primary discovery mechanism (`adamic_adar`, `synonym_triangle`, `co_passage`).
    pub reason: String,
    /// Sorted shared witness node labels / IDs explaining WHY this latent link is predicted.
    #[serde(default)]
    pub shared_witnesses: Vec<String>,
    /// Shared namespaces where BOTH endpoints appear (strict tenant isolation).
    #[serde(default)]
    pub namespaces: Vec<String>,
}

/// Configuration for Multi-Resolution Community Supernode clustering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupernodeConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Minimum passages required to form a community supernode (default `2`).
    #[serde(default = "default_min_cluster_size")]
    pub min_cluster_size: usize,
    /// Maximum passages grouped into a single supernode (default `12`).
    #[serde(default = "default_max_cluster_size")]
    pub max_cluster_size: usize,
    /// Minimum shared-phrase/token affinity in `(0.0, 1.0)` to cluster two passages.
    #[serde(default = "default_min_affinity")]
    pub min_affinity: f64,
    /// Base edge weight linking supernodes to member passages/phrases.
    #[serde(default = "default_supernode_edge_weight")]
    pub edge_weight: f64,
}

fn default_true() -> bool {
    true
}
fn default_min_cluster_size() -> usize {
    2
}
fn default_max_cluster_size() -> usize {
    12
}
fn default_min_affinity() -> f64 {
    0.15
}
fn default_supernode_edge_weight() -> f64 {
    0.85
}

impl Default for SupernodeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_cluster_size: default_min_cluster_size(),
            max_cluster_size: default_max_cluster_size(),
            min_affinity: default_min_affinity(),
            edge_weight: default_supernode_edge_weight(),
        }
    }
}

impl SupernodeConfig {
    /// Clamp configuration parameters to safe bounds, replacing non-finite values with defaults.
    pub fn sanitized(&self) -> Self {
        let min_cluster_size = self.min_cluster_size.clamp(2, 32);
        let max_cluster_size = self.max_cluster_size.clamp(min_cluster_size, 64);
        let min_affinity = if !self.min_affinity.is_finite() {
            default_min_affinity()
        } else {
            self.min_affinity.clamp(0.05, 0.95)
        };
        let edge_weight = if !self.edge_weight.is_finite() {
            default_supernode_edge_weight()
        } else {
            self.edge_weight.clamp(0.10, 5.0)
        };
        Self {
            enabled: self.enabled,
            min_cluster_size,
            max_cluster_size,
            min_affinity,
            edge_weight,
        }
    }
}

/// Configuration for CA3 Hippocampal Pattern Completion (Latent Link Prediction).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatternCompletionConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Maximum latent bridge edges attached to the dual-graph.
    #[serde(default = "default_max_bridges")]
    pub max_bridges: usize,
    /// Maximum latent bridges per individual phrase node.
    #[serde(default = "default_max_per_phrase")]
    pub max_bridges_per_phrase: usize,
    /// Minimum normalized score in `(0.0, 1.0]` to retain a predicted link.
    #[serde(default = "default_min_bridge_score")]
    pub min_score: f64,
    /// Skip witness nodes with degree > `max_witness_degree` so generic hubs never forge spurious links.
    #[serde(default = "default_max_witness_degree")]
    pub max_witness_degree: usize,
    /// Base edge weight scaling applied when injecting latent bridges into PPR adjacency.
    #[serde(default = "default_bridge_edge_weight")]
    pub edge_weight_scale: f64,
}

fn default_max_bridges() -> usize {
    256
}
fn default_max_per_phrase() -> usize {
    4
}
fn default_min_bridge_score() -> f64 {
    0.18
}
fn default_max_witness_degree() -> usize {
    48
}
fn default_bridge_edge_weight() -> f64 {
    0.75
}

impl Default for PatternCompletionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_bridges: default_max_bridges(),
            max_bridges_per_phrase: default_max_per_phrase(),
            min_score: default_min_bridge_score(),
            max_witness_degree: default_max_witness_degree(),
            edge_weight_scale: default_bridge_edge_weight(),
        }
    }
}

impl PatternCompletionConfig {
    /// Clamp configuration parameters to safe bounds, replacing non-finite values with defaults.
    pub fn sanitized(&self) -> Self {
        let min_score = if !self.min_score.is_finite() {
            default_min_bridge_score()
        } else {
            self.min_score.clamp(0.05, 0.99)
        };
        let edge_weight_scale = if !self.edge_weight_scale.is_finite() {
            default_bridge_edge_weight()
        } else {
            self.edge_weight_scale.clamp(0.10, 3.0)
        };
        Self {
            enabled: self.enabled,
            max_bridges: self.max_bridges.min(MAX_LATENT_BRIDGES),
            max_bridges_per_phrase: self.max_bridges_per_phrase.clamp(1, 32),
            min_score,
            max_witness_degree: self.max_witness_degree.clamp(2, 512),
            edge_weight_scale,
        }
    }
}

/// Complete multi-resolution overlay attached in memory to a `HippoDualGraph`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MultiResolutionOverlay {
    pub supernodes: Vec<CommunitySupernode>,
    pub latent_bridges: Vec<LatentBridgeEdge>,
    pub supernode_edges_added: usize,
    pub latent_bridge_edges_added: usize,
    pub elapsed_ms: u64,
}

/// Request for targeted or global CA3 Latent Link Prediction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinkPredictionQueryRequest {
    /// Optional phrase / entity / query target to focus predictions around.
    #[serde(default)]
    pub target: Option<String>,
    /// Optional namespace filter.
    #[serde(default)]
    pub namespace: Option<String>,
    /// Max predicted links returned (default `15`).
    #[serde(default = "default_pred_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub min_score: Option<f64>,
}

fn default_pred_top_k() -> usize {
    15
}

impl Default for LinkPredictionQueryRequest {
    fn default() -> Self {
        Self {
            target: None,
            namespace: None,
            top_k: default_pred_top_k(),
            min_score: None,
        }
    }
}

fn sanitize_optional_text(field: &str, raw: Option<&str>) -> anyhow::Result<Option<String>> {
    match raw {
        Some(value) => {
            if value.chars().any(|c| c == '\0' || c.is_control()) {
                anyhow::bail!(
                    "link prediction query {field} must not contain NUL or control characters"
                );
            }
            if value.len() > 512 {
                anyhow::bail!(
                    "link prediction query {field} exceeds maximum length of 512 bytes (got {})",
                    value.len()
                );
            }
            let trimmed = value.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(trimmed.to_string()))
            }
        }
        None => Ok(None),
    }
}

impl LinkPredictionQueryRequest {
    /// Validate and normalize link-prediction query parameters.
    pub fn sanitized(&self) -> anyhow::Result<Self> {
        let target = sanitize_optional_text("target", self.target.as_deref())?;
        let namespace = sanitize_optional_text("namespace", self.namespace.as_deref())?;
        let min_score = self
            .min_score
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.05, 0.99));

        Ok(Self {
            target,
            namespace,
            top_k: self.top_k.clamp(1, 100),
            min_score,
        })
    }
}

/// Response returned by `predict_links_for_phrase` / CLI / HTTP / MCP.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LinkPredictionResponse {
    pub target: Option<String>,
    pub predicted_links: Vec<LatentBridgeEdge>,
    pub total_candidates_evaluated: usize,
    pub supernode_count: usize,
    pub trace_en: String,
    pub trace_th: String,
    pub elapsed_ms: u64,
}

// ============================================================================
// v0.4 Analogical New-Idea Bridge Types (Verifiable Cross-Domain Synthesis)
// ============================================================================

/// Single verifiable directed/undirected hop inside a graph evidence path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphEvidenceStep {
    pub from_id: String,
    pub from_label: String,
    pub relation: String,
    pub edge_kind: String,
    pub to_id: String,
    pub to_label: String,
}

/// Explicit multi-hop graph evidence path grounding an analogical concept synthesis.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphEvidencePath {
    pub hops: usize,
    pub steps: Vec<GraphEvidenceStep>,
    pub summary: String,
}

/// Verifiable cross-domain concept/algorithm synthesis bridging two high-salience
/// unlinked concepts with explicit graph evidence paths.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalogicalIdeaBridge {
    /// Deterministic ID (`analogy:<16hex>`).
    pub id: String,
    pub concept_a_id: String,
    pub concept_a: String,
    pub domain_a: String,
    pub concept_b_id: String,
    pub concept_b: String,
    pub domain_b: String,
    pub cross_domain: bool,
    /// Composite synthesis score in `(0.0, 1.0]`.
    pub synthesis_score: f64,
    pub salience_a: f64,
    pub salience_b: f64,
    pub structural_analogy_score: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_predicates: Vec<String>,
    /// Explicit verifiable 2-hop / 3-hop graph evidence paths linking `concept_a` and `concept_b`.
    pub evidence_paths: Vec<GraphEvidencePath>,
    pub hypothesis_en: String,
    pub hypothesis_th: String,
    #[serde(default)]
    pub namespaces: Vec<String>,
}

/// Configuration for Analogical New-Idea Bridge discovery.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalogicalBridgeConfig {
    #[serde(default = "default_analogy_max_bridges")]
    pub max_bridges: usize,
    #[serde(default = "default_analogy_min_score")]
    pub min_score: f64,
    #[serde(default = "default_max_witness_degree")]
    pub max_witness_degree: usize,
    #[serde(default = "default_true")]
    pub prefer_cross_domain: bool,
    /// Maximum hop length for explicit evidence paths (`2` or `3`, default `3`).
    #[serde(default = "default_analogy_max_hops")]
    pub max_hops: usize,
}

fn default_analogy_max_bridges() -> usize {
    24
}

fn default_analogy_min_score() -> f64 {
    0.15
}

fn default_analogy_max_hops() -> usize {
    3
}

impl Default for AnalogicalBridgeConfig {
    fn default() -> Self {
        Self {
            max_bridges: default_analogy_max_bridges(),
            min_score: default_analogy_min_score(),
            max_witness_degree: default_max_witness_degree(),
            prefer_cross_domain: true,
            max_hops: default_analogy_max_hops(),
        }
    }
}

impl AnalogicalBridgeConfig {
    pub fn sanitized(&self) -> Self {
        let min_score = if self.min_score.is_finite() {
            self.min_score.clamp(0.05, 0.95)
        } else {
            default_analogy_min_score()
        };
        Self {
            max_bridges: self.max_bridges.clamp(1, 128),
            min_score,
            max_witness_degree: self.max_witness_degree.clamp(2, 256),
            prefer_cross_domain: self.prefer_cross_domain,
            max_hops: self.max_hops.clamp(2, 3),
        }
    }
}

/// Request for scoped Analogical New-Idea Bridge discovery.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalogicalBridgeRequest {
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default = "default_analogy_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub min_score: Option<f64>,
    #[serde(default)]
    pub cross_domain_only: bool,
}

fn default_analogy_top_k() -> usize {
    10
}

impl Default for AnalogicalBridgeRequest {
    fn default() -> Self {
        Self {
            target: None,
            namespace: None,
            top_k: default_analogy_top_k(),
            min_score: None,
            cross_domain_only: false,
        }
    }
}

impl AnalogicalBridgeRequest {
    pub fn sanitized(&self) -> anyhow::Result<Self> {
        let target = sanitize_optional_text("target", self.target.as_deref())?;
        let namespace = sanitize_optional_text("namespace", self.namespace.as_deref())?;
        let min_score = self
            .min_score
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.05, 0.95));
        Ok(Self {
            target,
            namespace,
            top_k: self.top_k.clamp(1, 50),
            min_score,
            cross_domain_only: self.cross_domain_only,
        })
    }
}

/// Response returned by `propose_analogical_idea_bridges_scoped`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AnalogicalBridgeResponse {
    pub target: Option<String>,
    pub bridges: Vec<AnalogicalIdeaBridge>,
    pub total_candidates_evaluated: usize,
    pub supernode_count: usize,
    pub trace_en: String,
    pub trace_th: String,
    pub elapsed_ms: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supernode_config_sanitized_clamps_and_handles_nan() {
        assert_eq!(SupernodeConfig::default().sanitized(), SupernodeConfig::default());

        let low = SupernodeConfig {
            enabled: false,
            min_cluster_size: 0,
            max_cluster_size: 1,
            min_affinity: -1.0,
            edge_weight: 0.0,
        }
        .sanitized();
        assert!(!low.enabled);
        assert_eq!(low.min_cluster_size, 2);
        assert_eq!(low.max_cluster_size, 2);
        assert!((low.min_affinity - 0.05).abs() < f64::EPSILON);
        assert!((low.edge_weight - 0.10).abs() < f64::EPSILON);

        let high = SupernodeConfig {
            enabled: true,
            min_cluster_size: 99,
            max_cluster_size: 10,
            min_affinity: 2.5,
            edge_weight: 100.0,
        }
        .sanitized();
        assert_eq!(high.min_cluster_size, 32);
        assert_eq!(high.max_cluster_size, 32);
        assert!((high.min_affinity - 0.95).abs() < f64::EPSILON);
        assert!((high.edge_weight - 5.0).abs() < f64::EPSILON);

        let max_capped = SupernodeConfig {
            max_cluster_size: 500,
            ..Default::default()
        }
        .sanitized();
        assert_eq!(max_capped.max_cluster_size, 64);

        let nan_cfg = SupernodeConfig {
            min_affinity: f64::NAN,
            edge_weight: f64::NAN,
            ..Default::default()
        }
        .sanitized();
        assert!((nan_cfg.min_affinity - 0.15).abs() < f64::EPSILON);
        assert!((nan_cfg.edge_weight - 0.85).abs() < f64::EPSILON);
    }

    #[test]
    fn pattern_completion_config_sanitized_clamps_and_handles_nan() {
        assert_eq!(
            PatternCompletionConfig::default().sanitized(),
            PatternCompletionConfig::default()
        );

        let low = PatternCompletionConfig {
            enabled: false,
            max_bridges: 0,
            max_bridges_per_phrase: 0,
            min_score: -0.5,
            max_witness_degree: 0,
            edge_weight_scale: 0.0,
        }
        .sanitized();
        assert!(!low.enabled);
        assert_eq!(low.max_bridges, 0);
        assert_eq!(low.max_bridges_per_phrase, 1);
        assert!((low.min_score - 0.05).abs() < f64::EPSILON);
        assert_eq!(low.max_witness_degree, 2);
        assert!((low.edge_weight_scale - 0.10).abs() < f64::EPSILON);

        let high = PatternCompletionConfig {
            enabled: true,
            max_bridges: MAX_LATENT_BRIDGES + 100,
            max_bridges_per_phrase: 99,
            min_score: 5.0,
            max_witness_degree: 9_999,
            edge_weight_scale: 12.0,
        }
        .sanitized();
        assert_eq!(high.max_bridges, MAX_LATENT_BRIDGES);
        assert_eq!(high.max_bridges_per_phrase, 32);
        assert!((high.min_score - 0.99).abs() < f64::EPSILON);
        assert_eq!(high.max_witness_degree, 512);
        assert!((high.edge_weight_scale - 3.0).abs() < f64::EPSILON);

        let nan_cfg = PatternCompletionConfig {
            min_score: f64::NAN,
            edge_weight_scale: f64::NAN,
            ..Default::default()
        }
        .sanitized();
        assert!((nan_cfg.min_score - 0.18).abs() < f64::EPSILON);
        assert!((nan_cfg.edge_weight_scale - 0.75).abs() < f64::EPSILON);
    }

    #[test]
    fn link_prediction_request_sanitized_and_rejects_invalid_inputs() {
        let ok = LinkPredictionQueryRequest {
            target: Some("  graphrag  ".into()),
            namespace: Some("   ".into()),
            top_k: 0,
            min_score: Some(0.01),
        }
        .sanitized()
        .expect("valid request");
        assert_eq!(ok.target.as_deref(), Some("graphrag"));
        assert_eq!(ok.namespace, None);
        assert_eq!(ok.top_k, 1);
        assert_eq!(ok.min_score, Some(0.05));

        let nan_and_high = LinkPredictionQueryRequest {
            target: Some("   ".into()),
            namespace: Some("  notes ".into()),
            top_k: 500,
            min_score: Some(f64::NAN),
        }
        .sanitized()
        .expect("nan min_score maps to None");
        assert_eq!(nan_and_high.target, None);
        assert_eq!(nan_and_high.namespace.as_deref(), Some("notes"));
        assert_eq!(nan_and_high.top_k, 100);
        assert_eq!(nan_and_high.min_score, None);

        let high_score = LinkPredictionQueryRequest {
            top_k: 15,
            min_score: Some(2.5),
            ..Default::default()
        }
        .sanitized()
        .expect("clamped score");
        assert_eq!(high_score.min_score, Some(0.99));

        let exact_512 = LinkPredictionQueryRequest {
            target: Some("a".repeat(512)),
            namespace: Some("b".repeat(512)),
            top_k: 10,
            min_score: None,
        };
        assert!(exact_512.sanitized().is_ok());

        for bad in [
            "bad\0target".to_string(),
            "bad\ntarget".to_string(),
            "bad\x07target".to_string(),
            "x".repeat(513),
        ] {
            let bad_target = LinkPredictionQueryRequest {
                target: Some(bad.clone()),
                ..Default::default()
            };
            assert!(bad_target.sanitized().is_err());

            let bad_ns = LinkPredictionQueryRequest {
                namespace: Some(bad),
                ..Default::default()
            };
            assert!(bad_ns.sanitized().is_err());
        }
    }

    #[test]
    fn serde_roundtrip_and_defaults() {
        let supernode_cfg: SupernodeConfig =
            serde_json::from_str("{}").expect("default supernode config");
        assert_eq!(supernode_cfg, SupernodeConfig::default());

        let completion_cfg: PatternCompletionConfig =
            serde_json::from_str("{}").expect("default completion config");
        assert_eq!(completion_cfg, PatternCompletionConfig::default());

        let req_default: LinkPredictionQueryRequest =
            serde_json::from_str("{}").expect("default link prediction request");
        assert_eq!(req_default.target, None);
        assert_eq!(req_default.namespace, None);
        assert_eq!(req_default.top_k, 15);
        assert_eq!(req_default.min_score, None);

        let overlay = MultiResolutionOverlay {
            supernodes: vec![CommunitySupernode {
                id: "supernode:core:00112233".into(),
                namespace: "core".into(),
                label: "Dual Graph Retrieval".into(),
                summary: "Passages covering PPR and community clustering.".into(),
                member_passage_ids: vec!["passage:p1".into(), "passage:p2".into()],
                top_phrase_ids: vec!["phrase:ppr".into()],
                cohesion_score: 0.82,
            }],
            latent_bridges: vec![LatentBridgeEdge {
                id: "latent:0123456789abcdef".into(),
                phrase_a: "phrase:ca3".into(),
                surface_a: "CA3".into(),
                phrase_b: "phrase:ppr".into(),
                surface_b: "PPR".into(),
                score: 0.74,
                adamic_adar: 1.44,
                resource_allocation: 0.33,
                reason: "adamic_adar".into(),
                shared_witnesses: vec!["passage:p1".into()],
                namespaces: vec!["core".into()],
            }],
            supernode_edges_added: 3,
            latent_bridge_edges_added: 1,
            elapsed_ms: 4,
        };
        let encoded_overlay = serde_json::to_string(&overlay).expect("serialize overlay");
        let decoded_overlay: MultiResolutionOverlay =
            serde_json::from_str(&encoded_overlay).expect("deserialize overlay");
        assert_eq!(overlay, decoded_overlay);

        let resp = LinkPredictionResponse {
            target: Some("CA3".into()),
            predicted_links: overlay.latent_bridges.clone(),
            total_candidates_evaluated: 12,
            supernode_count: 1,
            trace_en: "Evaluated 12 latent candidates.".into(),
            trace_th: "ประเมินคู่เชื่อมโยงแฝง 12 รายการ".into(),
            elapsed_ms: 2,
        };
        let encoded_resp = serde_json::to_string(&resp).expect("serialize response");
        let decoded_resp: LinkPredictionResponse =
            serde_json::from_str(&encoded_resp).expect("deserialize response");
        assert_eq!(resp, decoded_resp);
    }
}
