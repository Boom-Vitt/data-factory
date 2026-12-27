//! Shared query, recognition-memory, and dual-seeded PPR types for Phase 42
//! (HippoRAG v2 faithful engine + PanyaForge enhanced neuro-hippocampal retrieval).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Maximum query text bytes accepted by dual-graph retrieval.
pub const MAX_HIPPO_QUERY_BYTES: usize = 4_096;
/// Maximum top_k passages returned.
pub const MAX_HIPPO_TOP_K: usize = 50;
/// Maximum PPR power-iteration steps.
pub const MAX_HIPPO_PPR_ITERATIONS: usize = 60;

/// Retrieval mode selector inside the Neuro-Hippocampal Dual-Graph engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HippoRetrievalMode {
    /// Faithful HippoRAG v2 (ICML 2025): Phrase+Passage Dual-Graph + Synonymy +
    /// Recognition Memory Triple Filter + Dual-Seeded PPR (static truth, no temporal decay).
    HippoV2Faithful,
    /// PanyaForge Enhanced Dual-Graph: adds bi-temporal supersession demotion,
    /// hub-specificity damping, and richer associative bridge explanations.
    #[default]
    PanyaForgeEnhanced,
}

impl HippoRetrievalMode {
    pub fn parse_mode(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "v2" | "hippo_v2" | "hipporag_v2" | "hippo_v2_faithful" | "faithful" => {
                Self::HippoV2Faithful
            }
            _ => Self::PanyaForgeEnhanced,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::HippoV2Faithful => "hippo_v2_faithful",
            Self::PanyaForgeEnhanced => "panya_forge_enhanced",
        }
    }
}

/// Request parameters for dual-graph recognition + PPR retrieval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HippoQueryRequest {
    pub query: String,
    #[serde(default)]
    pub mode: HippoRetrievalMode,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub namespace: Option<String>,
    /// Weight assigned to direct query->passage seeds relative to phrase/triple seeds (`[0.0, 1.0]`).
    #[serde(default = "default_passage_node_weight")]
    pub passage_node_weight: f64,
    /// PPR restart/damping factor (`alpha` in `(0.05, 0.95)`, HippoRAG v2 default `0.50`).
    #[serde(default = "default_damping_alpha")]
    pub damping_alpha: f64,
    /// Maximum PPR power-iteration steps.
    #[serde(default = "default_ppr_iterations")]
    pub ppr_iterations: usize,
    /// Max triples kept after Recognition Memory filtering.
    #[serde(default = "default_max_recognition_triples")]
    pub max_recognition_triples: usize,
}

fn default_top_k() -> usize {
    8
}
fn default_passage_node_weight() -> f64 {
    0.22
}
fn default_damping_alpha() -> f64 {
    0.50
}
fn default_ppr_iterations() -> usize {
    25
}
fn default_max_recognition_triples() -> usize {
    12
}

impl Default for HippoQueryRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k: default_top_k(),
            namespace: None,
            passage_node_weight: default_passage_node_weight(),
            damping_alpha: default_damping_alpha(),
            ppr_iterations: default_ppr_iterations(),
            max_recognition_triples: default_max_recognition_triples(),
        }
    }
}

/// Returns `true` for Unicode bidirectional override/isolate/mark characters
/// and zero-width / invisible stealth characters.
pub(crate) fn is_bidi_or_stealth(c: char) -> bool {
    matches!(
        c,
        '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{061C}'
            | '\u{200B}'..='\u{200D}'
            | '\u{FEFF}'
            | '\u{2060}'
    )
}

impl HippoQueryRequest {
    /// Validate and normalize request parameters before dual-graph retrieval.
    pub fn sanitized(&self) -> anyhow::Result<Self> {
        if self.query.len() > MAX_HIPPO_QUERY_BYTES {
            anyhow::bail!(
                "hippo query exceeds maximum length of {} bytes (got {})",
                MAX_HIPPO_QUERY_BYTES,
                self.query.len()
            );
        }
        if self.query.contains('\0') {
            anyhow::bail!("hippo query must not contain NUL bytes");
        }
        if self
            .query
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
        {
            anyhow::bail!("hippo query must not contain control characters");
        }
        let cleaned_query: String = self
            .query
            .chars()
            .filter(|c| !is_bidi_or_stealth(*c))
            .collect();
        let query = cleaned_query.trim();
        if query.is_empty() {
            anyhow::bail!("hippo query must not be empty");
        }

        let namespace = match self.namespace.as_deref() {
            Some(ns) => {
                if ns.len() > 256 {
                    anyhow::bail!(
                        "hippo query namespace exceeds maximum length of 256 bytes (got {})",
                        ns.len()
                    );
                }
                if ns.contains('\0') {
                    anyhow::bail!("hippo query namespace must not contain NUL bytes");
                }
                if ns.chars().any(|c| c.is_control() || is_bidi_or_stealth(c)) {
                    anyhow::bail!(
                        "hippo query namespace must not contain control, bidirectional, or invisible characters"
                    );
                }
                if ns.contains('/') || ns.contains('\\') || ns.contains("..") {
                    anyhow::bail!(
                        "hippo query namespace must not contain path separators or '..'"
                    );
                }
                let trimmed = ns.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            }
            None => None,
        };

        let passage_node_weight = if !self.passage_node_weight.is_finite() {
            default_passage_node_weight()
        } else {
            self.passage_node_weight.clamp(0.0, 1.0)
        };

        let damping_alpha = if !self.damping_alpha.is_finite() {
            default_damping_alpha()
        } else {
            self.damping_alpha.clamp(0.05, 0.95)
        };

        Ok(Self {
            query: query.to_string(),
            mode: self.mode,
            top_k: self.top_k.clamp(1, MAX_HIPPO_TOP_K),
            namespace,
            passage_node_weight,
            damping_alpha,
            ppr_iterations: self.ppr_iterations.clamp(1, MAX_HIPPO_PPR_ITERATIONS),
            max_recognition_triples: self.max_recognition_triples.clamp(1, 64),
        })
    }
}

/// A candidate `HippoTriple` scored against a query before Recognition Memory filtering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoredHippoTriple {
    pub triple_id: String,
    pub subject_id: String,
    pub subject: String,
    pub predicate: String,
    pub object_id: String,
    pub object: String,
    pub passage_id: String,
    pub namespace: String,
    pub temporal_status: String,
    pub relation_family: String,
    /// Composite relevance score in `[0.0, +inf)`.
    pub score: f64,
    /// Distinct query tokens/facets matched by this triple.
    #[serde(default)]
    pub matched_terms: Vec<String>,
    /// True if matched via a synonymy bridge rather than literal surface match.
    #[serde(default)]
    pub via_synonym: bool,
    /// Average degree of subject & object phrases (used by Recognition Memory to prune hub noise).
    #[serde(default)]
    pub avg_endpoint_degree: f64,
}

/// Output of the deterministic Recognition Memory Filter (zero-LLM triple pruning).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RecognitionResult {
    pub kept_triples: Vec<ScoredHippoTriple>,
    pub candidate_count: usize,
    pub pruned_count: usize,
    pub hub_pruned_count: usize,
    pub synonym_bridges_used: Vec<HippoSynonymBridge>,
    pub elapsed_ms: u64,
}

/// Trace of a synonymy bridge crossed during seeding/recognition (e.g. `ฐานข้อมูล <-> database`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HippoSynonymBridge {
    pub from_phrase: String,
    pub to_phrase: String,
    pub similarity: f64,
    pub reason: String,
}

/// Configuration for Dual-Seeded Personalized PageRank over `HippoAdjacency`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HippoPprConfig {
    /// Restart probability `alpha` (probability of teleporting back to seed vector `p0`).
    pub alpha: f64,
    /// Maximum power-iteration steps.
    pub max_iterations: usize,
    /// L1 norm convergence threshold.
    pub tolerance: f64,
    /// Weight multiplier applied to `Passage` reset seeds relative to `Phrase` reset seeds.
    pub passage_node_weight: f64,
    /// Optional demotion multiplier for edges/nodes marked `is_superseded` (`1.0` = disabled).
    pub superseded_edge_factor: f64,
}

impl Default for HippoPprConfig {
    fn default() -> Self {
        Self {
            alpha: default_damping_alpha(),
            max_iterations: default_ppr_iterations(),
            tolerance: 1e-6,
            passage_node_weight: default_passage_node_weight(),
            superseded_edge_factor: 1.0,
        }
    }
}

/// Output of Dual-Seeded Personalized PageRank.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HippoPprResult {
    /// Stationary probability mass for `Passage` nodes (`passage:<chunk_id>` -> score).
    pub passage_scores: BTreeMap<String, f64>,
    /// Stationary probability mass for `Phrase` nodes (`phrase:<canonical>` -> score).
    pub phrase_scores: BTreeMap<String, f64>,
    /// Number of iterations run until convergence or cap.
    pub iterations_run: usize,
    /// Final L1 delta between the last two iterations.
    pub final_l1_delta: f64,
    /// Shannon entropy of top passage probabilities (diagnostics for Wave-2 sufficiency in Phase 46).
    pub passage_entropy: f64,
    /// Number of non-zero phrase & passage seeds in reset vector `p0`.
    pub phrase_seed_count: usize,
    pub passage_seed_count: usize,
}

/// Ranked passage hit returned by dual-graph retrieval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HippoRetrievalHit {
    pub rank: usize,
    pub passage_id: String,
    pub chunk_id: String,
    pub doc_id: String,
    pub doc_title: String,
    pub namespace: String,
    pub preview: String,
    pub score: f64,
    pub ppr_score: f64,
    pub direct_passage_score: f64,
    pub phrase_bridge_score: f64,
    pub is_superseded: bool,
    #[serde(default)]
    pub matched_triples: Vec<String>,
    #[serde(default)]
    pub matched_phrases: Vec<String>,
}

/// Full structured response returned by `query_hippo_dual_graph` / `query_hippo_scoped`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HippoQueryResponse {
    pub query: String,
    pub mode: HippoRetrievalMode,
    pub hits: Vec<HippoRetrievalHit>,
    pub recognition: RecognitionResult,
    pub top_phrases: Vec<(String, f64)>,
    pub ppr_iterations: usize,
    pub ppr_entropy: f64,
    pub phrase_seed_count: usize,
    pub passage_seed_count: usize,
    pub trace_en: String,
    pub trace_th: String,
    pub elapsed_ms: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_mode_aliases_and_fallback() {
        for raw in [
            "v2",
            "hippo_v2",
            "hipporag_v2",
            "hippo_v2_faithful",
            "faithful",
            "  HIPPO_V2  ",
        ] {
            let mode = HippoRetrievalMode::parse_mode(raw);
            assert_eq!(mode, HippoRetrievalMode::HippoV2Faithful);
            assert_eq!(mode.as_str(), "hippo_v2_faithful");
        }

        for raw in ["panya_forge_enhanced", "", "unknown"] {
            let mode = HippoRetrievalMode::parse_mode(raw);
            assert_eq!(mode, HippoRetrievalMode::PanyaForgeEnhanced);
            assert_eq!(mode.as_str(), "panya_forge_enhanced");
        }
    }

    #[test]
    fn sanitized_trims_and_clamps_bounds() {
        let low = HippoQueryRequest {
            query: "  dual graph query  ".into(),
            mode: HippoRetrievalMode::HippoV2Faithful,
            top_k: 0,
            namespace: Some("    ".into()),
            passage_node_weight: -0.5,
            damping_alpha: 0.0,
            ppr_iterations: 0,
            max_recognition_triples: 0,
        }
        .sanitized()
        .expect("valid low-bound request");

        assert_eq!(low.query, "dual graph query");
        assert_eq!(low.mode, HippoRetrievalMode::HippoV2Faithful);
        assert_eq!(low.namespace, None);
        assert_eq!(low.top_k, 1);
        assert!((low.passage_node_weight - 0.0).abs() < f64::EPSILON);
        assert!((low.damping_alpha - 0.05).abs() < f64::EPSILON);
        assert_eq!(low.ppr_iterations, 1);
        assert_eq!(low.max_recognition_triples, 1);

        let high = HippoQueryRequest {
            query: "\nsearch\t".into(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k: MAX_HIPPO_TOP_K + 100,
            namespace: Some("  legal  ".into()),
            passage_node_weight: 2.5,
            damping_alpha: 1.5,
            ppr_iterations: MAX_HIPPO_PPR_ITERATIONS + 100,
            max_recognition_triples: 200,
        }
        .sanitized()
        .expect("valid high-bound request");

        assert_eq!(high.query, "search");
        assert_eq!(high.namespace.as_deref(), Some("legal"));
        assert_eq!(high.top_k, MAX_HIPPO_TOP_K);
        assert!((high.passage_node_weight - 1.0).abs() < f64::EPSILON);
        assert!((high.damping_alpha - 0.95).abs() < f64::EPSILON);
        assert_eq!(high.ppr_iterations, MAX_HIPPO_PPR_ITERATIONS);
        assert_eq!(high.max_recognition_triples, 64);
    }

    #[test]
    fn sanitized_replaces_non_finite_with_defaults() {
        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let req = HippoQueryRequest {
                query: "non-finite check".into(),
                passage_node_weight: bad_val,
                damping_alpha: bad_val,
                ..Default::default()
            }
            .sanitized()
            .expect("non-finite weights should fall back to defaults");

            assert!((req.passage_node_weight - 0.22).abs() < f64::EPSILON);
            assert!((req.damping_alpha - 0.50).abs() < f64::EPSILON);
        }
    }

    #[test]
    fn sanitized_rejects_bidi_stealth_control_and_invalid_namespace() {
        for bad_query in [
            "hello\x07world",
            "hello\x1bworld",
            "hello\x7fworld",
            "\u{202E}\u{202C}",
            "\u{2066}\u{2069}",
            "\u{200E}\u{200F}\u{061C}",
            "\u{200B}\u{200D}\u{FEFF}\u{2060}",
        ] {
            let req = HippoQueryRequest {
                query: bad_query.into(),
                ..Default::default()
            };
            assert!(req.sanitized().is_err(), "expected query {bad_query:?} to be rejected");
        }

        let bidi_stripped_query = HippoQueryRequest {
            query: "hello\u{202E}\u{200B}\u{FEFF}\u{2060}world".into(),
            ..Default::default()
        };
        assert_eq!(
            bidi_stripped_query
                .sanitized()
                .expect("embedded BiDi/stealth chars stripped from query")
                .query,
            "helloworld"
        );

        let whitespace_ctrl_query = HippoQueryRequest {
            query: "line1\r\n\tline2".into(),
            ..Default::default()
        };
        assert_eq!(
            whitespace_ctrl_query.sanitized().expect("whitespace controls allowed in query").query,
            "line1\r\n\tline2"
        );

        for bad_ns in [
            "   \t ".to_string(),
            "team\nname".to_string(),
            "team\x1bname".to_string(),
            "team\u{202E}name".to_string(),
            "team\u{2069}name".to_string(),
            "team\u{200E}".to_string(),
            "team\u{061C}".to_string(),
            "team\u{200B}name".to_string(),
            "team\u{FEFF}".to_string(),
            "team\u{2060}".to_string(),
            "org/team".to_string(),
            "org\\team".to_string(),
            "../secret".to_string(),
            "a..b".to_string(),
            "n".repeat(257),
        ] {
            let req = HippoQueryRequest {
                query: "valid".into(),
                namespace: Some(bad_ns.clone()),
                ..Default::default()
            };
            assert!(req.sanitized().is_err(), "expected namespace {bad_ns:?} to be rejected");
        }

        let exact_max_ns = HippoQueryRequest {
            query: "valid".into(),
            namespace: Some("n".repeat(256)),
            ..Default::default()
        };
        assert!(exact_max_ns.sanitized().is_ok());
    }

    #[test]
    fn sanitized_rejects_empty_nul_and_oversized() {
        for bad_query in [
            String::new(),
            "   \n\t  ".to_string(),
            "hello\0world".to_string(),
            "a".repeat(MAX_HIPPO_QUERY_BYTES + 1),
        ] {
            let req = HippoQueryRequest {
                query: bad_query,
                ..Default::default()
            };
            assert!(req.sanitized().is_err());
        }

        let bad_ns = HippoQueryRequest {
            query: "valid".into(),
            namespace: Some("team\0x".into()),
            ..Default::default()
        };
        assert!(bad_ns.sanitized().is_err());

        let exact_max = HippoQueryRequest {
            query: "a".repeat(MAX_HIPPO_QUERY_BYTES),
            ..Default::default()
        };
        assert!(exact_max.sanitized().is_ok());
    }

    #[test]
    fn serde_json_roundtrip_and_defaults() {
        let req = HippoQueryRequest {
            query: "bridge entity".into(),
            mode: HippoRetrievalMode::HippoV2Faithful,
            top_k: 10,
            namespace: Some("research".into()),
            passage_node_weight: 0.35,
            damping_alpha: 0.60,
            ppr_iterations: 30,
            max_recognition_triples: 16,
        };
        let encoded = serde_json::to_string(&req).expect("serialize request");
        let decoded: HippoQueryRequest = serde_json::from_str(&encoded).expect("deserialize request");
        assert_eq!(req, decoded);

        let minimal: HippoQueryRequest =
            serde_json::from_str(r#"{"query":"minimal"}"#).expect("deserialize defaults");
        assert_eq!(minimal.query, "minimal");
        assert_eq!(minimal.mode, HippoRetrievalMode::PanyaForgeEnhanced);
        assert_eq!(minimal.top_k, 8);
        assert_eq!(minimal.namespace, None);
        assert!((minimal.passage_node_weight - 0.22).abs() < f64::EPSILON);
        assert!((minimal.damping_alpha - 0.50).abs() < f64::EPSILON);
        assert_eq!(minimal.ppr_iterations, 25);
        assert_eq!(minimal.max_recognition_triples, 12);

        let resp = HippoQueryResponse {
            query: "bridge entity".into(),
            mode: HippoRetrievalMode::HippoV2Faithful,
            ppr_iterations: 12,
            ..Default::default()
        };
        let resp_json = serde_json::to_string(&resp).expect("serialize response");
        let resp_decoded: HippoQueryResponse =
            serde_json::from_str(&resp_json).expect("deserialize response");
        assert_eq!(resp, resp_decoded);
    }
}
