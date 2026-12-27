//! Types for Phase 43: Dentate-Gyrus Pattern Separation (Inhibitory Hub Masking)
//! & Relation-Typed Bi-Temporal Conductance PPR (beyond HippoRAG v2 / v3).

use super::query_types::{is_bidi_or_stealth, HippoQueryRequest, HippoQueryResponse};
use super::types::HippoEdgeKind;
use serde::{Deserialize, Serialize};

/// Query intent controlling relation-typed edge conductance during dual-graph PPR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HippoQueryIntent {
    /// Evolution, migrations, supersession, time-travel (`as_of`, latest, Q1..Q4).
    Temporal,
    /// Architectural decisions, "why?", rejected alternatives, ADRs, tradeoffs.
    Causal,
    /// Multi-hop associative entity bridging across disparate notes.
    MultiHop,
    /// Broad overview, architecture synthesis, landscape summary.
    Thematic,
    /// Code blast-radius, callers, imports, module coupling, refactoring impact.
    CodeImpact,
    /// Runbooks, playbooks, step-by-step troubleshooting, operational fixes.
    Procedural,
    /// Default balanced general-purpose retrieval.
    #[default]
    Balanced,
}

impl HippoQueryIntent {
    pub fn parse_intent(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "temporal" | "time" | "bitemporal" | "evolution" => Some(Self::Temporal),
            "causal" | "why" | "decision" | "adr" => Some(Self::Causal),
            "multihop" | "multi_hop" | "multi-hop" | "bridge" => Some(Self::MultiHop),
            "thematic" | "overview" | "summary" | "global" => Some(Self::Thematic),
            "code" | "code_impact" | "code-impact" | "impact" | "blast" => Some(Self::CodeImpact),
            "procedural" | "playbook" | "runbook" | "howto" | "how_to" => Some(Self::Procedural),
            "balanced" | "default" => Some(Self::Balanced),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Temporal => "temporal",
            Self::Causal => "causal",
            Self::MultiHop => "multi_hop",
            Self::Thematic => "thematic",
            Self::CodeImpact => "code_impact",
            Self::Procedural => "procedural",
            Self::Balanced => "balanced",
        }
    }
}

/// Edge-conductance multiplier profile conditioned on [`HippoQueryIntent`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConductanceProfile {
    pub intent: HippoQueryIntent,
    pub factual_mult: f64,
    pub synonymy_mult: f64,
    pub containment_mult: f64,
    pub causal_mult: f64,
    pub supernode_mult: f64,
    pub latent_bridge_mult: f64,
    pub superseded_edge_factor: f64,
    pub disputed_edge_factor: f64,
    pub recommended_passage_weight: f64,
}

impl ConductanceProfile {
    pub fn for_intent(intent: HippoQueryIntent) -> Self {
        match intent {
            HippoQueryIntent::Temporal => Self {
                intent,
                factual_mult: 1.0,
                synonymy_mult: 0.90,
                containment_mult: 1.05,
                causal_mult: 1.65,
                supernode_mult: 0.85,
                latent_bridge_mult: 0.80,
                superseded_edge_factor: 0.12,
                disputed_edge_factor: 0.75,
                recommended_passage_weight: 0.25,
            },
            HippoQueryIntent::Causal => Self {
                intent,
                factual_mult: 1.0,
                synonymy_mult: 0.95,
                containment_mult: 1.0,
                causal_mult: 1.80,
                supernode_mult: 1.15,
                latent_bridge_mult: 1.10,
                superseded_edge_factor: 0.20,
                disputed_edge_factor: 0.85,
                recommended_passage_weight: 0.24,
            },
            HippoQueryIntent::MultiHop => Self {
                intent,
                factual_mult: 1.35,
                synonymy_mult: 1.30,
                containment_mult: 0.95,
                causal_mult: 1.25,
                supernode_mult: 0.90,
                latent_bridge_mult: 1.35,
                superseded_edge_factor: 0.25,
                disputed_edge_factor: 0.80,
                recommended_passage_weight: 0.18,
            },
            HippoQueryIntent::Thematic => Self {
                intent,
                factual_mult: 0.95,
                synonymy_mult: 1.10,
                containment_mult: 1.25,
                causal_mult: 1.15,
                supernode_mult: 1.70,
                latent_bridge_mult: 1.05,
                superseded_edge_factor: 0.22,
                disputed_edge_factor: 0.85,
                recommended_passage_weight: 0.34,
            },
            HippoQueryIntent::CodeImpact => Self {
                intent,
                factual_mult: 1.30,
                synonymy_mult: 0.85,
                containment_mult: 1.15,
                causal_mult: 1.35,
                supernode_mult: 0.95,
                latent_bridge_mult: 1.15,
                superseded_edge_factor: 0.20,
                disputed_edge_factor: 0.80,
                recommended_passage_weight: 0.22,
            },
            HippoQueryIntent::Procedural => Self {
                intent,
                factual_mult: 1.15,
                synonymy_mult: 1.05,
                containment_mult: 1.25,
                causal_mult: 1.20,
                supernode_mult: 1.10,
                latent_bridge_mult: 0.95,
                superseded_edge_factor: 0.20,
                disputed_edge_factor: 0.80,
                recommended_passage_weight: 0.30,
            },
            HippoQueryIntent::Balanced => Self {
                intent,
                factual_mult: 1.10,
                synonymy_mult: 1.05,
                containment_mult: 1.05,
                causal_mult: 1.35,
                supernode_mult: 1.15,
                latent_bridge_mult: 1.05,
                superseded_edge_factor: 0.22,
                disputed_edge_factor: 0.82,
                recommended_passage_weight: 0.24,
            },
        }
    }

    pub fn edge_kind_multiplier(&self, kind: HippoEdgeKind) -> f64 {
        match kind {
            HippoEdgeKind::Factual => self.factual_mult,
            HippoEdgeKind::Synonymy => self.synonymy_mult,
            HippoEdgeKind::Containment => self.containment_mult,
            HippoEdgeKind::Causal => self.causal_mult,
            HippoEdgeKind::SupernodeMember => self.supernode_mult,
            HippoEdgeKind::LatentBridge => self.latent_bridge_mult,
        }
    }
}

/// Configuration for Dentate-Gyrus Pattern Separation (hub inhibition + hit orthogonalization).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatternSeparationConfig {
    /// Master enable flag.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Strength of GABAergic-style hub inhibition in `[0.0, 0.9]`.
    #[serde(default = "default_hub_inhibition")]
    pub hub_inhibition_strength: f64,
    /// Minimum degree above which a non-rare phrase is treated as a hub candidate.
    #[serde(default = "default_hub_min_degree")]
    pub min_hub_degree: usize,
    /// Jaccard token similarity threshold above which a lower-ranked hit is treated as near-duplicate.
    #[serde(default = "default_dup_jaccard")]
    pub near_duplicate_jaccard: f64,
    /// Maximum passages retained per `doc_id` after orthogonalization (0 = unlimited).
    #[serde(default = "default_max_per_doc")]
    pub max_passages_per_doc: usize,
}

fn default_true() -> bool {
    true
}
fn default_hub_inhibition() -> f64 {
    0.65
}
fn default_hub_min_degree() -> usize {
    8
}
fn default_dup_jaccard() -> f64 {
    0.72
}
fn default_max_per_doc() -> usize {
    2
}

impl Default for PatternSeparationConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            hub_inhibition_strength: default_hub_inhibition(),
            min_hub_degree: default_hub_min_degree(),
            near_duplicate_jaccard: default_dup_jaccard(),
            max_passages_per_doc: default_max_per_doc(),
        }
    }
}

impl PatternSeparationConfig {
    /// Clamp configuration parameters to safe bounds, replacing NaN with defaults.
    pub fn sanitized(&self) -> Self {
        let hub_inhibition_strength = if self.hub_inhibition_strength.is_nan() {
            default_hub_inhibition()
        } else {
            self.hub_inhibition_strength.clamp(0.0, 0.9)
        };
        let near_duplicate_jaccard = if self.near_duplicate_jaccard.is_nan() {
            default_dup_jaccard()
        } else {
            self.near_duplicate_jaccard.clamp(0.30, 0.99)
        };
        Self {
            enabled: self.enabled,
            hub_inhibition_strength,
            min_hub_degree: self.min_hub_degree.clamp(2, 1_000),
            near_duplicate_jaccard,
            max_passages_per_doc: self.max_passages_per_doc.min(20),
        }
    }
}

/// Summary of an inhibited generic hub phrase during Pattern Separation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InhibitedHubPhrase {
    pub phrase_id: String,
    pub surface: String,
    pub degree: usize,
    /// Multiplicative conductance factor applied (`(0.10..1.0)`).
    pub conductance_factor: f64,
}

/// Diagnostic report of Dentate-Gyrus Pattern Separation & temporal filtering.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PatternSeparationReport {
    pub enabled: bool,
    pub hub_threshold_degree: usize,
    pub inhibited_hubs: Vec<InhibitedHubPhrase>,
    pub orthogonalized_duplicates: usize,
    pub superseded_edges_attenuated: usize,
    pub as_of_filtered_passages: usize,
}

/// Request for Phase 43 Relation-Typed Bi-Temporal Conductance + Pattern Separation retrieval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConductanceQueryRequest {
    #[serde(flatten)]
    pub base: HippoQueryRequest,
    /// Optional explicit intent override; when `None`, auto-classified from query & `as_of`.
    #[serde(default)]
    pub intent_override: Option<HippoQueryIntent>,
    /// Optional ISO-8601 date (`YYYY-MM-DD`) or RFC3339 timestamp for bi-temporal time-travel PPR.
    #[serde(default)]
    pub as_of: Option<String>,
    /// Enable relation-typed edge conductance (default `true`).
    #[serde(default = "default_true")]
    pub enable_typed_conductance: bool,
    /// Dentate-Gyrus Pattern Separation configuration.
    #[serde(default)]
    pub pattern_separation: PatternSeparationConfig,
}

impl Default for ConductanceQueryRequest {
    fn default() -> Self {
        Self {
            base: HippoQueryRequest::default(),
            intent_override: None,
            as_of: None,
            enable_typed_conductance: true,
            pattern_separation: PatternSeparationConfig::default(),
        }
    }
}

impl ConductanceQueryRequest {
    /// Validate and normalize conductance retrieval request parameters.
    pub fn sanitized(&self) -> anyhow::Result<Self> {
        let base = self.base.sanitized()?;
        let as_of = match self.as_of.as_deref() {
            Some(raw) => {
                if raw.len() > 64 {
                    anyhow::bail!(
                        "conductance query as_of exceeds maximum length of 64 bytes (got {})",
                        raw.len()
                    );
                }
                if raw
                    .chars()
                    .any(|c| c == '\0' || c.is_control() || is_bidi_or_stealth(c))
                {
                    anyhow::bail!(
                        "conductance query as_of must not contain NUL, control, bidirectional, or invisible characters"
                    );
                }
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    super::temporal_filter::parse_as_of_timestamp(trimmed)?;
                    Some(trimmed.to_string())
                }
            }
            None => None,
        };

        Ok(Self {
            base,
            intent_override: self.intent_override,
            as_of,
            enable_typed_conductance: self.enable_typed_conductance,
            pattern_separation: self.pattern_separation.sanitized(),
        })
    }
}

/// Response returned by Phase 43 Conductance + Pattern Separation retrieval.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ConductanceQueryResponse {
    pub response: HippoQueryResponse,
    pub detected_intent: HippoQueryIntent,
    pub intent_confidence: f64,
    #[serde(default)]
    pub intent_cues: Vec<String>,
    pub conductance_profile: ConductanceProfile,
    pub pattern_separation: PatternSeparationReport,
    #[serde(default)]
    pub as_of: Option<String>,
}

impl Default for ConductanceProfile {
    fn default() -> Self {
        Self::for_intent(HippoQueryIntent::Balanced)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_intent_aliases_and_unknown() {
        let cases = [
            ("  Temporal ", HippoQueryIntent::Temporal, "temporal"),
            ("bitemporal", HippoQueryIntent::Temporal, "temporal"),
            ("why", HippoQueryIntent::Causal, "causal"),
            ("ADR", HippoQueryIntent::Causal, "causal"),
            ("multi-hop", HippoQueryIntent::MultiHop, "multi_hop"),
            ("bridge", HippoQueryIntent::MultiHop, "multi_hop"),
            ("overview", HippoQueryIntent::Thematic, "thematic"),
            ("code-impact", HippoQueryIntent::CodeImpact, "code_impact"),
            ("blast", HippoQueryIntent::CodeImpact, "code_impact"),
            ("runbook", HippoQueryIntent::Procedural, "procedural"),
            ("default", HippoQueryIntent::Balanced, "balanced"),
        ];
        for (raw, expected, label) in cases {
            let parsed = HippoQueryIntent::parse_intent(raw);
            assert_eq!(parsed, Some(expected));
            assert_eq!(expected.as_str(), label);
        }
        assert_eq!(HippoQueryIntent::parse_intent(""), None);
        assert_eq!(HippoQueryIntent::parse_intent("unknown_intent"), None);
    }

    #[test]
    fn conductance_profile_for_intent_and_edge_multipliers() {
        let intents = [
            HippoQueryIntent::Temporal,
            HippoQueryIntent::Causal,
            HippoQueryIntent::MultiHop,
            HippoQueryIntent::Thematic,
            HippoQueryIntent::CodeImpact,
            HippoQueryIntent::Procedural,
            HippoQueryIntent::Balanced,
        ];
        for intent in intents {
            let p = ConductanceProfile::for_intent(intent);
            assert_eq!(p.intent, intent);
            assert!((p.edge_kind_multiplier(HippoEdgeKind::Factual) - p.factual_mult).abs() < f64::EPSILON);
            assert!((p.edge_kind_multiplier(HippoEdgeKind::Synonymy) - p.synonymy_mult).abs() < f64::EPSILON);
            assert!((p.edge_kind_multiplier(HippoEdgeKind::Containment) - p.containment_mult).abs() < f64::EPSILON);
            assert!((p.edge_kind_multiplier(HippoEdgeKind::Causal) - p.causal_mult).abs() < f64::EPSILON);
            assert!((p.edge_kind_multiplier(HippoEdgeKind::SupernodeMember) - p.supernode_mult).abs() < f64::EPSILON);
            assert!((p.edge_kind_multiplier(HippoEdgeKind::LatentBridge) - p.latent_bridge_mult).abs() < f64::EPSILON);
        }

        assert_eq!(
            ConductanceProfile::default(),
            ConductanceProfile::for_intent(HippoQueryIntent::Balanced)
        );
        assert!(
            ConductanceProfile::for_intent(HippoQueryIntent::Causal).causal_mult
                > ConductanceProfile::for_intent(HippoQueryIntent::Balanced).causal_mult
        );
        assert!(
            ConductanceProfile::for_intent(HippoQueryIntent::Thematic).supernode_mult
                > ConductanceProfile::for_intent(HippoQueryIntent::Balanced).supernode_mult
        );
        assert!(
            ConductanceProfile::for_intent(HippoQueryIntent::Temporal).superseded_edge_factor
                < ConductanceProfile::for_intent(HippoQueryIntent::Balanced).superseded_edge_factor
        );
    }

    #[test]
    fn pattern_separation_sanitized_bounds_and_nan() {
        let low = PatternSeparationConfig {
            enabled: false,
            hub_inhibition_strength: -0.5,
            min_hub_degree: 0,
            near_duplicate_jaccard: 0.05,
            max_passages_per_doc: 0,
        }
        .sanitized();
        assert!(!low.enabled);
        assert!((low.hub_inhibition_strength - 0.0).abs() < f64::EPSILON);
        assert_eq!(low.min_hub_degree, 2);
        assert!((low.near_duplicate_jaccard - 0.30).abs() < f64::EPSILON);
        assert_eq!(low.max_passages_per_doc, 0);

        let high = PatternSeparationConfig {
            enabled: true,
            hub_inhibition_strength: 2.5,
            min_hub_degree: 5_000,
            near_duplicate_jaccard: 1.5,
            max_passages_per_doc: 99,
        }
        .sanitized();
        assert!((high.hub_inhibition_strength - 0.9).abs() < f64::EPSILON);
        assert_eq!(high.min_hub_degree, 1_000);
        assert!((high.near_duplicate_jaccard - 0.99).abs() < f64::EPSILON);
        assert_eq!(high.max_passages_per_doc, 20);

        let nan = PatternSeparationConfig {
            hub_inhibition_strength: f64::NAN,
            near_duplicate_jaccard: f64::NAN,
            ..Default::default()
        }
        .sanitized();
        assert!((nan.hub_inhibition_strength - 0.65).abs() < f64::EPSILON);
        assert!((nan.near_duplicate_jaccard - 0.72).abs() < f64::EPSILON);
    }

    #[test]
    fn conductance_request_sanitized_validates_base_and_as_of() {
        let ok = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "  causal migration  ".into(),
                top_k: 0,
                ..Default::default()
            },
            intent_override: Some(HippoQueryIntent::Causal),
            as_of: Some("  2026-04-01  ".into()),
            enable_typed_conductance: false,
            pattern_separation: PatternSeparationConfig {
                min_hub_degree: 1,
                max_passages_per_doc: 50,
                ..Default::default()
            },
        }
        .sanitized()
        .expect("valid request");
        assert_eq!(ok.base.query, "causal migration");
        assert_eq!(ok.base.top_k, 1);
        assert_eq!(ok.intent_override, Some(HippoQueryIntent::Causal));
        assert_eq!(ok.as_of.as_deref(), Some("2026-04-01"));
        assert!(!ok.enable_typed_conductance);
        assert_eq!(ok.pattern_separation.min_hub_degree, 2);
        assert_eq!(ok.pattern_separation.max_passages_per_doc, 20);

        for blank in ["", "   "] {
            let req = ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: "valid".into(),
                    ..Default::default()
                },
                as_of: Some(blank.into()),
                ..Default::default()
            }
            .sanitized()
            .expect("blank as_of maps to None");
            assert_eq!(req.as_of, None);
        }

        for valid_ts in ["2026-04-01T12:30:00Z", "2026-04-01T12:30:00+07:00", "2026-04"] {
            let req = ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: "valid".into(),
                    ..Default::default()
                },
                as_of: Some(valid_ts.into()),
                ..Default::default()
            }
            .sanitized()
            .expect("valid ISO-8601/RFC3339 as_of should pass");
            assert_eq!(req.as_of.as_deref(), Some(valid_ts));
        }

        for bad_as_of in [
            "2026-01-01\0".to_string(),
            "2026-01-01\n".to_string(),
            "2026-01-01\x1b".to_string(),
            "2026-01-01\u{202E}".to_string(),
            "2026-01-01\u{200B}".to_string(),
            "not-a-timestamp".to_string(),
            "2".repeat(64),
            "2".repeat(65),
        ] {
            let req = ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: "valid".into(),
                    ..Default::default()
                },
                as_of: Some(bad_as_of),
                ..Default::default()
            };
            assert!(req.sanitized().is_err());
        }

        let bad_base = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "bad\0query".into(),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(bad_base.sanitized().is_err());
    }

    #[test]
    fn serde_roundtrip_and_defaults() {
        let req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "impact check".into(),
                top_k: 5,
                ..Default::default()
            },
            intent_override: Some(HippoQueryIntent::CodeImpact),
            as_of: Some("2026-03-15".into()),
            enable_typed_conductance: false,
            pattern_separation: PatternSeparationConfig {
                enabled: false,
                hub_inhibition_strength: 0.4,
                min_hub_degree: 10,
                near_duplicate_jaccard: 0.8,
                max_passages_per_doc: 3,
            },
        };
        let encoded = serde_json::to_string(&req).expect("serialize request");
        let decoded: ConductanceQueryRequest =
            serde_json::from_str(&encoded).expect("deserialize request");
        assert_eq!(req, decoded);

        let minimal: ConductanceQueryRequest =
            serde_json::from_str(r#"{"query":"minimal"}"#).expect("deserialize minimal");
        assert_eq!(minimal.base.query, "minimal");
        assert_eq!(minimal.intent_override, None);
        assert_eq!(minimal.as_of, None);
        assert!(minimal.enable_typed_conductance);
        assert_eq!(minimal.pattern_separation, PatternSeparationConfig::default());

        let resp = ConductanceQueryResponse {
            response: HippoQueryResponse::default(),
            detected_intent: HippoQueryIntent::Temporal,
            intent_confidence: 0.91,
            intent_cues: vec!["as_of".into()],
            conductance_profile: ConductanceProfile::for_intent(HippoQueryIntent::Temporal),
            pattern_separation: PatternSeparationReport {
                enabled: true,
                hub_threshold_degree: 8,
                inhibited_hubs: vec![InhibitedHubPhrase {
                    phrase_id: "phrase:system".into(),
                    surface: "system".into(),
                    degree: 24,
                    conductance_factor: 0.45,
                }],
                orthogonalized_duplicates: 2,
                superseded_edges_attenuated: 3,
                as_of_filtered_passages: 1,
            },
            as_of: Some("2026-03-15".into()),
        };
        let resp_json = serde_json::to_string(&resp).expect("serialize response");
        let resp_decoded: ConductanceQueryResponse =
            serde_json::from_str(&resp_json).expect("deserialize response");
        assert_eq!(resp, resp_decoded);
    }
}
