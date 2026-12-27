//! Shared schema types and configuration for Phase 46:
//! Iterative Evidence-Sufficiency Wave-2 Inhibitory PPR & Prospective
//! Anticipatory Next-Hop Context Prefetch Engine.

use crate::graphrag::hippo::{
    ConductanceQueryRequest, HippoQueryIntent, HippoRetrievalHit, LatentBridgeEdge,
};
use serde::{Deserialize, Serialize};

/// Maximum query size accepted by Wave-2 PPR and Prospective Prefetch requests.
pub const MAX_PROSPECTIVE_QUERY_BYTES: usize = 4_096;
/// Maximum `active_file` length accepted by Prospective Prefetch requests.
pub const MAX_ACTIVE_FILE_BYTES: usize = 512;
/// Maximum `top_k` returned by Wave-2 PPR / Prospective Prefetch.
pub const MAX_PROSPECTIVE_TOP_K: usize = 30;
/// Default `top_k` for Wave-2 PPR / Prospective Prefetch.
pub const DEFAULT_PROSPECTIVE_TOP_K: usize = 8;
/// Maximum character count accepted for optional `namespace` in Prospective Prefetch requests.
const MAX_PROSPECTIVE_NAMESPACE_CHARS: usize = 128;
/// Maximum byte length accepted for optional `as_of` timestamp in Prospective Prefetch requests.
const MAX_PROSPECTIVE_AS_OF_BYTES: usize = 64;

fn is_forbidden_unicode(c: char) -> bool {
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

fn clamp_finite(value: f64, min: f64, max: f64, default: f64) -> f64 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        default
    }
}

fn default_true() -> bool {
    true
}

fn default_top_k() -> usize {
    DEFAULT_PROSPECTIVE_TOP_K
}

fn default_min_facet_coverage() -> f64 {
    0.85
}

fn default_max_ppr_entropy() -> f64 {
    0.88
}

fn default_min_hits() -> usize {
    2
}

fn default_inhibition_factor() -> f64 {
    0.15
}

fn default_wave2_fusion_weight() -> f64 {
    0.75
}

fn default_max_bridge_terms() -> usize {
    8
}

/// Configuration controlling Evidence-Sufficiency diagnosis and Wave-2 Inhibitory PPR.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Wave2PprConfig {
    /// Enable automatic Wave-2 inhibitory re-seeded PPR when Wave-1 is insufficient.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Minimum required query-facet coverage ratio (`0.10..=1.0`, default `0.85`).
    #[serde(default = "default_min_facet_coverage")]
    pub min_facet_coverage: f64,
    /// Normalized PPR entropy threshold above which Wave-2 triggers (`0.20..=1.0`, default `0.88`).
    #[serde(default = "default_max_ppr_entropy")]
    pub max_ppr_entropy: f64,
    /// Minimum Wave-1 hits required before treating evidence as sufficient (`1..=10`, default `2`).
    #[serde(default = "default_min_hits")]
    pub min_hits: usize,
    /// Inhibitory multiplier applied to already-saturated Wave-1 passage nodes (`0.05..=0.75`, default `0.15`).
    #[serde(default = "default_inhibition_factor")]
    pub inhibition_factor: f64,
    /// Relative fusion weight for Wave-2 ranked discoveries (`0.10..=1.50`, default `0.75`).
    #[serde(default = "default_wave2_fusion_weight")]
    pub wave2_fusion_weight: f64,
    /// Maximum unseen bridge terms extracted from Wave-1 hits to re-seed Wave-2 (`1..=16`, default `8`).
    #[serde(default = "default_max_bridge_terms")]
    pub max_bridge_terms: usize,
}

impl Default for Wave2PprConfig {
    fn default() -> Self {
        Self {
            enabled: default_true(),
            min_facet_coverage: default_min_facet_coverage(),
            max_ppr_entropy: default_max_ppr_entropy(),
            min_hits: default_min_hits(),
            inhibition_factor: default_inhibition_factor(),
            wave2_fusion_weight: default_wave2_fusion_weight(),
            max_bridge_terms: default_max_bridge_terms(),
        }
    }
}

impl Wave2PprConfig {
    /// Clamp configuration parameters to safe bounds, replacing NaN/non-finite
    /// floats and zero counts with safe defaults.
    pub fn sanitized(&self) -> Self {
        Self {
            enabled: self.enabled,
            min_facet_coverage: clamp_finite(
                self.min_facet_coverage,
                0.10,
                1.0,
                default_min_facet_coverage(),
            ),
            max_ppr_entropy: clamp_finite(
                self.max_ppr_entropy,
                0.20,
                1.0,
                default_max_ppr_entropy(),
            ),
            min_hits: if self.min_hits == 0 {
                default_min_hits()
            } else {
                self.min_hits.clamp(1, 10)
            },
            inhibition_factor: clamp_finite(
                self.inhibition_factor,
                0.05,
                0.75,
                default_inhibition_factor(),
            ),
            wave2_fusion_weight: clamp_finite(
                self.wave2_fusion_weight,
                0.10,
                1.50,
                default_wave2_fusion_weight(),
            ),
            max_bridge_terms: if self.max_bridge_terms == 0 {
                default_max_bridge_terms()
            } else {
                self.max_bridge_terms.clamp(1, 16)
            },
        }
    }
}

/// Diagnostic report produced by the Evidence-Sufficiency Inspector on a retrieval wave.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct EvidenceSufficiencyReport {
    pub total_facets: usize,
    pub covered_facets: Vec<String>,
    pub uncovered_facets: Vec<String>,
    /// Ratio of covered facets to total facets in `[0.0, 1.0]` (`1.0` when `total_facets == 0`).
    pub facet_coverage_ratio: f64,
    /// Normalized PPR score distribution entropy in `[0.0, 1.0]`.
    pub ppr_entropy: f64,
    /// True when active and superseded passages collide inside the top-k hits.
    pub temporal_conflict_detected: bool,
    /// Salient unseen phrase/entity bridge terms discovered in Wave-1 hits for Hop-2 expansion.
    pub missing_bridge_terms: Vec<String>,
    /// True when Wave-2 Inhibitory Re-Seeded PPR should trigger.
    pub needs_wave2: bool,
    /// Human-readable reasons why Wave-2 was triggered (empty when sufficient).
    pub trigger_reasons: Vec<String>,
}

/// Request payload for `POST /api/graph/hippo/wave2` and `query_wave2_hippo_scoped`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Wave2PprRequest {
    #[serde(flatten)]
    pub conductance: ConductanceQueryRequest,
    #[serde(default)]
    pub wave2_config: Wave2PprConfig,
}

impl Wave2PprRequest {
    /// Validate and normalize Wave-2 inhibitory PPR request parameters.
    pub fn sanitized(&self) -> anyhow::Result<Self> {
        Ok(Self {
            conductance: self.conductance.sanitized()?,
            wave2_config: self.wave2_config.sanitized(),
        })
    }
}

/// Response payload returned by Wave-2 Inhibitory Re-Seeded PPR.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Wave2PprResponse {
    pub query: String,
    pub detected_intent: HippoQueryIntent,
    pub wave1_hits_count: usize,
    pub wave2_triggered: bool,
    pub newly_discovered_passages: Vec<String>,
    pub sufficiency_before: EvidenceSufficiencyReport,
    pub sufficiency_after: EvidenceSufficiencyReport,
    pub supernodes_used: usize,
    pub latent_bridges_used: usize,
    pub hits: Vec<HippoRetrievalHit>,
    pub trace_en: String,
    pub trace_th: String,
    pub elapsed_ms: u64,
}

/// Request payload for Prospective / Anticipatory Next-Hop Context Prefetch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProspectiveContextRequest {
    pub query: String,
    /// Optional active file path or code symbol currently being edited/inspected.
    #[serde(default)]
    pub active_file: Option<String>,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    /// Include repository code blast-radius & test recommendations (admin/unscoped only).
    #[serde(default = "default_true")]
    pub include_code_impact: bool,
    /// Include recurring operational workflows & standing rules.
    #[serde(default = "default_true")]
    pub include_workflows: bool,
    /// Optional bi-temporal `as_of` cutoff forwarded to Wave-2 Dual-Graph PPR.
    #[serde(default)]
    pub as_of: Option<String>,
}

impl Default for ProspectiveContextRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            active_file: None,
            namespace: None,
            top_k: default_top_k(),
            include_code_impact: default_true(),
            include_workflows: default_true(),
            as_of: None,
        }
    }
}

impl ProspectiveContextRequest {
    /// Validate and normalize prospective prefetch request parameters.
    pub fn sanitized(&self) -> anyhow::Result<Self> {
        if self
            .query
            .chars()
            .any(|c| c == '\0' || (c.is_control() && c != '\n' && c != '\t'))
        {
            anyhow::bail!("prospective query must not contain NUL or control characters");
        }
        if self.query.len() > MAX_PROSPECTIVE_QUERY_BYTES {
            anyhow::bail!(
                "prospective query exceeds maximum length of {MAX_PROSPECTIVE_QUERY_BYTES} bytes (got {})",
                self.query.len()
            );
        }
        let cleaned_query: String = self
            .query
            .chars()
            .filter(|c| !is_forbidden_unicode(*c))
            .collect();
        let query = cleaned_query.trim();
        if query.is_empty() {
            anyhow::bail!("prospective query must not be empty");
        }

        let active_file = match self.active_file.as_deref() {
            Some(raw) => {
                if raw
                    .chars()
                    .any(|c| c == '\0' || c.is_control() || is_forbidden_unicode(c))
                {
                    anyhow::bail!(
                        "prospective active_file must not contain NUL, control, BiDi, or zero-width characters"
                    );
                }
                if raw.len() > MAX_ACTIVE_FILE_BYTES {
                    anyhow::bail!(
                        "prospective active_file exceeds maximum length of {MAX_ACTIVE_FILE_BYTES} bytes (got {})",
                        raw.len()
                    );
                }
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    if trimmed.contains("..")
                        || std::path::Path::new(trimmed)
                            .components()
                            .any(|c| matches!(c, std::path::Component::ParentDir))
                    {
                        anyhow::bail!(
                            "prospective active_file must not contain path traversal segments"
                        );
                    }
                    Some(trimmed.to_string())
                }
            }
            None => None,
        };

        let namespace = match self.namespace.as_deref() {
            Some(raw) => {
                if raw
                    .chars()
                    .any(|c| c == '\0' || c.is_control() || is_forbidden_unicode(c))
                {
                    anyhow::bail!(
                        "prospective namespace must not contain NUL, control, BiDi, or zero-width characters"
                    );
                }
                let char_count = raw.chars().count();
                if char_count > MAX_PROSPECTIVE_NAMESPACE_CHARS {
                    anyhow::bail!(
                        "prospective namespace exceeds maximum length of {MAX_PROSPECTIVE_NAMESPACE_CHARS} chars (got {char_count})"
                    );
                }
                if raw.contains('/') || raw.contains('\\') || raw.contains("..") {
                    anyhow::bail!(
                        "prospective namespace must not contain path separators or traversal sequences"
                    );
                }
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            }
            None => None,
        };

        let as_of = match self.as_of.as_deref() {
            Some(raw) => {
                if raw
                    .chars()
                    .any(|c| c == '\0' || c.is_control() || is_forbidden_unicode(c))
                {
                    anyhow::bail!(
                        "prospective as_of must not contain NUL, control, BiDi, or zero-width characters"
                    );
                }
                if raw.len() > MAX_PROSPECTIVE_AS_OF_BYTES {
                    anyhow::bail!(
                        "prospective as_of exceeds maximum length of {MAX_PROSPECTIVE_AS_OF_BYTES} bytes (got {})",
                        raw.len()
                    );
                }
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    crate::graphrag::hippo::parse_as_of_timestamp(trimmed)?;
                    Some(trimmed.to_string())
                }
            }
            None => None,
        };

        let top_k = if self.top_k == 0 {
            DEFAULT_PROSPECTIVE_TOP_K
        } else {
            self.top_k.clamp(1, MAX_PROSPECTIVE_TOP_K)
        };

        Ok(Self {
            query: query.to_string(),
            active_file,
            namespace,
            top_k,
            include_code_impact: self.include_code_impact,
            include_workflows: self.include_workflows,
            as_of,
        })
    }
}

/// Anticipatory historical decision or pitfall surfaced by Causal Lineage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProspectiveDecisionWarning {
    pub title: String,
    pub status: String,
    pub summary: String,
    #[serde(default)]
    pub rejected_alternatives: Vec<String>,
    #[serde(default)]
    pub related_files: Vec<String>,
}

/// Anticipatory standing rule or recurring workflow step hint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProspectiveWorkflowHint {
    pub source_kind: String,
    pub title: String,
    pub detail: String,
    pub namespace: String,
}

/// Anticipatory repository blast-radius hint (only emitted for unscoped/admin callers).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ProspectiveCodeBlastHint {
    pub target: String,
    #[serde(default)]
    pub direct_dependents: Vec<String>,
    #[serde(default)]
    pub transitive_dependents: Vec<String>,
    #[serde(default)]
    pub recommended_tests: Vec<String>,
    pub omitted_for_scope: bool,
}

/// Full response returned by `predict_next_context_scoped`, CLI `rag prospective`,
/// HTTP `POST /api/rag/prospective`, and MCP `panyaforge_prospective_prefetch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProspectiveContextResponse {
    pub query: String,
    #[serde(default)]
    pub active_file: Option<String>,
    pub detected_intent: HippoQueryIntent,
    pub wave2_triggered: bool,
    pub sufficiency_before: EvidenceSufficiencyReport,
    pub sufficiency_after: EvidenceSufficiencyReport,
    pub next_hop_passages: Vec<HippoRetrievalHit>,
    pub predicted_latent_links: Vec<LatentBridgeEdge>,
    pub decision_warnings: Vec<ProspectiveDecisionWarning>,
    pub workflow_and_rule_hints: Vec<ProspectiveWorkflowHint>,
    #[serde(default)]
    pub code_blast_hint: Option<ProspectiveCodeBlastHint>,
    pub anticipatory_brief_en: String,
    pub anticipatory_brief_th: String,
    pub elapsed_ms: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphrag::hippo::HippoQueryRequest;

    #[test]
    fn wave2_ppr_config_sanitized_clamps_bounds_and_handles_non_finite() {
        assert_eq!(
            Wave2PprConfig::default().sanitized(),
            Wave2PprConfig::default()
        );

        let low = Wave2PprConfig {
            enabled: false,
            min_facet_coverage: -0.5,
            max_ppr_entropy: 0.0,
            min_hits: 0,
            inhibition_factor: 0.0,
            wave2_fusion_weight: -1.0,
            max_bridge_terms: 0,
        }
        .sanitized();
        assert!(!low.enabled);
        assert!((low.min_facet_coverage - 0.10).abs() < f64::EPSILON);
        assert!((low.max_ppr_entropy - 0.20).abs() < f64::EPSILON);
        assert_eq!(low.min_hits, 2);
        assert!((low.inhibition_factor - 0.05).abs() < f64::EPSILON);
        assert!((low.wave2_fusion_weight - 0.10).abs() < f64::EPSILON);
        assert_eq!(low.max_bridge_terms, 8);

        let exact_min = Wave2PprConfig {
            min_hits: 1,
            max_bridge_terms: 1,
            ..Default::default()
        }
        .sanitized();
        assert_eq!(exact_min.min_hits, 1);
        assert_eq!(exact_min.max_bridge_terms, 1);

        let high = Wave2PprConfig {
            enabled: true,
            min_facet_coverage: 2.5,
            max_ppr_entropy: 1.9,
            min_hits: 50,
            inhibition_factor: 0.99,
            wave2_fusion_weight: 5.0,
            max_bridge_terms: 100,
        }
        .sanitized();
        assert!(high.enabled);
        assert!((high.min_facet_coverage - 1.0).abs() < f64::EPSILON);
        assert!((high.max_ppr_entropy - 1.0).abs() < f64::EPSILON);
        assert_eq!(high.min_hits, 10);
        assert!((high.inhibition_factor - 0.75).abs() < f64::EPSILON);
        assert!((high.wave2_fusion_weight - 1.50).abs() < f64::EPSILON);
        assert_eq!(high.max_bridge_terms, 16);

        for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let cfg = Wave2PprConfig {
                min_facet_coverage: non_finite,
                max_ppr_entropy: non_finite,
                inhibition_factor: non_finite,
                wave2_fusion_weight: non_finite,
                ..Default::default()
            }
            .sanitized();
            assert!((cfg.min_facet_coverage - 0.85).abs() < f64::EPSILON);
            assert!((cfg.max_ppr_entropy - 0.88).abs() < f64::EPSILON);
            assert!((cfg.inhibition_factor - 0.15).abs() < f64::EPSILON);
            assert!((cfg.wave2_fusion_weight - 0.75).abs() < f64::EPSILON);
        }
    }

    #[test]
    fn wave2_ppr_request_sanitized_validates_conductance_and_config() {
        let ok = Wave2PprRequest {
            conductance: ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: "  bridge missing evidence  ".into(),
                    top_k: 0,
                    ..Default::default()
                },
                as_of: Some("  2026-04-01  ".into()),
                ..Default::default()
            },
            wave2_config: Wave2PprConfig {
                min_facet_coverage: f64::NAN,
                min_hits: 0,
                max_bridge_terms: 40,
                ..Default::default()
            },
        }
        .sanitized()
        .expect("valid wave2 request");
        assert_eq!(ok.conductance.base.query, "bridge missing evidence");
        assert_eq!(ok.conductance.base.top_k, 1);
        assert_eq!(ok.conductance.as_of.as_deref(), Some("2026-04-01"));
        assert!((ok.wave2_config.min_facet_coverage - 0.85).abs() < f64::EPSILON);
        assert_eq!(ok.wave2_config.min_hits, 2);
        assert_eq!(ok.wave2_config.max_bridge_terms, 16);

        let bad_empty = Wave2PprRequest::default();
        assert!(bad_empty.sanitized().is_err());

        let bad_nul = Wave2PprRequest {
            conductance: ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: "bad\0query".into(),
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(bad_nul.sanitized().is_err());
    }

    #[test]
    fn prospective_context_request_sanitized_normalizes_and_clamps() {
        let ok = ProspectiveContextRequest {
            query: "  line one\n\tline two  ".into(),
            active_file: Some("  src/rag/prospective_types.rs  ".into()),
            namespace: Some("  engineering  ".into()),
            top_k: 0,
            include_code_impact: false,
            include_workflows: true,
            as_of: Some("  2026-04-01  ".into()),
        }
        .sanitized()
        .expect("valid prospective request");
        assert_eq!(ok.query, "line one\n\tline two");
        assert_eq!(
            ok.active_file.as_deref(),
            Some("src/rag/prospective_types.rs")
        );
        assert_eq!(ok.namespace.as_deref(), Some("engineering"));
        assert_eq!(ok.top_k, DEFAULT_PROSPECTIVE_TOP_K);
        assert!(!ok.include_code_impact);
        assert!(ok.include_workflows);
        assert_eq!(ok.as_of.as_deref(), Some("2026-04-01"));

        let clamped_high = ProspectiveContextRequest {
            query: "prefetch".into(),
            top_k: MAX_PROSPECTIVE_TOP_K + 50,
            ..Default::default()
        }
        .sanitized()
        .expect("clamped high top_k");
        assert_eq!(clamped_high.top_k, MAX_PROSPECTIVE_TOP_K);

        let min_top_k = ProspectiveContextRequest {
            query: "prefetch".into(),
            top_k: 1,
            ..Default::default()
        }
        .sanitized()
        .expect("min top_k");
        assert_eq!(min_top_k.top_k, 1);

        for blank in ["", "   "] {
            let req = ProspectiveContextRequest {
                query: "valid".into(),
                active_file: Some(blank.into()),
                namespace: Some(blank.into()),
                as_of: Some(blank.into()),
                ..Default::default()
            }
            .sanitized()
            .expect("blank optionals map to None");
            assert_eq!(req.active_file, None);
            assert_eq!(req.namespace, None);
            assert_eq!(req.as_of, None);
        }

        for valid_as_of in ["2026-04", "2026-04-01", "2026-04-01T12:30:00Z"] {
            let req = ProspectiveContextRequest {
                query: "temporal".into(),
                as_of: Some(valid_as_of.into()),
                ..Default::default()
            }
            .sanitized()
            .expect("valid as_of accepted");
            assert_eq!(req.as_of.as_deref(), Some(valid_as_of));
        }

        let exact_limits = ProspectiveContextRequest {
            query: "q".repeat(MAX_PROSPECTIVE_QUERY_BYTES),
            active_file: Some("f".repeat(MAX_ACTIVE_FILE_BYTES)),
            namespace: Some("n".repeat(MAX_PROSPECTIVE_NAMESPACE_CHARS)),
            ..Default::default()
        };
        assert!(exact_limits.sanitized().is_ok());
    }

    #[test]
    fn prospective_context_request_sanitized_rejects_invalid_inputs() {
        for bad_query in [
            String::new(),
            "   \n\t  ".into(),
            "bad\0query".into(),
            "bad\rquery".into(),
            "bad\x1bquery".into(),
            "\u{202E}\u{202C}".into(),
            "\u{200B}\u{200D}".into(),
            "\u{FEFF}\u{2060}".into(),
            "q".repeat(MAX_PROSPECTIVE_QUERY_BYTES + 1),
        ] {
            let req = ProspectiveContextRequest {
                query: bad_query,
                ..Default::default()
            };
            assert!(req.sanitized().is_err());
        }

        let stripped = ProspectiveContextRequest {
            query: "safe\u{202E}\u{200B}\u{FEFF}query".into(),
            ..Default::default()
        }
        .sanitized()
        .expect("embedded BiDi/ZWSP chars stripped cleanly from query");
        assert_eq!(stripped.query, "safequery");

        for bad_active_file in [
            "src/a\0.rs".into(),
            "src/a\n.rs".into(),
            "src/a\t.rs".into(),
            "src/a\x1b.rs".into(),
            "src/\u{2066}a.rs".into(),
            "src/\u{2060}a.rs".into(),
            "../etc/passwd".into(),
            "src/../../secret.rs".into(),
            "src\\..\\secret.rs".into(),
            "f".repeat(MAX_ACTIVE_FILE_BYTES + 1),
        ] {
            let req = ProspectiveContextRequest {
                query: "valid".into(),
                active_file: Some(bad_active_file),
                ..Default::default()
            };
            assert!(req.sanitized().is_err());
        }

        for bad_namespace in [
            "ns\0".into(),
            "ns\n".into(),
            "ns\t".into(),
            "ns\x1b".into(),
            "ns\u{200F}".into(),
            "ns\u{200D}".into(),
            "n".repeat(MAX_PROSPECTIVE_NAMESPACE_CHARS + 1),
            "ก".repeat(MAX_PROSPECTIVE_NAMESPACE_CHARS + 1),
            "team/sub".into(),
            "team\\sub".into(),
            "../escape".into(),
            "team..escape".into(),
        ] {
            let req = ProspectiveContextRequest {
                query: "valid".into(),
                namespace: Some(bad_namespace),
                ..Default::default()
            };
            assert!(req.sanitized().is_err());
        }

        for bad_as_of in [
            "\n".into(),
            "\t".into(),
            "2026-04-01\0".into(),
            "2026-04-01\x1b".into(),
            "2026-04-01\u{061C}".into(),
            "2026-04-01\u{200C}".into(),
            format!("{}2026-04-01", " ".repeat(MAX_PROSPECTIVE_AS_OF_BYTES)),
            "not-a-date".into(),
            "2026-02-30".into(),
            "2026-13".into(),
        ] {
            let req = ProspectiveContextRequest {
                query: "valid".into(),
                as_of: Some(bad_as_of),
                ..Default::default()
            };
            assert!(req.sanitized().is_err());
        }
    }

    #[test]
    fn serde_roundtrips_and_defaults() {
        let default_cfg: Wave2PprConfig =
            serde_json::from_str("{}").expect("deserialize default wave2 config");
        assert_eq!(default_cfg, Wave2PprConfig::default());

        let wave2_req = Wave2PprRequest {
            conductance: ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: "multi-hop check".into(),
                    top_k: 6,
                    ..Default::default()
                },
                intent_override: Some(HippoQueryIntent::MultiHop),
                as_of: Some("2026-04-01".into()),
                ..Default::default()
            },
            wave2_config: Wave2PprConfig {
                enabled: true,
                min_facet_coverage: 0.75,
                max_ppr_entropy: 0.80,
                min_hits: 3,
                inhibition_factor: 0.25,
                wave2_fusion_weight: 0.90,
                max_bridge_terms: 6,
            },
        };
        let encoded = serde_json::to_string(&wave2_req).expect("serialize wave2 request");
        let decoded: Wave2PprRequest =
            serde_json::from_str(&encoded).expect("deserialize wave2 request");
        assert_eq!(wave2_req, decoded);

        let minimal_wave2: Wave2PprRequest =
            serde_json::from_str(r#"{"query":"minimal"}"#).expect("deserialize minimal wave2");
        assert_eq!(minimal_wave2.conductance.base.query, "minimal");
        assert_eq!(minimal_wave2.wave2_config, Wave2PprConfig::default());

        let hit = HippoRetrievalHit {
            rank: 1,
            passage_id: "passage:c1".into(),
            chunk_id: "c1".into(),
            doc_id: "d1".into(),
            doc_title: "Migration ADR".into(),
            namespace: "arch".into(),
            preview: "Switched to dual-graph PPR.".into(),
            score: 0.92,
            ppr_score: 0.85,
            direct_passage_score: 0.70,
            phrase_bridge_score: 0.55,
            is_superseded: false,
            matched_triples: vec!["ppr -> improves -> recall".into()],
            matched_phrases: vec!["dual-graph ppr".into()],
        };
        let report = EvidenceSufficiencyReport {
            total_facets: 2,
            covered_facets: vec!["ppr".into()],
            uncovered_facets: vec!["rollback".into()],
            facet_coverage_ratio: 0.5,
            ppr_entropy: 0.91,
            temporal_conflict_detected: false,
            missing_bridge_terms: vec!["rollback".into()],
            needs_wave2: true,
            trigger_reasons: vec!["low_facet_coverage".into()],
        };
        let wave2_resp = Wave2PprResponse {
            query: "multi-hop check".into(),
            detected_intent: HippoQueryIntent::MultiHop,
            wave1_hits_count: 1,
            wave2_triggered: true,
            newly_discovered_passages: vec!["passage:c1".into()],
            sufficiency_before: report.clone(),
            sufficiency_after: EvidenceSufficiencyReport {
                needs_wave2: false,
                facet_coverage_ratio: 1.0,
                ..report.clone()
            },
            supernodes_used: 2,
            latent_bridges_used: 1,
            hits: vec![hit.clone()],
            trace_en: "wave2 triggered".into(),
            trace_th: "เรียก wave2".into(),
            elapsed_ms: 14,
        };
        let wave2_resp_json =
            serde_json::to_string(&wave2_resp).expect("serialize wave2 response");
        let wave2_resp_decoded: Wave2PprResponse =
            serde_json::from_str(&wave2_resp_json).expect("deserialize wave2 response");
        assert_eq!(wave2_resp, wave2_resp_decoded);

        let minimal_prosp: ProspectiveContextRequest =
            serde_json::from_str(r#"{"query":"next hop"}"#).expect("deserialize minimal prosp");
        assert_eq!(minimal_prosp.query, "next hop");
        assert_eq!(minimal_prosp.active_file, None);
        assert_eq!(minimal_prosp.namespace, None);
        assert_eq!(minimal_prosp.top_k, DEFAULT_PROSPECTIVE_TOP_K);
        assert!(minimal_prosp.include_code_impact);
        assert!(minimal_prosp.include_workflows);
        assert_eq!(minimal_prosp.as_of, None);

        let prosp_req = ProspectiveContextRequest {
            query: "editing prospective types".into(),
            active_file: Some("src/rag/prospective_types.rs".into()),
            namespace: Some("arch".into()),
            top_k: 5,
            include_code_impact: true,
            include_workflows: false,
            as_of: Some("2026-04-01".into()),
        };
        let prosp_req_json =
            serde_json::to_string(&prosp_req).expect("serialize prospective request");
        let prosp_req_decoded: ProspectiveContextRequest =
            serde_json::from_str(&prosp_req_json).expect("deserialize prospective request");
        assert_eq!(prosp_req, prosp_req_decoded);

        let prosp_resp = ProspectiveContextResponse {
            query: "editing prospective types".into(),
            active_file: Some("src/rag/prospective_types.rs".into()),
            detected_intent: HippoQueryIntent::CodeImpact,
            wave2_triggered: true,
            sufficiency_before: report,
            sufficiency_after: EvidenceSufficiencyReport::default(),
            next_hop_passages: vec![hit],
            predicted_latent_links: vec![LatentBridgeEdge {
                id: "latent:0123456789abcdef".into(),
                phrase_a: "phrase:a".into(),
                surface_a: "a".into(),
                phrase_b: "phrase:b".into(),
                surface_b: "b".into(),
                score: 0.77,
                adamic_adar: 0.5,
                resource_allocation: 0.27,
                reason: "adamic_adar".into(),
                shared_witnesses: vec!["passage:c1".into()],
                namespaces: vec!["arch".into()],
            }],
            decision_warnings: vec![ProspectiveDecisionWarning {
                title: "Keep fail-closed scoping".into(),
                status: "accepted".into(),
                summary: "Reject traversal segments in namespaces.".into(),
                rejected_alternatives: vec!["allow slash".into()],
                related_files: vec!["src/rag/prospective_types.rs".into()],
            }],
            workflow_and_rule_hints: vec![ProspectiveWorkflowHint {
                source_kind: "rule".into(),
                title: "Sanitize all request inputs".into(),
                detail: "Clamp floats and reject control chars.".into(),
                namespace: "arch".into(),
            }],
            code_blast_hint: Some(ProspectiveCodeBlastHint {
                target: "src/rag/prospective_types.rs".into(),
                direct_dependents: vec!["src/rag/mod.rs".into()],
                transitive_dependents: vec![],
                recommended_tests: vec!["prospective_types::tests".into()],
                omitted_for_scope: false,
            }),
            anticipatory_brief_en: "Review namespace validation.".into(),
            anticipatory_brief_th: "ตรวจสอบการกรอง namespace".into(),
            elapsed_ms: 9,
        };
        let prosp_resp_json =
            serde_json::to_string(&prosp_resp).expect("serialize prospective response");
        let prosp_resp_decoded: ProspectiveContextResponse =
            serde_json::from_str(&prosp_resp_json).expect("deserialize prospective response");
        assert_eq!(prosp_resp, prosp_resp_decoded);
    }
}
