//! Core data types and configuration for Phase 45: Hebbian Synaptic Plasticity
//! Engine (bounded LTP/LTD edge-weight learning with Ebbinghaus homeostatic decay).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Persisted schema version for `<store>/graph/synaptic_weights.json`.
pub const SYNAPTIC_WEIGHT_STORE_VERSION: u32 = 1;
/// Hard cap on persisted synaptic weight store file size (16 MiB).
pub const MAX_SYNAPTIC_STORE_BYTES: u64 = 16 * 1024 * 1024;
/// Hard cap on tracked synaptic edges to bound memory and disk usage.
pub const MAX_SYNAPTIC_EDGES: usize = 10_000;
/// Hard lower bound for a depressed synaptic edge multiplier (LTD floor).
pub const MIN_SYNAPTIC_MULTIPLIER: f64 = 0.25;
/// Hard upper bound for a potentiated synaptic edge multiplier (LTP ceiling).
pub const MAX_SYNAPTIC_MULTIPLIER: f64 = 2.20;
/// Neutral baseline multiplier for unmodified edges.
pub const NEUTRAL_SYNAPTIC_MULTIPLIER: f64 = 1.0;

const MAX_SIGNAL_FIELD_BYTES: usize = 256;
const MAX_REQUEST_NAMESPACE_CHARS: usize = 128;
const MAX_TRAIN_SIGNALS: usize = 256;

fn clamp_finite(value: f64, min: f64, max: f64, fallback: f64) -> f64 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

fn is_bidi_or_zwsp(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{061C}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}'
    )
}

fn validate_signal_text(field: &str, value: &str, allow_blank: bool) -> anyhow::Result<()> {
    if value.chars().any(|c| c == '\0' || c.is_control()) {
        anyhow::bail!("plasticity signal {field} must not contain NUL or control characters");
    }
    if value.contains('|') {
        anyhow::bail!("plasticity signal {field} must not contain '|' delimiter");
    }
    if value.len() > MAX_SIGNAL_FIELD_BYTES {
        anyhow::bail!(
            "plasticity signal {field} exceeds maximum length of {MAX_SIGNAL_FIELD_BYTES} bytes (got {})",
            value.len()
        );
    }
    if !allow_blank && value.trim().is_empty() {
        anyhow::bail!("plasticity signal {field} must not be empty");
    }
    Ok(())
}

fn default_true() -> bool {
    true
}

fn default_ltp_rate() -> f64 {
    0.28
}

fn default_ltd_rate() -> f64 {
    0.32
}

fn default_min_weight() -> f64 {
    MIN_SYNAPTIC_MULTIPLIER
}

fn default_max_weight() -> f64 {
    MAX_SYNAPTIC_MULTIPLIER
}

fn default_decay_half_life_days() -> f64 {
    45.0
}

fn default_max_edges() -> usize {
    MAX_SYNAPTIC_EDGES
}

fn default_store_version() -> u32 {
    SYNAPTIC_WEIGHT_STORE_VERSION
}

fn default_namespace() -> String {
    "default".to_string()
}

/// Direction of a Hebbian synaptic plasticity event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlasticityDirection {
    /// Long-Term Potentiation: strengthens an edge traversed to helpful/verified evidence.
    Ltp,
    /// Long-Term Depression: weakens an edge leading to misleading, stale, or contradicted hits.
    Ltd,
}

impl PlasticityDirection {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ltp => "ltp",
            Self::Ltd => "ltd",
        }
    }
}

/// Tunable hyperparameters for bounded Hebbian LTP/LTD & Ebbinghaus homeostatic decay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlasticityConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Learning rate for Long-Term Potentiation (0.01..=0.80).
    #[serde(default = "default_ltp_rate")]
    pub ltp_rate: f64,
    /// Learning rate for Long-Term Depression (0.01..=0.80).
    #[serde(default = "default_ltd_rate")]
    pub ltd_rate: f64,
    /// Lower clamp for edge multipliers (`>= 0.25`, `< 1.0`).
    #[serde(default = "default_min_weight")]
    pub min_weight: f64,
    /// Upper clamp for edge multipliers (`> 1.0`, `<= 2.20`).
    #[serde(default = "default_max_weight")]
    pub max_weight: f64,
    /// Ebbinghaus half-life (in days) for homeostatic decay back toward 1.0.
    #[serde(default = "default_decay_half_life_days")]
    pub decay_half_life_days: f64,
    /// Maximum synaptic edges retained in the store (evicts edges closest to 1.0).
    #[serde(default = "default_max_edges")]
    pub max_edges: usize,
}

impl Default for PlasticityConfig {
    fn default() -> Self {
        Self {
            enabled: default_true(),
            ltp_rate: default_ltp_rate(),
            ltd_rate: default_ltd_rate(),
            min_weight: default_min_weight(),
            max_weight: default_max_weight(),
            decay_half_life_days: default_decay_half_life_days(),
            max_edges: default_max_edges(),
        }
    }
}

impl PlasticityConfig {
    /// Clamps hyperparameters to safe bounds, replacing non-finite values with defaults.
    pub fn sanitized(&self) -> Self {
        let max_edges = if self.max_edges == 0 {
            MAX_SYNAPTIC_EDGES
        } else {
            self.max_edges.min(MAX_SYNAPTIC_EDGES)
        };
        Self {
            enabled: self.enabled,
            ltp_rate: clamp_finite(self.ltp_rate, 0.01, 0.80, default_ltp_rate()),
            ltd_rate: clamp_finite(self.ltd_rate, 0.01, 0.80, default_ltd_rate()),
            min_weight: clamp_finite(
                self.min_weight,
                MIN_SYNAPTIC_MULTIPLIER,
                0.95,
                MIN_SYNAPTIC_MULTIPLIER,
            ),
            max_weight: clamp_finite(
                self.max_weight,
                1.05,
                MAX_SYNAPTIC_MULTIPLIER,
                MAX_SYNAPTIC_MULTIPLIER,
            ),
            decay_half_life_days: clamp_finite(
                self.decay_half_life_days,
                1.0,
                3650.0,
                default_decay_half_life_days(),
            ),
            max_edges,
        }
    }
}

/// A single directed or undirected Hebbian update signal targeting a dual-graph edge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlasticitySignal {
    pub src_id: String,
    pub dst_id: String,
    pub direction: PlasticityDirection,
    /// Signal magnitude in `(0.0, 1.0]`.
    pub strength: f64,
    #[serde(default = "default_namespace")]
    pub namespace: String,
    /// Source category (`"positive_signal"`, `"wrong_citation"`, `"user_correction"`,
    /// `"low_confidence_miss"`, `"verifier_supported"`, `"verifier_contradicted"`, etc.).
    pub reason: String,
}

impl PlasticitySignal {
    /// Validates and normalizes a Hebbian plasticity signal.
    pub fn sanitized(&self) -> anyhow::Result<Self> {
        validate_signal_text("src_id", &self.src_id, false)?;
        validate_signal_text("dst_id", &self.dst_id, false)?;
        validate_signal_text("namespace", &self.namespace, true)?;
        validate_signal_text("reason", &self.reason, true)?;

        if self.namespace.contains('/')
            || self.namespace.contains('\\')
            || self.namespace.contains("..")
        {
            anyhow::bail!(
                "plasticity signal namespace must not contain path separators or traversal sequences"
            );
        }
        if self.namespace.chars().any(is_bidi_or_zwsp) {
            anyhow::bail!(
                "plasticity signal namespace must not contain BiDi or zero-width characters"
            );
        }

        let src_id = self.src_id.trim();
        let dst_id = self.dst_id.trim();
        if src_id == dst_id {
            anyhow::bail!("plasticity signal must not be a self-loop (src_id == dst_id == '{src_id}')");
        }

        if !self.strength.is_finite() || self.strength <= 0.0 {
            anyhow::bail!(
                "plasticity signal strength must be finite and > 0.0 (got {})",
                self.strength
            );
        }
        let strength = self.strength.min(1.0);

        let reason_trimmed = self.reason.trim();
        let reason = if reason_trimmed.is_empty() {
            "manual".to_string()
        } else {
            reason_trimmed.to_string()
        };

        Ok(Self {
            src_id: src_id.to_string(),
            dst_id: dst_id.to_string(),
            direction: self.direction,
            strength,
            namespace: normalize_plasticity_namespace(&self.namespace),
            reason,
        })
    }
}

/// Persisted learned synaptic multiplier for a canonical `(node_a, node_b)` pair in a namespace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynapticEdgeRecord {
    /// Canonical key `"<namespace>|<min_id>|<max_id>"`.
    pub edge_key: String,
    pub node_a: String,
    pub node_b: String,
    pub namespace: String,
    /// Learned multiplier in `[MIN_SYNAPTIC_MULTIPLIER, MAX_SYNAPTIC_MULTIPLIER]`, rounded to 6 decimals.
    pub multiplier: f64,
    pub ltp_count: u64,
    pub ltd_count: u64,
    pub last_updated: String,
    #[serde(default)]
    pub last_reason: String,
}

/// Persisted synaptic weight store saved atomically to `<store>/graph/synaptic_weights.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynapticWeightStore {
    #[serde(default = "default_store_version")]
    pub version: u32,
    pub updated_at: String,
    #[serde(default)]
    pub total_ltp_events: u64,
    #[serde(default)]
    pub total_ltd_events: u64,
    #[serde(default)]
    pub total_decay_runs: u64,
    /// Deterministic `BTreeMap` keyed by `SynapticEdgeRecord::edge_key`.
    #[serde(default)]
    pub edges: BTreeMap<String, SynapticEdgeRecord>,
}

impl Default for SynapticWeightStore {
    fn default() -> Self {
        Self {
            version: SYNAPTIC_WEIGHT_STORE_VERSION,
            updated_at: String::new(),
            total_ltp_events: 0,
            total_ltd_events: 0,
            total_decay_runs: 0,
            edges: BTreeMap::new(),
        }
    }
}

/// Summary of one plasticity training or homeostatic decay update pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct PlasticityUpdateSummary {
    pub signals_applied: usize,
    pub ltp_updates: usize,
    pub ltd_updates: usize,
    pub edges_decayed: usize,
    pub edges_pruned: usize,
    pub total_tracked_edges: usize,
    pub persisted: bool,
    pub trace_en: String,
    pub trace_th: String,
}

/// Scoped read-only statistics for the Hebbian Synaptic Plasticity store.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SynapticPlasticityStats {
    pub version: u32,
    pub updated_at: String,
    pub total_tracked_edges: usize,
    pub potentiated_edges: usize,
    pub depressed_edges: usize,
    pub neutral_edges: usize,
    pub mean_multiplier: f64,
    pub max_multiplier: f64,
    pub min_multiplier: f64,
    pub total_ltp_events: u64,
    pub total_ltd_events: u64,
    pub total_decay_runs: u64,
    #[serde(default)]
    pub top_potentiated: Vec<SynapticEdgeRecord>,
    #[serde(default)]
    pub top_depressed: Vec<SynapticEdgeRecord>,
    pub trace_en: String,
    pub trace_th: String,
}

/// Request payload for `POST /api/graph/hippo/plasticity/train` & CLI `graph plasticity --action train`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct PlasticityTrainRequest {
    #[serde(default)]
    pub namespace: Option<String>,
    /// When true, applies Ebbinghaus homeostatic decay only without re-reading feedback.
    #[serde(default)]
    pub decay_only: bool,
    /// Optional explicit manual signals in addition to `retrieval_feedback.jsonl`.
    #[serde(default)]
    pub signals: Vec<PlasticitySignal>,
    /// Optional override config; defaults to `PlasticityConfig::default()`.
    #[serde(default)]
    pub config: Option<PlasticityConfig>,
}

impl PlasticityTrainRequest {
    /// Validates and normalizes a plasticity training request.
    pub fn sanitized(&self) -> anyhow::Result<Self> {
        let namespace = match self.namespace.as_deref() {
            Some(raw) => {
                if raw.chars().any(|c| c == '\0' || c.is_control()) {
                    anyhow::bail!(
                        "plasticity train request namespace must not contain NUL or control characters"
                    );
                }
                if raw.contains('|') {
                    anyhow::bail!(
                        "plasticity train request namespace must not contain '|' delimiter"
                    );
                }
                if raw.chars().any(is_bidi_or_zwsp) {
                    anyhow::bail!(
                        "plasticity train request namespace must not contain BiDi or zero-width characters"
                    );
                }
                let char_count = raw.chars().count();
                if char_count > MAX_REQUEST_NAMESPACE_CHARS {
                    anyhow::bail!(
                        "plasticity train request namespace exceeds maximum length of {MAX_REQUEST_NAMESPACE_CHARS} chars (got {char_count})"
                    );
                }
                if raw.contains('/') || raw.contains('\\') || raw.contains("..") {
                    anyhow::bail!(
                        "plasticity train request namespace must not contain path separators or traversal sequences"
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

        if self.signals.len() > MAX_TRAIN_SIGNALS {
            anyhow::bail!(
                "plasticity train request exceeds maximum of {MAX_TRAIN_SIGNALS} signals (got {})",
                self.signals.len()
            );
        }

        let signals = self
            .signals
            .iter()
            .map(PlasticitySignal::sanitized)
            .collect::<anyhow::Result<Vec<_>>>()?;

        let config = self.config.as_ref().map(PlasticityConfig::sanitized);

        Ok(Self {
            namespace,
            decay_only: self.decay_only,
            signals,
            config,
        })
    }
}

/// Canonicalizes a namespace string (trimmed lowercase, `"default"` fallback).
pub fn normalize_plasticity_namespace(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        "default".to_string()
    } else {
        trimmed
    }
}

/// Builds the canonical undirected synaptic edge key `"<ns>|<min_id>|<max_id>"`.
pub fn canonical_synaptic_edge_key(namespace: &str, a: &str, b: &str) -> (String, String, String) {
    let ns = normalize_plasticity_namespace(namespace);
    let a_trim = a.trim();
    let b_trim = b.trim();
    let (node_a, node_b) = if a_trim <= b_trim {
        (a_trim.to_string(), b_trim.to_string())
    } else {
        (b_trim.to_string(), a_trim.to_string())
    };
    let key = format!("{ns}|{node_a}|{node_b}");
    (key, node_a, node_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_signal() -> PlasticitySignal {
        PlasticitySignal {
            src_id: "phrase:alpha".to_string(),
            dst_id: "passage:doc1:0".to_string(),
            direction: PlasticityDirection::Ltp,
            strength: 0.75,
            namespace: "Research".to_string(),
            reason: "positive_signal".to_string(),
        }
    }

    #[test]
    fn config_sanitized_clamps_bounds_and_handles_non_finite() {
        let low = PlasticityConfig {
            enabled: false,
            ltp_rate: -1.0,
            ltd_rate: 0.0,
            min_weight: 0.01,
            max_weight: 1.0,
            decay_half_life_days: 0.2,
            max_edges: 0,
        }
        .sanitized();
        assert!(!low.enabled);
        assert!((low.ltp_rate - 0.01).abs() < f64::EPSILON);
        assert!((low.ltd_rate - 0.01).abs() < f64::EPSILON);
        assert!((low.min_weight - MIN_SYNAPTIC_MULTIPLIER).abs() < f64::EPSILON);
        assert!((low.max_weight - 1.05).abs() < f64::EPSILON);
        assert!((low.decay_half_life_days - 1.0).abs() < f64::EPSILON);
        assert_eq!(low.max_edges, MAX_SYNAPTIC_EDGES);

        let high = PlasticityConfig {
            enabled: true,
            ltp_rate: 5.0,
            ltd_rate: 0.99,
            min_weight: 0.99,
            max_weight: 9.0,
            decay_half_life_days: 99_999.0,
            max_edges: MAX_SYNAPTIC_EDGES + 500,
        }
        .sanitized();
        assert!(high.enabled);
        assert!((high.ltp_rate - 0.80).abs() < f64::EPSILON);
        assert!((high.ltd_rate - 0.80).abs() < f64::EPSILON);
        assert!((high.min_weight - 0.95).abs() < f64::EPSILON);
        assert!((high.max_weight - MAX_SYNAPTIC_MULTIPLIER).abs() < f64::EPSILON);
        assert!((high.decay_half_life_days - 3650.0).abs() < f64::EPSILON);
        assert_eq!(high.max_edges, MAX_SYNAPTIC_EDGES);

        for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let cfg = PlasticityConfig {
                enabled: true,
                ltp_rate: non_finite,
                ltd_rate: non_finite,
                min_weight: non_finite,
                max_weight: non_finite,
                decay_half_life_days: non_finite,
                max_edges: 250,
            }
            .sanitized();
            assert!((cfg.ltp_rate - 0.28).abs() < f64::EPSILON);
            assert!((cfg.ltd_rate - 0.32).abs() < f64::EPSILON);
            assert!((cfg.min_weight - MIN_SYNAPTIC_MULTIPLIER).abs() < f64::EPSILON);
            assert!((cfg.max_weight - MAX_SYNAPTIC_MULTIPLIER).abs() < f64::EPSILON);
            assert!((cfg.decay_half_life_days - 45.0).abs() < f64::EPSILON);
            assert_eq!(cfg.max_edges, 250);
        }
    }

    #[test]
    fn signal_sanitized_normalizes_and_clamps_valid_inputs() {
        let sig = PlasticitySignal {
            src_id: "  phrase:alpha  ".to_string(),
            dst_id: "  passage:doc1:0  ".to_string(),
            direction: PlasticityDirection::Ltd,
            strength: 2.5,
            namespace: "  WorkSpace  ".to_string(),
            reason: "   ".to_string(),
        }
        .sanitized()
        .expect("valid signal");
        assert_eq!(sig.src_id, "phrase:alpha");
        assert_eq!(sig.dst_id, "passage:doc1:0");
        assert_eq!(sig.direction, PlasticityDirection::Ltd);
        assert!((sig.strength - 1.0).abs() < f64::EPSILON);
        assert_eq!(sig.namespace, "workspace");
        assert_eq!(sig.reason, "manual");

        let blank_ns = PlasticitySignal {
            namespace: "   ".to_string(),
            reason: "  verifier_supported  ".to_string(),
            strength: 0.4,
            ..sample_signal()
        }
        .sanitized()
        .expect("blank namespace falls back to default");
        assert_eq!(blank_ns.namespace, "default");
        assert_eq!(blank_ns.reason, "verifier_supported");
        assert!((blank_ns.strength - 0.4).abs() < f64::EPSILON);

        let exact_256 = PlasticitySignal {
            src_id: "a".repeat(256),
            dst_id: "b".repeat(256),
            namespace: "n".repeat(256),
            reason: "r".repeat(256),
            ..sample_signal()
        };
        assert!(exact_256.sanitized().is_ok());
    }

    #[test]
    fn signal_sanitized_rejects_self_loops_control_chars_oversized_and_bad_strength() {
        // Empty / blank IDs
        for blank in ["", "   "] {
            let bad_src = PlasticitySignal {
                src_id: blank.to_string(),
                ..sample_signal()
            };
            assert!(bad_src.sanitized().is_err());

            let bad_dst = PlasticitySignal {
                dst_id: blank.to_string(),
                ..sample_signal()
            };
            assert!(bad_dst.sanitized().is_err());
        }

        // Self-loop (after trimming)
        let self_loop = PlasticitySignal {
            src_id: "  node:x ".to_string(),
            dst_id: "node:x".to_string(),
            ..sample_signal()
        };
        assert!(self_loop.sanitized().is_err());

        // NUL, control characters, and '|' delimiter across all string fields
        for bad in ["bad\0val", "bad\nval", "bad\x1bval", "bad\tval", "bad|val"] {
            assert!(PlasticitySignal {
                src_id: bad.to_string(),
                ..sample_signal()
            }
            .sanitized()
            .is_err());
            assert!(PlasticitySignal {
                dst_id: bad.to_string(),
                ..sample_signal()
            }
            .sanitized()
            .is_err());
            assert!(PlasticitySignal {
                namespace: bad.to_string(),
                ..sample_signal()
            }
            .sanitized()
            .is_err());
            assert!(PlasticitySignal {
                reason: bad.to_string(),
                ..sample_signal()
            }
            .sanitized()
            .is_err());
        }

        // Path separators, traversal sequences, BiDi, and zero-width characters in namespace
        for bad_ns in [
            "a/b",
            "a\\b",
            "../escape",
            "foo..bar",
            "work\u{202E}ns",
            "work\u{2066}ns\u{2069}",
            "work\u{200B}ns",
            "work\u{FEFF}ns",
        ] {
            assert!(PlasticitySignal {
                namespace: bad_ns.to_string(),
                ..sample_signal()
            }
            .sanitized()
            .is_err());
        }

        // Oversized (> 256 bytes)
        let too_long = "x".repeat(257);
        assert!(PlasticitySignal {
            src_id: too_long.clone(),
            ..sample_signal()
        }
        .sanitized()
        .is_err());
        assert!(PlasticitySignal {
            dst_id: too_long.clone(),
            ..sample_signal()
        }
        .sanitized()
        .is_err());
        assert!(PlasticitySignal {
            namespace: too_long.clone(),
            ..sample_signal()
        }
        .sanitized()
        .is_err());
        assert!(PlasticitySignal {
            reason: too_long,
            ..sample_signal()
        }
        .sanitized()
        .is_err());

        // Non-finite or <= 0.0 strength
        for bad_strength in [0.0, -0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let bad = PlasticitySignal {
                strength: bad_strength,
                ..sample_signal()
            };
            assert!(bad.sanitized().is_err());
        }
    }

    #[test]
    fn train_request_sanitized_validates_namespace_signals_and_config() {
        let req = PlasticityTrainRequest {
            namespace: Some("  eng-team  ".to_string()),
            decay_only: true,
            signals: vec![PlasticitySignal {
                strength: 4.0,
                reason: " ".to_string(),
                ..sample_signal()
            }],
            config: Some(PlasticityConfig {
                ltp_rate: f64::NAN,
                max_edges: 0,
                ..Default::default()
            }),
        }
        .sanitized()
        .expect("valid train request");
        assert_eq!(req.namespace.as_deref(), Some("eng-team"));
        assert!(req.decay_only);
        assert_eq!(req.signals.len(), 1);
        assert!((req.signals[0].strength - 1.0).abs() < f64::EPSILON);
        assert_eq!(req.signals[0].reason, "manual");
        let cfg = req.config.expect("sanitized config present");
        assert!((cfg.ltp_rate - 0.28).abs() < f64::EPSILON);
        assert_eq!(cfg.max_edges, MAX_SYNAPTIC_EDGES);

        for blank in ["", "   "] {
            let blank_req = PlasticityTrainRequest {
                namespace: Some(blank.to_string()),
                ..Default::default()
            }
            .sanitized()
            .expect("blank namespace maps to None");
            assert_eq!(blank_req.namespace, None);
        }

        let exact_128 = PlasticityTrainRequest {
            namespace: Some("n".repeat(128)),
            ..Default::default()
        };
        assert!(exact_128.sanitized().is_ok());

        for bad_ns in [
            "bad\0ns".to_string(),
            "bad\nns".to_string(),
            "bad\x1fns".to_string(),
            "a|b".to_string(),
            "bad\u{202E}ns".to_string(),
            "bad\u{200B}ns".to_string(),
            "a/b".to_string(),
            "a\\b".to_string(),
            "../escape".to_string(),
            "foo..bar".to_string(),
            "n".repeat(129),
        ] {
            let bad = PlasticityTrainRequest {
                namespace: Some(bad_ns),
                ..Default::default()
            };
            assert!(bad.sanitized().is_err());
        }

        let exact_256_signals = PlasticityTrainRequest {
            signals: vec![sample_signal(); 256],
            ..Default::default()
        };
        assert!(exact_256_signals.sanitized().is_ok());

        let too_many_signals = PlasticityTrainRequest {
            signals: vec![sample_signal(); 257],
            ..Default::default()
        };
        assert!(too_many_signals.sanitized().is_err());

        let bad_nested_signal = PlasticityTrainRequest {
            signals: vec![PlasticitySignal {
                src_id: "same".to_string(),
                dst_id: "same".to_string(),
                ..sample_signal()
            }],
            ..Default::default()
        };
        assert!(bad_nested_signal.sanitized().is_err());
    }

    #[test]
    fn canonical_edge_key_is_deterministic_and_symmetric() {
        let forward = canonical_synaptic_edge_key("  Work ", "  node:b ", " node:a ");
        let reverse = canonical_synaptic_edge_key("work", "node:a", "node:b");
        assert_eq!(forward, reverse);
        assert_eq!(forward.0, "work|node:a|node:b");
        assert_eq!(forward.1, "node:a");
        assert_eq!(forward.2, "node:b");

        let fallback = canonical_synaptic_edge_key("   ", "z", "a");
        assert_eq!(fallback.0, "default|a|z");
    }

    #[test]
    fn serde_roundtrips_and_defaults() {
        assert_eq!(PlasticityDirection::Ltp.as_str(), "ltp");
        assert_eq!(PlasticityDirection::Ltd.as_str(), "ltd");

        let default_cfg: PlasticityConfig =
            serde_json::from_str("{}").expect("deserialize default config");
        assert_eq!(default_cfg, PlasticityConfig::default());

        let cfg_json = serde_json::to_string(&default_cfg).expect("serialize config");
        let cfg_decoded: PlasticityConfig =
            serde_json::from_str(&cfg_json).expect("roundtrip config");
        assert_eq!(default_cfg, cfg_decoded);

        let sig_from_minimal: PlasticitySignal = serde_json::from_str(
            r#"{"src_id":"a","dst_id":"b","direction":"ltp","strength":0.5,"reason":"manual"}"#,
        )
        .expect("deserialize minimal signal");
        assert_eq!(sig_from_minimal.namespace, "default");
        let sig_json = serde_json::to_string(&sig_from_minimal).expect("serialize signal");
        let sig_decoded: PlasticitySignal =
            serde_json::from_str(&sig_json).expect("roundtrip signal");
        assert_eq!(sig_from_minimal, sig_decoded);

        let edge = SynapticEdgeRecord {
            edge_key: "default|a|b".to_string(),
            node_a: "a".to_string(),
            node_b: "b".to_string(),
            namespace: "default".to_string(),
            multiplier: 1.42,
            ltp_count: 3,
            ltd_count: 1,
            last_updated: "2026-12-27T00:00:00Z".to_string(),
            last_reason: "positive_signal".to_string(),
        };
        let mut edges = BTreeMap::new();
        edges.insert(edge.edge_key.clone(), edge.clone());
        let store = SynapticWeightStore {
            version: SYNAPTIC_WEIGHT_STORE_VERSION,
            updated_at: "2026-12-27T00:00:00Z".to_string(),
            total_ltp_events: 3,
            total_ltd_events: 1,
            total_decay_runs: 2,
            edges,
        };
        let store_json = serde_json::to_string(&store).expect("serialize store");
        let store_decoded: SynapticWeightStore =
            serde_json::from_str(&store_json).expect("roundtrip store");
        assert_eq!(store, store_decoded);

        let summary = PlasticityUpdateSummary {
            signals_applied: 2,
            ltp_updates: 1,
            ltd_updates: 1,
            edges_decayed: 4,
            edges_pruned: 0,
            total_tracked_edges: 1,
            persisted: true,
            trace_en: "applied 2 signals".to_string(),
            trace_th: "อัปเดต 2 สัญญาณ".to_string(),
        };
        let summary_json = serde_json::to_string(&summary).expect("serialize summary");
        let summary_decoded: PlasticityUpdateSummary =
            serde_json::from_str(&summary_json).expect("roundtrip summary");
        assert_eq!(summary, summary_decoded);

        let stats = SynapticPlasticityStats {
            version: SYNAPTIC_WEIGHT_STORE_VERSION,
            updated_at: "2026-12-27T00:00:00Z".to_string(),
            total_tracked_edges: 1,
            potentiated_edges: 1,
            depressed_edges: 0,
            neutral_edges: 0,
            mean_multiplier: 1.42,
            max_multiplier: 1.42,
            min_multiplier: 1.42,
            total_ltp_events: 3,
            total_ltd_events: 1,
            total_decay_runs: 2,
            top_potentiated: vec![edge],
            top_depressed: Vec::new(),
            trace_en: "1 tracked edge".to_string(),
            trace_th: "มี 1 เส้นเชื่อม".to_string(),
        };
        let stats_json = serde_json::to_string(&stats).expect("serialize stats");
        let stats_decoded: SynapticPlasticityStats =
            serde_json::from_str(&stats_json).expect("roundtrip stats");
        assert_eq!(stats, stats_decoded);

        let req = PlasticityTrainRequest {
            namespace: Some("research".to_string()),
            decay_only: false,
            signals: vec![sample_signal()],
            config: Some(PlasticityConfig::default()),
        };
        let req_json = serde_json::to_string(&req).expect("serialize request");
        let req_decoded: PlasticityTrainRequest =
            serde_json::from_str(&req_json).expect("roundtrip request");
        assert_eq!(req, req_decoded);
    }
}
