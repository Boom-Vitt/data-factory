//! Shared data types for PanyaForge's Neuro-Hippocampal Bipartite Dual-Graph
//! (HippoRAG v2/v3-grade Phrase + Passage + Triple + Synonymy Graph).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Schema version for `graph/hippo_dual_graph.json`.
pub const HIPPO_DUAL_GRAPH_VERSION: u32 = 1;

/// Maximum serialized file size when reading `hippo_dual_graph.json` (64 MiB).
pub const MAX_HIPPO_GRAPH_BYTES: u64 = 64 * 1024 * 1024;

/// Hard caps preventing memory/CPU blowups on adversarial corpora.
pub const MAX_HIPPO_PHRASES: usize = 32_768;
pub const MAX_HIPPO_PASSAGES: usize = 32_768;
pub const MAX_HIPPO_TRIPLES: usize = 65_536;
pub const MAX_HIPPO_SYNONYM_EDGES: usize = 131_072;
pub const MAX_HIPPO_CONTAINMENT_EDGES: usize = 262_144;
pub const MAX_SYNONYMS_PER_PHRASE: usize = 8;

/// Kind of node inside the bipartite dual-graph (and Phase 44 multi-resolution supernodes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HippoNodeKind {
    Phrase,
    Passage,
    CommunitySupernode,
}

/// Kind of weighted edge connecting nodes in the dual-graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HippoEdgeKind {
    /// Factual OpenIE / KG relation between two phrases (`s -[p]-> o`).
    Factual,
    /// Lexical, char-ngram, acronym, or bilingual EN<->TH synonymy edge (`phrase <-> phrase`).
    Synonymy,
    /// Bipartite containment linking a phrase to a passage mentioning it (`phrase <-> passage`).
    Containment,
    /// Causal / supersession / architectural lineage edge (`MIGRATED_TO`, `REPLACED_BY`, `DECIDED`).
    Causal,
    /// Hierarchical macro-summary link (`passage/phrase <-> community_supernode`, populated in Phase 44).
    SupernodeMember,
    /// Latent predicted bridge discovered via structural pattern completion (populated in Phase 44).
    LatentBridge,
}

/// Canonical phrase/entity node inside the bipartite dual-graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HippoPhraseNode {
    /// Deterministic ID (`phrase:<canonical>`).
    pub id: String,
    /// Primary human-readable surface form.
    pub surface: String,
    /// Normalized lowercase canonical form (UTF-8 / Thai safe).
    pub canonical: String,
    /// Distinct surface aliases mapped to this phrase node.
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Entity category label (e.g. `technology`, `concept`, `person`, `file`, `phrase`).
    #[serde(default)]
    pub entity_type: String,
    /// Number of passages containing this phrase (for IDF specificity).
    pub doc_freq: usize,
    /// IDF specificity weight: `ln((N + 1) / (df + 1)) + 1.0`.
    pub idf_weight: f64,
    /// Sorted unique namespaces where this phrase appears.
    #[serde(default)]
    pub namespaces: Vec<String>,
    /// Sorted unique passage IDs mentioning this phrase.
    #[serde(default)]
    pub passage_ids: Vec<String>,
    /// Total incident degree in the dual-graph (used for hub detection & pattern separation).
    #[serde(default)]
    pub degree: usize,
}

/// Passage node wrapping a `BrainChunk` inside the bipartite dual-graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HippoPassageNode {
    /// Deterministic ID (`passage:<chunk_id>`).
    pub id: String,
    /// Original `BrainChunk.id`.
    pub chunk_id: String,
    /// Original `BrainChunk.doc_id`.
    pub doc_id: String,
    /// Document title (redacted / safe).
    pub doc_title: String,
    /// Source path or URI if present.
    #[serde(default)]
    pub source_path: Option<String>,
    /// Normalized namespace (e.g. `default`, `work`, `research`).
    pub namespace: String,
    /// Compact preview / snippet for inspection (redacted).
    pub preview: String,
    /// Deduplicated normalized content tokens for fast lexical / recognition scoring.
    #[serde(default)]
    pub tokens: Vec<String>,
    /// Token count estimate.
    pub token_count: usize,
    /// ISO-8601 timestamp (chunk/doc creation or last update) for bi-temporal ordering.
    #[serde(default)]
    pub timestamp: Option<String>,
    /// Sorted unique phrase IDs linked to this passage.
    #[serde(default)]
    pub phrase_ids: Vec<String>,
    /// Whether this passage belongs to a superseded/obsolete document or belief.
    #[serde(default)]
    pub is_superseded: bool,
}

/// Extracted OpenIE / KG factual triple anchored to a passage node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HippoTriple {
    /// Deterministic ID (`triple:<16hex>`).
    pub id: String,
    /// Subject phrase node ID (`phrase:...`).
    pub subject_id: String,
    /// Human-readable subject surface form.
    pub subject: String,
    /// Canonical uppercase/snake predicate (e.g. `USES`, `MIGRATED_TO`, `DEPENDS_ON`).
    pub predicate: String,
    /// Object phrase node ID (`phrase:...`).
    pub object_id: String,
    /// Human-readable object surface form.
    pub object: String,
    /// Anchoring passage node ID (`passage:<chunk_id>`).
    pub passage_id: String,
    /// Original chunk ID.
    pub chunk_id: String,
    /// Original doc ID.
    pub doc_id: String,
    /// Normalized namespace.
    pub namespace: String,
    /// Confidence score in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Relation family (`runtime_stack`, `causal`, `ownership`, `dependency`, `factual`, etc.).
    #[serde(default)]
    pub relation_family: String,
    /// Bi-temporal fact status (`active`, `superseded`, `disputed`).
    #[serde(default = "default_fact_status")]
    pub temporal_status: String,
    /// Optional ISO-8601 valid_from timestamp.
    #[serde(default)]
    pub valid_from: Option<String>,
    /// Optional ISO-8601 valid_until timestamp.
    #[serde(default)]
    pub valid_until: Option<String>,
}

fn default_fact_status() -> String {
    "active".to_string()
}

/// Synonymy link connecting two phrase nodes (`phrase_a <-> phrase_b`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HippoSynonymEdge {
    pub phrase_a: String,
    pub phrase_b: String,
    /// Similarity score in `(0.0, 1.0]`.
    pub similarity: f64,
    /// How this synonym edge was discovered (`lexicon_bilingual`, `acronym`, `char_ngram`, `token_overlap`).
    pub reason: String,
}

/// Bipartite containment link connecting a phrase node and a passage node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HippoContainmentEdge {
    pub phrase_id: String,
    pub passage_id: String,
    /// Weighted containment strength (TF-IDF + title/heading boost).
    pub weight: f64,
    /// Raw mention count inside the passage.
    pub mentions: usize,
    /// True if the phrase appears in the document/section title.
    pub in_title: bool,
}

/// Single weighted neighbor entry inside deterministic adjacency lists.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HippoAdjEntry {
    pub target_id: String,
    pub target_kind: HippoNodeKind,
    pub edge_kind: HippoEdgeKind,
    pub weight: f64,
    /// Optional relation family or predicate tag for relation-typed conductance (Phase 43).
    #[serde(default)]
    pub relation: String,
    /// True if edge derives from a superseded belief/triple.
    #[serde(default)]
    pub is_superseded: bool,
}

/// Deterministic bipartite adjacency index built from phrases, passages, triples, synonymy, and containment.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HippoAdjacency {
    /// Deterministic sorted map from node ID -> sorted outgoing weighted edges.
    pub neighbors: BTreeMap<String, Vec<HippoAdjEntry>>,
    /// Total outgoing weight per node ID (for fast PPR transition normalization).
    pub out_weight_sum: BTreeMap<String, f64>,
    /// Node kind lookup table.
    pub node_kinds: BTreeMap<String, HippoNodeKind>,
}

/// Summary diagnostics for the dual-graph (safe to expose in CLI/HTTP/MCP/UI).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HippoDualGraphStats {
    pub version: u32,
    pub built_at: String,
    pub phrase_count: usize,
    pub passage_count: usize,
    pub triple_count: usize,
    pub synonym_edge_count: usize,
    pub containment_edge_count: usize,
    pub total_directed_edges: usize,
    pub avg_node_degree: f64,
    pub max_hub_degree: usize,
    pub max_hub_phrase: Option<String>,
    pub namespaces: Vec<String>,
    pub elapsed_ms: u64,
}

/// Complete serializable Bipartite Phrase + Passage + Triple + Synonymy Dual-Graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HippoDualGraph {
    pub version: u32,
    pub built_at: String,
    pub phrases: Vec<HippoPhraseNode>,
    pub passages: Vec<HippoPassageNode>,
    pub triples: Vec<HippoTriple>,
    pub synonym_edges: Vec<HippoSynonymEdge>,
    pub containment_edges: Vec<HippoContainmentEdge>,
    #[serde(default)]
    pub adjacency: HippoAdjacency,
    pub stats: HippoDualGraphStats,
}

impl Default for HippoDualGraph {
    fn default() -> Self {
        Self {
            version: HIPPO_DUAL_GRAPH_VERSION,
            built_at: String::new(),
            phrases: Vec::new(),
            passages: Vec::new(),
            triples: Vec::new(),
            synonym_edges: Vec::new(),
            containment_edges: Vec::new(),
            adjacency: HippoAdjacency::default(),
            stats: HippoDualGraphStats {
                version: HIPPO_DUAL_GRAPH_VERSION,
                ..HippoDualGraphStats::default()
            },
        }
    }
}

/// Report returned by incremental `O(Δ)` dual-graph patching.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HippoPatchReport {
    pub changed_doc_ids: Vec<String>,
    pub deleted_doc_ids: Vec<String>,
    pub passages_removed: usize,
    pub passages_added: usize,
    pub triples_removed: usize,
    pub triples_added: usize,
    pub phrases_after: usize,
    pub synonym_edges_after: usize,
    pub elapsed_ms: u64,
}
