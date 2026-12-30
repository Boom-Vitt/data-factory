//! MCP Resources (`resources/list`, `resources/templates/list`, `resources/read`)
//! exposing PanyaForge Second Brain, Hybrid RAG, Knowledge Graph & GraphRAG state
//! through `panyaforge://` URIs.

use crate::brain;
use crate::brain::start::BrainStartRequest;
use crate::brain::tokens::AuthContext;
use crate::brain::types::{GraphClaim, GraphCommunity, GraphEntity};
use crate::bridge;
use crate::config::StorePaths;
use crate::corpus;
use crate::graphrag::{self, graph};
use crate::profile;
use crate::rag;
use crate::redact;
use serde::Serialize;
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::{BTreeSet, HashSet};

const URI_SCHEME: &str = "panyaforge://";
const MIME_JSON: &str = "application/json";
const MIME_TEXT: &str = "text/plain";
const MIME_MARKDOWN: &str = "text/markdown";

const MAX_URI_BYTES: usize = 2048;
const MAX_NESTED_PERCENT_CHECK_ROUNDS: usize = 4;
const MAX_RESOURCE_TEXT_BYTES: usize = 256 * 1024;
const MAX_MEMORIES_PER_RESOURCE: usize = 200;
const MAX_DRAFTS_PER_RESOURCE: usize = 200;
const MAX_CONFLICTS_PER_RESOURCE: usize = 100;
const MAX_NAMESPACES_PER_RESOURCE: usize = 200;
const MAX_ENTITY_EDGES: usize = 150;
const MAX_ENTITY_CLAIMS: usize = 100;
const MAX_COMMUNITY_ENTITY_IDS: usize = 500;
const MAX_DOCUMENT_CONTENT_BYTES: usize = 200 * 1024;
const TEXT_TRUNCATION_NOTICE: &str = "\n\n[Truncated to stay within MCP resource size limit]\n";
const ADMIN_ONLY_FORBIDDEN_MSG: &str = "forbidden: resource requires master or local access";

const RECENT_TIMELINE_LIMIT: usize = 30;
const SUMMARY_TOP_ENTITIES: usize = 25;
const SUMMARY_TOP_COMMUNITIES: usize = 20;
const MERMAID_MAX_NODES: usize = 60;
const BRIDGE_ENTITIES_LIMIT: usize = 20;
const MEMORY_CONFLICTS_THRESHOLD: f64 = 0.55;
const SIMILAR_CHUNKS_TOP_K: usize = 8;
const SIMILAR_CHUNKS_MIN_SIMILARITY: f64 = 0.05;
const ENTITY_SEED_LIMIT: usize = 5;
const ENTITY_MAX_HOPS: usize = 2;
const ENTITY_MAX_NODES: usize = 30;
const BLACKBOARD_RESOURCE_LIMIT: usize = 100;
const DECISIONS_RESOURCE_LIMIT: usize = 100;
const FLYWHEEL_LEDGER_RESOURCE_LIMIT: usize = 50;
const FLYWHEEL_FEEDBACK_RESOURCE_LIMIT: usize = 200;
const CODE_HOTSPOTS_LIMIT: usize = 15;
const WORKFLOWS_MIN_OCCURRENCES: usize = 2;
const WORKFLOWS_MAX_RESULTS: usize = 20;
const KNOWLEDGE_GAPS_MAX_RESULTS: usize = 20;
const HIPPO_STATS_TOP_HUBS_LIMIT: usize = 10;

/// Returns the MCP `resources/list` response listing all static `panyaforge://` resources.
pub fn resources_list() -> Value {
    json!({
        "resources": [
            {
                "uri": "panyaforge://brain/overview",
                "name": "Second Brain Overview",
                "description": "Second Brain, RAG & GraphRAG live overview",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/profile",
                "name": "User Profile & Insights",
                "description": "User profile & skill/workflow insights",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/recent",
                "name": "Recent Second Brain Timeline",
                "description": "Latest 30 cross-AI memories & ingested documents timeline",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/graph/summary",
                "name": "Knowledge Graph Summary",
                "description": "Top Knowledge Graph hub entities & community reports",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/graph/mermaid",
                "name": "Knowledge Graph Mermaid Diagram",
                "description": "Mermaid diagram of Knowledge Graph top entities & relations",
                "mimeType": MIME_TEXT
            },
            {
                "uri": "panyaforge://brain/graph/health",
                "name": "Knowledge Graph Health Metrics",
                "description": "Knowledge Graph modularity, connected components, top hubs & bridges, and entity type breakdown",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/graph/bridges",
                "name": "Knowledge Graph Bridge Entities",
                "description": "Top 20 cross-community bridge entities connecting distinct Knowledge Graph communities",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/graph/hippo-stats",
                "name": "Hippo Dual-Graph Statistics",
                "description": "Scoped statistics of PanyaForge's Bipartite Phrase+Passage+Triple+Synonymy Dual-Graph (zero disk writes for ReadOnly guests).",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/graph/predicted-links",
                "name": "Predicted Latent Links (CA3 Pattern Completion)",
                "description": "Top predicted unwritten associations (Adamic-Adar + Resource Allocation) and community supernodes in the scoped dual-graph (zero disk writes for ReadOnly guests).",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/graph/plasticity",
                "name": "Hebbian Synaptic Plasticity Stats",
                "description": "Scoped Hebbian LTP/LTD synaptic edge weight statistics, Ebbinghaus decay counters, and top potentiated/depressed dual-graph edges (zero disk writes for ReadOnly guests).",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/rag/prospective-readiness",
                "name": "Prospective Prefetch & Wave-2 Readiness",
                "description": "Scoped readiness summary for Prospective Prefetch and Wave-2 dual-graph, Hebbian plasticity, and code-impact accelerators (zero disk writes for ReadOnly guests).",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/memories",
                "name": "Active Explicit Memories",
                "description": "All active explicit memories across namespaces",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/memories/markdown",
                "name": "Memory Vault Markdown Export",
                "description": "Full Second Brain active memory vault rendered as clean YAML-frontmatter Markdown",
                "mimeType": MIME_MARKDOWN
            },
            {
                "uri": "panyaforge://brain/memory-stats",
                "name": "Memory Vault Statistics",
                "description": "Per-namespace active, pinned, superseded, and expired memory counts with breakdown by kind",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/conflicts",
                "name": "Memory Vault Conflicts",
                "description": "Near-duplicate and potentially contradictory active memories detected across namespaces",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/readiness",
                "name": "Second Brain Training & MCP Readiness",
                "description": "Second Brain & MCP readiness across rag_sft, graph_sft, embedding_triplets, memory_sft, and mcp_hub",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/start",
                "name": "Session-Start Brain Briefing",
                "description": "Current session-start briefing (standing rules, top lesson, recent bug fixes, quote drift status)",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/drafts",
                "name": "Pending Learning Drafts",
                "description": "Pending brain learn rules and lessons drafts awaiting user review (admin/local only)",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/blackboard",
                "name": "Multi-Agent Working Memory Blackboard",
                "description": "Active shared working-memory entries (findings, task claims, warnings, questions) posted by connected AI agents, automatically scoped for guest tokens.",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/contradictions",
                "name": "Bi-Temporal Graph Contradictions & Superseded Beliefs",
                "description": "Bi-temporal knowledge graph contradictions, invalidated facts, and superseded beliefs, automatically scoped for guest tokens",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/skills",
                "name": "Mined Procedural Engineering Playbooks & Skills",
                "description": "Procedural engineering playbooks and reusable skills mined from Second Brain memories, automatically scoped for guest tokens",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/raptor/summary",
                "name": "Hierarchical RAPTOR Multi-Resolution Summary Pyramid",
                "description": "Scoped Level-1 document summaries and Level-2 namespace cluster executive summaries of the Second Brain corpus.",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/decisions",
                "name": "Causal Decision-Lineage Timeline (ADRs)",
                "description": "Chronological architectural decision records with rationales, rejected alternatives, triggering problems, and active/superseded status, strictly scoped for guest tokens.",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/flywheel/ledger",
                "name": "Self-Improving Flywheel Ledger",
                "description": "Closed-loop retrieval feedback counts and A/B flywheel improvement ledger (scoped fail-closed).",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/benchmark/latest",
                "name": "Beyond-Paper 8-Architecture Benchmark Report",
                "description": "Latest reproducible 8-Architecture × 7-Category Benchmark Arena comparing BM25, Dense Vector, Naive Hybrid RRF, GraphRAG, HippoRAG v1, HippoRAG v2 ICML'25, Predicted HippoRAG v3, and PanyaForge v5 Full-Stack.",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/budget/profiles",
                "name": "Adaptive Context Budget Profiles",
                "description": "Context window strata weight profiles (balanced, coding, research, compact) across 4K, 8K, 32K, and 128K token budgets.",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/code/hotspots",
                "name": "Code Coupling Hotspots & Circular Dependencies",
                "description": "Top-15 repository coupling hotspots ranked by fan-in/fan-out/routes and Tarjan circular dependency cycles.",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/guardrails/rules",
                "name": "Active Groundedness & Standing-Rule Guardrails",
                "description": "Active scoped standing rules, migration constraints, and deterministic citation-verification thresholds used by panyaforge_verify_answer.",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/workflows",
                "name": "Mined Recurring Workflows & Error-Fix Patterns",
                "description": "Recurring multi-session agent workflows, repeated tool chains, and deterministic error-to-fix patterns mined across Second Brain memories and sessions (scoped fail-closed).",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://brain/gaps",
                "name": "Cross-Session Knowledge Gaps & Missing Docs",
                "description": "Cross-session knowledge gaps, recurring unresolved questions, and under-documented topics detected across Second Brain memories, documents, and sessions (scoped fail-closed).",
                "mimeType": MIME_JSON
            },
            {
                "uri": "panyaforge://corpus/catalog",
                "name": "Local Zero-Taint Corpus Catalog",
                "description": "Summary of the local 500k+ zero-taint catalog/ corpus and pipeline tools",
                "mimeType": MIME_JSON
            }
        ]
    })
}

/// Returns the MCP `resources/templates/list` response listing dynamic `panyaforge://` URI templates.
pub fn resource_templates_list() -> Value {
    json!({
        "resourceTemplates": [
            {
                "uriTemplate": "panyaforge://brain/memories/{namespace}",
                "name": "Memories by Namespace",
                "description": "Explicit memories in a specific namespace",
                "mimeType": MIME_JSON
            },
            {
                "uriTemplate": "panyaforge://brain/entity/{key}",
                "name": "Knowledge Graph Entity",
                "description": "Entity neighborhood, edges, and linked claims",
                "mimeType": MIME_JSON
            },
            {
                "uriTemplate": "panyaforge://brain/document/{id}",
                "name": "Second Brain Document",
                "description": "Full Second Brain document by ID",
                "mimeType": MIME_JSON
            },
            {
                "uriTemplate": "panyaforge://brain/community/{id}",
                "name": "Knowledge Graph Community Report",
                "description": "Specific Knowledge Graph community report by numeric ID",
                "mimeType": MIME_JSON
            },
            {
                "uriTemplate": "panyaforge://brain/similar/{chunk_id}",
                "name": "Semantically Similar Chunks",
                "description": "Semantic backlinks (top 8 similar Second Brain chunks) for a chunk ID",
                "mimeType": MIME_JSON
            }
        ]
    })
}

/// Resolves and reads a `panyaforge://` MCP resource URI under unrestricted local access,
/// returning the standard MCP `{"contents": [{"uri", "mimeType", "text"}]}` payload.
pub fn read_resource(paths: &StorePaths, uri: &str) -> std::result::Result<Value, String> {
    read_resource_scoped(paths, uri, &AuthContext::LocalOpen)
}

/// Resolves and reads a `panyaforge://` MCP resource URI with auth-aware
/// authorization and fail-closed namespace scope narrowing for guest tokens.
pub fn read_resource_scoped(
    paths: &StorePaths,
    uri: &str,
    auth: &crate::brain::tokens::AuthContext,
) -> std::result::Result<Value, String> {
    read_resource_inner(paths, uri, auth).map_err(|e| {
        let clean = strip_stealth_chars(&e);
        redact::redact(&clean)
    })
}

fn require_admin(auth: &AuthContext) -> std::result::Result<(), String> {
    match auth {
        AuthContext::LocalOpen | AuthContext::Master => Ok(()),
        AuthContext::Guest { .. } => Err(ADMIN_ONLY_FORBIDDEN_MSG.to_string()),
    }
}

fn read_resource_inner(
    paths: &StorePaths,
    uri: &str,
    auth: &AuthContext,
) -> std::result::Result<Value, String> {
    if uri.is_empty() {
        return Err("resource URI must not be empty".to_string());
    }
    if uri.len() > MAX_URI_BYTES {
        return Err(format!(
            "resource URI exceeds maximum allowed length of {MAX_URI_BYTES} bytes"
        ));
    }
    if uri.chars().any(is_disallowed_uri_control) {
        return Err("resource URI must not contain control characters".to_string());
    }
    if uri.contains('\\') {
        return Err("resource URI must not contain backslashes".to_string());
    }

    let Some(path) = uri.strip_prefix(URI_SCHEME) else {
        return Err(format!(
            "unsupported resource URI scheme (expected {URI_SCHEME}): {uri}"
        ));
    };
    if path.is_empty() {
        return Err(format!("missing resource path in URI: {uri}"));
    }
    validate_path_segments(path)?;

    let validated_scopes = crate::brain::tokens::narrow_scopes(None, auth.allowed_scopes())
        .map_err(|e| format!("failed to validate resource scopes: {e}"))?;
    let allowed_scopes = validated_scopes.as_deref();

    match path {
        "brain/overview" => return read_overview(paths, uri, allowed_scopes),
        "brain/start" => return read_brain_start(paths, uri, allowed_scopes),
        "brain/drafts" => {
            require_admin(auth)?;
            return read_drafts(paths, uri);
        }
        "brain/blackboard" => return read_blackboard(paths, uri, allowed_scopes),
        "brain/contradictions" => return read_contradictions(paths, uri, allowed_scopes),
        "brain/skills" => return read_skills(paths, uri, allowed_scopes),
        "brain/raptor/summary" => return read_raptor_summary(paths, uri, allowed_scopes),
        "brain/decisions" => return read_decisions(paths, uri, allowed_scopes),
        "brain/flywheel/ledger" => return read_flywheel_ledger(paths, uri, allowed_scopes),
        "brain/benchmark/latest" => return read_benchmark_latest(paths, uri, allowed_scopes),
        "brain/budget/profiles" => return read_budget_profiles(uri, allowed_scopes),
        "brain/code/hotspots" => return read_code_hotspots(paths, uri, allowed_scopes),
        "brain/guardrails/rules" => return read_guardrail_rules(paths, uri, allowed_scopes),
        "brain/workflows" => return read_brain_workflows(paths, uri, allowed_scopes),
        "brain/gaps" => return read_brain_gaps(paths, uri, allowed_scopes),
        "corpus/catalog" => return read_corpus_catalog(uri),
        "brain/profile" => {
            require_admin(auth)?;
            return read_profile(paths, uri);
        }
        "brain/recent" => {
            require_admin(auth)?;
            return read_recent(paths, uri);
        }
        "brain/graph/summary" => {
            require_admin(auth)?;
            return read_graph_summary(paths, uri);
        }
        "brain/graph/mermaid" => return read_graph_mermaid(paths, uri, allowed_scopes),
        "brain/graph/health" => {
            require_admin(auth)?;
            return read_graph_health(paths, uri);
        }
        "brain/graph/bridges" => {
            require_admin(auth)?;
            return read_graph_bridges(paths, uri);
        }
        "brain/graph/hippo-stats" => return read_graph_hippo_stats(paths, uri, allowed_scopes),
        "brain/graph/predicted-links" => {
            return read_graph_predicted_links(paths, uri, allowed_scopes);
        }
        "brain/graph/plasticity" => {
            return read_graph_plasticity(paths, uri, allowed_scopes);
        }
        "brain/rag/prospective-readiness" => {
            return read_rag_prospective_readiness(paths, uri, allowed_scopes);
        }
        "brain/memories" => return read_all_memories(paths, uri, allowed_scopes),
        "brain/memories/markdown" => return read_memories_markdown(paths, uri, allowed_scopes),
        "brain/memory-stats" => {
            require_admin(auth)?;
            return read_memory_stats(paths, uri);
        }
        "brain/conflicts" => {
            require_admin(auth)?;
            return read_memory_conflicts(paths, uri);
        }
        "brain/readiness" => {
            require_admin(auth)?;
            return read_readiness(paths, uri);
        }
        _ => {}
    }

    if let Some(raw_ns) = path.strip_prefix("brain/memories/") {
        let namespace = decode_strict_segment(raw_ns, "namespace", false)?;
        if !auth.can_access_scope(&namespace) {
            return Err(format!(
                "forbidden: namespace '{namespace}' is outside token scopes"
            ));
        }
        return read_memories_namespace(paths, uri, &namespace);
    }
    if let Some(raw_key) = path.strip_prefix("brain/entity/") {
        let key = decode_strict_segment(raw_key, "entity key", true)?;
        return read_entity(paths, uri, &key, allowed_scopes);
    }
    if let Some(raw_id) = path.strip_prefix("brain/document/") {
        let id = decode_strict_segment(raw_id, "document id", false)?;
        return read_document(paths, uri, &id, auth);
    }
    if let Some(raw_id) = path.strip_prefix("brain/community/") {
        let id_str = decode_strict_segment(raw_id, "community id", false)?;
        let community_id = id_str
            .parse::<usize>()
            .map_err(|_| format!("invalid numeric community id: {id_str}"))?;
        return read_community(paths, uri, community_id, allowed_scopes);
    }
    if let Some(raw_chunk_id) = path.strip_prefix("brain/similar/") {
        let chunk_id = decode_strict_segment(raw_chunk_id, "chunk id", false)?;
        return read_similar_chunks(paths, uri, &chunk_id, allowed_scopes);
    }

    Err(format!("unknown resource URI: {uri}"))
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn is_bidi_control(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

fn is_stealth_redact_char(ch: char) -> bool {
    is_bidi_control(ch)
        || matches!(
            ch,
            '\u{200B}'..='\u{200D}' | '\u{2060}' | '\u{FEFF}' | '\u{00AD}'
        )
}

fn strip_stealth_chars(text: &str) -> Cow<'_, str> {
    if !text.chars().any(is_stealth_redact_char) {
        return Cow::Borrowed(text);
    }
    Cow::Owned(
        text.chars()
            .filter(|&ch| !is_stealth_redact_char(ch))
            .collect(),
    )
}

fn redact_json_value(value: &mut Value) {
    match value {
        Value::String(s) => {
            let clean = strip_stealth_chars(s);
            let stripped = matches!(clean, Cow::Owned(_));
            let (redacted, count) = redact::redact_secrets(&clean);
            if stripped || count > 0 {
                *s = redacted;
            }
        }
        Value::Array(items) => {
            for item in items {
                redact_json_value(item);
            }
        }
        Value::Object(map) => {
            let has_dirty_key = map.keys().any(|k| {
                let clean = strip_stealth_chars(k);
                matches!(clean, Cow::Owned(_)) || redact::redact_secrets(&clean).1 > 0
            });
            if has_dirty_key {
                let old = std::mem::take(map);
                for (k, mut v) in old {
                    redact_json_value(&mut v);
                    let clean_key = strip_stealth_chars(&k);
                    map.insert(redact::redact(&clean_key), v);
                }
            } else {
                for val in map.values_mut() {
                    redact_json_value(val);
                }
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

fn shrink_json_value(value: &mut Value, max_str_bytes: usize, max_array_items: usize) {
    match value {
        Value::String(s) => {
            if s.len() > max_str_bytes {
                let prefix = truncate_utf8_bytes(s, max_str_bytes.saturating_sub(3));
                *s = format!("{prefix}...");
            }
        }
        Value::Array(items) => {
            items.truncate(max_array_items);
            for item in items {
                shrink_json_value(item, max_str_bytes, max_array_items);
            }
        }
        Value::Object(map) => {
            for val in map.values_mut() {
                shrink_json_value(val, max_str_bytes, max_array_items);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

fn take_bounded_slice<T: Serialize>(
    items: &[T],
    max_items: usize,
    byte_budget: usize,
) -> (Vec<&T>, bool) {
    let mut selected = Vec::with_capacity(items.len().min(max_items));
    let mut used_bytes = 0usize;
    let mut truncated = items.len() > max_items;

    for item in items.iter().take(max_items) {
        let compact_len = serde_json::to_string(item).map_or(0, |s| s.len());
        let estimated = compact_len
            .saturating_add(compact_len / 3)
            .saturating_add(32);
        if !selected.is_empty() && used_bytes.saturating_add(estimated) > byte_budget {
            truncated = true;
            break;
        }
        used_bytes = used_bytes.saturating_add(estimated);
        selected.push(item);
    }

    (selected, truncated)
}

fn json_resource(uri: &str, mut payload: Value) -> std::result::Result<Value, String> {
    redact_json_value(&mut payload);
    let pretty = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("failed to serialize resource {uri}: {e}"))?;
    let text = if pretty.len() <= MAX_RESOURCE_TEXT_BYTES {
        pretty
    } else {
        let compact = serde_json::to_string(&payload)
            .map_err(|e| format!("failed to serialize resource {uri}: {e}"))?;
        if compact.len() <= MAX_RESOURCE_TEXT_BYTES {
            compact
        } else {
            let mut bounded_text: Option<String> = None;
            for (str_cap, arr_cap) in [(4096, 100), (1024, 25), (256, 10)] {
                shrink_json_value(&mut payload, str_cap, arr_cap);
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("truncated".to_string(), Value::Bool(true));
                }
                let candidate = serde_json::to_string(&payload)
                    .map_err(|e| format!("failed to serialize resource {uri}: {e}"))?;
                if candidate.len() <= MAX_RESOURCE_TEXT_BYTES {
                    bounded_text = Some(candidate);
                    break;
                }
            }
            if let Some(s) = bounded_text {
                s
            } else {
                serde_json::to_string(&json!({
                    "truncated": true,
                    "error": "resource payload exceeded maximum allowed size",
                    "max_bytes": MAX_RESOURCE_TEXT_BYTES
                }))
                .map_err(|e| format!("failed to serialize bounded fallback for {uri}: {e}"))?
            }
        }
    };

    Ok(json!({
        "contents": [
            {
                "uri": uri,
                "mimeType": MIME_JSON,
                "text": text
            }
        ]
    }))
}

fn text_resource(uri: &str, mime_type: &str, text: String) -> Value {
    let clean = strip_stealth_chars(&text);
    let redacted = redact::redact(&clean);
    let bounded = if redacted.len() > MAX_RESOURCE_TEXT_BYTES {
        let budget = MAX_RESOURCE_TEXT_BYTES.saturating_sub(TEXT_TRUNCATION_NOTICE.len());
        let slice = truncate_utf8_bytes(&redacted, budget);
        let cut = slice
            .rfind('\n')
            .filter(|&pos| pos > budget / 2)
            .unwrap_or(slice.len());
        format!("{}{TEXT_TRUNCATION_NOTICE}", &slice[..cut])
    } else {
        redacted
    };
    json!({
        "contents": [
            {
                "uri": uri,
                "mimeType": mime_type,
                "text": bounded
            }
        ]
    })
}

fn read_overview(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let overview = brain::brain_overview_scoped(paths, allowed_scopes)
        .map_err(|e| format!("failed to compute Second Brain overview: {e}"))?;
    let payload = serde_json::to_value(&overview)
        .map_err(|e| format!("failed to encode Second Brain overview: {e}"))?;
    json_resource(uri, payload)
}

fn read_brain_start(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let req = BrainStartRequest {
        allowed_scopes: allowed_scopes.map(<[String]>::to_vec),
        ..BrainStartRequest::default()
    };
    let briefing = brain::start::build_brain_start(paths, &req)
        .map_err(|e| format!("failed to build Second Brain session-start briefing: {e}"))?;
    let payload = serde_json::to_value(&briefing)
        .map_err(|e| format!("failed to encode Second Brain session-start briefing: {e}"))?;
    json_resource(uri, payload)
}

fn read_drafts(paths: &StorePaths, uri: &str) -> std::result::Result<Value, String> {
    let drafts = brain::learn::list_pending_drafts(paths, None)
        .map_err(|e| format!("failed to list pending learning drafts: {e}"))?;
    let total = drafts.len();
    let budget = MAX_RESOURCE_TEXT_BYTES.saturating_sub(16 * 1024);
    let (bounded_drafts, truncated) = take_bounded_slice(&drafts, MAX_DRAFTS_PER_RESOURCE, budget);
    let payload = json!({
        "count": bounded_drafts.len(),
        "total": total,
        "limit": MAX_DRAFTS_PER_RESOURCE,
        "truncated": truncated,
        "drafts": &bounded_drafts
    });
    json_resource(uri, payload)
}

fn read_blackboard(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let entries = brain::list_blackboard_scoped(
        paths,
        None,
        false,
        BLACKBOARD_RESOURCE_LIMIT,
        allowed_scopes,
    )
    .map_err(|e| format!("failed to list blackboard entries: {e}"))?;
    let count = entries.len();
    let payload = json!({
        "entries": entries,
        "count": count
    });
    json_resource(uri, payload)
}

fn read_contradictions(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let report = graphrag::graph_bitemporal_report(paths, allowed_scopes)
        .map_err(|e| format!("failed to compute bi-temporal graph contradictions report: {e}"))?;
    let payload = serde_json::to_value(&report)
        .map_err(|e| format!("failed to encode bi-temporal graph contradictions report: {e}"))?;
    json_resource(uri, payload)
}

fn read_skills(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let effective_scopes = crate::brain::tokens::narrow_scopes(None, allowed_scopes)
        .map_err(|e| format!("failed to validate skills scopes: {e}"))?;
    let persisted_all = brain::load_mined_skills(paths, effective_scopes.as_deref())
        .map_err(|e| format!("failed to load persisted skills: {e}"))?;
    let mined = brain::mine_procedural_skills(paths, None, allowed_scopes)
        .map_err(|e| format!("failed to mine procedural skills: {e}"))?;

    let mut quarantined_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut quarantined_titles: std::collections::HashSet<(String, String)> =
        std::collections::HashSet::new();
    let mut persisted_active = Vec::new();
    for s in persisted_all {
        if s.level == brain::SkillLevel::Lv0Quarantined
            || s.status == brain::SkillStatus::Quarantined
        {
            quarantined_ids.insert(s.id.clone());
            quarantined_titles.insert((
                s.scope.trim().to_ascii_lowercase(),
                s.title.trim().to_ascii_lowercase(),
            ));
        } else {
            persisted_active.push(s);
        }
    }

    let mut skills = Vec::new();
    let mut seen_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut seen_titles: std::collections::HashSet<(String, String)> =
        std::collections::HashSet::new();
    for skill in persisted_active.into_iter().chain(mined) {
        if skill.level == brain::SkillLevel::Lv0Quarantined
            || skill.status == brain::SkillStatus::Quarantined
        {
            continue;
        }
        let key = (
            skill.scope.trim().to_ascii_lowercase(),
            skill.title.trim().to_ascii_lowercase(),
        );
        if quarantined_ids.contains(&skill.id) || quarantined_titles.contains(&key) {
            continue;
        }
        if !seen_ids.insert(skill.id.clone()) || !seen_titles.insert(key) {
            continue;
        }
        skills.push(skill);
    }

    let count = skills.len();
    let payload = json!({
        "count": count,
        "skills": skills
    });
    json_resource(uri, payload)
}

fn read_raptor_summary(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let effective_scopes = crate::brain::tokens::narrow_scopes(None, allowed_scopes)
        .map_err(|e| format!("failed to validate RAPTOR summary scopes: {e}"))?;

    let mut tree = rag::load_raptor_tree(paths)
        .map_err(|e| format!("failed to load RAPTOR summary tree: {e}"))?
        .unwrap_or_default();

    if let Some(scopes) = effective_scopes {
        tree.nodes.retain(|node| {
            let ns = node.namespace.trim();
            !ns.is_empty()
                && crate::brain::tokens::narrow_scopes(Some(ns), Some(scopes.as_slice())).is_ok()
        });
        tree.level1_count = tree
            .nodes
            .iter()
            .filter(|n| n.level == rag::RaptorLevel::Document)
            .count();
        tree.level2_count = tree
            .nodes
            .iter()
            .filter(|n| n.level == rag::RaptorLevel::Cluster)
            .count();
        let covered_chunks: HashSet<&str> = tree
            .nodes
            .iter()
            .filter(|n| n.level == rag::RaptorLevel::Document)
            .flat_map(|n| n.child_ids.iter().map(String::as_str))
            .collect();
        tree.total_chunks_covered = covered_chunks.len();
    }

    let payload = serde_json::to_value(&tree)
        .map_err(|e| format!("failed to encode RAPTOR summary tree: {e}"))?;
    json_resource(uri, payload)
}

fn read_decisions(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let decisions = graphrag::list_decision_timeline_scoped(
        paths,
        None,
        DECISIONS_RESOURCE_LIMIT,
        allowed_scopes,
    )
    .map_err(|e| format!("failed to list causal decision timeline: {e}"))?;
    let count = decisions.len();
    let payload = json!({
        "count": count,
        "decisions": decisions
    });
    json_resource(uri, payload)
}

fn read_flywheel_ledger(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let effective_scopes = crate::brain::tokens::narrow_scopes(None, allowed_scopes)
        .map_err(|e| format!("failed to validate flywheel ledger scopes: {e}"))?;
    let scoped = effective_scopes.as_deref();
    let entries =
        bridge::list_flywheel_ledger_scoped(paths, FLYWHEEL_LEDGER_RESOURCE_LIMIT, scoped)
            .map_err(|e| format!("failed to list flywheel ledger: {e}"))?;
    let feedback = bridge::list_retrieval_feedback_scoped(
        paths,
        None,
        None,
        FLYWHEEL_FEEDBACK_RESOURCE_LIMIT,
        scoped,
    )
    .map_err(|e| format!("failed to list retrieval feedback: {e}"))?;
    let payload = json!({
        "uri": uri,
        "feedback_count": feedback.len(),
        "ledger_count": entries.len(),
        "latest": entries.first(),
        "entries": entries
    });
    json_resource(uri, payload)
}

fn read_benchmark_latest(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let _ = crate::brain::tokens::narrow_scopes(None, allowed_scopes)
        .map_err(|e| format!("failed to validate benchmark scopes: {e}"))?;
    let report = crate::bridge::benchmark::load_latest_benchmark(paths)
        .map_err(|e| format!("failed to load latest benchmark report: {e}"))?;
    let payload = json!({
        "uri": uri,
        "has_report": report.is_some(),
        "report": report
    });
    json_resource(uri, payload)
}

fn read_budget_profiles(
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let _ = crate::brain::tokens::narrow_scopes(None, allowed_scopes)
        .map_err(|e| format!("failed to validate budget profile scopes: {e}"))?;

    let profile_names = ["balanced", "coding", "research", "compact"];
    let budget_tiers: [(&str, usize); 4] = [
        ("4k", 4096),
        ("8k", 8192),
        ("32k", 32768),
        ("128k", 128000),
    ];

    let profiles: Vec<Value> = profile_names
        .into_iter()
        .map(|profile| {
            let budgets: Vec<Value> = budget_tiers
                .into_iter()
                .map(|(label, token_budget)| {
                    let strata_weights: serde_json::Map<String, Value> =
                        crate::rag::budget::recommended_strata_weights(profile, token_budget)
                            .into_iter()
                            .map(|(name, weight)| (name.to_string(), json!(weight)))
                            .collect();
                    json!({
                        "label": label,
                        "token_budget": token_budget,
                        "strata_weights": strata_weights,
                    })
                })
                .collect();
            json!({
                "profile": profile,
                "budgets": budgets,
            })
        })
        .collect();

    let payload = json!({
        "uri": uri,
        "token_budgets": [4096, 8192, 32768, 128000],
        "profiles": profiles,
    });
    json_resource(uri, payload)
}

fn read_code_hotspots(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let _ = crate::brain::tokens::narrow_scopes(None, allowed_scopes)
        .map_err(|e| format!("failed to validate code hotspots scopes: {e}"))?;

    if allowed_scopes.is_some() {
        let payload = json!({
            "uri": uri,
            "restricted": true,
            "hotspots": [],
            "circular_dependencies": [],
        });
        return json_resource(uri, payload);
    }

    let index = crate::graphrag::code_impact::load_code_impact(paths)
        .map_err(|e| format!("failed to load code impact index: {e}"))?
        .unwrap_or_default();
    let report =
        crate::graphrag::code_impact::compute_repo_hotspots(&index, CODE_HOTSPOTS_LIMIT);
    let payload = json!({
        "uri": uri,
        "restricted": false,
        "report": report,
    });
    json_resource(uri, payload)
}

fn read_guardrail_rules(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let effective_scopes = crate::brain::tokens::narrow_scopes(None, allowed_scopes)
        .map_err(|e| format!("failed to validate guardrail rules scopes: {e}"))?;
    let scoped = effective_scopes.as_deref();
    let active = crate::brain::memory::list_active_memories_scoped(paths, scoped)
        .map_err(|e| format!("failed to load active guardrail rules: {e}"))?;

    let filtered: Vec<_> = active
        .into_iter()
        .filter(|item| {
            item.pinned
                || item.kind == crate::brain::types::MemoryKind::Decision
                || item.tags.iter().any(|tag| {
                    let trimmed = tag.trim();
                    trimmed.eq_ignore_ascii_case("standing_rule")
                        || trimmed.eq_ignore_ascii_case("standing-rule")
                        || trimmed.eq_ignore_ascii_case("standingrule")
                })
        })
        .collect();

    let budget = MAX_RESOURCE_TEXT_BYTES.saturating_sub(16 * 1024);
    let (rules, _) = take_bounded_slice(&filtered, MAX_MEMORIES_PER_RESOURCE, budget);

    let payload = json!({
        "uri": uri,
        "thresholds": {
            "verified_min_groundedness": 0.75,
            "needs_review_min_groundedness": 0.45,
            "require_zero_contradictions": true
        },
        "rules_count": rules.len(),
        "rules": &rules
    });
    json_resource(uri, payload)
}

fn read_brain_workflows(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let effective_scopes = crate::brain::tokens::narrow_scopes(None, allowed_scopes)
        .map_err(|e| format!("failed to validate workflow mining scopes: {e}"))?;
    let scoped = effective_scopes.as_deref();
    let report = crate::brain::workflows::mine_recurring_workflows_scoped(
        paths,
        None,
        WORKFLOWS_MIN_OCCURRENCES,
        WORKFLOWS_MAX_RESULTS,
        scoped,
    )
    .map_err(|e| format!("failed to mine recurring workflows: {e}"))?;
    let report_val = serde_json::to_value(&report)
        .map_err(|e| format!("failed to encode workflow mining report: {e}"))?;
    let payload = json!({
        "uri": uri,
        "min_occurrences": WORKFLOWS_MIN_OCCURRENCES,
        "max_results": WORKFLOWS_MAX_RESULTS,
        "report": report_val
    });
    json_resource(uri, payload)
}

fn read_brain_gaps(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let effective_scopes = crate::brain::tokens::narrow_scopes(None, allowed_scopes)
        .map_err(|e| format!("failed to validate knowledge gap scopes: {e}"))?;
    let scoped = effective_scopes.as_deref();
    let report = crate::brain::workflows::detect_knowledge_gaps_scoped(
        paths,
        None,
        KNOWLEDGE_GAPS_MAX_RESULTS,
        scoped,
    )
    .map_err(|e| format!("failed to detect knowledge gaps: {e}"))?;
    let report_val = serde_json::to_value(&report)
        .map_err(|e| format!("failed to encode knowledge gap report: {e}"))?;
    let payload = json!({
        "uri": uri,
        "max_gaps": KNOWLEDGE_GAPS_MAX_RESULTS,
        "report": report_val
    });
    json_resource(uri, payload)
}

fn read_corpus_catalog(uri: &str) -> std::result::Result<Value, String> {
    let payload = corpus::corpus_overview(None);
    json_resource(uri, payload)
}

fn read_profile(paths: &StorePaths, uri: &str) -> std::result::Result<Value, String> {
    let stats = profile::load_or_compute_profile(paths)
        .map_err(|e| format!("failed to load user profile: {e}"))?;
    let recommendations = profile::build_recommendations(&stats);
    let mut namespaces = brain::list_namespaces(paths)
        .map_err(|e| format!("failed to list memory namespaces: {e}"))?;
    namespaces.truncate(MAX_NAMESPACES_PER_RESOURCE);

    let ready_count = recommendations
        .iter()
        .filter(|rec| rec.status == "ready")
        .count();
    let thai_prompt_ratio = if stats.asked > 0 {
        stats.thai as f64 / stats.asked as f64
    } else {
        0.0
    };
    let tool_turn_ratio = if stats.total_pairs > 0 {
        stats.tool_turns as f64 / stats.total_pairs as f64
    } else {
        0.0
    };

    let payload = json!({
        "stats": &stats,
        "insights": {
            "total_sessions": stats.total_sessions,
            "total_messages": stats.total_messages,
            "total_pairs": stats.total_pairs,
            "thai_prompt_ratio": thai_prompt_ratio,
            "tool_turn_ratio": tool_turn_ratio,
            "ready_recommendations_count": ready_count,
            "memory_namespaces": &namespaces
        },
        "recommendations": &recommendations
    });
    json_resource(uri, payload)
}

fn read_recent(paths: &StorePaths, uri: &str) -> std::result::Result<Value, String> {
    let entries = brain::build_timeline(paths, None, RECENT_TIMELINE_LIMIT)
        .map_err(|e| format!("failed to build Second Brain timeline: {e}"))?;
    let payload = json!({
        "count": entries.len(),
        "limit": RECENT_TIMELINE_LIMIT,
        "entries": &entries
    });
    json_resource(uri, payload)
}

fn read_graph_summary(paths: &StorePaths, uri: &str) -> std::result::Result<Value, String> {
    let snapshot = graphrag::load_or_build_graph(paths)
        .map_err(|e| format!("failed to load knowledge graph: {e}"))?;

    let mut top_entities: Vec<&GraphEntity> = snapshot.entities.iter().collect();
    top_entities.sort_by(|a, b| {
        b.pagerank
            .total_cmp(&a.pagerank)
            .then_with(|| b.degree.cmp(&a.degree))
            .then_with(|| b.mention_count.cmp(&a.mention_count))
            .then_with(|| a.canonical_key.cmp(&b.canonical_key))
            .then_with(|| a.id.cmp(&b.id))
    });
    top_entities.truncate(SUMMARY_TOP_ENTITIES);

    let mut communities: Vec<&GraphCommunity> = snapshot.communities.iter().collect();
    communities.sort_by(|a, b| {
        b.rank_score
            .total_cmp(&a.rank_score)
            .then_with(|| b.entity_ids.len().cmp(&a.entity_ids.len()))
            .then_with(|| a.id.cmp(&b.id))
    });
    communities.truncate(SUMMARY_TOP_COMMUNITIES);

    let payload = json!({
        "built_at": &snapshot.built_at,
        "entities_total": snapshot.entities.len(),
        "edges_total": snapshot.edges.len(),
        "claims_total": snapshot.claims.len(),
        "communities_total": snapshot.communities.len(),
        "top_entities": &top_entities,
        "communities": &communities
    });
    json_resource(uri, payload)
}

fn read_graph_mermaid(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let mermaid =
        graphrag::export_graph_mermaid_scoped(paths, MERMAID_MAX_NODES, allowed_scopes)
            .map_err(|e| format!("failed to export knowledge graph Mermaid diagram: {e}"))?;
    Ok(text_resource(uri, MIME_TEXT, mermaid))
}

fn read_graph_health(paths: &StorePaths, uri: &str) -> std::result::Result<Value, String> {
    let snapshot = graphrag::load_or_build_graph(paths)
        .map_err(|e| format!("failed to load knowledge graph: {e}"))?;
    let payload = graphrag::community::graph_health_metrics(&snapshot);
    json_resource(uri, payload)
}

fn read_graph_bridges(paths: &StorePaths, uri: &str) -> std::result::Result<Value, String> {
    let snapshot = graphrag::load_or_build_graph(paths)
        .map_err(|e| format!("failed to load knowledge graph: {e}"))?;
    let bridges = graph::find_bridge_entities(&snapshot, BRIDGE_ENTITIES_LIMIT);
    let payload = json!({
        "built_at": &snapshot.built_at,
        "limit": BRIDGE_ENTITIES_LIMIT,
        "count": bridges.len(),
        "bridges": &bridges
    });
    json_resource(uri, payload)
}

fn read_graph_hippo_stats(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let effective_scopes = crate::brain::tokens::narrow_scopes(None, allowed_scopes)
        .map_err(|e| format!("failed to validate hippo dual-graph scopes: {e}"))?;
    let graph = graphrag::load_or_build_hippo_dual_graph_with_persist(paths, false)
        .map_err(|e| format!("failed to load hippo dual-graph: {e}"))?;
    let scoped_graph = match effective_scopes.as_deref() {
        Some(scopes) => graphrag::hippo::filter_hippo_dual_graph_by_scopes(&graph, Some(scopes))
            .map_err(|e| format!("failed to scope hippo dual-graph: {e}"))?,
        None => graph,
    };
    let (_inhibition_map, mut top_hubs, hub_threshold_degree) =
        graphrag::hippo::compute_hub_inhibition_map(
            &scoped_graph,
            "",
            &graphrag::hippo::PatternSeparationConfig::default(),
        );
    top_hubs.truncate(HIPPO_STATS_TOP_HUBS_LIMIT);

    let mut payload = serde_json::to_value(&scoped_graph.stats)
        .map_err(|e| format!("failed to encode hippo dual-graph stats: {e}"))?;
    if let Some(obj) = payload.as_object_mut() {
        obj.insert(
            "hub_threshold_degree".to_string(),
            json!(hub_threshold_degree),
        );
        obj.insert(
            "top_hubs".to_string(),
            serde_json::to_value(&top_hubs)
                .map_err(|e| format!("failed to encode hippo dual-graph top hubs: {e}"))?,
        );
    }
    json_resource(uri, payload)
}

fn read_graph_predicted_links(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let effective_scopes = crate::brain::tokens::narrow_scopes(None, allowed_scopes)
        .map_err(|e| format!("failed to validate predicted-links scopes: {e}"))?;
    let response = crate::graphrag::hippo::predict_links_scoped(
        paths,
        &crate::graphrag::hippo::LinkPredictionQueryRequest::default(),
        effective_scopes.as_deref(),
    )
    .map_err(|e| format!("failed to predict latent links: {e}"))?;
    let payload = serde_json::to_value(&response)
        .map_err(|e| format!("failed to encode predicted links: {e}"))?;
    json_resource(uri, payload)
}

fn read_graph_plasticity(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let effective_scopes = crate::brain::tokens::narrow_scopes(None, allowed_scopes)
        .map_err(|e| format!("failed to validate plasticity scopes: {e}"))?;
    let stats = crate::graphrag::hippo::get_plasticity_stats_scoped(
        paths,
        effective_scopes.as_deref(),
    )
    .map_err(|e| format!("failed to compute synaptic plasticity stats: {e}"))?;
    let payload = serde_json::to_value(&stats)
        .map_err(|e| format!("failed to encode synaptic plasticity stats: {e}"))?;
    json_resource(uri, payload)
}

fn read_rag_prospective_readiness(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let effective_scopes = crate::brain::tokens::narrow_scopes(None, allowed_scopes)
        .map_err(|e| format!("failed to validate prospective-readiness scopes: {e}"))?;
    let dual_graph_persisted = crate::graphrag::hippo::hippo_dual_graph_path(paths).exists();
    let synaptic_weights_persisted =
        crate::graphrag::hippo::synaptic_weights_path(paths).exists();
    let plasticity_stats = crate::graphrag::hippo::get_plasticity_stats_scoped(
        paths,
        effective_scopes.as_deref(),
    )
    .map_err(|e| format!("failed to compute prospective-readiness plasticity stats: {e}"))?;
    let code_impact_available = effective_scopes.is_none()
        && crate::graphrag::code_impact::load_code_impact(paths)
            .ok()
            .flatten()
            .is_some();

    let payload = json!({
        "ok": true,
        "wave2_ready": true,
        "prospective_ready": true,
        "dual_graph_persisted": dual_graph_persisted,
        "synaptic_weights_persisted": synaptic_weights_persisted,
        "tracked_synaptic_edges": plasticity_stats.total_tracked_edges,
        "code_impact_available": code_impact_available,
        "scoped_guest": effective_scopes.is_some(),
    });
    json_resource(uri, payload)
}

fn read_all_memories(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let memories = brain::list_active_memories_scoped(paths, allowed_scopes)
        .map_err(|e| format!("failed to list active memories: {e}"))?;
    let total = memories.len();
    let mut namespaces: Vec<String> = memories
        .iter()
        .map(|m| m.namespace.trim())
        .filter(|ns| !ns.is_empty())
        .map(str::to_string)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    namespaces.truncate(MAX_NAMESPACES_PER_RESOURCE);

    let budget = MAX_RESOURCE_TEXT_BYTES.saturating_sub(16 * 1024);
    let (bounded_memories, truncated) =
        take_bounded_slice(&memories, MAX_MEMORIES_PER_RESOURCE, budget);

    let payload = json!({
        "count": bounded_memories.len(),
        "total": total,
        "limit": MAX_MEMORIES_PER_RESOURCE,
        "truncated": truncated,
        "namespaces": &namespaces,
        "memories": &bounded_memories
    });
    json_resource(uri, payload)
}

fn read_memories_markdown(
    paths: &StorePaths,
    uri: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let markdown = brain::memory::export_memories_markdown_scoped(paths, None, allowed_scopes)
        .map_err(|e| format!("failed to export memories as markdown: {e}"))?;
    Ok(text_resource(uri, MIME_MARKDOWN, markdown))
}

fn read_memory_stats(paths: &StorePaths, uri: &str) -> std::result::Result<Value, String> {
    let stats = brain::memory::memory_stats(paths)
        .map_err(|e| format!("failed to compute memory vault stats: {e}"))?;
    let total: usize = stats.iter().map(|s| s.total).sum();
    let active: usize = stats.iter().map(|s| s.active).sum();
    let pinned: usize = stats.iter().map(|s| s.pinned).sum();
    let superseded: usize = stats.iter().map(|s| s.superseded).sum();
    let expired: usize = stats.iter().map(|s| s.expired).sum();
    let budget = MAX_RESOURCE_TEXT_BYTES.saturating_sub(16 * 1024);
    let (bounded_stats, truncated) =
        take_bounded_slice(&stats, MAX_NAMESPACES_PER_RESOURCE, budget);
    let payload = json!({
        "namespaces_count": stats.len(),
        "total": total,
        "active": active,
        "pinned": pinned,
        "superseded": superseded,
        "expired": expired,
        "truncated": truncated,
        "namespaces": &bounded_stats
    });
    json_resource(uri, payload)
}

fn read_memory_conflicts(paths: &StorePaths, uri: &str) -> std::result::Result<Value, String> {
    let conflicts =
        brain::memory::find_potential_conflicts(paths, None, MEMORY_CONFLICTS_THRESHOLD)
            .map_err(|e| format!("failed to detect memory conflicts: {e}"))?;
    let total = conflicts.len();
    let budget = MAX_RESOURCE_TEXT_BYTES.saturating_sub(16 * 1024);
    let (bounded_conflicts, truncated) =
        take_bounded_slice(&conflicts, MAX_CONFLICTS_PER_RESOURCE, budget);
    let payload = json!({
        "threshold": MEMORY_CONFLICTS_THRESHOLD,
        "count": bounded_conflicts.len(),
        "total": total,
        "limit": MAX_CONFLICTS_PER_RESOURCE,
        "truncated": truncated,
        "conflicts": &bounded_conflicts
    });
    json_resource(uri, payload)
}

fn read_readiness(paths: &StorePaths, uri: &str) -> std::result::Result<Value, String> {
    let stats = profile::load_or_compute_profile(paths)
        .map_err(|e| format!("failed to load user profile: {e}"))?;
    let payload = profile::build_second_brain_readiness(paths, &stats);
    json_resource(uri, payload)
}

fn read_memories_namespace(
    paths: &StorePaths,
    uri: &str,
    namespace: &str,
) -> std::result::Result<Value, String> {
    let memories = brain::list_memories(paths, Some(namespace), false)
        .map_err(|e| format!("failed to list memories in namespace {namespace}: {e}"))?;
    let total = memories.len();
    let budget = MAX_RESOURCE_TEXT_BYTES.saturating_sub(16 * 1024);
    let (bounded_memories, truncated) =
        take_bounded_slice(&memories, MAX_MEMORIES_PER_RESOURCE, budget);
    let payload = json!({
        "namespace": namespace,
        "count": bounded_memories.len(),
        "total": total,
        "limit": MAX_MEMORIES_PER_RESOURCE,
        "truncated": truncated,
        "memories": &bounded_memories
    });
    json_resource(uri, payload)
}

fn read_entity(
    paths: &StorePaths,
    uri: &str,
    key: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let snapshot = if let Some(scopes) = allowed_scopes {
        let Some(snapshot) = graphrag::load_graph_snapshot_scoped(paths, Some(scopes))
            .map_err(|e| format!("failed to load scoped knowledge graph: {e}"))?
        else {
            return Err(format!("entity not found in knowledge graph: {key}"));
        };
        snapshot
    } else {
        graphrag::load_or_build_graph(paths)
            .map_err(|e| format!("failed to load knowledge graph: {e}"))?
    };
    let seed_ids = graph::resolve_entity_ids(&snapshot, key, ENTITY_SEED_LIMIT);
    if seed_ids.is_empty() {
        return Err(format!("entity not found in knowledge graph: {key}"));
    }

    let primary_id = seed_ids[0].as_str();
    let primary_entity = snapshot
        .entities
        .iter()
        .find(|e| e.id == primary_id)
        .cloned();
    let (entities, mut edges) =
        graph::extract_khop_subgraph(&snapshot, &seed_ids, ENTITY_MAX_HOPS, ENTITY_MAX_NODES);

    let subgraph_ids: HashSet<&str> = entities.iter().map(|e| e.id.as_str()).collect();
    let mut claims: Vec<&GraphClaim> = snapshot
        .claims
        .iter()
        .filter(|c| subgraph_ids.contains(c.subject_id.as_str()))
        .collect();
    claims.sort_by(|a, b| {
        let a_primary = a.subject_id == primary_id;
        let b_primary = b.subject_id == primary_id;
        b_primary
            .cmp(&a_primary)
            .then_with(|| b.confidence.total_cmp(&a.confidence))
            .then_with(|| b.timestamp.cmp(&a.timestamp))
            .then_with(|| a.id.cmp(&b.id))
    });

    let edges_total = edges.len();
    let edges_truncated = edges_total > MAX_ENTITY_EDGES;
    edges.truncate(MAX_ENTITY_EDGES);

    let claims_total = claims.len();
    let claims_truncated = claims_total > MAX_ENTITY_CLAIMS;
    claims.truncate(MAX_ENTITY_CLAIMS);

    let payload = json!({
        "query": key,
        "entity": &primary_entity,
        "entities": &entities,
        "edges": &edges,
        "edges_total": edges_total,
        "claims": &claims,
        "claims_total": claims_total,
        "truncated": edges_truncated || claims_truncated
    });
    json_resource(uri, payload)
}

fn read_document(
    paths: &StorePaths,
    uri: &str,
    id: &str,
    auth: &AuthContext,
) -> std::result::Result<Value, String> {
    let docs = brain::load_documents(paths)
        .map_err(|e| format!("failed to load Second Brain documents: {e}"))?;
    let Some(mut doc) = docs.into_iter().find(|d| d.id == id) else {
        return Err(format!("document not found: {id}"));
    };
    if !auth.can_access_scope(&doc.namespace) {
        return Err(format!(
            "forbidden: document '{id}' is outside token scopes"
        ));
    }
    let original_content_bytes = doc.content.len();
    let content_truncated = original_content_bytes > MAX_DOCUMENT_CONTENT_BYTES;
    if content_truncated {
        doc.content = format!(
            "{}...",
            truncate_utf8_bytes(&doc.content, MAX_DOCUMENT_CONTENT_BYTES)
        );
    }
    let mut payload = serde_json::to_value(&doc)
        .map_err(|e| format!("failed to encode document {id}: {e}"))?;
    if let (true, Some(obj)) = (content_truncated, payload.as_object_mut()) {
        obj.insert("content_truncated".to_string(), Value::Bool(true));
        obj.insert(
            "content_total_bytes".to_string(),
            Value::from(original_content_bytes),
        );
    }
    json_resource(uri, payload)
}

fn read_community(
    paths: &StorePaths,
    uri: &str,
    community_id: usize,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let snapshot = if let Some(scopes) = allowed_scopes {
        let Some(snapshot) = graphrag::load_graph_snapshot_scoped(paths, Some(scopes))
            .map_err(|e| format!("failed to load scoped knowledge graph: {e}"))?
        else {
            return Err(format!("community not found: {community_id}"));
        };
        snapshot
    } else {
        graphrag::load_or_build_graph(paths)
            .map_err(|e| format!("failed to load knowledge graph: {e}"))?
    };
    let Some(mut community) = snapshot
        .communities
        .into_iter()
        .find(|c| c.id == community_id)
    else {
        return Err(format!("community not found: {community_id}"));
    };
    let entity_ids_total = community.entity_ids.len();
    let truncated = entity_ids_total > MAX_COMMUNITY_ENTITY_IDS;
    if truncated {
        community.entity_ids.truncate(MAX_COMMUNITY_ENTITY_IDS);
    }
    let mut payload = serde_json::to_value(&community)
        .map_err(|e| format!("failed to encode community {community_id}: {e}"))?;
    if let (true, Some(obj)) = (truncated, payload.as_object_mut()) {
        obj.insert("truncated".to_string(), Value::Bool(true));
        obj.insert(
            "entity_ids_total".to_string(),
            Value::from(entity_ids_total),
        );
    }
    json_resource(uri, payload)
}

fn read_similar_chunks(
    paths: &StorePaths,
    uri: &str,
    chunk_id: &str,
    allowed_scopes: Option<&[String]>,
) -> std::result::Result<Value, String> {
    let matches = rag::similar_chunks_scoped(
        paths,
        chunk_id,
        SIMILAR_CHUNKS_TOP_K,
        SIMILAR_CHUNKS_MIN_SIMILARITY,
        allowed_scopes,
    )
    .map_err(|e| format!("failed to find similar chunks for {chunk_id}: {e}"))?;

    let similar: Vec<Value> = matches
        .into_iter()
        .map(|hit| {
            json!({
                "chunk": hit.chunk,
                "similarity": hit.score,
            })
        })
        .collect();

    let payload = json!({
        "chunk_id": chunk_id,
        "top_k": SIMILAR_CHUNKS_TOP_K,
        "min_similarity": SIMILAR_CHUNKS_MIN_SIMILARITY,
        "count": similar.len(),
        "similar": similar,
    });
    json_resource(uri, payload)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn is_disallowed_uri_control(ch: char) -> bool {
    ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}') || is_bidi_control(ch)
}

fn has_traversal_segment(s: &str) -> bool {
    s.split('/').any(|seg| seg == "." || seg.contains(".."))
}

fn percent_decode(input: &str) -> std::result::Result<String, String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err("malformed percent-encoding in resource URI".to_string());
            }
            let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2])) else {
                return Err("invalid hex escape in percent-encoded resource URI".to_string());
            };
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out)
        .map_err(|_| "invalid UTF-8 sequence in percent-encoded resource URI".to_string())
}

fn decode_nested_percent_once(input: &str) -> std::result::Result<Option<String>, String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut changed = false;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let pair = bytes
                .get(i + 1)
                .copied()
                .and_then(hex_nibble)
                .zip(bytes.get(i + 2).copied().and_then(hex_nibble));
            if let Some((hi, lo)) = pair {
                let byte = (hi << 4) | lo;
                if byte.is_ascii_control() || byte == b'/' || byte == b'\\' {
                    return Err("double-encoded unsafe character".to_string());
                }
                out.push(byte);
                changed = true;
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    if !changed {
        return Ok(None);
    }
    let next = String::from_utf8(out)
        .map_err(|_| "double-encoded invalid UTF-8 sequence".to_string())?;
    Ok(Some(next))
}

fn reject_nested_unsafe_escapes(decoded: &str, label: &str) -> std::result::Result<(), String> {
    if !decoded.contains('%') {
        return Ok(());
    }
    let mut current = decoded.to_string();
    for _ in 0..MAX_NESTED_PERCENT_CHECK_ROUNDS {
        match decode_nested_percent_once(&current) {
            Ok(Some(next)) => {
                if next.chars().any(is_disallowed_uri_control)
                    || next.contains('\\')
                    || next.contains('/')
                    || has_traversal_segment(&next)
                {
                    return Err(format!(
                        "double-encoded path traversal or unsafe sequence is not allowed in {label}"
                    ));
                }
                current = next;
                if !current.contains('%') {
                    return Ok(());
                }
            }
            Ok(None) => return Ok(()),
            Err(_) => {
                return Err(format!(
                    "double-encoded path traversal or unsafe sequence is not allowed in {label}"
                ));
            }
        }
    }
    if matches!(decode_nested_percent_once(&current), Ok(Some(_)) | Err(_)) {
        return Err(format!(
            "excessive nested percent-encoding is not allowed in {label}"
        ));
    }
    Ok(())
}

fn validate_path_segments(path: &str) -> std::result::Result<(), String> {
    if path.starts_with('/') || path.contains("//") {
        return Err("invalid empty path segment in resource URI".to_string());
    }
    if has_traversal_segment(path) {
        return Err("path traversal is not allowed in resource URI".to_string());
    }
    for seg in path.split('/') {
        if !seg.contains('%') {
            continue;
        }
        let decoded = percent_decode(seg)?;
        if decoded.chars().any(is_disallowed_uri_control) {
            return Err("resource URI must not contain encoded control characters".to_string());
        }
        if decoded.contains('\\') || has_traversal_segment(&decoded) {
            return Err("path traversal is not allowed in resource URI".to_string());
        }
        reject_nested_unsafe_escapes(&decoded, "resource URI")?;
    }
    Ok(())
}

fn decode_strict_segment(
    raw: &str,
    label: &str,
    allow_inner_slash: bool,
) -> std::result::Result<String, String> {
    if raw.is_empty() {
        return Err(format!("missing {label} in resource URI"));
    }
    if raw.contains('/') {
        return Err(format!("unexpected path separator in {label}"));
    }
    let decoded = percent_decode(raw)?;
    if decoded.trim().is_empty() {
        return Err(format!("{label} must not be empty"));
    }
    if decoded.chars().any(is_disallowed_uri_control) {
        return Err(format!("{label} must not contain control characters"));
    }
    if decoded.contains('\\') || has_traversal_segment(&decoded) {
        return Err(format!("path traversal is not allowed in {label}"));
    }
    reject_nested_unsafe_escapes(&decoded, label)?;
    if allow_inner_slash {
        if decoded.starts_with('/') || decoded.ends_with('/') || decoded.contains("//") {
            return Err(format!("invalid path separator in {label}"));
        }
    } else if decoded.contains('/') {
        return Err(format!("path separator is not allowed in {label}"));
    }
    Ok(decoded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::ingest::{chunks_file, documents_file};
    use crate::brain::learn::{DraftKind, LearningDraft};
    use crate::brain::tokens::TokenPermission;
    use crate::brain::{BlackboardKind, BlackboardPostRequest};
    use crate::brain::types::{
        BrainChunk, BrainDocKind, BrainDocument, EntityType, GraphEdge, KnowledgeGraphSnapshot,
        MemoryItem, MemoryKind, RememberRequest,
    };
    use crate::config::atomic_write;
    use std::collections::BTreeMap;
    use std::fmt::Write as _;
    use tempfile::tempdir;

    fn percent_encode_utf8(s: &str) -> String {
        let mut out = String::new();
        for b in s.as_bytes() {
            if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
                out.push(*b as char);
            } else {
                let _ = write!(out, "%{b:02X}");
            }
        }
        out
    }

    fn parse_json_content(res: &Value, expected_uri: &str) -> Value {
        let contents = res["contents"].as_array().expect("contents must be array");
        assert_eq!(contents.len(), 1);
        assert_eq!(contents[0]["uri"], expected_uri);
        assert_eq!(contents[0]["mimeType"], MIME_JSON);
        let text = contents[0]["text"].as_str().expect("text must be string");
        serde_json::from_str(text).expect("resource text must be valid JSON")
    }

    fn seed_test_store(paths: &StorePaths) {
        paths.ensure_dirs().unwrap();

        brain::remember(
            paths,
            RememberRequest {
                content: "Always use pure-Rust hybrid BM25 + vector retrieval in PanyaForge."
                    .to_string(),
                title: Some("Hybrid RAG default".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                tags: vec!["rag".to_string(), "rust".to_string()],
                source_agent: Some("claude-code".to_string()),
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        brain::remember(
            paths,
            RememberRequest {
                content: "Personal Thai note: ใช้ PanyaForge เก็บความจำข้าม AI".to_string(),
                title: Some("บันทึกส่วนตัว".to_string()),
                kind: Some(MemoryKind::Preference),
                namespace: Some("personal".to_string()),
                tags: vec!["thai".to_string()],
                source_agent: Some("codex".to_string()),
                pinned: false,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        brain::remember(
            paths,
            RememberRequest {
                content: "Space-separated namespace memory for percent-decoding verification."
                    .to_string(),
                title: Some("Spaced namespace".to_string()),
                kind: Some(MemoryKind::ProjectFact),
                namespace: Some("work space".to_string()),
                source_agent: Some("gemini".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let docs = [
            BrainDocument {
                id: "doc-en-1".to_string(),
                title: "PanyaForge Architecture".to_string(),
                content: "PanyaForge combines Second Brain memory, Hybrid RAG, and GraphRAG."
                    .to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "work".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/architecture.md".to_string()),
                tags: vec!["architecture".to_string()],
                wikilinks: vec!["GraphRAG".to_string()],
                symbols: Vec::new(),
                created_at: "2026-12-25T10:00:00Z".to_string(),
                updated_at: "2026-12-26T08:00:00Z".to_string(),
                content_hash: "hash-en-1".to_string(),
                metadata: BTreeMap::new(),
            },
            BrainDocument {
                id: "doc-thai-1".to_string(),
                title: "คู่มือโรงงานปัญญา".to_string(),
                content: "โรงงานปัญญาช่วยจัดการความรู้และกราฟความรู้ภาษาไทย".to_string(),
                kind: BrainDocKind::ObsidianNote,
                namespace: "work".to_string(),
                source: "file:obsidian".to_string(),
                source_path: Some("vault/panya.md".to_string()),
                tags: vec!["obsidian".to_string(), "thai".to_string()],
                wikilinks: Vec::new(),
                symbols: Vec::new(),
                created_at: "2026-12-24T10:00:00Z".to_string(),
                updated_at: "2026-12-25T09:00:00Z".to_string(),
                content_hash: "hash-thai-1".to_string(),
                metadata: BTreeMap::new(),
            },
        ];
        let mut docs_jsonl = String::new();
        for doc in &docs {
            docs_jsonl.push_str(&serde_json::to_string(doc).unwrap());
            docs_jsonl.push('\n');
        }
        atomic_write(&documents_file(paths), docs_jsonl.as_bytes()).unwrap();

        let chunks = [
            BrainChunk {
                id: "chk-rag-1".to_string(),
                doc_id: "doc-en-1".to_string(),
                doc_title: "PanyaForge Architecture".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "work".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/architecture.md".to_string()),
                section: "Hybrid RAG".to_string(),
                chunk_index: 0,
                total_chunks: 2,
                text: "Hybrid RAG retrieval combining BM25F lexical scoring and dense vector embeddings in Rust for PanyaForge.".to_string(),
                token_estimate: 16,
                char_start: 0,
                char_end: 105,
                tags: vec!["rag".to_string(), "rust".to_string()],
                created_at: "2026-12-25T10:00:00Z".to_string(),
                content_hash: "chk-hash-1".to_string(),
            },
            BrainChunk {
                id: "chk-rag-2".to_string(),
                doc_id: "doc-en-1".to_string(),
                doc_title: "PanyaForge Architecture".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "work".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/architecture.md".to_string()),
                section: "Vector Search".to_string(),
                chunk_index: 1,
                total_chunks: 2,
                text: "Dense vector embeddings and BM25F hybrid retrieval architecture implemented in Rust for PanyaForge.".to_string(),
                token_estimate: 14,
                char_start: 106,
                char_end: 205,
                tags: vec!["rag".to_string(), "vector".to_string()],
                created_at: "2026-12-25T10:01:00Z".to_string(),
                content_hash: "chk-hash-2".to_string(),
            },
            BrainChunk {
                id: "chk-thai-1".to_string(),
                doc_id: "doc-thai-1".to_string(),
                doc_title: "คู่มือโรงงานปัญญา".to_string(),
                kind: BrainDocKind::ObsidianNote,
                namespace: "work".to_string(),
                source: "file:obsidian".to_string(),
                source_path: Some("vault/panya.md".to_string()),
                section: "บทนำ".to_string(),
                chunk_index: 0,
                total_chunks: 1,
                text: "สูตรอาหารไทยผัดไทยกุ้งสดเส้นจันท์ใส่น้ำมะขามเปียกถั่วงอกและกุยช่าย".to_string(),
                token_estimate: 12,
                char_start: 0,
                char_end: 66,
                tags: vec!["thai".to_string()],
                created_at: "2026-12-24T10:00:00Z".to_string(),
                content_hash: "chk-hash-3".to_string(),
            },
        ];
        let mut chunks_jsonl = String::new();
        for chunk in &chunks {
            chunks_jsonl.push_str(&serde_json::to_string(chunk).unwrap());
            chunks_jsonl.push('\n');
        }
        atomic_write(&chunks_file(paths), chunks_jsonl.as_bytes()).unwrap();

        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-26T10:00:00Z".to_string(),
            entities: vec![
                GraphEntity {
                    id: "ent-panya".to_string(),
                    name: "PanyaForge".to_string(),
                    canonical_key: "project:panyaforge".to_string(),
                    entity_type: EntityType::Project,
                    aliases: vec!["PF".to_string()],
                    description: "Rust-powered Second Brain & Local AI Foundry".to_string(),
                    namespaces: vec!["work".to_string()],
                    source_doc_ids: vec!["doc-en-1".to_string()],
                    source_chunk_ids: vec!["chunk-1".to_string()],
                    mention_count: 5,
                    degree: 2,
                    pagerank: 0.45,
                    community_id: Some(7),
                    first_seen: "2026-12-24T00:00:00Z".to_string(),
                    last_seen: "2026-12-26T10:00:00Z".to_string(),
                },
                GraphEntity {
                    id: "ent-thai".to_string(),
                    name: "โรงงานปัญญา".to_string(),
                    canonical_key: "concept:โรงงานปัญญา".to_string(),
                    entity_type: EntityType::Concept,
                    aliases: vec!["ปัญญา".to_string()],
                    description: "ชื่อภาษาไทยของระบบจัดการความรู้ PanyaForge".to_string(),
                    namespaces: vec!["work".to_string()],
                    source_doc_ids: vec!["doc-thai-1".to_string()],
                    source_chunk_ids: vec!["chunk-2".to_string()],
                    mention_count: 4,
                    degree: 1,
                    pagerank: 0.35,
                    community_id: Some(7),
                    first_seen: "2026-12-24T00:00:00Z".to_string(),
                    last_seen: "2026-12-26T10:00:00Z".to_string(),
                },
                GraphEntity {
                    id: "ent-model".to_string(),
                    name: "scb10x/typhoon2.1-gemma3-4b".to_string(),
                    canonical_key: "model:scb10x/typhoon2.1-gemma3-4b".to_string(),
                    entity_type: EntityType::Model,
                    aliases: vec!["Typhoon 2.1".to_string()],
                    description: "Thai-capable local model".to_string(),
                    namespaces: vec!["work".to_string()],
                    source_doc_ids: vec!["doc-en-1".to_string()],
                    source_chunk_ids: vec!["chunk-1".to_string()],
                    mention_count: 2,
                    degree: 1,
                    pagerank: 0.20,
                    community_id: Some(0),
                    first_seen: "2026-12-25T00:00:00Z".to_string(),
                    last_seen: "2026-12-26T10:00:00Z".to_string(),
                },
            ],
            edges: vec![
                GraphEdge {
                    id: "edge-1".to_string(),
                    source_id: "ent-panya".to_string(),
                    target_id: "ent-thai".to_string(),
                    relation: "localized_as".to_string(),
                    weight: 3.0,
                    evidence: vec!["PanyaForge is localized as โรงงานปัญญา".to_string()],
                    source_chunk_ids: vec!["chunk-2".to_string()],
                    first_seen: "2026-12-24T00:00:00Z".to_string(),
                    last_seen: "2026-12-26T10:00:00Z".to_string(),
                },
                GraphEdge {
                    id: "edge-2".to_string(),
                    source_id: "ent-panya".to_string(),
                    target_id: "ent-model".to_string(),
                    relation: "serves".to_string(),
                    weight: 2.0,
                    evidence: vec!["PanyaForge serves scb10x/typhoon2.1-gemma3-4b".to_string()],
                    source_chunk_ids: vec!["chunk-1".to_string()],
                    first_seen: "2026-12-25T00:00:00Z".to_string(),
                    last_seen: "2026-12-26T10:00:00Z".to_string(),
                },
            ],
            claims: vec![
                GraphClaim {
                    id: "claim-en".to_string(),
                    subject_id: "ent-panya".to_string(),
                    predicate: "uses".to_string(),
                    object_text: "Hybrid BM25 and GraphRAG".to_string(),
                    confidence: 0.92,
                    source_chunk_id: "chunk-1".to_string(),
                    timestamp: "2026-12-26T08:00:00Z".to_string(),
                },
                GraphClaim {
                    id: "claim-th".to_string(),
                    subject_id: "ent-thai".to_string(),
                    predicate: "รองรับ".to_string(),
                    object_text: "กราฟความรู้ภาษาไทย".to_string(),
                    confidence: 0.95,
                    source_chunk_id: "chunk-2".to_string(),
                    timestamp: "2026-12-26T09:00:00Z".to_string(),
                },
            ],
            communities: vec![
                GraphCommunity {
                    id: 0,
                    level: 0,
                    title: "Local Thai Models".to_string(),
                    summary_en: "Curated Thai models served locally.".to_string(),
                    summary_th: "โมเดลภาษาไทยที่รันบนเครื่อง".to_string(),
                    entity_ids: vec!["ent-model".to_string()],
                    top_entities: vec!["scb10x/typhoon2.1-gemma3-4b".to_string()],
                    top_relations: vec!["serves".to_string()],
                    key_findings: vec!["Supports Thai inference".to_string()],
                    density: 0.5,
                    rank_score: 0.4,
                },
                GraphCommunity {
                    id: 7,
                    level: 0,
                    title: "PanyaForge Core".to_string(),
                    summary_en: "Core PanyaForge Second Brain & Thai branding.".to_string(),
                    summary_th: "แกนหลักของระบบโรงงานปัญญา".to_string(),
                    entity_ids: vec!["ent-panya".to_string(), "ent-thai".to_string()],
                    top_entities: vec!["PanyaForge".to_string(), "โรงงานปัญญา".to_string()],
                    top_relations: vec!["localized_as".to_string()],
                    key_findings: vec!["Bilingual Thai/English Second Brain".to_string()],
                    density: 1.0,
                    rank_score: 0.9,
                },
            ],
        };
        graph::save_graph(paths, &snapshot).unwrap();
    }

    #[test]
    fn test_resources_list_and_templates_list() {
        let list = resources_list();
        let resources = list["resources"]
            .as_array()
            .expect("resources must be an array");
        assert_eq!(resources.len(), 31);

        let expected_static = [
            ("panyaforge://brain/overview", MIME_JSON),
            ("panyaforge://brain/profile", MIME_JSON),
            ("panyaforge://brain/recent", MIME_JSON),
            ("panyaforge://brain/graph/summary", MIME_JSON),
            ("panyaforge://brain/graph/mermaid", MIME_TEXT),
            ("panyaforge://brain/graph/health", MIME_JSON),
            ("panyaforge://brain/graph/bridges", MIME_JSON),
            ("panyaforge://brain/graph/hippo-stats", MIME_JSON),
            ("panyaforge://brain/graph/predicted-links", MIME_JSON),
            ("panyaforge://brain/graph/plasticity", MIME_JSON),
            ("panyaforge://brain/rag/prospective-readiness", MIME_JSON),
            ("panyaforge://brain/memories", MIME_JSON),
            ("panyaforge://brain/memories/markdown", MIME_MARKDOWN),
            ("panyaforge://brain/memory-stats", MIME_JSON),
            ("panyaforge://brain/conflicts", MIME_JSON),
            ("panyaforge://brain/readiness", MIME_JSON),
            ("panyaforge://brain/start", MIME_JSON),
            ("panyaforge://brain/drafts", MIME_JSON),
            ("panyaforge://brain/blackboard", MIME_JSON),
            ("panyaforge://brain/contradictions", MIME_JSON),
            ("panyaforge://brain/skills", MIME_JSON),
            ("panyaforge://brain/raptor/summary", MIME_JSON),
            ("panyaforge://brain/decisions", MIME_JSON),
            ("panyaforge://brain/flywheel/ledger", MIME_JSON),
            ("panyaforge://brain/benchmark/latest", MIME_JSON),
            ("panyaforge://brain/budget/profiles", MIME_JSON),
            ("panyaforge://brain/code/hotspots", MIME_JSON),
            ("panyaforge://brain/guardrails/rules", MIME_JSON),
            ("panyaforge://brain/workflows", MIME_JSON),
            ("panyaforge://brain/gaps", MIME_JSON),
            ("panyaforge://corpus/catalog", MIME_JSON),
        ];
        for (uri, mime) in expected_static {
            let entry = resources
                .iter()
                .find(|r| r["uri"] == uri)
                .unwrap_or_else(|| panic!("missing static resource {uri}"));
            assert_eq!(entry["mimeType"], mime);
            assert!(!entry["name"].as_str().unwrap_or_default().is_empty());
            assert!(!entry["description"].as_str().unwrap_or_default().is_empty());
        }

        let templates_val = resource_templates_list();
        let templates = templates_val["resourceTemplates"]
            .as_array()
            .expect("resourceTemplates must be an array");
        assert_eq!(templates.len(), 5);

        let expected_templates = [
            "panyaforge://brain/memories/{namespace}",
            "panyaforge://brain/entity/{key}",
            "panyaforge://brain/document/{id}",
            "panyaforge://brain/community/{id}",
            "panyaforge://brain/similar/{chunk_id}",
        ];
        for tmpl in expected_templates {
            let entry = templates
                .iter()
                .find(|t| t["uriTemplate"] == tmpl)
                .unwrap_or_else(|| panic!("missing resource template {tmpl}"));
            assert_eq!(entry["mimeType"], MIME_JSON);
            assert!(!entry["name"].as_str().unwrap_or_default().is_empty());
            assert!(!entry["description"].as_str().unwrap_or_default().is_empty());
        }
    }

    #[test]
    fn test_read_all_static_resources() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        seed_test_store(&paths);

        // 1. overview
        let overview_res = read_resource(&paths, "panyaforge://brain/overview").unwrap();
        let overview = parse_json_content(&overview_res, "panyaforge://brain/overview");
        assert_eq!(overview["memories_count"], 3);
        assert_eq!(overview["pinned_memories"], 1);
        assert_eq!(overview["documents_count"], 2);
        assert_eq!(overview["graph_entities"], 3);
        assert_eq!(overview["graph_edges"], 2);
        assert_eq!(overview["graph_communities"], 2);

        // 2. profile
        let profile_res = read_resource(&paths, "panyaforge://brain/profile").unwrap();
        let profile_json = parse_json_content(&profile_res, "panyaforge://brain/profile");
        assert!(profile_json["stats"].is_object());
        assert_eq!(profile_json["recommendations"].as_array().unwrap().len(), 11);
        let ns_list = profile_json["insights"]["memory_namespaces"]
            .as_array()
            .unwrap();
        assert!(ns_list.iter().any(|v| v == "work"));
        assert!(ns_list.iter().any(|v| v == "personal"));

        // 3. recent
        let recent_res = read_resource(&paths, "panyaforge://brain/recent").unwrap();
        let recent = parse_json_content(&recent_res, "panyaforge://brain/recent");
        assert_eq!(recent["limit"], 30);
        assert_eq!(recent["count"], 5);
        assert_eq!(recent["entries"].as_array().unwrap().len(), 5);

        // 4. graph/summary
        let summary_res = read_resource(&paths, "panyaforge://brain/graph/summary").unwrap();
        let summary = parse_json_content(&summary_res, "panyaforge://brain/graph/summary");
        assert_eq!(summary["entities_total"], 3);
        assert_eq!(summary["edges_total"], 2);
        assert_eq!(summary["claims_total"], 2);
        assert_eq!(summary["communities_total"], 2);
        let top_entities = summary["top_entities"].as_array().unwrap();
        assert_eq!(top_entities[0]["id"], "ent-panya");
        assert_eq!(top_entities[1]["id"], "ent-thai");
        let communities = summary["communities"].as_array().unwrap();
        assert_eq!(communities[0]["id"], 7);
        assert_eq!(communities[1]["id"], 0);

        // 5. graph/mermaid
        let mermaid_res = read_resource(&paths, "panyaforge://brain/graph/mermaid").unwrap();
        let contents = mermaid_res["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 1);
        assert_eq!(contents[0]["uri"], "panyaforge://brain/graph/mermaid");
        assert_eq!(contents[0]["mimeType"], MIME_TEXT);
        let mermaid_text = contents[0]["text"].as_str().unwrap();
        assert!(mermaid_text.starts_with("flowchart LR"));
        assert!(mermaid_text.contains("PanyaForge"));
        assert!(mermaid_text.contains("localized_as"));

        // 6. graph/health
        let health_res = read_resource(&paths, "panyaforge://brain/graph/health").unwrap();
        let health = parse_json_content(&health_res, "panyaforge://brain/graph/health");
        assert_eq!(health["entities_count"], 3);
        assert_eq!(health["edges_count"], 2);
        assert_eq!(health["unique_edges_count"], 2);
        assert_eq!(health["claims_count"], 2);
        assert_eq!(health["communities_count"], 2);
        assert_eq!(health["connected_components"], 1);
        assert_eq!(health["isolated_entities"], 0);
        let modularity = health["modularity"]
            .as_f64()
            .expect("modularity must be finite float");
        assert!(modularity.is_finite() && (-1.0..=1.0).contains(&modularity));
        let hubs = health["top_bridges_and_hubs"]
            .as_array()
            .expect("top_bridges_and_hubs must be array");
        assert_eq!(hubs.len(), 3);
        assert_eq!(hubs[0]["id"], "ent-panya");
        assert_eq!(hubs[0]["role"], "bridge_hub");
        assert_eq!(health["entity_type_breakdown"]["project"], 1);
        assert_eq!(health["entity_type_breakdown"]["concept"], 1);
        assert_eq!(health["entity_type_breakdown"]["model"], 1);

        // 7. graph/bridges
        let bridges_res = read_resource(&paths, "panyaforge://brain/graph/bridges").unwrap();
        let bridges_json = parse_json_content(&bridges_res, "panyaforge://brain/graph/bridges");
        assert_eq!(bridges_json["limit"], BRIDGE_ENTITIES_LIMIT);
        assert_eq!(bridges_json["count"], 2);
        let bridges = bridges_json["bridges"]
            .as_array()
            .expect("bridges must be array");
        assert_eq!(bridges.len(), 2);
        assert_eq!(bridges[0]["entity_id"], "ent-panya");
        assert_eq!(bridges[0]["home_community"], 7);
        assert_eq!(bridges[0]["connected_communities"], json!([0, 7]));
        assert_eq!(bridges[1]["entity_id"], "ent-model");
        assert_eq!(bridges[1]["home_community"], 0);

        // 8. memories
        let mem_res = read_resource(&paths, "panyaforge://brain/memories").unwrap();
        let mem_json = parse_json_content(&mem_res, "panyaforge://brain/memories");
        assert_eq!(mem_json["count"], 3);
        assert_eq!(mem_json["memories"].as_array().unwrap().len(), 3);
        assert_eq!(mem_json["namespaces"].as_array().unwrap().len(), 3);

        // 9. memories/markdown (must resolve before dynamic memories/{namespace})
        let md_res = read_resource(&paths, "panyaforge://brain/memories/markdown").unwrap();
        let md_contents = md_res["contents"].as_array().unwrap();
        assert_eq!(md_contents.len(), 1);
        assert_eq!(md_contents[0]["uri"], "panyaforge://brain/memories/markdown");
        assert_eq!(md_contents[0]["mimeType"], MIME_MARKDOWN);
        let md_text = md_contents[0]["text"].as_str().unwrap();
        assert!(md_text.starts_with("---\n"));
        assert!(md_text.contains("total_active: 3"));
        assert!(md_text.contains("# Second Brain Memory Vault"));
        assert!(md_text.contains("Hybrid RAG default"));
        assert!(md_text.contains("บันทึกส่วนตัว"));

        // 10. memory-stats
        let stats_res = read_resource(&paths, "panyaforge://brain/memory-stats").unwrap();
        let stats_json = parse_json_content(&stats_res, "panyaforge://brain/memory-stats");
        assert_eq!(stats_json["namespaces_count"], 3);
        assert_eq!(stats_json["total"], 3);
        assert_eq!(stats_json["active"], 3);
        assert_eq!(stats_json["pinned"], 1);
        assert_eq!(stats_json["superseded"], 0);
        assert_eq!(stats_json["expired"], 0);
        let ns_stats = stats_json["namespaces"]
            .as_array()
            .expect("namespaces must be array");
        assert_eq!(ns_stats.len(), 3);
        assert_eq!(ns_stats[0]["namespace"], "personal");
        assert_eq!(ns_stats[0]["by_kind"]["preference"], 1);
        assert_eq!(ns_stats[1]["namespace"], "work");
        assert_eq!(ns_stats[1]["pinned"], 1);
        assert_eq!(ns_stats[1]["by_kind"]["decision"], 1);
        assert_eq!(ns_stats[2]["namespace"], "work space");
        assert_eq!(ns_stats[2]["by_kind"]["project_fact"], 1);

        // 11. conflicts (seeded memories are in distinct namespaces -> 0 conflicts)
        let conflicts_res = read_resource(&paths, "panyaforge://brain/conflicts").unwrap();
        let conflicts_json = parse_json_content(&conflicts_res, "panyaforge://brain/conflicts");
        assert!(
            (conflicts_json["threshold"].as_f64().unwrap() - MEMORY_CONFLICTS_THRESHOLD).abs()
                < f64::EPSILON
        );
        assert_eq!(conflicts_json["count"], 0);
        assert!(conflicts_json["conflicts"].as_array().unwrap().is_empty());

        // 12. readiness
        let readiness_res = read_resource(&paths, "panyaforge://brain/readiness").unwrap();
        let readiness = parse_json_content(&readiness_res, "panyaforge://brain/readiness");
        assert_eq!(readiness["summary"]["total"], 5);
        assert_eq!(readiness["summary"]["overview"]["memories_count"], 3);
        assert_eq!(readiness["summary"]["overview"]["documents_count"], 2);
        assert_eq!(readiness["summary"]["overview"]["chunks_count"], 3);
        assert_eq!(readiness["summary"]["overview"]["graph_entities"], 3);
        assert_eq!(readiness["summary"]["overview"]["graph_edges"], 2);
        assert_eq!(readiness["summary"]["overview"]["graph_communities"], 2);
        let recs = readiness["recommendations"]
            .as_array()
            .expect("recommendations must be array");
        assert_eq!(recs.len(), 5);
        for track in [
            "rag_sft",
            "graph_sft",
            "embedding_triplets",
            "memory_sft",
            "mcp_hub",
        ] {
            let item = recs
                .iter()
                .find(|r| r["id"] == track)
                .unwrap_or_else(|| panic!("missing readiness track {track}"));
            assert!(matches!(
                item["status"].as_str(),
                Some("ready" | "prep" | "more" | "missing")
            ));
            assert!(!item["next_en"].as_str().unwrap_or_default().is_empty());
            assert!(!item["next_th"].as_str().unwrap_or_default().is_empty());
        }

        // 13. brain/start
        let start_res = read_resource(&paths, "panyaforge://brain/start").unwrap();
        let start_json = parse_json_content(&start_res, "panyaforge://brain/start");
        assert!(start_json["standing_rules"].is_array());
        assert!(start_json["recent_bug_fixes"].is_array());
        assert!(start_json["rendered_markdown"].is_string());

        // 14. brain/drafts
        let drafts_res = read_resource(&paths, "panyaforge://brain/drafts").unwrap();
        let drafts_json = parse_json_content(&drafts_res, "panyaforge://brain/drafts");
        assert_eq!(drafts_json["count"], 0);
        assert_eq!(drafts_json["total"], 0);
        assert!(drafts_json["drafts"].as_array().unwrap().is_empty());

        // 15. corpus/catalog
        let catalog_res = read_resource(&paths, "panyaforge://corpus/catalog").unwrap();
        let catalog_json = parse_json_content(&catalog_res, "panyaforge://corpus/catalog");
        assert!(catalog_json["available"].is_boolean());
        assert!(catalog_json["tools"].is_object());
        assert!(catalog_json["catalog"].is_object());

        // 16. brain/blackboard
        brain::post_blackboard(
            &paths,
            BlackboardPostRequest {
                scope: Some("work".to_string()),
                agent: Some("claude-code".to_string()),
                kind: Some(BlackboardKind::Finding),
                title: "Active RAG tuning note".to_string(),
                content: "BM25 + dense fusion verified on Thai queries.".to_string(),
                tags: vec!["rag".to_string()],
                ttl_minutes: Some(60),
            },
        )
        .unwrap();
        let bb_res = read_resource(&paths, "panyaforge://brain/blackboard").unwrap();
        let bb_json = parse_json_content(&bb_res, "panyaforge://brain/blackboard");
        assert_eq!(bb_json["count"], 1);
        let bb_entries = bb_json["entries"]
            .as_array()
            .expect("entries must be array");
        assert_eq!(bb_entries.len(), 1);
        assert_eq!(bb_entries[0]["scope"], "work");
        assert_eq!(bb_entries[0]["title"], "Active RAG tuning note");

        // 17. brain/contradictions
        let contradictions_res =
            read_resource(&paths, "panyaforge://brain/contradictions").unwrap();
        let contradictions_json =
            parse_json_content(&contradictions_res, "panyaforge://brain/contradictions");
        assert!(contradictions_json.is_object());

        // 18. brain/skills
        let skills_res = read_resource(&paths, "panyaforge://brain/skills").unwrap();
        let skills_json = parse_json_content(&skills_res, "panyaforge://brain/skills");
        let skills_arr = skills_json["skills"]
            .as_array()
            .expect("skills must be array");
        assert_eq!(skills_json["count"], skills_arr.len());

        // 19. brain/raptor/summary (empty read must never write on disk)
        let raptor_empty_res =
            read_resource(&paths, "panyaforge://brain/raptor/summary").unwrap();
        let raptor_empty_json =
            parse_json_content(&raptor_empty_res, "panyaforge://brain/raptor/summary");
        assert_eq!(raptor_empty_json["level1_count"], 0);
        assert_eq!(raptor_empty_json["level2_count"], 0);
        assert!(raptor_empty_json["nodes"].as_array().unwrap().is_empty());
        assert!(!rag::raptor_tree_path(&paths).exists());

        let seeded_tree = rag::RaptorTree {
            version: 1,
            built_at: "2026-12-26T18:00:00Z".to_string(),
            total_chunks_covered: 2,
            level1_count: 1,
            level2_count: 1,
            nodes: vec![
                rag::RaptorNode {
                    id: "raptor-l1-doc-en-1".to_string(),
                    level: rag::RaptorLevel::Document,
                    namespace: "work".to_string(),
                    title: "PanyaForge Architecture Summary".to_string(),
                    summary: "Hybrid BM25, vector retrieval, and GraphRAG architecture."
                        .to_string(),
                    keywords: vec!["panyaforge".to_string(), "graphrag".to_string()],
                    child_ids: vec!["chk-rag-1".to_string(), "chk-rag-2".to_string()],
                    source_doc_ids: vec!["doc-en-1".to_string()],
                    token_estimate: 12,
                    created_at: "2026-12-26T18:00:00Z".to_string(),
                },
                rag::RaptorNode {
                    id: "raptor-l2-work".to_string(),
                    level: rag::RaptorLevel::Cluster,
                    namespace: "work".to_string(),
                    title: "Work Namespace Executive Summary".to_string(),
                    summary: "Overview of work architecture documents.".to_string(),
                    keywords: vec!["work".to_string(), "architecture".to_string()],
                    child_ids: vec!["raptor-l1-doc-en-1".to_string()],
                    source_doc_ids: vec!["doc-en-1".to_string()],
                    token_estimate: 8,
                    created_at: "2026-12-26T18:00:00Z".to_string(),
                },
            ],
        };
        rag::save_raptor_tree(&paths, &seeded_tree).unwrap();
        let raptor_res = read_resource(&paths, "panyaforge://brain/raptor/summary").unwrap();
        let raptor_json = parse_json_content(&raptor_res, "panyaforge://brain/raptor/summary");
        assert_eq!(raptor_json["version"], 1);
        assert_eq!(raptor_json["total_chunks_covered"], 2);
        assert_eq!(raptor_json["level1_count"], 1);
        assert_eq!(raptor_json["level2_count"], 1);
        assert_eq!(raptor_json["nodes"].as_array().unwrap().len(), 2);

        // 20. brain/decisions
        let decisions_res = read_resource(&paths, "panyaforge://brain/decisions").unwrap();
        let decisions_json = parse_json_content(&decisions_res, "panyaforge://brain/decisions");
        let decisions_arr = decisions_json["decisions"]
            .as_array()
            .expect("decisions must be array");
        assert_eq!(decisions_json["count"], decisions_arr.len());

        // 21. brain/flywheel/ledger
        let flywheel_res = read_resource(&paths, "panyaforge://brain/flywheel/ledger").unwrap();
        let flywheel_json =
            parse_json_content(&flywheel_res, "panyaforge://brain/flywheel/ledger");
        assert_eq!(flywheel_json["uri"], "panyaforge://brain/flywheel/ledger");
        assert_eq!(flywheel_json["feedback_count"], 0);
        assert_eq!(flywheel_json["ledger_count"], 0);
        assert!(flywheel_json["latest"].is_null());
        assert!(flywheel_json["entries"].as_array().unwrap().is_empty());

        // 22. brain/benchmark/latest
        let bench_res = read_resource(&paths, "panyaforge://brain/benchmark/latest").unwrap();
        let bench_json = parse_json_content(&bench_res, "panyaforge://brain/benchmark/latest");
        assert_eq!(bench_json["uri"], "panyaforge://brain/benchmark/latest");
        assert_eq!(bench_json["has_report"], false);
        assert!(bench_json["report"].is_null());

        // 23. brain/budget/profiles
        let budget_res = read_resource(&paths, "panyaforge://brain/budget/profiles").unwrap();
        let budget_json =
            parse_json_content(&budget_res, "panyaforge://brain/budget/profiles");
        assert_eq!(budget_json["uri"], "panyaforge://brain/budget/profiles");
        assert_eq!(
            budget_json["token_budgets"],
            json!([4096, 8192, 32768, 128000])
        );
        assert_eq!(budget_json["profiles"].as_array().unwrap().len(), 4);

        // 24. brain/code/hotspots
        let hotspots_res = read_resource(&paths, "panyaforge://brain/code/hotspots").unwrap();
        let hotspots_json =
            parse_json_content(&hotspots_res, "panyaforge://brain/code/hotspots");
        assert_eq!(hotspots_json["uri"], "panyaforge://brain/code/hotspots");
        assert_eq!(hotspots_json["restricted"], false);
        assert_eq!(hotspots_json["report"]["total_files"], 0);
        assert_eq!(hotspots_json["report"]["total_edges"], 0);
        assert!(hotspots_json["report"]["hotspots"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(hotspots_json["report"]["circular_dependencies"]
            .as_array()
            .unwrap()
            .is_empty());

        // 25. brain/guardrails/rules
        let guardrails_res =
            read_resource(&paths, "panyaforge://brain/guardrails/rules").unwrap();
        let guardrails_json =
            parse_json_content(&guardrails_res, "panyaforge://brain/guardrails/rules");
        assert_eq!(
            guardrails_json["uri"],
            "panyaforge://brain/guardrails/rules"
        );
        assert_eq!(
            guardrails_json["thresholds"]["verified_min_groundedness"],
            0.75
        );
        assert_eq!(
            guardrails_json["thresholds"]["needs_review_min_groundedness"],
            0.45
        );
        assert_eq!(
            guardrails_json["thresholds"]["require_zero_contradictions"],
            true
        );
        assert_eq!(guardrails_json["rules_count"], 1);
        let guardrail_rules = guardrails_json["rules"]
            .as_array()
            .expect("rules must be array");
        assert_eq!(guardrail_rules.len(), 1);
        assert_eq!(guardrail_rules[0]["title"], "Hybrid RAG default");

        // 26. brain/workflows
        let workflows_res = read_resource(&paths, "panyaforge://brain/workflows").unwrap();
        let workflows_json =
            parse_json_content(&workflows_res, "panyaforge://brain/workflows");
        assert_eq!(workflows_json["uri"], "panyaforge://brain/workflows");
        assert_eq!(
            workflows_json["min_occurrences"],
            WORKFLOWS_MIN_OCCURRENCES
        );
        assert_eq!(workflows_json["max_results"], WORKFLOWS_MAX_RESULTS);
        assert!(workflows_json["report"].is_object());

        // 27. brain/gaps
        let gaps_res = read_resource(&paths, "panyaforge://brain/gaps").unwrap();
        let gaps_json = parse_json_content(&gaps_res, "panyaforge://brain/gaps");
        assert_eq!(gaps_json["uri"], "panyaforge://brain/gaps");
        assert_eq!(gaps_json["max_gaps"], KNOWLEDGE_GAPS_MAX_RESULTS);
        assert!(gaps_json["report"].is_object());

        // 28. brain/graph/hippo-stats (read-only, zero disk writes)
        let hippo_stats_res =
            read_resource(&paths, "panyaforge://brain/graph/hippo-stats").unwrap();
        let hippo_stats_json =
            parse_json_content(&hippo_stats_res, "panyaforge://brain/graph/hippo-stats");
        assert_eq!(
            hippo_stats_json["version"],
            graphrag::hippo::HIPPO_DUAL_GRAPH_VERSION
        );
        assert_eq!(hippo_stats_json["passage_count"], 3);
        assert!(hippo_stats_json["namespaces"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "work"));
        assert!(!graphrag::hippo_dual_graph_path(&paths).exists());

        // 29. brain/graph/predicted-links (read-only, zero disk writes)
        let predicted_links_res =
            read_resource(&paths, "panyaforge://brain/graph/predicted-links").unwrap();
        let predicted_links_json = parse_json_content(
            &predicted_links_res,
            "panyaforge://brain/graph/predicted-links",
        );
        assert!(predicted_links_json["predicted_links"].is_array());
        assert!(predicted_links_json["total_candidates_evaluated"].is_u64());
        assert!(predicted_links_json["supernode_count"].is_u64());
        assert!(predicted_links_json["trace_en"].is_string());
        assert!(predicted_links_json["trace_th"].is_string());
        assert!(!graphrag::hippo_dual_graph_path(&paths).exists());

        // 30. brain/graph/plasticity (read-only, zero disk writes)
        let plasticity_res =
            read_resource(&paths, "panyaforge://brain/graph/plasticity").unwrap();
        let plasticity_json = parse_json_content(
            &plasticity_res,
            "panyaforge://brain/graph/plasticity",
        );
        assert!(plasticity_json["total_tracked_edges"].is_u64());
        assert!(plasticity_json["potentiated_edges"].is_u64());
        assert!(plasticity_json["depressed_edges"].is_u64());
        assert!(plasticity_json["top_potentiated"].is_array());
        assert!(plasticity_json["top_depressed"].is_array());
        assert!(plasticity_json["trace_en"].is_string());
        assert!(plasticity_json["trace_th"].is_string());
        assert!(!graphrag::hippo::synaptic_weights_path(&paths).exists());

        // 31. brain/rag/prospective-readiness (read-only, zero disk writes)
        let prospective_res =
            read_resource(&paths, "panyaforge://brain/rag/prospective-readiness").unwrap();
        let prospective_json = parse_json_content(
            &prospective_res,
            "panyaforge://brain/rag/prospective-readiness",
        );
        assert_eq!(prospective_json["ok"], true);
        assert_eq!(prospective_json["wave2_ready"], true);
        assert_eq!(prospective_json["prospective_ready"], true);
        assert_eq!(prospective_json["dual_graph_persisted"], false);
        assert_eq!(prospective_json["synaptic_weights_persisted"], false);
        assert_eq!(prospective_json["tracked_synaptic_edges"], 0);
        assert_eq!(prospective_json["code_impact_available"], false);
        assert_eq!(prospective_json["scoped_guest"], false);
        assert!(!graphrag::hippo_dual_graph_path(&paths).exists());
        assert!(!graphrag::hippo::synaptic_weights_path(&paths).exists());
    }

    #[test]
    fn test_read_dynamic_resources_and_thai_percent_encoded_entities() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        seed_test_store(&paths);

        // 1. memories/{namespace}
        let work_uri = "panyaforge://brain/memories/work";
        let work_res = read_resource(&paths, work_uri).unwrap();
        let work_json = parse_json_content(&work_res, work_uri);
        assert_eq!(work_json["namespace"], "work");
        assert_eq!(work_json["count"], 1);
        assert_eq!(work_json["memories"][0]["title"], "Hybrid RAG default");

        // Percent-encoded space in namespace
        let spaced_uri = "panyaforge://brain/memories/work%20space";
        let spaced_res = read_resource(&paths, spaced_uri).unwrap();
        let spaced_json = parse_json_content(&spaced_res, spaced_uri);
        assert_eq!(spaced_json["namespace"], "work space");
        assert_eq!(spaced_json["count"], 1);

        // 2. entity/{key} — ASCII entity
        let ent_uri = "panyaforge://brain/entity/PanyaForge";
        let ent_res = read_resource(&paths, ent_uri).unwrap();
        let ent_json = parse_json_content(&ent_res, ent_uri);
        assert_eq!(ent_json["query"], "PanyaForge");
        assert_eq!(ent_json["entity"]["id"], "ent-panya");
        assert!(ent_json["entities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["id"] == "ent-thai"));
        assert!(!ent_json["edges"].as_array().unwrap().is_empty());
        assert_eq!(ent_json["claims"][0]["id"], "claim-en");

        // 3. entity/{key} — Thai percent-encoded alias ("ปัญญา")
        let encoded_panya = "%E0%B8%9B%E0%B8%B1%E0%B8%8D%E0%B8%8D%E0%B8%B2";
        assert_eq!(percent_encode_utf8("ปัญญา"), encoded_panya);
        let thai_alias_uri = format!("panyaforge://brain/entity/{encoded_panya}");
        let thai_alias_res = read_resource(&paths, &thai_alias_uri).unwrap();
        let thai_alias_json = parse_json_content(&thai_alias_res, &thai_alias_uri);
        assert_eq!(thai_alias_json["query"], "ปัญญา");
        assert_eq!(thai_alias_json["entity"]["id"], "ent-thai");
        assert_eq!(thai_alias_json["entity"]["name"], "โรงงานปัญญา");
        assert_eq!(thai_alias_json["claims"][0]["id"], "claim-th");
        assert!(thai_alias_json["edges"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["relation"] == "localized_as"));

        // 4. entity/{key} — Thai percent-encoded full canonical name ("โรงงานปัญญา")
        let encoded_full_thai = percent_encode_utf8("โรงงานปัญญา");
        let thai_full_uri = format!("panyaforge://brain/entity/{encoded_full_thai}");
        let thai_full_res = read_resource(&paths, &thai_full_uri).unwrap();
        let thai_full_json = parse_json_content(&thai_full_res, &thai_full_uri);
        assert_eq!(thai_full_json["query"], "โรงงานปัญญา");
        assert_eq!(thai_full_json["entity"]["id"], "ent-thai");

        // 5. entity/{key} — percent-encoded slash for model identifier
        let model_uri = "panyaforge://brain/entity/scb10x%2Ftyphoon2.1-gemma3-4b";
        let model_res = read_resource(&paths, model_uri).unwrap();
        let model_json = parse_json_content(&model_res, model_uri);
        assert_eq!(model_json["query"], "scb10x/typhoon2.1-gemma3-4b");
        assert_eq!(model_json["entity"]["id"], "ent-model");

        // 6. document/{id}
        let doc_uri = "panyaforge://brain/document/doc-thai-1";
        let doc_res = read_resource(&paths, doc_uri).unwrap();
        let doc_json = parse_json_content(&doc_res, doc_uri);
        assert_eq!(doc_json["id"], "doc-thai-1");
        assert_eq!(doc_json["title"], "คู่มือโรงงานปัญญา");

        // 7. community/{id}
        let comm_uri = "panyaforge://brain/community/7";
        let comm_res = read_resource(&paths, comm_uri).unwrap();
        let comm_json = parse_json_content(&comm_res, comm_uri);
        assert_eq!(comm_json["id"], 7);
        assert_eq!(comm_json["title"], "PanyaForge Core");
        assert_eq!(comm_json["summary_th"], "แกนหลักของระบบโรงงานปัญญา");

        // 8. similar/{chunk_id}
        let sim_uri = "panyaforge://brain/similar/chk-rag-1";
        let sim_res = read_resource(&paths, sim_uri).unwrap();
        let sim_json = parse_json_content(&sim_res, sim_uri);
        assert_eq!(sim_json["chunk_id"], "chk-rag-1");
        assert_eq!(sim_json["top_k"], SIMILAR_CHUNKS_TOP_K);
        assert!(
            (sim_json["min_similarity"].as_f64().unwrap() - SIMILAR_CHUNKS_MIN_SIMILARITY).abs()
                < f64::EPSILON
        );
        let sim_hits = sim_json["similar"]
            .as_array()
            .expect("similar must be array");
        assert_eq!(sim_json["count"], sim_hits.len());
        assert!(!sim_hits.is_empty());
        assert_eq!(sim_hits[0]["chunk"]["id"], "chk-rag-2");
        assert!(sim_hits[0]["similarity"].as_f64().unwrap() >= SIMILAR_CHUNKS_MIN_SIMILARITY);

        // Percent-encoded chunk_id decodes cleanly
        let sim_encoded_uri = "panyaforge://brain/similar/chk%2Drag%2D1";
        let sim_encoded_res = read_resource(&paths, sim_encoded_uri).unwrap();
        let sim_encoded_json = parse_json_content(&sim_encoded_res, sim_encoded_uri);
        assert_eq!(sim_encoded_json["chunk_id"], "chk-rag-1");
        assert_eq!(sim_encoded_json["similar"][0]["chunk"]["id"], "chk-rag-2");

        // Unknown chunk_id returns empty backlinks cleanly
        let sim_missing_uri = "panyaforge://brain/similar/chk-missing-999";
        let sim_missing_res = read_resource(&paths, sim_missing_uri).unwrap();
        let sim_missing_json = parse_json_content(&sim_missing_res, sim_missing_uri);
        assert_eq!(sim_missing_json["chunk_id"], "chk-missing-999");
        assert_eq!(sim_missing_json["count"], 0);
        assert!(sim_missing_json["similar"].as_array().unwrap().is_empty());
    }

    #[test]
    fn test_read_empty_store_static_resources() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let overview = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/overview").unwrap(),
            "panyaforge://brain/overview",
        );
        assert_eq!(overview["memories_count"], 0);
        assert_eq!(overview["documents_count"], 0);
        assert_eq!(overview["graph_entities"], 0);

        let recent = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/recent").unwrap(),
            "panyaforge://brain/recent",
        );
        assert_eq!(recent["count"], 0);

        let memories = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/memories").unwrap(),
            "panyaforge://brain/memories",
        );
        assert_eq!(memories["count"], 0);

        let mermaid = read_resource(&paths, "panyaforge://brain/graph/mermaid").unwrap();
        assert_eq!(mermaid["contents"][0]["mimeType"], MIME_TEXT);
        assert!(mermaid["contents"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Empty Knowledge Graph"));

        let health = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/graph/health").unwrap(),
            "panyaforge://brain/graph/health",
        );
        assert_eq!(health["entities_count"], 0);
        assert_eq!(health["edges_count"], 0);
        assert_eq!(health["connected_components"], 0);
        assert!(health["modularity"].as_f64().unwrap().abs() < f64::EPSILON);
        assert!(health["top_bridges_and_hubs"].as_array().unwrap().is_empty());
        assert!(health["entity_type_breakdown"]
            .as_object()
            .unwrap()
            .is_empty());

        let mem_stats = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/memory-stats").unwrap(),
            "panyaforge://brain/memory-stats",
        );
        assert_eq!(mem_stats["namespaces_count"], 0);
        assert_eq!(mem_stats["total"], 0);
        assert_eq!(mem_stats["active"], 0);
        assert_eq!(mem_stats["pinned"], 0);
        assert_eq!(mem_stats["superseded"], 0);
        assert_eq!(mem_stats["expired"], 0);
        assert!(mem_stats["namespaces"].as_array().unwrap().is_empty());

        let md = read_resource(&paths, "panyaforge://brain/memories/markdown").unwrap();
        assert_eq!(md["contents"][0]["mimeType"], MIME_MARKDOWN);
        let md_text = md["contents"][0]["text"].as_str().unwrap();
        assert!(md_text.contains("total_active: 0"));
        assert!(md_text.contains("_No active memories found._"));

        let bridges = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/graph/bridges").unwrap(),
            "panyaforge://brain/graph/bridges",
        );
        assert_eq!(bridges["count"], 0);
        assert!(bridges["bridges"].as_array().unwrap().is_empty());

        let conflicts = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/conflicts").unwrap(),
            "panyaforge://brain/conflicts",
        );
        assert_eq!(conflicts["count"], 0);
        assert!(conflicts["conflicts"].as_array().unwrap().is_empty());

        let readiness = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/readiness").unwrap(),
            "panyaforge://brain/readiness",
        );
        assert_eq!(readiness["summary"]["total"], 5);
        assert_eq!(readiness["summary"]["missing_count"], 5);
        assert_eq!(readiness["summary"]["ready_count"], 0);
        assert_eq!(readiness["summary"]["overall_status"], "missing");
        assert_eq!(readiness["recommendations"].as_array().unwrap().len(), 5);

        let similar = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/similar/any-chunk").unwrap(),
            "panyaforge://brain/similar/any-chunk",
        );
        assert_eq!(similar["chunk_id"], "any-chunk");
        assert_eq!(similar["top_k"], SIMILAR_CHUNKS_TOP_K);
        assert_eq!(similar["count"], 0);
        assert!(similar["similar"].as_array().unwrap().is_empty());

        let start = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/start").unwrap(),
            "panyaforge://brain/start",
        );
        assert!(start["standing_rules"].as_array().unwrap().is_empty());
        assert_eq!(start["pending_drafts_count"], 0);

        let drafts = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/drafts").unwrap(),
            "panyaforge://brain/drafts",
        );
        assert_eq!(drafts["count"], 0);
        assert_eq!(drafts["total"], 0);
        assert!(drafts["drafts"].as_array().unwrap().is_empty());

        let blackboard = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/blackboard").unwrap(),
            "panyaforge://brain/blackboard",
        );
        assert_eq!(blackboard["count"], 0);
        assert!(blackboard["entries"].as_array().unwrap().is_empty());

        let contradictions = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/contradictions").unwrap(),
            "panyaforge://brain/contradictions",
        );
        assert!(contradictions.is_object());

        let skills = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/skills").unwrap(),
            "panyaforge://brain/skills",
        );
        assert_eq!(skills["count"], 0);
        assert!(skills["skills"].as_array().unwrap().is_empty());

        let raptor = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/raptor/summary").unwrap(),
            "panyaforge://brain/raptor/summary",
        );
        assert_eq!(raptor["level1_count"], 0);
        assert_eq!(raptor["level2_count"], 0);
        assert!(raptor["nodes"].as_array().unwrap().is_empty());
        assert!(!rag::raptor_tree_path(&paths).exists());

        let decisions = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/decisions").unwrap(),
            "panyaforge://brain/decisions",
        );
        assert_eq!(decisions["count"], 0);
        assert!(decisions["decisions"].as_array().unwrap().is_empty());

        let flywheel = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/flywheel/ledger").unwrap(),
            "panyaforge://brain/flywheel/ledger",
        );
        assert_eq!(flywheel["uri"], "panyaforge://brain/flywheel/ledger");
        assert_eq!(flywheel["feedback_count"], 0);
        assert_eq!(flywheel["ledger_count"], 0);
        assert!(flywheel["latest"].is_null());
        assert!(flywheel["entries"].as_array().unwrap().is_empty());

        let benchmark = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/benchmark/latest").unwrap(),
            "panyaforge://brain/benchmark/latest",
        );
        assert_eq!(benchmark["uri"], "panyaforge://brain/benchmark/latest");
        assert_eq!(benchmark["has_report"], false);
        assert!(benchmark["report"].is_null());

        let budget_profiles = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/budget/profiles").unwrap(),
            "panyaforge://brain/budget/profiles",
        );
        assert_eq!(budget_profiles["uri"], "panyaforge://brain/budget/profiles");
        assert_eq!(
            budget_profiles["token_budgets"],
            json!([4096, 8192, 32768, 128000])
        );
        assert_eq!(budget_profiles["profiles"].as_array().unwrap().len(), 4);

        let code_hotspots = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/code/hotspots").unwrap(),
            "panyaforge://brain/code/hotspots",
        );
        assert_eq!(code_hotspots["uri"], "panyaforge://brain/code/hotspots");
        assert_eq!(code_hotspots["restricted"], false);
        assert_eq!(code_hotspots["report"]["total_files"], 0);
        assert_eq!(code_hotspots["report"]["total_edges"], 0);
        assert!(code_hotspots["report"]["hotspots"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(code_hotspots["report"]["circular_dependencies"]
            .as_array()
            .unwrap()
            .is_empty());

        let guardrail_rules = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/guardrails/rules").unwrap(),
            "panyaforge://brain/guardrails/rules",
        );
        assert_eq!(
            guardrail_rules["uri"],
            "panyaforge://brain/guardrails/rules"
        );
        assert_eq!(
            guardrail_rules["thresholds"]["verified_min_groundedness"],
            0.75
        );
        assert_eq!(
            guardrail_rules["thresholds"]["needs_review_min_groundedness"],
            0.45
        );
        assert_eq!(
            guardrail_rules["thresholds"]["require_zero_contradictions"],
            true
        );
        assert_eq!(guardrail_rules["rules_count"], 0);
        assert!(guardrail_rules["rules"].as_array().unwrap().is_empty());

        let workflows = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/workflows").unwrap(),
            "panyaforge://brain/workflows",
        );
        assert_eq!(workflows["uri"], "panyaforge://brain/workflows");
        assert_eq!(workflows["min_occurrences"], WORKFLOWS_MIN_OCCURRENCES);
        assert_eq!(workflows["max_results"], WORKFLOWS_MAX_RESULTS);
        assert!(workflows["report"].is_object());

        let gaps = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/gaps").unwrap(),
            "panyaforge://brain/gaps",
        );
        assert_eq!(gaps["uri"], "panyaforge://brain/gaps");
        assert_eq!(gaps["max_gaps"], KNOWLEDGE_GAPS_MAX_RESULTS);
        assert!(gaps["report"].is_object());

        let catalog = parse_json_content(
            &read_resource(&paths, "panyaforge://corpus/catalog").unwrap(),
            "panyaforge://corpus/catalog",
        );
        assert!(catalog["available"].is_boolean());
        assert!(catalog["catalog"].is_object());
    }

    #[test]
    fn test_read_memory_conflicts_and_namespace_routing() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let m_pos = brain::remember(
            &paths,
            RememberRequest {
                content: "Always use pure-Rust hybrid BM25 vector retrieval in PanyaForge."
                    .to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let m_neg = brain::remember(
            &paths,
            RememberRequest {
                content: "Never use pure-Rust hybrid BM25 vector retrieval in PanyaForge."
                    .to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        brain::remember(
            &paths,
            RememberRequest {
                content: "Default namespace baseline memory.".to_string(),
                kind: Some(MemoryKind::ProjectFact),
                namespace: Some("default".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        // Conflicts resource detects the contradictory pair in "arch"
        let conflicts_res = read_resource(&paths, "panyaforge://brain/conflicts").unwrap();
        let conflicts_json = parse_json_content(&conflicts_res, "panyaforge://brain/conflicts");
        assert!(
            (conflicts_json["threshold"].as_f64().unwrap() - MEMORY_CONFLICTS_THRESHOLD).abs()
                < f64::EPSILON
        );
        assert_eq!(conflicts_json["count"], 1);
        let pair = &conflicts_json["conflicts"][0];
        assert_eq!(pair["namespace"], "arch");
        assert!(
            (pair["id_a"] == m_pos.id && pair["id_b"] == m_neg.id)
                || (pair["id_a"] == m_neg.id && pair["id_b"] == m_pos.id)
        );
        assert!(pair["similarity"].as_f64().unwrap() >= MEMORY_CONFLICTS_THRESHOLD);
        assert!(pair["reason"]
            .as_str()
            .unwrap()
            .contains("high-priority contradiction"));

        // Dynamic namespaces "default" and "arch" remain unaffected by static "memories/markdown"
        let default_ns = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/memories/default").unwrap(),
            "panyaforge://brain/memories/default",
        );
        assert_eq!(default_ns["namespace"], "default");
        assert_eq!(default_ns["count"], 1);

        let arch_ns = parse_json_content(
            &read_resource(&paths, "panyaforge://brain/memories/arch").unwrap(),
            "panyaforge://brain/memories/arch",
        );
        assert_eq!(arch_ns["namespace"], "arch");
        assert_eq!(arch_ns["count"], 2);

        let md = read_resource(&paths, "panyaforge://brain/memories/markdown").unwrap();
        assert_eq!(md["contents"][0]["mimeType"], MIME_MARKDOWN);
        assert!(md["contents"][0]["text"]
            .as_str()
            .unwrap()
            .contains("total_active: 3"));
    }

    #[test]
    fn test_read_memory_stats_tracks_superseded_and_expired() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let v1 = brain::remember(
            &paths,
            RememberRequest {
                content: "Initial storage architecture".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        brain::remember(
            &paths,
            RememberRequest {
                content: "Updated storage architecture".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                supersedes: Some(v1.id),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let exp = brain::remember(
            &paths,
            RememberRequest {
                content: "Short-lived sprint note".to_string(),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("work".to_string()),
                ttl_days: Some(0),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let mut items = brain::load_all_memories(&paths).unwrap();
        for item in &mut items {
            if item.id == exp.id {
                item.expires_at = Some("2020-01-01T00:00:00Z".to_string());
            }
        }
        let mut out = String::new();
        for item in &items {
            out.push_str(&serde_json::to_string(item).unwrap());
            out.push('\n');
        }
        atomic_write(&brain::memory::memories_file(&paths), out.as_bytes()).unwrap();

        let res = read_resource(&paths, "panyaforge://brain/memory-stats").unwrap();
        let json = parse_json_content(&res, "panyaforge://brain/memory-stats");
        assert_eq!(json["namespaces_count"], 1);
        assert_eq!(json["total"], 3);
        assert_eq!(json["active"], 1);
        assert_eq!(json["pinned"], 1);
        assert_eq!(json["superseded"], 1);
        assert_eq!(json["expired"], 1);

        let ns = &json["namespaces"][0];
        assert_eq!(ns["namespace"], "work");
        assert_eq!(ns["total"], 3);
        assert_eq!(ns["active"], 1);
        assert_eq!(ns["pinned"], 1);
        assert_eq!(ns["superseded"], 1);
        assert_eq!(ns["expired"], 1);
        assert_eq!(ns["by_kind"]["decision"], 2);
        assert_eq!(ns["by_kind"]["semantic"], 1);
    }

    #[test]
    fn test_invalid_unknown_and_unsafe_uris() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        seed_test_store(&paths);

        let invalid_cases = [
            "",
            "http://brain/overview",
            "file:///etc/passwd",
            "panyaforge://",
            "panyaforge://brain/unknown",
            "panyaforge://other/overview",
            "panyaforge://brain/memories/",
            "panyaforge://brain/entity/",
            "panyaforge://brain/document/",
            "panyaforge://brain/community/",
            "panyaforge://brain/similar/",
            "panyaforge://brain/similar/%20%20",
            "panyaforge://brain/similar/a/b",
            "panyaforge://brain/similar/a%2Fb",
            "panyaforge://brain/similar/%2e%2e",
            "panyaforge://brain/memories/%20%20",
            "panyaforge://brain/memories/a/b",
            "panyaforge://brain/entity/a/b",
            "panyaforge://brain/document/../secret",
            "panyaforge://brain/document/%2e%2e%2fsecret",
            "panyaforge://brain/entity/%2e%2e",
            "panyaforge://brain/entity/%2fetc%2fpasswd",
            "panyaforge://brain/memories/a%2Fb",
            "panyaforge://brain/entity/foo\\bar",
            "panyaforge://brain/entity/foo%5cbar",
            "panyaforge://brain/overview\n",
            "panyaforge://brain/entity/foo%00bar",
            "panyaforge://brain/memories/work%0A",
            "panyaforge://brain/entity/%2",
            "panyaforge://brain/entity/%ZZ",
            "panyaforge://brain/entity/%FF%FE",
            "panyaforge://brain/community/not-a-number",
            "panyaforge://brain/community/-1",
            "panyaforge://brain/entity/nonexistent-entity-xyz",
            "panyaforge://brain/document/doc-missing-999",
            "panyaforge://brain/community/999",
        ];

        for uri in invalid_cases {
            let res = read_resource(&paths, uri);
            assert!(res.is_err(), "expected error for invalid/unknown URI: {uri:?}");
        }
    }

    #[test]
    fn test_security_traversal_double_encoded_and_nul_uris_rejected() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        seed_test_store(&paths);

        let hostile_uris = [
            "panyaforge://brain/../secret",
            "panyaforge://brain/./overview",
            "panyaforge://brain/memories/..",
            "panyaforge://brain/memories/.",
            "panyaforge://brain/entity/..",
            "panyaforge://brain/document/../etc/passwd",
            "panyaforge://brain/document/%2e%2e%2fsecret",
            "panyaforge://brain/document/%2E%2E%2Fsecret",
            "panyaforge://brain/memories/%2e%2e",
            "panyaforge://brain/memories/%2e",
            "panyaforge://brain/memories/%2f",
            "panyaforge://brain/memories/a%2fb",
            "panyaforge://brain/memories/foo%5cbar",
            "panyaforge://brain/entity/a%2f.%2fb",
            "panyaforge://brain/entity/a%2f..%2fb",
            "panyaforge://brain/entity/%2fetc%2fpasswd",
            "panyaforge://brain/entity/foo%5cbar",
            "panyaforge://brain/memories/%252e%252e",
            "panyaforge://brain/memories/%252e%252e%252fetc%252fpasswd",
            "panyaforge://brain/entity/%252e%252e",
            "panyaforge://brain/entity/%252e%252e%252fsecret",
            "panyaforge://brain/memories/%252f",
            "panyaforge://brain/memories/%255c",
            "panyaforge://brain/memories/%2500",
            "panyaforge://brain/memories/%25252e%25252e",
            "panyaforge://brain/memories/%252e",
            "panyaforge://brain/%252e%252e/overview",
            "panyaforge://brain/overview\0",
            "panyaforge://brain/memories/work\0",
            "panyaforge://brain/memories/work%00",
            "panyaforge://brain/entity/foo%00bar",
            "panyaforge://brain/overview%00",
            "panyaforge://brain/memories/work%0D%0A",
            "panyaforge://brain/memories/work%7F",
            "panyaforge://brain/memories/work%C2%85",
        ];

        for uri in hostile_uris {
            let Err(err) = read_resource(&paths, uri) else {
                panic!("expected hostile URI to be rejected: {uri:?}");
            };
            assert!(
                !err.is_empty(),
                "error message must not be empty for hostile URI: {uri:?}"
            );
        }
    }

    #[test]
    fn test_security_invalid_utf8_percent_encoding_returns_clean_error() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        seed_test_store(&paths);

        let invalid_utf8_uris = [
            "panyaforge://brain/entity/%FF%FE",
            "panyaforge://brain/memories/%FF%FE",
            "panyaforge://brain/document/%80%81",
            "panyaforge://brain/similar/%C0%AE%C0%AE",
            "panyaforge://brain/memories/%C0%AF",
            "panyaforge://brain/entity/%ED%A0%80",
            "panyaforge://brain/entity/%E0%B8",
            "panyaforge://brain/overview%FF%FE",
        ];

        for uri in invalid_utf8_uris {
            let Err(err) = read_resource(&paths, uri) else {
                panic!("expected invalid UTF-8 URI to error: {uri:?}");
            };
            assert!(
                err.contains("UTF-8"),
                "expected clean UTF-8 error for {uri:?}, got: {err}"
            );
        }

        for malformed in [
            "panyaforge://brain/memories/%",
            "panyaforge://brain/memories/%2",
            "panyaforge://brain/memories/%GG",
        ] {
            let Err(err) = read_resource(&paths, malformed) else {
                panic!("expected malformed URI to error: {malformed:?}");
            };
            assert!(!err.is_empty());
        }
    }

    #[test]
    fn test_security_oversized_uri_rejected_and_boundary_allowed() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        seed_test_store(&paths);

        let prefix = "panyaforge://brain/memories/";
        let exact_len_uri = format!("{prefix}{}", "a".repeat(MAX_URI_BYTES - prefix.len()));
        assert_eq!(exact_len_uri.len(), MAX_URI_BYTES);
        let ok_res = read_resource(&paths, &exact_len_uri).unwrap();
        let ok_json = parse_json_content(&ok_res, &exact_len_uri);
        assert_eq!(ok_json["count"], 0);

        let over_by_one = format!("{exact_len_uri}a");
        assert_eq!(over_by_one.len(), MAX_URI_BYTES + 1);
        let err_one = read_resource(&paths, &over_by_one).unwrap_err();
        assert!(
            err_one.contains("maximum allowed length"),
            "unexpected error: {err_one}"
        );

        let huge_uri = format!("{prefix}{}", "x".repeat(10_000));
        let err_huge = read_resource(&paths, &huge_uri).unwrap_err();
        assert!(err_huge.contains("maximum allowed length"));
        assert!(
            err_huge.len() < 256,
            "oversized URI error must not echo huge URI back"
        );
    }

    #[test]
    fn test_thai_percent_encoded_namespace_tags_entity_and_unknown_uri() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        seed_test_store(&paths);

        brain::remember(
            &paths,
            RememberRequest {
                content: "บันทึกงานวิจัยภาษาไทยสำหรับทดสอบการถอดรหัสเปอร์เซ็นต์".to_string(),
                title: Some("สรุปกราฟความรู้".to_string()),
                kind: Some(MemoryKind::ProjectFact),
                namespace: Some("งานวิจัย ไทย".to_string()),
                tags: vec!["ภาษาไทย".to_string(), "กราฟความรู้".to_string()],
                source_agent: Some("claude-code".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let encoded_upper = percent_encode_utf8("งานวิจัย ไทย");
        let encoded_lower = encoded_upper.to_lowercase();
        for encoded in [encoded_upper, encoded_lower] {
            let uri = format!("panyaforge://brain/memories/{encoded}");
            let res = read_resource(&paths, &uri).unwrap();
            let json = parse_json_content(&res, &uri);
            assert_eq!(json["namespace"], "งานวิจัย ไทย");
            assert_eq!(json["count"], 1);
            assert_eq!(json["total"], 1);
            assert_eq!(json["truncated"], false);
            assert_eq!(json["memories"][0]["title"], "สรุปกราฟความรู้");
            assert_eq!(
                json["memories"][0]["tags"],
                json!(["ภาษาไทย", "กราฟความรู้"])
            );
        }

        let thai_entity_lower = percent_encode_utf8("โรงงานปัญญา").to_lowercase();
        let ent_uri = format!("panyaforge://brain/entity/{thai_entity_lower}");
        let ent_res = read_resource(&paths, &ent_uri).unwrap();
        let ent_json = parse_json_content(&ent_res, &ent_uri);
        assert_eq!(ent_json["query"], "โรงงานปัญญา");
        assert_eq!(ent_json["entity"]["id"], "ent-thai");

        let unknown_thai = format!("panyaforge://brain/{}", percent_encode_utf8("ไม่มี"));
        for unknown_uri in ["panyaforge://brain/does-not-exist", unknown_thai.as_str()] {
            let err = read_resource(&paths, unknown_uri).unwrap_err();
            assert!(
                err.contains("unknown resource URI"),
                "expected clean unknown URI error for {unknown_uri}, got: {err}"
            );
        }
    }

    #[test]
    fn test_resource_payload_bounds_and_secret_redaction() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // 1. Large memory vault (> MAX_MEMORIES_PER_RESOURCE) returns bounded, valid JSON & Markdown.
        let total_bulk = MAX_MEMORIES_PER_RESOURCE + 25;
        let mut bulk_jsonl = String::new();
        for idx in 0..total_bulk {
            let item = MemoryItem {
                id: format!("mem-bulk-{idx:04}"),
                content: format!(
                    "Bulk memory #{idx} with bilingual Thai content โรงงานปัญญา {}",
                    "x".repeat(120)
                ),
                title: format!("Bulk item {idx}"),
                kind: MemoryKind::ProjectFact,
                namespace: "bulk".to_string(),
                tags: vec!["bulk".to_string()],
                source_agent: "test".to_string(),
                source_ref: None,
                importance: 0.5,
                pinned: idx == 0,
                created_at: "2026-12-26T00:00:00Z".to_string(),
                updated_at: "2026-12-26T00:00:00Z".to_string(),
                last_accessed_at: None,
                access_count: 0,
                expires_at: None,
                supersedes: None,
                content_hash: format!("hash-{idx:04}"),
                metadata: BTreeMap::new(),
                ..Default::default()
            };
            bulk_jsonl.push_str(&serde_json::to_string(&item).unwrap());
            bulk_jsonl.push('\n');
        }
        atomic_write(&brain::memory::memories_file(&paths), bulk_jsonl.as_bytes()).unwrap();

        let all_res = read_resource(&paths, "panyaforge://brain/memories").unwrap();
        let all_text = all_res["contents"][0]["text"].as_str().unwrap();
        assert!(all_text.len() <= MAX_RESOURCE_TEXT_BYTES);
        let all_json = parse_json_content(&all_res, "panyaforge://brain/memories");
        assert_eq!(all_json["total"], total_bulk);
        assert_eq!(all_json["truncated"], true);
        let returned_count = usize::try_from(all_json["count"].as_u64().unwrap()).unwrap();
        assert!(returned_count <= MAX_MEMORIES_PER_RESOURCE);
        assert_eq!(all_json["memories"].as_array().unwrap().len(), returned_count);

        let ns_res = read_resource(&paths, "panyaforge://brain/memories/bulk").unwrap();
        let ns_text = ns_res["contents"][0]["text"].as_str().unwrap();
        assert!(ns_text.len() <= MAX_RESOURCE_TEXT_BYTES);
        let ns_json = parse_json_content(&ns_res, "panyaforge://brain/memories/bulk");
        assert_eq!(ns_json["total"], total_bulk);
        assert_eq!(ns_json["truncated"], true);

        let md_res = read_resource(&paths, "panyaforge://brain/memories/markdown").unwrap();
        let md_text = md_res["contents"][0]["text"].as_str().unwrap();
        assert!(md_text.len() <= MAX_RESOURCE_TEXT_BYTES);

        // 2. Oversized document with multi-byte Thai text truncates safely on a UTF-8 boundary.
        let huge_content = "โรงงานปัญญา-".repeat(20_000);
        let huge_content_len = huge_content.len();
        let huge_doc = BrainDocument {
            id: "doc-huge".to_string(),
            title: "Huge Thai Document".to_string(),
            content: huge_content,
            kind: BrainDocKind::Markdown,
            namespace: "bulk".to_string(),
            source: "file:md".to_string(),
            source_path: Some("docs/huge.md".to_string()),
            tags: vec!["thai".to_string()],
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-12-26T00:00:00Z".to_string(),
            updated_at: "2026-12-26T00:00:00Z".to_string(),
            content_hash: "hash-huge".to_string(),
            metadata: BTreeMap::new(),
        };
        let huge_doc_line = format!("{}\n", serde_json::to_string(&huge_doc).unwrap());
        atomic_write(&documents_file(&paths), huge_doc_line.as_bytes()).unwrap();

        let doc_res = read_resource(&paths, "panyaforge://brain/document/doc-huge").unwrap();
        let doc_text = doc_res["contents"][0]["text"].as_str().unwrap();
        assert!(doc_text.len() <= MAX_RESOURCE_TEXT_BYTES);
        let doc_json = parse_json_content(&doc_res, "panyaforge://brain/document/doc-huge");
        assert_eq!(doc_json["id"], "doc-huge");
        assert_eq!(doc_json["content_truncated"], true);
        assert_eq!(doc_json["content_total_bytes"], huge_content_len);

        // 3. Accidental secrets in stored memories, docs, graph entities, markdown, mermaid, and errors are redacted.
        let openai_key = concat!("sk-", "projTestSecretKey1234567890abcdef");
        let gh_token = concat!("ghp_", "0123456789abcdefghijklmnopqrstuvwxyz");
        let db_secret = concat!("postgres://admin:", "SuperSecretPass99", "@db.local/app");
        let bearer_tok = concat!("Bearer ", "AbCdEfGhIjKlMnOpQrStUvWxYz012345");

        let secret_mem = MemoryItem {
            id: "mem-secret-1".to_string(),
            content: format!("API key {openai_key} and token {gh_token}"),
            title: "Leaked credentials note".to_string(),
            kind: MemoryKind::Semantic,
            namespace: "sec".to_string(),
            tags: vec!["audit".to_string()],
            source_agent: "test".to_string(),
            source_ref: None,
            importance: 0.9,
            pinned: true,
            created_at: "2026-12-26T01:00:00Z".to_string(),
            updated_at: "2026-12-26T01:00:00Z".to_string(),
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: None,
            content_hash: "hash-sec-1".to_string(),
            metadata: BTreeMap::new(),
            ..Default::default()
        };
        let sec_mem_line = format!("{}\n", serde_json::to_string(&secret_mem).unwrap());
        atomic_write(&brain::memory::memories_file(&paths), sec_mem_line.as_bytes()).unwrap();

        let secret_doc = BrainDocument {
            id: "doc-secret".to_string(),
            title: "DB Config".to_string(),
            content: format!("DATABASE_URL={db_secret}"),
            kind: BrainDocKind::Markdown,
            namespace: "sec".to_string(),
            source: "file:md".to_string(),
            source_path: Some("docs/db.md".to_string()),
            tags: Vec::new(),
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-12-26T01:00:00Z".to_string(),
            updated_at: "2026-12-26T01:00:00Z".to_string(),
            content_hash: "hash-doc-sec".to_string(),
            metadata: BTreeMap::new(),
        };
        let sec_doc_line = format!("{}\n", serde_json::to_string(&secret_doc).unwrap());
        atomic_write(&documents_file(&paths), sec_doc_line.as_bytes()).unwrap();

        let sec_snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-26T01:00:00Z".to_string(),
            entities: vec![GraphEntity {
                id: "ent-sec".to_string(),
                name: format!("SecretNode {gh_token}"),
                canonical_key: "concept:secretnode".to_string(),
                entity_type: EntityType::Concept,
                aliases: vec!["SecretNode".to_string()],
                description: format!("Auth header: {bearer_tok}"),
                namespaces: vec!["sec".to_string()],
                source_doc_ids: vec!["doc-secret".to_string()],
                source_chunk_ids: Vec::new(),
                mention_count: 1,
                degree: 0,
                pagerank: 1.0,
                community_id: None,
                first_seen: "2026-12-26T01:00:00Z".to_string(),
                last_seen: "2026-12-26T01:00:00Z".to_string(),
            }],
            edges: Vec::new(),
            claims: Vec::new(),
            communities: Vec::new(),
        };
        graph::save_graph(&paths, &sec_snapshot).unwrap();

        let mem_sec_res = read_resource(&paths, "panyaforge://brain/memories").unwrap();
        let mem_sec_text = mem_sec_res["contents"][0]["text"].as_str().unwrap();
        assert!(!mem_sec_text.contains(openai_key));
        assert!(!mem_sec_text.contains(gh_token));
        assert!(mem_sec_text.contains("[REDACTED]"));

        let md_sec_res = read_resource(&paths, "panyaforge://brain/memories/markdown").unwrap();
        let md_sec_text = md_sec_res["contents"][0]["text"].as_str().unwrap();
        assert!(!md_sec_text.contains(openai_key));
        assert!(!md_sec_text.contains(gh_token));
        assert!(md_sec_text.contains("[REDACTED]"));

        let doc_sec_res = read_resource(&paths, "panyaforge://brain/document/doc-secret").unwrap();
        let doc_sec_text = doc_sec_res["contents"][0]["text"].as_str().unwrap();
        assert!(!doc_sec_text.contains("SuperSecretPass99"));
        assert!(doc_sec_text.contains("[REDACTED]"));

        let ent_sec_res = read_resource(&paths, "panyaforge://brain/entity/SecretNode").unwrap();
        let ent_sec_text = ent_sec_res["contents"][0]["text"].as_str().unwrap();
        assert!(!ent_sec_text.contains("AbCdEfGhIjKlMnOpQrStUvWxYz012345"));
        assert!(!ent_sec_text.contains(gh_token));
        assert!(ent_sec_text.contains("[REDACTED]"));

        let mermaid_sec_res = read_resource(&paths, "panyaforge://brain/graph/mermaid").unwrap();
        let mermaid_sec_text = mermaid_sec_res["contents"][0]["text"].as_str().unwrap();
        assert!(!mermaid_sec_text.contains(gh_token));
        assert!(mermaid_sec_text.contains("[REDACTED]"));

        let err_uri = format!("panyaforge://brain/entity/{openai_key}");
        let err_msg = read_resource(&paths, &err_uri).unwrap_err();
        assert!(!err_msg.contains(openai_key));
        assert!(err_msg.contains("[REDACTED]"));
    }

    #[test]
    fn test_read_new_phase23_static_resources() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        brain::remember(
            &paths,
            RememberRequest {
                content: "Always run clippy with -D warnings before merging Rust PRs.".to_string(),
                title: Some("Clippy Standing Rule".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                tags: vec!["standing_rule".to_string(), "rust".to_string()],
                source_agent: Some("claude-code".to_string()),
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let openai_key = concat!("sk-", "projDraftSecretKey1234567890abcdef");
        let draft = LearningDraft {
            id: "draft-rule-1".to_string(),
            key: "key-rule-1".to_string(),
            kind: DraftKind::Rule,
            title: "Never hardcode API keys".to_string(),
            content: format!("Avoid storing {openai_key} in repository files."),
            scope: "work".to_string(),
            source: "claude-code:sess-1".to_string(),
            quote: "Never hardcode API keys in code".to_string(),
            folder: Some("/tmp/demo".to_string()),
            created_at: "2026-12-26T12:00:00Z".to_string(),
        };
        let draft_jsonl = format!("{}\n", serde_json::to_string(&draft).unwrap());
        atomic_write(&paths.drafts_file(), draft_jsonl.as_bytes()).unwrap();

        // 1. panyaforge://brain/start
        let start_res = read_resource(&paths, "panyaforge://brain/start").unwrap();
        let start_json = parse_json_content(&start_res, "panyaforge://brain/start");
        let rules = start_json["standing_rules"]
            .as_array()
            .expect("standing_rules must be array");
        assert!(!rules.is_empty());
        assert!(rules.iter().any(|r| r["title"] == "Clippy Standing Rule"));
        assert_eq!(start_json["pending_drafts_count"], 1);
        assert!(!start_json["rendered_markdown"]
            .as_str()
            .unwrap_or_default()
            .is_empty());

        // 2. panyaforge://brain/drafts (with secret redaction)
        let drafts_res = read_resource(&paths, "panyaforge://brain/drafts").unwrap();
        let drafts_text = drafts_res["contents"][0]["text"].as_str().unwrap();
        assert!(!drafts_text.contains(openai_key));
        assert!(drafts_text.contains("[REDACTED]"));
        let drafts_json = parse_json_content(&drafts_res, "panyaforge://brain/drafts");
        assert_eq!(drafts_json["count"], 1);
        assert_eq!(drafts_json["total"], 1);
        assert_eq!(drafts_json["truncated"], false);
        assert_eq!(drafts_json["drafts"][0]["id"], "draft-rule-1");
        assert_eq!(drafts_json["drafts"][0]["kind"], "rule");

        // 3. panyaforge://corpus/catalog
        let catalog_res = read_resource(&paths, "panyaforge://corpus/catalog").unwrap();
        let catalog_json = parse_json_content(&catalog_res, "panyaforge://corpus/catalog");
        assert!(catalog_json["available"].is_boolean());
        assert!(catalog_json["catalog_dir"].is_string());
        assert!(catalog_json["tools"].is_object());
        assert!(catalog_json["catalog"].is_object());
    }

    #[test]
    fn test_read_resource_scoped_guest_isolation_and_forbidden_admin() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Seed memories across two namespaces ("work" and "secret")
        brain::remember(
            &paths,
            RememberRequest {
                content: "Always enforce fail-closed scope filters in work services.".to_string(),
                title: Some("Work Standing Rule".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                tags: vec!["standing_rule".to_string()],
                source_agent: Some("claude-code".to_string()),
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        brain::remember(
            &paths,
            RememberRequest {
                content: "SECRET_ALPHA_999 confidential roadmap rule.".to_string(),
                title: Some("Secret Standing Rule".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("secret".to_string()),
                tags: vec!["standing_rule".to_string()],
                source_agent: Some("codex".to_string()),
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        // Seed pending draft (admin-only)
        let draft = LearningDraft {
            id: "draft-admin-1".to_string(),
            key: "key-admin-1".to_string(),
            kind: DraftKind::Lesson,
            title: "Admin-only pending draft".to_string(),
            content: "SECRET_DRAFT_ONLY content".to_string(),
            scope: "work".to_string(),
            source: "codex:sess-admin".to_string(),
            quote: "Keep drafts admin-only".to_string(),
            folder: None,
            created_at: "2026-12-26T12:00:00Z".to_string(),
        };
        let draft_jsonl = format!("{}\n", serde_json::to_string(&draft).unwrap());
        atomic_write(&paths.drafts_file(), draft_jsonl.as_bytes()).unwrap();

        // Seed multi-agent blackboard entries across "work" and "secret" scopes
        brain::post_blackboard(
            &paths,
            BlackboardPostRequest {
                scope: Some("work".to_string()),
                agent: Some("claude-code".to_string()),
                kind: Some(BlackboardKind::TaskClaim),
                title: "Work Blackboard Claim".to_string(),
                content: "Auditing work scoped endpoints.".to_string(),
                tags: vec!["work".to_string()],
                ttl_minutes: Some(120),
            },
        )
        .unwrap();
        let resolved_work = brain::post_blackboard(
            &paths,
            BlackboardPostRequest {
                scope: Some("work".to_string()),
                agent: Some("codex".to_string()),
                kind: Some(BlackboardKind::Warning),
                title: "Resolved Work Warning".to_string(),
                content: "Already fixed warning should not appear in active resource.".to_string(),
                tags: vec!["work".to_string()],
                ttl_minutes: Some(120),
            },
        )
        .unwrap();
        brain::resolve_blackboard_entry(&paths, &resolved_work.id, Some("codex"), None).unwrap();
        brain::post_blackboard(
            &paths,
            BlackboardPostRequest {
                scope: Some("secret".to_string()),
                agent: Some("codex".to_string()),
                kind: Some(BlackboardKind::Warning),
                title: "Secret Blackboard Entry".to_string(),
                content: "SECRET_ALPHA_999 private agent coordination note.".to_string(),
                tags: vec!["secret".to_string()],
                ttl_minutes: Some(120),
            },
        )
        .unwrap();

        // Seed documents across "work" and "secret"
        let docs = [
            BrainDocument {
                id: "doc-work-1".to_string(),
                title: "Work Architecture".to_string(),
                content: "WorkHub routes Hybrid RAG queries safely.".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "work".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/work.md".to_string()),
                tags: vec!["work".to_string()],
                wikilinks: Vec::new(),
                symbols: Vec::new(),
                created_at: "2026-12-25T10:00:00Z".to_string(),
                updated_at: "2026-12-26T08:00:00Z".to_string(),
                content_hash: "hash-doc-work-1".to_string(),
                metadata: BTreeMap::new(),
            },
            BrainDocument {
                id: "doc-secret-1".to_string(),
                title: "Secret Blueprint".to_string(),
                content: "SECRET_ALPHA_999 SecretVault private blueprint.".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "secret".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/secret.md".to_string()),
                tags: vec!["secret".to_string()],
                wikilinks: Vec::new(),
                symbols: Vec::new(),
                created_at: "2026-12-25T10:00:00Z".to_string(),
                updated_at: "2026-12-26T08:00:00Z".to_string(),
                content_hash: "hash-doc-secret-1".to_string(),
                metadata: BTreeMap::new(),
            },
        ];
        let mut docs_jsonl = String::new();
        for doc in &docs {
            docs_jsonl.push_str(&serde_json::to_string(doc).unwrap());
            docs_jsonl.push('\n');
        }
        atomic_write(&documents_file(&paths), docs_jsonl.as_bytes()).unwrap();

        // Seed chunks so work and secret chunks have overlapping vocabulary (tests similar_chunks scoping)
        let chunks = [
            BrainChunk {
                id: "chk-work-1".to_string(),
                doc_id: "doc-work-1".to_string(),
                doc_title: "Work Architecture".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "work".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/work.md".to_string()),
                section: "Overview".to_string(),
                chunk_index: 0,
                total_chunks: 2,
                text: "Hybrid Rust vector retrieval WorkHub routes queries safely.".to_string(),
                token_estimate: 10,
                char_start: 0,
                char_end: 60,
                tags: vec!["work".to_string()],
                created_at: "2026-12-25T10:00:00Z".to_string(),
                content_hash: "chk-hash-w1".to_string(),
            },
            BrainChunk {
                id: "chk-work-2".to_string(),
                doc_id: "doc-work-1".to_string(),
                doc_title: "Work Architecture".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "work".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/work.md".to_string()),
                section: "Details".to_string(),
                chunk_index: 1,
                total_chunks: 2,
                text: "Hybrid Rust vector retrieval WorkHub query routing details.".to_string(),
                token_estimate: 10,
                char_start: 61,
                char_end: 120,
                tags: vec!["work".to_string()],
                created_at: "2026-12-25T10:01:00Z".to_string(),
                content_hash: "chk-hash-w2".to_string(),
            },
            BrainChunk {
                id: "chk-secret-1".to_string(),
                doc_id: "doc-secret-1".to_string(),
                doc_title: "Secret Blueprint".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "secret".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/secret.md".to_string()),
                section: "Confidential".to_string(),
                chunk_index: 0,
                total_chunks: 1,
                text: "Hybrid Rust vector retrieval SecretVault SECRET_ALPHA_999 queries."
                    .to_string(),
                token_estimate: 10,
                char_start: 0,
                char_end: 66,
                tags: vec!["secret".to_string()],
                created_at: "2026-12-25T10:02:00Z".to_string(),
                content_hash: "chk-hash-s1".to_string(),
            },
        ];
        let mut chunks_jsonl = String::new();
        for chunk in &chunks {
            chunks_jsonl.push_str(&serde_json::to_string(chunk).unwrap());
            chunks_jsonl.push('\n');
        }
        atomic_write(&chunks_file(&paths), chunks_jsonl.as_bytes()).unwrap();

        // Seed Knowledge Graph snapshot with isolated work & secret communities
        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-26T10:00:00Z".to_string(),
            entities: vec![
                GraphEntity {
                    id: "ent-work-hub".to_string(),
                    name: "WorkHub".to_string(),
                    canonical_key: "project:workhub".to_string(),
                    entity_type: EntityType::Project,
                    aliases: vec!["WorkHub".to_string()],
                    description: "Work namespace hub".to_string(),
                    namespaces: vec!["work".to_string()],
                    source_doc_ids: vec!["doc-work-1".to_string()],
                    source_chunk_ids: vec!["chk-work-1".to_string()],
                    mention_count: 3,
                    degree: 1,
                    pagerank: 0.5,
                    community_id: Some(1),
                    first_seen: "2026-12-25T00:00:00Z".to_string(),
                    last_seen: "2026-12-26T10:00:00Z".to_string(),
                },
                GraphEntity {
                    id: "ent-work-api".to_string(),
                    name: "WorkAPI".to_string(),
                    canonical_key: "service:workapi".to_string(),
                    entity_type: EntityType::Tool,
                    aliases: Vec::new(),
                    description: "Work API service".to_string(),
                    namespaces: vec!["work".to_string()],
                    source_doc_ids: vec!["doc-work-1".to_string()],
                    source_chunk_ids: vec!["chk-work-2".to_string()],
                    mention_count: 2,
                    degree: 1,
                    pagerank: 0.3,
                    community_id: Some(1),
                    first_seen: "2026-12-25T00:00:00Z".to_string(),
                    last_seen: "2026-12-26T10:00:00Z".to_string(),
                },
                GraphEntity {
                    id: "ent-secret-vault".to_string(),
                    name: "SecretVault".to_string(),
                    canonical_key: "project:secretvault".to_string(),
                    entity_type: EntityType::Project,
                    aliases: vec!["SecretVault".to_string()],
                    description: "SECRET_ALPHA_999 private vault".to_string(),
                    namespaces: vec!["secret".to_string()],
                    source_doc_ids: vec!["doc-secret-1".to_string()],
                    source_chunk_ids: vec!["chk-secret-1".to_string()],
                    mention_count: 4,
                    degree: 0,
                    pagerank: 0.2,
                    community_id: Some(2),
                    first_seen: "2026-12-25T00:00:00Z".to_string(),
                    last_seen: "2026-12-26T10:00:00Z".to_string(),
                },
            ],
            edges: vec![GraphEdge {
                id: "edge-work-1".to_string(),
                source_id: "ent-work-hub".to_string(),
                target_id: "ent-work-api".to_string(),
                relation: "routes_to".to_string(),
                weight: 2.0,
                evidence: vec!["WorkHub routes_to WorkAPI".to_string()],
                source_chunk_ids: vec!["chk-work-1".to_string()],
                first_seen: "2026-12-25T00:00:00Z".to_string(),
                last_seen: "2026-12-26T10:00:00Z".to_string(),
            }],
            claims: vec![GraphClaim {
                id: "claim-work-1".to_string(),
                subject_id: "ent-work-hub".to_string(),
                predicate: "routes".to_string(),
                object_text: "Hybrid RAG queries".to_string(),
                confidence: 0.9,
                source_chunk_id: "chk-work-1".to_string(),
                timestamp: "2026-12-26T08:00:00Z".to_string(),
            }],
            communities: vec![
                GraphCommunity {
                    id: 1,
                    level: 0,
                    title: "Work Cluster".to_string(),
                    summary_en: "Work services and routing.".to_string(),
                    summary_th: "กลุ่มงานหลัก".to_string(),
                    entity_ids: vec!["ent-work-hub".to_string(), "ent-work-api".to_string()],
                    top_entities: vec!["WorkHub".to_string(), "WorkAPI".to_string()],
                    top_relations: vec!["routes_to".to_string()],
                    key_findings: vec!["Scoped to work".to_string()],
                    density: 1.0,
                    rank_score: 0.9,
                },
                GraphCommunity {
                    id: 2,
                    level: 0,
                    title: "Secret Cluster".to_string(),
                    summary_en: "SECRET_ALPHA_999 private cluster.".to_string(),
                    summary_th: "กลุ่มลับ".to_string(),
                    entity_ids: vec!["ent-secret-vault".to_string()],
                    top_entities: vec!["SecretVault".to_string()],
                    top_relations: Vec::new(),
                    key_findings: vec!["Confidential".to_string()],
                    density: 0.5,
                    rank_score: 0.8,
                },
            ],
        };
        graph::save_graph(&paths, &snapshot).unwrap();

        let guest_work = AuthContext::Guest {
            token_id: "tok-work-1".to_string(),
            label: "work-reader".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_empty = AuthContext::Guest {
            token_id: "tok-empty-1".to_string(),
            label: "empty-reader".to_string(),
            scopes: Vec::new(),
            permission: TokenPermission::ReadOnly,
        };

        // 1. Master & LocalOpen can read admin-only resources
        let admin_only_uris = [
            "panyaforge://brain/drafts",
            "panyaforge://brain/profile",
            "panyaforge://brain/recent",
            "panyaforge://brain/graph/summary",
            "panyaforge://brain/graph/health",
            "panyaforge://brain/graph/bridges",
            "panyaforge://brain/memory-stats",
            "panyaforge://brain/conflicts",
            "panyaforge://brain/readiness",
        ];
        for uri in admin_only_uris {
            assert!(
                read_resource_scoped(&paths, uri, &AuthContext::Master).is_ok(),
                "Master must be allowed to read {uri}"
            );
            let guest_err = read_resource_scoped(&paths, uri, &guest_work).unwrap_err();
            assert!(
                guest_err.contains("forbidden") && guest_err.contains("master or local access"),
                "Guest must be forbidden from {uri}, got: {guest_err}"
            );
        }

        // 2. Scoped static resources for guest ("work")
        let overview = parse_json_content(
            &read_resource_scoped(&paths, "panyaforge://brain/overview", &guest_work).unwrap(),
            "panyaforge://brain/overview",
        );
        assert_eq!(overview["memories_count"], 1);
        assert_eq!(overview["documents_count"], 1);
        assert_eq!(overview["graph_entities"], 2);
        assert_eq!(overview["graph_communities"], 1);

        let start_res =
            read_resource_scoped(&paths, "panyaforge://brain/start", &guest_work).unwrap();
        let start_text = start_res["contents"][0]["text"].as_str().unwrap();
        assert!(!start_text.contains("SECRET_ALPHA_999"));
        let start_json = parse_json_content(&start_res, "panyaforge://brain/start");
        let start_rules = start_json["standing_rules"].as_array().unwrap();
        assert_eq!(start_rules.len(), 1);
        assert_eq!(start_rules[0]["title"], "Work Standing Rule");

        let mem_res =
            read_resource_scoped(&paths, "panyaforge://brain/memories", &guest_work).unwrap();
        let mem_text = mem_res["contents"][0]["text"].as_str().unwrap();
        assert!(!mem_text.contains("SECRET_ALPHA_999"));
        let mem_json = parse_json_content(&mem_res, "panyaforge://brain/memories");
        assert_eq!(mem_json["count"], 1);
        assert_eq!(mem_json["memories"][0]["namespace"], "work");

        let md_res =
            read_resource_scoped(&paths, "panyaforge://brain/memories/markdown", &guest_work)
                .unwrap();
        let md_text = md_res["contents"][0]["text"].as_str().unwrap();
        assert!(md_text.contains("Work Standing Rule"));
        assert!(!md_text.contains("SECRET_ALPHA_999"));

        let mermaid_res =
            read_resource_scoped(&paths, "panyaforge://brain/graph/mermaid", &guest_work).unwrap();
        let mermaid_text = mermaid_res["contents"][0]["text"].as_str().unwrap();
        assert!(mermaid_text.contains("WorkHub"));
        assert!(!mermaid_text.contains("SecretVault"));

        // Public corpus catalog summary is allowed for guest tokens
        let catalog_res =
            read_resource_scoped(&paths, "panyaforge://corpus/catalog", &guest_work).unwrap();
        let catalog_json = parse_json_content(&catalog_res, "panyaforge://corpus/catalog");
        assert!(catalog_json["available"].is_boolean());

        // Scoped multi-agent blackboard: Master sees both active scopes; guest sees only "work"
        let bb_master = parse_json_content(
            &read_resource_scoped(&paths, "panyaforge://brain/blackboard", &AuthContext::Master)
                .unwrap(),
            "panyaforge://brain/blackboard",
        );
        assert_eq!(bb_master["count"], 2);
        assert_eq!(bb_master["entries"].as_array().unwrap().len(), 2);

        let bb_guest_res =
            read_resource_scoped(&paths, "panyaforge://brain/blackboard", &guest_work).unwrap();
        let bb_guest_text = bb_guest_res["contents"][0]["text"].as_str().unwrap();
        assert!(!bb_guest_text.contains("SECRET_ALPHA_999"));
        assert!(!bb_guest_text.contains("Secret Blackboard Entry"));
        assert!(!bb_guest_text.contains("Resolved Work Warning"));
        let bb_guest = parse_json_content(&bb_guest_res, "panyaforge://brain/blackboard");
        assert_eq!(bb_guest["count"], 1);
        let bb_guest_entries = bb_guest["entries"].as_array().unwrap();
        assert_eq!(bb_guest_entries.len(), 1);
        assert_eq!(bb_guest_entries[0]["scope"], "work");
        assert_eq!(bb_guest_entries[0]["title"], "Work Blackboard Claim");

        // Scoped bi-temporal contradictions: Master sees full graph; guest sees only "work"
        let contra_master = parse_json_content(
            &read_resource_scoped(
                &paths,
                "panyaforge://brain/contradictions",
                &AuthContext::Master,
            )
            .unwrap(),
            "panyaforge://brain/contradictions",
        );
        assert!(contra_master.is_object());

        let contra_guest_res =
            read_resource_scoped(&paths, "panyaforge://brain/contradictions", &guest_work)
                .unwrap();
        let contra_guest_text = contra_guest_res["contents"][0]["text"].as_str().unwrap();
        assert!(!contra_guest_text.contains("SECRET_ALPHA_999"));
        assert!(!contra_guest_text.contains("SecretVault"));
        assert!(!contra_guest_text.contains("ent-secret-vault"));
        let contra_guest =
            parse_json_content(&contra_guest_res, "panyaforge://brain/contradictions");
        assert!(contra_guest.is_object());

        // Scoped mined procedural skills: Master and guest both allowed, guest isolated to "work"
        let skills_master = parse_json_content(
            &read_resource_scoped(&paths, "panyaforge://brain/skills", &AuthContext::Master)
                .unwrap(),
            "panyaforge://brain/skills",
        );
        let skills_master_arr = skills_master["skills"].as_array().unwrap();
        assert_eq!(skills_master["count"], skills_master_arr.len());

        let skills_guest_res =
            read_resource_scoped(&paths, "panyaforge://brain/skills", &guest_work).unwrap();
        let skills_guest_text = skills_guest_res["contents"][0]["text"].as_str().unwrap();
        assert!(!skills_guest_text.contains("SECRET_ALPHA_999"));
        assert!(!skills_guest_text.contains("Secret Standing Rule"));
        let skills_guest = parse_json_content(&skills_guest_res, "panyaforge://brain/skills");
        let skills_guest_arr = skills_guest["skills"].as_array().unwrap();
        assert_eq!(skills_guest["count"], skills_guest_arr.len());

        // Scoped RAPTOR summary: Master & guest both allowed on empty store (never writes)
        let raptor_guest = parse_json_content(
            &read_resource_scoped(&paths, "panyaforge://brain/raptor/summary", &guest_work)
                .unwrap(),
            "panyaforge://brain/raptor/summary",
        );
        assert_eq!(raptor_guest["level1_count"], 0);
        assert_eq!(raptor_guest["level2_count"], 0);
        assert!(raptor_guest["nodes"].as_array().unwrap().is_empty());
        assert!(!rag::raptor_tree_path(&paths).exists());

        // Scoped causal decision-lineage timeline: Master & guest both allowed, guest isolated to "work"
        let decisions_master = parse_json_content(
            &read_resource_scoped(&paths, "panyaforge://brain/decisions", &AuthContext::Master)
                .unwrap(),
            "panyaforge://brain/decisions",
        );
        let decisions_master_arr = decisions_master["decisions"].as_array().unwrap();
        assert_eq!(decisions_master["count"], decisions_master_arr.len());

        let decisions_guest_res =
            read_resource_scoped(&paths, "panyaforge://brain/decisions", &guest_work).unwrap();
        let decisions_guest_text = decisions_guest_res["contents"][0]["text"].as_str().unwrap();
        assert!(!decisions_guest_text.contains("SECRET_ALPHA_999"));
        assert!(!decisions_guest_text.contains("Secret Standing Rule"));
        let decisions_guest =
            parse_json_content(&decisions_guest_res, "panyaforge://brain/decisions");
        let decisions_guest_arr = decisions_guest["decisions"].as_array().unwrap();
        assert_eq!(decisions_guest["count"], decisions_guest_arr.len());

        // Scoped self-improving flywheel ledger: Master & guest both allowed on empty ledger
        let flywheel_master = parse_json_content(
            &read_resource_scoped(
                &paths,
                "panyaforge://brain/flywheel/ledger",
                &AuthContext::Master,
            )
            .unwrap(),
            "panyaforge://brain/flywheel/ledger",
        );
        assert_eq!(flywheel_master["uri"], "panyaforge://brain/flywheel/ledger");
        assert_eq!(flywheel_master["ledger_count"], 0);
        assert!(flywheel_master["entries"].as_array().unwrap().is_empty());

        let flywheel_guest = parse_json_content(
            &read_resource_scoped(&paths, "panyaforge://brain/flywheel/ledger", &guest_work)
                .unwrap(),
            "panyaforge://brain/flywheel/ledger",
        );
        assert_eq!(flywheel_guest["uri"], "panyaforge://brain/flywheel/ledger");
        assert_eq!(flywheel_guest["ledger_count"], 0);
        assert!(flywheel_guest["entries"].as_array().unwrap().is_empty());

        // Scoped Beyond-Paper benchmark report: Master & scoped guest allowed on empty store
        let bench_master = parse_json_content(
            &read_resource_scoped(
                &paths,
                "panyaforge://brain/benchmark/latest",
                &AuthContext::Master,
            )
            .unwrap(),
            "panyaforge://brain/benchmark/latest",
        );
        assert_eq!(bench_master["uri"], "panyaforge://brain/benchmark/latest");
        assert_eq!(bench_master["has_report"], false);
        assert!(bench_master["report"].is_null());

        let bench_guest = parse_json_content(
            &read_resource_scoped(&paths, "panyaforge://brain/benchmark/latest", &guest_work)
                .unwrap(),
            "panyaforge://brain/benchmark/latest",
        );
        assert_eq!(bench_guest["uri"], "panyaforge://brain/benchmark/latest");
        assert_eq!(bench_guest["has_report"], false);
        assert!(bench_guest["report"].is_null());

        // Scoped Adaptive Context Budget Profiles: Master & scoped guest allowed
        let budget_master = parse_json_content(
            &read_resource_scoped(
                &paths,
                "panyaforge://brain/budget/profiles",
                &AuthContext::Master,
            )
            .unwrap(),
            "panyaforge://brain/budget/profiles",
        );
        assert_eq!(budget_master["uri"], "panyaforge://brain/budget/profiles");
        assert_eq!(budget_master["profiles"].as_array().unwrap().len(), 4);

        let budget_guest = parse_json_content(
            &read_resource_scoped(&paths, "panyaforge://brain/budget/profiles", &guest_work)
                .unwrap(),
            "panyaforge://brain/budget/profiles",
        );
        assert_eq!(budget_guest["uri"], "panyaforge://brain/budget/profiles");
        assert_eq!(budget_guest["profiles"].as_array().unwrap().len(), 4);

        // Scoped Code Coupling Hotspots: Master gets report; scoped guest gets restricted empty payload
        let hotspots_master = parse_json_content(
            &read_resource_scoped(
                &paths,
                "panyaforge://brain/code/hotspots",
                &AuthContext::Master,
            )
            .unwrap(),
            "panyaforge://brain/code/hotspots",
        );
        assert_eq!(hotspots_master["uri"], "panyaforge://brain/code/hotspots");
        assert_eq!(hotspots_master["restricted"], false);
        assert!(hotspots_master["report"].is_object());

        let hotspots_guest = parse_json_content(
            &read_resource_scoped(&paths, "panyaforge://brain/code/hotspots", &guest_work)
                .unwrap(),
            "panyaforge://brain/code/hotspots",
        );
        assert_eq!(hotspots_guest["uri"], "panyaforge://brain/code/hotspots");
        assert_eq!(hotspots_guest["restricted"], true);
        assert!(hotspots_guest["hotspots"].as_array().unwrap().is_empty());
        assert!(hotspots_guest["circular_dependencies"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(hotspots_guest.get("report").is_none());

        // Scoped Guardrail Rules: Master sees both namespaces; guest ("work") sees only "work"
        let guardrails_master = parse_json_content(
            &read_resource_scoped(
                &paths,
                "panyaforge://brain/guardrails/rules",
                &AuthContext::Master,
            )
            .unwrap(),
            "panyaforge://brain/guardrails/rules",
        );
        assert_eq!(
            guardrails_master["uri"],
            "panyaforge://brain/guardrails/rules"
        );
        assert_eq!(guardrails_master["rules_count"], 2);
        assert_eq!(guardrails_master["rules"].as_array().unwrap().len(), 2);

        let guardrails_guest_res = read_resource_scoped(
            &paths,
            "panyaforge://brain/guardrails/rules",
            &guest_work,
        )
        .unwrap();
        let guardrails_guest_text = guardrails_guest_res["contents"][0]["text"].as_str().unwrap();
        assert!(!guardrails_guest_text.contains("SECRET_ALPHA_999"));
        assert!(!guardrails_guest_text.contains("Secret Standing Rule"));
        let guardrails_guest = parse_json_content(
            &guardrails_guest_res,
            "panyaforge://brain/guardrails/rules",
        );
        assert_eq!(
            guardrails_guest["uri"],
            "panyaforge://brain/guardrails/rules"
        );
        assert_eq!(guardrails_guest["rules_count"], 1);
        assert_eq!(guardrails_guest["rules"][0]["namespace"], "work");
        assert_eq!(guardrails_guest["rules"][0]["title"], "Work Standing Rule");

        // Scoped Recurring Workflows: Master & guest ("work") allowed, guest isolated from "secret"
        let workflows_master = parse_json_content(
            &read_resource_scoped(
                &paths,
                "panyaforge://brain/workflows",
                &AuthContext::Master,
            )
            .unwrap(),
            "panyaforge://brain/workflows",
        );
        assert_eq!(workflows_master["uri"], "panyaforge://brain/workflows");
        assert!(workflows_master["report"].is_object());

        let workflows_guest_res =
            read_resource_scoped(&paths, "panyaforge://brain/workflows", &guest_work).unwrap();
        let workflows_guest_text = workflows_guest_res["contents"][0]["text"].as_str().unwrap();
        assert!(!workflows_guest_text.contains("SECRET_ALPHA_999"));
        assert!(!workflows_guest_text.contains("Secret Standing Rule"));
        let workflows_guest =
            parse_json_content(&workflows_guest_res, "panyaforge://brain/workflows");
        assert_eq!(workflows_guest["uri"], "panyaforge://brain/workflows");
        assert!(workflows_guest["report"].is_object());

        // Scoped Knowledge Gaps: Master & guest ("work") allowed, guest isolated from "secret"
        let gaps_master = parse_json_content(
            &read_resource_scoped(&paths, "panyaforge://brain/gaps", &AuthContext::Master)
                .unwrap(),
            "panyaforge://brain/gaps",
        );
        assert_eq!(gaps_master["uri"], "panyaforge://brain/gaps");
        assert!(gaps_master["report"].is_object());

        let gaps_guest_res =
            read_resource_scoped(&paths, "panyaforge://brain/gaps", &guest_work).unwrap();
        let gaps_guest_text = gaps_guest_res["contents"][0]["text"].as_str().unwrap();
        assert!(!gaps_guest_text.contains("SECRET_ALPHA_999"));
        assert!(!gaps_guest_text.contains("Secret Standing Rule"));
        let gaps_guest = parse_json_content(&gaps_guest_res, "panyaforge://brain/gaps");
        assert_eq!(gaps_guest["uri"], "panyaforge://brain/gaps");
        assert!(gaps_guest["report"].is_object());

        // 3. Scoped dynamic resources for guest ("work")
        let ns_ok = parse_json_content(
            &read_resource_scoped(&paths, "panyaforge://brain/memories/work", &guest_work).unwrap(),
            "panyaforge://brain/memories/work",
        );
        assert_eq!(ns_ok["count"], 1);
        let ns_denied =
            read_resource_scoped(&paths, "panyaforge://brain/memories/secret", &guest_work)
                .unwrap_err();
        assert!(ns_denied.contains("forbidden"), "unexpected err: {ns_denied}");

        let doc_ok = parse_json_content(
            &read_resource_scoped(&paths, "panyaforge://brain/document/doc-work-1", &guest_work)
                .unwrap(),
            "panyaforge://brain/document/doc-work-1",
        );
        assert_eq!(doc_ok["id"], "doc-work-1");
        let doc_denied =
            read_resource_scoped(&paths, "panyaforge://brain/document/doc-secret-1", &guest_work)
                .unwrap_err();
        assert!(doc_denied.contains("forbidden"), "unexpected err: {doc_denied}");

        let ent_ok = parse_json_content(
            &read_resource_scoped(&paths, "panyaforge://brain/entity/WorkHub", &guest_work)
                .unwrap(),
            "panyaforge://brain/entity/WorkHub",
        );
        assert_eq!(ent_ok["entity"]["id"], "ent-work-hub");
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/entity/SecretVault", &guest_work)
                .is_err()
        );

        let comm_ok = parse_json_content(
            &read_resource_scoped(&paths, "panyaforge://brain/community/1", &guest_work).unwrap(),
            "panyaforge://brain/community/1",
        );
        assert_eq!(comm_ok["id"], 1);
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/community/2", &guest_work).is_err()
        );

        let sim_ok = parse_json_content(
            &read_resource_scoped(&paths, "panyaforge://brain/similar/chk-work-1", &guest_work)
                .unwrap(),
            "panyaforge://brain/similar/chk-work-1",
        );
        let sim_hits = sim_ok["similar"].as_array().unwrap();
        assert!(!sim_hits.is_empty());
        assert!(sim_hits.iter().all(|h| h["chunk"]["namespace"] == "work"));
        assert!(!sim_hits.iter().any(|h| h["chunk"]["id"] == "chk-secret-1"));
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/similar/chk-secret-1", &guest_work)
                .is_err()
        );

        // 4. Fail-closed behavior for guest token with empty scopes
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/overview", &guest_empty)
                .unwrap_err()
                .contains("forbidden")
        );
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/memories/work", &guest_empty)
                .unwrap_err()
                .contains("forbidden")
        );
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/document/doc-work-1", &guest_empty)
                .unwrap_err()
                .contains("forbidden")
        );
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/blackboard", &guest_empty)
                .unwrap_err()
                .contains("forbidden")
        );
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/contradictions", &guest_empty)
                .unwrap_err()
                .contains("forbidden")
        );
        match read_resource_scoped(&paths, "panyaforge://brain/skills", &guest_empty) {
            Ok(res) => {
                let text = res["contents"][0]["text"].as_str().unwrap();
                assert!(!text.contains("SECRET_ALPHA_999"));
                assert!(!text.contains("Work Standing Rule"));
                let json_val = parse_json_content(&res, "panyaforge://brain/skills");
                assert_eq!(json_val["count"], 0);
                assert!(json_val["skills"].as_array().unwrap().is_empty());
            }
            Err(err) => {
                assert!(err.contains("forbidden"), "unexpected err: {err}");
            }
        }
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/raptor/summary", &guest_empty)
                .unwrap_err()
                .contains("forbidden")
        );
        match read_resource_scoped(&paths, "panyaforge://brain/decisions", &guest_empty) {
            Ok(res) => {
                let text = res["contents"][0]["text"].as_str().unwrap();
                assert!(!text.contains("SECRET_ALPHA_999"));
                assert!(!text.contains("Work Standing Rule"));
                let json_val = parse_json_content(&res, "panyaforge://brain/decisions");
                assert_eq!(json_val["count"], 0);
                assert!(json_val["decisions"].as_array().unwrap().is_empty());
            }
            Err(err) => {
                assert!(err.contains("forbidden"), "unexpected err: {err}");
            }
        }
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/flywheel/ledger", &guest_empty)
                .unwrap_err()
                .contains("forbidden")
        );
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/benchmark/latest", &guest_empty)
                .unwrap_err()
                .contains("forbidden")
        );
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/budget/profiles", &guest_empty)
                .unwrap_err()
                .contains("forbidden")
        );
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/code/hotspots", &guest_empty)
                .unwrap_err()
                .contains("forbidden")
        );
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/guardrails/rules", &guest_empty)
                .unwrap_err()
                .contains("forbidden")
        );
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/workflows", &guest_empty)
                .unwrap_err()
                .contains("forbidden")
        );
        assert!(
            read_resource_scoped(&paths, "panyaforge://brain/gaps", &guest_empty)
                .unwrap_err()
                .contains("forbidden")
        );
    }

    #[test]
    fn test_read_phase26_contradictions_and_skills_guest_isolation() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Seed procedural and bug-fix memories in "work" and "secret" namespaces
        for (ns, prefix) in [("work", "WORK_PLAYBOOK"), ("secret", "SECRET_SKILL_999")] {
            for (idx, (kind, title, content)) in [
                (
                    MemoryKind::Procedural,
                    format!("{prefix} Deploy Checklist"),
                    format!(
                        "{prefix} step 1: run cargo clippy --all-targets -- -D warnings and verify zero warnings before deploying."
                    ),
                ),
                (
                    MemoryKind::BugFix,
                    format!("{prefix} Migration Lock Fix"),
                    format!(
                        "{prefix} fix: always run cargo clippy --all-targets -- -D warnings and apply transactional lock timeout."
                    ),
                ),
                (
                    MemoryKind::Procedural,
                    format!("{prefix} Rollback Playbook"),
                    format!(
                        "{prefix} rollback: run cargo clippy --all-targets -- -D warnings and restore last verified snapshot."
                    ),
                ),
            ]
            .into_iter()
            .enumerate()
            {
                brain::remember(
                    &paths,
                    RememberRequest {
                        content,
                        title: Some(title),
                        kind: Some(kind),
                        namespace: Some(ns.to_string()),
                        tags: vec![
                            "rust".to_string(),
                            "deploy".to_string(),
                            format!("step-{idx}"),
                        ],
                        source_agent: Some("claude-code".to_string()),
                        pinned: idx == 0,
                        ..RememberRequest::default()
                    },
                )
                .unwrap();
            }
        }

        // Seed chunks and bi-temporal conflicting claims/edges across "work" and "secret"
        let chunks = [
            BrainChunk {
                id: "chk-w-old".to_string(),
                doc_id: "doc-w-1".to_string(),
                doc_title: "Work DB Choice".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "work".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/work-db.md".to_string()),
                section: "Storage".to_string(),
                chunk_index: 0,
                total_chunks: 1,
                text: "WorkService uses SQLite for local persistence.".to_string(),
                token_estimate: 8,
                char_start: 0,
                char_end: 47,
                tags: vec!["work".to_string()],
                created_at: "2026-10-01T00:00:00Z".to_string(),
                content_hash: "h-w-old".to_string(),
            },
            BrainChunk {
                id: "chk-w-new".to_string(),
                doc_id: "doc-w-2".to_string(),
                doc_title: "Work DB Migration".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "work".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/work-db-v2.md".to_string()),
                section: "Storage".to_string(),
                chunk_index: 0,
                total_chunks: 1,
                text: "WorkService uses PostgreSQL instead of SQLite.".to_string(),
                token_estimate: 8,
                char_start: 0,
                char_end: 46,
                tags: vec!["work".to_string()],
                created_at: "2026-12-20T00:00:00Z".to_string(),
                content_hash: "h-w-new".to_string(),
            },
            BrainChunk {
                id: "chk-s-old".to_string(),
                doc_id: "doc-s-1".to_string(),
                doc_title: "Secret Vault Choice".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "secret".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/secret-db.md".to_string()),
                section: "Confidential".to_string(),
                chunk_index: 0,
                total_chunks: 1,
                text: "SecretCore uses SECRET_CONTRADICTION_999 legacy key store.".to_string(),
                token_estimate: 8,
                char_start: 0,
                char_end: 58,
                tags: vec!["secret".to_string()],
                created_at: "2026-10-01T00:00:00Z".to_string(),
                content_hash: "h-s-old".to_string(),
            },
            BrainChunk {
                id: "chk-s-new".to_string(),
                doc_id: "doc-s-2".to_string(),
                doc_title: "Secret Vault Upgrade".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "secret".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/secret-db-v2.md".to_string()),
                section: "Confidential".to_string(),
                chunk_index: 0,
                total_chunks: 1,
                text: "SecretCore uses SECRET_CONTRADICTION_999 HSM vault.".to_string(),
                token_estimate: 8,
                char_start: 0,
                char_end: 51,
                tags: vec!["secret".to_string()],
                created_at: "2026-12-20T00:00:00Z".to_string(),
                content_hash: "h-s-new".to_string(),
            },
        ];
        let mut chunks_jsonl = String::new();
        for chunk in &chunks {
            chunks_jsonl.push_str(&serde_json::to_string(chunk).unwrap());
            chunks_jsonl.push('\n');
        }
        atomic_write(&chunks_file(&paths), chunks_jsonl.as_bytes()).unwrap();

        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-26T10:00:00Z".to_string(),
            entities: vec![
                GraphEntity {
                    id: "ent-w-svc".to_string(),
                    name: "WorkService".to_string(),
                    canonical_key: "project:workservice".to_string(),
                    entity_type: EntityType::Project,
                    aliases: Vec::new(),
                    description: "Work backend service".to_string(),
                    namespaces: vec!["work".to_string()],
                    source_doc_ids: vec!["doc-w-1".to_string(), "doc-w-2".to_string()],
                    source_chunk_ids: vec!["chk-w-old".to_string(), "chk-w-new".to_string()],
                    mention_count: 4,
                    degree: 2,
                    pagerank: 0.4,
                    community_id: Some(1),
                    first_seen: "2026-10-01T00:00:00Z".to_string(),
                    last_seen: "2026-12-20T00:00:00Z".to_string(),
                },
                GraphEntity {
                    id: "ent-w-sqlite".to_string(),
                    name: "SQLite".to_string(),
                    canonical_key: "tool:sqlite".to_string(),
                    entity_type: EntityType::Tool,
                    aliases: Vec::new(),
                    description: "Embedded SQL database".to_string(),
                    namespaces: vec!["work".to_string()],
                    source_doc_ids: vec!["doc-w-1".to_string()],
                    source_chunk_ids: vec!["chk-w-old".to_string()],
                    mention_count: 2,
                    degree: 1,
                    pagerank: 0.2,
                    community_id: Some(1),
                    first_seen: "2026-10-01T00:00:00Z".to_string(),
                    last_seen: "2026-10-01T00:00:00Z".to_string(),
                },
                GraphEntity {
                    id: "ent-w-pg".to_string(),
                    name: "PostgreSQL".to_string(),
                    canonical_key: "tool:postgresql".to_string(),
                    entity_type: EntityType::Tool,
                    aliases: Vec::new(),
                    description: "Primary relational database".to_string(),
                    namespaces: vec!["work".to_string()],
                    source_doc_ids: vec!["doc-w-2".to_string()],
                    source_chunk_ids: vec!["chk-w-new".to_string()],
                    mention_count: 2,
                    degree: 1,
                    pagerank: 0.2,
                    community_id: Some(1),
                    first_seen: "2026-12-20T00:00:00Z".to_string(),
                    last_seen: "2026-12-20T00:00:00Z".to_string(),
                },
                GraphEntity {
                    id: "ent-s-core".to_string(),
                    name: "SecretCore".to_string(),
                    canonical_key: "project:secretcore".to_string(),
                    entity_type: EntityType::Project,
                    aliases: Vec::new(),
                    description: "SECRET_CONTRADICTION_999 core".to_string(),
                    namespaces: vec!["secret".to_string()],
                    source_doc_ids: vec!["doc-s-1".to_string(), "doc-s-2".to_string()],
                    source_chunk_ids: vec!["chk-s-old".to_string(), "chk-s-new".to_string()],
                    mention_count: 4,
                    degree: 0,
                    pagerank: 0.2,
                    community_id: Some(2),
                    first_seen: "2026-10-01T00:00:00Z".to_string(),
                    last_seen: "2026-12-20T00:00:00Z".to_string(),
                },
            ],
            edges: vec![
                GraphEdge {
                    id: "edge-w-old".to_string(),
                    source_id: "ent-w-svc".to_string(),
                    target_id: "ent-w-sqlite".to_string(),
                    relation: "uses".to_string(),
                    weight: 1.0,
                    evidence: vec!["WorkService uses SQLite".to_string()],
                    source_chunk_ids: vec!["chk-w-old".to_string()],
                    first_seen: "2026-10-01T00:00:00Z".to_string(),
                    last_seen: "2026-10-01T00:00:00Z".to_string(),
                },
                GraphEdge {
                    id: "edge-w-new".to_string(),
                    source_id: "ent-w-svc".to_string(),
                    target_id: "ent-w-pg".to_string(),
                    relation: "uses".to_string(),
                    weight: 2.0,
                    evidence: vec!["WorkService uses PostgreSQL".to_string()],
                    source_chunk_ids: vec!["chk-w-new".to_string()],
                    first_seen: "2026-12-20T00:00:00Z".to_string(),
                    last_seen: "2026-12-20T00:00:00Z".to_string(),
                },
            ],
            claims: vec![
                GraphClaim {
                    id: "claim-w-old".to_string(),
                    subject_id: "ent-w-svc".to_string(),
                    predicate: "uses_database".to_string(),
                    object_text: "SQLite".to_string(),
                    confidence: 0.85,
                    source_chunk_id: "chk-w-old".to_string(),
                    timestamp: "2026-10-01T00:00:00Z".to_string(),
                },
                GraphClaim {
                    id: "claim-w-new".to_string(),
                    subject_id: "ent-w-svc".to_string(),
                    predicate: "uses_database".to_string(),
                    object_text: "PostgreSQL".to_string(),
                    confidence: 0.95,
                    source_chunk_id: "chk-w-new".to_string(),
                    timestamp: "2026-12-20T00:00:00Z".to_string(),
                },
                GraphClaim {
                    id: "claim-s-old".to_string(),
                    subject_id: "ent-s-core".to_string(),
                    predicate: "uses_keystore".to_string(),
                    object_text: "SECRET_CONTRADICTION_999 legacy key store".to_string(),
                    confidence: 0.85,
                    source_chunk_id: "chk-s-old".to_string(),
                    timestamp: "2026-10-01T00:00:00Z".to_string(),
                },
                GraphClaim {
                    id: "claim-s-new".to_string(),
                    subject_id: "ent-s-core".to_string(),
                    predicate: "uses_keystore".to_string(),
                    object_text: "SECRET_CONTRADICTION_999 HSM vault".to_string(),
                    confidence: 0.95,
                    source_chunk_id: "chk-s-new".to_string(),
                    timestamp: "2026-12-20T00:00:00Z".to_string(),
                },
            ],
            communities: Vec::new(),
        };
        graph::save_graph(&paths, &snapshot).unwrap();

        let guest_work = AuthContext::Guest {
            token_id: "tok-p26-work".to_string(),
            label: "work-only".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_empty = AuthContext::Guest {
            token_id: "tok-p26-empty".to_string(),
            label: "empty".to_string(),
            scopes: Vec::new(),
            permission: TokenPermission::ReadOnly,
        };

        // 1. panyaforge://brain/contradictions — Master vs guest("work") vs guest([])
        let master_contra_res = read_resource_scoped(
            &paths,
            "panyaforge://brain/contradictions",
            &AuthContext::Master,
        )
        .unwrap();
        let master_contra_json =
            parse_json_content(&master_contra_res, "panyaforge://brain/contradictions");
        assert!(master_contra_json.is_object());

        let guest_contra_res =
            read_resource_scoped(&paths, "panyaforge://brain/contradictions", &guest_work)
                .unwrap();
        let guest_contra_text = guest_contra_res["contents"][0]["text"].as_str().unwrap();
        assert!(!guest_contra_text.contains("SECRET_CONTRADICTION_999"));
        assert!(!guest_contra_text.contains("SecretCore"));
        assert!(!guest_contra_text.contains("ent-s-core"));
        assert!(!guest_contra_text.contains("claim-s-"));
        let guest_contra_json =
            parse_json_content(&guest_contra_res, "panyaforge://brain/contradictions");
        assert!(guest_contra_json.is_object());

        let empty_contra_err =
            read_resource_scoped(&paths, "panyaforge://brain/contradictions", &guest_empty)
                .unwrap_err();
        assert!(
            empty_contra_err.contains("forbidden"),
            "unexpected err: {empty_contra_err}"
        );

        // 2. panyaforge://brain/skills — Master vs guest("work") vs guest([])
        let master_skills_res =
            read_resource_scoped(&paths, "panyaforge://brain/skills", &AuthContext::Master)
                .unwrap();
        let master_skills_json =
            parse_json_content(&master_skills_res, "panyaforge://brain/skills");
        let master_skills = master_skills_json["skills"].as_array().unwrap();
        assert_eq!(master_skills_json["count"], master_skills.len());

        let guest_skills_res =
            read_resource_scoped(&paths, "panyaforge://brain/skills", &guest_work).unwrap();
        let guest_skills_text = guest_skills_res["contents"][0]["text"].as_str().unwrap();
        assert!(!guest_skills_text.contains("SECRET_SKILL_999"));
        let guest_skills_json =
            parse_json_content(&guest_skills_res, "panyaforge://brain/skills");
        let guest_skills = guest_skills_json["skills"].as_array().unwrap();
        assert_eq!(guest_skills_json["count"], guest_skills.len());

        match read_resource_scoped(&paths, "panyaforge://brain/skills", &guest_empty) {
            Ok(res) => {
                let text = res["contents"][0]["text"].as_str().unwrap();
                assert!(!text.contains("WORK_PLAYBOOK"));
                assert!(!text.contains("SECRET_SKILL_999"));
                let json_val = parse_json_content(&res, "panyaforge://brain/skills");
                assert_eq!(json_val["count"], 0);
                assert!(json_val["skills"].as_array().unwrap().is_empty());
            }
            Err(err) => {
                assert!(err.contains("forbidden"), "unexpected err: {err}");
            }
        }
    }

    #[test]
    fn test_read_phase27_raptor_summary_guest_isolation() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let guest_work = AuthContext::Guest {
            token_id: "tok-p27-work".to_string(),
            label: "work-only".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_work_upper = AuthContext::Guest {
            token_id: "tok-p27-work-upper".to_string(),
            label: "work-upper".to_string(),
            scopes: vec!["WORK".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_empty = AuthContext::Guest {
            token_id: "tok-p27-empty".to_string(),
            label: "empty".to_string(),
            scopes: Vec::new(),
            permission: TokenPermission::ReadOnly,
        };

        // 1. Before any RAPTOR tree is built: returns empty default and never writes on read
        let master_empty = parse_json_content(
            &read_resource_scoped(
                &paths,
                "panyaforge://brain/raptor/summary",
                &AuthContext::Master,
            )
            .unwrap(),
            "panyaforge://brain/raptor/summary",
        );
        assert_eq!(master_empty["level1_count"], 0);
        assert_eq!(master_empty["level2_count"], 0);
        assert!(master_empty["nodes"].as_array().unwrap().is_empty());
        assert!(!rag::raptor_tree_path(&paths).exists());

        let guest_empty_err =
            read_resource_scoped(&paths, "panyaforge://brain/raptor/summary", &guest_empty)
                .unwrap_err();
        assert!(
            guest_empty_err.contains("forbidden"),
            "unexpected err: {guest_empty_err}"
        );

        // 2. Persist a multi-namespace RAPTOR pyramid with work, secret, and blank-namespace nodes
        let tree = rag::RaptorTree {
            version: 1,
            built_at: "2026-12-26T18:30:00Z".to_string(),
            total_chunks_covered: 5,
            level1_count: 3,
            level2_count: 2,
            nodes: vec![
                rag::RaptorNode {
                    id: "raptor-l1-work-1".to_string(),
                    level: rag::RaptorLevel::Document,
                    namespace: "work".to_string(),
                    title: "Work Service Design".to_string(),
                    summary: "WORK_RAPTOR_DOC summary covering Rust MCP handlers.".to_string(),
                    keywords: vec!["rust".to_string(), "mcp".to_string()],
                    child_ids: vec!["chk-w-1".to_string(), "chk-w-2".to_string()],
                    source_doc_ids: vec!["doc-w-1".to_string()],
                    token_estimate: 10,
                    created_at: "2026-12-26T18:30:00Z".to_string(),
                },
                rag::RaptorNode {
                    id: "raptor-l2-work".to_string(),
                    level: rag::RaptorLevel::Cluster,
                    namespace: "work".to_string(),
                    title: "Work Executive Cluster".to_string(),
                    summary: "WORK_RAPTOR_CLUSTER executive summary.".to_string(),
                    keywords: vec!["work".to_string()],
                    child_ids: vec!["raptor-l1-work-1".to_string()],
                    source_doc_ids: vec!["doc-w-1".to_string()],
                    token_estimate: 8,
                    created_at: "2026-12-26T18:30:00Z".to_string(),
                },
                rag::RaptorNode {
                    id: "raptor-l1-secret-1".to_string(),
                    level: rag::RaptorLevel::Document,
                    namespace: "secret".to_string(),
                    title: "Secret Vault Architecture".to_string(),
                    summary: "SECRET_RAPTOR_999 confidential document summary.".to_string(),
                    keywords: vec!["secret".to_string()],
                    child_ids: vec![
                        "chk-s-1".to_string(),
                        "chk-s-2".to_string(),
                        "chk-s-3".to_string(),
                    ],
                    source_doc_ids: vec!["doc-s-1".to_string()],
                    token_estimate: 12,
                    created_at: "2026-12-26T18:30:00Z".to_string(),
                },
                rag::RaptorNode {
                    id: "raptor-l2-secret".to_string(),
                    level: rag::RaptorLevel::Cluster,
                    namespace: "secret".to_string(),
                    title: "Secret Executive Cluster".to_string(),
                    summary: "SECRET_RAPTOR_CLUSTER_999 executive summary.".to_string(),
                    keywords: vec!["secret".to_string()],
                    child_ids: vec!["raptor-l1-secret-1".to_string()],
                    source_doc_ids: vec!["doc-s-1".to_string()],
                    token_estimate: 9,
                    created_at: "2026-12-26T18:30:00Z".to_string(),
                },
                rag::RaptorNode {
                    id: "raptor-l1-unscoped".to_string(),
                    level: rag::RaptorLevel::Document,
                    namespace: String::new(),
                    title: "Unscoped Node".to_string(),
                    summary: "UNSCOPED_RAPTOR_LEAK must never be visible to guests.".to_string(),
                    keywords: Vec::new(),
                    child_ids: vec!["chk-u-1".to_string()],
                    source_doc_ids: vec!["doc-u-1".to_string()],
                    token_estimate: 8,
                    created_at: "2026-12-26T18:30:00Z".to_string(),
                },
            ],
        };
        rag::save_raptor_tree(&paths, &tree).unwrap();

        // Master sees full unfiltered pyramid
        let master_res = read_resource_scoped(
            &paths,
            "panyaforge://brain/raptor/summary",
            &AuthContext::Master,
        )
        .unwrap();
        let master_json = parse_json_content(&master_res, "panyaforge://brain/raptor/summary");
        assert_eq!(master_json["level1_count"], 3);
        assert_eq!(master_json["level2_count"], 2);
        assert_eq!(master_json["total_chunks_covered"], 5);
        assert_eq!(master_json["nodes"].as_array().unwrap().len(), 5);

        // Guest scoped to "work" sees ONLY work nodes and recomputed counts
        let guest_res =
            read_resource_scoped(&paths, "panyaforge://brain/raptor/summary", &guest_work)
                .unwrap();
        let guest_text = guest_res["contents"][0]["text"].as_str().unwrap();
        assert!(guest_text.contains("WORK_RAPTOR_DOC"));
        assert!(guest_text.contains("WORK_RAPTOR_CLUSTER"));
        assert!(!guest_text.contains("SECRET_RAPTOR_999"));
        assert!(!guest_text.contains("SECRET_RAPTOR_CLUSTER_999"));
        assert!(!guest_text.contains("UNSCOPED_RAPTOR_LEAK"));
        assert!(!guest_text.contains("raptor-l1-secret-1"));
        assert!(!guest_text.contains("raptor-l2-secret"));
        let guest_json = parse_json_content(&guest_res, "panyaforge://brain/raptor/summary");
        assert_eq!(guest_json["level1_count"], 1);
        assert_eq!(guest_json["level2_count"], 1);
        assert_eq!(guest_json["total_chunks_covered"], 2);
        let guest_nodes = guest_json["nodes"].as_array().unwrap();
        assert_eq!(guest_nodes.len(), 2);
        assert!(guest_nodes.iter().all(|n| n["namespace"] == "work"));

        // Case-insensitive guest scope ("WORK") matches "work" and still isolates secret/unscoped
        let upper_res = read_resource_scoped(
            &paths,
            "panyaforge://brain/raptor/summary",
            &guest_work_upper,
        )
        .unwrap();
        let upper_json = parse_json_content(&upper_res, "panyaforge://brain/raptor/summary");
        assert_eq!(upper_json["level1_count"], 1);
        assert_eq!(upper_json["level2_count"], 1);
        assert_eq!(upper_json["total_chunks_covered"], 2);
        assert_eq!(upper_json["nodes"].as_array().unwrap().len(), 2);

        // Empty-scope guest still fails closed
        let empty_err =
            read_resource_scoped(&paths, "panyaforge://brain/raptor/summary", &guest_empty)
                .unwrap_err();
        assert!(
            empty_err.contains("forbidden"),
            "unexpected err: {empty_err}"
        );
    }

    #[test]
    fn test_read_phase28_decisions_guest_isolation() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let openai_key = concat!("sk-", "projDecisionSecret1234567890abcdef");

        // Seed chronological & superseded architectural decisions in "work" and "secret" namespaces
        let work_v1 = brain::remember(
            &paths,
            RememberRequest {
                content: format!(
                    "WORK_ADR_V1: Chose SQLite over PostgreSQL because local zero-config deployment was needed; triggered by setup friction; rejected MongoDB. Ref {openai_key}."
                ),
                title: Some("WORK_ADR Initial SQLite Choice".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                tags: vec!["adr".to_string(), "database".to_string()],
                source_agent: Some("claude-code".to_string()),
                pinned: false,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        brain::remember(
            &paths,
            RememberRequest {
                content: "WORK_ADR_V2: Migrated to PostgreSQL instead of SQLite because concurrent writes caused lock contention; rejected MySQL.".to_string(),
                title: Some("WORK_ADR PostgreSQL Migration".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                tags: vec!["adr".to_string(), "database".to_string()],
                source_agent: Some("codex".to_string()),
                pinned: true,
                supersedes: Some(work_v1.id),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let secret_v1 = brain::remember(
            &paths,
            RememberRequest {
                content: "SECRET_DECISION_999: Chose HSM vault over local keystore because compliance required hardware isolation; rejected KMS.".to_string(),
                title: Some("Secret ADR Vault Choice".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("secret".to_string()),
                tags: vec!["adr".to_string(), "security".to_string()],
                source_agent: Some("codex".to_string()),
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        brain::remember(
            &paths,
            RememberRequest {
                content: "SECRET_DECISION_999: Upgraded to dual-custody HSM cluster instead of single HSM because failover SLA tightened; rejected software fallback.".to_string(),
                title: Some("Secret ADR Dual Custody".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("secret".to_string()),
                tags: vec!["adr".to_string(), "security".to_string()],
                source_agent: Some("claude-code".to_string()),
                pinned: true,
                supersedes: Some(secret_v1.id),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        // Also seed ADR documents & chunks in both namespaces
        let docs = [
            BrainDocument {
                id: "doc-adr-work".to_string(),
                title: "ADR-001: Work Storage Engine".to_string(),
                content: "WORK_ADR_DOC: Decided to adopt PostgreSQL because write lock contention broke batch ingestion; rejected SQLite and MongoDB.".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "work".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/adr-001.md".to_string()),
                tags: vec!["adr".to_string()],
                wikilinks: Vec::new(),
                symbols: Vec::new(),
                created_at: "2026-12-25T10:00:00Z".to_string(),
                updated_at: "2026-12-26T08:00:00Z".to_string(),
                content_hash: "hash-adr-work".to_string(),
                metadata: BTreeMap::new(),
            },
            BrainDocument {
                id: "doc-adr-secret".to_string(),
                title: "ADR-002: Secret Vault Engine".to_string(),
                content: "SECRET_DECISION_999: Decided to adopt dedicated HSM cluster because audit failed; rejected cloud KMS.".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "secret".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/adr-002.md".to_string()),
                tags: vec!["adr".to_string()],
                wikilinks: Vec::new(),
                symbols: Vec::new(),
                created_at: "2026-12-25T10:00:00Z".to_string(),
                updated_at: "2026-12-26T08:00:00Z".to_string(),
                content_hash: "hash-adr-secret".to_string(),
                metadata: BTreeMap::new(),
            },
        ];
        let mut docs_jsonl = String::new();
        for doc in &docs {
            docs_jsonl.push_str(&serde_json::to_string(doc).unwrap());
            docs_jsonl.push('\n');
        }
        atomic_write(&documents_file(&paths), docs_jsonl.as_bytes()).unwrap();

        let chunks = [
            BrainChunk {
                id: "chk-adr-work".to_string(),
                doc_id: "doc-adr-work".to_string(),
                doc_title: "ADR-001: Work Storage Engine".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "work".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/adr-001.md".to_string()),
                section: "Decision".to_string(),
                chunk_index: 0,
                total_chunks: 1,
                text: "WORK_ADR_DOC: Decided to adopt PostgreSQL because write lock contention broke batch ingestion; rejected SQLite and MongoDB.".to_string(),
                token_estimate: 18,
                char_start: 0,
                char_end: 128,
                tags: vec!["adr".to_string()],
                created_at: "2026-12-25T10:00:00Z".to_string(),
                content_hash: "chk-hash-adr-work".to_string(),
            },
            BrainChunk {
                id: "chk-adr-secret".to_string(),
                doc_id: "doc-adr-secret".to_string(),
                doc_title: "ADR-002: Secret Vault Engine".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "secret".to_string(),
                source: "file:md".to_string(),
                source_path: Some("docs/adr-002.md".to_string()),
                section: "Decision".to_string(),
                chunk_index: 0,
                total_chunks: 1,
                text: "SECRET_DECISION_999: Decided to adopt dedicated HSM cluster because audit failed; rejected cloud KMS.".to_string(),
                token_estimate: 16,
                char_start: 0,
                char_end: 102,
                tags: vec!["adr".to_string()],
                created_at: "2026-12-25T10:00:00Z".to_string(),
                content_hash: "chk-hash-adr-secret".to_string(),
            },
        ];
        let mut chunks_jsonl = String::new();
        for chunk in &chunks {
            chunks_jsonl.push_str(&serde_json::to_string(chunk).unwrap());
            chunks_jsonl.push('\n');
        }
        atomic_write(&chunks_file(&paths), chunks_jsonl.as_bytes()).unwrap();

        let guest_work = AuthContext::Guest {
            token_id: "tok-p28-work".to_string(),
            label: "work-only".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_work_upper = AuthContext::Guest {
            token_id: "tok-p28-work-upper".to_string(),
            label: "work-upper".to_string(),
            scopes: vec!["WORK".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_empty = AuthContext::Guest {
            token_id: "tok-p28-empty".to_string(),
            label: "empty".to_string(),
            scopes: Vec::new(),
            permission: TokenPermission::ReadOnly,
        };

        // 1. Master sees full timeline with secrets redacted
        let master_res = read_resource_scoped(
            &paths,
            "panyaforge://brain/decisions",
            &AuthContext::Master,
        )
        .unwrap();
        let master_text = master_res["contents"][0]["text"].as_str().unwrap();
        assert!(!master_text.contains(openai_key));
        let master_json = parse_json_content(&master_res, "panyaforge://brain/decisions");
        let master_decisions = master_json["decisions"]
            .as_array()
            .expect("decisions must be array");
        assert_eq!(master_json["count"], master_decisions.len());

        // 2. Guest scoped to "work" must never see "secret" decisions or raw secrets
        let guest_res =
            read_resource_scoped(&paths, "panyaforge://brain/decisions", &guest_work).unwrap();
        let guest_text = guest_res["contents"][0]["text"].as_str().unwrap();
        assert!(!guest_text.contains(openai_key));
        assert!(!guest_text.contains("SECRET_DECISION_999"));
        assert!(!guest_text.contains("Secret ADR"));
        assert!(!guest_text.contains("doc-adr-secret"));
        assert!(!guest_text.contains("chk-adr-secret"));
        let guest_json = parse_json_content(&guest_res, "panyaforge://brain/decisions");
        let guest_decisions = guest_json["decisions"]
            .as_array()
            .expect("decisions must be array");
        assert_eq!(guest_json["count"], guest_decisions.len());
        assert!(guest_decisions.len() <= master_decisions.len());

        // 3. Case-insensitive guest scope ("WORK") remains strictly isolated from "secret"
        let upper_res =
            read_resource_scoped(&paths, "panyaforge://brain/decisions", &guest_work_upper)
                .unwrap();
        let upper_text = upper_res["contents"][0]["text"].as_str().unwrap();
        assert!(!upper_text.contains(openai_key));
        assert!(!upper_text.contains("SECRET_DECISION_999"));
        assert!(!upper_text.contains("Secret ADR"));
        let upper_json = parse_json_content(&upper_res, "panyaforge://brain/decisions");
        let upper_decisions = upper_json["decisions"]
            .as_array()
            .expect("decisions must be array");
        assert_eq!(upper_json["count"], upper_decisions.len());

        // 4. Empty-scope guest fails closed with no leaks
        match read_resource_scoped(&paths, "panyaforge://brain/decisions", &guest_empty) {
            Ok(res) => {
                let text = res["contents"][0]["text"].as_str().unwrap();
                assert!(!text.contains("WORK_ADR"));
                assert!(!text.contains("SECRET_DECISION_999"));
                let json_val = parse_json_content(&res, "panyaforge://brain/decisions");
                assert_eq!(json_val["count"], 0);
                assert!(json_val["decisions"].as_array().unwrap().is_empty());
            }
            Err(err) => {
                assert!(err.contains("forbidden"), "unexpected err: {err}");
            }
        }
    }

    #[test]
    fn test_read_phase29_flywheel_ledger_guest_isolation() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let openai_key = concat!("sk-", "proj-flywheelSecretLeak1234567890ABCD");

        bridge::log_retrieval_feedback(
            &paths,
            bridge::LogFeedbackRequest {
                kind: bridge::FeedbackKind::UserCorrection,
                query: "WORK_FLYWHEEL_QUERY: how does hybrid reranking boost precision?"
                    .to_string(),
                namespace: Some("work".to_string()),
                expected_answer: Some("WORK_EXPECTED_ANSWER".to_string()),
                correct_chunk_ids: vec!["chk-work-good".to_string()],
                wrong_chunk_ids: vec!["chk-work-bad".to_string()],
                bad_answer: Some("wrong work answer".to_string()),
                top_score: Some(0.35),
                agent_id: Some("claude-code".to_string()),
                note: Some("work namespace feedback".to_string()),
            },
        )
        .unwrap();

        bridge::log_retrieval_feedback(
            &paths,
            bridge::LogFeedbackRequest {
                kind: bridge::FeedbackKind::UserCorrection,
                query: "SECRET_FLYWHEEL_999: where is the private HSM seed?".to_string(),
                namespace: Some("secret".to_string()),
                expected_answer: Some(format!("SECRET_ANSWER_999 ref {openai_key}")),
                correct_chunk_ids: vec!["chk-secret-good".to_string()],
                wrong_chunk_ids: vec!["chk-secret-bad".to_string()],
                bad_answer: Some("wrong secret answer".to_string()),
                top_score: Some(0.12),
                agent_id: Some("codex".to_string()),
                note: Some("secret namespace feedback".to_string()),
            },
        )
        .unwrap();

        let ledger_entries = [
            bridge::FlywheelLedgerEntry {
                cycle_id: "cycle-work-1".to_string(),
                timestamp: "2026-12-26T10:00:00Z".to_string(),
                namespace: Some("work".to_string()),
                feedback_count: 1,
                triplets_mined: 2,
                dpo_pairs_mined: 1,
                sft_samples_mined: 1,
                baseline_mode: "bm25".to_string(),
                candidate_mode: "hybrid".to_string(),
                baseline_overall_score: 0.72,
                candidate_overall_score: 0.86,
                score_delta: 0.14,
                regression_gate_passed: true,
                recommended_action: "WORK_LEDGER_ACTION: promote hybrid mode".to_string(),
                dataset_files: vec!["flywheel_hard_negatives.jsonl".to_string()],
                dry_run: false,
            },
            bridge::FlywheelLedgerEntry {
                cycle_id: "cycle-secret-999".to_string(),
                timestamp: "2026-12-26T11:00:00Z".to_string(),
                namespace: Some("secret".to_string()),
                feedback_count: 1,
                triplets_mined: 3,
                dpo_pairs_mined: 1,
                sft_samples_mined: 2,
                baseline_mode: "bm25".to_string(),
                candidate_mode: "graph".to_string(),
                baseline_overall_score: 0.65,
                candidate_overall_score: 0.91,
                score_delta: 0.26,
                regression_gate_passed: true,
                recommended_action: format!(
                    "SECRET_LEDGER_999: rotate HSM vault key {openai_key}"
                ),
                dataset_files: vec!["secret_dataset.jsonl".to_string()],
                dry_run: false,
            },
            bridge::FlywheelLedgerEntry {
                cycle_id: "cycle-global-1".to_string(),
                timestamp: "2026-12-26T09:00:00Z".to_string(),
                namespace: None,
                feedback_count: 2,
                triplets_mined: 5,
                dpo_pairs_mined: 2,
                sft_samples_mined: 3,
                baseline_mode: "bm25".to_string(),
                candidate_mode: "hybrid".to_string(),
                baseline_overall_score: 0.70,
                candidate_overall_score: 0.80,
                score_delta: 0.10,
                regression_gate_passed: true,
                recommended_action: "GLOBAL_LEDGER_ENTRY: unscoped cycle".to_string(),
                dataset_files: Vec::new(),
                dry_run: true,
            },
        ];
        let mut ledger_jsonl = String::new();
        for entry in &ledger_entries {
            ledger_jsonl.push_str(&serde_json::to_string(entry).unwrap());
            ledger_jsonl.push('\n');
        }
        atomic_write(
            &paths.evals.join("flywheel_ledger.jsonl"),
            ledger_jsonl.as_bytes(),
        )
        .unwrap();

        let guest_work = AuthContext::Guest {
            token_id: "tok-p29-work".to_string(),
            label: "work-only".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_work_upper = AuthContext::Guest {
            token_id: "tok-p29-work-upper".to_string(),
            label: "work-upper".to_string(),
            scopes: vec!["WORK".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_empty = AuthContext::Guest {
            token_id: "tok-p29-empty".to_string(),
            label: "empty".to_string(),
            scopes: Vec::new(),
            permission: TokenPermission::ReadOnly,
        };

        // 1. Master sees all feedback & ledger entries with secrets redacted
        let master_res = read_resource_scoped(
            &paths,
            "panyaforge://brain/flywheel/ledger",
            &AuthContext::Master,
        )
        .unwrap();
        let master_text = master_res["contents"][0]["text"].as_str().unwrap();
        assert!(!master_text.contains(openai_key));
        let master_json =
            parse_json_content(&master_res, "panyaforge://brain/flywheel/ledger");
        assert_eq!(master_json["uri"], "panyaforge://brain/flywheel/ledger");
        assert_eq!(master_json["feedback_count"], 2);
        let master_entries = master_json["entries"]
            .as_array()
            .expect("entries must be array");
        assert_eq!(master_json["ledger_count"], 3);
        assert_eq!(master_entries.len(), 3);
        assert_eq!(master_json["latest"]["cycle_id"], "cycle-secret-999");

        // 2. Guest scoped to "work" sees only "work" feedback & ledger entry (never "secret" or unscoped)
        let guest_res = read_resource_scoped(
            &paths,
            "panyaforge://brain/flywheel/ledger",
            &guest_work,
        )
        .unwrap();
        let guest_text = guest_res["contents"][0]["text"].as_str().unwrap();
        assert!(!guest_text.contains(openai_key));
        assert!(!guest_text.contains("SECRET_FLYWHEEL_999"));
        assert!(!guest_text.contains("SECRET_ANSWER_999"));
        assert!(!guest_text.contains("SECRET_LEDGER_999"));
        assert!(!guest_text.contains("cycle-secret-999"));
        assert!(!guest_text.contains("cycle-global-1"));
        assert!(!guest_text.contains("GLOBAL_LEDGER_ENTRY"));
        assert!(!guest_text.contains("chk-secret-good"));
        let guest_json =
            parse_json_content(&guest_res, "panyaforge://brain/flywheel/ledger");
        assert_eq!(guest_json["uri"], "panyaforge://brain/flywheel/ledger");
        assert_eq!(guest_json["feedback_count"], 1);
        let guest_entries = guest_json["entries"]
            .as_array()
            .expect("entries must be array");
        assert_eq!(guest_json["ledger_count"], 1);
        assert_eq!(guest_entries.len(), 1);
        assert_eq!(guest_json["latest"]["cycle_id"], "cycle-work-1");

        // 3. Case-insensitive guest scope ("WORK") remains strictly isolated from "secret"
        let upper_res = read_resource_scoped(
            &paths,
            "panyaforge://brain/flywheel/ledger",
            &guest_work_upper,
        )
        .unwrap();
        let upper_text = upper_res["contents"][0]["text"].as_str().unwrap();
        assert!(!upper_text.contains(openai_key));
        assert!(!upper_text.contains("SECRET_FLYWHEEL_999"));
        assert!(!upper_text.contains("SECRET_LEDGER_999"));
        assert!(!upper_text.contains("cycle-secret-999"));
        assert!(!upper_text.contains("cycle-global-1"));
        let upper_json =
            parse_json_content(&upper_res, "panyaforge://brain/flywheel/ledger");
        assert_eq!(upper_json["uri"], "panyaforge://brain/flywheel/ledger");
        assert_eq!(upper_json["feedback_count"], 1);
        let upper_entries = upper_json["entries"]
            .as_array()
            .expect("entries must be array");
        assert_eq!(upper_json["ledger_count"], 1);
        assert_eq!(upper_entries.len(), 1);
        assert_eq!(upper_json["latest"]["cycle_id"], "cycle-work-1");

        // 4. Empty-scope guest fails closed with no leaks
        match read_resource_scoped(
            &paths,
            "panyaforge://brain/flywheel/ledger",
            &guest_empty,
        ) {
            Ok(res) => {
                let text = res["contents"][0]["text"].as_str().unwrap();
                assert!(!text.contains("WORK_FLYWHEEL_QUERY"));
                assert!(!text.contains("WORK_LEDGER_ACTION"));
                assert!(!text.contains("SECRET_FLYWHEEL_999"));
                assert!(!text.contains("SECRET_LEDGER_999"));
                let json_val =
                    parse_json_content(&res, "panyaforge://brain/flywheel/ledger");
                assert_eq!(json_val["feedback_count"], 0);
                assert_eq!(json_val["ledger_count"], 0);
                assert!(json_val["entries"].as_array().unwrap().is_empty());
            }
            Err(err) => {
                assert!(err.contains("forbidden"), "unexpected err: {err}");
            }
        }
    }

    #[test]
    fn test_read_phase30_benchmark_latest_resource() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let uri = "panyaforge://brain/benchmark/latest";

        // 1. Static resource catalog metadata
        let list = resources_list();
        let resources = list["resources"]
            .as_array()
            .expect("resources must be an array");
        assert_eq!(resources.len(), 31);
        let entry = resources
            .iter()
            .find(|r| r["uri"] == uri)
            .expect("missing benchmark latest static resource");
        assert_eq!(entry["name"], "Beyond-Paper 8-Architecture Benchmark Report");
        assert_eq!(
            entry["description"],
            "Latest reproducible 8-Architecture × 7-Category Benchmark Arena comparing BM25, Dense Vector, Naive Hybrid RRF, GraphRAG, HippoRAG v1, HippoRAG v2 ICML'25, Predicted HippoRAG v3, and PanyaForge v5 Full-Stack."
        );
        assert_eq!(entry["mimeType"], MIME_JSON);

        // 2. Empty store returns has_report: false and null report for local & master access
        let local_res = read_resource(&paths, uri).unwrap();
        let local_json = parse_json_content(&local_res, uri);
        assert_eq!(local_json["uri"], uri);
        assert_eq!(local_json["has_report"], false);
        assert!(local_json["report"].is_null());

        let master_res = read_resource_scoped(&paths, uri, &AuthContext::Master).unwrap();
        let master_json = parse_json_content(&master_res, uri);
        assert_eq!(master_json["uri"], uri);
        assert_eq!(master_json["has_report"], false);
        assert!(master_json["report"].is_null());

        // 3. Valid scoped guest succeeds on empty store
        let guest_work = AuthContext::Guest {
            token_id: "tok-p30-work".to_string(),
            label: "work-only".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_res = read_resource_scoped(&paths, uri, &guest_work).unwrap();
        let guest_json = parse_json_content(&guest_res, uri);
        assert_eq!(guest_json["uri"], uri);
        assert_eq!(guest_json["has_report"], false);
        assert!(guest_json["report"].is_null());

        // 4. Empty-scope and invalid-scope guest tokens fail closed
        let guest_empty = AuthContext::Guest {
            token_id: "tok-p30-empty".to_string(),
            label: "empty".to_string(),
            scopes: Vec::new(),
            permission: TokenPermission::ReadOnly,
        };
        let empty_err = read_resource_scoped(&paths, uri, &guest_empty).unwrap_err();
        assert!(empty_err.contains("forbidden"), "unexpected err: {empty_err}");

        let guest_blank = AuthContext::Guest {
            token_id: "tok-p30-blank".to_string(),
            label: "blank".to_string(),
            scopes: vec!["   ".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let blank_err = read_resource_scoped(&paths, uri, &guest_blank).unwrap_err();
        assert!(blank_err.contains("forbidden"), "unexpected err: {blank_err}");
    }

    #[test]
    fn test_read_phase32_budget_profiles_resource() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let uri = "panyaforge://brain/budget/profiles";

        // 1. Static resource catalog metadata
        let list = resources_list();
        let resources = list["resources"]
            .as_array()
            .expect("resources must be an array");
        assert_eq!(resources.len(), 31);
        let entry = resources
            .iter()
            .find(|r| r["uri"] == uri)
            .expect("missing budget profiles static resource");
        assert_eq!(entry["name"], "Adaptive Context Budget Profiles");
        assert_eq!(
            entry["description"],
            "Context window strata weight profiles (balanced, coding, research, compact) across 4K, 8K, 32K, and 128K token budgets."
        );
        assert_eq!(entry["mimeType"], MIME_JSON);

        // 2. Local & master access return all 4 profiles across 4K/8K/32K/128K token budgets
        let local_res = read_resource(&paths, uri).unwrap();
        let local_json = parse_json_content(&local_res, uri);
        assert_eq!(local_json["uri"], uri);
        assert_eq!(
            local_json["token_budgets"],
            json!([4096, 8192, 32768, 128000])
        );
        let profiles = local_json["profiles"]
            .as_array()
            .expect("profiles must be an array");
        assert_eq!(profiles.len(), 4);

        let expected_profiles = ["balanced", "coding", "research", "compact"];
        let expected_tiers: [(&str, usize); 4] = [
            ("4k", 4096),
            ("8k", 8192),
            ("32k", 32768),
            ("128k", 128000),
        ];

        for (p_idx, profile_name) in expected_profiles.into_iter().enumerate() {
            let profile_obj = &profiles[p_idx];
            assert_eq!(profile_obj["profile"], profile_name);
            let budgets = profile_obj["budgets"]
                .as_array()
                .expect("budgets must be an array");
            assert_eq!(budgets.len(), 4);

            for (b_idx, (label, token_budget)) in expected_tiers.into_iter().enumerate() {
                let budget_obj = &budgets[b_idx];
                assert_eq!(budget_obj["label"], label);
                assert_eq!(budget_obj["token_budget"], token_budget);

                let strata = budget_obj["strata_weights"]
                    .as_object()
                    .expect("strata_weights must be a JSON object");
                let expected_weights =
                    crate::rag::budget::recommended_strata_weights(profile_name, token_budget);
                assert!(!expected_weights.is_empty());
                assert_eq!(strata.len(), expected_weights.len());
                for (name, expected_weight) in expected_weights {
                    let actual = strata
                        .get(name)
                        .and_then(Value::as_f64)
                        .unwrap_or_else(|| panic!("missing weight for stratum {name}"));
                    assert!(actual.is_finite() && actual >= 0.0);
                    assert!(
                        (actual - expected_weight).abs() < 1e-12,
                        "weight mismatch for {profile_name}/{token_budget}/{name}: {actual} vs {expected_weight}"
                    );
                }
            }
        }

        let master_res = read_resource_scoped(&paths, uri, &AuthContext::Master).unwrap();
        let master_json = parse_json_content(&master_res, uri);
        assert_eq!(master_json["uri"], uri);
        assert_eq!(master_json["profiles"].as_array().unwrap().len(), 4);

        // 3. Valid scoped guest succeeds
        let guest_work = AuthContext::Guest {
            token_id: "tok-p32-work".to_string(),
            label: "work-only".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_res = read_resource_scoped(&paths, uri, &guest_work).unwrap();
        let guest_json = parse_json_content(&guest_res, uri);
        assert_eq!(guest_json["uri"], uri);
        assert_eq!(guest_json["profiles"].as_array().unwrap().len(), 4);

        // 4. Empty-scope and invalid-scope guest tokens fail closed
        let guest_empty = AuthContext::Guest {
            token_id: "tok-p32-empty".to_string(),
            label: "empty".to_string(),
            scopes: Vec::new(),
            permission: TokenPermission::ReadOnly,
        };
        let empty_err = read_resource_scoped(&paths, uri, &guest_empty).unwrap_err();
        assert!(empty_err.contains("forbidden"), "unexpected err: {empty_err}");

        let guest_blank = AuthContext::Guest {
            token_id: "tok-p32-blank".to_string(),
            label: "blank".to_string(),
            scopes: vec!["   ".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let blank_err = read_resource_scoped(&paths, uri, &guest_blank).unwrap_err();
        assert!(blank_err.contains("forbidden"), "unexpected err: {blank_err}");
    }

    #[test]
    fn test_read_phase33_code_hotspots_resource() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let uri = "panyaforge://brain/code/hotspots";

        // 1. Static resource catalog metadata
        let list = resources_list();
        let resources = list["resources"]
            .as_array()
            .expect("resources must be an array");
        assert_eq!(resources.len(), 31);
        let entry = resources
            .iter()
            .find(|r| r["uri"] == uri)
            .expect("missing code hotspots static resource");
        assert_eq!(
            entry["name"],
            "Code Coupling Hotspots & Circular Dependencies"
        );
        assert_eq!(
            entry["description"],
            "Top-15 repository coupling hotspots ranked by fan-in/fan-out/routes and Tarjan circular dependency cycles."
        );
        assert_eq!(entry["mimeType"], MIME_JSON);

        // 2. Empty store (no code_impact.json) returns unrestricted empty report for local & master
        let empty_local = parse_json_content(&read_resource(&paths, uri).unwrap(), uri);
        assert_eq!(empty_local["uri"], uri);
        assert_eq!(empty_local["restricted"], false);
        assert_eq!(empty_local["report"]["total_files"], 0);
        assert_eq!(empty_local["report"]["total_edges"], 0);
        assert!(empty_local["report"]["hotspots"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(empty_local["report"]["circular_dependencies"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(empty_local["report"]["summary_en"].is_string());
        assert!(empty_local["report"]["summary_th"].is_string());

        let empty_master = parse_json_content(
            &read_resource_scoped(&paths, uri, &AuthContext::Master).unwrap(),
            uri,
        );
        assert_eq!(empty_master["uri"], uri);
        assert_eq!(empty_master["restricted"], false);
        assert_eq!(empty_master["report"]["total_files"], 0);
        assert_eq!(empty_master["report"]["total_edges"], 0);

        // 3. Seed a CodeImpactIndex with a hub file and a circular dependency cycle
        let index = crate::graphrag::code_impact::CodeImpactIndex {
            version: 1,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            root_dir: Some("/repo/secret-host-topology".to_string()),
            files_indexed: vec![
                "src/core.rs".to_string(),
                "src/alpha.rs".to_string(),
                "src/beta.rs".to_string(),
                "src/gamma.rs".to_string(),
            ],
            symbols: Vec::new(),
            edges: vec![
                crate::graphrag::code_impact::CodeEdge {
                    from_file: "src/alpha.rs".to_string(),
                    to_file: "src/core.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "core".to_string(),
                },
                crate::graphrag::code_impact::CodeEdge {
                    from_file: "src/beta.rs".to_string(),
                    to_file: "src/core.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "core".to_string(),
                },
                crate::graphrag::code_impact::CodeEdge {
                    from_file: "src/gamma.rs".to_string(),
                    to_file: "src/core.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "core".to_string(),
                },
                crate::graphrag::code_impact::CodeEdge {
                    from_file: "src/alpha.rs".to_string(),
                    to_file: "src/beta.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "beta".to_string(),
                },
                crate::graphrag::code_impact::CodeEdge {
                    from_file: "src/beta.rs".to_string(),
                    to_file: "src/alpha.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "alpha".to_string(),
                },
            ],
            routes: vec![("/api/hot".to_string(), "src/core.rs".to_string())],
            mcp_tools: vec![("hot_tool".to_string(), "src/core.rs".to_string())],
        };
        crate::graphrag::code_impact::save_code_impact(&paths, &index).unwrap();

        let local_res = read_resource(&paths, uri).unwrap();
        let local_text = local_res["contents"][0]["text"].as_str().unwrap();
        assert!(local_text.contains("src/core.rs"));
        let local_json = parse_json_content(&local_res, uri);
        assert_eq!(local_json["uri"], uri);
        assert_eq!(local_json["restricted"], false);
        assert_eq!(local_json["report"]["total_files"], 4);
        assert_eq!(local_json["report"]["total_edges"], 5);
        assert!(!local_json["report"]["hotspots"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(!local_json["report"]["circular_dependencies"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(!local_json["report"]["summary_en"]
            .as_str()
            .unwrap_or_default()
            .is_empty());
        assert!(!local_json["report"]["summary_th"]
            .as_str()
            .unwrap_or_default()
            .is_empty());

        let master_res = read_resource_scoped(&paths, uri, &AuthContext::Master).unwrap();
        let master_json = parse_json_content(&master_res, uri);
        assert_eq!(master_json["uri"], uri);
        assert_eq!(master_json["restricted"], false);
        assert_eq!(master_json["report"]["total_files"], 4);
        assert_eq!(master_json["report"]["total_edges"], 5);

        // 4. Scoped guest token receives restricted empty response with zero repo topology leak
        let guest_work = AuthContext::Guest {
            token_id: "tok-p33-work".to_string(),
            label: "work-only".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_res = read_resource_scoped(&paths, uri, &guest_work).unwrap();
        let guest_text = guest_res["contents"][0]["text"].as_str().unwrap();
        assert!(!guest_text.contains("src/core.rs"));
        assert!(!guest_text.contains("src/alpha.rs"));
        assert!(!guest_text.contains("src/beta.rs"));
        assert!(!guest_text.contains("src/gamma.rs"));
        assert!(!guest_text.contains("secret-host-topology"));
        let guest_json = parse_json_content(&guest_res, uri);
        assert_eq!(guest_json["uri"], uri);
        assert_eq!(guest_json["restricted"], true);
        assert!(guest_json["hotspots"].as_array().unwrap().is_empty());
        assert!(guest_json["circular_dependencies"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(guest_json.get("report").is_none());

        // 5. Empty-scope and invalid-scope guest tokens fail closed
        let guest_empty = AuthContext::Guest {
            token_id: "tok-p33-empty".to_string(),
            label: "empty".to_string(),
            scopes: Vec::new(),
            permission: TokenPermission::ReadOnly,
        };
        let empty_err = read_resource_scoped(&paths, uri, &guest_empty).unwrap_err();
        assert!(empty_err.contains("forbidden"), "unexpected err: {empty_err}");

        let guest_blank = AuthContext::Guest {
            token_id: "tok-p33-blank".to_string(),
            label: "blank".to_string(),
            scopes: vec!["   ".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let blank_err = read_resource_scoped(&paths, uri, &guest_blank).unwrap_err();
        assert!(blank_err.contains("forbidden"), "unexpected err: {blank_err}");
    }

    #[test]
    fn test_read_phase34_guardrail_rules_resource() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let uri = "panyaforge://brain/guardrails/rules";

        // 1. Static resource catalog metadata
        let list = resources_list();
        let resources = list["resources"]
            .as_array()
            .expect("resources must be an array");
        assert_eq!(resources.len(), 31);
        let entry = resources
            .iter()
            .find(|r| r["uri"] == uri)
            .expect("missing guardrail rules static resource");
        assert_eq!(
            entry["name"],
            "Active Groundedness & Standing-Rule Guardrails"
        );
        assert_eq!(
            entry["description"],
            "Active scoped standing rules, migration constraints, and deterministic citation-verification thresholds used by panyaforge_verify_answer."
        );
        assert_eq!(entry["mimeType"], MIME_JSON);

        // 2. Empty store returns thresholds and zero rules for local & master access
        let empty_local = parse_json_content(&read_resource(&paths, uri).unwrap(), uri);
        assert_eq!(empty_local["uri"], uri);
        assert_eq!(
            empty_local["thresholds"]["verified_min_groundedness"],
            0.75
        );
        assert_eq!(
            empty_local["thresholds"]["needs_review_min_groundedness"],
            0.45
        );
        assert_eq!(
            empty_local["thresholds"]["require_zero_contradictions"],
            true
        );
        assert_eq!(empty_local["rules_count"], 0);
        assert!(empty_local["rules"].as_array().unwrap().is_empty());

        let empty_master = parse_json_content(
            &read_resource_scoped(&paths, uri, &AuthContext::Master).unwrap(),
            uri,
        );
        assert_eq!(empty_master["uri"], uri);
        assert_eq!(empty_master["rules_count"], 0);
        assert!(empty_master["rules"].as_array().unwrap().is_empty());

        // 3. Seed mixed active memories across "work" and "secret" namespaces
        brain::remember(
            &paths,
            RememberRequest {
                content: "Always back up SQLite WAL before running schema migrations.".to_string(),
                title: Some("Pinned Work Migration Guardrail".to_string()),
                kind: Some(MemoryKind::Preference),
                namespace: Some("work".to_string()),
                tags: vec!["migration".to_string()],
                source_agent: Some("claude-code".to_string()),
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        brain::remember(
            &paths,
            RememberRequest {
                content: "Require inline citations on every factual claim in work reports."
                    .to_string(),
                title: Some("Tagged Standing Rule".to_string()),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("work".to_string()),
                tags: vec!["standing_rule".to_string()],
                source_agent: Some("codex".to_string()),
                pinned: false,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        brain::remember(
            &paths,
            RememberRequest {
                content: "Adopt deterministic verifier thresholds across all RAG pipelines."
                    .to_string(),
                title: Some("Work ADR Decision".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                tags: vec!["adr".to_string()],
                source_agent: Some("gemini".to_string()),
                pinned: false,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        // Ordinary unpinned Semantic memory must be excluded from guardrail rules
        brain::remember(
            &paths,
            RememberRequest {
                content: "ORDINARY_WORK_NOTE_EXCLUDED casual meeting summary.".to_string(),
                title: Some("Ordinary Work Note".to_string()),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("work".to_string()),
                tags: vec!["notes".to_string()],
                source_agent: Some("codex".to_string()),
                pinned: false,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        // Secret-namespace guardrail rule must never leak to a "work"-scoped guest
        brain::remember(
            &paths,
            RememberRequest {
                content: "SECRET_GUARDRAIL_999 private executive compliance constraint."
                    .to_string(),
                title: Some("Secret Guardrail Rule".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("secret".to_string()),
                tags: vec!["standing_rule".to_string()],
                source_agent: Some("claude-code".to_string()),
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        // Append an unredacted pinned MemoryItem on disk to verify read-time secret redaction
        let openai_key = concat!("sk-", "projGuardrailSecretKey1234567890abcdef");
        let leaked_rule = MemoryItem {
            id: "mem-guardrail-secret-1".to_string(),
            content: format!("Never expose API key {openai_key} in migration logs."),
            title: "Redacted Pinned Rule".to_string(),
            kind: MemoryKind::Semantic,
            namespace: "work".to_string(),
            tags: vec!["standing-rule".to_string()],
            source_agent: "test".to_string(),
            source_ref: None,
            importance: 0.9,
            pinned: true,
            created_at: "2026-12-26T01:00:00Z".to_string(),
            updated_at: "2026-12-26T01:00:00Z".to_string(),
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: None,
            content_hash: "hash-guardrail-sec-1".to_string(),
            metadata: BTreeMap::new(),
            ..Default::default()
        };
        let mut raw_jsonl =
            std::fs::read_to_string(brain::memory::memories_file(&paths)).unwrap_or_default();
        raw_jsonl.push_str(&serde_json::to_string(&leaked_rule).unwrap());
        raw_jsonl.push('\n');
        atomic_write(&brain::memory::memories_file(&paths), raw_jsonl.as_bytes()).unwrap();

        // 4. Local & master access see all 5 guardrail rules, exclude ordinary notes, and redact secrets
        let local_res = read_resource(&paths, uri).unwrap();
        let local_text = local_res["contents"][0]["text"].as_str().unwrap();
        assert!(!local_text.contains("ORDINARY_WORK_NOTE_EXCLUDED"));
        assert!(!local_text.contains(openai_key));
        let local_json = parse_json_content(&local_res, uri);
        assert_eq!(local_json["uri"], uri);
        assert_eq!(
            local_json["thresholds"]["verified_min_groundedness"],
            0.75
        );
        assert_eq!(
            local_json["thresholds"]["needs_review_min_groundedness"],
            0.45
        );
        assert_eq!(
            local_json["thresholds"]["require_zero_contradictions"],
            true
        );
        assert_eq!(local_json["rules_count"], 5);
        assert_eq!(local_json["rules"].as_array().unwrap().len(), 5);

        let master_res = read_resource_scoped(&paths, uri, &AuthContext::Master).unwrap();
        let master_json = parse_json_content(&master_res, uri);
        assert_eq!(master_json["uri"], uri);
        assert_eq!(master_json["rules_count"], 5);

        // 5. Scoped guest sees only "work" guardrail rules with zero cross-scope leak (case-insensitive)
        let guest_work = AuthContext::Guest {
            token_id: "tok-p34-work".to_string(),
            label: "work-only".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_res = read_resource_scoped(&paths, uri, &guest_work).unwrap();
        let guest_text = guest_res["contents"][0]["text"].as_str().unwrap();
        assert!(!guest_text.contains("SECRET_GUARDRAIL_999"));
        assert!(!guest_text.contains("Secret Guardrail Rule"));
        assert!(!guest_text.contains("ORDINARY_WORK_NOTE_EXCLUDED"));
        assert!(!guest_text.contains(openai_key));
        let guest_json = parse_json_content(&guest_res, uri);
        assert_eq!(guest_json["uri"], uri);
        assert_eq!(guest_json["rules_count"], 4);
        let guest_rules = guest_json["rules"].as_array().unwrap();
        assert_eq!(guest_rules.len(), 4);
        assert!(guest_rules.iter().all(|r| r["namespace"] == "work"));

        let guest_upper = AuthContext::Guest {
            token_id: "tok-p34-work-upper".to_string(),
            label: "work-upper".to_string(),
            scopes: vec!["WORK".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let upper_json =
            parse_json_content(&read_resource_scoped(&paths, uri, &guest_upper).unwrap(), uri);
        assert_eq!(upper_json["rules_count"], 4);

        // 6. Empty-scope and blank-scope guest tokens fail closed
        let guest_empty = AuthContext::Guest {
            token_id: "tok-p34-empty".to_string(),
            label: "empty".to_string(),
            scopes: Vec::new(),
            permission: TokenPermission::ReadOnly,
        };
        let empty_err = read_resource_scoped(&paths, uri, &guest_empty).unwrap_err();
        assert!(empty_err.contains("forbidden"), "unexpected err: {empty_err}");

        let guest_blank = AuthContext::Guest {
            token_id: "tok-p34-blank".to_string(),
            label: "blank".to_string(),
            scopes: vec!["   ".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let blank_err = read_resource_scoped(&paths, uri, &guest_blank).unwrap_err();
        assert!(blank_err.contains("forbidden"), "unexpected err: {blank_err}");
    }

    #[test]
    fn test_read_phase35_workflows_and_gaps_resources() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let workflows_uri = "panyaforge://brain/workflows";
        let gaps_uri = "panyaforge://brain/gaps";

        // 1. Static resource catalog metadata (31 static resources)
        let list = resources_list();
        let resources = list["resources"]
            .as_array()
            .expect("resources must be an array");
        assert_eq!(resources.len(), 31);

        let wf_entry = resources
            .iter()
            .find(|r| r["uri"] == workflows_uri)
            .expect("missing workflows static resource");
        assert_eq!(
            wf_entry["name"],
            "Mined Recurring Workflows & Error-Fix Patterns"
        );
        assert!(!wf_entry["description"].as_str().unwrap_or_default().is_empty());
        assert_eq!(wf_entry["mimeType"], MIME_JSON);

        let gaps_entry = resources
            .iter()
            .find(|r| r["uri"] == gaps_uri)
            .expect("missing gaps static resource");
        assert_eq!(
            gaps_entry["name"],
            "Cross-Session Knowledge Gaps & Missing Docs"
        );
        assert!(!gaps_entry["description"].as_str().unwrap_or_default().is_empty());
        assert_eq!(gaps_entry["mimeType"], MIME_JSON);

        // 2. Empty store returns valid JSON envelopes for local & master access
        for (uri, auth) in [
            (workflows_uri, &AuthContext::LocalOpen),
            (workflows_uri, &AuthContext::Master),
            (gaps_uri, &AuthContext::LocalOpen),
            (gaps_uri, &AuthContext::Master),
        ] {
            let res = read_resource_scoped(&paths, uri, auth).unwrap();
            let json_val = parse_json_content(&res, uri);
            assert_eq!(json_val["uri"], uri);
            assert!(json_val["report"].is_object());
        }

        // 3. Seed recurring workflow/bug-fix memories & gap signals across "work" and "secret"
        for idx in 0..3 {
            brain::remember(
                &paths,
                RememberRequest {
                    content: format!(
                        "WORK_WORKFLOW_STEP #{idx}: run cargo test --workspace then cargo clippy --all-targets -- -D warnings to fix borrow error E0502."
                    ),
                    title: Some(format!("Work Rust Verification Run {idx}")),
                    kind: Some(MemoryKind::BugFix),
                    namespace: Some("work".to_string()),
                    tags: vec!["rust".to_string(), "workflow".to_string()],
                    source_agent: Some("claude-code".to_string()),
                    pinned: idx == 0,
                    ..RememberRequest::default()
                },
            )
            .unwrap();

            brain::remember(
                &paths,
                RememberRequest {
                    content: format!(
                        "SECRET_WORKFLOW_999 #{idx}: rotate private HSM root key after SECRET_GAP_999 audit failure."
                    ),
                    title: Some(format!("Secret HSM Workflow {idx}")),
                    kind: Some(MemoryKind::BugFix),
                    namespace: Some("secret".to_string()),
                    tags: vec!["security".to_string(), "secret".to_string()],
                    source_agent: Some("codex".to_string()),
                    pinned: idx == 0,
                    ..RememberRequest::default()
                },
            )
            .unwrap();
        }

        // Write an unredacted MemoryItem directly to disk to verify read-time secret redaction
        let openai_key = concat!("sk-", "projWorkflowSecretKey1234567890abcdef");
        let leaked_item = MemoryItem {
            id: "mem-wf-secret-1".to_string(),
            content: format!(
                "WORK_WORKFLOW_STEP leaked token {openai_key} during deploy troubleshooting? Needs docs."
            ),
            title: "Leaked Workflow Note".to_string(),
            kind: MemoryKind::Procedural,
            namespace: "work".to_string(),
            tags: vec!["workflow".to_string(), "gap".to_string()],
            source_agent: "test".to_string(),
            source_ref: None,
            importance: 0.9,
            pinned: true,
            created_at: "2026-12-26T02:00:00Z".to_string(),
            updated_at: "2026-12-26T02:00:00Z".to_string(),
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: None,
            content_hash: "hash-wf-sec-1".to_string(),
            metadata: BTreeMap::new(),
            ..Default::default()
        };
        let mut raw_jsonl =
            std::fs::read_to_string(brain::memory::memories_file(&paths)).unwrap_or_default();
        raw_jsonl.push_str(&serde_json::to_string(&leaked_item).unwrap());
        raw_jsonl.push('\n');
        atomic_write(&brain::memory::memories_file(&paths), raw_jsonl.as_bytes()).unwrap();

        // 4. Local & master reads succeed and redact secrets
        for uri in [workflows_uri, gaps_uri] {
            let local_res = read_resource(&paths, uri).unwrap();
            let local_text = local_res["contents"][0]["text"].as_str().unwrap();
            assert!(!local_text.contains(openai_key));
            let local_json = parse_json_content(&local_res, uri);
            assert_eq!(local_json["uri"], uri);
            assert!(local_json["report"].is_object());

            let master_res = read_resource_scoped(&paths, uri, &AuthContext::Master).unwrap();
            let master_text = master_res["contents"][0]["text"].as_str().unwrap();
            assert!(!master_text.contains(openai_key));
            let master_json = parse_json_content(&master_res, uri);
            assert_eq!(master_json["uri"], uri);
            assert!(master_json["report"].is_object());
        }

        // 5. Scoped guest ("work" and case-insensitive "WORK") never leaks "secret" data or secrets
        let guest_work = AuthContext::Guest {
            token_id: "tok-p35-work".to_string(),
            label: "work-only".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_upper = AuthContext::Guest {
            token_id: "tok-p35-work-upper".to_string(),
            label: "work-upper".to_string(),
            scopes: vec!["WORK".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        for uri in [workflows_uri, gaps_uri] {
            for guest in [&guest_work, &guest_upper] {
                let res = read_resource_scoped(&paths, uri, guest).unwrap();
                let text = res["contents"][0]["text"].as_str().unwrap();
                assert!(!text.contains(openai_key));
                assert!(!text.contains("SECRET_WORKFLOW_999"));
                assert!(!text.contains("SECRET_GAP_999"));
                assert!(!text.contains("Secret HSM Workflow"));
                let json_val = parse_json_content(&res, uri);
                assert_eq!(json_val["uri"], uri);
                assert!(json_val["report"].is_object());
            }
        }

        // 6. Empty-scope and blank-scope guest tokens fail closed
        let guest_empty = AuthContext::Guest {
            token_id: "tok-p35-empty".to_string(),
            label: "empty".to_string(),
            scopes: Vec::new(),
            permission: TokenPermission::ReadOnly,
        };
        let guest_blank = AuthContext::Guest {
            token_id: "tok-p35-blank".to_string(),
            label: "blank".to_string(),
            scopes: vec!["   ".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        for uri in [workflows_uri, gaps_uri] {
            let empty_err = read_resource_scoped(&paths, uri, &guest_empty).unwrap_err();
            assert!(
                empty_err.contains("forbidden"),
                "expected forbidden for empty scopes on {uri}, got: {empty_err}"
            );
            let blank_err = read_resource_scoped(&paths, uri, &guest_blank).unwrap_err();
            assert!(
                blank_err.contains("forbidden"),
                "expected forbidden for blank scopes on {uri}, got: {blank_err}"
            );
        }
    }

    #[test]
    fn test_phase38_uri_traversal_injection_and_all_27_resources_fail_closed() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        seed_test_store(&paths);

        let fake_secret = concat!("sk-", "projPhase38UriSecretKey1234567890abcd");
        let oversized_uri = format!(
            "panyaforge://brain/memories/{fake_secret}{}",
            "a".repeat(MAX_URI_BYTES)
        );
        assert!(oversized_uri.len() > MAX_URI_BYTES);

        let exact_over_one = format!(
            "panyaforge://brain/memories/{}",
            "z".repeat(MAX_URI_BYTES + 1 - "panyaforge://brain/memories/".len())
        );
        assert_eq!(exact_over_one.len(), MAX_URI_BYTES + 1);

        let secret_scheme_uri = format!("https://evil.example/{fake_secret}");
        let secret_unknown_uri = format!("panyaforge://brain/unknown/{fake_secret}");
        let secret_traversal_uri =
            format!("panyaforge://brain/../../etc/passwd/{fake_secret}");
        let secret_nul_uri = format!("panyaforge://brain/overview\0{fake_secret}");
        let secret_backslash_uri = format!("panyaforge://brain/memories/work\\{fake_secret}");

        // 1. Traversal, percent-encoded/double-encoded traversal, NUL, control chars,
        //    backslashes, empty segments, and oversized URIs are rejected before routing
        //    with secret-redacted errors across all auth contexts.
        let hostile_uris = [
            "panyaforge://brain/../../etc/passwd",
            "panyaforge://brain/memories/../../etc/passwd",
            "panyaforge://brain/%2e%2e/%2e%2e/etc/passwd",
            "panyaforge://brain/memories/%2e%2e",
            "panyaforge://brain/document/%2e%2e%2fetc%2fpasswd",
            "panyaforge://brain/entity/%252e%252e%252fetc%252fpasswd",
            "panyaforge:///etc/passwd",
            "panyaforge://brain//overview",
            "panyaforge://brain/overview\0",
            "panyaforge://brain/memories/work%00",
            "panyaforge://brain/memories/work%2500",
            "panyaforge://brain/overview\r\n",
            "panyaforge://brain/memories/work\u{2028}",
            "panyaforge://brain/memories/work%E2%80%A8",
            "panyaforge://brain/..\\..\\etc\\passwd",
            "panyaforge://brain/memories/work%5csecret",
            exact_over_one.as_str(),
            oversized_uri.as_str(),
            secret_scheme_uri.as_str(),
            secret_unknown_uri.as_str(),
            secret_traversal_uri.as_str(),
            secret_nul_uri.as_str(),
            secret_backslash_uri.as_str(),
        ];

        let guest_empty = AuthContext::Guest {
            token_id: "tok-p38-empty".to_string(),
            label: "empty-scopes".to_string(),
            scopes: Vec::new(),
            permission: TokenPermission::ReadOnly,
        };
        let guest_blank = AuthContext::Guest {
            token_id: "tok-p38-blank".to_string(),
            label: "blank-scopes".to_string(),
            scopes: vec!["   ".to_string()],
            permission: TokenPermission::ReadOnly,
        };

        for auth in [&AuthContext::LocalOpen, &AuthContext::Master, &guest_empty] {
            for uri in hostile_uris {
                let Err(err) = read_resource_scoped(&paths, uri, auth) else {
                    panic!("hostile URI must be rejected: {uri:?}");
                };
                assert!(!err.is_empty(), "error must be non-empty for {uri:?}");
                assert!(
                    !err.contains(fake_secret),
                    "error leaked raw secret for {uri:?}: {err}"
                );
            }
        }

        // Error messages that echo rejected URIs must still redact embedded secrets
        for redacted_uri in [secret_scheme_uri.as_str(), secret_unknown_uri.as_str()] {
            let err = read_resource_scoped(&paths, redacted_uri, &AuthContext::LocalOpen)
                .unwrap_err();
            assert!(!err.contains(fake_secret), "raw secret leaked: {err}");
            assert!(
                err.contains("[REDACTED]"),
                "expected [REDACTED] marker in error for {redacted_uri}, got: {err}"
            );
        }

        // Oversized error must specifically reject length without echoing payload
        let over_err = read_resource_scoped(&paths, &oversized_uri, &AuthContext::LocalOpen)
            .unwrap_err();
        assert!(
            over_err.contains("maximum allowed length"),
            "unexpected oversized error: {over_err}"
        );
        assert!(over_err.len() < 256, "oversized error too long: {over_err}");

        // 2. ALL 31 static resources must fail closed cleanly on empty-scope & blank-scope guests
        let list = resources_list();
        let resources = list["resources"]
            .as_array()
            .expect("resources must be an array");
        assert_eq!(resources.len(), 31, "expected exactly 31 static resources");

        for entry in resources {
            let uri = entry["uri"]
                .as_str()
                .expect("resource entry must have string uri");
            for (label, guest) in [("empty", &guest_empty), ("blank", &guest_blank)] {
                let Err(err) = read_resource_scoped(&paths, uri, guest) else {
                    panic!("static resource {uri} must reject {label}-scope guest");
                };
                assert!(
                    err.contains("forbidden"),
                    "expected forbidden error for {label}-scope guest on {uri}, got: {err}"
                );
                assert!(
                    !err.contains(fake_secret),
                    "error leaked secret on {uri}: {err}"
                );
            }
        }

        // 3. ALL 5 dynamic URI templates must also fail closed on empty-scope & blank-scope guests
        let templates_val = resource_templates_list();
        let templates = templates_val["resourceTemplates"]
            .as_array()
            .expect("resourceTemplates must be an array");
        assert_eq!(templates.len(), 5, "expected exactly 5 resource templates");

        let template_instances = [
            "panyaforge://brain/memories/work",
            "panyaforge://brain/entity/PanyaForge",
            "panyaforge://brain/document/doc-en-1",
            "panyaforge://brain/community/7",
            "panyaforge://brain/similar/chk-rag-1",
        ];
        for uri in template_instances {
            for (label, guest) in [("empty", &guest_empty), ("blank", &guest_blank)] {
                let Err(err) = read_resource_scoped(&paths, uri, guest) else {
                    panic!("template resource {uri} must reject {label}-scope guest");
                };
                assert!(
                    err.contains("forbidden"),
                    "expected forbidden error for {label}-scope guest on {uri}, got: {err}"
                );
            }
        }
    }

    #[test]
    fn test_phase40_bidi_uri_rejection_and_stealth_secret_redaction() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().expect("ensure_dirs");

        // 1. Raw, percent-encoded, and double-encoded BiDi controls in URIs fail closed
        let bidi_samples = [
            '\u{061C}', '\u{200E}', '\u{200F}', '\u{202A}', '\u{202E}', '\u{2066}', '\u{2069}',
        ];
        for ch in bidi_samples {
            assert!(is_disallowed_uri_control(ch));
            let raw_uri = format!("panyaforge://brain/memories/work{ch}tail");
            let single_enc = format!(
                "panyaforge://brain/memories/work{}tail",
                percent_encode_utf8(&ch.to_string())
            );
            let double_enc = format!(
                "panyaforge://brain/memories/work{}tail",
                percent_encode_utf8(&percent_encode_utf8(&ch.to_string()))
            );
            for hostile in [raw_uri, single_enc, double_enc] {
                let err = read_resource_scoped(&paths, &hostile, &AuthContext::LocalOpen)
                    .expect_err("BiDi URI must fail closed");
                assert!(!err.is_empty(), "expected non-empty error for {hostile}");
            }
        }

        // 2. BiDi / zero-width split secrets are stripped and redacted in JSON, text, and errors
        let raw_assembled = concat!("sk-", "proj-phase40stealth1234567890abcdef");
        let split_secret = "sk-\u{202E}proj-\u{200B}phase40\u{2066}stealth\u{FEFF}1234567890abcdef\u{2069}";

        let mut val = json!({
            "note": format!("token={split_secret}"),
            split_secret: "nested"
        });
        redact_json_value(&mut val);
        let serialized = serde_json::to_string(&val).expect("serialize");
        assert!(serialized.contains("[REDACTED]"), "JSON must redact split secret: {serialized}");
        assert!(!serialized.contains(raw_assembled), "JSON leaked secret: {serialized}");
        assert!(!serialized.chars().any(is_stealth_redact_char), "JSON leaked stealth char");

        let txt = text_resource(
            "panyaforge://brain/memories/markdown",
            MIME_MARKDOWN,
            format!("key: {split_secret}"),
        );
        let txt_out = txt["contents"][0]["text"].as_str().expect("text");
        assert!(txt_out.contains("[REDACTED]"), "text must redact split secret: {txt_out}");
        assert!(!txt_out.contains(raw_assembled), "text leaked secret: {txt_out}");
        assert!(!txt_out.chars().any(is_stealth_redact_char), "text leaked stealth char");

        let zwsp_err_uri = "https://example.com/sk-\u{200B}proj-\u{FEFF}phase40stealth1234567890abcdef";
        let err = read_resource_scoped(&paths, zwsp_err_uri, &AuthContext::LocalOpen)
            .expect_err("invalid scheme must fail");
        assert!(err.contains("[REDACTED]"), "error must redact split secret: {err}");
        assert!(!err.contains(raw_assembled), "error leaked secret: {err}");
        assert!(!err.chars().any(is_stealth_redact_char), "error leaked stealth char");
    }

    #[test]
    fn test_phase41_hippo_stats_resource_scoped_isolation_and_zero_disk_writes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        std::fs::create_dir_all(&paths.brain).unwrap();

        let uri = "panyaforge://brain/graph/hippo-stats";

        // 1. Static resource catalog metadata (31 static resources)
        let list = resources_list();
        let resources = list["resources"]
            .as_array()
            .expect("resources must be an array");
        assert_eq!(resources.len(), 31);
        let entry = resources
            .iter()
            .find(|r| r["uri"] == uri)
            .expect("missing hippo-stats static resource");
        assert_eq!(entry["name"], "Hippo Dual-Graph Statistics");
        assert_eq!(
            entry["description"],
            "Scoped statistics of PanyaForge's Bipartite Phrase+Passage+Triple+Synonymy Dual-Graph (zero disk writes for ReadOnly guests)."
        );
        assert_eq!(entry["mimeType"], MIME_JSON);

        // 2. Seed documents & chunks across "work" and "secret" without creating paths.graph
        let docs = [
            BrainDocument {
                id: "doc-hippo-work".to_string(),
                title: "Work Dual Graph".to_string(),
                content: "WorkGateway routes queries through SharedRouter in Rust.".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "work".to_string(),
                source: "unit-test".to_string(),
                source_path: Some("docs/work.md".to_string()),
                tags: vec!["work".to_string()],
                wikilinks: Vec::new(),
                symbols: Vec::new(),
                created_at: "2026-12-27T01:00:00Z".to_string(),
                updated_at: "2026-12-27T01:00:00Z".to_string(),
                content_hash: "doc-hippo-work-hash".to_string(),
                metadata: BTreeMap::new(),
            },
            BrainDocument {
                id: "doc-hippo-secret".to_string(),
                title: "Secret Vault".to_string(),
                content: "SecretVaultHsm guards SECRET_HIPPO_999 keys in isolated vault.".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "secret".to_string(),
                source: "unit-test".to_string(),
                source_path: Some("docs/secret.md".to_string()),
                tags: vec!["secret".to_string()],
                wikilinks: Vec::new(),
                symbols: Vec::new(),
                created_at: "2026-12-27T01:05:00Z".to_string(),
                updated_at: "2026-12-27T01:05:00Z".to_string(),
                content_hash: "doc-hippo-secret-hash".to_string(),
                metadata: BTreeMap::new(),
            },
        ];
        let chunks = [
            BrainChunk {
                id: "chk-hippo-work".to_string(),
                doc_id: "doc-hippo-work".to_string(),
                doc_title: "Work Dual Graph".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "work".to_string(),
                source: "unit-test".to_string(),
                source_path: Some("docs/work.md".to_string()),
                section: "overview".to_string(),
                chunk_index: 0,
                total_chunks: 1,
                text: "WorkGateway routes queries through SharedRouter in Rust.".to_string(),
                token_estimate: 10,
                char_start: 0,
                char_end: 56,
                tags: vec!["work".to_string()],
                created_at: "2026-12-27T01:00:00Z".to_string(),
                content_hash: "chk-hippo-work-hash".to_string(),
            },
            BrainChunk {
                id: "chk-hippo-secret".to_string(),
                doc_id: "doc-hippo-secret".to_string(),
                doc_title: "Secret Vault".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "secret".to_string(),
                source: "unit-test".to_string(),
                source_path: Some("docs/secret.md".to_string()),
                section: "overview".to_string(),
                chunk_index: 0,
                total_chunks: 1,
                text: "SecretVaultHsm guards SECRET_HIPPO_999 keys in isolated vault.".to_string(),
                token_estimate: 10,
                char_start: 0,
                char_end: 62,
                tags: vec!["secret".to_string()],
                created_at: "2026-12-27T01:05:00Z".to_string(),
                content_hash: "chk-hippo-secret-hash".to_string(),
            },
        ];
        let docs_jsonl: String = docs
            .iter()
            .map(|d| format!("{}\n", serde_json::to_string(d).unwrap()))
            .collect();
        let chunks_jsonl: String = chunks
            .iter()
            .map(|c| format!("{}\n", serde_json::to_string(c).unwrap()))
            .collect();
        atomic_write(&documents_file(&paths), docs_jsonl.as_bytes()).unwrap();
        atomic_write(&chunks_file(&paths), chunks_jsonl.as_bytes()).unwrap();

        assert!(!paths.graph.exists());
        assert!(!graphrag::hippo_dual_graph_path(&paths).exists());

        // 3. Unscoped LocalOpen and Master reads see both namespaces with ZERO disk writes
        for auth in [&AuthContext::LocalOpen, &AuthContext::Master] {
            let res = read_resource_scoped(&paths, uri, auth).unwrap();
            let stats = parse_json_content(&res, uri);
            assert_eq!(stats["version"], graphrag::hippo::HIPPO_DUAL_GRAPH_VERSION);
            assert_eq!(stats["passage_count"], 2);
            let ns = stats["namespaces"].as_array().unwrap();
            assert!(ns.iter().any(|v| v == "work"));
            assert!(ns.iter().any(|v| v == "secret"));
            assert!(stats["hub_threshold_degree"].is_u64());
            let top_hubs = stats["top_hubs"]
                .as_array()
                .expect("top_hubs must be an array");
            assert!(top_hubs.len() <= HIPPO_STATS_TOP_HUBS_LIMIT);
            assert!(!paths.graph.exists());
            assert!(!graphrag::hippo_dual_graph_path(&paths).exists());
        }

        // 4. Scoped ReadOnly guest ("work" and case-insensitive "WORK") is strictly isolated
        //    from "secret" and performs ZERO disk writes
        let guest_work = AuthContext::Guest {
            token_id: "tok-p41-work".to_string(),
            label: "work-only".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_upper = AuthContext::Guest {
            token_id: "tok-p41-work-upper".to_string(),
            label: "work-upper".to_string(),
            scopes: vec!["WORK".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        for guest in [&guest_work, &guest_upper] {
            let res = read_resource_scoped(&paths, uri, guest).unwrap();
            let text = res["contents"][0]["text"].as_str().unwrap();
            assert!(!text.contains("secret"));
            assert!(!text.contains("SecretVaultHsm"));
            assert!(!text.contains("SECRET_HIPPO_999"));
            let stats = parse_json_content(&res, uri);
            assert_eq!(stats["passage_count"], 1);
            assert_eq!(stats["namespaces"], json!(["work"]));
            assert!(stats["hub_threshold_degree"].is_u64());
            let top_hubs = stats["top_hubs"]
                .as_array()
                .expect("scoped top_hubs must be an array");
            assert!(top_hubs.len() <= HIPPO_STATS_TOP_HUBS_LIMIT);
            assert!(!paths.graph.exists());
            assert!(!graphrag::hippo_dual_graph_path(&paths).exists());
        }

        // 5. Empty-scope and blank-scope guests fail closed with ZERO disk writes
        let guest_empty = AuthContext::Guest {
            token_id: "tok-p41-empty".to_string(),
            label: "empty".to_string(),
            scopes: Vec::new(),
            permission: TokenPermission::ReadOnly,
        };
        let guest_blank = AuthContext::Guest {
            token_id: "tok-p41-blank".to_string(),
            label: "blank".to_string(),
            scopes: vec!["   ".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        for guest in [&guest_empty, &guest_blank] {
            let err = read_resource_scoped(&paths, uri, guest).unwrap_err();
            assert!(err.contains("forbidden"), "unexpected err: {err}");
            assert!(!paths.graph.exists());
            assert!(!graphrag::hippo_dual_graph_path(&paths).exists());
        }

        // 6. Verify serialized stats JSON is redacted through redact_json_value
        let redact_dir = tempdir().unwrap();
        let redact_paths = StorePaths::from_root(redact_dir.path().to_path_buf());
        let fake_secret = concat!("sk-", "projPhase41HippoStatsKey1234567890abcd");
        let mut persisted = graphrag::HippoDualGraph::default();
        persisted.stats.max_hub_phrase = Some(format!("hub-{fake_secret}"));
        persisted.stats.namespaces = vec!["work".to_string()];
        graphrag::save_hippo_dual_graph(&redact_paths, &persisted).unwrap();

        let redacted_res =
            read_resource_scoped(&redact_paths, uri, &AuthContext::LocalOpen).unwrap();
        let redacted_text = redacted_res["contents"][0]["text"].as_str().unwrap();
        assert!(!redacted_text.contains(fake_secret));
        assert!(redacted_text.contains("[REDACTED]"));

        // 7. Phase 43: top_hubs detection is populated, capped at 10, strictly scoped, and zero-write
        let hub_dir = tempdir().unwrap();
        let hub_paths = StorePaths::from_root(hub_dir.path().to_path_buf());
        std::fs::create_dir_all(&hub_paths.brain).unwrap();
        let work_leaves = [
            "AlphaLedger",
            "BravoSocket",
            "CharlieQueue",
            "DeltaCache",
            "EchoParser",
            "FoxtrotIndex",
            "GolfPlanner",
            "HotelMetrics",
            "IndiaRouter",
            "JulietWorker",
        ];
        let secret_leaves = [
            "KiloCipher",
            "LimaKeyring",
            "MikeEnclave",
            "NovemberSeal",
            "OscarToken",
            "PapaHsm",
            "QuebecAudit",
            "RomeoShield",
            "SierraVault",
            "TangoGuard",
        ];
        let mut hub_docs = Vec::new();
        let mut hub_chunks = Vec::new();
        for (ns, hub_sym, leaves) in [
            ("work", "WorkHubGateway", &work_leaves[..]),
            ("secret", "SecretHubVault", &secret_leaves[..]),
        ] {
            for (i, leaf) in leaves.iter().enumerate() {
                let doc_id = format!("doc-hub-{ns}-{i}");
                let text = format!("[[{hub_sym}]] uses [[{leaf}]].");
                hub_docs.push(BrainDocument {
                    id: doc_id.clone(),
                    title: format!("{ns} {leaf}"),
                    content: text.clone(),
                    kind: BrainDocKind::Markdown,
                    namespace: ns.to_string(),
                    source: "unit-test".to_string(),
                    source_path: Some(format!("docs/{ns}_{i}.md")),
                    tags: vec![ns.to_string()],
                    wikilinks: Vec::new(),
                    symbols: Vec::new(),
                    created_at: "2026-12-27T01:00:00Z".to_string(),
                    updated_at: "2026-12-27T01:00:00Z".to_string(),
                    content_hash: format!("doc-hub-hash-{ns}-{i}"),
                    metadata: BTreeMap::new(),
                });
                hub_chunks.push(BrainChunk {
                    id: format!("chk-hub-{ns}-{i}"),
                    doc_id,
                    doc_title: format!("{ns} {leaf}"),
                    kind: BrainDocKind::Markdown,
                    namespace: ns.to_string(),
                    source: "unit-test".to_string(),
                    source_path: Some(format!("docs/{ns}_{i}.md")),
                    section: "overview".to_string(),
                    chunk_index: 0,
                    total_chunks: 1,
                    text: text.clone(),
                    token_estimate: 6,
                    char_start: 0,
                    char_end: text.len(),
                    tags: vec![ns.to_string()],
                    created_at: "2026-12-27T01:00:00Z".to_string(),
                    content_hash: format!("chk-hub-hash-{ns}-{i}"),
                });
            }
        }
        let hub_docs_jsonl: String = hub_docs
            .iter()
            .map(|d| format!("{}\n", serde_json::to_string(d).unwrap()))
            .collect();
        let hub_chunks_jsonl: String = hub_chunks
            .iter()
            .map(|c| format!("{}\n", serde_json::to_string(c).unwrap()))
            .collect();
        atomic_write(&documents_file(&hub_paths), hub_docs_jsonl.as_bytes()).unwrap();
        atomic_write(&chunks_file(&hub_paths), hub_chunks_jsonl.as_bytes()).unwrap();

        let unscoped_hub_res =
            read_resource_scoped(&hub_paths, uri, &AuthContext::LocalOpen).unwrap();
        let unscoped_hub_json = parse_json_content(&unscoped_hub_res, uri);
        let unscoped_hubs = unscoped_hub_json["top_hubs"]
            .as_array()
            .expect("unscoped top_hubs must be an array");
        assert!(unscoped_hubs.len() <= HIPPO_STATS_TOP_HUBS_LIMIT);
        assert!(unscoped_hubs.iter().any(|h| h["phrase_id"]
            .as_str()
            .is_some_and(|id| id.contains("workhubgateway"))));
        assert!(unscoped_hubs.iter().any(|h| h["phrase_id"]
            .as_str()
            .is_some_and(|id| id.contains("secrethubvault"))));

        let scoped_hub_res = read_resource_scoped(&hub_paths, uri, &guest_work).unwrap();
        let scoped_hub_text = scoped_hub_res["contents"][0]["text"].as_str().unwrap();
        assert!(!scoped_hub_text.contains("SecretHubVault"));
        assert!(!scoped_hub_text.contains("secret"));
        let scoped_hub_json = parse_json_content(&scoped_hub_res, uri);
        let scoped_hubs = scoped_hub_json["top_hubs"]
            .as_array()
            .expect("scoped top_hubs must be an array");
        assert!(scoped_hubs.len() <= HIPPO_STATS_TOP_HUBS_LIMIT);
        assert!(scoped_hubs.iter().any(|h| h["phrase_id"]
            .as_str()
            .is_some_and(|id| id.contains("workhubgateway"))));
        assert!(!scoped_hubs.iter().any(|h| h["phrase_id"]
            .as_str()
            .is_some_and(|id| id.contains("secrethubvault"))));
        assert!(!hub_paths.graph.exists());
        assert!(!graphrag::hippo_dual_graph_path(&hub_paths).exists());
    }

    #[test]
    fn test_phase44_predicted_links_resource_scoped_isolation_and_zero_disk_writes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        std::fs::create_dir_all(&paths.brain).unwrap();

        let uri = "panyaforge://brain/graph/predicted-links";

        // 1. Static resource catalog metadata (31 static resources)
        let list = resources_list();
        let resources = list["resources"]
            .as_array()
            .expect("resources must be an array");
        assert_eq!(resources.len(), 31);
        let entry = resources
            .iter()
            .find(|r| r["uri"] == uri)
            .expect("missing predicted-links static resource");
        assert_eq!(
            entry["name"],
            "Predicted Latent Links (CA3 Pattern Completion)"
        );
        assert_eq!(
            entry["description"],
            "Top predicted unwritten associations (Adamic-Adar + Resource Allocation) and community supernodes in the scoped dual-graph (zero disk writes for ReadOnly guests)."
        );
        assert_eq!(entry["mimeType"], MIME_JSON);

        // 2. Seed documents & chunks across "work" and "secret" without creating paths.graph
        let seed_rows = [
            (
                "doc-p44-work-1",
                "chk-p44-work-1",
                "work",
                "WorkAlpha connects to WorkWitnessOne and WorkWitnessTwo in Rust.",
            ),
            (
                "doc-p44-work-2",
                "chk-p44-work-2",
                "work",
                "WorkBeta connects to WorkWitnessOne and WorkWitnessTwo in Rust.",
            ),
            (
                "doc-p44-secret-1",
                "chk-p44-secret-1",
                "secret",
                "SecretCipherAlpha links to SecretVaultWitness and SECRET_PHASE44_999.",
            ),
            (
                "doc-p44-secret-2",
                "chk-p44-secret-2",
                "secret",
                "SecretCipherBeta links to SecretVaultWitness and SECRET_PHASE44_999.",
            ),
        ];
        let mut docs_jsonl = String::new();
        let mut chunks_jsonl = String::new();
        for (doc_id, chunk_id, ns, text) in seed_rows {
            let doc = BrainDocument {
                id: doc_id.to_string(),
                title: format!("{ns} {doc_id}"),
                content: text.to_string(),
                kind: BrainDocKind::Markdown,
                namespace: ns.to_string(),
                source: "unit-test".to_string(),
                source_path: Some(format!("docs/{doc_id}.md")),
                tags: vec![ns.to_string()],
                wikilinks: Vec::new(),
                symbols: Vec::new(),
                created_at: "2026-12-27T04:00:00Z".to_string(),
                updated_at: "2026-12-27T04:00:00Z".to_string(),
                content_hash: format!("{doc_id}-hash"),
                metadata: BTreeMap::new(),
            };
            let chunk = BrainChunk {
                id: chunk_id.to_string(),
                doc_id: doc_id.to_string(),
                doc_title: format!("{ns} {doc_id}"),
                kind: BrainDocKind::Markdown,
                namespace: ns.to_string(),
                source: "unit-test".to_string(),
                source_path: Some(format!("docs/{doc_id}.md")),
                section: "overview".to_string(),
                chunk_index: 0,
                total_chunks: 1,
                text: text.to_string(),
                token_estimate: 10,
                char_start: 0,
                char_end: text.len(),
                tags: vec![ns.to_string()],
                created_at: "2026-12-27T04:00:00Z".to_string(),
                content_hash: format!("{chunk_id}-hash"),
            };
            docs_jsonl.push_str(&format!("{}\n", serde_json::to_string(&doc).unwrap()));
            chunks_jsonl.push_str(&format!("{}\n", serde_json::to_string(&chunk).unwrap()));
        }
        atomic_write(&documents_file(&paths), docs_jsonl.as_bytes()).unwrap();
        atomic_write(&chunks_file(&paths), chunks_jsonl.as_bytes()).unwrap();

        assert!(!paths.graph.exists());
        assert!(!graphrag::hippo_dual_graph_path(&paths).exists());

        // 3. Unscoped LocalOpen and Master reads succeed with ZERO disk writes
        for auth in [&AuthContext::LocalOpen, &AuthContext::Master] {
            let res = read_resource_scoped(&paths, uri, auth).unwrap();
            let payload = parse_json_content(&res, uri);
            assert!(payload["predicted_links"].is_array());
            assert!(payload["total_candidates_evaluated"].is_u64());
            assert!(payload["supernode_count"].is_u64());
            assert!(payload["trace_en"].is_string());
            assert!(payload["trace_th"].is_string());
            assert!(!paths.graph.exists());
            assert!(!graphrag::hippo_dual_graph_path(&paths).exists());
        }

        // 4. Scoped ReadOnly guest ("work" and case-insensitive "WORK") is strictly isolated
        //    from "secret" and performs ZERO disk writes
        let guest_work = AuthContext::Guest {
            token_id: "tok-p44-work".to_string(),
            label: "work-only".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_upper = AuthContext::Guest {
            token_id: "tok-p44-work-upper".to_string(),
            label: "work-upper".to_string(),
            scopes: vec!["WORK".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        for guest in [&guest_work, &guest_upper] {
            let res = read_resource_scoped(&paths, uri, guest).unwrap();
            let text = res["contents"][0]["text"].as_str().unwrap();
            assert!(!text.contains("secret"));
            assert!(!text.contains("SecretCipher"));
            assert!(!text.contains("SecretVaultWitness"));
            assert!(!text.contains("SECRET_PHASE44_999"));
            let payload = parse_json_content(&res, uri);
            let links = payload["predicted_links"]
                .as_array()
                .expect("predicted_links must be an array");
            for link in links {
                let namespaces = link["namespaces"]
                    .as_array()
                    .expect("link namespaces must be an array");
                assert!(namespaces.iter().all(|ns| ns == "work"));
            }
            assert!(!paths.graph.exists());
            assert!(!graphrag::hippo_dual_graph_path(&paths).exists());
        }

        // 5. Empty-scope and blank-scope guests fail closed with ZERO disk writes
        let guest_empty = AuthContext::Guest {
            token_id: "tok-p44-empty".to_string(),
            label: "empty".to_string(),
            scopes: Vec::new(),
            permission: TokenPermission::ReadOnly,
        };
        let guest_blank = AuthContext::Guest {
            token_id: "tok-p44-blank".to_string(),
            label: "blank".to_string(),
            scopes: vec!["   ".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        for guest in [&guest_empty, &guest_blank] {
            let err = read_resource_scoped(&paths, uri, guest).unwrap_err();
            assert!(err.contains("forbidden"), "unexpected err: {err}");
            assert!(!paths.graph.exists());
            assert!(!graphrag::hippo_dual_graph_path(&paths).exists());
        }
    }

    #[test]
    fn test_phase45_plasticity_resource_scoped_isolation_and_zero_disk_writes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        std::fs::create_dir_all(&paths.brain).unwrap();

        let uri = "panyaforge://brain/graph/plasticity";

        // 1. Static resource catalog metadata (31 static resources)
        let list = resources_list();
        let resources = list["resources"]
            .as_array()
            .expect("resources must be an array");
        assert_eq!(resources.len(), 31);
        let entry = resources
            .iter()
            .find(|r| r["uri"] == uri)
            .expect("missing plasticity static resource");
        assert_eq!(entry["name"], "Hebbian Synaptic Plasticity Stats");
        assert_eq!(
            entry["description"],
            "Scoped Hebbian LTP/LTD synaptic edge weight statistics, Ebbinghaus decay counters, and top potentiated/depressed dual-graph edges (zero disk writes for ReadOnly guests)."
        );
        assert_eq!(entry["mimeType"], MIME_JSON);

        assert!(!paths.graph.exists());
        assert!(!graphrag::hippo::synaptic_weights_path(&paths).exists());

        // 2. Empty store: LocalOpen, Master, and scoped ReadOnly guest succeed with ZERO disk writes
        let guest_work = AuthContext::Guest {
            token_id: "tok-p45-work".to_string(),
            label: "work-only".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_upper = AuthContext::Guest {
            token_id: "tok-p45-work-upper".to_string(),
            label: "work-upper".to_string(),
            scopes: vec!["WORK".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_empty = AuthContext::Guest {
            token_id: "tok-p45-empty".to_string(),
            label: "empty".to_string(),
            scopes: Vec::new(),
            permission: TokenPermission::ReadOnly,
        };
        let guest_blank = AuthContext::Guest {
            token_id: "tok-p45-blank".to_string(),
            label: "blank".to_string(),
            scopes: vec!["   ".to_string()],
            permission: TokenPermission::ReadOnly,
        };

        for auth in [&AuthContext::LocalOpen, &AuthContext::Master, &guest_work] {
            let res = read_resource_scoped(&paths, uri, auth).unwrap();
            let payload = parse_json_content(&res, uri);
            assert_eq!(payload["total_tracked_edges"], 0);
            assert_eq!(payload["potentiated_edges"], 0);
            assert_eq!(payload["depressed_edges"], 0);
            assert!(payload["top_potentiated"].as_array().unwrap().is_empty());
            assert!(payload["top_depressed"].as_array().unwrap().is_empty());
            assert!(payload["trace_en"].is_string());
            assert!(payload["trace_th"].is_string());
            assert!(!paths.graph.exists());
            assert!(!graphrag::hippo::synaptic_weights_path(&paths).exists());
        }

        // Empty-scope & blank-scope guests fail closed on empty store with ZERO disk writes
        for guest in [&guest_empty, &guest_blank] {
            let err = read_resource_scoped(&paths, uri, guest).unwrap_err();
            assert!(err.contains("forbidden"), "unexpected err: {err}");
            assert!(!paths.graph.exists());
            assert!(!graphrag::hippo::synaptic_weights_path(&paths).exists());
        }

        // 3. Seeded synaptic weight store across "work" and "secret" namespaces
        let seeded_dir = tempdir().unwrap();
        let seeded_paths = StorePaths::from_root(seeded_dir.path().to_path_buf());
        std::fs::create_dir_all(&seeded_paths.graph).unwrap();

        let mut edges = BTreeMap::new();
        let seed_edges = [
            (
                "work",
                "phrase:workalpha",
                "passage:chk-work-1",
                1.55,
                3_u64,
                0_u64,
                "positive_signal",
            ),
            (
                "work",
                "phrase:workbeta",
                "passage:chk-work-2",
                0.65,
                0_u64,
                2_u64,
                "wrong_citation",
            ),
            (
                "secret",
                "phrase:secretcipher",
                "passage:chk-secret-999",
                2.05,
                7_u64,
                0_u64,
                "SECRET_PHASE45_REASON_999",
            ),
        ];
        for (ns, a, b, multiplier, ltp_count, ltd_count, reason) in seed_edges {
            let (edge_key, node_a, node_b) =
                graphrag::hippo::canonical_synaptic_edge_key(ns, a, b);
            edges.insert(
                edge_key.clone(),
                graphrag::hippo::SynapticEdgeRecord {
                    edge_key,
                    node_a,
                    node_b,
                    namespace: ns.to_string(),
                    multiplier,
                    ltp_count,
                    ltd_count,
                    last_updated: "2026-12-27T04:55:00Z".to_string(),
                    last_reason: reason.to_string(),
                },
            );
        }
        let store = graphrag::hippo::SynapticWeightStore {
            version: graphrag::hippo::SYNAPTIC_WEIGHT_STORE_VERSION,
            updated_at: "2026-12-27T04:55:00Z".to_string(),
            total_ltp_events: 10,
            total_ltd_events: 2,
            total_decay_runs: 1,
            edges,
        };
        let store_path = graphrag::hippo::synaptic_weights_path(&seeded_paths);
        let serialized = serde_json::to_vec(&store).unwrap();
        atomic_write(&store_path, &serialized).unwrap();
        let before_bytes = std::fs::read(&store_path).unwrap();

        // 4. Unscoped LocalOpen and Master see all 3 edges with ZERO disk writes
        for auth in [&AuthContext::LocalOpen, &AuthContext::Master] {
            let res = read_resource_scoped(&seeded_paths, uri, auth).unwrap();
            let payload = parse_json_content(&res, uri);
            assert_eq!(payload["total_tracked_edges"], 3);
            assert_eq!(payload["potentiated_edges"], 2);
            assert_eq!(payload["depressed_edges"], 1);
            assert_eq!(std::fs::read(&store_path).unwrap(), before_bytes);
        }

        // 5. Scoped ReadOnly guest ("work" and case-insensitive "WORK") is strictly isolated
        //    from "secret" and performs ZERO disk writes
        for guest in [&guest_work, &guest_upper] {
            let res = read_resource_scoped(&seeded_paths, uri, guest).unwrap();
            let text = res["contents"][0]["text"].as_str().unwrap();
            assert!(!text.contains("secret"));
            assert!(!text.contains("secretcipher"));
            assert!(!text.contains("chk-secret-999"));
            assert!(!text.contains("SECRET_PHASE45_REASON_999"));

            let payload = parse_json_content(&res, uri);
            assert_eq!(payload["total_tracked_edges"], 2);
            assert_eq!(payload["potentiated_edges"], 1);
            assert_eq!(payload["depressed_edges"], 1);

            let top_pot = payload["top_potentiated"]
                .as_array()
                .expect("top_potentiated must be an array");
            assert_eq!(top_pot.len(), 1);
            assert_eq!(top_pot[0]["namespace"], "work");
            assert!(top_pot[0]["multiplier"].as_f64().is_some_and(|v| v > 1.0));

            let top_dep = payload["top_depressed"]
                .as_array()
                .expect("top_depressed must be an array");
            assert_eq!(top_dep.len(), 1);
            assert_eq!(top_dep[0]["namespace"], "work");
            assert!(top_dep[0]["multiplier"].as_f64().is_some_and(|v| v < 1.0));

            assert_eq!(std::fs::read(&store_path).unwrap(), before_bytes);
        }

        // 6. Empty-scope and blank-scope guests fail closed on seeded store with ZERO disk writes
        for guest in [&guest_empty, &guest_blank] {
            let err = read_resource_scoped(&seeded_paths, uri, guest).unwrap_err();
            assert!(err.contains("forbidden"), "unexpected err: {err}");
            assert_eq!(std::fs::read(&store_path).unwrap(), before_bytes);
        }
    }

    #[test]
    fn test_phase46_prospective_readiness_resource_scoped_zero_writes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        std::fs::create_dir_all(&paths.brain).unwrap();

        let uri = "panyaforge://brain/rag/prospective-readiness";

        // 1. Static resource catalog metadata (31 static resources)
        let list = resources_list();
        let resources = list["resources"]
            .as_array()
            .expect("resources must be an array");
        assert_eq!(resources.len(), 31);
        let entry = resources
            .iter()
            .find(|r| r["uri"] == uri)
            .expect("missing prospective-readiness static resource");
        assert_eq!(entry["name"], "Prospective Prefetch & Wave-2 Readiness");
        assert!(!entry["description"].as_str().unwrap_or_default().is_empty());
        assert_eq!(entry["mimeType"], MIME_JSON);

        assert!(!paths.graph.exists());
        assert!(!graphrag::hippo::hippo_dual_graph_path(&paths).exists());
        assert!(!graphrag::hippo::synaptic_weights_path(&paths).exists());

        let guest_work = AuthContext::Guest {
            token_id: "tok-p46-work".to_string(),
            label: "work-only".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_upper = AuthContext::Guest {
            token_id: "tok-p46-work-upper".to_string(),
            label: "work-upper".to_string(),
            scopes: vec!["WORK".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_empty = AuthContext::Guest {
            token_id: "tok-p46-empty".to_string(),
            label: "empty".to_string(),
            scopes: Vec::new(),
            permission: TokenPermission::ReadOnly,
        };
        let guest_blank = AuthContext::Guest {
            token_id: "tok-p46-blank".to_string(),
            label: "blank".to_string(),
            scopes: vec!["   ".to_string()],
            permission: TokenPermission::ReadOnly,
        };

        // 2. Empty store: LocalOpen, Master, and scoped ReadOnly guest succeed with ZERO disk writes
        for (auth, expected_scoped) in [
            (&AuthContext::LocalOpen, false),
            (&AuthContext::Master, false),
            (&guest_work, true),
        ] {
            let res = read_resource_scoped(&paths, uri, auth).unwrap();
            let payload = parse_json_content(&res, uri);
            assert_eq!(payload["ok"], true);
            assert_eq!(payload["wave2_ready"], true);
            assert_eq!(payload["prospective_ready"], true);
            assert_eq!(payload["dual_graph_persisted"], false);
            assert_eq!(payload["synaptic_weights_persisted"], false);
            assert_eq!(payload["tracked_synaptic_edges"], 0);
            assert_eq!(payload["code_impact_available"], false);
            assert_eq!(payload["scoped_guest"], expected_scoped);
            assert!(!paths.graph.exists());
            assert!(!graphrag::hippo::hippo_dual_graph_path(&paths).exists());
            assert!(!graphrag::hippo::synaptic_weights_path(&paths).exists());
        }

        // Empty-scope & blank-scope guests fail closed on empty store with ZERO disk writes
        for guest in [&guest_empty, &guest_blank] {
            let err = read_resource_scoped(&paths, uri, guest).unwrap_err();
            assert!(err.contains("forbidden"), "unexpected err: {err}");
            assert!(!paths.graph.exists());
        }

        // 3. Seeded store with dual-graph artifact, scoped synaptic weights, and repo-global code_impact
        let seeded_dir = tempdir().unwrap();
        let seeded_paths = StorePaths::from_root(seeded_dir.path().to_path_buf());
        std::fs::create_dir_all(&seeded_paths.graph).unwrap();

        let dual_graph_path = graphrag::hippo::hippo_dual_graph_path(&seeded_paths);
        atomic_write(&dual_graph_path, b"{}").unwrap();
        let dual_before = std::fs::read(&dual_graph_path).unwrap();

        let mut edges = BTreeMap::new();
        for (ns, a, b, multiplier) in [
            ("work", "phrase:prefetch_a", "passage:chk-w1", 1.40),
            ("work", "phrase:prefetch_b", "passage:chk-w2", 0.75),
            ("secret", "phrase:secret_x", "passage:chk-s1", 1.95),
        ] {
            let (edge_key, node_a, node_b) =
                graphrag::hippo::canonical_synaptic_edge_key(ns, a, b);
            edges.insert(
                edge_key.clone(),
                graphrag::hippo::SynapticEdgeRecord {
                    edge_key,
                    node_a,
                    node_b,
                    namespace: ns.to_string(),
                    multiplier,
                    ltp_count: 1,
                    ltd_count: 0,
                    last_updated: "2026-12-27T05:15:00Z".to_string(),
                    last_reason: "phase46_seed".to_string(),
                },
            );
        }
        let store = graphrag::hippo::SynapticWeightStore {
            version: graphrag::hippo::SYNAPTIC_WEIGHT_STORE_VERSION,
            updated_at: "2026-12-27T05:15:00Z".to_string(),
            total_ltp_events: 3,
            total_ltd_events: 0,
            total_decay_runs: 0,
            edges,
        };
        let weights_path = graphrag::hippo::synaptic_weights_path(&seeded_paths);
        atomic_write(&weights_path, &serde_json::to_vec(&store).unwrap()).unwrap();
        let weights_before = std::fs::read(&weights_path).unwrap();

        let code_impact_index = crate::graphrag::code_impact::CodeImpactIndex {
            version: 1,
            built_at: "2026-12-27T05:15:00Z".to_string(),
            root_dir: Some("/repo/private-topology".to_string()),
            files_indexed: vec!["src/lib.rs".to_string()],
            symbols: Vec::new(),
            edges: Vec::new(),
            routes: Vec::new(),
            mcp_tools: Vec::new(),
        };
        crate::graphrag::code_impact::save_code_impact(&seeded_paths, &code_impact_index).unwrap();
        let code_impact_path = crate::graphrag::code_impact::code_impact_path(&seeded_paths);
        let code_impact_before = std::fs::read(&code_impact_path).unwrap();

        // 4. Unscoped LocalOpen & Master see all 3 tracked edges and code_impact_available = true
        for auth in [&AuthContext::LocalOpen, &AuthContext::Master] {
            let res = read_resource_scoped(&seeded_paths, uri, auth).unwrap();
            let payload = parse_json_content(&res, uri);
            assert_eq!(payload["ok"], true);
            assert_eq!(payload["wave2_ready"], true);
            assert_eq!(payload["prospective_ready"], true);
            assert_eq!(payload["dual_graph_persisted"], true);
            assert_eq!(payload["synaptic_weights_persisted"], true);
            assert_eq!(payload["tracked_synaptic_edges"], 3);
            assert_eq!(payload["code_impact_available"], true);
            assert_eq!(payload["scoped_guest"], false);
            assert_eq!(std::fs::read(&dual_graph_path).unwrap(), dual_before);
            assert_eq!(std::fs::read(&weights_path).unwrap(), weights_before);
            assert_eq!(std::fs::read(&code_impact_path).unwrap(), code_impact_before);
        }

        // 5. Scoped ReadOnly guests see only "work" edges (2) and NEVER see repo-global code_impact
        for guest in [&guest_work, &guest_upper] {
            let res = read_resource_scoped(&seeded_paths, uri, guest).unwrap();
            let text = res["contents"][0]["text"].as_str().unwrap();
            assert!(!text.contains("secret"));
            assert!(!text.contains("private-topology"));

            let payload = parse_json_content(&res, uri);
            assert_eq!(payload["ok"], true);
            assert_eq!(payload["wave2_ready"], true);
            assert_eq!(payload["prospective_ready"], true);
            assert_eq!(payload["dual_graph_persisted"], true);
            assert_eq!(payload["synaptic_weights_persisted"], true);
            assert_eq!(payload["tracked_synaptic_edges"], 2);
            assert_eq!(payload["code_impact_available"], false);
            assert_eq!(payload["scoped_guest"], true);
            assert_eq!(std::fs::read(&dual_graph_path).unwrap(), dual_before);
            assert_eq!(std::fs::read(&weights_path).unwrap(), weights_before);
            assert_eq!(std::fs::read(&code_impact_path).unwrap(), code_impact_before);
        }

        // 6. Empty-scope and blank-scope guests fail closed on seeded store with ZERO disk writes
        for guest in [&guest_empty, &guest_blank] {
            let err = read_resource_scoped(&seeded_paths, uri, guest).unwrap_err();
            assert!(err.contains("forbidden"), "unexpected err: {err}");
            assert_eq!(std::fs::read(&dual_graph_path).unwrap(), dual_before);
            assert_eq!(std::fs::read(&weights_path).unwrap(), weights_before);
            assert_eq!(std::fs::read(&code_impact_path).unwrap(), code_impact_before);
        }
    }
}
