//! Deterministic verification and benchmark suite for PanyaForge v0.4:
//! 1. Stratified KV-Cache-Stable Context Packer (>= 85% multi-turn prefix stability across 10 turns,
//!    Anthropic cache_control, OpenAI prompt_cache_key, HTTP headers, epoch compaction, Thai+EN NFC,
//!    guest scope isolation & zero disk writes).
//! 2. Surprise-Gated & Information-Gain Memory Write (near-duplicate reinforcement in EN+TH,
//!    contradiction protection, breakthrough/postmortem salience elevation, namespace isolation).
//! 3. New Idea, Concept & Algorithm Lineage Graph + Dead-End Prevention Guard (backward-compat serde,
//!    typed concept edges, automatic falsified-idea warnings across recall/budget/prospective/proxy,
//!    sleep consolidation protection, guest isolation).
//! 4. Analogical New-Idea Bridge (CA3 verifiable cross-domain concept syntheses with explicit
//!    graph evidence paths, deterministic IDs, MCP action, guest isolation & zero disk writes).

use panyaforge::brain::consolidate::{
    compute_memory_retention, consolidate_memories_sleep, ConsolidationConfig,
};
use panyaforge::brain::memory::{
    load_all_memories, remember, remember_with_surprise_gate, SurpriseGateConfig,
    SurpriseWriteAction,
};
use panyaforge::brain::tokens::{AuthContext, TokenPermission};
use panyaforge::brain::types::{
    BrainIngestConfig, BrainProxyChatRequest, BrainProxyMessage, ConceptEdge, ConceptEdgeKind,
    IdeaStatus, MemoryItem, MemoryKind, RememberRequest, RetrievalMode,
};
use panyaforge::bridge::proxy::{
    extract_kv_cache_response_headers, handle_chat_completions_scoped,
};
use panyaforge::config::StorePaths;
use panyaforge::graphrag::concept_lineage::{
    build_concept_lineage_graph_scoped, find_falsified_dead_ends_scoped,
};
use panyaforge::graphrag::hippo::{
    build_hippo_adjacency, build_hippo_dual_graph, compute_dual_graph_stats,
    propose_analogical_idea_bridges, propose_analogical_idea_bridges_scoped,
    AnalogicalBridgeConfig, AnalogicalBridgeRequest, HippoDualGraph, HippoDualGraphStats,
    HippoPhraseNode, HippoTriple, HIPPO_DUAL_GRAPH_VERSION,
};
use panyaforge::mcp_brain::try_handle_brain_tool_scoped;
use panyaforge::rag::budget::{
    clear_stratified_session_cache, pack_adaptive_budget_scoped, pack_stratified_budget_scoped,
    BudgetPackRequest, StratifiedBudgetRequest,
};
use panyaforge::rag::packer::{
    common_prefix_bytes, format_anthropic_cached_system_blocks, pack_stratified_context,
    HotDeltaItem, StratifiedPackConfig, Stratum0Item, WorkingMemoryEntry, WorkingMemorySession,
    KV_CACHE_BOUNDARY_MARKER,
};
use panyaforge::rag::{predict_next_context_scoped, ProspectiveContextRequest};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;
use tempfile::tempdir;
use walkdir::WalkDir;

fn snapshot_tree(root: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    for entry in WalkDir::new(root).into_iter().filter_map(Result::ok) {
        if entry.file_type().is_file() {
            let rel = entry
                .path()
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            out.insert(rel, std::fs::read(entry.path()).unwrap());
        }
    }
    out
}

fn guest_auth(scopes: &[&str], permission: TokenPermission) -> AuthContext {
    AuthContext::Guest {
        token_id: "tok_v04_test".to_string(),
        label: "v04-guest".to_string(),
        scopes: scopes.iter().map(|s| (*s).to_string()).collect(),
        permission,
    }
}

fn call_mcp_structured(paths: &StorePaths, tool: &str, args: Value, auth: &AuthContext) -> Value {
    let map = args
        .as_object()
        .expect("tool args must be a JSON object")
        .clone();
    let val = try_handle_brain_tool_scoped(paths, tool, &map, auth)
        .unwrap_or_else(|| panic!("unknown MCP tool: {tool}"))
        .unwrap_or_else(|e| panic!("MCP tool {tool} failed: {e}"));
    val.get("structuredContent")
        .cloned()
        .unwrap_or_else(|| panic!("expected structuredContent in MCP result: {val}"))
}

// ============================================================================
// 1. Stratified KV-Cache-Stable Context Packer (10-Turn Stability & Benchmarks)
// ============================================================================

#[test]
fn test_v04_kvcache_10_turn_prefix_stability_and_epoch_compaction() {
    // Seed rich Stratum 0 (standing rules + pinned memories + Lv.2/Lv.3 skills).
    // Intentionally pass them in scrambled order to prove deterministic sorting.
    let stratum0 = vec![
        Stratum0Item {
            kind: "verified_skill".to_string(),
            id: "skill:rust-atomic-write".to_string(),
            title: "Atomic File Persistence Skill (Lv.3)".to_string(),
            namespace: "alpha".to_string(),
            body: "Always write JSONL and index snapshots to a sibling temp file, fsync, and atomically rename so crash recovery never leaves torn records. Applies to all brain store mutations.".to_string(),
        },
        Stratum0Item {
            kind: "standing_rule".to_string(),
            id: "rule:001-zero-unwrap".to_string(),
            title: "Production Error Handling Standing Rule".to_string(),
            namespace: "alpha".to_string(),
            body: "Never call unwrap() or expect() on fallible I/O or parser paths in production library modules; propagate typed anyhow::Result with contextual error messages. ห้ามใช้ unwrap ในโค้ด production เด็ดขาด".to_string(),
        },
        Stratum0Item {
            kind: "standing_rule".to_string(),
            id: "rule:002-scope-isolation".to_string(),
            title: "Fail-Closed Tenant Scope Isolation Rule".to_string(),
            namespace: "alpha".to_string(),
            body: "Every read-only scoped query for guest tokens must enforce narrow_scopes() fail-closed filtering and guarantee zero disk writes inside the brain store directory.".to_string(),
        },
        Stratum0Item {
            kind: "pinned_memory".to_string(),
            id: "mem:arch-kvcache".to_string(),
            title: "KV-Cache Prefix Architecture".to_string(),
            namespace: "alpha".to_string(),
            body: "Partition prompt context into Stratum 0 (Frozen System Prefix), Stratum 1 (Warm Append-Only Working Memory), and Stratum 2 (Hot Turn Delta after cache boundary). Zero volatile timestamps or fluctuating floats in Stratum 0.".to_string(),
        },
        Stratum0Item {
            kind: "pinned_memory".to_string(),
            id: "mem:thai-utf8".to_string(),
            title: "Thai UTF-8 Grapheme Safety".to_string(),
            namespace: "alpha".to_string(),
            body: "ระบบต้องรองรับข้อความภาษาไทยและอังกฤษร่วมกันอย่างปลอดภัย โดยใช้การตัดข้อความตามขอบเขตอักขระ UTF-8 และปรับรูป Unicode NFC เพื่อไม่ให้ prefix hash แตก".to_string(),
        },
        Stratum0Item {
            kind: "verified_skill".to_string(),
            id: "skill:bilingual-bm25".to_string(),
            title: "Bilingual Thai+EN BM25 Indexing Skill (Lv.2)".to_string(),
            namespace: "alpha".to_string(),
            body: "Combine ASCII token stemming with Thai character trigram extraction so compound Thai queries match without requiring external NLP libraries.".to_string(),
        },
    ];

    let mut reversed_stratum0 = stratum0.clone();
    reversed_stratum0.reverse();

    let mut session = WorkingMemorySession::new("bench-session-10t", "alpha");
    let cfg = StratifiedPackConfig {
        total_budget_tokens: 4_096,
        stratum0_ratio: 0.45,
        stratum1_ratio: 0.40,
        stratum2_max_ratio: 0.15,
        scope_fingerprint: "alpha".to_string(),
    };

    // Turn 1 seeds a stable working memory fact; turns 2..10 run distinct hot turn deltas.
    let mut prefix_hashes = Vec::new();
    let mut hit_ratios = Vec::new();
    let mut byte_stabilities = Vec::new();
    let mut prev_full_text = String::new();

    for turn in 1..=10usize {
        let s0_input = if turn % 2 == 0 {
            &reversed_stratum0
        } else {
            &stratum0
        };
        let new_working = if turn == 1 {
            vec![WorkingMemoryEntry {
                id: "wm-decision-01".to_string(),
                kind: "decision".to_string(),
                title: "Session Goal".to_string(),
                namespace: "alpha".to_string(),
                body: "Evaluating KV-cache prefix stability across 10 multi-turn agent queries with deterministic ordering.".to_string(),
                rendered_line: String::new(),
                token_estimate: 0,
            }]
        } else if turn == 5 {
            // Appending a new working fact strictly at the tail of Stratum 1 preserves prior prefix bytes!
            vec![WorkingMemoryEntry {
                id: "wm-decision-02".to_string(),
                kind: "project_fact".to_string(),
                title: "Turn 5 Finding".to_string(),
                namespace: "alpha".to_string(),
                body: "Confirmed append-only Stratum 1 preserves prior prefix bytes without reordering.".to_string(),
                rendered_line: String::new(),
                token_estimate: 0,
            }]
        } else {
            Vec::new()
        };

        let hot_delta = vec![HotDeltaItem {
            id: format!("hot-turn-{turn}"),
            category: "evidence".to_string(),
            title: format!("Turn {turn} Hot Hit"),
            source: format!("turn-{turn}.rs"),
            body: format!(
                "Query-specific delta for turn {turn}: inspecting module_{turn} latency and Thai note รอบที่ {turn}."
            ),
            score: 0.91,
        }];

        let packed =
            pack_stratified_context(s0_input, &new_working, &hot_delta, Some(&mut session), &cfg);

        // Stratum 0 must never contain volatile fields or boundary markers.
        assert!(!packed.stratum0_text.is_empty());
        assert!(packed.full_text.contains(KV_CACHE_BOUNDARY_MARKER));
        assert!(packed.full_text.starts_with(&packed.cacheable_prefix_text));

        prefix_hashes.push(packed.telemetry.prefix_hash.clone());
        if turn >= 2 {
            assert_eq!(
                packed.telemetry.cache_break_reason, None,
                "turn {turn} must not break KV-cache prefix"
            );
            let overlap = common_prefix_bytes(&prev_full_text, &packed.full_text);
            let byte_stability = overlap as f64 / packed.full_text.len().max(1) as f64;
            byte_stabilities.push(byte_stability);
            hit_ratios.push(packed.telemetry.estimated_kv_cache_hit_ratio);
            assert!(
                byte_stability >= 0.85,
                "turn {turn} byte stability {:.4} < 0.85",
                byte_stability
            );
            assert!(
                packed.telemetry.estimated_kv_cache_hit_ratio >= 0.85,
                "turn {turn} estimated KV-cache hit ratio {:.4} < 0.85",
                packed.telemetry.estimated_kv_cache_hit_ratio
            );
        }

        // Verify Anthropic cache_control block formatting:
        // cache_control: {"type": "ephemeral"} strictly on block 0 (cacheable prefix), NOT on Stratum 2.
        let blocks = format_anthropic_cached_system_blocks(&packed, None);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["cache_control"], json!({"type": "ephemeral"}));
        assert!(blocks[1].get("cache_control").is_none());

        prev_full_text = packed.full_text.clone();
    }

    // All 10 turns must produce the EXACT same SHA-256 Stratum 0 prefix_hash (even with reversed input!).
    let first_hash = &prefix_hashes[0];
    assert_eq!(first_hash.len(), 64);
    for (idx, h) in prefix_hashes.iter().enumerate() {
        assert_eq!(h, first_hash, "turn {} prefix_hash drifted", idx + 1);
    }

    let avg_hit_ratio = hit_ratios.iter().sum::<f64>() / hit_ratios.len() as f64;
    let avg_byte_stability = byte_stabilities.iter().sum::<f64>() / byte_stabilities.len() as f64;
    let min_byte_stability = byte_stabilities
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    eprintln!(
        "[BENCHMARK] 10-Turn KV-Cache Packer: avg_hit_ratio={:.2}%, avg_byte_stability={:.2}%, min_byte_stability={:.2}%",
        avg_hit_ratio * 100.0,
        avg_byte_stability * 100.0,
        min_byte_stability * 100.0
    );
    assert!(avg_hit_ratio >= 0.88);
    assert!(avg_byte_stability >= 0.88);

    // Trigger Stratum 1 budget overflow -> clean RAPTOR checkpoint compaction increments session_epoch.
    let tight_cfg = StratifiedPackConfig {
        total_budget_tokens: 1_200,
        stratum0_ratio: 0.70,
        stratum1_ratio: 0.08,
        stratum2_max_ratio: 0.22,
        scope_fingerprint: "alpha".to_string(),
    };
    let overflow_entries: Vec<WorkingMemoryEntry> = (0..12)
        .map(|i| WorkingMemoryEntry {
            id: format!("wm-overflow-{i}"),
            kind: "decision".to_string(),
            title: format!("Overflow Fact {i}"),
            namespace: "alpha".to_string(),
            body: format!("Long session working memory decision #{i} with enough tokens to force Stratum 1 compaction checkpoint cleanly."),
            rendered_line: String::new(),
            token_estimate: 0,
        })
        .collect();
    let compacted = pack_stratified_context(
        &stratum0,
        &overflow_entries,
        &[],
        Some(&mut session),
        &tight_cfg,
    );
    assert!(
        compacted.telemetry.session_epoch >= 2,
        "expected epoch bump on compaction, got {}",
        compacted.telemetry.session_epoch
    );
    assert_eq!(
        compacted.telemetry.cache_break_reason.as_deref(),
        Some("stratum1_compaction_epoch_bump")
    );

    // Mutate Stratum 0 -> detects stratum0_prefix_changed and changes SHA-256 prefix_hash.
    let mut modified_s0 = stratum0.clone();
    modified_s0[0].body.push_str(" Updated standing policy.");
    let broken = pack_stratified_context(&modified_s0, &[], &[], Some(&mut session), &cfg);
    assert_ne!(&broken.telemetry.prefix_hash, first_hash);
    assert_eq!(
        broken.telemetry.cache_break_reason.as_deref(),
        Some("stratum0_prefix_changed")
    );

    // Verify Unicode NFC normalization equivalence (combining acute accent NFD vs NFC).
    let nfc_item = vec![Stratum0Item {
        kind: "standing_rule".to_string(),
        id: "rule:nfc".to_string(),
        title: "Caf\u{00E9} กำแพง".to_string(),
        namespace: "alpha".to_string(),
        body: "Use NFC normalization for Caf\u{00E9} and กำแพง ผู้พัฒนา.".to_string(),
    }];
    let nfd_item = vec![Stratum0Item {
        kind: "standing_rule".to_string(),
        id: "rule:nfc".to_string(),
        title: "Cafe\u{0301} กำแพง".to_string(),
        namespace: "alpha".to_string(),
        body: "Use NFC normalization for Cafe\u{0301} and กำแพง ผู้พัฒนา.".to_string(),
    }];
    let mut s_a = WorkingMemorySession::new("nfc-a", "alpha");
    let mut s_b = WorkingMemorySession::new("nfc-b", "alpha");
    let p_a = pack_stratified_context(&nfc_item, &[], &[], Some(&mut s_a), &cfg);
    let p_b = pack_stratified_context(&nfd_item, &[], &[], Some(&mut s_b), &cfg);
    assert_eq!(p_a.telemetry.prefix_hash, p_b.telemetry.prefix_hash);
}

#[tokio::test]
async fn test_v04_proxy_kvcache_10_turns_provider_hints_headers_and_guest_isolation() {
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    clear_stratified_session_cache(&paths, None);

    // Seed alpha Stratum 0 rules + pinned memories (substantial prefix for >= 85% cache hit).
    for (idx, (title, body)) in [
        (
            "Alpha Standing Rule 1",
            "Always enforce strict zero-disk-write isolation for guest tokens and validate namespace scopes fail-closed before loading index shards or knowledge graphs.",
        ),
        (
            "Alpha Standing Rule 2",
            "Maintain deterministic canonical ordering in Stratum 0 frozen prefix with zero volatile timestamps, zero dynamic access counts, and zero fluctuating similarity scores.",
        ),
        (
            "Alpha Pinned Architecture",
            "AlphaCore runs on pure Rust local storage with atomic JSONL writes, Thai+EN bilingual BM25 trigram tokenization, and HippoRAG dual-graph PPR retrieval.",
        ),
        (
            "Alpha Thai Guideline",
            "ห้ามตัดข้อความภาษาไทยกลางสระหรือวรรณยุกต์ และต้องบันทึกเหตุผลเมื่อทดลองอัลกอริทึมไม่สำเร็จเพื่อป้องกันการทำงานซ้ำซ้อน",
        ),
        (
            "Alpha Security Policy",
            "Never echo raw API keys, bearer tokens, or local filesystem paths in error responses or packed context snippets; always route text through redact_secrets before serialization.",
        ),
        (
            "Alpha Verification Checklist",
            "Every architecture change must pass cargo clippy --all-targets -- -D warnings, full unit and integration tests, and the exact MCP tool/resource/prompt compatibility contract.",
        ),
    ]
    .iter()
    .enumerate()
    {
        remember(
            &paths,
            RememberRequest {
                content: (*body).to_string(),
                title: Some((*title).to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("alpha".to_string()),
                tags: vec!["standing_rule".to_string(), format!("r{idx}")],
                importance: Some(0.95),
                pinned: true,
                ..Default::default()
            },
        )
        .unwrap();
    }

    // Seed non-pinned searchable memories so Stratum 2 retrieves genuine hot per-turn hits.
    for (title, body) in [
        (
            "AlphaCore Retrieval Step Latency",
            "AlphaCore retrieval step executes bilingual BM25 plus local vector hybrid search in under 2ms with Thai grapheme safety.",
        ),
        (
            "AlphaCore Proxy Cache Key Format",
            "AlphaCore proxy derives prompt_cache_key from the first 16 hex chars of Stratum 0 SHA-256 and appends session epoch.",
        ),
    ] {
        remember(
            &paths,
            RememberRequest {
                content: body.to_string(),
                title: Some(title.to_string()),
                kind: Some(MemoryKind::ProjectFact),
                namespace: Some("alpha".to_string()),
                importance: Some(0.75),
                pinned: false,
                ..Default::default()
            },
        )
        .unwrap();
    }

    // Seed beta secret pinned rule — MUST NEVER leak into alpha!
    remember(
        &paths,
        RememberRequest {
            content: "BetaSecretVaultToken: TOP_SECRET_BETA_ONLY_RULE_9999".to_string(),
            title: Some("Beta Secret Standing Rule".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("beta".to_string()),
            tags: vec!["standing_rule".to_string()],
            importance: Some(0.99),
            pinned: true,
            ..Default::default()
        },
    )
    .unwrap();

    // Ingest & index so RAG hits work.
    panyaforge::brain::ingest::ingest_brain(
        &paths,
        &BrainIngestConfig {
            namespace: "alpha".to_string(),
            include_sessions: false,
            include_memories: true,
            include_ocr_asr: false,
            ..Default::default()
        },
    )
    .unwrap();
    panyaforge::rag::index_brain(&paths).unwrap();

    let alpha_scopes = vec!["alpha".to_string()];
    let before_files = snapshot_tree(dir.path());

    // Run 10 turns via OpenAI-compatible proxy using `panyaforge-kvcache`.
    let mut first_hash = String::new();
    let mut hit_ratios = Vec::new();
    for turn in 1..=10usize {
        let provider = if turn % 2 == 0 { "anthropic" } else { "openai" };
        let req = BrainProxyChatRequest {
            model: "panyaforge-kvcache".to_string(),
            messages: vec![BrainProxyMessage {
                role: "user".to_string(),
                content: format!(
                    "Turn {turn}: explain AlphaCore retrieval step {turn} and Thai safety"
                ),
            }],
            retrieval_mode: RetrievalMode::Hybrid,
            namespace: Some("alpha".to_string()),
            top_k: 4,
            max_context_tokens: 2_048,
            dry_run: true,
            session_id: Some("proxy-10turn-alpha".to_string()),
            enable_kv_cache_hints: true,
            cache_provider: Some(provider.to_string()),
            ..Default::default()
        };

        let resp = handle_chat_completions_scoped(&paths, req, Some(&alpha_scopes))
            .await
            .expect("proxy kvcache call");

        let kv = &resp["panyaforge_context"]["kv_cache"];
        let prefix_hash = kv["prefix_hash"].as_str().expect("prefix_hash").to_string();
        if turn == 1 {
            first_hash = prefix_hash.clone();
        } else {
            assert_eq!(
                prefix_hash, first_hash,
                "turn {turn} proxy prefix_hash drifted"
            );
            assert!(
                kv["cache_break_reason"].is_null(),
                "turn {turn} unexpected cache_break_reason: {:?}",
                kv["cache_break_reason"]
            );
            let ratio = kv["estimated_kv_cache_hit_ratio"].as_f64().unwrap();
            hit_ratios.push(ratio);
            assert!(ratio >= 0.85, "turn {turn} proxy hit ratio {ratio:.4} < 0.85");
        }

        // Verify provider cache hints on dry-run upstream_payload_preview.
        let upstream = &resp["panyaforge_context"]["upstream_payload_preview"];
        if provider == "anthropic" {
            let sys_content = &upstream["messages"][0]["content"];
            assert!(
                sys_content.is_array(),
                "anthropic dialect should emit structured content blocks"
            );
            assert_eq!(
                sys_content[0]["cache_control"],
                json!({"type": "ephemeral"})
            );
        } else {
            let key = upstream["prompt_cache_key"]
                .as_str()
                .expect("openai dialect should emit prompt_cache_key");
            assert!(key.starts_with("pf-kv-"));
        }

        // Verify HTTP metadata headers extraction.
        let headers = extract_kv_cache_response_headers(&resp);
        assert!(headers
            .iter()
            .any(|(k, v)| *k == "x-panyaforge-prefix-hash" && v == &first_hash));
        assert!(headers.iter().any(|(k, _)| *k == "x-panyaforge-kv-hit-ratio"));
        assert!(headers
            .iter()
            .any(|(k, _)| *k == "x-panyaforge-stratum-tokens"));
        assert!(headers
            .iter()
            .any(|(k, _)| *k == "x-panyaforge-prompt-cache-key"));

        // Verify beta NEVER leaks into alpha response!
        let resp_json = resp.to_string();
        assert!(!resp_json.contains("BetaSecretVaultToken"));
        assert!(!resp_json.contains("TOP_SECRET_BETA_ONLY_RULE_9999"));
    }

    // Zero disk writes invariant for scoped guest proxy calls!
    let after_files = snapshot_tree(dir.path());
    assert_eq!(
        before_files, after_files,
        "scoped KV-cache proxy calls must perform ZERO disk writes"
    );

    let avg_proxy_hit = hit_ratios.iter().sum::<f64>() / hit_ratios.len() as f64;
    eprintln!(
        "[BENCHMARK] 10-Turn Proxy /v1/chat/completions (panyaforge-kvcache): avg_kv_hit_ratio={:.2}%",
        avg_proxy_hit * 100.0
    );
    assert!(avg_proxy_hit >= 0.85);
}

// ============================================================================
// 2. Surprise-Gated & Information-Gain Memory Write
// ============================================================================

#[test]
fn test_v04_surprise_gate_dedup_contradiction_and_salience() {
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    let cfg = SurpriseGateConfig::default();

    // 1. First novel EN memory -> created.
    let r1 = remember_with_surprise_gate(
        &paths,
        RememberRequest {
            content: "Use atomic write-to-temp then rename for all JSONL brain storage files."
                .to_string(),
            title: Some("Atomic JSONL Writes".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("alpha".to_string()),
            importance: Some(0.60),
            ..Default::default()
        },
        &cfg,
    )
    .unwrap();
    assert!(matches!(
        r1.action,
        SurpriseWriteAction::CreatedNew | SurpriseWriteAction::CreatedHighSurprise
    ));
    let id1 = r1.memory.id.clone();

    // 2. Near-duplicate EN write -> reinforced existing memory, NO new card created!
    let r2 = remember_with_surprise_gate(
        &paths,
        RememberRequest {
            content: "Always use atomic write-to-temp then rename for all JSONL brain storage files"
                .to_string(),
            title: Some("Atomic JSONL Writes".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("alpha".to_string()),
            importance: Some(0.60),
            ..Default::default()
        },
        &cfg,
    )
    .unwrap();
    assert_eq!(r2.action, SurpriseWriteAction::ReinforcedExisting);
    assert_eq!(r2.memory.id, id1);
    assert!(r2.memory.access_count >= 1);
    assert!(r2.memory.importance > 0.60);
    assert!(r2.assessment.surprise_score < cfg.low_surprise_threshold);

    // 3. Contradiction against existing rule -> high surprise, NEVER collapsed!
    let r3 = remember_with_surprise_gate(
        &paths,
        RememberRequest {
            content: "Do NOT use atomic write-to-temp then rename for JSONL brain storage files on NFS mounts because rename fails across mount points."
                .to_string(),
            title: Some("Atomic JSONL NFS Exception".to_string()),
            kind: Some(MemoryKind::BugFix),
            namespace: Some("alpha".to_string()),
            importance: Some(0.60),
            ..Default::default()
        },
        &cfg,
    )
    .unwrap();
    assert_eq!(r3.action, SurpriseWriteAction::CreatedHighSurprise);
    assert_ne!(r3.memory.id, id1);
    assert!(r3.assessment.is_contradiction);
    assert!(r3.salience_boost_applied > 0.0);
    assert!(r3.memory.importance > 0.60);

    // 4. Thai near-duplicate reinforcement!
    let th1 = remember_with_surprise_gate(
        &paths,
        RememberRequest {
            content: "ห้ามใช้ unwrap ในโค้ด production ให้จัดการ error ด้วย Result เสมอ"
                .to_string(),
            title: Some("กฎจัดการ Error".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("alpha".to_string()),
            importance: Some(0.70),
            ..Default::default()
        },
        &cfg,
    )
    .unwrap();
    let th2 = remember_with_surprise_gate(
        &paths,
        RememberRequest {
            content: "ห้ามใช้ unwrap ในโค้ด production ให้จัดการ error ด้วย Result เสมอครับ"
                .to_string(),
            title: Some("กฎจัดการ Error".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("alpha".to_string()),
            importance: Some(0.70),
            ..Default::default()
        },
        &cfg,
    )
    .unwrap();
    assert_eq!(th2.action, SurpriseWriteAction::ReinforcedExisting);
    assert_eq!(th2.memory.id, th1.memory.id);

    // 5. Same content in DIFFERENT namespace ("beta") must NOT reinforce "alpha"!
    let beta_r = remember_with_surprise_gate(
        &paths,
        RememberRequest {
            content: "Use atomic write-to-temp then rename for all JSONL brain storage files."
                .to_string(),
            title: Some("Atomic JSONL Writes".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("beta".to_string()),
            importance: Some(0.60),
            ..Default::default()
        },
        &cfg,
    )
    .unwrap();
    assert_ne!(beta_r.action, SurpriseWriteAction::ReinforcedExisting);
    assert_ne!(beta_r.memory.id, id1);

    // 6. Breakthrough / Benchmarked discovery gets elevated initial salience via MCP tool!
    let mcp_res = call_mcp_structured(
        &paths,
        "panyaforge_brain_remember",
        json!({
            "content": "Benchmarked quantized SIMD cosine kernel on 100k vectors; achieved 3.4x throughput with zero recall loss.",
            "title": "Quantized SIMD Cosine Breakthrough",
            "kind": "decision",
            "namespace": "alpha",
            "importance": 0.55,
            "idea_status": "benchmarked",
            "benchmark_delta": "+240% throughput, -0.0% recall@10",
            "surprise_gate": true
        }),
        &AuthContext::LocalOpen,
    );
    assert_eq!(mcp_res["surprise_action"], json!("created_high_surprise"));
    assert!(mcp_res["salience_boost_applied"].as_f64().unwrap() > 0.0);
    assert!(mcp_res["memory"]["importance"].as_f64().unwrap() > 0.55);

    // Total cards in alpha: r1, r3, th1, mcp_breakthrough = 4 (NOT 6 — 2 duplicates collapsed!).
    let alpha_count = load_all_memories(&paths)
        .unwrap()
        .into_iter()
        .filter(|m| m.namespace == "alpha")
        .count();
    assert_eq!(alpha_count, 4);
    eprintln!(
        "[BENCHMARK] Surprise-Gate Dedup: 6 writes -> 4 stored cards (33.3% duplicate reduction), contradiction_surprise={:.2}, dup_surprise={:.2}",
        r3.assessment.surprise_score,
        r2.assessment.surprise_score
    );
}

// ============================================================================
// 3. Concept / Algorithm Lineage Graph + Dead-End Prevention Guard
// ============================================================================

#[test]
fn test_v04_concept_lineage_dead_end_prevention_and_backward_compat() {
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    // 1. Legacy backward-compat deserialization (no v0.4 fields present).
    let legacy_json = json!({
        "id": "mem-legacy-001",
        "content": "Legacy memory card without idea_status or concept_edges.",
        "title": "Legacy Card",
        "kind": "semantic",
        "namespace": "alpha",
        "tags": [],
        "source_agent": "legacy",
        "importance": 0.7,
        "pinned": false,
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
        "access_count": 0,
        "content_hash": "legacyhash",
        "metadata": {}
    });
    let legacy_item: MemoryItem =
        serde_json::from_value(legacy_json).expect("legacy MemoryItem must deserialize cleanly");
    assert_eq!(legacy_item.idea_status, None);
    assert!(legacy_item.derived_from.is_empty());
    assert_eq!(legacy_item.falsified_reason, None);
    assert!(legacy_item.concept_edges.is_empty());

    // 2. Seed evolving algorithm lineage in `alpha`:
    //    v1 (Falsified dead-end) <- v2 (Benchmarked refines/falsifies v1) <- v3 (Proven)
    let v1_reason =
        "O(N^2) dense cosine matrix caused OOM above 50k chunks on 16GB RAM (แรมไม่พอเมื่อข้อมูลเกิน 50k)";
    let v1 = remember(
        &paths,
        RememberRequest {
            content: "Algorithm V1 DenseMatrixReranker: precompute full pairwise cosine similarity matrix for all chunks in RAM.".to_string(),
            title: Some("DenseMatrixReranker v1".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("alpha".to_string()),
            tags: vec!["algorithm".to_string(), "reranker".to_string()],
            importance: Some(0.75),
            idea_status: Some(IdeaStatus::Falsified),
            falsified_reason: Some(v1_reason.to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    let v2 = remember(
        &paths,
        RememberRequest {
            content: "Algorithm V2 SparseBucketReranker: compute cosine similarity only on top-256 BM25 candidate buckets.".to_string(),
            title: Some("SparseBucketReranker v2".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("alpha".to_string()),
            tags: vec!["algorithm".to_string(), "reranker".to_string()],
            importance: Some(0.85),
            idea_status: Some(IdeaStatus::Benchmarked),
            derived_from: vec![v1.id.clone()],
            benchmark_delta: Some("-78% peak RAM, 12x faster p99 latency".to_string()),
            concept_edges: vec![
                ConceptEdge {
                    target_id: v1.id.clone(),
                    kind: ConceptEdgeKind::Refines,
                    note: Some("Replaces full matrix with top-256 bucket scoring".to_string()),
                },
                ConceptEdge {
                    target_id: v1.id.clone(),
                    kind: ConceptEdgeKind::Falsifies,
                    note: Some("Proves dense matrix is unnecessary for top-k recall".to_string()),
                },
                ConceptEdge {
                    target_id: v1.id.clone(),
                    kind: ConceptEdgeKind::BenchmarkedAgainst,
                    note: Some("Evaluated on 100k Thai+EN corpus".to_string()),
                },
            ],
            ..Default::default()
        },
    )
    .unwrap();

    let v3 = remember(
        &paths,
        RememberRequest {
            content: "Algorithm V3 AdaptiveBucketReranker: dynamically sizes candidate bucket by query entropy.".to_string(),
            title: Some("AdaptiveBucketReranker v3".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("alpha".to_string()),
            tags: vec!["algorithm".to_string(), "reranker".to_string()],
            importance: Some(0.90),
            idea_status: Some(IdeaStatus::Proven),
            derived_from: vec![v2.id.clone()],
            concept_edges: vec![
                ConceptEdge {
                    target_id: v2.id.clone(),
                    kind: ConceptEdgeKind::Refines,
                    note: None,
                },
                ConceptEdge {
                    target_id: "concept:hnsw-ef-search".to_string(),
                    kind: ConceptEdgeKind::AnalogousTo,
                    note: Some("Adaptive candidate beam similar to dynamic efSearch".to_string()),
                },
            ],
            ..Default::default()
        },
    )
    .unwrap();

    // Seed a falsified idea in `beta` to verify strict tenant isolation.
    remember(
        &paths,
        RememberRequest {
            content: "BetaFalsifiedAlgo: dense cosine reranker in beta namespace".to_string(),
            title: Some("Beta DenseMatrixReranker".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("beta".to_string()),
            idea_status: Some(IdeaStatus::Falsified),
            falsified_reason: Some("BETA_SECRET_FAILURE_REASON".to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    // Sync into corpus & build knowledge graph to verify typed edge extraction.
    panyaforge::brain::ingest::ingest_brain(
        &paths,
        &BrainIngestConfig {
            namespace: "alpha".to_string(),
            include_sessions: false,
            include_memories: true,
            include_ocr_asr: false,
            ..Default::default()
        },
    )
    .unwrap();
    let _report = panyaforge::graphrag::build_graph_from_brain(&paths).unwrap();
    let graph = panyaforge::graphrag::graph::load_graph(&paths)
        .unwrap()
        .expect("knowledge graph snapshot");
    let relations: Vec<&str> = graph.edges.iter().map(|e| e.relation.as_str()).collect();
    assert!(relations.contains(&"REFINES"), "expected REFINES graph edge");
    assert!(
        relations.contains(&"FALSIFIES"),
        "expected FALSIFIES graph edge"
    );
    assert!(
        relations.contains(&"BENCHMARKED_AGAINST"),
        "expected BENCHMARKED_AGAINST graph edge"
    );
    assert!(
        relations.contains(&"ANALOGOUS_TO"),
        "expected ANALOGOUS_TO graph edge"
    );

    let alpha_scopes = vec!["alpha".to_string()];
    let before_files = snapshot_tree(dir.path());

    // 3. Verify Concept Lineage Graph structure (scoped to alpha, zero disk writes).
    let lineage =
        build_concept_lineage_graph_scoped(&paths, Some("alpha"), Some(&alpha_scopes)).unwrap();
    assert_eq!(lineage.nodes.len(), 3);
    assert!(lineage
        .edges
        .iter()
        .any(|e| e.kind == ConceptEdgeKind::Refines));
    assert!(lineage
        .edges
        .iter()
        .any(|e| e.kind == ConceptEdgeKind::Falsifies));
    assert!(lineage
        .edges
        .iter()
        .any(|e| e.kind == ConceptEdgeKind::AnalogousTo));
    assert!(lineage
        .edges
        .iter()
        .any(|e| e.kind == ConceptEdgeKind::BenchmarkedAgainst));

    // 4. Verify Dead-End Prevention Guard surfaces v1 with EXACT falsified_reason (EN + TH).
    let en_warnings = find_falsified_dead_ends_scoped(
        &paths,
        "How should we build a dense cosine similarity matrix reranker?",
        Some("alpha"),
        5,
        Some(&alpha_scopes),
    )
    .unwrap();
    assert!(!en_warnings.is_empty(), "expected EN dead-end warning");
    assert_eq!(en_warnings[0].memory_id, v1.id);
    assert_eq!(en_warnings[0].falsified_reason, v1_reason);
    assert!(
        en_warnings[0].evolved_into.contains(&v2.id),
        "dead-end warning should point to successor v2"
    );
    assert!(en_warnings
        .iter()
        .all(|w| !w.falsified_reason.contains("BETA_SECRET_FAILURE_REASON")));

    let th_warnings = find_falsified_dead_ends_scoped(
        &paths,
        "ช่วยออกแบบ reranker ที่คำนวณเมทริกซ์แล้วแรมไม่พอเมื่อข้อมูลเกิน 50k",
        Some("alpha"),
        5,
        Some(&alpha_scopes),
    )
    .unwrap();
    assert!(!th_warnings.is_empty(), "expected Thai dead-end warning");
    assert_eq!(th_warnings[0].memory_id, v1.id);

    // 5. Verify automatic surfacing in Budget Packer, Stratified Packer, Prospective Prefetch, and MCP Recall!
    let adaptive = pack_adaptive_budget_scoped(
        &paths,
        BudgetPackRequest {
            query: "DenseMatrixReranker pairwise cosine similarity matrix".to_string(),
            token_budget: 2_048,
            namespace: Some("alpha".to_string()),
            ..Default::default()
        },
        Some(&alpha_scopes),
    )
    .unwrap();
    assert!(!adaptive.dead_end_warnings.is_empty());
    assert!(adaptive
        .packed_prompt
        .contains("Dead-End Prevention Warnings"));
    assert!(adaptive.packed_prompt.contains(v1_reason));

    let stratified = pack_stratified_budget_scoped(
        &paths,
        StratifiedBudgetRequest {
            query: "DenseMatrixReranker pairwise cosine similarity matrix".to_string(),
            token_budget: 2_048,
            namespace: Some("alpha".to_string()),
            session_id: Some("dead-end-session".to_string()),
            ..Default::default()
        },
        Some(&alpha_scopes),
    )
    .unwrap();
    assert!(!stratified.dead_end_warnings.is_empty());
    assert!(stratified.packed.stratum2_text.contains(v1_reason));
    assert!(!stratified
        .packed
        .stratum0_text
        .contains("BETA_SECRET_FAILURE_REASON"));

    let prospective = predict_next_context_scoped(
        &paths,
        &ProspectiveContextRequest {
            query: "DenseMatrixReranker cosine matrix".to_string(),
            namespace: Some("alpha".to_string()),
            ..Default::default()
        },
        Some(&alpha_scopes),
    )
    .unwrap();
    assert!(prospective
        .decision_warnings
        .iter()
        .any(|w| w.status == "falsified" && w.summary.contains(v1_reason)));

    // Zero disk writes invariant for all read-only scoped calls above!
    let after_files = snapshot_tree(dir.path());
    assert_eq!(before_files, after_files);

    let guest_alpha = guest_auth(&["alpha"], TokenPermission::ReadOnly);
    let mcp_recall = call_mcp_structured(
        &paths,
        "panyaforge_brain_recall",
        json!({
            "query": "DenseMatrixReranker cosine matrix",
            "namespace": "alpha"
        }),
        &guest_alpha,
    );
    assert!(mcp_recall["dead_end_warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w["memory_id"] == json!(v1.id) && w["falsified_reason"] == json!(v1_reason)));

    // 6. Retention bonus & sleep consolidation protection for Falsified ideas!
    let ret_falsified = compute_memory_retention(std::slice::from_ref(&v1), 0.25);
    let mut plain_copy = v1.clone();
    plain_copy.idea_status = None;
    let ret_plain = compute_memory_retention(std::slice::from_ref(&plain_copy), 0.25);
    assert!(
        ret_falsified[0].stability_days > ret_plain[0].stability_days + 50.0,
        "Falsified idea should receive +60d stability bonus ({} vs {})",
        ret_falsified[0].stability_days,
        ret_plain[0].stability_days
    );

    assert_eq!(v3.idea_status, Some(IdeaStatus::Proven));
    let sleep_report = consolidate_memories_sleep(
        &paths,
        &ConsolidationConfig {
            scope: Some("alpha".to_string()),
            min_similarity: 0.20,
            commit: true,
            ..Default::default()
        },
    )
    .unwrap();
    let v1_after = load_all_memories(&paths)
        .unwrap()
        .into_iter()
        .find(|m| m.id == v1.id)
        .expect("Falsified idea v1 must remain intact after sleep consolidation");
    assert_eq!(v1_after.idea_status, Some(IdeaStatus::Falsified));
    assert_eq!(v1_after.falsified_reason.as_deref(), Some(v1_reason));
    assert!(sleep_report.total_active_memories >= 3);
}

// ============================================================================
// 4. Analogical New-Idea Bridge (CA3 Cross-Domain Synthesis with Evidence Paths)
// ============================================================================

fn build_cross_domain_dual_graph() -> HippoDualGraph {
    let mut phrases = Vec::new();
    let mut add_node = |id: &str, name: &str, doc_freq: usize, ns: &str| {
        phrases.push(HippoPhraseNode {
            id: id.to_string(),
            surface: name.to_string(),
            canonical: name.to_ascii_lowercase(),
            aliases: Vec::new(),
            entity_type: "concept".to_string(),
            doc_freq,
            idf_weight: 2.2,
            namespaces: vec![ns.to_string()],
            passage_ids: vec![format!("passage:{id}")],
            degree: 0,
        });
    };

    // Domain A: Distributed Cache / Prefix Hashing
    add_node("phrase:radix_prefix_tree", "RadixPrefixTree", 5, "alpha");
    add_node("phrase:kv_cache_stratum", "KvCacheStratum", 4, "alpha");
    // Domain B: Hippocampal Memory / Pattern Separation
    add_node(
        "phrase:dentate_pattern_sep",
        "DentatePatternSeparation",
        5,
        "alpha",
    );
    add_node("phrase:ca3_attractor", "Ca3AttractorMemory", 4, "alpha");
    // Shared verifiable bridge witnesses (2-hop)
    add_node(
        "phrase:collision_guard",
        "CollisionSuppressionGuard",
        3,
        "alpha",
    );
    add_node(
        "phrase:sparse_orthogonal_hash",
        "SparseOrthogonalHashing",
        3,
        "alpha",
    );
    // Beta tenant concept (must NEVER bridge into alpha!)
    add_node("phrase:beta_only_concept", "BetaIsolatedConcept", 6, "beta");

    let mk_triple = |id: &str,
                     sid: &str,
                     s: &str,
                     pred: &str,
                     oid: &str,
                     o: &str,
                     ns: &str,
                     conf: f64| HippoTriple {
        id: id.to_string(),
        subject_id: sid.to_string(),
        subject: s.to_string(),
        predicate: pred.to_string(),
        object_id: oid.to_string(),
        object: o.to_string(),
        passage_id: format!("passage:{id}"),
        chunk_id: format!("chunk:{id}"),
        doc_id: format!("doc:{id}"),
        namespace: ns.to_string(),
        confidence: conf,
        relation_family: "semantic".to_string(),
        temporal_status: "active".to_string(),
        valid_from: None,
        valid_until: None,
    };

    let triples = vec![
        // Domain A internal cluster
        mk_triple(
            "triple:a0",
            "phrase:radix_prefix_tree",
            "RadixPrefixTree",
            "ORGANIZES",
            "phrase:kv_cache_stratum",
            "KvCacheStratum",
            "alpha",
            0.90,
        ),
        // Domain B internal cluster
        mk_triple(
            "triple:b0",
            "phrase:dentate_pattern_sep",
            "DentatePatternSeparation",
            "FEEDS",
            "phrase:ca3_attractor",
            "Ca3AttractorMemory",
            "alpha",
            0.90,
        ),
        // Shared witness #1 + shared predicate REDUCES_COLLISION
        mk_triple(
            "triple:a1",
            "phrase:radix_prefix_tree",
            "RadixPrefixTree",
            "REDUCES_COLLISION",
            "phrase:collision_guard",
            "CollisionSuppressionGuard",
            "alpha",
            0.92,
        ),
        mk_triple(
            "triple:b1",
            "phrase:dentate_pattern_sep",
            "DentatePatternSeparation",
            "REDUCES_COLLISION",
            "phrase:collision_guard",
            "CollisionSuppressionGuard",
            "alpha",
            0.92,
        ),
        // Shared witness #2 + shared predicate ACCELERATES_LOOKUP
        mk_triple(
            "triple:a2",
            "phrase:radix_prefix_tree",
            "RadixPrefixTree",
            "ACCELERATES_LOOKUP",
            "phrase:sparse_orthogonal_hash",
            "SparseOrthogonalHashing",
            "alpha",
            0.88,
        ),
        mk_triple(
            "triple:b2",
            "phrase:dentate_pattern_sep",
            "DentatePatternSeparation",
            "ACCELERATES_LOOKUP",
            "phrase:sparse_orthogonal_hash",
            "SparseOrthogonalHashing",
            "alpha",
            0.88,
        ),
        // Cross-tenant beta triple sharing CollisionSuppressionGuard (must NEVER bridge with alpha!)
        mk_triple(
            "triple:beta1",
            "phrase:beta_only_concept",
            "BetaIsolatedConcept",
            "REDUCES_COLLISION",
            "phrase:collision_guard",
            "CollisionSuppressionGuard",
            "beta",
            0.95,
        ),
    ];

    let passages = Vec::new();
    let synonym_edges = Vec::new();
    let containment_edges = Vec::new();
    let adjacency = build_hippo_adjacency(
        &mut phrases,
        &passages,
        &triples,
        &synonym_edges,
        &containment_edges,
    );

    let mut graph = HippoDualGraph {
        version: HIPPO_DUAL_GRAPH_VERSION,
        built_at: "2026-12-28T00:00:00Z".to_string(),
        phrases,
        passages,
        triples,
        synonym_edges,
        containment_edges,
        adjacency,
        stats: HippoDualGraphStats::default(),
    };
    graph.stats = compute_dual_graph_stats(&graph, 0);
    graph
}

#[test]
fn test_v04_analogical_concept_bridges_evidence_paths_and_scoped_mcp() {
    let graph = build_cross_domain_dual_graph();
    let cfg = AnalogicalBridgeConfig {
        max_bridges: 10,
        min_score: 0.05,
        ..Default::default()
    };

    let t0 = std::time::Instant::now();
    let bridges1 = propose_analogical_idea_bridges(&graph, &cfg);
    let elapsed_us = t0.elapsed().as_micros();
    let bridges2 = propose_analogical_idea_bridges(&graph, &cfg);

    assert!(
        !bridges1.is_empty(),
        "expected verifiable analogical bridge proposals"
    );
    // Deterministic ordering & IDs across runs.
    assert_eq!(
        bridges1.iter().map(|b| &b.id).collect::<Vec<_>>(),
        bridges2.iter().map(|b| &b.id).collect::<Vec<_>>()
    );

    let target_bridge = bridges1
        .iter()
        .find(|b| {
            (b.concept_a == "RadixPrefixTree" && b.concept_b == "DentatePatternSeparation")
                || (b.concept_a == "DentatePatternSeparation" && b.concept_b == "RadixPrefixTree")
        })
        .expect("expected RadixPrefixTree <-> DentatePatternSeparation bridge");

    assert!(target_bridge.id.starts_with("analogy:"));
    assert!(target_bridge.synthesis_score >= 0.20);
    assert!(
        !target_bridge.evidence_paths.is_empty(),
        "bridge must carry explicit verifiable graph evidence paths"
    );
    assert!(target_bridge
        .evidence_paths
        .iter()
        .all(|p| (2..=3).contains(&p.hops) && p.steps.len() == p.hops));
    assert!(
        target_bridge
            .shared_predicates
            .iter()
            .any(|p| p.eq_ignore_ascii_case("REDUCES_COLLISION")),
        "shared analogy predicate should be recorded: {:?}",
        target_bridge.shared_predicates
    );
    assert!(target_bridge.hypothesis_en.contains("RadixPrefixTree"));
    assert!(target_bridge
        .hypothesis_en
        .contains("DentatePatternSeparation"));
    assert!(!target_bridge.hypothesis_th.is_empty());

    // Beta tenant concept must NEVER be bridged with an alpha concept!
    assert!(bridges1.iter().all(|b| {
        b.concept_a != "BetaIsolatedConcept" && b.concept_b != "BetaIsolatedConcept"
    }));

    eprintln!(
        "[BENCHMARK] Analogical Concept-Bridge: proposals={}, top_score={:.3}, evidence_paths={}, latency={}us",
        bridges1.len(),
        target_bridge.synthesis_score,
        target_bridge.evidence_paths.len(),
        elapsed_us
    );

    // End-to-end store + MCP `panyaforge_hippo_graph` action=`analogical_bridges` with guest scope & zero disk writes!
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    remember(
        &paths,
        RememberRequest {
            content: "RadixPrefixTree uses CollisionSuppressionGuard and SparseOrthogonalHashing to accelerate prefix cache lookup.".to_string(),
            title: Some("Radix Prefix Cache".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("alpha".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    remember(
        &paths,
        RememberRequest {
            content: "DentatePatternSeparation uses CollisionSuppressionGuard and SparseOrthogonalHashing to prevent episodic memory interference.".to_string(),
            title: Some("Dentate Pattern Separation".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("alpha".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    panyaforge::brain::ingest::ingest_brain(
        &paths,
        &BrainIngestConfig {
            namespace: "alpha".to_string(),
            include_sessions: false,
            include_memories: true,
            include_ocr_asr: false,
            ..Default::default()
        },
    )
    .unwrap();

    let before_files = snapshot_tree(dir.path());
    let alpha_scopes = vec!["alpha".to_string()];
    let scoped_resp = propose_analogical_idea_bridges_scoped(
        &paths,
        &AnalogicalBridgeRequest {
            target: None,
            namespace: Some("alpha".to_string()),
            top_k: 8,
            min_score: Some(0.05),
            cross_domain_only: false,
        },
        Some(&alpha_scopes),
    )
    .unwrap();
    assert!(scoped_resp.total_candidates_evaluated >= scoped_resp.bridges.len());

    let guest_alpha = guest_auth(&["alpha"], TokenPermission::ReadOnly);
    let mcp_val = call_mcp_structured(
        &paths,
        "panyaforge_hippo_graph",
        json!({
            "action": "analogical_bridges",
            "namespace": "alpha",
            "top_k": 8,
            "min_score": 0.05
        }),
        &guest_alpha,
    );
    assert_eq!(mcp_val["action"], json!("analogical_bridges"));
    assert!(mcp_val["bridges"].is_array());

    // Zero disk writes verified!
    let after_files = snapshot_tree(dir.path());
    assert_eq!(
        before_files, after_files,
        "scoped analogical_bridges MCP call must perform ZERO disk writes"
    );

    // Also verify build_hippo_dual_graph is callable cleanly.
    let docs = panyaforge::brain::ingest::load_documents(&paths).unwrap();
    let chunks = panyaforge::brain::ingest::load_chunks(&paths).unwrap();
    let kg = panyaforge::graphrag::graph::build_graph_snapshot(&docs, &chunks);
    let built = build_hippo_dual_graph(&docs, &chunks, &kg);
    assert!(built.stats.phrase_count > 0);
}
