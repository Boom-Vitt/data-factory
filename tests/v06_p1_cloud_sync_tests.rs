use chrono::{Duration, Utc};
use panyaforge::brain::consolidate::{load_mined_skills, save_mined_skills, skills_file_path, SkillPlaybook};
use panyaforge::brain::memory::{load_all_memories, memories_file, remember};
use panyaforge::brain::sync_bundle::{
    export_sync_delta_scoped, import_sync_delta_scoped, verify_sync_delta_integrity,
    SyncDeltaBundle, SyncDeltaRequest, SYNC_DELTA_SCHEMA_VERSION,
};
use panyaforge::brain::types::{
    ConceptEdge, ConceptEdgeKind, IdeaStatus, MemoryItem, MemoryKind, RememberRequest, RepairState,
};
use panyaforge::collect::{
    collect_all, discover_antigravity, read_jsonl_records, session_id_antigravity,
};
use panyaforge::config::StorePaths;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::tempdir;

fn test_paths(dir: &tempfile::TempDir) -> StorePaths {
    StorePaths::from_root(dir.path().to_path_buf())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn save_raw_memories(paths: &StorePaths, items: &[MemoryItem]) {
    fs::create_dir_all(&paths.brain).expect("create brain dir");
    let mut out = String::new();
    for item in items {
        out.push_str(&serde_json::to_string(item).expect("serialize memory"));
        out.push('\n');
    }
    fs::write(memories_file(paths), out).expect("write memories jsonl");
}

fn make_memory(id: &str, ns: &str, content: &str, created_at: &str, updated_at: &str) -> MemoryItem {
    MemoryItem {
        id: id.to_string(),
        content: content.to_string(),
        title: format!("Title {id}"),
        kind: MemoryKind::Decision,
        namespace: ns.to_string(),
        tags: vec!["v06".to_string(), ns.to_string()],
        source_agent: "antigravity".to_string(),
        source_ref: Some("conv-cloud-01".to_string()),
        importance: 0.85,
        pinned: false,
        created_at: created_at.to_string(),
        updated_at: updated_at.to_string(),
        last_accessed_at: None,
        access_count: 1,
        expires_at: None,
        supersedes: None,
        content_hash: sha256_hex(content.as_bytes()),
        metadata: BTreeMap::new(),
        ..Default::default()
    }
}

fn make_skill(id: &str, scope: &str, title: &str, updated_at: &str) -> SkillPlaybook {
    SkillPlaybook {
        id: id.to_string(),
        title: title.to_string(),
        scope: scope.to_string(),
        trigger_keywords: vec!["cloud".to_string(), "sync".to_string()],
        steps: vec!["Export delta bundle with cursor".to_string()],
        pitfalls: vec!["Never skip SHA-256 verification".to_string()],
        evidence_memory_ids: vec!["mem-01".to_string()],
        confidence: 0.9,
        updated_at: updated_at.to_string(),
        ..Default::default()
    }
}

fn current_unix_target_triple() -> Option<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => Some("x86_64-unknown-linux-gnu"),
        ("linux", "aarch64") => Some("aarch64-unknown-linux-gnu"),
        ("macos", "aarch64") => Some("aarch64-apple-darwin"),
        ("macos", "x86_64") => Some("x86_64-apple-darwin"),
        _ => None,
    }
}

fn mcp_script_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join("panyaforge_mcp.sh")
}

// ============================================================================
// 1. Auto-Bootstrap Binary Wrapper (`scripts/panyaforge_mcp.sh`)
// ============================================================================

#[cfg(unix)]
#[test]
fn test_panyaforge_mcp_script_syntax_and_fail_closed_sha256_verification() {
    let script = mcp_script_path();
    assert!(script.is_file(), "scripts/panyaforge_mcp.sh must exist");

    // 1. bash -n syntax validation.
    let syntax = Command::new("bash")
        .arg("-n")
        .arg(&script)
        .output()
        .expect("run bash -n");
    assert!(
        syntax.status.success(),
        "bash -n failed: {}",
        String::from_utf8_lossy(&syntax.stderr)
    );

    // 2. Direct --verify-sha256 validation: match passes, tamper fails closed, missing entry fails closed.
    let dir = tempdir().expect("tempdir");
    let asset_name = "panyaforge-x86_64-unknown-linux-gnu.tar.gz";
    let archive = dir.path().join(asset_name);
    let payload = b"verified-release-archive-bytes";
    fs::write(&archive, payload).expect("write fake archive");

    let valid_hash = sha256_hex(payload);
    let sums_file = dir.path().join("SHA256SUMS.txt");
    fs::write(&sums_file, format!("{valid_hash}  {asset_name}\n")).expect("write sums");

    let ok_res = Command::new("bash")
        .arg(&script)
        .args([
            "--verify-sha256",
            archive.to_str().unwrap(),
            sums_file.to_str().unwrap(),
            asset_name,
        ])
        .output()
        .expect("run --verify-sha256 valid");
    assert!(
        ok_res.status.success(),
        "expected valid hash to pass, stderr: {}",
        String::from_utf8_lossy(&ok_res.stderr)
    );

    // Tampered archive must fail closed.
    fs::write(&archive, b"tampered-release-archive-bytes").expect("tamper archive");
    let mismatch_res = Command::new("bash")
        .arg(&script)
        .args([
            "--verify-sha256",
            archive.to_str().unwrap(),
            sums_file.to_str().unwrap(),
            asset_name,
        ])
        .output()
        .expect("run --verify-sha256 mismatch");
    assert!(
        !mismatch_res.status.success(),
        "tampered archive must fail closed"
    );
    let mismatch_err = String::from_utf8_lossy(&mismatch_res.stderr);
    assert!(
        mismatch_err.contains("SHA-256 mismatch"),
        "expected clear SHA-256 mismatch diagnostic, got: {mismatch_err}"
    );

    // Missing asset in SHA256SUMS.txt must fail closed.
    let missing_res = Command::new("bash")
        .arg(&script)
        .args([
            "--verify-sha256",
            archive.to_str().unwrap(),
            sums_file.to_str().unwrap(),
            "panyaforge-aarch64-apple-darwin.tar.gz",
        ])
        .output()
        .expect("run --verify-sha256 missing");
    assert!(
        !missing_res.status.success(),
        "missing checksum entry must fail closed"
    );
}

#[cfg(unix)]
#[test]
fn test_panyaforge_mcp_script_offline_bootstrap_and_tamper_rejection() {
    let Some(target) = current_unix_target_triple() else {
        return;
    };
    let script = mcp_script_path();
    let dir = tempdir().expect("tempdir");
    let release_dir = dir.path().join("release");
    let stage_dir = dir.path().join("stage");
    let cache_dir = dir.path().join("cache");
    fs::create_dir_all(&release_dir).expect("create release dir");
    fs::create_dir_all(&stage_dir).expect("create stage dir");

    // Create a harmless executable dummy binary inside a real tar.gz archive.
    let dummy_bin = stage_dir.join("panyaforge");
    fs::write(&dummy_bin, "#!/usr/bin/env bash\necho dummy-panyaforge\n").expect("write dummy bin");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&dummy_bin, fs::Permissions::from_mode(0o755))
            .expect("chmod dummy bin");
    }

    let asset_name = format!("panyaforge-{target}.tar.gz");
    let archive_path = release_dir.join(&asset_name);
    let tar_status = Command::new("tar")
        .args([
            "-czf",
            archive_path.to_str().unwrap(),
            "-C",
            stage_dir.to_str().unwrap(),
            "panyaforge",
        ])
        .status()
        .expect("create release tar.gz");
    assert!(tar_status.success(), "tar -czf failed");

    let archive_bytes = fs::read(&archive_path).expect("read archive");
    let real_hash = sha256_hex(&archive_bytes);
    let sums_path = release_dir.join("SHA256SUMS.txt");

    // 1. PANYAFORGE_AUTO_BOOTSTRAP=0 must fail cleanly without touching cache.
    let disabled = Command::new("bash")
        .arg(&script)
        .arg("--resolve-only")
        .env_remove("PANYAFORGE_BIN")
        .env("PANYAFORGE_SKIP_LOCAL_SEARCH", "1")
        .env("PANYAFORGE_AUTO_BOOTSTRAP", "0")
        .env("PANYAFORGE_CACHE_DIR", &cache_dir)
        .output()
        .expect("run with auto-bootstrap disabled");
    assert!(!disabled.status.success());
    assert!(!cache_dir.join("bin/panyaforge").exists());

    // 2. Wrong SHA-256 in SHA256SUMS.txt must fail closed and never install cached binary.
    fs::write(&sums_path, format!("{}  {asset_name}\n", "0".repeat(64))).expect("write bad sums");
    let release_url = format!("file://{}", release_dir.display());
    let tampered = Command::new("bash")
        .arg(&script)
        .arg("--resolve-only")
        .env_remove("PANYAFORGE_BIN")
        .env("PANYAFORGE_SKIP_LOCAL_SEARCH", "1")
        .env("PANYAFORGE_CACHE_DIR", &cache_dir)
        .env("PANYAFORGE_RELEASE_BASE_URL", &release_url)
        .env("PANYAFORGE_VERSION", "v0.6.0")
        .output()
        .expect("run bootstrap with bad sha256");
    assert!(
        !tampered.status.success(),
        "bootstrap must fail closed on checksum mismatch"
    );
    assert!(
        !cache_dir.join("bin/panyaforge").exists(),
        "unverified binary must NEVER be installed into cache"
    );

    // 3. Valid SHA256SUMS.txt bootstraps, caches, writes version stamp, and resolves cleanly.
    fs::write(&sums_path, format!("{real_hash}  {asset_name}\n")).expect("write valid sums");
    let ok = Command::new("bash")
        .arg(&script)
        .arg("--resolve-only")
        .env_remove("PANYAFORGE_BIN")
        .env("PANYAFORGE_SKIP_LOCAL_SEARCH", "1")
        .env("PANYAFORGE_CACHE_DIR", &cache_dir)
        .env("PANYAFORGE_RELEASE_BASE_URL", &release_url)
        .env("PANYAFORGE_VERSION", "v0.6.0")
        .output()
        .expect("run bootstrap with valid sha256");
    assert!(
        ok.status.success(),
        "valid bootstrap should succeed, stderr: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let resolved_path = String::from_utf8_lossy(&ok.stdout).trim().to_string();
    let expected_cache_bin = cache_dir.join("bin/panyaforge");
    assert_eq!(PathBuf::from(&resolved_path), expected_cache_bin);
    assert!(expected_cache_bin.is_file());
    let stamp = fs::read_to_string(cache_dir.join("bin/.version")).expect("read version stamp");
    assert!(stamp.starts_with(&format!("v0.6.0:{target}:{real_hash}")));

    // 4. Subsequent --resolve-only uses the cached binary without hitting the release dir.
    fs::remove_dir_all(&release_dir).expect("remove release dir to verify cache hit");
    let cached = Command::new("bash")
        .arg(&script)
        .arg("--resolve-only")
        .env_remove("PANYAFORGE_BIN")
        .env("PANYAFORGE_SKIP_LOCAL_SEARCH", "1")
        .env("PANYAFORGE_CACHE_DIR", &cache_dir)
        .env("PANYAFORGE_RELEASE_BASE_URL", &release_url)
        .env("PANYAFORGE_VERSION", "v0.6.0")
        .output()
        .expect("run cached resolve");
    assert!(
        cached.status.success(),
        "cached resolve failed: {}",
        String::from_utf8_lossy(&cached.stderr)
    );
    assert_eq!(
        PathBuf::from(String::from_utf8_lossy(&cached.stdout).trim()),
        expected_cache_bin
    );
}

// ============================================================================
// 2. Antigravity Cloud / Jetski Transcript Collector (`src/collect/mod.rs`)
// ============================================================================

#[test]
fn test_jetski_and_antigravity_discovery_session_id_and_no_double_ingest() {
    let dir = tempdir().expect("tempdir");
    let fake_home = dir.path().join("home");
    let paths = StorePaths::from_root(dir.path().join("store"));
    paths.ensure_dirs().expect("ensure dirs");

    // 1. Legacy Antigravity IDE path.
    let legacy_path = fake_home
        .join(".gemini/antigravity/brain/legacy-conv-01/.system_generated/logs/transcript_full.jsonl");
    fs::create_dir_all(legacy_path.parent().unwrap()).unwrap();
    fs::write(
        &legacy_path,
        format!(
            "{}\n{}\n",
            json!({"source": "USER_EXPLICIT", "content": "Legacy Antigravity prompt", "created_at": "2026-06-01T10:00:00Z"}),
            json!({"source": "MODEL", "content": "Legacy Antigravity answer", "model": "gemini-2.5-pro"}),
        ),
    )
    .unwrap();

    // 2. Jetski Cloud nested path (`v1/default/<env>/<conv_id>`) containing BOTH transcript.jsonl
    //    and transcript_full.jsonl -> MUST discover ONLY transcript.jsonl (no double-ingest!).
    let jetski_nested_logs = fake_home.join(
        ".gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/b72f02f2-5f04-4239-acc8-576df9a396fb/.system_generated/logs",
    );
    fs::create_dir_all(&jetski_nested_logs).unwrap();
    let jetski_nested_compact = jetski_nested_logs.join("transcript.jsonl");
    let jetski_nested_full = jetski_nested_logs.join("transcript_full.jsonl");
    fs::write(
        &jetski_nested_compact,
        format!(
            "{}\n{}\n{}\n",
            json!({"type": "user", "timestamp": "2026-06-02T01:00:00Z", "message": {"role": "user", "content": "Sync my cloud brain"}}),
            json!({"type": "assistant", "timestamp": "2026-06-02T01:00:05Z", "model": "gemini-2.5-pro", "message": {"role": "assistant", "content": [{"type": "text", "text": "Running delta sync"}, {"type": "tool_use", "name": "export_sync_delta", "input": {"scope": "work"}}]}}),
            json!({"role": "system", "content": "internal system prompt should be skipped"}),
        ),
    )
    .unwrap();
    fs::write(
        &jetski_nested_full,
        format!(
            "{}\n",
            json!({"role": "user", "content": "DUPLICATE_SHOULD_NOT_BE_INGESTED"}),
        ),
    )
    .unwrap();

    // 3. Jetski Cloud flat path with ONLY transcript_full.jsonl -> MUST fall back cleanly.
    let jetski_flat_full = fake_home.join(
        ".gemini/jetski/brain/24178f1c52ca1d377801e18a4b8fee41/.system_generated/logs/transcript_full.jsonl",
    );
    fs::create_dir_all(jetski_flat_full.parent().unwrap()).unwrap();
    fs::write(
        &jetski_flat_full,
        format!(
            "{}\n{}\n",
            json!({"role": "user", "content": "Fallback transcript question", "ts": "2026-06-02T02:00:00Z"}),
            json!({"role": "assistant", "content": "Fallback transcript reply", "tool_calls": [{"name": "view_file", "arguments": {"path": "src/lib.rs"}}]}),
        ),
    )
    .unwrap();

    // Verify discovery returns exactly 3 files and never includes jetski_nested_full.
    let discovered = discover_antigravity(&fake_home);
    assert_eq!(discovered.len(), 3, "discovered: {discovered:?}");
    assert!(discovered.contains(&legacy_path));
    assert!(discovered.contains(&jetski_nested_compact));
    assert!(!discovered.contains(&jetski_nested_full));
    assert!(discovered.contains(&jetski_flat_full));

    // Verify clean <conv_id> extraction (never colliding with "logs", ".system_generated", "brain").
    assert_eq!(session_id_antigravity(&legacy_path), "legacy-conv-01");
    assert_eq!(
        session_id_antigravity(&jetski_nested_compact),
        "b72f02f2-5f04-4239-acc8-576df9a396fb"
    );
    assert_eq!(
        session_id_antigravity(&jetski_flat_full),
        "24178f1c52ca1d377801e18a4b8fee41"
    );
    assert_eq!(
        session_id_antigravity(Path::new(
            "/home/u/.gemini/jetski/brain/.system_generated/logs/transcript.jsonl"
        )),
        "unknown"
    );

    // Run full collect_all and verify all 3 sessions are ingested under clean IDs.
    let stats = collect_all(&paths, Some(&fake_home)).expect("collect_all");
    let ag = stats.iter().find(|s| s.source == "antigravity").unwrap();
    assert_eq!(ag.sessions_found, 3);
    assert_eq!(ag.sessions_updated, 3);
    assert_eq!(ag.messages_written, 6);

    let nested_out = paths
        .sessions
        .join("antigravity/b72f02f2-5f04-4239-acc8-576df9a396fb.jsonl");
    assert!(nested_out.is_file());
    let nested_recs = read_jsonl_records(&nested_out);
    assert_eq!(nested_recs.len(), 2);
    assert_eq!(nested_recs[0].role, "user");
    assert_eq!(nested_recs[0].text, "Sync my cloud brain");
    assert_eq!(nested_recs[1].role, "assistant");
    assert_eq!(nested_recs[1].text, "Running delta sync");
    assert_eq!(nested_recs[1].tool_calls.len(), 1);
    assert_eq!(nested_recs[1].tool_calls[0].name, "export_sync_delta");

    let flat_out = paths
        .sessions
        .join("antigravity/24178f1c52ca1d377801e18a4b8fee41.jsonl");
    assert!(flat_out.is_file());
    let flat_recs = read_jsonl_records(&flat_out);
    assert_eq!(flat_recs.len(), 2);
    assert_eq!(flat_recs[1].tool_calls.len(), 1);
    assert_eq!(flat_recs[1].tool_calls[0].name, "view_file");

    // Second collect_all with no changes must skip everything via mtime.
    let stats2 = collect_all(&paths, Some(&fake_home)).expect("collect_all second pass");
    let ag2 = stats2.iter().find(|s| s.source == "antigravity").unwrap();
    assert_eq!(ag2.sessions_updated, 0);
    assert_eq!(ag2.messages_written, 0);
}

// ============================================================================
// 3. Incremental Cursor Delta Sync (`src/brain/sync_bundle.rs`)
// ============================================================================

#[test]
fn test_delta_sync_request_defaults_and_zero_write_export() {
    let def = SyncDeltaRequest::default();
    assert!(def.since_cursor.is_none());
    assert!(def.scope.is_none());
    assert!(def.include_skills);
    assert!(!def.include_superseded);
    assert!(def.redact_secrets);
    assert!(def.limit.is_none());

    let parsed: SyncDeltaRequest = serde_json::from_str("{}").expect("parse default json");
    assert!(parsed.include_skills);
    assert!(!parsed.include_superseded);
    assert!(parsed.redact_secrets);

    // Export on a non-existent store performs ZERO disk writes.
    let empty_dir = tempdir().expect("tempdir");
    let empty_paths = test_paths(&empty_dir);
    let empty_bundle =
        export_sync_delta_scoped(&empty_paths, &SyncDeltaRequest::default(), None)
            .expect("export empty");
    assert_eq!(empty_bundle.schema_version, SYNC_DELTA_SCHEMA_VERSION);
    assert_eq!(empty_bundle.total_exported, 0);
    assert!(!empty_bundle.has_more);
    assert!(!empty_bundle.next_cursor.is_empty());
    assert!(verify_sync_delta_integrity(&empty_bundle).expect("verify empty"));
    assert!(!empty_paths.brain.exists(), "export must perform zero disk writes");
}

#[test]
fn test_delta_sync_incremental_cursor_pagination_and_superseded_filtering() {
    let src_dir = tempdir().expect("src tempdir");
    let src = test_paths(&src_dir);

    let t1 = (Utc::now() - Duration::hours(4)).to_rfc3339();
    let t2 = (Utc::now() - Duration::hours(3)).to_rfc3339();
    let t3 = (Utc::now() - Duration::hours(2)).to_rfc3339();
    let t4 = (Utc::now() - Duration::hours(1)).to_rfc3339();

    let old_superseded = make_memory("mem-old-sup", "work", "Superseded draft", &t1, &t1);
    let mut active_v2 = make_memory("mem-active-v2", "work", "Finalized decision", &t2, &t2);
    active_v2.supersedes = Some("mem-old-sup".to_string());
    let skill_1 = make_skill("skill-01", "work", "Delta Sync Playbook", &t2);

    save_raw_memories(&src, &[old_superseded.clone(), active_v2.clone()]);
    save_mined_skills(&src, &[skill_1]).expect("save skill");

    // 1. Initial export excludes superseded memory by default.
    let initial =
        export_sync_delta_scoped(&src, &SyncDeltaRequest::default(), None).expect("initial export");
    assert_eq!(initial.memories.len(), 1);
    assert_eq!(initial.memories[0].id, "mem-active-v2");
    assert_eq!(initial.skills.len(), 1);
    assert_eq!(initial.total_exported, 2);
    assert!(!initial.has_more);
    assert!(verify_sync_delta_integrity(&initial).expect("verify initial"));
    assert_eq!(initial.to_payload().total_exported, 2);

    // 2. When include_superseded=true, superseded memory is also exported.
    let with_sup = export_sync_delta_scoped(
        &src,
        &SyncDeltaRequest {
            include_superseded: true,
            include_skills: false,
            ..SyncDeltaRequest::default()
        },
        None,
    )
    .expect("export with superseded");
    assert_eq!(with_sup.memories.len(), 2);

    // 3. Re-exporting with since_cursor == initial.next_cursor yields 0 items and preserves cursor.
    let empty_delta = export_sync_delta_scoped(
        &src,
        &SyncDeltaRequest {
            since_cursor: Some(initial.next_cursor.clone()),
            ..SyncDeltaRequest::default()
        },
        None,
    )
    .expect("empty delta");
    assert_eq!(empty_delta.total_exported, 0);
    assert!(empty_delta.memories.is_empty());
    assert!(empty_delta.skills.is_empty());
    assert_eq!(empty_delta.next_cursor, initial.next_cursor);

    // 4. Add a new memory at t3 and update active_v2 at t4 -> delta returns ONLY those 2!
    let mut active_v2_updated = active_v2;
    active_v2_updated.content = "Finalized decision v2.1".to_string();
    active_v2_updated.content_hash = sha256_hex(active_v2_updated.content.as_bytes());
    active_v2_updated.updated_at = t4.clone();

    let brand_new = make_memory("mem-new-t3", "work", "New cloud sync memory", &t3, &t3);
    save_raw_memories(&src, &[old_superseded, active_v2_updated, brand_new]);

    // Test limit=1 pagination across the 2 delta items.
    let page1 = export_sync_delta_scoped(
        &src,
        &SyncDeltaRequest {
            since_cursor: Some(initial.next_cursor.clone()),
            limit: Some(1),
            ..SyncDeltaRequest::default()
        },
        None,
    )
    .expect("page1");
    assert_eq!(page1.memories.len(), 1);
    assert_eq!(page1.memories[0].id, "mem-new-t3");
    assert!(page1.has_more);
    assert_eq!(page1.total_exported, 1);

    let page2 = export_sync_delta_scoped(
        &src,
        &SyncDeltaRequest {
            since_cursor: Some(page1.next_cursor.clone()),
            limit: Some(5),
            ..SyncDeltaRequest::default()
        },
        None,
    )
    .expect("page2");
    assert_eq!(page2.memories.len(), 1);
    assert_eq!(page2.memories[0].id, "mem-active-v2");
    assert!(!page2.has_more);
    assert_eq!(page2.total_exported, 1);
}

#[test]
fn test_delta_sync_tamper_dry_run_idempotency_v05_fields_and_redaction() {
    let src_dir = tempdir().expect("src tempdir");
    let src = test_paths(&src_dir);

    let t1 = (Utc::now() - Duration::hours(2)).to_rfc3339();
    let t2 = (Utc::now() - Duration::hours(1)).to_rfc3339();
    let leaked_key = concat!("sk-", "proj-delta1234567890abcdefghijklmnop");

    let mut v05_mem = make_memory(
        "mem-v05-rich",
        "research",
        &format!("Hybrid delta sync with secret {leaked_key}"),
        &t1,
        &t1,
    );
    v05_mem.pinned = true;
    v05_mem.supersedes = Some("mem-ancestor-0".to_string());
    v05_mem.idea_status = Some(IdeaStatus::Benchmarked);
    v05_mem.derived_from = vec!["mem-seed-1".to_string()];
    v05_mem.falsified_reason = Some("Baseline polling exceeded 500ms".to_string());
    v05_mem.benchmark_delta = Some("+31% recall@5, -55% bandwidth".to_string());
    v05_mem.concept_edges = vec![ConceptEdge {
        target_id: "mem-seed-1".to_string(),
        kind: ConceptEdgeKind::Refines,
        note: Some("Incremental cursor refinement".to_string()),
    }];
    v05_mem.dependency_key = Some("dep-sha256-abcdef0123456789".to_string());
    v05_mem.repair_state = RepairState::StaleUpstreamChanged;
    v05_mem.stale_reasons = vec!["upstream mem-seed-1 revised".to_string()];

    save_raw_memories(&src, std::slice::from_ref(&v05_mem));
    save_mined_skills(
        &src,
        &[make_skill("skill-v05", "research", "V0.5 Sync Check", &t1)],
    )
    .expect("save skill");

    let bundle =
        export_sync_delta_scoped(&src, &SyncDeltaRequest::default(), None).expect("export v05");
    assert_eq!(bundle.memories.len(), 1);
    assert!(!bundle.memories[0].content.contains(leaked_key));
    assert!(bundle.memories[0].content.contains("[REDACTED]"));
    assert_eq!(
        bundle.memories[0].dependency_key.as_deref(),
        Some("dep-sha256-abcdef0123456789")
    );
    assert_eq!(
        bundle.memories[0].repair_state,
        RepairState::StaleUpstreamChanged
    );
    assert_eq!(
        bundle.memories[0].stale_reasons,
        vec!["upstream mem-seed-1 revised".to_string()]
    );

    let dst_dir = tempdir().expect("dst tempdir");
    let dst = test_paths(&dst_dir);

    // 1. Tampered SHA-256 fails closed with zero disk writes.
    let mut tampered: SyncDeltaBundle = bundle.clone();
    tampered.memories[0].content.push_str(" TAMPERED");
    assert!(!verify_sync_delta_integrity(&tampered).expect("verify tampered"));
    let tamper_err = import_sync_delta_scoped(&dst, &tampered, false, None)
        .expect_err("tampered bundle must be rejected");
    assert!(tamper_err.to_string().contains("sha256 mismatch"));
    assert!(!dst.brain.exists());

    // Tampered next_cursor must also fail closed.
    let mut tampered_cursor = bundle.clone();
    tampered_cursor.next_cursor = Utc::now().to_rfc3339();
    assert!(!verify_sync_delta_integrity(&tampered_cursor).expect("verify tampered cursor"));
    assert!(import_sync_delta_scoped(&dst, &tampered_cursor, false, None).is_err());

    // 2. dry_run=true reports exact counts and performs ZERO disk writes.
    let dry_report = import_sync_delta_scoped(&dst, &bundle, true, None).expect("dry run");
    assert!(dry_report.dry_run);
    assert!(dry_report.verified_sha256);
    assert_eq!(dry_report.imported_memories, 1);
    assert_eq!(dry_report.updated_memories, 0);
    assert_eq!(dry_report.imported_skills, 1);
    assert_eq!(dry_report.next_cursor, bundle.next_cursor);
    assert!(!memories_file(&dst).exists());
    assert!(!skills_file_path(&dst).exists());
    assert!(!dst.brain.exists());

    // 3. Real import persists all v0.4/v0.5 fields cleanly.
    let first_report = import_sync_delta_scoped(&dst, &bundle, false, None).expect("real import");
    assert!(!first_report.dry_run);
    assert!(first_report.verified_sha256);
    assert_eq!(first_report.imported_memories, 1);
    assert_eq!(first_report.updated_memories, 0);
    assert_eq!(first_report.imported_skills, 1);

    let stored_mems = load_all_memories(&dst).expect("load dst memories");
    assert_eq!(stored_mems.len(), 1);
    let m = &stored_mems[0];
    assert_eq!(m.id, "mem-v05-rich");
    assert_eq!(m.dependency_key.as_deref(), Some("dep-sha256-abcdef0123456789"));
    assert_eq!(m.repair_state, RepairState::StaleUpstreamChanged);
    assert_eq!(m.stale_reasons, vec!["upstream mem-seed-1 revised".to_string()]);
    assert_eq!(m.idea_status, Some(IdeaStatus::Benchmarked));
    assert_eq!(m.derived_from, vec!["mem-seed-1".to_string()]);
    assert_eq!(
        m.falsified_reason.as_deref(),
        Some("Baseline polling exceeded 500ms")
    );
    assert_eq!(
        m.benchmark_delta.as_deref(),
        Some("+31% recall@5, -55% bandwidth")
    );
    assert_eq!(m.concept_edges.len(), 1);

    let stored_skills = load_mined_skills(&dst, None).expect("load dst skills");
    assert_eq!(stored_skills.len(), 1);

    // 4. Idempotent re-import skips unchanged memories and skills.
    let second_report =
        import_sync_delta_scoped(&dst, &bundle, false, None).expect("idempotent reimport");
    assert_eq!(second_report.imported_memories, 0);
    assert_eq!(second_report.updated_memories, 0);
    assert_eq!(second_report.imported_skills, 0);
    assert_eq!(second_report.skipped_unchanged, 2);

    // 5. Newer update to the same memory ID updates cleanly and preserves v0.5 repair_state update.
    let mut updated_mem = v05_mem;
    updated_mem.content = "Repaired hybrid delta sync".to_string();
    updated_mem.content_hash = sha256_hex(updated_mem.content.as_bytes());
    updated_mem.updated_at = t2;
    updated_mem.pinned = false; // Must remain pinned monotonically!
    updated_mem.dependency_key = Some("dep-sha256-repaired9999".to_string());
    updated_mem.repair_state = RepairState::Fresh;
    updated_mem.stale_reasons.clear();
    save_raw_memories(&src, &[updated_mem]);

    let update_bundle = export_sync_delta_scoped(
        &src,
        &SyncDeltaRequest {
            since_cursor: Some(bundle.next_cursor),
            include_skills: false,
            ..SyncDeltaRequest::default()
        },
        None,
    )
    .expect("export updated delta");
    assert_eq!(update_bundle.memories.len(), 1);

    let update_report =
        import_sync_delta_scoped(&dst, &update_bundle, false, None).expect("import update");
    assert_eq!(update_report.imported_memories, 0);
    assert_eq!(update_report.updated_memories, 1);
    assert_eq!(update_report.skipped_unchanged, 0);

    let after_update = load_all_memories(&dst).expect("reload dst");
    assert_eq!(after_update.len(), 1);
    assert_eq!(after_update[0].content, "Repaired hybrid delta sync");
    assert!(after_update[0].pinned, "pinned must be preserved monotonically");
    assert_eq!(
        after_update[0].dependency_key.as_deref(),
        Some("dep-sha256-repaired9999")
    );
    assert_eq!(after_update[0].repair_state, RepairState::Fresh);
    assert!(after_update[0].stale_reasons.is_empty());
}

#[test]
fn test_delta_sync_guest_scope_isolation_fail_closed() {
    let src_dir = tempdir().expect("src tempdir");
    let src = test_paths(&src_dir);

    remember(
        &src,
        RememberRequest {
            content: "Alpha architecture fact".to_string(),
            namespace: Some("alpha".to_string()),
            ..RememberRequest::default()
        },
    )
    .expect("remember alpha");
    remember(
        &src,
        RememberRequest {
            content: "Beta confidential secret".to_string(),
            namespace: Some("beta".to_string()),
            ..RememberRequest::default()
        },
    )
    .expect("remember beta");

    let now_str = Utc::now().to_rfc3339();
    save_mined_skills(
        &src,
        &[
            make_skill("skill-alpha", "alpha", "Alpha Skill", &now_str),
            make_skill("skill-beta", "beta", "Beta Skill", &now_str),
        ],
    )
    .expect("save skills");

    let alpha_only = vec!["alpha".to_string()];
    let empty_scopes: Vec<String> = Vec::new();

    // Empty allowlist fails closed.
    assert!(
        export_sync_delta_scoped(&src, &SyncDeltaRequest::default(), Some(&empty_scopes)).is_err()
    );

    // Cross-scope export request fails closed.
    assert!(export_sync_delta_scoped(
        &src,
        &SyncDeltaRequest {
            scope: Some("beta".to_string()),
            ..SyncDeltaRequest::default()
        },
        Some(&alpha_only),
    )
    .is_err());

    // Scoped export leaks ZERO beta records.
    let alpha_bundle =
        export_sync_delta_scoped(&src, &SyncDeltaRequest::default(), Some(&alpha_only))
            .expect("scoped export");
    assert_eq!(alpha_bundle.memories.len(), 1);
    assert_eq!(alpha_bundle.memories[0].namespace, "alpha");
    assert_eq!(alpha_bundle.skills.len(), 1);
    assert_eq!(alpha_bundle.skills[0].scope, "alpha");

    // Full bundle containing beta records must fail closed on import under alpha-only token.
    let full_bundle =
        export_sync_delta_scoped(&src, &SyncDeltaRequest::default(), None).expect("full export");
    assert_eq!(full_bundle.memories.len(), 2);

    let dst_dir = tempdir().expect("dst tempdir");
    let dst = test_paths(&dst_dir);
    let err = import_sync_delta_scoped(&dst, &full_bundle, false, Some(&alpha_only))
        .expect_err("cross-scope delta import must fail closed");
    assert!(err.to_string().contains("forbidden:"));
    assert!(!memories_file(&dst).exists());

    // Importing alpha_bundle under alpha-only token succeeds cleanly.
    let ok = import_sync_delta_scoped(&dst, &alpha_bundle, false, Some(&alpha_only))
        .expect("scoped delta import");
    assert_eq!(ok.imported_memories, 1);
    assert_eq!(ok.imported_skills, 1);
}
