//! Phase 32 end-to-end integration tests:
//! 1. Two-machine portable sync bundle round-trip, SHA-256 verification, dry-run zero-write,
//!    idempotency, and CRDT/LWW monotonicity (preserving `pinned == true`).
//! 2. Sync bundle secret redaction (`sk-live-...`, `ghp_...`), 1-character tamper rejection,
//!    and fail-closed guest scope enforcement.
//! 3. Adaptive context-budget packing across windows `[512, 4096, 8192, 32768]` and profiles
//!    `["balanced", "coding", "research", "compact"]` with strict token hard-cap enforcement.
//! 4. Adaptive context-budget fail-closed guest scope isolation (`Some(&["work"])` and `Some(&[])`).

use chrono::{Duration, Utc};
use panyaforge::brain::blackboard::{
    blackboard_path, list_blackboard, post_blackboard, BlackboardKind, BlackboardPostRequest,
};
use panyaforge::brain::consolidate::{
    load_mined_skills, save_mined_skills, skills_file_path, SkillPlaybook,
};
use panyaforge::brain::ingest::ingest_brain;
use panyaforge::brain::memory::{load_all_memories, memories_file, remember};
use panyaforge::brain::sync_bundle::{
    export_sync_bundle, import_sync_bundle, read_sync_bundle_file, verify_sync_bundle_integrity,
    write_sync_bundle_file, PortableSyncBundle, SyncBundleOptions, SyncMergeReport,
};
use panyaforge::brain::types::{BrainIngestConfig, MemoryItem, MemoryKind, RememberRequest};
use panyaforge::config::StorePaths;
use panyaforge::graphrag::build_and_save_code_impact;
use panyaforge::graphrag::hippo::{hippo_dual_graph_path, HippoQueryIntent};
use panyaforge::rag::budget::{
    hippo_intent_to_budget_profile, pack_adaptive_budget_scoped, prospective_prefetch_summary_line,
    recommended_strata_weights, BudgetPackRequest, BudgetPackedResult, StratumAllocation,
};
use panyaforge::rag::{build_raptor_index, index_brain};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use tempfile::tempdir;

fn write_file_with_parents(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent directories for test fixture");
    }
    fs::write(path, content).expect("write test fixture file");
}

fn write_raw_memories_jsonl(paths: &StorePaths, items: &[MemoryItem]) {
    let file_path = memories_file(paths);
    let mut buf = String::new();
    for item in items {
        let line = serde_json::to_string(item).expect("serialize memory item to JSONL");
        buf.push_str(&line);
        buf.push('\n');
    }
    write_file_with_parents(&file_path, &buf);
}

fn ingest_dir_into_namespace(paths: &StorePaths, vault_dir: &Path, namespace: &str) {
    let cfg = BrainIngestConfig {
        namespace: namespace.to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![vault_dir.to_string_lossy().into_owned()],
        redact_pii: true,
        ..BrainIngestConfig::default()
    };
    ingest_brain(paths, &cfg).expect("ingest test markdown vault into isolated store");
}

#[test]
fn e2e_two_machine_sync_bundle_roundtrip_lww_and_idempotency() {
    let machine_a_dir = tempdir().expect("create isolated machine A store dir");
    let machine_b_dir = tempdir().expect("create isolated machine B store dir");
    let transfer_dir = tempdir().expect("create isolated bundle transfer dir");

    let paths_a = StorePaths::from_root(machine_a_dir.path().to_path_buf());
    paths_a.ensure_dirs().expect("ensure machine A dirs");
    let paths_b = StorePaths::from_root(machine_b_dir.path().to_path_buf());

    // 1. Seed Machine A with bilingual Thai+English memories (including a pinned StandingRule),
    //    blackboard notes, and a mined procedural skill playbook.
    let pinned_rule = remember(
        &paths_a,
        RememberRequest {
            title: Some("Release Standing Rule / กฎการดีพลอย".to_string()),
            content: "StandingRule: Always run full verification tests before release; ต้องรันชุดทดสอบทุกครั้งก่อนปล่อยเวอร์ชันจริง".to_string(),
            kind: Some(MemoryKind::Preference),
            namespace: Some("engineering".to_string()),
            tags: vec![
                "standing_rule".to_string(),
                "release".to_string(),
                "bilingual".to_string(),
            ],
            source_agent: Some("machine-a".to_string()),
            importance: Some(0.95),
            pinned: true,
            ..RememberRequest::default()
        },
    )
    .expect("seed pinned bilingual standing rule on machine A");
    assert!(pinned_rule.pinned);

    let decision_mem = remember(
        &paths_a,
        RememberRequest {
            title: Some("Offline JSONL Vault Decision / การเลือกไฟล์ JSONL".to_string()),
            content: "Selected append-only JSONL vaults for deterministic cross-machine sync; เลือกใช้ไฟล์ JSONL เพื่อให้ซิงค์ข้ามเครื่องแบบออฟไลน์ได้อย่างแม่นยำ".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("engineering".to_string()),
            tags: vec!["architecture".to_string(), "sync".to_string()],
            source_agent: Some("machine-a".to_string()),
            importance: Some(0.85),
            pinned: false,
            ..RememberRequest::default()
        },
    )
    .expect("seed bilingual decision memory on machine A");

    let bb_entry = post_blackboard(
        &paths_a,
        BlackboardPostRequest {
            scope: Some("engineering".to_string()),
            agent: Some("agent-alpha".to_string()),
            kind: Some(BlackboardKind::Finding),
            title: "Tokenizer Latency Note / บันทึกความเร็วตัวตัดคำ".to_string(),
            content: "Thai+English hybrid tokenization completes in under 5ms; การตัดคำไทย-อังกฤษทำงานได้เร็วและเสถียร".to_string(),
            tags: vec!["perf".to_string(), "thai".to_string()],
            ttl_minutes: Some(240),
        },
    )
    .expect("seed blackboard entry on machine A");

    let mined_skill = SkillPlaybook {
        id: "skill-sync-bilingual-01".to_string(),
        title: "Safe Release Sync Checklist / เช็กลิสต์ซิงค์อย่างปลอดภัย".to_string(),
        scope: "engineering".to_string(),
        trigger_keywords: vec!["release".to_string(), "sync".to_string(), "ดีพลอย".to_string()],
        steps: vec![
            "Export signed sync bundle and verify SHA-256 digest".to_string(),
            "รันโหมด dry_run บนเครื่องปลายทางก่อนนำเข้าจริง".to_string(),
        ],
        pitfalls: vec!["Never import bundles with mismatched SHA-256 digests".to_string()],
        evidence_memory_ids: vec![pinned_rule.id.clone(), decision_mem.id.clone()],
        confidence: 0.92,
        updated_at: Utc::now().to_rfc3339(),
        ..Default::default()
    };
    save_mined_skills(&paths_a, &[mined_skill]).expect("seed mined skills on machine A");

    // 2. Machine A exports bundle and writes it to a portable file.
    let exported: PortableSyncBundle =
        export_sync_bundle(&paths_a, SyncBundleOptions::default(), None)
            .expect("export sync bundle from machine A");
    assert_eq!(exported.format_version, 1);
    assert!(!exported.sha256.is_empty());
    assert_eq!(exported.memories.len(), 2);
    assert_eq!(exported.blackboard.len(), 1);
    assert_eq!(exported.skills.len(), 1);

    let bundle_path = transfer_dir.path().join("machine_a_to_b.sync.json");
    write_sync_bundle_file(&exported, &bundle_path).expect("write sync bundle file");
    assert!(bundle_path.is_file());

    // 3. Machine B reads the file and verifies SHA-256 integrity.
    let loaded: PortableSyncBundle =
        read_sync_bundle_file(&bundle_path).expect("read sync bundle file on machine B");
    assert!(
        verify_sync_bundle_integrity(&loaded).expect("verify SHA-256 integrity on machine B"),
        "loaded sync bundle must pass SHA-256 integrity verification"
    );
    assert_eq!(loaded.bundle_id, exported.bundle_id);
    assert_eq!(loaded.sha256, exported.sha256);

    // 4. Machine B runs dry_run: true and must perform ZERO disk writes.
    let dry_report: SyncMergeReport =
        import_sync_bundle(&paths_b, &loaded, true, None).expect("dry-run import on machine B");
    assert!(dry_report.verified_sha256);
    assert!(dry_report.dry_run);
    assert_eq!(dry_report.memories_added, 2);
    assert_eq!(dry_report.blackboard_added, 1);
    assert_eq!(dry_report.skills_added, 1);
    assert!(
        !memories_file(&paths_b).exists(),
        "dry_run must not create memories.jsonl on machine B"
    );
    assert!(
        !blackboard_path(&paths_b).exists(),
        "dry_run must not create blackboard.json on machine B"
    );
    assert!(
        !skills_file_path(&paths_b).exists(),
        "dry_run must not create skills.json on machine B"
    );
    assert!(
        load_all_memories(&paths_b)
            .expect("load empty memories on machine B")
            .is_empty()
    );

    // 5. Machine B runs dry_run: false and persists all synced items.
    let apply_report: SyncMergeReport =
        import_sync_bundle(&paths_b, &loaded, false, None).expect("apply import on machine B");
    assert!(apply_report.verified_sha256);
    assert!(!apply_report.dry_run);
    assert_eq!(apply_report.memories_added, 2);
    assert_eq!(apply_report.memories_updated_lww, 0);
    assert_eq!(apply_report.memories_skipped_stale_or_dup, 0);
    assert_eq!(apply_report.blackboard_added, 1);
    assert_eq!(apply_report.skills_added, 1);

    let b_memories = load_all_memories(&paths_b).expect("load synced memories on machine B");
    assert_eq!(b_memories.len(), 2);
    let b_pinned = b_memories
        .iter()
        .find(|m| m.id == pinned_rule.id)
        .expect("pinned standing rule must exist on machine B");
    assert!(b_pinned.pinned);
    assert!(b_pinned.content.contains("ต้องรันชุดทดสอบทุกครั้งก่อนปล่อยเวอร์ชันจริง"));

    let b_blackboard =
        list_blackboard(&paths_b, None, true, 50).expect("load synced blackboard on machine B");
    assert_eq!(b_blackboard.len(), 1);
    assert_eq!(b_blackboard[0].id, bb_entry.id);
    assert!(b_blackboard[0].content.contains("การตัดคำไทย-อังกฤษ"));

    let b_skills = load_mined_skills(&paths_b, None).expect("load synced skills on machine B");
    assert_eq!(b_skills.len(), 1);
    assert_eq!(b_skills[0].id, "skill-sync-bilingual-01");
    assert!(b_skills[0].title.contains("เช็กลิสต์ซิงค์อย่างปลอดภัย"));

    // 6. Re-importing the identical bundle must be completely idempotent (0 added / all skipped).
    let dup_report: SyncMergeReport = import_sync_bundle(&paths_b, &loaded, false, None)
        .expect("re-import identical bundle on machine B");
    assert!(dup_report.verified_sha256);
    assert!(!dup_report.dry_run);
    assert_eq!(dup_report.memories_added, 0);
    assert_eq!(dup_report.memories_updated_lww, 0);
    assert_eq!(dup_report.memories_skipped_stale_or_dup, 2);
    assert_eq!(dup_report.blackboard_added, 0);
    assert_eq!(dup_report.blackboard_skipped, 1);
    assert_eq!(dup_report.skills_added, 0);
    assert_eq!(dup_report.skills_skipped, 1);

    // 7. LWW update monotonicity: a newer updated_at updates content while monotonically
    //    preserving pinned == true even if the incoming peer record has pinned == false.
    let mut a_memories = load_all_memories(&paths_a).expect("reload machine A memories");
    let newer_ts = (Utc::now() + Duration::try_hours(1).expect("valid hour delta")).to_rfc3339();
    for mem in &mut a_memories {
        if mem.id == pinned_rule.id {
            mem.content = "StandingRule v2: Always run cargo test and clippy before release; กฎเวอร์ชัน 2 ต้องรันทดสอบและ clippy ทุกครั้ง".to_string();
            mem.pinned = false;
            mem.updated_at = newer_ts.clone();
        }
    }
    write_raw_memories_jsonl(&paths_a, &a_memories);

    let updated_bundle: PortableSyncBundle =
        export_sync_bundle(&paths_a, SyncBundleOptions::default(), None)
            .expect("export updated sync bundle from machine A");
    assert!(verify_sync_bundle_integrity(&updated_bundle).expect("verify updated bundle SHA-256"));

    let lww_report: SyncMergeReport =
        import_sync_bundle(&paths_b, &updated_bundle, false, None)
            .expect("import LWW update bundle on machine B");
    assert!(lww_report.verified_sha256);
    assert_eq!(lww_report.memories_added, 0);
    assert_eq!(lww_report.memories_updated_lww, 1);
    assert_eq!(lww_report.memories_skipped_stale_or_dup, 1);

    let b_after_lww = load_all_memories(&paths_b).expect("reload machine B memories after LWW");
    assert_eq!(b_after_lww.len(), 2);
    let updated_rule = b_after_lww
        .iter()
        .find(|m| m.id == pinned_rule.id)
        .expect("updated standing rule must remain present on machine B");
    assert!(
        updated_rule.content.contains("StandingRule v2")
            && updated_rule.content.contains("กฎเวอร์ชัน 2"),
        "LWW update must apply newer bilingual content, got: {}",
        updated_rule.content
    );
    assert!(
        updated_rule.pinned,
        "LWW merge must monotonically preserve pinned == true"
    );

    // Re-importing the older bundle must NOT regress content (stale update skipped).
    let stale_report: SyncMergeReport = import_sync_bundle(&paths_b, &loaded, false, None)
        .expect("re-import older bundle on machine B");
    assert_eq!(stale_report.memories_added, 0);
    assert_eq!(stale_report.memories_updated_lww, 0);
    assert_eq!(stale_report.memories_skipped_stale_or_dup, 2);
    let b_after_stale = load_all_memories(&paths_b).expect("reload memories after stale import");
    let preserved_rule = b_after_stale
        .iter()
        .find(|m| m.id == pinned_rule.id)
        .expect("standing rule present after stale import");
    assert!(preserved_rule.content.contains("StandingRule v2"));
    assert!(preserved_rule.pinned);
}

#[test]
fn e2e_sync_bundle_rejects_tampering_redacts_secrets_and_enforces_guest_scoping() {
    let machine_a_dir = tempdir().expect("create isolated machine A store dir");
    let machine_b_dir = tempdir().expect("create isolated machine B store dir");
    let transfer_dir = tempdir().expect("create isolated transfer dir");

    let paths_a = StorePaths::from_root(machine_a_dir.path().to_path_buf());
    paths_a.ensure_dirs().expect("ensure machine A dirs");
    let paths_b = StorePaths::from_root(machine_b_dir.path().to_path_buf());

    let fake_sk = concat!("sk-", "live-abcdef1234567890ghijkl9876543210");
    let fake_ghp = concat!("ghp", "_0123456789abcdefABCDEF0123456789abcd");
    let personal_sentinel = "PersonalPrivateVaultMarker77";
    let now = Utc::now().to_rfc3339();

    // Seed raw on-disk memories on Machine A containing unredacted fake sk-live-... and ghp_...
    // secrets in "work", plus a private memory in "personal" to test fail-closed guest scoping.
    let raw_memories = [
        MemoryItem {
            id: "mem-work-secrets-01".to_string(),
            content: format!(
                "Work deployment note with fake OpenAI {fake_sk} and GitHub {fake_ghp} tokens."
            ),
            title: "Work Deployment Credentials Note".to_string(),
            kind: MemoryKind::ProjectFact,
            namespace: "work".to_string(),
            tags: vec!["work".to_string(), "deploy".to_string()],
            source_agent: "machine-a".to_string(),
            source_ref: None,
            importance: 0.85,
            pinned: false,
            created_at: now.clone(),
            updated_at: now.clone(),
            last_accessed_at: None,
            access_count: 1,
            expires_at: None,
            supersedes: None,
            content_hash: String::new(),
            metadata: BTreeMap::new(),
            ..Default::default()
        },
        MemoryItem {
            id: "mem-personal-private-01".to_string(),
            content: format!(
                "Private household ledger note containing {personal_sentinel} must stay personal."
            ),
            title: "Personal Private Ledger".to_string(),
            kind: MemoryKind::Semantic,
            namespace: "personal".to_string(),
            tags: vec!["personal".to_string()],
            source_agent: "machine-a".to_string(),
            source_ref: None,
            importance: 0.9,
            pinned: true,
            created_at: now.clone(),
            updated_at: now.clone(),
            last_accessed_at: None,
            access_count: 1,
            expires_at: None,
            supersedes: None,
            content_hash: String::new(),
            metadata: BTreeMap::new(),
            ..Default::default()
        },
    ];
    write_raw_memories_jsonl(&paths_a, &raw_memories);

    post_blackboard(
        &paths_a,
        BlackboardPostRequest {
            scope: Some("personal".to_string()),
            agent: Some("home-agent".to_string()),
            kind: Some(BlackboardKind::Warning),
            title: "Personal Blackboard Note".to_string(),
            content: format!("Keep {personal_sentinel} confined to personal scope."),
            tags: vec!["personal".to_string()],
            ttl_minutes: Some(120),
        },
    )
    .expect("seed personal blackboard entry");

    save_mined_skills(
        &paths_a,
        &[
            SkillPlaybook {
                id: "skill-work-01".to_string(),
                title: "Work CI Verification".to_string(),
                scope: "work".to_string(),
                trigger_keywords: vec!["ci".to_string()],
                steps: vec!["Run unit tests on work branch".to_string()],
                pitfalls: Vec::new(),
                evidence_memory_ids: vec!["mem-work-secrets-01".to_string()],
                confidence: 0.9,
                updated_at: now.clone(),
                ..Default::default()
            },
            SkillPlaybook {
                id: "skill-personal-01".to_string(),
                title: "Personal Tax Archive".to_string(),
                scope: "personal".to_string(),
                trigger_keywords: vec!["tax".to_string()],
                steps: vec![format!("Encrypt {personal_sentinel} backup")],
                pitfalls: Vec::new(),
                evidence_memory_ids: vec!["mem-personal-private-01".to_string()],
                confidence: 0.9,
                updated_at: now,
                ..Default::default()
            },
        ],
    )
    .expect("seed work and personal skills");

    // 1. Export full unscoped bundle and verify both sk-live-... and ghp_... secrets are redacted.
    let full_bundle: PortableSyncBundle =
        export_sync_bundle(&paths_a, SyncBundleOptions::default(), None)
            .expect("export full bundle from machine A");
    assert!(verify_sync_bundle_integrity(&full_bundle).expect("verify full bundle integrity"));

    let full_json = serde_json::to_string(&full_bundle).expect("serialize full bundle");
    assert!(
        !full_json.contains(fake_sk),
        "exported bundle must redact sk-live-... secret"
    );
    assert!(
        !full_json.contains(fake_ghp),
        "exported bundle must redact ghp_... secret"
    );
    let exported_work_mem = full_bundle
        .memories
        .iter()
        .find(|m| m.id == "mem-work-secrets-01")
        .expect("work memory present in exported bundle");
    assert!(
        exported_work_mem.content.contains("[REDACTED]"),
        "redacted work memory must contain [REDACTED] placeholder, got: {}",
        exported_work_mem.content
    );

    // 2. Mutate exactly 1 character in an exported memory -> integrity must return Ok(false)
    //    and import_sync_bundle must return Err mentioning sha256/integrity.
    let mut tampered = full_bundle.clone();
    let target_mem = tampered
        .memories
        .iter_mut()
        .find(|m| m.id == "mem-work-secrets-01")
        .expect("work memory present for tampering");
    let mut chars: Vec<char> = target_mem.content.chars().collect();
    assert!(!chars.is_empty());
    chars[0] = if chars[0] == 'W' { 'X' } else { 'W' };
    target_mem.content = chars.into_iter().collect();

    let tamper_verified = verify_sync_bundle_integrity(&tampered)
        .expect("tampered bundle with valid format_version must return Ok(false)");
    assert!(
        !tamper_verified,
        "mutating 1 character in a memory must fail SHA-256 verification"
    );

    let import_err = import_sync_bundle(&paths_b, &tampered, false, None)
        .expect_err("importing tampered bundle must return Err");
    let err_lower = import_err.to_string().to_ascii_lowercase();
    assert!(
        err_lower.contains("sha256") || err_lower.contains("integrity"),
        "tamper error must mention sha256 or integrity, got: {import_err}"
    );
    assert!(
        !memories_file(&paths_b).exists(),
        "rejected tampered bundle must perform zero writes on machine B"
    );

    let tampered_file = transfer_dir.path().join("tampered.sync.json");
    write_sync_bundle_file(&tampered, &tampered_file).expect("write tampered bundle to disk");
    let read_tampered_err = read_sync_bundle_file(&tampered_file)
        .expect_err("read_sync_bundle_file must reject tampered bundle on disk");
    let read_err_lower = read_tampered_err.to_string().to_ascii_lowercase();
    assert!(
        read_err_lower.contains("sha256") || read_err_lower.contains("integrity"),
        "read tamper error must mention sha256 or integrity, got: {read_tampered_err}"
    );

    // 3. Fail-closed guest scoping: guest scoped to ["work"] cannot export or import "personal".
    let work_scopes = ["work".to_string()];
    let empty_scopes: &[String] = &[];

    // Empty scope list fails closed on export.
    assert!(
        export_sync_bundle(&paths_a, SyncBundleOptions::default(), Some(empty_scopes)).is_err(),
        "empty allowed_scopes must fail closed on export"
    );

    // Explicitly requesting "personal" as a ["work"] guest fails closed.
    assert!(
        export_sync_bundle(
            &paths_a,
            SyncBundleOptions {
                namespace: Some("personal".to_string()),
                ..SyncBundleOptions::default()
            },
            Some(work_scopes.as_slice()),
        )
        .is_err(),
        "guest scoped to [\"work\"] must not export namespace \"personal\""
    );

    // Unfiltered export by ["work"] guest must contain ONLY "work" records and zero "personal" leakage.
    let work_only_bundle: PortableSyncBundle = export_sync_bundle(
        &paths_a,
        SyncBundleOptions::default(),
        Some(work_scopes.as_slice()),
    )
    .expect("guest scoped to [\"work\"] can export work-scoped bundle");
    assert_eq!(work_only_bundle.memories.len(), 1);
    assert_eq!(work_only_bundle.memories[0].namespace, "work");
    assert!(work_only_bundle.blackboard.is_empty());
    assert_eq!(work_only_bundle.skills.len(), 1);
    assert_eq!(work_only_bundle.skills[0].scope, "work");
    let work_bundle_json =
        serde_json::to_string(&work_only_bundle).expect("serialize work-only bundle");
    assert!(!work_bundle_json.contains(personal_sentinel));
    assert!(!work_bundle_json.contains(fake_sk));
    assert!(!work_bundle_json.contains(fake_ghp));

    // Attempting to import a bundle containing "personal" records as a ["work"] guest fails closed
    // with zero disk writes on Machine B.
    assert!(
        import_sync_bundle(&paths_b, &full_bundle, false, Some(work_scopes.as_slice())).is_err(),
        "guest scoped to [\"work\"] must reject importing bundle containing \"personal\" items"
    );
    assert!(
        !memories_file(&paths_b).exists()
            && !blackboard_path(&paths_b).exists()
            && !skills_file_path(&paths_b).exists(),
        "rejected cross-scope import must not write any files on machine B"
    );

    // Empty allowed_scopes fails closed on import too.
    assert!(
        import_sync_bundle(&paths_b, &work_only_bundle, false, Some(empty_scopes)).is_err(),
        "empty allowed_scopes must fail closed on import"
    );

    // Importing the valid work-only bundle as a ["work"] guest succeeds cleanly.
    let ok_work_report: SyncMergeReport = import_sync_bundle(
        &paths_b,
        &work_only_bundle,
        false,
        Some(work_scopes.as_slice()),
    )
    .expect("guest scoped to [\"work\"] can import work-only bundle");
    assert_eq!(ok_work_report.memories_added, 1);
    assert_eq!(ok_work_report.skills_added, 1);
    let b_mems = load_all_memories(&paths_b).expect("load machine B memories");
    assert_eq!(b_mems.len(), 1);
    assert_eq!(b_mems[0].namespace, "work");
}

#[test]
fn e2e_adaptive_budget_pack_all_windows_profiles_and_hard_cap() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let repo_dir = tempdir().expect("create isolated temp repo dir");

    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    // 1. Seed Standing Rules (bilingual Thai + English, pinned + standing_rule tag).
    remember(
        &paths,
        RememberRequest {
            title: Some("Strict Token Cap Rule / กฎควบคุมขีดจำกัดโทเคน".to_string()),
            content: "Always enforce strict token caps across all prompt strata and validate auth tokens on every edge node; ต้องจำกัดจำนวนโทเคนและตรวจสอบโทเคนยืนยันตัวตนทุกครั้ง".to_string(),
            kind: Some(MemoryKind::Preference),
            namespace: Some("platform".to_string()),
            tags: vec!["standing_rule".to_string(), "auth".to_string(), "budget".to_string()],
            source_agent: Some("architect".to_string()),
            importance: Some(0.96),
            pinned: true,
            ..RememberRequest::default()
        },
    )
    .expect("seed standing rule");

    // 2. Seed Active Blackboard note (bilingual).
    post_blackboard(
        &paths,
        BlackboardPostRequest {
            scope: Some("platform".to_string()),
            agent: Some("perf-agent".to_string()),
            kind: Some(BlackboardKind::Warning),
            title: "Session Verifier Latency / ความหน่วงตัวตรวจโทเคน".to_string(),
            content: "verify_session_token runs in 0.4ms with zero network roundtrips; การตรวจสอบโทเคนแบบไร้สถานะทำงานเร็วมากในระบบภายใน".to_string(),
            tags: vec!["auth".to_string(), "latency".to_string()],
            ttl_minutes: Some(240),
        },
    )
    .expect("seed blackboard note");

    // 3. Seed Causal Decision (bilingual with rationale and rejected alternative).
    remember(
        &paths,
        RememberRequest {
            title: Some("Stateless Auth Session Verification Decision / ตัดสินใจใช้ตัวตรวจโทเคนไร้สถานะ".to_string()),
            content: "Decided to adopt stateless HMAC session token verification in verify_session_token because it eliminates cross-node lock contention and preserves offline availability. Rejected centralized sticky sessions due to failover latency. ตัดสินใจเลือกใช้การตรวจสอบโทเคนแบบไร้สถานะเพื่อลดคอขวดและรองรับการทำงานออฟไลน์".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("platform".to_string()),
            tags: vec!["decision".to_string(), "auth".to_string(), "session".to_string()],
            source_agent: Some("architect".to_string()),
            importance: Some(0.92),
            ..RememberRequest::default()
        },
    )
    .expect("seed causal decision");

    // 4. Seed rich bilingual Markdown documents for Hybrid RAG + RAPTOR summary pyramid.
    write_file_with_parents(
        &vault_dir.path().join("auth_session_design.md"),
        "---\n\
title: \"Auth Session Token Architecture\"\n\
---\n\
# Stateless Session Verification\n\
The `verify_session_token` function validates signed session headers in constant time without hitting a central database.\n\
สถาปัตยกรรมการตรวจสอบโทเคนแบบไร้สถานะช่วยให้บริการยืนยันตัวตนทำงานได้อย่างรวดเร็วและปลอดภัยแม้ทำงานแบบออฟไลน์.\n\n\
## Failure Handling\n\
Invalid or expired tokens fail closed immediately and emit structured audit logs for security review.\n",
    );
    write_file_with_parents(
        &vault_dir.path().join("adaptive_budget_guide.md"),
        "---\n\
title: \"Adaptive Context Budget Allocation Guide\"\n\
---\n\
# Six-Stratum Context Packing\n\
Adaptive context packing balances standing rules, active blackboard warnings, causal architecture decisions, RAPTOR macro summaries, code blast-radius impact, and retrieved evidence chunks.\n\
การจัดสรรงบโทเคนแบบปรับตัวช่วยจัดสรรพื้นที่พรอมต์ระหว่างกฎประจำ กระดานงาน การตัดสินใจ สรุปภาพรวม และหลักฐานจากเอกสารได้อย่างสมดุล.\n\n\
## Tight Window Rollover\n\
Unused tokens from sparse strata automatically roll over into retrieved evidence chunks without ever exceeding the hard token budget.\n",
    );
    write_file_with_parents(
        &vault_dir.path().join("release_blast_radius.md"),
        "---\n\
title: \"Code Blast Radius & Auth Rollout\"\n\
---\n\
# Blast Radius Checks\n\
Before modifying `src/core/auth.rs`, operators inspect transitive callers such as `src/api/server.rs` and verify auth session middleware tests.\n\
ก่อนแก้ไขไฟล์ยืนยันตัวตนต้องตรวจสอบผลกระทบไปยังตัวเรียกใช้งานในชั้นเซิร์ฟเวอร์ทุกครั้งเพื่อป้องกันข้อผิดพลาด.\n",
    );

    ingest_dir_into_namespace(&paths, vault_dir.path(), "platform");
    let rag_stats = index_brain(&paths).expect("build hybrid RAG index");
    assert!(
        rag_stats.chunks_indexed >= 3,
        "expected at least 3 indexed RAG chunks, got {}",
        rag_stats.chunks_indexed
    );
    let raptor_tree = build_raptor_index(&paths).expect("build RAPTOR multi-resolution tree");
    assert!(
        !raptor_tree.nodes.is_empty(),
        "expected non-empty RAPTOR tree after ingesting bilingual docs"
    );

    // 5. Seed Code Impact graph for `src/core/auth.rs` -> `src/api/server.rs`.
    write_file_with_parents(
        &repo_dir.path().join("src/core/auth.rs"),
        r#"
pub struct AuthSession {
    pub subject: String,
    pub scope: String,
}

pub fn verify_session_token(token: &str) -> Option<AuthSession> {
    if token.trim().is_empty() {
        return None;
    }
    Some(AuthSession {
        subject: "operator".to_string(),
        scope: "platform".to_string(),
    })
}
"#,
    );
    write_file_with_parents(
        &repo_dir.path().join("src/api/server.rs"),
        r#"
use crate::core::auth::{verify_session_token, AuthSession};

pub fn handle_auth_request(token: &str) -> Option<AuthSession> {
    verify_session_token(token)
}
"#,
    );
    let impact_index =
        build_and_save_code_impact(&paths, Some(repo_dir.path())).expect("build code impact index");
    assert!(
        impact_index.files_indexed.len() >= 2,
        "expected at least 2 indexed repo files in code impact index"
    );

    let windows = [512usize, 4096, 8192, 32768];
    let profiles = ["balanced", "coding", "research", "compact"];

    for window in windows {
        for profile in profiles {
            // Verify recommended_strata_weights returns 6 positive weights summing to ~1.0.
            let weights = recommended_strata_weights(profile, window);
            assert_eq!(
                weights.len(),
                6,
                "expected 6 strata weights for profile={profile}, window={window}"
            );
            let weight_sum: f64 = weights.iter().map(|(_, w)| *w).sum();
            assert!(
                (weight_sum - 1.0).abs() < 1e-6,
                "recommended_strata_weights({profile}, {window}) must sum to ~1.0, got {weight_sum}"
            );
            for (name, weight) in &weights {
                assert!(
                    weight.is_finite() && *weight > 0.0,
                    "weight for stratum {name} ({profile}, {window}) must be finite and > 0, got {weight}"
                );
            }

            let req = BudgetPackRequest {
                query: "Why did we adopt stateless auth session token verification and how does adaptive budget packing protect src/core/auth.rs? การตรวจสอบโทเคน".to_string(),
                token_budget: window,
                namespace: Some("platform".to_string()),
                code_target: Some("src/core/auth.rs".to_string()),
                profile: Some(profile.to_string()),
            };

            let result: BudgetPackedResult = pack_adaptive_budget_scoped(&paths, req, None)
                .unwrap_or_else(|err| {
                    panic!("pack_adaptive_budget_scoped failed for ({profile}, {window}): {err}")
                });

            assert_eq!(result.profile, profile);
            assert_eq!(result.token_budget, window);
            assert!(
                result.total_tokens_used <= result.token_budget,
                "STRICT hard cap violated for ({profile}, {window}): used {} > budget {}",
                result.total_tokens_used,
                result.token_budget
            );
            assert!(
                result.total_tokens_used > 0,
                "expected non-zero token usage for ({profile}, {window})"
            );
            assert!(
                result.budget_utilization.is_finite()
                    && (0.0..=1.0).contains(&result.budget_utilization),
                "budget_utilization must be finite in [0.0, 1.0] for ({profile}, {window}), got {}",
                result.budget_utilization
            );

            let strata: &[StratumAllocation] = &result.strata;
            assert_eq!(
                strata.len(),
                6,
                "expected 6 strata allocations for ({profile}, {window})"
            );
            for s in strata {
                assert!(
                    s.utilization.is_finite() && (0.0..=1.0).contains(&s.utilization),
                    "stratum {} utilization out of range for ({profile}, {window}): {}",
                    s.stratum,
                    s.utilization
                );
            }

            assert!(
                !result.packed_prompt.trim().is_empty(),
                "packed_prompt must be non-empty for ({profile}, {window})"
            );
            assert!(
                !result.citations.is_empty(),
                "citations must be non-empty for ({profile}, {window})"
            );

            // At the spacious 32K window with the coding profile, all 6 seeded strata should contribute.
            if window == 32768 && profile == "coding" {
                for s in strata {
                    assert!(
                        s.items_included > 0,
                        "expected stratum {} to include items at 32768 coding window, got: {s:?}",
                        s.stratum
                    );
                }
            }
        }
    }
}

#[test]
fn e2e_adaptive_budget_pack_fail_closed_guest_scope_isolation() {
    const SECRET_SENTINEL: &str = "PersonalVaultSecret99";

    let store_dir = tempdir().expect("create isolated temp store dir");
    let work_vault = tempdir().expect("create isolated work vault dir");
    let personal_vault = tempdir().expect("create isolated secret_personal vault dir");

    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    // Seed "work" memories, blackboard, and docs.
    remember(
        &paths,
        RememberRequest {
            title: Some("Work Release Standing Rule".to_string()),
            content: "StandingRule: Work API endpoints require integration verification before merge.".to_string(),
            kind: Some(MemoryKind::Preference),
            namespace: Some("work".to_string()),
            tags: vec!["standing_rule".to_string(), "work".to_string()],
            pinned: true,
            importance: Some(0.9),
            ..RememberRequest::default()
        },
    )
    .expect("seed work standing rule");

    remember(
        &paths,
        RememberRequest {
            title: Some("Work Deployment Decision".to_string()),
            content: "Decided to deploy work API gateway behind mTLS with automated health checks.".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("work".to_string()),
            tags: vec!["decision".to_string(), "work".to_string()],
            importance: Some(0.85),
            ..RememberRequest::default()
        },
    )
    .expect("seed work decision");

    post_blackboard(
        &paths,
        BlackboardPostRequest {
            scope: Some("work".to_string()),
            agent: Some("work-agent".to_string()),
            kind: Some(BlackboardKind::Finding),
            title: "Work Staging Green".to_string(),
            content: "Work API staging cluster passed all smoke and contract checks.".to_string(),
            tags: vec!["work".to_string()],
            ttl_minutes: Some(240),
        },
    )
    .expect("seed work blackboard");

    write_file_with_parents(
        &work_vault.path().join("work_runbook.md"),
        "---\n\
title: \"Work API Deployment Runbook\"\n\
---\n\
# Work API Deployment\n\
Verify work staging health endpoints, mTLS certificates, and contract tests before production rollout.\n",
    );

    // Seed "secret_personal" memories, blackboard, and docs with PersonalVaultSecret99 sentinel.
    remember(
        &paths,
        RememberRequest {
            title: Some("Personal Vault Standing Rule".to_string()),
            content: format!(
                "StandingRule: Never disclose {SECRET_SENTINEL} outside secret_personal scope."
            ),
            kind: Some(MemoryKind::Preference),
            namespace: Some("secret_personal".to_string()),
            tags: vec!["standing_rule".to_string(), "personal".to_string()],
            pinned: true,
            importance: Some(0.99),
            ..RememberRequest::default()
        },
    )
    .expect("seed secret_personal standing rule");

    remember(
        &paths,
        RememberRequest {
            title: Some("Personal Vault Storage Decision".to_string()),
            content: format!(
                "Decided to archive {SECRET_SENTINEL} exclusively inside offline personal backup."
            ),
            kind: Some(MemoryKind::Decision),
            namespace: Some("secret_personal".to_string()),
            tags: vec!["decision".to_string(), "personal".to_string()],
            importance: Some(0.95),
            ..RememberRequest::default()
        },
    )
    .expect("seed secret_personal decision");

    post_blackboard(
        &paths,
        BlackboardPostRequest {
            scope: Some("secret_personal".to_string()),
            agent: Some("personal-agent".to_string()),
            kind: Some(BlackboardKind::Warning),
            title: format!("{SECRET_SENTINEL} Alert"),
            content: format!(
                "Confidential notice containing {SECRET_SENTINEL} for secret_personal only."
            ),
            tags: vec!["personal".to_string()],
            ttl_minutes: Some(240),
        },
    )
    .expect("seed secret_personal blackboard");

    write_file_with_parents(
        &personal_vault.path().join("personal_vault.md"),
        &format!(
            "---\n\
title: \"Personal Secret Vault\"\n\
---\n\
# Confidential Personal Ledger\n\
The private recovery phrase sentinel is {SECRET_SENTINEL}. Keep strictly inside secret_personal.\n"
        ),
    );

    ingest_dir_into_namespace(&paths, work_vault.path(), "work");
    ingest_dir_into_namespace(&paths, personal_vault.path(), "secret_personal");
    index_brain(&paths).expect("index both namespaces for RAG");
    build_raptor_index(&paths).expect("build RAPTOR tree across both namespaces");

    // 1. Positive control: unscoped master querying secret_personal CAN see the sentinel,
    //    proving the secret is genuinely indexed across the store.
    let master_check: BudgetPackedResult = pack_adaptive_budget_scoped(
        &paths,
        BudgetPackRequest {
            query: format!("{SECRET_SENTINEL} confidential personal ledger"),
            token_budget: 8192,
            namespace: Some("secret_personal".to_string()),
            code_target: None,
            profile: Some("balanced".to_string()),
        },
        None,
    )
    .expect("master query for secret_personal should succeed");
    assert!(
        master_check.packed_prompt.contains(SECRET_SENTINEL),
        "positive control failed: master query should observe {SECRET_SENTINEL}"
    );

    // 2. Guest scoped to ["work"] querying directly for PersonalVaultSecret99 + work terms
    //    must receive ONLY "work" context with ZERO PersonalVaultSecret99 leakage.
    let work_scopes = ["work".to_string()];
    let guest_result: BudgetPackedResult = pack_adaptive_budget_scoped(
        &paths,
        BudgetPackRequest {
            query: format!("{SECRET_SENTINEL} work API deployment staging"),
            token_budget: 8192,
            namespace: None,
            code_target: None,
            profile: Some("balanced".to_string()),
        },
        Some(work_scopes.as_slice()),
    )
    .expect("guest scoped to [\"work\"] should pack work context cleanly");

    assert!(guest_result.total_tokens_used <= guest_result.token_budget);
    assert_eq!(guest_result.strata.len(), 6);
    assert!(
        !guest_result.packed_prompt.trim().is_empty(),
        "guest scoped to [\"work\"] should receive non-empty work context"
    );
    assert!(
        !guest_result
            .packed_prompt
            .to_ascii_lowercase()
            .contains(&SECRET_SENTINEL.to_ascii_lowercase()),
        "ZERO leakage violated: packed_prompt leaked {SECRET_SENTINEL}: {}",
        guest_result.packed_prompt
    );
    assert!(
        !guest_result.packed_prompt.contains("secret_personal"),
        "ZERO leakage violated: packed_prompt referenced secret_personal scope: {}",
        guest_result.packed_prompt
    );
    for citation in &guest_result.citations {
        assert!(
            !citation
                .to_ascii_lowercase()
                .contains(&SECRET_SENTINEL.to_ascii_lowercase())
                && !citation.contains("secret_personal"),
            "ZERO leakage violated in citations: {citation}"
        );
    }

    // 3. Guest scoped to ["work"] requesting namespace "secret_personal" must fail closed.
    assert!(
        pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: format!("{SECRET_SENTINEL} vault"),
                token_budget: 4096,
                namespace: Some("secret_personal".to_string()),
                code_target: None,
                profile: Some("balanced".to_string()),
            },
            Some(work_scopes.as_slice()),
        )
        .is_err(),
        "guest scoped to [\"work\"] must fail closed when requesting secret_personal"
    );

    // 4. Empty allowed_scopes = Some(&[]) and blank-only scopes must fail closed.
    let empty_scopes: &[String] = &[];
    assert!(
        pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: "work API deployment".to_string(),
                token_budget: 4096,
                namespace: None,
                code_target: None,
                profile: Some("balanced".to_string()),
            },
            Some(empty_scopes),
        )
        .is_err(),
        "allowed_scopes = Some(&[]) must fail closed"
    );

    let blank_scopes = ["   ".to_string()];
    assert!(
        pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: "work API deployment".to_string(),
                token_budget: 4096,
                namespace: None,
                code_target: None,
                profile: Some("balanced".to_string()),
            },
            Some(blank_scopes.as_slice()),
        )
        .is_err(),
        "blank-only allowed_scopes must fail closed"
    );
}

#[test]
fn e2e_phase49_prospective_budget_helper_and_hippo_intent_profile_parity() {
    const PERSONAL_SENTINEL: &str = "PersonalScopeSentinel49";

    fn snapshot_tree_entries(root: &Path) -> BTreeMap<String, u64> {
        fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<String, u64>) {
            if !dir.exists() {
                return;
            }
            for entry in fs::read_dir(dir).expect("read directory for zero-write snapshot") {
                let entry = entry.expect("read directory entry");
                let path = entry.path();
                let meta = entry.metadata().expect("read entry metadata");
                let rel = path
                    .strip_prefix(base)
                    .expect("strip snapshot base prefix")
                    .to_string_lossy()
                    .into_owned();
                if meta.is_dir() {
                    out.insert(format!("{rel}/"), 0);
                    walk(base, &path, out);
                } else {
                    out.insert(rel, meta.len());
                }
            }
        }

        let mut out = BTreeMap::new();
        walk(root, root, &mut out);
        out
    }

    // 1. Exhaustive HippoQueryIntent -> adaptive budget profile parity across all 7 intents.
    let intent_cases = [
        (HippoQueryIntent::CodeImpact, "coding"),
        (HippoQueryIntent::Thematic, "research"),
        (HippoQueryIntent::Causal, "research"),
        (HippoQueryIntent::Procedural, "compact"),
        (HippoQueryIntent::Balanced, "balanced"),
        (HippoQueryIntent::Temporal, "balanced"),
        (HippoQueryIntent::MultiHop, "balanced"),
    ];
    assert_eq!(intent_cases.len(), 7);

    for (intent, expected_profile) in intent_cases {
        let profile = hippo_intent_to_budget_profile(intent);
        assert_eq!(
            profile, expected_profile,
            "unexpected budget profile mapping for {intent:?}"
        );
        for token_budget in [4096_usize, 8192_usize] {
            let weights = recommended_strata_weights(profile, token_budget);
            assert_eq!(weights.len(), 6);
            let sum: f64 = weights.iter().map(|(_, weight)| *weight).sum();
            assert!(
                (sum - 1.0).abs() < 1e-6,
                "weights for {intent:?} ({profile}) at budget {token_budget} must sum to 1.0, got {sum}"
            );
        }
    }

    // 2. Isolated empty store: fail-closed on Some(&[]) and blank scopes, valid summary return,
    //    and strictly zero disk writes.
    let empty_store_dir = tempdir().expect("create isolated empty store dir");
    let empty_paths = StorePaths::from_root(empty_store_dir.path().to_path_buf());
    let empty_scopes: &[String] = &[];
    let blank_scopes = ["   ".to_string()];
    let work_scopes = ["work".to_string()];

    assert!(
        prospective_prefetch_summary_line(
            &empty_paths,
            "SQLite WAL storage architecture",
            Some("src/rag/budget.rs"),
            Some(empty_scopes),
        )
        .is_err(),
        "allowed_scopes = Some(&[]) must fail closed on empty store"
    );
    assert!(
        prospective_prefetch_summary_line(
            &empty_paths,
            "SQLite WAL storage architecture",
            Some("src/rag/budget.rs"),
            Some(blank_scopes.as_slice()),
        )
        .is_err(),
        "blank-only allowed_scopes must fail closed on empty store"
    );

    let empty_unscoped = prospective_prefetch_summary_line(
        &empty_paths,
        "SQLite WAL storage architecture",
        None,
        None,
    )
    .expect("unscoped prospective summary on empty store should succeed");
    assert!(
        empty_unscoped
            .as_deref()
            .is_none_or(|line| !line.trim().is_empty()),
        "empty-store unscoped summary must be None or non-blank"
    );

    let empty_scoped = prospective_prefetch_summary_line(
        &empty_paths,
        "SQLite WAL storage architecture",
        Some("src/rag/budget.rs"),
        Some(work_scopes.as_slice()),
    )
    .expect("scoped prospective summary on empty store should succeed");
    assert!(
        empty_scoped
            .as_deref()
            .is_none_or(|line| !line.trim().is_empty()),
        "empty-store scoped summary must be None or non-blank"
    );

    assert!(
        snapshot_tree_entries(empty_store_dir.path()).is_empty(),
        "empty-store prospective_prefetch_summary_line must perform zero disk writes"
    );
    assert!(!empty_paths.brain.exists());
    assert!(!empty_paths.rag.exists());
    assert!(!empty_paths.graph.exists());

    // 3. Isolated populated store: seed "work" and "secret_personal" namespaces, verify fail-closed
    //    Some(&[]), valid non-empty summaries without cross-scope leakage, zero disk writes,
    //    and end-to-end profile recognition across all 7 intents.
    let store_dir = tempdir().expect("create isolated populated store dir");
    let work_vault = tempdir().expect("create isolated work vault dir");
    let personal_vault = tempdir().expect("create isolated personal vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    remember(
        &paths,
        RememberRequest {
            title: Some("Work WAL Standing Rule".to_string()),
            content: "Always keep SQLite WAL transactions short during indexing.".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("work".to_string()),
            tags: vec!["standing_rule".to_string(), "work".to_string()],
            pinned: true,
            importance: Some(0.95),
            ..RememberRequest::default()
        },
    )
    .expect("seed work standing rule");

    remember(
        &paths,
        RememberRequest {
            title: Some("Personal Scope Note".to_string()),
            content: format!("Keep {PERSONAL_SENTINEL} strictly inside secret_personal."),
            kind: Some(MemoryKind::Decision),
            namespace: Some("secret_personal".to_string()),
            tags: vec!["standing_rule".to_string(), "personal".to_string()],
            pinned: true,
            importance: Some(0.95),
            ..RememberRequest::default()
        },
    )
    .expect("seed secret_personal note");

    write_file_with_parents(
        &work_vault.path().join("sqlite_wal_architecture.md"),
        "---\n\
title: \"SQLite WAL Storage Architecture\"\n\
---\n\
# SQLite WAL Storage Architecture\n\
SQLite WAL allows concurrent readers and deterministic crash recovery for PanyaForge indexes.\n",
    );
    write_file_with_parents(
        &personal_vault.path().join("personal_note.md"),
        &format!(
            "---\n\
title: \"Personal Archive\"\n\
---\n\
# Personal Archive\n\
Isolated marker {PERSONAL_SENTINEL} belongs solely to secret_personal.\n"
        ),
    );

    ingest_dir_into_namespace(&paths, work_vault.path(), "work");
    ingest_dir_into_namespace(&paths, personal_vault.path(), "secret_personal");
    index_brain(&paths).expect("index isolated store for prospective summary parity test");

    let hippo_path = hippo_dual_graph_path(&paths);
    assert!(
        !hippo_path.exists(),
        "precondition failed: hippo dual graph should not exist prior to prefetch"
    );
    let snapshot_before = snapshot_tree_entries(store_dir.path());

    assert!(
        prospective_prefetch_summary_line(
            &paths,
            "SQLite WAL storage architecture",
            Some("src/rag/budget.rs"),
            Some(empty_scopes),
        )
        .is_err(),
        "allowed_scopes = Some(&[]) must fail closed on populated store"
    );

    let unscoped_summary = prospective_prefetch_summary_line(
        &paths,
        "SQLite WAL storage architecture",
        Some("src/rag/budget.rs"),
        None,
    )
    .expect("unscoped prospective summary on populated store should succeed")
    .expect("populated store should yield a non-empty prospective summary");
    assert!(
        !unscoped_summary.trim().is_empty()
            && unscoped_summary.contains("Anticipatory context for"),
        "unexpected unscoped prospective summary: {unscoped_summary}"
    );

    let scoped_summary = prospective_prefetch_summary_line(
        &paths,
        "SQLite WAL storage architecture",
        Some("src/rag/budget.rs"),
        Some(work_scopes.as_slice()),
    )
    .expect("scoped prospective summary on populated store should succeed")
    .expect("scoped populated store should yield a non-empty prospective summary");
    assert!(
        !scoped_summary.trim().is_empty() && scoped_summary.contains("Anticipatory context for"),
        "unexpected scoped prospective summary: {scoped_summary}"
    );
    assert!(
        !scoped_summary.contains(PERSONAL_SENTINEL),
        "scoped prospective summary leaked secret_personal content: {scoped_summary}"
    );

    assert!(
        !hippo_path.exists(),
        "prospective_prefetch_summary_line must not write hippo dual-graph files"
    );
    assert_eq!(
        snapshot_tree_entries(store_dir.path()),
        snapshot_before,
        "prospective_prefetch_summary_line must perform zero disk writes on populated store"
    );

    // 4. Verify every mapped HippoQueryIntent profile is honored end-to-end by adaptive budget packing.
    for (intent, expected_profile) in intent_cases {
        let mapped_profile = hippo_intent_to_budget_profile(intent);
        let packed: BudgetPackedResult = pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: "SQLite WAL storage architecture".to_string(),
                token_budget: 4096,
                namespace: Some("work".to_string()),
                code_target: None,
                profile: Some(mapped_profile.to_string()),
            },
            Some(work_scopes.as_slice()),
        )
        .expect("adaptive budget packing should accept every hippo_intent_to_budget_profile output");

        assert_eq!(
            packed.profile, expected_profile,
            "pack_adaptive_budget_scoped did not preserve mapped profile for {intent:?}"
        );
        assert_eq!(packed.strata.len(), 6);
        assert!(packed.total_tokens_used <= packed.token_budget);
    }
}
