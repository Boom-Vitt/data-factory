//! Phase 24 Dual-Stack Interoperability Integration Tests (PanyaForge <-> NoseKnows).
//!
//! Every test runs strictly inside an isolated `tempfile::tempdir()` workspace and
//! never touches `~/.noseknows`, `~/.panyaforge`, `~/.data-factory`, or `music/`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use panyaforge::brain::consolidate::{save_mined_skills, SkillPlaybook};
use panyaforge::brain::ingest::{
    ingest_brain, ingest_noseknows_notes_dir, load_chunks, load_documents,
};
use panyaforge::brain::memory::remember;
use panyaforge::brain::types::{
    BrainIngestConfig, MemoryKind, RagQueryRequest, RememberRequest, RetrievalMode,
};
use panyaforge::brain::{export_panyaforge_to_noseknows_md, NoseKnowsExportConfig};
use panyaforge::config::StorePaths;
use panyaforge::graphrag::hippo::{
    get_plasticity_stats_scoped, hippo_dual_graph_path, synaptic_weights_path,
    ConductanceQueryRequest, HippoQueryRequest,
};
use panyaforge::rag::{
    index_brain, query_rag, query_wave2_hippo_scoped, Wave2PprConfig, Wave2PprRequest,
};
use tempfile::tempdir;

const FAKE_SECRET: &str = concat!("sk-", "proj-1234567890abcdefghijklmnop");

fn collect_md_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    collect_md_files_inner(dir, &mut out);
    out.sort();
    out
}

fn collect_md_files_inner(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_md_files_inner(&path, out);
        } else if path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
        {
            out.push(path);
        }
    }
}

fn parse_frontmatter_block<'a>(raw: &'a str, file_path: &Path) -> (&'a str, &'a str) {
    let rest = raw
        .strip_prefix("---\r\n")
        .or_else(|| raw.strip_prefix("---\n"))
        .unwrap_or_else(|| {
            panic!(
                "exported note {} must begin with YAML frontmatter delimiter '---':\n{raw}",
                file_path.display()
            )
        });

    let mut offset = 0usize;
    for segment in rest.split_inclusive('\n') {
        let trimmed = segment.trim_end_matches(['\r', '\n']).trim();
        if trimmed == "---" || trimmed == "..." {
            let fm = &rest[..offset];
            let body = &rest[offset + segment.len()..];
            return (fm, body);
        }
        offset += segment.len();
    }

    panic!(
        "exported note {} is missing closing YAML frontmatter delimiter '---':\n{raw}",
        file_path.display()
    );
}

fn unquote_yaml_scalar(value: &str) -> String {
    let trimmed = value.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        serde_json::from_str::<String>(trimmed)
            .unwrap_or_else(|_| trimmed[1..trimmed.len() - 1].to_string())
    } else if trimmed.len() >= 2 && trimmed.starts_with('\'') && trimmed.ends_with('\'') {
        trimmed[1..trimmed.len() - 1].replace("''", "'")
    } else {
        trimmed.to_string()
    }
}

fn frontmatter_value(frontmatter: &str, key: &str) -> Option<String> {
    for line in frontmatter.lines() {
        if line.starts_with(' ') || line.starts_with('\t') {
            continue;
        }
        let Some((lhs, rhs)) = line.split_once(':') else {
            continue;
        };
        if lhs.trim().eq_ignore_ascii_case(key) {
            let val = unquote_yaml_scalar(rhs);
            if !val.is_empty() {
                return Some(val);
            }
        }
    }
    None
}

fn python3_available() -> bool {
    Command::new("python3")
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success())
}

fn run_factory_py(nk_home: &Path, fake_home: &Path, args: &[&str]) -> Output {
    Command::new("python3")
        .arg("factory.py")
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env("NOSEKNOWS_HOME", nk_home)
        .env("HOME", fake_home)
        .env("PYTHONUTF8", "1")
        .env_remove("NOSEKNOWS_EMBED_URL")
        .env_remove("NOSEKNOWS_EMBED_MODEL")
        .env_remove("CLAUDE_PROJECT_DIR")
        .output()
        .unwrap_or_else(|err| panic!("failed to execute python3 factory.py {args:?}: {err}"))
}

#[test]
fn e2e_panyaforge_to_noseknows_md_and_back_preserves_scopes_quotes_and_redacts_secrets() {
    let tmp = tempdir().expect("create isolated tempdir");
    let paths_a = StorePaths::from_root(tmp.path().join("store_a"));
    paths_a.ensure_dirs().expect("ensure store_a directories");

    let shared_quote = "ห้ามใช้ unwrap ในโค้ด production และต้องตรวจสอบสิทธิ์ก่อนเสมอ";

    // 1a. Seed shared (`default`) pinned standing rule (Thai + English) with verbatim quote + fake secret.
    let mut shared_meta = BTreeMap::new();
    shared_meta.insert("quote".to_string(), shared_quote.to_string());
    remember(
        &paths_a,
        RememberRequest {
            content: format!(
                "Shared Standing Rule OrbisThaiGuard: ห้ามใช้ unwrap ในโค้ด production และต้องตรวจสอบสิทธิ์ก่อนเสมอ; never embed API tokens like {FAKE_SECRET} in notes."
            ),
            title: Some("Shared Production Guard Rule".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("default".to_string()),
            tags: vec![
                "standing_rule".to_string(),
                "thai".to_string(),
                "security".to_string(),
            ],
            source_agent: Some("claude-code".to_string()),
            source_ref: Some("sess-shared-rule-01".to_string()),
            importance: Some(0.95),
            pinned: true,
            ttl_days: None,
            supersedes: None,
            metadata: shared_meta,
            ..Default::default()
        },
    )
    .expect("seed shared pinned standing rule");

    // 1b. Seed scoped (`project_x`) BugFix lesson.
    remember(
        &paths_a,
        RememberRequest {
            content: "ProjectXBugfixQuartz: Fixed Thai vowel cluster truncation inside chunker boundary logic for project_x pipeline.".to_string(),
            title: Some("Project X Thai Chunker Bugfix".to_string()),
            kind: Some(MemoryKind::BugFix),
            namespace: Some("project_x".to_string()),
            tags: vec!["lesson".to_string(), "bugfix".to_string()],
            source_agent: Some("codex".to_string()),
            source_ref: Some("sess-project-x-bug-01".to_string()),
            importance: Some(0.85),
            pinned: false,
            ttl_days: None,
            supersedes: None,
            metadata: BTreeMap::new(),
            ..Default::default()
        },
    )
    .expect("seed project_x BugFix lesson");

    // 1c. Seed scoped (`project_x`) Decision rule.
    remember(
        &paths_a,
        RememberRequest {
            content: "ProjectXDecisionCobalt: Always serialize project_x manifests with deterministic sorted keys before release.".to_string(),
            title: Some("Project X Deterministic Manifest Rule".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("project_x".to_string()),
            tags: vec!["standing_rule".to_string(), "decision".to_string()],
            source_agent: Some("claude-code".to_string()),
            source_ref: Some("sess-project-x-rule-02".to_string()),
            importance: Some(0.9),
            pinned: true,
            ttl_days: None,
            supersedes: None,
            metadata: BTreeMap::new(),
            ..Default::default()
        },
    )
    .expect("seed project_x Decision rule");

    // 1d. Seed scoped (`project_x`) Markdown document ingested via `ingest_brain`.
    // Use `redact_pii: false` on ingest so the raw fake secret persists in `documents.jsonl`
    // and proves `export_panyaforge_to_noseknows_md(..., redact_secrets: true)` redacts it.
    let docs_src_dir = tmp.path().join("project_x_docs");
    fs::create_dir_all(&docs_src_dir).expect("create project_x_docs dir");
    let project_x_md = docs_src_dir.join("project_x_architecture.md");
    fs::write(
        &project_x_md,
        format!(
            "# Project X Offline Architecture\n\n\
             ProjectXDocAmber: ระบบจัดเก็บความรู้สำหรับโครงการ project_x แบบออฟไลน์สมบูรณ์\n\
             Legacy debug token to scrub on export: {FAKE_SECRET}\n"
        ),
    )
    .expect("write project_x_architecture.md");

    let ingest_report = ingest_brain(
        &paths_a,
        &BrainIngestConfig {
            namespace: "project_x".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![project_x_md.to_string_lossy().into_owned()],
            redact_pii: false,
            ..BrainIngestConfig::default()
        },
    )
    .expect("ingest scoped project_x markdown document");
    assert_eq!(ingest_report.files_ingested, 1);

    // 2. Export via `export_panyaforge_to_noseknows_md` with `include_docs: true, redact_secrets: true`.
    let export_out = tmp.path().join("nk_export");
    let export_report = export_panyaforge_to_noseknows_md(
        &paths_a,
        &NoseKnowsExportConfig {
            out_dir: export_out.to_string_lossy().into_owned(),
            scope: None,
            include_docs: true,
            redact_secrets: true,
        },
    )
    .expect("export PanyaForge store to NoseKnows markdown");

    assert_eq!(export_report.memories_exported, 3);
    assert_eq!(export_report.docs_exported, 1);
    assert!(
        export_report.files_written.len() >= 4,
        "expected at least 4 exported .md files, got {}",
        export_report.files_written.len()
    );

    // 3. Assert exact NoseKnows directory layout, valid YAML frontmatter, and zero secret leaks.
    let expected_notes_dir = export_out.join("notes");
    assert!(
        expected_notes_dir.is_dir(),
        "expected <out>/notes directory at {}",
        expected_notes_dir.display()
    );
    assert_eq!(
        fs::canonicalize(&export_report.notes_dir).expect("canonicalize report.notes_dir"),
        fs::canonicalize(&expected_notes_dir).expect("canonicalize expected_notes_dir"),
        "report.notes_dir must match <out>/notes"
    );

    let scopes_project_x_dir = expected_notes_dir.join("scopes").join("project_x");
    assert!(
        scopes_project_x_dir.is_dir(),
        "expected <out>/notes/scopes/project_x directory at {}",
        scopes_project_x_dir.display()
    );

    let exported_files = collect_md_files(&expected_notes_dir);
    assert!(
        exported_files.len() >= 4,
        "expected at least 4 .md files under {}, found {}",
        expected_notes_dir.display(),
        exported_files.len()
    );

    let shared_root_files: Vec<&PathBuf> = exported_files
        .iter()
        .filter(|path| path.parent() == Some(expected_notes_dir.as_path()))
        .collect();
    assert!(
        !shared_root_files.is_empty(),
        "expected shared (`default`) note directly under <out>/notes/<shared>.md"
    );

    let scoped_project_x_files: Vec<&PathBuf> = exported_files
        .iter()
        .filter(|path| path.parent() == Some(scopes_project_x_dir.as_path()))
        .collect();
    assert!(
        scoped_project_x_files.len() >= 3,
        "expected at least 3 scoped notes under <out>/notes/scopes/project_x/, found {}",
        scoped_project_x_files.len()
    );

    let mut saw_shared_rule_with_said = false;
    let mut saw_project_x_lesson = false;
    let mut saw_project_x_rule = false;
    let mut saw_project_x_doc = false;

    for file_path in &exported_files {
        let raw = fs::read_to_string(file_path)
            .unwrap_or_else(|err| panic!("failed to read exported {}: {err}", file_path.display()));

        assert!(
            !raw.contains(FAKE_SECRET) && !raw.contains("sk-proj-"),
            "secret leaked into exported note {}:\n{raw}",
            file_path.display()
        );

        let (fm, body) = parse_frontmatter_block(&raw, file_path);
        assert!(
            !body.trim().is_empty(),
            "exported note {} must have non-empty body",
            file_path.display()
        );

        let note_type = frontmatter_value(fm, "type");
        let note_said = frontmatter_value(fm, "said");

        if file_path.parent() == Some(expected_notes_dir.as_path())
            && body.contains("OrbisThaiGuard")
        {
            assert_eq!(
                note_type.as_deref(),
                Some("rule"),
                "shared standing rule {} must declare `type: rule` in frontmatter:\n{fm}",
                file_path.display()
            );
            assert_eq!(
                note_said.as_deref(),
                Some(shared_quote),
                "shared standing rule {} must preserve verbatim `said:` quote in frontmatter:\n{fm}",
                file_path.display()
            );
            assert!(
                body.contains("ห้ามใช้ unwrap ในโค้ด production"),
                "shared standing rule {} must preserve Thai content:\n{body}",
                file_path.display()
            );
            saw_shared_rule_with_said = true;
        }

        if file_path.parent() == Some(scopes_project_x_dir.as_path()) {
            if body.contains("ProjectXBugfixQuartz") {
                assert_eq!(
                    note_type.as_deref(),
                    Some("lesson"),
                    "project_x BugFix note {} must declare `type: lesson` in frontmatter:\n{fm}",
                    file_path.display()
                );
                saw_project_x_lesson = true;
            }
            if body.contains("ProjectXDecisionCobalt") {
                assert_eq!(
                    note_type.as_deref(),
                    Some("rule"),
                    "project_x Decision note {} must declare `type: rule` in frontmatter:\n{fm}",
                    file_path.display()
                );
                saw_project_x_rule = true;
            }
            if body.contains("ProjectXDocAmber") {
                assert!(
                    body.contains("ระบบจัดเก็บความรู้สำหรับโครงการ project_x"),
                    "project_x exported doc {} must preserve Thai text:\n{body}",
                    file_path.display()
                );
                saw_project_x_doc = true;
            }
        }
    }

    assert!(
        saw_shared_rule_with_said,
        "did not find exported shared standing rule with `type: rule` and `said:` under <out>/notes/"
    );
    assert!(
        saw_project_x_lesson,
        "did not find exported project_x BugFix note with `type: lesson` under <out>/notes/scopes/project_x/"
    );
    assert!(
        saw_project_x_rule,
        "did not find exported project_x Decision note with `type: rule` under <out>/notes/scopes/project_x/"
    );
    assert!(
        saw_project_x_doc,
        "did not find exported project_x Markdown document under <out>/notes/scopes/project_x/"
    );

    // 4. Re-ingest the exported directory into a brand-new isolated `StorePaths` (`paths_b`).
    let paths_b = StorePaths::from_root(tmp.path().join("store_b"));
    paths_b.ensure_dirs().expect("ensure store_b directories");

    let exported_notes_dir = PathBuf::from(&export_report.notes_dir);
    let reingest_report = ingest_noseknows_notes_dir(&paths_b, &exported_notes_dir, true)
        .expect("re-ingest exported NoseKnows notes into store_b");
    assert!(
        reingest_report.files_ingested >= 4,
        "expected >= 4 files re-ingested into store_b, got {}",
        reingest_report.files_ingested
    );
    assert!(
        reingest_report.documents_total >= 4,
        "expected >= 4 documents in store_b, got {}",
        reingest_report.documents_total
    );

    // 5. Verify scopes (`default` vs `project_x`), quotes (`metadata["quote"]`), Thai content, and zero secret leaks.
    let docs_b = load_documents(&paths_b).expect("load documents from store_b");
    let chunks_b = load_chunks(&paths_b).expect("load chunks from store_b");
    assert!(docs_b.len() >= 4);
    assert!(chunks_b.len() >= 4);

    for doc in &docs_b {
        assert!(
            !doc.content.contains(FAKE_SECRET) && !doc.content.contains("sk-proj-"),
            "re-ingested doc {} must not contain leaked secrets",
            doc.id
        );
    }

    let shared_doc_b = docs_b
        .iter()
        .find(|d| d.namespace == "default" && d.content.contains("OrbisThaiGuard"))
        .expect("shared (`default`) standing rule must round-trip into namespace 'default'");
    assert_eq!(
        shared_doc_b.metadata.get("quote").map(String::as_str),
        Some(shared_quote),
        "verbatim `said:` quote must round-trip into metadata['quote']"
    );
    assert_eq!(
        shared_doc_b.metadata.get("kind").map(String::as_str),
        Some("rule"),
        "shared rule `type: rule` must round-trip into metadata['kind']"
    );
    assert!(
        shared_doc_b
            .content
            .contains("ห้ามใช้ unwrap ในโค้ด production"),
        "Thai content must survive full round-trip"
    );

    let project_x_docs_b: Vec<_> = docs_b
        .iter()
        .filter(|d| d.namespace == "project_x")
        .collect();
    assert!(
        project_x_docs_b.len() >= 3,
        "expected >= 3 docs in namespace 'project_x' after round-trip, found {}",
        project_x_docs_b.len()
    );
    assert!(
        project_x_docs_b.iter().any(|d| {
            d.content.contains("ProjectXBugfixQuartz")
                && d.metadata.get("kind").map(String::as_str) == Some("lesson")
        }),
        "project_x BugFix lesson must round-trip with namespace 'project_x' and kind 'lesson'"
    );
    assert!(
        project_x_docs_b.iter().any(|d| {
            d.content.contains("ProjectXDecisionCobalt")
                && d.metadata.get("kind").map(String::as_str) == Some("rule")
        }),
        "project_x Decision rule must round-trip with namespace 'project_x' and kind 'rule'"
    );
    assert!(
        project_x_docs_b.iter().any(|d| {
            d.content.contains("ProjectXDocAmber")
                && d.content.contains("ระบบจัดเก็บความรู้สำหรับโครงการ project_x")
        }),
        "project_x Markdown document must round-trip with Thai content intact"
    );

    // 6. Verify Hybrid RAG indexing and scoped recall on `paths_b`.
    let rag_stats = index_brain(&paths_b).expect("index re-ingested store_b into Hybrid RAG");
    assert!(rag_stats.chunks_indexed >= 4);

    let thai_shared_hits = query_rag(
        &paths_b,
        &RagQueryRequest {
            query: "ห้ามใช้ unwrap ในโค้ด production OrbisThaiGuard".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            namespace: Some("default".to_string()),
            ..RagQueryRequest::default()
        },
    )
    .expect("query Thai shared rule on store_b");
    assert!(
        thai_shared_hits
            .hits
            .iter()
            .any(|h| h.chunk.namespace == "default" && h.chunk.text.contains("OrbisThaiGuard")),
        "RAG recall on store_b must retrieve shared Thai+English standing rule"
    );

    let project_x_bug_hits = query_rag(
        &paths_b,
        &RagQueryRequest {
            query: "ProjectXBugfixQuartz Thai vowel cluster chunker".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            namespace: Some("project_x".to_string()),
            ..RagQueryRequest::default()
        },
    )
    .expect("query project_x BugFix lesson on store_b");
    assert!(
        !project_x_bug_hits.hits.is_empty(),
        "RAG recall on store_b must retrieve project_x BugFix lesson"
    );
    assert!(
        project_x_bug_hits
            .hits
            .iter()
            .all(|h| h.chunk.namespace == "project_x"),
        "scoped RAG query must only return project_x chunks"
    );
    assert!(
        project_x_bug_hits
            .hits
            .iter()
            .any(|h| h.chunk.text.contains("ProjectXBugfixQuartz")),
        "expected ProjectXBugfixQuartz in scoped RAG hits"
    );

    let project_x_doc_hits = query_rag(
        &paths_b,
        &RagQueryRequest {
            query: "ProjectXDocAmber ระบบจัดเก็บความรู้".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            namespace: Some("project_x".to_string()),
            ..RagQueryRequest::default()
        },
    )
    .expect("query project_x markdown doc on store_b");
    assert!(
        project_x_doc_hits
            .hits
            .iter()
            .any(|h| h.chunk.namespace == "project_x" && h.chunk.text.contains("ProjectXDocAmber")),
        "RAG recall on store_b must retrieve round-tripped project_x Markdown doc"
    );

    let default_isolation_hits = query_rag(
        &paths_b,
        &RagQueryRequest {
            query: "ProjectXBugfixQuartz".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            namespace: Some("default".to_string()),
            ..RagQueryRequest::default()
        },
    )
    .expect("query project_x marker inside default namespace");
    assert!(
        default_isolation_hits
            .hits
            .iter()
            .all(|h| h.chunk.namespace == "default" && !h.chunk.text.contains("ProjectXBugfixQuartz")),
        "project_x content must not leak into default-scoped RAG queries"
    );
}

#[test]
fn e2e_noseknows_python_brain_indexes_panyaforge_exported_notes() {
    let tmp = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(tmp.path().join("store_py"));
    paths.ensure_dirs().expect("ensure store_py directories");

    let unique_en_keyword = "KestrelLotusAnchor2026";
    let unique_thai_phrase = "สถาปัตยกรรมคลังปัญญาแบบออฟไลน์";
    let scoped_en_keyword = "SaffronGeckoScope2026";

    let mut shared_meta = BTreeMap::new();
    shared_meta.insert(
        "quote".to_string(),
        "เก็บโน้ตความรู้ทั้งหมดเป็นไฟล์มาร์กดาวน์ที่อ่านได้ทั้งสองระบบ".to_string(),
    );

    remember(
        &paths,
        RememberRequest {
            content: format!(
                "{unique_en_keyword}: {unique_thai_phrase} สำหรับเชื่อมโยง PanyaForge กับ NoseKnows โดยไม่ต้องพึ่งคลาวด์"
            ),
            title: Some("PanyaForge NoseKnows Bridge Standard".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("default".to_string()),
            tags: vec![
                "standing_rule".to_string(),
                "interop".to_string(),
                "thai".to_string(),
            ],
            source_agent: Some("claude-code".to_string()),
            source_ref: Some("sess-py-interop-01".to_string()),
            importance: Some(0.95),
            pinned: true,
            ttl_days: None,
            supersedes: None,
            metadata: shared_meta,
            ..Default::default()
        },
    )
    .expect("seed shared Thai+English memory for Python interop");

    remember(
        &paths,
        RememberRequest {
            content: format!(
                "{scoped_en_keyword}: แก้บั๊กการตัดคำภาษาไทยในดัชนีค้นหาของโครงการ project_x"
            ),
            title: Some("Project X Thai Tokenizer Lesson".to_string()),
            kind: Some(MemoryKind::BugFix),
            namespace: Some("project_x".to_string()),
            tags: vec!["lesson".to_string(), "project_x".to_string()],
            source_agent: Some("codex".to_string()),
            source_ref: Some("sess-py-interop-02".to_string()),
            importance: Some(0.85),
            pinned: false,
            ttl_days: None,
            supersedes: None,
            metadata: BTreeMap::new(),
            ..Default::default()
        },
    )
    .expect("seed scoped project_x memory for Python interop");

    let nk_home = tmp.path().join("nk_home");
    let nk_brain_dir = nk_home.join("brain");
    let expected_notes_dir = nk_brain_dir.join("notes");
    let fake_home = tmp.path().join("fake_home");
    fs::create_dir_all(&fake_home).expect("create fake_home dir");

    let export_report = export_panyaforge_to_noseknows_md(
        &paths,
        &NoseKnowsExportConfig {
            out_dir: nk_brain_dir.to_string_lossy().into_owned(),
            scope: None,
            include_docs: true,
            redact_secrets: true,
        },
    )
    .expect("export PanyaForge notes into <tmp>/nk_home/brain/notes");

    assert_eq!(export_report.memories_exported, 2);
    assert!(
        expected_notes_dir.is_dir(),
        "expected exported notes dir at {}",
        expected_notes_dir.display()
    );
    assert_eq!(
        fs::canonicalize(&export_report.notes_dir).expect("canonicalize exported notes_dir"),
        fs::canonicalize(&expected_notes_dir).expect("canonicalize expected_notes_dir"),
        "export_panyaforge_to_noseknows_md must export into <tmp>/nk_home/brain/notes"
    );

    if !python3_available() {
        eprintln!("skipping NoseKnows Python brain.py interop assertions: python3 not available");
        return;
    }

    // 1. Run `python3 factory.py brain build` against `<tmp>/nk_home`.
    let build_out = run_factory_py(&nk_home, &fake_home, &["brain", "build"]);
    let build_stdout = String::from_utf8_lossy(&build_out.stdout);
    let build_stderr = String::from_utf8_lossy(&build_out.stderr);
    assert!(
        build_out.status.success(),
        "python3 factory.py brain build failed (status={:?})\nstdout:\n{build_stdout}\nstderr:\n{build_stderr}",
        build_out.status.code()
    );
    assert!(
        nk_brain_dir.join("index.db").is_file(),
        "expected NoseKnows SQLite FTS5/Graph index at {}",
        nk_brain_dir.join("index.db").display()
    );
    assert!(
        build_stdout.contains("Indexed ") && !build_stdout.contains("Indexed 0 notes"),
        "expected NoseKnows brain build to index exported notes, got:\n{build_stdout}"
    );

    // 2. Run `python3 factory.py brain search "<unique keyword>"` for the shared Thai+English note.
    let search_en = run_factory_py(&nk_home, &fake_home, &["brain", "search", unique_en_keyword]);
    let search_en_stdout = String::from_utf8_lossy(&search_en.stdout);
    let search_en_stderr = String::from_utf8_lossy(&search_en.stderr);
    assert!(
        search_en.status.success(),
        "python3 factory.py brain search (EN) failed (status={:?})\nstdout:\n{search_en_stdout}\nstderr:\n{search_en_stderr}",
        search_en.status.code()
    );
    assert!(
        !search_en_stdout.contains("no matches"),
        "expected NoseKnows Python brain search to find exported note, got:\n{search_en_stdout}"
    );
    assert!(
        search_en_stdout.contains(unique_en_keyword) && search_en_stdout.contains(unique_thai_phrase),
        "expected Python brain search output to contain both English marker and Thai phrase:\n{search_en_stdout}"
    );

    // 3. Also verify Thai FTS5 3-gram retrieval directly via `factory.py brain search`.
    let search_th = run_factory_py(&nk_home, &fake_home, &["brain", "search", unique_thai_phrase]);
    let search_th_stdout = String::from_utf8_lossy(&search_th.stdout);
    let search_th_stderr = String::from_utf8_lossy(&search_th.stderr);
    assert!(
        search_th.status.success(),
        "python3 factory.py brain search (Thai) failed (status={:?})\nstdout:\n{search_th_stdout}\nstderr:\n{search_th_stderr}",
        search_th.status.code()
    );
    assert!(
        search_th_stdout.contains(unique_en_keyword),
        "expected Thai FTS5 query to retrieve the exported Thai+English note:\n{search_th_stdout}"
    );

    // 4. Verify scoped search retrieves `<notes>/scopes/project_x/*.md`.
    let search_scoped = run_factory_py(
        &nk_home,
        &fake_home,
        &["brain", "search", scoped_en_keyword, "--scope", "project_x"],
    );
    let search_scoped_stdout = String::from_utf8_lossy(&search_scoped.stdout);
    let search_scoped_stderr = String::from_utf8_lossy(&search_scoped.stderr);
    assert!(
        search_scoped.status.success(),
        "python3 factory.py brain search --scope project_x failed (status={:?})\nstdout:\n{search_scoped_stdout}\nstderr:\n{search_scoped_stderr}",
        search_scoped.status.code()
    );
    assert!(
        search_scoped_stdout.contains(scoped_en_keyword)
            && search_scoped_stdout.contains("scopes/project_x/"),
        "expected scoped Python brain search to retrieve project_x note:\n{search_scoped_stdout}"
    );

    // 5. Confirm isolation: fake_home was not polluted with default home stores.
    assert!(!fake_home.join(".noseknows").exists());
    assert!(!fake_home.join(".panyaforge").exists());
    assert!(!fake_home.join(".data-factory").exists());
}

#[test]
fn e2e_skills_and_workflows_export_to_noseknows_md_and_python_fts5_search() {
    let tmp = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(tmp.path().join("store_skills_workflows"));
    paths
        .ensure_dirs()
        .expect("ensure store_skills_workflows directories");

    let embedded_secret = concat!("sk-", "live-1234567890abcdef1234567890");
    let skill_marker = "CobaltRunbookSkill2026";
    let skill_thai = "คู่มือตรวจสอบโค้ดรัสต์อัตโนมัติ";

    // 1a. Seed recurring `cargo clippy -> cargo test` runbooks so workflow mining extracts the chain.
    for (idx, suffix) in [
        ("01", "Always verify zero warnings before merging."),
        ("02", "Verify lint and unit test suites locally."),
        (
            "03",
            concat!("Never paste token sk-", "live-1234567890abcdef1234567890 into release logs."),
        ),
    ] {
        remember(
            &paths,
            RememberRequest {
                content: format!("Runbook: cargo clippy -> cargo test\n{suffix}"),
                title: Some(format!("Rust Pre-Commit Runbook {idx}")),
                kind: Some(MemoryKind::Procedural),
                namespace: Some("default".to_string()),
                tags: vec![
                    "rust".to_string(),
                    "runbook".to_string(),
                    "workflow".to_string(),
                ],
                source_agent: Some("claude-code".to_string()),
                source_ref: Some(format!("sess-runbook-{idx}")),
                importance: Some(0.85),
                ..RememberRequest::default()
            },
        )
        .expect("seed recurring cargo clippy -> cargo test runbook");
    }

    // 1b. Seed a mined procedural skill containing an embedded live-style secret to prove redaction.
    save_mined_skills(
        &paths,
        &[SkillPlaybook {
            id: "skill_cobalt_runbook_01".to_string(),
            title: format!("{skill_marker} Rust Lint And Test Playbook"),
            scope: "default".to_string(),
            trigger_keywords: vec![
                "clippy".to_string(),
                "cargo".to_string(),
                skill_marker.to_string(),
            ],
            steps: vec![
                format!(
                    "{skill_marker}: {skill_thai} — run cargo clippy --all-targets -- -D warnings then cargo test"
                ),
                format!(
                    "Never embed live API credentials like {embedded_secret} inside exported playbooks"
                ),
            ],
            pitfalls: vec![format!(
                "Leaking secret {embedded_secret} into NoseKnows markdown notes breaks offline hygiene"
            )],
            evidence_memory_ids: vec![
                "mem-runbook-01".to_string(),
                "mem-runbook-02".to_string(),
            ],
            confidence: 0.92,
            updated_at: "2026-04-10T00:00:00Z".to_string(),
            ..Default::default()
        }],
    )
    .expect("persist mined procedural skill with embedded secret");

    // 2. Export mined skills & recurring workflows into `<tmp>/nk_home/brain/notes`.
    let nk_home = tmp.path().join("nk_home");
    let nk_brain_dir = nk_home.join("brain");
    let export_dir = nk_brain_dir.join("notes");
    let fake_home = tmp.path().join("fake_home");
    fs::create_dir_all(&fake_home).expect("create fake_home dir");
    fs::create_dir_all(&export_dir).expect("create NoseKnows notes export dir");

    let written_count =
        panyaforge::brain::export_noseknows::export_skills_and_workflows_to_noseknows_md(
            &paths,
            &export_dir,
            None,
        )
        .expect("export mined skills and recurring workflows to NoseKnows markdown");

    // 3. Verify >= 1 `.md` file written (both skill + workflow), valid YAML frontmatter, and zero secret leaks.
    assert!(
        written_count >= 2,
        "expected >= 2 exported .md files (skill + workflow), got {written_count}"
    );
    let exported_files = collect_md_files(&export_dir);
    assert!(
        !exported_files.is_empty(),
        "expected >= 1 exported .md file under {}, found 0",
        export_dir.display()
    );
    assert_eq!(
        exported_files.len(),
        written_count,
        "disk .md count must match export_skills_and_workflows_to_noseknows_md return count"
    );

    let mut combined_exported = String::new();
    let mut saw_skill_type = false;
    let mut saw_workflow_type = false;
    for file_path in &exported_files {
        let path_str = file_path.to_string_lossy();
        assert!(
            !path_str.contains(embedded_secret) && !path_str.contains("sk-live-"),
            "secret leaked into exported filename: {path_str}"
        );

        let raw = fs::read_to_string(file_path)
            .unwrap_or_else(|err| panic!("failed to read exported {}: {err}", file_path.display()));
        assert!(
            !raw.contains(embedded_secret) && !raw.contains("sk-live-"),
            "secret leaked into exported note {}:\n{raw}",
            file_path.display()
        );

        let (fm, body) = parse_frontmatter_block(&raw, file_path);
        assert!(
            !body.trim().is_empty(),
            "exported note {} must have non-empty body",
            file_path.display()
        );

        match frontmatter_value(fm, "type").as_deref() {
            Some("skill") => saw_skill_type = true,
            Some("workflow") => saw_workflow_type = true,
            _ => {}
        }

        combined_exported.push_str(&raw);
        combined_exported.push('\n');
    }

    assert!(
        saw_skill_type,
        "expected an exported note with `type: skill` frontmatter:\n{combined_exported}"
    );
    assert!(
        saw_workflow_type,
        "expected an exported note with `type: workflow` frontmatter:\n{combined_exported}"
    );
    assert!(
        combined_exported.contains("[REDACTED]"),
        "expected embedded secret to be replaced with [REDACTED]:\n{combined_exported}"
    );

    assert!(
        combined_exported.contains("cargo clippy") && combined_exported.contains("cargo test"),
        "expected exported markdown to include mined `cargo clippy -> cargo test` workflow:\n{combined_exported}"
    );
    assert!(
        combined_exported.contains(skill_marker),
        "expected exported markdown to include mined skill marker `{skill_marker}`:\n{combined_exported}"
    );

    if !python3_available() {
        eprintln!(
            "skipping NoseKnows Python brain.py skills/workflows interop assertions: python3 not available"
        );
        return;
    }

    // 4. Build live NoseKnows Python FTS5/Graph SQLite index from exported notes.
    let build_out = run_factory_py(&nk_home, &fake_home, &["brain", "build"]);
    let build_stdout = String::from_utf8_lossy(&build_out.stdout);
    let build_stderr = String::from_utf8_lossy(&build_out.stderr);
    assert!(
        build_out.status.success(),
        "python3 factory.py brain build failed (status={:?})\nstdout:\n{build_stdout}\nstderr:\n{build_stderr}",
        build_out.status.code()
    );
    assert!(
        nk_brain_dir.join("index.db").is_file(),
        "expected NoseKnows SQLite FTS5/Graph index at {}",
        nk_brain_dir.join("index.db").display()
    );
    assert!(
        build_stdout.contains("Indexed ") && !build_stdout.contains("Indexed 0 notes"),
        "expected NoseKnows brain build to index exported skills/workflows, got:\n{build_stdout}"
    );

    // 5. Verify live Python FTS5 search retrieves the Rust-mined `cargo clippy -> cargo test` workflow.
    let search_wf = run_factory_py(&nk_home, &fake_home, &["brain", "search", "cargo clippy"]);
    let search_wf_stdout = String::from_utf8_lossy(&search_wf.stdout);
    let search_wf_stderr = String::from_utf8_lossy(&search_wf.stderr);
    assert!(
        search_wf.status.success(),
        "python3 factory.py brain search (workflow) failed (status={:?})\nstdout:\n{search_wf_stdout}\nstderr:\n{search_wf_stderr}",
        search_wf.status.code()
    );
    assert!(
        !search_wf_stdout.contains("no matches"),
        "expected NoseKnows Python FTS5 search to find exported workflow, got:\n{search_wf_stdout}"
    );
    assert!(
        search_wf_stdout.contains("cargo clippy") && search_wf_stdout.contains("cargo test"),
        "expected Python FTS5 workflow search to return both `cargo clippy` and `cargo test`:\n{search_wf_stdout}"
    );
    assert!(
        !search_wf_stdout.contains(embedded_secret) && !search_wf_stdout.contains("sk-live-"),
        "secret must never appear in Python FTS5 workflow search output:\n{search_wf_stdout}"
    );

    // 6. Verify live Python FTS5 search retrieves the Rust-mined skill playbook (English + Thai).
    let search_skill = run_factory_py(&nk_home, &fake_home, &["brain", "search", skill_marker]);
    let search_skill_stdout = String::from_utf8_lossy(&search_skill.stdout);
    let search_skill_stderr = String::from_utf8_lossy(&search_skill.stderr);
    assert!(
        search_skill.status.success(),
        "python3 factory.py brain search (skill) failed (status={:?})\nstdout:\n{search_skill_stdout}\nstderr:\n{search_skill_stderr}",
        search_skill.status.code()
    );
    assert!(
        !search_skill_stdout.contains("no matches"),
        "expected NoseKnows Python FTS5 search to find exported skill, got:\n{search_skill_stdout}"
    );
    assert!(
        search_skill_stdout.contains(skill_marker) && search_skill_stdout.contains(skill_thai),
        "expected Python FTS5 skill search to return both `{skill_marker}` and Thai phrase:\n{search_skill_stdout}"
    );
    assert!(
        !search_skill_stdout.contains(embedded_secret) && !search_skill_stdout.contains("sk-live-"),
        "secret must never appear in Python FTS5 skill search output:\n{search_skill_stdout}"
    );

    // 7. Verify Thai FTS5 3-gram retrieval on the exported skill note.
    let search_th = run_factory_py(&nk_home, &fake_home, &["brain", "search", skill_thai]);
    let search_th_stdout = String::from_utf8_lossy(&search_th.stdout);
    let search_th_stderr = String::from_utf8_lossy(&search_th.stderr);
    assert!(
        search_th.status.success(),
        "python3 factory.py brain search (Thai skill) failed (status={:?})\nstdout:\n{search_th_stdout}\nstderr:\n{search_th_stderr}",
        search_th.status.code()
    );
    assert!(
        search_th_stdout.contains(skill_marker),
        "expected Thai FTS5 query to retrieve exported mined skill `{skill_marker}`:\n{search_th_stdout}"
    );

    // 8. Confirm isolation: fake_home was not polluted with default home stores.
    assert!(!fake_home.join(".noseknows").exists());
    assert!(!fake_home.join(".panyaforge").exists());
    assert!(!fake_home.join(".data-factory").exists());
}

#[test]
fn e2e_phase49_legacy_store_compat_with_wave2_and_plasticity_zero_writes() {
    let tmp = tempdir().expect("create isolated tempdir");
    let legacy_root = tmp.path().join(".noseknows");
    let mut paths = StorePaths::from_root(legacy_root);
    paths.using_legacy_store = true;

    assert_eq!(
        paths.root.file_name().and_then(|name| name.to_str()),
        Some(".noseknows")
    );
    assert!(paths.using_legacy_store);

    // Seed NoseKnows-style markdown notes in an isolated directory outside `paths.brain`
    // across `work` and `secret` scopes to verify scoped Wave-2 isolation on legacy stores.
    let notes_dir = tmp.path().join("legacy_notes");
    let work_dir = notes_dir.join("scopes").join("work");
    let secret_dir = notes_dir.join("scopes").join("secret");
    fs::create_dir_all(&work_dir).expect("create work notes directory");
    fs::create_dir_all(&secret_dir).expect("create secret notes directory");

    fs::write(
        work_dir.join("naga_gateway.md"),
        "---\n\
         id: legacy-work-naga\n\
         title: Legacy NagaGateway Router\n\
         type: doc\n\
         scope: work\n\
         ---\n\n\
         [[NagaGateway]] delegates signing to [[KraitVault]] in the legacy NoseKnows workspace.\n\
         All work-scoped traffic on [[NagaGateway]] routes through [[KraitVault]].\n",
    )
    .expect("write legacy work note 1");

    fs::write(
        work_dir.join("krait_vault.md"),
        "---\n\
         id: legacy-work-krait\n\
         title: Legacy KraitVault Signing Policy\n\
         type: doc\n\
         scope: work\n\
         ---\n\n\
         [[KraitVault]] rotates Ed25519 keys in HSM-Slot-7 every 14 days.\n\
         Audit playbooks verify [[KraitVault]] key rotation schedules across legacy stores.\n",
    )
    .expect("write legacy work note 2");

    fs::write(
        secret_dir.join("vault_alpha.md"),
        "---\n\
         id: legacy-secret-alpha\n\
         title: Secret Vault Alpha\n\
         type: doc\n\
         scope: secret\n\
         ---\n\n\
         ClassifiedMarkerPhase49 protects isolated secret namespace entries only.\n",
    )
    .expect("write legacy secret note");

    let ingest_report = ingest_noseknows_notes_dir(&paths, &notes_dir, true)
        .expect("ingest legacy NoseKnows notes into .noseknows store");
    assert_eq!(ingest_report.files_ingested, 3);
    assert!(
        ingest_report.documents_total >= 3,
        "expected >= 3 ingested legacy documents, got {}",
        ingest_report.documents_total
    );

    // `ingest_noseknows_notes_dir` ensures store directories exist, leaving `paths.graph` empty.
    // Remove the empty `paths.graph` directory so any write or directory creation during
    // read-only Wave-2 or plasticity queries fails this test immediately.
    assert!(
        fs::read_dir(&paths.graph)
            .expect("read empty graph dir after ingest")
            .next()
            .is_none(),
        "ingest must not write any files into paths.graph"
    );
    fs::remove_dir(&paths.graph)
        .expect("remove empty paths.graph directory before read-only checks");
    assert!(!paths.graph.exists());
    assert!(!hippo_dual_graph_path(&paths).exists());
    assert!(!synaptic_weights_path(&paths).exists());

    let work_scope = ["work".to_string()];

    // 1. Run scoped Wave-2 HippoRAG query against the legacy `.noseknows` store.
    let wave2_req = Wave2PprRequest {
        conductance: ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "NagaGateway KraitVault Ed25519 key rotation".to_string(),
                top_k: 5,
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        },
        wave2_config: Wave2PprConfig::default(),
    };
    let wave2_resp = query_wave2_hippo_scoped(&paths, &wave2_req, Some(work_scope.as_slice()))
        .expect("scoped Wave-2 query on legacy .noseknows store");

    assert!(
        !wave2_resp.hits.is_empty(),
        "expected non-empty Wave-2 hits from legacy .noseknows store"
    );
    assert!(
        wave2_resp.hits.iter().all(|hit| hit.namespace == "work"),
        "expected all scoped Wave-2 hits to stay in `work` namespace, got: {:?}",
        wave2_resp
            .hits
            .iter()
            .map(|h| (&h.namespace, &h.doc_title))
            .collect::<Vec<_>>()
    );
    assert!(
        wave2_resp.hits.iter().any(|hit| {
            hit.doc_title.contains("NagaGateway")
                || hit.doc_title.contains("KraitVault")
                || hit.preview.contains("HSM-Slot-7")
        }),
        "expected Wave-2 hits to include NagaGateway/KraitVault notes"
    );
    assert!(
        !wave2_resp.trace_en.contains("ClassifiedMarkerPhase49")
            && !wave2_resp.trace_th.contains("ClassifiedMarkerPhase49"),
        "out-of-scope secret marker must never leak into Wave-2 traces"
    );
    assert!(!wave2_resp.trace_en.is_empty());
    assert!(!wave2_resp.trace_th.is_empty());

    // Fail-closed check: empty allowed_scopes must error without touching disk.
    assert!(
        query_wave2_hippo_scoped(&paths, &wave2_req, Some(&[])).is_err(),
        "query_wave2_hippo_scoped must fail closed on empty allowed_scopes"
    );

    // 2. Run scoped and global plasticity stats queries against the legacy `.noseknows` store.
    let stats_scoped = get_plasticity_stats_scoped(&paths, Some(work_scope.as_slice()))
        .expect("scoped plasticity stats on legacy .noseknows store");
    assert_eq!(stats_scoped.total_tracked_edges, 0);
    assert_eq!(stats_scoped.potentiated_edges, 0);
    assert_eq!(stats_scoped.depressed_edges, 0);
    assert_eq!(stats_scoped.neutral_edges, 0);
    assert!((stats_scoped.mean_multiplier - 1.0).abs() < 1e-9);
    assert!(!stats_scoped.trace_en.is_empty());
    assert!(!stats_scoped.trace_th.is_empty());

    let stats_global = get_plasticity_stats_scoped(&paths, None)
        .expect("global plasticity stats on legacy .noseknows store");
    assert_eq!(stats_global.total_tracked_edges, 0);
    assert!(!stats_global.trace_en.is_empty());

    // Fail-closed check: empty allowed_scopes must error without touching disk.
    assert!(
        get_plasticity_stats_scoped(&paths, Some(&[])).is_err(),
        "get_plasticity_stats_scoped must fail closed on empty allowed_scopes"
    );

    // 3. Assert ZERO disk writes to `paths.graph` after all Wave-2 and plasticity queries.
    assert!(
        !paths.graph.exists(),
        "Wave-2 and plasticity queries must not create paths.graph at {}",
        paths.graph.display()
    );
    assert!(
        !hippo_dual_graph_path(&paths).exists(),
        "Wave-2 query must perform zero writes to hippo_dual_graph.json"
    );
    assert!(
        !synaptic_weights_path(&paths).exists(),
        "plasticity stats query must perform zero writes to synaptic_weights.json"
    );
}
