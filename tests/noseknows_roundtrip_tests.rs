//! Phase 24 Dual-Stack Interoperability Integration Tests (PanyaForge <-> NoseKnows).
//!
//! Every test runs strictly inside an isolated `tempfile::tempdir()` workspace and
//! never touches `~/.noseknows`, `~/.panyaforge`, `~/.data-factory`, or `music/`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use panyaforge::brain::ingest::{
    ingest_brain, ingest_noseknows_notes_dir, load_chunks, load_documents,
};
use panyaforge::brain::memory::remember;
use panyaforge::brain::types::{
    BrainIngestConfig, MemoryKind, RagQueryRequest, RememberRequest, RetrievalMode,
};
use panyaforge::brain::{export_panyaforge_to_noseknows_md, NoseKnowsExportConfig};
use panyaforge::config::StorePaths;
use panyaforge::rag::{index_brain, query_rag};
use tempfile::tempdir;

const FAKE_SECRET: &str = "sk-proj-1234567890abcdefghijklmnop";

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
