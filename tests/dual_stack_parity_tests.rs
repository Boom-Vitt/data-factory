//! Phase 36 Dual-Stack Rust ↔ Python & Packaging Parity integration tests:
//! 1. Upstream NoseKnows version parity (`0.1.0`) and `skills/second-brain/SKILL.md`
//!    compact line budget + Beyond-Paper MCP tool coverage.
//! 2. `Dockerfile.panyaforge` hardening contract and `.github/workflows/test.yml`
//!    dual-stack CI wiring.
//! 3. `panyaforge_cli.py --help` forwarding and isolated `panyaforge doctor --json`
//!    `beyond_paper` + `mcp_capabilities` contract.
//! 4. Beyond-Paper benchmark determinism SHA-256 fingerprint and SPDX batch
//!    zero-taint license gate parity.

use panyaforge::bridge::benchmark::{
    run_beyond_paper_benchmark, verify_benchmark_determinism_fingerprint, BenchmarkConfig,
};
use panyaforge::config::StorePaths;
use panyaforge::corpus::license_gate::evaluate_spdx_batch;
use serde_json::Value;
use std::fs;
use std::path::Path;
use std::process::Command;
use tempfile::tempdir;

const BIN: &str = env!("CARGO_BIN_EXE_panyaforge");

fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn read_repo_file(rel_path: &str) -> String {
    let full_path = repo_root().join(rel_path);
    fs::read_to_string(&full_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", full_path.display()))
}

fn isolated_cmd(program: &str, store: &Path) -> Command {
    let iso_home = store.join("_isolated_home");
    fs::create_dir_all(&iso_home).expect("create isolated home directory");
    let mut cmd = Command::new(program);
    cmd.env("DATA_FACTORY_DIR", store)
        .env("DATA_FACTORY_HOME", store)
        .env("PANYAFORGE_HOME", store)
        .env("NOSEKNOWS_HOME", store)
        .env("PANYAFORGE_NO_OPEN", "1")
        .env("DATA_FACTORY_NO_OPEN", "1")
        .env("HOME", &iso_home)
        .env("USERPROFILE", &iso_home)
        .env("HF_HOME", iso_home.join("hf"))
        .env("XDG_CONFIG_HOME", iso_home.join(".config"))
        .env_remove("PANYAFORGE_TOKEN")
        .env_remove("DATA_FACTORY_TOKEN")
        .env_remove("NOSEKNOWS_TOKEN");
    cmd
}

#[test]
fn e2e_upstream_version_parity_and_skill_line_budget() {
    let plugin_raw = read_repo_file(".claude-plugin/plugin.json");
    let plugin_json: Value =
        serde_json::from_str(&plugin_raw).expect("parse .claude-plugin/plugin.json");
    assert_eq!(
        plugin_json["version"].as_str(),
        Some("0.1.0"),
        ".claude-plugin/plugin.json must preserve upstream version 0.1.0"
    );

    let pyproject = read_repo_file("pyproject.toml");
    assert!(
        pyproject
            .lines()
            .any(|line| line.trim() == r#"version = "0.1.0""#),
        "pyproject.toml must preserve upstream version \"0.1.0\""
    );

    let factory_py = read_repo_file("factory.py");
    assert!(
        factory_py.contains(r#""version": "0.1.0""#),
        "factory.py must preserve upstream MCP serverInfo version \"0.1.0\""
    );

    let skill_md = read_repo_file("skills/second-brain/SKILL.md");
    let line_count = skill_md.lines().count();
    assert!(
        (1..60).contains(&line_count),
        "skills/second-brain/SKILL.md must stay under 60 lines, got {line_count}"
    );
    for tool_name in [
        "panyaforge_verify_answer",
        "panyaforge_code_impact",
        "panyaforge_run_benchmark",
    ] {
        assert!(
            skill_md.contains(tool_name),
            "skills/second-brain/SKILL.md must mention {tool_name}"
        );
    }
}

#[test]
fn e2e_dockerfile_and_github_ci_dual_stack_contracts() {
    let dockerfile = read_repo_file("Dockerfile.panyaforge");
    assert!(
        dockerfile
            .lines()
            .map(str::trim_start)
            .any(|line| line.starts_with("HEALTHCHECK")),
        "Dockerfile.panyaforge must define a HEALTHCHECK instruction"
    );

    let user_spec = dockerfile
        .lines()
        .map(str::trim)
        .find_map(|line| line.strip_prefix("USER "))
        .map(str::trim)
        .expect("Dockerfile.panyaforge must declare a non-root USER instruction");
    assert!(
        !user_spec.is_empty()
            && !user_spec.eq_ignore_ascii_case("root")
            && user_spec != "0"
            && !user_spec.starts_with("0:"),
        "Dockerfile.panyaforge USER must be non-root, got: USER {user_spec}"
    );

    assert!(
        dockerfile
            .lines()
            .map(str::trim_start)
            .any(|line| line.starts_with('#') && line.contains("PANYAFORGE_TOKEN")),
        "Dockerfile.panyaforge must include PANYAFORGE_TOKEN security comments"
    );

    let ci_yml = read_repo_file(".github/workflows/test.yml");
    for required in [
        "cargo clippy",
        "cargo test",
        "node --check",
        "test_factory.py",
        "test_brain.py",
        "test_panyaforge_compat.py",
    ] {
        assert!(
            ci_yml.contains(required),
            ".github/workflows/test.yml must wire '{required}'"
        );
    }
}

#[test]
fn e2e_python_cli_wrapper_help_and_doctor_forwarding() {
    let tmp = tempdir().expect("create isolated temp dir");
    let store = tmp.path().join("store");
    fs::create_dir_all(&store).expect("create isolated store dir");

    let help_output = isolated_cmd("python3", &store)
        .current_dir(repo_root())
        .env("PANYAFORGE_BIN", BIN)
        .env("PANYAFORGE_NO_AUTOBUILD", "1")
        .arg(repo_root().join("panyaforge_cli.py"))
        .arg("--help")
        .output()
        .expect("run python3 panyaforge_cli.py --help");

    let help_stdout = String::from_utf8_lossy(&help_output.stdout);
    let help_stderr = String::from_utf8_lossy(&help_output.stderr);
    assert!(
        help_output.status.success(),
        "python3 panyaforge_cli.py --help failed (status={:?})\nstdout:\n{help_stdout}\nstderr:\n{help_stderr}",
        help_output.status
    );
    let help_combined = format!("{help_stdout}\n{help_stderr}");
    for subcmd in ["brain", "rag", "graph", "bridge"] {
        assert!(
            help_combined.contains(subcmd),
            "panyaforge_cli.py --help missing subcommand '{subcmd}':\n{help_combined}"
        );
    }

    let doctor_output = isolated_cmd(BIN, &store)
        .args(["doctor", "--json"])
        .output()
        .expect("run compiled panyaforge doctor --json");

    let doctor_stdout = String::from_utf8_lossy(&doctor_output.stdout);
    let doctor_stderr = String::from_utf8_lossy(&doctor_output.stderr);
    assert!(
        doctor_output.status.success(),
        "panyaforge doctor --json failed (status={:?})\nstdout:\n{doctor_stdout}\nstderr:\n{doctor_stderr}",
        doctor_output.status
    );

    let doctor_json: Value = serde_json::from_str(&doctor_stdout)
        .unwrap_or_else(|e| panic!("invalid JSON from doctor --json: {e}\n{doctor_stdout}"));

    let beyond_paper = doctor_json["beyond_paper"]
        .as_object()
        .unwrap_or_else(|| panic!("doctor --json missing 'beyond_paper' block: {doctor_json}"));
    assert!(
        beyond_paper
            .get("edition")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty()),
        "doctor --json missing non-empty beyond_paper.edition: {doctor_json}"
    );
    for num_field in ["workflows_mined", "knowledge_gaps"] {
        assert!(
            beyond_paper.get(num_field).is_some_and(Value::is_number),
            "doctor --json beyond_paper.{num_field} must be numeric: {doctor_json}"
        );
    }

    let mcp_caps = doctor_json["mcp_capabilities"]
        .as_object()
        .unwrap_or_else(|| panic!("doctor --json missing 'mcp_capabilities' block: {doctor_json}"));
    let tools = mcp_caps
        .get("tools")
        .and_then(Value::as_u64)
        .expect("doctor --json mcp_capabilities.tools missing");
    assert!(
        tools >= 60,
        "expected mcp_capabilities.tools >= 60, got {tools}"
    );
    let resources = mcp_caps
        .get("resources")
        .and_then(Value::as_u64)
        .expect("doctor --json mcp_capabilities.resources missing");
    assert!(
        resources >= 27,
        "expected mcp_capabilities.resources >= 27, got {resources}"
    );
    let prompts = mcp_caps
        .get("prompts")
        .and_then(Value::as_u64)
        .expect("doctor --json mcp_capabilities.prompts missing");
    assert!(
        prompts >= 19,
        "expected mcp_capabilities.prompts >= 19, got {prompts}"
    );
}

#[test]
fn e2e_benchmark_determinism_fingerprint_and_spdx_batch_gate() {
    let tmp = tempdir().expect("create isolated benchmark temp dir");
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().expect("initialize isolated store dirs");

    let report = run_beyond_paper_benchmark(
        &paths,
        BenchmarkConfig {
            top_k: 5,
            save_report: false,
            include_case_details: false,
        },
    )
    .expect("run_beyond_paper_benchmark should succeed");

    assert_eq!(
        report.architectures.len(),
        8,
        "beyond-paper benchmark must evaluate 8 architectures"
    );
    assert_eq!(
        report.category_breakdown.len(),
        7,
        "beyond-paper benchmark must cover 7 categories"
    );
    assert_eq!(
        report.total_cases, 28,
        "beyond-paper benchmark must evaluate 28 cases"
    );
    assert!(
        report.panyaforge_vs_hipporag_v2_gain.is_finite(),
        "panyaforge_vs_hipporag_v2_gain must be finite"
    );
    assert!(
        report.panyaforge_vs_hipporag_v3_gain.is_finite(),
        "panyaforge_vs_hipporag_v3_gain must be finite"
    );

    let fingerprint = verify_benchmark_determinism_fingerprint(&report);
    assert_eq!(
        fingerprint.len(),
        64,
        "determinism fingerprint must be a 64-char SHA-256 hex digest, got {fingerprint}"
    );
    assert!(
        fingerprint
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "determinism fingerprint must be lowercase hex, got {fingerprint}"
    );

    let mut mutated_meta = report;
    mutated_meta.benchmark_id = "bench_volatile_override".to_string();
    mutated_meta.timestamp = "2099-01-01T00:00:00Z".to_string();
    assert_eq!(
        verify_benchmark_determinism_fingerprint(&mutated_meta),
        fingerprint,
        "determinism fingerprint must remain invariant across volatile metadata fields"
    );

    let clean_batch = [
        ("thai-mit-qa", "MIT"),
        ("typhoon-apache-corpus", "Apache-2.0"),
        ("dual-permissive-code", "MIT OR Apache-2.0"),
    ];
    let clean_report = evaluate_spdx_batch(&clean_batch);
    assert_eq!(
        clean_report["zero_taint_passed"].as_bool(),
        Some(true),
        "clean MIT+Apache batch must pass zero-taint gate: {clean_report}"
    );
    assert_eq!(clean_report["total"].as_u64(), Some(3));
    assert_eq!(clean_report["allowed_count"].as_u64(), Some(3));
    assert_eq!(clean_report["blocked_count"].as_u64(), Some(0));

    let tainted_batch = [
        ("thai-mit-qa", "MIT"),
        ("copyleft-gpl-corpus", "GPL-3.0"),
    ];
    let tainted_report = evaluate_spdx_batch(&tainted_batch);
    assert_eq!(
        tainted_report["zero_taint_passed"].as_bool(),
        Some(false),
        "batch containing GPL-3.0 must fail zero-taint gate: {tainted_report}"
    );
    assert_eq!(tainted_report["total"].as_u64(), Some(2));
    assert_eq!(tainted_report["allowed_count"].as_u64(), Some(1));
    assert_eq!(tainted_report["blocked_count"].as_u64(), Some(1));
}
