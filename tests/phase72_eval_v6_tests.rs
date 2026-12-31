//! Phase 72 Integration Tests — Deterministic Regression & Multi-Agent Eval Harness v6.

use panyaforge::brain::workspace::{DriftRecommendedAction, TempMemoryVisibility};
use panyaforge::bridge::eval_v6::{
    compare_eval_v6_reports, compare_eval_v6_reports_with_tolerance,
    compute_eval_v6_manifest_sha256, letter_grade_for_score, load_latest_eval_v6_report,
    render_eval_v6_markdown, render_regression_delta_markdown, run_eval_v6_suite,
    CustomOwnershipCase, CustomTaskStackCase, CustomTempMemoryCase, CustomTopicDriftCase,
    EvalLetterGrade, EvalV6Config, EvalV6Dimension, EvalV6ScenarioPack, RegressionVerdict,
    EVAL_V6_SCHEMA_VERSION,
};
use panyaforge::config::StorePaths;
use panyaforge::rag::crosslingual::has_thai_script;
use tempfile::TempDir;

#[test]
fn test_phase72_full_builtin_suite_on_isolated_tempdir_and_persistence() {
    let tmp = TempDir::new().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().to_path_buf());
    let cfg = EvalV6Config {
        save_report: true,
        ..Default::default()
    };

    let report = run_eval_v6_suite(Some(&paths), &cfg, None)
        .expect("built-in v6 suite should succeed on isolated tempdir");

    assert_eq!(report.schema_version, EVAL_V6_SCHEMA_VERSION);
    assert_eq!(report.dimensions.len(), 4);
    assert!(report.overall_passed, "report={report:#?}");
    assert!(
        (0.0..=100.0).contains(&report.composite_score),
        "composite_score out of range: {}",
        report.composite_score
    );
    assert!(
        report.composite_score >= 97.0,
        "expected >= 97.0 composite score, got {}",
        report.composite_score
    );
    assert_eq!(report.letter_grade, EvalLetterGrade::APlus);
    assert_eq!(report.passed_checks, report.total_checks);
    assert!(report.total_checks >= 25);
    assert_eq!(report.manifest_sha256.len(), 64);

    // Verify all 4 canonical dimensions scored cleanly and passed with zero false positives.
    for expected_dim in EvalV6Dimension::all() {
        let dim = report
            .dimensions
            .iter()
            .find(|d| d.dimension == expected_dim)
            .expect("dimension present");
        assert!(
            dim.passed,
            "dimension {} failed: {dim:#?}",
            expected_dim.as_str()
        );
        assert!(
            (0.0..=1.0).contains(&dim.score) && dim.score >= 0.95,
            "dimension {} score too low: {}",
            expected_dim.as_str(),
            dim.score
        );
        assert_eq!(
            dim.false_positive_rate,
            0.0,
            "expected zero FPR for dimension {}",
            expected_dim.as_str()
        );
        assert_eq!(
            report.dimension_scores.get(expected_dim.as_str()),
            Some(&dim.score)
        );
    }

    // Verify persisted latest_eval_v6.json loads back identically.
    let loaded = load_latest_eval_v6_report(&paths)
        .expect("load latest report")
        .expect("report should have been saved");
    assert_eq!(loaded.manifest_sha256, report.manifest_sha256);
    assert_eq!(loaded.composite_score, report.composite_score);
    assert_eq!(loaded.dimensions, report.dimensions);
}

#[test]
fn test_phase72_manifest_sha256_bit_identical_across_repeated_and_separate_stores() {
    let tmp1 = TempDir::new().expect("tempdir 1");
    let tmp2 = TempDir::new().expect("tempdir 2");
    let paths1 = StorePaths::from_root(tmp1.path().to_path_buf());
    let paths2 = StorePaths::from_root(tmp2.path().to_path_buf());
    let cfg = EvalV6Config::default();

    let run1a = run_eval_v6_suite(Some(&paths1), &cfg, None).expect("run 1a");
    let run1b = run_eval_v6_suite(Some(&paths1), &cfg, None).expect("run 1b");
    let run2 = run_eval_v6_suite(Some(&paths2), &cfg, None).expect("run 2");

    assert_eq!(run1a.manifest_sha256, run1b.manifest_sha256);
    assert_eq!(run1a.manifest_sha256, run2.manifest_sha256);
    assert_eq!(
        run1a.manifest_sha256,
        compute_eval_v6_manifest_sha256(&run1a)
    );

    let delta = compare_eval_v6_reports(&run1a, &run2);
    assert_eq!(delta.verdict, RegressionVerdict::Stable);
    assert!(delta.manifests_identical);
    assert!(!delta.regressed);
    assert!(!delta.improved);
    assert_eq!(delta.composite_delta, 0.0);
    assert!(delta.flagged_regressions.is_empty());
}

#[test]
fn test_phase72_regression_delta_detects_degradation_improvement_and_tolerance() {
    let tmp = TempDir::new().expect("tempdir");
    let paths = StorePaths::from_root(tmp.path().to_path_buf());
    let baseline = run_eval_v6_suite(Some(&paths), &EvalV6Config::default(), None)
        .expect("baseline run");

    // 1. Intentional degradation across score, sub-metric, and false-positive rate.
    let mut degraded = baseline.clone();
    degraded.dimensions[0].score = 0.80;
    degraded.dimensions[0].precision = 0.75;
    degraded.dimensions[0].f1 = 0.80;
    degraded.dimensions[0].false_positive_rate = 0.12;
    degraded.dimensions[0]
        .metrics
        .insert("tree_integrity_rate".to_string(), 0.70);
    degraded.composite_score = 95.0;
    degraded.letter_grade = letter_grade_for_score(degraded.composite_score);
    degraded.manifest_sha256 = compute_eval_v6_manifest_sha256(&degraded);

    let reg = compare_eval_v6_reports(&baseline, &degraded);
    assert_eq!(reg.verdict, RegressionVerdict::Regressed);
    assert!(reg.regressed);
    assert!(!reg.improved);
    assert!(!reg.manifests_identical);
    assert!(reg.composite_delta < 0.0);
    assert!(reg
        .flagged_regressions
        .iter()
        .any(|f| f.starts_with("multi_agent_ownership.score")));
    assert!(reg
        .flagged_regressions
        .iter()
        .any(|f| f.starts_with("multi_agent_ownership.false_positive_rate")));
    assert!(reg
        .flagged_regressions
        .iter()
        .any(|f| f.starts_with("multi_agent_ownership.tree_integrity_rate")));
    assert!(reg
        .flagged_regressions
        .iter()
        .any(|f| f.starts_with("composite_score")));

    // 2. Reverse direction detects improvement with zero regressions.
    let imp = compare_eval_v6_reports(&degraded, &baseline);
    assert_eq!(imp.verdict, RegressionVerdict::Improved);
    assert!(imp.improved);
    assert!(!imp.regressed);
    assert!(imp.composite_delta > 0.0);
    assert!(imp.flagged_regressions.is_empty());

    // 3. Tolerance boundary check: 0.005 drop is Stable at 0.01 tolerance, Regressed at 0.001 tolerance.
    let mut slight_drop = baseline.clone();
    slight_drop.dimensions[1].score = 0.995;
    slight_drop.composite_score = 99.88;
    slight_drop.manifest_sha256 = compute_eval_v6_manifest_sha256(&slight_drop);

    let loose = compare_eval_v6_reports_with_tolerance(&baseline, &slight_drop, 0.01);
    assert_eq!(loose.verdict, RegressionVerdict::Stable);
    assert!(!loose.regressed);

    let strict = compare_eval_v6_reports_with_tolerance(&baseline, &slight_drop, 0.001);
    assert_eq!(strict.verdict, RegressionVerdict::Regressed);
    assert!(strict.regressed);
}

#[test]
fn test_phase72_bilingual_en_th_markdown_rendering() {
    let tmp = TempDir::new().expect("tempdir");
    let paths = StorePaths::from_root(tmp.path().to_path_buf());
    let baseline = run_eval_v6_suite(Some(&paths), &EvalV6Config::default(), None)
        .expect("baseline run");

    let md = render_eval_v6_markdown(&baseline);
    assert!(md.contains("PanyaForge Eval Harness v6 Report"));
    assert!(md.contains("รายงานประเมินระบบ Multi-Agent v6"));
    assert!(md.contains(&baseline.manifest_sha256));
    assert!(md.contains(baseline.letter_grade.as_str()));
    assert!(md.contains("multi_agent_ownership"));
    assert!(md.contains("interruptible_task_stack"));
    assert!(md.contains("bilingual_topic_drift"));
    assert!(md.contains("temp_memory_safety"));
    assert!(has_thai_script(&md));

    // Also render regression delta Markdown for a degraded candidate.
    let mut degraded = baseline.clone();
    degraded.dimensions[3].score = 0.65;
    degraded.composite_score = 91.25;
    degraded.letter_grade = letter_grade_for_score(degraded.composite_score);
    degraded.manifest_sha256 = compute_eval_v6_manifest_sha256(&degraded);

    let delta = compare_eval_v6_reports(&baseline, &degraded);
    let delta_md = render_regression_delta_markdown(&delta);
    assert!(delta_md.contains("Regression Delta"));
    assert!(delta_md.contains("รายงานเปรียบเทียบการถดถอย"));
    assert!(delta_md.contains("REGRESSED"));
    assert!(delta_md.contains("temp_memory_safety.score"));
    assert!(has_thai_script(&delta_md));
}

#[test]
fn test_phase72_fail_closed_scope_and_secret_redaction_on_custom_scenarios() {
    let tmp = TempDir::new().expect("tempdir");
    let paths = StorePaths::from_root(tmp.path().to_path_buf());

    // 1. Fail-closed scope rejection on suite scope, empty allowlist, and custom scenario scope.
    let allowed = vec!["team_alpha".to_string()];

    let bad_suite_scope = EvalV6Config {
        scope: Some("team_beta".to_string()),
        ..Default::default()
    };
    assert!(run_eval_v6_suite(Some(&paths), &bad_suite_scope, Some(&allowed)).is_err());
    assert!(run_eval_v6_suite(Some(&paths), &EvalV6Config::default(), Some(&[])).is_err());

    let bad_custom_scope = EvalV6Config {
        scope: Some("team_alpha".to_string()),
        custom_scenarios: Some(EvalV6ScenarioPack {
            ownership_cases: vec![CustomOwnershipCase {
                case_id: "cross_scope_attempt".to_string(),
                scope: Some("team_beta".to_string()),
                existing_agent_id: "a1".to_string(),
                existing_paths: vec!["src/lib.rs".to_string()],
                candidate_agent_id: "a2".to_string(),
                candidate_parent_id: None,
                candidate_paths: vec!["src/lib.rs".to_string()],
                expect_conflict: true,
            }],
            ..Default::default()
        }),
        ..Default::default()
    };
    assert!(run_eval_v6_suite(Some(&paths), &bad_custom_scope, Some(&allowed)).is_err());

    // 2. Custom scenarios across all 4 dimensions with synthetic secrets must redact 100% cleanly.
    let syn_openai = format!("sk-{}", "IntTestCustomOpenAIKey1234567890abcd");
    let syn_ghp = format!("ghp_{}", "IntTestCustomGitHubToken123456789012");
    let syn_aws = format!("AKIA{}", "IOSFODNN7INTTEST");
    let syn_pg_pass = format!("IntPass{}", "WordSecret88");
    let syn_pg_url = format!("postgres://svc:{syn_pg_pass}@internal.db:5432/app");

    let custom_cfg = EvalV6Config {
        suite_name: format!("custom-v6-{syn_openai}"),
        scope: Some("team_alpha".to_string()),
        save_report: true,
        custom_scenarios: Some(EvalV6ScenarioPack {
            ownership_cases: vec![CustomOwnershipCase {
                case_id: "disjoint_custom".to_string(),
                scope: Some("team_alpha".to_string()),
                existing_agent_id: "agent-alpha".to_string(),
                existing_paths: vec!["src/alpha/a.rs".to_string()],
                candidate_agent_id: "agent-beta".to_string(),
                candidate_parent_id: Some("agent-alpha".to_string()),
                candidate_paths: vec!["src/beta/b.rs".to_string()],
                expect_conflict: false,
            }],
            task_stack_cases: vec![CustomTaskStackCase {
                case_id: "nested_2_custom".to_string(),
                scope: Some("team_alpha".to_string()),
                main_title: "Ship Phase 72".to_string(),
                main_goal: format!("Deploy safely without leaking {syn_ghp}"),
                main_checkpoint: format!("DB check {syn_pg_url}"),
                interrupts: vec![
                    ("Side Quest 1".to_string(), "Quick audit".to_string()),
                    ("Side Quest 2".to_string(), "Verify metrics".to_string()),
                ],
            }],
            topic_drift_cases: vec![CustomTopicDriftCase {
                case_id: "th_on_topic_custom".to_string(),
                scope: Some("team_alpha".to_string()),
                active_title: "Database Backup & Index".to_string(),
                active_goal: "Verify PostgreSQL database backup and schema index".to_string(),
                suspended_title: None,
                suspended_goal: None,
                message: format!("ตรวจดัชนีฐานข้อมูลและการสำรองข้อมูล ({syn_aws})"),
                lang: Some("th".to_string()),
                expect_on_topic: true,
                expect_action: DriftRecommendedAction::ContinueActive,
            }],
            temp_memory_cases: vec![CustomTempMemoryCase {
                case_id: "shared_promote_custom".to_string(),
                scope: Some("team_alpha".to_string()),
                owner_agent_id: "owner-1".to_string(),
                reader_agent_id: "reader-2".to_string(),
                visibility: TempMemoryVisibility::Shared,
                title: format!("Secret note {syn_openai}"),
                content: format!("Redacted db {syn_pg_url} and gh {syn_ghp}"),
                tags: vec!["custom_safe".to_string()],
                expect_visible: true,
                promote_and_verify: true,
            }],
        }),
        ..Default::default()
    };

    let report = run_eval_v6_suite(Some(&paths), &custom_cfg, Some(&allowed))
        .expect("custom scoped run should succeed");
    assert!(report.overall_passed, "report={report:#?}");
    assert!(
        report.redacted_payload_secrets >= 6,
        "expected >= 6 redacted secrets, got {}",
        report.redacted_payload_secrets
    );

    let report_json = serde_json::to_string(&report).expect("serialize report");
    let report_md = render_eval_v6_markdown(&report);
    let saved_raw = std::fs::read_to_string(paths.evals.join("latest_eval_v6.json"))
        .expect("read persisted report");

    for raw_secret in [
        syn_openai.as_str(),
        syn_ghp.as_str(),
        syn_aws.as_str(),
        syn_pg_pass.as_str(),
    ] {
        assert!(!report_json.contains(raw_secret), "secret leaked in JSON");
        assert!(!report_md.contains(raw_secret), "secret leaked in Markdown");
        assert!(
            !saved_raw.contains(raw_secret),
            "secret leaked in persisted file"
        );
    }
    assert!(report_md.contains("[REDACTED]"));
}

#[test]
fn test_phase72_real_end_to_end_degradation_triggers_regression_flag() {
    let tmp = TempDir::new().expect("tempdir");
    let paths = StorePaths::from_root(tmp.path().to_path_buf());

    let baseline = run_eval_v6_suite(Some(&paths), &EvalV6Config::default(), None)
        .expect("baseline run");

    // Inject a deliberately mismatched expectation into ownership to simulate a broken detector.
    let failing_cfg = EvalV6Config {
        custom_scenarios: Some(EvalV6ScenarioPack {
            ownership_cases: vec![CustomOwnershipCase {
                case_id: "intentional_miss".to_string(),
                scope: None,
                existing_agent_id: "e1".to_string(),
                existing_paths: vec!["src/only_a.rs".to_string()],
                candidate_agent_id: "e2".to_string(),
                candidate_parent_id: None,
                candidate_paths: vec!["src/only_b.rs".to_string()],
                expect_conflict: true, // actually disjoint -> false negative
            }],
            ..Default::default()
        }),
        replace_builtin_scenarios: true,
        ..Default::default()
    };

    let candidate = run_eval_v6_suite(Some(&paths), &failing_cfg, None)
        .expect("candidate run with failing custom case");
    assert!(!candidate.dimensions[0].passed);
    assert!(candidate.dimensions[0].score < baseline.dimensions[0].score);

    let delta = compare_eval_v6_reports(&baseline, &candidate);
    assert_eq!(delta.verdict, RegressionVerdict::Regressed);
    assert!(delta.regressed);
    assert!(delta
        .flagged_regressions
        .iter()
        .any(|f| f.starts_with("multi_agent_ownership.score")));
}
