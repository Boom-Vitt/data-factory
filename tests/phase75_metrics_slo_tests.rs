//! Phase 75 integration tests: Zero-Dependency Prometheus/OpenMetrics,
//! Latency Histogram & Ring Tracker, and SLO Budget Evaluator.

use panyaforge::brain::metrics_slo::{
    escape_prometheus_label_value, evaluate_slo_budgets, render_prometheus_text,
    render_prometheus_text_scoped, resolve_metric_scope, LatencyHistogram, MetricsRegistry,
    SloPolicy, SloSeverity, DEFAULT_LATENCY_BUCKETS_MS,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

#[test]
fn test_phase75_percentiles_accuracy_on_skewed_and_uniform_distributions() {
    // 1. Uniform 1..=1000 distribution
    let uniform = LatencyHistogram::new();
    for i in 1..=1000 {
        uniform.observe(i as f64).expect("valid latency");
    }
    let u_snap = uniform.snapshot();
    assert_eq!(u_snap.count, 1000);
    assert_eq!(u_snap.min_ms, 1.0);
    assert_eq!(u_snap.max_ms, 1000.0);
    assert!((u_snap.mean_ms - 500.5).abs() < 1e-6);
    assert!((u_snap.p50_ms - 500.5).abs() < 1e-6, "p50={}", u_snap.p50_ms);
    assert!(
        (u_snap.p95_ms - 950.05).abs() < 1e-6,
        "p95={}",
        u_snap.p95_ms
    );
    assert!(
        (u_snap.p99_ms - 990.01).abs() < 1e-6,
        "p99={}",
        u_snap.p99_ms
    );

    // 2. Heavily right-skewed distribution: 900 fast (5ms), 80 medium (40ms), 15 slow (400ms), 5 spike (2500ms)
    let skewed = LatencyHistogram::new();
    for _ in 0..900 {
        skewed.observe(5.0).expect("valid");
    }
    for _ in 0..80 {
        skewed.observe(40.0).expect("valid");
    }
    for _ in 0..15 {
        skewed.observe(400.0).expect("valid");
    }
    for _ in 0..5 {
        skewed.observe(2500.0).expect("valid");
    }
    let s_snap = skewed.snapshot();
    assert_eq!(s_snap.count, 1000);
    assert_eq!(s_snap.min_ms, 5.0);
    assert_eq!(s_snap.max_ms, 2500.0);
    // p50 sits squarely inside the 900 fast samples (5ms)
    assert!((s_snap.p50_ms - 5.0).abs() < 1e-6, "p50={}", s_snap.p50_ms);
    // p95 (index ~949) sits squarely inside the medium tier (40ms)
    assert!((s_snap.p95_ms - 40.0).abs() < 1e-6, "p95={}", s_snap.p95_ms);
    // p99 (index ~989) sits squarely inside the slow tier (400ms)
    assert!(
        (s_snap.p99_ms - 400.0).abs() < 1e-6,
        "p99={}",
        s_snap.p99_ms
    );
    assert!(s_snap.min_ms <= s_snap.p50_ms);
    assert!(s_snap.p50_ms <= s_snap.p95_ms);
    assert!(s_snap.p95_ms <= s_snap.p99_ms);
    assert!(s_snap.p99_ms <= s_snap.max_ms);

    // Check exact cumulative bucket boundaries for DEFAULT_LATENCY_BUCKETS_MS
    // [1, 5, 10, 25, 50, 100, 250, 500, 1000, 5000, +Inf]
    assert_eq!(s_snap.buckets.len(), DEFAULT_LATENCY_BUCKETS_MS.len() + 1);
    let expected_cumulative: [u64; 11] = [0, 900, 900, 900, 980, 980, 980, 995, 995, 1000, 1000];
    for (bucket, &expected) in s_snap.buckets.iter().zip(expected_cumulative.iter()) {
        assert_eq!(bucket.cumulative_count, expected);
    }
}

#[test]
fn test_phase75_guards_against_nan_inf_negative_and_invalid_inputs() {
    let hist = LatencyHistogram::new();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0001, -42.0] {
        assert!(
            hist.observe(bad).is_err(),
            "expected observe({bad:?}) to fail"
        );
    }
    assert_eq!(hist.snapshot().count, 0);

    // Custom histogram validation
    assert!(LatencyHistogram::with_config(vec![], 16).is_err());
    assert!(LatencyHistogram::with_config(vec![0.0, 10.0], 16).is_err());
    assert!(LatencyHistogram::with_config(vec![-5.0, 10.0], 16).is_err());
    assert!(LatencyHistogram::with_config(vec![10.0, 10.0], 16).is_err());
    assert!(LatencyHistogram::with_config(vec![20.0, 10.0], 16).is_err());
    assert!(LatencyHistogram::with_config(vec![f64::NAN], 16).is_err());
    assert!(LatencyHistogram::with_config(vec![10.0], 0).is_err());

    let reg = MetricsRegistry::new();
    assert!(reg.record_latency("", 5.0).is_err());
    assert!(reg.record_latency("   ", 5.0).is_err());
    assert!(reg.record_latency("/api/recall", f64::NAN).is_err());
    assert!(reg.record_latency("/api/recall", f64::INFINITY).is_err());
    assert!(reg.record_latency("/api/recall", -1.0).is_err());
    assert!(reg.record_firewall_block("   ").is_err());
    assert!(reg.set_stale_memory_ratio(f64::NAN).is_err());
    assert!(reg.set_stale_memory_ratio(f64::INFINITY).is_err());
    assert!(reg.set_stale_memory_ratio(-0.01).is_err());
    assert!(reg.set_stale_memory_ratio(1.5).is_err());
    assert!(reg.set_memory_staleness_counts(25, 20).is_err());

    // Custom metric/label validation
    let mut bad_labels = BTreeMap::new();
    bad_labels.insert("__reserved".to_string(), "x".to_string());
    assert!(reg
        .record_custom_counter("valid_counter", "help", bad_labels, 1)
        .is_err());
    assert!(reg
        .set_custom_gauge("valid_gauge", "help", BTreeMap::new(), f64::NAN)
        .is_err());
    assert!(reg
        .record_custom_counter("123_invalid_start", "help", BTreeMap::new(), 1)
        .is_err());

    // Invalid SLO policy validation
    let bad_policy = SloPolicy {
        max_p95_latency_ms: -10.0,
        ..SloPolicy::default()
    };
    assert!(evaluate_slo_budgets(&reg, &bad_policy).is_err());
    let nan_policy = SloPolicy {
        min_kv_cache_hit_ratio: f64::NAN,
        ..SloPolicy::default()
    };
    assert!(evaluate_slo_budgets(&reg, &nan_policy).is_err());
}

#[test]
fn test_phase75_multithreaded_concurrent_recording_no_lost_counts() {
    let reg = Arc::new(MetricsRegistry::new());
    let threads = 8usize;
    let per_thread = 250usize;
    let expected_total = (threads * per_thread) as u64;

    let mut handles = Vec::with_capacity(threads);
    for t in 0..threads {
        let r = Arc::clone(&reg);
        handles.push(thread::spawn(move || {
            let route = if t % 2 == 0 {
                "brain_recall"
            } else {
                "brain_remember"
            };
            r.inc_active_agents();
            for i in 0..per_thread {
                let ms = ((i % 50) + 1) as f64;
                let ok = i % 25 != 0; // 10 errors per thread = 80 total errors
                r.record_operation(route, ms, ok, None, None)
                    .expect("concurrent operation record");
                if i % 4 == 0 {
                    r.record_kv_cache_misses(1);
                } else {
                    r.record_kv_cache_hits(1);
                }
                if i % 50 == 0 {
                    r.record_firewall_block("prompt_injection")
                        .expect("firewall block");
                }
            }
            r.record_contradictions(1);
        }));
    }

    for h in handles {
        h.join().expect("worker thread completed cleanly");
    }

    let snap = reg.snapshot();
    assert_eq!(snap.overall_latency.count, expected_total);
    assert_eq!(snap.requests_total, expected_total);
    assert_eq!(snap.errors_total, (threads * 10) as u64);
    assert_eq!(snap.active_agents, threads as u64);
    assert_eq!(snap.contradiction_count, threads as u64);
    assert_eq!(snap.firewall_blocks_total, (threads * 5) as u64);
    assert_eq!(
        snap.kv_cache_hits + snap.kv_cache_misses,
        expected_total,
        "KV-cache hits + misses must equal exact total events"
    );
    assert_eq!(
        snap.route_requests.get("brain_recall").copied(),
        Some((threads / 2 * per_thread) as u64)
    );
    assert_eq!(
        snap.route_requests.get("brain_remember").copied(),
        Some((threads / 2 * per_thread) as u64)
    );

    // Every histogram's +Inf bucket must equal its count
    for route_entry in &snap.route_latencies {
        let inf_bucket = route_entry
            .snapshot
            .buckets
            .last()
            .expect("+Inf bucket exists");
        assert_eq!(inf_bucket.le, None);
        assert_eq!(inf_bucket.cumulative_count, route_entry.snapshot.count);
    }
}

#[test]
fn test_phase75_slo_healthy_vs_breaching_burn_rate_and_bilingual_alerts() {
    let policy = SloPolicy {
        max_p95_latency_ms: 100.0,
        min_kv_cache_hit_ratio: 0.75,
        max_stale_memory_ratio: 0.10,
        max_error_rate: 0.01,
        max_p99_latency_ms: Some(250.0),
        max_contradictions: Some(2),
        max_firewall_blocks: Some(10),
        ..SloPolicy::default()
    };

    // 1. Healthy registry
    let healthy = MetricsRegistry::new();
    for _ in 0..100 {
        healthy
            .record_operation("/mcp/recall", 20.0, true, None, None)
            .expect("ok");
    }
    healthy.record_kv_cache_hits(90);
    healthy.record_kv_cache_misses(10); // 90% hit ratio (burn = 0.10 / 0.25 = 0.40)
    healthy
        .set_memory_staleness_counts(5, 100)
        .expect("5% stale"); // burn = 0.50
    healthy.set_contradiction_count(1); // burn = 0.50
    healthy.set_active_agents(3);
    healthy.set_suspended_tasks(2);

    let ok_report = evaluate_slo_budgets(&healthy, &policy).expect("healthy eval");
    assert!(ok_report.overall_healthy);
    assert!(ok_report.alerts.is_empty());
    assert_eq!(ok_report.evaluated_checks, 7);
    assert_eq!(ok_report.passed_checks, 7);
    assert!((ok_report.burn_rate - 0.5).abs() < 1e-6);
    assert!(ok_report.summary_en.contains("7/7"));
    assert!(ok_report.summary_th.contains("7/7"));

    // 2. Breaching registry (Warning + Critical alerts across multiple SLOs)
    let degraded = MetricsRegistry::new();
    for i in 0..100 {
        // 90 samples at 50ms, 10 samples at 300ms -> p95 = 300ms (burn = 3.0x Critical), p99 = 300ms (burn = 1.2x Warning)
        let ms = if i < 90 { 50.0 } else { 300.0 };
        let succeeded = i >= 5; // 5% error rate vs 1% budget -> burn = 5.0x Critical
        degraded
            .record_operation("/mcp/recall", ms, succeeded, None, None)
            .expect("ok");
    }
    degraded.record_kv_cache_hits(60);
    degraded.record_kv_cache_misses(40); // 60% hit ratio -> miss 0.40 / 0.25 = 1.60x Warning
    degraded
        .set_memory_staleness_counts(25, 100)
        .expect("25% stale"); // 2.5x Critical
    degraded.set_contradiction_count(3); // 1.5x Warning

    let bad_report = evaluate_slo_budgets(&degraded, &policy).expect("degraded eval");
    assert!(!bad_report.overall_healthy);
    assert_eq!(bad_report.alerts.len(), 6);
    // Max burn rate comes from error_rate (5% / 1% = 5.0x)
    assert!((bad_report.burn_rate - 5.0).abs() < 1e-6);

    // Deterministic ordering: Critical alerts first (alphabetical), then Warning alerts (alphabetical)
    let alert_keys: Vec<(&str, SloSeverity)> = bad_report
        .alerts
        .iter()
        .map(|a| (a.metric.as_str(), a.severity))
        .collect();
    assert_eq!(
        alert_keys,
        vec![
            ("error_rate", SloSeverity::Critical),
            ("p95_latency_ms", SloSeverity::Critical),
            ("stale_memory_ratio", SloSeverity::Critical),
            ("contradiction_count", SloSeverity::Warning),
            ("kv_cache_hit_ratio", SloSeverity::Warning),
            ("p99_latency_ms", SloSeverity::Warning),
        ]
    );

    // Every alert and report must carry non-empty bilingual EN + TH diagnostics
    assert!(bad_report.summary_en.contains("SLO degraded"));
    assert!(bad_report.summary_th.contains("สถานะ SLO ผิดปกติ"));
    for alert in &bad_report.alerts {
        assert!(!alert.message_en.is_empty());
        assert!(!alert.message_th.is_empty());
        assert!(alert.burn_rate > 1.0);
    }
}

#[test]
fn test_phase75_prometheus_text_format_label_escaping_and_secret_redaction() {
    let reg = MetricsRegistry::new();

    let openai_key = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
    let db_url = concat!("postgres", "://admin:SuperSecret99@db.internal:5432/panya");
    let hostile_route = format!(
        "/api/recall?key={openai_key}\"\npanyaforge_injected_counter 9999\r\nfake=\"1\\slash"
    );
    reg.record_operation(&hostile_route, 12.5, true, None, None)
        .expect("record hostile route");
    reg.record_duration("/api/health", Duration::from_millis(2))
        .expect("record duration");
    reg.record_firewall_block(&format!("blocked_dsn {db_url}\ninjected_metric 42"))
        .expect("firewall block");
    reg.record_kv_cache_hits(8);
    reg.record_kv_cache_misses(2);
    reg.set_active_agents(4);
    reg.set_suspended_tasks(1);
    reg.set_contradiction_count(2);
    reg.set_memory_staleness_counts(1, 50).expect("staleness");

    let text = render_prometheus_text(&reg);

    // Must terminate with OpenMetrics EOF marker
    assert!(text.ends_with("# EOF\n"));

    // No raw secrets anywhere in exported Prometheus text
    assert!(
        !text.contains(openai_key),
        "OpenAI key leaked into Prometheus output"
    );
    assert!(
        !text.contains("SuperSecret99"),
        "DB password leaked into Prometheus output"
    );
    assert!(text.contains("[REDACTED]"));

    // No injected fake metric lines (newline/CRLF smuggling blocked)
    for line in text.lines() {
        assert!(
            !line.starts_with("panyaforge_injected_counter"),
            "newline injection produced fake metric line: {line}"
        );
        assert!(
            !line.starts_with("injected_metric"),
            "newline injection produced fake metric line: {line}"
        );
        assert!(
            !line.contains('\r'),
            "Prometheus output must not contain raw CR characters"
        );
    }

    // Verify escaped sequences inside label value
    let escaped = escape_prometheus_label_value("a\"b\nc\r\nd\\e\0\u{2028}f");
    assert_eq!(escaped, "a\\\"b\\nc\\nd\\\\ef");

    // Verify required HELP, TYPE, monotonic _bucket, _sum, _count lines
    assert!(text.contains("# HELP panyaforge_request_latency_ms "));
    assert!(text.contains("# TYPE panyaforge_request_latency_ms histogram"));
    assert!(text.contains("panyaforge_request_latency_ms_bucket{route=\"/api/health\",le=\"5\"} 1"));
    assert!(
        text.contains("panyaforge_request_latency_ms_bucket{route=\"/api/health\",le=\"+Inf\"} 1")
    );
    assert!(text.contains("panyaforge_request_latency_ms_sum{route=\"/api/health\"} 2"));
    assert!(text.contains("panyaforge_request_latency_ms_count{route=\"/api/health\"} 1"));
    assert!(text.contains("# TYPE panyaforge_kv_cache_hit_ratio gauge"));
    assert!(text.contains("panyaforge_kv_cache_hit_ratio 0.8"));
    assert!(text.contains("# TYPE panyaforge_active_agents gauge"));
    assert!(text.contains("panyaforge_active_agents 4"));
    assert!(text.contains("# TYPE panyaforge_suspended_tasks gauge"));
    assert!(text.contains("panyaforge_suspended_tasks 1"));
    assert!(text.contains("# TYPE panyaforge_contradictions gauge"));
    assert!(text.contains("panyaforge_contradictions 2"));
    assert!(text.contains("# TYPE panyaforge_firewall_blocks_total counter"));
    assert!(text.contains("panyaforge_firewall_blocks_total 1"));

    // Verify strict alphabetical ordering of # TYPE declarations (metric families sorted deterministically)
    let family_names: Vec<&str> = text
        .lines()
        .filter_map(|line| line.strip_prefix("# TYPE "))
        .filter_map(|rest| rest.split_whitespace().next())
        .collect();
    let mut sorted_names = family_names.clone();
    sorted_names.sort();
    assert_eq!(
        family_names, sorted_names,
        "Prometheus metric families must be sorted deterministically"
    );
}

#[test]
fn test_phase75_deterministic_prometheus_output_across_insertion_orders() {
    let reg_a = MetricsRegistry::new();
    let reg_b = MetricsRegistry::new();

    // Insert identical data in completely opposite orders
    for (route, ms) in [
        ("z_route", 120.0),
        ("a_route", 8.0),
        ("m_route", 45.0),
        ("a_route", 12.0),
    ] {
        reg_a.record_operation(route, ms, true, None, None).unwrap();
    }
    for (route, ms) in [
        ("m_route", 45.0),
        ("a_route", 12.0),
        ("z_route", 120.0),
        ("a_route", 8.0),
    ] {
        reg_b.record_operation(route, ms, true, None, None).unwrap();
    }

    reg_a.record_firewall_block("xss").unwrap();
    reg_a.record_firewall_block("alpha").unwrap();
    reg_b.record_firewall_block("alpha").unwrap();
    reg_b.record_firewall_block("xss").unwrap();

    let mut labels_a = BTreeMap::new();
    labels_a.insert("z_lbl".to_string(), "1".to_string());
    labels_a.insert("a_lbl".to_string(), "2".to_string());
    reg_a
        .record_custom_counter("z_custom_total", "custom help", labels_a.clone(), 3)
        .unwrap();
    reg_b
        .record_custom_counter("z_custom_total", "custom help", labels_a, 3)
        .unwrap();

    let out_a = render_prometheus_text(&reg_a);
    let out_b = render_prometheus_text(&reg_b);
    assert_eq!(
        out_a, out_b,
        "Prometheus exposition output must be bit-identical regardless of insertion order"
    );
}

#[test]
fn test_phase75_fail_closed_scope_tagging_and_scoped_export() {
    let reg = MetricsRegistry::new();
    let alpha_scopes = vec!["tenant-alpha".to_string()];
    let beta_scopes = vec!["tenant-beta".to_string()];

    // Recording within allowed scope succeeds (case-insensitively canonicalized)
    reg.record_latency_scoped("/mcp/recall", 15.0, Some("TENANT-ALPHA"), Some(&alpha_scopes))
        .expect("allowed scope accepted");
    reg.record_latency_scoped("/mcp/recall", 35.0, Some("tenant-beta"), Some(&beta_scopes))
        .expect("allowed scope accepted");
    // Unscoped admin metric
    reg.record_latency("/admin/heal", 80.0)
        .expect("admin unscoped");
    reg.set_active_agents(9);

    // Cross-tenant or invalid scopes fail closed
    assert!(reg
        .record_latency_scoped("/mcp/recall", 10.0, Some("tenant-beta"), Some(&alpha_scopes))
        .is_err());
    assert!(reg
        .record_latency_scoped("/mcp/recall", 10.0, None, Some(&[]))
        .is_err());
    assert!(resolve_metric_scope(Some("../escape"), None).is_err());
    assert!(resolve_metric_scope(Some("tenant-*"), None).is_err());

    // Scoped render for tenant-alpha must ONLY contain tenant-alpha series
    let scoped_out =
        render_prometheus_text_scoped(&reg, Some(&alpha_scopes)).expect("scoped render");
    assert!(scoped_out.contains("scope=\"tenant-alpha\""));
    assert!(
        !scoped_out.contains("tenant-beta"),
        "must never leak another tenant's metrics"
    );
    assert!(
        !scoped_out.contains("/admin/heal"),
        "must never leak unscoped admin routes"
    );
    assert!(
        !scoped_out.contains("panyaforge_active_agents"),
        "must never leak global admin gauges to scoped guests"
    );

    // Empty allowlist fails closed on scoped render too
    assert!(render_prometheus_text_scoped(&reg, Some(&[])).is_err());
}
