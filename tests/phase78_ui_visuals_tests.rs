//! Phase 78 Integration Tests: 100% Pure Rust Zero-JS Inline `<svg>` Visualizers.

use panyaforge::ui_visuals::{
    is_safe_zero_js_svg, render_goal_dag_svg, render_merkle_sync_svg, render_slo_histogram_svg,
    render_swarm_topology_svg, AgentVisualNode, AgentVisualState, GoalVisualEdge, GoalVisualNode,
    GoalVisualStatus, LatencyBucketVisual, LeaseVisualLink, MerkleLeafState, MerkleVisualLeaf,
    MerkleVisualSummary, VisualLang,
};
use regex::Regex;

fn assert_strict_zero_js_and_well_formed(svg: &str) {
    let trimmed = svg.trim();
    assert!(
        trimmed.starts_with("<svg "),
        "SVG must start with `<svg `: {}",
        &trimmed[..trimmed.len().min(80)]
    );
    assert!(trimmed.ends_with("</svg>"), "SVG must end with `</svg>`");
    assert_eq!(
        trimmed.matches("<svg ").count(),
        1,
        "SVG must have exactly one root <svg> open tag"
    );
    assert_eq!(
        trimmed.matches("</svg>").count(),
        1,
        "SVG must have exactly one </svg> close tag"
    );
    assert_eq!(
        trimmed.matches("<defs>").count(),
        trimmed.matches("</defs>").count(),
        "SVG <defs> tags must be balanced"
    );
    assert_eq!(
        trimmed.matches("<g ").count() + trimmed.matches("<g>").count(),
        trimmed.matches("</g>").count(),
        "SVG <g> tags must be balanced"
    );

    assert!(is_safe_zero_js_svg(trimmed), "SVG failed zero-JS check");

    let lower = trimmed.to_ascii_lowercase();
    for forbidden in [
        "<script",
        "</script",
        "onerror=",
        "onload=",
        "onclick=",
        "onmouseover=",
        "onfocus=",
        "javascript:",
        "vbscript:",
        "data:text/html",
    ] {
        assert!(
            !lower.contains(forbidden),
            "SVG must NEVER contain `{forbidden}`"
        );
    }
}

fn parse_viewbox(svg: &str) -> (f64, f64, f64, f64) {
    let re = Regex::new(r#"viewBox="([0-9.\-]+) ([0-9.\-]+) ([0-9.\-]+) ([0-9.\-]+)""#)
        .expect("valid viewBox regex");
    let caps = re.captures(svg).expect("SVG must contain viewBox");
    (
        caps[1].parse().expect("vb x"),
        caps[2].parse().expect("vb y"),
        caps[3].parse().expect("vb w"),
        caps[4].parse().expect("vb h"),
    )
}

fn sample_goal_dag() -> (Vec<GoalVisualNode>, Vec<GoalVisualEdge>) {
    let nodes = vec![
        GoalVisualNode {
            id: "g-root".into(),
            title: "Plan Architecture".into(),
            status: GoalVisualStatus::Completed,
            owner: Some("architect".into()),
            progress_pct: Some(100),
            critical_path: true,
        },
        GoalVisualNode {
            id: "g-core".into(),
            title: "Build Pure Rust Engine".into(),
            status: GoalVisualStatus::InProgress,
            owner: Some("sa-18".into()),
            progress_pct: Some(65),
            critical_path: true,
        },
        GoalVisualNode {
            id: "g-docs".into(),
            title: "Write Bilingual Docs".into(),
            status: GoalVisualStatus::Ready,
            owner: Some("writer".into()),
            progress_pct: Some(0),
            critical_path: false,
        },
        GoalVisualNode {
            id: "g-sec".into(),
            title: "Security Audit".into(),
            status: GoalVisualStatus::Blocked,
            owner: Some("auditor".into()),
            progress_pct: Some(20),
            critical_path: false,
        },
        GoalVisualNode {
            id: "g-legacy".into(),
            title: "Legacy Bridge Check".into(),
            status: GoalVisualStatus::Failed,
            owner: None,
            progress_pct: Some(10),
            critical_path: false,
        },
        GoalVisualNode {
            id: "g-ship".into(),
            title: "Release v0.6".into(),
            status: GoalVisualStatus::Ready,
            owner: Some("release-bot".into()),
            progress_pct: None,
            critical_path: true,
        },
    ];
    let edges = vec![
        GoalVisualEdge {
            from: "g-root".into(),
            to: "g-core".into(),
            critical: true,
            label: Some("spec".into()),
        },
        GoalVisualEdge {
            from: "g-root".into(),
            to: "g-docs".into(),
            critical: false,
            label: None,
        },
        GoalVisualEdge {
            from: "g-core".into(),
            to: "g-sec".into(),
            critical: false,
            label: None,
        },
        GoalVisualEdge {
            from: "g-core".into(),
            to: "g-ship".into(),
            critical: true,
            label: Some("critical".into()),
        },
        GoalVisualEdge {
            from: "g-docs".into(),
            to: "g-ship".into(),
            critical: false,
            label: None,
        },
    ];
    (nodes, edges)
}

#[test]
fn goal_dag_renders_bilingual_with_status_pills_and_critical_path() {
    let (nodes, edges) = sample_goal_dag();

    let svg_en = render_goal_dag_svg(&nodes, &edges, VisualLang::En);
    assert_strict_zero_js_and_well_formed(&svg_en);
    for expected in [
        "GOAL EXECUTION DAG",
        "Completed",
        "In Progress",
        "Ready",
        "Blocked",
        "Failed",
        "CRITICAL",
        "pf-dag-arrow-crit",
        "Plan Architecture",
        "Release v0.6",
    ] {
        assert!(svg_en.contains(expected), "EN DAG missing `{expected}`");
    }

    let svg_th = render_goal_dag_svg(&nodes, &edges, VisualLang::Th);
    assert_strict_zero_js_and_well_formed(&svg_th);
    for expected in [
        "กราฟเป้าหมาย DAG",
        "เสร็จสิ้น",
        "กำลังทำ",
        "พร้อมทำ",
        "ติดขัด",
        "ล้มเหลว",
        "สายหลัก",
    ] {
        assert!(svg_th.contains(expected), "TH DAG missing `{expected}`");
    }

    // Empty DAG safety
    let empty_en = render_goal_dag_svg(&[], &[], VisualLang::En);
    let empty_th = render_goal_dag_svg(&[], &[], VisualLang::Th);
    assert_strict_zero_js_and_well_formed(&empty_en);
    assert_strict_zero_js_and_well_formed(&empty_th);
    assert!(empty_en.contains("No goal nodes"));
    assert!(empty_th.contains("ยังไม่มีโหนดเป้าหมาย"));
}

#[test]
fn swarm_topology_renders_hierarchy_leases_and_red_conflict_warnings() {
    let agents = vec![
        AgentVisualNode {
            agent_id: "orch-main".into(),
            parent_id: None,
            role: "orchestrator".into(),
            state: AgentVisualState::Active,
            active_task: Some("Coordinate Phase 78".into()),
        },
        AgentVisualNode {
            agent_id: "sub-alpha".into(),
            parent_id: Some("orch-main".into()),
            role: "engineer".into(),
            state: AgentVisualState::Active,
            active_task: Some("Edit src/ui_visuals.rs".into()),
        },
        AgentVisualNode {
            agent_id: "sub-beta".into(),
            parent_id: Some("orch-main".into()),
            role: "engineer".into(),
            state: AgentVisualState::Blocked,
            active_task: Some("Waiting on lock".into()),
        },
        AgentVisualNode {
            agent_id: "sub-gamma".into(),
            parent_id: Some("sub-alpha".into()),
            role: "verifier".into(),
            state: AgentVisualState::Idle,
            active_task: None,
        },
    ];
    let leases = vec![
        LeaseVisualLink {
            agent_id: "sub-alpha".into(),
            resource: "src/lib.rs".into(),
            exclusive: true,
            ttl_secs: Some(120),
        },
        LeaseVisualLink {
            agent_id: "sub-beta".into(),
            resource: "src/lib.rs".into(),
            exclusive: true,
            ttl_secs: Some(90),
        },
        LeaseVisualLink {
            agent_id: "sub-gamma".into(),
            resource: "Cargo.toml".into(),
            exclusive: false,
            ttl_secs: Some(60),
        },
    ];

    let svg_en = render_swarm_topology_svg(&agents, &leases, VisualLang::En);
    assert_strict_zero_js_and_well_formed(&svg_en);
    assert!(svg_en.contains("CONFLICT ALERT:"));
    assert!(svg_en.contains("pf-conflict-line"));
    assert!(svg_en.contains("stroke=\"#ef4444\""));
    assert!(svg_en.contains("src/lib.rs"));
    assert!(svg_en.contains("SHARED"));

    let svg_th = render_swarm_topology_svg(&agents, &leases, VisualLang::Th);
    assert_strict_zero_js_and_well_formed(&svg_th);
    assert!(svg_th.contains("แจ้งเตือนข้อขัดแย้ง:"));
    assert!(svg_th.contains("ขัดแย้ง"));
    assert!(svg_th.contains("ร่วมกัน"));

    let empty_svg = render_swarm_topology_svg(&[], &[], VisualLang::En);
    assert_strict_zero_js_and_well_formed(&empty_svg);
    assert!(empty_svg.contains("No active agents"));
}

#[test]
fn swarm_topology_handles_24_agents_without_coordinate_overflow() {
    let mut agents = vec![AgentVisualNode {
        agent_id: "root-00".into(),
        parent_id: None,
        role: "orchestrator".into(),
        state: AgentVisualState::Active,
        active_task: Some("Dispatch 23 subagents".into()),
    }];
    let mut leases = Vec::new();
    for i in 1..24 {
        let parent = if i <= 4 {
            "root-00".to_string()
        } else if i <= 14 {
            format!("agent-{:02}", ((i - 1) % 4) + 1)
        } else {
            format!("agent-{:02}", ((i - 1) % 10) + 5)
        };
        let id = format!("agent-{i:02}");
        agents.push(AgentVisualNode {
            agent_id: id.clone(),
            parent_id: Some(parent),
            role: if i % 3 == 0 { "tester" } else { "coder" }.into(),
            state: match i % 5 {
                0 => AgentVisualState::Idle,
                1 => AgentVisualState::Active,
                2 => AgentVisualState::Paused,
                3 => AgentVisualState::Blocked,
                _ => AgentVisualState::Error,
            },
            active_task: Some(format!("Module batch #{i}")),
        });
        if i % 3 == 0 {
            leases.push(LeaseVisualLink {
                agent_id: id,
                resource: format!("src/mod_{:02}.rs", i % 5),
                exclusive: true,
                ttl_secs: Some(300),
            });
        }
    }

    let svg = render_swarm_topology_svg(&agents, &leases, VisualLang::En);
    assert_strict_zero_js_and_well_formed(&svg);

    let (vx, vy, vw, vh) = parse_viewbox(&svg);
    assert_eq!(vx, 0.0);
    assert_eq!(vy, 0.0);
    assert_eq!(vw, 960.0);
    assert!(
        vh > 900.0 && vh < 3000.0,
        "24-agent height should scale cleanly: {vh}"
    );

    // Every single rect must stay strictly inside [0, vw] x [0, vh] with finite coordinates.
    let rect_re = Regex::new(
        r#"<rect[^>]*x="([0-9.\-]+)"[^>]*y="([0-9.\-]+)"[^>]*width="([0-9.\-]+)"[^>]*height="([0-9.\-]+)""#,
    )
    .expect("valid rect regex");
    let mut rect_count = 0usize;
    for caps in rect_re.captures_iter(&svg) {
        let x: f64 = caps[1].parse().expect("rect x");
        let y: f64 = caps[2].parse().expect("rect y");
        let w: f64 = caps[3].parse().expect("rect w");
        let h: f64 = caps[4].parse().expect("rect h");
        assert!(x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite());
        assert!(x >= 0.0 && x + w <= vw + 0.5, "x overflow: {x} + {w} > {vw}");
        assert!(y >= 0.0 && y + h <= vh + 0.5, "y overflow: {y} + {h} > {vh}");
        rect_count += 1;
    }
    assert!(
        rect_count >= 24,
        "expected >= 24 rendered rects, got {rect_count}"
    );
}

#[test]
fn slo_histogram_renders_bilingual_with_badges_and_nan_inf_empty_safety() {
    let buckets = vec![
        LatencyBucketVisual {
            label: "5ms".into(),
            upper_bound_ms: 5.0,
            count: 42,
        },
        LatencyBucketVisual {
            label: "15ms".into(),
            upper_bound_ms: 15.0,
            count: 118,
        },
        LatencyBucketVisual {
            label: "50ms".into(),
            upper_bound_ms: 50.0,
            count: 64,
        },
        LatencyBucketVisual {
            label: "100ms".into(),
            upper_bound_ms: 100.0,
            count: 19,
        },
        LatencyBucketVisual {
            label: "250ms".into(),
            upper_bound_ms: 250.0,
            count: 6,
        },
    ];

    let svg_en = render_slo_histogram_svg(&buckets, 12.4, 78.2, 145.0, 100.0, VisualLang::En);
    assert_strict_zero_js_and_well_formed(&svg_en);
    for expected in [
        "SLO LATENCY HISTOGRAM",
        "p50",
        "p95",
        "p99",
        "12.4ms",
        "78.2ms",
        "145ms",
        "WARN",
        "stroke-dasharray=\"6 4\"",
        "pf-slo-threshold",
    ] {
        assert!(svg_en.contains(expected), "EN SLO missing `{expected}`");
    }

    let svg_th = render_slo_histogram_svg(&buckets, 12.4, 78.2, 145.0, 100.0, VisualLang::Th);
    assert_strict_zero_js_and_well_formed(&svg_th);
    assert!(svg_th.contains("ฮิสโตแกรมความหน่วง SLO"));
    assert!(svg_th.contains("เป้า SLO"));
    assert!(svg_th.contains("เฝ้าระวัง"));

    // Empty slice safety
    let empty_svg = render_slo_histogram_svg(&[], 0.0, 0.0, 0.0, 50.0, VisualLang::En);
    assert_strict_zero_js_and_well_formed(&empty_svg);
    assert!(empty_svg.contains("No latency samples"));

    // NaN / Inf / negative / u64::MAX safety
    let hostile_buckets = vec![
        LatencyBucketVisual {
            label: "bad1".into(),
            upper_bound_ms: f64::NAN,
            count: u64::MAX / 2,
        },
        LatencyBucketVisual {
            label: "bad2".into(),
            upper_bound_ms: f64::INFINITY,
            count: u64::MAX / 2 + 10,
        },
        LatencyBucketVisual {
            label: "bad3".into(),
            upper_bound_ms: -42.0,
            count: 0,
        },
    ];
    let nan_svg = render_slo_histogram_svg(
        &hostile_buckets,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -10.0,
        VisualLang::Th,
    );
    assert_strict_zero_js_and_well_formed(&nan_svg);
    assert!(!nan_svg.contains("NaN"));
    assert!(!nan_svg.contains("Infinity"));
    assert!(!nan_svg.contains("-inf"));
    assert!(nan_svg.contains("ไม่มีข้อมูล"));
}

#[test]
fn merkle_sync_renders_bilingual_with_root_fingerprint_and_diff_colors() {
    let summary = MerkleVisualSummary {
        namespace: "project:panyaforge".into(),
        local_root_sha256: "a1b2c3d4e5f60718293a4b5c6d7e8f90112233445566778899aabbccddeeff00"
            .into(),
        remote_root_sha256: Some(
            "ffeeddccbbaa9988776655443322110099887766554433221100aabbccddeeff".into(),
        ),
        peer_label: Some("mac-studio".into()),
        leaves: vec![
            MerkleVisualLeaf {
                bucket_id: "b0".into(),
                label: "facts".into(),
                local_hash: "11112222333344445555666677778888".into(),
                remote_hash: Some("11112222333344445555666677778888".into()),
                state: MerkleLeafState::Synced,
                item_count: 120,
            },
            MerkleVisualLeaf {
                bucket_id: "b1".into(),
                label: "decisions".into(),
                local_hash: "aaaa1111bbbb2222cccc3333dddd4444".into(),
                remote_hash: Some("99998888777766665555444433332222".into()),
                state: MerkleLeafState::Diverged,
                item_count: 18,
            },
            MerkleVisualLeaf {
                bucket_id: "b2".into(),
                label: "skills".into(),
                local_hash: "55556666777788889999aaaabbbbcccc".into(),
                remote_hash: None,
                state: MerkleLeafState::LocalOnly,
                item_count: 7,
            },
            MerkleVisualLeaf {
                bucket_id: "b3".into(),
                label: "glossary".into(),
                local_hash: "ccccddddeeeeffff0000111122223333".into(),
                remote_hash: Some("ccccddddeeeeffff0000111122223333".into()),
                state: MerkleLeafState::Synced,
                item_count: 45,
            },
        ],
    };

    let svg_en = render_merkle_sync_svg(&summary, VisualLang::En);
    assert_strict_zero_js_and_well_formed(&svg_en);
    for expected in [
        "MERKLE CRDT SYNC DIFF",
        "DIFF DETECTED",
        "a1b2c3d4…eeff00",
        "ffeeddcc…ddeeff",
        "#10b981",
        "#f59e0b",
        "Synced",
        "Diverged",
    ] {
        assert!(svg_en.contains(expected), "EN Merkle missing `{expected}`");
    }

    let svg_th = render_merkle_sync_svg(&summary, VisualLang::Th);
    assert_strict_zero_js_and_well_formed(&svg_th);
    assert!(svg_th.contains("พบความต่าง"));
    assert!(svg_th.contains("ตรงกัน"));
    assert!(svg_th.contains("ต่างกัน"));

    // Empty leaves safety
    let empty_summary = MerkleVisualSummary {
        namespace: "empty".into(),
        local_root_sha256: "00001111222233334444555566667777".into(),
        remote_root_sha256: Some("00001111222233334444555566667777".into()),
        peer_label: None,
        leaves: Vec::new(),
    };
    let empty_svg = render_merkle_sync_svg(&empty_summary, VisualLang::En);
    assert_strict_zero_js_and_well_formed(&empty_svg);
    assert!(empty_svg.contains("IN SYNC"));
    assert!(empty_svg.contains("No Merkle leaves"));
}

#[test]
fn xss_injection_and_secret_redaction_enforced_across_all_4_renderers() {
    let xss = "<script>alert(1)</script><img src=x onerror=alert(2)>\" onload=\"alert(3)\" javascript:alert(4)";
    let secret_openai = "sk-proj1234567890abcdefghijklmnop";
    let secret_ghp = "ghp_1234567890abcdefghijklmnopqrstuvwxyz";
    let secret_pg = "postgres://admin:SuperSecretPass99@db.internal:5432/brain";

    // 1. Goal DAG
    let dag_nodes = vec![GoalVisualNode {
        id: format!("id-{xss}"),
        title: format!("Deploy {secret_openai} {xss}"),
        status: GoalVisualStatus::InProgress,
        owner: Some(format!("owner-{secret_ghp}")),
        progress_pct: Some(40),
        critical_path: true,
    }];
    let dag_svg = render_goal_dag_svg(&dag_nodes, &[], VisualLang::En);
    assert_strict_zero_js_and_well_formed(&dag_svg);
    assert!(!dag_svg.contains(secret_openai));
    assert!(!dag_svg.contains(secret_ghp));
    assert!(dag_svg.contains("[REDACTED]"));

    // 2. Swarm Topology
    let swarm_agents = vec![AgentVisualNode {
        agent_id: format!("ag-{xss}"),
        parent_id: None,
        role: format!("role-{xss}"),
        state: AgentVisualState::Active,
        active_task: Some(format!("DB {secret_pg}")),
    }];
    let swarm_leases = vec![LeaseVisualLink {
        agent_id: format!("ag-{xss}"),
        resource: format!("{secret_openai} {xss}"),
        exclusive: true,
        ttl_secs: Some(60),
    }];
    let swarm_svg = render_swarm_topology_svg(&swarm_agents, &swarm_leases, VisualLang::En);
    assert_strict_zero_js_and_well_formed(&swarm_svg);
    assert!(!swarm_svg.contains("SuperSecretPass99"));
    assert!(!swarm_svg.contains(secret_openai));
    assert!(swarm_svg.contains("[REDACTED]"));

    // 3. SLO Histogram
    let slo_buckets = vec![
        LatencyBucketVisual {
            label: xss.into(),
            upper_bound_ms: 15.0,
            count: 5,
        },
        LatencyBucketVisual {
            label: secret_openai.into(),
            upper_bound_ms: 25.0,
            count: 10,
        },
    ];
    let slo_svg = render_slo_histogram_svg(&slo_buckets, 10.0, 20.0, 25.0, 50.0, VisualLang::En);
    assert_strict_zero_js_and_well_formed(&slo_svg);
    assert!(!slo_svg.contains(secret_openai));
    assert!(slo_svg.contains("[REDACTED]"));

    // 4. Merkle Sync
    let merkle_summary = MerkleVisualSummary {
        namespace: format!("ns-{secret_ghp}"),
        local_root_sha256: secret_openai.into(),
        remote_root_sha256: Some(secret_pg.into()),
        peer_label: Some(xss.into()),
        leaves: vec![MerkleVisualLeaf {
            bucket_id: "b0".into(),
            label: xss.into(),
            local_hash: format!("{xss}-{secret_openai}"),
            remote_hash: None,
            state: MerkleLeafState::Diverged,
            item_count: 3,
        }],
    };
    let merkle_svg = render_merkle_sync_svg(&merkle_summary, VisualLang::En);
    assert_strict_zero_js_and_well_formed(&merkle_svg);
    assert!(!merkle_svg.contains(secret_openai));
    assert!(!merkle_svg.contains(secret_ghp));
    assert!(!merkle_svg.contains("SuperSecretPass99"));
    assert!(merkle_svg.contains("[REDACTED]"));
}

#[test]
fn all_4_renderers_are_bit_identical_deterministic_and_have_unique_def_ids() {
    let (mut nodes, mut edges) = sample_goal_dag();
    let dag_a = render_goal_dag_svg(&nodes, &edges, VisualLang::En);
    nodes.reverse();
    edges.reverse();
    let dag_b = render_goal_dag_svg(&nodes, &edges, VisualLang::En);
    assert_eq!(dag_a, dag_b, "Goal DAG SVG must be order-independent & bit-identical");

    let mut agents = vec![
        AgentVisualNode {
            agent_id: "a1".into(),
            parent_id: None,
            role: "root".into(),
            state: AgentVisualState::Active,
            active_task: Some("T1".into()),
        },
        AgentVisualNode {
            agent_id: "a2".into(),
            parent_id: Some("a1".into()),
            role: "worker".into(),
            state: AgentVisualState::Idle,
            active_task: None,
        },
        AgentVisualNode {
            agent_id: "a3".into(),
            parent_id: Some("a1".into()),
            role: "worker".into(),
            state: AgentVisualState::Active,
            active_task: Some("T3".into()),
        },
    ];
    let mut leases = vec![
        LeaseVisualLink {
            agent_id: "a2".into(),
            resource: "file_b.rs".into(),
            exclusive: true,
            ttl_secs: Some(30),
        },
        LeaseVisualLink {
            agent_id: "a3".into(),
            resource: "file_a.rs".into(),
            exclusive: false,
            ttl_secs: Some(45),
        },
    ];
    let swarm_a = render_swarm_topology_svg(&agents, &leases, VisualLang::Th);
    agents.reverse();
    leases.reverse();
    let swarm_b = render_swarm_topology_svg(&agents, &leases, VisualLang::Th);
    assert_eq!(swarm_a, swarm_b, "Swarm SVG must be order-independent & bit-identical");

    let buckets = vec![
        LatencyBucketVisual {
            label: "10ms".into(),
            upper_bound_ms: 10.0,
            count: 50,
        },
        LatencyBucketVisual {
            label: "50ms".into(),
            upper_bound_ms: 50.0,
            count: 25,
        },
    ];
    let slo_a = render_slo_histogram_svg(&buckets, 9.5, 42.0, 49.0, 45.0, VisualLang::En);
    let slo_b = render_slo_histogram_svg(&buckets, 9.5, 42.0, 49.0, 45.0, VisualLang::En);
    assert_eq!(slo_a, slo_b, "SLO SVG must be bit-identical");

    let mut summary = MerkleVisualSummary {
        namespace: "sync".into(),
        local_root_sha256: "abcdef0123456789abcdef0123456789".into(),
        remote_root_sha256: None,
        peer_label: Some("node-2".into()),
        leaves: vec![
            MerkleVisualLeaf {
                bucket_id: "leaf-1".into(),
                label: "alpha".into(),
                local_hash: "1111222233334444".into(),
                remote_hash: None,
                state: MerkleLeafState::Synced,
                item_count: 10,
            },
            MerkleVisualLeaf {
                bucket_id: "leaf-2".into(),
                label: "beta".into(),
                local_hash: "5555666677778888".into(),
                remote_hash: None,
                state: MerkleLeafState::Diverged,
                item_count: 4,
            },
        ],
    };
    let merkle_a = render_merkle_sync_svg(&summary, VisualLang::En);
    summary.leaves.reverse();
    let merkle_b = render_merkle_sync_svg(&summary, VisualLang::En);
    assert_eq!(merkle_a, merkle_b, "Merkle SVG must be order-independent & bit-identical");

    // Verify zero `<defs>` ID collisions across all 4 SVGs when embedded on one HTML page
    let id_re = Regex::new(r#"id="([^"]+)""#).expect("valid id regex");
    let mut seen_ids = std::collections::BTreeSet::new();
    for svg in [&dag_a, &swarm_a, &slo_a, &merkle_a] {
        for caps in id_re.captures_iter(svg) {
            let id = caps[1].to_string();
            assert!(
                seen_ids.insert(id.clone()),
                "duplicate SVG def id across visualizers: {id}"
            );
        }
    }
    assert!(seen_ids.len() >= 8);
}
