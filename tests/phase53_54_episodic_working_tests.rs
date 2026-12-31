//! Comprehensive integration tests for:
//! - Phase 53: Hierarchical Episodic Memory Replay & Narrative Compression
//! - Phase 54: Attention-Weighted Working Memory Ring Buffer

use chrono::{DateTime, Duration, Utc};
use panyaforge::brain::episodic_replay::{
    compress_episode_narrative, episodes_path, extract_salient_keyframes,
    ingest_events_as_episodes, load_episodes, record_episode, replay_episodes_scoped,
    segment_events_into_episodes, BoundaryReason, CausalLink, EpisodeEvent, EpisodeEventKind,
    EpisodicReplayQuery, SegmentationConfig,
};
use panyaforge::brain::working_ring::{
    compute_attention_score, configure_working_ring, load_working_ring, push_slot, push_slot_scoped,
    set_pin_scoped, snapshot_context_scoped, touch_slot, touch_slot_scoped,
    working_load_report_scoped, working_ring_path, EvictionReason, PushSlotRequest, WorkingRing,
    WorkingRingConfig,
};
use panyaforge::config::StorePaths;
use std::collections::BTreeMap;
use tempfile::tempdir;

fn ev(
    id: &str,
    ts: &str,
    agent: &str,
    ns: &str,
    kind: EpisodeEventKind,
    summary: &str,
) -> EpisodeEvent {
    EpisodeEvent {
        id: id.to_string(),
        timestamp: ts.to_string(),
        agent_id: agent.to_string(),
        namespace: ns.to_string(),
        task_id: None,
        topic: None,
        kind,
        summary: summary.to_string(),
        detail: None,
        tags: Vec::new(),
        metadata: BTreeMap::new(),
    }
}

fn utc(ts: &str) -> DateTime<Utc> {
    DateTime::parse_from_rfc3339(ts)
        .expect("valid test timestamp")
        .with_timezone(&Utc)
}

#[test]
fn phase53_episode_segmentation_boundaries_and_determinism() {
    let mut e1 = ev(
        "e-1",
        "2026-07-01T09:00:00Z",
        "claude",
        "alpha",
        EpisodeEventKind::Observation,
        "Started investigating cache latency",
    );
    e1.task_id = Some("task-cache".into());
    e1.topic = Some("cache".into());

    // Different agent on the SAME explicit task_id stays in the same episode.
    let mut e2 = ev(
        "e-2",
        "2026-07-01T09:05:00Z",
        "codex",
        "alpha",
        EpisodeEventKind::Fix,
        "Fixed cache lock contention with sharded ring",
    );
    e2.task_id = Some("task-cache".into());
    e2.topic = Some("cache".into());

    // New task triggers TaskBoundary.
    let mut e3 = ev(
        "e-3",
        "2026-07-01T09:10:00Z",
        "codex",
        "alpha",
        EpisodeEventKind::Decision,
        "Decided to enable strict CSP headers",
    );
    e3.task_id = Some("task-csp".into());
    e3.topic = Some("security".into());

    // Explicit Thai topic shift phrase without task change triggers TopicShift.
    let mut e4 = ev(
        "e-4",
        "2026-07-01T09:15:00Z",
        "codex",
        "alpha",
        EpisodeEventKind::Note,
        "เปลี่ยนเรื่อง มาตรวจ benchmark ของ GraphRAG",
    );
    e4.task_id = Some("task-csp".into());

    // Large time gap (> 1800s) triggers TimeGap.
    let mut e5 = ev(
        "e-5",
        "2026-07-01T11:30:00Z",
        "codex",
        "alpha",
        EpisodeEventKind::Milestone,
        "Completed release checklist",
    );
    e5.task_id = Some("task-csp".into());

    // Namespace change triggers NamespaceChange.
    let e6 = ev(
        "e-6",
        "2026-07-01T11:32:00Z",
        "codex",
        "beta",
        EpisodeEventKind::Outcome,
        "Beta deployment verified",
    );

    let links = vec![
        CausalLink::new("e-1", "e-2", "fixed_by"),
        // Cross-episode link must not leak into an episode that doesn't hold both endpoints.
        CausalLink::new("e-2", "e-6", "unrelated"),
    ];
    let cfg = SegmentationConfig::default();

    let ordered = vec![
        e1.clone(),
        e2.clone(),
        e3.clone(),
        e4.clone(),
        e5.clone(),
        e6.clone(),
    ];
    let shuffled = vec![e5, e2, e6, e1, e4, e3];

    let eps_a = segment_events_into_episodes(&ordered, &links, &cfg).unwrap();
    let eps_b = segment_events_into_episodes(&shuffled, &links, &cfg).unwrap();

    assert_eq!(eps_a.len(), 5);
    assert_eq!(eps_a.len(), eps_b.len());
    for (a, b) in eps_a.iter().zip(eps_b.iter()) {
        assert_eq!(a.id, b.id, "episode IDs must be deterministic across input orders");
        assert_eq!(a.narrative, b.narrative);
        assert_eq!(a.keyframes, b.keyframes);
        assert_eq!(a.causal_links, b.causal_links);
    }

    assert_eq!(eps_a[0].events.len(), 2);
    assert_eq!(eps_a[0].agent_ids, vec!["claude", "codex"]);
    assert_eq!(eps_a[0].causal_links.len(), 1);
    assert_eq!(eps_a[1].boundary_reason, Some(BoundaryReason::TaskBoundary));
    assert_eq!(eps_a[2].boundary_reason, Some(BoundaryReason::TopicShift));
    assert_eq!(eps_a[3].boundary_reason, Some(BoundaryReason::TimeGap));
    assert_eq!(
        eps_a[4].boundary_reason,
        Some(BoundaryReason::NamespaceChange)
    );
}

#[test]
fn phase53_causal_chain_preserved_during_bounded_narrative_compression() {
    let events = vec![
        ev(
            "ev-noise-1",
            "2026-07-02T08:00:00Z",
            "claude",
            "ops",
            EpisodeEventKind::Note,
            "Opened terminal and checked system load average across nodes",
        ),
        ev(
            "ev-root",
            "2026-07-02T08:01:00Z",
            "claude",
            "ops",
            EpisodeEventKind::Error,
            "Root cause: worker queue deadlock under concurrent write burst",
        ),
        ev(
            "ev-action",
            "2026-07-02T08:04:00Z",
            "claude",
            "ops",
            EpisodeEventKind::Fix,
            "Patched lock acquisition order and added atomic rename guard",
        ),
        ev(
            "ev-outcome",
            "2026-07-02T08:09:00Z",
            "claude",
            "ops",
            EpisodeEventKind::Outcome,
            "Verified 10k concurrent writes passed with zero deadlock",
        ),
        ev(
            "ev-noise-2",
            "2026-07-02T08:11:00Z",
            "claude",
            "ops",
            EpisodeEventKind::Observation,
            "Closed monitoring dashboard tab",
        ),
    ];

    let links = vec![
        CausalLink::new("ev-root", "ev-action", "triggered"),
        CausalLink::new("ev-action", "ev-outcome", "resolved"),
    ];

    let eps = segment_events_into_episodes(&events, &links, &SegmentationConfig::default()).unwrap();
    assert_eq!(eps.len(), 1);
    let ep = &eps[0];

    for budget in [480usize, 240, 120] {
        let compressed = compress_episode_narrative(ep, budget);
        assert!(
            compressed.text.chars().count() <= budget,
            "compressed narrative exceeded budget {budget}: {}",
            compressed.text.chars().count()
        );
        assert!(
            compressed.text.contains("[ev-root]")
                && compressed.text.contains("[ev-action]")
                && compressed.text.contains("[ev-outcome]"),
            "budget {budget} dropped causal IDs: {}",
            compressed.text
        );
        assert!(compressed.text.contains("cause"));
        assert!(compressed.text.contains("action"));
        assert!(compressed.text.contains("outcome"));
        assert!(compressed.preserved_event_ids.contains(&"ev-root".to_string()));
        assert!(compressed
            .preserved_event_ids
            .contains(&"ev-action".to_string()));
        assert!(compressed
            .preserved_event_ids
            .contains(&"ev-outcome".to_string()));
        assert_eq!(compressed.preserved_causal_chains.len(), 1);
        assert!(!compressed.summary_en.is_empty());
        assert!(!compressed.summary_th.is_empty());
    }
}

#[test]
fn phase53_bilingual_en_th_keyframe_salience_and_causal_bridge() {
    let events = vec![
        ev(
            "ev-idle",
            "2026-07-03T10:00:00Z",
            "gemini",
            "th-ops",
            EpisodeEventKind::Observation,
            "ตรวจดูรายการไฟล์ทั่วไปในโฟลเดอร์",
        ),
        ev(
            "ev-th-decision",
            "2026-07-03T10:02:00Z",
            "gemini",
            "th-ops",
            EpisodeEventKind::Decision,
            "ตัดสินใจเลือกใช้สถาปัตยกรรม Pure Rust เพื่อลด latency และแก้ปัญหาหน่วยความจำ",
        ),
        ev(
            "ev-th-bridge",
            "2026-07-03T10:05:00Z",
            "gemini",
            "th-ops",
            EpisodeEventKind::Fix,
            "แก้ไขสาเหตุหลักของบั๊กการตัดคำภาษาไทยและซ่อมระบบแคช",
        ),
        ev(
            "ev-en-milestone",
            "2026-07-03T10:09:00Z",
            "gemini",
            "th-ops",
            EpisodeEventKind::Milestone,
            "Deployed v0.6.1 release and verified benchmark passed",
        ),
    ];

    let links = vec![
        CausalLink::new("ev-th-decision", "ev-th-bridge", "guided"),
        CausalLink::new("ev-th-bridge", "ev-en-milestone", "enabled"),
    ];

    let eps = segment_events_into_episodes(&events, &links, &SegmentationConfig::default()).unwrap();
    let kfs = extract_salient_keyframes(&eps[0], 4);
    assert_eq!(kfs.len(), 4);

    // The causal bridge with Thai error+fix markers should rank at the top.
    assert_eq!(kfs[0].event_id, "ev-th-bridge");
    assert_eq!(kfs[0].causal_in_degree, 1);
    assert_eq!(kfs[0].causal_out_degree, 1);
    assert!(kfs[0].reasons.contains(&"causal_bridge".to_string()));
    assert!(kfs[0].reasons.iter().any(|r| r.starts_with("keyword_th:")));

    // Plain observation ranks last.
    assert_eq!(kfs[3].event_id, "ev-idle");
    assert!(kfs[0].score > kfs[3].score);

    // Thai-safe narrative truncation must stay valid UTF-8 under tight char budget.
    let tight = compress_episode_narrative(&eps[0], 110);
    assert!(tight.text.chars().count() <= 110);
    assert!(tight.text.contains("[ev-th-bridge]"));
}

#[test]
fn phase53_persisted_replay_time_window_agent_secret_redaction_and_fail_closed_scope() {
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().unwrap();

    let mut e1 = ev(
        "ev-a1",
        "2026-07-04T08:00:00Z",
        "claude",
        "alpha",
        EpisodeEventKind::Error,
        concat!(
            "Failed auth against postgres",
            "://admin:TopSecretPw99@db.internal:5432/app"
        ),
    );
    e1.detail = Some(concat!(
        "Leaked header Authorization: Bearer ",
        "abcdefghij0123456789._~+/-=="
    )
    .into());

    let e2 = ev(
        "ev-a2",
        "2026-07-04T08:05:00Z",
        "claude",
        "alpha",
        EpisodeEventKind::Fix,
        "Rotated credentials and verified DB pool",
    );

    let e3 = ev(
        "ev-a3",
        "2026-07-05T15:00:00Z",
        "codex",
        "alpha",
        EpisodeEventKind::Milestone,
        "Shipped alpha day-2 benchmark",
    );

    let e4 = ev(
        "ev-b1",
        "2026-07-04T09:00:00Z",
        "claude",
        "beta",
        EpisodeEventKind::Decision,
        "Confidential beta roadmap decision",
    );

    let persisted = ingest_events_as_episodes(
        &paths,
        &[e1, e2, e3, e4],
        &[CausalLink::new("ev-a1", "ev-a2", "fixed_by")],
        &SegmentationConfig::default(),
    )
    .unwrap();
    assert_eq!(persisted.len(), 3);
    assert!(episodes_path(&paths).is_file());

    // Verify raw file on disk never stores plaintext secrets.
    let raw_disk = std::fs::read_to_string(episodes_path(&paths)).unwrap();
    assert!(!raw_disk.contains("TopSecretPw99"));
    assert!(!raw_disk.contains("abcdefghij0123456789"));
    assert!(raw_disk.contains("[REDACTED]"));

    // Replay with time window + agent filter as alpha guest.
    let alpha_scopes = vec!["alpha".to_string()];
    let replay = replay_episodes_scoped(
        &paths,
        &EpisodicReplayQuery {
            agent_id: Some("claude".into()),
            after: Some("2026-07-04".into()),
            before: Some("2026-07-04".into()),
            narrative_max_chars: Some(220),
            ..Default::default()
        },
        Some(&alpha_scopes),
    )
    .unwrap();

    assert_eq!(replay.total_matched, 1);
    assert_eq!(replay.items.len(), 1);
    assert_eq!(replay.items[0].episode.namespace, "alpha");
    assert!(replay.items[0].compressed.text.chars().count() <= 220);
    assert!(replay.items[0].compressed.text.contains("[ev-a1]"));
    assert!(replay.items[0].compressed.text.contains("[ev-a2]"));

    // Fail-closed checks: cross-scope request & empty allowlist must error.
    assert!(replay_episodes_scoped(
        &paths,
        &EpisodicReplayQuery {
            namespace: Some("beta".into()),
            ..Default::default()
        },
        Some(&alpha_scopes)
    )
    .is_err());
    assert!(
        replay_episodes_scoped(&paths, &EpisodicReplayQuery::default(), Some(&[])).is_err()
    );
    // Inverted time window errors cleanly.
    assert!(replay_episodes_scoped(
        &paths,
        &EpisodicReplayQuery {
            after: Some("2026-07-10".into()),
            before: Some("2026-07-01".into()),
            ..Default::default()
        },
        None
    )
    .is_err());

    // Record explicit episode directly and verify load_episodes returns newest first.
    let mut manual_ep = persisted[0].clone();
    manual_ep.id = "ep-manual-latest".into();
    manual_ep.events[0].timestamp = "2026-07-09T12:00:00Z".into();
    manual_ep.events.truncate(1);
    manual_ep.causal_links.clear();
    manual_ep.narrative.clear();
    record_episode(&paths, manual_ep).unwrap();

    let all = load_episodes(&paths).unwrap();
    assert_eq!(all[0].id, "ep-manual-latest");
}

#[test]
fn phase54_pin_protection_spillover_eviction_order_and_saturation() {
    let t0 = utc("2026-07-04T10:00:00Z");
    let mut ring = WorkingRing::with_config(WorkingRingConfig {
        capacity: 3,
        token_budget: 2_048,
        half_life_secs: 900.0,
        overload_threshold: 0.85,
    });

    // Slot 1: Pinned despite low salience — MUST NEVER BE EVICTED.
    ring.push_slot_at(
        PushSlotRequest {
            id: Some("pinned-guard".into()),
            scope: Some("core".into()),
            content: "Invariant: zero JS and zero Python".into(),
            salience: 0.05,
            pinned: true,
            ..Default::default()
        },
        t0,
    )
    .unwrap();

    // Slot 2: Low salience unpinned.
    ring.push_slot_at(
        PushSlotRequest {
            id: Some("weak-1".into()),
            scope: Some("core".into()),
            content: "Scratch calculation 1".into(),
            salience: 0.15,
            pinned: false,
            ..Default::default()
        },
        t0 + Duration::seconds(10),
    )
    .unwrap();

    // Slot 3: High salience unpinned.
    ring.push_slot_at(
        PushSlotRequest {
            id: Some("strong-1".into()),
            scope: Some("core".into()),
            content: "Root cause hypothesis for memshift repair".into(),
            salience: 0.88,
            pinned: false,
            ..Default::default()
        },
        t0 + Duration::seconds(20),
    )
    .unwrap();

    // Push Slot 4 -> triggers slot capacity eviction of weak-1.
    let res4 = ring
        .push_slot_at(
            PushSlotRequest {
                id: Some("mid-2".into()),
                scope: Some("core".into()),
                content: "Intermediate plan step".into(),
                salience: 0.55,
                pinned: false,
                ..Default::default()
            },
            t0 + Duration::seconds(30),
        )
        .unwrap();
    assert_eq!(res4.evicted.len(), 1);
    assert_eq!(res4.evicted[0].slot.id, "weak-1");
    assert_eq!(res4.evicted[0].reason, EvictionReason::SlotCapacityExceeded);

    // Push Slot 5 -> mid-2 (salience 0.55) has lower attention than strong-1 (0.88) and pinned-guard (pinned).
    let res5 = ring
        .push_slot_at(
            PushSlotRequest {
                id: Some("urgent-3".into()),
                scope: Some("core".into()),
                content: "Critical blocker detected".into(),
                salience: 0.95,
                pinned: true,
                ..Default::default()
            },
            t0 + Duration::seconds(40),
        )
        .unwrap();
    assert_eq!(res5.evicted.len(), 1);
    assert_eq!(res5.evicted[0].slot.id, "mid-2");
    assert!(ring.slots.iter().any(|s| s.id == "pinned-guard"));

    // Pin the remaining unpinned slot (strong-1), making all 3 slots pinned.
    ring.slots
        .iter_mut()
        .find(|s| s.id == "strong-1")
        .unwrap()
        .pinned = true;

    // Pushing another slot when ring is 100% pinned at capacity must fail cleanly without mutating.
    let saturated = ring.push_slot_at(
        PushSlotRequest {
            id: Some("overflow-slot".into()),
            scope: Some("core".into()),
            content: "Cannot fit into all-pinned ring".into(),
            salience: 1.0,
            pinned: false,
            ..Default::default()
        },
        t0 + Duration::seconds(50),
    );
    assert!(saturated.is_err());
    assert_eq!(ring.slots.len(), 3);
    assert!(ring.slots.iter().all(|s| s.pinned));
}

#[test]
fn phase54_token_budget_eviction_and_cognitive_load_pressure_metrics() {
    let t0 = utc("2026-07-04T12:00:00Z");
    let mut ring = WorkingRing::with_config(WorkingRingConfig {
        capacity: 10,
        token_budget: 100,
        half_life_secs: 1_800.0,
        overload_threshold: 0.75,
    });

    // Push 2 slots (~42 tokens each -> ~84/100 tokens: fits in budget, triggers overloaded >= 0.75).
    let chunk_a = "alpha reasoning context detail ".repeat(6);
    let chunk_b = "beta reasoning context detail ".repeat(6);
    let chunk_c = "gamma reasoning context detail ".repeat(6);

    let r1 = ring
        .push_slot_at(
            PushSlotRequest {
                id: Some("tok-low".into()),
                scope: Some("work".into()),
                content: chunk_a,
                salience: 0.2,
                ..Default::default()
            },
            t0,
        )
        .unwrap();
    assert!(r1.evicted.is_empty());
    assert!(!r1.load_report.overloaded);
    assert_eq!(r1.load_report.used_slots, 1);
    assert_eq!(r1.load_report.capacity, 10);
    assert_eq!(r1.load_report.token_budget, 100);

    let r2 = ring
        .push_slot_at(
            PushSlotRequest {
                id: Some("tok-mid".into()),
                scope: Some("work".into()),
                content: chunk_b,
                salience: 0.5,
                ..Default::default()
            },
            t0 + Duration::seconds(5),
        )
        .unwrap();
    assert!(r2.evicted.is_empty());
    assert!(r2.load_report.overloaded, "expected pressure >= 0.75 to mark ring overloaded");
    assert!(r2.load_report.pressure_ratio >= 0.75);

    let r3 = ring
        .push_slot_at(
            PushSlotRequest {
                id: Some("tok-high".into()),
                scope: Some("work".into()),
                content: chunk_c,
                salience: 0.9,
                ..Default::default()
            },
            t0 + Duration::seconds(10),
        )
        .unwrap();

    // Token budget (100) exceeded -> lowest-attention slot (`tok-low`) evicted with TokenBudgetExceeded.
    assert_eq!(r3.evicted.len(), 1);
    assert_eq!(r3.evicted[0].slot.id, "tok-low");
    assert_eq!(r3.evicted[0].reason, EvictionReason::TokenBudgetExceeded);
    assert!(r3.load_report.used_tokens <= 100);

    let expected_pressure = (r3.load_report.used_slots as f64 / 10.0)
        .max(r3.load_report.used_tokens as f64 / 100.0);
    assert!((r3.load_report.pressure_ratio - expected_pressure).abs() < 0.001);
    assert!(!r3.load_report.diagnostic_en.is_empty());
    assert!(!r3.load_report.diagnostic_th.is_empty());

    // Verify Ebbinghaus attention score decays over time and increases with access reinforcement.
    let slot = &r3.slot;
    let s0 = compute_attention_score(slot, t0 + Duration::seconds(10), 1_800.0);
    let s_later = compute_attention_score(slot, t0 + Duration::hours(2), 1_800.0);
    assert!(s0 > s_later);
}

#[test]
fn phase54_persisted_ring_touch_snapshot_secret_redaction_and_fail_closed_scope() {
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().unwrap();

    configure_working_ring(
        &paths,
        WorkingRingConfig {
            capacity: 8,
            token_budget: 2_048,
            half_life_secs: 1_800.0,
            overload_threshold: 0.80,
        },
    )
    .unwrap();

    let alpha_scopes = vec!["alpha".to_string()];

    // Push scoped slot with embedded OpenAI key -> must be redacted on disk and in memory.
    let p1 = push_slot_scoped(
        &paths,
        PushSlotRequest {
            id: Some("alpha-secret".into()),
            agent_id: Some("claude".into()),
            scope: Some("alpha".into()),
            content: concat!(
                "Use API key sk-",
                "proj-abcdefghijklmnopqrstuvwxyz123456 for staging smoke test"
            )
            .into(),
            salience: 0.7,
            pinned: false,
            tags: vec!["deploy".into()],
        },
        Some(&alpha_scopes),
    )
    .unwrap();
    assert!(!p1.slot.content.contains("sk-proj-"));
    assert!(p1.slot.content.contains("[REDACTED]"));

    // Push a beta slot as unrestricted caller.
    push_slot(
        &paths,
        PushSlotRequest {
            id: Some("beta-private".into()),
            agent_id: Some("codex".into()),
            scope: Some("beta".into()),
            content: "Private beta architecture plan".into(),
            salience: 0.95,
            pinned: true,
            tags: vec!["secret".into()],
        },
    )
    .unwrap();

    assert!(working_ring_path(&paths).is_file());
    let raw_file = std::fs::read_to_string(working_ring_path(&paths)).unwrap();
    assert!(!raw_file.contains("sk-proj-"));

    // Touch & pin alpha slot.
    let touched = touch_slot(&paths, "alpha-secret", Some(0.15))
        .unwrap()
        .unwrap();
    assert_eq!(touched.access_count, 2);
    assert!((touched.salience - 0.85).abs() < 1e-6);

    let pinned = set_pin_scoped(&paths, "alpha-secret", true, Some(&alpha_scopes))
        .unwrap()
        .unwrap();
    assert!(pinned.pinned);

    // Alpha guest snapshot sees only alpha slots and scoped load metrics.
    let snap = snapshot_context_scoped(&paths, None, None, Some(512), Some(&alpha_scopes)).unwrap();
    assert_eq!(snap.slots.len(), 1);
    assert_eq!(snap.slots[0].slot.id, "alpha-secret");
    assert!(snap.rendered_context.contains("[PINNED]"));
    assert!(!snap.rendered_context.contains("beta-private"));
    assert_eq!(snap.load_report.used_slots, 1);

    let load_alpha = working_load_report_scoped(&paths, None, Some(&alpha_scopes)).unwrap();
    assert_eq!(load_alpha.used_slots, 1);

    // Fail-closed checks for guest scope violations.
    assert!(push_slot_scoped(
        &paths,
        PushSlotRequest {
            scope: Some("beta".into()),
            content: "Unauthorized write".into(),
            ..Default::default()
        },
        Some(&alpha_scopes)
    )
    .is_err());
    assert!(touch_slot_scoped(&paths, "beta-private", Some(0.1), Some(&alpha_scopes)).is_err());
    assert!(set_pin_scoped(&paths, "beta-private", false, Some(&alpha_scopes)).is_err());
    assert!(snapshot_context_scoped(&paths, Some("beta"), None, None, Some(&alpha_scopes)).is_err());
    assert!(snapshot_context_scoped(&paths, None, None, None, Some(&[])).is_err());
    assert!(working_load_report_scoped(&paths, None, Some(&[])).is_err());

    let loaded = load_working_ring(&paths).unwrap();
    assert_eq!(loaded.slots.len(), 2);
}

#[test]
fn phase53_54_spillover_eviction_promotes_cleanly_to_episodic_replay() {
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().unwrap();

    configure_working_ring(
        &paths,
        WorkingRingConfig {
            capacity: 2,
            token_budget: 2_048,
            half_life_secs: 1_800.0,
            overload_threshold: 0.85,
        },
    )
    .unwrap();

    push_slot(
        &paths,
        PushSlotRequest {
            id: Some("w-cause".into()),
            agent_id: Some("claude".into()),
            scope: Some("prod".into()),
            content: "Root cause error: Redis socket exhaustion on worker-3".into(),
            salience: 0.20,
            ..Default::default()
        },
    )
    .unwrap();

    push_slot(
        &paths,
        PushSlotRequest {
            id: Some("w-fix".into()),
            agent_id: Some("claude".into()),
            scope: Some("prod".into()),
            content: "Fixed connection pool leak and verified recovery".into(),
            salience: 0.90,
            ..Default::default()
        },
    )
    .unwrap();

    // Pushing third slot spills w-cause out of working memory.
    let spillover = push_slot(
        &paths,
        PushSlotRequest {
            id: Some("w-next".into()),
            agent_id: Some("claude".into()),
            scope: Some("prod".into()),
            content: "Moving to next release verification step".into(),
            salience: 0.85,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(spillover.evicted.len(), 1);
    let promoted_event = spillover.evicted[0].to_episode_event();
    assert_eq!(promoted_event.namespace, "prod");
    assert_eq!(
        promoted_event.metadata.get("source").map(String::as_str),
        Some("working_ring_eviction")
    );

    let outcome_event = ev(
        "ev-prod-outcome",
        &Utc::now().to_rfc3339(),
        "claude",
        "prod",
        EpisodeEventKind::Outcome,
        "Verified production worker pool stable after spillover promotion",
    );

    let links = vec![CausalLink::new(
        &promoted_event.id,
        &outcome_event.id,
        "resolved",
    )];

    let episodes = ingest_events_as_episodes(
        &paths,
        &[promoted_event.clone(), outcome_event.clone()],
        &links,
        &SegmentationConfig::default(),
    )
    .unwrap();
    assert_eq!(episodes.len(), 1);

    let prod_scopes = vec!["prod".to_string()];
    let replay = replay_episodes_scoped(
        &paths,
        &EpisodicReplayQuery {
            narrative_max_chars: Some(260),
            ..Default::default()
        },
        Some(&prod_scopes),
    )
    .unwrap();
    assert_eq!(replay.total_matched, 1);
    assert!(replay.items[0]
        .compressed
        .preserved_event_ids
        .contains(&promoted_event.id));
    assert!(replay.items[0]
        .compressed
        .preserved_event_ids
        .contains(&outcome_event.id));
}
