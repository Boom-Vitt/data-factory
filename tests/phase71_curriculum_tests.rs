//! Integration tests for Phase 71: Curriculum Learning & Difficulty-Stratified Dataset Builder.

use panyaforge::preprocess::curriculum::{
    build_curriculum_plan, classify_domain, export_curriculum_shards, normalized_sha256,
    score_sample_difficulty, verify_curriculum_export, CurriculumConfig, CurriculumRecord,
    CurriculumSample, CurriculumStage, DomainClass, CURRICULUM_SCHEMA_VERSION,
};
use std::collections::BTreeMap;
use std::fs;
use tempfile::tempdir;

fn stage1_en_sample(id: &str, topic: &str) -> CurriculumSample {
    CurriculumSample::new(
        id,
        format!("What is {topic} in one short sentence?"),
        format!("{topic} is a basic concept used in everyday computing."),
    )
}

fn stage1_th_sample(id: &str, topic: &str) -> CurriculumSample {
    CurriculumSample::new(
        id,
        format!("{topic} คืออะไรแบบสั้นๆ"),
        format!("{topic} คือความรู้พื้นฐานที่ใช้ในการทำงานทั่วไปทุกวัน"),
    )
}

fn stage2_en_sample(id: &str, concept: &str) -> CurriculumSample {
    CurriculumSample::new(
        id,
        format!("Explain why {concept} improves reliability in web backends."),
        format!(
            "{concept} improves service reliability because it isolates transient failures before they cascade across downstream workers. \
             Therefore, operators observe steadier tail latency under burst traffic, although initial configuration requires careful timeout tuning."
        ),
    )
}

fn stage2_th_sample(id: &str, concept: &str) -> CurriculumSample {
    CurriculumSample::new(
        id,
        format!("อธิบายว่าเหตุใด{concept}จึงช่วยเพิ่มความเสถียรของระบบหลังบ้าน"),
        format!(
            "{concept}ช่วยเพิ่มความเสถียรเนื่องจากช่วยแยกข้อผิดพลาดชั่วคราวไม่ให้ลุกลามไปยังบริการปลายทาง \
             ดังนั้นทีมดูแลระบบจึงควบคุมเวลาตอบสนองได้ดีขึ้น อย่างไรก็ตามต้องตั้งค่าขีดจำกัดเวลาอย่างเหมาะสม"
        ),
    )
}

fn stage3_bilingual_sample(id: &str, topic: &str) -> CurriculumSample {
    CurriculumSample::new(
        id,
        format!(
            "Compare two architectural approaches for {topic} and explain trade-offs in both English and Thai."
        ),
        format!(
            "## Trade-off Analysis for {topic}\n\n\
             1. First, synchronous replication guarantees immediate durability because every write waits for a quorum commit; however, cross-region network latency increases p99 write time.\n\
             2. Second, asynchronous replication decouples primary throughput from follower lag; therefore, write latency stays low, whereas failover can lose unshipped WAL segments.\n\n\
             สรุปเป็นภาษาไทย: การทำสำเนาแบบประสานเวลาช่วยรับประกันความถูกต้องของข้อมูลเนื่องจากรอการยืนยันจากโหนดส่วนใหญ่ \
             ดังนั้นโอกาสข้อมูลสูญหายจึงต่ำมาก ในทางกลับกันแบบไม่ประสานเวลาจะรองรับปริมาณการเขียนได้สูงกว่าแต่มีความเสี่ยงเมื่อเครื่องหลักล่ม"
        ),
    )
}

fn stage3_th_reasoning_sample(id: &str, topic: &str) -> CurriculumSample {
    CurriculumSample::new(
        id,
        format!("วิเคราะห์ปัญหาคอขวดและขั้นตอนการแก้ปัญหาสำหรับ{topic}อย่างเป็นระบบ"),
        format!(
            "## การวิเคราะห์{topic}\n\n\
             1. ขั้นตอนที่ 1 ตรวจสอบภาระการอ่านเขียนดิสก์และแผนคิวรี เนื่องจากดัชนีที่ไม่ตรงเงื่อนไขทำให้เกิดการสแกนทั้งตารางและส่งผลให้เวลาตอบสนองพุ่งสูง\n\
             2. ขั้นตอนที่ 2 เปรียบเทียบข้อดีข้อเสียระหว่างการแบ่งพาร์ติชันและการทำแคช อย่างไรก็ตามหากข้อมูลเปลี่ยนบ่อยเกินไปแคชอาจคลาดเคลื่อน\n\
             3. ขั้นตอนที่ 3 ทดสอบกรณีขอบภายใต้โหลดพร้อมกันสูง ดังนั้นจึงมั่นใจได้ว่าไม่มีเงื่อนไขการรอคอยซ้ำซ้อนและข้อสรุปสอดคล้องกับเป้าหมายระบบ"
        ),
    )
}

fn stage4_code_expert_sample(id: &str, struct_name: &str) -> CurriculumSample {
    CurriculumSample::new(
        id,
        format!(
            "Design a deadlock-free, bounded-memory Rust `{struct_name}` with formal complexity proof, invariant verification, and edge-case handling."
        ),
        format!(
            "## Formal Design & Invariants for `{struct_name}`\n\n\
             1. First, enforce a strict total lock ordering across partitions because cyclic waits cannot form when locks are acquired in ascending shard index order; therefore, deadlock is provably impossible.\n\
             2. Second, verify the capacity invariant `len <= max_entries` on every mutation; consequently, memory overhead stays bounded at O(N) while lookup and eviction operate in O(1) amortized time.\n\
             3. Third, handle zero-capacity and duplicate-key edge cases explicitly; however, avoid panicking on untrusted input so callers always receive deterministic error handling.\n\n\
             ```rust\n\
             use std::collections::BTreeMap;\n\
             \n\
             pub struct {struct_name}<K, V> {{\n\
                 max_entries: usize,\n\
                 entries: BTreeMap<K, V>,\n\
             }}\n\
             \n\
             impl<K: Ord, V> {struct_name}<K, V> {{\n\
                 pub fn new(max_entries: usize) -> Self {{\n\
                     Self {{ max_entries, entries: BTreeMap::new() }}\n\
                 }}\n\
             \n\
                 pub fn put(&mut self, key: K, val: V) -> bool {{\n\
                     if self.max_entries == 0 {{\n\
                         return false;\n\
                     }}\n\
                     if self.entries.len() >= self.max_entries && !self.entries.contains_key(&key) {{\n\
                         let _ = self.entries.pop_first();\n\
                     }}\n\
                     self.entries.insert(key, val);\n\
                     true\n\
                 }}\n\
             }}\n\
             ```\n\n\
             In summary, given that eviction pops the minimum key deterministically, state transitions remain reproducible across runs."
        ),
    )
}

#[test]
fn difficulty_scorer_assigns_all_four_stages_across_en_th_bilingual_and_code() {
    let s1_en = stage1_en_sample("s1-en", "RAM");
    let s1_th = stage1_th_sample("s1-th", "หน่วยความจำ");
    let s2_en = stage2_en_sample("s2-en", "circuit breaking");
    let s3_bi = stage3_bilingual_sample("s3-bi", "database replication");
    let s3_th = stage3_th_reasoning_sample("s3-th", "ระบบคิวงานกระจายศูนย์");
    let s4_code = stage4_code_expert_sample("s4-code", "BoundedCache");

    let d1_en = score_sample_difficulty(&s1_en);
    let d1_th = score_sample_difficulty(&s1_th);
    let d2_en = score_sample_difficulty(&s2_en);
    let d3_bi = score_sample_difficulty(&s3_bi);
    let d3_th = score_sample_difficulty(&s3_th);
    let d4_code = score_sample_difficulty(&s4_code);

    assert_eq!(d1_en.domain, DomainClass::English);
    assert_eq!(d1_th.domain, DomainClass::Thai);
    assert_eq!(d2_en.domain, DomainClass::English);
    assert_eq!(d3_bi.domain, DomainClass::Bilingual);
    assert_eq!(d3_th.domain, DomainClass::Thai);
    assert_eq!(d4_code.domain, DomainClass::Code);

    assert_eq!(d1_en.stage, CurriculumStage::Stage1Foundation);
    assert_eq!(d1_th.stage, CurriculumStage::Stage1Foundation);
    assert_eq!(d2_en.stage, CurriculumStage::Stage2Intermediate);
    assert_eq!(d3_bi.stage, CurriculumStage::Stage3AdvancedReasoning);
    assert_eq!(d3_th.stage, CurriculumStage::Stage3AdvancedReasoning);
    assert_eq!(d4_code.stage, CurriculumStage::Stage4ExpertEdge);

    assert!(d1_en.score < d2_en.score);
    assert!(d2_en.score < d3_bi.score);
    assert!(d3_bi.score < d4_code.score);
    assert!(d3_th.causal_connectors >= 4);
    assert!(d3_th.reasoning_step_markers >= 3);
    assert!(d4_code.code_markers >= 4);
}

#[test]
fn hygiene_pipeline_eliminates_exact_and_near_duplicates_and_low_quality_samples() {
    let base = stage2_en_sample("base-1", "connection pooling");

    // Exact duplicate (case + whitespace variation).
    let exact_dup = CurriculumSample::new(
        "dup-exact",
        format!("  {}  ", base.prompt.to_uppercase()),
        base.completion.replace(' ', "   "),
    );

    // Normalized near-duplicate (markdown wrapper & punctuation tweak -> identical normalized_sha256).
    let norm_dup = CurriculumSample::new(
        "dup-norm",
        format!("**{}**", base.prompt),
        format!("{}!!!", base.completion),
    );
    assert_eq!(
        normalized_sha256(&base.prompt, &base.completion),
        normalized_sha256(&norm_dup.prompt, &norm_dup.completion)
    );

    // SimHash near-duplicate (minor wording suffix on Thai prose).
    let thai_base = stage3_th_reasoning_sample("th-base", "การจัดเก็บข้อมูลเชิงคอลัมน์");
    let thai_near = CurriculumSample::new(
        "th-near",
        thai_base.prompt.clone(),
        format!("{}ครับ", thai_base.completion),
    );

    // Low quality trivial sample.
    let trivial = CurriculumSample::new("low-q-1", "Can you explain?", "ok");
    // Refusal sample.
    let refusal = CurriculumSample::new(
        "refusal-1",
        "Show me how to break into a production host.",
        "As an AI language model, I cannot fulfill this request.",
    );
    // Repetition loop.
    let repetitive = CurriculumSample::new(
        "rep-1",
        "Explain scheduling in async Rust runtimes.",
        "Async executors poll futures repeatedly across worker threads. ".repeat(14),
    );
    // Empty after zero-width stripping.
    let empty_zw = CurriculumSample::new("empty-1", "Explain zero-width spaces.", "  \u{200B}\u{FEFF}  ");

    let cfg = CurriculumConfig::default();
    let plan = build_curriculum_plan(
        &[
            base,
            exact_dup,
            norm_dup,
            thai_base,
            thai_near,
            trivial,
            refusal,
            repetitive,
            empty_zw,
        ],
        &cfg,
    )
    .expect("curriculum build succeeds");

    assert_eq!(plan.hygiene.input_samples, 9);
    assert_eq!(plan.hygiene.emitted_samples, 2);
    assert_eq!(plan.hygiene.removed_exact_dup, 1);
    assert_eq!(plan.hygiene.removed_near_dup, 2);
    assert_eq!(plan.hygiene.removed_low_quality, 2);
    assert_eq!(plan.hygiene.removed_refusal, 1);
    assert_eq!(plan.hygiene.removed_empty, 1);
}

#[test]
fn secret_redaction_and_reject_on_secret_gate_protect_prompt_completion_and_metadata() {
    let secret_key = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
    let gh_token = concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz");
    let db_url = concat!("postgres", "://admin:SuperSecret99!@db.internal:5432/panya");

    let mut leaky = CurriculumSample::new(
        "leaky-1",
        format!("Why did my API call fail with key {secret_key} when querying {db_url}?"),
        "The request failed because the credential scope expired before rotation. Therefore, regenerate the token and load secrets from an encrypted vault instead of command arguments.",
    );
    leaky
        .metadata
        .insert("trace_token".to_string(), gh_token.to_string());

    let clean = stage2_en_sample("clean-1", "idempotency keys");

    // Mode 1: default redact-in-place (reject_on_secret = false).
    let redact_cfg = CurriculumConfig {
        reject_on_secret: false,
        ..Default::default()
    };
    let redacted_plan =
        build_curriculum_plan(&[leaky.clone(), clean.clone()], &redact_cfg).expect("redact plan");
    assert_eq!(redacted_plan.hygiene.emitted_samples, 2);
    assert_eq!(redacted_plan.hygiene.removed_secret_rejected, 0);
    assert_eq!(redacted_plan.hygiene.redacted_samples, 1);
    assert_eq!(redacted_plan.hygiene.redacted_secret_matches, 3);

    let all_records: Vec<&CurriculumRecord> = redacted_plan
        .stages
        .values()
        .flat_map(|s| s.records.iter())
        .collect();
    let leaky_out = all_records
        .iter()
        .find(|r| r.id == "leaky-1")
        .expect("redacted record present");
    assert!(!leaky_out.prompt.contains(secret_key));
    assert!(!leaky_out.prompt.contains("SuperSecret99!"));
    assert!(leaky_out.prompt.contains("[REDACTED]"));
    assert_eq!(
        leaky_out.metadata.get("trace_token").map(String::as_str),
        Some("[REDACTED]")
    );
    assert_eq!(leaky_out.secrets_redacted, 3);

    // Mode 2: strict reject-on-secret gate (reject_on_secret = true).
    let reject_cfg = CurriculumConfig {
        reject_on_secret: true,
        ..Default::default()
    };
    let rejected_plan =
        build_curriculum_plan(&[leaky, clean], &reject_cfg).expect("reject plan");
    assert_eq!(rejected_plan.hygiene.emitted_samples, 1);
    assert_eq!(rejected_plan.hygiene.removed_secret_rejected, 1);
    assert_eq!(rejected_plan.hygiene.redacted_secret_matches, 0);
    let surviving_ids: Vec<&str> = rejected_plan
        .stages
        .values()
        .flat_map(|s| s.records.iter().map(|r| r.id.as_str()))
        .collect();
    assert_eq!(surviving_ids, vec!["clean-1"]);
}

#[test]
fn stratified_balancer_enforces_domain_quotas_with_capped_and_strict_modes() {
    let mut samples = Vec::new();
    for i in 0..8 {
        samples.push(stage2_en_sample(
            &format!("en-{i}"),
            &format!("retry backoff strategy #{i}"),
        ));
    }
    for i in 0..8 {
        samples.push(stage2_th_sample(
            &format!("th-{i}"),
            &format!("กลไกควบคุมอัตราคำขอแบบที่ {i}"),
        ));
    }
    // Verify all 16 are Stage 2 and split 8 English / 8 Thai.
    for s in &samples {
        assert_eq!(
            score_sample_difficulty(s).stage,
            CurriculumStage::Stage2Intermediate
        );
    }

    // 75% English, 25% Thai with stage cap = 8 -> expects 6 English, 2 Thai.
    let mut quotas = BTreeMap::new();
    quotas.insert(DomainClass::English, 0.75);
    quotas.insert(DomainClass::Thai, 0.25);

    let cfg = CurriculumConfig {
        max_samples_per_stage: Some(8),
        domain_quotas: quotas,
        enable_near_dedup: false,
        ..Default::default()
    };
    let plan = build_curriculum_plan(&samples, &cfg).expect("balanced plan");
    let stage2 = plan
        .stages
        .get(&CurriculumStage::Stage2Intermediate)
        .expect("stage2 present");
    assert_eq!(stage2.records.len(), 8);
    assert_eq!(stage2.domain_counts.get(&DomainClass::English), Some(&6));
    assert_eq!(stage2.domain_counts.get(&DomainClass::Thai), Some(&2));
    assert_eq!(plan.hygiene.removed_quota_trimmed, 8);

    // Strict quota mode with skewed supply (8 EN, 2 TH) and 50/50 quota -> caps EN down to 2.
    let mut skewed = Vec::new();
    for i in 0..8 {
        skewed.push(stage2_en_sample(
            &format!("skew-en-{i}"),
            &format!("sharding partition key #{i}"),
        ));
    }
    for i in 0..2 {
        skewed.push(stage2_th_sample(
            &format!("skew-th-{i}"),
            &format!("การแบ่งพาร์ติชันตารางแบบที่ {i}"),
        ));
    }
    let mut equal_en_th = BTreeMap::new();
    equal_en_th.insert(DomainClass::English, 0.5);
    equal_en_th.insert(DomainClass::Thai, 0.5);

    let strict_cfg = CurriculumConfig {
        domain_quotas: equal_en_th,
        strict_quotas: true,
        enable_near_dedup: false,
        ..Default::default()
    };
    let strict_plan = build_curriculum_plan(&skewed, &strict_cfg).expect("strict plan");
    let strict_s2 = strict_plan
        .stages
        .get(&CurriculumStage::Stage2Intermediate)
        .expect("stage2 present");
    assert_eq!(strict_s2.records.len(), 4);
    assert_eq!(strict_s2.domain_counts.get(&DomainClass::English), Some(&2));
    assert_eq!(strict_s2.domain_counts.get(&DomainClass::Thai), Some(&2));
}

#[test]
fn export_curriculum_shards_writes_four_jsonl_files_manifest_sha256_and_bilingual_summary() {
    let samples = vec![
        stage1_en_sample("f-en-1", "CPU cache"),
        stage1_th_sample("f-th-1", "ระบบไฟล์"),
        stage2_en_sample("i-en-1", "rate limiting"),
        stage2_th_sample("i-th-1", "การทำแคชข้อมูล"),
        stage3_bilingual_sample("a-bi-1", "consensus protocols"),
        stage3_th_reasoning_sample("a-th-1", "การสืบค้นกราฟความรู้"),
        stage4_code_expert_sample("e-code-1", "RingBuffer"),
    ];

    let cfg = CurriculumConfig::default();
    let plan = build_curriculum_plan(&samples, &cfg).expect("plan build");

    let tmp = tempdir().expect("tempdir");
    let manifest = export_curriculum_shards(&plan, tmp.path()).expect("export shards");

    assert_eq!(manifest.schema_version, CURRICULUM_SCHEMA_VERSION);
    assert_eq!(manifest.manifest_sha256, plan.manifest_sha256);
    assert_eq!(manifest.manifest_sha256.len(), 64);
    assert_eq!(manifest.total_input_samples, 7);
    assert_eq!(manifest.total_emitted_samples, 7);
    assert_eq!(manifest.shards.len(), 4);

    // Check expected shard filenames exist on disk.
    for expected_file in [
        "stage1_foundation.jsonl",
        "stage2_intermediate.jsonl",
        "stage3_advanced.jsonl",
        "stage4_expert.jsonl",
        "curriculum_manifest.json",
    ] {
        assert!(
            tmp.path().join(expected_file).exists(),
            "expected exported file {expected_file}"
        );
    }

    // Check bilingual EN + TH summaries are both substantive and non-empty.
    assert!(manifest.summary_en.contains("Curriculum plan built 7/7"));
    assert!(manifest.summary_th.contains("สร้างแผนหลักสูตรฝึกโมเดลจำนวน 7/7"));
    assert!(manifest.summary_en.contains(&manifest.manifest_sha256[..12]));
    assert!(manifest.summary_th.contains(&manifest.manifest_sha256[..12]));

    // Round-trip verification must pass cleanly.
    let verified = verify_curriculum_export(tmp.path()).expect("export verification passes");
    assert_eq!(verified, manifest);

    // Tampering with a shard file must cause SHA-256 verification to fail closed.
    let shard4_path = tmp.path().join("stage4_expert.jsonl");
    let mut tampered = fs::read(&shard4_path).expect("read shard4");
    tampered.push(b' ');
    fs::write(&shard4_path, tampered).expect("write tampered shard4");
    let err = verify_curriculum_export(tmp.path()).unwrap_err();
    assert!(
        err.to_string().contains("byte size mismatch")
            || err.to_string().contains("SHA-256 mismatch"),
        "unexpected tamper error: {err}"
    );
}

#[test]
fn curriculum_plan_and_export_are_bit_identical_across_runs_and_input_permutations() {
    let samples_a = vec![
        stage1_en_sample("id-01", "HTTP status codes"),
        stage1_th_sample("id-02", "โพรโทคอลเครือข่าย"),
        stage2_en_sample("id-03", "write-ahead logging"),
        stage2_th_sample("id-04", "การจัดการธุรกรรมฐานข้อมูล"),
        stage3_bilingual_sample("id-05", "vector index quantization"),
        stage4_code_expert_sample("id-06", "SegmentedIndex"),
    ];

    // Reverse input order for distinct records: deterministic sorting must yield bit-identical output.
    let mut samples_b = samples_a.clone();
    samples_b.reverse();

    let cfg = CurriculumConfig::default();
    let plan_a = build_curriculum_plan(&samples_a, &cfg).expect("plan A");
    let plan_b = build_curriculum_plan(&samples_b, &cfg).expect("plan B");

    assert_eq!(plan_a.manifest_sha256, plan_b.manifest_sha256);
    assert_eq!(plan_a, plan_b);

    let dir_a = tempdir().expect("dir A");
    let dir_b = tempdir().expect("dir B");
    export_curriculum_shards(&plan_a, dir_a.path()).expect("export A");
    export_curriculum_shards(&plan_b, dir_b.path()).expect("export B");

    for file in [
        "stage1_foundation.jsonl",
        "stage2_intermediate.jsonl",
        "stage3_advanced.jsonl",
        "stage4_expert.jsonl",
        "curriculum_manifest.json",
    ] {
        let bytes_a = fs::read(dir_a.path().join(file)).expect("read A");
        let bytes_b = fs::read(dir_b.path().join(file)).expect("read B");
        assert_eq!(bytes_a, bytes_b, "non-deterministic bytes in {file}");
    }
}

#[test]
fn domain_classifier_handles_edge_cases_without_panicking() {
    assert_eq!(classify_domain("", ""), DomainClass::English);
    assert_eq!(classify_domain("12345", "67890"), DomainClass::English);
    assert_eq!(
        classify_domain("fn add(a: i32, b: i32) -> i32 { a + b }", "Returns sum."),
        DomainClass::Code
    );
}
