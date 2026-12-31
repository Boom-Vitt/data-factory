//! Integration tests for Phase 63 (Pure Rust Thai-English Compound & Technical Tokenizer v2)
//! and Phase 64 (Dynamic Synonym & Domain Glossary Auto-Expansion).

use panyaforge::config::StorePaths;
use panyaforge::rag::glossary_expand::{
    builtin_glossary, expand_query_from_store_scoped, expand_query_with_glossary, glossary_path,
    load_glossary, mine_glossary_candidates, mine_glossary_candidates_scoped, save_glossary,
    upsert_custom_entry_scoped, GlossaryEntry, GlossaryExpandConfig, GlossaryProvenance,
    GlossaryStore,
};
use panyaforge::rag::thai_morph::{
    builtin_thai_lexicon_len, is_builtin_thai_word, is_stealth_char, normalize_thai_en_text,
    segment_thai_en, segment_thai_en_with_extra_lexicon, MorphTokenKind,
};
use tempfile::tempdir;

#[test]
fn phase63_builtin_thai_lexicon_and_compound_dp_segmentation() {
    assert!(
        builtin_thai_lexicon_len() >= 150,
        "curated Thai lexicon must have at least 150 words"
    );
    for core in [
        "ระบบ",
        "ความจำ",
        "ฐานข้อมูล",
        "ทดสอบ",
        "แก้ไข",
        "ปัญหา",
        "ค้นหา",
        "เชื่อมต่อ",
        "สรุป",
        "โมเดล",
        "ไฟล์",
        "ข้อผิดพลาด",
        "ประสิทธิภาพ",
        "ความปลอดภัย",
        "คอมไพล์",
        "เครือข่าย",
    ] {
        assert!(is_builtin_thai_word(core), "missing word {core}");
    }

    let text = "ตรวจสอบข้อผิดพลาดในการเชื่อมต่อฐานข้อมูลและสรุปประสิทธิภาพเครือข่าย";
    let tokens = segment_thai_en(text);
    let words: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
    assert_eq!(
        words,
        vec![
            "ตรวจสอบ",
            "ข้อผิดพลาด",
            "ใน",
            "การเชื่อมต่อ",
            "ฐานข้อมูล",
            "และ",
            "สรุป",
            "ประสิทธิภาพ",
            "เครือข่าย",
        ]
    );
    for tok in &tokens {
        assert_eq!(tok.kind, MorphTokenKind::ThaiWord);
        assert_eq!(&text[tok.byte_start..tok.byte_end], tok.text);
    }
}

#[test]
fn phase63_thai_english_code_switch_and_code_identifier_preservation() {
    let input1 = "รันcargo testไม่ผ่าน";
    let toks1 = segment_thai_en(input1);
    let texts1: Vec<&str> = toks1.iter().map(|t| t.text.as_str()).collect();
    assert_eq!(texts1, vec!["รัน", "cargo", "test", "ไม่", "ผ่าน"]);
    assert_eq!(
        toks1.iter().map(|t| t.kind).collect::<Vec<_>>(),
        vec![
            MorphTokenKind::ThaiWord,
            MorphTokenKind::EnglishWord,
            MorphTokenKind::EnglishWord,
            MorphTokenKind::ThaiWord,
            MorphTokenKind::ThaiWord,
        ]
    );

    let input2 = "แก้bugในsrc/ui.rs";
    let toks2 = segment_thai_en(input2);
    let texts2: Vec<&str> = toks2.iter().map(|t| t.text.as_str()).collect();
    assert_eq!(texts2, vec!["แก้", "bug", "ใน", "src/ui.rs"]);
    assert_eq!(toks2[0].kind, MorphTokenKind::ThaiWord);
    assert_eq!(toks2[1].kind, MorphTokenKind::EnglishWord);
    assert_eq!(toks2[2].kind, MorphTokenKind::ThaiWord);
    assert_eq!(toks2[3].kind, MorphTokenKind::CodeIdentifier);
    for tok in &toks2 {
        assert_eq!(&input2[tok.byte_start..tok.byte_end], tok.text);
    }

    let input3 = "คอมไพล์ ./src/rag/thai_morph.rs ด้วย MorphToken และ crate::rag::thai_morph (c++, c#, .net) รอบที่ 42 ค่า 0.65";
    let toks3 = segment_thai_en(input3);
    let kind_of = |w: &str| {
        toks3
            .iter()
            .find(|t| t.text == w)
            .map(|t| t.kind)
            .unwrap_or_else(|| panic!("missing token {w:?} in {toks3:?}"))
    };
    assert_eq!(kind_of("คอมไพล์"), MorphTokenKind::ThaiWord);
    assert_eq!(
        kind_of("./src/rag/thai_morph.rs"),
        MorphTokenKind::CodeIdentifier
    );
    assert_eq!(kind_of("MorphToken"), MorphTokenKind::CodeIdentifier);
    assert_eq!(
        kind_of("crate::rag::thai_morph"),
        MorphTokenKind::CodeIdentifier
    );
    assert_eq!(kind_of("c++"), MorphTokenKind::CodeIdentifier);
    assert_eq!(kind_of("c#"), MorphTokenKind::CodeIdentifier);
    assert_eq!(kind_of(".net"), MorphTokenKind::CodeIdentifier);
    assert_eq!(kind_of("42"), MorphTokenKind::Number);
    assert_eq!(kind_of("0.65"), MorphTokenKind::Number);
}

#[test]
fn phase63_oov_syllable_fallback_mixed_compounds_and_extra_lexicon() {
    // OOV Thai words segment cleanly via syllable-aware rules without splitting combining marks.
    let oov = "โดเมนคาปูชิโน่";
    let oov_toks = segment_thai_en(oov);
    let oov_words: Vec<&str> = oov_toks.iter().map(|t| t.text.as_str()).collect();
    assert_eq!(oov_words, vec!["โด", "เมน", "คา", "ปู", "ชิ", "โน่"]);

    // Extra domain lexicon overrides OOV splitting cleanly.
    let custom_toks = segment_thai_en_with_extra_lexicon("ติดตั้งโดเมนใหม่", &["โดเมน"]);
    let custom_words: Vec<&str> = custom_toks.iter().map(|t| t.text.as_str()).collect();
    assert_eq!(custom_words, vec!["ติดตั้ง", "โดเมน", "ใหม่"]);

    // Explicit hyphen/underscore mixed Thai-English compounds classify as MixedCompound.
    let mixed = "ทดสอบ โมเดล-v2 กับ ระบบ_RAG และ k8s-คลัสเตอร์";
    let mixed_toks = segment_thai_en(mixed);
    for expected in ["โมเดล-v2", "ระบบ_RAG", "k8s-คลัสเตอร์"] {
        let tok = mixed_toks
            .iter()
            .find(|t| t.text == expected)
            .unwrap_or_else(|| panic!("missing mixed compound {expected}"));
        assert_eq!(tok.kind, MorphTokenKind::MixedCompound);
        assert_eq!(&mixed[tok.byte_start..tok.byte_end], expected);
    }
}

#[test]
fn phase63_zwsp_bidi_combining_marks_and_utf8_boundary_safety() {
    // Embedded BOM, ZWSP, BiDi RLO/LRI/PDI, decomposed Sara Am (both plain and toned),
    // and NFD Latin accented character.
    let tricky = "\u{FEFF}ระ\u{200B}บบ\u{202E}ความจำ\u{2066}ระยะสั้น\u{2069} ค\u{0E4D}\u{0E32} น\u{0E4D}\u{0E49}\u{0E32} cafe\u{0301} src/\u{200B}ui.rs";
    let toks = segment_thai_en(tricky);
    let words: Vec<&str> = toks.iter().map(|t| t.text.as_str()).collect();
    assert_eq!(
        words,
        vec!["ระบบ", "ความจำระยะสั้น", "คำ", "น้ำ", "café", "src/ui.rs"]
    );
    for tok in &toks {
        assert!(tricky.is_char_boundary(tok.byte_start));
        assert!(tricky.is_char_boundary(tok.byte_end));
        assert!(tok.byte_start <= tok.byte_end);
        assert!(tok.byte_end <= tricky.len());
        assert!(!tok.text.chars().any(is_stealth_char));
    }

    // Extreme stacked combining marks + orphaned leading combining mark never panic.
    let mut pathological = String::from("\u{0E48}\u{0E31}ก");
    for _ in 0..500 {
        pathological.push('\u{0E48}');
    }
    pathological.push_str("\u{200B}ฐานข้อมูล\u{202E}rust");
    let ptoks = segment_thai_en(&pathological);
    assert!(ptoks.iter().any(|t| t.text == "ฐานข้อมูล"));
    assert!(ptoks.iter().any(|t| t.text == "rust"));
    for tok in &ptoks {
        assert!(pathological.is_char_boundary(tok.byte_start));
        assert!(pathological.is_char_boundary(tok.byte_end));
    }

    // Normalization idempotence & determinism.
    let n1 = normalize_thai_en_text(tricky);
    let n2 = normalize_thai_en_text(&n1);
    assert_eq!(n1, n2);
    assert_eq!(segment_thai_en(tricky), segment_thai_en(tricky));
}

#[test]
fn phase64_builtin_glossary_bidirectional_expansion_and_hop_decay() {
    assert!(
        builtin_glossary().len() >= 30,
        "built-in glossary should include rich bilingual technical entries"
    );

    let cfg = GlossaryExpandConfig {
        max_expansions: 24,
        original_weight: 1.0,
        hop_decay: 0.65,
        max_hops: 1,
        include_builtin: true,
    };

    // English acronym -> English full + Thai gloss.
    let pairs = [
        ("k8s", "kubernetes"),
        ("pg", "postgresql"),
        ("pg", "ฐานข้อมูล"),
        ("auth", "authentication"),
        ("auth", "ยืนยันตัวตน"),
        ("llm", "โมเดลภาษา"),
        ("rag", "ค้นคืนข้อมูล"),
        ("ci", "continuous integration"),
        ("pr", "pull request"),
    ];
    for (query, expected_alias) in pairs {
        let res = expand_query_with_glossary(query, &[], &cfg, None, None).expect("expand ok");
        let hit = res
            .expanded_terms
            .iter()
            .find(|e| e.term == expected_alias)
            .unwrap_or_else(|| {
                panic!(
                    "expected {query:?} to expand to {expected_alias:?}, got {:?}",
                    res.expanded_terms
                )
            });
        assert_eq!(hit.hop, 1);
        assert!((hit.weight - 0.65).abs() < 1e-9);
        assert_eq!(hit.provenance, GlossaryProvenance::Builtin);
    }

    // Reverse direction: Thai -> English acronym/term.
    let th_res = expand_query_with_glossary("ค้นคืนข้อมูล โมเดลภาษา ยืนยันตัวตน", &[], &cfg, None, None)
        .expect("thai query expand");
    let th_terms: Vec<&str> = th_res
        .expanded_terms
        .iter()
        .map(|e| e.term.as_str())
        .collect();
    assert!(th_terms.contains(&"rag"));
    assert!(th_terms.contains(&"llm"));
    assert!(th_terms.contains(&"auth"));
    assert!(th_terms.contains(&"authentication"));

    // Multi-hop decay: custom chain `myterm` <-> `bridge` <-> `faralias` (hop 1 = 0.65, hop 2 = 0.4225).
    let chain = vec![
        GlossaryEntry {
            canonical: "myterm".to_string(),
            aliases: vec!["bridge".to_string()],
            provenance: GlossaryProvenance::UserCustom,
            scope: None,
            confidence: 1.0,
            description_en: None,
            description_th: None,
        },
        GlossaryEntry {
            canonical: "bridge".to_string(),
            aliases: vec!["faralias".to_string()],
            provenance: GlossaryProvenance::Mined,
            scope: None,
            confidence: 0.9,
            description_en: None,
            description_th: None,
        },
    ];
    let hop2_cfg = GlossaryExpandConfig {
        max_expansions: 10,
        original_weight: 1.0,
        hop_decay: 0.65,
        max_hops: 2,
        include_builtin: false,
    };
    let hop2_res =
        expand_query_with_glossary("myterm", &chain, &hop2_cfg, None, None).expect("2-hop ok");
    let hop1 = hop2_res
        .expanded_terms
        .iter()
        .find(|e| e.term == "bridge")
        .expect("hop 1 bridge");
    let hop2 = hop2_res
        .expanded_terms
        .iter()
        .find(|e| e.term == "faralias")
        .expect("hop 2 faralias");
    assert_eq!(hop1.hop, 1);
    assert!((hop1.weight - 0.65).abs() < 1e-9);
    assert_eq!(hop1.provenance, GlossaryProvenance::UserCustom);
    assert_eq!(hop2.hop, 2);
    assert!((hop2.weight - 0.4225).abs() < 1e-9);
    assert_eq!(hop2.provenance, GlossaryProvenance::Mined);
}

#[test]
fn phase64_corpus_auto_mining_handles_bilingual_inline_defs_and_rejects_noise_and_secrets() {
    let corpus = [
        "Our service uses Foo Bar (FB) for request routing.",
        "API = Application Programming Interface",
        "ระบบนี้ใช้ ความจำระยะสั้น (working memory) และ working memory (ความจำระยะสั้น)",
        "We also study Retrieval-Augmented Generation (RAG) and Kubernetes (K8s).",
        "RAG คือ ระบบค้นคืนข้อมูล",
        // Noise that must NOT be mined:
        "let timeout = 30; const retries = 5;",
        "We deployed today (see details) and tested (e.g. local).",
        // Secrets that MUST be redacted and rejected:
        concat!("API_SECRET = sk-", "proj-abcdefghijklmnopqrstuvwxyz123456"),
        concat!("Secret Key (SK) ghp", "_1234567890abcdefghijklmnopqrstuvwxyz"),
    ];

    let mined = mine_glossary_candidates(&corpus);
    assert_eq!(
        mined,
        mine_glossary_candidates(&corpus),
        "mining must be deterministic"
    );

    let has_pair = |a: &str, b: &str| {
        mined.iter().any(|e| {
            e.provenance == GlossaryProvenance::Mined
                && ((e.canonical == a && e.aliases.iter().any(|x| x == b))
                    || (e.canonical == b && e.aliases.iter().any(|x| x == a)))
        })
    };

    assert!(has_pair("foo bar", "fb"), "expected Foo Bar (FB): {mined:?}");
    assert!(
        has_pair("application programming interface", "api"),
        "expected API = Application Programming Interface: {mined:?}"
    );
    assert!(
        has_pair("ความจำระยะสั้น", "working memory"),
        "expected bilingual gloss: {mined:?}"
    );
    assert!(
        has_pair("retrieval-augmented generation", "rag")
            || has_pair("retrieval augmented generation", "rag"),
        "expected RAG parenthetical: {mined:?}"
    );
    assert!(has_pair("kubernetes", "k8s"), "expected K8s numeronym");
    assert!(
        has_pair("ระบบค้นคืนข้อมูล", "rag"),
        "expected Thai คือ gloss"
    );

    // Ensure noise and secrets are absent.
    for entry in &mined {
        assert_ne!(entry.canonical, "timeout");
        assert_ne!(entry.canonical, "retries");
        assert_ne!(entry.canonical, "see details");
        assert!(!entry.canonical.contains("sk-"));
        assert!(!entry.canonical.contains("ghp_"));
        assert!(!entry.canonical.contains("redacted"));
        for alias in &entry.aliases {
            assert!(!alias.contains("sk-"));
            assert!(!alias.contains("ghp_"));
            assert!(!alias.contains("redacted"));
        }
    }

    // Mined candidates expand queries with `Mined` provenance.
    let cfg = GlossaryExpandConfig {
        include_builtin: false,
        ..GlossaryExpandConfig::default()
    };
    let expanded = expand_query_with_glossary("FB", &mined, &cfg, None, None).expect("expand FB");
    let fb_hit = expanded
        .expanded_terms
        .iter()
        .find(|e| e.term == "foo bar")
        .expect("FB expands to foo bar");
    assert_eq!(fb_hit.provenance, GlossaryProvenance::Mined);
}

#[test]
fn phase64_drift_cap_secret_redaction_persistence_and_fail_closed_scope_isolation() {
    let dir = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure dirs");

    // Empty store loads cleanly when glossary.json does not exist yet.
    assert!(!glossary_path(&paths).exists());
    let empty = load_glossary(&paths).expect("load missing glossary");
    assert!(empty.entries.is_empty());

    // Scoped mining tags entries with validated scope and fails closed on unauthorized scope.
    let alpha_scopes = vec!["alpha".to_string()];
    let beta_scopes = vec!["beta".to_string()];
    let mined_alpha = mine_glossary_candidates_scoped(
        &["Quantum Vault (QV) stores encrypted notes."],
        Some("alpha"),
        Some(&alpha_scopes),
    )
    .expect("scoped mine alpha");
    assert_eq!(mined_alpha.len(), 1);
    assert_eq!(mined_alpha[0].scope.as_deref(), Some("alpha"));

    assert!(
        mine_glossary_candidates_scoped(
            &["Quantum Vault (QV)"],
            Some("beta"),
            Some(&alpha_scopes),
        )
        .is_err(),
        "mining into unauthorized scope must fail closed"
    );

    // Save custom & mined entries into `<store>/brain/glossary.json`.
    let custom_alpha = GlossaryEntry {
        canonical: "panya_codename".to_string(),
        aliases: vec!["โครงการอัลฟา".to_string(), "alpha-secret-term".to_string()],
        provenance: GlossaryProvenance::UserCustom,
        scope: Some("alpha".to_string()),
        confidence: 1.0,
        description_en: Some("Alpha namespace codename".to_string()),
        description_th: Some("รหัสโครงการเฉพาะขอบเขตอัลฟา".to_string()),
    };
    let custom_beta = GlossaryEntry {
        canonical: "panya_codename".to_string(),
        aliases: vec!["โครงการเบตา".to_string(), "beta-secret-term".to_string()],
        provenance: GlossaryProvenance::UserCustom,
        scope: Some("beta".to_string()),
        confidence: 1.0,
        description_en: Some("Beta namespace codename".to_string()),
        description_th: None,
    };
    let owner_global = GlossaryEntry {
        canonical: "panya_codename".to_string(),
        aliases: vec!["owner-only-alias".to_string()],
        provenance: GlossaryProvenance::UserCustom,
        scope: None,
        confidence: 1.0,
        description_en: None,
        description_th: None,
    };

    upsert_custom_entry_scoped(&paths, custom_alpha, Some("alpha"), Some(&alpha_scopes))
        .expect("alpha guest writes into alpha");
    upsert_custom_entry_scoped(&paths, custom_beta, Some("beta"), Some(&beta_scopes))
        .expect("beta guest writes into beta");
    upsert_custom_entry_scoped(&paths, owner_global, None, None)
        .expect("unrestricted owner writes unscoped entry");
    for entry in mined_alpha {
        upsert_custom_entry_scoped(&paths, entry, Some("alpha"), Some(&alpha_scopes))
            .expect("persist mined alpha");
    }

    assert!(glossary_path(&paths).exists());
    let persisted = load_glossary(&paths).expect("reload persisted glossary");
    assert_eq!(persisted.entries.len(), 4);

    // Scoped guest cannot write into another scope, nor write a secret as a glossary term.
    let unauthorized_write = GlossaryEntry {
        canonical: "hack".to_string(),
        aliases: vec!["leak".to_string()],
        provenance: GlossaryProvenance::UserCustom,
        scope: Some("beta".to_string()),
        confidence: 1.0,
        description_en: None,
        description_th: None,
    };
    assert!(
        upsert_custom_entry_scoped(&paths, unauthorized_write, Some("beta"), Some(&alpha_scopes))
            .is_err()
    );

    let secret_entry = GlossaryEntry {
        canonical: concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456").to_string(),
        aliases: vec!["openai".to_string()],
        provenance: GlossaryProvenance::UserCustom,
        scope: Some("alpha".to_string()),
        confidence: 1.0,
        description_en: None,
        description_th: None,
    };
    assert!(
        upsert_custom_entry_scoped(&paths, secret_entry, Some("alpha"), Some(&alpha_scopes))
            .is_err(),
        "secret canonical term must be rejected"
    );

    // Alpha guest query sees ONLY alpha custom + mined + builtin; never beta or owner-unscoped.
    let cfg = GlossaryExpandConfig {
        max_expansions: 10,
        ..GlossaryExpandConfig::default()
    };
    let alpha_res = expand_query_from_store_scoped(
        &paths,
        "panya_codename QV",
        &cfg,
        None,
        Some(&alpha_scopes),
    )
    .expect("alpha scoped query");
    let alpha_terms: Vec<&str> = alpha_res
        .expanded_terms
        .iter()
        .map(|e| e.term.as_str())
        .collect();
    assert!(alpha_terms.contains(&"alpha-secret-term"));
    assert!(alpha_terms.contains(&"โครงการอัลฟา"));
    assert!(alpha_terms.contains(&"quantum vault"));
    assert!(!alpha_terms.contains(&"beta-secret-term"));
    assert!(!alpha_terms.contains(&"โครงการเบตา"));
    assert!(!alpha_terms.contains(&"owner-only-alias"));

    // Fail-closed checks: cross-scope, empty allowlist, traversal, wildcard, BiDi spoof.
    assert!(
        expand_query_from_store_scoped(&paths, "panya_codename", &cfg, Some("beta"), Some(&alpha_scopes))
            .is_err()
    );
    let empty_scopes: Vec<String> = Vec::new();
    assert!(
        expand_query_from_store_scoped(&paths, "panya_codename", &cfg, None, Some(&empty_scopes))
            .is_err()
    );
    for bad_scope in ["../beta", "alpha*", "alpha\u{202E}beta"] {
        assert!(
            expand_query_from_store_scoped(&paths, "panya_codename", &cfg, Some(bad_scope), Some(&alpha_scopes))
                .is_err(),
            "malicious scope {bad_scope:?} must fail closed"
        );
    }

    // Secret redaction in query expansion (DB DSN + API key).
    let secret_query = concat!(
        "แก้authในpg postgres",
        "://admin:TopSecret99!@db.internal:5432/prod sk-",
        "proj-abcdefghijklmnopqrstuvwxyz123456"
    );
    let redacted_res =
        expand_query_from_store_scoped(&paths, secret_query, &cfg, None, Some(&alpha_scopes))
            .expect("secret query safely redacted");
    assert_eq!(redacted_res.redacted_secret_count, 2);
    assert!(!redacted_res.redacted_query.contains("TopSecret99!"));
    assert!(!redacted_res.redacted_query.contains("sk-proj-"));
    for term in &redacted_res.all_terms {
        assert!(!term.term.contains("TopSecret99!"));
        assert!(!term.term.contains("sk-proj-"));
    }
    assert!(redacted_res
        .expanded_terms
        .iter()
        .any(|e| e.term == "authentication"));
    assert!(redacted_res
        .expanded_terms
        .iter()
        .any(|e| e.term == "postgresql"));

    // Strict drift cap enforcement (including cap = 0 and cap = 3).
    let zero_cap = GlossaryExpandConfig {
        max_expansions: 0,
        ..GlossaryExpandConfig::default()
    };
    let z_res = expand_query_with_glossary("k8s pg auth", &[], &zero_cap, None, None)
        .expect("zero cap");
    assert!(z_res.expanded_terms.is_empty());
    assert!(z_res.truncated_by_drift_cap);

    let cap3 = GlossaryExpandConfig {
        max_expansions: 3,
        ..GlossaryExpandConfig::default()
    };
    let c3_res = expand_query_with_glossary("k8s pg auth llm rag ci pr", &[], &cap3, None, None)
        .expect("cap 3");
    assert_eq!(c3_res.expanded_terms.len(), 3);
    assert!(c3_res.truncated_by_drift_cap);

    // Deterministic persistence roundtrip via save_glossary.
    save_glossary(&paths, &GlossaryStore::default()).expect("clear glossary");
    assert!(load_glossary(&paths).expect("reloaded empty").entries.is_empty());
}
