//! Zero-LLM Synonymy Edge Builder for PanyaForge's HippoRAG v2 Dual-Graph.
//!
//! Discovers undirected canonicalized synonymy links (`phrase_a < phrase_b`)
//! across four complementary signals:
//! 1. Curated bilingual EN <-> TH technical lexicon (`lexicon_bilingual`, 0.90)
//! 2. Curated acronym/alias table + dynamic initialisms (`acronym`, 0.92)
//! 3. Inverted-index character 3-gram cosine similarity (`char_ngram`, >= 0.58)
//! 4. Inverted-index normalized token overlap (`token_overlap`, >= 0.50)

use super::types::{
    HippoPhraseNode, HippoSynonymEdge, MAX_HIPPO_SYNONYM_EDGES, MAX_SYNONYMS_PER_PHRASE,
};
use std::cmp::Ordering;
use std::collections::HashMap;

const LEXICON_BILINGUAL_SIM: f64 = 0.90;
const ACRONYM_SIM: f64 = 0.92;
const CHAR_NGRAM_THRESHOLD: f64 = 0.58;
const TOKEN_OVERLAP_THRESHOLD: f64 = 0.50;

/// Skip ultra-common 3-grams / tokens / buckets appearing in more than 128 phrases
/// so candidate generation stays O(N log N) and never degrades to O(N^2).
const MAX_POSTINGS_PER_KEY: usize = 128;

/// Curated bilingual EN <-> TH technical vocabulary for AI, systems engineering,
/// and second-brain knowledge management (48 bidirectional concept groups).
const BILINGUAL_LEXICON: &[(&[&str], &[&str])] = &[
    (&["database", "databases"], &["ฐานข้อมูล"]),
    (&["memory", "memories"], &["หน่วยความจำ", "ความจำ"]),
    (&["token", "tokens"], &["โทเคน", "โทเค็น"]),
    (
        &["permission", "permissions"],
        &["สิทธิ์", "สิทธิ", "สิทธิ์การเข้าถึง"],
    ),
    (&["latency"], &["ความหน่วง", "ค่าความหน่วง"]),
    (&["graph", "graphs"], &["กราฟ"]),
    (&["search", "searching"], &["ค้นหา", "การค้นหา"]),
    (
        &["verify", "verification", "verified"],
        &["ยืนยัน", "การยืนยัน", "ตรวจสอบยืนยัน"],
    ),
    (&["decision", "decisions"], &["ตัดสินใจ", "การตัดสินใจ"]),
    (
        &["migrate", "migration"],
        &["ย้ายระบบ", "การย้ายระบบ", "ไมเกรต"],
    ),
    (&["cache", "caching"], &["แคช"]),
    (&["vector", "vectors"], &["เวกเตอร์"]),
    (&["security"], &["ความปลอดภัย", "ความมั่นคงปลอดภัย"]),
    (&["server", "servers"], &["เซิร์ฟเวอร์"]),
    (&["backup", "backups"], &["สำรองข้อมูล", "การสำรองข้อมูล"]),
    (
        &["workflow", "workflows"],
        &["เวิร์กโฟลว์", "ขั้นตอนการทำงาน"],
    ),
    (
        &["benchmark", "benchmarks"],
        &["เบนช์มาร์ก", "การวัดประสิทธิภาพ"],
    ),
    (
        &["sync", "synchronize", "synchronization"],
        &["ซิงก์", "ซิงค์", "การซิงก์"],
    ),
    (
        &["embedding", "embeddings"],
        &["เอ็มเบ็ดดิง", "เอ็มเบดดิง"],
    ),
    (
        &[
            "finetune",
            "fine-tune",
            "fine tune",
            "finetuning",
            "fine-tuning",
        ],
        &["ไฟน์จูน", "การไฟน์จูน"],
    ),
    (&["proxy", "proxies"], &["พร็อกซี", "พร็อกซี่"]),
    (&["citation", "citations"], &["อ้างอิง", "การอ้างอิง"]),
    (
        &["contradiction", "contradictions"],
        &["ความขัดแย้ง", "ข้อขัดแย้ง"],
    ),
    (&["policy", "policies"], &["นโยบาย"]),
    (
        &["deploy", "deployment"],
        &["ดีพลอย", "การดีพลอย", "การปรับใช้"],
    ),
    (&["knowledge graph"], &["กราฟความรู้"]),
    (&["vector database"], &["ฐานข้อมูลเวกเตอร์"]),
    (&["model", "models"], &["โมเดล"]),
    (&["index", "indexing"], &["ดัชนี", "อินเด็กซ์"]),
    (&["document", "documents"], &["เอกสาร"]),
    (&["cluster", "clusters"], &["คลัสเตอร์"]),
    (&["architecture"], &["สถาปัตยกรรม"]),
    (&["pipeline", "pipelines"], &["ไปป์ไลน์"]),
    (&["checkpoint", "checkpoints"], &["เช็กพอยต์", "จุดบันทึก"]),
    (&["dataset", "datasets"], &["ชุดข้อมูล"]),
    (&["inference"], &["การอนุมาน", "อินเฟอเรนซ์"]),
    (
        &["quantization", "quantize"],
        &["ควอนไทซ์", "การลดขนาดโมเดล"],
    ),
    (&["agent", "agents"], &["เอเจนต์"]),
    (&["context"], &["บริบท"]),
    (&["retrieval", "retrieve"], &["การดึงข้อมูล", "การค้นคืน"]),
    (&["encryption", "encrypt"], &["การเข้ารหัส", "เข้ารหัส"]),
    (
        &["authentication", "auth"],
        &["การยืนยันตัวตน", "ยืนยันตัวตน"],
    ),
    (&["schema", "schemas"], &["สคีมา", "โครงสร้างข้อมูล"]),
    (&["monitoring", "monitor"], &["การเฝ้าระวัง", "มอนิเตอร์"]),
    (&["throughput"], &["ปริมาณงาน", "ทรูพุต"]),
    (&["knowledge"], &["ความรู้", "องค์ความรู้"]),
    (&["summary", "summarize"], &["สรุป", "บทสรุป"]),
    (&["audit", "auditing"], &["การตรวจสอบ", "ออดิต"]),
];

/// Curated acronyms and known technology alias equivalence groups.
const ACRONYM_ALIAS_GROUPS: &[&[&str]] = &[
    &["postgresql", "postgres", "pg", "psql"],
    &["duckdb", "duck-db", "duck db"],
    &["ppr", "personalized pagerank", "personalized page rank"],
    &[
        "adr",
        "architecture decision record",
        "architectural decision record",
    ],
    &[
        "scc",
        "strongly connected components",
        "strongly connected component",
    ],
    &[
        "crdt",
        "conflict-free replicated data type",
        "conflict free replicated data type",
    ],
    &["lww", "last-write-wins", "last write wins"],
    &["fts", "full-text search", "full text search"],
    &["tls", "transport layer security"],
    &["mcp", "model context protocol"],
    &[
        "rag",
        "retrieval augmented generation",
        "retrieval-augmented generation",
    ],
    &["llm", "large language model", "large language models"],
    &["kg", "knowledge graph", "knowledge graphs"],
    &["vllm", "v-llm", "v llm"],
    &[
        "trt",
        "tensorrt",
        "tensorrt-llm",
        "tensorrt llm",
        "trt-llm",
        "trtllm",
    ],
    &["sglang", "sg-lang", "sg lang"],
    &["hf", "huggingface", "hugging face", "hugging-face"],
    &["k8s", "kubernetes"],
    &["ts", "typescript"],
    &["js", "javascript"],
    &["py", "python"],
    &["rs", "rust"],
    &["db", "database", "databases"],
    &["auth", "authentication"],
    &[
        "ssrf",
        "server-side request forgery",
        "server side request forgery",
    ],
    &["xss", "cross-site scripting", "cross site scripting"],
    &[
        "csrf",
        "cross-site request forgery",
        "cross site request forgery",
    ],
    &[
        "rbac",
        "role-based access control",
        "role based access control",
    ],
    &[
        "abac",
        "attribute-based access control",
        "attribute based access control",
    ],
    &["sql", "structured query language"],
    &["api", "application programming interface"],
    &["grpc", "google remote procedure call"],
    &["http", "hypertext transfer protocol"],
    &["ci", "continuous integration"],
    &["cd", "continuous deployment", "continuous delivery"],
    &["gpu", "graphics processing unit"],
    &["tpu", "tensor processing unit"],
    &["kv", "key-value", "key value"],
    &["rrf", "reciprocal rank fusion"],
    &["hnsw", "hierarchical navigable small world"],
    &["lora", "low-rank adaptation", "low rank adaptation"],
    &[
        "qlora",
        "quantized low-rank adaptation",
        "quantized low rank adaptation",
    ],
    &["rlhf", "reinforcement learning from human feedback"],
    &["dpo", "direct preference optimization"],
    &["moe", "mixture of experts"],
    &[
        "wal",
        "write-ahead log",
        "write ahead log",
        "write-ahead logging",
    ],
    &["openie", "oie", "open information extraction"],
    &["ner", "named entity recognition"],
    &["idf", "inverse document frequency"],
    &["tfidf", "tf-idf", "term frequency inverse document frequency"],
];

/// Builds undirected canonicalized synonymy edges (`phrase_a < phrase_b`) across
/// bilingual lexicon, acronym/alias tables + dynamic initialisms, character 3-gram
/// cosine similarity, and normalized multi-token overlap.
pub fn build_synonymy_edges(phrases: &[HippoPhraseNode]) -> Vec<HippoSynonymEdge> {
    if phrases.len() < 2 {
        return Vec::new();
    }

    let n = phrases.len();
    let mut primary_texts: Vec<String> = Vec::with_capacity(n);
    let mut all_forms: Vec<Vec<String>> = Vec::with_capacity(n);
    let mut valid_mask: Vec<bool> = Vec::with_capacity(n);

    for phrase in phrases {
        let valid = !phrase.id.trim().is_empty();
        valid_mask.push(valid);
        if !valid {
            primary_texts.push(String::new());
            all_forms.push(Vec::new());
            continue;
        }

        let primary_raw = if !phrase.canonical.trim().is_empty() {
            phrase.canonical.as_str()
        } else {
            phrase.surface.as_str()
        };
        let primary = normalize_phrase(primary_raw);

        let mut forms = Vec::with_capacity(2 + phrase.aliases.len());
        push_normalized_variants(&mut forms, &primary);
        let surface_norm = normalize_phrase(&phrase.surface);
        push_normalized_variants(&mut forms, &surface_norm);
        for alias in &phrase.aliases {
            let alias_norm = normalize_phrase(alias);
            push_normalized_variants(&mut forms, &alias_norm);
        }

        primary_texts.push(primary);
        all_forms.push(forms);
    }

    // Deduplicate candidate edges by phrase-index pair `(min_idx, max_idx)` in hot loops.
    let mut index_edges: HashMap<(usize, usize), (f64, &'static str)> = HashMap::new();

    collect_bilingual_edges(&all_forms, &valid_mask, &mut index_edges);
    collect_acronym_edges(phrases, &all_forms, &valid_mask, &mut index_edges);
    collect_char_ngram_edges(&primary_texts, &valid_mask, &mut index_edges);
    collect_token_overlap_edges(&primary_texts, &valid_mask, &mut index_edges);

    // Canonicalize by phrase ID (`phrase_a < phrase_b`) and merge any duplicate IDs.
    let mut canonical_edges: HashMap<(String, String), (f64, &'static str)> =
        HashMap::with_capacity(index_edges.len());
    for ((i, j), (sim, reason)) in index_edges {
        let id_i = phrases[i].id.as_str();
        let id_j = phrases[j].id.as_str();
        if id_i == id_j || !sim.is_finite() || sim <= 0.0 {
            continue;
        }
        let clamped = sim.min(1.0);
        let key = if id_i < id_j {
            (id_i.to_string(), id_j.to_string())
        } else {
            (id_j.to_string(), id_i.to_string())
        };
        canonical_edges
            .entry(key)
            .and_modify(|existing| {
                if is_better_candidate(clamped, reason, existing.0, existing.1) {
                    *existing = (clamped, reason);
                }
            })
            .or_insert((clamped, reason));
    }

    // Sort globally by similarity desc, then (phrase_a, phrase_b) asc to enforce
    // deterministic per-phrase top-K and global edge caps.
    let mut ranked: Vec<HippoSynonymEdge> = canonical_edges
        .into_iter()
        .map(|((phrase_a, phrase_b), (similarity, reason))| HippoSynonymEdge {
            phrase_a,
            phrase_b,
            similarity,
            reason: reason.to_string(),
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.similarity
            .total_cmp(&a.similarity)
            .then_with(|| a.phrase_a.cmp(&b.phrase_a))
            .then_with(|| a.phrase_b.cmp(&b.phrase_b))
    });

    let mut degrees: HashMap<String, usize> = HashMap::with_capacity(n);
    let mut selected: Vec<HippoSynonymEdge> =
        Vec::with_capacity(ranked.len().min(MAX_HIPPO_SYNONYM_EDGES));

    for edge in ranked {
        if selected.len() >= MAX_HIPPO_SYNONYM_EDGES {
            break;
        }
        let deg_a = degrees.get(&edge.phrase_a).copied().unwrap_or(0);
        let deg_b = degrees.get(&edge.phrase_b).copied().unwrap_or(0);
        if deg_a >= MAX_SYNONYMS_PER_PHRASE || deg_b >= MAX_SYNONYMS_PER_PHRASE {
            continue;
        }
        *degrees.entry(edge.phrase_a.clone()).or_insert(0) += 1;
        *degrees.entry(edge.phrase_b.clone()).or_insert(0) += 1;
        selected.push(edge);
    }

    selected.sort_by(|a, b| {
        a.phrase_a
            .cmp(&b.phrase_a)
            .then_with(|| a.phrase_b.cmp(&b.phrase_b))
    });
    selected
}

fn reason_priority(reason: &str) -> u8 {
    match reason {
        "acronym" => 4,
        "lexicon_bilingual" => 3,
        "char_ngram" => 2,
        "token_overlap" => 1,
        _ => 0,
    }
}

fn is_better_candidate(new_sim: f64, new_reason: &str, old_sim: f64, old_reason: &str) -> bool {
    match new_sim.total_cmp(&old_sim) {
        Ordering::Greater => true,
        Ordering::Equal => reason_priority(new_reason) > reason_priority(old_reason),
        Ordering::Less => false,
    }
}

fn record_index_edge(
    edges: &mut HashMap<(usize, usize), (f64, &'static str)>,
    i: usize,
    j: usize,
    similarity: f64,
    reason: &'static str,
) {
    if i == j || !similarity.is_finite() || similarity <= 0.0 {
        return;
    }
    let key = if i < j { (i, j) } else { (j, i) };
    let sim = (similarity.min(1.0) * 1_000_000.0).round() / 1_000_000.0;
    edges
        .entry(key)
        .and_modify(|existing| {
            if is_better_candidate(sim, reason, existing.0, existing.1) {
                *existing = (sim, reason);
            }
        })
        .or_insert((sim, reason));
}

fn normalize_phrase(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.trim().chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn push_unique(vec: &mut Vec<String>, val: String) {
    if !val.is_empty() && !vec.iter().any(|existing| existing == &val) {
        vec.push(val);
    }
}

fn push_normalized_variants(forms: &mut Vec<String>, norm: &str) {
    if norm.is_empty() {
        return;
    }
    push_unique(forms, norm.to_string());
    if norm.contains('-') || norm.contains('_') {
        let spaced = normalize_phrase(&norm.replace(['-', '_'], " "));
        push_unique(forms, spaced);
    }
}

fn collect_bilingual_edges(
    all_forms: &[Vec<String>],
    valid_mask: &[bool],
    edges: &mut HashMap<(usize, usize), (f64, &'static str)>,
) {
    let mut en_lookup: HashMap<&'static str, Vec<usize>> = HashMap::new();
    let mut th_lookup: HashMap<&'static str, Vec<usize>> = HashMap::new();
    for (concept_id, (en_terms, th_terms)) in BILINGUAL_LEXICON.iter().enumerate() {
        for &term in *en_terms {
            en_lookup.entry(term).or_default().push(concept_id);
        }
        for &term in *th_terms {
            th_lookup.entry(term).or_default().push(concept_id);
        }
    }

    let mut concept_en: Vec<Vec<usize>> = vec![Vec::new(); BILINGUAL_LEXICON.len()];
    let mut concept_th: Vec<Vec<usize>> = vec![Vec::new(); BILINGUAL_LEXICON.len()];

    for (idx, forms) in all_forms.iter().enumerate() {
        if !valid_mask[idx] {
            continue;
        }
        for form in forms {
            if let Some(cids) = en_lookup.get(form.as_str()) {
                for &cid in cids {
                    if concept_en[cid].last().copied() != Some(idx) {
                        concept_en[cid].push(idx);
                    }
                }
            }
            if let Some(cids) = th_lookup.get(form.as_str()) {
                for &cid in cids {
                    if concept_th[cid].last().copied() != Some(idx) {
                        concept_th[cid].push(idx);
                    }
                }
            }
        }
    }

    for cid in 0..BILINGUAL_LEXICON.len() {
        let en_bucket = &concept_en[cid];
        let th_bucket = &concept_th[cid];
        if en_bucket.is_empty()
            || th_bucket.is_empty()
            || en_bucket.len() > MAX_POSTINGS_PER_KEY
            || th_bucket.len() > MAX_POSTINGS_PER_KEY
        {
            continue;
        }
        for &i in en_bucket {
            for &j in th_bucket {
                record_index_edge(edges, i, j, LEXICON_BILINGUAL_SIM, "lexicon_bilingual");
            }
        }
    }
}

fn collect_acronym_edges(
    phrases: &[HippoPhraseNode],
    all_forms: &[Vec<String>],
    valid_mask: &[bool],
    edges: &mut HashMap<(usize, usize), (f64, &'static str)>,
) {
    // 1. Curated tech alias / acronym equivalence groups.
    let mut alias_lookup: HashMap<&'static str, Vec<usize>> = HashMap::new();
    for (group_id, group) in ACRONYM_ALIAS_GROUPS.iter().enumerate() {
        for &alias in *group {
            alias_lookup.entry(alias).or_default().push(group_id);
        }
    }

    let mut group_members: Vec<Vec<usize>> = vec![Vec::new(); ACRONYM_ALIAS_GROUPS.len()];
    // Index short single-token ASCII alphabetic phrases for O(1) dynamic initialism lookup.
    let mut short_index: HashMap<String, Vec<(usize, bool)>> = HashMap::new();

    for (idx, forms) in all_forms.iter().enumerate() {
        if !valid_mask[idx] {
            continue;
        }

        for form in forms {
            if let Some(gids) = alias_lookup.get(form.as_str()) {
                for &gid in gids {
                    if group_members[gid].last().copied() != Some(idx) {
                        group_members[gid].push(idx);
                    }
                }
            }
        }

        let is_upper_surface = is_uppercase_acronym_token(&phrases[idx].surface)
            || phrases[idx]
                .aliases
                .iter()
                .any(|a| is_uppercase_acronym_token(a));

        for form in forms {
            if (2..=8).contains(&form.len()) && form.bytes().all(|b| b.is_ascii_lowercase()) {
                let entry = short_index.entry(form.clone()).or_default();
                if entry.last().map(|&(p, _)| p) != Some(idx) {
                    entry.push((idx, is_upper_surface));
                }
            }
        }
    }

    for members in &group_members {
        if members.len() < 2 || members.len() > MAX_POSTINGS_PER_KEY {
            continue;
        }
        for pos_a in 0..members.len() {
            for pos_b in (pos_a + 1)..members.len() {
                record_index_edge(edges, members[pos_a], members[pos_b], ACRONYM_SIM, "acronym");
            }
        }
    }

    // 2. Dynamic initialism detection for multi-word phrases.
    for (idx, forms) in all_forms.iter().enumerate() {
        if !valid_mask[idx] {
            continue;
        }
        for form in forms {
            for init in extract_dynamic_initialisms(form) {
                let Some(targets) = short_index.get(&init) else {
                    continue;
                };
                if targets.len() > MAX_POSTINGS_PER_KEY {
                    continue;
                }
                let is_common_word = is_common_short_english_word(&init);
                for &(target_idx, target_is_upper) in targets {
                    if target_idx == idx {
                        continue;
                    }
                    // Require uppercase surface for 2-letter dynamic acronyms or common 3-letter words.
                    let allowed = if init.len() == 2 {
                        target_is_upper
                    } else {
                        target_is_upper || !is_common_word
                    };
                    if allowed {
                        record_index_edge(edges, idx, target_idx, ACRONYM_SIM, "acronym");
                    }
                }
            }
        }
    }
}

fn is_uppercase_acronym_token(raw: &str) -> bool {
    let trimmed = raw.trim();
    (2..=8).contains(&trimmed.len()) && trimmed.bytes().all(|b| b.is_ascii_uppercase())
}

fn extract_dynamic_initialisms(normalized: &str) -> Vec<String> {
    let mut out = Vec::new();
    let ws_words: Vec<&str> = normalized.split_whitespace().collect();
    if ws_words.len() >= 2 {
        if let Some(init) = initials_from_words(&ws_words, false) {
            push_unique(&mut out, init);
        }
        if ws_words.len() >= 3 {
            if let Some(init) = initials_from_words(&ws_words, true) {
                push_unique(&mut out, init);
            }
        }
    }

    if normalized.contains('-') || normalized.contains('/') || normalized.contains('_') {
        let sep_words: Vec<&str> = normalized
            .split(|c: char| c.is_whitespace() || matches!(c, '-' | '/' | '_'))
            .filter(|w| !w.is_empty())
            .collect();
        if sep_words.len() >= 2 {
            if let Some(init) = initials_from_words(&sep_words, false) {
                push_unique(&mut out, init);
            }
            if sep_words.len() >= 3 {
                if let Some(init) = initials_from_words(&sep_words, true) {
                    push_unique(&mut out, init);
                }
            }
        }
    }

    out
}

fn initials_from_words(words: &[&str], skip_stops: bool) -> Option<String> {
    let mut init = String::with_capacity(words.len());
    for &word in words {
        let trimmed = word.trim_matches(|c: char| !c.is_alphanumeric());
        if trimmed.is_empty() {
            continue;
        }
        if skip_stops && is_english_stopword(trimmed) {
            continue;
        }
        let first = trimmed.chars().next()?;
        if !first.is_ascii_alphabetic() {
            return None;
        }
        init.push(first.to_ascii_lowercase());
    }
    if (2..=8).contains(&init.len()) {
        Some(init)
    } else {
        None
    }
}

fn collect_char_ngram_edges(
    primary_texts: &[String],
    valid_mask: &[bool],
    edges: &mut HashMap<(usize, usize), (f64, &'static str)>,
) {
    let n = primary_texts.len();
    let mut phrase_grams: Vec<Vec<([char; 3], u32)>> = vec![Vec::new(); n];
    let mut norms: Vec<f64> = vec![0.0; n];
    let mut inverted: HashMap<[char; 3], Vec<(usize, u32)>> = HashMap::new();

    for i in 0..n {
        if !valid_mask[i] {
            continue;
        }
        let grams = build_char_trigrams(&primary_texts[i]);
        if grams.is_empty() {
            continue;
        }
        let norm_sq: f64 = grams.iter().map(|&(_, tf)| (tf as f64) * (tf as f64)).sum();
        norms[i] = norm_sq.sqrt();
        for &(gram, tf) in &grams {
            inverted.entry(gram).or_default().push((i, tf));
        }
        phrase_grams[i] = grams;
    }

    // Track whether a phrase lost any ultra-common 3-gram (>128 postings) so we
    // only run exact two-pointer dot fallback when both endpoints had skipped grams.
    let mut has_skipped_gram = vec![false; n];
    inverted.retain(|_, postings| {
        if postings.len() > MAX_POSTINGS_PER_KEY {
            for &(idx, _) in postings.iter() {
                has_skipped_gram[idx] = true;
            }
            false
        } else {
            postings.len() >= 2
        }
    });

    let mut scratch_dot: Vec<u64> = vec![0; n];
    let mut touched: Vec<usize> = Vec::new();

    for i in 0..n {
        if phrase_grams[i].is_empty() || norms[i] <= 0.0 {
            continue;
        }
        for &(gram, tf_i) in &phrase_grams[i] {
            let Some(postings) = inverted.get(&gram) else {
                continue;
            };
            let start = postings.partition_point(|&(idx, _)| idx <= i);
            for &(j, tf_j) in &postings[start..] {
                if scratch_dot[j] == 0 {
                    touched.push(j);
                }
                scratch_dot[j] = scratch_dot[j]
                    .saturating_add(u64::from(tf_i).saturating_mul(u64::from(tf_j)));
            }
        }

        for &j in &touched {
            let dot = if has_skipped_gram[i] && has_skipped_gram[j] {
                exact_trigram_dot(&phrase_grams[i], &phrase_grams[j])
            } else {
                scratch_dot[j]
            };
            scratch_dot[j] = 0;

            let denom = norms[i] * norms[j];
            if denom > 0.0 {
                let sim = (dot as f64) / denom;
                if sim >= CHAR_NGRAM_THRESHOLD {
                    record_index_edge(edges, i, j, sim, "char_ngram");
                }
            }
        }
        touched.clear();
    }
}

fn build_char_trigrams(text: &str) -> Vec<([char; 3], u32)> {
    let char_count = text.chars().filter(|c| !c.is_whitespace()).count();
    if char_count < 3 {
        return Vec::new();
    }

    let mut padded: Vec<char> = Vec::with_capacity(text.chars().count() + 2);
    padded.push(' ');
    padded.extend(text.chars());
    padded.push(' ');

    if padded.len() < 3 {
        return Vec::new();
    }

    let mut raw: Vec<[char; 3]> = Vec::with_capacity(padded.len() - 2);
    for win in padded.windows(3) {
        raw.push([win[0], win[1], win[2]]);
    }
    raw.sort_unstable();

    let mut counts: Vec<([char; 3], u32)> = Vec::with_capacity(raw.len());
    for gram in raw {
        if let Some(last) = counts.last_mut() {
            if last.0 == gram {
                last.1 += 1;
                continue;
            }
        }
        counts.push((gram, 1));
    }
    counts
}

fn exact_trigram_dot(a: &[([char; 3], u32)], b: &[([char; 3], u32)]) -> u64 {
    let (mut ia, mut ib, mut dot) = (0usize, 0usize, 0u64);
    while ia < a.len() && ib < b.len() {
        match a[ia].0.cmp(&b[ib].0) {
            Ordering::Equal => {
                dot = dot.saturating_add(u64::from(a[ia].1).saturating_mul(u64::from(b[ib].1)));
                ia += 1;
                ib += 1;
            }
            Ordering::Less => ia += 1,
            Ordering::Greater => ib += 1,
        }
    }
    dot
}

fn collect_token_overlap_edges(
    primary_texts: &[String],
    valid_mask: &[bool],
    edges: &mut HashMap<(usize, usize), (f64, &'static str)>,
) {
    let n = primary_texts.len();
    let mut phrase_tokens: Vec<Vec<String>> = vec![Vec::new(); n];
    let mut inverted: HashMap<String, Vec<usize>> = HashMap::new();

    for i in 0..n {
        if !valid_mask[i] {
            continue;
        }
        let tokens = extract_normalized_tokens(&primary_texts[i]);
        // Multi-token phrases only.
        if tokens.len() < 2 {
            continue;
        }
        for tok in &tokens {
            inverted.entry(tok.clone()).or_default().push(i);
        }
        phrase_tokens[i] = tokens;
    }

    let mut has_skipped_token = vec![false; n];
    inverted.retain(|_, postings| {
        if postings.len() > MAX_POSTINGS_PER_KEY {
            for &idx in postings.iter() {
                has_skipped_token[idx] = true;
            }
            false
        } else {
            postings.len() >= 2
        }
    });

    let mut scratch_inter: Vec<u32> = vec![0; n];
    let mut touched: Vec<usize> = Vec::new();

    for i in 0..n {
        if phrase_tokens[i].len() < 2 {
            continue;
        }
        for tok in &phrase_tokens[i] {
            let Some(postings) = inverted.get(tok) else {
                continue;
            };
            let start = postings.partition_point(|&idx| idx <= i);
            for &j in &postings[start..] {
                if scratch_inter[j] == 0 {
                    touched.push(j);
                }
                scratch_inter[j] += 1;
            }
        }

        for &j in &touched {
            let inter = if has_skipped_token[i] && has_skipped_token[j] {
                exact_token_intersection(&phrase_tokens[i], &phrase_tokens[j])
            } else {
                scratch_inter[j]
            };
            scratch_inter[j] = 0;

            // Normalized token overlap (Sørensen-Dice = 2|A∩B|/(|A|+|B|)) so 2-token pairs
            // sharing a key token (e.g. "sqlite fts5" <-> "fts5 index") score 0.50 cleanly.
            let total = phrase_tokens[i].len() + phrase_tokens[j].len();
            if total > 0 {
                let sim = (2.0 * inter as f64) / (total as f64);
                if sim >= TOKEN_OVERLAP_THRESHOLD {
                    record_index_edge(edges, i, j, sim, "token_overlap");
                }
            }
        }
        touched.clear();
    }
}

fn extract_normalized_tokens(text: &str) -> Vec<String> {
    let mut tokens: Vec<String> = text
        .split(|c: char| !(c.is_alphanumeric() || ('\u{0E31}'..='\u{0E4E}').contains(&c)))
        .filter(|tok| tok.chars().count() >= 2 && !is_english_stopword(tok))
        .map(|tok| tok.to_string())
        .collect();
    tokens.sort_unstable();
    tokens.dedup();
    tokens
}

fn exact_token_intersection(a: &[String], b: &[String]) -> u32 {
    let (mut ia, mut ib, mut count) = (0usize, 0usize, 0u32);
    while ia < a.len() && ib < b.len() {
        match a[ia].cmp(&b[ib]) {
            Ordering::Equal => {
                count += 1;
                ia += 1;
                ib += 1;
            }
            Ordering::Less => ia += 1,
            Ordering::Greater => ib += 1,
        }
    }
    count
}

fn is_english_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "a" | "an"
            | "and"
            | "are"
            | "as"
            | "at"
            | "be"
            | "by"
            | "for"
            | "from"
            | "in"
            | "is"
            | "it"
            | "of"
            | "on"
            | "or"
            | "that"
            | "the"
            | "this"
            | "to"
            | "with"
    )
}

fn is_common_short_english_word(word: &str) -> bool {
    matches!(
        word,
        "add"
            | "age"
            | "all"
            | "and"
            | "any"
            | "are"
            | "art"
            | "bad"
            | "big"
            | "bit"
            | "box"
            | "bug"
            | "but"
            | "can"
            | "car"
            | "cat"
            | "cut"
            | "day"
            | "doc"
            | "due"
            | "end"
            | "far"
            | "few"
            | "fix"
            | "for"
            | "gap"
            | "get"
            | "has"
            | "her"
            | "hit"
            | "hot"
            | "how"
            | "job"
            | "key"
            | "law"
            | "let"
            | "log"
            | "low"
            | "man"
            | "map"
            | "max"
            | "may"
            | "min"
            | "mix"
            | "net"
            | "new"
            | "not"
            | "now"
            | "old"
            | "one"
            | "our"
            | "out"
            | "own"
            | "pay"
            | "per"
            | "put"
            | "raw"
            | "red"
            | "row"
            | "run"
            | "say"
            | "see"
            | "set"
            | "sub"
            | "sum"
            | "tag"
            | "the"
            | "top"
            | "try"
            | "two"
            | "use"
            | "via"
            | "was"
            | "way"
            | "web"
            | "who"
            | "why"
            | "yes"
            | "yet"
            | "you"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn make_phrase(id: &str, surface: &str) -> HippoPhraseNode {
        HippoPhraseNode {
            id: id.to_string(),
            surface: surface.to_string(),
            canonical: normalize_phrase(surface),
            aliases: Vec::new(),
            entity_type: "concept".to_string(),
            doc_freq: 1,
            idf_weight: 1.0,
            namespaces: vec!["default".to_string()],
            passage_ids: vec!["passage:p1".to_string()],
            degree: 0,
        }
    }

    fn find_edge<'a>(
        edges: &'a [HippoSynonymEdge],
        a: &str,
        b: &str,
    ) -> Option<&'a HippoSynonymEdge> {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        edges.iter().find(|e| e.phrase_a == lo && e.phrase_b == hi)
    }

    #[test]
    fn test_bilingual_en_th_lexicon() {
        let phrases = vec![
            make_phrase("phrase:database", "database"),
            make_phrase("phrase:th_db", "ฐานข้อมูล"),
            make_phrase("phrase:latency", "latency"),
            make_phrase("phrase:th_latency", "ความหน่วง"),
            make_phrase("phrase:memory", "memory"),
            make_phrase("phrase:th_memory", "หน่วยความจำ"),
            make_phrase("phrase:deploy", "deploy"),
            make_phrase("phrase:th_deploy", "ดีพลอย"),
        ];

        let edges = build_synonymy_edges(&phrases);

        for (en, th) in [
            ("phrase:database", "phrase:th_db"),
            ("phrase:latency", "phrase:th_latency"),
            ("phrase:memory", "phrase:th_memory"),
            ("phrase:deploy", "phrase:th_deploy"),
        ] {
            let edge = find_edge(&edges, en, th).expect("expected bilingual edge");
            assert_eq!(edge.reason, "lexicon_bilingual");
            assert!((edge.similarity - 0.90).abs() < 1e-9);
            assert!(edge.phrase_a < edge.phrase_b);
        }
    }

    #[test]
    fn test_acronyms_curated_and_dynamic() {
        let phrases = vec![
            make_phrase("phrase:ppr", "PPR"),
            make_phrase("phrase:personalized_pagerank", "Personalized PageRank"),
            make_phrase("phrase:crdt", "CRDT"),
            make_phrase("phrase:crdt_full", "Conflict-Free Replicated Data Type"),
            make_phrase("phrase:dag", "DAG"),
            make_phrase("phrase:dag_full", "Directed Acyclic Graph"),
            make_phrase("phrase:ml", "ML"),
            make_phrase("phrase:ml_full", "Machine Learning"),
            make_phrase("phrase:in", "in"),
            make_phrase("phrase:index_node", "Index Node"),
        ];

        let edges = build_synonymy_edges(&phrases);

        for (a, b) in [
            ("phrase:ppr", "phrase:personalized_pagerank"),
            ("phrase:crdt", "phrase:crdt_full"),
            ("phrase:dag", "phrase:dag_full"),
            ("phrase:ml", "phrase:ml_full"),
        ] {
            let edge = find_edge(&edges, a, b).expect("expected acronym edge");
            assert_eq!(edge.reason, "acronym");
            assert!((edge.similarity - 0.92).abs() < 1e-9);
        }

        assert!(
            find_edge(&edges, "phrase:in", "phrase:index_node").is_none(),
            "lowercase 2-letter stopword should not falsely match dynamic initialism"
        );
    }

    #[test]
    fn test_char_ngram_typos_and_variants() {
        let phrases = vec![
            make_phrase("phrase:postgresql", "PostgreSQL"),
            make_phrase("phrase:postgres", "Postgres"),
            make_phrase("phrase:elasticsearch", "Elasticsearch"),
            make_phrase("phrase:elasticsarch", "Elasticsarch"),
            make_phrase("phrase:rust", "Rust"),
            make_phrase("phrase:python", "Python"),
        ];

        let edges = build_synonymy_edges(&phrases);

        let pg_edge = find_edge(&edges, "phrase:postgresql", "phrase:postgres")
            .expect("PostgreSQL and Postgres should link");
        assert!(pg_edge.similarity >= 0.58);

        let typo_edge = find_edge(&edges, "phrase:elasticsearch", "phrase:elasticsarch")
            .expect("typo variant should link via char_ngram");
        assert_eq!(typo_edge.reason, "char_ngram");
        assert!(typo_edge.similarity >= CHAR_NGRAM_THRESHOLD);

        assert!(find_edge(&edges, "phrase:rust", "phrase:python").is_none());
    }

    #[test]
    fn test_token_overlap_multi_token() {
        let phrases = vec![
            make_phrase("phrase:sqlite_fts5", "sqlite fts5"),
            make_phrase("phrase:fts5_index", "fts5 index"),
            make_phrase("phrase:fts5_single", "fts5"),
            make_phrase("phrase:redis_cache", "redis cache"),
        ];

        let edges = build_synonymy_edges(&phrases);

        let edge = find_edge(&edges, "phrase:sqlite_fts5", "phrase:fts5_index")
            .expect("sqlite fts5 should link to fts5 index");
        assert_eq!(edge.reason, "token_overlap");
        assert!(edge.similarity >= TOKEN_OVERLAP_THRESHOLD);

        assert!(find_edge(&edges, "phrase:sqlite_fts5", "phrase:redis_cache").is_none());
        if let Some(single_edge) = find_edge(&edges, "phrase:sqlite_fts5", "phrase:fts5_single") {
            assert_ne!(single_edge.reason, "token_overlap");
        }
    }

    #[test]
    fn test_top_k_cap_and_determinism() {
        // Build a hub phrase plus 14 close typo variants that all pass char_ngram.
        let mut phrases = vec![make_phrase("phrase:hub", "hipporag_pipeline")];
        for k in 0..14 {
            let surface = format!("hipporag_pipeline_{k:02}");
            phrases.push(make_phrase(&format!("phrase:var_{k:02}"), &surface));
        }

        let edges_first = build_synonymy_edges(&phrases);
        let edges_second = build_synonymy_edges(&phrases);
        assert_eq!(edges_first, edges_second);

        let mut deg: HashMap<&str, usize> = HashMap::new();
        for edge in &edges_first {
            assert!(edge.phrase_a < edge.phrase_b);
            *deg.entry(edge.phrase_a.as_str()).or_insert(0) += 1;
            *deg.entry(edge.phrase_b.as_str()).or_insert(0) += 1;
        }
        assert!(!edges_first.is_empty());
        assert_eq!(deg.values().copied().max(), Some(MAX_SYNONYMS_PER_PHRASE));
        for (&node, &count) in &deg {
            assert!(
                count <= MAX_SYNONYMS_PER_PHRASE,
                "phrase {node} exceeded MAX_SYNONYMS_PER_PHRASE: {count}"
            );
        }
        for pair in edges_first.windows(2) {
            assert!(
                (&pair[0].phrase_a, &pair[0].phrase_b) < (&pair[1].phrase_a, &pair[1].phrase_b)
            );
        }
    }

    #[test]
    fn test_scale_sanity_500_phrases_under_100ms() {
        let mut phrases = Vec::with_capacity(500);
        for i in 0..500 {
            let surface = format!("domain{:02} engine{:03}", i % 25, i);
            phrases.push(make_phrase(&format!("phrase:n{i:04}"), &surface));
        }

        let started = Instant::now();
        let edges = build_synonymy_edges(&phrases);
        let elapsed_ms = started.elapsed().as_millis();

        let max_ms = if cfg!(debug_assertions) { 1_000 } else { 100 };
        assert!(
            elapsed_ms < max_ms,
            "500 phrases took {elapsed_ms}ms (expected < {max_ms}ms)"
        );
        assert!(edges.len() <= MAX_HIPPO_SYNONYM_EDGES);
        assert!(!edges.is_empty());
    }

    #[test]
    fn test_thai_tone_mark_token_preservation() {
        let tokens = extract_normalized_tokens("หน่วยความจำ ฐานข้อมูล สิทธิ์");
        assert_eq!(
            tokens,
            vec![
                "ฐานข้อมูล".to_string(),
                "สิทธิ์".to_string(),
                "หน่วยความจำ".to_string(),
            ]
        );
    }
}
