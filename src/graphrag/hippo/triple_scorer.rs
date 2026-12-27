//! Zero-LLM Query-to-Triple Scorer for HippoRAG v2 Dual-Graph Retrieval.
//!
//! Scores candidate [`HippoTriple`]s directly against a multilingual (EN + TH)
//! query using canonical phrase matching, 1-hop synonymy bridge expansion,
//! endpoint IDF specificity, predicate intent alignment, dual-endpoint facet
//! coverage, and triple confidence—without any LLM or embedding calls.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::rag::tokenizer::{is_stopword, stem_english_token, tokenize};

use super::phrase_index::{canonicalize_phrase, phrase_node_id};
use super::query_types::{HippoSynonymBridge, ScoredHippoTriple};
use super::types::{HippoDualGraph, HippoPhraseNode, HippoTriple};

/// Discount applied when a phrase is reached via a 1-hop synonymy bridge (`0.85 * sim`).
const SYNONYM_DISCOUNT: f64 = 0.85;

/// Multiplier when both subject and object match distinct query facets.
const DUAL_ENDPOINT_BONUS: f64 = 1.35;

/// IDF specificity slope: `1.0 + IDF_BONUS_SLOPE * (idf - 1.0).max(0.0)`.
const IDF_BONUS_SLOPE: f64 = 0.25;

/// Upper clamp for endpoint IDF weights to avoid extreme outlier scores.
const MAX_IDF_WEIGHT: f64 = 10.0;

#[derive(Debug, Clone, Default)]
struct QueryIntents {
    migration: bool,
    dependency: bool,
    decision: bool,
}

#[derive(Debug, Clone)]
struct QueryProfile {
    canonical: String,
    /// Whole whitespace-delimited canonicalized query segments.
    whole_segments: BTreeSet<String>,
    /// All normalized tokens from `tokenize(query)` plus their canonicalized forms.
    token_set: BTreeSet<String>,
    /// Lowercased ASCII words extracted before stopword removal (for intent/predicate checks).
    raw_words: BTreeSet<String>,
    /// Stemmed English forms of query words for morphological recall.
    stemmed_words: BTreeSet<String>,
    intents: QueryIntents,
}

#[derive(Debug, Clone)]
struct PhraseMatch {
    score: f64,
    via_synonym: bool,
    matched_terms: BTreeSet<String>,
    facets: BTreeSet<String>,
}

/// Scores all [`HippoTriple`]s in `graph` against `query` using direct phrase
/// matching plus 1-hop expansion across `graph.synonym_edges`.
///
/// Returns `(scored_triples, synonym_bridges)` where:
/// - `scored_triples` contains strictly positive finite scores sorted by
///   `score` descending, then `triple_id` ascending, truncated to
///   `max_candidates.max(1)`.
/// - `synonym_bridges` records every crossed 1-hop synonymy bridge, deduplicated
///   and sorted by `similarity` descending, then `(from_phrase, to_phrase)` ascending.
pub fn score_triples_for_query(
    graph: &HippoDualGraph,
    query: &str,
    max_candidates: usize,
) -> (Vec<ScoredHippoTriple>, Vec<HippoSynonymBridge>) {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let profile = build_query_profile(trimmed);
    if profile.canonical.is_empty() && profile.token_set.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let phrase_by_id: HashMap<&str, &HippoPhraseNode> = graph
        .phrases
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect();

    // 1. Identify directly matching HippoPhraseNodes.
    let mut direct_matches: HashMap<String, PhraseMatch> = HashMap::new();
    for node in &graph.phrases {
        if let Some(m) = match_phrase_node(node, &profile) {
            direct_matches.insert(node.id.clone(), m);
        }
    }

    // 2. Expand 1-hop across undirected `graph.synonym_edges` and collect crossed bridges.
    let (effective_matches, bridges) =
        expand_one_hop_synonyms(graph, &phrase_by_id, &direct_matches, &profile);

    if graph.triples.is_empty() {
        return (Vec::new(), bridges);
    }

    // 3. Score each HippoTriple in `graph.triples`.
    let mut scored: Vec<ScoredHippoTriple> = Vec::new();
    for triple in &graph.triples {
        if let Some(candidate) = score_single_triple(
            graph,
            triple,
            &phrase_by_id,
            &effective_matches,
            &profile,
        ) {
            scored.push(candidate);
        }
    }

    // 4. Filter strictly positive finite scores, sort deterministically, and truncate.
    scored.retain(|item| item.score.is_finite() && item.score > 0.0);
    scored.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.triple_id.cmp(&b.triple_id))
            .then_with(|| a.passage_id.cmp(&b.passage_id))
    });
    scored.truncate(max_candidates.max(1));

    (scored, bridges)
}

fn build_query_profile(query: &str) -> QueryProfile {
    let raw_lower = query.to_lowercase();
    let canonical = canonicalize_phrase(query);

    let mut whole_segments: BTreeSet<String> = BTreeSet::new();
    if !canonical.is_empty() {
        whole_segments.insert(canonical.clone());
    }
    for seg in query.split_whitespace() {
        let seg_canon = canonicalize_phrase(seg);
        if !seg_canon.is_empty() {
            whole_segments.insert(seg_canon);
        }
    }

    let mut token_set: BTreeSet<String> = BTreeSet::new();
    if !canonical.is_empty() {
        token_set.insert(canonical.clone());
    }
    for tok in tokenize(query) {
        if tok.chars().count() >= 2 {
            let tok_canon = canonicalize_phrase(&tok);
            if !tok_canon.is_empty() {
                token_set.insert(tok_canon);
            }
            token_set.insert(tok);
        }
    }
    for seg in &whole_segments {
        token_set.insert(seg.clone());
    }

    let mut raw_words: BTreeSet<String> = BTreeSet::new();
    let mut stemmed_words: BTreeSet<String> = BTreeSet::new();
    for word in raw_lower.split(|c: char| !c.is_alphanumeric()) {
        if word.chars().count() >= 2 {
            raw_words.insert(word.to_string());
            if word.is_ascii() && word.bytes().all(|b| b.is_ascii_alphabetic()) {
                let stemmed = stem_english_token(word);
                if stemmed.len() >= 3 {
                    stemmed_words.insert(stemmed);
                }
            }
        }
    }
    for tok in &token_set {
        if tok.is_ascii() && tok.bytes().all(|b| b.is_ascii_alphabetic()) {
            let stemmed = stem_english_token(tok);
            if stemmed.len() >= 3 {
                stemmed_words.insert(stemmed);
            }
        }
    }

    let intents = detect_query_intents(&raw_lower, &raw_words);

    QueryProfile {
        canonical,
        whole_segments,
        token_set,
        raw_words,
        stemmed_words,
        intents,
    }
}

fn detect_query_intents(raw_lower: &str, raw_words: &BTreeSet<String>) -> QueryIntents {
    let migration_en = raw_words.iter().any(|w| {
        matches!(
            w.as_str(),
            "migrate"
                | "migrated"
                | "migrating"
                | "migration"
                | "migrations"
                | "replace"
                | "replaced"
                | "replacing"
                | "replacement"
                | "switch"
                | "switched"
                | "switching"
                | "supersede"
                | "superseded"
                | "supersedes"
                | "upgrade"
                | "upgraded"
        )
    });
    let migration_th = ["ย้าย", "เปลี่ยน", "แทนที่", "ทดแทน"]
        .iter()
        .any(|kw| raw_lower.contains(kw));

    let dependency_en = raw_words.iter().any(|w| {
        matches!(
            w.as_str(),
            "depend"
                | "depends"
                | "depended"
                | "depending"
                | "dependency"
                | "dependencies"
                | "use"
                | "uses"
                | "used"
                | "using"
                | "require"
                | "requires"
                | "required"
        )
    });
    let dependency_th = ["พึ่งพา", "ขึ้นกับ", "อาศัย"]
        .iter()
        .any(|kw| raw_lower.contains(kw))
        || contains_thai_use_verb(raw_lower);

    let decision_en = raw_words.iter().any(|w| {
        matches!(
            w.as_str(),
            "why"
                | "decide"
                | "decided"
                | "deciding"
                | "decision"
                | "decisions"
                | "choose"
                | "chose"
                | "chosen"
                | "choosing"
                | "reason"
                | "rationale"
                | "adr"
        )
    });
    let decision_th = ["ทำไม", "ตัดสินใจ", "เลือก", "เหตุผล"]
        .iter()
        .any(|kw| raw_lower.contains(kw));

    QueryIntents {
        migration: migration_en || migration_th,
        dependency: dependency_en || dependency_th,
        decision: decision_en || decision_th,
    }
}

/// Checks for Thai verb `ใช้` while skipping common unrelated compounds (`ผู้ใช้`, `ค่าใช้จ่าย`).
fn contains_thai_use_verb(text: &str) -> bool {
    const KW: &str = "ใช้";
    text.match_indices(KW).any(|(idx, _)| {
        let left = &text[..idx];
        let right = &text[idx + KW.len()..];
        !left.ends_with("ผู้") && !left.ends_with("ค่า") && !right.starts_with("จ่าย")
    })
}

#[inline]
fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

#[inline]
fn is_thai_combining(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E31}' | '\u{0E33}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}'
    )
}

fn contains_thai(s: &str) -> bool {
    s.chars().any(is_thai_char)
}

fn contains_ascii_phrase_bounded(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack.match_indices(needle).any(|(start, _)| {
        let end = start + needle.len();
        let left_ok = start == 0
            || !haystack[..start]
                .chars()
                .next_back()
                .is_some_and(char::is_alphanumeric);
        let right_ok = end == haystack.len()
            || !haystack[end..]
                .chars()
                .next()
                .is_some_and(char::is_alphanumeric);
        left_ok && right_ok
    })
}

fn contains_thai_phrase_bounded(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack.match_indices(needle).any(|(start, _)| {
        let end = start + needle.len();
        !haystack[end..]
            .chars()
            .next()
            .is_some_and(is_thai_combining)
    })
}

fn match_phrase_node(node: &HippoPhraseNode, profile: &QueryProfile) -> Option<PhraseMatch> {
    let mut best: Option<PhraseMatch> = None;

    let primary = if !node.canonical.is_empty() {
        canonicalize_phrase(&node.canonical)
    } else {
        canonicalize_phrase(&node.surface)
    };
    if !primary.is_empty() {
        if let Some(m) = match_canonical_form(&primary, 1.0, profile) {
            merge_best_direct(&mut best, m);
        }
    }

    let surface_canon = canonicalize_phrase(&node.surface);
    if !surface_canon.is_empty() && surface_canon != primary {
        if let Some(m) = match_canonical_form(&surface_canon, 0.98, profile) {
            merge_best_direct(&mut best, m);
        }
    }

    for alias in &node.aliases {
        let alias_canon = canonicalize_phrase(alias);
        if alias_canon.is_empty() || alias_canon == primary {
            continue;
        }
        if let Some(m) = match_canonical_form(&alias_canon, 0.95, profile) {
            merge_best_direct(&mut best, m);
        }
    }

    best
}

fn merge_best_direct(slot: &mut Option<PhraseMatch>, candidate: PhraseMatch) {
    match slot {
        Some(existing) => {
            if candidate.score > existing.score {
                existing.score = candidate.score;
            }
            existing.matched_terms.extend(candidate.matched_terms);
            existing.facets.extend(candidate.facets);
        }
        None => *slot = Some(candidate),
    }
}

fn match_canonical_form(
    form: &str,
    form_weight: f64,
    profile: &QueryProfile,
) -> Option<PhraseMatch> {
    if form.chars().count() < 2 {
        return None;
    }

    // 1. Exact whole-query or whitespace-segment match.
    if form == profile.canonical || profile.whole_segments.contains(form) {
        return Some(make_direct_match(1.0 * form_weight, form));
    }

    // 2. Thai phrase containment at grapheme-cluster boundary.
    if contains_thai(form) {
        if contains_thai_phrase_bounded(&profile.canonical, form) {
            let base = if profile.token_set.contains(form) {
                1.0
            } else {
                0.92
            };
            return Some(make_direct_match(base * form_weight, form));
        }
        return None;
    }

    // 3. Exact match against tokenizer output (handles camelCase, snake_case, paths).
    if profile.token_set.contains(form) {
        return Some(make_direct_match(1.0 * form_weight, form));
    }

    // 4. Bounded multi-word phrase containment in canonical query.
    if form.contains(' ') && contains_ascii_phrase_bounded(&profile.canonical, form) {
        return Some(make_direct_match(1.0 * form_weight, form));
    }

    // 5. Stemmed English match for single alphabetic words (e.g. "databases" <-> "database").
    if form.is_ascii() && form.bytes().all(|b| b.is_ascii_alphabetic()) {
        let stemmed = stem_english_token(form);
        if stemmed.len() >= 3 && profile.stemmed_words.contains(&stemmed) {
            return Some(make_direct_match(0.90 * form_weight, form));
        }
    }

    // 6. Partial token overlap for multi-token Latin/code phrases.
    let phrase_tokens: Vec<String> = extract_latin_form_tokens(form);
    if phrase_tokens.len() < 2 {
        return None;
    }

    let mut matched_terms: BTreeSet<String> = BTreeSet::new();
    let mut facets: BTreeSet<String> = BTreeSet::new();
    let mut matched_count = 0usize;

    for tok in &phrase_tokens {
        if profile.token_set.contains(tok) {
            matched_count += 1;
            matched_terms.insert(tok.clone());
            facets.insert(tok.clone());
        } else if tok.is_ascii() && tok.bytes().all(|b| b.is_ascii_alphabetic()) {
            let stemmed = stem_english_token(tok);
            if stemmed.len() >= 3 && profile.stemmed_words.contains(&stemmed) {
                matched_count += 1;
                matched_terms.insert(tok.clone());
                facets.insert(stemmed);
            }
        }
    }

    if matched_count == 0 {
        return None;
    }

    let ratio = matched_count as f64 / phrase_tokens.len() as f64;
    let base = if matched_count == phrase_tokens.len() {
        0.95
    } else {
        0.45 + 0.45 * ratio
    };

    Some(PhraseMatch {
        score: base * form_weight,
        via_synonym: false,
        matched_terms,
        facets,
    })
}

fn make_direct_match(score: f64, form: &str) -> PhraseMatch {
    let mut matched_terms = BTreeSet::new();
    matched_terms.insert(form.to_string());

    let mut facets = BTreeSet::new();
    if !contains_thai(form) && form.contains(' ') {
        for word in form.split_whitespace() {
            if word.len() >= 2 && !is_stopword(word) {
                facets.insert(word.to_string());
            }
        }
    }
    if facets.is_empty() {
        facets.insert(form.to_string());
    }

    PhraseMatch {
        score,
        via_synonym: false,
        matched_terms,
        facets,
    }
}

fn extract_latin_form_tokens(form: &str) -> Vec<String> {
    let mut unique: BTreeSet<String> = BTreeSet::new();
    for seg in form.split(|c: char| c.is_whitespace() || matches!(c, '_' | '-' | '/' | '.')) {
        let trimmed = seg.trim();
        if trimmed.len() >= 2 && !is_stopword(trimmed) && !contains_thai(trimmed) {
            unique.insert(trimmed.to_string());
        }
    }
    for tok in tokenize(form) {
        if tok.len() >= 2 && !is_stopword(&tok) && !contains_thai(&tok) && tok != form {
            unique.insert(tok);
        }
    }
    unique.into_iter().collect()
}

fn resolve_phrase_id(raw: &str, phrase_by_id: &HashMap<&str, &HippoPhraseNode>) -> String {
    let trimmed = raw.trim();
    if phrase_by_id.contains_key(trimmed) || trimmed.starts_with("phrase:") {
        return trimmed.to_string();
    }
    let canon = canonicalize_phrase(trimmed);
    if canon.is_empty() {
        trimmed.to_string()
    } else {
        phrase_node_id(&canon)
    }
}

fn display_phrase_label(
    phrase_id: &str,
    phrase_by_id: &HashMap<&str, &HippoPhraseNode>,
) -> String {
    if let Some(node) = phrase_by_id.get(phrase_id) {
        if !node.canonical.trim().is_empty() {
            return node.canonical.clone();
        }
        if !node.surface.trim().is_empty() {
            return node.surface.clone();
        }
    }
    phrase_id
        .strip_prefix("phrase:")
        .unwrap_or(phrase_id)
        .to_string()
}

fn expand_one_hop_synonyms(
    graph: &HippoDualGraph,
    phrase_by_id: &HashMap<&str, &HippoPhraseNode>,
    direct_matches: &HashMap<String, PhraseMatch>,
    profile: &QueryProfile,
) -> (HashMap<String, PhraseMatch>, Vec<HippoSynonymBridge>) {
    let mut effective: HashMap<String, PhraseMatch> = direct_matches.clone();
    let mut bridge_dedup: BTreeMap<(String, String), (f64, String)> = BTreeMap::new();

    for edge in &graph.synonym_edges {
        if !edge.similarity.is_finite() || edge.similarity <= 0.0 {
            continue;
        }
        let sim = edge.similarity.min(1.0);
        let id_a = resolve_phrase_id(&edge.phrase_a, phrase_by_id);
        let id_b = resolve_phrase_id(&edge.phrase_b, phrase_by_id);
        if id_a.is_empty() || id_b.is_empty() || id_a == id_b {
            continue;
        }

        let match_a = direct_matches.get(&id_a).cloned().or_else(|| {
            if !phrase_by_id.contains_key(id_a.as_str()) {
                let label = canonicalize_phrase(id_a.strip_prefix("phrase:").unwrap_or(&id_a));
                match_canonical_form(&label, 1.0, profile)
            } else {
                None
            }
        });
        let match_b = direct_matches.get(&id_b).cloned().or_else(|| {
            if !phrase_by_id.contains_key(id_b.as_str()) {
                let label = canonicalize_phrase(id_b.strip_prefix("phrase:").unwrap_or(&id_b));
                match_canonical_form(&label, 1.0, profile)
            } else {
                None
            }
        });

        let a_is_direct = match_a.is_some();
        let b_is_direct = match_b.is_some();

        for (from_id, from_opt, to_id, to_is_direct) in [
            (&id_a, match_a, &id_b, b_is_direct),
            (&id_b, match_b, &id_a, a_is_direct),
        ] {
            let Some(from_match) = from_opt else {
                continue;
            };
            let syn_score = from_match.score * SYNONYM_DISCOUNT * sim;
            if !syn_score.is_finite() || syn_score <= 0.0 {
                continue;
            }
            if to_is_direct
                && effective
                    .get(to_id)
                    .is_some_and(|existing| existing.score >= syn_score)
            {
                continue;
            }

            let from_label = display_phrase_label(from_id, phrase_by_id);
            let to_label = display_phrase_label(to_id, phrase_by_id);
            if !from_label.is_empty() && !to_label.is_empty() && from_label != to_label {
                bridge_dedup
                    .entry((from_label, to_label))
                    .and_modify(|(best_sim, best_reason)| {
                        let better = match sim.total_cmp(best_sim) {
                            std::cmp::Ordering::Greater => true,
                            std::cmp::Ordering::Equal => edge.reason < *best_reason,
                            std::cmp::Ordering::Less => false,
                        };
                        if better {
                            *best_sim = sim;
                            *best_reason = edge.reason.clone();
                        }
                    })
                    .or_insert_with(|| (sim, edge.reason.clone()));
            }

            effective
                .entry(to_id.clone())
                .and_modify(|existing| {
                    if syn_score > existing.score {
                        existing.score = syn_score;
                    }
                    existing
                        .matched_terms
                        .extend(from_match.matched_terms.iter().cloned());
                    existing.facets.extend(from_match.facets.iter().cloned());
                })
                .or_insert_with(|| PhraseMatch {
                    score: syn_score,
                    via_synonym: true,
                    matched_terms: from_match.matched_terms.clone(),
                    facets: from_match.facets.clone(),
                });
        }
    }

    let mut bridges: Vec<HippoSynonymBridge> = bridge_dedup
        .into_iter()
        .map(|((from_phrase, to_phrase), (similarity, reason))| HippoSynonymBridge {
            from_phrase,
            to_phrase,
            similarity,
            reason,
        })
        .collect();

    bridges.sort_by(|a, b| {
        b.similarity
            .total_cmp(&a.similarity)
            .then_with(|| a.from_phrase.cmp(&b.from_phrase))
            .then_with(|| a.to_phrase.cmp(&b.to_phrase))
            .then_with(|| a.reason.cmp(&b.reason))
    });

    (effective, bridges)
}

fn score_single_triple(
    graph: &HippoDualGraph,
    triple: &HippoTriple,
    phrase_by_id: &HashMap<&str, &HippoPhraseNode>,
    effective_matches: &HashMap<String, PhraseMatch>,
    profile: &QueryProfile,
) -> Option<ScoredHippoTriple> {
    let confidence = if triple.confidence.is_finite() {
        triple.confidence.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if confidence <= 0.0 {
        return None;
    }

    let subj_match = lookup_endpoint_match(
        &triple.subject_id,
        &triple.subject,
        phrase_by_id,
        effective_matches,
        profile,
    );
    let obj_match = lookup_endpoint_match(
        &triple.object_id,
        &triple.object,
        phrase_by_id,
        effective_matches,
        profile,
    );

    let subj_score = subj_match.as_ref().map_or(0.0, |m| m.score);
    let obj_score = obj_match.as_ref().map_or(0.0, |m| m.score);
    if subj_score <= 0.0 && obj_score <= 0.0 {
        return None;
    }

    let subj_idf_factor = idf_specificity_factor(phrase_by_id.get(triple.subject_id.as_str()));
    let obj_idf_factor = idf_specificity_factor(phrase_by_id.get(triple.object_id.as_str()));
    let base_endpoint_score = subj_score * subj_idf_factor + obj_score * obj_idf_factor;

    let predicate_bonus = predicate_intent_bonus(&triple.predicate, profile);

    let dual_bonus = match (&subj_match, &obj_match) {
        (Some(s), Some(o)) if s.score > 0.0 && o.score > 0.0 => {
            let mut distinct_facets: BTreeSet<&str> =
                s.facets.iter().map(String::as_str).collect();
            distinct_facets.extend(o.facets.iter().map(String::as_str));
            if distinct_facets.len() >= 2 {
                DUAL_ENDPOINT_BONUS
            } else {
                1.0
            }
        }
        _ => 1.0,
    };

    let score = base_endpoint_score * predicate_bonus * dual_bonus * confidence;
    if !score.is_finite() || score <= 0.0 {
        return None;
    }

    let mut matched_terms_set: BTreeSet<String> = BTreeSet::new();
    let mut has_literal = false;
    let mut has_synonym = false;

    if let Some(s) = &subj_match {
        if s.score > 0.0 {
            matched_terms_set.extend(s.matched_terms.iter().cloned());
            if s.via_synonym {
                has_synonym = true;
            } else {
                has_literal = true;
            }
        }
    }
    if let Some(o) = &obj_match {
        if o.score > 0.0 {
            matched_terms_set.extend(o.matched_terms.iter().cloned());
            if o.via_synonym {
                has_synonym = true;
            } else {
                has_literal = true;
            }
        }
    }

    let deg_s = endpoint_degree(graph, phrase_by_id, &triple.subject_id);
    let deg_o = endpoint_degree(graph, phrase_by_id, &triple.object_id);
    let avg_endpoint_degree = (deg_s + deg_o) as f64 / 2.0;

    Some(ScoredHippoTriple {
        triple_id: triple.id.clone(),
        subject_id: triple.subject_id.clone(),
        subject: triple.subject.clone(),
        predicate: triple.predicate.clone(),
        object_id: triple.object_id.clone(),
        object: triple.object.clone(),
        passage_id: triple.passage_id.clone(),
        namespace: triple.namespace.clone(),
        temporal_status: triple.temporal_status.clone(),
        relation_family: triple.relation_family.clone(),
        score,
        matched_terms: matched_terms_set.into_iter().collect(),
        via_synonym: has_synonym && !has_literal,
        avg_endpoint_degree,
    })
}

fn lookup_endpoint_match(
    endpoint_id: &str,
    endpoint_surface: &str,
    phrase_by_id: &HashMap<&str, &HippoPhraseNode>,
    effective_matches: &HashMap<String, PhraseMatch>,
    profile: &QueryProfile,
) -> Option<PhraseMatch> {
    if let Some(m) = effective_matches.get(endpoint_id) {
        return Some(m.clone());
    }
    if !phrase_by_id.contains_key(endpoint_id) {
        let canon = canonicalize_phrase(endpoint_surface);
        if !canon.is_empty() {
            return match_canonical_form(&canon, 1.0, profile);
        }
    }
    None
}

fn idf_specificity_factor(node: Option<&&HippoPhraseNode>) -> f64 {
    let idf = match node {
        Some(n) if n.idf_weight.is_finite() && n.idf_weight > 0.0 => {
            n.idf_weight.min(MAX_IDF_WEIGHT)
        }
        _ => 1.0,
    };
    1.0 + IDF_BONUS_SLOPE * (idf - 1.0).max(0.0)
}

fn predicate_intent_bonus(predicate: &str, profile: &QueryProfile) -> f64 {
    let upper = predicate.trim().to_ascii_uppercase();
    if upper.is_empty() {
        return 1.0;
    }

    let mut bonus = 1.0_f64;

    if profile.intents.migration
        && (matches!(
            upper.as_str(),
            "MIGRATED_TO" | "REPLACED_BY" | "REPLACED" | "SUPERSEDES" | "SUPERSEDED_BY" | "SWITCHED_TO"
        ) || upper.contains("MIGRAT")
            || upper.contains("REPLAC")
            || upper.contains("SUPERSED"))
    {
        bonus = bonus.max(1.30);
    }

    if profile.intents.dependency
        && matches!(
            upper.as_str(),
            "USES" | "DEPENDS_ON" | "REQUIRES" | "BUILT_WITH" | "POWERED_BY" | "RUNS_ON"
        )
    {
        bonus = bonus.max(1.25);
    }

    if profile.intents.decision
        && matches!(
            upper.as_str(),
            "DECIDED"
                | "DECIDED_TO_USE"
                | "CHOSE"
                | "SELECTED"
                | "ADOPTED"
                | "CAUSED_BY"
                | "BECAUSE_OF"
        )
    {
        bonus = bonus.max(1.30);
    }

    if bonus <= 1.0 {
        let lower_pred = upper.to_ascii_lowercase();
        let direct_pred_overlap = lower_pred.split('_').any(|part| {
            part.len() >= 3
                && !is_stopword(part)
                && (profile.raw_words.contains(part)
                    || profile.stemmed_words.contains(&stem_english_token(part)))
        });
        if direct_pred_overlap {
            bonus = 1.15;
        }
    }

    bonus
}

fn endpoint_degree(
    graph: &HippoDualGraph,
    phrase_by_id: &HashMap<&str, &HippoPhraseNode>,
    id: &str,
) -> usize {
    if let Some(node) = phrase_by_id.get(id) {
        if node.degree > 0 {
            return node.degree;
        }
    }
    graph.adjacency.neighbors.get(id).map_or(0, Vec::len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphrag::hippo::types::HippoSynonymEdge;

    fn make_phrase(
        canonical: &str,
        surface: &str,
        idf_weight: f64,
        degree: usize,
        aliases: &[&str],
    ) -> HippoPhraseNode {
        HippoPhraseNode {
            id: phrase_node_id(canonical),
            surface: surface.to_string(),
            canonical: canonical.to_string(),
            aliases: aliases.iter().map(|s| (*s).to_string()).collect(),
            entity_type: "technology".to_string(),
            doc_freq: 1,
            idf_weight,
            namespaces: vec!["default".to_string()],
            passage_ids: vec!["passage:c1".to_string()],
            degree,
        }
    }

    fn make_triple(
        id: &str,
        subject_canon: &str,
        subject_surface: &str,
        predicate: &str,
        object_canon: &str,
        object_surface: &str,
        confidence: f64,
    ) -> HippoTriple {
        HippoTriple {
            id: id.to_string(),
            subject_id: phrase_node_id(subject_canon),
            subject: subject_surface.to_string(),
            predicate: predicate.to_string(),
            object_id: phrase_node_id(object_canon),
            object: object_surface.to_string(),
            passage_id: "passage:c1".to_string(),
            chunk_id: "c1".to_string(),
            doc_id: "d1".to_string(),
            namespace: "default".to_string(),
            confidence,
            relation_family: "runtime_stack".to_string(),
            temporal_status: "active".to_string(),
            valid_from: None,
            valid_until: None,
        }
    }

    #[test]
    fn test_direct_en_match_and_dual_endpoint_bonus() {
        let graph = HippoDualGraph {
            phrases: vec![
                make_phrase("authservice", "AuthService", 2.4, 3, &[]),
                make_phrase("postgresql", "PostgreSQL", 2.6, 5, &["postgres", "pg"]),
                make_phrase("redis", "Redis", 2.0, 4, &[]),
            ],
            triples: vec![
                make_triple(
                    "triple:dual",
                    "authservice",
                    "AuthService",
                    "USES",
                    "postgresql",
                    "PostgreSQL",
                    0.9,
                ),
                make_triple(
                    "triple:single",
                    "authservice",
                    "AuthService",
                    "USES",
                    "redis",
                    "Redis",
                    0.9,
                ),
            ],
            ..HippoDualGraph::default()
        };

        let (scored, bridges) = score_triples_for_query(&graph, "AuthService PostgreSQL", 10);
        assert!(bridges.is_empty());
        assert_eq!(scored.len(), 2);
        assert_eq!(scored[0].triple_id, "triple:dual");
        assert!(!scored[0].via_synonym);
        assert_eq!(scored[0].matched_terms, vec!["authservice", "postgresql"]);
        assert!((scored[0].avg_endpoint_degree - 4.0).abs() < 1e-9);
        assert!(scored[0].score > scored[1].score * 2.0);
    }

    #[test]
    fn test_thai_to_en_synonym_triple_match() {
        let graph = HippoDualGraph {
            phrases: vec![
                make_phrase("ฐานข้อมูล", "ฐานข้อมูล", 2.2, 2, &[]),
                make_phrase("database", "database", 2.0, 6, &[]),
                make_phrase("postgresql", "PostgreSQL", 2.8, 4, &[]),
                make_phrase("billing", "Billing", 2.5, 3, &[]),
            ],
            triples: vec![
                make_triple(
                    "triple:pg",
                    "billing",
                    "Billing",
                    "USES",
                    "postgresql",
                    "PostgreSQL",
                    0.9,
                ),
                make_triple(
                    "triple:db",
                    "billing",
                    "Billing",
                    "USES",
                    "database",
                    "database",
                    0.9,
                ),
            ],
            synonym_edges: vec![
                HippoSynonymEdge {
                    phrase_a: phrase_node_id("database"),
                    phrase_b: phrase_node_id("ฐานข้อมูล"),
                    similarity: 0.90,
                    reason: "lexicon_bilingual".to_string(),
                },
                HippoSynonymEdge {
                    phrase_a: phrase_node_id("postgresql"),
                    phrase_b: phrase_node_id("ฐานข้อมูล"),
                    similarity: 0.86,
                    reason: "lexicon_bilingual".to_string(),
                },
                // Duplicate lower-similarity edge should be deduped away.
                HippoSynonymEdge {
                    phrase_a: phrase_node_id("database"),
                    phrase_b: phrase_node_id("ฐานข้อมูล"),
                    similarity: 0.70,
                    reason: "char_ngram".to_string(),
                },
            ],
            ..HippoDualGraph::default()
        };

        let (scored, bridges) = score_triples_for_query(&graph, "ฐานข้อมูล", 10);
        assert_eq!(bridges.len(), 2);
        assert_eq!(bridges[0].from_phrase, "ฐานข้อมูล");
        assert_eq!(bridges[0].to_phrase, "database");
        assert!((bridges[0].similarity - 0.90).abs() < 1e-9);
        assert_eq!(bridges[0].reason, "lexicon_bilingual");
        assert_eq!(bridges[1].from_phrase, "ฐานข้อมูล");
        assert_eq!(bridges[1].to_phrase, "postgresql");
        assert!((bridges[1].similarity - 0.86).abs() < 1e-9);

        assert_eq!(scored.len(), 2);
        assert!(scored.iter().all(|t| t.via_synonym));
        assert!(scored
            .iter()
            .all(|t| t.matched_terms == vec!["ฐานข้อมูล".to_string()]));
        // Higher IDF specificity on PostgreSQL lifts triple:pg cleanly despite slightly lower sim.
        assert_eq!(scored[0].triple_id, "triple:pg");
    }

    #[test]
    fn test_predicate_intent_alignment_boost() {
        let graph = HippoDualGraph {
            phrases: vec![
                make_phrase("sqlite", "SQLite", 2.0, 2, &[]),
                make_phrase("duckdb", "DuckDB", 2.0, 2, &[]),
                make_phrase("analytics", "Analytics", 2.0, 2, &[]),
            ],
            triples: vec![
                make_triple(
                    "triple:migrated",
                    "sqlite",
                    "SQLite",
                    "MIGRATED_TO",
                    "duckdb",
                    "DuckDB",
                    0.85,
                ),
                make_triple(
                    "triple:uses",
                    "analytics",
                    "Analytics",
                    "USES",
                    "duckdb",
                    "DuckDB",
                    0.85,
                ),
                make_triple(
                    "triple:decided",
                    "analytics",
                    "Analytics",
                    "DECIDED",
                    "duckdb",
                    "DuckDB",
                    0.85,
                ),
            ],
            ..HippoDualGraph::default()
        };

        let (mig_en, _) = score_triples_for_query(&graph, "migrate DuckDB", 10);
        assert_eq!(mig_en[0].triple_id, "triple:migrated");
        assert!(mig_en[0].score > mig_en[1].score);

        let (mig_th, _) = score_triples_for_query(&graph, "ย้ายไป DuckDB", 10);
        assert_eq!(mig_th[0].triple_id, "triple:migrated");

        let (dec_en, _) = score_triples_for_query(&graph, "why choose DuckDB", 10);
        assert_eq!(dec_en[0].triple_id, "triple:decided");

        let (dep_th, _) = score_triples_for_query(&graph, "พึ่งพา DuckDB", 10);
        assert_eq!(dep_th[0].triple_id, "triple:uses");
    }

    #[test]
    fn test_deterministic_tie_breaking_and_truncation() {
        let graph = HippoDualGraph {
            phrases: vec![
                make_phrase("duckdb", "DuckDB", 2.0, 2, &[]),
                make_phrase("servicea", "ServiceA", 2.0, 2, &[]),
                make_phrase("serviceb", "ServiceB", 2.0, 2, &[]),
                make_phrase("servicec", "ServiceC", 2.0, 2, &[]),
            ],
            triples: vec![
                make_triple(
                    "triple:c",
                    "servicec",
                    "ServiceC",
                    "USES",
                    "duckdb",
                    "DuckDB",
                    0.8,
                ),
                make_triple(
                    "triple:a",
                    "servicea",
                    "ServiceA",
                    "USES",
                    "duckdb",
                    "DuckDB",
                    0.8,
                ),
                make_triple(
                    "triple:b",
                    "serviceb",
                    "ServiceB",
                    "USES",
                    "duckdb",
                    "DuckDB",
                    0.8,
                ),
                make_triple(
                    "triple:zero",
                    "servicea",
                    "ServiceA",
                    "USES",
                    "duckdb",
                    "DuckDB",
                    0.0,
                ),
                make_triple(
                    "triple:nan",
                    "servicea",
                    "ServiceA",
                    "USES",
                    "duckdb",
                    "DuckDB",
                    f64::NAN,
                ),
            ],
            ..HippoDualGraph::default()
        };

        let (scored, _) = score_triples_for_query(&graph, "DuckDB", 2);
        assert_eq!(scored.len(), 2);
        assert_eq!(scored[0].triple_id, "triple:a");
        assert_eq!(scored[1].triple_id, "triple:b");

        // `max_candidates == 0` still retains at least 1 candidate per `max_candidates.max(1)`.
        let (min_one, _) = score_triples_for_query(&graph, "DuckDB", 0);
        assert_eq!(min_one.len(), 1);
        assert_eq!(min_one[0].triple_id, "triple:a");
    }
}
