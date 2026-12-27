//! Pure-Rust bilingual (EN + TH) Evidence-Sufficiency Inspector for Phase 46
//! Wave-2 Inhibitory Re-Seeded PPR.
//!
//! Evaluates whether a Wave-1 neuro-hippocampal retrieval response sufficiently
//! covers all query facets (including 1-hop Thai<->EN synonym edges), detects
//! high PPR entropy or active-vs-superseded temporal belief conflicts, and
//! extracts salient unseen bridge terms for Hop-2 re-seeding.

use crate::graphrag::hippo::{
    canonicalize_phrase, phrase_node_id, HippoDualGraph, HippoEdgeKind, HippoNodeKind,
    HippoPhraseNode, HippoQueryResponse, HippoRetrievalHit,
};
use crate::rag::prospective_types::{EvidenceSufficiencyReport, Wave2PprConfig};
use crate::rag::tokenizer::{is_stopword, stem_english_token, tokenize_normalized};
use crate::redact::redact_secrets;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};

/// Maximum distinct query facets tracked per query.
const MAX_QUERY_FACETS: usize = 12;

/// Number of top Wave-1 hits inspected when mining unseen bridge terms.
const TOP_BRIDGE_HITS: usize = 4;

/// Maximum character length allowed for a bridge term candidate.
const MAX_BRIDGE_TERM_CHARS: usize = 80;

/// Maximum `[[Wikilink]]` targets extracted per text field.
const MAX_WIKILINKS_PER_FIELD: usize = 16;

/// Clamp and sanitize `Wave2PprConfig` fields to their documented bounds,
/// falling back to defaults when floating-point fields are non-finite.
fn sanitize_wave2_config(cfg: &Wave2PprConfig) -> Wave2PprConfig {
    cfg.sanitized()
}

#[inline]
fn round6(value: f64) -> f64 {
    if !value.is_finite() {
        return 0.0;
    }
    (value * 1_000_000.0).round() / 1_000_000.0
}

#[inline]
fn strip_phrase_prefix(raw: &str) -> &str {
    raw.strip_prefix("phrase:").unwrap_or(raw)
}

#[inline]
fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

fn trim_outer_brackets_and_punct(raw: &str) -> &str {
    raw.trim_matches(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '.' | ','
                    | ';'
                    | ':'
                    | '!'
                    | '?'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '"'
                    | '\''
                    | '`'
                    | '<'
                    | '>'
                    | '*'
                    | '|'
                    | '~'
                    | '“'
                    | '”'
                    | '‘'
                    | '’'
                    | '«'
                    | '»'
                    | 'ๆ'
            )
    })
}

/// Normalize text into a space-delimited lowercase form suitable for boundary-aware
/// phrase matching without truncating long passages.
fn normalize_for_phrase_match(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = true;
    for ch in text.to_lowercase().chars() {
        if ch.is_alphanumeric() || is_thai_char(ch) || matches!(ch, '.' | '+' | '#') {
            out.push(ch);
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim_end().to_string()
}

/// Check whether `needle` (already lowercased) appears inside `haystack` (already lowercased)
/// on ASCII word boundaries (for ASCII needles) or as a direct substring (for non-ASCII/Thai).
fn find_phrase_boundary(haystack: &str, needle: &str) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    if !needle.is_ascii() {
        return haystack.find(needle);
    }

    let bytes = haystack.as_bytes();
    let mut offset = 0usize;
    while let Some(rel) = haystack[offset..].find(needle) {
        let start = offset + rel;
        let end = start + needle.len();
        let left_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return Some(start);
        }
        offset = start + 1;
    }
    None
}

fn contains_phrase_boundary(haystack: &str, needle: &str) -> bool {
    find_phrase_boundary(haystack, needle).is_some()
}

/// Split a single whitespace segment when it mixes Thai and ASCII runs without spaces
/// (e.g. `"ระบบDuckDB"` -> `["ระบบ", "DuckDB"]`), while preserving pure-script tokens intact.
fn split_script_transitions(segment: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut prev_thai: Option<bool> = None;

    for (idx, ch) in segment.char_indices() {
        let curr_thai = is_thai_char(ch);
        if prev_thai.is_some_and(|was_thai| {
            was_thai != curr_thai && (curr_thai || ch.is_ascii_alphanumeric())
        }) {
            let slice = &segment[start..idx];
            if !slice.is_empty() {
                parts.push(slice);
            }
            start = idx;
        }
        if curr_thai || ch.is_ascii_alphanumeric() {
            prev_thai = Some(curr_thai);
        }
    }

    if start < segment.len() {
        parts.push(&segment[start..]);
    }
    parts
}

fn is_valid_facet_term(term: &str) -> bool {
    if term.is_empty() || is_stopword(term) {
        return false;
    }
    if term.is_ascii() && term.len() < 2 {
        return false;
    }
    !term
        .chars()
        .all(|c| c.is_ascii_digit() || c.is_ascii_punctuation() || c.is_whitespace())
}

/// Extracts up to 12 distinct, deterministic bilingual (EN + TH) query facets.
///
/// Splits the query on whitespace, strips punctuation and brackets, filters out
/// English/Thai stopwords and single-character ASCII noise, canonicalizes via
/// [`canonicalize_phrase`] (with fallback to [`tokenize_normalized`]), and detects
/// multi-word phrases already indexed in `graph.phrases` without duplicating their
/// constituent single tokens.
pub fn extract_query_facets(query: &str, graph: Option<&HippoDualGraph>) -> Vec<String> {
    let (redacted_query, _) = redact_secrets(query);
    let cleaned_query = redacted_query.replace("[REDACTED]", " ");
    let trimmed = cleaned_query.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let query_norm = normalize_for_phrase_match(trimmed);

    // 1. Detect multi-word phrases present in `graph.phrases` matched in the query.
    let mut multiword_matches: Vec<(usize, String)> = Vec::new();
    let mut multiword_by_first_word: HashMap<String, Vec<String>> = HashMap::new();
    let mut captured_single_tokens: HashSet<String> = HashSet::new();

    if let Some(g) = graph {
        let mut raw_matches: Vec<(usize, Reverse<usize>, String)> = Vec::new();
        let mut seen_mw: HashSet<&str> = HashSet::new();
        for phrase in &g.phrases {
            let canon = phrase.canonical.as_str();
            if !canon.contains(' ') || !seen_mw.insert(canon) {
                continue;
            }
            let has_content = canon.split_whitespace().any(is_valid_facet_term);
            if !has_content {
                continue;
            }
            if let Some(pos) = find_phrase_boundary(&query_norm, canon) {
                raw_matches.push((pos, Reverse(canon.len()), canon.to_string()));
            }
        }
        raw_matches.sort();

        let mut covered_end = 0usize;
        for (pos, _, canon) in raw_matches {
            if pos < covered_end {
                continue;
            }
            covered_end = pos + canon.len();
            if let Some(first_word) = canon.split_whitespace().next() {
                multiword_by_first_word
                    .entry(first_word.to_string())
                    .or_default()
                    .push(canon.clone());
            }
            for part in canon.split_whitespace() {
                captured_single_tokens.insert(part.to_string());
            }
            multiword_matches.push((pos, canon));
        }
    }

    // 2. Walk whitespace segments in deterministic left-to-right order.
    let mut facets: Vec<String> = Vec::with_capacity(MAX_QUERY_FACETS);
    let mut seen: HashSet<String> = HashSet::new();

    for raw_seg in trimmed.split_whitespace() {
        if facets.len() >= MAX_QUERY_FACETS {
            break;
        }
        let stripped = trim_outer_brackets_and_punct(raw_seg);
        if stripped.is_empty() {
            continue;
        }

        for piece in split_script_transitions(stripped) {
            if facets.len() >= MAX_QUERY_FACETS {
                break;
            }
            let piece_clean = trim_outer_brackets_and_punct(piece);
            if piece_clean.is_empty() {
                continue;
            }
            let piece_lower = piece_clean.to_lowercase();
            if is_stopword(&piece_lower) || (piece_lower.is_ascii() && piece_lower.len() < 2) {
                continue;
            }

            let canon = canonicalize_phrase(piece_clean);

            // If this token initiates a matched multi-word graph phrase, emit the
            // multi-word phrase in place of its constituent single tokens.
            if let Some(phrases) = multiword_by_first_word.get(&canon) {
                for mw in phrases {
                    if facets.len() >= MAX_QUERY_FACETS {
                        break;
                    }
                    if seen.insert(mw.clone()) {
                        facets.push(mw.clone());
                    }
                }
            }
            if captured_single_tokens.contains(&canon) {
                continue;
            }

            if is_valid_facet_term(&canon) {
                // For long unbroken Thai clauses, prefer indexed Thai phrases from the graph
                // when available so compound queries decompose cleanly.
                if let Some(g) = graph.filter(|_| !canon.is_ascii() && canon.chars().count() > 16) {
                    let mut thai_hits: Vec<(usize, Reverse<usize>, &str)> = g
                        .phrases
                        .iter()
                        .filter(|p| !p.canonical.is_ascii() && is_valid_facet_term(&p.canonical))
                        .filter_map(|p| {
                            canon
                                .find(p.canonical.as_str())
                                .map(|pos| (pos, Reverse(p.canonical.len()), p.canonical.as_str()))
                        })
                        .collect();
                    thai_hits.sort();
                    if !thai_hits.is_empty() {
                        let mut next_pos = 0usize;
                        for (pos, _, th_canon) in thai_hits {
                            if facets.len() >= MAX_QUERY_FACETS {
                                break;
                            }
                            if pos < next_pos {
                                continue;
                            }
                            next_pos = pos + th_canon.len();
                            if seen.insert(th_canon.to_string()) {
                                facets.push(th_canon.to_string());
                            }
                        }
                        continue;
                    }
                }

                if seen.insert(canon.clone()) {
                    facets.push(canon);
                }
            } else {
                // Fallback to content tokens when punctuation/symbol wrappers empty out `canon`.
                for tok in tokenize_normalized(piece_clean) {
                    if facets.len() >= MAX_QUERY_FACETS {
                        break;
                    }
                    if !is_valid_facet_term(&tok) || captured_single_tokens.contains(&tok) {
                        continue;
                    }
                    if seen.insert(tok.clone()) {
                        facets.push(tok);
                    }
                }
            }
        }
    }

    // 3. Emit any remaining matched multi-word phrases whose leading token was joined by punctuation.
    for (_, mw) in multiword_matches {
        if facets.len() >= MAX_QUERY_FACETS {
            break;
        }
        if seen.insert(mw.clone()) {
            facets.push(mw);
        }
    }

    facets
}

/// Extract `[[Wikilink]]` targets (stripping `|alias` and `#section`) from already-redacted text.
fn extract_wikilinks(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    while offset < text.len() && out.len() < MAX_WIKILINKS_PER_FIELD {
        let Some(open_rel) = text[offset..].find("[[") else {
            break;
        };
        let start = offset + open_rel + 2;
        let Some(close_rel) = text[start..].find("]]") else {
            break;
        };
        let inner = &text[start..start + close_rel];
        offset = start + close_rel + 2;

        let target = inner
            .split('|')
            .next()
            .unwrap_or("")
            .split('#')
            .next()
            .unwrap_or("")
            .trim();
        if !target.is_empty() && target.chars().count() <= MAX_BRIDGE_TERM_CHARS {
            out.push(target.to_string());
        }
    }
    out
}

/// Returns `true` for ASCII CamelCase / PascalCase / acronym-prefixed identifiers
/// (e.g. `KraitVault`, `TargetVault`, `DuckDB`, `SQLite`, `HippoRAG`, `wave2Ppr`)
/// while excluding plain sentence-initial words like `"The"` or `"Migration"`.
fn is_camel_case_identifier(word: &str) -> bool {
    if word.len() < 3 || word.len() > MAX_BRIDGE_TERM_CHARS || !word.is_ascii() {
        return false;
    }
    let bytes = word.as_bytes();
    if !bytes[0].is_ascii_alphabetic() {
        return false;
    }
    if !bytes.iter().all(u8::is_ascii_alphanumeric) {
        return false;
    }
    let has_upper = bytes.iter().any(u8::is_ascii_uppercase);
    let has_lower = bytes.iter().any(u8::is_ascii_lowercase);
    if !has_upper || !has_lower {
        return false;
    }

    // Require an internal case transition: either `lower/digit -> UPPER` (e.g. `KraitVault`, `wave2Ppr`)
    // or `UPPER -> UPPER -> lower` (e.g. `SQLite`, `HTTPServer`).
    for i in 1..bytes.len() {
        if bytes[i].is_ascii_uppercase()
            && (bytes[i - 1].is_ascii_lowercase() || bytes[i - 1].is_ascii_digit())
        {
            return true;
        }
        if i >= 2
            && bytes[i].is_ascii_lowercase()
            && bytes[i - 1].is_ascii_uppercase()
            && bytes[i - 2].is_ascii_uppercase()
        {
            return true;
        }
    }
    false
}

/// Extract CamelCase identifiers from already-redacted text.
fn extract_camel_case_identifiers(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| !c.is_ascii_alphanumeric()) {
        if is_camel_case_identifier(raw) {
            out.push(raw.to_string());
        }
    }
    out
}

/// Parse subject and object endpoints out of a formatted `matched_triples` entry
/// (`"Subject -[PREDICATE]-> Object"`).
fn extract_triple_endpoints(triple: &str) -> Vec<String> {
    let mut out = Vec::new();
    if let Some((subj, rest)) = triple.split_once("-[") {
        let s = subj.trim();
        if !s.is_empty() {
            out.push(s.to_string());
        }
        if let Some((_, obj)) = rest.split_once("]->") {
            let o = obj.trim();
            if !o.is_empty() {
                out.push(o.to_string());
            }
        }
        return out;
    }
    if let Some((subj, obj)) = triple.split_once("->") {
        let s = subj.trim();
        let o = obj.trim();
        if !s.is_empty() {
            out.push(s.to_string());
        }
        if !o.is_empty() {
            out.push(o.to_string());
        }
    }
    out
}

fn is_noisy_bridge_surface(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().count() > MAX_BRIDGE_TERM_CHARS {
        return true;
    }
    if trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("[[")
        || trimmed.contains("]]")
    {
        return true;
    }
    let lower = trimmed.to_lowercase();
    lower == "[redacted]"
        || lower.contains("file:")
        || lower.contains("project:")
        || lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("passage:")
        || lower.starts_with("supernode:")
}

fn prefers_bridge_display(candidate: &str, existing: &str) -> bool {
    if existing.is_empty() {
        return !candidate.is_empty();
    }
    let cand_mixed = candidate.chars().any(char::is_uppercase)
        && candidate.chars().any(char::is_lowercase);
    let exist_mixed = existing.chars().any(char::is_uppercase)
        && existing.chars().any(char::is_lowercase);
    if cand_mixed && !exist_mixed {
        return true;
    }
    if !cand_mixed && exist_mixed {
        return false;
    }
    let cand_upper = candidate.chars().any(char::is_uppercase);
    let exist_upper = existing.chars().any(char::is_uppercase);
    cand_upper && !exist_upper
}

struct BridgeAccum {
    canonical: String,
    display: String,
    hit_freq: usize,
}

/// Extracts salient unseen bridge terms from the top 4 Wave-1 retrieval hits
/// (and optional 1-hop `Factual`/`Causal`/`Synonymy`/`LatentBridge` graph neighbors)
/// to re-seed Wave-2 Inhibitory PPR.
///
/// Excludes terms already present in `query`, noisy filesystem/project paths, and
/// stopwords; deduplicates case-insensitively; sorts by hit frequency descending
/// then canonical name ascending; redacts secrets via [`redact_secrets`]; and caps
/// results at `max_terms`.
pub fn extract_missing_bridge_terms(
    query: &str,
    hits: &[HippoRetrievalHit],
    graph: Option<&HippoDualGraph>,
    max_terms: usize,
) -> Vec<String> {
    if max_terms == 0 || hits.is_empty() {
        return Vec::new();
    }

    let query_lower = query.to_lowercase();
    let query_facets: HashSet<String> = extract_query_facets(query, graph).into_iter().collect();
    let query_tokens: HashSet<String> = tokenize_normalized(query).into_iter().collect();
    let query_stems: HashSet<String> = query_tokens
        .iter()
        .filter(|t| t.is_ascii())
        .map(|t| stem_english_token(t))
        .collect();

    let phrase_by_id: HashMap<&str, &HippoPhraseNode> = match graph {
        Some(g) => g.phrases.iter().map(|p| (p.id.as_str(), p)).collect(),
        None => HashMap::new(),
    };
    let hit_namespaces: HashSet<&str> = hits
        .iter()
        .map(|h| h.namespace.as_str())
        .filter(|ns| !ns.is_empty())
        .collect();
    let phrase_allowed_for_hit = |node: Option<&HippoPhraseNode>, hit_ns: &str| -> bool {
        let Some(p) = node else {
            return true;
        };
        if p.namespaces.is_empty() {
            return true;
        }
        if !hit_ns.is_empty() && p.namespaces.iter().any(|ns| ns == hit_ns) {
            return true;
        }
        if !hit_namespaces.is_empty() {
            return p
                .namespaces
                .iter()
                .any(|ns| hit_namespaces.contains(ns.as_str()));
        }
        true
    };

    let mut accums: HashMap<String, BridgeAccum> = HashMap::new();

    for hit in hits.iter().take(TOP_BRIDGE_HITS) {
        let mut hit_candidates: Vec<String> = Vec::new();

        // 1. Matched phrases on the hit.
        for mp in &hit.matched_phrases {
            let safe = redact_secrets(strip_phrase_prefix(mp)).0;
            hit_candidates.push(safe);
        }

        // 2. Subject & object endpoints of matched triples.
        for triple in &hit.matched_triples {
            let safe_triple = redact_secrets(triple).0;
            hit_candidates.extend(extract_triple_endpoints(&safe_triple));
        }

        // 3. `[[Wikilink]]` targets and CamelCase identifiers in `doc_title` and `preview`.
        let safe_title = redact_secrets(&hit.doc_title).0;
        let safe_preview = redact_secrets(&hit.preview).0;
        hit_candidates.extend(extract_wikilinks(&safe_title));
        hit_candidates.extend(extract_wikilinks(&safe_preview));
        hit_candidates.extend(extract_camel_case_identifiers(&safe_title));
        hit_candidates.extend(extract_camel_case_identifiers(&safe_preview));

        // 4. 1-hop Factual / Causal / Synonymy / LatentBridge neighbors of the hit's matched phrases.
        if let Some(g) = graph {
            for mp in &hit.matched_phrases {
                let mp_canon = canonicalize_phrase(strip_phrase_prefix(mp));
                if mp_canon.is_empty() {
                    continue;
                }
                let pid = phrase_node_id(&mp_canon);

                if let Some(neighbors) = g.adjacency.neighbors.get(&pid) {
                    for adj in neighbors {
                        if adj.is_superseded || adj.target_kind != HippoNodeKind::Phrase {
                            continue;
                        }
                        if !matches!(
                            adj.edge_kind,
                            HippoEdgeKind::Factual
                                | HippoEdgeKind::Causal
                                | HippoEdgeKind::Synonymy
                                | HippoEdgeKind::LatentBridge
                        ) {
                            continue;
                        }
                        let neighbor_node = phrase_by_id.get(adj.target_id.as_str()).copied();
                        if !phrase_allowed_for_hit(neighbor_node, &hit.namespace) {
                            continue;
                        }
                        let raw_label = neighbor_node
                            .map(|p| p.surface.as_str())
                            .unwrap_or_else(|| strip_phrase_prefix(&adj.target_id));
                        hit_candidates.push(redact_secrets(raw_label).0);
                    }
                } else if g.adjacency.neighbors.is_empty() {
                    // Fallback when a graph snapshot has triples/synonyms without prebuilt adjacency.
                    for triple in &g.triples {
                        if triple.temporal_status.eq_ignore_ascii_case("superseded") {
                            continue;
                        }
                        if !hit_namespaces.is_empty()
                            && !triple.namespace.is_empty()
                            && !hit_namespaces.contains(triple.namespace.as_str())
                        {
                            continue;
                        }
                        if triple.subject_id == pid {
                            if !phrase_allowed_for_hit(
                                phrase_by_id.get(triple.object_id.as_str()).copied(),
                                &hit.namespace,
                            ) {
                                continue;
                            }
                            hit_candidates.push(redact_secrets(&triple.object).0);
                        } else if triple.object_id == pid {
                            if !phrase_allowed_for_hit(
                                phrase_by_id.get(triple.subject_id.as_str()).copied(),
                                &hit.namespace,
                            ) {
                                continue;
                            }
                            hit_candidates.push(redact_secrets(&triple.subject).0);
                        }
                    }
                    for edge in &g.synonym_edges {
                        let neighbor_id = if edge.phrase_a == pid {
                            edge.phrase_b.as_str()
                        } else if edge.phrase_b == pid {
                            edge.phrase_a.as_str()
                        } else {
                            continue;
                        };
                        let neighbor_node = phrase_by_id.get(neighbor_id).copied();
                        if !phrase_allowed_for_hit(neighbor_node, &hit.namespace) {
                            continue;
                        }
                        let label = neighbor_node
                            .map(|p| p.surface.as_str())
                            .unwrap_or_else(|| strip_phrase_prefix(neighbor_id));
                        hit_candidates.push(redact_secrets(label).0);
                    }
                }
            }
        }

        // Deduplicate candidates per hit so `hit_freq` measures frequency across distinct hits.
        let mut seen_in_hit: HashSet<String> = HashSet::new();
        for raw in hit_candidates {
            let (redacted, redactions) = redact_secrets(raw.trim());
            let redacted_trimmed = strip_phrase_prefix(redacted.trim()).trim();
            if redacted_trimmed.is_empty() || is_noisy_bridge_surface(redacted_trimmed) {
                continue;
            }
            if redactions > 0 || redacted_trimmed.contains("[REDACTED]") {
                let remaining = redacted_trimmed.replace("[REDACTED]", "");
                if remaining.trim().is_empty() {
                    continue;
                }
            }

            let clean = if redacted_trimmed.contains("[REDACTED]") {
                redacted_trimmed
            } else {
                trim_outer_brackets_and_punct(redacted_trimmed).trim()
            };
            if clean.is_empty() || is_noisy_bridge_surface(clean) {
                continue;
            }

            let lower = clean.to_lowercase();
            let canon = canonicalize_phrase(clean);
            if !is_valid_facet_term(&canon) || is_stopword(&lower) {
                continue;
            }

            // Exclude terms already present in the user query.
            let already_in_query = query_lower.contains(&lower)
                || query_lower.contains(&canon)
                || query_facets.contains(&canon)
                || query_tokens.contains(&canon)
                || (canon.is_ascii()
                    && !canon.contains(' ')
                    && query_stems.contains(&stem_english_token(&canon)));
            if already_in_query {
                continue;
            }

            let display = redact_secrets(clean).0;
            if display.is_empty() || display.eq_ignore_ascii_case("[redacted]") {
                continue;
            }

            if let Some(entry) = accums.get_mut(&canon) {
                if prefers_bridge_display(&display, &entry.display) {
                    entry.display = display;
                }
                if seen_in_hit.insert(canon) {
                    entry.hit_freq += 1;
                }
            } else if seen_in_hit.insert(canon.clone()) {
                accums.insert(
                    canon.clone(),
                    BridgeAccum {
                        canonical: canon,
                        display,
                        hit_freq: 1,
                    },
                );
            }
        }
    }

    let mut ranked: Vec<BridgeAccum> = accums.into_values().collect();
    ranked.sort_by(|a, b| {
        b.hit_freq
            .cmp(&a.hit_freq)
            .then_with(|| a.canonical.cmp(&b.canonical))
    });
    ranked.truncate(max_terms);
    ranked
        .into_iter()
        .map(|entry| redact_secrets(&entry.display).0)
        .collect()
}

/// Build a bidirectional 1-hop synonym lookup table (`canonical -> Vec<canonical>`)
/// from `graph.synonym_edges` and any `Synonymy` adjacency edges.
fn build_synonym_map(graph: Option<&HippoDualGraph>) -> HashMap<String, Vec<String>> {
    let mut map: HashMap<String, Vec<String>> = HashMap::new();
    let Some(g) = graph else {
        return map;
    };

    let mut add_pair = |raw_a: &str, raw_b: &str| {
        let a = canonicalize_phrase(strip_phrase_prefix(raw_a));
        let b = canonicalize_phrase(strip_phrase_prefix(raw_b));
        if a.is_empty() || b.is_empty() || a == b {
            return;
        }
        let entry_a = map.entry(a.clone()).or_default();
        if !entry_a.contains(&b) {
            entry_a.push(b.clone());
        }
        let entry_b = map.entry(b).or_default();
        if !entry_b.contains(&a) {
            entry_b.push(a);
        }
    };

    for edge in &g.synonym_edges {
        add_pair(&edge.phrase_a, &edge.phrase_b);
    }

    for (node_id, neighbors) in &g.adjacency.neighbors {
        for adj in neighbors {
            if adj.edge_kind == HippoEdgeKind::Synonymy && adj.target_kind == HippoNodeKind::Phrase
            {
                add_pair(node_id, &adj.target_id);
            }
        }
    }

    map
}

struct HitEvidence {
    lower_text: String,
    norm_text: String,
    tokens: HashSet<String>,
    exact_phrases: HashSet<String>,
    synonym_terms: HashSet<String>,
}

fn direct_or_token_matches(
    lower_text: &str,
    norm_text: &str,
    tokens: &HashSet<String>,
    exact_phrases: &HashSet<String>,
    term: &str,
) -> bool {
    if term.is_empty() {
        return false;
    }
    if exact_phrases.contains(term) {
        return true;
    }
    if contains_phrase_boundary(lower_text, term) || contains_phrase_boundary(norm_text, term) {
        return true;
    }

    // For multi-word terms, require every non-stopword constituent token to match.
    if term.contains(' ') {
        let parts: Vec<&str> = term
            .split_whitespace()
            .filter(|w| is_valid_facet_term(w))
            .collect();
        return !parts.is_empty()
            && parts
                .iter()
                .all(|w| direct_or_token_matches(lower_text, norm_text, tokens, exact_phrases, w));
    }

    if tokens.contains(term) {
        return true;
    }

    // Morphological ASCII stem match (e.g., "migrating" <-> "migrated").
    if term.is_ascii() {
        let stem = stem_english_token(term);
        if !stem.is_empty() && tokens.contains(&stem) {
            return true;
        }
    }

    false
}

fn build_hit_evidence(
    hit: &HippoRetrievalHit,
    synonym_map: &HashMap<String, Vec<String>>,
) -> HitEvidence {
    let combined = format!(
        "{} {} {} {}",
        hit.doc_title,
        hit.preview,
        hit.matched_phrases.join(" "),
        hit.matched_triples.join(" ")
    );
    let lower_text = combined.to_lowercase();
    let norm_text = normalize_for_phrase_match(&combined);

    let mut tokens: HashSet<String> = HashSet::new();
    for tok in tokenize_normalized(&combined) {
        if tok.is_ascii() {
            tokens.insert(stem_english_token(&tok));
        }
        tokens.insert(tok);
    }

    let mut exact_phrases: HashSet<String> = HashSet::new();
    for mp in &hit.matched_phrases {
        let canon = canonicalize_phrase(strip_phrase_prefix(mp));
        if !canon.is_empty() {
            if canon.is_ascii() && !canon.contains(' ') {
                tokens.insert(stem_english_token(&canon));
            }
            tokens.insert(canon.clone());
            exact_phrases.insert(canon);
        }
    }
    for triple in &hit.matched_triples {
        for endpoint in extract_triple_endpoints(triple) {
            let canon = canonicalize_phrase(&endpoint);
            if !canon.is_empty() {
                if canon.is_ascii() && !canon.contains(' ') {
                    tokens.insert(stem_english_token(&canon));
                }
                tokens.insert(canon.clone());
                exact_phrases.insert(canon);
            }
        }
    }

    let mut synonym_terms: HashSet<String> = HashSet::new();
    for (src, targets) in synonym_map {
        if direct_or_token_matches(&lower_text, &norm_text, &tokens, &exact_phrases, src) {
            for target in targets {
                synonym_terms.insert(target.clone());
                if target.is_ascii() && !target.contains(' ') {
                    synonym_terms.insert(stem_english_token(target));
                }
            }
        }
    }

    HitEvidence {
        lower_text,
        norm_text,
        tokens,
        exact_phrases,
        synonym_terms,
    }
}

fn hit_covers_facet(
    ev: &HitEvidence,
    facet: &str,
    synonym_map: &HashMap<String, Vec<String>>,
) -> bool {
    if direct_or_token_matches(
        &ev.lower_text,
        &ev.norm_text,
        &ev.tokens,
        &ev.exact_phrases,
        facet,
    ) {
        return true;
    }

    if ev.synonym_terms.contains(facet) {
        return true;
    }
    if facet.is_ascii() && !facet.contains(' ') && ev.synonym_terms.contains(&stem_english_token(facet))
    {
        return true;
    }

    if let Some(synonyms) = synonym_map.get(facet) {
        for syn in synonyms {
            if direct_or_token_matches(
                &ev.lower_text,
                &ev.norm_text,
                &ev.tokens,
                &ev.exact_phrases,
                syn,
            ) {
                return true;
            }
        }
    }

    // For multi-word facets, also allow every non-stopword constituent word to be covered
    // via direct, token, or bilingual synonym match within the same hit.
    if facet.contains(' ') {
        let words: Vec<&str> = facet
            .split_whitespace()
            .filter(|w| is_valid_facet_term(w))
            .collect();
        if !words.is_empty() && words.iter().all(|w| hit_covers_facet(ev, w, synonym_map)) {
            return true;
        }
    }

    false
}

/// Evaluates whether a Wave-1 `HippoQueryResponse` provides sufficient bilingual
/// evidence for `query` or should trigger Wave-2 Inhibitory Re-Seeded PPR.
pub fn assess_evidence_sufficiency(
    query: &str,
    wave_resp: &HippoQueryResponse,
    graph: Option<&HippoDualGraph>,
    cfg: &Wave2PprConfig,
) -> EvidenceSufficiencyReport {
    let cfg = sanitize_wave2_config(cfg);
    let facets = extract_query_facets(query, graph);
    let synonym_map = build_synonym_map(graph);

    let hit_evidences: Vec<HitEvidence> = wave_resp
        .hits
        .iter()
        .map(|hit| build_hit_evidence(hit, &synonym_map))
        .collect();

    let mut covered_facets = Vec::new();
    let mut uncovered_facets = Vec::new();

    for facet in &facets {
        let covered = hit_evidences
            .iter()
            .any(|ev| hit_covers_facet(ev, facet, &synonym_map));
        if covered {
            covered_facets.push(facet.clone());
        } else {
            uncovered_facets.push(facet.clone());
        }
    }

    let total_facets = facets.len();
    let facet_coverage_ratio = if total_facets == 0 {
        1.0
    } else {
        round6(covered_facets.len() as f64 / total_facets as f64)
    };

    let ppr_entropy = if wave_resp.ppr_entropy.is_finite() {
        round6(wave_resp.ppr_entropy.clamp(0.0, 1.0))
    } else {
        0.0
    };

    let temporal_conflict_detected = wave_resp.hits.iter().any(|h| h.is_superseded)
        && wave_resp.hits.iter().any(|h| !h.is_superseded);

    let missing_bridge_terms =
        extract_missing_bridge_terms(query, &wave_resp.hits, graph, cfg.max_bridge_terms);

    let unexplored_hop2_bridge = graph.is_some_and(|g| {
        if missing_bridge_terms.is_empty() || wave_resp.hits.is_empty() {
            return false;
        }
        let hit_namespaces: HashSet<&str> = wave_resp
            .hits
            .iter()
            .map(|h| h.namespace.as_str())
            .filter(|ns| !ns.is_empty())
            .collect();
        let top3_passages: HashSet<&str> = wave_resp
            .hits
            .iter()
            .take(3)
            .map(|h| h.passage_id.as_str())
            .collect();
        let active_passages: HashSet<&str> = g
            .passages
            .iter()
            .filter(|p| {
                !p.is_superseded
                    && (hit_namespaces.is_empty()
                        || hit_namespaces.contains(p.namespace.as_str()))
            })
            .map(|p| p.id.as_str())
            .collect();
        let phrase_by_id: HashMap<&str, &HippoPhraseNode> =
            g.phrases.iter().map(|p| (p.id.as_str(), p)).collect();
        for term in &missing_bridge_terms {
            let canon = canonicalize_phrase(term);
            if canon.is_empty() {
                continue;
            }
            let pid = phrase_node_id(&canon);
            let Some(pnode) = phrase_by_id.get(pid.as_str()) else {
                continue;
            };
            if pnode.doc_freq == 0 || pnode.doc_freq > 8 {
                continue;
            }
            if !hit_namespaces.is_empty()
                && !pnode.namespaces.is_empty()
                && !pnode
                    .namespaces
                    .iter()
                    .any(|ns| hit_namespaces.contains(ns.as_str()))
            {
                continue;
            }
            let reaches_unseen_passage = pnode.passage_ids.iter().any(|pass_id| {
                active_passages.contains(pass_id.as_str())
                    && !top3_passages.contains(pass_id.as_str())
            }) || g.containment_edges.iter().any(|edge| {
                edge.phrase_id == pid
                    && active_passages.contains(edge.passage_id.as_str())
                    && !top3_passages.contains(edge.passage_id.as_str())
            });
            if reaches_unseen_passage {
                return true;
            }
        }
        false
    });

    let mut trigger_reasons = Vec::new();
    if !uncovered_facets.is_empty() && facet_coverage_ratio < cfg.min_facet_coverage {
        trigger_reasons.push("uncovered_query_facets".to_string());
    }
    if ppr_entropy >= cfg.max_ppr_entropy && !wave_resp.hits.is_empty() {
        trigger_reasons.push("high_ppr_entropy".to_string());
    }
    if wave_resp.hits.len() < cfg.min_hits {
        trigger_reasons.push("sparse_wave1_hits".to_string());
    }
    if temporal_conflict_detected {
        trigger_reasons.push("temporal_belief_conflict".to_string());
    }
    if unexplored_hop2_bridge {
        trigger_reasons.push("unexplored_hop2_bridge".to_string());
    }

    let needs_wave2 = cfg.enabled
        && !trigger_reasons.is_empty()
        && (!uncovered_facets.is_empty()
            || !missing_bridge_terms.is_empty()
            || wave_resp.hits.len() < cfg.min_hits
            || temporal_conflict_detected);

    EvidenceSufficiencyReport {
        total_facets,
        covered_facets,
        uncovered_facets,
        facet_coverage_ratio,
        ppr_entropy,
        temporal_conflict_detected,
        missing_bridge_terms,
        needs_wave2,
        trigger_reasons,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphrag::hippo::{HippoAdjEntry, HippoAdjacency, HippoSynonymEdge};
    use std::collections::BTreeMap;

    fn sample_phrase(surface: &str, canonical: &str) -> HippoPhraseNode {
        HippoPhraseNode {
            id: phrase_node_id(canonical),
            surface: surface.to_string(),
            canonical: canonical.to_string(),
            aliases: Vec::new(),
            entity_type: "concept".to_string(),
            doc_freq: 1,
            idf_weight: 1.5,
            namespaces: vec!["default".to_string()],
            passage_ids: vec!["passage:c1".to_string()],
            degree: 1,
        }
    }

    fn sample_hit(
        rank: usize,
        doc_title: &str,
        preview: &str,
        matched_phrases: &[&str],
        matched_triples: &[&str],
        is_superseded: bool,
    ) -> HippoRetrievalHit {
        HippoRetrievalHit {
            rank,
            passage_id: format!("passage:c{rank}"),
            chunk_id: format!("c{rank}"),
            doc_id: format!("doc-{rank}"),
            doc_title: doc_title.to_string(),
            namespace: "default".to_string(),
            preview: preview.to_string(),
            score: 1.0 / (rank.max(1) as f64),
            ppr_score: 0.4,
            direct_passage_score: 0.5,
            phrase_bridge_score: 0.3,
            is_superseded,
            matched_triples: matched_triples.iter().map(|s| (*s).to_string()).collect(),
            matched_phrases: matched_phrases.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    fn sample_response(hits: Vec<HippoRetrievalHit>, ppr_entropy: f64) -> HippoQueryResponse {
        HippoQueryResponse {
            query: "test".to_string(),
            hits,
            ppr_entropy,
            ..HippoQueryResponse::default()
        }
    }

    #[test]
    fn test_bilingual_facet_extraction_and_coverage_ratio() {
        let graph = HippoDualGraph {
            phrases: vec![
                sample_phrase("ฐานข้อมูล", "ฐานข้อมูล"),
                sample_phrase("Database", "database"),
                sample_phrase("Knowledge Graph", "knowledge graph"),
            ],
            synonym_edges: vec![HippoSynonymEdge {
                phrase_a: phrase_node_id("database"),
                phrase_b: phrase_node_id("ฐานข้อมูล"),
                similarity: 0.90,
                reason: "lexicon_bilingual".to_string(),
            }],
            ..HippoDualGraph::default()
        };

        // Multi-word graph phrase should not duplicate its constituent single tokens.
        let mw_facets = extract_query_facets(
            "How does [Knowledge Graph] improve ฐานข้อมูล และ latency?",
            Some(&graph),
        );
        assert_eq!(
            mw_facets,
            vec![
                "knowledge graph".to_string(),
                "improve".to_string(),
                "ฐานข้อมูล".to_string(),
                "latency".to_string(),
            ]
        );

        let query = "ฐานข้อมูล และ latency";
        let facets = extract_query_facets(query, Some(&graph));
        assert_eq!(facets, vec!["ฐานข้อมูล".to_string(), "latency".to_string()]);

        let cfg = Wave2PprConfig::default();

        // All 2 facets covered (Thai "ฐานข้อมูล" covered via EN synonym "database", "latency" direct).
        let full_resp = sample_response(
            vec![
                sample_hit(
                    1,
                    "Database Latency Report",
                    "PostgreSQL database query latency stays under 12ms.",
                    &["database", "latency"],
                    &[],
                    false,
                ),
                sample_hit(
                    2,
                    "Benchmarks",
                    "Consistent database performance across workloads.",
                    &["database"],
                    &[],
                    false,
                ),
            ],
            0.40,
        );
        let full_report = assess_evidence_sufficiency(query, &full_resp, Some(&graph), &cfg);
        assert_eq!(full_report.total_facets, 2);
        assert_eq!(full_report.covered_facets.len(), 2);
        assert!(full_report.uncovered_facets.is_empty());
        assert!((full_report.facet_coverage_ratio - 1.0).abs() < 1e-6);
        assert!(!full_report.needs_wave2);
        assert!(full_report.trigger_reasons.is_empty());

        // 1 of 2 facets uncovered -> coverage ratio 0.5 -> triggers Wave-2.
        let partial_resp = sample_response(
            vec![
                sample_hit(
                    1,
                    "Database Storage Notes",
                    "The database engine persists WAL segments locally.",
                    &["database"],
                    &[],
                    false,
                ),
                sample_hit(
                    2,
                    "Schema Overview",
                    "Database tables use deterministic primary keys.",
                    &["database"],
                    &[],
                    false,
                ),
            ],
            0.35,
        );
        let partial_report = assess_evidence_sufficiency(query, &partial_resp, Some(&graph), &cfg);
        assert_eq!(partial_report.total_facets, 2);
        assert_eq!(partial_report.covered_facets, vec!["ฐานข้อมูล".to_string()]);
        assert_eq!(partial_report.uncovered_facets, vec!["latency".to_string()]);
        assert!((partial_report.facet_coverage_ratio - 0.5).abs() < 1e-6);
        assert!(partial_report.needs_wave2);
        assert!(partial_report
            .trigger_reasons
            .contains(&"uncovered_query_facets".to_string()));
    }

    #[test]
    fn test_high_ppr_entropy_and_temporal_conflict_triggers() {
        let cfg = Wave2PprConfig::default();

        // High PPR entropy with all facets covered still triggers Wave-2 when unseen bridges exist.
        let high_entropy_resp = sample_response(
            vec![
                sample_hit(
                    1,
                    "DuckDB Overview",
                    "DuckDB connects to [[KraitVault]] for cold analytics.",
                    &["duckdb", "KraitVault"],
                    &[],
                    false,
                ),
                sample_hit(
                    2,
                    "DuckDB Tuning",
                    "DuckDB throughput improves with columnar storage.",
                    &["duckdb"],
                    &[],
                    false,
                ),
            ],
            0.94,
        );
        let entropy_report =
            assess_evidence_sufficiency("DuckDB", &high_entropy_resp, None, &cfg);
        assert!((entropy_report.facet_coverage_ratio - 1.0).abs() < 1e-6);
        assert!(entropy_report
            .trigger_reasons
            .contains(&"high_ppr_entropy".to_string()));
        assert!(!entropy_report.temporal_conflict_detected);
        assert!(entropy_report.needs_wave2);

        // Active + superseded hits trigger temporal belief conflict.
        let conflict_resp = sample_response(
            vec![
                sample_hit(
                    1,
                    "Current Architecture",
                    "DuckDB is the active analytics engine.",
                    &["duckdb"],
                    &[],
                    false,
                ),
                sample_hit(
                    2,
                    "Legacy Architecture",
                    "DuckDB was experimental in older builds.",
                    &["duckdb"],
                    &[],
                    true,
                ),
            ],
            0.30,
        );
        let conflict_report =
            assess_evidence_sufficiency("DuckDB", &conflict_resp, None, &cfg);
        assert!(conflict_report.temporal_conflict_detected);
        assert!(conflict_report
            .trigger_reasons
            .contains(&"temporal_belief_conflict".to_string()));
        assert!(conflict_report.needs_wave2);

        // Disabled Wave-2 config reports diagnostics but keeps `needs_wave2 == false`.
        let disabled_cfg = Wave2PprConfig {
            enabled: false,
            ..Wave2PprConfig::default()
        };
        let disabled_report =
            assess_evidence_sufficiency("DuckDB", &conflict_resp, None, &disabled_cfg);
        assert!(disabled_report.temporal_conflict_detected);
        assert!(!disabled_report.needs_wave2);
    }

    #[test]
    fn test_extract_missing_bridge_terms_discovery_filtering_and_redaction() {
        let mut neighbors: BTreeMap<String, Vec<HippoAdjEntry>> = BTreeMap::new();
        neighbors.insert(
            phrase_node_id("alphaengine"),
            vec![
                HippoAdjEntry {
                    target_id: phrase_node_id("shardrouter"),
                    target_kind: HippoNodeKind::Phrase,
                    edge_kind: HippoEdgeKind::Causal,
                    weight: 1.0,
                    relation: "DEPENDS_ON".to_string(),
                    is_superseded: false,
                },
                HippoAdjEntry {
                    target_id: phrase_node_id("latentanchor"),
                    target_kind: HippoNodeKind::Phrase,
                    edge_kind: HippoEdgeKind::LatentBridge,
                    weight: 0.7,
                    relation: "latent_bridge".to_string(),
                    is_superseded: false,
                },
            ],
        );

        let graph = HippoDualGraph {
            phrases: vec![
                sample_phrase("AlphaEngine", "alphaengine"),
                sample_phrase("ShardRouter", "shardrouter"),
                sample_phrase("LatentAnchor", "latentanchor"),
            ],
            adjacency: HippoAdjacency {
                neighbors,
                ..HippoAdjacency::default()
            },
            ..HippoDualGraph::default()
        };

        let secret = concat!("sk-", "proj-", "AbCdEf01234567890123456789");
        let hits = vec![
            sample_hit(
                1,
                "AlphaEngine Guide",
                &format!(
                    "AlphaEngine delegates key sealing to [[TargetVault|Vault]] and KraitVault \
                     using src/rag/secret.rs, file:notes.md, project:. and token {secret}."
                ),
                &[
                    "AlphaEngine",
                    "DeltaBridge",
                    "src/rag/secret.rs",
                    "file:notes.md",
                    "project:.",
                    secret,
                ],
                &["AlphaEngine -[USES]-> KraitVault"],
                false,
            ),
            sample_hit(
                2,
                "Vault Architecture",
                "KraitVault replicates snapshots into [[TargetVault#Replica]].",
                &["KraitVault"],
                &[],
                false,
            ),
        ];

        let terms = extract_missing_bridge_terms("Why does AlphaEngine stall?", &hits, Some(&graph), 8);

        // Must discover unseen [[TargetVault]], KraitVault, matched_phrases, and 1-hop graph neighbors.
        assert!(terms.iter().any(|t| t == "TargetVault"));
        assert!(terms.iter().any(|t| t == "KraitVault"));
        assert!(terms.iter().any(|t| t == "DeltaBridge"));
        assert!(terms.iter().any(|t| t == "ShardRouter"));
        assert!(terms.iter().any(|t| t == "LatentAnchor"));

        // Highest cross-hit frequency terms (`KraitVault` and `TargetVault`, freq=2) come first,
        // ordered alphabetically by canonical name (`kraitvault` < `targetvault`).
        assert_eq!(terms[0], "KraitVault");
        assert_eq!(terms[1], "TargetVault");

        // Must exclude query terms, noisy paths, and raw secrets.
        assert!(!terms.iter().any(|t| t.eq_ignore_ascii_case("AlphaEngine")));
        assert!(!terms.iter().any(|t| t.contains('/')));
        assert!(!terms.iter().any(|t| t.contains("file:")));
        assert!(!terms.iter().any(|t| t.contains("project:")));
        assert!(!terms.iter().any(|t| t.contains(secret)));
        assert!(!terms.iter().any(|t| t.contains("sk-")));
    }
}
