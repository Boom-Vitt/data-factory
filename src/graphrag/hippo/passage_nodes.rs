//! Passage node construction and linear-time phrase-to-passage containment linking
//! for PanyaForge's Neuro-Hippocampal Bipartite Dual-Graph.

use super::types::{
    HippoContainmentEdge, HippoPassageNode, HippoPhraseNode, MAX_HIPPO_CONTAINMENT_EDGES,
    MAX_HIPPO_PASSAGES,
};
use crate::brain::types::{BrainChunk, BrainDocument};
use crate::rag::tokenizer::tokenize;
use crate::redact::redact_secrets;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use unicode_normalization::UnicodeNormalization;

const DEFAULT_NAMESPACE: &str = "default";
const MAX_PREVIEW_CHARS: usize = 240;
const MAX_TOKENS_PER_PASSAGE: usize = 128;
const MAX_WORD_NGRAM: usize = 4;
const MAX_THAI_KEY_CHARS: usize = 32;
const MAX_SCAN_TEXT_CHARS: usize = 1_024;
const TITLE_BOOST_MULTIPLIER: f64 = 1.35;
const MIN_CONTAINMENT_WEIGHT: f64 = 0.1;
const MAX_CONTAINMENT_WEIGHT: f64 = 20.0;
const SPECIAL_TECH_TOKENS: &[&str] = &["c++", "g++", "c#", "f#", ".net"];

/// Build the deterministic passage node ID (`passage:<chunk_id>`) for a `BrainChunk`.
pub fn passage_node_id(chunk_id: &str) -> String {
    format!("passage:{chunk_id}")
}

/// Build up to `MAX_HIPPO_PASSAGES` deterministic `HippoPassageNode`s sorted by `id`.
///
/// Redacts titles, previews, and source paths via `crate::redact::redact_secrets`,
/// truncates previews safely on UTF-8 character boundaries to 240 chars, populates
/// deduplicated sorted tokens (capped at 128 per passage), and marks passages whose
/// owning document is listed in `superseded_doc_ids`.
pub fn build_passage_nodes(
    docs: &[BrainDocument],
    chunks: &[BrainChunk],
    superseded_doc_ids: &BTreeSet<String>,
) -> Vec<HippoPassageNode> {
    if chunks.is_empty() {
        return Vec::new();
    }

    let doc_by_id: HashMap<&str, &BrainDocument> =
        docs.iter().map(|doc| (doc.id.as_str(), doc)).collect();

    let mut ordered_chunks: Vec<&BrainChunk> = chunks
        .iter()
        .filter(|chunk| !chunk.id.is_empty())
        .collect();
    ordered_chunks.sort_by(|a, b| {
        a.id.as_str()
            .cmp(b.id.as_str())
            .then_with(|| a.doc_id.as_str().cmp(b.doc_id.as_str()))
    });
    ordered_chunks.dedup_by(|a, b| a.id == b.id);
    ordered_chunks.truncate(MAX_HIPPO_PASSAGES);

    let mut passages = Vec::with_capacity(ordered_chunks.len());
    for chunk in ordered_chunks {
        let doc = doc_by_id.get(chunk.doc_id.as_str()).copied();

        let raw_title = if !chunk.doc_title.trim().is_empty() {
            chunk.doc_title.trim()
        } else {
            doc.map(|d| d.title.trim())
                .filter(|s| !s.is_empty())
                .unwrap_or("")
        };
        let doc_title = build_preview(&redact_secrets(raw_title).0, MAX_PREVIEW_CHARS);

        // Redact before truncating so secrets spanning the 240-char boundary never leak.
        let redacted_text = redact_secrets(&chunk.text).0;
        let preview = build_preview(&redacted_text, MAX_PREVIEW_CHARS);

        let redacted_section = if chunk.section.trim().is_empty() {
            String::new()
        } else {
            redact_secrets(&chunk.section).0
        };

        let (tokens, raw_token_count) =
            extract_passage_tokens(&doc_title, &redacted_section, &redacted_text);
        let token_count = if chunk.token_estimate > 0 {
            chunk.token_estimate
        } else {
            raw_token_count.max(tokens.len())
        };

        let namespace = resolve_namespace(&chunk.namespace, doc.map(|d| d.namespace.as_str()));
        let timestamp = resolve_timestamp(doc, chunk);
        let source_path = resolve_source_path(doc, chunk);
        let is_superseded = superseded_doc_ids.contains(&chunk.doc_id);

        passages.push(HippoPassageNode {
            id: passage_node_id(&chunk.id),
            chunk_id: chunk.id.clone(),
            doc_id: chunk.doc_id.clone(),
            doc_title,
            source_path,
            namespace,
            preview,
            tokens,
            token_count,
            timestamp,
            phrase_ids: Vec::new(),
            is_superseded,
        });
    }

    passages.sort_by(|a, b| a.id.cmp(&b.id));
    passages
}

/// Link passages to matching phrases in `O(passage_tokens)` per passage via canonical
/// token and n-gram lookup, updating phrase DF/IDF/namespaces/passage lists and passage
/// phrase lists, and returning deterministically sorted `HippoContainmentEdge`s.
pub fn build_containment_edges(
    phrases: &mut [HippoPhraseNode],
    passages: &mut [HippoPassageNode],
    alias_to_phrase_id: &BTreeMap<String, String>,
) -> Vec<HippoContainmentEdge> {
    if phrases.is_empty() {
        for passage in passages.iter_mut() {
            passage.phrase_ids.clear();
        }
        return Vec::new();
    }

    if passages.is_empty() {
        for phrase in phrases.iter_mut() {
            phrase.passage_ids.clear();
            phrase.doc_freq = 0;
            phrase.idf_weight = 1.0;
            sort_dedup_nonempty(&mut phrase.namespaces);
        }
        return Vec::new();
    }

    let lookup = PhraseLookup::build(phrases, alias_to_phrase_id);

    let mut raw_links: Vec<RawLink> = Vec::new();
    let mut title_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut preview_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut matched: BTreeMap<usize, (usize, bool)> = BTreeMap::new();

    for (passage_idx, passage) in passages.iter().enumerate() {
        title_counts.clear();
        preview_counts.clear();
        matched.clear();

        scan_text_for_phrases(&passage.doc_title, &lookup, &mut title_counts);
        scan_text_for_phrases(&passage.preview, &lookup, &mut preview_counts);

        for (&phrase_idx, &count) in &preview_counts {
            matched.insert(phrase_idx, (count, false));
        }
        for (&phrase_idx, &title_count) in &title_counts {
            matched
                .entry(phrase_idx)
                .and_modify(|(mentions, in_title)| {
                    *mentions = (*mentions).max(title_count);
                    *in_title = true;
                })
                .or_insert((title_count, true));
        }

        // Also match against passage.tokens (covers terms beyond the 240-char preview
        // and synthetic passages without preview text) in O(passage.tokens.len()).
        for tok in &passage.tokens {
            if let Some(&phrase_idx) = lookup.exact.get(tok.as_str()) {
                matched.entry(phrase_idx).or_insert((1, false));
            } else if tok.chars().any(char::is_uppercase) {
                let norm = normalize_phrase_key(tok);
                if let Some(&phrase_idx) = lookup.exact.get(norm.as_str()) {
                    matched.entry(phrase_idx).or_insert((1, false));
                }
            }
        }

        for (phrase_idx, (mentions, in_title)) in &matched {
            raw_links.push(RawLink {
                phrase_idx: *phrase_idx,
                passage_idx,
                mentions: (*mentions).max(1),
                in_title: *in_title,
            });
        }
    }

    let total_passages = passages.len() as f64;
    let idf_by_phrase = compute_idf_weights(phrases.len(), total_passages, &raw_links);

    if raw_links.len() > MAX_HIPPO_CONTAINMENT_EDGES {
        raw_links.sort_by(|a, b| {
            let wa = containment_weight(a.mentions, idf_by_phrase[a.phrase_idx], a.in_title);
            let wb = containment_weight(b.mentions, idf_by_phrase[b.phrase_idx], b.in_title);
            wb.total_cmp(&wa)
                .then_with(|| phrases[a.phrase_idx].id.cmp(&phrases[b.phrase_idx].id))
                .then_with(|| passages[a.passage_idx].id.cmp(&passages[b.passage_idx].id))
        });
        raw_links.truncate(MAX_HIPPO_CONTAINMENT_EDGES);
    }

    let mut phrase_passage_ids: Vec<BTreeSet<String>> = vec![BTreeSet::new(); phrases.len()];
    let mut phrase_namespaces: Vec<BTreeSet<String>> = vec![BTreeSet::new(); phrases.len()];
    let mut passage_phrase_ids: Vec<BTreeSet<String>> = vec![BTreeSet::new(); passages.len()];

    for link in &raw_links {
        let passage = &passages[link.passage_idx];
        let phrase = &phrases[link.phrase_idx];
        phrase_passage_ids[link.phrase_idx].insert(passage.id.clone());
        if !passage.namespace.trim().is_empty() {
            phrase_namespaces[link.phrase_idx].insert(passage.namespace.clone());
        }
        passage_phrase_ids[link.passage_idx].insert(phrase.id.clone());
    }

    for (idx, phrase) in phrases.iter_mut().enumerate() {
        for ns in &phrase.namespaces {
            let trimmed = ns.trim();
            if !trimmed.is_empty() {
                phrase_namespaces[idx].insert(trimmed.to_string());
            }
        }
        phrase.passage_ids = phrase_passage_ids[idx].iter().cloned().collect();
        phrase.doc_freq = phrase.passage_ids.len();
        phrase.namespaces = phrase_namespaces[idx].iter().cloned().collect();
        phrase.idf_weight =
            ((total_passages + 1.0) / ((phrase.doc_freq as f64) + 1.0)).ln() + 1.0;
    }

    for (idx, passage) in passages.iter_mut().enumerate() {
        passage.phrase_ids = passage_phrase_ids[idx].iter().cloned().collect();
    }

    let mut edges: Vec<HippoContainmentEdge> = Vec::with_capacity(raw_links.len());
    for link in raw_links {
        let phrase = &phrases[link.phrase_idx];
        let passage = &passages[link.passage_idx];
        let weight = containment_weight(link.mentions, phrase.idf_weight, link.in_title);
        edges.push(HippoContainmentEdge {
            phrase_id: phrase.id.clone(),
            passage_id: passage.id.clone(),
            weight,
            mentions: link.mentions,
            in_title: link.in_title,
        });
    }

    edges.sort_by(|a, b| {
        a.phrase_id
            .cmp(&b.phrase_id)
            .then_with(|| a.passage_id.cmp(&b.passage_id))
            .then_with(|| b.weight.total_cmp(&a.weight))
    });
    edges.dedup_by(|a, b| a.phrase_id == b.phrase_id && a.passage_id == b.passage_id);
    edges.truncate(MAX_HIPPO_CONTAINMENT_EDGES);

    edges
}

#[derive(Debug, Clone, Copy)]
struct RawLink {
    phrase_idx: usize,
    passage_idx: usize,
    mentions: usize,
    in_title: bool,
}

struct PhraseLookup {
    exact: HashMap<String, usize>,
    max_word_ngram: usize,
    thai_char_lens: Vec<usize>,
}

impl PhraseLookup {
    fn build(
        phrases: &[HippoPhraseNode],
        alias_to_phrase_id: &BTreeMap<String, String>,
    ) -> Self {
        let id_to_idx: HashMap<&str, usize> = phrases
            .iter()
            .enumerate()
            .map(|(idx, p)| (p.id.as_str(), idx))
            .collect();

        let mut exact: HashMap<String, usize> =
            HashMap::with_capacity(alias_to_phrase_id.len() + phrases.len());
        let mut max_word_ngram: usize = 1;
        let mut thai_len_set: BTreeSet<usize> = BTreeSet::new();

        // Explicit alias map entries take priority.
        for (alias, phrase_id) in alias_to_phrase_id {
            if let Some(&idx) = id_to_idx.get(phrase_id.as_str()) {
                insert_lookup_key(&mut exact, &mut max_word_ngram, &mut thai_len_set, alias, idx);
            }
        }

        // Fall back to phrase canonical, surface, and aliases deterministically ordered by id.
        let mut ordered_indices: Vec<usize> = (0..phrases.len()).collect();
        ordered_indices
            .sort_by(|&a, &b| phrases[a].id.cmp(&phrases[b].id).then_with(|| a.cmp(&b)));
        for idx in ordered_indices {
            let phrase = &phrases[idx];
            insert_lookup_key(
                &mut exact,
                &mut max_word_ngram,
                &mut thai_len_set,
                &phrase.canonical,
                idx,
            );
            insert_lookup_key(
                &mut exact,
                &mut max_word_ngram,
                &mut thai_len_set,
                &phrase.surface,
                idx,
            );
            for alias in &phrase.aliases {
                insert_lookup_key(
                    &mut exact,
                    &mut max_word_ngram,
                    &mut thai_len_set,
                    alias,
                    idx,
                );
            }
        }

        Self {
            exact,
            max_word_ngram,
            thai_char_lens: thai_len_set.into_iter().collect(),
        }
    }
}

fn insert_lookup_key(
    exact: &mut HashMap<String, usize>,
    max_word_ngram: &mut usize,
    thai_len_set: &mut BTreeSet<usize>,
    raw: &str,
    phrase_idx: usize,
) {
    let key = normalize_phrase_key(raw);
    if key.is_empty() {
        return;
    }

    register_single_key(exact, max_word_ngram, thai_len_set, key.clone(), phrase_idx);

    // Also allow hyphen/underscore compound phrases to match space-separated text.
    if !key.contains(' ') && key.contains(['-', '_']) {
        let spaced = normalize_phrase_key(&key.replace(['-', '_'], " "));
        if !spaced.is_empty() && spaced != key {
            register_single_key(exact, max_word_ngram, thai_len_set, spaced, phrase_idx);
        }
    }
}

fn register_single_key(
    exact: &mut HashMap<String, usize>,
    max_word_ngram: &mut usize,
    thai_len_set: &mut BTreeSet<usize>,
    key: String,
    phrase_idx: usize,
) {
    let word_count = key.split_whitespace().count();
    if word_count >= 2 {
        *max_word_ngram = (*max_word_ngram).max(word_count.min(MAX_WORD_NGRAM));
    } else if key.chars().any(is_thai_word_char) {
        let char_len = key.chars().count();
        if (1..=MAX_THAI_KEY_CHARS).contains(&char_len) {
            thai_len_set.insert(char_len);
        }
    }

    exact.entry(key).or_insert(phrase_idx);
}

fn compute_idf_weights(
    phrase_count: usize,
    total_passages: f64,
    links: &[RawLink],
) -> Vec<f64> {
    let mut df_counts = vec![0usize; phrase_count];
    for link in links {
        df_counts[link.phrase_idx] += 1;
    }
    df_counts
        .into_iter()
        .map(|df| ((total_passages + 1.0) / ((df as f64) + 1.0)).ln() + 1.0)
        .collect()
}

fn containment_weight(mentions: usize, idf_weight: f64, in_title: bool) -> f64 {
    let title_boost = if in_title {
        TITLE_BOOST_MULTIPLIER
    } else {
        1.0
    };
    let raw = (1.0 + (mentions.max(1) as f64).ln()) * idf_weight * title_boost;
    raw.clamp(MIN_CONTAINMENT_WEIGHT, MAX_CONTAINMENT_WEIGHT)
}

fn build_preview(redacted_text: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(redacted_text.len().min(max_chars * 3));
    let mut char_count = 0usize;
    let mut need_space = false;

    for word in redacted_text.split_whitespace() {
        if char_count >= max_chars {
            break;
        }
        let mut word_chars = word
            .chars()
            .filter(|&ch| !is_invisible_or_control(ch))
            .peekable();
        if word_chars.peek().is_none() {
            continue;
        }
        if need_space {
            if char_count + 1 >= max_chars {
                break;
            }
            out.push(' ');
            char_count += 1;
        }
        for ch in word_chars {
            if char_count >= max_chars {
                break;
            }
            out.push(ch);
            char_count += 1;
        }
        need_space = true;
    }

    out
}

fn extract_passage_tokens(
    doc_title: &str,
    section: &str,
    text: &str,
) -> (Vec<String>, usize) {
    let text_tokens = tokenize(text);
    let raw_count = text_tokens.len();

    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for tok in tokenize(doc_title) {
        *counts.entry(tok).or_insert(0) += 2;
    }
    if !section.is_empty() {
        for tok in tokenize(section) {
            *counts.entry(tok).or_insert(0) += 1;
        }
    }
    for tok in text_tokens {
        *counts.entry(tok).or_insert(0) += 1;
    }

    let tokens = if counts.len() <= MAX_TOKENS_PER_PASSAGE {
        counts.into_keys().collect()
    } else {
        let mut ranked: Vec<(String, usize)> = counts.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(MAX_TOKENS_PER_PASSAGE);
        let mut selected: Vec<String> = ranked.into_iter().map(|(tok, _)| tok).collect();
        selected.sort();
        selected
    };

    (tokens, raw_count)
}

fn resolve_namespace(chunk_ns: &str, doc_ns: Option<&str>) -> String {
    let c = chunk_ns.trim();
    if !c.is_empty() {
        return c.to_string();
    }
    if let Some(d) = doc_ns.map(str::trim).filter(|s| !s.is_empty()) {
        return d.to_string();
    }
    DEFAULT_NAMESPACE.to_string()
}

fn resolve_timestamp(doc: Option<&BrainDocument>, chunk: &BrainChunk) -> Option<String> {
    if let Some(d) = doc {
        let updated = d.updated_at.trim();
        if !updated.is_empty() {
            return Some(updated.to_string());
        }
        let created = d.created_at.trim();
        if !created.is_empty() {
            return Some(created.to_string());
        }
    }

    let chunk_created = chunk.created_at.trim();
    if !chunk_created.is_empty() {
        return Some(chunk_created.to_string());
    }

    if let Some(d) = doc {
        for key in ["updated_at", "timestamp", "created_at"] {
            if let Some(val) = d.metadata.get(key).map(String::as_str).map(str::trim) {
                if !val.is_empty() {
                    return Some(val.to_string());
                }
            }
        }
    }

    None
}

fn resolve_source_path(doc: Option<&BrainDocument>, chunk: &BrainChunk) -> Option<String> {
    let raw = chunk
        .source_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            doc.and_then(|d| d.source_path.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })?;
    Some(redact_secrets(raw).0)
}

fn sort_dedup_nonempty(values: &mut Vec<String>) {
    let set: BTreeSet<String> = values
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    *values = set.into_iter().collect();
}

fn normalize_phrase_key(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    let normalized = if trimmed.is_ascii() {
        trimmed.to_ascii_lowercase()
    } else {
        let cleaned = strip_invisibles(trimmed);
        let nfc: String = cleaned.nfc().collect();
        compose_thai_sara_am(&nfc).to_lowercase()
    };

    let mut out = String::with_capacity(normalized.len());
    let mut first = true;
    for part in normalized.split_whitespace() {
        if !first {
            out.push(' ');
        }
        out.push_str(part);
        first = false;
    }
    out
}

fn normalize_scan_text(raw: &str) -> String {
    let bounded: String = raw.chars().take(MAX_SCAN_TEXT_CHARS).collect();
    if bounded.is_ascii() {
        return bounded.to_ascii_lowercase();
    }
    let cleaned = strip_invisibles(&bounded);
    let nfc: String = cleaned.nfc().collect();
    compose_thai_sara_am(&nfc).to_lowercase()
}

#[inline]
fn is_invisible_or_control(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{061C}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}'
    ) || (ch.is_control() && !ch.is_whitespace())
}

fn strip_invisibles(s: &str) -> String {
    s.chars()
        .filter(|&ch| !is_invisible_or_control(ch))
        .collect()
}

fn compose_thai_sara_am(input: &str) -> String {
    if !input.contains('\u{0E4D}') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars();
    while let Some(ch) = chars.next() {
        if ch == '\u{0E4D}' {
            let rest = chars.as_str();
            if let Some(after_aa) = rest.strip_prefix('\u{0E32}') {
                out.push('\u{0E33}');
                chars = after_aa.chars();
                continue;
            }
            let mut look = rest.chars();
            match (look.next(), look.next()) {
                (Some(tone), Some('\u{0E32}')) if matches!(tone, '\u{0E48}'..='\u{0E4B}') => {
                    out.push(tone);
                    out.push('\u{0E33}');
                    chars = look;
                    continue;
                }
                _ => {}
            }
        }
        out.push(ch);
    }
    out
}

fn scan_text_for_phrases(
    text: &str,
    lookup: &PhraseLookup,
    counts: &mut BTreeMap<usize, usize>,
) {
    if text.trim().is_empty() || lookup.exact.is_empty() {
        return;
    }

    let normalized = normalize_scan_text(text);
    let mut chars: Vec<char> = Vec::with_capacity(normalized.len());
    let mut byte_offsets: Vec<usize> = Vec::with_capacity(normalized.len() + 1);
    for (idx, ch) in normalized.char_indices() {
        chars.push(ch);
        byte_offsets.push(idx);
    }
    byte_offsets.push(normalized.len());

    let len = chars.len();
    let mut words: Vec<(&str, bool)> = Vec::new();
    let mut i = 0usize;

    while i < len {
        let ch = chars[i];
        if is_thai_word_char(ch) {
            let start = i;
            i += 1;
            while i < len && is_thai_word_char(chars[i]) {
                i += 1;
            }
            let run = &normalized[byte_offsets[start]..byte_offsets[i]];
            let run_len = i - start;
            words.push((run, true));

            let mut matched_full_run = false;
            for &wlen in &lookup.thai_char_lens {
                if wlen > run_len {
                    break;
                }
                let mut pos = 0usize;
                while pos + wlen <= run_len {
                    let valid_start = !is_thai_combining(chars[start + pos]);
                    let valid_end =
                        pos + wlen == run_len || !is_thai_combining(chars[start + pos + wlen]);
                    if valid_start && valid_end {
                        let sub =
                            &normalized[byte_offsets[start + pos]..byte_offsets[start + pos + wlen]];
                        if let Some(&phrase_idx) = lookup.exact.get(sub) {
                            *counts.entry(phrase_idx).or_insert(0) += 1;
                            if wlen == run_len {
                                matched_full_run = true;
                            }
                            pos += wlen;
                            continue;
                        }
                    }
                    pos += 1;
                }
            }

            if !matched_full_run && run_len > MAX_THAI_KEY_CHARS {
                if let Some(&phrase_idx) = lookup.exact.get(run) {
                    *counts.entry(phrase_idx).or_insert(0) += 1;
                }
            }
        } else if is_cjk(ch) {
            let start = i;
            i += 1;
            while i < len && is_cjk(chars[i]) {
                i += 1;
            }
            let run = &normalized[byte_offsets[start]..byte_offsets[i]];
            words.push((run, false));
        } else if let Some((tech_tok, consumed)) = match_special_tech_token(&chars, i) {
            words.push((tech_tok, false));
            i += consumed;
        } else if ch == '_' {
            let mut j = i + 1;
            while j < len && chars[j] == '_' {
                j += 1;
            }
            if j < len && is_latin_alnum(chars[j]) {
                let start = i;
                i = j + 1;
                while i < len {
                    let c = chars[i];
                    if is_latin_alnum(c)
                        || c == '_'
                        || (is_code_connector(c)
                            && i + 1 < len
                            && (is_latin_alnum(chars[i + 1]) || chars[i + 1] == '_'))
                    {
                        i += 1;
                    } else {
                        break;
                    }
                }
                words.push((&normalized[byte_offsets[start]..byte_offsets[i]], false));
            } else {
                i = j;
            }
        } else if is_latin_alnum(ch) {
            let start = i;
            i += 1;
            while i < len {
                let c = chars[i];
                if is_latin_alnum(c)
                    || c == '_'
                    || (is_code_connector(c)
                        && i + 1 < len
                        && (is_latin_alnum(chars[i + 1]) || chars[i + 1] == '_'))
                {
                    i += 1;
                } else {
                    break;
                }
            }
            words.push((&normalized[byte_offsets[start]..byte_offsets[i]], false));
        } else {
            i += 1;
        }
    }

    // 1-gram word matching (non-Thai words; Thai single runs were already scanned above).
    for &(word, is_thai) in &words {
        if is_thai {
            continue;
        }
        let mut matched_whole: Option<usize> = None;
        if let Some(&phrase_idx) = lookup.exact.get(word) {
            *counts.entry(phrase_idx).or_insert(0) += 1;
            matched_whole = Some(phrase_idx);
        }

        if word.contains(['-', '_', '/', '.']) {
            if word.contains(['-', '_']) {
                let spaced = normalize_phrase_key(&word.replace(['-', '_'], " "));
                if let Some(&phrase_idx) = lookup.exact.get(spaced.as_str()) {
                    if matched_whole != Some(phrase_idx) {
                        *counts.entry(phrase_idx).or_insert(0) += 1;
                        matched_whole = Some(phrase_idx);
                    }
                }
            }

            for sub in word.split(['-', '_', '/', '.']).filter(|s| !s.is_empty()) {
                if sub == word {
                    continue;
                }
                if let Some(&phrase_idx) = lookup.exact.get(sub) {
                    if matched_whole != Some(phrase_idx) {
                        *counts.entry(phrase_idx).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    // Multi-word n-gram lookup (bounded by MAX_WORD_NGRAM = 4 -> O(words.len())).
    if lookup.max_word_ngram >= 2 && words.len() >= 2 {
        let mut ngram_buf = String::new();
        for n in 2..=lookup.max_word_ngram {
            if words.len() < n {
                break;
            }
            for start in 0..=(words.len() - n) {
                ngram_buf.clear();
                for offset in 0..n {
                    if offset > 0 {
                        ngram_buf.push(' ');
                    }
                    ngram_buf.push_str(words[start + offset].0);
                }
                if let Some(&phrase_idx) = lookup.exact.get(ngram_buf.as_str()) {
                    *counts.entry(phrase_idx).or_insert(0) += 1;
                }
            }
        }
    }
}

#[inline]
fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

#[inline]
fn is_thai_punct(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E2F}' | '\u{0E3F}' | '\u{0E46}' | '\u{0E4F}' | '\u{0E5A}' | '\u{0E5B}'
    )
}

#[inline]
fn is_thai_word_char(ch: char) -> bool {
    is_thai_char(ch) && !is_thai_punct(ch)
}

#[inline]
fn is_thai_combining(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E31}' | '\u{0E33}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}'
    )
}

#[inline]
fn is_cjk(ch: char) -> bool {
    matches!(
        ch,
        '\u{3040}'..='\u{309F}'
            | '\u{30A0}'..='\u{30FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2A6DF}'
    )
}

#[inline]
fn is_latin_alnum(ch: char) -> bool {
    ch.is_alphanumeric() && !is_thai_char(ch) && !is_cjk(ch)
}

#[inline]
fn is_code_connector(ch: char) -> bool {
    matches!(ch, '-' | '/' | '.')
}

fn match_special_tech_token(chars: &[char], i: usize) -> Option<(&'static str, usize)> {
    if !matches!(chars[i], 'c' | 'g' | 'f' | '.') {
        return None;
    }
    if i > 0 {
        let prev = chars[i - 1];
        if is_latin_alnum(prev) || prev == '_' {
            return None;
        }
    }

    for &tok in SPECIAL_TECH_TOKENS {
        let tok_len = tok.len();
        if i + tok_len > chars.len() {
            continue;
        }
        if tok.starts_with('.') && i > 0 && chars[i - 1] == '.' {
            continue;
        }
        let matched = tok
            .bytes()
            .enumerate()
            .all(|(offset, expected)| chars[i + offset] == char::from(expected));
        if !matched {
            continue;
        }
        if let Some(&next) = chars.get(i + tok_len) {
            let blocked = if tok.ends_with("++") {
                (next.is_alphabetic() && !is_thai_char(next) && !is_cjk(next))
                    || next == '_'
                    || next == '+'
            } else if tok.ends_with('#') {
                is_latin_alnum(next) || next == '_' || next == '#'
            } else {
                is_latin_alnum(next) || next == '_'
            };
            if blocked {
                continue;
            }
        }
        return Some((tok, tok_len));
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::BrainDocKind;

    fn make_doc(
        id: &str,
        title: &str,
        namespace: &str,
        created_at: &str,
        updated_at: &str,
    ) -> BrainDocument {
        BrainDocument {
            id: id.to_string(),
            title: title.to_string(),
            content: String::new(),
            kind: BrainDocKind::Markdown,
            namespace: namespace.to_string(),
            source: "test".to_string(),
            source_path: Some(format!("docs/{id}.md")),
            tags: Vec::new(),
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: created_at.to_string(),
            updated_at: updated_at.to_string(),
            content_hash: String::new(),
            metadata: BTreeMap::new(),
        }
    }

    fn make_chunk(
        id: &str,
        doc_id: &str,
        doc_title: &str,
        namespace: &str,
        text: &str,
    ) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: doc_title.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: namespace.to_string(),
            source: "test".to_string(),
            source_path: None,
            section: String::new(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: 0,
            char_start: 0,
            char_end: text.len(),
            tags: Vec::new(),
            created_at: "2026-01-01T00:00:00Z".to_string(),
            content_hash: String::new(),
        }
    }

    fn make_phrase(id: &str, surface: &str, canonical: &str) -> HippoPhraseNode {
        HippoPhraseNode {
            id: id.to_string(),
            surface: surface.to_string(),
            canonical: canonical.to_string(),
            aliases: Vec::new(),
            entity_type: "concept".to_string(),
            doc_freq: 0,
            idf_weight: 0.0,
            namespaces: Vec::new(),
            passage_ids: Vec::new(),
            degree: 0,
        }
    }

    #[test]
    fn test_build_passage_nodes_redaction_truncation_superseded_and_sort() {
        assert_eq!(passage_node_id("c-01"), "passage:c-01");

        let synthetic_bearer = format!("Authorization: Bearer {}", "a".repeat(28));
        let long_thai_body = format!(
            "{} {}",
            synthetic_bearer,
            "ระบบกราฟความรู้ภาษาไทยสำหรับการค้นหาแบบหลายขั้นตอน ".repeat(12)
        );

        let docs = vec![
            make_doc(
                "doc-old",
                "Legacy Architecture",
                "work",
                "2026-01-01T00:00:00Z",
                "2026-01-05T00:00:00Z",
            ),
            make_doc("doc-new", "Fallback Title", "", "", ""),
        ];

        // Deliberately unsorted chunk input.
        let chunks = vec![
            make_chunk("chunk-b", "doc-old", &synthetic_bearer, "", &long_thai_body),
            make_chunk(
                "chunk-a",
                "doc-new",
                "",
                "   ",
                "Rust and GraphRAG build fast local search.",
            ),
        ];

        let mut superseded = BTreeSet::new();
        superseded.insert("doc-old".to_string());

        let nodes = build_passage_nodes(&docs, &chunks, &superseded);
        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[0].id, "passage:chunk-a");
        assert_eq!(nodes[1].id, "passage:chunk-b");

        // Fallback namespace, fallback doc title, chunk timestamp, non-superseded.
        assert_eq!(nodes[0].namespace, "default");
        assert_eq!(nodes[0].doc_title, "Fallback Title");
        assert_eq!(nodes[0].timestamp.as_deref(), Some("2026-01-01T00:00:00Z"));
        assert!(!nodes[0].is_superseded);
        assert!(nodes[0].token_count > 0);
        assert!(nodes[0].tokens.windows(2).all(|w| w[0] < w[1]));

        // Superseded flag, secret redaction in title & preview, UTF-8 safe 240-char cap.
        assert!(nodes[1].is_superseded);
        assert_eq!(nodes[1].namespace, "work");
        assert_eq!(nodes[1].timestamp.as_deref(), Some("2026-01-05T00:00:00Z"));
        assert_eq!(nodes[1].source_path.as_deref(), Some("docs/doc-old.md"));
        assert!(nodes[1].doc_title.contains("[REDACTED]"));
        assert!(!nodes[1].doc_title.contains(&"a".repeat(20)));
        assert!(nodes[1].preview.contains("[REDACTED]"));
        assert!(nodes[1].preview.chars().count() <= MAX_PREVIEW_CHARS);
        assert!(nodes[1].tokens.len() <= MAX_TOKENS_PER_PASSAGE);
        assert!(nodes[1].tokens.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn test_build_containment_edges_thai_and_english() {
        let docs = vec![
            make_doc(
                "d1",
                "ระบบกราฟความรู้และ Rust",
                "research",
                "2026-02-01T00:00:00Z",
                "",
            ),
            make_doc("d2", "Vector Search", "work", "2026-02-02T00:00:00Z", ""),
        ];
        let chunks = vec![
            make_chunk(
                "c1",
                "d1",
                "ระบบกราฟความรู้และ Rust",
                "research",
                "เราใช้กราฟความรู้กับ Knowledge Graph และ Rust เพื่อค้นหา กราฟความรู้ช่วยให้แม่นยำ",
            ),
            make_chunk(
                "c2",
                "d2",
                "Vector Search",
                "work",
                "Rust powers KG indexing across local files.",
            ),
        ];

        let mut passages = build_passage_nodes(&docs, &chunks, &BTreeSet::new());
        let mut phrases = vec![
            make_phrase("phrase:rust", "Rust", "rust"),
            make_phrase("phrase:kg", "Knowledge Graph", "knowledge graph"),
            make_phrase("phrase:thai_kg", "กราฟความรู้", "กราฟความรู้"),
        ];

        let mut aliases = BTreeMap::new();
        aliases.insert("rust".to_string(), "phrase:rust".to_string());
        aliases.insert("knowledge graph".to_string(), "phrase:kg".to_string());
        aliases.insert("kg".to_string(), "phrase:kg".to_string());
        aliases.insert("กราฟความรู้".to_string(), "phrase:thai_kg".to_string());

        let edges = build_containment_edges(&mut phrases, &mut passages, &aliases);

        // Thai phrase matched twice in c1 preview and in c1 title.
        let thai_edge = edges
            .iter()
            .find(|e| e.phrase_id == "phrase:thai_kg" && e.passage_id == "passage:c1")
            .expect("Thai containment edge should exist");
        assert_eq!(thai_edge.mentions, 2);
        assert!(thai_edge.in_title);

        let thai_phrase = phrases.iter().find(|p| p.id == "phrase:thai_kg").unwrap();
        assert_eq!(thai_phrase.doc_freq, 1);
        assert_eq!(thai_phrase.passage_ids, vec!["passage:c1"]);
        assert_eq!(thai_phrase.namespaces, vec!["research"]);
        let expected_idf = ((2.0_f64 + 1.0) / (1.0 + 1.0)).ln() + 1.0;
        assert!((thai_phrase.idf_weight - expected_idf).abs() < 1e-12);

        // Knowledge Graph matched via multi-word in c1 and alias "kg" in c2.
        let kg_phrase = phrases.iter().find(|p| p.id == "phrase:kg").unwrap();
        assert_eq!(kg_phrase.doc_freq, 2);
        assert_eq!(kg_phrase.passage_ids, vec!["passage:c1", "passage:c2"]);
        assert_eq!(kg_phrase.namespaces, vec!["research", "work"]);

        // Rust matched in both c1 (in_title) and c2 (not in_title).
        let rust_c1 = edges
            .iter()
            .find(|e| e.phrase_id == "phrase:rust" && e.passage_id == "passage:c1")
            .unwrap();
        let rust_c2 = edges
            .iter()
            .find(|e| e.phrase_id == "phrase:rust" && e.passage_id == "passage:c2")
            .unwrap();
        assert!(rust_c1.in_title);
        assert!(!rust_c2.in_title);
        assert!(rust_c1.weight > rust_c2.weight);

        // Passage phrase_ids are sorted and deduplicated.
        assert_eq!(
            passages[0].phrase_ids,
            vec!["phrase:kg", "phrase:rust", "phrase:thai_kg"]
        );
        assert_eq!(passages[1].phrase_ids, vec!["phrase:kg", "phrase:rust"]);
    }

    #[test]
    fn test_build_containment_edges_title_boost_exact_ratio() {
        let chunks = vec![
            make_chunk(
                "with-title",
                "d1",
                "HippoRAG Design",
                "default",
                "HippoRAG links phrases to passages.",
            ),
            make_chunk(
                "body-only",
                "d2",
                "General Notes",
                "default",
                "HippoRAG links phrases to passages.",
            ),
            make_chunk(
                "unrelated",
                "d3",
                "Other Topic",
                "default",
                "SQLite stores metadata locally.",
            ),
        ];

        let mut passages = build_passage_nodes(&[], &chunks, &BTreeSet::new());
        let mut phrases = vec![make_phrase("phrase:hipporag", "HippoRAG", "hipporag")];
        let mut aliases = BTreeMap::new();
        aliases.insert("hipporag".to_string(), "phrase:hipporag".to_string());

        let edges = build_containment_edges(&mut phrases, &mut passages, &aliases);
        assert_eq!(edges.len(), 2);

        let e_body = edges
            .iter()
            .find(|e| e.passage_id == "passage:body-only")
            .unwrap();
        let e_title = edges
            .iter()
            .find(|e| e.passage_id == "passage:with-title")
            .unwrap();

        assert!(!e_body.in_title);
        assert!(e_title.in_title);
        assert_eq!(e_body.mentions, 1);
        assert_eq!(e_title.mentions, 1);
        assert!(((e_title.weight / e_body.weight) - TITLE_BOOST_MULTIPLIER).abs() < 1e-9);
        assert!((MIN_CONTAINMENT_WEIGHT..=MAX_CONTAINMENT_WEIGHT).contains(&e_title.weight));
    }

    #[test]
    fn test_build_containment_edges_deterministic_order_across_permutations() {
        let chunks_a = vec![
            make_chunk("c3", "d3", "Beta", "ns2", "Alpha and Beta run together."),
            make_chunk("c1", "d1", "Alpha", "ns1", "Alpha runs fast."),
            make_chunk("c2", "d2", "Gamma", "ns1", "Beta connects to Alpha."),
        ];
        let mut chunks_b = chunks_a.clone();
        chunks_b.reverse();

        let mut passages_a = build_passage_nodes(&[], &chunks_a, &BTreeSet::new());
        let mut passages_b = build_passage_nodes(&[], &chunks_b, &BTreeSet::new());
        assert_eq!(passages_a, passages_b);

        let mut phrases_a = vec![
            make_phrase("phrase:beta", "Beta", "beta"),
            make_phrase("phrase:alpha", "Alpha", "alpha"),
        ];
        let mut phrases_b = vec![
            make_phrase("phrase:alpha", "Alpha", "alpha"),
            make_phrase("phrase:beta", "Beta", "beta"),
        ];

        let mut aliases = BTreeMap::new();
        aliases.insert("alpha".to_string(), "phrase:alpha".to_string());
        aliases.insert("beta".to_string(), "phrase:beta".to_string());

        let edges_a = build_containment_edges(&mut phrases_a, &mut passages_a, &aliases);
        let edges_b = build_containment_edges(&mut phrases_b, &mut passages_b, &aliases);

        assert_eq!(edges_a, edges_b);
        assert!(edges_a.windows(2).all(|w| {
            (&w[0].phrase_id, &w[0].passage_id) < (&w[1].phrase_id, &w[1].passage_id)
        }));
    }

    #[test]
    fn test_build_containment_edges_empty_and_token_fallback() {
        let mut phrases = vec![make_phrase("phrase:rust", "Rust", "rust")];
        let mut aliases = BTreeMap::new();
        aliases.insert("rust".to_string(), "phrase:rust".to_string());

        let empty_edges = build_containment_edges(&mut phrases, &mut [], &aliases);
        assert!(empty_edges.is_empty());
        assert_eq!(phrases[0].doc_freq, 0);
        assert!((phrases[0].idf_weight - 1.0).abs() < 1e-12);

        // Synthetic passage with empty preview still matches via passage.tokens.
        let mut passages = vec![HippoPassageNode {
            id: passage_node_id("tok-only"),
            chunk_id: "tok-only".to_string(),
            doc_id: "doc-tok".to_string(),
            doc_title: String::new(),
            source_path: None,
            namespace: "default".to_string(),
            preview: String::new(),
            tokens: vec!["rust".to_string()],
            token_count: 1,
            timestamp: None,
            phrase_ids: Vec::new(),
            is_superseded: false,
        }];

        let edges = build_containment_edges(&mut phrases, &mut passages, &aliases);
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].phrase_id, "phrase:rust");
        assert_eq!(edges[0].passage_id, "passage:tok-only");
        assert_eq!(edges[0].mentions, 1);
        assert!(!edges[0].in_title);
    }
}
