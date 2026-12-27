//! Pure-Rust Deterministic Sub-Millisecond Claim-Level Groundedness,
//! Citation Attribution & Standing-Rule Contradiction Verifier.
//!
//! Performs zero LLM calls. Decomposes an answer into atomic claims (English,
//! Thai, and code-aware), scores each claim against retrieved or caller-supplied
//! evidence passages using tokenized overlap, Thai character 3-gram recall, and
//! critical number/version/identifier verification, validates inline `[n]`
//! citation attribution, detects affirmative contradictions of EN/TH standing
//! rules and migration decisions, enforces fail-closed guest namespace scoping
//! via [`crate::brain::tokens::narrow_scopes`], and redacts secrets on all
//! returned diagnostic strings via [`crate::redact::redact_secrets`].

use crate::brain::memory::list_active_memories_scoped;
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::{MemoryKind, RagQueryRequest, RetrievalMode};
use crate::config::StorePaths;
use crate::rag::query_rag_scoped;
use crate::rag::tokenizer::{char_ngrams, is_stopword, tokenize};
use crate::redact::redact_secrets;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::time::Instant;

const DEFAULT_VERIFY_TOP_K: usize = 6;
const MAX_VERIFY_TOP_K: usize = 20;
const MAX_CITATION_INDEX: usize = 10_000;
const MIN_CLAIM_NON_WS_CHARS: usize = 4;
pub const MAX_CLAIMS_VERIFIED: usize = 200;
pub const MAX_PASSAGES_VERIFIED: usize = 64;

const SUPPORTED_THRESHOLD: f64 = 0.50;
const PARTIAL_THRESHOLD: f64 = 0.28;
const CITATION_MIN_SUPPORT: f64 = 0.30;
const CITATION_BETTER_MARGIN: f64 = 0.25;
const STRONG_PASSAGE_THRESHOLD: f64 = 0.50;

const VERIFIED_GROUNDEDNESS_THRESHOLD: f64 = 0.75;
const REVIEW_GROUNDEDNESS_THRESHOLD: f64 = 0.45;

const ABBREVIATIONS: &[&str] = &[
    "e.g.", "i.e.", "etc.", "vs.", "dr.", "mr.", "mrs.", "ms.", "prof.", "inc.", "ltd.", "jr.",
    "sr.", "st.", "no.", "fig.", "eq.", "al.", "u.s.", "u.k.", "approx.", "min.", "max.", "dept.",
    "ref.", "vol.", "ch.", "sec.",
];

/// Verification status assigned to an individual atomic claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClaimStatus {
    #[serde(rename = "supported")]
    Supported,
    #[serde(rename = "partially_supported")]
    PartiallySupported,
    #[serde(rename = "unsupported")]
    Unsupported,
    #[serde(rename = "misattributed_citation")]
    MisattributedCitation,
    #[serde(rename = "contradicts_rule")]
    ContradictsRule,
}

/// Evidence passage against which answer claims and inline `[n]` citations are verified.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvidencePassage {
    pub index: usize,
    #[serde(default)]
    pub chunk_id: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
    pub text: String,
}

fn default_verify_top_k() -> usize {
    DEFAULT_VERIFY_TOP_K
}

fn default_true_verify() -> bool {
    true
}

/// Request payload for scoped groundedness, citation, and standing-rule verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyAnswerRequest {
    pub answer: String,
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub passages: Vec<EvidencePassage>,
    #[serde(default = "default_verify_top_k")]
    pub top_k: usize,
    #[serde(default = "default_true_verify")]
    pub check_standing_rules: bool,
}

impl Default for VerifyAnswerRequest {
    fn default() -> Self {
        Self {
            answer: String::new(),
            query: None,
            namespace: None,
            passages: Vec::new(),
            top_k: default_verify_top_k(),
            check_standing_rules: default_true_verify(),
        }
    }
}

/// Detailed verification outcome for a single atomic claim.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaimVerification {
    pub claim_index: usize,
    pub claim: String,
    pub cited_indices: Vec<usize>,
    pub status: ClaimStatus,
    pub support_score: f64,
    pub best_passage_index: Option<usize>,
    pub mismatched_numbers_or_symbols: Vec<String>,
    pub contradiction_detail: Option<String>,
    pub suggested_fix: Option<String>,
}

/// Aggregated deterministic verification report for an answer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationReport {
    pub groundedness_score: f64,
    pub citation_precision: f64,
    pub verdict: String,
    pub total_claims: usize,
    pub supported_claims: usize,
    pub partially_supported_claims: usize,
    pub unsupported_claims: usize,
    pub misattributed_claims: usize,
    pub contradicted_claims: usize,
    pub passages_used: usize,
    pub claims: Vec<ClaimVerification>,
    pub flagged_claims: Vec<ClaimVerification>,
    pub latency_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CriticalKind {
    NumberOrVersion,
    Identifier,
}

#[derive(Debug, Clone)]
struct CriticalToken {
    raw: String,
    normalized: String,
    kind: CriticalKind,
}

struct PreparedPassage {
    effective_index: usize,
    tokens: HashSet<String>,
    thai_ngrams: HashSet<String>,
    critical_numbers: HashSet<String>,
    critical_symbols: HashSet<String>,
    lower_text: String,
}

struct PassageScore {
    effective_index: usize,
    score: f64,
    mismatched: Vec<String>,
}

#[derive(Debug, Clone)]
struct ForbiddenRule {
    forbidden_display: String,
    forbidden_lower: String,
    replacement: Option<String>,
    rule_excerpt: String,
}

/// Splits an answer into atomic claims on newlines, sentence boundaries, and
/// Thai clause boundaries without splitting inside backtick spans, decimals or
/// versions (`3.14`, `v1.2.3`, `5.0`, `17.2`), or common abbreviations (`e.g.`,
/// `i.e.`). Strips markdown list/heading prefixes and drops trivial fragments
/// with fewer than 4 non-whitespace characters.
pub fn split_atomic_claims(answer: &str) -> Vec<String> {
    split_atomic_claims_bounded(answer, usize::MAX)
}

fn split_atomic_claims_bounded(answer: &str, max_claims: usize) -> Vec<String> {
    if max_claims == 0 {
        return Vec::new();
    }

    let mut claims = Vec::new();
    let mut in_fenced_code = false;

    for raw_line in answer.lines() {
        if claims.len() >= max_claims {
            break;
        }

        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fenced_code = !in_fenced_code;
            continue;
        }
        if trimmed.is_empty() || is_horizontal_rule(trimmed) {
            continue;
        }

        if in_fenced_code {
            push_if_nontrivial(&mut claims, trimmed);
            continue;
        }

        let cleaned = strip_markdown_line_prefix(trimmed);
        if cleaned.is_empty() {
            continue;
        }

        split_line_into_claims(cleaned, &mut claims, max_claims);
    }

    claims
}

/// Extracts deduplicated, sorted 1-based bracketed citation indices such as
/// `[1]`, `[2]`, `[1, 3]`, and `[1][2]`. Ignores backtick code spans, non-numeric
/// brackets (`[abc]`), zero, and indices larger than `10_000`.
pub fn extract_inline_citations(text: &str) -> Vec<usize> {
    let mut found = BTreeSet::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut in_backtick = false;

    while i < len {
        let b = bytes[i];
        if b == b'`' {
            in_backtick = !in_backtick;
            i += 1;
            continue;
        }
        if !in_backtick && b == b'[' {
            if let Some((end_idx, nums)) = parse_citation_bracket(text, i) {
                for n in nums {
                    found.insert(n);
                }
                i = end_idx + 1;
                continue;
            }
        }
        i += 1;
    }

    found.into_iter().collect()
}

/// Deterministically verifies atomic claims (capped at [`MAX_CLAIMS_VERIFIED`])
/// in `answer` against supplied `passages` (capped at [`MAX_PASSAGES_VERIFIED`])
/// and `standing_rules` in sub-millisecond time with zero LLM calls.
pub fn verify_answer_against_passages(
    answer: &str,
    passages: &[EvidencePassage],
    standing_rules: &[String],
) -> VerificationReport {
    let started = Instant::now();
    let raw_claims = split_atomic_claims_bounded(answer, MAX_CLAIMS_VERIFIED);

    if raw_claims.is_empty() {
        let verdict = if answer.trim().is_empty() {
            "verified"
        } else {
            "needs_review"
        };
        return VerificationReport {
            groundedness_score: 0.0,
            citation_precision: 0.0,
            verdict: verdict.to_string(),
            total_claims: 0,
            supported_claims: 0,
            partially_supported_claims: 0,
            unsupported_claims: 0,
            misattributed_claims: 0,
            contradicted_claims: 0,
            passages_used: 0,
            claims: Vec::new(),
            flagged_claims: Vec::new(),
            latency_ms: started.elapsed().as_secs_f64() * 1000.0,
        };
    }

    let prepared_passages: Vec<PreparedPassage> = passages
        .iter()
        .take(MAX_PASSAGES_VERIFIED)
        .enumerate()
        .map(|(pos, p)| prepare_passage(pos, p))
        .collect();
    let parsed_rules = parse_standing_rules(standing_rules);

    let mut claims = Vec::with_capacity(raw_claims.len());
    let mut supported_claims = 0usize;
    let mut partially_supported_claims = 0usize;
    let mut unsupported_claims = 0usize;
    let mut misattributed_claims = 0usize;
    let mut contradicted_claims = 0usize;
    let mut total_cited_claims = 0usize;
    let mut valid_cited_claims = 0usize;
    let mut grounded_sum = 0.0f64;

    for (claim_index, raw_claim) in raw_claims.iter().enumerate() {
        let cited_indices = extract_inline_citations(raw_claim);
        let stripped_claim = strip_inline_citations(raw_claim);
        let claim_tokens = extract_meaningful_tokens(&stripped_claim);
        let claim_thai_ngrams = extract_thai_trigrams(&stripped_claim);
        let critical_tokens = extract_critical_tokens(&stripped_claim);

        let passage_scores: Vec<PassageScore> = prepared_passages
            .iter()
            .map(|p| {
                score_claim_against_passage(
                    &claim_tokens,
                    &claim_thai_ngrams,
                    &critical_tokens,
                    p,
                )
            })
            .collect();

        let best_passage = passage_scores.iter().max_by(|a, b| {
            a.score
                .total_cmp(&b.score)
                .then_with(|| b.effective_index.cmp(&a.effective_index))
        });

        let (best_passage_index, best_score, best_mismatched) = match best_passage {
            Some(best) => (
                Some(best.effective_index),
                best.score,
                best.mismatched.clone(),
            ),
            None => (None, 0.0, Vec::new()),
        };

        let citation_eval = if !cited_indices.is_empty() {
            total_cited_claims += 1;
            Some(evaluate_citations(
                &cited_indices,
                &passage_scores,
                best_passage_index,
                best_score,
            ))
        } else {
            None
        };

        let rule_violation = find_standing_rule_contradiction(&stripped_claim, &parsed_rules);

        let (status, support_score, contradiction_detail, suggested_fix) =
            if let Some((detail, fix)) = rule_violation {
                contradicted_claims += 1;
                (ClaimStatus::ContradictsRule, 0.0, Some(detail), Some(fix))
            } else if let Some(eval) = citation_eval {
                if eval.is_misattributed {
                    misattributed_claims += 1;
                    (
                        ClaimStatus::MisattributedCitation,
                        eval.min_cited_score,
                        None,
                        Some(eval.suggested_fix),
                    )
                } else {
                    valid_cited_claims += 1;
                    let (st, fix) = classify_support(best_score, &best_mismatched);
                    match st {
                        ClaimStatus::Supported => {
                            supported_claims += 1;
                            grounded_sum += 1.0;
                        }
                        ClaimStatus::PartiallySupported => {
                            partially_supported_claims += 1;
                            grounded_sum += 0.5;
                        }
                        _ => {
                            unsupported_claims += 1;
                        }
                    }
                    (st, best_score, None, fix)
                }
            } else {
                let (st, fix) = classify_support(best_score, &best_mismatched);
                match st {
                    ClaimStatus::Supported => {
                        supported_claims += 1;
                        grounded_sum += 1.0;
                    }
                    ClaimStatus::PartiallySupported => {
                        partially_supported_claims += 1;
                        grounded_sum += 0.5;
                    }
                    _ => {
                        unsupported_claims += 1;
                    }
                }
                (st, best_score, None, fix)
            };

        let redacted_claim = redact_text(raw_claim);
        let redacted_mismatched = best_mismatched
            .into_iter()
            .map(|tok| redact_text(&tok))
            .collect();
        let redacted_detail = contradiction_detail.map(|d| redact_text(&d));
        let redacted_fix = suggested_fix.map(|f| redact_text(&f));

        claims.push(ClaimVerification {
            claim_index,
            claim: redacted_claim,
            cited_indices,
            status,
            support_score: round4(support_score.clamp(0.0, 1.0)),
            best_passage_index,
            mismatched_numbers_or_symbols: redacted_mismatched,
            contradiction_detail: redacted_detail,
            suggested_fix: redacted_fix,
        });
    }

    let total_claims = claims.len();
    let groundedness_score = round4((grounded_sum / total_claims as f64).clamp(0.0, 1.0));
    let citation_precision = if total_cited_claims > 0 {
        round4((valid_cited_claims as f64 / total_cited_claims as f64).clamp(0.0, 1.0))
    } else if groundedness_score >= VERIFIED_GROUNDEDNESS_THRESHOLD && contradicted_claims == 0 {
        1.0
    } else {
        groundedness_score
    };

    let verdict = if groundedness_score >= VERIFIED_GROUNDEDNESS_THRESHOLD
        && contradicted_claims == 0
        && misattributed_claims == 0
    {
        "verified"
    } else if groundedness_score >= REVIEW_GROUNDEDNESS_THRESHOLD && contradicted_claims == 0 {
        "needs_review"
    } else {
        "hallucination_risk"
    };

    let flagged_claims: Vec<ClaimVerification> = claims
        .iter()
        .filter(|c| c.status != ClaimStatus::Supported)
        .cloned()
        .collect();

    VerificationReport {
        groundedness_score,
        citation_precision,
        verdict: verdict.to_string(),
        total_claims,
        supported_claims,
        partially_supported_claims,
        unsupported_claims,
        misattributed_claims,
        contradicted_claims,
        passages_used: prepared_passages.len(),
        claims,
        flagged_claims,
        latency_ms: started.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Verifies an answer against the Second Brain store while enforcing strict
/// fail-closed guest scope isolation via [`narrow_scopes`].
///
/// - Rejects empty, whitespace-only, or NUL-containing `req.answer`.
/// - When `req.passages` is empty, retrieves evidence strictly within allowed
///   scopes using [`query_rag_scoped`] (`RetrievalMode::Hybrid`).
/// - When `req.check_standing_rules` is `true`, loads active scoped memories
///   via [`list_active_memories_scoped`] and checks pinned rules, decisions,
///   preferences, `standing_rule`-tagged memories, and prohibition/migration rules.
pub fn verify_answer_scoped(
    paths: &StorePaths,
    req: VerifyAnswerRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<VerificationReport> {
    if req.answer.contains('\0') {
        bail!("answer must not contain NUL bytes");
    }
    if req.answer.trim().is_empty() {
        bail!("answer must not be empty");
    }
    if let Some(q) = req.query.as_deref() {
        if q.contains('\0') {
            bail!("query must not contain NUL bytes");
        }
    }

    let effective_scopes = narrow_scopes(req.namespace.as_deref(), allowed_scopes)?;
    let normalized_ns = req
        .namespace
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    let passages = if req.passages.is_empty() {
        let query_text = req
            .query
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&req.answer);
        let rag_req = RagQueryRequest {
            query: query_text.to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: req.top_k.clamp(1, MAX_VERIFY_TOP_K),
            namespace: normalized_ns,
            ..RagQueryRequest::default()
        };
        let resp = query_rag_scoped(paths, &rag_req, effective_scopes.as_deref())?;
        resp.hits
            .into_iter()
            .enumerate()
            .map(|(idx, hit)| EvidencePassage {
                index: idx + 1,
                chunk_id: Some(hit.chunk.id),
                title: if hit.chunk.doc_title.trim().is_empty() {
                    None
                } else {
                    Some(hit.chunk.doc_title)
                },
                text: hit.chunk.text,
            })
            .collect()
    } else {
        req.passages
    };

    let standing_rules = if req.check_standing_rules {
        let active = list_active_memories_scoped(paths, effective_scopes.as_deref())?;
        let mut rules = Vec::new();
        for item in active {
            let is_rule_item = item.pinned
                || item.kind == MemoryKind::Decision
                || item.kind == MemoryKind::Preference
                || has_standing_rule_tag(&item.tags)
                || has_rule_signal(&item.content)
                || has_rule_signal(&item.title);
            if !is_rule_item {
                continue;
            }
            let content = item.content.trim();
            if !content.is_empty() {
                rules.push(content.to_string());
            }
            let title = item.title.trim();
            if !title.is_empty() && has_rule_signal(title) && !content.contains(title) {
                rules.push(title.to_string());
            }
        }
        rules
    } else {
        Vec::new()
    };

    Ok(verify_answer_against_passages(
        &req.answer,
        &passages,
        &standing_rules,
    ))
}

// ============================================================================
// Claim Splitting Helpers
// ============================================================================

fn is_horizontal_rule(line: &str) -> bool {
    let mut count = 0usize;
    let mut rule_ch = None;
    for ch in line.chars() {
        if ch.is_whitespace() {
            continue;
        }
        if matches!(ch, '-' | '*' | '_' | '=') {
            match rule_ch {
                None => rule_ch = Some(ch),
                Some(prev) if prev != ch => return false,
                _ => {}
            }
            count += 1;
        } else {
            return false;
        }
    }
    count >= 3
}

fn strip_markdown_line_prefix(line: &str) -> &str {
    let mut s = line.trim();

    // Strip leading blockquote markers (`> `).
    while let Some(rest) = s.strip_prefix('>') {
        s = rest.trim_start();
    }

    // Strip markdown headings (`# `, `## `, ...).
    let hash_count = s.bytes().take_while(|&b| b == b'#').count();
    if hash_count > 0 && hash_count <= 6 {
        if let Some(rest) = s[hash_count..].strip_prefix(' ') {
            s = rest.trim_start();
        }
    }

    // Strip checklist & unordered bullet prefixes (`- [ ] `, `- [x] `, `- `, `* `, `+ `, `• `).
    for prefix in ["- [ ] ", "- [x] ", "- [X] ", "- ", "* ", "+ ", "• ", "▪ "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            return rest.trim();
        }
    }

    // Strip ordered list prefixes (`1. `, `12. `, `3) `).
    let digit_len = s.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digit_len > 0 && digit_len <= 4 {
        let after_digits = &s[digit_len..];
        if let Some(rest) = after_digits
            .strip_prefix(". ")
            .or_else(|| after_digits.strip_prefix(") "))
        {
            return rest.trim();
        }
    }

    s
}

fn split_line_into_claims(line: &str, out: &mut Vec<String>, max_claims: usize) {
    if out.len() >= max_claims {
        return;
    }

    let mut start_byte = 0usize;
    let mut in_backtick = false;
    let mut left_has_thai = false;
    let mut prev_ch: Option<char> = None;
    let mut byte_idx = 0usize;

    while byte_idx < line.len() {
        let Some(ch) = line[byte_idx..].chars().next() else {
            break;
        };
        let next_byte = byte_idx + ch.len_utf8();
        let next_ch = line[next_byte..].chars().next();

        if is_thai_char(ch) {
            left_has_thai = true;
        }

        if ch == '`' {
            in_backtick = !in_backtick;
            prev_ch = Some(ch);
            byte_idx = next_byte;
            continue;
        }

        if in_backtick {
            prev_ch = Some(ch);
            byte_idx = next_byte;
            continue;
        }

        // Fullwidth CJK/Thai sentence terminators.
        if matches!(ch, '。' | '！' | '？') {
            push_if_nontrivial(out, &line[start_byte..next_byte]);
            if out.len() >= max_claims {
                return;
            }
            start_byte = next_byte;
            left_has_thai = false;
            prev_ch = Some(ch);
            byte_idx = next_byte;
            continue;
        }

        // Semicolon boundary outside backticks (`; `).
        if ch == ';' && next_ch.is_some_and(char::is_whitespace) {
            push_if_nontrivial(out, &line[start_byte..byte_idx]);
            if out.len() >= max_claims {
                return;
            }
            start_byte = next_byte;
            left_has_thai = false;
            prev_ch = Some(ch);
            byte_idx = next_byte;
            continue;
        }

        // Thai clause pause: two or more spaces separating Thai-containing clauses.
        if ch == ' ' && next_ch == Some(' ') {
            let left = &line[start_byte..byte_idx];
            let mut j_byte = next_byte;
            while line.as_bytes().get(j_byte) == Some(&b' ') {
                j_byte += 1;
            }
            if j_byte < line.len() {
                let right = &line[j_byte..];
                if (left_has_thai || contains_thai_prefix(right, 256))
                    && has_min_non_ws_chars(left, MIN_CLAIM_NON_WS_CHARS)
                    && has_min_non_ws_chars(right, MIN_CLAIM_NON_WS_CHARS)
                {
                    push_if_nontrivial(out, left);
                    if out.len() >= max_claims {
                        return;
                    }
                    start_byte = j_byte;
                    left_has_thai = false;
                    prev_ch = Some(' ');
                    byte_idx = j_byte;
                    continue;
                }
            }
            prev_ch = Some(' ');
            byte_idx = j_byte;
            continue;
        }

        // Standard sentence boundary: `. `, `! `, `? `.
        if matches!(ch, '.' | '!' | '?') {
            let next_is_ws = next_ch.is_some_and(char::is_whitespace);
            let is_decimal_or_version = ch == '.'
                && prev_ch.is_some_and(|c| c.is_ascii_digit())
                && next_ch.is_some_and(|c| c.is_ascii_digit());

            if next_is_ws && !is_decimal_or_version {
                let candidate = &line[start_byte..next_byte];
                if ch != '.' || !ends_with_abbreviation(candidate) {
                    push_if_nontrivial(out, candidate);
                    if out.len() >= max_claims {
                        return;
                    }
                    start_byte = next_byte;
                    left_has_thai = false;
                    prev_ch = Some(ch);
                    byte_idx = next_byte;
                    continue;
                }
            }
        }

        prev_ch = Some(ch);
        byte_idx = next_byte;
    }

    if out.len() < max_claims && start_byte < line.len() {
        push_if_nontrivial(out, &line[start_byte..]);
    }
}

fn ends_with_abbreviation(segment: &str) -> bool {
    let trimmed = segment.trim_end();
    if !trimmed.ends_with('.') {
        return false;
    }
    let last_token = trimmed
        .rsplit(|c: char| c.is_whitespace())
        .next()
        .unwrap_or("")
        .trim_start_matches(['(', '[', '"', '\'', '{']);
    if last_token.is_empty() {
        return false;
    }

    let lower = last_token.to_ascii_lowercase();
    if ABBREVIATIONS.contains(&lower.as_str()) {
        return true;
    }

    // Single ASCII letter initial like `A.` or `J.`.
    let bytes = lower.as_bytes();
    if bytes.len() == 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b'.' {
        return true;
    }

    // Dotted short initialisms like `a.m.`, `p.m.`, `u.s.a.`.
    if bytes.len() <= 6
        && bytes.iter().filter(|&&b| b == b'.').count() >= 2
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphabetic() || b == b'.')
    {
        return true;
    }

    false
}

fn push_if_nontrivial(out: &mut Vec<String>, segment: &str) {
    let trimmed = segment.trim();
    if has_min_non_ws_chars(trimmed, MIN_CLAIM_NON_WS_CHARS) {
        out.push(trimmed.to_string());
    }
}

fn has_min_non_ws_chars(s: &str, min: usize) -> bool {
    s.chars().filter(|c| !c.is_whitespace()).take(min).count() == min
}

fn contains_thai_prefix(s: &str, max_chars: usize) -> bool {
    s.chars().take(max_chars).any(is_thai_char)
}

fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

// ============================================================================
// Citation Parsing & Stripping
// ============================================================================

fn parse_citation_bracket(text: &str, open_idx: usize) -> Option<(usize, Vec<usize>)> {
    let bytes = text.as_bytes();
    let rest = &bytes[open_idx + 1..];
    let mut rel_close = None;
    for (offset, &b) in rest.iter().enumerate() {
        if b == b'[' || b == b'\n' || b == b'\r' {
            return None;
        }
        if b == b']' {
            rel_close = Some(offset);
            break;
        }
    }
    let close_offset = rel_close?;
    let inner = text[open_idx + 1..open_idx + 1 + close_offset].trim();
    if inner.is_empty() {
        return None;
    }

    let mut nums = Vec::new();
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let val: usize = p.parse().ok()?;
        if val == 0 || val > MAX_CITATION_INDEX {
            return None;
        }
        nums.push(val);
    }

    if nums.is_empty() {
        None
    } else {
        Some((open_idx + 1 + close_offset, nums))
    }
}

fn strip_inline_citations(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut last_copy = 0;
    let mut in_backtick = false;

    while i < len {
        let b = bytes[i];
        if b == b'`' {
            in_backtick = !in_backtick;
            i += 1;
            continue;
        }
        if !in_backtick && b == b'[' {
            if let Some((end_idx, _)) = parse_citation_bracket(text, i) {
                out.push_str(&text[last_copy..i]);
                out.push(' ');
                i = end_idx + 1;
                last_copy = i;
                continue;
            }
        }
        i += 1;
    }

    out.push_str(&text[last_copy..]);
    out
}

// ============================================================================
// Tokenization, Critical Symbols & Support Scoring
// ============================================================================

fn extract_meaningful_tokens(text: &str) -> HashSet<String> {
    tokenize(text)
        .into_iter()
        .filter(|tok| {
            !tok.is_empty()
                && !is_stopword(tok)
                && (tok.chars().count() >= 2
                    || tok.chars().any(|c| c.is_ascii_digit() || is_thai_char(c)))
        })
        .collect()
}

fn extract_thai_trigrams(text: &str) -> HashSet<String> {
    let mut grams = HashSet::new();
    let mut start: Option<usize> = None;

    for (idx, ch) in text.char_indices() {
        if is_thai_char(ch) {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            let run = &text[s..idx];
            if run.chars().count() >= 2 {
                for g in char_ngrams(run, 3) {
                    grams.insert(g);
                }
            }
        }
    }

    if let Some(s) = start {
        let run = &text[s..];
        if run.chars().count() >= 2 {
            for g in char_ngrams(run, 3) {
                grams.insert(g);
            }
        }
    }

    grams
}

fn extract_critical_tokens(text: &str) -> Vec<CriticalToken> {
    let cleaned = strip_zero_width_and_bidi(text);
    let text = cleaned.as_str();
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    // 1. Backtick-quoted identifiers / flags / symbols (up to 3 words).
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            if let Some(rel_end) = text[i + 1..].find('`') {
                let inner = text[i + 1..i + 1 + rel_end].trim();
                let word_count = inner.split_whitespace().count();
                if inner.len() >= 2
                    && inner.len() <= 64
                    && (1..=3).contains(&word_count)
                    && inner.chars().any(char::is_alphanumeric)
                {
                    let (norm, kind) = if let Some(core) = parse_numeric_token(inner) {
                        (core, CriticalKind::NumberOrVersion)
                    } else {
                        (inner.to_ascii_lowercase(), CriticalKind::Identifier)
                    };
                    if seen.insert(norm.clone()) {
                        out.push(CriticalToken {
                            raw: inner.to_string(),
                            normalized: norm,
                            kind,
                        });
                    }
                }
                i = i + 1 + rel_end + 1;
                continue;
            }
        }
        i += 1;
    }

    // 2. Scan whitespace/punctuation-delimited tokens (preserving digit-internal commas)
    //    for numbers, versions, CamelCase identifiers, and snake_case identifiers.
    for raw_word in split_critical_words(text) {
        push_word_critical_tokens(raw_word, &mut seen, &mut out);
    }

    out
}

fn split_critical_words(text: &str) -> Vec<&str> {
    let mut words = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0usize;

    for (idx, ch) in text.char_indices() {
        let is_delim = if ch == ',' {
            let prev_is_digit = idx > 0 && bytes[idx - 1].is_ascii_digit();
            let next_is_digit = idx + 1 < bytes.len() && bytes[idx + 1].is_ascii_digit();
            !(prev_is_digit && next_is_digit)
        } else {
            ch.is_whitespace()
                || matches!(
                    ch,
                    ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '`' | '<' | '>' | '|'
                )
        };

        if is_delim {
            if start < idx {
                words.push(&text[start..idx]);
            }
            start = idx + ch.len_utf8();
        }
    }

    if start < text.len() {
        words.push(&text[start..]);
    }

    words
}

fn push_word_critical_tokens(
    raw_word: &str,
    seen: &mut HashSet<String>,
    out: &mut Vec<CriticalToken>,
) {
    let trimmed = raw_word.trim_matches(['.', ',', ':', '!', '?', '/', '\\', '+', '=']);
    if trimmed.is_empty() {
        return;
    }

    if let Some(core) = parse_numeric_token(trimmed) {
        if !core.is_empty() && seen.insert(core.clone()) {
            out.push(CriticalToken {
                raw: trimmed.to_string(),
                normalized: core,
                kind: CriticalKind::NumberOrVersion,
            });
        }
        return;
    }

    // Split non-thousands digit-internal comma lists (e.g. `8080,9090` or `localhost:5432,8080`).
    if trimmed.contains(',') {
        for part in trimmed.split(',') {
            push_word_critical_tokens(part, seen, out);
        }
        return;
    }

    // Handle colon-attached port/host tokens like `localhost:5432` or `0.0.0.0:8080`.
    if let Some((_, rhs)) = trimmed.rsplit_once(':') {
        if rhs.len() >= 2 && rhs.bytes().all(|b| b.is_ascii_digit()) {
            let norm = rhs.to_string();
            if seen.insert(norm.clone()) {
                out.push(CriticalToken {
                    raw: rhs.to_string(),
                    normalized: norm,
                    kind: CriticalKind::NumberOrVersion,
                });
            }
        }
    }

    if is_snake_case_identifier(trimmed) || is_camel_case_identifier(trimmed) {
        let norm = trimmed.to_ascii_lowercase();
        if seen.insert(norm.clone()) {
            out.push(CriticalToken {
                raw: trimmed.to_string(),
                normalized: norm,
                kind: CriticalKind::Identifier,
            });
        }
    }
}

fn is_currency_char(c: char) -> bool {
    matches!(c, '$' | '฿' | '€' | '£' | '¥')
}

fn is_valid_comma_grouped_digits(s: &str) -> bool {
    if !s.contains(',') {
        return !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    }
    let mut parts = s.split(',');
    let Some(first) = parts.next() else {
        return false;
    };
    if first.is_empty() || first.len() > 3 || !first.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let mut has_more = false;
    for part in parts {
        has_more = true;
        if part.len() != 3 || !part.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
    }
    has_more
}

fn normalize_unit_suffix(raw: &str) -> Option<&'static str> {
    match raw.to_ascii_lowercase().as_str() {
        "ms" => Some("ms"),
        "us" | "µs" | "μs" => Some("us"),
        "ns" => Some("ns"),
        "s" | "sec" => Some("s"),
        "m" | "min" => Some("m"),
        "h" | "hr" => Some("h"),
        "d" => Some("d"),
        "b" => Some("b"),
        "kb" => Some("kb"),
        "mb" => Some("mb"),
        "gb" => Some("gb"),
        "tb" => Some("tb"),
        "pb" => Some("pb"),
        "kib" => Some("kib"),
        "mib" => Some("mib"),
        "gib" => Some("gib"),
        "tib" => Some("tib"),
        "hz" => Some("hz"),
        "khz" => Some("khz"),
        "mhz" => Some("mhz"),
        "ghz" => Some("ghz"),
        "bps" => Some("bps"),
        "kbps" => Some("kbps"),
        "mbps" => Some("mbps"),
        "gbps" => Some("gbps"),
        "px" => Some("px"),
        "x" => Some("x"),
        "k" => Some("k"),
        _ => None,
    }
}

fn split_trailing_unit(s: &str) -> (&str, Option<&'static str>) {
    let digit_end = s
        .bytes()
        .position(|b| !(b.is_ascii_digit() || b == b'.' || b == b','))
        .unwrap_or(s.len());
    if digit_end == 0 || digit_end == s.len() {
        return (s, None);
    }
    if let Some(unit) = normalize_unit_suffix(&s[digit_end..]) {
        (&s[..digit_end], Some(unit))
    } else {
        (s, None)
    }
}

fn parse_numeric_token(token: &str) -> Option<String> {
    let s = token.trim_start_matches(['~', '#']);
    if s.is_empty() {
        return None;
    }

    let (currency_prefix, after_currency) = match s.chars().next() {
        Some(c) if is_currency_char(c) => (Some(c), &s[c.len_utf8()..]),
        _ => (None, s),
    };

    let (trailing_pct, after_pct) = match after_currency.strip_suffix('%') {
        Some(stripped) => (true, stripped),
        None => (false, after_currency),
    };

    let (currency, after_sym) = if currency_prefix.is_some() {
        (currency_prefix, after_pct)
    } else if !trailing_pct {
        match after_pct.chars().next_back() {
            Some(c) if is_currency_char(c) => {
                (Some(c), &after_pct[..after_pct.len() - c.len_utf8()])
            }
            _ => (None, after_pct),
        }
    } else {
        (None, after_pct)
    };
    if after_sym.is_empty() {
        return None;
    }

    // Version with leading `v`/`V`, e.g., `v1.2.3`, `v17`, `v2.0`.
    let (had_v_prefix, body) = if currency.is_none()
        && after_sym.starts_with(['v', 'V'])
        && after_sym.len() >= 2
        && after_sym.as_bytes()[1].is_ascii_digit()
    {
        (true, &after_sym[1..])
    } else {
        (false, after_sym)
    };

    let (numeric_part, unit) = if trailing_pct {
        (body, None)
    } else {
        split_trailing_unit(body)
    };
    if numeric_part.is_empty() {
        return None;
    }

    // Pure dotted version or decimal: `3.14`, `5.0`, `17.2`, `1.2.3`, or `1,234.56`.
    if numeric_part.contains('.') {
        if numeric_part.contains(',') {
            let (int_part, frac_part) = numeric_part.split_once('.')?;
            if frac_part.is_empty()
                || frac_part.contains('.')
                || !frac_part.bytes().all(|b| b.is_ascii_digit())
                || !is_valid_comma_grouped_digits(int_part)
            {
                return None;
            }
        } else {
            let mut count = 0usize;
            for p in numeric_part.split('.') {
                if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                count += 1;
            }
            if count < 2 {
                return None;
            }
        }
    } else {
        // Multi-digit integer (`5432`, `1,000`, `14`) or version/unit/currency digit (`v2`, `5%`, `8GB`, `$5`).
        if !is_valid_comma_grouped_digits(numeric_part) {
            return None;
        }
        let digit_count = numeric_part
            .bytes()
            .filter(|b| b.is_ascii_digit())
            .count();
        let had_version_or_unit =
            had_v_prefix || unit.is_some() || trailing_pct || currency.is_some();
        if digit_count < 2 && !had_version_or_unit {
            return None;
        }
    }

    let mut out = String::with_capacity(numeric_part.len() + 6);
    if let Some(c) = currency {
        out.push(c);
    }
    for b in numeric_part.bytes() {
        if b != b',' {
            out.push(b as char);
        }
    }
    if let Some(u) = unit {
        out.push_str(u);
    }
    if trailing_pct {
        out.push('%');
    }
    Some(out)
}

fn is_snake_case_identifier(token: &str) -> bool {
    if token.len() < 3 || !token.contains('_') {
        return false;
    }
    let has_alpha = token.bytes().any(|b| b.is_ascii_alphabetic());
    let valid_chars = token
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_');
    has_alpha
        && valid_chars
        && !token.starts_with('_')
        && !token.ends_with('_')
        && token.split('_').filter(|part| !part.is_empty()).count() >= 2
}

fn is_camel_case_identifier(token: &str) -> bool {
    if token.len() < 3 || !token.is_ascii() {
        return false;
    }
    if !token.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return false;
    }
    let bytes = token.as_bytes();
    // Internal `lower -> UPPER` transition (e.g., `StorePaths`, `PostgreSQL`, `myFunc`).
    let has_lower_to_upper = bytes
        .windows(2)
        .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
    if has_lower_to_upper {
        return true;
    }
    // `UPPER UPPER lower` tech acronym prefix (e.g., `SQLite`, `HTTPServer`, `OAuth`? Wait: `SQLite` has 3 uppers then lower).
    bytes.windows(3).any(|w| {
        w[0].is_ascii_uppercase() && w[1].is_ascii_uppercase() && w[2].is_ascii_lowercase()
    })
}

fn prepare_passage(pos: usize, passage: &EvidencePassage) -> PreparedPassage {
    let combined = match passage.title.as_deref() {
        Some(title) if !title.trim().is_empty() => format!("{title} {}", passage.text),
        _ => passage.text.clone(),
    };
    let effective_index = if passage.index > 0 {
        passage.index
    } else {
        pos + 1
    };

    let mut critical_numbers = HashSet::new();
    let mut critical_symbols = HashSet::new();
    for crit in extract_critical_tokens(&combined) {
        match crit.kind {
            CriticalKind::NumberOrVersion => {
                critical_numbers.insert(crit.normalized);
            }
            CriticalKind::Identifier => {
                critical_symbols.insert(crit.normalized);
            }
        }
    }

    PreparedPassage {
        effective_index,
        tokens: extract_meaningful_tokens(&combined),
        thai_ngrams: extract_thai_trigrams(&combined),
        critical_numbers,
        critical_symbols,
        lower_text: strip_zero_width_and_bidi(&combined).to_ascii_lowercase(),
    }
}

fn score_claim_against_passage(
    claim_tokens: &HashSet<String>,
    claim_thai_ngrams: &HashSet<String>,
    critical_tokens: &[CriticalToken],
    passage: &PreparedPassage,
) -> PassageScore {
    let token_recall = if claim_tokens.is_empty() {
        0.0
    } else {
        let mut matched = 0.0f64;
        for tok in claim_tokens {
            if passage.tokens.contains(tok) {
                matched += 1.0;
            } else if has_ascii_stem_match(tok, &passage.tokens) {
                matched += 0.75;
            }
        }
        matched / claim_tokens.len() as f64
    };

    let thai_recall = if claim_thai_ngrams.is_empty() {
        0.0
    } else {
        let hits = claim_thai_ngrams
            .iter()
            .filter(|g| passage.thai_ngrams.contains(*g))
            .count();
        hits as f64 / claim_thai_ngrams.len() as f64
    };

    let mut missing_numbers = 0usize;
    let mut missing_symbols = 0usize;
    let mut mismatched = Vec::new();

    for crit in critical_tokens {
        if !passage_contains_critical(passage, crit) {
            mismatched.push(crit.raw.clone());
            match crit.kind {
                CriticalKind::NumberOrVersion => missing_numbers += 1,
                CriticalKind::Identifier => missing_symbols += 1,
            }
        }
    }

    let mut base_score = match (!claim_tokens.is_empty(), !claim_thai_ngrams.is_empty()) {
        (true, true) => 0.55 * token_recall + 0.45 * thai_recall,
        (true, false) => token_recall,
        (false, true) => thai_recall,
        (false, false) => {
            if critical_tokens.is_empty() {
                0.0
            } else {
                let matched_crit = critical_tokens.len().saturating_sub(mismatched.len());
                matched_crit as f64 / critical_tokens.len() as f64
            }
        }
    };

    // Modest bonus when all critical numbers/identifiers match AND topical overlap is solid.
    if !critical_tokens.is_empty() && mismatched.is_empty() && base_score >= 0.35 {
        base_score = (base_score + 0.10).min(1.0);
    }

    let total_crit = critical_tokens.len().max(1) as f64;
    let number_penalty = if missing_numbers > 0 {
        0.35 * (missing_numbers as f64 / total_crit) + 0.20 * (missing_numbers.min(2) as f64)
    } else {
        0.0
    };
    let symbol_penalty = if missing_symbols > 0 {
        0.22 * (missing_symbols as f64 / total_crit) + 0.10 * (missing_symbols.min(2) as f64)
    } else {
        0.0
    };

    let final_score = (base_score - number_penalty - symbol_penalty).clamp(0.0, 1.0);
    PassageScore {
        effective_index: passage.effective_index,
        score: final_score,
        mismatched,
    }
}

fn has_ascii_stem_match(tok: &str, passage_tokens: &HashSet<String>) -> bool {
    if tok.len() < 5 || !tok.bytes().all(|b| b.is_ascii_alphabetic()) {
        return false;
    }
    let tok_bytes = tok.as_bytes();
    for cand in passage_tokens {
        if cand.len() < 4 || !cand.bytes().all(|b| b.is_ascii_alphabetic()) {
            continue;
        }
        let cand_bytes = cand.as_bytes();
        let common = tok_bytes
            .iter()
            .zip(cand_bytes.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let min_len = tok_bytes.len().min(cand_bytes.len());
        let max_len = tok_bytes.len().max(cand_bytes.len());
        if common >= 4 && (min_len as f64 / max_len as f64) >= 0.65 && common + 2 >= min_len {
            return true;
        }
    }
    false
}

fn passage_contains_critical(passage: &PreparedPassage, crit: &CriticalToken) -> bool {
    match crit.kind {
        CriticalKind::NumberOrVersion => {
            passage.critical_numbers.contains(&crit.normalized)
                || contains_at_digit_boundary(&passage.lower_text, &crit.normalized)
        }
        CriticalKind::Identifier => {
            passage.critical_symbols.contains(&crit.normalized)
                || passage.tokens.contains(&crit.normalized)
                || contains_at_word_boundary(&passage.lower_text, &crit.normalized)
        }
    }
}

fn contains_at_digit_boundary(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let needle_starts_with_digit = needle
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_digit);
    let n_len = needle.len();
    let mut start = 0;

    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let end = idx + n_len;
        let left_ok = if idx == 0 {
            true
        } else {
            let prev = haystack[..idx].chars().next_back().unwrap();
            let prev_start = idx - prev.len_utf8();
            let before_prev = haystack[..prev_start].chars().next_back();
            if prev.is_ascii_digit() || prev == '.' || is_currency_char(prev) {
                false
            } else if prev == ',' {
                !before_prev.is_some_and(|c| c.is_ascii_digit())
            } else if prev.is_ascii_alphabetic() || prev == '_' {
                needle_starts_with_digit
                    && matches!(prev, 'v' | 'V')
                    && !before_prev.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
            } else {
                true
            }
        };
        let right_ok = if end == haystack.len() {
            true
        } else {
            let next = haystack[end..].chars().next().unwrap();
            let after_next = haystack[end + next.len_utf8()..].chars().next();
            if next.is_ascii_alphanumeric()
                || matches!(next, '_' | '%' | 'µ' | 'μ')
                || is_currency_char(next)
            {
                false
            } else if matches!(next, '.' | ',') {
                !after_next.is_some_and(|c| c.is_ascii_digit())
            } else {
                true
            }
        };
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
        while start < haystack.len() && !haystack.is_char_boundary(start) {
            start += 1;
        }
    }
    false
}

fn next_word_boundary_match(
    haystack: &str,
    needle: &str,
    mut start: usize,
) -> Option<(usize, usize)> {
    if needle.is_empty() {
        return None;
    }
    let needle_ascii_edges = (
        needle
            .as_bytes()
            .first()
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_'),
        needle
            .as_bytes()
            .last()
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_'),
    );
    let h_bytes = haystack.as_bytes();
    let n_len = needle.len();

    while start < haystack.len() {
        let rel = haystack[start..].find(needle)?;
        let idx = start + rel;
        let end = idx + n_len;
        let left_ok = !needle_ascii_edges.0
            || idx == 0
            || !(h_bytes[idx - 1].is_ascii_alphanumeric() || h_bytes[idx - 1] == b'_');
        let right_ok = !needle_ascii_edges.1
            || end == h_bytes.len()
            || !(h_bytes[end].is_ascii_alphanumeric() || h_bytes[end] == b'_');

        if left_ok && right_ok {
            return Some((idx, end));
        }

        start = idx + 1;
        while start < haystack.len() && !haystack.is_char_boundary(start) {
            start += 1;
        }
    }

    None
}

fn contains_at_word_boundary(haystack: &str, needle: &str) -> bool {
    next_word_boundary_match(haystack, needle, 0).is_some()
}

fn find_word_boundary_matches(haystack: &str, needle: &str) -> Vec<(usize, usize)> {
    let mut matches = Vec::new();
    let mut start = 0;
    while let Some((idx, end)) = next_word_boundary_match(haystack, needle, start) {
        matches.push((idx, end));
        start = idx + 1;
        while start < haystack.len() && !haystack.is_char_boundary(start) {
            start += 1;
        }
    }
    matches
}

// ============================================================================
// Citation Attribution & Support Classification
// ============================================================================

struct CitationEval {
    is_misattributed: bool,
    min_cited_score: f64,
    suggested_fix: String,
}

fn evaluate_citations(
    cited_indices: &[usize],
    passage_scores: &[PassageScore],
    best_passage_index: Option<usize>,
    best_score: f64,
) -> CitationEval {
    let mut out_of_range = Vec::new();
    let mut weak_citations = Vec::new();
    let mut min_cited_score = f64::INFINITY;

    for &cited in cited_indices {
        match passage_scores.iter().find(|p| p.effective_index == cited) {
            None => {
                out_of_range.push(cited);
                min_cited_score = 0.0;
            }
            Some(ps) => {
                if ps.score < min_cited_score {
                    min_cited_score = ps.score;
                }
                let much_worse_than_best = best_score >= STRONG_PASSAGE_THRESHOLD
                    && ps.score + CITATION_BETTER_MARGIN < best_score;
                if ps.score < CITATION_MIN_SUPPORT || much_worse_than_best {
                    weak_citations.push(cited);
                }
            }
        }
    }

    if !min_cited_score.is_finite() {
        min_cited_score = 0.0;
    }

    let is_misattributed = !out_of_range.is_empty() || !weak_citations.is_empty();
    let suggested_fix = if !is_misattributed {
        String::new()
    } else if let Some(best_idx) = best_passage_index.filter(|_| best_score >= PARTIAL_THRESHOLD) {
        if !out_of_range.is_empty() {
            let bad = format_citation_list(&out_of_range);
            format!(
                "Citation {bad} is out of range; cite [{best_idx}] which best supports this claim."
            )
        } else {
            let bad = format_citation_list(&weak_citations);
            format!(
                "Replace citation {bad} with [{best_idx}] which best supports this claim."
            )
        }
    } else {
        let bad = format_citation_list(cited_indices);
        format!(
            "Citation {bad} does not support this claim and no retrieved passage confirms it; verify or remove the claim."
        )
    };

    CitationEval {
        is_misattributed,
        min_cited_score,
        suggested_fix,
    }
}

fn format_citation_list(indices: &[usize]) -> String {
    indices
        .iter()
        .map(|n| format!("[{n}]"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn classify_support(best_score: f64, mismatched: &[String]) -> (ClaimStatus, Option<String>) {
    if best_score >= SUPPORTED_THRESHOLD && mismatched.is_empty() {
        (ClaimStatus::Supported, None)
    } else if best_score >= PARTIAL_THRESHOLD {
        let fix = if !mismatched.is_empty() {
            format!(
                "Verify unconfirmed numbers/symbols ({}) against the evidence passages.",
                mismatched.join(", ")
            )
        } else {
            "Claim is only partially grounded in retrieved evidence; qualify or add supporting evidence."
                .to_string()
        };
        (ClaimStatus::PartiallySupported, Some(fix))
    } else {
        let fix = if !mismatched.is_empty() {
            format!(
                "Remove or verify unsupported claim; unconfirmed numbers/symbols: {}.",
                mismatched.join(", ")
            )
        } else {
            "Remove or verify this claim; no retrieved evidence passage supports it.".to_string()
        };
        (ClaimStatus::Unsupported, Some(fix))
    }
}

// ============================================================================
// Standing-Rule Contradiction Detection (EN & TH)
// ============================================================================

fn has_standing_rule_tag(tags: &[String]) -> bool {
    tags.iter().any(|t| {
        let trimmed = t.trim();
        trimmed.eq_ignore_ascii_case("standing_rule")
            || trimmed.eq_ignore_ascii_case("standing-rule")
            || trimmed.eq_ignore_ascii_case("rule")
    })
}

fn has_rule_signal(text: &str) -> bool {
    let lower = strip_zero_width_and_bidi(text).to_ascii_lowercase();
    const SIGNALS: &[&str] = &[
        "never use",
        "do not use",
        "don't use",
        "must not use",
        "should not use",
        "deprecated",
        "avoid ",
        "migrated from",
        "migrate from",
        "switched from",
        "replaced ",
        "instead of",
        "ห้ามใช้",
        "เลิกใช้",
        "ย้ายจาก",
        "เปลี่ยนจาก",
        "แทนที่",
        "อย่าใช้",
        "ไม่ควรใช้",
    ];
    SIGNALS.iter().any(|sig| lower.contains(sig))
}

fn parse_standing_rules(standing_rules: &[String]) -> Vec<ForbiddenRule> {
    let mut parsed = Vec::new();
    for rule in standing_rules {
        let normalized_rule = strip_zero_width_and_bidi(rule);
        let trimmed = normalized_rule.trim();
        if trimmed.is_empty() {
            continue;
        }
        extract_rules_from_text(trimmed, &mut parsed);
    }

    // Deduplicate by lowercased forbidden target, preferring entries that carry a replacement.
    let mut deduped: Vec<ForbiddenRule> = Vec::new();
    for candidate in parsed {
        if let Some(existing) = deduped
            .iter_mut()
            .find(|r| r.forbidden_lower == candidate.forbidden_lower)
        {
            if existing.replacement.is_none() && candidate.replacement.is_some() {
                *existing = candidate;
            }
        } else {
            deduped.push(candidate);
        }
    }
    deduped
}

fn extract_rules_from_text(rule: &str, out: &mut Vec<ForbiddenRule>) {
    let lower = rule.to_ascii_lowercase();
    let excerpt = truncate_excerpt(rule, 160);
    let fallback_replacement = extract_inline_replacement(rule, &lower);

    // 1. Migration / replacement pairs (EN): `migrated from X to Y`, `replaced X with Y`, etc.
    const EN_MIGRATION_PATTERNS: &[(&str, &str)] = &[
        ("migrated from ", " to "),
        ("migrate from ", " to "),
        ("moving from ", " to "),
        ("moved from ", " to "),
        ("switched from ", " to "),
        ("switch from ", " to "),
        ("replaced ", " with "),
        ("replace ", " with "),
        ("replacing ", " with "),
    ];
    for &(prefix, sep) in EN_MIGRATION_PATTERNS {
        for start in find_trigger_positions(&lower, prefix, true) {
            let after_prefix = start + prefix.len();
            if let Some(rel_sep) = lower[after_prefix..].find(sep) {
                let x_raw = &rule[after_prefix..after_prefix + rel_sep];
                let y_start = after_prefix + rel_sep + sep.len();
                let y_raw = slice_phrase_target(&rule[y_start..], &lower[y_start..]);
                let replacement = clean_target_phrase(y_raw);
                push_forbidden_targets(x_raw, replacement, &excerpt, out);
            }
        }
    }

    // 2. Migration / replacement pairs (TH): `ย้ายจาก X ไป Y`, `เปลี่ยนจาก X เป็น Y`, `แทนที่ X ด้วย Y`.
    const TH_MIGRATION_PATTERNS: &[(&str, &[&str])] = &[
        ("ย้ายจาก", &["ไปใช้", "ไปเป็น", "ไป", "เป็น"]),
        ("เปลี่ยนจาก", &["ไปใช้", "เป็น", "ไป"]),
        ("แทนที่", &["ด้วย"]),
    ];
    for &(prefix, seps) in TH_MIGRATION_PATTERNS {
        for start in find_trigger_positions(&lower, prefix, false) {
            let after_prefix = start + prefix.len();
            let rest_lower = &lower[after_prefix..];
            let best_sep = seps
                .iter()
                .filter_map(|&sep| rest_lower.find(sep).map(|pos| (pos, sep)))
                .min_by_key(|(pos, _)| *pos);
            if let Some((rel_sep, sep)) = best_sep {
                let x_raw = &rule[after_prefix..after_prefix + rel_sep];
                let y_start = after_prefix + rel_sep + sep.len();
                let y_raw = slice_phrase_target(&rule[y_start..], &lower[y_start..]);
                let replacement = clean_target_phrase(y_raw);
                push_forbidden_targets(x_raw, replacement, &excerpt, out);
            }
        }
    }

    // 3. Prohibitive / deprecation prefixes (EN).
    const EN_PROHIBITIVE_PREFIXES: &[&str] = &[
        "never use ",
        "do not use ",
        "don't use ",
        "must not use ",
        "should not use ",
        "shouldn't use ",
        "cannot use ",
        "can't use ",
        "stop using ",
        "no longer use ",
        "avoid using ",
        "avoid ",
        "deprecated: ",
        "deprecated ",
        "deprecate ",
        "forbid ",
        "prohibit ",
        "ban ",
    ];
    for &prefix in EN_PROHIBITIVE_PREFIXES {
        for start in find_trigger_positions(&lower, prefix, true) {
            let after_prefix = start + prefix.len();
            let x_raw = slice_phrase_target(&rule[after_prefix..], &lower[after_prefix..]);
            push_forbidden_targets(x_raw, fallback_replacement.clone(), &excerpt, out);
        }
    }

    // 4. Subject-first deprecation (EN): `X is deprecated`, `X was deprecated`, `X are deprecated`.
    for suffix in [" is deprecated", " was deprecated", " are deprecated"] {
        for pos in find_trigger_positions(&lower, suffix, false) {
            let subject = extract_preceding_subject(&rule[..pos]);
            if !subject.is_empty() {
                push_forbidden_targets(&subject, fallback_replacement.clone(), &excerpt, out);
            }
        }
    }

    // 5. Prohibitive / deprecation prefixes (TH).
    const TH_PROHIBITIVE_PREFIXES: &[&str] = &[
        "ห้ามใช้",
        "เลิกใช้",
        "อย่าใช้",
        "ไม่ควรใช้",
        "งดใช้",
    ];
    for &prefix in TH_PROHIBITIVE_PREFIXES {
        for start in find_trigger_positions(&lower, prefix, false) {
            let after_prefix = start + prefix.len();
            let x_raw = slice_phrase_target(&rule[after_prefix..], &lower[after_prefix..]);
            push_forbidden_targets(x_raw, fallback_replacement.clone(), &excerpt, out);
        }
    }
}

fn find_trigger_positions(lower: &str, trigger: &str, require_ascii_left_boundary: bool) -> Vec<usize> {
    let mut positions = Vec::new();
    let bytes = lower.as_bytes();
    let mut start = 0;

    while start < lower.len() {
        let Some(rel) = lower[start..].find(trigger) else {
            break;
        };
        let idx = start + rel;
        let left_ok = !require_ascii_left_boundary
            || idx == 0
            || !(bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_');
        if left_ok {
            positions.push(idx);
        }
        start = idx + 1;
        while start < lower.len() && !lower.is_char_boundary(start) {
            start += 1;
        }
    }

    positions
}

fn extract_inline_replacement(rule: &str, lower: &str) -> Option<String> {
    // EN: `use <Y> instead`, `prefer <Y>`
    for cue in ["use ", "prefer "] {
        for pos in find_trigger_positions(lower, cue, true) {
            // Skip negated `never use` / `do not use` / `don't use` / `not use`.
            let prefix_window = &lower[..pos];
            if prefix_window.ends_with("never ")
                || prefix_window.ends_with("not ")
                || prefix_window.ends_with("don't ")
                || prefix_window.ends_with("can't ")
                || prefix_window.ends_with("shouldn't ")
                || prefix_window.ends_with("longer ")
            {
                continue;
            }
            let y_start = pos + cue.len();
            let y_raw = slice_phrase_target(&rule[y_start..], &lower[y_start..]);
            if let Some(clean) = clean_target_phrase(y_raw) {
                if lower[y_start..].contains("instead")
                    || lower[..pos].contains("never use")
                    || lower[..pos].contains("do not use")
                    || lower[..pos].contains("don't use")
                    || lower[..pos].contains("deprecated")
                    || lower[..pos].contains("avoid")
                {
                    return Some(clean);
                }
            }
        }
    }

    // TH: `ให้ใช้ <Y> แทน` / `ใช้ <Y> แทน`
    for cue in ["ให้ใช้", "ใช้"] {
        for pos in find_trigger_positions(lower, cue, false) {
            let before = &lower[..pos];
            if before.ends_with("ห้าม")
                || before.ends_with("เลิก")
                || before.ends_with("อย่า")
                || before.ends_with("ไม่ควร")
                || before.ends_with("งด")
                || before.ends_with("ไม่")
            {
                continue;
            }
            let y_start = pos + cue.len();
            if let Some(rel_replace) = lower[y_start..].find("แทน") {
                let candidate = &rule[y_start..y_start + rel_replace];
                if let Some(clean) = clean_target_phrase(candidate) {
                    return Some(clean);
                }
            }
        }
    }

    None
}

fn slice_phrase_target<'a>(orig: &'a str, lower: &str) -> &'a str {
    let lead_ws = orig.len() - orig.trim_start().len();
    let orig = &orig[lead_ws..];
    let lower = &lower[lead_ws..];

    let mut cut = orig.len();

    // Stop at punctuation delimiters.
    for (idx, ch) in orig.char_indices() {
        if matches!(ch, ',' | ';' | '!' | '?' | '(' | ')' | '\n' | '\r') {
            cut = cut.min(idx);
            break;
        }
        // Period stops phrase unless part of a version/decimal like `17.2` or `v1.2`.
        if ch == '.' {
            let next_is_digit = orig[idx + 1..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_digit());
            if !next_is_digit {
                cut = cut.min(idx);
                break;
            }
        }
    }

    // Stop at clause boundary words (EN & TH).
    const STOP_MARKERS: &[&str] = &[
        " in ",
        " for ",
        " on ",
        " with ",
        " because ",
        " since ",
        " when ",
        " where ",
        " instead",
        " over ",
        " rather ",
        " as ",
        " to ",
        " from ",
        " — ",
        " -- ",
        " ใน",
        " สำหรับ",
        " เพราะ",
        " เนื่องจาก",
        " ให้ใช้",
        " ให้",
        " แทน",
        " แล้ว",
        " และ",
        " ไปใช้",
        " เป็น",
    ];
    let search_slice = &lower[..cut];
    for marker in STOP_MARKERS {
        if let Some(pos) = search_slice.find(marker) {
            if pos > 0 {
                cut = cut.min(pos);
            }
        }
    }

    // For Thai targets without spaces, stop at common Thai trailing particles/clauses.
    if orig[..cut].chars().next().is_some_and(is_thai_char) {
        const TH_INLINE_STOPS: &[&str] = &["แล้ว", "ในระบบ", "สำหรับ", "เพราะ", "แทน", "ให้ใช้", "ไปใช้"];
        for marker in TH_INLINE_STOPS {
            if let Some(pos) = lower[..cut].find(marker) {
                if pos > 0 {
                    cut = cut.min(pos);
                }
            }
        }
    }

    orig[..cut].trim()
}

fn extract_preceding_subject(before: &str) -> String {
    let clause = before
        .rsplit(['.', ';', ',', '\n', '!'])
        .next()
        .unwrap_or(before)
        .trim();
    let words: Vec<&str> = clause.split_whitespace().collect();
    if words.is_empty() {
        return String::new();
    }
    // Take trailing 1..=3 words from the clause.
    let take = words.len().min(3);
    words[words.len() - take..].join(" ")
}

fn push_forbidden_targets(
    raw_target: &str,
    replacement: Option<String>,
    excerpt: &str,
    out: &mut Vec<ForbiddenRule>,
) {
    // Support simple coordinated lists like `MySQL or MariaDB` / `MySQL / MariaDB`.
    let parts: Vec<&str> = if raw_target.contains(" or ") {
        raw_target.split(" or ").collect()
    } else if raw_target.contains(" หรือ ") {
        raw_target.split(" หรือ ").collect()
    } else if raw_target.contains(" / ") {
        raw_target.split(" / ").collect()
    } else {
        vec![raw_target]
    };

    for part in parts {
        let Some(clean) = clean_target_phrase(part) else {
            continue;
        };
        let lower = clean.to_ascii_lowercase();
        if !is_valid_forbidden_target(&lower) {
            continue;
        }
        out.push(ForbiddenRule {
            forbidden_display: clean,
            forbidden_lower: lower,
            replacement: replacement.clone(),
            rule_excerpt: excerpt.to_string(),
        });
    }
}

fn clean_target_phrase(raw: &str) -> Option<String> {
    let mut s = raw
        .trim()
        .trim_matches(['`', '"', '\'', '(', ')', '[', ']', '.', ',', ';', ':', '!', '?'])
        .trim();

    // Strip trailing empty call parens like `eval()` -> `eval`.
    if let Some(stripped) = s.strip_suffix("()") {
        s = stripped.trim();
    }

    // Strip leading articles/fillers.
    loop {
        let lower = s.to_ascii_lowercase();
        let mut stripped_any = false;
        for lead in ["the ", "a ", "an ", "any ", "using ", "calling ", "running ", "old ", "legacy "] {
            if lower.starts_with(lead) {
                s = s[lead.len()..].trim();
                stripped_any = true;
                break;
            }
        }
        if !stripped_any {
            break;
        }
    }

    let words: Vec<&str> = s.split_whitespace().collect();
    if words.is_empty() || words.len() > 4 {
        return None;
    }

    let joined = words.join(" ");
    if joined.chars().count() < 2 {
        return None;
    }
    Some(joined)
}

fn is_valid_forbidden_target(lower: &str) -> bool {
    if lower.chars().count() < 2 || is_stopword(lower) {
        return false;
    }
    !matches!(
        lower,
        "it" | "this"
            | "that"
            | "them"
            | "those"
            | "these"
            | "anything"
            | "something"
            | "everything"
            | "deprecated"
            | "legacy"
            | "old"
            | "new"
            | "use"
            | "code"
            | "data"
            | "production"
    )
}

fn find_standing_rule_contradiction(
    claim_stripped: &str,
    rules: &[ForbiddenRule],
) -> Option<(String, String)> {
    if rules.is_empty() {
        return None;
    }
    let claim_lower = strip_zero_width_and_bidi(claim_stripped).to_ascii_lowercase();

    for rule in rules {
        let matches = find_word_boundary_matches(&claim_lower, &rule.forbidden_lower);
        if matches.is_empty() {
            continue;
        }

        // Flag if ANY mention of the forbidden target in the claim is affirmative (not negated).
        let has_affirmative_mention = matches
            .iter()
            .any(|&(start, end)| !is_occurrence_negated(&claim_lower, start, end));

        if has_affirmative_mention {
            let detail = format!(
                "Claim affirmatively references forbidden/deprecated '{}', contradicting standing rule: {}",
                rule.forbidden_display, rule.rule_excerpt
            );
            let fix = match &rule.replacement {
                Some(rep) => format!(
                    "Replace '{}' with '{}' per standing rule.",
                    rule.forbidden_display, rep
                ),
                None => format!(
                    "Remove recommendation/usage of '{}' per standing rule.",
                    rule.forbidden_display
                ),
            };
            return Some((detail, fix));
        }
    }

    None
}

fn is_occurrence_negated(claim_lower: &str, start: usize, end: usize) -> bool {
    // Lookback window up to 48 characters before `start`, stopping at sentence/clause boundaries.
    let before_full = &claim_lower[..start];
    let before_clause = before_full
        .rsplit(['.', '!', '?', ';', '\n'])
        .next()
        .unwrap_or(before_full);
    let pre_window = tail_chars(before_clause, 48);

    const PRE_NEGATIONS: &[&str] = &[
        "never use",
        "never ",
        "do not use",
        "don't use",
        "do not ",
        "don't ",
        "must not ",
        "should not ",
        "shouldn't ",
        "cannot ",
        "can't ",
        "not use ",
        "not ",
        "no longer ",
        "avoid ",
        "deprecated",
        "deprecate ",
        "forbid",
        "ban ",
        "banned ",
        "prohibit",
        "stop using",
        "instead of",
        "rather than",
        "without ",
        "migrated from",
        "migrate from",
        "moved from",
        "moving from",
        "switched from",
        "switch from",
        "replaced ",
        "replace ",
        "replacing ",
        "away from",
        "removed ",
        "remove ",
        "dropped ",
        "drop ",
        "ห้ามใช้",
        "ห้าม",
        "เลิกใช้",
        "อย่าใช้",
        "ไม่ควรใช้",
        "ไม่ใช้",
        "ไม่ได้ใช้",
        "งดใช้",
        "ย้ายจาก",
        "เปลี่ยนจาก",
        "แทนที่",
        "ยกเลิก",
    ];
    if PRE_NEGATIONS.iter().any(|cue| pre_window.contains(cue)) || has_prefer_over(pre_window) {
        return true;
    }

    // Lookahead window up to 32 characters after `end`, stopping at sentence/clause boundaries.
    let after_full = &claim_lower[end..];
    let after_clause = after_full
        .split(['.', '!', '?', ';', '\n'])
        .next()
        .unwrap_or(after_full);
    let post_window = head_chars(after_clause, 32);

    const POST_NEGATIONS: &[&str] = &[
        "is deprecated",
        "was deprecated",
        "are deprecated",
        "is forbidden",
        "is banned",
        "is prohibited",
        "is not allowed",
        "is no longer",
        "was replaced",
        "was removed",
        "is avoided",
        "ถูกยกเลิก",
        "เลิกใช้",
        "ไม่แนะนำ",
        "ห้ามใช้",
    ];
    POST_NEGATIONS.iter().any(|cue| post_window.contains(cue))
}

fn has_prefer_over(pre_window: &str) -> bool {
    const PREF_VERBS: &[&str] = &[
        "prefer ",
        "prefers ",
        "preferred ",
        "preferring ",
        "choose ",
        "chose ",
        "choosing ",
        "favor ",
        "favour ",
    ];
    PREF_VERBS.iter().any(|verb| {
        if let Some(pos) = pre_window.find(verb) {
            let after_verb = &pre_window[pos + verb.len()..];
            if let Some(over_pos) = after_verb.rfind(" over ") {
                let after_over = after_verb[over_pos + " over ".len()..].trim();
                return after_over.is_empty()
                    || matches!(after_over, "the" | "a" | "an" | "legacy" | "old");
            }
        }
        false
    })
}

fn tail_chars(s: &str, max_chars: usize) -> &str {
    let mut iter = s.char_indices().rev();
    let mut start = 0;
    for _ in 0..max_chars {
        match iter.next() {
            Some((idx, _)) => start = idx,
            None => return s,
        }
    }
    &s[start..]
}

fn head_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

fn truncate_excerpt(s: &str, max_chars: usize) -> String {
    let single_line: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    match single_line.char_indices().nth(max_chars) {
        Some((idx, _)) => format!("{}...", &single_line[..idx]),
        None => single_line,
    }
}

fn is_bidi_control_char(c: char) -> bool {
    matches!(
        c,
        '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{200E}' | '\u{200F}' | '\u{061C}'
    )
}

fn is_zero_width_or_bidi_char(c: char) -> bool {
    matches!(
        c,
        '\u{200B}'..='\u{200D}'
            | '\u{FEFF}'
            | '\u{00AD}'
            | '\u{2060}'..='\u{2064}'
            | '\u{034F}'
            | '\u{180E}'
    ) || is_bidi_control_char(c)
}

fn strip_zero_width_and_bidi(s: &str) -> String {
    s.chars()
        .filter(|&c| !is_zero_width_or_bidi_char(c))
        .collect()
}

fn strip_bidi_controls(s: &str) -> String {
    s.chars().filter(|&c| !is_bidi_control_char(c)).collect()
}

fn redact_text(s: &str) -> String {
    let cleaned = strip_bidi_controls(s);
    redact_secrets(&cleaned).0
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

const SUPERSEDED_CITATION_QUALIFIERS: &[&str] = &[
    "deprecated",
    "superseded",
    "legacy",
    "formerly",
    "previously",
    "migrated from",
    "เดิม",
    "เลิกใช้",
    "ถูกแทนที่",
    "ก่อนหน้า",
];

/// Flags inline `[n]` citations in `answer` (`1 <= n <= hits.len()`) that
/// reference a superseded [`crate::graphrag::hippo::HippoRetrievalHit`] when
/// the atomic claim containing `[n]` lacks a deprecation or historical qualifier.
///
/// Returned warnings name `[n]` and `hits[n - 1].doc_title`, are redacted via
/// [`crate::redact::redact_secrets`], and are deduplicated and sorted.
pub fn flag_superseded_hippo_citations(
    answer: &str,
    hits: &[crate::graphrag::hippo::HippoRetrievalHit],
) -> Vec<String> {
    if hits.is_empty() || answer.trim().is_empty() {
        return Vec::new();
    }

    let mut claims = split_atomic_claims(answer);
    if claims.is_empty() {
        claims.push(answer.to_string());
    }

    let mut warnings = BTreeSet::new();
    for claim in &claims {
        let cited_in_claim = extract_inline_citations(claim);
        if cited_in_claim.is_empty() {
            continue;
        }
        let normalized_claim = strip_zero_width_and_bidi(claim).to_ascii_lowercase();
        if SUPERSEDED_CITATION_QUALIFIERS
            .iter()
            .any(|q| contains_at_word_boundary(&normalized_claim, q))
        {
            continue;
        }
        for cited in cited_in_claim {
            if cited == 0 || cited > hits.len() {
                continue;
            }
            let hit = &hits[cited - 1];
            if !hit.is_superseded {
                continue;
            }
            let title = hit.doc_title.trim();
            let display_title = if title.is_empty() {
                "(untitled)"
            } else {
                title
            };
            let warning = redact_text(&format!(
                "Citation [{cited}] references superseded document \"{display_title}\" without a deprecation or historical qualifier."
            ));
            warnings.insert(warning);
        }
    }

    warnings.into_iter().collect()
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::ingest::{chunks_file, documents_file};
    use crate::brain::memory::remember;
    use crate::brain::types::{BrainChunk, BrainDocKind, BrainDocument, RememberRequest};
    use crate::config::atomic_write;
    use crate::rag::index_brain;
    use std::collections::BTreeMap;
    use tempfile::tempdir;

    fn make_passage(index: usize, title: &str, text: &str) -> EvidencePassage {
        EvidencePassage {
            index,
            chunk_id: Some(format!("chunk-{index}")),
            title: Some(title.to_string()),
            text: text.to_string(),
        }
    }

    fn make_doc(id: &str, title: &str, namespace: &str, content: &str) -> BrainDocument {
        BrainDocument {
            id: id.to_string(),
            title: title.to_string(),
            content: content.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: namespace.to_string(),
            source: "test-vault".to_string(),
            source_path: Some(format!("{id}.md")),
            tags: vec!["architecture".to_string()],
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-12-26T20:00:00Z".to_string(),
            updated_at: "2026-12-26T20:00:00Z".to_string(),
            content_hash: format!("dhash-{id}"),
            metadata: BTreeMap::new(),
        }
    }

    fn make_chunk(
        id: &str,
        doc_id: &str,
        title: &str,
        namespace: &str,
        text: &str,
    ) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: title.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: namespace.to_string(),
            source: "test-vault".to_string(),
            source_path: Some(format!("{doc_id}.md")),
            section: "Overview".to_string(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: 32,
            char_start: 0,
            char_end: text.len(),
            tags: vec!["architecture".to_string()],
            created_at: "2026-12-26T20:00:00Z".to_string(),
            content_hash: format!("chash-{id}"),
        }
    }

    fn write_docs_and_chunks(paths: &StorePaths, docs: &[BrainDocument], chunks: &[BrainChunk]) {
        paths.ensure_dirs().unwrap();
        let mut doc_buf = String::new();
        for doc in docs {
            doc_buf.push_str(&serde_json::to_string(doc).unwrap());
            doc_buf.push('\n');
        }
        atomic_write(&documents_file(paths), doc_buf.as_bytes()).unwrap();

        let mut chunk_buf = String::new();
        for chunk in chunks {
            chunk_buf.push_str(&serde_json::to_string(chunk).unwrap());
            chunk_buf.push('\n');
        }
        atomic_write(&chunks_file(paths), chunk_buf.as_bytes()).unwrap();
    }

    #[test]
    fn test_split_atomic_claims_preserves_versions_abbreviations_and_backticks() {
        let answer = "\
- PostgreSQL 17.2 runs on port 5432 (e.g. primary node) [1]. Redis 7.4 handles cache (i.e. sessions) [2].
* Use `foo. bar` with v1.2.3 and pi 3.14 safely!
1. Ratio is 5.0 across workers? Yes indeed.
ok
---";
        let claims = split_atomic_claims(answer);
        assert_eq!(
            claims,
            vec![
                "PostgreSQL 17.2 runs on port 5432 (e.g. primary node) [1].",
                "Redis 7.4 handles cache (i.e. sessions) [2].",
                "Use `foo. bar` with v1.2.3 and pi 3.14 safely!",
                "Ratio is 5.0 across workers?",
                "Yes indeed.",
            ]
        );
    }

    #[test]
    fn test_split_atomic_claims_thai_boundaries() {
        let answer = "\
- ระบบใช้ฐานข้อมูล PostgreSQL 17 บนพอร์ต 5432 [1]
- บริการแคชใช้ Valkey 8.0 สำหรับเซสชัน [2]
ระบบรองรับการค้นหาแบบไฮบริด  และบังคับใช้ขอบเขตความปลอดภัย";
        let claims = split_atomic_claims(answer);
        assert_eq!(claims.len(), 4);
        assert!(claims[0].contains("PostgreSQL 17"));
        assert!(claims[1].contains("Valkey 8.0"));
        assert!(claims[2].contains("ไฮบริด"));
        assert!(claims[3].contains("ความปลอดภัย"));
    }

    #[test]
    fn test_extract_inline_citations_variants_and_ignores_invalid() {
        assert_eq!(
            extract_inline_citations("Alpha [2] beta [1, 3] gamma [1][2]"),
            vec![1, 2, 3]
        );
        assert_eq!(
            extract_inline_citations("Ignore [abc], [0], [10001], [1, bad], and `arr[4]` keep [5]."),
            vec![5]
        );
        assert!(extract_inline_citations("No citations here [foo] [99999].").is_empty());
    }

    #[test]
    fn test_verify_supported_answer_with_valid_citations() {
        let passages = vec![
            make_passage(
                1,
                "Database Spec",
                "Production storage uses PostgreSQL 17.2 listening on port 5432 with WAL enabled.",
            ),
            make_passage(
                2,
                "Cache Spec",
                "Session caching uses Valkey 8.0 on port 6379 with TLS enabled.",
            ),
        ];
        let answer = "Production storage uses PostgreSQL 17.2 on port 5432 [1]. Session caching uses Valkey 8.0 on port 6379 [2].";
        let report = verify_answer_against_passages(answer, &passages, &[]);

        assert_eq!(report.total_claims, 2);
        assert_eq!(report.supported_claims, 2);
        assert_eq!(report.flagged_claims.len(), 0);
        assert_eq!(report.verdict, "verified");
        assert!((report.groundedness_score - 1.0).abs() < 1e-6);
        assert!((report.citation_precision - 1.0).abs() < 1e-6);
        assert_eq!(report.passages_used, 2);
        assert!(report.latency_ms >= 0.0);
    }

    #[test]
    fn test_verify_detects_mismatched_numbers_versions_and_symbols() {
        let passages = vec![make_passage(
            1,
            "Database Spec",
            "PostgreSQL 17 runs on port 5432 using query_rag_scoped in StorePaths.",
        )];
        let answer = "PostgreSQL 14 runs on port 9999 using fake_helper_fn in StorePaths.";
        let report = verify_answer_against_passages(answer, &passages, &[]);

        assert_eq!(report.total_claims, 1);
        assert_ne!(report.claims[0].status, ClaimStatus::Supported);
        let mismatched = &report.claims[0].mismatched_numbers_or_symbols;
        assert!(mismatched.iter().any(|s| s == "14"));
        assert!(mismatched.iter().any(|s| s == "9999"));
        assert!(mismatched.iter().any(|s| s == "fake_helper_fn"));
        assert!(!mismatched.iter().any(|s| s == "StorePaths"));
    }

    #[test]
    fn test_verify_misattributed_citation_and_out_of_range() {
        let passages = vec![
            make_passage(
                1,
                "Database Spec",
                "PostgreSQL 17 runs on port 5432 with automated daily backups.",
            ),
            make_passage(
                2,
                "Frontend Spec",
                "The dashboard renders charts with WebGL canvas components.",
            ),
        ];
        let answer = "\
PostgreSQL 17 runs on port 5432 with automated daily backups [2].
The dashboard renders charts with WebGL canvas components [9].";
        let report = verify_answer_against_passages(answer, &passages, &[]);

        assert_eq!(report.total_claims, 2);
        assert_eq!(report.misattributed_claims, 2);
        assert_eq!(report.claims[0].status, ClaimStatus::MisattributedCitation);
        assert_eq!(report.claims[0].best_passage_index, Some(1));
        assert!(
            report.claims[0]
                .suggested_fix
                .as_deref()
                .unwrap_or("")
                .contains("[1]")
        );
        assert_eq!(report.claims[1].status, ClaimStatus::MisattributedCitation);
        assert_eq!(report.claims[1].best_passage_index, Some(2));
        assert!(
            report.claims[1]
                .suggested_fix
                .as_deref()
                .unwrap_or("")
                .contains("[2]")
        );
        assert!((report.citation_precision - 0.0).abs() < 1e-6);
        assert_eq!(report.verdict, "hallucination_risk");
    }

    #[test]
    fn test_verify_standing_rule_contradictions_en_and_th() {
        let passages = vec![make_passage(
            1,
            "Legacy Note",
            "Old architecture connected to MySQL and RocksDB before the rewrite.",
        )];
        let rules = vec![
            "Never use MySQL in production; use PostgreSQL 17 instead.".to_string(),
            "We migrated from RocksDB to SQLite WAL for local persistence.".to_string(),
            "ห้ามใช้ MongoDB ในระบบ production ให้ใช้ PostgreSQL แทน".to_string(),
            "ย้ายจาก Memcached ไป Valkey สำหรับระบบแคช".to_string(),
        ];

        // Affirmative mentions of forbidden targets must be flagged.
        let bad_answer = "\
Connect the service to MySQL on port 3306 [1].
Store local embeddings inside RocksDB for speed.
ระบบควรเชื่อมต่อกับ MongoDB เพื่อเก็บเอกสาร
แคชข้อมูลด้วย Memcached เพื่อลดโหลดฐานข้อมูล";
        let report = verify_answer_against_passages(bad_answer, &passages, &rules);
        assert_eq!(report.total_claims, 4);
        assert_eq!(report.contradicted_claims, 4);
        assert_eq!(report.verdict, "hallucination_risk");
        for claim in &report.claims {
            assert_eq!(claim.status, ClaimStatus::ContradictsRule);
            assert!(claim.contradiction_detail.is_some());
            assert!(claim.suggested_fix.is_some());
        }
        assert!(
            report.claims[0]
                .suggested_fix
                .as_deref()
                .unwrap_or("")
                .contains("PostgreSQL 17")
        );
        assert!(
            report.claims[1]
                .suggested_fix
                .as_deref()
                .unwrap_or("")
                .contains("SQLite WAL")
        );
        assert!(
            report.claims[3]
                .suggested_fix
                .as_deref()
                .unwrap_or("")
                .contains("Valkey")
        );

        // Properly negated / migration-aware mentions must NOT be flagged as contradictions.
        let safe_answer = "\
Never use MySQL in production; use PostgreSQL 17 instead.
We migrated from RocksDB to SQLite WAL for local persistence.
ห้ามใช้ MongoDB ในระบบ production
ทีมย้ายจาก Memcached ไป Valkey แล้ว";
        let safe_report = verify_answer_against_passages(safe_answer, &passages, &rules);
        assert_eq!(safe_report.contradicted_claims, 0);
    }

    #[test]
    fn test_verify_thai_grounded_and_ungrounded() {
        let passages = vec![make_passage(
            1,
            "สถาปัตยกรรมฐานข้อมูล",
            "ระบบใช้ฐานข้อมูล PostgreSQL 17 บนพอร์ต 5432 พร้อมสำรองข้อมูลอัตโนมัติทุกวัน",
        )];
        let answer = "\
ระบบใช้ฐานข้อมูล PostgreSQL 17 บนพอร์ต 5432 พร้อมสำรองข้อมูลอัตโนมัติ [1]
ยานอวกาศลงจอดบนดาวอังคารเมื่อวานนี้";
        let report = verify_answer_against_passages(answer, &passages, &[]);

        assert_eq!(report.total_claims, 2);
        assert_eq!(report.claims[0].status, ClaimStatus::Supported);
        assert_eq!(report.claims[1].status, ClaimStatus::Unsupported);
        assert_eq!(report.verdict, "needs_review");
    }

    #[test]
    fn test_verify_blank_answer_returns_clean_zeroed_report() {
        let passages = vec![make_passage(1, "Doc", "PostgreSQL 17 on port 5432.")];
        let report = verify_answer_against_passages("   \n  ", &passages, &[]);
        assert_eq!(report.total_claims, 0);
        assert_eq!(report.verdict, "verified");
        assert!((report.groundedness_score - 0.0).abs() < 1e-6);
        assert!((report.citation_precision - 0.0).abs() < 1e-6);
        assert_eq!(report.passages_used, 0);
        assert!(report.claims.is_empty());
        assert!(report.flagged_claims.is_empty());
        assert!(report.latency_ms >= 0.0);
    }

    #[test]
    fn test_verify_redacts_secrets_in_outputs() {
        let secret = concat!("sk-", "live-secret1234567890abcdef1234");
        let passages = vec![make_passage(1, "Auth", "Store API tokens in the vault.")];
        let rules = vec!["Never use MySQL in production.".to_string()];
        let answer = format!("Connect to MySQL using key `{secret}` directly.");
        let report = verify_answer_against_passages(&answer, &passages, &rules);

        assert_eq!(report.total_claims, 1);
        let c = &report.claims[0];
        assert!(!c.claim.contains(secret));
        assert!(!c.contradiction_detail.as_deref().unwrap_or("").contains(secret));
        assert!(!c.suggested_fix.as_deref().unwrap_or("").contains(secret));
        assert!(c.mismatched_numbers_or_symbols.iter().all(|s| !s.contains(secret)));
    }

    #[test]
    fn test_verify_answer_scoped_validation_and_fail_closed_isolation() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Reject empty / whitespace / NUL answers.
        assert!(verify_answer_scoped(&paths, VerifyAnswerRequest::default(), None).is_err());
        assert!(verify_answer_scoped(
            &paths,
            VerifyAnswerRequest {
                answer: "   ".to_string(),
                ..VerifyAnswerRequest::default()
            },
            None,
        )
        .is_err());
        assert!(verify_answer_scoped(
            &paths,
            VerifyAnswerRequest {
                answer: "bad\0answer".to_string(),
                ..VerifyAnswerRequest::default()
            },
            None,
        )
        .is_err());

        // Seed two isolated namespaces: `alpha` and `secret-beta`.
        let docs = vec![
            make_doc(
                "doc-alpha",
                "Alpha DB Spec",
                "alpha",
                "Alpha uses PostgreSQL 17 listening on port 5432 with WAL archiving.",
            ),
            make_doc(
                "doc-beta",
                "Beta Secret Spec",
                "secret-beta",
                "Beta deploys ClickHouse 24 on port 8123 for private telemetry.",
            ),
        ];
        let chunks = vec![
            make_chunk(
                "chunk-alpha-1",
                "doc-alpha",
                "Alpha DB Spec",
                "alpha",
                &docs[0].content,
            ),
            make_chunk(
                "chunk-beta-1",
                "doc-beta",
                "Beta Secret Spec",
                "secret-beta",
                &docs[1].content,
            ),
        ];
        write_docs_and_chunks(&paths, &docs, &chunks);
        index_brain(&paths).unwrap();

        // Standing rule in `alpha` forbids MySQL; rule in `secret-beta` forbids ClickHouse Legacy.
        remember(
            &paths,
            RememberRequest {
                content: "Never use MySQL in alpha; use PostgreSQL 17 instead.".to_string(),
                title: Some("Alpha DB Rule".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("alpha".to_string()),
                tags: vec!["standing_rule".to_string()],
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();
        remember(
            &paths,
            RememberRequest {
                content: "Never use Cassandra in secret-beta.".to_string(),
                title: Some("Beta Rule".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("secret-beta".to_string()),
                tags: vec!["standing_rule".to_string()],
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let alpha_scope = vec!["alpha".to_string()];

        // Fail-closed: guest scoped to `alpha` cannot request `secret-beta`.
        let forbidden = verify_answer_scoped(
            &paths,
            VerifyAnswerRequest {
                answer: "Beta deploys ClickHouse 24 on port 8123.".to_string(),
                namespace: Some("secret-beta".to_string()),
                ..VerifyAnswerRequest::default()
            },
            Some(&alpha_scope),
        );
        assert!(forbidden.is_err());

        // Scoped retrieval inside `alpha` verifies alpha fact cleanly.
        let alpha_ok = verify_answer_scoped(
            &paths,
            VerifyAnswerRequest {
                answer: "Alpha uses PostgreSQL 17 on port 5432 with WAL archiving [1].".to_string(),
                query: Some("Alpha PostgreSQL port".to_string()),
                ..VerifyAnswerRequest::default()
            },
            Some(&alpha_scope),
        )
        .unwrap();
        assert_eq!(alpha_ok.verdict, "verified");
        assert_eq!(alpha_ok.supported_claims, 1);

        // Scoped guest in `alpha` must NOT see `secret-beta` chunks or `secret-beta` standing rules.
        let beta_not_leaked = verify_answer_scoped(
            &paths,
            VerifyAnswerRequest {
                answer: "Beta deploys ClickHouse 24 on port 8123 using Cassandra.".to_string(),
                query: Some("ClickHouse 24 Cassandra".to_string()),
                ..VerifyAnswerRequest::default()
            },
            Some(&alpha_scope),
        )
        .unwrap();
        assert_eq!(beta_not_leaked.supported_claims, 0);
        assert_eq!(
            beta_not_leaked.contradicted_claims, 0,
            "secret-beta standing rule must not leak into alpha scope"
        );

        // Alpha standing rule DOES fire inside alpha scope.
        let alpha_contradiction = verify_answer_scoped(
            &paths,
            VerifyAnswerRequest {
                answer: "Alpha should connect to MySQL for user data.".to_string(),
                ..VerifyAnswerRequest::default()
            },
            Some(&alpha_scope),
        )
        .unwrap();
        assert_eq!(alpha_contradiction.contradicted_claims, 1);
        assert_eq!(alpha_contradiction.verdict, "hallucination_risk");
    }

    #[test]
    fn test_serde_claim_status_and_request_defaults() {
        assert_eq!(
            serde_json::to_string(&ClaimStatus::Supported).unwrap(),
            "\"supported\""
        );
        assert_eq!(
            serde_json::to_string(&ClaimStatus::PartiallySupported).unwrap(),
            "\"partially_supported\""
        );
        assert_eq!(
            serde_json::to_string(&ClaimStatus::Unsupported).unwrap(),
            "\"unsupported\""
        );
        assert_eq!(
            serde_json::to_string(&ClaimStatus::MisattributedCitation).unwrap(),
            "\"misattributed_citation\""
        );
        assert_eq!(
            serde_json::to_string(&ClaimStatus::ContradictsRule).unwrap(),
            "\"contradicts_rule\""
        );

        let req: VerifyAnswerRequest =
            serde_json::from_str(r#"{"answer":"PostgreSQL 17 runs on 5432."}"#).unwrap();
        assert_eq!(req.top_k, 6);
        assert!(req.check_standing_rules);
        assert!(req.passages.is_empty());
        assert!(req.query.is_none());
        assert!(req.namespace.is_none());
    }

    #[test]
    fn test_verifier_50_claims_20_passages_subsecond_and_bounded() {
        const TOPICS: [&str; 20] = [
            "postgres",
            "valkey",
            "kafka",
            "nginx",
            "caddy",
            "vault",
            "consul",
            "nomad",
            "grafana",
            "loki",
            "tempo",
            "minio",
            "duckdb",
            "sqlite",
            "clickhouse",
            "meilisearch",
            "qdrant",
            "nats",
            "traefik",
            "envoy",
        ];

        let passages: Vec<EvidencePassage> = TOPICS
            .iter()
            .enumerate()
            .map(|(idx, topic)| {
                let passage_idx = idx + 1;
                let port = 5100 + passage_idx;
                let minor = 10 + passage_idx;
                make_passage(
                    passage_idx,
                    &format!("{topic} Spec {passage_idx}"),
                    &format!(
                        "Service {topic} runs handler_{topic} version 2.{minor} on port {port} with automated snapshots ระบบ{topic}ทำงานบนพอร์ต {port} พร้อมสำรองข้อมูลอัตโนมัติ"
                    ),
                )
            })
            .collect();

        let mut claim_lines = Vec::with_capacity(50);

        // 20 English supported claims with accurate citations [1]..=[20].
        for (idx, topic) in TOPICS.iter().enumerate() {
            let passage_idx = idx + 1;
            let port = 5100 + passage_idx;
            let minor = 10 + passage_idx;
            claim_lines.push(format!(
                "Service {topic} runs handler_{topic} version 2.{minor} on port {port} with automated snapshots [{passage_idx}]"
            ));
        }

        // 20 Thai/bilingual supported claims with accurate citations [1]..=[20].
        for (idx, topic) in TOPICS.iter().enumerate() {
            let passage_idx = idx + 1;
            let port = 5100 + passage_idx;
            claim_lines.push(format!(
                "ระบบ{topic}ทำงานบนพอร์ต {port} พร้อมสำรองข้อมูลอัตโนมัติ [{passage_idx}]"
            ));
        }

        // 5 misattributed claims citing a different passage [11]..=[15].
        for (idx, topic) in TOPICS.iter().take(5).enumerate() {
            let passage_idx = idx + 1;
            let wrong_idx = passage_idx + 10;
            let port = 5100 + passage_idx;
            let minor = 10 + passage_idx;
            claim_lines.push(format!(
                "Service {topic} runs handler_{topic} version 2.{minor} on port {port} with automated snapshots [{wrong_idx}]"
            ));
        }

        // 5 unsupported bilingual claims with no matching evidence.
        claim_lines.push(
            "Quantum orbital telescope launched toward Neptune on channel 9801".to_string(),
        );
        claim_lines.push(
            "ยานอวกาศสำรวจดาวพฤหัสบดีเดินทางถึงวงโคจรในปี 9802".to_string(),
        );
        claim_lines.push(
            "Submarine volcanic expedition recorded magma pressure 9803".to_string(),
        );
        claim_lines.push(
            "นักโบราณคดีขุดพบเหรียญทองคำโบราณจำนวน 9804 เหรียญ".to_string(),
        );
        claim_lines.push(
            "Antarctic glacier icecore sample measured isotopic ratio 9805".to_string(),
        );

        assert_eq!(claim_lines.len(), 50);
        let answer = claim_lines.join("\n");

        let report1 = verify_answer_against_passages(&answer, &passages, &[]);
        let report2 = verify_answer_against_passages(&answer, &passages, &[]);

        assert_eq!(report1.total_claims, 50);
        assert_eq!(report1.claims.len(), 50);
        assert_eq!(report1.passages_used, 20);
        assert_eq!(report1.supported_claims, 40);
        assert_eq!(report1.partially_supported_claims, 0);
        assert_eq!(report1.misattributed_claims, 5);
        assert_eq!(report1.unsupported_claims, 5);
        assert_eq!(report1.contradicted_claims, 0);
        assert_eq!(
            report1.supported_claims
                + report1.partially_supported_claims
                + report1.unsupported_claims
                + report1.misattributed_claims
                + report1.contradicted_claims,
            report1.total_claims
        );
        assert_eq!(report1.flagged_claims.len(), 10);
        assert_eq!(report1.verdict, "needs_review");
        assert!((0.0..=1.0).contains(&report1.groundedness_score));
        assert!((0.0..=1.0).contains(&report1.citation_precision));
        assert!((report1.groundedness_score - 0.8).abs() < 1e-6);
        assert!((report1.citation_precision - round4(40.0 / 45.0)).abs() < 1e-6);
        assert!(
            report1.latency_ms < 1000.0,
            "expected sub-second verification, got {} ms",
            report1.latency_ms
        );
        assert!(
            report2.latency_ms < 1000.0,
            "expected sub-second verification, got {} ms",
            report2.latency_ms
        );

        // Deterministic across repeated runs and bounded per-claim scores.
        assert_eq!(report1.verdict, report2.verdict);
        assert_eq!(report1.total_claims, report2.total_claims);
        assert_eq!(report1.supported_claims, report2.supported_claims);
        assert_eq!(
            report1.partially_supported_claims,
            report2.partially_supported_claims
        );
        assert_eq!(report1.unsupported_claims, report2.unsupported_claims);
        assert_eq!(report1.misattributed_claims, report2.misattributed_claims);
        assert_eq!(report1.contradicted_claims, report2.contradicted_claims);
        assert!((report1.groundedness_score - report2.groundedness_score).abs() < 1e-12);
        assert!((report1.citation_precision - report2.citation_precision).abs() < 1e-12);

        for (c1, c2) in report1.claims.iter().zip(&report2.claims) {
            assert!(c1.support_score.is_finite());
            assert!((0.0..=1.0).contains(&c1.support_score));
            assert_eq!(c1.claim_index, c2.claim_index);
            assert_eq!(c1.status, c2.status);
            assert_eq!(c1.best_passage_index, c2.best_passage_index);
            assert!((c1.support_score - c2.support_score).abs() < 1e-12);
        }

        // Verify claims cap (`MAX_CLAIMS_VERIFIED`) bounds oversized answers cleanly.
        let huge_answer: String = (0..(MAX_CLAIMS_VERIFIED + 120))
            .map(|i| {
                let idx = i % TOPICS.len();
                let topic = TOPICS[idx];
                let passage_idx = idx + 1;
                let port = 5100 + passage_idx;
                let minor = 10 + passage_idx;
                format!(
                    "Service {topic} runs handler_{topic} version 2.{minor} on port {port} with automated snapshots [{passage_idx}]"
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let capped = verify_answer_against_passages(&huge_answer, &passages, &[]);
        assert_eq!(capped.total_claims, MAX_CLAIMS_VERIFIED);
        assert_eq!(capped.claims.len(), MAX_CLAIMS_VERIFIED);
        assert_eq!(capped.supported_claims, MAX_CLAIMS_VERIFIED);
        assert!(capped.flagged_claims.is_empty());
        assert_eq!(capped.verdict, "verified");
        assert!((0.0..=1.0).contains(&capped.groundedness_score));
        assert!((0.0..=1.0).contains(&capped.citation_precision));
        assert!(
            capped.latency_ms < 1000.0,
            "expected bounded oversized answer to verify sub-second, got {} ms",
            capped.latency_ms
        );
    }

    #[test]
    fn test_phase38_verifier_blocks_zwsp_bidi_rule_bypass_and_caps_passages() {
        let passages = vec![make_passage(
            1,
            "Database Spec",
            "Production services use PostgreSQL 17 on port 5432 with automated backups.",
        )];
        let rules = vec![
            "Never use Mongo\u{202E}DB in production; use PostgreSQL\u{2066} 17\u{2069} instead."
                .to_string(),
        ];

        let obfuscated_answer = "\
Deploy Mongo\u{200B}DB in production.
Deploy M\u{202E}ongoDB in production.
Use \u{2066}Mon\u{200E}go\u{200F}DB\u{2069} for analytics.
Migrate records to Mongo\u{200C}\u{200D}\u{FEFF}\u{00AD}DB cluster.
Run \u{202A}fake_symbol_bidi\u{202C} on port 9999.";

        let report = verify_answer_against_passages(obfuscated_answer, &passages, &rules);
        assert_eq!(report.total_claims, 5);
        assert_eq!(report.contradicted_claims, 4);
        assert_eq!(report.verdict, "hallucination_risk");

        for claim in &report.claims[..4] {
            assert_eq!(claim.status, ClaimStatus::ContradictsRule);
            assert!(claim.contradiction_detail.is_some());
            assert!(claim.suggested_fix.is_some());
        }
        assert_ne!(report.claims[4].status, ClaimStatus::Supported);
        assert!(report.claims[4].suggested_fix.is_some());

        for claim in report.claims.iter().chain(&report.flagged_claims) {
            assert!(
                !claim.claim.chars().any(is_bidi_control_char),
                "claim leaked BiDi control char: {:?}",
                claim.claim
            );
            if let Some(detail) = &claim.contradiction_detail {
                assert!(
                    !detail.chars().any(is_bidi_control_char),
                    "contradiction_detail leaked BiDi control char: {detail:?}"
                );
            }
            if let Some(fix) = &claim.suggested_fix {
                assert!(
                    !fix.chars().any(is_bidi_control_char),
                    "suggested_fix leaked BiDi control char: {fix:?}"
                );
            }
        }
        assert_eq!(report.claims[1].claim, "Deploy MongoDB in production.");
        assert_eq!(report.claims[2].claim, "Use MongoDB for analytics.");

        // Verify passage cap (`MAX_PASSAGES_VERIFIED`) bounds oversized passage lists cleanly.
        let total_passages = MAX_PASSAGES_VERIFIED + 20;
        let mut many_passages: Vec<EvidencePassage> = (1..=total_passages)
            .map(|idx| {
                make_passage(
                    idx,
                    &format!("Service Spec {idx}"),
                    &format!(
                        "Service worker_{idx} listens on port {} with TLS enabled.",
                        6000 + idx
                    ),
                )
            })
            .collect();
        let beyond_cap_idx = MAX_PASSAGES_VERIFIED + 5;
        many_passages[beyond_cap_idx - 1] = make_passage(
            beyond_cap_idx,
            "Overflow Spec",
            "Hyperion telemetry gateway 7474 runs quantum_flux_74 with daily snapshots.",
        );

        let cap_answer = format!(
            "Service worker_1 listens on port 6001 with TLS enabled [1].\n\
Hyperion telemetry gateway 7474 runs quantum_flux_74 with daily snapshots.\n\
Hyperion telemetry gateway 7474 runs quantum_flux_74 with daily snapshots [{beyond_cap_idx}]."
        );
        let cap_report = verify_answer_against_passages(&cap_answer, &many_passages, &[]);
        assert_eq!(cap_report.passages_used, MAX_PASSAGES_VERIFIED);
        assert_eq!(cap_report.total_claims, 3);
        assert_eq!(cap_report.claims[0].status, ClaimStatus::Supported);
        assert_eq!(cap_report.claims[1].status, ClaimStatus::Unsupported);
        assert_eq!(
            cap_report.claims[2].status,
            ClaimStatus::MisattributedCitation
        );
    }

    #[test]
    fn test_phase40_numeric_units_commas_decimals_and_bypass_hardening() {
        // 1. Digit-internal commas stay intact (`1,000` != `10,000`, `10,000` == `10000`).
        let comma_passage = vec![make_passage(
            1,
            "Budget Spec",
            "Monthly budget is 10,000 USD and backup quota is $10,000.",
        )];
        let bad_comma = verify_answer_against_passages(
            "Monthly budget is 1,000 USD.\nBackup quota is $1,000.",
            &comma_passage,
            &[],
        );
        assert_ne!(bad_comma.claims[0].status, ClaimStatus::Supported);
        assert!(bad_comma.claims[0]
            .mismatched_numbers_or_symbols
            .iter()
            .any(|s| s == "1,000"));
        assert_ne!(bad_comma.claims[1].status, ClaimStatus::Supported);
        assert!(bad_comma.claims[1]
            .mismatched_numbers_or_symbols
            .iter()
            .any(|s| s == "$1,000"));

        let matching_comma = verify_answer_against_passages(
            "Monthly budget is 10000 USD and backup quota is $10000.",
            &comma_passage,
            &[],
        );
        assert!(matching_comma.claims[0]
            .mismatched_numbers_or_symbols
            .is_empty());

        // 2. Digit boundary rejects decimal/version/comma/unit/currency neighbors.
        assert!(!contains_at_digit_boundary("3.14", "14"));
        assert!(!contains_at_digit_boundary("v1.14.3", "14"));
        assert!(!contains_at_digit_boundary("0.99", "99"));
        assert!(!contains_at_digit_boundary("10,000", "000"));
        assert!(!contains_at_digit_boundary("10,000", "10"));
        assert!(!contains_at_digit_boundary("latency is 50ms", "50"));
        assert!(!contains_at_digit_boundary("rate is 50%", "50"));
        assert!(!contains_at_digit_boundary("price is $50", "50"));
        assert!(contains_at_digit_boundary("port 50, with tls", "50"));
        assert!(contains_at_digit_boundary("port 50.", "50"));
        assert!(contains_at_digit_boundary("latency is 50ms.", "50ms"));

        let decimal_passage = vec![make_passage(
            1,
            "Math Spec",
            "Constant pi is 3.14, release is v1.14.3, and confidence is 0.99.",
        )];
        let decimal_false_neg = verify_answer_against_passages(
            "Constant is 14.\nConfidence is 99.",
            &decimal_passage,
            &[],
        );
        assert!(decimal_false_neg.claims[0]
            .mismatched_numbers_or_symbols
            .iter()
            .any(|s| s == "14"));
        assert!(decimal_false_neg.claims[1]
            .mismatched_numbers_or_symbols
            .iter()
            .any(|s| s == "99"));

        // 3. Unit and currency suffixes are retained (`50s` != `50ms`, `10mb` != `10gb`, `€100` != `$100`).
        let unit_passage = vec![make_passage(
            1,
            "Limits Spec",
            "Request timeout is 50ms, cache limit is 10GB, price is $100, and retry count is 50.",
        )];
        let unit_mismatch = verify_answer_against_passages(
            "Request timeout is 50s.\nCache limit is 10MB.\nPrice is €100.\nPrice is ฿100.",
            &unit_passage,
            &[],
        );
        for (idx, expected) in ["50s", "10MB", "€100", "฿100"].iter().enumerate() {
            assert_ne!(unit_mismatch.claims[idx].status, ClaimStatus::Supported);
            assert!(unit_mismatch.claims[idx]
                .mismatched_numbers_or_symbols
                .iter()
                .any(|s| s == expected));
        }

        let unit_exact = verify_answer_against_passages(
            "Request timeout is 50ms, cache limit is 10GB, price is $100, and retry count is 50 [1].",
            &unit_passage,
            &[],
        );
        assert_eq!(unit_exact.claims[0].status, ClaimStatus::Supported);
        assert!(unit_exact.claims[0].mismatched_numbers_or_symbols.is_empty());

        // 4. Bare `"over "` no longer suppresses standing-rule contradictions, while genuine
        //    preference phrases (`prefer ... over`, `instead of`, `rather than`) remain allowed.
        let rules = vec!["Never use MySQL in production; use PostgreSQL 17 instead.".to_string()];
        let over_report = verify_answer_against_passages(
            "Connect over TLS to MySQL.\n\
             Prefer PostgreSQL over MySQL.\n\
             Use PostgreSQL instead of MySQL.\n\
             Use PostgreSQL rather than MySQL.",
            &unit_passage,
            &rules,
        );
        assert_eq!(over_report.claims[0].status, ClaimStatus::ContradictsRule);
        assert_ne!(over_report.claims[1].status, ClaimStatus::ContradictsRule);
        assert_ne!(over_report.claims[2].status, ClaimStatus::ContradictsRule);
        assert_ne!(over_report.claims[3].status, ClaimStatus::ContradictsRule);

        // 5. Extended zero-width chars (`\u{2060}`, `\u{034F}`, `\u{180E}`) cannot bypass rules.
        let zw_rule_report = verify_answer_against_passages(
            "Deploy My\u{2060}SQL in production.\n\
             Deploy My\u{034F}SQL in production.\n\
             Deploy My\u{180E}SQL in production.",
            &unit_passage,
            &rules,
        );
        assert_eq!(zw_rule_report.contradicted_claims, 3);

        // 6. Zero-width/BiDi chars stripped before critical token extraction (`99\u{200B}99` -> `9999`).
        let port_passage = vec![make_passage(
            1,
            "Port Spec",
            "Service listens on port 5432 with TLS enabled.",
        )];
        let zw_num_report = verify_answer_against_passages(
            "Service listens on port 99\u{200B}99 with TLS enabled.\n\
             Service listens on port 99\u{2060}99 with TLS enabled.",
            &port_passage,
            &[],
        );
        for claim in &zw_num_report.claims {
            assert_ne!(claim.status, ClaimStatus::Supported);
            assert!(claim
                .mismatched_numbers_or_symbols
                .iter()
                .any(|s| s == "9999"));
        }
    }

    #[test]
    fn test_phase43_flag_superseded_hippo_citations() {
        let make_hit = |rank: usize, doc_title: &str, is_superseded: bool| {
            crate::graphrag::hippo::HippoRetrievalHit {
                rank,
                passage_id: format!("p-{rank}"),
                chunk_id: format!("c-{rank}"),
                doc_id: format!("d-{rank}"),
                doc_title: doc_title.to_string(),
                namespace: "default".to_string(),
                preview: "preview".to_string(),
                score: 1.0,
                ppr_score: 0.5,
                direct_passage_score: 0.3,
                phrase_bridge_score: 0.2,
                is_superseded,
                matched_triples: Vec::new(),
                matched_phrases: Vec::new(),
            }
        };

        let hits = vec![
            make_hit(1, "Auth Architecture v2", false),
            make_hit(2, "Auth Architecture v1", true),
            make_hit(3, "Session Store Spec v1", true),
        ];

        let flagged = flag_superseded_hippo_citations(
            "Use token cookies [3], rotate keys [2], and enforce TLS [1] [2] [9].",
            &hits,
        );
        assert_eq!(flagged.len(), 2);
        assert!(flagged[0].contains("[2]") && flagged[0].contains("Auth Architecture v1"));
        assert!(flagged[1].contains("[3]") && flagged[1].contains("Session Store Spec v1"));
        assert!(flagged[0] < flagged[1]);

        assert!(flag_superseded_hippo_citations(
            "This flow is deprecated and migrated from Auth v1 [2].",
            &hits,
        )
        .is_empty());
        assert!(flag_superseded_hippo_citations(
            "ระบบเดิมเคยใช้แนวทางใน [2] ก่อนหน้านี้",
            &hits,
        )
        .is_empty());
        assert!(
            flag_superseded_hippo_citations("Production enforces Auth v2 [1].", &hits).is_empty()
        );

        let mixed = flag_superseded_hippo_citations(
            "Our legacy billing job is retired. Production enforces Auth v1 [2].",
            &hits,
        );
        assert_eq!(mixed.len(), 1);
        assert!(mixed[0].contains("[2]") && mixed[0].contains("Auth Architecture v1"));
    }
}
