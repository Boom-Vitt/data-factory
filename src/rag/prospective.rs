//! Phase 46 — Zero-LLM, Zero-Disk-Write, Fail-Closed Prospective / Anticipatory
//! Next-Hop Context Prefetch Engine (`src/rag/prospective.rs`).
//!
//! Anticipates the next-hop evidence, latent structural bridges, historical ADR
//! pitfalls, standing rules / recurring operational workflows, and (for unscoped
//! Master callers only) repository blast-radius & recommended tests before an
//! agent asks — in 100% Pure Rust with strict secret redaction and fail-closed
//! scope isolation.

use crate::brain::consolidate::{load_mined_skills, SkillLevel, SkillStatus};
use crate::brain::memory::list_active_memories_scoped;
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::{MemoryItem, MemoryKind};
use crate::brain::workflows::mine_recurring_workflows_scoped;
use crate::config::{truncate_chars, StorePaths};
use crate::graphrag::code_impact::{
    compute_blast_radius, load_code_impact, recommend_tests_for_changed_files, CodeImpactIndex,
};
use crate::graphrag::hippo::{
    predict_links_scoped, ConductanceQueryRequest, HippoQueryIntent, HippoQueryRequest,
    HippoRetrievalHit, LatentBridgeEdge, LinkPredictionQueryRequest,
};
use crate::graphrag::lineage::explain_why_scoped;
use crate::rag::prospective_types::{
    ProspectiveCodeBlastHint, ProspectiveContextRequest, ProspectiveContextResponse,
    ProspectiveDecisionWarning, ProspectiveWorkflowHint, Wave2PprConfig, Wave2PprRequest,
    MAX_ACTIVE_FILE_BYTES, MAX_PROSPECTIVE_QUERY_BYTES,
};
use crate::rag::tokenizer::{is_stopword, tokenize};
use crate::redact::redact_secrets;
use anyhow::Result;
use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

const MAX_LATENT_LINKS: usize = 6;
const MAX_DECISION_WARNINGS: usize = 4;
const MAX_RULE_HINTS: usize = 6;
const MAX_WORKFLOW_HINTS: usize = 4;
const MAX_CODE_DIRECT_DEPENDENTS: usize = 12;
const MAX_CODE_TRANSITIVE_DEPENDENTS: usize = 16;
const MAX_RECOMMENDED_TESTS: usize = 8;
const CODE_BLAST_MAX_HOPS: usize = 2;
const CODE_TEST_REC_HOPS: usize = 8;
const MAX_ANCHOR_BYTES: usize = 512;
const TITLE_MAX_CHARS: usize = 100;
const DETAIL_MAX_CHARS: usize = 240;

const GENERIC_FILE_STEMS: &[&str] = &["mod", "lib", "main", "index", "init", "__init__"];
const SOURCE_EXTENSIONS: &[&str] = &[".rs", ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".go"];

fn redact_clean(text: &str) -> String {
    redact_secrets(text).0
}

fn has_standing_rule_tag(tags: &[String]) -> bool {
    tags.iter().any(|tag| {
        let trimmed = tag.trim();
        trimmed.eq_ignore_ascii_case("standing_rule")
            || trimmed.eq_ignore_ascii_case("standing-rule")
    })
}

fn extract_file_stem(active_file: &str) -> Option<String> {
    let trimmed = active_file.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = Path::new(trimmed);
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())?;

    let is_generic = GENERIC_FILE_STEMS
        .iter()
        .any(|g| g.eq_ignore_ascii_case(stem));
    if is_generic {
        if let Some(parent) = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "src")
        {
            return Some(parent.to_string());
        }
    }
    Some(stem.to_string())
}

fn build_associative_query(query: &str, active_file: Option<&str>) -> (String, Option<String>) {
    let stem = active_file.and_then(extract_file_stem);
    let Some(ref stem_val) = stem else {
        return (query.to_string(), None);
    };

    let query_lower = query.to_ascii_lowercase();
    let stem_lower = stem_val.to_ascii_lowercase();
    if query_lower.contains(&stem_lower)
        || query.len().saturating_add(1).saturating_add(stem_val.len())
            > MAX_PROSPECTIVE_QUERY_BYTES
    {
        return (query.to_string(), stem);
    }

    (format!("{query} {stem_val}"), stem)
}

fn pick_latent_anchor(hits: &[HippoRetrievalHit], active_file_stem: Option<&str>) -> Option<String> {
    for hit in hits {
        for phrase in &hit.matched_phrases {
            let trimmed = phrase.trim();
            if trimmed.chars().count() >= 2
                && trimmed.len() <= MAX_ANCHOR_BYTES
                && !trimmed.chars().any(|c| c == '\0' || c.is_control())
                && !is_stopword(&trimmed.to_ascii_lowercase())
            {
                return Some(trimmed.to_string());
            }
        }
    }

    active_file_stem.and_then(|stem| {
        let trimmed = stem.trim();
        if trimmed.chars().count() >= 2
            && trimmed.len() <= MAX_ANCHOR_BYTES
            && !trimmed.chars().any(|c| c == '\0' || c.is_control())
        {
            Some(trimmed.to_string())
        } else {
            None
        }
    })
}

fn extract_query_tokens(text: &str) -> HashSet<String> {
    tokenize(text)
        .into_iter()
        .filter(|tok| {
            let char_count = tok.chars().count();
            if tok.is_ascii() {
                char_count >= 2 && !is_stopword(tok)
            } else {
                char_count >= 2
            }
        })
        .collect()
}

fn count_token_overlap(query_tokens: &HashSet<String>, text: &str) -> usize {
    if query_tokens.is_empty() || text.trim().is_empty() {
        return 0;
    }
    let doc_tokens: HashSet<String> = tokenize(text).into_iter().collect();
    let lower = text.to_lowercase();
    query_tokens
        .iter()
        .filter(|tok| {
            doc_tokens.contains(tok.as_str())
                || (!tok.is_ascii() && lower.contains(tok.as_str()))
        })
        .count()
}

fn clean_token_edges(raw: &str) -> &str {
    raw.trim_matches(|c: char| {
        matches!(
            c,
            '`' | '\'' | '"' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | ':' | '!' | '?'
        )
    })
}

fn extract_code_target_from_query(query: &str) -> Option<String> {
    for raw in query.split_whitespace() {
        let tok = clean_token_edges(raw);
        if tok.len() < 4 || tok.len() > MAX_ACTIVE_FILE_BYTES {
            continue;
        }
        let lower = tok.to_ascii_lowercase();
        if SOURCE_EXTENSIONS.iter().any(|ext| lower.ends_with(ext)) {
            return Some(tok.to_string());
        }
    }
    None
}

fn extract_code_target_for_index(index: &CodeImpactIndex, query: &str) -> Option<String> {
    if let Some(path_tok) = extract_code_target_from_query(query) {
        return Some(path_tok);
    }

    let raw_tokens: Vec<&str> = query
        .split_whitespace()
        .map(clean_token_edges)
        .filter(|t| t.len() >= 4 && t.len() <= MAX_ACTIVE_FILE_BYTES)
        .collect();

    for tok in &raw_tokens {
        let tok_lower = tok.to_ascii_lowercase();
        if GENERIC_FILE_STEMS
            .iter()
            .any(|g| g.eq_ignore_ascii_case(&tok_lower))
        {
            continue;
        }
        if index.files_indexed.iter().any(|f| {
            let f_lower = f.to_ascii_lowercase();
            f_lower == tok_lower
                || f_lower.ends_with(&format!("/{tok_lower}"))
                || Path::new(f)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|stem| stem.eq_ignore_ascii_case(tok))
        }) {
            return Some((*tok).to_string());
        }
    }

    for tok in &raw_tokens {
        if tok.len() < 5 {
            continue;
        }
        if index
            .symbols
            .iter()
            .any(|sym| sym.name.eq_ignore_ascii_case(tok))
        {
            return Some((*tok).to_string());
        }
    }

    None
}

fn redact_hit(mut hit: HippoRetrievalHit) -> HippoRetrievalHit {
    hit.doc_title = redact_clean(&hit.doc_title);
    hit.preview = redact_clean(&hit.preview);
    hit.matched_phrases = hit
        .matched_phrases
        .into_iter()
        .map(|p| redact_clean(&p))
        .collect();
    hit.matched_triples = hit
        .matched_triples
        .into_iter()
        .map(|t| redact_clean(&t))
        .collect();
    hit
}

fn redact_latent_link(mut edge: LatentBridgeEdge) -> LatentBridgeEdge {
    edge.surface_a = redact_clean(&edge.surface_a);
    edge.surface_b = redact_clean(&edge.surface_b);
    edge.shared_witnesses = edge
        .shared_witnesses
        .into_iter()
        .map(|w| redact_clean(&w))
        .collect();
    edge
}

fn collect_decision_warnings(
    paths: &StorePaths,
    clean: &ProspectiveContextRequest,
    active_file_stem: Option<&str>,
    effective_scopes: Option<&[String]>,
) -> Result<Vec<ProspectiveDecisionWarning>> {
    let mut explanation = explain_why_scoped(
        paths,
        &clean.query,
        clean.namespace.as_deref(),
        effective_scopes,
    )?;

    if explanation.matched_decisions.is_empty() {
        if let Some(stem) = active_file_stem {
            explanation = explain_why_scoped(
                paths,
                stem,
                clean.namespace.as_deref(),
                effective_scopes,
            )?;
        }
    }

    let mut warnings: Vec<ProspectiveDecisionWarning> = Vec::new();

    // Dead-End Prevention Guard: surface matching Falsified ideas first with exact falsified_reason.
    if let Ok(dead_ends) = crate::graphrag::concept_lineage::find_falsified_dead_ends_scoped(
        paths,
        &clean.query,
        clean.namespace.as_deref(),
        MAX_DECISION_WARNINGS,
        effective_scopes,
    ) {
        for de in dead_ends {
            warnings.push(ProspectiveDecisionWarning {
                title: truncate_chars(&redact_clean(&de.title), TITLE_MAX_CHARS),
                status: "falsified".to_string(),
                summary: truncate_chars(&redact_clean(&de.warning_en), DETAIL_MAX_CHARS),
                rejected_alternatives: vec![truncate_chars(
                    &redact_clean(&de.falsified_reason),
                    DETAIL_MAX_CHARS,
                )],
                related_files: Vec::new(),
            });
        }
    }

    let remaining = MAX_DECISION_WARNINGS.saturating_sub(warnings.len());
    warnings.extend(
        explanation
            .matched_decisions
            .into_iter()
            .take(remaining)
            .map(|rec| ProspectiveDecisionWarning {
                title: truncate_chars(&redact_clean(&rec.title), TITLE_MAX_CHARS),
                status: redact_clean(&rec.status),
                summary: truncate_chars(&redact_clean(&rec.summary), DETAIL_MAX_CHARS),
                rejected_alternatives: rec
                    .rejected_alternatives
                    .into_iter()
                    .map(|alt| truncate_chars(&redact_clean(&alt), DETAIL_MAX_CHARS))
                    .collect(),
                related_files: rec
                    .related_files
                    .into_iter()
                    .map(|file| redact_clean(&file))
                    .collect(),
            }),
    );

    Ok(warnings)
}

fn memory_rule_source_kind(item: &MemoryItem) -> &'static str {
    if has_standing_rule_tag(&item.tags) {
        "standing_rule"
    } else if matches!(item.kind, MemoryKind::Decision) {
        "decision"
    } else if matches!(item.kind, MemoryKind::Preference) {
        "preference"
    } else {
        "standing_rule"
    }
}

fn collect_workflow_and_rule_hints(
    paths: &StorePaths,
    clean: &ProspectiveContextRequest,
    associative_query: &str,
    effective_scopes: Option<&[String]>,
) -> Result<Vec<ProspectiveWorkflowHint>> {
    if !clean.include_workflows {
        return Ok(Vec::new());
    }

    let query_tokens = extract_query_tokens(associative_query);
    let mut hints = Vec::new();

    // Standing rules, decisions, preferences, and pinned memories within effective_scopes.
    let active_memories = list_active_memories_scoped(paths, effective_scopes)?;
    let mut scored_rules: Vec<(bool, usize, bool, bool, f32, MemoryItem)> = active_memories
        .into_iter()
        .filter_map(|item| {
            let is_rule_tag = has_standing_rule_tag(&item.tags);
            let eligible = is_rule_tag
                || item.pinned
                || matches!(item.kind, MemoryKind::Decision | MemoryKind::Preference);
            if !eligible {
                return None;
            }
            let combined = format!("{} {} {}", item.title, item.content, item.tags.join(" "));
            let overlap = count_token_overlap(&query_tokens, &combined);
            let high_priority = is_rule_tag || item.pinned || item.importance >= 0.85;
            if overlap == 0 && !high_priority {
                return None;
            }
            Some((
                overlap > 0,
                overlap,
                is_rule_tag,
                item.pinned,
                item.importance,
                item,
            ))
        })
        .collect();

    scored_rules.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| b.3.cmp(&a.3))
            .then_with(|| b.4.total_cmp(&a.4))
            .then_with(|| b.5.updated_at.cmp(&a.5.updated_at))
            .then_with(|| a.5.id.cmp(&b.5.id))
    });

    for (_, _, _, _, _, item) in scored_rules.into_iter().take(MAX_RULE_HINTS) {
        let raw_title = if item.title.trim().is_empty() {
            item.content.as_str()
        } else {
            item.title.as_str()
        };
        hints.push(ProspectiveWorkflowHint {
            source_kind: memory_rule_source_kind(&item).to_string(),
            title: truncate_chars(&redact_clean(raw_title), TITLE_MAX_CHARS),
            detail: truncate_chars(&redact_clean(&item.content), DETAIL_MAX_CHARS),
            namespace: redact_clean(&item.namespace),
        });
    }

    // Recurring workflows and error-fix patterns mined strictly within effective_scopes.
    let wf_report = mine_recurring_workflows_scoped(
        paths,
        clean.namespace.as_deref(),
        2,
        MAX_WORKFLOW_HINTS,
        effective_scopes,
    )?;

    let mut workflow_candidates: Vec<(bool, usize, usize, ProspectiveWorkflowHint)> = Vec::new();
    for wf in wf_report.workflows {
        let joined_steps = wf.steps.join(" -> ");
        let searchable = format!("{} {joined_steps}", wf.name);
        let overlap = count_token_overlap(&query_tokens, &searchable);
        let detail = format!("{joined_steps} ({}x)", wf.occurrences);
        workflow_candidates.push((
            overlap > 0,
            overlap,
            wf.occurrences,
            ProspectiveWorkflowHint {
                source_kind: "workflow".to_string(),
                title: truncate_chars(&redact_clean(&wf.name), TITLE_MAX_CHARS),
                detail: truncate_chars(&redact_clean(&detail), DETAIL_MAX_CHARS),
                namespace: redact_clean(&wf.namespace),
            },
        ));
    }

    for ef in wf_report.error_fix_patterns {
        let searchable = format!("{} {}", ef.error_signature, ef.fix_summary);
        let overlap = count_token_overlap(&query_tokens, &searchable);
        let detail = format!("{} ({}x)", ef.fix_summary, ef.occurrences);
        workflow_candidates.push((
            overlap > 0,
            overlap,
            ef.occurrences,
            ProspectiveWorkflowHint {
                source_kind: "error_fix".to_string(),
                title: truncate_chars(&redact_clean(&ef.error_signature), TITLE_MAX_CHARS),
                detail: truncate_chars(&redact_clean(&detail), DETAIL_MAX_CHARS),
                namespace: redact_clean(&ef.namespace),
            },
        ));
    }

    workflow_candidates.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.3.title.cmp(&b.3.title))
    });

    for (_, _, _, hint) in workflow_candidates.into_iter().take(MAX_WORKFLOW_HINTS) {
        hints.push(hint);
    }

    // Lv.3 Execution-Verified Active Skills within effective_scopes.
    let persisted_skills = load_mined_skills(paths, effective_scopes)?;
    let mut verified_candidates: Vec<(usize, u64, ProspectiveWorkflowHint)> = Vec::new();
    for skill in persisted_skills {
        if skill.level != SkillLevel::Lv3Verified || skill.status != SkillStatus::Active {
            continue;
        }
        let pre = skill.preconditions.join("; ");
        let steps_str = skill.steps.join(" -> ");
        let kw_str = skill.trigger_keywords.join(" ");
        let searchable = format!("{} {kw_str} {pre} {steps_str}", skill.title);
        let overlap = count_token_overlap(&query_tokens, &searchable);
        if !query_tokens.is_empty() && overlap == 0 {
            continue;
        }
        let detail_raw = if !steps_str.is_empty() {
            steps_str
        } else {
            pre
        };
        verified_candidates.push((
            overlap,
            skill.exec_stats.worked_count,
            ProspectiveWorkflowHint {
                source_kind: "verified_skill".to_string(),
                title: truncate_chars(&redact_clean(&skill.title), TITLE_MAX_CHARS),
                detail: truncate_chars(&redact_clean(&detail_raw), DETAIL_MAX_CHARS),
                namespace: redact_clean(&skill.scope),
            },
        ));
    }
    verified_candidates.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.title.cmp(&b.2.title))
    });
    for (_, _, hint) in verified_candidates.into_iter().take(MAX_WORKFLOW_HINTS) {
        hints.push(hint);
    }

    Ok(hints)
}

fn collect_code_blast_hint(
    paths: &StorePaths,
    clean: &ProspectiveContextRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<Option<ProspectiveCodeBlastHint>> {
    if !clean.include_code_impact {
        return Ok(None);
    }

    // CRITICAL SECURITY INVARIANT: `code_impact.json` is repo-global and NOT namespace-scoped.
    // Scoped guest tokens MUST NEVER read or leak repository dependency metadata.
    if allowed_scopes.is_some() {
        let requested_target = clean
            .active_file
            .clone()
            .or_else(|| extract_code_target_from_query(&clean.query));
        return Ok(requested_target.map(|target| ProspectiveCodeBlastHint {
            target: redact_clean(&target),
            omitted_for_scope: true,
            ..Default::default()
        }));
    }

    let Some(idx) = load_code_impact(paths)? else {
        return Ok(None);
    };

    let Some(target) = clean
        .active_file
        .clone()
        .or_else(|| extract_code_target_for_index(&idx, &clean.query))
    else {
        return Ok(None);
    };

    let blast = compute_blast_radius(&idx, &target, CODE_BLAST_MAX_HOPS);
    let test_rec =
        recommend_tests_for_changed_files(&idx, std::slice::from_ref(&target), CODE_TEST_REC_HOPS);

    if blast.resolved_files.is_empty() && test_rec.recommended_tests.is_empty() {
        return Ok(None);
    }

    let mut seen_tests = HashSet::new();
    let mut recommended_tests = Vec::new();
    for rec in test_rec.recommended_tests {
        let clean_file = redact_clean(&rec.test_file);
        if seen_tests.insert(clean_file.clone()) {
            recommended_tests.push(clean_file);
            if recommended_tests.len() >= MAX_RECOMMENDED_TESTS {
                break;
            }
        }
    }
    if recommended_tests.len() < MAX_RECOMMENDED_TESTS {
        for test_file in blast.impacted_tests {
            let clean_file = redact_clean(&test_file);
            if seen_tests.insert(clean_file.clone()) {
                recommended_tests.push(clean_file);
                if recommended_tests.len() >= MAX_RECOMMENDED_TESTS {
                    break;
                }
            }
        }
    }

    let direct_dependents = blast
        .direct_callers
        .into_iter()
        .take(MAX_CODE_DIRECT_DEPENDENTS)
        .map(|f| redact_clean(&f))
        .collect();
    let transitive_dependents = blast
        .transitive_impacted_files
        .into_iter()
        .take(MAX_CODE_TRANSITIVE_DEPENDENTS)
        .map(|f| redact_clean(&f))
        .collect();

    Ok(Some(ProspectiveCodeBlastHint {
        target: redact_clean(&target),
        direct_dependents,
        transitive_dependents,
        recommended_tests,
        omitted_for_scope: false,
    }))
}

fn intent_label_th(intent: HippoQueryIntent) -> &'static str {
    match intent {
        HippoQueryIntent::Temporal => "เชิงเวลา (temporal)",
        HippoQueryIntent::Causal => "เชิงเหตุผล/การตัดสินใจ (causal)",
        HippoQueryIntent::MultiHop => "เชื่อมโยงหลายช่วง (multi_hop)",
        HippoQueryIntent::Thematic => "ภาพรวมเชิงหัวข้อ (thematic)",
        HippoQueryIntent::CodeImpact => "ผลกระทบต่อโค้ด (code_impact)",
        HippoQueryIntent::Procedural => "ขั้นตอนปฏิบัติ (procedural)",
        HippoQueryIntent::Balanced => "สมดุลทั่วไป (balanced)",
    }
}

#[allow(clippy::too_many_arguments)]
fn format_brief_en(
    query: &str,
    active_file: Option<&str>,
    intent: HippoQueryIntent,
    wave2_triggered: bool,
    passages: &[HippoRetrievalHit],
    links: &[LatentBridgeEdge],
    decisions: &[ProspectiveDecisionWarning],
    hints: &[ProspectiveWorkflowHint],
    code_blast: Option<&ProspectiveCodeBlastHint>,
) -> String {
    let mut out = String::new();
    let wave_label = if wave2_triggered {
        "Wave-2 inhibitory expansion triggered"
    } else {
        "Wave-1 evidence sufficient"
    };
    if let Some(file) = active_file {
        let _ = writeln!(
            out,
            "Anticipatory context for \"{query}\" (active: {file}) [intent: {}, {wave_label}].",
            intent.as_str()
        );
    } else {
        let _ = writeln!(
            out,
            "Anticipatory context for \"{query}\" [intent: {}, {wave_label}].",
            intent.as_str()
        );
    }

    if passages.is_empty() {
        let _ = writeln!(out, "- Next-hop passages: none found.");
    } else {
        let top_titles: Vec<String> = passages
            .iter()
            .take(3)
            .map(|h| format!("{} [{}]", truncate_chars(&h.doc_title, 48), h.namespace))
            .collect();
        let _ = writeln!(
            out,
            "- Next-hop passages ({}): {}.",
            passages.len(),
            top_titles.join("; ")
        );
    }

    if !links.is_empty() {
        let top_links: Vec<String> = links
            .iter()
            .take(3)
            .map(|l| format!("{} <-> {} ({:.2})", l.surface_a, l.surface_b, l.score))
            .collect();
        let _ = writeln!(
            out,
            "- Latent CA3 bridges ({}): {}.",
            links.len(),
            top_links.join("; ")
        );
    }

    if !decisions.is_empty() {
        let top_decisions: Vec<String> = decisions
            .iter()
            .take(3)
            .map(|d| {
                if d.rejected_alternatives.is_empty() {
                    format!("{} [{}]", d.title, d.status)
                } else {
                    format!(
                        "{} [{} | rejected: {}]",
                        d.title,
                        d.status,
                        d.rejected_alternatives.first().map_or("", String::as_str)
                    )
                }
            })
            .collect();
        let _ = writeln!(
            out,
            "- Causal ADR / decision warnings ({}): {}.",
            decisions.len(),
            top_decisions.join("; ")
        );
    }

    if !hints.is_empty() {
        let top_hints: Vec<String> = hints
            .iter()
            .take(3)
            .map(|h| format!("[{}] {}", h.source_kind, h.title))
            .collect();
        let _ = writeln!(
            out,
            "- Standing rules & workflows ({}): {}.",
            hints.len(),
            top_hints.join("; ")
        );
    }

    if let Some(blast) = code_blast {
        if blast.omitted_for_scope {
            let _ = writeln!(
                out,
                "- Code blast-radius for \"{}\": omitted for scoped guest token.",
                blast.target
            );
        } else {
            let sample_deps: Vec<&str> = blast
                .direct_dependents
                .iter()
                .take(3)
                .map(String::as_str)
                .collect();
            let sample_tests: Vec<&str> = blast
                .recommended_tests
                .iter()
                .take(3)
                .map(String::as_str)
                .collect();
            let _ = writeln!(
                out,
                "- Code blast-radius for \"{}\": {} direct dependent(s){}, {} transitive file(s), {} recommended test(s){}.",
                blast.target,
                blast.direct_dependents.len(),
                if sample_deps.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", sample_deps.join(", "))
                },
                blast.transitive_dependents.len(),
                blast.recommended_tests.len(),
                if sample_tests.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", sample_tests.join(", "))
                },
            );
        }
    }

    redact_clean(out.trim_end())
}

#[allow(clippy::too_many_arguments)]
fn format_brief_th(
    query: &str,
    active_file: Option<&str>,
    intent: HippoQueryIntent,
    wave2_triggered: bool,
    passages: &[HippoRetrievalHit],
    links: &[LatentBridgeEdge],
    decisions: &[ProspectiveDecisionWarning],
    hints: &[ProspectiveWorkflowHint],
    code_blast: Option<&ProspectiveCodeBlastHint>,
) -> String {
    let mut out = String::new();
    let wave_label = if wave2_triggered {
        "กระตุ้นการขยาย Wave-2 แบบยับยั้งซ้ำแล้ว"
    } else {
        "หลักฐาน Wave-1 เพียงพอแล้ว"
    };
    if let Some(file) = active_file {
        let _ = writeln!(
            out,
            "บริบทคาดการณ์ล่วงหน้าสำหรับ \"{query}\" (ไฟล์ที่ทำงานอยู่: {file}) [เจตนา: {}, {wave_label}]",
            intent_label_th(intent)
        );
    } else {
        let _ = writeln!(
            out,
            "บริบทคาดการณ์ล่วงหน้าสำหรับ \"{query}\" [เจตนา: {}, {wave_label}]",
            intent_label_th(intent)
        );
    }

    if passages.is_empty() {
        let _ = writeln!(out, "- เอกสารเชื่อมโยงถัดไป: ยังไม่พบรายการที่เกี่ยวข้อง");
    } else {
        let top_titles: Vec<String> = passages
            .iter()
            .take(3)
            .map(|h| format!("{} [{}]", truncate_chars(&h.doc_title, 48), h.namespace))
            .collect();
        let _ = writeln!(
            out,
            "- เอกสารเชื่อมโยงถัดไป ({} รายการ): {}",
            passages.len(),
            top_titles.join("; ")
        );
    }

    if !links.is_empty() {
        let top_links: Vec<String> = links
            .iter()
            .take(3)
            .map(|l| format!("{} <-> {} ({:.2})", l.surface_a, l.surface_b, l.score))
            .collect();
        let _ = writeln!(
            out,
            "- สะพานความสัมพันธ์แฝง CA3 ({} เส้น): {}",
            links.len(),
            top_links.join("; ")
        );
    }

    if !decisions.is_empty() {
        let top_decisions: Vec<String> = decisions
            .iter()
            .take(3)
            .map(|d| format!("{} [{}]", d.title, d.status))
            .collect();
        let _ = writeln!(
            out,
            "- คำเตือนจากการตัดสินใจ/ADR ในอดีต ({} รายการ): {}",
            decisions.len(),
            top_decisions.join("; ")
        );
    }

    if !hints.is_empty() {
        let top_hints: Vec<String> = hints
            .iter()
            .take(3)
            .map(|h| format!("[{}] {}", h.source_kind, h.title))
            .collect();
        let _ = writeln!(
            out,
            "- กฎประจำและเวิร์กโฟลว์ที่เกี่ยวข้อง ({} รายการ): {}",
            hints.len(),
            top_hints.join("; ")
        );
    }

    if let Some(blast) = code_blast {
        if blast.omitted_for_scope {
            let _ = writeln!(
                out,
                "- ผลกระทบโค้ดสำหรับ \"{}\": ละเว้นเพื่อแยกขอบเขตสิทธิ์ของ guest token",
                blast.target
            );
        } else {
            let _ = writeln!(
                out,
                "- ผลกระทบโค้ดสำหรับ \"{}\": ไฟล์ที่พึ่งพาโดยตรง {} ไฟล์, ผลกระทบต่อเนื่อง {} ไฟล์, ชุดทดสอบที่แนะนำ {} รายการ",
                blast.target,
                blast.direct_dependents.len(),
                blast.transitive_dependents.len(),
                blast.recommended_tests.len()
            );
        }
    }

    redact_clean(out.trim_end())
}

/// Fail-closed, zero-LLM, zero-disk-write Prospective / Anticipatory Next-Hop Context Engine.
///
/// Synthesizes five anticipatory pillars strictly within `allowed_scopes`:
/// 1. Wave-2 Inhibitory Associative Next-Hop Passages
/// 2. CA3 Latent Structural Next-Hop Bridges
/// 3. Historical ADR Pitfalls & Causal Decisions
/// 4. Standing Rules & Recurring Operational Workflows (optional via `include_workflows`)
/// 5. Repository Code Blast-Radius & Recommended Tests (unscoped Master callers only)
pub fn predict_next_context_scoped(
    paths: &StorePaths,
    req: &ProspectiveContextRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<ProspectiveContextResponse> {
    let started = Instant::now();
    let clean = req.sanitized()?;
    let effective_scopes = narrow_scopes(clean.namespace.as_deref(), allowed_scopes)?;

    let (associative_query, active_file_stem) =
        build_associative_query(&clean.query, clean.active_file.as_deref());

    // Pillar 1 — Wave-2 Inhibitory Associative Next-Hop Passages (zero disk writes).
    let w2_req = Wave2PprRequest {
        conductance: ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: associative_query.clone(),
                top_k: clean.top_k,
                namespace: clean.namespace.clone(),
                ..HippoQueryRequest::default()
            },
            as_of: clean.as_of.clone(),
            ..ConductanceQueryRequest::default()
        },
        wave2_config: Wave2PprConfig::default(),
    };
    let wave2 = super::wave2_ppr::query_wave2_hippo_scoped(
        paths,
        &w2_req,
        effective_scopes.as_deref(),
    )?;
    let next_hop_passages: Vec<HippoRetrievalHit> =
        wave2.hits.into_iter().map(redact_hit).collect();

    // Pillar 2 — CA3 Latent Next-Hop Bridges (zero disk writes; graceful degradation on empty graph).
    let anchor = pick_latent_anchor(&next_hop_passages, active_file_stem.as_deref());
    let link_req = LinkPredictionQueryRequest {
        target: anchor,
        namespace: clean.namespace.clone(),
        top_k: MAX_LATENT_LINKS,
        min_score: None,
    };
    let predicted_latent_links = match predict_links_scoped(
        paths,
        &link_req,
        effective_scopes.as_deref(),
    ) {
        Ok(resp) => resp
            .predicted_links
            .into_iter()
            .map(redact_latent_link)
            .collect(),
        Err(_) => Vec::new(),
    };

    // Pillar 3 — Historical ADR Pitfalls & Causal Decisions (strictly scoped, zero disk writes).
    let decision_warnings = collect_decision_warnings(
        paths,
        &clean,
        active_file_stem.as_deref(),
        effective_scopes.as_deref(),
    )?;

    // Pillar 4 — Standing Rules & Recurring Operational Workflows (zero disk writes).
    let workflow_and_rule_hints = collect_workflow_and_rule_hints(
        paths,
        &clean,
        &associative_query,
        effective_scopes.as_deref(),
    )?;

    // Pillar 5 — Repository Code Blast-Radius & Recommended Tests (unscoped Master only).
    let code_blast_hint = collect_code_blast_hint(paths, &clean, allowed_scopes)?;

    let safe_query = redact_clean(&clean.query);
    let safe_active_file = clean.active_file.as_deref().map(redact_clean);

    let anticipatory_brief_en = format_brief_en(
        &safe_query,
        safe_active_file.as_deref(),
        wave2.detected_intent,
        wave2.wave2_triggered,
        &next_hop_passages,
        &predicted_latent_links,
        &decision_warnings,
        &workflow_and_rule_hints,
        code_blast_hint.as_ref(),
    );
    let anticipatory_brief_th = format_brief_th(
        &safe_query,
        safe_active_file.as_deref(),
        wave2.detected_intent,
        wave2.wave2_triggered,
        &next_hop_passages,
        &predicted_latent_links,
        &decision_warnings,
        &workflow_and_rule_hints,
        code_blast_hint.as_ref(),
    );

    Ok(ProspectiveContextResponse {
        query: safe_query,
        active_file: safe_active_file,
        detected_intent: wave2.detected_intent,
        wave2_triggered: wave2.wave2_triggered,
        sufficiency_before: wave2.sufficiency_before,
        sufficiency_after: wave2.sufficiency_after,
        next_hop_passages,
        predicted_latent_links,
        decision_warnings,
        workflow_and_rule_hints,
        code_blast_hint,
        anticipatory_brief_en,
        anticipatory_brief_th,
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::ingest::{chunks_file, documents_file};
    use crate::brain::memory::remember;
    use crate::brain::types::{BrainChunk, BrainDocKind, BrainDocument, RememberRequest};
    use crate::graphrag::code_impact::{save_code_impact, CodeEdge, CodeLanguage, CodeSymbol};
    use crate::graphrag::hippo::persistence::hippo_dual_graph_path;
    use crate::rag::prospective_types::MAX_PROSPECTIVE_TOP_K;
    use std::collections::BTreeMap;
    use std::fs;
    use tempfile::TempDir;

    fn test_paths() -> (TempDir, StorePaths) {
        let dir = TempDir::new().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().expect("ensure_dirs");
        (dir, paths)
    }

    fn write_docs_and_chunks(paths: &StorePaths, docs: &[BrainDocument], chunks: &[BrainChunk]) {
        let mut doc_body = String::new();
        for d in docs {
            doc_body.push_str(&serde_json::to_string(d).expect("serialize doc"));
            doc_body.push('\n');
        }
        fs::write(documents_file(paths), doc_body).expect("write docs");

        let mut chunk_body = String::new();
        for c in chunks {
            chunk_body.push_str(&serde_json::to_string(c).expect("serialize chunk"));
            chunk_body.push('\n');
        }
        fs::write(chunks_file(paths), chunk_body).expect("write chunks");
    }

    fn make_doc(id: &str, ns: &str, title: &str, content: &str) -> BrainDocument {
        BrainDocument {
            id: id.to_string(),
            title: title.to_string(),
            content: content.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: ns.to_string(),
            source: format!("{id}.md"),
            source_path: None,
            tags: Vec::new(),
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-12-01T00:00:00Z".to_string(),
            updated_at: "2026-12-01T00:00:00Z".to_string(),
            content_hash: id.to_string(),
            metadata: BTreeMap::new(),
        }
    }

    fn make_chunk(id: &str, doc_id: &str, ns: &str, title: &str, text: &str) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: title.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: ns.to_string(),
            source: format!("{doc_id}.md"),
            source_path: None,
            section: String::new(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: 48,
            char_start: 0,
            char_end: text.len(),
            tags: Vec::new(),
            created_at: "2026-12-01T00:00:00Z".to_string(),
            content_hash: id.to_string(),
        }
    }

    fn seed_dual_tenant_store(paths: &StorePaths) {
        let alpha_doc1 = make_doc(
            "doc_alpha_token",
            "alpha",
            "Alpha JWT Guard Architecture",
            "TokenGuard uses Ed25519 signing for alpha API gateways and rotates signing keys weekly. \
             Step 1: run cargo test auth_guard. Step 2: verify jwt_claims rotation.",
        );
        let alpha_doc2 = make_doc(
            "doc_alpha_rotation",
            "alpha",
            "Alpha Key Rotation Runbook",
            "KeyRotationService depends on TokenGuard and writes audit checkpoints to Postgres. \
             Step 1: run cargo test auth_guard. Step 2: verify jwt_claims rotation.",
        );
        let beta_doc = make_doc(
            "doc_beta_secret",
            "beta",
            "Beta Vault Sentinel",
            "BetaVaultSentinel9911 handles beta TokenGuard payroll settlement and private treasury keys.",
        );

        let chunks = vec![
            make_chunk(
                "chk_alpha_1",
                &alpha_doc1.id,
                "alpha",
                &alpha_doc1.title,
                &alpha_doc1.content,
            ),
            make_chunk(
                "chk_alpha_2",
                &alpha_doc2.id,
                "alpha",
                &alpha_doc2.title,
                &alpha_doc2.content,
            ),
            make_chunk(
                "chk_beta_1",
                &beta_doc.id,
                "beta",
                &beta_doc.title,
                &beta_doc.content,
            ),
        ];
        write_docs_and_chunks(paths, &[alpha_doc1, alpha_doc2, beta_doc], &chunks);

        // Causal ADR decision in alpha (with rejected alternative and a fake secret to test redaction).
        remember(
            paths,
            RememberRequest {
                content: concat!(
                    "We chose Ed25519 TokenGuard verification instead of HS256 shared secrets ",
                    "because symmetric key leaks broke stateless auth in src/auth/token.rs. ",
                    "Synthetic leaked token ",
                    "sk-",
                    "proj-",
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456 must never appear."
                )
                .to_string(),
                title: Some("ADR: Ed25519 TokenGuard Signing".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("alpha".to_string()),
                tags: vec!["adr".to_string(), "decision".to_string()],
                importance: Some(0.95),
                pinned: false,
                ..Default::default()
            },
        )
        .expect("remember alpha decision");

        // Standing rule in alpha.
        remember(
            paths,
            RememberRequest {
                content: "AlphaStandingRule4601: Always validate Ed25519 TokenGuard audience claims before issuing sessions."
                    .to_string(),
                title: Some("Alpha TokenGuard Standing Rule".to_string()),
                kind: Some(MemoryKind::Preference),
                namespace: Some("alpha".to_string()),
                tags: vec!["standing_rule".to_string()],
                importance: Some(0.95),
                pinned: true,
                ..Default::default()
            },
        )
        .expect("remember alpha rule");

        // Cross-tenant beta decision + standing rule (MUST NOT leak into alpha guest calls).
        remember(
            paths,
            RememberRequest {
                content: "BetaDecisionSentinel9912: Beta chose HS256 TokenGuard instead of Ed25519 for legacy payroll."
                    .to_string(),
                title: Some("BetaDecisionSentinel9912".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("beta".to_string()),
                tags: vec!["adr".to_string(), "decision".to_string()],
                importance: Some(0.95),
                pinned: true,
                ..Default::default()
            },
        )
        .expect("remember beta decision");

        remember(
            paths,
            RememberRequest {
                content: "BetaRuleSentinel9913: Never touch beta treasury TokenGuard keys."
                    .to_string(),
                title: Some("BetaRuleSentinel9913".to_string()),
                kind: Some(MemoryKind::Preference),
                namespace: Some("beta".to_string()),
                tags: vec!["standing_rule".to_string()],
                importance: Some(0.95),
                pinned: true,
                ..Default::default()
            },
        )
        .expect("remember beta rule");

        // Seed repo-global code_impact.json (unscoped Master only!).
        let index = CodeImpactIndex {
            version: 1,
            built_at: "2026-12-27T00:00:00Z".to_string(),
            root_dir: Some("/repo".to_string()),
            files_indexed: vec![
                "src/auth/token.rs".to_string(),
                "src/server/guard.rs".to_string(),
                "tests/auth_guard_test.rs".to_string(),
            ],
            symbols: vec![CodeSymbol {
                id: "sym_verify_token".to_string(),
                name: "verify_token_guard".to_string(),
                kind: "fn".to_string(),
                file_path: "src/auth/token.rs".to_string(),
                line: 12,
                language: CodeLanguage::Rust,
                exported: true,
            }],
            edges: vec![
                CodeEdge {
                    from_file: "src/server/guard.rs".to_string(),
                    to_file: "src/auth/token.rs".to_string(),
                    relation: "calls_symbol".to_string(),
                    symbol_or_ref: "verify_token_guard".to_string(),
                },
                CodeEdge {
                    from_file: "tests/auth_guard_test.rs".to_string(),
                    to_file: "src/server/guard.rs".to_string(),
                    relation: "tests".to_string(),
                    symbol_or_ref: "guard".to_string(),
                },
            ],
            routes: Vec::new(),
            mcp_tools: Vec::new(),
        };
        save_code_impact(paths, &index).expect("save code impact");
    }

    #[test]
    fn prospective_request_sanitized_validates_and_clamps() {
        let empty = ProspectiveContextRequest {
            query: "   ".to_string(),
            ..Default::default()
        };
        assert!(empty.sanitized().is_err());

        let nul_query = ProspectiveContextRequest {
            query: "hello\0world".to_string(),
            ..Default::default()
        };
        assert!(nul_query.sanitized().is_err());

        let huge_query = ProspectiveContextRequest {
            query: "a".repeat(MAX_PROSPECTIVE_QUERY_BYTES + 1),
            ..Default::default()
        };
        assert!(huge_query.sanitized().is_err());

        let ctrl_file = ProspectiveContextRequest {
            query: "auth guard".to_string(),
            active_file: Some("src/auth/\ntoken.rs".to_string()),
            ..Default::default()
        };
        assert!(ctrl_file.sanitized().is_err());

        let valid = ProspectiveContextRequest {
            query: "  TokenGuard rotation  ".to_string(),
            active_file: Some("  src/auth/token.rs  ".to_string()),
            namespace: Some("  alpha ".to_string()),
            top_k: 999,
            include_code_impact: true,
            include_workflows: true,
            as_of: Some("  2026-12-27 ".to_string()),
        }
        .sanitized()
        .expect("valid request");

        assert_eq!(valid.query, "TokenGuard rotation");
        assert_eq!(valid.active_file.as_deref(), Some("src/auth/token.rs"));
        assert_eq!(valid.namespace.as_deref(), Some("alpha"));
        assert_eq!(valid.top_k, MAX_PROSPECTIVE_TOP_K);
        assert_eq!(valid.as_of.as_deref(), Some("2026-12-27"));
    }

    #[test]
    fn unscoped_prospective_prefetch_surfaces_all_pillars_and_redacts_secrets() {
        let (_dir, paths) = test_paths();
        seed_dual_tenant_store(&paths);

        let req = ProspectiveContextRequest {
            query: "TokenGuard Ed25519 signing rotation".to_string(),
            active_file: Some("src/auth/token.rs".to_string()),
            namespace: None,
            top_k: 6,
            include_code_impact: true,
            include_workflows: true,
            as_of: None,
        };

        let resp = predict_next_context_scoped(&paths, &req, None).expect("unscoped prefetch");

        assert!(
            !resp.next_hop_passages.is_empty(),
            "expected Wave-2 next-hop passages"
        );
        assert!(
            resp.decision_warnings
                .iter()
                .any(|d| d.title.contains("TokenGuard")),
            "expected causal ADR decision warning for TokenGuard"
        );
        assert!(
            resp.workflow_and_rule_hints
                .iter()
                .any(|h| h.detail.contains("AlphaStandingRule4601")),
            "expected standing rule hint"
        );

        let blast = resp
            .code_blast_hint
            .as_ref()
            .expect("expected code blast hint for unscoped caller");
        assert!(!blast.omitted_for_scope);
        assert_eq!(blast.target, "src/auth/token.rs");
        assert!(
            blast
                .direct_dependents
                .contains(&"src/server/guard.rs".to_string()),
            "expected direct dependent src/server/guard.rs, got {:?}",
            blast.direct_dependents
        );
        assert!(
            blast
                .recommended_tests
                .contains(&"tests/auth_guard_test.rs".to_string()),
            "expected recommended test tests/auth_guard_test.rs, got {:?}",
            blast.recommended_tests
        );

        assert!(!resp.anticipatory_brief_en.is_empty());
        assert!(!resp.anticipatory_brief_th.is_empty());
        let serialized = serde_json::to_string(&resp).expect("serialize response");
        assert!(
            !serialized.contains(concat!("sk-", "proj-", "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456")),
            "raw secret must never leak into prospective response"
        );
    }

    #[test]
    fn scoped_guest_isolates_tenant_omits_code_impact_and_writes_zero_disk_files() {
        let (_dir, paths) = test_paths();
        seed_dual_tenant_store(&paths);

        assert!(
            !hippo_dual_graph_path(&paths).exists(),
            "precondition: hippo_dual_graph.json must not exist before query"
        );
        assert!(
            !paths.graph.join("graph.json").exists(),
            "precondition: graph.json must not exist before query"
        );

        let req = ProspectiveContextRequest {
            query: "TokenGuard Ed25519 signing BetaVaultSentinel9911".to_string(),
            active_file: Some("src/auth/token.rs".to_string()),
            namespace: None,
            top_k: 8,
            include_code_impact: true,
            include_workflows: true,
            as_of: None,
        };
        let allowed = vec!["alpha".to_string()];

        let resp =
            predict_next_context_scoped(&paths, &req, Some(&allowed)).expect("scoped prefetch");

        assert!(
            !resp.next_hop_passages.is_empty(),
            "expected alpha next-hop passages"
        );
        for hit in &resp.next_hop_passages {
            assert_eq!(hit.namespace, "alpha", "cross-tenant passage leaked");
        }
        for hint in &resp.workflow_and_rule_hints {
            assert_eq!(hint.namespace, "alpha", "cross-tenant rule/workflow leaked");
        }
        for link in &resp.predicted_latent_links {
            assert!(
                link.namespaces.iter().all(|ns| ns == "alpha"),
                "cross-tenant latent link leaked: {:?}",
                link.namespaces
            );
        }

        // Repo-global code_impact.json MUST be omitted with omitted_for_scope == true.
        let blast = resp
            .code_blast_hint
            .as_ref()
            .expect("expected auditable scope-omitted code blast hint");
        assert!(blast.omitted_for_scope);
        assert!(blast.direct_dependents.is_empty());
        assert!(blast.transitive_dependents.is_empty());
        assert!(blast.recommended_tests.is_empty());

        // Verify zero beta data or repo-global code_impact paths leaked anywhere in payload.
        let serialized = serde_json::to_string(&resp).expect("serialize scoped response");
        assert!(!serialized.contains("BetaDecisionSentinel9912"));
        assert!(!serialized.contains("BetaRuleSentinel9913"));
        assert!(!serialized.contains("Beta Vault Sentinel"));
        assert!(!serialized.contains("src/server/guard.rs"));
        assert!(!serialized.contains("tests/auth_guard_test.rs"));

        // Verify ZERO disk writes occurred during prospective prefetch.
        assert!(
            !hippo_dual_graph_path(&paths).exists(),
            "prospective prefetch must not write hippo_dual_graph.json"
        );
        assert!(
            !paths.graph.join("graph.json").exists(),
            "prospective prefetch must not write graph.json"
        );
    }

    #[test]
    fn empty_scope_and_cross_tenant_namespace_fail_closed() {
        let (_dir, paths) = test_paths();
        let req = ProspectiveContextRequest {
            query: "TokenGuard".to_string(),
            ..Default::default()
        };

        let empty_err = predict_next_context_scoped(&paths, &req, Some(&[]));
        assert!(empty_err.is_err(), "empty guest allowlist must fail closed");

        let cross_req = ProspectiveContextRequest {
            query: "TokenGuard".to_string(),
            namespace: Some("beta".to_string()),
            ..Default::default()
        };
        let allowed = vec!["alpha".to_string()];
        let cross_err = predict_next_context_scoped(&paths, &cross_req, Some(&allowed));
        assert!(
            cross_err.is_err(),
            "requesting namespace outside allowed_scopes must fail closed"
        );
    }
}
