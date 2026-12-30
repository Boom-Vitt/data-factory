//! Adaptive Context Budget Optimizer & Prompt Token Telemetry.
//!
//! Allocates a caller-specified token window (`256..=262_144`, default `8_192`)
//! across six Second Brain retrieval strata — `standing_rules`, `blackboard`,
//! `causal_decisions`, `raptor_summaries`, `code_impact`, and `evidence_chunks` —
//! using profile- and window-adaptive weights (`balanced`, `coding`, `research`,
//! `compact`), bilingual Thai/CJK/Latin token estimation via
//! [`crate::rag::packer::estimate_bilingual_tokens`], strict fail-closed guest
//! scope isolation via [`crate::brain::tokens::narrow_scopes`], secret redaction
//! via [`crate::redact::redact_secrets`], and full unused-budget rollover into
//! `evidence_chunks` so zero prompt capacity is wasted.

use crate::brain::blackboard::list_blackboard_scoped;
use crate::brain::consolidate::{load_mined_skills, SkillLevel, SkillStatus};
use crate::brain::memory::{detect_stale_derived_memories_scoped, list_active_memories_scoped};
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::{
    EvidenceCalibration, FalsifiedIdeaWarning, KvCacheTelemetry, MemoryItem, StaleDerivedWarning,
    TimelineNoteEntry,
};
use crate::config::StorePaths;
use crate::graphrag::code_impact::{
    compute_blast_radius, load_code_impact, recommend_tests_for_changed_files,
};
use crate::graphrag::concept_lineage::find_falsified_dead_ends_scoped;
use crate::graphrag::lineage::explain_why_scoped;
use crate::rag::packer::{
    estimate_bilingual_tokens, pack_stratified_context, sha256_hex, HotDeltaItem,
    StratifiedPackConfig, StratifiedPackedContext, Stratum0Item, WorkingMemoryEntry,
    WorkingMemorySession,
};
use crate::rag::planner::{retrieve_agentic_multihop, AgenticRagRequest};
use crate::rag::raptor::{load_raptor_tree, query_raptor_tree_scoped, RaptorLevel};
use crate::redact::redact_secrets;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

const DEFAULT_BUDGET_TOKENS: usize = 8_192;
const MIN_BUDGET_TOKENS: usize = 256;
const MAX_BUDGET_TOKENS: usize = 262_144;
const TIGHT_BUDGET_THRESHOLD: usize = 4_096;
const MAX_CACHED_KV_SESSIONS: usize = 256;

const STRATUM_STANDING_RULES: &str = "standing_rules";
const STRATUM_BLACKBOARD: &str = "blackboard";
const STRATUM_CAUSAL_DECISIONS: &str = "causal_decisions";
const STRATUM_RAPTOR_SUMMARIES: &str = "raptor_summaries";
const STRATUM_EVIDENCE_CHUNKS: &str = "evidence_chunks";
const STRATUM_CODE_IMPACT: &str = "code_impact";

const MAX_BLACKBOARD_ITEMS: usize = 32;
const MAX_RAPTOR_ITEMS: usize = 8;
const CODE_IMPACT_MAX_HOPS: usize = 3;
const MIN_TRUNCATED_GRAPHEMES: usize = 8;

fn default_budget_tokens() -> usize {
    DEFAULT_BUDGET_TOKENS
}

/// Request payload for adaptive multi-stratum context packing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetPackRequest {
    pub query: String,
    #[serde(default = "default_budget_tokens")]
    pub token_budget: usize,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub code_target: Option<String>,
    #[serde(default)]
    pub profile: Option<String>,
}

impl Default for BudgetPackRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            token_budget: DEFAULT_BUDGET_TOKENS,
            namespace: None,
            code_target: None,
            profile: None,
        }
    }
}

/// Per-stratum budget allocation and actual token utilization telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratumAllocation {
    pub stratum: String,
    pub allocated_tokens: usize,
    pub used_tokens: usize,
    pub items_included: usize,
    pub utilization: f64,
}

/// Result of adaptive multi-stratum context packing with token telemetry and
/// deduplicated inline `[n]` citations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetPackedResult {
    pub query: String,
    pub profile: String,
    pub token_budget: usize,
    pub total_tokens_used: usize,
    pub budget_utilization: f64,
    pub strata: Vec<StratumAllocation>,
    pub packed_prompt: String,
    pub citations: Vec<String>,
    /// Optional KV-cache prefix stability telemetry (v0.4, backward-compatible).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_cache: Option<KvCacheTelemetry>,
    /// Dead-End Prevention warnings for matching `Falsified` ideas (v0.4, backward-compatible).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dead_end_warnings: Vec<FalsifiedIdeaWarning>,
}

/// Request payload for 3-stratum KV-cache-stable context packing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratifiedBudgetRequest {
    pub query: String,
    #[serde(default = "default_budget_tokens")]
    pub token_budget: usize,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub code_target: Option<String>,
    #[serde(default)]
    pub profile: Option<String>,
    /// Optional multi-turn session identifier for append-only Stratum 1 working memory.
    #[serde(default)]
    pub session_id: Option<String>,
    /// Include prospective next-hop prefetch summary in Stratum 2 (default `true`).
    #[serde(default = "default_true")]
    pub include_prospective: bool,
    /// Include FlexA-Mem-style compact 1-line Timeline-of-Notes index in Stratum 1 (default `false`).
    #[serde(default)]
    pub include_timeline: bool,
    /// Specific memory IDs to expand in-place into verbatim raw content in Stratum 2 (fail-closed scoped).
    #[serde(default)]
    pub expand_ids: Vec<String>,
}

fn default_true() -> bool {
    true
}

impl Default for StratifiedBudgetRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            token_budget: DEFAULT_BUDGET_TOKENS,
            namespace: None,
            code_target: None,
            profile: None,
            session_id: None,
            include_prospective: true,
            include_timeline: false,
            expand_ids: Vec::new(),
        }
    }
}

/// Result of 3-stratum KV-cache-stable context packing with full telemetry, timeline index,
/// evidence calibration, stale derived warnings, and dead-end warnings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratifiedBudgetResult {
    pub query: String,
    pub profile: String,
    pub token_budget: usize,
    pub packed: StratifiedPackedContext,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dead_end_warnings: Vec<FalsifiedIdeaWarning>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub timeline_index: Vec<TimelineNoteEntry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expanded_note_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<EvidenceCalibration>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stale_derived_warnings: Vec<StaleDerivedWarning>,
}

struct PackItem {
    citation_key: String,
    citation_label: String,
    body: String,
}

struct StratumPackStats {
    used_tokens: usize,
    items_included: usize,
}

struct PromptPacker {
    prompt: String,
    token_budget: usize,
    citations: Vec<String>,
    citation_index: HashMap<String, usize>,
    seen_citation_lines: HashSet<String>,
}

impl PromptPacker {
    fn new(token_budget: usize) -> Self {
        Self {
            prompt: String::new(),
            token_budget,
            citations: Vec::new(),
            citation_index: HashMap::new(),
            seen_citation_lines: HashSet::new(),
        }
    }

    fn current_tokens(&self) -> usize {
        estimate_bilingual_tokens(&self.prompt)
    }

    fn pack_stratum(
        &mut self,
        heading: &str,
        items: Vec<PackItem>,
        stratum_budget: usize,
    ) -> StratumPackStats {
        if items.is_empty() || stratum_budget == 0 {
            return StratumPackStats {
                used_tokens: 0,
                items_included: 0,
            };
        }

        let before_tokens = self.current_tokens();
        if before_tokens >= self.token_budget {
            return StratumPackStats {
                used_tokens: 0,
                items_included: 0,
            };
        }

        let mut has_section_header = false;
        let mut items_included = 0usize;

        for item in items {
            let (redacted_body, _) = redact_secrets(&item.body);
            let cleaned_body = redacted_body.trim();
            if cleaned_body.is_empty() {
                continue;
            }
            let (redacted_label, _) = redact_secrets(&item.citation_label);
            let cleaned_label = redacted_label.trim();

            let (citation_num, is_new_citation) =
                if let Some(&existing) = self.citation_index.get(&item.citation_key) {
                    (existing, false)
                } else {
                    (self.citations.len() + 1, true)
                };
            let prefix = format!("- [{citation_num}] ");

            let saved_len = self.prompt.len();
            self.push_item_prefix(heading, has_section_header, &prefix);
            self.prompt.push_str(cleaned_body);

            let candidate_total = self.current_tokens();
            let stratum_delta = candidate_total.saturating_sub(before_tokens);
            if candidate_total <= self.token_budget && stratum_delta <= stratum_budget {
                has_section_header = true;
                items_included += 1;
                if is_new_citation {
                    self.commit_citation(item.citation_key, citation_num, cleaned_label);
                }
                continue;
            }

            // Full item did not fit; roll back and try graceful grapheme-safe truncation.
            self.prompt.truncate(saved_len);
            if self.try_append_truncated_item(
                heading,
                has_section_header,
                &prefix,
                cleaned_body,
                (before_tokens, stratum_budget),
            ) {
                items_included += 1;
                if is_new_citation {
                    self.commit_citation(item.citation_key, citation_num, cleaned_label);
                }
            }
            break;
        }

        let used_tokens = self.current_tokens().saturating_sub(before_tokens);
        StratumPackStats {
            used_tokens,
            items_included,
        }
    }

    fn push_item_prefix(&mut self, heading: &str, has_section_header: bool, prefix: &str) {
        if !has_section_header {
            if !self.prompt.is_empty() {
                self.prompt.push_str("\n\n");
            }
            self.prompt.push_str(heading);
            self.prompt.push('\n');
        } else {
            self.prompt.push('\n');
        }
        self.prompt.push_str(prefix);
    }

    fn try_append_truncated_item(
        &mut self,
        heading: &str,
        has_section_header: bool,
        prefix: &str,
        body: &str,
        limits: (usize, usize),
    ) -> bool {
        let (before_tokens, stratum_budget) = limits;
        let boundaries = grapheme_boundaries(body);
        if boundaries.len() < MIN_TRUNCATED_GRAPHEMES {
            return false;
        }

        let saved_len = self.prompt.len();
        self.push_item_prefix(heading, has_section_header, prefix);
        let body_start_len = self.prompt.len();

        // Verify that even the minimal meaningful snippet + "..." fits.
        let min_end = boundaries[MIN_TRUNCATED_GRAPHEMES - 1];
        self.prompt.push_str(body[..min_end].trim_end());
        self.prompt.push_str("...");
        let min_total = self.current_tokens();
        let min_delta = min_total.saturating_sub(before_tokens);
        self.prompt.truncate(body_start_len);

        if min_total > self.token_budget || min_delta > stratum_budget {
            self.prompt.truncate(saved_len);
            return false;
        }

        // Binary search for the largest grapheme prefix that fits within both
        // the stratum allocation and the global token budget.
        let mut lo = MIN_TRUNCATED_GRAPHEMES;
        let mut hi = boundaries.len();
        let mut best = MIN_TRUNCATED_GRAPHEMES;

        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let byte_end = boundaries[mid - 1];
            self.prompt.push_str(body[..byte_end].trim_end());
            self.prompt.push_str("...");

            let candidate_total = self.current_tokens();
            let candidate_delta = candidate_total.saturating_sub(before_tokens);
            self.prompt.truncate(body_start_len);

            if candidate_total <= self.token_budget && candidate_delta <= stratum_budget {
                best = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }

        let mut byte_end = boundaries[best - 1];
        // Snap back to a nearby whitespace boundary for spaced scripts without
        // collapsing continuous Thai/CJK prose.
        let prefix_slice = &body[..byte_end];
        if let Some(ws_idx) = prefix_slice
            .rfind(char::is_whitespace)
            .filter(|&idx| idx > 0 && byte_end.saturating_sub(idx) <= byte_end / 6)
        {
            let candidate = prefix_slice[..ws_idx].trim_end();
            if grapheme_boundaries(candidate).len() >= MIN_TRUNCATED_GRAPHEMES {
                byte_end = candidate.len();
            }
        }

        let final_slice = body[..byte_end].trim_end();
        if final_slice.is_empty() {
            self.prompt.truncate(saved_len);
            return false;
        }

        self.prompt.push_str(final_slice);
        self.prompt.push_str("...");

        let final_total = self.current_tokens();
        let final_delta = final_total.saturating_sub(before_tokens);
        if final_total <= self.token_budget && final_delta <= stratum_budget {
            true
        } else {
            self.prompt.truncate(saved_len);
            false
        }
    }

    fn commit_citation(&mut self, key: String, num: usize, label: &str) {
        self.citation_index.insert(key, num);
        let entry = if label.is_empty() {
            format!("[{num}]")
        } else {
            format!("[{num}] {label}")
        };
        if self.seen_citation_lines.insert(entry.clone()) {
            self.citations.push(entry);
        }
    }
}

fn normalize_profile(profile: Option<&str>) -> &'static str {
    match profile
        .map(str::trim)
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "coding" => "coding",
        "research" => "research",
        "compact" => "compact",
        _ => "balanced",
    }
}

/// Maps a [`crate::graphrag::hippo::HippoQueryIntent`] to the corresponding
/// adaptive context budget profile name (`"coding"`, `"research"`, `"compact"`,
/// or `"balanced"`).
pub fn hippo_intent_to_budget_profile(
    intent: crate::graphrag::hippo::HippoQueryIntent,
) -> &'static str {
    use crate::graphrag::hippo::HippoQueryIntent;
    match intent {
        HippoQueryIntent::CodeImpact => "coding",
        HippoQueryIntent::Thematic | HippoQueryIntent::Causal => "research",
        HippoQueryIntent::Procedural => "compact",
        HippoQueryIntent::Balanced | HippoQueryIntent::Temporal | HippoQueryIntent::MultiHop => {
            "balanced"
        }
    }
}

/// Returns a concise English anticipatory prefetch summary line for `query`,
/// or `None` when the prospective engine yields an empty brief.
///
/// Strictly fail-closed on `allowed_scopes` and read-only (zero disk writes):
/// repository code-impact blast radius is enabled only for unscoped callers.
pub fn prospective_prefetch_summary_line(
    paths: &StorePaths,
    query: &str,
    active_file: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Option<String>> {
    let req = crate::rag::prospective_types::ProspectiveContextRequest {
        query: query.to_string(),
        active_file: active_file.map(str::to_string),
        top_k: 4,
        include_code_impact: allowed_scopes.is_none(),
        include_workflows: true,
        ..Default::default()
    };
    let resp = crate::rag::prospective::predict_next_context_scoped(paths, &req, allowed_scopes)?;
    let cleaned = crate::redact::redact_secrets(&sanitize_inline(&resp.anticipatory_brief_en)).0;
    if cleaned.is_empty() {
        Ok(None)
    } else {
        Ok(Some(cleaned))
    }
}

/// Returns normalized weights summing to `1.0` across all six context strata
/// for the requested profile (`"balanced"`, `"coding"`, `"research"`, `"compact"`;
/// unknown values fall back to `"balanced"`) and `token_budget`.
///
/// For tight windows (`token_budget <= 4096`), macro summaries (`"raptor_summaries"`)
/// are trimmed slightly to boost `"standing_rules"` and `"evidence_chunks"`.
pub fn recommended_strata_weights(profile: &str, token_budget: usize) -> Vec<(&'static str, f64)> {
    let normalized = normalize_profile(Some(profile));
    let (mut rules, blackboard, decisions, mut raptor, mut evidence, code_impact) = match normalized
    {
        "coding" => (0.09, 0.07, 0.19, 0.07, 0.38, 0.20),
        "research" => (0.08, 0.05, 0.14, 0.26, 0.42, 0.05),
        "compact" => (0.18, 0.08, 0.12, 0.08, 0.46, 0.08),
        _ => (0.12, 0.10, 0.15, 0.18, 0.35, 0.10),
    };

    if token_budget <= TIGHT_BUDGET_THRESHOLD {
        let trim = (raptor - 0.03_f64).clamp(0.0_f64, 0.06_f64);
        raptor -= trim;
        rules += trim * 0.40;
        evidence += trim * 0.60;
    }

    let raw = [
        (STRATUM_STANDING_RULES, rules),
        (STRATUM_BLACKBOARD, blackboard),
        (STRATUM_CAUSAL_DECISIONS, decisions),
        (STRATUM_RAPTOR_SUMMARIES, raptor),
        (STRATUM_EVIDENCE_CHUNKS, evidence),
        (STRATUM_CODE_IMPACT, code_impact),
    ];

    let total: f64 = raw.iter().map(|(_, weight)| *weight).sum();
    if total > 0.0 && total.is_finite() {
        raw.into_iter().map(|(name, w)| (name, w / total)).collect()
    } else {
        vec![
            (STRATUM_STANDING_RULES, 0.12),
            (STRATUM_BLACKBOARD, 0.10),
            (STRATUM_CAUSAL_DECISIONS, 0.15),
            (STRATUM_RAPTOR_SUMMARIES, 0.18),
            (STRATUM_EVIDENCE_CHUNKS, 0.35),
            (STRATUM_CODE_IMPACT, 0.10),
        ]
    }
}

/// Packs multi-stratum Second Brain context into a strictly bounded prompt
/// within `req.token_budget` (clamped to `256..=262_144`), enforcing fail-closed
/// scope isolation, rolling all unused stratum tokens into `evidence_chunks`,
/// redacting secrets, and returning full per-stratum token telemetry.
pub fn pack_adaptive_budget_scoped(
    paths: &StorePaths,
    req: BudgetPackRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<BudgetPackedResult> {
    if req.query.contains('\0') {
        bail!("query must not contain NUL bytes");
    }
    let clean_query = req.query.trim();
    if clean_query.is_empty() {
        bail!("query must not be empty");
    }

    // Fail-closed namespace / guest-token scope resolution.
    let effective_scopes = narrow_scopes(req.namespace.as_deref(), allowed_scopes)?;

    if let Some(target) = req.code_target.as_deref() {
        if target.contains('\0') {
            bail!("code_target must not contain NUL bytes");
        }
        if target.chars().any(char::is_control) {
            bail!("code_target must not contain control characters");
        }
        if target.contains("..") {
            bail!("code_target must not contain path traversal");
        }
    }

    let token_budget = req.token_budget.clamp(MIN_BUDGET_TOKENS, MAX_BUDGET_TOKENS);
    let profile = normalize_profile(req.profile.as_deref());
    let weights = recommended_strata_weights(profile, token_budget);
    let base_allocs = compute_base_allocations(&weights, token_budget);

    let rules_alloc = base_allocs[STRATUM_STANDING_RULES];
    let blackboard_alloc = base_allocs[STRATUM_BLACKBOARD];
    let decisions_alloc = base_allocs[STRATUM_CAUSAL_DECISIONS];
    let raptor_alloc = base_allocs[STRATUM_RAPTOR_SUMMARIES];
    let code_impact_alloc = base_allocs[STRATUM_CODE_IMPACT];

    let rules_items = collect_standing_rules(paths, effective_scopes.as_deref())?;
    let blackboard_items =
        collect_blackboard_entries(paths, req.namespace.as_deref(), allowed_scopes)?;
    let decision_items =
        collect_causal_decisions(paths, clean_query, req.namespace.as_deref(), allowed_scopes)?;
    let raptor_items =
        collect_raptor_summaries(paths, clean_query, req.namespace.as_deref(), allowed_scopes)?;
    let code_impact_items =
        collect_code_impact(paths, req.code_target.as_deref(), allowed_scopes)?;

    let mut packer = PromptPacker::new(token_budget);

    let rules_stats = packer.pack_stratum("## Standing Rules", rules_items, rules_alloc);
    let blackboard_stats =
        packer.pack_stratum("## Active Blackboard", blackboard_items, blackboard_alloc);
    let decisions_stats =
        packer.pack_stratum("## Causal Decisions", decision_items, decisions_alloc);
    let raptor_stats = packer.pack_stratum("## Macro Summaries (RAPTOR)", raptor_items, raptor_alloc);
    let code_impact_stats = packer.pack_stratum(
        "## Code Impact & Blast Radius",
        code_impact_items,
        code_impact_alloc,
    );

    // Transfer 100% of unused tokens from the first five strata into evidence_chunks
    // so zero prompt capacity is wasted.
    let evidence_alloc = token_budget.saturating_sub(packer.current_tokens());
    let evidence_items = collect_evidence_chunks(
        paths,
        clean_query,
        req.namespace.as_deref(),
        allowed_scopes,
        evidence_alloc,
    )?;
    let evidence_stats =
        packer.pack_stratum("## Retrieved Evidence", evidence_items, evidence_alloc);

    let dead_end_warnings = find_falsified_dead_ends_scoped(
        paths,
        clean_query,
        req.namespace.as_deref(),
        4,
        allowed_scopes,
    )
    .unwrap_or_default();

    if !dead_end_warnings.is_empty() {
        let dead_end_items: Vec<PackItem> = dead_end_warnings
            .iter()
            .map(|w| PackItem {
                citation_key: format!("falsified_idea:{}", w.memory_id),
                citation_label: format!(
                    "falsified_idea:{} — {} ({})",
                    w.memory_id, w.title, w.namespace
                ),
                body: w.warning_en.clone(),
            })
            .collect();
        let remaining_for_warnings = token_budget.saturating_sub(packer.current_tokens());
        if remaining_for_warnings > 0 {
            let _ = packer.pack_stratum(
                "## Dead-End Prevention Warnings",
                dead_end_items,
                remaining_for_warnings,
            );
        }
    }

    // Final secret redaction pass + hard token-cap enforcement.
    let (mut packed_prompt, _) = redact_secrets(&packer.prompt);
    let mut total_tokens_used = estimate_bilingual_tokens(&packed_prompt);
    if total_tokens_used > token_budget {
        packed_prompt = truncate_to_token_budget(&packed_prompt, token_budget);
        total_tokens_used = estimate_bilingual_tokens(&packed_prompt);
    }

    let budget_utilization = compute_utilization(total_tokens_used, token_budget);

    let strata = vec![
        build_stratum_allocation(STRATUM_STANDING_RULES, rules_alloc, &rules_stats),
        build_stratum_allocation(STRATUM_BLACKBOARD, blackboard_alloc, &blackboard_stats),
        build_stratum_allocation(STRATUM_CAUSAL_DECISIONS, decisions_alloc, &decisions_stats),
        build_stratum_allocation(STRATUM_RAPTOR_SUMMARIES, raptor_alloc, &raptor_stats),
        build_stratum_allocation(STRATUM_EVIDENCE_CHUNKS, evidence_alloc, &evidence_stats),
        build_stratum_allocation(STRATUM_CODE_IMPACT, code_impact_alloc, &code_impact_stats),
    ];

    let scope_fp = build_scope_fingerprint(effective_scopes.as_deref());
    let s0_items = collect_stratum0_items(paths, effective_scopes.as_deref()).unwrap_or_default();
    let s0_preview = pack_stratified_context(
        &s0_items,
        &[],
        &[],
        None,
        &StratifiedPackConfig {
            total_budget_tokens: token_budget,
            scope_fingerprint: scope_fp.clone(),
            ..StratifiedPackConfig::default()
        },
    );
    let kv_s0_tokens = rules_stats.used_tokens;
    let kv_s1_tokens = blackboard_stats.used_tokens;
    let kv_s2_tokens = total_tokens_used.saturating_sub(kv_s0_tokens.saturating_add(kv_s1_tokens));
    let cacheable_ratio = if total_tokens_used == 0 {
        0.0
    } else {
        (((kv_s0_tokens + kv_s1_tokens) as f64 / total_tokens_used as f64).clamp(0.0, 1.0)
            * 10_000.0)
            .round()
            / 10_000.0
    };
    let kv_cache = Some(KvCacheTelemetry {
        prefix_hash: s0_preview.telemetry.prefix_hash.clone(),
        cache_prefix_hash: sha256_hex(&format!(
            "{}|{}",
            s0_preview.telemetry.prefix_hash, kv_s1_tokens
        )),
        session_id: None,
        session_epoch: 1,
        stratum0_tokens: kv_s0_tokens,
        stratum1_tokens: kv_s1_tokens,
        stratum2_tokens: kv_s2_tokens,
        total_tokens: total_tokens_used,
        shared_prefix_bytes: s0_preview.stratum0_text.len(),
        cacheable_prefix_ratio: cacheable_ratio,
        estimated_kv_cache_hit_ratio: cacheable_ratio,
        cache_break_reason: None,
        prompt_cache_key: s0_preview.telemetry.prompt_cache_key,
    });

    Ok(BudgetPackedResult {
        query: crate::redact::redact_secrets(&sanitize_inline(clean_query)).0,
        profile: profile.to_string(),
        token_budget,
        total_tokens_used,
        budget_utilization,
        strata,
        packed_prompt,
        citations: packer.citations,
        kv_cache,
        dead_end_warnings,
    })
}

fn kv_session_store() -> &'static Mutex<HashMap<String, WorkingMemorySession>> {
    static STORE: OnceLock<Mutex<HashMap<String, WorkingMemorySession>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn kv_session_hit_ratios() -> &'static Mutex<HashMap<String, f64>> {
    static RATIOS: OnceLock<Mutex<HashMap<String, f64>>> = OnceLock::new();
    RATIOS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Live read-only summary of in-RAM stratified KV-cache sessions for telemetry endpoints.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KvCacheSessionTelemetrySnapshot {
    pub active_sessions: usize,
    pub avg_hit_ratio: f64,
    pub total_prefix_tokens: usize,
}

fn session_fingerprint_allowed(scope_fp: &str, allowed_scopes: Option<&[String]>) -> bool {
    let Some(allowed) = allowed_scopes else {
        return true;
    };
    let allowed_set: HashSet<String> = allowed
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if allowed_set.is_empty() {
        return false;
    }
    let fp = scope_fp.trim().to_ascii_lowercase();
    if fp.is_empty() || fp == "all" || fp == "empty" {
        return false;
    }
    fp.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .all(|s| allowed_set.contains(s))
}

/// Returns a read-only, strictly scope-filtered snapshot of live stratified KV-cache sessions
/// for `paths` (zero disk writes, zero cross-scope leakage).
pub fn stratified_session_telemetry_snapshot(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
) -> KvCacheSessionTelemetrySnapshot {
    let root_prefix = format!("{}|", paths.root.display());
    let sessions_guard = kv_session_store()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let ratios_guard = kv_session_hit_ratios()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let mut active_sessions = 0usize;
    let mut total_prefix_tokens = 0usize;
    let mut ratio_sum = 0.0f64;

    for (key, session) in sessions_guard.iter() {
        if !key.starts_with(&root_prefix) {
            continue;
        }
        if !session_fingerprint_allowed(&session.scope_fingerprint, allowed_scopes) {
            continue;
        }
        active_sessions += 1;
        total_prefix_tokens = total_prefix_tokens.saturating_add(session.last_cacheable_tokens);
        let hit_ratio = ratios_guard.get(key).copied().unwrap_or_else(|| {
            if session.turn_count >= 2 && session.last_cacheable_tokens > 0 {
                ((session.turn_count - 1) as f64 / session.turn_count as f64).clamp(0.0, 1.0)
            } else {
                0.0
            }
        });
        ratio_sum += hit_ratio.clamp(0.0, 1.0);
    }

    let avg_hit_ratio = if active_sessions == 0 {
        0.0
    } else {
        ((ratio_sum / active_sessions as f64).clamp(0.0, 1.0) * 10_000.0).round() / 10_000.0
    };

    KvCacheSessionTelemetrySnapshot {
        active_sessions,
        avg_hit_ratio,
        total_prefix_tokens,
    }
}

/// Clears any in-memory KV-cache session state associated with `paths` (primarily for tests/reset).
pub fn clear_stratified_session_cache(paths: &StorePaths, session_id: Option<&str>) {
    let root_prefix = format!("{}|", paths.root.display());
    if let Ok(mut map) = kv_session_store().lock() {
        match session_id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(sid) => {
                let suffix = format!("|{sid}");
                map.retain(|k, _| !(k.starts_with(&root_prefix) && k.ends_with(&suffix)));
            }
            None => {
                map.retain(|k, _| !k.starts_with(&root_prefix));
            }
        }
    }
    if let Ok(mut ratios) = kv_session_hit_ratios().lock() {
        match session_id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(sid) => {
                let suffix = format!("|{sid}");
                ratios.retain(|k, _| !(k.starts_with(&root_prefix) && k.ends_with(&suffix)));
            }
            None => {
                ratios.retain(|k, _| !k.starts_with(&root_prefix));
            }
        }
    }
}

/// Evicts forgotten, quarantined, or mutated memory IDs from all in-RAM Stratum 1
/// `WorkingMemorySession` caches for `paths`, bumping `epoch` on any affected session so
/// deleted secrets can NEVER ghost-leak across turns in the same process.
pub fn evict_memory_ids_from_stratified_sessions(paths: &StorePaths, memory_ids: &[String]) {
    let targets: HashSet<String> = memory_ids
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if targets.is_empty() {
        return;
    }
    let Ok(mut map) = kv_session_store().lock() else {
        return;
    };
    let mut evicted_keys: Vec<String> = Vec::new();
    let root_prefix = format!("{}|", paths.root.display());
    for (key, session) in map.iter_mut() {
        if !key.starts_with(&root_prefix) {
            continue;
        }
        let before = session.entries.len();
        session.entries.retain(|entry| {
            let eid = entry.id.trim();
            let stripped = eid
                .strip_prefix("timeline:")
                .or_else(|| eid.strip_prefix("memory:"))
                .or_else(|| eid.strip_prefix("expanded:"))
                .unwrap_or(eid);
            if targets.contains(eid) || targets.contains(stripped) {
                return false;
            }
            !targets
                .iter()
                .any(|t| entry.body.contains(t.as_str()) || entry.rendered_line.contains(t.as_str()))
        });
        let prefix_hit = targets
            .iter()
            .any(|t| session.last_cacheable_prefix.contains(t.as_str()));
        if session.entries.len() != before || prefix_hit {
            session.epoch = session.epoch.saturating_add(1);
            session.last_stratum0_hash.clear();
            session.last_cacheable_prefix.clear();
            session.last_cacheable_tokens = 0;
            evicted_keys.push(key.clone());
        }
    }
    if !evicted_keys.is_empty() {
        if let Ok(mut ratios) = kv_session_hit_ratios().lock() {
            for k in evicted_keys {
                ratios.insert(k, 0.0);
            }
        }
    }
}

fn build_scope_fingerprint(effective_scopes: Option<&[String]>) -> String {
    match effective_scopes {
        None => "all".to_string(),
        Some(scopes) => {
            let mut normalized: Vec<String> = scopes
                .iter()
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect();
            normalized.sort();
            normalized.dedup();
            if normalized.is_empty() {
                "empty".to_string()
            } else {
                normalized.join(",")
            }
        }
    }
}

/// Collects deterministic Stratum 0 (Frozen System Prefix) items:
/// standing rules, pinned memories, and Lv.2+/Lv.3+ verified active skills.
/// Strictly zero volatile fields (no timestamps, float scores, or access counts).
pub fn collect_stratum0_items(
    paths: &StorePaths,
    effective_scopes: Option<&[String]>,
) -> Result<Vec<Stratum0Item>> {
    let active = list_active_memories_scoped(paths, effective_scopes)?;
    let mut out: Vec<Stratum0Item> = Vec::new();

    for item in active {
        let is_rule = has_standing_rule_tag(&item.tags);
        if !is_rule && !item.pinned {
            continue;
        }
        let body = sanitize_inline(&item.content);
        if body.is_empty() {
            continue;
        }
        let title = {
            let clean = sanitize_inline(&item.title);
            if clean.is_empty() {
                item.id.clone()
            } else {
                clean
            }
        };
        let kind = if is_rule {
            "standing_rule".to_string()
        } else {
            "pinned_memory".to_string()
        };
        out.push(Stratum0Item {
            kind,
            id: item.id,
            title,
            namespace: item.namespace,
            body,
        });
    }

    if let Ok(skills) = load_mined_skills(paths, effective_scopes) {
        for skill in skills {
            if skill.status != SkillStatus::Active
                || !matches!(skill.level, SkillLevel::Lv2Trusted | SkillLevel::Lv3Verified)
            {
                continue;
            }
            let mut body_parts = Vec::new();
            if !skill.steps.is_empty() {
                let steps: Vec<String> = skill
                    .steps
                    .iter()
                    .take(6)
                    .map(|s| sanitize_inline(s))
                    .filter(|s| !s.is_empty())
                    .collect();
                if !steps.is_empty() {
                    body_parts.push(format!("Steps: {}", steps.join("; ")));
                }
            }
            if !skill.pitfalls.is_empty() {
                let pitfalls: Vec<String> = skill
                    .pitfalls
                    .iter()
                    .take(4)
                    .map(|p| sanitize_inline(p))
                    .filter(|p| !p.is_empty())
                    .collect();
                if !pitfalls.is_empty() {
                    body_parts.push(format!("Pitfalls: {}", pitfalls.join("; ")));
                }
            }
            let body = body_parts.join(" | ");
            if body.is_empty() {
                continue;
            }
            let title = {
                let clean = sanitize_inline(&skill.title);
                if clean.is_empty() {
                    skill.id.clone()
                } else {
                    clean
                }
            };
            out.push(Stratum0Item {
                kind: "verified_skill".to_string(),
                id: skill.id,
                title,
                namespace: skill.scope,
                body,
            });
        }
    }

    Ok(out)
}

fn collect_working_memory_candidates(
    paths: &StorePaths,
    query: &str,
    namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<WorkingMemoryEntry>> {
    let mut entries: Vec<WorkingMemoryEntry> = Vec::new();

    // Blackboard entries ordered chronologically oldest-first so arrival order is strictly append-only.
    let mut bb = list_blackboard_scoped(paths, namespace, false, MAX_BLACKBOARD_ITEMS, allowed_scopes)?;
    bb.sort_by(|a, b| a.created_at.cmp(&b.created_at).then_with(|| a.id.cmp(&b.id)));
    for entry in bb {
        let body = sanitize_inline(&entry.content);
        let title = sanitize_inline(&entry.title);
        if body.is_empty() && title.is_empty() {
            continue;
        }
        entries.push(WorkingMemoryEntry {
            id: format!("bb:{}", entry.id),
            kind: entry.kind.as_str().to_string(),
            title: if title.is_empty() {
                entry.id.clone()
            } else {
                title
            },
            namespace: entry.scope,
            body: if body.is_empty() {
                entry.title.clone()
            } else {
                body
            },
            rendered_line: String::new(),
            token_estimate: 0,
        });
    }

    // Active causal decisions relevant to the query admitted in stable ID order.
    if let Ok(explanation) = explain_why_scoped(paths, query, namespace, allowed_scopes) {
        for decision in explanation.matched_decisions.into_iter().take(4) {
            if decision.status.eq_ignore_ascii_case("falsified") {
                continue;
            }
            let summary = sanitize_inline(&decision.summary);
            if summary.is_empty() {
                continue;
            }
            entries.push(WorkingMemoryEntry {
                id: format!("dec:{}", decision.id),
                kind: "decision".to_string(),
                title: sanitize_inline(&decision.title),
                namespace: decision.scope,
                body: summary,
                rendered_line: String::new(),
                token_estimate: 0,
            });
        }
    }

    Ok(entries)
}

/// Packs Second Brain context into 3 deterministic KV-cache-aligned strata
/// (Stratum 0 Frozen Prefix + Stratum 1 Warm Append-Only Working Memory + Stratum 2 Hot Turn Delta)
/// using an explicit caller-owned [`WorkingMemorySession`] (zero disk writes).
pub fn pack_stratified_budget_with_session_scoped(
    paths: &StorePaths,
    req: StratifiedBudgetRequest,
    session: Option<&mut WorkingMemorySession>,
    allowed_scopes: Option<&[String]>,
) -> Result<StratifiedBudgetResult> {
    if req.query.contains('\0') {
        bail!("query must not contain NUL bytes");
    }
    let clean_query = req.query.trim();
    if clean_query.is_empty() {
        bail!("query must not be empty");
    }

    let effective_scopes = narrow_scopes(req.namespace.as_deref(), allowed_scopes)?;
    if let Some(target) = req.code_target.as_deref() {
        if target.contains('\0') || target.chars().any(char::is_control) || target.contains("..") {
            bail!("code_target contains forbidden characters or path traversal");
        }
    }

    let token_budget = req.token_budget.clamp(MIN_BUDGET_TOKENS, MAX_BUDGET_TOKENS);
    let profile = normalize_profile(req.profile.as_deref());
    let scope_fp = build_scope_fingerprint(effective_scopes.as_deref());

    let stratum0_items = collect_stratum0_items(paths, effective_scopes.as_deref())?;
    let mut working_candidates = collect_working_memory_candidates(
        paths,
        clean_query,
        req.namespace.as_deref(),
        allowed_scopes,
    )?;

    // FlexA-Mem-style Two-Level Timeline-of-Notes + In-Place Raw Expansion (fail-closed scoped, 0 disk writes).
    let (timeline_index, timeline_working_entries, expanded_hot_items, expanded_note_ids) =
        if req.include_timeline || !req.expand_ids.is_empty() {
            collect_timeline_and_expanded_notes_scoped(
                paths,
                effective_scopes.as_deref(),
                &req.expand_ids,
                req.include_timeline,
                40,
            )?
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
    if req.include_timeline {
        working_candidates.extend(timeline_working_entries);
    }

    let dead_end_warnings = find_falsified_dead_ends_scoped(
        paths,
        clean_query,
        req.namespace.as_deref(),
        4,
        allowed_scopes,
    )
    .unwrap_or_default();

    let stale_derived_warnings = detect_stale_derived_memories_scoped(
        paths,
        req.namespace.as_deref(),
        allowed_scopes,
    )
    .unwrap_or_default();

    // Build Stratum 2 (Hot Turn Delta): Dead-End warnings -> explicitly expanded raw notes -> query-specific RAG hits -> prospective -> code impact.
    let mut hot_items: Vec<HotDeltaItem> = Vec::new();
    for w in &dead_end_warnings {
        hot_items.push(HotDeltaItem {
            id: format!("dead_end:{}", w.memory_id),
            category: "dead_end_warning".to_string(),
            title: w.title.clone(),
            source: w.namespace.clone(),
            body: w.warning_en.clone(),
            score: w.relevance_score,
        });
    }
    for w in stale_derived_warnings.iter().take(2) {
        hot_items.push(HotDeltaItem {
            id: format!("stale_derived:{}", w.memory_id),
            category: "stale_derived_warning".to_string(),
            title: w.title.clone(),
            source: w.namespace.clone(),
            body: w.warning_en.clone(),
            score: 0.96,
        });
    }
    hot_items.extend(expanded_hot_items);

    let stratum0_ids: HashSet<&str> = stratum0_items.iter().map(|i| i.id.as_str()).collect();
    let hot_evidence_budget = (token_budget / 3).max(256);
    let (ev_items, calibration) = collect_evidence_chunks_with_calibration(
        paths,
        clean_query,
        req.namespace.as_deref(),
        allowed_scopes,
        hot_evidence_budget,
    )
    .unwrap_or_else(|_| {
        (
            Vec::new(),
            crate::rag::retriever::calibrate_retrieval_evidence(clean_query, &[]),
        )
    });

    for ev in ev_items {
        if stratum0_ids
            .iter()
            .any(|id| !id.is_empty() && ev.citation_key.contains(id))
        {
            continue;
        }
        hot_items.push(HotDeltaItem {
            id: ev.citation_key,
            category: "evidence".to_string(),
            title: ev.citation_label,
            source: req.namespace.clone().unwrap_or_else(|| "brain".to_string()),
            body: ev.body,
            score: 1.0,
        });
    }

    if calibration.abstention_recommended
        && dead_end_warnings.is_empty()
        && expanded_note_ids.is_empty()
    {
        let reason = calibration.abstention_reason.clone().unwrap_or_else(|| {
            "Insufficient grounded evidence in allowed scopes — do not guess unverified facts."
                .to_string()
        });
        hot_items.insert(
            0,
            HotDeltaItem {
                id: format!("abstain:{}", &sha256_hex(clean_query)[..12]),
                category: "abstention_guard".to_string(),
                title: "Abstention Guard".to_string(),
                source: "calibration".to_string(),
                body: format!("[ABSTAIN_GUARD] {reason}"),
                score: 1.0,
            },
        );
    }

    if req.include_prospective {
        if let Ok(Some(brief)) = prospective_prefetch_summary_line(
            paths,
            clean_query,
            req.code_target.as_deref(),
            effective_scopes.as_deref(),
        ) {
            hot_items.push(HotDeltaItem {
                id: format!("prospective:{}", &sha256_hex(&brief)[..12]),
                category: "prospective".to_string(),
                title: "Next-Hop Prefetch".to_string(),
                source: "prospective".to_string(),
                body: brief,
                score: 0.9,
            });
        }
    }

    if let Ok(code_items) = collect_code_impact(paths, req.code_target.as_deref(), allowed_scopes) {
        for ci in code_items {
            hot_items.push(HotDeltaItem {
                id: ci.citation_key,
                category: "code_impact".to_string(),
                title: ci.citation_label,
                source: "code_impact".to_string(),
                body: ci.body,
                score: 0.95,
            });
        }
    }

    let pack_cfg = StratifiedPackConfig {
        total_budget_tokens: token_budget,
        scope_fingerprint: scope_fp,
        ..StratifiedPackConfig::default()
    };

    let packed = pack_stratified_context(
        &stratum0_items,
        &working_candidates,
        &hot_items,
        session,
        &pack_cfg,
    );

    Ok(StratifiedBudgetResult {
        query: crate::redact::redact_secrets(&sanitize_inline(clean_query)).0,
        profile: profile.to_string(),
        token_budget,
        packed,
        dead_end_warnings,
        timeline_index,
        expanded_note_ids,
        calibration: Some(calibration),
        stale_derived_warnings,
    })
}

/// FlexA-Mem-style compact Timeline-of-Notes builder + fail-closed In-Place Raw Expansion.
///
/// Always strictly scoped to `effective_scopes`, secret-redacted, and performs ZERO disk writes.
#[allow(clippy::type_complexity)]
fn collect_timeline_and_expanded_notes_scoped(
    paths: &StorePaths,
    effective_scopes: Option<&[String]>,
    expand_ids: &[String],
    include_timeline: bool,
    max_timeline_entries: usize,
) -> Result<(
    Vec<TimelineNoteEntry>,
    Vec<WorkingMemoryEntry>,
    Vec<HotDeltaItem>,
    Vec<String>,
)> {
    let mut active = list_active_memories_scoped(paths, effective_scopes)?;
    // Sort strictly chronologically oldest-first so timeline append order is KV-cache-stable.
    active.sort_by(|a, b| a.created_at.cmp(&b.created_at).then_with(|| a.id.cmp(&b.id)));

    let expand_set: HashSet<String> = expand_ids
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let mut timeline_entries: Vec<TimelineNoteEntry> = Vec::new();
    let mut working_entries: Vec<WorkingMemoryEntry> = Vec::new();
    let mut expanded_hot: Vec<HotDeltaItem> = Vec::new();
    let mut expanded_ids: Vec<String> = Vec::new();

    for item in active {
        let is_expanded = expand_set.contains(&item.id);
        let safe_title = {
            let clean = redact_secrets(&sanitize_inline(&item.title)).0;
            if clean.is_empty() {
                item.id.clone()
            } else {
                clean
            }
        };
        let safe_content = redact_secrets(&sanitize_multiline(&item.content)).0;
        let raw_tokens = estimate_bilingual_tokens(&safe_content);
        let date = item
            .created_at
            .get(..10)
            .filter(|d| d.len() == 10 && d.as_bytes()[4] == b'-')
            .unwrap_or("unknown")
            .to_string();

        if include_timeline && timeline_entries.len() < max_timeline_entries {
            let tag_str = if item.tags.is_empty() {
                String::new()
            } else {
                format!(" [{}]", item.tags.iter().take(3).cloned().collect::<Vec<_>>().join(","))
            };
            working_entries.push(WorkingMemoryEntry {
                id: format!("timeline:{}", item.id),
                kind: "timeline_note".to_string(),
                title: format!("{} · {}", date, safe_title),
                namespace: item.namespace.clone(),
                body: format!(
                    "id={} | kind={} | raw={}t{} (call expand_ids=[\"{}\"] for verbatim raw text)",
                    item.id,
                    item.kind.as_str(),
                    raw_tokens,
                    tag_str,
                    item.id
                ),
                rendered_line: String::new(),
                token_estimate: 0,
            });
            timeline_entries.push(TimelineNoteEntry {
                id: item.id.clone(),
                date,
                kind: item.kind.as_str().to_string(),
                title: safe_title.clone(),
                namespace: item.namespace.clone(),
                tags: item.tags.clone(),
                raw_tokens,
                expanded: is_expanded,
            });
        }

        if is_expanded && !safe_content.is_empty() {
            expanded_ids.push(item.id.clone());
            expanded_hot.push(HotDeltaItem {
                id: format!("expanded:{}", item.id),
                category: "expanded_raw_note".to_string(),
                title: format!("RAW NOTE: {} ({})", safe_title, item.id),
                source: item.namespace.clone(),
                body: safe_content,
                score: 1.0,
            });
        }
    }

    Ok((timeline_entries, working_entries, expanded_hot, expanded_ids))
}

/// Packs Second Brain context into 3 deterministic KV-cache-aligned strata,
/// automatically managing bounded in-memory multi-turn session state when `req.session_id`
/// is supplied (strictly scoped by `(store_root, scope_fingerprint, session_id)` with
/// ZERO disk writes).
pub fn pack_stratified_budget_scoped(
    paths: &StorePaths,
    req: StratifiedBudgetRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<StratifiedBudgetResult> {
    let clean_sid = req
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let Some(sid) = clean_sid else {
        return pack_stratified_budget_with_session_scoped(paths, req, None, allowed_scopes);
    };
    if sid.contains('\0') || sid.chars().any(char::is_control) || sid.len() > 128 {
        bail!("session_id must be <= 128 non-control characters");
    }

    let effective_scopes = narrow_scopes(req.namespace.as_deref(), allowed_scopes)?;
    let scope_fp = build_scope_fingerprint(effective_scopes.as_deref());
    let cache_key = format!("{}|{}|{sid}", paths.root.display(), scope_fp);

    let mut session = {
        let mut guard = kv_session_store()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .remove(&cache_key)
            .unwrap_or_else(|| WorkingMemorySession::new(sid.clone(), scope_fp.clone()))
    };

    let result = pack_stratified_budget_with_session_scoped(
        paths,
        req,
        Some(&mut session),
        allowed_scopes,
    )?;

    {
        let mut guard = kv_session_store()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut ratios = kv_session_hit_ratios()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.len() >= MAX_CACHED_KV_SESSIONS && !guard.contains_key(&cache_key) {
            if let Some(evict_key) = guard.keys().next().cloned() {
                guard.remove(&evict_key);
                ratios.remove(&evict_key);
            }
        }
        guard.insert(cache_key.clone(), session);
        ratios.insert(
            cache_key,
            result
                .packed
                .telemetry
                .estimated_kv_cache_hit_ratio
                .clamp(0.0, 1.0),
        );
    }

    Ok(result)
}

fn compute_base_allocations(
    weights: &[(&'static str, f64)],
    token_budget: usize,
) -> HashMap<&'static str, usize> {
    let mut allocs: HashMap<&'static str, usize> = HashMap::with_capacity(weights.len());
    let mut assigned = 0usize;
    for &(name, weight) in weights {
        let tokens = ((token_budget as f64) * weight).floor().max(0.0) as usize;
        allocs.insert(name, tokens);
        assigned = assigned.saturating_add(tokens);
    }
    let remainder = token_budget.saturating_sub(assigned);
    if remainder > 0 {
        *allocs.entry(STRATUM_EVIDENCE_CHUNKS).or_insert(0) += remainder;
    }
    allocs
}

fn compute_utilization(used: usize, allocated: usize) -> f64 {
    if allocated == 0 {
        0.0
    } else {
        (used as f64 / allocated as f64).clamp(0.0, 1.0)
    }
}

fn build_stratum_allocation(
    stratum: &str,
    allocated_tokens: usize,
    stats: &StratumPackStats,
) -> StratumAllocation {
    StratumAllocation {
        stratum: stratum.to_string(),
        allocated_tokens,
        used_tokens: stats.used_tokens,
        items_included: stats.items_included,
        utilization: compute_utilization(stats.used_tokens, allocated_tokens),
    }
}

fn collect_standing_rules(
    paths: &StorePaths,
    effective_scopes: Option<&[String]>,
) -> Result<Vec<PackItem>> {
    let active = list_active_memories_scoped(paths, effective_scopes)?;
    let mut rules: Vec<MemoryItem> = active
        .into_iter()
        .filter(|item| item.pinned || has_standing_rule_tag(&item.tags))
        .collect();

    rules.sort_by(|a, b| {
        has_standing_rule_tag(&b.tags)
            .cmp(&has_standing_rule_tag(&a.tags))
            .then_with(|| b.pinned.cmp(&a.pinned))
            .then_with(|| sanitize_importance(b.importance).total_cmp(&sanitize_importance(a.importance)))
            .then_with(|| effective_timestamp(b).cmp(effective_timestamp(a)))
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut out = Vec::with_capacity(rules.len());
    for item in rules {
        let content = sanitize_inline(&item.content);
        if content.is_empty() {
            continue;
        }
        let title = {
            let clean = sanitize_inline(&item.title);
            if clean.is_empty() {
                "Standing Rule".to_string()
            } else {
                clean
            }
        };
        let body = format!(
            "**{title}** ({}, {}): {content}",
            item.namespace,
            item.kind.as_str()
        );
        out.push(PackItem {
            citation_key: format!("standing_rule:{}", item.id),
            citation_label: format!("standing_rule:{} — {title} ({})", item.id, item.namespace),
            body,
        });
    }
    Ok(out)
}

fn collect_blackboard_entries(
    paths: &StorePaths,
    namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<PackItem>> {
    let entries =
        list_blackboard_scoped(paths, namespace, false, MAX_BLACKBOARD_ITEMS, allowed_scopes)?;
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let title = sanitize_inline(&entry.title);
        let content = sanitize_inline(&entry.content);
        if title.is_empty() && content.is_empty() {
            continue;
        }
        let body = format!(
            "[{}] **{title}** (by {}, scope: {}): {content}",
            entry.kind.as_str(),
            sanitize_inline(&entry.agent),
            entry.scope
        );
        out.push(PackItem {
            citation_key: format!("blackboard:{}", entry.id),
            citation_label: format!("blackboard:{} — {title} ({})", entry.id, entry.scope),
            body,
        });
    }
    Ok(out)
}

fn collect_causal_decisions(
    paths: &StorePaths,
    query: &str,
    namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<PackItem>> {
    let explanation = explain_why_scoped(paths, query, namespace, allowed_scopes)?;
    let mut out = Vec::with_capacity(explanation.matched_decisions.len());
    for decision in explanation.matched_decisions {
        let title = sanitize_inline(&decision.title);
        let summary = sanitize_inline(&decision.summary);
        if title.is_empty() && summary.is_empty() {
            continue;
        }
        let mut body = format!(
            "**{title}** [{}, scope: {}]: {summary}",
            decision.status, decision.scope
        );
        if !decision.rationale.is_empty() {
            let rationale_joined: Vec<String> = decision
                .rationale
                .iter()
                .take(2)
                .map(|r| sanitize_inline(r))
                .filter(|r| !r.is_empty())
                .collect();
            if !rationale_joined.is_empty() {
                body.push_str(" | Rationale: ");
                body.push_str(&rationale_joined.join("; "));
            }
        }
        if !decision.rejected_alternatives.is_empty() {
            let rejected_joined: Vec<String> = decision
                .rejected_alternatives
                .iter()
                .take(2)
                .map(|r| sanitize_inline(r))
                .filter(|r| !r.is_empty())
                .collect();
            if !rejected_joined.is_empty() {
                body.push_str(" | Rejected: ");
                body.push_str(&rejected_joined.join("; "));
            }
        }
        out.push(PackItem {
            citation_key: format!("decision:{}", decision.id),
            citation_label: format!("decision:{} — {title} ({})", decision.id, decision.scope),
            body,
        });
    }
    Ok(out)
}

fn collect_raptor_summaries(
    paths: &StorePaths,
    query: &str,
    namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<PackItem>> {
    let Some(tree) = load_raptor_tree(paths).ok().flatten() else {
        return Ok(Vec::new());
    };
    let response = query_raptor_tree_scoped(&tree, query, MAX_RAPTOR_ITEMS, namespace, allowed_scopes)?;
    let mut out = Vec::with_capacity(response.hits.len());
    for hit in response.hits {
        let title = sanitize_inline(&hit.node.title);
        let summary = sanitize_inline(&hit.node.summary);
        if summary.is_empty() {
            continue;
        }
        let level_label = match hit.node.level {
            RaptorLevel::Cluster => "cluster",
            RaptorLevel::Document => "document",
            RaptorLevel::Leaf => "leaf",
        };
        let body = format!(
            "[{level_label}] **{title}** ({}): {summary}",
            hit.node.namespace
        );
        out.push(PackItem {
            citation_key: format!("raptor:{}", hit.node.id),
            citation_label: format!("raptor:{} — {title} ({})", hit.node.id, hit.node.namespace),
            body,
        });
    }
    Ok(out)
}

fn collect_code_impact(
    paths: &StorePaths,
    code_target: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<PackItem>> {
    // Master / unscoped callers only: scoped guests must never observe host repo structure.
    if allowed_scopes.is_some() {
        return Ok(Vec::new());
    }
    let Some(target) = code_target.map(str::trim).filter(|t| !t.is_empty()) else {
        return Ok(Vec::new());
    };
    let Some(index) = load_code_impact(paths).ok().flatten() else {
        return Ok(Vec::new());
    };

    let report = compute_blast_radius(&index, target, CODE_IMPACT_MAX_HOPS);
    if report.resolved_files.is_empty() {
        return Ok(Vec::new());
    }

    let mut parts = vec![format!(
        "Target `{}` (risk: {}): {}",
        sanitize_inline(&report.target),
        report.risk_level,
        sanitize_inline(&report.summary_en)
    )];
    if !report.direct_callers.is_empty() {
        let callers: Vec<&str> = report
            .direct_callers
            .iter()
            .take(12)
            .map(String::as_str)
            .collect();
        parts.push(format!("Direct callers: {}", callers.join(", ")));
    }
    if !report.transitive_impacted_files.is_empty() {
        let impacted: Vec<&str> = report
            .transitive_impacted_files
            .iter()
            .take(16)
            .map(String::as_str)
            .collect();
        parts.push(format!(
            "Transitive impacted ({}): {}",
            report.transitive_impacted_files.len(),
            impacted.join(", ")
        ));
    }
    if !report.impacted_tests.is_empty() {
        let tests: Vec<&str> = report
            .impacted_tests
            .iter()
            .take(8)
            .map(String::as_str)
            .collect();
        parts.push(format!("Tests: {}", tests.join(", ")));
    }
    if !report.impacted_routes.is_empty() {
        let routes: Vec<&str> = report
            .impacted_routes
            .iter()
            .take(8)
            .map(String::as_str)
            .collect();
        parts.push(format!("Routes: {}", routes.join(", ")));
    }
    if !report.impacted_mcp_tools.is_empty() {
        let tools: Vec<&str> = report
            .impacted_mcp_tools
            .iter()
            .take(8)
            .map(String::as_str)
            .collect();
        parts.push(format!("MCP tools: {}", tools.join(", ")));
    }

    let test_selection =
        recommend_tests_for_changed_files(&index, &report.resolved_files, CODE_IMPACT_MAX_HOPS);
    let suggested_commands: Vec<String> = test_selection
        .suggested_commands
        .iter()
        .map(String::as_str)
        .map(sanitize_inline)
        .filter(|cmd| !cmd.is_empty())
        .take(4)
        .collect();
    if !suggested_commands.is_empty() {
        parts.push(format!(
            "Suggested tests: {}",
            suggested_commands.join("; ")
        ));
    }

    let files_label: Vec<&str> = report
        .resolved_files
        .iter()
        .take(4)
        .map(String::as_str)
        .collect();
    Ok(vec![PackItem {
        citation_key: format!("code_impact:{target}"),
        citation_label: format!(
            "code_impact:{target} — {} (risk: {})",
            files_label.join(", "),
            report.risk_level
        ),
        body: parts.join(" | "),
    }])
}

fn collect_evidence_chunks(
    paths: &StorePaths,
    query: &str,
    namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
    evidence_budget: usize,
) -> Result<Vec<PackItem>> {
    Ok(collect_evidence_chunks_with_calibration(
        paths,
        query,
        namespace,
        allowed_scopes,
        evidence_budget,
    )?
    .0)
}

fn collect_evidence_chunks_with_calibration(
    paths: &StorePaths,
    query: &str,
    namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
    evidence_budget: usize,
) -> Result<(Vec<PackItem>, EvidenceCalibration)> {
    if evidence_budget == 0 {
        return Ok((
            Vec::new(),
            crate::rag::retriever::calibrate_retrieval_evidence(query, &[]),
        ));
    }
    let top_k = (evidence_budget / 100).clamp(10, 64);
    let agentic_req = AgenticRagRequest {
        query: query.to_string(),
        top_k,
        max_hops: 2,
        namespace: namespace.map(ToString::to_string),
        max_context_tokens: evidence_budget,
        use_maxsim_rerank: true,
        use_raptor_context: false,
    };

    let response = retrieve_agentic_multihop(paths, &agentic_req, allowed_scopes)?;
    let calibration = crate::rag::retriever::calibrate_retrieval_evidence(query, &response.hits);
    let mut seen_hashes: HashSet<String> = HashSet::new();
    let mut seen_texts: HashSet<String> = HashSet::new();
    let mut out = Vec::with_capacity(response.hits.len());

    for hit in response.hits {
        let text = sanitize_multiline(&hit.chunk.text);
        if text.is_empty() {
            continue;
        }
        let hash_key = hit.chunk.content_hash.trim();
        let norm_text = normalize_whitespace(&text);
        if (!hash_key.is_empty() && seen_hashes.contains(hash_key))
            || seen_texts.contains(&norm_text)
        {
            continue;
        }
        if !hash_key.is_empty() {
            seen_hashes.insert(hash_key.to_string());
        }
        seen_texts.insert(norm_text);

        let title = {
            let clean = sanitize_inline(&hit.chunk.doc_title);
            if clean.is_empty() {
                hit.chunk.doc_id.clone()
            } else {
                clean
            }
        };
        let section = sanitize_inline(&hit.chunk.section);
        let source = sanitize_inline(&hit.chunk.source);
        let meta = if section.is_empty() {
            format!("{} · {source}", hit.chunk.namespace)
        } else {
            format!("{} · {section} · {source}", hit.chunk.namespace)
        };
        let body = format!("**{title}** ({meta}): {text}");
        out.push(PackItem {
            citation_key: format!("chunk:{}", hit.chunk.id),
            citation_label: format!(
                "{title} ({source}, doc:{}, chunk:{})",
                hit.chunk.doc_id, hit.chunk.id
            ),
            body,
        });
    }
    Ok((out, calibration))
}

fn has_standing_rule_tag(tags: &[String]) -> bool {
    tags.iter().any(|tag| {
        let t = tag.trim();
        t.eq_ignore_ascii_case("standing_rule") || t.eq_ignore_ascii_case("standing-rule")
    })
}

fn sanitize_importance(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn effective_timestamp(item: &MemoryItem) -> &str {
    let updated = item.updated_at.trim();
    if !updated.is_empty() {
        updated
    } else {
        item.created_at.trim()
    }
}

#[inline]
fn is_bidi_control(ch: char) -> bool {
    matches!(
        ch,
        '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

fn sanitize_inline(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|ch| {
            if matches!(ch, '\n' | '\r' | '\t') {
                ' '
            } else {
                ch
            }
        })
        .filter(|&ch| {
            ch != '\0'
                && !ch.is_control()
                && !matches!(ch, '\u{2028}' | '\u{2029}')
                && !is_bidi_control(ch)
        })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn sanitize_multiline(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|&ch| {
            matches!(ch, '\n' | '\t')
                || (ch != '\0'
                    && !ch.is_control()
                    && !matches!(ch, '\u{2028}' | '\u{2029}')
                    && !is_bidi_control(ch))
        })
        .collect();
    cleaned.trim().to_string()
}

fn normalize_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[inline]
fn is_thai_combining_mark(c: char) -> bool {
    // Keep SARA AM (U+0E33) and Thai vowel/tone marks attached to their base consonant.
    c == '\u{0E31}'
        || ('\u{0E33}'..='\u{0E3A}').contains(&c)
        || ('\u{0E47}'..='\u{0E4E}').contains(&c)
}

#[inline]
fn is_regional_indicator(c: char) -> bool {
    ('\u{1F1E6}'..='\u{1F1FF}').contains(&c)
}

#[inline]
fn is_grapheme_extender(c: char) -> bool {
    is_thai_combining_mark(c)
        || matches!(
            c,
            '\u{0300}'..='\u{036F}'
                | '\u{200D}'
                | '\u{20E3}'
                | '\u{FE0E}'
                | '\u{FE0F}'
                | '\u{1F3FB}'..='\u{1F3FF}'
                | '\u{E0020}'..='\u{E007F}'
        )
}

fn grapheme_boundaries(s: &str) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut prev_was_zwj = false;
    let mut odd_ri = false;

    for (byte_idx, ch) in s.char_indices() {
        let attached = prev_was_zwj
            || is_grapheme_extender(ch)
            || (odd_ri && is_regional_indicator(ch));
        match (attached, ends.last_mut()) {
            (true, Some(last)) => *last = byte_idx + ch.len_utf8(),
            _ => ends.push(byte_idx + ch.len_utf8()),
        }
        prev_was_zwj = ch == '\u{200D}';
        odd_ri = is_regional_indicator(ch) && !odd_ri;
    }

    ends
}

fn truncate_to_token_budget(text: &str, max_tokens: usize) -> String {
    if max_tokens == 0 || text.trim().is_empty() {
        return String::new();
    }
    if estimate_bilingual_tokens(text) <= max_tokens {
        return text.to_string();
    }

    let boundaries = grapheme_boundaries(text);
    if boundaries.is_empty() {
        return String::new();
    }

    // Reuse a single scratch buffer across O(log N) binary-search probes
    // instead of reallocating per iteration on oversized inputs.
    let mut candidate = String::new();
    let mut lo = 1usize;
    let mut hi = boundaries.len();
    let mut best = 0usize;

    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let prefix = text[..boundaries[mid - 1]].trim_end();
        candidate.clear();
        candidate.push_str(prefix);
        candidate.push_str("...");
        if estimate_bilingual_tokens(&candidate) <= max_tokens {
            if !prefix.is_empty() {
                best = mid;
            }
            lo = mid + 1;
        } else if mid == 1 {
            break;
        } else {
            hi = mid - 1;
        }
    }

    if best > 0 {
        return format!("{}...", text[..boundaries[best - 1]].trim_end());
    }

    // Fallback without ellipsis when max_tokens is tiny.
    let mut best_plain = 0usize;
    lo = 1;
    hi = boundaries.len();
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let prefix = text[..boundaries[mid - 1]].trim_end();
        if estimate_bilingual_tokens(prefix) <= max_tokens {
            if !prefix.is_empty() {
                best_plain = mid;
            }
            lo = mid + 1;
        } else if mid == 1 {
            break;
        } else {
            hi = mid - 1;
        }
    }

    if best_plain > 0 {
        text[..boundaries[best_plain - 1]].trim_end().to_string()
    } else {
        String::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::blackboard::{post_blackboard, BlackboardKind, BlackboardPostRequest};
    use crate::brain::ingest::{chunks_file, documents_file};
    use crate::brain::memory::remember;
    use crate::brain::types::{BrainChunk, BrainDocKind, BrainDocument, MemoryKind, RememberRequest};
    use crate::config::atomic_write;
    use crate::graphrag::code_impact::{
        save_code_impact, CodeEdge, CodeImpactIndex, CodeLanguage, CodeSymbol,
    };
    use crate::rag::index_brain;
    use crate::rag::raptor::build_and_save_raptor_tree;
    use std::collections::BTreeMap;
    use tempfile::tempdir;

    fn weight_of(weights: &[(&'static str, f64)], name: &str) -> f64 {
        weights
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| *v)
            .expect("stratum weight must exist")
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
            created_at: "2026-12-26T18:00:00Z".to_string(),
            updated_at: "2026-12-26T18:00:00Z".to_string(),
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
            token_estimate: estimate_bilingual_tokens(text).max(1),
            char_start: 0,
            char_end: text.len(),
            tags: vec!["architecture".to_string()],
            created_at: "2026-12-26T18:00:00Z".to_string(),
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

    fn seed_code_impact(paths: &StorePaths) {
        let index = CodeImpactIndex {
            version: 1,
            built_at: "2026-12-26T18:00:00Z".to_string(),
            root_dir: Some("/repo".to_string()),
            files_indexed: vec![
                "src/rag/budget.rs".to_string(),
                "src/mcp_brain.rs".to_string(),
                "src/server/routes_brain.rs".to_string(),
                "tests/budget_test.rs".to_string(),
            ],
            symbols: vec![CodeSymbol {
                id: "sym-1".to_string(),
                name: "pack_adaptive_budget_scoped".to_string(),
                kind: "fn".to_string(),
                file_path: "src/rag/budget.rs".to_string(),
                line: 250,
                language: CodeLanguage::Rust,
                exported: true,
            }],
            edges: vec![
                CodeEdge {
                    from_file: "src/mcp_brain.rs".to_string(),
                    to_file: "src/rag/budget.rs".to_string(),
                    relation: "calls_symbol".to_string(),
                    symbol_or_ref: "pack_adaptive_budget_scoped".to_string(),
                },
                CodeEdge {
                    from_file: "src/server/routes_brain.rs".to_string(),
                    to_file: "src/rag/budget.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "crate::rag::budget".to_string(),
                },
                CodeEdge {
                    from_file: "tests/budget_test.rs".to_string(),
                    to_file: "src/rag/budget.rs".to_string(),
                    relation: "tests".to_string(),
                    symbol_or_ref: "pack_adaptive_budget_scoped".to_string(),
                },
            ],
            routes: vec![(
                "/api/brain/budget".to_string(),
                "src/server/routes_brain.rs".to_string(),
            )],
            mcp_tools: vec![(
                "brain_budget_pack".to_string(),
                "src/mcp_brain.rs".to_string(),
            )],
        };
        save_code_impact(paths, &index).unwrap();
    }

    fn seed_rich_store(paths: &StorePaths) {
        paths.ensure_dirs().unwrap();

        remember(
            paths,
            RememberRequest {
                content: "Always enforce fail-closed guest scope isolation across all RAG endpoints."
                    .to_string(),
                title: Some("Security Scope Policy".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("default".to_string()),
                tags: vec!["standing_rule".to_string(), "security".to_string()],
                pinned: true,
                importance: Some(0.95),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        remember(
            paths,
            RememberRequest {
                content: "We chose SQLite WAL over embedded RocksDB for PanyaForge storage because SQLite WAL avoids C++ build failures and simplifies atomic backups."
                    .to_string(),
                title: Some("ADR-001 SQLite WAL Storage Decision".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("default".to_string()),
                tags: vec!["adr".to_string(), "storage".to_string()],
                importance: Some(0.9),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        post_blackboard(
            paths,
            BlackboardPostRequest {
                scope: Some("default".to_string()),
                agent: Some("claude-code".to_string()),
                kind: Some(BlackboardKind::Warning),
                title: "SQLite WAL lock contention notice".to_string(),
                content: "Keep write transactions brief during bulk indexing to prevent SQLite WAL reader stalls.".to_string(),
                tags: vec!["sqlite".to_string()],
                ttl_minutes: Some(240),
            },
        )
        .unwrap();

        let docs = vec![
            make_doc(
                "doc-sqlite-1",
                "SQLite WAL Storage Architecture",
                "default",
                "SQLite WAL enables concurrent readers and deterministic crash recovery for PanyaForge indexes. Checkpoints run periodically to keep the WAL file bounded.",
            ),
            make_doc(
                "doc-sqlite-2",
                "Hybrid RAG Retrieval Engine",
                "default",
                "The PanyaForge hybrid RAG engine combines BM25F lexical scoring with local 256-d vector similarity and MaxSim late-interaction reranking over SQLite WAL backed snapshots.",
            ),
        ];
        let chunks = vec![
            make_chunk(
                "chk-sqlite-1",
                "doc-sqlite-1",
                "SQLite WAL Storage Architecture",
                "default",
                &docs[0].content,
            ),
            make_chunk(
                "chk-sqlite-2",
                "doc-sqlite-2",
                "Hybrid RAG Retrieval Engine",
                "default",
                &docs[1].content,
            ),
        ];
        write_docs_and_chunks(paths, &docs, &chunks);
        index_brain(paths).unwrap();
        build_and_save_raptor_tree(paths).unwrap();
        seed_code_impact(paths);
    }

    #[test]
    fn test_recommended_strata_weights_all_profiles_and_windows() {
        let profiles = ["balanced", "coding", "research", "compact", "unknown-profile"];
        let windows = [4_096usize, 8_192, 32_768, 128_000];

        for profile in profiles {
            for window in windows {
                let weights = recommended_strata_weights(profile, window);
                assert_eq!(weights.len(), 6);
                let sum: f64 = weights.iter().map(|(_, w)| *w).sum();
                assert!(
                    (sum - 1.0).abs() < 1e-9,
                    "weights for {profile}@{window} must sum to 1.0, got {sum}"
                );
                for (name, w) in &weights {
                    assert!(
                        *w > 0.0 && w.is_finite(),
                        "weight {name} for {profile}@{window} must be positive finite"
                    );
                }
            }
        }

        // Unknown falls back to balanced.
        assert_eq!(
            recommended_strata_weights("nonexistent", 8_192),
            recommended_strata_weights("balanced", 8_192)
        );
        assert_eq!(
            recommended_strata_weights("  CODING  ", 8_192),
            recommended_strata_weights("coding", 8_192)
        );

        // Profile-specific boosts at 8K.
        let balanced_8k = recommended_strata_weights("balanced", 8_192);
        let coding_8k = recommended_strata_weights("coding", 8_192);
        let research_8k = recommended_strata_weights("research", 8_192);
        let compact_8k = recommended_strata_weights("compact", 8_192);

        assert!(weight_of(&coding_8k, STRATUM_CODE_IMPACT) > weight_of(&balanced_8k, STRATUM_CODE_IMPACT));
        assert!(
            weight_of(&coding_8k, STRATUM_CAUSAL_DECISIONS)
                > weight_of(&balanced_8k, STRATUM_CAUSAL_DECISIONS)
        );
        assert!(
            weight_of(&coding_8k, STRATUM_EVIDENCE_CHUNKS)
                > weight_of(&balanced_8k, STRATUM_EVIDENCE_CHUNKS)
        );

        assert!(
            weight_of(&research_8k, STRATUM_RAPTOR_SUMMARIES)
                > weight_of(&balanced_8k, STRATUM_RAPTOR_SUMMARIES)
        );
        assert!(
            weight_of(&research_8k, STRATUM_EVIDENCE_CHUNKS)
                > weight_of(&balanced_8k, STRATUM_EVIDENCE_CHUNKS)
        );

        assert!(
            weight_of(&compact_8k, STRATUM_STANDING_RULES)
                > weight_of(&balanced_8k, STRATUM_STANDING_RULES)
        );

        // Tight budget (<= 4096) boosts standing_rules + evidence_chunks while trimming raptor_summaries.
        for profile in ["balanced", "coding", "research", "compact"] {
            let tight = recommended_strata_weights(profile, 4_096);
            let normal = recommended_strata_weights(profile, 8_192);
            assert!(
                weight_of(&tight, STRATUM_STANDING_RULES)
                    > weight_of(&normal, STRATUM_STANDING_RULES),
                "{profile} tight budget must boost standing_rules"
            );
            assert!(
                weight_of(&tight, STRATUM_EVIDENCE_CHUNKS)
                    > weight_of(&normal, STRATUM_EVIDENCE_CHUNKS),
                "{profile} tight budget must boost evidence_chunks"
            );
            assert!(
                weight_of(&tight, STRATUM_RAPTOR_SUMMARIES)
                    < weight_of(&normal, STRATUM_RAPTOR_SUMMARIES),
                "{profile} tight budget must trim raptor_summaries"
            );
        }
    }

    #[test]
    fn test_budget_pack_request_defaults_and_validation() {
        let def = BudgetPackRequest::default();
        assert_eq!(def.token_budget, 8_192);
        assert!(def.query.is_empty());
        assert!(def.namespace.is_none());
        assert!(def.code_target.is_none());
        assert!(def.profile.is_none());

        let parsed: BudgetPackRequest =
            serde_json::from_str(r#"{"query":"sqlite wal"}"#).unwrap();
        assert_eq!(parsed.token_budget, 8_192);

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Rejects empty, whitespace, and NUL queries.
        for bad in ["", "   \t\n ", "hello\0world"] {
            let err = pack_adaptive_budget_scoped(
                &paths,
                BudgetPackRequest {
                    query: bad.to_string(),
                    ..BudgetPackRequest::default()
                },
                None,
            )
            .unwrap_err();
            assert!(!err.to_string().is_empty());
        }

        // Clamps below 256 and above 262_144.
        let low = pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: "clamp low".to_string(),
                token_budget: 16,
                ..BudgetPackRequest::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(low.token_budget, 256);
        assert_eq!(low.total_tokens_used, 0);
        assert_eq!(low.strata.len(), 6);

        let high = pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: "clamp high".to_string(),
                token_budget: 1_000_000,
                ..BudgetPackRequest::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(high.token_budget, 262_144);
    }

    #[test]
    fn test_pack_all_six_strata_across_windows_and_profiles() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        seed_rich_store(&paths);

        for (profile, window) in [
            ("balanced", 4_096usize),
            ("coding", 8_192),
            ("research", 32_768),
            ("compact", 128_000),
        ] {
            let res = pack_adaptive_budget_scoped(
                &paths,
                BudgetPackRequest {
                    query: "SQLite WAL storage architecture".to_string(),
                    token_budget: window,
                    namespace: Some("default".to_string()),
                    code_target: Some("src/rag/budget.rs".to_string()),
                    profile: Some(profile.to_string()),
                },
                None,
            )
            .unwrap();

            assert_eq!(res.profile, profile);
            assert_eq!(res.token_budget, window);
            assert_eq!(res.strata.len(), 6);
            assert!(res.total_tokens_used > 0);
            assert!(res.total_tokens_used <= res.token_budget);
            assert_eq!(
                res.total_tokens_used,
                estimate_bilingual_tokens(&res.packed_prompt)
            );
            assert!(res.budget_utilization > 0.0 && res.budget_utilization <= 1.0);

            for stratum in &res.strata {
                assert!(
                    stratum.items_included >= 1,
                    "expected stratum {} populated for {profile}@{window}, got 0",
                    stratum.stratum
                );
                assert!(stratum.used_tokens <= stratum.allocated_tokens);
                assert!(stratum.utilization >= 0.0 && stratum.utilization <= 1.0);
            }

            // Citations are non-empty, deduplicated, and use [n] markers.
            assert!(!res.citations.is_empty());
            let unique: HashSet<&String> = res.citations.iter().collect();
            assert_eq!(unique.len(), res.citations.len());
            assert!(res.citations[0].starts_with("[1] "));
            assert!(res.packed_prompt.contains("[1]"));
            assert!(res.packed_prompt.contains("Suggested tests:"));
        }
    }

    #[test]
    fn test_rollover_redistributes_unused_strata_budget_to_evidence_chunks() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Populate ONLY evidence chunks (no standing rules, blackboard, decisions, RAPTOR, or code_impact).
        let mut docs = Vec::new();
        let mut chunks = Vec::new();
        for idx in 0..8 {
            let content = format!(
                "QuantumCache partition {idx} uses lock-free ring buffers and adaptive prefetching. {}",
                "Detailed benchmark telemetry confirms linear throughput scaling across NUMA nodes. "
                    .repeat(12)
            );
            let doc_id = format!("doc-qc-{idx}");
            let title = format!("QuantumCache Spec Part {idx}");
            docs.push(make_doc(&doc_id, &title, "default", &content));
            chunks.push(make_chunk(
                &format!("chk-qc-{idx}"),
                &doc_id,
                &title,
                "default",
                &content,
            ));
        }
        write_docs_and_chunks(&paths, &docs, &chunks);
        index_brain(&paths).unwrap();

        let budget = 2_048;
        let base_evidence_weight =
            weight_of(&recommended_strata_weights("balanced", budget), STRATUM_EVIDENCE_CHUNKS);
        let base_evidence_alloc = ((budget as f64) * base_evidence_weight).floor() as usize;

        let res = pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: "QuantumCache lock-free ring buffers telemetry".to_string(),
                token_budget: budget,
                namespace: Some("default".to_string()),
                code_target: None,
                profile: Some("balanced".to_string()),
            },
            None,
        )
        .unwrap();

        assert!(res.total_tokens_used <= budget);

        let evidence = res
            .strata
            .iter()
            .find(|s| s.stratum == STRATUM_EVIDENCE_CHUNKS)
            .unwrap();
        let non_evidence_used: usize = res
            .strata
            .iter()
            .filter(|s| s.stratum != STRATUM_EVIDENCE_CHUNKS)
            .map(|s| s.used_tokens)
            .sum();
        assert_eq!(
            evidence.allocated_tokens,
            budget.saturating_sub(non_evidence_used),
            "evidence_chunks must inherit 100% of remaining token_budget after prior strata"
        );
        assert!(
            evidence.allocated_tokens > base_evidence_alloc,
            "rollover must grant evidence_chunks ({}) strictly more than its base share ({})",
            evidence.allocated_tokens,
            base_evidence_alloc
        );
        assert!(
            evidence.used_tokens > base_evidence_alloc,
            "rollover must allow evidence_chunks ({}) to exceed its base weight share ({})",
            evidence.used_tokens,
            base_evidence_alloc
        );
        assert!(evidence.items_included >= 4);
    }

    #[test]
    fn test_hard_token_cap_invariant_with_oversized_content_and_secrets() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Store oversized standing rule and oversized chunks including raw secrets.
        let long_rule = format!(
            "Mandatory engineering invariant: {}",
            "Validate every trust boundary before executing downstream queries. ".repeat(60)
        );
        remember(
            &paths,
            RememberRequest {
                content: long_rule,
                title: Some("Oversized Security Rule".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("default".to_string()),
                tags: vec!["standing_rule".to_string()],
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let secret_chunk = format!(
            concat!("Pipeline credential audit uses postgres", "://admin:x@db.internal:5432/prod and sk-", "1234567890abcdefghij123456. {}"),
            "Telemetry traces confirm strict token budget enforcement under heavy load. "
                .repeat(80)
        );
        let docs = vec![make_doc(
            "doc-heavy",
            "Heavy Credential Pipeline",
            "default",
            &secret_chunk,
        )];
        let chunks = vec![make_chunk(
            "chk-heavy",
            "doc-heavy",
            "Heavy Credential Pipeline",
            "default",
            &secret_chunk,
        )];
        write_docs_and_chunks(&paths, &docs, &chunks);
        index_brain(&paths).unwrap();

        for budget in [256usize, 512, 1_024, 4_096] {
            let res = pack_adaptive_budget_scoped(
                &paths,
                BudgetPackRequest {
                    query: "Pipeline credential audit telemetry".to_string(),
                    token_budget: budget,
                    namespace: Some("default".to_string()),
                    code_target: None,
                    profile: Some("compact".to_string()),
                },
                None,
            )
            .unwrap();

            assert!(
                res.total_tokens_used <= budget,
                "hard cap violated at budget={budget}: used={}",
                res.total_tokens_used
            );
            assert_eq!(
                res.total_tokens_used,
                estimate_bilingual_tokens(&res.packed_prompt)
            );
            assert!(!res.packed_prompt.contains(concat!("sk-", "1234567890abcdefghij123456")));
            assert!(!res.packed_prompt.contains("admin:x@db.internal"));
            assert!(res.packed_prompt.contains("[REDACTED]"));
        }
    }

    #[test]
    fn test_thai_bilingual_budgeting_and_combining_mark_safe_truncation() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let thai_rule = "กฎเหล็กด้านความปลอดภัย: ต้องแยกขอบเขตข้อมูลผู้ใช้ภาษาไทยอย่างเคร่งครัด ห้ามรั่วไหลข้ามเนมสเปซ น้ำใสไหลเย็นเห็นตัวปลา";
        remember(
            &paths,
            RememberRequest {
                content: thai_rule.to_string(),
                title: Some("นโยบายความปลอดภัยภาษาไทย".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("default".to_string()),
                tags: vec!["standing_rule".to_string()],
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let thai_body = "ระบบค้นหาความรู้ภาษาไทยของปัญญาฟอร์จรองรับการตัดคำและการคำนวณโทเค็นอย่างแม่นยำ น้ำใสไหลเย็นเห็นตัวปลา กี้ข้าว การ์ตูนและสถาปัตยกรรมฐานข้อมูล ".repeat(25);
        let docs = vec![make_doc(
            "doc-th",
            "คู่มือระบบค้นหาภาษาไทย",
            "default",
            &thai_body,
        )];
        let chunks = vec![make_chunk(
            "chk-th",
            "doc-th",
            "คู่มือระบบค้นหาภาษาไทย",
            "default",
            &thai_body,
        )];
        write_docs_and_chunks(&paths, &docs, &chunks);
        index_brain(&paths).unwrap();

        // Tight 256-token window forces Thai truncation and verifies combining marks stay intact.
        let res = pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: "ระบบค้นหาความรู้ภาษาไทย ปัญญาฟอร์จ".to_string(),
                token_budget: 256,
                namespace: Some("default".to_string()),
                code_target: None,
                profile: Some("balanced".to_string()),
            },
            None,
        )
        .unwrap();

        assert!(res.total_tokens_used > 0);
        assert!(res.total_tokens_used <= 256);
        assert_eq!(
            res.total_tokens_used,
            estimate_bilingual_tokens(&res.packed_prompt)
        );
        assert!(res.packed_prompt.contains("ภาษาไทย"));

        // Verify direct Thai grapheme-safe truncation never splits SARA AM or tone marks.
        let sample = "น้ำใสไหลเย็นเห็นตัวปลา กี้ข้าว การ์ตูนสนุกมาก ".repeat(10);
        for cap in [12usize, 24, 37, 64] {
            let truncated = truncate_to_token_budget(&sample, cap);
            assert!(estimate_bilingual_tokens(&truncated) <= cap);
            let body = truncated.trim_end_matches("...");
            assert!(sample.starts_with(body));
            if let Some(next_ch) = sample[body.len()..].chars().next() {
                assert!(
                    !is_thai_combining_mark(next_ch),
                    "split Thai combining mark {next_ch:?} at cap={cap}"
                );
            }
        }
    }

    #[test]
    fn test_fail_closed_guest_scope_isolation_and_no_code_impact_leak() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Public scope data
        remember(
            &paths,
            RememberRequest {
                content: "Public guideline for NebulaSearch queries.".to_string(),
                title: Some("Public NebulaSearch Rule".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("public".to_string()),
                tags: vec!["standing_rule".to_string()],
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();
        post_blackboard(
            &paths,
            BlackboardPostRequest {
                scope: Some("public".to_string()),
                agent: Some("agent-a".to_string()),
                kind: Some(BlackboardKind::Finding),
                title: "Public NebulaSearch status".to_string(),
                content: "Public NebulaSearch cache warmed.".to_string(),
                ..BlackboardPostRequest::default()
            },
        )
        .unwrap();

        // Secret scope data (must NEVER leak to guest scoped to ["public"])
        remember(
            &paths,
            RememberRequest {
                content: "TOP_SECRET_OMEGA_RULE: NebulaSearch root master override.".to_string(),
                title: Some("Classified Omega Rule".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("secret".to_string()),
                tags: vec!["standing_rule".to_string(), "adr".to_string()],
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();
        post_blackboard(
            &paths,
            BlackboardPostRequest {
                scope: Some("secret".to_string()),
                agent: Some("agent-root".to_string()),
                kind: Some(BlackboardKind::Warning),
                title: "TOP_SECRET_OMEGA_BOARD".to_string(),
                content: "Classified NebulaSearch vault key rotation.".to_string(),
                ..BlackboardPostRequest::default()
            },
        )
        .unwrap();

        let docs = vec![
            make_doc(
                "doc-pub",
                "Public NebulaSearch Overview",
                "public",
                "Public NebulaSearch documentation explains safe query syntax and pagination.",
            ),
            make_doc(
                "doc-sec",
                "TOP_SECRET_OMEGA_DOC",
                "secret",
                "TOP_SECRET_OMEGA_PAYLOAD NebulaSearch internal classified ledger.",
            ),
        ];
        let chunks = vec![
            make_chunk(
                "chk-pub",
                "doc-pub",
                "Public NebulaSearch Overview",
                "public",
                &docs[0].content,
            ),
            make_chunk(
                "chk-sec",
                "doc-sec",
                "TOP_SECRET_OMEGA_DOC",
                "secret",
                &docs[1].content,
            ),
        ];
        write_docs_and_chunks(&paths, &docs, &chunks);
        index_brain(&paths).unwrap();
        build_and_save_raptor_tree(&paths).unwrap();
        seed_code_impact(&paths);

        // 1. Empty guest allowlist fails closed.
        let empty_scopes: Vec<String> = Vec::new();
        assert!(pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: "NebulaSearch".to_string(),
                ..BudgetPackRequest::default()
            },
            Some(&empty_scopes),
        )
        .is_err());

        // 2. Guest explicitly requesting forbidden namespace fails closed.
        let guest_scopes = vec!["public".to_string()];
        assert!(pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: "NebulaSearch".to_string(),
                namespace: Some("secret".to_string()),
                ..BudgetPackRequest::default()
            },
            Some(&guest_scopes),
        )
        .is_err());

        // 3. Guest with namespace=None + code_target=Some sees ONLY public data and ZERO code_impact.
        let guest_res = pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: "NebulaSearch".to_string(),
                token_budget: 8_192,
                namespace: None,
                code_target: Some("src/rag/budget.rs".to_string()),
                profile: Some("coding".to_string()),
            },
            Some(&guest_scopes),
        )
        .unwrap();

        assert!(guest_res.packed_prompt.contains("Public NebulaSearch"));
        assert!(!guest_res.packed_prompt.contains("TOP_SECRET_OMEGA"));
        assert!(!guest_res.packed_prompt.contains("src/rag/budget.rs"));
        assert!(!guest_res.packed_prompt.contains("src/mcp_brain.rs"));
        assert!(!guest_res.packed_prompt.contains("Suggested tests:"));
        for cite in &guest_res.citations {
            assert!(!cite.contains("TOP_SECRET_OMEGA"));
            assert!(!cite.contains("code_impact"));
        }
        let guest_code_impact = guest_res
            .strata
            .iter()
            .find(|s| s.stratum == STRATUM_CODE_IMPACT)
            .unwrap();
        assert_eq!(guest_code_impact.items_included, 0);
        assert_eq!(guest_code_impact.used_tokens, 0);

        // 4. Master (allowed_scopes=None) DOES receive code_impact for the same request.
        let master_res = pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: "NebulaSearch".to_string(),
                token_budget: 8_192,
                namespace: Some("public".to_string()),
                code_target: Some("src/rag/budget.rs".to_string()),
                profile: Some("coding".to_string()),
            },
            None,
        )
        .unwrap();
        let master_code_impact = master_res
            .strata
            .iter()
            .find(|s| s.stratum == STRATUM_CODE_IMPACT)
            .unwrap();
        assert_eq!(master_code_impact.items_included, 1);
        assert!(master_code_impact.used_tokens > 0);
        assert!(master_res.packed_prompt.contains("src/mcp_brain.rs"));
        assert!(master_res.packed_prompt.contains("Suggested tests:"));
    }

    #[test]
    fn test_budget_pack_oversized_100kb_thai_and_128k_window_fast_and_capped() {
        use std::time::{Duration, Instant};

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let unit = "ระบบค้นหาความรู้ภาษาไทย PanyaForge adaptive budget telemetry น้ำใสไหลเย็นเห็นตัวปลา กี้ข้าว การ์ตูนและสถาปัตยกรรมฐานข้อมูล latency benchmark. ";
        let oversized_chunk = unit.repeat(360);
        assert!(
            oversized_chunk.len() >= 100 * 1024,
            "expected >= 100KB Thai+English fixture, got {} bytes",
            oversized_chunk.len()
        );

        let docs = vec![make_doc(
            "doc-100kb-th",
            "คู่มือ PanyaForge 100KB Thai+English",
            "default",
            &oversized_chunk,
        )];
        let chunks = vec![make_chunk(
            "chk-100kb-th",
            "doc-100kb-th",
            "คู่มือ PanyaForge 100KB Thai+English",
            "default",
            &oversized_chunk,
        )];
        write_docs_and_chunks(&paths, &docs, &chunks);
        index_brain(&paths).unwrap();

        // 1. Direct binary-search truncation on 100KB+ Thai+English text must stay fast,
        // strictly capped at 512 tokens, valid UTF-8, and Thai combining-mark safe.
        let direct_started = Instant::now();
        let direct_512 = truncate_to_token_budget(&oversized_chunk, 512);
        assert!(
            direct_started.elapsed() < Duration::from_secs(2),
            "truncate_to_token_budget(100KB, 512) was unexpectedly slow: {:?}",
            direct_started.elapsed()
        );
        assert!(!direct_512.is_empty());
        assert!(std::str::from_utf8(direct_512.as_bytes()).is_ok());
        assert!(estimate_bilingual_tokens(&direct_512) <= 512);
        let direct_body = direct_512.trim_end_matches("...");
        assert!(oversized_chunk.starts_with(direct_body));
        assert!(oversized_chunk.is_char_boundary(direct_body.len()));
        if let Some(next_ch) = oversized_chunk[direct_body.len()..].chars().next() {
            assert!(
                !is_thai_combining_mark(next_ch),
                "split Thai combining mark {next_ch:?} on 100KB input"
            );
        }

        // 2. End-to-end tight 512-token cap on the 100KB Thai+English chunk.
        let tight_started = Instant::now();
        let tight = pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: "ระบบค้นหาความรู้ภาษาไทย PanyaForge adaptive budget".to_string(),
                token_budget: 512,
                namespace: Some("default".to_string()),
                code_target: None,
                profile: Some("balanced".to_string()),
            },
            None,
        )
        .unwrap();
        assert!(
            tight_started.elapsed() < Duration::from_secs(10),
            "pack_adaptive_budget_scoped(100KB, 512) was unexpectedly slow: {:?}",
            tight_started.elapsed()
        );
        assert_eq!(tight.token_budget, 512);
        assert!(tight.total_tokens_used > 0);
        assert!(tight.total_tokens_used <= tight.token_budget);
        assert_eq!(
            tight.total_tokens_used,
            estimate_bilingual_tokens(&tight.packed_prompt)
        );
        assert!(std::str::from_utf8(tight.packed_prompt.as_bytes()).is_ok());
        assert!(tight.packed_prompt.contains("PanyaForge"));
        assert!(tight.packed_prompt.contains("ภาษาไทย"));

        // 3. End-to-end 128K-token window preserves the full 100KB Thai+English chunk safely.
        let window_128k = 131_072usize;
        let wide_started = Instant::now();
        let wide = pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: "ระบบค้นหาความรู้ภาษาไทย PanyaForge adaptive budget".to_string(),
                token_budget: window_128k,
                namespace: Some("default".to_string()),
                code_target: None,
                profile: Some("balanced".to_string()),
            },
            None,
        )
        .unwrap();
        assert!(
            wide_started.elapsed() < Duration::from_secs(10),
            "pack_adaptive_budget_scoped(100KB, 128K) was unexpectedly slow: {:?}",
            wide_started.elapsed()
        );
        assert_eq!(wide.token_budget, window_128k);
        assert!(wide.total_tokens_used > tight.total_tokens_used);
        assert!(wide.total_tokens_used <= wide.token_budget);
        assert_eq!(
            wide.total_tokens_used,
            estimate_bilingual_tokens(&wide.packed_prompt)
        );
        assert!(std::str::from_utf8(wide.packed_prompt.as_bytes()).is_ok());
        assert!(wide.packed_prompt.len() >= 100 * 1024);
        assert!(wide.packed_prompt.contains("น้ำใสไหลเย็นเห็นตัวปลา"));

        let direct_128k = truncate_to_token_budget(&oversized_chunk, window_128k);
        assert_eq!(direct_128k, oversized_chunk);
        assert!(estimate_bilingual_tokens(&direct_128k) <= window_128k);
    }

    #[test]
    fn test_phase38_budget_pack_rejects_code_target_traversal_and_strips_bidi() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // 1. Reject code_target containing path traversal ("..") or control characters.
        for bad_target in [
            "../etc/passwd",
            "src/../../secret.rs",
            "..",
            "src\\..\\secret.rs",
            "src/rag/budget.rs\0",
            "src/rag/budget.rs\nwhoami",
            "src/rag/budget.rs\r\n",
            "src/rag/budget.rs\tfoo",
            "src/rag/budget.rs\x1b[31m",
            "src/rag/budget.rs\x7f",
        ] {
            let err = pack_adaptive_budget_scoped(
                &paths,
                BudgetPackRequest {
                    query: "budget validation".to_string(),
                    code_target: Some(bad_target.to_string()),
                    ..BudgetPackRequest::default()
                },
                None,
            )
            .unwrap_err();
            assert!(
                !err.to_string().is_empty(),
                "expected error for malicious code_target {bad_target:?}"
            );
        }

        // 2. Direct BiDi control character stripping across all Trojan Source code points.
        let bidi_chars = [
            '\u{200E}', '\u{200F}', '\u{202A}', '\u{202B}', '\u{202C}', '\u{202D}', '\u{202E}',
            '\u{2066}', '\u{2067}', '\u{2068}', '\u{2069}',
        ];
        let spoofed_inline = "safe\u{202E}txt.exe\u{202C} \u{2066}hidden\u{2069}\u{200E}\u{200F}\u{202A}\u{202B}\u{202D}\u{2067}\u{2068}ok";
        let cleaned_inline = sanitize_inline(spoofed_inline);
        assert_eq!(cleaned_inline, "safetxt.exe hiddenok");
        for ch in bidi_chars {
            assert!(
                !cleaned_inline.contains(ch),
                "BiDi char {ch:?} survived sanitize_inline"
            );
        }

        let spoofed_multi = "line1\u{202E}spoof\u{202C}\nline2\u{2066}iso\u{2069}\u{200F}";
        let cleaned_multi = sanitize_multiline(spoofed_multi);
        assert_eq!(cleaned_multi, "line1spoof\nline2iso");
        for ch in bidi_chars {
            assert!(
                !cleaned_multi.contains(ch),
                "BiDi char {ch:?} survived sanitize_multiline"
            );
        }

        // 3. End-to-end packing strips BiDi controls from rules, titles, evidence, and citations.
        remember(
            &paths,
            RememberRequest {
                content: "BidiGuard rule:\u{202E}gnp.elif\u{202C} enforce\u{2066}policy\u{2069}."
                    .to_string(),
                title: Some("BidiGuard\u{200F} Title\u{202A}".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("default".to_string()),
                tags: vec!["standing_rule".to_string()],
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let doc_content =
            "BidiGuard evidence:\u{202E}spoofed\u{202C} \u{2067}isolated\u{2069}\u{200E} payload.";
        let docs = vec![make_doc(
            "doc-bidi",
            "BidiGuard\u{202E} Doc",
            "default",
            doc_content,
        )];
        let chunks = vec![make_chunk(
            "chk-bidi",
            "doc-bidi",
            "BidiGuard\u{202E} Doc",
            "default",
            doc_content,
        )];
        write_docs_and_chunks(&paths, &docs, &chunks);
        index_brain(&paths).unwrap();

        let res = pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: "BidiGuard evidence policy".to_string(),
                token_budget: 2_048,
                namespace: Some("default".to_string()),
                code_target: None,
                profile: Some("balanced".to_string()),
            },
            None,
        )
        .unwrap();

        assert!(res.packed_prompt.contains("BidiGuard"));
        assert!(res.packed_prompt.contains("enforcepolicy."));
        assert!(res.packed_prompt.contains("isolated payload."));
        for ch in bidi_chars {
            assert!(
                !res.packed_prompt.contains(ch),
                "packed_prompt must strip BiDi char {ch:?}"
            );
            for cite in &res.citations {
                assert!(
                    !cite.contains(ch),
                    "citation must strip BiDi char {ch:?}"
                );
            }
        }
    }

    #[test]
    fn test_hippo_intent_to_budget_profile_all_variants_recognized() {
        use crate::graphrag::hippo::HippoQueryIntent;

        let cases = [
            (HippoQueryIntent::CodeImpact, "coding"),
            (HippoQueryIntent::Thematic, "research"),
            (HippoQueryIntent::Causal, "research"),
            (HippoQueryIntent::Procedural, "compact"),
            (HippoQueryIntent::Balanced, "balanced"),
            (HippoQueryIntent::Temporal, "balanced"),
            (HippoQueryIntent::MultiHop, "balanced"),
        ];

        for (intent, expected) in cases {
            let profile = hippo_intent_to_budget_profile(intent);
            assert_eq!(profile, expected, "unexpected profile for {intent:?}");
            assert_eq!(
                normalize_profile(Some(profile)),
                profile,
                "profile {profile:?} for {intent:?} must be recognized by budget.rs"
            );
            let weights = recommended_strata_weights(profile, DEFAULT_BUDGET_TOKENS);
            assert_eq!(weights.len(), 6);
            let sum: f64 = weights.iter().map(|(_, w)| *w).sum();
            assert!((sum - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn test_phase46_prospective_prefetch_summary_line_scoped_zero_writes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let empty_scopes: [String; 0] = [];
        let default_scopes = vec!["default".to_string()];

        // 1. Fail-closed on empty guest scope allowlist with zero disk writes.
        assert!(
            prospective_prefetch_summary_line(
                &paths,
                "SQLite WAL storage architecture",
                Some("src/rag/budget.rs"),
                Some(&empty_scopes),
            )
            .is_err(),
            "empty allowed_scopes must fail closed"
        );

        // 2. Empty store succeeds with zero disk writes (unscoped and scoped).
        let empty_unscoped = prospective_prefetch_summary_line(
            &paths,
            "SQLite WAL storage architecture",
            None,
            None,
        )
        .unwrap();
        assert!(empty_unscoped.as_deref().is_none_or(|s| !s.trim().is_empty()));

        let empty_scoped = prospective_prefetch_summary_line(
            &paths,
            "SQLite WAL storage architecture",
            Some("src/rag/budget.rs"),
            Some(&default_scopes),
        )
        .unwrap();
        assert!(empty_scoped.as_deref().is_none_or(|s| !s.trim().is_empty()));

        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            0,
            "empty-store prospective prefetch must perform zero disk writes"
        );
        assert!(!paths.graph.exists());
        assert!(!paths.rag.exists());
        assert!(!paths.brain.exists());

        // 3. Populated store returns non-empty anticipatory briefs, stays fail-closed,
        // and performs zero Hippo dual-graph disk writes.
        seed_rich_store(&paths);
        let hippo_path = crate::graphrag::hippo::hippo_dual_graph_path(&paths);
        assert!(!hippo_path.exists());

        assert!(
            prospective_prefetch_summary_line(
                &paths,
                "SQLite WAL storage architecture",
                Some("src/rag/budget.rs"),
                Some(&empty_scopes),
            )
            .is_err(),
            "empty allowed_scopes must fail closed on populated store"
        );

        let populated_unscoped = prospective_prefetch_summary_line(
            &paths,
            "SQLite WAL storage architecture",
            Some("src/rag/budget.rs"),
            None,
        )
        .unwrap()
        .expect("populated store should return an anticipatory brief");
        assert!(!populated_unscoped.trim().is_empty());

        let populated_scoped = prospective_prefetch_summary_line(
            &paths,
            "SQLite WAL storage architecture",
            Some("src/rag/budget.rs"),
            Some(&default_scopes),
        )
        .unwrap()
        .expect("scoped populated store should return an anticipatory brief");
        assert!(!populated_scoped.trim().is_empty());
        assert!(
            !hippo_path.exists(),
            "prospective prefetch must remain read-only with zero dual-graph writes"
        );
    }
}
