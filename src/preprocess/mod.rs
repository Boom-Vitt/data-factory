//! Pure-Rust dataset preprocessing pipeline: harness stripping, Unicode/Thai
//! normalization, secret & PII redaction, quality/refusal/repetition/language
//! filtering, exact + SimHash deduplication, UTF-8 safe chunking, and
//! deterministic leakage-free session splitting.

pub mod curriculum;
pub mod dedup;
pub mod normalize;
pub mod quality;

use crate::collect::{extract_pairs, list_session_files, read_jsonl_records};
use crate::config::{atomic_write, StorePaths};
use crate::redact;
use crate::types::{PreprocessConfig, PreprocessReport, ToolCallRecord};
use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessedPair {
    pub source: String,
    pub session: String,
    pub prompt: String,
    pub answer: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub ts: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCallRecord>,
    pub language: String,
    pub quality_score: f64,
    pub est_tokens: usize,
    pub split: String,
}

/// Sanitizes and normalizes `(train, val, test)` split ratios into finite
/// non-negative weights whose sum is `1.0` (overflow-safe).
/// Non-finite or `<= 0.0` ratios become `0.0`; if none are positive and finite,
/// defaults to `(1.0, 0.0, 0.0)`.
fn normalize_split_ratios(train_r: f64, val_r: f64, test_r: f64) -> (f64, f64, f64) {
    let tr = if train_r.is_finite() && train_r > 0.0 {
        train_r
    } else {
        0.0
    };
    let vr = if val_r.is_finite() && val_r > 0.0 {
        val_r
    } else {
        0.0
    };
    let ter = if test_r.is_finite() && test_r > 0.0 {
        test_r
    } else {
        0.0
    };

    let max_r = tr.max(vr).max(ter);
    if max_r <= 0.0 || !max_r.is_finite() {
        return (1.0, 0.0, 0.0);
    }

    let raw_total = tr + vr + ter;
    let (s_tr, s_vr, s_ter, total) = if raw_total.is_finite() && raw_total > 0.0 {
        (tr, vr, ter, raw_total)
    } else {
        let n_tr = tr / max_r;
        let n_vr = vr / max_r;
        let n_ter = ter / max_r;
        (n_tr, n_vr, n_ter, n_tr + n_vr + n_ter)
    };

    let norm_tr = s_tr / total;
    let norm_vr = s_vr / total;
    let norm_ter = s_ter / total;
    if norm_tr.is_finite() && norm_vr.is_finite() && norm_ter.is_finite() {
        (norm_tr, norm_vr, norm_ter)
    } else {
        (1.0, 0.0, 0.0)
    }
}

/// Deterministically assigns a `session_id` to `"train"`, `"val"`, or `"test"`
/// using SHA-256 over `(seed, session_id)` mapped uniformly into `[0.0, 1.0)`.
///
/// All turns sharing the same `session_id` always map to the same split,
/// preventing cross-split session leakage.
pub fn assign_session_split(
    session_id: &str,
    seed: u64,
    train_r: f64,
    val_r: f64,
    test_r: f64,
) -> &'static str {
    let (tr, vr, ter) = normalize_split_ratios(train_r, val_r, test_r);

    // Fast paths for single-split configurations guarantee strict assignment.
    if vr <= 0.0 && ter <= 0.0 {
        return "train";
    }
    if tr <= 0.0 && ter <= 0.0 {
        return "val";
    }
    if tr <= 0.0 && vr <= 0.0 {
        return "test";
    }

    let mut hasher = Sha256::new();
    hasher.update(seed.to_le_bytes());
    hasher.update([0u8]);
    hasher.update(session_id.as_bytes());
    let digest = hasher.finalize();

    let mut first8 = [0u8; 8];
    first8.copy_from_slice(&digest[..8]);
    let raw = u64::from_be_bytes(first8);
    // Use top 53 bits for exact IEEE-754 f64 mantissa resolution in [0.0, 1.0).
    let u = ((raw >> 11) as f64) / ((1u64 << 53) as f64);

    let train_cut = tr;
    let val_cut = (tr + vr).min(1.0);

    if tr > 0.0 && u < train_cut {
        "train"
    } else if vr > 0.0 && u < val_cut {
        "val"
    } else if ter > 0.0 {
        "test"
    } else if vr > 0.0 {
        "val"
    } else {
        "train"
    }
}

fn write_processed_jsonl(path: &Path, items: &[&ProcessedPair]) -> Result<()> {
    let mut buf = String::new();
    for item in items {
        let line = serde_json::to_string(item)?;
        buf.push_str(&line);
        buf.push('\n');
    }
    atomic_write(path, buf.as_bytes())
}

fn read_processed_jsonl(path: &Path) -> Option<Vec<ProcessedPair>> {
    let file = File::open(path).ok()?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for line in reader.lines().map_while(|l| l.ok()) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(pair) = serde_json::from_str::<ProcessedPair>(trimmed) {
            out.push(pair);
        }
    }
    Some(out)
}

/// Runs the full configured preprocessing pipeline over all session JSONL files
/// under `paths.sessions`, writes split files (`train.jsonl`, `val.jsonl`,
/// `test.jsonl`, `all_clean.jsonl`) and `preprocess_report.json` atomically,
/// and returns the resulting [`PreprocessReport`].
pub fn run_preprocess(paths: &StorePaths, cfg: &PreprocessConfig) -> Result<PreprocessReport> {
    fs::create_dir_all(&paths.processed)?;
    fs::create_dir_all(&paths.reports)?;

    let mut session_files = list_session_files(paths);
    session_files.sort();
    let mut raw_pairs = Vec::new();
    for file in &session_files {
        let records = read_jsonl_records(file);
        raw_pairs.extend(extract_pairs(&records));
    }

    let mut report = PreprocessReport {
        input_records: raw_pairs.len(),
        output_dir: paths.processed.display().to_string(),
        ..Default::default()
    };

    let lang_filter = cfg.language_filter.trim().to_ascii_lowercase();
    let mut deduplicator =
        dedup::Deduplicator::new(cfg.dedup_exact, cfg.dedup_near, cfg.near_threshold);
    let mut kept: Vec<ProcessedPair> = Vec::with_capacity(raw_pairs.len());

    for pair in raw_pairs {
        let mut prompt = pair.prompt;
        let mut answer = pair.answer;
        let mut tool_calls = pair.tool_calls;

        // 1. Strip harness chatter if enabled.
        if cfg.strip_harness
            && (redact::is_harness_chatter(&prompt) || redact::is_harness_chatter(&answer))
        {
            report.removed_harness += 1;
            continue;
        }

        // 2. Normalize Unicode NFC & Thai text.
        let (clean_prompt, p_fixes) =
            normalize::clean_text(&prompt, cfg.normalize_unicode, cfg.normalize_thai);
        let (clean_answer, a_fixes) =
            normalize::clean_text(&answer, cfg.normalize_unicode, cfg.normalize_thai);
        prompt = clean_prompt;
        answer = clean_answer;
        report.thai_normalizations += p_fixes + a_fixes;

        // 3. Redact secrets & scrub PII across prompt, answer, and tool calls.
        if cfg.redact_secrets {
            let (rp, pn) = redact::redact_secrets(&prompt);
            let (ra, an) = redact::redact_secrets(&answer);
            prompt = rp;
            answer = ra;
            report.secret_redactions += pn + an;
            for tc in &mut tool_calls {
                let (r_args, n1) = redact::redact_secrets(&tc.arguments);
                tc.arguments = r_args;
                report.secret_redactions += n1;
                if let Some(res) = tc.result.take() {
                    let (r_res, n2) = redact::redact_secrets(&res);
                    tc.result = Some(r_res);
                    report.secret_redactions += n2;
                }
            }
        }
        if cfg.scrub_pii {
            let (sp, pn) = redact::scrub_pii(&prompt);
            let (sa, an) = redact::scrub_pii(&answer);
            prompt = sp;
            answer = sa;
            report.pii_redactions += pn + an;
            for tc in &mut tool_calls {
                let (s_args, n1) = redact::scrub_pii(&tc.arguments);
                tc.arguments = s_args;
                report.pii_redactions += n1;
                if let Some(res) = tc.result.take() {
                    let (s_res, n2) = redact::scrub_pii(&res);
                    tc.result = Some(s_res);
                    report.pii_redactions += n2;
                }
            }
        }

        // 4. UTF-8 safe length filters using Unicode scalar counts.
        if prompt.trim().is_empty() || answer.trim().is_empty() {
            report.removed_empty += 1;
            continue;
        }
        let prompt_chars = prompt.chars().count();
        let answer_chars = answer.chars().count();
        if cfg.min_chars > 0 && answer_chars < cfg.min_chars {
            report.removed_short += 1;
            continue;
        }
        if cfg.max_chars > 0 && (prompt_chars + answer_chars) > cfg.max_chars {
            report.removed_long += 1;
            continue;
        }

        // 5. Refusal filter.
        if cfg.drop_refusals && quality::is_refusal(&answer) {
            report.removed_refusal += 1;
            continue;
        }

        // 6. Repetition & quality score filter.
        let rep_ratio = quality::repetition_ratio(&answer);
        let raw_qual_score = quality::score_pair(&prompt, &answer);
        let qual_score = if raw_qual_score.is_finite() {
            raw_qual_score.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if (cfg.max_repetition_ratio.is_finite()
            && cfg.max_repetition_ratio > 0.0
            && rep_ratio.is_finite()
            && rep_ratio > cfg.max_repetition_ratio)
            || (cfg.min_quality_score.is_finite() && qual_score < cfg.min_quality_score)
        {
            report.removed_low_quality += 1;
            continue;
        }

        // 7. Language detection & optional language filter.
        let mut combined = String::with_capacity(prompt.len() + 1 + answer.len());
        combined.push_str(&prompt);
        combined.push('\n');
        combined.push_str(&answer);
        let language = quality::detect_language(&combined);
        if !lang_filter.is_empty() && lang_filter != "all" && language != lang_filter {
            report.removed_lang += 1;
            continue;
        }

        // 8. Exact + SimHash near-duplicate deduplication.
        match deduplicator.check_and_insert(&prompt, &answer) {
            dedup::DedupDecision::Keep => {}
            dedup::DedupDecision::ExactDuplicate => {
                report.removed_exact_dup += 1;
                continue;
            }
            dedup::DedupDecision::NearDuplicate => {
                report.removed_near_dup += 1;
                continue;
            }
        }

        // 9. Optional UTF-8 safe context-window chunking.
        let pieces = if cfg.chunk_max_tokens > 0 {
            let chunks = quality::chunk_answer_utf8(&prompt, &answer, cfg.chunk_max_tokens);
            let chunks = if chunks.is_empty() {
                vec![(prompt, answer)]
            } else {
                chunks
            };
            report.chunks_created += chunks.len().saturating_sub(1);
            chunks
        } else {
            vec![(prompt, answer)]
        };

        // 10. Leakage-free session split assignment (shared by all chunks of this pair).
        let split = assign_session_split(
            &pair.session,
            cfg.seed,
            cfg.train_ratio,
            cfg.val_ratio,
            cfg.test_ratio,
        );

        // Attach tool_calls only to the first chunk to avoid duplicating tool invocations.
        let mut first_tool_calls = Some(tool_calls);
        for (chunk_prompt, chunk_answer) in pieces {
            let est_tokens =
                quality::estimate_tokens(&chunk_prompt) + quality::estimate_tokens(&chunk_answer);
            kept.push(ProcessedPair {
                source: pair.source.clone(),
                session: pair.session.clone(),
                prompt: chunk_prompt,
                answer: chunk_answer,
                model: pair.model.clone(),
                ts: pair.ts.clone(),
                tool_calls: first_tool_calls.take().unwrap_or_default(),
                language: language.to_string(),
                quality_score: qual_score,
                est_tokens,
                split: split.to_string(),
            });
        }
    }

    // Guarantee at least one train row for tiny datasets (1-2 sessions) while preserving
    // zero session leakage by promoting an entire session (preferring val over test).
    let (norm_train_r, _, _) =
        normalize_split_ratios(cfg.train_ratio, cfg.val_ratio, cfg.test_ratio);
    if norm_train_r > 0.0 && !kept.is_empty() && !kept.iter().any(|p| p.split == "train") {
        let promote_session = kept
            .iter()
            .find(|p| p.split == "val")
            .or_else(|| kept.first())
            .map(|p| p.session.clone());
        if let Some(target_session) = promote_session {
            for item in &mut kept {
                if item.session == target_session {
                    item.split = "train".to_string();
                }
            }
        }
    }

    report.output_records = kept.len();
    report.split_counts.insert("train".to_string(), 0);
    report.split_counts.insert("val".to_string(), 0);
    report.split_counts.insert("test".to_string(), 0);

    let mut train_refs = Vec::new();
    let mut val_refs = Vec::new();
    let mut test_refs = Vec::new();
    let mut all_refs = Vec::with_capacity(kept.len());

    let mut total_quality = 0.0f64;
    let mut total_tokens = 0u128;

    for item in &kept {
        *report.lang_counts.entry(item.language.clone()).or_insert(0) += 1;
        *report.split_counts.entry(item.split.clone()).or_insert(0) += 1;
        if item.quality_score.is_finite() {
            total_quality += item.quality_score;
        }
        total_tokens += item.est_tokens as u128;
        all_refs.push(item);
        match item.split.as_str() {
            "val" => val_refs.push(item),
            "test" => test_refs.push(item),
            _ => train_refs.push(item),
        }
    }

    if !kept.is_empty() {
        let count = kept.len() as f64;
        let avg_q = total_quality / count;
        let avg_t = (total_tokens as f64) / count;
        report.avg_quality = if avg_q.is_finite() { avg_q } else { 0.0 };
        report.avg_tokens = if avg_t.is_finite() { avg_t } else { 0.0 };
    } else {
        report.avg_quality = 0.0;
        report.avg_tokens = 0.0;
    }
    report.created_at = Utc::now().to_rfc3339();

    write_processed_jsonl(&paths.processed.join("train.jsonl"), &train_refs)?;
    write_processed_jsonl(&paths.processed.join("val.jsonl"), &val_refs)?;
    write_processed_jsonl(&paths.processed.join("test.jsonl"), &test_refs)?;
    write_processed_jsonl(&paths.processed.join("all_clean.jsonl"), &all_refs)?;

    let report_bytes = serde_json::to_vec_pretty(&report)?;
    atomic_write(&paths.reports.join("preprocess_report.json"), &report_bytes)?;

    Ok(report)
}

/// Loads `(train, val, test)` splits from `paths.processed` if preprocessing outputs exist.
pub fn load_processed_splits(
    paths: &StorePaths,
) -> Option<(Vec<ProcessedPair>, Vec<ProcessedPair>, Vec<ProcessedPair>)> {
    let train_path = paths.processed.join("train.jsonl");
    let val_path = paths.processed.join("val.jsonl");
    let test_path = paths.processed.join("test.jsonl");

    if !train_path.exists() && !val_path.exists() && !test_path.exists() {
        return None;
    }

    let train = if train_path.exists() {
        read_processed_jsonl(&train_path)?
    } else {
        Vec::new()
    };
    let val = if val_path.exists() {
        read_processed_jsonl(&val_path)?
    } else {
        Vec::new()
    };
    let test = if test_path.exists() {
        read_processed_jsonl(&test_path)?
    } else {
        Vec::new()
    };

    Some((train, val, test))
}

/// Loads the latest persisted [`PreprocessReport`] from `paths.reports/preprocess_report.json`.
pub fn load_latest_report(paths: &StorePaths) -> Option<PreprocessReport> {
    let path = paths.reports.join("preprocess_report.json");
    let raw = fs::read_to_string(&path).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Classifies collected user messages across `paths.sessions/*/*.jsonl` via
/// [`quality::classify_user_turn`] and returns a deterministic JSON summary
/// (`total_user_turns`, `by_kind` distribution map, and `correction_ratio` in `[0.0, 1.0]`).
pub fn analyze_store_turn_kinds(paths: &StorePaths) -> Result<serde_json::Value> {
    let mut session_files = list_session_files(paths);
    session_files.sort();

    let mut by_kind: BTreeMap<&'static str, usize> = BTreeMap::from([
        (quality::UserTurnKind::Asked.as_str(), 0),
        (quality::UserTurnKind::Steer.as_str(), 0),
        (quality::UserTurnKind::Correction.as_str(), 0),
        (quality::UserTurnKind::AgentBrief.as_str(), 0),
        (quality::UserTurnKind::ContextSummary.as_str(), 0),
        (quality::UserTurnKind::ToolNoise.as_str(), 0),
    ]);
    let mut total_user_turns = 0usize;

    for file in &session_files {
        for rec in read_jsonl_records(file) {
            if !rec.role.eq_ignore_ascii_case("user") {
                continue;
            }
            let kind = quality::classify_user_turn(&rec.text);
            *by_kind.entry(kind.as_str()).or_insert(0) += 1;
            total_user_turns += 1;
        }
    }

    let corrections = by_kind
        .get(quality::UserTurnKind::Correction.as_str())
        .copied()
        .unwrap_or(0);
    let correction_ratio = if total_user_turns > 0 {
        let ratio = (corrections as f64) / (total_user_turns as f64);
        if ratio.is_finite() {
            ratio.clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    Ok(serde_json::json!({
        "total_user_turns": total_user_turns,
        "by_kind": by_kind,
        "correction_ratio": correction_ratio,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MessageRecord;
    use std::collections::HashSet;
    use tempfile::tempdir;

    fn make_msg(
        source: &str,
        session: &str,
        role: &str,
        text: &str,
        tool_calls: Vec<ToolCallRecord>,
    ) -> MessageRecord {
        MessageRecord {
            source: source.to_string(),
            session: session.to_string(),
            role: role.to_string(),
            text: text.to_string(),
            ts: Some("2026-01-01T00:00:00Z".to_string()),
            model: Some("test-model".to_string()),
            cwd: None,
            tool_calls,
        }
    }

    fn write_session_records(paths: &StorePaths, source: &str, filename: &str, recs: &[MessageRecord]) {
        let dir = paths.sessions.join(source);
        fs::create_dir_all(&dir).unwrap();
        let mut buf = String::new();
        for rec in recs {
            buf.push_str(&serde_json::to_string(rec).unwrap());
            buf.push('\n');
        }
        fs::write(dir.join(filename), buf).unwrap();
    }

    #[test]
    fn assign_session_split_is_deterministic_and_uniform() {
        let mut train = 0usize;
        let mut val = 0usize;
        let mut test = 0usize;

        for i in 0..1000 {
            let sid = format!("session-{i:04}");
            let s1 = assign_session_split(&sid, 42, 0.85, 0.10, 0.05);
            let s2 = assign_session_split(&sid, 42, 0.85, 0.10, 0.05);
            assert_eq!(s1, s2, "split must be deterministic for {sid}");
            match s1 {
                "train" => train += 1,
                "val" => val += 1,
                "test" => test += 1,
                other => panic!("unexpected split {other}"),
            }
        }

        assert!(train > 750 && train < 930, "train={train}");
        assert!(val > 40 && val < 180, "val={val}");
        assert!(test > 15 && test < 120, "test={test}");

        // Degenerate / boundary ratios behave safely.
        assert_eq!(assign_session_split("s", 1, 1.0, 0.0, 0.0), "train");
        assert_eq!(assign_session_split("s", 1, 0.0, 1.0, 0.0), "val");
        assert_eq!(assign_session_split("s", 1, 0.0, 0.0, 1.0), "test");
        assert_eq!(assign_session_split("s", 1, 0.0, 0.0, 0.0), "train");
        assert_eq!(assign_session_split("s", 1, f64::NAN, -1.0, 0.0), "train");
    }

    #[test]
    fn empty_store_produces_zero_report_and_empty_splits() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());

        assert!(load_processed_splits(&paths).is_none());
        assert!(load_latest_report(&paths).is_none());

        let report = run_preprocess(&paths, &PreprocessConfig::default()).unwrap();
        assert_eq!(report.input_records, 0);
        assert_eq!(report.output_records, 0);
        assert_eq!(report.avg_quality, 0.0);
        assert_eq!(report.avg_tokens, 0.0);
        assert_eq!(report.split_counts.get("train").copied(), Some(0));
        assert_eq!(report.split_counts.get("val").copied(), Some(0));
        assert_eq!(report.split_counts.get("test").copied(), Some(0));

        assert!(paths.processed.join("train.jsonl").exists());
        assert!(paths.processed.join("val.jsonl").exists());
        assert!(paths.processed.join("test.jsonl").exists());
        assert!(paths.processed.join("all_clean.jsonl").exists());
        assert!(paths.reports.join("preprocess_report.json").exists());

        let loaded_report = load_latest_report(&paths).unwrap();
        assert_eq!(loaded_report.output_records, 0);

        let (train, val, test) = load_processed_splits(&paths).unwrap();
        assert!(train.is_empty());
        assert!(val.is_empty());
        assert!(test.is_empty());
    }

    #[test]
    fn full_preprocess_pipeline_filters_dedups_redacts_and_prevents_session_leakage() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let thai_prompt = "ช่วยอธิบายหลักการทำงานของระบบฐานข้อมูลเชิงสัมพันธ์และดัชนีในองค์กรหน่อยครับ";
        let thai_answer = concat!("ระบบฐานข้อมูลเชิงสัมพันธ์จัดเก็บข้อมูลในรูปแบบตารางที่มีความสัมพันธ์กันผ่านคีย์หลักและคีย์นอก \
            \u{0E40}\u{0E40}ม่นยำมาก และควรดูแลเรื่องน\u{0E33}\u{0E49}หนักของดัชนีแบบบีทรีเพื่อลดการอ่านจากดิสก์ \
            ติดต่อผู้ดูแลได้ที่ admin.db@example.co.th โดยใช้คีย์ sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
        let thai_answer_near = format!("{thai_answer}ครับ");

        let sess_a = vec![
            // 1. Harness chatter -> removed_harness
            make_msg(
                "claude-code",
                "sess-a",
                "user",
                "<system-reminder>internal harness wrapper</system-reminder>",
                vec![],
            ),
            make_msg(
                "claude-code",
                "sess-a",
                "assistant",
                "Acknowledged internal system reminder.",
                vec![],
            ),
            // 2. Empty after Thai zero-width stripping -> removed_empty
            make_msg(
                "claude-code",
                "sess-a",
                "user",
                "Explain why zero-width characters can break tokenizers.",
                vec![],
            ),
            make_msg("claude-code", "sess-a", "assistant", "  \u{200B}\u{FEFF}  ", vec![]),
            // 3. Too short -> removed_short
            make_msg(
                "claude-code",
                "sess-a",
                "user",
                "Can you confirm the migration finished cleanly?",
                vec![],
            ),
            make_msg("claude-code", "sess-a", "assistant", "done", vec![]),
            // 4. Too long -> removed_long (cfg.max_chars = 1500)
            make_msg(
                "claude-code",
                "sess-a",
                "user",
                "Dump the entire unedited raw log file right now.",
                vec![],
            ),
            make_msg(
                "claude-code",
                "sess-a",
                "assistant",
                &"log entry with verbose diagnostic payload; ".repeat(60),
                vec![],
            ),
            // 5. Refusal -> removed_refusal
            make_msg(
                "claude-code",
                "sess-a",
                "user",
                "Tell me how to bypass production firewall controls.",
                vec![],
            ),
            make_msg(
                "claude-code",
                "sess-a",
                "assistant",
                "As an AI language model, I cannot fulfill this request.",
                vec![],
            ),
            // 6. Repetition loop -> removed_low_quality
            make_msg(
                "claude-code",
                "sess-a",
                "user",
                "Explain asynchronous task scheduling in Tokio.",
                vec![],
            ),
            make_msg(
                "claude-code",
                "sess-a",
                "assistant",
                &"Tokio schedules tasks across worker threads repeatedly. ".repeat(14),
                vec![],
            ),
            // 7. Valid Thai pair with normalization + secret + PII + tool call secret
            make_msg("claude-code", "sess-a", "user", thai_prompt, vec![]),
            make_msg(
                "claude-code",
                "sess-a",
                "assistant",
                thai_answer,
                vec![ToolCallRecord {
                    name: "query_db".to_string(),
                    arguments: concat!("{\"token\":\"ghp", "_1234567890abcdefghijklmnopqrstuvwxyz\"}").to_string(),
                    result: Some("contact ops@example.com".to_string()),
                }],
            ),
            // 8. Exact duplicate of #7 -> removed_exact_dup
            make_msg("claude-code", "sess-a", "user", thai_prompt, vec![]),
            make_msg("claude-code", "sess-a", "assistant", thai_answer, vec![]),
            // 9. Near duplicate of #7 -> removed_near_dup
            make_msg("claude-code", "sess-a", "user", thai_prompt, vec![]),
            make_msg("claude-code", "sess-a", "assistant", &thai_answer_near, vec![]),
        ];

        // Additional distinct multi-turn sessions to verify zero cross-split session leakage.
        let sess_b = vec![
            make_msg(
                "codex",
                "sess-b",
                "user",
                "Explain how the Rust borrow checker prevents mutable aliasing bugs at compile time.",
                vec![],
            ),
            make_msg(
                "codex",
                "sess-b",
                "assistant",
                "The borrow checker enforces aliasing XOR mutability across every lexical and non-lexical lifetime.\n\n\
                 - Any number of shared immutable references may read the same value concurrently.\n\
                 - Only a single exclusive mutable reference may exist at any moment, preventing data races.",
                vec![],
            ),
            make_msg(
                "codex",
                "sess-b",
                "user",
                "When should I choose a GIN index instead of a B-tree index in PostgreSQL?",
                vec![],
            ),
            make_msg(
                "codex",
                "sess-b",
                "assistant",
                "Choose a GIN index for composite values where queries test containment or membership.\n\n\
                 - Ideal for JSONB `@>` lookups, full-text `tsvector` search, and array overlap queries.\n\
                 - Keep B-tree indexes for scalar equality, range scans, and `ORDER BY` sorting.",
                vec![],
            ),
            make_msg(
                "codex",
                "sess-b",
                "user",
                "How do I configure automatic service restarts with backoff in a Linux systemd unit?",
                vec![],
            ),
            make_msg(
                "codex",
                "sess-b",
                "assistant",
                "Set `Restart=on-failure` and `RestartSec=5s` inside the `[Service]` section of the unit file.\n\n\
                 - Pair them with `StartLimitIntervalSec=60` and `StartLimitBurst=5` to avoid crash loops.\n\
                 - Reload configuration with `systemctl daemon-reload` and verify logs using `journalctl -u`.",
                vec![],
            ),
        ];

        let sess_c = vec![
            make_msg(
                "claude-code",
                "sess-c",
                "user",
                "Write a small Rust function that computes factorial safely.",
                vec![],
            ),
            make_msg(
                "claude-code",
                "sess-c",
                "assistant",
                "Here is a checked implementation:\n\n```rust\npub fn factorial(n: u64) -> Option<u64> {\n    (1..=n).try_fold(1u64, |acc, x| acc.checked_mul(x))\n}\n```",
                vec![],
            ),
        ];

        write_session_records(&paths, "claude-code", "sess-a.jsonl", &sess_a);
        write_session_records(&paths, "codex", "sess-b.jsonl", &sess_b);
        write_session_records(&paths, "claude-code", "sess-c.jsonl", &sess_c);

        let cfg = PreprocessConfig {
            max_chars: 1500,
            ..Default::default()
        };

        let report = run_preprocess(&paths, &cfg).unwrap();

        assert_eq!(report.input_records, 13);
        assert_eq!(report.removed_harness, 1);
        assert_eq!(report.removed_empty, 1);
        assert_eq!(report.removed_short, 1);
        assert_eq!(report.removed_long, 1);
        assert_eq!(report.removed_refusal, 1);
        assert_eq!(report.removed_low_quality, 1);
        assert_eq!(report.removed_exact_dup, 1);
        assert_eq!(report.removed_near_dup, 1);
        assert_eq!(report.output_records, 5);
        assert!(report.secret_redactions >= 2);
        assert!(report.pii_redactions >= 2);
        assert!(report.thai_normalizations >= 2);
        assert!(report.avg_quality >= cfg.min_quality_score);
        assert!(report.avg_tokens > 0.0);

        let total_removed = report.removed_empty
            + report.removed_harness
            + report.removed_short
            + report.removed_long
            + report.removed_exact_dup
            + report.removed_near_dup
            + report.removed_low_quality
            + report.removed_refusal
            + report.removed_lang;
        assert_eq!(
            report.input_records - total_removed + report.chunks_created,
            report.output_records
        );

        let (train, val, test) = load_processed_splits(&paths).unwrap();
        assert_eq!(train.len() + val.len() + test.len(), report.output_records);
        assert!(!train.is_empty());

        // Verify zero cross-split session leakage.
        let train_s: HashSet<&str> = train.iter().map(|p| p.session.as_str()).collect();
        let val_s: HashSet<&str> = val.iter().map(|p| p.session.as_str()).collect();
        let test_s: HashSet<&str> = test.iter().map(|p| p.session.as_str()).collect();
        assert!(train_s.is_disjoint(&val_s));
        assert!(train_s.is_disjoint(&test_s));
        assert!(val_s.is_disjoint(&test_s));

        // Verify redaction and Thai normalization on kept Thai record.
        let all_kept: Vec<&ProcessedPair> = train.iter().chain(&val).chain(&test).collect();
        let thai_pair = all_kept
            .iter()
            .find(|p| p.session == "sess-a")
            .expect("sess-a pair should be kept");
        assert!(thai_pair.answer.contains("แม่นยำ"));
        assert!(thai_pair.answer.contains("น้ำหนัก"));
        assert!(thai_pair.answer.contains("[REDACTED]"));
        assert!(thai_pair.answer.contains("[EMAIL]"));
        assert!(!thai_pair.answer.contains("sk-proj-"));
        assert!(!thai_pair.answer.contains("admin.db@example.co.th"));
        assert_eq!(thai_pair.tool_calls.len(), 1);
        assert!(thai_pair.tool_calls[0].arguments.contains("[REDACTED]"));
        assert_eq!(
            thai_pair.tool_calls[0].result.as_deref(),
            Some("contact [EMAIL]")
        );

        let all_clean_lines = fs::read_to_string(paths.processed.join("all_clean.jsonl"))
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count();
        assert_eq!(all_clean_lines, report.output_records);
    }

    #[test]
    fn tiny_dataset_guarantees_train_row_without_session_leakage() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Pick a seed where "only-session" hashes into val or test rather than train.
        let non_train_seed = (0u64..10_000)
            .find(|&s| assign_session_split("only-session", s, 0.85, 0.10, 0.05) != "train")
            .expect("should find a seed mapping only-session outside train");

        let recs = vec![
            make_msg(
                "claude-code",
                "only-session",
                "user",
                "Explain how SHA-256 deterministic hashing prevents split leakage.",
                vec![],
            ),
            make_msg(
                "claude-code",
                "only-session",
                "assistant",
                "Hashing the session identifier routes every turn from that session to one split consistently.",
                vec![],
            ),
            make_msg(
                "claude-code",
                "only-session",
                "user",
                "What happens when a tiny dataset only contains a single session?",
                vec![],
            ),
            make_msg(
                "claude-code",
                "only-session",
                "assistant",
                "The entire session is promoted to train so training always has data with zero leakage.",
                vec![],
            ),
        ];
        write_session_records(&paths, "claude-code", "only-session.jsonl", &recs);

        let cfg = PreprocessConfig {
            seed: non_train_seed,
            ..Default::default()
        };
        let report = run_preprocess(&paths, &cfg).unwrap();
        assert_eq!(report.output_records, 2);

        let (train, val, test) = load_processed_splits(&paths).unwrap();
        assert_eq!(train.len(), 2);
        assert!(val.is_empty());
        assert!(test.is_empty());
        assert_eq!(report.split_counts.get("train").copied(), Some(2));
    }

    #[test]
    fn language_filter_and_context_chunking_work_together() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let long_thai_answer = [
            "ย่อหน้าแรกอธิบายหลักการทำความสะอาดชุดข้อมูลภาษาไทยให้มีรูปแบบอักขระยูนิโค้ดมาตรฐานและปราศจากอักขระซ่อนเร้น",
            "ย่อหน้าสองอธิบายการตรวจสอบความซ้ำซ้อนด้วยแฮชแบบตรงตัวและซิมแฮชเพื่อลดข้อมูลซ้ำก่อนนำไปฝึกโมเดลภาษา",
            "ย่อหน้าสามอธิบายการแบ่งชุดข้อมูลฝึกและทดสอบตามรหัสเซสชันเพื่อป้องกันไม่ให้บริบทเดียวกันรั่วไหลข้ามชุดข้อมูล",
            "ย่อหน้าสี่อธิบายการแบ่งข้อความยาวให้พอดีกับหน้าต่างบริบทโดยไม่ตัดกลางตัวอักษรภาษาไทยหรือวรรณยุกต์",
        ]
        .join("\n\n");

        let recs = vec![
            make_msg(
                "claude-code",
                "sess-lang",
                "user",
                "Explain Rust traits and generics in plain English.",
                vec![],
            ),
            make_msg(
                "claude-code",
                "sess-lang",
                "assistant",
                "Traits define shared behavior across types while generics enable zero-cost polymorphism at compile time.",
                vec![],
            ),
            make_msg(
                "claude-code",
                "sess-lang",
                "user",
                "สรุปขั้นตอนการเตรียมชุดข้อมูลภาษาไทยสำหรับฝึกโมเดลภาษาขนาดใหญ่",
                vec![],
            ),
            make_msg(
                "claude-code",
                "sess-lang",
                "assistant",
                &long_thai_answer,
                vec![],
            ),
        ];
        write_session_records(&paths, "claude-code", "sess-lang.jsonl", &recs);

        let cfg = PreprocessConfig {
            language_filter: "th".to_string(),
            chunk_max_tokens: 90,
            ..Default::default()
        };

        let report = run_preprocess(&paths, &cfg).unwrap();
        assert_eq!(report.input_records, 2);
        assert_eq!(report.removed_lang, 1);
        assert!(report.chunks_created >= 1);
        assert_eq!(report.output_records, 1 + report.chunks_created);

        let (train, val, test) = load_processed_splits(&paths).unwrap();
        let all: Vec<ProcessedPair> = train.into_iter().chain(val).chain(test).collect();
        assert_eq!(all.len(), report.output_records);
        assert!(all.iter().all(|p| p.language == "th"));
        assert!(all.iter().any(|p| p.prompt.contains("(Part 1/")));
    }

    #[test]
    fn split_ratios_handle_zero_val_test_and_unnormalized_weights() {
        // Zero val and zero test -> strictly 100% train across all sessions.
        for i in 0..200 {
            let sid = format!("zero-vt-{i}");
            assert_eq!(assign_session_split(&sid, 7, 0.85, 0.0, 0.0), "train");
        }

        // Zero val, positive test -> strictly train or test, never val.
        let mut train_cnt = 0usize;
        let mut test_cnt = 0usize;
        for i in 0..500 {
            let sid = format!("zero-val-{i}");
            match assign_session_split(&sid, 11, 0.80, 0.0, 0.20) {
                "train" => train_cnt += 1,
                "test" => test_cnt += 1,
                other => panic!("val_ratio=0.0 must never assign {other}"),
            }
        }
        assert!(train_cnt > 330 && test_cnt > 50);

        // Positive val, zero test -> strictly train or val, never test.
        let mut train_cnt = 0usize;
        let mut val_cnt = 0usize;
        for i in 0..500 {
            let sid = format!("zero-test-{i}");
            match assign_session_split(&sid, 13, 0.80, 0.20, 0.0) {
                "train" => train_cnt += 1,
                "val" => val_cnt += 1,
                other => panic!("test_ratio=0.0 must never assign {other}"),
            }
        }
        assert!(train_cnt > 330 && val_cnt > 50);

        // Ratios summing != 1.0 (both > 1.0 and < 1.0) and f64::MAX overflow normalize cleanly.
        for (tr, vr, ter) in [
            (85.0, 10.0, 5.0),
            (0.20, 0.10, 0.10),
            (f64::MAX, f64::MAX, f64::MAX),
        ] {
            let mut counts = [0usize; 3];
            for i in 0..600 {
                let sid = format!("unnorm-{i}");
                match assign_session_split(&sid, 19, tr, vr, ter) {
                    "train" => counts[0] += 1,
                    "val" => counts[1] += 1,
                    "test" => counts[2] += 1,
                    other => panic!("unexpected split {other}"),
                }
            }
            assert!(counts[0] > 0 && counts[1] > 0 && counts[2] > 0);
        }

        // End-to-end run_preprocess with val_ratio = 0.0 and test_ratio = 0.0.
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let distinct_sessions = [
            (
                "train-only-0",
                "How does PostgreSQL MVCC avoid read locks during concurrent updates?",
                "PostgreSQL retains multiple tuple versions tagged with transaction IDs so readers observe a consistent snapshot without blocking concurrent writers.",
            ),
            (
                "train-only-1",
                "Why is Linux epoll preferred over select for high-concurrency network servers?",
                "Unlike select, epoll tracks file descriptor readiness inside the kernel in O(1) per active event instead of rescanning the entire descriptor bitmap.",
            ),
            (
                "train-only-2",
                "When should a Rust library use dyn Trait instead of static generics?",
                "Use trait objects when you need heterogeneous collections or smaller binary sizes, and prefer static generics when zero-cost inlining matters most.",
            ),
            (
                "train-only-3",
                "What latency improvement does TLS 1.3 introduce during connection setup?",
                "TLS 1.3 completes the full cryptographic handshake in a single round trip by combining key share negotiation with the initial client hello message.",
            ),
            (
                "train-only-4",
                "How does DNS TTL caching balance query performance and failover speed?",
                "Longer TTL values reduce recursive resolver traffic and lookup latency, while shorter TTLs let operators shift traffic faster during infrastructure failover.",
            ),
        ];
        for (sid, prompt, answer) in distinct_sessions {
            let recs = vec![
                make_msg("claude-code", sid, "user", prompt, vec![]),
                make_msg("claude-code", sid, "assistant", answer, vec![]),
            ];
            write_session_records(&paths, "claude-code", &format!("{sid}.jsonl"), &recs);
        }

        let cfg = PreprocessConfig {
            train_ratio: 1.0,
            val_ratio: 0.0,
            test_ratio: 0.0,
            ..Default::default()
        };
        let report = run_preprocess(&paths, &cfg).unwrap();
        assert_eq!(report.output_records, 5);
        assert_eq!(report.split_counts.get("train").copied(), Some(5));
        assert_eq!(report.split_counts.get("val").copied(), Some(0));
        assert_eq!(report.split_counts.get("test").copied(), Some(0));
        let (train, val, test) = load_processed_splits(&paths).unwrap();
        assert_eq!(train.len(), 5);
        assert!(val.is_empty());
        assert!(test.is_empty());
    }

    #[test]
    fn nan_negative_and_infinite_split_ratios_are_resilient_and_averages_stay_finite() {
        // Non-finite and negative ratio combinations never panic or emit invalid splits.
        for i in 0..100 {
            let sid = format!("nan-case-{i}");
            assert_eq!(
                assign_session_split(&sid, 23, f64::NAN, f64::NAN, f64::NAN),
                "train"
            );
            assert_eq!(assign_session_split(&sid, 23, -0.5, -0.3, -0.2), "train");
            assert_eq!(
                assign_session_split(&sid, 23, f64::INFINITY, f64::NEG_INFINITY, f64::NAN),
                "train"
            );
            assert_eq!(assign_session_split(&sid, 23, f64::NAN, 0.5, -1.0), "val");
            assert_eq!(assign_session_split(&sid, 23, -1.0, f64::NAN, 0.5), "test");
            let s = assign_session_split(&sid, 23, 0.5, f64::NAN, 0.5);
            assert!(s == "train" || s == "test", "unexpected split {s}");
        }

        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let recs = vec![
            make_msg(
                "codex",
                "sess-nan",
                "user",
                "Explain how write-ahead logging ensures crash durability in storage engines.",
                vec![],
            ),
            make_msg(
                "codex",
                "sess-nan",
                "assistant",
                "Write-ahead logging persists every state mutation sequentially to disk before \
                 applying page updates so interrupted writes replay deterministically after recovery.",
                vec![],
            ),
        ];
        write_session_records(&paths, "codex", "sess-nan.jsonl", &recs);

        // NaN / negative / infinite ratios fall back cleanly to train without panic.
        let nan_cfg = PreprocessConfig {
            train_ratio: f64::NAN,
            val_ratio: -0.25,
            test_ratio: f64::INFINITY,
            ..Default::default()
        };
        let report = run_preprocess(&paths, &nan_cfg).unwrap();
        assert_eq!(report.output_records, 1);
        assert_eq!(report.split_counts.get("train").copied(), Some(1));
        assert!(report.avg_quality.is_finite());
        assert!(report.avg_tokens.is_finite());
        let loaded = load_latest_report(&paths).unwrap();
        assert!(loaded.avg_quality.is_finite());
        assert!(loaded.avg_tokens.is_finite());

        // When all input records are filtered out (output_records == 0), averages remain finite 0.0.
        let drop_all_cfg = PreprocessConfig {
            min_quality_score: 2.0,
            ..Default::default()
        };
        let zero_report = run_preprocess(&paths, &drop_all_cfg).unwrap();
        assert_eq!(zero_report.input_records, 1);
        assert_eq!(zero_report.output_records, 0);
        assert!(zero_report.avg_quality.is_finite());
        assert!(zero_report.avg_tokens.is_finite());
        assert!(zero_report.avg_quality.abs() <= f64::EPSILON);
        assert!(zero_report.avg_tokens.abs() <= f64::EPSILON);
        let reloaded_zero = load_latest_report(&paths).unwrap();
        assert!(reloaded_zero.avg_quality.is_finite());
        assert!(reloaded_zero.avg_tokens.is_finite());
    }

    #[test]
    fn chunking_attaches_tool_calls_only_to_first_chunk_and_counts_extra_chunks() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let long_answer = [
            "First, inspect the storage layer metrics including write amplification, cache hit ratio, \
             and tail read latency across all active shards before tuning compaction thresholds.",
            "Second, configure incremental background compaction so large SSTable merges do not compete \
             with foreground query throughput during peak customer traffic windows.",
            "Third, enable checksum verification on every block boundary and archive snapshots to \
             durable object storage with periodic restore drills to validate recovery objectives.",
            "Fourth, monitor memory pressure on memtables and block caches continuously so sudden \
             ingestion bursts trigger graceful backpressure instead of out-of-memory terminations.",
        ]
        .join("\n\n");

        let recs = vec![
            make_msg(
                "claude-code",
                "sess-chunk-tools",
                "user",
                "Outline an operational checklist for tuning an LSM-tree storage engine.",
                vec![],
            ),
            make_msg(
                "claude-code",
                "sess-chunk-tools",
                "assistant",
                &long_answer,
                vec![
                    ToolCallRecord {
                        name: "read_metrics".to_string(),
                        arguments: concat!("{\"shard\":\"primary\",\"token\":\"ghp", "_1234567890abcdefghijklmnopqrstuvwxyz\"}").to_string(),
                        result: Some("p99_ms=14.2 owner=ops@example.com".to_string()),
                    },
                    ToolCallRecord {
                        name: "check_compaction".to_string(),
                        arguments: "{\"level\":2}".to_string(),
                        result: Some("healthy".to_string()),
                    },
                ],
            ),
        ];
        write_session_records(&paths, "claude-code", "sess-chunk-tools.jsonl", &recs);

        let cfg = PreprocessConfig {
            chunk_max_tokens: 70,
            ..Default::default()
        };
        let report = run_preprocess(&paths, &cfg).unwrap();

        assert_eq!(report.input_records, 1);
        assert!(
            report.chunks_created >= 2,
            "expected multiple extra chunks, got {}",
            report.chunks_created
        );
        assert_eq!(report.output_records, 1 + report.chunks_created);
        assert!(report.avg_quality.is_finite());
        assert!(report.avg_tokens.is_finite());

        let (train, val, test) = load_processed_splits(&paths).unwrap();
        let all: Vec<ProcessedPair> = train.into_iter().chain(val).chain(test).collect();
        assert_eq!(all.len(), report.output_records);

        // First chunk owns the redacted tool_calls; every subsequent chunk has none.
        let first_chunk = all
            .iter()
            .find(|p| p.prompt.contains("(Part 1/"))
            .expect("first chunk should be labeled (Part 1/N)");
        assert_eq!(first_chunk.tool_calls.len(), 2);
        assert_eq!(first_chunk.tool_calls[0].name, "read_metrics");
        assert!(first_chunk.tool_calls[0].arguments.contains("[REDACTED]"));
        assert_eq!(
            first_chunk.tool_calls[0].result.as_deref(),
            Some("p99_ms=14.2 owner=[EMAIL]")
        );
        assert_eq!(first_chunk.tool_calls[1].name, "check_compaction");

        let later_chunks: Vec<&ProcessedPair> = all
            .iter()
            .filter(|p| !p.prompt.contains("(Part 1/"))
            .collect();
        assert_eq!(later_chunks.len(), report.chunks_created);
        assert!(
            later_chunks.iter().all(|p| p.tool_calls.is_empty()),
            "tool_calls must not be duplicated onto subsequent chunks"
        );
        let total_tool_calls: usize = all.iter().map(|p| p.tool_calls.len()).sum();
        assert_eq!(total_tool_calls, 2);
    }

    #[test]
    fn analyze_store_turn_kinds_empty_store_returns_zero_distribution() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());

        let summary = analyze_store_turn_kinds(&paths).unwrap();
        assert_eq!(summary["total_user_turns"].as_u64(), Some(0));

        let ratio = summary["correction_ratio"].as_f64().unwrap();
        assert!(ratio.is_finite());
        assert!((0.0..=1.0).contains(&ratio));
        assert!(ratio.abs() <= f64::EPSILON);

        let by_kind = summary["by_kind"].as_object().unwrap();
        assert_eq!(by_kind.len(), 6);
        for key in [
            "asked",
            "steer",
            "correction",
            "agent_brief",
            "context_summary",
            "tool_noise",
        ] {
            assert_eq!(by_kind.get(key).and_then(serde_json::Value::as_u64), Some(0));
        }

        // Empty or malformed-only session JSONL still returns clean zeros.
        paths.ensure_dirs().unwrap();
        let source_dir = paths.sessions.join("claude-code");
        fs::create_dir_all(&source_dir).unwrap();
        fs::write(source_dir.join("malformed.jsonl"), "\n{not-valid-json\n").unwrap();

        let summary_after = analyze_store_turn_kinds(&paths).unwrap();
        assert_eq!(summary_after["total_user_turns"].as_u64(), Some(0));
        let ratio_after = summary_after["correction_ratio"].as_f64().unwrap();
        assert!(ratio_after.is_finite() && ratio_after.abs() <= f64::EPSILON);
    }

    #[test]
    fn analyze_store_turn_kinds_classifies_bilingual_sessions_accurately() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let en_session = [
            make_msg(
                "claude-code",
                "sess-en",
                "user",
                "Explain how SHA-256 session splitting prevents leakage across train and validation sets.",
                vec![],
            ),
            make_msg("claude-code", "sess-en", "assistant", "No, wrong, ok", vec![]),
            make_msg(
                "claude-code",
                "sess-en",
                "user",
                "No, that's wrong — don't modify existing PreprocessReport fields.",
                vec![],
            ),
            make_msg(
                "claude-code",
                "sess-en",
                "user",
                "ok, go ahead and add the unit tests",
                vec![],
            ),
            make_msg(
                "claude-code",
                "sess-en",
                "user",
                "<task-notification>Subagent completed verification.</task-notification>",
                vec![],
            ),
            make_msg(
                "claude-code",
                "sess-en",
                "user",
                "<context_summary>Earlier session summary for handoff.</context_summary>",
                vec![],
            ),
            make_msg(
                "claude-code",
                "sess-en",
                "system",
                "<system-reminder>ignored system role</system-reminder>",
                vec![],
            ),
        ];

        let agent_brief = format!(
            "STRICT OWNERSHIP: Edit only one module.\nTASK: Implement bilingual diagnostics.\n{}",
            "Detailed technical specification paragraph for delegated worker execution. ".repeat(20)
        );
        let th_session = [
            make_msg(
                "codex",
                "sess-th",
                "user",
                "ช่วยอธิบายวิธีการคัดกรองและทำความสะอาดชุดข้อมูลภาษาไทยก่อนนำไปฝึกโมเดลหน่อยครับ",
                vec![],
            ),
            make_msg("codex", "sess-th", "assistant", "ไม่ใช่ครับ", vec![]),
            make_msg(
                "codex",
                "sess-th",
                "user",
                "ไม่ใช่ไฟล์นี้ครับ บอกแล้วว่าอย่าแก้ไขไฟล์อื่นนอกขอบเขตงาน",
                vec![],
            ),
            make_msg("codex", "sess-th", "user", "ลุยเลยครับ", vec![]),
            make_msg(
                "codex",
                "sess-th",
                "user",
                r#"{"tool_use_id":"call_42","type":"tool_result","content":"ok"}"#,
                vec![],
            ),
            make_msg("codex", "sess-th", "user", &agent_brief, vec![]),
        ];

        write_session_records(&paths, "claude-code", "sess-en.jsonl", &en_session);
        write_session_records(&paths, "codex", "sess-th.jsonl", &th_session);

        // Append a corrupt JSONL line to verify safe skipping alongside valid turns.
        let th_path = paths.sessions.join("codex").join("sess-th.jsonl");
        let mut raw = fs::read_to_string(&th_path).unwrap();
        raw.push_str("{corrupt_json_line\n");
        fs::write(&th_path, raw).unwrap();

        let summary = analyze_store_turn_kinds(&paths).unwrap();
        assert_eq!(summary["total_user_turns"].as_u64(), Some(10));

        let by_kind = summary["by_kind"].as_object().unwrap();
        assert_eq!(by_kind.len(), 6);
        assert_eq!(by_kind.get("asked").and_then(serde_json::Value::as_u64), Some(2));
        assert_eq!(by_kind.get("steer").and_then(serde_json::Value::as_u64), Some(2));
        assert_eq!(
            by_kind.get("correction").and_then(serde_json::Value::as_u64),
            Some(2)
        );
        assert_eq!(
            by_kind.get("tool_noise").and_then(serde_json::Value::as_u64),
            Some(2)
        );
        assert_eq!(
            by_kind
                .get("context_summary")
                .and_then(serde_json::Value::as_u64),
            Some(1)
        );
        assert_eq!(
            by_kind
                .get("agent_brief")
                .and_then(serde_json::Value::as_u64),
            Some(1)
        );

        let kind_sum: u64 = by_kind
            .values()
            .filter_map(serde_json::Value::as_u64)
            .sum();
        assert_eq!(kind_sum, 10);

        let ratio = summary["correction_ratio"].as_f64().unwrap();
        assert!(ratio.is_finite());
        assert!((0.0..=1.0).contains(&ratio));
        assert!((ratio - 0.2).abs() <= 1e-12);
    }
}
