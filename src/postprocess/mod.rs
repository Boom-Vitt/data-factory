pub mod eval;
pub mod modelcard;
pub mod templates;
pub mod validators;

use crate::config::{atomic_write, StorePaths};
use crate::types::{FinetuneParadigm, PostprocessConfig, PostprocessReport};
use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

const REPORT_FILE: &str = "postprocess_report.json";
const MAX_ERROR_SAMPLES: usize = 25;

/// Locate the default `train.jsonl` input for a paradigm by checking:
/// 1. `paths.exports / paradigm.as_str() / "train.jsonl"`
/// 2. `paths.processed / "train.jsonl"`
/// 3. `paths.root / "train.jsonl"`
pub fn find_default_input_path(
    paths: &StorePaths,
    paradigm: FinetuneParadigm,
) -> Option<PathBuf> {
    let candidates = [
        paths.exports.join(paradigm.as_str()).join("train.jsonl"),
        paths.processed.join("train.jsonl"),
        paths.root.join("train.jsonl"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn resolve_output_path(
    paths: &StorePaths,
    custom_input: Option<&Path>,
    resolved_input: &Path,
    paradigm: FinetuneParadigm,
) -> PathBuf {
    let (parent, stem) = match custom_input {
        Some(input) => {
            let stem = input
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("train");
            let parent = match input.parent() {
                Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
                _ => PathBuf::from("."),
            };
            (parent, stem)
        }
        None => (paths.exports.join(paradigm.as_str()), "train"),
    };

    let candidate = parent.join(format!("{stem}_postprocessed.jsonl"));
    if !paths_refer_to_same_file(&candidate, resolved_input) {
        return candidate;
    }

    let mut suffix: usize = 2;
    loop {
        let alt = parent.join(format!("{stem}_postprocessed_{suffix}.jsonl"));
        if !paths_refer_to_same_file(&alt, resolved_input) {
            return alt;
        }
        suffix += 1;
    }
}

fn extract_class_label(record: &Value, paradigm: FinetuneParadigm) -> Option<String> {
    match paradigm {
        FinetuneParadigm::Router => record
            .get("label")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
        FinetuneParadigm::Kto => record
            .get("label")
            .and_then(Value::as_bool)
            .map(|b| b.to_string()),
        _ => None,
    }
}

fn messages_char_len(val: &Value) -> usize {
    let Some(arr) = val.get("messages").and_then(Value::as_array) else {
        return 0;
    };
    let mut total = 0usize;
    for msg in arr {
        match msg.get("content") {
            Some(Value::String(s)) => total += s.chars().count(),
            Some(Value::Array(parts)) => {
                for part in parts {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        total += text.chars().count();
                    }
                }
            }
            _ => {}
        }
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            if let Ok(s) = serde_json::to_string(tcs) {
                total += s.chars().count();
            }
        }
    }
    total
}

fn field_char_len(val: &Value, key: &str) -> usize {
    val.get(key)
        .and_then(Value::as_str)
        .map_or(0, |s| s.chars().count())
}

fn record_char_len(val: &Value, paradigm: FinetuneParadigm, fallback_serialized: &str) -> usize {
    let len = match paradigm {
        FinetuneParadigm::SftChatml
        | FinetuneParadigm::ToolCalling
        | FinetuneParadigm::VisionOcr => messages_char_len(val),
        FinetuneParadigm::SftSharegpt => val
            .get("conversations")
            .and_then(Value::as_array)
            .map_or(0, |turns| {
                turns
                    .iter()
                    .filter_map(|t| t.get("value").and_then(Value::as_str))
                    .map(|s| s.chars().count())
                    .sum()
            }),
        FinetuneParadigm::SftAlpaca => {
            field_char_len(val, "instruction")
                + field_char_len(val, "input")
                + field_char_len(val, "output")
        }
        FinetuneParadigm::SftCompletions | FinetuneParadigm::Kto => {
            field_char_len(val, "prompt") + field_char_len(val, "completion")
        }
        FinetuneParadigm::Dpo | FinetuneParadigm::Orpo | FinetuneParadigm::Simpo => {
            field_char_len(val, "prompt")
                + field_char_len(val, "chosen")
                + field_char_len(val, "rejected")
        }
        FinetuneParadigm::Grpo => {
            field_char_len(val, "prompt") + field_char_len(val, "ground_truth")
        }
        FinetuneParadigm::Cpt | FinetuneParadigm::Router | FinetuneParadigm::SpeechAsr => {
            field_char_len(val, "text")
        }
        FinetuneParadigm::Embeddings => {
            field_char_len(val, "query")
                + field_char_len(val, "positive")
                + field_char_len(val, "negative")
        }
    };
    if len > 0 {
        len
    } else {
        fallback_serialized.chars().count()
    }
}

fn percentile(sorted: &[usize], pct: f64) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (((sorted.len() - 1) as f64) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Run end-to-end post-processing on a JSONL dataset:
/// lossy line reading, paradigm validation/repair, optional canonical SHA-256 dedup,
/// optional class balancing (`Router` / `Kto`), length percentiles, atomic JSONL output,
/// and report persistence to `paths.reports / "postprocess_report.json"`.
pub fn run_postprocess(
    paths: &StorePaths,
    input_path: Option<&Path>,
    cfg: &PostprocessConfig,
) -> Result<PostprocessReport> {
    let resolved_input = match input_path {
        Some(p) => {
            if !p.is_file() {
                bail!("postprocess input file not found: {}", p.display());
            }
            p.to_path_buf()
        }
        None => match find_default_input_path(paths, cfg.paradigm) {
            Some(p) => p,
            None => bail!(
                "no train.jsonl input found for paradigm '{}'; checked {}, {}, {}",
                cfg.paradigm.as_str(),
                paths
                    .exports
                    .join(cfg.paradigm.as_str())
                    .join("train.jsonl")
                    .display(),
                paths.processed.join("train.jsonl").display(),
                paths.root.join("train.jsonl").display(),
            ),
        },
    };

    let output_path = resolve_output_path(paths, input_path, &resolved_input, cfg.paradigm);

    let file = File::open(&resolved_input).with_context(|| {
        format!(
            "failed to open postprocess input {}",
            resolved_input.display()
        )
    })?;
    let mut reader = BufReader::new(file);
    let mut raw_buf = Vec::new();

    let mut input_rows: usize = 0;
    let mut repaired_rows: usize = 0;
    let mut dropped_rows: usize = 0;
    let mut dedup_dropped: usize = 0;
    let mut errors_sample: Vec<String> = Vec::new();
    let mut seen_hashes: HashSet<[u8; 32]> = HashSet::new();
    let mut kept: Vec<(Value, String)> = Vec::new();
    let mut line_no: usize = 0;

    loop {
        raw_buf.clear();
        let bytes_read = reader
            .read_until(b'\n', &mut raw_buf)
            .with_context(|| format!("failed to read from {}", resolved_input.display()))?;
        if bytes_read == 0 {
            break;
        }
        line_no += 1;

        let line_cow = String::from_utf8_lossy(&raw_buf);
        let trimmed = line_cow.trim().trim_start_matches('\u{FEFF}').trim();
        if trimmed.is_empty() {
            continue;
        }

        input_rows += 1;

        let parsed: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                dropped_rows += 1;
                if errors_sample.len() < MAX_ERROR_SAMPLES {
                    errors_sample.push(format!("line {line_no}: invalid JSON: {err}"));
                }
                continue;
            }
        };

        let outcome = validators::validate_and_repair_record(parsed, cfg);
        let Some(clean_record) = outcome.record else {
            dropped_rows += 1;
            if errors_sample.len() < MAX_ERROR_SAMPLES {
                let msg = outcome
                    .error
                    .unwrap_or_else(|| "validation failed".to_string());
                errors_sample.push(format!("line {line_no}: {msg}"));
            }
            continue;
        };

        if outcome.repaired {
            repaired_rows += 1;
        }

        // serde_json::Map uses BTreeMap by default, so to_string produces canonical key-sorted JSON.
        let canonical = serde_json::to_string(&clean_record)
            .context("failed to serialize postprocessed JSON record")?;

        if cfg.dedup_post_export {
            let digest: [u8; 32] = Sha256::digest(canonical.as_bytes()).into();
            if !seen_hashes.insert(digest) {
                dedup_dropped += 1;
                continue;
            }
        }

        kept.push((clean_record, canonical));
    }

    if cfg.balance_classes
        && matches!(
            cfg.paradigm,
            FinetuneParadigm::Router | FinetuneParadigm::Kto
        )
    {
        let mut class_counts: HashMap<String, usize> = HashMap::new();
        for (rec, _) in &kept {
            if let Some(label) = extract_class_label(rec, cfg.paradigm) {
                *class_counts.entry(label).or_insert(0) += 1;
            }
        }
        let min_nonempty = if class_counts.len() >= 2 {
            class_counts.values().copied().filter(|&c| c > 0).min()
        } else {
            None
        };
        if let Some(min_nonempty) = min_nonempty {
            let cap = min_nonempty.max(10).saturating_mul(2);
            let mut emitted: HashMap<String, usize> = HashMap::with_capacity(class_counts.len());
            let mut balanced = Vec::with_capacity(kept.len());
            for item in kept {
                if let Some(label) = extract_class_label(&item.0, cfg.paradigm) {
                    let count = emitted.entry(label).or_insert(0);
                    if *count >= cap {
                        dropped_rows += 1;
                        continue;
                    }
                    *count += 1;
                }
                balanced.push(item);
            }
            kept = balanced;
        }
    }

    let mut lengths: Vec<usize> = kept
        .iter()
        .map(|(rec, serialized)| record_char_len(rec, cfg.paradigm, serialized))
        .collect();
    lengths.sort_unstable();
    let length_p50 = percentile(&lengths, 0.50);
    let length_p95 = percentile(&lengths, 0.95);

    let mut out_bytes = String::new();
    for (_, serialized) in &kept {
        out_bytes.push_str(serialized);
        out_bytes.push('\n');
    }
    atomic_write(&output_path, out_bytes.as_bytes()).with_context(|| {
        format!(
            "failed to write postprocessed dataset to {}",
            output_path.display()
        )
    })?;

    let report = PostprocessReport {
        input_rows,
        valid_rows: kept.len(),
        repaired_rows,
        dropped_rows,
        dedup_dropped,
        errors_sample,
        format_checked: cfg.paradigm.as_str().to_string(),
        chat_template: cfg.chat_template.clone(),
        length_p50,
        length_p95,
        output_path: output_path.display().to_string(),
        created_at: Utc::now().to_rfc3339(),
    };

    let report_path = paths.reports.join(REPORT_FILE);
    let report_bytes =
        serde_json::to_vec_pretty(&report).context("failed to serialize PostprocessReport")?;
    atomic_write(&report_path, &report_bytes).with_context(|| {
        format!(
            "failed to write postprocess report to {}",
            report_path.display()
        )
    })?;

    Ok(report)
}

/// Load the most recently saved [`PostprocessReport`] from `paths.reports / "postprocess_report.json"`.
pub fn load_latest_report(paths: &StorePaths) -> Option<PostprocessReport> {
    let path = paths.reports.join(REPORT_FILE);
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::tempdir;

    #[test]
    fn test_find_default_input_path_precedence() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        assert!(find_default_input_path(&paths, FinetuneParadigm::SftChatml).is_none());

        let root_train = paths.root.join("train.jsonl");
        fs::write(&root_train, "{}\n").unwrap();
        assert_eq!(
            find_default_input_path(&paths, FinetuneParadigm::SftChatml),
            Some(root_train)
        );

        let proc_train = paths.processed.join("train.jsonl");
        fs::write(&proc_train, "{}\n").unwrap();
        assert_eq!(
            find_default_input_path(&paths, FinetuneParadigm::SftChatml),
            Some(proc_train)
        );

        let export_train = paths.exports.join("sft_chatml").join("train.jsonl");
        fs::create_dir_all(export_train.parent().unwrap()).unwrap();
        fs::write(&export_train, "{}\n").unwrap();
        assert_eq!(
            find_default_input_path(&paths, FinetuneParadigm::SftChatml),
            Some(export_train)
        );
    }

    #[test]
    fn test_run_postprocess_validation_repair_dedup_and_percentiles() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let input_file = paths.exports.join("sft_chatml").join("train.jsonl");
        fs::create_dir_all(input_file.parent().unwrap()).unwrap();

        // Build input with valid, repairable, key-order duplicate, invalid JSON, bad schema, and lossy UTF-8 bytes.
        let mut raw_data = Vec::new();
        // 1. Clean short Thai+EN record
        raw_data.extend_from_slice(
            br#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]}"#,
        );
        raw_data.push(b'\n');
        // 2. Duplicate of #1 with reversed object key order (should be deduped via canonical SHA-256)
        raw_data.extend_from_slice(
            br#"{"messages":[{"content":"Hi","role":"user"},{"content":"Hello","role":"assistant"}]}"#,
        );
        raw_data.push(b'\n');
        // 3. Repairable record (artifact + unclosed fence + trailing user turn)
        raw_data.extend_from_slice(
            format!(
                "{}\n",
                json!({
                    "messages": [
                        {"role": "user", "content": "เขียนโค้ด Rust ให้หน่อย"},
                        {"role": "assistant", "content": "```rust\nfn main() {}<|im_end|>"},
                        {"role": "user", "content": "unanswered trailing turn"}
                    ]
                })
            )
            .as_bytes(),
        );
        // 4. Longer valid record to exercise p50/p95 spread
        let long_answer = ["คำอธิบายแบบละเอียดมากสำหรับภาษาไทย"; 8].join(" ");
        raw_data.extend_from_slice(
            format!(
                "{}\n",
                json!({
                    "messages": [
                        {"role": "user", "content": "อธิบายเรื่องนี้ให้ละเอียด"},
                        {"role": "assistant", "content": long_answer}
                    ]
                })
            )
            .as_bytes(),
        );
        // 5. Invalid JSON line
        raw_data.extend_from_slice(b"{not valid json\n");
        // 6. Invalid schema (bad role)
        raw_data.extend_from_slice(
            br#"{"messages":[{"role":"human","content":"Hi"},{"role":"assistant","content":"Yo"}]}"#,
        );
        raw_data.push(b'\n');
        // 7. Line containing invalid UTF-8 byte sequence (lossily replaced with U+FFFD, still valid JSON string)
        raw_data.extend_from_slice(br#"{"messages":[{"role":"user","content":"Test "#);
        raw_data.extend_from_slice(&[0xFF, 0xFE]);
        raw_data.extend_from_slice(br#""},{"role":"assistant","content":"Recovered ok"}]}"#);
        raw_data.push(b'\n');

        fs::write(input_file, raw_data).unwrap();

        let cfg = PostprocessConfig {
            paradigm: FinetuneParadigm::SftChatml,
            chat_template: "chatml".to_string(),
            dedup_post_export: true,
            repair_invalid: true,
            ..PostprocessConfig::default()
        };

        let report = run_postprocess(&paths, None, &cfg).unwrap();
        assert_eq!(report.input_rows, 7);
        assert_eq!(report.valid_rows, 4);
        assert_eq!(report.repaired_rows, 1);
        assert_eq!(report.dropped_rows, 2);
        assert_eq!(report.dedup_dropped, 1);
        assert_eq!(report.errors_sample.len(), 2);
        assert_eq!(report.format_checked, "sft_chatml");
        assert_eq!(report.chat_template, "chatml");
        assert!(report.length_p50 > 0);
        assert!(report.length_p95 >= report.length_p50);
        assert!(chrono::DateTime::parse_from_rfc3339(&report.created_at).is_ok());

        let expected_out = paths
            .exports
            .join("sft_chatml")
            .join("train_postprocessed.jsonl");
        assert_eq!(PathBuf::from(&report.output_path), expected_out);
        let out_text = fs::read_to_string(expected_out).unwrap();
        let out_lines: Vec<&str> = out_text.lines().collect();
        assert_eq!(out_lines.len(), 4);

        // Verify repaired record closed code fence, stripped artifact, and dropped trailing user turn.
        let repaired_val: Value = serde_json::from_str(out_lines[1]).unwrap();
        let msgs = repaired_val["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[1]["content"], "```rust\nfn main() {}\n```");

        // Verify persisted report loads cleanly
        let loaded = load_latest_report(&paths).expect("postprocess report should load");
        assert_eq!(loaded.valid_rows, 4);
        assert_eq!(loaded.dedup_dropped, 1);
        assert_eq!(loaded.length_p95, report.length_p95);
    }

    #[test]
    fn test_run_postprocess_empty_file_and_missing_input() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let cfg = PostprocessConfig::default();
        assert!(load_latest_report(&paths).is_none());
        assert!(run_postprocess(&paths, None, &cfg).is_err());

        let missing = dir.path().join("nope.jsonl");
        assert!(run_postprocess(&paths, Some(&missing), &cfg).is_err());

        let empty_file = dir.path().join("empty.jsonl");
        fs::write(&empty_file, "\n   \n").unwrap();
        let report = run_postprocess(&paths, Some(&empty_file), &cfg).unwrap();
        assert_eq!(report.input_rows, 0);
        assert_eq!(report.valid_rows, 0);
        assert_eq!(report.length_p50, 0);
        assert_eq!(report.length_p95, 0);
        assert_eq!(
            PathBuf::from(report.output_path),
            dir.path().join("empty_postprocessed.jsonl")
        );
    }

    #[test]
    fn test_run_postprocess_balance_classes_router_and_kto() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Router case 1: min_nonempty = 5 -> cap = 2 * max(5, 10) = 20
        let router_in = dir.path().join("router.jsonl");
        let mut lines = String::new();
        for i in 0..5 {
            lines.push_str(&format!(
                "{}\n",
                json!({"text": format!("minor query {i}"), "label": "minor"})
            ));
        }
        for i in 0..35 {
            lines.push_str(&format!(
                "{}\n",
                json!({"text": format!("major query {i}"), "label": "major"})
            ));
        }
        fs::write(&router_in, lines).unwrap();

        let router_cfg = PostprocessConfig {
            paradigm: FinetuneParadigm::Router,
            balance_classes: true,
            dedup_post_export: true,
            ..PostprocessConfig::default()
        };
        let router_report = run_postprocess(&paths, Some(&router_in), &router_cfg).unwrap();
        assert_eq!(router_report.input_rows, 40);
        assert_eq!(router_report.valid_rows, 25); // 5 minor + 20 major
        assert_eq!(router_report.dropped_rows, 15);

        let router_out = fs::read_to_string(router_report.output_path).unwrap();
        let mut counts: HashMap<String, usize> = HashMap::new();
        for line in router_out.lines() {
            let v: Value = serde_json::from_str(line).unwrap();
            *counts
                .entry(v["label"].as_str().unwrap().to_string())
                .or_insert(0) += 1;
        }
        assert_eq!(counts.get("minor"), Some(&5));
        assert_eq!(counts.get("major"), Some(&20));

        // Router case 2: min_nonempty = 12 -> cap = 2 * max(12, 10) = 24
        let router_in2 = dir.path().join("router2.jsonl");
        let mut lines2 = String::new();
        for i in 0..12 {
            lines2.push_str(&format!(
                "{}\n",
                json!({"text": format!("small class {i}"), "label": "small"})
            ));
        }
        for i in 0..40 {
            lines2.push_str(&format!(
                "{}\n",
                json!({"text": format!("large class {i}"), "label": "large"})
            ));
        }
        fs::write(&router_in2, lines2).unwrap();
        let router_report2 = run_postprocess(&paths, Some(&router_in2), &router_cfg).unwrap();
        assert_eq!(router_report2.valid_rows, 36); // 12 small + 24 large
        assert_eq!(router_report2.dropped_rows, 16);

        // KTO case: 4 true + 30 false -> cap = 2 * max(4, 10) = 20 -> 24 kept
        let kto_in = dir.path().join("kto.jsonl");
        let mut kto_lines = String::new();
        for i in 0..4 {
            kto_lines.push_str(&format!(
                "{}\n",
                json!({"prompt": format!("p{i}"), "completion": format!("good {i}"), "label": true})
            ));
        }
        for i in 0..30 {
            kto_lines.push_str(&format!(
                "{}\n",
                json!({"prompt": format!("q{i}"), "completion": format!("bad {i}"), "label": false})
            ));
        }
        fs::write(&kto_in, kto_lines).unwrap();

        let kto_cfg = PostprocessConfig {
            paradigm: FinetuneParadigm::Kto,
            balance_classes: true,
            dedup_post_export: true,
            ..PostprocessConfig::default()
        };
        let kto_report = run_postprocess(&paths, Some(&kto_in), &kto_cfg).unwrap();
        assert_eq!(kto_report.input_rows, 34);
        assert_eq!(kto_report.valid_rows, 24); // 4 true + 20 false
        assert_eq!(kto_report.dropped_rows, 10);
    }

    #[test]
    fn test_errors_sample_capped_at_25() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let bad_in = dir.path().join("bad.jsonl");
        let mut content = String::new();
        for i in 0..35 {
            content.push_str(&format!("{{\"text\":\"   \",\"idx\":{i}}}\n"));
        }
        fs::write(&bad_in, content).unwrap();

        let cfg = PostprocessConfig {
            paradigm: FinetuneParadigm::Cpt,
            ..PostprocessConfig::default()
        };
        let report = run_postprocess(&paths, Some(&bad_in), &cfg).unwrap();
        assert_eq!(report.input_rows, 35);
        assert_eq!(report.valid_rows, 0);
        assert_eq!(report.dropped_rows, 35);
        assert_eq!(report.errors_sample.len(), MAX_ERROR_SAMPLES);
    }

    #[test]
    fn test_run_postprocess_balance_classes_router_three_classes_and_single_class() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let router_cfg = PostprocessConfig {
            paradigm: FinetuneParadigm::Router,
            balance_classes: true,
            dedup_post_export: true,
            ..PostprocessConfig::default()
        };

        // 3 classes (easy=6, medium=18, hard=45) -> min=6 -> cap=2*max(6,10)=20 -> 6+18+20=44 kept
        let three_in = dir.path().join("router_three.jsonl");
        let mut lines = Vec::new();
        for i in 0..6 {
            lines.push(json!({"text": format!("easy task {i}"), "label": "easy"}).to_string());
        }
        for i in 0..18 {
            lines.push(json!({"text": format!("medium task {i}"), "label": "medium"}).to_string());
        }
        for i in 0..45 {
            lines.push(json!({"text": format!("hard task {i}"), "label": "hard"}).to_string());
        }
        fs::write(&three_in, format!("{}\n", lines.join("\n"))).unwrap();

        let report3 = run_postprocess(&paths, Some(&three_in), &router_cfg).unwrap();
        assert_eq!(report3.input_rows, 69);
        assert_eq!(report3.valid_rows, 44);
        assert_eq!(report3.dropped_rows, 25);

        let out3 = fs::read_to_string(&report3.output_path).unwrap();
        let mut counts3: HashMap<String, usize> = HashMap::new();
        for line in out3.lines() {
            let v: Value = serde_json::from_str(line).unwrap();
            *counts3
                .entry(v["label"].as_str().unwrap().to_string())
                .or_insert(0) += 1;
        }
        assert_eq!(counts3.get("easy"), Some(&6));
        assert_eq!(counts3.get("medium"), Some(&18));
        assert_eq!(counts3.get("hard"), Some(&20));

        // 3 classes with min > 10 (easy=12, medium=30, hard=50) -> cap=24 -> 12+24+24=60 kept
        let three_large_in = dir.path().join("router_three_large.jsonl");
        let mut large_lines = Vec::new();
        for i in 0..12 {
            large_lines.push(json!({"text": format!("easy lg {i}"), "label": "easy"}).to_string());
        }
        for i in 0..30 {
            large_lines
                .push(json!({"text": format!("medium lg {i}"), "label": "medium"}).to_string());
        }
        for i in 0..50 {
            large_lines.push(json!({"text": format!("hard lg {i}"), "label": "hard"}).to_string());
        }
        fs::write(&three_large_in, format!("{}\n", large_lines.join("\n"))).unwrap();

        let report3_lg = run_postprocess(&paths, Some(&three_large_in), &router_cfg).unwrap();
        assert_eq!(report3_lg.input_rows, 92);
        assert_eq!(report3_lg.valid_rows, 60);
        assert_eq!(report3_lg.dropped_rows, 32);

        // Single-class Router dataset (30 rows, and 1 row) must never panic or drop rows
        let single_many_in = dir.path().join("router_single_many.jsonl");
        let single_many_lines: Vec<String> = (0..30)
            .map(|i| json!({"text": format!("only easy {i}"), "label": "easy"}).to_string())
            .collect();
        fs::write(&single_many_in, format!("{}\n", single_many_lines.join("\n"))).unwrap();

        let single_many_report =
            run_postprocess(&paths, Some(&single_many_in), &router_cfg).unwrap();
        assert_eq!(single_many_report.input_rows, 30);
        assert_eq!(single_many_report.valid_rows, 30);
        assert_eq!(single_many_report.dropped_rows, 0);

        let single_one_in = dir.path().join("router_single_one.jsonl");
        fs::write(
            &single_one_in,
            format!("{}\n", json!({"text": "sole easy item", "label": "easy"})),
        )
        .unwrap();

        let single_one_report = run_postprocess(&paths, Some(&single_one_in), &router_cfg).unwrap();
        assert_eq!(single_one_report.input_rows, 1);
        assert_eq!(single_one_report.valid_rows, 1);
        assert_eq!(single_one_report.dropped_rows, 0);
    }

    #[test]
    fn test_run_postprocess_custom_input_path_never_clobbers_original() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let cfg = PostprocessConfig {
            paradigm: FinetuneParadigm::Cpt,
            ..PostprocessConfig::default()
        };

        // 1. Regular custom input path writes <stem>_postprocessed.jsonl and preserves input
        let custom_in = dir.path().join("custom_corpus.jsonl");
        let custom_raw = format!("{}\n", json!({"text": "Hello PanyaForge<|im_end|>"}));
        fs::write(&custom_in, &custom_raw).unwrap();

        let report = run_postprocess(&paths, Some(&custom_in), &cfg).unwrap();
        let expected_out = dir.path().join("custom_corpus_postprocessed.jsonl");
        assert_eq!(PathBuf::from(&report.output_path), expected_out);
        assert_eq!(fs::read_to_string(&custom_in).unwrap(), custom_raw);
        assert_eq!(report.valid_rows, 1);
        assert_eq!(report.repaired_rows, 1);

        // 2. Input filename already ending in `_postprocessed` still writes a distinct file
        let already_pp = dir.path().join("train_postprocessed.jsonl");
        let already_raw = format!("{}\n", json!({"text": "Already named<|eot_id|>"}));
        fs::write(&already_pp, &already_raw).unwrap();

        let report2 = run_postprocess(&paths, Some(&already_pp), &cfg).unwrap();
        let out_path2 = PathBuf::from(&report2.output_path);
        assert_ne!(out_path2, already_pp);
        assert_eq!(
            out_path2,
            dir.path().join("train_postprocessed_postprocessed.jsonl")
        );
        // Original input file content must remain completely untouched
        assert_eq!(fs::read_to_string(&already_pp).unwrap(), already_raw);
        let cleaned_val: Value =
            serde_json::from_str(fs::read_to_string(&out_path2).unwrap().trim()).unwrap();
        assert_eq!(cleaned_val["text"], "Already named");

        // 3. Symlink input whose target IS `<stem>_postprocessed.jsonl` falls back to `_2`
        #[cfg(unix)]
        {
            let target_file = dir.path().join("alias_postprocessed.jsonl");
            let target_raw = format!("{}\n", json!({"text": "Via symlink<|endoftext|>"}));
            fs::write(&target_file, &target_raw).unwrap();
            let symlink_in = dir.path().join("alias.jsonl");
            std::os::unix::fs::symlink(&target_file, &symlink_in).unwrap();

            let report3 = run_postprocess(&paths, Some(&symlink_in), &cfg).unwrap();
            let out_path3 = PathBuf::from(&report3.output_path);
            assert_eq!(out_path3, dir.path().join("alias_postprocessed_2.jsonl"));
            assert_eq!(fs::read_to_string(&target_file).unwrap(), target_raw);
            let cleaned3: Value =
                serde_json::from_str(fs::read_to_string(&out_path3).unwrap().trim()).unwrap();
            assert_eq!(cleaned3["text"], "Via symlink");
        }
    }

    #[test]
    fn test_run_postprocess_dpo_end_to_end() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let input_file = paths.exports.join("dpo").join("train.jsonl");
        fs::create_dir_all(input_file.parent().unwrap()).unwrap();

        let raw_lines = [
            // 1. Clean DPO preference pair
            r#"{"prompt":"Explain ownership in Rust","chosen":"Each value has a single owner and is dropped when the owner goes out of scope.","rejected":"Rust uses a garbage collector."}"#.to_string(),
            // 2. Canonical duplicate of #1 with different key ordering (must be deduped)
            r#"{"rejected":"Rust uses a garbage collector.","chosen":"Each value has a single owner and is dropped when the owner goes out of scope.","prompt":"Explain ownership in Rust"}"#.to_string(),
            // 3. Repairable record (unclosed fence + trailing artifact)
            json!({
                "prompt": "Write a hello world in Rust",
                "chosen": "```rust\nfn main() { println!(\"hi\"); }<|im_end|>",
                "rejected": "print('hi')"
            })
            .to_string(),
            // 4. Invalid: chosen == rejected after artifact stripping
            json!({
                "prompt": "Greet the user",
                "chosen": "Sawasdee<|im_end|>",
                "rejected": "  Sawasdee  "
            })
            .to_string(),
            // 5. Invalid: missing rejected
            json!({
                "prompt": "Incomplete pair",
                "chosen": "Only chosen is provided"
            })
            .to_string(),
        ];
        fs::write(&input_file, format!("{}\n", raw_lines.join("\n"))).unwrap();

        let cfg = PostprocessConfig {
            paradigm: FinetuneParadigm::Dpo,
            dedup_post_export: true,
            repair_invalid: true,
            ..PostprocessConfig::default()
        };

        let report = run_postprocess(&paths, None, &cfg).unwrap();
        assert_eq!(report.input_rows, 5);
        assert_eq!(report.valid_rows, 2);
        assert_eq!(report.repaired_rows, 1);
        assert_eq!(report.dropped_rows, 2);
        assert_eq!(report.dedup_dropped, 1);
        assert_eq!(report.format_checked, "dpo");
        assert!(report.length_p50 > 0);
        assert!(report.length_p95 >= report.length_p50);
        assert_eq!(report.errors_sample.len(), 2);
        assert!(report.errors_sample.iter().any(|e| e.contains("differ")));

        let out_text = fs::read_to_string(&report.output_path).unwrap();
        let out_lines: Vec<&str> = out_text.lines().collect();
        assert_eq!(out_lines.len(), 2);
        let repaired: Value = serde_json::from_str(out_lines[1]).unwrap();
        assert_eq!(
            repaired["chosen"],
            "```rust\nfn main() { println!(\"hi\"); }\n```"
        );

        let loaded = load_latest_report(&paths).expect("dpo report should persist");
        assert_eq!(loaded.format_checked, "dpo");
        assert_eq!(loaded.valid_rows, 2);
    }

    #[test]
    fn test_run_postprocess_grpo_end_to_end() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let input_file = dir.path().join("grpo_train.jsonl");
        let raw_lines = [
            // 1. Clean math verifier record
            r#"{"prompt":"Compute 13 * 7","ground_truth":"91","verifier":"math"}"#.to_string(),
            // 2. Canonical duplicate of #1 with reordered keys
            r#"{"verifier":"math","ground_truth":"91","prompt":"Compute 13 * 7"}"#.to_string(),
            // 3. Repairable: missing verifier defaults to "exact" + trailing artifact stripped
            json!({
                "prompt": "Capital of Thailand?",
                "ground_truth": "Bangkok</s>"
            })
            .to_string(),
            // 4. Repairable: uppercase/padded verifier normalized to "code"
            json!({
                "prompt": "Return sum of a and b",
                "ground_truth": "def add(a, b): return a + b",
                "verifier": "  CODE  "
            })
            .to_string(),
            // 5. Invalid: unsupported verifier
            json!({
                "prompt": "Rate this poem",
                "ground_truth": "Great",
                "verifier": "llm_judge"
            })
            .to_string(),
            // 6. Invalid: empty ground_truth
            json!({
                "prompt": "Empty answer",
                "ground_truth": "   ",
                "verifier": "exact"
            })
            .to_string(),
        ];
        fs::write(&input_file, format!("{}\n", raw_lines.join("\n"))).unwrap();

        let cfg = PostprocessConfig {
            paradigm: FinetuneParadigm::Grpo,
            dedup_post_export: true,
            repair_invalid: true,
            ..PostprocessConfig::default()
        };

        let report = run_postprocess(&paths, Some(&input_file), &cfg).unwrap();
        assert_eq!(report.input_rows, 6);
        assert_eq!(report.valid_rows, 3);
        assert_eq!(report.repaired_rows, 2);
        assert_eq!(report.dropped_rows, 2);
        assert_eq!(report.dedup_dropped, 1);
        assert_eq!(report.format_checked, "grpo");
        assert!(report.length_p50 > 0);
        assert!(report.length_p95 >= report.length_p50);
        assert_eq!(
            PathBuf::from(&report.output_path),
            dir.path().join("grpo_train_postprocessed.jsonl")
        );

        let out_text = fs::read_to_string(&report.output_path).unwrap();
        let parsed: Vec<Value> = out_text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0]["verifier"], "math");
        assert_eq!(parsed[1]["verifier"], "exact");
        assert_eq!(parsed[1]["ground_truth"], "Bangkok");
        assert_eq!(parsed[2]["verifier"], "code");

        let loaded = load_latest_report(&paths).expect("grpo report should persist");
        assert_eq!(loaded.format_checked, "grpo");
        assert_eq!(loaded.valid_rows, 3);
    }

    #[test]
    fn test_run_postprocess_vision_ocr_end_to_end() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let input_file = dir.path().join("vision_ocr.jsonl");
        let raw_lines = [
            // 1. Clean string-content VisionOcr record
            r#"{"images":["ocr/receipt_01.png"],"messages":[{"role":"user","content":"Transcribe receipt"},{"role":"assistant","content":"รวม 250 บาท"}]}"#.to_string(),
            // 2. Canonical duplicate of #1 with reordered keys
            r#"{"messages":[{"content":"Transcribe receipt","role":"user"},{"content":"รวม 250 บาท","role":"assistant"}],"images":["ocr/receipt_01.png"]}"#.to_string(),
            // 3. Repairable multimodal record: special tokens stripped + trailing unanswered user turn removed
            json!({
                "images": ["ocr/receipt_02.png"],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "image_url", "image_url": {"url": "file:///ocr/receipt_02.png"}},
                            {"type": "text", "text": "อ่านข้อความในใบเสร็จ<|im_end|>"}
                        ]
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "ยอดสุทธิ 480.00 บาท<|eot_id|>"}
                        ]
                    },
                    {
                        "role": "user",
                        "content": "Trailing unanswered follow-up"
                    }
                ]
            })
            .to_string(),
            // 4. Invalid: empty images array
            json!({
                "images": [],
                "messages": [
                    {"role": "user", "content": "OCR this"},
                    {"role": "assistant", "content": "Text"}
                ]
            })
            .to_string(),
            // 5. Invalid: malformed image_url block
            json!({
                "images": ["ocr/receipt_03.png"],
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "   "}}]
                    },
                    {"role": "assistant", "content": "Text"}
                ]
            })
            .to_string(),
        ];
        fs::write(&input_file, format!("{}\n", raw_lines.join("\n"))).unwrap();

        let cfg = PostprocessConfig {
            paradigm: FinetuneParadigm::VisionOcr,
            dedup_post_export: true,
            repair_invalid: true,
            ..PostprocessConfig::default()
        };

        let report = run_postprocess(&paths, Some(&input_file), &cfg).unwrap();
        assert_eq!(report.input_rows, 5);
        assert_eq!(report.valid_rows, 2);
        assert_eq!(report.repaired_rows, 1);
        assert_eq!(report.dropped_rows, 2);
        assert_eq!(report.dedup_dropped, 1);
        assert_eq!(report.format_checked, "vision_ocr");
        assert!(report.length_p50 > 0);
        assert!(report.length_p95 >= report.length_p50);
        assert_eq!(
            PathBuf::from(&report.output_path),
            dir.path().join("vision_ocr_postprocessed.jsonl")
        );

        let out_text = fs::read_to_string(&report.output_path).unwrap();
        let parsed: Vec<Value> = out_text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(parsed.len(), 2);
        let mm_msgs = parsed[1]["messages"].as_array().unwrap();
        assert_eq!(mm_msgs.len(), 2);
        assert_eq!(mm_msgs[0]["content"][2]["text"], "อ่านข้อความในใบเสร็จ");
        assert_eq!(mm_msgs[1]["content"][0]["text"], "ยอดสุทธิ 480.00 บาท");

        let loaded = load_latest_report(&paths).expect("vision_ocr report should persist");
        assert_eq!(loaded.format_checked, "vision_ocr");
        assert_eq!(loaded.valid_rows, 2);
    }
}
