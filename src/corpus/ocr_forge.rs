//! Pure-Rust planner, safe staging inspector, and store importer for the
//! upstream Python Corpus Factory & Thai OCR Forge tools (`factory.py`,
//! `corpus_factory.py`, `bulk_harvester.py`, `thai_ocr_forge.py`,
//! `self_improver.py`, `continuous_runner.py`).
//!
//! Safety guarantees:
//! - Never spawns subprocesses or performs network I/O directly; it only
//!   detects tool presence, builds validated execution plans, inspects
//!   local OCR staging directories, and imports staged OCR JSONL into the local store.
//! - Enforces the repository rule ("Nothing leaves the machine without `--yes`"):
//!   outbound network actions (`Scrape`, `Harvest`, `ThaiOcr`, `Evolve`) require
//!   `yes_confirmed = true`; otherwise a dry-run preview plan with an empty
//!   executable `command` and explicit EN/TH warnings is returned.
//! - Rejects NUL bytes and control characters in path arguments.
//! - Walks OCR staging directories with a bounded depth (`<= 8` for inspection,
//!   `<= 6` for store import) and never follows symbolic links.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Component, Path};

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

use crate::config::{atomic_write, StorePaths};
use crate::media::split_priority;
use crate::redact::redact;
use crate::types::OcrRecord;

/// Minimum allowed synthetic Thai OCR image count per run.
pub const MIN_SYNTH_COUNT: usize = 1;
/// Maximum allowed synthetic Thai OCR image count per run.
pub const MAX_SYNTH_COUNT: usize = 50_000;
/// Default synthetic Thai OCR image count (matches `factory.py thai-ocr`).
pub const DEFAULT_SYNTH_COUNT: usize = 300;

/// Minimum allowed rows harvested per dataset per run.
pub const MIN_ROWS_PER_DATASET: usize = 1;
/// Maximum allowed rows harvested per dataset per run.
pub const MAX_ROWS_PER_DATASET: usize = 10_000;
/// Default rows harvested per dataset (matches `factory.py harvest`).
pub const DEFAULT_ROWS_PER_DATASET: usize = 250;

/// Maximum directory walk depth when inspecting an OCR staging directory.
pub const MAX_INSPECT_DEPTH: usize = 8;
/// Maximum directory walk depth when importing staged OCR JSONL files.
pub const MAX_IMPORT_DEPTH: usize = 6;
/// Minimum allowed row cap when importing staged OCR JSONL records.
pub const MIN_IMPORT_ROWS: usize = 1;
/// Maximum allowed row cap when importing staged OCR JSONL records.
pub const MAX_IMPORT_ROWS: usize = 50_000;

const OCR_FORGE_IMPORT_FILENAME: &str = "ocr_forge_imported.jsonl";

/// Upstream Python Corpus Factory / Thai OCR Forge CLI actions exposed via `factory.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorpusToolAction {
    /// `factory.py scrape` — deduplicated, license-gated RAG/SFT scraping round.
    Scrape,
    /// `factory.py harvest` — bulk verified dataset row & threat-intel harvesting.
    Harvest,
    /// `factory.py thai-ocr` — real Thai OCR shard download + CC0 CoreText synthetic forge.
    ThaiOcr,
    /// `factory.py distillation` — local Open-Weight Model Distillation & Synthetic Data Rights audit export.
    DistillationAudit,
    /// `factory.py catalog-sync` — local export of catalog manifests into `<repo_dir>/catalog/`.
    CatalogSync,
    /// `factory.py evolve` — query self-evolution, HF org sibling scouting, and mega telemetry.
    Evolve,
}

impl CorpusToolAction {
    /// Exact `factory.py` subcommand token for this action.
    pub const fn subcommand(self) -> &'static str {
        match self {
            Self::Scrape => "scrape",
            Self::Harvest => "harvest",
            Self::ThaiOcr => "thai-ocr",
            Self::DistillationAudit => "distillation",
            Self::CatalogSync => "catalog-sync",
            Self::Evolve => "evolve",
        }
    }

    /// Whether executing this action performs outbound network requests.
    ///
    /// - `Scrape`, `Harvest`, `ThaiOcr` (downloads real HF OCR shards), and `Evolve`
    ///   (runs HF sibling org discovery via `self_improver.run_self_evolution`) all
    ///   initiate outbound network traffic and therefore require explicit `--yes`.
    /// - `DistillationAudit` and `CatalogSync` operate solely on local disk state.
    pub const fn requires_network(self) -> bool {
        matches!(
            self,
            Self::Scrape | Self::Harvest | Self::ThaiOcr | Self::Evolve
        )
    }

    /// Upstream Python script filenames required inside `repo_dir` for this action.
    pub const fn required_scripts(self) -> &'static [&'static str] {
        match self {
            Self::Scrape | Self::DistillationAudit | Self::CatalogSync => {
                &["factory.py", "corpus_factory.py"]
            }
            Self::Harvest => &["factory.py", "corpus_factory.py", "bulk_harvester.py"],
            Self::ThaiOcr => &["factory.py", "corpus_factory.py", "thai_ocr_forge.py"],
            Self::Evolve => &["factory.py", "corpus_factory.py", "self_improver.py"],
        }
    }

    /// All supported actions in canonical order.
    pub const ALL: [Self; 6] = [
        Self::Scrape,
        Self::Harvest,
        Self::ThaiOcr,
        Self::DistillationAudit,
        Self::CatalogSync,
        Self::Evolve,
    ];
}

/// Safe, validated execution plan (or dry-run preview) for an upstream corpus tool run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusRunPlan {
    pub action: CorpusToolAction,
    pub script_available: bool,
    pub requires_network: bool,
    pub requires_explicit_yes: bool,
    pub command: Vec<String>,
    pub working_dir: String,
    pub notes_en: String,
    pub notes_th: String,
}

/// Detect which upstream Python Corpus Factory & Thai OCR Forge scripts and
/// companion directories exist inside `repo_dir`.
pub fn detect_corpus_tools(repo_dir: &Path) -> Value {
    let factory_py = repo_dir.join("factory.py").is_file();
    let corpus_factory_py = repo_dir.join("corpus_factory.py").is_file();
    let bulk_harvester_py = repo_dir.join("bulk_harvester.py").is_file();
    let thai_ocr_forge_py = repo_dir.join("thai_ocr_forge.py").is_file();
    let self_improver_py = repo_dir.join("self_improver.py").is_file();
    let continuous_runner_py = repo_dir.join("continuous_runner.py").is_file();
    let catalog_dir = repo_dir.join("catalog").is_dir();
    let queries_dir = repo_dir.join("queries").is_dir();

    let available_actions: Vec<CorpusToolAction> = CorpusToolAction::ALL
        .iter()
        .copied()
        .filter(|action| scripts_available_for(repo_dir, *action))
        .collect();

    let all_present = factory_py
        && corpus_factory_py
        && bulk_harvester_py
        && thai_ocr_forge_py
        && self_improver_py
        && continuous_runner_py
        && catalog_dir
        && queries_dir;

    json!({
        "repo_dir": repo_dir.display().to_string(),
        "factory_py": factory_py,
        "corpus_factory_py": corpus_factory_py,
        "bulk_harvester_py": bulk_harvester_py,
        "thai_ocr_forge_py": thai_ocr_forge_py,
        "self_improver_py": self_improver_py,
        "continuous_runner_py": continuous_runner_py,
        "catalog_dir": catalog_dir,
        "queries_dir": queries_dir,
        "available_actions": available_actions,
        "all_present": all_present,
    })
}

/// Build a safe execution plan (or dry-run preview) for an upstream Python
/// corpus/OCR tool action via `factory.py`.
///
/// - Rejects NUL bytes and control characters in `repo_dir` and `staging_dir`.
/// - Clamps `synth_count` to `1..=50_000` (default `300`) and
///   `rows_per_dataset` to `1..=10_000` (default `250`).
/// - Enforces `CLAUDE.md`'s safety rule: outbound network actions set
///   `requires_network = true` and `requires_explicit_yes = true`, and when
///   `!yes_confirmed` return a dry-run preview plan with an empty `command`
///   and clear EN/TH warnings showing the previewed command.
pub fn build_corpus_run_plan(
    repo_dir: &Path,
    action: CorpusToolAction,
    staging_dir: Option<&Path>,
    synth_count: Option<usize>,
    rows_per_dataset: Option<usize>,
    yes_confirmed: bool,
) -> Result<CorpusRunPlan> {
    let working_dir = validate_safe_path(repo_dir, "repo_dir")?;
    let safe_staging = match staging_dir {
        Some(dir) => Some(validate_safe_path(dir, "staging_dir")?),
        None => None,
    };

    let script_available = scripts_available_for(repo_dir, action);
    let requires_network = action.requires_network();
    let requires_explicit_yes = requires_network;

    let mut planned_argv = vec![
        "python3".to_string(),
        "factory.py".to_string(),
        action.subcommand().to_string(),
    ];

    if let Some(staging) = safe_staging {
        planned_argv.push("--staging-dir".to_string());
        planned_argv.push(staging);
    }

    match action {
        CorpusToolAction::Scrape | CorpusToolAction::DistillationAudit => {}
        CorpusToolAction::Harvest => {
            let clamped_rows = rows_per_dataset
                .unwrap_or(DEFAULT_ROWS_PER_DATASET)
                .clamp(MIN_ROWS_PER_DATASET, MAX_ROWS_PER_DATASET);
            planned_argv.push("--rows-per-dataset".to_string());
            planned_argv.push(clamped_rows.to_string());
        }
        CorpusToolAction::ThaiOcr => {
            let clamped_synth = synth_count
                .unwrap_or(DEFAULT_SYNTH_COUNT)
                .clamp(MIN_SYNTH_COUNT, MAX_SYNTH_COUNT);
            planned_argv.push("--synth-count".to_string());
            planned_argv.push(clamped_synth.to_string());
        }
        CorpusToolAction::CatalogSync | CorpusToolAction::Evolve => {
            planned_argv.push("--repo-dir".to_string());
            planned_argv.push(working_dir.clone());
        }
    }

    let sub = action.subcommand();
    let preview_str = format_command_preview(&planned_argv);
    let missing_scripts = missing_scripts_for(repo_dir, action);
    let missing_en = if missing_scripts.is_empty() {
        String::new()
    } else {
        format!(
            " Missing required script(s) in repo_dir: {}.",
            missing_scripts.join(", ")
        )
    };
    let missing_th = if missing_scripts.is_empty() {
        String::new()
    } else {
        format!(
            " ไม่พบสคริปต์ที่จำเป็นใน repo_dir: {}",
            missing_scripts.join(", ")
        )
    };

    if requires_explicit_yes && !yes_confirmed {
        let notes_en = format!(
            "DRY-RUN PREVIEW ONLY: `{sub}` performs outbound network activity. \
             Per project safety policy, nothing leaves this machine without explicit `--yes` confirmation. \
             Re-run with `yes_confirmed = true` (`--yes`) to arm execution. Planned command: `{preview_str}`.{missing_en}"
        );
        let notes_th = format!(
            "โหมดพรีวิวเท่านั้น (DRY-RUN): คำสั่ง `{sub}` มีการเชื่อมต่อเครือข่ายภายนอก \
             ตามนโยบายความปลอดภัยจะไม่มีข้อมูลออกจากเครื่องหากไม่ยืนยันด้วย `--yes` \
             กรุณารันอีกครั้งพร้อม `--yes` เพื่อยืนยันการทำงาน คำสั่งที่วางแผนไว้: `{preview_str}`{missing_th}"
        );
        return Ok(CorpusRunPlan {
            action,
            script_available,
            requires_network,
            requires_explicit_yes,
            command: Vec::new(),
            working_dir,
            notes_en,
            notes_th,
        });
    }

    let (notes_en, notes_th) = if requires_network {
        (
            format!(
                "Confirmed with `--yes`: ready to execute `{sub}` (outbound network enabled).{missing_en}"
            ),
            format!(
                "ยืนยันด้วย `--yes` แล้ว: พร้อมรันคำสั่ง `{sub}` (อนุญาตการเชื่อมต่อเครือข่ายภายนอก){missing_th}"
            ),
        )
    } else {
        (
            format!(
                "Local offline action `{sub}`: operates only on local staging/repository files without outbound network access.{missing_en}"
            ),
            format!(
                "คำสั่งแบบออฟไลน์ภายในเครื่อง `{sub}`: ทำงานกับไฟล์ในเครื่องเท่านั้นโดยไม่เชื่อมต่อเครือข่ายภายนอก{missing_th}"
            ),
        )
    };

    Ok(CorpusRunPlan {
        action,
        script_available,
        requires_network,
        requires_explicit_yes,
        command: planned_argv,
        working_dir,
        notes_en,
        notes_th,
    })
}

/// Safely inspect JSONL row counts and image file counts inside an OCR staging
/// directory.
///
/// Safety bounds:
/// - Rejects NUL bytes and control characters in `staging_dir`.
/// - Refuses to traverse if `staging_dir` itself is a symbolic link or a non-directory file.
/// - Bounded walk depth (`<= MAX_INSPECT_DEPTH`, i.e. 8) and never follows symlinks.
pub fn inspect_ocr_staging(staging_dir: &Path) -> Result<Value> {
    let safe_dir = validate_safe_path(staging_dir, "staging_dir")?;

    let meta = match fs::symlink_metadata(staging_dir) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(json!({
                "staging_dir": safe_dir,
                "exists": false,
                "max_depth": MAX_INSPECT_DEPTH,
                "jsonl_files": 0,
                "jsonl_rows": 0,
                "image_files": 0,
                "image_counts_by_ext": {},
                "jsonl_file_rows": {},
                "ocr_real_commercial_rows": 0,
                "ocr_synthetic_cc0_rows": 0,
                "ocr_eval_sharealike_rows": 0,
                "finetune_thai_ocr_rows": 0,
                "symlinks_skipped": 0,
                "unreadable_entries": 0,
            }));
        }
        Err(err) => {
            return Err(anyhow!(
                "failed to inspect staging_dir `{safe_dir}`: {err}"
            ));
        }
    };

    if meta.file_type().is_symlink() {
        bail!("staging_dir `{safe_dir}` must not be a symbolic link");
    }
    if !meta.file_type().is_dir() {
        bail!("staging_dir `{safe_dir}` is not a directory");
    }

    let mut jsonl_files: usize = 0;
    let mut jsonl_rows: u64 = 0;
    let mut image_files: u64 = 0;
    let mut image_counts_by_ext: BTreeMap<String, u64> = BTreeMap::new();
    let mut jsonl_file_rows: BTreeMap<String, u64> = BTreeMap::new();
    let mut ocr_real_commercial_rows: u64 = 0;
    let mut ocr_synthetic_cc0_rows: u64 = 0;
    let mut ocr_eval_sharealike_rows: u64 = 0;
    let mut finetune_thai_ocr_rows: u64 = 0;
    let mut symlinks_skipped: u64 = 0;
    let mut unreadable_entries: u64 = 0;

    for entry_res in WalkDir::new(staging_dir)
        .max_depth(MAX_INSPECT_DEPTH)
        .follow_links(false)
    {
        let entry = match entry_res {
            Ok(e) => e,
            Err(_) => {
                unreadable_entries += 1;
                continue;
            }
        };

        if entry.depth() == 0 {
            continue;
        }

        if entry.path_is_symlink() {
            symlinks_skipped += 1;
            continue;
        }

        if !entry.file_type().is_file() {
            continue;
        }

        let path = entry.path();
        let ext = match path.extension().and_then(|e| e.to_str()) {
            Some(e) => e.to_ascii_lowercase(),
            None => continue,
        };

        if ext == "jsonl" {
            match count_non_empty_lines(path) {
                Ok(rows) => {
                    jsonl_files += 1;
                    jsonl_rows += rows;
                    let rel = rel_unix_path(staging_dir, path);
                    if rel.starts_with("ocr_images/real_commercial/") {
                        ocr_real_commercial_rows += rows;
                    } else if rel.starts_with("ocr_images/synthetic_thai_cc0/") {
                        ocr_synthetic_cc0_rows += rows;
                    } else if rel.starts_with("ocr_images/eval_sharealike/") {
                        ocr_eval_sharealike_rows += rows;
                    } else if rel.starts_with("finetune/thai_ocr/") {
                        finetune_thai_ocr_rows += rows;
                    }
                    jsonl_file_rows.insert(rel, rows);
                }
                Err(_) => {
                    unreadable_entries += 1;
                }
            }
        } else if is_image_extension(&ext) {
            image_files += 1;
            *image_counts_by_ext.entry(ext).or_insert(0) += 1;
        }
    }

    Ok(json!({
        "staging_dir": safe_dir,
        "exists": true,
        "max_depth": MAX_INSPECT_DEPTH,
        "jsonl_files": jsonl_files,
        "jsonl_rows": jsonl_rows,
        "image_files": image_files,
        "image_counts_by_ext": image_counts_by_ext,
        "jsonl_file_rows": jsonl_file_rows,
        "ocr_real_commercial_rows": ocr_real_commercial_rows,
        "ocr_synthetic_cc0_rows": ocr_synthetic_cc0_rows,
        "ocr_eval_sharealike_rows": ocr_eval_sharealike_rows,
        "finetune_thai_ocr_rows": finetune_thai_ocr_rows,
        "symlinks_skipped": symlinks_skipped,
        "unreadable_entries": unreadable_entries,
    }))
}

/// Summary report produced after importing staged Thai OCR JSONL records into the store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrForgeImportReport {
    pub imported_rows: usize,
    pub skipped_rows: usize,
    pub train_rows: usize,
    pub val_rows: usize,
    pub test_rows: usize,
    pub output_file: String,
}

/// Import staged Thai OCR JSONL records from `staging_dir` into the PanyaForge OCR store
/// at `<paths.ocr>/ocr_forge_imported.jsonl` in [`OcrRecord`] format compatible with
/// [`crate::media::load_all_ocr`] and [`crate::finetune::specialized::format_vision_ocr`].
///
/// Safety & holdout invariants:
/// - Rejects NUL bytes, control characters, symlinks, and non-directory paths for `staging_dir`.
/// - Clamps `max_rows` to `1..=50_000`.
/// - Walks `staging_dir` up to depth `6` without following symbolic links.
/// - Rejects image paths containing `..` traversal segments, NUL bytes, or control characters.
/// - Preserves holdout isolation: `split` defaults deterministically to `"train"`, and
///   `"test"` is NEVER downgraded into `"train"` or `"val"`.
/// - Redacts secrets via [`crate::redact::redact`], deduplicates by `(image, text)` SHA-256,
///   and writes the output JSONL atomically via [`crate::config::atomic_write`].
pub fn import_staged_thai_ocr_into_store(
    staging_dir: &Path,
    paths: &StorePaths,
    max_rows: usize,
) -> Result<OcrForgeImportReport> {
    let safe_dir = validate_safe_path(staging_dir, "staging_dir")?;

    let meta = fs::symlink_metadata(staging_dir)
        .map_err(|err| anyhow!("failed to inspect staging_dir `{safe_dir}`: {err}"))?;
    if meta.file_type().is_symlink() {
        bail!("staging_dir `{safe_dir}` must not be a symbolic link");
    }
    if !meta.file_type().is_dir() {
        bail!("staging_dir `{safe_dir}` is not a directory");
    }

    let row_limit = max_rows.clamp(MIN_IMPORT_ROWS, MAX_IMPORT_ROWS);

    let mut records: Vec<OcrRecord> = Vec::new();
    let mut seen: HashMap<[u8; 32], usize> = HashMap::new();
    let mut skipped_rows: usize = 0;

    for entry_res in WalkDir::new(staging_dir)
        .max_depth(MAX_IMPORT_DEPTH)
        .follow_links(false)
        .sort_by_file_name()
    {
        let Ok(entry) = entry_res else {
            continue;
        };

        if entry.depth() == 0 || entry.path_is_symlink() || !entry.file_type().is_file() {
            continue;
        }

        let path = entry.path();
        let is_jsonl = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));
        if !is_jsonl {
            continue;
        }

        let Ok(file) = File::open(path) else {
            continue;
        };

        let rel = path.strip_prefix(staging_dir).unwrap_or(path);
        let rel_unix = rel_unix_path(staging_dir, path);

        for line_res in BufReader::new(file).lines() {
            let Ok(line) = line_res else {
                skipped_rows += 1;
                continue;
            };
            let trimmed = line.trim().trim_start_matches('\u{feff}').trim();
            if trimmed.is_empty() {
                continue;
            }

            let val = match serde_json::from_str::<Value>(trimmed) {
                Ok(v @ Value::Object(_)) => v,
                _ => {
                    skipped_rows += 1;
                    continue;
                }
            };

            let Some(raw_text) =
                first_non_empty_str(&val, &["text", "ground_truth", "transcription", "label"])
            else {
                skipped_rows += 1;
                continue;
            };

            let Some(raw_image) = first_non_empty_str(&val, &["image", "image_path"]) else {
                skipped_rows += 1;
                continue;
            };
            let Some(image) = validate_image_path(raw_image) else {
                skipped_rows += 1;
                continue;
            };

            let redacted_text = redact(raw_text);
            let text = redacted_text.trim().to_string();
            if text.is_empty() {
                skipped_rows += 1;
                continue;
            }

            let split = resolve_import_split(rel, val.get("split").and_then(Value::as_str));
            let dedup_key = ocr_dedup_hash(&image, &text);

            if let Some(&existing_idx) = seen.get(&dedup_key) {
                if split_priority(split) > split_priority(&records[existing_idx].split) {
                    records[existing_idx].split = split.to_string();
                }
                skipped_rows += 1;
                continue;
            }

            if records.len() >= row_limit {
                skipped_rows += 1;
                continue;
            }

            let source = first_non_empty_str(&val, &["source", "dataset"])
                .map(redact)
                .unwrap_or_else(|| format!("ocr_forge:{rel_unix}"));

            seen.insert(dedup_key, records.len());
            records.push(OcrRecord {
                image,
                text,
                source,
                split: split.to_string(),
            });
        }
    }

    // Ensure no image present in a higher-priority split (`test` > `val` > `train`)
    // can ever leak into a lower-priority split across differing transcripts.
    let mut image_splits: HashMap<String, &'static str> = HashMap::new();
    for rec in &records {
        let split_str = canonical_split(&rec.split);
        image_splits
            .entry(rec.image.clone())
            .and_modify(|existing| {
                if split_priority(split_str) > split_priority(existing) {
                    *existing = split_str;
                }
            })
            .or_insert(split_str);
    }
    for rec in &mut records {
        if let Some(&best) = image_splits
            .get(&rec.image)
            .filter(|&&best| split_priority(best) > split_priority(&rec.split))
        {
            rec.split = best.to_string();
        }
    }

    let output_path = paths.ocr.join(OCR_FORGE_IMPORT_FILENAME);
    let mut buf = String::new();
    let mut train_rows: usize = 0;
    let mut val_rows: usize = 0;
    let mut test_rows: usize = 0;

    for rec in &records {
        match rec.split.as_str() {
            "test" => test_rows += 1,
            "val" => val_rows += 1,
            _ => train_rows += 1,
        }
        buf.push_str(&serde_json::to_string(rec)?);
        buf.push('\n');
    }

    atomic_write(&output_path, buf.as_bytes())?;

    Ok(OcrForgeImportReport {
        imported_rows: records.len(),
        skipped_rows,
        train_rows,
        val_rows,
        test_rows,
        output_file: output_path.to_string_lossy().into_owned(),
    })
}

fn first_non_empty_str<'a>(val: &'a Value, keys: &[&str]) -> Option<&'a str> {
    for key in keys {
        if let Some(s) = val.get(*key).and_then(Value::as_str) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    None
}

fn validate_image_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') || trimmed.chars().any(char::is_control) {
        return None;
    }
    if Path::new(trimmed)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return None;
    }
    if trimmed.split(['/', '\\']).any(|seg| seg == "..") {
        return None;
    }
    Some(trimmed.to_string())
}

fn normalize_record_split(raw: &str) -> Option<&'static str> {
    let norm = raw.trim().to_ascii_lowercase();
    if norm.is_empty() {
        return None;
    }
    if norm == "test"
        || norm == "eval"
        || norm == "evaluation"
        || norm == "holdout"
        || norm.contains("test")
    {
        Some("test")
    } else if matches!(norm.as_str(), "val" | "valid" | "validation" | "dev") {
        Some("val")
    } else if matches!(norm.as_str(), "train" | "training") {
        Some("train")
    } else {
        None
    }
}

fn infer_import_path_split(rel: &Path) -> &'static str {
    let rel_str = rel.to_string_lossy().to_ascii_lowercase();
    if rel_str.contains("test")
        || rel_str.contains("eval_sharealike")
        || rel_str.contains("holdout")
    {
        "test"
    } else if rel_str.contains("val") {
        "val"
    } else {
        "train"
    }
}

fn resolve_import_split(rel: &Path, record_split: Option<&str>) -> &'static str {
    let path_split = infer_import_path_split(rel);
    match record_split.and_then(normalize_record_split) {
        Some(rec_split) if split_priority(rec_split) > split_priority(path_split) => rec_split,
        _ => path_split,
    }
}

fn canonical_split(split: &str) -> &'static str {
    match split {
        "test" => "test",
        "val" => "val",
        _ => "train",
    }
}

fn ocr_dedup_hash(image: &str, text: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update((image.len() as u64).to_le_bytes());
    hasher.update(image.as_bytes());
    hasher.update([0u8]);
    hasher.update((text.len() as u64).to_le_bytes());
    hasher.update(text.as_bytes());
    hasher.finalize().into()
}

fn scripts_available_for(repo_dir: &Path, action: CorpusToolAction) -> bool {
    action
        .required_scripts()
        .iter()
        .all(|script| repo_dir.join(script).is_file())
}

fn missing_scripts_for(repo_dir: &Path, action: CorpusToolAction) -> Vec<&'static str> {
    action
        .required_scripts()
        .iter()
        .copied()
        .filter(|script| !repo_dir.join(script).is_file())
        .collect()
}

fn validate_safe_path(path: &Path, label: &str) -> Result<String> {
    let s = path
        .to_str()
        .ok_or_else(|| anyhow!("{label} is not valid UTF-8"))?;
    if s.is_empty() {
        bail!("{label} must not be empty");
    }
    if s.contains('\0') {
        bail!("{label} contains a forbidden NUL byte");
    }
    if s.chars().any(char::is_control) {
        bail!("{label} contains forbidden control characters");
    }
    Ok(s.to_string())
}

fn format_command_preview(argv: &[String]) -> String {
    argv.iter()
        .map(|arg| {
            if arg.chars().any(char::is_whitespace) {
                format!("\"{arg}\"")
            } else {
                arg.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_image_extension(ext: &str) -> bool {
    matches!(
        ext,
        "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "tif" | "tiff"
    )
}

fn rel_unix_path(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn count_non_empty_lines(path: &Path) -> Result<u64> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut buf = Vec::new();
    let mut rows = 0u64;
    loop {
        buf.clear();
        let n = reader.read_until(b'\n', &mut buf)?;
        if n == 0 {
            break;
        }
        if buf.iter().any(|b| !b.is_ascii_whitespace()) {
            rows += 1;
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn populate_full_repo(root: &Path) {
        for script in [
            "factory.py",
            "corpus_factory.py",
            "bulk_harvester.py",
            "thai_ocr_forge.py",
            "self_improver.py",
            "continuous_runner.py",
        ] {
            fs::write(root.join(script), "#!/usr/bin/env python3\n").unwrap();
        }
        fs::create_dir_all(root.join("catalog")).unwrap();
        fs::create_dir_all(root.join("queries")).unwrap();
    }

    #[test]
    fn detect_corpus_tools_empty_and_full_repo() {
        let dir = tempdir().unwrap();

        let empty = detect_corpus_tools(dir.path());
        assert_eq!(empty["factory_py"], json!(false));
        assert_eq!(empty["corpus_factory_py"], json!(false));
        assert_eq!(empty["bulk_harvester_py"], json!(false));
        assert_eq!(empty["thai_ocr_forge_py"], json!(false));
        assert_eq!(empty["self_improver_py"], json!(false));
        assert_eq!(empty["continuous_runner_py"], json!(false));
        assert_eq!(empty["catalog_dir"], json!(false));
        assert_eq!(empty["queries_dir"], json!(false));
        assert_eq!(empty["all_present"], json!(false));
        assert!(empty["available_actions"].as_array().unwrap().is_empty());

        populate_full_repo(dir.path());
        let full = detect_corpus_tools(dir.path());
        assert_eq!(full["factory_py"], json!(true));
        assert_eq!(full["corpus_factory_py"], json!(true));
        assert_eq!(full["bulk_harvester_py"], json!(true));
        assert_eq!(full["thai_ocr_forge_py"], json!(true));
        assert_eq!(full["self_improver_py"], json!(true));
        assert_eq!(full["continuous_runner_py"], json!(true));
        assert_eq!(full["catalog_dir"], json!(true));
        assert_eq!(full["queries_dir"], json!(true));
        assert_eq!(full["all_present"], json!(true));
        assert_eq!(full["available_actions"].as_array().unwrap().len(), 6);
    }

    #[test]
    fn corpus_tool_action_serde_snake_case() {
        assert_eq!(
            serde_json::to_string(&CorpusToolAction::Scrape).unwrap(),
            "\"scrape\""
        );
        assert_eq!(
            serde_json::to_string(&CorpusToolAction::Harvest).unwrap(),
            "\"harvest\""
        );
        assert_eq!(
            serde_json::to_string(&CorpusToolAction::ThaiOcr).unwrap(),
            "\"thai_ocr\""
        );
        assert_eq!(
            serde_json::to_string(&CorpusToolAction::DistillationAudit).unwrap(),
            "\"distillation_audit\""
        );
        assert_eq!(
            serde_json::to_string(&CorpusToolAction::CatalogSync).unwrap(),
            "\"catalog_sync\""
        );
        assert_eq!(
            serde_json::to_string(&CorpusToolAction::Evolve).unwrap(),
            "\"evolve\""
        );
    }

    #[test]
    fn build_plan_all_six_actions_when_confirmed() {
        let repo = tempdir().unwrap();
        let staging = tempdir().unwrap();
        populate_full_repo(repo.path());

        let repo_str = repo.path().to_str().unwrap().to_string();
        let staging_str = staging.path().to_str().unwrap().to_string();

        let scrape = build_corpus_run_plan(
            repo.path(),
            CorpusToolAction::Scrape,
            Some(staging.path()),
            None,
            None,
            true,
        )
        .unwrap();
        assert!(scrape.script_available);
        assert!(scrape.requires_network);
        assert!(scrape.requires_explicit_yes);
        assert_eq!(scrape.working_dir, repo_str);
        assert_eq!(
            scrape.command,
            vec![
                "python3",
                "factory.py",
                "scrape",
                "--staging-dir",
                staging_str.as_str(),
            ]
        );

        let harvest = build_corpus_run_plan(
            repo.path(),
            CorpusToolAction::Harvest,
            Some(staging.path()),
            None,
            Some(500),
            true,
        )
        .unwrap();
        assert!(harvest.script_available);
        assert!(harvest.requires_network);
        assert!(harvest.requires_explicit_yes);
        assert_eq!(
            harvest.command,
            vec![
                "python3",
                "factory.py",
                "harvest",
                "--staging-dir",
                staging_str.as_str(),
                "--rows-per-dataset",
                "500",
            ]
        );

        let thai_ocr = build_corpus_run_plan(
            repo.path(),
            CorpusToolAction::ThaiOcr,
            Some(staging.path()),
            Some(1200),
            None,
            true,
        )
        .unwrap();
        assert!(thai_ocr.script_available);
        assert!(thai_ocr.requires_network);
        assert!(thai_ocr.requires_explicit_yes);
        assert_eq!(
            thai_ocr.command,
            vec![
                "python3",
                "factory.py",
                "thai-ocr",
                "--staging-dir",
                staging_str.as_str(),
                "--synth-count",
                "1200",
            ]
        );

        let distill = build_corpus_run_plan(
            repo.path(),
            CorpusToolAction::DistillationAudit,
            Some(staging.path()),
            None,
            None,
            false,
        )
        .unwrap();
        assert!(distill.script_available);
        assert!(!distill.requires_network);
        assert!(!distill.requires_explicit_yes);
        assert_eq!(
            distill.command,
            vec![
                "python3",
                "factory.py",
                "distillation",
                "--staging-dir",
                staging_str.as_str(),
            ]
        );

        let catalog_sync = build_corpus_run_plan(
            repo.path(),
            CorpusToolAction::CatalogSync,
            Some(staging.path()),
            None,
            None,
            false,
        )
        .unwrap();
        assert!(catalog_sync.script_available);
        assert!(!catalog_sync.requires_network);
        assert!(!catalog_sync.requires_explicit_yes);
        assert_eq!(
            catalog_sync.command,
            vec![
                "python3",
                "factory.py",
                "catalog-sync",
                "--staging-dir",
                staging_str.as_str(),
                "--repo-dir",
                repo_str.as_str(),
            ]
        );

        let evolve = build_corpus_run_plan(
            repo.path(),
            CorpusToolAction::Evolve,
            Some(staging.path()),
            None,
            None,
            true,
        )
        .unwrap();
        assert!(evolve.script_available);
        assert!(evolve.requires_network);
        assert!(evolve.requires_explicit_yes);
        assert_eq!(
            evolve.command,
            vec![
                "python3",
                "factory.py",
                "evolve",
                "--staging-dir",
                staging_str.as_str(),
                "--repo-dir",
                repo_str.as_str(),
            ]
        );

        // Missing scripts in an empty repo must surface `script_available = false` and EN/TH warnings.
        let empty_repo = tempdir().unwrap();
        let missing = build_corpus_run_plan(
            empty_repo.path(),
            CorpusToolAction::ThaiOcr,
            None,
            None,
            None,
            true,
        )
        .unwrap();
        assert!(!missing.script_available);
        assert!(missing.notes_en.contains("thai_ocr_forge.py"));
        assert!(missing.notes_th.contains("thai_ocr_forge.py"));
    }

    #[test]
    fn network_actions_require_explicit_yes_dry_run_guard() {
        let repo = tempdir().unwrap();
        populate_full_repo(repo.path());

        for action in [
            CorpusToolAction::Scrape,
            CorpusToolAction::Harvest,
            CorpusToolAction::ThaiOcr,
            CorpusToolAction::Evolve,
        ] {
            let plan = build_corpus_run_plan(repo.path(), action, None, None, None, false).unwrap();
            assert!(plan.requires_network);
            assert!(plan.requires_explicit_yes);
            assert!(
                plan.command.is_empty(),
                "unconfirmed network action {action:?} must not arm executable command"
            );
            assert!(plan.notes_en.contains("DRY-RUN"));
            assert!(plan.notes_en.contains("--yes"));
            assert!(plan.notes_en.contains(action.subcommand()));
            assert!(plan.notes_th.contains("DRY-RUN"));
            assert!(plan.notes_th.contains("--yes"));
            assert!(
                plan.notes_th
                    .chars()
                    .any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c)),
                "notes_th must contain Thai script"
            );
        }
    }

    #[test]
    fn build_plan_rejects_nul_bytes_and_control_chars() {
        let repo = tempdir().unwrap();
        populate_full_repo(repo.path());

        let nul_staging = Path::new("/tmp/ocr\0staging");
        let err = build_corpus_run_plan(
            repo.path(),
            CorpusToolAction::DistillationAudit,
            Some(nul_staging),
            None,
            None,
            true,
        )
        .unwrap_err();
        assert!(err.to_string().contains("NUL"));

        let ctrl_staging = Path::new("/tmp/ocr\nstaging");
        let err = build_corpus_run_plan(
            repo.path(),
            CorpusToolAction::DistillationAudit,
            Some(ctrl_staging),
            None,
            None,
            true,
        )
        .unwrap_err();
        assert!(err.to_string().contains("control"));

        let nul_repo = Path::new("/tmp/repo\0bad");
        assert!(build_corpus_run_plan(
            nul_repo,
            CorpusToolAction::DistillationAudit,
            None,
            None,
            None,
            true
        )
        .is_err());
    }

    #[test]
    fn build_plan_clamps_synth_count_and_rows_per_dataset() {
        let repo = tempdir().unwrap();
        populate_full_repo(repo.path());

        let low_synth = build_corpus_run_plan(
            repo.path(),
            CorpusToolAction::ThaiOcr,
            None,
            Some(0),
            None,
            true,
        )
        .unwrap();
        assert_eq!(
            low_synth.command,
            vec!["python3", "factory.py", "thai-ocr", "--synth-count", "1"]
        );

        let high_synth = build_corpus_run_plan(
            repo.path(),
            CorpusToolAction::ThaiOcr,
            None,
            Some(999_999),
            None,
            true,
        )
        .unwrap();
        assert_eq!(
            high_synth.command,
            vec![
                "python3",
                "factory.py",
                "thai-ocr",
                "--synth-count",
                "50000"
            ]
        );

        let low_rows = build_corpus_run_plan(
            repo.path(),
            CorpusToolAction::Harvest,
            None,
            None,
            Some(0),
            true,
        )
        .unwrap();
        assert_eq!(
            low_rows.command,
            vec![
                "python3",
                "factory.py",
                "harvest",
                "--rows-per-dataset",
                "1"
            ]
        );

        let high_rows = build_corpus_run_plan(
            repo.path(),
            CorpusToolAction::Harvest,
            None,
            None,
            Some(250_000),
            true,
        )
        .unwrap();
        assert_eq!(
            high_rows.command,
            vec![
                "python3",
                "factory.py",
                "harvest",
                "--rows-per-dataset",
                "10000"
            ]
        );
    }

    #[test]
    fn inspect_ocr_staging_counts_jsonl_rows_images_and_depth_limit() {
        let staging = tempdir().unwrap();

        let real_dir = staging.path().join("ocr_images/real_commercial/sample_ds");
        let synth_dir = staging.path().join("ocr_images/synthetic_thai_cc0");
        let eval_dir = staging.path().join("ocr_images/eval_sharealike/wiki_ocr");
        let ft_dir = staging.path().join("finetune/thai_ocr");
        fs::create_dir_all(&real_dir).unwrap();
        fs::create_dir_all(&synth_dir).unwrap();
        fs::create_dir_all(&eval_dir).unwrap();
        fs::create_dir_all(&ft_dir).unwrap();

        fs::write(
            real_dir.join("labels.jsonl"),
            "{\"id\":1}\n{\"id\":2}\n\n   \n",
        )
        .unwrap();
        fs::write(real_dir.join("img1.png"), b"png").unwrap();
        fs::write(real_dir.join("img2.JPG"), b"jpg").unwrap();

        fs::write(synth_dir.join("labels.jsonl"), "{\"id\":10}\n").unwrap();
        fs::write(synth_dir.join("s1.webp"), b"webp").unwrap();

        fs::write(eval_dir.join("labels.jsonl"), "{\"id\":20}\n{\"id\":21}\n").unwrap();
        fs::write(
            ft_dir.join("ocr_vlm_sft.jsonl"),
            "{\"messages\":[]}\n{\"messages\":[]}\n{\"messages\":[]}\n",
        )
        .unwrap();

        // Depth 8 file (7 nested dirs + file = depth 8) MUST be included.
        let depth7_dir = staging.path().join("d1/d2/d3/d4/d5/d6/d7");
        fs::create_dir_all(&depth7_dir).unwrap();
        fs::write(depth7_dir.join("at_depth8.png"), b"ok").unwrap();

        // Depth 9 file (8 nested dirs + file = depth 9) MUST be excluded by MAX_INSPECT_DEPTH.
        let depth8_dir = depth7_dir.join("d8");
        fs::create_dir_all(&depth8_dir).unwrap();
        fs::write(depth8_dir.join("too_deep.png"), b"skip").unwrap();
        fs::write(depth8_dir.join("too_deep.jsonl"), "{\"skip\":true}\n").unwrap();

        let report = inspect_ocr_staging(staging.path()).unwrap();
        assert_eq!(report["exists"], json!(true));
        assert_eq!(report["max_depth"], json!(MAX_INSPECT_DEPTH));
        assert_eq!(report["jsonl_files"], json!(4));
        assert_eq!(report["jsonl_rows"], json!(8));
        assert_eq!(report["ocr_real_commercial_rows"], json!(2));
        assert_eq!(report["ocr_synthetic_cc0_rows"], json!(1));
        assert_eq!(report["ocr_eval_sharealike_rows"], json!(2));
        assert_eq!(report["finetune_thai_ocr_rows"], json!(3));
        assert_eq!(report["image_files"], json!(4));
        assert_eq!(report["image_counts_by_ext"]["png"], json!(2));
        assert_eq!(report["image_counts_by_ext"]["jpg"], json!(1));
        assert_eq!(report["image_counts_by_ext"]["webp"], json!(1));
        assert_eq!(report["symlinks_skipped"], json!(0));
    }

    #[test]
    fn inspect_ocr_staging_missing_dir_and_invalid_path() {
        let dir = tempdir().unwrap();
        let missing = dir.path().join("does_not_exist");
        let report = inspect_ocr_staging(&missing).unwrap();
        assert_eq!(report["exists"], json!(false));
        assert_eq!(report["jsonl_rows"], json!(0));
        assert_eq!(report["image_files"], json!(0));

        assert!(inspect_ocr_staging(Path::new("/tmp/bad\0path")).is_err());
        assert!(inspect_ocr_staging(Path::new("/tmp/bad\rpath")).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn inspect_ocr_staging_never_follows_symlinks() {
        use std::os::unix::fs::symlink;

        let staging = tempdir().unwrap();
        let external = tempdir().unwrap();

        fs::write(external.path().join("secret.jsonl"), "{\"leak\":1}\n").unwrap();
        fs::write(external.path().join("secret.png"), b"png").unwrap();

        // Symlinked directory and symlinked file inside staging must be skipped.
        symlink(external.path(), staging.path().join("linked_dir")).unwrap();
        symlink(
            external.path().join("secret.jsonl"),
            staging.path().join("linked.jsonl"),
        )
        .unwrap();

        let report = inspect_ocr_staging(staging.path()).unwrap();
        assert_eq!(report["jsonl_files"], json!(0));
        assert_eq!(report["jsonl_rows"], json!(0));
        assert_eq!(report["image_files"], json!(0));
        assert_eq!(report["symlinks_skipped"], json!(2));

        // Symlinked staging_dir root must be rejected directly.
        let link_root = external.path().join("staging_link");
        symlink(staging.path(), &link_root).unwrap();
        assert!(inspect_ocr_staging(&link_root).is_err());
    }

    #[test]
    fn import_staged_thai_ocr_imports_thai_variants_and_integrates_with_media_exporter() {
        let staging = tempdir().unwrap();
        let store_tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(store_tmp.path().join("store"));

        let synth_dir = staging.path().join("ocr_images/synthetic_thai_cc0");
        fs::create_dir_all(&synth_dir).unwrap();

        let lines = [
            json!({"image": "ocr_images/synthetic_thai_cc0/doc1.png", "text": "ใบกำกับภาษีอย่างย่อ พ.ศ. ๒๕๖๙", "source": "thai_ocr_cc0"}).to_string(),
            json!({"image_path": "ocr_images/synthetic_thai_cc0/doc2.png", "ground_truth": "สวัสดีประเทศไทย ๑๒๓๔๕", "split": "val"}).to_string(),
            json!({"image": "ocr_images/synthetic_thai_cc0/doc3.png", "transcription": "รายงานสรุปผลประกอบการประจำไตรมาส", "split": "test"}).to_string(),
            json!({"image_path": "ocr_images/synthetic_thai_cc0/doc4.png", "label": "บันทึกข้อความ ส่วนราชการ", "split": "train"}).to_string(),
        ];
        fs::write(synth_dir.join("labels.jsonl"), format!("{}\n", lines.join("\n"))).unwrap();

        let report = import_staged_thai_ocr_into_store(staging.path(), &paths, 100).unwrap();
        assert_eq!(report.imported_rows, 4);
        assert_eq!(report.skipped_rows, 0);
        assert_eq!(report.train_rows, 2);
        assert_eq!(report.val_rows, 1);
        assert_eq!(report.test_rows, 1);
        assert!(report.output_file.ends_with("ocr_forge_imported.jsonl"));
        assert!(Path::new(&report.output_file).is_file());

        // Round-trip verification with PanyaForge's OCR loader and VLM exporter.
        let loaded = crate::media::load_all_ocr(&paths);
        assert_eq!(loaded.len(), 4);

        let (train, val, test) = crate::finetune::specialized::format_vision_ocr(&loaded);
        assert_eq!(train.len(), 2);
        assert_eq!(val.len(), 1);
        assert_eq!(test.len(), 1);
        assert_eq!(
            test[0]["images"][0].as_str(),
            Some("ocr_images/synthetic_thai_cc0/doc3.png")
        );
        assert_eq!(
            test[0]["messages"][1]["content"].as_str(),
            Some("รายงานสรุปผลประกอบการประจำไตรมาส")
        );
    }

    #[test]
    fn import_staged_thai_ocr_preserves_test_split_strictly() {
        let staging = tempdir().unwrap();
        let store_tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(store_tmp.path().join("store"));

        let eval_dir = staging.path().join("ocr_images/eval_sharealike");
        let train_dir = staging.path().join("ocr_images/real_commercial");
        fs::create_dir_all(&eval_dir).unwrap();
        fs::create_dir_all(&train_dir).unwrap();

        // Record in eval_sharealike labeled "train" must remain "test".
        fs::write(
            eval_dir.join("labels.jsonl"),
            format!(
                "{}\n{}\n",
                json!({"image": "eval_only.png", "text": "ข้อสอบภาษาไทย", "split": "train"}),
                json!({"image": "overlap_a.png", "text": "ข้อความทดสอบ", "split": "test"}),
            ),
        )
        .unwrap();

        // Later file attempts to downgrade overlap_a.png to train, and also introduces
        // overlap_b.png first as train then as test.
        fs::write(
            train_dir.join("labels.jsonl"),
            format!(
                "{}\n{}\n{}\n{}\n",
                json!({"image": "overlap_a.png", "text": "ข้อความทดสอบ", "split": "train"}),
                json!({"image": "overlap_b.png", "text": "ข้อมูลชุดที่สอง", "split": "train"}),
                json!({"image": "overlap_b.png", "text": "ข้อมูลชุดที่สอง", "split": "test"}),
                json!({"image": "overlap_a.png", "text": "ข้อความอีกบรรทัดในภาพเดียวกัน", "split": "train"}),
            ),
        )
        .unwrap();

        let report = import_staged_thai_ocr_into_store(staging.path(), &paths, 100).unwrap();
        assert_eq!(report.imported_rows, 4);
        assert_eq!(report.skipped_rows, 2);
        assert_eq!(report.train_rows, 0);
        assert_eq!(report.val_rows, 0);
        assert_eq!(report.test_rows, 4);

        let loaded = crate::media::load_all_ocr(&paths);
        let (train, val, test) = crate::finetune::specialized::format_vision_ocr(&loaded);
        assert!(train.is_empty(), "test holdout records must never leak into train");
        assert!(val.is_empty());
        assert_eq!(test.len(), 3);
    }

    #[test]
    fn import_staged_thai_ocr_rejects_traversal_nul_and_invalid_staging() {
        let staging = tempdir().unwrap();
        let store_tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(store_tmp.path().join("store"));

        let bad_and_good = [
            json!({"image": "../etc/passwd", "text": "traversal posix"}).to_string(),
            json!({"image": "safe/../../escape.png", "text": "nested traversal"}).to_string(),
            json!({"image_path": "..\\windows\\system.ini", "text": "traversal win"}).to_string(),
            json!({"image": "img\0bad.png", "text": "nul byte in image"}).to_string(),
            json!({"image": "img\nbad.png", "text": "control char in image"}).to_string(),
            json!({"image": "   ", "text": "blank image"}).to_string(),
            json!({"image": "valid_no_text.png", "text": "   "}).to_string(),
            "not valid json".to_string(),
            json!({"image": "clean/thai_ok.png", "text": "เอกสารที่ถูกต้อง"}).to_string(),
        ];
        fs::write(
            staging.path().join("mixed.jsonl"),
            format!("{}\n", bad_and_good.join("\n")),
        )
        .unwrap();

        // Depth 7 file (6 nested dirs + file = depth 7) must be ignored by MAX_IMPORT_DEPTH (6).
        let too_deep_dir = staging.path().join("d1/d2/d3/d4/d5/d6");
        fs::create_dir_all(&too_deep_dir).unwrap();
        fs::write(
            too_deep_dir.join("deep.jsonl"),
            format!(
                "{}\n",
                json!({"image": "too_deep.png", "text": "ไม่ควรถูกนำเข้า"})
            ),
        )
        .unwrap();

        let report = import_staged_thai_ocr_into_store(staging.path(), &paths, 100).unwrap();
        assert_eq!(report.imported_rows, 1);
        assert_eq!(report.skipped_rows, 8);
        assert_eq!(report.train_rows, 1);

        let loaded = crate::media::load_all_ocr(&paths);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].image, "clean/thai_ok.png");

        // Invalid staging_dir checks.
        assert!(import_staged_thai_ocr_into_store(Path::new("/tmp/bad\0dir"), &paths, 10).is_err());
        assert!(import_staged_thai_ocr_into_store(Path::new("/tmp/bad\ndir"), &paths, 10).is_err());
        assert!(import_staged_thai_ocr_into_store(
            &staging.path().join("missing_dir"),
            &paths,
            10
        )
        .is_err());

        let file_not_dir = staging.path().join("not_a_dir.txt");
        fs::write(&file_not_dir, "hello").unwrap();
        assert!(import_staged_thai_ocr_into_store(&file_not_dir, &paths, 10).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let external = tempdir().unwrap();
            fs::write(
                external.path().join("linked.jsonl"),
                format!("{}\n", json!({"image": "ext.png", "text": "external"})),
            )
            .unwrap();
            symlink(
                external.path().join("linked.jsonl"),
                staging.path().join("symlinked.jsonl"),
            )
            .unwrap();

            let report_with_link =
                import_staged_thai_ocr_into_store(staging.path(), &paths, 100).unwrap();
            assert_eq!(report_with_link.imported_rows, 1);

            let link_root = external.path().join("staging_link");
            symlink(staging.path(), &link_root).unwrap();
            assert!(import_staged_thai_ocr_into_store(&link_root, &paths, 10).is_err());
        }
    }

    #[test]
    fn import_staged_thai_ocr_deduplicates_and_enforces_max_rows_cap() {
        let staging = tempdir().unwrap();
        let store_tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(store_tmp.path().join("store"));

        fs::write(
            staging.path().join("a.jsonl"),
            format!(
                "{}\n{}\n{}\n",
                json!({"image": "p1.png", "text": "หนึ่ง"}),
                json!({"image": "p1.png", "text": "หนึ่ง"}),
                json!({"image": "p2.png", "text": "สอง"}),
            ),
        )
        .unwrap();
        fs::write(
            staging.path().join("b.jsonl"),
            format!(
                "{}\n{}\n{}\n",
                json!({"image": "p2.png", "text": "สอง"}),
                json!({"image": "p3.png", "text": "สาม"}),
                json!({"image": "p4.png", "text": "สี่"}),
            ),
        )
        .unwrap();

        // Full dedup without hitting cap: 4 unique rows, 2 duplicates skipped.
        let full_report = import_staged_thai_ocr_into_store(staging.path(), &paths, 50).unwrap();
        assert_eq!(full_report.imported_rows, 4);
        assert_eq!(full_report.skipped_rows, 2);

        // Enforce explicit max_rows cap of 2.
        let capped_report = import_staged_thai_ocr_into_store(staging.path(), &paths, 2).unwrap();
        assert_eq!(capped_report.imported_rows, 2);
        assert_eq!(capped_report.skipped_rows, 4);
        assert_eq!(
            capped_report.train_rows + capped_report.val_rows + capped_report.test_rows,
            2
        );

        // max_rows = 0 clamps to MIN_IMPORT_ROWS (1).
        let min_report = import_staged_thai_ocr_into_store(staging.path(), &paths, 0).unwrap();
        assert_eq!(min_report.imported_rows, 1);
    }

    #[test]
    fn import_staged_thai_ocr_redacts_secrets() {
        let staging = tempdir().unwrap();
        let store_tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(store_tmp.path().join("store"));

        let fake_openai = concat!("sk-", "proj1234567890abcdefghijkl");
        let fake_hf = concat!("hf", "_abcdefghijklmnopqrstuvwx1234");
        let fake_bearer = "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijklmnop";

        fs::write(
            staging.path().join("secrets.jsonl"),
            format!(
                "{}\n{}\n",
                json!({
                    "image": "receipt_1.png",
                    "text": format!("ใบเสร็จรับเงิน API Key: {fake_openai} และ {fake_hf}")
                }),
                json!({
                    "image": "receipt_2.png",
                    "ground_truth": format!("หัวข้อเอกสาร Authorization: {fake_bearer}")
                }),
            ),
        )
        .unwrap();

        let report = import_staged_thai_ocr_into_store(staging.path(), &paths, 100).unwrap();
        assert_eq!(report.imported_rows, 2);
        assert_eq!(report.skipped_rows, 0);

        let raw_output = fs::read_to_string(&report.output_file).unwrap();
        assert!(!raw_output.contains(fake_openai));
        assert!(!raw_output.contains(fake_hf));
        assert!(!raw_output.contains("eyJhbGciOiJIUzI1NiJ9"));
        assert!(raw_output.contains("[REDACTED]"));
        assert!(raw_output.contains("ใบเสร็จรับเงิน"));
        assert!(raw_output.contains("หัวข้อเอกสาร"));
    }
}
