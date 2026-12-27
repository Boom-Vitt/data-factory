use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::Deserialize;
use serde_json::json;
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader as StdBufReader};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, RwLock};
#[cfg(unix)]
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, Command};
use tokio::sync::{broadcast, oneshot};
use uuid::Uuid;

use crate::config::{atomic_write, clean_name, safe_join, StorePaths};
use crate::types::{
    DetectedPythonEnv, FinetuneBackend, FinetuneConfig, FinetuneExportResult, FinetuneJob,
    HardwareInfo, JobStatus,
};

const BRIDGE_EVENT_PREFIX: &str = "[PANYAFORGE_EVENT]";
const EVENT_CHANNEL_CAPACITY: usize = 256;
const STDERR_TAIL_LIMIT: usize = 24;
const ERROR_SUMMARY_MAX_CHARS: usize = 1_200;

/// Structured progress/status event emitted by `bridges/train_bridge.py`.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct BridgeEvent {
    #[serde(default)]
    pub event: String,
    #[serde(default, alias = "current_step", alias = "last_step")]
    pub step: Option<u64>,
    #[serde(default, alias = "total_steps")]
    pub total: Option<u64>,
    #[serde(default, alias = "last_loss")]
    pub loss: Option<f64>,
    #[serde(default)]
    pub progress_pct: Option<f64>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub exit_code: Option<i32>,
}

impl BridgeEvent {
    fn error_message(&self) -> Option<String> {
        if let Some(err) = self.error.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            return Some(err.to_string());
        }
        if self.event.eq_ignore_ascii_case("error") {
            return self
                .message
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
        }
        None
    }
}

/// Parse a `[PANYAFORGE_EVENT] {...}` line emitted by `bridges/train_bridge.py`.
pub fn parse_bridge_event(line: &str) -> Option<BridgeEvent> {
    let rest = line.trim().strip_prefix(BRIDGE_EVENT_PREFIX)?.trim();
    if rest.is_empty() {
        return None;
    }
    serde_json::from_str::<BridgeEvent>(rest).ok()
}

/// Apply a parsed `BridgeEvent` onto a `FinetuneJob`, updating progress metrics in place.
pub fn apply_bridge_event_to_job(job: &mut FinetuneJob, ev: &BridgeEvent) {
    if let Some(total) = ev.total.filter(|&t| t > 0) {
        job.total_steps = total;
    }
    if let Some(step) = ev.step {
        job.current_step = step;
    }
    if let Some(loss) = ev.loss.filter(|l| l.is_finite()) {
        job.last_loss = Some(loss);
    }
    if let Some(pct) = ev.progress_pct.filter(|p| p.is_finite()) {
        job.progress_pct = pct.clamp(0.0, 100.0);
    } else if ev.step.is_some() && job.total_steps > 0 {
        let pct = (job.current_step as f64 / job.total_steps as f64) * 100.0;
        job.progress_pct = ((pct * 100.0).round() / 100.0).clamp(0.0, 100.0);
    }
    if let Some(err) = ev.error_message() {
        job.error = Some(err);
    }
}

/// Pure-Rust async fine-tuning job manager supervising `bridges/train_bridge.py`.
#[derive(Debug, Clone)]
pub struct JobManager {
    jobs: Arc<RwLock<HashMap<String, FinetuneJob>>>,
    cancel_txs: Arc<RwLock<HashMap<String, oneshot::Sender<()>>>>,
    events_tx: broadcast::Sender<FinetuneJob>,
}

impl Default for JobManager {
    fn default() -> Self {
        Self::new()
    }
}

impl JobManager {
    pub fn new() -> Self {
        let (events_tx, _) = broadcast::channel(EVENT_CHANNEL_CAPACITY);
        Self {
            jobs: Arc::new(RwLock::new(HashMap::new())),
            cancel_txs: Arc::new(RwLock::new(HashMap::new())),
            events_tx,
        }
    }

    /// Locate `bridges/train_bridge.py` relative to cwd, the running executable, or `CARGO_MANIFEST_DIR`.
    pub fn locate_train_bridge() -> Option<PathBuf> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        candidates.push(PathBuf::from("bridges").join("train_bridge.py"));

        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                candidates.push(parent.join("bridges").join("train_bridge.py"));
                if let Some(grandparent) = parent.parent() {
                    candidates.push(grandparent.join("bridges").join("train_bridge.py"));
                    if let Some(great_grandparent) = grandparent.parent() {
                        candidates.push(great_grandparent.join("bridges").join("train_bridge.py"));
                    }
                }
            }
        }

        if let Some(manifest_dir) = option_env!("CARGO_MANIFEST_DIR") {
            candidates.push(PathBuf::from(manifest_dir).join("bridges").join("train_bridge.py"));
        }

        candidates.into_iter().find(|p| p.is_file())
    }

    /// Choose the best Python executable from detected environments for `backend`.
    pub fn select_python_for_backend(hw: &HardwareInfo, backend: FinetuneBackend) -> String {
        let pick = |pred: fn(&DetectedPythonEnv) -> bool| -> Option<String> {
            hw.detected_python_envs
                .iter()
                .find(|env| pred(env))
                .map(|env| env.path.clone())
        };

        match backend {
            FinetuneBackend::Mlx => pick(|e| e.has_mlx),
            FinetuneBackend::Unsloth => pick(|e| e.has_unsloth).or_else(|| pick(|e| e.has_torch)),
            FinetuneBackend::Trl
            | FinetuneBackend::LlamaFactory
            | FinetuneBackend::Axolotl
            | FinetuneBackend::Torchtune
            | FinetuneBackend::Verl
            | FinetuneBackend::DeepSpeed
            | FinetuneBackend::MsSwift => pick(|e| e.has_trl).or_else(|| pick(|e| e.has_torch)),
        }
        .unwrap_or_else(|| "python3".to_string())
    }

    /// Export a fresh dataset + config, persist job metadata, and spawn the async bridge runner.
    pub async fn start_job(
        &self,
        paths: &StorePaths,
        cfg: FinetuneConfig,
    ) -> Result<FinetuneJob> {
        validate_finetune_config(&cfg)?;
        paths.ensure_dirs()?;

        let bridge_path = Self::locate_train_bridge()
            .context("could not locate bridges/train_bridge.py")?;

        let now = Utc::now();
        let short_uuid = &Uuid::new_v4().simple().to_string()[..8];
        let job_id = format!("job-{}-{}", now.format("%Y%m%d-%H%M%S"), short_uuid);

        let output_dir = cfg
            .output_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| paths.models.join(format!("ft-{}", job_id)).display().to_string());

        let mut effective_cfg = cfg.clone();
        effective_cfg.output_dir = Some(output_dir.clone());

        let paths_for_export = paths.clone();
        let cfg_for_export = effective_cfg.clone();
        let export_res: FinetuneExportResult = tokio::task::spawn_blocking(move || {
            crate::finetune::export_dataset(&paths_for_export, &cfg_for_export)
        })
        .await
        .context("dataset export worker panicked")??;

        let paths_for_hw = paths.clone();
        let hw = tokio::task::spawn_blocking(move || crate::hardware::detect_hardware(&paths_for_hw))
            .await
            .context("hardware detection worker panicked")?;
        let python_bin = Self::select_python_for_backend(&hw, effective_cfg.backend);

        let train_path = if !export_res.train_path.trim().is_empty() {
            export_res.train_path.clone()
        } else {
            effective_cfg
                .dataset_path
                .clone()
                .filter(|s| !s.trim().is_empty())
                .context("export_dataset did not return a train_path")?
        };
        let val_path = (!export_res.val_path.trim().is_empty())
            .then(|| export_res.val_path.clone())
            .filter(|p| fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0));
        let config_path = (!export_res.config_path.trim().is_empty())
            .then(|| export_res.config_path.clone())
            .filter(|p| Path::new(p).is_file());

        effective_cfg.dataset_path = Some(train_path.clone());

        let bridge_json_path = paths.jobs.join(format!("{}.bridge.json", job_id));
        let job_json_path = paths.jobs.join(format!("{}.json", job_id));
        let log_path = paths.jobs.join(format!("{}.log", job_id));

        let bridge_manifest = json!({
            "job_id": job_id,
            "backend": effective_cfg.backend.as_str(),
            "paradigm": effective_cfg.paradigm.as_str(),
            "method": effective_cfg.method.as_str(),
            "base_model": effective_cfg.base_model,
            "train_path": train_path,
            "val_path": val_path,
            "output_dir": output_dir,
            "config_path": config_path,
            "epochs": effective_cfg.epochs,
            "learning_rate": effective_cfg.learning_rate,
            "batch_size": effective_cfg.batch_size,
            "grad_accum": effective_cfg.grad_accum,
            "max_seq_len": effective_cfg.max_seq_len,
            "lora_r": effective_cfg.lora_r,
            "lora_alpha": effective_cfg.lora_alpha,
            "lora_dropout": effective_cfg.lora_dropout,
            "quant_bits": effective_cfg.quant_bits,
            "use_4bit": effective_cfg.use_4bit,
            "num_gpus": effective_cfg.num_gpus,
            "dry_run": effective_cfg.dry_run,
        });
        let manifest_bytes = serde_json::to_vec_pretty(&bridge_manifest)
            .context("failed to serialize bridge manifest JSON")?;
        atomic_write(&bridge_json_path, &manifest_bytes)?;

        let job = FinetuneJob {
            id: job_id.clone(),
            config: effective_cfg.clone(),
            status: JobStatus::Queued,
            started_at: now.to_rfc3339(),
            finished_at: None,
            progress_pct: 0.0,
            current_step: 0,
            total_steps: 0,
            last_loss: None,
            log_path: log_path.display().to_string(),
            pid: None,
            error: None,
        };
        persist_job(&job_json_path, &job)?;

        let (cancel_tx, cancel_rx) = oneshot::channel();
        {
            let mut jobs = self.jobs.write().unwrap_or_else(|e| e.into_inner());
            jobs.insert(job_id.clone(), job.clone());
        }
        {
            let mut cancels = self.cancel_txs.write().unwrap_or_else(|e| e.into_inner());
            cancels.insert(job_id.clone(), cancel_tx);
        }
        let _ = self.events_tx.send(job.clone());

        let manager = self.clone();
        let dry_run = effective_cfg.dry_run;
        tokio::spawn(async move {
            manager
                .run_job_task(
                    job_id,
                    python_bin,
                    bridge_path,
                    bridge_json_path,
                    job_json_path,
                    log_path,
                    dry_run,
                    cancel_rx,
                )
                .await;
        });

        Ok(job)
    }

    /// Merge live in-memory jobs with persisted `paths.jobs/*.json` (ignoring `*.bridge.json`), newest first.
    pub fn list_jobs(&self, paths: &StorePaths) -> Vec<FinetuneJob> {
        let mut merged: HashMap<String, FinetuneJob> = HashMap::new();

        if let Ok(entries) = fs::read_dir(&paths.jobs) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if name.starts_with('.')
                    || !name.ends_with(".json")
                    || name.ends_with(".bridge.json")
                {
                    continue;
                }
                if let Ok(raw) = fs::read_to_string(&path) {
                    if let Ok(job) = serde_json::from_str::<FinetuneJob>(&raw) {
                        merged.insert(job.id.clone(), job);
                    }
                }
            }
        }

        {
            let guard = self.jobs.read().unwrap_or_else(|e| e.into_inner());
            for (id, job) in guard.iter() {
                merged.insert(id.clone(), job.clone());
            }
        }

        let mut list: Vec<FinetuneJob> = merged.into_values().collect();
        list.sort_by(|a, b| b.started_at.cmp(&a.started_at).then_with(|| b.id.cmp(&a.id)));
        list
    }

    /// Lookup a job by ID from memory first, then from persisted `paths.jobs/<id>.json`.
    pub fn get_job(&self, paths: &StorePaths, id: &str) -> Option<FinetuneJob> {
        let safe_id = clean_name(id);
        if safe_id != id || safe_id == "unknown" {
            return None;
        }

        {
            let guard = self.jobs.read().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = guard.get(&safe_id) {
                return Some(job.clone());
            }
        }

        let path = safe_join(&paths.jobs, &format!("{}.json", safe_id)).ok()?;
        let raw = fs::read_to_string(path).ok()?;
        serde_json::from_str::<FinetuneJob>(&raw).ok()
    }

    /// Signal a running or queued job to cancel and terminate its child process.
    pub fn cancel_job(&self, id: &str) -> bool {
        let tx = {
            let mut guard = self.cancel_txs.write().unwrap_or_else(|e| e.into_inner());
            guard.remove(id)
        };
        match tx {
            Some(sender) => sender.send(()).is_ok(),
            None => false,
        }
    }

    /// Read the last `tail_lines` lines from `paths.jobs/<id>.log`, rejecting unsafe IDs.
    pub fn read_job_logs(
        &self,
        paths: &StorePaths,
        id: &str,
        tail_lines: usize,
    ) -> Result<Vec<String>> {
        let safe_id = clean_name(id);
        if safe_id != id || safe_id == "unknown" {
            bail!("invalid job id: {:?}", id);
        }

        let log_path = safe_join(&paths.jobs, &format!("{}.log", safe_id))?;
        if !log_path.is_file() {
            return Ok(Vec::new());
        }
        if tail_lines == 0 {
            return Ok(Vec::new());
        }

        let file = fs::File::open(&log_path)
            .with_context(|| format!("failed to open job log {}", log_path.display()))?;
        let reader = StdBufReader::new(file);
        let mut ring: VecDeque<String> = VecDeque::with_capacity(tail_lines.min(1024));

        for line_res in reader.lines() {
            let line = line_res
                .with_context(|| format!("failed reading job log {}", log_path.display()))?;
            if ring.len() == tail_lines {
                ring.pop_front();
            }
            ring.push_back(line);
        }

        Ok(ring.into_iter().collect())
    }

    /// Subscribe to real-time `FinetuneJob` status and progress updates.
    pub fn subscribe(&self) -> broadcast::Receiver<FinetuneJob> {
        self.events_tx.subscribe()
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_job_task(
        self,
        job_id: String,
        python_bin: String,
        bridge_path: PathBuf,
        bridge_json_path: PathBuf,
        job_json_path: PathBuf,
        log_path: PathBuf,
        dry_run: bool,
        cancel_rx: oneshot::Receiver<()>,
    ) {
        let mut log_file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .await
            .ok();

        let mut cmd = Command::new(&python_bin);
        cmd.arg(&bridge_path)
            .arg("--config")
            .arg(&bridge_json_path)
            .env("PYTHONUNBUFFERED", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if dry_run {
            cmd.arg("--dry-run");
        }

        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(err) => {
                let msg = format!("failed to launch {} {}: {}", python_bin, bridge_path.display(), err);
                write_log_line(&mut log_file, &format!("[error] {}", msg)).await;
                self.remove_cancel_tx(&job_id);
                self.update_and_broadcast(&job_id, &job_json_path, |job| {
                    job.status = JobStatus::Failed;
                    job.finished_at = Some(Utc::now().to_rfc3339());
                    job.error = Some(msg.clone());
                });
                return;
            }
        };

        let child_pid = child.id();
        self.update_and_broadcast(&job_id, &job_json_path, |job| {
            job.status = JobStatus::Running;
            job.pid = child_pid;
        });

        let mut stdout_lines = child.stdout.take().map(|s| BufReader::new(s).lines());
        let mut stderr_lines = child.stderr.take().map(|s| BufReader::new(s).lines());
        let mut stdout_done = stdout_lines.is_none();
        let mut stderr_done = stderr_lines.is_none();
        let mut stderr_tail: VecDeque<String> = VecDeque::with_capacity(STDERR_TAIL_LIMIT);
        let mut event_error: Option<String> = None;
        let mut cancelled = false;
        let mut cancel_closed = false;

        tokio::pin!(cancel_rx);

        while !stdout_done || !stderr_done {
            tokio::select! {
                biased;
                res = &mut cancel_rx, if !cancel_closed => {
                    cancel_closed = true;
                    if res.is_ok() {
                        cancelled = true;
                        write_log_line(&mut log_file, "[panyaforge] cancellation requested; terminating process").await;
                        terminate_child_cleanly(&mut child).await;
                        break;
                    }
                }
                line_res = next_opt_line(&mut stdout_lines), if !stdout_done => {
                    match line_res {
                        Ok(Some(line)) => {
                            write_log_line(&mut log_file, &line).await;
                            if let Some(ev) = parse_bridge_event(&line) {
                                if let Some(err_msg) = ev.error_message() {
                                    event_error = Some(err_msg);
                                }
                                self.update_and_broadcast(&job_id, &job_json_path, |job| {
                                    apply_bridge_event_to_job(job, &ev);
                                });
                            }
                        }
                        Ok(None) | Err(_) => {
                            stdout_done = true;
                        }
                    }
                }
                line_res = next_opt_line(&mut stderr_lines), if !stderr_done => {
                    match line_res {
                        Ok(Some(line)) => {
                            write_log_line(&mut log_file, &format!("[stderr] {}", line)).await;
                            push_tail(&mut stderr_tail, line, STDERR_TAIL_LIMIT);
                        }
                        Ok(None) | Err(_) => {
                            stderr_done = true;
                        }
                    }
                }
            }
        }

        let wait_result = if cancelled {
            let _ = child.wait().await;
            None
        } else {
            enum WaitOutcome {
                Cancelled,
                CancelDropped,
                Exited(std::io::Result<std::process::ExitStatus>),
            }

            let outcome = tokio::select! {
                biased;
                res = &mut cancel_rx, if !cancel_closed => {
                    if res.is_ok() {
                        WaitOutcome::Cancelled
                    } else {
                        WaitOutcome::CancelDropped
                    }
                }
                status = child.wait() => WaitOutcome::Exited(status),
            };

            match outcome {
                WaitOutcome::Cancelled => {
                    cancelled = true;
                    write_log_line(
                        &mut log_file,
                        "[panyaforge] cancellation requested; terminating process",
                    )
                    .await;
                    terminate_child_cleanly(&mut child).await;
                    let _ = child.wait().await;
                    None
                }
                WaitOutcome::CancelDropped => Some(child.wait().await),
                WaitOutcome::Exited(status) => Some(status),
            }
        };

        if let Some(file) = log_file.as_mut() {
            let _ = file.flush().await;
        }
        self.remove_cancel_tx(&job_id);

        let finished_at = Utc::now().to_rfc3339();
        let stderr_summary = format_error_summary(event_error.as_deref(), &stderr_tail);

        self.update_and_broadcast(&job_id, &job_json_path, |job| {
            job.finished_at = Some(finished_at.clone());
            if cancelled {
                job.status = JobStatus::Cancelled;
            } else {
                match &wait_result {
                    Some(Ok(status)) if status.success() => {
                        job.status = JobStatus::Completed;
                        job.progress_pct = 100.0;
                    }
                    Some(Ok(status)) => {
                        job.status = JobStatus::Failed;
                        let code_note = status
                            .code()
                            .map(|c| format!("exit code {}", c))
                            .unwrap_or_else(|| "terminated by signal".to_string());
                        job.error = Some(match &stderr_summary {
                            Some(detail) => format!("{} ({})", detail, code_note),
                            None => format!("training bridge failed ({})", code_note),
                        });
                    }
                    Some(Err(err)) => {
                        job.status = JobStatus::Failed;
                        job.error = Some(format!("failed waiting on training bridge: {}", err));
                    }
                    None => {
                        job.status = JobStatus::Failed;
                        job.error = stderr_summary
                            .clone()
                            .or_else(|| Some("training bridge exited unexpectedly".to_string()));
                    }
                }
            }
        });
    }

    fn remove_cancel_tx(&self, job_id: &str) {
        let mut cancels = self.cancel_txs.write().unwrap_or_else(|e| e.into_inner());
        cancels.remove(job_id);
    }

    /// Mutate in-memory job under a brief write lock, drop the lock, then persist and broadcast.
    fn update_and_broadcast<F>(&self, job_id: &str, job_json_path: &Path, mutator: F)
    where
        F: FnOnce(&mut FinetuneJob),
    {
        let snapshot = {
            let mut jobs = self.jobs.write().unwrap_or_else(|e| e.into_inner());
            let Some(job) = jobs.get_mut(job_id) else {
                return;
            };
            mutator(job);
            job.clone()
        };

        let _ = persist_job(job_json_path, &snapshot);
        let _ = self.events_tx.send(snapshot);
    }
}

fn validate_finetune_config(cfg: &FinetuneConfig) -> Result<()> {
    if cfg.base_model.trim().is_empty() {
        bail!("base_model must not be empty");
    }
    if cfg.base_model.contains('\0') {
        bail!("base_model must not contain NUL bytes");
    }
    if cfg.epochs == 0 || cfg.batch_size == 0 || cfg.grad_accum == 0 {
        bail!("epochs, batch_size, and grad_accum must all be greater than 0");
    }
    if cfg.max_seq_len < 64 {
        bail!("max_seq_len must be at least 64 (got {})", cfg.max_seq_len);
    }
    if !cfg.learning_rate.is_finite() || cfg.learning_rate <= 0.0 {
        bail!(
            "learning_rate must be a finite positive number (got {})",
            cfg.learning_rate
        );
    }
    Ok(())
}

fn persist_job(path: &Path, job: &FinetuneJob) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(job).context("failed to serialize FinetuneJob")?;
    atomic_write(path, &bytes)
}

async fn next_opt_line<R: AsyncRead + Unpin>(
    lines: &mut Option<Lines<BufReader<R>>>,
) -> std::io::Result<Option<String>> {
    match lines {
        Some(reader) => reader.next_line().await,
        None => Ok(None),
    }
}

async fn write_log_line(log_file: &mut Option<tokio::fs::File>, line: &str) {
    if let Some(file) = log_file.as_mut() {
        let _ = file.write_all(line.as_bytes()).await;
        let _ = file.write_all(b"\n").await;
    }
}

fn push_tail(buf: &mut VecDeque<String>, line: String, limit: usize) {
    if limit == 0 {
        return;
    }
    if buf.len() == limit {
        buf.pop_front();
    }
    buf.push_back(line);
}

fn format_error_summary(event_error: Option<&str>, stderr_tail: &VecDeque<String>) -> Option<String> {
    let tail_joined = stderr_tail
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" | ");

    let combined = match (event_error.map(str::trim).filter(|s| !s.is_empty()), tail_joined.is_empty()) {
        (Some(ev), true) => ev.to_string(),
        (Some(ev), false) => format!("{}; stderr: {}", ev, tail_joined),
        (None, false) => tail_joined,
        (None, true) => return None,
    };

    if combined.chars().count() <= ERROR_SUMMARY_MAX_CHARS {
        Some(combined)
    } else {
        let truncated: String = combined.chars().take(ERROR_SUMMARY_MAX_CHARS).collect();
        Some(format!("{}...", truncated))
    }
}

/// Ask `train_bridge.py` to terminate cleanly via SIGTERM (so it can reap its own process group),
/// then escalate to `SIGKILL` if it does not exit promptly.
async fn terminate_child_cleanly(child: &mut Child) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        let _ = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;

        if tokio::time::timeout(Duration::from_secs(8), child.wait())
            .await
            .is_ok()
        {
            return;
        }
    }

    let _ = child.kill().await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn make_py_env(
        path: &str,
        has_mlx: bool,
        has_torch: bool,
        has_unsloth: bool,
        has_trl: bool,
    ) -> DetectedPythonEnv {
        DetectedPythonEnv {
            path: path.to_string(),
            label: "test".to_string(),
            has_mlx,
            has_torch,
            has_vllm: false,
            has_sglang: false,
            has_trtllm: false,
            has_unsloth,
            has_trl,
        }
    }

    fn make_hw(envs: Vec<DetectedPythonEnv>) -> HardwareInfo {
        HardwareInfo {
            os: "macos".to_string(),
            arch: "aarch64".to_string(),
            cpu_cores: 8,
            system_ram_gb: 32.0,
            is_apple_silicon: true,
            has_nvidia_rtx: false,
            has_amd_rocm: false,
            gpus: Vec::new(),
            detected_python_envs: envs,
            available_train_backends: Vec::new(),
            available_serve_engines: Vec::new(),
            recommended_train_backend: "mlx".to_string(),
            recommended_serve_engine: "mlx".to_string(),
        }
    }

    fn make_job(id: &str, started_at: &str, status: JobStatus) -> FinetuneJob {
        FinetuneJob {
            id: id.to_string(),
            config: FinetuneConfig::default(),
            status,
            started_at: started_at.to_string(),
            finished_at: None,
            progress_pct: 0.0,
            current_step: 0,
            total_steps: 0,
            last_loss: None,
            log_path: format!("/tmp/{}.log", id),
            pid: None,
            error: None,
        }
    }

    #[test]
    fn test_select_python_for_backend() {
        let hw = make_hw(vec![
            make_py_env("/Users/me/.data-factory/mlx-venv/bin/python3", true, false, false, false),
            make_py_env("/opt/torch-venv/bin/python3", false, true, false, false),
            make_py_env("/opt/trl-venv/bin/python3", false, true, false, true),
            make_py_env("/opt/unsloth-venv/bin/python3", false, true, true, true),
        ]);

        assert_eq!(
            JobManager::select_python_for_backend(&hw, FinetuneBackend::Mlx),
            "/Users/me/.data-factory/mlx-venv/bin/python3"
        );
        assert_eq!(
            JobManager::select_python_for_backend(&hw, FinetuneBackend::Unsloth),
            "/opt/unsloth-venv/bin/python3"
        );
        assert_eq!(
            JobManager::select_python_for_backend(&hw, FinetuneBackend::Trl),
            "/opt/trl-venv/bin/python3"
        );
        assert_eq!(
            JobManager::select_python_for_backend(&hw, FinetuneBackend::DeepSpeed),
            "/opt/trl-venv/bin/python3"
        );

        // Unsloth falls back to torch when unsloth is absent.
        let torch_only = make_hw(vec![make_py_env("/opt/torch/bin/python3", false, true, false, false)]);
        assert_eq!(
            JobManager::select_python_for_backend(&torch_only, FinetuneBackend::Unsloth),
            "/opt/torch/bin/python3"
        );
        assert_eq!(
            JobManager::select_python_for_backend(&torch_only, FinetuneBackend::LlamaFactory),
            "/opt/torch/bin/python3"
        );
        assert_eq!(
            JobManager::select_python_for_backend(&torch_only, FinetuneBackend::Mlx),
            "python3"
        );

        // Empty environments fall back to system python3.
        let empty_hw = make_hw(Vec::new());
        assert_eq!(
            JobManager::select_python_for_backend(&empty_hw, FinetuneBackend::Axolotl),
            "python3"
        );
    }

    #[test]
    fn test_locate_train_bridge() {
        let located = JobManager::locate_train_bridge();
        assert!(located.is_some(), "expected bridges/train_bridge.py to be found");
        let path = located.unwrap();
        assert!(path.is_file());
        assert_eq!(
            path.file_name().and_then(|n| n.to_str()),
            Some("train_bridge.py")
        );
    }

    #[test]
    fn test_parse_bridge_event_and_apply() {
        // Non-event lines return None.
        assert!(parse_bridge_event("Iter 10: Train loss 1.234").is_none());
        assert!(parse_bridge_event("[PANYAFORGE_EVENT] not-json").is_none());

        let mut job = make_job("job-1", "2026-12-26T00:00:00Z", JobStatus::Running);

        let start_ev = parse_bridge_event(
            r#"[PANYAFORGE_EVENT] {"event":"start","backend":"mlx","total":20,"dry_run":false}"#,
        )
        .expect("start event should parse");
        apply_bridge_event_to_job(&mut job, &start_ev);
        assert_eq!(job.total_steps, 20);
        assert_eq!(job.current_step, 0);

        let step_ev = parse_bridge_event(
            r#"[PANYAFORGE_EVENT] {"event":"step","step":5,"total":20,"loss":1.425,"progress_pct":25.0}"#,
        )
        .expect("step event should parse");
        apply_bridge_event_to_job(&mut job, &step_ev);
        assert_eq!(job.current_step, 5);
        assert_eq!(job.total_steps, 20);
        assert_eq!(job.last_loss, Some(1.425));
        assert!((job.progress_pct - 25.0).abs() < 1e-6);

        // Step event without explicit progress_pct computes percentage from step/total.
        let inferred_ev = parse_bridge_event(
            r#"[PANYAFORGE_EVENT] {"event":"step","step":10,"loss":0.95}"#,
        )
        .expect("inferred pct step event should parse");
        apply_bridge_event_to_job(&mut job, &inferred_ev);
        assert_eq!(job.current_step, 10);
        assert_eq!(job.last_loss, Some(0.95));
        assert!((job.progress_pct - 50.0).abs() < 1e-6);

        // Error event captures error message.
        let err_ev = parse_bridge_event(
            r#"[PANYAFORGE_EVENT] {"event":"error","message":"CUDA OOM"}"#,
        )
        .expect("error event should parse");
        apply_bridge_event_to_job(&mut job, &err_ev);
        assert_eq!(job.error.as_deref(), Some("CUDA OOM"));
    }

    #[test]
    fn test_list_jobs_and_read_logs_safety() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let j_old = make_job("job-old", "2026-12-25T10:00:00Z", JobStatus::Completed);
        let j_new = make_job("job-new", "2026-12-26T10:00:00Z", JobStatus::Running);
        persist_job(&paths.jobs.join("job-old.json"), &j_old).unwrap();
        persist_job(&paths.jobs.join("job-new.json"), &j_new).unwrap();
        // Bridge manifest must be ignored by list_jobs.
        fs::write(paths.jobs.join("job-new.bridge.json"), r#"{"backend":"mlx"}"#).unwrap();

        let mgr = JobManager::new();
        let listed = mgr.list_jobs(&paths);
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, "job-new");
        assert_eq!(listed[1].id, "job-old");

        // Log reading + path traversal rejection.
        fs::write(paths.jobs.join("job-new.log"), "l1\nl2\nl3\nl4\n").unwrap();
        assert_eq!(
            mgr.read_job_logs(&paths, "job-new", 2).unwrap(),
            vec!["l3".to_string(), "l4".to_string()]
        );
        assert!(mgr.read_job_logs(&paths, "../../etc/passwd", 10).is_err());
        assert!(mgr.get_job(&paths, "../job-new").is_none());
    }

    #[tokio::test]
    async fn test_start_job_rejects_invalid_config() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let mgr = JobManager::new();

        let invalid_cases = [
            FinetuneConfig {
                base_model: "   ".to_string(),
                ..FinetuneConfig::default()
            },
            FinetuneConfig {
                base_model: "org/model\0bad".to_string(),
                ..FinetuneConfig::default()
            },
            FinetuneConfig {
                epochs: 0,
                ..FinetuneConfig::default()
            },
            FinetuneConfig {
                batch_size: 0,
                ..FinetuneConfig::default()
            },
            FinetuneConfig {
                grad_accum: 0,
                ..FinetuneConfig::default()
            },
            FinetuneConfig {
                max_seq_len: 32,
                ..FinetuneConfig::default()
            },
            FinetuneConfig {
                learning_rate: 0.0,
                ..FinetuneConfig::default()
            },
            FinetuneConfig {
                learning_rate: -1e-4,
                ..FinetuneConfig::default()
            },
            FinetuneConfig {
                learning_rate: f64::NAN,
                ..FinetuneConfig::default()
            },
            FinetuneConfig {
                learning_rate: f64::INFINITY,
                ..FinetuneConfig::default()
            },
        ];

        for cfg in invalid_cases {
            assert!(
                mgr.start_job(&paths, cfg).await.is_err(),
                "expected invalid FinetuneConfig to be rejected"
            );
        }
        assert!(mgr.list_jobs(&paths).is_empty());
    }

    #[tokio::test]
    async fn test_start_job_dry_run_end_to_end() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let written = crate::collect::save_session(
            &paths,
            "claude",
            "dry-run-sess",
            vec![
                crate::types::MessageRecord {
                    source: "claude".to_string(),
                    session: "dry-run-sess".to_string(),
                    role: "user".to_string(),
                    text: "Explain what LoRA does in one sentence.".to_string(),
                    ts: Some("2026-12-26T00:00:00Z".to_string()),
                    model: Some("test-model".to_string()),
                    cwd: None,
                    tool_calls: Vec::new(),
                },
                crate::types::MessageRecord {
                    source: "claude".to_string(),
                    session: "dry-run-sess".to_string(),
                    role: "assistant".to_string(),
                    text: "LoRA freezes base weights and trains compact low-rank adapter matrices."
                        .to_string(),
                    ts: Some("2026-12-26T00:00:01Z".to_string()),
                    model: Some("test-model".to_string()),
                    cwd: None,
                    tool_calls: Vec::new(),
                },
            ],
        )
        .unwrap();
        assert_eq!(written, 2);

        let dry_run_cfg = FinetuneConfig {
            dry_run: true,
            ..FinetuneConfig::default()
        };

        let mgr = JobManager::new();
        let started = mgr.start_job(&paths, dry_run_cfg).await.unwrap();

        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(20);
        let finished = loop {
            let current = mgr
                .get_job(&paths, &started.id)
                .expect("started job should be retrievable");
            if matches!(
                current.status,
                JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
            ) {
                break current;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for dry-run job {} to finish (last status: {:?})",
                started.id,
                current.status
            );
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        };

        assert_eq!(
            finished.status,
            JobStatus::Completed,
            "expected dry-run job to complete cleanly, error={:?}",
            finished.error
        );
        assert!(
            finished.progress_pct >= 100.0,
            "expected progress_pct >= 100.0, got {}",
            finished.progress_pct
        );

        let logs = mgr.read_job_logs(&paths, &started.id, 200).unwrap();
        assert!(
            logs.iter().any(|line| line.contains(BRIDGE_EVENT_PREFIX)),
            "expected job logs to contain {}, got {:?}",
            BRIDGE_EVENT_PREFIX,
            logs
        );
    }
}
