use anyhow::{bail, Context, Result};
use chrono::Utc;
use regex::Regex;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader as StdBufReader};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, OnceLock, RwLock};
#[cfg(unix)]
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, Command};
use tokio::sync::{broadcast, oneshot};
use uuid::Uuid;

use crate::config::{atomic_write, clean_name, safe_join, StorePaths};
use crate::types::{
    DetectedPythonEnv, FinetuneBackend, FinetuneConfig, FinetuneExportResult, FinetuneJob,
    FinetuneMethod, FinetuneParadigm, HardwareInfo, JobStatus,
};

const BRIDGE_EVENT_PREFIX: &str = "[PANYAFORGE_EVENT]";
const EVENT_CHANNEL_CAPACITY: usize = 256;
const STDERR_TAIL_LIMIT: usize = 24;
const ERROR_SUMMARY_MAX_CHARS: usize = 1_200;

/// Structured progress/status event emitted by PanyaForge's native Rust training runner.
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

/// Native CLI command specification built directly in pure Rust for a training backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeTrainCommand {
    pub program: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
}

impl NativeTrainCommand {
    /// Return the full argv list `[program, args...]`.
    pub fn argv(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(1 + self.args.len());
        out.push(self.program.clone());
        out.extend(self.args.iter().cloned());
        out
    }
}

/// Parse a `[PANYAFORGE_EVENT] {...}` line emitted by the training runner.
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

/// Pure-Rust async fine-tuning job manager supervising native CLI training backends directly.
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

    /// Legacy compatibility hook — training now runs 100% natively in pure Rust without any
    /// external bridge script, so this always returns `None`.
    pub fn locate_train_bridge() -> Option<PathBuf> {
        None
    }

    /// Choose the best environment binary path from detected environments for `backend`.
    /// Used to locate co-located native CLI tools (e.g., `mlx_lm.lora`, `trl`,
    /// `llamafactory-cli`, `axolotl`, `tune`, `deepspeed`, `swift`) inside a virtualenv `bin/`.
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

    /// Build the native CLI command for `cfg.backend` in pure Rust (zero bridge script).
    #[allow(clippy::too_many_arguments)]
    pub fn build_native_train_command(
        cfg: &FinetuneConfig,
        train_path: &str,
        val_path: Option<&str>,
        output_dir: &str,
        config_path: Option<&str>,
        script_path: Option<&str>,
        venv_bin_dir: Option<&Path>,
        materialize: bool,
    ) -> Result<NativeTrainCommand> {
        let out_dir = Path::new(output_dir);
        let num_gpus = cfg.num_gpus.max(1);
        let mut env_vars = vec![("PYTHONUNBUFFERED".to_string(), "1".to_string())];

        match cfg.backend {
            FinetuneBackend::Mlx => {
                let (program, mut args) = if let Some(bin) = resolve_cli("mlx_lm.lora", venv_bin_dir) {
                    (bin, Vec::new())
                } else if let Some(bin) = resolve_cli("mlx_lm", venv_bin_dir) {
                    (bin, vec!["lora".to_string()])
                } else {
                    ("mlx_lm.lora".to_string(), Vec::new())
                };

                if let Some(cp) = config_path.filter(|s| !s.trim().is_empty()) {
                    args.push("--config".to_string());
                    args.push(cp.to_string());
                } else {
                    let data_dir = Path::new(train_path)
                        .parent()
                        .unwrap_or_else(|| Path::new("."))
                        .display()
                        .to_string();
                    args.extend([
                        "--model".to_string(),
                        cfg.base_model.clone(),
                        "--train".to_string(),
                        "--data".to_string(),
                        data_dir,
                        "--adapter-path".to_string(),
                        output_dir.to_string(),
                        "--batch-size".to_string(),
                        cfg.batch_size.to_string(),
                        "--learning-rate".to_string(),
                        format!("{}", cfg.learning_rate),
                        "--max-seq-length".to_string(),
                        cfg.max_seq_len.to_string(),
                    ]);
                }

                Ok(NativeTrainCommand {
                    program,
                    args,
                    env: env_vars,
                })
            }

            FinetuneBackend::Trl => {
                let trl_bin = resolve_cli("trl", venv_bin_dir).unwrap_or_else(|| "trl".to_string());
                let subcmd = match cfg.paradigm {
                    FinetuneParadigm::Dpo => "dpo",
                    FinetuneParadigm::Orpo | FinetuneParadigm::Simpo => "orpo",
                    FinetuneParadigm::Kto => "kto",
                    FinetuneParadigm::Grpo => "grpo",
                    _ => "sft",
                };

                let mut trl_args = vec![
                    subcmd.to_string(),
                    "--model_name_or_path".to_string(),
                    cfg.base_model.clone(),
                    "--dataset_name".to_string(),
                    train_path.to_string(),
                    "--output_dir".to_string(),
                    output_dir.to_string(),
                    "--num_train_epochs".to_string(),
                    cfg.epochs.to_string(),
                    "--learning_rate".to_string(),
                    format!("{}", cfg.learning_rate),
                    "--per_device_train_batch_size".to_string(),
                    cfg.batch_size.to_string(),
                    "--gradient_accumulation_steps".to_string(),
                    cfg.grad_accum.to_string(),
                    "--max_seq_length".to_string(),
                    cfg.max_seq_len.to_string(),
                    "--logging_steps".to_string(),
                    "1".to_string(),
                ];
                if cfg.method != FinetuneMethod::Full {
                    trl_args.extend([
                        "--use_peft".to_string(),
                        "--lora_r".to_string(),
                        cfg.lora_r.to_string(),
                        "--lora_alpha".to_string(),
                        cfg.lora_alpha.to_string(),
                        "--lora_dropout".to_string(),
                        format!("{}", cfg.lora_dropout),
                    ]);
                }
                if cfg.method == FinetuneMethod::Qlora
                    || (cfg.method != FinetuneMethod::Full && cfg.use_4bit)
                {
                    trl_args.push("--load_in_4bit".to_string());
                }

                if num_gpus > 1 {
                    let accel = resolve_cli("accelerate", venv_bin_dir)
                        .unwrap_or_else(|| "accelerate".to_string());
                    let mut args = vec![
                        "launch".to_string(),
                        "--num_processes".to_string(),
                        num_gpus.to_string(),
                        trl_bin,
                    ];
                    args.extend(trl_args);
                    Ok(NativeTrainCommand {
                        program: accel,
                        args,
                        env: env_vars,
                    })
                } else {
                    Ok(NativeTrainCommand {
                        program: trl_bin,
                        args: trl_args,
                        env: env_vars,
                    })
                }
            }

            FinetuneBackend::Unsloth => {
                if let Some(sp) = script_path.filter(|s| !s.trim().is_empty()) {
                    env_vars.push(("DRY_RUN".to_string(), if cfg.dry_run { "1" } else { "0" }.to_string()));
                    let bash = resolve_cli("bash", None).unwrap_or_else(|| "bash".to_string());
                    Ok(NativeTrainCommand {
                        program: bash,
                        args: vec![sp.to_string()],
                        env: env_vars,
                    })
                } else {
                    let trl_bin =
                        resolve_cli("trl", venv_bin_dir).unwrap_or_else(|| "trl".to_string());
                    Ok(NativeTrainCommand {
                        program: trl_bin,
                        args: vec![
                            "sft".to_string(),
                            "--model_name_or_path".to_string(),
                            cfg.base_model.clone(),
                            "--dataset_name".to_string(),
                            train_path.to_string(),
                            "--output_dir".to_string(),
                            output_dir.to_string(),
                            "--num_train_epochs".to_string(),
                            cfg.epochs.to_string(),
                            "--learning_rate".to_string(),
                            format!("{}", cfg.learning_rate),
                            "--per_device_train_batch_size".to_string(),
                            cfg.batch_size.to_string(),
                            "--gradient_accumulation_steps".to_string(),
                            cfg.grad_accum.to_string(),
                            "--max_seq_length".to_string(),
                            cfg.max_seq_len.to_string(),
                        ],
                        env: env_vars,
                    })
                }
            }

            FinetuneBackend::LlamaFactory => {
                let cli = resolve_cli("llamafactory-cli", venv_bin_dir)
                    .unwrap_or_else(|| "llamafactory-cli".to_string());
                let target_cfg = config_path
                    .filter(|s| !s.trim().is_empty())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| out_dir.join("llamafactory.yaml").display().to_string());

                if config_path.filter(|s| !s.trim().is_empty()).is_none() && materialize {
                    let stage = match cfg.paradigm {
                        FinetuneParadigm::Dpo => "dpo",
                        FinetuneParadigm::Orpo => "orpo",
                        FinetuneParadigm::Kto => "kto",
                        FinetuneParadigm::Cpt => "pt",
                        _ => "sft",
                    };
                    let mut yaml_lines = vec![
                        format!("model_name_or_path: {}", cfg.base_model),
                        format!("stage: {stage}"),
                        "do_train: true".to_string(),
                        format!(
                            "finetuning_type: {}",
                            if cfg.method == FinetuneMethod::Full {
                                "full"
                            } else {
                                "lora"
                            }
                        ),
                        format!("lora_rank: {}", cfg.lora_r),
                        format!("lora_alpha: {}", cfg.lora_alpha),
                        format!("lora_dropout: {}", cfg.lora_dropout),
                        format!("output_dir: {output_dir}"),
                        format!("per_device_train_batch_size: {}", cfg.batch_size),
                        format!("gradient_accumulation_steps: {}", cfg.grad_accum),
                        format!("learning_rate: {}", cfg.learning_rate),
                        format!("num_train_epochs: {}", cfg.epochs),
                        format!("cutoff_len: {}", cfg.max_seq_len),
                        "logging_steps: 1".to_string(),
                    ];
                    if cfg.method == FinetuneMethod::Qlora || cfg.use_4bit {
                        yaml_lines.push("quantization_bit: 4".to_string());
                    }
                    let target_path = Path::new(&target_cfg);
                    if let Some(parent) = target_path.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    let yaml_body = format!("{}\n", yaml_lines.join("\n"));
                    atomic_write(target_path, yaml_body.as_bytes())?;
                }

                Ok(NativeTrainCommand {
                    program: cli,
                    args: vec!["train".to_string(), target_cfg],
                    env: env_vars,
                })
            }

            FinetuneBackend::Axolotl => {
                let target_cfg = config_path
                    .filter(|s| !s.trim().is_empty())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| out_dir.join("axolotl.yaml").display().to_string());

                if num_gpus > 1 {
                    let accel = resolve_cli("accelerate", venv_bin_dir)
                        .unwrap_or_else(|| "accelerate".to_string());
                    Ok(NativeTrainCommand {
                        program: accel,
                        args: vec![
                            "launch".to_string(),
                            "--num_processes".to_string(),
                            num_gpus.to_string(),
                            "-m".to_string(),
                            "axolotl.cli.train".to_string(),
                            target_cfg,
                        ],
                        env: env_vars,
                    })
                } else {
                    let axolotl = resolve_cli("axolotl", venv_bin_dir)
                        .unwrap_or_else(|| "axolotl".to_string());
                    Ok(NativeTrainCommand {
                        program: axolotl,
                        args: vec!["train".to_string(), target_cfg],
                        env: env_vars,
                    })
                }
            }

            FinetuneBackend::Torchtune => {
                let tune =
                    resolve_cli("tune", venv_bin_dir).unwrap_or_else(|| "tune".to_string());
                let recipe = match (cfg.paradigm, cfg.method, num_gpus > 1) {
                    (FinetuneParadigm::Dpo, _, true) => "dpo_distributed",
                    (FinetuneParadigm::Dpo, _, false) => "dpo_single_device",
                    (_, FinetuneMethod::Full, true) => "full_finetune_distributed",
                    (_, FinetuneMethod::Full, false) => "full_finetune_single_device",
                    (_, _, true) => "lora_finetune_distributed",
                    (_, _, false) => "lora_finetune_single_device",
                };

                let mut args = vec!["run".to_string()];
                if num_gpus > 1 {
                    args.push("--nproc_per_node".to_string());
                    args.push(num_gpus.to_string());
                }
                args.push(recipe.to_string());
                if let Some(cp) = config_path.filter(|s| !s.trim().is_empty()) {
                    args.push("--config".to_string());
                    args.push(cp.to_string());
                } else {
                    args.extend([
                        format!("output_dir={output_dir}"),
                        format!("epochs={}", cfg.epochs),
                        format!("batch_size={}", cfg.batch_size),
                        format!("gradient_accumulation_steps={}", cfg.grad_accum),
                    ]);
                }

                Ok(NativeTrainCommand {
                    program: tune,
                    args,
                    env: env_vars,
                })
            }

            FinetuneBackend::Verl => {
                if let Some(sp) = script_path.filter(|s| !s.trim().is_empty()) {
                    env_vars.push(("DRY_RUN".to_string(), if cfg.dry_run { "1" } else { "0" }.to_string()));
                    let bash = resolve_cli("bash", None).unwrap_or_else(|| "bash".to_string());
                    Ok(NativeTrainCommand {
                        program: bash,
                        args: vec![sp.to_string()],
                        env: env_vars,
                    })
                } else {
                    let torchrun = resolve_cli("torchrun", venv_bin_dir)
                        .unwrap_or_else(|| "torchrun".to_string());
                    let half_len = (cfg.max_seq_len / 2).max(128);
                    let mut args = vec![
                        "--nproc_per_node".to_string(),
                        num_gpus.to_string(),
                        "-m".to_string(),
                        "verl.trainer.main_ppo".to_string(),
                        "algorithm.adv_estimator=grpo".to_string(),
                        format!("data.train_files={train_path}"),
                        format!("actor_rollout_ref.model.path={}", cfg.base_model),
                        format!("actor_rollout_ref.actor.optim.lr={}", cfg.learning_rate),
                        format!("data.train_batch_size={}", cfg.batch_size),
                        format!("data.max_prompt_length={half_len}"),
                        format!("data.max_response_length={half_len}"),
                        format!("trainer.total_epochs={}", cfg.epochs),
                        format!("trainer.n_gpus_per_node={num_gpus}"),
                        format!("trainer.default_local_dir={output_dir}"),
                    ];
                    if let Some(vp) = val_path.filter(|s| !s.trim().is_empty()) {
                        args.push(format!("data.val_files={vp}"));
                    }
                    if let Some(cp) = config_path.filter(|s| !s.trim().is_empty()) {
                        let cp_path = Path::new(cp);
                        if let Some(parent) = cp_path.parent() {
                            args.push("--config-path".to_string());
                            args.push(parent.display().to_string());
                        }
                        if let Some(stem) = cp_path.file_stem().and_then(|s| s.to_str()) {
                            args.push("--config-name".to_string());
                            args.push(stem.to_string());
                        }
                    }
                    Ok(NativeTrainCommand {
                        program: torchrun,
                        args,
                        env: env_vars,
                    })
                }
            }

            FinetuneBackend::DeepSpeed => {
                if let Some(sp) = script_path.filter(|s| !s.trim().is_empty()) {
                    env_vars.push(("DRY_RUN".to_string(), if cfg.dry_run { "1" } else { "0" }.to_string()));
                    let bash = resolve_cli("bash", None).unwrap_or_else(|| "bash".to_string());
                    Ok(NativeTrainCommand {
                        program: bash,
                        args: vec![sp.to_string()],
                        env: env_vars,
                    })
                } else {
                    let ds_cli = resolve_cli("deepspeed", venv_bin_dir)
                        .unwrap_or_else(|| "deepspeed".to_string());
                    let ds_cfg = config_path
                        .filter(|s| !s.trim().is_empty())
                        .map(ToString::to_string)
                        .unwrap_or_else(|| out_dir.join("ds_zero2.json").display().to_string());
                    if config_path.filter(|s| !s.trim().is_empty()).is_none() && materialize {
                        let ds_zero2 = json!({
                            "bf16": {"enabled": "auto"},
                            "fp16": {"enabled": "auto"},
                            "zero_optimization": {
                                "stage": 2,
                                "allgather_partitions": true,
                                "allgather_bucket_size": 2e8,
                                "overlap_comm": true,
                                "reduce_scatter": true,
                                "reduce_bucket_size": 2e8,
                                "contiguous_gradients": true,
                            },
                            "gradient_accumulation_steps": "auto",
                            "train_micro_batch_size_per_gpu": "auto",
                        });
                        let ds_path = Path::new(&ds_cfg);
                        if let Some(parent) = ds_path.parent() {
                            fs::create_dir_all(parent)?;
                        }
                        let bytes = serde_json::to_vec_pretty(&ds_zero2)?;
                        atomic_write(ds_path, &bytes)?;
                    }
                    let trl_bin =
                        resolve_cli("trl", venv_bin_dir).unwrap_or_else(|| "trl".to_string());
                    Ok(NativeTrainCommand {
                        program: ds_cli,
                        args: vec![
                            format!("--num_gpus={num_gpus}"),
                            trl_bin,
                            "sft".to_string(),
                            "--model_name_or_path".to_string(),
                            cfg.base_model.clone(),
                            "--dataset_name".to_string(),
                            train_path.to_string(),
                            "--output_dir".to_string(),
                            output_dir.to_string(),
                            "--deepspeed".to_string(),
                            ds_cfg,
                        ],
                        env: env_vars,
                    })
                }
            }

            FinetuneBackend::MsSwift => {
                let swift_cli = resolve_ms_swift_cli(venv_bin_dir)
                    .unwrap_or_else(|| "swift".to_string());
                let subcmd = match cfg.paradigm {
                    FinetuneParadigm::Dpo
                    | FinetuneParadigm::Orpo
                    | FinetuneParadigm::Simpo
                    | FinetuneParadigm::Kto
                    | FinetuneParadigm::Grpo => "rlhf",
                    FinetuneParadigm::Cpt => "pt",
                    _ => "sft",
                };
                let mut args = vec![
                    subcmd.to_string(),
                    "--model".to_string(),
                    cfg.base_model.clone(),
                    "--dataset".to_string(),
                    train_path.to_string(),
                    "--train_type".to_string(),
                    if cfg.method == FinetuneMethod::Full {
                        "full".to_string()
                    } else {
                        "lora".to_string()
                    },
                    "--num_train_epochs".to_string(),
                    cfg.epochs.to_string(),
                    "--learning_rate".to_string(),
                    format!("{}", cfg.learning_rate),
                    "--per_device_train_batch_size".to_string(),
                    cfg.batch_size.to_string(),
                    "--gradient_accumulation_steps".to_string(),
                    cfg.grad_accum.to_string(),
                    "--max_length".to_string(),
                    cfg.max_seq_len.to_string(),
                    "--output_dir".to_string(),
                    output_dir.to_string(),
                    "--logging_steps".to_string(),
                    "1".to_string(),
                ];
                if subcmd == "rlhf" {
                    args.push("--rlhf_type".to_string());
                    args.push(cfg.paradigm.as_str().to_string());
                }
                if let Some(vp) = val_path.filter(|s| !s.trim().is_empty()) {
                    args.push("--val_dataset".to_string());
                    args.push(vp.to_string());
                }
                if cfg.method != FinetuneMethod::Full {
                    args.extend([
                        "--lora_rank".to_string(),
                        cfg.lora_r.to_string(),
                        "--lora_alpha".to_string(),
                        cfg.lora_alpha.to_string(),
                        "--lora_dropout".to_string(),
                        format!("{}", cfg.lora_dropout),
                    ]);
                }
                if cfg.method == FinetuneMethod::Qlora || cfg.use_4bit {
                    args.push("--quant_bits".to_string());
                    args.push("4".to_string());
                }
                if cfg.method == FinetuneMethod::Dora {
                    args.push("--use_dora".to_string());
                    args.push("true".to_string());
                }
                Ok(NativeTrainCommand {
                    program: swift_cli,
                    args,
                    env: env_vars,
                })
            }
        }
    }

    /// Export a fresh dataset + config, persist job metadata, and spawn the native Rust runner.
    pub async fn start_job(
        &self,
        paths: &StorePaths,
        cfg: FinetuneConfig,
    ) -> Result<FinetuneJob> {
        validate_finetune_config(&cfg)?;
        paths.ensure_dirs()?;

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
        let env_bin = Self::select_python_for_backend(&hw, effective_cfg.backend);
        let venv_bin_dir = Path::new(&env_bin)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf);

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
        let script_path = (!export_res.script_path.trim().is_empty())
            .then(|| export_res.script_path.clone())
            .filter(|p| Path::new(p).is_file());

        effective_cfg.dataset_path = Some(train_path.clone());

        let manifest_json_path = paths.jobs.join(format!("{}.bridge.json", job_id));
        let job_json_path = paths.jobs.join(format!("{}.json", job_id));
        let log_path = paths.jobs.join(format!("{}.log", job_id));

        let manifest = json!({
            "job_id": job_id,
            "backend": effective_cfg.backend.as_str(),
            "paradigm": effective_cfg.paradigm.as_str(),
            "method": effective_cfg.method.as_str(),
            "base_model": effective_cfg.base_model,
            "train_path": train_path,
            "val_path": val_path,
            "output_dir": output_dir,
            "config_path": config_path,
            "script_path": script_path,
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
        let manifest_bytes = serde_json::to_vec_pretty(&manifest)
            .context("failed to serialize job manifest JSON")?;
        atomic_write(&manifest_json_path, &manifest_bytes)?;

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
        tokio::spawn(async move {
            manager
                .run_job_task(
                    job_id,
                    effective_cfg,
                    train_path,
                    val_path,
                    output_dir,
                    config_path,
                    script_path,
                    venv_bin_dir,
                    job_json_path,
                    log_path,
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
        cfg: FinetuneConfig,
        train_path: String,
        val_path: Option<String>,
        output_dir: String,
        config_path: Option<String>,
        script_path: Option<String>,
        venv_bin_dir: Option<PathBuf>,
        job_json_path: PathBuf,
        log_path: PathBuf,
        cancel_rx: oneshot::Receiver<()>,
    ) {
        let mut log_file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .await
            .ok();

        let validate_first_n = if cfg.dry_run { 5 } else { 0 };
        let train_path_clone = train_path.clone();
        let dataset_check = tokio::task::spawn_blocking(move || {
            count_nonempty_jsonl_lines(&train_path_clone, validate_first_n)
        })
        .await;

        let (train_file, train_rows) = match dataset_check {
            Ok(Ok(res)) => res,
            Ok(Err(err)) => {
                let msg = format!("dataset validation failed: {err}");
                write_event_line(
                    &mut log_file,
                    &json!({"event": "error", "message": msg}),
                )
                .await;
                write_event_line(
                    &mut log_file,
                    &json!({"event": "done", "status": "failed", "dry_run": cfg.dry_run, "exit_code": 1, "error": msg}),
                )
                .await;
                if let Some(file) = log_file.as_mut() {
                    let _ = file.flush().await;
                }
                self.remove_cancel_tx(&job_id);
                self.update_and_broadcast(&job_id, &job_json_path, |job| {
                    job.status = JobStatus::Failed;
                    job.finished_at = Some(Utc::now().to_rfc3339());
                    job.error = Some(msg.clone());
                });
                return;
            }
            Err(err) => {
                let msg = format!("dataset validation worker panicked: {err}");
                write_log_line(&mut log_file, &format!("[error] {msg}")).await;
                self.remove_cancel_tx(&job_id);
                self.update_and_broadcast(&job_id, &job_json_path, |job| {
                    job.status = JobStatus::Failed;
                    job.finished_at = Some(Utc::now().to_rfc3339());
                    job.error = Some(msg.clone());
                });
                return;
            }
        };

        let materialize = !cfg.dry_run;
        let native_cmd = match Self::build_native_train_command(
            &cfg,
            &train_path,
            val_path.as_deref(),
            &output_dir,
            config_path.as_deref(),
            script_path.as_deref(),
            venv_bin_dir.as_deref(),
            materialize,
        ) {
            Ok(cmd) => cmd,
            Err(err) => {
                let msg = format!("failed to build native training command: {err}");
                write_event_line(&mut log_file, &json!({"event": "error", "message": msg})).await;
                self.remove_cancel_tx(&job_id);
                self.update_and_broadcast(&job_id, &job_json_path, |job| {
                    job.status = JobStatus::Failed;
                    job.finished_at = Some(Utc::now().to_rfc3339());
                    job.error = Some(msg.clone());
                });
                return;
            }
        };

        let argv = native_cmd.argv();

        // Pure-Rust dry-run mode: validate config/dataset, emit structured [PANYAFORGE_EVENT]
        // plan lines into log_path, and complete cleanly with zero external subprocesses.
        if cfg.dry_run {
            self.update_and_broadcast(&job_id, &job_json_path, |job| {
                job.status = JobStatus::Running;
                job.total_steps = 2;
            });

            write_event_line(
                &mut log_file,
                &json!({
                    "event": "start",
                    "backend": cfg.backend.as_str(),
                    "paradigm": cfg.paradigm.as_str(),
                    "method": cfg.method.as_str(),
                    "dry_run": true,
                    "train_path": train_file.display().to_string(),
                    "train_rows": train_rows,
                    "total": 2,
                    "command": argv,
                }),
            )
            .await;

            write_event_line(
                &mut log_file,
                &json!({
                    "event": "step",
                    "step": 1,
                    "total": 2,
                    "loss": Value::Null,
                    "progress_pct": 50.0,
                    "message": format!("Validated config and dataset ({train_rows} non-empty rows)"),
                }),
            )
            .await;

            self.update_and_broadcast(&job_id, &job_json_path, |job| {
                job.current_step = 1;
                job.total_steps = 2;
                job.progress_pct = 50.0;
            });

            write_event_line(
                &mut log_file,
                &json!({
                    "event": "step",
                    "step": 2,
                    "total": 2,
                    "loss": Value::Null,
                    "progress_pct": 100.0,
                    "message": format!("Planned native {} launch command", cfg.backend.as_str()),
                }),
            )
            .await;

            write_event_line(
                &mut log_file,
                &json!({
                    "event": "done",
                    "status": "completed",
                    "dry_run": true,
                    "exit_code": 0,
                    "train_rows": train_rows,
                    "output_dir": output_dir,
                    "command": argv,
                }),
            )
            .await;

            if let Some(file) = log_file.as_mut() {
                let _ = file.flush().await;
            }
            self.remove_cancel_tx(&job_id);
            self.update_and_broadcast(&job_id, &job_json_path, |job| {
                job.status = JobStatus::Completed;
                job.current_step = 2;
                job.total_steps = 2;
                job.progress_pct = 100.0;
                job.finished_at = Some(Utc::now().to_rfc3339());
            });
            return;
        }

        if let Err(err) = fs::create_dir_all(&output_dir) {
            let msg = format!("failed to create output_dir {}: {}", output_dir, err);
            write_event_line(&mut log_file, &json!({"event": "error", "message": msg})).await;
            self.remove_cancel_tx(&job_id);
            self.update_and_broadcast(&job_id, &job_json_path, |job| {
                job.status = JobStatus::Failed;
                job.finished_at = Some(Utc::now().to_rfc3339());
                job.error = Some(msg.clone());
            });
            return;
        }

        let est_total = estimate_total_steps(&cfg, train_rows);
        write_event_line(
            &mut log_file,
            &json!({
                "event": "start",
                "backend": cfg.backend.as_str(),
                "paradigm": cfg.paradigm.as_str(),
                "method": cfg.method.as_str(),
                "dry_run": false,
                "train_path": train_file.display().to_string(),
                "train_rows": train_rows,
                "total": est_total,
                "command": argv,
            }),
        )
        .await;

        let mut cmd = Command::new(&native_cmd.program);
        cmd.args(&native_cmd.args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for (k, v) in &native_cmd.env {
            cmd.env(k, v);
        }

        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(err) => {
                let msg = format!("failed to launch {}: {}", native_cmd.program, err);
                write_event_line(&mut log_file, &json!({"event": "error", "message": msg})).await;
                write_event_line(
                    &mut log_file,
                    &json!({
                        "event": "done",
                        "status": "failed",
                        "dry_run": false,
                        "exit_code": 127,
                        "command": argv,
                        "output_dir": output_dir,
                        "error": msg,
                    }),
                )
                .await;
                if let Some(file) = log_file.as_mut() {
                    let _ = file.flush().await;
                }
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
            job.total_steps = est_total;
            job.pid = child_pid;
        });

        let mut progress_parser = NativeProgressParser::new(est_total, cfg.epochs.max(1));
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
                            } else if let Some(ev) = progress_parser.parse_line(&line) {
                                write_event_line(
                                    &mut log_file,
                                    &json!({
                                        "event": "step",
                                        "step": ev.step,
                                        "total": ev.total,
                                        "loss": ev.loss,
                                        "progress_pct": ev.progress_pct,
                                    }),
                                )
                                .await;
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
                            if let Some(ev) = progress_parser.parse_line(&line) {
                                self.update_and_broadcast(&job_id, &job_json_path, |job| {
                                    apply_bridge_event_to_job(job, &ev);
                                });
                            }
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

        let finished_at = Utc::now().to_rfc3339();
        let stderr_summary = format_error_summary(event_error.as_deref(), &stderr_tail);

        let (final_status, exit_code, final_error) = if cancelled {
            (JobStatus::Cancelled, Some(143), None)
        } else {
            match &wait_result {
                Some(Ok(status)) if status.success() => (JobStatus::Completed, status.code(), None),
                Some(Ok(status)) => {
                    let code_note = status
                        .code()
                        .map(|c| format!("exit code {}", c))
                        .unwrap_or_else(|| "terminated by signal".to_string());
                    let err = match &stderr_summary {
                        Some(detail) => format!("{} ({})", detail, code_note),
                        None => format!("{} training process failed ({})", cfg.backend.as_str(), code_note),
                    };
                    (JobStatus::Failed, status.code(), Some(err))
                }
                Some(Err(err)) => (
                    JobStatus::Failed,
                    None,
                    Some(format!("failed waiting on training process: {}", err)),
                ),
                None => (
                    JobStatus::Failed,
                    None,
                    stderr_summary
                        .clone()
                        .or_else(|| Some("training process exited unexpectedly".to_string())),
                ),
            }
        };

        let done_status_str = match final_status {
            JobStatus::Completed => "completed",
            JobStatus::Cancelled => "cancelled",
            _ => "failed",
        };
        write_event_line(
            &mut log_file,
            &json!({
                "event": "done",
                "status": done_status_str,
                "dry_run": false,
                "exit_code": exit_code,
                "command": argv,
                "output_dir": output_dir,
                "last_step": progress_parser.step,
                "last_loss": progress_parser.last_loss,
                "error": final_error,
            }),
        )
        .await;

        if let Some(file) = log_file.as_mut() {
            let _ = file.flush().await;
        }
        self.remove_cancel_tx(&job_id);

        self.update_and_broadcast(&job_id, &job_json_path, |job| {
            job.finished_at = Some(finished_at.clone());
            job.status = final_status;
            if final_status == JobStatus::Completed {
                job.progress_pct = 100.0;
            }
            if final_error.is_some() {
                job.error = final_error.clone();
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

/// Pure-Rust streaming log parser for MLX, TRL/Transformers, tqdm, and generic `step/loss` output.
struct NativeProgressParser {
    step: u64,
    total: u64,
    total_epochs: u32,
    last_loss: Option<f64>,
}

impl NativeProgressParser {
    fn new(estimated_total: u64, total_epochs: u32) -> Self {
        Self {
            step: 0,
            total: estimated_total.max(1),
            total_epochs: total_epochs.max(1),
            last_loss: None,
        }
    }

    fn parse_line(&mut self, line: &str) -> Option<BridgeEvent> {
        static RE_MLX_TRAIN: OnceLock<Regex> = OnceLock::new();
        static RE_STEP_TOTAL: OnceLock<Regex> = OnceLock::new();
        static RE_TQDM_FRAC: OnceLock<Regex> = OnceLock::new();
        static RE_STEP_ONLY: OnceLock<Regex> = OnceLock::new();
        static RE_LOSS_KV: OnceLock<Regex> = OnceLock::new();
        static RE_EPOCH_KV: OnceLock<Regex> = OnceLock::new();

        let re_mlx = RE_MLX_TRAIN.get_or_init(|| {
            Regex::new(r"(?i)\bIter\s+(\d+)\s*:\s*Train\s+loss\s+([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)")
                .expect("valid mlx regex")
        });
        let re_step_total = RE_STEP_TOTAL.get_or_init(|| {
            Regex::new(r"(?i)\b(?:step|iter|iteration)\s*[:=]?\s*(\d+)\s*/\s*(\d+)\b")
                .expect("valid step/total regex")
        });
        let re_tqdm = RE_TQDM_FRAC.get_or_init(|| {
            Regex::new(r"\b(\d+)%\s*\|[^|]*\|\s*(\d+)\s*/\s*(\d+)\b")
                .expect("valid tqdm regex")
        });
        let re_step_only = RE_STEP_ONLY.get_or_init(|| {
            Regex::new(r"(?i)\b(?:global_step|step|iter)\s*[:=]\s*(\d+)\b")
                .expect("valid step_only regex")
        });
        let re_loss_kv = RE_LOSS_KV.get_or_init(|| {
            Regex::new(
                r#"(?i)(?:['"]?(?:train[_/])?loss['"]?)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)"#,
            )
            .expect("valid loss regex")
        });
        let re_epoch_kv = RE_EPOCH_KV.get_or_init(|| {
            Regex::new(r#"(?i)(?:['"]?epoch['"]?)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)"#)
                .expect("valid epoch regex")
        });

        let mut step: Option<u64> = None;
        let mut total: Option<u64> = None;
        let mut loss: Option<f64> = None;

        if let Some(caps) = re_mlx.captures(line) {
            step = caps[1].parse().ok();
            loss = caps[2].parse::<f64>().ok().filter(|f| f.is_finite());
        }

        if let Some(caps) = re_step_total.captures(line) {
            step = caps[1].parse().ok();
            total = caps[2].parse().ok();
        } else if let Some(caps) = re_tqdm.captures(line) {
            step = caps[2].parse().ok();
            total = caps[3].parse().ok();
        } else if step.is_none() {
            if let Some(caps) = re_step_only.captures(line) {
                step = caps[1].parse().ok();
            }
        }

        if loss.is_none() {
            if let Some(caps) = re_loss_kv.captures(line) {
                loss = caps[1].parse::<f64>().ok().filter(|f| f.is_finite());
            }
        }

        if step.is_none() && loss.is_some() {
            if let Some(caps) = re_epoch_kv.captures(line) {
                if let Ok(ep) = caps[1].parse::<f64>() {
                    if ep.is_finite() && ep >= 0.0 {
                        let inferred = ((ep / f64::from(self.total_epochs)) * self.total as f64)
                            .round() as u64;
                        step = Some(inferred.max(self.step + 1));
                    }
                }
            }
        }

        if step.is_none() && loss.is_none() {
            return None;
        }

        if let Some(t) = total.filter(|&t| t > 0) {
            self.total = t;
        }
        if let Some(s) = step {
            self.step = s;
        } else if loss.is_some() {
            self.step += 1;
        }
        if let Some(l) = loss {
            self.last_loss = Some(l);
        }

        let effective_total = self.total.max(self.step).max(1);
        let pct = (((self.step as f64 / effective_total as f64) * 100.0).min(100.0) * 100.0).round()
            / 100.0;

        Some(BridgeEvent {
            event: "step".to_string(),
            step: Some(self.step),
            total: Some(effective_total),
            loss: loss.or(self.last_loss),
            progress_pct: Some(pct),
            status: None,
            message: None,
            error: None,
            exit_code: None,
        })
    }
}

fn count_nonempty_jsonl_lines(path_str: &str, validate_first_n: usize) -> Result<(PathBuf, usize)> {
    let p = PathBuf::from(path_str);
    if !p.exists() {
        bail!("train_path does not exist: {}", p.display());
    }
    let target = if p.is_dir() { p.join("train.jsonl") } else { p };
    if !target.is_file() {
        bail!("training dataset file not found: {}", target.display());
    }
    let file = fs::File::open(&target)
        .with_context(|| format!("failed to open dataset {}", target.display()))?;
    let reader = StdBufReader::new(file);
    let mut count = 0usize;
    for (idx, line_res) in reader.lines().enumerate() {
        let raw_line =
            line_res.with_context(|| format!("failed reading dataset {}", target.display()))?;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        count += 1;
        if validate_first_n > 0 && count <= validate_first_n {
            let parsed: Value = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "corrupt JSONL in {} at line {}",
                    target.display(),
                    idx + 1
                )
            })?;
            if !parsed.is_object() {
                bail!(
                    "expected JSON object in {} at line {}",
                    target.display(),
                    idx + 1
                );
            }
        }
    }
    if count == 0 {
        bail!("training dataset {} has 0 non-empty rows", target.display());
    }
    Ok((target, count))
}

fn estimate_total_steps(cfg: &FinetuneConfig, train_rows: usize) -> u64 {
    let eff_batch = (cfg.batch_size as u64)
        .saturating_mul(cfg.grad_accum as u64)
        .saturating_mul(cfg.num_gpus.max(1) as u64)
        .max(1);
    let rows = (train_rows as u64).max(1);
    let steps_per_epoch = rows.div_ceil(eff_batch).max(1);
    steps_per_epoch.saturating_mul(cfg.epochs.max(1) as u64).max(1)
}

fn resolve_cli(name: &str, venv_bin_dir: Option<&Path>) -> Option<String> {
    if let Some(dir) = venv_bin_dir {
        let candidate = dir.join(name);
        if is_executable_file(&candidate) {
            return Some(candidate.display().to_string());
        }
    }
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if is_executable_file(&candidate) {
            return Some(candidate.display().to_string());
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{name}.exe"));
            if exe.is_file() {
                return Some(exe.display().to_string());
            }
        }
    }
    None
}

/// Resolve ModelScope ms-swift CLI while ignoring Apple's `/usr/bin/swift` compiler.
fn resolve_ms_swift_cli(venv_bin_dir: Option<&Path>) -> Option<String> {
    let candidate = resolve_cli("swift", venv_bin_dir)?;
    if is_script_entrypoint(Path::new(&candidate)) {
        Some(candidate)
    } else {
        None
    }
}

fn is_script_entrypoint(path: &Path) -> bool {
    let Ok(bytes) = fs::read(path) else {
        return false;
    };
    let head = &bytes[..bytes.len().min(128)];
    head.starts_with(b"#!")
}

fn is_executable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path)
            .map(|m| m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        true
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

async fn write_event_line(log_file: &mut Option<tokio::fs::File>, payload: &Value) {
    if let Ok(serialized) = serde_json::to_string(payload) {
        write_log_line(log_file, &format!("{BRIDGE_EVENT_PREFIX} {serialized}")).await;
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

/// Ask a running native training child process to terminate cleanly via SIGTERM,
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

        let empty_hw = make_hw(Vec::new());
        assert_eq!(
            JobManager::select_python_for_backend(&empty_hw, FinetuneBackend::Axolotl),
            "python3"
        );
    }

    #[test]
    fn test_locate_train_bridge_returns_none_in_pure_rust_mode() {
        assert!(JobManager::locate_train_bridge().is_none());
    }

    #[test]
    fn test_build_native_train_commands_zero_py_bridge() {
        let dir = tempdir().unwrap();
        let train_jsonl = dir.path().join("train.jsonl").display().to_string();
        let out_dir = dir.path().join("out").display().to_string();
        let cfg_yaml = dir.path().join("train.yaml").display().to_string();

        // MLX
        let mlx_cfg = FinetuneConfig {
            backend: FinetuneBackend::Mlx,
            ..FinetuneConfig::default()
        };
        let mlx_cmd = JobManager::build_native_train_command(
            &mlx_cfg,
            &train_jsonl,
            None,
            &out_dir,
            Some(&cfg_yaml),
            None,
            None,
            false,
        )
        .unwrap();
        assert!(
            mlx_cmd.program.contains("mlx_lm"),
            "unexpected MLX program: {}",
            mlx_cmd.program
        );
        assert!(mlx_cmd.args.contains(&"--config".to_string()));
        assert!(!mlx_cmd.argv().join(" ").contains("train_bridge.py"));

        // TRL (single GPU + multi-GPU)
        let trl_cfg = FinetuneConfig {
            backend: FinetuneBackend::Trl,
            paradigm: FinetuneParadigm::Dpo,
            method: FinetuneMethod::Qlora,
            num_gpus: 1,
            ..FinetuneConfig::default()
        };
        let trl_cmd = JobManager::build_native_train_command(
            &trl_cfg,
            &train_jsonl,
            None,
            &out_dir,
            None,
            None,
            None,
            false,
        )
        .unwrap();
        assert!(trl_cmd.program.ends_with("trl"));
        assert_eq!(trl_cmd.args.first().map(String::as_str), Some("dpo"));
        assert!(trl_cmd.args.contains(&"--load_in_4bit".to_string()));

        // LLaMA-Factory
        let lf_cfg = FinetuneConfig {
            backend: FinetuneBackend::LlamaFactory,
            ..FinetuneConfig::default()
        };
        let lf_cmd = JobManager::build_native_train_command(
            &lf_cfg,
            &train_jsonl,
            None,
            &out_dir,
            Some(&cfg_yaml),
            None,
            None,
            false,
        )
        .unwrap();
        assert!(lf_cmd.program.ends_with("llamafactory-cli"));
        assert_eq!(lf_cmd.args, vec!["train".to_string(), cfg_yaml.clone()]);

        // Axolotl
        let ax_cfg = FinetuneConfig {
            backend: FinetuneBackend::Axolotl,
            num_gpus: 1,
            ..FinetuneConfig::default()
        };
        let ax_cmd = JobManager::build_native_train_command(
            &ax_cfg,
            &train_jsonl,
            None,
            &out_dir,
            Some(&cfg_yaml),
            None,
            None,
            false,
        )
        .unwrap();
        assert!(ax_cmd.program.ends_with("axolotl"));
        assert_eq!(ax_cmd.args, vec!["train".to_string(), cfg_yaml.clone()]);

        // Torchtune
        let tune_cfg = FinetuneConfig {
            backend: FinetuneBackend::Torchtune,
            num_gpus: 2,
            ..FinetuneConfig::default()
        };
        let tune_cmd = JobManager::build_native_train_command(
            &tune_cfg,
            &train_jsonl,
            None,
            &out_dir,
            Some(&cfg_yaml),
            None,
            None,
            false,
        )
        .unwrap();
        assert!(tune_cmd.program.ends_with("tune"));
        assert!(tune_cmd.args.contains(&"lora_finetune_distributed".to_string()));

        // ms-swift
        let swift_cfg = FinetuneConfig {
            backend: FinetuneBackend::MsSwift,
            paradigm: FinetuneParadigm::Grpo,
            method: FinetuneMethod::Dora,
            ..FinetuneConfig::default()
        };
        let swift_cmd = JobManager::build_native_train_command(
            &swift_cfg,
            &train_jsonl,
            None,
            &out_dir,
            None,
            None,
            None,
            false,
        )
        .unwrap();
        assert!(swift_cmd.program.ends_with("swift"));
        assert_eq!(swift_cmd.args.first().map(String::as_str), Some("rlhf"));
        assert!(swift_cmd.args.contains(&"--use_dora".to_string()));
    }

    #[test]
    fn test_native_progress_parser_mlx_trl_and_tqdm() {
        let mut parser = NativeProgressParser::new(100, 2);

        let ev1 = parser
            .parse_line("Iter 10: Train loss 1.234, Learning Rate 1.000e-04")
            .expect("mlx line should parse");
        assert_eq!(ev1.step, Some(10));
        assert_eq!(ev1.loss, Some(1.234));
        assert_eq!(ev1.progress_pct, Some(10.0));

        let ev2 = parser
            .parse_line("{'loss': 0.875, 'learning_rate': 5e-5, 'epoch': 1.0}")
            .expect("dict line should parse");
        assert_eq!(ev2.step, Some(50));
        assert_eq!(ev2.loss, Some(0.875));
        assert_eq!(ev2.progress_pct, Some(50.0));

        let ev3 = parser
            .parse_line("75%|███████▌  | 75/100 [01:12<00:24, 1.02it/s]")
            .expect("tqdm line should parse");
        assert_eq!(ev3.step, Some(75));
        assert_eq!(ev3.total, Some(100));
        assert_eq!(ev3.progress_pct, Some(75.0));

        assert!(parser.parse_line("Loading checkpoint shards...").is_none());
    }

    #[test]
    fn test_parse_bridge_event_and_apply() {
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

        let inferred_ev = parse_bridge_event(
            r#"[PANYAFORGE_EVENT] {"event":"step","step":10,"loss":0.95}"#,
        )
        .expect("inferred pct step event should parse");
        apply_bridge_event_to_job(&mut job, &inferred_ev);
        assert_eq!(job.current_step, 10);
        assert_eq!(job.last_loss, Some(0.95));
        assert!((job.progress_pct - 50.0).abs() < 1e-6);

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
        fs::write(paths.jobs.join("job-new.bridge.json"), r#"{"backend":"mlx"}"#).unwrap();

        let mgr = JobManager::new();
        let listed = mgr.list_jobs(&paths);
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, "job-new");
        assert_eq!(listed[1].id, "job-old");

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
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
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
        assert!(
            logs.iter().any(|line| line.contains("\"dry_run\":true")),
            "expected dry_run event in logs, got {:?}",
            logs
        );
    }
}
