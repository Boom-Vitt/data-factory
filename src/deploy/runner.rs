use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde_json::json;
use std::collections::{HashMap, VecDeque};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader as AsyncBufReader};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot};
use uuid::Uuid;

use crate::config::{atomic_write, clean_name, StorePaths};
use crate::hardware::detect_hardware;
use crate::types::{DeployConfig, DeployEngine, DetectedPythonEnv, JobStatus, ServeProcessInfo};

const HEALTH_TIMEOUT_SECS: u64 = 2;
const LOG_CHANNEL_CAPACITY: usize = 256;
const SERVE_EVENT_PREFIX: &str = "[PANYAFORGE_SERVE]";

/// Native CLI serving command constructed directly in pure Rust (zero bridge script).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeServeCommand {
    pub program: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub install_hint: &'static str,
    pub installed: bool,
}

impl NativeServeCommand {
    /// Full argv vector `[program, args...]`.
    pub fn argv(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(1 + self.args.len());
        out.push(self.program.clone());
        out.extend(self.args.iter().cloned());
        out
    }
}

/// Pure-Rust async process manager for local model serving engines
/// (`vllm`, `sglang`, `tensorrt_llm`, `mlx`, `llama_cpp`, `ollama`,
/// `exllama_v2`, `onnx_genai`, `openvino`).
#[derive(Debug, Clone, Default)]
pub struct ServeManager {
    inner: Arc<ServeManagerInner>,
}

#[derive(Debug, Default)]
struct ServeManagerInner {
    processes: RwLock<HashMap<String, ServeProcessInfo>>,
    cancels: Mutex<HashMap<String, oneshot::Sender<()>>>,
}

impl ServeManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Legacy compatibility hook — serving now runs 100% natively in pure Rust without any
    /// external bridge script, so this always returns `None`.
    pub fn locate_serve_bridge() -> Option<PathBuf> {
        None
    }

    /// Build the native CLI command, environment variables, and install metadata for `cfg`.
    pub fn build_native_serve_command(
        cfg: &DeployConfig,
        venv_bin_dir: Option<&Path>,
    ) -> NativeServeCommand {
        let model_path = cfg.model_path.trim().to_string();
        let adapter_path = cfg
            .adapter_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let served_model_name = {
            let trimmed = cfg.served_model_name.trim();
            if trimmed.is_empty() {
                "panyaforge-model".to_string()
            } else {
                trimmed.to_string()
            }
        };
        let host = if cfg.host.trim().is_empty() {
            "127.0.0.1".to_string()
        } else {
            cfg.host.trim().to_string()
        };
        let port = cfg.port;
        let tp = cfg.tensor_parallel.max(1);
        let mem_util = cfg.gpu_memory_utilization;
        let max_len = cfg.max_model_len.max(1);
        let quant_norm = normalize_token(&cfg.quantization);
        let mut extra_env: Vec<(String, String)> = Vec::new();

        match cfg.engine {
            DeployEngine::Vllm => {
                let resolved = resolve_cli("vllm", venv_bin_dir);
                let installed = resolved.is_some();
                let program = resolved.unwrap_or_else(|| "vllm".to_string());
                let mut args = vec![
                    "serve".to_string(),
                    model_path.clone(),
                    "--host".to_string(),
                    host,
                    "--port".to_string(),
                    port.to_string(),
                    "--served-model-name".to_string(),
                    served_model_name.clone(),
                    "--tensor-parallel-size".to_string(),
                    tp.to_string(),
                    "--gpu-memory-utilization".to_string(),
                    format!("{mem_util:.2}"),
                    "--max-model-len".to_string(),
                    max_len.to_string(),
                    "--enable-chunked-prefill".to_string(),
                ];
                if let Some(mapped_q) = map_quantization(cfg.engine, &quant_norm) {
                    args.push("--quantization".to_string());
                    args.push(mapped_q);
                }
                if cfg.enable_lora || adapter_path.is_some() {
                    args.push("--enable-lora".to_string());
                    if let Some(ref adapter) = adapter_path {
                        args.push("--lora-modules".to_string());
                        args.push(format!("{served_model_name}={adapter}"));
                    }
                }
                if cfg.enable_prefix_caching {
                    args.push("--enable-prefix-caching".to_string());
                }
                if is_deepseek_r1(&model_path, &served_model_name) {
                    args.push("--enable-reasoning".to_string());
                    args.push("--reasoning-parser".to_string());
                    args.push("deepseek_r1".to_string());
                }
                if cfg.enable_tool_calling {
                    args.push("--enable-auto-tool-choice".to_string());
                    args.push("--tool-call-parser".to_string());
                    args.push(infer_vllm_tool_parser(&model_path, &served_model_name).to_string());
                }
                NativeServeCommand {
                    program,
                    args,
                    env: extra_env,
                    install_hint: install_hint(cfg.engine),
                    installed,
                }
            }

            DeployEngine::Sglang => {
                let resolved = resolve_cli("sglang", venv_bin_dir);
                let installed = resolved.is_some();
                let program = resolved.unwrap_or_else(|| "sglang".to_string());
                let mut args = vec![
                    "serve".to_string(),
                    "--model-path".to_string(),
                    model_path.clone(),
                    "--host".to_string(),
                    host,
                    "--port".to_string(),
                    port.to_string(),
                    "--served-model-name".to_string(),
                    served_model_name.clone(),
                    "--tp".to_string(),
                    tp.to_string(),
                    "--context-length".to_string(),
                    max_len.to_string(),
                    "--mem-fraction-static".to_string(),
                    format!("{mem_util:.2}"),
                ];
                if let Some(mapped_q) = map_quantization(cfg.engine, &quant_norm) {
                    args.push("--quantization".to_string());
                    args.push(mapped_q);
                }
                if let Some(ref adapter) = adapter_path {
                    args.push("--lora-paths".to_string());
                    args.push(format!("{served_model_name}={adapter}"));
                }
                if !cfg.enable_prefix_caching {
                    args.push("--disable-radix-cache".to_string());
                }
                if is_deepseek_r1(&model_path, &served_model_name) {
                    args.push("--reasoning-parser".to_string());
                    args.push("deepseek-r1".to_string());
                }
                if cfg.enable_tool_calling {
                    args.push("--tool-call-parser".to_string());
                    args.push(infer_sglang_tool_parser(&model_path, &served_model_name).to_string());
                }
                NativeServeCommand {
                    program,
                    args,
                    env: extra_env,
                    install_hint: install_hint(cfg.engine),
                    installed,
                }
            }

            DeployEngine::TensorrtLlm => {
                let resolved = resolve_cli("trtllm-serve", venv_bin_dir);
                let installed = resolved.is_some();
                let program = resolved.unwrap_or_else(|| "trtllm-serve".to_string());
                let mut args = vec![
                    model_path,
                    "--host".to_string(),
                    host,
                    "--port".to_string(),
                    port.to_string(),
                ];
                if tp > 1 {
                    args.push("--tp_size".to_string());
                    args.push(tp.to_string());
                }
                if max_len > 0 {
                    args.push("--max_seq_len".to_string());
                    args.push(max_len.to_string());
                }
                NativeServeCommand {
                    program,
                    args,
                    env: extra_env,
                    install_hint: install_hint(cfg.engine),
                    installed,
                }
            }

            DeployEngine::Mlx => {
                let (program, mut args, installed) =
                    if let Some(bin) = resolve_cli("mlx_lm.server", venv_bin_dir) {
                        (bin, Vec::new(), true)
                    } else if let Some(bin) = resolve_cli("mlx_lm", venv_bin_dir) {
                        (bin, vec!["server".to_string()], true)
                    } else {
                        ("mlx_lm.server".to_string(), Vec::new(), false)
                    };
                args.extend([
                    "--model".to_string(),
                    model_path,
                    "--host".to_string(),
                    host,
                    "--port".to_string(),
                    port.to_string(),
                ]);
                if let Some(ref adapter) = adapter_path {
                    args.push("--adapter-path".to_string());
                    args.push(adapter.clone());
                }
                NativeServeCommand {
                    program,
                    args,
                    env: extra_env,
                    install_hint: install_hint(cfg.engine),
                    installed,
                }
            }

            DeployEngine::LlamaCpp => {
                let resolved = resolve_cli("llama-server", venv_bin_dir);
                let installed = resolved.is_some();
                let program = resolved.unwrap_or_else(|| "llama-server".to_string());
                let mut args = vec![
                    "-m".to_string(),
                    model_path,
                    "--host".to_string(),
                    host,
                    "--port".to_string(),
                    port.to_string(),
                    "-c".to_string(),
                    max_len.to_string(),
                    "-ngl".to_string(),
                    "99".to_string(),
                    "--flash-attn".to_string(),
                    "--metrics".to_string(),
                ];
                if !served_model_name.is_empty() {
                    args.push("--alias".to_string());
                    args.push(served_model_name);
                }
                if let Some(ref adapter) = adapter_path {
                    args.push("--lora".to_string());
                    args.push(adapter.clone());
                }
                if cfg.enable_tool_calling {
                    args.push("--jinja".to_string());
                }
                NativeServeCommand {
                    program,
                    args,
                    env: extra_env,
                    install_hint: install_hint(cfg.engine),
                    installed,
                }
            }

            DeployEngine::Ollama => {
                let resolved = resolve_cli("ollama", venv_bin_dir);
                let installed = resolved.is_some();
                let program = resolved.unwrap_or_else(|| "ollama".to_string());
                extra_env.push(("OLLAMA_HOST".to_string(), format_host_port(&host, port)));
                NativeServeCommand {
                    program,
                    args: vec!["serve".to_string()],
                    env: extra_env,
                    install_hint: install_hint(cfg.engine),
                    installed,
                }
            }

            DeployEngine::ExllamaV2 => {
                let resolved = resolve_cli("tabbyapi", venv_bin_dir)
                    .or_else(|| resolve_cli("exllamav2", venv_bin_dir));
                let installed = resolved.is_some();
                let program = resolved.unwrap_or_else(|| "tabbyapi".to_string());
                let mut args = vec![
                    "--host".to_string(),
                    host,
                    "--port".to_string(),
                    port.to_string(),
                    "--model-dir".to_string(),
                    model_path,
                    "--max-seq-len".to_string(),
                    max_len.to_string(),
                ];
                if let Some(ref adapter) = adapter_path {
                    args.push("--lora".to_string());
                    args.push(adapter.clone());
                }
                NativeServeCommand {
                    program,
                    args,
                    env: extra_env,
                    install_hint: install_hint(cfg.engine),
                    installed,
                }
            }

            DeployEngine::OnnxGenai => {
                let resolved = resolve_cli("onnxruntime-genai", venv_bin_dir)
                    .or_else(|| resolve_cli("onnxruntime_genai", venv_bin_dir));
                let installed = resolved.is_some();
                let program = resolved.unwrap_or_else(|| "onnxruntime-genai".to_string());
                NativeServeCommand {
                    program,
                    args: vec![
                        "--model".to_string(),
                        model_path,
                        "--host".to_string(),
                        host,
                        "--port".to_string(),
                        port.to_string(),
                    ],
                    env: extra_env,
                    install_hint: install_hint(cfg.engine),
                    installed,
                }
            }

            DeployEngine::OpenVino => {
                let resolved = resolve_cli("ovms", venv_bin_dir);
                let installed = resolved.is_some();
                let program = resolved.unwrap_or_else(|| "ovms".to_string());
                NativeServeCommand {
                    program,
                    args: vec![
                        "--rest_bind_address".to_string(),
                        host,
                        "--rest_port".to_string(),
                        port.to_string(),
                        "--source_model".to_string(),
                        model_path,
                        "--model_name".to_string(),
                        served_model_name,
                        "--task".to_string(),
                        "text_generation".to_string(),
                    ],
                    env: extra_env,
                    install_hint: install_hint(cfg.engine),
                    installed,
                }
            }
        }
    }

    /// Validate bind settings, persist the serve config JSON, and either emit a pure-Rust
    /// `[PANYAFORGE_SERVE]` dry-run plan (zero subprocess) or spawn the native serving CLI
    /// directly and stream stdout/stderr to `log_path`.
    pub async fn start_serve(
        &self,
        paths: &StorePaths,
        mut cfg: DeployConfig,
        dry_run: bool,
    ) -> Result<ServeProcessInfo> {
        let allow_remote = allow_remote_bind_from_env();
        let host = validate_bind_target(&cfg.host, cfg.port, allow_remote)?;
        cfg.host = host;

        validate_deploy_config(&cfg)?;

        fs::create_dir_all(&paths.deployments).with_context(|| {
            format!(
                "failed to create deployments directory {}",
                paths.deployments.display()
            )
        })?;

        let short_uuid = Uuid::new_v4().simple().to_string();
        let id = clean_name(&format!("{}_{}", cfg.engine.as_str(), &short_uuid[..8]));
        let config_path = paths.deployments.join(format!("serve_{id}.json"));
        let log_path = serve_log_path(paths, &id);

        let config_json =
            serde_json::to_vec_pretty(&cfg).context("failed to serialize DeployConfig")?;
        atomic_write(&config_path, &config_json)?;

        let paths_for_hw = paths.clone();
        let engine = cfg.engine;
        let env_bin = tokio::task::spawn_blocking(move || {
            let hw = detect_hardware(&paths_for_hw);
            select_python_for_engine(engine, &hw.detected_python_envs)
        })
        .await
        .unwrap_or_else(|_| "python3".to_string());
        let venv_bin_dir = Path::new(&env_bin)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf);

        let native_cmd = Self::build_native_serve_command(&cfg, venv_bin_dir.as_deref());
        let argv = native_cmd.argv();
        let openai_url = build_openai_url(cfg.engine, &cfg.host, cfg.port);

        // Pure-Rust dry-run mode: directly write the [PANYAFORGE_SERVE] JSON plan into
        // log_path and mark Completed with zero external subprocesses.
        if dry_run {
            let mut payload = json!({
                "status": "dry_run",
                "engine": cfg.engine.as_str(),
                "command": argv,
                "host": cfg.host,
                "port": cfg.port,
                "model_path": cfg.model_path,
                "served_model_name": cfg.served_model_name,
                "openai_url": openai_url,
                "installed": native_cmd.installed,
            });
            if !native_cmd.env.is_empty() {
                let env_map: serde_json::Map<String, serde_json::Value> = native_cmd
                    .env
                    .iter()
                    .map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone())))
                    .collect();
                payload["env"] = serde_json::Value::Object(env_map);
            }
            let plan_line = format!(
                "{SERVE_EVENT_PREFIX} {}\n",
                serde_json::to_string(&payload)
                    .context("failed to serialize dry-run serve plan")?
            );
            atomic_write(&log_path, plan_line.as_bytes())?;

            let info = ServeProcessInfo {
                id: id.clone(),
                engine: cfg.engine.as_str().to_string(),
                model_path: cfg.model_path.clone(),
                host: cfg.host.clone(),
                port: cfg.port,
                openai_url,
                status: JobStatus::Completed,
                started_at: Utc::now().to_rfc3339(),
                pid: None,
                log_path: log_path.display().to_string(),
                error: None,
            };
            {
                let mut procs = self
                    .inner
                    .processes
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                procs.insert(id, info.clone());
            }
            return Ok(info);
        }

        let mut log_file = tokio::fs::File::create(&log_path)
            .await
            .with_context(|| format!("failed to create serve log file {}", log_path.display()))?;

        // If Ollama is already listening on the configured port, report already_running cleanly.
        if cfg.engine == DeployEngine::Ollama && is_port_open(&cfg.host, cfg.port) {
            let line = format!(
                "{SERVE_EVENT_PREFIX} {}\n",
                json!({
                    "status": "already_running",
                    "engine": cfg.engine.as_str(),
                    "host": cfg.host,
                    "port": cfg.port,
                    "openai_url": openai_url,
                    "command": argv,
                })
            );
            let _ = log_file.write_all(line.as_bytes()).await;
            let _ = log_file.flush().await;

            let info = ServeProcessInfo {
                id: id.clone(),
                engine: cfg.engine.as_str().to_string(),
                model_path: cfg.model_path.clone(),
                host: cfg.host.clone(),
                port: cfg.port,
                openai_url,
                status: JobStatus::Completed,
                started_at: Utc::now().to_rfc3339(),
                pid: None,
                log_path: log_path.display().to_string(),
                error: None,
            };
            {
                let mut procs = self
                    .inner
                    .processes
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                procs.insert(id, info.clone());
            }
            return Ok(info);
        }

        let starting_line = format!(
            "{SERVE_EVENT_PREFIX} {}\n",
            json!({
                "status": "starting",
                "engine": cfg.engine.as_str(),
                "host": cfg.host,
                "port": cfg.port,
                "openai_url": openai_url,
                "command": argv,
            })
        );
        let _ = log_file.write_all(starting_line.as_bytes()).await;
        let _ = log_file.flush().await;

        let mut cmd = Command::new(&native_cmd.program);
        cmd.args(&native_cmd.args)
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for (k, v) in &native_cmd.env {
            cmd.env(k, v);
        }

        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(err) => {
                let fail_line = format!(
                    "{SERVE_EVENT_PREFIX} {}\n",
                    json!({
                        "status": "not_installed",
                        "engine": cfg.engine.as_str(),
                        "command": argv,
                        "error": format!("failed to launch {}: {}", native_cmd.program, err),
                        "install_hint": native_cmd.install_hint,
                    })
                );
                let _ = log_file.write_all(fail_line.as_bytes()).await;
                let _ = log_file.flush().await;
                return Err(err).with_context(|| {
                    format!(
                        "failed to spawn native {} server using '{}' (install hint: {})",
                        cfg.engine.as_str(),
                        native_cmd.program,
                        native_cmd.install_hint
                    )
                });
            }
        };

        let pid = child.id();
        let running_line = format!(
            "{SERVE_EVENT_PREFIX} {}\n",
            json!({
                "status": "running",
                "engine": cfg.engine.as_str(),
                "pid": pid,
                "host": cfg.host,
                "port": cfg.port,
                "openai_url": openai_url,
                "command": argv,
            })
        );
        let _ = log_file.write_all(running_line.as_bytes()).await;
        let _ = log_file.flush().await;

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let info = ServeProcessInfo {
            id: id.clone(),
            engine: cfg.engine.as_str().to_string(),
            model_path: cfg.model_path.clone(),
            host: cfg.host.clone(),
            port: cfg.port,
            openai_url,
            status: JobStatus::Running,
            started_at: Utc::now().to_rfc3339(),
            pid,
            log_path: log_path.display().to_string(),
            error: None,
        };

        let (cancel_tx, mut cancel_rx) = oneshot::channel::<()>();

        {
            let mut procs = self
                .inner
                .processes
                .write()
                .unwrap_or_else(|e| e.into_inner());
            procs.insert(id.clone(), info.clone());
        }
        {
            let mut cancels = self
                .inner
                .cancels
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            cancels.insert(id.clone(), cancel_tx);
        }

        let inner = Arc::clone(&self.inner);
        let task_id = id.clone();

        tokio::spawn(async move {
            let (log_tx, mut log_rx) = mpsc::channel::<(bool, String)>(LOG_CHANNEL_CAPACITY);

            if let Some(out) = stdout {
                let tx = log_tx.clone();
                tokio::spawn(async move {
                    stream_pipe_lines(out, false, tx).await;
                });
            }
            if let Some(err) = stderr {
                let tx = log_tx.clone();
                tokio::spawn(async move {
                    stream_pipe_lines(err, true, tx).await;
                });
            }
            drop(log_tx);

            let writer_handle = tokio::spawn(async move {
                let mut file = log_file;
                let mut last_stderr: Option<String> = None;
                while let Some((is_err, line)) = log_rx.recv().await {
                    if is_err && !line.trim().is_empty() {
                        last_stderr = Some(line.clone());
                    }
                    let formatted = if is_err {
                        format!("[stderr] {line}\n")
                    } else {
                        format!("{line}\n")
                    };
                    if file.write_all(formatted.as_bytes()).await.is_err() {
                        break;
                    }
                    let _ = file.flush().await;
                }
                last_stderr
            });

            let (final_status, exit_err) = tokio::select! {
                _ = &mut cancel_rx => {
                    terminate_child(&mut child).await;
                    (JobStatus::Cancelled, None)
                }
                wait_res = child.wait() => {
                    match wait_res {
                        Ok(status) if status.success() => (JobStatus::Completed, None),
                        Ok(status) => {
                            let code = status
                                .code()
                                .map(|c| c.to_string())
                                .unwrap_or_else(|| "signal".to_string());
                            (
                                JobStatus::Failed,
                                Some(format!("serve process exited with status {code}")),
                            )
                        }
                        Err(err) => (
                            JobStatus::Failed,
                            Some(format!("failed waiting on serve process: {err}")),
                        ),
                    }
                }
            };

            let last_stderr = match tokio::time::timeout(Duration::from_secs(2), writer_handle).await
            {
                Ok(Ok(err_line)) => err_line,
                _ => None,
            };

            let final_error = if final_status == JobStatus::Failed {
                match (exit_err, last_stderr) {
                    (Some(msg), Some(stderr_line)) => Some(format!("{msg}: {stderr_line}")),
                    (Some(msg), None) => Some(msg),
                    (None, Some(stderr_line)) => Some(stderr_line),
                    (None, None) => None,
                }
            } else {
                None
            };

            {
                let mut cancels = inner.cancels.lock().unwrap_or_else(|e| e.into_inner());
                cancels.remove(&task_id);
            }
            {
                let mut procs = inner.processes.write().unwrap_or_else(|e| e.into_inner());
                if let Some(entry) = procs.get_mut(&task_id) {
                    if entry.status != JobStatus::Cancelled {
                        entry.status = final_status;
                        entry.error = final_error;
                    }
                    entry.pid = None;
                }
            }
        });

        Ok(info)
    }

    /// Return a snapshot of all tracked serve processes, newest first.
    pub fn list_serves(&self) -> Vec<ServeProcessInfo> {
        let procs = self
            .inner
            .processes
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let mut list: Vec<ServeProcessInfo> = procs.values().cloned().collect();
        list.sort_by(|a, b| {
            b.started_at
                .cmp(&a.started_at)
                .then_with(|| a.id.cmp(&b.id))
        });
        list
    }

    /// Request graceful cancellation of a running serve process by ID.
    /// Returns `true` if a live cancel handle was triggered, `false` otherwise.
    pub fn stop_serve(&self, id: &str) -> bool {
        let cancel_tx = {
            let mut cancels = self
                .inner
                .cancels
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            cancels.remove(id)
        };
        if let Some(tx) = cancel_tx {
            {
                let mut procs = self
                    .inner
                    .processes
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(entry) = procs.get_mut(id) {
                    entry.status = JobStatus::Cancelled;
                }
            }
            let _ = tx.send(());
            true
        } else {
            false
        }
    }

    /// Read the last `tail_lines` lines from `paths.deployments/serve_<clean_id>.log`.
    pub fn read_serve_logs(
        &self,
        paths: &StorePaths,
        id: &str,
        tail_lines: usize,
    ) -> Result<Vec<String>> {
        let log_path = serve_log_path(paths, id);
        if tail_lines == 0 || !log_path.is_file() {
            return Ok(Vec::new());
        }

        let file = fs::File::open(&log_path)
            .with_context(|| format!("failed to open serve log {}", log_path.display()))?;
        let mut reader = BufReader::new(file);
        let mut ring: VecDeque<String> = VecDeque::with_capacity(tail_lines.min(4096));
        let mut raw = Vec::new();

        loop {
            raw.clear();
            let n = reader
                .read_until(b'\n', &mut raw)
                .with_context(|| format!("failed reading serve log {}", log_path.display()))?;
            if n == 0 {
                break;
            }
            while matches!(raw.last(), Some(b'\n' | b'\r')) {
                raw.pop();
            }
            let line = String::from_utf8_lossy(&raw).into_owned();
            if ring.len() == tail_lines {
                ring.pop_front();
            }
            ring.push_back(line);
        }

        Ok(ring.into_iter().collect())
    }

    /// Perform a fast 2-second HTTP GET to `{openai_url}/models`, returning
    /// `true` on any 2xx status code.
    pub async fn probe_openai_health(openai_url: &str) -> bool {
        let base = openai_url.trim().trim_end_matches('/');
        if !(base.starts_with("http://") || base.starts_with("https://")) {
            return false;
        }
        let url = format!("{base}/models");
        match health_http_client().get(&url).send().await {
            Ok(resp) => resp.status().is_success(),
            Err(_) => false,
        }
    }
}

fn health_http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(HEALTH_TIMEOUT_SECS))
            .build()
            .expect("failed to construct reqwest health client")
    })
}

fn serve_log_path(paths: &StorePaths, id: &str) -> PathBuf {
    let safe_id = clean_name(id);
    paths.deployments.join(format!("serve_{safe_id}.log"))
}

fn install_hint(engine: DeployEngine) -> &'static str {
    match engine {
        DeployEngine::Vllm => "pip install vllm",
        DeployEngine::Sglang => "pip install 'sglang[all]'",
        DeployEngine::TensorrtLlm => "pip install tensorrt_llm",
        DeployEngine::Mlx => "pip install mlx-lm",
        DeployEngine::LlamaCpp => {
            "brew install llama.cpp  # or build llama-server from ggml-org/llama.cpp"
        }
        DeployEngine::Ollama => "Install Ollama from https://ollama.com/download",
        DeployEngine::ExllamaV2 => {
            "pip install exllamav2  # or install TabbyAPI for OpenAI-compatible serving"
        }
        DeployEngine::OnnxGenai => "pip install onnxruntime-genai",
        DeployEngine::OpenVino => {
            "Install OpenVINO Model Server (ovms): https://docs.openvino.ai/2024/ovms_what_is_openvino_model_server.html"
        }
    }
}

fn normalize_token(value: &str) -> String {
    value.trim().to_ascii_lowercase().replace('-', "_")
}

fn match_model_family(text: &str) -> Option<&'static str> {
    let low = text.to_ascii_lowercase();
    if low.contains("qwen") || low.contains("qwq") {
        return Some("qwen");
    }
    if ["mistral", "mixtral", "ministral", "pixtral", "devstral"]
        .iter()
        .any(|tok| low.contains(tok))
    {
        return Some("mistral");
    }
    if low.contains("llama") || low.contains("typhoon") {
        return Some("llama3");
    }
    None
}

fn is_deepseek_r1(model_path: &str, served_model_name: &str) -> bool {
    let norm = format!("{model_path} {served_model_name}")
        .to_ascii_lowercase()
        .replace(['_', ' '], "-");
    norm.contains("deepseek-r1") || norm.contains("r1-distill")
}

fn infer_vllm_tool_parser(model_path: &str, served_model_name: &str) -> &'static str {
    match match_model_family(model_path).or_else(|| match_model_family(served_model_name)) {
        Some("llama3") => "llama3_json",
        Some("mistral") => "mistral",
        _ => "hermes",
    }
}

fn infer_sglang_tool_parser(model_path: &str, served_model_name: &str) -> &'static str {
    match match_model_family(model_path).or_else(|| match_model_family(served_model_name)) {
        Some("llama3") => "llama3",
        Some("mistral") => "mistral",
        _ => "qwen25",
    }
}

fn map_quantization(engine: DeployEngine, quant: &str) -> Option<String> {
    if matches!(quant, "" | "none" | "auto" | "full" | "bf16" | "fp16" | "fp32") {
        return None;
    }
    match engine {
        DeployEngine::Vllm | DeployEngine::Sglang => {
            let mapped = match quant {
                "int4_awq" | "awq" => "awq",
                "gptq" => "gptq",
                "fp8" => "fp8",
                "4bit" | "bitsandbytes" => "bitsandbytes",
                other => other,
            };
            Some(mapped.to_string())
        }
        _ => Some(quant.to_string()),
    }
}

fn format_host_port(host: &str, port: u16) -> String {
    let h = host.trim();
    if h.contains(':') && !(h.starts_with('[') && h.ends_with(']')) {
        format!("[{h}]:{port}")
    } else {
        format!("{h}:{port}")
    }
}

fn is_port_open(host: &str, port: u16) -> bool {
    let target_host = if matches!(host, "0.0.0.0" | "::" | "") {
        "127.0.0.1"
    } else {
        host
    };
    let addr = format_host_port(target_host, port);
    let Ok(mut addrs) = addr.to_socket_addrs() else {
        return false;
    };
    let Some(sock) = addrs.next() else {
        return false;
    };
    TcpStream::connect_timeout(&sock, Duration::from_millis(500)).is_ok()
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

fn validate_deploy_config(cfg: &DeployConfig) -> Result<()> {
    if cfg.model_path.trim().is_empty() {
        bail!("model_path must not be empty");
    }
    if cfg.model_path.contains('\0') {
        bail!("model_path must not contain null bytes");
    }
    if cfg
        .adapter_path
        .as_deref()
        .is_some_and(|p| p.contains('\0'))
    {
        bail!("adapter_path must not contain null bytes");
    }
    if cfg.served_model_name.contains('\0') {
        bail!("served_model_name must not contain null bytes");
    }
    if cfg.tensor_parallel == 0 {
        bail!("tensor_parallel must be greater than 0");
    }
    if !cfg.gpu_memory_utilization.is_finite()
        || !(0.05..=1.0).contains(&cfg.gpu_memory_utilization)
    {
        bail!(
            "gpu_memory_utilization must be a finite number in [0.05, 1.0], got {}",
            cfg.gpu_memory_utilization
        );
    }
    Ok(())
}

fn allow_remote_bind_from_env() -> bool {
    for key in ["PANYAFORGE_ALLOW_REMOTE_BIND", "DATA_FACTORY_ALLOW_REMOTE_BIND"] {
        if let Ok(val) = env::var(key) {
            let v = val.trim();
            if !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false") {
                return true;
            }
        }
    }
    false
}

fn validate_bind_target(raw_host: &str, port: u16, allow_remote: bool) -> Result<String> {
    if port == 0 {
        bail!("serve port must be greater than 0");
    }

    let trimmed = raw_host.trim();
    let host = if trimmed.is_empty() {
        "127.0.0.1"
    } else {
        trimmed
    };

    if !host
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | ':' | '-'))
    {
        bail!("invalid bind host: {:?}", host);
    }

    let is_loopback = host == "127.0.0.1" || host.eq_ignore_ascii_case("localhost") || host == "::1";
    if !is_loopback && !allow_remote {
        bail!(
            "refusing to bind non-loopback host {:?}; use 127.0.0.1/localhost or set PANYAFORGE_ALLOW_REMOTE_BIND=1",
            host
        );
    }

    Ok(host.to_string())
}

fn build_openai_url(engine: DeployEngine, host: &str, port: u16) -> String {
    let prefix = match engine {
        DeployEngine::OpenVino => "/v3",
        _ => "/v1",
    };
    if host == "0.0.0.0" {
        format!("http://127.0.0.1:{port}{prefix}")
    } else if host == "::" || host == "::1" {
        format!("http://[::1]:{port}{prefix}")
    } else if host.contains(':') {
        format!("http://[{host}]:{port}{prefix}")
    } else {
        format!("http://{host}:{port}{prefix}")
    }
}

fn select_python_for_engine(engine: DeployEngine, envs: &[DetectedPythonEnv]) -> String {
    let pick = match engine {
        DeployEngine::Mlx => envs
            .iter()
            .find(|e| e.has_mlx)
            .or_else(|| {
                envs.iter()
                    .find(|e| e.label.to_ascii_lowercase().contains("mlx"))
            })
            .or_else(|| envs.first()),
        DeployEngine::Vllm => envs
            .iter()
            .find(|e| e.has_vllm)
            .or_else(|| envs.iter().find(|e| e.has_torch))
            .or_else(|| envs.iter().find(|e| !e.has_mlx))
            .or_else(|| envs.first()),
        DeployEngine::Sglang => envs
            .iter()
            .find(|e| e.has_sglang)
            .or_else(|| envs.iter().find(|e| e.has_torch))
            .or_else(|| envs.iter().find(|e| !e.has_mlx))
            .or_else(|| envs.first()),
        DeployEngine::TensorrtLlm => envs
            .iter()
            .find(|e| e.has_trtllm)
            .or_else(|| envs.iter().find(|e| e.has_torch))
            .or_else(|| envs.iter().find(|e| !e.has_mlx))
            .or_else(|| envs.first()),
        DeployEngine::ExllamaV2 | DeployEngine::OnnxGenai | DeployEngine::OpenVino => envs
            .iter()
            .find(|e| e.has_torch)
            .or_else(|| envs.iter().find(|e| !e.has_mlx))
            .or_else(|| envs.first()),
        DeployEngine::LlamaCpp | DeployEngine::Ollama => envs
            .iter()
            .find(|e| e.label.starts_with("system:"))
            .or_else(|| envs.first()),
    };

    pick.map(|e| e.path.clone())
        .unwrap_or_else(|| "python3".to_string())
}

async fn stream_pipe_lines<R>(reader: R, is_err: bool, tx: mpsc::Sender<(bool, String)>)
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut buf_reader = AsyncBufReader::new(reader);
    let mut raw = Vec::new();
    loop {
        raw.clear();
        match buf_reader.read_until(b'\n', &mut raw).await {
            Ok(0) => break,
            Ok(_) => {
                while matches!(raw.last(), Some(b'\n' | b'\r')) {
                    raw.pop();
                }
                let line = String::from_utf8_lossy(&raw).into_owned();
                if tx.send((is_err, line)).await.is_err() {
                    break;
                }
            }
            Err(_) => break,
        }
    }
}

async fn terminate_child(child: &mut Child) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        let _ = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
        if tokio::time::timeout(Duration::from_secs(7), child.wait())
            .await
            .is_ok()
        {
            return;
        }
    }
    let _ = child.start_kill();
    let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_serve_manager_new_and_default() {
        let mgr = ServeManager::new();
        assert!(mgr.list_serves().is_empty());
        assert!(!mgr.stop_serve("missing-id"));

        let cloned = mgr.clone();
        assert!(Arc::ptr_eq(&mgr.inner, &cloned.inner));

        let default_mgr = ServeManager::default();
        assert!(default_mgr.list_serves().is_empty());
    }

    #[test]
    fn test_locate_serve_bridge_returns_none_in_pure_rust_mode() {
        assert!(ServeManager::locate_serve_bridge().is_none());
    }

    #[test]
    fn test_build_native_serve_commands_for_all_engines() {
        let base = DeployConfig {
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            served_model_name: "panya-qwen".to_string(),
            host: "127.0.0.1".to_string(),
            port: 8000,
            tensor_parallel: 2,
            gpu_memory_utilization: 0.85,
            max_model_len: 8192,
            quantization: "int4_awq".to_string(),
            enable_lora: true,
            enable_prefix_caching: true,
            enable_tool_calling: true,
            adapter_path: Some("/models/lora".to_string()),
            ..DeployConfig::default()
        };

        // vLLM
        let vllm = ServeManager::build_native_serve_command(
            &DeployConfig {
                engine: DeployEngine::Vllm,
                ..base.clone()
            },
            None,
        );
        assert!(vllm.program.ends_with("vllm"));
        assert_eq!(vllm.args.first().map(String::as_str), Some("serve"));
        assert!(vllm.args.contains(&"--quantization".to_string()));
        assert!(vllm.args.contains(&"awq".to_string()));
        assert!(vllm.args.contains(&"--enable-lora".to_string()));
        assert!(vllm.args.contains(&"--enable-prefix-caching".to_string()));
        assert!(!vllm.argv().join(" ").contains("serve_bridge.py"));

        // SGLang
        let sglang = ServeManager::build_native_serve_command(
            &DeployConfig {
                engine: DeployEngine::Sglang,
                ..base.clone()
            },
            None,
        );
        assert!(sglang.program.ends_with("sglang"));
        assert_eq!(sglang.args.first().map(String::as_str), Some("serve"));
        assert!(sglang.args.contains(&"--tool-call-parser".to_string()));

        // TensorRT-LLM
        let trt = ServeManager::build_native_serve_command(
            &DeployConfig {
                engine: DeployEngine::TensorrtLlm,
                ..base.clone()
            },
            None,
        );
        assert!(trt.program.ends_with("trtllm-serve"));
        assert!(trt.args.contains(&"--tp_size".to_string()));

        // MLX
        let mlx = ServeManager::build_native_serve_command(
            &DeployConfig {
                engine: DeployEngine::Mlx,
                ..base.clone()
            },
            None,
        );
        assert!(mlx.program.contains("mlx_lm"));
        assert!(mlx.args.contains(&"--adapter-path".to_string()));

        // llama.cpp
        let llama = ServeManager::build_native_serve_command(
            &DeployConfig {
                engine: DeployEngine::LlamaCpp,
                ..base.clone()
            },
            None,
        );
        assert!(llama.program.ends_with("llama-server"));
        assert!(llama.args.contains(&"--lora".to_string()));
        assert!(llama.args.contains(&"--jinja".to_string()));

        // Ollama
        let ollama = ServeManager::build_native_serve_command(
            &DeployConfig {
                engine: DeployEngine::Ollama,
                port: 11434,
                ..base.clone()
            },
            None,
        );
        assert!(ollama.program.ends_with("ollama"));
        assert_eq!(ollama.args, vec!["serve".to_string()]);
        assert_eq!(
            ollama.env,
            vec![("OLLAMA_HOST".to_string(), "127.0.0.1:11434".to_string())]
        );

        // OpenVINO
        let ov = ServeManager::build_native_serve_command(
            &DeployConfig {
                engine: DeployEngine::OpenVino,
                ..base
            },
            None,
        );
        assert!(ov.program.ends_with("ovms"));
        assert!(ov.args.contains(&"--rest_port".to_string()));
    }

    #[test]
    fn test_read_serve_logs_sanitization_and_tail() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Decoy file outside deployments/ must never be reachable via traversal IDs.
        fs::write(tmp.path().join("serve_secret.log"), "TOP_SECRET\n").unwrap();

        let traversal_path = serve_log_path(&paths, "../../etc/passwd");
        assert_eq!(traversal_path.parent(), Some(paths.deployments.as_path()));
        assert_eq!(
            traversal_path.file_name().and_then(|n| n.to_str()),
            Some("serve_etc-passwd.log")
        );

        let mgr = ServeManager::new();
        let escaped = mgr.read_serve_logs(&paths, "../secret", 10).unwrap();
        assert!(escaped.is_empty());

        let good_log = paths.deployments.join("serve_vllm_1234abcd.log");
        fs::write(&good_log, "line1\nline2\nline3\nline4\nline5\n").unwrap();

        let tail = mgr.read_serve_logs(&paths, "vllm_1234abcd", 3).unwrap();
        assert_eq!(tail, vec!["line3", "line4", "line5"]);

        let zero = mgr.read_serve_logs(&paths, "vllm_1234abcd", 0).unwrap();
        assert!(zero.is_empty());
    }

    #[test]
    fn test_validate_bind_target_and_url() {
        assert_eq!(
            validate_bind_target("127.0.0.1", 8000, false).unwrap(),
            "127.0.0.1"
        );
        assert_eq!(
            validate_bind_target("localhost", 8080, false).unwrap(),
            "localhost"
        );
        assert_eq!(validate_bind_target("", 8000, false).unwrap(), "127.0.0.1");
        assert!(validate_bind_target("127.0.0.1", 0, false).is_err());
        assert!(validate_bind_target("0.0.0.0", 8000, false).is_err());
        assert_eq!(
            validate_bind_target("0.0.0.0", 8000, true).unwrap(),
            "0.0.0.0"
        );
        assert!(validate_bind_target("127.0.0.1; rm -rf /", 8000, true).is_err());

        assert_eq!(
            build_openai_url(DeployEngine::Vllm, "127.0.0.1", 8000),
            "http://127.0.0.1:8000/v1"
        );
        assert_eq!(
            build_openai_url(DeployEngine::Sglang, "0.0.0.0", 8000),
            "http://127.0.0.1:8000/v1"
        );
        assert_eq!(
            build_openai_url(DeployEngine::Mlx, "::1", 8000),
            "http://[::1]:8000/v1"
        );
        assert_eq!(
            build_openai_url(DeployEngine::OpenVino, "127.0.0.1", 8000),
            "http://127.0.0.1:8000/v3"
        );
    }

    #[test]
    fn test_select_python_for_engine() {
        let envs = vec![
            DetectedPythonEnv {
                path: "/opt/mlx-venv/bin/python3".to_string(),
                label: "store:mlx-venv".to_string(),
                has_mlx: true,
                has_torch: false,
                has_vllm: false,
                has_sglang: false,
                has_trtllm: false,
                has_unsloth: false,
                has_trl: false,
            },
            DetectedPythonEnv {
                path: "/opt/torch-venv/bin/python3".to_string(),
                label: "store:venv".to_string(),
                has_mlx: false,
                has_torch: true,
                has_vllm: true,
                has_sglang: false,
                has_trtllm: false,
                has_unsloth: false,
                has_trl: true,
            },
            DetectedPythonEnv {
                path: "/usr/bin/python3".to_string(),
                label: "system:python3".to_string(),
                has_mlx: false,
                has_torch: false,
                has_vllm: false,
                has_sglang: true,
                has_trtllm: true,
                has_unsloth: false,
                has_trl: false,
            },
        ];

        assert_eq!(
            select_python_for_engine(DeployEngine::Mlx, &envs),
            "/opt/mlx-venv/bin/python3"
        );
        assert_eq!(
            select_python_for_engine(DeployEngine::Vllm, &envs),
            "/opt/torch-venv/bin/python3"
        );
        assert_eq!(
            select_python_for_engine(DeployEngine::Sglang, &envs),
            "/usr/bin/python3"
        );
        assert_eq!(
            select_python_for_engine(DeployEngine::TensorrtLlm, &envs),
            "/usr/bin/python3"
        );
        assert_eq!(
            select_python_for_engine(DeployEngine::LlamaCpp, &envs),
            "/usr/bin/python3"
        );
        assert_eq!(select_python_for_engine(DeployEngine::Mlx, &[]), "python3");
    }

    #[tokio::test]
    async fn test_probe_openai_health_rejects_invalid_url() {
        assert!(!ServeManager::probe_openai_health("").await);
        assert!(!ServeManager::probe_openai_health("not-a-url").await);
    }

    #[test]
    fn test_validate_deploy_config_rejects_invalid_inputs() {
        let base = DeployConfig::default();
        assert!(validate_deploy_config(&base).is_ok());

        let empty_model = DeployConfig {
            model_path: "   ".to_string(),
            ..base.clone()
        };
        assert!(validate_deploy_config(&empty_model).is_err());

        let null_model = DeployConfig {
            model_path: "Qwen/Qwen2.5\0-7B".to_string(),
            ..base.clone()
        };
        assert!(validate_deploy_config(&null_model).is_err());

        let null_adapter = DeployConfig {
            adapter_path: Some("/tmp/lora\0adapter".to_string()),
            ..base.clone()
        };
        assert!(validate_deploy_config(&null_adapter).is_err());

        let null_served_name = DeployConfig {
            served_model_name: "panya\0model".to_string(),
            ..base.clone()
        };
        assert!(validate_deploy_config(&null_served_name).is_err());

        let zero_tp = DeployConfig {
            tensor_parallel: 0,
            ..base.clone()
        };
        assert!(validate_deploy_config(&zero_tp).is_err());

        for bad_util in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.1, 1.5] {
            let bad_gpu = DeployConfig {
                gpu_memory_utilization: bad_util,
                ..base.clone()
            };
            assert!(
                validate_deploy_config(&bad_gpu).is_err(),
                "expected gpu_memory_utilization={bad_util} to be rejected"
            );
        }
    }

    #[tokio::test]
    async fn test_start_serve_dry_run_end_to_end() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let vllm_cfg = DeployConfig {
            engine: DeployEngine::Vllm,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            host: "127.0.0.1".to_string(),
            port: 8000,
            ..DeployConfig::default()
        };

        let mgr = ServeManager::new();
        let info = mgr.start_serve(&paths, vllm_cfg, true).await.unwrap();
        assert_eq!(info.engine, "vllm");
        assert_eq!(info.status, JobStatus::Completed);
        assert!(info.pid.is_none());

        let listed = mgr
            .list_serves()
            .into_iter()
            .find(|p| p.id == info.id)
            .expect("dry-run serve process should be tracked");
        assert_eq!(listed.status, JobStatus::Completed);

        let logs = mgr.read_serve_logs(&paths, &info.id, 50).unwrap();
        let joined = logs.join("\n");
        assert!(
            joined.contains("[PANYAFORGE_SERVE]"),
            "expected [PANYAFORGE_SERVE] in logs, got: {joined}"
        );
        assert!(
            joined.contains("\"dry_run\""),
            "expected \"dry_run\" in logs, got: {joined}"
        );
        assert!(
            joined.contains("Qwen/Qwen2.5-7B-Instruct"),
            "expected model_path in dry-run plan, got: {joined}"
        );
    }
}
