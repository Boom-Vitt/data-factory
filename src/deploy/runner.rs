use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use std::collections::{HashMap, VecDeque};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader};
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

    /// Locate `bridges/serve_bridge.py` by checking:
    /// 1. `./bridges/serve_bridge.py`
    /// 2. Relative to `current_exe()` (and its parent ancestors)
    /// 3. `CARGO_MANIFEST_DIR/bridges/serve_bridge.py`
    pub fn locate_serve_bridge() -> Option<PathBuf> {
        let cwd = env::current_dir().ok();
        let exe_dir = env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()));
        let manifest_dir = option_env!("CARGO_MANIFEST_DIR").map(PathBuf::from);
        locate_serve_bridge_from(cwd.as_deref(), exe_dir.as_deref(), manifest_dir.as_deref())
    }

    /// Validate bind settings, persist the serve config JSON, spawn
    /// `bridges/serve_bridge.py --config <json> [--dry-run]` with the best
    /// matching Python environment, and stream stdout/stderr to a log file.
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

        let bridge_path = Self::locate_serve_bridge().ok_or_else(|| {
            anyhow!("could not locate bridges/serve_bridge.py in working dir, exe dir, or manifest dir")
        })?;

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
        let python_bin = tokio::task::spawn_blocking(move || {
            let hw = detect_hardware(&paths_for_hw);
            select_python_for_engine(engine, &hw.detected_python_envs)
        })
        .await
        .unwrap_or_else(|_| "python3".to_string());

        let log_file = tokio::fs::File::create(&log_path)
            .await
            .with_context(|| format!("failed to create serve log file {}", log_path.display()))?;

        let mut cmd = Command::new(&python_bin);
        cmd.arg(&bridge_path)
            .arg("--config")
            .arg(&config_path)
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if dry_run {
            cmd.arg("--dry-run");
        }

        let mut child = cmd.spawn().with_context(|| {
            format!(
                "failed to spawn serve bridge using {} {}",
                python_bin,
                bridge_path.display()
            )
        })?;

        let pid = child.id();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let openai_url = build_openai_url(cfg.engine, &cfg.host, cfg.port);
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

fn locate_serve_bridge_from(
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
    manifest_dir: Option<&Path>,
) -> Option<PathBuf> {
    let rel = Path::new("bridges").join("serve_bridge.py");
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Some(dir) = cwd {
        candidates.push(dir.join(&rel));
    } else {
        candidates.push(rel.clone());
    }

    if let Some(dir) = exe_dir {
        for ancestor in dir.ancestors().take(5) {
            candidates.push(ancestor.join(&rel));
        }
    }

    if let Some(dir) = manifest_dir {
        candidates.push(dir.join(&rel));
    }

    for candidate in candidates {
        if candidate.is_file() {
            return Some(fs::canonicalize(&candidate).unwrap_or(candidate));
        }
    }

    None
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
    fn test_locate_serve_bridge() {
        let tmp = tempdir().unwrap();
        let bridge_dir = tmp.path().join("bridges");
        fs::create_dir_all(&bridge_dir).unwrap();
        let bridge_file = bridge_dir.join("serve_bridge.py");
        fs::write(&bridge_file, "#!/usr/bin/env python3\n").unwrap();

        let found_cwd = locate_serve_bridge_from(Some(tmp.path()), None, None);
        assert!(found_cwd.is_some());
        assert!(found_cwd.unwrap().ends_with("bridges/serve_bridge.py"));

        let nested_exe_dir = tmp.path().join("target").join("debug");
        fs::create_dir_all(&nested_exe_dir).unwrap();
        let found_exe = locate_serve_bridge_from(None, Some(&nested_exe_dir), None);
        assert!(found_exe.is_some());

        let found_manifest = locate_serve_bridge_from(None, None, Some(tmp.path()));
        assert!(found_manifest.is_some());

        let empty = tempdir().unwrap();
        assert!(locate_serve_bridge_from(Some(empty.path()), None, None).is_none());

        // Exercise the public locator directly (returns Some once bridges/serve_bridge.py exists).
        if let Some(path) = ServeManager::locate_serve_bridge() {
            assert!(path.is_file());
            assert!(path.ends_with("bridges/serve_bridge.py"));
        }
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

        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let mut final_status = info.status;
        while tokio::time::Instant::now() < deadline {
            if let Some(current) = mgr.list_serves().into_iter().find(|p| p.id == info.id) {
                final_status = current.status;
                if final_status != JobStatus::Running {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        let logs = mgr.read_serve_logs(&paths, &info.id, 50).unwrap();
        let joined = logs.join("\n");
        assert_eq!(
            final_status,
            JobStatus::Completed,
            "expected dry-run serve process to complete; logs: {joined}"
        );
        assert!(
            joined.contains("[PANYAFORGE_SERVE]"),
            "expected [PANYAFORGE_SERVE] in logs, got: {joined}"
        );
        assert!(
            joined.contains("\"dry_run\""),
            "expected \"dry_run\" in logs, got: {joined}"
        );
    }
}
