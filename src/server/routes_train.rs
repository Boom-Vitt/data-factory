use std::convert::Infallible;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Extension, Path, Query, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::{Stream, StreamExt};

use super::{ApiError, AppState};
use crate::brain::tokens::AuthContext;
use crate::brain::types::BrainDatasetFormat;
use crate::finetune;
use crate::hardware;
use crate::types::{FinetuneConfig, FinetuneExportResult, FinetuneJob, HardwareInfo};

const DEFAULT_LOG_TAIL: usize = 200;
const MAX_LOG_TAIL: usize = 2000;
const MIN_MAX_SEQ_LEN: u32 = 64;
const MAX_JOB_ID_LEN: usize = 128;
const MAX_BASE_MODEL_LEN: usize = 2048;
const MAX_PATH_LEN: usize = 2048;
const MAX_RECOMMEND_BODY_BYTES: usize = 4096;
const MAX_EXPORT_ALL_BODY_BYTES: usize = 65_536;
const MAX_GOVERNANCE_RECOMMENDATIONS: usize = 32;
const MAX_ERROR_MESSAGE_CHARS: usize = 512;

const METHODS: &[&str] = &["lora", "qlora", "dora", "full"];
const BACKENDS: &[&str] = &[
    "mlx",
    "trl",
    "unsloth",
    "llama_factory",
    "axolotl",
    "torchtune",
    "verl",
    "deepspeed",
    "ms_swift",
];

#[derive(Debug, Deserialize)]
struct LogsQuery {
    tail: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
struct RecommendFromBrainRequest {
    #[serde(default)]
    format: Option<BrainDatasetFormat>,
}

pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/hardware", get(get_hardware))
        .route("/api/finetune/paradigms", get(get_paradigms))
        .route("/api/finetune/governance", get(get_governance))
        .route("/api/finetune/brain-formats", get(get_brain_formats))
        .route(
            "/api/finetune/recommend-from-brain",
            post(recommend_from_brain),
        )
        .route("/api/finetune/exports", get(list_exports))
        .route("/api/finetune/export", post(export_dataset))
        .route("/api/finetune/export-all", post(export_all_paradigms))
        .route("/api/finetune/jobs", post(start_job).get(list_jobs))
        .route("/api/finetune/jobs/stream", get(stream_jobs))
        .route("/api/finetune/jobs/{id}", get(get_job))
        .route("/api/finetune/jobs/{id}/logs", get(get_job_logs))
        .route("/api/finetune/jobs/{id}/cancel", post(cancel_job))
}

fn require_admin_auth(auth: Option<&Extension<AuthContext>>) -> Result<(), ApiError> {
    match auth {
        None | Some(Extension(AuthContext::LocalOpen | AuthContext::Master)) => Ok(()),
        Some(Extension(AuthContext::Guest { .. })) => Err(ApiError::forbidden(
            "Forbidden: this endpoint requires local or master admin authorization",
        )),
    }
}

fn is_known_unix_root_prefix(token: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "/Users/",
        "/home/",
        "/tmp/",
        "/var/",
        "/private/",
        "/Volumes/",
        "/etc/",
        "/opt/",
        "/usr/",
        "/root/",
        "/mnt/",
        "/srv/",
        "/proc/",
        "/sys/",
        "/dev/",
        "/Library/",
        "/Applications/",
        "/bin/",
        "/sbin/",
    ];
    PREFIXES.iter().any(|p| token.starts_with(p))
        || matches!(
            token,
            "/Users"
                | "/home"
                | "/tmp"
                | "/var"
                | "/private"
                | "/Volumes"
                | "/etc"
                | "/opt"
                | "/usr"
                | "/root"
                | "/mnt"
                | "/srv"
                | "/proc"
                | "/sys"
                | "/dev"
                | "/Library"
                | "/Applications"
        )
}

fn looks_like_host_path(token: &str) -> bool {
    if token.is_empty() {
        return false;
    }
    if token.starts_with("~/") || token.starts_with("file://") {
        return true;
    }
    if token.starts_with("\\\\") && token.len() > 2 {
        return true;
    }
    let bytes = token.as_bytes();
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
    {
        return true;
    }
    if token.starts_with('/') && !token.starts_with("//") {
        if token.starts_with("/api/")
            || token.starts_with("/v1/")
            || token == "/mcp"
            || token.starts_with("/mcp/")
        {
            return false;
        }
        if is_known_unix_root_prefix(token) {
            return true;
        }
        let segments = token.split('/').filter(|s| !s.is_empty()).count();
        return segments >= 2;
    }
    false
}

fn strip_host_paths(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut idx = 0usize;
    let bytes = input.as_bytes();

    while idx < input.len() {
        let rest = &input[idx..];
        let ch = rest.chars().next().unwrap();

        if matches!(ch, '\'' | '"' | '`') {
            let quote = ch;
            let inner_start = idx + quote.len_utf8();
            if let Some(rel_end) = input[inner_start..].find(quote) {
                let inner = &input[inner_start..inner_start + rel_end];
                if !inner.contains('\n') && !inner.contains('\r') && looks_like_host_path(inner) {
                    out.push(quote);
                    out.push_str("[PATH]");
                    out.push(quote);
                    idx = inner_start + rel_end + quote.len_utf8();
                    continue;
                }
            }
            out.push(quote);
            idx += quote.len_utf8();
            continue;
        }

        let at_boundary = idx == 0
            || matches!(
                bytes[idx - 1],
                b' ' | b'\t'
                    | b'\n'
                    | b'\r'
                    | b'('
                    | b'['
                    | b'{'
                    | b':'
                    | b'='
                    | b','
                    | b';'
                    | b'\''
                    | b'"'
                    | b'`'
            );

        if at_boundary {
            let token_end = rest
                .find(|c: char| {
                    c.is_whitespace()
                        || matches!(c, '\'' | '"' | '`' | ')' | ']' | '}' | ';' | ',')
                })
                .map_or(input.len(), |rel| idx + rel);
            let raw_token = &input[idx..token_end];
            let trimmed_token = raw_token.trim_end_matches([':', '.']);
            if looks_like_host_path(trimmed_token) {
                out.push_str("[PATH]");
                out.push_str(&raw_token[trimmed_token.len()..]);
                idx = token_end;
                continue;
            }
        }

        out.push(ch);
        idx += ch.len_utf8();
    }

    out
}

fn sanitize_error_message(raw: &str) -> String {
    let (redacted, _) = crate::redact::redact_secrets(raw);
    let stripped = strip_host_paths(&redacted);
    let cleaned: String = stripped
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.chars().count() > MAX_ERROR_MESSAGE_CHARS {
        let truncated: String = trimmed.chars().take(MAX_ERROR_MESSAGE_CHARS).collect();
        format!("{truncated}...")
    } else {
        trimmed.to_string()
    }
}

fn internal_error(context: &str, err: impl std::fmt::Display) -> ApiError {
    let detail = sanitize_error_message(&err.to_string());
    if detail.is_empty() {
        ApiError::internal(context)
    } else {
        ApiError::internal(format!("{context}: {detail}"))
    }
}

pub fn validate_finetune_config(cfg: &FinetuneConfig) -> Result<(), ApiError> {
    if cfg.base_model.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "base_model must not contain null bytes or control characters",
        ));
    }
    if cfg.base_model.trim().is_empty() {
        return Err(ApiError::bad_request("base_model must not be empty"));
    }
    if cfg.base_model.len() > MAX_BASE_MODEL_LEN {
        return Err(ApiError::bad_request(format!(
            "base_model must not exceed {MAX_BASE_MODEL_LEN} bytes"
        )));
    }
    if let Some(p) = cfg.dataset_path.as_deref() {
        if p.chars().any(char::is_control) {
            return Err(ApiError::bad_request(
                "dataset_path must not contain null bytes or control characters",
            ));
        }
        if p.len() > MAX_PATH_LEN {
            return Err(ApiError::bad_request(format!(
                "dataset_path must not exceed {MAX_PATH_LEN} bytes"
            )));
        }
    }
    if let Some(p) = cfg.output_dir.as_deref() {
        if p.chars().any(char::is_control) {
            return Err(ApiError::bad_request(
                "output_dir must not contain null bytes or control characters",
            ));
        }
        if p.len() > MAX_PATH_LEN {
            return Err(ApiError::bad_request(format!(
                "output_dir must not exceed {MAX_PATH_LEN} bytes"
            )));
        }
    }
    if cfg.epochs == 0 {
        return Err(ApiError::bad_request("epochs must be greater than 0"));
    }
    if cfg.batch_size == 0 {
        return Err(ApiError::bad_request("batch_size must be greater than 0"));
    }
    if cfg.grad_accum == 0 {
        return Err(ApiError::bad_request("grad_accum must be greater than 0"));
    }
    if cfg.max_seq_len < MIN_MAX_SEQ_LEN {
        return Err(ApiError::bad_request(format!(
            "max_seq_len must be at least {MIN_MAX_SEQ_LEN}"
        )));
    }
    if !cfg.learning_rate.is_finite() || cfg.learning_rate <= 0.0 {
        return Err(ApiError::bad_request(
            "learning_rate must be a finite number greater than 0",
        ));
    }
    if !cfg.lora_dropout.is_finite() || !(0.0..1.0).contains(&cfg.lora_dropout) {
        return Err(ApiError::bad_request(
            "lora_dropout must be a finite number within 0.0..1.0",
        ));
    }
    if cfg.num_gpus == 0 {
        return Err(ApiError::bad_request("num_gpus must be greater than 0"));
    }
    Ok(())
}

pub fn validate_job_id(id: &str) -> Result<(), ApiError> {
    if id.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "job id must not contain null bytes or control characters",
        ));
    }
    if id.trim().is_empty() {
        return Err(ApiError::bad_request("job id must not be empty"));
    }
    if id.len() > MAX_JOB_ID_LEN {
        return Err(ApiError::bad_request(format!(
            "job id must be at most {MAX_JOB_ID_LEN} characters"
        )));
    }
    if id == "." || id.contains("..") || id.contains(['/', '\\']) {
        return Err(ApiError::bad_request(
            "job id must not contain path separators or traversal segments",
        ));
    }
    Ok(())
}

async fn get_hardware(State(state): State<Arc<AppState>>) -> Result<Json<HardwareInfo>, ApiError> {
    let paths = state.paths.clone();
    let hw = tokio::task::spawn_blocking(move || hardware::detect_hardware_cached(&paths))
        .await
        .map_err(|_| ApiError::internal("hardware detection failed"))?;
    Ok(Json(hw))
}

async fn get_paradigms(State(state): State<Arc<AppState>>) -> Result<Json<Value>, ApiError> {
    let paths = state.paths.clone();
    let hw = tokio::task::spawn_blocking(move || hardware::detect_hardware_cached(&paths))
        .await
        .map_err(|_| ApiError::internal("hardware detection failed"))?;

    Ok(Json(json!({
        "paradigms": finetune::list_paradigms(),
        "methods": METHODS,
        "backends": BACKENDS,
        "hardware": hw,
    })))
}

async fn get_governance(State(state): State<Arc<AppState>>) -> Result<Json<Value>, ApiError> {
    let paths = state.paths.clone();
    let mut recommendations = tokio::task::spawn_blocking(move || {
        crate::profile::build_governance_recommendations(&paths)
    })
    .await
    .map_err(|_| ApiError::internal("governance recommendations failed"))?;
    recommendations.truncate(MAX_GOVERNANCE_RECOMMENDATIONS);

    Ok(Json(json!({
        "recommendations": recommendations,
    })))
}

fn format_hardware_summary(hw: &HardwareInfo) -> String {
    let gpu_desc = if hw.gpus.is_empty() {
        if hw.is_apple_silicon {
            "Apple Silicon unified memory".to_string()
        } else {
            "CPU-only".to_string()
        }
    } else {
        hw.gpus
            .iter()
            .map(|g| format!("{} ({:.1} GB VRAM)", g.name, g.vram_gb))
            .collect::<Vec<_>>()
            .join(", ")
    };

    format!(
        "{}/{} · {} CPU cores · {:.1} GB RAM · {gpu_desc} · recommended train backend: {}",
        hw.os, hw.arch, hw.cpu_cores, hw.system_ram_gb, hw.recommended_train_backend,
    )
}

async fn get_brain_formats() -> Json<Value> {
    Json(json!({
        "formats": crate::bridge::datasets::brain_dataset_formats_catalog(),
    }))
}

async fn recommend_from_brain(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    if body.len() > MAX_RECOMMEND_BODY_BYTES {
        return Err(ApiError::bad_request(format!(
            "brain recommend request exceeds maximum size of {MAX_RECOMMEND_BODY_BYTES} bytes"
        )));
    }
    let req: RecommendFromBrainRequest = if body.iter().all(u8::is_ascii_whitespace) {
        RecommendFromBrainRequest::default()
    } else {
        let parsed: Option<RecommendFromBrainRequest> = serde_json::from_slice(&body)
            .map_err(|e| ApiError::bad_request(format!("invalid brain recommend request: {e}")))?;
        parsed.unwrap_or_default()
    };
    let format = req.format.unwrap_or_default();

    let paths = state.paths.clone();
    let (cfg, hardware_summary, beyond_paper_signals) = tokio::task::spawn_blocking(move || {
        let hw = hardware::detect_hardware_cached(&paths);
        let cfg = finetune::recommend_finetune_from_brain_dataset(format, &hw);
        let summary = format_hardware_summary(&hw);
        let (flywheel_feedback_events, flywheel_cycles) = crate::brain::flywheel_counts(&paths);
        let mined_workflows =
            crate::brain::workflows::mine_recurring_workflows_scoped(&paths, None, 2, 20, None)
                .map_or(0, |r| r.workflows.len());
        let beyond_paper_signals = json!({
            "flywheel_feedback_events": flywheel_feedback_events,
            "flywheel_cycles": flywheel_cycles,
            "mined_workflows": mined_workflows,
        });
        (cfg, summary, beyond_paper_signals)
    })
    .await
    .map_err(|_| ApiError::internal("hardware detection failed"))?;

    Ok(Json(json!({
        "format": format.as_str(),
        "recommended_config": cfg,
        "hardware_summary": hardware_summary,
        "license_governance": {
            "origin": "local_second_brain",
            "distillation_taint_risk": false,
            "commercial_safe_default": true,
        },
        "beyond_paper_signals": beyond_paper_signals,
    })))
}

async fn list_exports(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let paths = state.paths.clone();
    let exports =
        tokio::task::spawn_blocking(move || crate::finetune::summarize_exported_datasets(&paths))
            .await
            .map_err(|_| ApiError::internal("failed to list exported datasets"))?;
    Ok(Json(json!({ "exports": exports })))
}

async fn export_dataset(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Json(cfg): Json<FinetuneConfig>,
) -> Result<Json<FinetuneExportResult>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    validate_finetune_config(&cfg)?;
    let paths = state.paths.clone();
    let result = tokio::task::spawn_blocking(move || finetune::export_dataset(&paths, &cfg))
        .await
        .map_err(|_| ApiError::internal("dataset export task failed"))?
        .map_err(|e| internal_error("dataset export failed", format!("{e:#}")))?;
    Ok(Json(result))
}

async fn export_all_paradigms(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    if body.len() > MAX_EXPORT_ALL_BODY_BYTES {
        return Err(ApiError::bad_request(format!(
            "export-all request exceeds maximum size of {MAX_EXPORT_ALL_BODY_BYTES} bytes"
        )));
    }
    let cfg: FinetuneConfig = if body.iter().all(u8::is_ascii_whitespace) {
        FinetuneConfig::default()
    } else {
        let parsed: Option<FinetuneConfig> = serde_json::from_slice(&body)
            .map_err(|e| ApiError::bad_request(format!("invalid finetune config: {e}")))?;
        parsed.unwrap_or_default()
    };
    validate_finetune_config(&cfg)?;

    let paths = state.paths.clone();
    let results =
        tokio::task::spawn_blocking(move || finetune::export_all_paradigms(&paths, &cfg))
            .await
            .map_err(|_| ApiError::internal("export-all task failed"))?
            .map_err(|e| internal_error("export-all failed", format!("{e:#}")))?;

    Ok(Json(json!({ "results": results })))
}

async fn start_job(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Json(cfg): Json<FinetuneConfig>,
) -> Result<(StatusCode, Json<FinetuneJob>), ApiError> {
    require_admin_auth(auth.as_ref())?;
    validate_finetune_config(&cfg)?;
    let job = state
        .jobs
        .start_job(&state.paths, cfg)
        .await
        .map_err(|e| internal_error("failed to start finetune job", format!("{e:#}")))?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

async fn list_jobs(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let jobs = Arc::clone(&state.jobs);
    let paths = state.paths.clone();
    let list = tokio::task::spawn_blocking(move || jobs.list_jobs(&paths))
        .await
        .map_err(|_| ApiError::internal("failed to list finetune jobs"))?;
    Ok(Json(json!({ "jobs": list })))
}

async fn get_job(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
) -> Result<Json<FinetuneJob>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    validate_job_id(&id)?;
    let jobs = Arc::clone(&state.jobs);
    let paths = state.paths.clone();
    let lookup_id = id.clone();
    let job = tokio::task::spawn_blocking(move || jobs.get_job(&paths, &lookup_id))
        .await
        .map_err(|_| ApiError::internal("failed to load finetune job"))?;

    match job {
        Some(job) => Ok(Json(job)),
        None => Err(ApiError::not_found(format!("finetune job not found: {id}"))),
    }
}

async fn get_job_logs(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
    Query(query): Query<LogsQuery>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    validate_job_id(&id)?;
    let tail = query.tail.unwrap_or(DEFAULT_LOG_TAIL).min(MAX_LOG_TAIL);
    let jobs = Arc::clone(&state.jobs);
    let paths = state.paths.clone();
    let lookup_id = id.clone();
    let lines = tokio::task::spawn_blocking(move || jobs.read_job_logs(&paths, &lookup_id, tail))
        .await
        .map_err(|_| ApiError::internal("failed to read job logs"))?
        .map_err(|e| {
            let msg = format!("{e:#}");
            if msg.contains("invalid job id") || msg.contains("escapes") {
                ApiError::bad_request(sanitize_error_message(&msg))
            } else {
                internal_error("failed to read job logs", msg)
            }
        })?;

    Ok(Json(json!({
        "id": id,
        "lines": lines,
    })))
}

async fn cancel_job(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    validate_job_id(&id)?;
    let cancelled = state.jobs.cancel_job(&id);
    Ok(Json(json!({
        "id": id,
        "cancelled": cancelled,
    })))
}

async fn stream_jobs(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let rx = state.jobs.subscribe();
    let stream = BroadcastStream::new(rx).filter_map(|item| match item {
        Ok(job) => Event::default().json_data(job).ok().map(Ok),
        Err(_) => None,
    });

    Ok(Sse::new(stream).keep_alive(KeepAlive::default()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_finetune_config_accepts_default() {
        let cfg = FinetuneConfig::default();
        assert!(validate_finetune_config(&cfg).is_ok());
    }

    #[test]
    fn test_validate_finetune_config_rejects_empty_and_null_base_model() {
        for bad_model in ["", "   \t\n", "\0", "Qwen/Qwen2.5\0-7B"] {
            let cfg = FinetuneConfig {
                base_model: bad_model.to_string(),
                ..FinetuneConfig::default()
            };
            let err = validate_finetune_config(&cfg).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }

        let bad_dataset = FinetuneConfig {
            dataset_path: Some("/tmp/train\0.jsonl".to_string()),
            ..FinetuneConfig::default()
        };
        assert_eq!(
            validate_finetune_config(&bad_dataset).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let bad_output = FinetuneConfig {
            output_dir: Some("/tmp/out\0dir".to_string()),
            ..FinetuneConfig::default()
        };
        assert_eq!(
            validate_finetune_config(&bad_output).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn test_validate_finetune_config_rejects_bad_epochs_and_numeric_bounds() {
        let bad_epochs = FinetuneConfig {
            epochs: 0,
            ..FinetuneConfig::default()
        };
        assert_eq!(
            validate_finetune_config(&bad_epochs).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let bad_batch = FinetuneConfig {
            batch_size: 0,
            ..FinetuneConfig::default()
        };
        assert_eq!(
            validate_finetune_config(&bad_batch).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let bad_accum = FinetuneConfig {
            grad_accum: 0,
            ..FinetuneConfig::default()
        };
        assert_eq!(
            validate_finetune_config(&bad_accum).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let bad_seq = FinetuneConfig {
            max_seq_len: 63,
            ..FinetuneConfig::default()
        };
        assert_eq!(
            validate_finetune_config(&bad_seq).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let min_valid_seq = FinetuneConfig {
            max_seq_len: 64,
            ..FinetuneConfig::default()
        };
        assert!(validate_finetune_config(&min_valid_seq).is_ok());

        let bad_gpus = FinetuneConfig {
            num_gpus: 0,
            ..FinetuneConfig::default()
        };
        assert_eq!(
            validate_finetune_config(&bad_gpus).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn test_validate_finetune_config_rejects_bad_learning_rate() {
        for bad_lr in [
            0.0,
            -0.0,
            -1e-4,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let cfg = FinetuneConfig {
                learning_rate: bad_lr,
                ..FinetuneConfig::default()
            };
            let err = validate_finetune_config(&cfg).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }
    }

    #[test]
    fn test_validate_finetune_config_rejects_bad_lora_dropout() {
        for good_dropout in [0.0, 0.05, 0.5, 0.99] {
            let cfg = FinetuneConfig {
                lora_dropout: good_dropout,
                ..FinetuneConfig::default()
            };
            assert!(validate_finetune_config(&cfg).is_ok());
        }

        for bad_dropout in [
            -0.01,
            1.0,
            1.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let cfg = FinetuneConfig {
                lora_dropout: bad_dropout,
                ..FinetuneConfig::default()
            };
            let err = validate_finetune_config(&cfg).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }
    }

    #[test]
    fn test_validate_job_id_accepts_valid_and_boundary_ids() {
        assert!(validate_job_id("job-20261226-061703-a1b2c3d4").is_ok());
        assert!(validate_job_id("job_1.v2").is_ok());
        let max_len_id = "a".repeat(MAX_JOB_ID_LEN);
        assert!(validate_job_id(&max_len_id).is_ok());
    }

    #[test]
    fn test_validate_job_id_rejects_null_empty_long_and_traversal() {
        let too_long = "a".repeat(MAX_JOB_ID_LEN + 1);
        for bad_id in [
            "",
            "   \t\n",
            "\0",
            "job-123\0",
            "job\0abc",
            ".",
            "..",
            "../secret",
            "job/sub",
            "job\\sub",
            too_long.as_str(),
        ] {
            let err = validate_job_id(bad_id).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }
    }

    #[tokio::test]
    async fn test_job_handlers_reject_invalid_ids_with_bad_request() {
        let tmp = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(crate::config::StorePaths::from_root(
            tmp.path().to_path_buf(),
        )));

        let too_long = "x".repeat(MAX_JOB_ID_LEN + 1);
        for bad_id in ["job\0bad", too_long.as_str(), "../escape", "   "] {
            let get_err = get_job(State(Arc::clone(&state)), None, Path(bad_id.to_string()))
                .await
                .unwrap_err();
            assert_eq!(get_err.status, StatusCode::BAD_REQUEST);

            let cancel_err =
                cancel_job(State(Arc::clone(&state)), None, Path(bad_id.to_string()))
                    .await
                    .unwrap_err();
            assert_eq!(cancel_err.status, StatusCode::BAD_REQUEST);

            let logs_err = get_job_logs(
                State(Arc::clone(&state)),
                None,
                Path(bad_id.to_string()),
                Query(LogsQuery { tail: Some(10) }),
            )
            .await
            .unwrap_err();
            assert_eq!(logs_err.status, StatusCode::BAD_REQUEST);
        }

        let missing_err = get_job(
            State(Arc::clone(&state)),
            None,
            Path("job-missing-1234".to_string()),
        )
        .await
        .unwrap_err();
        assert_eq!(missing_err.status, StatusCode::NOT_FOUND);

        let Json(cancel_body) = cancel_job(
            State(Arc::clone(&state)),
            None,
            Path("job-missing-1234".to_string()),
        )
        .await
        .unwrap();
        assert_eq!(cancel_body["id"], "job-missing-1234");
        assert_eq!(cancel_body["cancelled"], Value::Bool(false));
    }

    #[tokio::test]
    async fn test_get_brain_formats_returns_catalog() {
        let Json(body) = get_brain_formats().await;
        let formats = body["formats"]
            .as_array()
            .expect("formats must be a JSON array");
        let ids: Vec<&str> = formats
            .iter()
            .map(|entry| entry["id"].as_str().expect("format id must be a string"))
            .collect();
        assert_eq!(
            ids,
            [
                "rag_sft",
                "graph_sft",
                "embedding_triplets",
                "rag_dpo",
                "memory_sft",
                "mcp_tool_calling",
            ]
        );
        for entry in formats {
            let paradigm = entry["recommended_paradigm"]
                .as_str()
                .expect("recommended_paradigm must be a string");
            assert!(!paradigm.is_empty());
        }
    }

    #[tokio::test]
    async fn test_recommend_from_brain_supports_optional_and_all_formats() {
        let tmp = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(crate::config::StorePaths::from_root(
            tmp.path().to_path_buf(),
        )));

        let default_bodies: [&'static [u8]; 5] =
            [b"", b"   \n\t ", b"{}", b"null", br#"{"format": null}"#];
        for default_body in default_bodies {
            let Json(body) = recommend_from_brain(
                State(Arc::clone(&state)),
                None,
                Bytes::from_static(default_body),
            )
            .await
            .unwrap();
            assert_eq!(body["format"], "rag_sft");
            let summary = body["hardware_summary"]
                .as_str()
                .expect("hardware_summary must be a string");
            assert!(!summary.trim().is_empty());
            let cfg: FinetuneConfig =
                serde_json::from_value(body["recommended_config"].clone()).unwrap();
            assert!(validate_finetune_config(&cfg).is_ok());
        }

        for (fmt_str, expected_paradigm, expected_seq_len, expected_epochs) in [
            ("rag_sft", "sft_chatml", 4096_u64, 3_u64),
            ("graph_sft", "sft_chatml", 4096, 3),
            ("embedding_triplets", "embeddings", 1024, 3),
            ("rag_dpo", "dpo", 2048, 2),
            ("memory_sft", "sft_chatml", 2048, 4),
        ] {
            let payload = format!(r#"{{"format": "{fmt_str}"}}"#);
            let Json(body) =
                recommend_from_brain(State(Arc::clone(&state)), None, Bytes::from(payload))
                    .await
                    .unwrap();
            assert_eq!(body["format"], fmt_str);
            assert_eq!(body["recommended_config"]["paradigm"], expected_paradigm);
            assert_eq!(body["recommended_config"]["max_seq_len"], expected_seq_len);
            assert_eq!(body["recommended_config"]["epochs"], expected_epochs);
            assert!(
                !body["hardware_summary"]
                    .as_str()
                    .unwrap_or_default()
                    .trim()
                    .is_empty()
            );
            let cfg: FinetuneConfig =
                serde_json::from_value(body["recommended_config"].clone()).unwrap();
            assert!(validate_finetune_config(&cfg).is_ok());
        }

        let bad_bodies: [&'static [u8]; 3] = [
            br#"{"format": "unknown_format"}"#,
            b"{not valid json",
            br#"{"format": 123}"#,
        ];
        for bad_body in bad_bodies {
            let err = recommend_from_brain(
                State(Arc::clone(&state)),
                None,
                Bytes::from_static(bad_body),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }
    }

    #[tokio::test]
    async fn test_get_governance_route_returns_recommendations_array() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = crate::config::StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = Arc::new(AppState::new(paths));
        let app = router().with_state(state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let resp = reqwest::Client::new()
            .get(format!("http://{addr}/api/finetune/governance"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        let body: Value = resp.json().await.unwrap();
        server.abort();

        let recs = body
            .get("recommendations")
            .and_then(Value::as_array)
            .expect("recommendations must be a JSON array");
        assert!(recs.len() <= MAX_GOVERNANCE_RECOMMENDATIONS);
        for entry in recs {
            let obj = entry
                .as_object()
                .expect("each governance recommendation must be a JSON object");
            assert!(obj
                .get("id")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty()));
            assert!(obj
                .get("category")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty()));
        }
        assert!(
            recs.iter().any(|entry| {
                entry.get("id").and_then(Value::as_str) == Some("scoped_guest_tokens")
            }),
            "empty store should include scoped_guest_tokens governance recommendation"
        );
    }

    #[tokio::test]
    async fn test_recommend_from_brain_includes_license_governance() {
        let tmp = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(crate::config::StorePaths::from_root(
            tmp.path().to_path_buf(),
        )));
        let app = router().with_state(state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let resp = reqwest::Client::new()
            .post(format!("http://{addr}/api/finetune/recommend-from-brain"))
            .json(&json!({ "format": "rag_sft" }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        let body: Value = resp.json().await.unwrap();
        server.abort();

        assert_eq!(body["format"], "rag_sft");
        assert!(body["recommended_config"].is_object());
        assert!(body["hardware_summary"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty()));
        assert_eq!(
            body["license_governance"],
            json!({
                "origin": "local_second_brain",
                "distillation_taint_risk": false,
                "commercial_safe_default": true,
            })
        );
    }

    #[tokio::test]
    async fn test_recommend_from_brain_includes_beyond_paper_signals() {
        let tmp = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(crate::config::StorePaths::from_root(
            tmp.path().to_path_buf(),
        )));

        let Json(body) = recommend_from_brain(
            State(state),
            None,
            Bytes::from_static(br#"{"format": "rag_sft"}"#),
        )
        .await
        .unwrap();

        let signals = body
            .get("beyond_paper_signals")
            .and_then(Value::as_object)
            .expect("beyond_paper_signals must be a JSON object");
        assert_eq!(signals.len(), 3);
        assert_eq!(
            signals
                .get("flywheel_feedback_events")
                .and_then(Value::as_u64),
            Some(0)
        );
        assert_eq!(
            signals.get("flywheel_cycles").and_then(Value::as_u64),
            Some(0)
        );
        assert_eq!(
            signals.get("mined_workflows").and_then(Value::as_u64),
            Some(0)
        );
    }

    #[tokio::test]
    async fn test_train_admin_endpoints_reject_guest_tokens() {
        use crate::brain::tokens::TokenPermission;

        let tmp = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(crate::config::StorePaths::from_root(
            tmp.path().to_path_buf(),
        )));

        for perm in [TokenPermission::ReadOnly, TokenPermission::ReadWrite] {
            let guest = Some(Extension(AuthContext::Guest {
                token_id: "tok-guest".to_string(),
                label: "guest".to_string(),
                scopes: vec!["public".to_string()],
                permission: perm,
            }));

            let start_err = start_job(
                State(Arc::clone(&state)),
                guest.clone(),
                Json(FinetuneConfig {
                    dry_run: true,
                    ..FinetuneConfig::default()
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(start_err.status, StatusCode::FORBIDDEN);

            let cancel_err = cancel_job(
                State(Arc::clone(&state)),
                guest.clone(),
                Path("job-123".to_string()),
            )
            .await
            .unwrap_err();
            assert_eq!(cancel_err.status, StatusCode::FORBIDDEN);

            let rec_err = recommend_from_brain(
                State(Arc::clone(&state)),
                guest.clone(),
                Bytes::from_static(b"{}"),
            )
            .await
            .unwrap_err();
            assert_eq!(rec_err.status, StatusCode::FORBIDDEN);

            let export_err = export_dataset(
                State(Arc::clone(&state)),
                guest.clone(),
                Json(FinetuneConfig::default()),
            )
            .await
            .unwrap_err();
            assert_eq!(export_err.status, StatusCode::FORBIDDEN);

            let export_all_err = export_all_paradigms(
                State(Arc::clone(&state)),
                guest.clone(),
                Bytes::from_static(b"{}"),
            )
            .await
            .unwrap_err();
            assert_eq!(export_all_err.status, StatusCode::FORBIDDEN);

            let list_exports_err = list_exports(State(Arc::clone(&state)), guest.clone())
                .await
                .unwrap_err();
            assert_eq!(list_exports_err.status, StatusCode::FORBIDDEN);

            let list_jobs_err = list_jobs(State(Arc::clone(&state)), guest.clone())
                .await
                .unwrap_err();
            assert_eq!(list_jobs_err.status, StatusCode::FORBIDDEN);

            let get_job_err = get_job(
                State(Arc::clone(&state)),
                guest.clone(),
                Path("job-123".to_string()),
            )
            .await
            .unwrap_err();
            assert_eq!(get_job_err.status, StatusCode::FORBIDDEN);

            let logs_err = get_job_logs(
                State(Arc::clone(&state)),
                guest,
                Path("job-123".to_string()),
                Query(LogsQuery { tail: None }),
            )
            .await
            .unwrap_err();
            assert_eq!(logs_err.status, StatusCode::FORBIDDEN);
        }

        for admin_ctx in [
            Some(Extension(AuthContext::Master)),
            Some(Extension(AuthContext::LocalOpen)),
        ] {
            assert!(recommend_from_brain(
                State(Arc::clone(&state)),
                admin_ctx.clone(),
                Bytes::from_static(b"{}"),
            )
            .await
            .is_ok());
            assert!(cancel_job(
                State(Arc::clone(&state)),
                admin_ctx,
                Path("job-missing".to_string()),
            )
            .await
            .is_ok());
        }
    }

    #[tokio::test]
    async fn test_train_config_and_body_dos_bounds_and_sanitization() {
        let huge_base = FinetuneConfig {
            base_model: "b".repeat(MAX_BASE_MODEL_LEN + 1),
            ..FinetuneConfig::default()
        };
        assert_eq!(
            validate_finetune_config(&huge_base).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let huge_dataset = FinetuneConfig {
            dataset_path: Some("d".repeat(MAX_PATH_LEN + 1)),
            ..FinetuneConfig::default()
        };
        assert_eq!(
            validate_finetune_config(&huge_dataset).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let huge_output = FinetuneConfig {
            output_dir: Some("o".repeat(MAX_PATH_LEN + 1)),
            ..FinetuneConfig::default()
        };
        assert_eq!(
            validate_finetune_config(&huge_output).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let ctrl_output = FinetuneConfig {
            output_dir: Some("/tmp/out\ndir".to_string()),
            ..FinetuneConfig::default()
        };
        assert_eq!(
            validate_finetune_config(&ctrl_output).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let tmp = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(crate::config::StorePaths::from_root(
            tmp.path().to_path_buf(),
        )));
        let huge_body = Bytes::from(vec![b' '; MAX_RECOMMEND_BODY_BYTES + 1]);
        let err = recommend_from_brain(State(state), None, huge_body)
            .await
            .unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);

        let raw = concat!("failed to write /Users/alice/.panyaforge/jobs/train.log with ghp", "_1234567890abcdefghijklmnopqrstuvwxyz: disk full");
        let safe = sanitize_error_message(raw);
        assert!(!safe.contains("/Users/alice"), "leaked path: {safe}");
        assert!(!safe.contains("ghp_1234"), "leaked secret: {safe}");
        assert!(safe.contains("[PATH]"));
        assert!(safe.contains("[REDACTED]"));
    }
}
