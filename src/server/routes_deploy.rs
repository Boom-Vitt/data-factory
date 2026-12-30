use crate::brain::tokens::AuthContext;
use crate::deploy;
use crate::deploy::runner::ServeManager;
use crate::hardware;
use crate::types::{DeployArtifactPlan, DeployConfig, ServeProcessInfo};
use axum::extract::{Extension, Path, Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;

use super::{ApiError, AppState};

const DEFAULT_LOG_TAIL_LINES: usize = 120;
const MAX_LOG_TAIL_LINES: usize = 10_000;
const MAX_SERVE_ID_LEN: usize = 128;
const MAX_MODEL_PATH_LEN: usize = 2048;
const MAX_ADAPTER_PATH_LEN: usize = 2048;
const MAX_SERVED_MODEL_NAME_LEN: usize = 256;
const MAX_HOST_LEN: usize = 256;
const MAX_SHORT_CONFIG_FIELD_LEN: usize = 128;
const MAX_ERROR_MESSAGE_CHARS: usize = 512;
pub const BEYOND_PAPER_PROXY_MODELS: [&str; 6] = [
    "panyaforge-agentic",
    "panyaforge-raptor",
    "panyaforge-architect",
    "panyaforge-budget",
    "panyaforge-hippo",
    "panyaforge-prospective",
];

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct DeployPlanRequest {
    #[serde(flatten)]
    config: DeployConfig,
    #[serde(default = "default_true")]
    save_files: bool,
}

#[derive(Debug, Deserialize)]
struct DeployServeRequest {
    #[serde(flatten)]
    config: DeployConfig,
    #[serde(default)]
    dry_run: bool,
}

#[derive(Debug, Deserialize)]
struct ServeLogsQuery {
    tail: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct RecommendSecondBrainQuery {
    model_path: Option<String>,
}

pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/deploy/engines", get(get_deploy_engines))
        .route("/api/deploy/plan", post(post_deploy_plan))
        .route(
            "/api/deploy/recommend-second-brain",
            get(get_deploy_recommend_second_brain),
        )
        .route("/api/deploy/saved", get(get_deploy_saved))
        .route("/api/deploy/serve", post(post_deploy_serve))
        .route("/api/deploy/serves", get(get_deploy_serves))
        .route("/api/deploy/serves/{id}/stop", post(post_deploy_serve_stop))
        .route("/api/deploy/serves/{id}/logs", get(get_deploy_serve_logs))
        .route("/api/deploy/serves/{id}/health", get(get_deploy_serve_health))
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

pub fn validate_deploy_config(cfg: &DeployConfig) -> Result<(), ApiError> {
    if cfg.model_path.trim().is_empty() || cfg.model_path.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "model_path must not be empty or contain null bytes or control characters",
        ));
    }
    if cfg.model_path.len() > MAX_MODEL_PATH_LEN {
        return Err(ApiError::bad_request(format!(
            "model_path must not exceed {MAX_MODEL_PATH_LEN} bytes"
        )));
    }
    if let Some(path) = cfg.adapter_path.as_deref() {
        if path.chars().any(char::is_control) {
            return Err(ApiError::bad_request(
                "adapter_path must not contain null bytes or control characters",
            ));
        }
        if path.len() > MAX_ADAPTER_PATH_LEN {
            return Err(ApiError::bad_request(format!(
                "adapter_path must not exceed {MAX_ADAPTER_PATH_LEN} bytes"
            )));
        }
    }
    if cfg.served_model_name.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "served_model_name must not contain null bytes or control characters",
        ));
    }
    if cfg.served_model_name.len() > MAX_SERVED_MODEL_NAME_LEN {
        return Err(ApiError::bad_request(format!(
            "served_model_name must not exceed {MAX_SERVED_MODEL_NAME_LEN} bytes"
        )));
    }
    if cfg.quantization.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "quantization must not contain null bytes or control characters",
        ));
    }
    if cfg.quantization.len() > MAX_SHORT_CONFIG_FIELD_LEN {
        return Err(ApiError::bad_request(format!(
            "quantization must not exceed {MAX_SHORT_CONFIG_FIELD_LEN} bytes"
        )));
    }
    if cfg.host.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "host must not contain null bytes or control characters",
        ));
    }
    if cfg.host.len() > MAX_HOST_LEN {
        return Err(ApiError::bad_request(format!(
            "host must not exceed {MAX_HOST_LEN} bytes"
        )));
    }
    if cfg.gpu_profile.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "gpu_profile must not contain null bytes or control characters",
        ));
    }
    if cfg.gpu_profile.len() > MAX_SHORT_CONFIG_FIELD_LEN {
        return Err(ApiError::bad_request(format!(
            "gpu_profile must not exceed {MAX_SHORT_CONFIG_FIELD_LEN} bytes"
        )));
    }
    if cfg.port == 0 {
        return Err(ApiError::bad_request("port must be greater than 0"));
    }
    if cfg.tensor_parallel == 0 {
        return Err(ApiError::bad_request(
            "tensor_parallel must be greater than 0",
        ));
    }
    if cfg.max_model_len < 128 {
        return Err(ApiError::bad_request("max_model_len must be at least 128"));
    }
    if !cfg.gpu_memory_utilization.is_finite()
        || !(0.1..=0.99).contains(&cfg.gpu_memory_utilization)
    {
        return Err(ApiError::bad_request(
            "gpu_memory_utilization must be finite and within 0.1..=0.99",
        ));
    }
    Ok(())
}

pub fn validate_serve_id(id: &str) -> Result<(), ApiError> {
    if id.trim().is_empty() {
        return Err(ApiError::bad_request("serve id must not be empty"));
    }
    if id.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "serve id must not contain null bytes or control characters",
        ));
    }
    if id.len() > MAX_SERVE_ID_LEN {
        return Err(ApiError::bad_request(format!(
            "serve id must not exceed {MAX_SERVE_ID_LEN} characters"
        )));
    }
    if id == "." || id.contains("..") || id.contains(['/', '\\']) {
        return Err(ApiError::bad_request(
            "serve id must not contain path separators or traversal segments",
        ));
    }
    Ok(())
}

async fn get_deploy_engines(State(state): State<Arc<AppState>>) -> Result<Json<Value>, ApiError> {
    let paths = state.paths.clone();
    let hw = tokio::task::spawn_blocking(move || hardware::detect_hardware_cached(&paths))
        .await
        .map_err(|_| ApiError::internal("hardware detection failed"))?;

    let engines = deploy::list_deploy_engines(&hw);
    let recommended_order: Vec<String> = deploy::recommend_engines_for_hardware(&hw)
        .into_iter()
        .map(|engine| engine.as_str().to_string())
        .collect();

    Ok(Json(json!({
        "engines": engines,
        "recommended_order": recommended_order,
        "hardware": hw,
        "gpu_profiles": gpu_profiles_catalog(),
        "beyond_paper_proxy_models": BEYOND_PAPER_PROXY_MODELS,
    })))
}

async fn post_deploy_plan(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<DeployPlanRequest>,
) -> Result<Json<DeployArtifactPlan>, ApiError> {
    if req.save_files {
        require_admin_auth(auth.as_ref())?;
    }
    validate_deploy_config(&req.config)?;

    let paths = state.paths.clone();
    let config = req.config;
    let save_files = req.save_files;

    let plan = tokio::task::spawn_blocking(move || {
        let hw = hardware::detect_hardware_cached(&paths);
        deploy::plan_deployment(&paths, &config, &hw, save_files)
    })
    .await
    .map_err(|_| ApiError::internal("deployment planning task failed"))?
    .map_err(|err| internal_error("failed to build deployment plan", format!("{err:#}")))?;

    Ok(Json(plan))
}

async fn get_deploy_recommend_second_brain(
    State(state): State<Arc<AppState>>,
    Query(query): Query<RecommendSecondBrainQuery>,
) -> Result<Json<Value>, ApiError> {
    if let Some(path) = query.model_path.as_deref() {
        if path.chars().any(char::is_control) {
            return Err(ApiError::bad_request(
                "model_path must not contain null bytes or control characters",
            ));
        }
        if path.len() > MAX_MODEL_PATH_LEN {
            return Err(ApiError::bad_request(format!(
                "model_path must not exceed {MAX_MODEL_PATH_LEN} bytes"
            )));
        }
    }

    let paths = state.paths.clone();
    let model_path = query.model_path.unwrap_or_default();

    let (cfg, plan) = tokio::task::spawn_blocking(move || {
        let hw = hardware::detect_hardware_cached(&paths);
        let cfg = deploy::recommend_serving_for_second_brain(&hw, &model_path);
        let plan_res = deploy::plan_deployment(&paths, &cfg, &hw, false);
        plan_res.map(|plan| (cfg, plan))
    })
    .await
    .map_err(|_| ApiError::internal("second-brain deploy recommendation task failed"))?
    .map_err(|err| {
        internal_error(
            "failed to build second-brain deployment plan",
            format!("{err:#}"),
        )
    })?;

    Ok(Json(json!({
        "recommended_config": cfg,
        "plan": plan,
        "proxy_endpoint": "/v1/chat/completions",
        "beyond_paper_proxy_models": BEYOND_PAPER_PROXY_MODELS,
    })))
}

async fn get_deploy_saved(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let paths = state.paths.clone();
    let deployments = tokio::task::spawn_blocking(move || deploy::list_saved_deployments(&paths))
        .await
        .map_err(|_| ApiError::internal("failed to list saved deployments"))?;

    Ok(Json(json!({ "deployments": deployments })))
}

async fn post_deploy_serve(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<DeployServeRequest>,
) -> Result<(StatusCode, Json<ServeProcessInfo>), ApiError> {
    require_admin_auth(auth.as_ref())?;
    validate_deploy_config(&req.config)?;

    let info = state
        .serves
        .start_serve(&state.paths, req.config, req.dry_run)
        .await
        .map_err(|err| {
            let msg = format!("{err:#}");
            if is_client_serve_error(&msg) {
                ApiError::bad_request(sanitize_error_message(&msg))
            } else {
                internal_error("failed to start serve process", msg)
            }
        })?;

    Ok((StatusCode::ACCEPTED, Json(info)))
}

async fn get_deploy_serves(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let serves = state.serves.list_serves();
    Ok(Json(json!({ "serves": serves })))
}

async fn post_deploy_serve_stop(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    validate_serve_id(&id)?;
    let stopped = state.serves.stop_serve(&id);
    Ok(Json(json!({
        "id": id,
        "stopped": stopped,
    })))
}

async fn get_deploy_serve_logs(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
    Query(query): Query<ServeLogsQuery>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    validate_serve_id(&id)?;
    let tail = query
        .tail
        .unwrap_or(DEFAULT_LOG_TAIL_LINES)
        .min(MAX_LOG_TAIL_LINES);
    let serves = Arc::clone(&state.serves);
    let paths = state.paths.clone();
    let id_for_read = id.clone();

    let lines = tokio::task::spawn_blocking(move || serves.read_serve_logs(&paths, &id_for_read, tail))
        .await
        .map_err(|_| ApiError::internal("log reader task failed"))?
        .map_err(|err| internal_error("failed to read serve logs", format!("{err:#}")))?;

    Ok(Json(json!({
        "id": id,
        "lines": lines,
    })))
}

async fn get_deploy_serve_health(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    validate_serve_id(&id)?;
    let info = state
        .serves
        .list_serves()
        .into_iter()
        .find(|s| s.id == id)
        .ok_or_else(|| ApiError::not_found(format!("serve process not found: {id}")))?;

    let healthy = ServeManager::probe_openai_health(&info.openai_url).await;

    Ok(Json(json!({
        "id": info.id,
        "healthy": healthy,
        "openai_url": info.openai_url,
    })))
}

fn is_client_serve_error(msg: &str) -> bool {
    msg.contains("model_path must not be empty")
        || msg.contains("serve port must be greater than 0")
        || msg.contains("invalid bind host")
        || msg.contains("refusing to bind non-loopback host")
}

fn gpu_profiles_catalog() -> Vec<Value> {
    vec![
        json!({
            "id": "auto",
            "label": "Auto-Detect This Machine",
            "label_en": "Auto-Detect This Machine",
            "label_th": "ตรวจจับฮาร์ดแวร์เครื่องนี้อัตโนมัติ",
            "vendor": "auto",
            "vram_gb": Value::Null,
            "arch": "auto",
            "supports_fp8": false,
            "recommended_engines": ["vllm", "mlx", "llama_cpp"],
        }),
        json!({
            "id": "rtx_3060_12g",
            "label": "NVIDIA RTX 3060 (12 GB)",
            "label_en": "NVIDIA GeForce RTX 3060 (12 GB · Ampere)",
            "label_th": "NVIDIA GeForce RTX 3060 (12 GB · Ampere)",
            "vendor": "nvidia",
            "vram_gb": 12.0,
            "arch": "Ampere (sm_86)",
            "supports_fp8": false,
            "recommended_engines": ["vllm", "sglang", "exllama_v2", "llama_cpp"],
        }),
        json!({
            "id": "rtx_3090_24g",
            "label": "NVIDIA RTX 3090 (24 GB)",
            "label_en": "NVIDIA GeForce RTX 3090 (24 GB · Ampere)",
            "label_th": "NVIDIA GeForce RTX 3090 (24 GB · Ampere)",
            "vendor": "nvidia",
            "vram_gb": 24.0,
            "arch": "Ampere (sm_86)",
            "supports_fp8": false,
            "recommended_engines": ["vllm", "sglang", "exllama_v2", "tensorrt_llm"],
        }),
        json!({
            "id": "rtx_4070_12g",
            "label": "NVIDIA RTX 4070 (12 GB)",
            "label_en": "NVIDIA GeForce RTX 4070 (12 GB · Ada)",
            "label_th": "NVIDIA GeForce RTX 4070 (12 GB · Ada)",
            "vendor": "nvidia",
            "vram_gb": 12.0,
            "arch": "Ada Lovelace (sm_89)",
            "supports_fp8": true,
            "recommended_engines": ["vllm", "sglang", "tensorrt_llm", "exllama_v2"],
        }),
        json!({
            "id": "rtx_4090_24g",
            "label": "NVIDIA RTX 4090 (24 GB)",
            "label_en": "NVIDIA GeForce RTX 4090 (24 GB · Ada)",
            "label_th": "NVIDIA GeForce RTX 4090 (24 GB · Ada)",
            "vendor": "nvidia",
            "vram_gb": 24.0,
            "arch": "Ada Lovelace (sm_89)",
            "supports_fp8": true,
            "recommended_engines": ["vllm", "sglang", "tensorrt_llm", "exllama_v2"],
        }),
        json!({
            "id": "rtx_5090_32g",
            "label": "NVIDIA RTX 5090 (32 GB)",
            "label_en": "NVIDIA GeForce RTX 5090 (32 GB · Blackwell)",
            "label_th": "NVIDIA GeForce RTX 5090 (32 GB · Blackwell)",
            "vendor": "nvidia",
            "vram_gb": 32.0,
            "arch": "Blackwell (sm_120)",
            "supports_fp8": true,
            "recommended_engines": ["vllm", "sglang", "tensorrt_llm", "exllama_v2"],
        }),
        json!({
            "id": "l40s_48g",
            "label": "NVIDIA L40S (48 GB)",
            "label_en": "NVIDIA L40S (48 GB · Ada Datacenter)",
            "label_th": "NVIDIA L40S (48 GB · Ada Datacenter)",
            "vendor": "nvidia",
            "vram_gb": 48.0,
            "arch": "Ada Lovelace (sm_89)",
            "supports_fp8": true,
            "recommended_engines": ["vllm", "sglang", "tensorrt_llm"],
        }),
        json!({
            "id": "h100_80g",
            "label": "NVIDIA H100 (80 GB)",
            "label_en": "NVIDIA H100 (80 GB · Hopper)",
            "label_th": "NVIDIA H100 (80 GB · Hopper)",
            "vendor": "nvidia",
            "vram_gb": 80.0,
            "arch": "Hopper (sm_90)",
            "supports_fp8": true,
            "recommended_engines": ["vllm", "sglang", "tensorrt_llm"],
        }),
        json!({
            "id": "apple_silicon",
            "label": "Apple Silicon (M1 / M2 / M3 / M4)",
            "label_en": "Apple Silicon Unified Memory (macOS)",
            "label_th": "Apple Silicon Unified Memory (macOS)",
            "vendor": "apple",
            "vram_gb": Value::Null,
            "arch": "Apple Metal",
            "supports_fp8": false,
            "recommended_engines": ["mlx", "llama_cpp", "ollama"],
        }),
        json!({
            "id": "rocm",
            "label": "AMD Radeon / Instinct (ROCm)",
            "label_en": "AMD Radeon / Instinct GPU (ROCm)",
            "label_th": "การ์ดจอ AMD Radeon / Instinct (ROCm)",
            "vendor": "amd",
            "vram_gb": Value::Null,
            "arch": "ROCm",
            "supports_fp8": false,
            "recommended_engines": ["vllm", "sglang", "llama_cpp", "ollama"],
        }),
        json!({
            "id": "cpu",
            "label": "CPU Only (GGUF / OpenVINO / ONNX)",
            "label_en": "CPU Only (x86_64 / ARM64)",
            "label_th": "รันบน CPU เท่านั้น (GGUF / OpenVINO / ONNX)",
            "vendor": "cpu",
            "vram_gb": 0.0,
            "arch": "CPU",
            "supports_fp8": false,
            "recommended_engines": ["llama_cpp", "ollama", "openvino", "onnx_genai"],
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_deploy_config_accepts_default() {
        let cfg = DeployConfig::default();
        assert!(validate_deploy_config(&cfg).is_ok());
    }

    #[test]
    fn validate_deploy_config_rejects_empty_and_null_model_path() {
        for bad_path in ["", "   ", "Qwen/Qwen2.5-7B\0-Instruct"] {
            let cfg = DeployConfig {
                model_path: bad_path.to_string(),
                ..DeployConfig::default()
            };
            let err = validate_deploy_config(&cfg).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }
    }

    #[test]
    fn validate_deploy_config_rejects_null_bytes_in_adapter_and_served_name() {
        let bad_adapter = DeployConfig {
            adapter_path: Some("/tmp/lora\0adapter".to_string()),
            ..DeployConfig::default()
        };
        assert_eq!(
            validate_deploy_config(&bad_adapter).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let bad_name = DeployConfig {
            served_model_name: "panyaforge\0model".to_string(),
            ..DeployConfig::default()
        };
        assert_eq!(
            validate_deploy_config(&bad_name).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn validate_deploy_config_rejects_zero_port_and_invalid_sizing() {
        let zero_port = DeployConfig {
            port: 0,
            ..DeployConfig::default()
        };
        assert_eq!(
            validate_deploy_config(&zero_port).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let zero_tp = DeployConfig {
            tensor_parallel: 0,
            ..DeployConfig::default()
        };
        assert_eq!(
            validate_deploy_config(&zero_tp).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let tiny_ctx = DeployConfig {
            max_model_len: 64,
            ..DeployConfig::default()
        };
        assert_eq!(
            validate_deploy_config(&tiny_ctx).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn validate_deploy_config_rejects_bad_gpu_memory_utilization() {
        for bad_util in [
            0.0,
            0.05,
            1.0,
            -0.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let cfg = DeployConfig {
                gpu_memory_utilization: bad_util,
                ..DeployConfig::default()
            };
            let err = validate_deploy_config(&cfg).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }

        for ok_util in [0.1, 0.5, 0.99] {
            let cfg = DeployConfig {
                gpu_memory_utilization: ok_util,
                ..DeployConfig::default()
            };
            assert!(validate_deploy_config(&cfg).is_ok());
        }
    }

    #[test]
    fn validate_serve_id_accepts_valid_ids() {
        let max_len_id = "a".repeat(MAX_SERVE_ID_LEN);
        for ok_id in [
            "a",
            "vllm_1234abcd",
            "tensorrt_llm_deadbeef",
            "mlx-serve-1",
            max_len_id.as_str(),
        ] {
            assert!(
                validate_serve_id(ok_id).is_ok(),
                "expected id {ok_id:?} to be valid"
            );
        }
    }

    #[test]
    fn validate_serve_id_rejects_empty_null_and_oversized() {
        let oversized = "a".repeat(MAX_SERVE_ID_LEN + 1);
        let huge = "x".repeat(512);
        for bad_id in [
            "",
            "   ",
            "\t\n",
            "\0",
            "vllm_\0abc",
            "serve\0",
            oversized.as_str(),
            huge.as_str(),
        ] {
            let err = validate_serve_id(bad_id).unwrap_err();
            assert_eq!(
                err.status,
                StatusCode::BAD_REQUEST,
                "expected 400 for id {bad_id:?}"
            );
        }
    }

    #[tokio::test]
    async fn serve_id_handlers_reject_invalid_ids_with_bad_request() {
        let tmp = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(crate::config::StorePaths::from_root(
            tmp.path().to_path_buf(),
        )));

        let oversized = "a".repeat(MAX_SERVE_ID_LEN + 1);
        for bad_id in ["", "   ", "vllm\0bad", oversized.as_str()] {
            let stop_err = post_deploy_serve_stop(
                State(Arc::clone(&state)),
                None,
                Path(bad_id.to_string()),
            )
            .await
            .unwrap_err();
            assert_eq!(stop_err.status, StatusCode::BAD_REQUEST);

            let logs_err = get_deploy_serve_logs(
                State(Arc::clone(&state)),
                None,
                Path(bad_id.to_string()),
                Query(ServeLogsQuery { tail: None }),
            )
            .await
            .unwrap_err();
            assert_eq!(logs_err.status, StatusCode::BAD_REQUEST);

            let health_err = get_deploy_serve_health(
                State(Arc::clone(&state)),
                None,
                Path(bad_id.to_string()),
            )
            .await
            .unwrap_err();
            assert_eq!(health_err.status, StatusCode::BAD_REQUEST);
        }

        let Json(stop_body) = post_deploy_serve_stop(
            State(Arc::clone(&state)),
            None,
            Path("vllm_deadbeef".to_string()),
        )
        .await
        .unwrap();
        assert_eq!(stop_body["id"], "vllm_deadbeef");
        assert_eq!(stop_body["stopped"], false);

        let missing_err = get_deploy_serve_health(
            State(Arc::clone(&state)),
            None,
            Path("vllm_deadbeef".to_string()),
        )
        .await
        .unwrap_err();
        assert_eq!(missing_err.status, StatusCode::NOT_FOUND);
    }

    #[test]
    fn gpu_profiles_catalog_is_complete_and_well_formed() {
        use crate::types::DeployEngine;
        use std::collections::HashSet;

        let profiles = gpu_profiles_catalog();
        let expected_ids = [
            "auto",
            "rtx_3060_12g",
            "rtx_3090_24g",
            "rtx_4070_12g",
            "rtx_4090_24g",
            "rtx_5090_32g",
            "l40s_48g",
            "h100_80g",
            "apple_silicon",
            "rocm",
            "cpu",
        ];

        let actual_ids: Vec<&str> = profiles
            .iter()
            .map(|p| p["id"].as_str().expect("profile id must be a string"))
            .collect();
        assert_eq!(actual_ids, expected_ids);

        let unique_ids: HashSet<&str> = actual_ids.iter().copied().collect();
        assert_eq!(unique_ids.len(), expected_ids.len());

        let valid_engines: HashSet<&str> =
            DeployEngine::all().iter().map(DeployEngine::as_str).collect();

        for profile in &profiles {
            let id = profile["id"].as_str().unwrap();
            for field in ["label", "label_en", "label_th", "vendor", "arch"] {
                let val = profile[field]
                    .as_str()
                    .unwrap_or_else(|| panic!("profile {id} missing string field {field}"));
                assert!(!val.trim().is_empty(), "profile {id} has empty {field}");
            }

            let vram = &profile["vram_gb"];
            assert!(
                vram.is_null() || vram.as_f64().is_some_and(|v| v.is_finite() && v >= 0.0),
                "profile {id} has invalid vram_gb: {vram}"
            );

            let supports_fp8 = profile["supports_fp8"]
                .as_bool()
                .unwrap_or_else(|| panic!("profile {id} supports_fp8 must be bool"));
            let expected_fp8 = matches!(
                id,
                "rtx_4070_12g" | "rtx_4090_24g" | "rtx_5090_32g" | "l40s_48g" | "h100_80g"
            );
            assert_eq!(
                supports_fp8, expected_fp8,
                "profile {id} supports_fp8 mismatch"
            );

            let engines = profile["recommended_engines"]
                .as_array()
                .unwrap_or_else(|| panic!("profile {id} recommended_engines must be an array"));
            assert!(
                !engines.is_empty(),
                "profile {id} must list at least one recommended engine"
            );
            for eng in engines {
                let eng_id = eng
                    .as_str()
                    .unwrap_or_else(|| panic!("profile {id} engine entry must be a string"));
                assert!(
                    valid_engines.contains(eng_id),
                    "profile {id} references unknown engine {eng_id}"
                );
            }
        }
    }

    #[tokio::test]
    async fn recommend_second_brain_returns_plan_and_rejects_null_model_path() {
        let tmp = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(crate::config::StorePaths::from_root(
            tmp.path().to_path_buf(),
        )));

        for bad_path in ["\0", "Qwen/\0model", "model\0"] {
            let err = get_deploy_recommend_second_brain(
                State(Arc::clone(&state)),
                Query(RecommendSecondBrainQuery {
                    model_path: Some(bad_path.to_string()),
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(
                err.status,
                StatusCode::BAD_REQUEST,
                "expected 400 for model_path {bad_path:?}"
            );
        }

        let Json(default_body) = get_deploy_recommend_second_brain(
            State(Arc::clone(&state)),
            Query(RecommendSecondBrainQuery { model_path: None }),
        )
        .await
        .unwrap();
        assert_eq!(default_body["proxy_endpoint"], "/v1/chat/completions");
        assert_eq!(
            default_body["recommended_config"]["served_model_name"],
            "panyaforge-brain-upstream"
        );
        assert!(
            !default_body["recommended_config"]["model_path"]
                .as_str()
                .unwrap_or_default()
                .is_empty()
        );
        assert!(default_body["plan"]["saved_dir"].is_null());
        assert!(
            !default_body["plan"]["serve_command"]
                .as_str()
                .unwrap_or_default()
                .is_empty()
        );
        assert!(!tmp.path().join("deployments").exists());

        let Json(custom_body) = get_deploy_recommend_second_brain(
            State(Arc::clone(&state)),
            Query(RecommendSecondBrainQuery {
                model_path: Some("  custom/second-brain-7b  ".to_string()),
            }),
        )
        .await
        .unwrap();
        assert_eq!(custom_body["proxy_endpoint"], "/v1/chat/completions");
        assert_eq!(
            custom_body["recommended_config"]["model_path"],
            "custom/second-brain-7b"
        );
        assert!(custom_body["plan"]["saved_dir"].is_null());
        assert_eq!(
            custom_body["plan"]["engine"],
            custom_body["recommended_config"]["engine"]
        );
    }

    #[tokio::test]
    async fn deploy_endpoints_advertise_beyond_paper_proxy_models() {
        let tmp = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(crate::config::StorePaths::from_root(
            tmp.path().to_path_buf(),
        )));
        let expected = json!([
            "panyaforge-agentic",
            "panyaforge-raptor",
            "panyaforge-architect",
            "panyaforge-budget",
            "panyaforge-hippo",
            "panyaforge-prospective",
        ]);

        let Json(engines_body) = get_deploy_engines(State(Arc::clone(&state)))
            .await
            .unwrap();
        assert_eq!(engines_body["beyond_paper_proxy_models"], expected);

        let Json(recommend_body) = get_deploy_recommend_second_brain(
            State(state),
            Query(RecommendSecondBrainQuery { model_path: None }),
        )
        .await
        .unwrap();
        assert_eq!(recommend_body["beyond_paper_proxy_models"], expected);
    }

    #[tokio::test]
    async fn deploy_admin_endpoints_reject_guest_tokens_and_allow_dry_plan() {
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

            let serve_err = post_deploy_serve(
                State(Arc::clone(&state)),
                guest.clone(),
                Json(DeployServeRequest {
                    config: DeployConfig::default(),
                    dry_run: true,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(serve_err.status, StatusCode::FORBIDDEN);

            let stop_err = post_deploy_serve_stop(
                State(Arc::clone(&state)),
                guest.clone(),
                Path("vllm_deadbeef".to_string()),
            )
            .await
            .unwrap_err();
            assert_eq!(stop_err.status, StatusCode::FORBIDDEN);

            let save_plan_err = post_deploy_plan(
                State(Arc::clone(&state)),
                guest.clone(),
                Json(DeployPlanRequest {
                    config: DeployConfig::default(),
                    save_files: true,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(save_plan_err.status, StatusCode::FORBIDDEN);

            // Non-persisting plan generation does not mutate disk and stays allowed.
            assert!(post_deploy_plan(
                State(Arc::clone(&state)),
                guest.clone(),
                Json(DeployPlanRequest {
                    config: DeployConfig::default(),
                    save_files: false,
                }),
            )
            .await
            .is_ok());

            let saved_err = get_deploy_saved(State(Arc::clone(&state)), guest.clone())
                .await
                .unwrap_err();
            assert_eq!(saved_err.status, StatusCode::FORBIDDEN);

            let serves_err = get_deploy_serves(State(Arc::clone(&state)), guest.clone())
                .await
                .unwrap_err();
            assert_eq!(serves_err.status, StatusCode::FORBIDDEN);

            let logs_err = get_deploy_serve_logs(
                State(Arc::clone(&state)),
                guest.clone(),
                Path("vllm_deadbeef".to_string()),
                Query(ServeLogsQuery { tail: None }),
            )
            .await
            .unwrap_err();
            assert_eq!(logs_err.status, StatusCode::FORBIDDEN);

            let health_err = get_deploy_serve_health(
                State(Arc::clone(&state)),
                guest,
                Path("vllm_deadbeef".to_string()),
            )
            .await
            .unwrap_err();
            assert_eq!(health_err.status, StatusCode::FORBIDDEN);
        }

        for admin_ctx in [
            Some(Extension(AuthContext::Master)),
            Some(Extension(AuthContext::LocalOpen)),
        ] {
            assert!(get_deploy_serves(State(Arc::clone(&state)), admin_ctx.clone())
                .await
                .is_ok());
            assert!(post_deploy_serve_stop(
                State(Arc::clone(&state)),
                admin_ctx,
                Path("vllm_deadbeef".to_string()),
            )
            .await
            .is_ok());
        }
    }

    #[test]
    fn validate_deploy_config_enforces_length_bounds_and_control_chars() {
        let huge_model = DeployConfig {
            model_path: "m".repeat(MAX_MODEL_PATH_LEN + 1),
            ..DeployConfig::default()
        };
        assert_eq!(
            validate_deploy_config(&huge_model).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let huge_adapter = DeployConfig {
            adapter_path: Some("a".repeat(MAX_ADAPTER_PATH_LEN + 1)),
            ..DeployConfig::default()
        };
        assert_eq!(
            validate_deploy_config(&huge_adapter).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let ctrl_host = DeployConfig {
            host: "127.0.0.1\n".to_string(),
            ..DeployConfig::default()
        };
        assert_eq!(
            validate_deploy_config(&ctrl_host).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let huge_name = DeployConfig {
            served_model_name: "n".repeat(MAX_SERVED_MODEL_NAME_LEN + 1),
            ..DeployConfig::default()
        };
        assert_eq!(
            validate_deploy_config(&huge_name).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        assert_eq!(
            validate_serve_id("../escape").unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn sanitize_error_message_redacts_secrets_and_host_paths() {
        let raw = concat!("failed to spawn /var/folders/ab/cd/T/serve.sh with sk-", "proj-abcdefghijklmnopqrstuvwxyz123456: No such file");
        let safe = sanitize_error_message(raw);
        assert!(!safe.contains("/var/folders"), "leaked path: {safe}");
        assert!(!safe.contains("sk-proj-"), "leaked secret: {safe}");
        assert!(safe.contains("[PATH]"));
        assert!(safe.contains("[REDACTED]"));
    }
}
