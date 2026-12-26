use std::convert::Infallible;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::{Stream, StreamExt};

use super::{ApiError, AppState};
use crate::brain::types::BrainDatasetFormat;
use crate::finetune;
use crate::hardware;
use crate::types::{FinetuneConfig, FinetuneExportResult, FinetuneJob, HardwareInfo};

const DEFAULT_LOG_TAIL: usize = 200;
const MAX_LOG_TAIL: usize = 2000;
const MIN_MAX_SEQ_LEN: u32 = 64;
const MAX_JOB_ID_LEN: usize = 128;
const MAX_GOVERNANCE_RECOMMENDATIONS: usize = 32;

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
        .route("/api/finetune/jobs/:id", get(get_job))
        .route("/api/finetune/jobs/:id/logs", get(get_job_logs))
        .route("/api/finetune/jobs/:id/cancel", post(cancel_job))
}

pub fn validate_finetune_config(cfg: &FinetuneConfig) -> Result<(), ApiError> {
    if cfg.base_model.contains('\0') {
        return Err(ApiError::bad_request(
            "base_model must not contain null bytes",
        ));
    }
    if cfg.base_model.trim().is_empty() {
        return Err(ApiError::bad_request("base_model must not be empty"));
    }
    if cfg
        .dataset_path
        .as_deref()
        .is_some_and(|p| p.contains('\0'))
    {
        return Err(ApiError::bad_request(
            "dataset_path must not contain null bytes",
        ));
    }
    if cfg.output_dir.as_deref().is_some_and(|p| p.contains('\0')) {
        return Err(ApiError::bad_request(
            "output_dir must not contain null bytes",
        ));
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
    if id.contains('\0') {
        return Err(ApiError::bad_request("job id must not contain null bytes"));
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
    let hw = tokio::task::spawn_blocking(move || hardware::detect_hardware(&paths))
        .await
        .map_err(|e| ApiError::internal(format!("hardware detection failed: {e}")))?;
    Ok(Json(hw))
}

async fn get_paradigms(State(state): State<Arc<AppState>>) -> Result<Json<Value>, ApiError> {
    let paths = state.paths.clone();
    let hw = tokio::task::spawn_blocking(move || hardware::detect_hardware(&paths))
        .await
        .map_err(|e| ApiError::internal(format!("hardware detection failed: {e}")))?;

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
    .map_err(|e| ApiError::internal(format!("governance recommendations failed: {e}")))?;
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
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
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
        let hw = hardware::detect_hardware(&paths);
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
    .map_err(|e| ApiError::internal(format!("hardware detection failed: {e}")))?;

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

async fn list_exports(State(state): State<Arc<AppState>>) -> Result<Json<Value>, ApiError> {
    let paths = state.paths.clone();
    let exports =
        tokio::task::spawn_blocking(move || crate::finetune::summarize_exported_datasets(&paths))
            .await
            .map_err(|e| ApiError::internal(format!("failed to list exported datasets: {e}")))?;
    Ok(Json(json!({ "exports": exports })))
}

async fn export_dataset(
    State(state): State<Arc<AppState>>,
    Json(cfg): Json<FinetuneConfig>,
) -> Result<Json<FinetuneExportResult>, ApiError> {
    validate_finetune_config(&cfg)?;
    let paths = state.paths.clone();
    let result = tokio::task::spawn_blocking(move || finetune::export_dataset(&paths, &cfg))
        .await
        .map_err(|e| ApiError::internal(format!("dataset export worker panicked: {e}")))?
        .map_err(|e| ApiError::internal(format!("dataset export failed: {e}")))?;
    Ok(Json(result))
}

async fn export_all_paradigms(
    State(state): State<Arc<AppState>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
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
            .map_err(|e| ApiError::internal(format!("export-all worker panicked: {e}")))?
            .map_err(|e| ApiError::internal(format!("export-all failed: {e}")))?;

    Ok(Json(json!({ "results": results })))
}

async fn start_job(
    State(state): State<Arc<AppState>>,
    Json(cfg): Json<FinetuneConfig>,
) -> Result<(StatusCode, Json<FinetuneJob>), ApiError> {
    validate_finetune_config(&cfg)?;
    let job = state
        .jobs
        .start_job(&state.paths, cfg)
        .await
        .map_err(|e| ApiError::internal(format!("failed to start finetune job: {e}")))?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

async fn list_jobs(State(state): State<Arc<AppState>>) -> Result<Json<Value>, ApiError> {
    let jobs = Arc::clone(&state.jobs);
    let paths = state.paths.clone();
    let list = tokio::task::spawn_blocking(move || jobs.list_jobs(&paths))
        .await
        .map_err(|e| ApiError::internal(format!("failed to list finetune jobs: {e}")))?;
    Ok(Json(json!({ "jobs": list })))
}

async fn get_job(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<FinetuneJob>, ApiError> {
    validate_job_id(&id)?;
    let jobs = Arc::clone(&state.jobs);
    let paths = state.paths.clone();
    let lookup_id = id.clone();
    let job = tokio::task::spawn_blocking(move || jobs.get_job(&paths, &lookup_id))
        .await
        .map_err(|e| ApiError::internal(format!("failed to load finetune job: {e}")))?;

    match job {
        Some(job) => Ok(Json(job)),
        None => Err(ApiError::not_found(format!("finetune job not found: {id}"))),
    }
}

async fn get_job_logs(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Query(query): Query<LogsQuery>,
) -> Result<Json<Value>, ApiError> {
    validate_job_id(&id)?;
    let tail = query.tail.unwrap_or(DEFAULT_LOG_TAIL).min(MAX_LOG_TAIL);
    let jobs = Arc::clone(&state.jobs);
    let paths = state.paths.clone();
    let lookup_id = id.clone();
    let lines = tokio::task::spawn_blocking(move || jobs.read_job_logs(&paths, &lookup_id, tail))
        .await
        .map_err(|e| ApiError::internal(format!("failed to read job logs: {e}")))?
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("invalid job id") || msg.contains("escapes") {
                ApiError::bad_request(msg)
            } else {
                ApiError::internal(msg)
            }
        })?;

    Ok(Json(json!({
        "id": id,
        "lines": lines,
    })))
}

async fn cancel_job(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    validate_job_id(&id)?;
    let cancelled = state.jobs.cancel_job(&id);
    Ok(Json(json!({
        "id": id,
        "cancelled": cancelled,
    })))
}

async fn stream_jobs(
    State(state): State<Arc<AppState>>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let rx = state.jobs.subscribe();
    let stream = BroadcastStream::new(rx).filter_map(|item| match item {
        Ok(job) => Event::default().json_data(job).ok().map(Ok),
        Err(_) => None,
    });

    Sse::new(stream).keep_alive(KeepAlive::default())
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
            let get_err = get_job(State(Arc::clone(&state)), Path(bad_id.to_string()))
                .await
                .unwrap_err();
            assert_eq!(get_err.status, StatusCode::BAD_REQUEST);

            let cancel_err = cancel_job(State(Arc::clone(&state)), Path(bad_id.to_string()))
                .await
                .unwrap_err();
            assert_eq!(cancel_err.status, StatusCode::BAD_REQUEST);

            let logs_err = get_job_logs(
                State(Arc::clone(&state)),
                Path(bad_id.to_string()),
                Query(LogsQuery { tail: Some(10) }),
            )
            .await
            .unwrap_err();
            assert_eq!(logs_err.status, StatusCode::BAD_REQUEST);
        }

        let missing_err = get_job(
            State(Arc::clone(&state)),
            Path("job-missing-1234".to_string()),
        )
        .await
        .unwrap_err();
        assert_eq!(missing_err.status, StatusCode::NOT_FOUND);

        let Json(cancel_body) = cancel_job(
            State(Arc::clone(&state)),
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
            let Json(body) =
                recommend_from_brain(State(Arc::clone(&state)), Bytes::from_static(default_body))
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
                recommend_from_brain(State(Arc::clone(&state)), Bytes::from(payload))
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
            let err = recommend_from_brain(State(Arc::clone(&state)), Bytes::from_static(bad_body))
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
}
