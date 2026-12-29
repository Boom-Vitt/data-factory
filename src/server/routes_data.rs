use axum::body::Bytes;
use axum::extract::{Extension, Query, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::{DateTime, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::brain::tokens::AuthContext;
use crate::brain::types::BrainOverview;
use crate::brand;
use crate::collect;
use crate::config::truncate_chars;
use crate::hardware;
use crate::import;
use crate::media::{self, AttachmentRecord};
use crate::postprocess;
use crate::postprocess::eval;
use crate::postprocess::modelcard::{self, CheckpointSummary};
use crate::postprocess::templates;
use crate::preprocess;
use crate::profile;
use crate::search;
use crate::types::{
    CollectStats, EvalReport, EvalSample, FinetuneMethod, FinetuneParadigm, HardwareInfo,
    HfDownloadStatus, ImportStats, JobStatus, MediaIndexStats, MessageRecord, PostprocessConfig,
    PostprocessReport, PreprocessConfig, PreprocessReport, ProfileStats, Recommendation, SearchHit,
};

use super::{ApiError, AppState};

const RECENT_SESSIONS_LIMIT: usize = 25;
const RECENT_SNIPPET_MAX_CHARS: usize = 160;
const DEFAULT_SEARCH_LIMIT: usize = 25;
const MAX_SEARCH_LIMIT: usize = 200;
const MAX_EVAL_SAMPLES: usize = 5_000;

pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/overview", get(overview))
        .route("/api/collect", post(run_collect))
        .route("/api/import", post(run_import))
        .route("/api/ocr", post(run_ocr))
        .route("/api/asr", post(run_asr))
        .route(
            "/api/media/attachments",
            get(list_media_attachments).post(capture_media_attachment),
        )
        .route("/api/search", get(run_search))
        .route("/api/search/unified", get(run_unified_search))
        .route("/api/preprocess", post(run_preprocess))
        .route("/api/preprocess/report", get(get_preprocess_report))
        .route("/api/preprocess/turn-kinds", get(get_preprocess_turn_kinds))
        .route("/api/postprocess", post(run_postprocess))
        .route("/api/postprocess/report", get(get_postprocess_report))
        .route(
            "/api/postprocess/preview-template",
            post(preview_template),
        )
        .route("/api/postprocess/eval", post(run_eval))
        .route("/api/postprocess/model-card", post(build_model_card))
        .route(
            "/api/postprocess/inspect-checkpoint",
            post(inspect_checkpoint),
        )
}

// --- Request & Response Payloads --------------------------------------------

#[derive(Debug, Serialize)]
struct AgentSummary {
    source: String,
    name: String,
    sessions: usize,
    messages: usize,
}

#[derive(Debug, Serialize)]
struct RecentSession {
    source: String,
    name: String,
    session: String,
    mtime: String,
    snippet: String,
}

#[derive(Debug, Serialize)]
struct OverviewResponse {
    store_path: String,
    using_legacy_store: bool,
    total_sessions: usize,
    total_messages: usize,
    total_pairs: usize,
    agents: Vec<AgentSummary>,
    recent: Vec<RecentSession>,
    profile: ProfileStats,
    recommendations: Vec<Recommendation>,
    hardware: HardwareInfo,
    latest_preprocess: Option<PreprocessReport>,
    latest_postprocess: Option<PostprocessReport>,
    latest_eval: Option<EvalReport>,
    active_downloads: usize,
    active_jobs: usize,
    active_serves: usize,
    brain: BrainOverview,
    flywheel_feedback_events: usize,
    flywheel_cycles: usize,
}

#[derive(Debug, Deserialize, Default)]
struct CollectRequest {
    #[serde(default)]
    home: Option<String>,
}

#[derive(Debug, Serialize)]
struct CollectResponse {
    stats: Vec<CollectStats>,
    profile: ProfileStats,
}

#[derive(Debug, Deserialize)]
struct PathRequest {
    path: String,
}

#[derive(Debug, Deserialize)]
struct FolderRequest {
    folder: String,
}

#[derive(Debug, Serialize)]
struct AttachmentsResponse {
    attachments: Vec<AttachmentRecord>,
}

#[derive(Debug, Deserialize)]
struct CaptureAttachmentRequest {
    #[serde(default)]
    source_file: String,
    #[serde(default)]
    source_session: String,
    #[serde(default)]
    max_bytes: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct SearchQuery {
    #[serde(default)]
    q: String,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Serialize)]
struct SearchResponse {
    query: String,
    hits: Vec<SearchHit>,
}

#[derive(Debug, Deserialize)]
struct UnifiedSearchQuery {
    #[serde(default)]
    q: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct PostprocessRequest {
    #[serde(default)]
    input_path: Option<String>,
    #[serde(default)]
    config: PostprocessConfig,
}

#[derive(Debug, Deserialize)]
struct PreviewMessage {
    #[serde(default)]
    role: String,
    #[serde(default)]
    content: String,
}

#[derive(Debug, Deserialize)]
struct PreviewTemplateRequest {
    #[serde(default = "default_chat_template")]
    template: String,
    #[serde(default)]
    messages: Vec<PreviewMessage>,
}

fn default_chat_template() -> String {
    "chatml".to_string()
}

#[derive(Debug, Serialize)]
struct PreviewTemplateResponse {
    template: String,
    rendered: String,
    warnings: Vec<String>,
    supported_templates: &'static [&'static str],
}

#[derive(Debug, Deserialize)]
struct EvalRequest {
    #[serde(default)]
    samples: Vec<EvalSample>,
}

#[derive(Debug, Deserialize)]
struct ModelCardRequest {
    #[serde(default)]
    model_name: String,
    #[serde(default)]
    base_model: String,
    #[serde(default)]
    paradigm: FinetuneParadigm,
    #[serde(default)]
    method: FinetuneMethod,
    #[serde(default)]
    train_rows: Option<usize>,
    #[serde(default)]
    languages: Option<Vec<String>>,
}

#[derive(Debug, Serialize)]
struct ModelCardResponse {
    markdown: String,
}

// --- Route Handlers ---------------------------------------------------------

async fn overview(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<OverviewResponse>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;
    let active_downloads = state
        .hf
        .list_tasks()
        .into_iter()
        .filter(|t| {
            matches!(
                t.status,
                HfDownloadStatus::Queued | HfDownloadStatus::Downloading
            )
        })
        .count();
    let active_serves = state
        .serves
        .list_serves()
        .into_iter()
        .filter(|s| matches!(s.status, JobStatus::Queued | JobStatus::Running))
        .count();

    let paths = state.paths.clone();
    let jobs = Arc::clone(&state.jobs);

    let payload = run_blocking(move || {
        let files = collect::list_session_files(&paths);
        let mut per_source: HashMap<String, (usize, usize)> = HashMap::new();

        for file in &files {
            let source = source_from_session_path(&paths.sessions, file);
            let msg_count = count_non_empty_lines(file);
            let entry = per_source.entry(source).or_default();
            entry.0 += 1;
            entry.1 += msg_count;
        }

        let mut agents: Vec<AgentSummary> = per_source
            .into_iter()
            .map(|(source, (sessions, messages))| AgentSummary {
                name: brand::agent_display_name(&source),
                source,
                sessions,
                messages,
            })
            .collect();
        agents.sort_by(|a, b| {
            b.messages
                .cmp(&a.messages)
                .then_with(|| b.sessions.cmp(&a.sessions))
                .then_with(|| a.source.cmp(&b.source))
        });

        let total_sessions = files.len();
        let total_messages = agents.iter().map(|a| a.messages).sum();

        let recent: Vec<RecentSession> = files
            .iter()
            .take(RECENT_SESSIONS_LIMIT)
            .map(|file| {
                let source = source_from_session_path(&paths.sessions, file);
                let session = file
                    .file_stem()
                    .and_then(std::ffi::OsStr::to_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("unknown")
                    .to_string();
                RecentSession {
                    name: brand::agent_display_name(&source),
                    source,
                    session,
                    mtime: file_mtime_rfc3339(file),
                    snippet: read_first_user_snippet(file),
                }
            })
            .collect();

        let profile_stats = profile::load_or_compute_profile(&paths).map_err(ApiError::internal)?;
        let total_pairs = profile_stats.total_pairs;
        let recommendations = profile::build_recommendations(&profile_stats);
        let hardware_info = hardware::detect_hardware_cached(&paths);
        let latest_preprocess = preprocess::load_latest_report(&paths);
        let latest_postprocess = postprocess::load_latest_report(&paths);
        let latest_eval = eval::load_latest_eval(&paths);
        let active_jobs = jobs
            .list_jobs(&paths)
            .into_iter()
            .filter(|j| matches!(j.status, JobStatus::Queued | JobStatus::Running))
            .count();
        let brain = crate::brain::brain_overview(&paths).unwrap_or_default();
        let (flywheel_feedback_events, flywheel_cycles) = crate::brain::flywheel_counts(&paths);

        Ok(OverviewResponse {
            store_path: paths.root.display().to_string(),
            using_legacy_store: paths.using_legacy_store,
            total_sessions,
            total_messages,
            total_pairs,
            agents,
            recent,
            profile: profile_stats,
            recommendations,
            hardware: hardware_info,
            latest_preprocess,
            latest_postprocess,
            latest_eval,
            active_downloads,
            active_jobs,
            active_serves,
            brain,
            flywheel_feedback_events,
            flywheel_cycles,
        })
    })
    .await?;

    Ok(Json(payload))
}

async fn run_collect(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<CollectResponse>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;
    let req: CollectRequest = parse_optional_json(&body)?;
    let home_override = validate_optional_path(req.home.as_deref(), "home")?;

    if let Some(home_dir) = &home_override {
        ensure_existing_dir(home_dir, "home")?;
    }

    let paths = state.paths.clone();
    let resp = run_blocking(move || {
        let stats =
            collect::collect_all(&paths, home_override.as_deref()).map_err(ApiError::internal)?;
        let profile = profile::compute_profile(&paths).map_err(ApiError::internal)?;
        Ok(CollectResponse { stats, profile })
    })
    .await?;

    Ok(Json(resp))
}

async fn run_import(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<PathRequest>,
) -> Result<Json<ImportStats>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;
    let file_path = validate_required_path(&req.path, "path")?;
    ensure_existing_file(&file_path, "import")?;

    let paths = state.paths.clone();
    let stats = run_blocking(move || {
        let stats = import::import_export(&paths, &file_path)
            .map_err(|err| ApiError::bad_request(err.to_string()))?;
        profile::compute_profile(&paths).map_err(ApiError::internal)?;
        Ok(stats)
    })
    .await?;

    Ok(Json(stats))
}

async fn run_ocr(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<FolderRequest>,
) -> Result<Json<MediaIndexStats>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;
    let folder = validate_required_path(&req.folder, "folder")?;
    ensure_existing_dir(&folder, "OCR")?;

    let paths = state.paths.clone();
    let stats = run_blocking(move || {
        let stats = media::add_ocr(&paths, &folder)
            .map_err(|err| ApiError::bad_request(err.to_string()))?;
        profile::compute_profile(&paths).map_err(ApiError::internal)?;
        Ok(stats)
    })
    .await?;

    Ok(Json(stats))
}

async fn run_asr(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<FolderRequest>,
) -> Result<Json<MediaIndexStats>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;
    let folder = validate_required_path(&req.folder, "folder")?;
    ensure_existing_dir(&folder, "ASR")?;

    let paths = state.paths.clone();
    let stats = run_blocking(move || {
        let stats = media::add_asr(&paths, &folder)
            .map_err(|err| ApiError::bad_request(err.to_string()))?;
        profile::compute_profile(&paths).map_err(ApiError::internal)?;
        Ok(stats)
    })
    .await?;

    Ok(Json(stats))
}

async fn list_media_attachments(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<AttachmentsResponse>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;

    let paths = state.paths.clone();
    let attachments = run_blocking(move || {
        media::list_captured_attachments(&paths).map_err(ApiError::internal)
    })
    .await?;

    Ok(Json(AttachmentsResponse { attachments }))
}

async fn capture_media_attachment(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<CaptureAttachmentRequest>,
) -> Result<Json<AttachmentRecord>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;
    let (source_file, source_session, max_bytes) = validate_capture_attachment_request(&req)?;

    let paths = state.paths.clone();
    let record = run_blocking(move || {
        media::capture_pasted_attachment(&paths, &source_file, &source_session, max_bytes)
            .map_err(|err| ApiError::bad_request(err.to_string()))
    })
    .await?;

    Ok(Json(record))
}

async fn run_search(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<SearchQuery>,
) -> Result<Json<SearchResponse>, ApiError> {
    let allowed_scopes = guest_allowed_scopes(auth.as_ref().map(|Extension(ctx)| ctx))?;
    let query = params.q.trim().to_string();
    let source = params
        .source
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let limit = clamp_search_limit(params.limit);

    let paths = state.paths.clone();
    let q_for_search = query.clone();
    let hits = run_blocking(move || {
        search::search_store_scoped(
            &paths,
            &q_for_search,
            source.as_deref(),
            allowed_scopes.as_deref(),
            limit,
        )
        .map_err(ApiError::internal)
    })
    .await?;

    Ok(Json(SearchResponse { query, hits }))
}

async fn run_unified_search(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<UnifiedSearchQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = guest_allowed_scopes(auth.as_ref().map(|Extension(ctx)| ctx))?;
    let query = validate_unified_search_query(params.q.as_deref())?;
    let limit = clamp_search_limit(params.limit);

    let paths = state.paths.clone();
    let payload = run_blocking(move || {
        search::unified_search_scoped(&paths, &query, limit, allowed_scopes.as_deref())
            .map_err(ApiError::internal)
    })
    .await?;

    Ok(Json(payload))
}

async fn run_preprocess(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<PreprocessReport>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;
    let cfg: PreprocessConfig = parse_optional_json(&body)?;
    let paths = state.paths.clone();

    let report = run_blocking(move || {
        preprocess::run_preprocess(&paths, &cfg).map_err(ApiError::internal)
    })
    .await?;

    Ok(Json(report))
}

async fn get_preprocess_report(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;
    let paths = state.paths.clone();
    let report = run_blocking(move || Ok(preprocess::load_latest_report(&paths))).await?;

    match report {
        Some(r) => Ok(Json(serde_json::to_value(r).map_err(ApiError::internal)?)),
        None => Ok(Json(json!({ "report": null }))),
    }
}

async fn get_preprocess_turn_kinds(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;

    let paths = state.paths.clone();
    let payload = run_blocking(move || {
        preprocess::analyze_store_turn_kinds(&paths).map_err(ApiError::internal)
    })
    .await?;

    Ok(Json(payload))
}

async fn run_postprocess(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<PostprocessReport>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;
    let req: PostprocessRequest = parse_optional_json(&body)?;
    let input_path = validate_optional_path(req.input_path.as_deref(), "input_path")?;

    if let Some(p) = &input_path {
        ensure_existing_file(p, "postprocess input")?;
    }

    let paths = state.paths.clone();
    let cfg = req.config;
    let report = run_blocking(move || {
        postprocess::run_postprocess(&paths, input_path.as_deref(), &cfg)
            .map_err(|err| ApiError::bad_request(err.to_string()))
    })
    .await?;

    Ok(Json(report))
}

async fn get_postprocess_report(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;
    let paths = state.paths.clone();
    let report = run_blocking(move || Ok(postprocess::load_latest_report(&paths))).await?;

    match report {
        Some(r) => Ok(Json(serde_json::to_value(r).map_err(ApiError::internal)?)),
        None => Ok(Json(json!({ "report": null }))),
    }
}

async fn preview_template(
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<PreviewTemplateRequest>,
) -> Result<Json<PreviewTemplateResponse>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;
    let pairs: Vec<(String, String)> = req
        .messages
        .into_iter()
        .map(|m| (m.role, m.content))
        .collect();
    let rendered = templates::format_chat_template(&req.template, &pairs);
    let warnings = templates::check_template_compliance(&req.template, &pairs);

    Ok(Json(PreviewTemplateResponse {
        template: req.template,
        rendered,
        warnings,
        supported_templates: templates::supported_templates(),
    }))
}

async fn run_eval(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<EvalRequest>,
) -> Result<Json<EvalReport>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;
    validate_eval_samples(&req.samples)?;

    let paths = state.paths.clone();
    let report = run_blocking(move || {
        eval::evaluate_outputs(&paths, &req.samples).map_err(ApiError::internal)
    })
    .await?;

    Ok(Json(report))
}

async fn build_model_card(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<ModelCardRequest>,
) -> Result<Json<ModelCardResponse>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;
    let (model_name, base_model) = validate_model_card_fields(&req.model_name, &req.base_model)?;

    let paths = state.paths.clone();
    let paradigm = req.paradigm;
    let method = req.method;
    let explicit_rows = req.train_rows;
    let languages = req.languages.unwrap_or_default();

    let markdown = run_blocking(move || {
        let latest_eval = eval::load_latest_eval(&paths);
        let train_rows = explicit_rows.unwrap_or_else(|| {
            preprocess::load_latest_report(&paths)
                .and_then(|r| r.split_counts.get("train").copied())
                .unwrap_or(0)
        });
        let input = modelcard::ModelCardInput {
            model_name,
            base_model,
            paradigm,
            method,
            train_rows,
            languages,
            eval: latest_eval,
        };
        let brain_meta = crate::brain::brain_overview(&paths).ok().map(|ov| {
            let rag_eval = crate::bridge::eval::load_latest_rag_eval(&paths);
            modelcard::BrainProvenanceMeta {
                brain_documents: ov.documents_count,
                brain_chunks: ov.chunks_count,
                graph_entities: ov.graph_entities,
                graph_communities: ov.graph_communities,
                dataset_format: None,
                rag_eval_mrr: rag_eval.as_ref().map(|r| r.mean_mrr),
                rag_eval_faithfulness: rag_eval.as_ref().map(|r| r.mean_faithfulness),
            }
        });
        Ok(modelcard::render_model_card_with_brain(
            &input,
            brain_meta.as_ref(),
        ))
    })
    .await?;

    Ok(Json(ModelCardResponse { markdown }))
}

async fn inspect_checkpoint(
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<PathRequest>,
) -> Result<Json<CheckpointSummary>, ApiError> {
    require_admin_or_local(auth.as_ref().map(|Extension(ctx)| ctx))?;
    let dir_path = validate_required_path(&req.path, "path")?;
    ensure_existing_dir(&dir_path, "checkpoint")?;

    let summary = run_blocking(move || {
        modelcard::inspect_checkpoint_dir(&dir_path)
            .map_err(|err| ApiError::bad_request(err.to_string()))
    })
    .await?;

    Ok(Json(summary))
}

// --- Helpers ----------------------------------------------------------------

fn require_admin_or_local(auth: Option<&AuthContext>) -> Result<(), ApiError> {
    if matches!(auth, Some(AuthContext::Guest { .. })) {
        return Err(ApiError::forbidden(
            "guest tokens are not permitted to access this endpoint",
        ));
    }
    Ok(())
}

fn guest_allowed_scopes(auth: Option<&AuthContext>) -> Result<Option<Vec<String>>, ApiError> {
    match auth {
        Some(AuthContext::Guest { scopes, .. }) => {
            if scopes.is_empty() {
                return Err(ApiError::forbidden(
                    "guest token has no authorized scopes for search",
                ));
            }
            Ok(Some(scopes.clone()))
        }
        None | Some(AuthContext::LocalOpen | AuthContext::Master) => Ok(None),
    }
}

fn validate_capture_attachment_request(
    req: &CaptureAttachmentRequest,
) -> Result<(PathBuf, String, u64), ApiError> {
    if req.source_file.contains('\0') {
        return Err(ApiError::bad_request(
            "source_file must not contain null bytes",
        ));
    }
    if req.source_file.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "source_file must not contain control characters",
        ));
    }
    let trimmed_file = req.source_file.trim();
    if trimmed_file.is_empty() {
        return Err(ApiError::bad_request("source_file must not be empty"));
    }

    if req.source_session.contains('\0') {
        return Err(ApiError::bad_request(
            "source_session must not contain null bytes",
        ));
    }
    if req.source_session.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "source_session must not contain control characters",
        ));
    }

    Ok((
        expand_tilde(trimmed_file),
        req.source_session.trim().to_string(),
        req.max_bytes.unwrap_or(0),
    ))
}

fn validate_required_path(raw: &str, field: &str) -> Result<PathBuf, ApiError> {
    if raw.contains('\0') {
        return Err(ApiError::bad_request(format!(
            "{field} must not contain null bytes"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request(format!("{field} must not be empty")));
    }
    Ok(expand_tilde(trimmed))
}

fn validate_optional_path(raw: Option<&str>, field: &str) -> Result<Option<PathBuf>, ApiError> {
    let Some(value) = raw else {
        return Ok(None);
    };
    if value.contains('\0') {
        return Err(ApiError::bad_request(format!(
            "{field} must not contain null bytes"
        )));
    }
    let trimmed = value.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(expand_tilde(trimmed)))
    }
}

fn ensure_existing_file(path: &Path, label: &str) -> Result<(), ApiError> {
    if !path.exists() {
        return Err(ApiError::not_found(format!(
            "{label} file not found: {}",
            path.display()
        )));
    }
    if !path.is_file() {
        return Err(ApiError::bad_request(format!(
            "{label} path is not a file: {}",
            path.display()
        )));
    }
    Ok(())
}

fn ensure_existing_dir(path: &Path, label: &str) -> Result<(), ApiError> {
    if !path.exists() {
        return Err(ApiError::not_found(format!(
            "{label} directory not found: {}",
            path.display()
        )));
    }
    if !path.is_dir() {
        return Err(ApiError::bad_request(format!(
            "{label} path is not a directory: {}",
            path.display()
        )));
    }
    Ok(())
}

fn clamp_search_limit(limit: Option<usize>) -> usize {
    limit
        .unwrap_or(DEFAULT_SEARCH_LIMIT)
        .clamp(1, MAX_SEARCH_LIMIT)
}

fn validate_unified_search_query(raw: Option<&str>) -> Result<String, ApiError> {
    let Some(value) = raw else {
        return Ok(String::new());
    };
    if value.contains('\0') {
        return Err(ApiError::bad_request("q must not contain null bytes"));
    }
    Ok(value.trim().to_string())
}

fn validate_eval_samples(samples: &[EvalSample]) -> Result<(), ApiError> {
    if samples.is_empty() {
        return Err(ApiError::bad_request("samples must not be empty"));
    }
    if samples.len() > MAX_EVAL_SAMPLES {
        return Err(ApiError::bad_request(format!(
            "samples exceeds maximum of {MAX_EVAL_SAMPLES} (got {})",
            samples.len()
        )));
    }
    Ok(())
}

fn validate_model_card_fields(
    model_name: &str,
    base_model: &str,
) -> Result<(String, String), ApiError> {
    if model_name.contains('\0') {
        return Err(ApiError::bad_request(
            "model_name must not contain null bytes",
        ));
    }
    if base_model.contains('\0') {
        return Err(ApiError::bad_request(
            "base_model must not contain null bytes",
        ));
    }
    let model_name = model_name.trim().to_string();
    let base_model = base_model.trim().to_string();
    if model_name.is_empty() {
        return Err(ApiError::bad_request("model_name must not be empty"));
    }
    if base_model.is_empty() {
        return Err(ApiError::bad_request("base_model must not be empty"));
    }
    Ok((model_name, base_model))
}

async fn run_blocking<T, F>(f: F) -> Result<T, ApiError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, ApiError> + Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|err| ApiError::internal(format!("background task failed: {err}")))?
}

fn parse_optional_json<T>(bytes: &[u8]) -> Result<T, ApiError>
where
    T: serde::de::DeserializeOwned + Default,
{
    if bytes.iter().all(u8::is_ascii_whitespace) {
        return Ok(T::default());
    }
    serde_json::from_slice::<Option<T>>(bytes)
        .map(Option::unwrap_or_default)
        .map_err(|err| ApiError::bad_request(format!("invalid JSON body: {err}")))
}

fn expand_tilde(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~" {
        dirs::home_dir().unwrap_or_else(|| PathBuf::from(trimmed))
    } else if let Some(rest) = trimmed.strip_prefix("~/") {
        dirs::home_dir().map_or_else(|| PathBuf::from(trimmed), |h| h.join(rest))
    } else {
        PathBuf::from(trimmed)
    }
}

fn source_from_session_path(sessions_root: &Path, file_path: &Path) -> String {
    file_path
        .strip_prefix(sessions_root)
        .ok()
        .and_then(|rel| {
            let mut comps = rel.components();
            let first = comps.next()?;
            comps.next()?;
            first.as_os_str().to_str().map(str::to_string)
        })
        .unwrap_or_else(|| "unknown".to_string())
}

fn count_non_empty_lines(path: &Path) -> usize {
    let Ok(file) = File::open(path) else {
        return 0;
    };
    let mut reader = BufReader::new(file);
    let mut buf = Vec::new();
    let mut count = 0usize;

    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                if buf.iter().any(|b| !b.is_ascii_whitespace()) {
                    count += 1;
                }
            }
        }
    }

    count
}

fn file_mtime_rfc3339(path: &Path) -> String {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .map_or_else(String::new, |mt| {
            DateTime::<Utc>::from(mt).to_rfc3339_opts(SecondsFormat::Secs, true)
        })
}

fn read_first_user_snippet(path: &Path) -> String {
    let Ok(file) = File::open(path) else {
        return "(no prompt)".to_string();
    };
    let mut reader = BufReader::new(file);
    let mut buf = Vec::new();
    let mut fallback: Option<String> = None;

    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                let line = String::from_utf8_lossy(&buf);
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(rec) = serde_json::from_str::<MessageRecord>(trimmed) else {
                    continue;
                };
                let text = rec.text.trim();
                if text.is_empty() {
                    continue;
                }
                if rec.role == "user" {
                    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
                    return truncate_chars(&collapsed, RECENT_SNIPPET_MAX_CHARS);
                }
                if fallback.is_none() {
                    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
                    fallback = Some(truncate_chars(&collapsed, RECENT_SNIPPET_MAX_CHARS));
                }
            }
        }
    }

    fallback.unwrap_or_else(|| "(no prompt)".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;

    #[test]
    fn test_validate_required_path_rejects_empty_and_whitespace() {
        for raw in ["", "   ", "\t\n"] {
            let err = validate_required_path(raw, "path").unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert!(
                err.message.contains("must not be empty"),
                "unexpected message for {raw:?}: {}",
                err.message
            );
        }
    }

    #[test]
    fn test_validate_required_path_rejects_null_bytes() {
        for raw in ["\0", "/tmp/export\0.json", "  /tmp/\0dir  ", "~/a\0b"] {
            let err = validate_required_path(raw, "folder").unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert!(
                err.message.contains("null bytes"),
                "unexpected message for {raw:?}: {}",
                err.message
            );
        }
    }

    #[test]
    fn test_validate_required_path_accepts_and_trims_valid_path() {
        let path = validate_required_path("  /tmp/panyaforge/export.jsonl  ", "path").unwrap();
        assert_eq!(path, PathBuf::from("/tmp/panyaforge/export.jsonl"));
    }

    #[test]
    fn test_validate_optional_path_handles_none_empty_null_and_valid() {
        assert_eq!(validate_optional_path(None, "input_path").unwrap(), None);
        assert_eq!(
            validate_optional_path(Some(""), "input_path").unwrap(),
            None
        );
        assert_eq!(
            validate_optional_path(Some("   \t"), "input_path").unwrap(),
            None
        );

        let err = validate_optional_path(Some("/tmp/data\0.jsonl"), "input_path").unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert!(err.message.contains("null bytes"));

        let parsed = validate_optional_path(Some(" /tmp/data.jsonl "), "input_path").unwrap();
        assert_eq!(parsed, Some(PathBuf::from("/tmp/data.jsonl")));
    }

    #[test]
    fn test_ensure_existing_file_and_dir_status_codes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = dir.path().join("does-not-exist");
        let file = dir.path().join("sample.jsonl");
        fs::write(&file, b"{}\n").expect("write test file");

        assert_eq!(
            ensure_existing_file(&missing, "import").unwrap_err().status,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            ensure_existing_file(dir.path(), "import")
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
        assert!(ensure_existing_file(&file, "import").is_ok());

        assert_eq!(
            ensure_existing_dir(&missing, "OCR").unwrap_err().status,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            ensure_existing_dir(&file, "OCR").unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        assert!(ensure_existing_dir(dir.path(), "OCR").is_ok());
    }

    #[test]
    fn test_clamp_search_limit_bounds() {
        assert_eq!(clamp_search_limit(None), DEFAULT_SEARCH_LIMIT);
        assert_eq!(clamp_search_limit(Some(0)), 1);
        assert_eq!(clamp_search_limit(Some(1)), 1);
        assert_eq!(clamp_search_limit(Some(42)), 42);
        assert_eq!(clamp_search_limit(Some(MAX_SEARCH_LIMIT)), MAX_SEARCH_LIMIT);
        assert_eq!(
            clamp_search_limit(Some(MAX_SEARCH_LIMIT + 500)),
            MAX_SEARCH_LIMIT
        );
        assert_eq!(clamp_search_limit(Some(usize::MAX)), MAX_SEARCH_LIMIT);
    }

    #[test]
    fn test_validate_eval_samples_rejects_empty() {
        let err = validate_eval_samples(&[]).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert!(err.message.contains("must not be empty"));

        let sample = EvalSample {
            prompt: "hi".to_string(),
            reference: "hello".to_string(),
            base_output: "hi".to_string(),
            tuned_output: "hello".to_string(),
        };
        assert!(validate_eval_samples(&[sample]).is_ok());
    }

    #[test]
    fn test_validate_eval_samples_enforces_max_cap() {
        let sample = EvalSample {
            prompt: "p".to_string(),
            reference: "r".to_string(),
            base_output: "b".to_string(),
            tuned_output: "t".to_string(),
        };

        let at_limit = vec![sample.clone(); MAX_EVAL_SAMPLES];
        assert!(validate_eval_samples(&at_limit).is_ok());

        let over_limit = vec![sample; MAX_EVAL_SAMPLES + 1];
        let err = validate_eval_samples(&over_limit).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert!(
            err.message.contains("exceeds maximum"),
            "unexpected message: {}",
            err.message
        );

        let omitted: EvalRequest = serde_json::from_str("{}").unwrap();
        assert_eq!(
            validate_eval_samples(&omitted.samples).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn test_validate_model_card_fields_rejects_empty_whitespace_and_null_bytes() {
        for empty in ["", "   ", "\t\n"] {
            let err = validate_model_card_fields(empty, "Qwen/Qwen2.5-7B-Instruct").unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert!(err.message.contains("model_name"));

            let err = validate_model_card_fields("panyaforge-7b", empty).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert!(err.message.contains("base_model"));
        }

        let err = validate_model_card_fields("my\0model", "Qwen/Qwen2.5-7B-Instruct").unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert!(err.message.contains("null bytes"));

        let err = validate_model_card_fields("panyaforge-7b", "Qwen/\0bad").unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert!(err.message.contains("null bytes"));

        let omitted: ModelCardRequest = serde_json::from_str("{}").unwrap();
        assert_eq!(
            validate_model_card_fields(&omitted.model_name, &omitted.base_model)
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn test_validate_model_card_fields_trims_valid_inputs() {
        let (model_name, base_model) =
            validate_model_card_fields("  panyaforge-typhoon  ", "  scb10x/typhoon2.1-gemma3-4b  ")
                .unwrap();
        assert_eq!(model_name, "panyaforge-typhoon");
        assert_eq!(base_model, "scb10x/typhoon2.1-gemma3-4b");
    }

    #[test]
    fn test_parse_optional_json_empty_null_and_invalid() {
        let empty: CollectRequest = parse_optional_json(b"   ").unwrap();
        assert!(empty.home.is_none());

        let null_val: CollectRequest = parse_optional_json(b"null").unwrap();
        assert!(null_val.home.is_none());

        let err = parse_optional_json::<CollectRequest>(b"{not valid").unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn test_validate_unified_search_query() {
        assert_eq!(validate_unified_search_query(None).unwrap(), "");
        assert_eq!(validate_unified_search_query(Some("")).unwrap(), "");
        assert_eq!(validate_unified_search_query(Some("  \t\n ")).unwrap(), "");
        assert_eq!(
            validate_unified_search_query(Some("  PanyaForge RAG  ")).unwrap(),
            "PanyaForge RAG"
        );

        for raw in ["\0", "hello\0world", "  \0  "] {
            let err = validate_unified_search_query(Some(raw)).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert!(
                err.message.contains("null bytes"),
                "unexpected message for {raw:?}: {}",
                err.message
            );
        }
    }

    #[tokio::test]
    async fn test_run_unified_search_handler() {
        let dir = tempfile::tempdir().expect("tempdir");
        let paths = crate::config::StorePaths::from_root(dir.path().to_path_buf());
        let session_file = paths.sessions.join("claude").join("unified.jsonl");
        fs::create_dir_all(session_file.parent().unwrap()).expect("create sessions dir");
        fs::write(
            &session_file,
            concat!(
                r#"{"source":"claude","session":"u1","role":"user","text":"PanyaForge unified search test"}"#,
                "\n"
            ),
        )
        .expect("write session fixture");

        let state = Arc::new(AppState::new(paths));
        let _app: Router = router().with_state(Arc::clone(&state));

        let err = run_unified_search(
            State(Arc::clone(&state)),
            None,
            Query(UnifiedSearchQuery {
                q: Some("bad\0query".to_string()),
                limit: Some(5),
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert!(err.message.contains("null bytes"));

        let Json(blank) = run_unified_search(
            State(Arc::clone(&state)),
            None,
            Query(UnifiedSearchQuery {
                q: None,
                limit: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(blank["query"], "");
        assert_eq!(blank["limit"], DEFAULT_SEARCH_LIMIT);
        assert_eq!(blank["total_hits"], 0);

        let Json(matched) = run_unified_search(
            State(Arc::clone(&state)),
            None,
            Query(UnifiedSearchQuery {
                q: Some("  PanyaForge  ".to_string()),
                limit: Some(0),
            }),
        )
        .await
        .unwrap();
        assert_eq!(matched["query"], "PanyaForge");
        assert_eq!(matched["limit"], 1);
        assert_eq!(matched["total_hits"], 1);
        assert_eq!(matched["sessions"].as_array().unwrap().len(), 1);
        assert!(matched["memories"].as_array().unwrap().is_empty());
        assert!(matched["rag_hits"].as_array().unwrap().is_empty());

        // Scoped guest token for unrelated scope must not see unscoped/other-scope sessions
        let guest_other_scope = Some(Extension(AuthContext::Guest {
            token_id: "tok_scope_1".to_string(),
            label: "scoped-guest".to_string(),
            scopes: vec!["isolated-project".to_string()],
            permission: crate::brain::tokens::TokenPermission::ReadOnly,
        }));
        let Json(scoped) = run_unified_search(
            State(Arc::clone(&state)),
            guest_other_scope,
            Query(UnifiedSearchQuery {
                q: Some("PanyaForge".to_string()),
                limit: Some(10),
            }),
        )
        .await
        .unwrap();
        assert_eq!(scoped["total_hits"], 0);
        assert!(scoped["sessions"].as_array().unwrap().is_empty());

        let Json(capped) = run_unified_search(
            State(state),
            None,
            Query(UnifiedSearchQuery {
                q: Some("PanyaForge".to_string()),
                limit: Some(usize::MAX),
            }),
        )
        .await
        .unwrap();
        let capped_limit = capped["limit"].as_u64().unwrap();
        assert!((1..=MAX_SEARCH_LIMIT as u64).contains(&capped_limit));
    }

    #[tokio::test]
    async fn test_get_preprocess_turn_kinds_handler() {
        let dir = tempfile::tempdir().expect("tempdir");
        let paths = crate::config::StorePaths::from_root(dir.path().to_path_buf());
        let state = Arc::new(AppState::new(paths.clone()));
        let _app: Router = router().with_state(Arc::clone(&state));

        let Json(empty) = get_preprocess_turn_kinds(State(Arc::clone(&state)), None)
            .await
            .unwrap();
        assert_eq!(empty["total_user_turns"].as_u64(), Some(0));
        assert!(empty["correction_ratio"].as_f64().unwrap().abs() <= f64::EPSILON);

        let session_file = paths.sessions.join("claude").join("turn_kinds.jsonl");
        fs::create_dir_all(session_file.parent().unwrap()).expect("create sessions dir");
        fs::write(
            &session_file,
            concat!(
                r#"{"source":"claude","session":"tk1","role":"user","text":"Explain how SHA-256 session splitting avoids leakage."}"#,
                "\n",
                r#"{"source":"claude","session":"tk1","role":"assistant","text":"No, wrong"}"#,
                "\n",
                r#"{"source":"claude","session":"tk1","role":"user","text":"No, that's wrong — keep the existing schema intact."}"#,
                "\n"
            ),
        )
        .expect("write session fixture");

        for auth in [
            None,
            Some(Extension(AuthContext::LocalOpen)),
            Some(Extension(AuthContext::Master)),
        ] {
            let Json(summary) = get_preprocess_turn_kinds(State(Arc::clone(&state)), auth)
                .await
                .unwrap();
            assert_eq!(summary["total_user_turns"].as_u64(), Some(2));
            assert_eq!(summary["by_kind"]["asked"].as_u64(), Some(1));
            assert_eq!(summary["by_kind"]["correction"].as_u64(), Some(1));
            let ratio = summary["correction_ratio"].as_f64().unwrap();
            assert!((ratio - 0.5).abs() < 1e-9, "unexpected ratio: {ratio}");
        }
    }

    #[tokio::test]
    async fn test_media_attachments_capture_and_list_handlers() {
        let dir = tempfile::tempdir().expect("tempdir");
        let paths = crate::config::StorePaths::from_root(dir.path().join("store"));
        let state = Arc::new(AppState::new(paths));
        let _app: Router = router().with_state(Arc::clone(&state));

        let Json(initial) = list_media_attachments(State(Arc::clone(&state)), None)
            .await
            .unwrap();
        assert!(initial.attachments.is_empty());

        let png_src = dir.path().join("capture.png");
        let png_bytes: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRroute-test";
        fs::write(&png_src, png_bytes).expect("write png fixture");

        let Json(png_rec) = capture_media_attachment(
            State(Arc::clone(&state)),
            Some(Extension(AuthContext::LocalOpen)),
            Json(CaptureAttachmentRequest {
                source_file: png_src.to_string_lossy().into_owned(),
                source_session: "sess-ui-01".to_string(),
                max_bytes: None,
            }),
        )
        .await
        .unwrap();
        assert!(png_rec.id.starts_with("att_"));
        assert_eq!(png_rec.extension, "png");
        assert_eq!(png_rec.mime_type, "image/png");
        assert_eq!(png_rec.size_bytes, png_bytes.len() as u64);
        assert_eq!(png_rec.source_session, "sess-ui-01");
        assert_eq!(fs::read(&png_rec.stored_path).unwrap(), png_bytes);

        let md_src = dir.path().join("notes.md");
        let md_bytes = b"# PanyaForge attachment route test\n";
        fs::write(&md_src, md_bytes).expect("write md fixture");

        let Json(md_rec) = capture_media_attachment(
            State(Arc::clone(&state)),
            Some(Extension(AuthContext::Master)),
            Json(CaptureAttachmentRequest {
                source_file: md_src.to_string_lossy().into_owned(),
                source_session: "sess-ui-02".to_string(),
                max_bytes: Some(4096),
            }),
        )
        .await
        .unwrap();
        assert_eq!(md_rec.extension, "md");
        assert_eq!(md_rec.mime_type, "text/markdown");
        assert_eq!(md_rec.size_bytes, md_bytes.len() as u64);

        let Json(listed) = list_media_attachments(
            State(Arc::clone(&state)),
            Some(Extension(AuthContext::Master)),
        )
        .await
        .unwrap();
        assert_eq!(listed.attachments, vec![png_rec, md_rec]);
    }

    #[tokio::test]
    async fn test_capture_media_attachment_validation_errors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let paths = crate::config::StorePaths::from_root(dir.path().join("store"));
        let state = Arc::new(AppState::new(paths));

        // Empty / whitespace source_file
        for bad_file in ["", "   "] {
            let err = capture_media_attachment(
                State(Arc::clone(&state)),
                None,
                Json(CaptureAttachmentRequest {
                    source_file: bad_file.to_string(),
                    source_session: "sess-1".to_string(),
                    max_bytes: None,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert!(err.message.contains("must not be empty"), "{}", err.message);
        }

        // NUL and control characters in source_file and source_session
        let valid_txt = dir.path().join("ok.txt");
        fs::write(&valid_txt, b"hello attachment").expect("write txt fixture");

        for (source_file, source_session, expected_substr) in [
            ("/tmp/bad\0.png", "sess-ok", "null bytes"),
            ("/tmp/bad\n.png", "sess-ok", "control characters"),
            ("/tmp/bad\x1b.png", "sess-ok", "control characters"),
            (
                valid_txt.to_str().unwrap(),
                "sess\0evil",
                "null bytes",
            ),
            (
                valid_txt.to_str().unwrap(),
                "sess\r\nevil",
                "control characters",
            ),
        ] {
            let err = capture_media_attachment(
                State(Arc::clone(&state)),
                None,
                Json(CaptureAttachmentRequest {
                    source_file: source_file.to_string(),
                    source_session: source_session.to_string(),
                    max_bytes: None,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert!(
                err.message.contains(expected_substr),
                "expected {expected_substr:?} in {:?}",
                err.message
            );
        }

        // Missing file
        let missing = dir.path().join("does-not-exist.png");
        let err = capture_media_attachment(
            State(Arc::clone(&state)),
            None,
            Json(CaptureAttachmentRequest {
                source_file: missing.to_string_lossy().into_owned(),
                source_session: "sess-missing".to_string(),
                max_bytes: None,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);

        // Disallowed extension
        let bad_ext = dir.path().join("payload.exe");
        fs::write(&bad_ext, b"MZ").expect("write bad ext fixture");
        let err = capture_media_attachment(
            State(Arc::clone(&state)),
            None,
            Json(CaptureAttachmentRequest {
                source_file: bad_ext.to_string_lossy().into_owned(),
                source_session: "sess-ext".to_string(),
                max_bytes: None,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert!(
            err.message.contains("disallowed attachment extension"),
            "{}",
            err.message
        );

        // Oversized relative to max_bytes
        let err = capture_media_attachment(
            State(Arc::clone(&state)),
            None,
            Json(CaptureAttachmentRequest {
                source_file: valid_txt.to_string_lossy().into_owned(),
                source_session: "sess-oversize".to_string(),
                max_bytes: Some(4),
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert!(err.message.contains("exceeds size limit"), "{}", err.message);

        // Symlink rejection
        #[cfg(unix)]
        {
            let sym_file = dir.path().join("link.txt");
            std::os::unix::fs::symlink(&valid_txt, &sym_file).expect("create symlink");
            let err = capture_media_attachment(
                State(Arc::clone(&state)),
                None,
                Json(CaptureAttachmentRequest {
                    source_file: sym_file.to_string_lossy().into_owned(),
                    source_session: "sess-sym".to_string(),
                    max_bytes: None,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert!(err.message.contains("symlink"), "{}", err.message);
        }

        // Nothing should have been persisted
        let Json(listed) = list_media_attachments(State(state), None).await.unwrap();
        assert!(listed.attachments.is_empty());
    }

    #[tokio::test]
    async fn test_round3_data_endpoints_reject_guest_tokens() {
        use crate::brain::tokens::TokenPermission;

        let dir = tempfile::tempdir().expect("tempdir");
        let paths = crate::config::StorePaths::from_root(dir.path().join("store"));
        let state = Arc::new(AppState::new(paths));

        let valid_txt = dir.path().join("guest_blocked.txt");
        fs::write(&valid_txt, b"should never be captured by guest").expect("write fixture");

        for permission in [TokenPermission::ReadOnly, TokenPermission::ReadWrite] {
            let guest = || {
                Some(Extension(AuthContext::Guest {
                    token_id: "tok_guest_1".to_string(),
                    label: "guest-demo".to_string(),
                    scopes: vec!["default".to_string()],
                    permission,
                }))
            };

            let turn_err = get_preprocess_turn_kinds(State(Arc::clone(&state)), guest())
                .await
                .unwrap_err();
            assert_eq!(turn_err.status, StatusCode::FORBIDDEN);

            let list_err = list_media_attachments(State(Arc::clone(&state)), guest())
                .await
                .unwrap_err();
            assert_eq!(list_err.status, StatusCode::FORBIDDEN);

            let capture_err = capture_media_attachment(
                State(Arc::clone(&state)),
                guest(),
                Json(CaptureAttachmentRequest {
                    source_file: valid_txt.to_string_lossy().into_owned(),
                    source_session: "sess-guest".to_string(),
                    max_bytes: None,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(capture_err.status, StatusCode::FORBIDDEN);

            // Guest rejection must happen before input validation / filesystem checks
            let bad_payload_err = capture_media_attachment(
                State(Arc::clone(&state)),
                guest(),
                Json(CaptureAttachmentRequest {
                    source_file: String::new(),
                    source_session: "\0".to_string(),
                    max_bytes: None,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(bad_payload_err.status, StatusCode::FORBIDDEN);

            assert_eq!(
                overview(State(Arc::clone(&state)), guest())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                run_collect(State(Arc::clone(&state)), guest(), Bytes::new())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                run_import(
                    State(Arc::clone(&state)),
                    guest(),
                    Json(PathRequest {
                        path: valid_txt.to_string_lossy().into_owned(),
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                run_ocr(
                    State(Arc::clone(&state)),
                    guest(),
                    Json(FolderRequest {
                        folder: dir.path().to_string_lossy().into_owned(),
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                run_asr(
                    State(Arc::clone(&state)),
                    guest(),
                    Json(FolderRequest {
                        folder: dir.path().to_string_lossy().into_owned(),
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                run_preprocess(State(Arc::clone(&state)), guest(), Bytes::new())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                get_preprocess_report(State(Arc::clone(&state)), guest())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                run_postprocess(State(Arc::clone(&state)), guest(), Bytes::new())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                get_postprocess_report(State(Arc::clone(&state)), guest())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                preview_template(
                    guest(),
                    Json(PreviewTemplateRequest {
                        template: "chatml".to_string(),
                        messages: vec![],
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                run_eval(
                    State(Arc::clone(&state)),
                    guest(),
                    Json(EvalRequest { samples: vec![] }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                build_model_card(
                    State(Arc::clone(&state)),
                    guest(),
                    Json(ModelCardRequest {
                        model_name: "demo".to_string(),
                        base_model: "base".to_string(),
                        paradigm: FinetuneParadigm::SftChatml,
                        method: FinetuneMethod::Qlora,
                        train_rows: None,
                        languages: None,
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                inspect_checkpoint(
                    guest(),
                    Json(PathRequest {
                        path: dir.path().to_string_lossy().into_owned(),
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
        }

        let Json(listed) = list_media_attachments(State(state), None).await.unwrap();
        assert!(listed.attachments.is_empty());
    }

    #[tokio::test]
    async fn test_overview_includes_zero_flywheel_telemetry_on_empty_store() {
        let dir = tempfile::tempdir().expect("tempdir");
        let paths = crate::config::StorePaths::from_root(dir.path().to_path_buf());
        let state = Arc::new(AppState::new(paths));

        let Json(resp) = overview(State(state), None).await.unwrap();
        assert_eq!(resp.flywheel_feedback_events, 0);
        assert_eq!(resp.flywheel_cycles, 0);

        let value = serde_json::to_value(&resp).expect("serialize overview response");
        assert_eq!(value["flywheel_feedback_events"].as_u64(), Some(0));
        assert_eq!(value["flywheel_cycles"].as_u64(), Some(0));
    }
}
