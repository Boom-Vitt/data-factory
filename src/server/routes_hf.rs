use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;

use axum::extract::{Extension, Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::{Stream, StreamExt as _};

use super::{ApiError, AppState};
use crate::brain::tokens::AuthContext;
use crate::brand;
use crate::corpus::license_gate::{check_hf_repo_license_safety, LicenseDecision};
use crate::hardware;
use crate::hf;
use crate::types::{HfDownloadRequest, HfDownloadTask, HfModelSummary};

const DEFAULT_SEARCH_LIMIT: usize = 15;
const MIN_SEARCH_LIMIT: usize = 1;
const MAX_SEARCH_LIMIT: usize = 50;
const MAX_SEARCH_QUERY_CHARS: usize = 200;
const MAX_SEARCH_FILTER_CHARS: usize = 100;
const MAX_REPO_ID_BYTES: usize = 512;
const MAX_REVISION_BYTES: usize = 512;
const MAX_INCLUDE_PATTERNS: usize = 64;
const MAX_INCLUDE_PATTERN_CHARS: usize = 256;
const MAX_DEST_SUBDIR_LEN: usize = 512;
const MAX_HF_TOKEN_LEN: usize = 512;
const MAX_TASK_ID_LEN: usize = 128;
const MAX_LOCAL_MODEL_NAME_LEN: usize = 512;
const MAX_LICENSE_REPO_ID_CHARS: usize = 200;
const MAX_LICENSE_NAME_CHARS: usize = 200;
const MAX_LICENSE_CARD_TAGS: usize = 64;
const MAX_LICENSE_CARD_TAG_CHARS: usize = 128;
const MAX_ERROR_MESSAGE_CHARS: usize = 512;

#[derive(Debug, Deserialize)]
struct SearchQuery {
    q: Option<String>,
    limit: Option<usize>,
    filter: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FilesQuery {
    repo_id: String,
    revision: Option<String>,
}

#[derive(Debug, Deserialize)]
struct HfLicenseCheckRequest {
    repo_id: String,
    card_license: Option<String>,
    #[serde(default)]
    card_tags: Vec<String>,
    #[serde(default)]
    allow_share_alike: bool,
    #[serde(default)]
    allow_non_commercial: bool,
}

pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/hf/catalog", get(catalog))
        .route("/api/hf/embeddings-catalog", get(embeddings_catalog))
        .route("/api/hf/search", get(search_models))
        .route("/api/hf/files", get(repo_files))
        .route("/api/hf/license-check", post(license_check))
        .route("/api/hf/download", post(start_download))
        .route("/api/hf/downloads", get(list_downloads))
        .route("/api/hf/downloads/stream", get(downloads_stream))
        .route("/api/hf/downloads/{id}", get(get_download_task))
        .route("/api/hf/downloads/{id}/cancel", post(cancel_download))
        .route("/api/hf/local", get(local_models))
        .route("/api/hf/local/{name}", delete(delete_local))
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

/// Extract the optional `X-HF-Token` request header without ever logging it.
fn extract_token_header(headers: &HeaderMap) -> Option<String> {
    headers
        .get("x-hf-token")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= MAX_HF_TOKEN_LEN && !s.chars().any(char::is_control))
        .map(ToOwned::to_owned)
}

fn clamp_search_limit(limit: Option<usize>) -> usize {
    limit
        .unwrap_or(DEFAULT_SEARCH_LIMIT)
        .clamp(MIN_SEARCH_LIMIT, MAX_SEARCH_LIMIT)
}

fn validate_search_query(raw: Option<&str>) -> Result<&str, ApiError> {
    let query = raw.unwrap_or("");
    if query.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "search query must not contain null bytes or control characters",
        ));
    }
    if query.chars().count() > MAX_SEARCH_QUERY_CHARS {
        return Err(ApiError::bad_request(format!(
            "search query exceeds maximum length of {MAX_SEARCH_QUERY_CHARS} characters"
        )));
    }
    Ok(query.trim())
}

fn validate_search_filter(raw: Option<&str>) -> Result<Option<&str>, ApiError> {
    let Some(filter) = raw else {
        return Ok(None);
    };
    if filter.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "search filter must not contain null bytes or control characters",
        ));
    }
    if filter.chars().count() > MAX_SEARCH_FILTER_CHARS {
        return Err(ApiError::bad_request(format!(
            "search filter exceeds maximum length of {MAX_SEARCH_FILTER_CHARS} characters"
        )));
    }
    let trimmed = filter.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed))
    }
}

fn validate_repo_and_revision(
    raw_repo_id: &str,
    raw_revision: Option<&str>,
) -> Result<(String, String), ApiError> {
    if raw_repo_id.len() > MAX_REPO_ID_BYTES {
        return Err(ApiError::bad_request(format!(
            "repo_id exceeds maximum length of {MAX_REPO_ID_BYTES} bytes"
        )));
    }
    if raw_repo_id.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "repo_id must not contain null bytes or control characters",
        ));
    }
    let repo_id = raw_repo_id.trim().to_string();
    if let Err(err) = hf::validate_repo_id(&repo_id) {
        return Err(ApiError::bad_request(err.to_string()));
    }

    if raw_revision.is_some_and(|r| r.len() > MAX_REVISION_BYTES) {
        return Err(ApiError::bad_request(format!(
            "revision exceeds maximum length of {MAX_REVISION_BYTES} bytes"
        )));
    }
    if raw_revision.is_some_and(|r| r.chars().any(char::is_control)) {
        return Err(ApiError::bad_request(
            "revision must not contain null bytes or control characters",
        ));
    }
    let revision = raw_revision
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("main")
        .to_string();
    if let Err(err) = hf::validate_revision(&revision) {
        return Err(ApiError::bad_request(err.to_string()));
    }

    Ok((repo_id, revision))
}

fn validate_download_request(req: &mut HfDownloadRequest) -> Result<(), ApiError> {
    let (repo_id, revision) = validate_repo_and_revision(&req.repo_id, Some(&req.revision))?;
    if req.include_patterns.len() > MAX_INCLUDE_PATTERNS {
        return Err(ApiError::bad_request(format!(
            "include_patterns exceeds maximum count of {MAX_INCLUDE_PATTERNS}"
        )));
    }
    for pattern in &req.include_patterns {
        if pattern.chars().any(char::is_control) {
            return Err(ApiError::bad_request(
                "include_patterns must not contain null bytes or control characters",
            ));
        }
        if pattern.chars().count() > MAX_INCLUDE_PATTERN_CHARS {
            return Err(ApiError::bad_request(format!(
                "include_patterns entry exceeds maximum length of {MAX_INCLUDE_PATTERN_CHARS} characters"
            )));
        }
    }
    if let Some(subdir) = req.dest_subdir.as_deref() {
        if subdir.len() > MAX_DEST_SUBDIR_LEN {
            return Err(ApiError::bad_request(format!(
                "dest_subdir exceeds maximum length of {MAX_DEST_SUBDIR_LEN} bytes"
            )));
        }
        if subdir.chars().any(char::is_control) {
            return Err(ApiError::bad_request(
                "dest_subdir must not contain null bytes or control characters",
            ));
        }
    }
    if let Some(token) = req.token.as_deref() {
        if token.len() > MAX_HF_TOKEN_LEN {
            return Err(ApiError::bad_request(format!(
                "token exceeds maximum length of {MAX_HF_TOKEN_LEN} bytes"
            )));
        }
        if token.chars().any(char::is_control) {
            return Err(ApiError::bad_request(
                "token must not contain null bytes or control characters",
            ));
        }
    }
    req.repo_id = repo_id;
    req.revision = revision;
    Ok(())
}

fn validate_task_id(id: &str) -> Result<&str, ApiError> {
    if id.len() > MAX_TASK_ID_LEN {
        return Err(ApiError::bad_request(format!(
            "download task id exceeds maximum length of {MAX_TASK_ID_LEN} bytes"
        )));
    }
    if id.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "download task id must not contain null bytes or control characters",
        ));
    }
    let trimmed = id.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request("download task id must not be empty"));
    }
    Ok(trimmed)
}

fn validate_local_model_name(name: &str) -> Result<&str, ApiError> {
    if name.len() > MAX_LOCAL_MODEL_NAME_LEN {
        return Err(ApiError::bad_request(format!(
            "model name exceeds maximum length of {MAX_LOCAL_MODEL_NAME_LEN} bytes"
        )));
    }
    if name.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "model name must not contain null bytes or control characters",
        ));
    }
    if name.trim().is_empty()
        || name == "."
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
    {
        return Err(ApiError::bad_request(format!("invalid model name: {name:?}")));
    }
    Ok(name)
}

fn validate_license_check_request(
    req: &HfLicenseCheckRequest,
) -> Result<(&str, Option<&str>), ApiError> {
    if req.repo_id.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "repo_id must not contain NUL or control characters",
        ));
    }
    if req.repo_id.chars().count() > MAX_LICENSE_REPO_ID_CHARS {
        return Err(ApiError::bad_request(format!(
            "repo_id exceeds maximum length of {MAX_LICENSE_REPO_ID_CHARS} characters"
        )));
    }
    let repo_id = req.repo_id.trim();
    if repo_id.is_empty() {
        return Err(ApiError::bad_request("repo_id must not be empty"));
    }

    let card_license = match req.card_license.as_deref() {
        Some(raw) => {
            if raw.chars().any(char::is_control) {
                return Err(ApiError::bad_request(
                    "card_license must not contain NUL or control characters",
                ));
            }
            if raw.chars().count() > MAX_LICENSE_NAME_CHARS {
                return Err(ApiError::bad_request(format!(
                    "card_license exceeds maximum length of {MAX_LICENSE_NAME_CHARS} characters"
                )));
            }
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        }
        None => None,
    };

    if req.card_tags.len() > MAX_LICENSE_CARD_TAGS {
        return Err(ApiError::bad_request(format!(
            "card_tags exceeds maximum count of {MAX_LICENSE_CARD_TAGS}"
        )));
    }
    for tag in &req.card_tags {
        if tag.chars().any(char::is_control) {
            return Err(ApiError::bad_request(
                "card_tags entries must not contain NUL or control characters",
            ));
        }
        if tag.chars().count() > MAX_LICENSE_CARD_TAG_CHARS {
            return Err(ApiError::bad_request(format!(
                "card_tags entry exceeds maximum length of {MAX_LICENSE_CARD_TAG_CHARS} characters"
            )));
        }
    }

    Ok((repo_id, card_license))
}

async fn catalog(State(state): State<Arc<AppState>>) -> Result<Json<Value>, ApiError> {
    let paths = state.paths.clone();
    let locals = tokio::task::spawn_blocking(move || hf::local::list_local_models(&paths))
        .await
        .map_err(|_| ApiError::internal("failed to scan local models"))?;

    // Preserve list_local_models priority (panyaforge > legacy_mlx > hf_cache).
    let mut local_by_repo: HashMap<String, String> = HashMap::with_capacity(locals.len());
    for local in locals {
        local_by_repo
            .entry(local.repo_id.to_ascii_lowercase())
            .or_insert(local.path);
    }

    let curated = brand::curated_hf_models();
    let mut models = Vec::with_capacity(curated.len());
    for model in curated {
        let local_path = local_by_repo.get(&model.id.to_ascii_lowercase()).cloned();
        let mut value = serde_json::to_value(&model)
            .map_err(|_| ApiError::internal("failed to serialize catalog entry"))?;
        if let Some(obj) = value.as_object_mut() {
            obj.insert("downloaded".to_string(), Value::Bool(local_path.is_some()));
            obj.insert(
                "local_path".to_string(),
                local_path.map(Value::String).unwrap_or(Value::Null),
            );
        }
        models.push(value);
    }

    Ok(Json(json!({ "models": models })))
}

fn beyond_paper_role_for_embedding_model(model: &HfModelSummary) -> &'static str {
    let is_reranker = model.pipeline_tag.as_deref() == Some("text-ranking")
        || model.recommended_for.iter().any(|r| r == "reranker")
        || model.tags.iter().any(|t| t == "reranker");
    if is_reranker {
        "maxsim_reranker"
    } else {
        "raptor_embedder"
    }
}

async fn embeddings_catalog(State(state): State<Arc<AppState>>) -> Result<Json<Value>, ApiError> {
    let paths = state.paths.clone();
    let hw = tokio::task::spawn_blocking(move || hardware::detect_hardware_cached(&paths))
        .await
        .map_err(|_| ApiError::internal("hardware detection failed"))?;

    let curated = brand::curated_embedding_models();
    let mut models = Vec::with_capacity(curated.len());
    for model in curated {
        let role = beyond_paper_role_for_embedding_model(&model);
        let mut value = serde_json::to_value(&model)
            .map_err(|_| ApiError::internal("failed to serialize embedding catalog entry"))?;
        if let Some(obj) = value.as_object_mut() {
            obj.insert(
                "beyond_paper_role".to_string(),
                Value::String(role.to_string()),
            );
        }
        models.push(value);
    }

    Ok(Json(json!({
        "models": models,
        "hardware_recommendation": hardware::recommend_rag_embedding_tier(&hw),
    })))
}

async fn search_models(
    State(state): State<Arc<AppState>>,
    Query(params): Query<SearchQuery>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let query = validate_search_query(params.q.as_deref())?;
    let filter = validate_search_filter(params.filter.as_deref())?;
    let limit = clamp_search_limit(params.limit);
    let token = extract_token_header(&headers);

    let models = state
        .hf
        .client()
        .search_models(query, limit, filter, token.as_deref())
        .await
        .map_err(|err| internal_error("failed to search HuggingFace models", format!("{err:#}")))?;

    Ok(Json(json!({ "models": models })))
}

async fn repo_files(
    State(state): State<Arc<AppState>>,
    Query(params): Query<FilesQuery>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let (repo_id, revision) =
        validate_repo_and_revision(&params.repo_id, params.revision.as_deref())?;

    let token = extract_token_header(&headers);
    let files = state
        .hf
        .client()
        .list_repo_files(&repo_id, &revision, token.as_deref())
        .await
        .map_err(|err| {
            let msg = format!("{err:#}");
            if msg.contains("was not found") {
                ApiError::not_found(sanitize_error_message(&msg))
            } else {
                internal_error("failed to list HuggingFace repo files", msg)
            }
        })?;

    let total_bytes: u64 = files
        .iter()
        .map(|entry| entry.size)
        .fold(0u64, u64::saturating_add);

    Ok(Json(json!({
        "repo_id": repo_id,
        "revision": revision,
        "files": files,
        "total_bytes": total_bytes,
    })))
}

async fn start_download(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    headers: HeaderMap,
    Json(mut req): Json<HfDownloadRequest>,
) -> Result<(StatusCode, Json<HfDownloadTask>), ApiError> {
    require_admin_auth(auth.as_ref())?;
    validate_download_request(&mut req)?;

    let has_body_token = req
        .token
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty());
    if !has_body_token {
        req.token = extract_token_header(&headers);
    }

    let task = state
        .hf
        .start_download(&state.paths, req)
        .map_err(|err| ApiError::bad_request(sanitize_error_message(&err.to_string())))?;

    Ok((StatusCode::ACCEPTED, Json(task)))
}

async fn list_downloads(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    Ok(Json(json!({ "tasks": state.hf.list_tasks() })))
}

async fn get_download_task(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
) -> Result<Json<HfDownloadTask>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let task_id = validate_task_id(&id)?;
    let task = state
        .hf
        .get_task(task_id)
        .ok_or_else(|| ApiError::not_found(format!("download task '{task_id}' not found")))?;
    Ok(Json(task))
}

async fn cancel_download(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let task_id = validate_task_id(&id)?;
    let cancelled = state.hf.cancel_task(task_id);
    Ok(Json(json!({ "id": task_id, "cancelled": cancelled })))
}

async fn downloads_stream(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let rx = state.hf.subscribe();
    let stream = BroadcastStream::new(rx).filter_map(|item| match item {
        Ok(task) => serde_json::to_string(&task)
            .ok()
            .map(|data| Ok(Event::default().data(data))),
        Err(_) => None,
    });

    Ok(Sse::new(stream).keep_alive(KeepAlive::default()))
}

async fn local_models(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let paths = state.paths.clone();
    let models = tokio::task::spawn_blocking(move || hf::local::list_local_models(&paths))
        .await
        .map_err(|_| ApiError::internal("failed to scan local models"))?;

    Ok(Json(json!({ "models": models })))
}

async fn delete_local(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Path(name): Path<String>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let target_name = validate_local_model_name(&name)?.to_string();
    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || hf::local::delete_local_model(&paths, &target_name))
        .await
        .map_err(|_| ApiError::internal("delete task failed"))?;

    res.map_err(|err| {
        let msg = format!("{err:#}");
        if msg.contains("model not found") {
            ApiError::not_found(sanitize_error_message(&msg))
        } else if msg.contains("invalid model name")
            || msg.contains("refusing to delete")
            || msg.contains("not a model directory")
        {
            ApiError::bad_request(sanitize_error_message(&msg))
        } else {
            internal_error("failed to delete local model", msg)
        }
    })?;

    Ok(Json(json!({ "deleted": name })))
}

async fn license_check(
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<HfLicenseCheckRequest>,
) -> Result<Json<LicenseDecision>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let (repo_id, card_license) = validate_license_check_request(&req)?;
    let decision = check_hf_repo_license_safety(
        repo_id,
        card_license,
        &req.card_tags,
        req.allow_share_alike,
        req.allow_non_commercial,
    );
    Ok(Json(decision))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::StorePaths;
    use crate::corpus::license_gate::LicenseTier;
    use axum::http::header::{HeaderName, HeaderValue};

    #[test]
    fn extract_token_header_handles_present_blank_and_invalid_values() {
        let empty = HeaderMap::new();
        assert_eq!(extract_token_header(&empty), None);

        let mut trimmed = HeaderMap::new();
        trimmed.insert(
            HeaderName::from_static("x-hf-token"),
            HeaderValue::from_static("  hf_test_token_123  "),
        );
        assert_eq!(
            extract_token_header(&trimmed).as_deref(),
            Some("hf_test_token_123")
        );

        let mut upper = HeaderMap::new();
        upper.insert(
            "X-HF-Token".parse::<HeaderName>().unwrap(),
            HeaderValue::from_static("hf_case_insensitive"),
        );
        assert_eq!(
            extract_token_header(&upper).as_deref(),
            Some("hf_case_insensitive")
        );

        let mut blank = HeaderMap::new();
        blank.insert(
            HeaderName::from_static("x-hf-token"),
            HeaderValue::from_static("   \t  "),
        );
        assert_eq!(extract_token_header(&blank), None);

        let mut non_utf8 = HeaderMap::new();
        non_utf8.insert(
            HeaderName::from_static("x-hf-token"),
            HeaderValue::from_bytes(b"\xff\xfe").unwrap(),
        );
        assert_eq!(extract_token_header(&non_utf8), None);
    }

    #[test]
    fn clamp_search_limit_enforces_bounds_and_default() {
        assert_eq!(clamp_search_limit(None), DEFAULT_SEARCH_LIMIT);
        assert_eq!(clamp_search_limit(Some(0)), MIN_SEARCH_LIMIT);
        assert_eq!(clamp_search_limit(Some(1)), 1);
        assert_eq!(clamp_search_limit(Some(25)), 25);
        assert_eq!(clamp_search_limit(Some(50)), MAX_SEARCH_LIMIT);
        assert_eq!(clamp_search_limit(Some(51)), MAX_SEARCH_LIMIT);
        assert_eq!(clamp_search_limit(Some(usize::MAX)), MAX_SEARCH_LIMIT);
    }

    #[test]
    fn validate_search_query_accepts_valid_and_rejects_oversized_or_null() {
        assert_eq!(validate_search_query(None).unwrap(), "");
        assert_eq!(validate_search_query(Some("")).unwrap(), "");
        assert_eq!(
            validate_search_query(Some("  typhoon ภาษาไทย  ")).unwrap(),
            "typhoon ภาษาไทย"
        );

        let max_ascii = "a".repeat(MAX_SEARCH_QUERY_CHARS);
        assert_eq!(
            validate_search_query(Some(&max_ascii)).unwrap(),
            max_ascii.as_str()
        );

        let max_thai = "ก".repeat(MAX_SEARCH_QUERY_CHARS);
        assert_eq!(
            validate_search_query(Some(&max_thai)).unwrap(),
            max_thai.as_str()
        );

        let over_ascii = "a".repeat(MAX_SEARCH_QUERY_CHARS + 1);
        assert_eq!(
            validate_search_query(Some(&over_ascii)).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let over_thai = "ก".repeat(MAX_SEARCH_QUERY_CHARS + 1);
        assert_eq!(
            validate_search_query(Some(&over_thai)).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        assert_eq!(
            validate_search_query(Some("qwen\0evil"))
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn validate_search_filter_handles_valid_blank_and_invalid_values() {
        assert_eq!(validate_search_filter(None).unwrap(), None);
        assert_eq!(validate_search_filter(Some("   ")).unwrap(), None);
        assert_eq!(validate_search_filter(Some(" gguf ")).unwrap(), Some("gguf"));

        assert_eq!(
            validate_search_filter(Some("gguf\0bad"))
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );

        let over_filter = "f".repeat(MAX_SEARCH_FILTER_CHARS + 1);
        assert_eq!(
            validate_search_filter(Some(&over_filter))
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn validate_repo_and_revision_accepts_valid_and_rejects_invalid() {
        let (repo, rev) =
            validate_repo_and_revision("  Qwen/Qwen2.5-7B-Instruct  ", None).unwrap();
        assert_eq!(repo, "Qwen/Qwen2.5-7B-Instruct");
        assert_eq!(rev, "main");

        let (repo, rev) =
            validate_repo_and_revision("scb10x/typhoon2.1-gemma3-4b", Some("   ")).unwrap();
        assert_eq!(repo, "scb10x/typhoon2.1-gemma3-4b");
        assert_eq!(rev, "main");

        let (repo, rev) =
            validate_repo_and_revision("scb10x/typhoon2.1-gemma3-4b", Some(" refs/pr/42 "))
                .unwrap();
        assert_eq!(repo, "scb10x/typhoon2.1-gemma3-4b");
        assert_eq!(rev, "refs/pr/42");

        for bad_repo in ["", "   ", "org/mod\0el", "../etc/passwd", "a/b/c", "org/bad name"] {
            assert_eq!(
                validate_repo_and_revision(bad_repo, Some("main"))
                    .unwrap_err()
                    .status,
                StatusCode::BAD_REQUEST,
                "expected repo_id {bad_repo:?} to be rejected"
            );
        }

        for bad_rev in ["main\0", "../main", "refs/../main", "main branch", "main?x=1"] {
            assert_eq!(
                validate_repo_and_revision("Qwen/Qwen2.5-7B-Instruct", Some(bad_rev))
                    .unwrap_err()
                    .status,
                StatusCode::BAD_REQUEST,
                "expected revision {bad_rev:?} to be rejected"
            );
        }
    }

    #[test]
    fn validate_download_request_rejects_null_bytes_and_normalizes_fields() {
        let mut ok_req = HfDownloadRequest {
            repo_id: " Qwen/Qwen2.5-7B-Instruct ".to_string(),
            revision: "   ".to_string(),
            include_patterns: vec!["*.gguf".to_string()],
            token: Some("hf_ok".to_string()),
            dest_subdir: Some("qwen-local".to_string()),
        };
        validate_download_request(&mut ok_req).unwrap();
        assert_eq!(ok_req.repo_id, "Qwen/Qwen2.5-7B-Instruct");
        assert_eq!(ok_req.revision, "main");

        let mut bad_pattern = ok_req.clone();
        bad_pattern.include_patterns = vec!["*.gguf\0".to_string()];
        assert_eq!(
            validate_download_request(&mut bad_pattern)
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );

        let mut bad_subdir = ok_req.clone();
        bad_subdir.dest_subdir = Some("dir\0name".to_string());
        assert_eq!(
            validate_download_request(&mut bad_subdir)
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );

        let mut bad_token = ok_req.clone();
        bad_token.token = Some("hf_bad\0tok".to_string());
        assert_eq!(
            validate_download_request(&mut bad_token)
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );

        let mut bad_repo = ok_req;
        bad_repo.repo_id = "../escape".to_string();
        assert_eq!(
            validate_download_request(&mut bad_repo).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn validate_task_id_and_local_model_name_reject_invalid_inputs() {
        assert_eq!(validate_task_id("dl-1234abcd").unwrap(), "dl-1234abcd");
        for bad_id in ["", "   ", "dl-\0bad"] {
            assert_eq!(
                validate_task_id(bad_id).unwrap_err().status,
                StatusCode::BAD_REQUEST,
                "expected task id {bad_id:?} to be rejected"
            );
        }

        assert_eq!(
            validate_local_model_name("Qwen--Qwen2.5-7B-Instruct").unwrap(),
            "Qwen--Qwen2.5-7B-Instruct"
        );
        for bad_name in [
            "",
            "   ",
            ".",
            "..",
            "../victim",
            "sub/model",
            "sub\\model",
            "bad..name",
            "model\0name",
        ] {
            assert_eq!(
                validate_local_model_name(bad_name).unwrap_err().status,
                StatusCode::BAD_REQUEST,
                "expected local model name {bad_name:?} to be rejected"
            );
        }
    }

    #[tokio::test]
    async fn get_download_task_returns_400_on_invalid_id_and_404_on_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(StorePaths::from_root(
            tmp.path().to_path_buf(),
        )));

        let bad_null = get_download_task(State(Arc::clone(&state)), None, Path("dl-\0x".to_string()))
            .await
            .unwrap_err();
        assert_eq!(bad_null.status, StatusCode::BAD_REQUEST);

        let bad_empty = get_download_task(State(Arc::clone(&state)), None, Path("   ".to_string()))
            .await
            .unwrap_err();
        assert_eq!(bad_empty.status, StatusCode::BAD_REQUEST);

        let missing = get_download_task(State(state), None, Path("dl-nonexistent".to_string()))
            .await
            .unwrap_err();
        assert_eq!(missing.status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn get_embeddings_catalog_returns_all_four_models_and_hardware_recommendation() {
        let tmp = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(StorePaths::from_root(
            tmp.path().to_path_buf(),
        )));
        let app = router().with_state(state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let resp = reqwest::Client::new()
            .get(format!("http://{addr}/api/hf/embeddings-catalog"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        let body: Value = resp.json().await.unwrap();
        server.abort();

        let models = body
            .get("models")
            .and_then(Value::as_array)
            .expect("models array should be present");
        assert_eq!(models.len(), 4);

        let ids: Vec<&str> = models
            .iter()
            .filter_map(|m| m.get("id").and_then(Value::as_str))
            .collect();
        assert_eq!(
            ids,
            [
                "BAAI/bge-m3",
                "intfloat/multilingual-e5-large",
                "BAAI/bge-reranker-v2-m3",
                "nomic-ai/nomic-embed-text-v1.5",
            ]
        );
        assert!(models.iter().any(|m| {
            m.get("pipeline_tag").and_then(Value::as_str) == Some("text-ranking")
        }));
        assert!(models.iter().any(|m| {
            m.get("pipeline_tag").and_then(Value::as_str) == Some("feature-extraction")
        }));

        let hw_rec = body
            .get("hardware_recommendation")
            .and_then(Value::as_object)
            .expect("hardware_recommendation object should be present");
        assert!(
            hw_rec
                .get("tier")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty()),
            "hardware_recommendation.tier must be a non-empty string"
        );
        assert!(
            hw_rec
                .get("primary_model")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty()),
            "hardware_recommendation.primary_model must be a non-empty string"
        );
        assert_eq!(
            hw_rec.get("fallback_model").and_then(Value::as_str),
            Some("local_hash")
        );
        assert!(
            hw_rec
                .get("recommended_dim")
                .and_then(Value::as_u64)
                .is_some_and(|d| d > 0),
            "hardware_recommendation.recommended_dim must be positive"
        );
        assert!(
            hw_rec
                .get("notes_en")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
        );
        assert!(
            hw_rec
                .get("notes_th")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
        );
    }

    #[tokio::test]
    async fn get_embeddings_catalog_annotates_beyond_paper_role() {
        let (_tmp, addr, server) = spawn_hf_test_server().await;
        let resp = reqwest::Client::new()
            .get(format!("http://{addr}/api/hf/embeddings-catalog"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        let body: Value = resp.json().await.unwrap();
        server.abort();

        let models = body
            .get("models")
            .and_then(Value::as_array)
            .expect("models array should be present");
        assert_eq!(models.len(), 4);

        let roles: Vec<(&str, &str)> = models
            .iter()
            .map(|m| {
                (
                    m.get("id").and_then(Value::as_str).expect("model id"),
                    m.get("beyond_paper_role")
                        .and_then(Value::as_str)
                        .expect("beyond_paper_role string"),
                )
            })
            .collect();
        assert_eq!(
            roles,
            [
                ("BAAI/bge-m3", "raptor_embedder"),
                ("intfloat/multilingual-e5-large", "raptor_embedder"),
                ("BAAI/bge-reranker-v2-m3", "maxsim_reranker"),
                ("nomic-ai/nomic-embed-text-v1.5", "raptor_embedder"),
            ]
        );

        for model in brand::curated_embedding_models() {
            let expected = if model.pipeline_tag.as_deref() == Some("text-ranking") {
                "maxsim_reranker"
            } else {
                "raptor_embedder"
            };
            assert_eq!(beyond_paper_role_for_embedding_model(&model), expected);
        }
    }

    async fn spawn_hf_test_server() -> (
        tempfile::TempDir,
        std::net::SocketAddr,
        tokio::task::JoinHandle<()>,
    ) {
        let tmp = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(StorePaths::from_root(
            tmp.path().to_path_buf(),
        )));
        let app = router().with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (tmp, addr, server)
    }

    #[tokio::test]
    async fn post_hf_license_check_allows_clean_mit_and_apache_repos() {
        let (_tmp, addr, server) = spawn_hf_test_server().await;
        let client = reqwest::Client::new();
        let url = format!("http://{addr}/api/hf/license-check");

        let mit_resp = client
            .post(&url)
            .json(&json!({
                "repo_id": "pythainlp/thai-clean-mit",
                "card_license": "mit",
                "card_tags": ["license:mit", "language:th"],
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(mit_resp.status(), reqwest::StatusCode::OK);
        let mit_dec: LicenseDecision = mit_resp.json().await.unwrap();
        assert_eq!(mit_dec.dataset_name, "pythainlp/thai-clean-mit");
        assert_eq!(mit_dec.normalized_license, "mit");
        assert_eq!(mit_dec.tier, LicenseTier::FreeCommercial);
        assert!(mit_dec.allowed_for_training);
        assert!(mit_dec.allowed_for_rag);
        assert!(!mit_dec.distillation_taint_risk);

        let apache_resp = client
            .post(&url)
            .json(&json!({
                "repo_id": "scb10x/thai-open-corpus",
                "card_tags": ["license:apache-2.0", "task_categories:text-generation"],
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(apache_resp.status(), reqwest::StatusCode::OK);
        let apache_dec: LicenseDecision = apache_resp.json().await.unwrap();
        assert_eq!(apache_dec.dataset_name, "scb10x/thai-open-corpus");
        assert_eq!(apache_dec.normalized_license, "apache-2.0");
        assert_eq!(apache_dec.tier, LicenseTier::FreeCommercial);
        assert!(apache_dec.allowed_for_training);
        assert!(apache_dec.allowed_for_rag);
        assert!(!apache_dec.distillation_taint_risk);

        server.abort();
    }

    #[tokio::test]
    async fn post_hf_license_check_blocks_sharegpt_and_gpt4_distillation_taint() {
        let (_tmp, addr, server) = spawn_hf_test_server().await;
        let client = reqwest::Client::new();
        let url = format!("http://{addr}/api/hf/license-check");

        let sharegpt_resp = client
            .post(&url)
            .json(&json!({
                "repo_id": "anon/ShareGPT_Vicuna_unfiltered",
                "card_license": "apache-2.0",
                "card_tags": ["license:apache-2.0"],
                "allow_share_alike": true,
                "allow_non_commercial": true,
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(sharegpt_resp.status(), reqwest::StatusCode::OK);
        let sharegpt_dec: LicenseDecision = sharegpt_resp.json().await.unwrap();
        assert_eq!(sharegpt_dec.tier, LicenseTier::Quarantined);
        assert!(sharegpt_dec.distillation_taint_risk);
        assert!(!sharegpt_dec.allowed_for_training);
        assert!(!sharegpt_dec.allowed_for_rag);

        let gpt4_resp = client
            .post(&url)
            .json(&json!({
                "repo_id": "org/thai-instructions",
                "card_license": "mit",
                "card_tags": ["license:mit", "gpt-4"],
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(gpt4_resp.status(), reqwest::StatusCode::OK);
        let gpt4_dec: LicenseDecision = gpt4_resp.json().await.unwrap();
        assert_eq!(gpt4_dec.tier, LicenseTier::Quarantined);
        assert!(gpt4_dec.distillation_taint_risk);
        assert!(!gpt4_dec.allowed_for_training);
        assert!(!gpt4_dec.allowed_for_rag);

        server.abort();
    }

    #[tokio::test]
    async fn post_hf_license_check_rejects_nul_control_and_oversized_inputs() {
        let (_tmp, addr, server) = spawn_hf_test_server().await;
        let client = reqwest::Client::new();
        let url = format!("http://{addr}/api/hf/license-check");

        let oversized_repo = "a".repeat(MAX_LICENSE_REPO_ID_CHARS + 1);
        let oversized_license = "l".repeat(MAX_LICENSE_NAME_CHARS + 1);
        let oversized_tag = "t".repeat(MAX_LICENSE_CARD_TAG_CHARS + 1);
        let too_many_tags = vec!["language:th".to_string(); MAX_LICENSE_CARD_TAGS + 1];

        let bad_payloads = [
            json!({ "repo_id": "   " }),
            json!({ "repo_id": "org/bad\0repo", "card_license": "mit" }),
            json!({ "repo_id": "org/bad\nrepo", "card_license": "mit" }),
            json!({ "repo_id": oversized_repo, "card_license": "mit" }),
            json!({ "repo_id": "org/clean", "card_license": "mit\0" }),
            json!({ "repo_id": "org/clean", "card_license": "mit\r" }),
            json!({ "repo_id": "org/clean", "card_license": oversized_license }),
            json!({ "repo_id": "org/clean", "card_tags": ["license:mit\0"] }),
            json!({ "repo_id": "org/clean", "card_tags": ["license:mit\n"] }),
            json!({ "repo_id": "org/clean", "card_tags": [oversized_tag] }),
            json!({ "repo_id": "org/clean", "card_tags": too_many_tags }),
        ];

        for payload in &bad_payloads {
            let resp = client.post(&url).json(payload).send().await.unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::BAD_REQUEST,
                "expected 400 Bad Request for payload: {payload}"
            );
        }

        // Exact upper bounds should succeed with 200 OK.
        let max_repo = "r".repeat(MAX_LICENSE_REPO_ID_CHARS);
        let max_license = "l".repeat(MAX_LICENSE_NAME_CHARS);
        let max_tags = vec!["t".repeat(MAX_LICENSE_CARD_TAG_CHARS); MAX_LICENSE_CARD_TAGS];
        let boundary_resp = client
            .post(&url)
            .json(&json!({
                "repo_id": max_repo,
                "card_license": max_license,
                "card_tags": max_tags,
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(boundary_resp.status(), reqwest::StatusCode::OK);

        server.abort();
    }

    #[tokio::test]
    async fn admin_endpoints_reject_guest_tokens_and_allow_master_or_local() {
        use crate::brain::tokens::TokenPermission;

        let tmp = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(StorePaths::from_root(
            tmp.path().to_path_buf(),
        )));

        for perm in [TokenPermission::ReadOnly, TokenPermission::ReadWrite] {
            let guest = Some(Extension(AuthContext::Guest {
                token_id: "tok-guest".to_string(),
                label: "guest".to_string(),
                scopes: vec!["public".to_string()],
                permission: perm,
            }));

            let dl_err = start_download(
                State(Arc::clone(&state)),
                guest.clone(),
                HeaderMap::new(),
                Json(HfDownloadRequest {
                    repo_id: "Qwen/Qwen2.5-7B-Instruct".to_string(),
                    revision: "main".to_string(),
                    include_patterns: vec![],
                    token: None,
                    dest_subdir: None,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(dl_err.status, StatusCode::FORBIDDEN);

            let cancel_err = cancel_download(
                State(Arc::clone(&state)),
                guest.clone(),
                Path("dl-123".to_string()),
            )
            .await
            .unwrap_err();
            assert_eq!(cancel_err.status, StatusCode::FORBIDDEN);

            let local_err = local_models(State(Arc::clone(&state)), guest.clone())
                .await
                .unwrap_err();
            assert_eq!(local_err.status, StatusCode::FORBIDDEN);

            let del_err = delete_local(
                State(Arc::clone(&state)),
                guest.clone(),
                Path("Qwen--Qwen2.5-7B-Instruct".to_string()),
            )
            .await
            .unwrap_err();
            assert_eq!(del_err.status, StatusCode::FORBIDDEN);

            let lic_err = license_check(
                guest.clone(),
                Json(HfLicenseCheckRequest {
                    repo_id: "org/clean".to_string(),
                    card_license: Some("mit".to_string()),
                    card_tags: vec![],
                    allow_share_alike: false,
                    allow_non_commercial: false,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(lic_err.status, StatusCode::FORBIDDEN);

            let list_err = list_downloads(State(Arc::clone(&state)), guest.clone())
                .await
                .unwrap_err();
            assert_eq!(list_err.status, StatusCode::FORBIDDEN);

            let get_err = get_download_task(
                State(Arc::clone(&state)),
                guest,
                Path("dl-123".to_string()),
            )
            .await
            .unwrap_err();
            assert_eq!(get_err.status, StatusCode::FORBIDDEN);
        }

        for admin_ctx in [
            Some(Extension(AuthContext::Master)),
            Some(Extension(AuthContext::LocalOpen)),
        ] {
            assert!(local_models(State(Arc::clone(&state)), admin_ctx.clone())
                .await
                .is_ok());
            assert!(license_check(
                admin_ctx,
                Json(HfLicenseCheckRequest {
                    repo_id: "org/clean".to_string(),
                    card_license: Some("mit".to_string()),
                    card_tags: vec![],
                    allow_share_alike: false,
                    allow_non_commercial: false,
                }),
            )
            .await
            .is_ok());
        }
    }

    #[test]
    fn validate_download_and_identifiers_enforce_dos_bounds_and_control_chars() {
        let mut too_many_patterns = HfDownloadRequest {
            repo_id: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            revision: "main".to_string(),
            include_patterns: vec!["*.gguf".to_string(); MAX_INCLUDE_PATTERNS + 1],
            token: None,
            dest_subdir: None,
        };
        assert_eq!(
            validate_download_request(&mut too_many_patterns)
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );

        let mut huge_pattern = HfDownloadRequest {
            repo_id: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            revision: "main".to_string(),
            include_patterns: vec!["p".repeat(MAX_INCLUDE_PATTERN_CHARS + 1)],
            token: None,
            dest_subdir: None,
        };
        assert_eq!(
            validate_download_request(&mut huge_pattern)
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );

        let mut huge_subdir = HfDownloadRequest {
            repo_id: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            revision: "main".to_string(),
            include_patterns: vec![],
            token: None,
            dest_subdir: Some("d".repeat(MAX_DEST_SUBDIR_LEN + 1)),
        };
        assert_eq!(
            validate_download_request(&mut huge_subdir)
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );

        let mut ctrl_subdir = HfDownloadRequest {
            repo_id: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            revision: "main".to_string(),
            include_patterns: vec![],
            token: None,
            dest_subdir: Some("dir\nname".to_string()),
        };
        assert_eq!(
            validate_download_request(&mut ctrl_subdir)
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );

        let huge_task = "t".repeat(MAX_TASK_ID_LEN + 1);
        assert_eq!(
            validate_task_id(&huge_task).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let huge_model = "m".repeat(MAX_LOCAL_MODEL_NAME_LEN + 1);
        assert_eq!(
            validate_local_model_name(&huge_model).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn sanitize_error_message_redacts_secrets_and_host_paths() {
        let raw = concat!("failed to read '/Users/alice/.panyaforge/models/foo.bin' with hf", "_abcdefghijklmnopqrstuvwxyz1234 and C:\\Users\\alice\\secret.key: Permission denied");
        let safe = sanitize_error_message(raw);
        assert!(!safe.contains("/Users/alice"), "leaked unix path: {safe}");
        assert!(!safe.contains("C:\\Users\\alice"), "leaked win path: {safe}");
        assert!(!safe.contains("hf_abcdef"), "leaked secret: {safe}");
        assert!(safe.contains("[PATH]"));
        assert!(safe.contains("[REDACTED]"));
        assert!(safe.contains("Permission denied"));
    }
}
