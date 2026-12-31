pub mod routes_brain;
pub mod routes_corpus;
pub mod routes_data;
pub mod routes_deploy;
pub mod routes_hf;
pub mod routes_train;

use anyhow::{bail, Context, Result};
use axum::extract::{DefaultBodyLimit, Extension, Form, Query, Request, State};
use axum::http::{header, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Redirect, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::json;
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use tokio::net::TcpListener;

use crate::brain::tokens::{AuthContext, TokenPermission};
use crate::brand;
use crate::config::StorePaths;
use crate::deploy::runner::ServeManager;
use crate::hf::download::DownloadManager;
use crate::trainer::JobManager;
use crate::updater::UpdateManager;

pub type HtmlRenderer = Arc<dyn Fn(&StorePaths) -> String + Send + Sync>;

#[derive(Clone)]
pub struct AppState {
    pub paths: StorePaths,
    pub hf: Arc<DownloadManager>,
    pub jobs: Arc<JobManager>,
    pub serves: Arc<ServeManager>,
    pub updater: Arc<UpdateManager>,
}

impl AppState {
    pub fn new(paths: StorePaths) -> Self {
        Self::with_hf(paths, DownloadManager::new())
    }

    pub fn with_hf(paths: StorePaths, hf: DownloadManager) -> Self {
        Self {
            paths,
            hf: Arc::new(hf),
            jobs: Arc::new(JobManager::new()),
            serves: Arc::new(ServeManager::new()),
            updater: Arc::new(UpdateManager::new()),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_updater(paths: StorePaths, updater: UpdateManager) -> Self {
        Self {
            paths,
            hf: Arc::new(DownloadManager::new()),
            jobs: Arc::new(JobManager::new()),
            serves: Arc::new(ServeManager::new()),
            updater: Arc::new(updater),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: StatusCode,
    pub message: String,
}

impl ApiError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: message.into(),
        }
    }

    pub fn forbidden(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            message: message.into(),
        }
    }

    pub fn internal(message: impl std::fmt::Display) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.to_string(),
        }
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.status, self.message)
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(err: anyhow::Error) -> Self {
        Self::internal(format!("{err:#}"))
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let safe_message = crate::redact::redact(&self.message);
        (self.status, Json(json!({ "error": safe_message }))).into_response()
    }
}

/// Strictly validates that an HTTP `Host` header (or `:authority`) targets loopback
/// (`127.0.0.1`, `localhost`, or `[::1]`) with an optional valid `:port` and no userinfo/path.
pub fn is_allowed_localhost_host(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    for prefix in ["127.0.0.1", "localhost", "[::1]"] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            if rest.is_empty() {
                return true;
            }
            if let Some(port_str) = rest.strip_prefix(':') {
                return !port_str.is_empty()
                    && port_str.bytes().all(|b| b.is_ascii_digit())
                    && matches!(port_str.parse::<u16>(), Ok(p) if p > 0);
            }
            return false;
        }
    }
    false
}

/// Core validation logic for [`localhost_host_guard`].
fn check_host_guard(
    headers: &header::HeaderMap,
    authority: Option<&str>,
    allow_remote_host: bool,
) -> std::result::Result<(), ApiError> {
    let mut hosts = headers.get_all(header::HOST).iter();
    let first_host = hosts.next();
    if hosts.next().is_some() {
        return Err(ApiError::forbidden(
            "Forbidden request: duplicate Host headers",
        ));
    }

    if !allow_remote_host {
        if let Some(host_val) = first_host {
            let allowed = host_val
                .to_str()
                .map(is_allowed_localhost_host)
                .unwrap_or(false);
            if !allowed {
                return Err(ApiError::forbidden(
                    "Forbidden Host header; only localhost hosts are permitted",
                ));
            }
        }
        if let Some(auth) = authority {
            if !is_allowed_localhost_host(auth) {
                return Err(ApiError::forbidden(
                    "Forbidden request authority; only localhost hosts are permitted",
                ));
            }
        }
    }
    Ok(())
}

/// DNS rebinding & Host header smuggling guard.
///
/// Always rejects duplicate `Host` headers. Unless both `PANYAFORGE_ALLOW_REMOTE_BIND=1`
/// and a master bearer token are configured, rejects any non-loopback `Host` header or
/// HTTP/2 `:authority` across all HTTP methods (including `GET` and `/mcp`).
pub async fn localhost_host_guard(req: Request, next: Next) -> Response {
    let allow_remote_host = is_remote_bind_allowed_env()
        && crate::brain::tokens::master_token_from_env().is_some();
    if let Err(err) = check_host_guard(
        req.headers(),
        req.uri().authority().map(|a| a.as_str()),
        allow_remote_host,
    ) {
        return err.into_response();
    }
    next.run(req).await
}

/// Strictly validates that an HTTP `Origin` header targets loopback (`127.0.0.1`,
/// `localhost`, or `[::1]`) with a clean host boundary (`:` + valid port or end of string).
pub fn is_allowed_localhost_origin(origin: &str) -> bool {
    let trimmed = origin.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    for prefix in ["http://127.0.0.1", "http://localhost", "http://[::1]"] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            if rest.is_empty() {
                return true;
            }
            if let Some(port_str) = rest.strip_prefix(':') {
                return !port_str.is_empty()
                    && port_str.bytes().all(|b| b.is_ascii_digit())
                    && matches!(port_str.parse::<u16>(), Ok(p) if p > 0);
            }
            return false;
        }
    }
    false
}

/// CSRF/Origin guard: blocks cross-origin browser mutations (`POST`, `PUT`, `PATCH`, `DELETE`)
/// whenever an `Origin` header is present and does not match a local loopback origin.
/// Rejects duplicate `Origin` headers. Delegates `/mcp` to `mcp_http::check_origin`, which
/// enforces strict loopback (`http`/`https`) + duplicate-Origin validation on every `/mcp` method.
pub async fn localhost_origin_guard(req: Request, next: Next) -> Response {
    let path = req.uri().path();
    if path == "/mcp" || path == "/mcp/info" {
        return next.run(req).await;
    }
    let is_mutating = matches!(
        *req.method(),
        Method::POST | Method::PUT | Method::PATCH | Method::DELETE
    );
    if is_mutating {
        let mut origins = req.headers().get_all(header::ORIGIN).iter();
        if let Some(origin_val) = origins.next() {
            if origins.next().is_some() {
                return ApiError::forbidden("Forbidden request: duplicate Origin headers")
                    .into_response();
            }
            let allowed = origin_val
                .to_str()
                .map(is_allowed_localhost_origin)
                .unwrap_or(false);
            if !allowed {
                return ApiError::forbidden(
                    "Forbidden cross-origin request; only localhost origins are permitted",
                )
                .into_response();
            }
        }
    }
    next.run(req).await
}

const READ_ONLY_POST_PATHS: &[&str] = &[
    "/api/rag/query",
    "/api/rag/pack",
    "/api/rag/budget-pack",
    "/api/rag/agentic",
    "/api/rag/rerank",
    "/api/rag/raptor/query",
    "/api/rag/verify-answer",
    "/api/rag/prospective",
    "/api/graph/query",
    "/api/graph/time-travel",
    "/api/graph/explain-why",
    "/api/graph/hippo/query",
    "/api/graph/hippo/conductance",
    "/api/graph/hippo/predict-links",
    "/api/graph/hippo/wave2",
    "/api/code/impact/blast-radius",
    "/api/code/impact/hotspots",
    "/api/code/impact/recommend-tests",
    "/api/code/impact/trace",
    "/api/brain/recall",
    "/api/brain/start",
    "/api/brain/verify-quote",
    "/api/brain/sync-bundle/export",
    "/api/brain/workspace/temp-memory",
    "/api/brain/workspace/tasks",
    "/ui/recall",
    "/ui/workspace/check-drift",
    "/api/search/unified",
    "/v1/chat/completions",
    "/v1/embeddings",
    "/api/corpus/license-check",
    "/api/corpus/license-audit",
];

const GUEST_ADMIN_PATH_PREFIXES: &[&str] = &[
    "/api/brain/tokens",
    "/api/brain/exclude",
    "/api/brain/drafts",
    "/api/brain/skills/video",
    "/api/brain/skills/drafts",
    "/api/brain/watch",
    "/api/brain/consolidate",
    "/api/brain/heal",
    "/api/brain/backup",
    "/api/brain/ingest",
    "/api/brain/ingest-noseknows",
    "/api/brain/export-noseknows",
    "/api/graph/patch",
    "/api/graph/build",
    "/api/graph/hippo/build",
    "/api/graph/hippo/plasticity/train",
    "/api/graph/hippo/plasticity/reset",
    "/api/rag/index",
    "/api/rag/raptor/build",
    "/api/code/impact/build",
    "/api/deploy",
    "/api/finetune",
    "/api/hf/download",
    "/api/hf/downloads",
    "/api/hf/local",
    "/api/hf/delete",
    "/api/hf/cancel",
    "/api/hf/license-check",
    "/api/bridge/export",
    "/api/bridge/export-dataset",
    "/api/bridge/export-all",
    "/api/bridge/export-mcp-sft",
    "/api/bridge/eval",
    "/api/bridge/compare",
    "/api/bridge/compare-modes",
    "/api/bridge/flywheel/run",
    "/api/system/update",
    "/api/overview",
    "/api/collect",
    "/api/import",
    "/api/ocr",
    "/api/asr",
    "/api/media/attachments",
    "/api/preprocess",
    "/api/postprocess",
    "/api/brain/api-settings",
    "/api/brain/learn",
    "/api/corpus/plan",
    "/api/corpus/import-ocr",
    "/api/mcp/clients",
    "/api/mcp/install",
];

fn normalize_route_path(path: &str) -> String {
    let mut collapsed = String::with_capacity(path.len());
    let mut prev_slash = false;
    for ch in path.chars() {
        if ch == '/' {
            if !prev_slash {
                collapsed.push('/');
                prev_slash = true;
            }
        } else {
            collapsed.push(ch);
            prev_slash = false;
        }
    }
    let trimmed = collapsed.trim_end_matches('/');
    if trimmed.is_empty() && collapsed.starts_with('/') {
        "/".to_string()
    } else {
        trimmed.to_string()
    }
}

fn matches_path_prefix(normalized_path: &str, prefix: &str) -> bool {
    normalized_path == prefix
        || normalized_path
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with('/'))
}

fn is_guest_admin_path(path: &str) -> bool {
    let normalized = normalize_route_path(path).to_ascii_lowercase();
    GUEST_ADMIN_PATH_PREFIXES
        .iter()
        .any(|prefix| matches_path_prefix(&normalized, prefix))
}

fn is_read_only_post_endpoint(path: &str) -> bool {
    let normalized = normalize_route_path(path);
    READ_ONLY_POST_PATHS.contains(&normalized.as_str())
}

fn check_route_authorization(
    auth: &AuthContext,
    method: &Method,
    path: &str,
) -> std::result::Result<(), ApiError> {
    if let AuthContext::Guest { permission, .. } = auth {
        let normalized = normalize_route_path(path);
        if is_guest_admin_path(&normalized)
            || (*method == Method::POST && normalized.eq_ignore_ascii_case("/api/bridge/benchmark"))
        {
            return Err(ApiError::forbidden(
                "Forbidden: guest tokens cannot access admin token, exclude, draft, watch, graph patch, consolidation, RAPTOR build, code impact build, flywheel run, or benchmark run endpoints",
            ));
        }

        let is_mutating = matches!(
            *method,
            Method::POST | Method::PUT | Method::PATCH | Method::DELETE
        );
        if *permission == TokenPermission::ReadOnly
            && is_mutating
            && !(*method == Method::POST && is_read_only_post_endpoint(&normalized))
        {
            return Err(ApiError::forbidden(
                "Forbidden: read-only guest token cannot perform write or administrative operations",
            ));
        }
    }
    Ok(())
}

fn validate_authorization_header(raw: &str) -> std::result::Result<&str, &'static str> {
    if raw.chars().any(|ch| ch.is_control() && ch != '\t') {
        return Err("invalid Authorization header: control characters are not allowed");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("invalid Authorization header: empty value");
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() < 6 || !bytes[..6].eq_ignore_ascii_case(b"bearer") {
        return Err("invalid Authorization header: expected Bearer scheme");
    }
    let rest = &trimmed[6..];
    if rest.is_empty() {
        return Err("invalid Authorization header: empty Bearer token");
    }
    if !rest.starts_with([' ', '\t']) {
        return Err("invalid Authorization header: expected Bearer scheme");
    }
    let token = rest.trim();
    if token.is_empty() {
        return Err("invalid Authorization header: empty Bearer token");
    }
    if token
        .chars()
        .any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return Err("invalid Authorization header: Bearer token contains invalid characters");
    }
    Ok(trimmed)
}

fn validate_authorization_header_value(
    val: &header::HeaderValue,
) -> std::result::Result<&str, &'static str> {
    if val
        .as_bytes()
        .iter()
        .any(|&b| b.is_ascii_control() && b != b'\t')
    {
        return Err("invalid Authorization header: control characters are not allowed");
    }
    let raw = val
        .to_str()
        .map_err(|_| "invalid Authorization header encoding")?;
    validate_authorization_header(raw)
}

fn unauthorized_response(message: impl std::fmt::Display) -> Response {
    let safe_message = crate::redact::redact(&message.to_string());
    (
        StatusCode::UNAUTHORIZED,
        [(
            header::WWW_AUTHENTICATE,
            header::HeaderValue::from_static("Bearer"),
        )],
        Json(json!({ "error": safe_message })),
    )
        .into_response()
}

/// Scoped Bearer authentication & guest authorization middleware for HTTP API routes.
///
/// Exempts `GET /`, `GET /api/health`, `OPTIONS *`, and `/mcp` (which enforces its own
/// Bearer authentication and JSON-RPC 2.0 error formatting inside `mcp_http`).
pub async fn bearer_auth_middleware(
    State(state): State<Arc<AppState>>,
    mut req: Request,
    next: Next,
) -> Response {
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    if method == Method::OPTIONS
        || path == "/mcp"
        || (method == Method::GET && (path == "/" || path == "/api/health"))
    {
        return next.run(req).await;
    }

    let (has_auth_header, auth_result) = {
        let mut auth_headers = req.headers().get_all(header::AUTHORIZATION).iter();
        match (auth_headers.next(), auth_headers.next()) {
            (None, _) => (
                false,
                crate::brain::tokens::authenticate_request(&state.paths, None, false),
            ),
            (Some(_), Some(_)) => {
                return unauthorized_response("multiple Authorization headers are not allowed");
            }
            (Some(val), None) => {
                let validated = match validate_authorization_header_value(val) {
                    Ok(validated) => validated,
                    Err(msg) => return unauthorized_response(msg),
                };
                (
                    true,
                    crate::brain::tokens::authenticate_request(
                        &state.paths,
                        Some(validated),
                        false,
                    ),
                )
            }
        }
    };

    let auth = match auth_result {
        Ok(auth) => auth,
        Err(err) => return unauthorized_response(format!("{err:#}")),
    };

    if has_auth_header && matches!(auth, AuthContext::LocalOpen) {
        return unauthorized_response("invalid Authorization header");
    }

    if let Err(err) = check_route_authorization(&auth, &method, &path) {
        return err.into_response();
    }

    req.extensions_mut().insert(auth);
    next.run(req).await
}

/// Attaches defensive security response headers to every HTTP response.
pub async fn security_headers_middleware(req: Request, next: Next) -> Response {
    let mut response = next.run(req).await;
    let headers = response.headers_mut();
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        header::HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::X_FRAME_OPTIONS,
        header::HeaderValue::from_static("DENY"),
    );
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        header::HeaderValue::from_static(
            "default-src 'self'; script-src 'none'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'",
        ),
    );
    headers.insert(
        header::REFERRER_POLICY,
        header::HeaderValue::from_static("no-referrer"),
    );
    response
}

fn build_health_payload(paths: &StorePaths, has_master_token: bool) -> serde_json::Value {
    let mut payload = json!({
        "ok": true,
        "app": brand::APP_NAME,
        "app_th": brand::APP_NAME_TH,
        "version": brand::VERSION,
    });
    // Omit local filesystem path when master-token auth is enabled (remote/protected mode).
    if !has_master_token {
        payload["store"] = json!(paths.root.display().to_string());
    }
    payload
}

async fn health_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(build_health_payload(
        &state.paths,
        crate::brain::tokens::master_token_from_env().is_some(),
    ))
}

/// Reports live server capabilities, dynamically reflecting the registered MCP catalog
/// and governance feature flags.
async fn capabilities_handler() -> Json<serde_json::Value> {
    let tools_count = crate::mcp::tools_list().as_array().map_or(0, Vec::len);
    let resources_count = crate::mcp_resources::resources_list()
        .get("resources")
        .and_then(serde_json::Value::as_array)
        .map_or(0, Vec::len);
    let prompts_count = crate::mcp_prompts::prompts_list()
        .get("prompts")
        .and_then(serde_json::Value::as_array)
        .map_or(0, Vec::len);

    let governance = json!({
        "scoped_guest_tokens": true,
        "brain_start": true,
        "brain_learn_review": true,
        "folder_exclude": true,
        "corpus_license_gate": true,
        "incremental_graph_patch": true,
        "live_vault_watcher": true,
        "multi_agent_blackboard": true,
        "bitemporal_belief_revision": true,
        "sleep_consolidation": true,
        "procedural_skill_mining": true,
        "maxsim_reranker": true,
        "agentic_multihop_planner": true,
        "raptor_summary_tree": true,
        "code_blast_radius": true,
        "causal_decision_lineage": true,
        "self_improving_flywheel": true,
        "beyond_paper_benchmark": true,
        "studio_beyond_paper_workbench": true,
        "sync_bundle_and_budget_optimizer": true,
        "repo_hotspots_and_test_recommender": true,
        "claim_level_citation_verifier": true,
        "workflow_miner_and_gap_detector": true,
        "hippo_dual_graph": true,
        "hippo_typed_conductance": true,
        "hippo_pattern_separation": true,
        "hippo_pattern_completion": true,
        "hippo_multiresolution_supernodes": true,
        "hippo_synaptic_plasticity": true,
        "hippo_wave2_sufficiency": true,
        "prospective_prefetch": true,
        "benchmark_8arch_hipporag_v2_v3": true,
        "proxy_hippo_and_prospective": true,
        "studio_hippo_v5_workbench": true,
    });

    Json(json!({
        "app": brand::APP_NAME,
        "app_th": brand::APP_NAME_TH,
        "version": brand::VERSION,
        "second_brain": true,
        "hybrid_rag": true,
        "graphrag": true,
        "mcp": {
            "stdio": "panyaforge mcp",
            "streamable_http": "/mcp",
            "discovery": "/mcp/info",
            "tools_count": tools_count,
            "resources_count": resources_count,
            "prompts_count": prompts_count,
            "clients_catalog": "/api/mcp/clients",
        },
        "openai_proxy": {
            "chat_completions": "/v1/chat/completions",
            "embeddings": "/v1/embeddings",
            "models": "/v1/models",
        },
        "data_factory": {
            "finetune_paradigms": crate::types::FinetuneParadigm::all().len(),
            "deploy_engines": crate::types::DeployEngine::all().len(),
        },
        "governance": governance,
    }))
}

#[derive(Debug, Deserialize, Default)]
struct VersionQuery {
    #[serde(default)]
    refresh: Option<bool>,
}

fn require_admin_auth(auth: Option<&Extension<AuthContext>>) -> std::result::Result<(), ApiError> {
    match auth {
        None | Some(Extension(AuthContext::LocalOpen | AuthContext::Master)) => Ok(()),
        Some(Extension(AuthContext::Guest { .. })) => Err(ApiError::forbidden(
            "Forbidden: this endpoint requires local or master admin authorization",
        )),
    }
}

async fn system_version_handler(
    State(state): State<Arc<AppState>>,
    Query(query): Query<VersionQuery>,
) -> Json<crate::updater::VersionInfo> {
    let info = state
        .updater
        .check_version(query.refresh.unwrap_or(false))
        .await;
    Json(info)
}

async fn system_update_handler(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
) -> std::result::Result<Json<crate::updater::UpdateResult>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let res = state
        .updater
        .perform_self_update()
        .await
        .map_err(ApiError::from)?;
    Ok(Json(res))
}

#[derive(Debug, Default, Deserialize)]
struct SsrIndexQuery {
    lang: Option<String>,
    mode: Option<String>,
    tab: Option<String>,
    scope: Option<String>,
    q: Option<String>,
    drift: Option<String>,
    notice: Option<String>,
}

impl SsrIndexQuery {
    fn is_empty(&self) -> bool {
        self.lang.is_none()
            && self.mode.is_none()
            && self.tab.is_none()
            && self.scope.is_none()
            && self.q.is_none()
            && self.drift.is_none()
            && self.notice.is_none()
    }
}

fn ssr_redirect_url(form: &HashMap<String, String>, extra: &[(&str, &str)]) -> String {
    let mut pairs: Vec<(String, String)> = Vec::new();
    for key in ["lang", "mode", "tab", "scope"] {
        if let Some(val) = form.get(key).map(|s| s.trim()).filter(|s| !s.is_empty()) {
            pairs.push((key.to_string(), val.to_string()));
        }
    }
    for (k, v) in extra {
        if !v.trim().is_empty() {
            let safe = crate::redact::redact(v.trim());
            let truncated = crate::config::truncate_chars(&safe, 200);
            pairs.push(((*k).to_string(), truncated));
        }
    }
    if pairs.is_empty() {
        return "/".to_string();
    }
    let encoded: String = pairs
        .into_iter()
        .map(|(k, v)| format!("{}={}", url_encode_query_component(&k), url_encode_query_component(&v)))
        .collect::<Vec<_>>()
        .join("&");
    format!("/?{encoded}")
}

fn url_encode_query_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.as_bytes() {
        match *byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*byte as char);
            }
            b' ' => out.push('+'),
            b => {
                use std::fmt::Write as _;
                let _ = write!(out, "%{b:02X}");
            }
        }
    }
    out
}

fn form_opt(form: &HashMap<String, String>, key: &str) -> Option<String> {
    form.get(key)
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn form_bool(form: &HashMap<String, String>, key: &str) -> bool {
    form.get(key).is_some_and(|v| {
        let s = v.trim();
        s.eq_ignore_ascii_case("true") || s == "1" || s.eq_ignore_ascii_case("on")
    })
}

async fn ui_remember_handler(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Form(form): Form<HashMap<String, String>>,
) -> std::result::Result<Redirect, ApiError> {
    let auth_ctx = auth.map(|Extension(a)| a).unwrap_or(AuthContext::LocalOpen);
    if !auth_ctx.can_write() {
        return Err(ApiError::forbidden("Forbidden: read-only token cannot save memories"));
    }
    let ns = form_opt(&form, "namespace").or_else(|| form_opt(&form, "scope"));
    if let Some(target_ns) = ns.as_deref() {
        if !auth_ctx.can_access_scope(target_ns) {
            return Err(ApiError::forbidden("Forbidden: namespace outside allowed scopes"));
        }
    }
    let title = form_opt(&form, "title");
    let content = form_opt(&form, "content").unwrap_or_default();
    let kind = form_opt(&form, "kind").map(|k| crate::brain::types::MemoryKind::parse_loose(&k));
    let tags: Vec<String> = form_opt(&form, "tags")
        .map(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();
    let pinned = form_bool(&form, "pinned");
    let paths = state.paths.clone();
    let notice = tokio::task::spawn_blocking(move || {
        match crate::brain::remember(
            &paths,
            crate::brain::types::RememberRequest {
                title,
                content,
                kind,
                namespace: ns,
                tags,
                pinned,
                ..Default::default()
            },
        ) {
            Ok(mem) => format!("Saved memory {}", mem.id),
            Err(err) => format!("Error saving memory: {err}"),
        }
    })
    .await
    .unwrap_or_else(|_| "Error saving memory".to_string());
    Ok(Redirect::to(&ssr_redirect_url(&form, &[("notice", &notice)])))
}

async fn ui_recall_handler(
    Form(form): Form<HashMap<String, String>>,
) -> Redirect {
    let q = form_opt(&form, "query").unwrap_or_default();
    Redirect::to(&ssr_redirect_url(&form, &[("q", &q)]))
}

async fn ui_heal_handler(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Form(form): Form<HashMap<String, String>>,
) -> std::result::Result<Redirect, ApiError> {
    let dry_run = form
        .get("dry_run")
        .map(|s| !s.trim().eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    if !dry_run {
        require_admin_auth(auth.as_ref())?;
    }
    let scope = form_opt(&form, "scope");
    let allowed = auth
        .as_ref()
        .and_then(|Extension(a)| a.allowed_scopes().map(|s| s.to_vec()));
    let paths = state.paths.clone();
    let notice = tokio::task::spawn_blocking(move || {
        let cfg = crate::brain::BrainHealConfig {
            dry_run,
            scope,
            ..Default::default()
        };
        match crate::brain::run_brain_heal_scoped(&paths, &cfg, allowed.as_deref()) {
            Ok(report) => format!(
                "Brain Heal ({}): score {}/100 ({})",
                if dry_run { "dry-run" } else { "applied" },
                report.health_score,
                report.health_grade
            ),
            Err(err) => format!("Brain Heal failed: {err}"),
        }
    })
    .await
    .unwrap_or_else(|_| "Brain Heal failed".to_string());
    Ok(Redirect::to(&ssr_redirect_url(&form, &[("notice", &notice)])))
}

async fn ui_connect_ai_handler(
    auth: Option<Extension<AuthContext>>,
    Form(form): Form<HashMap<String, String>>,
) -> std::result::Result<Redirect, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let client = form_opt(&form, "client").unwrap_or_else(|| "all".to_string());
    let notice = tokio::task::spawn_blocking(move || {
        let targets: Vec<String> = if client.eq_ignore_ascii_case("all") {
            Vec::new()
        } else {
            vec![client]
        };
        match crate::install::install_mcp_clients_structured(
            &targets,
            targets.is_empty(),
            None,
            None,
            None,
            None,
        ) {
            Ok(results) => {
                let ok_count = results.iter().filter(|r| r.installed).count();
                format!("Connected {ok_count}/{} AI client(s)", results.len())
            }
            Err(err) => format!("Connect AI failed: {err}"),
        }
    })
    .await
    .unwrap_or_else(|_| "Connect AI failed".to_string());
    Ok(Redirect::to(&ssr_redirect_url(&form, &[("notice", &notice)])))
}

async fn ui_workspace_task_start_handler(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Form(form): Form<HashMap<String, String>>,
) -> std::result::Result<Redirect, ApiError> {
    let auth_ctx = auth.map(|Extension(a)| a).unwrap_or(AuthContext::LocalOpen);
    if !auth_ctx.can_write() {
        return Err(ApiError::forbidden("Forbidden: read-only token cannot start tasks"));
    }
    let allowed = auth_ctx.allowed_scopes().map(|s| s.to_vec());
    let req = crate::brain::TaskStartRequest {
        scope: form_opt(&form, "scope"),
        conversation_id: form_opt(&form, "conversation_id"),
        agent_id: form_opt(&form, "agent_id"),
        title: form_opt(&form, "title").unwrap_or_default(),
        goal: form_opt(&form, "goal").unwrap_or_default(),
        priority: form_opt(&form, "priority")
            .map(|p| crate::brain::TaskPriority::parse_loose(&p)),
        ..Default::default()
    };
    let paths = state.paths.clone();
    let notice = tokio::task::spawn_blocking(move || {
        match crate::brain::start_task(&paths, req, allowed.as_deref()) {
            Ok(task) => format!("Started task {} ({})", task.title, task.id),
            Err(err) => format!("Start task failed: {err}"),
        }
    })
    .await
    .unwrap_or_else(|_| "Start task failed".to_string());
    Ok(Redirect::to(&ssr_redirect_url(&form, &[("notice", &notice)])))
}

async fn ui_workspace_task_interrupt_handler(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Form(form): Form<HashMap<String, String>>,
) -> std::result::Result<Redirect, ApiError> {
    let auth_ctx = auth.map(|Extension(a)| a).unwrap_or(AuthContext::LocalOpen);
    if !auth_ctx.can_write() {
        return Err(ApiError::forbidden("Forbidden: read-only token cannot interrupt tasks"));
    }
    let allowed = auth_ctx.allowed_scopes().map(|s| s.to_vec());
    let req = crate::brain::TaskInterruptRequest {
        scope: form_opt(&form, "scope"),
        conversation_id: form_opt(&form, "conversation_id"),
        agent_id: form_opt(&form, "agent_id"),
        checkpoint_summary: form_opt(&form, "checkpoint_summary"),
        interrupt_reason: form_opt(&form, "interrupt_reason"),
        new_title: form_opt(&form, "new_title").unwrap_or_default(),
        new_goal: form_opt(&form, "new_goal").unwrap_or_default(),
        ..Default::default()
    };
    let paths = state.paths.clone();
    let notice = tokio::task::spawn_blocking(move || {
        match crate::brain::interrupt_task(&paths, req, allowed.as_deref()) {
            Ok(res) => format!(
                "Interrupted onto {} (stack depth {})",
                res.active_task.title, res.stack_depth
            ),
            Err(err) => format!("Interrupt failed: {err}"),
        }
    })
    .await
    .unwrap_or_else(|_| "Interrupt failed".to_string());
    Ok(Redirect::to(&ssr_redirect_url(&form, &[("notice", &notice)])))
}

async fn ui_workspace_task_complete_handler(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Form(form): Form<HashMap<String, String>>,
) -> std::result::Result<Redirect, ApiError> {
    let auth_ctx = auth.map(|Extension(a)| a).unwrap_or(AuthContext::LocalOpen);
    if !auth_ctx.can_write() {
        return Err(ApiError::forbidden("Forbidden: read-only token cannot complete tasks"));
    }
    let allowed = auth_ctx.allowed_scopes().map(|s| s.to_vec());
    let req = crate::brain::TaskCompleteRequest {
        scope: form_opt(&form, "scope"),
        conversation_id: form_opt(&form, "conversation_id"),
        agent_id: form_opt(&form, "agent_id"),
        completion_summary: form_opt(&form, "completion_summary"),
        auto_pullback: form_bool(&form, "auto_pullback"),
        clear_task_temp_memory: form_bool(&form, "clear_task_temp_memory"),
        ..Default::default()
    };
    let paths = state.paths.clone();
    let notice = tokio::task::spawn_blocking(move || {
        match crate::brain::complete_task(&paths, req, allowed.as_deref()) {
            Ok(res) => match res.pullback {
                Some(pb) => format!(
                    "Completed {} -> pulled back {}",
                    res.completed_task.title, pb.resumed_task.title
                ),
                None => format!("Completed {}", res.completed_task.title),
            },
            Err(err) => format!("Complete task failed: {err}"),
        }
    })
    .await
    .unwrap_or_else(|_| "Complete task failed".to_string());
    Ok(Redirect::to(&ssr_redirect_url(&form, &[("notice", &notice)])))
}

async fn ui_workspace_temp_write_handler(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Form(form): Form<HashMap<String, String>>,
) -> std::result::Result<Redirect, ApiError> {
    let auth_ctx = auth.map(|Extension(a)| a).unwrap_or(AuthContext::LocalOpen);
    if !auth_ctx.can_write() {
        return Err(ApiError::forbidden("Forbidden: read-only token cannot write temp memory"));
    }
    let allowed = auth_ctx.allowed_scopes().map(|s| s.to_vec());
    let req = crate::brain::TempMemoryWriteRequest {
        scope: form_opt(&form, "scope"),
        conversation_id: form_opt(&form, "conversation_id"),
        agent_id: form_opt(&form, "agent_id"),
        kind: form_opt(&form, "kind").map(|k| crate::brain::TempMemoryKind::parse_loose(&k)),
        visibility: form_opt(&form, "visibility")
            .map(|v| crate::brain::TempMemoryVisibility::parse_loose(&v)),
        title: form_opt(&form, "title").unwrap_or_default(),
        content: form_opt(&form, "content").unwrap_or_default(),
        ..Default::default()
    };
    let paths = state.paths.clone();
    let notice = tokio::task::spawn_blocking(move || {
        match crate::brain::write_temp_memory(&paths, req, allowed.as_deref()) {
            Ok(item) => format!("Saved temp note {}", item.id),
            Err(err) => format!("Temp write failed: {err}"),
        }
    })
    .await
    .unwrap_or_else(|_| "Temp write failed".to_string());
    Ok(Redirect::to(&ssr_redirect_url(&form, &[("notice", &notice)])))
}

async fn ui_workspace_check_drift_handler(
    Form(form): Form<HashMap<String, String>>,
) -> Redirect {
    let msg = form_opt(&form, "message").unwrap_or_default();
    Redirect::to(&ssr_redirect_url(&form, &[("drift", &msg)]))
}

pub fn build_router(state: Arc<AppState>, html_renderer: HtmlRenderer) -> Router {
    let index_renderer = Arc::clone(&html_renderer);
    let mcp_state = crate::mcp_http::McpHttpState::new(state.paths.clone());
    Router::new()
        .route(
            "/",
            get(move |State(state): State<Arc<AppState>>, Query(query): Query<SsrIndexQuery>| {
                let renderer = Arc::clone(&index_renderer);
                async move {
                    let paths = state.paths.clone();
                    let html = tokio::task::spawn_blocking(move || {
                        if query.is_empty() {
                            renderer(&paths)
                        } else {
                            let ssr_query = crate::ui::SsrStudioQuery {
                                lang: query.lang,
                                mode: query.mode,
                                tab: query.tab,
                                scope: query.scope,
                                q: query.q,
                                drift: query.drift,
                                notice: query.notice,
                            };
                            crate::ui::render_ssr_studio(&paths, &ssr_query, true)
                                .unwrap_or_else(|_| renderer(&paths))
                        }
                    })
                    .await
                    .unwrap_or_else(|_| {
                        "<!doctype html><html><body>Dashboard render failed</body></html>"
                            .to_string()
                    });
                    Html(html)
                }
            }),
        )
        .route("/ui/remember", post(ui_remember_handler))
        .route("/ui/recall", post(ui_recall_handler))
        .route("/ui/heal", post(ui_heal_handler))
        .route("/ui/connect-ai", post(ui_connect_ai_handler))
        .route("/ui/workspace/task-start", post(ui_workspace_task_start_handler))
        .route("/ui/workspace/task-interrupt", post(ui_workspace_task_interrupt_handler))
        .route("/ui/workspace/task-complete", post(ui_workspace_task_complete_handler))
        .route("/ui/workspace/temp-write", post(ui_workspace_temp_write_handler))
        .route("/ui/workspace/check-drift", post(ui_workspace_check_drift_handler))
        .route("/api/health", get(health_handler))
        .route("/api/capabilities", get(capabilities_handler))
        .route("/api/system/version", get(system_version_handler))
        .route("/api/system/update", post(system_update_handler))
        .merge(routes_data::router())
        .merge(routes_train::router())
        .merge(routes_hf::router())
        .merge(routes_deploy::router())
        .merge(routes_brain::router())
        .merge(routes_corpus::corpus_router())
        .with_state(Arc::clone(&state))
        .merge(crate::mcp_http::mcp_router(mcp_state))
        .layer(middleware::from_fn_with_state(
            state,
            bearer_auth_middleware,
        ))
        .layer(DefaultBodyLimit::max(16 * 1024 * 1024))
        .layer(middleware::from_fn(localhost_origin_guard))
        .layer(middleware::from_fn(localhost_host_guard))
        .layer(middleware::from_fn(security_headers_middleware))
}

fn parse_bind_ip(host: &str) -> Result<IpAddr> {
    let trimmed = host.trim();
    if trimmed.eq_ignore_ascii_case("localhost") {
        return Ok(IpAddr::V4(Ipv4Addr::LOCALHOST));
    }
    trimmed.parse::<IpAddr>().with_context(|| {
        format!(
            "invalid bind host {host:?}: expected 'localhost' or an IP address (e.g. 127.0.0.1, ::1, 0.0.0.0)"
        )
    })
}

fn is_remote_bind_allowed_env() -> bool {
    std::env::var("PANYAFORGE_ALLOW_REMOTE_BIND")
        .ok()
        .is_some_and(|val| {
            let v = val.trim();
            v == "1" || v.eq_ignore_ascii_case("true")
        })
}

fn validate_remote_bind_guard(
    ip: IpAddr,
    allow_remote: bool,
    has_master_token: bool,
) -> Result<()> {
    if !ip.is_loopback() && (!allow_remote || !has_master_token) {
        bail!(
            "Refusing to bind non-loopback host {ip}: remote/VPS bind requires both \
             PANYAFORGE_ALLOW_REMOTE_BIND=1 (or true) and a master bearer token \
             (PANYAFORGE_TOKEN, NOSEKNOWS_TOKEN, or DATA_FACTORY_TOKEN) / \
             ปฏิเสธการเปิดรับการเชื่อมต่อจากภายนอก ({ip}): ต้องตั้งค่าทั้ง \
             PANYAFORGE_ALLOW_REMOTE_BIND=1 (หรือ true) และตั้งค่า Master Bearer Token \
             (PANYAFORGE_TOKEN, NOSEKNOWS_TOKEN หรือ DATA_FACTORY_TOKEN) ก่อนเพื่อความปลอดภัย"
        );
    }
    Ok(())
}

pub async fn bind_server_host(
    paths: StorePaths,
    host: &str,
    port: u16,
    html_renderer: HtmlRenderer,
) -> Result<(SocketAddr, TcpListener, Router)> {
    let ip = parse_bind_ip(host)?;
    validate_remote_bind_guard(
        ip,
        is_remote_bind_allowed_env(),
        crate::brain::tokens::master_token_from_env().is_some(),
    )?;
    paths.ensure_dirs()?;
    let bind_addr = SocketAddr::new(ip, port);
    let listener = TcpListener::bind(bind_addr)
        .await
        .with_context(|| format!("failed to bind server on http://{bind_addr}"))?;
    let local_addr = listener
        .local_addr()
        .context("failed to read bound local socket address")?;
    let state = Arc::new(AppState::new(paths));
    let router = build_router(state, html_renderer);
    Ok((local_addr, listener, router))
}

pub async fn bind_server(
    paths: StorePaths,
    port: u16,
    html_renderer: HtmlRenderer,
) -> Result<(SocketAddr, TcpListener, Router)> {
    bind_server_host(paths, "127.0.0.1", port, html_renderer).await
}

pub async fn serve(
    paths: StorePaths,
    port: u16,
    open_browser: bool,
    html_renderer: HtmlRenderer,
) -> Result<()> {
    let store_display = paths.root.display().to_string();
    let (addr, listener, router) = bind_server(paths, port, html_renderer).await?;
    let url = format!("http://127.0.0.1:{}", addr.port());

    println!(
        "{} ({}) v{}",
        brand::APP_NAME,
        brand::APP_NAME_TH,
        brand::VERSION
    );
    println!("  Local UI / หน้าควบคุมในเครื่อง: {url}");
    println!("  Streamable HTTP MCP: {url}/mcp (discovery: {url}/mcp/info)");
    println!("  OpenAI RAG/GraphRAG Proxy: {url}/v1/chat/completions");
    println!("  Store / ที่เก็บข้อมูล: {store_display}");
    println!("  Press Ctrl-C to stop / กด Ctrl-C เพื่อหยุดเซิร์ฟเวอร์");

    if open_browser && !StorePaths::should_suppress_browser_open() {
        if let Err(err) = open::that_detached(&url) {
            eprintln!("note: could not auto-open browser ({err}); open {url} manually");
        }
    }

    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server exited with error")?;

    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    println!("\nShutting down {} / กำลังปิดเซิร์ฟเวอร์...", brand::APP_NAME);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_allowed_localhost_origin_accepts_valid_loopback() {
        for allowed in [
            "http://127.0.0.1:7860",
            "http://localhost:7860",
            "http://[::1]:7860",
            "http://127.0.0.1",
            "http://localhost",
            "http://[::1]",
            "HTTP://LOCALHOST:8080",
        ] {
            assert!(
                is_allowed_localhost_origin(allowed),
                "expected origin {allowed:?} to be allowed"
            );
        }
    }

    #[test]
    fn test_is_allowed_localhost_origin_rejects_evil_and_malformed() {
        for rejected in [
            "http://localhost.evil.com",
            "http://localhost.evil.com:7860",
            "http://127.0.0.1.evil.com",
            "http://127.0.0.1.evil.com:7860",
            "http://[::1].evil.com",
            "http://localhost:80@evil.com",
            "http://localhost:@evil.com",
            "http://localhost:",
            "http://localhost:0",
            "http://localhost:99999",
            "http://localhost:7860/path",
            "http://localhost:+7860",
            "https://localhost:7860",
            "https://127.0.0.1:7860",
            "http://evil.com",
            "null",
            "",
        ] {
            assert!(
                !is_allowed_localhost_origin(rejected),
                "expected origin {rejected:?} to be rejected"
            );
        }
    }

    #[tokio::test]
    async fn test_api_error_into_response() {
        let cases = [
            (ApiError::bad_request("bad input"), StatusCode::BAD_REQUEST, "bad input"),
            (ApiError::not_found("missing"), StatusCode::NOT_FOUND, "missing"),
            (ApiError::forbidden("denied"), StatusCode::FORBIDDEN, "denied"),
            (ApiError::internal("boom"), StatusCode::INTERNAL_SERVER_ERROR, "boom"),
        ];

        for (err, expected_status, expected_msg) in cases {
            let resp = err.into_response();
            assert_eq!(resp.status(), expected_status);
            let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap();
            let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(parsed, json!({ "error": expected_msg }));
        }
    }

    #[tokio::test]
    async fn test_localhost_origin_guard_middleware() {
        let app = Router::new()
            .route("/mutate", post(|| async { Json(json!({ "ok": true })) }))
            .route("/read", get(|| async { Json(json!({ "ok": true })) }))
            .layer(axum::middleware::from_fn(localhost_origin_guard));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        // Reject evil Origin on POST
        let resp = client
            .post(format!("{base}/mutate"))
            .header("Origin", "http://localhost.evil.com")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::FORBIDDEN);

        // Allow loopback Origin on POST
        let resp = client
            .post(format!("{base}/mutate"))
            .header("Origin", "http://127.0.0.1:7860")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        // Allow missing Origin on POST (CLI / curl)
        let resp = client
            .post(format!("{base}/mutate"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        // Allow GET regardless of Origin
        let resp = client
            .get(format!("{base}/read"))
            .header("Origin", "http://localhost.evil.com")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        server.abort();
    }

    #[test]
    fn test_is_allowed_localhost_host() {
        for valid in [
            "127.0.0.1",
            "127.0.0.1:7860",
            "localhost",
            "LOCALHOST:80",
            "[::1]",
            "[::1]:7860",
        ] {
            assert!(
                is_allowed_localhost_host(valid),
                "expected loopback host {valid:?} to be allowed"
            );
        }
        for invalid in [
            "",
            "evil.com",
            "evil.com:7860",
            "localhost.evil.com",
            "127.0.0.1.evil.com:7860",
            "127.0.0.1:0",
            "127.0.0.1:70000",
            "127.0.0.1/path",
            "user@localhost:7860",
            "[::1]evil",
        ] {
            assert!(
                !is_allowed_localhost_host(invalid),
                "expected non-loopback/malformed host {invalid:?} to be rejected"
            );
        }
    }

    #[tokio::test]
    async fn test_localhost_host_guard_blocks_dns_rebinding_and_duplicate_host() {
        let app = Router::new()
            .route("/read", get(|| async { Json(json!({ "ok": true })) }))
            .layer(axum::middleware::from_fn(localhost_host_guard));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        // Valid loopback Host header passes
        let resp = client.get(format!("{base}/read")).send().await.unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        // DNS rebinding Host header on GET is blocked with 403 Forbidden
        let resp = client
            .get(format!("{base}/read"))
            .header("Host", "rebind.evil.com:7860")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::FORBIDDEN);

        // Subdomain-spoofed localhost Host is blocked with 403 Forbidden
        let resp = client
            .get(format!("{base}/read"))
            .header("Host", "localhost.evil.com:7860")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::FORBIDDEN);

        server.abort();
    }

    #[tokio::test]
    async fn test_health_includes_security_headers() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        let renderer: HtmlRenderer = Arc::new(|_| String::new());
        let (addr, listener, app) = bind_server(paths, 0, renderer).await.unwrap();

        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let resp = reqwest::Client::new()
            .get(format!("http://{addr}/api/health"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("x-content-type-options")
                .and_then(|v| v.to_str().ok()),
            Some("nosniff")
        );
        assert_eq!(
            resp.headers()
                .get("x-frame-options")
                .and_then(|v| v.to_str().ok()),
            Some("DENY")
        );
        assert_eq!(
            resp.headers()
                .get("referrer-policy")
                .and_then(|v| v.to_str().ok()),
            Some("no-referrer")
        );

        server.abort();
    }

    #[tokio::test]
    async fn test_capabilities_endpoint_returns_expected_discovery_payload() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        let renderer: HtmlRenderer = Arc::new(|_| String::new());
        let (addr, listener, app) = bind_server(paths, 0, renderer).await.unwrap();

        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let resp = reqwest::Client::new()
            .get(format!("http://{addr}/api/capabilities"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        let body: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(body["app"], brand::APP_NAME);
        assert_eq!(body["app_th"], brand::APP_NAME_TH);
        assert_eq!(body["version"], brand::VERSION);
        assert_eq!(body["second_brain"], true);
        assert_eq!(body["hybrid_rag"], true);
        assert_eq!(body["graphrag"], true);

        assert_eq!(body["mcp"]["stdio"], "panyaforge mcp");
        assert_eq!(body["mcp"]["streamable_http"], "/mcp");
        assert_eq!(body["mcp"]["discovery"], "/mcp/info");
        assert_eq!(body["mcp"]["clients_catalog"], "/api/mcp/clients");
        assert!(body["mcp"]["tools_count"].as_u64().is_some_and(|n| n > 0));
        assert!(body["mcp"]["resources_count"]
            .as_u64()
            .is_some_and(|n| n > 0));
        assert!(body["mcp"]["prompts_count"].as_u64().is_some_and(|n| n > 0));

        assert_eq!(
            body["openai_proxy"]["chat_completions"],
            "/v1/chat/completions"
        );
        assert_eq!(body["openai_proxy"]["embeddings"], "/v1/embeddings");
        assert_eq!(body["openai_proxy"]["models"], "/v1/models");

        assert_eq!(body["data_factory"]["finetune_paradigms"], 15);
        assert_eq!(body["data_factory"]["deploy_engines"], 9);

        assert_eq!(body["governance"]["scoped_guest_tokens"], true);
        assert_eq!(body["governance"]["brain_start"], true);
        assert_eq!(body["governance"]["brain_learn_review"], true);
        assert_eq!(body["governance"]["folder_exclude"], true);
        assert_eq!(body["governance"]["corpus_license_gate"], true);
        assert_eq!(body["governance"]["incremental_graph_patch"], true);
        assert_eq!(body["governance"]["live_vault_watcher"], true);
        assert_eq!(body["governance"]["multi_agent_blackboard"], true);
        assert_eq!(body["governance"]["bitemporal_belief_revision"], true);
        assert_eq!(body["governance"]["sleep_consolidation"], true);
        assert_eq!(body["governance"]["procedural_skill_mining"], true);
        assert_eq!(body["governance"]["maxsim_reranker"], true);
        assert_eq!(body["governance"]["agentic_multihop_planner"], true);
        assert_eq!(body["governance"]["raptor_summary_tree"], true);
        assert_eq!(body["governance"]["code_blast_radius"], true);
        assert_eq!(body["governance"]["causal_decision_lineage"], true);
        assert_eq!(body["governance"]["self_improving_flywheel"], true);
        assert_eq!(body["governance"]["beyond_paper_benchmark"], true);
        assert_eq!(body["governance"]["studio_beyond_paper_workbench"], true);
        assert_eq!(body["governance"]["sync_bundle_and_budget_optimizer"], true);
        assert_eq!(
            body["governance"]["repo_hotspots_and_test_recommender"],
            true
        );
        assert_eq!(body["governance"]["claim_level_citation_verifier"], true);
        assert_eq!(body["governance"]["workflow_miner_and_gap_detector"], true);
        assert_eq!(body["governance"]["hippo_dual_graph"], true);
        assert_eq!(body["governance"]["hippo_typed_conductance"], true);
        assert_eq!(body["governance"]["hippo_pattern_separation"], true);
        assert_eq!(body["governance"]["hippo_pattern_completion"], true);
        assert_eq!(
            body["governance"]["hippo_multiresolution_supernodes"],
            true
        );
        assert_eq!(body["governance"]["hippo_synaptic_plasticity"], true);
        assert_eq!(body["governance"]["hippo_wave2_sufficiency"], true);
        assert_eq!(body["governance"]["prospective_prefetch"], true);
        assert_eq!(body["governance"]["benchmark_8arch_hipporag_v2_v3"], true);
        assert_eq!(body["governance"]["proxy_hippo_and_prospective"], true);
        assert_eq!(body["governance"]["studio_hippo_v5_workbench"], true);

        server.abort();
    }

    async fn echo_auth_handler(
        Extension(auth): Extension<AuthContext>,
    ) -> Json<serde_json::Value> {
        Json(json!({ "ok": true, "auth": auth }))
    }

    fn build_auth_test_router(paths: StorePaths) -> Router {
        let state = Arc::new(AppState::new(paths));
        Router::new()
            .route("/", get(|| async { Html("ok") }))
            .route("/api/health", get(|| async { Json(json!({ "ok": true })) }))
            .route("/mcp", post(|| async { Json(json!({ "ok": true })) }))
            .route("/api/brain/overview", get(echo_auth_handler))
            .route("/api/rag/query", post(echo_auth_handler))
            .route("/api/rag/agentic", post(echo_auth_handler))
            .route("/api/rag/rerank", post(echo_auth_handler))
            .route("/api/rag/raptor/query", post(echo_auth_handler))
            .route("/api/rag/raptor/build", post(echo_auth_handler))
            .route("/api/rag/verify-answer", post(echo_auth_handler))
            .route("/api/rag/prospective", post(echo_auth_handler))
            .route("/api/graph/time-travel", post(echo_auth_handler))
            .route("/api/graph/explain-why", post(echo_auth_handler))
            .route("/api/graph/hippo/query", post(echo_auth_handler))
            .route("/api/graph/hippo/conductance", post(echo_auth_handler))
            .route("/api/graph/hippo/predict-links", post(echo_auth_handler))
            .route("/api/graph/hippo/wave2", post(echo_auth_handler))
            .route("/api/graph/hippo/supernodes", get(echo_auth_handler))
            .route("/api/graph/hippo/plasticity", get(echo_auth_handler))
            .route("/api/graph/hippo/plasticity/train", post(echo_auth_handler))
            .route("/api/graph/hippo/plasticity/reset", post(echo_auth_handler))
            .route("/api/code/impact/blast-radius", post(echo_auth_handler))
            .route("/api/code/impact/hotspots", post(echo_auth_handler))
            .route("/api/code/impact/recommend-tests", post(echo_auth_handler))
            .route("/api/code/impact/trace", post(echo_auth_handler))
            .route("/api/code/impact/build", post(echo_auth_handler))
            .route(
                "/api/brain/remember",
                post(echo_auth_handler).options(|| async { StatusCode::NO_CONTENT }),
            )
            .route(
                "/api/brain/tokens",
                get(echo_auth_handler).post(echo_auth_handler),
            )
            .route("/api/brain/exclude", post(echo_auth_handler))
            .route("/api/brain/drafts", post(echo_auth_handler))
            .route(
                "/api/brain/watch",
                get(echo_auth_handler).post(echo_auth_handler),
            )
            .route("/api/brain/watch/sync", post(echo_auth_handler))
            .route("/api/graph/patch", post(echo_auth_handler))
            .route("/api/brain/consolidate", post(echo_auth_handler))
            .route(
                "/api/brain/blackboard",
                get(echo_auth_handler).post(echo_auth_handler),
            )
            .route(
                "/api/brain/blackboard/{id}/resolve",
                post(echo_auth_handler),
            )
            .route(
                "/api/bridge/feedback",
                get(echo_auth_handler).post(echo_auth_handler),
            )
            .route("/api/bridge/flywheel/ledger", get(echo_auth_handler))
            .route("/api/bridge/flywheel/run", post(echo_auth_handler))
            .route("/api/bridge/benchmark", post(echo_auth_handler))
            .route("/api/bridge/benchmark/latest", get(echo_auth_handler))
            .route("/api/brain/beyond-paper/summary", get(echo_auth_handler))
            .route("/api/rag/budget-pack", post(echo_auth_handler))
            .route("/api/brain/sync-bundle/export", post(echo_auth_handler))
            .route("/api/brain/sync-bundle/import", post(echo_auth_handler))
            .route("/api/brain/workflows", get(echo_auth_handler))
            .route("/api/brain/knowledge-gaps", get(echo_auth_handler))
            .layer(middleware::from_fn_with_state(
                state,
                bearer_auth_middleware,
            ))
    }

    #[tokio::test]
    async fn test_bearer_auth_middleware_allows_local_open_and_exempt_routes() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let app = build_auth_test_router(paths);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        // Without env master token or Authorization header, LocalOpen is granted
        let resp = client
            .get(format!("{base}/api/brain/overview"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let body: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(body["auth"], "LocalOpen");

        // Exempt routes bypass bearer_auth_middleware even with an invalid Bearer token
        for (method, path, expected) in [
            (reqwest::Method::GET, "/", reqwest::StatusCode::OK),
            (reqwest::Method::GET, "/api/health", reqwest::StatusCode::OK),
            (reqwest::Method::POST, "/mcp", reqwest::StatusCode::OK),
            (
                reqwest::Method::OPTIONS,
                "/api/brain/remember",
                reqwest::StatusCode::NO_CONTENT,
            ),
        ] {
            let resp = client
                .request(method, format!("{base}{path}"))
                .header("Authorization", "Bearer pf_tok_invalid_token_exempt_check")
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                expected,
                "exempt route {path} should not be blocked by bearer_auth_middleware"
            );
        }

        server.abort();
    }

    #[tokio::test]
    async fn test_bearer_auth_middleware_blocks_invalid_bearer_with_401() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let app = build_auth_test_router(paths);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        for bad_header in [
            "Bearer pf_tok_not_a_real_guest_token",
            "Basic dXNlcjpwYXNz",
        ] {
            let resp = client
                .get(format!("{base}/api/brain/overview"))
                .header("Authorization", bad_header)
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);
            assert_eq!(
                resp.headers()
                    .get("www-authenticate")
                    .and_then(|v| v.to_str().ok()),
                Some("Bearer")
            );
            let body: serde_json::Value = resp.json().await.unwrap();
            assert!(body["error"].as_str().is_some_and(|s| !s.is_empty()));
        }

        server.abort();
    }

    #[tokio::test]
    async fn test_bearer_auth_middleware_guest_permissions_and_admin_blocks() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let ro_created = crate::brain::tokens::create_guest_token(
            &paths,
            "readonly-tester",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(7),
        )
        .unwrap();
        let rw_created = crate::brain::tokens::create_guest_token(
            &paths,
            "readwrite-tester",
            vec!["work".to_string()],
            TokenPermission::ReadWrite,
            Some(7),
        )
        .unwrap();

        let app = build_auth_test_router(paths.clone());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");
        let ro_auth = format!("Bearer {}", ro_created.plaintext_token);
        let rw_auth = format!("Bearer {}", rw_created.plaintext_token);

        // Valid ReadOnly guest token authenticates on GET and injects AuthContext::Guest
        let resp = client
            .get(format!("{base}/api/brain/overview"))
            .header("Authorization", ro_auth.as_str())
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let body: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(body["auth"]["Guest"]["token_id"], ro_created.record.id);
        assert_eq!(body["auth"]["Guest"]["permission"], "read_only");

        // ReadOnly guest is allowed on read-only POST query endpoints
        for ro_post_path in [
            "/api/rag/query",
            "/api/rag/agentic",
            "/api/rag/rerank",
            "/api/rag/raptor/query",
            "/api/rag/prospective",
            "/api/graph/time-travel",
            "/api/graph/explain-why",
            "/api/graph/hippo/query",
            "/api/graph/hippo/conductance",
            "/api/graph/hippo/predict-links",
            "/api/graph/hippo/wave2",
            "/api/code/impact/blast-radius",
        ] {
            let resp = client
                .post(format!("{base}{ro_post_path}"))
                .header("Authorization", ro_auth.as_str())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::OK,
                "read-only guest must be allowed on {ro_post_path}"
            );
        }

        // ReadOnly guest is allowed on GET /api/graph/hippo/supernodes and /api/graph/hippo/plasticity
        for ro_get_path in ["/api/graph/hippo/supernodes", "/api/graph/hippo/plasticity"] {
            let resp = client
                .get(format!("{base}{ro_get_path}"))
                .header("Authorization", ro_auth.as_str())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::OK,
                "read-only guest must be allowed on GET {ro_get_path}"
            );
        }

        // ReadOnly guest is blocked on mutating write endpoints like /api/brain/remember
        let resp = client
            .post(format!("{base}/api/brain/remember"))
            .header("Authorization", ro_auth.as_str())
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::FORBIDDEN);

        // ReadWrite guest is allowed on /api/brain/remember
        let resp = client
            .post(format!("{base}/api/brain/remember"))
            .header("Authorization", rw_auth.as_str())
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        // ReadOnly guest is allowed on GET /api/brain/blackboard, blocked on blackboard writes
        let resp = client
            .get(format!("{base}/api/brain/blackboard"))
            .header("Authorization", ro_auth.as_str())
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        for blackboard_write_path in [
            "/api/brain/blackboard",
            "/api/brain/blackboard/note-1/resolve",
        ] {
            let resp = client
                .post(format!("{base}{blackboard_write_path}"))
                .header("Authorization", ro_auth.as_str())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::FORBIDDEN,
                "read-only guest must be blocked on {blackboard_write_path}"
            );

            let resp = client
                .post(format!("{base}{blackboard_write_path}"))
                .header("Authorization", rw_auth.as_str())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::OK,
                "read-write guest must be allowed on {blackboard_write_path}"
            );
        }

        // Both ReadOnly and ReadWrite guests are blocked on admin token/exclude/drafts/watch/graph-patch/consolidate/raptor-build/code-impact-build/flywheel-run/data/mcp endpoints
        for auth in [ro_auth.as_str(), rw_auth.as_str()] {
            for admin_get_path in [
                "/api/brain/tokens",
                "/api/brain/watch",
                "/api/mcp/clients",
                "/api/preprocess/report",
                "/api/postprocess/report",
            ] {
                let resp = client
                    .get(format!("{base}{admin_get_path}"))
                    .header("Authorization", auth)
                    .send()
                    .await
                    .unwrap();
                assert_eq!(
                    resp.status(),
                    reqwest::StatusCode::FORBIDDEN,
                    "guest must be blocked on GET {admin_get_path}"
                );
            }

            for admin_path in [
                "/api/brain/tokens",
                "/api/brain/exclude",
                "/api/brain/drafts",
                "/api/brain/watch",
                "/api/brain/watch/sync",
                "/api/graph/patch",
                "/api/graph/hippo/plasticity/train",
                "/api/graph/hippo/plasticity/reset",
                "/api/brain/consolidate",
                "/api/rag/raptor/build",
                "/api/code/impact/build",
                "/api/bridge/flywheel/run",
                "/api/bridge/benchmark",
                "/api/collect",
                "/api/import",
                "/api/ocr",
                "/api/asr",
                "/api/preprocess",
                "/api/postprocess",
                "/api/postprocess/eval",
                "/api/postprocess/model-card",
                "/api/postprocess/inspect-checkpoint",
                "/api/mcp/install",
            ] {
                let resp = client
                    .post(format!("{base}{admin_path}"))
                    .header("Authorization", auth)
                    .send()
                    .await
                    .unwrap();
                assert_eq!(
                    resp.status(),
                    reqwest::StatusCode::FORBIDDEN,
                    "guest must be blocked on {admin_path}"
                );
            }
        }

        // Unrestricted/master requests are allowed on plasticity admin endpoints
        for master_post_path in [
            "/api/graph/hippo/plasticity/train",
            "/api/graph/hippo/plasticity/reset",
        ] {
            let resp = client
                .post(format!("{base}{master_post_path}"))
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::OK,
                "unrestricted/master request must be allowed on POST {master_post_path}"
            );
        }

        // Usage timestamp was recorded for authenticated guest token
        let tokens = crate::brain::tokens::list_guest_tokens(&paths).unwrap();
        let ro_rec = tokens
            .iter()
            .find(|rec| rec.id == ro_created.record.id)
            .unwrap();
        assert!(ro_rec.last_used_at.is_some());

        server.abort();
    }

    #[tokio::test]
    async fn test_bearer_auth_middleware_bridge_feedback_and_flywheel_routes() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let ro_created = crate::brain::tokens::create_guest_token(
            &paths,
            "flywheel-ro",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(7),
        )
        .unwrap();
        let rw_created = crate::brain::tokens::create_guest_token(
            &paths,
            "flywheel-rw",
            vec!["work".to_string()],
            TokenPermission::ReadWrite,
            Some(7),
        )
        .unwrap();

        let ro_ctx = AuthContext::Guest {
            token_id: ro_created.record.id,
            label: ro_created.record.label,
            scopes: ro_created.record.scopes,
            permission: TokenPermission::ReadOnly,
        };
        let rw_ctx = AuthContext::Guest {
            token_id: rw_created.record.id,
            label: rw_created.record.label,
            scopes: rw_created.record.scopes,
            permission: TokenPermission::ReadWrite,
        };

        for (method, path, master_ok, rw_ok, ro_ok) in [
            (Method::GET, "/api/bridge/feedback", true, true, true),
            (Method::POST, "/api/bridge/feedback", true, true, false),
            (Method::GET, "/api/bridge/flywheel/ledger", true, true, true),
            (Method::POST, "/api/bridge/flywheel/run", true, false, false),
        ] {
            for (role, ctx, expect_ok) in [
                ("Master", &AuthContext::Master, master_ok),
                ("ReadWrite guest", &rw_ctx, rw_ok),
                ("ReadOnly guest", &ro_ctx, ro_ok),
            ] {
                let expected = if expect_ok {
                    Ok(())
                } else {
                    Err(StatusCode::FORBIDDEN)
                };
                assert_eq!(
                    check_route_authorization(ctx, &method, path).map_err(|err| err.status),
                    expected,
                    "{role} policy mismatch for {method} {path}"
                );
            }
        }

        let app = build_auth_test_router(paths);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");
        let ro_auth = format!("Bearer {}", ro_created.plaintext_token);
        let rw_auth = format!("Bearer {}", rw_created.plaintext_token);

        let cases = [
            (
                reqwest::Method::GET,
                "/api/bridge/feedback",
                reqwest::StatusCode::OK,
                reqwest::StatusCode::OK,
                reqwest::StatusCode::OK,
            ),
            (
                reqwest::Method::POST,
                "/api/bridge/feedback",
                reqwest::StatusCode::OK,
                reqwest::StatusCode::OK,
                reqwest::StatusCode::FORBIDDEN,
            ),
            (
                reqwest::Method::GET,
                "/api/bridge/flywheel/ledger",
                reqwest::StatusCode::OK,
                reqwest::StatusCode::OK,
                reqwest::StatusCode::OK,
            ),
            (
                reqwest::Method::POST,
                "/api/bridge/flywheel/run",
                reqwest::StatusCode::OK,
                reqwest::StatusCode::FORBIDDEN,
                reqwest::StatusCode::FORBIDDEN,
            ),
        ];

        for (method, path, expected_master, expected_rw, expected_ro) in cases {
            let resp = client
                .request(method.clone(), format!("{base}{path}"))
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                expected_master,
                "unrestricted/master request mismatch for {method} {path}"
            );

            let resp = client
                .request(method.clone(), format!("{base}{path}"))
                .header("Authorization", rw_auth.as_str())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                expected_rw,
                "read-write guest mismatch for {method} {path}"
            );

            let resp = client
                .request(method.clone(), format!("{base}{path}"))
                .header("Authorization", ro_auth.as_str())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                expected_ro,
                "read-only guest mismatch for {method} {path}"
            );
        }

        server.abort();
    }

    #[tokio::test]
    async fn test_bearer_auth_middleware_bridge_benchmark_routes() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let ro_created = crate::brain::tokens::create_guest_token(
            &paths,
            "benchmark-ro",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(7),
        )
        .unwrap();
        let rw_created = crate::brain::tokens::create_guest_token(
            &paths,
            "benchmark-rw",
            vec!["work".to_string()],
            TokenPermission::ReadWrite,
            Some(7),
        )
        .unwrap();

        let ro_ctx = AuthContext::Guest {
            token_id: ro_created.record.id,
            label: ro_created.record.label,
            scopes: ro_created.record.scopes,
            permission: TokenPermission::ReadOnly,
        };
        let rw_ctx = AuthContext::Guest {
            token_id: rw_created.record.id,
            label: rw_created.record.label,
            scopes: rw_created.record.scopes,
            permission: TokenPermission::ReadWrite,
        };

        for (method, path, master_ok, rw_ok, ro_ok) in [
            (Method::POST, "/api/bridge/benchmark", true, false, false),
            (Method::POST, "/api/bridge/benchmark/", true, false, false),
            (Method::GET, "/api/bridge/benchmark/latest", true, true, true),
            (Method::GET, "/api/brain/beyond-paper/summary", true, true, true),
            (
                Method::GET,
                "/api/brain/beyond-paper/summary/",
                true,
                true,
                true,
            ),
        ] {
            for (role, ctx, expect_ok) in [
                ("Master", &AuthContext::Master, master_ok),
                ("ReadWrite guest", &rw_ctx, rw_ok),
                ("ReadOnly guest", &ro_ctx, ro_ok),
            ] {
                let expected = if expect_ok {
                    Ok(())
                } else {
                    Err(StatusCode::FORBIDDEN)
                };
                assert_eq!(
                    check_route_authorization(ctx, &method, path).map_err(|err| err.status),
                    expected,
                    "{role} policy mismatch for {method} {path}"
                );
            }
        }

        let app = build_auth_test_router(paths);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");
        let ro_auth = format!("Bearer {}", ro_created.plaintext_token);
        let rw_auth = format!("Bearer {}", rw_created.plaintext_token);

        let cases = [
            (
                reqwest::Method::POST,
                "/api/bridge/benchmark",
                reqwest::StatusCode::OK,
                reqwest::StatusCode::FORBIDDEN,
                reqwest::StatusCode::FORBIDDEN,
            ),
            (
                reqwest::Method::GET,
                "/api/bridge/benchmark/latest",
                reqwest::StatusCode::OK,
                reqwest::StatusCode::OK,
                reqwest::StatusCode::OK,
            ),
            (
                reqwest::Method::GET,
                "/api/brain/beyond-paper/summary",
                reqwest::StatusCode::OK,
                reqwest::StatusCode::OK,
                reqwest::StatusCode::OK,
            ),
        ];

        for (method, path, expected_master, expected_rw, expected_ro) in cases {
            let resp = client
                .request(method.clone(), format!("{base}{path}"))
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                expected_master,
                "unrestricted/master request mismatch for {method} {path}"
            );

            let resp = client
                .request(method.clone(), format!("{base}{path}"))
                .header("Authorization", rw_auth.as_str())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                expected_rw,
                "read-write guest mismatch for {method} {path}"
            );

            let resp = client
                .request(method.clone(), format!("{base}{path}"))
                .header("Authorization", ro_auth.as_str())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                expected_ro,
                "read-only guest mismatch for {method} {path}"
            );
        }

        server.abort();
    }

    #[tokio::test]
    async fn test_bearer_auth_middleware_sync_bundle_and_budget_pack_routes() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let ro_created = crate::brain::tokens::create_guest_token(
            &paths,
            "sync-budget-ro",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(7),
        )
        .unwrap();
        let rw_created = crate::brain::tokens::create_guest_token(
            &paths,
            "sync-budget-rw",
            vec!["work".to_string()],
            TokenPermission::ReadWrite,
            Some(7),
        )
        .unwrap();

        let ro_ctx = AuthContext::Guest {
            token_id: ro_created.record.id,
            label: ro_created.record.label,
            scopes: ro_created.record.scopes,
            permission: TokenPermission::ReadOnly,
        };
        let rw_ctx = AuthContext::Guest {
            token_id: rw_created.record.id,
            label: rw_created.record.label,
            scopes: rw_created.record.scopes,
            permission: TokenPermission::ReadWrite,
        };

        for (path, master_ok, rw_ok, ro_ok) in [
            ("/api/brain/sync-bundle/export", true, true, true),
            ("/api/brain/sync-bundle/export/", true, true, true),
            ("/api/rag/budget-pack", true, true, true),
            ("/api/rag/budget-pack/", true, true, true),
            ("/api/brain/sync-bundle/import", true, true, false),
            ("/api/brain/sync-bundle/import/", true, true, false),
        ] {
            for (role, ctx, expect_ok) in [
                ("Master", &AuthContext::Master, master_ok),
                ("ReadWrite guest", &rw_ctx, rw_ok),
                ("ReadOnly guest", &ro_ctx, ro_ok),
            ] {
                let expected = if expect_ok {
                    Ok(())
                } else {
                    Err(StatusCode::FORBIDDEN)
                };
                assert_eq!(
                    check_route_authorization(ctx, &Method::POST, path).map_err(|err| err.status),
                    expected,
                    "{role} policy mismatch for POST {path}"
                );
            }
        }

        let app = build_auth_test_router(paths);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");
        let ro_auth = format!("Bearer {}", ro_created.plaintext_token);
        let rw_auth = format!("Bearer {}", rw_created.plaintext_token);

        let cases = [
            (
                "/api/brain/sync-bundle/export",
                reqwest::StatusCode::OK,
                reqwest::StatusCode::OK,
                reqwest::StatusCode::OK,
            ),
            (
                "/api/rag/budget-pack",
                reqwest::StatusCode::OK,
                reqwest::StatusCode::OK,
                reqwest::StatusCode::OK,
            ),
            (
                "/api/brain/sync-bundle/import",
                reqwest::StatusCode::OK,
                reqwest::StatusCode::OK,
                reqwest::StatusCode::FORBIDDEN,
            ),
        ];

        for (path, expected_master, expected_rw, expected_ro) in cases {
            let resp = client.post(format!("{base}{path}")).send().await.unwrap();
            assert_eq!(
                resp.status(),
                expected_master,
                "master request mismatch for POST {path}"
            );

            let resp = client
                .post(format!("{base}{path}"))
                .header("Authorization", rw_auth.as_str())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                expected_rw,
                "read-write guest mismatch for POST {path}"
            );

            let resp = client
                .post(format!("{base}{path}"))
                .header("Authorization", ro_auth.as_str())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                expected_ro,
                "read-only guest mismatch for POST {path}"
            );
        }

        server.abort();
    }

    #[tokio::test]
    async fn test_bearer_auth_middleware_code_impact_analysis_routes() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let ro_created = crate::brain::tokens::create_guest_token(
            &paths,
            "code-impact-ro",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(7),
        )
        .unwrap();
        let rw_created = crate::brain::tokens::create_guest_token(
            &paths,
            "code-impact-rw",
            vec!["work".to_string()],
            TokenPermission::ReadWrite,
            Some(7),
        )
        .unwrap();

        let ro_ctx = AuthContext::Guest {
            token_id: ro_created.record.id,
            label: ro_created.record.label,
            scopes: ro_created.record.scopes,
            permission: TokenPermission::ReadOnly,
        };
        let rw_ctx = AuthContext::Guest {
            token_id: rw_created.record.id,
            label: rw_created.record.label,
            scopes: rw_created.record.scopes,
            permission: TokenPermission::ReadWrite,
        };

        for path in [
            "/api/code/impact/hotspots",
            "/api/code/impact/hotspots/",
            "/api/code/impact/recommend-tests",
            "/api/code/impact/recommend-tests/",
            "/api/code/impact/trace",
            "/api/code/impact/trace/",
        ] {
            for (role, ctx) in [
                ("Master", &AuthContext::Master),
                ("ReadWrite guest", &rw_ctx),
                ("ReadOnly guest", &ro_ctx),
            ] {
                assert_eq!(
                    check_route_authorization(ctx, &Method::POST, path).map_err(|err| err.status),
                    Ok(()),
                    "{role} policy mismatch for POST {path}"
                );
            }
        }

        let app = build_auth_test_router(paths);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");
        let ro_auth = format!("Bearer {}", ro_created.plaintext_token);
        let rw_auth = format!("Bearer {}", rw_created.plaintext_token);

        for path in [
            "/api/code/impact/hotspots",
            "/api/code/impact/recommend-tests",
            "/api/code/impact/trace",
        ] {
            let resp = client.post(format!("{base}{path}")).send().await.unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::OK,
                "master request mismatch for POST {path}"
            );

            let resp = client
                .post(format!("{base}{path}"))
                .header("Authorization", rw_auth.as_str())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::OK,
                "read-write guest mismatch for POST {path}"
            );

            let resp = client
                .post(format!("{base}{path}"))
                .header("Authorization", ro_auth.as_str())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::OK,
                "read-only guest mismatch for POST {path}"
            );
        }

        server.abort();
    }

    #[tokio::test]
    async fn test_bearer_auth_middleware_rag_verify_answer_route() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let ro_created = crate::brain::tokens::create_guest_token(
            &paths,
            "verify-answer-ro",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(7),
        )
        .unwrap();
        let rw_created = crate::brain::tokens::create_guest_token(
            &paths,
            "verify-answer-rw",
            vec!["work".to_string()],
            TokenPermission::ReadWrite,
            Some(7),
        )
        .unwrap();

        let ro_ctx = AuthContext::Guest {
            token_id: ro_created.record.id,
            label: ro_created.record.label,
            scopes: ro_created.record.scopes,
            permission: TokenPermission::ReadOnly,
        };
        let rw_ctx = AuthContext::Guest {
            token_id: rw_created.record.id,
            label: rw_created.record.label,
            scopes: rw_created.record.scopes,
            permission: TokenPermission::ReadWrite,
        };

        for path in ["/api/rag/verify-answer", "/api/rag/verify-answer/"] {
            for (role, ctx) in [
                ("Master", &AuthContext::Master),
                ("ReadWrite guest", &rw_ctx),
                ("ReadOnly guest", &ro_ctx),
            ] {
                assert_eq!(
                    check_route_authorization(ctx, &Method::POST, path).map_err(|err| err.status),
                    Ok(()),
                    "{role} policy mismatch for POST {path}"
                );
            }
        }

        let app = build_auth_test_router(paths);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");
        let ro_auth = format!("Bearer {}", ro_created.plaintext_token);
        let rw_auth = format!("Bearer {}", rw_created.plaintext_token);
        let path = "/api/rag/verify-answer";

        let resp = client.post(format!("{base}{path}")).send().await.unwrap();
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::OK,
            "master request mismatch for POST {path}"
        );

        let resp = client
            .post(format!("{base}{path}"))
            .header("Authorization", rw_auth.as_str())
            .send()
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::OK,
            "read-write guest mismatch for POST {path}"
        );

        let resp = client
            .post(format!("{base}{path}"))
            .header("Authorization", ro_auth.as_str())
            .send()
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::OK,
            "read-only guest mismatch for POST {path}"
        );

        server.abort();
    }

    #[tokio::test]
    async fn test_bearer_auth_middleware_workflows_and_knowledge_gaps_routes() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let ro_created = crate::brain::tokens::create_guest_token(
            &paths,
            "workflows-gaps-ro",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(7),
        )
        .unwrap();
        let rw_created = crate::brain::tokens::create_guest_token(
            &paths,
            "workflows-gaps-rw",
            vec!["work".to_string()],
            TokenPermission::ReadWrite,
            Some(7),
        )
        .unwrap();

        let ro_ctx = AuthContext::Guest {
            token_id: ro_created.record.id,
            label: ro_created.record.label,
            scopes: ro_created.record.scopes,
            permission: TokenPermission::ReadOnly,
        };
        let rw_ctx = AuthContext::Guest {
            token_id: rw_created.record.id,
            label: rw_created.record.label,
            scopes: rw_created.record.scopes,
            permission: TokenPermission::ReadWrite,
        };

        for path in [
            "/api/brain/workflows",
            "/api/brain/workflows/",
            "/api/brain/knowledge-gaps",
            "/api/brain/knowledge-gaps/",
        ] {
            assert!(
                !is_guest_admin_path(path),
                "{path} must not be classified as a guest admin path"
            );
            for (role, ctx) in [
                ("Master", &AuthContext::Master),
                ("ReadWrite guest", &rw_ctx),
                ("ReadOnly guest", &ro_ctx),
            ] {
                assert_eq!(
                    check_route_authorization(ctx, &Method::GET, path).map_err(|err| err.status),
                    Ok(()),
                    "{role} policy mismatch for GET {path}"
                );
            }
        }

        let app = build_auth_test_router(paths);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");
        let ro_auth = format!("Bearer {}", ro_created.plaintext_token);
        let rw_auth = format!("Bearer {}", rw_created.plaintext_token);

        for path in ["/api/brain/workflows", "/api/brain/knowledge-gaps"] {
            let resp = client.get(format!("{base}{path}")).send().await.unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::OK,
                "master request mismatch for GET {path}"
            );

            let resp = client
                .get(format!("{base}{path}"))
                .header("Authorization", rw_auth.as_str())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::OK,
                "read-write guest mismatch for GET {path}"
            );

            let resp = client
                .get(format!("{base}{path}"))
                .header("Authorization", ro_auth.as_str())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::OK,
                "read-only guest mismatch for GET {path}"
            );
        }

        server.abort();
    }

    #[tokio::test]
    async fn test_bind_server_host_rejects_non_loopback_without_opt_in_and_token() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        let renderer: HtmlRenderer = Arc::new(|_| String::new());

        // Non-loopback 0.0.0.0 fails closed when remote-bind opt-in & token are missing
        let Err(err) = bind_server_host(paths.clone(), "0.0.0.0", 0, Arc::clone(&renderer)).await
        else {
            panic!("expected non-loopback bind without opt-in and token to fail");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("PANYAFORGE_ALLOW_REMOTE_BIND") && msg.contains("PANYAFORGE_TOKEN"),
            "unexpected error message: {msg}"
        );

        // Direct guard matrix verification (no env mutation required)
        let any_v4: IpAddr = "0.0.0.0".parse().unwrap();
        let loopback_v4: IpAddr = "127.0.0.1".parse().unwrap();
        let loopback_v6: IpAddr = "::1".parse().unwrap();
        assert!(validate_remote_bind_guard(any_v4, false, false).is_err());
        assert!(validate_remote_bind_guard(any_v4, true, false).is_err());
        assert!(validate_remote_bind_guard(any_v4, false, true).is_err());
        assert!(validate_remote_bind_guard(any_v4, true, true).is_ok());
        assert!(validate_remote_bind_guard(loopback_v4, false, false).is_ok());
        assert!(validate_remote_bind_guard(loopback_v6, false, false).is_ok());

        // "localhost" resolves to loopback 127.0.0.1 and binds cleanly
        let (addr, _listener, _router) =
            bind_server_host(paths.clone(), "localhost", 0, Arc::clone(&renderer))
                .await
                .unwrap();
        assert!(addr.ip().is_loopback());

        // Invalid host string returns a parse error
        assert!(bind_server_host(paths, "not-a-valid-host", 0, renderer)
            .await
            .is_err());
    }

    fn assert_security_headers(headers: &reqwest::header::HeaderMap, label: &str) {
        assert_eq!(
            headers
                .get("x-content-type-options")
                .and_then(|v| v.to_str().ok()),
            Some("nosniff"),
            "missing x-content-type-options on {label}"
        );
        assert_eq!(
            headers.get("x-frame-options").and_then(|v| v.to_str().ok()),
            Some("DENY"),
            "missing x-frame-options on {label}"
        );
        assert_eq!(
            headers.get("referrer-policy").and_then(|v| v.to_str().ok()),
            Some("no-referrer"),
            "missing referrer-policy on {label}"
        );
        let csp = headers
            .get("content-security-policy")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(
            csp.contains("default-src 'self'") && csp.contains("frame-ancestors 'none'"),
            "unexpected content-security-policy on {label}: {csp:?}"
        );
    }

    #[tokio::test]
    async fn test_security_path_normalization_and_malformed_bearer_rejection() {
        // 1. Path normalization collapses consecutive slashes and trims trailing slashes
        assert_eq!(
            normalize_route_path("//api/bridge/flywheel/run"),
            "/api/bridge/flywheel/run"
        );
        assert_eq!(
            normalize_route_path("///api//bridge///flywheel//run///"),
            "/api/bridge/flywheel/run"
        );
        assert_eq!(
            normalize_route_path("//api/bridge/benchmark"),
            "/api/bridge/benchmark"
        );
        assert_eq!(
            normalize_route_path("/api//bridge///benchmark///"),
            "/api/bridge/benchmark"
        );
        assert_eq!(normalize_route_path("///"), "/");

        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let ro_created = crate::brain::tokens::create_guest_token(
            &paths,
            "sec-norm-ro",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(7),
        )
        .unwrap();
        let rw_created = crate::brain::tokens::create_guest_token(
            &paths,
            "sec-norm-rw",
            vec!["work".to_string()],
            TokenPermission::ReadWrite,
            Some(7),
        )
        .unwrap();

        let ro_ctx = AuthContext::Guest {
            token_id: ro_created.record.id,
            label: ro_created.record.label,
            scopes: ro_created.record.scopes,
            permission: TokenPermission::ReadOnly,
        };
        let rw_ctx = AuthContext::Guest {
            token_id: rw_created.record.id,
            label: rw_created.record.label,
            scopes: rw_created.record.scopes,
            permission: TokenPermission::ReadWrite,
        };

        // 2. Direct authorization checks block double-slash, trailing-slash, and case bypasses
        for (method, path) in [
            (Method::POST, "//api/bridge/flywheel/run"),
            (Method::POST, "///api//bridge///flywheel//run///"),
            (Method::POST, "/API/Bridge/Flywheel/Run"),
            (Method::GET, "//API/Bridge/Flywheel/Run/extra//"),
            (Method::POST, "//api/bridge/benchmark"),
            (Method::POST, "///api//bridge///benchmark///"),
            (Method::POST, "/API/Bridge/Benchmark//"),
            (Method::GET, "//api/brain/tokens"),
            (Method::POST, "//API//Brain/Tokens//123//"),
        ] {
            assert_eq!(
                check_route_authorization(&AuthContext::Master, &method, path)
                    .map_err(|err| err.status),
                Ok(()),
                "Master should be allowed for {method} {path}"
            );
            for (role, ctx) in [("ReadWrite guest", &rw_ctx), ("ReadOnly guest", &ro_ctx)] {
                assert_eq!(
                    check_route_authorization(ctx, &method, path).map_err(|err| err.status),
                    Err(StatusCode::FORBIDDEN),
                    "{role} must be blocked on normalized admin path {method} {path}"
                );
            }
        }

        // Read-only POST allowlist still works on normalized lowercase paths, fails closed on case changes
        assert_eq!(
            check_route_authorization(&ro_ctx, &Method::POST, "//api/rag/query///")
                .map_err(|err| err.status),
            Ok(())
        );
        assert_eq!(
            check_route_authorization(&ro_ctx, &Method::POST, "/API/rag/query")
                .map_err(|err| err.status),
            Err(StatusCode::FORBIDDEN)
        );
        assert_eq!(
            check_route_authorization(&ro_ctx, &Method::GET, "//api/bridge/benchmark/latest")
                .map_err(|err| err.status),
            Ok(())
        );

        // 3. Direct malformed Authorization header checks (empty, Bearer-only, NUL/control, bad scheme)
        for bad in [
            "",
            "   ",
            "\t",
            "Bearer",
            "Bearer ",
            "Bearer   \t",
            "Bearer tok\0en",
            "\0Bearer tok",
            "Bearer\0tok",
            "Bearer tok\r\nen",
            "Bearer tok\x01en",
            "Bearer tok\x7fen",
            "Bearer tok\ten",
            "Bearer tok en",
            "Basic dXNlcjpwYXNz",
            "Token pf_tok_abc",
            "BearerNoSpace",
            "pf_tok_without_scheme",
        ] {
            assert!(
                validate_authorization_header(bad).is_err(),
                "expected malformed Authorization header {bad:?} to be rejected"
            );
        }
        assert!(validate_authorization_header("Bearer pf_tok_valid").is_ok());
        assert!(validate_authorization_header("bearer\tpf_tok_valid").is_ok());
        assert!(validate_authorization_header_value(
            &header::HeaderValue::from_bytes(b"Bearer bad\xfftok").unwrap()
        )
        .is_err());

        // 4. Live HTTP tests via bind_server (bearer_auth_middleware + security_headers_middleware)
        let renderer: HtmlRenderer = Arc::new(|_| String::new());
        let (addr, listener, app) = bind_server(paths, 0, renderer).await.unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        // Malformed / empty Authorization headers must return 401 cleanly (never LocalOpen) + security headers
        for bad_header in [
            "",
            "   ",
            "Bearer",
            "Bearer ",
            "Bearer   \t",
            "Bearer tok\ten",
            "Bearer tok en",
            "Basic dXNlcjpwYXNz",
            "Token pf_tok_abc",
            "pf_tok_without_scheme",
        ] {
            let resp = client
                .get(format!("{base}/api/brain/overview"))
                .header("Authorization", bad_header)
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::UNAUTHORIZED,
                "expected 401 for malformed Authorization header {bad_header:?}"
            );
            assert_eq!(
                resp.headers()
                    .get("www-authenticate")
                    .and_then(|v| v.to_str().ok()),
                Some("Bearer"),
                "expected WWW-Authenticate: Bearer for {bad_header:?}"
            );
            assert_security_headers(resp.headers(), &format!("401 ({bad_header:?})"));
        }

        // Guest tokens hitting double-slash / case-varied admin paths must receive 403 + security headers
        let ro_auth = format!("Bearer {}", ro_created.plaintext_token);
        let rw_auth = format!("Bearer {}", rw_created.plaintext_token);
        for path in [
            "//api/bridge/flywheel/run",
            "//api/bridge/benchmark",
            "/API/Bridge/Flywheel/Run/",
            "/API/Bridge/Benchmark//",
        ] {
            for (role, auth_header) in [("ReadWrite", rw_auth.as_str()), ("ReadOnly", ro_auth.as_str())] {
                let resp = client
                    .post(format!("{base}{path}"))
                    .header("Authorization", auth_header)
                    .send()
                    .await
                    .unwrap();
                assert_eq!(
                    resp.status(),
                    reqwest::StatusCode::FORBIDDEN,
                    "{role} guest must receive 403 for POST {path}"
                );
                assert_security_headers(resp.headers(), &format!("403 {role} POST {path}"));
            }
        }

        // Exempt health endpoint also carries all defensive security headers
        let health_resp = client
            .get(format!("{base}/api/health"))
            .send()
            .await
            .unwrap();
        assert_eq!(health_resp.status(), reqwest::StatusCode::OK);
        assert_security_headers(health_resp.headers(), "200 GET /api/health");

        server.abort();
    }

    #[test]
    fn test_phase40_guest_admin_prefixes_block_privileged_and_keep_catalog_routes() {
        let ro_ctx = AuthContext::Guest {
            token_id: "tok-p40ro0000000".to_string(),
            label: "p40-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let rw_ctx = AuthContext::Guest {
            token_id: "tok-p40rw0000000".to_string(),
            label: "p40-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        for (method, path) in [
            (Method::POST, "/api/deploy/serve"),
            (Method::GET, "/api/deploy/saved"),
            (Method::POST, "/api/finetune/jobs"),
            (Method::GET, "/api/finetune/exports"),
            (Method::POST, "/api/hf/download"),
            (Method::POST, "/api/hf/downloads/dl-1/cancel"),
            (Method::GET, "/api/hf/local"),
            (Method::DELETE, "/api/hf/local/model"),
            (Method::POST, "/api/hf/delete"),
            (Method::POST, "/api/hf/cancel"),
            (Method::POST, "/api/hf/license-check"),
            (Method::POST, "/api/brain/backup"),
            (Method::POST, "/api/brain/ingest"),
            (Method::POST, "/api/brain/ingest-noseknows"),
            (Method::POST, "/api/brain/export-noseknows"),
            (Method::POST, "/api/rag/index"),
            (Method::POST, "/api/graph/build"),
            (Method::POST, "/api/graph/hippo/build"),
            (Method::POST, "/api/graph/hippo/plasticity/train"),
            (Method::POST, "/api/graph/hippo/plasticity/reset"),
            (Method::POST, "/api/code/impact/build"),
            (Method::POST, "/api/bridge/export"),
            (Method::POST, "/api/bridge/export-dataset"),
            (Method::POST, "/api/bridge/export-all"),
            (Method::POST, "/api/bridge/export-mcp-sft"),
            (Method::POST, "/api/bridge/eval"),
            (Method::POST, "/api/bridge/compare"),
            (Method::POST, "/api/bridge/compare-modes"),
            (Method::POST, "/api/bridge/flywheel/run"),
            (Method::POST, "/api/system/update"),
        ] {
            for ctx in [&ro_ctx, &rw_ctx] {
                assert_eq!(
                    check_route_authorization(ctx, &method, path).map_err(|e| e.status),
                    Err(StatusCode::FORBIDDEN),
                    "guest must be blocked on {method} {path}"
                );
            }
            assert_eq!(
                check_route_authorization(&AuthContext::Master, &method, path)
                    .map_err(|e| e.status),
                Ok(()),
                "master must remain allowed on {method} {path}"
            );
        }

        // Intentional read-only guest endpoints remain accessible
        for (method, path) in [
            (Method::GET, "/api/hf/catalog"),
            (Method::GET, "/api/hf/embeddings-catalog"),
            (Method::GET, "/api/graph/hippo/stats"),
            (Method::GET, "/api/graph/hippo/supernodes"),
            (Method::GET, "/api/graph/hippo/plasticity"),
            (Method::GET, "/api/system/version"),
            (Method::POST, "/api/rag/prospective"),
            (Method::POST, "/api/graph/hippo/query"),
            (Method::POST, "/api/graph/hippo/conductance"),
            (Method::POST, "/api/graph/hippo/predict-links"),
            (Method::POST, "/api/graph/hippo/wave2"),
            (Method::POST, "/api/code/impact/blast-radius"),
            (Method::POST, "/api/code/impact/hotspots"),
            (Method::POST, "/api/code/impact/recommend-tests"),
            (Method::POST, "/api/code/impact/trace"),
        ] {
            for ctx in [&ro_ctx, &rw_ctx] {
                assert_eq!(
                    check_route_authorization(ctx, &method, path).map_err(|e| e.status),
                    Ok(()),
                    "guest must remain allowed on {method} {path}"
                );
            }
        }
    }

    #[tokio::test]
    async fn test_system_version_endpoint_offline_graceful_fallback() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Bind and immediately drop a loopback port to simulate offline GitHub API.
        let closed_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_addr = closed_listener.local_addr().unwrap();
        drop(closed_listener);

        let updater = UpdateManager::for_test(
            brand::VERSION,
            format!("http://{closed_addr}/releases/latest"),
            format!("http://{closed_addr}/download"),
        );
        let state = Arc::new(AppState::with_updater(paths, updater));
        let renderer: HtmlRenderer = Arc::new(|_| String::new());
        let app = build_router(state, renderer);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let resp = reqwest::Client::new()
            .get(format!("http://{addr}/api/system/version"))
            .send()
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::OK,
            "GET /api/system/version must never fail page load when offline"
        );
        let body: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(body["current_version"], brand::VERSION);
        assert_eq!(body["update_available"], false);
        assert_eq!(body["offline"], true);
        assert!(body["release_url"]
            .as_str()
            .is_some_and(|u| u.starts_with("https://github.com/Boom-Vitt/panyaforge/")));
        assert!(body.get("release_notes").is_some());
        assert!(body.get("asset_name").is_some());
        assert!(body.get("can_self_update").is_some());

        server.abort();
    }

    #[tokio::test]
    async fn test_system_update_rejects_guest_tokens_with_403() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let ro_created = crate::brain::tokens::create_guest_token(
            &paths,
            "updater-guest-ro",
            vec!["default".to_string()],
            TokenPermission::ReadOnly,
            Some(7),
        )
        .unwrap();
        let rw_created = crate::brain::tokens::create_guest_token(
            &paths,
            "updater-guest-rw",
            vec!["default".to_string()],
            TokenPermission::ReadWrite,
            Some(7),
        )
        .unwrap();

        // Direct handler guard must also reject Guest tokens with 403 (defense in depth).
        let state = Arc::new(AppState::new(paths.clone()));
        for perm in [TokenPermission::ReadOnly, TokenPermission::ReadWrite] {
            let guest_ext = Some(Extension(AuthContext::Guest {
                token_id: "tok-direct".to_string(),
                label: "direct".to_string(),
                scopes: vec!["default".to_string()],
                permission: perm,
            }));
            let res = system_update_handler(State(Arc::clone(&state)), guest_ext).await;
            assert_eq!(
                res.map(|_| ()).map_err(|e| e.status),
                Err(StatusCode::FORBIDDEN),
                "direct handler must reject Guest token ({perm:?}) with 403"
            );
        }

        // Full HTTP middleware + route stack must reject both RO and RW guest tokens with 403.
        let renderer: HtmlRenderer = Arc::new(|_| String::new());
        let (addr, listener, app) = bind_server(paths, 0, renderer).await.unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        for (role, token) in [
            ("ReadOnly guest", &ro_created.plaintext_token),
            ("ReadWrite guest", &rw_created.plaintext_token),
        ] {
            let resp = client
                .post(format!("http://{addr}/api/system/update"))
                .header(header::AUTHORIZATION, format!("Bearer {token}"))
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::FORBIDDEN,
                "{role} must receive 403 on POST /api/system/update"
            );
        }

        server.abort();
    }

    #[test]
    fn test_check_host_guard_and_health_store_omission() {
        // Duplicate Host headers are ALWAYS rejected, even in authenticated remote-bind mode
        let mut dup_headers = header::HeaderMap::new();
        dup_headers.append(header::HOST, header::HeaderValue::from_static("127.0.0.1:7860"));
        dup_headers.append(header::HOST, header::HeaderValue::from_static("localhost:7860"));
        assert_eq!(
            check_host_guard(&dup_headers, None, false).unwrap_err().status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            check_host_guard(&dup_headers, None, true).unwrap_err().status,
            StatusCode::FORBIDDEN
        );

        // Non-loopback Host header and HTTP/2 :authority are rejected when remote bind is disabled
        let mut evil_headers = header::HeaderMap::new();
        evil_headers.insert(header::HOST, header::HeaderValue::from_static("rebind.evil.com:7860"));
        assert_eq!(
            check_host_guard(&evil_headers, None, false).unwrap_err().status,
            StatusCode::FORBIDDEN
        );
        let empty_headers = header::HeaderMap::new();
        assert_eq!(
            check_host_guard(&empty_headers, Some("rebind.evil.com:7860"), false)
                .unwrap_err()
                .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            check_host_guard(&empty_headers, Some("localhost.evil.com"), false)
                .unwrap_err()
                .status,
            StatusCode::FORBIDDEN
        );

        // Authenticated remote bind mode allows a single non-loopback Host / :authority
        assert!(check_host_guard(&evil_headers, Some("rebind.evil.com:7860"), true).is_ok());

        // Loopback Host / :authority is always allowed
        let mut local_headers = header::HeaderMap::new();
        local_headers.insert(header::HOST, header::HeaderValue::from_static("[::1]:7860"));
        assert!(check_host_guard(&local_headers, Some("localhost:7860"), false).is_ok());

        // /api/health omits local store path when master token auth is enabled
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        let open_health = build_health_payload(&paths, false);
        assert!(open_health.get("store").and_then(|v| v.as_str()).is_some());
        let protected_health = build_health_payload(&paths, true);
        assert!(protected_health.get("store").is_none());
        assert_eq!(protected_health["ok"], true);
    }

    #[tokio::test]
    async fn test_dns_rebinding_host_guard_on_brain_memories_and_mcp() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let renderer: HtmlRenderer = Arc::new(|_| String::new());
        let (addr, listener, app) = bind_server(paths, 0, renderer).await.unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");
        let mcp_init = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "sec-test", "version": "1.0" }
            }
        });

        // Loopback requests succeed on GET /api/brain/memories, GET /mcp/info, and POST /mcp
        assert_eq!(
            client
                .get(format!("{base}/api/brain/memories"))
                .send()
                .await
                .unwrap()
                .status(),
            reqwest::StatusCode::OK
        );
        assert_eq!(
            client
                .get(format!("{base}/mcp/info"))
                .send()
                .await
                .unwrap()
                .status(),
            reqwest::StatusCode::OK
        );
        assert_eq!(
            client
                .post(format!("{base}/mcp"))
                .json(&mcp_init)
                .send()
                .await
                .unwrap()
                .status(),
            reqwest::StatusCode::OK
        );

        // DNS rebinding Host headers are blocked with 403 on GET /api/brain/memories, GET /mcp/info, and POST /mcp
        for evil_host in ["rebind.evil.com:7860", "localhost.evil.com:7860", "127.0.0.1.evil.com"] {
            let resp = client
                .get(format!("{base}/api/brain/memories"))
                .header("Host", evil_host)
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::FORBIDDEN,
                "expected 403 on GET /api/brain/memories for Host {evil_host}"
            );

            let resp = client
                .get(format!("{base}/mcp/info"))
                .header("Host", evil_host)
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::FORBIDDEN,
                "expected 403 on GET /mcp/info for Host {evil_host}"
            );

            let resp = client
                .post(format!("{base}/mcp"))
                .header("Host", evil_host)
                .json(&mcp_init)
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::FORBIDDEN,
                "expected 403 on POST /mcp for Host {evil_host}"
            );
        }

        server.abort();
    }

    #[tokio::test]
    async fn test_guest_readwrite_rejected_on_routes_data_and_mcp_admin_endpoints() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let rw_created = crate::brain::tokens::create_guest_token(
            &paths,
            "rw-data-sec",
            vec!["work".to_string()],
            TokenPermission::ReadWrite,
            Some(7),
        )
        .unwrap();
        let rw_auth = format!("Bearer {}", rw_created.plaintext_token);

        let renderer: HtmlRenderer = Arc::new(|_| String::new());
        let (addr, listener, app) = bind_server(paths, 0, renderer).await.unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        for get_path in [
            "/api/overview",
            "/api/media/attachments",
            "/api/preprocess/report",
            "/api/preprocess/turn-kinds",
            "/api/postprocess/report",
            "/api/mcp/clients",
            "/api/brain/api-settings",
        ] {
            let resp = client
                .get(format!("{base}{get_path}"))
                .header("Authorization", rw_auth.as_str())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::FORBIDDEN,
                "ReadWrite guest must be rejected with 403 on GET {get_path}"
            );
        }

        for post_path in [
            "/api/collect",
            "/api/import",
            "/api/ocr",
            "/api/asr",
            "/api/media/attachments",
            "/api/preprocess",
            "/api/postprocess",
            "/api/postprocess/preview-template",
            "/api/postprocess/eval",
            "/api/postprocess/model-card",
            "/api/postprocess/inspect-checkpoint",
            "/api/mcp/install",
            "/api/brain/api-settings",
            "/api/brain/learn",
            "/api/corpus/plan",
            "/api/corpus/import-ocr",
        ] {
            let resp = client
                .post(format!("{base}{post_path}"))
                .header("Authorization", rw_auth.as_str())
                .json(&json!({}))
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::FORBIDDEN,
                "ReadWrite guest must be rejected with 403 on POST {post_path}"
            );
        }

        server.abort();
    }
}
