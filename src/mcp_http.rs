//! Streamable HTTP MCP transport (`2025-03-26` & `2024-11-05` compatible) for PanyaForge.
//!
//! Exposes `/mcp` and `/mcp/info` over Axum 0.7 supporting:
//! - `POST /mcp`: JSON-RPC 2.0 single and batch requests (up to 32), delegated to
//!   [`crate::mcp::handle_request_with_auth`] on Tokio's blocking pool with non-interactive browser handling.
//!   Defaults to `application/json` and streams `text/event-stream` when requested via `Accept`.
//! - `GET /mcp`: Server-Sent Events (`text/event-stream`) notification stream with initial
//!   `endpoint` / `ready` events and periodic keep-alive comments.
//! - `DELETE /mcp`: explicit session termination via `Mcp-Session-Id`.
//! - `OPTIONS /mcp`: CORS preflight for validated localhost origins.
//! - `GET /mcp/info`: JSON discovery metadata, active session count, and live operational metrics.
//!
//! Enforces strict localhost / missing `Origin` validation and optional Scoped Bearer Auth
//! (`Authorization: Bearer ...`) on all `/mcp` methods to prevent DNS rebinding, cross-origin
//! CSRF, and cross-token session hijacking while keeping localhost open mode backward compatible.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::State;
use axum::http::header::{self, HeaderName, HeaderValue};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::sync::{broadcast, RwLock};
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::StreamExt as _;
use uuid::Uuid;

use crate::brain::tokens::{
    authenticate_request, master_token_from_env, record_token_usage, AuthContext,
};
use crate::config::StorePaths;
use crate::server::is_allowed_localhost_origin;

/// Canonical lowercase HTTP header name for MCP session identifiers (`Mcp-Session-Id`).
pub const MCP_SESSION_ID_HEADER: &str = "mcp-session-id";

/// Canonical lowercase HTTP header name for negotiated MCP protocol version (`MCP-Protocol-Version`).
pub const MCP_PROTOCOL_VERSION_HEADER: &str = "mcp-protocol-version";

const DEFAULT_HTTP_PROTOCOL_VERSION: &str = "2025-03-26";
const CORS_ALLOW_METHODS: &str = "GET, POST, DELETE, OPTIONS";
const CORS_ALLOW_HEADERS: &str =
    "Content-Type, Accept, Authorization, Mcp-Session-Id, MCP-Protocol-Version";
const CORS_EXPOSE_HEADERS: &str = "Mcp-Session-Id, MCP-Protocol-Version";
const MAX_SESSIONS: usize = 256;
const SESSION_IDLE_TTL: Duration = Duration::from_secs(24 * 60 * 60);
const MAX_BATCH_SIZE: usize = 32;
const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;
const BROADCAST_CAPACITY: usize = 128;
const MAX_HEADER_LEN: usize = 128;
const SSE_KEEP_ALIVE_SECS: u64 = 15;

const ERR_PARSE_ERROR: i64 = -32700;
const ERR_INVALID_REQUEST: i64 = -32600;
const ERR_INVALID_PARAMS: i64 = -32602;
const ERR_INTERNAL_ERROR: i64 = -32603;
const ERR_UNAUTHORIZED: i64 = -32001;

static SESSION_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_session_seq() -> u64 {
    SESSION_SEQ.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug, Clone)]
struct McpSession {
    protocol_version: String,
    last_seen: Instant,
    last_seq: u64,
    opened_once: bool,
    auth: AuthContext,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SessionLookup {
    Found {
        protocol_version: String,
        opened_once: bool,
    },
    NotFound,
    AuthMismatch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionRemoval {
    Removed,
    NotFound,
    AuthMismatch,
}

/// Shared state for the Streamable HTTP MCP transport.
#[derive(Clone)]
pub struct McpHttpState {
    pub paths: StorePaths,
    sessions: Arc<RwLock<HashMap<String, McpSession>>>,
    tx: broadcast::Sender<String>,
    total_requests: Arc<AtomicU64>,
    total_tool_calls: Arc<AtomicU64>,
    total_resource_reads: Arc<AtomicU64>,
    total_prompt_gets: Arc<AtomicU64>,
    total_errors: Arc<AtomicU64>,
}

impl McpHttpState {
    pub fn new(paths: StorePaths) -> Self {
        let (tx, _rx) = broadcast::channel(BROADCAST_CAPACITY);
        Self {
            paths,
            sessions: Arc::new(RwLock::new(HashMap::new())),
            tx,
            total_requests: Arc::new(AtomicU64::new(0)),
            total_tool_calls: Arc::new(AtomicU64::new(0)),
            total_resource_reads: Arc::new(AtomicU64::new(0)),
            total_prompt_gets: Arc::new(AtomicU64::new(0)),
            total_errors: Arc::new(AtomicU64::new(0)),
        }
    }

    fn record_call(&self, method: Option<&str>, is_error: bool) {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        match method {
            Some("tools/call") => {
                self.total_tool_calls.fetch_add(1, Ordering::Relaxed);
            }
            Some("resources/read") => {
                self.total_resource_reads.fetch_add(1, Ordering::Relaxed);
            }
            Some("prompts/get") => {
                self.total_prompt_gets.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
        if is_error {
            self.total_errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn metrics_json(&self) -> Value {
        json!({
            "totalRequests": self.total_requests.load(Ordering::Relaxed),
            "totalToolCalls": self.total_tool_calls.load(Ordering::Relaxed),
            "totalResourceReads": self.total_resource_reads.load(Ordering::Relaxed),
            "totalPromptGets": self.total_prompt_gets.load(Ordering::Relaxed),
            "totalErrors": self.total_errors.load(Ordering::Relaxed),
        })
    }

    /// Broadcast a serialized JSON-RPC notification payload to all active `GET /mcp` SSE streams.
    pub fn notify(&self, message: String) {
        let _ = self.tx.send(message);
    }

    fn evict_expired_in_map(
        sessions: &mut HashMap<String, McpSession>,
        now: Instant,
        max_idle: Duration,
    ) -> usize {
        let before = sessions.len();
        sessions.retain(|_, session| now.saturating_duration_since(session.last_seen) < max_idle);
        before.saturating_sub(sessions.len())
    }

    /// Evict MCP sessions that have been idle for at least `max_idle`, returning the count removed.
    pub async fn evict_expired_sessions(&self, max_idle: Duration) -> usize {
        let mut sessions = self.sessions.write().await;
        Self::evict_expired_in_map(&mut sessions, Instant::now(), max_idle)
    }

    async fn create_session(
        &self,
        protocol_version: String,
        opened_once: bool,
        auth: AuthContext,
    ) -> String {
        let session_id = Uuid::new_v4().to_string();
        let now = Instant::now();
        let seq = next_session_seq();
        let mut sessions = self.sessions.write().await;

        Self::evict_expired_in_map(&mut sessions, now, SESSION_IDLE_TTL);

        while sessions.len() >= MAX_SESSIONS {
            if let Some(oldest_key) = sessions
                .iter()
                .min_by_key(|(_, session)| (session.last_seen, session.last_seq))
                .map(|(k, _)| k.clone())
            {
                sessions.remove(&oldest_key);
            } else {
                break;
            }
        }

        sessions.insert(
            session_id.clone(),
            McpSession {
                protocol_version,
                last_seen: now,
                last_seq: seq,
                opened_once,
                auth,
            },
        );
        session_id
    }

    async fn touch_session(&self, session_id: &str, auth: &AuthContext) -> SessionLookup {
        let mut sessions = self.sessions.write().await;
        let now = Instant::now();
        if sessions
            .get(session_id)
            .is_some_and(|s| now.saturating_duration_since(s.last_seen) >= SESSION_IDLE_TTL)
        {
            sessions.remove(session_id);
            return SessionLookup::NotFound;
        }
        let Some(session) = sessions.get_mut(session_id) else {
            return SessionLookup::NotFound;
        };
        if session.auth != *auth {
            return SessionLookup::AuthMismatch;
        }
        session.last_seen = now;
        session.last_seq = next_session_seq();
        SessionLookup::Found {
            protocol_version: session.protocol_version.clone(),
            opened_once: session.opened_once,
        }
    }

    async fn update_session_opened(
        &self,
        session_id: &str,
        opened_once: bool,
        auth: &AuthContext,
    ) {
        let mut sessions = self.sessions.write().await;
        if let Some(session) = sessions.get_mut(session_id) {
            if session.auth == *auth {
                session.opened_once = opened_once;
                session.last_seen = Instant::now();
                session.last_seq = next_session_seq();
            }
        }
    }

    async fn remove_session(&self, session_id: &str, auth: &AuthContext) -> SessionRemoval {
        let mut sessions = self.sessions.write().await;
        let now = Instant::now();
        let Some(session) = sessions.get(session_id) else {
            return SessionRemoval::NotFound;
        };
        if now.saturating_duration_since(session.last_seen) >= SESSION_IDLE_TTL {
            sessions.remove(session_id);
            return SessionRemoval::NotFound;
        }
        if session.auth != *auth {
            return SessionRemoval::AuthMismatch;
        }
        sessions.remove(session_id);
        SessionRemoval::Removed
    }

    async fn active_session_count(&self) -> usize {
        let now = Instant::now();
        self.sessions
            .read()
            .await
            .values()
            .filter(|session| now.saturating_duration_since(session.last_seen) < SESSION_IDLE_TTL)
            .count()
    }
}

/// Build an Axum 0.7 [`Router`] mounting the Streamable HTTP MCP endpoints at `/mcp` and `/mcp/info`.
pub fn mcp_router(state: McpHttpState) -> Router {
    Router::new()
        .route(
            "/mcp",
            post(handle_mcp_post)
                .get(handle_mcp_get)
                .delete(handle_mcp_delete)
                .options(handle_mcp_options),
        )
        .route("/mcp/info", get(handle_mcp_info))
        .with_state(state)
}

fn is_valid_header_token(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_HEADER_LEN
        && value.bytes().all(|b| b.is_ascii_graphic())
}

fn is_valid_session_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_HEADER_LEN
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn parse_header_token(headers: &HeaderMap, name: &str) -> Result<Option<String>, &'static str> {
    let Some(raw) = headers.get(name) else {
        return Ok(None);
    };
    let s = raw.to_str().map_err(|_| "header must be valid ASCII")?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if !is_valid_header_token(trimmed) {
        return Err("header contains invalid characters or exceeds maximum length");
    }
    Ok(Some(trimmed.to_string()))
}

fn parse_session_id(headers: &HeaderMap) -> Result<Option<String>, &'static str> {
    let mut values = headers.get_all(MCP_SESSION_ID_HEADER).iter();
    let Some(raw) = values.next() else {
        return Ok(None);
    };
    if values.next().is_some() {
        return Err("multiple session id headers are not allowed");
    }
    let s = raw.to_str().map_err(|_| "header must be valid ASCII")?;
    if !is_valid_session_id(s) {
        return Err("session id must be 1-128 ASCII alphanumeric, '-' or '_' characters");
    }
    Ok(Some(s.to_string()))
}

fn is_allowed_mcp_origin(origin: &str) -> bool {
    if origin.bytes().any(|b| b.is_ascii_control()) {
        return false;
    }
    let trimmed = origin.trim();
    if trimmed.is_empty() {
        return false;
    }
    if is_allowed_localhost_origin(trimmed) {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("https://") {
        let as_http = format!("http://{rest}");
        return is_allowed_localhost_origin(&as_http);
    }
    false
}

fn check_origin(headers: &HeaderMap) -> Result<Option<HeaderValue>, Response> {
    let mut origins = headers.get_all(header::ORIGIN).iter();
    let Some(origin_val) = origins.next() else {
        return Ok(None);
    };
    if origins.next().is_some() {
        return Err((
            StatusCode::FORBIDDEN,
            Json(jsonrpc_error_value(
                Value::Null,
                ERR_INVALID_REQUEST,
                "Forbidden cross-origin request; multiple Origin headers are not permitted",
            )),
        )
            .into_response());
    }
    let allowed_origin = origin_val
        .to_str()
        .ok()
        .filter(|origin| !origin.bytes().any(|b| b.is_ascii_control()))
        .map(str::trim)
        .filter(|origin| is_allowed_mcp_origin(origin))
        .and_then(|origin| HeaderValue::from_str(origin).ok());

    if let Some(val) = allowed_origin {
        Ok(Some(val))
    } else {
        Err((
            StatusCode::FORBIDDEN,
            Json(jsonrpc_error_value(
                Value::Null,
                ERR_INVALID_REQUEST,
                "Forbidden cross-origin request; only localhost origins are permitted",
            )),
        )
            .into_response())
    }
}

fn attach_cors_headers(
    response: &mut Response,
    allowed_origin: Option<&HeaderValue>,
    include_preflight: bool,
) {
    if allowed_origin.is_none() && !include_preflight {
        return;
    }
    let headers = response.headers_mut();
    if let Some(origin) = allowed_origin {
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin.clone());
        headers.insert(header::VARY, HeaderValue::from_static("Origin"));
    }
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static(CORS_ALLOW_METHODS),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static(CORS_ALLOW_HEADERS),
    );
    headers.insert(
        header::ACCESS_CONTROL_EXPOSE_HEADERS,
        HeaderValue::from_static(CORS_EXPOSE_HEADERS),
    );
}

fn prefers_sse_response(headers: &HeaderMap) -> bool {
    let mut sse_q: Option<f32> = None;
    let mut json_q: Option<f32> = None;
    let mut wildcard_q: Option<f32> = None;

    for raw in headers.get_all(header::ACCEPT) {
        let Ok(value) = raw.to_str() else {
            continue;
        };
        for part in value.split(',') {
            let mut segments = part.split(';');
            let Some(media_type) = segments.next().map(|s| s.trim().to_ascii_lowercase()) else {
                continue;
            };
            if !matches!(
                media_type.as_str(),
                "text/event-stream" | "application/json" | "*/*" | "application/*"
            ) {
                continue;
            }
            let mut q: f32 = 1.0;
            for param in segments {
                let Some((k, v)) = param.split_once('=') else {
                    continue;
                };
                if !k.trim().eq_ignore_ascii_case("q") {
                    continue;
                }
                if let Some(parsed) = v.trim().parse::<f32>().ok().filter(|n| n.is_finite()) {
                    q = parsed.clamp(0.0, 1.0);
                }
            }
            match media_type.as_str() {
                "text/event-stream" => sse_q = Some(sse_q.map_or(q, |prev| prev.max(q))),
                "application/json" => json_q = Some(json_q.map_or(q, |prev| prev.max(q))),
                _ => wildcard_q = Some(wildcard_q.map_or(q, |prev| prev.max(q))),
            }
        }
    }

    match (sse_q, json_q) {
        (Some(s), Some(j)) => s > 0.0 && s > j,
        (Some(s), None) => s > 0.0 && s >= wildcard_q.unwrap_or(0.0),
        (None, _) => false,
    }
}

fn sse_jsonrpc_response(body_value: &Value) -> Response {
    let payload = format!("event: message\ndata: {body_value}\n\n");
    let mut resp = (StatusCode::OK, payload).into_response();
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp
}

fn jsonrpc_error_value(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into(),
        }
    })
}

fn attach_mcp_headers(response: &mut Response, session_id: Option<&str>, protocol_version: &str) {
    let headers = response.headers_mut();
    if let Some(val) = session_id.and_then(|sid| HeaderValue::from_str(sid).ok()) {
        headers.insert(HeaderName::from_static(MCP_SESSION_ID_HEADER), val);
    }
    let proto_val = HeaderValue::from_str(protocol_version)
        .unwrap_or_else(|_| HeaderValue::from_static(DEFAULT_HTTP_PROTOCOL_VERSION));
    headers.insert(
        HeaderName::from_static(MCP_PROTOCOL_VERSION_HEADER),
        proto_val,
    );
}

fn jsonrpc_error_response(
    status: StatusCode,
    code: i64,
    message: impl Into<String>,
    session_id: Option<&str>,
    protocol_version: &str,
) -> Response {
    let mut resp = (status, Json(jsonrpc_error_value(Value::Null, code, message))).into_response();
    attach_mcp_headers(&mut resp, session_id, protocol_version);
    resp
}

fn unauthorized_response(message: impl Into<String>, protocol_version: &str) -> Response {
    let redacted = crate::redact::redact(&message.into());
    let mut resp = (
        StatusCode::UNAUTHORIZED,
        Json(jsonrpc_error_value(Value::Null, ERR_UNAUTHORIZED, redacted)),
    )
        .into_response();
    resp.headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    attach_mcp_headers(&mut resp, None, protocol_version);
    resp
}

fn session_auth_mismatch_response(protocol_version: &str) -> Response {
    jsonrpc_error_response(
        StatusCode::FORBIDDEN,
        ERR_UNAUTHORIZED,
        "Forbidden: MCP session is bound to a different authentication context",
        None,
        protocol_version,
    )
}

async fn authenticate_http_request(
    paths: &StorePaths,
    headers: &HeaderMap,
    protocol_version: &str,
) -> Result<AuthContext, Response> {
    let mut auth_values = headers.get_all(header::AUTHORIZATION).iter();
    let auth_header = match auth_values.next() {
        None => None,
        Some(raw) => {
            if auth_values.next().is_some() {
                return Err(unauthorized_response(
                    "Unauthorized: multiple Authorization headers are not allowed",
                    protocol_version,
                ));
            }
            match raw.to_str() {
                Ok(s) => Some(s.to_string()),
                Err(_) => {
                    return Err(unauthorized_response(
                        "Unauthorized: Authorization header must be valid ASCII",
                        protocol_version,
                    ));
                }
            }
        }
    };

    let paths_clone = paths.clone();
    let auth_res = tokio::task::spawn_blocking(move || {
        let auth = authenticate_request(&paths_clone, auth_header.as_deref(), false)?;
        if let AuthContext::Guest { token_id, .. } = &auth {
            let _ = record_token_usage(&paths_clone, token_id);
        }
        Ok::<AuthContext, anyhow::Error>(auth)
    })
    .await;

    match auth_res {
        Ok(Ok(auth)) => Ok(auth),
        Ok(Err(err)) => Err(unauthorized_response(
            format!("Unauthorized: {err}"),
            protocol_version,
        )),
        Err(_) => Err(unauthorized_response(
            "Unauthorized: authentication check failed",
            protocol_version,
        )),
    }
}

fn is_initialize_request(val: &Value) -> bool {
    val.as_object().is_some_and(|obj| {
        obj.contains_key("id") && obj.get("method").and_then(Value::as_str) == Some("initialize")
    })
}

fn is_valid_mcp_log_level(level: &str) -> bool {
    matches!(
        level.to_ascii_lowercase().as_str(),
        "debug"
            | "info"
            | "notice"
            | "warning"
            | "error"
            | "critical"
            | "alert"
            | "emergency"
    )
}

fn handle_logging_set_level(
    id: Value,
    obj: &serde_json::Map<String, Value>,
) -> (Value, bool) {
    let level = match obj.get("params") {
        Some(Value::Object(params)) => params.get("level").and_then(Value::as_str),
        Some(_) => {
            return (
                jsonrpc_error_value(
                    id,
                    ERR_INVALID_PARAMS,
                    "Invalid params: params must be a JSON object",
                ),
                true,
            );
        }
        None => None,
    };

    if level.is_some_and(is_valid_mcp_log_level) {
        (
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {}
            }),
            false,
        )
    } else {
        (
            jsonrpc_error_value(
                id,
                ERR_INVALID_PARAMS,
                "Invalid params: 'level' must be one of debug, info, notice, warning, error, critical, alert, emergency",
            ),
            true,
        )
    }
}

async fn handle_mcp_info(State(state): State<McpHttpState>, headers: HeaderMap) -> Response {
    let allowed_origin = match check_origin(&headers) {
        Ok(origin) => origin,
        Err(resp) => return resp,
    };

    let auth_required = master_token_from_env().is_some();
    let telemetry_authorized = if auth_required {
        matches!(
            authenticate_http_request(&state.paths, &headers, DEFAULT_HTTP_PROTOCOL_VERSION).await,
            Ok(AuthContext::Master | AuthContext::Guest { .. })
        )
    } else {
        true
    };
    let active_sessions = if telemetry_authorized {
        json!(state.active_session_count().await)
    } else {
        Value::Null
    };
    let metrics = if telemetry_authorized {
        state.metrics_json()
    } else {
        Value::Null
    };
    let tools_count = crate::mcp::tools_list().as_array().map_or(0, Vec::len);
    let resources_count = crate::mcp_resources::resources_list()
        .get("resources")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let prompts_count = crate::mcp_prompts::prompts_list()
        .get("prompts")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);

    let mut resp = (
        StatusCode::OK,
        Json(json!({
            "server": "panyaforge",
            "version": env!("CARGO_PKG_VERSION"),
            "endpoint": "/mcp",
            "transports": ["streamable-http", "sse"],
            "supportedProtocolVersions": ["2025-03-26", "2024-11-05"],
            "activeSessions": active_sessions,
            "toolsCount": tools_count,
            "resourcesCount": resources_count,
            "promptsCount": prompts_count,
            "auth_required": auth_required,
            "hippo_v5_dual_graph": true,
            "prospective_prefetch": true,
            "metrics": metrics,
            "capabilities": [
                "tools",
                "resources",
                "prompts",
                "second_brain",
                "hybrid_rag",
                "graphrag",
                "data_factory",
                "scoped_guest_tokens"
            ]
        })),
    )
        .into_response();
    attach_cors_headers(&mut resp, allowed_origin.as_ref(), false);
    resp
}

async fn handle_mcp_options(headers: HeaderMap) -> Response {
    let allowed_origin = match check_origin(&headers) {
        Ok(origin) => origin,
        Err(resp) => return resp,
    };

    let mut resp = StatusCode::NO_CONTENT.into_response();
    attach_cors_headers(&mut resp, allowed_origin.as_ref(), true);
    resp
}

async fn handle_mcp_post(
    State(state): State<McpHttpState>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let allowed_origin = match check_origin(&headers) {
        Ok(origin) => origin,
        Err(resp) => return resp,
    };

    let mut resp = handle_mcp_post_inner(state, headers, body).await;
    attach_cors_headers(&mut resp, allowed_origin.as_ref(), false);
    resp
}

async fn handle_mcp_post_inner(
    state: McpHttpState,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let wants_sse = prefers_sse_response(&headers);

    let header_proto = parse_header_token(&headers, MCP_PROTOCOL_VERSION_HEADER)
        .ok()
        .flatten()
        .unwrap_or_else(|| DEFAULT_HTTP_PROTOCOL_VERSION.to_string());

    let auth = match authenticate_http_request(&state.paths, &headers, &header_proto).await {
        Ok(ctx) => ctx,
        Err(resp) => {
            state.record_call(None, true);
            return resp;
        }
    };

    let incoming_session_id = match parse_session_id(&headers) {
        Ok(sid) => sid,
        Err(err) => {
            state.record_call(None, true);
            return jsonrpc_error_response(
                StatusCode::BAD_REQUEST,
                ERR_INVALID_REQUEST,
                format!("Invalid {MCP_SESSION_ID_HEADER} header: {err}"),
                None,
                &header_proto,
            );
        }
    };

    if headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<usize>().ok())
        .is_some_and(|len| len > MAX_BODY_BYTES)
    {
        state.record_call(None, true);
        return jsonrpc_error_response(
            StatusCode::BAD_REQUEST,
            ERR_PARSE_ERROR,
            format!("Parse error: request body exceeds maximum size of {MAX_BODY_BYTES} bytes"),
            incoming_session_id.as_deref(),
            &header_proto,
        );
    }

    let bytes = match axum::body::to_bytes(body, MAX_BODY_BYTES).await {
        Ok(bytes) => bytes,
        Err(_) => {
            state.record_call(None, true);
            return jsonrpc_error_response(
                StatusCode::BAD_REQUEST,
                ERR_PARSE_ERROR,
                format!(
                    "Parse error: request body exceeds maximum size of {MAX_BODY_BYTES} bytes or could not be read"
                ),
                incoming_session_id.as_deref(),
                &header_proto,
            );
        }
    };

    let parsed: Value = match serde_json::from_slice(&bytes) {
        Ok(val) => val,
        Err(err) => {
            state.record_call(None, true);
            return jsonrpc_error_response(
                StatusCode::BAD_REQUEST,
                ERR_PARSE_ERROR,
                format!("Parse error: invalid JSON ({err})"),
                incoming_session_id.as_deref(),
                &header_proto,
            );
        }
    };

    let (is_batch, items) = match parsed {
        Value::Object(_) => (false, vec![parsed]),
        Value::Array(arr) => {
            if arr.is_empty() {
                state.record_call(None, true);
                return jsonrpc_error_response(
                    StatusCode::OK,
                    ERR_INVALID_REQUEST,
                    "Invalid Request: empty batch",
                    incoming_session_id.as_deref(),
                    &header_proto,
                );
            }
            if arr.len() > MAX_BATCH_SIZE {
                state.record_call(None, true);
                return jsonrpc_error_response(
                    StatusCode::BAD_REQUEST,
                    ERR_INVALID_REQUEST,
                    format!(
                        "Invalid Request: batch size {} exceeds maximum of {MAX_BATCH_SIZE} requests",
                        arr.len()
                    ),
                    incoming_session_id.as_deref(),
                    &header_proto,
                );
            }
            (true, arr)
        }
        _ => {
            state.record_call(None, true);
            return jsonrpc_error_response(
                StatusCode::BAD_REQUEST,
                ERR_INVALID_REQUEST,
                "Invalid Request: JSON-RPC payload must be an object or non-empty array",
                incoming_session_id.as_deref(),
                &header_proto,
            );
        }
    };

    let has_initialize = items.iter().any(is_initialize_request);

    let (validated_session_id, mut protocol_version, mut opened_once) =
        if let Some(ref sid) = incoming_session_id {
            match state.touch_session(sid, &auth).await {
                SessionLookup::Found {
                    protocol_version: sess_proto,
                    opened_once: sess_opened,
                } => (Some(sid.clone()), sess_proto, sess_opened),
                SessionLookup::AuthMismatch => {
                    state.record_call(None, true);
                    return session_auth_mismatch_response(&header_proto);
                }
                SessionLookup::NotFound if has_initialize => (None, header_proto, false),
                SessionLookup::NotFound => {
                    state.record_call(None, true);
                    return jsonrpc_error_response(
                        StatusCode::NOT_FOUND,
                        ERR_INVALID_REQUEST,
                        "MCP session not found or terminated",
                        None,
                        &header_proto,
                    );
                }
            }
        } else {
            (None, header_proto, false)
        };

    let blocking_state = state.clone();
    let request_auth = auth.clone();
    let blocking = tokio::task::spawn_blocking(move || {
        let mut responses = Vec::with_capacity(items.len());
        let mut initialized_ok = false;
        let mut negotiated_protocol: Option<String> = None;
        let mut on_show = |should_open: bool| {
            if should_open {
                Ok(
                    "HTTP MCP transport is non-interactive; open the local PanyaForge dashboard URL in your browser."
                        .to_string(),
                )
            } else {
                Ok(String::new())
            }
        };

        for item in &items {
            let Some(obj) = item.as_object() else {
                blocking_state.record_call(None, true);
                responses.push(jsonrpc_error_value(
                    Value::Null,
                    ERR_INVALID_REQUEST,
                    "Invalid Request: batch element must be a JSON object",
                ));
                continue;
            };

            // Client-sent JSON-RPC response (result/error without method): acknowledge with 202.
            if !obj.contains_key("method")
                && (obj.contains_key("result") || obj.contains_key("error"))
            {
                continue;
            }

            let method = obj.get("method").and_then(Value::as_str);

            // Standard MCP notifications (e.g. notifications/initialized, notifications/cancelled,
            // notifications/roots/list_changed) omit `id` and return 202 Accepted without bumping errors.
            if !obj.contains_key("id") {
                if method.is_some_and(|m| !m.trim().is_empty()) {
                    continue;
                }
                blocking_state.record_call(None, true);
                responses.push(jsonrpc_error_value(
                    Value::Null,
                    ERR_INVALID_REQUEST,
                    "Invalid Request: missing 'method' field",
                ));
                continue;
            }

            // Gracefully accept notifications/* even if a client mistakenly sends `"id": null`.
            if obj.get("id").is_some_and(Value::is_null)
                && method.is_some_and(|m| m.starts_with("notifications/"))
            {
                continue;
            }

            // Handle MCP standard `logging/setLevel` gracefully without treating it as an unknown method.
            if method == Some("logging/setLevel") {
                let id = obj.get("id").cloned().unwrap_or(Value::Null);
                let (resp, is_error) = handle_logging_set_level(id, obj);
                blocking_state.record_call(method, is_error);
                responses.push(resp);
                continue;
            }

            if let Some(resp) = crate::mcp::handle_request_with_auth(
                &blocking_state.paths,
                item,
                &mut opened_once,
                &mut on_show,
                &request_auth,
            ) {
                let is_error = resp.get("error").is_some_and(|e| !e.is_null());
                blocking_state.record_call(method, is_error);

                let is_init = method == Some("initialize");
                if let Some(result) = is_init.then(|| resp.get("result")).flatten() {
                    initialized_ok = true;
                    if let Some(proto) = result
                        .get("protocolVersion")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| is_valid_header_token(s))
                    {
                        negotiated_protocol = Some(proto.to_string());
                    }
                }
                responses.push(resp);
            }
        }

        (responses, initialized_ok, negotiated_protocol, opened_once)
    })
    .await;

    let (responses, initialized_ok, negotiated_protocol, updated_opened_once) = match blocking {
        Ok(res) => res,
        Err(err) => {
            state.record_call(None, true);
            return jsonrpc_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                ERR_INTERNAL_ERROR,
                format!("Internal error: MCP worker failed ({err})"),
                validated_session_id.as_deref(),
                &protocol_version,
            );
        }
    };

    if let Some(ref proto) = negotiated_protocol {
        protocol_version = proto.clone();
    }

    let response_session_id = if has_initialize && initialized_ok {
        Some(
            state
                .create_session(protocol_version.clone(), updated_opened_once, auth)
                .await,
        )
    } else if let Some(sid) = validated_session_id {
        state
            .update_session_opened(&sid, updated_opened_once, &auth)
            .await;
        Some(sid)
    } else {
        None
    };

    if responses.is_empty() {
        let mut resp = StatusCode::ACCEPTED.into_response();
        attach_mcp_headers(&mut resp, response_session_id.as_deref(), &protocol_version);
        return resp;
    }

    let body_value = if is_batch {
        Value::Array(responses)
    } else {
        responses.into_iter().next().unwrap_or(Value::Null)
    };

    let mut resp = if wants_sse {
        sse_jsonrpc_response(&body_value)
    } else {
        (StatusCode::OK, Json(body_value)).into_response()
    };
    attach_mcp_headers(&mut resp, response_session_id.as_deref(), &protocol_version);
    resp
}

async fn handle_mcp_get(State(state): State<McpHttpState>, headers: HeaderMap) -> Response {
    let allowed_origin = match check_origin(&headers) {
        Ok(origin) => origin,
        Err(resp) => return resp,
    };

    let mut resp = handle_mcp_get_inner(state, headers).await;
    attach_cors_headers(&mut resp, allowed_origin.as_ref(), false);
    resp
}

async fn handle_mcp_get_inner(state: McpHttpState, headers: HeaderMap) -> Response {
    let header_proto = parse_header_token(&headers, MCP_PROTOCOL_VERSION_HEADER)
        .ok()
        .flatten()
        .unwrap_or_else(|| DEFAULT_HTTP_PROTOCOL_VERSION.to_string());

    let auth = match authenticate_http_request(&state.paths, &headers, &header_proto).await {
        Ok(ctx) => ctx,
        Err(resp) => return resp,
    };

    let incoming_session_id = match parse_session_id(&headers) {
        Ok(sid) => sid,
        Err(err) => {
            return jsonrpc_error_response(
                StatusCode::BAD_REQUEST,
                ERR_INVALID_REQUEST,
                format!("Invalid {MCP_SESSION_ID_HEADER} header: {err}"),
                None,
                &header_proto,
            );
        }
    };

    let (session_id, effective_proto) = if let Some(sid) = incoming_session_id {
        match state.touch_session(&sid, &auth).await {
            SessionLookup::Found {
                protocol_version: sess_proto,
                ..
            } => (Some(sid), sess_proto),
            SessionLookup::AuthMismatch => {
                return session_auth_mismatch_response(&header_proto);
            }
            SessionLookup::NotFound => {
                return jsonrpc_error_response(
                    StatusCode::NOT_FOUND,
                    ERR_INVALID_REQUEST,
                    "MCP session not found or terminated",
                    None,
                    &header_proto,
                );
            }
        }
    } else {
        (None, header_proto)
    };

    let rx = state.tx.subscribe();
    let ready_payload = json!({
        "status": "ready",
        "endpoint": "/mcp",
        "protocolVersion": effective_proto,
        "sessionId": session_id,
    })
    .to_string();

    let initial = tokio_stream::iter(vec![
        Ok::<Event, Infallible>(Event::default().event("endpoint").data("/mcp")),
        Ok::<Event, Infallible>(Event::default().event("ready").data(ready_payload)),
    ]);
    let live = BroadcastStream::new(rx).filter_map(|item| match item {
        Ok(payload) => Some(Ok::<Event, Infallible>(
            Event::default().event("message").data(payload),
        )),
        Err(_) => None,
    });
    let stream = initial.chain(live);

    let mut resp = Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(SSE_KEEP_ALIVE_SECS))
                .text("keep-alive"),
        )
        .into_response();
    attach_mcp_headers(&mut resp, session_id.as_deref(), &effective_proto);
    resp
}

async fn handle_mcp_delete(State(state): State<McpHttpState>, headers: HeaderMap) -> Response {
    let allowed_origin = match check_origin(&headers) {
        Ok(origin) => origin,
        Err(resp) => return resp,
    };

    let mut resp = handle_mcp_delete_inner(state, headers).await;
    attach_cors_headers(&mut resp, allowed_origin.as_ref(), false);
    resp
}

async fn handle_mcp_delete_inner(state: McpHttpState, headers: HeaderMap) -> Response {
    let header_proto = parse_header_token(&headers, MCP_PROTOCOL_VERSION_HEADER)
        .ok()
        .flatten()
        .unwrap_or_else(|| DEFAULT_HTTP_PROTOCOL_VERSION.to_string());

    let auth = match authenticate_http_request(&state.paths, &headers, &header_proto).await {
        Ok(ctx) => ctx,
        Err(resp) => return resp,
    };

    match parse_session_id(&headers) {
        Ok(Some(session_id)) => match state.remove_session(&session_id, &auth).await {
            SessionRemoval::Removed => StatusCode::NO_CONTENT.into_response(),
            SessionRemoval::NotFound => StatusCode::NOT_FOUND.into_response(),
            SessionRemoval::AuthMismatch => session_auth_mismatch_response(&header_proto),
        },
        Ok(None) => StatusCode::NOT_FOUND.into_response(),
        Err(err) => jsonrpc_error_response(
            StatusCode::BAD_REQUEST,
            ERR_INVALID_REQUEST,
            format!("Invalid {MCP_SESSION_ID_HEADER} header: {err}"),
            None,
            &header_proto,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;
    use tokio::task::JoinHandle;

    struct TestServer {
        base_url: String,
        state: McpHttpState,
        client: reqwest::Client,
        handle: JoinHandle<()>,
        _tmp: tempfile::TempDir,
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            self.handle.abort();
        }
    }

    async fn spawn_test_server() -> TestServer {
        let tmp = tempfile::tempdir().expect("tempdir");
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        paths.ensure_dirs().expect("ensure_dirs");
        let state = McpHttpState::new(paths);
        let app = mcp_router(state.clone());

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("reqwest client");

        TestServer {
            base_url: format!("http://{addr}"),
            state,
            client,
            handle,
            _tmp: tmp,
        }
    }

    #[tokio::test]
    async fn test_initialize_issues_session_and_protocol_headers() {
        let srv = spawn_test_server().await;

        let resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": { "name": "test-client", "version": "1.0" }
                }
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let session_id = resp
            .headers()
            .get(MCP_SESSION_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .expect("Mcp-Session-Id header")
            .to_string();
        assert!(
            Uuid::parse_str(&session_id).is_ok(),
            "session id should be a valid UUID: {session_id}"
        );
        assert_eq!(
            resp.headers()
                .get(MCP_PROTOCOL_VERSION_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some("2025-03-26")
        );

        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["jsonrpc"], "2.0");
        assert_eq!(body["id"], 1);
        assert_eq!(body["result"]["protocolVersion"], "2025-03-26");
        assert!(body["result"]["capabilities"]["tools"].is_object());
        assert_eq!(body["result"]["serverInfo"]["name"], crate::brand::APP_SLUG);

        // Verify 2024-11-05 negotiation also works cleanly.
        let legacy_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "initialize",
                "params": { "protocolVersion": "2024-11-05" }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(legacy_resp.status(), reqwest::StatusCode::OK);
        assert_eq!(
            legacy_resp
                .headers()
                .get(MCP_PROTOCOL_VERSION_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some("2024-11-05")
        );
        let legacy_body: Value = legacy_resp.json().await.unwrap();
        assert_eq!(legacy_body["result"]["protocolVersion"], "2024-11-05");
    }

    #[tokio::test]
    async fn test_tools_list_and_session_lifecycle_post_delete() {
        let srv = spawn_test_server().await;

        // 1. Initialize session.
        let init_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(init_resp.status(), reqwest::StatusCode::OK);
        let session_id = init_resp
            .headers()
            .get(MCP_SESSION_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .unwrap()
            .to_string();

        // 2. Call tools/list with session header.
        let list_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {}
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(list_resp.status(), reqwest::StatusCode::OK);
        assert_eq!(
            list_resp
                .headers()
                .get(MCP_SESSION_ID_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some(session_id.as_str())
        );
        let list_body: Value = list_resp.json().await.unwrap();
        let tools = list_body["result"]["tools"]
            .as_array()
            .expect("tools array");
        assert!(
            tools.iter().any(|t| t["name"] == "panyaforge_log"),
            "expected panyaforge_log in tools/list"
        );
        assert!(
            tools.iter().any(|t| t["name"] == "panyaforge_search"),
            "expected panyaforge_search in tools/list"
        );

        // 3. Call panyaforge_show — must succeed non-interactively without opening a browser.
        let show_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": { "name": "panyaforge_show", "arguments": {} }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(show_resp.status(), reqwest::StatusCode::OK);
        let show_body: Value = show_resp.json().await.unwrap();
        assert!(show_body["error"].is_null());
        let show_text = show_body["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_default();
        assert!(
            show_text.contains("opened in the browser") || show_text.contains("dashboard refreshed"),
            "unexpected panyaforge_show response: {show_text}"
        );

        // 4. Terminate session via DELETE /mcp -> 204 No Content.
        let del_resp = srv
            .client
            .delete(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .send()
            .await
            .unwrap();
        assert_eq!(del_resp.status(), reqwest::StatusCode::NO_CONTENT);

        // 5. Deleting again -> 404 Not Found.
        let del_again = srv
            .client
            .delete(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .send()
            .await
            .unwrap();
        assert_eq!(del_again.status(), reqwest::StatusCode::NOT_FOUND);

        // 6. Subsequent POST with terminated session -> 404 Not Found.
        let stale_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "ping"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(stale_resp.status(), reqwest::StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_pure_notification_returns_202_accepted() {
        let srv = spawn_test_server().await;

        // Single notification -> 202 Accepted.
        let resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .json(&json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::ACCEPTED);
        assert!(resp.bytes().await.unwrap().is_empty());

        // Batch of pure notifications -> 202 Accepted.
        let batch_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .json(&json!([
                { "jsonrpc": "2.0", "method": "notifications/initialized" },
                { "jsonrpc": "2.0", "method": "notifications/cancelled", "params": { "requestId": 9 } }
            ]))
            .send()
            .await
            .unwrap();
        assert_eq!(batch_resp.status(), reqwest::StatusCode::ACCEPTED);
    }

    #[tokio::test]
    async fn test_batch_requests_and_parse_error_handling() {
        let srv = spawn_test_server().await;

        // Valid mixed batch (2 requests + 1 notification -> 2 responses).
        let resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .json(&json!([
                { "jsonrpc": "2.0", "id": 10, "method": "ping" },
                { "jsonrpc": "2.0", "method": "notifications/initialized" },
                { "jsonrpc": "2.0", "id": 11, "method": "tools/list" }
            ]))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let body: Value = resp.json().await.unwrap();
        let arr = body.as_array().expect("batch response array");
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["id"], 10);
        assert_eq!(arr[1]["id"], 11);

        // Invalid JSON -> -32700 Parse Error.
        let bad_json = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header("content-type", "application/json")
            .body("{not-valid-json")
            .send()
            .await
            .unwrap();
        assert_eq!(bad_json.status(), reqwest::StatusCode::BAD_REQUEST);
        let bad_body: Value = bad_json.json().await.unwrap();
        assert_eq!(bad_body["error"]["code"], ERR_PARSE_ERROR);

        // Batch exceeding 32 requests -> -32600 Invalid Request.
        let oversized_batch: Vec<Value> = (0..=MAX_BATCH_SIZE)
            .map(|i| json!({ "jsonrpc": "2.0", "id": i, "method": "ping" }))
            .collect();
        let over_batch_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .json(&oversized_batch)
            .send()
            .await
            .unwrap();
        assert_eq!(over_batch_resp.status(), reqwest::StatusCode::BAD_REQUEST);
        let over_batch_body: Value = over_batch_resp.json().await.unwrap();
        assert_eq!(over_batch_body["error"]["code"], ERR_INVALID_REQUEST);

        // Oversized body (> MAX_BODY_BYTES) -> -32700 Parse Error.
        let oversized_body = vec![b' '; MAX_BODY_BYTES + 128];
        let over_body_resp = handle_mcp_post(
            State(srv.state.clone()),
            HeaderMap::new(),
            Body::from(oversized_body),
        )
        .await;
        assert_eq!(over_body_resp.status(), StatusCode::BAD_REQUEST);
        let over_body_bytes = axum::body::to_bytes(over_body_resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let over_body_json: Value = serde_json::from_slice(&over_body_bytes).unwrap();
        assert_eq!(over_body_json["error"]["code"], ERR_PARSE_ERROR);
    }

    #[tokio::test]
    async fn test_foreign_origin_rejected_with_403_and_localhost_allowed() {
        let srv = spawn_test_server().await;

        // Foreign origins rejected on POST, GET, and DELETE.
        for bad_origin in [
            "http://evil.example",
            "https://evil.example",
            "http://localhost.evil.com:7860",
            "http://127.0.0.1.evil.com",
            "null",
        ] {
            let post_resp = srv
                .client
                .post(format!("{}/mcp", srv.base_url))
                .header("Origin", bad_origin)
                .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" }))
                .send()
                .await
                .unwrap();
            assert_eq!(
                post_resp.status(),
                reqwest::StatusCode::FORBIDDEN,
                "expected 403 for POST with Origin={bad_origin}"
            );

            let get_resp = srv
                .client
                .get(format!("{}/mcp", srv.base_url))
                .header("Origin", bad_origin)
                .send()
                .await
                .unwrap();
            assert_eq!(
                get_resp.status(),
                reqwest::StatusCode::FORBIDDEN,
                "expected 403 for GET with Origin={bad_origin}"
            );

            let del_resp = srv
                .client
                .delete(format!("{}/mcp", srv.base_url))
                .header("Origin", bad_origin)
                .send()
                .await
                .unwrap();
            assert_eq!(
                del_resp.status(),
                reqwest::StatusCode::FORBIDDEN,
                "expected 403 for DELETE with Origin={bad_origin}"
            );
        }

        // Localhost origins and missing Origin are permitted.
        for good_origin in [
            "http://127.0.0.1:7860",
            "http://localhost:3000",
            "http://[::1]:7860",
        ] {
            let ok_resp = srv
                .client
                .post(format!("{}/mcp", srv.base_url))
                .header("Origin", good_origin)
                .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" }))
                .send()
                .await
                .unwrap();
            assert_eq!(
                ok_resp.status(),
                reqwest::StatusCode::OK,
                "expected 200 for POST with Origin={good_origin}"
            );
        }
    }

    #[tokio::test]
    async fn test_get_sse_stream_emits_endpoint_ready_and_live_messages() {
        let srv = spawn_test_server().await;

        let init_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }))
            .send()
            .await
            .unwrap();
        let session_id = init_resp
            .headers()
            .get(MCP_SESSION_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .unwrap()
            .to_string();

        // Unknown session on GET -> 404.
        let unknown_get = srv
            .client
            .get(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, "00000000-0000-0000-0000-000000000000")
            .send()
            .await
            .unwrap();
        assert_eq!(unknown_get.status(), reqwest::StatusCode::NOT_FOUND);

        // Valid session on GET -> 200 text/event-stream with endpoint + ready events.
        let mut sse_resp = srv
            .client
            .get(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .send()
            .await
            .unwrap();
        assert_eq!(sse_resp.status(), reqwest::StatusCode::OK);
        assert!(sse_resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.contains("text/event-stream")));
        assert_eq!(
            sse_resp
                .headers()
                .get(MCP_SESSION_ID_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some(session_id.as_str())
        );

        let mut initial_text = String::new();
        for _ in 0..8 {
            let chunk = tokio::time::timeout(Duration::from_secs(3), sse_resp.chunk())
                .await
                .expect("timed out waiting for initial SSE events")
                .unwrap();
            if let Some(bytes) = chunk {
                initial_text.push_str(&String::from_utf8_lossy(&bytes));
                if initial_text.contains("event: endpoint") && initial_text.contains("event: ready")
                {
                    break;
                }
            }
        }
        assert!(
            initial_text.contains("event: endpoint") && initial_text.contains("data: /mcp"),
            "missing endpoint event in SSE stream: {initial_text}"
        );
        assert!(
            initial_text.contains("event: ready") && initial_text.contains(&session_id),
            "missing ready event in SSE stream: {initial_text}"
        );

        // Broadcast a live notification and confirm the stream receives it.
        srv.state
            .notify(json!({ "jsonrpc": "2.0", "method": "notifications/tools/list_changed" }).to_string());

        let mut live_text = String::new();
        for _ in 0..8 {
            let chunk = tokio::time::timeout(Duration::from_secs(3), sse_resp.chunk())
                .await
                .expect("timed out waiting for broadcast SSE event")
                .unwrap();
            if let Some(bytes) = chunk {
                live_text.push_str(&String::from_utf8_lossy(&bytes));
                if live_text.contains("notifications/tools/list_changed") {
                    break;
                }
            }
        }
        assert!(
            live_text.contains("event: message")
                && live_text.contains("notifications/tools/list_changed"),
            "missing live broadcast event: {live_text}"
        );
    }

    #[tokio::test]
    async fn test_session_cap_evicts_oldest_sessions() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let state = McpHttpState::new(StorePaths::from_root(tmp.path().to_path_buf()));

        let mut ids = Vec::with_capacity(MAX_SESSIONS + 4);
        for _ in 0..(MAX_SESSIONS + 4) {
            ids.push(
                state
                    .create_session("2025-03-26".to_string(), false, AuthContext::LocalOpen)
                    .await,
            );
        }

        let sessions = state.sessions.read().await;
        assert_eq!(sessions.len(), MAX_SESSIONS);
        for evicted in &ids[..4] {
            assert!(
                !sessions.contains_key(evicted),
                "expected oldest session {evicted} to be evicted"
            );
        }
        for retained in &ids[4..] {
            assert!(
                sessions.contains_key(retained),
                "expected recent session {retained} to be retained"
            );
        }
    }

    #[tokio::test]
    async fn test_mcp_info_discovery_and_active_sessions() {
        let srv = spawn_test_server().await;

        let info_resp = srv
            .client
            .get(format!("{}/mcp/info", srv.base_url))
            .send()
            .await
            .unwrap();
        assert_eq!(info_resp.status(), reqwest::StatusCode::OK);
        assert!(info_resp
            .headers()
            .get("access-control-allow-origin")
            .is_none());

        let info: Value = info_resp.json().await.unwrap();
        assert_eq!(info["server"], "panyaforge");
        assert_eq!(info["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(info["endpoint"], "/mcp");
        assert_eq!(info["transports"], json!(["streamable-http", "sse"]));
        assert_eq!(
            info["supportedProtocolVersions"],
            json!(["2025-03-26", "2024-11-05"])
        );
        assert_eq!(info["activeSessions"], 0);
        assert_eq!(
            info["toolsCount"],
            crate::mcp::tools_list().as_array().map_or(0, Vec::len)
        );
        assert_eq!(
            info["resourcesCount"],
            crate::mcp_resources::resources_list()
                .get("resources")
                .and_then(Value::as_array)
                .map_or(0, Vec::len)
        );
        assert_eq!(
            info["promptsCount"],
            crate::mcp_prompts::prompts_list()
                .get("prompts")
                .and_then(Value::as_array)
                .map_or(0, Vec::len)
        );
        assert_eq!(info["auth_required"], master_token_from_env().is_some());
        assert_eq!(info["hippo_v5_dual_graph"], json!(true));
        assert_eq!(info["prospective_prefetch"], json!(true));
        assert_eq!(
            info["capabilities"],
            json!([
                "tools",
                "resources",
                "prompts",
                "second_brain",
                "hybrid_rag",
                "graphrag",
                "data_factory",
                "scoped_guest_tokens"
            ])
        );

        // Initialize one session and verify activeSessions increments and localhost Origin is echoed.
        let init_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }))
            .send()
            .await
            .unwrap();
        let session_id = init_resp
            .headers()
            .get(MCP_SESSION_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .unwrap()
            .to_string();

        let info_with_session = srv
            .client
            .get(format!("{}/mcp/info", srv.base_url))
            .header("Origin", "http://localhost:3000")
            .send()
            .await
            .unwrap();
        assert_eq!(info_with_session.status(), reqwest::StatusCode::OK);
        assert_eq!(
            info_with_session
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("http://localhost:3000")
        );
        let info_body: Value = info_with_session.json().await.unwrap();
        assert_eq!(info_body["activeSessions"], 1);

        // Foreign Origin on /mcp/info is rejected.
        let forbidden = srv
            .client
            .get(format!("{}/mcp/info", srv.base_url))
            .header("Origin", "http://evil.example")
            .send()
            .await
            .unwrap();
        assert_eq!(forbidden.status(), reqwest::StatusCode::FORBIDDEN);

        // Delete session and confirm count drops back to 0.
        let del = srv
            .client
            .delete(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .send()
            .await
            .unwrap();
        assert_eq!(del.status(), reqwest::StatusCode::NO_CONTENT);

        let info_after: Value = srv
            .client
            .get(format!("{}/mcp/info", srv.base_url))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(info_after["activeSessions"], 0);
    }

    #[tokio::test]
    async fn test_options_preflight_and_localhost_cors_headers() {
        let srv = spawn_test_server().await;

        // Valid localhost Origin -> 204 No Content with echoed ACAO and full CORS headers.
        let ok_preflight = srv
            .client
            .request(reqwest::Method::OPTIONS, format!("{}/mcp", srv.base_url))
            .header("Origin", "http://localhost:5173")
            .send()
            .await
            .unwrap();
        assert_eq!(ok_preflight.status(), reqwest::StatusCode::NO_CONTENT);
        assert_eq!(
            ok_preflight
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("http://localhost:5173")
        );
        assert_eq!(
            ok_preflight
                .headers()
                .get("access-control-allow-methods")
                .and_then(|v| v.to_str().ok()),
            Some("GET, POST, DELETE, OPTIONS")
        );
        assert_eq!(
            ok_preflight
                .headers()
                .get("access-control-allow-headers")
                .and_then(|v| v.to_str().ok()),
            Some("Content-Type, Accept, Authorization, Mcp-Session-Id, MCP-Protocol-Version")
        );
        assert_eq!(
            ok_preflight
                .headers()
                .get("access-control-expose-headers")
                .and_then(|v| v.to_str().ok()),
            Some("Mcp-Session-Id, MCP-Protocol-Version")
        );

        // Missing Origin on OPTIONS -> 204 No Content without Access-Control-Allow-Origin.
        let no_origin_preflight = srv
            .client
            .request(reqwest::Method::OPTIONS, format!("{}/mcp", srv.base_url))
            .send()
            .await
            .unwrap();
        assert_eq!(no_origin_preflight.status(), reqwest::StatusCode::NO_CONTENT);
        assert!(no_origin_preflight
            .headers()
            .get("access-control-allow-origin")
            .is_none());
        assert_eq!(
            no_origin_preflight
                .headers()
                .get("access-control-allow-methods")
                .and_then(|v| v.to_str().ok()),
            Some("GET, POST, DELETE, OPTIONS")
        );

        // Foreign Origin on OPTIONS -> 403 Forbidden without Access-Control-Allow-Origin.
        for bad_origin in [
            "http://evil.example",
            "https://evil.example",
            "http://localhost.evil.com:7860",
            "null",
        ] {
            let bad_preflight = srv
                .client
                .request(reqwest::Method::OPTIONS, format!("{}/mcp", srv.base_url))
                .header("Origin", bad_origin)
                .send()
                .await
                .unwrap();
            assert_eq!(
                bad_preflight.status(),
                reqwest::StatusCode::FORBIDDEN,
                "expected 403 for OPTIONS with Origin={bad_origin}"
            );
            assert!(bad_preflight
                .headers()
                .get("access-control-allow-origin")
                .is_none());
        }

        // Valid localhost Origin echoed on POST, GET, and DELETE /mcp.
        let origin = "http://127.0.0.1:7860";
        let post_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header("Origin", origin)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(post_resp.status(), reqwest::StatusCode::OK);
        assert_eq!(
            post_resp
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some(origin)
        );
        assert_eq!(
            post_resp
                .headers()
                .get("access-control-expose-headers")
                .and_then(|v| v.to_str().ok()),
            Some("Mcp-Session-Id, MCP-Protocol-Version")
        );
        let session_id = post_resp
            .headers()
            .get(MCP_SESSION_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .unwrap()
            .to_string();

        let get_resp = srv
            .client
            .get(format!("{}/mcp", srv.base_url))
            .header("Origin", origin)
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .send()
            .await
            .unwrap();
        assert_eq!(get_resp.status(), reqwest::StatusCode::OK);
        assert_eq!(
            get_resp
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some(origin)
        );
        assert_eq!(
            get_resp
                .headers()
                .get("access-control-expose-headers")
                .and_then(|v| v.to_str().ok()),
            Some("Mcp-Session-Id, MCP-Protocol-Version")
        );
        drop(get_resp);

        let del_resp = srv
            .client
            .delete(format!("{}/mcp", srv.base_url))
            .header("Origin", origin)
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .send()
            .await
            .unwrap();
        assert_eq!(del_resp.status(), reqwest::StatusCode::NO_CONTENT);
        assert_eq!(
            del_resp
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some(origin)
        );
    }

    #[tokio::test]
    async fn test_post_accept_sse_and_json_content_negotiation() {
        let srv = spawn_test_server().await;

        // Accept: text/event-stream -> SSE-wrapped JSON-RPC response.
        let sse_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header("Accept", "text/event-stream")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 42,
                "method": "ping"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(sse_resp.status(), reqwest::StatusCode::OK);
        assert_eq!(
            sse_resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok()),
            Some("text/event-stream")
        );
        assert_eq!(
            sse_resp
                .headers()
                .get(MCP_PROTOCOL_VERSION_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some("2025-03-26")
        );

        let sse_body = sse_resp.text().await.unwrap();
        let data_json = sse_body
            .strip_prefix("event: message\ndata: ")
            .and_then(|s| s.strip_suffix("\n\n"))
            .unwrap_or_else(|| panic!("unexpected SSE framing: {sse_body:?}"));
        let parsed: Value = serde_json::from_str(data_json).unwrap();
        assert_eq!(parsed["jsonrpc"], "2.0");
        assert_eq!(parsed["id"], 42);
        assert!(parsed["result"].is_object());

        // Accept with higher q for text/event-stream than application/json -> SSE.
        let q_sse_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header("Accept", "text/event-stream, application/json;q=0.5")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 43,
                "method": "ping"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(q_sse_resp.status(), reqwest::StatusCode::OK);
        assert_eq!(
            q_sse_resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok()),
            Some("text/event-stream")
        );

        // Accept: application/json, text/event-stream -> defaults to application/json.
        let both_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header("Accept", "application/json, text/event-stream")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 44,
                "method": "ping"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(both_resp.status(), reqwest::StatusCode::OK);
        assert!(both_resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.contains("application/json")));
        let both_body: Value = both_resp.json().await.unwrap();
        assert_eq!(both_body["id"], 44);

        // Accept: */* -> defaults to application/json.
        let wildcard_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header("Accept", "*/*")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 45,
                "method": "ping"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(wildcard_resp.status(), reqwest::StatusCode::OK);
        assert!(wildcard_resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.contains("application/json")));
        let wildcard_body: Value = wildcard_resp.json().await.unwrap();
        assert_eq!(wildcard_body["id"], 45);
    }

    #[tokio::test]
    async fn test_mcp_info_metrics_tracking() {
        let srv = spawn_test_server().await;

        let fetch_metrics = || async {
            let info: Value = srv
                .client
                .get(format!("{}/mcp/info", srv.base_url))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            info["metrics"].clone()
        };

        assert_eq!(
            fetch_metrics().await,
            json!({
                "totalRequests": 0,
                "totalToolCalls": 0,
                "totalResourceReads": 0,
                "totalPromptGets": 0,
                "totalErrors": 0,
            })
        );

        // 1. initialize -> totalRequests = 1
        let init_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(init_resp.status(), reqwest::StatusCode::OK);
        let session_id = init_resp
            .headers()
            .get(MCP_SESSION_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .expect("Mcp-Session-Id header")
            .to_string();
        let init_body: Value = init_resp.json().await.unwrap();
        assert!(init_body["error"].is_null());

        assert_eq!(
            fetch_metrics().await,
            json!({
                "totalRequests": 1,
                "totalToolCalls": 0,
                "totalResourceReads": 0,
                "totalPromptGets": 0,
                "totalErrors": 0,
            })
        );

        // 2. tools/call -> totalRequests = 2, totalToolCalls = 1
        let tool_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": { "name": "panyaforge_show", "arguments": {} }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(tool_resp.status(), reqwest::StatusCode::OK);
        let tool_body: Value = tool_resp.json().await.unwrap();
        assert!(tool_body["error"].is_null());

        assert_eq!(
            fetch_metrics().await,
            json!({
                "totalRequests": 2,
                "totalToolCalls": 1,
                "totalResourceReads": 0,
                "totalPromptGets": 0,
                "totalErrors": 0,
            })
        );

        // 3. resources/read -> totalRequests = 3, totalResourceReads = 1
        let res_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "resources/read",
                "params": { "uri": "panyaforge://brain/overview" }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(res_resp.status(), reqwest::StatusCode::OK);
        let res_body: Value = res_resp.json().await.unwrap();
        assert!(res_body["error"].is_null());

        assert_eq!(
            fetch_metrics().await,
            json!({
                "totalRequests": 3,
                "totalToolCalls": 1,
                "totalResourceReads": 1,
                "totalPromptGets": 0,
                "totalErrors": 0,
            })
        );

        // 4. prompts/get -> totalRequests = 4, totalPromptGets = 1
        let prompt_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "prompts/get",
                "params": { "name": "second-brain-briefing", "arguments": {} }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(prompt_resp.status(), reqwest::StatusCode::OK);
        let prompt_body: Value = prompt_resp.json().await.unwrap();
        assert!(prompt_body["error"].is_null());

        assert_eq!(
            fetch_metrics().await,
            json!({
                "totalRequests": 4,
                "totalToolCalls": 1,
                "totalResourceReads": 1,
                "totalPromptGets": 1,
                "totalErrors": 0,
            })
        );

        // 5. Invalid method error -> totalRequests = 5, totalErrors = 1
        let err_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "invalid/unknown_method",
                "params": {}
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(err_resp.status(), reqwest::StatusCode::OK);
        let err_body: Value = err_resp.json().await.unwrap();
        assert_eq!(err_body["error"]["code"], -32601);

        assert_eq!(
            fetch_metrics().await,
            json!({
                "totalRequests": 5,
                "totalToolCalls": 1,
                "totalResourceReads": 1,
                "totalPromptGets": 1,
                "totalErrors": 1,
            })
        );

        // 6. Erroring tools/call -> increments totalRequests, totalToolCalls, and totalErrors
        let bad_tool_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": { "name": "nonexistent_tool", "arguments": {} }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_tool_resp.status(), reqwest::StatusCode::OK);
        let bad_tool_body: Value = bad_tool_resp.json().await.unwrap();
        assert_eq!(bad_tool_body["error"]["code"], -32601);

        assert_eq!(
            fetch_metrics().await,
            json!({
                "totalRequests": 6,
                "totalToolCalls": 2,
                "totalResourceReads": 1,
                "totalPromptGets": 1,
                "totalErrors": 2,
            })
        );
    }

    #[tokio::test]
    async fn test_evict_expired_sessions_cleans_up_stale_sessions() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let state = McpHttpState::new(StorePaths::from_root(tmp.path().to_path_buf()));

        let s1 = state
            .create_session("2025-03-26".to_string(), false, AuthContext::LocalOpen)
            .await;
        let s2 = state
            .create_session("2025-03-26".to_string(), false, AuthContext::LocalOpen)
            .await;
        assert_eq!(state.active_session_count().await, 2);

        // Fresh sessions are retained under the default 24-hour TTL.
        assert_eq!(state.evict_expired_sessions(SESSION_IDLE_TTL).await, 0);
        assert_eq!(state.active_session_count().await, 2);

        // Zero max_idle evicts all existing sessions.
        assert_eq!(state.evict_expired_sessions(Duration::ZERO).await, 2);
        assert_eq!(state.active_session_count().await, 0);
        assert_eq!(
            state.touch_session(&s1, &AuthContext::LocalOpen).await,
            SessionLookup::NotFound
        );
        assert_eq!(
            state.touch_session(&s2, &AuthContext::LocalOpen).await,
            SessionLookup::NotFound
        );
        assert_eq!(state.evict_expired_sessions(Duration::ZERO).await, 0);

        // Opportunistic eviction during create_session removes idle sessions past SESSION_IDLE_TTL.
        let stale = state
            .create_session("2025-03-26".to_string(), false, AuthContext::LocalOpen)
            .await;
        if let Some(expired_at) =
            Instant::now().checked_sub(SESSION_IDLE_TTL + Duration::from_secs(1))
        {
            if let Some(sess) = state.sessions.write().await.get_mut(&stale) {
                sess.last_seen = expired_at;
            }
            let fresh = state
                .create_session("2025-03-26".to_string(), false, AuthContext::LocalOpen)
                .await;
            assert_eq!(state.active_session_count().await, 1);
            assert_eq!(
                state.touch_session(&stale, &AuthContext::LocalOpen).await,
                SessionLookup::NotFound
            );
            assert!(matches!(
                state.touch_session(&fresh, &AuthContext::LocalOpen).await,
                SessionLookup::Found { .. }
            ));
        }
    }

    #[tokio::test]
    async fn test_standard_notifications_and_logging_set_level_do_not_bump_errors() {
        let srv = spawn_test_server().await;

        let init_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(init_resp.status(), reqwest::StatusCode::OK);
        let session_id = init_resp
            .headers()
            .get(MCP_SESSION_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .expect("Mcp-Session-Id header")
            .to_string();

        // Standard MCP notifications without `id` must return 202 Accepted and keep totalErrors == 0.
        for notification in [
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
            json!({
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": { "requestId": 1, "reason": "client cancelled" }
            }),
            json!({ "jsonrpc": "2.0", "method": "notifications/roots/list_changed" }),
        ] {
            let resp = srv
                .client
                .post(format!("{}/mcp", srv.base_url))
                .header(MCP_SESSION_ID_HEADER, &session_id)
                .json(&notification)
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), reqwest::StatusCode::ACCEPTED);
            assert!(resp.bytes().await.unwrap().is_empty());
        }

        // Standard MCP logging/setLevel request succeeds cleanly with empty result and zero errors.
        let log_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "logging/setLevel",
                "params": { "level": "info" }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(log_resp.status(), reqwest::StatusCode::OK);
        let log_body: Value = log_resp.json().await.unwrap();
        assert_eq!(log_body["id"], 2);
        assert_eq!(log_body["result"], json!({}));
        assert!(log_body["error"].is_null());

        let info: Value = srv
            .client
            .get(format!("{}/mcp/info", srv.base_url))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(info["metrics"]["totalRequests"], 2);
        assert_eq!(info["metrics"]["totalErrors"], 0);

        // Invalid log level returns -32602 Invalid Params and increments totalErrors.
        let bad_log_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "logging/setLevel",
                "params": { "level": "not-a-level" }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_log_resp.status(), reqwest::StatusCode::OK);
        let bad_log_body: Value = bad_log_resp.json().await.unwrap();
        assert_eq!(bad_log_body["error"]["code"], ERR_INVALID_PARAMS);

        let info_after: Value = srv
            .client
            .get(format!("{}/mcp/info", srv.base_url))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(info_after["metrics"]["totalRequests"], 3);
        assert_eq!(info_after["metrics"]["totalErrors"], 1);
    }

    #[tokio::test]
    async fn test_empty_batch_rejected_with_http_200_invalid_request() {
        let srv = spawn_test_server().await;

        let resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .json(&json!([]))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["jsonrpc"], "2.0");
        assert!(body["id"].is_null());
        assert_eq!(body["error"]["code"], ERR_INVALID_REQUEST);
        assert_eq!(body["error"]["message"], "Invalid Request: empty batch");
    }

    #[tokio::test]
    async fn test_malformed_mcp_session_id_rejected_with_400() {
        // Direct validator checks (including control characters that HTTP clients block).
        let max_len_id = "a".repeat(MAX_HEADER_LEN);
        let over_len_id = "a".repeat(MAX_HEADER_LEN + 1);
        assert!(is_valid_session_id("valid_session-01"));
        assert!(is_valid_session_id("550e8400-e29b-41d4-a716-446655440000"));
        assert!(is_valid_session_id(&max_len_id));

        for invalid in [
            "",
            over_len_id.as_str(),
            "../etc/passwd",
            "..\\windows",
            "sess/child",
            "bad id",
            "bad\tid",
            "bad\nid",
            "bad\rid",
            "bad\x00id",
            "bad\x7fid",
            "sess;evil=1",
        ] {
            assert!(
                !is_valid_session_id(invalid),
                "expected session id {invalid:?} to be rejected"
            );
        }

        let srv = spawn_test_server().await;

        // Malformed headers over HTTP must return 400 Bad Request across POST, GET, and DELETE.
        for bad_id in [
            "",
            over_len_id.as_str(),
            "../etc/passwd",
            "foo/bar",
            "foo\\bar",
            "bad id",
            "bad\tid",
            "sess;evil=1",
        ] {
            let post_resp = srv
                .client
                .post(format!("{}/mcp", srv.base_url))
                .header(MCP_SESSION_ID_HEADER, bad_id)
                .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" }))
                .send()
                .await
                .unwrap();
            assert_eq!(
                post_resp.status(),
                reqwest::StatusCode::BAD_REQUEST,
                "expected 400 for POST with Mcp-Session-Id={bad_id:?}"
            );
            let post_body: Value = post_resp.json().await.unwrap();
            assert_eq!(post_body["error"]["code"], ERR_INVALID_REQUEST);

            let get_resp = srv
                .client
                .get(format!("{}/mcp", srv.base_url))
                .header(MCP_SESSION_ID_HEADER, bad_id)
                .send()
                .await
                .unwrap();
            assert_eq!(
                get_resp.status(),
                reqwest::StatusCode::BAD_REQUEST,
                "expected 400 for GET with Mcp-Session-Id={bad_id:?}"
            );

            let del_resp = srv
                .client
                .delete(format!("{}/mcp", srv.base_url))
                .header(MCP_SESSION_ID_HEADER, bad_id)
                .send()
                .await
                .unwrap();
            assert_eq!(
                del_resp.status(),
                reqwest::StatusCode::BAD_REQUEST,
                "expected 400 for DELETE with Mcp-Session-Id={bad_id:?}"
            );
        }

        // Non-ASCII bytes in Mcp-Session-Id header -> 400 Bad Request.
        let mut non_ascii_headers = HeaderMap::new();
        non_ascii_headers.insert(
            HeaderName::from_static(MCP_SESSION_ID_HEADER),
            HeaderValue::from_bytes(b"bad\xffid").unwrap(),
        );
        let non_ascii_resp = handle_mcp_post(
            State(srv.state.clone()),
            non_ascii_headers,
            Body::from(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#),
        )
        .await;
        assert_eq!(non_ascii_resp.status(), StatusCode::BAD_REQUEST);

        // Well-formed 128-char session id passes header validation (404 unknown session, not 400).
        let valid_unknown = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, max_len_id.as_str())
            .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" }))
            .send()
            .await
            .unwrap();
        assert_eq!(valid_unknown.status(), reqwest::StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_session_cap_lru_eviction_and_ttl_priority() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let state = McpHttpState::new(StorePaths::from_root(tmp.path().to_path_buf()));

        let mut ids = Vec::with_capacity(MAX_SESSIONS);
        for _ in 0..MAX_SESSIONS {
            ids.push(
                state
                    .create_session("2025-03-26".to_string(), false, AuthContext::LocalOpen)
                    .await,
            );
        }
        assert_eq!(state.active_session_count().await, MAX_SESSIONS);

        // Touch the oldest session so it becomes most recently used; next insert must evict ids[1].
        assert!(matches!(
            state.touch_session(&ids[0], &AuthContext::LocalOpen).await,
            SessionLookup::Found { .. }
        ));
        let newest = state
            .create_session("2025-03-26".to_string(), false, AuthContext::LocalOpen)
            .await;

        {
            let sessions = state.sessions.read().await;
            assert_eq!(sessions.len(), MAX_SESSIONS);
            assert!(
                sessions.contains_key(&ids[0]),
                "touched oldest session should be retained by LRU"
            );
            assert!(
                !sessions.contains_key(&ids[1]),
                "oldest untouched session should be evicted when full"
            );
            assert!(sessions.contains_key(&newest));
        }

        // When full and an entry is TTL-expired, expired eviction runs before LRU eviction.
        if let Some(expired_at) =
            Instant::now().checked_sub(SESSION_IDLE_TTL + Duration::from_secs(1))
        {
            if let Some(sess) = state.sessions.write().await.get_mut(&ids[10]) {
                sess.last_seen = expired_at;
            }
            let after_ttl = state
                .create_session("2025-03-26".to_string(), false, AuthContext::LocalOpen)
                .await;
            let sessions = state.sessions.read().await;
            assert_eq!(sessions.len(), MAX_SESSIONS);
            assert!(
                !sessions.contains_key(&ids[10]),
                "TTL-expired session should be evicted first"
            );
            assert!(
                sessions.contains_key(&ids[2]),
                "non-expired oldest session should survive when TTL eviction frees a slot"
            );
            assert!(sessions.contains_key(&after_ttl));
        }
    }

    #[tokio::test]
    async fn test_oversized_jsonrpc_batch_rejected_with_invalid_request() {
        let srv = spawn_test_server().await;

        // Exact cap (MAX_BATCH_SIZE = 32) succeeds with 32 responses.
        let exact_batch: Vec<Value> = (0..MAX_BATCH_SIZE)
            .map(|i| json!({ "jsonrpc": "2.0", "id": i, "method": "ping" }))
            .collect();
        let ok_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .json(&exact_batch)
            .send()
            .await
            .unwrap();
        assert_eq!(ok_resp.status(), reqwest::StatusCode::OK);
        let ok_body: Value = ok_resp.json().await.unwrap();
        assert_eq!(ok_body.as_array().map(Vec::len), Some(MAX_BATCH_SIZE));

        // Exceeding cap (33 > 32) returns HTTP 400 + JSON-RPC -32600 Invalid Request.
        let oversized_batch: Vec<Value> = (0..=MAX_BATCH_SIZE)
            .map(|i| json!({ "jsonrpc": "2.0", "id": i, "method": "ping" }))
            .collect();
        let bad_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .json(&oversized_batch)
            .send()
            .await
            .unwrap();
        assert_eq!(bad_resp.status(), reqwest::StatusCode::BAD_REQUEST);
        let bad_body: Value = bad_resp.json().await.unwrap();
        assert_eq!(bad_body["jsonrpc"], "2.0");
        assert!(bad_body["id"].is_null());
        assert_eq!(bad_body["error"]["code"], ERR_INVALID_REQUEST);
        let msg = bad_body["error"]["message"].as_str().unwrap_or_default();
        assert!(
            msg.contains("Invalid Request") && msg.contains("32"),
            "unexpected oversized batch error message: {msg}"
        );
    }

    #[tokio::test]
    async fn test_malicious_mcp_session_id_control_chars_oversized_and_duplicate_rejected() {
        let oversized = "s".repeat(MAX_HEADER_LEN + 1);
        for malicious in [
            "",
            oversized.as_str(),
            "abc\r\nX-Injected: 1",
            "abc\nSet-Cookie: evil=1",
            "abc\rdef",
            "abc\x00def",
            "abc\x07def",
            "abc\x09def",
            "abc\x1bdef",
            "abc\x1fdef",
            "abc\x7fdef",
            "sess-ไทย",
        ] {
            assert!(
                !is_valid_session_id(malicious),
                "expected malicious session id {malicious:?} to be rejected"
            );
        }

        let srv = spawn_test_server().await;

        // Raw HeaderValue cases covering TAB control byte, non-ASCII bytes, empty, and >128 bytes.
        for raw_bytes in [
            b"".as_slice(),
            b"bad\x09id".as_slice(),
            b"bad\x80id".as_slice(),
            b"bad\xffid".as_slice(),
            oversized.as_bytes(),
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(
                HeaderName::from_static(MCP_SESSION_ID_HEADER),
                HeaderValue::from_bytes(raw_bytes).expect("valid raw header bytes"),
            );
            assert!(parse_session_id(&headers).is_err());

            let post_resp = handle_mcp_post(
                State(srv.state.clone()),
                headers.clone(),
                Body::from(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#),
            )
            .await;
            assert_eq!(post_resp.status(), StatusCode::BAD_REQUEST);
            let post_bytes = axum::body::to_bytes(post_resp.into_body(), usize::MAX)
                .await
                .unwrap();
            let post_json: Value = serde_json::from_slice(&post_bytes).unwrap();
            assert_eq!(post_json["error"]["code"], ERR_INVALID_REQUEST);

            let get_resp = handle_mcp_get(State(srv.state.clone()), headers.clone()).await;
            assert_eq!(get_resp.status(), StatusCode::BAD_REQUEST);

            let del_resp = handle_mcp_delete(State(srv.state.clone()), headers).await;
            assert_eq!(del_resp.status(), StatusCode::BAD_REQUEST);
        }

        // Duplicate Mcp-Session-Id headers must be rejected with 400 Invalid Request.
        let mut dup_headers = HeaderMap::new();
        dup_headers.append(
            HeaderName::from_static(MCP_SESSION_ID_HEADER),
            HeaderValue::from_static("valid-session-1"),
        );
        dup_headers.append(
            HeaderName::from_static(MCP_SESSION_ID_HEADER),
            HeaderValue::from_static("valid-session-2"),
        );
        assert!(parse_session_id(&dup_headers).is_err());
        let dup_resp = handle_mcp_post(
            State(srv.state.clone()),
            dup_headers,
            Body::from(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#),
        )
        .await;
        assert_eq!(dup_resp.status(), StatusCode::BAD_REQUEST);
        let dup_bytes = axum::body::to_bytes(dup_resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let dup_json: Value = serde_json::from_slice(&dup_bytes).unwrap();
        assert_eq!(dup_json["error"]["code"], ERR_INVALID_REQUEST);
    }

    #[tokio::test]
    async fn test_origin_allowlist_rejects_spoofing_and_allows_localhost_variants() {
        let rejected_origins = [
            "http://localhost.evil.com",
            "http://127.0.0.1.attacker.tld",
            "http://evil-localhost:3000",
            "https://evil.example",
            "null",
            "file://",
        ];
        let allowed_origins = [
            "http://localhost",
            "http://localhost:8765",
            "http://127.0.0.1:8765",
            "http://[::1]:8765",
            "https://localhost:8765",
        ];

        for bad in rejected_origins {
            assert!(
                !is_allowed_mcp_origin(bad),
                "expected Origin={bad:?} to be rejected"
            );
        }
        for extra_bad in [
            "",
            "   ",
            "file:///etc/passwd",
            "https://localhost.evil.com:8765",
            "https://127.0.0.1.attacker.tld:8765",
            "http://localhost@evil.com",
            "http://127.0.0.1@evil.com:8765",
            "http://[::1].evil.com",
            "http://localhost:0",
            "http://localhost:65536",
            "http://localhost:",
            "http://localhost:8765/path",
            "http://localhost:8765\r\n",
        ] {
            assert!(
                !is_allowed_mcp_origin(extra_bad),
                "expected Origin={extra_bad:?} to be rejected"
            );
        }
        for good in allowed_origins {
            assert!(
                is_allowed_mcp_origin(good),
                "expected Origin={good:?} to be allowed"
            );
        }

        let srv = spawn_test_server().await;

        // Spoofed/untrusted origins must receive 403 Forbidden on both /mcp and /mcp/info.
        for bad in rejected_origins {
            let post_resp = srv
                .client
                .post(format!("{}/mcp", srv.base_url))
                .header("Origin", bad)
                .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" }))
                .send()
                .await
                .unwrap();
            assert_eq!(
                post_resp.status(),
                reqwest::StatusCode::FORBIDDEN,
                "expected 403 for POST /mcp with Origin={bad}"
            );
            assert!(post_resp
                .headers()
                .get("access-control-allow-origin")
                .is_none());

            let info_resp = srv
                .client
                .get(format!("{}/mcp/info", srv.base_url))
                .header("Origin", bad)
                .send()
                .await
                .unwrap();
            assert_eq!(
                info_resp.status(),
                reqwest::StatusCode::FORBIDDEN,
                "expected 403 for GET /mcp/info with Origin={bad}"
            );
            assert!(info_resp
                .headers()
                .get("access-control-allow-origin")
                .is_none());
        }

        // Valid localhost origins (http + https, IPv4, IPv6, with/without port) must succeed.
        for good in allowed_origins {
            let post_resp = srv
                .client
                .post(format!("{}/mcp", srv.base_url))
                .header("Origin", good)
                .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" }))
                .send()
                .await
                .unwrap();
            assert_eq!(
                post_resp.status(),
                reqwest::StatusCode::OK,
                "expected 200 for POST /mcp with Origin={good}"
            );
            assert_eq!(
                post_resp
                    .headers()
                    .get("access-control-allow-origin")
                    .and_then(|v| v.to_str().ok()),
                Some(good)
            );

            let info_resp = srv
                .client
                .get(format!("{}/mcp/info", srv.base_url))
                .header("Origin", good)
                .send()
                .await
                .unwrap();
            assert_eq!(
                info_resp.status(),
                reqwest::StatusCode::OK,
                "expected 200 for GET /mcp/info with Origin={good}"
            );
            assert_eq!(
                info_resp
                    .headers()
                    .get("access-control-allow-origin")
                    .and_then(|v| v.to_str().ok()),
                Some(good)
            );
        }

        // Multiple Origin headers must be rejected with 403 Forbidden.
        let mut multi_origin = HeaderMap::new();
        multi_origin.append(
            header::ORIGIN,
            HeaderValue::from_static("http://localhost:8765"),
        );
        multi_origin.append(
            header::ORIGIN,
            HeaderValue::from_static("https://evil.example"),
        );
        let multi_post = handle_mcp_post(
            State(srv.state.clone()),
            multi_origin.clone(),
            Body::from(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#),
        )
        .await;
        assert_eq!(multi_post.status(), StatusCode::FORBIDDEN);

        let multi_info = handle_mcp_info(State(srv.state.clone()), multi_origin).await;
        assert_eq!(multi_info.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn test_localhost_open_mode_without_auth_header() {
        let srv = spawn_test_server().await;

        // Without any master env token or Authorization header, POST/GET/DELETE /mcp work
        // identically in localhost open mode and bind AuthContext::LocalOpen to the session.
        let init_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(init_resp.status(), reqwest::StatusCode::OK);
        let session_id = init_resp
            .headers()
            .get(MCP_SESSION_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .expect("Mcp-Session-Id header")
            .to_string();

        {
            let sessions = srv.state.sessions.read().await;
            let session = sessions.get(&session_id).expect("stored session");
            assert_eq!(session.auth, AuthContext::LocalOpen);
        }

        let ping_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }))
            .send()
            .await
            .unwrap();
        assert_eq!(ping_resp.status(), reqwest::StatusCode::OK);
        let ping_body: Value = ping_resp.json().await.unwrap();
        assert!(ping_body["error"].is_null());

        let del_resp = srv
            .client
            .delete(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .send()
            .await
            .unwrap();
        assert_eq!(del_resp.status(), reqwest::StatusCode::NO_CONTENT);
    }

    #[tokio::test]
    async fn test_guest_bearer_token_authenticates_scopes_post_mcp_and_blocks_hijack() {
        use crate::brain::tokens::{create_guest_token, list_guest_tokens, TokenPermission};
        use crate::brain::types::RememberRequest;

        let srv = spawn_test_server().await;

        // Seed memories in two distinct namespaces so scope isolation is observable.
        crate::brain::remember(
            &srv.state.paths,
            RememberRequest {
                content: "guest-scope-needle-allowed architecture note".to_string(),
                title: Some("Allowed Namespace Fact".to_string()),
                namespace: Some("allowed-ns".to_string()),
                ..RememberRequest::default()
            },
        )
        .expect("remember allowed-ns");
        crate::brain::remember(
            &srv.state.paths,
            RememberRequest {
                content: "guest-scope-needle-secret confidential note".to_string(),
                title: Some("Secret Namespace Fact".to_string()),
                namespace: Some("secret-ns".to_string()),
                ..RememberRequest::default()
            },
        )
        .expect("remember secret-ns");

        let guest_ro = create_guest_token(
            &srv.state.paths,
            "mcp-http-ro-guest",
            vec!["allowed-ns".to_string()],
            TokenPermission::ReadOnly,
            Some(7),
        )
        .expect("create guest_ro");
        let guest_other = create_guest_token(
            &srv.state.paths,
            "mcp-http-other-guest",
            vec!["other-ns".to_string()],
            TokenPermission::ReadOnly,
            Some(7),
        )
        .expect("create guest_other");

        let ro_auth_header = format!("Bearer {}", guest_ro.plaintext_token);
        let other_auth_header = format!("Bearer {}", guest_other.plaintext_token);

        // 1. Initialize session with valid guest Bearer token.
        let init_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(reqwest::header::AUTHORIZATION, &ro_auth_header)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(init_resp.status(), reqwest::StatusCode::OK);
        let session_id = init_resp
            .headers()
            .get(MCP_SESSION_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .expect("Mcp-Session-Id header")
            .to_string();

        // Session must bind the authenticated Guest context and record token usage.
        {
            let sessions = srv.state.sessions.read().await;
            let session = sessions.get(&session_id).expect("stored guest session");
            assert_eq!(
                session.auth,
                AuthContext::Guest {
                    token_id: guest_ro.record.id.clone(),
                    label: guest_ro.record.label.clone(),
                    scopes: guest_ro.record.scopes.clone(),
                    permission: TokenPermission::ReadOnly,
                }
            );
        }
        let stored_tokens = list_guest_tokens(&srv.state.paths).expect("list_guest_tokens");
        let used_rec = stored_tokens
            .iter()
            .find(|r| r.id == guest_ro.record.id)
            .expect("guest_ro record");
        assert!(
            used_rec.last_used_at.is_some(),
            "record_token_usage should update last_used_at"
        );

        // 2. Scoped recall via POST /mcp returns only memories within the token's allowed scope.
        let recall_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(reqwest::header::AUTHORIZATION, &ro_auth_header)
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "panyaforge_brain_recall",
                    "arguments": { "query": "guest-scope-needle", "top_k": 10 }
                }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(recall_resp.status(), reqwest::StatusCode::OK);
        let recall_body: Value = recall_resp.json().await.unwrap();
        assert!(recall_body["error"].is_null(), "recall failed: {recall_body}");
        let recall_text = recall_body["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_default();
        assert!(
            recall_text.contains("guest-scope-needle-allowed"),
            "expected allowed-ns memory in scoped recall: {recall_text}"
        );
        assert!(
            !recall_text.contains("guest-scope-needle-secret"),
            "secret-ns memory must not leak to allowed-ns guest token: {recall_text}"
        );

        // 3. Read-only guest token cannot execute a write tool over POST /mcp.
        let write_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(reqwest::header::AUTHORIZATION, &ro_auth_header)
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "panyaforge_brain_remember",
                    "arguments": {
                        "content": "unauthorized write from read-only guest",
                        "namespace": "allowed-ns"
                    }
                }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(write_resp.status(), reqwest::StatusCode::OK);
        let write_body: Value = write_resp.json().await.unwrap();
        let write_denied = write_body.get("error").is_some_and(|e| !e.is_null())
            || write_body["result"]["isError"].as_bool() == Some(true);
        assert!(
            write_denied,
            "read-only guest token must not be allowed to write: {write_body}"
        );

        // 4. Another guest token or unauthenticated caller cannot hijack or delete the session.
        let hijack_post = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(reqwest::header::AUTHORIZATION, &other_auth_header)
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({ "jsonrpc": "2.0", "id": 4, "method": "ping" }))
            .send()
            .await
            .unwrap();
        assert_eq!(hijack_post.status(), reqwest::StatusCode::FORBIDDEN);
        let hijack_post_body: Value = hijack_post.json().await.unwrap();
        assert_eq!(hijack_post_body["error"]["code"], ERR_UNAUTHORIZED);

        let hijack_open_post = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({ "jsonrpc": "2.0", "id": 5, "method": "ping" }))
            .send()
            .await
            .unwrap();
        assert_eq!(hijack_open_post.status(), reqwest::StatusCode::FORBIDDEN);

        let hijack_get = srv
            .client
            .get(format!("{}/mcp", srv.base_url))
            .header(reqwest::header::AUTHORIZATION, &other_auth_header)
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .send()
            .await
            .unwrap();
        assert_eq!(hijack_get.status(), reqwest::StatusCode::FORBIDDEN);

        let hijack_del = srv
            .client
            .delete(format!("{}/mcp", srv.base_url))
            .header(reqwest::header::AUTHORIZATION, &other_auth_header)
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .send()
            .await
            .unwrap();
        assert_eq!(hijack_del.status(), reqwest::StatusCode::FORBIDDEN);
        assert_eq!(srv.state.active_session_count().await, 1);

        // 5. Original guest token can open GET /mcp SSE and terminate its own session via DELETE /mcp.
        let ok_get = srv
            .client
            .get(format!("{}/mcp", srv.base_url))
            .header(reqwest::header::AUTHORIZATION, &ro_auth_header)
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .send()
            .await
            .unwrap();
        assert_eq!(ok_get.status(), reqwest::StatusCode::OK);
        drop(ok_get);

        let ok_del = srv
            .client
            .delete(format!("{}/mcp", srv.base_url))
            .header(reqwest::header::AUTHORIZATION, &ro_auth_header)
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .send()
            .await
            .unwrap();
        assert_eq!(ok_del.status(), reqwest::StatusCode::NO_CONTENT);
        assert_eq!(srv.state.active_session_count().await, 0);
    }

    #[tokio::test]
    async fn test_invalid_and_revoked_bearer_tokens_return_401_unauthorized() {
        use crate::brain::tokens::{create_guest_token, revoke_guest_token, TokenPermission};

        let srv = spawn_test_server().await;
        let fake_token =
            "pf_tok_0000000000000000000000000000000000000000000000000000000000000000";

        // 1. Invalid bearer token and non-Bearer scheme -> 401 across POST, GET, DELETE.
        for bad_auth in [format!("Bearer {fake_token}"), "Basic dXNlcjpwYXNz".to_string()] {
            let post_resp = srv
                .client
                .post(format!("{}/mcp", srv.base_url))
                .header(reqwest::header::AUTHORIZATION, &bad_auth)
                .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" }))
                .send()
                .await
                .unwrap();
            assert_eq!(post_resp.status(), reqwest::StatusCode::UNAUTHORIZED);
            assert_eq!(
                post_resp
                    .headers()
                    .get(reqwest::header::WWW_AUTHENTICATE)
                    .and_then(|v| v.to_str().ok()),
                Some("Bearer")
            );
            let post_body: Value = post_resp.json().await.unwrap();
            assert_eq!(post_body["error"]["code"], ERR_UNAUTHORIZED);
            let post_msg = post_body["error"]["message"].as_str().unwrap_or_default();
            assert!(
                !post_msg.contains(fake_token),
                "401 error message must not leak bearer secret: {post_msg}"
            );

            let get_resp = srv
                .client
                .get(format!("{}/mcp", srv.base_url))
                .header(reqwest::header::AUTHORIZATION, &bad_auth)
                .send()
                .await
                .unwrap();
            assert_eq!(get_resp.status(), reqwest::StatusCode::UNAUTHORIZED);
            assert_eq!(
                get_resp
                    .headers()
                    .get(reqwest::header::WWW_AUTHENTICATE)
                    .and_then(|v| v.to_str().ok()),
                Some("Bearer")
            );

            let del_resp = srv
                .client
                .delete(format!("{}/mcp", srv.base_url))
                .header(reqwest::header::AUTHORIZATION, &bad_auth)
                .send()
                .await
                .unwrap();
            assert_eq!(del_resp.status(), reqwest::StatusCode::UNAUTHORIZED);
            assert_eq!(
                del_resp
                    .headers()
                    .get(reqwest::header::WWW_AUTHENTICATE)
                    .and_then(|v| v.to_str().ok()),
                Some("Bearer")
            );
        }

        // 2. Duplicate and non-ASCII Authorization headers -> 401 Unauthorized.
        let mut dup_auth = HeaderMap::new();
        dup_auth.append(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer pf_tok_first"),
        );
        dup_auth.append(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer pf_tok_second"),
        );
        let dup_resp = handle_mcp_post(
            State(srv.state.clone()),
            dup_auth,
            Body::from(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#),
        )
        .await;
        assert_eq!(dup_resp.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            dup_resp
                .headers()
                .get(header::WWW_AUTHENTICATE)
                .and_then(|v| v.to_str().ok()),
            Some("Bearer")
        );

        let mut non_ascii_auth = HeaderMap::new();
        non_ascii_auth.insert(
            header::AUTHORIZATION,
            HeaderValue::from_bytes(b"Bearer bad\xfftoken").unwrap(),
        );
        let non_ascii_resp = handle_mcp_get(State(srv.state.clone()), non_ascii_auth).await;
        assert_eq!(non_ascii_resp.status(), StatusCode::UNAUTHORIZED);

        // 3. Revoked guest token is rejected immediately with 401 even for an active session.
        let created = create_guest_token(
            &srv.state.paths,
            "revoke-me-http",
            vec!["default".to_string()],
            TokenPermission::ReadOnly,
            Some(7),
        )
        .expect("create guest token");
        let auth_val = format!("Bearer {}", created.plaintext_token);

        let init_resp = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(reqwest::header::AUTHORIZATION, &auth_val)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(init_resp.status(), reqwest::StatusCode::OK);
        let session_id = init_resp
            .headers()
            .get(MCP_SESSION_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .expect("Mcp-Session-Id header")
            .to_string();

        assert!(revoke_guest_token(&srv.state.paths, &created.record.id).expect("revoke"));

        let post_revoked = srv
            .client
            .post(format!("{}/mcp", srv.base_url))
            .header(reqwest::header::AUTHORIZATION, &auth_val)
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .json(&json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }))
            .send()
            .await
            .unwrap();
        assert_eq!(post_revoked.status(), reqwest::StatusCode::UNAUTHORIZED);
        assert_eq!(
            post_revoked
                .headers()
                .get(reqwest::header::WWW_AUTHENTICATE)
                .and_then(|v| v.to_str().ok()),
            Some("Bearer")
        );
        let revoked_body: Value = post_revoked.json().await.unwrap();
        assert_eq!(revoked_body["error"]["code"], ERR_UNAUTHORIZED);

        let get_revoked = srv
            .client
            .get(format!("{}/mcp", srv.base_url))
            .header(reqwest::header::AUTHORIZATION, &auth_val)
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .send()
            .await
            .unwrap();
        assert_eq!(get_revoked.status(), reqwest::StatusCode::UNAUTHORIZED);

        let del_revoked = srv
            .client
            .delete(format!("{}/mcp", srv.base_url))
            .header(reqwest::header::AUTHORIZATION, &auth_val)
            .header(MCP_SESSION_ID_HEADER, &session_id)
            .send()
            .await
            .unwrap();
        assert_eq!(del_revoked.status(), reqwest::StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_options_preflight_includes_authorization_in_allow_headers() {
        let srv = spawn_test_server().await;

        for maybe_origin in [Some("http://localhost:5173"), None] {
            let mut req = srv
                .client
                .request(reqwest::Method::OPTIONS, format!("{}/mcp", srv.base_url));
            if let Some(origin) = maybe_origin {
                req = req.header("Origin", origin);
            }
            let resp = req.send().await.unwrap();
            assert_eq!(resp.status(), reqwest::StatusCode::NO_CONTENT);
            let allow_headers = resp
                .headers()
                .get("access-control-allow-headers")
                .and_then(|v| v.to_str().ok())
                .expect("Access-Control-Allow-Headers header");
            assert!(
                allow_headers
                    .split(',')
                    .map(str::trim)
                    .any(|h| h == "Authorization"),
                "expected Authorization in Access-Control-Allow-Headers, got: {allow_headers}"
            );
        }
    }
}
