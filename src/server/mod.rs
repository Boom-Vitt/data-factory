pub mod routes_brain;
pub mod routes_data;
pub mod routes_deploy;
pub mod routes_hf;
pub mod routes_train;

use anyhow::{Context, Result};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::json;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::TcpListener;

use crate::brand;
use crate::config::StorePaths;
use crate::deploy::runner::ServeManager;
use crate::hf::download::DownloadManager;
use crate::trainer::JobManager;

pub type HtmlRenderer = Arc<dyn Fn(&StorePaths) -> String + Send + Sync>;

#[derive(Clone)]
pub struct AppState {
    pub paths: StorePaths,
    pub hf: Arc<DownloadManager>,
    pub jobs: Arc<JobManager>,
    pub serves: Arc<ServeManager>,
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
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'",
        ),
    );
    headers.insert(
        header::REFERRER_POLICY,
        header::HeaderValue::from_static("no-referrer"),
    );
    response
}

async fn health_handler(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(json!({
        "ok": true,
        "app": brand::APP_NAME,
        "app_th": brand::APP_NAME_TH,
        "version": brand::VERSION,
        "store": state.paths.root.display().to_string(),
    }))
}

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
    }))
}

pub fn build_router(state: Arc<AppState>, html_renderer: HtmlRenderer) -> Router {
    let index_renderer = Arc::clone(&html_renderer);
    let mcp_state = crate::mcp_http::McpHttpState::new(state.paths.clone());
    Router::new()
        .route(
            "/",
            get(move |State(state): State<Arc<AppState>>| {
                let renderer = Arc::clone(&index_renderer);
                async move { Html(renderer(&state.paths)) }
            }),
        )
        .route("/api/health", get(health_handler))
        .route("/api/capabilities", get(capabilities_handler))
        .merge(routes_data::router())
        .merge(routes_train::router())
        .merge(routes_hf::router())
        .merge(routes_deploy::router())
        .merge(routes_brain::router())
        .with_state(state)
        .merge(crate::mcp_http::mcp_router(mcp_state))
        .layer(DefaultBodyLimit::max(16 * 1024 * 1024))
        .layer(axum::middleware::from_fn(localhost_origin_guard))
        .layer(axum::middleware::from_fn(security_headers_middleware))
}

pub async fn bind_server(
    paths: StorePaths,
    port: u16,
    html_renderer: HtmlRenderer,
) -> Result<(SocketAddr, TcpListener, Router)> {
    paths.ensure_dirs()?;
    let bind_addr = SocketAddr::from(([127, 0, 0, 1], port));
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
    use axum::routing::post;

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

        server.abort();
    }
}
