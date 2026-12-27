pub mod download;
pub mod local;

use anyhow::{bail, Context, Result};
use reqwest::StatusCode;
use serde::Deserialize;
use std::collections::HashMap;
use std::time::Duration;

use crate::brand::curated_hf_models;
use crate::config::truncate_chars;
use crate::types::{HfFileEntry, HfModelSummary};

pub const DEFAULT_HF_BASE_URL: &str = "https://huggingface.co";
const USER_AGENT: &str = "PanyaForge/0.2";
const CONNECT_TIMEOUT_SECS: u64 = 20;
const API_TIMEOUT_SECS: u64 = 30;
pub(crate) const MAX_TRANSIENT_RETRIES: usize = 2;
const RETRY_BACKOFF_MS: [u64; MAX_TRANSIENT_RETRIES] = [100, 250];
const MAX_RETRY_AFTER_MS: u64 = 1_500;
const MAX_REPO_ID_LEN: usize = 160;
const MAX_REVISION_LEN: usize = 160;

/// Strict whitelist validation for HuggingFace repository identifiers (`owner/model` or `model`).
pub fn validate_repo_id(repo_id: &str) -> Result<()> {
    if repo_id.is_empty() {
        bail!("repo_id must not be empty");
    }
    if repo_id.len() > MAX_REPO_ID_LEN {
        bail!(
            "repo_id exceeds maximum length of {} characters",
            MAX_REPO_ID_LEN
        );
    }
    if repo_id.contains('\0') || repo_id.contains('\\') {
        bail!("repo_id contains forbidden characters");
    }
    if repo_id.starts_with('/') || repo_id.ends_with('/') {
        bail!("repo_id must not start or end with '/'");
    }
    if repo_id.contains("..") {
        bail!("repo_id must not contain '..'");
    }

    let segments: Vec<&str> = repo_id.split('/').collect();
    if segments.is_empty() || segments.len() > 2 {
        bail!("repo_id must contain 1 or 2 '/'-separated segments");
    }

    for seg in segments {
        if seg.is_empty() || seg == "." || seg == ".." {
            bail!("repo_id contains an invalid path segment");
        }
        if !seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            bail!("repo_id segment '{}' contains invalid characters", seg);
        }
    }

    Ok(())
}

/// Validate a HuggingFace git revision (branch, tag, or commit SHA).
pub fn validate_revision(revision: &str) -> Result<()> {
    if revision.is_empty() {
        bail!("revision must not be empty");
    }
    if revision.len() > MAX_REVISION_LEN {
        bail!(
            "revision exceeds maximum length of {} characters",
            MAX_REVISION_LEN
        );
    }
    if revision.contains('\0') || revision.contains('\\') || revision.contains("..") {
        bail!("revision contains forbidden path sequences");
    }
    if revision.starts_with('/') || revision.ends_with('/') {
        bail!("revision must not start or end with '/'");
    }
    if revision
        .chars()
        .any(|c| c.is_control() || c.is_whitespace() || matches!(c, '?' | '#'))
    {
        bail!("revision contains forbidden control or URL characters");
    }
    for seg in revision.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            bail!("revision contains an invalid path segment");
        }
    }
    Ok(())
}

/// Resolve a HuggingFace token from an explicit value, `HF_TOKEN`, or `HUGGING_FACE_HUB_TOKEN`.
/// Never logs or prints the token.
pub fn resolve_hf_token(explicit: Option<&str>) -> Option<String> {
    let env_hf = std::env::var("HF_TOKEN").ok();
    let env_hub = std::env::var("HUGGING_FACE_HUB_TOKEN").ok();
    resolve_hf_token_from(explicit, env_hf.as_deref(), env_hub.as_deref())
}

fn resolve_hf_token_from(
    explicit: Option<&str>,
    hf_token_env: Option<&str>,
    hub_token_env: Option<&str>,
) -> Option<String> {
    for candidate in [explicit, hf_token_env, hub_token_env] {
        if let Some(tok) = candidate.map(str::trim).filter(|s| !s.is_empty()) {
            return Some(tok.to_string());
        }
    }
    None
}

#[derive(Clone)]
pub struct HfClient {
    base_url: String,
    http: reqwest::Client,
}

impl Default for HfClient {
    fn default() -> Self {
        Self::new()
    }
}

impl HfClient {
    pub fn new() -> Self {
        Self::with_base_url(DEFAULT_HF_BASE_URL)
    }

    pub fn with_base_url(base_url: impl Into<String>) -> Self {
        let http = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .connect_timeout(Duration::from_secs(CONNECT_TIMEOUT_SECS))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            http,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn http(&self) -> &reqwest::Client {
        &self.http
    }

    pub async fn search_models(
        &self,
        query: &str,
        limit: usize,
        filter: Option<&str>,
        token: Option<&str>,
    ) -> Result<Vec<HfModelSummary>> {
        let clamped_limit = limit.clamp(1, 50);
        let url = format!("{}/api/models", self.base_url);

        let mut params: Vec<(&str, String)> = Vec::with_capacity(5);
        let trimmed_query = query.trim();
        if !trimmed_query.is_empty() {
            params.push(("search", trimmed_query.to_string()));
        }
        params.push(("limit", clamped_limit.to_string()));
        params.push(("sort", "downloads".to_string()));
        params.push(("direction", "-1".to_string()));
        if let Some(f) = filter.map(str::trim).filter(|s| !s.is_empty()) {
            params.push(("filter", f.to_string()));
        }

        let resolved_token = resolve_hf_token(token);
        let resp = send_with_retry(|| {
            let mut req = self
                .http
                .get(&url)
                .query(&params)
                .timeout(Duration::from_secs(API_TIMEOUT_SECS));
            if let Some(ref tok) = resolved_token {
                req = req.bearer_auth(tok);
            }
            req
        })
        .await
        .context("failed to reach HuggingFace model search API")?;
        let status = resp.status();

        if matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) {
            bail!(
                "HuggingFace API rejected authentication (HTTP {}) — check HF_TOKEN / การยืนยันตัวตนกับ HuggingFace ไม่สำเร็จ",
                status.as_u16()
            );
        }
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!(
                "HuggingFace search failed (HTTP {}): {}",
                status.as_u16(),
                sanitize_error_body(&body, resolved_token.as_deref())
            );
        }

        let body = resp
            .text()
            .await
            .context("failed to read HuggingFace search response")?;
        parse_models_json(&body)
    }

    pub async fn list_repo_files(
        &self,
        repo_id: &str,
        revision: &str,
        token: Option<&str>,
    ) -> Result<Vec<HfFileEntry>> {
        validate_repo_id(repo_id)?;
        validate_revision(revision)?;

        let resolved_token = resolve_hf_token(token);
        let tree_url = format!("{}/api/models/{}/tree/{}", self.base_url, repo_id, revision);

        let resp = send_with_retry(|| {
            let mut req = self
                .http
                .get(&tree_url)
                .query(&[("recursive", "true")])
                .timeout(Duration::from_secs(API_TIMEOUT_SECS));
            if let Some(ref tok) = resolved_token {
                req = req.bearer_auth(tok);
            }
            req
        })
        .await
        .with_context(|| format!("failed to fetch file tree for '{}'", repo_id))?;
        let status = resp.status();

        check_repo_status(status, repo_id, revision)?;
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!(
                "HuggingFace tree API failed for '{}' (HTTP {}): {}",
                repo_id,
                status.as_u16(),
                sanitize_error_body(&body, resolved_token.as_deref())
            );
        }

        let body = resp
            .text()
            .await
            .with_context(|| format!("failed to read file tree response for '{}'", repo_id))?;

        if let Ok(serde_json::Value::Array(items)) = serde_json::from_str::<serde_json::Value>(&body)
        {
            return Ok(parse_tree_array(items));
        }

        self.fetch_repo_siblings(repo_id, revision, resolved_token.as_deref())
            .await
    }

    async fn fetch_repo_siblings(
        &self,
        repo_id: &str,
        revision: &str,
        resolved_token: Option<&str>,
    ) -> Result<Vec<HfFileEntry>> {
        let info_url = format!("{}/api/models/{}", self.base_url, repo_id);
        let resp = send_with_retry(|| {
            let mut req = self
                .http
                .get(&info_url)
                .timeout(Duration::from_secs(API_TIMEOUT_SECS));
            if let Some(tok) = resolved_token {
                req = req.bearer_auth(tok);
            }
            req
        })
        .await
        .with_context(|| format!("failed to fetch model info for '{}'", repo_id))?;
        let status = resp.status();

        check_repo_status(status, repo_id, revision)?;
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!(
                "HuggingFace model info API failed for '{}' (HTTP {}): {}",
                repo_id,
                status.as_u16(),
                sanitize_error_body(&body, resolved_token)
            );
        }

        let body = resp
            .text()
            .await
            .with_context(|| format!("failed to read model info response for '{}'", repo_id))?;
        parse_siblings_json(&body)
    }
}

pub(crate) fn is_retryable_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::TOO_MANY_REQUESTS
            | StatusCode::BAD_GATEWAY
            | StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::GATEWAY_TIMEOUT
    )
}

pub(crate) fn retry_delay(headers: &reqwest::header::HeaderMap, attempt: usize) -> Duration {
    if let Some(secs) = headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
    {
        return Duration::from_millis(secs.saturating_mul(1_000).min(MAX_RETRY_AFTER_MS));
    }
    let backoff_ms = RETRY_BACKOFF_MS.get(attempt).copied().unwrap_or(250);
    Duration::from_millis(backoff_ms)
}

async fn send_with_retry<F>(
    mut build_req: F,
) -> std::result::Result<reqwest::Response, reqwest::Error>
where
    F: FnMut() -> reqwest::RequestBuilder,
{
    let mut attempt = 0;
    loop {
        let resp = build_req().send().await?;
        if attempt < MAX_TRANSIENT_RETRIES && is_retryable_status(resp.status()) {
            let delay = retry_delay(resp.headers(), attempt);
            drop(resp);
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            attempt += 1;
            continue;
        }
        break Ok(resp);
    }
}

fn sanitize_error_body(body: &str, token: Option<&str>) -> String {
    let trimmed = body.trim();
    if let Some(tok) = token.filter(|t| !t.is_empty() && trimmed.contains(*t)) {
        let redacted = trimmed.replace(tok, "[REDACTED]");
        return truncate_chars(&redacted, 240);
    }
    truncate_chars(trimmed, 240)
}

fn check_repo_status(status: StatusCode, repo_id: &str, revision: &str) -> Result<()> {
    if matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) {
        bail!(
            "Model '{}' is gated or private on HuggingFace — provide HF_TOKEN and accept the model license first / โมเดลนี้ต้องใช้ HF_TOKEN และกดยอมรับ License บน HuggingFace ก่อน",
            repo_id
        );
    }
    if status == StatusCode::NOT_FOUND {
        bail!(
            "Model '{}' (revision '{}') was not found on HuggingFace / ไม่พบโมเดลนี้บน HuggingFace",
            repo_id,
            revision
        );
    }
    Ok(())
}

fn deserialize_gated<'de, D>(deserializer: D) -> std::result::Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Option::<serde_json::Value>::deserialize(deserializer)?;
    Ok(match val {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => b,
        Some(serde_json::Value::String(s)) => {
            let t = s.trim();
            !t.is_empty()
                && !t.eq_ignore_ascii_case("false")
                && !t.eq_ignore_ascii_case("none")
                && t != "0"
        }
        Some(serde_json::Value::Number(n)) => n.as_u64().unwrap_or(0) != 0,
        Some(_) => true,
    })
}

#[derive(Debug, Clone, Deserialize)]
struct RawHfModel {
    #[serde(default)]
    id: Option<String>,
    #[serde(default, rename = "modelId")]
    model_id: Option<String>,
    #[serde(default)]
    author: Option<String>,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    #[serde(default)]
    pipeline_tag: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_gated")]
    gated: bool,
    #[serde(default)]
    private: bool,
    #[serde(default, alias = "lastModified")]
    last_modified: Option<String>,
    #[serde(default)]
    library_name: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawLfs {
    #[serde(default)]
    oid: Option<String>,
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    size: Option<u64>,
}

impl RawLfs {
    fn sha256_hex(&self) -> Option<String> {
        self.sha256
            .as_deref()
            .or(self.oid.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.strip_prefix("sha256:").unwrap_or(s).to_string())
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawTreeEntry {
    #[serde(default, rename = "type")]
    entry_type: String,
    #[serde(default)]
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    oid: Option<String>,
    #[serde(default)]
    lfs: Option<RawLfs>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawSibling {
    #[serde(default)]
    rfilename: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    oid: Option<String>,
    #[serde(default, rename = "blobId")]
    blob_id: Option<String>,
    #[serde(default)]
    lfs: Option<RawLfs>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawModelInfo {
    #[serde(default)]
    siblings: Vec<RawSibling>,
}

fn parse_models_json(body: &str) -> Result<Vec<HfModelSummary>> {
    let raw_models: Vec<RawHfModel> =
        serde_json::from_str(body).context("failed to parse HuggingFace models JSON array")?;

    let curated_map: HashMap<String, HfModelSummary> = curated_hf_models()
        .into_iter()
        .map(|m| (m.id.to_ascii_lowercase(), m))
        .collect();

    let mut out = Vec::with_capacity(raw_models.len());
    for raw in raw_models {
        let id = raw
            .id
            .or(raw.model_id)
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        if id.is_empty() {
            continue;
        }

        let author = raw
            .author
            .map(|a| a.trim().to_string())
            .filter(|a| !a.is_empty())
            .unwrap_or_else(|| {
                if id.contains('/') {
                    id.split('/').next().unwrap_or_default().to_string()
                } else {
                    String::new()
                }
            });

        let mut engines = infer_engines(
            &id,
            &raw.tags,
            raw.library_name.as_deref(),
            raw.pipeline_tag.as_deref(),
        );

        let curated = curated_map.get(&id.to_ascii_lowercase());
        if engines.is_empty() {
            if let Some(c) = curated {
                engines = c.engines.clone();
            }
        }

        out.push(HfModelSummary {
            id,
            author,
            downloads: raw.downloads,
            likes: raw.likes,
            pipeline_tag: raw.pipeline_tag,
            tags: raw.tags,
            gated: raw.gated,
            private: raw.private,
            last_modified: raw.last_modified,
            description_th: curated
                .map(|c| c.description_th.clone())
                .unwrap_or_default(),
            description_en: curated
                .map(|c| c.description_en.clone())
                .unwrap_or_default(),
            recommended_for: curated
                .map(|c| c.recommended_for.clone())
                .unwrap_or_default(),
            size_hint: curated.map(|c| c.size_hint.clone()).unwrap_or_default(),
            engines,
        });
    }

    Ok(out)
}

fn infer_engines(
    id: &str,
    tags: &[String],
    library_name: Option<&str>,
    pipeline_tag: Option<&str>,
) -> Vec<String> {
    let id_lower = id.to_ascii_lowercase();
    let lib_lower = library_name.unwrap_or("").to_ascii_lowercase();
    let tags_lower: Vec<String> = tags.iter().map(|t| t.to_ascii_lowercase()).collect();
    let has_tag = |needle: &str| tags_lower.iter().any(|t| t == needle || t.contains(needle));

    let is_mlx = id_lower.contains("mlx") || lib_lower == "mlx" || has_tag("mlx");
    let is_gguf = id_lower.contains("gguf") || lib_lower == "gguf" || has_tag("gguf");
    let is_exl2 = id_lower.contains("exl2") || has_tag("exl2") || has_tag("exllamav2");
    let is_onnx = id_lower.contains("onnx") || lib_lower == "onnx" || has_tag("onnx");
    let is_openvino =
        id_lower.contains("openvino") || lib_lower == "openvino" || has_tag("openvino");
    let is_trt =
        id_lower.contains("tensorrt") || has_tag("tensorrt-llm") || has_tag("tensorrt_llm");

    let mut engines: Vec<String> = Vec::new();
    fn push_unique(engines: &mut Vec<String>, eng: &str) {
        if !engines.iter().any(|e| e == eng) {
            engines.push(eng.to_string());
        }
    }

    if is_mlx {
        push_unique(&mut engines, "mlx");
    }
    if is_gguf {
        push_unique(&mut engines, "llama_cpp");
        push_unique(&mut engines, "ollama");
    }
    if is_exl2 {
        push_unique(&mut engines, "exllama_v2");
    }
    if is_onnx {
        push_unique(&mut engines, "onnx_genai");
    }
    if is_openvino {
        push_unique(&mut engines, "openvino");
    }
    if is_trt {
        push_unique(&mut engines, "tensorrt_llm");
    }

    let is_transformers_or_safetensors = has_tag("safetensors")
        || has_tag("transformers")
        || lib_lower == "transformers"
        || lib_lower == "sentence-transformers"
        || has_tag("vllm")
        || has_tag("sglang");

    if is_transformers_or_safetensors
        && !is_mlx
        && !is_gguf
        && !is_exl2
        && !is_onnx
        && !is_openvino
    {
        push_unique(&mut engines, "vllm");
        push_unique(&mut engines, "sglang");
        push_unique(&mut engines, "tensorrt_llm");
    }

    if engines.is_empty() {
        if let Some(pt) = pipeline_tag {
            if matches!(
                pt,
                "text-generation"
                    | "text2text-generation"
                    | "image-text-to-text"
                    | "feature-extraction"
            ) {
                push_unique(&mut engines, "vllm");
                push_unique(&mut engines, "sglang");
                push_unique(&mut engines, "tensorrt_llm");
            }
        }
    }

    engines
}

fn parse_tree_array(items: Vec<serde_json::Value>) -> Vec<HfFileEntry> {
    let mut files = Vec::new();
    for item in items {
        let Ok(entry) = serde_json::from_value::<RawTreeEntry>(item) else {
            continue;
        };
        if entry.entry_type != "file" || entry.path.trim().is_empty() {
            continue;
        }
        let size = entry
            .lfs
            .as_ref()
            .and_then(|l| l.size)
            .unwrap_or(entry.size);
        let lfs_sha256 = entry.lfs.as_ref().and_then(RawLfs::sha256_hex);
        files.push(HfFileEntry {
            path: entry.path,
            size,
            oid: entry.oid,
            lfs_sha256,
        });
    }
    files
}

fn parse_siblings_json(body: &str) -> Result<Vec<HfFileEntry>> {
    let info: RawModelInfo = serde_json::from_str(body)
        .context("failed to parse HuggingFace model info siblings JSON")?;
    let mut files = Vec::new();
    for sib in info.siblings {
        let path = sib
            .rfilename
            .or(sib.path)
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        if path.is_empty() {
            continue;
        }
        let size = sib
            .lfs
            .as_ref()
            .and_then(|l| l.size)
            .or(sib.size)
            .unwrap_or(0);
        let lfs_sha256 = sib.lfs.as_ref().and_then(RawLfs::sha256_hex);
        let oid = sib.oid.or(sib.blob_id);
        files.push(HfFileEntry {
            path,
            size,
            oid,
            lfs_sha256,
        });
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        http::{
            header::RETRY_AFTER as AXUM_RETRY_AFTER, HeaderMap as AxumHeaderMap,
            HeaderValue as AxumHeaderValue, StatusCode as AxumStatus,
        },
        routing::get,
        Router,
    };
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    #[test]
    fn validate_repo_id_accepts_valid_ids() {
        let max_len = "a".repeat(160);
        let valid = [
            "gpt2",
            "Qwen/Qwen2.5-7B-Instruct",
            "scb10x/typhoon2.1-gemma3-4b",
            "mlx-community/gemma-3-4b-it-4bit",
            "meta-llama/Llama-3.2-3B-Instruct",
            "org_1/model.v2_rc-1",
            max_len.as_str(),
        ];
        for id in valid {
            assert!(
                validate_repo_id(id).is_ok(),
                "expected '{}' to be valid",
                id
            );
        }
    }

    #[test]
    fn validate_repo_id_rejects_malicious_and_invalid_ids() {
        let over_limit = "a".repeat(161);
        let invalid = [
            "",
            ".",
            "..",
            "./model",
            "org/.",
            "org/..",
            "../etc/passwd",
            "org/../../secret",
            "org/foo..bar",
            "foo..bar",
            "/Qwen/Qwen2.5-7B",
            "Qwen/Qwen2.5-7B/",
            "Qwen//Qwen2.5-7B",
            "a/b/c",
            "org\\model",
            "org/mod\0el",
            "org/model?token=1",
            "org/model#frag",
            "org/model name",
            "org/โมเดล",
            "org/model\nnewline",
            over_limit.as_str(),
        ];
        for id in invalid {
            assert!(
                validate_repo_id(id).is_err(),
                "expected '{}' to be rejected",
                id
            );
        }
    }

    #[test]
    fn validate_revision_rejects_traversal_and_control_chars() {
        assert!(validate_revision("main").is_ok());
        assert!(validate_revision("refs/pr/42").is_ok());
        assert!(validate_revision("v1.0-fp16").is_ok());

        for bad in [
            "",
            "../main",
            "refs/../main",
            "main\n",
            "main\0",
            "main\\sub",
            "/main",
            "main/",
            "main?x=1",
            "main#frag",
            "main branch",
        ] {
            assert!(validate_revision(bad).is_err(), "expected '{}' rejected", bad);
        }
    }

    #[test]
    fn resolve_hf_token_precedence() {
        assert_eq!(
            resolve_hf_token_from(Some("  hf_explicit  "), Some("hf_env"), Some("hf_hub")),
            Some("hf_explicit".to_string())
        );
        assert_eq!(
            resolve_hf_token_from(Some("   "), Some("hf_env"), Some("hf_hub")),
            Some("hf_env".to_string())
        );
        assert_eq!(
            resolve_hf_token_from(None, Some(""), Some("hf_hub")),
            Some("hf_hub".to_string())
        );
        assert_eq!(resolve_hf_token_from(None, None, None), None);
    }

    #[test]
    fn parse_models_json_handles_gated_bool_and_string_and_engines() {
        let json = r#"[
            {
                "id": "meta-llama/Llama-3.2-3B-Instruct",
                "downloads": 500000,
                "likes": 1200,
                "pipeline_tag": "text-generation",
                "tags": ["transformers", "safetensors", "llama"],
                "gated": "manual",
                "private": false,
                "lastModified": "2025-01-10T00:00:00.000Z"
            },
            {
                "id": "google/gemma-3-4b-it",
                "downloads": 250000,
                "likes": 800,
                "pipeline_tag": "image-text-to-text",
                "tags": ["transformers", "safetensors"],
                "gated": "auto",
                "private": false
            },
            {
                "id": "mlx-community/Qwen2.5-7B-Instruct-4bit",
                "downloads": 120000,
                "likes": 400,
                "pipeline_tag": "text-generation",
                "tags": ["mlx", "safetensors"],
                "gated": false
            },
            {
                "id": "bartowski/Qwen2.5-7B-Instruct-GGUF",
                "downloads": 90000,
                "likes": 300,
                "pipeline_tag": "text-generation",
                "tags": ["gguf"],
                "gated": true
            },
            {
                "id": "org/open-model",
                "downloads": 100,
                "likes": 5,
                "tags": ["safetensors"],
                "gated": "false"
            }
        ]"#;

        let models = parse_models_json(json).expect("should parse HF models JSON");
        assert_eq!(models.len(), 5);

        assert!(models[0].gated, "gated=\"manual\" must parse as true");
        assert_eq!(models[0].author, "meta-llama");
        assert_eq!(
            models[0].last_modified.as_deref(),
            Some("2025-01-10T00:00:00.000Z")
        );
        assert!(models[0].engines.contains(&"vllm".to_string()));
        assert!(models[0].engines.contains(&"sglang".to_string()));
        assert!(models[0].engines.contains(&"tensorrt_llm".to_string()));

        assert!(models[1].gated, "gated=\"auto\" must parse as true");

        assert!(!models[2].gated, "gated=false must parse as false");
        assert_eq!(models[2].engines, vec!["mlx".to_string()]);

        assert!(models[3].gated, "gated=true must parse as true");
        assert_eq!(
            models[3].engines,
            vec!["llama_cpp".to_string(), "ollama".to_string()]
        );

        assert!(!models[4].gated, "gated=\"false\" must parse as false");
    }

    #[tokio::test]
    async fn mock_http_search_and_list_repo_files() {
        let app = Router::new()
            .route(
                "/api/models",
                get(|| async {
                    (
                        AxumStatus::OK,
                        r#"[{"id":"Qwen/Qwen2.5-7B-Instruct","downloads":1000,"likes":50,"tags":["transformers","safetensors"],"gated":"auto"}]"#,
                    )
                }),
            )
            .route(
                "/api/models/Qwen/Qwen2.5-7B-Instruct/tree/main",
                get(|| async {
                    (
                        AxumStatus::OK,
                        r#"[
                            {"type":"directory","path":"weights","size":0,"oid":"dir1"},
                            {"type":"file","path":"config.json","size":512,"oid":"blob1"},
                            {"type":"file","path":"model.safetensors","size":135,"oid":"ptr1","lfs":{"oid":"deadbeef01","size":4096000}}
                        ]"#,
                    )
                }),
            )
            .route(
                "/api/models/org/non-array/tree/main",
                get(|| async { (AxumStatus::OK, r#"{"notice":"not-an-array"}"#) }),
            )
            .route(
                "/api/models/org/non-array",
                get(|| async {
                    (
                        AxumStatus::OK,
                        r#"{"siblings":[{"rfilename":"weights.gguf","size":10,"blobId":"b1","lfs":{"sha256":"sha256:cafebabe","size":9999}}]}"#,
                    )
                }),
            )
            .route(
                "/api/models/meta-llama/gated/tree/main",
                get(|| async { (AxumStatus::FORBIDDEN, "gated") }),
            )
            .route(
                "/api/models/org/missing/tree/main",
                get(|| async { (AxumStatus::NOT_FOUND, "missing") }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = HfClient::with_base_url(format!("http://{}", addr));

        let models = client
            .search_models("qwen", 10, Some("thai"), None)
            .await
            .unwrap();
        assert_eq!(models.len(), 1);
        assert!(models[0].gated);
        assert!(models[0].engines.contains(&"vllm".to_string()));

        let files = client
            .list_repo_files("Qwen/Qwen2.5-7B-Instruct", "main", None)
            .await
            .unwrap();
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].path, "config.json");
        assert_eq!(files[0].size, 512);
        assert_eq!(files[1].path, "model.safetensors");
        assert_eq!(files[1].size, 4_096_000);
        assert_eq!(files[1].lfs_sha256.as_deref(), Some("deadbeef01"));

        let fallback_files = client
            .list_repo_files("org/non-array", "main", None)
            .await
            .unwrap();
        assert_eq!(fallback_files.len(), 1);
        assert_eq!(fallback_files[0].path, "weights.gguf");
        assert_eq!(fallback_files[0].size, 9999);
        assert_eq!(fallback_files[0].lfs_sha256.as_deref(), Some("cafebabe"));

        let gated_err = client
            .list_repo_files("meta-llama/gated", "main", None)
            .await
            .unwrap_err()
            .to_string();
        assert!(gated_err.contains("HF_TOKEN"));
        assert!(gated_err.contains("โมเดลนี้ต้องใช้ HF_TOKEN"));

        let missing_err = client
            .list_repo_files("org/missing", "main", None)
            .await
            .unwrap_err()
            .to_string();
        assert!(missing_err.contains("not found"));

        server.abort();
    }

    #[test]
    fn retry_policy_statuses_and_delay_clamping() {
        assert!(is_retryable_status(StatusCode::TOO_MANY_REQUESTS));
        assert!(is_retryable_status(StatusCode::BAD_GATEWAY));
        assert!(is_retryable_status(StatusCode::SERVICE_UNAVAILABLE));
        assert!(is_retryable_status(StatusCode::GATEWAY_TIMEOUT));

        assert!(!is_retryable_status(StatusCode::OK));
        assert!(!is_retryable_status(StatusCode::BAD_REQUEST));
        assert!(!is_retryable_status(StatusCode::UNAUTHORIZED));
        assert!(!is_retryable_status(StatusCode::FORBIDDEN));
        assert!(!is_retryable_status(StatusCode::NOT_FOUND));

        let empty = reqwest::header::HeaderMap::new();
        assert_eq!(retry_delay(&empty, 0), Duration::from_millis(100));
        assert_eq!(retry_delay(&empty, 1), Duration::from_millis(250));

        let mut zero = reqwest::header::HeaderMap::new();
        zero.insert(
            reqwest::header::RETRY_AFTER,
            reqwest::header::HeaderValue::from_static("0"),
        );
        assert_eq!(retry_delay(&zero, 0), Duration::from_millis(0));

        let mut one = reqwest::header::HeaderMap::new();
        one.insert(
            reqwest::header::RETRY_AFTER,
            reqwest::header::HeaderValue::from_static("1"),
        );
        assert_eq!(retry_delay(&one, 0), Duration::from_millis(1_000));

        let mut clamped = reqwest::header::HeaderMap::new();
        clamped.insert(
            reqwest::header::RETRY_AFTER,
            reqwest::header::HeaderValue::from_static("60"),
        );
        assert_eq!(retry_delay(&clamped, 0), Duration::from_millis(1_500));

        let mut http_date = reqwest::header::HeaderMap::new();
        http_date.insert(
            reqwest::header::RETRY_AFTER,
            reqwest::header::HeaderValue::from_static("Wed, 21 Oct 2015 07:28:00 GMT"),
        );
        assert_eq!(retry_delay(&http_date, 0), Duration::from_millis(100));
    }

    #[tokio::test]
    async fn mock_http_retries_429_with_retry_after_zero_and_skips_client_errors() {
        let search_attempts = Arc::new(AtomicUsize::new(0));
        let tree_attempts = Arc::new(AtomicUsize::new(0));
        let bad_req_attempts = Arc::new(AtomicUsize::new(0));

        let search_counter = Arc::clone(&search_attempts);
        let tree_counter = Arc::clone(&tree_attempts);
        let bad_req_counter = Arc::clone(&bad_req_attempts);

        let app = Router::new()
            .route(
                "/api/models",
                get(move || {
                    let counter = Arc::clone(&search_counter);
                    async move {
                        if counter.fetch_add(1, Ordering::SeqCst) == 0 {
                            let mut headers = AxumHeaderMap::new();
                            headers.insert(AXUM_RETRY_AFTER, AxumHeaderValue::from_static("0"));
                            (AxumStatus::TOO_MANY_REQUESTS, headers, "rate limited")
                        } else {
                            (
                                AxumStatus::OK,
                                AxumHeaderMap::new(),
                                r#"[{"id":"Qwen/Qwen2.5-7B-Instruct","downloads":1000,"likes":50,"tags":["transformers","safetensors"],"gated":false}]"#,
                            )
                        }
                    }
                }),
            )
            .route(
                "/api/models/Qwen/Qwen2.5-7B-Instruct/tree/main",
                get(move || {
                    let counter = Arc::clone(&tree_counter);
                    async move {
                        if counter.fetch_add(1, Ordering::SeqCst) == 0 {
                            let mut headers = AxumHeaderMap::new();
                            headers.insert(AXUM_RETRY_AFTER, AxumHeaderValue::from_static("0"));
                            (AxumStatus::TOO_MANY_REQUESTS, headers, "rate limited")
                        } else {
                            (
                                AxumStatus::OK,
                                AxumHeaderMap::new(),
                                r#"[{"type":"file","path":"config.json","size":512,"oid":"blob1"}]"#,
                            )
                        }
                    }
                }),
            )
            .route(
                "/api/models/org/bad-request/tree/main",
                get(move || {
                    let counter = Arc::clone(&bad_req_counter);
                    async move {
                        counter.fetch_add(1, Ordering::SeqCst);
                        (
                            AxumStatus::BAD_REQUEST,
                            "bad request echoing hf_super_secret_token_xyz",
                        )
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = HfClient::with_base_url(format!("http://{}", addr));
        let secret_token = "hf_super_secret_token_xyz";

        let models = client
            .search_models("qwen", 5, None, Some(secret_token))
            .await
            .expect("search_models should succeed after 429 retry");
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "Qwen/Qwen2.5-7B-Instruct");
        assert_eq!(search_attempts.load(Ordering::SeqCst), 2);

        let files = client
            .list_repo_files("Qwen/Qwen2.5-7B-Instruct", "main", Some(secret_token))
            .await
            .expect("list_repo_files should succeed after 429 retry");
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].path, "config.json");
        assert_eq!(tree_attempts.load(Ordering::SeqCst), 2);

        let err = client
            .list_repo_files("org/bad-request", "main", Some(secret_token))
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(bad_req_attempts.load(Ordering::SeqCst), 1);
        assert!(!err.contains(secret_token));
        assert!(err.contains("[REDACTED]"));

        server.abort();
    }
}
