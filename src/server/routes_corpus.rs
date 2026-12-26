//! HTTP API routes for the Corpus Factory, License Gate, and Thai OCR Forge bridge.

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Extension, Query, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{ApiError, AppState};
use crate::brain::tokens::AuthContext;
use crate::corpus::catalog::{
    export_catalog_as_brain_markdown, resolve_catalog_dir, search_approved_datasets,
    CatalogSearchFilter,
};
use crate::corpus::license_gate::{
    audit_dataset_licenses, evaluate_license_gate, LicenseCheckRequest, LicenseDecision,
};
use crate::corpus::ocr_forge::{
    build_corpus_run_plan, import_staged_thai_ocr_into_store, CorpusRunPlan, CorpusToolAction,
    OcrForgeImportReport, MAX_IMPORT_ROWS, MIN_IMPORT_ROWS,
};

const DEFAULT_CATALOG_LIMIT: usize = 50;
const MIN_CATALOG_LIMIT: usize = 1;
const MAX_CATALOG_LIMIT: usize = 200;
const MAX_QUERY_CHARS: usize = 256;
const MAX_FILTER_FIELD_CHARS: usize = 128;
const MAX_DATASET_NAME_CHARS: usize = 512;
const MAX_LICENSE_CHARS: usize = 512;
const MAX_NOTES_CHARS: usize = 4_096;
const MAX_TARGET_USE_CHARS: usize = 64;
const MAX_LICENSE_AUDIT_ITEMS: usize = 200;
const MAX_PATH_CHARS: usize = 4_096;
const DEFAULT_IMPORT_OCR_MAX_ROWS: usize = 5_000;

#[derive(Debug, Deserialize, Default)]
struct CorpusCatalogQuery {
    #[serde(default)]
    q: Option<String>,
    #[serde(default)]
    category: Option<String>,
    #[serde(default)]
    license_tier: Option<String>,
    #[serde(default)]
    min_quality: Option<f64>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct LicenseAuditRequest {
    requests: Vec<LicenseCheckRequest>,
}

#[derive(Debug, Deserialize)]
struct CorpusPlanRequest {
    action: CorpusToolAction,
    #[serde(default)]
    staging_dir: Option<String>,
    #[serde(default)]
    synth_count: Option<usize>,
    #[serde(default)]
    rows_per_dataset: Option<usize>,
    #[serde(default)]
    yes: bool,
}

#[derive(Debug, Deserialize)]
struct ImportOcrRequest {
    staging_dir: String,
    #[serde(default)]
    max_rows: Option<usize>,
}

/// Export all Corpus Factory, License Gate, and Thai OCR Forge HTTP routes.
pub fn corpus_router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/corpus/overview", get(get_corpus_overview))
        .route("/api/corpus/catalog", get(get_corpus_catalog))
        .route("/api/corpus/license-check", post(post_corpus_license_check))
        .route("/api/corpus/license-audit", post(post_corpus_license_audit))
        .route("/api/corpus/plan", post(post_corpus_plan))
        .route(
            "/api/corpus/export-markdown",
            post(post_corpus_export_markdown),
        )
        .route("/api/corpus/import-ocr", post(post_corpus_import_ocr))
}

async fn run_blocking<T, F>(f: F) -> Result<T, ApiError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, ApiError> + Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|err| ApiError::internal(format!("worker task failed: {err}")))?
}

fn parse_optional_json<T>(body: &[u8]) -> Result<T, ApiError>
where
    T: serde::de::DeserializeOwned + Default,
{
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(T::default());
    }
    serde_json::from_slice(body)
        .map_err(|err| ApiError::bad_request(format!("invalid JSON body: {err}")))
}

fn require_admin_or_local(auth: Option<&AuthContext>, action_label: &str) -> Result<(), ApiError> {
    if matches!(auth, Some(AuthContext::Guest { .. })) {
        return Err(ApiError::forbidden(format!(
            "guest tokens are not permitted to invoke {action_label}; local or master access is required"
        )));
    }
    Ok(())
}

fn validate_optional_text_field(
    raw: Option<&str>,
    field: &str,
    max_chars: usize,
) -> Result<Option<String>, ApiError> {
    let Some(value) = raw else {
        return Ok(None);
    };
    if value.contains('\0') {
        return Err(ApiError::bad_request(format!(
            "{field} must not contain null bytes"
        )));
    }
    if value.chars().count() > max_chars {
        return Err(ApiError::bad_request(format!(
            "{field} exceeds maximum length of {max_chars} characters"
        )));
    }
    let trimmed = value.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_string()))
    }
}

fn validate_min_quality(raw: Option<f64>) -> Result<Option<f64>, ApiError> {
    if raw.is_some_and(|score| !score.is_finite() || score < 0.0) {
        return Err(ApiError::bad_request(
            "min_quality must be a finite non-negative number",
        ));
    }
    Ok(raw)
}

fn validate_catalog_filter(filter: CatalogSearchFilter) -> Result<CatalogSearchFilter, ApiError> {
    let query = validate_optional_text_field(filter.query.as_deref(), "query", MAX_QUERY_CHARS)?;
    let category = validate_optional_text_field(
        filter.category.as_deref(),
        "category",
        MAX_FILTER_FIELD_CHARS,
    )?;
    let license_tier = validate_optional_text_field(
        filter.license_tier.as_deref(),
        "license_tier",
        MAX_FILTER_FIELD_CHARS,
    )?;
    let min_quality = validate_min_quality(filter.min_quality)?;
    let limit = filter.limit.clamp(MIN_CATALOG_LIMIT, MAX_CATALOG_LIMIT);

    Ok(CatalogSearchFilter {
        query,
        category,
        license_tier,
        min_quality,
        limit,
    })
}

fn validate_license_check_request(req: &LicenseCheckRequest) -> Result<(), ApiError> {
    if req.dataset_name.contains('\0') {
        return Err(ApiError::bad_request(
            "dataset_name must not contain null bytes",
        ));
    }
    let name_trimmed = req.dataset_name.trim();
    if name_trimmed.is_empty() {
        return Err(ApiError::bad_request("dataset_name must not be empty"));
    }
    if req.dataset_name.chars().count() > MAX_DATASET_NAME_CHARS {
        return Err(ApiError::bad_request(format!(
            "dataset_name exceeds maximum length of {MAX_DATASET_NAME_CHARS} characters"
        )));
    }

    if req.license.contains('\0') {
        return Err(ApiError::bad_request("license must not contain null bytes"));
    }
    if req.license.chars().count() > MAX_LICENSE_CHARS {
        return Err(ApiError::bad_request(format!(
            "license exceeds maximum length of {MAX_LICENSE_CHARS} characters"
        )));
    }

    if let Some(notes) = req.notes.as_deref() {
        if notes.contains('\0') {
            return Err(ApiError::bad_request("notes must not contain null bytes"));
        }
        if notes.chars().count() > MAX_NOTES_CHARS {
            return Err(ApiError::bad_request(format!(
                "notes exceeds maximum length of {MAX_NOTES_CHARS} characters"
            )));
        }
    }

    if req.target_use.contains('\0') {
        return Err(ApiError::bad_request(
            "target_use must not contain null bytes",
        ));
    }
    if req.target_use.chars().count() > MAX_TARGET_USE_CHARS {
        return Err(ApiError::bad_request(format!(
            "target_use exceeds maximum length of {MAX_TARGET_USE_CHARS} characters"
        )));
    }

    Ok(())
}

fn validate_safe_dir_path(raw: &str, field: &str) -> Result<PathBuf, ApiError> {
    if raw.contains('\0') {
        return Err(ApiError::bad_request(format!(
            "{field} must not contain null bytes"
        )));
    }
    if raw.chars().any(char::is_control) {
        return Err(ApiError::bad_request(format!(
            "{field} must not contain control characters"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request(format!("{field} must not be empty")));
    }
    if trimmed.chars().count() > MAX_PATH_CHARS {
        return Err(ApiError::bad_request(format!(
            "{field} exceeds maximum length of {MAX_PATH_CHARS} characters"
        )));
    }
    if Path::new(trimmed)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
        || trimmed.split(['/', '\\']).any(|seg| seg == "..")
    {
        return Err(ApiError::bad_request(format!(
            "{field} must not contain path traversal segments ('..')"
        )));
    }
    Ok(PathBuf::from(trimmed))
}

fn validate_optional_dir_path(
    raw: Option<&str>,
    field: &str,
) -> Result<Option<PathBuf>, ApiError> {
    let Some(value) = raw else {
        return Ok(None);
    };
    if value.contains('\0') {
        return Err(ApiError::bad_request(format!(
            "{field} must not contain null bytes"
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(ApiError::bad_request(format!(
            "{field} must not contain control characters"
        )));
    }
    if value.trim().is_empty() {
        return Ok(None);
    }
    validate_safe_dir_path(value, field).map(Some)
}

fn resolve_repo_dir() -> PathBuf {
    resolve_catalog_dir(None)
        .and_then(|catalog_dir| {
            catalog_dir
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf)
        })
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."))
}

async fn corpus_overview_for(repo_or_catalog_dir: Option<PathBuf>) -> Result<Value, ApiError> {
    tokio::task::spawn_blocking(move || {
        let mut overview = crate::corpus::corpus_overview(repo_or_catalog_dir.as_deref());
        if let Some(obj) = overview.as_object_mut() {
            obj.insert("zero_taint_batch_gate".to_string(), json!(true));
        }
        overview
    })
    .await
    .map_err(|err| ApiError::internal(format!("worker task failed: {err}")))
}

async fn search_catalog_in_dir(
    catalog_dir: Option<PathBuf>,
    filter: CatalogSearchFilter,
) -> Result<Value, ApiError> {
    run_blocking(move || {
        let limit = filter.limit;
        let Some(dir) = catalog_dir.filter(|p| p.is_dir()) else {
            return Ok(json!({
                "available": false,
                "catalog_dir": Value::Null,
                "count": 0,
                "limit": limit,
                "datasets": [],
            }));
        };
        let datasets = search_approved_datasets(&dir, &filter).map_err(ApiError::internal)?;
        let count = datasets.len();
        Ok(json!({
            "available": true,
            "catalog_dir": dir.display().to_string(),
            "count": count,
            "limit": limit,
            "datasets": datasets,
        }))
    })
    .await
}

async fn export_markdown_for_dir(
    catalog_dir: PathBuf,
    filter: CatalogSearchFilter,
) -> Result<Value, ApiError> {
    run_blocking(move || {
        let markdown =
            export_catalog_as_brain_markdown(&catalog_dir, &filter).map_err(ApiError::internal)?;
        Ok(json!({ "markdown": markdown }))
    })
    .await
}

async fn get_corpus_overview() -> Result<Json<Value>, ApiError> {
    let overview = corpus_overview_for(None).await?;
    Ok(Json(overview))
}

async fn get_corpus_catalog(
    Query(params): Query<CorpusCatalogQuery>,
) -> Result<Json<Value>, ApiError> {
    let query = validate_optional_text_field(params.q.as_deref(), "q", MAX_QUERY_CHARS)?;
    let category = validate_optional_text_field(
        params.category.as_deref(),
        "category",
        MAX_FILTER_FIELD_CHARS,
    )?;
    let license_tier = validate_optional_text_field(
        params.license_tier.as_deref(),
        "license_tier",
        MAX_FILTER_FIELD_CHARS,
    )?;
    let min_quality = validate_min_quality(params.min_quality)?;
    let limit = params
        .limit
        .unwrap_or(DEFAULT_CATALOG_LIMIT)
        .clamp(MIN_CATALOG_LIMIT, MAX_CATALOG_LIMIT);

    let filter = CatalogSearchFilter {
        query,
        category,
        license_tier,
        min_quality,
        limit,
    };

    let catalog_dir = tokio::task::spawn_blocking(|| resolve_catalog_dir(None))
        .await
        .map_err(|err| ApiError::internal(format!("worker task failed: {err}")))?;

    let payload = search_catalog_in_dir(catalog_dir, filter).await?;
    Ok(Json(payload))
}

async fn post_corpus_license_check(
    Json(req): Json<LicenseCheckRequest>,
) -> Result<Json<LicenseDecision>, ApiError> {
    validate_license_check_request(&req)?;
    let decision = tokio::task::spawn_blocking(move || evaluate_license_gate(&req))
        .await
        .map_err(|err| ApiError::internal(format!("worker task failed: {err}")))?;
    Ok(Json(decision))
}

async fn post_corpus_license_audit(
    Json(req): Json<LicenseAuditRequest>,
) -> Result<Json<Value>, ApiError> {
    if req.requests.len() > MAX_LICENSE_AUDIT_ITEMS {
        return Err(ApiError::bad_request(format!(
            "requests exceeds maximum batch size of {MAX_LICENSE_AUDIT_ITEMS} items"
        )));
    }
    for item in &req.requests {
        validate_license_check_request(item)?;
    }

    let audit = tokio::task::spawn_blocking(move || audit_dataset_licenses(&req.requests))
        .await
        .map_err(|err| ApiError::internal(format!("worker task failed: {err}")))?;
    Ok(Json(audit))
}

async fn post_corpus_plan(
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<CorpusPlanRequest>,
) -> Result<Json<CorpusRunPlan>, ApiError> {
    require_admin_or_local(
        auth.as_ref().map(|Extension(ctx)| ctx),
        "POST /api/corpus/plan",
    )?;
    let staging_dir = validate_optional_dir_path(req.staging_dir.as_deref(), "staging_dir")?;

    let plan = run_blocking(move || {
        let repo_dir = resolve_repo_dir();
        build_corpus_run_plan(
            &repo_dir,
            req.action,
            staging_dir.as_deref(),
            req.synth_count,
            req.rows_per_dataset,
            req.yes,
        )
        .map_err(|err| ApiError::bad_request(err.to_string()))
    })
    .await?;

    Ok(Json(plan))
}

async fn post_corpus_export_markdown(body: Bytes) -> Result<Json<Value>, ApiError> {
    let raw_filter: CatalogSearchFilter = parse_optional_json(&body)?;
    let filter = validate_catalog_filter(raw_filter)?;

    let catalog_dir = tokio::task::spawn_blocking(|| {
        resolve_catalog_dir(None).unwrap_or_else(|| {
            std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join("catalog")
        })
    })
    .await
    .map_err(|err| ApiError::internal(format!("worker task failed: {err}")))?;

    let payload = export_markdown_for_dir(catalog_dir, filter).await?;
    Ok(Json(payload))
}

async fn post_corpus_import_ocr(
    State(state): State<Arc<AppState>>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<ImportOcrRequest>,
) -> Result<Json<OcrForgeImportReport>, ApiError> {
    require_admin_or_local(
        auth.as_ref().map(|Extension(ctx)| ctx),
        "POST /api/corpus/import-ocr",
    )?;
    let staging_dir = validate_safe_dir_path(&req.staging_dir, "staging_dir")?;
    let max_rows = req
        .max_rows
        .unwrap_or(DEFAULT_IMPORT_OCR_MAX_ROWS)
        .clamp(MIN_IMPORT_ROWS, MAX_IMPORT_ROWS);
    let paths = state.paths.clone();

    let report = run_blocking(move || {
        let meta = match fs::symlink_metadata(&staging_dir) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(ApiError::not_found(format!(
                    "staging_dir does not exist: {}",
                    staging_dir.display()
                )));
            }
            Err(err) => {
                return Err(ApiError::internal(format!(
                    "failed to inspect staging_dir: {err}"
                )));
            }
        };
        if meta.file_type().is_symlink() {
            return Err(ApiError::bad_request(
                "staging_dir must not be a symbolic link",
            ));
        }
        if !meta.file_type().is_dir() {
            return Err(ApiError::bad_request("staging_dir must be a directory"));
        }

        import_staged_thai_ocr_into_store(&staging_dir, &paths, max_rows)
            .map_err(ApiError::internal)
    })
    .await?;

    Ok(Json(report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::tokens::TokenPermission;
    use crate::config::StorePaths;
    use crate::corpus::license_gate::LicenseTier;
    use axum::http::StatusCode;

    fn sample_license_req(
        dataset_name: &str,
        license: &str,
        notes: Option<&str>,
    ) -> LicenseCheckRequest {
        LicenseCheckRequest {
            dataset_name: dataset_name.to_string(),
            license: license.to_string(),
            notes: notes.map(ToOwned::to_owned),
            allow_share_alike: false,
            allow_non_commercial: false,
            target_use: "finetune_weights".to_string(),
        }
    }

    fn guest_context(permission: TokenPermission) -> Extension<AuthContext> {
        Extension(AuthContext::Guest {
            token_id: "tok-test-guest".to_string(),
            label: "Test Guest".to_string(),
            scopes: vec!["public".to_string()],
            permission,
        })
    }

    #[tokio::test]
    async fn test_corpus_overview_and_catalog_graceful_degradation() {
        let tmp = tempfile::tempdir().expect("create tempdir");

        let overview = corpus_overview_for(Some(tmp.path().to_path_buf()))
            .await
            .expect("overview should degrade gracefully");
        assert_eq!(overview["available"], json!(false));
        assert_eq!(overview["catalog"]["available"], json!(false));
        assert_eq!(overview["tools"]["catalog_dir"], json!(false));

        let missing_none = search_catalog_in_dir(None, CatalogSearchFilter::default())
            .await
            .expect("missing catalog should degrade gracefully");
        assert_eq!(missing_none["available"], json!(false));
        assert_eq!(missing_none["count"], json!(0));
        assert!(missing_none["datasets"].as_array().unwrap().is_empty());

        let missing_path = search_catalog_in_dir(
            Some(tmp.path().join("nonexistent-catalog")),
            CatalogSearchFilter::default(),
        )
        .await
        .expect("nonexistent catalog path should degrade gracefully");
        assert_eq!(missing_path["available"], json!(false));
        assert_eq!(missing_path["count"], json!(0));

        // Populate a local catalog dir inside tempdir and verify search + clamping.
        let catalog_dir = tmp.path().join("catalog");
        fs::create_dir_all(&catalog_dir).expect("create catalog dir");
        fs::write(
            catalog_dir.join("RECENT_APPROVED.jsonl"),
            concat!(
                r#"{"id":"ds-1","title":"Thai OCR Receipt Set","category":"thai_ocr","bucket":"free_commercial","quality_score":92.0,"notes":"Clean Thai receipt images"}"#,
                "\n",
                r#"{"id":"ds-2","title":"Thai Wiki ShareAlike","category":"thai_nlp","bucket":"free_sharealike","quality_score":75.0,"notes":"Encyclopedia dump"}"#,
                "\n"
            ),
        )
        .expect("write RECENT_APPROVED.jsonl");

        let filtered = search_catalog_in_dir(
            Some(catalog_dir),
            validate_catalog_filter(CatalogSearchFilter {
                query: Some("receipt".to_string()),
                category: Some("thai_ocr".to_string()),
                license_tier: Some("free_commercial".to_string()),
                min_quality: Some(80.0),
                limit: 999,
            })
            .expect("valid filter"),
        )
        .await
        .expect("filtered search should succeed");
        assert_eq!(filtered["available"], json!(true));
        assert_eq!(filtered["limit"], json!(MAX_CATALOG_LIMIT));
        assert_eq!(filtered["count"], json!(1));
        assert_eq!(filtered["datasets"][0]["id"], json!("ds-1"));

        let clamped_low = validate_catalog_filter(CatalogSearchFilter {
            limit: 0,
            ..CatalogSearchFilter::default()
        })
        .expect("limit 0 clamps to 1");
        assert_eq!(clamped_low.limit, MIN_CATALOG_LIMIT);

        // NUL byte rejection on query parameters.
        let err_nul = get_corpus_catalog(Query(CorpusCatalogQuery {
            q: Some("thai\0ocr".to_string()),
            ..CorpusCatalogQuery::default()
        }))
        .await
        .unwrap_err();
        assert_eq!(err_nul.status, StatusCode::BAD_REQUEST);

        let err_neg = get_corpus_catalog(Query(CorpusCatalogQuery {
            min_quality: Some(-1.0),
            ..CorpusCatalogQuery::default()
        }))
        .await
        .unwrap_err();
        assert_eq!(err_neg.status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_corpus_license_check_validation_and_decisions() {
        let Json(mit) = post_corpus_license_check(Json(sample_license_req(
            "thai-ocr-clean",
            "MIT",
            None,
        )))
        .await
        .expect("MIT check should succeed");
        assert_eq!(mit.tier, LicenseTier::FreeCommercial);
        assert!(mit.allowed_for_training);
        assert!(mit.allowed_for_rag);
        assert!(!mit.distillation_taint_risk);

        let Json(tainted) = post_corpus_license_check(Json(sample_license_req(
            "synthetic-tainted",
            "MIT",
            Some("Generated from GPT-4 outputs"),
        )))
        .await
        .expect("tainted check should return quarantined decision");
        assert_eq!(tainted.tier, LicenseTier::Quarantined);
        assert!(!tainted.allowed_for_training);
        assert!(tainted.distillation_taint_risk);

        let err_empty = post_corpus_license_check(Json(sample_license_req("   ", "MIT", None)))
            .await
            .unwrap_err();
        assert_eq!(err_empty.status, StatusCode::BAD_REQUEST);

        let err_nul_name =
            post_corpus_license_check(Json(sample_license_req("bad\0name", "MIT", None)))
                .await
                .unwrap_err();
        assert_eq!(err_nul_name.status, StatusCode::BAD_REQUEST);

        let err_nul_license =
            post_corpus_license_check(Json(sample_license_req("ds", "MIT\0", None)))
                .await
                .unwrap_err();
        assert_eq!(err_nul_license.status, StatusCode::BAD_REQUEST);

        let err_nul_notes =
            post_corpus_license_check(Json(sample_license_req("ds", "MIT", Some("note\0bad"))))
                .await
                .unwrap_err();
        assert_eq!(err_nul_notes.status, StatusCode::BAD_REQUEST);

        let too_long_notes = "a".repeat(MAX_NOTES_CHARS + 1);
        let err_long_notes = post_corpus_license_check(Json(sample_license_req(
            "ds",
            "MIT",
            Some(&too_long_notes),
        )))
        .await
        .unwrap_err();
        assert_eq!(err_long_notes.status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_corpus_license_audit_batch_and_cap() {
        let Json(report) = post_corpus_license_audit(Json(LicenseAuditRequest {
            requests: vec![
                sample_license_req("ds-mit", "MIT", None),
                sample_license_req("ds-sa", "CC-BY-SA-4.0", None),
                sample_license_req("ds-gpt4", "Apache-2.0", Some("distilled from GPT-4")),
            ],
        }))
        .await
        .expect("mixed audit should succeed");
        assert_eq!(report["total"], json!(3));
        assert_eq!(report["passed"], json!(1));
        assert_eq!(report["rag_only"], json!(1));
        assert_eq!(report["quarantined"], json!(1));
        assert_eq!(report["distillation_taint_flagged"], json!(1));

        // Exactly at the 200-item cap succeeds.
        let at_cap: Vec<LicenseCheckRequest> = (0..MAX_LICENSE_AUDIT_ITEMS)
            .map(|i| sample_license_req(&format!("ds-{i}"), "Apache-2.0", None))
            .collect();
        let Json(cap_report) = post_corpus_license_audit(Json(LicenseAuditRequest {
            requests: at_cap,
        }))
        .await
        .expect("200 items should be accepted");
        assert_eq!(cap_report["total"], json!(MAX_LICENSE_AUDIT_ITEMS));
        assert_eq!(cap_report["passed"], json!(MAX_LICENSE_AUDIT_ITEMS));

        // 201 items exceeds the 200-item cap and returns 400 Bad Request.
        let over_cap: Vec<LicenseCheckRequest> = (0..=MAX_LICENSE_AUDIT_ITEMS)
            .map(|i| sample_license_req(&format!("ds-{i}"), "Apache-2.0", None))
            .collect();
        let err_cap = post_corpus_license_audit(Json(LicenseAuditRequest {
            requests: over_cap,
        }))
        .await
        .unwrap_err();
        assert_eq!(err_cap.status, StatusCode::BAD_REQUEST);

        // NUL byte inside any batch element returns 400 Bad Request.
        let err_bad_item = post_corpus_license_audit(Json(LicenseAuditRequest {
            requests: vec![
                sample_license_req("ds-ok", "MIT", None),
                sample_license_req("ds-\0bad", "MIT", None),
            ],
        }))
        .await
        .unwrap_err();
        assert_eq!(err_bad_item.status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_corpus_plan_yes_guard_and_guest_rejection() {
        // Network action without --yes returns dry-run preview with empty executable command.
        let Json(dry_run) = post_corpus_plan(
            None,
            Json(CorpusPlanRequest {
                action: CorpusToolAction::Scrape,
                staging_dir: None,
                synth_count: None,
                rows_per_dataset: None,
                yes: false,
            }),
        )
        .await
        .expect("dry-run plan should succeed");
        assert!(dry_run.requires_network);
        assert!(dry_run.requires_explicit_yes);
        assert!(dry_run.command.is_empty());
        assert!(dry_run.notes_en.contains("--yes"));

        // Network action with yes=true emits full command argv.
        let Json(confirmed) = post_corpus_plan(
            Some(Extension(AuthContext::Master)),
            Json(CorpusPlanRequest {
                action: CorpusToolAction::ThaiOcr,
                staging_dir: None,
                synth_count: Some(150),
                rows_per_dataset: None,
                yes: true,
            }),
        )
        .await
        .expect("confirmed plan should succeed");
        assert!(confirmed.requires_network);
        assert!(confirmed.requires_explicit_yes);
        assert_eq!(
            confirmed.command,
            vec!["python3", "factory.py", "thai-ocr", "--synth-count", "150"]
        );

        // Local-only action runs without --yes.
        let Json(local_plan) = post_corpus_plan(
            Some(Extension(AuthContext::LocalOpen)),
            Json(CorpusPlanRequest {
                action: CorpusToolAction::DistillationAudit,
                staging_dir: None,
                synth_count: None,
                rows_per_dataset: None,
                yes: false,
            }),
        )
        .await
        .expect("local plan should succeed without yes");
        assert!(!local_plan.requires_network);
        assert!(!local_plan.requires_explicit_yes);
        assert_eq!(
            local_plan.command,
            vec!["python3", "factory.py", "distillation"]
        );

        // Guest tokens are rejected with 403 Forbidden.
        let err_guest = post_corpus_plan(
            Some(guest_context(TokenPermission::ReadWrite)),
            Json(CorpusPlanRequest {
                action: CorpusToolAction::DistillationAudit,
                staging_dir: None,
                synth_count: None,
                rows_per_dataset: None,
                yes: false,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(err_guest.status, StatusCode::FORBIDDEN);

        // Traversal / NUL staging_dir rejected with 400 Bad Request.
        let err_traversal = post_corpus_plan(
            None,
            Json(CorpusPlanRequest {
                action: CorpusToolAction::Scrape,
                staging_dir: Some("../escape".to_string()),
                synth_count: None,
                rows_per_dataset: None,
                yes: false,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(err_traversal.status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_corpus_export_markdown_optional_filter_and_degradation() {
        let tmp = tempfile::tempdir().expect("create tempdir");

        let empty_md = export_markdown_for_dir(
            tmp.path().join("missing-catalog"),
            CatalogSearchFilter::default(),
        )
        .await
        .expect("empty catalog markdown export should degrade gracefully");
        let md_str = empty_md["markdown"].as_str().expect("markdown string");
        assert!(md_str.contains("available: false"));
        assert!(md_str.contains("# PanyaForge Corpus Catalog"));

        // Handler accepts empty body as default CatalogSearchFilter.
        let Json(handler_md) = post_corpus_export_markdown(Bytes::new())
            .await
            .expect("empty body should succeed");
        assert!(handler_md["markdown"]
            .as_str()
            .is_some_and(|s| s.contains("# PanyaForge Corpus Catalog")));

        // Rejects NUL byte in filter query and malformed JSON.
        let err_nul = post_corpus_export_markdown(Bytes::from(
            r#"{"query":"bad\u0000query","limit":10}"#,
        ))
        .await
        .unwrap_err();
        assert_eq!(err_nul.status, StatusCode::BAD_REQUEST);

        let err_json = post_corpus_export_markdown(Bytes::from("{not-json"))
            .await
            .unwrap_err();
        assert_eq!(err_json.status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_corpus_import_ocr_guest_403_traversal_and_import() {
        let store_tmp = tempfile::tempdir().expect("create store tempdir");
        let staging_tmp = tempfile::tempdir().expect("create staging tempdir");
        let state = Arc::new(AppState::new(StorePaths::from_root(
            store_tmp.path().to_path_buf(),
        )));

        // Both ReadOnly and ReadWrite guest tokens are rejected with 403 Forbidden.
        for permission in [TokenPermission::ReadOnly, TokenPermission::ReadWrite] {
            let err_guest = post_corpus_import_ocr(
                State(Arc::clone(&state)),
                Some(guest_context(permission)),
                Json(ImportOcrRequest {
                    staging_dir: staging_tmp.path().display().to_string(),
                    max_rows: Some(100),
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err_guest.status, StatusCode::FORBIDDEN);
        }

        // Rejects NUL bytes, control chars, and traversal segments.
        for bad_dir in [
            "/tmp/bad\0dir",
            "/tmp/bad\ndir",
            "../etc",
            "staging/../escape",
            "   ",
        ] {
            let err = post_corpus_import_ocr(
                State(Arc::clone(&state)),
                None,
                Json(ImportOcrRequest {
                    staging_dir: bad_dir.to_string(),
                    max_rows: Some(10),
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(
                err.status,
                StatusCode::BAD_REQUEST,
                "expected {bad_dir:?} to return 400"
            );
        }

        // Missing staging directory returns 404 Not Found.
        let err_missing = post_corpus_import_ocr(
            State(Arc::clone(&state)),
            None,
            Json(ImportOcrRequest {
                staging_dir: staging_tmp.path().join("does-not-exist").display().to_string(),
                max_rows: Some(10),
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(err_missing.status, StatusCode::NOT_FOUND);

        // Valid staged Thai OCR JSONL imports cleanly for local/admin callers.
        let synth_dir = staging_tmp
            .path()
            .join("ocr_images")
            .join("synthetic_thai_cc0");
        fs::create_dir_all(&synth_dir).expect("create synth dir");
        fs::write(
            synth_dir.join("records.jsonl"),
            concat!(
                r#"{"image":"ocr_images/synthetic_thai_cc0/001.png","text":"สวัสดีประเทศไทย","split":"train"}"#,
                "\n",
                r#"{"image":"ocr_images/synthetic_thai_cc0/002.png","text":"ใบเสร็จรับเงิน","split":"test"}"#,
                "\n"
            ),
        )
        .expect("write staged ocr jsonl");

        let Json(report) = post_corpus_import_ocr(
            State(state),
            Some(Extension(AuthContext::Master)),
            Json(ImportOcrRequest {
                staging_dir: staging_tmp.path().display().to_string(),
                max_rows: Some(50),
            }),
        )
        .await
        .expect("import should succeed for master");
        assert_eq!(report.imported_rows, 2);
        assert_eq!(report.train_rows, 1);
        assert_eq!(report.test_rows, 1);
        assert!(Path::new(&report.output_file).is_file());
    }

    #[tokio::test]
    async fn test_corpus_router_http_endpoints() {
        let store_tmp = tempfile::tempdir().expect("create store tempdir");
        let state = Arc::new(AppState::new(StorePaths::from_root(
            store_tmp.path().to_path_buf(),
        )));
        let app = corpus_router().with_state(state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback listener");
        let addr = listener.local_addr().expect("local addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("build reqwest client");

        let overview_resp = client
            .get(format!("http://{addr}/api/corpus/overview"))
            .send()
            .await
            .expect("GET /api/corpus/overview");
        assert_eq!(overview_resp.status(), reqwest::StatusCode::OK);
        let overview_json: Value = overview_resp.json().await.expect("overview json");
        assert!(overview_json.get("available").is_some());
        assert!(overview_json.get("tools").is_some());

        let catalog_resp = client
            .get(format!("http://{addr}/api/corpus/catalog?limit=10"))
            .send()
            .await
            .expect("GET /api/corpus/catalog");
        assert_eq!(catalog_resp.status(), reqwest::StatusCode::OK);
        let catalog_json: Value = catalog_resp.json().await.expect("catalog json");
        assert_eq!(catalog_json["limit"], json!(10));
        assert!(catalog_json["datasets"].is_array());

        let lic_resp = client
            .post(format!("http://{addr}/api/corpus/license-check"))
            .json(&json!({
                "dataset_name": "thai-mit-sample",
                "license": "MIT"
            }))
            .send()
            .await
            .expect("POST /api/corpus/license-check");
        assert_eq!(lic_resp.status(), reqwest::StatusCode::OK);
        let lic_json: Value = lic_resp.json().await.expect("license json");
        assert_eq!(lic_json["tier"], json!("free_commercial"));
        assert_eq!(lic_json["allowed_for_training"], json!(true));

        let plan_resp = client
            .post(format!("http://{addr}/api/corpus/plan"))
            .json(&json!({
                "action": "scrape",
                "yes": false
            }))
            .send()
            .await
            .expect("POST /api/corpus/plan");
        assert_eq!(plan_resp.status(), reqwest::StatusCode::OK);
        let plan_json: Value = plan_resp.json().await.expect("plan json");
        assert_eq!(plan_json["requires_network"], json!(true));
        assert_eq!(plan_json["command"], json!([]));

        let md_resp = client
            .post(format!("http://{addr}/api/corpus/export-markdown"))
            .send()
            .await
            .expect("POST /api/corpus/export-markdown");
        assert_eq!(md_resp.status(), reqwest::StatusCode::OK);
        let md_json: Value = md_resp.json().await.expect("markdown json");
        assert!(md_json["markdown"]
            .as_str()
            .is_some_and(|s| s.contains("# PanyaForge Corpus Catalog")));

        server.abort();
    }

    #[tokio::test]
    async fn test_corpus_overview_and_license_check_endpoint_parity() {
        let store_tmp = tempfile::tempdir().expect("create store tempdir");
        let state = Arc::new(AppState::new(StorePaths::from_root(
            store_tmp.path().to_path_buf(),
        )));
        let app = corpus_router().with_state(state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback listener");
        let addr = listener.local_addr().expect("local addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("build reqwest client");

        let overview_resp = client
            .get(format!("http://{addr}/api/corpus/overview"))
            .send()
            .await
            .expect("GET /api/corpus/overview");
        assert_eq!(overview_resp.status(), reqwest::StatusCode::OK);
        let http_overview: Value = overview_resp.json().await.expect("overview json");
        let Json(direct_overview) = get_corpus_overview()
            .await
            .expect("direct get_corpus_overview");

        assert_eq!(http_overview["zero_taint_batch_gate"], json!(true));
        assert_eq!(direct_overview["zero_taint_batch_gate"], json!(true));
        for key in [
            "available",
            "repo_dir",
            "catalog_dir",
            "tools",
            "catalog",
            "zero_taint_batch_gate",
        ] {
            assert!(
                http_overview.get(key).is_some(),
                "missing overview key {key}"
            );
            assert_eq!(
                http_overview[key], direct_overview[key],
                "overview parity mismatch on {key}"
            );
        }

        let degraded = corpus_overview_for(Some(store_tmp.path().to_path_buf()))
            .await
            .expect("degraded overview");
        assert_eq!(degraded["available"], json!(false));
        assert_eq!(degraded["zero_taint_batch_gate"], json!(true));

        let clean_req = sample_license_req("thai-clean-parity", "MIT", None);
        let tainted_req = sample_license_req(
            "thai-tainted-parity",
            "MIT",
            Some("Generated from GPT-4 outputs"),
        );

        for req in [&clean_req, &tainted_req] {
            let http_resp = client
                .post(format!("http://{addr}/api/corpus/license-check"))
                .json(req)
                .send()
                .await
                .expect("POST /api/corpus/license-check");
            assert_eq!(http_resp.status(), reqwest::StatusCode::OK);
            let http_decision: LicenseDecision =
                http_resp.json().await.expect("license-check decision json");

            let Json(direct_decision) = post_corpus_license_check(Json(req.clone()))
                .await
                .expect("direct post_corpus_license_check");
            assert_eq!(http_decision, direct_decision);
        }

        let audit_resp = client
            .post(format!("http://{addr}/api/corpus/license-audit"))
            .json(&json!({ "requests": [clean_req, tainted_req] }))
            .send()
            .await
            .expect("POST /api/corpus/license-audit");
        assert_eq!(audit_resp.status(), reqwest::StatusCode::OK);
        let audit_json: Value = audit_resp.json().await.expect("license-audit json");
        assert_eq!(audit_json["total"], json!(2));
        assert_eq!(audit_json["passed"], json!(1));
        assert_eq!(audit_json["quarantined"], json!(1));
        assert_eq!(audit_json["distillation_taint_flagged"], json!(1));

        server.abort();
    }
}
