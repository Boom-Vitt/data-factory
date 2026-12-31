//! Phase 75: Zero-Dependency Prometheus/OpenMetrics & Latency Histogram Engine.
//!
//! Provides a thread-safe, 100% Pure Rust observability and SLO evaluation subsystem:
//! - [`LatencyHistogram`]: deterministic fixed-bucket latency histogram (`1ms..5000ms, +Inf`)
//!   paired with a bounded exact-sample circular ring buffer for accurate `p50`, `p95`, `p99`,
//!   `min`, `max`, and `mean`.
//! - [`MetricsRegistry`]: multi-route / multi-scope latency tracking, KV-cache hit/miss counters,
//!   request/error counters, firewall block counters, active agent & suspended task gauges,
//!   memory staleness/rot gauges, and contradiction counters.
//! - [`SloPolicy`] & [`evaluate_slo_budgets`]: deterministic SLO error-budget & burn-rate
//!   evaluation emitting bilingual EN + TH [`SloStatusReport`] and [`SloAlert`] diagnostics.
//! - [`render_prometheus_text`] & [`render_prometheus_text_scoped`]: strict OpenMetrics /
//!   Prometheus text exposition renderer with label-injection & newline-smuggling escaping,
//!   secret redaction (`crate::redact::redact_secrets`), deterministic sorting, and fail-closed
//!   scope isolation (`crate::brain::tokens::narrow_scopes`).

use crate::brain::tokens::narrow_scopes;
use crate::redact::redact_secrets;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Duration;

/// Default deterministic fixed latency bucket upper bounds in milliseconds (`+Inf` is appended automatically).
pub const DEFAULT_LATENCY_BUCKETS_MS: [f64; 10] = [
    1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 5000.0,
];

/// Default capacity of the bounded exact-sample ring buffer per histogram.
pub const DEFAULT_RING_CAPACITY: usize = 4_096;

/// Maximum permitted ring buffer capacity to keep memory usage bounded.
pub const MAX_RING_CAPACITY: usize = 65_536;

/// Maximum number of Unicode scalar values retained in a metric label value.
pub const MAX_LABEL_VALUE_CHARS: usize = 256;

/// Maximum number of characters allowed in a metric or label name.
pub const MAX_IDENTIFIER_CHARS: usize = 128;

/// Default Prometheus metric name prefix.
pub const DEFAULT_METRIC_PREFIX: &str = "panyaforge";

const EPSILON_BUDGET: f64 = 1e-9;

fn read_lock<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(PoisonError::into_inner)
}

fn write_lock<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write().unwrap_or_else(PoisonError::into_inner)
}

fn normalize_non_neg_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

fn validate_non_negative_finite(value: f64, field: &str) -> Result<f64> {
    if value.is_nan() {
        bail!("{field} must not be NaN");
    }
    if !value.is_finite() {
        bail!("{field} must be finite (got {value})");
    }
    if value < 0.0 {
        bail!("{field} must be non-negative (got {value})");
    }
    Ok(normalize_non_neg_zero(value))
}

fn validate_finite(value: f64, field: &str) -> Result<f64> {
    if value.is_nan() {
        bail!("{field} must not be NaN");
    }
    if !value.is_finite() {
        bail!("{field} must be finite (got {value})");
    }
    Ok(normalize_non_neg_zero(value))
}

fn validate_positive_finite(value: f64, field: &str) -> Result<f64> {
    let v = validate_non_negative_finite(value, field)?;
    if v <= 0.0 {
        bail!("{field} must be strictly positive (got {value})");
    }
    Ok(v)
}

fn validate_ratio(value: f64, field: &str) -> Result<f64> {
    let v = validate_non_negative_finite(value, field)?;
    if v > 1.0 {
        bail!("{field} must be within [0.0, 1.0] (got {value})");
    }
    Ok(v)
}

fn validate_bucket_bounds(bounds: &[f64]) -> Result<Vec<f64>> {
    if bounds.is_empty() {
        bail!("histogram bucket bounds must not be empty");
    }
    let mut validated = Vec::with_capacity(bounds.len());
    let mut prev = 0.0_f64;
    for (idx, &bound) in bounds.iter().enumerate() {
        let v = validate_positive_finite(bound, &format!("bucket[{idx}]"))?;
        if idx > 0 && v <= prev {
            bail!(
                "histogram bucket bounds must be strictly increasing (bucket[{idx}]={v} <= {prev})"
            );
        }
        prev = v;
        validated.push(v);
    }
    Ok(validated)
}

fn validate_metric_name(name: &str) -> Result<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        bail!("metric name must not be empty");
    }
    if trimmed.len() > MAX_IDENTIFIER_CHARS {
        bail!("metric name exceeds {MAX_IDENTIFIER_CHARS} bytes");
    }
    let mut chars = trimmed.chars();
    let Some(first) = chars.next() else {
        bail!("metric name must not be empty");
    };
    if !(first.is_ascii_alphabetic() || first == '_' || first == ':') {
        bail!("invalid metric name {trimmed:?}: must start with [a-zA-Z_:]");
    }
    if !chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == ':') {
        bail!("invalid metric name {trimmed:?}: must match [a-zA-Z_:][a-zA-Z0-9_:]*");
    }
    Ok(trimmed.to_string())
}

fn validate_label_name(name: &str) -> Result<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        bail!("label name must not be empty");
    }
    if trimmed.len() > MAX_IDENTIFIER_CHARS {
        bail!("label name exceeds {MAX_IDENTIFIER_CHARS} bytes");
    }
    if trimmed.starts_with("__") {
        bail!("label name {trimmed:?} must not start with reserved '__' prefix");
    }
    let mut chars = trimmed.chars();
    let Some(first) = chars.next() else {
        bail!("label name must not be empty");
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        bail!("invalid label name {trimmed:?}: must start with [a-zA-Z_]");
    }
    if !chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_') {
        bail!("invalid label name {trimmed:?}: must match [a-zA-Z_][a-zA-Z0-9_]*");
    }
    Ok(trimmed.to_string())
}

/// Redact any embedded secrets and clamp length for a Prometheus label value.
///
/// This strips credentials (API keys, JWTs, bearer tokens, DB URL passwords, PEM keys)
/// before storing or rendering label metadata.
pub fn sanitize_label_value(raw: &str) -> String {
    let (redacted, _) = redact_secrets(raw);
    let truncated: String = redacted.chars().take(MAX_LABEL_VALUE_CHARS).collect();
    truncated
}

/// Escape a label value for strict OpenMetrics / Prometheus text exposition format.
///
/// - Redacts secrets first via [`crate::redact::redact_secrets`].
/// - Prevents Prometheus label injection and CRLF/newline metric smuggling by escaping
///   `\`, `"`, and line breaks (`\r\n`, `\n`, `\r` -> literal `\n`), replacing `\t` with space,
///   and stripping NUL bytes, Unicode line/paragraph separators (`U+2028`/`U+2029`), and other
///   control characters.
/// - Emits only spec-legal OpenMetrics escape sequences (`\\`, `\"`, `\n`).
pub fn escape_prometheus_label_value(raw: &str) -> String {
    let sanitized = sanitize_label_value(raw);
    let mut out = String::with_capacity(sanitized.len());
    let mut chars = sanitized.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    let _ = chars.next();
                }
                out.push_str("\\n");
            }
            '\n' => out.push_str("\\n"),
            '\t' => out.push(' '),
            '\0' | '\u{2028}' | '\u{2029}' => {}
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

fn escape_prometheus_help(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    let _ = chars.next();
                }
                out.push_str("\\n");
            }
            '\n' => out.push_str("\\n"),
            '\0' | '\u{2028}' | '\u{2029}' => {}
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

fn format_prom_float(value: f64) -> String {
    if !value.is_finite() {
        return "0".to_string();
    }
    let v = normalize_non_neg_zero(value);
    format!("{v}")
}

/// Fail-closed scope tag resolver backed by [`crate::brain::tokens::narrow_scopes`].
///
/// - Unrestricted callers (`allowed_scopes == None`) may omit a scope (`Ok(None)`) or provide a
///   validated single scope (`Ok(Some(scope))`).
/// - Scoped callers (`allowed_scopes == Some(allowlist)`) fail closed if `allowlist` is empty
///   or if `requested_scope` is outside `allowlist`. When `requested_scope` is omitted, the
///   first canonical allowed scope is selected deterministically.
pub fn resolve_metric_scope(
    requested_scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Option<String>> {
    let narrowed = narrow_scopes(requested_scope, allowed_scopes)?;
    match narrowed {
        None => Ok(None),
        Some(mut scopes) => {
            if scopes.is_empty() {
                bail!("forbidden scope: resolved scope set is empty");
            }
            // Deterministic canonical selection when multiple allowed scopes exist and no
            // explicit scope was requested.
            scopes.sort_by_key(|a| a.to_ascii_lowercase());
            Ok(Some(sanitize_label_value(&scopes[0])))
        }
    }
}

/// A single cumulative histogram bucket entry (`le: None` represents `+Inf`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistogramBucket {
    pub le: Option<f64>,
    pub cumulative_count: u64,
}

/// Immutable point-in-time snapshot of a [`LatencyHistogram`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatencySnapshot {
    pub count: u64,
    pub sum_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub ring_samples: usize,
    pub buckets: Vec<HistogramBucket>,
}

#[derive(Debug, Clone)]
struct HistogramState {
    bounds_ms: Vec<f64>,
    /// Non-cumulative per-bucket counts; index `bounds_ms.len()` is the overflow (`> last_bound`) bucket.
    per_bucket_counts: Vec<u64>,
    count: u64,
    sum_ms: f64,
    min_ms: Option<f64>,
    max_ms: Option<f64>,
    ring: Vec<f64>,
    ring_cursor: usize,
    ring_capacity: usize,
}

impl HistogramState {
    fn new(bounds_ms: Vec<f64>, ring_capacity: usize) -> Self {
        let bucket_slots = bounds_ms.len() + 1;
        Self {
            bounds_ms,
            per_bucket_counts: vec![0; bucket_slots],
            count: 0,
            sum_ms: 0.0,
            min_ms: None,
            max_ms: None,
            ring: Vec::with_capacity(ring_capacity.min(1_024)),
            ring_cursor: 0,
            ring_capacity,
        }
    }

    fn record_valid(&mut self, latency_ms: f64) {
        let idx = self
            .bounds_ms
            .partition_point(|&bound| bound < latency_ms);
        self.per_bucket_counts[idx] = self.per_bucket_counts[idx].saturating_add(1);
        self.count = self.count.saturating_add(1);
        self.sum_ms += latency_ms;
        self.min_ms = Some(match self.min_ms {
            Some(cur) => cur.min(latency_ms),
            None => latency_ms,
        });
        self.max_ms = Some(match self.max_ms {
            Some(cur) => cur.max(latency_ms),
            None => latency_ms,
        });

        if self.ring.len() < self.ring_capacity {
            self.ring.push(latency_ms);
        } else {
            self.ring[self.ring_cursor] = latency_ms;
            self.ring_cursor = (self.ring_cursor + 1) % self.ring_capacity;
        }
    }

    fn snapshot(&self) -> LatencySnapshot {
        let mut cumulative = 0u64;
        let mut buckets = Vec::with_capacity(self.bounds_ms.len() + 1);
        for (i, &bound) in self.bounds_ms.iter().enumerate() {
            cumulative = cumulative.saturating_add(self.per_bucket_counts[i]);
            buckets.push(HistogramBucket {
                le: Some(bound),
                cumulative_count: cumulative,
            });
        }
        cumulative = cumulative.saturating_add(self.per_bucket_counts[self.bounds_ms.len()]);
        buckets.push(HistogramBucket {
            le: None,
            cumulative_count: cumulative,
        });

        let (min_ms, max_ms, mean_ms, p50_ms, p95_ms, p99_ms) = if self.count == 0 {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        } else {
            let mut sorted = self.ring.clone();
            sorted.sort_by(f64::total_cmp);
            (
                self.min_ms.unwrap_or(0.0),
                self.max_ms.unwrap_or(0.0),
                self.sum_ms / (self.count as f64),
                quantile_sorted(&sorted, 0.50),
                quantile_sorted(&sorted, 0.95),
                quantile_sorted(&sorted, 0.99),
            )
        };

        LatencySnapshot {
            count: self.count,
            sum_ms: normalize_non_neg_zero(self.sum_ms),
            min_ms: normalize_non_neg_zero(min_ms),
            max_ms: normalize_non_neg_zero(max_ms),
            mean_ms: normalize_non_neg_zero(mean_ms),
            p50_ms: normalize_non_neg_zero(p50_ms),
            p95_ms: normalize_non_neg_zero(p95_ms),
            p99_ms: normalize_non_neg_zero(p99_ms),
            ring_samples: self.ring.len(),
            buckets,
        }
    }

    fn reset(&mut self) {
        self.per_bucket_counts.fill(0);
        self.count = 0;
        self.sum_ms = 0.0;
        self.min_ms = None;
        self.max_ms = None;
        self.ring.clear();
        self.ring_cursor = 0;
    }
}

/// Compute a continuous R-7 linear-interpolated quantile on an already-sorted non-NaN slice.
///
/// Guarantees `sorted[0] <= q(0.50) <= q(0.95) <= q(0.99) <= sorted[n - 1]`.
pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let clamped = q.clamp(0.0, 1.0);
    let pos = clamped * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - (lo as f64);
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

/// Thread-safe latency histogram with deterministic fixed buckets and a bounded exact-sample ring.
#[derive(Debug)]
pub struct LatencyHistogram {
    inner: RwLock<HistogramState>,
}

impl Default for LatencyHistogram {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for LatencyHistogram {
    fn clone(&self) -> Self {
        let state = read_lock(&self.inner).clone();
        Self {
            inner: RwLock::new(state),
        }
    }
}

impl LatencyHistogram {
    /// Create a histogram with [`DEFAULT_LATENCY_BUCKETS_MS`] and [`DEFAULT_RING_CAPACITY`].
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(HistogramState::new(
                DEFAULT_LATENCY_BUCKETS_MS.to_vec(),
                DEFAULT_RING_CAPACITY,
            )),
        }
    }

    /// Create a histogram with custom strictly-increasing bucket bounds (ms) and ring capacity.
    pub fn with_config(bounds_ms: Vec<f64>, ring_capacity: usize) -> Result<Self> {
        let bounds = validate_bucket_bounds(&bounds_ms)?;
        if ring_capacity == 0 || ring_capacity > MAX_RING_CAPACITY {
            bail!("ring_capacity must be in 1..={MAX_RING_CAPACITY} (got {ring_capacity})");
        }
        Ok(Self {
            inner: RwLock::new(HistogramState::new(bounds, ring_capacity)),
        })
    }

    /// Record a latency sample in milliseconds. Rejects `NaN`, `±Inf`, and negative values.
    pub fn observe(&self, latency_ms: f64) -> Result<()> {
        let valid = validate_non_negative_finite(latency_ms, "latency_ms")?;
        let mut guard = write_lock(&self.inner);
        guard.record_valid(valid);
        Ok(())
    }

    /// Record a [`std::time::Duration`] sample converted to milliseconds.
    pub fn observe_duration(&self, duration: Duration) -> Result<()> {
        self.observe(duration.as_secs_f64() * 1_000.0)
    }

    /// Capture an immutable, deterministic point-in-time snapshot of percentiles and buckets.
    pub fn snapshot(&self) -> LatencySnapshot {
        read_lock(&self.inner).snapshot()
    }

    /// Clear all observations while preserving configured bucket boundaries and ring capacity.
    pub fn reset(&self) {
        write_lock(&self.inner).reset();
    }
}

/// Deterministic key identifying a labeled latency histogram series.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct HistogramSeriesKey {
    pub route: String,
    pub scope: Option<String>,
}

/// Point-in-time latency snapshot paired with its route and optional scope tag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteLatencySnapshot {
    pub route: String,
    pub scope: Option<String>,
    pub snapshot: LatencySnapshot,
}

/// Complete immutable snapshot of a [`MetricsRegistry`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricsSnapshot {
    pub prefix: String,
    pub overall_latency: LatencySnapshot,
    pub route_latencies: Vec<RouteLatencySnapshot>,
    pub kv_cache_hits: u64,
    pub kv_cache_misses: u64,
    pub kv_cache_hit_ratio: Option<f64>,
    pub requests_total: u64,
    pub errors_total: u64,
    pub error_rate: Option<f64>,
    pub active_agents: u64,
    pub suspended_tasks: u64,
    pub stale_memory_ratio: f64,
    pub stale_memories: u64,
    pub total_memories: u64,
    pub contradiction_count: u64,
    pub firewall_blocks_total: u64,
    pub firewall_blocks_by_reason: BTreeMap<String, u64>,
    pub route_requests: BTreeMap<String, u64>,
    pub route_errors: BTreeMap<String, u64>,
}

#[derive(Debug, Clone)]
struct CustomMetricSeries {
    help: String,
    values: BTreeMap<BTreeMap<String, String>, f64>,
}

/// Thread-safe multi-route metrics registry for PanyaForge observability and SLO tracking.
#[derive(Debug)]
pub struct MetricsRegistry {
    prefix: String,
    bucket_bounds_ms: Vec<f64>,
    ring_capacity: usize,
    overall_latency: LatencyHistogram,
    route_histograms: RwLock<BTreeMap<HistogramSeriesKey, Arc<LatencyHistogram>>>,
    kv_cache_hits: AtomicU64,
    kv_cache_misses: AtomicU64,
    requests_total: AtomicU64,
    errors_total: AtomicU64,
    active_agents: AtomicU64,
    suspended_tasks: AtomicU64,
    contradiction_count: AtomicU64,
    firewall_blocks_total: AtomicU64,
    stale_memories: AtomicU64,
    total_memories: AtomicU64,
    stale_memory_ratio: RwLock<f64>,
    firewall_blocks_by_reason: RwLock<BTreeMap<String, u64>>,
    route_requests: RwLock<BTreeMap<String, u64>>,
    route_errors: RwLock<BTreeMap<String, u64>>,
    custom_counters: RwLock<BTreeMap<String, CustomMetricSeries>>,
    custom_gauges: RwLock<BTreeMap<String, CustomMetricSeries>>,
}

impl Default for MetricsRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl MetricsRegistry {
    /// Create a new registry using default metric prefix `"panyaforge"`, default buckets, and default ring size.
    pub fn new() -> Self {
        Self {
            prefix: DEFAULT_METRIC_PREFIX.to_string(),
            bucket_bounds_ms: DEFAULT_LATENCY_BUCKETS_MS.to_vec(),
            ring_capacity: DEFAULT_RING_CAPACITY,
            overall_latency: LatencyHistogram::new(),
            route_histograms: RwLock::new(BTreeMap::new()),
            kv_cache_hits: AtomicU64::new(0),
            kv_cache_misses: AtomicU64::new(0),
            requests_total: AtomicU64::new(0),
            errors_total: AtomicU64::new(0),
            active_agents: AtomicU64::new(0),
            suspended_tasks: AtomicU64::new(0),
            contradiction_count: AtomicU64::new(0),
            firewall_blocks_total: AtomicU64::new(0),
            stale_memories: AtomicU64::new(0),
            total_memories: AtomicU64::new(0),
            stale_memory_ratio: RwLock::new(0.0),
            firewall_blocks_by_reason: RwLock::new(BTreeMap::new()),
            route_requests: RwLock::new(BTreeMap::new()),
            route_errors: RwLock::new(BTreeMap::new()),
            custom_counters: RwLock::new(BTreeMap::new()),
            custom_gauges: RwLock::new(BTreeMap::new()),
        }
    }

    /// Create a new registry with a custom Prometheus prefix, histogram bucket bounds, and ring capacity.
    pub fn with_config(
        prefix: &str,
        bounds_ms: Vec<f64>,
        ring_capacity: usize,
    ) -> Result<Self> {
        let valid_prefix = validate_metric_name(prefix)?;
        let bounds = validate_bucket_bounds(&bounds_ms)?;
        let overall_latency = LatencyHistogram::with_config(bounds.clone(), ring_capacity)?;
        Ok(Self {
            prefix: valid_prefix,
            bucket_bounds_ms: bounds,
            ring_capacity,
            overall_latency,
            route_histograms: RwLock::new(BTreeMap::new()),
            kv_cache_hits: AtomicU64::new(0),
            kv_cache_misses: AtomicU64::new(0),
            requests_total: AtomicU64::new(0),
            errors_total: AtomicU64::new(0),
            active_agents: AtomicU64::new(0),
            suspended_tasks: AtomicU64::new(0),
            contradiction_count: AtomicU64::new(0),
            firewall_blocks_total: AtomicU64::new(0),
            stale_memories: AtomicU64::new(0),
            total_memories: AtomicU64::new(0),
            stale_memory_ratio: RwLock::new(0.0),
            firewall_blocks_by_reason: RwLock::new(BTreeMap::new()),
            route_requests: RwLock::new(BTreeMap::new()),
            route_errors: RwLock::new(BTreeMap::new()),
            custom_counters: RwLock::new(BTreeMap::new()),
            custom_gauges: RwLock::new(BTreeMap::new()),
        })
    }

    /// Return the configured Prometheus metric prefix.
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    fn normalize_route(route: &str) -> Result<String> {
        let trimmed = route.trim();
        if trimmed.is_empty() {
            bail!("route/operation label must not be empty");
        }
        Ok(sanitize_label_value(trimmed))
    }

    fn get_or_create_histogram(&self, key: HistogramSeriesKey) -> Result<Arc<LatencyHistogram>> {
        if let Some(existing) = read_lock(&self.route_histograms).get(&key).cloned() {
            return Ok(existing);
        }
        let mut map = write_lock(&self.route_histograms);
        if let Some(existing) = map.get(&key).cloned() {
            return Ok(existing);
        }
        let hist = Arc::new(LatencyHistogram::with_config(
            self.bucket_bounds_ms.clone(),
            self.ring_capacity,
        )?);
        map.insert(key, Arc::clone(&hist));
        Ok(hist)
    }

    /// Record a latency observation (in milliseconds) for `route` without scope restriction.
    ///
    /// Rejects `NaN`, `±Inf`, negative latencies, and empty route names. Redacts secrets in `route`.
    pub fn record_latency(&self, route: &str, latency_ms: f64) -> Result<()> {
        self.record_latency_scoped(route, latency_ms, None, None)
    }

    /// Record a latency observation (in milliseconds) for `route` with optional fail-closed scope tagging.
    ///
    /// Validates `requested_scope` against `allowed_scopes` using [`crate::brain::tokens::narrow_scopes`].
    pub fn record_latency_scoped(
        &self,
        route: &str,
        latency_ms: f64,
        requested_scope: Option<&str>,
        allowed_scopes: Option<&[String]>,
    ) -> Result<()> {
        let clean_route = Self::normalize_route(route)?;
        let valid_ms = validate_non_negative_finite(latency_ms, "latency_ms")?;
        let resolved_scope = resolve_metric_scope(requested_scope, allowed_scopes)?;

        let key = HistogramSeriesKey {
            route: clean_route,
            scope: resolved_scope,
        };
        let hist = self.get_or_create_histogram(key)?;
        hist.observe(valid_ms)?;
        self.overall_latency.observe(valid_ms)?;
        Ok(())
    }

    /// Record a [`Duration`] observation for `route`.
    pub fn record_duration(&self, route: &str, duration: Duration) -> Result<()> {
        self.record_latency(route, duration.as_secs_f64() * 1_000.0)
    }

    /// Record a complete route operation (latency + request count + error count when `!succeeded`).
    pub fn record_operation(
        &self,
        route: &str,
        latency_ms: f64,
        succeeded: bool,
        requested_scope: Option<&str>,
        allowed_scopes: Option<&[String]>,
    ) -> Result<()> {
        self.record_latency_scoped(route, latency_ms, requested_scope, allowed_scopes)?;
        self.record_request(route, succeeded)?;
        Ok(())
    }

    /// Record a request outcome for `route` (updating total requests and errors when `!succeeded`).
    pub fn record_request(&self, route: &str, succeeded: bool) -> Result<()> {
        let clean_route = Self::normalize_route(route)?;
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        {
            let mut map = write_lock(&self.route_requests);
            let entry = map.entry(clean_route.clone()).or_insert(0);
            *entry = entry.saturating_add(1);
        }
        if !succeeded {
            self.errors_total.fetch_add(1, Ordering::Relaxed);
            let mut map = write_lock(&self.route_errors);
            let entry = map.entry(clean_route).or_insert(0);
            *entry = entry.saturating_add(1);
        }
        Ok(())
    }

    /// Increment KV-cache hits by `delta`.
    pub fn record_kv_cache_hits(&self, delta: u64) {
        self.kv_cache_hits.fetch_add(delta, Ordering::Relaxed);
    }

    /// Increment KV-cache misses by `delta`.
    pub fn record_kv_cache_misses(&self, delta: u64) {
        self.kv_cache_misses.fetch_add(delta, Ordering::Relaxed);
    }

    /// Return the observed KV-cache hit ratio (`hits / (hits + misses)`), or `None` when no events exist.
    pub fn kv_cache_hit_ratio(&self) -> Option<f64> {
        let hits = self.kv_cache_hits.load(Ordering::Relaxed);
        let misses = self.kv_cache_misses.load(Ordering::Relaxed);
        let total = hits.saturating_add(misses);
        if total == 0 {
            None
        } else {
            Some((hits as f64) / (total as f64))
        }
    }

    /// Return the observed request error rate (`errors / requests`), or `None` when no requests exist.
    pub fn error_rate(&self) -> Option<f64> {
        let reqs = self.requests_total.load(Ordering::Relaxed);
        if reqs == 0 {
            None
        } else {
            let errs = self.errors_total.load(Ordering::Relaxed);
            Some(((errs as f64) / (reqs as f64)).clamp(0.0, 1.0))
        }
    }

    /// Set the current active agents gauge.
    pub fn set_active_agents(&self, count: u64) {
        self.active_agents.store(count, Ordering::Relaxed);
    }

    /// Increment active agents by 1.
    pub fn inc_active_agents(&self) {
        self.active_agents.fetch_add(1, Ordering::Relaxed);
    }

    /// Decrement active agents by 1 (saturating at 0).
    pub fn dec_active_agents(&self) {
        atomic_saturating_dec(&self.active_agents);
    }

    /// Set the current suspended tasks gauge.
    pub fn set_suspended_tasks(&self, count: u64) {
        self.suspended_tasks.store(count, Ordering::Relaxed);
    }

    /// Increment suspended tasks by 1.
    pub fn inc_suspended_tasks(&self) {
        self.suspended_tasks.fetch_add(1, Ordering::Relaxed);
    }

    /// Decrement suspended tasks by 1 (saturating at 0).
    pub fn dec_suspended_tasks(&self) {
        atomic_saturating_dec(&self.suspended_tasks);
    }

    /// Set the memory rot / stale ratio gauge directly (must be finite and in `[0.0, 1.0]`).
    pub fn set_stale_memory_ratio(&self, ratio: f64) -> Result<()> {
        let valid = validate_ratio(ratio, "stale_memory_ratio")?;
        *write_lock(&self.stale_memory_ratio) = valid;
        Ok(())
    }

    /// Update stale & total memory counts and recompute `stale_memory_ratio`.
    pub fn set_memory_staleness_counts(&self, stale: u64, total: u64) -> Result<()> {
        if stale > total {
            bail!("stale_memories ({stale}) cannot exceed total_memories ({total})");
        }
        self.stale_memories.store(stale, Ordering::Relaxed);
        self.total_memories.store(total, Ordering::Relaxed);
        let ratio = if total == 0 {
            0.0
        } else {
            (stale as f64) / (total as f64)
        };
        *write_lock(&self.stale_memory_ratio) = ratio;
        Ok(())
    }

    /// Set the current contradiction count gauge.
    pub fn set_contradiction_count(&self, count: u64) {
        self.contradiction_count.store(count, Ordering::Relaxed);
    }

    /// Increment contradiction count by `delta`.
    pub fn record_contradictions(&self, delta: u64) {
        self.contradiction_count.fetch_add(delta, Ordering::Relaxed);
    }

    /// Record a firewall block event with a sanitized & secret-redacted `reason` label.
    pub fn record_firewall_block(&self, reason: &str) -> Result<()> {
        let trimmed = reason.trim();
        if trimmed.is_empty() {
            bail!("firewall block reason must not be empty");
        }
        let clean_reason = sanitize_label_value(trimmed);
        self.firewall_blocks_total.fetch_add(1, Ordering::Relaxed);
        let mut map = write_lock(&self.firewall_blocks_by_reason);
        let entry = map.entry(clean_reason).or_insert(0);
        *entry = entry.saturating_add(1);
        Ok(())
    }

    /// Increment a custom labeled counter (label names validated; values secret-redacted).
    pub fn record_custom_counter(
        &self,
        name: &str,
        help: &str,
        labels: BTreeMap<String, String>,
        delta: u64,
    ) -> Result<()> {
        let metric_name = validate_metric_name(name)?;
        let clean_labels = sanitize_custom_labels(labels)?;
        let mut map = write_lock(&self.custom_counters);
        let series = map
            .entry(metric_name)
            .or_insert_with(|| CustomMetricSeries {
                help: help.trim().to_string(),
                values: BTreeMap::new(),
            });
        let entry = series.values.entry(clean_labels).or_insert(0.0);
        *entry += delta as f64;
        Ok(())
    }

    /// Set a custom labeled gauge (rejects `NaN`/`Inf`; label names validated; values secret-redacted).
    pub fn set_custom_gauge(
        &self,
        name: &str,
        help: &str,
        labels: BTreeMap<String, String>,
        value: f64,
    ) -> Result<()> {
        let metric_name = validate_metric_name(name)?;
        let valid_val = validate_finite(value, "gauge_value")?;
        let clean_labels = sanitize_custom_labels(labels)?;
        let mut map = write_lock(&self.custom_gauges);
        let series = map
            .entry(metric_name)
            .or_insert_with(|| CustomMetricSeries {
                help: help.trim().to_string(),
                values: BTreeMap::new(),
            });
        series.values.insert(clean_labels, valid_val);
        Ok(())
    }

    /// Retrieve the point-in-time snapshot of a specific route (and optional scope) histogram.
    pub fn route_latency_snapshot(
        &self,
        route: &str,
        scope: Option<&str>,
    ) -> Option<LatencySnapshot> {
        let key = HistogramSeriesKey {
            route: sanitize_label_value(route.trim()),
            scope: scope.map(|s| sanitize_label_value(s.trim())),
        };
        read_lock(&self.route_histograms)
            .get(&key)
            .map(|h| h.snapshot())
    }

    /// Retrieve the point-in-time snapshot of the overall latency histogram across all routes.
    pub fn overall_latency_snapshot(&self) -> LatencySnapshot {
        self.overall_latency.snapshot()
    }

    /// Capture a complete, deterministically ordered snapshot of all metrics in this registry.
    pub fn snapshot(&self) -> MetricsSnapshot {
        let route_latencies = read_lock(&self.route_histograms)
            .iter()
            .map(|(key, hist)| RouteLatencySnapshot {
                route: key.route.clone(),
                scope: key.scope.clone(),
                snapshot: hist.snapshot(),
            })
            .collect();

        let kv_cache_hits = self.kv_cache_hits.load(Ordering::Relaxed);
        let kv_cache_misses = self.kv_cache_misses.load(Ordering::Relaxed);
        let kv_cache_total = kv_cache_hits.saturating_add(kv_cache_misses);
        let kv_cache_hit_ratio = if kv_cache_total == 0 {
            None
        } else {
            Some((kv_cache_hits as f64) / (kv_cache_total as f64))
        };

        let requests_total = self.requests_total.load(Ordering::Relaxed);
        let errors_total = self.errors_total.load(Ordering::Relaxed);
        let error_rate = if requests_total == 0 {
            None
        } else {
            Some(((errors_total as f64) / (requests_total as f64)).clamp(0.0, 1.0))
        };

        MetricsSnapshot {
            prefix: self.prefix.clone(),
            overall_latency: self.overall_latency.snapshot(),
            route_latencies,
            kv_cache_hits,
            kv_cache_misses,
            kv_cache_hit_ratio,
            requests_total,
            errors_total,
            error_rate,
            active_agents: self.active_agents.load(Ordering::Relaxed),
            suspended_tasks: self.suspended_tasks.load(Ordering::Relaxed),
            stale_memory_ratio: *read_lock(&self.stale_memory_ratio),
            stale_memories: self.stale_memories.load(Ordering::Relaxed),
            total_memories: self.total_memories.load(Ordering::Relaxed),
            contradiction_count: self.contradiction_count.load(Ordering::Relaxed),
            firewall_blocks_total: self.firewall_blocks_total.load(Ordering::Relaxed),
            firewall_blocks_by_reason: read_lock(&self.firewall_blocks_by_reason).clone(),
            route_requests: read_lock(&self.route_requests).clone(),
            route_errors: read_lock(&self.route_errors).clone(),
        }
    }
}

fn atomic_saturating_dec(counter: &AtomicU64) {
    let mut cur = counter.load(Ordering::Relaxed);
    while cur > 0 {
        match counter.compare_exchange_weak(
            cur,
            cur - 1,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
}

fn sanitize_custom_labels(labels: BTreeMap<String, String>) -> Result<BTreeMap<String, String>> {
    let mut clean = BTreeMap::new();
    for (k, v) in labels {
        let valid_k = validate_label_name(&k)?;
        clean.insert(valid_k, sanitize_label_value(&v));
    }
    Ok(clean)
}

/// Configurable Service Level Objective (SLO) thresholds and error-budget guardrails.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SloPolicy {
    /// Maximum acceptable p95 latency in milliseconds (default: `100.0`).
    pub max_p95_latency_ms: f64,
    /// Minimum acceptable KV-cache hit ratio in `[0.0, 1.0]` (default: `0.75`).
    pub min_kv_cache_hit_ratio: f64,
    /// Maximum acceptable stale/rot memory ratio in `[0.0, 1.0]` (default: `0.10`).
    pub max_stale_memory_ratio: f64,
    /// Maximum acceptable request error rate in `[0.0, 1.0]` (default: `0.01`).
    pub max_error_rate: f64,
    /// Optional upper bound on p99 latency in milliseconds.
    #[serde(default)]
    pub max_p99_latency_ms: Option<f64>,
    /// Optional upper bound on active contradiction count.
    #[serde(default)]
    pub max_contradictions: Option<u64>,
    /// Optional upper bound on firewall blocks.
    #[serde(default)]
    pub max_firewall_blocks: Option<u64>,
    /// Minimum latency observations required before evaluating latency SLO (default: `1`).
    #[serde(default = "default_min_samples")]
    pub min_samples_for_latency: u64,
    /// Minimum KV-cache events required before evaluating KV-cache SLO (default: `1`).
    #[serde(default = "default_min_samples")]
    pub min_samples_for_kv_cache: u64,
    /// Minimum requests required before evaluating error-rate SLO (default: `1`).
    #[serde(default = "default_min_samples")]
    pub min_samples_for_error_rate: u64,
}

fn default_min_samples() -> u64 {
    1
}

impl Default for SloPolicy {
    fn default() -> Self {
        Self {
            max_p95_latency_ms: 100.0,
            min_kv_cache_hit_ratio: 0.75,
            max_stale_memory_ratio: 0.10,
            max_error_rate: 0.01,
            max_p99_latency_ms: None,
            max_contradictions: None,
            max_firewall_blocks: None,
            min_samples_for_latency: 1,
            min_samples_for_kv_cache: 1,
            min_samples_for_error_rate: 1,
        }
    }
}

impl SloPolicy {
    /// Validate that all configured thresholds are finite and within domain bounds.
    pub fn validate(&self) -> Result<()> {
        validate_positive_finite(self.max_p95_latency_ms, "max_p95_latency_ms")?;
        validate_ratio(self.min_kv_cache_hit_ratio, "min_kv_cache_hit_ratio")?;
        validate_ratio(self.max_stale_memory_ratio, "max_stale_memory_ratio")?;
        validate_ratio(self.max_error_rate, "max_error_rate")?;
        if let Some(p99) = self.max_p99_latency_ms {
            validate_positive_finite(p99, "max_p99_latency_ms")?;
        }
        Ok(())
    }
}

/// Alert severity level emitted when an SLO threshold is breached.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SloSeverity {
    Warning,
    Critical,
}

/// Detailed bilingual diagnostic for a single breached SLO objective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SloAlert {
    pub metric: String,
    pub severity: SloSeverity,
    pub observed: f64,
    pub target: f64,
    pub burn_rate: f64,
    pub message_en: String,
    pub message_th: String,
}

/// Deterministic SLO budget evaluation report with bilingual EN + TH summaries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SloStatusReport {
    pub overall_healthy: bool,
    pub burn_rate: f64,
    pub alerts: Vec<SloAlert>,
    pub evaluated_checks: usize,
    pub passed_checks: usize,
    pub summary_en: String,
    pub summary_th: String,
}

fn severity_from_burn(burn: f64) -> SloSeverity {
    if burn >= 2.0 {
        SloSeverity::Critical
    } else {
        SloSeverity::Warning
    }
}

/// Evaluate configured SLO budgets directly against a live [`MetricsRegistry`].
pub fn evaluate_slo_budgets(
    registry: &MetricsRegistry,
    policy: &SloPolicy,
) -> Result<SloStatusReport> {
    let snapshot = registry.snapshot();
    evaluate_slo_budgets_from_snapshot(&snapshot, policy)
}

/// Evaluate configured SLO budgets against a captured [`MetricsSnapshot`].
pub fn evaluate_slo_budgets_from_snapshot(
    snapshot: &MetricsSnapshot,
    policy: &SloPolicy,
) -> Result<SloStatusReport> {
    policy.validate()?;

    let mut alerts: Vec<SloAlert> = Vec::new();
    let mut max_burn_rate = 0.0_f64;
    let mut evaluated_checks = 0usize;
    let mut passed_checks = 0usize;

    // 1. p95 latency budget (upper bound)
    if snapshot.overall_latency.count >= policy.min_samples_for_latency {
        evaluated_checks += 1;
        let observed = snapshot.overall_latency.p95_ms;
        let target = policy.max_p95_latency_ms;
        let burn = observed / target.max(EPSILON_BUDGET);
        max_burn_rate = max_burn_rate.max(burn);
        if observed > target {
            alerts.push(SloAlert {
                metric: "p95_latency_ms".to_string(),
                severity: severity_from_burn(burn),
                observed,
                target,
                burn_rate: burn,
                message_en: format!(
                    "p95 latency {observed:.2}ms exceeds SLO target <= {target:.2}ms (burn rate {burn:.2}x)"
                ),
                message_th: format!(
                    "ความหน่วง p95 อยู่ที่ {observed:.2}ms เกินเป้าหมาย SLO <= {target:.2}ms (อัตราเผางบประมาณ {burn:.2}x)"
                ),
            });
        } else {
            passed_checks += 1;
        }
    }

    // Optional p99 latency budget (upper bound)
    if let Some(target_p99) = policy.max_p99_latency_ms {
        if snapshot.overall_latency.count >= policy.min_samples_for_latency {
            evaluated_checks += 1;
            let observed = snapshot.overall_latency.p99_ms;
            let burn = observed / target_p99.max(EPSILON_BUDGET);
            max_burn_rate = max_burn_rate.max(burn);
            if observed > target_p99 {
                alerts.push(SloAlert {
                    metric: "p99_latency_ms".to_string(),
                    severity: severity_from_burn(burn),
                    observed,
                    target: target_p99,
                    burn_rate: burn,
                    message_en: format!(
                        "p99 latency {observed:.2}ms exceeds SLO target <= {target_p99:.2}ms (burn rate {burn:.2}x)"
                    ),
                    message_th: format!(
                        "ความหน่วง p99 อยู่ที่ {observed:.2}ms เกินเป้าหมาย SLO <= {target_p99:.2}ms (อัตราเผางบประมาณ {burn:.2}x)"
                    ),
                });
            } else {
                passed_checks += 1;
            }
        }
    }

    // 2. KV-cache hit ratio budget (lower bound; miss budget = 1.0 - min_kv_cache_hit_ratio)
    let kv_total = snapshot
        .kv_cache_hits
        .saturating_add(snapshot.kv_cache_misses);
    if kv_total >= policy.min_samples_for_kv_cache {
        if let Some(observed) = snapshot.kv_cache_hit_ratio {
            evaluated_checks += 1;
            let target = policy.min_kv_cache_hit_ratio;
            let allowed_miss = (1.0 - target).max(EPSILON_BUDGET);
            let observed_miss = (1.0 - observed).clamp(0.0, 1.0);
            let burn = observed_miss / allowed_miss;
            max_burn_rate = max_burn_rate.max(burn);
            if observed < target {
                alerts.push(SloAlert {
                    metric: "kv_cache_hit_ratio".to_string(),
                    severity: severity_from_burn(burn),
                    observed,
                    target,
                    burn_rate: burn,
                    message_en: format!(
                        "KV-cache hit ratio {:.2}% is below SLO target >= {:.2}% (burn rate {burn:.2}x)",
                        observed * 100.0,
                        target * 100.0
                    ),
                    message_th: format!(
                        "อัตราการชนแคช KV อยู่ที่ {:.2}% ต่ำกว่าเป้าหมาย SLO >= {:.2}% (อัตราเผางบประมาณ {burn:.2}x)",
                        observed * 100.0,
                        target * 100.0
                    ),
                });
            } else {
                passed_checks += 1;
            }
        }
    }

    // 3. Stale / rot memory ratio budget (upper bound)
    {
        evaluated_checks += 1;
        let observed = snapshot.stale_memory_ratio.clamp(0.0, 1.0);
        let target = policy.max_stale_memory_ratio;
        let burn = if target <= 0.0 {
            if observed > 0.0 {
                observed / EPSILON_BUDGET
            } else {
                0.0
            }
        } else {
            observed / target
        };
        max_burn_rate = max_burn_rate.max(burn);
        if observed > target {
            alerts.push(SloAlert {
                metric: "stale_memory_ratio".to_string(),
                severity: severity_from_burn(burn),
                observed,
                target,
                burn_rate: burn,
                message_en: format!(
                    "Stale memory ratio {:.2}% exceeds SLO target <= {:.2}% (burn rate {burn:.2}x)",
                    observed * 100.0,
                    target * 100.0
                ),
                message_th: format!(
                    "สัดส่วนความจำล้าสมัยอยู่ที่ {:.2}% เกินเป้าหมาย SLO <= {:.2}% (อัตราเผางบประมาณ {burn:.2}x)",
                    observed * 100.0,
                    target * 100.0
                ),
            });
        } else {
            passed_checks += 1;
        }
    }

    // 4. Error rate budget (upper bound)
    if snapshot.requests_total >= policy.min_samples_for_error_rate {
        if let Some(observed) = snapshot.error_rate {
            evaluated_checks += 1;
            let target = policy.max_error_rate;
            let burn = if target <= 0.0 {
                if observed > 0.0 {
                    observed / EPSILON_BUDGET
                } else {
                    0.0
                }
            } else {
                observed / target
            };
            max_burn_rate = max_burn_rate.max(burn);
            if observed > target {
                alerts.push(SloAlert {
                    metric: "error_rate".to_string(),
                    severity: severity_from_burn(burn),
                    observed,
                    target,
                    burn_rate: burn,
                    message_en: format!(
                        "Error rate {:.2}% exceeds SLO target <= {:.2}% (burn rate {burn:.2}x)",
                        observed * 100.0,
                        target * 100.0
                    ),
                    message_th: format!(
                        "อัตราข้อผิดพลาดอยู่ที่ {:.2}% เกินเป้าหมาย SLO <= {:.2}% (อัตราเผางบประมาณ {burn:.2}x)",
                        observed * 100.0,
                        target * 100.0
                    ),
                });
            } else {
                passed_checks += 1;
            }
        }
    }

    // Optional contradiction count budget
    if let Some(max_contradictions) = policy.max_contradictions {
        evaluated_checks += 1;
        let observed = snapshot.contradiction_count as f64;
        let target = max_contradictions as f64;
        let burn = if max_contradictions == 0 {
            if snapshot.contradiction_count > 0 {
                2.0 * observed
            } else {
                0.0
            }
        } else {
            observed / target
        };
        max_burn_rate = max_burn_rate.max(burn);
        if snapshot.contradiction_count > max_contradictions {
            alerts.push(SloAlert {
                metric: "contradiction_count".to_string(),
                severity: severity_from_burn(burn),
                observed,
                target,
                burn_rate: burn,
                message_en: format!(
                    "Contradiction count {} exceeds SLO target <= {} (burn rate {burn:.2}x)",
                    snapshot.contradiction_count, max_contradictions
                ),
                message_th: format!(
                    "จำนวนข้อมูลขัดแย้งอยู่ที่ {} เกินเป้าหมาย SLO <= {} (อัตราเผางบประมาณ {burn:.2}x)",
                    snapshot.contradiction_count, max_contradictions
                ),
            });
        } else {
            passed_checks += 1;
        }
    }

    // Optional firewall blocks budget
    if let Some(max_blocks) = policy.max_firewall_blocks {
        evaluated_checks += 1;
        let observed = snapshot.firewall_blocks_total as f64;
        let target = max_blocks as f64;
        let burn = if max_blocks == 0 {
            if snapshot.firewall_blocks_total > 0 {
                2.0 * observed
            } else {
                0.0
            }
        } else {
            observed / target
        };
        max_burn_rate = max_burn_rate.max(burn);
        if snapshot.firewall_blocks_total > max_blocks {
            alerts.push(SloAlert {
                metric: "firewall_blocks_total".to_string(),
                severity: severity_from_burn(burn),
                observed,
                target,
                burn_rate: burn,
                message_en: format!(
                    "Firewall blocks {} exceed SLO target <= {} (burn rate {burn:.2}x)",
                    snapshot.firewall_blocks_total, max_blocks
                ),
                message_th: format!(
                    "จำนวนการบล็อกของไฟร์วอลล์อยู่ที่ {} เกินเป้าหมาย SLO <= {} (อัตราเผางบประมาณ {burn:.2}x)",
                    snapshot.firewall_blocks_total, max_blocks
                ),
            });
        } else {
            passed_checks += 1;
        }
    }

    // Deterministic ordering: Critical before Warning, then alphabetical by metric name.
    alerts.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then_with(|| a.metric.cmp(&b.metric))
    });

    let overall_healthy = alerts.is_empty();
    let (summary_en, summary_th) = if overall_healthy {
        (
            format!(
                "All {passed_checks}/{evaluated_checks} SLO budgets healthy (max burn rate {max_burn_rate:.2}x)."
            ),
            format!(
                "งบประมาณ SLO ทั้งหมด {passed_checks}/{evaluated_checks} รายการอยู่ในเกณฑ์ปกติ (อัตราเผางบสูงสุด {max_burn_rate:.2}x)"
            ),
        )
    } else {
        let breached_names: Vec<&str> = alerts.iter().map(|a| a.metric.as_str()).collect();
        let joined = breached_names.join(", ");
        (
            format!(
                "SLO degraded: {} alert(s) triggered ({joined}); {passed_checks}/{evaluated_checks} checks passed, max burn rate {max_burn_rate:.2}x.",
                alerts.len()
            ),
            format!(
                "สถานะ SLO ผิดปกติ: พบการแจ้งเตือน {} รายการ ({joined}); ผ่าน {passed_checks}/{evaluated_checks} รายการ อัตราเผางบสูงสุด {max_burn_rate:.2}x",
                alerts.len()
            ),
        )
    };

    Ok(SloStatusReport {
        overall_healthy,
        burn_rate: normalize_non_neg_zero(max_burn_rate),
        alerts,
        evaluated_checks,
        passed_checks,
        summary_en,
        summary_th,
    })
}

#[derive(Debug, Clone)]
enum PromFamilyKind {
    Counter(BTreeMap<BTreeMap<String, String>, f64>),
    Gauge(BTreeMap<BTreeMap<String, String>, f64>),
    Histogram(BTreeMap<BTreeMap<String, String>, LatencySnapshot>),
}

#[derive(Debug, Clone)]
struct PromMetricFamily {
    help: String,
    kind: PromFamilyKind,
}

fn format_labels_clause(labels: &BTreeMap<String, String>, extra_le: Option<&str>) -> String {
    if labels.is_empty() && extra_le.is_none() {
        return String::new();
    }
    let mut out = String::from("{");
    let mut first = true;
    for (k, v) in labels {
        if !first {
            out.push(',');
        }
        first = false;
        out.push_str(k);
        out.push_str("=\"");
        out.push_str(&escape_prometheus_label_value(v));
        out.push('"');
    }
    if let Some(le) = extra_le {
        if !first {
            out.push(',');
        }
        out.push_str("le=\"");
        out.push_str(le);
        out.push('"');
    }
    out.push('}');
    out
}

fn insert_scalar_counter(
    families: &mut BTreeMap<String, PromMetricFamily>,
    name: String,
    help: &str,
    value: u64,
) {
    let mut values = BTreeMap::new();
    values.insert(BTreeMap::new(), value as f64);
    families.insert(
        name,
        PromMetricFamily {
            help: help.to_string(),
            kind: PromFamilyKind::Counter(values),
        },
    );
}

fn insert_scalar_gauge(
    families: &mut BTreeMap<String, PromMetricFamily>,
    name: String,
    help: &str,
    value: f64,
) {
    let mut values = BTreeMap::new();
    values.insert(BTreeMap::new(), normalize_non_neg_zero(value));
    families.insert(
        name,
        PromMetricFamily {
            help: help.to_string(),
            kind: PromFamilyKind::Gauge(values),
        },
    );
}

/// Render all metrics in `registry` into deterministic OpenMetrics / Prometheus text exposition format.
///
/// Guarantees:
/// - Properly formatted `# HELP` and `# TYPE` lines for every metric family.
/// - Deterministic alphabetical ordering by metric family name and canonical label set.
/// - Monotonic cumulative histogram buckets (`_bucket{...,le="..."}` through `le="+Inf"`), `_sum`, `_count`.
/// - Secret redaction and label-injection/newline-smuggling escaping on all label values.
/// - Terminated with OpenMetrics `# EOF\n`.
pub fn render_prometheus_text(registry: &MetricsRegistry) -> String {
    render_families(build_families(registry, None))
}

/// Render scope-isolated OpenMetrics / Prometheus text exposition output.
///
/// - When `allowed_scopes` is `None`, delegates to [`render_prometheus_text`].
/// - When `allowed_scopes` is `Some(scopes)`, validates the allowlist fail-closed via
///   [`crate::brain::tokens::narrow_scopes`] and emits ONLY latency series tagged with one of
///   the allowed scopes (never leaking unscoped admin counters or other tenants' series).
pub fn render_prometheus_text_scoped(
    registry: &MetricsRegistry,
    allowed_scopes: Option<&[String]>,
) -> Result<String> {
    let Some(scopes) = allowed_scopes else {
        return Ok(render_prometheus_text(registry));
    };
    let validated = narrow_scopes(None, Some(scopes))?
        .unwrap_or_default();
    if validated.is_empty() {
        bail!("forbidden scope: guest token has no allowed scopes");
    }
    Ok(render_families(build_families(registry, Some(&validated))))
}

fn build_families(
    registry: &MetricsRegistry,
    allowed_scopes: Option<&[String]>,
) -> BTreeMap<String, PromMetricFamily> {
    let snap = registry.snapshot();
    let p = &snap.prefix;
    let mut families: BTreeMap<String, PromMetricFamily> = BTreeMap::new();

    // Scoped guest view: strictly expose only histogram series matching allowed_scopes.
    if let Some(allowed) = allowed_scopes {
        let mut hist_series: BTreeMap<BTreeMap<String, String>, LatencySnapshot> = BTreeMap::new();
        for entry in &snap.route_latencies {
            let Some(ref entry_scope) = entry.scope else {
                continue;
            };
            if !allowed
                .iter()
                .any(|cand| cand.eq_ignore_ascii_case(entry_scope))
            {
                continue;
            }
            let mut labels = BTreeMap::new();
            labels.insert("route".to_string(), entry.route.clone());
            labels.insert("scope".to_string(), entry_scope.clone());
            hist_series.insert(labels, entry.snapshot.clone());
        }
        if !hist_series.is_empty() {
            families.insert(
                format!("{p}_request_latency_ms"),
                PromMetricFamily {
                    help: "Scoped request latency distribution in milliseconds.".to_string(),
                    kind: PromFamilyKind::Histogram(hist_series),
                },
            );
        }
        return families;
    }

    // Unrestricted / admin view: emit all core counters, gauges, histograms, and custom series.
    insert_scalar_gauge(
        &mut families,
        format!("{p}_active_agents"),
        "Current number of active agents registered in the workspace.",
        snap.active_agents as f64,
    );
    insert_scalar_gauge(
        &mut families,
        format!("{p}_contradictions"),
        "Current count of detected unresolved memory contradictions.",
        snap.contradiction_count as f64,
    );
    insert_scalar_gauge(
        &mut families,
        format!("{p}_error_rate"),
        "Observed request error rate in [0.0, 1.0].",
        snap.error_rate.unwrap_or(0.0),
    );
    insert_scalar_counter(
        &mut families,
        format!("{p}_errors_total"),
        "Total number of failed requests across all routes.",
        snap.errors_total,
    );
    insert_scalar_counter(
        &mut families,
        format!("{p}_firewall_blocks_total"),
        "Total number of requests or writes blocked by policy firewall.",
        snap.firewall_blocks_total,
    );
    insert_scalar_gauge(
        &mut families,
        format!("{p}_kv_cache_hit_ratio"),
        "Observed KV-cache hit ratio in [0.0, 1.0].",
        snap.kv_cache_hit_ratio.unwrap_or(0.0),
    );
    insert_scalar_counter(
        &mut families,
        format!("{p}_kv_cache_hits_total"),
        "Total number of KV-cache hits.",
        snap.kv_cache_hits,
    );
    insert_scalar_counter(
        &mut families,
        format!("{p}_kv_cache_misses_total"),
        "Total number of KV-cache misses.",
        snap.kv_cache_misses,
    );
    insert_scalar_counter(
        &mut families,
        format!("{p}_requests_total"),
        "Total number of requests processed across all routes.",
        snap.requests_total,
    );
    insert_scalar_gauge(
        &mut families,
        format!("{p}_stale_memories"),
        "Current count of stale or rotting derived memories.",
        snap.stale_memories as f64,
    );
    insert_scalar_gauge(
        &mut families,
        format!("{p}_stale_memory_ratio"),
        "Observed fraction of stale or rotting memories in [0.0, 1.0].",
        snap.stale_memory_ratio,
    );
    insert_scalar_gauge(
        &mut families,
        format!("{p}_suspended_tasks"),
        "Current number of suspended tasks on the task stack.",
        snap.suspended_tasks as f64,
    );
    insert_scalar_gauge(
        &mut families,
        format!("{p}_total_memories"),
        "Total number of tracked memories used for staleness calculation.",
        snap.total_memories as f64,
    );

    if !snap.firewall_blocks_by_reason.is_empty() {
        let mut values = BTreeMap::new();
        for (reason, count) in &snap.firewall_blocks_by_reason {
            let mut labels = BTreeMap::new();
            labels.insert("reason".to_string(), reason.clone());
            values.insert(labels, *count as f64);
        }
        families.insert(
            format!("{p}_firewall_blocks_by_reason_total"),
            PromMetricFamily {
                help: "Total number of policy firewall blocks partitioned by reason.".to_string(),
                kind: PromFamilyKind::Counter(values),
            },
        );
    }

    if !snap.route_requests.is_empty() {
        let mut values = BTreeMap::new();
        for (route, count) in &snap.route_requests {
            let mut labels = BTreeMap::new();
            labels.insert("route".to_string(), route.clone());
            values.insert(labels, *count as f64);
        }
        families.insert(
            format!("{p}_route_requests_total"),
            PromMetricFamily {
                help: "Total number of requests partitioned by route.".to_string(),
                kind: PromFamilyKind::Counter(values),
            },
        );
    }

    if !snap.route_errors.is_empty() {
        let mut values = BTreeMap::new();
        for (route, count) in &snap.route_errors {
            let mut labels = BTreeMap::new();
            labels.insert("route".to_string(), route.clone());
            values.insert(labels, *count as f64);
        }
        families.insert(
            format!("{p}_route_errors_total"),
            PromMetricFamily {
                help: "Total number of failed requests partitioned by route.".to_string(),
                kind: PromFamilyKind::Counter(values),
            },
        );
    }

    // Overall latency histogram (always emitted so scrapers see consistent schema).
    {
        let mut overall_series = BTreeMap::new();
        overall_series.insert(BTreeMap::new(), snap.overall_latency.clone());
        families.insert(
            format!("{p}_overall_latency_ms"),
            PromMetricFamily {
                help: "Aggregate request latency distribution across all routes in milliseconds."
                    .to_string(),
                kind: PromFamilyKind::Histogram(overall_series),
            },
        );
    }

    // Per-route (and optional scope) latency histograms.
    if !snap.route_latencies.is_empty() {
        let mut hist_series: BTreeMap<BTreeMap<String, String>, LatencySnapshot> = BTreeMap::new();
        for entry in &snap.route_latencies {
            let mut labels = BTreeMap::new();
            labels.insert("route".to_string(), entry.route.clone());
            if let Some(ref sc) = entry.scope {
                labels.insert("scope".to_string(), sc.clone());
            }
            hist_series.insert(labels, entry.snapshot.clone());
        }
        families.insert(
            format!("{p}_request_latency_ms"),
            PromMetricFamily {
                help: "Per-route request latency distribution in milliseconds.".to_string(),
                kind: PromFamilyKind::Histogram(hist_series),
            },
        );
    }

    // Custom counters & gauges.
    for (name, series) in read_lock(&registry.custom_counters).iter() {
        if series.values.is_empty() {
            continue;
        }
        families.insert(
            format!("{p}_{name}"),
            PromMetricFamily {
                help: if series.help.is_empty() {
                    format!("Custom counter {name}.")
                } else {
                    series.help.clone()
                },
                kind: PromFamilyKind::Counter(series.values.clone()),
            },
        );
    }
    for (name, series) in read_lock(&registry.custom_gauges).iter() {
        if series.values.is_empty() {
            continue;
        }
        families.insert(
            format!("{p}_{name}"),
            PromMetricFamily {
                help: if series.help.is_empty() {
                    format!("Custom gauge {name}.")
                } else {
                    series.help.clone()
                },
                kind: PromFamilyKind::Gauge(series.values.clone()),
            },
        );
    }

    families
}

fn render_families(families: BTreeMap<String, PromMetricFamily>) -> String {
    let mut out = String::new();
    for (name, family) in families {
        let type_str = match &family.kind {
            PromFamilyKind::Counter(_) => "counter",
            PromFamilyKind::Gauge(_) => "gauge",
            PromFamilyKind::Histogram(_) => "histogram",
        };
        let _ = writeln!(out, "# HELP {name} {}", escape_prometheus_help(&family.help));
        let _ = writeln!(out, "# TYPE {name} {type_str}");
        match family.kind {
            PromFamilyKind::Counter(series) | PromFamilyKind::Gauge(series) => {
                for (labels, value) in series {
                    let clause = format_labels_clause(&labels, None);
                    let _ = writeln!(out, "{name}{clause} {}", format_prom_float(value));
                }
            }
            PromFamilyKind::Histogram(series) => {
                for (labels, snap) in series {
                    for bucket in &snap.buckets {
                        let le_str = match bucket.le {
                            Some(bound) => format_prom_float(bound),
                            None => "+Inf".to_string(),
                        };
                        let clause = format_labels_clause(&labels, Some(&le_str));
                        let _ = writeln!(out, "{name}_bucket{clause} {}", bucket.cumulative_count);
                    }
                    let base_clause = format_labels_clause(&labels, None);
                    let _ = writeln!(
                        out,
                        "{name}_sum{base_clause} {}",
                        format_prom_float(snap.sum_ms)
                    );
                    let _ = writeln!(out, "{name}_count{base_clause} {}", snap.count);
                }
            }
        }
    }
    out.push_str("# EOF\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_histogram_quantiles_and_monotonic_buckets() {
        let hist = LatencyHistogram::new();
        for ms in [1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 2000.0] {
            hist.observe(ms).expect("valid sample");
        }
        let snap = hist.snapshot();
        assert_eq!(snap.count, 10);
        assert_eq!(snap.min_ms, 1.0);
        assert_eq!(snap.max_ms, 2000.0);
        assert!((snap.mean_ms - 294.3).abs() < 1e-6);
        assert!(snap.min_ms <= snap.p50_ms);
        assert!(snap.p50_ms <= snap.p95_ms);
        assert!(snap.p95_ms <= snap.p99_ms);
        assert!(snap.p99_ms <= snap.max_ms);

        // Verify cumulative bucket monotonicity and final +Inf == count.
        let mut prev = 0u64;
        for b in &snap.buckets {
            assert!(b.cumulative_count >= prev);
            prev = b.cumulative_count;
        }
        assert_eq!(snap.buckets.last().and_then(|b| b.le), None);
        assert_eq!(snap.buckets.last().map(|b| b.cumulative_count), Some(10));
    }

    #[test]
    fn unit_rejects_nan_inf_and_negative_values() {
        let hist = LatencyHistogram::new();
        assert!(hist.observe(f64::NAN).is_err());
        assert!(hist.observe(f64::INFINITY).is_err());
        assert!(hist.observe(f64::NEG_INFINITY).is_err());
        assert!(hist.observe(-0.001).is_err());
        // -0.0 normalizes cleanly to 0.0
        hist.observe(-0.0).expect("-0.0 should normalize to 0.0");
        assert_eq!(hist.snapshot().count, 1);
        assert_eq!(hist.snapshot().min_ms, 0.0);

        let reg = MetricsRegistry::new();
        assert!(reg.set_stale_memory_ratio(f64::NAN).is_err());
        assert!(reg.set_stale_memory_ratio(-0.1).is_err());
        assert!(reg.set_stale_memory_ratio(1.01).is_err());
        assert!(reg.set_memory_staleness_counts(11, 10).is_err());
    }

    #[test]
    fn unit_escape_label_blocks_injection_and_redacts_secrets() {
        let secret = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
        let hostile = format!("route\"\npanyaforge_fake_metric 999\r\nkey={secret}\\end");
        let escaped = escape_prometheus_label_value(&hostile);
        assert!(!escaped.contains('\n'), "must not contain raw LF");
        assert!(!escaped.contains('\r'), "must not contain raw CR");
        assert!(!escaped.contains(secret), "secret must be redacted");
        assert!(escaped.contains("[REDACTED]"));
        assert!(escaped.contains("\\\""));
        assert!(escaped.contains("\\n"));
        assert!(escaped.contains("\\\\end"));
    }

    #[test]
    fn unit_ring_eviction_preserves_exact_total_count_and_min_max() {
        let hist = LatencyHistogram::with_config(vec![10.0, 100.0], 5).expect("valid config");
        hist.observe(1.0).expect("valid");
        for _ in 0..10 {
            hist.observe(50.0).expect("valid");
        }
        hist.observe(500.0).expect("valid");
        let snap = hist.snapshot();
        assert_eq!(snap.count, 12);
        assert_eq!(snap.ring_samples, 5);
        assert_eq!(snap.min_ms, 1.0);
        assert_eq!(snap.max_ms, 500.0);
        assert_eq!(snap.buckets[0].cumulative_count, 1); // <= 10
        assert_eq!(snap.buckets[1].cumulative_count, 11); // <= 100
        assert_eq!(snap.buckets[2].cumulative_count, 12); // +Inf
    }

    #[test]
    fn unit_scope_narrowing_fail_closed() {
        let allowed = vec!["team-alpha".to_string(), "team-beta".to_string()];
        assert_eq!(
            resolve_metric_scope(Some("TEAM-ALPHA"), Some(&allowed)).expect("allowed"),
            Some("team-alpha".to_string())
        );
        assert!(resolve_metric_scope(Some("team-gamma"), Some(&allowed)).is_err());
        assert!(resolve_metric_scope(None, Some(&[])).is_err());
    }
}
