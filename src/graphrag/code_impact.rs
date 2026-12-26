//! Multi-Language Code Dependency, Call & Blast-Radius Impact Graph.
//!
//! Pure-Rust, zero-external-AST static analyzer producing a persistent
//! `<store>/graph/code_impact.json` index across Rust (`.rs`), Python (`.py`),
//! TypeScript/JavaScript (`.ts`, `.tsx`, `.js`, `.jsx`, `.mjs`), and Go (`.go`).
//! Supports file/symbol blast-radius traversal, impacted route & MCP tool
//! attribution, and orphan symbol detection.

use anyhow::{bail, Context, Result};
use chrono::Utc;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use walkdir::{DirEntry, WalkDir};

use crate::brain::types::{BrainDocKind, BrainDocument};
use crate::config::{atomic_write, StorePaths};

const CODE_IMPACT_VERSION: u32 = 1;
const MAX_SOURCE_FILE_BYTES: u64 = 2 * 1024 * 1024; // 2 MiB per source file
const MAX_INDEXED_FILES: usize = 2_000;
const MAX_WALK_DEPTH: usize = 8;
const MAX_INDEX_FILE_BYTES: u64 = 32 * 1024 * 1024; // 32 MiB persisted index cap
const MAX_SYMBOL_DEFINING_FILES: usize = 5;
const MIN_DISTINCTIVE_SYMBOL_LEN: usize = 6;
const MAX_EDGES: usize = 100_000;

const SKIPPED_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "dist",
    "build",
    "__pycache__",
];

/// Generic identifiers that are too common to produce reliable cross-file
/// symbol reference edges on their own.
const GENERIC_IDENTIFIERS: &[&str] = &[
    "action",
    "active",
    "adapter",
    "assert",
    "backup",
    "before",
    "buffer",
    "builder",
    "button",
    "channel",
    "client",
    "closed",
    "column",
    "common",
    "config",
    "content",
    "context",
    "counter",
    "create",
    "cursor",
    "custom",
    "decode",
    "default",
    "delete",
    "describe",
    "detail",
    "details",
    "dialog",
    "driver",
    "encode",
    "engine",
    "entries",
    "errors",
    "expect",
    "export",
    "factory",
    "failed",
    "fields",
    "filter",
    "footer",
    "format",
    "global",
    "handle",
    "handler",
    "header",
    "health",
    "helper",
    "helpers",
    "import",
    "insert",
    "length",
    "loader",
    "logger",
    "manager",
    "memory",
    "message",
    "method",
    "metric",
    "models",
    "module",
    "normal",
    "number",
    "object",
    "offset",
    "option",
    "options",
    "output",
    "params",
    "parser",
    "passed",
    "payload",
    "plugin",
    "prefix",
    "profile",
    "public",
    "reader",
    "record",
    "remove",
    "render",
    "report",
    "request",
    "response",
    "result",
    "return",
    "router",
    "routes",
    "runner",
    "schema",
    "search",
    "select",
    "server",
    "service",
    "session",
    "setting",
    "settings",
    "should",
    "simple",
    "socket",
    "source",
    "static",
    "status",
    "stream",
    "string",
    "struct",
    "suffix",
    "summary",
    "system",
    "target",
    "teardown",
    "timeout",
    "update",
    "validate",
    "values",
    "verify",
    "version",
    "window",
    "worker",
    "wrapper",
    "writer",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CodeLanguage {
    #[default]
    Rust,
    Python,
    TypeScript,
    JavaScript,
    Go,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeSymbol {
    pub id: String,
    pub name: String,
    pub kind: String, // "fn" | "struct" | "enum" | "trait" | "class" | "interface" | "const" | "route" | "mcp_tool"
    pub file_path: String,
    pub line: usize,
    pub language: CodeLanguage,
    pub exported: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeEdge {
    pub from_file: String,
    pub to_file: String,
    pub relation: String, // "imports" | "calls_symbol" | "tests" | "exposes_route"
    pub symbol_or_ref: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CodeImpactIndex {
    pub version: u32,
    pub built_at: String,
    pub root_dir: Option<String>,
    pub files_indexed: Vec<String>,
    pub symbols: Vec<CodeSymbol>,
    pub edges: Vec<CodeEdge>,
    pub routes: Vec<(String, String)>,    // (route_path, file_path)
    pub mcp_tools: Vec<(String, String)>, // (tool_name, file_path)
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BlastRadiusReport {
    pub target: String,
    pub resolved_files: Vec<String>,
    pub resolved_symbols: Vec<String>,
    pub direct_callers: Vec<String>,
    pub transitive_impacted_files: Vec<String>,
    pub impacted_tests: Vec<String>,
    pub impacted_routes: Vec<String>,
    pub impacted_mcp_tools: Vec<String>,
    pub max_hops: usize,
    pub risk_level: String, // "low" | "medium" | "high" | "critical"
    pub summary_en: String,
    pub summary_th: String,
}

struct Patterns {
    // Rust symbols
    rs_fn: Regex,
    rs_struct: Regex,
    rs_enum: Regex,
    rs_trait: Regex,
    rs_const: Regex,
    // Rust imports / modules
    rs_mod_decl: Regex,
    rs_use_braced: Regex,
    rs_use_simple: Regex,
    rs_path_ref: Regex,
    rs_super_ref: Regex,
    // Python symbols & imports
    py_def: Regex,
    py_class: Regex,
    py_from_import: Regex,
    py_import: Regex,
    // TS / JS symbols & imports
    ts_fn: Regex,
    ts_class: Regex,
    ts_interface: Regex,
    ts_export_const: Regex,
    ts_import_from: Regex,
    ts_require: Regex,
    ts_dynamic_import: Regex,
    // Go symbols & imports
    go_func: Regex,
    go_type: Regex,
    go_import_single: Regex,
    go_import_block_start: Regex,
    go_quoted: Regex,
    // Shared routes & MCP tools
    route: Regex,
    mcp_tool: Regex,
}

fn patterns() -> &'static Patterns {
    static PATTERNS: OnceLock<Patterns> = OnceLock::new();
    PATTERNS.get_or_init(|| Patterns {
        rs_fn: Regex::new(
            r#"^\s*(pub(?:\s*\([^)]*\))?\s+)?(?:(?:default|const|async|unsafe)\s+)*(?:extern\s+"[^"]+"\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)"#,
        )
        .expect("valid rs_fn regex"),
        rs_struct: Regex::new(r"^\s*(pub(?:\s*\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)")
            .expect("valid rs_struct regex"),
        rs_enum: Regex::new(r"^\s*(pub(?:\s*\([^)]*\))?\s+)?enum\s+([A-Za-z_][A-Za-z0-9_]*)")
            .expect("valid rs_enum regex"),
        rs_trait: Regex::new(
            r"^\s*(pub(?:\s*\([^)]*\))?\s+)?(?:unsafe\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)",
        )
        .expect("valid rs_trait regex"),
        rs_const: Regex::new(
            r"^\s*(pub(?:\s*\([^)]*\))?\s+)?const\s+([A-Z_][A-Z0-9_]{2,})\s*:",
        )
        .expect("valid rs_const regex"),
        rs_mod_decl: Regex::new(
            r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;",
        )
        .expect("valid rs_mod_decl regex"),
        rs_use_braced: Regex::new(
            r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?use\s+([A-Za-z_][A-Za-z0-9_:]*)::\{([^}\n]+)\}",
        )
        .expect("valid rs_use_braced regex"),
        rs_use_simple: Regex::new(
            r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?use\s+([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+)",
        )
        .expect("valid rs_use_simple regex"),
        rs_path_ref: Regex::new(
            r"\b(?:crate|panyaforge)((?:::[A-Za-z_][A-Za-z0-9_]*)+)",
        )
        .expect("valid rs_path_ref regex"),
        rs_super_ref: Regex::new(r"\bsuper((?:::[A-Za-z_][A-Za-z0-9_]*)+)")
            .expect("valid rs_super_ref regex"),
        py_def: Regex::new(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
            .expect("valid py_def regex"),
        py_class: Regex::new(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(|:)")
            .expect("valid py_class regex"),
        py_from_import: Regex::new(r"^\s*from\s+(\.{0,3}[A-Za-z0-9_.]*)\s+import\s+([^\n#]+)")
            .expect("valid py_from_import regex"),
        py_import: Regex::new(r"^\s*import\s+([A-Za-z0-9_.,\s]+)")
            .expect("valid py_import regex"),
        ts_fn: Regex::new(
            r"^\s*(export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<|\()",
        )
        .expect("valid ts_fn regex"),
        ts_class: Regex::new(
            r"^\s*(export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)\b",
        )
        .expect("valid ts_class regex"),
        ts_interface: Regex::new(
            r"^\s*(export\s+)?interface\s+([A-Za-z_$][A-Za-z0-9_$]*)\b",
        )
        .expect("valid ts_interface regex"),
        ts_export_const: Regex::new(
            r"^\s*export\s+(?:default\s+)?const\s+([A-Za-z_$][A-Za-z0-9_$]*)\b",
        )
        .expect("valid ts_export_const regex"),
        ts_import_from: Regex::new(
            r#"(?:import|export)\s+(?:[^'"\n]+\s+from\s+)?["']([^"'\n]+)["']"#,
        )
        .expect("valid ts_import_from regex"),
        ts_require: Regex::new(r#"\brequire\s*\(\s*["']([^"'\n]+)["']\s*\)"#)
            .expect("valid ts_require regex"),
        ts_dynamic_import: Regex::new(r#"\bimport\s*\(\s*["']([^"'\n]+)["']\s*\)"#)
            .expect("valid ts_dynamic_import regex"),
        go_func: Regex::new(
            r"^\s*func\s+(?:\([^)]*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[|\()",
        )
        .expect("valid go_func regex"),
        go_type: Regex::new(
            r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]*\])?\s+(struct|interface)\b",
        )
        .expect("valid go_type regex"),
        go_import_single: Regex::new(
            r#"^\s*import\s+(?:(?:[A-Za-z_][A-Za-z0-9_]*|\.|_)\s+)?"([^"\n]+)""#,
        )
        .expect("valid go_import_single regex"),
        go_import_block_start: Regex::new(r"^\s*import\s*\(")
            .expect("valid go_import_block_start regex"),
        go_quoted: Regex::new(r#""([^"\n]+)""#).expect("valid go_quoted regex"),
        route: Regex::new(
            r#"(?i)(?:\.(?:route|nest|get|post|put|delete|patch)|(?:HandleFunc|Handle))\s*\(\s*["'](/[A-Za-z0-9_./:{}*-]*)["']"#,
        )
        .expect("valid route regex"),
        mcp_tool: Regex::new(r#"["']((?:panyaforge|brain)_[a-z0-9_]+)["']"#)
            .expect("valid mcp_tool regex"),
    })
}

/// Returns the canonical path to the persisted code impact graph (`<graph>/code_impact.json`).
pub fn code_impact_path(paths: &StorePaths) -> PathBuf {
    paths.graph.join("code_impact.json")
}

/// Scans `repo_dir` (bounded to `<= 2 MiB` per file, max 2,000 files, depth `<= 8`,
/// no symlink traversal) and builds a multi-language `CodeImpactIndex`.
pub fn build_code_impact_from_dir(
    repo_dir: &Path,
    exclude_paths: Option<&[String]>,
) -> Result<CodeImpactIndex> {
    if !repo_dir.exists() {
        bail!("repository directory does not exist: {}", repo_dir.display());
    }
    if !repo_dir.is_dir() {
        bail!("repository path is not a directory: {}", repo_dir.display());
    }

    let excludes = compile_excludes(exclude_paths);
    let mut source_files: Vec<SourceFile> = Vec::new();

    let walker = WalkDir::new(repo_dir)
        .max_depth(MAX_WALK_DEPTH)
        .follow_links(false)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|entry| !should_skip_entry(entry, repo_dir, &excludes));

    for entry in walker.flatten() {
        if source_files.len() >= MAX_INDEXED_FILES {
            break;
        }
        if !entry.file_type().is_file() {
            continue;
        }
        let Some(rel_path) = relative_normalized(repo_dir, entry.path()) else {
            continue;
        };
        if is_excluded(&rel_path, &excludes) {
            continue;
        }
        let Some(language) = detect_language(&rel_path) else {
            continue;
        };
        let Some(content) = read_bounded_utf8(entry.path(), MAX_SOURCE_FILE_BYTES) else {
            continue;
        };
        source_files.push(SourceFile {
            path: rel_path,
            language,
            content,
        });
    }

    let root_str = repo_dir.to_string_lossy().to_string();
    Ok(build_index_from_files(source_files, Some(root_str)))
}

/// Builds a `CodeImpactIndex` directly from in-memory Second Brain documents.
pub fn build_code_impact_from_brain_docs(docs: &[BrainDocument]) -> CodeImpactIndex {
    let mut by_path: HashMap<String, SourceFile> = HashMap::new();

    for doc in docs {
        if doc.content.len() as u64 > MAX_SOURCE_FILE_BYTES {
            continue;
        }
        let Some(raw_path) = resolve_doc_code_path(doc) else {
            continue;
        };
        let norm_path = normalize_rel_path(&raw_path);
        if norm_path.is_empty() {
            continue;
        }
        let language = match detect_language(&norm_path) {
            Some(lang) => lang,
            None if doc.kind == BrainDocKind::CodeFile => {
                let Some(lang) = doc
                    .metadata
                    .get("language")
                    .map(String::as_str)
                    .and_then(parse_language_hint)
                else {
                    continue;
                };
                lang
            }
            None => continue,
        };
        if by_path.len() >= MAX_INDEXED_FILES && !by_path.contains_key(&norm_path) {
            continue;
        }
        by_path.insert(
            norm_path.clone(),
            SourceFile {
                path: norm_path,
                language,
                content: doc.content.clone(),
            },
        );
    }

    let mut source_files: Vec<SourceFile> = by_path.into_values().collect();
    source_files.sort_by(|a, b| a.path.cmp(&b.path));
    build_index_from_files(source_files, None)
}

/// Atomically persists the `CodeImpactIndex` to `<graph>/code_impact.json`.
pub fn save_code_impact(paths: &StorePaths, index: &CodeImpactIndex) -> Result<()> {
    let path = code_impact_path(paths);
    let bytes =
        serde_json::to_vec_pretty(index).context("failed to serialize code impact index")?;
    atomic_write(&path, &bytes)
        .with_context(|| format!("failed to persist code impact index to {}", path.display()))
}

/// Loads `<graph>/code_impact.json` if present (bounded to 32 MiB).
pub fn load_code_impact(paths: &StorePaths) -> Result<Option<CodeImpactIndex>> {
    let path = code_impact_path(paths);
    let file = match fs::File::open(&path) {
        Ok(f) => f,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to open code impact index at {}", path.display()))
        }
    };
    let meta = file
        .metadata()
        .with_context(|| format!("failed to inspect code impact index at {}", path.display()))?;
    if meta.len() > MAX_INDEX_FILE_BYTES {
        bail!(
            "code impact index {} exceeds {} byte limit ({} bytes)",
            path.display(),
            MAX_INDEX_FILE_BYTES,
            meta.len()
        );
    }
    let mut bytes = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(MAX_INDEX_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read code impact index at {}", path.display()))?;
    if bytes.len() as u64 > MAX_INDEX_FILE_BYTES {
        bail!(
            "code impact index {} exceeds {} byte limit",
            path.display(),
            MAX_INDEX_FILE_BYTES
        );
    }
    let index: CodeImpactIndex = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse code impact index at {}", path.display()))?;
    Ok(Some(index))
}

/// Computes transitive blast radius for a file path or symbol name using reverse
/// BFS up to `max_hops.clamp(1, 6)`.
pub fn compute_blast_radius(
    index: &CodeImpactIndex,
    target: &str,
    max_hops: usize,
) -> BlastRadiusReport {
    let clamped_hops = max_hops.clamp(1, 6);
    let trimmed = target.trim();

    if trimmed.is_empty() || index.files_indexed.is_empty() {
        return empty_blast_radius(target, clamped_hops);
    }

    let (resolved_files, resolved_symbols) = resolve_target(index, trimmed);
    if resolved_files.is_empty() {
        return empty_blast_radius(target, clamped_hops);
    }

    let mut rev_adj: HashMap<&str, BTreeSet<&str>> = HashMap::new();
    for edge in &index.edges {
        if edge.from_file != edge.to_file {
            rev_adj
                .entry(edge.to_file.as_str())
                .or_default()
                .insert(edge.from_file.as_str());
        }
    }

    let mut visited: HashSet<String> = resolved_files.iter().cloned().collect();
    let mut queue: VecDeque<(String, usize)> = resolved_files
        .iter()
        .cloned()
        .map(|f| (f, 0))
        .collect();
    let mut direct_callers_set: BTreeSet<String> = BTreeSet::new();
    let mut transitive_set: BTreeSet<String> = BTreeSet::new();

    while let Some((current, depth)) = queue.pop_front() {
        if depth >= clamped_hops {
            continue;
        }
        if let Some(callers) = rev_adj.get(current.as_str()) {
            for &caller in callers {
                if visited.insert(caller.to_string()) {
                    let next_depth = depth + 1;
                    if next_depth == 1 {
                        direct_callers_set.insert(caller.to_string());
                    }
                    transitive_set.insert(caller.to_string());
                    queue.push_back((caller.to_string(), next_depth));
                }
            }
        }
    }

    let direct_callers: Vec<String> = direct_callers_set.into_iter().collect();
    let transitive_impacted_files: Vec<String> = transitive_set.into_iter().collect();
    let impacted_tests: Vec<String> = transitive_impacted_files
        .iter()
        .filter(|p| is_test_file(p))
        .cloned()
        .collect();

    let affected_scope: HashSet<&str> = resolved_files
        .iter()
        .chain(transitive_impacted_files.iter())
        .map(String::as_str)
        .collect();

    let impacted_routes: Vec<String> = index
        .routes
        .iter()
        .filter(|(_, file)| affected_scope.contains(file.as_str()))
        .map(|(route, _)| route.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let impacted_mcp_tools: Vec<String> = index
        .mcp_tools
        .iter()
        .filter(|(_, file)| affected_scope.contains(file.as_str()))
        .map(|(tool, _)| tool.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let risk_level = if transitive_impacted_files.len() >= 10
        || (!impacted_routes.is_empty() && transitive_impacted_files.len() >= 5)
    {
        "critical"
    } else if transitive_impacted_files.len() >= 5 || !impacted_mcp_tools.is_empty() {
        "high"
    } else if transitive_impacted_files.len() >= 2 {
        "medium"
    } else {
        "low"
    };

    let risk_th = match risk_level {
        "critical" => "วิกฤต",
        "high" => "สูง",
        "medium" => "ปานกลาง",
        _ => "ต่ำ",
    };

    let summary_en = format!(
        "Target '{trimmed}' resolved {} file(s); {} direct caller(s), {} transitive impacted file(s), {} test(s), {} route(s), {} MCP tool(s) within {} hop(s) (risk: {risk_level}).",
        resolved_files.len(),
        direct_callers.len(),
        transitive_impacted_files.len(),
        impacted_tests.len(),
        impacted_routes.len(),
        impacted_mcp_tools.len(),
        clamped_hops
    );

    let summary_th = format!(
        "เป้าหมาย '{trimmed}' ตรงกับ {} ไฟล์: กระทบผู้เรียกโดยตรง {} ไฟล์, กระทบต่อเนื่องทั้งหมด {} ไฟล์, เทสต์ {} ไฟล์, เส้นทาง API {} รายการ, เครื่องมือ MCP {} รายการ ภายใน {} ฮอป (ระดับความเสี่ยง: {risk_th})",
        resolved_files.len(),
        direct_callers.len(),
        transitive_impacted_files.len(),
        impacted_tests.len(),
        impacted_routes.len(),
        impacted_mcp_tools.len(),
        clamped_hops
    );

    BlastRadiusReport {
        target: target.to_string(),
        resolved_files,
        resolved_symbols,
        direct_callers,
        transitive_impacted_files,
        impacted_tests,
        impacted_routes,
        impacted_mcp_tools,
        max_hops: clamped_hops,
        risk_level: risk_level.to_string(),
        summary_en,
        summary_th,
    }
}

/// Returns up to `limit.clamp(1, 200)` symbols (excluding `main`, `new`, `default`,
/// `tests`, `test_*`, and external entrypoints) whose name never appears in any
/// `CodeEdge::symbol_or_ref` from another file.
pub fn find_orphan_symbols(index: &CodeImpactIndex, limit: usize) -> Vec<CodeSymbol> {
    let cap = limit.clamp(1, 200);
    let mut callers_by_ref: HashMap<&str, HashSet<&str>> = HashMap::new();
    for edge in &index.edges {
        if edge.from_file != edge.to_file {
            callers_by_ref
                .entry(edge.symbol_or_ref.as_str())
                .or_default()
                .insert(edge.from_file.as_str());
        }
    }

    let mut orphans = Vec::new();
    for sym in &index.symbols {
        if orphans.len() >= cap {
            break;
        }
        if sym.kind == "route" || sym.kind == "mcp_tool" {
            continue;
        }
        if is_excluded_orphan_name(&sym.name) {
            continue;
        }
        let referenced_elsewhere = callers_by_ref
            .get(sym.name.as_str())
            .is_some_and(|callers| callers.iter().any(|caller| *caller != sym.file_path.as_str()));
        if !referenced_elsewhere {
            orphans.push(sym.clone());
        }
    }
    orphans
}

// ---------------------------------------------------------------------------
// Internal implementation
// ---------------------------------------------------------------------------

struct SourceFile {
    path: String,
    language: CodeLanguage,
    content: String,
}

struct CompiledExclude {
    normalized: String,
    glob: Option<glob::Pattern>,
}

fn compile_excludes(exclude_paths: Option<&[String]>) -> Vec<CompiledExclude> {
    let Some(raw_list) = exclude_paths else {
        return Vec::new();
    };
    raw_list
        .iter()
        .filter_map(|raw| {
            let norm = normalize_rel_path(raw).trim_end_matches('/').to_string();
            if norm.is_empty() {
                return None;
            }
            let glob = if norm.contains('*') || norm.contains('?') || norm.contains('[') {
                glob::Pattern::new(&norm).ok()
            } else {
                None
            };
            Some(CompiledExclude {
                normalized: norm,
                glob,
            })
        })
        .collect()
}

fn should_skip_entry(entry: &DirEntry, repo_dir: &Path, excludes: &[CompiledExclude]) -> bool {
    if entry.depth() == 0 {
        return false;
    }
    if entry.file_type().is_dir()
        && entry
            .file_name()
            .to_str()
            .is_some_and(|name| SKIPPED_DIRS.contains(&name))
    {
        return true;
    }
    if !excludes.is_empty()
        && relative_normalized(repo_dir, entry.path())
            .is_some_and(|rel| is_excluded(&rel, excludes))
    {
        return true;
    }
    false
}

fn is_excluded(rel_path: &str, excludes: &[CompiledExclude]) -> bool {
    for ex in excludes {
        if rel_path == ex.normalized
            || rel_path
                .strip_prefix(&ex.normalized)
                .is_some_and(|rest| rest.starts_with('/'))
        {
            return true;
        }
        if !ex.normalized.contains('/') && rel_path.split('/').any(|seg| seg == ex.normalized) {
            return true;
        }
        if ex.glob.as_ref().is_some_and(|pat| pat.matches(rel_path)) {
            return true;
        }
    }
    false
}

fn relative_normalized(repo_dir: &Path, full_path: &Path) -> Option<String> {
    let rel = full_path.strip_prefix(repo_dir).ok()?;
    let norm = normalize_rel_path(&rel.to_string_lossy());
    if norm.is_empty() {
        None
    } else {
        Some(norm)
    }
}

fn normalize_rel_path(raw: &str) -> String {
    let mut s = raw.trim().replace('\\', "/");
    while let Some(stripped) = s.strip_prefix("./") {
        s = stripped.to_string();
    }
    while s.contains("//") {
        s = s.replace("//", "/");
    }
    s
}

fn detect_language(path: &str) -> Option<CodeLanguage> {
    let ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)?;
    match ext.as_str() {
        "rs" => Some(CodeLanguage::Rust),
        "py" => Some(CodeLanguage::Python),
        "ts" | "tsx" => Some(CodeLanguage::TypeScript),
        "js" | "jsx" | "mjs" => Some(CodeLanguage::JavaScript),
        "go" => Some(CodeLanguage::Go),
        _ => None,
    }
}

fn parse_language_hint(hint: &str) -> Option<CodeLanguage> {
    match hint.trim().to_ascii_lowercase().as_str() {
        "rust" | "rs" => Some(CodeLanguage::Rust),
        "python" | "py" => Some(CodeLanguage::Python),
        "typescript" | "ts" | "tsx" => Some(CodeLanguage::TypeScript),
        "javascript" | "js" | "jsx" | "mjs" => Some(CodeLanguage::JavaScript),
        "go" | "golang" => Some(CodeLanguage::Go),
        _ => None,
    }
}

fn resolve_doc_code_path(doc: &BrainDocument) -> Option<String> {
    if let Some(p) = doc.source_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return Some(p.to_string());
    }
    if let Some(p) = doc
        .metadata
        .get("file_path")
        .or_else(|| doc.metadata.get("path"))
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(p.to_string());
    }
    let src = doc.source.trim();
    if !src.is_empty() && detect_language(src).is_some() {
        return Some(src.to_string());
    }
    let title = doc.title.trim();
    if !title.is_empty() && detect_language(title).is_some() {
        return Some(title.to_string());
    }
    None
}

fn read_bounded_utf8(path: &Path, max_bytes: u64) -> Option<String> {
    let file = fs::File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if meta.len() > max_bytes {
        return None;
    }
    let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(max_bytes + 1).read_to_end(&mut buf).ok()?;
    if buf.len() as u64 > max_bytes {
        return None;
    }
    String::from_utf8(buf).ok()
}

fn is_test_file(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    if lower.starts_with("tests/")
        || lower.contains("/tests/")
        || lower.starts_with("__tests__/")
        || lower.contains("/__tests__/")
    {
        return true;
    }
    let file_name = lower.rsplit('/').next().unwrap_or(&lower);
    file_name.starts_with("test_")
        || file_name.contains("_test.")
        || file_name.contains("_tests.")
        || file_name.contains(".test.")
        || file_name.contains(".spec.")
}

fn is_excluded_orphan_name(name: &str) -> bool {
    matches!(name, "main" | "new" | "default" | "tests") || name.starts_with("test_")
}

fn is_generic_identifier(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    GENERIC_IDENTIFIERS.binary_search(&lower.as_str()).is_ok()
}

fn build_index_from_files(
    source_files: Vec<SourceFile>,
    root_dir: Option<String>,
) -> CodeImpactIndex {
    let indexed_set: HashSet<String> = source_files.iter().map(|f| f.path.clone()).collect();
    let files_indexed: Vec<String> = {
        let mut v: Vec<String> = indexed_set.iter().cloned().collect();
        v.sort();
        v
    };

    // Map Go package directories -> non-test .go files in that directory.
    let mut go_pkg_files: HashMap<String, Vec<String>> = HashMap::new();
    for sf in &source_files {
        if sf.language == CodeLanguage::Go && !sf.path.ends_with("_test.go") {
            let pkg_dir = parent_dir(&sf.path);
            if !pkg_dir.is_empty() {
                go_pkg_files
                    .entry(pkg_dir)
                    .or_default()
                    .push(sf.path.clone());
            }
        }
    }

    let mut symbols: Vec<CodeSymbol> = Vec::new();
    let mut routes_set: BTreeSet<(String, String)> = BTreeSet::new();
    let mut mcp_tools_set: BTreeSet<(String, String)> = BTreeSet::new();
    let mut edge_set: BTreeSet<(String, String, String, String)> = BTreeSet::new();

    // Pass 1: Extract symbols, routes, MCP tools, and import edges per file.
    for sf in &source_files {
        extract_file_symbols_and_endpoints(
            sf,
            &mut symbols,
            &mut routes_set,
            &mut mcp_tools_set,
            &mut edge_set,
        );
        extract_file_imports(sf, &indexed_set, &go_pkg_files, &mut edge_set);
    }

    // Pass 2: Build distinctive exported symbol index and scan cross-file references.
    let mut symbol_definers: HashMap<String, Vec<String>> = HashMap::new();
    for sym in &symbols {
        if !sym.exported
            || sym.kind == "route"
            || sym.kind == "mcp_tool"
            || sym.name.len() < MIN_DISTINCTIVE_SYMBOL_LEN
            || is_generic_identifier(&sym.name)
        {
            continue;
        }
        let files = symbol_definers.entry(sym.name.clone()).or_default();
        if !files.contains(&sym.file_path) {
            files.push(sym.file_path.clone());
        }
    }
    symbol_definers.retain(|_, files| !files.is_empty() && files.len() <= MAX_SYMBOL_DEFINING_FILES);

    if !symbol_definers.is_empty() {
        for sf in &source_files {
            if edge_set.len() >= MAX_EDGES {
                break;
            }
            let relation = if is_test_file(&sf.path) {
                "tests"
            } else {
                "calls_symbol"
            };
            let idents = extract_identifiers(&sf.content, sf.language);
            for ident in idents {
                if edge_set.len() >= MAX_EDGES {
                    break;
                }
                if let Some(def_files) = symbol_definers.get(ident.as_str()) {
                    for def_file in def_files {
                        if def_file != &sf.path {
                            edge_set.insert((
                                sf.path.clone(),
                                def_file.clone(),
                                relation.to_string(),
                                ident.clone(),
                            ));
                        }
                    }
                }
            }
        }
    }

    symbols.sort_by(|a, b| {
        a.file_path
            .cmp(&b.file_path)
            .then_with(|| a.line.cmp(&b.line))
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.kind.cmp(&b.kind))
    });
    symbols.dedup_by(|a, b| a.id == b.id);

    let edges: Vec<CodeEdge> = edge_set
        .into_iter()
        .take(MAX_EDGES)
        .map(|(from_file, to_file, relation, symbol_or_ref)| CodeEdge {
            from_file,
            to_file,
            relation,
            symbol_or_ref,
        })
        .collect();

    CodeImpactIndex {
        version: CODE_IMPACT_VERSION,
        built_at: Utc::now().to_rfc3339(),
        root_dir,
        files_indexed,
        symbols,
        edges,
        routes: routes_set.into_iter().collect(),
        mcp_tools: mcp_tools_set.into_iter().collect(),
    }
}

fn is_comment_line(trimmed: &str, language: CodeLanguage) -> bool {
    if trimmed.is_empty() {
        return true;
    }
    match language {
        CodeLanguage::Python => trimmed.starts_with('#'),
        CodeLanguage::Rust
        | CodeLanguage::TypeScript
        | CodeLanguage::JavaScript
        | CodeLanguage::Go => {
            trimmed.starts_with("//") || trimmed.starts_with("/*") || trimmed.starts_with('*')
        }
    }
}

fn make_symbol(
    file_path: &str,
    line: usize,
    language: CodeLanguage,
    kind: &str,
    name: &str,
    exported: bool,
) -> CodeSymbol {
    CodeSymbol {
        id: format!("{file_path}::{kind}::{name}@{line}"),
        name: name.to_string(),
        kind: kind.to_string(),
        file_path: file_path.to_string(),
        line,
        language,
        exported,
    }
}

fn extract_file_symbols_and_endpoints(
    sf: &SourceFile,
    symbols: &mut Vec<CodeSymbol>,
    routes_set: &mut BTreeSet<(String, String)>,
    mcp_tools_set: &mut BTreeSet<(String, String)>,
    edge_set: &mut BTreeSet<(String, String, String, String)>,
) {
    let pat = patterns();
    for (idx, line_text) in sf.content.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = line_text.trim();
        if is_comment_line(trimmed, sf.language) {
            continue;
        }

        match sf.language {
            CodeLanguage::Rust => {
                if let Some(cap) = pat.rs_fn.captures(line_text) {
                    symbols.push(make_symbol(
                        &sf.path,
                        line_no,
                        sf.language,
                        "fn",
                        &cap[2],
                        cap.get(1).is_some(),
                    ));
                } else if let Some(cap) = pat.rs_struct.captures(line_text) {
                    symbols.push(make_symbol(
                        &sf.path,
                        line_no,
                        sf.language,
                        "struct",
                        &cap[2],
                        cap.get(1).is_some(),
                    ));
                } else if let Some(cap) = pat.rs_enum.captures(line_text) {
                    symbols.push(make_symbol(
                        &sf.path,
                        line_no,
                        sf.language,
                        "enum",
                        &cap[2],
                        cap.get(1).is_some(),
                    ));
                } else if let Some(cap) = pat.rs_trait.captures(line_text) {
                    symbols.push(make_symbol(
                        &sf.path,
                        line_no,
                        sf.language,
                        "trait",
                        &cap[2],
                        cap.get(1).is_some(),
                    ));
                } else if let Some(cap) = pat.rs_const.captures(line_text) {
                    symbols.push(make_symbol(
                        &sf.path,
                        line_no,
                        sf.language,
                        "const",
                        &cap[2],
                        cap.get(1).is_some(),
                    ));
                }
            }
            CodeLanguage::Python => {
                if let Some(cap) = pat.py_def.captures(line_text) {
                    let name = &cap[1];
                    symbols.push(make_symbol(
                        &sf.path,
                        line_no,
                        sf.language,
                        "fn",
                        name,
                        !name.starts_with('_'),
                    ));
                } else if let Some(cap) = pat.py_class.captures(line_text) {
                    let name = &cap[1];
                    symbols.push(make_symbol(
                        &sf.path,
                        line_no,
                        sf.language,
                        "class",
                        name,
                        !name.starts_with('_'),
                    ));
                }
            }
            CodeLanguage::TypeScript | CodeLanguage::JavaScript => {
                if let Some(cap) = pat.ts_fn.captures(line_text) {
                    symbols.push(make_symbol(
                        &sf.path,
                        line_no,
                        sf.language,
                        "fn",
                        &cap[2],
                        cap.get(1).is_some(),
                    ));
                } else if let Some(cap) = pat.ts_class.captures(line_text) {
                    symbols.push(make_symbol(
                        &sf.path,
                        line_no,
                        sf.language,
                        "class",
                        &cap[2],
                        cap.get(1).is_some(),
                    ));
                } else if let Some(cap) = pat.ts_interface.captures(line_text) {
                    symbols.push(make_symbol(
                        &sf.path,
                        line_no,
                        sf.language,
                        "interface",
                        &cap[2],
                        cap.get(1).is_some(),
                    ));
                } else if let Some(cap) = pat.ts_export_const.captures(line_text) {
                    symbols.push(make_symbol(
                        &sf.path,
                        line_no,
                        sf.language,
                        "const",
                        &cap[1],
                        true,
                    ));
                }
            }
            CodeLanguage::Go => {
                if let Some(cap) = pat.go_func.captures(line_text) {
                    let name = &cap[1];
                    let exported = name.chars().next().is_some_and(|c| c.is_ascii_uppercase());
                    symbols.push(make_symbol(
                        &sf.path,
                        line_no,
                        sf.language,
                        "fn",
                        name,
                        exported,
                    ));
                } else if let Some(cap) = pat.go_type.captures(line_text) {
                    let name = &cap[1];
                    let kind = &cap[2];
                    let exported = name.chars().next().is_some_and(|c| c.is_ascii_uppercase());
                    symbols.push(make_symbol(
                        &sf.path,
                        line_no,
                        sf.language,
                        kind,
                        name,
                        exported,
                    ));
                }
            }
        }

        // Routes
        for cap in pat.route.captures_iter(line_text) {
            let route_path = cap[1].to_string();
            if routes_set.insert((route_path.clone(), sf.path.clone())) {
                symbols.push(make_symbol(
                    &sf.path,
                    line_no,
                    sf.language,
                    "route",
                    &route_path,
                    true,
                ));
                if edge_set.len() < MAX_EDGES {
                    edge_set.insert((
                        sf.path.clone(),
                        sf.path.clone(),
                        "exposes_route".to_string(),
                        route_path,
                    ));
                }
            }
        }

        // MCP tool names
        for cap in pat.mcp_tool.captures_iter(line_text) {
            let tool_name = cap[1].to_string();
            if mcp_tools_set.insert((tool_name.clone(), sf.path.clone())) {
                symbols.push(make_symbol(
                    &sf.path,
                    line_no,
                    sf.language,
                    "mcp_tool",
                    &tool_name,
                    true,
                ));
            }
        }
    }
}

fn extract_file_imports(
    sf: &SourceFile,
    indexed_set: &HashSet<String>,
    go_pkg_files: &HashMap<String, Vec<String>>,
    edge_set: &mut BTreeSet<(String, String, String, String)>,
) {
    match sf.language {
        CodeLanguage::Rust => extract_rust_imports(sf, indexed_set, edge_set),
        CodeLanguage::Python => extract_python_imports(sf, indexed_set, edge_set),
        CodeLanguage::TypeScript | CodeLanguage::JavaScript => {
            extract_ts_js_imports(sf, indexed_set, edge_set);
        }
        CodeLanguage::Go => extract_go_imports(sf, go_pkg_files, edge_set),
    }
}

fn record_import_edge(
    from_file: &str,
    to_file: &str,
    ref_str: &str,
    edge_set: &mut BTreeSet<(String, String, String, String)>,
) {
    if from_file != to_file && edge_set.len() < MAX_EDGES {
        edge_set.insert((
            from_file.to_string(),
            to_file.to_string(),
            "imports".to_string(),
            ref_str.to_string(),
        ));
    }
}

fn extract_rust_imports(
    sf: &SourceFile,
    indexed_set: &HashSet<String>,
    edge_set: &mut BTreeSet<(String, String, String, String)>,
) {
    let pat = patterns();
    let dir = parent_dir(&sf.path);
    let file_stem = Path::new(&sf.path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");

    for line_text in sf.content.lines() {
        let trimmed = line_text.trim();
        if is_comment_line(trimmed, CodeLanguage::Rust) {
            continue;
        }

        // `mod foo;`
        if let Some(cap) = pat.rs_mod_decl.captures(line_text) {
            let mod_name = &cap[1];
            let mut candidates = Vec::new();
            if matches!(file_stem, "mod" | "lib" | "main") {
                candidates.push(join_rel(&dir, &format!("{mod_name}.rs")));
                candidates.push(join_rel(&dir, &format!("{mod_name}/mod.rs")));
            } else {
                let sub_dir = join_rel(&dir, file_stem);
                candidates.push(join_rel(&sub_dir, &format!("{mod_name}.rs")));
                candidates.push(join_rel(&sub_dir, &format!("{mod_name}/mod.rs")));
                candidates.push(join_rel(&dir, &format!("{mod_name}.rs")));
                candidates.push(join_rel(&dir, &format!("{mod_name}/mod.rs")));
            }
            for cand in candidates {
                if indexed_set.contains(&cand) {
                    record_import_edge(&sf.path, &cand, &format!("mod {mod_name}"), edge_set);
                    break;
                }
            }
            continue;
        }

        // Braced use: `use crate::brain::{tokens, memory};`
        if let Some(cap) = pat.rs_use_braced.captures(line_text) {
            let base = &cap[1];
            for item in cap[2].split(',') {
                let cleaned = item
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim();
                if cleaned.is_empty() || cleaned == "*" {
                    continue;
                }
                let full_path = if cleaned == "self" {
                    base.to_string()
                } else {
                    format!("{base}::{cleaned}")
                };
                if let Some(target) = resolve_rust_use_path(&sf.path, &full_path, indexed_set) {
                    record_import_edge(&sf.path, &target, &full_path, edge_set);
                }
            }
            continue;
        }

        // Simple use: `use crate::a::b;` or `use panyaforge::a::b;` or `use super::x;`
        if let Some(cap) = pat.rs_use_simple.captures(line_text) {
            let full_path = &cap[1];
            if let Some(target) = resolve_rust_use_path(&sf.path, full_path, indexed_set) {
                record_import_edge(&sf.path, &target, full_path, edge_set);
            }
        }

        // Inline `crate::...` / `panyaforge::...` paths
        for cap in pat.rs_path_ref.captures_iter(line_text) {
            let tail = cap[1].trim_start_matches("::");
            let segs: Vec<&str> = tail.split("::").filter(|s| !s.is_empty()).collect();
            if let Some(target) = resolve_rust_segments(&segs, indexed_set) {
                record_import_edge(&sf.path, &target, &cap[0], edge_set);
            }
        }

        // Inline `super::...` paths
        for cap in pat.rs_super_ref.captures_iter(line_text) {
            let tail = cap[1].trim_start_matches("::");
            if let Some(target) = resolve_rust_super(&sf.path, tail, indexed_set) {
                record_import_edge(&sf.path, &target, &cap[0], edge_set);
            }
        }
    }
}

fn resolve_rust_use_path(
    from_file: &str,
    use_path: &str,
    indexed_set: &HashSet<String>,
) -> Option<String> {
    let segs: Vec<&str> = use_path.split("::").filter(|s| !s.is_empty()).collect();
    if segs.is_empty() {
        return None;
    }
    match segs[0] {
        "crate" | "panyaforge" => resolve_rust_segments(&segs[1..], indexed_set),
        "super" => {
            let tail = segs[1..].join("::");
            resolve_rust_super(from_file, &tail, indexed_set)
        }
        "self" => {
            let dir = parent_dir(from_file);
            resolve_rust_segments_in_base(&dir, &segs[1..], indexed_set)
        }
        _ => {
            // Support integration tests importing the crate under another crate name
            // (e.g. `use my_crate::module::func;`).
            resolve_rust_segments(&segs[1..], indexed_set)
        }
    }
}

fn resolve_rust_super(
    from_file: &str,
    tail: &str,
    indexed_set: &HashSet<String>,
) -> Option<String> {
    let segs: Vec<&str> = tail.split("::").filter(|s| !s.is_empty()).collect();
    if segs.is_empty() {
        return None;
    }
    let dir = parent_dir(from_file);
    let file_stem = Path::new(from_file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let bases: Vec<String> = if matches!(file_stem, "mod" | "lib" | "main") {
        vec![parent_dir(&dir), dir]
    } else {
        vec![dir.clone(), parent_dir(&dir)]
    };

    for base in bases {
        if let Some(found) = resolve_rust_segments_in_base(&base, &segs, indexed_set) {
            return Some(found);
        }
    }
    None
}

fn resolve_rust_segments(segs: &[&str], indexed_set: &HashSet<String>) -> Option<String> {
    if segs.is_empty() {
        return None;
    }
    for len in (1..=segs.len()).rev() {
        let joined = segs[..len].join("/");
        for cand in [
            format!("src/{joined}.rs"),
            format!("src/{joined}/mod.rs"),
            format!("{joined}.rs"),
            format!("{joined}/mod.rs"),
        ] {
            if indexed_set.contains(&cand) {
                return Some(cand);
            }
        }
    }
    None
}

fn resolve_rust_segments_in_base(
    base: &str,
    segs: &[&str],
    indexed_set: &HashSet<String>,
) -> Option<String> {
    if segs.is_empty() {
        return None;
    }
    for len in (1..=segs.len()).rev() {
        let joined = segs[..len].join("/");
        let prefix = join_rel(base, &joined);
        for cand in [format!("{prefix}.rs"), format!("{prefix}/mod.rs")] {
            if indexed_set.contains(&cand) {
                return Some(cand);
            }
        }
    }
    None
}

fn extract_python_imports(
    sf: &SourceFile,
    indexed_set: &HashSet<String>,
    edge_set: &mut BTreeSet<(String, String, String, String)>,
) {
    let pat = patterns();
    let dir = parent_dir(&sf.path);

    for line_text in sf.content.lines() {
        let trimmed = line_text.trim();
        if is_comment_line(trimmed, CodeLanguage::Python) {
            continue;
        }

        if let Some(cap) = pat.py_from_import.captures(line_text) {
            let module = cap[1].trim();
            let imported = cap[2].trim();
            let dots = module.chars().take_while(|&c| c == '.').count();
            let remainder = &module[dots..];

            let mut base_dir = dir.clone();
            for _ in 1..dots {
                base_dir = parent_dir(&base_dir);
            }

            let mut resolved_any = false;
            if !remainder.is_empty() {
                let rel_mod = remainder.replace('.', "/");
                let target_opt = if dots > 0 {
                    resolve_python_module_in_base(&base_dir, &rel_mod, indexed_set)
                } else {
                    resolve_python_module(&rel_mod, &dir, indexed_set)
                };
                if let Some(target) = target_opt {
                    record_import_edge(&sf.path, &target, module, edge_set);
                    resolved_any = true;
                }
            }

            // Also resolve `from pkg import submod` or `from . import submod`
            if !resolved_any || dots > 0 {
                for raw_item in imported.split(',') {
                    let item = raw_item
                        .trim()
                        .trim_matches(|c| c == '(' || c == ')')
                        .split_whitespace()
                        .next()
                        .unwrap_or("");
                    if item.is_empty() || item == "*" {
                        continue;
                    }
                    let sub_path = if remainder.is_empty() {
                        item.to_string()
                    } else {
                        format!("{}/{item}", remainder.replace('.', "/"))
                    };
                    let target_opt = if dots > 0 {
                        resolve_python_module_in_base(&base_dir, &sub_path, indexed_set)
                    } else {
                        resolve_python_module(&sub_path, &dir, indexed_set)
                    };
                    if let Some(target) = target_opt {
                        let ref_label = if remainder.is_empty() {
                            format!("{module}{item}")
                        } else {
                            format!("{module}.{item}")
                        };
                        record_import_edge(&sf.path, &target, &ref_label, edge_set);
                    }
                }
            }
            continue;
        }

        if let Some(cap) = pat.py_import.captures(line_text) {
            for raw_item in cap[1].split(',') {
                let mod_name = raw_item.split_whitespace().next().unwrap_or("");
                if mod_name.is_empty() {
                    continue;
                }
                let rel_mod = mod_name.replace('.', "/");
                if let Some(target) = resolve_python_module(&rel_mod, &dir, indexed_set) {
                    record_import_edge(&sf.path, &target, mod_name, edge_set);
                }
            }
        }
    }
}

fn resolve_python_module(
    rel_mod: &str,
    from_dir: &str,
    indexed_set: &HashSet<String>,
) -> Option<String> {
    let mut candidates = vec![
        format!("{rel_mod}.py"),
        format!("{rel_mod}/__init__.py"),
        format!("src/{rel_mod}.py"),
        format!("src/{rel_mod}/__init__.py"),
    ];
    if !from_dir.is_empty() {
        let local = join_rel(from_dir, rel_mod);
        candidates.push(format!("{local}.py"));
        candidates.push(format!("{local}/__init__.py"));
    }
    candidates.into_iter().find(|c| indexed_set.contains(c))
}

fn resolve_python_module_in_base(
    base_dir: &str,
    rel_mod: &str,
    indexed_set: &HashSet<String>,
) -> Option<String> {
    let joined = join_rel(base_dir, rel_mod);
    [format!("{joined}.py"), format!("{joined}/__init__.py")]
        .into_iter()
        .find(|c| indexed_set.contains(c))
}

fn extract_ts_js_imports(
    sf: &SourceFile,
    indexed_set: &HashSet<String>,
    edge_set: &mut BTreeSet<(String, String, String, String)>,
) {
    let pat = patterns();
    let dir = parent_dir(&sf.path);

    for line_text in sf.content.lines() {
        let trimmed = line_text.trim();
        if is_comment_line(trimmed, sf.language) {
            continue;
        }
        for regex in [&pat.ts_import_from, &pat.ts_require, &pat.ts_dynamic_import] {
            for cap in regex.captures_iter(line_text) {
                let spec = cap[1].trim();
                if let Some(target) = resolve_ts_js_specifier(&dir, spec, indexed_set) {
                    record_import_edge(&sf.path, &target, spec, edge_set);
                }
            }
        }
    }
}

fn resolve_ts_js_specifier(
    from_dir: &str,
    spec: &str,
    indexed_set: &HashSet<String>,
) -> Option<String> {
    let base_candidates: Vec<String> = if spec.starts_with('.') {
        vec![resolve_relative_posix(from_dir, spec)?]
    } else {
        let rest = spec
            .strip_prefix("@/")
            .or_else(|| spec.strip_prefix("~/"))?;
        vec![format!("src/{rest}"), rest.to_string()]
    };

    const EXTS: &[&str] = &["ts", "tsx", "js", "jsx", "mjs"];

    for base in base_candidates {
        if indexed_set.contains(&base) {
            return Some(base);
        }
        // Handle TypeScript ESM imports referencing `.js`/`.mjs` for `.ts`/`.tsx` sources.
        let stripped = base
            .strip_suffix(".js")
            .or_else(|| base.strip_suffix(".mjs"))
            .or_else(|| base.strip_suffix(".jsx"))
            .unwrap_or(&base);
        for ext in EXTS {
            let cand = format!("{stripped}.{ext}");
            if indexed_set.contains(&cand) {
                return Some(cand);
            }
        }
        for ext in EXTS {
            let cand = format!("{stripped}/index.{ext}");
            if indexed_set.contains(&cand) {
                return Some(cand);
            }
        }
    }
    None
}

fn extract_go_imports(
    sf: &SourceFile,
    go_pkg_files: &HashMap<String, Vec<String>>,
    edge_set: &mut BTreeSet<(String, String, String, String)>,
) {
    let pat = patterns();
    let mut in_import_block = false;

    for line_text in sf.content.lines() {
        let trimmed = line_text.trim();
        if is_comment_line(trimmed, CodeLanguage::Go) {
            continue;
        }
        // Strip trailing inline `//` comment outside string literals coarsely for block parsing.
        let code_part = match line_text.find("//") {
            Some(pos) => &line_text[..pos],
            None => line_text,
        };

        if in_import_block {
            if let Some(cap) = pat.go_quoted.captures(code_part) {
                resolve_go_import(&sf.path, &cap[1], go_pkg_files, edge_set);
            }
            if code_part.contains(')') {
                in_import_block = false;
            }
            continue;
        }

        if pat.go_import_block_start.is_match(code_part) {
            if !code_part.contains(')') {
                in_import_block = true;
            } else if let Some(cap) = pat.go_quoted.captures(code_part) {
                resolve_go_import(&sf.path, &cap[1], go_pkg_files, edge_set);
            }
            continue;
        }

        if let Some(cap) = pat.go_import_single.captures(code_part) {
            resolve_go_import(&sf.path, &cap[1], go_pkg_files, edge_set);
        }
    }
}

fn resolve_go_import(
    from_file: &str,
    import_path: &str,
    go_pkg_files: &HashMap<String, Vec<String>>,
    edge_set: &mut BTreeSet<(String, String, String, String)>,
) {
    let clean = import_path.trim().trim_matches('/');
    if clean.is_empty() {
        return;
    }

    let mut best_len = 0usize;
    let mut matched_dirs: Vec<&String> = Vec::new();

    for pkg_dir in go_pkg_files.keys() {
        let is_match = clean == pkg_dir.as_str()
            || clean
                .strip_suffix(pkg_dir.as_str())
                .is_some_and(|prefix| prefix.ends_with('/'));
        if !is_match {
            continue;
        }
        match pkg_dir.len().cmp(&best_len) {
            Ordering::Greater => {
                best_len = pkg_dir.len();
                matched_dirs.clear();
                matched_dirs.push(pkg_dir);
            }
            Ordering::Equal => matched_dirs.push(pkg_dir),
            Ordering::Less => {}
        }
    }

    for pkg_dir in matched_dirs {
        if let Some(files) = go_pkg_files.get(pkg_dir) {
            for target in files {
                record_import_edge(from_file, target, clean, edge_set);
            }
        }
    }
}

fn extract_identifiers(content: &str, language: CodeLanguage) -> HashSet<String> {
    let mut idents = HashSet::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if is_comment_line(trimmed, language) {
            continue;
        }
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                if i - start >= MIN_DISTINCTIVE_SYMBOL_LEN {
                    idents.insert(line[start..i].to_string());
                }
            } else {
                i += 1;
            }
        }
    }
    idents
}

fn parent_dir(rel_path: &str) -> String {
    match rel_path.rsplit_once('/') {
        Some((dir, _)) => dir.to_string(),
        None => String::new(),
    }
}

fn join_rel(base: &str, child: &str) -> String {
    let clean_child = child.trim_start_matches('/');
    if base.is_empty() {
        clean_child.to_string()
    } else if clean_child.is_empty() {
        base.to_string()
    } else {
        format!("{base}/{clean_child}")
    }
}

fn resolve_relative_posix(base_dir: &str, rel_spec: &str) -> Option<String> {
    let mut parts: Vec<&str> = if base_dir.is_empty() {
        Vec::new()
    } else {
        base_dir.split('/').filter(|s| !s.is_empty()).collect()
    };

    for seg in rel_spec.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            other => parts.push(other),
        }
    }

    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

fn resolve_target(index: &CodeImpactIndex, trimmed: &str) -> (Vec<String>, Vec<String>) {
    let norm = normalize_rel_path(trimmed);
    let lower = norm.to_ascii_lowercase();
    let suffix_slash = format!("/{lower}");

    let mut exact_files: BTreeSet<String> = BTreeSet::new();
    let mut suffix_files: BTreeSet<String> = BTreeSet::new();
    let mut substr_files: BTreeSet<String> = BTreeSet::new();

    for file in &index.files_indexed {
        let f_lower = file.to_ascii_lowercase();
        if f_lower == lower {
            exact_files.insert(file.clone());
        } else if f_lower.ends_with(&suffix_slash) {
            suffix_files.insert(file.clone());
        } else if f_lower.contains(&lower) {
            substr_files.insert(file.clone());
        }
    }

    let mut resolved_files: BTreeSet<String> = if !exact_files.is_empty() {
        exact_files
    } else if !suffix_files.is_empty() {
        suffix_files
    } else {
        substr_files
    };

    let mut exact_syms: Vec<&CodeSymbol> = Vec::new();
    let mut substr_syms: Vec<&CodeSymbol> = Vec::new();
    for sym in &index.symbols {
        let s_lower = sym.name.to_ascii_lowercase();
        if s_lower == lower {
            exact_syms.push(sym);
        } else if lower.len() >= 3 && s_lower.contains(&lower) {
            substr_syms.push(sym);
        }
    }

    let matched_syms = if !exact_syms.is_empty() {
        exact_syms
    } else if resolved_files.is_empty() {
        substr_syms
    } else {
        Vec::new()
    };

    let mut resolved_symbols: BTreeSet<String> = BTreeSet::new();
    for sym in matched_syms {
        resolved_symbols.insert(sym.name.clone());
        resolved_files.insert(sym.file_path.clone());
    }

    (
        resolved_files.into_iter().collect(),
        resolved_symbols.into_iter().collect(),
    )
}

fn empty_blast_radius(target: &str, max_hops: usize) -> BlastRadiusReport {
    let trimmed = target.trim();
    BlastRadiusReport {
        target: target.to_string(),
        resolved_files: Vec::new(),
        resolved_symbols: Vec::new(),
        direct_callers: Vec::new(),
        transitive_impacted_files: Vec::new(),
        impacted_tests: Vec::new(),
        impacted_routes: Vec::new(),
        impacted_mcp_tools: Vec::new(),
        max_hops,
        risk_level: "low".to_string(),
        summary_en: format!(
            "Target '{trimmed}' matched no indexed files or symbols (risk: low)."
        ),
        summary_th: format!(
            "ไม่พบไฟล์หรือสัญลักษณ์ที่ตรงกับ '{trimmed}' ในดัชนี (ระดับความเสี่ยง: ต่ำ)"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use tempfile::tempdir;

    fn write_fixture(root: &Path, rel: &str, content: &str) {
        let full = root.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create fixture parent dir");
        }
        fs::write(full, content).expect("write fixture file");
    }

    #[test]
    fn test_code_impact_rust_crate_imports_routes_mcp_tools_and_blast_radius() {
        let dir = tempdir().expect("tempdir");

        write_fixture(
            dir.path(),
            "src/brain/tokens.rs",
            r#"
pub struct GuestToken {
    pub value: String,
}

pub enum TokenScope {
    ReadOnly,
    Full,
}

pub trait TokenSigner {
    fn sign_payload(&self, raw: &str) -> String;
}

pub fn create_guest_token(scope: TokenScope) -> GuestToken {
    GuestToken { value: format!("{:?}", scope) }
}
"#,
        );

        write_fixture(
            dir.path(),
            "src/server/auth.rs",
            r#"
use crate::brain::tokens::{create_guest_token, TokenScope};

pub fn authenticate_request() -> String {
    let tok = create_guest_token(TokenScope::ReadOnly);
    tok.value
}

pub fn build_router() {
    let _r = router.route("/api/v1/tokens", post(authenticate_request));
}
"#,
        );

        write_fixture(
            dir.path(),
            "src/mcp_brain.rs",
            r#"
use crate::server::auth::authenticate_request;

pub fn handle_mcp_call() -> String {
    let tool = "panyaforge_brain_recall";
    let aux = "brain_status";
    format!("{}:{}:{}", tool, aux, authenticate_request())
}
"#,
        );

        write_fixture(
            dir.path(),
            "tests/deploy_server_tests.rs",
            r#"
use panyaforge::brain::tokens::create_guest_token;

#[test]
fn test_guest_token_creation() {
    let _tok = create_guest_token();
}
"#,
        );

        let index = build_code_impact_from_dir(dir.path(), None).expect("build rust impact index");
        assert_eq!(index.version, CODE_IMPACT_VERSION);
        assert_eq!(index.files_indexed.len(), 4);

        assert!(index
            .symbols
            .iter()
            .any(|s| s.name == "create_guest_token" && s.kind == "fn" && s.exported));
        assert!(index
            .symbols
            .iter()
            .any(|s| s.name == "GuestToken" && s.kind == "struct"));
        assert!(index
            .symbols
            .iter()
            .any(|s| s.name == "TokenScope" && s.kind == "enum"));
        assert!(index
            .symbols
            .iter()
            .any(|s| s.name == "TokenSigner" && s.kind == "trait"));

        assert!(index
            .routes
            .iter()
            .any(|(r, f)| r == "/api/v1/tokens" && f == "src/server/auth.rs"));
        assert!(index
            .mcp_tools
            .iter()
            .any(|(t, f)| t == "panyaforge_brain_recall" && f == "src/mcp_brain.rs"));
        assert!(index
            .mcp_tools
            .iter()
            .any(|(t, f)| t == "brain_status" && f == "src/mcp_brain.rs"));

        assert!(index.edges.iter().any(|e| {
            e.from_file == "src/server/auth.rs"
                && e.to_file == "src/brain/tokens.rs"
                && e.relation == "imports"
        }));
        assert!(index.edges.iter().any(|e| {
            e.from_file == "tests/deploy_server_tests.rs"
                && e.to_file == "src/brain/tokens.rs"
                && e.relation == "tests"
                && e.symbol_or_ref == "create_guest_token"
        }));

        let report = compute_blast_radius(&index, "tokens.rs", 3);
        assert_eq!(report.resolved_files, vec!["src/brain/tokens.rs"]);
        assert!(report
            .direct_callers
            .contains(&"src/server/auth.rs".to_string()));
        assert!(report
            .direct_callers
            .contains(&"tests/deploy_server_tests.rs".to_string()));
        assert!(report
            .transitive_impacted_files
            .contains(&"src/mcp_brain.rs".to_string()));
        assert_eq!(
            report.impacted_tests,
            vec!["tests/deploy_server_tests.rs".to_string()]
        );
        assert_eq!(report.impacted_routes, vec!["/api/v1/tokens".to_string()]);
        assert!(report
            .impacted_mcp_tools
            .contains(&"panyaforge_brain_recall".to_string()));
        assert_eq!(report.risk_level, "high");
        assert!(!report.summary_en.is_empty());
        assert!(!report.summary_th.is_empty());

        // Symbol-targeted blast radius resolves to the defining file as well.
        let sym_report = compute_blast_radius(&index, "create_guest_token", 2);
        assert_eq!(sym_report.resolved_files, vec!["src/brain/tokens.rs"]);
        assert_eq!(
            sym_report.resolved_symbols,
            vec!["create_guest_token".to_string()]
        );
    }

    #[test]
    fn test_code_impact_python_and_typescript_imports_and_tests() {
        let dir = tempdir().expect("tempdir");

        write_fixture(
            dir.path(),
            "pkg/auth.py",
            r#"
class SessionStore:
    pass

async def verify_session_token(raw_token: str) -> bool:
    return bool(raw_token)
"#,
        );
        write_fixture(
            dir.path(),
            "pkg/api.py",
            r#"
from pkg.auth import verify_session_token

@app.route("/api/py/session")
def session_endpoint():
    return verify_session_token("abc")
"#,
        );
        write_fixture(
            dir.path(),
            "tests/test_auth.py",
            r#"
from pkg.auth import verify_session_token

def test_verify():
    assert verify_session_token("abc")
"#,
        );

        write_fixture(
            dir.path(),
            "web/utils.ts",
            r#"
export interface AuthPayload {
    token: string;
}

export const DEFAULT_AUTH_SCHEME = "Bearer";

export function format_bearer_header(tok: string): string {
    return `${DEFAULT_AUTH_SCHEME} ${tok}`;
}
"#,
        );
        write_fixture(
            dir.path(),
            "web/app.ts",
            r#"
import { format_bearer_header } from './utils';

app.get("/api/web/profile", () => format_bearer_header("xyz"));
"#,
        );
        write_fixture(
            dir.path(),
            "web/app.spec.ts",
            r#"
import { format_bearer_header } from './utils';

format_bearer_header("test");
"#,
        );

        // Skipped default dir + custom excluded dir.
        write_fixture(dir.path(), "node_modules/pkg/index.js", "export function nope() {}");
        write_fixture(dir.path(), "vendor_skip/ignored.py", "def skipped_fn(): pass");

        let excludes = vec!["vendor_skip".to_string()];
        let index =
            build_code_impact_from_dir(dir.path(), Some(&excludes)).expect("build py/ts index");

        assert!(!index.files_indexed.iter().any(|f| f.contains("node_modules")));
        assert!(!index.files_indexed.iter().any(|f| f.contains("vendor_skip")));

        assert!(index
            .symbols
            .iter()
            .any(|s| s.name == "verify_session_token" && s.language == CodeLanguage::Python));
        assert!(index
            .symbols
            .iter()
            .any(|s| s.name == "SessionStore" && s.kind == "class"));
        assert!(index
            .symbols
            .iter()
            .any(|s| s.name == "AuthPayload" && s.kind == "interface"));
        assert!(index
            .symbols
            .iter()
            .any(|s| s.name == "DEFAULT_AUTH_SCHEME" && s.kind == "const"));

        let py_report = compute_blast_radius(&index, "pkg/auth.py", 2);
        assert!(py_report
            .transitive_impacted_files
            .contains(&"pkg/api.py".to_string()));
        assert_eq!(py_report.impacted_tests, vec!["tests/test_auth.py".to_string()]);
        assert_eq!(
            py_report.impacted_routes,
            vec!["/api/py/session".to_string()]
        );
        assert_eq!(py_report.risk_level, "medium");

        let ts_report = compute_blast_radius(&index, "web/utils.ts", 2);
        assert!(ts_report
            .transitive_impacted_files
            .contains(&"web/app.ts".to_string()));
        assert_eq!(ts_report.impacted_tests, vec!["web/app.spec.ts".to_string()]);
        assert_eq!(
            ts_report.impacted_routes,
            vec!["/api/web/profile".to_string()]
        );
    }

    #[test]
    fn test_code_impact_go_symbols_and_packages() {
        let dir = tempdir().expect("tempdir");

        write_fixture(
            dir.path(),
            "internal/auth/token.go",
            r#"
package auth

type TokenManager struct {
    Secret string
}

type TokenVerifier interface {
    Verify(raw string) bool
}

func ValidateSessionToken(raw string) bool {
    return len(raw) > 0
}
"#,
        );

        write_fixture(
            dir.path(),
            "cmd/server/main.go",
            r#"
package main

import (
    "fmt"
    "example.com/panyaforge/internal/auth"
)

func main() {
    http.HandleFunc("/api/go/health", func() {
        fmt.Println(auth.ValidateSessionToken("ok"))
    })
}
"#,
        );

        write_fixture(
            dir.path(),
            "internal/auth/token_test.go",
            r#"
package auth

func TestValidateSessionToken() {
    _ = ValidateSessionToken("unit")
}
"#,
        );

        let index = build_code_impact_from_dir(dir.path(), None).expect("build go impact index");
        assert!(index.symbols.iter().any(|s| {
            s.name == "TokenManager"
                && s.kind == "struct"
                && s.language == CodeLanguage::Go
                && s.exported
        }));
        assert!(index.symbols.iter().any(|s| {
            s.name == "TokenVerifier" && s.kind == "interface" && s.exported
        }));
        assert!(index.symbols.iter().any(|s| {
            s.name == "ValidateSessionToken" && s.kind == "fn" && s.exported
        }));
        assert!(index.edges.iter().any(|e| {
            e.from_file == "cmd/server/main.go"
                && e.to_file == "internal/auth/token.go"
                && e.relation == "imports"
        }));

        let report = compute_blast_radius(&index, "ValidateSessionToken", 3);
        assert_eq!(report.resolved_files, vec!["internal/auth/token.go"]);
        assert!(report
            .transitive_impacted_files
            .contains(&"cmd/server/main.go".to_string()));
        assert_eq!(
            report.impacted_tests,
            vec!["internal/auth/token_test.go".to_string()]
        );
        assert_eq!(report.impacted_routes, vec!["/api/go/health".to_string()]);
    }

    #[test]
    fn test_code_impact_from_brain_docs_and_persistence_roundtrip() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().expect("ensure dirs");

        // Absent file returns Ok(None).
        assert!(load_code_impact(&paths).expect("load absent").is_none());

        let make_doc = |id: &str, kind: BrainDocKind, path: &str, content: &str| BrainDocument {
            id: id.to_string(),
            title: path.to_string(),
            content: content.to_string(),
            kind,
            namespace: "default".to_string(),
            source: path.to_string(),
            source_path: Some(path.to_string()),
            tags: Vec::new(),
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-12-26T00:00:00Z".to_string(),
            updated_at: "2026-12-26T00:00:00Z".to_string(),
            content_hash: String::new(),
            metadata: BTreeMap::new(),
        };

        let docs = vec![
            make_doc(
                "d1",
                BrainDocKind::CodeFile,
                "src/core/engine.rs",
                "pub fn execute_pipeline_step() -> usize { 42 }\n",
            ),
            make_doc(
                "d2",
                BrainDocKind::CodeFile,
                "src/api/routes.rs",
                "use crate::core::engine::execute_pipeline_step;\nfn mount() { r.route(\"/api/run\", get(execute_pipeline_step)); }\n",
            ),
            make_doc(
                "d3",
                BrainDocKind::Markdown,
                "docs/README.md",
                "# Documentation should be ignored\n",
            ),
        ];

        let index = build_code_impact_from_brain_docs(&docs);
        assert_eq!(index.files_indexed.len(), 2);
        assert!(index.root_dir.is_none());
        assert!(index
            .edges
            .iter()
            .any(|e| e.from_file == "src/api/routes.rs" && e.to_file == "src/core/engine.rs"));

        save_code_impact(&paths, &index).expect("save code impact");
        let persisted_path = code_impact_path(&paths);
        assert!(persisted_path.ends_with("code_impact.json"));
        assert!(persisted_path.is_file());

        let loaded = load_code_impact(&paths)
            .expect("load code impact")
            .expect("index should exist");
        assert_eq!(loaded.version, index.version);
        assert_eq!(loaded.files_indexed, index.files_indexed);
        assert_eq!(loaded.symbols.len(), index.symbols.len());
        assert_eq!(loaded.edges.len(), index.edges.len());
        assert_eq!(loaded.routes, index.routes);
    }

    #[test]
    fn test_find_orphan_symbols_identifies_unreferenced_definitions() {
        let dir = tempdir().expect("tempdir");

        write_fixture(
            dir.path(),
            "src/core.rs",
            r#"
pub fn main() {}
pub fn new() {}
pub fn default() {}
pub fn test_internal_fixture() {}
pub fn active_workflow_runner() -> bool { true }
pub fn abandoned_legacy_pipeline() -> bool { false }
pub fn unused_secondary_helper() -> bool { false }
"#,
        );
        write_fixture(
            dir.path(),
            "src/caller.rs",
            r#"
use crate::core::active_workflow_runner;

pub fn invoke_pipeline() -> bool {
    active_workflow_runner()
}
"#,
        );

        let index = build_code_impact_from_dir(dir.path(), None).expect("build orphan index");
        let orphans = find_orphan_symbols(&index, 50);
        let names: Vec<&str> = orphans.iter().map(|s| s.name.as_str()).collect();

        assert!(names.contains(&"abandoned_legacy_pipeline"));
        assert!(names.contains(&"unused_secondary_helper"));
        assert!(!names.contains(&"active_workflow_runner"));
        assert!(!names.contains(&"main"));
        assert!(!names.contains(&"new"));
        assert!(!names.contains(&"default"));
        assert!(!names.contains(&"test_internal_fixture"));

        // Limit clamping: limit 0 clamps to 1.
        let clamped = find_orphan_symbols(&index, 0);
        assert_eq!(clamped.len(), 1);
    }

    #[test]
    fn test_compute_blast_radius_unknown_target_and_empty_index_safe() {
        let empty = CodeImpactIndex::default();
        let report_empty = compute_blast_radius(&empty, "src/missing.rs", 0);
        assert_eq!(report_empty.max_hops, 1);
        assert!(report_empty.resolved_files.is_empty());
        assert!(report_empty.transitive_impacted_files.is_empty());
        assert_eq!(report_empty.risk_level, "low");
        assert!(!report_empty.summary_en.is_empty());
        assert!(!report_empty.summary_th.is_empty());

        let populated = CodeImpactIndex {
            version: CODE_IMPACT_VERSION,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            root_dir: None,
            files_indexed: vec!["src/lib.rs".to_string()],
            symbols: Vec::new(),
            edges: Vec::new(),
            routes: Vec::new(),
            mcp_tools: Vec::new(),
        };
        let report_unknown = compute_blast_radius(&populated, "does_not_exist_xyz", 99);
        assert_eq!(report_unknown.max_hops, 6);
        assert!(report_unknown.resolved_files.is_empty());
        assert!(report_unknown.resolved_symbols.is_empty());
        assert!(report_unknown.direct_callers.is_empty());
        assert_eq!(report_unknown.risk_level, "low");
        assert!(!report_unknown.summary_en.is_empty());
        assert!(!report_unknown.summary_th.is_empty());
    }
}
