//! Phase 70: Pure Rust Multi-Language Symbol & Call-Graph Indexer.
//!
//! Zero-external-AST, zero-JS, zero-Python static symbol and cross-file call-graph
//! indexer supporting:
//! - Rust (`.rs`)
//! - Go (`.go`)
//! - TypeScript / JavaScript (`.ts`, `.tsx`, `.js`, `.jsx`, `.mjs`)
//! - Python (`.py` read-only corpus text indexing)
//! - SQL (`.sql` tables, views, functions, procedures)
//! - Markdown specs (`.md` headings, anchors, cross-document & symbol references)
//!
//! Extracts typed `SymbolDef` definitions and `SymbolRef` edges (`Calls`, `Imports`,
//! `Implements`, `References`) and provides deterministic, cycle-guarded, fail-closed
//! scoped blast-radius analysis (`symbol_blast_radius`) with recommended test targets
//! and bilingual EN+TH diagnostics.

use crate::brain::tokens::narrow_scopes;
use crate::graphrag::entity_canonicalizer::scope_allows;
use crate::redact::redact_secrets;
use anyhow::{anyhow, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::sync::OnceLock;

const DEFAULT_SCOPE: &str = "default";
const MAX_BLAST_RADIUS_DEPTH: usize = 16;
const MAX_FILE_BYTES: usize = 2 * 1024 * 1024;

fn default_scope() -> String {
    DEFAULT_SCOPE.to_string()
}

/// Supported source and specification languages for symbol indexing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceLanguage {
    Rust,
    Go,
    TypeScript,
    JavaScript,
    Python,
    Sql,
    Markdown,
}

impl SourceLanguage {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Go => "go",
            Self::TypeScript => "typescript",
            Self::JavaScript => "javascript",
            Self::Python => "python",
            Self::Sql => "sql",
            Self::Markdown => "markdown",
        }
    }
}

/// Input source file for in-memory pure-Rust indexing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceFileInput {
    pub file_path: String,
    pub content: String,
    #[serde(default = "default_scope")]
    pub scope: String,
}

/// Kind of symbol extracted from a source or specification file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolKind {
    Function,
    Struct,
    Trait,
    Class,
    Interface,
    Table,
    Endpoint,
    Section,
}

/// Kind of directed reference edge between symbols/files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefKind {
    Calls,
    Imports,
    Implements,
    References,
}

/// A symbol definition extracted from a source or spec file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolDef {
    pub id: String,
    pub name: String,
    pub kind: SymbolKind,
    pub file_path: String,
    pub line: usize,
    pub scope: String,
}

/// A directed symbol reference (call, import, trait/interface implementation, or reference).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolRef {
    pub from_symbol_id: String,
    pub to_symbol_name: String,
    pub file_path: String,
    pub line: usize,
    pub ref_kind: RefKind,
}

/// Indexed multi-language symbol and call-graph snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct SymbolGraph {
    pub files_indexed: Vec<String>,
    pub symbols: Vec<SymbolDef>,
    pub references: Vec<SymbolRef>,
    pub file_scopes: BTreeMap<String, String>,
    pub language_counts: BTreeMap<String, usize>,
    pub secrets_redacted_count: usize,
}

/// A caller or dependent symbol discovered during reverse blast-radius traversal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolCaller {
    pub symbol_id: String,
    pub symbol_name: String,
    pub file_path: String,
    pub line: usize,
    pub scope: String,
    pub depth: usize,
    pub ref_kind: RefKind,
}

/// Deterministic blast-radius report for a target symbol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolBlastRadius {
    pub target_symbol: String,
    pub matched_definitions: Vec<SymbolDef>,
    pub direct_callers: Vec<SymbolCaller>,
    pub transitive_callers: Vec<SymbolCaller>,
    pub affected_files: Vec<String>,
    pub recommended_tests: Vec<String>,
    pub max_depth: usize,
    pub cycles_detected: usize,
    pub summary_en: String,
    pub summary_th: String,
}

struct Patterns {
    // Rust
    rs_fn: Regex,
    rs_struct_enum: Regex,
    rs_trait: Regex,
    rs_impl_trait: Regex,
    rs_impl_type: Regex,
    rs_use_braced: Regex,
    rs_use_simple: Regex,
    rs_endpoint: Regex,
    rs_attr_endpoint: Regex,
    // Go
    go_func: Regex,
    go_struct: Regex,
    go_interface: Regex,
    go_import_single: Regex,
    go_import_block_start: Regex,
    go_quoted: Regex,
    go_endpoint: Regex,
    // TS / JS
    ts_fn: Regex,
    ts_arrow_fn: Regex,
    ts_class: Regex,
    ts_interface: Regex,
    ts_type_alias: Regex,
    ts_method: Regex,
    ts_import_braced: Regex,
    ts_import_default: Regex,
    ts_require: Regex,
    ts_endpoint: Regex,
    // Python
    py_def: Regex,
    py_class: Regex,
    py_from_import: Regex,
    py_import: Regex,
    py_endpoint: Regex,
    // SQL
    sql_table: Regex,
    sql_view: Regex,
    sql_func: Regex,
    sql_table_ref: Regex,
    // Markdown
    md_heading: Regex,
    md_link: Regex,
    md_inline_code: Regex,
    // Generic call / identifier extractor
    call_ident: Regex,
    type_ref_ident: Regex,
}

fn compile_patterns() -> std::result::Result<Patterns, String> {
    let re = |pat: &str| Regex::new(pat).map_err(|e| format!("regex `{pat}` failed: {e}"));
    Ok(Patterns {
        rs_fn: re(
            r#"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?(?:(?:default|const|async|unsafe)\s+)*(?:extern\s+"[^"]+"\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)"#,
        )?,
        rs_struct_enum: re(
            r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?(?:struct|enum)\s+([A-Za-z_][A-Za-z0-9_]*)",
        )?,
        rs_trait: re(
            r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?(?:unsafe\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)",
        )?,
        rs_impl_trait: re(
            r"^\s*(?:unsafe\s+)?impl(?:<[^>]*>)?\s+(?:[A-Za-z_][A-Za-z0-9_]*::)*([A-Za-z_][A-Za-z0-9_]*)(?:<[^>]*>)?\s+for\s+(?:[A-Za-z_][A-Za-z0-9_]*::)*([A-Za-z_][A-Za-z0-9_]*)",
        )?,
        rs_impl_type: re(
            r"^\s*(?:unsafe\s+)?impl(?:<[^>]*>)?\s+([A-Za-z_][A-Za-z0-9_]*)",
        )?,
        rs_use_braced: re(
            r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?use\s+([A-Za-z_][A-Za-z0-9_:]*)::\{([^}\n]+)\}",
        )?,
        rs_use_simple: re(
            r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?use\s+([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+)",
        )?,
        rs_endpoint: re(
            r#"(?i)\.(?:route|nest|get|post|put|delete|patch)\s*\(\s*["'](/[A-Za-z0-9_./:{}\[\]*-]*)["']"#,
        )?,
        rs_attr_endpoint: re(
            r#"^\s*#\[(?:get|post|put|delete|patch)\s*\(\s*"(/[A-Za-z0-9_./:{}\[\]*-]*)"\s*\)\]"#,
        )?,
        go_func: re(
            r"^\s*func\s+(?:\([^)]*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[|\()",
        )?,
        go_struct: re(
            r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]*\])?\s+struct\b",
        )?,
        go_interface: re(
            r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]*\])?\s+interface\b",
        )?,
        go_import_single: re(
            r#"^\s*import\s+(?:(?:[A-Za-z_][A-Za-z0-9_]*|\.|_)\s+)?"([^"\n]+)""#,
        )?,
        go_import_block_start: re(r"^\s*import\s*\(")?,
        go_quoted: re(r#""([^"\n]+)""#)?,
        go_endpoint: re(
            r#"(?:HandleFunc|Handle|\.(?:GET|POST|PUT|DELETE|PATCH|Get|Post|Put|Delete|Patch))\s*\(\s*"(/[A-Za-z0-9_./:{}\[\]*-]*)""#,
        )?,
        ts_fn: re(
            r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<|\()",
        )?,
        ts_arrow_fn: re(
            r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)(?:\s*:[^=]+)?\s*=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*(?::\s*[^=]+)?=>",
        )?,
        ts_class: re(
            r"^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)(?:\s+extends\s+([A-Za-z_$][A-Za-z0-9_$]*))?(?:\s+implements\s+([A-Za-z0-9_$,\s<>]+))?",
        )?,
        ts_interface: re(
            r"^\s*(?:export\s+)?interface\s+([A-Za-z_$][A-Za-z0-9_$]*)(?:\s+extends\s+([A-Za-z0-9_$,\s<>]+))?",
        )?,
        ts_type_alias: re(
            r"^\s*(?:export\s+)?type\s+([A-Za-z_$][A-Za-z0-9_$]*)(?:<[^>]*>)?\s*=",
        )?,
        ts_method: re(
            r"^\s+(?:public\s+|private\s+|protected\s+|static\s+|readonly\s+|override\s+)*(?:async\s+)?([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<[^>]*>)?\s*\([^)]*\)\s*(?::\s*[^{]+)?\{",
        )?,
        ts_import_braced: re(
            r#"^\s*import\s+(?:type\s+)?\{([^}\n]+)\}\s+from\s+["']([^"'\n]+)["']"#,
        )?,
        ts_import_default: re(
            r#"^\s*import\s+(?:type\s+)?([A-Za-z_$][A-Za-z0-9_$]*)\s+from\s+["']([^"'\n]+)["']"#,
        )?,
        ts_require: re(r#"\brequire\s*\(\s*["']([^"'\n]+)["']\s*\)"#)?,
        ts_endpoint: re(
            r#"(?i)\b(?:app|router|server|fastify)\.(?:get|post|put|delete|patch|all)\s*\(\s*["'](/[A-Za-z0-9_./:{}\[\]*-]*)["']"#,
        )?,
        py_def: re(r"^([ \t]*)(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")?,
        py_class: re(r"^([ \t]*)class\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^)]*)\))?\s*:")?,
        py_from_import: re(r"^\s*from\s+(\.{0,3}[A-Za-z0-9_.]*)\s+import\s+([^\n#]+)")?,
        py_import: re(r"^\s*import\s+([A-Za-z0-9_.,\s]+)")?,
        py_endpoint: re(
            r#"^\s*@[A-Za-z0-9_.]+\.(?:get|post|put|delete|patch|route)\s*\(\s*["'](/[A-Za-z0-9_./:{}\[\]*-]*)["']"#,
        )?,
        sql_table: re(
            r#"(?i)\bCREATE\s+(?:OR\s+REPLACE\s+)?(?:(?:TEMP|TEMPORARY|UNLOGGED)\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:(?:"?[A-Za-z_][A-Za-z0-9_]*"?)\.)?"?([A-Za-z_][A-Za-z0-9_]*)"?"#,
        )?,
        sql_view: re(
            r#"(?i)\bCREATE\s+(?:OR\s+REPLACE\s+)?(?:MATERIALIZED\s+)?VIEW\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:(?:"?[A-Za-z_][A-Za-z0-9_]*"?)\.)?"?([A-Za-z_][A-Za-z0-9_]*)"?"#,
        )?,
        sql_func: re(
            r#"(?i)\bCREATE\s+(?:OR\s+REPLACE\s+)?(?:FUNCTION|PROCEDURE)\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:(?:"?[A-Za-z_][A-Za-z0-9_]*"?)\.)?"?([A-Za-z_][A-Za-z0-9_]*)"?"#,
        )?,
        sql_table_ref: re(
            r#"(?i)\b(?:FROM|JOIN|REFERENCES|INTO|UPDATE)\s+(?:ONLY\s+)?(?:(?:"?[A-Za-z_][A-Za-z0-9_]*"?)\.)?"?([A-Za-z_][A-Za-z0-9_]*)"?"#,
        )?,
        md_heading: re(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")?,
        md_link: re(r"\[[^\]]+\]\(([^)\s]+)\)")?,
        md_inline_code: re(r"`([A-Za-z_][A-Za-z0-9_.:/-]{1,80})`")?,
        call_ident: re(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")?,
        type_ref_ident: re(r"\b([A-Z][A-Za-z0-9_]{2,})\b")?,
    })
}

fn try_patterns() -> Result<&'static Patterns> {
    static PATTERNS: OnceLock<std::result::Result<Patterns, String>> = OnceLock::new();
    match PATTERNS.get_or_init(compile_patterns) {
        Ok(p) => Ok(p),
        Err(msg) => Err(anyhow!("failed to compile symbol graph patterns: {msg}")),
    }
}

/// Detect the source language from a file path's extension.
pub fn detect_language(file_path: &str) -> Option<SourceLanguage> {
    let lower = file_path.trim().to_ascii_lowercase();
    let ext = lower.rsplit('.').next()?;
    if ext == lower {
        return None;
    }
    match ext {
        "rs" => Some(SourceLanguage::Rust),
        "go" => Some(SourceLanguage::Go),
        "ts" | "tsx" | "mts" | "cts" => Some(SourceLanguage::TypeScript),
        "js" | "jsx" | "mjs" | "cjs" => Some(SourceLanguage::JavaScript),
        "py" | "pyi" => Some(SourceLanguage::Python),
        "sql" => Some(SourceLanguage::Sql),
        "md" | "mdx" | "markdown" => Some(SourceLanguage::Markdown),
        _ => None,
    }
}

/// Normalize a relative file path cleanly (`\` -> `/`, strip leading `./`).
pub fn normalize_file_path(path: &str) -> String {
    let mut normalized = path.trim().replace('\\', "/");
    while let Some(rest) = normalized.strip_prefix("./") {
        normalized = rest.to_string();
    }
    while normalized.contains("//") {
        normalized = normalized.replace("//", "/");
    }
    normalized
}

/// Convert a Markdown heading into a deterministic GitHub-style anchor slug.
pub fn markdown_anchor_slug(heading: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in heading.trim().chars() {
        if ch.is_alphanumeric() {
            for low in ch.to_lowercase() {
                slug.push(low);
            }
            prev_dash = false;
        } else if (ch.is_whitespace() || ch == '-' || ch == '_') && !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
    }
    slug.trim_end_matches('-').to_string()
}

/// Returns `true` if `file_path` matches common multi-language test file conventions
/// (`tests/`, `test/`, `__tests__/`, `*_test.*`, `test_*`, `*.test.*`, `*.spec.*`, or filename containing `test`).
pub fn is_test_file(file_path: &str) -> bool {
    let lower = normalize_file_path(file_path).to_ascii_lowercase();
    if lower.starts_with("tests/")
        || lower.contains("/tests/")
        || lower.starts_with("test/")
        || lower.contains("/test/")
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
        || file_name.contains("test")
}

fn normalize_scope(scope: &str) -> String {
    let trimmed = scope.trim();
    if trimmed.is_empty() {
        DEFAULT_SCOPE.to_string()
    } else {
        trimmed.to_ascii_lowercase()
    }
}

fn file_container_id(file_path: &str) -> String {
    format!("file::{file_path}")
}

fn make_symbol_id(scope: &str, file_path: &str, kind: SymbolKind, name: &str, line: usize) -> String {
    let mut hasher = Sha256::new();
    hasher.update(scope.as_bytes());
    hasher.update(b"|");
    hasher.update(file_path.as_bytes());
    hasher.update(b"|");
    hasher.update(format!("{kind:?}").as_bytes());
    hasher.update(b"|");
    hasher.update(name.as_bytes());
    hasher.update(b"|");
    hasher.update(line.to_string().as_bytes());
    let digest = hex::encode(hasher.finalize());
    format!("sym_{}", &digest[..16])
}

fn is_keyword_or_builtin(name: &str) -> bool {
    matches!(
        name,
        "if" | "else"
            | "for"
            | "while"
            | "loop"
            | "match"
            | "switch"
            | "case"
            | "return"
            | "break"
            | "continue"
            | "fn"
            | "func"
            | "function"
            | "def"
            | "class"
            | "struct"
            | "enum"
            | "trait"
            | "impl"
            | "interface"
            | "type"
            | "pub"
            | "let"
            | "const"
            | "var"
            | "mut"
            | "ref"
            | "async"
            | "await"
            | "try"
            | "catch"
            | "finally"
            | "throw"
            | "new"
            | "super"
            | "self"
            | "this"
            | "true"
            | "false"
            | "null"
            | "nil"
            | "None"
            | "Some"
            | "Ok"
            | "Err"
            | "Result"
            | "Option"
            | "Vec"
            | "String"
            | "Box"
            | "Arc"
            | "Rc"
            | "HashMap"
            | "BTreeMap"
            | "HashSet"
            | "BTreeSet"
            | "len"
            | "cap"
            | "make"
            | "append"
            | "print"
            | "println"
            | "eprintln"
            | "format"
            | "panic"
            | "assert"
            | "assert_eq"
            | "assert_ne"
            | "clone"
            | "to_string"
            | "into"
            | "from"
            | "unwrap"
            | "expect"
            | "default"
            | "log"
            | "error"
            | "warn"
            | "info"
            | "debug"
            | "select"
            | "SELECT"
            | "COUNT"
            | "SUM"
            | "AVG"
            | "MIN"
            | "MAX"
            | "COALESCE"
            | "NOW"
            | "CAST"
            | "VARCHAR"
            | "INTEGER"
            | "BIGINT"
            | "TEXT"
            | "BOOLEAN"
            | "TIMESTAMP"
            | "NUMERIC"
            | "DECIMAL"
            | "PRIMARY"
            | "FOREIGN"
            | "NOT"
            | "NULL"
            | "CHECK"
            | "UNIQUE"
            | "VALUES"
    )
}

#[derive(Debug, Clone)]
struct CandidateRef {
    from_symbol_id: String,
    to_symbol_name: String,
    file_path: String,
    line: usize,
    ref_kind: RefKind,
    language: SourceLanguage,
}

fn strip_line_comment(line: &str, lang: SourceLanguage) -> &str {
    match lang {
        SourceLanguage::Rust
        | SourceLanguage::Go
        | SourceLanguage::TypeScript
        | SourceLanguage::JavaScript => line.split("//").next().unwrap_or(line),
        SourceLanguage::Python => line.split('#').next().unwrap_or(line),
        SourceLanguage::Sql => line.split("--").next().unwrap_or(line),
        SourceLanguage::Markdown => line,
    }
}

fn count_brace_delta(code_line: &str) -> isize {
    let mut delta: isize = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for ch in code_line.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && (in_single || in_double) {
            escaped = true;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            continue;
        }
        if !in_single && !in_double {
            if ch == '{' {
                delta += 1;
            } else if ch == '}' {
                delta -= 1;
            }
        }
    }
    delta
}

/// Pure-Rust multi-language symbol and call-graph indexer.
///
/// Indexes Rust, Go, TypeScript/JavaScript, Python (read-only text corpus), SQL,
/// and Markdown files deterministically, redacting secrets prior to extraction and
/// resolving cross-file references (`Calls`, `Imports`, `Implements`, `References`).
pub fn index_source_files(files: &[SourceFileInput]) -> Result<SymbolGraph> {
    let pat = try_patterns()?;

    // Sort inputs deterministically so output is bit-identical regardless of slice ordering.
    let mut prepared: Vec<(String, String, SourceLanguage, String)> = Vec::new();
    let mut secrets_redacted_count = 0usize;

    for input in files {
        let (red_path, c_path) = redact_secrets(&input.file_path);
        secrets_redacted_count += c_path;
        let norm_path = normalize_file_path(&red_path);
        if norm_path.is_empty() {
            continue;
        }
        let Some(lang) = detect_language(&norm_path) else {
            continue;
        };
        if input.content.len() > MAX_FILE_BYTES {
            continue;
        }
        let (red_content, c_content) = redact_secrets(&input.content);
        secrets_redacted_count += c_content;
        let scope = normalize_scope(&input.scope);
        prepared.push((norm_path, scope, lang, red_content));
    }

    prepared.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    // Deduplicate identical file paths deterministically (last wins if duplicate path).
    let mut deduped: BTreeMap<String, (String, SourceLanguage, String)> = BTreeMap::new();
    for (path, scope, lang, content) in prepared {
        deduped.insert(path, (scope, lang, content));
    }

    let mut files_indexed: Vec<String> = Vec::with_capacity(deduped.len());
    let mut file_scopes: BTreeMap<String, String> = BTreeMap::new();
    let mut language_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut symbols: Vec<SymbolDef> = Vec::new();
    let mut candidates: Vec<CandidateRef> = Vec::new();

    // Pass 1: Extract definitions and candidate references per file.
    for (file_path, (scope, lang, content)) in &deduped {
        files_indexed.push(file_path.clone());
        file_scopes.insert(file_path.clone(), scope.clone());
        *language_counts
            .entry(lang.as_str().to_string())
            .or_insert(0) += 1;

        match lang {
            SourceLanguage::Rust => {
                extract_rust(pat, file_path, scope, content, &mut symbols, &mut candidates);
            }
            SourceLanguage::Go => {
                extract_go(pat, file_path, scope, content, &mut symbols, &mut candidates);
            }
            SourceLanguage::TypeScript | SourceLanguage::JavaScript => {
                extract_ts_js(
                    pat,
                    file_path,
                    scope,
                    *lang,
                    content,
                    &mut symbols,
                    &mut candidates,
                );
            }
            SourceLanguage::Python => {
                extract_python(pat, file_path, scope, content, &mut symbols, &mut candidates);
            }
            SourceLanguage::Sql => {
                extract_sql(pat, file_path, scope, content, &mut symbols, &mut candidates);
            }
            SourceLanguage::Markdown => {
                extract_markdown(pat, file_path, scope, content, &mut symbols, &mut candidates);
            }
        }
    }

    symbols.sort_by(|a, b| {
        a.file_path
            .cmp(&b.file_path)
            .then_with(|| a.line.cmp(&b.line))
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.kind.cmp(&b.kind))
            .then_with(|| a.id.cmp(&b.id))
    });

    // Pass 2: Resolve candidate references against known symbols and cross-file modules.
    let mut defs_by_name: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut defs_by_lower: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut defs_by_slug: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut file_stem_to_paths: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for (idx, sym) in symbols.iter().enumerate() {
        defs_by_name.entry(sym.name.clone()).or_default().push(idx);
        defs_by_lower
            .entry(sym.name.to_ascii_lowercase())
            .or_default()
            .push(idx);
        if sym.kind == SymbolKind::Section {
            let slug = markdown_anchor_slug(&sym.name);
            if !slug.is_empty() {
                defs_by_slug.entry(slug).or_default().push(idx);
            }
        }
    }
    for path in &files_indexed {
        if let Some(stem) = file_stem_of(path) {
            file_stem_to_paths
                .entry(stem.to_ascii_lowercase())
                .or_default()
                .push(path.clone());
        }
    }

    let mut resolved_set: BTreeSet<(String, usize, String, String, RefKind)> = BTreeSet::new();
    for cand in candidates {
        let target_raw = cand.to_symbol_name.trim();
        if target_raw.is_empty() || is_keyword_or_builtin(target_raw) {
            continue;
        }

        // Resolve candidate target name to canonical symbol name(s).
        let mut matched_indices: Vec<usize> = Vec::new();
        let mut resolved_target_name = target_raw.to_string();

        if let Some(indices) = defs_by_name.get(target_raw) {
            matched_indices.extend(indices.iter().copied());
        } else if cand.language == SourceLanguage::Markdown {
            let slug = markdown_anchor_slug(target_raw);
            if let Some(indices) = defs_by_slug.get(&slug) {
                matched_indices.extend(indices.iter().copied());
                if let Some(&first_idx) = indices.first() {
                    resolved_target_name = symbols[first_idx].name.clone();
                }
            }
        } else if cand.language == SourceLanguage::Sql {
            if let Some(indices) = defs_by_lower.get(&target_raw.to_ascii_lowercase()) {
                matched_indices.extend(indices.iter().copied());
                if let Some(&first_idx) = indices.first() {
                    resolved_target_name = symbols[first_idx].name.clone();
                }
            }
        }

        if !matched_indices.is_empty() {
            // Skip exact self-definition line or direct self-edge from a symbol to itself.
            let has_valid_target = matched_indices.iter().any(|&idx| {
                let def = &symbols[idx];
                def.id != cand.from_symbol_id
                    && !(def.file_path == cand.file_path && def.line == cand.line)
            });
            if has_valid_target {
                resolved_set.insert((
                    cand.file_path,
                    cand.line,
                    cand.from_symbol_id,
                    resolved_target_name,
                    cand.ref_kind,
                ));
            }
        } else if cand.ref_kind == RefKind::Imports {
            // Keep cross-file module imports that match another indexed file's stem.
            let stem_key = target_raw
                .rsplit('/')
                .next()
                .unwrap_or(target_raw)
                .rsplit("::")
                .next()
                .unwrap_or(target_raw)
                .trim_end_matches(".rs")
                .trim_end_matches(".ts")
                .trim_end_matches(".tsx")
                .trim_end_matches(".js")
                .trim_end_matches(".py")
                .trim_end_matches(".go")
                .to_ascii_lowercase();
            if let Some(paths) = file_stem_to_paths.get(&stem_key) {
                if paths.iter().any(|p| p != &cand.file_path) {
                    resolved_set.insert((
                        cand.file_path,
                        cand.line,
                        cand.from_symbol_id,
                        target_raw.to_string(),
                        cand.ref_kind,
                    ));
                }
            }
        }
    }

    let references: Vec<SymbolRef> = resolved_set
        .into_iter()
        .map(
            |(file_path, line, from_symbol_id, to_symbol_name, ref_kind)| SymbolRef {
                from_symbol_id,
                to_symbol_name,
                file_path,
                line,
                ref_kind,
            },
        )
        .collect();

    Ok(SymbolGraph {
        files_indexed,
        symbols,
        references,
        file_scopes,
        language_counts,
        secrets_redacted_count,
    })
}

fn file_stem_of(path: &str) -> Option<&str> {
    let fname = path.rsplit('/').next()?;
    let stem = fname.rsplit_once('.').map(|(s, _)| s).unwrap_or(fname);
    if stem.is_empty() {
        None
    } else {
        Some(stem)
    }
}

fn current_enclosing_id(stack: &[(isize, String)], file_path: &str) -> String {
    stack
        .last()
        .map(|(_, id)| id.clone())
        .unwrap_or_else(|| file_container_id(file_path))
}

struct LineRefContext<'a> {
    from_id: &'a str,
    file_path: &'a str,
    line_no: usize,
    lang: SourceLanguage,
    defined_name_on_line: Option<&'a str>,
}

fn extract_calls_and_types(
    pat: &Patterns,
    code_line: &str,
    ctx: &LineRefContext<'_>,
    candidates: &mut Vec<CandidateRef>,
) {
    for caps in pat.call_ident.captures_iter(code_line) {
        if let Some(m) = caps.get(1) {
            let ident = m.as_str();
            if ctx.defined_name_on_line != Some(ident) && !is_keyword_or_builtin(ident) {
                candidates.push(CandidateRef {
                    from_symbol_id: ctx.from_id.to_string(),
                    to_symbol_name: ident.to_string(),
                    file_path: ctx.file_path.to_string(),
                    line: ctx.line_no,
                    ref_kind: RefKind::Calls,
                    language: ctx.lang,
                });
            }
        }
    }
    for caps in pat.type_ref_ident.captures_iter(code_line) {
        if let Some(m) = caps.get(1) {
            let ident = m.as_str();
            if ctx.defined_name_on_line != Some(ident) && !is_keyword_or_builtin(ident) {
                candidates.push(CandidateRef {
                    from_symbol_id: ctx.from_id.to_string(),
                    to_symbol_name: ident.to_string(),
                    file_path: ctx.file_path.to_string(),
                    line: ctx.line_no,
                    ref_kind: RefKind::References,
                    language: ctx.lang,
                });
            }
        }
    }
}

fn extract_rust(
    pat: &Patterns,
    file_path: &str,
    scope: &str,
    content: &str,
    symbols: &mut Vec<SymbolDef>,
    candidates: &mut Vec<CandidateRef>,
) {
    let mut brace_depth: isize = 0;
    let mut scope_stack: Vec<(isize, String)> = Vec::new();
    let mut local_types: BTreeMap<String, String> = BTreeMap::new();

    for (idx, raw_line) in content.lines().enumerate() {
        let line_no = idx + 1;
        let code_line = strip_line_comment(raw_line, SourceLanguage::Rust);
        let delta = count_brace_delta(code_line);
        let mut defined_name: Option<String> = None;

        // Definitions
        if let Some(caps) = pat.rs_fn.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Function, &name, line_no);
                symbols.push(SymbolDef {
                    id: id.clone(),
                    name: name.clone(),
                    kind: SymbolKind::Function,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                if code_line.contains('{') || !code_line.trim_end().ends_with(';') {
                    scope_stack.push((brace_depth + 1, id));
                }
                defined_name = Some(name);
            }
        } else if let Some(caps) = pat.rs_struct_enum.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Struct, &name, line_no);
                local_types.insert(name.clone(), id.clone());
                symbols.push(SymbolDef {
                    id: id.clone(),
                    name: name.clone(),
                    kind: SymbolKind::Struct,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                if code_line.contains('{') {
                    scope_stack.push((brace_depth + 1, id));
                }
                defined_name = Some(name);
            }
        } else if let Some(caps) = pat.rs_trait.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Trait, &name, line_no);
                local_types.insert(name.clone(), id.clone());
                symbols.push(SymbolDef {
                    id: id.clone(),
                    name: name.clone(),
                    kind: SymbolKind::Trait,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                if code_line.contains('{') {
                    scope_stack.push((brace_depth + 1, id));
                }
                defined_name = Some(name);
            }
        } else if let Some(caps) = pat.rs_impl_trait.captures(code_line) {
            if let (Some(trait_m), Some(type_m)) = (caps.get(1), caps.get(2)) {
                let trait_name = trait_m.as_str();
                let type_name = type_m.as_str();
                let from_id = local_types
                    .get(type_name)
                    .cloned()
                    .unwrap_or_else(|| file_container_id(file_path));
                candidates.push(CandidateRef {
                    from_symbol_id: from_id.clone(),
                    to_symbol_name: trait_name.to_string(),
                    file_path: file_path.to_string(),
                    line: line_no,
                    ref_kind: RefKind::Implements,
                    language: SourceLanguage::Rust,
                });
                candidates.push(CandidateRef {
                    from_symbol_id: from_id.clone(),
                    to_symbol_name: type_name.to_string(),
                    file_path: file_path.to_string(),
                    line: line_no,
                    ref_kind: RefKind::References,
                    language: SourceLanguage::Rust,
                });
                if code_line.contains('{') {
                    scope_stack.push((brace_depth + 1, from_id));
                }
            }
        } else if let Some(caps) = pat.rs_impl_type.captures(code_line) {
            if let Some(type_m) = caps.get(1) {
                let type_name = type_m.as_str();
                if let Some(id) = local_types.get(type_name) {
                    if code_line.contains('{') {
                        scope_stack.push((brace_depth + 1, id.clone()));
                    }
                }
            }
        }

        // Endpoints
        for caps in pat
            .rs_endpoint
            .captures_iter(code_line)
            .chain(pat.rs_attr_endpoint.captures_iter(code_line))
        {
            if let Some(m) = caps.get(1) {
                let route = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Endpoint, &route, line_no);
                symbols.push(SymbolDef {
                    id,
                    name: route,
                    kind: SymbolKind::Endpoint,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
            }
        }

        // Imports
        let enclosing = current_enclosing_id(&scope_stack, file_path);
        if let Some(caps) = pat.rs_use_braced.captures(code_line) {
            if let (Some(prefix), Some(list)) = (caps.get(1), caps.get(2)) {
                let prefix_str = prefix.as_str();
                if let Some(mod_seg) = prefix_str.rsplit("::").next() {
                    candidates.push(CandidateRef {
                        from_symbol_id: enclosing.clone(),
                        to_symbol_name: mod_seg.to_string(),
                        file_path: file_path.to_string(),
                        line: line_no,
                        ref_kind: RefKind::Imports,
                        language: SourceLanguage::Rust,
                    });
                }
                for item in list.as_str().split(',') {
                    let sym = item
                        .split_whitespace()
                        .next()
                        .unwrap_or("")
                        .trim_end_matches(';');
                    if !sym.is_empty() && sym != "self" && sym != "*" {
                        candidates.push(CandidateRef {
                            from_symbol_id: enclosing.clone(),
                            to_symbol_name: sym.to_string(),
                            file_path: file_path.to_string(),
                            line: line_no,
                            ref_kind: RefKind::Imports,
                            language: SourceLanguage::Rust,
                        });
                    }
                }
            }
        } else if let Some(caps) = pat.rs_use_simple.captures(code_line) {
            if let Some(full) = caps.get(1) {
                if let Some(last) = full.as_str().rsplit("::").next() {
                    if last != "*" && last != "self" {
                        candidates.push(CandidateRef {
                            from_symbol_id: enclosing.clone(),
                            to_symbol_name: last.to_string(),
                            file_path: file_path.to_string(),
                            line: line_no,
                            ref_kind: RefKind::Imports,
                            language: SourceLanguage::Rust,
                        });
                    }
                }
            }
        } else {
            extract_calls_and_types(
                pat,
                code_line,
                &LineRefContext {
                    from_id: &enclosing,
                    file_path,
                    line_no,
                    lang: SourceLanguage::Rust,
                    defined_name_on_line: defined_name.as_deref(),
                },
                candidates,
            );
        }

        brace_depth = (brace_depth + delta).max(0);
        while let Some(&(entry_depth, _)) = scope_stack.last() {
            if brace_depth < entry_depth {
                scope_stack.pop();
            } else {
                break;
            }
        }
    }
}

fn extract_go(
    pat: &Patterns,
    file_path: &str,
    scope: &str,
    content: &str,
    symbols: &mut Vec<SymbolDef>,
    candidates: &mut Vec<CandidateRef>,
) {
    let mut brace_depth: isize = 0;
    let mut scope_stack: Vec<(isize, String)> = Vec::new();
    let mut in_import_block = false;

    for (idx, raw_line) in content.lines().enumerate() {
        let line_no = idx + 1;
        let code_line = strip_line_comment(raw_line, SourceLanguage::Go);
        let delta = count_brace_delta(code_line);
        let mut defined_name: Option<String> = None;

        if in_import_block {
            if code_line.contains(')') {
                in_import_block = false;
            }
            for caps in pat.go_quoted.captures_iter(code_line) {
                if let Some(m) = caps.get(1) {
                    let pkg = m.as_str().rsplit('/').next().unwrap_or(m.as_str());
                    candidates.push(CandidateRef {
                        from_symbol_id: file_container_id(file_path),
                        to_symbol_name: pkg.to_string(),
                        file_path: file_path.to_string(),
                        line: line_no,
                        ref_kind: RefKind::Imports,
                        language: SourceLanguage::Go,
                    });
                }
            }
            continue;
        }

        if pat.go_import_block_start.is_match(code_line) {
            in_import_block = !code_line.contains(')');
            continue;
        }

        if let Some(caps) = pat.go_import_single.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let pkg = m.as_str().rsplit('/').next().unwrap_or(m.as_str());
                candidates.push(CandidateRef {
                    from_symbol_id: file_container_id(file_path),
                    to_symbol_name: pkg.to_string(),
                    file_path: file_path.to_string(),
                    line: line_no,
                    ref_kind: RefKind::Imports,
                    language: SourceLanguage::Go,
                });
            }
            continue;
        }

        if let Some(caps) = pat.go_func.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Function, &name, line_no);
                symbols.push(SymbolDef {
                    id: id.clone(),
                    name: name.clone(),
                    kind: SymbolKind::Function,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                if code_line.contains('{') {
                    scope_stack.push((brace_depth + 1, id));
                }
                defined_name = Some(name);
            }
        } else if let Some(caps) = pat.go_struct.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Struct, &name, line_no);
                symbols.push(SymbolDef {
                    id: id.clone(),
                    name: name.clone(),
                    kind: SymbolKind::Struct,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                if code_line.contains('{') {
                    scope_stack.push((brace_depth + 1, id));
                }
                defined_name = Some(name);
            }
        } else if let Some(caps) = pat.go_interface.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Interface, &name, line_no);
                symbols.push(SymbolDef {
                    id: id.clone(),
                    name: name.clone(),
                    kind: SymbolKind::Interface,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                if code_line.contains('{') {
                    scope_stack.push((brace_depth + 1, id));
                }
                defined_name = Some(name);
            }
        }

        for caps in pat.go_endpoint.captures_iter(code_line) {
            if let Some(m) = caps.get(1) {
                let route = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Endpoint, &route, line_no);
                symbols.push(SymbolDef {
                    id,
                    name: route,
                    kind: SymbolKind::Endpoint,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
            }
        }

        let enclosing = current_enclosing_id(&scope_stack, file_path);
        extract_calls_and_types(
            pat,
            code_line,
            &LineRefContext {
                from_id: &enclosing,
                file_path,
                line_no,
                lang: SourceLanguage::Go,
                defined_name_on_line: defined_name.as_deref(),
            },
            candidates,
        );

        brace_depth = (brace_depth + delta).max(0);
        while let Some(&(entry_depth, _)) = scope_stack.last() {
            if brace_depth < entry_depth {
                scope_stack.pop();
            } else {
                break;
            }
        }
    }
}

fn extract_ts_js(
    pat: &Patterns,
    file_path: &str,
    scope: &str,
    lang: SourceLanguage,
    content: &str,
    symbols: &mut Vec<SymbolDef>,
    candidates: &mut Vec<CandidateRef>,
) {
    let mut brace_depth: isize = 0;
    let mut scope_stack: Vec<(isize, String)> = Vec::new();
    let mut inside_class_depth: Option<isize> = None;

    for (idx, raw_line) in content.lines().enumerate() {
        let line_no = idx + 1;
        let code_line = strip_line_comment(raw_line, lang);
        let delta = count_brace_delta(code_line);
        let mut defined_name: Option<String> = None;

        // Imports
        if let Some(caps) = pat.ts_import_braced.captures(code_line) {
            if let (Some(list), Some(module_m)) = (caps.get(1), caps.get(2)) {
                let from_id = file_container_id(file_path);
                candidates.push(CandidateRef {
                    from_symbol_id: from_id.clone(),
                    to_symbol_name: module_m.as_str().to_string(),
                    file_path: file_path.to_string(),
                    line: line_no,
                    ref_kind: RefKind::Imports,
                    language: lang,
                });
                for item in list.as_str().split(',') {
                    let sym = item.split_whitespace().next().unwrap_or("");
                    if !sym.is_empty() && sym != "type" {
                        candidates.push(CandidateRef {
                            from_symbol_id: from_id.clone(),
                            to_symbol_name: sym.to_string(),
                            file_path: file_path.to_string(),
                            line: line_no,
                            ref_kind: RefKind::Imports,
                            language: lang,
                        });
                    }
                }
            }
            continue;
        }
        if let Some(caps) = pat.ts_import_default.captures(code_line) {
            if let (Some(name_m), Some(module_m)) = (caps.get(1), caps.get(2)) {
                let from_id = file_container_id(file_path);
                candidates.push(CandidateRef {
                    from_symbol_id: from_id.clone(),
                    to_symbol_name: name_m.as_str().to_string(),
                    file_path: file_path.to_string(),
                    line: line_no,
                    ref_kind: RefKind::Imports,
                    language: lang,
                });
                candidates.push(CandidateRef {
                    from_symbol_id: from_id,
                    to_symbol_name: module_m.as_str().to_string(),
                    file_path: file_path.to_string(),
                    line: line_no,
                    ref_kind: RefKind::Imports,
                    language: lang,
                });
            }
            continue;
        }
        for caps in pat.ts_require.captures_iter(code_line) {
            if let Some(m) = caps.get(1) {
                candidates.push(CandidateRef {
                    from_symbol_id: current_enclosing_id(&scope_stack, file_path),
                    to_symbol_name: m.as_str().to_string(),
                    file_path: file_path.to_string(),
                    line: line_no,
                    ref_kind: RefKind::Imports,
                    language: lang,
                });
            }
        }

        // Definitions
        if let Some(caps) = pat.ts_class.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Class, &name, line_no);
                symbols.push(SymbolDef {
                    id: id.clone(),
                    name: name.clone(),
                    kind: SymbolKind::Class,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                if let Some(base_m) = caps.get(2) {
                    candidates.push(CandidateRef {
                        from_symbol_id: id.clone(),
                        to_symbol_name: base_m.as_str().to_string(),
                        file_path: file_path.to_string(),
                        line: line_no,
                        ref_kind: RefKind::Implements,
                        language: lang,
                    });
                }
                if let Some(impls_m) = caps.get(3) {
                    for raw_iface in impls_m.as_str().split(',') {
                        let iface = raw_iface
                            .trim()
                            .split('<')
                            .next()
                            .unwrap_or("")
                            .split_whitespace()
                            .next()
                            .unwrap_or("");
                        if !iface.is_empty() {
                            candidates.push(CandidateRef {
                                from_symbol_id: id.clone(),
                                to_symbol_name: iface.to_string(),
                                file_path: file_path.to_string(),
                                line: line_no,
                                ref_kind: RefKind::Implements,
                                language: lang,
                            });
                        }
                    }
                }
                if code_line.contains('{') {
                    inside_class_depth = Some(brace_depth + 1);
                    scope_stack.push((brace_depth + 1, id));
                }
                defined_name = Some(name);
            }
        } else if let Some(caps) = pat.ts_interface.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Interface, &name, line_no);
                symbols.push(SymbolDef {
                    id: id.clone(),
                    name: name.clone(),
                    kind: SymbolKind::Interface,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                if let Some(ext_m) = caps.get(2) {
                    for raw_base in ext_m.as_str().split(',') {
                        let base = raw_base
                            .trim()
                            .split('<')
                            .next()
                            .unwrap_or("")
                            .split_whitespace()
                            .next()
                            .unwrap_or("");
                        if !base.is_empty() {
                            candidates.push(CandidateRef {
                                from_symbol_id: id.clone(),
                                to_symbol_name: base.to_string(),
                                file_path: file_path.to_string(),
                                line: line_no,
                                ref_kind: RefKind::Implements,
                                language: lang,
                            });
                        }
                    }
                }
                if code_line.contains('{') {
                    scope_stack.push((brace_depth + 1, id));
                }
                defined_name = Some(name);
            }
        } else if let Some(caps) = pat.ts_type_alias.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Interface, &name, line_no);
                symbols.push(SymbolDef {
                    id,
                    name: name.clone(),
                    kind: SymbolKind::Interface,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                defined_name = Some(name);
            }
        } else if let Some(caps) = pat.ts_fn.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Function, &name, line_no);
                symbols.push(SymbolDef {
                    id: id.clone(),
                    name: name.clone(),
                    kind: SymbolKind::Function,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                if code_line.contains('{') {
                    scope_stack.push((brace_depth + 1, id));
                }
                defined_name = Some(name);
            }
        } else if let Some(caps) = pat.ts_arrow_fn.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Function, &name, line_no);
                symbols.push(SymbolDef {
                    id: id.clone(),
                    name: name.clone(),
                    kind: SymbolKind::Function,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                if code_line.contains('{') {
                    scope_stack.push((brace_depth + 1, id));
                }
                defined_name = Some(name);
            }
        } else if inside_class_depth == Some(brace_depth) {
            if let Some(caps) = pat.ts_method.captures(code_line) {
                if let Some(m) = caps.get(1) {
                    let name = m.as_str();
                    if !is_keyword_or_builtin(name) && name != "constructor" {
                        let id = make_symbol_id(
                            scope,
                            file_path,
                            SymbolKind::Function,
                            name,
                            line_no,
                        );
                        symbols.push(SymbolDef {
                            id: id.clone(),
                            name: name.to_string(),
                            kind: SymbolKind::Function,
                            file_path: file_path.to_string(),
                            line: line_no,
                            scope: scope.to_string(),
                        });
                        scope_stack.push((brace_depth + 1, id));
                        defined_name = Some(name.to_string());
                    }
                }
            }
        }

        for caps in pat.ts_endpoint.captures_iter(code_line) {
            if let Some(m) = caps.get(1) {
                let route = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Endpoint, &route, line_no);
                symbols.push(SymbolDef {
                    id,
                    name: route,
                    kind: SymbolKind::Endpoint,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
            }
        }

        let enclosing = current_enclosing_id(&scope_stack, file_path);
        extract_calls_and_types(
            pat,
            code_line,
            &LineRefContext {
                from_id: &enclosing,
                file_path,
                line_no,
                lang,
                defined_name_on_line: defined_name.as_deref(),
            },
            candidates,
        );

        brace_depth = (brace_depth + delta).max(0);
        if let Some(cd) = inside_class_depth {
            if brace_depth < cd {
                inside_class_depth = None;
            }
        }
        while let Some(&(entry_depth, _)) = scope_stack.last() {
            if brace_depth < entry_depth {
                scope_stack.pop();
            } else {
                break;
            }
        }
    }
}

fn extract_python(
    pat: &Patterns,
    file_path: &str,
    scope: &str,
    content: &str,
    symbols: &mut Vec<SymbolDef>,
    candidates: &mut Vec<CandidateRef>,
) {
    let mut indent_stack: Vec<(usize, String)> = Vec::new();

    for (idx, raw_line) in content.lines().enumerate() {
        let line_no = idx + 1;
        let code_line = strip_line_comment(raw_line, SourceLanguage::Python);
        if code_line.trim().is_empty() {
            continue;
        }
        let indent = code_line
            .chars()
            .take_while(|c| *c == ' ' || *c == '\t')
            .map(|c| if c == '\t' { 4 } else { 1 })
            .sum::<usize>();

        while let Some(&(top_indent, _)) = indent_stack.last() {
            if indent <= top_indent {
                indent_stack.pop();
            } else {
                break;
            }
        }

        let mut defined_name: Option<String> = None;

        if let Some(caps) = pat.py_endpoint.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let route = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Endpoint, &route, line_no);
                symbols.push(SymbolDef {
                    id,
                    name: route,
                    kind: SymbolKind::Endpoint,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
            }
            continue;
        }

        if let Some(caps) = pat.py_from_import.captures(code_line) {
            let from_id = indent_stack
                .last()
                .map(|(_, id)| id.clone())
                .unwrap_or_else(|| file_container_id(file_path));
            if let Some(mod_m) = caps.get(1) {
                let mod_seg = mod_m
                    .as_str()
                    .trim_start_matches('.')
                    .rsplit('.')
                    .next()
                    .unwrap_or("");
                if !mod_seg.is_empty() {
                    candidates.push(CandidateRef {
                        from_symbol_id: from_id.clone(),
                        to_symbol_name: mod_seg.to_string(),
                        file_path: file_path.to_string(),
                        line: line_no,
                        ref_kind: RefKind::Imports,
                        language: SourceLanguage::Python,
                    });
                }
            }
            if let Some(items_m) = caps.get(2) {
                for item in items_m.as_str().split(',') {
                    let sym = item
                        .trim()
                        .trim_matches(|c| c == '(' || c == ')')
                        .split_whitespace()
                        .next()
                        .unwrap_or("");
                    if !sym.is_empty() && sym != "*" {
                        candidates.push(CandidateRef {
                            from_symbol_id: from_id.clone(),
                            to_symbol_name: sym.to_string(),
                            file_path: file_path.to_string(),
                            line: line_no,
                            ref_kind: RefKind::Imports,
                            language: SourceLanguage::Python,
                        });
                    }
                }
            }
            continue;
        }
        if let Some(caps) = pat.py_import.captures(code_line) {
            let from_id = indent_stack
                .last()
                .map(|(_, id)| id.clone())
                .unwrap_or_else(|| file_container_id(file_path));
            if let Some(items_m) = caps.get(1) {
                for item in items_m.as_str().split(',') {
                    let mod_name = item
                        .split_whitespace()
                        .next()
                        .unwrap_or("")
                        .rsplit('.')
                        .next()
                        .unwrap_or("");
                    if !mod_name.is_empty() {
                        candidates.push(CandidateRef {
                            from_symbol_id: from_id.clone(),
                            to_symbol_name: mod_name.to_string(),
                            file_path: file_path.to_string(),
                            line: line_no,
                            ref_kind: RefKind::Imports,
                            language: SourceLanguage::Python,
                        });
                    }
                }
            }
            continue;
        }

        if let Some(caps) = pat.py_def.captures(code_line) {
            if let Some(m) = caps.get(2) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Function, &name, line_no);
                symbols.push(SymbolDef {
                    id: id.clone(),
                    name: name.clone(),
                    kind: SymbolKind::Function,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                indent_stack.push((indent, id));
                defined_name = Some(name);
            }
        } else if let Some(caps) = pat.py_class.captures(code_line) {
            if let Some(m) = caps.get(2) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Class, &name, line_no);
                symbols.push(SymbolDef {
                    id: id.clone(),
                    name: name.clone(),
                    kind: SymbolKind::Class,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                if let Some(bases_m) = caps.get(3) {
                    for base in bases_m.as_str().split(',') {
                        let base_name = base
                            .trim()
                            .rsplit('.')
                            .next()
                            .unwrap_or("")
                            .split('[')
                            .next()
                            .unwrap_or("")
                            .trim();
                        if !base_name.is_empty() && !is_keyword_or_builtin(base_name) {
                            candidates.push(CandidateRef {
                                from_symbol_id: id.clone(),
                                to_symbol_name: base_name.to_string(),
                                file_path: file_path.to_string(),
                                line: line_no,
                                ref_kind: RefKind::Implements,
                                language: SourceLanguage::Python,
                            });
                        }
                    }
                }
                indent_stack.push((indent, id));
                defined_name = Some(name);
            }
        }

        let enclosing = indent_stack
            .last()
            .map(|(_, id)| id.clone())
            .unwrap_or_else(|| file_container_id(file_path));
        extract_calls_and_types(
            pat,
            code_line,
            &LineRefContext {
                from_id: &enclosing,
                file_path,
                line_no,
                lang: SourceLanguage::Python,
                defined_name_on_line: defined_name.as_deref(),
            },
            candidates,
        );
    }
}

fn extract_sql(
    pat: &Patterns,
    file_path: &str,
    scope: &str,
    content: &str,
    symbols: &mut Vec<SymbolDef>,
    candidates: &mut Vec<CandidateRef>,
) {
    let mut current_obj_id: Option<String> = None;
    let mut in_dollar_quote = false;

    for (idx, raw_line) in content.lines().enumerate() {
        let line_no = idx + 1;
        let code_line = strip_line_comment(raw_line, SourceLanguage::Sql);
        if code_line.trim().is_empty() {
            continue;
        }

        let mut defined_name: Option<String> = None;

        if let Some(caps) = pat.sql_table.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Table, &name, line_no);
                symbols.push(SymbolDef {
                    id: id.clone(),
                    name: name.clone(),
                    kind: SymbolKind::Table,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                current_obj_id = Some(id);
                defined_name = Some(name);
            }
        } else if let Some(caps) = pat.sql_view.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Table, &name, line_no);
                symbols.push(SymbolDef {
                    id: id.clone(),
                    name: name.clone(),
                    kind: SymbolKind::Table,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                current_obj_id = Some(id);
                defined_name = Some(name);
            }
        } else if let Some(caps) = pat.sql_func.captures(code_line) {
            if let Some(m) = caps.get(1) {
                let name = m.as_str().to_string();
                let id = make_symbol_id(scope, file_path, SymbolKind::Function, &name, line_no);
                symbols.push(SymbolDef {
                    id: id.clone(),
                    name: name.clone(),
                    kind: SymbolKind::Function,
                    file_path: file_path.to_string(),
                    line: line_no,
                    scope: scope.to_string(),
                });
                current_obj_id = Some(id);
                defined_name = Some(name);
            }
        }

        let from_id = current_obj_id
            .clone()
            .unwrap_or_else(|| file_container_id(file_path));

        for caps in pat.sql_table_ref.captures_iter(code_line) {
            if let Some(m) = caps.get(1) {
                let target = m.as_str();
                if defined_name.as_deref() != Some(target) && !is_keyword_or_builtin(target) {
                    candidates.push(CandidateRef {
                        from_symbol_id: from_id.clone(),
                        to_symbol_name: target.to_string(),
                        file_path: file_path.to_string(),
                        line: line_no,
                        ref_kind: RefKind::References,
                        language: SourceLanguage::Sql,
                    });
                }
            }
        }

        for caps in pat.call_ident.captures_iter(code_line) {
            if let Some(m) = caps.get(1) {
                let fn_name = m.as_str();
                if defined_name.as_deref() != Some(fn_name) && !is_keyword_or_builtin(fn_name) {
                    candidates.push(CandidateRef {
                        from_symbol_id: from_id.clone(),
                        to_symbol_name: fn_name.to_string(),
                        file_path: file_path.to_string(),
                        line: line_no,
                        ref_kind: RefKind::Calls,
                        language: SourceLanguage::Sql,
                    });
                }
            }
        }

        // Track PL/pgSQL $$ blocks and statement terminators.
        let dq_count = code_line.matches("$$").count();
        if dq_count % 2 == 1 {
            in_dollar_quote = !in_dollar_quote;
        }
        if !in_dollar_quote && code_line.trim_end().ends_with(';') {
            current_obj_id = None;
        }
    }
}

fn extract_markdown(
    pat: &Patterns,
    file_path: &str,
    scope: &str,
    content: &str,
    symbols: &mut Vec<SymbolDef>,
    candidates: &mut Vec<CandidateRef>,
) {
    let mut current_section_id: Option<String> = None;
    let mut in_fenced_code = false;

    for (idx, line) in content.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fenced_code = !in_fenced_code;
            continue;
        }
        if in_fenced_code {
            continue;
        }

        if let Some(caps) = pat.md_heading.captures(line) {
            if let Some(title_m) = caps.get(2) {
                let heading_text = title_m.as_str().trim().to_string();
                if !heading_text.is_empty() {
                    let id = make_symbol_id(
                        scope,
                        file_path,
                        SymbolKind::Section,
                        &heading_text,
                        line_no,
                    );
                    symbols.push(SymbolDef {
                        id: id.clone(),
                        name: heading_text,
                        kind: SymbolKind::Section,
                        file_path: file_path.to_string(),
                        line: line_no,
                        scope: scope.to_string(),
                    });
                    current_section_id = Some(id);
                }
            }
            continue;
        }

        let from_id = current_section_id
            .clone()
            .unwrap_or_else(|| file_container_id(file_path));

        for caps in pat.md_link.captures_iter(line) {
            if let Some(url_m) = caps.get(1) {
                let target = url_m.as_str().trim();
                if let Some((_, anchor)) = target.split_once('#') {
                    let anchor_clean = anchor.trim();
                    if !anchor_clean.is_empty() {
                        candidates.push(CandidateRef {
                            from_symbol_id: from_id.clone(),
                            to_symbol_name: anchor_clean.to_string(),
                            file_path: file_path.to_string(),
                            line: line_no,
                            ref_kind: RefKind::References,
                            language: SourceLanguage::Markdown,
                        });
                    }
                }
            }
        }

        for caps in pat.md_inline_code.captures_iter(line) {
            if let Some(code_m) = caps.get(1) {
                let raw_tok = code_m.as_str().trim();
                let clean_tok = raw_tok
                    .trim_end_matches("()")
                    .rsplit("::")
                    .next()
                    .unwrap_or(raw_tok);
                if !clean_tok.is_empty() && !is_keyword_or_builtin(clean_tok) {
                    candidates.push(CandidateRef {
                        from_symbol_id: from_id.clone(),
                        to_symbol_name: clean_tok.to_string(),
                        file_path: file_path.to_string(),
                        line: line_no,
                        ref_kind: RefKind::References,
                        language: SourceLanguage::Markdown,
                    });
                }
            }
        }
    }
}

/// Deterministic, cycle-guarded, fail-closed scoped blast-radius query for `target_symbol`.
///
/// Traverses incoming references (`Calls`, `Imports`, `Implements`, `References`) via
/// reverse BFS up to `max_depth` hops, enforcing `scope_allows` on every visited symbol
/// and file, and returning direct callers, transitive callers, affected files, and
/// recommended test targets (`test` / `tests/`).
pub fn symbol_blast_radius(
    graph: &SymbolGraph,
    target_symbol: &str,
    max_depth: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<SymbolBlastRadius> {
    let clamped_depth = max_depth.min(MAX_BLAST_RADIUS_DEPTH);
    let trimmed_target = target_symbol.trim();
    if trimmed_target.is_empty() {
        return Ok(empty_blast_radius(target_symbol, clamped_depth));
    }

    // Fail-closed: only symbols inside allowed_scopes are visible.
    let mut allowed_symbol_by_id: BTreeMap<&str, &SymbolDef> = BTreeMap::new();
    let mut allowed_symbols: Vec<&SymbolDef> = Vec::new();
    for sym in &graph.symbols {
        if scope_allows(allowed_scopes, &sym.scope) {
            allowed_symbol_by_id.insert(sym.id.as_str(), sym);
            allowed_symbols.push(sym);
        }
    }

    // Resolve target definitions: exact ID/name/slug first, case-insensitive fallback second.
    let target_slug = markdown_anchor_slug(trimmed_target);
    let mut matched_definitions: Vec<SymbolDef> = allowed_symbols
        .iter()
        .filter(|sym| {
            sym.id == trimmed_target
                || sym.name == trimmed_target
                || (sym.kind == SymbolKind::Section
                    && !target_slug.is_empty()
                    && markdown_anchor_slug(&sym.name) == target_slug)
        })
        .map(|s| (*s).clone())
        .collect();

    if matched_definitions.is_empty() {
        let lower_target = trimmed_target.to_ascii_lowercase();
        matched_definitions = allowed_symbols
            .iter()
            .filter(|sym| sym.name.to_ascii_lowercase() == lower_target)
            .map(|s| (*s).clone())
            .collect();
    }

    matched_definitions.sort_by(|a, b| {
        a.file_path
            .cmp(&b.file_path)
            .then_with(|| a.line.cmp(&b.line))
            .then_with(|| a.id.cmp(&b.id))
    });

    if matched_definitions.is_empty() {
        return Ok(empty_blast_radius(target_symbol, clamped_depth));
    }

    // Build reverse lookup: target symbol name -> sorted list of allowed incoming SymbolRefs.
    let mut rev_by_name: BTreeMap<String, Vec<&SymbolRef>> = BTreeMap::new();
    let mut rev_by_lower: BTreeMap<String, Vec<&SymbolRef>> = BTreeMap::new();
    for r in &graph.references {
        let ref_scope = graph
            .file_scopes
            .get(&r.file_path)
            .map(String::as_str)
            .unwrap_or(DEFAULT_SCOPE);
        if !scope_allows(allowed_scopes, ref_scope) {
            continue;
        }
        // If from_symbol_id refers to a concrete symbol, verify that symbol is also allowed.
        if !r.from_symbol_id.starts_with("file::")
            && !allowed_symbol_by_id.contains_key(r.from_symbol_id.as_str())
        {
            continue;
        }
        rev_by_name
            .entry(r.to_symbol_name.clone())
            .or_default()
            .push(r);
        rev_by_lower
            .entry(r.to_symbol_name.to_ascii_lowercase())
            .or_default()
            .push(r);
    }

    for refs in rev_by_name.values_mut() {
        refs.sort_by(|a, b| {
            a.file_path
                .cmp(&b.file_path)
                .then_with(|| a.line.cmp(&b.line))
                .then_with(|| a.from_symbol_id.cmp(&b.from_symbol_id))
                .then_with(|| a.ref_kind.cmp(&b.ref_kind))
        });
    }
    for refs in rev_by_lower.values_mut() {
        refs.sort_by(|a, b| {
            a.file_path
                .cmp(&b.file_path)
                .then_with(|| a.line.cmp(&b.line))
                .then_with(|| a.from_symbol_id.cmp(&b.from_symbol_id))
                .then_with(|| a.ref_kind.cmp(&b.ref_kind))
        });
    }

    // Reverse BFS with strict cycle guard.
    let mut visited_ids: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<(String, String, usize)> = VecDeque::new();
    for def in &matched_definitions {
        if visited_ids.insert(def.id.clone()) {
            queue.push_back((def.id.clone(), def.name.clone(), 0));
        }
    }

    let mut direct_callers: Vec<SymbolCaller> = Vec::new();
    let mut transitive_callers: Vec<SymbolCaller> = Vec::new();
    let mut cycles_detected = 0usize;

    while let Some((_curr_id, curr_name, depth)) = queue.pop_front() {
        if depth >= clamped_depth {
            continue;
        }

        // Gather incoming references matching curr_name (exact or case-insensitive for SQL/anchors).
        let incoming: Vec<&SymbolRef> = rev_by_name
            .get(&curr_name)
            .cloned()
            .or_else(|| rev_by_lower.get(&curr_name.to_ascii_lowercase()).cloned())
            .unwrap_or_default();

        for r in incoming {
            let caller_id = &r.from_symbol_id;
            if visited_ids.contains(caller_id.as_str()) {
                cycles_detected += 1;
                continue;
            }
            visited_ids.insert(caller_id.clone());

            let next_depth = depth + 1;
            let (caller_name, caller_line, caller_scope, is_concrete_symbol) =
                if let Some(def) = allowed_symbol_by_id.get(caller_id.as_str()) {
                    (def.name.clone(), def.line, def.scope.clone(), true)
                } else {
                    let f_scope = graph
                        .file_scopes
                        .get(&r.file_path)
                        .cloned()
                        .unwrap_or_else(|| DEFAULT_SCOPE.to_string());
                    (caller_id.clone(), r.line, f_scope, false)
                };

            let caller = SymbolCaller {
                symbol_id: caller_id.clone(),
                symbol_name: caller_name.clone(),
                file_path: r.file_path.clone(),
                line: caller_line,
                scope: caller_scope,
                depth: next_depth,
                ref_kind: r.ref_kind,
            };

            if next_depth == 1 {
                direct_callers.push(caller.clone());
            }
            transitive_callers.push(caller);

            if is_concrete_symbol {
                queue.push_back((caller_id.clone(), caller_name, next_depth));
            }
        }
    }

    direct_callers.sort_by(|a, b| {
        a.depth
            .cmp(&b.depth)
            .then_with(|| a.file_path.cmp(&b.file_path))
            .then_with(|| a.line.cmp(&b.line))
            .then_with(|| a.symbol_id.cmp(&b.symbol_id))
    });
    transitive_callers.sort_by(|a, b| {
        a.depth
            .cmp(&b.depth)
            .then_with(|| a.file_path.cmp(&b.file_path))
            .then_with(|| a.line.cmp(&b.line))
            .then_with(|| a.symbol_id.cmp(&b.symbol_id))
    });

    let mut affected_set: BTreeSet<String> = BTreeSet::new();
    for def in &matched_definitions {
        affected_set.insert(def.file_path.clone());
    }
    for caller in &transitive_callers {
        affected_set.insert(caller.file_path.clone());
    }
    let affected_files: Vec<String> = affected_set.into_iter().collect();

    let mut recommended_tests_set: BTreeSet<String> = affected_files
        .iter()
        .filter(|path| is_test_file(path))
        .cloned()
        .collect();

    // Also include allowed test files that directly import any affected file stem.
    let affected_stems: HashSet<String> = affected_files
        .iter()
        .filter_map(|p| file_stem_of(p).map(|s| s.to_ascii_lowercase()))
        .collect();
    for r in &graph.references {
        if r.ref_kind == RefKind::Imports && is_test_file(&r.file_path) {
            let f_scope = graph
                .file_scopes
                .get(&r.file_path)
                .map(String::as_str)
                .unwrap_or(DEFAULT_SCOPE);
            if scope_allows(allowed_scopes, f_scope) {
                let imp_stem = r
                    .to_symbol_name
                    .rsplit('/')
                    .next()
                    .unwrap_or(&r.to_symbol_name)
                    .rsplit("::")
                    .next()
                    .unwrap_or(&r.to_symbol_name)
                    .to_ascii_lowercase();
                if affected_stems.contains(&imp_stem) {
                    recommended_tests_set.insert(r.file_path.clone());
                }
            }
        }
    }

    let recommended_tests: Vec<String> = recommended_tests_set.into_iter().collect();

    let summary_en = format!(
        "Blast radius for '{trimmed_target}': {} definition(s), {} direct caller(s), {} transitive caller(s), {} affected file(s), {} recommended test target(s) within depth {} ({} cycle(s) guarded).",
        matched_definitions.len(),
        direct_callers.len(),
        transitive_callers.len(),
        affected_files.len(),
        recommended_tests.len(),
        clamped_depth,
        cycles_detected,
    );

    let summary_th = format!(
        "รัศมีผลกระทบของสัญลักษณ์ '{trimmed_target}': พบนิยาม {} จุด, ผู้เรียกโดยตรง {} จุด, ผู้เรียกต่อเนื่องทั้งหมด {} จุด, ไฟล์ที่ได้รับผลกระทบ {} ไฟล์, ชุดทดสอบที่แนะนำ {} ไฟล์ ภายในความลึก {} ชั้น (ป้องกันวงจรซ้ำ {} ครั้ง)",
        matched_definitions.len(),
        direct_callers.len(),
        transitive_callers.len(),
        affected_files.len(),
        recommended_tests.len(),
        clamped_depth,
        cycles_detected,
    );

    Ok(SymbolBlastRadius {
        target_symbol: target_symbol.to_string(),
        matched_definitions,
        direct_callers,
        transitive_callers,
        affected_files,
        recommended_tests,
        max_depth: clamped_depth,
        cycles_detected,
        summary_en,
        summary_th,
    })
}

/// Fail-closed scoped wrapper combining `crate::brain::tokens::narrow_scopes` with
/// `symbol_blast_radius`. Rejects forbidden or malformed requested scopes with an error.
pub fn symbol_blast_radius_scoped(
    graph: &SymbolGraph,
    target_symbol: &str,
    max_depth: usize,
    requested_scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<SymbolBlastRadius> {
    let effective = narrow_scopes(requested_scope, allowed_scopes)?;
    symbol_blast_radius(graph, target_symbol, max_depth, effective.as_deref())
}

fn empty_blast_radius(target_symbol: &str, max_depth: usize) -> SymbolBlastRadius {
    let trimmed = target_symbol.trim();
    SymbolBlastRadius {
        target_symbol: target_symbol.to_string(),
        matched_definitions: Vec::new(),
        direct_callers: Vec::new(),
        transitive_callers: Vec::new(),
        affected_files: Vec::new(),
        recommended_tests: Vec::new(),
        max_depth,
        cycles_detected: 0,
        summary_en: format!(
            "No visible symbol definition matched '{trimmed}' within the allowed scopes (depth {max_depth})."
        ),
        summary_th: format!(
            "ไม่พบนิยามสัญลักษณ์ '{trimmed}' ภายในขอบเขตสิทธิ์ที่อนุญาต (ความลึก {max_depth} ชั้น)"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, content: &str, scope: &str) -> SourceFileInput {
        SourceFileInput {
            file_path: path.to_string(),
            content: content.to_string(),
            scope: scope.to_string(),
        }
    }

    #[test]
    fn test_language_detection_and_test_file_matching() {
        assert_eq!(detect_language("src/lib.rs"), Some(SourceLanguage::Rust));
        assert_eq!(detect_language("cmd/server.go"), Some(SourceLanguage::Go));
        assert_eq!(detect_language("web/app.tsx"), Some(SourceLanguage::TypeScript));
        assert_eq!(detect_language("scripts/eval.py"), Some(SourceLanguage::Python));
        assert_eq!(detect_language("migrations/001.sql"), Some(SourceLanguage::Sql));
        assert_eq!(detect_language("docs/SPEC.md"), Some(SourceLanguage::Markdown));
        assert_eq!(detect_language("README.txt"), None);

        assert!(is_test_file("tests/auth_integration.rs"));
        assert!(is_test_file("src/auth_test.go"));
        assert!(is_test_file("web/login.spec.ts"));
        assert!(is_test_file("py/test_pipeline.py"));
        assert!(!is_test_file("src/graphrag/symbol_graph.rs"));
    }

    #[test]
    fn test_rust_call_chain_and_recommended_tests() {
        let files = vec![
            file(
                "src/auth.rs",
                r#"
pub trait TokenVerifier {
    fn check(&self);
}
pub fn verify_token(raw: &str) -> bool {
    !raw.is_empty()
}
"#,
                "core",
            ),
            file(
                "src/api.rs",
                r#"
use crate::auth::verify_token;
pub struct ApiAuth;
impl TokenVerifier for ApiAuth {
    fn check(&self) {}
}
pub fn handle_login(tok: &str) -> bool {
    verify_token(tok)
}
"#,
                "core",
            ),
            file(
                "tests/auth_tests.rs",
                r#"
use crate::api::handle_login;
#[test]
fn test_login_ok() {
    assert!(handle_login("abc"));
}
"#,
                "core",
            ),
        ];

        let graph = index_source_files(&files).expect("index succeeds");
        assert!(graph.symbols.iter().any(|s| s.name == "verify_token" && s.kind == SymbolKind::Function));
        assert!(graph.symbols.iter().any(|s| s.name == "TokenVerifier" && s.kind == SymbolKind::Trait));
        assert!(graph.references.iter().any(|r| r.to_symbol_name == "TokenVerifier" && r.ref_kind == RefKind::Implements));

        let blast = symbol_blast_radius(&graph, "verify_token", 4, None).expect("blast succeeds");
        assert_eq!(blast.matched_definitions.len(), 1);
        assert!(blast.direct_callers.iter().any(|c| c.symbol_name == "handle_login"));
        assert!(blast.transitive_callers.iter().any(|c| c.symbol_name == "test_login_ok" && c.depth == 2));
        assert_eq!(blast.recommended_tests, vec!["tests/auth_tests.rs".to_string()]);
    }

    #[test]
    fn test_cycle_guard_terminates_cleanly() {
        let files = vec![
            file(
                "src/a.rs",
                "pub fn ping_a() { ping_b(); }\n",
                "core",
            ),
            file(
                "src/b.rs",
                "pub fn ping_b() { ping_a(); }\n",
                "core",
            ),
        ];
        let graph = index_source_files(&files).expect("index succeeds");
        let blast = symbol_blast_radius(&graph, "ping_a", 10, None).expect("blast succeeds");
        assert_eq!(blast.direct_callers.len(), 1);
        assert_eq!(blast.direct_callers[0].symbol_name, "ping_b");
        assert!(blast.cycles_detected >= 1);
    }
}
