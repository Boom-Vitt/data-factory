//! Pure-Rust README synchronizer for `README.md` (Thai) and `README.en.md` (English).
//!
//! Replaces the former `scripts/sync_readme.py` with a 100% Pure Rust implementation
//! (Zero JavaScript, Zero Python) exposed via `panyaforge sync-readme`.
//!
//! Introspects `Cargo.toml`, `src/`, `tests/`, and `docs/` directly to keep
//! auto-managed marker blocks (`<!-- AUTO:NAME:START -->` ... `<!-- AUTO:NAME:END -->`)
//! deterministic and verified against live source code.

use anyhow::{anyhow, bail, Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use walkdir::WalkDir;

/// Marker names required in both `README.md` and `README.en.md`.
pub const REQUIRED_MARKERS: [&str; 3] = ["WHATS_NEW", "CLI_COMMANDS", "TECH_SPECS"];

const KNOWN_CURATED_VERSIONS: &[&str] = &["0.7.0", "0.6.1", "0.6.0", "0.5.0", "0.3.0"];

const CANONICAL_DEEP_DIVE_GUIDES: &[(&str, &str, &str)] = &[
    (
        "docs/BEYOND_PAPER_ARCHITECTURE.md",
        "Beyond-Paper Architecture",
        "Beyond-Paper Architecture (Phases 1–50)",
    ),
    (
        "docs/SECOND_BRAIN_MCP.md",
        "Second Brain & Universal MCP Hub",
        "Second Brain & MCP",
    ),
    (
        "docs/HYBRID_RAG_AND_GRAPHRAG.md",
        "Hybrid RAG & Knowledge Graph (GraphRAG)",
        "Hybrid RAG & GraphRAG",
    ),
    (
        "docs/VPS_AND_GUEST_TOKENS.md",
        "VPS Deployment & Scoped Guest Tokens",
        "VPS & Guest Tokens",
    ),
    (
        "docs/BRAIN_TO_FINETUNE_BRIDGE.md",
        "Brain-to-Fine-Tune Bridge, RAGAS Eval & OpenAI Proxy",
        "Brain-to-Fine-Tune Bridge",
    ),
    (
        "docs/ARCHITECTURE.md",
        "System Architecture",
        "System Architecture",
    ),
    (
        "docs/MCP_AND_MIGRATION.md",
        "MCP & Zero-Data-Loss Migration",
        "MCP & Migration",
    ),
    (
        "docs/PRE_POST_PROCESSING.md",
        "Pre/Post-Processing & Eval Lab",
        "Pre/Post-Processing",
    ),
    (
        "docs/FINETUNING_GUIDE.md",
        "Fine-Tuning Guide",
        "Fine-Tuning",
    ),
    (
        "docs/MULTI_PLATFORM_SERVING.md",
        "Multi-Platform Serving Guide",
        "Multi-Platform Serving",
    ),
    (
        "docs/HUGGINGFACE_HUB.md",
        "HuggingFace Hub Guide",
        "HuggingFace Hub",
    ),
];

const CANONICAL_CORE_TH_GUIDES: &[(&str, &str, &str)] = &[
    (
        "docs/brain.md",
        "คู่มือระบบความจำกลาง (Second Brain)",
        "Second Brain Guide (TH)",
    ),
    (
        "docs/agents.md",
        "คู่มือการเชื่อมต่อ AI Agents",
        "Connecting AI Agents (TH)",
    ),
    (
        "docs/conversations.md",
        "คู่มือการจัดเก็บ ค้นหา และส่งออกบทสนทนา",
        "Conversations & Export (TH)",
    ),
    (
        "docs/corpus.md",
        "คู่มือการจัดการ Corpus และ License Gate",
        "Corpus & License Gate (TH)",
    ),
    ("docs/vps.md", "คู่มือการติดตั้งบน VPS", "VPS Hosting Guide (TH)"),
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CliCommandInfo {
    pub variant: String,
    pub name: String,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct McpSurface {
    pub core_tools_count: usize,
    pub brain_tools_count: usize,
    pub total_tools_count: usize,
    pub static_resources_count: usize,
    pub resource_templates_count: usize,
    pub prompts_count: usize,
    pub core_tools: Vec<String>,
    pub brain_tools: Vec<String>,
    pub prompts: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProxyModelInfo {
    pub id: String,
    pub mode: String,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProxyInfo {
    pub virtual_models: Vec<ProxyModelInfo>,
    pub virtual_models_count: usize,
    pub embedding_model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ClientsInfo {
    pub auto_connect_ids: Vec<String>,
    pub auto_connect_count: usize,
    pub auto_connect_labels: Vec<String>,
    pub config_ids: Vec<String>,
    pub config_names: Vec<String>,
    pub config_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FoundryInfo {
    pub paradigms: Vec<String>,
    pub paradigms_count: usize,
    pub methods: Vec<String>,
    pub methods_count: usize,
    pub method_labels: Vec<String>,
    pub backends: Vec<String>,
    pub backends_count: usize,
    pub backend_labels: Vec<String>,
    pub deploy_engines: Vec<String>,
    pub deploy_engines_count: usize,
    pub deploy_engine_labels: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PureRustStudioInfo {
    pub architecture: String,
    pub js_bytes: usize,
    pub python_deps: usize,
    pub languages: Vec<String>,
    pub inline_svg_living_cortex: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BenchmarkMeta {
    pub architectures: Vec<String>,
    pub architectures_count: usize,
    pub categories: Vec<String>,
    pub categories_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DocGuide {
    pub path: String,
    pub th: String,
    pub en: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DocsGuides {
    pub deep_dive: Vec<DocGuide>,
    pub core_th: Vec<DocGuide>,
    pub extra: Vec<DocGuide>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Capabilities {
    pub pure_rust_ssr: bool,
    pub multi_agent_workspace: bool,
    pub video_skill: bool,
    pub self_updater: bool,
    pub kvcache_packer: bool,
    pub concept_lineage: bool,
    pub memshift_repair: bool,
    pub flexamem_timeline: bool,
    pub abstention_gate: bool,
    pub memleak_forgetting: bool,
    pub secom_texttiling: bool,
    pub cloud_auto_bootstrap: bool,
    pub jetski_collector: bool,
    pub cursor_delta_sync: bool,
    pub crosslingual_bridge: bool,
    pub temporal_time_travel: bool,
    pub self_healing_engine: bool,
    pub security_host_guard: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RepoFacts {
    pub version: String,
    pub pure_rust: bool,
    pub rust_crates: Vec<String>,
    pub rust_crates_count: usize,
    pub rust_source_files_count: usize,
    pub rust_test_suites_count: usize,
    pub cli_commands: Vec<CliCommandInfo>,
    pub cli_commands_count: usize,
    pub mcp: McpSurface,
    pub proxy: ProxyInfo,
    pub clients: ClientsInfo,
    pub foundry: FoundryInfo,
    pub http_routes_count: usize,
    pub crosslingual_groups_count: usize,
    pub studio: PureRustStudioInfo,
    pub benchmark: BenchmarkMeta,
    pub docs_guides: DocsGuides,
    pub docs_guides_count: usize,
    pub capabilities: Capabilities,
    pub unlisted_release_commits: Vec<String>,
}

fn engine_label(id: &str) -> String {
    match id {
        "vllm" => "vLLM",
        "sglang" => "SGLang",
        "tensorrt_llm" => "TensorRT-LLM",
        "mlx" => "MLX",
        "llama_cpp" => "llama.cpp",
        "ollama" => "Ollama",
        "exllama_v2" => "ExLlamaV2",
        "onnx_genai" => "ONNX GenAI",
        "openvino" => "OpenVINO",
        other => other,
    }
    .to_string()
}

fn method_label(id: &str) -> String {
    match id {
        "lora" => "LoRA",
        "qlora" => "QLoRA",
        "dora" => "DoRA",
        "full" => "Full",
        other => other,
    }
    .to_string()
}

fn backend_label(id: &str) -> String {
    match id {
        "mlx" => "MLX",
        "trl" => "TRL",
        "unsloth" => "Unsloth",
        "llama_factory" => "LLaMA-Factory",
        "axolotl" => "Axolotl",
        "torchtune" => "torchtune",
        "verl" => "veRL",
        "deepspeed" => "DeepSpeed",
        "ms_swift" => "MS-Swift",
        other => other,
    }
    .to_string()
}

fn client_label(id: &str) -> String {
    match id {
        "claude_code" => "Claude Code",
        "claude_desktop" => "Claude Desktop",
        "codex" => "Codex",
        "gemini_cli" => "Gemini CLI",
        "cursor" => "Cursor",
        "windsurf" => "Windsurf",
        "antigravity" => "Antigravity",
        "zed" => "Zed",
        "opencode" => "OpenCode",
        "cline" => "Cline",
        "roo_code" => "Roo Code",
        "vscode_copilot" => "VS Code Copilot",
        other => other,
    }
    .to_string()
}

fn read_text(path: &Path) -> Result<String> {
    fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))
}

/// Return production Rust source before any top-level `#[cfg(test)] mod <name>` block.
pub fn strip_rust_test_module(src: &str) -> &str {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"(?m)^#\[cfg\(test\)\]\s*\n\s*(?:pub\s+)?mod\s+\w+")
            .expect("valid cfg(test) regex")
    });
    match re.find(src) {
        Some(m) => &src[..m.start()],
        None => src,
    }
}

/// Convert a Rust PascalCase identifier to CLI kebab-case (matching `clap`).
pub fn camel_to_kebab(name: &str) -> String {
    static RE1: OnceLock<Regex> = OnceLock::new();
    static RE2: OnceLock<Regex> = OnceLock::new();
    let re1 = RE1.get_or_init(|| Regex::new(r"(.)([A-Z][a-z]+)").expect("valid kebab regex 1"));
    let re2 = RE2.get_or_init(|| Regex::new(r"([a-z0-9])([A-Z])").expect("valid kebab regex 2"));
    let s1 = re1.replace_all(name, "${1}-${2}");
    re2.replace_all(&s1, "${1}-${2}").to_ascii_lowercase()
}

fn camel_to_snake(name: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"([a-z0-9])([A-Z])").expect("valid snake regex"));
    re.replace_all(name, "${1}_${2}").to_ascii_lowercase()
}

/// Extract text inside a Rust `{ ... }` block starting at `start_brace_idx`.
///
/// Correctly ignores braces inside line comments (`//`), nested block comments (`/* ... */`),
/// string literals (`"..."`), raw string literals (`r#"..."#`), character literals (`'{'`, `'ก'`),
/// and Rust lifetimes (`'a`, `'static`).
pub fn extract_rust_brace_block(text: &str, start_brace_idx: usize) -> String {
    let bytes = text.as_bytes();
    let n = bytes.len();
    if start_brace_idx >= n || bytes[start_brace_idx] != b'{' {
        return String::new();
    }

    let mut depth: usize = 1;
    let mut pos = start_brace_idx + 1;

    while pos < n && depth > 0 {
        let ch = bytes[pos];
        if ch == b'/' && pos + 1 < n && bytes[pos + 1] == b'/' {
            match text[pos + 2..].find('\n') {
                Some(rel) => pos = pos + 2 + rel + 1,
                None => pos = n,
            }
            continue;
        }
        if ch == b'/' && pos + 1 < n && bytes[pos + 1] == b'*' {
            let mut bdepth: usize = 1;
            pos += 2;
            while pos < n && bdepth > 0 {
                if bytes[pos] == b'/' && pos + 1 < n && bytes[pos + 1] == b'*' {
                    bdepth += 1;
                    pos += 2;
                } else if bytes[pos] == b'*' && pos + 1 < n && bytes[pos + 1] == b'/' {
                    bdepth -= 1;
                    pos += 2;
                } else {
                    pos += 1;
                }
            }
            continue;
        }
        if ch == b'r' && pos + 1 < n && (bytes[pos + 1] == b'#' || bytes[pos + 1] == b'"') {
            let mut j = pos + 1;
            let mut hashes = 0usize;
            while j < n && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < n && bytes[j] == b'"' {
                let mut closing = String::with_capacity(1 + hashes);
                closing.push('"');
                for _ in 0..hashes {
                    closing.push('#');
                }
                match text[j + 1..].find(&closing) {
                    Some(rel) => pos = j + 1 + rel + closing.len(),
                    None => pos = n,
                }
                continue;
            }
        }
        if ch == b'"' {
            pos += 1;
            while pos < n {
                if bytes[pos] == b'\\' {
                    pos = (pos + 2).min(n);
                    continue;
                }
                if bytes[pos] == b'"' {
                    pos += 1;
                    break;
                }
                pos += 1;
            }
            continue;
        }
        if ch == b'\'' {
            if let Some(rest) = text.get(pos + 1..) {
                let mut chars = rest.char_indices();
                if let Some((_, first)) = chars.next() {
                    if first == '\\' {
                        if let Some(rel_end) = rest[1..].find('\'') {
                            if rel_end <= 11 {
                                pos = pos + 1 + 1 + rel_end + 1;
                                continue;
                            }
                        }
                    } else if let Some((second_off, second)) = chars.next() {
                        if second == '\'' {
                            pos = pos + 1 + second_off + 1;
                            continue;
                        }
                    }
                }
            }
            pos += 1;
            continue;
        }

        if ch == b'{' {
            depth += 1;
        } else if ch == b'}' {
            depth -= 1;
        }
        pos += 1;
    }

    if depth == 0 && pos > start_brace_idx + 1 {
        text[start_brace_idx + 1..pos - 1].to_string()
    } else {
        text[start_brace_idx + 1..].to_string()
    }
}

fn brace_delta_outside_strings_and_comments(line: &str) -> isize {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut pos = 0usize;
    let mut delta = 0isize;

    while pos < n {
        let ch = bytes[pos];
        if ch == b'/' && pos + 1 < n && bytes[pos + 1] == b'/' {
            break;
        }
        if ch == b'"' {
            pos += 1;
            while pos < n {
                if bytes[pos] == b'\\' {
                    pos = (pos + 2).min(n);
                    continue;
                }
                if bytes[pos] == b'"' {
                    pos += 1;
                    break;
                }
                pos += 1;
            }
            continue;
        }
        if ch == b'{' {
            delta += 1;
        } else if ch == b'}' {
            delta -= 1;
        }
        pos += 1;
    }

    delta
}

/// Extract top-level variant names of a Rust `enum <enum_name> { ... }`.
pub fn parse_rust_enum_variants(src: &str, enum_name: &str) -> Vec<String> {
    let pattern = format!(r"\b(?:pub\s+)?enum\s+{}\s*\{{", regex::escape(enum_name));
    let Ok(re) = Regex::new(&pattern) else {
        return Vec::new();
    };
    let Some(m) = re.find(src) else {
        return Vec::new();
    };
    let body = extract_rust_brace_block(src, m.end() - 1);

    static VARIANT_RE: OnceLock<Regex> = OnceLock::new();
    let variant_re =
        VARIANT_RE.get_or_init(|| Regex::new(r"^([A-Z][A-Za-z0-9_]*)\b").expect("variant regex"));

    let mut variants = Vec::new();
    let mut depth = 0isize;
    for line in body.lines() {
        let stripped = line.trim();
        if depth == 0
            && !stripped.is_empty()
            && !stripped.starts_with("//")
            && !stripped.starts_with('#')
        {
            if let Some(caps) = variant_re.captures(stripped) {
                variants.push(caps[1].to_string());
            }
        }
        depth += brace_delta_outside_strings_and_comments(stripped);
        if depth < 0 {
            depth = 0;
        }
    }
    variants
}

/// Parse `enum Commands` from `src/main.rs` into CLI subcommand descriptors.
pub fn parse_cli_commands(main_rs: &str) -> Vec<CliCommandInfo> {
    let prod = strip_rust_test_module(main_rs);
    static ENUM_RE: OnceLock<Regex> = OnceLock::new();
    static VARIANT_RE: OnceLock<Regex> = OnceLock::new();
    let enum_re =
        ENUM_RE.get_or_init(|| Regex::new(r"\benum\s+Commands\s*\{").expect("Commands enum regex"));
    let variant_re =
        VARIANT_RE.get_or_init(|| Regex::new(r"^([A-Z][A-Za-z0-9_]*)\b").expect("variant regex"));

    let Some(m) = enum_re.find(prod) else {
        return Vec::new();
    };
    let body = extract_rust_brace_block(prod, m.end() - 1);

    let mut commands = Vec::new();
    let mut doc_lines: Vec<String> = Vec::new();
    let mut depth = 0isize;

    for raw_line in body.lines() {
        let line = raw_line.trim();
        if depth == 0 {
            if let Some(rest) = line.strip_prefix("///") {
                doc_lines.push(rest.trim().to_string());
            } else if line.starts_with("#[") {
                // Attribute on command variant; keep accumulated doc lines.
            } else if line.is_empty() {
                doc_lines.clear();
            } else if line.starts_with("//") {
                // Regular comment; ignore.
            } else if let Some(caps) = variant_re.captures(line) {
                let variant = caps[1].to_string();
                let name = camel_to_kebab(&variant);
                let description = doc_lines.join(" ").trim().to_string();
                commands.push(CliCommandInfo {
                    variant,
                    name,
                    description,
                });
                doc_lines.clear();
            }
        }
        depth += brace_delta_outside_strings_and_comments(line);
        if depth < 0 {
            depth = 0;
        }
    }

    commands
}

/// Parse package `version` and sorted `[dependencies]` crate names from `Cargo.toml`.
pub fn parse_cargo_metadata(cargo_toml: &str) -> (String, Vec<String>) {
    static VER_RE: OnceLock<Regex> = OnceLock::new();
    let ver_re = VER_RE
        .get_or_init(|| Regex::new(r#"^version\s*=\s*"([^"]+)""#).expect("cargo version regex"));

    let mut version = "0.0.0".to_string();
    let mut deps = Vec::new();
    let mut section = String::new();

    for raw_line in cargo_toml.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let header = line.split('#').next().unwrap_or("").trim();
        if header.starts_with('[') && header.ends_with(']') {
            section = header.to_string();
            continue;
        }
        if section == "[package]" {
            if let Some(caps) = ver_re.captures(line) {
                version = caps[1].to_string();
            }
        } else if section == "[dependencies]" {
            if let Some((key, _)) = line.split_once('=') {
                let crate_name = key.trim();
                if !crate_name.is_empty() && !crate_name.starts_with('#') {
                    deps.push(crate_name.to_string());
                }
            }
        }
    }

    deps.sort();
    deps.dedup();
    (version, deps)
}

fn find_fn_body(src: &str, fn_name: &str) -> Option<String> {
    let pattern = format!(r"pub fn {}\s*\([^)]*\)[^{{]*\{{", regex::escape(fn_name));
    let re = Regex::new(&pattern).ok()?;
    let m = re.find(src)?;
    Some(extract_rust_brace_block(src, m.end() - 1))
}

fn collect_capture_group_1(re: &Regex, text: &str) -> Vec<String> {
    re.captures_iter(text).map(|c| c[1].to_string()).collect()
}

fn parse_mcp_surface(repo_root: &Path) -> Result<McpSurface> {
    static NAME_RE: OnceLock<Regex> = OnceLock::new();
    static URI_RE: OnceLock<Regex> = OnceLock::new();
    static TMPL_RE: OnceLock<Regex> = OnceLock::new();
    static PROMPT_CONST_RE: OnceLock<Regex> = OnceLock::new();
    static PROMPT_NAME_CONST_RE: OnceLock<Regex> = OnceLock::new();

    let name_re =
        NAME_RE.get_or_init(|| Regex::new(r#""name"\s*:\s*"([^"]+)""#).expect("mcp name regex"));
    let uri_re =
        URI_RE.get_or_init(|| Regex::new(r#""uri"\s*:\s*"([^"]+)""#).expect("mcp uri regex"));
    let tmpl_re = TMPL_RE.get_or_init(|| {
        Regex::new(r#""uriTemplate"\s*:\s*"([^"]+)""#).expect("mcp uriTemplate regex")
    });
    let prompt_const_re = PROMPT_CONST_RE.get_or_init(|| {
        Regex::new(r#"(?m)^const\s+(PROMPT_[A-Z0-9_]+)\s*:\s*&str\s*=\s*"([^"]+)"\s*;"#)
            .expect("prompt const regex")
    });
    let prompt_name_const_re = PROMPT_NAME_CONST_RE.get_or_init(|| {
        Regex::new(r#""name"\s*:\s*(PROMPT_[A-Z0-9_]+)"#).expect("prompt name const regex")
    });

    let mcp_rs_full = read_text(&repo_root.join("src/mcp.rs"))?;
    let mcp_rs = strip_rust_test_module(&mcp_rs_full);
    let core_tools = find_fn_body(mcp_rs, "tools_list")
        .map(|body| collect_capture_group_1(name_re, &body))
        .unwrap_or_default();

    let mcp_brain_full = read_text(&repo_root.join("src/mcp_brain.rs"))?;
    let mcp_brain_rs = strip_rust_test_module(&mcp_brain_full);
    let brain_tools = find_fn_body(mcp_brain_rs, "brain_tool_definitions")
        .map(|body| collect_capture_group_1(name_re, &body))
        .unwrap_or_default();

    let res_full = read_text(&repo_root.join("src/mcp_resources.rs"))?;
    let res_rs = strip_rust_test_module(&res_full);
    let static_resources = find_fn_body(res_rs, "resources_list")
        .map(|body| collect_capture_group_1(uri_re, &body))
        .unwrap_or_default();
    let resource_templates = find_fn_body(res_rs, "resource_templates_list")
        .map(|body| collect_capture_group_1(tmpl_re, &body))
        .unwrap_or_default();

    let prompts_full = read_text(&repo_root.join("src/mcp_prompts.rs"))?;
    let prompts_rs = strip_rust_test_module(&prompts_full);
    let mut prompt_consts = BTreeMap::new();
    let mut prompt_const_order = Vec::new();
    for caps in prompt_const_re.captures_iter(prompts_rs) {
        let key = caps[1].to_string();
        let val = caps[2].to_string();
        prompt_consts.insert(key, val.clone());
        prompt_const_order.push(val);
    }
    let mut prompts = Vec::new();
    if let Some(body) = find_fn_body(prompts_rs, "prompts_list") {
        for caps in prompt_name_const_re.captures_iter(&body) {
            let const_name = &caps[1];
            prompts.push(
                prompt_consts
                    .get(const_name)
                    .cloned()
                    .unwrap_or_else(|| const_name.to_string()),
            );
        }
    }
    if prompts.is_empty() {
        prompts = prompt_const_order;
    }

    Ok(McpSurface {
        core_tools_count: core_tools.len(),
        brain_tools_count: brain_tools.len(),
        total_tools_count: core_tools.len() + brain_tools.len(),
        static_resources_count: static_resources.len(),
        resource_templates_count: resource_templates.len(),
        prompts_count: prompts.len(),
        core_tools,
        brain_tools,
        prompts,
    })
}

fn parse_proxy_models(repo_root: &Path) -> Result<ProxyInfo> {
    static ARR_RE: OnceLock<Regex> = OnceLock::new();
    static TUPLE_RE: OnceLock<Regex> = OnceLock::new();
    static EMB_RE: OnceLock<Regex> = OnceLock::new();

    let arr_re = ARR_RE.get_or_init(|| {
        Regex::new(r"(?s)let\s+virtual_models\s*=\s*\[(.*?)\];").expect("virtual_models regex")
    });
    let tuple_re = TUPLE_RE.get_or_init(|| {
        Regex::new(r#"\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*,\s*"([^"]+)"\s*,?\s*\)"#)
            .expect("proxy tuple regex")
    });
    let emb_re = EMB_RE.get_or_init(|| {
        Regex::new(r#"DEFAULT_EMBEDDING_MODEL\s*:\s*&str\s*=\s*"([^"]+)""#)
            .expect("embedding model regex")
    });

    let proxy_full = read_text(&repo_root.join("src/bridge/proxy.rs"))?;
    let proxy_rs = strip_rust_test_module(&proxy_full);

    let mut models = Vec::new();
    if let Some(body) = find_fn_body(proxy_rs, "list_proxy_models") {
        if let Some(caps) = arr_re.captures(&body) {
            for t in tuple_re.captures_iter(&caps[1]) {
                models.push(ProxyModelInfo {
                    id: t[1].to_string(),
                    mode: t[2].to_string(),
                    description: t[3].to_string(),
                });
            }
        }
    }

    let embedding_model = emb_re
        .captures(proxy_rs)
        .map(|c| c[1].to_string())
        .unwrap_or_else(|| "panyaforge-local-hash-256".to_string());

    Ok(ProxyInfo {
        virtual_models_count: models.len(),
        virtual_models: models,
        embedding_model,
    })
}

fn parse_install_clients(repo_root: &Path) -> Result<ClientsInfo> {
    static CLIENT_ID_RE: OnceLock<Regex> = OnceLock::new();
    static NAME_RE: OnceLock<Regex> = OnceLock::new();

    let client_id_re = CLIENT_ID_RE
        .get_or_init(|| Regex::new(r#"\bclient_id\s*:\s*"([^"]+)""#).expect("client_id regex"));
    let name_re =
        NAME_RE.get_or_init(|| Regex::new(r#"\bname\s*:\s*"([^"]+)""#).expect("client name regex"));

    let inst_full = read_text(&repo_root.join("src/install.rs"))?;
    let inst_rs = strip_rust_test_module(&inst_full);

    let auto_connect_ids = find_fn_body(inst_rs, "detect_all_mcp_clients")
        .map(|body| collect_capture_group_1(client_id_re, &body))
        .unwrap_or_default();

    let (config_ids, config_names) = find_fn_body(inst_rs, "generate_mcp_client_configs")
        .map(|body| {
            (
                collect_capture_group_1(client_id_re, &body),
                collect_capture_group_1(name_re, &body),
            )
        })
        .unwrap_or_default();

    let auto_connect_labels = auto_connect_ids.iter().map(|c| client_label(c)).collect();

    Ok(ClientsInfo {
        auto_connect_count: auto_connect_ids.len(),
        auto_connect_ids,
        auto_connect_labels,
        config_count: config_ids.len(),
        config_ids,
        config_names,
    })
}

fn parse_types_foundry(repo_root: &Path) -> Result<FoundryInfo> {
    let types_full = read_text(&repo_root.join("src/types.rs"))?;
    let types_rs = strip_rust_test_module(&types_full);

    let snake_list = |enum_name: &str| -> Vec<String> {
        parse_rust_enum_variants(types_rs, enum_name)
            .into_iter()
            .map(|v| camel_to_snake(&v))
            .collect()
    };

    let paradigms = snake_list("FinetuneParadigm");
    let methods = snake_list("FinetuneMethod");
    let backends: Vec<String> = snake_list("FinetuneBackend")
        .into_iter()
        .map(|b| {
            if b == "deep_speed" {
                "deepspeed".to_string()
            } else {
                b
            }
        })
        .collect();
    let deploy_engines: Vec<String> = snake_list("DeployEngine")
        .into_iter()
        .map(|e| {
            if e == "open_vino" {
                "openvino".to_string()
            } else {
                e
            }
        })
        .collect();

    let method_labels = methods.iter().map(|m| method_label(m)).collect();
    let backend_labels = backends.iter().map(|b| backend_label(b)).collect();
    let deploy_engine_labels = deploy_engines.iter().map(|e| engine_label(e)).collect();

    Ok(FoundryInfo {
        paradigms_count: paradigms.len(),
        paradigms,
        methods_count: methods.len(),
        methods,
        method_labels,
        backends_count: backends.len(),
        backends,
        backend_labels,
        deploy_engines_count: deploy_engines.len(),
        deploy_engines,
        deploy_engine_labels,
    })
}

fn parse_http_routes_count(repo_root: &Path) -> Result<usize> {
    static ROUTE_RE: OnceLock<Regex> = OnceLock::new();
    let route_re =
        ROUTE_RE.get_or_init(|| Regex::new(r#"\.route\(\s*"[^"]+""#).expect("route regex"));

    let mut route_files = Vec::new();
    let server_dir = repo_root.join("src/server");
    if server_dir.is_dir() {
        for entry in fs::read_dir(&server_dir)
            .with_context(|| format!("failed to read {}", server_dir.display()))?
        {
            let path = entry?.path();
            if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("rs") {
                route_files.push(path);
            }
        }
        route_files.sort();
    }
    let mcp_http = repo_root.join("src/mcp_http.rs");
    if mcp_http.is_file() {
        route_files.push(mcp_http);
    }

    let mut total = 0usize;
    for path in route_files {
        let content = read_text(&path)?;
        let prod = strip_rust_test_module(&content);
        total += route_re.find_iter(prod).count();
    }
    Ok(total)
}

fn parse_crosslingual_groups(repo_root: &Path) -> Result<usize> {
    static GROUP_RE: OnceLock<Regex> = OnceLock::new();
    let group_re =
        GROUP_RE.get_or_init(|| Regex::new(r"(?m)^\s*ConceptGroup\s*\{").expect("group regex"));

    let xl_path = repo_root.join("src/rag/crosslingual.rs");
    if !xl_path.is_file() {
        return Ok(0);
    }
    let content = read_text(&xl_path)?;
    let prod = strip_rust_test_module(&content);
    Ok(group_re.find_iter(prod).count())
}

fn parse_benchmark_meta(repo_root: &Path) -> Result<BenchmarkMeta> {
    let bench_path = repo_root.join("src/bridge/benchmark.rs");
    if !bench_path.is_file() {
        return Ok(BenchmarkMeta {
            architectures: Vec::new(),
            architectures_count: 0,
            categories: Vec::new(),
            categories_count: 0,
        });
    }
    let content = read_text(&bench_path)?;
    let prod = strip_rust_test_module(&content);
    let architectures = parse_rust_enum_variants(prod, "BenchmarkArchitecture");
    let categories = parse_rust_enum_variants(prod, "BenchmarkCategory");
    Ok(BenchmarkMeta {
        architectures_count: architectures.len(),
        architectures,
        categories_count: categories.len(),
        categories,
    })
}

fn title_case_stem(stem: &str) -> String {
    stem.split('_')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => {
                    let mut out = first.to_uppercase().to_string();
                    out.push_str(&chars.as_str().to_lowercase());
                    out
                }
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn parse_docs_guides(repo_root: &Path) -> Result<DocsGuides> {
    let docs_dir = repo_root.join("docs");
    if !docs_dir.is_dir() {
        return Ok(DocsGuides {
            deep_dive: Vec::new(),
            core_th: Vec::new(),
            extra: Vec::new(),
        });
    }

    let mut md_paths = Vec::new();
    for entry in
        fs::read_dir(&docs_dir).with_context(|| format!("failed to read {}", docs_dir.display()))?
    {
        let path = entry?.path();
        if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("md") {
            md_paths.push(path);
        }
    }
    md_paths.sort();

    let mut available: BTreeMap<String, String> = BTreeMap::new();
    for path in md_paths {
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if file_name.to_ascii_uppercase().contains("DRAFT") {
            continue;
        }
        let rel = format!("docs/{file_name}");
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let mut heading = title_case_stem(stem);
        let content = read_text(&path)?;
        for line in content.lines() {
            let s = line.trim();
            if let Some(rest) = s.strip_prefix("# ") {
                let candidate = rest.trim();
                if !candidate.is_empty() {
                    heading = candidate.to_string();
                    break;
                }
            }
        }
        available.insert(rel, heading);
    }

    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut deep_dive = Vec::new();
    for &(rel, th_label, en_label) in CANONICAL_DEEP_DIVE_GUIDES {
        if available.contains_key(rel) {
            seen.insert(rel.to_string());
            deep_dive.push(DocGuide {
                path: rel.to_string(),
                th: th_label.to_string(),
                en: en_label.to_string(),
            });
        }
    }

    let mut core_th = Vec::new();
    for &(rel, th_label, en_label) in CANONICAL_CORE_TH_GUIDES {
        if available.contains_key(rel) {
            seen.insert(rel.to_string());
            core_th.push(DocGuide {
                path: rel.to_string(),
                th: th_label.to_string(),
                en: en_label.to_string(),
            });
        }
    }

    let mut extra = Vec::new();
    for (rel, heading) in available {
        if !seen.contains(&rel) {
            extra.push(DocGuide {
                path: rel,
                th: heading.clone(),
                en: heading,
            });
        }
    }

    Ok(DocsGuides {
        deep_dive,
        core_th,
        extra,
    })
}

fn detect_capabilities(repo_root: &Path) -> Capabilities {
    let has_text = |rel: &str, needle: &str| -> bool {
        let p = repo_root.join(rel);
        fs::read_to_string(p).is_ok_and(|content| content.contains(needle))
    };

    Capabilities {
        pure_rust_ssr: true,
        multi_agent_workspace: repo_root.join("src/brain/workspace.rs").is_file(),
        video_skill: repo_root.join("src/brain/video_skill.rs").is_file(),
        self_updater: repo_root.join("src/updater.rs").is_file(),
        kvcache_packer: has_text("src/bridge/proxy.rs", "\"panyaforge-kvcache\""),
        concept_lineage: repo_root.join("src/graphrag/concept_lineage.rs").is_file(),
        memshift_repair: has_text("src/brain/types.rs", "enum RepairState"),
        flexamem_timeline: has_text("src/rag/budget.rs", "include_timeline"),
        abstention_gate: has_text("src/rag/retriever.rs", "calibrate_retrieval_evidence"),
        memleak_forgetting: has_text("src/brain/memory.rs", "scan_correlated_leaks_scoped"),
        secom_texttiling: has_text("src/brain/chunker.rs", "segment_session_by_topic"),
        cloud_auto_bootstrap: has_text("scripts/panyaforge_mcp.sh", "verify_sha256_file"),
        jetski_collector: has_text("src/collect/mod.rs", "jetski"),
        cursor_delta_sync: has_text("src/brain/sync_bundle.rs", "since_cursor"),
        crosslingual_bridge: repo_root.join("src/rag/crosslingual.rs").is_file(),
        temporal_time_travel: has_text("src/brain/types.rs", "valid_until"),
        self_healing_engine: repo_root.join("src/brain/heal.rs").is_file(),
        security_host_guard: has_text("src/server/mod.rs", "localhost_host_guard"),
    }
}

fn collect_unlisted_release_commits(repo_root: &Path, version: &str) -> Vec<String> {
    if KNOWN_CURATED_VERSIONS.contains(&version) {
        return Vec::new();
    }

    let Ok(tags_out) = Command::new("git")
        .args(["tag", "--sort=-v:refname", "v*"])
        .current_dir(repo_root)
        .output()
    else {
        return Vec::new();
    };
    let tags_str = String::from_utf8_lossy(&tags_out.stdout);
    let current_tag = format!("v{version}");
    let prev_tag = tags_str
        .lines()
        .map(str::trim)
        .find(|t| !t.is_empty() && *t != current_tag);

    let rev_range = match prev_tag {
        Some(tag) => format!("{tag}..HEAD"),
        None => "HEAD~15..HEAD".to_string(),
    };

    let Ok(log_out) = Command::new("git")
        .args(["log", &rev_range, "--no-merges", "--pretty=format:%s"])
        .current_dir(repo_root)
        .output()
    else {
        return Vec::new();
    };

    String::from_utf8_lossy(&log_out.stdout)
        .lines()
        .map(str::trim)
        .filter(|s| {
            !s.is_empty()
                && !s.starts_with("chore(deps)")
                && !s.starts_with("chore(release)")
                && !s.starts_with("docs(readme)")
        })
        .take(8)
        .map(ToString::to_string)
        .collect()
}

fn count_rust_source_files(repo_root: &Path) -> usize {
    let src_dir = repo_root.join("src");
    if !src_dir.is_dir() {
        return 0;
    }
    WalkDir::new(src_dir)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|entry| {
            entry.file_type().is_file()
                && entry.path().extension().and_then(|e| e.to_str()) == Some("rs")
        })
        .count()
}

fn count_rust_test_suites(repo_root: &Path) -> usize {
    let tests_dir = repo_root.join("tests");
    let Ok(entries) = fs::read_dir(tests_dir) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .filter(|entry| {
            let p = entry.path();
            p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("rs")
        })
        .count()
}

/// Introspect the PanyaForge repository at `repo_root` and return verified codebase facts.
pub fn collect_repo_facts(repo_root: &Path) -> Result<RepoFacts> {
    let cargo_toml = read_text(&repo_root.join("Cargo.toml"))?;
    let (version, rust_crates) = parse_cargo_metadata(&cargo_toml);

    let rust_source_files_count = count_rust_source_files(repo_root);
    let rust_test_suites_count = count_rust_test_suites(repo_root);

    let main_rs = read_text(&repo_root.join("src/main.rs"))?;
    let cli_commands = parse_cli_commands(&main_rs);
    let mcp = parse_mcp_surface(repo_root)?;
    let proxy = parse_proxy_models(repo_root)?;
    let clients = parse_install_clients(repo_root)?;
    let foundry = parse_types_foundry(repo_root)?;
    let http_routes_count = parse_http_routes_count(repo_root)?;
    let crosslingual_groups_count = parse_crosslingual_groups(repo_root)?;
    let benchmark = parse_benchmark_meta(repo_root)?;
    let docs_guides = parse_docs_guides(repo_root)?;
    let capabilities = detect_capabilities(repo_root);

    let docs_guides_count =
        docs_guides.deep_dive.len() + docs_guides.core_th.len() + docs_guides.extra.len();
    let unlisted_release_commits = collect_unlisted_release_commits(repo_root, &version);

    let studio = PureRustStudioInfo {
        architecture: "pure-rust-ssr".to_string(),
        js_bytes: 0,
        python_deps: 0,
        languages: vec!["en".to_string(), "th".to_string()],
        inline_svg_living_cortex: true,
    };

    Ok(RepoFacts {
        version,
        pure_rust: true,
        rust_crates_count: rust_crates.len(),
        rust_crates,
        rust_source_files_count,
        rust_test_suites_count,
        cli_commands_count: cli_commands.len(),
        cli_commands,
        mcp,
        proxy,
        clients,
        foundry,
        http_routes_count,
        crosslingual_groups_count,
        studio,
        benchmark,
        docs_guides,
        docs_guides_count,
        capabilities,
        unlisted_release_commits,
    })
}

fn render_th_whats_new(facts: &RepoFacts) -> String {
    let ver = &facts.version;
    let xl = facts.crosslingual_groups_count;
    let caps = &facts.capabilities;
    let mut lines: Vec<String> = Vec::new();

    if !KNOWN_CURATED_VERSIONS.contains(&ver.as_str()) {
        lines.push(format!("## สรุปการเปลี่ยนแปลงในรุ่น `v{ver}`"));
        lines.push(String::new());
        if !facts.unlisted_release_commits.is_empty() {
            for commit in &facts.unlisted_release_commits {
                lines.push(format!("- {commit}"));
            }
        } else {
            lines.push(format!(
                "- อัปเดตเป็นรุ่น `v{ver}` (ซิงก์อัตโนมัติจากซอร์สโค้ด Pure Rust: {} MCP Tools · {} OpenAI Proxy Models · {} CLI Commands · {} HTTP Routes)",
                facts.mcp.total_tools_count,
                facts.proxy.virtual_models_count,
                facts.cli_commands_count,
                facts.http_routes_count,
            ));
        }
        lines.push(String::new());
        lines.push("### ความสามารถสำคัญในสถาปัตยกรรม 100% Pure Rust".to_string());
        lines.push(String::new());
    } else {
        lines.push(format!(
            "## สรุปการเปลี่ยนแปลงในรุ่น `v{ver}`: 100% Pure Rust (Zero JS, Zero Python), SSR Studio และ Multi-Agent Workspace"
        ));
        lines.push(String::new());
    }

    if caps.pure_rust_ssr {
        lines.push(
            "- **สถาปัตยกรรม 100% Pure Rust (Zero JS, Zero Python) และ Pure Rust SSR Studio:** \
             ทำงานครบทุกความสามารถในไบนารี Rust ตัวเดียวโดยไม่พึ่งพา JavaScript runtime (`0 bytes JS`) หรือสคริปต์ Python \
             หน้าเว็บ Studio แสดงผลแบบ Server-Side Rendering (SSR) รองรับสองภาษา EN↔TH ครบถ้วนทั้งโหมด Simple และ Pro \
             พร้อมภาพ Living Cortex แบบ inline SVG, แผง Live Telemetry / Self-Healing และคำสั่ง `panyaforge sync-readme` สำหรับตรวจสอบความสอดคล้องของเอกสารกับซอร์สโค้ดโดยตรง"
                .to_string(),
        );
    }

    if caps.multi_agent_workspace {
        lines.push(
            "- **Multi-Agent Workspace, Subagent Tree, Ephemeral Temp Memory และ Interruptible Task Stack:** \
             บริหารจัดการการทำงานร่วมกันระหว่างเอเจนต์หลักและซับเอเจนต์แบบลำดับชั้นพร้อมตรวจจับความขัดแย้งของการครอบครองไฟล์, \
             บันทึกความจำชั่วคราวแบบแยกขอบเขตการมองเห็น (`private` / `subtree` / `shared`) ที่สามารถเลื่อนขั้นเป็นความจำถาวรได้, \
             จัดการสแต็กงานแบบขัดจังหวะและกลับมาทำต่อได้ (`start` / `checkpoint` / `interrupt` / `resume` / `complete`) \
             พร้อมตัวตรวจจับการหลุดประเด็นสองภาษา EN↔TH และแนะนำการดึงงานกลับเข้าสู่เป้าหมายหลัก (Pullback)"
                .to_string(),
        );
    }

    if caps.cloud_auto_bootstrap || caps.cursor_delta_sync {
        lines.push(
            "- **การซิงก์ความจำข้ามเครื่องและระบบติดตั้งอัตโนมัติ (Cursor Delta Sync & Auto-Bootstrap):** \
             รองรับการซิงก์ข้อมูลความจำแบบเพิ่มส่วนด้วย cursor (`POST /api/brain/sync/delta` และ MCP `panyaforge_sync_bundle`) \
             พร้อมตรวจสอบความถูกต้องด้วย SHA-256, กรองข้อมูลความลับโดยอัตโนมัติ, รวบรวมประวัติบทสนทนาจาก Antigravity/Jetski (`src/collect/mod.rs`) \
             และสคริปต์ `scripts/panyaforge_mcp.sh` สำหรับดาวน์โหลดไบนารีพร้อมยืนยัน `SHA256SUMS.txt` แบบ fail-closed"
                .to_string(),
        );
    }

    if caps.crosslingual_bridge || caps.temporal_time_travel {
        lines.push(format!(
            "- **การค้นหาข้ามภาษาไทย↔อังกฤษ ({xl} กลุ่มแนวคิด) และการสืบค้นตามช่วงเวลา (`as_of`):** \
             รองรับการค้นหาข้อมูลระหว่างภาษาไทยและภาษาอังกฤษผ่านดัชนีแนวคิด `xl:<concept>` ที่พัฒนาด้วย Rust ล้วนในระดับต่ำกว่ามิลลิวินาที, \
             ค้นหาบริการ embedding ภายในเครื่องโดยอัตโนมัติ (Ollama / LM Studio / vLLM) และตรวจสอบสถานะข้อมูล ณ จุดเวลาที่ต้องการผ่าน `valid_from`, `valid_until` และ `as_of`"
        ));
    }

    if caps.self_healing_engine {
        lines.push(
            "- **ระบบประเมินสุขภาพและบำรุงรักษาความจำอัตโนมัติ (Zero-LLM Self-Healing Engine) และประสิทธิภาพ Benchmark:** \
             คำนวณคะแนนความสมบูรณ์ของคลังความจำ `0–100` (ระดับ `A–F`), ตรวจสอบรายการที่อ้างอิงข้อมูลล้าสมัย (MemShift Repair Briefs), \
             ตรวจจับข้อมูลที่ขัดแย้งกันทั้งภาษาไทยและภาษาอังกฤษ, รวมรายการซ้ำโดยสงวนกฎหลัก บันทึกที่ปักหมุด และรายการ `Falsified`, \
             กำหนดโหมด `dry_run=true` เป็นค่าเริ่มต้น (`POST /api/brain/heal`), เร่งความเร็วชุดประเมิน 8 สถาปัตยกรรมขึ้น **3.58 เท่า** ด้วย `rayon` \
             และรองรับการอัปเดตไบนารีจาก GitHub Releases พร้อมตรวจ SHA-256 (`panyaforge update`)"
                .to_string(),
        );
    }

    lines.extend([
        String::new(),
        "<details>".to_string(),
        "<summary>รายละเอียดความสามารถจากรุ่นก่อนหน้า (<code>v0.5.0</code> ระบบบำรุงรักษาความจำ / KV-Cache / Self-Updater และ <code>v0.3.0</code> Video-to-Skill &amp; การจัดระดับทักษะ)</summary>".to_string(),
        String::new(),
        "### รุ่น `v0.5.0` (และแกนหลัก `v0.4` KV-Cache & Concept Lineage)".to_string(),
        "- **MemShift Stale Detection & Typed Repair:** ตรวจสอบบันทึกความจำที่อ้างอิงกฎหรือข้อมูลเดิมแบบ read-only และสั่งซ่อมแซมโดยระบุประเภทการเปลี่ยนแปลงอย่างชัดเจน".to_string(),
        "- **FlexA-Mem Timeline-of-Notes & Scoped Raw Expansion:** สรุปบริบทเป็นลำดับเวลาเพื่อลดการใช้โทเค็น และขยายอ่านบันทึกต้นฉบับเฉพาะรายการที่ได้รับอนุญาตในขอบเขต".to_string(),
        "- **LongMemEval Abstention Gate & EN/TH Calendar Anchoring:** งดตอบเมื่อหลักฐานไม่เพียงพอ (`[ABSTAIN_GUARD]`) และผูกคำระบุเวลาสัมพัทธ์ทั้งภาษาไทยและภาษาอังกฤษเป็นวันที่มาตรฐาน ISO โดยไม่แก้ไขข้อความต้นฉบับ".to_string(),
        "- **MemLeak Selective Forgetting & SeCom Bilingual TextTiling:** ตรวจสอบและลบข้อมูลที่อาจเชื่อมโยงต่อเนื่องจากการลบความจำ พร้อมแบ่งส่วนบทสนทนาหลายหัวข้อโดยอัตโนมัติ".to_string(),
        "- **KV-Cache-Stable Context Packer (`panyaforge-kvcache`), Concept Lineage และ Self-Updater:** จัดโครงสร้าง prefix ให้คงที่เพื่อเพิ่มประสิทธิภาพ KV-cache, บันทึกแนวทางที่พิสูจน์แล้วว่าไม่ถูกต้อง (`Falsified`) เพื่อป้องกันการทดลองซ้ำ และรองรับการอัปเดตไบนารีที่ตรวจสอบ SHA-256 ผ่าน `panyaforge update`".to_string(),
        String::new(),
        "### รุ่น `v0.3.0`: Video-to-Skill และการจัดระดับทักษะตามหลักฐานการใช้งาน".to_string(),
        "- **การสกัดขั้นตอนจากวิดีโอเป็น `SKILL.md`:** รองรับการนำเข้าจากคำบรรยาย YouTube (`--yes`), ไฟล์ SRT/WebVTT และข้อความถอดเสียง โดยจัดทำคู่มือการทำงานร่วมกับโมเดล AI ที่เชื่อมต่ออยู่ผ่าน MCP หรือโมเดลภายในเครื่องโดยไม่เขียนไฟล์ภาพดิบลงดิสก์".to_string(),
        "- **การจัดระดับทักษะ Living Cortex (`Lv.0–Lv.3`):** กักกันคำสั่งที่อาจไม่ปลอดภัยในระดับ `Lv.0`, ฉบับร่างจากแหล่งภายนอกระดับ `Lv.1` (`0.6x`), ขั้นตอนมาตรฐานที่เชื่อถือได้ระดับ `Lv.2` (`1.0x`) และระดับ `Lv.3` ที่ผ่านการตรวจสอบจากการใช้งานจริงผ่านสถานะ `✓ Worked` / `✗ Outdated`".to_string(),
        String::new(),
        "</details>".to_string(),
    ]);

    lines.join("\n")
}

fn render_en_whats_new(facts: &RepoFacts) -> String {
    let ver = &facts.version;
    let xl = facts.crosslingual_groups_count;
    let caps = &facts.capabilities;
    let mut lines: Vec<String> = Vec::new();

    if !KNOWN_CURATED_VERSIONS.contains(&ver.as_str()) {
        lines.push(format!("## Release Summary (`v{ver}`)"));
        lines.push(String::new());
        if !facts.unlisted_release_commits.is_empty() {
            for commit in &facts.unlisted_release_commits {
                lines.push(format!("- {commit}"));
            }
        } else {
            lines.push(format!(
                "- Updated to `v{ver}` (auto-synced from Pure Rust source: {} MCP Tools · {} OpenAI Proxy Models · {} CLI Commands · {} HTTP Routes).",
                facts.mcp.total_tools_count,
                facts.proxy.virtual_models_count,
                facts.cli_commands_count,
                facts.http_routes_count,
            ));
        }
        lines.push(String::new());
        lines.push("### Core 100% Pure Rust Highlights".to_string());
        lines.push(String::new());
    } else {
        lines.push(format!(
            "## Release Summary (`v{ver}`): 100% Pure Rust (Zero JS, Zero Python), SSR Studio & Multi-Agent Workspace"
        ));
        lines.push(String::new());
    }

    if caps.pure_rust_ssr {
        lines.push(
            "- **100% Pure Rust (Zero JS, Zero Python) & Pure Rust SSR Studio:** \
             Delivered as a single self-contained Rust binary with zero JavaScript runtime (`0 bytes JS`) and zero Python dependencies. \
             Includes a bilingual EN↔TH Server-Side Rendered (SSR) Studio interface (Simple and Pro modes), an inline SVG Living Cortex visualization, \
             Live Telemetry & Self-Healing controls, and native `panyaforge sync-readme` documentation verification."
                .to_string(),
        );
    }

    if caps.multi_agent_workspace {
        lines.push(
            "- **Multi-Agent Workspace, Subagent Tree, Ephemeral Temp Memory & Interruptible Task Stack:** \
             Coordinate parent agents and nested subagents with deterministic file-ownership conflict detection, \
             visibility-scoped ephemeral scratchpad memory (`private` / `subtree` / `shared`) with promotion to permanent memory, \
             an interruptible LIFO task stack (`start` / `checkpoint` / `interrupt` / `resume` / `complete`), \
             and bilingual EN↔TH off-topic drift detection with structured pullback guidance."
                .to_string(),
        );
    }

    if caps.cloud_auto_bootstrap || caps.cursor_delta_sync {
        lines.push(
            "- **Multi-Machine Memory Synchronization & Verified Bootstrap (Cursor Delta Sync):** \
             Incremental cursor-based synchronization (`POST /api/brain/sync/delta` and MCP `panyaforge_sync_bundle`) \
             with SHA-256 integrity verification, automatic secret redaction, Antigravity/Jetski transcript ingestion (`src/collect/mod.rs`), \
             and fail-closed binary bootstrapping (`scripts/panyaforge_mcp.sh` verified against `SHA256SUMS.txt`)."
                .to_string(),
        );
    }

    if caps.crosslingual_bridge || caps.temporal_time_travel {
        lines.push(format!(
            "- **EN↔TH Cross-Lingual Retrieval ({xl} Concept Groups) & Bi-Temporal Queries (`as_of`):** \
             Sub-millisecond pure-Rust `xl:<concept>` concept indexing, loopback-only local embedding discovery (Ollama, LM Studio, vLLM), \
             and point-in-time historical retrieval via `valid_from`, `valid_until`, and `as_of`."
        ));
    }

    if caps.self_healing_engine {
        lines.push(
            "- **Deterministic Health Audit, Self-Healing Engine (Zero-LLM) & Parallel Benchmark:** \
             Deterministic `0–100` integrity score (`A–F` grade), MemShift stale-dependency repair briefs, bilingual EN/TH contradiction detection, \
             near-duplicate compaction preserving standing rules, pinned records, and `Falsified` records, read-only `dry_run=true` audits by default (`POST /api/brain/heal`), \
             **3.58x** faster 8-architecture reference benchmarks via deterministic `rayon` execution, and SHA-256-verified self-updates (`panyaforge update`)."
                .to_string(),
        );
    }

    lines.extend([
        String::new(),
        "<details>".to_string(),
        "<summary>Earlier release milestones (<code>v0.5.0</code> Memory Maintenance / KV-Cache / Self-Updater and <code>v0.3.0</code> Video-to-Skill &amp; Skill Tiers)</summary>".to_string(),
        String::new(),
        "### `v0.5.0` (with `v0.4` KV-Cache & Concept Lineage Core)".to_string(),
        "- **MemShift Stale Detection & Typed Repair:** Read-only dependency drift detection with cycle-safe cascade invalidation and explicit typed repair.".to_string(),
        "- **FlexA-Mem Timeline-of-Notes & Scoped Raw Expansion:** Compact chronological headers in KV-cache-stable Stratum 1 with fail-closed scoped expansion into Stratum 2.".to_string(),
        "- **LongMemEval Abstention Gate & EN/TH Calendar Anchoring:** Calibrated abstention (`[ABSTAIN_GUARD]`) when supporting evidence is insufficient, paired with non-destructive EN/TH relative-date ISO anchoring.".to_string(),
        "- **MemLeak Selective Forgetting & SeCom Bilingual TextTiling:** Correlated leak scanning across derived, summary, and overlap channels, plus automatic multi-topic conversation segmentation.".to_string(),
        "- **KV-Cache-Stable Context Packer (`panyaforge-kvcache`), Concept Lineage & Self-Updater:** Prefix-stable context strata, `Falsified` records to avoid repeating disproven approaches, and SHA-256-verified updates via `panyaforge update`.".to_string(),
        String::new(),
        "### `v0.3.0`: Video-to-Skill & Evidence-Gated Skill Tiers".to_string(),
        "- **Zero-Image-Disk Video Distillation:** Convert YouTube captions (`--yes`), SRT/WebVTT subtitles, and transcripts into `SKILL.md` procedures using a connected MCP or local AI model without writing raw image frames to disk.".to_string(),
        "- **Evidence-Gated Skill Tiers (`Lv.0–Lv.3`):** Quarantined safety tier (`Lv.0`), unverified external draft (`Lv.1`, `0.6x`), trusted procedure (`Lv.2`, `1.0x`), and execution-verified tier (`Lv.3`) updated via `✓ Worked` / `✗ Outdated` feedback.".to_string(),
        String::new(),
        "</details>".to_string(),
    ]);

    lines.join("\n")
}

fn render_cli_section(facts: &RepoFacts, lang: &str) -> String {
    let count = facts.cli_commands_count;
    let mut lines: Vec<String> = if lang == "th" {
        vec![
            "```bash".to_string(),
            "panyaforge                               # เปิด PanyaForge Pure Rust SSR Studio พร้อม MCP (/mcp) และ OpenAI API (/v1)".to_string(),
            "panyaforge install --all-clients         # เชื่อมต่อเซิร์ฟเวอร์ MCP กับแอปพลิเคชัน AI ที่ตรวจพบในเครื่อง".to_string(),
            "panyaforge collect                       # รวบรวมประวัติบทสนทนาจาก Claude / Codex / Cursor / Gemini / Antigravity".to_string(),
            "panyaforge search \"docker compose\"       # ค้นหาข้ามบทสนทนา บันทึก และซอร์สโค้ด".to_string(),
            "panyaforge rag query \"ราคาล่าสุด\" --mode hybrid   # สืบค้นแบบ Hybrid RAG, GraphRAG และข้ามภาษา EN↔TH".to_string(),
            "panyaforge doctor                        # ตรวจสอบความพร้อมของระบบและสถานะการเชื่อมต่อทั้งหมด".to_string(),
            "panyaforge sync-readme --check           # ตรวจสอบว่าเอกสาร README สอดคล้องกับซอร์สโค้ดปัจจุบัน".to_string(),
            "panyaforge update --check                # ตรวจสอบหรืออัปเดตจาก GitHub Releases ล่าสุด (ยืนยัน SHA-256)".to_string(),
            "```".to_string(),
            String::new(),
            "<details>".to_string(),
            format!("<summary>รายการคำสั่ง CLI ทั้งหมด {count} คำสั่ง (ซิงก์อัตโนมัติจาก <code>src/main.rs</code>)</summary>"),
            String::new(),
            "| คำสั่ง | คำอธิบาย |".to_string(),
            "| --- | --- |".to_string(),
        ]
    } else {
        vec![
            "```bash".to_string(),
            "panyaforge                               # Launch Pure Rust SSR Studio, MCP (/mcp), and OpenAI API (/v1)".to_string(),
            "panyaforge install --all-clients         # Configure MCP for all detected local AI clients".to_string(),
            "panyaforge collect                       # Ingest local AI transcripts (Claude, Codex, Cursor, Gemini, Antigravity)".to_string(),
            "panyaforge search \"docker compose\"       # Search across conversations, notes, and code".to_string(),
            "panyaforge rag query \"latest pricing\" --mode hybrid  # Hybrid RAG, GraphRAG, and EN↔TH retrieval".to_string(),
            "panyaforge doctor                        # Inspect environment health and MCP/API connectivity".to_string(),
            "panyaforge sync-readme --check           # Verify README files match live Rust source code".to_string(),
            "panyaforge update --check                # Check for or install SHA-256-verified GitHub Releases".to_string(),
            "```".to_string(),
            String::new(),
            "<details>".to_string(),
            format!("<summary>Complete reference of all {count} CLI subcommands (auto-synced from <code>src/main.rs</code>)</summary>"),
            String::new(),
            "| Command | Description |".to_string(),
            "| --- | --- |".to_string(),
        ]
    };

    for cmd in &facts.cli_commands {
        let desc = cmd.description.replace('|', "\\|");
        lines.push(format!("| `panyaforge {}` | {desc} |", cmd.name));
    }
    lines.push(String::new());
    lines.push("</details>".to_string());
    lines.join("\n")
}

fn render_tech_specs(facts: &RepoFacts, lang: &str) -> String {
    let ver = &facts.version;
    let mcp = &facts.mcp;
    let proxy = &facts.proxy;
    let clients = &facts.clients;
    let foundry = &facts.foundry;
    let xl = facts.crosslingual_groups_count;
    let routes = facts.http_routes_count;
    let cmds_count = facts.cli_commands_count;
    let src_files = facts.rust_source_files_count;
    let test_suites = facts.rust_test_suites_count;
    let crates = facts.rust_crates_count;
    let guides_count = facts.docs_guides_count;
    let guides = &facts.docs_guides;

    let proxy_ids = proxy
        .virtual_models
        .iter()
        .map(|m| format!("`{}`", m.id))
        .collect::<Vec<_>>()
        .join(", ");
    let engine_list = foundry.deploy_engine_labels.join(", ");
    let method_list = foundry.method_labels.join(", ");
    let backend_list = foundry.backend_labels.join(", ");
    let client_auto = clients.auto_connect_labels.join(", ");

    if lang == "th" {
        let mut lines = vec![
            "<details>".to_string(),
            format!(
                "<summary>สำหรับนักพัฒนาและรายละเอียดเชิงเทคนิค (<code>v{ver}</code> · 100% Pure Rust · {} MCP Tools · {} OpenAI Models · {} Fine-Tuning · {} Serving Engines · คู่มือ {guides_count} ฉบับ)</summary>",
                mcp.total_tools_count,
                proxy.virtual_models_count,
                foundry.paradigms_count,
                foundry.deploy_engines_count,
            ),
            String::new(),
            "### ข้อมูลจำเพาะจากซอร์สโค้ดปัจจุบัน (ซิงก์อัตโนมัติด้วย Rust ล้วน)".to_string(),
            String::new(),
            "| รายการ | ข้อมูลที่ตรวจสอบจากซอร์สโค้ด |".to_string(),
            "| --- | --- |".to_string(),
            format!(
                "| **เวอร์ชันและสแตกเทคโนโลยี** | `v{ver}` (`Cargo.toml` · **100% Pure Rust: Zero JS, Zero Python** · {src_files} ไฟล์ซอร์ส · {crates} Rust runtime crates) |"
            ),
            "| **Pure Rust SSR Studio** | **0 bytes JS** · Server-Side Rendering สองภาษา EN↔TH (โหมด Simple/Pro) · ภาพ **Living Cortex แบบ inline SVG** |".to_string(),
            "| **Multi-Agent Workspace** | **Subagent Tree & File Ownership** · Ephemeral Temp Memory (`private` / `subtree` / `shared`) · **Interruptible LIFO Task Stack** + ตัวตรวจจับการหลุดประเด็น EN↔TH (Pullback) |".to_string(),
            format!(
                "| **MCP Surface** | **{} Tools** ({} core + {} brain) · **{} Static Resources** (+{} URI Templates) · **{} Prompts** |",
                mcp.total_tools_count,
                mcp.core_tools_count,
                mcp.brain_tools_count,
                mcp.static_resources_count,
                mcp.resource_templates_count,
                mcp.prompts_count,
            ),
            format!(
                "| **OpenAI-Compatible Proxy** | **{} Virtual Models** ({proxy_ids}) + `{}` |",
                proxy.virtual_models_count, proxy.embedding_model,
            ),
            format!(
                "| **AI Clients ที่รองรับ** | **{} ไคลเอนต์แบบเชื่อมต่ออัตโนมัติ** ({client_auto}) · **{} ไคลเอนต์ผ่าน `mcp-config`** |",
                clients.auto_connect_count, clients.config_count,
            ),
            format!(
                "| **CLI & HTTP API** | **{cmds_count} CLI Subcommands** · **{routes} HTTP/SSE/MCP Routes** |"
            ),
            format!(
                "| **Cross-Lingual Retrieval** | **{xl} กลุ่มแนวคิด EN↔TH** (`xl:<concept>`) ใน Rust ล้วนระดับต่ำกว่ามิลลิวินาที |"
            ),
            format!(
                "| **Model Foundry** | **{} Fine-Tuning Paradigms** ({method_list} · {} Backends: {backend_list}) · **{} Serving Engines** ({engine_list}) |",
                foundry.paradigms_count, foundry.backends_count, foundry.deploy_engines_count,
            ),
            format!(
                "| **ชุดทดสอบอัตโนมัติ** | **{test_suites} Rust Integration Suites** (`tests/*.rs`) + Unit Tests ครบทุกโมดูลใน Rust ล้วน |"
            ),
            String::new(),
            "### ภาพรวมสถาปัตยกรรมภายในไบนารี Rust".to_string(),
            "- **Second Brain & Neuro-Hippocampal GraphRAG:** Bipartite Dual-Graph + Synonymy, Recognition Memory, Dual-Seeded PPR, Bi-Temporal `valid_from`/`valid_until`/`as_of` Time-Travel, Hebbian Plasticity (LTP/LTD + Ebbinghaus decay), Wave-2 Inhibitory PPR, Prospective Prefetch, Deterministic Citation Verifier และ AST Code Impact".to_string(),
            format!(
                "- **Memory Maintenance, Multi-Agent Workspace & Self-Healing:** KV-Cache-Stable Stratified Packer (`panyaforge-kvcache`), Surprise-Gated Memory & Concept Lineage (`Falsified` records), MemShift Stale Repair, FlexA-Mem Timeline/Expansion, LongMemEval Calibrated Abstention + EN/TH Calendar Anchoring, MemLeak Correlation Forgetting, SeCom Bilingual TextTiling, Cursor Delta Sync, {xl} EN↔TH Concept Groups, Multi-Agent Workspace (Subagent Tree, Ephemeral Temp Memory, Interruptible Task Stack & Off-Topic Pullback) และ Zero-LLM Deterministic Self-Healing Engine"
            ),
            "- **Pure Rust SSR Studio & Model Foundry:** หน้าเว็บ SSR สองภาษา EN↔TH (`0 bytes JS`) พร้อม Living Cortex แบบ inline SVG, การสังเคราะห์ชุดข้อมูล 6 แนวทางจากคลังความจำ, การประเมินผลด้วย RAGAS, การดาวน์โหลดโมเดลจาก HuggingFace พร้อมตรวจสอบ SHA-256 และตัวรันงานเทรน/เสิร์ฟแบบเนทีฟใน Rust".to_string(),
            String::new(),
            format!("### เอกสารคู่มือเชิงเทคนิคทั้งหมด ({guides_count} ฉบับ)"),
        ];

        for g in &guides.deep_dive {
            lines.push(format!("- [{}]({})", g.th, g.path));
        }
        if !guides.core_th.is_empty() {
            let th_links = guides
                .core_th
                .iter()
                .map(|g| format!("[{}]({})", g.th, g.path))
                .collect::<Vec<_>>()
                .join(" · ");
            lines.push(format!("- **คู่มือภาษาไทย:** {th_links}"));
        }
        for g in &guides.extra {
            lines.push(format!("- [{}]({})", g.th, g.path));
        }

        lines.extend([
            String::new(),
            "### การทดสอบและการตรวจสอบความสอดคล้องของเอกสาร".to_string(),
            "```bash".to_string(),
            "cargo clippy --all-targets -- -D warnings".to_string(),
            "cargo test --all-targets".to_string(),
            "panyaforge sync-readme --check   # ตรวจสอบว่าเอกสาร README สอดคล้องกับซอร์สโค้ดปัจจุบัน"
                .to_string(),
            "```".to_string(),
            String::new(),
            "### ความเข้ากันได้ย้อนหลัง (Backward Compatibility)".to_string(),
            "PanyaForge รองรับความเข้ากันได้ย้อนหลังกับโฟลเดอร์จัดเก็บข้อมูลเดิม `~/.data-factory` และ `~/.noseknows`, ตัวแปรสภาพแวดล้อม `DATA_FACTORY_HOME` และ `NOSEKNOWS_HOME` รวมถึงชื่อเครื่องมือ MCP `factory_*` เดิมโดยอัตโนมัติ"
                .to_string(),
            String::new(),
            "</details>".to_string(),
        ]);

        return lines.join("\n");
    }

    let all_guides_links = guides
        .deep_dive
        .iter()
        .chain(guides.core_th.iter())
        .chain(guides.extra.iter())
        .map(|g| format!("[{}]({})", g.en, g.path))
        .collect::<Vec<_>>()
        .join(" · ");

    let lines = vec![
        "<details>".to_string(),
        format!(
            "<summary>Technical Specifications &amp; Documentation ({guides_count} Guides · <code>v{ver}</code> · 100% Pure Rust · {} MCP Tools · {} OpenAI Models · {} Fine-Tuning · {} Serving Engines)</summary>",
            mcp.total_tools_count,
            proxy.virtual_models_count,
            foundry.paradigms_count,
            foundry.deploy_engines_count,
        ),
        String::new(),
        "### Codebase Inventory (Auto-Synced from Pure Rust Source)".to_string(),
        String::new(),
        "| Component | Verified Value |".to_string(),
        "| --- | --- |".to_string(),
        format!(
            "| **Version & Stack** | `v{ver}` (`Cargo.toml` · **100% Pure Rust: Zero JS, Zero Python** · {src_files} Rust source files · {crates} runtime crates) |"
        ),
        "| **Pure Rust SSR Studio** | **0 bytes JS** · Bilingual EN↔TH Server-Side Rendering (Simple/Pro modes) · **Inline SVG Living Cortex** |".to_string(),
        "| **Multi-Agent Workspace** | **Subagent Tree & File Ownership** · Ephemeral Temp Memory (`private` / `subtree` / `shared`) · **Interruptible LIFO Task Stack** + Bilingual EN↔TH Off-Topic Pullback |".to_string(),
        format!(
            "| **MCP Surface** | **{} Tools** ({} core + {} brain) · **{} Static Resources** (+{} URI Templates) · **{} Prompts** |",
            mcp.total_tools_count,
            mcp.core_tools_count,
            mcp.brain_tools_count,
            mcp.static_resources_count,
            mcp.resource_templates_count,
            mcp.prompts_count,
        ),
        format!(
            "| **OpenAI-Compatible Proxy** | **{} Virtual Models** ({proxy_ids}) + `{}` |",
            proxy.virtual_models_count, proxy.embedding_model,
        ),
        format!(
            "| **Supported AI Clients** | **{} auto-configured** ({client_auto}) · **{} via `mcp-config`** |",
            clients.auto_connect_count, clients.config_count,
        ),
        format!(
            "| **CLI & HTTP API** | **{cmds_count} CLI Subcommands** · **{routes} HTTP/SSE/MCP Routes** |"
        ),
        format!(
            "| **Cross-Lingual Retrieval** | **{xl} EN↔TH Concept Groups** (`xl:<concept>`) in sub-millisecond pure Rust |"
        ),
        format!(
            "| **Model Foundry** | **{} Fine-Tuning Paradigms** ({method_list} · {} Backends: {backend_list}) · **{} Serving Engines** ({engine_list}) |",
            foundry.paradigms_count, foundry.backends_count, foundry.deploy_engines_count,
        ),
        format!(
            "| **Automated Verification** | **{test_suites} Rust Integration Suites** (`tests/*.rs`) + native Rust unit tests |"
        ),
        String::new(),
        "- **Architecture:** 100% Pure Rust Neuro-Hippocampal Dual-Graph + Synonymy, Recognition Memory, Dual-Seeded PPR, Bi-Temporal `valid_from`/`valid_until`/`as_of` Time-Travel, Hebbian Plasticity (LTP/LTD + Ebbinghaus decay), Wave-2 Inhibitory PPR, Prospective Prefetch, Deterministic Citation Verifier, AST Code Impact, KV-Cache-Stable Stratified Packer (`panyaforge-kvcache`), Surprise-Gated Memory & Concept Lineage (`Falsified` records), MemShift Stale Repair, FlexA-Mem Timeline/Expansion, LongMemEval Calibrated Abstention + EN/TH Calendar Anchoring, MemLeak Selective Forgetting, SeCom Bilingual TextTiling, Cursor Delta Sync, Multi-Agent Workspace (Subagent Tree, Ephemeral Temp Memory, Interruptible Task Stack & Off-Topic Pullback), Pure Rust SSR Studio (`0 bytes JS`, EN↔TH, inline SVG Living Cortex), and Deterministic Self-Healing Engine.".to_string(),
        format!("- **Guides ({guides_count} total):** {all_guides_links}"),
        "- **Verification & README Sync:** Run `cargo clippy --all-targets -- -D warnings`, `cargo test --all-targets`, and `panyaforge sync-readme --check`.".to_string(),
        "- **Backward Compatibility:** Preserves full data compatibility with existing `~/.data-factory` and `~/.noseknows` stores, `DATA_FACTORY_HOME` and `NOSEKNOWS_HOME` environment variables, and legacy `factory_*` MCP aliases.".to_string(),
        String::new(),
        "</details>".to_string(),
    ];

    lines.join("\n")
}

/// Replace an `<!-- AUTO:<marker>:START --> ... <!-- AUTO:<marker>:END -->` block.
///
/// Fails closed if the marker pair is missing, duplicated, or malformed.
pub fn replace_marker_block(content: &str, marker: &str, body: &str) -> Result<String> {
    let start_tag = format!("<!-- AUTO:{marker}:START -->");
    let end_tag = format!("<!-- AUTO:{marker}:END -->");

    let starts: Vec<usize> = content.match_indices(&start_tag).map(|(i, _)| i).collect();
    let ends: Vec<usize> = content.match_indices(&end_tag).map(|(i, _)| i).collect();

    if starts.len() != 1 || ends.len() != 1 {
        bail!(
            "Expected exactly 1 marker pair for AUTO:{marker}, found {} start tag(s) and {} end tag(s)",
            starts.len(),
            ends.len()
        );
    }

    let start_idx = starts[0];
    let end_idx = ends[0];
    if end_idx < start_idx + start_tag.len() {
        bail!("Malformed marker pair for AUTO:{marker}: end tag precedes start tag");
    }

    let mut out = String::with_capacity(content.len() + body.len());
    out.push_str(&content[..start_idx]);
    out.push_str(&start_tag);
    out.push('\n');
    out.push_str(body.trim_end());
    out.push('\n');
    out.push_str(&end_tag);
    out.push_str(&content[end_idx + end_tag.len()..]);
    Ok(out)
}

/// Build all required auto-managed README sections for `"th"` or `"en"`.
pub fn build_sections(facts: &RepoFacts, lang: &str) -> BTreeMap<&'static str, String> {
    let mut sections = BTreeMap::new();
    if lang == "th" {
        sections.insert("WHATS_NEW", render_th_whats_new(facts));
        sections.insert("CLI_COMMANDS", render_cli_section(facts, "th"));
        sections.insert("TECH_SPECS", render_tech_specs(facts, "th"));
    } else {
        sections.insert("WHATS_NEW", render_en_whats_new(facts));
        sections.insert("CLI_COMMANDS", render_cli_section(facts, "en"));
        sections.insert("TECH_SPECS", render_tech_specs(facts, "en"));
    }
    sections
}

/// Apply all `REQUIRED_MARKERS` replacements to a README document.
pub fn render_document(content: &str, sections: &BTreeMap<&'static str, String>) -> Result<String> {
    let mut updated = content.to_string();
    for marker in REQUIRED_MARKERS {
        let body = sections
            .get(marker)
            .ok_or_else(|| anyhow!("Missing rendered section for marker AUTO:{marker}"))?;
        updated = replace_marker_block(&updated, marker, body)?;
    }
    Ok(updated)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DiffOp {
    Equal,
    Delete,
    Insert,
}

/// Generate a readable unified diff between `original` and `rendered` without external crates.
fn unified_diff(from_label: &str, to_label: &str, original: &str, rendered: &str) -> String {
    if original == rendered {
        return String::new();
    }

    let old_lines: Vec<&str> = original.lines().collect();
    let new_lines: Vec<&str> = rendered.lines().collect();

    // Trim shared prefix and suffix to keep the DP table tiny.
    let mut prefix = 0usize;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix + prefix < old_lines.len()
        && suffix + prefix < new_lines.len()
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let old_mid = &old_lines[prefix..old_lines.len() - suffix];
    let new_mid = &new_lines[prefix..new_lines.len() - suffix];

    let mut ops: Vec<(DiffOp, &str)> = Vec::with_capacity(old_lines.len() + new_lines.len());
    for &line in &old_lines[..prefix] {
        ops.push((DiffOp::Equal, line));
    }

    // Use LCS for normal README diffs; fall back safely if the changed middle is very large.
    if old_mid.len().saturating_mul(new_mid.len()) <= 4_000_000 {
        let m = old_mid.len();
        let n = new_mid.len();
        let mut dp = vec![vec![0u32; n + 1]; m + 1];
        for i in (0..m).rev() {
            for j in (0..n).rev() {
                dp[i][j] = if old_mid[i] == new_mid[j] {
                    dp[i + 1][j + 1] + 1
                } else {
                    dp[i + 1][j].max(dp[i][j + 1])
                };
            }
        }
        let mut i = 0usize;
        let mut j = 0usize;
        while i < m && j < n {
            if old_mid[i] == new_mid[j] {
                ops.push((DiffOp::Equal, old_mid[i]));
                i += 1;
                j += 1;
            } else if dp[i + 1][j] >= dp[i][j + 1] {
                ops.push((DiffOp::Delete, old_mid[i]));
                i += 1;
            } else {
                ops.push((DiffOp::Insert, new_mid[j]));
                j += 1;
            }
        }
        while i < m {
            ops.push((DiffOp::Delete, old_mid[i]));
            i += 1;
        }
        while j < n {
            ops.push((DiffOp::Insert, new_mid[j]));
            j += 1;
        }
    } else {
        for &line in old_mid {
            ops.push((DiffOp::Delete, line));
        }
        for &line in new_mid {
            ops.push((DiffOp::Insert, line));
        }
    }

    for &line in &old_lines[old_lines.len() - suffix..] {
        ops.push((DiffOp::Equal, line));
    }

    let context = 3usize;
    let changed_indices: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter_map(|(idx, (op, _))| (*op != DiffOp::Equal).then_some(idx))
        .collect();

    let mut out = format!("--- {from_label}\n+++ {to_label}\n");
    if changed_indices.is_empty() {
        out.push_str("@@ trailing newline difference @@\n");
        return out;
    }

    // Group nearby changes into hunks with `context` lines around them.
    let mut hunks: Vec<(usize, usize)> = Vec::new();
    for idx in changed_indices {
        let start = idx.saturating_sub(context);
        let end = (idx + context + 1).min(ops.len());
        if let Some(last) = hunks.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        hunks.push((start, end));
    }

    for (h_start, h_end) in hunks {
        let mut old_start = 1usize;
        let mut new_start = 1usize;
        for (op, _) in &ops[..h_start] {
            match op {
                DiffOp::Equal => {
                    old_start += 1;
                    new_start += 1;
                }
                DiffOp::Delete => old_start += 1,
                DiffOp::Insert => new_start += 1,
            }
        }
        let mut old_count = 0usize;
        let mut new_count = 0usize;
        for (op, _) in &ops[h_start..h_end] {
            match op {
                DiffOp::Equal => {
                    old_count += 1;
                    new_count += 1;
                }
                DiffOp::Delete => old_count += 1,
                DiffOp::Insert => new_count += 1,
            }
        }
        out.push_str(&format!(
            "@@ -{old_start},{old_count} +{new_start},{new_count} @@\n"
        ));
        for &(op, line) in &ops[h_start..h_end] {
            let prefix_ch = match op {
                DiffOp::Equal => ' ',
                DiffOp::Delete => '-',
                DiffOp::Insert => '+',
            };
            out.push(prefix_ch);
            out.push_str(line);
            out.push('\n');
        }
    }

    out
}

/// Sync or check `README.md` (Thai) and `README.en.md` (English) against live codebase facts.
///
/// Validates both files before writing so a missing marker in either README fails closed
/// without partially updating the repository.
///
/// Returns `(changed_or_drifted, diff_messages)`.
pub fn sync_readmes(repo_root: &Path, check_only: bool) -> Result<(bool, Vec<String>)> {
    let facts = collect_repo_facts(repo_root)?;
    let targets = [
        (repo_root.join("README.md"), "README.md", "th"),
        (repo_root.join("README.en.md"), "README.en.md", "en"),
    ];

    let mut pending_writes: Vec<(PathBuf, String)> = Vec::new();
    let mut diffs: Vec<String> = Vec::new();
    let mut changed = false;

    for (path, file_name, lang) in targets {
        let original = read_text(&path)?;
        let sections = build_sections(&facts, lang);
        let rendered = render_document(&original, &sections)
            .with_context(|| format!("failed to render {}", path.display()))?;
        if rendered != original {
            changed = true;
            diffs.push(unified_diff(
                &format!("a/{file_name}"),
                &format!("b/{file_name}"),
                &original,
                &rendered,
            ));
            if !check_only {
                pending_writes.push((path, rendered));
            }
        }
    }

    for (path, rendered) in pending_writes {
        fs::write(&path, rendered.as_bytes())
            .with_context(|| format!("failed to write {}", path.display()))?;
    }

    Ok((changed, diffs))
}

/// Format a concise repository status summary for `panyaforge sync-readme --status`.
pub fn format_status_summary(facts: &RepoFacts) -> String {
    let mcp = &facts.mcp;
    let proxy = &facts.proxy;
    let foundry = &facts.foundry;
    let clients = &facts.clients;
    let workspace_state = if facts.capabilities.multi_agent_workspace {
        "enabled"
    } else {
        "not detected"
    };

    [
        format!(
            "PanyaForge v{} (100% Pure Rust — Zero JS, Zero Python)",
            facts.version
        ),
        format!(
            "  Rust codebase : {} src files, {} integration suites, {} runtime crates",
            facts.rust_source_files_count, facts.rust_test_suites_count, facts.rust_crates_count
        ),
        format!(
            "  CLI & HTTP    : {} CLI commands, {} HTTP/MCP routes",
            facts.cli_commands_count, facts.http_routes_count
        ),
        format!(
            "  MCP Surface   : {} tools ({} core + {} brain), {} resources (+{} templates), {} prompts",
            mcp.total_tools_count,
            mcp.core_tools_count,
            mcp.brain_tools_count,
            mcp.static_resources_count,
            mcp.resource_templates_count,
            mcp.prompts_count
        ),
        format!(
            "  OpenAI Proxy  : {} virtual models + {}",
            proxy.virtual_models_count, proxy.embedding_model
        ),
        format!(
            "  AI Clients    : {} auto-connect, {} config-supported",
            clients.auto_connect_count, clients.config_count
        ),
        format!(
            "  Cross-Lingual : {} EN<->TH concept groups",
            facts.crosslingual_groups_count
        ),
        format!(
            "  Studio UI     : Pure Rust SSR ({} bytes JS, EN<->TH bilingual, inline SVG Living Cortex)",
            facts.studio.js_bytes
        ),
        format!(
            "  Workspace     : Multi-Agent Workspace + Subagent Tree + Temp Memory + Task Stack ({workspace_state})"
        ),
        format!(
            "  Model Foundry : {} paradigms, {} methods, {} backends, {} serving engines",
            foundry.paradigms_count,
            foundry.methods_count,
            foundry.backends_count,
            foundry.deploy_engines_count
        ),
        format!(
            "  Docs Guides   : {} guides indexed",
            facts.docs_guides_count
        ),
    ]
    .join("\n")
}

fn resolve_repo_root(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = explicit {
        return Ok(fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()));
    }
    let cwd = std::env::current_dir().context("failed to determine current working directory")?;
    for ancestor in cwd.ancestors() {
        if ancestor.join("Cargo.toml").is_file() && ancestor.join("README.md").is_file() {
            return Ok(ancestor.to_path_buf());
        }
    }
    Ok(cwd)
}

/// CLI entrypoint for `panyaforge sync-readme [--check] [--json] [--status] [--root <PATH>]`.
pub fn run_cli(check: bool, as_json: bool, status: bool, root: Option<&Path>) -> Result<()> {
    let repo_root = resolve_repo_root(root)?;
    let facts = collect_repo_facts(&repo_root)?;

    if as_json {
        println!("{}", serde_json::to_string_pretty(&facts)?);
        return Ok(());
    }

    if status {
        println!("{}", format_status_summary(&facts));
        return Ok(());
    }

    let (changed, diffs) = sync_readmes(&repo_root, check)?;
    if check {
        if changed {
            eprintln!("README.md / README.en.md are out of sync with the codebase:");
            for diff in &diffs {
                eprint!("{diff}");
            }
            eprintln!("\nRun `panyaforge sync-readme` to update them.");
            bail!(
                "README.md / README.en.md are out of sync with v{}",
                facts.version
            );
        }
        println!(
            "ok: README.md and README.en.md are up to date with v{}.",
            facts.version
        );
        return Ok(());
    }

    if changed {
        println!("Updated README files to match v{}.", facts.version);
        println!("{}", format_status_summary(&facts));
    } else {
        println!(
            "No changes needed: README.md and README.en.md already match v{}.",
            facts.version
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn write_fixture(root: &Path, rel: &str, content: &str) {
        let full = root.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create fixture parent dir");
        }
        fs::write(&full, content).expect("write fixture file");
    }

    fn build_synthetic_repo(root: &Path) {
        write_fixture(
            root,
            "Cargo.toml",
            r#"[package]
name = "panyaforge"
version = "0.6.1"
edition = "2021"

[dependencies]
anyhow = "1"
axum = "0.8"
regex = "1"
serde = { version = "1", features = ["derive"] }

[dev-dependencies]
tempfile = "3"
"#,
        );

        write_fixture(
            root,
            "src/main.rs",
            r#"enum Commands {
    /// Collect local AI transcripts
    Collect,
    /// Check or sync README files
    SyncReadme {
        /// Check only
        #[arg(long)]
        check: bool,
    },
    /// Generate a bilingual Model Card
    ModelCard {
        name: String,
    },
}

#[cfg(test)]
mod tests {
    enum Commands {
        FakeTestOnly,
    }
}
"#,
        );

        write_fixture(
            root,
            "src/mcp.rs",
            r##"pub fn tools_list() -> Value {
    json!([
        { "name": "panyaforge_status" },
        { "name": "panyaforge_search" }
    ])
}

#[cfg(test)]
mod tests {
    fn ignored() { let _ = r#""name": "test_only""#; }
}
"##,
        );

        write_fixture(
            root,
            "src/mcp_brain.rs",
            r#"pub fn brain_tool_definitions() -> Vec<Value> {
    vec![
        json!({ "name": "panyaforge_brain_remember" }),
        json!({ "name": "panyaforge_blackboard_post" }),
        json!({ "name": "panyaforge_blackboard_read" }),
    ]
}
"#,
        );

        write_fixture(
            root,
            "src/mcp_resources.rs",
            r#"pub fn resources_list() -> Value {
    json!([
        { "uri": "panyaforge://brain/status" },
        { "uri": "panyaforge://brain/workspace" }
    ])
}

pub fn resource_templates_list() -> Value {
    json!([
        { "uriTemplate": "panyaforge://brain/note/{id}" }
    ])
}
"#,
        );

        write_fixture(
            root,
            "src/mcp_prompts.rs",
            r#"const PROMPT_BRIEFING: &str = "second-brain-briefing";
const PROMPT_HANDOFF: &str = "project-handoff";

pub fn prompts_list() -> Value {
    json!([
        { "name": PROMPT_BRIEFING },
        { "name": PROMPT_HANDOFF }
    ])
}
"#,
        );

        write_fixture(
            root,
            "src/bridge/proxy.rs",
            r#"const DEFAULT_EMBEDDING_MODEL: &str = "panyaforge-local-hash-256";

pub fn list_proxy_models() -> Value {
    let virtual_models = [
        ("panyaforge-brain", "hybrid", "Brain hybrid proxy"),
        ("panyaforge-kvcache", "kv_cache", "KV-cache stable proxy"),
    ];
    json!(virtual_models)
}
"#,
        );

        write_fixture(
            root,
            "src/bridge/benchmark.rs",
            r#"pub enum BenchmarkArchitecture {
    PanyaForgeV5,
    HippoRagV2,
}

pub enum BenchmarkCategory {
    Temporal,
    CrossLingual,
}
"#,
        );

        write_fixture(
            root,
            "src/install.rs",
            r#"pub fn detect_all_mcp_clients() -> Vec<Client> {
    vec![
        Client { client_id: "claude_code".into() },
        Client { client_id: "codex".into() },
    ]
}

pub fn generate_mcp_client_configs() -> Vec<Cfg> {
    vec![
        Cfg { client_id: "claude_code".into(), name: "Claude Code".into() },
        Cfg { client_id: "codex".into(), name: "Codex".into() },
        Cfg { client_id: "vscode_copilot".into(), name: "VS Code Copilot".into() },
    ]
}
"#,
        );

        write_fixture(
            root,
            "src/types.rs",
            r#"pub enum FinetuneParadigm {
    SftChatml,
    Dpo,
}

pub enum FinetuneMethod {
    Lora,
    Qlora,
}

pub enum FinetuneBackend {
    Mlx,
    DeepSpeed,
}

pub enum DeployEngine {
    Vllm,
    OpenVino,
}
"#,
        );

        write_fixture(
            root,
            "src/server/mod.rs",
            r#"fn router() {
    let _ = localhost_host_guard();
    Router::new()
        .route("/api/health", get(h))
        .route("/api/brain/workspace", get(w));
}
"#,
        );

        write_fixture(
            root,
            "src/mcp_http.rs",
            r#"fn mcp_router() {
    Router::new().route("/mcp", post(m));
}
"#,
        );

        write_fixture(
            root,
            "src/rag/crosslingual.rs",
            r#"const GROUPS: &[ConceptGroup] = &[
    ConceptGroup { id: "auth" },
    ConceptGroup { id: "deploy" },
    ConceptGroup { id: "memory" },
];
"#,
        );

        write_fixture(
            root,
            "src/brain/workspace.rs",
            "pub struct MultiAgentWorkspace;\n",
        );
        write_fixture(root, "src/brain/heal.rs", "pub struct HealReport;\n");
        write_fixture(
            root,
            "src/brain/sync_bundle.rs",
            "pub fn delta(since_cursor: Option<&str>) {}\n",
        );
        write_fixture(
            root,
            "src/brain/types.rs",
            "pub enum RepairState { Clean }\npub struct Note { pub valid_until: Option<String> }\n",
        );
        write_fixture(root, "tests/integration_a.rs", "#[test] fn ok() {}\n");
        write_fixture(root, "tests/integration_b.rs", "#[test] fn ok() {}\n");
        write_fixture(root, "docs/ARCHITECTURE.md", "# System Architecture\n");
        write_fixture(root, "docs/brain.md", "# Second Brain\n");
        write_fixture(root, "docs/CUSTOM_GUIDE.md", "# Custom Pure Rust Guide\n");
        write_fixture(
            root,
            "docs/LAUNCH_DRAFT.md",
            "# Should Be Excluded Because DRAFT\n",
        );

        let readme_template = "# PanyaForge\n\n\
<!-- AUTO:WHATS_NEW:START -->\nstale whats new\n<!-- AUTO:WHATS_NEW:END -->\n\n\
<!-- AUTO:CLI_COMMANDS:START -->\nstale cli\n<!-- AUTO:CLI_COMMANDS:END -->\n\n\
<!-- AUTO:TECH_SPECS:START -->\nstale specs\n<!-- AUTO:TECH_SPECS:END -->\n";

        write_fixture(root, "README.md", readme_template);
        write_fixture(root, "README.en.md", readme_template);
    }

    #[test]
    fn test_extract_rust_brace_block_handles_comments_strings_chars_and_lifetimes() {
        let src = r##"fn demo<'a>(x: &'a str) {
            // brace inside line comment: }
            /* nested /* block } comment */ still comment } */
            let s = "string with } and \"escaped }\"";
            let raw = r#"raw string with } and ""#;
            let ch_brace = '}';
            let ch_thai = 'ก';
            let ch_esc = '\'';
            let inner = { 1 + 2 };
            let lifetime_ref: &'static str = x;
        }
        fn after() {}"##;

        let open_idx = src.find('{').expect("open brace");
        let extracted = extract_rust_brace_block(src, open_idx);
        assert!(extracted.contains("let inner = { 1 + 2 };"));
        assert!(extracted.contains("let lifetime_ref: &'static str = x;"));
        assert!(!extracted.contains("fn after()"));
    }

    #[test]
    fn test_camel_to_kebab_and_cargo_metadata() {
        assert_eq!(camel_to_kebab("SyncReadme"), "sync-readme");
        assert_eq!(camel_to_kebab("ModelCard"), "model-card");
        assert_eq!(camel_to_kebab("McpConfig"), "mcp-config");
        assert_eq!(camel_to_kebab("Hf"), "hf");
        assert_eq!(camel_to_kebab("ServeModel"), "serve-model");

        let cargo = r#"[package]
name = "panyaforge"
version = "0.7.0"

[dependencies] # runtime deps
serde = "1"
anyhow = "1"
# commented = "0"

[dev-dependencies]
tempfile = "3"
"#;
        let (ver, deps) = parse_cargo_metadata(cargo);
        assert_eq!(ver, "0.7.0");
        assert_eq!(deps, vec!["anyhow".to_string(), "serde".to_string()]);
    }

    #[test]
    fn test_replace_marker_block_fail_closed_and_preserves_dollar_signs() {
        let doc =
            "before\n<!-- AUTO:WHATS_NEW:START -->\nold\n<!-- AUTO:WHATS_NEW:END -->\nafter\n";
        let updated =
            replace_marker_block(doc, "WHATS_NEW", "cost $1 / $0 stays literal").expect("replace");
        assert!(updated.contains("cost $1 / $0 stays literal"));
        assert!(updated.starts_with("before\n<!-- AUTO:WHATS_NEW:START -->\n"));
        assert!(updated.ends_with("\n<!-- AUTO:WHATS_NEW:END -->\nafter\n"));

        // Missing marker fails closed.
        let missing = "no markers here";
        assert!(replace_marker_block(missing, "WHATS_NEW", "x").is_err());

        // Duplicate marker fails closed.
        let dup = "<!-- AUTO:WHATS_NEW:START -->a<!-- AUTO:WHATS_NEW:END -->\n\
                   <!-- AUTO:WHATS_NEW:START -->b<!-- AUTO:WHATS_NEW:END -->";
        assert!(replace_marker_block(dup, "WHATS_NEW", "x").is_err());

        // Reversed start/end tags fail closed.
        let reversed = "<!-- AUTO:WHATS_NEW:END -->oops<!-- AUTO:WHATS_NEW:START -->";
        assert!(replace_marker_block(reversed, "WHATS_NEW", "x").is_err());
    }

    #[test]
    fn test_synthetic_repo_drift_sync_and_idempotency() {
        let dir = tempdir().expect("tempdir");
        build_synthetic_repo(dir.path());

        let facts = collect_repo_facts(dir.path()).expect("collect_repo_facts");
        assert_eq!(facts.version, "0.6.1");
        assert!(facts.pure_rust);
        assert_eq!(facts.rust_crates_count, 4);
        assert_eq!(facts.rust_test_suites_count, 2);
        assert_eq!(facts.cli_commands_count, 3);
        assert_eq!(facts.cli_commands[1].name, "sync-readme");
        assert_eq!(facts.mcp.core_tools_count, 2);
        assert_eq!(facts.mcp.brain_tools_count, 3);
        assert_eq!(facts.mcp.total_tools_count, 5);
        assert_eq!(facts.mcp.static_resources_count, 2);
        assert_eq!(facts.mcp.resource_templates_count, 1);
        assert_eq!(facts.mcp.prompts_count, 2);
        assert_eq!(facts.proxy.virtual_models_count, 2);
        assert_eq!(facts.clients.auto_connect_count, 2);
        assert_eq!(facts.clients.config_count, 3);
        assert_eq!(facts.foundry.paradigms_count, 2);
        assert_eq!(facts.foundry.backends, vec!["mlx", "deepspeed"]);
        assert_eq!(facts.foundry.deploy_engines, vec!["vllm", "openvino"]);
        assert_eq!(facts.http_routes_count, 3);
        assert_eq!(facts.crosslingual_groups_count, 3);
        assert_eq!(facts.docs_guides_count, 3); // DRAFT excluded!
        assert!(facts.capabilities.pure_rust_ssr);
        assert!(facts.capabilities.multi_agent_workspace);
        assert_eq!(facts.studio.js_bytes, 0);
        assert_eq!(facts.studio.python_deps, 0);

        let summary = format_status_summary(&facts);
        assert!(summary.contains("100% Pure Rust"));
        assert!(summary.contains("Pure Rust SSR (0 bytes JS"));
        assert!(summary.contains("Multi-Agent Workspace"));

        // 1) Check mode detects drift without modifying files.
        let before_th = read_text(&dir.path().join("README.md")).expect("read before");
        let (drifted, diffs) = sync_readmes(dir.path(), true).expect("check drift");
        assert!(drifted);
        assert_eq!(diffs.len(), 2);
        assert!(diffs[0].contains("--- a/README.md"));
        assert!(diffs[1].contains("--- a/README.en.md"));
        assert_eq!(
            read_text(&dir.path().join("README.md")).expect("read after check"),
            before_th
        );

        // 2) Sync mode updates both READMEs cleanly.
        let (changed, _) = sync_readmes(dir.path(), false).expect("sync write");
        assert!(changed);

        let synced_th = read_text(&dir.path().join("README.md")).expect("read th");
        let synced_en = read_text(&dir.path().join("README.en.md")).expect("read en");

        for doc in [&synced_th, &synced_en] {
            assert!(doc.contains("100% Pure Rust"));
            assert!(doc.contains("0 bytes JS"));
            assert!(doc.contains("Living Cortex"));
            assert!(doc.contains("Multi-Agent Workspace"));
            assert!(doc.contains("panyaforge sync-readme --check"));
            assert!(doc.contains("`panyaforge sync-readme`"));
            assert!(!doc.contains("scripts/sync_readme.py"));
            assert!(!doc.contains("package.json"));
            assert!(!doc.contains("pyproject.toml"));
            assert!(!doc.contains("bridges/paxa_bridge.py"));
            assert!(!doc.contains("test_panyaforge_compat.py"));
            assert!(!doc.contains("LAUNCH_DRAFT.md"));
        }

        // 3) Idempotency: second check reports zero drift.
        let (drifted_again, diffs_again) = sync_readmes(dir.path(), true).expect("recheck");
        assert!(!drifted_again);
        assert!(diffs_again.is_empty());
    }

    #[test]
    fn test_missing_marker_in_readme_fails_closed_without_partial_writes() {
        let dir = tempdir().expect("tempdir");
        build_synthetic_repo(dir.path());

        let original_th = read_text(&dir.path().join("README.md")).expect("read th");
        // Break README.en.md by removing TECH_SPECS marker.
        write_fixture(
            dir.path(),
            "README.en.md",
            "# Broken\n<!-- AUTO:WHATS_NEW:START -->x<!-- AUTO:WHATS_NEW:END -->\n\
             <!-- AUTO:CLI_COMMANDS:START -->y<!-- AUTO:CLI_COMMANDS:END -->\n",
        );

        let err = sync_readmes(dir.path(), false).expect_err("must fail closed");
        assert!(
            err.to_string().contains("README.en.md")
                || format!("{err:#}").contains("AUTO:TECH_SPECS")
        );

        // README.md must remain untouched because validation runs before any disk writes.
        let after_th = read_text(&dir.path().join("README.md")).expect("read th after err");
        assert_eq!(after_th, original_th);
    }
}
