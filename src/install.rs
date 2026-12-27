use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::env;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::io::{Read, Write as IoWrite};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use uuid::Uuid;

const DEFAULT_SERVER_TAG: &str = "panyaforge";
const CLI_TIMEOUT: Duration = Duration::from_secs(120);
const CLAUDE_DESKTOP_NAME: &str = "Claude desktop";
const CLI_CLIENT_BINARIES: [(&str, &str); 3] = [
    ("Claude Code", "claude"),
    ("Codex", "codex"),
    ("Gemini CLI", "gemini"),
];

struct CliClient {
    name: &'static str,
    program: &'static str,
    remove_args: Vec<String>,
    add_args: Vec<String>,
}

/// Presence & auto-install capability for a supported local MCP client.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedMcpClient {
    pub client_id: String,
    pub name: String,
    pub detected: bool,
    pub auto_installable: bool,
    pub config_path: String,
}

/// Detect all 9 locally auto-installable MCP clients (`claude_code`, `codex`,
/// `gemini_cli`, `claude_desktop`, `cursor`, `windsurf`, `zed`, `opencode`, `antigravity`)
/// without modifying any file or executing client binaries.
pub fn detect_all_mcp_clients(
    home_override: Option<&Path>,
    path_env_override: Option<&str>,
) -> Vec<DetectedMcpClient> {
    let home = home_override
        .map(Path::to_path_buf)
        .or_else(dirs::home_dir);

    let desktop_path = home
        .as_ref()
        .map(|h| claude_desktop_config_path(h, home_override));
    let desktop_detected = desktop_path
        .as_ref()
        .is_some_and(|p| p.parent().is_some_and(Path::is_dir));

    let dir_check = |rel: &[&str]| -> (bool, String) {
        let Some(ref h) = home else {
            return (false, String::new());
        };
        let mut p = h.clone();
        for seg in rel {
            p.push(seg);
        }
        let detected = p.parent().is_some_and(Path::is_dir);
        (detected, p.display().to_string())
    };

    let (cursor_det, cursor_path) = dir_check(&[".cursor", "mcp.json"]);
    let (windsurf_det, windsurf_path) = dir_check(&[".codeium", "windsurf", "mcp_config.json"]);
    let (zed_det, zed_path) = dir_check(&[".config", "zed", "settings.json"]);
    let (opencode_det, opencode_path) = dir_check(&[".config", "opencode", "opencode.json"]);
    let (ag_det, ag_path) = dir_check(&[".gemini", "antigravity", "mcp_config.json"]);
    let (codex_dir_det, codex_path) = dir_check(&[".codex", "config.toml"]);

    vec![
        DetectedMcpClient {
            client_id: "claude_code".to_string(),
            name: "Claude Code".to_string(),
            detected: find_in_path("claude", path_env_override).is_some(),
            auto_installable: true,
            config_path: "~/.claude.json".to_string(),
        },
        DetectedMcpClient {
            client_id: "claude_desktop".to_string(),
            name: "Claude Desktop".to_string(),
            detected: desktop_detected,
            auto_installable: true,
            config_path: desktop_path
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
        },
        DetectedMcpClient {
            client_id: "codex".to_string(),
            name: "OpenAI Codex CLI".to_string(),
            detected: find_in_path("codex", path_env_override).is_some() || codex_dir_det,
            auto_installable: true,
            config_path: codex_path,
        },
        DetectedMcpClient {
            client_id: "gemini_cli".to_string(),
            name: "Gemini CLI".to_string(),
            detected: find_in_path("gemini", path_env_override).is_some(),
            auto_installable: true,
            config_path: "~/.gemini/settings.json".to_string(),
        },
        DetectedMcpClient {
            client_id: "cursor".to_string(),
            name: "Cursor".to_string(),
            detected: cursor_det,
            auto_installable: true,
            config_path: cursor_path,
        },
        DetectedMcpClient {
            client_id: "windsurf".to_string(),
            name: "Windsurf".to_string(),
            detected: windsurf_det,
            auto_installable: true,
            config_path: windsurf_path,
        },
        DetectedMcpClient {
            client_id: "antigravity".to_string(),
            name: "Google Antigravity".to_string(),
            detected: ag_det,
            auto_installable: true,
            config_path: ag_path,
        },
        DetectedMcpClient {
            client_id: "zed".to_string(),
            name: "Zed".to_string(),
            detected: zed_det,
            auto_installable: true,
            config_path: zed_path,
        },
        DetectedMcpClient {
            client_id: "opencode".to_string(),
            name: "OpenCode".to_string(),
            detected: opencode_det,
            auto_installable: true,
            config_path: opencode_path,
        },
    ]
}

/// Safely upsert PanyaForge into Google Antigravity's `~/.gemini/antigravity/mcp_config.json`.
pub fn install_antigravity_mcp_in_home(
    home: &Path,
    bin_path: &Path,
) -> Result<InstallTargetResult> {
    install_antigravity_mcp_in_home_with_tag(home, bin_path, DEFAULT_SERVER_TAG)
}

fn install_antigravity_mcp_in_home_with_tag(
    home: &Path,
    bin_path: &Path,
    server_tag: &str,
) -> Result<InstallTargetResult> {
    let config_path = home
        .join(".gemini")
        .join("antigravity")
        .join("mcp_config.json");
    install_json_mcp_target(
        "antigravity",
        "Google Antigravity",
        &config_path,
        bin_path,
        server_tag,
    )
}

/// Run structured 1-click MCP auto-installation across CLI clients (Claude Code, Codex,
/// Gemini CLI, Claude Desktop) and extended file-based clients (Cursor, Windsurf, Zed,
/// OpenCode, Google Antigravity). Used by both the Web UI (`POST /api/mcp/install`) and CLI.
pub fn install_mcp_clients_structured(
    only: &[String],
    all_clients: bool,
    exe_override: Option<&Path>,
    home_override: Option<&Path>,
    path_env_override: Option<&str>,
    server_tag: Option<&str>,
) -> Result<Vec<InstallTargetResult>> {
    let tag = resolve_server_tag(server_tag)?;
    let exe = match exe_override {
        Some(p) => p.to_path_buf(),
        None => env::current_exe().context("failed to determine current executable path")?,
    };
    let _ = validate_bin_path(&exe)?;
    let home = match home_override {
        Some(h) => h.to_path_buf(),
        None => dirs::home_dir().ok_or_else(|| anyhow!("failed to determine home directory"))?,
    };

    let norm_only: Vec<String> = only
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    // Map canonical client_ids (e.g. `claude_code`, `claude_desktop`, `gemini_cli`) onto
    // the filter tokens expected by `install_mcp` and extended file installers.
    let mut core_filters: Vec<String> = Vec::new();
    let mut ext_filters: Vec<String> = Vec::new();
    for tok in &norm_only {
        match tok.as_str() {
            "claude_code" | "claude-code" => core_filters.push("claude code".to_string()),
            "claude_desktop" | "claude-desktop" | "desktop" => {
                core_filters.push("claude desktop".to_string())
            }
            "gemini_cli" | "gemini-cli" | "gemini" => {
                core_filters.push("gemini".to_string())
            }
            "codex" => core_filters.push("codex".to_string()),
            "cursor" | "windsurf" | "zed" | "opencode" | "antigravity" => {
                ext_filters.push(tok.clone())
            }
            other => {
                core_filters.push(other.to_string());
                ext_filters.push(other.to_string());
            }
        }
    }

    let mut out: Vec<InstallTargetResult> = Vec::new();

    if norm_only.is_empty() || !core_filters.is_empty() {
        let lines = install_mcp(
            &core_filters,
            Some(&exe),
            Some(&home),
            path_env_override,
            Some(tag),
        )?;
        for line in lines {
            let lower = line.to_ascii_lowercase();
            let (client_id, name, cfg_path) = if lower.starts_with("claude code") {
                ("claude_code", "Claude Code", home.join(".claude.json"))
            } else if lower.starts_with("codex") {
                ("codex", "OpenAI Codex CLI", home.join(".codex").join("config.toml"))
            } else if lower.starts_with("gemini") {
                ("gemini_cli", "Gemini CLI", home.join(".gemini").join("settings.json"))
            } else {
                (
                    "claude_desktop",
                    "Claude Desktop",
                    claude_desktop_config_path(&home, home_override),
                )
            };
            let connected = lower.contains("connected.");
            out.push(InstallTargetResult {
                client_id: client_id.to_string(),
                name: name.to_string(),
                config_path: cfg_path,
                installed: connected,
                updated: connected,
                backup_path: None,
                message: line.trim().to_string(),
            });
        }
    }

    if all_clients || !ext_filters.is_empty() {
        let ext_only = if norm_only.is_empty() {
            Vec::new()
        } else {
            ext_filters
        };
        if norm_only.is_empty() || !ext_only.is_empty() {
            let ext_results = install_extended_mcp_clients_with_options(
                &home,
                &exe,
                &ext_only,
                Some(tag),
            )?;
            out.extend(ext_results);
            let want_ag = norm_only.is_empty()
                || ext_only.iter().any(|s| s == "antigravity");
            if want_ag {
                out.push(install_antigravity_mcp_in_home_with_tag(&home, &exe, tag)?);
            }
        }
    }

    Ok(out)
}

/// Report which supported MCP clients (`Claude Code`, `Codex`, `Gemini CLI`, `Claude desktop`)
/// are installed on this machine without modifying any config or executing client binaries.
pub fn detect_installed_clients(
    home_override: Option<&Path>,
    path_env_override: Option<&str>,
) -> Vec<(String, bool)> {
    let mut clients = Vec::with_capacity(CLI_CLIENT_BINARIES.len() + 1);
    for (name, program) in CLI_CLIENT_BINARIES {
        clients.push((
            name.to_string(),
            find_in_path(program, path_env_override).is_some(),
        ));
    }

    let desktop_installed = home_override
        .map(Path::to_path_buf)
        .or_else(dirs::home_dir)
        .is_some_and(|home| {
            claude_desktop_config_path(&home, home_override)
                .parent()
                .is_some_and(Path::is_dir)
        });
    clients.push((CLAUDE_DESKTOP_NAME.to_string(), desktop_installed));

    clients
}

fn resolve_server_tag(server_tag: Option<&str>) -> Result<&str> {
    let Some(raw) = server_tag else {
        return Ok(DEFAULT_SERVER_TAG);
    };
    if raw.contains(['/', '\\', '\0']) || raw.chars().any(char::is_control) {
        bail!(
            "invalid server_tag: must not contain path separators, null bytes, or control characters"
        );
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_SERVER_TAG);
    }
    Ok(trimmed)
}

/// Validate a binary path string before writing it into JSON, TOML, or CLI MCP configs.
///
/// Rejects empty/whitespace-only values, NUL bytes, newlines, and any other control characters.
pub fn validate_bin_path_str(raw: &str) -> Result<&str> {
    if raw.contains('\0') {
        bail!("invalid binary path: must not contain NUL bytes");
    }
    if raw.chars().any(char::is_control) {
        bail!("invalid binary path: must not contain control characters or newlines");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("binary path must not be empty");
    }
    Ok(trimmed)
}

fn validate_bin_path(bin_path: &Path) -> Result<String> {
    let raw = bin_path
        .to_str()
        .ok_or_else(|| anyhow!("invalid binary path: must be valid UTF-8"))?;
    validate_bin_path_str(raw).map(str::to_string)
}

/// Validate an HTTP(S) MCP server URL before embedding it in client configs.
///
/// Rejects NUL bytes, control characters, newlines, whitespace, non-HTTP(S) schemes,
/// and URLs missing a host.
pub fn validate_mcp_url(raw: &str) -> Result<&str> {
    if raw.contains('\0') {
        bail!("invalid URL: must not contain NUL bytes");
    }
    if raw.chars().any(char::is_control) {
        bail!("invalid URL: must not contain control characters or newlines");
    }
    if raw.chars().any(char::is_whitespace) {
        bail!("invalid URL: must not contain whitespace");
    }
    let rest = raw
        .strip_prefix("http://")
        .or_else(|| raw.strip_prefix("https://"))
        .ok_or_else(|| anyhow!("invalid URL: must start with http:// or https://"))?;
    let host_part = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if host_part.is_empty() {
        bail!("invalid URL: missing host");
    }
    Ok(raw)
}

/// Connect this MCP server to every AI client found on this machine (or only those matching `only`).
///
/// Returns human-readable status lines (one per targeted client) for the caller to display.
pub fn install_mcp(
    only: &[String],
    exe_override: Option<&Path>,
    home_override: Option<&Path>,
    path_env_override: Option<&str>,
    server_tag: Option<&str>,
) -> Result<Vec<String>> {
    let tag = resolve_server_tag(server_tag)?;

    let exe = match exe_override {
        Some(p) => p.to_path_buf(),
        None => env::current_exe().context("failed to determine current executable path")?,
    };
    let exe_str = validate_bin_path(&exe)?;

    let home = match home_override {
        Some(h) => h.to_path_buf(),
        None => dirs::home_dir().ok_or_else(|| anyhow!("failed to determine home directory"))?,
    };

    let wanted = |name: &str| -> bool {
        if only.is_empty() {
            return true;
        }
        let lower = name.to_lowercase();
        only.iter().any(|o| lower.contains(&o.to_lowercase()))
    };

    let clis = [
        CliClient {
            name: "Claude Code",
            program: "claude",
            remove_args: vec![
                "mcp".into(),
                "remove".into(),
                tag.into(),
                "-s".into(),
                "user".into(),
            ],
            add_args: vec![
                "mcp".into(),
                "add".into(),
                "--scope".into(),
                "user".into(),
                tag.into(),
                "--".into(),
                exe_str.clone(),
                "mcp".into(),
            ],
        },
        CliClient {
            name: "Codex",
            program: "codex",
            remove_args: vec!["mcp".into(), "remove".into(), tag.into()],
            add_args: vec![
                "mcp".into(),
                "add".into(),
                tag.into(),
                "--".into(),
                exe_str.clone(),
                "mcp".into(),
            ],
        },
        CliClient {
            name: "Gemini CLI",
            program: "gemini",
            remove_args: vec![
                "mcp".into(),
                "remove".into(),
                "-s".into(),
                "user".into(),
                tag.into(),
            ],
            add_args: vec![
                "mcp".into(),
                "add".into(),
                "-s".into(),
                "user".into(),
                tag.into(),
                exe_str.clone(),
                "mcp".into(),
            ],
        },
    ];

    let mut statuses = Vec::new();

    for cli in &clis {
        if !wanted(cli.name) {
            continue;
        }
        let Some(bin_path) = find_in_path(cli.program, path_env_override) else {
            statuses.push(format!("{:<15} not installed, skipped", cli.name));
            continue;
        };

        let line = install_cli_client(
            cli,
            &bin_path,
            home_override,
            path_env_override,
        );
        statuses.push(line);
    }

    if wanted(CLAUDE_DESKTOP_NAME) {
        let cfg = claude_desktop_config_path(&home, home_override);
        statuses.push(install_claude_desktop(&cfg, &exe_str, tag));
    }

    Ok(statuses)
}

fn install_cli_client(
    cli: &CliClient,
    bin_path: &Path,
    home_override: Option<&Path>,
    path_env_override: Option<&str>,
) -> String {
    let mut remove_cmd = build_command(bin_path, &cli.remove_args, home_override, path_env_override);
    if let Err(e) = run_with_timeout(&mut remove_cmd, CLI_TIMEOUT) {
        return format!("{:<15} failed: {e}", cli.name);
    }

    let mut add_cmd = build_command(bin_path, &cli.add_args, home_override, path_env_override);
    match run_with_timeout(&mut add_cmd, CLI_TIMEOUT) {
        Ok(output) if output.status.success() => {
            format!("{:<15} connected. Start a new session to use it.", cli.name)
        }
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let combined = if !stderr.trim().is_empty() {
                stderr.trim()
            } else {
                stdout.trim()
            };
            let why = combined
                .lines()
                .rfind(|l| !l.trim().is_empty())
                .map(str::trim)
                .unwrap_or("no output");
            format!("{:<15} failed: {why}", cli.name)
        }
        Err(e) => format!("{:<15} failed: {e}", cli.name),
    }
}

fn build_command(
    program: &Path,
    args: &[String],
    home_override: Option<&Path>,
    path_env_override: Option<&str>,
) -> Command {
    let mut cmd = Command::new(program);
    cmd.args(args);
    if let Some(home) = home_override {
        cmd.env("HOME", home);
    }
    if let Some(path_env) = path_env_override {
        cmd.env("PATH", path_env);
    }
    cmd
}

fn run_with_timeout(cmd: &mut Command, timeout: Duration) -> Result<Output> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn()?;
    let mut stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("failed to capture child stdout"))?;
    let mut stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| anyhow!("failed to capture child stderr"))?;

    let stdout_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout_pipe.read_to_end(&mut buf);
        buf
    });
    let stderr_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr_pipe.read_to_end(&mut buf);
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait()? {
            Some(status) => break status,
            None => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    bail!("timed out after {}s", timeout.as_secs());
                }
                thread::sleep(Duration::from_millis(20));
            }
        }
    };

    let stdout = stdout_handle.join().unwrap_or_default();
    let stderr = stderr_handle.join().unwrap_or_default();
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

fn find_in_path(program: &str, path_env_override: Option<&str>) -> Option<PathBuf> {
    let path_os: OsString = match path_env_override {
        Some(p) => OsString::from(p),
        None => env::var_os("PATH")?,
    };

    for dir in env::split_paths(&path_os) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        #[cfg(windows)]
        {
            for candidate in windows_candidates(&dir, program) {
                if is_executable_file(&candidate) {
                    return Some(candidate);
                }
            }
        }
        #[cfg(not(windows))]
        {
            let candidate = dir.join(program);
            if is_executable_file(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

#[cfg(windows)]
fn windows_candidates(dir: &Path, program: &str) -> Vec<PathBuf> {
    let mut out = vec![dir.join(program)];
    if Path::new(program).extension().is_none() {
        let pathext = env::var("PATHEXT").unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".to_string());
        for ext in pathext.split(';').filter(|s| !s.is_empty()) {
            out.push(dir.join(format!("{program}{ext}")));
        }
    }
    out
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn claude_desktop_config_path(home: &Path, home_override: Option<&Path>) -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        let _ = home_override;
        home.join("Library")
            .join("Application Support")
            .join("Claude")
            .join("claude_desktop_config.json")
    }
    #[cfg(target_os = "windows")]
    {
        let base = if let Some(override_home) = home_override {
            override_home.join("AppData").join("Roaming")
        } else {
            env::var_os("APPDATA")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| home.join("AppData").join("Roaming"))
        };
        base.join("Claude").join("claude_desktop_config.json")
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = home_override;
        home.join(".config")
            .join("Claude")
            .join("claude_desktop_config.json")
    }
}

fn install_claude_desktop(cfg: &Path, exe_str: &str, tag: &str) -> String {
    let name = CLAUDE_DESKTOP_NAME;
    let Some(parent) = cfg.parent() else {
        return format!("{name:<15} not installed, skipped");
    };
    if !parent.is_dir() {
        return format!("{name:<15} not installed, skipped");
    }

    match merge_claude_desktop_config(cfg, exe_str, tag) {
        Ok(existed) => {
            let cfg_name = cfg
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("claude_desktop_config.json");
            if existed {
                format!(
                    "{name:<15} connected. Quit and reopen the app to load it. (previous config saved as {cfg_name}.bak)"
                )
            } else {
                format!("{name:<15} connected. Quit and reopen the app to load it.")
            }
        }
        Err(e) => format!("{name:<15} skipped, config left untouched: {e}"),
    }
}

/// Copy-paste-ready MCP client configuration snippet for connecting an AI tool
/// to PanyaForge Second Brain + Data Factory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpClientConfig {
    pub client_id: String,
    pub name: String,
    pub transport: String,
    pub config_path_hint: String,
    pub config_format: String,
    pub snippet: String,
    pub notes_en: String,
    pub notes_th: String,
}

/// Outcome of safely upserting PanyaForge into a file-based MCP client config.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstallTargetResult {
    pub client_id: String,
    pub name: String,
    pub config_path: PathBuf,
    pub installed: bool,
    pub updated: bool,
    pub backup_path: Option<PathBuf>,
    pub message: String,
}

fn pretty_json(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_else(|_| "{}".to_string())
}

fn toml_basic_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04X}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn shell_quote(raw: &str) -> String {
    if !raw.is_empty()
        && raw.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'-' | b'_' | b':' | b'~')
        })
    {
        raw.to_string()
    } else {
        format!("'{}'", raw.replace('\'', "'\\''"))
    }
}

const BEYOND_PAPER_TOOLS_NOTE_EN: &str = "PanyaForge v5 exposes 62 MCP tools, 31 resources, and 19 prompts once connected. Beyond-Paper MCP tools include `panyaforge_code_impact`, `panyaforge_explain_why`, `panyaforge_feedback_log`, `panyaforge_flywheel_run`, `panyaforge_run_benchmark`, `panyaforge_verify_answer`, `panyaforge_budget_pack`, `panyaforge_sync_bundle`, `panyaforge_hippo_graph`, and `panyaforge_prospective_prefetch`; resources include `panyaforge://brain/gaps` and `panyaforge://brain/workflows`; OpenAI proxy (`/v1`) offers 6 Beyond-Paper models including `panyaforge-hippo` and `panyaforge-prospective`.";
const BEYOND_PAPER_TOOLS_NOTE_TH: &str = "PanyaForge v5 พร้อมใช้งาน 62 เครื่องมือ MCP, 31 ทรัพยากร และ 19 พรอมป์ต์หลังเชื่อมต่อ เครื่องมือ MCP กลุ่ม Beyond-Paper ได้แก่ `panyaforge_code_impact`, `panyaforge_explain_why`, `panyaforge_feedback_log`, `panyaforge_flywheel_run`, `panyaforge_run_benchmark`, `panyaforge_verify_answer`, `panyaforge_budget_pack`, `panyaforge_sync_bundle`, `panyaforge_hippo_graph` และ `panyaforge_prospective_prefetch`; ทรัพยากรรวมถึง `panyaforge://brain/gaps` และ `panyaforge://brain/workflows`; OpenAI proxy (`/v1`) มี 6 โมเดลกลุ่ม Beyond-Paper รวมถึง `panyaforge-hippo` และ `panyaforge-prospective`";

/// Generate accurate, copy-paste-ready MCP connection snippets for 12 AI clients
/// so any tool can connect to PanyaForge Second Brain + Data Factory in one step.
pub fn generate_mcp_client_configs(bin_path: &str, http_port: u16) -> Vec<McpClientConfig> {
    let bin = validate_bin_path_str(bin_path).unwrap_or(DEFAULT_SERVER_TAG);
    let http_url = format!("http://127.0.0.1:{http_port}/mcp");
    let _ = validate_mcp_url(&http_url);
    let quoted_bin = shell_quote(bin);

    let standard_mcp_servers = pretty_json(&json!({
        "mcpServers": {
            "panyaforge": {
                "command": bin,
                "args": ["mcp"]
            }
        }
    }));

    let claude_code_snippet = format!(
        "# Stdio (auto-starts local MCP binary)\n\
         claude mcp add panyaforge -- {quoted_bin} mcp\n\n\
         # Streamable HTTP (while `panyaforge serve` is running)\n\
         claude mcp add --transport http panyaforge {http_url}"
    );

    let codex_snippet = format!(
        "[mcp_servers.panyaforge]\n\
         command = {}\n\
         args = [\"mcp\"]",
        toml_basic_string(bin)
    );

    let antigravity_snippet = pretty_json(&json!({
        "mcpServers": {
            "panyaforge": {
                "command": bin,
                "args": ["mcp"]
            },
            "panyaforge-http": {
                "serverUrl": http_url
            }
        }
    }));

    let cline_snippet = pretty_json(&json!({
        "mcpServers": {
            "panyaforge": {
                "command": bin,
                "args": ["mcp"],
                "disabled": false,
                "autoApprove": []
            }
        }
    }));

    let roo_code_snippet = pretty_json(&json!({
        "mcpServers": {
            "panyaforge": {
                "command": bin,
                "args": ["mcp"],
                "disabled": false,
                "alwaysAllow": []
            }
        }
    }));

    let zed_snippet = pretty_json(&json!({
        "context_servers": {
            "panyaforge": {
                "source": "custom",
                "command": bin,
                "args": ["mcp"],
                "env": {}
            }
        }
    }));

    let vscode_copilot_snippet = pretty_json(&json!({
        "servers": {
            "panyaforge": {
                "type": "stdio",
                "command": bin,
                "args": ["mcp"]
            }
        }
    }));

    let opencode_snippet = pretty_json(&json!({
        "$schema": "https://opencode.ai/config.json",
        "mcp": {
            "panyaforge": {
                "type": "local",
                "command": [bin, "mcp"],
                "enabled": true
            }
        }
    }));

    vec![
        McpClientConfig {
            client_id: "claude_desktop".to_string(),
            name: "Claude Desktop".to_string(),
            transport: "stdio".to_string(),
            config_path_hint: "~/Library/Application Support/Claude/claude_desktop_config.json (macOS) | %APPDATA%\\Claude\\claude_desktop_config.json (Windows) | ~/.config/Claude/claude_desktop_config.json (Linux)".to_string(),
            config_format: "json".to_string(),
            snippet: standard_mcp_servers.clone(),
            notes_en: format!(
                "Merge into claude_desktop_config.json under mcpServers, then quit and reopen Claude Desktop. {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "รวมลงใน claude_desktop_config.json ภายใต้ mcpServers แล้วปิดและเปิด Claude Desktop ใหม่ {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "claude_code".to_string(),
            name: "Claude Code".to_string(),
            transport: "stdio".to_string(),
            config_path_hint: "CLI command (saved to ~/.claude.json)".to_string(),
            config_format: "cli".to_string(),
            snippet: claude_code_snippet,
            notes_en: format!(
                "Run either command in your terminal (add --scope user to enable globally). Use --transport http when `panyaforge serve` is running. {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "รันคำสั่งใดคำสั่งหนึ่งในเทอร์มินัล (เติม --scope user เพื่อใช้ได้ทุกโปรเจกต์) ใช้ --transport http เมื่อรัน `panyaforge serve` อยู่ {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "codex".to_string(),
            name: "OpenAI Codex CLI".to_string(),
            transport: "stdio".to_string(),
            config_path_hint: "~/.codex/config.toml".to_string(),
            config_format: "toml".to_string(),
            snippet: codex_snippet,
            notes_en: format!(
                "Append to ~/.codex/config.toml, then start a new Codex session. {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "เพิ่มต่อท้ายไฟล์ ~/.codex/config.toml แล้วเริ่มเซสชัน Codex ใหม่ {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "cursor".to_string(),
            name: "Cursor".to_string(),
            transport: "stdio".to_string(),
            config_path_hint: "~/.cursor/mcp.json".to_string(),
            config_format: "json".to_string(),
            snippet: standard_mcp_servers.clone(),
            notes_en: format!(
                "Merge into ~/.cursor/mcp.json (global) or .cursor/mcp.json (workspace), then reload MCP servers in Cursor Settings. {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "รวมลงใน ~/.cursor/mcp.json (ทั้งเครื่อง) หรือ .cursor/mcp.json (เฉพาะโปรเจกต์) แล้วรีโหลดเซิร์ฟเวอร์ MCP ใน Cursor Settings {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "windsurf".to_string(),
            name: "Windsurf".to_string(),
            transport: "stdio".to_string(),
            config_path_hint: "~/.codeium/windsurf/mcp_config.json".to_string(),
            config_format: "json".to_string(),
            snippet: standard_mcp_servers.clone(),
            notes_en: format!(
                "Merge into ~/.codeium/windsurf/mcp_config.json, then click Refresh in Windsurf Cascade MCP settings. {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "รวมลงใน ~/.codeium/windsurf/mcp_config.json แล้วกด Refresh ในการตั้งค่า MCP ของ Windsurf Cascade {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "antigravity".to_string(),
            name: "Google Antigravity".to_string(),
            transport: "streamable_http".to_string(),
            config_path_hint: "~/.gemini/antigravity/mcp_config.json".to_string(),
            config_format: "json".to_string(),
            snippet: antigravity_snippet,
            notes_en: format!(
                "Merge into ~/.gemini/antigravity/mcp_config.json. Keep `panyaforge` for stdio or `panyaforge-http` for Streamable HTTP while `panyaforge serve` is running. {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "รวมลงใน ~/.gemini/antigravity/mcp_config.json เลือกใช้ `panyaforge` สำหรับ stdio หรือ `panyaforge-http` สำหรับ Streamable HTTP ขณะรัน `panyaforge serve` {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "cline".to_string(),
            name: "Cline".to_string(),
            transport: "stdio".to_string(),
            config_path_hint: "cline_mcp_settings.json (VS Code Cline MCP Servers -> Configure MCP Servers)".to_string(),
            config_format: "json".to_string(),
            snippet: cline_snippet,
            notes_en: format!(
                "Open Cline -> MCP Servers -> Configure MCP Servers to edit cline_mcp_settings.json and merge panyaforge under mcpServers. {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "เปิด Cline -> MCP Servers -> Configure MCP Servers เพื่อแก้ไข cline_mcp_settings.json แล้วรวม panyaforge ภายใต้ mcpServers {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "roo_code".to_string(),
            name: "Roo Code".to_string(),
            transport: "stdio".to_string(),
            config_path_hint: "mcp_settings.json (VS Code Roo Code MCP Servers -> Edit Global MCP)".to_string(),
            config_format: "json".to_string(),
            snippet: roo_code_snippet,
            notes_en: format!(
                "Open Roo Code -> MCP Servers -> Edit Global MCP to merge panyaforge into mcp_settings.json. {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "เปิด Roo Code -> MCP Servers -> Edit Global MCP แล้วรวม panyaforge ลงใน mcp_settings.json {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "zed".to_string(),
            name: "Zed".to_string(),
            transport: "stdio".to_string(),
            config_path_hint: "~/.config/zed/settings.json".to_string(),
            config_format: "json".to_string(),
            snippet: zed_snippet,
            notes_en: format!(
                "Merge context_servers.panyaforge into ~/.config/zed/settings.json, then enable it in Zed's Agent Panel. {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "รวม context_servers.panyaforge ลงใน ~/.config/zed/settings.json แล้วเปิดใช้งานใน Agent Panel ของ Zed {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "vscode_copilot".to_string(),
            name: "VS Code Copilot".to_string(),
            transport: "stdio".to_string(),
            config_path_hint: ".vscode/mcp.json".to_string(),
            config_format: "json".to_string(),
            snippet: vscode_copilot_snippet,
            notes_en: format!(
                "Save to .vscode/mcp.json in your workspace (or User mcp.json), then start panyaforge in Copilot Agent mode. {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "บันทึกไว้ที่ .vscode/mcp.json ในโปรเจกต์ (หรือ mcp.json ระดับผู้ใช้) แล้วกดเริ่ม panyaforge ในโหมด Copilot Agent {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "gemini_cli".to_string(),
            name: "Gemini CLI".to_string(),
            transport: "stdio".to_string(),
            config_path_hint: "~/.gemini/settings.json".to_string(),
            config_format: "json".to_string(),
            snippet: standard_mcp_servers,
            notes_en: format!(
                "Merge into ~/.gemini/settings.json under mcpServers, then restart Gemini CLI. {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "รวมลงใน ~/.gemini/settings.json ภายใต้ mcpServers แล้วเปิด Gemini CLI ใหม่ {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "opencode".to_string(),
            name: "OpenCode".to_string(),
            transport: "stdio".to_string(),
            config_path_hint: "opencode.json (project) | ~/.config/opencode/opencode.json (global)".to_string(),
            config_format: "json".to_string(),
            snippet: opencode_snippet,
            notes_en: format!(
                "Merge mcp.panyaforge into opencode.json in your project root or ~/.config/opencode/opencode.json, then restart OpenCode. {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "รวม mcp.panyaforge ลงใน opencode.json ของโปรเจกต์หรือ ~/.config/opencode/opencode.json แล้วเปิด OpenCode ใหม่ {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
    ]
}

const DEFAULT_VPS_TOKEN_PLACEHOLDER: &str = "<YOUR_PANYAFORGE_TOKEN>";
const VPS_TOKEN_NOTE_EN: &str = "Use a scoped guest token (read-only or limited scopes, revocable anytime) when sharing with collaborators or external agents; reserve the master token strictly for your own admin devices.";
const VPS_TOKEN_NOTE_TH: &str = "ควรใช้ scoped guest token (จำกัดสิทธิ์/อ่านอย่างเดียวและเพิกถอนได้ตลอดเวลา) เมื่อแชร์ให้ทีมหรือเอเจนต์ภายนอก และเก็บ master token ไว้ใช้เฉพาะอุปกรณ์แอดมินของคุณเองเท่านั้น";

fn normalize_vps_mcp_url(base_url: &str) -> Result<String> {
    let validated = validate_mcp_url(base_url)?;
    if validated.contains(['?', '#']) {
        bail!("invalid base_url: must not contain query string or fragment");
    }
    let trimmed = validated.trim_end_matches('/');
    let after_scheme = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or_default();
    let path = after_scheme.split_once('/').map_or("", |(_, p)| p);
    let normalized = if path == "mcp" || path.ends_with("/mcp") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/mcp")
    };
    validate_mcp_url(&normalized)?;
    Ok(normalized)
}

fn validate_vps_token_placeholder(raw: &str) -> Result<&str> {
    if raw.contains('\0') {
        bail!("invalid token_placeholder: must not contain NUL bytes");
    }
    if raw.chars().any(char::is_control) {
        bail!("invalid token_placeholder: must not contain control characters or newlines");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_VPS_TOKEN_PLACEHOLDER);
    }
    Ok(trimmed)
}

/// Generate copy-paste-ready remote Streamable HTTP `/mcp` configurations with
/// `Authorization: Bearer <token>` headers for HTTP-capable AI clients
/// connecting to a remote/VPS PanyaForge instance.
pub fn generate_vps_mcp_client_configs(
    base_url: &str,
    token_placeholder: &str,
) -> Result<Vec<McpClientConfig>> {
    let mcp_url_owned = normalize_vps_mcp_url(base_url)?;
    let mcp_url = mcp_url_owned.as_str();
    let token = validate_vps_token_placeholder(token_placeholder)?;
    let bearer_header_owned = format!("Bearer {token}");
    let bearer_header = bearer_header_owned.as_str();
    let auth_header_cli = shell_quote(&format!("Authorization: {bearer_header}"));
    let quoted_url = shell_quote(mcp_url);

    let claude_code_snippet = format!(
        "claude mcp add --transport http panyaforge {quoted_url} --header {auth_header_cli}"
    );

    let codex_snippet = format!(
        "[mcp_servers.panyaforge]\n\
         url = {}\n\n\
         [mcp_servers.panyaforge.http_headers]\n\
         Authorization = {}",
        toml_basic_string(mcp_url),
        toml_basic_string(bearer_header)
    );

    let cursor_snippet = pretty_json(&json!({
        "mcpServers": {
            "panyaforge": {
                "url": mcp_url,
                "headers": {
                    "Authorization": bearer_header
                }
            }
        }
    }));

    let server_url_snippet = pretty_json(&json!({
        "mcpServers": {
            "panyaforge": {
                "serverUrl": mcp_url,
                "headers": {
                    "Authorization": bearer_header
                }
            }
        }
    }));

    let cline_snippet = pretty_json(&json!({
        "mcpServers": {
            "panyaforge": {
                "type": "streamableHttp",
                "url": mcp_url,
                "headers": {
                    "Authorization": bearer_header
                },
                "disabled": false,
                "autoApprove": []
            }
        }
    }));

    let roo_code_snippet = pretty_json(&json!({
        "mcpServers": {
            "panyaforge": {
                "type": "streamable-http",
                "url": mcp_url,
                "headers": {
                    "Authorization": bearer_header
                },
                "disabled": false,
                "alwaysAllow": []
            }
        }
    }));

    let vscode_copilot_snippet = pretty_json(&json!({
        "servers": {
            "panyaforge": {
                "type": "http",
                "url": mcp_url,
                "headers": {
                    "Authorization": bearer_header
                }
            }
        }
    }));

    let gemini_cli_snippet = pretty_json(&json!({
        "mcpServers": {
            "panyaforge": {
                "httpUrl": mcp_url,
                "headers": {
                    "Authorization": bearer_header
                }
            }
        }
    }));

    let opencode_snippet = pretty_json(&json!({
        "$schema": "https://opencode.ai/config.json",
        "mcp": {
            "panyaforge": {
                "type": "remote",
                "url": mcp_url,
                "headers": {
                    "Authorization": bearer_header
                },
                "enabled": true
            }
        }
    }));

    Ok(vec![
        McpClientConfig {
            client_id: "claude_code".to_string(),
            name: "Claude Code".to_string(),
            transport: "streamable_http".to_string(),
            config_path_hint: "CLI command (saved to ~/.claude.json)".to_string(),
            config_format: "cli".to_string(),
            snippet: claude_code_snippet,
            notes_en: format!(
                "Run this command in your terminal (add --scope user to enable globally) to connect over remote Streamable HTTP. {VPS_TOKEN_NOTE_EN} {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "รันคำสั่งนี้ในเทอร์มินัล (เติม --scope user เพื่อใช้ได้ทุกโปรเจกต์) เพื่อเชื่อมต่อผ่าน Streamable HTTP ระยะไกล {VPS_TOKEN_NOTE_TH} {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "codex".to_string(),
            name: "OpenAI Codex CLI".to_string(),
            transport: "streamable_http".to_string(),
            config_path_hint: "~/.codex/config.toml".to_string(),
            config_format: "toml".to_string(),
            snippet: codex_snippet,
            notes_en: format!(
                "Append to ~/.codex/config.toml, then start a new Codex session. {VPS_TOKEN_NOTE_EN} {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "เพิ่มต่อท้ายไฟล์ ~/.codex/config.toml แล้วเริ่มเซสชัน Codex ใหม่ {VPS_TOKEN_NOTE_TH} {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "cursor".to_string(),
            name: "Cursor".to_string(),
            transport: "streamable_http".to_string(),
            config_path_hint: "~/.cursor/mcp.json".to_string(),
            config_format: "json".to_string(),
            snippet: cursor_snippet,
            notes_en: format!(
                "Merge into ~/.cursor/mcp.json (global) or .cursor/mcp.json (workspace), then reload MCP servers in Cursor Settings. {VPS_TOKEN_NOTE_EN} {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "รวมลงใน ~/.cursor/mcp.json (ทั้งเครื่อง) หรือ .cursor/mcp.json (เฉพาะโปรเจกต์) แล้วรีโหลดเซิร์ฟเวอร์ MCP ใน Cursor Settings {VPS_TOKEN_NOTE_TH} {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "windsurf".to_string(),
            name: "Windsurf".to_string(),
            transport: "streamable_http".to_string(),
            config_path_hint: "~/.codeium/windsurf/mcp_config.json".to_string(),
            config_format: "json".to_string(),
            snippet: server_url_snippet.clone(),
            notes_en: format!(
                "Merge into ~/.codeium/windsurf/mcp_config.json, then click Refresh in Windsurf Cascade MCP settings. {VPS_TOKEN_NOTE_EN} {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "รวมลงใน ~/.codeium/windsurf/mcp_config.json แล้วกด Refresh ในการตั้งค่า MCP ของ Windsurf Cascade {VPS_TOKEN_NOTE_TH} {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "antigravity".to_string(),
            name: "Google Antigravity".to_string(),
            transport: "streamable_http".to_string(),
            config_path_hint: "~/.gemini/antigravity/mcp_config.json".to_string(),
            config_format: "json".to_string(),
            snippet: server_url_snippet,
            notes_en: format!(
                "Merge into ~/.gemini/antigravity/mcp_config.json to connect Antigravity to your remote PanyaForge `/mcp` endpoint. {VPS_TOKEN_NOTE_EN} {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "รวมลงใน ~/.gemini/antigravity/mcp_config.json เพื่อเชื่อมต่อ Antigravity ไปยัง `/mcp` ของ PanyaForge ระยะไกล {VPS_TOKEN_NOTE_TH} {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "cline".to_string(),
            name: "Cline".to_string(),
            transport: "streamable_http".to_string(),
            config_path_hint: "cline_mcp_settings.json (VS Code Cline MCP Servers -> Configure MCP Servers)".to_string(),
            config_format: "json".to_string(),
            snippet: cline_snippet,
            notes_en: format!(
                "Open Cline -> MCP Servers -> Configure MCP Servers to edit cline_mcp_settings.json and merge panyaforge under mcpServers. {VPS_TOKEN_NOTE_EN} {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "เปิด Cline -> MCP Servers -> Configure MCP Servers เพื่อแก้ไข cline_mcp_settings.json แล้วรวม panyaforge ภายใต้ mcpServers {VPS_TOKEN_NOTE_TH} {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "roo_code".to_string(),
            name: "Roo Code".to_string(),
            transport: "streamable_http".to_string(),
            config_path_hint: "mcp_settings.json (VS Code Roo Code MCP Servers -> Edit Global MCP)".to_string(),
            config_format: "json".to_string(),
            snippet: roo_code_snippet,
            notes_en: format!(
                "Open Roo Code -> MCP Servers -> Edit Global MCP to merge panyaforge into mcp_settings.json. {VPS_TOKEN_NOTE_EN} {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "เปิด Roo Code -> MCP Servers -> Edit Global MCP แล้วรวม panyaforge ลงใน mcp_settings.json {VPS_TOKEN_NOTE_TH} {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "vscode_copilot".to_string(),
            name: "VS Code Copilot".to_string(),
            transport: "streamable_http".to_string(),
            config_path_hint: ".vscode/mcp.json".to_string(),
            config_format: "json".to_string(),
            snippet: vscode_copilot_snippet,
            notes_en: format!(
                "Save to .vscode/mcp.json in your workspace (or User mcp.json), then start panyaforge in Copilot Agent mode. {VPS_TOKEN_NOTE_EN} {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "บันทึกไว้ที่ .vscode/mcp.json ในโปรเจกต์ (หรือ mcp.json ระดับผู้ใช้) แล้วกดเริ่ม panyaforge ในโหมด Copilot Agent {VPS_TOKEN_NOTE_TH} {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "gemini_cli".to_string(),
            name: "Gemini CLI".to_string(),
            transport: "streamable_http".to_string(),
            config_path_hint: "~/.gemini/settings.json".to_string(),
            config_format: "json".to_string(),
            snippet: gemini_cli_snippet,
            notes_en: format!(
                "Merge into ~/.gemini/settings.json under mcpServers, then restart Gemini CLI. {VPS_TOKEN_NOTE_EN} {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "รวมลงใน ~/.gemini/settings.json ภายใต้ mcpServers แล้วเปิด Gemini CLI ใหม่ {VPS_TOKEN_NOTE_TH} {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
        McpClientConfig {
            client_id: "opencode".to_string(),
            name: "OpenCode".to_string(),
            transport: "streamable_http".to_string(),
            config_path_hint: "opencode.json (project) | ~/.config/opencode/opencode.json (global)".to_string(),
            config_format: "json".to_string(),
            snippet: opencode_snippet,
            notes_en: format!(
                "Merge mcp.panyaforge into opencode.json in your project root or ~/.config/opencode/opencode.json, then restart OpenCode. {VPS_TOKEN_NOTE_EN} {BEYOND_PAPER_TOOLS_NOTE_EN}"
            ),
            notes_th: format!(
                "รวม mcp.panyaforge ลงใน opencode.json ของโปรเจกต์หรือ ~/.config/opencode/opencode.json แล้วเปิด OpenCode ใหม่ {VPS_TOKEN_NOTE_TH} {BEYOND_PAPER_TOOLS_NOTE_TH}"
            ),
        },
    ])
}

/// Safely upsert PanyaForge into Cursor's `~/.cursor/mcp.json` under `home`.
///
/// Modifies the file only when `~/.cursor` already exists, preserving all other
/// top-level keys and existing `mcpServers` entries via an atomic write.
pub fn install_cursor_mcp_in_home(home: &Path, bin_path: &Path) -> Result<InstallTargetResult> {
    install_cursor_mcp_in_home_with_tag(home, bin_path, DEFAULT_SERVER_TAG)
}

fn install_cursor_mcp_in_home_with_tag(
    home: &Path,
    bin_path: &Path,
    server_tag: &str,
) -> Result<InstallTargetResult> {
    let config_path = home.join(".cursor").join("mcp.json");
    install_json_mcp_target("cursor", "Cursor", &config_path, bin_path, server_tag)
}

/// Safely upsert PanyaForge into Windsurf's `~/.codeium/windsurf/mcp_config.json` under `home`.
///
/// Modifies the file only when `~/.codeium/windsurf` already exists, preserving all other
/// top-level keys and existing `mcpServers` entries via an atomic write.
pub fn install_windsurf_mcp_in_home(home: &Path, bin_path: &Path) -> Result<InstallTargetResult> {
    install_windsurf_mcp_in_home_with_tag(home, bin_path, DEFAULT_SERVER_TAG)
}

fn install_windsurf_mcp_in_home_with_tag(
    home: &Path,
    bin_path: &Path,
    server_tag: &str,
) -> Result<InstallTargetResult> {
    let config_path = home
        .join(".codeium")
        .join("windsurf")
        .join("mcp_config.json");
    install_json_mcp_target("windsurf", "Windsurf", &config_path, bin_path, server_tag)
}

/// Safely upsert PanyaForge into Zed's `~/.config/zed/settings.json` under `home`.
///
/// Modifies the file only when `~/.config/zed` already exists, preserving all other
/// Zed settings and existing `context_servers` entries via an atomic write and `.bak` backup.
pub fn install_zed_mcp_in_home(home: &Path, bin_path: &Path) -> Result<InstallTargetResult> {
    install_zed_mcp_in_home_with_tag(home, bin_path, DEFAULT_SERVER_TAG)
}

fn install_zed_mcp_in_home_with_tag(
    home: &Path,
    bin_path: &Path,
    server_tag: &str,
) -> Result<InstallTargetResult> {
    let config_path = home.join(".config").join("zed").join("settings.json");
    install_json_section_target(
        "zed",
        "Zed",
        &config_path,
        bin_path,
        "context_servers",
        server_tag,
        |bin| {
            json!({
                "source": "custom",
                "command": bin,
                "args": ["mcp"],
                "env": {},
            })
        },
    )
}

/// Safely upsert PanyaForge into OpenCode's `~/.config/opencode/opencode.json` under `home`.
///
/// Modifies the file only when `~/.config/opencode` already exists, preserving all other
/// top-level keys and existing `mcp` entries via an atomic write and `.bak` backup.
pub fn install_opencode_mcp_in_home(home: &Path, bin_path: &Path) -> Result<InstallTargetResult> {
    install_opencode_mcp_in_home_with_tag(home, bin_path, DEFAULT_SERVER_TAG)
}

fn install_opencode_mcp_in_home_with_tag(
    home: &Path,
    bin_path: &Path,
    server_tag: &str,
) -> Result<InstallTargetResult> {
    let config_path = home
        .join(".config")
        .join("opencode")
        .join("opencode.json");
    install_json_section_target(
        "opencode",
        "OpenCode",
        &config_path,
        bin_path,
        "mcp",
        server_tag,
        |bin| {
            json!({
                "type": "local",
                "command": [bin, "mcp"],
                "enabled": true,
            })
        },
    )
}

/// Safely upsert PanyaForge into OpenAI Codex CLI's `~/.codex/config.toml` under `home`.
///
/// Modifies the file only when `~/.codex` already exists, preserving comments, top-level
/// settings, and sibling `[mcp_servers.*]` tables via an atomic write and `.bak` backup.
/// Never truncates or modifies a corrupted/unparseable TOML file.
pub fn install_codex_mcp_in_home(home: &Path, bin_path: &Path) -> Result<InstallTargetResult> {
    let bin_trimmed = validate_bin_path(bin_path)?;
    let config_path = home.join(".codex").join("config.toml");

    if !config_path.parent().is_some_and(Path::is_dir) {
        return Ok(InstallTargetResult {
            client_id: "codex".to_string(),
            name: "OpenAI Codex CLI".to_string(),
            config_path,
            installed: false,
            updated: false,
            backup_path: None,
            message: "OpenAI Codex CLI not installed (config directory not found), skipped."
                .to_string(),
        });
    }

    let backup_path = merge_codex_toml_config(&config_path, &bin_trimmed, DEFAULT_SERVER_TAG)?;
    let updated = backup_path.is_some();
    let message = if let Some(bak) = backup_path.as_ref() {
        let bak_name = bak
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("config.toml.bak");
        format!(
            "OpenAI Codex CLI connected. Start a new Codex session to use it. (previous config saved as {bak_name})"
        )
    } else {
        "OpenAI Codex CLI connected. Start a new Codex session to use it.".to_string()
    };

    Ok(InstallTargetResult {
        client_id: "codex".to_string(),
        name: "OpenAI Codex CLI".to_string(),
        config_path,
        installed: true,
        updated,
        backup_path,
        message,
    })
}

/// Run the file-based MCP installers for Cursor, Windsurf, Zed, and OpenCode under `home`.
///
/// Each target is installed when its config directory exists or cleanly skipped when absent.
pub fn install_extended_mcp_clients_in_home(
    home: &Path,
    bin_path: &Path,
) -> Result<Vec<InstallTargetResult>> {
    install_extended_mcp_clients_with_options(home, bin_path, &[], None)
}

/// Run the file-based MCP installers for extended clients under `home`, honoring optional
/// case-insensitive `only` client filters and a custom `server_tag`.
pub fn install_extended_mcp_clients_with_options(
    home: &Path,
    bin_path: &Path,
    only: &[String],
    server_tag: Option<&str>,
) -> Result<Vec<InstallTargetResult>> {
    let tag = resolve_server_tag(server_tag)?;
    let wanted: Option<std::collections::HashSet<String>> = if only.is_empty() {
        None
    } else {
        Some(only.iter().map(|s| s.trim().to_ascii_lowercase()).collect())
    };
    let should_run = |id: &str| {
        wanted
            .as_ref()
            .is_none_or(|set| set.contains(id))
    };

    let mut out = Vec::new();
    if should_run("cursor") {
        out.push(install_cursor_mcp_in_home_with_tag(home, bin_path, tag)?);
    }
    if should_run("windsurf") {
        out.push(install_windsurf_mcp_in_home_with_tag(home, bin_path, tag)?);
    }
    if should_run("zed") {
        out.push(install_zed_mcp_in_home_with_tag(home, bin_path, tag)?);
    }
    if should_run("opencode") {
        out.push(install_opencode_mcp_in_home_with_tag(home, bin_path, tag)?);
    }
    Ok(out)
}

fn install_json_mcp_target(
    client_id: &str,
    name: &str,
    config_path: &Path,
    bin_path: &Path,
    server_tag: &str,
) -> Result<InstallTargetResult> {
    install_json_section_target(
        client_id,
        name,
        config_path,
        bin_path,
        "mcpServers",
        server_tag,
        |bin| {
            json!({
                "command": bin,
                "args": ["mcp"],
            })
        },
    )
}

fn install_json_section_target(
    client_id: &str,
    name: &str,
    config_path: &Path,
    bin_path: &Path,
    section: &str,
    server_tag: &str,
    build_entry: impl FnOnce(&str) -> Value,
) -> Result<InstallTargetResult> {
    let bin_trimmed = validate_bin_path(bin_path)?;

    if !config_path.parent().is_some_and(Path::is_dir) {
        return Ok(InstallTargetResult {
            client_id: client_id.to_string(),
            name: name.to_string(),
            config_path: config_path.to_path_buf(),
            installed: false,
            updated: false,
            backup_path: None,
            message: format!("{name} not installed (config directory not found), skipped."),
        });
    }

    let entry = build_entry(&bin_trimmed);
    let backup_path = merge_json_section_entry(config_path, section, server_tag, entry)?;
    let updated = backup_path.is_some();
    let message = if let Some(bak) = backup_path.as_ref() {
        let bak_name = bak
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("mcp.json.bak");
        format!(
            "{name} connected. Reload MCP servers in {name} to use it. (previous config saved as {bak_name})"
        )
    } else {
        format!("{name} connected. Reload MCP servers in {name} to use it.")
    };

    Ok(InstallTargetResult {
        client_id: client_id.to_string(),
        name: name.to_string(),
        config_path: config_path.to_path_buf(),
        installed: true,
        updated,
        backup_path,
        message,
    })
}

/// Verify that `cfg` is safe to read and atomically overwrite.
///
/// Refuses symlinks pointing outside `cfg`'s parent directory, dangling symlinks,
/// and non-regular files (such as directories or FIFOs). Returns the resolved write
/// target path inside `cfg`'s canonical parent directory.
fn validate_config_file_path(cfg: &Path) -> Result<PathBuf> {
    let parent = cfg
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow!("config path has no parent directory: {}", cfg.display()))?;
    let canon_parent = fs::canonicalize(parent).with_context(|| {
        format!(
            "failed to canonicalize config directory {}",
            parent.display()
        )
    })?;

    match fs::symlink_metadata(cfg) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(cfg.to_path_buf()),
        Err(e) => Err(e).with_context(|| format!("failed to inspect {}", cfg.display())),
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                let canon_target = fs::canonicalize(cfg).with_context(|| {
                    format!(
                        "refusing to overwrite dangling or unresolvable symlink config {}",
                        cfg.display()
                    )
                })?;
                if !canon_target.starts_with(&canon_parent) {
                    bail!(
                        "refusing to overwrite symlink config {} pointing outside {}",
                        cfg.display(),
                        parent.display()
                    );
                }
                let target_meta = fs::metadata(&canon_target).with_context(|| {
                    format!(
                        "failed to inspect symlink target {}",
                        canon_target.display()
                    )
                })?;
                if !target_meta.is_file() {
                    bail!(
                        "refusing to overwrite symlink config {} whose target is not a regular file",
                        cfg.display()
                    );
                }
                Ok(canon_target)
            } else if !meta.is_file() {
                bail!("refusing to overwrite non-regular file {}", cfg.display());
            } else {
                Ok(cfg.to_path_buf())
            }
        }
    }
}

fn backup_path_for(cfg: &Path, fallback_name: &str) -> PathBuf {
    let bak_name = format!(
        "{}.bak",
        cfg.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(fallback_name)
    );
    cfg.with_file_name(bak_name)
}

/// Refuse to overwrite a symlink or non-regular file at the `.bak` backup location.
fn validate_backup_file_path(bak_path: &Path) -> Result<()> {
    match fs::symlink_metadata(bak_path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("failed to inspect backup {}", bak_path.display())),
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "refusing to overwrite symlink backup file {}",
                    bak_path.display()
                );
            }
            if !meta.is_file() {
                bail!(
                    "refusing to overwrite non-regular backup path {}",
                    bak_path.display()
                );
            }
            Ok(())
        }
    }
}

fn write_temp_and_rename(
    tmp_path: &Path,
    target_path: &Path,
    mut file: fs::File,
    bytes: &[u8],
    preserve_perms: Option<&fs::Permissions>,
) -> Result<()> {
    file.write_all(bytes)
        .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
    file.sync_all()
        .with_context(|| format!("failed to sync temp file {}", tmp_path.display()))?;
    drop(file);
    if let Some(perms) = preserve_perms {
        fs::set_permissions(tmp_path, perms.clone()).with_context(|| {
            format!("failed to preserve permissions on {}", tmp_path.display())
        })?;
    }
    fs::rename(tmp_path, target_path).with_context(|| {
        format!(
            "failed to rename {} -> {}",
            tmp_path.display(),
            target_path.display()
        )
    })?;
    Ok(())
}

/// Atomically write bytes to `path` via a unique temp file in the same parent directory,
/// syncing before rename and always removing the temp file on any error.
fn atomic_write_config(
    path: &Path,
    bytes: &[u8],
    preserve_perms: Option<&fs::Permissions>,
) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow!("target path has no parent directory: {}", path.display()))?;
    if !parent.is_dir() {
        bail!("parent directory does not exist: {}", parent.display());
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config");
    let tmp_name = format!(".{file_name}.{}.tmp", Uuid::new_v4().simple());
    let tmp_path = path.with_file_name(tmp_name);

    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    if preserve_perms.is_some() {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts
        .open(&tmp_path)
        .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;

    if let Err(err) = write_temp_and_rename(&tmp_path, path, file, bytes, preserve_perms) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

struct ExistingConfig {
    bytes: Vec<u8>,
    text: String,
    perms: Option<fs::Permissions>,
}

fn read_existing_config(target: &Path, cfg_display: &Path) -> Result<Option<ExistingConfig>> {
    match fs::read(target) {
        Ok(bytes) => {
            let perms = fs::metadata(target).ok().map(|m| m.permissions());
            let text = String::from_utf8(bytes.clone()).with_context(|| {
                format!(
                    "invalid UTF-8 in {}: refusing to overwrite corrupted config",
                    cfg_display.display()
                )
            })?;
            Ok(Some(ExistingConfig { bytes, text, perms }))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("failed to read {}", cfg_display.display())),
    }
}

/// Merge our server entry into Claude Desktop's JSON config without disturbing other keys.
/// Never modifies the file if the existing config cannot be read or parsed as a JSON object.
fn merge_claude_desktop_config(cfg: &Path, exe_str: &str, tag: &str) -> Result<bool> {
    merge_mcp_servers_json_config(cfg, exe_str, tag).map(|bak| bak.is_some())
}

/// Merge `mcpServers.<tag>` into a JSON config file without disturbing other keys or servers.
/// Never modifies the file if the existing config cannot be read or parsed as a JSON object.
/// Returns `Some(backup_path)` when an existing file was updated and backed up.
fn merge_mcp_servers_json_config(cfg: &Path, exe_str: &str, tag: &str) -> Result<Option<PathBuf>> {
    let exe_valid = validate_bin_path_str(exe_str)?;
    merge_json_section_entry(
        cfg,
        "mcpServers",
        tag,
        json!({
            "command": exe_valid,
            "args": ["mcp"],
        }),
    )
}

/// Merge `<section>.<entry_key> = entry_value` into a JSON config file without disturbing other
/// top-level keys or sibling entries.
/// Never modifies the file if the existing config cannot be read or parsed as a JSON object.
/// Returns `Some(backup_path)` when an existing file was updated and backed up.
fn merge_json_section_entry(
    cfg: &Path,
    section: &str,
    entry_key: &str,
    entry_value: Value,
) -> Result<Option<PathBuf>> {
    let target = validate_config_file_path(cfg)?;
    let existing = read_existing_config(&target, cfg)?;

    let mut root = match existing.as_ref() {
        Some(prev) => {
            let parsed: Value = serde_json::from_str(&prev.text).with_context(|| {
                format!(
                    "invalid JSON syntax in {}: refusing to overwrite corrupted config",
                    cfg.display()
                )
            })?;
            match parsed {
                Value::Object(map) => map,
                _ => bail!("config root must be a JSON object"),
            }
        }
        None => Map::new(),
    };

    let section_map = match root.get_mut(section) {
        Some(Value::Object(map)) => map,
        Some(_) => bail!("\"{section}\" must be a JSON object"),
        None => {
            root.insert(section.to_string(), Value::Object(Map::new()));
            match root.get_mut(section) {
                Some(Value::Object(map)) => map,
                _ => unreachable!(),
            }
        }
    };

    section_map.insert(entry_key.to_string(), entry_value);

    let mut serialized = serde_json::to_string_pretty(&Value::Object(root))
        .with_context(|| format!("failed to serialize MCP config for {}", cfg.display()))?;
    serialized.push('\n');

    let (backup_path, preserve_perms) = if let Some(prev) = existing {
        let bak_path = backup_path_for(cfg, "mcp.json");
        validate_backup_file_path(&bak_path)?;
        atomic_write_config(&bak_path, &prev.bytes, prev.perms.as_ref())
            .with_context(|| format!("failed to create backup {}", bak_path.display()))?;
        (Some(bak_path), prev.perms)
    } else {
        (None, None)
    };

    atomic_write_config(&target, serialized.as_bytes(), preserve_perms.as_ref())
        .with_context(|| format!("failed to write {}", cfg.display()))?;

    Ok(backup_path)
}

fn toml_key_segment(raw: &str) -> String {
    if !raw.is_empty()
        && raw
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
    {
        raw.to_string()
    } else {
        toml_basic_string(raw)
    }
}

struct TomlKeySpan {
    key: Vec<String>,
    stmt_start: usize,
    stmt_end: usize,
}

struct TomlSectionSpan {
    path: Vec<String>,
    body_start: usize,
    end: usize,
    entries: Vec<TomlKeySpan>,
}

struct TomlCursor<'a> {
    src: &'a str,
    pos: usize,
    line: usize,
}

impl<'a> TomlCursor<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            line: 1,
        }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn starts_with(&self, s: &str) -> bool {
        self.rest().starts_with(s)
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
        }
        Some(ch)
    }

    fn skip_inline_ws(&mut self) {
        while matches!(self.peek(), Some(' ' | '\t')) {
            self.bump();
        }
    }

    fn skip_comment_to_eol(&mut self) -> Result<()> {
        if self.peek() == Some('#') {
            while let Some(ch) = self.peek() {
                if matches!(ch, '\n' | '\r') {
                    break;
                }
                if ch.is_control() && ch != '\t' {
                    bail!("line {}: control character in TOML comment", self.line);
                }
                self.bump();
            }
        }
        Ok(())
    }

    fn consume_newline(&mut self) -> Result<bool> {
        match self.peek() {
            Some('\n') => {
                self.bump();
                Ok(true)
            }
            Some('\r') => {
                self.bump();
                if self.peek() == Some('\n') {
                    self.bump();
                    Ok(true)
                } else {
                    bail!("line {}: bare carriage return in TOML", self.line);
                }
            }
            _ => Ok(false),
        }
    }

    fn expect_eol_or_eof(&mut self) -> Result<()> {
        self.skip_inline_ws();
        self.skip_comment_to_eol()?;
        if self.is_eof() || self.consume_newline()? {
            Ok(())
        } else {
            bail!(
                "line {}: unexpected trailing token {:?}",
                self.line,
                self.peek().unwrap_or_default()
            );
        }
    }

    fn skip_ws_newlines_and_comments(&mut self) -> Result<()> {
        loop {
            self.skip_inline_ws();
            self.skip_comment_to_eol()?;
            if !self.consume_newline()? {
                return Ok(());
            }
        }
    }

    fn parse_unicode_escape(&mut self, digits: usize) -> Result<char> {
        let mut hex = String::with_capacity(digits);
        for _ in 0..digits {
            match self.bump() {
                Some(c) if c.is_ascii_hexdigit() => hex.push(c),
                _ => bail!("line {}: invalid unicode escape sequence", self.line),
            }
        }
        let code = u32::from_str_radix(&hex, 16)
            .map_err(|_| anyhow!("line {}: invalid unicode escape value", self.line))?;
        char::from_u32(code).ok_or_else(|| {
            anyhow!(
                "line {}: invalid unicode scalar value U+{code:04X}",
                self.line
            )
        })
    }

    fn parse_escape_after_backslash(&mut self) -> Result<char> {
        match self.bump() {
            Some('b') => Ok('\u{0008}'),
            Some('t') => Ok('\t'),
            Some('n') => Ok('\n'),
            Some('f') => Ok('\u{000C}'),
            Some('r') => Ok('\r'),
            Some('"') => Ok('"'),
            Some('\\') => Ok('\\'),
            Some('u') => self.parse_unicode_escape(4),
            Some('U') => self.parse_unicode_escape(8),
            Some(other) => bail!("line {}: invalid TOML escape sequence \\{other}", self.line),
            None => bail!("line {}: unterminated escape in TOML string", self.line),
        }
    }

    fn parse_basic_string(&mut self) -> Result<String> {
        if self.bump() != Some('"') {
            bail!("line {}: expected opening '\"' in TOML string", self.line);
        }
        let mut out = String::new();
        loop {
            match self.bump() {
                None => bail!("line {}: unterminated basic string", self.line),
                Some('"') => return Ok(out),
                Some('\n' | '\r') => bail!("line {}: unescaped newline in basic string", self.line),
                Some('\\') => out.push(self.parse_escape_after_backslash()?),
                Some(c) if c.is_control() && c != '\t' => {
                    bail!(
                        "line {}: unescaped control character in basic string",
                        self.line
                    );
                }
                Some(c) => out.push(c),
            }
        }
    }

    fn parse_literal_string(&mut self) -> Result<String> {
        if self.bump() != Some('\'') {
            bail!("line {}: expected opening '\\'' in TOML string", self.line);
        }
        let mut out = String::new();
        loop {
            match self.bump() {
                None => bail!("line {}: unterminated literal string", self.line),
                Some('\'') => return Ok(out),
                Some('\n' | '\r') => {
                    bail!("line {}: newline in single-line literal string", self.line)
                }
                Some(c) if c.is_control() && c != '\t' => {
                    bail!("line {}: control character in literal string", self.line);
                }
                Some(c) => out.push(c),
            }
        }
    }

    fn parse_multiline_basic_string(&mut self) -> Result<()> {
        for _ in 0..3 {
            self.bump();
        }
        let _ = self.consume_newline()?;
        loop {
            if self.starts_with("\"\"\"") {
                for _ in 0..3 {
                    self.bump();
                }
                for _ in 0..2 {
                    if self.peek() == Some('"') {
                        self.bump();
                    } else {
                        break;
                    }
                }
                return Ok(());
            }
            match self.bump() {
                None => bail!("line {}: unterminated multiline basic string", self.line),
                Some('\\') => {
                    let saved_pos = self.pos;
                    let saved_line = self.line;
                    self.skip_inline_ws();
                    if matches!(self.peek(), Some('\n' | '\r')) {
                        while matches!(self.peek(), Some(' ' | '\t' | '\n' | '\r')) {
                            self.bump();
                        }
                    } else {
                        self.pos = saved_pos;
                        self.line = saved_line;
                        let _ = self.parse_escape_after_backslash()?;
                    }
                }
                Some(c) if c.is_control() && !matches!(c, '\t' | '\n' | '\r') => {
                    bail!("line {}: control character in multiline string", self.line);
                }
                Some(_) => {}
            }
        }
    }

    fn parse_multiline_literal_string(&mut self) -> Result<()> {
        for _ in 0..3 {
            self.bump();
        }
        let _ = self.consume_newline()?;
        loop {
            if self.starts_with("'''") {
                for _ in 0..3 {
                    self.bump();
                }
                for _ in 0..2 {
                    if self.peek() == Some('\'') {
                        self.bump();
                    } else {
                        break;
                    }
                }
                return Ok(());
            }
            match self.bump() {
                None => bail!("line {}: unterminated multiline literal string", self.line),
                Some(c) if c.is_control() && !matches!(c, '\t' | '\n' | '\r') => {
                    bail!(
                        "line {}: control character in multiline literal string",
                        self.line
                    );
                }
                Some(_) => {}
            }
        }
    }

    fn parse_key_segment(&mut self) -> Result<String> {
        self.skip_inline_ws();
        match self.peek() {
            Some('"') => self.parse_basic_string(),
            Some('\'') => self.parse_literal_string(),
            _ => {
                let start = self.pos;
                while let Some(c) = self.peek() {
                    if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
                        self.bump();
                    } else {
                        break;
                    }
                }
                let seg = &self.src[start..self.pos];
                if seg.is_empty() {
                    bail!("line {}: expected TOML key", self.line);
                }
                Ok(seg.to_string())
            }
        }
    }

    fn parse_dotted_key(&mut self) -> Result<Vec<String>> {
        let mut parts = vec![self.parse_key_segment()?];
        loop {
            self.skip_inline_ws();
            if self.peek() == Some('.') {
                self.bump();
                parts.push(self.parse_key_segment()?);
            } else {
                break;
            }
        }
        Ok(parts)
    }

    fn parse_bare_scalar(&mut self) -> Result<()> {
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if matches!(ch, ' ' | '\t' | '\r' | '\n' | ',' | ']' | '}' | '#') {
                break;
            }
            self.bump();
        }
        let mut end = self.pos;
        let first = &self.src[start..end];
        if first.len() == 10 && is_valid_toml_datetime(first) && self.peek() == Some(' ') {
            let after_space = &self.src[self.pos + 1..];
            if after_space.as_bytes().first().is_some_and(u8::is_ascii_digit) {
                self.bump();
                while let Some(ch) = self.peek() {
                    if matches!(ch, ' ' | '\t' | '\r' | '\n' | ',' | ']' | '}' | '#') {
                        break;
                    }
                    self.bump();
                }
                end = self.pos;
            }
        }
        let token = &self.src[start..end];
        if token.is_empty() || !is_valid_toml_scalar(token) {
            bail!("line {}: invalid TOML value {:?}", self.line, token);
        }
        Ok(())
    }

    fn parse_value(&mut self, depth: usize) -> Result<()> {
        if depth > 64 {
            bail!("line {}: TOML nesting depth limit exceeded", self.line);
        }
        self.skip_inline_ws();
        if self.starts_with("\"\"\"") {
            self.parse_multiline_basic_string()
        } else if self.starts_with("'''") {
            self.parse_multiline_literal_string()
        } else if self.peek() == Some('"') {
            self.parse_basic_string().map(|_| ())
        } else if self.peek() == Some('\'') {
            self.parse_literal_string().map(|_| ())
        } else if self.peek() == Some('[') {
            self.bump();
            loop {
                self.skip_ws_newlines_and_comments()?;
                if self.peek() == Some(']') {
                    self.bump();
                    return Ok(());
                }
                if self.is_eof() {
                    bail!("line {}: unterminated TOML array", self.line);
                }
                self.parse_value(depth + 1)?;
                self.skip_ws_newlines_and_comments()?;
                match self.peek() {
                    Some(',') => {
                        self.bump();
                    }
                    Some(']') => {
                        self.bump();
                        return Ok(());
                    }
                    _ => bail!("line {}: expected ',' or ']' in TOML array", self.line),
                }
            }
        } else if self.peek() == Some('{') {
            self.bump();
            self.skip_inline_ws();
            if self.peek() == Some('}') {
                self.bump();
                return Ok(());
            }
            loop {
                self.skip_inline_ws();
                let _ = self.parse_dotted_key()?;
                self.skip_inline_ws();
                if self.peek() != Some('=') {
                    bail!("line {}: expected '=' in TOML inline table", self.line);
                }
                self.bump();
                self.parse_value(depth + 1)?;
                self.skip_inline_ws();
                match self.peek() {
                    Some(',') => {
                        self.bump();
                    }
                    Some('}') => {
                        self.bump();
                        return Ok(());
                    }
                    _ => bail!("line {}: expected ',' or '}}' in TOML inline table", self.line),
                }
            }
        } else {
            self.parse_bare_scalar()
        }
    }
}

fn is_valid_toml_digits(s: &str, valid_digit: fn(&char) -> bool) -> bool {
    if s.is_empty() || s.starts_with('_') || s.ends_with('_') {
        return false;
    }
    let mut prev_underscore = false;
    let mut has_digit = false;
    for ch in s.chars() {
        if ch == '_' {
            if prev_underscore {
                return false;
            }
            prev_underscore = true;
        } else if valid_digit(&ch) {
            prev_underscore = false;
            has_digit = true;
        } else {
            return false;
        }
    }
    has_digit
}

fn is_valid_toml_number(token: &str) -> bool {
    if matches!(token, "inf" | "+inf" | "-inf" | "nan" | "+nan" | "-nan") {
        return true;
    }
    if let Some(hex) = token.strip_prefix("0x") {
        return is_valid_toml_digits(hex, char::is_ascii_hexdigit);
    }
    if let Some(oct) = token.strip_prefix("0o") {
        return is_valid_toml_digits(oct, |c| matches!(*c, '0'..='7'));
    }
    if let Some(bin) = token.strip_prefix("0b") {
        return is_valid_toml_digits(bin, |c| matches!(*c, '0' | '1'));
    }
    let body = token
        .strip_prefix('+')
        .or_else(|| token.strip_prefix('-'))
        .unwrap_or(token);
    if body.is_empty() {
        return false;
    }
    let (mantissa, exp) = match body.find(['e', 'E']) {
        Some(idx) => (&body[..idx], Some(&body[idx + 1..])),
        None => (body, None),
    };
    let mantissa_ok = match mantissa.split_once('.') {
        Some((int_part, frac_part)) => {
            !frac_part.contains('.')
                && is_valid_toml_digits(int_part, char::is_ascii_digit)
                && is_valid_toml_digits(frac_part, char::is_ascii_digit)
        }
        None => is_valid_toml_digits(mantissa, char::is_ascii_digit),
    };
    if !mantissa_ok {
        return false;
    }
    match exp {
        Some(e) => {
            let e_body = e
                .strip_prefix('+')
                .or_else(|| e.strip_prefix('-'))
                .unwrap_or(e);
            is_valid_toml_digits(e_body, char::is_ascii_digit)
        }
        None => true,
    }
}

fn is_fixed_digits(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_valid_toml_time(s: &str) -> bool {
    if !s.is_ascii() {
        return false;
    }
    let bytes = s.as_bytes();
    if bytes.len() < 8 || bytes[2] != b':' || bytes[5] != b':' {
        return false;
    }
    if !is_fixed_digits(&s[0..2], 2)
        || !is_fixed_digits(&s[3..5], 2)
        || !is_fixed_digits(&s[6..8], 2)
    {
        return false;
    }
    let rem = &s[8..];
    if rem.is_empty() {
        return true;
    }
    rem.strip_prefix('.')
        .is_some_and(|frac| !frac.is_empty() && frac.bytes().all(|b| b.is_ascii_digit()))
}

fn is_valid_toml_datetime(token: &str) -> bool {
    if !token.is_ascii() {
        return false;
    }
    if is_valid_toml_time(token) {
        return true;
    }
    let bytes = token.as_bytes();
    if bytes.len() < 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return false;
    }
    if !is_fixed_digits(&token[0..4], 4)
        || !is_fixed_digits(&token[5..7], 2)
        || !is_fixed_digits(&token[8..10], 2)
    {
        return false;
    }
    if bytes.len() == 10 {
        return true;
    }
    if !matches!(bytes[10], b'T' | b't' | b' ') {
        return false;
    }
    let time_and_tz = &token[11..];
    if let Some(time_only) = time_and_tz
        .strip_suffix('Z')
        .or_else(|| time_and_tz.strip_suffix('z'))
    {
        return is_valid_toml_time(time_only);
    }
    if let Some(pos) = time_and_tz.rfind(['+', '-']) {
        let (time_part, tz_part) = (&time_and_tz[..pos], &time_and_tz[pos + 1..]);
        let tz_ok = tz_part.len() == 5
            && tz_part.as_bytes()[2] == b':'
            && is_fixed_digits(&tz_part[0..2], 2)
            && is_fixed_digits(&tz_part[3..5], 2);
        return tz_ok && is_valid_toml_time(time_part);
    }
    is_valid_toml_time(time_and_tz)
}

fn is_valid_toml_scalar(token: &str) -> bool {
    if !token.is_ascii() {
        return false;
    }
    matches!(token, "true" | "false")
        || is_valid_toml_number(token)
        || is_valid_toml_datetime(token)
}

fn parse_codex_toml(src: &str, target_tag: &str) -> Result<Option<TomlSectionSpan>> {
    if src.contains('\0') {
        bail!("invalid TOML syntax: unexpected NUL byte");
    }
    let mut cur = TomlCursor::new(src);
    let mut sections: Vec<TomlSectionSpan> = Vec::new();
    let mut seen_tables: Vec<Vec<String>> = Vec::new();
    let mut root_keys: Vec<Vec<String>> = Vec::new();

    loop {
        cur.skip_ws_newlines_and_comments()?;
        if cur.is_eof() {
            break;
        }
        let stmt_start = src[..cur.pos].rfind('\n').map_or(0, |i| i + 1);

        if cur.starts_with("[[") {
            if let Some(last) = sections.last_mut() {
                last.end = stmt_start;
            }
            cur.bump();
            cur.bump();
            let path = cur.parse_dotted_key()?;
            cur.skip_inline_ws();
            if !cur.starts_with("]]") {
                bail!("line {}: unclosed TOML array-of-tables header", cur.line);
            }
            cur.bump();
            cur.bump();
            cur.expect_eol_or_eof()?;

            let conflicts = (path.len() == 1 && path[0] == "mcp_servers")
                || (path.len() == 2 && path[0] == "mcp_servers" && path[1] == target_tag);
            if conflicts {
                bail!(
                    "line {}: \"mcp_servers\" cannot be an array of tables",
                    cur.line
                );
            }
            sections.push(TomlSectionSpan {
                path,
                body_start: cur.pos,
                end: src.len(),
                entries: Vec::new(),
            });
        } else if cur.peek() == Some('[') {
            if let Some(last) = sections.last_mut() {
                last.end = stmt_start;
            }
            cur.bump();
            let path = cur.parse_dotted_key()?;
            cur.skip_inline_ws();
            if cur.peek() != Some(']') {
                bail!("line {}: unclosed TOML table header", cur.line);
            }
            cur.bump();
            cur.expect_eol_or_eof()?;

            if seen_tables.iter().any(|existing| existing == &path) {
                bail!(
                    "line {}: duplicate TOML table header [{}]",
                    cur.line,
                    path.join(".")
                );
            }
            seen_tables.push(path.clone());
            sections.push(TomlSectionSpan {
                path,
                body_start: cur.pos,
                end: src.len(),
                entries: Vec::new(),
            });
        } else {
            let key = cur.parse_dotted_key()?;
            cur.skip_inline_ws();
            if cur.peek() != Some('=') {
                bail!(
                    "line {}: expected '=' after TOML key {:?}",
                    cur.line,
                    key.join(".")
                );
            }
            cur.bump();
            cur.parse_value(0)?;
            cur.expect_eol_or_eof()?;
            let stmt_end = cur.pos;

            if let Some(section) = sections.last_mut() {
                if section.entries.iter().any(|e| e.key == key) {
                    bail!(
                        "line {}: duplicate TOML key {:?}",
                        cur.line,
                        key.join(".")
                    );
                }
                if section.path.len() == 1
                    && section.path[0] == "mcp_servers"
                    && key.first().is_some_and(|k| k == target_tag)
                {
                    bail!(
                        "line {}: conflicting key for mcp_servers.{target_tag}",
                        cur.line
                    );
                }
                section.entries.push(TomlKeySpan {
                    key,
                    stmt_start,
                    stmt_end,
                });
            } else {
                if root_keys.iter().any(|k| k == &key) {
                    bail!(
                        "line {}: duplicate TOML key {:?}",
                        cur.line,
                        key.join(".")
                    );
                }
                if key.first().is_some_and(|k| k == "mcp_servers")
                    && (key.len() == 1 || (key.len() >= 2 && key[1] == target_tag))
                {
                    bail!(
                        "line {}: conflicting top-level definition for mcp_servers",
                        cur.line
                    );
                }
                root_keys.push(key);
            }
        }
    }

    Ok(sections
        .into_iter()
        .find(|s| s.path.len() == 2 && s.path[0] == "mcp_servers" && s.path[1] == target_tag))
}

/// Safely merge `[mcp_servers.<tag>]` into Codex's `config.toml` without disturbing comments,
/// top-level settings, or sibling server tables.
/// Never modifies the file if the existing TOML cannot be parsed cleanly.
fn merge_codex_toml_config(cfg: &Path, exe_str: &str, tag: &str) -> Result<Option<PathBuf>> {
    let exe_valid = validate_bin_path_str(exe_str)?;
    let target = validate_config_file_path(cfg)?;
    let existing = read_existing_config(&target, cfg)?;

    let raw = existing.as_ref().map_or("", |prev| prev.text.as_str());
    let existing_section = parse_codex_toml(raw, tag).with_context(|| {
        format!(
            "invalid TOML syntax in {}: refusing to overwrite corrupted config",
            cfg.display()
        )
    })?;

    let cmd_line = format!("command = {}\n", toml_basic_string(exe_valid));
    let args_line = "args = [\"mcp\"]\n";

    let updated_toml = if let Some(section) = existing_section {
        let cmd_entry = section
            .entries
            .iter()
            .find(|e| e.key.len() == 1 && e.key[0] == "command");
        let args_entry = section
            .entries
            .iter()
            .find(|e| e.key.len() == 1 && e.key[0] == "args");

        let mut replacements: Vec<(usize, usize, &str)> = Vec::new();
        if let Some(e) = cmd_entry {
            replacements.push((e.stmt_start, e.stmt_end, cmd_line.as_str()));
        }
        if let Some(e) = args_entry {
            replacements.push((e.stmt_start, e.stmt_end, args_line));
        }
        replacements.sort_by_key(|(start, _, _)| *start);

        let mut new_body = String::new();
        let mut cursor = section.body_start;
        for (start, end, repl) in replacements {
            new_body.push_str(&raw[cursor..start]);
            new_body.push_str(repl);
            cursor = end;
        }
        new_body.push_str(&raw[cursor..section.end]);

        let mut missing = String::new();
        if cmd_entry.is_none() {
            missing.push_str(&cmd_line);
        }
        if args_entry.is_none() {
            missing.push_str(args_line);
        }
        if !missing.is_empty() {
            let trimmed = new_body.trim_end_matches(['\n', '\r', ' ', '\t']);
            let trailing = &new_body[trimmed.len()..];
            let preserve_blank_sep =
                trailing.matches('\n').count() > 1 || (trimmed.is_empty() && section.end < raw.len());
            let mut rebuilt = String::with_capacity(new_body.len() + missing.len() + 2);
            rebuilt.push_str(trimmed);
            if !rebuilt.is_empty() {
                rebuilt.push('\n');
            }
            rebuilt.push_str(&missing);
            if preserve_blank_sep {
                rebuilt.push('\n');
            }
            new_body = rebuilt;
        }

        let mut out = String::with_capacity(raw.len() + cmd_line.len() + args_line.len() + 32);
        out.push_str(&raw[..section.body_start]);
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&new_body);
        out.push_str(&raw[section.end..]);
        out
    } else {
        let mut out = raw.to_string();
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        if !out.trim().is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        let _ = writeln!(out, "[mcp_servers.{}]", toml_key_segment(tag));
        out.push_str(&cmd_line);
        out.push_str(args_line);
        out
    };

    // Sanity-verify the serialized TOML parses cleanly before touching disk.
    let _ = parse_codex_toml(&updated_toml, tag).with_context(|| {
        format!(
            "internal error: generated invalid TOML for {}",
            cfg.display()
        )
    })?;

    let (backup_path, preserve_perms) = if let Some(prev) = existing {
        let bak_path = backup_path_for(cfg, "config.toml");
        validate_backup_file_path(&bak_path)?;
        atomic_write_config(&bak_path, &prev.bytes, prev.perms.as_ref())
            .with_context(|| format!("failed to create backup {}", bak_path.display()))?;
        (Some(bak_path), prev.perms)
    } else {
        (None, None)
    };

    atomic_write_config(&target, updated_toml.as_bytes(), preserve_perms.as_ref())
        .with_context(|| format!("failed to write {}", cfg.display()))?;

    Ok(backup_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[cfg(unix)]
    fn write_fake_cli(bin_dir: &Path, name: &str, body: &str) {
        use std::os::unix::fs::PermissionsExt;
        let path = bin_dir.join(name);
        fs::write(&path, body).unwrap();
        let mut perms = fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn test_install_mcp_registers_clis_and_merges_desktop_config() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("fakehome");
        let bin_dir = tmp.path().join("bin");
        fs::create_dir_all(&fake_home).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();

        let logger_script = "#!/bin/sh\necho \"${0##*/} $*\" >> \"$HOME/calls.log\"\n";
        write_fake_cli(&bin_dir, "claude", logger_script);
        write_fake_cli(&bin_dir, "codex", logger_script);
        // Intentionally omit `gemini` so it must be reported as not installed.

        let cfg_path = claude_desktop_config_path(&fake_home, Some(&fake_home));
        fs::create_dir_all(cfg_path.parent().unwrap()).unwrap();
        let original = json!({
            "mcpServers": {
                "other": { "command": "x" }
            },
            "preferences": { "a": 1 }
        });
        let original_text = serde_json::to_string(&original).unwrap();
        fs::write(&cfg_path, &original_text).unwrap();

        let fake_exe = tmp.path().join("panyaforge");
        let fake_exe_str = fake_exe.to_string_lossy().into_owned();
        let path_env = bin_dir.to_string_lossy().into_owned();

        let lines = install_mcp(
            &[],
            Some(&fake_exe),
            Some(&fake_home),
            Some(&path_env),
            None,
        )
        .unwrap();
        let out = lines.join("\n");

        let calls = fs::read_to_string(fake_home.join("calls.log")).unwrap();
        assert!(
            calls.contains("claude mcp remove panyaforge -s user"),
            "calls:\n{calls}"
        );
        assert!(
            calls.contains(&format!(
                "claude mcp add --scope user panyaforge -- {fake_exe_str} mcp"
            )),
            "calls:\n{calls}"
        );
        assert!(
            calls.contains("codex mcp remove panyaforge"),
            "calls:\n{calls}"
        );
        assert!(
            calls.contains(&format!(
                "codex mcp add panyaforge -- {fake_exe_str} mcp"
            )),
            "calls:\n{calls}"
        );
        assert_eq!(
            calls.matches(&format!("{fake_exe_str} mcp")).count(),
            2,
            "calls:\n{calls}"
        );
        assert!(
            out.contains("Gemini CLI      not installed, skipped"),
            "out:\n{out}"
        );
        assert!(
            out.contains("Claude desktop  connected.")
                && out.contains("claude_desktop_config.json.bak"),
            "out:\n{out}"
        );

        let bak_path = cfg_path.with_file_name("claude_desktop_config.json.bak");
        assert!(bak_path.exists());
        assert_eq!(fs::read_to_string(&bak_path).unwrap(), original_text);

        let merged: Value = serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
        let servers = merged["mcpServers"].as_object().unwrap();
        assert!(servers.contains_key("other"));
        assert!(servers.contains_key("panyaforge"));
        assert_eq!(servers.len(), 2);
        assert_eq!(merged["preferences"], json!({ "a": 1 }));
        assert_eq!(
            merged["mcpServers"]["panyaforge"],
            json!({
                "command": fake_exe_str,
                "args": ["mcp"]
            })
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_install_mcp_legacy_tag_and_only_filter() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("fakehome");
        let bin_dir = tmp.path().join("bin");
        fs::create_dir_all(&fake_home).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();

        let logger_script = "#!/bin/sh\necho \"${0##*/} $*\" >> \"$HOME/calls.log\"\n";
        write_fake_cli(&bin_dir, "claude", logger_script);
        write_fake_cli(&bin_dir, "codex", logger_script);
        write_fake_cli(&bin_dir, "gemini", logger_script);

        let fake_exe = tmp.path().join("panyaforge");
        let fake_exe_str = fake_exe.to_string_lossy().into_owned();
        let path_env = bin_dir.to_string_lossy().into_owned();

        let lines = install_mcp(
            &["GEMINI".to_string()],
            Some(&fake_exe),
            Some(&fake_home),
            Some(&path_env),
            Some("data-factory"),
        )
        .unwrap();

        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("Gemini CLI      connected."));
        let calls = fs::read_to_string(fake_home.join("calls.log")).unwrap();
        assert!(
            calls.contains("gemini mcp remove -s user data-factory"),
            "calls:\n{calls}"
        );
        assert!(
            calls.contains(&format!(
                "gemini mcp add -s user data-factory {fake_exe_str} mcp"
            )),
            "calls:\n{calls}"
        );
        assert!(!calls.contains("claude"));
        assert!(!calls.contains("codex"));
    }

    #[cfg(unix)]
    #[test]
    fn test_install_mcp_reports_cli_failure_from_stderr() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("fakehome");
        let bin_dir = tmp.path().join("bin");
        fs::create_dir_all(&fake_home).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();

        let fail_script = "#!/bin/sh\nif [ \"$2\" = \"add\" ]; then\n  echo \"detail line 1\" >&2\n  echo \"auth required\" >&2\n  exit 1\nfi\nexit 0\n";
        write_fake_cli(&bin_dir, "codex", fail_script);

        let fake_exe = tmp.path().join("panyaforge");
        let path_env = bin_dir.to_string_lossy().into_owned();

        let lines = install_mcp(
            &["codex".to_string()],
            Some(&fake_exe),
            Some(&fake_home),
            Some(&path_env),
            None,
        )
        .unwrap();

        assert_eq!(lines, vec!["Codex           failed: auth required"]);
    }

    #[test]
    fn test_install_claude_desktop_broken_json_left_untouched() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("fakehome");
        let cfg_path = claude_desktop_config_path(&fake_home, Some(&fake_home));
        fs::create_dir_all(cfg_path.parent().unwrap()).unwrap();
        fs::write(&cfg_path, "{ broken").unwrap();

        let fake_exe = tmp.path().join("panyaforge");
        let lines = install_mcp(
            &["desktop".to_string()],
            Some(&fake_exe),
            Some(&fake_home),
            Some(""),
            None,
        )
        .unwrap();
        let out = lines.join("\n");

        assert!(out.contains("config left untouched"), "out:\n{out}");
        assert!(!out.contains("Codex"), "out:\n{out}");
        assert_eq!(fs::read_to_string(&cfg_path).unwrap(), "{ broken");
        assert!(!cfg_path
            .with_file_name("claude_desktop_config.json.bak")
            .exists());
    }

    #[test]
    fn test_install_claude_desktop_non_object_mcp_servers_left_untouched() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("fakehome");
        let cfg_path = claude_desktop_config_path(&fake_home, Some(&fake_home));
        fs::create_dir_all(cfg_path.parent().unwrap()).unwrap();
        let raw = r#"{"mcpServers": ["not-an-object"]}"#;
        fs::write(&cfg_path, raw).unwrap();

        let fake_exe = tmp.path().join("panyaforge");
        let lines = install_mcp(
            &["desktop".to_string()],
            Some(&fake_exe),
            Some(&fake_home),
            Some(""),
            None,
        )
        .unwrap();

        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("skipped, config left untouched"));
        assert_eq!(fs::read_to_string(&cfg_path).unwrap(), raw);
        assert!(!cfg_path
            .with_file_name("claude_desktop_config.json.bak")
            .exists());
    }

    #[test]
    fn test_install_claude_desktop_missing_dir_and_fresh_config() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("fakehome");
        let fake_exe = tmp.path().join("panyaforge");
        let fake_exe_str = fake_exe.to_string_lossy().into_owned();

        // When Claude config dir does not exist, skip without creating it.
        let lines = install_mcp(
            &["desktop".to_string()],
            Some(&fake_exe),
            Some(&fake_home),
            Some(""),
            None,
        )
        .unwrap();
        assert_eq!(lines, vec!["Claude desktop  not installed, skipped"]);
        let cfg_path = claude_desktop_config_path(&fake_home, Some(&fake_home));
        assert!(!cfg_path.parent().unwrap().exists());

        // When Claude config dir exists without a config file, create it cleanly.
        fs::create_dir_all(cfg_path.parent().unwrap()).unwrap();
        let lines = install_mcp(
            &["desktop".to_string()],
            Some(&fake_exe),
            Some(&fake_home),
            Some(""),
            None,
        )
        .unwrap();
        assert_eq!(
            lines,
            vec!["Claude desktop  connected. Quit and reopen the app to load it."]
        );
        assert!(!cfg_path
            .with_file_name("claude_desktop_config.json.bak")
            .exists());
        let created: Value = serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(
            created,
            json!({
                "mcpServers": {
                    "panyaforge": {
                        "command": fake_exe_str,
                        "args": ["mcp"]
                    }
                }
            })
        );

        // Empty server_tag falls back safely to "panyaforge".
        fs::remove_file(&cfg_path).unwrap();
        install_mcp(
            &["desktop".to_string()],
            Some(&fake_exe),
            Some(&fake_home),
            Some(""),
            Some(""),
        )
        .unwrap();
        let fallback: Value =
            serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(
            fallback["mcpServers"],
            json!({
                "panyaforge": {
                    "command": fake_exe_str,
                    "args": ["mcp"]
                }
            })
        );
    }

    #[test]
    fn test_detect_installed_clients_none_installed() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("fakehome");
        let empty_bin = tmp.path().join("empty_bin");
        fs::create_dir_all(&fake_home).unwrap();
        fs::create_dir_all(&empty_bin).unwrap();

        let path_env = empty_bin.to_string_lossy().into_owned();
        let detected = detect_installed_clients(Some(&fake_home), Some(&path_env));

        assert_eq!(
            detected,
            vec![
                ("Claude Code".to_string(), false),
                ("Codex".to_string(), false),
                ("Gemini CLI".to_string(), false),
                ("Claude desktop".to_string(), false),
            ]
        );
        let cfg_path = claude_desktop_config_path(&fake_home, Some(&fake_home));
        assert!(!cfg_path.parent().unwrap().exists());
    }

    #[cfg(unix)]
    #[test]
    fn test_detect_installed_clients_mixed_and_read_only() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("fakehome");
        let bin_dir = tmp.path().join("bin");
        fs::create_dir_all(&fake_home).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();

        let logger_script = "#!/bin/sh\necho invoked >> \"$HOME/invoked.log\"\n";
        write_fake_cli(&bin_dir, "claude", logger_script);
        write_fake_cli(&bin_dir, "gemini", logger_script);

        // Non-executable file named `codex` should not be detected as installed.
        let non_exec_codex = bin_dir.join("codex");
        fs::write(&non_exec_codex, logger_script).unwrap();
        let mut perms = fs::metadata(&non_exec_codex).unwrap().permissions();
        perms.set_mode(0o644);
        fs::set_permissions(&non_exec_codex, perms).unwrap();

        let cfg_path = claude_desktop_config_path(&fake_home, Some(&fake_home));
        fs::create_dir_all(cfg_path.parent().unwrap()).unwrap();
        let original = r#"{"mcpServers":{"existing":{"command":"x"}}}"#;
        fs::write(&cfg_path, original).unwrap();

        let path_env = bin_dir.to_string_lossy().into_owned();
        let detected = detect_installed_clients(Some(&fake_home), Some(&path_env));

        assert_eq!(
            detected,
            vec![
                ("Claude Code".to_string(), true),
                ("Codex".to_string(), false),
                ("Gemini CLI".to_string(), true),
                ("Claude desktop".to_string(), true),
            ]
        );
        assert!(!fake_home.join("invoked.log").exists());
        assert_eq!(fs::read_to_string(&cfg_path).unwrap(), original);
        assert!(!cfg_path
            .with_file_name("claude_desktop_config.json.bak")
            .exists());
    }

    #[test]
    fn test_install_mcp_rejects_invalid_server_tag() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("fakehome");
        let cfg_path = claude_desktop_config_path(&fake_home, Some(&fake_home));
        fs::create_dir_all(cfg_path.parent().unwrap()).unwrap();
        let original = r#"{"mcpServers":{}}"#;
        fs::write(&cfg_path, original).unwrap();

        let fake_exe = tmp.path().join("panyaforge");

        for bad_tag in [
            "bad/tag",
            "../escape",
            r"bad\tag",
            "bad\0tag",
            "\0",
            " / ",
        ] {
            let res = install_mcp(
                &["desktop".to_string()],
                Some(&fake_exe),
                Some(&fake_home),
                Some(""),
                Some(bad_tag),
            );
            let err = match res {
                Ok(lines) => {
                    panic!("expected error for server_tag {bad_tag:?}, got Ok({lines:?})")
                }
                Err(e) => e,
            };
            let msg = err.to_string();
            assert!(
                msg.contains("path separators") && msg.contains("null bytes"),
                "unexpected error message for {bad_tag:?}: {msg}"
            );
        }

        // Config must remain untouched after rejected calls.
        assert_eq!(fs::read_to_string(&cfg_path).unwrap(), original);
        assert!(!cfg_path
            .with_file_name("claude_desktop_config.json.bak")
            .exists());
    }

    #[derive(Debug, PartialEq, Eq)]
    enum TomlVal {
        Str(String),
        StrArray(Vec<String>),
    }

    fn parse_toml_basic_string(input: &str) -> Result<(String, &str)> {
        let rest = input
            .strip_prefix('"')
            .ok_or_else(|| anyhow!("expected opening quote in TOML string"))?;
        let mut out = String::new();
        let mut chars = rest.char_indices();
        while let Some((idx, ch)) = chars.next() {
            match ch {
                '"' => return Ok((out, &rest[idx + 1..])),
                '\\' => {
                    let (_, esc) = chars
                        .next()
                        .ok_or_else(|| anyhow!("unterminated escape in TOML string"))?;
                    match esc {
                        '\\' => out.push('\\'),
                        '"' => out.push('"'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        other => bail!("unsupported TOML escape \\{other}"),
                    }
                }
                c => out.push(c),
            }
        }
        bail!("unterminated TOML string")
    }

    type TomlTable = std::collections::BTreeMap<String, TomlVal>;
    type TomlDoc = std::collections::BTreeMap<String, TomlTable>;

    fn parse_simple_toml(src: &str) -> Result<TomlDoc> {
        let mut tables: TomlDoc = TomlDoc::new();
        let mut current_table: Option<String> = None;

        for raw_line in src.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(header) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                let header = header.trim();
                if header.is_empty()
                    || !header
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
                {
                    bail!("invalid TOML table header: {line}");
                }
                current_table = Some(header.to_string());
                tables.entry(header.to_string()).or_default();
                continue;
            }

            let Some(table_name) = current_table.as_ref() else {
                bail!("key-value outside TOML table: {line}");
            };
            let (key, val_raw) = line
                .split_once('=')
                .ok_or_else(|| anyhow!("expected '=' in TOML line: {line}"))?;
            let key = key.trim();
            let val_raw = val_raw.trim();
            if key.is_empty()
                || !key
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
            {
                bail!("invalid TOML key: {key}");
            }

            let parsed_val = if val_raw.starts_with('"') {
                let (s, rem) = parse_toml_basic_string(val_raw)?;
                if !rem.trim().is_empty() {
                    bail!("trailing tokens after TOML string: {rem}");
                }
                TomlVal::Str(s)
            } else if let Some(inner) = val_raw.strip_prefix('[').and_then(|s| s.strip_suffix(']'))
            {
                let mut items = Vec::new();
                let mut cur = inner.trim();
                while !cur.is_empty() {
                    let (item, rem) = parse_toml_basic_string(cur)?;
                    items.push(item);
                    cur = rem.trim();
                    if let Some(after_comma) = cur.strip_prefix(',') {
                        cur = after_comma.trim();
                    } else if !cur.is_empty() {
                        bail!("expected ',' in TOML array: {cur}");
                    }
                }
                TomlVal::StrArray(items)
            } else {
                bail!("unsupported TOML value: {val_raw}");
            };

            let table = tables.entry(table_name.clone()).or_default();
            if table.insert(key.to_string(), parsed_val).is_some() {
                bail!("duplicate TOML key: {key}");
            }
        }
        Ok(tables)
    }

    #[test]
    fn test_generate_mcp_client_configs_all_12_clients_valid() {
        let bin = "/usr/local/bin/panyaforge";
        let port = 4321;
        let configs = generate_mcp_client_configs(bin, port);

        assert_eq!(configs.len(), 12);

        let expected_ids = [
            "claude_desktop",
            "claude_code",
            "codex",
            "cursor",
            "windsurf",
            "antigravity",
            "cline",
            "roo_code",
            "zed",
            "vscode_copilot",
            "gemini_cli",
            "opencode",
        ];
        let actual_ids: Vec<&str> = configs.iter().map(|c| c.client_id.as_str()).collect();
        assert_eq!(actual_ids, expected_ids);

        let http_url = "http://127.0.0.1:4321/mcp";

        for cfg in &configs {
            assert!(!cfg.name.is_empty(), "empty name for {}", cfg.client_id);
            assert!(
                matches!(cfg.transport.as_str(), "stdio" | "streamable_http"),
                "unexpected transport {} for {}",
                cfg.transport,
                cfg.client_id
            );
            assert!(
                matches!(cfg.config_format.as_str(), "json" | "toml" | "cli"),
                "unexpected format {} for {}",
                cfg.config_format,
                cfg.client_id
            );
            assert!(!cfg.config_path_hint.is_empty());
            assert!(!cfg.snippet.is_empty());
            assert!(!cfg.notes_en.is_empty());
            assert!(!cfg.notes_th.is_empty());

            // Verify Serialize / Deserialize round-trip.
            let encoded = serde_json::to_string(cfg).unwrap();
            let decoded: McpClientConfig = serde_json::from_str(&encoded).unwrap();
            assert_eq!(&decoded, cfg);

            match cfg.config_format.as_str() {
                "json" => {
                    let parsed: Value = serde_json::from_str(&cfg.snippet).unwrap_or_else(|e| {
                        panic!("invalid JSON snippet for {}: {e}\n{}", cfg.client_id, cfg.snippet)
                    });
                    match cfg.client_id.as_str() {
                        "claude_desktop" | "cursor" | "windsurf" | "gemini_cli" => {
                            assert_eq!(parsed["mcpServers"]["panyaforge"]["command"], bin);
                            assert_eq!(parsed["mcpServers"]["panyaforge"]["args"], json!(["mcp"]));
                        }
                        "antigravity" => {
                            assert_eq!(cfg.transport, "streamable_http");
                            assert_eq!(parsed["mcpServers"]["panyaforge"]["command"], bin);
                            assert_eq!(parsed["mcpServers"]["panyaforge"]["args"], json!(["mcp"]));
                            assert_eq!(
                                parsed["mcpServers"]["panyaforge-http"]["serverUrl"],
                                http_url
                            );
                        }
                        "cline" => {
                            assert_eq!(parsed["mcpServers"]["panyaforge"]["command"], bin);
                            assert_eq!(parsed["mcpServers"]["panyaforge"]["args"], json!(["mcp"]));
                            assert_eq!(parsed["mcpServers"]["panyaforge"]["disabled"], json!(false));
                            assert_eq!(parsed["mcpServers"]["panyaforge"]["autoApprove"], json!([]));
                        }
                        "roo_code" => {
                            assert_eq!(parsed["mcpServers"]["panyaforge"]["command"], bin);
                            assert_eq!(parsed["mcpServers"]["panyaforge"]["args"], json!(["mcp"]));
                            assert_eq!(parsed["mcpServers"]["panyaforge"]["disabled"], json!(false));
                            assert_eq!(parsed["mcpServers"]["panyaforge"]["alwaysAllow"], json!([]));
                        }
                        "zed" => {
                            assert_eq!(parsed["context_servers"]["panyaforge"]["command"], bin);
                            assert_eq!(
                                parsed["context_servers"]["panyaforge"]["args"],
                                json!(["mcp"])
                            );
                        }
                        "vscode_copilot" => {
                            assert_eq!(parsed["servers"]["panyaforge"]["type"], "stdio");
                            assert_eq!(parsed["servers"]["panyaforge"]["command"], bin);
                            assert_eq!(parsed["servers"]["panyaforge"]["args"], json!(["mcp"]));
                        }
                        "opencode" => {
                            assert_eq!(parsed["mcp"]["panyaforge"]["type"], "local");
                            assert_eq!(
                                parsed["mcp"]["panyaforge"]["command"],
                                json!([bin, "mcp"])
                            );
                            assert_eq!(parsed["mcp"]["panyaforge"]["enabled"], json!(true));
                        }
                        other => panic!("unexpected JSON client: {other}"),
                    }
                }
                "toml" => {
                    assert_eq!(cfg.client_id, "codex");
                    let tables = parse_simple_toml(&cfg.snippet).unwrap_or_else(|e| {
                        panic!("invalid TOML snippet for codex: {e}\n{}", cfg.snippet)
                    });
                    let entry = tables
                        .get("mcp_servers.panyaforge")
                        .expect("missing [mcp_servers.panyaforge]");
                    assert_eq!(entry.get("command"), Some(&TomlVal::Str(bin.to_string())));
                    assert_eq!(
                        entry.get("args"),
                        Some(&TomlVal::StrArray(vec!["mcp".to_string()]))
                    );
                }
                "cli" => {
                    assert_eq!(cfg.client_id, "claude_code");
                    assert!(
                        cfg.snippet
                            .contains(&format!("claude mcp add panyaforge -- {bin} mcp")),
                        "snippet:\n{}",
                        cfg.snippet
                    );
                    assert!(
                        cfg.snippet
                            .contains(&format!("claude mcp add --transport http panyaforge {http_url}")),
                        "snippet:\n{}",
                        cfg.snippet
                    );
                }
                other => panic!("unexpected format: {other}"),
            }
        }
    }

    #[test]
    fn test_generate_mcp_client_configs_escapes_spaces_and_windows_paths() {
        let win_bin = r"C:\Program Files\PanyaForge\panyaforge.exe";
        let configs = generate_mcp_client_configs(win_bin, 8765);
        assert_eq!(configs.len(), 12);

        for cfg in &configs {
            match cfg.config_format.as_str() {
                "json" => {
                    let parsed: Value = serde_json::from_str(&cfg.snippet).unwrap();
                    assert!(parsed.is_object());
                }
                "toml" => {
                    let tables = parse_simple_toml(&cfg.snippet).unwrap();
                    let entry = tables.get("mcp_servers.panyaforge").unwrap();
                    assert_eq!(
                        entry.get("command"),
                        Some(&TomlVal::Str(win_bin.to_string()))
                    );
                }
                "cli" => {
                    assert!(cfg.snippet.contains(&format!("'{win_bin}'")));
                    assert!(cfg.snippet.contains("http://127.0.0.1:8765/mcp"));
                }
                other => panic!("unexpected format: {other}"),
            }
        }
    }

    #[test]
    fn test_generate_vps_mcp_client_configs_all_10_clients_valid_and_bearer_headers() {
        let configs =
            generate_vps_mcp_client_configs("https://brain.example.com", "pf_guest_demo_123")
                .unwrap();

        assert_eq!(configs.len(), 10);

        let expected_ids = [
            "claude_code",
            "codex",
            "cursor",
            "windsurf",
            "antigravity",
            "cline",
            "roo_code",
            "vscode_copilot",
            "gemini_cli",
            "opencode",
        ];
        let actual_ids: Vec<&str> = configs.iter().map(|c| c.client_id.as_str()).collect();
        assert_eq!(actual_ids, expected_ids);

        let expected_url = "https://brain.example.com/mcp";
        let expected_bearer = "Bearer pf_guest_demo_123";

        for cfg in &configs {
            assert!(!cfg.name.is_empty(), "empty name for {}", cfg.client_id);
            assert_eq!(
                cfg.transport, "streamable_http",
                "unexpected transport for {}",
                cfg.client_id
            );
            assert!(
                matches!(cfg.config_format.as_str(), "json" | "toml" | "cli"),
                "unexpected format {} for {}",
                cfg.config_format,
                cfg.client_id
            );
            assert!(!cfg.config_path_hint.is_empty());
            assert!(!cfg.snippet.is_empty());
            assert!(
                cfg.notes_en.contains("scoped guest token")
                    && cfg.notes_en.contains("master token"),
                "missing token guidance in notes_en for {}: {}",
                cfg.client_id,
                cfg.notes_en
            );
            assert!(
                cfg.notes_th.contains("scoped guest token")
                    && cfg.notes_th.contains("master token"),
                "missing token guidance in notes_th for {}: {}",
                cfg.client_id,
                cfg.notes_th
            );

            // Verify Serialize / Deserialize round-trip.
            let encoded = serde_json::to_string(cfg).unwrap();
            let decoded: McpClientConfig = serde_json::from_str(&encoded).unwrap();
            assert_eq!(&decoded, cfg);

            match cfg.config_format.as_str() {
                "json" => {
                    let parsed: Value = serde_json::from_str(&cfg.snippet).unwrap_or_else(|e| {
                        panic!(
                            "invalid JSON snippet for {}: {e}\n{}",
                            cfg.client_id, cfg.snippet
                        )
                    });
                    match cfg.client_id.as_str() {
                        "cursor" => {
                            assert_eq!(parsed["mcpServers"]["panyaforge"]["url"], expected_url);
                            assert_eq!(
                                parsed["mcpServers"]["panyaforge"]["headers"]["Authorization"],
                                expected_bearer
                            );
                        }
                        "windsurf" | "antigravity" => {
                            assert_eq!(
                                parsed["mcpServers"]["panyaforge"]["serverUrl"],
                                expected_url
                            );
                            assert_eq!(
                                parsed["mcpServers"]["panyaforge"]["headers"]["Authorization"],
                                expected_bearer
                            );
                        }
                        "cline" => {
                            assert_eq!(
                                parsed["mcpServers"]["panyaforge"]["type"],
                                "streamableHttp"
                            );
                            assert_eq!(parsed["mcpServers"]["panyaforge"]["url"], expected_url);
                            assert_eq!(
                                parsed["mcpServers"]["panyaforge"]["headers"]["Authorization"],
                                expected_bearer
                            );
                            assert_eq!(
                                parsed["mcpServers"]["panyaforge"]["disabled"],
                                json!(false)
                            );
                            assert_eq!(
                                parsed["mcpServers"]["panyaforge"]["autoApprove"],
                                json!([])
                            );
                        }
                        "roo_code" => {
                            assert_eq!(
                                parsed["mcpServers"]["panyaforge"]["type"],
                                "streamable-http"
                            );
                            assert_eq!(parsed["mcpServers"]["panyaforge"]["url"], expected_url);
                            assert_eq!(
                                parsed["mcpServers"]["panyaforge"]["headers"]["Authorization"],
                                expected_bearer
                            );
                            assert_eq!(
                                parsed["mcpServers"]["panyaforge"]["disabled"],
                                json!(false)
                            );
                            assert_eq!(
                                parsed["mcpServers"]["panyaforge"]["alwaysAllow"],
                                json!([])
                            );
                        }
                        "vscode_copilot" => {
                            assert_eq!(parsed["servers"]["panyaforge"]["type"], "http");
                            assert_eq!(parsed["servers"]["panyaforge"]["url"], expected_url);
                            assert_eq!(
                                parsed["servers"]["panyaforge"]["headers"]["Authorization"],
                                expected_bearer
                            );
                        }
                        "gemini_cli" => {
                            assert_eq!(
                                parsed["mcpServers"]["panyaforge"]["httpUrl"],
                                expected_url
                            );
                            assert_eq!(
                                parsed["mcpServers"]["panyaforge"]["headers"]["Authorization"],
                                expected_bearer
                            );
                        }
                        "opencode" => {
                            assert_eq!(parsed["mcp"]["panyaforge"]["type"], "remote");
                            assert_eq!(parsed["mcp"]["panyaforge"]["url"], expected_url);
                            assert_eq!(
                                parsed["mcp"]["panyaforge"]["headers"]["Authorization"],
                                expected_bearer
                            );
                            assert_eq!(parsed["mcp"]["panyaforge"]["enabled"], json!(true));
                        }
                        other => panic!("unexpected JSON client: {other}"),
                    }
                }
                "toml" => {
                    assert_eq!(cfg.client_id, "codex");
                    let tables = parse_simple_toml(&cfg.snippet).unwrap_or_else(|e| {
                        panic!("invalid TOML snippet for codex: {e}\n{}", cfg.snippet)
                    });
                    let server = tables
                        .get("mcp_servers.panyaforge")
                        .expect("missing [mcp_servers.panyaforge]");
                    assert_eq!(
                        server.get("url"),
                        Some(&TomlVal::Str(expected_url.to_string()))
                    );
                    let headers = tables
                        .get("mcp_servers.panyaforge.http_headers")
                        .expect("missing [mcp_servers.panyaforge.http_headers]");
                    assert_eq!(
                        headers.get("Authorization"),
                        Some(&TomlVal::Str(expected_bearer.to_string()))
                    );
                }
                "cli" => {
                    assert_eq!(cfg.client_id, "claude_code");
                    assert_eq!(
                        cfg.snippet,
                        format!(
                            "claude mcp add --transport http panyaforge {expected_url} --header 'Authorization: {expected_bearer}'"
                        )
                    );
                }
                other => panic!("unexpected format: {other}"),
            }
        }
    }

    #[test]
    fn test_generate_vps_mcp_client_configs_normalizes_mcp_url_and_defaults_blank_token() {
        let cases = [
            ("https://brain.example.com", "https://brain.example.com/mcp"),
            (
                "https://brain.example.com/",
                "https://brain.example.com/mcp",
            ),
            (
                "https://brain.example.com///",
                "https://brain.example.com/mcp",
            ),
            (
                "https://brain.example.com/mcp",
                "https://brain.example.com/mcp",
            ),
            (
                "https://brain.example.com/mcp/",
                "https://brain.example.com/mcp",
            ),
            (
                "https://brain.example.com/team",
                "https://brain.example.com/team/mcp",
            ),
            (
                "https://brain.example.com/team/mcp/",
                "https://brain.example.com/team/mcp",
            ),
            (
                "https://brain.example.com/mcp2",
                "https://brain.example.com/mcp2/mcp",
            ),
            ("http://mcp", "http://mcp/mcp"),
            (
                "http://100.64.0.10:8765/",
                "http://100.64.0.10:8765/mcp",
            ),
        ];

        let expected_default_bearer = "Bearer <YOUR_PANYAFORGE_TOKEN>";
        for (raw_url, expected_url) in cases {
            for blank_token in ["", "   "] {
                let configs = generate_vps_mcp_client_configs(raw_url, blank_token).unwrap();
                assert_eq!(configs.len(), 10);

                let cursor = configs.iter().find(|c| c.client_id == "cursor").unwrap();
                let parsed: Value = serde_json::from_str(&cursor.snippet).unwrap();
                assert_eq!(
                    parsed["mcpServers"]["panyaforge"]["url"], expected_url,
                    "url mismatch for {raw_url}"
                );
                assert_eq!(
                    parsed["mcpServers"]["panyaforge"]["headers"]["Authorization"],
                    expected_default_bearer
                );

                let claude = configs
                    .iter()
                    .find(|c| c.client_id == "claude_code")
                    .unwrap();
                assert!(claude.snippet.contains(expected_url));
                assert!(
                    claude
                        .snippet
                        .contains("'Authorization: Bearer <YOUR_PANYAFORGE_TOKEN>'")
                );
            }
        }

        // Verify special quotes in token_placeholder are safely escaped in JSON, TOML, and CLI.
        let special_token = "tok'with\"quote";
        let special_bearer = format!("Bearer {special_token}");
        let configs =
            generate_vps_mcp_client_configs("https://brain.example.com", special_token).unwrap();
        for cfg in &configs {
            match cfg.config_format.as_str() {
                "json" => {
                    let parsed: Value = serde_json::from_str(&cfg.snippet).unwrap();
                    assert!(parsed.is_object());
                }
                "toml" => {
                    let tables = parse_simple_toml(&cfg.snippet).unwrap();
                    let headers = tables.get("mcp_servers.panyaforge.http_headers").unwrap();
                    assert_eq!(
                        headers.get("Authorization"),
                        Some(&TomlVal::Str(special_bearer.clone()))
                    );
                }
                "cli" => {
                    assert!(cfg.snippet.contains("'Authorization: Bearer tok'\\''with\"quote'"));
                }
                other => panic!("unexpected format: {other}"),
            }
        }
    }

    #[test]
    fn test_generate_vps_mcp_client_configs_rejects_invalid_urls_and_injection() {
        for bad_url in [
            "",
            "   ",
            "brain.example.com",
            "ftp://brain.example.com",
            "javascript:alert(1)",
            "https://",
            "https:///mcp",
            "https://brain.example.com/mcp with space",
            "https://brain.example.com\0evil",
            "https://brain.example.com\nrm -rf /",
            "https://brain.example.com\r\nX-Injected: 1",
            "https://brain.example.com\t/mcp",
            "https://brain.example.com\x1b[31m",
            "https://brain.example.com?token=leak",
            "https://brain.example.com#frag",
        ] {
            assert!(
                generate_vps_mcp_client_configs(bad_url, "pf_guest_ok").is_err(),
                "expected invalid URL to be rejected: {bad_url:?}"
            );
        }

        for bad_token in [
            "tok\0evil",
            "tok\nX-Injected: 1",
            "tok\r\nX-Injected: 1",
            "\n",
            "\r\n",
            "tok\tevil",
            "tok\x1b[31m",
            "tok\x7fevil",
        ] {
            assert!(
                generate_vps_mcp_client_configs("https://brain.example.com", bad_token).is_err(),
                "expected invalid token_placeholder to be rejected: {bad_token:?}"
            );
        }
    }

    #[test]
    fn test_install_cursor_mcp_in_home_safe_upsert_and_preservation() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("home");
        fs::create_dir_all(&fake_home).unwrap();
        let bin = tmp.path().join("panyaforge");
        let bin_str = bin.to_string_lossy().into_owned();

        // Missing ~/.cursor directory -> skip without creating directory or file.
        let skipped = install_cursor_mcp_in_home(&fake_home, &bin).unwrap();
        assert_eq!(skipped.client_id, "cursor");
        assert!(!skipped.installed);
        assert!(!skipped.updated);
        assert!(skipped.backup_path.is_none());
        assert!(!fake_home.join(".cursor").exists());

        // Existing ~/.cursor without mcp.json -> fresh atomic creation.
        let cursor_dir = fake_home.join(".cursor");
        fs::create_dir_all(&cursor_dir).unwrap();
        let created = install_cursor_mcp_in_home(&fake_home, &bin).unwrap();
        assert!(created.installed);
        assert!(!created.updated);
        assert!(created.backup_path.is_none());
        assert_eq!(created.config_path, cursor_dir.join("mcp.json"));
        let created_json: Value =
            serde_json::from_str(&fs::read_to_string(&created.config_path).unwrap()).unwrap();
        assert_eq!(
            created_json,
            json!({
                "mcpServers": {
                    "panyaforge": {
                        "command": bin_str,
                        "args": ["mcp"]
                    }
                }
            })
        );

        // Existing mcp.json with unrelated servers and top-level keys -> preserve all + backup.
        let original = json!({
            "mcpServers": {
                "filesystem": { "command": "npx", "args": ["-y", "server-fs"] },
                "github": { "command": "gh-mcp" },
                "panyaforge": { "command": "/old/path", "args": ["mcp"] }
            },
            "theme": "dark"
        });
        let original_text = serde_json::to_string_pretty(&original).unwrap();
        fs::write(&created.config_path, &original_text).unwrap();

        let new_bin = tmp.path().join("bin").join("panyaforge");
        let new_bin_str = new_bin.to_string_lossy().into_owned();
        let updated = install_cursor_mcp_in_home(&fake_home, &new_bin).unwrap();
        assert!(updated.installed);
        assert!(updated.updated);
        let bak = updated.backup_path.expect("expected backup path");
        assert_eq!(fs::read_to_string(&bak).unwrap(), original_text);

        let merged: Value =
            serde_json::from_str(&fs::read_to_string(&updated.config_path).unwrap()).unwrap();
        assert_eq!(merged["theme"], json!("dark"));
        let servers = merged["mcpServers"].as_object().unwrap();
        assert_eq!(servers.len(), 3);
        assert_eq!(
            servers["filesystem"],
            json!({ "command": "npx", "args": ["-y", "server-fs"] })
        );
        assert_eq!(servers["github"], json!({ "command": "gh-mcp" }));
        assert_eq!(
            servers["panyaforge"],
            json!({ "command": new_bin_str, "args": ["mcp"] })
        );

        // Malformed JSON -> error and original file untouched.
        fs::write(&updated.config_path, "{ invalid json").unwrap();
        assert!(install_cursor_mcp_in_home(&fake_home, &new_bin).is_err());
        assert_eq!(
            fs::read_to_string(&updated.config_path).unwrap(),
            "{ invalid json"
        );
    }

    #[test]
    fn test_install_windsurf_mcp_in_home_safe_upsert_and_preservation() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("home");
        fs::create_dir_all(&fake_home).unwrap();
        let bin = tmp.path().join("panyaforge");
        let bin_str = bin.to_string_lossy().into_owned();

        // Missing ~/.codeium/windsurf directory -> skip without creating directory or file.
        let skipped = install_windsurf_mcp_in_home(&fake_home, &bin).unwrap();
        assert_eq!(skipped.client_id, "windsurf");
        assert!(!skipped.installed);
        assert!(!skipped.updated);
        assert!(skipped.backup_path.is_none());
        assert!(!fake_home.join(".codeium").exists());

        // Existing ~/.codeium/windsurf with unrelated servers -> preserve all + backup.
        let windsurf_dir = fake_home.join(".codeium").join("windsurf");
        fs::create_dir_all(&windsurf_dir).unwrap();
        let cfg_path = windsurf_dir.join("mcp_config.json");
        let original = json!({
            "mcpServers": {
                "postgres": { "command": "pg-mcp", "args": ["--readonly"] }
            },
            "autoStart": true
        });
        let original_text = serde_json::to_string_pretty(&original).unwrap();
        fs::write(&cfg_path, &original_text).unwrap();

        let res = install_windsurf_mcp_in_home(&fake_home, &bin).unwrap();
        assert!(res.installed);
        assert!(res.updated);
        assert_eq!(res.config_path, cfg_path);
        let bak = res.backup_path.expect("expected backup path");
        assert_eq!(bak, windsurf_dir.join("mcp_config.json.bak"));
        assert_eq!(fs::read_to_string(&bak).unwrap(), original_text);

        let merged: Value = serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(merged["autoStart"], json!(true));
        let servers = merged["mcpServers"].as_object().unwrap();
        assert_eq!(servers.len(), 2);
        assert_eq!(
            servers["postgres"],
            json!({ "command": "pg-mcp", "args": ["--readonly"] })
        );
        assert_eq!(
            servers["panyaforge"],
            json!({ "command": bin_str, "args": ["mcp"] })
        );

        // Non-object mcpServers -> error and original file untouched.
        let bad_raw = r#"{"mcpServers": "not-an-object"}"#;
        fs::write(&cfg_path, bad_raw).unwrap();
        assert!(install_windsurf_mcp_in_home(&fake_home, &bin).is_err());
        assert_eq!(fs::read_to_string(&cfg_path).unwrap(), bad_raw);

        // Empty binary path -> rejected.
        assert!(install_windsurf_mcp_in_home(&fake_home, Path::new("")).is_err());
    }

    #[test]
    fn test_install_zed_mcp_in_home_safe_upsert_and_preservation() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("home");
        fs::create_dir_all(&fake_home).unwrap();
        let bin = tmp.path().join("panyaforge");
        let bin_str = bin.to_string_lossy().into_owned();

        // Missing ~/.config/zed directory -> skip without creating directory or file.
        let skipped = install_zed_mcp_in_home(&fake_home, &bin).unwrap();
        assert_eq!(skipped.client_id, "zed");
        assert_eq!(skipped.name, "Zed");
        assert!(!skipped.installed);
        assert!(!skipped.updated);
        assert!(skipped.backup_path.is_none());
        assert!(!fake_home.join(".config").exists());

        // Existing ~/.config/zed without settings.json -> fresh atomic creation.
        let zed_dir = fake_home.join(".config").join("zed");
        fs::create_dir_all(&zed_dir).unwrap();
        let created = install_zed_mcp_in_home(&fake_home, &bin).unwrap();
        assert!(created.installed);
        assert!(!created.updated);
        assert!(created.backup_path.is_none());
        assert_eq!(created.config_path, zed_dir.join("settings.json"));
        let created_json: Value =
            serde_json::from_str(&fs::read_to_string(&created.config_path).unwrap()).unwrap();
        assert_eq!(
            created_json,
            json!({
                "context_servers": {
                    "panyaforge": {
                        "source": "custom",
                        "command": bin_str,
                        "args": ["mcp"],
                        "env": {}
                    }
                }
            })
        );

        // Existing settings.json with unrelated Zed settings and sibling context_servers -> preserve all + backup.
        let original = json!({
            "theme": "One Dark",
            "buffer_font_size": 14,
            "context_servers": {
                "existing-server": {
                    "command": {
                        "path": "/usr/local/bin/other",
                        "args": ["--stdio"],
                        "env": { "FOO": "bar" }
                    }
                },
                "panyaforge": {
                    "command": {
                        "path": "/old/panyaforge",
                        "args": ["mcp"],
                        "env": {}
                    }
                }
            }
        });
        let original_text = serde_json::to_string_pretty(&original).unwrap();
        fs::write(&created.config_path, &original_text).unwrap();

        let new_bin = tmp.path().join("bin").join("panyaforge");
        let new_bin_str = new_bin.to_string_lossy().into_owned();
        let updated = install_zed_mcp_in_home(&fake_home, &new_bin).unwrap();
        assert!(updated.installed);
        assert!(updated.updated);
        let bak = updated.backup_path.expect("expected backup path");
        assert_eq!(bak, zed_dir.join("settings.json.bak"));
        assert_eq!(fs::read_to_string(&bak).unwrap(), original_text);

        let merged_raw = fs::read_to_string(&updated.config_path).unwrap();
        let merged: Value = serde_json::from_str(&merged_raw).unwrap();
        assert_eq!(merged["theme"], json!("One Dark"));
        assert_eq!(merged["buffer_font_size"], json!(14));
        let servers = merged["context_servers"].as_object().unwrap();
        assert_eq!(servers.len(), 2);
        assert_eq!(servers["existing-server"], original["context_servers"]["existing-server"]);
        assert_eq!(
            servers["panyaforge"],
            json!({
                "source": "custom",
                "command": new_bin_str,
                "args": ["mcp"],
                "env": {}
            })
        );

        // Idempotent repeat install yields identical JSON.
        let repeat = install_zed_mcp_in_home(&fake_home, &new_bin).unwrap();
        assert!(repeat.installed);
        assert!(repeat.updated);
        assert_eq!(fs::read_to_string(&updated.config_path).unwrap(), merged_raw);

        // Non-object context_servers -> error and original file untouched.
        let bad_section = r#"{"context_servers": ["not-an-object"]}"#;
        fs::write(&updated.config_path, bad_section).unwrap();
        assert!(install_zed_mcp_in_home(&fake_home, &new_bin).is_err());
        assert_eq!(
            fs::read_to_string(&updated.config_path).unwrap(),
            bad_section
        );

        // Malformed JSON -> error and original file untouched.
        fs::write(&updated.config_path, "{ broken zed").unwrap();
        assert!(install_zed_mcp_in_home(&fake_home, &new_bin).is_err());
        assert_eq!(
            fs::read_to_string(&updated.config_path).unwrap(),
            "{ broken zed"
        );

        // Empty binary path -> rejected.
        assert!(install_zed_mcp_in_home(&fake_home, Path::new("")).is_err());
    }

    #[test]
    fn test_install_opencode_mcp_in_home_safe_upsert_and_preservation() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("home");
        fs::create_dir_all(&fake_home).unwrap();
        let bin = tmp.path().join("panyaforge");
        let bin_str = bin.to_string_lossy().into_owned();

        // Missing ~/.config/opencode directory -> skip without creating directory or file.
        let skipped = install_opencode_mcp_in_home(&fake_home, &bin).unwrap();
        assert_eq!(skipped.client_id, "opencode");
        assert_eq!(skipped.name, "OpenCode");
        assert!(!skipped.installed);
        assert!(!skipped.updated);
        assert!(skipped.backup_path.is_none());
        assert!(!fake_home.join(".config").exists());

        // Existing ~/.config/opencode without opencode.json -> fresh atomic creation.
        let opencode_dir = fake_home.join(".config").join("opencode");
        fs::create_dir_all(&opencode_dir).unwrap();
        let created = install_opencode_mcp_in_home(&fake_home, &bin).unwrap();
        assert!(created.installed);
        assert!(!created.updated);
        assert!(created.backup_path.is_none());
        assert_eq!(created.config_path, opencode_dir.join("opencode.json"));
        let created_json: Value =
            serde_json::from_str(&fs::read_to_string(&created.config_path).unwrap()).unwrap();
        assert_eq!(
            created_json,
            json!({
                "mcp": {
                    "panyaforge": {
                        "type": "local",
                        "command": [bin_str, "mcp"],
                        "enabled": true
                    }
                }
            })
        );

        // Existing opencode.json with unrelated keys and sibling mcp entry -> preserve all + backup.
        let original = json!({
            "$schema": "https://opencode.ai/config.json",
            "model": "anthropic/claude-sonnet-4-5",
            "mcp": {
                "filesystem": {
                    "type": "local",
                    "command": ["npx", "-y", "server-fs"],
                    "enabled": true
                },
                "panyaforge": {
                    "type": "local",
                    "command": ["/old/panyaforge", "mcp"],
                    "enabled": false
                }
            }
        });
        let original_text = serde_json::to_string_pretty(&original).unwrap();
        fs::write(&created.config_path, &original_text).unwrap();

        let new_bin = tmp.path().join("bin").join("panyaforge");
        let new_bin_str = new_bin.to_string_lossy().into_owned();
        let updated = install_opencode_mcp_in_home(&fake_home, &new_bin).unwrap();
        assert!(updated.installed);
        assert!(updated.updated);
        let bak = updated.backup_path.expect("expected backup path");
        assert_eq!(bak, opencode_dir.join("opencode.json.bak"));
        assert_eq!(fs::read_to_string(&bak).unwrap(), original_text);

        let merged_raw = fs::read_to_string(&updated.config_path).unwrap();
        let merged: Value = serde_json::from_str(&merged_raw).unwrap();
        assert_eq!(merged["$schema"], json!("https://opencode.ai/config.json"));
        assert_eq!(merged["model"], json!("anthropic/claude-sonnet-4-5"));
        let servers = merged["mcp"].as_object().unwrap();
        assert_eq!(servers.len(), 2);
        assert_eq!(servers["filesystem"], original["mcp"]["filesystem"]);
        assert_eq!(
            servers["panyaforge"],
            json!({
                "type": "local",
                "command": [new_bin_str, "mcp"],
                "enabled": true
            })
        );

        // Idempotent repeat install yields identical JSON.
        let repeat = install_opencode_mcp_in_home(&fake_home, &new_bin).unwrap();
        assert!(repeat.installed);
        assert!(repeat.updated);
        assert_eq!(fs::read_to_string(&updated.config_path).unwrap(), merged_raw);

        // Non-object mcp -> error and original file untouched.
        let bad_section = r#"{"mcp": "not-an-object"}"#;
        fs::write(&updated.config_path, bad_section).unwrap();
        assert!(install_opencode_mcp_in_home(&fake_home, &new_bin).is_err());
        assert_eq!(
            fs::read_to_string(&updated.config_path).unwrap(),
            bad_section
        );

        // Malformed JSON -> error and original file untouched.
        fs::write(&updated.config_path, "{ broken opencode").unwrap();
        assert!(install_opencode_mcp_in_home(&fake_home, &new_bin).is_err());
        assert_eq!(
            fs::read_to_string(&updated.config_path).unwrap(),
            "{ broken opencode"
        );

        // Empty binary path -> rejected.
        assert!(install_opencode_mcp_in_home(&fake_home, Path::new("")).is_err());
    }

    #[test]
    fn test_install_extended_mcp_clients_in_home_mixed_installed_and_skipped() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("home");
        fs::create_dir_all(&fake_home).unwrap();
        let bin = tmp.path().join("panyaforge");
        let bin_str = bin.to_string_lossy().into_owned();

        // Empty home -> all 4 clients cleanly skipped and no dirs created.
        let all_skipped = install_extended_mcp_clients_in_home(&fake_home, &bin).unwrap();
        assert_eq!(all_skipped.len(), 4);
        let ids: Vec<&str> = all_skipped.iter().map(|r| r.client_id.as_str()).collect();
        assert_eq!(ids, ["cursor", "windsurf", "zed", "opencode"]);
        assert!(all_skipped.iter().all(|r| !r.installed && !r.updated && r.backup_path.is_none()));
        assert!(!fake_home.join(".cursor").exists());
        assert!(!fake_home.join(".codeium").exists());
        assert!(!fake_home.join(".config").exists());

        // Populate Cursor (fresh), Zed (existing settings), and OpenCode (existing config); omit Windsurf.
        let cursor_dir = fake_home.join(".cursor");
        let zed_dir = fake_home.join(".config").join("zed");
        let opencode_dir = fake_home.join(".config").join("opencode");
        fs::create_dir_all(&cursor_dir).unwrap();
        fs::create_dir_all(&zed_dir).unwrap();
        fs::create_dir_all(&opencode_dir).unwrap();

        let zed_original = r#"{"telemetry":{"metrics":false}}"#;
        let opencode_original = r#"{"theme":"system"}"#;
        fs::write(zed_dir.join("settings.json"), zed_original).unwrap();
        fs::write(opencode_dir.join("opencode.json"), opencode_original).unwrap();

        let results = install_extended_mcp_clients_in_home(&fake_home, &bin).unwrap();
        assert_eq!(results.len(), 4);

        // Cursor: installed fresh, no backup.
        assert_eq!(results[0].client_id, "cursor");
        assert!(results[0].installed);
        assert!(!results[0].updated);
        assert!(results[0].backup_path.is_none());
        let cursor_json: Value =
            serde_json::from_str(&fs::read_to_string(&results[0].config_path).unwrap()).unwrap();
        assert_eq!(
            cursor_json["mcpServers"]["panyaforge"],
            json!({ "command": bin_str, "args": ["mcp"] })
        );

        // Windsurf: skipped cleanly, directory not created.
        assert_eq!(results[1].client_id, "windsurf");
        assert!(!results[1].installed);
        assert!(!results[1].updated);
        assert!(results[1].backup_path.is_none());
        assert!(!fake_home.join(".codeium").exists());

        // Zed: installed + updated + backup + preserved keys.
        assert_eq!(results[2].client_id, "zed");
        assert!(results[2].installed);
        assert!(results[2].updated);
        let zed_bak = results[2].backup_path.as_ref().expect("expected zed backup");
        assert_eq!(fs::read_to_string(zed_bak).unwrap(), zed_original);
        let zed_json: Value =
            serde_json::from_str(&fs::read_to_string(&results[2].config_path).unwrap()).unwrap();
        assert_eq!(zed_json["telemetry"], json!({ "metrics": false }));
        assert_eq!(
            zed_json["context_servers"]["panyaforge"],
            json!({
                "source": "custom",
                "command": bin_str,
                "args": ["mcp"],
                "env": {}
            })
        );

        // OpenCode: installed + updated + backup + preserved keys.
        assert_eq!(results[3].client_id, "opencode");
        assert!(results[3].installed);
        assert!(results[3].updated);
        let opencode_bak = results[3]
            .backup_path
            .as_ref()
            .expect("expected opencode backup");
        assert_eq!(fs::read_to_string(opencode_bak).unwrap(), opencode_original);
        let opencode_json: Value =
            serde_json::from_str(&fs::read_to_string(&results[3].config_path).unwrap()).unwrap();
        assert_eq!(opencode_json["theme"], json!("system"));
        assert_eq!(
            opencode_json["mcp"]["panyaforge"],
            json!({
                "type": "local",
                "command": [bin_str, "mcp"],
                "enabled": true
            })
        );
    }

    fn list_tmp_files(dir: &Path) -> Vec<String> {
        fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".tmp"))
            .collect()
    }

    #[test]
    fn test_corrupted_json_config_preserved_untouched_on_error() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("home");
        let bin = tmp.path().join("panyaforge");

        let cursor_dir = fake_home.join(".cursor");
        let windsurf_dir = fake_home.join(".codeium").join("windsurf");
        let zed_dir = fake_home.join(".config").join("zed");
        let opencode_dir = fake_home.join(".config").join("opencode");
        let claude_cfg = claude_desktop_config_path(&fake_home, Some(&fake_home));
        for dir in [
            cursor_dir.as_path(),
            windsurf_dir.as_path(),
            zed_dir.as_path(),
            opencode_dir.as_path(),
            claude_cfg.parent().unwrap(),
        ] {
            fs::create_dir_all(dir).unwrap();
        }

        // Truncated JSON in Cursor.
        let cursor_cfg = cursor_dir.join("mcp.json");
        let bad_cursor = b"{\n  \"mcpServers\": {\n    \"keep\": {\"command\": \"x\"";
        fs::write(&cursor_cfg, bad_cursor).unwrap();
        let err = install_cursor_mcp_in_home(&fake_home, &bin).unwrap_err();
        assert!(
            err.to_string().contains("invalid JSON syntax"),
            "unexpected error: {err}"
        );
        assert_eq!(fs::read(&cursor_cfg).unwrap(), bad_cursor);
        assert!(!cursor_dir.join("mcp.json.bak").exists());
        assert!(list_tmp_files(&cursor_dir).is_empty());

        // Non-object root JSON in Windsurf.
        let windsurf_cfg = windsurf_dir.join("mcp_config.json");
        let bad_windsurf = b"[\"not\", \"an\", \"object\"]";
        fs::write(&windsurf_cfg, bad_windsurf).unwrap();
        let err = install_windsurf_mcp_in_home(&fake_home, &bin).unwrap_err();
        assert!(
            err.to_string().contains("JSON object"),
            "unexpected error: {err}"
        );
        assert_eq!(fs::read(&windsurf_cfg).unwrap(), bad_windsurf);
        assert!(!windsurf_dir.join("mcp_config.json.bak").exists());
        assert!(list_tmp_files(&windsurf_dir).is_empty());

        // Invalid UTF-8 bytes in Zed settings.json.
        let zed_cfg = zed_dir.join("settings.json");
        let bad_utf8: &[u8] = &[0xff, 0xfe, 0x7b, 0x7d];
        fs::write(&zed_cfg, bad_utf8).unwrap();
        let err = install_zed_mcp_in_home(&fake_home, &bin).unwrap_err();
        assert!(
            err.to_string().contains("invalid UTF-8"),
            "unexpected error: {err}"
        );
        assert_eq!(fs::read(&zed_cfg).unwrap(), bad_utf8);
        assert!(!zed_dir.join("settings.json.bak").exists());
        assert!(list_tmp_files(&zed_dir).is_empty());

        // Trailing garbage JSON in OpenCode and Claude Desktop.
        let opencode_cfg = opencode_dir.join("opencode.json");
        let bad_opencode = b"{\"mcp\": {}} trailing garbage";
        fs::write(&opencode_cfg, bad_opencode).unwrap();
        assert!(install_opencode_mcp_in_home(&fake_home, &bin).is_err());
        assert_eq!(fs::read(&opencode_cfg).unwrap(), bad_opencode);
        assert!(!opencode_dir.join("opencode.json.bak").exists());
        assert!(list_tmp_files(&opencode_dir).is_empty());

        fs::write(&claude_cfg, bad_utf8).unwrap();
        let lines = install_mcp(
            &["desktop".to_string()],
            Some(&bin),
            Some(&fake_home),
            Some(""),
            None,
        )
        .unwrap();
        assert!(lines[0].contains("config left untouched"), "{}", lines[0]);
        assert_eq!(fs::read(&claude_cfg).unwrap(), bad_utf8);
        assert!(!claude_cfg
            .with_file_name("claude_desktop_config.json.bak")
            .exists());
        assert!(list_tmp_files(claude_cfg.parent().unwrap()).is_empty());
    }

    #[test]
    fn test_corrupted_codex_toml_config_preserved_untouched_on_error() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("home");
        let codex_dir = fake_home.join(".codex");
        fs::create_dir_all(&codex_dir).unwrap();
        let cfg_path = codex_dir.join("config.toml");
        let bak_path = codex_dir.join("config.toml.bak");
        let bin = tmp.path().join("panyaforge");

        let corrupted_cases: &[(&str, &[u8])] = &[
            ("unclosed table header", b"[mcp_servers.panyaforge\ncommand = \"x\"\n"),
            ("unclosed basic string", b"model = \"gpt-5\n"),
            ("unclosed array", b"[mcp_servers.other]\nargs = [\"mcp\", \"--stdio\"\n"),
            ("unclosed inline table", b"[mcp_servers.other]\nenv = { FOO = \"bar\"\n"),
            ("missing equals", b"this is not valid toml\n"),
            ("invalid escape", b"model = \"bad\\qescape\"\n"),
            ("bare unquoted word", b"model = gpt5\n"),
            (
                "duplicate table header",
                b"[mcp_servers.panyaforge]\ncommand = \"a\"\n\n[mcp_servers.panyaforge]\ncommand = \"b\"\n",
            ),
            ("conflicting non-table mcp_servers", b"mcp_servers = \"broken\"\n"),
            ("invalid UTF-8", &[0xff, 0xfe, 0x00, 0x61]),
        ];

        for (label, raw_bytes) in corrupted_cases {
            fs::write(&cfg_path, raw_bytes).unwrap();
            let err = match install_codex_mcp_in_home(&fake_home, &bin) {
                Ok(res) => {
                    panic!("expected error for corrupted TOML case {label}, got Ok({res:?})")
                }
                Err(e) => e,
            };
            let msg = err.to_string();
            assert!(
                msg.contains("invalid TOML syntax") || msg.contains("invalid UTF-8"),
                "unexpected error for {label}: {msg}"
            );
            assert_eq!(
                fs::read(&cfg_path).unwrap(),
                *raw_bytes,
                "corrupted TOML must be preserved untouched for case: {label}"
            );
            assert!(
                !bak_path.exists(),
                "no backup should be created on parse error for case: {label}"
            );
            assert!(
                list_tmp_files(&codex_dir).is_empty(),
                "no temp files should remain for case: {label}"
            );
        }
    }

    #[test]
    fn test_atomic_write_and_bak_backup_preservation_for_json_and_toml() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("home");
        fs::create_dir_all(&fake_home).unwrap();
        let bin = tmp.path().join("panyaforge");
        let bin_str = bin.to_string_lossy().into_owned();

        // Missing ~/.codex -> skipped without creating directory.
        let skipped = install_codex_mcp_in_home(&fake_home, &bin).unwrap();
        assert_eq!(skipped.client_id, "codex");
        assert!(!skipped.installed);
        assert!(!fake_home.join(".codex").exists());

        // Fresh ~/.codex -> atomic creation, no backup, no leftover temp files.
        let codex_dir = fake_home.join(".codex");
        fs::create_dir_all(&codex_dir).unwrap();
        let created = install_codex_mcp_in_home(&fake_home, &bin).unwrap();
        assert!(created.installed);
        assert!(!created.updated);
        assert!(created.backup_path.is_none());
        assert!(list_tmp_files(&codex_dir).is_empty());

        let created_toml = fs::read_to_string(&created.config_path).unwrap();
        let parsed = parse_simple_toml(&created_toml).unwrap();
        let entry = parsed.get("mcp_servers.panyaforge").unwrap();
        assert_eq!(entry.get("command"), Some(&TomlVal::Str(bin_str)));
        assert_eq!(
            entry.get("args"),
            Some(&TomlVal::StrArray(vec!["mcp".to_string()]))
        );

        // Rich existing Codex config with comments, inline table, multiline array, sibling servers,
        // and custom sub-table -> preserved along with exact `.bak` backup and permissions.
        let original_toml = concat!(
            "# User Codex configuration\n",
            "model = \"o3\"\n",
            "approval_policy = \"on-request\"\n",
            "hide_agent_reasoning = true\n",
            "\n",
            "[mcp_servers.other]\n",
            "command = \"/usr/local/bin/other\"\n",
            "args = [\n",
            "  \"serve\",\n",
            "  \"--stdio\",\n",
            "]\n",
            "env = { MODE = \"fast\", RETRIES = 3 }\n",
            "\n",
            "[mcp_servers.panyaforge]\n",
            "command = \"/old/panyaforge\"\n",
            "args = [\"legacy\"]\n",
            "startup_timeout_sec = 30\n",
            "\n",
            "[mcp_servers.panyaforge.env]\n",
            "PANYAFORGE_NO_OPEN = \"1\"\n",
        );
        fs::write(&created.config_path, original_toml).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&created.config_path).unwrap().permissions();
            perms.set_mode(0o600);
            fs::set_permissions(&created.config_path, perms).unwrap();
        }

        let new_bin = tmp.path().join("bin").join("panyaforge");
        let new_bin_str = new_bin.to_string_lossy().into_owned();
        let updated = install_codex_mcp_in_home(&fake_home, &new_bin).unwrap();
        assert!(updated.installed);
        assert!(updated.updated);
        let bak_path = updated.backup_path.expect("expected config.toml.bak");
        assert_eq!(bak_path, codex_dir.join("config.toml.bak"));
        assert_eq!(fs::read_to_string(&bak_path).unwrap(), original_toml);
        assert!(list_tmp_files(&codex_dir).is_empty());

        let updated_toml = fs::read_to_string(&updated.config_path).unwrap();
        assert!(updated_toml.contains("# User Codex configuration"));
        assert!(updated_toml.contains("model = \"o3\""));
        assert!(updated_toml.contains("[mcp_servers.other]"));
        assert!(updated_toml.contains("env = { MODE = \"fast\", RETRIES = 3 }"));
        assert!(updated_toml.contains("startup_timeout_sec = 30"));
        assert!(updated_toml.contains("[mcp_servers.panyaforge.env]"));
        assert!(updated_toml.contains("PANYAFORGE_NO_OPEN = \"1\""));
        assert!(updated_toml.contains(&format!("command = {}", toml_basic_string(&new_bin_str))));
        assert!(updated_toml.contains("args = [\"mcp\"]"));
        assert!(!updated_toml.contains("/old/panyaforge"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&updated.config_path).unwrap().permissions().mode() & 0o777,
                0o600
            );
            assert_eq!(
                fs::metadata(&bak_path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }

        // Verify JSON atomic write + `.bak` preservation leaves zero `.tmp` files.
        let cursor_dir = fake_home.join(".cursor");
        fs::create_dir_all(&cursor_dir).unwrap();
        let cursor_cfg = cursor_dir.join("mcp.json");
        let cursor_orig = "{\n  \"theme\": \"dark\",\n  \"mcpServers\": {\"keep\": {\"command\": \"x\"}}\n}\n";
        fs::write(&cursor_cfg, cursor_orig).unwrap();

        let cursor_res = install_cursor_mcp_in_home(&fake_home, &new_bin).unwrap();
        assert!(cursor_res.installed && cursor_res.updated);
        let cursor_bak = cursor_res.backup_path.expect("expected mcp.json.bak");
        assert_eq!(fs::read_to_string(&cursor_bak).unwrap(), cursor_orig);
        assert!(list_tmp_files(&cursor_dir).is_empty());
    }

    #[test]
    fn test_rejects_nul_newline_and_control_char_binary_paths_and_urls() {
        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("home");
        let cursor_dir = fake_home.join(".cursor");
        let codex_dir = fake_home.join(".codex");
        let claude_cfg = claude_desktop_config_path(&fake_home, Some(&fake_home));
        fs::create_dir_all(&cursor_dir).unwrap();
        fs::create_dir_all(&codex_dir).unwrap();
        fs::create_dir_all(claude_cfg.parent().unwrap()).unwrap();

        let cursor_cfg = cursor_dir.join("mcp.json");
        let codex_cfg = codex_dir.join("config.toml");
        let orig_json = "{\"mcpServers\": {}}\n";
        let orig_toml = "model = \"o3\"\n";
        fs::write(&cursor_cfg, orig_json).unwrap();
        fs::write(&codex_cfg, orig_toml).unwrap();
        fs::write(&claude_cfg, orig_json).unwrap();

        let bad_bins = [
            "/usr/local/bin/panya\0forge",
            "/usr/local/bin/panyaforge\nrm -rf /",
            "/usr/local/bin/panyaforge\r\n",
            "/usr/local/bin/panya\tforge",
            "/usr/local/bin/panya\x1b[31mforge",
            "   ",
            "",
        ];

        for bad in bad_bins {
            let bad_path = Path::new(bad);
            assert!(
                validate_bin_path_str(bad).is_err(),
                "expected validate_bin_path_str to reject {bad:?}"
            );
            assert!(
                install_mcp(
                    &["desktop".to_string()],
                    Some(bad_path),
                    Some(&fake_home),
                    Some(""),
                    None,
                )
                .is_err(),
                "expected install_mcp to reject {bad:?}"
            );
            assert!(
                install_cursor_mcp_in_home(&fake_home, bad_path).is_err(),
                "expected cursor installer to reject {bad:?}"
            );
            assert!(
                install_codex_mcp_in_home(&fake_home, bad_path).is_err(),
                "expected codex installer to reject {bad:?}"
            );

            // Snippet generator must fall back safely and never emit control chars or injected lines.
            let snippets = generate_mcp_client_configs(bad, 8765);
            assert_eq!(snippets.len(), 12);
            for cfg in &snippets {
                assert!(
                    !cfg.snippet.contains('\0')
                        && !cfg.snippet.contains('\r')
                        && !cfg.snippet.contains("rm -rf"),
                    "unsafe snippet generated for {} with {bad:?}: {}",
                    cfg.client_id,
                    cfg.snippet
                );
            }
        }

        // Also reject control characters / newlines in server_tag.
        let good_bin = tmp.path().join("panyaforge");
        for bad_tag in ["tag\nname", "tag\r\n", "tag\tname", "tag\x1bname"] {
            assert!(
                install_mcp(
                    &["desktop".to_string()],
                    Some(&good_bin),
                    Some(&fake_home),
                    Some(""),
                    Some(bad_tag),
                )
                .is_err(),
                "expected install_mcp to reject server_tag {bad_tag:?}"
            );
        }

        // All existing configs must remain completely untouched after rejections.
        assert_eq!(fs::read_to_string(&cursor_cfg).unwrap(), orig_json);
        assert_eq!(fs::read_to_string(&codex_cfg).unwrap(), orig_toml);
        assert_eq!(fs::read_to_string(&claude_cfg).unwrap(), orig_json);
        assert!(!cursor_dir.join("mcp.json.bak").exists());
        assert!(!codex_dir.join("config.toml.bak").exists());

        // URL validator accepts clean HTTP(S) URLs and rejects NUL/newlines/control chars/bad schemes.
        assert_eq!(
            validate_mcp_url("http://127.0.0.1:8765/mcp").unwrap(),
            "http://127.0.0.1:8765/mcp"
        );
        assert_eq!(
            validate_mcp_url("https://mcp.example.com/v1").unwrap(),
            "https://mcp.example.com/v1"
        );
        for bad_url in [
            "http://127.0.0.1:8765/mcp\0evil",
            "http://127.0.0.1:8765/mcp\nrm -rf /",
            "http://127.0.0.1:8765/mcp\r\nX-Injected: 1",
            "http://127.0.0.1:8765/mcp with space",
            "file:///etc/passwd",
            "http:///no-host",
            "",
        ] {
            assert!(
                validate_mcp_url(bad_url).is_err(),
                "expected validate_mcp_url to reject {bad_url:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_symlink_config_outside_parent_rejected_and_preserved() {
        use std::os::unix::fs::symlink;

        let tmp = tempdir().unwrap();
        let fake_home = tmp.path().join("home");
        let outside = tmp.path().join("outside");
        let cursor_dir = fake_home.join(".cursor");
        let codex_dir = fake_home.join(".codex");
        let claude_cfg = claude_desktop_config_path(&fake_home, Some(&fake_home));
        for dir in [
            outside.as_path(),
            cursor_dir.as_path(),
            codex_dir.as_path(),
            claude_cfg.parent().unwrap(),
        ] {
            fs::create_dir_all(dir).unwrap();
        }

        let bin = tmp.path().join("panyaforge");

        // External JSON & TOML targets outside expected config directories.
        let outside_json = outside.join("secret.json");
        let outside_toml = outside.join("secret.toml");
        let secret_json = "{\"secret\": true}\n";
        let secret_toml = "secret = true\n";
        fs::write(&outside_json, secret_json).unwrap();
        fs::write(&outside_toml, secret_toml).unwrap();

        let cursor_link = cursor_dir.join("mcp.json");
        let codex_link = codex_dir.join("config.toml");
        symlink(&outside_json, &cursor_link).unwrap();
        symlink(&outside_toml, &codex_link).unwrap();
        symlink(&outside_json, &claude_cfg).unwrap();

        let cursor_err = install_cursor_mcp_in_home(&fake_home, &bin).unwrap_err();
        assert!(
            cursor_err.to_string().contains("symlink"),
            "unexpected error: {cursor_err}"
        );
        let codex_err = install_codex_mcp_in_home(&fake_home, &bin).unwrap_err();
        assert!(
            codex_err.to_string().contains("symlink"),
            "unexpected error: {codex_err}"
        );
        let desktop_lines = install_mcp(
            &["desktop".to_string()],
            Some(&bin),
            Some(&fake_home),
            Some(""),
            None,
        )
        .unwrap();
        assert!(
            desktop_lines[0].contains("config left untouched")
                && desktop_lines[0].contains("symlink"),
            "{}",
            desktop_lines[0]
        );

        assert_eq!(fs::read_to_string(&outside_json).unwrap(), secret_json);
        assert_eq!(fs::read_to_string(&outside_toml).unwrap(), secret_toml);
        assert!(list_tmp_files(&cursor_dir).is_empty());
        assert!(list_tmp_files(&codex_dir).is_empty());

        // Dangling symlink pointing outside parent must also be refused.
        fs::remove_file(&cursor_link).unwrap();
        symlink(outside.join("does_not_exist.json"), &cursor_link).unwrap();
        assert!(install_cursor_mcp_in_home(&fake_home, &bin).is_err());
        assert!(!outside.join("does_not_exist.json").exists());

        // Symlinked `.bak` file pointing outside must be refused without overwriting target.
        fs::remove_file(&cursor_link).unwrap();
        fs::write(&cursor_link, "{\"mcpServers\": {}}\n").unwrap();
        let bak_link = cursor_dir.join("mcp.json.bak");
        symlink(&outside_json, &bak_link).unwrap();
        let bak_err = install_cursor_mcp_in_home(&fake_home, &bin).unwrap_err();
        assert!(
            bak_err.to_string().contains("symlink backup"),
            "unexpected error: {bak_err}"
        );
        assert_eq!(fs::read_to_string(&outside_json).unwrap(), secret_json);

        // Intra-directory symlink pointing to a sibling file inside parent is allowed safely.
        fs::remove_file(&bak_link).unwrap();
        fs::remove_file(&cursor_link).unwrap();
        let real_local = cursor_dir.join("real_mcp.json");
        fs::write(&real_local, "{\"mcpServers\": {\"keep\": {\"command\": \"x\"}}}\n").unwrap();
        symlink(&real_local, &cursor_link).unwrap();

        let ok = install_cursor_mcp_in_home(&fake_home, &bin).unwrap();
        assert!(ok.installed && ok.updated);
        assert!(fs::symlink_metadata(&cursor_link)
            .unwrap()
            .file_type()
            .is_symlink());
        let merged: Value = serde_json::from_str(&fs::read_to_string(&real_local).unwrap()).unwrap();
        assert!(merged["mcpServers"]["keep"].is_object());
        assert!(merged["mcpServers"]["panyaforge"].is_object());
        assert!(list_tmp_files(&cursor_dir).is_empty());
    }

    #[test]
    fn test_generated_client_guidance_mentions_beyond_paper_mcp_tools() {
        const EXPECTED_ENTRIES: [&str; 14] = [
            "panyaforge_code_impact",
            "panyaforge_explain_why",
            "panyaforge_feedback_log",
            "panyaforge_flywheel_run",
            "panyaforge_run_benchmark",
            "panyaforge_verify_answer",
            "panyaforge_budget_pack",
            "panyaforge_sync_bundle",
            "panyaforge_hippo_graph",
            "panyaforge_prospective_prefetch",
            "panyaforge://brain/gaps",
            "panyaforge://brain/workflows",
            "panyaforge-hippo",
            "panyaforge-prospective",
        ];
        const EXPECTED_COUNTS_EN: [&str; 4] = [
            "62 MCP tools",
            "31 resources",
            "19 prompts",
            "6 Beyond-Paper models",
        ];
        const EXPECTED_COUNTS_TH: [&str; 4] = [
            "62 เครื่องมือ MCP",
            "31 ทรัพยากร",
            "19 พรอมป์ต์",
            "6 โมเดลกลุ่ม Beyond-Paper",
        ];

        let local_configs = generate_mcp_client_configs("/usr/local/bin/panyaforge", 8765);
        assert_eq!(local_configs.len(), 12);

        let vps_configs =
            generate_vps_mcp_client_configs("https://brain.example.com", "pf_guest_demo_123")
                .unwrap();
        assert_eq!(vps_configs.len(), 10);

        for cfg in local_configs.iter().chain(vps_configs.iter()) {
            for entry in EXPECTED_ENTRIES {
                assert!(
                    cfg.notes_en.contains(entry),
                    "notes_en for {} ({}) missing Beyond-Paper entry {entry}: {}",
                    cfg.client_id,
                    cfg.transport,
                    cfg.notes_en
                );
                assert!(
                    cfg.notes_th.contains(entry),
                    "notes_th for {} ({}) missing Beyond-Paper entry {entry}: {}",
                    cfg.client_id,
                    cfg.transport,
                    cfg.notes_th
                );
            }
            for count in EXPECTED_COUNTS_EN {
                assert!(
                    cfg.notes_en.contains(count),
                    "notes_en for {} ({}) missing capability summary {count}: {}",
                    cfg.client_id,
                    cfg.transport,
                    cfg.notes_en
                );
            }
            for count in EXPECTED_COUNTS_TH {
                assert!(
                    cfg.notes_th.contains(count),
                    "notes_th for {} ({}) missing capability summary {count}: {}",
                    cfg.client_id,
                    cfg.transport,
                    cfg.notes_th
                );
            }
        }
    }

    #[test]
    fn test_detect_all_mcp_clients_and_install_antigravity_in_temp_home() {
        let dir = tempdir().unwrap();
        let ag_dir = dir.path().join(".gemini").join("antigravity");
        fs::create_dir_all(&ag_dir).unwrap();
        let cursor_dir = dir.path().join(".cursor");
        fs::create_dir_all(&cursor_dir).unwrap();

        let detected = detect_all_mcp_clients(Some(dir.path()), Some(""));
        assert_eq!(detected.len(), 9);
        assert!(detected.iter().any(|c| c.client_id == "antigravity" && c.detected));
        assert!(detected.iter().any(|c| c.client_id == "cursor" && c.detected));
        assert!(detected.iter().any(|c| c.client_id == "windsurf" && !c.detected));

        let bin = PathBuf::from("/usr/local/bin/panyaforge");
        let ag_res = install_antigravity_mcp_in_home(dir.path(), &bin).unwrap();
        assert!(ag_res.installed);
        let written = fs::read_to_string(ag_dir.join("mcp_config.json")).unwrap();
        let parsed: Value = serde_json::from_str(&written).unwrap();
        assert_eq!(parsed["mcpServers"]["panyaforge"]["command"], "/usr/local/bin/panyaforge");
        assert_eq!(parsed["mcpServers"]["panyaforge"]["args"], json!(["mcp"]));
    }
}
