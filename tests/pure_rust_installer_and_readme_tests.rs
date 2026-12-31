//! Pure Rust installer security, zero-JS/zero-Python repository purity,
//! and server-side-rendered HTML/SVG zero-`<script>` contract tests.

use panyaforge::brain::remember;
use panyaforge::brain::types::{MemoryKind, RememberRequest};
use panyaforge::collect::save_session;
use panyaforge::config::StorePaths;
use panyaforge::types::MessageRecord;
use panyaforge::ui::{html_escape, render_dashboard_html, render_live_app};
use std::fs;
use std::path::Path;
use tempfile::tempdir;
use walkdir::WalkDir;

fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn repo_contains_zero_python_and_zero_js_files() {
    let root = repo_root();
    let mut violations = Vec::new();

    for entry in WalkDir::new(root)
        .into_iter()
        .filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            if e.file_type().is_dir() {
                if let Some(name) = e.file_name().to_str() {
                    return !matches!(name, ".git" | "target" | "node_modules");
                }
            }
            true
        })
        .filter_map(Result::ok)
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        let rel = path.strip_prefix(root).unwrap_or(path);
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if matches!(ext.as_str(), "py" | "js" | "mjs")
            || matches!(file_name.as_str(), "package.json" | "pyproject.toml")
        {
            violations.push(rel.display().to_string());
        }
    }

    violations.sort();
    assert!(
        violations.is_empty(),
        "Pure Rust repository must contain ZERO .py/.js/.mjs files and no package.json/pyproject.toml, found:\n{violations:#?}"
    );
}

#[cfg(unix)]
mod unix_installer_tests {
    use super::repo_root;
    use sha2::{Digest, Sha256};
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;
    use std::process::{Command, Output};
    use tempfile::tempdir;

    struct TarEntry<'a> {
        name: &'a str,
        typeflag: u8,
        mode: u32,
        content: &'a [u8],
        linkname: &'a str,
    }

    fn write_octal(buf: &mut [u8], value: u64) {
        let width = buf.len().saturating_sub(1);
        let formatted = format!("{value:0width$o}\0");
        let bytes = formatted.as_bytes();
        let copy_len = bytes.len().min(buf.len());
        buf[..copy_len].copy_from_slice(&bytes[..copy_len]);
    }

    fn write_str_field(buf: &mut [u8], value: &str) {
        let bytes = value.as_bytes();
        assert!(
            bytes.len() <= buf.len(),
            "tar header field overflow for '{value}'"
        );
        buf[..bytes.len()].copy_from_slice(bytes);
    }

    fn append_tar_entry(tar: &mut Vec<u8>, entry: &TarEntry<'_>) {
        let mut header = [0u8; 512];
        write_str_field(&mut header[0..100], entry.name);
        write_octal(&mut header[100..108], u64::from(entry.mode));
        write_octal(&mut header[108..116], 0);
        write_octal(&mut header[116..124], 0);
        write_octal(&mut header[124..136], entry.content.len() as u64);
        write_octal(&mut header[136..148], 0);
        // Checksum field is filled with spaces during calculation.
        header[148..156].copy_from_slice(b"        ");
        header[156] = entry.typeflag;
        if !entry.linkname.is_empty() {
            write_str_field(&mut header[157..257], entry.linkname);
        }
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");
        write_str_field(&mut header[265..297], "root");
        write_str_field(&mut header[297..329], "root");

        let checksum: u32 = header.iter().map(|&b| u32::from(b)).sum();
        let chk_str = format!("{checksum:06o}\0 ");
        header[148..156].copy_from_slice(chk_str.as_bytes());

        tar.extend_from_slice(&header);
        tar.extend_from_slice(entry.content);
        let rem = entry.content.len() % 512;
        if rem != 0 {
            tar.resize(tar.len() + (512 - rem), 0);
        }
    }

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    /// RFC 1952 gzip container wrapping RFC 1951 stored DEFLATE blocks (100% Pure Rust).
    fn gzip_compress_stored(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() + 64);
        // GZIP header: ID1, ID2, CM=deflate(8), FLG=0, MTIME=0, XFL=0, OS=Unix(3)
        out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03]);

        if data.is_empty() {
            out.push(0x01); // BFINAL=1, BTYPE=00 (stored)
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&(!0u16).to_le_bytes());
        } else {
            let chunks: Vec<&[u8]> = data.chunks(65_535).collect();
            let last_idx = chunks.len() - 1;
            for (idx, chunk) in chunks.into_iter().enumerate() {
                let bfinal = if idx == last_idx { 0x01 } else { 0x00 };
                let len = chunk.len() as u16;
                let nlen = !len;
                out.push(bfinal);
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(&nlen.to_le_bytes());
                out.extend_from_slice(chunk);
            }
        }

        out.extend_from_slice(&crc32_ieee(data).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out
    }

    fn build_tar_gz(entries: &[TarEntry<'_>]) -> Vec<u8> {
        let mut tar = Vec::new();
        for entry in entries {
            append_tar_entry(&mut tar, entry);
        }
        // Standard 1024-byte zero end-of-archive trailer.
        tar.resize(tar.len() + 1024, 0);
        gzip_compress_stored(&tar)
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        hex::encode(hasher.finalize())
    }

    fn current_unix_target() -> &'static str {
        match (std::env::consts::OS, std::env::consts::ARCH) {
            ("macos", "aarch64") => "aarch64-apple-darwin",
            ("macos", "x86_64") => "x86_64-apple-darwin",
            ("linux", "x86_64") => "x86_64-unknown-linux-gnu",
            ("linux", "aarch64") => "aarch64-unknown-linux-gnu",
            (os, arch) => panic!("unsupported unix test target: {os}/{arch}"),
        }
    }

    fn run_install_sh(
        home: &Path,
        install_dir: &Path,
        extra_env: &[(&str, &str)],
    ) -> Output {
        let script = repo_root().join("install.sh");
        let mut cmd = Command::new("sh");
        cmd.arg(&script)
            .env("HOME", home)
            .env("PANYAFORGE_INSTALL_DIR", install_dir)
            .env("PANYAFORGE_NO_CARGO_FALLBACK", "1")
            .env_remove("PANYAFORGE_REPO")
            .env_remove("PANYAFORGE_VERSION")
            .env_remove("PANYAFORGE_RELEASE_BASE_URL");
        for &(k, v) in extra_env {
            cmd.env(k, v);
        }
        cmd.output().expect("execute sh install.sh")
    }

    #[test]
    fn install_sh_fail_closed_sha256_and_archive_safety() {
        let install_sh_path = repo_root().join("install.sh");
        let install_sh_src =
            fs::read_to_string(&install_sh_path).expect("read install.sh");
        assert!(
            install_sh_src.contains("cargo install"),
            "install.sh must document Pure Rust `cargo install` fallback"
        );
        assert!(
            !install_sh_src.to_ascii_lowercase().contains("npx"),
            "install.sh must NOT reference `npx`"
        );

        // 1. POSIX syntax check via `sh -n install.sh`.
        let syntax_out = Command::new("sh")
            .arg("-n")
            .arg(&install_sh_path)
            .output()
            .expect("run sh -n install.sh");
        assert!(
            syntax_out.status.success(),
            "sh -n install.sh failed: {}",
            String::from_utf8_lossy(&syntax_out.stderr)
        );

        let tmp = tempdir().expect("create isolated tempdir");
        let home = tmp.path().join("home");
        fs::create_dir_all(&home).expect("create fake home");
        let target = current_unix_target();
        let asset_name = format!("panyaforge-{target}.tar.gz");

        // 2. Reject invalid PANYAFORGE_REPO.
        let dir_repo = tmp.path().join("install-bad-repo");
        let out_repo = run_install_sh(&home, &dir_repo, &[("PANYAFORGE_REPO", "../evil/repo")]);
        assert!(
            !out_repo.status.success(),
            "invalid PANYAFORGE_REPO must fail closed"
        );
        let stderr_repo = String::from_utf8_lossy(&out_repo.stderr);
        assert!(
            stderr_repo.contains("Invalid PANYAFORGE_REPO"),
            "expected Invalid PANYAFORGE_REPO error, got: {stderr_repo}"
        );

        // 3. Reject invalid PANYAFORGE_VERSION.
        let dir_ver = tmp.path().join("install-bad-ver");
        let out_ver =
            run_install_sh(&home, &dir_ver, &[("PANYAFORGE_VERSION", "v1.0/../../evil")]);
        assert!(
            !out_ver.status.success(),
            "invalid PANYAFORGE_VERSION must fail closed"
        );
        let stderr_ver = String::from_utf8_lossy(&out_ver.stderr);
        assert!(
            stderr_ver.contains("Invalid PANYAFORGE_VERSION"),
            "expected Invalid PANYAFORGE_VERSION error, got: {stderr_ver}"
        );

        // 4. Reject insecure http:// release base URL.
        let dir_http = tmp.path().join("install-http");
        let out_http = run_install_sh(
            &home,
            &dir_http,
            &[("PANYAFORGE_RELEASE_BASE_URL", "http://example.com/releases")],
        );
        assert!(
            !out_http.status.success(),
            "insecure http:// URL must fail closed"
        );
        let stderr_http = String::from_utf8_lossy(&out_http.stderr);
        assert!(
            stderr_http.contains("Refusing insecure"),
            "expected insecure URL refusal, got: {stderr_http}"
        );

        // 5. Missing SHA256SUMS.txt with PANYAFORGE_NO_CARGO_FALLBACK=1 -> fails closed,
        //    mentions `cargo install` and does NOT mention `npx`.
        let empty_rel = tmp.path().join("rel-missing-sums");
        fs::create_dir_all(&empty_rel).expect("create empty release dir");
        let dir_missing_sums = tmp.path().join("install-missing-sums");
        let empty_url = format!("file://{}", empty_rel.display());
        let out_missing_sums = run_install_sh(
            &home,
            &dir_missing_sums,
            &[("PANYAFORGE_RELEASE_BASE_URL", &empty_url)],
        );
        assert!(
            !out_missing_sums.status.success(),
            "missing SHA256SUMS.txt must fail closed"
        );
        let stderr_missing = String::from_utf8_lossy(&out_missing_sums.stderr);
        assert!(
            stderr_missing.contains("SHA256SUMS.txt"),
            "stderr must mention missing SHA256SUMS.txt, got: {stderr_missing}"
        );
        assert!(
            stderr_missing.contains("cargo install"),
            "stderr must recommend `cargo install` fallback, got: {stderr_missing}"
        );
        assert!(
            !stderr_missing.to_ascii_lowercase().contains("npx"),
            "stderr must NOT mention `npx`, got: {stderr_missing}"
        );
        assert!(!dir_missing_sums.join("panyaforge").exists());

        // 6. Missing asset entry in SHA256SUMS.txt.
        let rel_missing_entry = tmp.path().join("rel-missing-entry");
        fs::create_dir_all(&rel_missing_entry).expect("create release dir");
        fs::write(
            rel_missing_entry.join("SHA256SUMS.txt"),
            format!("{}  other-unrelated-asset.tar.gz\n", "a".repeat(64)),
        )
        .expect("write SHA256SUMS.txt");
        let dir_missing_entry = tmp.path().join("install-missing-entry");
        let missing_entry_url = format!("file://{}", rel_missing_entry.display());
        let out_missing_entry = run_install_sh(
            &home,
            &dir_missing_entry,
            &[("PANYAFORGE_RELEASE_BASE_URL", &missing_entry_url)],
        );
        assert!(
            !out_missing_entry.status.success(),
            "missing asset entry in SHA256SUMS.txt must fail closed"
        );
        let stderr_entry = String::from_utf8_lossy(&out_missing_entry.stderr);
        assert!(
            stderr_entry.contains("not found in SHA256SUMS.txt"),
            "expected missing asset entry error, got: {stderr_entry}"
        );

        // Prepare clean executable binary tarball in pure Rust.
        let clean_bin = b"#!/bin/sh\necho panyaforge-pure-rust-verified\n";
        let clean_tgz = build_tar_gz(&[TarEntry {
            name: "panyaforge",
            typeflag: b'0',
            mode: 0o755,
            content: clean_bin,
            linkname: "",
        }]);
        let clean_sha = sha256_hex(&clean_tgz);

        // 7. SHA-256 mismatch rejection.
        let rel_mismatch = tmp.path().join("rel-mismatch");
        fs::create_dir_all(&rel_mismatch).expect("create mismatch release dir");
        fs::write(rel_mismatch.join(&asset_name), &clean_tgz).expect("write archive");
        let wrong_sha = "0".repeat(64);
        assert_ne!(wrong_sha, clean_sha);
        fs::write(
            rel_mismatch.join("SHA256SUMS.txt"),
            format!("{wrong_sha}  {asset_name}\n"),
        )
        .expect("write mismatched SHA256SUMS.txt");
        let dir_mismatch = tmp.path().join("install-mismatch");
        let mismatch_url = format!("file://{}", rel_mismatch.display());
        let out_mismatch = run_install_sh(
            &home,
            &dir_mismatch,
            &[("PANYAFORGE_RELEASE_BASE_URL", &mismatch_url)],
        );
        assert!(
            !out_mismatch.status.success(),
            "SHA-256 mismatch must abort installation"
        );
        let stderr_mismatch = String::from_utf8_lossy(&out_mismatch.stderr);
        assert!(
            stderr_mismatch.contains("SHA-256 mismatch"),
            "expected SHA-256 mismatch message, got: {stderr_mismatch}"
        );
        assert!(!dir_mismatch.join("panyaforge").exists());

        // 8. Symlink tarball rejection (even with valid SHA-256).
        let symlink_tgz = build_tar_gz(&[TarEntry {
            name: "panyaforge",
            typeflag: b'2',
            mode: 0o777,
            content: b"",
            linkname: "/etc/passwd",
        }]);
        let symlink_sha = sha256_hex(&symlink_tgz);
        let rel_symlink = tmp.path().join("rel-symlink");
        fs::create_dir_all(&rel_symlink).expect("create symlink release dir");
        fs::write(rel_symlink.join(&asset_name), &symlink_tgz).expect("write symlink archive");
        fs::write(
            rel_symlink.join("SHA256SUMS.txt"),
            format!("{symlink_sha}  {asset_name}\n"),
        )
        .expect("write symlink SHA256SUMS.txt");
        let dir_symlink = tmp.path().join("install-symlink");
        let symlink_url = format!("file://{}", rel_symlink.display());
        let out_symlink = run_install_sh(
            &home,
            &dir_symlink,
            &[("PANYAFORGE_RELEASE_BASE_URL", &symlink_url)],
        );
        assert!(
            !out_symlink.status.success(),
            "tarball containing symlink entry must be rejected"
        );
        let stderr_symlink = String::from_utf8_lossy(&out_symlink.stderr);
        assert!(
            stderr_symlink.contains("Refusing unsafe archive"),
            "expected unsafe archive refusal for symlink, got: {stderr_symlink}"
        );
        assert!(!dir_symlink.join("panyaforge").exists());

        // 9. Path traversal (`../escape-panyaforge`) tarball rejection (pure Rust tar.gz).
        let traversal_tgz = build_tar_gz(&[TarEntry {
            name: "../escape-panyaforge",
            typeflag: b'0',
            mode: 0o755,
            content: b"escaped",
            linkname: "",
        }]);
        let traversal_sha = sha256_hex(&traversal_tgz);
        let rel_traversal = tmp.path().join("rel-traversal");
        fs::create_dir_all(&rel_traversal).expect("create traversal release dir");
        fs::write(rel_traversal.join(&asset_name), &traversal_tgz)
            .expect("write traversal archive");
        fs::write(
            rel_traversal.join("SHA256SUMS.txt"),
            format!("{traversal_sha}  {asset_name}\n"),
        )
        .expect("write traversal SHA256SUMS.txt");
        let dir_traversal = tmp.path().join("install-traversal");
        let traversal_url = format!("file://{}", rel_traversal.display());
        let out_traversal = run_install_sh(
            &home,
            &dir_traversal,
            &[("PANYAFORGE_RELEASE_BASE_URL", &traversal_url)],
        );
        assert!(
            !out_traversal.status.success(),
            "tarball containing ../ traversal entry must be rejected"
        );
        let stderr_traversal = String::from_utf8_lossy(&out_traversal.stderr);
        assert!(
            stderr_traversal.contains("Refusing unsafe archive"),
            "expected unsafe archive refusal for traversal, got: {stderr_traversal}"
        );
        assert!(!dir_traversal.join("panyaforge").exists());
        assert!(!tmp.path().join("escape-panyaforge").exists());

        // 10. Valid SHA-256 + clean tarball installs executable regular binary.
        let rel_clean = tmp.path().join("rel-clean");
        fs::create_dir_all(&rel_clean).expect("create clean release dir");
        fs::write(rel_clean.join(&asset_name), &clean_tgz).expect("write clean archive");
        fs::write(
            rel_clean.join("SHA256SUMS.txt"),
            format!("{clean_sha}  {asset_name}\n"),
        )
        .expect("write clean SHA256SUMS.txt");
        let dir_clean = tmp.path().join("install-clean");
        let clean_url = format!("file://{}", rel_clean.display());
        let out_clean = run_install_sh(
            &home,
            &dir_clean,
            &[("PANYAFORGE_RELEASE_BASE_URL", &clean_url)],
        );
        let stdout_clean = String::from_utf8_lossy(&out_clean.stdout);
        let stderr_clean = String::from_utf8_lossy(&out_clean.stderr);
        assert!(
            out_clean.status.success(),
            "valid SHA-256 clean tarball install failed:\nstdout:\n{stdout_clean}\nstderr:\n{stderr_clean}"
        );
        assert!(
            stdout_clean.contains("Verified SHA-256"),
            "stdout must confirm SHA-256 verification, got: {stdout_clean}"
        );

        let installed_bin = dir_clean.join("panyaforge");
        let meta = fs::symlink_metadata(&installed_bin).expect("stat installed binary");
        assert!(meta.file_type().is_file(), "installed binary must be a regular file");
        assert_ne!(
            meta.permissions().mode() & 0o111,
            0,
            "installed binary must be executable"
        );

        let exec_out = Command::new(&installed_bin)
            .output()
            .expect("execute installed panyaforge binary");
        assert!(exec_out.status.success());
        assert_eq!(
            String::from_utf8_lossy(&exec_out.stdout).trim(),
            "panyaforge-pure-rust-verified"
        );
    }
}

#[test]
fn install_ps1_security_and_pure_rust_contract() {
    let ps1_path = repo_root().join("install.ps1");
    let ps1 = fs::read_to_string(&ps1_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", ps1_path.display()));

    for required in [
        "SHA256SUMS.txt",
        "Get-FileHash",
        "System.IO.Compression.ZipFile",
        "ExternalAttributes",
        "ReparsePoint",
        "Tls12",
        "cargo install",
    ] {
        assert!(
            ps1.contains(required),
            "install.ps1 missing required security/Pure-Rust token: {required}"
        );
    }

    assert!(
        !ps1.to_ascii_lowercase().contains("npx"),
        "install.ps1 must NOT contain `npx`"
    );
}

#[test]
fn pure_rust_ssr_zero_script_and_xss_invariant() {
    let dir = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let xss_payload = "</script><img src=x onerror=alert(1)>";
    let attr_xss_payload = "\" onmouseover=\"alert(1)";
    let svg_xss_payload = "<svg onload=alert(1)>";

    save_session(
        &paths,
        "claude-code",
        "pure-rust-xss-sess",
        vec![
            MessageRecord {
                source: "claude-code".to_string(),
                session: "pure-rust-xss-sess".to_string(),
                role: "user".to_string(),
                text: format!("{xss_payload} {attr_xss_payload} {svg_xss_payload} ทดสอบ SSR"),
                ts: Some("2026-12-31T00:00:00Z".to_string()),
                model: None,
                cwd: None,
                tool_calls: Vec::new(),
            },
            MessageRecord {
                source: "claude-code".to_string(),
                session: "pure-rust-xss-sess".to_string(),
                role: "assistant".to_string(),
                text: "รับทราบครับ ปัญญาฟอร์จป้องกัน XSS ด้วย Pure Rust SSR".to_string(),
                ts: Some("2026-12-31T00:00:01Z".to_string()),
                model: Some("claude-sonnet".to_string()),
                cwd: None,
                tool_calls: Vec::new(),
            },
        ],
    )
    .expect("seed XSS test session");

    remember(
        &paths,
        RememberRequest {
            title: Some(format!("XSS Note {xss_payload}")),
            content: format!("{attr_xss_payload} {svg_xss_payload} safe body"),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("security".to_string()),
            ..Default::default()
        },
    )
    .expect("seed XSS test memory");

    let live_html = render_live_app(&paths);
    let static_html =
        render_dashboard_html(&paths, false).expect("render static dashboard HTML");

    // Verify html_escape helper directly.
    let escaped = html_escape("<script>&\"'</script>");
    assert_eq!(escaped, "&lt;script&gt;&amp;&quot;&#x27;&lt;/script&gt;");

    for (mode, html) in [("live", &live_html), ("static", &static_html)] {
        let lower = html.to_ascii_lowercase();

        assert!(
            lower.contains("<!doctype html>"),
            "{mode}: rendered SSR output must begin with <!doctype html>"
        );
        assert!(
            html.contains("PanyaForge"),
            "{mode}: rendered SSR output must contain PanyaForge brand"
        );
        assert_eq!(
            lower.matches("<script").count(),
            0,
            "{mode}: Pure Rust SSR HTML must contain ZERO <script tags"
        );
        assert_eq!(
            lower.matches("</script").count(),
            0,
            "{mode}: Pure Rust SSR HTML must contain ZERO </script tags"
        );
        assert!(
            lower.contains("<svg"),
            "{mode}: Pure Rust SSR HTML must include inline <svg graphics"
        );

        // XSS payloads must never appear unescaped in the rendered HTML.
        assert!(
            !html.contains(xss_payload),
            "{mode}: raw script/img XSS payload leaked into SSR HTML"
        );
        assert!(
            !html.contains(attr_xss_payload),
            "{mode}: raw attribute breakout XSS payload leaked into SSR HTML"
        );
        assert!(
            !lower.contains("<img src=x"),
            "{mode}: raw <img src=x tag leaked into SSR HTML"
        );
        assert!(
            !lower.contains("onerror=alert(1)"),
            "{mode}: raw onerror handler leaked into SSR HTML"
        );
        assert!(
            !lower.contains("onmouseover=\"alert(1)"),
            "{mode}: raw onmouseover handler leaked into SSR HTML"
        );
        assert!(
            !lower.contains("<svg onload=alert(1)>"),
            "{mode}: raw <svg onload=...> payload leaked into SSR HTML"
        );
    }
}
