use anyhow::{bail, Context, Result};
use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct StorePaths {
    pub root: PathBuf,
    pub sessions: PathBuf,
    pub ocr: PathBuf,
    pub asr: PathBuf,
    pub processed: PathBuf,
    pub exports: PathBuf,
    pub models: PathBuf,
    pub jobs: PathBuf,
    pub reports: PathBuf,
    pub evals: PathBuf,
    pub deployments: PathBuf,
    pub brain: PathBuf,
    pub rag: PathBuf,
    pub graph: PathBuf,
    pub profile_json: PathBuf,
    pub index_html: PathBuf,
    pub legacy_mlx_models: Option<PathBuf>,
    pub using_legacy_store: bool,
}

impl StorePaths {
    /// Resolve store root preserving backward compatibility with ~/.data-factory and ~/.noseknows:
    /// 1. PANYAFORGE_HOME
    /// 2. DATA_FACTORY_HOME
    /// 3. NOSEKNOWS_HOME
    /// 4. ~/.panyaforge (if exists)
    /// 5. ~/.data-factory (if exists)
    /// 6. ~/.noseknows (if exists)
    /// 7. ~/.panyaforge (default for fresh installs)
    pub fn resolve() -> Self {
        let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
        Self::resolve_with_home(&home)
    }

    pub fn resolve_with_home(home: &Path) -> Self {
        let panya_env = env::var("PANYAFORGE_HOME").ok();
        let legacy_env = env::var("DATA_FACTORY_HOME").ok();
        let noseknows_env = env::var("NOSEKNOWS_HOME").ok();
        Self::resolve_with_env(
            home,
            panya_env.as_deref(),
            legacy_env.as_deref(),
            noseknows_env.as_deref(),
        )
    }

    fn resolve_with_env(
        home: &Path,
        panya_env: Option<&str>,
        legacy_env: Option<&str>,
        noseknows_env: Option<&str>,
    ) -> Self {
        let legacy_dir = home.join(".data-factory");
        let noseknows_dir = home.join(".noseknows");
        let new_dir = home.join(".panyaforge");

        let panya_env = panya_env.map(str::trim).filter(|v| !v.is_empty());
        let legacy_env = legacy_env.map(str::trim).filter(|v| !v.is_empty());
        let noseknows_env = noseknows_env.map(str::trim).filter(|v| !v.is_empty());

        let (root, using_legacy) = if let Some(v) = panya_env {
            (PathBuf::from(v), false)
        } else if let Some(v) = legacy_env.or(noseknows_env) {
            (PathBuf::from(v), true)
        } else {
            Self::resolve_default_root(&new_dir, &legacy_dir, &noseknows_dir)
        };

        let mut paths = Self::from_root(root);
        paths.using_legacy_store = using_legacy;
        let legacy_mlx = legacy_dir.join("mlx-models");
        if legacy_mlx.is_dir() && paths.legacy_mlx_models.is_none() {
            paths.legacy_mlx_models = Some(legacy_mlx);
        }
        paths
    }

    fn resolve_default_root(
        new_dir: &Path,
        legacy_dir: &Path,
        noseknows_dir: &Path,
    ) -> (PathBuf, bool) {
        if new_dir.exists() {
            (new_dir.to_path_buf(), false)
        } else if legacy_dir.exists() {
            (legacy_dir.to_path_buf(), true)
        } else if noseknows_dir.exists() {
            (noseknows_dir.to_path_buf(), true)
        } else {
            (new_dir.to_path_buf(), false)
        }
    }

    pub fn from_root(root: PathBuf) -> Self {
        let legacy_mlx = {
            let p = root.join("mlx-models");
            if p.is_dir() {
                Some(p)
            } else {
                None
            }
        };
        Self {
            sessions: root.join("sessions"),
            ocr: root.join("ocr"),
            asr: root.join("asr"),
            processed: root.join("processed"),
            exports: root.join("exports"),
            models: root.join("models"),
            jobs: root.join("jobs"),
            reports: root.join("reports"),
            evals: root.join("evals"),
            deployments: root.join("deployments"),
            brain: root.join("brain"),
            rag: root.join("rag"),
            graph: root.join("graph"),
            profile_json: root.join("profile.json"),
            index_html: root.join("index.html"),
            legacy_mlx_models: legacy_mlx,
            using_legacy_store: false,
            root,
        }
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        for dir in [
            &self.root,
            &self.sessions,
            &self.ocr,
            &self.asr,
            &self.processed,
            &self.exports,
            &self.models,
            &self.jobs,
            &self.reports,
            &self.evals,
            &self.deployments,
            &self.brain,
            &self.rag,
            &self.graph,
        ] {
            fs::create_dir_all(dir)
                .with_context(|| format!("failed to create directory {}", dir.display()))?;
        }
        Ok(())
    }

    pub fn exclude_file(&self) -> PathBuf {
        self.brain.join("exclude.json")
    }

    pub fn tokens_file(&self) -> PathBuf {
        self.brain.join("tokens.json")
    }

    pub fn drafts_file(&self) -> PathBuf {
        self.brain.join("drafts.jsonl")
    }

    pub fn learned_file(&self) -> PathBuf {
        self.brain.join("learned.txt")
    }

    pub fn noseknows_legacy_dir() -> Option<PathBuf> {
        dirs::home_dir().map(|h| h.join(".noseknows"))
    }

    pub fn should_suppress_browser_open() -> bool {
        for key in ["PANYAFORGE_NO_OPEN", "DATA_FACTORY_NO_OPEN"] {
            if let Ok(val) = env::var(key) {
                let v = val.trim();
                if !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false") {
                    return true;
                }
            }
        }
        false
    }
}

/// Sanitize any identifier into a safe ASCII filename segment (<= 120 chars).
pub fn clean_name(s: &str) -> String {
    let mut out = String::with_capacity(s.len().min(120));
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '-') {
            out.push(ch);
        } else {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches(|c| c == '.' || c == '-');
    let truncated: String = trimmed.chars().take(120).collect();
    let final_s = truncated.trim_matches(|c| c == '.' || c == '-');
    if final_s.is_empty() {
        "unknown".to_string()
    } else {
        final_s.to_string()
    }
}

/// Safely join a relative path onto `base`, rejecting absolute paths, `..`, prefixes,
/// backslashes, and control characters (including `\0`, `\r`, `\n`, `\t`).
pub fn safe_join(base: &Path, rel: &str) -> Result<PathBuf> {
    if rel.is_empty() || rel.contains('\\') || rel.chars().any(char::is_control) {
        bail!("invalid relative path: {:?}", rel);
    }
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        bail!("absolute paths are not allowed: {:?}", rel);
    }
    let mut out = base.to_path_buf();
    let mut pushed = false;
    for comp in rel_path.components() {
        match comp {
            Component::Normal(part) => {
                out.push(part);
                pushed = true;
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("path traversal rejected: {:?}", rel);
            }
        }
    }
    if !pushed {
        bail!("empty path after normalization: {:?}", rel);
    }
    Ok(out)
}

/// Canonicalize both existing paths and verify that `candidate` stays within `base`,
/// preventing symlink escapes outside the base directory.
pub fn verify_within_base(base: &Path, candidate: &Path) -> Result<PathBuf> {
    let canon_base = fs::canonicalize(base)
        .with_context(|| format!("failed to canonicalize base path {}", base.display()))?;
    let canon_candidate = fs::canonicalize(candidate).with_context(|| {
        format!(
            "failed to canonicalize candidate path {}",
            candidate.display()
        )
    })?;
    if !canon_candidate.starts_with(&canon_base) {
        bail!(
            "path {} escapes base directory {}",
            candidate.display(),
            base.display()
        );
    }
    Ok(canon_candidate)
}

fn is_thai_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E31}' | '\u{0E34}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}'
    )
}

/// UTF-8 safe prefix truncation by character count that avoids splitting
/// Thai combining vowels and tone marks from their preceding base consonant.
pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 || s.is_empty() {
        return String::new();
    }
    let mut chars = s.char_indices();
    if chars.nth(max_chars - 1).is_none() {
        return s.to_string();
    }
    if let Some((idx, _)) = chars.find(|&(_, ch)| !is_thai_combining_mark(ch)) {
        s[..idx].to_string()
    } else {
        s.to_string()
    }
}

/// Atomically write bytes to `path` via a unique temp file in the same directory.
pub fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create parent dir {}", parent.display()))?;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let uuid = Uuid::new_v4().simple();
    // Stay under Linux ext4's 255-byte NAME_MAX even for long multi-byte UTF-8 filenames.
    let tmp_name = if file_name.len() + 38 <= 255 {
        format!(".{file_name}.{uuid}.tmp")
    } else {
        format!(".pf-{uuid}.tmp")
    };
    let tmp_path = path.with_file_name(tmp_name);
    if let Err(err) = fs::write(&tmp_path, bytes)
        .with_context(|| format!("failed to write temp file {}", tmp_path.display()))
    {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, path)
        .with_context(|| format!("failed to rename {} -> {}", tmp_path.display(), path.display()))
    {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_clean_name() {
        assert_eq!(clean_name("../../Grok"), "Grok");
        assert_eq!(clean_name("claude-code"), "claude-code");
        assert_eq!(clean_name("..."), "unknown");
        assert_eq!(clean_name("ทดสอบ ภาษาไทย"), "unknown");
        assert_eq!(clean_name("a".repeat(200).as_str()).len(), 120);
    }

    #[test]
    fn test_safe_join_rejects_traversal() {
        let base = Path::new("/tmp/models");
        assert!(safe_join(base, "../../etc/passwd").is_err());
        assert!(safe_join(base, "/abs/path").is_err());
        assert!(safe_join(base, "sub\\win").is_err());
        assert_eq!(
            safe_join(base, "weights/model.safetensors").unwrap(),
            PathBuf::from("/tmp/models/weights/model.safetensors")
        );
    }

    #[test]
    fn test_safe_join_rejects_control_chars() {
        let base = Path::new("/tmp/models");
        for bad in [
            "file\nname.txt",
            "file\rname.txt",
            "file\r\nheader: injected",
            "dir/sub\tfile.txt",
            "file\0.txt",
            "file\x1b[31m.txt",
            "file\x7f.txt",
        ] {
            assert!(
                safe_join(base, bad).is_err(),
                "expected control char path to be rejected: {:?}",
                bad
            );
        }
    }

    #[test]
    fn test_verify_within_base_valid_and_outside() {
        let root = tempdir().unwrap();
        let base = root.path().join("base");
        let nested = base.join("nested");
        let sibling = root.path().join("base-sibling");
        fs::create_dir_all(&nested).unwrap();
        fs::create_dir_all(&sibling).unwrap();

        let inside_file = nested.join("ok.txt");
        let outside_file = sibling.join("secret.txt");
        fs::write(&inside_file, b"ok").unwrap();
        fs::write(&outside_file, b"secret").unwrap();

        let verified = verify_within_base(&base, &inside_file).unwrap();
        assert_eq!(verified, fs::canonicalize(&inside_file).unwrap());
        assert!(verify_within_base(&base, &outside_file).is_err());
        assert!(verify_within_base(&base, &base.join("missing.txt")).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn test_verify_within_base_rejects_symlink_escape() {
        use std::os::unix::fs::symlink;

        let root = tempdir().unwrap();
        let base = root.path().join("base");
        let outside = root.path().join("outside");
        fs::create_dir_all(&base).unwrap();
        fs::create_dir_all(&outside).unwrap();

        let secret = outside.join("secret.txt");
        fs::write(&secret, b"top-secret").unwrap();

        let escaping_file_link = base.join("escape.txt");
        symlink(&secret, &escaping_file_link).unwrap();
        assert!(verify_within_base(&base, &escaping_file_link).is_err());

        let escaping_dir_link = base.join("escape_dir");
        symlink(&outside, &escaping_dir_link).unwrap();
        assert!(verify_within_base(&base, &escaping_dir_link.join("secret.txt")).is_err());

        let internal_target = base.join("real.txt");
        fs::write(&internal_target, b"safe").unwrap();
        let internal_link = base.join("alias.txt");
        symlink(&internal_target, &internal_link).unwrap();
        let verified = verify_within_base(&base, &internal_link).unwrap();
        assert_eq!(verified, fs::canonicalize(&internal_target).unwrap());
    }

    #[test]
    fn test_truncate_chars_thai() {
        let s = "สวัสดีครับโรงงานปัญญา";
        assert_eq!(truncate_chars(s, 6), "สวัสดี");
    }

    #[test]
    fn test_truncate_chars_thai_combining_marks() {
        // Keeps trailing combining vowel (ี) attached to preceding base consonant (ด).
        assert_eq!(truncate_chars("สวัสดีครับ", 5), "สวัสดี");
        // Keeps MAI HAN-AKAT (ั) attached to preceding base consonant (ว).
        assert_eq!(truncate_chars("สวัสดี", 2), "สวั");
        // Keeps stacked vowel + tone mark (ี + ้) attached whether split after base or vowel.
        assert_eq!(truncate_chars("กี้ข้าว", 1), "กี้");
        assert_eq!(truncate_chars("กี้ข้าว", 2), "กี้");
        // Keeps thanthakhat (์) and below-vowel (ู) attached.
        assert_eq!(truncate_chars("การ์ตูน", 3), "การ์");
        assert_eq!(truncate_chars("การ์ตูน", 5), "การ์ตู");
        // Boundary and ASCII cases keep exact counts.
        assert_eq!(truncate_chars("กี้", 0), "");
        assert_eq!(truncate_chars("กี้", 10), "กี้");
        assert_eq!(truncate_chars("abcdef", 3), "abc");
    }

    #[test]
    fn test_atomic_write_and_legacy_fallback() {
        let dir = tempdir().unwrap();
        let legacy = dir.path().join(".data-factory");
        fs::create_dir_all(&legacy).unwrap();
        let resolved = StorePaths::resolve_default_root(
            &dir.path().join(".panyaforge"),
            &legacy,
            &dir.path().join(".noseknows"),
        );
        assert_eq!(resolved, (legacy, true));

        let target = dir.path().join("sub/test.json");
        atomic_write(&target, b"{\"ok\":true}").unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "{\"ok\":true}");
    }

    #[test]
    fn test_atomic_write_overwrite_and_failed_rename_cleanup() {
        let dir = tempdir().unwrap();
        let target = dir.path().join("config.json");
        atomic_write(&target, b"{\"v\":1}").unwrap();
        atomic_write(&target, b"{\"v\":2}").unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "{\"v\":2}");

        // Renaming a regular file over an existing directory fails; temp file must be cleaned up.
        let blocking_dir = dir.path().join("existing_dir");
        fs::create_dir_all(&blocking_dir).unwrap();
        assert!(atomic_write(&blocking_dir, b"should fail").is_err());

        for entry in fs::read_dir(dir.path()).unwrap() {
            let name = entry.unwrap().file_name();
            assert!(
                !name.to_string_lossy().ends_with(".tmp"),
                "orphaned temp file left behind: {:?}",
                name
            );
        }
    }

    #[test]
    fn test_store_paths_from_root_and_ensure_dirs() {
        let dir = tempdir().unwrap();
        let root = dir.path().join("panyaforge-root");
        let paths = StorePaths::from_root(root.clone());

        assert!(!paths.using_legacy_store);
        assert!(paths.legacy_mlx_models.is_none());
        assert_eq!(paths.profile_json, root.join("profile.json"));
        assert_eq!(paths.index_html, root.join("index.html"));
        assert_eq!(paths.brain, root.join("brain"));
        assert_eq!(paths.rag, root.join("rag"));
        assert_eq!(paths.graph, root.join("graph"));

        paths.ensure_dirs().unwrap();
        for expected_dir in [
            &paths.root,
            &paths.sessions,
            &paths.ocr,
            &paths.asr,
            &paths.processed,
            &paths.exports,
            &paths.models,
            &paths.jobs,
            &paths.reports,
            &paths.evals,
            &paths.deployments,
            &paths.brain,
            &paths.rag,
            &paths.graph,
        ] {
            assert!(
                expected_dir.is_dir(),
                "expected directory to exist: {}",
                expected_dir.display()
            );
        }

        let mlx_dir = root.join("mlx-models");
        fs::create_dir_all(&mlx_dir).unwrap();
        let paths_with_mlx = StorePaths::from_root(root);
        assert_eq!(paths_with_mlx.legacy_mlx_models, Some(mlx_dir));
    }

    #[test]
    fn test_resolve_with_env_ignores_empty_and_whitespace_panyaforge_home() {
        let dir = tempdir().unwrap();
        let home = dir.path();

        for blank in ["", "   ", "\t\n "] {
            let paths = StorePaths::resolve_with_env(home, Some(blank), None, None);
            assert_eq!(paths.root, home.join(".panyaforge"));
            assert!(!paths.using_legacy_store);
        }

        let legacy_override = home.join("custom-legacy");
        let legacy_override_str = legacy_override.to_str().unwrap();
        let paths =
            StorePaths::resolve_with_env(home, Some("  \t "), Some(legacy_override_str), None);
        assert_eq!(paths.root, legacy_override);
        assert!(paths.using_legacy_store);

        let legacy_home = home.join(".data-factory");
        fs::create_dir_all(&legacy_home).unwrap();
        let paths = StorePaths::resolve_with_env(home, Some("   "), Some(" \n "), None);
        assert_eq!(paths.root, legacy_home);
        assert!(paths.using_legacy_store);

        let panya_override = home.join("custom-panya");
        let padded = format!("  {} \n", panya_override.display());
        let paths = StorePaths::resolve_with_env(
            home,
            Some(padded.as_str()),
            Some(legacy_override_str),
            None,
        );
        assert_eq!(paths.root, panya_override);
        assert!(!paths.using_legacy_store);

        let resolved = StorePaths::resolve_with_home(home);
        assert!(!resolved.root.as_os_str().is_empty());
    }

    #[test]
    fn test_resolve_with_env_noseknows_precedence() {
        let dir = tempdir().unwrap();
        let home = dir.path();
        let panya_env_dir = home.join("env-panya");
        let legacy_env_dir = home.join("env-data-factory");
        let noseknows_env_dir = home.join("env-noseknows");
        let panya_env_str = panya_env_dir.to_str().unwrap();
        let legacy_env_str = legacy_env_dir.to_str().unwrap();
        let noseknows_env_str = noseknows_env_dir.to_str().unwrap();

        // Fresh home with blank NOSEKNOWS_HOME falls back to ~/.panyaforge.
        let paths = StorePaths::resolve_with_env(home, None, None, Some("  \t\n "));
        assert_eq!(paths.root, home.join(".panyaforge"));
        assert!(!paths.using_legacy_store);

        // NOSEKNOWS_HOME is used when higher-priority env vars are unset or blank.
        let padded_nk = format!("  {} \n", noseknows_env_dir.display());
        let paths =
            StorePaths::resolve_with_env(home, Some(" "), Some("\t"), Some(padded_nk.as_str()));
        assert_eq!(paths.root, noseknows_env_dir);
        assert!(paths.using_legacy_store);

        // DATA_FACTORY_HOME beats NOSEKNOWS_HOME.
        let paths =
            StorePaths::resolve_with_env(home, None, Some(legacy_env_str), Some(noseknows_env_str));
        assert_eq!(paths.root, legacy_env_dir);
        assert!(paths.using_legacy_store);

        // PANYAFORGE_HOME beats both DATA_FACTORY_HOME and NOSEKNOWS_HOME.
        let paths = StorePaths::resolve_with_env(
            home,
            Some(panya_env_str),
            Some(legacy_env_str),
            Some(noseknows_env_str),
        );
        assert_eq!(paths.root, panya_env_dir);
        assert!(!paths.using_legacy_store);

        // Directory fallback: ~/.noseknows when neither ~/.panyaforge nor ~/.data-factory exists.
        let noseknows_home = home.join(".noseknows");
        fs::create_dir_all(&noseknows_home).unwrap();
        let paths = StorePaths::resolve_with_env(home, None, None, None);
        assert_eq!(paths.root, noseknows_home);
        assert!(paths.using_legacy_store);

        // Directory fallback: ~/.data-factory beats ~/.noseknows.
        let legacy_home = home.join(".data-factory");
        fs::create_dir_all(&legacy_home).unwrap();
        let paths = StorePaths::resolve_with_env(home, None, None, None);
        assert_eq!(paths.root, legacy_home);
        assert!(paths.using_legacy_store);

        // Directory fallback: ~/.panyaforge beats both ~/.data-factory and ~/.noseknows.
        let panya_home = home.join(".panyaforge");
        fs::create_dir_all(&panya_home).unwrap();
        let paths = StorePaths::resolve_with_env(home, None, None, None);
        assert_eq!(paths.root, panya_home);
        assert!(!paths.using_legacy_store);

        // Explicit NOSEKNOWS_HOME still takes precedence over existing ~/.panyaforge directory.
        let paths = StorePaths::resolve_with_env(home, None, None, Some(noseknows_env_str));
        assert_eq!(paths.root, noseknows_env_dir);
        assert!(paths.using_legacy_store);
    }

    #[test]
    fn test_store_paths_round3_helpers() {
        let dir = tempdir().unwrap();
        let root = dir.path().join("store");
        let paths = StorePaths::from_root(root.clone());

        assert_eq!(paths.exclude_file(), root.join("brain").join("exclude.json"));
        assert_eq!(paths.tokens_file(), root.join("brain").join("tokens.json"));
        assert_eq!(paths.drafts_file(), root.join("brain").join("drafts.jsonl"));
        assert_eq!(paths.learned_file(), root.join("brain").join("learned.txt"));
        assert_eq!(
            StorePaths::noseknows_legacy_dir(),
            dirs::home_dir().map(|h| h.join(".noseknows"))
        );
    }
}
