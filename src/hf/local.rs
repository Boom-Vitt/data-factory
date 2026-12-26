use anyhow::{bail, Context, Result};
use chrono::{DateTime, SecondsFormat, Utc};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::time::SystemTime;
use walkdir::WalkDir;

use crate::config::StorePaths;
use crate::types::LocalModelInfo;

/// Detect the primary weight/runtime format of a local model directory (max depth 3).
pub fn detect_model_format(dir: &Path) -> String {
    if !dir.exists() {
        return "Unknown".to_string();
    }

    let dir_name_has_mlx = dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|s| s.to_ascii_lowercase().contains("mlx"));

    let mut has_trt_engine = false;
    let mut has_gguf = false;
    let mut has_exl2 = false;
    let mut has_onnx = false;
    let mut has_openvino = false;
    let mut has_weights_npz = false;
    let mut has_mlx_quant_config = false;
    let mut has_safetensors = false;
    let mut has_pytorch = false;

    for entry in WalkDir::new(dir)
        .max_depth(3)
        .follow_links(true)
        .into_iter()
        .filter_map(Result::ok)
    {
        if entry.depth() == 0 {
            continue;
        }

        let file_name_lower = entry.file_name().to_string_lossy().to_ascii_lowercase();

        // TensorRT-LLM engines may be `.engine` files or a `trt_engine` file/directory.
        if file_name_lower.contains("trt_engine") {
            has_trt_engine = true;
            break;
        }

        if !entry.file_type().is_file() {
            continue;
        }

        let ext_lower = entry
            .path()
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);

        match ext_lower.as_deref() {
            Some("engine") => {
                has_trt_engine = true;
                break;
            }
            Some("gguf") => has_gguf = true,
            Some("exl2") => has_exl2 = true,
            Some("onnx") => has_onnx = true,
            Some("safetensors") => has_safetensors = true,
            Some("bin" | "pt") => has_pytorch = true,
            _ => {}
        }

        match file_name_lower.as_str() {
            "measurement.json" => has_exl2 = true,
            "openvino_model.xml" => has_openvino = true,
            "weights.npz" => has_weights_npz = true,
            "config.json" if !has_mlx_quant_config && config_has_quantization(entry.path()) => {
                has_mlx_quant_config = true;
            }
            _ => {}
        }
    }

    if has_trt_engine {
        "TensorRT-LLM".to_string()
    } else if has_gguf {
        "GGUF".to_string()
    } else if has_exl2 {
        "EXL2".to_string()
    } else if has_onnx {
        "ONNX".to_string()
    } else if has_openvino {
        "OpenVINO".to_string()
    } else if has_weights_npz
        || (has_mlx_quant_config && (has_safetensors || dir_name_has_mlx))
        || (dir_name_has_mlx && has_safetensors)
    {
        "MLX".to_string()
    } else if has_safetensors {
        "Safetensors".to_string()
    } else if has_pytorch {
        "PyTorch".to_string()
    } else {
        "Unknown".to_string()
    }
}

/// Inventory all local models across PanyaForge storage, legacy MLX storage, and HuggingFace cache.
pub fn list_local_models(paths: &StorePaths) -> Vec<LocalModelInfo> {
    let hf_cache = resolve_hf_cache_dir();
    list_local_models_with_hf_cache(paths, hf_cache.as_deref())
}

/// Return the saturating total size in bytes across all listed local models.
pub fn total_local_models_bytes(models: &[LocalModelInfo]) -> u64 {
    models
        .iter()
        .fold(0u64, |acc, model| acc.saturating_add(model.size_bytes))
}

fn list_local_models_with_hf_cache(
    paths: &StorePaths,
    hf_cache_dir: Option<&Path>,
) -> Vec<LocalModelInfo> {
    let mut models = Vec::new();

    // 1. PanyaForge managed models (deletable)
    scan_direct_model_dir(&paths.models, "panyaforge", true, &mut models);

    // 2. Legacy Apple Silicon MLX models (read-only)
    if let Some(legacy_dir) = &paths.legacy_mlx_models {
        scan_direct_model_dir(legacy_dir, "legacy_mlx", false, &mut models);
    }

    // 3. HuggingFace Hub cache models (read-only, only those with actual snapshots)
    if let Some(hub_dir) = hf_cache_dir {
        scan_hf_cache_dir(hub_dir, &mut models);
    }

    models.sort_by(|a, b| {
        source_priority(&a.source)
            .cmp(&source_priority(&b.source))
            .then_with(|| b.modified_at.cmp(&a.modified_at))
            .then_with(|| a.name.cmp(&b.name))
    });

    models
}

/// Delete a PanyaForge-managed model directory inside `paths.models`.
///
/// Strictly rejects path traversal, nested paths, non-directories, and symlinks
/// (including any symlink escaping `paths.models`). Never touches `legacy_mlx_models`
/// or HuggingFace cache directories.
pub fn delete_local_model(paths: &StorePaths, name: &str) -> Result<()> {
    if name.is_empty()
        || name == "."
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
        || name.contains('\0')
    {
        bail!("invalid model name: {name:?}");
    }

    let mut comps = Path::new(name).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => {}
        _ => bail!("invalid model name component: {name:?}"),
    }

    match fs::metadata(&paths.models) {
        Ok(meta) if meta.is_dir() => {}
        Ok(_) => bail!(
            "models directory is not a directory: {}",
            paths.models.display()
        ),
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            bail!(
                "model not found: models directory does not exist: {}",
                paths.models.display()
            );
        }
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to inspect models directory: {}",
                    paths.models.display()
                )
            });
        }
    }

    let target = paths.models.join(name);
    let sym_meta = match fs::symlink_metadata(&target) {
        Ok(meta) => meta,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            bail!("model not found: {name}");
        }
        Err(err) => {
            return Err(err).with_context(|| format!("failed to inspect model path: {name}"));
        }
    };

    if sym_meta.file_type().is_symlink() {
        bail!("refusing to delete symlinked model entry: {name:?}");
    }

    if !sym_meta.file_type().is_dir() {
        bail!("target is not a model directory: {name:?}");
    }

    let canonical_root = fs::canonicalize(&paths.models).with_context(|| {
        format!(
            "model not found: models directory cannot be resolved: {}",
            paths.models.display()
        )
    })?;

    let canonical_target = fs::canonicalize(&target)
        .with_context(|| format!("failed to resolve model path: {name}"))?;

    if canonical_target == canonical_root
        || !canonical_target.starts_with(&canonical_root)
        || canonical_target.parent() != Some(canonical_root.as_path())
    {
        bail!("refusing to delete path outside models directory: {name:?}");
    }

    fs::remove_dir_all(&canonical_target)
        .with_context(|| format!("failed to remove model directory: {name}"))?;

    Ok(())
}

fn scan_direct_model_dir(
    root: &Path,
    source: &str,
    deletable: bool,
    out: &mut Vec<LocalModelInfo>,
) {
    if !root.is_dir() {
        return;
    }

    let Ok(entries) = fs::read_dir(root) else {
        return;
    };

    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }

        let repo_id = read_meta_repo_id(&path).unwrap_or_else(|| name.replace("--", "/"));
        let (size_bytes, file_count, modified_at) = inspect_dir(&path, false);
        let format = detect_model_format(&path);

        out.push(LocalModelInfo {
            name,
            repo_id,
            path: path.to_string_lossy().into_owned(),
            source: source.to_string(),
            size_bytes,
            file_count,
            format,
            modified_at,
            deletable,
        });
    }
}

fn scan_hf_cache_dir(hub_dir: &Path, out: &mut Vec<LocalModelInfo>) {
    if !hub_dir.is_dir() {
        return;
    }

    let Ok(entries) = fs::read_dir(hub_dir) else {
        return;
    };

    for entry in entries.filter_map(Result::ok) {
        let model_dir = entry.path();
        if !model_dir.is_dir() {
            continue;
        }

        let dir_name = entry.file_name().to_string_lossy().into_owned();
        let Some(stripped) = dir_name.strip_prefix("models--") else {
            continue;
        };
        if stripped.is_empty() {
            continue;
        }

        let Some((snapshot_dir, size_bytes, file_count, modified_at)) =
            resolve_hf_snapshot(&model_dir)
        else {
            continue;
        };

        let repo_id = stripped.replace("--", "/");
        let mut format = detect_model_format(&snapshot_dir);
        if format == "Safetensors" && stripped.to_ascii_lowercase().contains("mlx") {
            format = "MLX".to_string();
        }

        out.push(LocalModelInfo {
            name: dir_name,
            repo_id,
            path: snapshot_dir.to_string_lossy().into_owned(),
            source: "hf_cache".to_string(),
            size_bytes,
            file_count,
            format,
            modified_at,
            deletable: false,
        });
    }
}

/// Find the active non-empty snapshot directory inside a HuggingFace `models--*` cache entry.
fn resolve_hf_snapshot(model_dir: &Path) -> Option<(PathBuf, u64, usize, String)> {
    let snapshots_dir = model_dir.join("snapshots");
    if !snapshots_dir.is_dir() {
        return None;
    }

    // Prefer the commit pointed to by `refs/main` when present and non-empty.
    if let Ok(main_ref) = fs::read_to_string(model_dir.join("refs").join("main")) {
        let rev = main_ref.trim();
        if !rev.is_empty() && !rev.contains('/') && !rev.contains('\\') && !rev.contains("..") {
            let candidate = snapshots_dir.join(rev);
            if candidate.is_dir() {
                let (size_bytes, file_count, modified_at) = inspect_dir(&candidate, true);
                if file_count > 0 {
                    return Some((candidate, size_bytes, file_count, modified_at));
                }
            }
        }
    }

    // Fallback: pick the most recently modified non-empty snapshot directory.
    let entries = fs::read_dir(&snapshots_dir).ok()?;
    let mut best: Option<(PathBuf, u64, usize, String)> = None;

    for entry in entries.filter_map(Result::ok) {
        let snap_path = entry.path();
        if !snap_path.is_dir() {
            continue;
        }
        let (size_bytes, file_count, modified_at) = inspect_dir(&snap_path, true);
        if file_count == 0 {
            continue;
        }
        let is_newer = best.as_ref().is_none_or(|(best_path, _, _, best_mod)| {
            modified_at > *best_mod || (modified_at == *best_mod && snap_path < *best_path)
        });
        if is_newer {
            best = Some((snap_path, size_bytes, file_count, modified_at));
        }
    }

    best
}

fn resolve_hf_cache_dir() -> Option<PathBuf> {
    if let Ok(val) = std::env::var("HF_HUB_CACHE") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Ok(val) = std::env::var("HF_HOME") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("hub"));
        }
    }
    dirs::home_dir().map(|h| h.join(".cache").join("huggingface").join("hub"))
}

fn read_meta_repo_id(dir: &Path) -> Option<String> {
    let text = fs::read_to_string(dir.join("panyaforge_meta.json")).ok()?;
    let val: serde_json::Value = serde_json::from_str(&text).ok()?;
    let repo_id = val.get("repo_id")?.as_str()?.trim();
    if repo_id.is_empty() {
        None
    } else {
        Some(repo_id.to_string())
    }
}

fn config_has_quantization(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if meta.len() > 512 * 1024 {
        return false;
    }
    let Ok(text) = fs::read_to_string(path) else {
        return false;
    };
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) {
        return val.get("quantization").is_some();
    }
    text.contains("\"quantization\"")
}

fn inspect_dir(dir: &Path, follow_links: bool) -> (u64, usize, String) {
    let mut size_bytes: u64 = 0;
    let mut file_count: usize = 0;
    let mut latest_mtime: Option<SystemTime> =
        fs::metadata(dir).ok().and_then(|m| m.modified().ok());

    for entry in WalkDir::new(dir)
        .follow_links(follow_links)
        .into_iter()
        .filter_map(Result::ok)
    {
        if !entry.file_type().is_file() {
            continue;
        }
        file_count += 1;
        if let Ok(meta) = entry.metadata() {
            size_bytes = size_bytes.saturating_add(meta.len());
            if let Ok(mtime) = meta.modified() {
                latest_mtime = latest_mtime.max(Some(mtime));
            }
        }
    }

    (size_bytes, file_count, format_system_time(latest_mtime))
}

fn format_system_time(ts: Option<SystemTime>) -> String {
    match ts {
        Some(t) => DateTime::<Utc>::from(t).to_rfc3339_opts(SecondsFormat::Secs, true),
        None => "1970-01-01T00:00:00Z".to_string(),
    }
}

fn source_priority(source: &str) -> u8 {
    match source {
        "panyaforge" => 0,
        "legacy_mlx" => 1,
        "hf_cache" => 2,
        _ => 3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_detect_model_format_all_formats() {
        let tmp = tempdir().unwrap();

        // GGUF
        let gguf_dir = tmp.path().join("qwen-gguf");
        fs::create_dir_all(&gguf_dir).unwrap();
        fs::write(gguf_dir.join("qwen2.5-7b-q4_k_m.gguf"), b"gguf").unwrap();
        assert_eq!(detect_model_format(&gguf_dir), "GGUF");

        // MLX via weights.npz
        let mlx_npz = tmp.path().join("legacy-mlx-npz");
        fs::create_dir_all(&mlx_npz).unwrap();
        fs::write(mlx_npz.join("weights.npz"), b"npz").unwrap();
        assert_eq!(detect_model_format(&mlx_npz), "MLX");

        // MLX via config.json quantization + model.safetensors
        let mlx_quant = tmp.path().join("qwen-4bit");
        fs::create_dir_all(&mlx_quant).unwrap();
        fs::write(
            mlx_quant.join("config.json"),
            r#"{"model_type":"qwen2","quantization":{"group_size":64,"bits":4}}"#,
        )
        .unwrap();
        fs::write(mlx_quant.join("model.safetensors"), b"weights").unwrap();
        assert_eq!(detect_model_format(&mlx_quant), "MLX");

        // MLX via config.json quantization + mlx in dir name
        let mlx_named = tmp.path().join("mlx-community--Typhoon");
        fs::create_dir_all(&mlx_named).unwrap();
        fs::write(mlx_named.join("config.json"), r#"{"quantization":{"bits":4}}"#).unwrap();
        assert_eq!(detect_model_format(&mlx_named), "MLX");

        // TensorRT-LLM via .engine
        let trt_file = tmp.path().join("llama-trt");
        fs::create_dir_all(&trt_file).unwrap();
        fs::write(trt_file.join("rank0.engine"), b"engine").unwrap();
        assert_eq!(detect_model_format(&trt_file), "TensorRT-LLM");

        // TensorRT-LLM via trt_engine directory
        let trt_dir = tmp.path().join("qwen-trt-sub");
        fs::create_dir_all(trt_dir.join("trt_engine")).unwrap();
        fs::write(trt_dir.join("trt_engine/config.json"), b"{}").unwrap();
        assert_eq!(detect_model_format(&trt_dir), "TensorRT-LLM");

        // EXL2 via measurement.json alongside safetensors
        let exl2_meas = tmp.path().join("qwen-exl2-meas");
        fs::create_dir_all(&exl2_meas).unwrap();
        fs::write(exl2_meas.join("measurement.json"), b"{}").unwrap();
        fs::write(exl2_meas.join("output.safetensors"), b"weights").unwrap();
        assert_eq!(detect_model_format(&exl2_meas), "EXL2");

        // EXL2 via .exl2 extension
        let exl2_ext = tmp.path().join("qwen-exl2-ext");
        fs::create_dir_all(&exl2_ext).unwrap();
        fs::write(exl2_ext.join("model.exl2"), b"exl2").unwrap();
        assert_eq!(detect_model_format(&exl2_ext), "EXL2");

        // ONNX
        let onnx_dir = tmp.path().join("phi-onnx");
        fs::create_dir_all(&onnx_dir).unwrap();
        fs::write(onnx_dir.join("model.onnx"), b"onnx").unwrap();
        assert_eq!(detect_model_format(&onnx_dir), "ONNX");

        // OpenVINO (takes precedence over .bin)
        let ov_dir = tmp.path().join("qwen-openvino");
        fs::create_dir_all(&ov_dir).unwrap();
        fs::write(ov_dir.join("openvino_model.xml"), b"<net/>").unwrap();
        fs::write(ov_dir.join("openvino_model.bin"), b"weights").unwrap();
        assert_eq!(detect_model_format(&ov_dir), "OpenVINO");

        // Safetensors (standard HF config with quantization_config should NOT trigger MLX)
        let st_dir = tmp.path().join("qwen-awq");
        fs::create_dir_all(&st_dir).unwrap();
        fs::write(
            st_dir.join("config.json"),
            r#"{"model_type":"qwen2","quantization_config":{"quant_method":"awq"}}"#,
        )
        .unwrap();
        fs::write(st_dir.join("model.safetensors"), b"weights").unwrap();
        assert_eq!(detect_model_format(&st_dir), "Safetensors");

        // PyTorch
        let pt_dir = tmp.path().join("bert-pytorch");
        fs::create_dir_all(&pt_dir).unwrap();
        fs::write(pt_dir.join("pytorch_model.bin"), b"pt").unwrap();
        assert_eq!(detect_model_format(&pt_dir), "PyTorch");

        // Unknown
        let unknown_dir = tmp.path().join("empty-model");
        fs::create_dir_all(&unknown_dir).unwrap();
        fs::write(unknown_dir.join("README.md"), b"hello").unwrap();
        assert_eq!(detect_model_format(&unknown_dir), "Unknown");
    }

    #[test]
    fn test_list_local_models_all_sources_and_priority() {
        let tmp = tempdir().unwrap();
        let store_root = tmp.path().join("panyaforge");
        let legacy_mlx = tmp.path().join("legacy-mlx-models");
        let hf_hub = tmp.path().join("hf-hub");

        let mut paths = StorePaths::from_root(store_root);
        paths.ensure_dirs().unwrap();
        fs::create_dir_all(&legacy_mlx).unwrap();
        paths.legacy_mlx_models = Some(legacy_mlx.clone());

        // 1. PanyaForge model with panyaforge_meta.json
        let pf_meta_dir = paths.models.join("typhoon-local");
        fs::create_dir_all(&pf_meta_dir).unwrap();
        fs::write(
            pf_meta_dir.join("panyaforge_meta.json"),
            r#"{"repo_id":"scb10x/typhoon2.1-gemma3-4b"}"#,
        )
        .unwrap();
        fs::write(pf_meta_dir.join("model.gguf"), [0u8; 128]).unwrap();

        // 2. PanyaForge model without meta (converts `--` to `/`)
        let pf_fallback_dir = paths.models.join("Qwen--Qwen2.5-7B-Instruct");
        fs::create_dir_all(&pf_fallback_dir).unwrap();
        fs::write(pf_fallback_dir.join("model.safetensors"), [0u8; 256]).unwrap();

        // 3. Legacy MLX model (read-only)
        let mlx_dir = legacy_mlx.join("mlx-community--Qwen2.5-7B-Instruct-4bit");
        fs::create_dir_all(&mlx_dir).unwrap();
        fs::write(
            mlx_dir.join("config.json"),
            r#"{"quantization":{"bits":4,"group_size":64}}"#,
        )
        .unwrap();
        fs::write(mlx_dir.join("model.safetensors"), [0u8; 64]).unwrap();

        // 4. HF cache model WITH actual snapshot
        let hf_snap = hf_hub
            .join("models--meta-llama--Llama-3.2-3B-Instruct")
            .join("snapshots")
            .join("abcdef1234");
        fs::create_dir_all(&hf_snap).unwrap();
        fs::write(hf_snap.join("model.safetensors"), [0u8; 512]).unwrap();

        // 5. HF cache model WITHOUT snapshots (must be skipped)
        fs::create_dir_all(hf_hub.join("models--empty--no-snaps")).unwrap();

        // 6. HF cache model with EMPTY snapshot dir (must be skipped)
        fs::create_dir_all(
            hf_hub
                .join("models--empty--blank-snap")
                .join("snapshots")
                .join("0000"),
        )
        .unwrap();

        let list = list_local_models_with_hf_cache(&paths, Some(&hf_hub));
        assert_eq!(list.len(), 4);

        // Verify source priority ordering: panyaforge (0,1), legacy_mlx (2), hf_cache (3)
        assert_eq!(list[0].source, "panyaforge");
        assert_eq!(list[1].source, "panyaforge");
        assert_eq!(list[2].source, "legacy_mlx");
        assert_eq!(list[3].source, "hf_cache");

        assert!(list[0].deletable);
        assert!(list[1].deletable);
        assert!(!list[2].deletable);
        assert!(!list[3].deletable);

        let typhoon = list.iter().find(|m| m.name == "typhoon-local").unwrap();
        assert_eq!(typhoon.repo_id, "scb10x/typhoon2.1-gemma3-4b");
        assert_eq!(typhoon.format, "GGUF");
        assert_eq!(typhoon.file_count, 2);
        assert!(typhoon.size_bytes >= 128);
        assert!(typhoon.modified_at.ends_with('Z'));

        let qwen = list
            .iter()
            .find(|m| m.name == "Qwen--Qwen2.5-7B-Instruct")
            .unwrap();
        assert_eq!(qwen.repo_id, "Qwen/Qwen2.5-7B-Instruct");
        assert_eq!(qwen.format, "Safetensors");
        assert_eq!(qwen.size_bytes, 256);

        let legacy = &list[2];
        assert_eq!(legacy.repo_id, "mlx-community/Qwen2.5-7B-Instruct-4bit");
        assert_eq!(legacy.format, "MLX");
        assert_eq!(legacy.file_count, 2);

        let hf = &list[3];
        assert_eq!(hf.repo_id, "meta-llama/Llama-3.2-3B-Instruct");
        assert_eq!(hf.format, "Safetensors");
        assert_eq!(hf.size_bytes, 512);
        assert_eq!(hf.file_count, 1);

        // Missing directories must be skipped without error
        let missing_paths = StorePaths::from_root(tmp.path().join("does-not-exist"));
        let empty = list_local_models_with_hf_cache(&missing_paths, None);
        assert!(empty.is_empty());
    }

    #[test]
    fn test_delete_local_model_security_and_success() {
        let tmp = tempdir().unwrap();
        let store_root = tmp.path().join("panyaforge");
        let legacy_mlx = tmp.path().join("legacy-mlx-models");
        let outside_victim = tmp.path().join("victim-dir");

        let mut paths = StorePaths::from_root(store_root);
        paths.ensure_dirs().unwrap();
        fs::create_dir_all(&legacy_mlx).unwrap();
        paths.legacy_mlx_models = Some(legacy_mlx.clone());

        // Create target model inside paths.models
        let ok_model = paths.models.join("Qwen--Qwen2.5-7B-Instruct");
        fs::create_dir_all(&ok_model).unwrap();
        fs::write(ok_model.join("model.safetensors"), b"data").unwrap();

        // Create a non-directory file inside paths.models
        fs::write(paths.models.join("not-a-dir.txt"), b"file").unwrap();

        // Create legacy MLX model (must never be touched)
        let legacy_model = legacy_mlx.join("keep-mlx-model");
        fs::create_dir_all(&legacy_model).unwrap();
        fs::write(legacy_model.join("weights.npz"), b"precious").unwrap();

        // Create outside victim dir
        fs::create_dir_all(&outside_victim).unwrap();
        fs::write(outside_victim.join("important.txt"), b"do not delete").unwrap();

        // Reject invalid / traversal names
        for bad in [
            "",
            ".",
            "..",
            "../victim-dir",
            "sub/model",
            "sub\\model",
            "bad..name",
            "null\0byte",
            "not-a-dir.txt",
            "keep-mlx-model",
        ] {
            assert!(
                delete_local_model(&paths, bad).is_err(),
                "expected rejection for {bad:?}"
            );
        }

        // Reject symlinks escaping paths.models (and symlinks in general)
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let escape_link = paths.models.join("escape-symlink");
            symlink(&outside_victim, &escape_link).unwrap();
            assert!(delete_local_model(&paths, "escape-symlink").is_err());
            assert!(outside_victim.join("important.txt").exists());

            let legacy_link = paths.models.join("legacy-symlink");
            symlink(&legacy_model, &legacy_link).unwrap();
            assert!(delete_local_model(&paths, "legacy-symlink").is_err());
            assert!(legacy_model.join("weights.npz").exists());
        }

        // Valid deletion succeeds and leaves other directories untouched
        delete_local_model(&paths, "Qwen--Qwen2.5-7B-Instruct").unwrap();
        assert!(!ok_model.exists());
        assert!(legacy_model.join("weights.npz").exists());
        assert!(outside_victim.join("important.txt").exists());
    }

    #[test]
    fn test_multishard_safetensors_detection_and_inventory() {
        let tmp = tempdir().unwrap();
        let mut paths = StorePaths::from_root(tmp.path().join("panyaforge"));
        paths.ensure_dirs().unwrap();
        paths.legacy_mlx_models = None;

        // Standard multi-shard Safetensors model
        let st_dir = paths.models.join("Qwen--Qwen2.5-14B-Instruct");
        fs::create_dir_all(&st_dir).unwrap();
        let config_bytes = br#"{"model_type":"qwen2"}"#;
        let index_bytes = br#"{"weight_map":{"layer.0":"model-00001-of-00004.safetensors"}}"#;
        fs::write(st_dir.join("config.json"), config_bytes).unwrap();
        fs::write(st_dir.join("model.safetensors.index.json"), index_bytes).unwrap();
        for shard in 1..=4 {
            fs::write(
                st_dir.join(format!("model-{shard:05}-of-00004.safetensors")),
                [0u8; 256],
            )
            .unwrap();
        }
        assert_eq!(detect_model_format(&st_dir), "Safetensors");

        // Multi-shard MLX model (config.json quantization + sharded safetensors)
        let mlx_dir = paths.models.join("org--sharded-4bit");
        fs::create_dir_all(&mlx_dir).unwrap();
        fs::write(
            mlx_dir.join("config.json"),
            r#"{"model_type":"llama","quantization":{"bits":4,"group_size":64}}"#,
        )
        .unwrap();
        for shard in 1..=4 {
            fs::write(
                mlx_dir.join(format!("model-{shard:05}-of-00004.safetensors")),
                [0u8; 64],
            )
            .unwrap();
        }
        assert_eq!(detect_model_format(&mlx_dir), "MLX");

        let list = list_local_models_with_hf_cache(&paths, None);
        assert_eq!(list.len(), 2);

        let st = list
            .iter()
            .find(|m| m.name == "Qwen--Qwen2.5-14B-Instruct")
            .unwrap();
        assert_eq!(st.format, "Safetensors");
        assert_eq!(st.file_count, 6);
        assert_eq!(
            st.size_bytes,
            (config_bytes.len() + index_bytes.len() + 4 * 256) as u64
        );

        let mlx = list.iter().find(|m| m.name == "org--sharded-4bit").unwrap();
        assert_eq!(mlx.format, "MLX");
        assert_eq!(mlx.file_count, 5);
    }

    #[cfg(unix)]
    #[test]
    fn test_hf_cache_snapshot_symlink_resolution() {
        use std::os::unix::fs::symlink;

        let tmp = tempdir().unwrap();
        let mut paths = StorePaths::from_root(tmp.path().join("panyaforge"));
        paths.ensure_dirs().unwrap();
        paths.legacy_mlx_models = None;
        let hf_hub = tmp.path().join("hf-hub");

        // 1. Standard HF cache layout: refs/main -> snapshots/<rev> -> ../../blobs/<hash>
        let model_dir = hf_hub.join("models--Qwen--Qwen2.5-3B-Instruct");
        let blobs_dir = model_dir.join("blobs");
        let refs_dir = model_dir.join("refs");
        let main_snap = model_dir.join("snapshots").join("rev_main_1234");
        let old_snap = model_dir.join("snapshots").join("rev_old_0000");
        fs::create_dir_all(&blobs_dir).unwrap();
        fs::create_dir_all(&refs_dir).unwrap();
        fs::create_dir_all(&main_snap).unwrap();
        fs::create_dir_all(&old_snap).unwrap();

        let weights_blob = blobs_dir.join("sha256_weights");
        let config_blob = blobs_dir.join("sha256_config");
        let config_bytes = br#"{"model_type":"qwen2"}"#;
        fs::write(&weights_blob, [1u8; 1024]).unwrap();
        fs::write(&config_blob, config_bytes).unwrap();
        fs::write(old_snap.join("old.bin"), [2u8; 32]).unwrap();
        fs::write(refs_dir.join("main"), "rev_main_1234\n").unwrap();

        symlink(
            Path::new("../../blobs/sha256_weights"),
            main_snap.join("model.safetensors"),
        )
        .unwrap();
        symlink(
            Path::new("../../blobs/sha256_config"),
            main_snap.join("config.json"),
        )
        .unwrap();
        // Dangling symlink should be ignored without failing discovery
        symlink(
            Path::new("../../blobs/missing_blob"),
            main_snap.join("dangling.safetensors"),
        )
        .unwrap();

        // 2. HF cache MLX model whose config.json quantization is behind a symlink
        let mlx_model_dir = hf_hub.join("models--org--quantized-4bit");
        let mlx_blobs = mlx_model_dir.join("blobs");
        let mlx_snap = mlx_model_dir.join("snapshots").join("snap_abc");
        fs::create_dir_all(&mlx_blobs).unwrap();
        fs::create_dir_all(&mlx_snap).unwrap();
        let mlx_cfg = br#"{"quantization":{"bits":4,"group_size":64}}"#;
        fs::write(mlx_blobs.join("cfg_blob"), mlx_cfg).unwrap();
        fs::write(mlx_blobs.join("shard_blob"), [3u8; 512]).unwrap();
        symlink(
            Path::new("../../blobs/cfg_blob"),
            mlx_snap.join("config.json"),
        )
        .unwrap();
        symlink(
            Path::new("../../blobs/shard_blob"),
            mlx_snap.join("model-00001-of-00002.safetensors"),
        )
        .unwrap();

        let list = list_local_models_with_hf_cache(&paths, Some(&hf_hub));
        assert_eq!(list.len(), 2);

        let qwen = list
            .iter()
            .find(|m| m.repo_id == "Qwen/Qwen2.5-3B-Instruct")
            .unwrap();
        assert_eq!(qwen.source, "hf_cache");
        assert!(!qwen.deletable);
        assert_eq!(qwen.format, "Safetensors");
        assert_eq!(PathBuf::from(&qwen.path), main_snap);
        assert_eq!(qwen.file_count, 2);
        assert_eq!(qwen.size_bytes, (1024 + config_bytes.len()) as u64);

        let mlx = list
            .iter()
            .find(|m| m.repo_id == "org/quantized-4bit")
            .unwrap();
        assert_eq!(mlx.format, "MLX");
        assert_eq!(mlx.file_count, 2);
        assert_eq!(mlx.size_bytes, (512 + mlx_cfg.len()) as u64);
    }

    #[test]
    fn test_panyaforge_meta_empty_or_corrupt_fallback() {
        let tmp = tempdir().unwrap();
        let mut paths = StorePaths::from_root(tmp.path().join("panyaforge"));
        paths.ensure_dirs().unwrap();
        paths.legacy_mlx_models = None;

        let cases = [
            ("org--empty-meta", "", "org/empty-meta"),
            ("org--corrupt-meta", "{not valid json", "org/corrupt-meta"),
            (
                "org--blank-repo-id",
                r#"{"repo_id":"   "}"#,
                "org/blank-repo-id",
            ),
            ("org--missing-key", r#"{"other":"val"}"#, "org/missing-key"),
            ("org--non-string-id", r#"{"repo_id":42}"#, "org/non-string-id"),
            (
                "local-alias--dir",
                r#"{"repo_id":"  scb10x/typhoon2.1-gemma3-4b  "}"#,
                "scb10x/typhoon2.1-gemma3-4b",
            ),
        ];

        for (dir_name, meta_content, _) in cases {
            let model_dir = paths.models.join(dir_name);
            fs::create_dir_all(&model_dir).unwrap();
            fs::write(model_dir.join("panyaforge_meta.json"), meta_content).unwrap();
            fs::write(model_dir.join("model.safetensors"), [0u8; 16]).unwrap();
        }

        let list = list_local_models_with_hf_cache(&paths, None);
        assert_eq!(list.len(), cases.len());

        for (dir_name, _, expected_repo_id) in cases {
            let entry = list.iter().find(|m| m.name == dir_name).unwrap();
            assert_eq!(
                entry.repo_id, expected_repo_id,
                "unexpected repo_id for {dir_name}"
            );
        }
    }

    #[test]
    fn test_total_local_models_bytes_and_delete_missing_or_file_guards() {
        let make_model = |name: &str, size_bytes: u64| LocalModelInfo {
            name: name.to_string(),
            repo_id: format!("org/{name}"),
            path: format!("/tmp/{name}"),
            source: "panyaforge".to_string(),
            size_bytes,
            file_count: 1,
            format: "Safetensors".to_string(),
            modified_at: "2026-01-01T00:00:00Z".to_string(),
            deletable: true,
        };

        assert_eq!(total_local_models_bytes(&[]), 0);

        let models = [
            make_model("m1", 128),
            make_model("m2", 256),
            make_model("m3", 512),
        ];
        assert_eq!(total_local_models_bytes(&models), 896);

        let saturating = [
            make_model("huge-a", u64::MAX - 10),
            make_model("huge-b", 100),
        ];
        assert_eq!(total_local_models_bytes(&saturating), u64::MAX);

        // Missing models directory returns a clear not-found error without panicking
        let tmp = tempdir().unwrap();
        let missing_paths = StorePaths::from_root(tmp.path().join("nonexistent-store"));
        assert!(!missing_paths.models.exists());
        let missing_err = delete_local_model(&missing_paths, "any-model").unwrap_err();
        let missing_msg = format!("{missing_err:#}");
        assert!(
            missing_msg.contains("model not found") && missing_msg.contains("does not exist"),
            "unexpected missing-dir error: {missing_msg}"
        );

        // Regular file target inside models directory is rejected and left untouched
        let existing_paths = StorePaths::from_root(tmp.path().join("existing-store"));
        existing_paths.ensure_dirs().unwrap();
        let regular_file = existing_paths.models.join("plain-file.gguf");
        fs::write(&regular_file, b"not a dir").unwrap();

        let file_err = delete_local_model(&existing_paths, "plain-file.gguf").unwrap_err();
        let file_msg = format!("{file_err:#}");
        assert!(
            file_msg.contains("not a model directory"),
            "unexpected regular-file error: {file_msg}"
        );
        assert!(regular_file.is_file());

        // Dangling symlink is rejected via symlink_metadata before canonicalize
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let dangling = existing_paths.models.join("dangling-link");
            symlink(tmp.path().join("no-such-target"), &dangling).unwrap();
            let sym_err = delete_local_model(&existing_paths, "dangling-link").unwrap_err();
            let sym_msg = format!("{sym_err:#}");
            assert!(
                sym_msg.contains("refusing to delete symlinked model entry"),
                "unexpected dangling-symlink error: {sym_msg}"
            );
            assert!(fs::symlink_metadata(&dangling).is_ok());
        }
    }
}
