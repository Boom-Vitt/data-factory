use panyaforge::deploy::artifact_gate::{
    evaluate_deployment_readiness, gguf_file_type_name, inspect_artifact_file, inspect_gguf_file,
    inspect_gguf_file_under, inspect_safetensors_file, inspect_safetensors_file_under,
    ArtifactSummary, CheckStatus, GgufMetadata, GgufValue, HardwareBudget, ReadinessVerdict,
    SafetensorsMetadata, MAX_GGUF_ARRAY_LEN, MAX_GGUF_METADATA_KV, MAX_SAFETENSORS_HEADER_BYTES,
};
use panyaforge::types::{DeployEngine, GpuDeviceInfo, HardwareInfo};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use tempfile::tempdir;

// ---------------------------------------------------------------------------
// Pure Rust Binary Builders for Synthetic GGUF & Safetensors Fixtures
// ---------------------------------------------------------------------------

struct GgufBuilder {
    version: u32,
    tensor_count: u64,
    kvs: Vec<(String, Vec<u8>)>,
    trailing_payload_bytes: usize,
}

impl GgufBuilder {
    fn new(version: u32, tensor_count: u64) -> Self {
        Self {
            version,
            tensor_count,
            kvs: Vec::new(),
            trailing_payload_bytes: 128,
        }
    }

    fn push_str_bytes(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn kv_u8(mut self, key: &str, val: u8) -> Self {
        let mut enc = Vec::new();
        enc.extend_from_slice(&0u32.to_le_bytes());
        enc.push(val);
        self.kvs.push((key.to_string(), enc));
        self
    }

    fn kv_i8(mut self, key: &str, val: i8) -> Self {
        let mut enc = Vec::new();
        enc.extend_from_slice(&1u32.to_le_bytes());
        enc.push(val as u8);
        self.kvs.push((key.to_string(), enc));
        self
    }

    fn kv_u16(mut self, key: &str, val: u16) -> Self {
        let mut enc = Vec::new();
        enc.extend_from_slice(&2u32.to_le_bytes());
        enc.extend_from_slice(&val.to_le_bytes());
        self.kvs.push((key.to_string(), enc));
        self
    }

    fn kv_i16(mut self, key: &str, val: i16) -> Self {
        let mut enc = Vec::new();
        enc.extend_from_slice(&3u32.to_le_bytes());
        enc.extend_from_slice(&val.to_le_bytes());
        self.kvs.push((key.to_string(), enc));
        self
    }

    fn kv_u32(mut self, key: &str, val: u32) -> Self {
        let mut enc = Vec::new();
        enc.extend_from_slice(&4u32.to_le_bytes());
        enc.extend_from_slice(&val.to_le_bytes());
        self.kvs.push((key.to_string(), enc));
        self
    }

    fn kv_i32(mut self, key: &str, val: i32) -> Self {
        let mut enc = Vec::new();
        enc.extend_from_slice(&5u32.to_le_bytes());
        enc.extend_from_slice(&val.to_le_bytes());
        self.kvs.push((key.to_string(), enc));
        self
    }

    fn kv_f32(mut self, key: &str, val: f32) -> Self {
        let mut enc = Vec::new();
        enc.extend_from_slice(&6u32.to_le_bytes());
        enc.extend_from_slice(&val.to_le_bytes());
        self.kvs.push((key.to_string(), enc));
        self
    }

    fn kv_bool(mut self, key: &str, val: bool) -> Self {
        let mut enc = Vec::new();
        enc.extend_from_slice(&7u32.to_le_bytes());
        enc.push(u8::from(val));
        self.kvs.push((key.to_string(), enc));
        self
    }

    fn kv_string(mut self, key: &str, val: &str) -> Self {
        let mut enc = Vec::new();
        enc.extend_from_slice(&8u32.to_le_bytes());
        Self::push_str_bytes(&mut enc, val);
        self.kvs.push((key.to_string(), enc));
        self
    }

    fn kv_u64(mut self, key: &str, val: u64) -> Self {
        let mut enc = Vec::new();
        enc.extend_from_slice(&10u32.to_le_bytes());
        enc.extend_from_slice(&val.to_le_bytes());
        self.kvs.push((key.to_string(), enc));
        self
    }

    fn kv_i64(mut self, key: &str, val: i64) -> Self {
        let mut enc = Vec::new();
        enc.extend_from_slice(&11u32.to_le_bytes());
        enc.extend_from_slice(&val.to_le_bytes());
        self.kvs.push((key.to_string(), enc));
        self
    }

    fn kv_f64(mut self, key: &str, val: f64) -> Self {
        let mut enc = Vec::new();
        enc.extend_from_slice(&12u32.to_le_bytes());
        enc.extend_from_slice(&val.to_le_bytes());
        self.kvs.push((key.to_string(), enc));
        self
    }

    fn kv_string_array(mut self, key: &str, items: &[&str]) -> Self {
        let mut enc = Vec::new();
        enc.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        enc.extend_from_slice(&8u32.to_le_bytes()); // STRING elem type
        enc.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for s in items {
            Self::push_str_bytes(&mut enc, s);
        }
        self.kvs.push((key.to_string(), enc));
        self
    }

    fn build(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.tensor_count.to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for (k, v) in self.kvs {
            Self::push_str_bytes(&mut out, &k);
            out.extend_from_slice(&v);
        }
        out.resize(out.len() + self.trailing_payload_bytes, 0xAB);
        out
    }
}

fn build_safetensors_bytes(header_json: &str, data_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + header_json.len() + data_len);
    out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    out.extend_from_slice(header_json.as_bytes());
    out.resize(out.len() + data_len, 0x00);
    out
}

fn has_thai_chars(s: &str) -> bool {
    s.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c))
}

fn assert_bilingual_report(report: &panyaforge::deploy::artifact_gate::DeploymentReadinessReport) {
    assert!(!report.summary_en.trim().is_empty());
    assert!(!report.summary_th.trim().is_empty());
    assert!(
        has_thai_chars(&report.summary_th),
        "expected Thai script in summary_th: {}",
        report.summary_th
    );
    assert!(!report.checks.is_empty());
    for check in &report.checks {
        assert!(!check.id.trim().is_empty());
        assert!(!check.message_en.trim().is_empty());
        assert!(!check.message_th.trim().is_empty());
        assert!(
            has_thai_chars(&check.message_th),
            "expected Thai script in check {} message_th: {}",
            check.id,
            check.message_th
        );
    }
}

// ---------------------------------------------------------------------------
// 1. GGUF Binary Parsing Accuracy & Redaction
// ---------------------------------------------------------------------------

#[test]
fn test_gguf_v3_all_value_types_and_bounded_array_preview() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("typhoon2-8b-q4_k_m.gguf");

    let tokens: Vec<String> = (0..24).map(|i| format!("tok_{i}")).collect();
    let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();

    let raw = GgufBuilder::new(3, 291)
        .kv_string("general.architecture", "qwen2")
        .kv_string("general.name", "Typhoon2-8B-Instruct")
        .kv_u32("general.file_type", 15) // Q4_K_M
        .kv_u32("qwen2.context_length", 32768)
        .kv_u32("qwen2.embedding_length", 4096)
        .kv_u32("qwen2.block_count", 32)
        .kv_u32("qwen2.attention.head_count", 32)
        .kv_u32("qwen2.attention.head_count_kv", 8)
        .kv_u8("test.u8", 7)
        .kv_i8("test.i8", -5)
        .kv_u16("test.u16", 512)
        .kv_i16("test.i16", -1024)
        .kv_i32("test.i32", -42)
        .kv_u64("test.u64", 9_000_000_000)
        .kv_i64("test.i64", -9_000_000_000)
        .kv_f32("qwen2.rope.freq_base", 1_000_000.0)
        .kv_f64("test.f64", 1e-6)
        .kv_bool("tokenizer.ggml.add_bos_token", true)
        .kv_string_array("tokenizer.ggml.tokens", &token_refs)
        .build();

    fs::write(&path, &raw).unwrap();

    let meta = inspect_gguf_file(&path).unwrap();
    assert_eq!(meta.version, 3);
    assert_eq!(meta.tensor_count, 291);
    assert_eq!(meta.metadata_kv_count, 19);
    assert_eq!(meta.file_size_bytes, raw.len() as u64);
    assert_eq!(meta.header_size_bytes, (raw.len() - 128) as u64);
    assert_eq!(meta.header_sha256.len(), 64);
    assert_eq!(meta.architecture.as_deref(), Some("qwen2"));
    assert_eq!(meta.model_name.as_deref(), Some("Typhoon2-8B-Instruct"));
    assert_eq!(meta.file_type, Some(15));
    assert_eq!(meta.quantization_hint.as_deref(), Some("Q4_K_M"));
    assert_eq!(meta.context_length, Some(32768));
    assert_eq!(meta.embedding_length, Some(4096));
    assert_eq!(meta.block_count, Some(32));
    assert_eq!(meta.attention_head_count, Some(32));
    assert_eq!(meta.attention_head_count_kv, Some(8));
    assert_eq!(meta.redacted_secret_count, 0);

    // Verify scalar types & bounded array preview (24 total, 16 previewed).
    assert_eq!(meta.metadata.get("test.u8"), Some(&GgufValue::UInt(7)));
    assert_eq!(meta.metadata.get("test.i8"), Some(&GgufValue::Int(-5)));
    assert_eq!(meta.metadata.get("test.u16"), Some(&GgufValue::UInt(512)));
    assert_eq!(meta.metadata.get("test.i16"), Some(&GgufValue::Int(-1024)));
    assert_eq!(meta.metadata.get("test.i32"), Some(&GgufValue::Int(-42)));
    assert_eq!(
        meta.metadata.get("test.u64"),
        Some(&GgufValue::UInt(9_000_000_000))
    );
    assert_eq!(
        meta.metadata.get("test.i64"),
        Some(&GgufValue::Int(-9_000_000_000))
    );
    assert_eq!(
        meta.metadata.get("tokenizer.ggml.add_bos_token"),
        Some(&GgufValue::Bool(true))
    );

    match meta.metadata.get("tokenizer.ggml.tokens") {
        Some(GgufValue::Array {
            elem_type,
            len,
            preview,
        }) => {
            assert_eq!(elem_type, "string");
            assert_eq!(*len, 24);
            assert_eq!(preview.len(), 16);
            assert_eq!(preview[0], GgufValue::String("tok_0".to_string()));
            assert_eq!(preview[15], GgufValue::String("tok_15".to_string()));
        }
        other => panic!("expected bounded string array, got {other:?}"),
    }

    // Verify deterministic SHA-256 fingerprint across repeated reads.
    let meta2 = inspect_gguf_file(&path).unwrap();
    assert_eq!(meta.header_sha256, meta2.header_sha256);
    assert_eq!(
        serde_json::to_string(&meta).unwrap(),
        serde_json::to_string(&meta2).unwrap()
    );
}

#[test]
fn test_gguf_v2_supported_and_file_type_labels() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("legacy_v2.gguf");
    let raw = GgufBuilder::new(2, 40)
        .kv_string("general.architecture", "gemma2")
        .kv_u32("general.file_type", 7) // Q8_0
        .kv_u32("gemma2.context_length", 8192)
        .build();
    fs::write(&path, &raw).unwrap();

    let meta = inspect_gguf_file(&path).unwrap();
    assert_eq!(meta.version, 2);
    assert_eq!(meta.quantization_hint.as_deref(), Some("Q8_0"));
    assert_eq!(gguf_file_type_name(0), "F32");
    assert_eq!(gguf_file_type_name(1), "F16");
    assert_eq!(gguf_file_type_name(15), "Q4_K_M");
    assert_eq!(gguf_file_type_name(32), "BF16");
}

#[test]
fn test_gguf_secret_redaction_in_string_metadata() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("leaky.gguf");
    let hf_tok = concat!("hf", "_abcdefghijklmnopqrstuvwxyz123456");
    let raw = GgufBuilder::new(3, 10)
        .kv_string("general.architecture", "llama")
        .kv_string("general.name", &format!("private-model token={hf_tok}"))
        .kv_u32("general.file_type", 15)
        .build();
    fs::write(&path, &raw).unwrap();

    let meta = inspect_gguf_file(&path).unwrap();
    assert_eq!(meta.redacted_secret_count, 1);
    let model_name = meta.model_name.as_deref().unwrap();
    assert!(!model_name.contains(hf_tok));
    assert!(model_name.contains("[REDACTED]"));

    let report = evaluate_deployment_readiness(
        &ArtifactSummary::Gguf(meta),
        &HardwareBudget {
            total_ram_gb: 32.0,
            total_vram_gb: 16.0,
            cpu_cores: 8,
            target_context_len: 4096,
        },
    );
    assert_eq!(report.verdict, ReadinessVerdict::ReadyWithQuantWarning);
    assert!(report
        .checks
        .iter()
        .any(|c| c.id == "metadata_hygiene" && c.status == CheckStatus::Warn));
    assert_bilingual_report(&report);
}

// ---------------------------------------------------------------------------
// 2. GGUF Corruption, Truncation, DoS & Symlink Security Rejection
// ---------------------------------------------------------------------------

#[test]
fn test_gguf_rejects_corrupted_truncated_and_dos_headers_without_panics() {
    let dir = tempdir().unwrap();

    // 1. Truncated (< 24 bytes)
    let p_short = dir.path().join("short.gguf");
    fs::write(&p_short, b"GGUF\x03\x00\x00\x00").unwrap();
    assert!(inspect_gguf_file(&p_short).is_err());

    // 2. Bad magic
    let p_magic = dir.path().join("magic.gguf");
    fs::write(&p_magic, b"XXXX\x03\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00").unwrap();
    assert!(inspect_gguf_file(&p_magic).is_err());

    // 3. Unsupported version (v1 and v99)
    for bad_ver in [0u32, 1u32, 4u32, 99u32] {
        let p = dir.path().join(format!("ver_{bad_ver}.gguf"));
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&bad_ver.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        fs::write(&p, &b).unwrap();
        assert!(inspect_gguf_file(&p).is_err());
    }

    // 4. DoS metadata_kv_count = MAX_GGUF_METADATA_KV + 1 and u64::MAX
    for kv_count in [MAX_GGUF_METADATA_KV + 1, u64::MAX] {
        let p = dir.path().join(format!("dos_kv_{kv_count}.gguf"));
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&kv_count.to_le_bytes());
        fs::write(&p, &b).unwrap();
        assert!(inspect_gguf_file(&p).is_err());
    }

    // 5. Absurd string length (u64::MAX) — must reject BEFORE allocation!
    let p_absurd_str = dir.path().join("absurd_str.gguf");
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
    b.extend_from_slice(&4u64.to_le_bytes()); // key len
    b.extend_from_slice(b"name");
    b.extend_from_slice(&8u32.to_le_bytes()); // STRING
    b.extend_from_slice(&u64::MAX.to_le_bytes()); // absurd string len
    fs::write(&p_absurd_str, &b).unwrap();
    assert!(inspect_gguf_file(&p_absurd_str).is_err());

    // 6. Absurd array length (MAX_GGUF_ARRAY_LEN + 1 and u64::MAX)
    for arr_len in [MAX_GGUF_ARRAY_LEN + 1, u64::MAX] {
        let p = dir.path().join(format!("absurd_arr_{arr_len}.gguf"));
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
        b.extend_from_slice(&3u64.to_le_bytes());
        b.extend_from_slice(b"arr");
        b.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        b.extend_from_slice(&4u32.to_le_bytes()); // UINT32 elem
        b.extend_from_slice(&arr_len.to_le_bytes());
        fs::write(&p, &b).unwrap();
        assert!(inspect_gguf_file(&p).is_err());
    }

    // 7. Invalid bool byte (2) and invalid value type (77)
    let p_bad_bool = dir.path().join("bad_bool.gguf");
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&4u64.to_le_bytes());
    b.extend_from_slice(b"flag");
    b.extend_from_slice(&7u32.to_le_bytes()); // BOOL
    b.push(2u8); // invalid bool
    fs::write(&p_bad_bool, &b).unwrap();
    assert!(inspect_gguf_file(&p_bad_bool).is_err());

    let p_bad_type = dir.path().join("bad_type.gguf");
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&4u64.to_le_bytes());
    b.extend_from_slice(b"what");
    b.extend_from_slice(&77u32.to_le_bytes()); // unknown type
    b.extend_from_slice(&0u64.to_le_bytes());
    fs::write(&p_bad_type, &b).unwrap();
    assert!(inspect_gguf_file(&p_bad_type).is_err());

    // 8. Truncated mid-string
    let p_trunc = dir.path().join("trunc_str.gguf");
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&4u64.to_le_bytes());
    b.extend_from_slice(b"name");
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(&50u64.to_le_bytes()); // claims 50 bytes
    b.extend_from_slice(b"only_ten!!"); // only 10 bytes present
    fs::write(&p_trunc, &b).unwrap();
    assert!(inspect_gguf_file(&p_trunc).is_err());

    // 9. Directory instead of file
    assert!(inspect_gguf_file(dir.path()).is_err());
}

#[cfg(unix)]
#[test]
fn test_symlink_escape_rejected_and_confined_symlink_allowed() {
    use std::os::unix::fs::symlink;

    let outer = tempdir().unwrap();
    let sandbox = outer.path().join("sandbox");
    let blobs = sandbox.join("blobs");
    let snapshots = sandbox.join("snapshots");
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(&snapshots).unwrap();

    // Outside file that an escaping symlink points to.
    let outside_gguf = outer.path().join("outside.gguf");
    fs::write(
        &outside_gguf,
        GgufBuilder::new(3, 5)
            .kv_string("general.architecture", "llama")
            .build(),
    )
    .unwrap();

    let escaping_link = snapshots.join("escape.gguf");
    symlink(&outside_gguf, &escaping_link).unwrap();

    // Both standalone inspect_gguf_file and inspect_gguf_file_under(sandbox) must reject escape!
    let err1 = inspect_gguf_file(&escaping_link).unwrap_err().to_string();
    assert!(err1.contains("symlink escaping"));
    let err2 = inspect_gguf_file_under(&escaping_link, &sandbox)
        .unwrap_err()
        .to_string();
    assert!(err2.contains("symlink escaping"));

    // Confined HF-cache style symlink inside `sandbox` works with `inspect_gguf_file_under`!
    let inside_blob = blobs.join("sha256_blob");
    fs::write(
        &inside_blob,
        GgufBuilder::new(3, 5)
            .kv_string("general.architecture", "llama")
            .build(),
    )
    .unwrap();
    let confined_link = snapshots.join("model.gguf");
    symlink(&inside_blob, &confined_link).unwrap();

    // Standalone rejects cross-dir symlink outside immediate parent, while _under(sandbox) allows it!
    assert!(inspect_gguf_file(&confined_link).is_err());
    let ok = inspect_gguf_file_under(&confined_link, &sandbox).unwrap();
    assert_eq!(ok.architecture.as_deref(), Some("llama"));

    // Same for Safetensors escaping symlink
    let outside_st = outer.path().join("outside.safetensors");
    let st_header = r#"{"w":{"dtype":"F16","shape":[2,2],"data_offsets":[0,8]}}"#;
    fs::write(&outside_st, build_safetensors_bytes(st_header, 8)).unwrap();
    let st_escape = snapshots.join("escape.safetensors");
    symlink(&outside_st, &st_escape).unwrap();
    assert!(inspect_safetensors_file(&st_escape).is_err());
    assert!(inspect_safetensors_file_under(&st_escape, &sandbox).is_err());
}

// ---------------------------------------------------------------------------
// 3. Safetensors Binary Parsing, Parameter Counts & __metadata__ Redaction
// ---------------------------------------------------------------------------

#[test]
fn test_safetensors_valid_parsing_dtypes_and_secret_redaction() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("model.safetensors");

    let secret_openai = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
    let secret_hf = concat!("hf", "_abcdefghijklmnopqrstuvwxyz123456");
    let secret_db = concat!("postgres", "://trainer:TopSecretPw99@db.local:5432/runs");

    let header = format!(
        r#"{{
            "__metadata__": {{
                "format": "pt",
                "author": "panyaforge",
                "api_key": "{secret_openai}",
                "hf_token": "{secret_hf}",
                "tracking_dsn": "{secret_db}"
            }},
            "model.embed_tokens.weight": {{
                "dtype": "BF16",
                "shape": [16, 8],
                "data_offsets": [0, 256]
            }},
            "model.layers.0.mlp.weight": {{
                "dtype": "F16",
                "shape": [8, 8],
                "data_offsets": [256, 384]
            }},
            "model.norm.weight": {{
                "dtype": "F32",
                "shape": [8],
                "data_offsets": [384, 416]
            }},
            "model.fp8_proj.weight": {{
                "dtype": "F8_E4M3",
                "shape": [4, 4],
                "data_offsets": [416, 432]
            }}
        }}"#
    );

    let raw = build_safetensors_bytes(&header, 432);
    fs::write(&path, &raw).unwrap();

    let meta = inspect_safetensors_file(&path).unwrap();
    assert_eq!(meta.tensor_count, 4);
    // 16*8 + 8*8 + 8 + 4*4 = 128 + 64 + 8 + 16 = 216 parameters
    assert_eq!(meta.total_parameters, 216);
    assert_eq!(meta.total_tensor_bytes, 432);
    assert_eq!(meta.header_sha256.len(), 64);

    let mut expected_dtypes = BTreeMap::new();
    expected_dtypes.insert("BF16".to_string(), 1);
    expected_dtypes.insert("F16".to_string(), 1);
    expected_dtypes.insert("F32".to_string(), 1);
    expected_dtypes.insert("F8_E4M3".to_string(), 1);
    assert_eq!(meta.dtype_breakdown, expected_dtypes);

    // Tensors are deterministically sorted by offset.
    assert_eq!(meta.tensors[0].name, "model.embed_tokens.weight");
    assert_eq!(meta.tensors[1].name, "model.layers.0.mlp.weight");
    assert_eq!(meta.tensors[2].name, "model.norm.weight");
    assert_eq!(meta.tensors[3].name, "model.fp8_proj.weight");

    // Secrets in __metadata__ must be completely redacted while preserving benign fields.
    assert_eq!(meta.redacted_secret_count, 3);
    assert_eq!(meta.metadata.get("format").map(String::as_str), Some("pt"));
    assert_eq!(
        meta.metadata.get("author").map(String::as_str),
        Some("panyaforge")
    );
    assert_eq!(
        meta.metadata.get("api_key").map(String::as_str),
        Some("[REDACTED]")
    );
    assert_eq!(
        meta.metadata.get("hf_token").map(String::as_str),
        Some("[REDACTED]")
    );
    assert_eq!(
        meta.metadata.get("tracking_dsn").map(String::as_str),
        Some("postgres://trainer:[REDACTED]@db.local:5432/runs")
    );
    let serialized = serde_json::to_string(&meta).unwrap();
    assert!(!serialized.contains(secret_openai));
    assert!(!serialized.contains(secret_hf));
    assert!(!serialized.contains("TopSecretPw99"));
}

#[test]
fn test_safetensors_rejects_oversized_truncated_overlapping_and_invalid_headers() {
    let dir = tempdir().unwrap();

    // 1. Oversized header_len (> 64 MiB and u64::MAX)
    for bad_len in [MAX_SAFETENSORS_HEADER_BYTES + 1, u64::MAX] {
        let p = dir.path().join(format!("oom_{bad_len}.safetensors"));
        let mut raw = Vec::new();
        raw.extend_from_slice(&bad_len.to_le_bytes());
        raw.extend_from_slice(b"{}");
        fs::write(&p, &raw).unwrap();
        assert!(inspect_safetensors_file(&p).is_err());
    }

    // 2. Truncated header (header_len exceeds file size)
    let p_trunc = dir.path().join("trunc.safetensors");
    let mut raw = Vec::new();
    raw.extend_from_slice(&500u64.to_le_bytes());
    raw.extend_from_slice(b"{\"a\":");
    fs::write(&p_trunc, &raw).unwrap();
    assert!(inspect_safetensors_file(&p_trunc).is_err());

    // 3. Overlapping tensor data_offsets ([0, 16] and [8, 24])
    let p_overlap = dir.path().join("overlap.safetensors");
    let h_overlap = r#"{
        "a": {"dtype": "F16", "shape": [8], "data_offsets": [0, 16]},
        "b": {"dtype": "F16", "shape": [8], "data_offsets": [8, 24]}
    }"#;
    fs::write(&p_overlap, build_safetensors_bytes(h_overlap, 32)).unwrap();
    let err = inspect_safetensors_file(&p_overlap).unwrap_err().to_string();
    assert!(err.contains("overlapping"));

    // 4. Out-of-bounds data_offsets (end > data section length)
    let p_oob = dir.path().join("oob.safetensors");
    let h_oob = r#"{"a": {"dtype": "F16", "shape": [8], "data_offsets": [0, 16]}}"#;
    fs::write(&p_oob, build_safetensors_bytes(h_oob, 8)).unwrap();
    let err = inspect_safetensors_file(&p_oob).unwrap_err().to_string();
    assert!(err.contains("exceed data section length"));

    // 5. Non-monotonic data_offsets ([16, 8])
    let p_nonmono = dir.path().join("nonmono.safetensors");
    let h_nonmono = r#"{"a": {"dtype": "F16", "shape": [4], "data_offsets": [16, 8]}}"#;
    fs::write(&p_nonmono, build_safetensors_bytes(h_nonmono, 32)).unwrap();
    assert!(inspect_safetensors_file(&p_nonmono).is_err());

    // 6. Shape vs byte span mismatch
    let p_mismatch = dir.path().join("mismatch.safetensors");
    let h_mismatch = r#"{"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 8]}}"#;
    fs::write(&p_mismatch, build_safetensors_bytes(h_mismatch, 16)).unwrap();
    let err = inspect_safetensors_file(&p_mismatch)
        .unwrap_err()
        .to_string();
    assert!(err.contains("does not match expected"));

    // 7. Unknown dtype
    let p_dtype = dir.path().join("bad_dtype.safetensors");
    let h_dtype = r#"{"a": {"dtype": "BOGUS99", "shape": [4], "data_offsets": [0, 8]}}"#;
    fs::write(&p_dtype, build_safetensors_bytes(h_dtype, 16)).unwrap();
    assert!(inspect_safetensors_file(&p_dtype).is_err());

    // 8. Top-level JSON array instead of object
    let p_arr = dir.path().join("top_array.safetensors");
    fs::write(&p_arr, build_safetensors_bytes("[1,2,3]", 0)).unwrap();
    assert!(inspect_safetensors_file(&p_arr).is_err());
}

// ---------------------------------------------------------------------------
// 4. Hardware Fit & Deployment Readiness Gate (All 4 Verdicts + Bilingual EN+TH)
// ---------------------------------------------------------------------------

fn synthetic_gguf_metadata(
    file_size_gb: f64,
    file_type: u32,
    native_ctx: u64,
) -> GgufMetadata {
    let file_size_bytes = (file_size_gb * 1024.0 * 1024.0 * 1024.0) as u64;
    GgufMetadata {
        path: "/models/llama3-8b.gguf".to_string(),
        version: 3,
        tensor_count: 291,
        metadata_kv_count: 20,
        file_size_bytes,
        header_size_bytes: 4096,
        header_sha256: "a".repeat(64),
        architecture: Some("llama".to_string()),
        model_name: Some("Llama-3-8B".to_string()),
        file_type: Some(file_type),
        quantization_hint: Some(gguf_file_type_name(file_type)),
        context_length: Some(native_ctx),
        embedding_length: Some(4096),
        block_count: Some(32),
        attention_head_count: Some(32),
        attention_head_count_kv: Some(8),
        metadata: BTreeMap::new(),
        redacted_secret_count: 0,
    }
}

fn synthetic_safetensors_metadata(
    params: u64,
    dtype: &str,
    bytes_per_param: u64,
) -> SafetensorsMetadata {
    let total_tensor_bytes = params * bytes_per_param;
    let mut dtype_breakdown = BTreeMap::new();
    dtype_breakdown.insert(dtype.to_string(), 100);
    let mut dtype_param_breakdown = BTreeMap::new();
    dtype_param_breakdown.insert(dtype.to_string(), params);
    SafetensorsMetadata {
        path: "/models/qwen2.5-7b/model.safetensors".to_string(),
        file_size_bytes: total_tensor_bytes + 4096,
        header_size_bytes: 4096,
        header_sha256: "b".repeat(64),
        tensor_count: 100,
        total_parameters: params,
        total_tensor_bytes,
        dtype_breakdown,
        dtype_param_breakdown,
        metadata: BTreeMap::new(),
        redacted_secret_count: 0,
        tensors: Vec::new(),
    }
}

#[test]
fn test_readiness_gate_ready_vs_warning_vs_blocked_gguf() {
    // 1. Comfortable fit: 8B Q4_K_M (~4.6 GB) on 16 GB VRAM, 8k ctx -> Ready!
    let q4_8b = synthetic_gguf_metadata(4.6, 15, 8192);
    let rtx_16g = HardwareBudget {
        total_ram_gb: 32.0,
        total_vram_gb: 16.0,
        cpu_cores: 12,
        target_context_len: 8192,
    };
    let report_ready = evaluate_deployment_readiness(&ArtifactSummary::Gguf(q4_8b.clone()), &rtx_16g);
    assert_eq!(report_ready.verdict, ReadinessVerdict::Ready);
    assert_eq!(report_ready.recommended_engine, DeployEngine::LlamaCpp);
    // Exact Llama-3 8B KV cache at 8192 ctx: 4 * 32 * 1024 * 8192 / GiB = 1.00 GB
    assert!((report_ready.kv_cache_memory_gb - 1.0).abs() < 0.02);
    assert!(report_ready.estimated_memory_gb < report_ready.available_budget_gb);
    assert_bilingual_report(&report_ready);

    // 2. ReadyWithQuantWarning — partial GPU spill into RAM (14 GB F16 on 12 GB VRAM + 32 GB RAM)
    let f16_8b = synthetic_gguf_metadata(14.0, 1, 8192);
    let rtx_12g_32g_ram = HardwareBudget {
        total_ram_gb: 32.0,
        total_vram_gb: 12.0,
        cpu_cores: 8,
        target_context_len: 8192,
    };
    let report_spill = evaluate_deployment_readiness(&ArtifactSummary::Gguf(f16_8b), &rtx_12g_32g_ram);
    assert_eq!(report_spill.verdict, ReadinessVerdict::ReadyWithQuantWarning);
    assert!(report_spill
        .checks
        .iter()
        .any(|c| c.id == "gpu_offload_partial" && c.status == CheckStatus::Warn));
    assert_bilingual_report(&report_spill);

    // 3. ReadyWithQuantWarning — ultra-low-bit quantization (Q2_K) even when VRAM is huge
    let q2_8b = synthetic_gguf_metadata(3.0, 10, 8192);
    let report_q2 = evaluate_deployment_readiness(&ArtifactSummary::Gguf(q2_8b), &rtx_16g);
    assert_eq!(report_q2.verdict, ReadinessVerdict::ReadyWithQuantWarning);
    assert!(report_q2
        .checks
        .iter()
        .any(|c| c.id == "quantization_profile" && c.status == CheckStatus::Warn));
    assert_bilingual_report(&report_q2);

    // 4. ReadyWithQuantWarning — requested context exceeds native model context
    let long_ctx_budget = HardwareBudget {
        total_ram_gb: 64.0,
        total_vram_gb: 24.0,
        cpu_cores: 16,
        target_context_len: 32768,
    };
    let report_ctx = evaluate_deployment_readiness(&ArtifactSummary::Gguf(q4_8b), &long_ctx_budget);
    assert_eq!(report_ctx.verdict, ReadinessVerdict::ReadyWithQuantWarning);
    assert!(report_ctx
        .checks
        .iter()
        .any(|c| c.id == "context_window" && c.status == CheckStatus::Warn));
    assert_bilingual_report(&report_ctx);

    // 5. BlockedInsufficientMemory — 70B Q4_K_M (~42 GB) on 8 GB VRAM + 16 GB RAM
    let q4_70b = synthetic_gguf_metadata(42.0, 15, 8192);
    let small_host = HardwareBudget {
        total_ram_gb: 16.0,
        total_vram_gb: 8.0,
        cpu_cores: 8,
        target_context_len: 8192,
    };
    let report_oom = evaluate_deployment_readiness(&ArtifactSummary::Gguf(q4_70b), &small_host);
    assert_eq!(report_oom.verdict, ReadinessVerdict::BlockedInsufficientMemory);
    assert!(report_oom.estimated_memory_gb > report_oom.available_budget_gb);
    assert!(report_oom
        .checks
        .iter()
        .any(|c| c.id == "memory_fit" && c.status == CheckStatus::Fail));
    assert_bilingual_report(&report_oom);
}

#[test]
fn test_readiness_gate_safetensors_ready_warning_and_blocked() {
    // 1. 7B BF16 (~13 GiB weights) on 24 GB VRAM (8k ctx) -> Ready + SGLang
    let bf16_7b = synthetic_safetensors_metadata(7_000_000_000, "BF16", 2);
    let rtx_4090 = HardwareBudget {
        total_ram_gb: 64.0,
        total_vram_gb: 24.0,
        cpu_cores: 16,
        target_context_len: 8192,
    };
    let r_ok = evaluate_deployment_readiness(&ArtifactSummary::Safetensors(bf16_7b.clone()), &rtx_4090);
    assert_eq!(r_ok.verdict, ReadinessVerdict::Ready);
    assert_eq!(r_ok.recommended_engine, DeployEngine::Sglang);
    assert_bilingual_report(&r_ok);

    // 2. 7B BF16 on 12 GB VRAM -> BlockedInsufficientMemory (Safetensors needs GPU VRAM)
    let rtx_12g = HardwareBudget {
        total_ram_gb: 64.0,
        total_vram_gb: 12.0,
        cpu_cores: 16,
        target_context_len: 8192,
    };
    let r_oom = evaluate_deployment_readiness(&ArtifactSummary::Safetensors(bf16_7b), &rtx_12g);
    assert_eq!(r_oom.verdict, ReadinessVerdict::BlockedInsufficientMemory);
    assert_eq!(r_oom.recommended_engine, DeployEngine::Vllm);
    assert_bilingual_report(&r_oom);

    // 3. 3B F32 (~11.2 GiB) on 24 GB VRAM -> ReadyWithQuantWarning (FP32 precision advisory)
    let f32_3b = synthetic_safetensors_metadata(3_000_000_000, "F32", 4);
    let r_fp32 = evaluate_deployment_readiness(&ArtifactSummary::Safetensors(f32_3b), &rtx_4090);
    assert_eq!(r_fp32.verdict, ReadinessVerdict::ReadyWithQuantWarning);
    assert!(r_fp32
        .checks
        .iter()
        .any(|c| c.id == "dtype_precision" && c.status == CheckStatus::Warn));
    assert_bilingual_report(&r_fp32);

    // 4. Small BF16 on CPU-only host -> ReadyWithQuantWarning (suggest GGUF + llama.cpp)
    let bf16_1b = synthetic_safetensors_metadata(1_000_000_000, "BF16", 2);
    let cpu_only = HardwareBudget {
        total_ram_gb: 32.0,
        total_vram_gb: 0.0,
        cpu_cores: 8,
        target_context_len: 4096,
    };
    let r_cpu = evaluate_deployment_readiness(&ArtifactSummary::Safetensors(bf16_1b), &cpu_only);
    assert_eq!(r_cpu.verdict, ReadinessVerdict::ReadyWithQuantWarning);
    assert_eq!(r_cpu.recommended_engine, DeployEngine::LlamaCpp);
    assert!(r_cpu
        .checks
        .iter()
        .any(|c| c.id == "accelerator_match" && c.status == CheckStatus::Warn));
    assert_bilingual_report(&r_cpu);
}

#[test]
fn test_readiness_gate_corrupt_artifacts_and_fail_closed_budgets() {
    let dir = tempdir().unwrap();

    // 1. Corrupt GGUF file routed via inspect_artifact_file -> BlockedCorruptArtifact
    let corrupt_gguf = dir.path().join("broken.gguf");
    fs::write(&corrupt_gguf, b"NOT_A_GGUF_FILE_PAYLOAD_1234567890").unwrap();
    let summary = inspect_artifact_file(&corrupt_gguf);
    assert!(matches!(summary, ArtifactSummary::Corrupt { .. }));

    let budget = HardwareBudget {
        total_ram_gb: 32.0,
        total_vram_gb: 24.0,
        cpu_cores: 8,
        target_context_len: 8192,
    };
    let report = evaluate_deployment_readiness(&summary, &budget);
    assert_eq!(report.verdict, ReadinessVerdict::BlockedCorruptArtifact);
    assert_bilingual_report(&report);

    // 2. Empty Safetensors ({} with 0 tensors) -> BlockedCorruptArtifact
    let empty_st = dir.path().join("empty.safetensors");
    fs::write(&empty_st, build_safetensors_bytes("{}", 0)).unwrap();
    let st_summary = inspect_artifact_file(&empty_st);
    let r_empty = evaluate_deployment_readiness(&st_summary, &budget);
    assert_eq!(r_empty.verdict, ReadinessVerdict::BlockedCorruptArtifact);
    assert_bilingual_report(&r_empty);

    // 3. Fail-closed NaN / negative hardware budget -> BlockedInsufficientMemory
    let ok_gguf = synthetic_gguf_metadata(4.0, 15, 8192);
    let bad_budget = HardwareBudget {
        total_ram_gb: f64::NAN,
        total_vram_gb: -10.0,
        cpu_cores: 0,
        target_context_len: 4096,
    };
    let r_bad_hw = evaluate_deployment_readiness(&ArtifactSummary::Gguf(ok_gguf), &bad_budget);
    assert_eq!(r_bad_hw.verdict, ReadinessVerdict::BlockedInsufficientMemory);
    assert_eq!(r_bad_hw.available_budget_gb, 0.0);
    assert_bilingual_report(&r_bad_hw);

    // 4. Nonexistent path via inspect_artifact_file -> BlockedCorruptArtifact (no panic)
    let missing = inspect_artifact_file(Path::new("/nonexistent/path/model.gguf"));
    let r_missing = evaluate_deployment_readiness(&missing, &budget);
    assert_eq!(r_missing.verdict, ReadinessVerdict::BlockedCorruptArtifact);
}

#[test]
fn test_hardware_budget_from_hardware_info_and_report_determinism() {
    let hw = HardwareInfo {
        os: "linux".to_string(),
        arch: "x86_64".to_string(),
        cpu_cores: 16,
        system_ram_gb: 64.0,
        is_apple_silicon: false,
        has_nvidia_rtx: true,
        has_amd_rocm: false,
        gpus: vec![
            GpuDeviceInfo {
                vendor: "nvidia".to_string(),
                name: "NVIDIA GeForce RTX 4090".to_string(),
                vram_gb: 24.0,
                compute_capability: Some("8.9".to_string()),
                driver_or_cuda: Some("550.54".to_string()),
            },
            GpuDeviceInfo {
                vendor: "nvidia".to_string(),
                name: "NVIDIA GeForce RTX 4090".to_string(),
                vram_gb: 24.0,
                compute_capability: Some("8.9".to_string()),
                driver_or_cuda: Some("550.54".to_string()),
            },
        ],
        detected_python_envs: Vec::new(),
        available_train_backends: Vec::new(),
        available_serve_engines: vec!["vllm".to_string()],
        recommended_train_backend: "unsloth".to_string(),
        recommended_serve_engine: "vllm".to_string(),
    };

    let budget = HardwareBudget::from_hardware_info(&hw, 16384);
    assert_eq!(budget.total_ram_gb, 64.0);
    assert_eq!(budget.total_vram_gb, 48.0);
    assert_eq!(budget.cpu_cores, 16);
    assert_eq!(budget.target_context_len, 16384);

    let artifact = ArtifactSummary::Safetensors(synthetic_safetensors_metadata(
        14_000_000_000,
        "BF16",
        2,
    ));
    let r1 = evaluate_deployment_readiness(&artifact, &budget);
    let r2 = evaluate_deployment_readiness(&artifact, &budget);
    assert_eq!(
        serde_json::to_string(&r1).unwrap(),
        serde_json::to_string(&r2).unwrap()
    );
    assert_eq!(r1.verdict, ReadinessVerdict::Ready);
}
