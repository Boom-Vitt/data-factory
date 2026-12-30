//! Pure-Rust multilingual (English + Thai + Code) entity, relation, and claim
//! extractor for the Second Brain Knowledge Graph & GraphRAG pipeline.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

use crate::brain::types::{BrainChunk, BrainDocKind, BrainDocument, EntityType, GraphClaim};

/// An entity extracted from a document or chunk before graph-level merging.
#[derive(Debug, Clone)]
pub struct ExtractedEntity {
    pub name: String,
    pub canonical_key: String,
    pub entity_type: EntityType,
    pub alias: Option<String>,
    pub description: String,
}

/// A directed typed edge extracted between two canonical entity keys.
#[derive(Debug, Clone)]
pub struct ExtractedEdge {
    pub source_key: String,
    pub target_key: String,
    pub relation: String,
    pub weight: f64,
    pub evidence: String,
}

/// Combined output of entity, relation, and claim extraction for one document.
#[derive(Debug, Clone, Default)]
pub struct ExtractionOutput {
    pub entities: Vec<ExtractedEntity>,
    pub edges: Vec<ExtractedEdge>,
    pub claims: Vec<GraphClaim>,
}

const MAX_COOCCUR_ENTITIES_PER_CHUNK: usize = 16;
const COOCCUR_WINDOW: usize = 3;
const MAX_COOCCUR_EDGES_PER_CHUNK: usize = 24;
const MAX_SECTION_EDGES_PER_CHUNK: usize = 16;
const MAX_CLAIMS_PER_CHUNK: usize = 16;
const MAX_EVIDENCE_CHARS: usize = 180;
const MAX_ENTITY_NAME_CHARS: usize = 96;
const MAX_EXTRACTION_CHARS_PER_CHUNK: usize = 32_768;
const MAX_SENTENCES_PER_CHUNK: usize = 512;
const MAX_OCCURRENCES_PER_SENTENCE: usize = 128;
const MAX_ENTITIES_PER_CHUNK: usize = 128;
const HEADING_ENTITY_EDGE_WEIGHT: f64 = 0.75;
const METADATA_RELATED_WEIGHT: f64 = 1.5;
const METADATA_DEPENDS_ON_WEIGHT: f64 = 2.0;
const METADATA_PROJECT_WEIGHT: f64 = 2.0;
const METADATA_AUTHOR_WEIGHT: f64 = 1.5;
const MAX_MANIFEST_DEPS: usize = 32;
const MAX_STACKTRACE_FRAMES_PER_CHUNK: usize = 24;
const MAX_MILESTONES_PER_CHUNK: usize = 6;
const MANIFEST_DEPENDS_ON_WEIGHT: f64 = 1.6;
const STACKTRACE_ERROR_IN_WEIGHT: f64 = 1.4;
const MILESTONE_EDGE_WEIGHT: f64 = 1.1;
const TEMPORAL_EDGE_WEIGHT: f64 = 1.0;

/// Known tools & frameworks sorted longest-first so compound names match before
/// shorter substrings (e.g. `GraphRAG` before `RAG`).
const KNOWN_TOOLS: &[&str] = &[
    "TensorRT-LLM",
    "PostgreSQL",
    "PanyaForge",
    "ExLlamaV2",
    "DeepSpeed",
    "llama.cpp",
    "OpenVINO",
    "Obsidian",
    "GraphRAG",
    "PyTorch",
    "Unsloth",
    "Axolotl",
    "Next.js",
    "SGLang",
    "Python",
    "Ollama",
    "Docker",
    "SQLite",
    "Tokio",
    "React",
    "vLLM",
    "Rust",
    "ONNX",
    "CUDA",
    "ROCm",
    "Axum",
    "MLX",
    "TRL",
    "MCP",
    "RAG",
];

const KNOWN_AI_ORGS: &[&str] = &[
    "scb10x",
    "qwen",
    "meta-llama",
    "google",
    "mistralai",
    "deepseek-ai",
    "openai",
    "anthropic",
    "microsoft",
    "huggingfaceh4",
    "baai",
    "sentence-transformers",
    "nomic-ai",
    "nvidia",
    "unsloth",
    "mlx-community",
    "openthaigpt",
    "airesearch",
    "pythainlp",
    "allenai",
    "cohereforai",
    "tiiuae",
    "bigcode",
    "codellama",
    "stabilityai",
    "black-forest-labs",
    "internlm",
    "thudm",
    "01-ai",
    "xai-org",
    "ibm-granite",
    "apple",
];

const NON_MODEL_PATH_PREFIXES: &[&str] = &[
    "src",
    "web",
    "docs",
    "doc",
    "tests",
    "test",
    "lib",
    "bin",
    "cmd",
    "pkg",
    "app",
    "api",
    "ui",
    "config",
    "scripts",
    "assets",
    "data",
    "build",
    "dist",
    "target",
    "node_modules",
    "var",
    "etc",
    "usr",
    "tmp",
    "home",
    "users",
    "http",
    "https",
    "file",
    "examples",
    "benches",
    "migrations",
];

const FILE_EXTENSIONS: &[&str] = &[
    "rs", "py", "ts", "tsx", "js", "jsx", "mjs", "cjs", "json", "toml", "yaml", "yml", "md", "mdx",
    "sql", "sh", "bash", "zsh", "html", "css", "scss", "go", "java", "kt", "c", "cc", "cpp", "h",
    "hpp", "swift", "rb", "php", "vue", "svelte", "proto", "tf", "txt", "csv", "jsonl", "lock",
    "xml", "ini", "cfg", "env",
];

const MODEL_NAME_SIGNALS: &[&str] = &[
    "llama", "gemma", "qwen", "typhoon", "mistral", "mixtral", "deepseek", "phi", "claude", "gpt",
    "gemini", "whisper", "bge", "embed", "rerank", "instruct", "chat", "coder", "vision", "vlm",
    "ocr", "asr", "gguf", "awq", "gptq", "fp8", "lora", "bert", "roberta", "wangchanberta",
];

const EN_STOPWORDS: &[&str] = &[
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do",
    "does", "did", "will", "would", "should", "could", "can", "may", "might", "must", "this",
    "that", "these", "those", "it", "its", "we", "our", "you", "your", "they", "their", "he",
    "she", "i", "me", "my", "what", "which", "who", "whom", "when", "where", "why", "how", "all",
    "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "not", "only",
    "own", "same", "so", "than", "too", "very", "just", "about", "into", "over", "after", "before",
    "between", "under", "above", "below", "up", "down", "out", "off", "then", "once", "here",
    "there", "also", "still", "even", "use", "uses", "used", "using", "make", "makes", "made",
    "get", "gets", "got", "set", "run", "runs", "see", "note", "please", "via", "vs", "versus",
    "decide", "decided", "decision", "prefer", "prefers", "fix", "fixes", "fixed", "bug", "error",
];

const TH_STOPWORDS: &[&str] = &[
    "และ", "หรือ", "แต่", "ใน", "ของ", "กับ", "ให้", "จาก", "เพื่อ", "ที่", "เป็น", "มี", "ได้",
    "ไม่", "ใช้", "ใช้งาน", "เลือกใช้", "ตัดสินใจ", "ยังไง", "อย่างไร", "คือ", "คืออะไร", "อะไร",
    "ทำไม", "ที่ไหน", "เมื่อไหร่", "บ้าง", "ไหม", "มั้ย", "ครับ", "ค่ะ", "คะ", "นะ", "นี้", "นั้น",
    "เรา", "ฉัน", "ผม", "คุณ", "เขา", "มัน", "จะ", "ต้อง", "ควร", "สามารถ", "แล้ว", "ก็", "ยัง",
    "อยู่", "โดย", "แบบ", "เรื่อง", "ข้อมูล", "ค้นหา", "หา", "ช่วย", "อธิบาย", "บอก", "ดู", "สำหรับ",
];

const CAP_PHRASE_STOP_STARTERS: &[&str] = &[
    "the", "this", "that", "these", "those", "in", "on", "at", "for", "with", "from", "to", "of",
    "and", "or", "but", "if", "when", "while", "where", "what", "why", "how", "we", "you", "it",
    "they", "a", "an", "is", "are", "was", "were", "be", "as", "by", "not", "no", "yes", "all",
    "some", "any", "each", "every", "here", "there", "after", "before", "during", "since", "until",
    "although", "because", "however", "therefore", "also", "then", "now", "just", "only", "still",
    "even", "see", "note", "please", "make", "use", "using", "run", "running", "add", "adding",
    "fix", "fixed", "fixes", "error", "bug", "decision", "decided", "panic",
];

const TEMPORAL_PREFIX_MODIFIERS_EN: &[&str] = &[
    "the", "a", "an", "our", "its", "their", "my", "this", "that", "old", "legacy", "previous",
    "prior", "former", "existing", "current", "original", "new", "newer", "modern", "native",
    "local", "remote", "custom", "default", "primary", "main", "all", "both", "database", "db",
    "engine", "model", "backend", "frontend", "server", "client", "service", "library",
    "framework", "tool", "runtime", "store", "storage", "system", "stack", "layer", "module",
    "crate", "package", "adapter", "driver", "api", "sdk", "cli", "ui",
];

const TEMPORAL_SUFFIX_MODIFIERS_EN: &[&str] = &[
    "now", "also", "already", "fully", "completely", "effectively", "officially", "directly",
    "largely", "mostly", "gradually", "eventually", "soon", "will", "shall", "has", "have",
    "had", "can", "may", "might", "should", "would", "must", "database", "db", "engine", "model",
    "backend", "frontend", "server", "client", "service", "library", "framework", "tool",
    "runtime", "store", "storage", "system", "stack", "layer", "module", "crate", "package",
    "adapter", "driver", "api", "sdk", "cli", "ui", "integration", "support", "plugin",
    "version", "release", "old", "legacy", "new",
];

const TEMPORAL_MODIFIERS_TH: &[&str] = &[
    "ฐานข้อมูล",
    "เฟรมเวิร์ก",
    "เซิร์ฟเวอร์",
    "เครื่องมือ",
    "ไลบรารี",
    "การใช้งาน",
    "เวอร์ชัน",
    "โมเดล",
    "ระบบ",
    "การใช้",
    "ฝั่ง",
    "รุ่น",
    "แบบ",
    "เดิม",
    "เก่า",
    "ใหม่",
    "ตัว",
    "การ",
];

struct CompiledPatterns {
    wikilink: Regex,
    hashtag: Regex,
    url: Regex,
    file_path: Regex,
    code_symbol_core: Regex,
    code_symbol_strict: Regex,
    org_model: Regex,
    model_size_tag: Regex,
    named_model: Regex,
    tool: Regex,
    tool_canonical: HashMap<String, &'static str>,
    decision_label: Regex,
    decision_en: Regex,
    decision_th_decide: Regex,
    decision_th_choose: Regex,
    fix_label: Regex,
    bug_label: Regex,
    panic_kw: Regex,
    rust_panic_frame: Regex,
    rust_bt_symbol: Regex,
    rust_bt_at: Regex,
    python_traceback_frame: Regex,
    capitalized_phrase: Regex,
    quoted_phrase: Regex,
    backtick_ident: Regex,
    code_ident: Regex,
    query_token: Regex,
    temporal_migrate_en: Regex,
    temporal_migrate_th: Regex,
    temporal_replace_with_en: Regex,
    temporal_passive_replace_en: Regex,
    temporal_supersede_en: Regex,
    temporal_replace_th: Regex,
    temporal_use_instead_th: Regex,
    temporal_deprecated_en: Regex,
    temporal_passive_deprecated_en: Regex,
    temporal_deprecated_th: Regex,
}

fn patterns() -> &'static CompiledPatterns {
    static PATTERNS: OnceLock<CompiledPatterns> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        let tool_alts = KNOWN_TOOLS
            .iter()
            .copied()
            .map(regex::escape)
            .collect::<Vec<_>>()
            .join("|");
        let tool_canonical = KNOWN_TOOLS
            .iter()
            .map(|&t| (t.to_ascii_lowercase(), t))
            .collect();

        CompiledPatterns {
            wikilink: Regex::new(r"\[\[([^\[\]\|#\n]+?)(?:#[^\[\]\|\n]+)?(?:\|([^\[\]\n]+?))?\]\]")
                .expect("valid wikilink regex"),
            hashtag: Regex::new(
                r"#([A-Za-z\u{0E01}-\u{0E3A}\u{0E40}-\u{0E4E}\u{0E50}-\u{0E59}][A-Za-z0-9_\-\u{0E01}-\u{0E3A}\u{0E40}-\u{0E4E}\u{0E50}-\u{0E59}]{1,48})",
            )
            .expect("valid hashtag regex"),
            url: Regex::new(r#"https?://[^\s<>"'`)\]]+"#).expect("valid url regex"),
            file_path: Regex::new(
                r"(?:[A-Za-z0-9_.\-]+/)+[A-Za-z0-9_.\-]+\.(?:rs|py|ts|tsx|js|jsx|mjs|cjs|json|toml|yaml|yml|md|mdx|sql|sh|bash|zsh|html|css|scss|go|java|kt|c|cc|cpp|h|hpp|swift|rb|php|vue|svelte|proto|tf|txt|csv|jsonl|lock|xml|ini|cfg|env)",
            )
            .expect("valid file_path regex"),
            code_symbol_core: Regex::new(
                r"\b(?:(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait)|(?:async\s+)?(?:def|class))\s+([A-Za-z_][A-Za-z0-9_]{1,63})",
            )
            .expect("valid code_symbol_core regex"),
            code_symbol_strict: Regex::new(
                r"\b(?:(?:pub(?:\([^)]*\))?\s+)?(?:type|mod)|(?:async\s+)?(?:interface|function))\s+([A-Za-z_][A-Za-z0-9_]{1,63})(?:\s*[(\{<:=;]|\s+(?:where|extends|implements)\b)",
            )
            .expect("valid code_symbol_strict regex"),
            org_model: Regex::new(
                r"[A-Za-z0-9][A-Za-z0-9._\-]{0,38}[A-Za-z0-9]/[A-Za-z0-9][A-Za-z0-9._\-]{1,78}[A-Za-z0-9]",
            )
            .expect("valid org_model regex"),
            model_size_tag: Regex::new(r"(?i)(?:^|[^a-z0-9])\d+(?:\.\d+)?[bm](?:$|[^a-z0-9])")
                .expect("valid model_size_tag regex"),
            named_model: Regex::new(
                r"(?i)(?:Llama[-\s]?[234](?:\.\d+)?(?:-[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)*|Gemma[-\s]?[23](?:\.\d+)?(?:-[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)*|Qwen[-\s]?[123](?:\.\d+)?(?:-[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)*|Typhoon[-\s]?[12](?:\.\d+)?(?:-[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)*|Claude(?:[-\s]+(?:(?:3(?:\.\d+)?|4(?:\.\d+)?)|Opus|Sonnet|Haiku)){0,3}|GPT[-\s]?[345](?:o|\.\d+)?(?:-[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)*|Gemini(?:[-\s]+(?:(?:1\.5|2\.0|2\.5|3(?:\.\d+)?)|Pro|Flash|Ultra|Nano|Lite)){0,3}|DeepSeek[-\s]?(?:V[23]|R1|Coder)(?:-[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)*|Mistral(?:[-\s]+(?:7B|Small|Medium|Large|Nemo))?|Mixtral(?:[-\s]?\d+x\d+B)?|Phi[-\s]?[34](?:-[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)*|Whisper(?:[-\s]+(?:v[23]|large|medium|small|base|tiny)(?:-[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)*)?)",
            )
            .expect("valid named_model regex"),
            tool: Regex::new(&format!("(?i)({tool_alts})")).expect("valid tool regex"),
            tool_canonical,
            decision_label: Regex::new(r"(?i)\bDecision\s*:\s*(.+)")
                .expect("valid decision_label regex"),
            decision_en: Regex::new(r"(?i)\bDecided(?:\s+to)?\s+(.+)")
                .expect("valid decision_en regex"),
            decision_th_decide: Regex::new(r"ตัดสินใจ(?:ที่จะ)?\s*(.+)")
                .expect("valid decision_th_decide regex"),
            decision_th_choose: Regex::new(r"เลือกใช้\s*(.+)")
                .expect("valid decision_th_choose regex"),
            fix_label: Regex::new(r"(?i)(?:\bFix(?:ed|es)?\s*:\s*|แก้ไขบั๊ก[:\s]*|แก้บั๊ก[:\s]*)(.+)")
                .expect("valid fix_label regex"),
            bug_label: Regex::new(
                r"(?:\b[A-Z][A-Za-z0-9]*(?:Error|Exception)\s*:\s*|(?i:\b(?:Error|Bug|Panic|Exception)\s*:\s*)|บั๊ก\s*:\s*)(.+)",
            )
            .expect("valid bug_label regex"),
            panic_kw: Regex::new(r"(?i)\bpanic(?:ked|s)?\b").expect("valid panic_kw regex"),
            rust_panic_frame: Regex::new(
                r#"(?i)\bpanicked\s+at\s+(?:(?:'[^'\n]*'|"[^"\n]*")\s*,\s*)?([A-Za-z0-9_./\\\-]+\.[A-Za-z0-9]{1,8}):(\d+)(?::\d+)?"#,
            )
            .expect("valid rust_panic_frame regex"),
            rust_bt_symbol: Regex::new(
                r"^\s*\d+:\s+(?:0x[0-9a-fA-F]+\s+-\s+)?([A-Za-z_][A-Za-z0-9_:<>\{\}]*)",
            )
            .expect("valid rust_bt_symbol regex"),
            rust_bt_at: Regex::new(
                r"\bat\s+([A-Za-z0-9_./\\\-]+\.[A-Za-z0-9]{1,8}):(\d+)(?::\d+)?",
            )
            .expect("valid rust_bt_at regex"),
            python_traceback_frame: Regex::new(
                r#"File\s+"([^"\n]+)",\s*line\s+(\d+)(?:,\s*in\s+([A-Za-z_<][A-Za-z0-9_<>.\-]*))?"#,
            )
            .expect("valid python_traceback_frame regex"),
            capitalized_phrase: Regex::new(r"\b([A-Z][a-z]{1,24}(?:\s+[A-Z][a-z]{1,24}){1,3})\b")
                .expect("valid capitalized_phrase regex"),
            quoted_phrase: Regex::new(
                r#"(?:"([^"\n]{2,64})"|“([^”\n]{2,64})”|「([^」\n]{2,64})」|『([^』\n]{2,64})』|'([A-Za-z\u{0E01}-\u{0E59}][^'\n]{2,52})')"#,
            )
            .expect("valid quoted_phrase regex"),
            backtick_ident: Regex::new(r"`([^`\n]{2,64})`").expect("valid backtick_ident regex"),
            code_ident: Regex::new(r"\b(?:[a-z][a-z0-9]*(?:_[a-z0-9]+)+|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*)\b")
                .expect("valid code_ident regex"),
            query_token: Regex::new(
                r"[\u{0E01}-\u{0E3A}\u{0E40}-\u{0E4E}\u{0E50}-\u{0E59}]{2,}|[A-Za-z][A-Za-z0-9_\-\.]{2,}",
            )
            .expect("valid query_token regex"),
            temporal_migrate_en: Regex::new(
                r"(?i)\b(?:migrat(?:ed|es|ing)|switch(?:ed|es|ing)|mov(?:ed|es|ing))\s+from\s+([^\n,;!?]{1,100}?)\s+to\s+([^\n,;!?]{1,100})",
            )
            .expect("valid temporal_migrate_en regex"),
            temporal_migrate_th: Regex::new(
                r"(?:เปลี่ยนจาก\s*([^\n,;!?]{1,100}?)\s*(?:มา|ไป)?เป็น\s*([^\n,;!?]{1,100})|ย้ายจาก\s*([^\n,;!?]{1,100}?)\s*ไป(?:ยัง|ใช้|เป็น)?\s*([^\n,;!?]{1,100}))",
            )
            .expect("valid temporal_migrate_th regex"),
            temporal_replace_with_en: Regex::new(
                r"(?i)\breplac(?:ed|es|ing|e)\s+([^\n,;!?]{1,100}?)\s+with\s+([^\n,;!?]{1,100})",
            )
            .expect("valid temporal_replace_with_en regex"),
            temporal_passive_replace_en: Regex::new(
                r"(?i)\b(?:was|is|were|are|got|been)\s+(?:replaced|superseded)\s+by\s+([^\n,;!?]{1,100})",
            )
            .expect("valid temporal_passive_replace_en regex"),
            temporal_supersede_en: Regex::new(
                r"(?i)\b(?:replaces|replaced|supersedes|superseded)\s+([^\n,;!?]{1,100})",
            )
            .expect("valid temporal_supersede_en regex"),
            temporal_replace_th: Regex::new(
                r"แทนที่\s*([^\n,;!?]{1,100}?)\s*ด้วย\s*([^\n,;!?]{1,100})",
            )
            .expect("valid temporal_replace_th regex"),
            temporal_use_instead_th: Regex::new(
                r"ใช้\s*([^\n,;!?]{1,100}?)\s*แทน(?:ที่)?\s*([^\n,;!?]{1,100})",
            )
            .expect("valid temporal_use_instead_th regex"),
            temporal_deprecated_en: Regex::new(
                r"(?i)\b(?:deprecat(?:ed|es|ing|e)|no\s+longer\s+us(?:es|e|ing)|remov(?:ed|es|ing))\s+([^\n,;!?]{1,100})",
            )
            .expect("valid temporal_deprecated_en regex"),
            temporal_passive_deprecated_en: Regex::new(
                r"(?i)\b(?:is|was|are|were|been)\s+(?:deprecated|removed)\b",
            )
            .expect("valid temporal_passive_deprecated_en regex"),
            temporal_deprecated_th: Regex::new(
                r"(?:เลิกใช้|ยกเลิก(?:การใช้)?)\s*([^\n,;!?]{1,100})",
            )
            .expect("valid temporal_deprecated_th regex"),
        }
    })
}

fn milestone_regex() -> &'static Regex {
    static MILESTONE_RE: OnceLock<Regex> = OnceLock::new();
    MILESTONE_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:v\d+\.\d+(?:\.\d+)?(?:-(?:alpha|beta|rc|pre|dev|preview|nightly)(?:[.\-]?\d+)?)?|(?:Phase|Sprint|Milestone)[ \t\-]+\d+(?:\.\d+)?|Release[ \t\-]+\d+\.\d+(?:\.\d+)?|Q[1-4][ \t\-]+(?:19|20)\d{2}|(?:19|20)\d{2}[ \t\-]+Q[1-4])",
        )
        .expect("valid milestone regex")
    })
}

/// Returns true for Thai consonants, vowels, tone marks, and digits.
fn is_thai_char(c: char) -> bool {
    matches!(
        c,
        '\u{0E01}'..='\u{0E3A}' | '\u{0E40}'..='\u{0E4E}' | '\u{0E50}'..='\u{0E59}'
    )
}

/// Canonicalizes an entity string into a stable graph key:
/// Unicode NFC normalized, lowercased, whitespace and separators collapsed to `-`,
/// surrounding punctuation stripped, preserving Thai (including vowels/tone marks)
/// and ASCII/Unicode alphanumerics.
pub fn canonicalize_entity_key(raw: &str) -> String {
    let normalized: String = raw
        .trim()
        .nfc()
        .collect::<String>()
        .replace("\u{0E4D}\u{0E32}", "\u{0E33}")
        .to_lowercase();
    let mut out = String::with_capacity(normalized.len());
    let mut prev_sep = false;

    for c in normalized.chars() {
        if c.is_ascii_alphanumeric() || is_thai_char(c) || c.is_alphanumeric() {
            out.push(c);
            prev_sep = false;
        } else if !out.is_empty() && !prev_sep {
            out.push('-');
            prev_sep = true;
        }
    }

    let trimmed_len = out.trim_end_matches('-').len();
    out.truncate(trimmed_len);
    out
}

/// UTF-8 safe truncation to at most `max_chars` Unicode scalar values.
fn truncate_utf8(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    let mut chars = trimmed.chars();
    let taken: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{}...", taken.trim_end())
    } else {
        taken
    }
}

/// Returns a UTF-8 safe prefix slice of `text` bounded to at most `max_chars`
/// Unicode scalar values.
fn bound_extraction_text(text: &str, max_chars: usize) -> &str {
    if text.len() <= max_chars {
        return text;
    }
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text,
    }
}

fn has_ascii_word_boundaries(haystack: &str, start: usize, end: usize) -> bool {
    let prev_ok = match haystack[..start].chars().next_back() {
        Some(c) => !c.is_ascii_alphanumeric() && c != '_',
        None => true,
    };
    let next_ok = match haystack[end..].chars().next() {
        Some(c) => !c.is_ascii_alphanumeric() && c != '_',
        None => true,
    };
    prev_ok && next_ok
}

fn is_followed_by_dot_digit(haystack: &str, end: usize) -> bool {
    haystack[end..]
        .strip_prefix('.')
        .and_then(|rest| rest.chars().next())
        .is_some_and(|c| c.is_ascii_digit())
}

fn spans_overlap(spans: &[(usize, usize)], start: usize, end: usize) -> bool {
    spans.iter().any(|&(s, e)| start < e && end > s)
}

fn entity_type_priority(t: EntityType) -> u8 {
    match t {
        EntityType::Model => 10,
        EntityType::Tool => 9,
        EntityType::File => 8,
        EntityType::Symbol | EntityType::Url => 7,
        EntityType::Decision | EntityType::Bug => 6,
        EntityType::Project | EntityType::Person | EntityType::Organization => 5,
        EntityType::Tag => 4,
        EntityType::Concept => 2,
    }
}

fn is_hex_color(tag: &str) -> bool {
    (tag.len() == 3 || tag.len() == 6 || tag.len() == 8)
        && tag.chars().all(|c| c.is_ascii_hexdigit())
}

fn is_preprocessor_directive(tag: &str) -> bool {
    matches!(
        tag.to_ascii_lowercase().as_str(),
        "include" | "define" | "ifdef" | "ifndef" | "endif" | "pragma" | "undef" | "elif"
    )
}

fn is_likely_org_model(candidate: &str, size_tag_re: &Regex) -> bool {
    let Some((org, model)) = candidate.split_once('/') else {
        return false;
    };
    if org.is_empty() || model.len() < 3 {
        return false;
    }

    let org_lower = org.to_ascii_lowercase();
    let model_lower = model.to_ascii_lowercase();

    // Reject common directory prefixes or domain names.
    if NON_MODEL_PATH_PREFIXES.contains(&org_lower.as_str()) {
        return false;
    }
    if org_lower.ends_with(".com")
        || org_lower.ends_with(".org")
        || org_lower.ends_with(".net")
        || org_lower.ends_with(".io")
        || org_lower.ends_with(".dev")
        || org_lower.ends_with(".co")
        || org_lower.ends_with(".ai")
        || org_lower.starts_with('.')
    {
        return false;
    }

    // Reject file paths with known file extensions.
    if matches!(
        model_lower.rsplit_once('.'),
        Some((_, ext)) if FILE_EXTENSIONS.contains(&ext)
    ) {
        return false;
    }

    if KNOWN_AI_ORGS.contains(&org_lower.as_str()) {
        return true;
    }

    if size_tag_re.is_match(&model_lower) {
        return true;
    }

    MODEL_NAME_SIGNALS
        .iter()
        .any(|sig| model_lower.contains(sig))
}

fn trim_trailing_url_punct(raw: &str) -> &str {
    raw.trim_end_matches(['.', ',', ';', ':', '!', '?', ')', ']', '}', '\'', '"'])
}

fn contains_ascii_word(haystack_lower: &str, needle: &str) -> bool {
    let mut offset = 0;
    while let Some(pos) = haystack_lower[offset..].find(needle) {
        let start = offset + pos;
        let end = start + needle.len();
        if has_ascii_word_boundaries(haystack_lower, start, end) {
            return true;
        }
        offset = start + 1;
        while offset < haystack_lower.len() && !haystack_lower.is_char_boundary(offset) {
            offset += 1;
        }
    }
    false
}

fn contains_thai_fix_cue(text: &str) -> bool {
    if text.contains("แก้ไขบั๊ก")
        || text.contains("แก้บั๊ก")
        || text.contains("แก้ไข")
        || text.contains("แก้ปัญหา")
    {
        return true;
    }
    let mut offset = 0;
    while let Some(pos) = text[offset..].find("แก้") {
        let end = offset + pos + "แก้".len();
        let next_char = text[end..].chars().next();
        if next_char != Some('ว') {
            return true;
        }
        offset = end;
    }
    false
}

fn detect_verbal_relation(snippet: &str) -> Option<&'static str> {
    let lower = snippet.to_lowercase();

    if contains_thai_fix_cue(&lower)
        || contains_ascii_word(&lower, "fixes")
        || contains_ascii_word(&lower, "fixed")
        || contains_ascii_word(&lower, "fix")
        || contains_ascii_word(&lower, "resolves")
        || contains_ascii_word(&lower, "resolved")
        || contains_ascii_word(&lower, "patches")
        || contains_ascii_word(&lower, "patched")
    {
        return Some("FIXES");
    }

    if lower.contains("ตัดสินใจ")
        || contains_ascii_word(&lower, "decided")
        || contains_ascii_word(&lower, "decision")
        || contains_ascii_word(&lower, "chose")
        || contains_ascii_word(&lower, "chosen")
    {
        return Some("DECIDED");
    }

    if lower.contains("พึ่งพา")
        || lower.contains("ต้องใช้")
        || lower.contains("อาศัย")
        || contains_ascii_word(&lower, "depends on")
        || contains_ascii_word(&lower, "depend on")
        || contains_ascii_word(&lower, "depending on")
        || contains_ascii_word(&lower, "relies on")
        || contains_ascii_word(&lower, "rely on")
        || contains_ascii_word(&lower, "requires")
        || contains_ascii_word(&lower, "require")
        || contains_ascii_word(&lower, "built on")
    {
        return Some("DEPENDS_ON");
    }

    if lower.contains("สร้าง")
        || lower.contains("พัฒนา")
        || contains_ascii_word(&lower, "implements")
        || contains_ascii_word(&lower, "implement")
        || contains_ascii_word(&lower, "implemented")
        || contains_ascii_word(&lower, "implementing")
        || contains_ascii_word(&lower, "builds")
        || contains_ascii_word(&lower, "built")
    {
        return Some("IMPLEMENTS");
    }

    if lower.contains("ชอบ")
        || lower.contains("นิยม")
        || contains_ascii_word(&lower, "prefers")
        || contains_ascii_word(&lower, "prefer")
        || contains_ascii_word(&lower, "preferred")
        || contains_ascii_word(&lower, "favors")
        || contains_ascii_word(&lower, "favor")
    {
        return Some("PREFERS");
    }

    if !lower.contains("เลิกใช้")
        && !lower.contains("ไม่ใช้")
        && !contains_ascii_word(&lower, "no longer")
        && (lower.contains("เลือกใช้")
            || lower.contains("ใช้งาน")
            || lower.contains("ใช้")
            || contains_ascii_word(&lower, "uses")
            || contains_ascii_word(&lower, "used")
            || contains_ascii_word(&lower, "using")
            || contains_ascii_word(&lower, "use")
            || contains_ascii_word(&lower, "powered by"))
    {
        return Some("USES");
    }

    None
}

fn relation_weight(relation: &str) -> f64 {
    match relation {
        "AUTHORED_BY" => 1.5,
        "ERROR_IN" => STACKTRACE_ERROR_IN_WEIGHT,
        "TARGET_MILESTONE" => MILESTONE_EDGE_WEIGHT,
        "MIGRATED_TO" | "REPLACED_BY" | "SUPERSEDES" | "DEPRECATED" => TEMPORAL_EDGE_WEIGHT,
        "FIXES" | "LINKS_TO" | "DEFINED_IN" => 1.0,
        "DECIDED" | "DEPENDS_ON" | "IMPLEMENTS" => 0.95,
        "USES" | "PART_OF" => 0.9,
        "PREFERS" => 0.85,
        "TAGGED_WITH" => 0.8,
        "MENTIONS" => 0.75,
        "CO_OCCURS" => 0.35,
        _ => 0.7,
    }
}

fn parse_wikilink_ref(raw: &str) -> (&str, Option<String>) {
    let clean = raw
        .trim()
        .trim_start_matches("[[")
        .trim_end_matches("]]")
        .trim();
    match clean.split_once('|') {
        Some((t, a)) => (
            t.split('#').next().unwrap_or(t).trim(),
            Some(a.trim().to_string()).filter(|s| !s.is_empty()),
        ),
        None => (clean.split('#').next().unwrap_or(clean).trim(), None),
    }
}

fn split_metadata_items(raw: &str) -> Vec<&str> {
    let trimmed = raw.trim();
    let unwrapped = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);

    unwrapped
        .split([',', ';'])
        .map(|item| item.trim().trim_matches(['"', '\'']).trim())
        .filter(|item| !item.is_empty())
        .collect()
}

fn metadata_values<'a>(doc: &'a BrainDocument, keys: &[&str]) -> Vec<&'a str> {
    keys.iter()
        .filter_map(|k| doc.metadata.get(*k))
        .map(String::as_str)
        .filter(|v| !v.trim().is_empty())
        .collect()
}

fn classify_metadata_target(target: &str) -> (&str, EntityType) {
    let lower = target.to_ascii_lowercase();
    if let Some(&canonical_tool) = patterns().tool_canonical.get(&lower) {
        return (canonical_tool, EntityType::Tool);
    }
    (target, EntityType::Concept)
}

fn relation_claim_confidence(relation: &str) -> f64 {
    match relation {
        "DECIDED" | "FIXES" | "MIGRATED_TO" | "REPLACED_BY" | "SUPERSEDES" | "DEPRECATED" => 0.9,
        "PREFERS" | "DEPENDS_ON" | "IMPLEMENTS" | "TARGET_MILESTONE" => 0.85,
        "USES" => 0.8,
        _ => 0.75,
    }
}

fn is_claim_relation(relation: &str) -> bool {
    matches!(
        relation,
        "DECIDED" | "FIXES" | "PREFERS" | "USES" | "DEPENDS_ON" | "IMPLEMENTS"
    )
}

fn deterministic_claim_id(subject_id: &str, predicate: &str, chunk_id: &str, object_text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(subject_id.as_bytes());
    hasher.update(b"|");
    hasher.update(predicate.as_bytes());
    hasher.update(b"|");
    hasher.update(chunk_id.as_bytes());
    hasher.update(b"|");
    hasher.update(object_text.as_bytes());
    let digest = hex::encode(hasher.finalize());
    format!("claim_{}", &digest[..16])
}

/// Splits a block of text into sentence-like segments without breaking
/// filenames (`src/a.rs`), decimals (`2.1`), or URLs (`https://a.b`).
fn split_sentences(text: &str) -> Vec<&str> {
    let mut sentences = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut start = 0usize;
        let mut chars = line.char_indices().peekable();
        while let Some((idx, ch)) = chars.next() {
            if !matches!(ch, '.' | '!' | '?' | ';') {
                continue;
            }
            let Some(&(next_idx, next_ch)) = chars.peek() else {
                continue;
            };
            if !next_ch.is_whitespace() {
                continue;
            }
            let end = idx + ch.len_utf8();
            let seg = line[start..end].trim();
            if !seg.is_empty() {
                sentences.push(seg);
            }
            start = next_idx;
        }
        let tail = line[start..].trim();
        if !tail.is_empty() {
            sentences.push(tail);
        }
    }
    sentences
}

#[derive(Debug, Clone)]
struct SpanOccurrence {
    start: usize,
    end: usize,
    key: String,
    entity_type: EntityType,
}

struct Accumulator {
    entities: Vec<ExtractedEntity>,
    entity_index: HashMap<String, usize>,
    edges: Vec<ExtractedEdge>,
    edge_index: HashMap<(String, String, String), usize>,
    typed_pairs: HashSet<(String, String)>,
    claims: Vec<GraphClaim>,
    claim_keys: HashSet<(String, String, String)>,
}

impl Accumulator {
    fn new() -> Self {
        Self {
            entities: Vec::new(),
            entity_index: HashMap::new(),
            edges: Vec::new(),
            edge_index: HashMap::new(),
            typed_pairs: HashSet::new(),
            claims: Vec::new(),
            claim_keys: HashSet::new(),
        }
    }

    fn add_entity(
        &mut self,
        name: &str,
        entity_type: EntityType,
        alias: Option<String>,
        description: String,
    ) -> Option<String> {
        let clean_name = truncate_utf8(name, MAX_ENTITY_NAME_CHARS);
        let key = canonicalize_entity_key(&clean_name);
        if key.len() < 2 {
            return None;
        }

        if let Some(&idx) = self.entity_index.get(&key) {
            let existing = &mut self.entities[idx];
            if entity_type_priority(entity_type) > entity_type_priority(existing.entity_type) {
                existing.entity_type = entity_type;
                if matches!(entity_type, EntityType::Tool | EntityType::Model | EntityType::File) {
                    existing.name = clean_name;
                }
            }
            if existing.alias.is_none() && alias.is_some() {
                existing.alias = alias;
            }
            if existing.description.is_empty() && !description.is_empty() {
                existing.description = description;
            }
            return Some(key);
        }

        let idx = self.entities.len();
        self.entities.push(ExtractedEntity {
            name: clean_name,
            canonical_key: key.clone(),
            entity_type,
            alias,
            description,
        });
        self.entity_index.insert(key.clone(), idx);
        Some(key)
    }

    fn add_entity_alias(&mut self, canonical_key: &str, alias: &str) {
        let clean_alias = truncate_utf8(alias, MAX_ENTITY_NAME_CHARS);
        if clean_alias.is_empty() {
            return;
        }
        let Some(&idx) = self.entity_index.get(canonical_key) else {
            return;
        };
        if self.entities[idx].name.eq_ignore_ascii_case(&clean_alias) {
            return;
        }
        let already_present = self.entities.iter().any(|e| {
            e.canonical_key == canonical_key
                && e.alias
                    .as_deref()
                    .is_some_and(|a| a.eq_ignore_ascii_case(&clean_alias))
        });
        if already_present {
            return;
        }
        if self.entities[idx].alias.is_none() {
            self.entities[idx].alias = Some(clean_alias);
        } else {
            let name = self.entities[idx].name.clone();
            let entity_type = self.entities[idx].entity_type;
            self.entities.push(ExtractedEntity {
                name,
                canonical_key: canonical_key.to_string(),
                entity_type,
                alias: Some(clean_alias),
                description: String::new(),
            });
        }
    }

    fn add_edge(
        &mut self,
        source_key: &str,
        target_key: &str,
        relation: &str,
        weight: f64,
        evidence: &str,
    ) {
        if source_key.is_empty() || target_key.is_empty() || source_key == target_key {
            return;
        }

        let ordered_pair = if source_key < target_key {
            (source_key.to_string(), target_key.to_string())
        } else {
            (target_key.to_string(), source_key.to_string())
        };

        if relation == "CO_OCCURS" && self.typed_pairs.contains(&ordered_pair) {
            return;
        }
        if relation != "CO_OCCURS" {
            self.typed_pairs.insert(ordered_pair);
        }

        let map_key = (
            source_key.to_string(),
            target_key.to_string(),
            relation.to_string(),
        );
        let safe_evidence = truncate_utf8(evidence, MAX_EVIDENCE_CHARS);

        if let Some(&idx) = self.edge_index.get(&map_key) {
            let existing = &mut self.edges[idx];
            existing.weight = (existing.weight + 0.15).max(weight).min(2.0);
            if existing.evidence.is_empty() && !safe_evidence.is_empty() {
                existing.evidence = safe_evidence;
            }
            return;
        }

        let idx = self.edges.len();
        self.edges.push(ExtractedEdge {
            source_key: source_key.to_string(),
            target_key: target_key.to_string(),
            relation: relation.to_string(),
            weight,
            evidence: safe_evidence,
        });
        self.edge_index.insert(map_key, idx);
    }

    fn add_claim(
        &mut self,
        subject_id: &str,
        predicate: &str,
        object_text: &str,
        ctx: &ChunkContext<'_>,
        chunk_claim_count: &mut usize,
    ) {
        if *chunk_claim_count >= MAX_CLAIMS_PER_CHUNK || subject_id.is_empty() {
            return;
        }
        let safe_object = truncate_utf8(object_text, MAX_EVIDENCE_CHARS);
        if safe_object.is_empty() {
            return;
        }
        let dedup_key = (
            subject_id.to_string(),
            predicate.to_string(),
            safe_object.clone(),
        );
        if !self.claim_keys.insert(dedup_key) {
            return;
        }
        let id = deterministic_claim_id(subject_id, predicate, ctx.chunk_id, &safe_object);
        self.claims.push(GraphClaim {
            id,
            subject_id: subject_id.to_string(),
            predicate: predicate.to_string(),
            object_text: safe_object,
            confidence: relation_claim_confidence(predicate),
            source_chunk_id: ctx.chunk_id.to_string(),
            timestamp: ctx.timestamp.to_string(),
        });
        *chunk_claim_count += 1;
    }

    fn into_output(self) -> ExtractionOutput {
        ExtractionOutput {
            entities: self.entities,
            edges: self.edges,
            claims: self.claims,
        }
    }
}

struct ChunkContext<'a> {
    doc_anchor: Option<&'a str>,
    file_anchor: Option<&'a str>,
    section: Option<&'a str>,
    doc_kind: BrainDocKind,
    chunk_id: &'a str,
    timestamp: &'a str,
}

fn extract_sentence_entities(
    sentence: &str,
    ctx: &ChunkContext<'_>,
    acc: &mut Accumulator,
    chunk_milestones: &mut HashSet<String>,
    chunk_entity_limit: usize,
) -> (Vec<SpanOccurrence>, Vec<String>) {
    let p = patterns();
    let mut occupied: Vec<(usize, usize)> = Vec::new();
    let mut occurrences: Vec<SpanOccurrence> = Vec::new();
    let mut sentence_milestones: Vec<String> = Vec::new();
    let has_ascii_alpha = sentence.bytes().any(|b| b.is_ascii_alphabetic());
    let has_ascii_digit = sentence.bytes().any(|b| b.is_ascii_digit());
    let at_cap = |occ_len: usize, ent_len: usize| {
        occ_len >= MAX_OCCURRENCES_PER_SENTENCE || ent_len >= chunk_entity_limit
    };

    // 1. URLs
    if !at_cap(occurrences.len(), acc.entities.len()) && sentence.contains("://") {
        for m in p.url.find_iter(sentence) {
            if at_cap(occurrences.len(), acc.entities.len())
                || occupied.len() >= MAX_OCCURRENCES_PER_SENTENCE * 2
            {
                break;
            }
            let trimmed = trim_trailing_url_punct(m.as_str());
            if trimmed.len() <= "https://".len() {
                continue;
            }
            let end = m.start() + trimmed.len();
            if let Some(key) = acc.add_entity(trimmed, EntityType::Url, None, String::new()) {
                occupied.push((m.start(), end));
                occurrences.push(SpanOccurrence {
                    start: m.start(),
                    end,
                    key,
                    entity_type: EntityType::Url,
                });
            }
        }
    }

    // 2. Obsidian [[wikilinks]]
    if !at_cap(occurrences.len(), acc.entities.len())
        && occupied.len() < MAX_OCCURRENCES_PER_SENTENCE * 2
        && sentence.contains("[[")
        && sentence.contains("]]")
    {
        for cap in p.wikilink.captures_iter(sentence) {
            if at_cap(occurrences.len(), acc.entities.len())
                || occupied.len() >= MAX_OCCURRENCES_PER_SENTENCE * 2
            {
                break;
            }
            let full = cap.get(0).expect("group 0 exists");
            if spans_overlap(&occupied, full.start(), full.end()) {
                continue;
            }
            let target = cap.get(1).map(|m| m.as_str().trim()).unwrap_or_default();
            let alias = cap
                .get(2)
                .map(|m| m.as_str().trim().to_string())
                .filter(|a| !a.is_empty());
            if target.is_empty() {
                continue;
            }
            if let Some(key) = acc.add_entity(target, EntityType::Concept, alias, String::new()) {
                occupied.push((full.start(), full.end()));
                if let Some(anchor) = ctx.doc_anchor {
                    acc.add_edge(anchor, &key, "LINKS_TO", relation_weight("LINKS_TO"), sentence);
                }
                occurrences.push(SpanOccurrence {
                    start: full.start(),
                    end: full.end(),
                    key,
                    entity_type: EntityType::Concept,
                });
            }
        }
    }

    // 3. #tags
    if !at_cap(occurrences.len(), acc.entities.len()) && sentence.contains('#') {
        for cap in p.hashtag.captures_iter(sentence) {
            if at_cap(occurrences.len(), acc.entities.len()) {
                break;
            }
            let full = cap.get(0).expect("group 0 exists");
            if spans_overlap(&occupied, full.start(), full.end()) {
                continue;
            }
            let prev_ok = match sentence[..full.start()].chars().next_back() {
                Some(c) => !c.is_alphanumeric() && !is_thai_char(c) && c != '#' && c != '/',
                None => true,
            };
            if !prev_ok {
                continue;
            }
            let tag = cap.get(1).map(|m| m.as_str()).unwrap_or_default();
            if tag.is_empty() || is_hex_color(tag) || is_preprocessor_directive(tag) {
                continue;
            }
            occupied.push((full.start(), full.end()));
            if let Some(key) = acc.add_entity(tag, EntityType::Tag, None, String::new()) {
                if let Some(anchor) = ctx.doc_anchor {
                    acc.add_edge(
                        anchor,
                        &key,
                        "TAGGED_WITH",
                        relation_weight("TAGGED_WITH"),
                        sentence,
                    );
                }
                occurrences.push(SpanOccurrence {
                    start: full.start(),
                    end: full.end(),
                    key,
                    entity_type: EntityType::Tag,
                });
            }
        }
    }

    // 4. File paths
    if !at_cap(occurrences.len(), acc.entities.len())
        && has_ascii_alpha
        && sentence.contains('/')
        && sentence.contains('.')
    {
        for m in p.file_path.find_iter(sentence) {
            if at_cap(occurrences.len(), acc.entities.len()) {
                break;
            }
            if spans_overlap(&occupied, m.start(), m.end())
                || !has_ascii_word_boundaries(sentence, m.start(), m.end())
            {
                continue;
            }
            let raw = m.as_str();
            occupied.push((m.start(), m.end()));
            if let Some(key) = acc.add_entity(raw, EntityType::File, None, String::new()) {
                occurrences.push(SpanOccurrence {
                    start: m.start(),
                    end: m.end(),
                    key,
                    entity_type: EntityType::File,
                });
            }
        }
    }

    // 5. Code symbols (fn/struct/enum/trait/class/def plus syntax-qualified type/mod/interface/function)
    if !at_cap(occurrences.len(), acc.entities.len()) && has_ascii_alpha {
        for cap in p
            .code_symbol_core
            .captures_iter(sentence)
            .chain(p.code_symbol_strict.captures_iter(sentence))
        {
            if at_cap(occurrences.len(), acc.entities.len()) {
                break;
            }
            let Some(sym_match) = cap.get(1) else {
                continue;
            };
            if spans_overlap(&occupied, sym_match.start(), sym_match.end()) {
                continue;
            }
            let sym_name = sym_match.as_str();
            if EN_STOPWORDS.contains(&sym_name.to_ascii_lowercase().as_str()) {
                continue;
            }
            occupied.push((sym_match.start(), sym_match.end()));
            if let Some(key) = acc.add_entity(sym_name, EntityType::Symbol, None, String::new()) {
                if let Some(file_key) = ctx.file_anchor {
                    acc.add_edge(
                        &key,
                        file_key,
                        "DEFINED_IN",
                        relation_weight("DEFINED_IN"),
                        sentence,
                    );
                } else if let Some(anchor) = ctx.doc_anchor {
                    acc.add_edge(&key, anchor, "PART_OF", relation_weight("PART_OF"), sentence);
                }
                occurrences.push(SpanOccurrence {
                    start: sym_match.start(),
                    end: sym_match.end(),
                    key,
                    entity_type: EntityType::Symbol,
                });
            }
        }
    }

    // 6. AI models: org/model-name
    if !at_cap(occurrences.len(), acc.entities.len()) && has_ascii_alpha && sentence.contains('/') {
        for m in p.org_model.find_iter(sentence) {
            if at_cap(occurrences.len(), acc.entities.len()) {
                break;
            }
            if spans_overlap(&occupied, m.start(), m.end())
                || !has_ascii_word_boundaries(sentence, m.start(), m.end())
            {
                continue;
            }
            let candidate = m.as_str();
            if !is_likely_org_model(candidate, &p.model_size_tag) {
                continue;
            }
            occupied.push((m.start(), m.end()));
            if let Some(key) = acc.add_entity(candidate, EntityType::Model, None, String::new()) {
                occurrences.push(SpanOccurrence {
                    start: m.start(),
                    end: m.end(),
                    key,
                    entity_type: EntityType::Model,
                });
            }
        }
    }

    // 7. Named AI model families
    if !at_cap(occurrences.len(), acc.entities.len()) && has_ascii_alpha {
        for m in p.named_model.find_iter(sentence) {
            if at_cap(occurrences.len(), acc.entities.len()) {
                break;
            }
            let trimmed = m.as_str().trim_end_matches('.');
            let end = m.start() + trimmed.len();
            if trimmed.is_empty()
                || spans_overlap(&occupied, m.start(), end)
                || !has_ascii_word_boundaries(sentence, m.start(), end)
            {
                continue;
            }
            occupied.push((m.start(), end));
            if let Some(key) = acc.add_entity(trimmed, EntityType::Model, None, String::new()) {
                occurrences.push(SpanOccurrence {
                    start: m.start(),
                    end,
                    key,
                    entity_type: EntityType::Model,
                });
            }
        }
    }

    // 8. Well-known Tools & Frameworks
    if !at_cap(occurrences.len(), acc.entities.len()) && has_ascii_alpha {
        for m in p.tool.find_iter(sentence) {
            if at_cap(occurrences.len(), acc.entities.len()) {
                break;
            }
            if spans_overlap(&occupied, m.start(), m.end())
                || !has_ascii_word_boundaries(sentence, m.start(), m.end())
            {
                continue;
            }
            let lower = m.as_str().to_ascii_lowercase();
            let display = p.tool_canonical.get(&lower).copied().unwrap_or(m.as_str());
            occupied.push((m.start(), m.end()));
            if let Some(key) = acc.add_entity(display, EntityType::Tool, None, String::new()) {
                occurrences.push(SpanOccurrence {
                    start: m.start(),
                    end: m.end(),
                    key,
                    entity_type: EntityType::Tool,
                });
            }
        }
    }

    // 8b. Milestones, versions & releases (v0.2.0, Phase 14, Sprint 12, Q4 2026, Milestone 3)
    if !at_cap(occurrences.len(), acc.entities.len()) && has_ascii_alpha && has_ascii_digit {
        for m in milestone_regex().find_iter(sentence) {
            if at_cap(occurrences.len(), acc.entities.len()) {
                break;
            }
            if spans_overlap(&occupied, m.start(), m.end())
                || !has_ascii_word_boundaries(sentence, m.start(), m.end())
                || is_followed_by_dot_digit(sentence, m.end())
            {
                continue;
            }
            occupied.push((m.start(), m.end()));
            let raw = m.as_str().trim();
            let candidate_key = canonicalize_entity_key(raw);
            if candidate_key.len() < 2 {
                continue;
            }
            if !chunk_milestones.contains(&candidate_key) {
                if chunk_milestones.len() >= MAX_MILESTONES_PER_CHUNK {
                    continue;
                }
                chunk_milestones.insert(candidate_key);
            }
            if let Some(key) = acc.add_entity(
                raw,
                EntityType::Concept,
                None,
                format!("Milestone/release `{raw}`"),
            ) {
                if let Some(anchor) = ctx.doc_anchor {
                    acc.add_edge(
                        anchor,
                        &key,
                        "TARGET_MILESTONE",
                        MILESTONE_EDGE_WEIGHT,
                        sentence,
                    );
                }
                if !sentence_milestones.contains(&key) {
                    sentence_milestones.push(key.clone());
                }
                occurrences.push(SpanOccurrence {
                    start: m.start(),
                    end: m.end(),
                    key,
                    entity_type: EntityType::Concept,
                });
            }
        }
    }

    // 9. Quoted Thai/EN key phrases (skip code files to avoid arbitrary string literals)
    if !at_cap(occurrences.len(), acc.entities.len())
        && ctx.doc_kind != BrainDocKind::CodeFile
        && sentence.contains(['"', '\'', '“', '「', '『'])
    {
        for cap in p.quoted_phrase.captures_iter(sentence) {
            if at_cap(occurrences.len(), acc.entities.len()) {
                break;
            }
            let inner = cap
                .get(1)
                .or_else(|| cap.get(2))
                .or_else(|| cap.get(3))
                .or_else(|| cap.get(4))
                .or_else(|| cap.get(5));
            let Some(m) = inner else {
                continue;
            };
            if spans_overlap(&occupied, m.start(), m.end()) {
                continue;
            }
            let phrase = m.as_str().trim();
            if phrase.split_whitespace().count() > 6 || phrase.contains("://") {
                continue;
            }
            if let Some(key) = acc.add_entity(phrase, EntityType::Concept, None, String::new()) {
                occupied.push((m.start(), m.end()));
                occurrences.push(SpanOccurrence {
                    start: m.start(),
                    end: m.end(),
                    key,
                    entity_type: EntityType::Concept,
                });
            }
        }
    }

    // 10. Capitalized multi-word phrases (2-4 Title Case words)
    if !at_cap(occurrences.len(), acc.entities.len())
        && ctx.doc_kind != BrainDocKind::CodeFile
        && sentence.bytes().any(|b| b.is_ascii_uppercase())
    {
        for cap in p.capitalized_phrase.captures_iter(sentence) {
            if at_cap(occurrences.len(), acc.entities.len()) {
                break;
            }
            let Some(m) = cap.get(1) else {
                continue;
            };
            if spans_overlap(&occupied, m.start(), m.end()) {
                continue;
            }
            let phrase = m.as_str();
            let first_word = phrase.split_whitespace().next().unwrap_or_default();
            if CAP_PHRASE_STOP_STARTERS.contains(&first_word.to_ascii_lowercase().as_str()) {
                continue;
            }
            occupied.push((m.start(), m.end()));
            if let Some(key) = acc.add_entity(phrase, EntityType::Concept, None, String::new()) {
                occurrences.push(SpanOccurrence {
                    start: m.start(),
                    end: m.end(),
                    key,
                    entity_type: EntityType::Concept,
                });
            }
        }
    }

    occurrences.sort_by_key(|o| o.start);
    (occurrences, sentence_milestones)
}

struct DecisionBugOutcome {
    decision_key: Option<String>,
    bug_key: Option<String>,
    is_fix: bool,
}

fn extract_decisions_and_bugs(
    line: &str,
    sentence_entities: &[SpanOccurrence],
    ctx: &ChunkContext<'_>,
    acc: &mut Accumulator,
    chunk_claim_count: &mut usize,
    chunk_entity_limit: usize,
) -> DecisionBugOutcome {
    if acc.entities.len() >= chunk_entity_limit {
        return DecisionBugOutcome {
            decision_key: None,
            bug_key: None,
            is_fix: false,
        };
    }

    let p = patterns();
    let has_ascii_alpha = line.bytes().any(|b| b.is_ascii_alphabetic());
    let has_colon = line.contains(':');
    let mut extracted_decision_key: Option<String> = None;
    let mut extracted_bug_key: Option<String> = None;
    let mut extracted_is_fix = false;

    // Decisions: Decision:, Decided to, ตัดสินใจ, เลือกใช้
    let decision_match = (has_ascii_alpha && has_colon)
        .then(|| p.decision_label.captures(line))
        .flatten()
        .and_then(|c| c.get(1).map(|m| (c.get(0).map_or(0, |g| g.start()), m.as_str())))
        .or_else(|| {
            has_ascii_alpha
                .then(|| p.decision_en.captures(line))
                .flatten()
                .and_then(|c| c.get(1).map(|m| (c.get(0).map_or(0, |g| g.start()), m.as_str())))
        })
        .or_else(|| {
            line.contains("ตัดสินใจ")
                .then(|| p.decision_th_decide.captures(line))
                .flatten()
                .and_then(|c| c.get(1).map(|m| (c.get(0).map_or(0, |g| g.start()), m.as_str())))
        })
        .or_else(|| {
            line.contains("เลือกใช้")
                .then(|| p.decision_th_choose.captures(line))
                .flatten()
                .and_then(|c| c.get(1).map(|m| (c.get(0).map_or(0, |g| g.start()), m.as_str())))
        });

    if let Some((cue_start, raw_body)) = decision_match {
        let body = raw_body.trim();
        if !body.is_empty() {
            let label = format!("Decision: {}", truncate_utf8(body, 72));
            let subject = sentence_entities
                .iter()
                .rev()
                .find(|o| o.end <= cue_start && !matches!(o.entity_type, EntityType::Tag | EntityType::Url))
                .map(|o| o.key.as_str())
                .or(ctx.doc_anchor);

            if let Some(dec_key) = acc.add_entity(
                &label,
                EntityType::Decision,
                None,
                truncate_utf8(line, MAX_EVIDENCE_CHARS),
            ) {
                if let Some(subj) = subject {
                    acc.add_edge(subj, &dec_key, "DECIDED", relation_weight("DECIDED"), line);
                    acc.add_claim(subj, "DECIDED", line, ctx, chunk_claim_count);
                } else {
                    acc.add_claim(&dec_key, "DECIDED", line, ctx, chunk_claim_count);
                }

                // Link the decision to entities mentioned inside the decision body.
                for occ in sentence_entities.iter().filter(|o| o.start >= cue_start).take(3) {
                    acc.add_edge(
                        &dec_key,
                        &occ.key,
                        "DECIDED",
                        relation_weight("DECIDED"),
                        line,
                    );
                }
                extracted_decision_key = Some(dec_key);
            }
        }
    }

    // Bugs / Errors / Fixes
    let bug_match: Option<(bool, usize, &str)> = if acc.entities.len() >= chunk_entity_limit {
        None
    } else {
        ((has_ascii_alpha && has_colon) || line.contains("แก้"))
            .then(|| p.fix_label.captures(line))
            .flatten()
            .and_then(|c| {
                c.get(1)
                    .map(|m| (true, c.get(0).map_or(0, |g| g.start()), m.as_str()))
            })
            .or_else(|| {
                has_colon
                    .then(|| p.bug_label.captures(line))
                    .flatten()
                    .and_then(|c| {
                        let start = c.get(0).map_or(0, |g| g.start());
                        let lower = line.to_lowercase();
                        let is_fix = contains_thai_fix_cue(line)
                            || contains_ascii_word(&lower, "fix")
                            || contains_ascii_word(&lower, "fixed")
                            || contains_ascii_word(&lower, "fixes");
                        c.get(1).map(|m| (is_fix, start, m.as_str()))
                    })
            })
            .or_else(|| {
                has_ascii_alpha
                    .then(|| p.panic_kw.find(line))
                    .flatten()
                    .map(|m| {
                        let lower = line.to_lowercase();
                        let is_fix = contains_thai_fix_cue(line)
                            || contains_ascii_word(&lower, "fix")
                            || contains_ascii_word(&lower, "fixed")
                            || contains_ascii_word(&lower, "fixes");
                        (is_fix, m.start(), line)
                    })
            })
    };

    if let Some((is_fix, cue_start, raw_body)) = bug_match {
        let body = raw_body.trim();
        if !body.is_empty() {
            let label = format!("Bug: {}", truncate_utf8(body, 72));
            let subject = sentence_entities
                .iter()
                .rev()
                .find(|o| o.end <= cue_start && !matches!(o.entity_type, EntityType::Tag | EntityType::Url))
                .map(|o| o.key.as_str())
                .or(ctx.file_anchor)
                .or(ctx.doc_anchor);

            if let Some(bug_key) = acc.add_entity(
                &label,
                EntityType::Bug,
                None,
                truncate_utf8(line, MAX_EVIDENCE_CHARS),
            ) {
                if is_fix {
                    if let Some(subj) = subject {
                        acc.add_edge(subj, &bug_key, "FIXES", relation_weight("FIXES"), line);
                        acc.add_claim(subj, "FIXES", line, ctx, chunk_claim_count);
                    } else {
                        acc.add_claim(&bug_key, "FIXES", line, ctx, chunk_claim_count);
                    }
                    // Also link any symbol or file mentioned after the fix cue to the bug.
                    for occ in sentence_entities
                        .iter()
                        .filter(|o| {
                            o.start >= cue_start
                                && matches!(o.entity_type, EntityType::File | EntityType::Symbol)
                        })
                        .take(2)
                    {
                        acc.add_edge(&occ.key, &bug_key, "FIXES", relation_weight("FIXES"), line);
                    }
                } else if let Some(subj) = subject {
                    acc.add_edge(subj, &bug_key, "REPORTS_BUG", 0.85, line);
                }
                extracted_bug_key = Some(bug_key);
                extracted_is_fix = is_fix;
            }
        }
    }

    DecisionBugOutcome {
        decision_key: extracted_decision_key,
        bug_key: extracted_bug_key,
        is_fix: extracted_is_fix,
    }
}

fn extract_sentence_relations(
    sentence: &str,
    occurrences: &[SpanOccurrence],
    ctx: &ChunkContext<'_>,
    acc: &mut Accumulator,
    chunk_claim_count: &mut usize,
) {
    if occurrences.is_empty() {
        return;
    }

    // Check leading cue before the first entity (e.g. "ใช้ vLLM สำหรับรันโมเดล", "Prefers Rust").
    let first = &occurrences[0];
    if let (Some(anchor), Some(rel)) = (
        ctx.doc_anchor.filter(|&a| a != first.key),
        (first.start > 0)
            .then(|| detect_verbal_relation(&sentence[..first.start]))
            .flatten(),
    ) {
        acc.add_edge(anchor, &first.key, rel, relation_weight(rel), sentence);
        if is_claim_relation(rel) {
            acc.add_claim(anchor, rel, sentence, ctx, chunk_claim_count);
        }
    }

    // Check pairwise verbal cues between nearby entities in order.
    for (i, lhs) in occurrences.iter().enumerate() {
        let max_j = (i + 3).min(occurrences.len());
        for rhs in &occurrences[(i + 1)..max_j] {
            if lhs.key == rhs.key || lhs.end > rhs.start {
                continue;
            }
            let between = &sentence[lhs.end..rhs.start];
            if let Some(rel) = detect_verbal_relation(between) {
                acc.add_edge(&lhs.key, &rhs.key, rel, relation_weight(rel), sentence);
                if is_claim_relation(rel) {
                    acc.add_claim(&lhs.key, rel, sentence, ctx, chunk_claim_count);
                }
            }
        }
    }
}

fn trim_temporal_delimiters(s: &str) -> &str {
    s.trim_matches([
        ' ', '\t', '"', '\'', '“', '”', '‘', '’', '「', '」', '『', '』', '`', '[', ']',
    ])
}

fn is_clean_temporal_gap(gap: &str, en_allowlist: &[&str], allow_numeric: bool) -> bool {
    let mut rest = trim_temporal_delimiters(gap);
    if rest.is_empty() {
        return true;
    }
    if rest.chars().count() > 28 {
        return false;
    }
    if rest.contains([',', ';', '!', '?', ':', '(', ')', '/', '|']) {
        return false;
    }

    if rest.chars().any(is_thai_char) {
        for _ in 0..3 {
            let mut matched = false;
            for &kw in TEMPORAL_MODIFIERS_TH {
                if let Some(after) = rest.strip_prefix(kw) {
                    rest = trim_temporal_delimiters(after);
                    matched = true;
                    break;
                }
            }
            if !matched || rest.is_empty() {
                break;
            }
        }
        if rest.is_empty() {
            return true;
        }
        if rest.chars().any(is_thai_char) {
            return false;
        }
    }

    let mut words = 0usize;
    for word in rest.split_whitespace() {
        words += 1;
        if words > 3 {
            return false;
        }
        let clean = trim_temporal_delimiters(word);
        if clean.is_empty() {
            continue;
        }
        if allow_numeric && clean.chars().all(|c| c.is_ascii_digit() || c == '.') {
            continue;
        }
        let lower = clean.to_ascii_lowercase();
        if !en_allowlist.contains(&lower.as_str()) {
            return false;
        }
    }
    true
}

fn is_temporal_entity_candidate(occ: &SpanOccurrence) -> bool {
    !matches!(occ.entity_type, EntityType::Tag | EntityType::Url)
}

fn resolve_temporal_leading_entity<'a>(
    sentence: &str,
    occurrences: &'a [SpanOccurrence],
    span_start: usize,
    span_end: usize,
    require_clean_tail: bool,
) -> Option<&'a SpanOccurrence> {
    let occ = occurrences.iter().find(|o| {
        is_temporal_entity_candidate(o) && o.start >= span_start && o.end <= span_end
    })?;
    if !is_clean_temporal_gap(
        &sentence[span_start..occ.start],
        TEMPORAL_PREFIX_MODIFIERS_EN,
        false,
    ) {
        return None;
    }
    if require_clean_tail
        && !is_clean_temporal_gap(
            &sentence[occ.end..span_end],
            TEMPORAL_SUFFIX_MODIFIERS_EN,
            true,
        )
    {
        return None;
    }
    Some(occ)
}

fn resolve_temporal_preceding_entity<'a>(
    sentence: &str,
    occurrences: &'a [SpanOccurrence],
    cue_start: usize,
) -> Option<&'a SpanOccurrence> {
    let occ = occurrences
        .iter()
        .rev()
        .find(|o| is_temporal_entity_candidate(o) && o.end <= cue_start)?;
    if !is_clean_temporal_gap(
        &sentence[occ.end..cue_start],
        TEMPORAL_SUFFIX_MODIFIERS_EN,
        true,
    ) {
        return None;
    }
    Some(occ)
}

fn resolve_temporal_subject<'a>(
    occurrences: &'a [SpanOccurrence],
    cue_start: usize,
    ctx: &ChunkContext<'a>,
    exclude_keys: &[&str],
) -> Option<&'a str> {
    occurrences
        .iter()
        .rev()
        .find(|o| {
            is_temporal_entity_candidate(o)
                && o.end <= cue_start
                && !exclude_keys.contains(&o.key.as_str())
        })
        .map(|o| o.key.as_str())
        .or_else(|| {
            ctx.doc_anchor
                .filter(|anchor| !exclude_keys.contains(anchor))
        })
}

fn extract_temporal_relations(
    sentence: &str,
    occurrences: &[SpanOccurrence],
    ctx: &ChunkContext<'_>,
    acc: &mut Accumulator,
    chunk_claim_count: &mut usize,
) {
    if occurrences.is_empty() {
        return;
    }

    let p = patterns();
    let has_ascii_alpha = sentence.bytes().any(|b| b.is_ascii_alphabetic());
    let lower = has_ascii_alpha.then(|| sentence.to_ascii_lowercase());
    let lower_str = lower.as_deref().unwrap_or("");

    let emit_migration = |acc: &mut Accumulator,
                          chunk_claim_count: &mut usize,
                          cue_start: usize,
                          x_span: (usize, usize),
                          y_span: (usize, usize)| {
        let Some(x_occ) =
            resolve_temporal_leading_entity(sentence, occurrences, x_span.0, x_span.1, true)
        else {
            return;
        };
        let Some(y_occ) =
            resolve_temporal_leading_entity(sentence, occurrences, y_span.0, y_span.1, false)
        else {
            return;
        };
        if x_occ.key == y_occ.key {
            return;
        }
        let excluded = [x_occ.key.as_str(), y_occ.key.as_str()];
        if let Some(subj) = resolve_temporal_subject(occurrences, cue_start, ctx, &excluded) {
            acc.add_edge(
                subj,
                &y_occ.key,
                "MIGRATED_TO",
                relation_weight("MIGRATED_TO"),
                sentence,
            );
            acc.add_claim(subj, "MIGRATED_TO", sentence, ctx, chunk_claim_count);
        }
        acc.add_edge(
            &x_occ.key,
            &y_occ.key,
            "REPLACED_BY",
            relation_weight("REPLACED_BY"),
            sentence,
        );
        acc.add_claim(&x_occ.key, "REPLACED_BY", sentence, ctx, chunk_claim_count);
    };

    let emit_replace_pair =
        |acc: &mut Accumulator, chunk_claim_count: &mut usize, x_key: &str, y_key: &str| {
            if x_key == y_key {
                return;
            }
            acc.add_edge(
                x_key,
                y_key,
                "REPLACED_BY",
                relation_weight("REPLACED_BY"),
                sentence,
            );
            acc.add_edge(
                y_key,
                x_key,
                "SUPERSEDES",
                relation_weight("SUPERSEDES"),
                sentence,
            );
            acc.add_claim(x_key, "REPLACED_BY", sentence, ctx, chunk_claim_count);
            acc.add_claim(y_key, "SUPERSEDES", sentence, ctx, chunk_claim_count);
        };

    // 1. MIGRATED_TO (English): migrated/switched/moved from X to Y
    if has_ascii_alpha
        && lower_str.contains("from")
        && (lower_str.contains("migrat")
            || lower_str.contains("switch")
            || lower_str.contains("mov"))
    {
        for cap in p.temporal_migrate_en.captures_iter(sentence) {
            let (Some(full), Some(x_m), Some(y_m)) = (cap.get(0), cap.get(1), cap.get(2)) else {
                continue;
            };
            emit_migration(
                acc,
                chunk_claim_count,
                full.start(),
                (x_m.start(), x_m.end()),
                (y_m.start(), y_m.end()),
            );
        }
    }

    // 2. MIGRATED_TO (Thai): เปลี่ยนจาก X เป็น Y, ย้ายจาก X ไป Y
    if sentence.contains("เปลี่ยนจาก") || sentence.contains("ย้ายจาก") {
        for cap in p.temporal_migrate_th.captures_iter(sentence) {
            let Some(full) = cap.get(0) else {
                continue;
            };
            let pair = cap
                .get(1)
                .zip(cap.get(2))
                .or_else(|| cap.get(3).zip(cap.get(4)));
            let Some((x_m, y_m)) = pair else {
                continue;
            };
            emit_migration(
                acc,
                chunk_claim_count,
                full.start(),
                (x_m.start(), x_m.end()),
                (y_m.start(), y_m.end()),
            );
        }
    }

    // 3. REPLACED_BY / SUPERSEDES (English)
    if has_ascii_alpha && (lower_str.contains("replac") || lower_str.contains("supersed")) {
        let mut handled_replace_spans: Vec<(usize, usize)> = Vec::new();

        // 3a. replaced X with Y
        if lower_str.contains("replac") && lower_str.contains("with") {
            for cap in p.temporal_replace_with_en.captures_iter(sentence) {
                let (Some(full), Some(x_m), Some(y_m)) = (cap.get(0), cap.get(1), cap.get(2))
                else {
                    continue;
                };
                // Claim the `replaced X` prefix so active `Y replaced X` never misreads `replaced X with ...`.
                handled_replace_spans.push((full.start(), x_m.end()));
                let Some(x_occ) = resolve_temporal_leading_entity(
                    sentence,
                    occurrences,
                    x_m.start(),
                    x_m.end(),
                    true,
                ) else {
                    continue;
                };
                let Some(y_occ) = resolve_temporal_leading_entity(
                    sentence,
                    occurrences,
                    y_m.start(),
                    y_m.end(),
                    false,
                ) else {
                    continue;
                };
                handled_replace_spans.push((full.start(), y_occ.end));
                emit_replace_pair(acc, chunk_claim_count, &x_occ.key, &y_occ.key);
            }
        }

        // 3b. X was/is replaced/superseded by Y
        if lower_str.contains("by") {
            for cap in p.temporal_passive_replace_en.captures_iter(sentence) {
                let (Some(full), Some(y_m)) = (cap.get(0), cap.get(1)) else {
                    continue;
                };
                if spans_overlap(&handled_replace_spans, full.start(), y_m.start()) {
                    continue;
                }
                handled_replace_spans.push((full.start(), y_m.start()));
                let Some(x_occ) =
                    resolve_temporal_preceding_entity(sentence, occurrences, full.start())
                else {
                    continue;
                };
                let Some(y_occ) = resolve_temporal_leading_entity(
                    sentence,
                    occurrences,
                    y_m.start(),
                    y_m.end(),
                    false,
                ) else {
                    continue;
                };
                handled_replace_spans.push((full.start(), y_occ.end));
                emit_replace_pair(acc, chunk_claim_count, &x_occ.key, &y_occ.key);
            }
        }

        // 3c. Y replaces/supersedes X
        for cap in p.temporal_supersede_en.captures_iter(sentence) {
            let (Some(full), Some(x_m)) = (cap.get(0), cap.get(1)) else {
                continue;
            };
            if spans_overlap(&handled_replace_spans, full.start(), x_m.start()) {
                continue;
            }
            let Some(y_occ) =
                resolve_temporal_preceding_entity(sentence, occurrences, full.start())
            else {
                continue;
            };
            let Some(x_occ) = resolve_temporal_leading_entity(
                sentence,
                occurrences,
                x_m.start(),
                x_m.end(),
                false,
            ) else {
                continue;
            };
            emit_replace_pair(acc, chunk_claim_count, &x_occ.key, &y_occ.key);
        }
    }

    // 4. REPLACED_BY / SUPERSEDES (Thai): แทนที่ X ด้วย Y, ใช้ Y แทน X
    let mut handled_th_replace_spans: Vec<(usize, usize)> = Vec::new();
    if sentence.contains("แทนที่") && sentence.contains("ด้วย") {
        for cap in p.temporal_replace_th.captures_iter(sentence) {
            let (Some(full), Some(x_m), Some(y_m)) = (cap.get(0), cap.get(1), cap.get(2)) else {
                continue;
            };
            handled_th_replace_spans.push((full.start(), x_m.end()));
            let Some(x_occ) = resolve_temporal_leading_entity(
                sentence,
                occurrences,
                x_m.start(),
                x_m.end(),
                true,
            ) else {
                continue;
            };
            let Some(y_occ) = resolve_temporal_leading_entity(
                sentence,
                occurrences,
                y_m.start(),
                y_m.end(),
                false,
            ) else {
                continue;
            };
            handled_th_replace_spans.push((full.start(), y_occ.end));
            emit_replace_pair(acc, chunk_claim_count, &x_occ.key, &y_occ.key);
        }
    }
    if sentence.contains("ใช้") && sentence.contains("แทน") {
        for cap in p.temporal_use_instead_th.captures_iter(sentence) {
            let (Some(full), Some(y_m), Some(x_m)) = (cap.get(0), cap.get(1), cap.get(2)) else {
                continue;
            };
            if spans_overlap(&handled_th_replace_spans, full.start(), x_m.start()) {
                continue;
            }
            let before_cue = &sentence[..full.start()];
            if before_cue.ends_with("เลิก") || before_cue.ends_with("ไม่") {
                continue;
            }
            let Some(y_occ) = resolve_temporal_leading_entity(
                sentence,
                occurrences,
                y_m.start(),
                y_m.end(),
                true,
            ) else {
                continue;
            };
            let Some(x_occ) = resolve_temporal_leading_entity(
                sentence,
                occurrences,
                x_m.start(),
                x_m.end(),
                false,
            ) else {
                continue;
            };
            emit_replace_pair(acc, chunk_claim_count, &x_occ.key, &y_occ.key);
        }
    }

    // 5. DEPRECATED (English): deprecated X, no longer uses X, removed X, X is/was deprecated
    if has_ascii_alpha
        && (lower_str.contains("deprecat")
            || lower_str.contains("no longer")
            || lower_str.contains("remov"))
    {
        let mut handled_dep_spans: Vec<(usize, usize)> = Vec::new();
        for cap in p.temporal_deprecated_en.captures_iter(sentence) {
            let (Some(full), Some(x_m)) = (cap.get(0), cap.get(1)) else {
                continue;
            };
            let Some(x_occ) = resolve_temporal_leading_entity(
                sentence,
                occurrences,
                x_m.start(),
                x_m.end(),
                false,
            ) else {
                continue;
            };
            let Some(subj) =
                resolve_temporal_subject(occurrences, full.start(), ctx, &[x_occ.key.as_str()])
            else {
                continue;
            };
            handled_dep_spans.push((full.start(), x_occ.end));
            acc.add_edge(
                subj,
                &x_occ.key,
                "DEPRECATED",
                relation_weight("DEPRECATED"),
                sentence,
            );
            acc.add_claim(subj, "DEPRECATED", sentence, ctx, chunk_claim_count);
        }

        for m in p.temporal_passive_deprecated_en.find_iter(sentence) {
            if spans_overlap(&handled_dep_spans, m.start(), m.end()) {
                continue;
            }
            let Some(x_occ) = resolve_temporal_preceding_entity(sentence, occurrences, m.start())
            else {
                continue;
            };
            let Some(subj) = ctx.doc_anchor.filter(|&a| a != x_occ.key) else {
                continue;
            };
            acc.add_edge(
                subj,
                &x_occ.key,
                "DEPRECATED",
                relation_weight("DEPRECATED"),
                sentence,
            );
            acc.add_claim(subj, "DEPRECATED", sentence, ctx, chunk_claim_count);
        }
    }

    // 6. DEPRECATED (Thai): เลิกใช้ X, ยกเลิก X
    if sentence.contains("เลิกใช้") || sentence.contains("ยกเลิก") {
        for cap in p.temporal_deprecated_th.captures_iter(sentence) {
            let (Some(full), Some(x_m)) = (cap.get(0), cap.get(1)) else {
                continue;
            };
            let Some(x_occ) = resolve_temporal_leading_entity(
                sentence,
                occurrences,
                x_m.start(),
                x_m.end(),
                false,
            ) else {
                continue;
            };
            let Some(subj) =
                resolve_temporal_subject(occurrences, full.start(), ctx, &[x_occ.key.as_str()])
            else {
                continue;
            };
            acc.add_edge(
                subj,
                &x_occ.key,
                "DEPRECATED",
                relation_weight("DEPRECATED"),
                sentence,
            );
            acc.add_claim(subj, "DEPRECATED", sentence, ctx, chunk_claim_count);
        }
    }
}

fn normalize_stacktrace_path(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed.strip_prefix("./").unwrap_or(trimmed)
}

fn is_internal_rust_frame(path_or_symbol: &str) -> bool {
    path_or_symbol.starts_with("/rustc/")
        || path_or_symbol.starts_with("std::")
        || path_or_symbol.starts_with("core::")
        || path_or_symbol.starts_with("alloc::")
        || path_or_symbol.starts_with("panic_unwind::")
        || path_or_symbol == "rust_begin_unwind"
}

fn is_rustc_symbol_hash(seg: &str) -> bool {
    seg.strip_prefix('h')
        .is_some_and(|hex| hex.len() == 16 && hex.chars().all(|c| c.is_ascii_hexdigit()))
}

fn extract_rust_bt_symbol_name(raw_sym: &str) -> Option<&str> {
    if is_internal_rust_frame(raw_sym) {
        return None;
    }
    raw_sym
        .rsplit("::")
        .map(|seg| seg.split('<').next().unwrap_or(seg).trim())
        .find(|seg| {
            seg.len() >= 2
                && !seg.starts_with('{')
                && !is_rustc_symbol_hash(seg)
                && seg.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        })
}

fn extract_stacktrace_edges(
    text: &str,
    bug_key: Option<&str>,
    ctx: &ChunkContext<'_>,
    acc: &mut Accumulator,
) {
    let Some(error_source) = bug_key.or(ctx.doc_anchor) else {
        return;
    };

    let p = patterns();
    let mut frames_emitted = 0usize;
    let mut has_rust_panic = text.contains("stack backtrace:");
    let mut seen_targets: HashSet<String> = HashSet::new();

    let mut emit_error_in =
        |acc: &mut Accumulator, name: &str, ent_type: EntityType, line: &str| {
            if let Some(target_key) = acc
                .add_entity(name, ent_type, None, String::new())
                .filter(|k| k != error_source && seen_targets.insert(k.clone()))
            {
                acc.add_edge(
                    error_source,
                    &target_key,
                    "ERROR_IN",
                    STACKTRACE_ERROR_IN_WEIGHT,
                    line,
                );
            }
        };

    // 1. Rust panic frames (`panicked at <file>:<line>`) and Python traceback frames
    //    (`File "<file>", line <n>, in <func>`).
    for line in text.lines() {
        if frames_emitted >= MAX_STACKTRACE_FRAMES_PER_CHUNK {
            break;
        }
        if let Some(cap) = (line.len() >= 17 && line.contains(':'))
            .then(|| p.rust_panic_frame.captures(line))
            .flatten()
        {
            has_rust_panic = true;
            if let Some(file_m) = cap.get(1) {
                let file = normalize_stacktrace_path(file_m.as_str());
                if !file.is_empty() && !is_internal_rust_frame(file) {
                    emit_error_in(acc, file, EntityType::File, line);
                    frames_emitted += 1;
                }
            }
        }
        if let Some(cap) = (line.contains("File") && line.contains("line") && line.contains('"'))
            .then(|| p.python_traceback_frame.captures(line))
            .flatten()
        {
            let mut matched = false;
            if let Some(file_m) = cap.get(1) {
                let file = normalize_stacktrace_path(file_m.as_str());
                if !file.is_empty() && !(file.starts_with('<') && file.ends_with('>')) {
                    emit_error_in(acc, file, EntityType::File, line);
                    matched = true;
                }
            }
            if let Some(func_m) = cap.get(3) {
                let func = func_m.as_str().trim();
                if func.len() >= 2 && !(func.starts_with('<') && func.ends_with('>')) {
                    emit_error_in(acc, func, EntityType::Symbol, line);
                    matched = true;
                }
            }
            if matched {
                frames_emitted += 1;
            }
        }
    }

    // 2. Rust backtrace frames (`0: crate::mod::func` + `at ./src/mod.rs:42:9`).
    if has_rust_panic && frames_emitted < MAX_STACKTRACE_FRAMES_PER_CHUNK {
        let mut pending_symbol: Option<&str> = None;
        for line in text.lines() {
            if frames_emitted >= MAX_STACKTRACE_FRAMES_PER_CHUNK {
                break;
            }
            if let Some(sym_cap) = line
                .contains(':')
                .then(|| p.rust_bt_symbol.captures(line))
                .flatten()
            {
                pending_symbol = sym_cap
                    .get(1)
                    .and_then(|m| extract_rust_bt_symbol_name(m.as_str()));
            }
            if let Some(file_m) = (line.contains("at") && line.contains(':'))
                .then(|| p.rust_bt_at.captures(line))
                .flatten()
                .and_then(|c| c.get(1))
            {
                let file = normalize_stacktrace_path(file_m.as_str());
                if !file.is_empty() && !is_internal_rust_frame(file) {
                    emit_error_in(acc, file, EntityType::File, line);
                    if let Some(sym) = pending_symbol.take() {
                        emit_error_in(acc, sym, EntityType::Symbol, line);
                    }
                    frames_emitted += 1;
                } else {
                    pending_symbol = None;
                }
            }
        }
    }
}

fn process_chunk_text(text: &str, ctx: &ChunkContext<'_>, acc: &mut Accumulator) {
    let text = bound_extraction_text(text, MAX_EXTRACTION_CHARS_PER_CHUNK);
    let chunk_entity_limit = acc.entities.len().saturating_add(MAX_ENTITIES_PER_CHUNK);
    let mut chunk_claim_count = 0usize;
    let mut chunk_bug_key: Option<String> = None;
    let mut chunk_entity_keys: Vec<String> = Vec::new();
    let mut seen_in_chunk: HashSet<String> = HashSet::new();
    let mut chunk_milestones: HashSet<String> = HashSet::new();
    let mut prominent_entities: Vec<(String, EntityType)> = Vec::new();
    let mut seen_prominent: HashSet<String> = HashSet::new();
    let mut sentences_processed = 0usize;

    for sentence in split_sentences(text) {
        if sentences_processed >= MAX_SENTENCES_PER_CHUNK || acc.entities.len() >= chunk_entity_limit
        {
            break;
        }
        if !sentence
            .chars()
            .any(|c| c.is_alphanumeric() || is_thai_char(c))
        {
            continue;
        }
        sentences_processed += 1;

        let (occurrences, sentence_milestones) = extract_sentence_entities(
            sentence,
            ctx,
            acc,
            &mut chunk_milestones,
            chunk_entity_limit,
        );
        let outcome = extract_decisions_and_bugs(
            sentence,
            &occurrences,
            ctx,
            acc,
            &mut chunk_claim_count,
            chunk_entity_limit,
        );
        extract_sentence_relations(sentence, &occurrences, ctx, acc, &mut chunk_claim_count);
        extract_temporal_relations(sentence, &occurrences, ctx, acc, &mut chunk_claim_count);

        if !sentence_milestones.is_empty()
            && (outcome.decision_key.is_some()
                || outcome.is_fix
                || matches!(detect_verbal_relation(sentence), Some("DECIDED" | "FIXES")))
        {
            let action_entity = outcome
                .decision_key
                .as_deref()
                .or_else(|| outcome.bug_key.as_deref().filter(|_| outcome.is_fix));
            let claim_subject = ctx.doc_anchor.or(action_entity);
            for milestone_key in &sentence_milestones {
                if let Some(action_key) = action_entity {
                    acc.add_edge(
                        action_key,
                        milestone_key,
                        "TARGET_MILESTONE",
                        MILESTONE_EDGE_WEIGHT,
                        sentence,
                    );
                }
                let subj = claim_subject.unwrap_or(milestone_key.as_str());
                acc.add_claim(
                    subj,
                    "TARGET_MILESTONE",
                    sentence,
                    ctx,
                    &mut chunk_claim_count,
                );
            }
        }

        if chunk_bug_key.is_none() {
            chunk_bug_key = outcome.bug_key;
        }

        if let Some(dec_key) = outcome
            .decision_key
            .filter(|k| seen_prominent.insert(k.clone()))
        {
            prominent_entities.push((dec_key, EntityType::Decision));
        }

        for occ in occurrences {
            if matches!(
                occ.entity_type,
                EntityType::Tool | EntityType::Model | EntityType::File
            ) && seen_prominent.insert(occ.key.clone())
            {
                prominent_entities.push((occ.key.clone(), occ.entity_type));
            }
            if matches!(occ.entity_type, EntityType::Tag | EntityType::Url) {
                continue;
            }
            if seen_in_chunk.insert(occ.key.clone()) {
                chunk_entity_keys.push(occ.key);
            }
        }
    }

    extract_stacktrace_edges(text, chunk_bug_key.as_deref(), ctx, acc);

    // Heading-to-entity structural edges: when a chunk lives under a section heading
    // distinct from the document title, link prominent entities to the document entity
    // so isolated tool/model/file/decision mentions still connect to their parent node.
    if let (Some(anchor), Some(section)) = (ctx.doc_anchor, ctx.section) {
        let evidence = format!("section: {section}");
        for (ent_key, ent_type) in prominent_entities
            .into_iter()
            .take(MAX_SECTION_EDGES_PER_CHUNK)
        {
            if ent_type == EntityType::File && ctx.file_anchor == Some(ent_key.as_str()) {
                continue;
            }
            let relation = match ent_type {
                EntityType::Tool | EntityType::Model => "USES",
                EntityType::File | EntityType::Decision => "MENTIONS",
                _ => continue,
            };
            acc.add_edge(
                anchor,
                &ent_key,
                relation,
                HEADING_ENTITY_EDGE_WEIGHT,
                &evidence,
            );
        }
    }

    // Fallback CO_OCCURS edges within a capped window so large chunks never explode O(N^2).
    let capped = &chunk_entity_keys[..chunk_entity_keys.len().min(MAX_COOCCUR_ENTITIES_PER_CHUNK)];
    let mut cooccur_added = 0usize;
    'outer: for (i, src_key) in capped.iter().enumerate() {
        let end_j = (i + 1 + COOCCUR_WINDOW).min(capped.len());
        for dst_key in &capped[(i + 1)..end_j] {
            if cooccur_added >= MAX_COOCCUR_EDGES_PER_CHUNK {
                break 'outer;
            }
            let before = acc.edges.len();
            acc.add_edge(
                src_key,
                dst_key,
                "CO_OCCURS",
                relation_weight("CO_OCCURS"),
                "",
            );
            if acc.edges.len() > before {
                cooccur_added += 1;
            }
        }
    }
}

fn extract_structured_metadata(
    doc: &BrainDocument,
    doc_anchor: Option<&str>,
    doc_title_key: Option<&str>,
    acc: &mut Accumulator,
) {
    let mut seen_related: HashSet<String> = HashSet::new();
    for raw in metadata_values(doc, &["related", "fm_related"]) {
        for item in split_metadata_items(raw) {
            let (target, alias) = parse_wikilink_ref(item);
            if target.is_empty() {
                continue;
            }
            let (display, ent_type) = classify_metadata_target(target);
            let Some(target_key) = acc.add_entity(display, ent_type, alias, String::new()) else {
                continue;
            };
            if !seen_related.insert(target_key.clone()) {
                continue;
            }
            if let Some(anchor) = doc_anchor {
                acc.add_edge(
                    anchor,
                    &target_key,
                    "LINKS_TO",
                    METADATA_RELATED_WEIGHT,
                    &format!("metadata.related: {target}"),
                );
            }
        }
    }

    let mut seen_deps: HashSet<String> = HashSet::new();
    for raw in metadata_values(
        doc,
        &["depends_on", "fm_depends_on", "depends-on", "fm_depends-on"],
    ) {
        for item in split_metadata_items(raw) {
            let (target, alias) = parse_wikilink_ref(item);
            if target.is_empty() {
                continue;
            }
            let (display, ent_type) = classify_metadata_target(target);
            let Some(dep_key) = acc.add_entity(display, ent_type, alias, String::new()) else {
                continue;
            };
            if !seen_deps.insert(dep_key.clone()) {
                continue;
            }
            if let Some(anchor) = doc_anchor {
                acc.add_edge(
                    anchor,
                    &dep_key,
                    "DEPENDS_ON",
                    METADATA_DEPENDS_ON_WEIGHT,
                    &format!("metadata.depends_on: {target}"),
                );
            }
        }
    }

    // v0.4 Typed Concept / Idea Lineage edges (`derived_from` -> `REFINES`, `concept_edges` -> typed relations).
    let mut seen_concept_edges: HashSet<(String, String)> = HashSet::new();
    for raw in metadata_values(doc, &["derived_from", "fm_derived_from"]) {
        for item in split_metadata_items(raw) {
            let target = item.trim();
            if target.is_empty() {
                continue;
            }
            let Some(target_key) = acc.add_entity(
                target,
                EntityType::Concept,
                None,
                format!("Ancestor concept `{target}`"),
            ) else {
                continue;
            };
            if !seen_concept_edges.insert(("REFINES".to_string(), target_key.clone())) {
                continue;
            }
            if let Some(anchor) = doc_anchor {
                acc.add_edge(
                    anchor,
                    &target_key,
                    "REFINES",
                    METADATA_DEPENDS_ON_WEIGHT,
                    &format!("metadata.derived_from: {target}"),
                );
            }
        }
    }

    for raw in metadata_values(doc, &["concept_edges", "fm_concept_edges"]) {
        for entry in split_metadata_items(raw) {
            let Some((raw_kind, raw_target)) = entry.split_once(':') else {
                continue;
            };
            let target = raw_target.trim();
            if target.is_empty() {
                continue;
            }
            let Some(edge_kind) = crate::brain::types::ConceptEdgeKind::parse_loose(raw_kind) else {
                continue;
            };
            let relation = edge_kind.relation_label();
            let Some(target_key) = acc.add_entity(
                target,
                EntityType::Concept,
                None,
                format!("Linked concept `{target}`"),
            ) else {
                continue;
            };
            if !seen_concept_edges.insert((relation.to_string(), target_key.clone())) {
                continue;
            }
            if let Some(anchor) = doc_anchor {
                acc.add_edge(
                    anchor,
                    &target_key,
                    relation,
                    METADATA_DEPENDS_ON_WEIGHT,
                    &format!("metadata.concept_edges: {relation} -> {target}"),
                );
            }
        }
    }

    let mut seen_projects: HashSet<String> = HashSet::new();
    for raw in metadata_values(doc, &["project", "fm_project"]) {
        for item in split_metadata_items(raw) {
            let (target, alias) = parse_wikilink_ref(item);
            if target.is_empty() {
                continue;
            }
            let Some(proj_key) = acc.add_entity(
                target,
                EntityType::Project,
                alias,
                format!("Project `{target}`"),
            ) else {
                continue;
            };
            if !seen_projects.insert(proj_key.clone()) {
                continue;
            }
            if let Some(anchor) = doc_anchor {
                acc.add_edge(
                    anchor,
                    &proj_key,
                    "PART_OF",
                    METADATA_PROJECT_WEIGHT,
                    &format!("metadata.project: {target}"),
                );
            }
        }
    }

    let mut seen_authors: HashSet<String> = HashSet::new();
    for raw in metadata_values(doc, &["author", "fm_author"]) {
        for item in split_metadata_items(raw) {
            let (raw_author, alias) = parse_wikilink_ref(item);
            let author = raw_author.trim_start_matches('@').trim();
            if author.is_empty() {
                continue;
            }
            let Some(person_key) = acc.add_entity(
                author,
                EntityType::Person,
                alias,
                format!("Author `{author}`"),
            ) else {
                continue;
            };
            if !seen_authors.insert(person_key.clone()) {
                continue;
            }
            if let Some(anchor) = doc_anchor {
                acc.add_edge(
                    anchor,
                    &person_key,
                    "AUTHORED_BY",
                    METADATA_AUTHOR_WEIGHT,
                    &format!("metadata.author: {author}"),
                );
            }
        }
    }

    if let Some(target_doc_key) = doc_title_key.or(doc_anchor) {
        for raw in metadata_values(doc, &["aliases", "fm_aliases", "alias", "fm_alias"]) {
            for item in split_metadata_items(raw) {
                let (alias_text, _) = parse_wikilink_ref(item);
                if !alias_text.is_empty() {
                    acc.add_entity_alias(target_doc_key, alias_text);
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum ManifestKind {
    CargoToml,
    PackageJson,
    RequirementsTxt,
    PyprojectToml,
}

fn detect_manifest_kind(source_path: &str) -> Option<(ManifestKind, &'static str)> {
    let file_name = source_path.trim().rsplit(['/', '\\']).next().unwrap_or("");
    if file_name.eq_ignore_ascii_case("Cargo.toml") {
        Some((ManifestKind::CargoToml, "Cargo.toml"))
    } else if file_name.eq_ignore_ascii_case("package.json") {
        Some((ManifestKind::PackageJson, "package.json"))
    } else if file_name.eq_ignore_ascii_case("requirements.txt") {
        Some((ManifestKind::RequirementsTxt, "requirements.txt"))
    } else if file_name.eq_ignore_ascii_case("pyproject.toml") {
        Some((ManifestKind::PyprojectToml, "pyproject.toml"))
    } else {
        None
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => return &line[..idx],
                _ => {}
            }
        }
    }
    line
}

fn split_toml_header_segments(header: &str) -> Vec<&str> {
    let mut segments = Vec::new();
    let mut start = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (idx, ch) in header.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '.' => {
                    let seg = header[start..idx].trim().trim_matches(['"', '\'']);
                    if !seg.is_empty() {
                        segments.push(seg);
                    }
                    start = idx + 1;
                }
                _ => {}
            }
        }
    }
    let tail = header[start..].trim().trim_matches(['"', '\'']);
    if !tail.is_empty() {
        segments.push(tail);
    }
    segments
}

fn split_toml_key_value(line: &str) -> Option<(&str, &str)> {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '=' => return Some((line[..idx].trim(), line[idx + 1..].trim())),
                _ => {}
            }
        }
    }
    None
}

fn update_toml_nesting(text: &str, brace_depth: &mut usize, bracket_depth: &mut usize) {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for ch in text.chars() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '{' => *brace_depth += 1,
                '}' => *brace_depth = brace_depth.saturating_sub(1),
                '[' => *bracket_depth += 1,
                ']' => *bracket_depth = bracket_depth.saturating_sub(1),
                _ => {}
            }
        }
    }
}

fn extract_quoted_strings(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = text.chars();
    while let Some(ch) = chars.next() {
        if ch == '"' || ch == '\'' {
            let quote = ch;
            let mut buf = String::new();
            let mut escaped = false;
            for c in chars.by_ref() {
                if quote == '"' && escaped {
                    buf.push(c);
                    escaped = false;
                } else if quote == '"' && c == '\\' {
                    escaped = true;
                } else if c == quote {
                    break;
                } else {
                    buf.push(c);
                }
            }
            if !buf.is_empty() {
                out.push(buf);
            }
        }
    }
    out
}

fn is_cargo_dep_section_key(s: &str) -> bool {
    matches!(s, "dependencies" | "dev-dependencies" | "build-dependencies")
}

fn parse_cargo_toml_deps(content: &str) -> Vec<String> {
    let mut deps = Vec::new();
    let mut in_dep_table = false;
    let mut brace_depth = 0usize;
    let mut bracket_depth = 0usize;

    for raw_line in content.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if let Some(inner) = (brace_depth == 0 && bracket_depth == 0)
            .then(|| line.strip_prefix('[').and_then(|s| s.strip_suffix(']')))
            .flatten()
        {
            if inner.starts_with('[') {
                in_dep_table = false;
                continue;
            }
            let segs = split_toml_header_segments(inner);
            in_dep_table = false;
            match segs.as_slice() {
                [sec] if is_cargo_dep_section_key(sec) => {
                    in_dep_table = true;
                }
                ["workspace", "dependencies"] => {
                    in_dep_table = true;
                }
                ["target", _, sec] if is_cargo_dep_section_key(sec) => {
                    in_dep_table = true;
                }
                [sec, dep] if is_cargo_dep_section_key(sec) => {
                    deps.push((*dep).to_string());
                }
                ["workspace", "dependencies", dep] => {
                    deps.push((*dep).to_string());
                }
                ["target", _, sec, dep] if is_cargo_dep_section_key(sec) => {
                    deps.push((*dep).to_string());
                }
                _ => {}
            }
            continue;
        }

        if !in_dep_table {
            continue;
        }

        if brace_depth > 0 || bracket_depth > 0 {
            update_toml_nesting(line, &mut brace_depth, &mut bracket_depth);
            continue;
        }

        if let Some((lhs, rhs)) = split_toml_key_value(line) {
            if let Some(dep) = split_toml_header_segments(lhs)
                .into_iter()
                .next()
                .filter(|d| !d.is_empty())
            {
                deps.push(dep.to_string());
            }
            update_toml_nesting(rhs, &mut brace_depth, &mut bracket_depth);
        }
    }

    deps
}

fn parse_package_json_deps(content: &str) -> Vec<String> {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(content) else {
        return Vec::new();
    };
    let mut deps = Vec::new();
    for section in [
        "dependencies",
        "devDependencies",
        "peerDependencies",
        "optionalDependencies",
    ] {
        if let Some(obj) = val.get(section).and_then(serde_json::Value::as_object) {
            for name in obj.keys() {
                let trimmed = name.trim();
                if !trimmed.is_empty() {
                    deps.push(trimmed.to_string());
                }
            }
        }
    }
    deps
}

fn parse_python_requirement_name(raw: &str) -> Option<String> {
    let no_comment = raw.split('#').next().unwrap_or("").trim();
    if no_comment.is_empty() || no_comment.starts_with('-') {
        return None;
    }
    let head = no_comment.split([';', '@']).next().unwrap_or("").trim();
    let name_end = head
        .find(['[', '=', '<', '>', '!', '~', ',', ' ', '\t'])
        .unwrap_or(head.len());
    let name = head[..name_end].trim();
    if name.len() < 2 {
        return None;
    }
    let mut chars = name.chars();
    let first_ok = chars.next().is_some_and(|c| c.is_ascii_alphanumeric());
    let rest_ok = chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    if first_ok && rest_ok {
        Some(name.to_string())
    } else {
        None
    }
}

fn parse_pyproject_toml_deps(content: &str) -> Vec<String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PyprojectSection {
        Other,
        Project,
        ArrayDeps,
        PoetryDeps,
    }

    let mut deps = Vec::new();
    let mut section = PyprojectSection::Other;
    let mut collecting_array = false;
    let mut brace_depth = 0usize;
    let mut bracket_depth = 0usize;

    for raw_line in content.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if let Some(inner) = (brace_depth == 0 && bracket_depth == 0)
            .then(|| line.strip_prefix('[').and_then(|s| s.strip_suffix(']')))
            .flatten()
        {
            collecting_array = false;
            if inner.starts_with('[') {
                section = PyprojectSection::Other;
                continue;
            }
            let segs = split_toml_header_segments(inner);
            section = match segs.as_slice() {
                ["project"] => PyprojectSection::Project,
                ["project", "optional-dependencies"] | ["dependency-groups"] => {
                    PyprojectSection::ArrayDeps
                }
                ["tool", "poetry", "dependencies"]
                | ["tool", "poetry", "dev-dependencies"]
                | ["tool", "poetry", "group", _, "dependencies"] => PyprojectSection::PoetryDeps,
                _ => PyprojectSection::Other,
            };
            continue;
        }

        if collecting_array {
            for item in extract_quoted_strings(line) {
                if let Some(name) = parse_python_requirement_name(&item) {
                    deps.push(name);
                }
            }
            update_toml_nesting(line, &mut brace_depth, &mut bracket_depth);
            if bracket_depth == 0 {
                collecting_array = false;
            }
            continue;
        }

        match section {
            PyprojectSection::Other => {}
            PyprojectSection::Project | PyprojectSection::ArrayDeps => {
                if brace_depth > 0 || bracket_depth > 0 {
                    update_toml_nesting(line, &mut brace_depth, &mut bracket_depth);
                    continue;
                }
                if let Some((lhs, rhs)) = split_toml_key_value(line) {
                    let is_target_key = section == PyprojectSection::ArrayDeps
                        || lhs.trim_matches(['"', '\'']) == "dependencies";
                    if is_target_key && rhs.starts_with('[') {
                        for item in extract_quoted_strings(rhs) {
                            if let Some(name) = parse_python_requirement_name(&item) {
                                deps.push(name);
                            }
                        }
                        update_toml_nesting(rhs, &mut brace_depth, &mut bracket_depth);
                        if bracket_depth > 0 {
                            collecting_array = true;
                        }
                    } else {
                        update_toml_nesting(rhs, &mut brace_depth, &mut bracket_depth);
                    }
                }
            }
            PyprojectSection::PoetryDeps => {
                if brace_depth > 0 || bracket_depth > 0 {
                    update_toml_nesting(line, &mut brace_depth, &mut bracket_depth);
                    continue;
                }
                if let Some((lhs, rhs)) = split_toml_key_value(line) {
                    if let Some(dep) = split_toml_header_segments(lhs)
                        .into_iter()
                        .next()
                        .filter(|d| !d.is_empty() && !d.eq_ignore_ascii_case("python"))
                    {
                        deps.push(dep.to_string());
                    }
                    update_toml_nesting(rhs, &mut brace_depth, &mut bracket_depth);
                }
            }
        }
    }

    deps
}

fn extract_manifest_dependencies(
    kind: ManifestKind,
    manifest_name: &str,
    content: &str,
    owner_key: &str,
    acc: &mut Accumulator,
) {
    let raw_deps = match kind {
        ManifestKind::CargoToml => parse_cargo_toml_deps(content),
        ManifestKind::PackageJson => parse_package_json_deps(content),
        ManifestKind::RequirementsTxt => content
            .lines()
            .filter_map(parse_python_requirement_name)
            .collect(),
        ManifestKind::PyprojectToml => parse_pyproject_toml_deps(content),
    };

    let p = patterns();
    let mut seen_deps: HashSet<String> = HashSet::new();
    let mut added = 0usize;

    for raw_dep in raw_deps {
        if added >= MAX_MANIFEST_DEPS {
            break;
        }
        let lower = raw_dep.to_ascii_lowercase();
        let display = p.tool_canonical.get(&lower).copied().unwrap_or(raw_dep.as_str());
        let candidate_key = canonicalize_entity_key(display);
        if candidate_key.len() < 2
            || candidate_key == owner_key
            || !seen_deps.insert(candidate_key)
        {
            continue;
        }
        if let Some(dep_key) = acc.add_entity(
            display,
            EntityType::Tool,
            None,
            format!("Dependency declared in {manifest_name}"),
        ) {
            acc.add_edge(
                owner_key,
                &dep_key,
                "DEPENDS_ON",
                MANIFEST_DEPENDS_ON_WEIGHT,
                &format!("manifest({manifest_name}): {display}"),
            );
            added += 1;
        }
    }
}

/// Extracts multilingual entities, typed directed edges, and claims from a
/// `BrainDocument` and its chunks.
pub fn extract_from_document_and_chunks(
    doc: &BrainDocument,
    chunks: &[&BrainChunk],
) -> ExtractionOutput {
    let mut acc = Accumulator::new();

    // 1. Project namespace entity
    let ns_trimmed = doc.namespace.trim();
    let project_key = if !ns_trimmed.is_empty() && !ns_trimmed.eq_ignore_ascii_case("default") {
        acc.add_entity(
            ns_trimmed,
            EntityType::Project,
            None,
            format!("Project namespace `{ns_trimmed}`"),
        )
    } else {
        None
    };

    // 2. Document title entity
    let title_trimmed = doc.title.trim();
    let title_type = if doc.kind == BrainDocKind::CodeFile && title_trimmed.contains('.') {
        EntityType::File
    } else {
        EntityType::Concept
    };
    let doc_title_key = if !title_trimmed.is_empty() {
        acc.add_entity(
            title_trimmed,
            title_type,
            None,
            format!("Document ({})", doc.kind.as_str()),
        )
    } else {
        None
    };

    // 3. Source file path entity
    let file_key = doc
        .source_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|path| acc.add_entity(path, EntityType::File, None, String::new()));

    let doc_anchor = doc_title_key
        .as_deref()
        .or(file_key.as_deref())
        .or(project_key.as_deref())
        .map(str::to_string);

    if let (Some(title_k), Some(proj_k)) = (doc_title_key.as_deref(), project_key.as_deref()) {
        acc.add_edge(
            title_k,
            proj_k,
            "PART_OF",
            relation_weight("PART_OF"),
            title_trimmed,
        );
    }
    if let (Some(title_k), Some(file_k)) = (doc_title_key.as_deref(), file_key.as_deref()) {
        acc.add_edge(
            title_k,
            file_k,
            "DEFINED_IN",
            relation_weight("DEFINED_IN"),
            title_trimmed,
        );
    }

    // 4. Document-level metadata: wikilinks, tags, symbols, and structured frontmatter keys
    for wl in &doc.wikilinks {
        let (target, alias) = parse_wikilink_ref(wl);
        if let Some(wl_key) = acc.add_entity(target, EntityType::Concept, alias, String::new()) {
            if let Some(anchor) = doc_anchor.as_deref() {
                acc.add_edge(
                    anchor,
                    &wl_key,
                    "LINKS_TO",
                    relation_weight("LINKS_TO"),
                    wl,
                );
            }
        }
    }

    extract_structured_metadata(doc, doc_anchor.as_deref(), doc_title_key.as_deref(), &mut acc);

    for tag in &doc.tags {
        let clean = tag.trim().trim_start_matches('#');
        if let Some(tag_key) = acc.add_entity(clean, EntityType::Tag, None, String::new()) {
            if let Some(anchor) = doc_anchor.as_deref() {
                acc.add_edge(
                    anchor,
                    &tag_key,
                    "TAGGED_WITH",
                    relation_weight("TAGGED_WITH"),
                    tag,
                );
            }
        }
    }

    for sym in &doc.symbols {
        let clean = sym.trim();
        if let Some(sym_key) = acc.add_entity(clean, EntityType::Symbol, None, String::new()) {
            if let Some(fk) = file_key.as_deref() {
                acc.add_edge(
                    &sym_key,
                    fk,
                    "DEFINED_IN",
                    relation_weight("DEFINED_IN"),
                    clean,
                );
            } else if let Some(anchor) = doc_anchor.as_deref() {
                acc.add_edge(&sym_key, anchor, "PART_OF", relation_weight("PART_OF"), clean);
            }
        }
    }

    // 4b. Dependency manifest extraction (Cargo.toml, package.json, requirements.txt, pyproject.toml)
    if let (Some((manifest_kind, manifest_name)), Some(owner_key)) = (
        doc.source_path.as_deref().and_then(detect_manifest_kind),
        project_key.as_deref().or(doc_anchor.as_deref()),
    ) {
        let owned_joined;
        let manifest_text = if !doc.content.trim().is_empty() {
            doc.content.as_str()
        } else {
            owned_joined = chunks
                .iter()
                .map(|c| c.text.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            owned_joined.as_str()
        };
        extract_manifest_dependencies(
            manifest_kind,
            manifest_name,
            manifest_text,
            owner_key,
            &mut acc,
        );
    }

    // 5. Extract from chunks (or fall back to doc.content if no chunks were provided)
    let fallback_ts = if !doc.updated_at.is_empty() {
        doc.updated_at.as_str()
    } else {
        doc.created_at.as_str()
    };

    if chunks.is_empty() {
        let ctx = ChunkContext {
            doc_anchor: doc_anchor.as_deref(),
            file_anchor: file_key.as_deref(),
            section: None,
            doc_kind: doc.kind,
            chunk_id: doc.id.as_str(),
            timestamp: fallback_ts,
        };
        process_chunk_text(&doc.content, &ctx, &mut acc);
    } else {
        for chunk in chunks {
            let chunk_file_key = chunk
                .source_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .and_then(|path| acc.add_entity(path, EntityType::File, None, String::new()));

            for tag in &chunk.tags {
                let clean = tag.trim().trim_start_matches('#');
                if let Some(tag_key) = acc.add_entity(clean, EntityType::Tag, None, String::new()) {
                    if let Some(anchor) = doc_anchor.as_deref() {
                        acc.add_edge(
                            anchor,
                            &tag_key,
                            "TAGGED_WITH",
                            relation_weight("TAGGED_WITH"),
                            tag,
                        );
                    }
                }
            }

            let ts = if !chunk.created_at.is_empty() {
                chunk.created_at.as_str()
            } else {
                fallback_ts
            };
            let chunk_section = {
                let normalized = chunk.section.trim().trim_start_matches('#').trim();
                if !normalized.is_empty() && !normalized.eq_ignore_ascii_case(title_trimmed) {
                    Some(normalized)
                } else {
                    None
                }
            };
            let ctx = ChunkContext {
                doc_anchor: doc_anchor.as_deref(),
                file_anchor: chunk_file_key.as_deref().or(file_key.as_deref()),
                section: chunk_section,
                doc_kind: chunk.kind,
                chunk_id: chunk.id.as_str(),
                timestamp: ts,
            };
            process_chunk_text(&chunk.text, &ctx, &mut acc);
        }
    }

    acc.into_output()
}

/// Extracts canonical entity keys from a user or agent query string for
/// GraphRAG seed-node lookup.
pub fn extract_query_entities(query: &str) -> Vec<String> {
    const MAX_QUERY_ENTITY_CAP: usize = 32;
    const MAX_QUERY_OCCUPIED_CAP: usize = 64;
    fn push_query_key(
        raw: &str,
        span: (usize, usize),
        keys: &mut Vec<String>,
        seen: &mut HashSet<String>,
        occupied: &mut Vec<(usize, usize)>,
    ) -> bool {
        if keys.len() >= MAX_QUERY_ENTITY_CAP || occupied.len() >= MAX_QUERY_OCCUPIED_CAP {
            return false;
        }
        let key = canonicalize_entity_key(raw);
        if key.len() >= 2 && seen.insert(key.clone()) {
            occupied.push(span);
            keys.push(key);
        }
        keys.len() < MAX_QUERY_ENTITY_CAP && occupied.len() < MAX_QUERY_OCCUPIED_CAP
    }

    let query = bound_extraction_text(query, MAX_EXTRACTION_CHARS_PER_CHUNK);
    let p = patterns();
    let mut keys: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut occupied: Vec<(usize, usize)> = Vec::new();

    // 1. URLs
    for m in p.url.find_iter(query) {
        let trimmed = trim_trailing_url_punct(m.as_str());
        if trimmed.len() > "https://".len()
            && !push_query_key(
                trimmed,
                (m.start(), m.start() + trimmed.len()),
                &mut keys,
                &mut seen,
                &mut occupied,
            )
        {
            break;
        }
    }

    // 2. [[wikilinks]]
    if keys.len() < MAX_QUERY_ENTITY_CAP && occupied.len() < MAX_QUERY_OCCUPIED_CAP {
        for cap in p.wikilink.captures_iter(query) {
            let full = cap.get(0).expect("group 0 exists");
            if spans_overlap(&occupied, full.start(), full.end()) {
                continue;
            }
            if let Some(target) = cap.get(1) {
                if !push_query_key(
                    target.as_str(),
                    (full.start(), full.end()),
                    &mut keys,
                    &mut seen,
                    &mut occupied,
                ) {
                    break;
                }
            }
        }
    }

    // 3. #tags
    if keys.len() < MAX_QUERY_ENTITY_CAP && occupied.len() < MAX_QUERY_OCCUPIED_CAP {
        for cap in p.hashtag.captures_iter(query) {
            let full = cap.get(0).expect("group 0 exists");
            if spans_overlap(&occupied, full.start(), full.end()) {
                continue;
            }
            if let Some(tag) = cap.get(1).filter(|m| !is_hex_color(m.as_str())) {
                if !push_query_key(
                    tag.as_str(),
                    (full.start(), full.end()),
                    &mut keys,
                    &mut seen,
                    &mut occupied,
                ) {
                    break;
                }
            }
        }
    }

    // 4. File paths
    if keys.len() < MAX_QUERY_ENTITY_CAP && occupied.len() < MAX_QUERY_OCCUPIED_CAP {
        for m in p.file_path.find_iter(query) {
            if !spans_overlap(&occupied, m.start(), m.end())
                && has_ascii_word_boundaries(query, m.start(), m.end())
                && !push_query_key(
                    m.as_str(),
                    (m.start(), m.end()),
                    &mut keys,
                    &mut seen,
                    &mut occupied,
                )
            {
                break;
            }
        }
    }

    // 5. Backticked symbols/identifiers
    if keys.len() < MAX_QUERY_ENTITY_CAP && occupied.len() < MAX_QUERY_OCCUPIED_CAP {
        for cap in p.backtick_ident.captures_iter(query) {
            let full = cap.get(0).expect("group 0 exists");
            if spans_overlap(&occupied, full.start(), full.end()) {
                continue;
            }
            if let Some(inner) = cap.get(1) {
                if !push_query_key(
                    inner.as_str(),
                    (full.start(), full.end()),
                    &mut keys,
                    &mut seen,
                    &mut occupied,
                ) {
                    break;
                }
            }
        }
    }

    // 6. AI models: org/model-name
    if keys.len() < MAX_QUERY_ENTITY_CAP && occupied.len() < MAX_QUERY_OCCUPIED_CAP {
        for m in p.org_model.find_iter(query) {
            if !spans_overlap(&occupied, m.start(), m.end())
                && has_ascii_word_boundaries(query, m.start(), m.end())
                && is_likely_org_model(m.as_str(), &p.model_size_tag)
                && !push_query_key(
                    m.as_str(),
                    (m.start(), m.end()),
                    &mut keys,
                    &mut seen,
                    &mut occupied,
                )
            {
                break;
            }
        }
    }

    // 7. Named AI models
    if keys.len() < MAX_QUERY_ENTITY_CAP && occupied.len() < MAX_QUERY_OCCUPIED_CAP {
        for m in p.named_model.find_iter(query) {
            let trimmed = m.as_str().trim_end_matches('.');
            let end = m.start() + trimmed.len();
            if !trimmed.is_empty()
                && !spans_overlap(&occupied, m.start(), end)
                && has_ascii_word_boundaries(query, m.start(), end)
                && !push_query_key(
                    trimmed,
                    (m.start(), end),
                    &mut keys,
                    &mut seen,
                    &mut occupied,
                )
            {
                break;
            }
        }
    }

    // 8. Well-known Tools & Frameworks
    if keys.len() < MAX_QUERY_ENTITY_CAP && occupied.len() < MAX_QUERY_OCCUPIED_CAP {
        for m in p.tool.find_iter(query) {
            if !spans_overlap(&occupied, m.start(), m.end())
                && has_ascii_word_boundaries(query, m.start(), m.end())
                && !push_query_key(
                    m.as_str(),
                    (m.start(), m.end()),
                    &mut keys,
                    &mut seen,
                    &mut occupied,
                )
            {
                break;
            }
        }
    }

    // 8b. Milestones, versions & releases
    if keys.len() < MAX_QUERY_ENTITY_CAP && occupied.len() < MAX_QUERY_OCCUPIED_CAP {
        for m in milestone_regex().find_iter(query) {
            if !spans_overlap(&occupied, m.start(), m.end())
                && has_ascii_word_boundaries(query, m.start(), m.end())
                && !is_followed_by_dot_digit(query, m.end())
                && !push_query_key(
                    m.as_str(),
                    (m.start(), m.end()),
                    &mut keys,
                    &mut seen,
                    &mut occupied,
                )
            {
                break;
            }
        }
    }

    // 9. Quoted Thai/EN key phrases
    if keys.len() < MAX_QUERY_ENTITY_CAP && occupied.len() < MAX_QUERY_OCCUPIED_CAP {
        for cap in p.quoted_phrase.captures_iter(query) {
            let inner = cap
                .get(1)
                .or_else(|| cap.get(2))
                .or_else(|| cap.get(3))
                .or_else(|| cap.get(4))
                .or_else(|| cap.get(5));
            let Some(m) = inner else {
                continue;
            };
            if spans_overlap(&occupied, m.start(), m.end()) {
                continue;
            }
            if !push_query_key(
                m.as_str(),
                (m.start(), m.end()),
                &mut keys,
                &mut seen,
                &mut occupied,
            ) {
                break;
            }
        }
    }

    // 10. Capitalized multi-word phrases
    if keys.len() < MAX_QUERY_ENTITY_CAP && occupied.len() < MAX_QUERY_OCCUPIED_CAP {
        for cap in p.capitalized_phrase.captures_iter(query) {
            let Some(m) = cap.get(1) else {
                continue;
            };
            if spans_overlap(&occupied, m.start(), m.end()) {
                continue;
            }
            let first = m.as_str().split_whitespace().next().unwrap_or_default();
            if CAP_PHRASE_STOP_STARTERS.contains(&first.to_ascii_lowercase().as_str()) {
                continue;
            }
            if !push_query_key(
                m.as_str(),
                (m.start(), m.end()),
                &mut keys,
                &mut seen,
                &mut occupied,
            ) {
                break;
            }
        }
    }

    // 11. Code identifiers (snake_case or CamelCase)
    if keys.len() < MAX_QUERY_ENTITY_CAP && occupied.len() < MAX_QUERY_OCCUPIED_CAP {
        for m in p.code_ident.find_iter(query) {
            if !spans_overlap(&occupied, m.start(), m.end())
                && !push_query_key(
                    m.as_str(),
                    (m.start(), m.end()),
                    &mut keys,
                    &mut seen,
                    &mut occupied,
                )
            {
                break;
            }
        }
    }

    // 12. Salient Thai/English non-stopword fallback tokens (capped to keep queries crisp)
    const MAX_QUERY_KEYS: usize = 12;
    for m in p.query_token.find_iter(query) {
        if keys.len() >= MAX_QUERY_KEYS {
            break;
        }
        if spans_overlap(&occupied, m.start(), m.end()) {
            continue;
        }
        let tok = m.as_str().trim_matches('.');
        let lower = tok.to_lowercase();
        if EN_STOPWORDS.contains(&lower.as_str()) || TH_STOPWORDS.contains(&lower.as_str()) {
            continue;
        }
        let key = canonicalize_entity_key(tok);
        if key.len() >= 2 && seen.insert(key.clone()) {
            keys.push(key);
        }
    }

    keys
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn sample_doc(title: &str, kind: BrainDocKind, content: &str) -> BrainDocument {
        BrainDocument {
            id: "doc_1".to_string(),
            title: title.to_string(),
            content: content.to_string(),
            kind,
            namespace: "panyaforge".to_string(),
            source: "test".to_string(),
            source_path: None,
            tags: Vec::new(),
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-12-26T10:00:00Z".to_string(),
            updated_at: "2026-12-26T10:00:00Z".to_string(),
            content_hash: "abc".to_string(),
            metadata: BTreeMap::new(),
        }
    }

    fn sample_chunk(doc: &BrainDocument, id: &str, text: &str) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc.id.clone(),
            doc_title: doc.title.clone(),
            kind: doc.kind,
            namespace: doc.namespace.clone(),
            source: doc.source.clone(),
            source_path: doc.source_path.clone(),
            section: String::new(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: text.len() / 4,
            char_start: 0,
            char_end: text.chars().count(),
            tags: Vec::new(),
            created_at: doc.created_at.clone(),
            content_hash: "chunkhash".to_string(),
        }
    }

    #[test]
    fn canonicalize_preserves_thai_nfc_and_collapses_separators() {
        assert_eq!(
            canonicalize_entity_key("  PanyaForge / Second Brain!  "),
            "panyaforge-second-brain"
        );
        assert_eq!(
            canonicalize_entity_key("scb10x/typhoon2.1-gemma3-4b"),
            "scb10x-typhoon2-1-gemma3-4b"
        );
        assert_eq!(
            canonicalize_entity_key("ระบบ GraphRAG ภาษาไทย!"),
            "ระบบ-graphrag-ภาษาไทย"
        );
        // Thai NFC vs NFD for "คำ" (SARA AM U+0E33 vs NIKHAHIT U+0E4D + SARA AA U+0E32)
        let nfc = "คำสั่งภาษาไทย";
        let nfd = "ค\u{0E4D}\u{0E32}สั่งภาษาไทย";
        assert_eq!(canonicalize_entity_key(nfc), canonicalize_entity_key(nfd));
        // Tone marks and combining vowels must survive canonicalization.
        assert_eq!(canonicalize_entity_key("ปัญญาฟอร์จ"), "ปัญญาฟอร์จ");
        assert_eq!(canonicalize_entity_key("...!!!"), "");
    }

    #[test]
    fn extracts_obsidian_wikilinks_tags_urls_and_models() {
        let text = "\
See [[Second Brain Architecture#Overview|Second Brain]] and [[GraphRAG Pipeline]].
Tags: #thai-ai #graphrag #ff00aa
We serve scb10x/typhoon2.1-gemma3-4b and Qwen/Qwen2.5-7B alongside Llama-3, Gemma-3, Claude, GPT-4, and Gemini.
Docs at https://docs.panyaforge.dev/graphrag/intro.html.";
        let doc = sample_doc("Obsidian Note", BrainDocKind::ObsidianNote, text);
        let chunk = sample_chunk(&doc, "chunk_obs_1", text);

        let out = extract_from_document_and_chunks(&doc, &[&chunk]);

        let find_entity = |key: &str| out.entities.iter().find(|e| e.canonical_key == key);

        let sb = find_entity("second-brain-architecture").expect("wikilink entity");
        assert_eq!(sb.entity_type, EntityType::Concept);
        assert_eq!(sb.alias.as_deref(), Some("Second Brain"));

        assert!(find_entity("graphrag-pipeline").is_some());
        assert_eq!(find_entity("thai-ai").unwrap().entity_type, EntityType::Tag);
        assert_eq!(find_entity("graphrag").unwrap().entity_type, EntityType::Tag);
        // Hex color #ff00aa must not become a tag.
        assert!(find_entity("ff00aa").is_none());

        for model_key in [
            "scb10x-typhoon2-1-gemma3-4b",
            "qwen-qwen2-5-7b",
            "llama-3",
            "gemma-3",
            "claude",
            "gpt-4",
            "gemini",
        ] {
            let ent = find_entity(model_key)
                .unwrap_or_else(|| panic!("expected model entity {model_key}"));
            assert_eq!(ent.entity_type, EntityType::Model, "model {model_key}");
        }

        assert!(out
            .entities
            .iter()
            .any(|e| e.entity_type == EntityType::Url && e.name == "https://docs.panyaforge.dev/graphrag/intro.html"));

        assert!(out.edges.iter().any(|e| {
            e.source_key == "obsidian-note"
                && e.target_key == "second-brain-architecture"
                && e.relation == "LINKS_TO"
        }));
        assert!(out.edges.iter().any(|e| {
            e.source_key == "obsidian-note"
                && e.target_key == "thai-ai"
                && e.relation == "TAGGED_WITH"
        }));
    }

    #[test]
    fn extracts_rust_code_symbols_files_and_defined_in_edges() {
        let code = "\
// Located in src/graphrag/extractor.rs and called by web/app.js
pub struct GraphExtractor {
    pub enabled: bool,
}

pub fn extract_entities(input: &str) -> Vec<String> {
    Vec::new()
}

def build_index():
    pass

class HybridRetriever:
    pass
";
        let mut doc = sample_doc("extractor.rs", BrainDocKind::CodeFile, code);
        doc.source_path = Some("src/graphrag/extractor.rs".to_string());
        doc.symbols = vec!["canonicalize_entity_key".to_string()];
        let chunk = sample_chunk(&doc, "chunk_code_1", code);

        let out = extract_from_document_and_chunks(&doc, &[&chunk]);

        let file_ent = out
            .entities
            .iter()
            .find(|e| e.canonical_key == "src-graphrag-extractor-rs")
            .expect("source file entity");
        assert_eq!(file_ent.entity_type, EntityType::File);

        let web_file = out
            .entities
            .iter()
            .find(|e| e.canonical_key == "web-app-js")
            .expect("web file entity");
        assert_eq!(web_file.entity_type, EntityType::File);

        for sym in [
            "graphextractor",
            "extract-entities",
            "build-index",
            "hybridretriever",
            "canonicalize-entity-key",
        ] {
            let ent = out
                .entities
                .iter()
                .find(|e| e.canonical_key == sym)
                .unwrap_or_else(|| panic!("expected symbol {sym}"));
            assert_eq!(ent.entity_type, EntityType::Symbol);
            assert!(
                out.edges.iter().any(|e| {
                    e.source_key == sym
                        && e.target_key == "src-graphrag-extractor-rs"
                        && e.relation == "DEFINED_IN"
                }),
                "expected DEFINED_IN edge for {sym}"
            );
        }
    }

    #[test]
    fn extracts_thai_and_english_relations_decisions_bugs_and_claims() {
        let text = "\
PanyaForge uses Rust and depends on Tokio and Axum.
ทีมตัดสินใจเลือกใช้ vLLM สำหรับรัน scb10x/typhoon2.1-gemma3-4b บน CUDA
Decision: Store local graph snapshots in SQLite instead of PostgreSQL.
เราชอบใช้ MLX บน Apple Silicon และระบบพัฒนา GraphRAG ด้วย Rust
Fix: panic when truncating long Thai string การตัดคำภาษาไทยที่ยาวมากๆเกินขีดจำกัดในไฟล์ src/graphrag/extractor.rs
แก้ไขบั๊ก: การแปลงคีย์ภาษาไทยหายไปเมื่อมีวรรณยุกต์
Quoted concept: \"หน่วยความจำระยะยาว\" and Knowledge Graph.";
        let doc = sample_doc("Architecture ADR", BrainDocKind::Markdown, text);
        let chunk = sample_chunk(&doc, "chunk_adr_1", text);

        let out = extract_from_document_and_chunks(&doc, &[&chunk]);

        // Tools
        for tool_key in ["rust", "tokio", "axum", "vllm", "cuda", "sqlite", "postgresql", "mlx", "graphrag"] {
            let ent = out
                .entities
                .iter()
                .find(|e| e.canonical_key == tool_key)
                .unwrap_or_else(|| panic!("expected tool {tool_key}"));
            assert_eq!(ent.entity_type, EntityType::Tool);
        }

        // Quoted Thai concept & capitalized multi-word concept
        assert!(out
            .entities
            .iter()
            .any(|e| e.canonical_key == "หน่วยความจำระยะยาว" && e.entity_type == EntityType::Concept));
        assert!(out
            .entities
            .iter()
            .any(|e| e.canonical_key == "knowledge-graph" && e.entity_type == EntityType::Concept));

        // Decisions & Bugs
        assert!(out.entities.iter().any(|e| e.entity_type == EntityType::Decision));
        assert!(out.entities.iter().any(|e| e.entity_type == EntityType::Bug));

        // Typed edges
        assert!(out.edges.iter().any(|e| e.source_key == "panyaforge" && e.target_key == "rust" && e.relation == "USES"));
        assert!(out.edges.iter().any(|e| e.relation == "DEPENDS_ON" && e.target_key == "tokio"));
        assert!(out.edges.iter().any(|e| e.relation == "DECIDED"));
        assert!(out.edges.iter().any(|e| e.relation == "FIXES"));
        assert!(out.edges.iter().any(|e| e.relation == "PREFERS" && e.target_key == "mlx"));

        // Claims emitted for decision, fix, preference, usage
        assert!(out.claims.iter().any(|c| c.predicate == "DECIDED"));
        assert!(out.claims.iter().any(|c| c.predicate == "FIXES"));
        assert!(out.claims.iter().any(|c| c.predicate == "USES"));
        assert!(out.claims.iter().any(|c| c.predicate == "PREFERS"));
    }

    #[test]
    fn giant_chunk_caps_co_occurs_fanout() {
        let mut lines = Vec::new();
        for i in 0..60 {
            lines.push(format!("[[Concept Node {i}]]"));
        }
        let text = lines.join(" ");
        let doc = sample_doc("Giant Chunk Doc", BrainDocKind::Markdown, &text);
        let chunk = sample_chunk(&doc, "chunk_giant", &text);

        let out = extract_from_document_and_chunks(&doc, &[&chunk]);
        let cooccur_count = out
            .edges
            .iter()
            .filter(|e| e.relation == "CO_OCCURS")
            .count();

        assert!(cooccur_count > 0);
        assert!(
            cooccur_count <= MAX_COOCCUR_EDGES_PER_CHUNK,
            "co_occurs fanout must be capped, got {cooccur_count}"
        );
    }

    #[test]
    fn extract_query_entities_handles_multilingual_queries() {
        let q1 = "How does PanyaForge use vLLM with scb10x/typhoon2.1-gemma3-4b?";
        let k1 = extract_query_entities(q1);
        assert!(k1.contains(&"panyaforge".to_string()));
        assert!(k1.contains(&"vllm".to_string()));
        assert!(k1.contains(&"scb10x-typhoon2-1-gemma3-4b".to_string()));
        assert!(!k1.contains(&"how".to_string()));
        assert!(!k1.contains(&"does".to_string()));

        let q2 = "ค้นหา [[Second Brain]] \"หน่วยความจำระยะยาว\" ใน src/graphrag/extractor.rs #thai-ai";
        let k2 = extract_query_entities(q2);
        assert!(k2.contains(&"second-brain".to_string()));
        assert!(k2.contains(&"หน่วยความจำระยะยาว".to_string()));
        assert!(k2.contains(&"src-graphrag-extractor-rs".to_string()));
        assert!(k2.contains(&"thai-ai".to_string()));

        // Thai text without spaces around English tool names
        let q3 = "ใช้vLLMกับGemma-3ยังไง";
        let k3 = extract_query_entities(q3);
        assert!(k3.contains(&"vllm".to_string()));
        assert!(k3.contains(&"gemma-3".to_string()));
    }

    #[test]
    fn utf8_truncation_never_panics_on_long_thai_strings() {
        let long_thai = "ตัดสินใจเลือกใช้ ".to_string() + &"ปัญญาฟอร์จสำหรับสร้างกราฟความรู้ภาษาไทย".repeat(12);
        let doc = sample_doc("Thai Long", BrainDocKind::Markdown, &long_thai);
        let out = extract_from_document_and_chunks(&doc, &[]);
        assert!(out.entities.iter().any(|e| e.entity_type == EntityType::Decision));
        assert!(out.claims.iter().any(|c| c.predicate == "DECIDED"));
        for claim in &out.claims {
            assert!(claim.object_text.chars().count() <= MAX_EVIDENCE_CHARS + 3);
        }
    }

    #[test]
    fn extracts_structured_frontmatter_metadata_edges_and_aliases() {
        let mut doc = sample_doc(
            "GraphRAG Pipeline",
            BrainDocKind::ObsidianNote,
            "Overview of retrieval pipeline.",
        );
        doc.namespace = "default".to_string();
        doc.metadata.insert(
            "related".to_string(),
            "[[Second Brain|SB]], Hybrid Search".to_string(),
        );
        doc.metadata
            .insert("depends_on".to_string(), "Tokio, Auth Service".to_string());
        doc.metadata
            .insert("project".to_string(), "PanyaForge".to_string());
        doc.metadata
            .insert("author".to_string(), "@Alice Chen, Bob".to_string());
        doc.metadata.insert(
            "aliases".to_string(),
            "GR Pipeline, ระบบค้นหากราฟ, GraphRAG Pipeline".to_string(),
        );

        let chunk = sample_chunk(&doc, "chunk_meta_1", &doc.content);
        let out = extract_from_document_and_chunks(&doc, &[&chunk]);

        // `related` -> LINKS_TO (weight 1.5)
        for target_key in ["second-brain", "hybrid-search"] {
            let edge = out
                .edges
                .iter()
                .find(|e| {
                    e.source_key == "graphrag-pipeline"
                        && e.target_key == target_key
                        && e.relation == "LINKS_TO"
                })
                .unwrap_or_else(|| panic!("expected LINKS_TO edge to {target_key}"));
            assert!((edge.weight - 1.5).abs() < f64::EPSILON);
        }

        // `depends_on` -> DEPENDS_ON (weight 2.0)
        for dep_key in ["tokio", "auth-service"] {
            let edge = out
                .edges
                .iter()
                .find(|e| {
                    e.source_key == "graphrag-pipeline"
                        && e.target_key == dep_key
                        && e.relation == "DEPENDS_ON"
                })
                .unwrap_or_else(|| panic!("expected DEPENDS_ON edge to {dep_key}"));
            assert!((edge.weight - 2.0).abs() < f64::EPSILON);
        }
        assert_eq!(
            out.entities
                .iter()
                .find(|e| e.canonical_key == "tokio")
                .unwrap()
                .entity_type,
            EntityType::Tool
        );

        // `project` -> Project entity + PART_OF (weight 2.0)
        let project_ent = out
            .entities
            .iter()
            .find(|e| e.canonical_key == "panyaforge")
            .expect("project entity");
        assert_eq!(project_ent.entity_type, EntityType::Project);
        let part_of = out
            .edges
            .iter()
            .find(|e| {
                e.source_key == "graphrag-pipeline"
                    && e.target_key == "panyaforge"
                    && e.relation == "PART_OF"
            })
            .expect("PART_OF edge");
        assert!((part_of.weight - 2.0).abs() < f64::EPSILON);

        // `author` -> Person entity + AUTHORED_BY (weight 1.5)
        for person_key in ["alice-chen", "bob"] {
            let person = out
                .entities
                .iter()
                .find(|e| e.canonical_key == person_key)
                .unwrap_or_else(|| panic!("expected Person entity {person_key}"));
            assert_eq!(person.entity_type, EntityType::Person);
            let authored = out
                .edges
                .iter()
                .find(|e| {
                    e.source_key == "graphrag-pipeline"
                        && e.target_key == person_key
                        && e.relation == "AUTHORED_BY"
                })
                .unwrap_or_else(|| panic!("expected AUTHORED_BY edge to {person_key}"));
            assert!((authored.weight - 1.5).abs() < f64::EPSILON);
        }

        // `aliases` -> attached as alias entries on document entity (excluding self-title)
        let doc_aliases: Vec<&str> = out
            .entities
            .iter()
            .filter(|e| e.canonical_key == "graphrag-pipeline")
            .filter_map(|e| e.alias.as_deref())
            .collect();
        assert_eq!(doc_aliases, vec!["GR Pipeline", "ระบบค้นหากราฟ"]);
    }

    #[test]
    fn extracts_fm_prefixed_frontmatter_metadata_keys() {
        let mut doc = sample_doc(
            "Inference Spec",
            BrainDocKind::ObsidianNote,
            "Frontmatter-driven spec.",
        );
        doc.metadata
            .insert("fm_related".to_string(), "Serving Guide".to_string());
        doc.metadata
            .insert("fm_depends_on".to_string(), "vLLM".to_string());
        doc.metadata
            .insert("fm_project".to_string(), "PanyaForge".to_string());
        doc.metadata
            .insert("fm_author".to_string(), "boom".to_string());
        doc.metadata
            .insert("fm_aliases".to_string(), "[InfSpec, สเปกอินเฟอเรนซ์]".to_string());

        let out = extract_from_document_and_chunks(&doc, &[]);

        assert!(out.edges.iter().any(|e| {
            e.source_key == "inference-spec"
                && e.target_key == "serving-guide"
                && e.relation == "LINKS_TO"
                && (e.weight - 1.5).abs() < f64::EPSILON
        }));
        assert!(out.edges.iter().any(|e| {
            e.source_key == "inference-spec"
                && e.target_key == "vllm"
                && e.relation == "DEPENDS_ON"
                && (e.weight - 2.0).abs() < f64::EPSILON
        }));
        assert!(out.edges.iter().any(|e| {
            e.source_key == "inference-spec"
                && e.target_key == "panyaforge"
                && e.relation == "PART_OF"
                && (e.weight - 2.0).abs() < f64::EPSILON
        }));
        assert!(out.edges.iter().any(|e| {
            e.source_key == "inference-spec"
                && e.target_key == "boom"
                && e.relation == "AUTHORED_BY"
                && (e.weight - 1.5).abs() < f64::EPSILON
        }));
        assert_eq!(
            out.entities
                .iter()
                .find(|e| e.canonical_key == "boom")
                .unwrap()
                .entity_type,
            EntityType::Person
        );
        let doc_aliases: Vec<&str> = out
            .entities
            .iter()
            .filter(|e| e.canonical_key == "inference-spec")
            .filter_map(|e| e.alias.as_deref())
            .collect();
        assert_eq!(doc_aliases, vec!["InfSpec", "สเปกอินเฟอเรนซ์"]);
    }

    #[test]
    fn links_heading_anchored_prominent_entities_to_document() {
        let stack_text = "\
- Rust
- vLLM
- scb10x/typhoon2.1-gemma3-4b
- src/graphrag/extractor.rs
- Decision: Persist local snapshots in SQLite";
        let same_title_text = "- Docker";
        let doc = sample_doc("Deployment Guide", BrainDocKind::Markdown, stack_text);

        let mut stack_chunk = sample_chunk(&doc, "chunk_stack", stack_text);
        stack_chunk.section = "Tech Stack".to_string();

        let mut title_chunk = sample_chunk(&doc, "chunk_title", same_title_text);
        title_chunk.section = "Deployment Guide".to_string();

        let out = extract_from_document_and_chunks(&doc, &[&stack_chunk, &title_chunk]);

        // Isolated bullet-list Tools & Models connect to document via USES
        for target_key in ["rust", "vllm", "scb10x-typhoon2-1-gemma3-4b"] {
            assert!(
                out.edges.iter().any(|e| {
                    e.source_key == "deployment-guide"
                        && e.target_key == target_key
                        && e.relation == "USES"
                        && e.evidence.contains("Tech Stack")
                }),
                "expected heading-anchored USES edge to {target_key}"
            );
        }

        // File & Decision connect to document via MENTIONS
        assert!(out.edges.iter().any(|e| {
            e.source_key == "deployment-guide"
                && e.target_key == "src-graphrag-extractor-rs"
                && e.relation == "MENTIONS"
                && e.evidence.contains("Tech Stack")
        }));
        let decision_key = out
            .entities
            .iter()
            .find(|e| e.entity_type == EntityType::Decision)
            .expect("decision entity")
            .canonical_key
            .clone();
        assert!(out.edges.iter().any(|e| {
            e.source_key == "deployment-guide"
                && e.target_key == decision_key
                && e.relation == "MENTIONS"
                && e.evidence.contains("Tech Stack")
        }));

        // Chunk whose section equals doc.title should NOT add heading-anchored edge
        assert!(!out.edges.iter().any(|e| {
            e.source_key == "deployment-guide"
                && e.target_key == "docker"
                && matches!(e.relation.as_str(), "USES" | "MENTIONS")
        }));
    }

    #[test]
    fn extracts_cargo_toml_and_pyproject_manifest_dependencies_with_cap() {
        let mut cargo = String::from(
            "\
[package]
name = \"panyaforge\"
version = \"0.2.0\"

[dependencies]
tokio = {
    version = \"1\",
    features = [\"full\"]
}
axum = \"0.7\"
serde_json = \"1\"

[dependencies.rayon]
version = \"1\"

[dev-dependencies]
tempfile = \"3\"
",
        );
        // Add extra deps to verify the 32-dependency manifest cap.
        use std::fmt::Write as _;
        for i in 0..40 {
            let _ = writeln!(cargo, "extra_dep_{i} = \"1.0\"");
        }

        let mut doc = sample_doc("Cargo.toml", BrainDocKind::CodeFile, &cargo);
        doc.source_path = Some("Cargo.toml".to_string());
        let chunk = sample_chunk(&doc, "chunk_cargo", &cargo);

        let out = extract_from_document_and_chunks(&doc, &[&chunk]);

        for dep_key in ["tokio", "axum", "serde-json", "rayon", "tempfile"] {
            let ent = out
                .entities
                .iter()
                .find(|e| e.canonical_key == dep_key)
                .unwrap_or_else(|| panic!("expected dependency entity {dep_key}"));
            assert_eq!(ent.entity_type, EntityType::Tool);
            let edge = out
                .edges
                .iter()
                .find(|e| {
                    e.source_key == "panyaforge"
                        && e.target_key == dep_key
                        && e.relation == "DEPENDS_ON"
                })
                .unwrap_or_else(|| panic!("expected DEPENDS_ON edge to {dep_key}"));
            assert!((edge.weight - MANIFEST_DEPENDS_ON_WEIGHT).abs() < f64::EPSILON);
        }

        // Package metadata & inline-table property keys must not become dependencies.
        for non_dep in ["name", "version", "features"] {
            assert!(!out.edges.iter().any(|e| {
                e.source_key == "panyaforge"
                    && e.target_key == non_dep
                    && e.relation == "DEPENDS_ON"
            }));
        }

        let dep_edges = out
            .edges
            .iter()
            .filter(|e| e.source_key == "panyaforge" && e.relation == "DEPENDS_ON")
            .count();
        assert_eq!(dep_edges, MAX_MANIFEST_DEPS);

        // pyproject.toml with default namespace falls back to document entity.
        let pyproject = "\
[project]
name = \"trainer\"
dependencies = [
    \"fastapi>=0.115.0\",
    \"pydantic~=2.9\",
]

[project.optional-dependencies]
dev = [\"pytest>=8.0\"]
";
        let mut py_doc = sample_doc("pyproject.toml", BrainDocKind::CodeFile, pyproject);
        py_doc.namespace = "default".to_string();
        py_doc.source_path = Some("ml/pyproject.toml".to_string());
        let py_out = extract_from_document_and_chunks(&py_doc, &[]);
        for dep_key in ["fastapi", "pydantic", "pytest"] {
            assert!(py_out.edges.iter().any(|e| {
                e.source_key == "pyproject-toml"
                    && e.target_key == dep_key
                    && e.relation == "DEPENDS_ON"
                    && (e.weight - MANIFEST_DEPENDS_ON_WEIGHT).abs() < f64::EPSILON
            }));
        }
    }

    #[test]
    fn extracts_package_json_and_requirements_txt_manifest_dependencies() {
        let pkg_json = r#"{
  "name": "web-ui",
  "scripts": { "build": "vite build" },
  "dependencies": {
    "react": "^19.0.0",
    "@tanstack/react-query": "^5.0.0"
  },
  "devDependencies": {
    "vitest": "^2.0.0"
  }
}"#;
        let mut pkg_doc = sample_doc("package.json", BrainDocKind::CodeFile, pkg_json);
        pkg_doc.source_path = Some("web/package.json".to_string());
        let pkg_out = extract_from_document_and_chunks(&pkg_doc, &[]);

        for dep_key in ["react", "tanstack-react-query", "vitest"] {
            let ent = pkg_out
                .entities
                .iter()
                .find(|e| e.canonical_key == dep_key)
                .unwrap_or_else(|| panic!("expected package.json tool {dep_key}"));
            assert_eq!(ent.entity_type, EntityType::Tool);
            assert!(pkg_out.edges.iter().any(|e| {
                e.source_key == "panyaforge"
                    && e.target_key == dep_key
                    && e.relation == "DEPENDS_ON"
                    && (e.weight - MANIFEST_DEPENDS_ON_WEIGHT).abs() < f64::EPSILON
            }));
        }
        assert!(!pkg_out
            .edges
            .iter()
            .any(|e| e.target_key == "build" && e.relation == "DEPENDS_ON"));

        let reqs = "\
# Core serving dependencies
--extra-index-url https://download.pytorch.org/whl/cu124
-r base.txt
fastapi>=0.115.0
uvicorn[standard]==0.32.0 # ASGI server
torch==2.5.1 ; python_version >= \"3.10\"
scikit-learn~=1.5
";
        let mut req_doc = sample_doc("requirements.txt", BrainDocKind::PlainText, reqs);
        req_doc.source_path = Some("python/requirements.txt".to_string());
        let req_out = extract_from_document_and_chunks(&req_doc, &[]);

        for dep_key in ["fastapi", "uvicorn", "torch", "scikit-learn"] {
            let ent = req_out
                .entities
                .iter()
                .find(|e| e.canonical_key == dep_key)
                .unwrap_or_else(|| panic!("expected requirements.txt tool {dep_key}"));
            assert_eq!(ent.entity_type, EntityType::Tool);
            assert!(req_out.edges.iter().any(|e| {
                e.source_key == "panyaforge"
                    && e.target_key == dep_key
                    && e.relation == "DEPENDS_ON"
                    && (e.weight - MANIFEST_DEPENDS_ON_WEIGHT).abs() < f64::EPSILON
            }));
        }
        assert!(!req_out
            .edges
            .iter()
            .any(|e| e.target_key == "base-txt" && e.relation == "DEPENDS_ON"));
    }

    #[test]
    fn extracts_rust_panic_and_python_traceback_error_in_edges() {
        // 1. Rust panic + backtrace frames linked from extracted Bug entity
        let rust_trace = "\
thread 'main' panicked at src/graphrag/extractor.rs:120:9:
index out of bounds: the len is 3 but the index is 5
stack backtrace:
   0: panyaforge::graphrag::extractor::extract_entities
             at ./src/graphrag/extractor.rs:120:9
   1: std::panicking::begin_panic_handler
             at /rustc/abc123/library/std/src/panicking.rs:645:5
";
        let rust_doc = sample_doc("Panic Report", BrainDocKind::Markdown, rust_trace);
        let rust_chunk = sample_chunk(&rust_doc, "chunk_rust_panic", rust_trace);
        let rust_out = extract_from_document_and_chunks(&rust_doc, &[&rust_chunk]);

        let rust_bug = rust_out
            .entities
            .iter()
            .find(|e| e.entity_type == EntityType::Bug)
            .expect("Rust panic Bug entity");
        assert_eq!(
            rust_out
                .entities
                .iter()
                .find(|e| e.canonical_key == "src-graphrag-extractor-rs")
                .expect("Rust panic File entity")
                .entity_type,
            EntityType::File
        );
        assert_eq!(
            rust_out
                .entities
                .iter()
                .find(|e| e.canonical_key == "extract-entities")
                .expect("Rust backtrace Symbol entity")
                .entity_type,
            EntityType::Symbol
        );
        for target_key in ["src-graphrag-extractor-rs", "extract-entities"] {
            let edge = rust_out
                .edges
                .iter()
                .find(|e| {
                    e.source_key == rust_bug.canonical_key
                        && e.target_key == target_key
                        && e.relation == "ERROR_IN"
                })
                .unwrap_or_else(|| panic!("expected ERROR_IN edge to {target_key}"));
            assert!((edge.weight - STACKTRACE_ERROR_IN_WEIGHT).abs() < f64::EPSILON);
        }
        assert!(!rust_out
            .edges
            .iter()
            .any(|e| e.target_key == "begin-panic-handler" && e.relation == "ERROR_IN"));

        // 2. Python traceback linked from extracted RuntimeError Bug entity
        let py_trace = "\
Traceback (most recent call last):
  File \"src/trainer/main.py\", line 10, in <module>
    run_epoch()
  File \"src/trainer/loop.py\", line 142, in run_epoch
    loss = compute_loss(batch)
  File \"src/trainer/losses.py\", line 58, in compute_loss
    return logits / denom
RuntimeError: CUDA out of memory
";
        let py_doc = sample_doc("Training Crash", BrainDocKind::Markdown, py_trace);
        let py_chunk = sample_chunk(&py_doc, "chunk_py_trace", py_trace);
        let py_out = extract_from_document_and_chunks(&py_doc, &[&py_chunk]);

        let py_bug = py_out
            .entities
            .iter()
            .find(|e| e.entity_type == EntityType::Bug)
            .expect("Python RuntimeError Bug entity");
        for (key, expected_type) in [
            ("src-trainer-main-py", EntityType::File),
            ("src-trainer-loop-py", EntityType::File),
            ("run-epoch", EntityType::Symbol),
            ("src-trainer-losses-py", EntityType::File),
            ("compute-loss", EntityType::Symbol),
        ] {
            let ent = py_out
                .entities
                .iter()
                .find(|e| e.canonical_key == key)
                .unwrap_or_else(|| panic!("expected Python traceback entity {key}"));
            assert_eq!(ent.entity_type, expected_type);
            let edge = py_out
                .edges
                .iter()
                .find(|e| {
                    e.source_key == py_bug.canonical_key
                        && e.target_key == key
                        && e.relation == "ERROR_IN"
                })
                .unwrap_or_else(|| panic!("expected ERROR_IN edge to {key}"));
            assert!((edge.weight - STACKTRACE_ERROR_IN_WEIGHT).abs() < f64::EPSILON);
        }
        assert!(!py_out
            .entities
            .iter()
            .any(|e| e.canonical_key == "module" && e.entity_type == EntityType::Symbol));

        // 3. Python traceback without an error line falls back to document entity
        let bare_trace = "\
Traceback (most recent call last):
  File \"scripts/eval.py\", line 33, in evaluate_model
    score = scorer(preds)
";
        let bare_doc = sample_doc("Eval Incident", BrainDocKind::Markdown, bare_trace);
        let bare_chunk = sample_chunk(&bare_doc, "chunk_bare_trace", bare_trace);
        let bare_out = extract_from_document_and_chunks(&bare_doc, &[&bare_chunk]);

        for target_key in ["scripts-eval-py", "evaluate-model"] {
            assert!(bare_out.edges.iter().any(|e| {
                e.source_key == "eval-incident"
                    && e.target_key == target_key
                    && e.relation == "ERROR_IN"
                    && (e.weight - STACKTRACE_ERROR_IN_WEIGHT).abs() < f64::EPSILON
            }));
        }
    }

    #[test]
    fn extracts_milestone_version_phase_quarter_entities_edges_and_decision_fix_claims() {
        let text = "\
Roadmap overview spans v0.2.0, Sprint 12, and Milestone 3.
Decision: Ship GraphRAG hybrid search in v1.4.0 during Phase 14 for Q4 2026.
Fix: Prevent UTF-8 truncation panic before v0.2.0 release.";
        let doc = sample_doc("Release Roadmap", BrainDocKind::Markdown, text);
        let chunk = sample_chunk(&doc, "chunk_milestone_1", text);

        let out = extract_from_document_and_chunks(&doc, &[&chunk]);

        for key in [
            "v0-2-0",
            "v1-4-0",
            "phase-14",
            "sprint-12",
            "q4-2026",
            "milestone-3",
        ] {
            let ent = out
                .entities
                .iter()
                .find(|e| e.canonical_key == key)
                .unwrap_or_else(|| panic!("expected milestone entity {key}"));
            assert_eq!(ent.entity_type, EntityType::Concept, "milestone {key}");
            let edge = out
                .edges
                .iter()
                .find(|e| {
                    e.source_key == "release-roadmap"
                        && e.target_key == key
                        && e.relation == "TARGET_MILESTONE"
                })
                .unwrap_or_else(|| panic!("expected TARGET_MILESTONE edge to {key}"));
            assert!(
                edge.weight >= MILESTONE_EDGE_WEIGHT - f64::EPSILON,
                "expected TARGET_MILESTONE weight >= 1.1 for {key}, got {}",
                edge.weight
            );
        }

        // Single-mention milestones preserve exact 1.1 weight
        for single_key in ["v1-4-0", "phase-14", "sprint-12", "q4-2026", "milestone-3"] {
            let edge = out
                .edges
                .iter()
                .find(|e| {
                    e.source_key == "release-roadmap"
                        && e.target_key == single_key
                        && e.relation == "TARGET_MILESTONE"
                })
                .unwrap();
            assert!((edge.weight - MILESTONE_EDGE_WEIGHT).abs() < f64::EPSILON);
        }

        // Decision & Fix sentences paired with milestones emit TARGET_MILESTONE claims;
        // plain overview sentence does not.
        let milestone_claims: Vec<&GraphClaim> = out
            .claims
            .iter()
            .filter(|c| c.predicate == "TARGET_MILESTONE")
            .collect();
        assert_eq!(milestone_claims.len(), 2);
        assert!(milestone_claims
            .iter()
            .any(|c| c.subject_id == "release-roadmap" && c.object_text.contains("v1.4.0")));
        assert!(milestone_claims
            .iter()
            .any(|c| c.subject_id == "release-roadmap" && c.object_text.contains("v0.2.0")));
        assert!(!milestone_claims
            .iter()
            .any(|c| c.object_text.contains("Roadmap overview")));

        // Document with empty title falls back to project anchor (`panyaforge`).
        let proj_text = "Targeting Phase 14 and Q4 2026 delivery.";
        let proj_doc = sample_doc("", BrainDocKind::PlainText, proj_text);
        let proj_out = extract_from_document_and_chunks(&proj_doc, &[]);
        for key in ["phase-14", "q4-2026"] {
            let edge = proj_out
                .edges
                .iter()
                .find(|e| {
                    e.source_key == "panyaforge"
                        && e.target_key == key
                        && e.relation == "TARGET_MILESTONE"
                })
                .unwrap_or_else(|| panic!("expected project anchor TARGET_MILESTONE to {key}"));
            assert!((edge.weight - MILESTONE_EDGE_WEIGHT).abs() < f64::EPSILON);
        }
        assert!(proj_out.claims.iter().all(|c| c.predicate != "TARGET_MILESTONE"));

        // Query extractor resolves milestone keys for GraphRAG seed lookup.
        let q_keys = extract_query_entities("What shipped in v1.4.0, Phase 14, Sprint 12, Q4 2026, and Milestone 3?");
        for key in ["v1-4-0", "phase-14", "sprint-12", "q4-2026", "milestone-3"] {
            assert!(q_keys.contains(&key.to_string()), "expected query key {key}");
        }
    }

    #[test]
    fn milestone_extraction_caps_per_chunk_and_ignores_timestamps() {
        let log_text = "\
2026-12-26T10:00:00Z INFO boot 0.2.0 release stream
2026-12-26 10:01:02.345 INFO tagged v1.0.0 v1.1.0 v1.2.0 v1.3.0
2026-12-26 10:02:03.456 INFO tagged v1.4.0 v1.5.0 v1.6.0 v1.7.0 v1.8.0 v1.9.0
2026-12-26 10:03:04.567 INFO Fix: hotfix patch applied to v1.0.0";
        let doc = sample_doc("Deploy Log", BrainDocKind::PlainText, log_text);
        let chunk = sample_chunk(&doc, "chunk_log_cap", log_text);

        let out = extract_from_document_and_chunks(&doc, &[&chunk]);

        let milestone_edges: Vec<&ExtractedEdge> = out
            .edges
            .iter()
            .filter(|e| e.source_key == "deploy-log" && e.relation == "TARGET_MILESTONE")
            .collect();
        assert_eq!(
            milestone_edges.len(),
            MAX_MILESTONES_PER_CHUNK,
            "milestone extraction must be capped at {MAX_MILESTONES_PER_CHUNK} per chunk"
        );

        for kept in ["v1-0-0", "v1-1-0", "v1-2-0", "v1-3-0", "v1-4-0", "v1-5-0"] {
            assert!(
                milestone_edges.iter().any(|e| e.target_key == kept),
                "expected first 6 milestones to include {kept}"
            );
        }
        for dropped in ["v1-6-0", "v1-7-0", "v1-8-0", "v1-9-0", "0-2-0"] {
            assert!(
                !out.entities.iter().any(|e| e.canonical_key == dropped),
                "expected capped/bare version {dropped} to be excluded"
            );
        }

        // Repeated mention of an already-admitted milestone in a Fix sentence still emits claim.
        assert!(out
            .claims
            .iter()
            .any(|c| c.predicate == "TARGET_MILESTONE" && c.object_text.contains("v1.0.0")));
    }

    #[test]
    fn adversarial_minified_single_line_blob_is_bounded_and_fast() {
        use std::fmt::Write as _;
        use std::time::{Duration, Instant};

        // Build a >200 KiB single-line minified JS-like bundle with symbols,
        // tools, and quoted strings, plus a sentinel well past MAX_EXTRACTION_CHARS_PER_CHUNK.
        let mut blob = String::with_capacity(220 * 1024);
        let mut i = 0usize;
        while blob.len() < 205 * 1024 {
            let _ = write!(
                blob,
                "function fn_{i}(x){{var s=\"Alpha{i} Beta{i}\";return x+\"React\"+y;}}"
            );
            i += 1;
        }
        blob.push_str("[[TailSentinelBeyondLimit]]");
        assert!(blob.len() > 200 * 1024);
        assert!(!blob.contains('\n'));

        let doc = sample_doc("bundle.min.js", BrainDocKind::CodeFile, &blob);
        let chunk = sample_chunk(&doc, "chunk_minified_200k", &blob);

        let _ = patterns();
        let _ = milestone_regex();
        let started = Instant::now();
        let out = extract_from_document_and_chunks(&doc, &[&chunk]);
        let elapsed = started.elapsed();

        assert!(
            elapsed < Duration::from_millis(200),
            "200 KiB minified blob extraction took {} ms (expected < 200 ms)",
            elapsed.as_millis()
        );
        assert!(
            out.entities.len() <= MAX_ENTITIES_PER_CHUNK + 8,
            "entities should be bounded, got {}",
            out.entities.len()
        );
        assert!(
            out.edges.len() <= MAX_ENTITIES_PER_CHUNK * 4,
            "edges should be bounded, got {}",
            out.edges.len()
        );
        assert!(!out
            .entities
            .iter()
            .any(|e| e.canonical_key == "tailsentinelbeyondlimit"));

        // Also verify the no-chunk doc.content fallback path applies the same bound.
        let started_fallback = Instant::now();
        let fallback_out = extract_from_document_and_chunks(&doc, &[]);
        let elapsed_fallback = started_fallback.elapsed();
        assert!(
            elapsed_fallback < Duration::from_millis(200),
            "200 KiB doc.content fallback extraction took {} ms (expected < 200 ms)",
            elapsed_fallback.as_millis()
        );
        assert!(fallback_out.entities.len() <= MAX_ENTITIES_PER_CHUNK + 8);
        assert!(!fallback_out
            .entities
            .iter()
            .any(|e| e.canonical_key == "tailsentinelbeyondlimit"));
    }

    #[test]
    fn adversarial_deeply_nested_brackets_is_bounded_and_fast() {
        use std::time::{Duration, Instant};

        // Pure deeply nested brackets beyond MAX_EXTRACTION_CHARS_PER_CHUNK and
        // nested brackets within the limit so the wikilink regex engine is exercised.
        let pure_nested = format!("{}{}", "[".repeat(20_000), "]".repeat(20_000));
        let inner_nested = format!("{}Deep Target{}", "[".repeat(12_000), "]".repeat(12_000));

        let doc = sample_doc("Nested Brackets", BrainDocKind::ObsidianNote, &pure_nested);
        let chunk_pure = sample_chunk(&doc, "chunk_nested_pure", &pure_nested);
        let chunk_inner = sample_chunk(&doc, "chunk_nested_inner", &inner_nested);

        let _ = patterns();
        let _ = milestone_regex();
        let started = Instant::now();
        let out = extract_from_document_and_chunks(&doc, &[&chunk_pure, &chunk_inner]);
        let elapsed = started.elapsed();

        assert!(
            elapsed < Duration::from_millis(200),
            "deeply nested brackets extraction took {} ms (expected < 200 ms)",
            elapsed.as_millis()
        );
        assert!(
            out.entities.len() <= 16,
            "deeply nested brackets should yield bounded entities, got {}",
            out.entities.len()
        );
        assert!(
            out.edges.len() <= 16,
            "deeply nested brackets should yield bounded edges, got {}",
            out.edges.len()
        );
        assert!(out
            .entities
            .iter()
            .any(|e| e.canonical_key == "deep-target"));
    }

    #[test]
    fn adversarial_repetitive_punctuation_and_thai_combining_marks_is_bounded_and_fast() {
        use std::time::{Duration, Instant};

        let unit = "...!!!???;;;---///### ก\u{0E34}\u{0E49}\u{0E48}\u{0E4A}\u{0E4B}\u{0E4D}\u{0E32} #ก\u{0E49}\u{0E49} ! ? ; . ";
        let blob = unit.repeat(1_500);
        assert!(blob.chars().count() > MAX_EXTRACTION_CHARS_PER_CHUNK);

        // Verify UTF-8 char-boundary truncation directly on multi-byte Thai combining marks.
        let bounded = bound_extraction_text(&blob, MAX_EXTRACTION_CHARS_PER_CHUNK);
        assert_eq!(bounded.chars().count(), MAX_EXTRACTION_CHARS_PER_CHUNK);

        let doc = sample_doc("Thai Punctuation Stress", BrainDocKind::PlainText, &blob);
        let chunk = sample_chunk(&doc, "chunk_thai_punct", &blob);

        let _ = patterns();
        let _ = milestone_regex();
        let started = Instant::now();
        let out = extract_from_document_and_chunks(&doc, &[&chunk]);
        let elapsed = started.elapsed();

        assert!(
            elapsed < Duration::from_millis(200),
            "repetitive punctuation + Thai combining marks took {} ms (expected < 200 ms)",
            elapsed.as_millis()
        );
        assert!(
            out.entities.len() <= MAX_ENTITIES_PER_CHUNK + 8,
            "entities should be bounded, got {}",
            out.entities.len()
        );
        assert!(
            out.edges.len() <= MAX_ENTITIES_PER_CHUNK * 4,
            "edges should be bounded, got {}",
            out.edges.len()
        );
    }

    #[test]
    fn test_extract_en_migration_and_replaced_by_relations() {
        let text = "\
PanyaForge migrated from PostgreSQL to SQLite for local storage.
PanyaForge switched from Ollama to vLLM for batched inference.
We moved from Next.js to React in the dashboard.
PanyaForge replaced llama.cpp with SGLang.
Axum replaces Tokio in the HTTP layer.
Gemma-3 supersedes Gemma-2 for Thai generation.";
        let doc = sample_doc("Stack Migration", BrainDocKind::Markdown, text);
        let chunk = sample_chunk(&doc, "chunk_en_temporal", text);

        let out = extract_from_document_and_chunks(&doc, &[&chunk]);

        let has_edge = |src: &str, rel: &str, dst: &str| {
            out.edges
                .iter()
                .any(|e| e.source_key == src && e.relation == rel && e.target_key == dst)
        };

        // MIGRATED_TO + REPLACED_BY
        assert!(has_edge("panyaforge", "MIGRATED_TO", "sqlite"));
        assert!(has_edge("postgresql", "REPLACED_BY", "sqlite"));
        assert!(has_edge("panyaforge", "MIGRATED_TO", "vllm"));
        assert!(has_edge("ollama", "REPLACED_BY", "vllm"));
        assert!(has_edge("stack-migration", "MIGRATED_TO", "react"));
        assert!(has_edge("next-js", "REPLACED_BY", "react"));

        // replaced X with Y -> REPLACED_BY + SUPERSEDES (and subject must NOT supersede X)
        assert!(has_edge("llama-cpp", "REPLACED_BY", "sglang"));
        assert!(has_edge("sglang", "SUPERSEDES", "llama-cpp"));
        assert!(!has_edge("panyaforge", "SUPERSEDES", "llama-cpp"));

        // Y replaces X & Y supersedes X -> REPLACED_BY + SUPERSEDES
        assert!(has_edge("tokio", "REPLACED_BY", "axum"));
        assert!(has_edge("axum", "SUPERSEDES", "tokio"));
        assert!(has_edge("gemma-2", "REPLACED_BY", "gemma-3"));
        assert!(has_edge("gemma-3", "SUPERSEDES", "gemma-2"));

        let mig_edge = out
            .edges
            .iter()
            .find(|e| {
                e.source_key == "panyaforge"
                    && e.relation == "MIGRATED_TO"
                    && e.target_key == "sqlite"
            })
            .expect("MIGRATED_TO edge");
        assert!((mig_edge.weight - TEMPORAL_EDGE_WEIGHT).abs() < f64::EPSILON);
    }

    #[test]
    fn test_extract_thai_migration_and_supersedes_relations() {
        let text = "\
PanyaForge เปลี่ยนจาก Ollama เป็น vLLM สำหรับรันโมเดล
ทีมย้ายจาก PostgreSQL ไป SQLite เพื่อลดภาระดูแล
ระบบแทนที่ llama.cpp ด้วย SGLang
ทีมใช้ Gemma-3 แทน Llama-3 สำหรับภาษาไทย
ใช้MLXแทนPyTorch";
        let doc = sample_doc("แผนวิวัฒนาการระบบ", BrainDocKind::Markdown, text);
        let chunk = sample_chunk(&doc, "chunk_th_temporal", text);

        let out = extract_from_document_and_chunks(&doc, &[&chunk]);

        let has_edge = |src: &str, rel: &str, dst: &str| {
            out.edges
                .iter()
                .any(|e| e.source_key == src && e.relation == rel && e.target_key == dst)
        };

        // Thai MIGRATED_TO + REPLACED_BY
        assert!(has_edge("panyaforge", "MIGRATED_TO", "vllm"));
        assert!(has_edge("ollama", "REPLACED_BY", "vllm"));
        assert!(has_edge("แผนวิวัฒนาการระบบ", "MIGRATED_TO", "sqlite"));
        assert!(has_edge("postgresql", "REPLACED_BY", "sqlite"));

        // Thai แทนที่ X ด้วย Y
        assert!(has_edge("llama-cpp", "REPLACED_BY", "sglang"));
        assert!(has_edge("sglang", "SUPERSEDES", "llama-cpp"));

        // Thai ใช้ Y แทน X (with and without spaces)
        assert!(has_edge("llama-3", "REPLACED_BY", "gemma-3"));
        assert!(has_edge("gemma-3", "SUPERSEDES", "llama-3"));
        assert!(has_edge("pytorch", "REPLACED_BY", "mlx"));
        assert!(has_edge("mlx", "SUPERSEDES", "pytorch"));
    }

    #[test]
    fn test_extract_deprecated_en_and_thai_relations() {
        let text = "\
PanyaForge deprecated Ollama.
PanyaForge no longer uses PostgreSQL.
We removed Docker from local runs.
PanyaForge เลิกใช้ llama.cpp แล้ว
ทีมยกเลิก SQLite ในโหมดคลัสเตอร์";
        let doc = sample_doc("Cleanup ADR", BrainDocKind::Markdown, text);
        let chunk = sample_chunk(&doc, "chunk_deprecated", text);

        let out = extract_from_document_and_chunks(&doc, &[&chunk]);

        let has_edge = |src: &str, rel: &str, dst: &str| {
            out.edges
                .iter()
                .any(|e| e.source_key == src && e.relation == rel && e.target_key == dst)
        };

        assert!(has_edge("panyaforge", "DEPRECATED", "ollama"));
        assert!(has_edge("panyaforge", "DEPRECATED", "postgresql"));
        assert!(has_edge("cleanup-adr", "DEPRECATED", "docker"));
        assert!(has_edge("panyaforge", "DEPRECATED", "llama-cpp"));
        assert!(has_edge("cleanup-adr", "DEPRECATED", "sqlite"));

        // Negated usage cues must not emit contradictory USES edges.
        assert!(!has_edge("panyaforge", "USES", "postgresql"));
        assert!(!has_edge("panyaforge", "USES", "llama-cpp"));

        // Unresolved subject (empty title, default namespace, no source_path, no subject entity)
        // must not emit a DEPRECATED edge.
        let mut orphan_doc = sample_doc("", BrainDocKind::PlainText, "deprecated Ollama.");
        orphan_doc.namespace = "default".to_string();
        let orphan_out = extract_from_document_and_chunks(&orphan_doc, &[]);
        assert!(!orphan_out.edges.iter().any(|e| e.relation == "DEPRECATED"));
    }

    #[test]
    fn test_temporal_patterns_no_false_positives_on_normal_prose() {
        let text = "\
PanyaForge uses Rust and depends on Tokio and Axum.
PostgreSQL and SQLite are both supported for local storage.
We copied data from PostgreSQL to SQLite for benchmarking.
Avoid deprecated patterns when writing Rust.
We removed temporary files before running Docker.
We moved from Rust to support Python scripting.
ทีมยกเลิกแผนเดิมเพื่อหันมาใช้ vLLM
ระบบใช้ Ollama และ vLLM ร่วมกันในงานทดสอบ";
        let doc = sample_doc("Normal Architecture Note", BrainDocKind::Markdown, text);
        let chunk = sample_chunk(&doc, "chunk_normal_prose", text);

        let out = extract_from_document_and_chunks(&doc, &[&chunk]);

        for rel in ["MIGRATED_TO", "REPLACED_BY", "SUPERSEDES", "DEPRECATED"] {
            assert!(
                !out.edges.iter().any(|e| e.relation == rel),
                "unexpected temporal relation {rel} extracted from normal prose: {:?}",
                out.edges
            );
        }

        // Standard verbal relations still work normally.
        assert!(out.edges.iter().any(|e| {
            e.source_key == "panyaforge" && e.target_key == "rust" && e.relation == "USES"
        }));
        assert!(out
            .edges
            .iter()
            .any(|e| e.relation == "DEPENDS_ON" && e.target_key == "tokio"));
    }
}
