//! Fast, zero-C-dependency, Pure-Rust Multilingual (English + Thai + CJK + Code) Tokenizer.
//!
//! Designed for BM25 / hybrid RAG retrieval over codebases, technical docs, and
//! Thai/English knowledge stores without external dictionaries or native libraries.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use unicode_normalization::UnicodeNormalization;

/// Maximum character length of a normalized Latin/code compound identifier emitted whole.
const MAX_LATIN_WHOLE_CHARS: usize = 48;

/// Maximum character length of an unbroken Latin/code run considered for sub-token splitting.
/// Longer unbroken runs (e.g. base64 blobs, hex dumps, data URIs) are skipped.
const MAX_LATIN_RUN_CHARS: usize = 512;

/// Maximum sub-tokens emitted from a single Latin/code identifier run.
const MAX_LATIN_SUBTOKENS_PER_RUN: usize = 64;

/// Maximum character length of a Thai segment emitted whole alongside its cluster n-grams.
const MAX_THAI_WHOLE_CHARS: usize = 16;

/// Maximum grapheme clusters processed per unbroken Thai run for lexicon and n-gram emission.
const MAX_THAI_CLUSTERS_PER_RUN: usize = 128;

/// Maximum combining marks retained per Thai base consonant.
const MAX_THAI_COMBINING_PER_CLUSTER: usize = 4;

/// Maximum consecutive non-Thai combining marks retained per base character before Unicode NFC.
const MAX_CONSECUTIVE_COMBINING_MARKS: usize = 8;

/// Maximum characters processed per unbroken CJK run for bigram emission.
const MAX_CJK_CHARS_PER_RUN: usize = 128;

/// Maximum total tokens emitted for a single [`tokenize`] call.
const MAX_TOKENS_PER_INPUT: usize = 4_096;

/// Maximum total tokens returned by [`expand_query_tokens`].
const MAX_EXPANDED_QUERY_TOKENS: usize = 128;

/// Maximum bilingual synonym expansion tokens appended by [`expand_query_tokens`].
const MAX_QUERY_EXPANSION_ADDITIONS: usize = 32;

/// Maximum Unicode scalar values retained per token for subword n-gram similarity.
const MAX_SUBWORD_CHARS: usize = 128;

/// Special technical tokens containing punctuation symbols that must be preserved
/// intact before general punctuation stripping.
const SPECIAL_TECH_TOKENS: &[&str] = &["c++", "g++", "c#", "f#", ".net"];

/// Curated Thai AI, software engineering, and second-brain compound keyword lexicon.
///
/// Matched whole terms are emitted alongside Thai grapheme-cluster 2/3-grams so exact
/// Thai concept queries rank well above accidental syllable overlaps in BM25 retrieval.
const THAI_TECH_LEXICON: &[&str] = &[
    "ปัญญาประดิษฐ์",
    "ฐานข้อมูล",
    "โครงสร้าง",
    "เครือข่าย",
    "ความปลอดภัย",
    "ประสิทธิภาพ",
    "ดาวน์โหลด",
    "โมเดล",
    "ภาษาไทย",
    "ระบบค้นหา",
    "การเทรน",
    "เทรน",
    "เอกสาร",
    "ความจำ",
    "กราฟความรู้",
    "ความรู้",
    "ตัดสินใจ",
    "แก้ไขบั๊ก",
    "เซิร์ฟเวอร์",
    "การ์ดจอ",
    "หน่วยความจำ",
    "ชุดข้อมูล",
    "ประเมินผล",
    "สถาปัตยกรรม",
    "สรุปผล",
    "บริบท",
    "โปรเจกต์",
    "เครื่องมือ",
    "อัตโนมัติ",
    "คำสั่ง",
    "เชื่อมต่อ",
    "ค้นหา",
    "ข้อมูล",
    "ประมวลผล",
    "เรียนรู้",
    "วิเคราะห์",
    "อัลกอริทึม",
    "ซอฟต์แวร์",
    "ฮาร์ดแวร์",
    "เวกเตอร์",
    "เอเจนต์",
    "เวิร์กโฟลว์",
    "พารามิเตอร์",
    "ฟังก์ชัน",
    "อินเทอร์เฟซ",
    "ทดสอบ",
    "ปรับแต่ง",
    "ความแม่นยำ",
    "ความเร็ว",
    "บันทึก",
    "สมองที่สอง",
    "สืบค้น",
];

struct ExpansionGroup {
    triggers: &'static [&'static str],
    co_triggers: &'static [(&'static str, &'static str)],
    expansions: &'static [&'static str],
}

/// Curated bilingual (Thai <-> English) and technical synonym expansion groups.
const BILINGUAL_EXPANSIONS: &[ExpansionGroup] = &[
    ExpansionGroup {
        triggers: &["graphrag", "graph-rag", "กราฟความรู้"],
        co_triggers: &[("knowledge", "graph")],
        expansions: &["graphrag", "knowledge", "graph", "กราฟความรู้"],
    },
    ExpansionGroup {
        triggers: &[
            "finetune",
            "fine-tune",
            "fine_tune",
            "finetuning",
            "fine-tuning",
            "lora",
            "qlora",
            "เทรน",
            "การเทรน",
        ],
        co_triggers: &[("fine", "tune"), ("fine", "tuning")],
        expansions: &["finetune", "fine-tune", "lora", "เทรน", "การเทรน"],
    },
    ExpansionGroup {
        triggers: &["rag", "retrieval", "search", "ค้นหา", "ระบบค้นหา", "สืบค้น"],
        co_triggers: &[],
        expansions: &["rag", "retrieval", "search", "ค้นหา", "ระบบค้นหา"],
    },
    ExpansionGroup {
        triggers: &[
            "memory",
            "brain",
            "second-brain",
            "second_brain",
            "ความจำ",
            "หน่วยความจำ",
            "สมองที่สอง",
        ],
        co_triggers: &[("second", "brain")],
        expansions: &["memory", "brain", "ความจำ", "หน่วยความจำ"],
    },
    ExpansionGroup {
        triggers: &[
            "serving",
            "deploy",
            "deployment",
            "inference",
            "vllm",
            "เซิร์ฟเวอร์",
        ],
        co_triggers: &[],
        expansions: &["serving", "deploy", "inference", "vllm", "เซิร์ฟเวอร์"],
    },
    ExpansionGroup {
        triggers: &["thai", "ภาษาไทย"],
        co_triggers: &[],
        expansions: &["thai", "ภาษาไทย"],
    },
    ExpansionGroup {
        triggers: &["ai", "llm", "ปัญญาประดิษฐ์", "โมเดล"],
        co_triggers: &[("artificial", "intelligence")],
        expansions: &["ai", "llm", "model", "ปัญญาประดิษฐ์", "โมเดล"],
    },
    ExpansionGroup {
        triggers: &["database", "db", "sqlite", "ฐานข้อมูล"],
        co_triggers: &[],
        expansions: &["database", "db", "ฐานข้อมูล"],
    },
    ExpansionGroup {
        triggers: &["dataset", "datasets", "ชุดข้อมูล"],
        co_triggers: &[],
        expansions: &["dataset", "data", "ชุดข้อมูล", "ข้อมูล"],
    },
    ExpansionGroup {
        triggers: &["gpu", "cuda", "vram", "การ์ดจอ"],
        co_triggers: &[],
        expansions: &["gpu", "cuda", "การ์ดจอ"],
    },
    ExpansionGroup {
        triggers: &["eval", "evaluation", "benchmark", "ประเมินผล"],
        co_triggers: &[],
        expansions: &["eval", "evaluation", "benchmark", "ประเมินผล"],
    },
    ExpansionGroup {
        triggers: &["embedding", "embeddings", "vector", "เวกเตอร์"],
        co_triggers: &[],
        expansions: &["embedding", "vector", "เวกเตอร์"],
    },
    ExpansionGroup {
        triggers: &["security", "auth", "ความปลอดภัย"],
        co_triggers: &[],
        expansions: &["security", "ความปลอดภัย"],
    },
    ExpansionGroup {
        triggers: &["performance", "latency", "ประสิทธิภาพ", "ความเร็ว"],
        co_triggers: &[],
        expansions: &["performance", "latency", "ประสิทธิภาพ"],
    },
    ExpansionGroup {
        triggers: &["architecture", "สถาปัตยกรรม", "โครงสร้าง"],
        co_triggers: &[],
        expansions: &["architecture", "สถาปัตยกรรม", "โครงสร้าง"],
    },
    ExpansionGroup {
        triggers: &["document", "documents", "docs", "เอกสาร"],
        co_triggers: &[],
        expansions: &["document", "docs", "เอกสาร"],
    },
    ExpansionGroup {
        triggers: &[
            "agent",
            "workflow",
            "automation",
            "เอเจนต์",
            "เวิร์กโฟลว์",
            "อัตโนมัติ",
        ],
        co_triggers: &[],
        expansions: &["agent", "workflow", "automation", "เอเจนต์", "อัตโนมัติ"],
    },
    ExpansionGroup {
        triggers: &["bug", "debug", "แก้ไขบั๊ก"],
        co_triggers: &[],
        expansions: &["bug", "debug", "fix", "แก้ไขบั๊ก"],
    },
    ExpansionGroup {
        triggers: &["context", "บริบท"],
        co_triggers: &[],
        expansions: &["context", "บริบท"],
    },
    ExpansionGroup {
        triggers: &["summary", "summarize", "สรุปผล"],
        co_triggers: &[],
        expansions: &["summary", "สรุปผล"],
    },
    ExpansionGroup {
        triggers: &["decision", "ตัดสินใจ"],
        co_triggers: &[],
        expansions: &["decision", "ตัดสินใจ"],
    },
];

/// Returns `true` if `token` is a common English or Thai stopword.
///
/// English matching is ASCII case-insensitive; Thai matching compares NFC tokens directly.
pub fn is_stopword(token: &str) -> bool {
    if token.is_empty() {
        return false;
    }

    if token.is_ascii() {
        if token.bytes().any(|b| b.is_ascii_uppercase()) {
            let lower = token.to_ascii_lowercase();
            return is_en_stopword(&lower);
        }
        return is_en_stopword(token);
    }

    is_th_stopword(token)
}

fn is_en_stopword(token: &str) -> bool {
    matches!(
        token,
        "a" | "about"
            | "above"
            | "after"
            | "again"
            | "against"
            | "all"
            | "also"
            | "am"
            | "an"
            | "and"
            | "any"
            | "are"
            | "as"
            | "at"
            | "be"
            | "because"
            | "been"
            | "before"
            | "being"
            | "below"
            | "between"
            | "both"
            | "but"
            | "by"
            | "can"
            | "could"
            | "did"
            | "do"
            | "does"
            | "doing"
            | "down"
            | "during"
            | "each"
            | "few"
            | "for"
            | "from"
            | "further"
            | "had"
            | "has"
            | "have"
            | "having"
            | "he"
            | "her"
            | "here"
            | "hers"
            | "herself"
            | "him"
            | "himself"
            | "his"
            | "how"
            | "i"
            | "if"
            | "in"
            | "into"
            | "is"
            | "it"
            | "its"
            | "itself"
            | "just"
            | "may"
            | "me"
            | "might"
            | "more"
            | "most"
            | "must"
            | "my"
            | "myself"
            | "no"
            | "nor"
            | "not"
            | "now"
            | "of"
            | "off"
            | "on"
            | "once"
            | "only"
            | "or"
            | "other"
            | "our"
            | "ours"
            | "out"
            | "over"
            | "own"
            | "same"
            | "shall"
            | "she"
            | "should"
            | "so"
            | "some"
            | "such"
            | "than"
            | "that"
            | "the"
            | "their"
            | "theirs"
            | "them"
            | "themselves"
            | "then"
            | "there"
            | "these"
            | "they"
            | "this"
            | "those"
            | "through"
            | "to"
            | "too"
            | "under"
            | "until"
            | "up"
            | "very"
            | "was"
            | "we"
            | "were"
            | "what"
            | "when"
            | "where"
            | "which"
            | "while"
            | "who"
            | "whom"
            | "why"
            | "will"
            | "with"
            | "would"
            | "you"
            | "your"
            | "yours"
            | "yourself"
    )
}

fn is_th_stopword(token: &str) -> bool {
    matches!(
        token,
        "ของ"
            | "และ"
            | "ที่"
            | "ใน"
            | "เป็น"
            | "ได้"
            | "มี"
            | "การ"
            | "ความ"
            | "จาก"
            | "ให้"
            | "กับ"
            | "นี้"
            | "ว่า"
            | "จะ"
            | "ก็"
            | "หรือ"
            | "แต่"
            | "ซึ่ง"
            | "โดย"
            | "นั้น"
            | "แล้ว"
            | "อยู่"
            | "คือ"
            | "เพื่อ"
            | "เมื่อ"
            | "ตาม"
            | "ยัง"
            | "ถึง"
            | "กว่า"
            | "ไว้"
            | "กัน"
            | "จึง"
            | "เพราะ"
            | "อย่าง"
            | "ทั้ง"
            | "ทุก"
            | "อัน"
            | "ณ"
            | "นะ"
            | "ครับ"
            | "ค่ะ"
            | "คะ"
    )
}

/// Returns `true` for zero-width spaces, BOM, soft hyphen, and BiDi formatting controls.
#[inline]
fn is_invisible(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{061C}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}'
    )
}

#[inline]
fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

/// Thai punctuation and currency symbols that should act as word boundaries.
#[inline]
fn is_thai_punct(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E2F}' | '\u{0E3F}' | '\u{0E46}' | '\u{0E4F}' | '\u{0E5A}' | '\u{0E5B}'
    )
}

#[inline]
fn is_thai_word_char(ch: char) -> bool {
    is_thai_char(ch) && !is_thai_punct(ch)
}

/// Thai non-spacing combining vowels, tone marks, diacritics (`Mn`), and SARA AM (`\u{0E33}`)
/// that must stay bound to their base consonant and never be split across n-gram boundaries.
#[inline]
fn is_thai_combining(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E31}' | '\u{0E33}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}'
    )
}

/// Thai tone marks (`\u{0E48}`..=`\u{0E4B}`) that may appear between decomposed
/// Nikhahit (`\u{0E4D}`) and Sara Aa (`\u{0E32}`) in NFD/PDF Thai text.
#[inline]
fn is_thai_tone_mark(ch: char) -> bool {
    matches!(ch, '\u{0E48}'..='\u{0E4B}')
}

#[inline]
fn is_cjk(ch: char) -> bool {
    matches!(
        ch,
        '\u{3040}'..='\u{309F}'
            | '\u{30A0}'..='\u{30FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2A6DF}'
    )
}

#[inline]
fn is_latin_alnum(ch: char) -> bool {
    ch.is_alphanumeric() && !is_thai_char(ch) && !is_cjk(ch)
}

#[inline]
fn is_code_connector(ch: char) -> bool {
    matches!(ch, '-' | '/' | '.')
}

/// Try to match a symbol-bearing technical token (such as `c++`, `c#`, `f#`, `g++`, `.net`)
/// at `chars[i..]` on valid token boundaries, returning `(canonical_token, char_len)`.
fn match_special_tech_token(chars: &[char], i: usize) -> Option<(&'static str, usize)> {
    if !matches!(chars[i].to_ascii_lowercase(), 'c' | 'g' | 'f' | '.') {
        return None;
    }

    // Must not start immediately after a Latin alphanumeric or underscore.
    if i > 0 {
        let prev = chars[i - 1];
        if is_latin_alnum(prev) || prev == '_' {
            return None;
        }
    }

    for &tok in SPECIAL_TECH_TOKENS {
        let tok_len = tok.len(); // All entries in SPECIAL_TECH_TOKENS are pure ASCII.
        if i + tok_len > chars.len() {
            continue;
        }

        // For leading-dot tokens like `.net`, avoid matching inside `..net`.
        if tok.starts_with('.') && i > 0 && chars[i - 1] == '.' {
            continue;
        }

        let matched = tok.bytes().enumerate().all(|(offset, expected)| {
            chars[i + offset].to_ascii_lowercase() == char::from(expected)
        });

        if !matched {
            continue;
        }

        // Check right boundary so we do not split `.network`, `c+++`, `c#foo`, etc.
        if let Some(&next) = chars.get(i + tok_len) {
            let blocked = if tok.ends_with("++") {
                (next.is_alphabetic() && !is_thai_char(next) && !is_cjk(next))
                    || next == '_'
                    || next == '+'
            } else if tok.ends_with('#') {
                is_latin_alnum(next) || next == '_' || next == '#'
            } else {
                is_latin_alnum(next) || next == '_'
            };
            if blocked {
                continue;
            }
        }

        return Some((tok, tok_len));
    }

    None
}

/// Strip zero-width/BiDi invisibles and cap pathological stacked combining marks
/// before running Unicode NFC so adversarial inputs cannot stall canonical sorting.
fn clean_invisibles_and_combining(text: &str) -> String {
    let mut cleaned = String::with_capacity(text.len().min(4096));
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut consecutive_combining: usize = 0;

    while i < bytes.len() {
        if bytes[i].is_ascii() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii() {
                i += 1;
            }
            cleaned.push_str(&text[start..i]);
            consecutive_combining = 0;
            continue;
        }

        let rest = &text[i..];
        let Some(ch) = rest.chars().next() else {
            break;
        };
        i += ch.len_utf8();

        if is_invisible(ch) {
            continue;
        }
        if is_thai_combining(ch) {
            consecutive_combining += 1;
            if consecutive_combining > MAX_THAI_COMBINING_PER_CLUSTER {
                continue;
            }
        } else if unicode_normalization::char::is_combining_mark(ch) {
            consecutive_combining += 1;
            if consecutive_combining > MAX_CONSECUTIVE_COMBINING_MARKS {
                continue;
            }
        } else {
            consecutive_combining = 0;
        }
        cleaned.push(ch);
    }

    cleaned
}

/// Apply Unicode NFC while copying interior pure-ASCII spans verbatim so mixed inputs
/// containing large ASCII payloads skip per-byte normalization overhead.
fn nfc_fast(input: &str) -> String {
    if input.is_ascii() {
        return input.to_string();
    }

    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;

    while i < bytes.len() {
        let ascii_start = i;
        while i < bytes.len() && bytes[i].is_ascii() {
            i += 1;
        }
        if i == bytes.len() {
            out.push_str(&input[ascii_start..i]);
            break;
        }
        // Retain the single ASCII starter immediately preceding a non-ASCII byte so
        // canonical pairs like `e\u{0301}` compose into `é`.
        let ascii_end = if i > ascii_start { i - 1 } else { i };
        if ascii_end > ascii_start {
            out.push_str(&input[ascii_start..ascii_end]);
        }
        let non_ascii_start = ascii_end;
        while i < bytes.len() && !bytes[i].is_ascii() {
            i += 1;
        }
        out.extend(input[non_ascii_start..i].nfc());
    }

    out
}

/// Compose Thai decomposed Sara Am sequences (`\u{0E4D}\u{0E32}` -> `\u{0E33}`, and
/// `\u{0E4D}<tone>\u{0E32}` -> `<tone>\u{0E33}`) since Unicode NFC treats Sara Am
/// decomposition as compatibility-only and does not recompose it.
fn normalize_thai_sara_am(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars();

    while let Some(ch) = chars.next() {
        if ch == '\u{0E4D}' {
            let rest = chars.as_str();
            if let Some(after_aa) = rest.strip_prefix('\u{0E32}') {
                out.push('\u{0E33}');
                chars = after_aa.chars();
                continue;
            }
            let mut look = rest.chars();
            match (look.next(), look.next()) {
                (Some(tone), Some('\u{0E32}')) if is_thai_tone_mark(tone) => {
                    out.push(tone);
                    out.push('\u{0E33}');
                    chars = look;
                    continue;
                }
                _ => {}
            }
        }
        out.push(ch);
    }

    out
}

/// Strip ZWSP/BOM/BiDi invisibles, cap stacked combining marks, normalize via Unicode NFC,
/// and compose Thai decomposed Sara Am (`\u{0E4D}\u{0E32}` -> `\u{0E33}`).
fn normalize_text(text: &str) -> Cow<'_, str> {
    if text.is_ascii() {
        return Cow::Borrowed(text);
    }

    let cleaned = clean_invisibles_and_combining(text);
    let nfc = nfc_fast(&cleaned);
    if nfc.contains('\u{0E4D}') {
        Cow::Owned(normalize_thai_sara_am(&nfc))
    } else {
        Cow::Owned(nfc)
    }
}

/// Split a `camelCase`, `PascalCase`, or acronym identifier segment into lowercased parts.
fn split_camel_case(segment: &str) -> Vec<String> {
    let chars: Vec<char> = segment.chars().collect();
    if chars.is_empty() {
        return Vec::new();
    }

    let mut parts = Vec::new();
    let mut start = 0;

    for i in 1..chars.len() {
        let prev = chars[i - 1];
        let curr = chars[i];
        let next = chars.get(i + 1).copied();

        let lower_to_upper = prev.is_lowercase() && curr.is_uppercase();
        let acronym_to_word =
            prev.is_uppercase() && curr.is_uppercase() && next.is_some_and(char::is_lowercase);
        let digit_to_upper = prev.is_numeric() && curr.is_uppercase();

        if lower_to_upper || acronym_to_word || digit_to_upper {
            let part: String = chars[start..i].iter().collect();
            if !part.is_empty() {
                parts.push(part.to_lowercase());
            }
            start = i;
        }
    }

    let tail: String = chars[start..].iter().collect();
    if !tail.is_empty() {
        parts.push(tail.to_lowercase());
    }
    parts
}

/// Emit a Latin/code/path identifier as its normalized whole form (if <= 48 chars)
/// plus lowercased constituent sub-tokens from delimiters and camelCase boundaries.
///
/// Unbroken runs exceeding `MAX_LATIN_RUN_CHARS` (such as base64 blobs) are skipped,
/// and individual sub-tokens longer than `MAX_LATIN_WHOLE_CHARS` are dropped.
fn emit_latin_token(raw_chars: &[char], out: &mut Vec<String>) {
    if raw_chars.is_empty()
        || raw_chars.len() > MAX_LATIN_RUN_CHARS
        || out.len() >= MAX_TOKENS_PER_INPUT
    {
        return;
    }

    let raw: String = raw_chars.iter().collect();
    let whole = raw.to_lowercase();
    let whole_emitted = if whole.chars().count() <= MAX_LATIN_WHOLE_CHARS && !is_stopword(&whole) {
        out.push(whole.clone());
        true
    } else {
        false
    };

    let segments: Vec<&str> = raw
        .split(['_', '-', '/', '.'])
        .filter(|s| !s.is_empty())
        .collect();

    if segments.is_empty() {
        return;
    }

    let mut sub_tokens: Vec<String> = Vec::new();
    'segments: for seg in &segments {
        let camel_parts = split_camel_case(seg);
        if camel_parts.len() > 1 {
            let seg_lower = seg.to_lowercase();
            if seg_lower != whole
                && seg_lower.chars().count() <= MAX_LATIN_WHOLE_CHARS
                && !is_stopword(&seg_lower)
            {
                sub_tokens.push(seg_lower);
                if sub_tokens.len() >= MAX_LATIN_SUBTOKENS_PER_RUN {
                    break 'segments;
                }
            }
        }
        for part in camel_parts {
            if !part.is_empty()
                && part.chars().count() <= MAX_LATIN_WHOLE_CHARS
                && !is_stopword(&part)
            {
                sub_tokens.push(part);
                if sub_tokens.len() >= MAX_LATIN_SUBTOKENS_PER_RUN {
                    break 'segments;
                }
            }
        }
    }

    if whole_emitted && sub_tokens.len() == 1 && sub_tokens[0] == whole {
        return;
    }

    let remaining = MAX_TOKENS_PER_INPUT.saturating_sub(out.len());
    out.extend(sub_tokens.into_iter().take(remaining));
}

/// Group Thai combining vowels and tone marks with their base consonant so combining
/// marks are never detached into standalone clusters, strictly capping cluster count
/// and combining marks per cluster.
fn thai_grapheme_clusters(run_chars: &[char]) -> Vec<String> {
    let Some(first_base) = run_chars.iter().position(|&c| !is_thai_combining(c)) else {
        return Vec::new();
    };
    let trimmed = &run_chars[first_base..];
    let mut clusters: Vec<String> =
        Vec::with_capacity(trimmed.len().min(MAX_THAI_CLUSTERS_PER_RUN));
    let mut combining_in_cluster: usize = 0;

    for &ch in trimmed {
        if is_thai_combining(ch) {
            if combining_in_cluster >= MAX_THAI_COMBINING_PER_CLUSTER {
                continue;
            }
            if let Some(last) = clusters.last_mut() {
                last.push(ch);
                combining_in_cluster += 1;
            }
        } else {
            if clusters.len() >= MAX_THAI_CLUSTERS_PER_RUN {
                break;
            }
            clusters.push(ch.to_string());
            combining_in_cluster = 0;
        }
    }

    clusters
}

/// Returns `true` if `run` contains `term` at a valid Thai cluster boundary
/// (not immediately followed by a combining vowel or tone mark).
fn contains_thai_lexicon_term(run: &str, term: &str) -> bool {
    run.match_indices(term).any(|(idx, _)| {
        !run[idx + term.len()..]
            .chars()
            .next()
            .is_some_and(is_thai_combining)
    })
}

/// Emit a Thai run: the full segment if <= 16 chars (and not a stopword), any matched
/// lexicon compound terms, plus bounded overlapping grapheme-cluster 2-grams and 3-grams
/// for dictionary-free substring matching.
fn emit_thai_run(run_chars: &[char], out: &mut Vec<String>) {
    if run_chars.is_empty() || out.len() >= MAX_TOKENS_PER_INPUT {
        return;
    }

    let clusters = thai_grapheme_clusters(run_chars);
    if clusters.is_empty() {
        return;
    }

    let bounded_run = clusters.concat();
    if is_stopword(&bounded_run) {
        return;
    }

    let whole_emitted = if bounded_run.chars().count() <= MAX_THAI_WHOLE_CHARS {
        out.push(bounded_run.clone());
        true
    } else {
        false
    };

    for &term in THAI_TECH_LEXICON {
        if out.len() >= MAX_TOKENS_PER_INPUT {
            return;
        }
        if whole_emitted && term == bounded_run {
            continue;
        }
        if contains_thai_lexicon_term(&bounded_run, term) {
            out.push(term.to_string());
        }
    }

    let n_clusters = clusters.len();
    for gram_size in [2usize, 3usize] {
        if n_clusters < gram_size {
            continue;
        }
        if whole_emitted && n_clusters == gram_size {
            continue;
        }
        for window in clusters.windows(gram_size) {
            if out.len() >= MAX_TOKENS_PER_INPUT {
                return;
            }
            let total_bytes: usize = window.iter().map(String::len).sum();
            let mut gram = String::with_capacity(total_bytes);
            for cluster in window {
                gram.push_str(cluster);
            }
            if !gram.is_empty() && !is_stopword(&gram) {
                out.push(gram);
            }
        }
    }
}

/// Emit CJK bigrams (or unigram for a 1-character run), capped per run and globally.
fn emit_cjk_run(chars: &[char], out: &mut Vec<String>) {
    if out.len() >= MAX_TOKENS_PER_INPUT {
        return;
    }
    let capped = &chars[..chars.len().min(MAX_CJK_CHARS_PER_RUN)];
    match capped.len() {
        0 => {}
        1 => out.push(capped[0].to_string()),
        _ => {
            for pair in capped.windows(2) {
                if out.len() >= MAX_TOKENS_PER_INPUT {
                    break;
                }
                let mut gram = String::with_capacity(pair[0].len_utf8() + pair[1].len_utf8());
                gram.push(pair[0]);
                gram.push(pair[1]);
                out.push(gram);
            }
        }
    }
}

/// Tokenize multilingual text (English, Thai, CJK, and source code identifiers/paths).
///
/// - Normalizes via Unicode NFC, composes Thai NFD Sara Am (`\u{0E4D}\u{0E32}` -> `\u{0E33}`),
///   strips ZWSP/BOM/BiDi invisibles, and caps stacked combining marks.
/// - Preserves symbol-bearing technical tokens (`c++`, `c#`, `f#`, `g++`, `.net`).
/// - Emits normalized whole Latin/code identifiers (`<= 48` chars) plus constituent
///   lowercased sub-tokens across `camelCase`, `PascalCase`, `snake_case`, `kebab-case`,
///   and `path/to/file.rs`, skipping giant unbroken blobs (`> 512` chars).
/// - Emits short Thai segments (`<= 16` chars) plus bounded overlapping grapheme-cluster
///   2-grams and 3-grams without splitting combining vowels or tone marks.
/// - Emits bounded CJK character bigrams.
/// - Filters English and Thai stopwords and empty tokens, capped at `MAX_TOKENS_PER_INPUT`.
pub fn tokenize(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }

    let normalized = normalize_text(text);
    let chars: Vec<char> = normalized.chars().collect();
    let len = chars.len();
    let mut tokens = Vec::new();
    let mut i = 0;

    while i < len && tokens.len() < MAX_TOKENS_PER_INPUT {
        let ch = chars[i];

        if is_thai_word_char(ch) {
            let start = i;
            i += 1;
            while i < len && is_thai_word_char(chars[i]) {
                i += 1;
            }
            emit_thai_run(&chars[start..i], &mut tokens);
        } else if is_cjk(ch) {
            let start = i;
            i += 1;
            while i < len && is_cjk(chars[i]) {
                i += 1;
            }
            emit_cjk_run(&chars[start..i], &mut tokens);
        } else if let Some((tech_tok, consumed)) = match_special_tech_token(&chars, i) {
            tokens.push(tech_tok.to_string());
            i += consumed;
        } else if ch == '_' {
            let mut j = i + 1;
            while j < len && chars[j] == '_' {
                j += 1;
            }
            if j < len && is_latin_alnum(chars[j]) {
                let start = i;
                i = j + 1;
                while i < len {
                    let c = chars[i];
                    if is_latin_alnum(c)
                        || c == '_'
                        || (is_code_connector(c)
                            && i + 1 < len
                            && (is_latin_alnum(chars[i + 1]) || chars[i + 1] == '_'))
                    {
                        i += 1;
                    } else {
                        break;
                    }
                }
                emit_latin_token(&chars[start..i], &mut tokens);
            } else {
                i = j;
            }
        } else if is_latin_alnum(ch) {
            let start = i;
            i += 1;
            while i < len {
                let c = chars[i];
                if is_latin_alnum(c)
                    || c == '_'
                    || (is_code_connector(c)
                        && i + 1 < len
                        && (is_latin_alnum(chars[i + 1]) || chars[i + 1] == '_'))
                {
                    i += 1;
                } else {
                    break;
                }
            }
            emit_latin_token(&chars[start..i], &mut tokens);
        } else {
            i += 1;
        }
    }

    tokens
}

/// Protected technical and irregular English terms that should never be suffix-stripped.
fn is_stem_protected(word: &str) -> bool {
    matches!(
        word,
        "embeddings"
            | "embedding"
            | "weights"
            | "logits"
            | "redis"
            | "postgres"
            | "vllm"
            | "sglang"
            | "kubernetes"
            | "windows"
            | "macos"
            | "axios"
            | "https"
            | "keras"
            | "pandas"
            | "polars"
            | "devops"
            | "mlops"
            | "canvas"
            | "alias"
            | "atlas"
            | "chaos"
            | "series"
            | "species"
            | "cookies"
            | "movies"
            | "embed"
            | "function"
            | "attention"
            | "solution"
            | "evolution"
            | "hundred"
            | "sacred"
            | "naked"
            | "wicked"
            | "always"
            | "perhaps"
            | "towards"
            | "nothing"
            | "something"
            | "anything"
            | "everything"
            | "morning"
            | "evening"
            | "ceiling"
            | "sibling"
    )
}

#[inline]
fn has_ascii_vowel(s: &str) -> bool {
    s.bytes()
        .any(|b| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y'))
}

#[inline]
fn is_ascii_vowel_byte(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}

/// Normalize a verb stem obtained after stripping `-ing` or `-ed` by collapsing
/// CVC-doubled trailing consonants and restoring high-confidence silent `e`.
fn normalize_verb_stem(stem: &str) -> String {
    let bytes = stem.as_bytes();
    let len = bytes.len();

    if len >= 4
        && bytes[len - 1] == bytes[len - 2]
        && !is_ascii_vowel_byte(bytes[len - 1])
        && !matches!(bytes[len - 1], b'l' | b's' | b'z' | b'f')
    {
        return stem[..len - 1].to_string();
    }

    let restore_e = (stem.ends_with("at")
        && !stem.ends_with("oat")
        && (!stem.ends_with("eat") || stem == "creat"))
        || stem.ends_with("bl")
        || stem.ends_with("dl")
        || stem.ends_with("pl")
        || stem.ends_with("tl")
        || stem.ends_with("gl")
        || stem.ends_with("cl")
        || stem.ends_with("iz")
        || stem.ends_with("yz")
        || stem.ends_with("rs")
        || stem.ends_with("rg")
        || stem.ends_with("uc")
        || stem.ends_with("ac")
        || stem.ends_with("rc")
        || (stem.ends_with("nc") && !stem.ends_with("ync"))
        || stem.ends_with('v')
        || (stem.ends_with("ut") && !stem.ends_with("out"))
        || (stem.ends_with("ur") && !stem.ends_with("our"))
        || (stem.ends_with("od") && !stem.ends_with("ood"))
        || (stem.ends_with("il") && len >= 3 && !is_ascii_vowel_byte(bytes[len - 3]));

    if restore_e {
        let mut out = String::with_capacity(len + 1);
        out.push_str(stem);
        out.push('e');
        return out;
    }

    stem.to_string()
}

/// Conservatively normalize `-tion` nominalizations into their base verb forms.
fn stem_tion(word: &str) -> Option<String> {
    if let Some(base) = word.strip_suffix("ization") {
        if base.len() >= 2 && has_ascii_vowel(base) {
            let mut out = String::with_capacity(base.len() + 3);
            out.push_str(base);
            out.push_str("ize");
            return Some(out);
        }
    }

    if let Some(base) = word.strip_suffix("ification") {
        if base.len() >= 3 && has_ascii_vowel(base) {
            let mut out = String::with_capacity(base.len() + 3);
            out.push_str(base);
            out.push_str("ify");
            return Some(out);
        }
    }

    if let Some(base) = word.strip_suffix("ation") {
        if base.len() >= 4 && has_ascii_vowel(base) {
            if base.ends_with("ment") || base.ends_with("form") {
                return Some(base.to_string());
            }
            if base.ends_with("ur") || base.ends_with("ut") || base.ends_with("il") {
                let mut out = String::with_capacity(base.len() + 1);
                out.push_str(base);
                out.push('e');
                return Some(out);
            }
            if !base.ends_with("ic") {
                let mut out = String::with_capacity(base.len() + 3);
                out.push_str(base);
                out.push_str("ate");
                return Some(out);
            }
        }
    }

    if let Some(base) = word.strip_suffix("ution") {
        if base.len() >= 4 && has_ascii_vowel(base) {
            let mut out = String::with_capacity(base.len() + 3);
            out.push_str(base);
            out.push_str("ute");
            return Some(out);
        }
    }

    if (word.ends_with("ection") || word.ends_with("action") || word.ends_with("iction"))
        && word.len() >= 9
    {
        return Some(word[..word.len() - 3].to_string());
    }

    None
}

/// Conservative pure-Rust English suffix normalizer for ASCII alphabetic words (`>= 5` chars).
///
/// Handles common plural, verb, and nominalization forms (`-ies` -> `-y`, `-ing`, `-ed`,
/// `-tion`, `-es`/`-s`) while leaving short words, non-ASCII text, code identifiers containing
/// `_`/`/`/`.`/`-`, and protected technical terms (`embeddings`, `weights`, `redis`, `postgres`,
/// `vllm`, `sglang`, etc.) intact.
pub fn stem_english_token(token: &str) -> String {
    if token.len() < 5
        || token.len() > MAX_LATIN_WHOLE_CHARS
        || !token.as_bytes().iter().all(u8::is_ascii_alphabetic)
    {
        return token.to_string();
    }

    let lower = token.to_ascii_lowercase();
    if is_stem_protected(&lower) {
        return token.to_string();
    }

    // 1. Plural `-ies` -> `-y` (e.g., `queries` -> `query`, `libraries` -> `library`)
    if let Some(base) = lower.strip_suffix("ies") {
        if base.len() >= 2 {
            let mut out = String::with_capacity(base.len() + 1);
            out.push_str(base);
            out.push('y');
            return out;
        }
    }

    // 2. Nominalizations `-tion` (and plural `-tions`)
    let tion_candidate = if lower.ends_with("tions") {
        &lower[..lower.len() - 1]
    } else {
        lower.as_str()
    };
    if tion_candidate.ends_with("tion") && !is_stem_protected(tion_candidate) {
        if let Some(stemmed) = stem_tion(tion_candidate) {
            return stemmed;
        }
    }

    // 3. Present participle / gerund `-ing` (e.g., `quantizing` -> `quantize`, `running` -> `run`)
    if let Some(stem) = lower.strip_suffix("ing") {
        if stem.len() >= 3 && has_ascii_vowel(stem) {
            return normalize_verb_stem(stem);
        }
    }

    // 4. Past tense `-ied` -> `-y` and `-ed` (excluding `-eed` such as `speed`/`proceed`)
    if let Some(base) = lower.strip_suffix("ied") {
        if base.len() >= 3 && has_ascii_vowel(base) {
            let mut out = String::with_capacity(base.len() + 1);
            out.push_str(base);
            out.push('y');
            return out;
        }
    }
    if let Some(stem) = lower.strip_suffix("ed") {
        if !lower.ends_with("eed") && stem.len() >= 3 && has_ascii_vowel(stem) {
            return normalize_verb_stem(stem);
        }
    }

    // 5. Plural `-es` for sibilant stems (`indexes` -> `index`, `batches` -> `batch`,
    //    `processes` -> `process`, `flushes` -> `flush`, `fuzzes` -> `fuzz`)
    if let Some(stem) = lower.strip_suffix("es") {
        let sibilant_es = stem.ends_with('x')
            || stem.ends_with("ss")
            || stem.ends_with("zz")
            || stem.ends_with("sh")
            || stem.ends_with("tch")
            || stem.ends_with("rch")
            || stem.ends_with("nch")
            || stem.ends_with("oach")
            || stem.ends_with("tach");
        if sibilant_es && stem.len() >= 3 {
            return stem.to_string();
        }
    }

    // 6. Regular plural `-s` (excluding `-ss`, `-us`, `-is`, `-js`, `-ics`)
    if let Some(stem) = lower.strip_suffix('s') {
        let blocked_s = lower.ends_with("ss")
            || lower.ends_with("us")
            || lower.ends_with("is")
            || lower.ends_with("js")
            || lower.ends_with("ics");
        if !blocked_s && stem.len() >= 4 {
            return stem.to_string();
        }
    }

    token.to_string()
}

/// Tokenize text with [`tokenize`] and append distinct stemmed ASCII variants
/// (without duplicating tokens already present or introducing stopwords).
///
/// Improves lexical recall across morphological variants (e.g., `"quantizing"` <->
/// `"quantize"`, `"benchmarks"` <-> `"benchmark"`) while keeping [`tokenize`] unchanged.
pub fn tokenize_normalized(text: &str) -> Vec<String> {
    let mut tokens = tokenize(text);
    if tokens.is_empty() {
        return tokens;
    }

    let mut additions: Vec<String> = Vec::new();
    {
        let base: HashSet<&str> = tokens.iter().map(String::as_str).collect();
        let mut added: HashSet<String> = HashSet::new();
        for tok in &tokens {
            if tok.len() < 5 || !tok.as_bytes().iter().all(u8::is_ascii_alphabetic) {
                continue;
            }
            let stemmed = stem_english_token(tok);
            if stemmed != *tok
                && !stemmed.is_empty()
                && !is_stopword(&stemmed)
                && !base.contains(stemmed.as_str())
                && added.insert(stemmed.clone())
            {
                additions.push(stemmed);
            }
        }
    }

    tokens.extend(additions);
    tokens
}

/// Tokenize text and append adjacent token bigrams (`a_b`) for phrase precision.
pub fn tokenize_with_ngrams(text: &str) -> Vec<String> {
    let base = tokenize(text);
    if base.len() < 2 {
        return base;
    }

    let mut out = Vec::with_capacity(base.len() * 2 - 1);
    out.extend_from_slice(&base);
    for pair in base.windows(2) {
        let mut bigram = String::with_capacity(pair[0].len() + 1 + pair[1].len());
        bigram.push_str(&pair[0]);
        bigram.push('_');
        bigram.push_str(&pair[1]);
        out.push(bigram);
    }
    out
}

/// Tokenize a search query and append curated bilingual/technical synonym expansions
/// without duplicating tokens already present.
///
/// Base tokens are deduplicated in encounter order and the combined output is strictly
/// bounded by `MAX_EXPANDED_QUERY_TOKENS` (with at most `MAX_QUERY_EXPANSION_ADDITIONS`
/// added synonyms) so adversarial or repetitive queries cannot blow up retrieval fanout.
pub fn expand_query_tokens(query: &str) -> Vec<String> {
    let raw_tokens = tokenize(query);
    if raw_tokens.is_empty() {
        return raw_tokens;
    }

    let cap = raw_tokens.len().min(MAX_EXPANDED_QUERY_TOKENS);
    let mut seen: HashSet<String> = HashSet::with_capacity(cap);
    let mut tokens: Vec<String> = Vec::with_capacity(cap);
    for tok in raw_tokens {
        if seen.insert(tok.clone()) {
            tokens.push(tok);
            if tokens.len() >= MAX_EXPANDED_QUERY_TOKENS {
                break;
            }
        }
    }

    let mut additions: Vec<&'static str> = Vec::new();
    let max_additions = MAX_QUERY_EXPANSION_ADDITIONS
        .min(MAX_EXPANDED_QUERY_TOKENS.saturating_sub(tokens.len()));

    if max_additions > 0 {
        let base: HashSet<&str> = tokens.iter().map(String::as_str).collect();
        let mut added: HashSet<&str> = base.clone();

        'groups: for group in BILINGUAL_EXPANSIONS {
            let matched = group.triggers.iter().any(|&t| base.contains(t))
                || group
                    .co_triggers
                    .iter()
                    .any(|&(a, b)| base.contains(a) && base.contains(b));

            if matched {
                for &expansion in group.expansions {
                    if added.insert(expansion) {
                        additions.push(expansion);
                        if additions.len() >= max_additions {
                            break 'groups;
                        }
                    }
                }
            }
        }
    }

    tokens.extend(additions.into_iter().map(String::from));
    tokens
}

/// Compute term frequencies for a slice of tokens.
pub fn term_frequencies(tokens: &[String]) -> HashMap<String, usize> {
    let mut freqs = HashMap::with_capacity(tokens.len());
    for token in tokens {
        *freqs.entry(token.clone()).or_insert(0) += 1;
    }
    freqs
}

/// Normalize a token for subword n-gram operations: trim outer whitespace, apply
/// Unicode NFC (including Thai Sara Am composition) and lowercasing, and cap the
/// resulting Unicode scalar values at `MAX_SUBWORD_CHARS`.
fn normalize_subword_chars(token: &str) -> Vec<char> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    if trimmed.is_ascii() {
        return trimmed
            .as_bytes()
            .iter()
            .take(MAX_SUBWORD_CHARS)
            .map(|b| char::from(b.to_ascii_lowercase()))
            .collect();
    }

    // Bound raw input before NFC so adversarial tokens cannot trigger unbounded work,
    // while leaving headroom for NFD decomposition and combining marks to compose.
    let bounded = trimmed
        .char_indices()
        .nth(MAX_SUBWORD_CHARS * 4)
        .map_or(trimmed, |(byte_idx, _)| &trimmed[..byte_idx]);
    let normalized = normalize_text(bounded);
    let mut chars = Vec::with_capacity(normalized.len().min(MAX_SUBWORD_CHARS));
    for ch in normalized.chars() {
        for lower in ch.to_lowercase() {
            if chars.len() >= MAX_SUBWORD_CHARS {
                return chars;
            }
            chars.push(lower);
        }
    }
    chars
}

/// Extract sorted, deduplicated Unicode scalar 3-grams from a slice of at least 3 chars.
fn unique_trigrams(chars: &[char]) -> Vec<[char; 3]> {
    let mut grams: Vec<[char; 3]> = chars.windows(3).map(|w| [w[0], w[1], w[2]]).collect();
    grams.sort_unstable();
    grams.dedup();
    grams
}

/// Extracts unique Unicode scalar `n`-grams (clamped `n` to `1..=6`) from a
/// lowercased NFC-normalized token, returning the whole token when shorter than `n`.
pub fn char_ngrams(token: &str, n: usize) -> Vec<String> {
    let n = n.clamp(1, 6);
    let chars = normalize_subword_chars(token);
    if chars.is_empty() {
        return Vec::new();
    }
    if chars.len() <= n {
        let byte_len: usize = chars.iter().copied().map(char::len_utf8).sum();
        let mut whole = String::with_capacity(byte_len);
        whole.extend(chars);
        return vec![whole];
    }

    let window_count = chars.len() - n + 1;
    let mut seen: HashSet<&[char]> = HashSet::with_capacity(window_count);
    let mut out = Vec::with_capacity(window_count);
    for window in chars.windows(n) {
        if seen.insert(window) {
            let byte_len: usize = window.iter().copied().map(char::len_utf8).sum();
            let mut gram = String::with_capacity(byte_len);
            gram.extend(window);
            out.push(gram);
        }
    }
    out
}

/// Computes Dice coefficient similarity in `[0.0, 1.0]` between two tokens using
/// lowercased NFC character 3-grams (returning `1.0` for exact case-folded match
/// and `0.0` if either token is empty).
pub fn token_subword_similarity(a: &str, b: &str) -> f64 {
    let a_trim = a.trim();
    let b_trim = b.trim();
    if a_trim.is_empty() || b_trim.is_empty() {
        return 0.0;
    }

    if a_trim.is_ascii() && b_trim.is_ascii() {
        let a_cap = &a_trim.as_bytes()[..a_trim.len().min(MAX_SUBWORD_CHARS)];
        let b_cap = &b_trim.as_bytes()[..b_trim.len().min(MAX_SUBWORD_CHARS)];
        if a_cap.eq_ignore_ascii_case(b_cap) {
            return 1.0;
        }
    }

    let chars_a = normalize_subword_chars(a_trim);
    let chars_b = normalize_subword_chars(b_trim);
    if chars_a.is_empty() || chars_b.is_empty() {
        return 0.0;
    }
    if chars_a == chars_b {
        return 1.0;
    }
    if chars_a.len() < 3 || chars_b.len() < 3 {
        return 0.0;
    }

    let grams_a = unique_trigrams(&chars_a);
    let grams_b = unique_trigrams(&chars_b);

    let mut i = 0;
    let mut j = 0;
    let mut intersection: u32 = 0;
    while i < grams_a.len() && j < grams_b.len() {
        match grams_a[i].cmp(&grams_b[j]) {
            Ordering::Equal => {
                intersection += 1;
                i += 1;
                j += 1;
            }
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
        }
    }

    let denom = u32::try_from(grams_a.len() + grams_b.len()).unwrap_or(u32::MAX);
    if denom == 0 {
        return 0.0;
    }
    (f64::from(2 * intersection) / f64::from(denom)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stopword_filtering_en_and_th() {
        for sw in [
            "the", "The", "AND", "is", "of", "to", "in", "ของ", "และ", "ที่", "ใน", "เป็น", "ได้",
            "มี", "การ", "ความ", "จาก", "ให้", "กับ", "นี้", "ว่า", "จะ", "ก็",
        ] {
            assert!(is_stopword(sw), "expected stopword: {sw}");
        }

        for keep in ["rust", "BM25", "tokenizer", "ปัญญา", "ค้นหา", "ข้อมูล"] {
            assert!(!is_stopword(keep), "did not expect stopword: {keep}");
        }

        assert!(!is_stopword(""));
        assert!(tokenize("the and is ของ และ ที่ ใน เป็น ได้ มี").is_empty());
    }

    #[test]
    fn code_identifiers_and_paths() {
        assert_eq!(tokenize("camelCase"), vec!["camelcase", "camel", "case"]);
        assert_eq!(tokenize("PascalCase"), vec!["pascalcase", "pascal", "case"]);
        assert_eq!(tokenize("snake_case"), vec!["snake_case", "snake", "case"]);
        assert_eq!(tokenize("kebab-case"), vec!["kebab-case", "kebab", "case"]);
        assert_eq!(
            tokenize("path/to/file.rs"),
            vec!["path/to/file.rs", "path", "file", "rs"]
        );
        assert_eq!(
            tokenize("getHTTPResponse"),
            vec!["gethttpresponse", "get", "http", "response"]
        );
        assert_eq!(tokenize("__init__"), vec!["__init__", "init"]);
        assert_eq!(tokenize("Rust"), vec!["rust"]);
    }

    #[test]
    fn long_identifier_emits_subtokens_without_whole() {
        let long_id = "very_long_identifier_name_exceeding_forty_eight_characters_limit";
        let tokens = tokenize(long_id);
        assert!(!tokens.contains(&long_id.to_string()));
        assert!(tokens.contains(&"long".to_string()));
        assert!(tokens.contains(&"identifier".to_string()));
        assert!(tokens.contains(&"limit".to_string()));
    }

    #[test]
    fn thai_combining_marks_never_split_and_phrase_matching() {
        let doc = "ระบบค้นหาข้อมูลภาษาไทยสำหรับเอกสารทางเทคนิค";
        let doc_tokens: HashSet<String> = tokenize(doc).into_iter().collect();

        // No emitted token may start with a detached Thai combining mark.
        for tok in &doc_tokens {
            let first = tok.chars().next().expect("non-empty token");
            assert!(
                !is_thai_combining(first),
                "combining mark split off at start of token: {tok:?}"
            );
        }

        // Long run (> 16 chars) should not be emitted whole.
        assert!(!doc_tokens.contains(doc));

        // Substring queries should share multiple n-gram tokens with the unspaced document.
        for query in ["ค้นหา", "ข้อมูล", "ภาษาไทย", "เอกสาร"] {
            let query_tokens = tokenize(query);
            assert!(query_tokens.contains(&query.to_string()));
            let overlap = query_tokens
                .iter()
                .filter(|t| doc_tokens.contains(t.as_str()))
                .count();
            assert!(
                overlap >= 2,
                "expected >= 2 overlapping tokens for query {query:?}, got {overlap}"
            );
        }
    }

    #[test]
    fn thai_nfc_and_invisible_stripping() {
        // Reversed combining mark order (tone mark + below vowel vs below vowel + tone mark)
        // must normalize identically via NFC.
        let a = tokenize("ป\u{0E48}\u{0E38}มกด");
        let b = tokenize("ป\u{0E38}\u{0E48}มกด");
        assert_eq!(a, b);

        // BOM, ZWSP, and BiDi controls must be stripped transparently.
        let dirty = "\u{FEFF}ปัญ\u{200B}ญา\u{200F} \u{202E}Rust\u{202C} cafe\u{0301}";
        let clean = tokenize(dirty);
        assert!(clean.contains(&"ปัญญา".to_string()));
        assert!(clean.contains(&"rust".to_string()));
        assert!(clean.contains(&"caf\u{00E9}".to_string()));
    }

    #[test]
    fn mixed_thai_english_and_code_query() {
        let tokens = tokenize("ค้นหาฟังก์ชัน parseConfig ใน src/rag/tokenizer.rs ด้วย Rust!");
        assert!(tokens.contains(&"ค้นหา".to_string()) || tokens.contains(&"ค้น".to_string()));
        assert!(tokens.contains(&"parseconfig".to_string()));
        assert!(tokens.contains(&"parse".to_string()));
        assert!(tokens.contains(&"config".to_string()));
        assert!(tokens.contains(&"src/rag/tokenizer.rs".to_string()));
        assert!(tokens.contains(&"tokenizer".to_string()));
        assert!(tokens.contains(&"rust".to_string()));
        assert!(!tokens.contains(&"ใน".to_string()));
    }

    #[test]
    fn cjk_bigrams() {
        let tokens = tokenize("搜索引擎");
        assert_eq!(tokens, vec!["搜索", "索引", "引擎"]);
        assert_eq!(tokenize("中"), vec!["中"]);
    }

    #[test]
    fn tokenize_with_ngrams_and_term_frequencies() {
        let ngrams = tokenize_with_ngrams("hybrid search engine");
        assert_eq!(
            ngrams,
            vec![
                "hybrid",
                "search",
                "engine",
                "hybrid_search",
                "search_engine"
            ]
        );
        assert_eq!(tokenize_with_ngrams("rust"), vec!["rust"]);
        assert!(tokenize_with_ngrams("the and").is_empty());

        let toks = tokenize("rust search rust engine rust");
        let tf = term_frequencies(&toks);
        assert_eq!(tf.get("rust"), Some(&3));
        assert_eq!(tf.get("search"), Some(&1));
        assert_eq!(tf.get("engine"), Some(&1));
    }

    #[test]
    fn thai_compound_lexicon_extraction_in_unspaced_sentences() {
        let sentence = "ระบบค้นหากราฟความรู้ภาษาไทย";
        let tokens = tokenize(sentence);
        let token_set: HashSet<&str> = tokens.iter().map(String::as_str).collect();

        for expected in ["ระบบค้นหา", "ค้นหา", "กราฟความรู้", "ความรู้", "ภาษาไทย"] {
            assert!(
                token_set.contains(expected),
                "expected Thai compound keyword {expected:?} in {tokens:?}"
            );
        }

        // Grapheme cluster n-grams remain emitted alongside lexicon keywords.
        assert!(tokens.len() > 5);
        for tok in &tokens {
            let first = tok.chars().next().expect("non-empty token");
            assert!(
                !is_thai_combining(first),
                "combining mark split off at start of token: {tok:?}"
            );
        }

        let tech_sentence =
            "สถาปัตยกรรมฐานข้อมูลและปัญญาประดิษฐ์สำหรับเซิร์ฟเวอร์การ์ดจอหน่วยความจำ";
        let tech_set: HashSet<String> = tokenize(tech_sentence).into_iter().collect();
        for expected in [
            "สถาปัตยกรรม",
            "ฐานข้อมูล",
            "ปัญญาประดิษฐ์",
            "เซิร์ฟเวอร์",
            "การ์ดจอ",
            "หน่วยความจำ",
            "ความจำ",
        ] {
            assert!(
                tech_set.contains(expected),
                "expected Thai tech keyword {expected:?}"
            );
        }

        // A short run that equals a lexicon entry is emitted once, not duplicated.
        let single = tokenize("ภาษาไทย");
        assert_eq!(
            single.iter().filter(|t| t.as_str() == "ภาษาไทย").count(),
            1
        );

        // Lexicon matching must not split a trailing consonant from a combining mark.
        assert!(!contains_thai_lexicon_term("บริบทั", "บริบท"));
    }

    #[test]
    fn bilingual_expand_query_tokens() {
        let graphrag = expand_query_tokens("graphrag");
        let graphrag_set: HashSet<&str> = graphrag.iter().map(String::as_str).collect();
        assert_eq!(graphrag.len(), graphrag_set.len());
        for expected in ["graphrag", "knowledge", "graph", "กราฟความรู้"] {
            assert!(graphrag_set.contains(expected), "missing {expected:?}");
        }

        let kg = expand_query_tokens("knowledge graph");
        assert!(kg.iter().any(|t| t == "graphrag"));
        assert!(kg.iter().any(|t| t == "กราฟความรู้"));

        for ft_query in ["finetune", "fine-tune", "การเทรน"] {
            let expanded = expand_query_tokens(ft_query);
            let set: HashSet<&str> = expanded.iter().map(String::as_str).collect();
            for expected in ["finetune", "fine-tune", "lora", "เทรน"] {
                assert!(
                    set.contains(expected),
                    "query {ft_query:?} missing {expected:?}"
                );
            }
        }

        let rag = expand_query_tokens("rag");
        assert!(rag.iter().any(|t| t == "retrieval"));
        assert!(rag.iter().any(|t| t == "ค้นหา"));

        let mem_en = expand_query_tokens("memory");
        assert!(mem_en.iter().any(|t| t == "brain"));
        assert!(mem_en.iter().any(|t| t == "ความจำ"));

        let mem_th = expand_query_tokens("ความจำ");
        assert!(mem_th.iter().any(|t| t == "memory"));
        assert!(mem_th.iter().any(|t| t == "brain"));

        let serve = expand_query_tokens("serving");
        assert!(serve.iter().any(|t| t == "deploy"));
        assert!(serve.iter().any(|t| t == "inference"));
        assert!(serve.iter().any(|t| t == "vllm"));

        assert!(expand_query_tokens("thai").iter().any(|t| t == "ภาษาไทย"));
        assert!(expand_query_tokens("ภาษาไทย").iter().any(|t| t == "thai"));

        // Unspaced Thai query expands to English technical terms.
        let unspaced = expand_query_tokens("ระบบค้นหากราฟความรู้ภาษาไทย");
        let unspaced_set: HashSet<&str> = unspaced.iter().map(String::as_str).collect();
        for expected in ["rag", "retrieval", "graphrag", "knowledge", "graph", "thai"] {
            assert!(
                unspaced_set.contains(expected),
                "unspaced Thai query missing {expected:?}"
            );
        }

        // Already-present tokens are never duplicated by expansion.
        let dedup = expand_query_tokens("rag retrieval ค้นหา");
        let dedup_set: HashSet<&str> = dedup.iter().map(String::as_str).collect();
        assert_eq!(dedup.len(), dedup_set.len());

        // Empty or stopword-only queries stay empty.
        assert!(expand_query_tokens("").is_empty());
        assert!(expand_query_tokens("the and ของ และ").is_empty());
    }

    #[test]
    fn tech_tokens_with_symbols_preserved() {
        let cpp = tokenize("C++ TensorRT kernel");
        assert!(cpp.contains(&"c++".to_string()), "got {cpp:?}");
        assert!(cpp.contains(&"tensorrt".to_string()), "got {cpp:?}");
        assert!(cpp.contains(&"kernel".to_string()), "got {cpp:?}");
        assert!(!cpp.contains(&"c".to_string()), "should not drop ++ into 'c': {cpp:?}");

        let dotnet = tokenize("C# and F# on .NET 8 with g++");
        for expected in ["c#", "f#", ".net", "8", "g++"] {
            assert!(
                dotnet.contains(&expected.to_string()),
                "missing {expected:?} in {dotnet:?}"
            );
        }
        assert!(!dotnet.contains(&"c".to_string()));
        assert!(!dotnet.contains(&"f".to_string()));

        // Surrounded by punctuation and slashes.
        let punct = tokenize("(C++), C++/CUDA, .NET.");
        assert!(punct.contains(&"c++".to_string()), "got {punct:?}");
        assert!(punct.contains(&"cuda".to_string()), "got {punct:?}");
        assert!(punct.contains(&".net".to_string()), "got {punct:?}");

        // Version suffix on C++ still preserves `c++`.
        let cpp20 = tokenize("C++20");
        assert_eq!(cpp20, vec!["c++", "20"]);

        // Boundary safety: `.network`, `example.net`, and `c+++` must not mis-split.
        let network = tokenize(".network");
        assert_eq!(network, vec!["network"]);
        let domain = tokenize("example.net");
        assert_eq!(domain, vec!["example.net", "example", "net"]);
        assert!(!tokenize("c+++").contains(&"c++".to_string()));

        // Mixed Thai + special tech tokens.
        let mixed = tokenize("เขียนC++บน.NET");
        assert!(mixed.contains(&"c++".to_string()), "got {mixed:?}");
        assert!(mixed.contains(&".net".to_string()), "got {mixed:?}");
    }

    #[test]
    fn stem_english_token_rules_and_protections() {
        // Common plural, verb, and nominalization forms.
        let cases = [
            ("queries", "query"),
            ("libraries", "library"),
            ("dependencies", "dependency"),
            ("quantizing", "quantize"),
            ("quantized", "quantize"),
            ("quantization", "quantize"),
            ("quantizations", "quantize"),
            ("tokenization", "tokenize"),
            ("benchmarks", "benchmark"),
            ("benchmarking", "benchmark"),
            ("benchmarked", "benchmark"),
            ("running", "run"),
            ("logging", "log"),
            ("mapped", "map"),
            ("parsing", "parse"),
            ("serving", "serve"),
            ("evaluating", "evaluate"),
            ("evaluation", "evaluate"),
            ("configuration", "configure"),
            ("execution", "execute"),
            ("detection", "detect"),
            ("queried", "query"),
            ("indexes", "index"),
            ("batches", "batch"),
            ("processes", "process"),
            ("caches", "cache"),
            ("models", "model"),
            ("functions", "function"),
        ];
        for (input, expected) in cases {
            assert_eq!(
                stem_english_token(input),
                expected,
                "unexpected stem for {input:?}"
            );
        }

        // Protected technical terms, irregular words, short words, code identifiers, and non-ASCII.
        for untouched in [
            "embeddings",
            "embedding",
            "weights",
            "redis",
            "postgres",
            "vllm",
            "sglang",
            "kubernetes",
            "windows",
            "analytics",
            "status",
            "process",
            "speed",
            "proceed",
            "function",
            "attention",
            "string",
            "rust",
            "cats",
            "snake_case",
            "src/rag/tokenizer.rs",
            "kebab-case",
            "c++",
            ".net",
            "ภาษาไทย",
        ] {
            assert_eq!(
                stem_english_token(untouched),
                untouched,
                "expected {untouched:?} to remain unchanged"
            );
        }
    }

    #[test]
    fn tokenize_normalized_recall_and_compatibility() {
        // `tokenize` itself remains 100% backward compatible.
        assert_eq!(
            tokenize("quantizing benchmarks"),
            vec!["quantizing", "benchmarks"]
        );

        let doc = tokenize_normalized("quantizing models for benchmarks");
        for expected in [
            "quantizing",
            "models",
            "benchmarks",
            "quantize",
            "model",
            "benchmark",
        ] {
            assert!(doc.contains(&expected.to_string()), "missing {expected:?} in {doc:?}");
        }

        let query = tokenize_normalized("quantize benchmark");
        assert_eq!(query, vec!["quantize", "benchmark"]);
        assert!(query.iter().all(|q| doc.contains(q)));

        // Already-present base forms are not duplicated.
        let dedup = tokenize_normalized("quantize and quantizing");
        assert_eq!(dedup.iter().filter(|t| t.as_str() == "quantize").count(), 1);

        // Protected tech terms, code paths, and symbol tokens stay intact.
        let protected =
            tokenize_normalized("C++ embeddings weights redis postgres vllm sglang src/rag/tokenizer.rs");
        for expected in [
            "c++",
            "embeddings",
            "weights",
            "redis",
            "postgres",
            "vllm",
            "sglang",
            "src/rag/tokenizer.rs",
        ] {
            assert!(
                protected.contains(&expected.to_string()),
                "missing {expected:?} in {protected:?}"
            );
        }

        assert!(tokenize_normalized("").is_empty());
        assert!(tokenize_normalized("the and ของ และ").is_empty());
    }

    #[test]
    fn zwsp_and_invisible_chars_thai_english_equivalence() {
        let clean_th = tokenize("ระบบค้นหาข้อมูลภาษาไทย");
        let dirty_th = tokenize("ระบบ\u{200B}ค้น\u{200C}หา\u{200D}ข้อมูล\u{00AD}ภาษา\u{FEFF}ไทย");
        assert_eq!(dirty_th, clean_th);

        // Invisible characters between Thai base consonant and combining marks.
        assert_eq!(tokenize("ป\u{200B}\u{0E38}\u{200C}\u{0E48}มกด"), tokenize("ปุ่มกด"));

        // English words, camelCase identifiers, paths, and special tech tokens.
        let clean_en = tokenize("tokenizer parseConfig src/rag/tokenizer.rs C++ .NET");
        let dirty_en = tokenize(
            "\u{FEFF}tok\u{200B}en\u{200C}iz\u{200D}er\u{00AD} parse\u{200B}Config src/rag/tok\u{200B}enizer.rs C+\u{200B}+ .\u{00AD}NET",
        );
        assert_eq!(dirty_en, clean_en);

        // Stopwords containing hidden invisibles are still filtered.
        assert!(tokenize("t\u{200B}he ของ\u{200C} และ\u{00AD}").is_empty());

        // Bilingual query expansion behaves identically with ZWSP injected.
        assert_eq!(
            expand_query_tokens("กราฟ\u{200B}ความ\u{200D}รู้"),
            expand_query_tokens("กราฟความรู้")
        );
    }

    #[test]
    fn thai_nfd_sara_am_matches_nfc_composed() {
        // Basic decomposed Sara Am (`\u{0E4D}\u{0E32}`) equals composed (`\u{0E33}`).
        assert_eq!(tokenize("ท\u{0E4D}\u{0E32}"), tokenize("ทำ"));
        assert_eq!(
            tokenize("ค\u{0E4D}\u{0E32}สั่งความจ\u{0E4D}\u{0E32}ส\u{0E4D}\u{0E32}หรับ"),
            tokenize("คำสั่งความจำสำหรับ")
        );

        // Thai lexicon extraction still matches decomposed Sara Am terms.
        let lexicon_tokens = tokenize("หน่วยความจ\u{0E4D}\u{0E32}และค\u{0E4D}\u{0E32}สั่ง");
        for expected in ["หน่วยความจำ", "ความจำ", "คำสั่ง"] {
            assert!(
                lexicon_tokens.contains(&expected.to_string()),
                "missing {expected:?} in {lexicon_tokens:?}"
            );
        }

        // Decomposed Sara Am with tone marks (both ordering variants) equals composed `น้ำ`.
        let composed = tokenize("น้ำ");
        assert_eq!(composed, vec!["น้ำ"]);
        assert_eq!(tokenize("น\u{0E49}\u{0E4D}\u{0E32}"), composed);
        assert_eq!(tokenize("น\u{0E4D}\u{0E49}\u{0E32}"), composed);
        assert_eq!(
            thai_grapheme_clusters(&"น้ำ".chars().collect::<Vec<_>>()),
            vec!["น้ำ"]
        );
        assert_eq!(tokenize("น้ำใส"), vec!["น้ำใส", "น้ำใ", "ใส"]);

        // Invisible character between Nikhahit and Sara Aa still normalizes cleanly.
        assert_eq!(tokenize("ความจ\u{0E4D}\u{200B}\u{0E32}"), tokenize("ความจำ"));

        // Bilingual expansion treats decomposed and composed Sara Am identically.
        assert_eq!(
            expand_query_tokens("ความจ\u{0E4D}\u{0E32}"),
            expand_query_tokens("ความจำ")
        );

        // Standalone Nikhahit not followed by Sara Aa is not rewritten into Sara Am.
        let nikhahit_only = tokenize("ก\u{0E4D}ข");
        assert!(!nikhahit_only.iter().any(|t| t.contains('\u{0E33}')));
    }

    #[test]
    fn huge_unbroken_tokens_and_stacked_combining_marks_bounded_and_fast() {
        use std::time::{Duration, Instant};

        let base64_100k = "AbCdEfGh01234567".repeat(6_400); // 102,400 bytes
        let stacked_5k = "\u{0E48}".repeat(5_000);
        let combined_adversarial = format!("prefix {base64_100k} ก{stacked_5k} suffix");

        let started = Instant::now();
        let tokens = tokenize(&combined_adversarial);
        let elapsed = started.elapsed();

        assert!(
            elapsed < Duration::from_millis(250),
            "adversarial tokenization took too long: {elapsed:?}"
        );
        assert!(
            tokens.len() <= MAX_TOKENS_PER_INPUT,
            "token output exceeded bound: {}",
            tokens.len()
        );
        assert!(tokens.contains(&"prefix".to_string()));
        assert!(tokens.contains(&"suffix".to_string()));
        for tok in &tokens {
            assert!(
                tok.chars().count() <= MAX_LATIN_WHOLE_CHARS,
                "unbounded token emitted: len={}",
                tok.chars().count()
            );
            let first = tok.chars().next().expect("non-empty token");
            assert!(
                !is_thai_combining(first),
                "combining mark emitted at start of token: {tok:?}"
            );
        }

        // Alternating Thai combining marks + ZWSP-interleaved combining marks stay fast and bounded.
        let alternating = format!("ป{}", "\u{0E48}\u{0E38}".repeat(2_500));
        let zwsp_stacked = format!("ก{}", "\u{0E48}\u{200B}".repeat(2_500));
        let start_marks = Instant::now();
        let alt_tokens = tokenize(&alternating);
        let zwsp_tokens = tokenize(&zwsp_stacked);
        let marks_elapsed = start_marks.elapsed();
        assert!(
            marks_elapsed < Duration::from_millis(50),
            "stacked combining marks took too long: {marks_elapsed:?}"
        );
        assert_eq!(alt_tokens.len(), 1);
        assert!(alt_tokens[0].chars().count() <= 1 + MAX_THAI_COMBINING_PER_CLUSTER);
        assert_eq!(zwsp_tokens.len(), 1);
        assert!(zwsp_tokens[0].chars().count() <= 1 + MAX_THAI_COMBINING_PER_CLUSTER);

        // Orphan combining marks with no base consonant emit no tokens.
        assert!(tokenize(&stacked_5k).is_empty());

        // Huge unbroken Thai run caps grapheme n-gram generation cleanly.
        let huge_thai = "ระบบค้นหาข้อมูล".repeat(1_000);
        let thai_start = Instant::now();
        let thai_tokens = tokenize(&huge_thai);
        let thai_elapsed = thai_start.elapsed();
        assert!(
            thai_elapsed < Duration::from_millis(50),
            "huge Thai run took too long: {thai_elapsed:?}"
        );
        assert!(!thai_tokens.is_empty());
        assert!(thai_tokens.len() <= MAX_THAI_CLUSTERS_PER_RUN * 2 + THAI_TECH_LEXICON.len());
    }

    #[test]
    fn expand_query_tokens_is_strictly_bounded() {
        // Adversarial repeated trigger keyword deduplicates instead of blowing up fanout.
        let repeated = "rag ".repeat(500);
        let expanded_repeated = expand_query_tokens(&repeated);
        let unique_repeated: HashSet<&str> = expanded_repeated.iter().map(String::as_str).collect();
        assert_eq!(expanded_repeated.len(), unique_repeated.len());
        assert!(expanded_repeated.len() <= 16);
        assert!(expanded_repeated.contains(&"rag".to_string()));
        assert!(expanded_repeated.contains(&"retrieval".to_string()));

        // Triggering all bilingual groups repeatedly caps synonym expansion fanout.
        let all_triggers = "graphrag finetune rag memory serving thai ai database dataset gpu eval embedding security performance architecture document agent bug context summary decision ".repeat(20);
        let expanded_all = expand_query_tokens(&all_triggers);
        let unique_all: HashSet<&str> = expanded_all.iter().map(String::as_str).collect();
        assert_eq!(expanded_all.len(), unique_all.len());
        assert!(
            expanded_all.len() <= MAX_EXPANDED_QUERY_TOKENS,
            "expanded query exceeded cap: {}",
            expanded_all.len()
        );
        assert!(
            expanded_all.len() <= 21 + MAX_QUERY_EXPANSION_ADDITIONS,
            "synonym additions exceeded fanout cap: {}",
            expanded_all.len()
        );

        // Many distinct query terms are bounded at MAX_EXPANDED_QUERY_TOKENS.
        let many_terms = (0..500)
            .map(|i| format!("term{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let expanded_many = expand_query_tokens(&many_terms);
        assert_eq!(expanded_many.len(), MAX_EXPANDED_QUERY_TOKENS);
    }

    #[test]
    fn test_char_ngrams_ascii_thai_and_short_tokens() {
        // ASCII lowercasing, deterministic encounter order, and deduplication.
        assert_eq!(char_ngrams("Banana", 2), ["ba", "an", "na"]);
        assert_eq!(char_ngrams("Rust", 3), ["rus", "ust"]);

        // Clamping n to 1..=6.
        assert_eq!(char_ngrams("Rust", 0), ["r", "u", "s", "t"]);
        assert_eq!(
            char_ngrams("abcdefgh", 10),
            ["abcdef", "bcdefg", "cdefgh"]
        );

        // Short tokens (< n) return the whole normalized token.
        assert_eq!(char_ngrams("AI", 3), ["ai"]);
        assert_eq!(char_ngrams("ก้", 3), ["ก้"]);
        assert!(char_ngrams("", 3).is_empty());
        assert!(char_ngrams("   ", 3).is_empty());

        // Thai combining marks and NFC normalization (including NFD accents and Sara Am).
        assert_eq!(
            char_ngrams("ฐานข้อมูล", 3),
            ["ฐาน", "านข", "นข้", "ข้อ", "้อม", "อมู", "มูล"]
        );
        assert_eq!(char_ngrams("Cafe\u{0301}", 3), char_ngrams("café", 3));
        assert_eq!(char_ngrams("ค\u{0E4D}\u{0E32}", 3), ["คำ"]);

        // Adversarial long token is capped to MAX_SUBWORD_CHARS scalars.
        let long_unique: String = (0x4E00_u32..0x4E00 + 200)
            .filter_map(char::from_u32)
            .collect();
        let capped_grams = char_ngrams(&long_unique, 3);
        assert_eq!(capped_grams.len(), MAX_SUBWORD_CHARS - 2);
    }

    #[test]
    fn test_token_subword_similarity_exact_and_morphology() {
        assert_eq!(
            token_subword_similarity("authentication", "authentication").to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            token_subword_similarity("Authentication", "AUTHENTICATION").to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            token_subword_similarity("AI", "ai").to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            token_subword_similarity("Café", "cafe\u{0301}").to_bits(),
            1.0_f64.to_bits()
        );

        let sim = token_subword_similarity("authentication", "authenticate");
        assert!(
            sim > 0.65 && sim < 1.0,
            "expected morphological similarity in (0.65, 1.0), got {sim}"
        );
        assert_eq!(
            sim.to_bits(),
            token_subword_similarity("authenticate", "authentication").to_bits()
        );
    }

    #[test]
    fn test_token_subword_similarity_thai_compounds() {
        assert_eq!(
            token_subword_similarity("ฐานข้อมูล", "ฐานข้อมูล").to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            token_subword_similarity("คำ", "ค\u{0E4D}\u{0E32}").to_bits(),
            1.0_f64.to_bits()
        );

        let sim = token_subword_similarity("ฐานข้อมูล", "จัดการฐานข้อมูล");
        assert!(
            sim > 0.5 && sim < 1.0,
            "expected Thai compound similarity in (0.5, 1.0), got {sim}"
        );
        assert_eq!(
            sim.to_bits(),
            token_subword_similarity("จัดการฐานข้อมูล", "ฐานข้อมูล").to_bits()
        );

        let tone_sim = token_subword_similarity("ข้อมูล", "ข้อมูลสำคัญ");
        assert!(
            tone_sim > 0.4 && tone_sim <= 1.0,
            "expected Thai combining-mark overlap > 0.4, got {tone_sim}"
        );
    }

    #[test]
    fn test_token_subword_similarity_empty_and_disjoint() {
        assert_eq!(
            token_subword_similarity("", "").to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            token_subword_similarity("", "rust").to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            token_subword_similarity("ฐานข้อมูล", "").to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            token_subword_similarity("   ", "   ").to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            token_subword_similarity("\u{200B}", "\u{200B}").to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            token_subword_similarity("postgres", "kubernetes").to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            token_subword_similarity("rust", "ฐานข้อมูล").to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            token_subword_similarity("ai", "ml").to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            token_subword_similarity("ai", "air").to_bits(),
            0.0_f64.to_bits()
        );
    }

    #[test]
    fn test_tokenizer_and_char_ngrams_64kb_thai_zwsp_combining_marks_bounded() {
        use std::time::{Duration, Instant};

        let prefix = "👨\u{200D}👩\u{200D}👧\u{200D}👦👩\u{200D}💻";
        let suffix = "👨\u{200D}👩\u{200D}👧\u{200D}👦";
        let thai_chunk = concat!(
            "ระบบ\u{200B}ค้นหา\u{202E}ข้อมูล\u{202C}",
            "คำสั่งความจ\u{0E4D}\u{0E32}น้ำน\u{0E4D}\u{0E49}\u{0E32}",
            "ป\u{0E48}\u{0E38}\u{0E49}\u{0E31}\u{0E48}\u{0E49}มกด",
            "\u{200F}\u{2066}ภาษาไทย\u{2069}",
        );

        let target_bytes = 64 * 1024;
        let repeats = target_bytes / thai_chunk.len() + 1;
        let mut payload =
            String::with_capacity(prefix.len() + thai_chunk.len() * repeats + suffix.len());
        payload.push_str(prefix);
        for _ in 0..repeats {
            payload.push_str(thai_chunk);
        }
        payload.push_str(suffix);
        assert!(payload.len() >= target_bytes);

        let tok_start = Instant::now();
        let tokens = tokenize(&payload);
        let tok_elapsed = tok_start.elapsed();

        assert!(
            tok_elapsed < Duration::from_millis(500),
            "64KB adversarial tokenize took too long: {tok_elapsed:?}"
        );
        assert!(!tokens.is_empty());
        assert!(
            tokens.len() <= MAX_TOKENS_PER_INPUT,
            "tokenize output exceeded global bound: {}",
            tokens.len()
        );
        assert!(
            tokens.len() <= MAX_THAI_CLUSTERS_PER_RUN * 2 + THAI_TECH_LEXICON.len(),
            "continuous Thai run exceeded per-run bound: {}",
            tokens.len()
        );

        for expected in ["ระบบค้นหา", "ข้อมูล", "คำสั่ง", "ความจำ", "ภาษาไทย"] {
            assert!(
                tokens.iter().any(|tok| tok == expected),
                "expected normalized Thai lexicon token {expected:?} in output"
            );
        }

        let max_thai_tok_chars =
            MAX_THAI_WHOLE_CHARS.max(3 * (1 + MAX_THAI_COMBINING_PER_CLUSTER));
        for tok in &tokens {
            assert!(!tok.is_empty());
            assert!(
                std::str::from_utf8(tok.as_bytes()).is_ok(),
                "invalid UTF-8 in token"
            );
            assert!(
                !tok.chars().any(is_invisible),
                "invisible control leaked into token: {tok:?}"
            );
            let first = tok.chars().next().expect("non-empty token");
            assert!(
                !is_thai_combining(first),
                "combining mark detached at start of token: {tok:?}"
            );
            assert!(
                tok.chars().count() <= max_thai_tok_chars,
                "unbounded Thai token length: {}",
                tok.chars().count()
            );
        }

        for n in [2, 3, 6] {
            let ngram_start = Instant::now();
            let grams = char_ngrams(&payload, n);
            let ngram_elapsed = ngram_start.elapsed();

            assert!(
                ngram_elapsed < Duration::from_millis(100),
                "64KB adversarial char_ngrams(n={n}) took too long: {ngram_elapsed:?}"
            );
            assert!(!grams.is_empty());
            assert!(
                grams.len() <= MAX_SUBWORD_CHARS - n + 1,
                "char_ngrams(n={n}) output exceeded bound: {}",
                grams.len()
            );

            for gram in &grams {
                assert!(!gram.is_empty());
                assert!(
                    std::str::from_utf8(gram.as_bytes()).is_ok(),
                    "invalid UTF-8 in char n-gram"
                );
                assert!(
                    !gram.chars().any(is_invisible),
                    "invisible control leaked into char n-gram: {gram:?}"
                );
                assert_eq!(
                    gram.chars().count(),
                    n,
                    "unexpected char n-gram width for n={n}: {gram:?}"
                );
            }
        }
    }
}
