use crate::brain::types::{PackedContext, RagQueryRequest, RecallQuery};
use crate::config::StorePaths;
use crate::types::SearchHit;
use anyhow::Result;
use rayon::prelude::*;
use serde::Deserialize;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;
use walkdir::WalkDir;

const SNIPPET_BEFORE_CHARS: usize = 80;
const SNIPPET_AFTER_CHARS: usize = 200;
const MAX_UNIFIED_SEARCH_LIMIT: usize = 100;
const IGNORABLE_ZWSP: [char; 2] = ['\u{200B}', '\u{FEFF}'];

#[inline]
fn is_ignorable_zwsp(ch: char) -> bool {
    IGNORABLE_ZWSP.contains(&ch)
}

/// Normalize text for case-insensitive matching while stripping invisible Thai
/// zero-width spaces (`\u{200B}`) and zero-width no-break space / BOM (`\u{FEFF}`).
fn normalize_for_match(text: &str) -> String {
    if text.contains(IGNORABLE_ZWSP) {
        let stripped: String = text.chars().filter(|&ch| !is_ignorable_zwsp(ch)).collect();
        stripped.to_lowercase()
    } else {
        text.to_lowercase()
    }
}

#[derive(Debug)]
struct SessionFile {
    path: PathBuf,
    dir_source: Option<String>,
    file_stem: String,
    mtime_nanos: u128,
}

#[derive(Debug, Deserialize)]
struct RawSearchRecord {
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    session: Option<String>,
    #[serde(default)]
    role: Option<String>,
    text: String,
    #[serde(default)]
    ts: Option<String>,
}

struct ScoredHit {
    hit: SearchHit,
    mtime_nanos: u128,
    line_idx: usize,
}

/// Build a UTF-8 / Thai-safe snippet centered around `match_byte_start`.
///
/// Takes up to `before_chars` Unicode scalar values before the anchor and up to
/// `after_chars` starting from the anchor, then collapses all internal whitespace.
/// Never panics even if `match_byte_start` falls mid-codepoint or past `text.len()`.
pub fn make_utf8_snippet(
    text: &str,
    match_byte_start: usize,
    before_chars: usize,
    after_chars: usize,
) -> String {
    if text.is_empty() {
        return String::new();
    }

    let char_offsets: Vec<usize> = text.char_indices().map(|(byte_idx, _)| byte_idx).collect();
    let total_chars = char_offsets.len();

    let anchor_char = if match_byte_start >= text.len() {
        total_chars
    } else {
        char_offsets
            .partition_point(|&byte_idx| byte_idx <= match_byte_start)
            .saturating_sub(1)
    };

    let start_char = anchor_char.saturating_sub(before_chars);
    let end_char = anchor_char.saturating_add(after_chars).min(total_chars);

    let start_byte = char_offsets.get(start_char).copied().unwrap_or(text.len());
    let end_byte = char_offsets.get(end_char).copied().unwrap_or(text.len());

    text[start_byte..end_byte]
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Search across session `.jsonl` files under `paths.sessions` in parallel.
///
/// Exact case-insensitive phrase matches score `10.0 + frequency_bonus`;
/// multi-token queries also match when every whitespace-separated token appears
/// (`5.0 * coverage`, capped strictly below exact-phrase scores).
/// Results are sorted by score descending, then file mtime descending, and
/// truncated to `limit.max(1)`.
pub fn search_store(
    paths: &StorePaths,
    query: &str,
    source_filter: Option<&str>,
    limit: usize,
) -> Result<Vec<SearchHit>> {
    let normalized_query = normalize_for_match(query);
    let query_lower = normalized_query.trim();
    if query_lower.is_empty() || !paths.sessions.is_dir() {
        return Ok(Vec::new());
    }

    let filter_lower = source_filter
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase);

    let files = collect_session_files(&paths.sessions, filter_lower.as_deref());
    if files.is_empty() {
        return Ok(Vec::new());
    }

    let tokens: Vec<String> = query_lower
        .split_whitespace()
        .map(str::to_string)
        .collect();
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    let normalized_phrase = tokens.join(" ");

    let mut scored_hits: Vec<ScoredHit> = files
        .par_iter()
        .flat_map_iter(|entry| {
            scan_session_file(
                entry,
                query_lower,
                &normalized_phrase,
                &tokens,
                filter_lower.as_deref(),
            )
        })
        .collect();

    scored_hits.sort_by(|a, b| {
        b.hit
            .score
            .total_cmp(&a.hit.score)
            .then_with(|| b.mtime_nanos.cmp(&a.mtime_nanos))
            .then_with(|| a.hit.source.cmp(&b.hit.source))
            .then_with(|| a.hit.session.cmp(&b.hit.session))
            .then_with(|| a.line_idx.cmp(&b.line_idx))
    });
    scored_hits.truncate(limit.max(1));

    Ok(scored_hits.into_iter().map(|s| s.hit).collect())
}

/// Format a search hit into the canonical single-line representation:
/// `[source session ts] role: snippet`.
pub fn format_hit_line(hit: &SearchHit) -> String {
    let ts = hit.ts.as_deref().unwrap_or("");
    format!(
        "[{} {} {}] {}: {}",
        hit.source, hit.session, ts, hit.role, hit.snippet
    )
}

/// Run a unified search across the classic conversation transcript store,
/// Second Brain explicit memories, and Second Brain Hybrid RAG chunks.
///
/// Missing or empty stores degrade gracefully to empty result arrays, and
/// blank or zero-width-only queries short-circuit with zero hits.
pub fn unified_search(
    paths: &StorePaths,
    query: &str,
    limit: usize,
) -> Result<serde_json::Value> {
    let cap = limit.clamp(1, MAX_UNIFIED_SEARCH_LIMIT);
    let normalized = normalize_for_match(query);
    if normalized.trim().is_empty() {
        return Ok(serde_json::json!({
            "query": query,
            "limit": cap,
            "total_hits": 0,
            "sessions": [],
            "memories": [],
            "rag_hits": [],
            "graph_entities": [],
            "packed_context": PackedContext::default(),
        }));
    }

    let sessions = search_store(paths, query, None, cap).unwrap_or_default();

    let recall_req = RecallQuery {
        query: query.to_string(),
        top_k: cap,
        ..RecallQuery::default()
    };
    let memories = crate::brain::memory::recall(paths, &recall_req).unwrap_or_default();

    let rag_req = RagQueryRequest {
        query: query.to_string(),
        top_k: cap,
        ..RagQueryRequest::default()
    };
    let (rag_hits, packed_context) = match crate::rag::query_rag(paths, &rag_req) {
        Ok(resp) => (resp.hits, resp.packed_context),
        Err(_) => (Vec::new(), PackedContext::default()),
    };

    let graph_entities =
        crate::graphrag::search_graph_entities(paths, query, None, cap).unwrap_or_default();

    let total_hits = sessions.len() + memories.len() + rag_hits.len() + graph_entities.len();

    Ok(serde_json::json!({
        "query": query,
        "limit": cap,
        "total_hits": total_hits,
        "sessions": sessions,
        "memories": memories,
        "rag_hits": rag_hits,
        "graph_entities": graph_entities,
        "packed_context": packed_context,
    }))
}

fn collect_session_files(sessions_dir: &Path, filter_lower: Option<&str>) -> Vec<SessionFile> {
    let mut files = Vec::new();
    for entry in WalkDir::new(sessions_dir).into_iter().flatten() {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        let is_jsonl = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));
        if !is_jsonl {
            continue;
        }

        let dir_source = path
            .strip_prefix(sessions_dir)
            .ok()
            .and_then(|rel| {
                let mut comps = rel.components();
                let first = comps.next()?;
                // Only treat the first component as source dir when the file sits inside a subdirectory.
                comps.next()?;
                first.as_os_str().to_str().map(str::to_string)
            });

        if let (Some(filter), Some(dir_src)) = (filter_lower, dir_source.as_deref()) {
            if dir_src.to_lowercase() != filter {
                continue;
            }
        }

        let file_stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();

        let mtime_nanos = fs::metadata(path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());

        files.push(SessionFile {
            path: path.to_path_buf(),
            dir_source,
            file_stem,
            mtime_nanos,
        });
    }
    files
}

fn scan_session_file(
    entry: &SessionFile,
    query_lower: &str,
    normalized_phrase: &str,
    tokens: &[String],
    filter_lower: Option<&str>,
) -> Vec<ScoredHit> {
    let file = match fs::File::open(&entry.path) {
        Ok(f) => f,
        Err(_) => return Vec::new(),
    };

    let mut reader = BufReader::new(file);
    let mut raw_line = Vec::new();
    let mut hits = Vec::new();
    let mut line_idx = 0usize;

    loop {
        raw_line.clear();
        match reader.read_until(b'\n', &mut raw_line) {
            Ok(0) => break,
            Ok(_) => {
                let current_line = line_idx;
                line_idx += 1;

                let lossy = String::from_utf8_lossy(&raw_line);
                // Strip leading UTF-8 BOM(s) so BOM-prefixed JSONL files/lines parse cleanly.
                let trimmed = lossy.trim().trim_start_matches('\u{FEFF}').trim_start();
                if trimmed.is_empty() {
                    continue;
                }

                let record: RawSearchRecord = match serde_json::from_str(trimmed) {
                    Ok(r) => r,
                    Err(_) => continue,
                };

                let source = record
                    .source
                    .filter(|s| !s.is_empty())
                    .or_else(|| entry.dir_source.clone())
                    .unwrap_or_else(|| "unknown".to_string());

                if let Some(filter) = filter_lower {
                    if source.to_lowercase() != filter {
                        continue;
                    }
                }

                if let Some((score, lower_match_pos)) =
                    score_text(&record.text, query_lower, normalized_phrase, tokens)
                {
                    let orig_byte_pos = map_lower_byte_to_orig_byte(&record.text, lower_match_pos);
                    let snippet = make_utf8_snippet(
                        &record.text,
                        orig_byte_pos,
                        SNIPPET_BEFORE_CHARS,
                        SNIPPET_AFTER_CHARS,
                    );
                    let session = record
                        .session
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| entry.file_stem.clone());
                    let role = record
                        .role
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "unknown".to_string());

                    hits.push(ScoredHit {
                        hit: SearchHit {
                            source,
                            session,
                            role,
                            ts: record.ts,
                            snippet,
                            score,
                        },
                        mtime_nanos: entry.mtime_nanos,
                        line_idx: current_line,
                    });
                }
            }
            Err(_) => break,
        }
    }

    hits
}

/// Score `text` against the normalized lowercased query, returning `(score, normalized_byte_match_pos)`.
fn score_text(
    text: &str,
    query_lower: &str,
    normalized_phrase: &str,
    tokens: &[String],
) -> Option<(f64, usize)> {
    if text.is_empty() {
        return None;
    }

    let text_lower = normalize_for_match(text);
    if text_lower.is_empty() {
        return None;
    }

    // 1. Exact phrase match (case-insensitive)
    let phrase_hit = text_lower
        .find(query_lower)
        .map(|pos| (pos, query_lower))
        .or_else(|| {
            if normalized_phrase != query_lower {
                text_lower
                    .find(normalized_phrase)
                    .map(|pos| (pos, normalized_phrase))
            } else {
                None
            }
        });

    if let Some((pos, matched_phrase)) = phrase_hit {
        let count = text_lower.matches(matched_phrase).count().max(1);
        let freq_bonus = (count as f64).min(20.0) * 0.5;
        return Some((10.0 + freq_bonus, pos));
    }

    // 2. Multi-token match: every whitespace-separated token must appear
    if tokens.len() > 1 {
        let mut earliest_pos = usize::MAX;
        let mut total_hits = 0usize;

        for token in tokens {
            let pos = text_lower.find(token.as_str())?;
            if pos < earliest_pos {
                earliest_pos = pos;
            }
            total_hits += text_lower.matches(token.as_str()).count();
        }

        // Coverage >= 1.0 when all tokens appear; capped at 1.8 so score stays strictly < 10.0.
        let coverage = (total_hits as f64 / tokens.len() as f64).min(1.8);
        return Some((5.0 * coverage, earliest_pos));
    }

    None
}

/// Map a byte offset in `normalize_for_match(text)` back to the corresponding char-boundary
/// byte offset in `text`, accounting for both stripped zero-width characters (`\u{200B}`,
/// `\u{FEFF}`) and characters whose lowercase expansion changes byte length.
fn map_lower_byte_to_orig_byte(text: &str, lower_byte_idx: usize) -> usize {
    let mut acc = 0usize;
    for (orig_byte, ch) in text.char_indices() {
        if is_ignorable_zwsp(ch) {
            continue;
        }
        let lower_len: usize = ch.to_lowercase().map(char::len_utf8).sum();
        acc = acc.saturating_add(lower_len);
        if lower_byte_idx < acc {
            return orig_byte;
        }
    }
    text.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use std::time::{Duration, SystemTime};
    use tempfile::tempdir;

    fn write_jsonl(path: &Path, lines: &[&str]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut f = File::create(path).unwrap();
        for line in lines {
            writeln!(f, "{}", line).unwrap();
        }
    }

    #[test]
    fn test_make_utf8_snippet_thai_and_emoji_safety() {
        let text = "สวัสดีครับ   \n\t  ยินดีต้อนรับสู่โรงงานปัญญา 🚀🔥 PanyaForge   ทดสอบ";
        let needle_pos = text.find("โรงงานปัญญา").unwrap();

        // Exact char boundary match
        let s1 = make_utf8_snippet(text, needle_pos, 10, 15);
        assert!(s1.contains("โรงงานปัญญา"));
        assert!(!s1.contains('\n'));
        assert!(!s1.contains("  "));

        // Mid-codepoint byte offsets inside 3-byte Thai char and 4-byte emoji must never panic
        let s2 = make_utf8_snippet(text, needle_pos + 1, 5, 10);
        assert!(s2.contains("โรง"));

        let emoji_pos = text.find('🚀').unwrap();
        let s3 = make_utf8_snippet(text, emoji_pos + 2, 4, 6);
        assert!(s3.contains('🚀'));

        // Out-of-bounds offset and empty string must never panic
        let s4 = make_utf8_snippet(text, text.len() + 999, 5, 10);
        assert_eq!(s4, "ทดสอบ");
        assert_eq!(make_utf8_snippet("", 0, 10, 10), "");
    }

    #[test]
    fn test_search_empty_query_and_missing_store() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Store sessions directory does not exist yet
        assert!(search_store(&paths, "rust", None, 10).unwrap().is_empty());

        // Whitespace-only query
        fs::create_dir_all(&paths.sessions).unwrap();
        assert!(search_store(&paths, "   \t\n ", None, 10)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_search_case_insensitive_and_thai() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        write_jsonl(
            &paths.sessions.join("claude/s1.jsonl"),
            &[
                r#"{"source":"claude","session":"s1","role":"user","text":"ช่วยปรับแต่ง โมเดลภาษาไทย กับ Rust หน่อย","ts":"2026-01-01T00:00:00Z"}"#,
                r#"{"source":"claude","session":"s1","role":"assistant","text":"İstanbul RUST async guide ready","ts":"2026-01-01T00:01:00Z"}"#,
            ],
        );

        let thai_hits = search_store(&paths, "โมเดลภาษาไทย", None, 10).unwrap();
        assert_eq!(thai_hits.len(), 1);
        assert!(thai_hits[0].snippet.contains("โมเดลภาษาไทย"));

        let ci_hits = search_store(&paths, "rust async", None, 10).unwrap();
        assert_eq!(ci_hits.len(), 1);
        assert!(ci_hits[0].snippet.contains("RUST async"));
    }

    #[test]
    fn test_search_multitoken_and_exact_ranking() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        write_jsonl(
            &paths.sessions.join("codex/rank.jsonl"),
            &[
                r#"{"source":"codex","session":"r1","role":"user","text":"rust is fast and supports async io","ts":"2026-01-01T00:00:00Z"}"#,
                r#"{"source":"codex","session":"r2","role":"user","text":"learning rust async patterns today","ts":"2026-01-01T00:01:00Z"}"#,
                r#"{"source":"codex","session":"r3","role":"user","text":"rust async with more rust async examples","ts":"2026-01-01T00:02:00Z"}"#,
                r#"{"source":"codex","session":"r4","role":"user","text":"rust without the other keyword","ts":"2026-01-01T00:03:00Z"}"#,
            ],
        );

        let hits = search_store(&paths, "rust async", None, 10).unwrap();
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].session, "r3"); // 2x exact phrase
        assert_eq!(hits[1].session, "r2"); // 1x exact phrase
        assert_eq!(hits[2].session, "r1"); // multi-token match
        assert!(hits[0].score > hits[1].score);
        assert!(hits[1].score >= 10.0);
        assert!(hits[2].score >= 5.0 && hits[2].score < 10.0);
    }

    #[test]
    fn test_search_source_filter_and_mtime_tiebreak() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let old_path = paths.sessions.join("claude/older.jsonl");
        let new_path = paths.sessions.join("claude/newer.jsonl");
        let other_path = paths.sessions.join("codex/other.jsonl");

        write_jsonl(
            &old_path,
            &[r#"{"source":"claude","session":"older","role":"user","text":"panyaforge search test"}"#],
        );
        write_jsonl(
            &new_path,
            &[r#"{"source":"claude","session":"newer","role":"user","text":"panyaforge search test"}"#],
        );
        write_jsonl(
            &other_path,
            &[r#"{"source":"codex","session":"other","role":"user","text":"panyaforge search test"}"#],
        );

        let older_ts = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let newer_ts = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_500);
        File::options()
            .write(true)
            .open(&old_path)
            .unwrap()
            .set_modified(older_ts)
            .unwrap();
        File::options()
            .write(true)
            .open(&new_path)
            .unwrap()
            .set_modified(newer_ts)
            .unwrap();

        // Case-insensitive source filter
        let claude_hits = search_store(&paths, "panyaforge", Some("CLAUDE"), 10).unwrap();
        assert_eq!(claude_hits.len(), 2);
        assert_eq!(claude_hits[0].session, "newer");
        assert_eq!(claude_hits[1].session, "older");

        // Limit enforcement (including limit = 0 clamped to 1)
        let limited = search_store(&paths, "panyaforge", None, 0).unwrap();
        assert_eq!(limited.len(), 1);
    }

    #[test]
    fn test_search_malformed_jsonl_and_invalid_utf8_tolerance() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let file_path = paths.sessions.join("claude/corrupt.jsonl");
        fs::create_dir_all(file_path.parent().unwrap()).unwrap();

        let mut f = File::create(&file_path).unwrap();
        f.write_all(b"\xff\xfe invalid utf8 garbage\n").unwrap();
        f.write_all(b"{not valid json at all\n").unwrap();
        f.write_all(b"{\"role\":\"user\"}\n").unwrap();
        f.write_all(
            b"{\"source\":\"claude\",\"session\":\"badutf8\",\"role\":\"user\",\"text\":\"prefix \xff needle\"}\n",
        )
        .unwrap();
        f.write_all(
            b"{\"source\":\"claude\",\"session\":\"clean\",\"role\":\"assistant\",\"text\":\"clean needle line\"}\n",
        )
        .unwrap();

        let hits = search_store(&paths, "needle", None, 10).unwrap();
        assert_eq!(hits.len(), 2);
        let sessions: Vec<&str> = hits.iter().map(|h| h.session.as_str()).collect();
        assert!(sessions.contains(&"badutf8"));
        assert!(sessions.contains(&"clean"));
    }

    #[test]
    fn test_format_hit_line() {
        let with_ts = SearchHit {
            source: "claude".to_string(),
            session: "sess-1".to_string(),
            role: "user".to_string(),
            ts: Some("2026-01-01T12:00:00Z".to_string()),
            snippet: "สวัสดี PanyaForge".to_string(),
            score: 10.5,
        };
        assert_eq!(
            format_hit_line(&with_ts),
            "[claude sess-1 2026-01-01T12:00:00Z] user: สวัสดี PanyaForge"
        );

        let without_ts = SearchHit {
            ts: None,
            ..with_ts
        };
        assert_eq!(
            format_hit_line(&without_ts),
            "[claude sess-1 ] user: สวัสดี PanyaForge"
        );
    }

    #[test]
    fn test_unicode_case_folding_byte_length_change_with_thai() {
        // 'İ' (U+0130, 2 UTF-8 bytes) expands to "i\u{0307}" (3 UTF-8 bytes) on to_lowercase().
        // 'ẞ' (U+1E9E, 3 UTF-8 bytes) shrinks to "ß" (2 UTF-8 bytes) on to_lowercase().
        let expanded_prefix = "İ".repeat(20);
        let text_expand = format!("{expanded_prefix}ภาษาไทยทดสอบ ß");
        let lower_expand = text_expand.to_lowercase();
        let thai_lower_pos = lower_expand.find("ภาษาไทย").unwrap();
        let thai_orig_pos = text_expand.find("ภาษาไทย").unwrap();
        assert_ne!(thai_lower_pos, thai_orig_pos);
        assert_eq!(
            map_lower_byte_to_orig_byte(&text_expand, thai_lower_pos),
            thai_orig_pos
        );
        let snippet_expand = make_utf8_snippet(&text_expand, thai_orig_pos, 0, 7);
        assert_eq!(snippet_expand, "ภาษาไทย");

        // Offset landing inside 'İ' -> "i\u{0307}" expansion maps back to 'İ' rather than skipping it.
        let combining_dot_pos = lower_expand.find('\u{0307}').unwrap();
        assert_eq!(combining_dot_pos, 1);
        assert_eq!(map_lower_byte_to_orig_byte(&text_expand, combining_dot_pos), 0);

        // Shrinking case-fold ('ẞ' -> 'ß') before Thai text.
        let shrunk_prefix = "ẞ".repeat(20);
        let text_shrink = format!("{shrunk_prefix}ภาษาไทยทดสอบ ß");
        let lower_shrink = text_shrink.to_lowercase();
        let shrink_lower_pos = lower_shrink.find("ภาษาไทย").unwrap();
        let shrink_orig_pos = text_shrink.find("ภาษาไทย").unwrap();
        assert_ne!(shrink_lower_pos, shrink_orig_pos);
        assert_eq!(
            map_lower_byte_to_orig_byte(&text_shrink, shrink_lower_pos),
            shrink_orig_pos
        );

        // Every byte offset (including mid-codepoint and out-of-bounds) must never panic.
        let mixed = "İßẞ สวัสดีครับ 🚀 โรงงานปัญญา İİ";
        for offset in 0..=(mixed.len() + 4) {
            let mapped = map_lower_byte_to_orig_byte(mixed, offset);
            assert!(mixed.is_char_boundary(mapped));
            let _ = make_utf8_snippet(mixed, offset, 5, 10);
            let _ = make_utf8_snippet(mixed, mapped, 0, 0);
        }

        // End-to-end search with expanding/shrinking Unicode case-folding mixed with Thai.
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        write_jsonl(
            &paths.sessions.join("claude/unicode.jsonl"),
            &[
                r#"{"source":"claude","session":"u1","role":"user","text":"İİİİİİİİİİ ß ẞ ทดสอบภาษาไทย ปัญญาฟอร์จ"}"#,
            ],
        );

        let hits_thai = search_store(&paths, "ปัญญาฟอร์จ", None, 10).unwrap();
        assert_eq!(hits_thai.len(), 1);
        assert!(hits_thai[0].snippet.contains("ปัญญาฟอร์จ"));

        let hits_eszett = search_store(&paths, "ß", None, 10).unwrap();
        assert_eq!(hits_eszett.len(), 1);
        assert!(hits_eszett[0].snippet.contains('ß'));
    }

    #[test]
    fn test_thai_zwsp_and_utf8_bom_search_and_snippet_safety() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let file_path = paths.sessions.join("claude/thai_zwsp_bom.jsonl");
        fs::create_dir_all(file_path.parent().unwrap()).unwrap();

        let zwsp = '\u{200B}';
        let bom = '\u{FEFF}';
        let long_prefix = format!("คำนำ{zwsp}").repeat(100);
        let long_suffix = format!("ต่อท้าย{zwsp}").repeat(100);

        let line1 = format!(
            r#"{{"source":"claude","session":"bom-zwsp-1","role":"user","text":"ช่วยปรับแต่ง โมเดล{zwsp}ภาษา{zwsp}ไทย จากเอกสารเว็บ"}}"#
        );
        let line2 = format!(
            r#"{{"source":"claude","session":"bom-zwsp-2","role":"assistant","text":"{long_prefix}โรงงาน{zwsp}ปัญญา{bom}ฟอร์จ{long_suffix}"}}"#
        );
        let line3 =
            r#"{"source":"claude","session":"clean-thai","role":"user","text":"คู่มือโมเดลภาษาไทยฉบับสมบูรณ์"}"#;

        let mut f = File::create(&file_path).unwrap();
        // UTF-8 BOM at the beginning of the file (line 1)
        f.write_all(b"\xEF\xBB\xBF").unwrap();
        writeln!(f, "{line1}").unwrap();
        // BOM-only empty line should be ignored gracefully
        f.write_all(b"\xEF\xBB\xBF\n").unwrap();
        // UTF-8 BOM on a subsequent concatenated line
        f.write_all(b"\xEF\xBB\xBF").unwrap();
        writeln!(f, "{line2}").unwrap();
        writeln!(f, "{line3}").unwrap();

        // 1. Normal Thai query matches text containing invisible \u{200B} on a BOM-prefixed line
        let hits = search_store(&paths, "โมเดลภาษาไทย", None, 10).unwrap();
        assert_eq!(hits.len(), 2);
        let sessions: Vec<&str> = hits.iter().map(|h| h.session.as_str()).collect();
        assert!(sessions.contains(&"bom-zwsp-1"));
        assert!(sessions.contains(&"clean-thai"));
        let zwsp_hit = hits.iter().find(|h| h.session == "bom-zwsp-1").unwrap();
        assert!(zwsp_hit.snippet.contains(&format!("โมเดล{zwsp}ภาษา{zwsp}ไทย")));

        // 2. Query pasted with \u{200B}/\u{FEFF} also matches clean Thai text
        let dirty_query = format!("{bom}โมเดล{zwsp}ภาษาไทย");
        let dirty_hits = search_store(&paths, &dirty_query, None, 10).unwrap();
        assert_eq!(dirty_hits.len(), 2);

        // 3. Long Thai text with 100 leading ZWSPs still maps offset accurately and centers snippet
        let long_hits = search_store(&paths, "โรงงานปัญญาฟอร์จ", None, 10).unwrap();
        assert_eq!(long_hits.len(), 1);
        assert_eq!(long_hits[0].session, "bom-zwsp-2");
        assert!(long_hits[0]
            .snippet
            .contains(&format!("โรงงาน{zwsp}ปัญญา{bom}ฟอร์จ")));

        // 4. Multi-token Thai query matches across ZWSP-split text
        let multi_hits = search_store(&paths, "ปรับแต่ง ภาษาไทย", None, 10).unwrap();
        assert_eq!(multi_hits.len(), 1);
        assert_eq!(multi_hits[0].session, "bom-zwsp-1");

        // 5. ZWSP/BOM-only query produces no results
        let empty_query = format!("{bom} {zwsp}{zwsp} ");
        assert!(search_store(&paths, &empty_query, None, 10)
            .unwrap()
            .is_empty());

        // 6. Snippet extraction and normalized byte mapping stay 100% UTF-8 safe at every byte offset
        let mixed = format!("İ{zwsp}สวัส{zwsp}ดี{bom}โรงงาน{zwsp}ปัญญา 🚀 ẞ");
        let norm = normalize_for_match(&mixed);
        let target_norm_pos = norm.find("โรงงานปัญญา").unwrap();
        let target_orig_pos = mixed.find(&format!("โรงงาน{zwsp}ปัญญา")).unwrap();
        assert_eq!(
            map_lower_byte_to_orig_byte(&mixed, target_norm_pos),
            target_orig_pos
        );

        let centered = make_utf8_snippet(&mixed, target_orig_pos, 4, 12);
        assert!(centered.contains(&format!("โรงงาน{zwsp}ปัญญา")));

        for offset in 0..=(mixed.len() + 4) {
            let mapped = map_lower_byte_to_orig_byte(&mixed, offset);
            assert!(mixed.is_char_boundary(mapped));
            let s1 = make_utf8_snippet(&mixed, offset, 5, 10);
            let s2 = make_utf8_snippet(&mixed, mapped, 3, 6);
            assert!(s1.len() <= mixed.len());
            assert!(s2.len() <= mixed.len());
        }
    }

    #[test]
    fn test_unified_search_empty_and_partial_stores() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Completely empty store returns empty arrays cleanly without errors
        let empty = unified_search(&paths, "PanyaForge", 10).unwrap();
        assert_eq!(empty["query"], "PanyaForge");
        assert_eq!(empty["limit"], 10);
        assert_eq!(empty["total_hits"], 0);
        assert!(empty["sessions"].as_array().unwrap().is_empty());
        assert!(empty["memories"].as_array().unwrap().is_empty());
        assert!(empty["rag_hits"].as_array().unwrap().is_empty());
        assert_eq!(empty["packed_context"]["chunks_included"], 0);
        assert_eq!(empty["packed_context"]["text"], "");

        // Limit = 0 clamps to 1
        let clamped = unified_search(&paths, "PanyaForge", 0).unwrap();
        assert_eq!(clamped["limit"], 1);

        // Partial store: only sessions populated while memories & RAG remain empty
        write_jsonl(
            &paths.sessions.join("claude/partial.jsonl"),
            &[
                r#"{"source":"claude","session":"p1","role":"user","text":"PanyaForge partial store session hit"}"#,
            ],
        );

        let blank = unified_search(&paths, " \u{200B}\u{FEFF} \t ", 5).unwrap();
        assert_eq!(blank["total_hits"], 0);
        assert!(blank["sessions"].as_array().unwrap().is_empty());

        let partial = unified_search(&paths, "PanyaForge", 5).unwrap();
        assert_eq!(partial["sessions"].as_array().unwrap().len(), 1);
        assert!(partial["memories"].as_array().unwrap().is_empty());
        assert!(partial["rag_hits"].as_array().unwrap().is_empty());
        assert_eq!(partial["total_hits"], 1);
    }

    #[test]
    fn test_unified_search_all_three_stores_thai_and_english() {
        use crate::brain::types::RememberRequest;

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // 1. Classic conversation transcript store
        write_jsonl(
            &paths.sessions.join("claude/unified.jsonl"),
            &[
                r#"{"source":"claude","session":"en-1","role":"user","text":"Building PanyaForge Hybrid RAG pipeline in Rust","ts":"2026-12-01T00:00:00Z"}"#,
                r#"{"source":"claude","session":"th-1","role":"assistant","text":"คู่มือโรงงานปัญญา สำหรับการค้นหาข้อมูลภาษาไทยอย่างแม่นยำ","ts":"2026-12-01T00:05:00Z"}"#,
            ],
        );

        // 2. Second Brain explicit memories
        crate::brain::memory::remember(
            &paths,
            RememberRequest {
                title: Some("PanyaForge Hybrid RAG Architecture".to_string()),
                content: "Use PanyaForge Hybrid RAG with BM25F and local vector scoring."
                    .to_string(),
                tags: vec!["rag".to_string(), "rust".to_string()],
                ..RememberRequest::default()
            },
        )
        .unwrap();
        crate::brain::memory::remember(
            &paths,
            RememberRequest {
                title: Some("สถาปัตยกรรมโรงงานปัญญา".to_string()),
                content: "บันทึกความรู้ระบบโรงงานปัญญา รองรับการค้นหาภาษาไทยและอังกฤษ".to_string(),
                tags: vec!["thai".to_string(), "brain".to_string()],
                ..RememberRequest::default()
            },
        )
        .unwrap();

        // 3. Second Brain Hybrid RAG corpus
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let note_path = notes_dir.join("unified_guide.md");
        fs::write(
            &note_path,
            "# PanyaForge Hybrid RAG Guide\n\n\
             PanyaForge Hybrid RAG combines BM25F lexical matching and dense vector search.\n\n\
             ## โรงงานปัญญา\n\n\
             คู่มือระบบโรงงานปัญญาสำหรับการสืบค้นภาษาไทยและ Second Brain\n",
        )
        .unwrap();
        crate::brain::ingest::ingest_single_path(&paths, &note_path, "default", false).unwrap();
        crate::rag::index_brain(&paths).unwrap();

        // English unified query across all 4 stores (sessions, memories, RAG, graph)
        let en = unified_search(&paths, "PanyaForge Hybrid RAG", 5).unwrap();
        let en_sessions = en["sessions"].as_array().unwrap();
        let en_memories = en["memories"].as_array().unwrap();
        let en_rag = en["rag_hits"].as_array().unwrap();
        let en_graph = en["graph_entities"].as_array().unwrap();
        assert_eq!(en["query"], "PanyaForge Hybrid RAG");
        assert_eq!(en["limit"], 5);
        assert!(!en_sessions.is_empty());
        assert!(!en_memories.is_empty());
        assert!(!en_rag.is_empty());
        assert_eq!(
            en["total_hits"],
            en_sessions.len() + en_memories.len() + en_rag.len() + en_graph.len()
        );
        assert!(en["packed_context"]["chunks_included"].as_u64().unwrap_or(0) >= 1);
        assert!(!en["packed_context"]["text"].as_str().unwrap().is_empty());

        // Thai unified query across all 4 stores
        let th = unified_search(&paths, "โรงงานปัญญา", 5).unwrap();
        let th_sessions = th["sessions"].as_array().unwrap();
        let th_memories = th["memories"].as_array().unwrap();
        let th_rag = th["rag_hits"].as_array().unwrap();
        let th_graph = th["graph_entities"].as_array().unwrap();
        assert_eq!(th["query"], "โรงงานปัญญา");
        assert_eq!(th["limit"], 5);
        assert!(!th_sessions.is_empty());
        assert!(!th_memories.is_empty());
        assert!(!th_rag.is_empty());
        assert_eq!(
            th["total_hits"],
            th_sessions.len() + th_memories.len() + th_rag.len() + th_graph.len()
        );
        assert!(th["packed_context"]["chunks_included"].as_u64().unwrap_or(0) >= 1);
        assert!(th["packed_context"]["text"]
            .as_str()
            .unwrap()
            .contains("โรงงานปัญญา"));
    }
}
