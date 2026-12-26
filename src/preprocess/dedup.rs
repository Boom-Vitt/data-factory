//! Pure-Rust exact and near-duplicate deduplication engine (Thai & English safe).
//!
//! Uses lowercase whitespace-collapsed SHA-256 for exact deduplication and a
//! 64-bit character n-gram SimHash indexed by 4-band 16-bit LSH buckets for
//! O(1)-amortized near-duplicate lookup at 100,000+ pairs.

use std::collections::{HashMap, HashSet};

use sha2::{Digest, Sha256};

const NUM_BANDS: usize = 4;
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Decision returned by [`Deduplicator::check_and_insert`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DedupDecision {
    Keep,
    ExactDuplicate,
    NearDuplicate,
}

/// Lowercases and collapses all Unicode whitespace runs into single ASCII spaces.
fn normalize_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (i, token) in text.split_whitespace().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        for ch in token.chars().flat_map(char::to_lowercase) {
            out.push(ch);
        }
    }
    out
}

/// Parses a Markdown code fence delimiter (` ``` ` or `~~~`, 3+ repeated chars).
fn parse_fence(trimmed: &str) -> Option<(char, usize, &str)> {
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let rest = trimmed.trim_start_matches(first);
    // `first` is single-byte ASCII, so the byte delta equals the delimiter length.
    let count = trimmed.len() - rest.len();
    if count < 3 {
        return None;
    }
    Some((first, count, rest))
}

/// Returns `true` when `s` is a Markdown horizontal rule (3+ of `-`, `*`, or `_`).
fn is_markdown_hr(s: &str) -> bool {
    let mut rule_char: Option<char> = None;
    let mut count = 0usize;
    for ch in s.chars() {
        if ch.is_whitespace() {
            continue;
        }
        if !matches!(ch, '-' | '*' | '_') {
            return false;
        }
        match rule_char {
            None => {
                rule_char = Some(ch);
                count = 1;
            }
            Some(rc) if rc == ch => count += 1,
            Some(_) => return false,
        }
    }
    count >= 3
}

/// Strips leading Markdown block markers (`> `, `## `, `- `, `* `, `+ `, `• `)
/// from a trimmed prose line without altering code directives such as `#include` or `#[derive]`.
fn strip_markdown_line_prefix(trimmed: &str) -> &str {
    let mut s = trimmed;
    while let Some(rest) = s
        .strip_prefix('>')
        .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace))
    {
        s = rest.trim_start();
    }

    let after_hashes = s.trim_start_matches('#');
    let hash_count = s.len() - after_hashes.len();
    if (1..=6).contains(&hash_count) && after_hashes.starts_with(char::is_whitespace) {
        s = after_hashes.trim_start();
    }

    if let Some(rest) = s
        .strip_prefix(['-', '*', '+', '•'])
        .filter(|r| r.starts_with(char::is_whitespace))
    {
        s = rest.trim_start();
    }

    s
}

/// Appends lowercased, whitespace-collapsed tokens verbatim (used inside fenced code blocks).
fn push_code_line(out: &mut Vec<char>, line: &str) {
    for token in line.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.extend(token.chars().flat_map(char::to_lowercase));
    }
}

/// Strips trivial Markdown/punctuation wrapper noise (`**`, `__`, `~~`, inline backticks,
/// paired `*word*`/`_word_`, and trailing periods) from a prose token while preserving
/// code operators (`a ** b`, `x**2`, `foo__bar`, `3.14`).
fn normalize_prose_token(token: &str, raw: &mut Vec<char>, cleaned: &mut Vec<char>) {
    raw.clear();
    cleaned.clear();
    raw.extend(token.chars().flat_map(char::to_lowercase));

    if matches!(token, "*" | "**" | "_" | "~") {
        cleaned.extend_from_slice(raw);
        return;
    }

    let mut i = 0usize;
    while i < raw.len() {
        let ch = raw[i];
        if ch == '`' {
            i += 1;
            continue;
        }
        if matches!(ch, '*' | '_' | '~') {
            let start = i;
            while i < raw.len() && raw[i] == ch {
                i += 1;
            }
            if i - start >= 2 {
                let prev_alnum = start > 0 && raw[start - 1].is_ascii_alphanumeric();
                let next_alnum = i < raw.len() && raw[i].is_ascii_alphanumeric();
                if prev_alnum && next_alnum {
                    cleaned.extend_from_slice(&raw[start..i]);
                }
            } else {
                cleaned.push(ch);
            }
        } else {
            cleaned.push(ch);
            i += 1;
        }
    }

    while cleaned
        .last()
        .is_some_and(|&c| matches!(c, '.' | '。' | '．'))
    {
        cleaned.pop();
    }

    if cleaned.len() >= 3 {
        let wrapped = matches!(
            (cleaned.first().copied(), cleaned.last().copied()),
            (Some('*'), Some('*')) | (Some('_'), Some('_'))
        );
        if wrapped {
            cleaned.pop();
            cleaned.remove(0);
            while cleaned
                .last()
                .is_some_and(|&c| matches!(c, '.' | '。' | '．'))
            {
                cleaned.pop();
            }
        }
    }
}

/// Normalizes text for SimHash: lowercases, collapses consecutive whitespace, preserves
/// fenced code blocks verbatim, and strips trivial Markdown/punctuation wrapper noise
/// from prose.
fn normalize_for_simhash(text: &str) -> Vec<char> {
    let mut out = Vec::with_capacity(text.len().min(65_536));
    let mut raw = Vec::new();
    let mut cleaned = Vec::new();
    let mut active_fence: Option<(char, usize)> = None;

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some((fc, flen)) = active_fence {
            if parse_fence(trimmed)
                .is_some_and(|(c, n, rest)| c == fc && n >= flen && rest.trim().is_empty())
            {
                active_fence = None;
                continue;
            }
            push_code_line(&mut out, line);
            continue;
        }

        if let Some((c, n, rest)) =
            parse_fence(trimmed).filter(|&(c, _, rest)| c == '~' || !rest.contains('`'))
        {
            active_fence = Some((c, n));
            let info = rest.trim();
            if !info.is_empty() {
                push_code_line(&mut out, info);
            }
            continue;
        }

        if trimmed.is_empty() || is_markdown_hr(trimmed) {
            continue;
        }

        let prose = strip_markdown_line_prefix(trimmed);
        for token in prose.split_whitespace() {
            normalize_prose_token(token, &mut raw, &mut cleaned);
            if !cleaned.is_empty() {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.extend_from_slice(&cleaned);
            }
        }
    }

    // Avoid collapsing noise-only inputs (e.g. `"..."`, `"---"`) onto the empty hash `0`.
    if out.is_empty() {
        let fallback = normalize_text(text);
        if !fallback.is_empty() {
            return fallback.chars().collect();
        }
    }

    out
}

/// Deterministic FNV-1a 64-bit hash over a character shingle with avalanche mixing
/// so shared prefixes and Thai 3-byte UTF-8 lead bytes do not bias SimHash bits.
#[inline]
fn fnv1a_64_shingle(shingle: &[char]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    let mut buf = [0u8; 4];
    for &ch in shingle {
        for &byte in ch.encode_utf8(&mut buf).as_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    hash ^ (hash >> 33)
}

/// Computes a lowercase, whitespace-collapsed SHA-256 hex digest for a prompt/answer pair.
pub fn exact_hash(prompt: &str, answer: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(normalize_text(prompt).as_bytes());
    // NUL byte cannot appear inside normalized text and prevents boundary collisions.
    hasher.update([0u8]);
    hasher.update(normalize_text(answer).as_bytes());
    hex::encode(hasher.finalize())
}

/// Computes a 64-bit SimHash over UTF-8 character 5-grams (falling back to 3-grams
/// for short strings, or the whole string when fewer than 3 characters remain) after
/// collapsing consecutive whitespace and stripping trivial Markdown/punctuation wrapper
/// noise outside fenced code blocks.
pub fn simhash64(text: &str) -> u64 {
    let chars = normalize_for_simhash(text);
    if chars.is_empty() {
        return 0;
    }

    let mut weights = [0i64; 64];
    let mut accumulate = |shingle: &[char]| {
        let h = fnv1a_64_shingle(shingle);
        for (bit, weight) in weights.iter_mut().enumerate() {
            if (h >> bit) & 1 == 1 {
                *weight += 1;
            } else {
                *weight -= 1;
            }
        }
    };

    if chars.len() >= 5 {
        for shingle in chars.windows(5) {
            accumulate(shingle);
        }
    } else if chars.len() >= 3 {
        for shingle in chars.windows(3) {
            accumulate(shingle);
        }
    } else {
        accumulate(&chars);
    }

    let mut fingerprint = 0u64;
    for (bit, &weight) in weights.iter().enumerate() {
        if weight > 0 {
            fingerprint |= 1u64 << bit;
        }
    }
    fingerprint
}

/// Returns the Hamming distance (differing bit count) between two 64-bit fingerprints.
#[inline]
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Maps a similarity threshold in `[0.5, 1.0]` to maximum allowed Hamming bits
/// (e.g. `0.90` -> `6` bits, `1.0` -> `0` bits, `0.5` -> `32` bits).
pub fn threshold_to_max_hamming(near_threshold: f64) -> u32 {
    let t = if near_threshold.is_nan() {
        1.0
    } else {
        near_threshold.clamp(0.5, 1.0)
    };
    ((1.0 - t) * 64.0).round() as u32
}

#[inline]
fn simhash_bands(fp: u64) -> [u16; NUM_BANDS] {
    [
        (fp & 0xFFFF) as u16,
        ((fp >> 16) & 0xFFFF) as u16,
        ((fp >> 32) & 0xFFFF) as u16,
        ((fp >> 48) & 0xFFFF) as u16,
    ]
}

/// Stateful exact and near-duplicate filter backed by a SHA-256 hash set and a
/// 4-band 16-bit LSH index over 64-bit SimHash fingerprints.
#[derive(Debug, Clone)]
pub struct Deduplicator {
    exact: bool,
    near: bool,
    max_hamming: u32,
    exact_seen: HashSet<String>,
    buckets: [HashMap<u16, Vec<u64>>; NUM_BANDS],
}

impl Deduplicator {
    /// Creates a new deduplicator with optional exact and near-duplicate detection.
    pub fn new(exact: bool, near: bool, near_threshold: f64) -> Self {
        Self {
            exact,
            near,
            max_hamming: threshold_to_max_hamming(near_threshold),
            exact_seen: HashSet::new(),
            buckets: [
                HashMap::new(),
                HashMap::new(),
                HashMap::new(),
                HashMap::new(),
            ],
        }
    }

    /// Checks whether `(prompt, answer)` is an exact or near duplicate of any
    /// previously kept pair; inserts it into the index only when [`DedupDecision::Keep`].
    pub fn check_and_insert(&mut self, prompt: &str, answer: &str) -> DedupDecision {
        let digest = if self.exact {
            let h = exact_hash(prompt, answer);
            if self.exact_seen.contains(&h) {
                return DedupDecision::ExactDuplicate;
            }
            Some(h)
        } else {
            None
        };

        let fp = if self.near {
            let mut combined = String::with_capacity(
                prompt
                    .len()
                    .saturating_add(answer.len())
                    .saturating_add(1),
            );
            combined.push_str(prompt);
            combined.push('\n');
            combined.push_str(answer);
            let fp = simhash64(&combined);
            if self.is_near_duplicate(fp) {
                return DedupDecision::NearDuplicate;
            }
            Some(fp)
        } else {
            None
        };

        if let Some(h) = digest {
            self.exact_seen.insert(h);
        }
        if let Some(fp) = fp {
            self.insert_simhash(fp);
        }

        DedupDecision::Keep
    }

    fn is_near_duplicate(&self, fp: u64) -> bool {
        let bands = simhash_bands(fp);

        // Pass 1: exact band lookups guarantee 100% recall for max_hamming <= 3.
        for (bucket_map, &key) in self.buckets.iter().zip(&bands) {
            if bucket_map.get(&key).is_some_and(|candidates| {
                candidates
                    .iter()
                    .any(|&cand| hamming_distance(fp, cand) <= self.max_hamming)
            }) {
                return true;
            }
        }

        // Pass 2: 1-bit band probes guarantee 100% recall up to 7 Hamming bits across 4 bands.
        // shortcut: max_hamming > 7 has probabilistic recall; add multi-bit probes if thresholds < 0.89 require exact recall.
        if self.max_hamming >= NUM_BANDS as u32 {
            for (bucket_map, &key) in self.buckets.iter().zip(&bands) {
                if bucket_map.is_empty() {
                    continue;
                }
                for bit in 0..16u16 {
                    let probe = key ^ (1u16 << bit);
                    if bucket_map.get(&probe).is_some_and(|candidates| {
                        candidates
                            .iter()
                            .any(|&cand| hamming_distance(fp, cand) <= self.max_hamming)
                    }) {
                        return true;
                    }
                }
            }
        }

        false
    }

    fn insert_simhash(&mut self, fp: u64) {
        let bands = simhash_bands(fp);
        for (bucket_map, &key) in self.buckets.iter_mut().zip(&bands) {
            bucket_map.entry(key).or_default().push(fp);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_hash_normalizes_case_and_whitespace() {
        let h1 = exact_hash("  Hello   WORLD \n", "\tRust\r\n  Dedup  ");
        let h2 = exact_hash("hello world", "rust dedup");
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 64);

        // Boundary delimiter prevents ("a b", "c") colliding with ("a", "b c").
        assert_ne!(exact_hash("a b", "c"), exact_hash("a", "b c"));
    }

    #[test]
    fn threshold_mapping_and_hamming_distance() {
        assert_eq!(threshold_to_max_hamming(1.0), 0);
        assert_eq!(threshold_to_max_hamming(0.90), 6);
        assert_eq!(threshold_to_max_hamming(0.50), 32);
        assert_eq!(threshold_to_max_hamming(0.10), 32);
        assert_eq!(threshold_to_max_hamming(1.50), 0);
        assert_eq!(threshold_to_max_hamming(f64::NAN), 0);

        assert_eq!(hamming_distance(0b1010_1100, 0b1001_1100), 2);
        assert_eq!(hamming_distance(u64::MAX, 0), 64);
    }

    #[test]
    fn simhash_handles_short_and_empty_strings() {
        assert_eq!(simhash64(""), 0);
        assert_eq!(simhash64("   \t\n "), 0);

        // 3-gram fallback for 3-4 character strings (Thai and Latin).
        let h_short_th = simhash64("ไทย");
        assert_ne!(h_short_th, 0);
        assert_eq!(h_short_th, simhash64("  ไทย  "));

        // <3 char fallback still deterministic and non-zero.
        let h_tiny = simhash64("AI");
        assert_eq!(h_tiny, simhash64("ai"));
    }

    #[test]
    fn exact_duplicate_detection_via_deduplicator() {
        let mut dedup = Deduplicator::new(true, true, 0.90);
        assert_eq!(
            dedup.check_and_insert("What is Rust?", "A systems programming language."),
            DedupDecision::Keep
        );
        assert_eq!(
            dedup.check_and_insert("  what   is  rust? ", "a systems   programming\nlanguage."),
            DedupDecision::ExactDuplicate
        );
    }

    #[test]
    fn thai_near_duplicate_detected_for_punctuation_and_word_tweaks() {
        let mut dedup = Deduplicator::new(true, true, 0.90);
        let prompt_a = "อธิบายหลักการทำงานของระบบฐานข้อมูลเชิงสัมพันธ์และการสร้างดัชนีเพื่อเพิ่มประสิทธิภาพการค้นหาข้อมูลในองค์กรขนาดใหญ่";
        let answer_a = "ระบบฐานข้อมูลเชิงสัมพันธ์จัดเก็บข้อมูลในรูปแบบตารางที่มีความสัมพันธ์กันผ่านคีย์หลักและคีย์นอก การสร้างดัชนีแบบบีทรีช่วยลดจำนวนหน้าข้อมูลที่ต้องอ่านจากดิสก์ ทำให้คำสั่งค้นหาและจัดเรียงข้อมูลทำงานได้รวดเร็วขึ้นอย่างเห็นได้ชัด โดยเฉพาะเมื่อตารางมีข้อมูลหลายล้านแถวและมีการกรองเงื่อนไขซับซ้อน นอกจากนี้ผู้ดูแลระบบควรวิเคราะห์แผนการคิวรีอย่างสม่ำเสมอเพื่อให้ดัชนีทำงานคุ้มค่ากับพื้นที่จัดเก็บและไม่กระทบความเร็วในการเขียนข้อมูล";

        // Slight punctuation tweak at the end (not an exact duplicate).
        let answer_punct = format!("{answer_a}.");
        // Slight ending-word tweak ("ครับ" appended).
        let answer_word = format!("{answer_a}ครับ");

        assert_eq!(
            dedup.check_and_insert(prompt_a, answer_a),
            DedupDecision::Keep
        );
        assert_eq!(
            dedup.check_and_insert(prompt_a, &answer_punct),
            DedupDecision::NearDuplicate
        );
        assert_eq!(
            dedup.check_and_insert(prompt_a, &answer_word),
            DedupDecision::NearDuplicate
        );
    }

    #[test]
    fn distinct_thai_sentences_are_kept() {
        let mut dedup = Deduplicator::new(true, true, 0.90);
        let pairs = [
            (
                "สูตรการทำต้มยำกุ้งน้ำข้นแบบดั้งเดิมต้องใช้วัตถุดิบอะไรบ้าง",
                "ใช้กุ้งแม่น้ำ ข่า ตะไคร้ ใบมะกรูด พริกขี้หนู น้ำพริกเผา นมข้นจืด น้ำปลา และน้ำมะนาวสดเพื่อความหอมอร่อย",
            ),
            (
                "วิธีตั้งค่าไฟร์วอลล์บนเซิร์ฟเวอร์ลินุกซ์เพื่อป้องกันการโจมตีพอร์ตที่ไม่จำเป็น",
                "เปิดใช้งาน ufw และอนุญาตเฉพาะพอร์ตที่จำเป็นเช่นพอร์ต 22 สำหรับ SSH และพอร์ต 443 สำหรับ HTTPS แล้วปฏิเสธการเชื่อมต่อขาเข้าอื่นทั้งหมด",
            ),
            (
                "ประวัติความเป็นมาของดาราศาสตร์ไทยและการคำนวณสุริยุปราคาในสมัยรัชกาลที่ 4",
                "พระบาทสมเด็จพระจอมเกล้าเจ้าอยู่หัวทรงคำนวณการเกิดสุริยุปราคาเต็มดวงที่ตำบลหว้ากอ จังหวัดประจวบคีรีขันธ์ ได้อย่างแม่นยำล่วงหน้าถึงสองปี",
            ),
            (
                "ความแตกต่างระหว่างการลงทุนในกองทุนรวมดัชนีกับพันธบัตรรัฐบาลคืออะไร",
                "กองทุนรวมดัชนีให้ผลตอบแทนตามตลาดหุ้นและมีความผันผวนสูงกว่า ส่วนพันธบัตรรัฐบาลมีความเสี่ยงต่ำกว่าและจ่ายดอกเบี้ยคงที่ตามกำหนดเวลา",
            ),
        ];

        for (prompt, answer) in pairs {
            assert_eq!(
                dedup.check_and_insert(prompt, answer),
                DedupDecision::Keep,
                "distinct Thai pair should be kept: {prompt}"
            );
        }
    }

    #[test]
    fn lsh_catches_six_bit_diff_spread_across_all_four_bands() {
        let mut dedup = Deduplicator::new(false, true, 0.90);
        let base: u64 = 0x1234_5678_9abc_def0;
        dedup.insert_simhash(base);

        // 6 differing bits spread across all 4 bands: 2 + 2 + 1 + 1 bits.
        let spread_diff: u64 = base ^ 0b11 ^ (0b11 << 16) ^ (0b1 << 32) ^ (0b1 << 48);
        assert_eq!(hamming_distance(base, spread_diff), 6);
        assert!(dedup.is_near_duplicate(spread_diff));

        // 7 differing bits exceeds max_hamming = 6 and must NOT match.
        let too_far: u64 = spread_diff ^ (0b1 << 52);
        assert_eq!(hamming_distance(base, too_far), 7);
        assert!(!dedup.is_near_duplicate(too_far));
    }

    fn synthetic_pair(i: usize) -> (String, String) {
        const WORDS: [&str; 32] = [
            "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
            "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
            "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
            "yankee", "zulu", "สวัสดี", "ข้อมูล", "ระบบ", "เครือข่าย", "ปัญญา", "ภาษา",
        ];
        let mut state = (i as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let mut prompt = format!("q{i}");
        for _ in 0..14 {
            let r = next_u64();
            prompt.push(' ');
            prompt.push_str(WORDS[(r as usize) % WORDS.len()]);
            prompt.push_str(&format!("{:04x}", (r >> 16) as u16));
        }

        let mut answer = format!("a{i}");
        for _ in 0..24 {
            let r = next_u64();
            answer.push(' ');
            answer.push_str(WORDS[(r as usize) % WORDS.len()]);
            answer.push_str(&format!("{:04x}", (r >> 16) as u16));
        }

        (prompt, answer)
    }

    #[test]
    fn lsh_bucket_scaling_and_distribution() {
        let mut dedup = Deduplicator::new(true, true, 0.90);
        let total = 5_000usize;

        for i in 0..total {
            let (prompt, answer) = synthetic_pair(i);
            assert_eq!(dedup.check_and_insert(&prompt, &answer), DedupDecision::Keep);
        }

        // Verify all 4 LSH band tables are populated and well-distributed (O(1) bucket sizes).
        assert_eq!(dedup.exact_seen.len(), total);
        for band in &dedup.buckets {
            assert!(
                band.len() > total / 2,
                "expected well-distributed LSH buckets, got {}",
                band.len()
            );
            let total_entries: usize = band.values().map(Vec::len).sum();
            assert_eq!(total_entries, total);
        }

        // Exact duplicate of an indexed record is detected immediately.
        let (p, a) = synthetic_pair(2_345);
        assert_eq!(dedup.check_and_insert(&p, &a), DedupDecision::ExactDuplicate);

        // Near-duplicate of an indexed record is detected through LSH buckets.
        assert_eq!(
            dedup.check_and_insert(&p, &format!("{a}.")),
            DedupDecision::NearDuplicate
        );
    }

    #[test]
    fn disabled_modes_keep_duplicates() {
        let mut dedup = Deduplicator::new(false, false, 0.90);
        assert_eq!(dedup.check_and_insert("same", "same"), DedupDecision::Keep);
        assert_eq!(dedup.check_and_insert("same", "same"), DedupDecision::Keep);
        assert!(dedup.exact_seen.is_empty());
        assert!(dedup.buckets.iter().all(HashMap::is_empty));
    }

    #[test]
    fn thai_zero_width_space_punctuation_and_very_short_strings() {
        let mut dedup = Deduplicator::new(true, true, 0.90);

        // Very short strings: empty (0 chars), single Thai char (<3 fallback), 4-char Thai (3-gram fallback), and bare ZWSP.
        for (prompt, answer) in [("", ""), ("ก", ""), ("ครับ", ""), ("\u{200B}", "")] {
            assert_eq!(dedup.check_and_insert(prompt, answer), DedupDecision::Keep);
            assert_eq!(
                dedup.check_and_insert(prompt, answer),
                DedupDecision::ExactDuplicate
            );
        }
        assert_eq!(
            dedup.check_and_insert("  ", "\t\n"),
            DedupDecision::ExactDuplicate
        );
        assert_eq!(
            dedup.check_and_insert("  ก  ", " "),
            DedupDecision::ExactDuplicate
        );
        assert_eq!(dedup.check_and_insert("ก", "ก"), DedupDecision::Keep);
        assert_eq!(
            dedup.check_and_insert("ครับ", "ครับ"),
            DedupDecision::Keep
        );

        // Thai text with zero-width space (U+200B) and Thai/ASCII punctuation variations.
        let prompt = "อธิบายวิธีจัดการข้อความภาษาไทยที่มีช่องว่างความกว้างศูนย์และเครื่องหมายวรรคตอนในระบบประมวลผลข้อมูล";
        let answer = "เอกสารภาษาไทยที่คัดลอกจากเว็บไซต์หรือไฟล์พีดีเอฟมักมีอักขระช่องว่างความกว้างศูนย์แทรกระหว่างคำเพื่อช่วยตัดบรรทัด รวมถึงเครื่องหมายวรรคตอนไทยและสากล ระบบคัดกรองข้อมูลซ้ำจึงควรรองรับอักขระเหล่านี้อย่างปลอดภัยโดยไม่เกิดข้อผิดพลาดและสามารถตรวจจับข้อความที่ใกล้เคียงกันได้อย่างแม่นยำ";
        let answer_zwsp = answer.replace("ระหว่างคำ", "ระหว่าง\u{200B}คำ");
        let answer_punct = format!("{answer} ฯลฯ!");
        let answer_zwsp_punct = format!("{answer_zwsp} ฯลฯ!");

        assert_eq!(dedup.check_and_insert(prompt, answer), DedupDecision::Keep);
        assert_eq!(
            dedup.check_and_insert(prompt, &answer_zwsp),
            DedupDecision::NearDuplicate
        );
        assert_eq!(
            dedup.check_and_insert(prompt, &answer_punct),
            DedupDecision::NearDuplicate
        );
        assert_eq!(
            dedup.check_and_insert(prompt, &answer_zwsp_punct),
            DedupDecision::NearDuplicate
        );
    }

    #[test]
    fn thai_long_form_minor_markdown_edits_caught_as_near_duplicate() {
        // Direct simhash64 wrapper-noise invariance checks (Thai, English, CJK).
        assert_eq!(
            simhash64("  **ระบบฐานข้อมูล**   __เชิงสัมพันธ์__.\n\t"),
            simhash64("ระบบฐานข้อมูล เชิงสัมพันธ์")
        );
        assert_eq!(
            simhash64("ใช้คำสั่ง `cargo test` เพื่อตรวจสอบ..."),
            simhash64("ใช้คำสั่ง cargo test เพื่อตรวจสอบ")
        );
        assert_eq!(
            simhash64("データベースのインデックス最適化。"),
            simhash64("データベースのインデックス最適化")
        );
        // Noise-only inputs must remain non-zero rather than colliding with empty strings.
        assert_ne!(simhash64("..."), 0);
        assert_ne!(simhash64("**"), 0);
        assert_ne!(simhash64("---"), 0);

        let mut dedup = Deduplicator::new(true, true, 0.90);
        let prompt = "อธิบายหลักการทำงานของระบบฐานข้อมูลเชิงสัมพันธ์และการสร้างดัชนีเพื่อเพิ่มประสิทธิภาพการค้นหาข้อมูลในองค์กรขนาดใหญ่";
        let plain_answer = concat!(
            "ระบบฐานข้อมูลเชิงสัมพันธ์จัดเก็บข้อมูลในรูปแบบตารางที่มีความสัมพันธ์กันผ่านคีย์หลักและคีย์นอก\n",
            "การสร้างดัชนีแบบ B-Tree ช่วยลดจำนวนหน้าข้อมูลที่ต้องอ่านจากดิสก์ ทำให้คำสั่งค้นหาและจัดเรียงข้อมูลทำงานได้รวดเร็วขึ้นอย่างเห็นได้ชัด\n",
            "โดยเฉพาะเมื่อตารางมีข้อมูลหลายล้านแถวและมีการกรองเงื่อนไขซับซ้อน\n",
            "นอกจากนี้ผู้ดูแลระบบควรวิเคราะห์แผนการคิวรีด้วย EXPLAIN ANALYZE อย่างสม่ำเสมอเพื่อให้ดัชนีทำงานคุ้มค่ากับพื้นที่จัดเก็บและไม่กระทบความเร็วในการเขียนข้อมูล"
        );
        let markdown_wrapped = concat!(
            "**ระบบฐานข้อมูลเชิงสัมพันธ์**จัดเก็บข้อมูลในรูปแบบตารางที่มีความสัมพันธ์กันผ่าน__คีย์หลัก__และ__คีย์นอก__.\n",
            "การสร้างดัชนีแบบ   **B-Tree**   ช่วยลดจำนวนหน้าข้อมูลที่ต้องอ่านจากดิสก์ ทำให้คำสั่งค้นหาและจัดเรียงข้อมูลทำงานได้รวดเร็วขึ้นอย่างเห็นได้ชัด.\n",
            "โดยเฉพาะเมื่อตารางมีข้อมูลหลายล้านแถวและมีการกรองเงื่อนไขซับซ้อน.\n",
            "นอกจากนี้ผู้ดูแลระบบควรวิเคราะห์แผนการคิวรีด้วย `EXPLAIN ANALYZE` อย่างสม่ำเสมอเพื่อให้ดัชนีทำงานคุ้มค่ากับพื้นที่จัดเก็บและไม่กระทบความเร็วในการเขียนข้อมูล."
        );
        let markdown_heading_and_bullets = concat!(
            "### สรุปหลักการทำงาน\n\n",
            "**ระบบฐานข้อมูลเชิงสัมพันธ์**จัดเก็บข้อมูลในรูปแบบตารางที่มีความสัมพันธ์กันผ่าน__คีย์หลัก__และ__คีย์นอก__.\n",
            "- การสร้างดัชนีแบบ **B-Tree** ช่วยลดจำนวนหน้าข้อมูลที่ต้องอ่านจากดิสก์ ทำให้คำสั่งค้นหาและจัดเรียงข้อมูลทำงานได้รวดเร็วขึ้นอย่างเห็นได้ชัด.\n",
            "- โดยเฉพาะเมื่อตารางมีข้อมูลหลายล้านแถวและมีการกรองเงื่อนไขซับซ้อน.\n",
            "- นอกจากนี้ผู้ดูแลระบบควรวิเคราะห์แผนการคิวรีด้วย `EXPLAIN ANALYZE` อย่างสม่ำเสมอเพื่อให้ดัชนีทำงานคุ้มค่ากับพื้นที่จัดเก็บและไม่กระทบความเร็วในการเขียนข้อมูล."
        );

        assert_eq!(dedup.check_and_insert(prompt, plain_answer), DedupDecision::Keep);
        assert_eq!(
            dedup.check_and_insert(prompt, markdown_wrapped),
            DedupDecision::NearDuplicate
        );
        assert_eq!(
            dedup.check_and_insert(prompt, markdown_heading_and_bullets),
            DedupDecision::NearDuplicate
        );
    }

    #[test]
    fn distinct_code_snippets_with_similar_structure_are_kept() {
        let mut dedup = Deduplicator::new(true, true, 0.90);

        let rust_sum = (
            "Write a Rust helper that sums all positive integers in a slice.",
            "```rust\npub fn sum_positive(values: &[i64]) -> i64 {\n    let mut total = 0;\n    for &v in values {\n        if v > 0 {\n            total += v;\n        }\n    }\n    total\n}\n```",
        );
        let rust_product = (
            "Write a Rust helper that multiplies all non-zero integers in a slice.",
            "```rust\npub fn product_nonzero(values: &[i64]) -> i64 {\n    let mut product = 1;\n    for &v in values {\n        if v != 0 {\n            product *= v;\n        }\n    }\n    product\n}\n```",
        );
        let py_square = (
            "Write a Python helper that computes element squares with exponentiation.",
            "```python\ndef square_values(items):\n    out = []\n    for x in items:\n        out.append(x ** 2)\n    return out\n```",
        );
        let py_double = (
            "Write a Python helper that doubles each element using multiplication.",
            "```python\ndef double_values(items):\n    out = []\n    for x in items:\n        out.append(x * 2)\n    return out\n```",
        );

        for (prompt, answer) in [rust_sum, rust_product, py_square, py_double] {
            assert_eq!(
                dedup.check_and_insert(prompt, answer),
                DedupDecision::Keep,
                "distinct code snippet should be kept: {prompt}"
            );
        }

        // Same fenced code block with only prose markdown formatting noise IS a near-duplicate.
        let rust_sum_prose_md = (
            "**Write a Rust helper** that sums all positive integers in a slice.",
            rust_sum.1,
        );
        assert_eq!(
            dedup.check_and_insert(rust_sum_prose_md.0, rust_sum_prose_md.1),
            DedupDecision::NearDuplicate
        );

        // Code operators, dunder-like intraword underscores, and decimals stay distinct outside fences.
        assert_ne!(
            simhash64("def f(x): return x ** 2"),
            simhash64("def f(x): return x * 2")
        );
        assert_ne!(simhash64("foo__bar"), simhash64("foobar"));
        assert_ne!(simhash64("threshold = 0.90"), simhash64("threshold = 090"));
    }

    #[test]
    fn mixed_thai_english_cjk_emoji_and_100kb_stress_safety() {
        // Arbitrary Unicode edge cases must never panic.
        let unicode_samples = [
            "",
            "   \t\r\n\u{00A0}\u{3000} ",
            "**",
            "___",
            "...",
            "---",
            "ก\u{0E34}\u{0E48}\u{0E49}\u{0E4C}", // stacked Thai combining marks
            "น้ำหนัก ผู้ใหญ่ ก\u{0E33} น\u{0E4D}\u{0E32}",
            "🚀🔥🇹🇭👨‍👩‍👧‍👦👍🏽1️⃣",
            "İ İstanbul ß", // 1-to-many Unicode lowercase expansion
            "数据库索引优化。データベース最適化。데이터베이스 최적화.",
            "```rust\nfn unclosed_fence(x: i32) -> i32 { x + 1 }",
        ];
        for sample in unicode_samples {
            let h1 = simhash64(sample);
            let h2 = simhash64(sample);
            assert_eq!(h1, h2);
            assert_eq!(exact_hash(sample, sample).len(), 64);
        }

        // 100KB+ multilingual + Thai combining + emoji + CJK + markdown + fenced code stress test.
        let chunk = "ระบบฐานข้อมูล **PanyaForge** น้ำหนัก ผู้ใหญ่ 🇹🇭👨‍👩‍👧‍👦🚀 数据库索引优化 データベース最適化\n";
        let huge = chunk.repeat(600);
        assert!(huge.len() > 100_000, "stress input should exceed 100KB");

        let huge_fp = simhash64(&huge);
        assert_ne!(huge_fp, 0);

        let huge_with_trailing_noise = format!("{huge}   \t  .\n");
        assert_eq!(simhash64(&huge_with_trailing_noise), huge_fp);

        let mut dedup = Deduplicator::new(true, true, 0.90);
        let prompt = "สรุปประสิทธิภาพระบบ 🚀 **Thai + EN + CJK**";
        assert_eq!(dedup.check_and_insert(prompt, &huge), DedupDecision::Keep);
        assert_eq!(
            dedup.check_and_insert(prompt, &huge),
            DedupDecision::ExactDuplicate
        );
        assert_eq!(
            dedup.check_and_insert(prompt, &huge_with_trailing_noise),
            DedupDecision::NearDuplicate
        );
    }

    #[test]
    fn stress_2000_multilingual_pairs_deterministic_and_unique_kept() {
        use std::fmt::Write as _;

        enum PairKind {
            Unique,
            ExactDup,
            NearDup,
        }

        const UNIQUE_COUNT: usize = 2_000;
        const EXACT_DUP_COUNT: usize = 200;
        const NEAR_DUP_COUNT: usize = 200;

        const THAI_WORDS: [&str; 32] = [
            "ระบบฐานข้อมูล",
            "เครือข่าย",
            "ปัญญาประดิษฐ์",
            "การประมวลผล",
            "ความปลอดภัย",
            "เซิร์ฟเวอร์",
            "ดัชนีค้นหา",
            "อัลกอริทึม",
            "สถาปัตยกรรม",
            "โครงสร้างข้อมูล",
            "หน่วยความจำ",
            "ประสิทธิภาพ",
            "การเข้ารหัส",
            "การจัดเก็บ",
            "การวิเคราะห์",
            "ภาษาไทย",
            "ต้มยำกุ้ง",
            "ดาราศาสตร์",
            "การลงทุน",
            "เกษตรกรรม",
            "พลังงานสะอาด",
            "คมนาคม",
            "สาธารณสุข",
            "การศึกษา",
            "ประวัติศาสตร์",
            "วรรณกรรม",
            "เศรษฐกิจ",
            "เทคโนโลยี",
            "วิศวกรรม",
            "ชีววิทยา",
            "ภูมิศาสตร์",
            "คณิตศาสตร์",
        ];

        const EN_WORDS: [&str; 32] = [
            "database",
            "compiler",
            "scheduler",
            "protocol",
            "snapshot",
            "pipeline",
            "topology",
            "allocator",
            "checksum",
            "iterator",
            "telemetry",
            "orchestrator",
            "ledger",
            "consensus",
            "warehouse",
            "gradient",
            "tokenizer",
            "checkpoint",
            "inference",
            "quantization",
            "astronomy",
            "botany",
            "hydrology",
            "metallurgy",
            "acoustics",
            "cartography",
            "logistics",
            "ergonomics",
            "catalysis",
            "photonics",
            "geophysics",
            "kinematics",
        ];

        const CODE_LANGS: [&str; 4] = ["rust", "python", "typescript", "go"];

        fn next_u64(state: &mut u64) -> u64 {
            *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn append_words(buf: &mut String, state: &mut u64, words: &[&str], count: usize) {
            for _ in 0..count {
                let r = next_u64(state);
                let word = words[(r as usize) % words.len()];
                let tag = (r >> 16) as u16;
                let _ = write!(buf, " {word}{tag:04x}");
            }
        }

        fn append_mixed_words(buf: &mut String, state: &mut u64, count: usize) {
            for _ in 0..count {
                let r = next_u64(state);
                let word = if r & 1 == 0 {
                    EN_WORDS[((r >> 1) as usize) % EN_WORDS.len()]
                } else {
                    THAI_WORDS[((r >> 1) as usize) % THAI_WORDS.len()]
                };
                let tag = (r >> 16) as u16;
                let _ = write!(buf, " {word}{tag:04x}");
            }
        }

        fn make_unique_pair(i: usize) -> (String, String) {
            let mut state = (i as u64)
                .wrapping_add(1)
                .wrapping_mul(0x517c_c1b7_2722_0a95);
            match i % 3 {
                0 => {
                    let mut prompt = format!("คำถาม{i}");
                    append_words(&mut prompt, &mut state, &THAI_WORDS, 12);
                    let mut line1 = format!("คำตอบ{i}");
                    append_words(&mut line1, &mut state, &THAI_WORDS, 12);
                    let mut line2 = format!("รายละเอียด{i}");
                    append_words(&mut line2, &mut state, &THAI_WORDS, 12);
                    (prompt, format!("{line1}\n{line2}"))
                }
                1 => {
                    let mut prompt = format!("question{i}");
                    append_words(&mut prompt, &mut state, &EN_WORDS, 12);
                    let mut line1 = format!("answer{i}");
                    append_words(&mut line1, &mut state, &EN_WORDS, 12);
                    let mut line2 = format!("summary{i}");
                    append_words(&mut line2, &mut state, &EN_WORDS, 12);
                    (prompt, format!("{line1}\n{line2}"))
                }
                _ => {
                    let lang = CODE_LANGS[i % CODE_LANGS.len()];
                    let mut prompt = format!("code{i}");
                    append_mixed_words(&mut prompt, &mut state, 10);
                    let mut prose = format!("impl{i}");
                    append_mixed_words(&mut prose, &mut state, 10);

                    let r1 = next_u64(&mut state);
                    let r2 = next_u64(&mut state);
                    let r3 = next_u64(&mut state);
                    let fn_word = EN_WORDS[(r1 as usize) % EN_WORDS.len()];
                    let fn_tag = (r1 >> 16) as u16;
                    let fn_name = format!("{fn_word}_{fn_tag:04x}_{i}");
                    let var_word = EN_WORDS[(r2 as usize) % EN_WORDS.len()];
                    let var_tag = (r2 >> 16) as u16;
                    let var_name = format!("{var_word}_{var_tag:04x}");
                    let v2 = r2 as u32;
                    let v3 = r3 as u32;
                    let answer = format!(
                        "{prose}\n```{lang}\nfn {fn_name}(input: u64) -> u64 {{\n    let {var_name} = input.wrapping_add({v2:#x});\n    {var_name} ^ {v3:#x}\n}}\n```"
                    );
                    (prompt, answer)
                }
            }
        }

        fn wrap_first_token(line: &str, open: &str, close: &str) -> String {
            match line.split_once(' ') {
                Some((first, rest)) => format!("{open}{first}{close} {rest}"),
                None => format!("{open}{line}{close}"),
            }
        }

        fn make_exact_dup(prompt: &str, answer: &str, k: usize) -> (String, String) {
            if k & 1 == 0 {
                (prompt.to_string(), answer.to_string())
            } else {
                let p = format!(
                    "  \t{} \n ",
                    prompt.to_ascii_uppercase().replace(' ', "   \t ")
                );
                let a = format!(
                    "\n  {}  \r\n",
                    answer.to_ascii_uppercase().replace(' ', "  ")
                );
                (p, a)
            }
        }

        fn make_minor_markdown_dup(prompt: &str, answer: &str, k: usize) -> (String, String) {
            let (first_line, rest) = answer
                .split_once('\n')
                .expect("generated answer must have at least two lines");
            match k % 5 {
                0 => (
                    format!("{}...", wrap_first_token(prompt, "**", "**")),
                    format!("{}.\n{rest}", wrap_first_token(first_line, "`", "`")),
                ),
                1 => (
                    format!("### {prompt}."),
                    format!("{}。\n{rest}", wrap_first_token(first_line, "__", "__")),
                ),
                2 => (
                    format!("> {prompt}"),
                    format!("- {}\n---\n{rest}", wrap_first_token(first_line, "`", "`")),
                ),
                3 => (
                    format!("* {}", wrap_first_token(prompt, "*", "*")),
                    format!("## {}\n{rest}", wrap_first_token(first_line, "~~", "~~")),
                ),
                _ => (
                    format!("> ## {}...", wrap_first_token(prompt, "_", "_")),
                    format!("• {first_line}\n{}", rest.replace("```", "~~~")),
                ),
            }
        }

        let unique_pairs: Vec<(String, String)> = (0..UNIQUE_COUNT).map(make_unique_pair).collect();
        let mut stream: Vec<(PairKind, String, String)> =
            Vec::with_capacity(UNIQUE_COUNT + EXACT_DUP_COUNT + NEAR_DUP_COUNT);

        for (p, a) in &unique_pairs {
            stream.push((PairKind::Unique, p.clone(), a.clone()));
        }
        for k in 0..EXACT_DUP_COUNT {
            let (orig_p, orig_a) = &unique_pairs[k * 10];
            let (dup_p, dup_a) = make_exact_dup(orig_p, orig_a, k);
            stream.push((PairKind::ExactDup, dup_p, dup_a));
        }
        for k in 0..NEAR_DUP_COUNT {
            let (orig_p, orig_a) = &unique_pairs[k * 10 + 1];
            let (near_p, near_a) = make_minor_markdown_dup(orig_p, orig_a, k);
            assert_ne!(
                exact_hash(orig_p, orig_a),
                exact_hash(&near_p, &near_a),
                "minor-markdown variant {k} must not collapse to exact duplicate"
            );
            stream.push((PairKind::NearDup, near_p, near_a));
        }

        let mut dedup_a = Deduplicator::new(true, true, 0.90);
        let mut dedup_b = Deduplicator::new(true, true, 0.90);
        let decisions_a: Vec<DedupDecision> = stream
            .iter()
            .map(|(_, p, a)| dedup_a.check_and_insert(p, a))
            .collect();
        let decisions_b: Vec<DedupDecision> = stream
            .iter()
            .map(|(_, p, a)| dedup_b.check_and_insert(p, a))
            .collect();
        assert_eq!(
            decisions_a, decisions_b,
            "two fresh Deduplicator instances must produce identical decisions"
        );

        let mut unique_kept = 0usize;
        let mut exact_rejected = 0usize;
        let mut exact_kept = 0usize;
        let mut near_rejected = 0usize;
        let mut near_kept = 0usize;

        for ((kind, _, _), &decision) in stream.iter().zip(&decisions_a) {
            match kind {
                PairKind::Unique => {
                    if decision == DedupDecision::Keep {
                        unique_kept += 1;
                    }
                }
                PairKind::ExactDup => match decision {
                    DedupDecision::ExactDuplicate => exact_rejected += 1,
                    DedupDecision::Keep => exact_kept += 1,
                    DedupDecision::NearDuplicate => {}
                },
                PairKind::NearDup => match decision {
                    DedupDecision::NearDuplicate => near_rejected += 1,
                    DedupDecision::Keep => near_kept += 1,
                    DedupDecision::ExactDuplicate => {}
                },
            }
        }

        assert!(
            unique_kept >= 1_995,
            "expected near-100% retention of {UNIQUE_COUNT} unique pairs, kept {unique_kept}"
        );
        assert_eq!(exact_kept, 0, "no exact duplicate should be kept");
        assert!(
            exact_rejected >= 199,
            "expected accurate exact-duplicate rejection, got {exact_rejected}/{EXACT_DUP_COUNT}"
        );
        assert_eq!(near_kept, 0, "no minor-markdown near-duplicate should be kept");
        assert_eq!(
            near_rejected, NEAR_DUP_COUNT,
            "all {NEAR_DUP_COUNT} minor-markdown near-duplicates must be rejected"
        );

        // Extreme near_threshold values must never panic and must remain deterministic.
        let extreme_thresholds = [
            -1.0,
            0.0,
            0.5,
            1.0,
            2.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let mut probe_stream: Vec<(String, String)> = Vec::with_capacity(52);
        probe_stream.extend_from_slice(&unique_pairs[..30]);
        for (k, (p, a)) in unique_pairs.iter().take(10).enumerate() {
            probe_stream.push(make_exact_dup(p, a, k));
        }
        for (k, (p, a)) in unique_pairs.iter().skip(10).take(10).enumerate() {
            probe_stream.push(make_minor_markdown_dup(p, a, k));
        }
        probe_stream.push((String::new(), String::new()));
        probe_stream.push(("ก".to_string(), "ก".to_string()));

        for threshold in extreme_thresholds {
            let max_hamming = threshold_to_max_hamming(threshold);
            assert!(
                max_hamming <= 32,
                "threshold {threshold} produced out-of-range max_hamming {max_hamming}"
            );

            let mut d1 = Deduplicator::new(true, true, threshold);
            let mut d2 = Deduplicator::new(true, true, threshold);
            let out1: Vec<DedupDecision> = probe_stream
                .iter()
                .map(|(p, a)| d1.check_and_insert(p, a))
                .collect();
            let out2: Vec<DedupDecision> = probe_stream
                .iter()
                .map(|(p, a)| d2.check_and_insert(p, a))
                .collect();
            assert_eq!(
                out1, out2,
                "decisions must be deterministic for extreme near_threshold={threshold}"
            );
            assert_eq!(
                out1[0],
                DedupDecision::Keep,
                "first pair must be kept for near_threshold={threshold}"
            );
            assert_eq!(
                out1[30],
                DedupDecision::ExactDuplicate,
                "exact duplicate of first pair must be rejected for near_threshold={threshold}"
            );
            if max_hamming == 0 {
                let kept = out1[..30]
                    .iter()
                    .filter(|&&d| d == DedupDecision::Keep)
                    .count();
                assert_eq!(
                    kept, 30,
                    "all 30 distinct probe pairs should be kept at threshold={threshold}"
                );
                let near_caught = out1[40..50]
                    .iter()
                    .filter(|&&d| d == DedupDecision::NearDuplicate)
                    .count();
                assert_eq!(
                    near_caught, 10,
                    "all 10 minor-markdown probe dups should be caught at threshold={threshold}"
                );
            }
        }
    }
}
