//! Phase 63: Pure Rust Thai-English Compound & Technical Tokenizer v2.
//!
//! Provides deterministic, zero-C-dependency bilingual Thai-English morphological
//! segmentation with:
//! - Safe stripping of zero-width/BiDi stealth characters (`\u{200B}`, `\u{FEFF}`,
//!   `\u{202E}`, etc.), stacked combining-mark capping, Unicode NFC normalization,
//!   and Thai decomposed Sara Am (`\u{0E4D}\u{0E32}` -> `\u{0E33}`) composition
//!   while tracking valid UTF-8 byte offsets in the original input string.
//! - Global dynamic-programming (minimum-OOV, minimum-word-count, longest-match
//!   tie-broken) Thai segmentation over a curated Pure Rust built-in Thai
//!   technical, engineering, Second Brain, and general lexicon (240+ entries)
//!   backed by a compact character trie.
//! - Syllable-aware Thai fallback for out-of-vocabulary (OOV) spans.
//! - Clean Thai-English code-switch splitting (e.g., `"รันcargo testไม่ผ่าน"` ->
//!   `["รัน", "cargo", "test", "ไม่", "ผ่าน"]`) and code-identifier/path
//!   preservation (e.g., `"แก้bugในsrc/ui.rs"` -> `["แก้", "bug", "ใน", "src/ui.rs"]`).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

/// Maximum combining marks retained per Thai grapheme cluster to prevent
/// adversarial combining-mark flooding.
const MAX_THAI_COMBINING_PER_CLUSTER: usize = 4;

/// Maximum consecutive non-Thai combining marks retained per base character.
const MAX_NON_THAI_COMBINING: usize = 8;

/// Maximum total tokens emitted for a single input to bound memory/CPU on
/// pathological payloads.
const MAX_MORPH_TOKENS: usize = 16_384;

/// Symbol-bearing technical tokens preserved intact on valid boundaries.
const SPECIAL_CODE_TOKENS: &[&str] = &["c++", "g++", "c#", "f#", ".net"];

/// Curated Pure Rust built-in Thai technical, software engineering, Second Brain,
/// business, and high-frequency structural lexicon (250+ entries).
///
/// Entries are intentionally kept clean so compound concepts (e.g., `ฐานข้อมูล`,
/// `ความจำระยะสั้น`, `ข้อผิดพลาด`) match as single units while productive negation
/// (`ไม่` + `ผ่าน`) splits cleanly into morphological components.
const BUILTIN_THAI_LEXICON: &[&str] = &[
    // --- Core Tech, AI, RAG & Second Brain ---
    "ปัญญาประดิษฐ์",
    "ระบบค้นหา",
    "ระบบฐานข้อมูล",
    "ระบบเครือข่าย",
    "ระบบปฏิบัติการ",
    "ระบบคลาวด์",
    "ระบบล่ม",
    "ระบบคิว",
    "ระบบ",
    "ความจำระยะสั้น",
    "ความจำระยะยาว",
    "หน่วยความจำ",
    "ความจำ",
    "ความทรงจำ",
    "สมองที่สอง",
    "กราฟความรู้",
    "ฐานความรู้",
    "ความรู้",
    "ฐานข้อมูล",
    "ชุดข้อมูล",
    "คลังข้อมูล",
    "โครงสร้างข้อมูล",
    "ข้อมูลส่วนบุคคล",
    "ข้อมูลลับ",
    "ข้อมูล",
    "ดาต้าเบส",
    "สคีมา",
    "ตาราง",
    "ดัชนี",
    "ธุรกรรม",
    "ค้นคืนข้อมูล",
    "ค้นคืน",
    "ค้นหา",
    "สืบค้น",
    "เรียกคืน",
    "ทดสอบ",
    "การทดสอบ",
    "ชุดทดสอบ",
    "เทส",
    "ประเมินผล",
    "ตรวจสอบ",
    "ตรวจจับ",
    "ยืนยันตัวตน",
    "การยืนยันตัวตน",
    "พิสูจน์ตัวตน",
    "ยืนยัน",
    "แก้ไขบั๊ก",
    "แก้บั๊ก",
    "แก้ปัญหา",
    "แก้โค้ด",
    "แก้ไข",
    "แก้",
    "ซ่อมแซม",
    "ซ่อม",
    "ปรับปรุง",
    "ปรับแต่ง",
    "พัฒนา",
    "ปัญหา",
    "ข้อผิดพลาด",
    "จุดบกพร่อง",
    "บั๊ก",
    "ช่องโหว่",
    "คอขวด",
    "เหตุขัดข้อง",
    "อาการถดถอย",
    "สาเหตุ",
    "คำเตือน",
    "เชื่อมต่อ",
    "การเชื่อมต่อ",
    "เครือข่าย",
    "เน็ตเวิร์ก",
    "เซิร์ฟเวอร์",
    "แบ็กเอนด์",
    "ฟรอนต์เอนด์",
    "เกตเวย์",
    "พร็อกซี",
    "พอร์ต",
    "ซ็อกเก็ต",
    "เส้นทาง",
    "เอ็นด์พอยต์",
    "เอพีไอ",
    "คลาวด์",
    "โลคอล",
    "ออฟไลน์",
    "ออนไลน์",
    "สรุปผล",
    "สรุป",
    "บันทึก",
    "จดบันทึก",
    "รายงาน",
    "เอกสาร",
    "คู่มือ",
    "โครงสร้าง",
    "สถาปัตยกรรม",
    "บริบท",
    "แผนภาพ",
    "พจนานุกรม",
    "อภิธานศัพท์",
    "คำศัพท์",
    "โมเดลภาษา",
    "โมเดล",
    "เอไอ",
    "เอเจนต์",
    "เวิร์กโฟลว์",
    "ไปป์ไลน์",
    "อัลกอริทึม",
    "พารามิเตอร์",
    "ฟังก์ชัน",
    "อินเทอร์เฟซ",
    "โมดูล",
    "แพ็กเกจ",
    "ไลบรารี",
    "เฟรมเวิร์ก",
    "คอนเทนเนอร์",
    "ด็อกเกอร์",
    "คูเบอร์เนติส",
    "คลัสเตอร์",
    "เวกเตอร์",
    "เอ็มเบดดิง",
    "โทเคน",
    "โทเค็น",
    "พรอมต์",
    "ซอร์สโค้ด",
    "โค้ด",
    "ไฟล์",
    "โฟลเดอร์",
    "ไดเรกทอรี",
    "โปรเจกต์",
    "โครงการ",
    "แบรนช์",
    "คอมมิต",
    "เมิร์จ",
    "รีลีส",
    "เวอร์ชัน",
    "ดีพลอย",
    "อัปเดต",
    "อัปเกรด",
    "ดาวน์โหลด",
    "อัปโหลด",
    "ติดตั้ง",
    "การตั้งค่า",
    "ตั้งค่า",
    "คอนฟิก",
    "รัน",
    "คอมไพล์",
    "บิลด์",
    "ดีบัก",
    "แคช",
    "ล็อกอิน",
    "ล็อกเอาต์",
    "ล็อก",
    "สแนปช็อต",
    "สำรองข้อมูล",
    "แบ็กอัป",
    "กู้คืนข้อมูล",
    "กู้คืน",
    "ย้ายข้อมูล",
    "ซิงค์",
    "ประสิทธิภาพ",
    "ความปลอดภัย",
    "ความเร็ว",
    "ความหน่วง",
    "ความแม่นยำ",
    "ความเสถียร",
    "ความพร้อมใช้งาน",
    "ความเป็นส่วนตัว",
    "ความลับ",
    "รหัสผ่าน",
    "คีย์",
    "กุญแจ",
    "เข้ารหัส",
    "ถอดรหัส",
    "แฮช",
    "สิทธิ์การเข้าถึง",
    "สิทธิ์",
    "ขอบเขต",
    "เนมสเปซ",
    "แซนด์บ็อกซ์",
    "รั่วไหล",
    "ป้องกัน",
    "แจ้งเตือน",
    "เฝ้าระวัง",
    "มอนิเตอร์",
    "ติดตาม",
    "วิเคราะห์",
    "ประมวลผล",
    "การเรียนรู้",
    "เรียนรู้",
    "การเทรน",
    "เทรน",
    "อัตโนมัติ",
    "ตัดสินใจ",
    "วางแผน",
    "จัดการ",
    "ควบคุม",
    "ทำงาน",
    "ประสานงาน",
    "ใช้งาน",
    "เรียกใช้",
    "จัดเก็บ",
    "จัดอันดับ",
    "จัดหมวดหมู่",
    "จำแนก",
    "กรอง",
    "สร้าง",
    "ลบ",
    "เพิ่ม",
    "เปลี่ยน",
    "อ่าน",
    "เขียน",
    "ส่ง",
    "รับ",
    "เก็บ",
    "แปลง",
    "แยก",
    "รวม",
    "ตัดคำ",
    "คำนวณ",
    "แสดงผล",
    "โหลด",
    "ค้าง",
    "ล่ม",
    "ช้า",
    "เร็ว",
    "ผ่าน",
    "พัง",
    "หมดเวลา",
    "ล้าสมัย",
    "ปัจจุบัน",
    // --- General, Business & Structural Thai Words ---
    "เครื่องมือ",
    "เครื่อง",
    "อุปกรณ์",
    "การ์ดจอ",
    "ซอฟต์แวร์",
    "ฮาร์ดแวร์",
    "ผู้ใช้งาน",
    "ผู้ใช้",
    "ผู้พัฒนา",
    "นักพัฒนา",
    "ทีมงาน",
    "ทีม",
    "ลูกค้า",
    "บริษัท",
    "องค์กร",
    "ธุรกิจ",
    "ภารกิจ",
    "เป้าหมาย",
    "แผนงาน",
    "ขั้นตอน",
    "วิธีการ",
    "วิธี",
    "คำสั่ง",
    "คำถาม",
    "คำตอบ",
    "ข้อความ",
    "ประโยค",
    "ภาษาไทย",
    "ภาษาอังกฤษ",
    "ภาษา",
    "ตัวอักษร",
    "ตัวเลข",
    "หมายเลข",
    "เวลา",
    "วันที่",
    "ชั่วโมง",
    "นาที",
    "วินาที",
    "วัน",
    "เดือน",
    "ปี",
    "ครั้ง",
    "รอบ",
    "ระดับ",
    "สถานะ",
    "ผลลัพธ์",
    "จำนวน",
    "ขนาด",
    "รูปแบบ",
    "ประเภท",
    "ชนิด",
    "หมวดหมู่",
    "กลุ่ม",
    "รายการ",
    "หัวข้อ",
    "เนื้อหา",
    "รายละเอียด",
    "เงื่อนไข",
    "นโยบาย",
    "มาตรฐาน",
    "คุณภาพ",
    "ต้นทุน",
    "ราคา",
    "งบประมาณ",
    "รายได้",
    "กำไร",
    "บัญชี",
    "การเงิน",
    "ตลาด",
    "บริการ",
    "ผลิตภัณฑ์",
    "สินค้า",
    "งาน",
    "ไม่",
    "ได้",
    "ที่",
    "ใน",
    "ของ",
    "และ",
    "หรือ",
    "แต่",
    "กับ",
    "จาก",
    "ไป",
    "มา",
    "ให้",
    "เป็น",
    "มี",
    "อยู่",
    "จะ",
    "ก็",
    "คือ",
    "ว่า",
    "นี้",
    "นั้น",
    "แล้ว",
    "ยัง",
    "ต้อง",
    "ควร",
    "อาจ",
    "สามารถ",
    "ช่วย",
    "ลอง",
    "ดู",
    "หา",
    "พบ",
    "เกิด",
    "ทำให้",
    "เพื่อ",
    "เมื่อ",
    "เพราะ",
    "ถ้า",
    "หาก",
    "โดย",
    "ตาม",
    "ระหว่าง",
    "สำหรับ",
    "เกี่ยวกับ",
    "ทั้งหมด",
    "ทุก",
    "บาง",
    "หลาย",
    "ใหม่",
    "เก่า",
    "หลัก",
    "รอง",
    "แรก",
    "สุดท้าย",
    "ก่อน",
    "หลัง",
    "บน",
    "ล่าง",
    "หน้า",
    "จริง",
    "ผิด",
    "ถูก",
    "ดี",
    "มาก",
    "น้อย",
    "สูง",
    "ต่ำ",
    "ใหญ่",
    "เล็ก",
    "ยาว",
    "สั้น",
    "เต็ม",
    "ว่าง",
    "การ",
    "ความ",
    "ผู้",
    "นัก",
    "ตัว",
    "ค่า",
    "กฎ",
    "ขอบคุณ",
    "สวัสดี",
    "ครับ",
    "ค่ะ",
    "คะ",
    "นะ",
    "หน่อย",
    "ด้วย",
    "เลย",
    "กัน",
    "เอง",
    "แค่",
    "เพียง",
    "เช่น",
    "ได้แก่",
    "ตัวอย่าง",
    "หมายเหตุ",
];

/// Classification of a bilingual morphological token emitted by [`segment_thai_en`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MorphTokenKind {
    ThaiWord,
    EnglishWord,
    CodeIdentifier,
    Number,
    MixedCompound,
}

/// A single segmented token with its normalized text, classification, and
/// UTF-8-safe byte span (`byte_start..byte_end`) in the original input string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MorphToken {
    pub text: String,
    pub kind: MorphTokenKind,
    pub byte_start: usize,
    pub byte_end: usize,
}

/// Compact deterministic character trie used for linear-time DP Thai segmentation.
#[derive(Debug, Default, Clone)]
struct TrieNode {
    children: BTreeMap<char, usize>,
    is_word: bool,
}

#[derive(Debug, Clone)]
struct LexiconTrie {
    nodes: Vec<TrieNode>,
    word_count: usize,
}

impl LexiconTrie {
    fn new() -> Self {
        Self {
            nodes: vec![TrieNode::default()],
            word_count: 0,
        }
    }

    fn insert(&mut self, word: &str) {
        let normalized = normalize_thai_en_text(word);
        let trimmed = normalized.trim();
        if trimmed.is_empty() {
            return;
        }
        let mut node_idx = 0usize;
        for ch in trimmed.chars() {
            let next_idx = if let Some(&existing) = self.nodes[node_idx].children.get(&ch) {
                existing
            } else {
                let new_idx = self.nodes.len();
                self.nodes.push(TrieNode::default());
                self.nodes[node_idx].children.insert(ch, new_idx);
                new_idx
            };
            node_idx = next_idx;
        }
        if !self.nodes[node_idx].is_word {
            self.nodes[node_idx].is_word = true;
            self.word_count += 1;
        }
    }

    fn contains(&self, word: &str) -> bool {
        let mut node_idx = 0usize;
        for ch in word.chars() {
            let Some(&next_idx) = self.nodes[node_idx].children.get(&ch) else {
                return false;
            };
            node_idx = next_idx;
        }
        self.nodes[node_idx].is_word
    }

    /// Return all cluster-end indices `end > start` such that `clusters[start..end]`
    /// forms a lexicon word.
    fn match_cluster_ends(&self, clusters: &[ThaiCluster], start: usize) -> Vec<usize> {
        let mut matches = Vec::new();
        let mut node_idx = 0usize;

        for (offset, cluster) in clusters[start..].iter().enumerate() {
            for ch in cluster.text.chars() {
                let Some(&next_idx) = self.nodes[node_idx].children.get(&ch) else {
                    return matches;
                };
                node_idx = next_idx;
            }
            if self.nodes[node_idx].is_word {
                matches.push(start + offset + 1);
            }
        }

        matches
    }
}

fn builtin_trie() -> &'static LexiconTrie {
    static TRIE: OnceLock<LexiconTrie> = OnceLock::new();
    TRIE.get_or_init(|| {
        let mut trie = LexiconTrie::new();
        for &word in BUILTIN_THAI_LEXICON {
            trie.insert(word);
        }
        trie
    })
}

/// Returns the number of unique normalized words in the curated Pure Rust built-in
/// Thai technical + general lexicon.
pub fn builtin_thai_lexicon_len() -> usize {
    builtin_trie().word_count
}

/// Returns `true` if `word` (after NFC/invisible normalization) is present in the
/// built-in Thai lexicon.
pub fn is_builtin_thai_word(word: &str) -> bool {
    let normalized = normalize_thai_en_text(word);
    builtin_trie().contains(normalized.trim())
}

/// Returns `true` for zero-width spaces, BOM, soft hyphen, and BiDi stealth controls.
#[inline]
pub fn is_stealth_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{061C}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2069}'
            | '\u{FEFF}'
    )
}

#[inline]
fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

#[inline]
fn is_thai_digit(ch: char) -> bool {
    ('\u{0E50}'..='\u{0E59}').contains(&ch)
}

#[inline]
fn is_thai_punct(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E2F}' | '\u{0E3F}' | '\u{0E46}' | '\u{0E4F}' | '\u{0E5A}' | '\u{0E5B}'
    )
}

#[inline]
fn is_thai_letter_or_mark(ch: char) -> bool {
    is_thai_char(ch) && !is_thai_punct(ch) && !is_thai_digit(ch)
}

#[inline]
fn is_thai_consonant(ch: char) -> bool {
    ('\u{0E01}'..='\u{0E2E}').contains(&ch)
}

#[inline]
fn is_thai_leading_vowel(ch: char) -> bool {
    matches!(ch, '\u{0E40}'..='\u{0E44}')
}

#[inline]
fn is_thai_combining(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E31}' | '\u{0E33}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}'
    )
}

#[inline]
fn is_thai_tone_mark(ch: char) -> bool {
    matches!(ch, '\u{0E48}'..='\u{0E4B}')
}

#[inline]
fn is_latin_alnum(ch: char) -> bool {
    ch.is_alphanumeric() && !is_thai_char(ch)
}

#[inline]
fn is_compound_joiner(ch: char) -> bool {
    matches!(ch, '-' | '_')
}

#[inline]
fn is_code_connector(ch: char) -> bool {
    matches!(ch, '-' | '/' | '.' | '\\')
}

/// Normalized character carrying its valid UTF-8 byte range in the original input.
#[derive(Debug, Clone, Copy)]
struct NormChar {
    ch: char,
    orig_start: usize,
    orig_end: usize,
}

/// Normalize input text by stripping zero-width/BiDi stealth chars, capping stacked
/// combining marks, applying Unicode NFC, and composing decomposed Thai Sara Am
/// (`\u{0E4D}\u{0E32}` -> `\u{0E33}`), while preserving exact valid UTF-8 byte spans
/// back into the original `text`.
fn normalize_with_offsets(text: &str) -> Vec<NormChar> {
    if text.is_empty() {
        return Vec::new();
    }

    // Fast path for pure ASCII without stealth characters.
    if text.is_ascii() {
        return text
            .char_indices()
            .map(|(idx, ch)| NormChar {
                ch,
                orig_start: idx,
                orig_end: idx + 1,
            })
            .collect();
    }

    // Stage 1: Strip stealth chars and cap stacked combining marks while keeping
    // original UTF-8 byte boundaries.
    let mut cleaned: Vec<NormChar> = Vec::with_capacity(text.len());
    let mut consecutive_combining: usize = 0;

    for (idx, ch) in text.char_indices() {
        if is_stealth_char(ch) {
            continue;
        }
        let orig_end = idx + ch.len_utf8();
        if is_thai_combining(ch) {
            consecutive_combining += 1;
            if consecutive_combining > MAX_THAI_COMBINING_PER_CLUSTER {
                continue;
            }
        } else if unicode_normalization::char::is_combining_mark(ch) {
            consecutive_combining += 1;
            if consecutive_combining > MAX_NON_THAI_COMBINING {
                continue;
            }
        } else {
            consecutive_combining = 0;
        }
        cleaned.push(NormChar {
            ch,
            orig_start: idx,
            orig_end,
        });
    }

    // Stage 2: Group starter + combining marks (plus decomposed Sara Am sequences),
    // normalize each cluster with NFC + Sara Am composition, and retain exact valid
    // UTF-8 byte boundaries from the original input.
    let mut out: Vec<NormChar> = Vec::with_capacity(cleaned.len());
    let mut i = 0;
    let len = cleaned.len();

    while i < len {
        // Check if this is an ASCII char not followed by a non-ASCII combining mark.
        if cleaned[i].ch.is_ascii()
            && (i + 1 == len || !unicode_normalization::char::is_combining_mark(cleaned[i + 1].ch))
        {
            out.push(cleaned[i]);
            i += 1;
            continue;
        }

        // Collect starter + following combining marks.
        let group_start = i;
        i += 1;
        let mut saw_nikhahit = cleaned[group_start].ch == '\u{0E4D}';
        while i < len {
            let c = cleaned[i].ch;
            if is_thai_combining(c) || unicode_normalization::char::is_combining_mark(c) {
                if c == '\u{0E4D}' {
                    saw_nikhahit = true;
                }
                i += 1;
            } else if saw_nikhahit && c == '\u{0E32}' {
                // Consume Sara Aa (`\u{0E32}`) directly after Nikhahit (+ optional tone)
                // so it composes into Sara Am (`\u{0E33}`).
                i += 1;
                break;
            } else {
                break;
            }
        }

        let orig_start = cleaned[group_start].orig_start;
        let orig_end = cleaned[i - 1].orig_end;

        if i - group_start == 1 {
            // Single character: still run NFC in case it is a singleton NFC-mapped codepoint.
            let single_str = cleaned[group_start].ch.to_string();
            for ch in single_str.nfc() {
                out.push(NormChar {
                    ch,
                    orig_start,
                    orig_end,
                });
            }
            continue;
        }

        let raw_cluster: String = cleaned[group_start..i].iter().map(|nc| nc.ch).collect();
        let nfc_cluster: String = raw_cluster.nfc().collect();
        let composed = compose_thai_sara_am(&nfc_cluster);

        // If 1-to-1 length preserved without composition changes, retain finer per-char spans.
        let composed_chars: Vec<char> = composed.chars().collect();
        if composed_chars.len() == i - group_start
            && composed_chars
                .iter()
                .zip(cleaned[group_start..i].iter())
                .all(|(&a, b)| a == b.ch)
        {
            out.extend_from_slice(&cleaned[group_start..i]);
        } else {
            for ch in composed_chars {
                out.push(NormChar {
                    ch,
                    orig_start,
                    orig_end,
                });
            }
        }
    }

    out
}

/// Compose Thai decomposed Sara Am sequences (`\u{0E4D}\u{0E32}` -> `\u{0E33}`,
/// `\u{0E4D}<tone>\u{0E32}` -> `<tone>\u{0E33}`, and `<tone>\u{0E4D}\u{0E32}` -> `<tone>\u{0E33}`).
fn compose_thai_sara_am(input: &str) -> String {
    if !input.contains('\u{0E4D}') {
        return input.to_string();
    }
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '\u{0E4D}' {
            if i + 1 < chars.len() && chars[i + 1] == '\u{0E32}' {
                out.push('\u{0E33}');
                i += 2;
                continue;
            }
            if i + 2 < chars.len() && is_thai_tone_mark(chars[i + 1]) && chars[i + 2] == '\u{0E32}'
            {
                out.push(chars[i + 1]);
                out.push('\u{0E33}');
                i += 3;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Normalize text by stripping zero-width/BiDi stealth characters, capping stacked
/// combining marks, applying Unicode NFC, and composing Thai Sara Am.
pub fn normalize_thai_en_text(text: &str) -> String {
    normalize_with_offsets(text)
        .into_iter()
        .map(|nc| nc.ch)
        .collect()
}

/// A Thai grapheme cluster (1 base char + attached combining vowels/tone marks)
/// with exact original byte boundaries.
#[derive(Debug, Clone)]
struct ThaiCluster {
    text: String,
    base: char,
    has_combining_vowel: bool,
    has_sara_am: bool,
    has_thanthakhat: bool,
    byte_start: usize,
    byte_end: usize,
}

fn build_thai_clusters(slice: &[NormChar]) -> Vec<ThaiCluster> {
    let mut clusters: Vec<ThaiCluster> = Vec::with_capacity(slice.len());

    for &nc in slice {
        if is_thai_combining(nc.ch) {
            if let Some(last) = clusters.last_mut() {
                last.text.push(nc.ch);
                last.byte_end = nc.orig_end;
                if matches!(nc.ch, '\u{0E31}' | '\u{0E34}'..='\u{0E3A}' | '\u{0E47}') {
                    last.has_combining_vowel = true;
                }
                if nc.ch == '\u{0E33}' {
                    last.has_sara_am = true;
                }
                if nc.ch == '\u{0E4C}' {
                    last.has_thanthakhat = true;
                }
            }
            // Leading orphaned combining marks with no base are safely ignored.
        } else {
            clusters.push(ThaiCluster {
                text: nc.ch.to_string(),
                base: nc.ch,
                has_combining_vowel: false,
                has_sara_am: false,
                has_thanthakhat: false,
                byte_start: nc.orig_start,
                byte_end: nc.orig_end,
            });
        }
    }

    clusters
}

/// Segment an out-of-vocabulary (OOV) slice of Thai clusters using Thai
/// orthographic syllable cues (leading vowels `เ แ โ ใ ไ`, syllable-closing
/// vowels `ะ ำ า`, silent marker `์`, and onset-with-vowel detection).
fn segment_thai_oov_syllables(clusters: &[ThaiCluster], out: &mut Vec<MorphToken>) {
    let n = clusters.len();
    if n == 0 {
        return;
    }

    let mut cut_points: Vec<usize> = vec![0];
    let mut cur_start = 0usize;
    let mut i = 0usize;

    while i < n {
        let c = &clusters[i];
        let seg_len = i - cur_start;

        // Rule 1: Leading vowel (`เ แ โ ใ ไ`) begins a new syllable if we already
        // have at least one consonant in the current syllable.
        if is_thai_leading_vowel(c.base) && seg_len > 0 {
            let has_consonant_before = clusters[cur_start..i]
                .iter()
                .any(|cl| is_thai_consonant(cl.base));
            if has_consonant_before {
                cut_points.push(i);
                cur_start = i;
                i += 1;
                continue;
            }
        }

        // Rule 2: `ะ` (`\u{0E30}`), Sara Am (`\u{0E33}`), or silent marker `์` (`\u{0E4C}`)
        // closes the current syllable immediately after this cluster.
        if (c.base == '\u{0E30}' || c.has_sara_am || c.has_thanthakhat) && i + 1 < n {
            // Do not leave a trailing single bare consonant orphaned if it's the very last cluster
            // unless it carries a vowel/thanthakhat.
            let remaining = n - (i + 1);
            if remaining >= 2 || clusters[i + 1].has_combining_vowel || clusters[i + 1].has_sara_am
            {
                cut_points.push(i + 1);
                cur_start = i + 1;
                i += 1;
                continue;
            }
        }

        // Rule 3: A consonant carrying a combining vowel or immediately followed by `า`
        // starts a new syllable when the previous syllable already has a vowel nucleus
        // (e.g., `คาปูชิ` -> `คา` | `ปู` | `ชิ`).
        if seg_len >= 1 && is_thai_consonant(c.base) {
            let starts_new_nucleus = c.has_combining_vowel
                || c.has_sara_am
                || (i + 1 < n && clusters[i + 1].base == '\u{0E32}');
            let prev_has_nucleus = clusters[cur_start..i].iter().any(|cl| {
                cl.has_combining_vowel
                    || cl.has_sara_am
                    || is_thai_leading_vowel(cl.base)
                    || matches!(cl.base, '\u{0E30}' | '\u{0E32}')
            });
            if starts_new_nucleus && prev_has_nucleus {
                cut_points.push(i);
                cur_start = i;
                i += 1;
                continue;
            }
        }

        i += 1;
    }

    cut_points.push(n);

    for window in cut_points.windows(2) {
        let s = window[0];
        let e = window[1];
        if s >= e || out.len() >= MAX_MORPH_TOKENS {
            continue;
        }
        let mut text = String::new();
        for cl in &clusters[s..e] {
            text.push_str(&cl.text);
        }
        out.push(MorphToken {
            text,
            kind: MorphTokenKind::ThaiWord,
            byte_start: clusters[s].byte_start,
            byte_end: clusters[e - 1].byte_end,
        });
    }
}

/// DP step choice during Thai segmentation.
#[derive(Debug, Clone, Copy)]
struct DpState {
    oov_clusters: usize,
    word_count: usize,
    next_idx: usize,
    is_dict_match: bool,
}

/// Segment a contiguous run of Thai characters using globally optimal DP
/// (minimize OOV clusters, then minimize total word count, tie-breaking by
/// longest first match) with syllable-aware fallback on contiguous OOV spans.
fn segment_thai_run(slice: &[NormChar], trie: &LexiconTrie, out: &mut Vec<MorphToken>) {
    let clusters = build_thai_clusters(slice);
    let n = clusters.len();
    if n == 0 || out.len() >= MAX_MORPH_TOKENS {
        return;
    }

    // Bottom-up DP from n down to 0.
    let mut dp = vec![
        DpState {
            oov_clusters: usize::MAX,
            word_count: usize::MAX,
            next_idx: n,
            is_dict_match: false,
        };
        n + 1
    ];
    dp[n] = DpState {
        oov_clusters: 0,
        word_count: 0,
        next_idx: n,
        is_dict_match: false,
    };

    for i in (0..n).rev() {
        // Default OOV single-cluster step (coalesced later into syllable-aware spans).
        let mut best = DpState {
            oov_clusters: dp[i + 1].oov_clusters.saturating_add(1),
            word_count: dp[i + 1].word_count.saturating_add(1),
            next_idx: i + 1,
            is_dict_match: false,
        };

        let ends = trie.match_cluster_ends(&clusters, i);
        // Iterate longest-first so ties deterministically prefer the longest match.
        for &end in ends.iter().rev() {
            let cand_oov = dp[end].oov_clusters;
            let cand_words = dp[end].word_count.saturating_add(1);
            let better = (cand_oov, cand_words) < (best.oov_clusters, best.word_count)
                || ((cand_oov, cand_words) == (best.oov_clusters, best.word_count)
                    && (!best.is_dict_match || end > best.next_idx));
            if better {
                best = DpState {
                    oov_clusters: cand_oov,
                    word_count: cand_words,
                    next_idx: end,
                    is_dict_match: true,
                };
            }
        }

        dp[i] = best;
    }

    // Reconstruct optimal path, coalescing consecutive OOV steps for syllable-aware fallback.
    let mut i = 0usize;
    while i < n && out.len() < MAX_MORPH_TOKENS {
        let state = dp[i];
        if state.is_dict_match {
            let end = state.next_idx;
            let mut text = String::new();
            for cl in &clusters[i..end] {
                text.push_str(&cl.text);
            }
            out.push(MorphToken {
                text,
                kind: MorphTokenKind::ThaiWord,
                byte_start: clusters[i].byte_start,
                byte_end: clusters[end - 1].byte_end,
            });
            i = end;
        } else {
            let oov_start = i;
            while i < n && !dp[i].is_dict_match {
                i = dp[i].next_idx;
            }
            segment_thai_oov_syllables(&clusters[oov_start..i], out);
        }
    }
}

/// Try to match a symbol-bearing technical token (`c++`, `g++`, `c#`, `f#`, `.net`)
/// on valid boundaries, returning `(matched_len_in_norm_chars)`.
fn match_special_code_token(chars: &[NormChar], i: usize) -> Option<usize> {
    let first = chars[i].ch.to_ascii_lowercase();
    if !matches!(first, 'c' | 'g' | 'f' | '.') {
        return None;
    }
    if i > 0 {
        let prev = chars[i - 1].ch;
        if is_latin_alnum(prev) || prev == '_' {
            return None;
        }
    }

    for &tok in SPECIAL_CODE_TOKENS {
        let tok_len = tok.len();
        if i + tok_len > chars.len() {
            continue;
        }
        if tok.starts_with('.') && i > 0 && chars[i - 1].ch == '.' {
            continue;
        }
        let matched = tok.bytes().enumerate().all(|(offset, expected)| {
            chars[i + offset].ch.to_ascii_lowercase() == char::from(expected)
        });
        if !matched {
            continue;
        }
        if let Some(next_nc) = chars.get(i + tok_len) {
            let next = next_nc.ch;
            let blocked = if tok.ends_with("++") {
                (next.is_alphabetic() && !is_thai_char(next)) || next == '_' || next == '+'
            } else if tok.ends_with('#') {
                is_latin_alnum(next) || next == '_' || next == '#'
            } else {
                is_latin_alnum(next) || next == '_'
            };
            if blocked {
                continue;
            }
        }
        return Some(tok_len);
    }

    None
}

/// Try to consume a relative path prefix like `./` or `../` followed by a code segment.
fn starts_relative_code_path(chars: &[NormChar], i: usize) -> bool {
    let n = chars.len();
    if i + 2 < n && chars[i].ch == '.' && chars[i + 1].ch == '/' {
        let next = chars[i + 2].ch;
        return is_latin_alnum(next) || next == '_' || next == '.';
    }
    if i + 3 < n && chars[i].ch == '.' && chars[i + 1].ch == '.' && chars[i + 2].ch == '/' {
        let next = chars[i + 3].ch;
        return is_latin_alnum(next) || next == '_' || next == '.';
    }
    false
}

/// Consume a contiguous Latin/ASCII word, number, or code identifier starting at `start`.
fn scan_latin_or_code_end(chars: &[NormChar], start: usize) -> usize {
    let n = chars.len();
    let mut i = start;

    // Allow leading `./` or `../` for relative file paths.
    while i < n && chars[i].ch == '.' {
        if i + 1 < n && chars[i + 1].ch == '/' {
            i += 2;
        } else if i + 2 < n && chars[i + 1].ch == '.' && chars[i + 2].ch == '/' {
            i += 3;
        } else {
            break;
        }
    }

    while i < n {
        let c = chars[i].ch;
        if is_latin_alnum(c) || c == '_' {
            i += 1;
        } else if c == ':' && i + 2 < n && chars[i + 1].ch == ':' {
            let after = chars[i + 2].ch;
            if is_latin_alnum(after) || after == '_' {
                i += 2;
            } else {
                break;
            }
        } else if is_code_connector(c) && i + 1 < n {
            let next = chars[i + 1].ch;
            if is_latin_alnum(next) || next == '_' {
                i += 1;
            } else {
                break;
            }
        } else {
            break;
        }
    }

    i
}

/// Classify a non-Thai Latin/digit/code token into `Number`, `CodeIdentifier`, or `EnglishWord`.
fn classify_latin_token(text: &str) -> MorphTokenKind {
    // Check pure integer or single-dot decimal number (e.g. `42`, `3.14`).
    let mut dot_count = 0usize;
    let mut has_digit = false;
    let mut all_numeric = true;
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            has_digit = true;
        } else if ch == '.' {
            dot_count += 1;
        } else {
            all_numeric = false;
            break;
        }
    }
    if all_numeric
        && has_digit
        && dot_count <= 1
        && !text.starts_with('.')
        && !text.ends_with('.')
    {
        return MorphTokenKind::Number;
    }

    // Paths, namespaces, snake_case, kebab-case, file extensions, hex literals.
    if text.contains('/')
        || text.contains('\\')
        || text.contains('_')
        || text.contains("::")
        || text.contains('.')
        || text.contains('-')
        || text.contains('+')
        || text.contains('#')
    {
        return MorphTokenKind::CodeIdentifier;
    }

    // Hex literal like `0x1f` / `0XFF`.
    if (text.starts_with("0x") || text.starts_with("0X"))
        && text.len() > 2
        && text[2..].chars().all(|c| c.is_ascii_hexdigit())
    {
        return MorphTokenKind::CodeIdentifier;
    }

    // camelCase / PascalCase / AcronymWord detection:
    // - lowercase followed by uppercase (`camelCase`, `getUser`)
    // - digit followed by uppercase (`v2Api`)
    // - multiple uppercase followed by lowercase (`HTTPServer`, `BM25Index`)
    let chars: Vec<char> = text.chars().collect();
    for idx in 1..chars.len() {
        let prev = chars[idx - 1];
        let curr = chars[idx];
        let next = chars.get(idx + 1).copied();
        if (prev.is_lowercase() && curr.is_uppercase())
            || (prev.is_ascii_digit() && curr.is_uppercase())
            || (prev.is_uppercase()
                && curr.is_uppercase()
                && next.is_some_and(char::is_lowercase))
        {
            return MorphTokenKind::CodeIdentifier;
        }
    }

    MorphTokenKind::EnglishWord
}

/// Check if an explicit `-` or `_` compound joiner bridges Thai and Latin/digit
/// scripts immediately around index `end` (e.g., `"โมเดล-v2"`, `"ระบบ_RAG"`, `"k8s-คลัสเตอร์"`).
fn scan_mixed_compound_extension(
    chars: &[NormChar],
    initial_end: usize,
    started_thai: bool,
) -> Option<usize> {
    let n = chars.len();
    let mut end = initial_end;
    let mut saw_thai = started_thai;
    let mut saw_latin = !started_thai;

    while end + 1 < n && is_compound_joiner(chars[end].ch) {
        let next = chars[end + 1].ch;
        if is_thai_letter_or_mark(next) {
            if !saw_latin {
                // Thai-Thai with hyphen is two separate Thai spans, not a MixedCompound.
                break;
            }
            saw_thai = true;
            end += 1;
            while end < n && is_thai_letter_or_mark(chars[end].ch) {
                end += 1;
            }
        } else if is_latin_alnum(next) {
            if !saw_thai {
                // ASCII-ASCII with `-` or `_` is handled as a regular CodeIdentifier.
                break;
            }
            saw_latin = true;
            end += 1;
            while end < n && is_latin_alnum(chars[end].ch) {
                end += 1;
            }
        } else {
            break;
        }
    }

    if end > initial_end && saw_thai && saw_latin {
        Some(end)
    } else {
        None
    }
}

/// Segment bilingual Thai-English technical and compound text into typed
/// [`MorphToken`] values using the built-in curated Thai lexicon.
///
/// - Strips zero-width/BiDi stealth characters (`\u{200B}`, `\u{FEFF}`, `\u{202E}`, etc.),
///   normalizes combining Thai vowels/tone marks via NFC + Sara Am composition, and
///   never panics on UTF-8 boundaries.
/// - Segments Thai spans using globally optimal DP (minimum OOV, minimum word count,
///   longest match) with syllable-aware fallback for OOV spans.
/// - Cleanly splits mixed Thai-English code switches (e.g., `"รันcargo testไม่ผ่าน"` ->
///   `["รัน", "cargo", "test", "ไม่", "ผ่าน"]`) while preserving code identifiers and
///   paths intact (e.g., `"แก้bugในsrc/ui.rs"` -> `["แก้", "bug", "ใน", "src/ui.rs"]`).
pub fn segment_thai_en(text: &str) -> Vec<MorphToken> {
    segment_thai_en_with_trie(text, builtin_trie())
}

/// Segment bilingual Thai-English text using the built-in Thai lexicon augmented
/// with caller-provided extra domain words (e.g., from a dynamic glossary).
pub fn segment_thai_en_with_extra_lexicon(text: &str, extra_words: &[&str]) -> Vec<MorphToken> {
    if extra_words.is_empty() {
        return segment_thai_en(text);
    }
    let mut trie = builtin_trie().clone();
    for &word in extra_words {
        trie.insert(word);
    }
    segment_thai_en_with_trie(text, &trie)
}

fn segment_thai_en_with_trie(text: &str, trie: &LexiconTrie) -> Vec<MorphToken> {
    if text.is_empty() {
        return Vec::new();
    }

    let chars = normalize_with_offsets(text);
    let n = chars.len();
    let mut tokens: Vec<MorphToken> = Vec::new();
    let mut i = 0usize;

    while i < n && tokens.len() < MAX_MORPH_TOKENS {
        let ch = chars[i].ch;

        if is_thai_letter_or_mark(ch) {
            let start = i;
            i += 1;
            while i < n && is_thai_letter_or_mark(chars[i].ch) {
                i += 1;
            }
            // Check for explicit hyphen/underscore Thai-Latin compound (e.g., `โมเดล-v2`).
            if let Some(compound_end) = scan_mixed_compound_extension(&chars, i, true) {
                let compound_text: String =
                    chars[start..compound_end].iter().map(|nc| nc.ch).collect();
                tokens.push(MorphToken {
                    text: compound_text,
                    kind: MorphTokenKind::MixedCompound,
                    byte_start: chars[start].orig_start,
                    byte_end: chars[compound_end - 1].orig_end,
                });
                i = compound_end;
            } else {
                segment_thai_run(&chars[start..i], trie, &mut tokens);
            }
        } else if is_thai_digit(ch) {
            let start = i;
            i += 1;
            while i < n && is_thai_digit(chars[i].ch) {
                i += 1;
            }
            let num_text: String = chars[start..i].iter().map(|nc| nc.ch).collect();
            tokens.push(MorphToken {
                text: num_text,
                kind: MorphTokenKind::Number,
                byte_start: chars[start].orig_start,
                byte_end: chars[i - 1].orig_end,
            });
        } else if let Some(consumed) = match_special_code_token(&chars, i) {
            let end = i + consumed;
            let code_text: String = chars[i..end].iter().map(|nc| nc.ch).collect();
            tokens.push(MorphToken {
                text: code_text,
                kind: MorphTokenKind::CodeIdentifier,
                byte_start: chars[i].orig_start,
                byte_end: chars[end - 1].orig_end,
            });
            i = end;
        } else if starts_relative_code_path(&chars, i) {
            let start = i;
            let end = scan_latin_or_code_end(&chars, start);
            let code_text: String = chars[start..end].iter().map(|nc| nc.ch).collect();
            tokens.push(MorphToken {
                text: code_text,
                kind: MorphTokenKind::CodeIdentifier,
                byte_start: chars[start].orig_start,
                byte_end: chars[end - 1].orig_end,
            });
            i = end;
        } else if is_latin_alnum(ch)
            || (ch == '_' && i + 1 < n && is_latin_alnum(chars[i + 1].ch))
        {
            let start = i;
            let end = scan_latin_or_code_end(&chars, start);
            // Check for explicit hyphen/underscore Latin-Thai compound (e.g., `k8s-คลัสเตอร์`).
            if let Some(compound_end) = scan_mixed_compound_extension(&chars, end, false) {
                let compound_text: String =
                    chars[start..compound_end].iter().map(|nc| nc.ch).collect();
                tokens.push(MorphToken {
                    text: compound_text,
                    kind: MorphTokenKind::MixedCompound,
                    byte_start: chars[start].orig_start,
                    byte_end: chars[compound_end - 1].orig_end,
                });
                i = compound_end;
            } else {
                let raw_text: String = chars[start..end].iter().map(|nc| nc.ch).collect();
                let kind = classify_latin_token(&raw_text);
                tokens.push(MorphToken {
                    text: raw_text,
                    kind,
                    byte_start: chars[start].orig_start,
                    byte_end: chars[end - 1].orig_end,
                });
                i = end;
            }
        } else {
            i += 1;
        }
    }

    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexicon_has_over_150_curated_thai_words() {
        assert!(
            builtin_thai_lexicon_len() >= 150,
            "expected >= 150 built-in Thai words, got {}",
            builtin_thai_lexicon_len()
        );
        for required in [
            "ระบบ",
            "ความจำ",
            "ฐานข้อมูล",
            "ทดสอบ",
            "แก้ไข",
            "ปัญหา",
            "ค้นหา",
            "เชื่อมต่อ",
            "สรุป",
            "โมเดล",
            "ไฟล์",
            "ข้อผิดพลาด",
            "ประสิทธิภาพ",
            "ความปลอดภัย",
            "คอมไพล์",
            "เครือข่าย",
        ] {
            assert!(
                is_builtin_thai_word(required),
                "missing required Thai lexicon term: {required}"
            );
        }
    }

    #[test]
    fn segments_thai_english_code_switch_and_preserves_paths() {
        let s1 = "รันcargo testไม่ผ่าน";
        let t1 = segment_thai_en(s1);
        let texts1: Vec<&str> = t1.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts1, vec!["รัน", "cargo", "test", "ไม่", "ผ่าน"]);
        assert_eq!(t1[0].kind, MorphTokenKind::ThaiWord);
        assert_eq!(t1[1].kind, MorphTokenKind::EnglishWord);
        assert_eq!(t1[2].kind, MorphTokenKind::EnglishWord);
        assert_eq!(t1[3].kind, MorphTokenKind::ThaiWord);
        assert_eq!(t1[4].kind, MorphTokenKind::ThaiWord);
        for tok in &t1 {
            assert_eq!(&s1[tok.byte_start..tok.byte_end], tok.text);
        }

        let s2 = "แก้bugในsrc/ui.rs";
        let t2 = segment_thai_en(s2);
        let texts2: Vec<&str> = t2.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts2, vec!["แก้", "bug", "ใน", "src/ui.rs"]);
        assert_eq!(t2[0].kind, MorphTokenKind::ThaiWord);
        assert_eq!(t2[1].kind, MorphTokenKind::EnglishWord);
        assert_eq!(t2[2].kind, MorphTokenKind::ThaiWord);
        assert_eq!(t2[3].kind, MorphTokenKind::CodeIdentifier);
        for tok in &t2 {
            assert_eq!(&s2[tok.byte_start..tok.byte_end], tok.text);
        }
    }

    #[test]
    fn segments_thai_compounds_and_oov_syllables() {
        let s = "ระบบค้นหาฐานข้อมูลมีประสิทธิภาพและความปลอดภัยสูง";
        let toks = segment_thai_en(s);
        let texts: Vec<&str> = toks.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(
            texts,
            vec![
                "ระบบค้นหา",
                "ฐานข้อมูล",
                "มี",
                "ประสิทธิภาพ",
                "และ",
                "ความปลอดภัย",
                "สูง"
            ]
        );

        // OOV Thai words fall back cleanly to syllable-aware splitting.
        let oov = "เทเลพอร์ต";
        let oov_toks = segment_thai_en(oov);
        let oov_texts: Vec<&str> = oov_toks.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(oov_texts, vec!["เท", "เล", "พอร์ต"]);
        for tok in &oov_toks {
            assert!(oov.is_char_boundary(tok.byte_start));
            assert!(oov.is_char_boundary(tok.byte_end));
            assert_eq!(&oov[tok.byte_start..tok.byte_end], tok.text);
        }
    }

    #[test]
    fn strips_stealth_chars_and_handles_combining_marks_safely() {
        // Zero-width space, BOM, and BiDi RLO embedded inside Thai and English text.
        let hostile = "\u{FEFF}ระ\u{200B}บบ\u{202E}ฐานข้อมูล cargo\u{200B}_test ค\u{0E4D}\u{0E32}";
        let toks = segment_thai_en(hostile);
        let texts: Vec<&str> = toks.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec!["ระบบฐานข้อมูล", "cargo_test", "คำ"]);
        assert_eq!(toks[1].kind, MorphTokenKind::CodeIdentifier);
        for tok in &toks {
            assert!(hostile.is_char_boundary(tok.byte_start));
            assert!(hostile.is_char_boundary(tok.byte_end));
            assert!(tok.byte_start <= tok.byte_end);
            assert!(tok.byte_end <= hostile.len());
            assert!(!tok.text.chars().any(is_stealth_char));
        }

        // Excessive stacked Thai combining marks must not panic or hang.
        let mut zalgo = String::from("ก");
        for _ in 0..200 {
            zalgo.push('\u{0E48}');
        }
        zalgo.push_str("ระบบ");
        let ztoks = segment_thai_en(&zalgo);
        assert!(!ztoks.is_empty());
        assert!(ztoks.iter().any(|t| t.text == "ระบบ"));
        for tok in &ztoks {
            assert!(zalgo.is_char_boundary(tok.byte_start));
            assert!(zalgo.is_char_boundary(tok.byte_end));
        }
    }

    #[test]
    fn classifies_numbers_code_identifiers_and_mixed_compounds() {
        let s = "เวอร์ชัน 0.6.1 มี 42 ไฟล์ และค่า 3.14 ใน std::vec::Vec c++ โมเดล-v2 k8s-คลัสเตอร์ ๑๒๓";
        let toks = segment_thai_en(s);
        let find = |needle: &str| toks.iter().find(|t| t.text == needle).expect(needle);

        assert_eq!(find("0.6.1").kind, MorphTokenKind::CodeIdentifier);
        assert_eq!(find("42").kind, MorphTokenKind::Number);
        assert_eq!(find("3.14").kind, MorphTokenKind::Number);
        assert_eq!(find("std::vec::Vec").kind, MorphTokenKind::CodeIdentifier);
        assert_eq!(find("c++").kind, MorphTokenKind::CodeIdentifier);
        assert_eq!(find("โมเดล-v2").kind, MorphTokenKind::MixedCompound);
        assert_eq!(find("k8s-คลัสเตอร์").kind, MorphTokenKind::MixedCompound);
        assert_eq!(find("๑๒๓").kind, MorphTokenKind::Number);
    }
}
