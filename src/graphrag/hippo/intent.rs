//! Zero-LLM bilingual (EN + TH) query intent classifier for Phase 43
//! Relation-Typed Bi-Temporal Conductance PPR.

use super::conductance_types::HippoQueryIntent;

const TEMPORAL_CUES: &[&str] = &[
    "as of",
    "before",
    "after",
    "migrated",
    "replaced",
    "superseded",
    "latest",
    "currently",
    "now",
    "history",
    "timeline",
    "evolution",
    "q1",
    "q2",
    "q3",
    "q4",
    "2024",
    "2025",
    "2026",
    "เมื่อก่อน",
    "ก่อนหน้า",
    "ปัจจุบัน",
    "ล่าสุด",
    "ย้ายจาก",
    "เปลี่ยนจาก",
    "เดิม",
    "ประวัติ",
];

const CAUSAL_CUES: &[&str] = &[
    "why",
    "rationale",
    "reason",
    "decision",
    "decided",
    "adr",
    "alternative",
    "rejected",
    "tradeoff",
    "instead of",
    "chose",
    "ทำไม",
    "เหตุผล",
    "ตัดสินใจ",
    "ทางเลือก",
    "ข้อดีข้อเสีย",
    "แทนที่",
];

const CODE_IMPACT_CUES: &[&str] = &[
    "blast radius",
    "caller",
    "callee",
    "import",
    "refactor",
    "break",
    "dependency",
    "circular",
    "cycle",
    "hotspot",
    "test",
    ".rs",
    ".py",
    ".ts",
    ".js",
    ".go",
    "::",
    "กระทบ",
    "เรียกใช้",
    "พึ่งพา",
    "แก้โค้ด",
];

const PROCEDURAL_CUES: &[&str] = &[
    "how to",
    "steps",
    "runbook",
    "playbook",
    "troubleshoot",
    "fix",
    "recover",
    "debug",
    "workflow",
    "deploy",
    "วิธี",
    "ขั้นตอน",
    "แก้ปัญหา",
    "คู่มือ",
    "ติดตั้ง",
];

const THEMATIC_CUES: &[&str] = &[
    "overview",
    "summarize",
    "summary",
    "architecture",
    "landscape",
    "theme",
    "big picture",
    "overall",
    "compare all",
    "ภาพรวม",
    "สรุป",
    "สถาปัตยกรรม",
    "โครงสร้างทั้งหมด",
];

const MULTI_HOP_CUES: &[&str] = &[
    "connect",
    "bridge",
    "link between",
    "relationship",
    "chain",
    "through",
    "indirect",
    "related to",
    "เชื่อมโยง",
    "ความสัมพันธ์",
    "ผ่าน",
];

/// Priority-ordered cue tables (`Temporal > Causal > CodeImpact > Procedural > Thematic > MultiHop`).
const INTENT_CUES: &[(HippoQueryIntent, &[&str])] = &[
    (HippoQueryIntent::Temporal, TEMPORAL_CUES),
    (HippoQueryIntent::Causal, CAUSAL_CUES),
    (HippoQueryIntent::CodeImpact, CODE_IMPACT_CUES),
    (HippoQueryIntent::Procedural, PROCEDURAL_CUES),
    (HippoQueryIntent::Thematic, THEMATIC_CUES),
    (HippoQueryIntent::MultiHop, MULTI_HOP_CUES),
];

/// Classifies a query into a [`HippoQueryIntent`] using zero-LLM bilingual (EN + TH)
/// lexical cues and optional bi-temporal `as_of` context.
///
/// Returns `(intent, confidence in [0.40, 0.98], matched_cues)`.
pub fn classify_hippo_query_intent(
    query: &str,
    as_of: Option<&str>,
) -> (HippoQueryIntent, f64, Vec<String>) {
    let normalized = normalize_query(query);

    if as_of.is_some_and(|s| !s.trim().is_empty()) {
        let mut cues = Vec::with_capacity(4);
        cues.push("as_of".to_string());
        for &cue in TEMPORAL_CUES {
            if matches_cue(&normalized, cue) {
                cues.push(cue.to_string());
            }
        }
        let extra = cues.len().saturating_sub(1).min(3) as f64;
        let confidence = (0.92 + 0.02 * extra).clamp(0.40, 0.98);
        return (HippoQueryIntent::Temporal, confidence, cues);
    }

    if normalized.is_empty() {
        return (HippoQueryIntent::Balanced, 0.50, Vec::new());
    }

    let mut best_intent = HippoQueryIntent::Balanced;
    let mut best_cues: Vec<String> = Vec::new();
    let mut total_matches: usize = 0;

    for &(intent, table) in INTENT_CUES {
        let matched: Vec<String> = table
            .iter()
            .copied()
            .filter(|&cue| matches_cue(&normalized, cue))
            .map(str::to_string)
            .collect();
        total_matches += matched.len();
        // Strict `>` preserves deterministic priority order on ties.
        if matched.len() > best_cues.len() {
            best_intent = intent;
            best_cues = matched;
        }
    }

    if best_cues.is_empty() {
        return (HippoQueryIntent::Balanced, 0.50, Vec::new());
    }

    let best_count = best_cues.len() as f64;
    let dominance = best_count / (total_matches as f64);
    let confidence = (0.50 + 0.24 * dominance + 0.08 * (best_count - 1.0).min(3.0)).clamp(0.40, 0.98);

    (best_intent, confidence, best_cues)
}

fn normalize_query(query: &str) -> String {
    let mut out = String::with_capacity(query.len());
    let mut prev_space = false;
    for ch in query.trim().chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
        }
    }
    out
}

fn matches_cue(haystack: &str, cue: &str) -> bool {
    if haystack.is_empty() || cue.is_empty() {
        return false;
    }
    if !cue.is_ascii() || cue == "::" {
        return haystack.contains(cue);
    }

    let bytes = haystack.as_bytes();
    let cue_len = cue.len();
    let is_ext = cue.starts_with('.');
    let allow_plural_s = !is_ext
        && cue
            .as_bytes()
            .last()
            .is_some_and(|b| b.is_ascii_alphabetic() && *b != b's');

    let mut offset = 0;
    while let Some(rel) = haystack[offset..].find(cue) {
        let start = offset + rel;
        let end = start + cue_len;
        let left_ok = is_ext || start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let right_ok = if end == bytes.len() || !bytes[end].is_ascii_alphanumeric() {
            true
        } else {
            allow_plural_s
                && bytes[end] == b's'
                && (end + 1 == bytes.len() || !bytes[end + 1].is_ascii_alphanumeric())
        };
        if left_ok && right_ok {
            return true;
        }
        offset = start + 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_all_seven_intents_in_english() {
        let cases = [
            (
                "What changed after we migrated the store in Q4 2025?",
                HippoQueryIntent::Temporal,
            ),
            (
                "Why did we choose SQLite instead of Postgres in the ADR?",
                HippoQueryIntent::Causal,
            ),
            (
                "What is the blast radius and callers if I refactor hippo::ppr in ppr.rs?",
                HippoQueryIntent::CodeImpact,
            ),
            (
                "How to troubleshoot and recover the deploy workflow using the runbook?",
                HippoQueryIntent::Procedural,
            ),
            (
                "Give me an architecture overview and big picture summary",
                HippoQueryIntent::Thematic,
            ),
            (
                "Show the indirect relationship and link between auth and billing",
                HippoQueryIntent::MultiHop,
            ),
            (
                "vector index chunking parameters",
                HippoQueryIntent::Balanced,
            ),
        ];

        for (query, expected) in cases {
            let (intent, conf, cues) = classify_hippo_query_intent(query, None);
            assert_eq!(intent, expected, "EN query failed: {query}");
            assert!((0.40..=0.98).contains(&conf), "confidence out of range: {conf}");
            if expected == HippoQueryIntent::Balanced {
                assert!((conf - 0.50).abs() < f64::EPSILON);
                assert!(cues.is_empty());
            } else {
                assert!(!cues.is_empty(), "expected cues for: {query}");
            }
        }
    }

    #[test]
    fn classifies_all_seven_intents_in_thai() {
        let cases = [
            (
                "ระบบนี้ย้ายจากโครงสร้างเดิมเมื่อก่อนเป็นเวอร์ชันล่าสุดเมื่อไร",
                HippoQueryIntent::Temporal,
            ),
            (
                "ทำไมทีมถึงตัดสินใจเลือกทางเลือกนี้ มีเหตุผลและข้อดีข้อเสียอะไร",
                HippoQueryIntent::Causal,
            ),
            (
                "ถ้าแก้โค้ดส่วนนี้จะกระทบโมดูลที่เรียกใช้และพึ่งพาอะไรบ้าง",
                HippoQueryIntent::CodeImpact,
            ),
            (
                "ขอวิธีและขั้นตอนการติดตั้งและแก้ปัญหาจากคู่มือ",
                HippoQueryIntent::Procedural,
            ),
            (
                "ช่วยสรุปภาพรวมและสถาปัตยกรรมโครงสร้างทั้งหมดให้หน่อย",
                HippoQueryIntent::Thematic,
            ),
            (
                "ข้อมูลสองส่วนนี้เชื่อมโยงความสัมพันธ์กันผ่านอะไร",
                HippoQueryIntent::MultiHop,
            ),
            (
                "บันทึกการประชุมประจำสัปดาห์ของทีมผลิตภัณฑ์",
                HippoQueryIntent::Balanced,
            ),
        ];

        for (query, expected) in cases {
            let (intent, conf, cues) = classify_hippo_query_intent(query, None);
            assert_eq!(intent, expected, "TH query failed: {query}");
            assert!((0.40..=0.98).contains(&conf), "confidence out of range: {conf}");
            if expected == HippoQueryIntent::Balanced {
                assert!((conf - 0.50).abs() < f64::EPSILON);
                assert!(cues.is_empty());
            } else {
                assert!(!cues.is_empty(), "expected cues for: {query}");
            }
        }
    }

    #[test]
    fn as_of_override_prioritizes_temporal() {
        let (intent, conf, cues) = classify_hippo_query_intent(
            "Why did we reject Postgres?",
            Some("2025-06-01"),
        );
        assert_eq!(intent, HippoQueryIntent::Temporal);
        assert!((0.92..=0.98).contains(&conf));
        assert!(cues.iter().any(|c| c == "as_of"));

        // Blank as_of does not trigger temporal override.
        let (intent_blank, _, cues_blank) =
            classify_hippo_query_intent("Why did we reject Postgres?", Some("   "));
        assert_eq!(intent_blank, HippoQueryIntent::Causal);
        assert!(!cues_blank.iter().any(|c| c == "as_of"));
    }

    #[test]
    fn empty_query_and_priority_tie_break_and_word_boundaries() {
        let (intent, conf, cues) = classify_hippo_query_intent("   ", None);
        assert_eq!(intent, HippoQueryIntent::Balanced);
        assert!((conf - 0.50).abs() < f64::EPSILON);
        assert!(cues.is_empty());

        // Equal 1-vs-1 cue ties resolve via Temporal > Causal > CodeImpact > Procedural > Thematic > MultiHop.
        let (tie_tc, _, _) = classify_hippo_query_intent("latest reason", None);
        assert_eq!(tie_tc, HippoQueryIntent::Temporal);
        let (tie_cc, _, _) = classify_hippo_query_intent("why refactor", None);
        assert_eq!(tie_cc, HippoQueryIntent::Causal);
        let (tie_cp, _, _) = classify_hippo_query_intent("refactor deploy", None);
        assert_eq!(tie_cp, HippoQueryIntent::CodeImpact);
        let (tie_pt, _, _) = classify_hippo_query_intent("deploy overview", None);
        assert_eq!(tie_pt, HippoQueryIntent::Procedural);
        let (tie_tm, _, _) = classify_hippo_query_intent("overview bridge", None);
        assert_eq!(tie_tm, HippoQueryIntent::Thematic);

        // Substring false-positive guard: "latest" must not trigger "test", "important" must not trigger "import".
        let (no_fp, _, cues_fp) = classify_hippo_query_intent("important knowledge prefix", None);
        assert_eq!(no_fp, HippoQueryIntent::Balanced);
        assert!(cues_fp.is_empty());
    }
}
