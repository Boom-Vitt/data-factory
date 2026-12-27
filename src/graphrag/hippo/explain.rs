//! Bilingual (EN/TH) reasoning-trace formatting for Phase 42 Neuro-Hippocampal
//! Dual-Graph retrieval (`HippoRAG v2 Faithful` & `PanyaForge Enhanced`).
//!
//! Summarizes retrieval mode, PPR convergence diagnostics, Recognition Memory
//! triple pruning, synonymy bridges crossed, and top winning passages, passing
//! both traces through [`crate::redact::redact_secrets`] so no secrets leak.

use super::query_types::{HippoQueryResponse, HippoRetrievalMode};
use crate::redact::redact_secrets;

const MAX_TRACE_TRIPLES: usize = 3;
const MAX_TRACE_SYNONYM_BRIDGES: usize = 4;
const MAX_TRACE_PASSAGES: usize = 3;

fn mode_display_name(mode: HippoRetrievalMode) -> &'static str {
    match mode {
        HippoRetrievalMode::HippoV2Faithful => "HippoRAG v2 Faithful",
        HippoRetrievalMode::PanyaForgeEnhanced => "PanyaForge Enhanced",
    }
}

fn inline_text(raw: &str) -> String {
    raw.trim().replace(['\r', '\n'], " ")
}

/// Builds concise, secret-redacted bilingual reasoning traces `(trace_en, trace_th)`
/// summarizing a dual-graph retrieval response.
pub fn format_hippo_trace(resp: &HippoQueryResponse) -> (String, String) {
    let mode_label = mode_display_name(resp.mode);

    let kept_count = resp.recognition.kept_triples.len();
    let candidate_count = resp.recognition.candidate_count;
    let hub_pruned = resp.recognition.hub_pruned_count;

    let top_triples: Vec<String> = resp
        .recognition
        .kept_triples
        .iter()
        .take(MAX_TRACE_TRIPLES)
        .map(|t| {
            format!(
                "{} —[{}]→ {}",
                inline_text(&t.subject),
                inline_text(&t.predicate),
                inline_text(&t.object),
            )
        })
        .collect();

    let bridges: Vec<String> = resp
        .recognition
        .synonym_bridges_used
        .iter()
        .take(MAX_TRACE_SYNONYM_BRIDGES)
        .map(|b| {
            format!(
                "{} ↔ {} ({:.2})",
                inline_text(&b.from_phrase),
                inline_text(&b.to_phrase),
                b.similarity,
            )
        })
        .collect();

    let top_passages: Vec<String> = resp
        .hits
        .iter()
        .take(MAX_TRACE_PASSAGES)
        .enumerate()
        .map(|(idx, hit)| {
            let rank = if hit.rank > 0 { hit.rank } else { idx + 1 };
            let title = inline_text(&hit.doc_title);
            let label = if title.is_empty() {
                inline_text(&hit.passage_id)
            } else {
                title
            };
            let tag = if hit.is_superseded {
                " [superseded]"
            } else {
                ""
            };
            format!("#{rank} {label}{tag} ({:.3})", hit.score)
        })
        .collect();

    let mut en_lines = Vec::with_capacity(4);
    en_lines.push(format!(
        "Mode: {mode_label} | PPR: {} iters, entropy {:.3} | Seeds: {} phrases, {} passages",
        resp.ppr_iterations, resp.ppr_entropy, resp.phrase_seed_count, resp.passage_seed_count,
    ));
    if top_triples.is_empty() {
        en_lines.push(format!(
            "Recognition Memory: {kept_count}/{candidate_count} triples kept ({hub_pruned} hub-pruned)"
        ));
    } else {
        en_lines.push(format!(
            "Recognition Memory: {kept_count}/{candidate_count} triples kept ({hub_pruned} hub-pruned) | Top: {}",
            top_triples.join("; "),
        ));
    }
    if bridges.is_empty() {
        en_lines.push("Synonym bridges: none".to_string());
    } else {
        en_lines.push(format!("Synonym bridges: {}", bridges.join(", ")));
    }
    if top_passages.is_empty() {
        en_lines.push("Top passages: no matching passages found".to_string());
    } else {
        en_lines.push(format!("Top passages: {}", top_passages.join("; ")));
    }

    let mut th_lines = Vec::with_capacity(4);
    th_lines.push(format!(
        "โหมด: {mode_label} | PPR: {} รอบ, เอนโทรปี {:.3} | จุดเริ่มต้น: {} วลี, {} ย่อหน้า",
        resp.ppr_iterations, resp.ppr_entropy, resp.phrase_seed_count, resp.passage_seed_count,
    ));
    if top_triples.is_empty() {
        th_lines.push(format!(
            "หน่วยความจำจดจำ: เก็บ {kept_count}/{candidate_count} ความสัมพันธ์ (ตัดโหนดศูนย์กลาง {hub_pruned})"
        ));
    } else {
        th_lines.push(format!(
            "หน่วยความจำจดจำ: เก็บ {kept_count}/{candidate_count} ความสัมพันธ์ (ตัดโหนดศูนย์กลาง {hub_pruned}) | เด่น: {}",
            top_triples.join("; "),
        ));
    }
    if bridges.is_empty() {
        th_lines.push("สะพานคำพ้องความหมาย: ไม่มี".to_string());
    } else {
        th_lines.push(format!("สะพานคำพ้องความหมาย: {}", bridges.join(", ")));
    }
    if top_passages.is_empty() {
        th_lines.push("ย่อหน้าเด่น: ไม่พบย่อหน้าที่ตรงกับคำค้น".to_string());
    } else {
        th_lines.push(format!("ย่อหน้าเด่น: {}", top_passages.join("; ")));
    }

    let (safe_en, _) = redact_secrets(&en_lines.join("\n"));
    let (safe_th, _) = redact_secrets(&th_lines.join("\n"));
    (safe_en, safe_th)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::query_types::{
        HippoRetrievalHit, HippoSynonymBridge, RecognitionResult, ScoredHippoTriple,
    };

    fn sample_triple(idx: usize, subj: &str, pred: &str, obj: &str, score: f64) -> ScoredHippoTriple {
        ScoredHippoTriple {
            triple_id: format!("t-{idx}"),
            subject_id: format!("phrase:s-{idx}"),
            subject: subj.to_string(),
            predicate: pred.to_string(),
            object_id: format!("phrase:o-{idx}"),
            object: obj.to_string(),
            passage_id: format!("passage:c-{idx}"),
            namespace: "default".to_string(),
            temporal_status: "current".to_string(),
            relation_family: "dependency".to_string(),
            score,
            matched_terms: Vec::new(),
            via_synonym: false,
            avg_endpoint_degree: 2.0,
        }
    }

    fn sample_bridge(from: &str, to: &str, sim: f64) -> HippoSynonymBridge {
        HippoSynonymBridge {
            from_phrase: from.to_string(),
            to_phrase: to.to_string(),
            similarity: sim,
            reason: "cross_lingual".to_string(),
        }
    }

    fn sample_hit(rank: usize, title: &str, score: f64, is_superseded: bool) -> HippoRetrievalHit {
        HippoRetrievalHit {
            rank,
            passage_id: format!("passage:c-{rank}"),
            chunk_id: format!("c-{rank}"),
            doc_id: format!("doc-{rank}"),
            doc_title: title.to_string(),
            namespace: "default".to_string(),
            preview: "preview".to_string(),
            score,
            ppr_score: score * 0.7,
            direct_passage_score: score * 0.2,
            phrase_bridge_score: score * 0.1,
            is_superseded,
            matched_triples: Vec::new(),
            matched_phrases: Vec::new(),
        }
    }

    #[test]
    fn test_format_hippo_trace_bilingual_and_truncation() {
        let resp = HippoQueryResponse {
            query: "ฐานข้อมูล vector".to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            hits: vec![
                sample_hit(1, "Vector Storage ADR", 0.912, false),
                sample_hit(2, "Legacy PG Setup", 0.640, true),
                sample_hit(3, "PPR Tuning Notes", 0.511, false),
                sample_hit(4, "Overflow Fourth Hit", 0.200, false),
            ],
            recognition: RecognitionResult {
                kept_triples: vec![
                    sample_triple(1, "PanyaForge", "uses", "SQLite", 0.95),
                    sample_triple(2, "HippoPPR", "scores", "Passages", 0.88),
                    sample_triple(3, "Synonymy", "bridges", "Thai-English", 0.79),
                    sample_triple(4, "OverflowTriple", "ignored", "Fourth", 0.40),
                ],
                candidate_count: 14,
                pruned_count: 10,
                hub_pruned_count: 3,
                synonym_bridges_used: vec![
                    sample_bridge("ฐานข้อมูล", "database", 0.90),
                    sample_bridge("ค้นหา", "retrieval", 0.87),
                    sample_bridge("กราฟ", "graph", 0.85),
                    sample_bridge("ความจำ", "memory", 0.82),
                    sample_bridge("ส่วนเกิน", "overflow", 0.75),
                ],
                elapsed_ms: 4,
            },
            ppr_iterations: 12,
            ppr_entropy: 1.425,
            phrase_seed_count: 5,
            passage_seed_count: 3,
            ..HippoQueryResponse::default()
        };

        let (en, th) = format_hippo_trace(&resp);

        assert!(en.contains("PanyaForge Enhanced"));
        assert!(en.contains("12 iters, entropy 1.425"));
        assert!(en.contains("5 phrases, 3 passages"));
        assert!(en.contains("4/14 triples kept (3 hub-pruned)"));
        assert!(en.contains("PanyaForge —[uses]→ SQLite"));
        assert!(!en.contains("OverflowTriple"));
        assert!(en.contains("ฐานข้อมูล ↔ database (0.90)"));
        assert!(en.contains("ความจำ ↔ memory (0.82)"));
        assert!(!en.contains("ส่วนเกิน"));
        assert!(en.contains("#1 Vector Storage ADR (0.912)"));
        assert!(en.contains("#2 Legacy PG Setup [superseded] (0.640)"));
        assert!(en.contains("#3 PPR Tuning Notes (0.511)"));
        assert!(!en.contains("Overflow Fourth Hit"));

        assert!(th.contains("โหมด: PanyaForge Enhanced"));
        assert!(th.contains("12 รอบ, เอนโทรปี 1.425"));
        assert!(th.contains("5 วลี, 3 ย่อหน้า"));
        assert!(th.contains("เก็บ 4/14 ความสัมพันธ์ (ตัดโหนดศูนย์กลาง 3)"));
        assert!(th.contains("ฐานข้อมูล ↔ database (0.90)"));
        assert!(th.contains("#2 Legacy PG Setup [superseded] (0.640)"));
        assert!(!th.contains("Overflow Fourth Hit"));

        let faithful = HippoQueryResponse {
            mode: HippoRetrievalMode::HippoV2Faithful,
            ..resp
        };
        let (en_f, th_f) = format_hippo_trace(&faithful);
        assert!(en_f.contains("HippoRAG v2 Faithful"));
        assert!(th_f.contains("HippoRAG v2 Faithful"));
    }

    #[test]
    fn test_format_hippo_trace_empty_hits_graceful() {
        let resp = HippoQueryResponse::default();
        let (en, th) = format_hippo_trace(&resp);

        assert!(en.contains("Mode: PanyaForge Enhanced"));
        assert!(en.contains("0/0 triples kept (0 hub-pruned)"));
        assert!(en.contains("Synonym bridges: none"));
        assert!(en.contains("Top passages: no matching passages found"));

        assert!(th.contains("โหมด: PanyaForge Enhanced"));
        assert!(th.contains("เก็บ 0/0 ความสัมพันธ์ (ตัดโหนดศูนย์กลาง 0)"));
        assert!(th.contains("สะพานคำพ้องความหมาย: ไม่มี"));
        assert!(th.contains("ย่อหน้าเด่น: ไม่พบย่อหน้าที่ตรงกับคำค้น"));
    }

    #[test]
    fn test_format_hippo_trace_redacts_secrets() {
        let openai_key = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
        let gh_token = concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz");

        let resp = HippoQueryResponse {
            mode: HippoRetrievalMode::HippoV2Faithful,
            hits: vec![sample_hit(1, &format!("Deploy Doc {openai_key}"), 0.88, false)],
            recognition: RecognitionResult {
                kept_triples: vec![sample_triple(1, "Service", "uses_token", gh_token, 0.90)],
                candidate_count: 1,
                pruned_count: 0,
                hub_pruned_count: 0,
                synonym_bridges_used: vec![sample_bridge("api_key", openai_key, 0.91)],
                elapsed_ms: 1,
            },
            ppr_iterations: 4,
            ppr_entropy: 0.500,
            phrase_seed_count: 1,
            passage_seed_count: 1,
            ..HippoQueryResponse::default()
        };

        let (en, th) = format_hippo_trace(&resp);

        for trace in [&en, &th] {
            assert!(!trace.contains(openai_key));
            assert!(!trace.contains(gh_token));
            assert!(trace.contains("[REDACTED]"));
        }
    }
}
