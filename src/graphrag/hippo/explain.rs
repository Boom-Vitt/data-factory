//! Bilingual (EN/TH) reasoning-trace formatting for Phase 42 Neuro-Hippocampal
//! Dual-Graph retrieval (`HippoRAG v2 Faithful` & `PanyaForge Enhanced`) and
//! Phase 43 Relation-Typed Bi-Temporal Conductance + Dentate-Gyrus Pattern Separation.
//!
//! Summarizes retrieval mode, PPR convergence diagnostics, Recognition Memory
//! triple pruning, synonymy bridges crossed, top winning passages, detected
//! intent, bi-temporal `as_of` filtering, and hub-inhibition telemetry, passing
//! both traces through [`crate::redact::redact_secrets`] so no secrets leak.

use super::completion_types::MultiResolutionOverlay;
use super::conductance_types::ConductanceQueryResponse;
use super::plasticity_types::{SynapticEdgeRecord, SynapticPlasticityStats};
use super::query_types::{HippoQueryResponse, HippoRetrievalMode};
use crate::rag::prospective_types::EvidenceSufficiencyReport;
use crate::redact::redact_secrets;

const MAX_TRACE_TRIPLES: usize = 3;
const MAX_TRACE_SYNONYM_BRIDGES: usize = 4;
const MAX_TRACE_PASSAGES: usize = 3;
const MAX_TRACE_INHIBITED_HUBS: usize = 3;
const MAX_TRACE_SUPERNODES: usize = 2;
const MAX_TRACE_LATENT_BRIDGES: usize = 3;
const MAX_TRACE_PLASTICITY_EDGES: usize = 2;
const MAX_TRACE_WAVE2_BRIDGE_TERMS: usize = 3;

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

/// Builds concise, secret-redacted bilingual reasoning traces `(trace_en, trace_th)`
/// extending [`format_hippo_trace`] with Phase 43 intent, bi-temporal `as_of`, and
/// Dentate-Gyrus Pattern Separation telemetry.
pub fn format_conductance_trace(resp: &ConductanceQueryResponse) -> (String, String) {
    let (base_en, base_th) = format_hippo_trace(&resp.response);

    let intent = resp.detected_intent.as_str();
    let confidence_pct = if resp.intent_confidence.is_finite() {
        resp.intent_confidence.clamp(0.0, 1.0) * 100.0
    } else {
        0.0
    };
    let cues: Vec<String> = resp
        .intent_cues
        .iter()
        .map(|c| inline_text(c))
        .filter(|c| !c.is_empty())
        .collect();

    let ps = &resp.pattern_separation;
    let hub_count = ps.inhibited_hubs.len();
    let top_hubs: Vec<String> = ps
        .inhibited_hubs
        .iter()
        .take(MAX_TRACE_INHIBITED_HUBS)
        .map(|h| format!("{} (×{:.2})", inline_text(&h.surface), h.conductance_factor))
        .collect();

    let mut en_lines = Vec::with_capacity(4);
    en_lines.push(base_en);
    if cues.is_empty() {
        en_lines.push(format!("Intent: {intent} ({confidence_pct:.0}%)"));
    } else {
        en_lines.push(format!(
            "Intent: {intent} ({confidence_pct:.0}%) | Cues: {}",
            cues.join(", "),
        ));
    }
    if let Some(as_of) = resp.as_of.as_deref() {
        en_lines.push(format!(
            "Bi-temporal as_of: {} | Filtered passages: {}",
            inline_text(as_of),
            ps.as_of_filtered_passages,
        ));
    }
    if top_hubs.is_empty() {
        en_lines.push(format!(
            "Dentate-Gyrus Pattern Separation: {hub_count} hubs inhibited, {} duplicates orthogonalized, {} superseded edges attenuated",
            ps.orthogonalized_duplicates, ps.superseded_edges_attenuated,
        ));
    } else {
        en_lines.push(format!(
            "Dentate-Gyrus Pattern Separation: {hub_count} hubs inhibited, {} duplicates orthogonalized, {} superseded edges attenuated | Top hubs: {}",
            ps.orthogonalized_duplicates,
            ps.superseded_edges_attenuated,
            top_hubs.join(", "),
        ));
    }

    let mut th_lines = Vec::with_capacity(4);
    th_lines.push(base_th);
    if cues.is_empty() {
        th_lines.push(format!("เจตนาคำค้น: {intent} ({confidence_pct:.0}%)"));
    } else {
        th_lines.push(format!(
            "เจตนาคำค้น: {intent} ({confidence_pct:.0}%) | สัญญาณ: {}",
            cues.join(", "),
        ));
    }
    if let Some(as_of) = resp.as_of.as_deref() {
        th_lines.push(format!(
            "จุดเวลากรอง (as_of): {} | คัดกรองย่อหน้าออก: {}",
            inline_text(as_of),
            ps.as_of_filtered_passages,
        ));
    }
    if top_hubs.is_empty() {
        th_lines.push(format!(
            "การแยกแบบแผน Dentate-Gyrus: ยับยั้งโหนดศูนย์กลาง {hub_count}, ลดความซ้ำซ้อน {}, ลดน้ำหนักเส้นเชื่อมเก่า {}",
            ps.orthogonalized_duplicates, ps.superseded_edges_attenuated,
        ));
    } else {
        th_lines.push(format!(
            "การแยกแบบแผน Dentate-Gyrus: ยับยั้งโหนดศูนย์กลาง {hub_count}, ลดความซ้ำซ้อน {}, ลดน้ำหนักเส้นเชื่อมเก่า {} | โหนดศูนย์กลางเด่น: {}",
            ps.orthogonalized_duplicates,
            ps.superseded_edges_attenuated,
            top_hubs.join(", "),
        ));
    }

    let (safe_en, _) = redact_secrets(&en_lines.join("\n"));
    let (safe_th, _) = redact_secrets(&th_lines.join("\n"));
    (safe_en, safe_th)
}

/// Builds concise, secret-redacted bilingual reasoning traces `(trace_en, trace_th)`
/// summarizing Phase 44 multi-resolution community supernodes and predicted CA3 latent bridges.
pub fn format_multiresolution_trace(overlay: &MultiResolutionOverlay) -> (String, String) {
    let supernode_count = overlay.supernodes.len();
    let top_supernodes: Vec<String> = overlay
        .supernodes
        .iter()
        .take(MAX_TRACE_SUPERNODES)
        .map(|s| {
            let label = inline_text(&s.label);
            if label.is_empty() {
                inline_text(&s.id)
            } else {
                label
            }
        })
        .collect();

    let bridge_count = overlay.latent_bridges.len();
    let top_bridges: Vec<String> = overlay
        .latent_bridges
        .iter()
        .take(MAX_TRACE_LATENT_BRIDGES)
        .map(|b| {
            let surface_a = inline_text(&b.surface_a);
            let surface_a = if surface_a.is_empty() {
                inline_text(&b.phrase_a)
            } else {
                surface_a
            };
            let surface_b = inline_text(&b.surface_b);
            let surface_b = if surface_b.is_empty() {
                inline_text(&b.phrase_b)
            } else {
                surface_b
            };
            let witnesses: Vec<String> = b
                .shared_witnesses
                .iter()
                .map(|w| inline_text(w))
                .filter(|w| !w.is_empty())
                .collect();
            let witness_str = if witnesses.is_empty() {
                inline_text(&b.reason)
            } else {
                witnesses.join(", ")
            };
            if witness_str.is_empty() {
                format!("{surface_a} <~> {surface_b} ({:.2})", b.score)
            } else {
                format!(
                    "{surface_a} <~> {surface_b} ({:.2} via {witness_str})",
                    b.score
                )
            }
        })
        .collect();

    let mut en_lines = Vec::with_capacity(2);
    if top_supernodes.is_empty() {
        en_lines.push(format!(
            "Community supernodes: {supernode_count} attached ({} edges)",
            overlay.supernode_edges_added,
        ));
    } else {
        en_lines.push(format!(
            "Community supernodes: {supernode_count} attached ({} edges) | Top: {}",
            overlay.supernode_edges_added,
            top_supernodes.join("; "),
        ));
    }
    if top_bridges.is_empty() {
        en_lines.push(format!(
            "CA3 latent bridges: {bridge_count} predicted ({} edges)",
            overlay.latent_bridge_edges_added,
        ));
    } else {
        en_lines.push(format!(
            "CA3 latent bridges: {bridge_count} predicted ({} edges) | Top: {}",
            overlay.latent_bridge_edges_added,
            top_bridges.join("; "),
        ));
    }

    let mut th_lines = Vec::with_capacity(2);
    if top_supernodes.is_empty() {
        th_lines.push(format!(
            "โหนดชุมชนระดับสูง: แนบ {supernode_count} โหนด ({} เส้นเชื่อม)",
            overlay.supernode_edges_added,
        ));
    } else {
        th_lines.push(format!(
            "โหนดชุมชนระดับสูง: แนบ {supernode_count} โหนด ({} เส้นเชื่อม) | เด่น: {}",
            overlay.supernode_edges_added,
            top_supernodes.join("; "),
        ));
    }
    if top_bridges.is_empty() {
        th_lines.push(format!(
            "สะพานแฝง CA3: ทำนาย {bridge_count} เส้น ({} เส้นเชื่อม)",
            overlay.latent_bridge_edges_added,
        ));
    } else {
        th_lines.push(format!(
            "สะพานแฝง CA3: ทำนาย {bridge_count} เส้น ({} เส้นเชื่อม) | เด่น: {}",
            overlay.latent_bridge_edges_added,
            top_bridges.join("; "),
        ));
    }

    let (safe_en, _) = redact_secrets(&en_lines.join("\n"));
    let (safe_th, _) = redact_secrets(&th_lines.join("\n"));
    (safe_en, safe_th)
}

fn format_plasticity_edge(edge: &SynapticEdgeRecord) -> String {
    format!(
        "{} <-> {} (x{:.2})",
        inline_text(&edge.node_a),
        inline_text(&edge.node_b),
        edge.multiplier,
    )
}

/// Builds concise, secret-redacted bilingual traces `(trace_en, trace_th)`
/// summarizing Phase 45 Hebbian Synaptic Plasticity (LTP/LTD) statistics.
pub fn format_plasticity_trace(stats: &SynapticPlasticityStats) -> (String, String) {
    if stats.total_tracked_edges == 0
        && stats.top_potentiated.is_empty()
        && stats.top_depressed.is_empty()
    {
        let (safe_en, _) =
            redact_secrets("Hebbian Plasticity: 0 learned edges (neutral baseline 1.00x)");
        let (safe_th, _) = redact_secrets(
            "การปรับน้ำหนักไซแนปส์ Hebbian: ยังไม่มีขอบที่เรียนรู้ (ค่าเริ่มต้น 1.00x)",
        );
        return (safe_en, safe_th);
    }

    let top_potentiated: Vec<String> = stats
        .top_potentiated
        .iter()
        .take(MAX_TRACE_PLASTICITY_EDGES)
        .map(format_plasticity_edge)
        .collect();

    let top_depressed: Vec<String> = stats
        .top_depressed
        .iter()
        .take(MAX_TRACE_PLASTICITY_EDGES)
        .map(format_plasticity_edge)
        .collect();

    let mut en_lines = Vec::with_capacity(3);
    en_lines.push(format!(
        "Hebbian Plasticity: {} learned edges ({} LTP potentiated, {} LTD depressed, mean x{:.2})",
        stats.total_tracked_edges,
        stats.potentiated_edges,
        stats.depressed_edges,
        stats.mean_multiplier,
    ));
    if !top_potentiated.is_empty() {
        en_lines.push(format!("Top LTP: {}", top_potentiated.join("; ")));
    }
    if !top_depressed.is_empty() {
        en_lines.push(format!("Top LTD: {}", top_depressed.join("; ")));
    }

    let mut th_lines = Vec::with_capacity(3);
    th_lines.push(format!(
        "การปรับน้ำหนักไซแนปส์ Hebbian: {} ขอบที่เรียนรู้ (เสริมแรง LTP {}, ลดน้ำหนัก LTD {}, ค่าเฉลี่ย x{:.2})",
        stats.total_tracked_edges,
        stats.potentiated_edges,
        stats.depressed_edges,
        stats.mean_multiplier,
    ));
    if !top_potentiated.is_empty() {
        th_lines.push(format!("ขอบเสริมแรงเด่น (LTP): {}", top_potentiated.join("; ")));
    }
    if !top_depressed.is_empty() {
        th_lines.push(format!("ขอบลดน้ำหนักเด่น (LTD): {}", top_depressed.join("; ")));
    }

    let (safe_en, _) = redact_secrets(&en_lines.join("\n"));
    let (safe_th, _) = redact_secrets(&th_lines.join("\n"));
    (safe_en, safe_th)
}

fn coverage_pct(ratio: f64) -> f64 {
    if ratio.is_finite() {
        ratio.clamp(0.0, 1.0) * 100.0
    } else {
        0.0
    }
}

/// Builds concise, secret-redacted bilingual reasoning traces `(trace_en, trace_th)`
/// summarizing Phase 46 Evidence-Sufficiency diagnosis and Wave-2 Inhibitory PPR.
pub fn format_wave2_trace(
    before: &EvidenceSufficiencyReport,
    after: &EvidenceSufficiencyReport,
    triggered: bool,
    newly_discovered: usize,
) -> (String, String) {
    let before_pct = coverage_pct(before.facet_coverage_ratio);
    if !triggered {
        let en = format!(
            "Wave-1 evidence sufficient (facet coverage {before_pct:.0}%); Wave-2 skipped"
        );
        let th = format!(
            "หลักฐาน Wave-1 เพียงพอ (ครอบคลุมประเด็น {before_pct:.0}%); ข้าม Wave-2"
        );
        let (safe_en, _) = redact_secrets(&en);
        let (safe_th, _) = redact_secrets(&th);
        return (safe_en, safe_th);
    }

    let after_pct = coverage_pct(after.facet_coverage_ratio);
    let reasons: Vec<String> = before
        .trigger_reasons
        .iter()
        .map(|r| inline_text(r))
        .filter(|r| !r.is_empty())
        .collect();
    let bridge_terms: Vec<String> = before
        .missing_bridge_terms
        .iter()
        .map(|t| inline_text(t))
        .filter(|t| !t.is_empty())
        .take(MAX_TRACE_WAVE2_BRIDGE_TERMS)
        .collect();

    let mut en_parts = vec![
        format!("Wave-2 Inhibitory PPR: facet coverage {before_pct:.0}% -> {after_pct:.0}%"),
        format!("+{newly_discovered} new passages"),
    ];
    if !reasons.is_empty() {
        en_parts.push(format!("Reasons: {}", reasons.join(", ")));
    }
    if !bridge_terms.is_empty() {
        en_parts.push(format!("Bridge terms: {}", bridge_terms.join(", ")));
    }

    let mut th_parts = vec![
        format!("Wave-2 Inhibitory PPR: ครอบคลุมประเด็น {before_pct:.0}% -> {after_pct:.0}%"),
        format!("เพิ่มย่อหน้าใหม่ +{newly_discovered}"),
    ];
    if !reasons.is_empty() {
        th_parts.push(format!("เหตุผล: {}", reasons.join(", ")));
    }
    if !bridge_terms.is_empty() {
        th_parts.push(format!("คำเชื่อมสะพาน: {}", bridge_terms.join(", ")));
    }

    let (safe_en, _) = redact_secrets(&en_parts.join(" | "));
    let (safe_th, _) = redact_secrets(&th_parts.join(" | "));
    (safe_en, safe_th)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::completion_types::{CommunitySupernode, LatentBridgeEdge};
    use super::super::conductance_types::{
        ConductanceProfile, HippoQueryIntent, InhibitedHubPhrase, PatternSeparationReport,
    };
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

    #[test]
    fn test_format_conductance_trace_bilingual_bitemporal_and_redaction() {
        let secret = concat!("sk-", "proj-conductance9876543210abcdef");

        let resp = ConductanceQueryResponse {
            response: HippoQueryResponse {
                mode: HippoRetrievalMode::PanyaForgeEnhanced,
                hits: vec![sample_hit(1, "Migration ADR", 0.891, false)],
                ppr_iterations: 8,
                ppr_entropy: 1.125,
                phrase_seed_count: 2,
                passage_seed_count: 1,
                ..HippoQueryResponse::default()
            },
            detected_intent: HippoQueryIntent::Temporal,
            intent_confidence: 0.92,
            intent_cues: vec!["as_of".to_string(), format!("cue:{secret}")],
            conductance_profile: ConductanceProfile::for_intent(HippoQueryIntent::Temporal),
            pattern_separation: PatternSeparationReport {
                enabled: true,
                hub_threshold_degree: 8,
                inhibited_hubs: vec![
                    InhibitedHubPhrase {
                        phrase_id: "phrase:system".to_string(),
                        surface: "system".to_string(),
                        degree: 24,
                        conductance_factor: 0.35,
                    },
                    InhibitedHubPhrase {
                        phrase_id: "phrase:service".to_string(),
                        surface: "service".to_string(),
                        degree: 18,
                        conductance_factor: 0.48,
                    },
                    InhibitedHubPhrase {
                        phrase_id: "phrase:secret".to_string(),
                        surface: format!("hub {secret}"),
                        degree: 14,
                        conductance_factor: 0.62,
                    },
                    InhibitedHubPhrase {
                        phrase_id: "phrase:overflow".to_string(),
                        surface: "overflow_hub".to_string(),
                        degree: 10,
                        conductance_factor: 0.75,
                    },
                ],
                orthogonalized_duplicates: 2,
                superseded_edges_attenuated: 5,
                as_of_filtered_passages: 3,
            },
            as_of: Some("2026-06-01".to_string()),
        };

        let (en, th) = format_conductance_trace(&resp);

        assert!(en.contains("Mode: PanyaForge Enhanced"));
        assert!(en.contains("Intent: temporal (92%) | Cues: as_of,"));
        assert!(en.contains("Bi-temporal as_of: 2026-06-01 | Filtered passages: 3"));
        assert!(en.contains(
            "Dentate-Gyrus Pattern Separation: 4 hubs inhibited, 2 duplicates orthogonalized, 5 superseded edges attenuated"
        ));
        assert!(en.contains("system (×0.35), service (×0.48), hub [REDACTED] (×0.62)"));
        assert!(!en.contains("overflow_hub"));

        assert!(th.contains("โหมด: PanyaForge Enhanced"));
        assert!(th.contains("เจตนาคำค้น: temporal (92%) | สัญญาณ: as_of,"));
        assert!(th.contains("จุดเวลากรอง (as_of): 2026-06-01 | คัดกรองย่อหน้าออก: 3"));
        assert!(th.contains(
            "การแยกแบบแผน Dentate-Gyrus: ยับยั้งโหนดศูนย์กลาง 4, ลดความซ้ำซ้อน 2, ลดน้ำหนักเส้นเชื่อมเก่า 5"
        ));
        assert!(th.contains("system (×0.35), service (×0.48), hub [REDACTED] (×0.62)"));
        assert!(!th.contains("overflow_hub"));

        for trace in [&en, &th] {
            assert!(!trace.contains(secret));
            assert!(trace.contains("[REDACTED]"));
        }

        let no_as_of = ConductanceQueryResponse {
            as_of: None,
            ..resp
        };
        let (en_no, th_no) = format_conductance_trace(&no_as_of);
        assert!(!en_no.contains("Bi-temporal as_of:"));
        assert!(!th_no.contains("จุดเวลากรอง (as_of):"));
    }

    #[test]
    fn test_format_multiresolution_trace_bilingual_empty_and_redaction() {
        let (empty_en, empty_th) = format_multiresolution_trace(&MultiResolutionOverlay::default());
        assert!(empty_en.contains("Community supernodes: 0 attached (0 edges)"));
        assert!(empty_en.contains("CA3 latent bridges: 0 predicted (0 edges)"));
        assert!(!empty_en.contains("| Top:"));
        assert!(empty_th.contains("โหนดชุมชนระดับสูง: แนบ 0 โหนด (0 เส้นเชื่อม)"));
        assert!(empty_th.contains("สะพานแฝง CA3: ทำนาย 0 เส้น (0 เส้นเชื่อม)"));
        assert!(!empty_th.contains("| เด่น:"));

        let secret = concat!("sk-", "proj-multires1234567890abcdefghijklmnop");
        let sample_supernode = |idx: usize, label: String| CommunitySupernode {
            id: format!("supernode:default:c{idx}"),
            namespace: "default".to_string(),
            label,
            summary: String::new(),
            member_passage_ids: Vec::new(),
            top_phrase_ids: Vec::new(),
            cohesion_score: 0.8,
        };
        let sample_latent = |idx: usize, a: &str, b: &str, score: f64, witnesses: Vec<String>| {
            LatentBridgeEdge {
                id: format!("latent:{idx:016x}"),
                phrase_a: format!("phrase:a{idx}"),
                surface_a: a.to_string(),
                phrase_b: format!("phrase:b{idx}"),
                surface_b: b.to_string(),
                score,
                adamic_adar: score,
                resource_allocation: score * 0.5,
                reason: "adamic_adar".to_string(),
                shared_witnesses: witnesses,
                namespaces: vec!["default".to_string()],
            }
        };

        let overlay = MultiResolutionOverlay {
            supernodes: vec![
                sample_supernode(1, "SQLite WAL Cluster".to_string()),
                sample_supernode(2, format!("Auth Cluster {secret}")),
                sample_supernode(3, "Overflow Third Supernode".to_string()),
            ],
            latent_bridges: vec![
                sample_latent(
                    1,
                    "SQLite",
                    "HippoPPR",
                    0.87,
                    vec!["DualGraph".to_string(), "PassageIndex".to_string()],
                ),
                sample_latent(2, "ฐานข้อมูล", "latency", 0.74, vec!["cache".to_string()]),
                sample_latent(3, "Token", &format!("Vault {secret}"), 0.63, vec!["kdf".to_string()]),
                sample_latent(4, "OverflowA", "OverflowB", 0.41, vec!["extra".to_string()]),
            ],
            supernode_edges_added: 12,
            latent_bridge_edges_added: 8,
            elapsed_ms: 5,
        };

        let (en, th) = format_multiresolution_trace(&overlay);

        assert!(en.contains(
            "Community supernodes: 3 attached (12 edges) | Top: SQLite WAL Cluster; Auth Cluster [REDACTED]"
        ));
        assert!(en.contains(
            "CA3 latent bridges: 4 predicted (8 edges) | Top: SQLite <~> HippoPPR (0.87 via DualGraph, PassageIndex); ฐานข้อมูล <~> latency (0.74 via cache); Token <~> Vault [REDACTED] (0.63 via kdf)"
        ));
        assert!(!en.contains("Overflow Third Supernode"));
        assert!(!en.contains("OverflowA"));

        assert!(th.contains(
            "โหนดชุมชนระดับสูง: แนบ 3 โหนด (12 เส้นเชื่อม) | เด่น: SQLite WAL Cluster; Auth Cluster [REDACTED]"
        ));
        assert!(th.contains(
            "สะพานแฝง CA3: ทำนาย 4 เส้น (8 เส้นเชื่อม) | เด่น: SQLite <~> HippoPPR (0.87 via DualGraph, PassageIndex); ฐานข้อมูล <~> latency (0.74 via cache); Token <~> Vault [REDACTED] (0.63 via kdf)"
        ));
        assert!(!th.contains("Overflow Third Supernode"));
        assert!(!th.contains("OverflowA"));

        for trace in [&en, &th] {
            assert!(!trace.contains(secret));
            assert!(trace.contains("[REDACTED]"));
        }
    }

    #[test]
    fn test_format_plasticity_trace_empty_populated_and_redacted() {
        let (empty_en, empty_th) = format_plasticity_trace(&SynapticPlasticityStats::default());
        assert_eq!(
            empty_en,
            "Hebbian Plasticity: 0 learned edges (neutral baseline 1.00x)"
        );
        assert_eq!(
            empty_th,
            "การปรับน้ำหนักไซแนปส์ Hebbian: ยังไม่มีขอบที่เรียนรู้ (ค่าเริ่มต้น 1.00x)"
        );

        let secret = concat!("sk-", "proj-plasticity1234567890abcdefgh");
        let sample_edge = |a: &str, b: &str, mult: f64| SynapticEdgeRecord {
            edge_key: format!("default|{a}|{b}"),
            node_a: a.to_string(),
            node_b: b.to_string(),
            namespace: "default".to_string(),
            multiplier: mult,
            ltp_count: u64::from(mult > 1.0),
            ltd_count: u64::from(mult < 1.0),
            last_updated: "2026-12-27T00:00:00Z".to_string(),
            last_reason: "positive_signal".to_string(),
        };

        let stats = SynapticPlasticityStats {
            version: 1,
            updated_at: "2026-12-27T00:00:00Z".to_string(),
            total_tracked_edges: 7,
            potentiated_edges: 4,
            depressed_edges: 2,
            neutral_edges: 1,
            mean_multiplier: 1.18,
            max_multiplier: 1.75,
            min_multiplier: 0.45,
            total_ltp_events: 9,
            total_ltd_events: 3,
            total_decay_runs: 1,
            top_potentiated: vec![
                sample_edge("phrase:sqlite", "passage:wal", 1.75),
                sample_edge("phrase:auth", &format!("passage:token {secret}"), 1.42),
                sample_edge("phrase:overflow_ltp", "passage:ignored_ltp", 1.25),
            ],
            top_depressed: vec![
                sample_edge("phrase:legacy", "passage:deprecated", 0.45),
                sample_edge(&format!("phrase:leak {secret}"), "passage:stale", 0.62),
                sample_edge("phrase:overflow_ltd", "passage:ignored_ltd", 0.80),
            ],
            ..SynapticPlasticityStats::default()
        };

        let (en, th) = format_plasticity_trace(&stats);

        assert!(en.contains(
            "Hebbian Plasticity: 7 learned edges (4 LTP potentiated, 2 LTD depressed, mean x1.18)"
        ));
        assert!(en.contains(
            "Top LTP: phrase:sqlite <-> passage:wal (x1.75); phrase:auth <-> passage:token [REDACTED] (x1.42)"
        ));
        assert!(en.contains(
            "Top LTD: phrase:legacy <-> passage:deprecated (x0.45); phrase:leak [REDACTED] <-> passage:stale (x0.62)"
        ));
        assert!(!en.contains("overflow_ltp"));
        assert!(!en.contains("overflow_ltd"));

        assert!(th.contains(
            "การปรับน้ำหนักไซแนปส์ Hebbian: 7 ขอบที่เรียนรู้ (เสริมแรง LTP 4, ลดน้ำหนัก LTD 2, ค่าเฉลี่ย x1.18)"
        ));
        assert!(th.contains(
            "ขอบเสริมแรงเด่น (LTP): phrase:sqlite <-> passage:wal (x1.75); phrase:auth <-> passage:token [REDACTED] (x1.42)"
        ));
        assert!(th.contains(
            "ขอบลดน้ำหนักเด่น (LTD): phrase:legacy <-> passage:deprecated (x0.45); phrase:leak [REDACTED] <-> passage:stale (x0.62)"
        ));
        assert!(!th.contains("overflow_ltp"));
        assert!(!th.contains("overflow_ltd"));

        for trace in [&en, &th] {
            assert!(!trace.contains(secret));
            assert!(trace.contains("[REDACTED]"));
        }
    }

    #[test]
    fn test_format_wave2_trace_skipped_triggered_and_redacted() {
        let sufficient = EvidenceSufficiencyReport {
            total_facets: 3,
            facet_coverage_ratio: 1.0,
            needs_wave2: false,
            ..EvidenceSufficiencyReport::default()
        };
        let (skip_en, skip_th) = format_wave2_trace(&sufficient, &sufficient, false, 0);
        assert!(skip_en.contains("Wave-1 evidence sufficient (facet coverage 100%)"));
        assert!(skip_en.contains("Wave-2 skipped"));
        assert!(skip_th.contains("หลักฐาน Wave-1 เพียงพอ (ครอบคลุมประเด็น 100%)"));
        assert!(skip_th.contains("ข้าม Wave-2"));

        let secret = concat!("sk-", "proj-wave2trace1234567890abcdefghij");
        let before = EvidenceSufficiencyReport {
            total_facets: 4,
            facet_coverage_ratio: 0.50,
            needs_wave2: true,
            trigger_reasons: vec![
                "low_facet_coverage".to_string(),
                format!("leaked_reason:{secret}"),
            ],
            missing_bridge_terms: vec![
                "sqlite_wal".to_string(),
                "checkpoint".to_string(),
                format!("vault {secret}"),
                "overflow_fourth_bridge".to_string(),
            ],
            ..EvidenceSufficiencyReport::default()
        };
        let after = EvidenceSufficiencyReport {
            total_facets: 4,
            facet_coverage_ratio: 1.0,
            needs_wave2: false,
            ..EvidenceSufficiencyReport::default()
        };

        let (en, th) = format_wave2_trace(&before, &after, true, 3);

        assert!(en.contains("Wave-2 Inhibitory PPR: facet coverage 50% -> 100%"));
        assert!(en.contains("+3 new passages"));
        assert!(en.contains("Reasons: low_facet_coverage, leaked_reason:[REDACTED]"));
        assert!(en.contains("Bridge terms: sqlite_wal, checkpoint, vault [REDACTED]"));
        assert!(!en.contains("overflow_fourth_bridge"));

        assert!(th.contains("Wave-2 Inhibitory PPR: ครอบคลุมประเด็น 50% -> 100%"));
        assert!(th.contains("เพิ่มย่อหน้าใหม่ +3"));
        assert!(th.contains("เหตุผล: low_facet_coverage, leaked_reason:[REDACTED]"));
        assert!(th.contains("คำเชื่อมสะพาน: sqlite_wal, checkpoint, vault [REDACTED]"));
        assert!(!th.contains("overflow_fourth_bridge"));

        for trace in [&en, &th] {
            assert!(!trace.contains(secret));
            assert!(trace.contains("[REDACTED]"));
        }
    }
}
