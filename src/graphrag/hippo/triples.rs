//! Deterministic zero-LLM OpenIE-style triple extraction for PanyaForge's
//! Neuro-Hippocampal Bipartite Dual-Graph.
//!
//! Combines two complementary sources:
//! 1. Existing `KnowledgeGraphSnapshot` edges and claims anchored to `HippoPassageNode`s.
//! 2. Direct bilingual English + Thai syntactic fact patterns over passage text,
//!    registering newly discovered canonical phrases into `phrases` (capped at
//!    `MAX_HIPPO_PHRASES`) and `alias_to_phrase_id`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;

use regex::Regex;
use sha2::{Digest, Sha256};

use crate::brain::types::{GraphClaim, GraphEdge, GraphEntity, KnowledgeGraphSnapshot};

use super::passage_nodes::passage_node_id;
use super::phrase_index::{canonicalize_phrase, compute_idf, phrase_node_id};
use super::types::{
    HippoPassageNode, HippoPhraseNode, HippoTriple, MAX_HIPPO_PHRASES, MAX_HIPPO_TRIPLES,
};

const MAX_SPAN_WORDS: usize = 6;
const MAX_SPAN_CHARS: usize = 64;
const MAX_THAI_USES_WINDOW_BYTES: usize = 240;
const MAX_SYNTACTIC_CANDIDATES_PER_PASSAGE: usize = 64;

const EN_STOP_PHRASES: &[&str] = &[
    "it", "this", "that", "these", "those", "they", "them", "we", "us", "you", "he", "she", "i",
    "there", "here", "one", "some", "all", "none", "something", "anything", "everything", "the",
    "a", "an",
];

const TH_STOP_PHRASES: &[&str] = &[
    "มัน",
    "นี้",
    "นั้น",
    "นี่",
    "นั่น",
    "เรา",
    "เขา",
    "ฉัน",
    "คุณ",
    "พวกเรา",
    "พวกเขา",
    "สิ่งนี้",
    "สิ่งนั้น",
];

const LEADING_NOISE_PREFIXES: &[&str] = &[
    "the ",
    "a ",
    "an ",
    "our ",
    "this ",
    "that ",
    "and ",
    "but ",
    "while ",
    "whereas ",
    "also ",
    "then ",
    "currently ",
    "now ",
    "recently ",
    "note: ",
    "และ",
    "แต่",
    "โดย",
    "ซึ่ง",
    "ทั้งนี้",
    "ปัจจุบัน",
    "ล่าสุด",
];

const SUBJECT_CLAUSE_DELIMITERS: &[&str] = &[
    " and ",
    " but ",
    " while ",
    " whereas ",
    " because ",
    " since ",
    "; ",
    ", ",
    " และ ",
    " แต่ ",
    " โดย ",
    " ซึ่ง ",
    " เพราะ ",
    " เนื่องจาก ",
];

const OBJECT_STOP_MARKERS: &[&str] = &[
    " because ",
    " since ",
    " due to ",
    " in order to ",
    " for ",
    " which ",
    " that ",
    " while ",
    " whereas ",
    " and ",
    " but ",
    " to improve ",
    " to reduce ",
    " to support ",
    " to build ",
    " to handle ",
    " เพราะ",
    " เนื่องจาก",
    " เพื่อ",
    " สำหรับ",
    " โดย",
    " ซึ่ง",
    " และ",
    " แต่",
    " (",
    ";",
    ",",
];

const THAI_USE_FORBIDDEN_LEFT: &[&str] = &["ผู้", "ค่า", "ไม่", "การ", "ให้", "ไป", "เลือก", "เงื่อน"];
const THAI_USE_FORBIDDEN_RIGHT: &[&str] = &["งาน", "จ่าย", "เวลา", "ได้", "การ", "สอย", "สืบ"];

struct SyntacticRegexes {
    en_migrated: Regex,
    en_replaced: Regex,
    en_decided: Regex,
    en_depends: Regex,
    en_uses: Regex,
    th_migrated: Regex,
    th_replaced: Regex,
    th_decided: Regex,
    th_depends: Regex,
}

fn syntactic_regexes() -> &'static SyntacticRegexes {
    static REGEXES: OnceLock<SyntacticRegexes> = OnceLock::new();
    REGEXES.get_or_init(|| SyntacticRegexes {
        en_migrated: Regex::new(
            r"(?i)^(?P<s>.+?)\bmigrated\s+from\s+(?P<old>.+?)\s+to\s+(?P<new>.+)$",
        )
        .expect("valid en_migrated regex"),
        en_replaced: Regex::new(
            r"(?i)^(?P<s>.+?)\breplaced\s+(?P<old>.+?)\s+with\s+(?P<new>.+)$",
        )
        .expect("valid en_replaced regex"),
        en_decided: Regex::new(r"(?i)^(?P<s>.+?)\bdecided\s+to\s+use\s+(?P<o>.+)$")
            .expect("valid en_decided regex"),
        en_depends: Regex::new(r"(?i)^(?P<s>.+?)\bdepends\s+on\s+(?P<o>.+)$")
            .expect("valid en_depends regex"),
        en_uses: Regex::new(r"(?i)^(?P<s>.+?)\buses\s+(?P<o>.+)$").expect("valid en_uses regex"),
        th_migrated: Regex::new(
            r"^(?P<s>.+?)ย้ายจาก\s*(?P<old>.+?)\s*(?:ไปเป็น|ไปยัง|ไปใช้|ไป)\s*(?P<new>.+)$",
        )
        .expect("valid th_migrated regex"),
        th_replaced: Regex::new(
            r"^(?P<s>.+?)เปลี่ยนจาก\s*(?P<old>.+?)\s*(?:มาเป็น|ไปเป็น|เป็น)\s*(?P<new>.+)$",
        )
        .expect("valid th_replaced regex"),
        th_decided: Regex::new(r"^(?P<s>.+?)ตัดสินใจเลือก(?:ใช้)?\s*(?P<o>.+)$")
            .expect("valid th_decided regex"),
        th_depends: Regex::new(r"^(?P<s>.+?)พึ่งพา\s*(?P<o>.+)$")
            .expect("valid th_depends regex"),
    })
}

/// Extracts deterministic OpenIE-style factual and causal triples from both
/// `KnowledgeGraphSnapshot` (`edges` + `claims`) and bilingual EN+TH syntactic
/// patterns across `passages`.
///
/// Newly discovered canonical phrases are registered into `phrases` (up to
/// `MAX_HIPPO_PHRASES`) and `alias_to_phrase_id`. Output triples are
/// deduplicated by `(subject_id, predicate, object_id, passage_id)` keeping
/// maximum confidence, capped at `MAX_HIPPO_TRIPLES`, and sorted by
/// `(id, passage_id)`.
pub fn extract_hippo_triples(
    kg: &KnowledgeGraphSnapshot,
    passages: &[HippoPassageNode],
    phrases: &mut Vec<HippoPhraseNode>,
    alias_to_phrase_id: &mut BTreeMap<String, String>,
) -> Vec<HippoTriple> {
    if passages.is_empty() {
        return Vec::new();
    }

    let total_passages = passages.len().max(1);

    let mut passage_by_id: HashMap<&str, &HippoPassageNode> =
        HashMap::with_capacity(passages.len());
    let mut passage_by_chunk_id: HashMap<&str, &HippoPassageNode> =
        HashMap::with_capacity(passages.len());
    for passage in passages {
        passage_by_id.insert(passage.id.as_str(), passage);
        passage_by_chunk_id.insert(passage.chunk_id.as_str(), passage);
    }

    let mut entity_by_id: HashMap<&str, &GraphEntity> =
        HashMap::with_capacity(kg.entities.len());
    for entity in &kg.entities {
        entity_by_id.insert(entity.id.as_str(), entity);
    }

    let mut phrase_idx_by_id: HashMap<String, usize> = HashMap::with_capacity(phrases.len());
    for (idx, phrase) in phrases.iter().enumerate() {
        phrase_idx_by_id.insert(phrase.id.clone(), idx);
        if !phrase.canonical.is_empty() {
            alias_to_phrase_id
                .entry(phrase.canonical.clone())
                .or_insert_with(|| phrase.id.clone());
        }
    }

    let mut dedup: BTreeMap<(String, String, String, String), HippoTriple> = BTreeMap::new();

    // 1. Ingest KnowledgeGraphSnapshot edges anchored to existing passages.
    for edge in &kg.edges {
        ingest_kg_edge(
            edge,
            &entity_by_id,
            &passage_by_id,
            &passage_by_chunk_id,
            total_passages,
            phrases,
            &mut phrase_idx_by_id,
            alias_to_phrase_id,
            &mut dedup,
        );
    }

    // 2. Ingest KnowledgeGraphSnapshot claims anchored to existing passages.
    for claim in &kg.claims {
        ingest_kg_claim(
            claim,
            &entity_by_id,
            &passage_by_id,
            &passage_by_chunk_id,
            total_passages,
            phrases,
            &mut phrase_idx_by_id,
            alias_to_phrase_id,
            &mut dedup,
        );
    }

    // 3. Direct bilingual EN + TH syntactic fact extraction over passages.
    for passage in passages {
        extract_syntactic_triples_from_passage(
            passage,
            total_passages,
            phrases,
            &mut phrase_idx_by_id,
            alias_to_phrase_id,
            &mut dedup,
        );
    }

    let mut triples: Vec<HippoTriple> = dedup.into_values().collect();
    if triples.len() > MAX_HIPPO_TRIPLES {
        triples.sort_by(|a, b| {
            b.confidence
                .total_cmp(&a.confidence)
                .then_with(|| a.id.cmp(&b.id))
                .then_with(|| a.passage_id.cmp(&b.passage_id))
        });
        triples.truncate(MAX_HIPPO_TRIPLES);
    }
    triples.sort_by(|a, b| a.id.cmp(&b.id).then_with(|| a.passage_id.cmp(&b.passage_id)));
    triples
}

#[allow(clippy::too_many_arguments)]
fn ingest_kg_edge(
    edge: &GraphEdge,
    entity_by_id: &HashMap<&str, &GraphEntity>,
    passage_by_id: &HashMap<&str, &HippoPassageNode>,
    passage_by_chunk_id: &HashMap<&str, &HippoPassageNode>,
    total_passages: usize,
    phrases: &mut Vec<HippoPhraseNode>,
    phrase_idx_by_id: &mut HashMap<String, usize>,
    alias_to_phrase_id: &mut BTreeMap<String, String>,
    dedup: &mut BTreeMap<(String, String, String, String), HippoTriple>,
) {
    if edge.source_id.trim().is_empty()
        || edge.target_id.trim().is_empty()
        || edge.source_id == edge.target_id
    {
        return;
    }

    let matched_passages =
        anchor_passages_for_chunks(&edge.source_chunk_ids, passage_by_id, passage_by_chunk_id);
    if matched_passages.is_empty() {
        return;
    }

    let predicate = normalize_predicate(&edge.relation);
    let relation_family = classify_relation_family(&predicate).to_string();
    let confidence = normalize_edge_confidence(edge.weight);

    for passage in matched_passages {
        let Some((subject_id, subject)) = resolve_entity_ref(
            &edge.source_id,
            entity_by_id,
            passage,
            total_passages,
            phrases,
            phrase_idx_by_id,
            alias_to_phrase_id,
        ) else {
            continue;
        };
        let Some((object_id, object)) = resolve_entity_ref(
            &edge.target_id,
            entity_by_id,
            passage,
            total_passages,
            phrases,
            phrase_idx_by_id,
            alias_to_phrase_id,
        ) else {
            continue;
        };
        if subject_id == object_id {
            continue;
        }

        let temporal_status =
            detect_temporal_status(passage, &predicate, &edge.evidence).to_string();
        let valid_from = non_empty_str(&edge.first_seen).or_else(|| passage.timestamp.clone());
        let valid_until = if temporal_status == "superseded" {
            non_empty_str(&edge.last_seen)
                .or_else(|| passage.timestamp.clone())
                .or_else(|| valid_from.clone())
        } else {
            None
        };

        insert_triple(
            dedup,
            build_triple(
                subject_id,
                subject,
                predicate.clone(),
                object_id,
                object,
                passage,
                confidence,
                relation_family.clone(),
                temporal_status,
                valid_from,
                valid_until,
            ),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn ingest_kg_claim(
    claim: &GraphClaim,
    entity_by_id: &HashMap<&str, &GraphEntity>,
    passage_by_id: &HashMap<&str, &HippoPassageNode>,
    passage_by_chunk_id: &HashMap<&str, &HippoPassageNode>,
    total_passages: usize,
    phrases: &mut Vec<HippoPhraseNode>,
    phrase_idx_by_id: &mut HashMap<String, usize>,
    alias_to_phrase_id: &mut BTreeMap<String, String>,
    dedup: &mut BTreeMap<(String, String, String, String), HippoTriple>,
) {
    if claim.subject_id.trim().is_empty() || claim.object_text.trim().is_empty() {
        return;
    }

    let Some(passage) =
        find_passage_for_chunk(&claim.source_chunk_id, passage_by_id, passage_by_chunk_id)
    else {
        return;
    };

    let Some((subject_id, subject)) = resolve_entity_ref(
        &claim.subject_id,
        entity_by_id,
        passage,
        total_passages,
        phrases,
        phrase_idx_by_id,
        alias_to_phrase_id,
    ) else {
        return;
    };

    let object_resolved = if entity_by_id.contains_key(claim.object_text.as_str()) {
        resolve_entity_ref(
            &claim.object_text,
            entity_by_id,
            passage,
            total_passages,
            phrases,
            phrase_idx_by_id,
            alias_to_phrase_id,
        )
    } else {
        let cleaned_obj = clean_object_span(&claim.object_text);
        ensure_phrase(
            &cleaned_obj,
            "concept",
            passage,
            total_passages,
            phrases,
            phrase_idx_by_id,
            alias_to_phrase_id,
        )
    };
    let Some((object_id, object)) = object_resolved else {
        return;
    };
    if subject_id == object_id {
        return;
    }

    let predicate = normalize_predicate(&claim.predicate);
    let relation_family = classify_relation_family(&predicate).to_string();
    let confidence = if claim.confidence.is_finite() {
        claim.confidence.clamp(0.0, 1.0)
    } else {
        0.7
    };
    let evidence_slice = [claim.object_text.clone()];
    let temporal_status = detect_temporal_status(passage, &predicate, &evidence_slice).to_string();
    let valid_from = non_empty_str(&claim.timestamp).or_else(|| passage.timestamp.clone());
    let valid_until = if temporal_status == "superseded" {
        valid_from.clone()
    } else {
        None
    };

    insert_triple(
        dedup,
        build_triple(
            subject_id,
            subject,
            predicate,
            object_id,
            object,
            passage,
            confidence,
            relation_family,
            temporal_status,
            valid_from,
            valid_until,
        ),
    );
}

#[derive(Debug)]
struct SyntacticCandidate {
    subject: String,
    predicate: &'static str,
    object: String,
    confidence: f64,
    force_superseded: bool,
}

fn extract_syntactic_triples_from_passage(
    passage: &HippoPassageNode,
    total_passages: usize,
    phrases: &mut Vec<HippoPhraseNode>,
    phrase_idx_by_id: &mut HashMap<String, usize>,
    alias_to_phrase_id: &mut BTreeMap<String, String>,
    dedup: &mut BTreeMap<(String, String, String, String), HippoTriple>,
) {
    let mut clauses = split_into_clauses(&passage.preview);
    let title = passage.doc_title.trim();
    if !title.is_empty() && !passage.preview.starts_with(title) {
        clauses.extend(split_into_clauses(title));
    }

    let mut passage_candidates = 0usize;
    for clause in clauses {
        if passage_candidates >= MAX_SYNTACTIC_CANDIDATES_PER_PASSAGE {
            break;
        }
        for cand in match_syntactic_patterns(&clause) {
            if passage_candidates >= MAX_SYNTACTIC_CANDIDATES_PER_PASSAGE {
                break;
            }
            passage_candidates += 1;
            let Some((subject_id, subject)) = ensure_phrase(
                &cand.subject,
                "phrase",
                passage,
                total_passages,
                phrases,
                phrase_idx_by_id,
                alias_to_phrase_id,
            ) else {
                continue;
            };
            let Some((object_id, object)) = ensure_phrase(
                &cand.object,
                "phrase",
                passage,
                total_passages,
                phrases,
                phrase_idx_by_id,
                alias_to_phrase_id,
            ) else {
                continue;
            };
            if subject_id == object_id {
                continue;
            }

            let predicate = cand.predicate.to_string();
            let relation_family = classify_relation_family(&predicate).to_string();
            let temporal_status = if cand.force_superseded
                || passage.is_superseded
                || is_superseded_predicate(&predicate)
            {
                "superseded".to_string()
            } else {
                "active".to_string()
            };
            let valid_from = passage.timestamp.clone();
            let valid_until = if temporal_status == "superseded" {
                passage.timestamp.clone()
            } else {
                None
            };

            insert_triple(
                dedup,
                build_triple(
                    subject_id,
                    subject,
                    predicate,
                    object_id,
                    object,
                    passage,
                    cand.confidence,
                    relation_family,
                    temporal_status,
                    valid_from,
                    valid_until,
                ),
            );
        }
    }
}

fn match_syntactic_patterns(clause: &str) -> Vec<SyntacticCandidate> {
    let rx = syntactic_regexes();
    let mut out = Vec::new();
    let mut matched_migration_or_replace = false;

    // 1. EN: `X migrated from Y to Z`
    if let Some(caps) = rx.en_migrated.captures(clause) {
        let s = clean_subject_span(&caps["s"]);
        let old = clean_object_span(&caps["old"]);
        let new = clean_object_span(&caps["new"]);
        push_migration_triples(&mut out, &s, &old, &new);
        matched_migration_or_replace = true;
    }

    // 2. EN: `X replaced Y with Z`
    if let Some(caps) = rx.en_replaced.captures(clause) {
        let s = clean_subject_span(&caps["s"]);
        let old = clean_object_span(&caps["old"]);
        let new = clean_object_span(&caps["new"]);
        push_replacement_triples(&mut out, &s, &old, &new);
        matched_migration_or_replace = true;
    }

    // 3. TH: `X ย้ายจาก Y ไป Z`
    if let Some(caps) = rx.th_migrated.captures(clause) {
        let s = clean_subject_span(&caps["s"]);
        let old = clean_object_span(&caps["old"]);
        let new = clean_object_span(&caps["new"]);
        push_migration_triples(&mut out, &s, &old, &new);
        matched_migration_or_replace = true;
    }

    // 4. TH: `X เปลี่ยนจาก Y เป็น Z`
    if let Some(caps) = rx.th_replaced.captures(clause) {
        let s = clean_subject_span(&caps["s"]);
        let old = clean_object_span(&caps["old"]);
        let new = clean_object_span(&caps["new"]);
        push_migration_triples(&mut out, &s, &old, &new);
        matched_migration_or_replace = true;
    }

    // 5. EN: `X decided to use Y`
    if let Some(caps) = rx.en_decided.captures(clause) {
        let s = clean_subject_span(&caps["s"]);
        let o = clean_object_span(&caps["o"]);
        if !s.is_empty() && !o.is_empty() {
            out.push(SyntacticCandidate {
                subject: s,
                predicate: "DECIDED_TO_USE",
                object: o,
                confidence: 0.86,
                force_superseded: false,
            });
        }
    }

    // 6. TH: `X ตัดสินใจเลือก Y`
    if let Some(caps) = rx.th_decided.captures(clause) {
        let s = clean_subject_span(&caps["s"]);
        let o = clean_object_span(&caps["o"]);
        if !s.is_empty() && !o.is_empty() {
            out.push(SyntacticCandidate {
                subject: s,
                predicate: "DECIDED_TO_USE",
                object: o,
                confidence: 0.86,
                force_superseded: false,
            });
        }
    }

    // 7. EN: `X depends on Y`
    if let Some(caps) = rx.en_depends.captures(clause) {
        let s = clean_subject_span(&caps["s"]);
        let o = clean_object_span(&caps["o"]);
        if !s.is_empty() && !o.is_empty() {
            out.push(SyntacticCandidate {
                subject: s,
                predicate: "DEPENDS_ON",
                object: o,
                confidence: 0.82,
                force_superseded: false,
            });
        }
    }

    // 8. TH: `X พึ่งพา Y`
    if let Some(caps) = rx.th_depends.captures(clause) {
        let s = clean_subject_span(&caps["s"]);
        let o = clean_object_span(&caps["o"]);
        if !s.is_empty() && !o.is_empty() {
            out.push(SyntacticCandidate {
                subject: s,
                predicate: "DEPENDS_ON",
                object: o,
                confidence: 0.82,
                force_superseded: false,
            });
        }
    }

    // 9. EN: `X uses Y`
    if let Some(caps) = rx.en_uses.captures(clause) {
        let s = clean_subject_span(&caps["s"]);
        let o = clean_object_span(&caps["o"]);
        if !s.is_empty() && !o.is_empty() {
            out.push(SyntacticCandidate {
                subject: s,
                predicate: "USES",
                object: o,
                confidence: 0.80,
                force_superseded: false,
            });
        }
    }

    // 10. TH: `X ใช้ Y` (skip inside migration/replace clauses where `ไปใช้` already matched)
    if !matched_migration_or_replace {
        extract_thai_uses(clause, &mut out);
    }

    out
}

fn push_migration_triples(out: &mut Vec<SyntacticCandidate>, s: &str, old: &str, new: &str) {
    if !s.is_empty() && !new.is_empty() {
        out.push(SyntacticCandidate {
            subject: s.to_string(),
            predicate: "MIGRATED_TO",
            object: new.to_string(),
            confidence: 0.88,
            force_superseded: false,
        });
    }
    if !s.is_empty() && !old.is_empty() {
        out.push(SyntacticCandidate {
            subject: s.to_string(),
            predicate: "MIGRATED_FROM",
            object: old.to_string(),
            confidence: 0.85,
            force_superseded: true,
        });
    }
    if !old.is_empty() && !new.is_empty() {
        out.push(SyntacticCandidate {
            subject: old.to_string(),
            predicate: "REPLACED_BY",
            object: new.to_string(),
            confidence: 0.85,
            force_superseded: true,
        });
    }
}

fn push_replacement_triples(out: &mut Vec<SyntacticCandidate>, s: &str, old: &str, new: &str) {
    if !old.is_empty() && !new.is_empty() {
        out.push(SyntacticCandidate {
            subject: old.to_string(),
            predicate: "REPLACED_BY",
            object: new.to_string(),
            confidence: 0.88,
            force_superseded: true,
        });
    }
    if !s.is_empty() && !new.is_empty() {
        out.push(SyntacticCandidate {
            subject: s.to_string(),
            predicate: "USES",
            object: new.to_string(),
            confidence: 0.82,
            force_superseded: false,
        });
    }
    if !s.is_empty() && !old.is_empty() {
        out.push(SyntacticCandidate {
            subject: s.to_string(),
            predicate: "REPLACED",
            object: old.to_string(),
            confidence: 0.84,
            force_superseded: false,
        });
    }
}

/// Extracts `X ใช้ Y` while guarding against Thai compound words like
/// `ผู้ใช้`, `ใช้งาน`, `ค่าใช้จ่าย`, `ไม่ใช่`, `เลือกใช้`, and `ไปใช้`.
fn extract_thai_uses(clause: &str, out: &mut Vec<SyntacticCandidate>) {
    const KEYWORD: &str = "ใช้";
    for (byte_idx, _) in clause.match_indices(KEYWORD) {
        if out.len() >= MAX_SYNTACTIC_CANDIDATES_PER_PASSAGE {
            break;
        }
        let mut left_start = byte_idx.saturating_sub(MAX_THAI_USES_WINDOW_BYTES);
        while left_start < byte_idx && !clause.is_char_boundary(left_start) {
            left_start += 1;
        }
        let right_start = byte_idx + KEYWORD.len();
        let mut right_end = (right_start + MAX_THAI_USES_WINDOW_BYTES).min(clause.len());
        while right_end > right_start && !clause.is_char_boundary(right_end) {
            right_end -= 1;
        }
        let left_raw = &clause[left_start..byte_idx];
        let right_raw = &clause[right_start..right_end];

        if THAI_USE_FORBIDDEN_LEFT
            .iter()
            .any(|prefix| left_raw.ends_with(prefix))
        {
            continue;
        }
        if THAI_USE_FORBIDDEN_RIGHT
            .iter()
            .any(|suffix| right_raw.starts_with(suffix))
        {
            continue;
        }

        let s = clean_subject_span(left_raw);
        let o = clean_object_span(right_raw);
        if !s.is_empty() && !o.is_empty() {
            out.push(SyntacticCandidate {
                subject: s,
                predicate: "USES",
                object: o,
                confidence: 0.80,
                force_superseded: false,
            });
        }
    }
}

fn anchor_passages_for_chunks<'a>(
    chunk_ids: &[String],
    passage_by_id: &HashMap<&str, &'a HippoPassageNode>,
    passage_by_chunk_id: &HashMap<&str, &'a HippoPassageNode>,
) -> Vec<&'a HippoPassageNode> {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut matched: Vec<&'a HippoPassageNode> = Vec::new();
    for chunk_id in chunk_ids {
        if let Some(p) = find_passage_for_chunk(chunk_id, passage_by_id, passage_by_chunk_id) {
            if seen.insert(p.id.as_str()) {
                matched.push(p);
            }
        }
    }
    matched.sort_by(|a, b| a.id.cmp(&b.id));
    matched
}

fn find_passage_for_chunk<'a>(
    chunk_id: &str,
    passage_by_id: &HashMap<&str, &'a HippoPassageNode>,
    passage_by_chunk_id: &HashMap<&str, &'a HippoPassageNode>,
) -> Option<&'a HippoPassageNode> {
    let trimmed = chunk_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    let pid = passage_node_id(trimmed);
    passage_by_id
        .get(pid.as_str())
        .or_else(|| passage_by_id.get(trimmed))
        .or_else(|| passage_by_chunk_id.get(trimmed))
        .copied()
}

fn resolve_entity_ref(
    entity_ref: &str,
    entity_by_id: &HashMap<&str, &GraphEntity>,
    passage: &HippoPassageNode,
    total_passages: usize,
    phrases: &mut Vec<HippoPhraseNode>,
    phrase_idx_by_id: &mut HashMap<String, usize>,
    alias_to_phrase_id: &mut BTreeMap<String, String>,
) -> Option<(String, String)> {
    if let Some(entity) = entity_by_id.get(entity_ref) {
        let mut candidate_keys: Vec<String> = Vec::with_capacity(2 + entity.aliases.len());
        let key_canon = canonicalize_phrase(&entity.canonical_key);
        if !key_canon.is_empty() {
            candidate_keys.push(key_canon);
        }
        let name_canon = canonicalize_phrase(&entity.name);
        if !name_canon.is_empty() {
            candidate_keys.push(name_canon);
        }
        for alias in &entity.aliases {
            let alias_canon = canonicalize_phrase(alias);
            if !alias_canon.is_empty() {
                candidate_keys.push(alias_canon);
            }
        }

        for key in &candidate_keys {
            if let Some(existing_id) = alias_to_phrase_id.get(key).cloned() {
                if let Some(&idx) = phrase_idx_by_id.get(&existing_id) {
                    let safe_surface = trim_phrase_punctuation(&sanitize_raw_phrase_text(&entity.name));
                    update_phrase_membership(
                        &mut phrases[idx],
                        &safe_surface,
                        passage,
                        total_passages,
                    );
                    for alias_key in &candidate_keys {
                        alias_to_phrase_id
                            .entry(alias_key.clone())
                            .or_insert_with(|| existing_id.clone());
                    }
                    return Some((existing_id, phrases[idx].surface.clone()));
                }
            }
        }

        let surface = if !entity.name.trim().is_empty() {
            entity.name.trim()
        } else {
            entity.canonical_key.trim()
        };
        let resolved = ensure_phrase(
            surface,
            entity.entity_type.as_str(),
            passage,
            total_passages,
            phrases,
            phrase_idx_by_id,
            alias_to_phrase_id,
        )?;
        for alias_key in candidate_keys {
            alias_to_phrase_id
                .entry(alias_key)
                .or_insert_with(|| resolved.0.clone());
        }
        return Some(resolved);
    }

    let stripped = entity_ref
        .trim()
        .strip_prefix("phrase:")
        .or_else(|| entity_ref.trim().strip_prefix("entity:"))
        .or_else(|| entity_ref.trim().strip_prefix("ent:"))
        .unwrap_or(entity_ref.trim());
    ensure_phrase(
        stripped,
        "concept",
        passage,
        total_passages,
        phrases,
        phrase_idx_by_id,
        alias_to_phrase_id,
    )
}

fn sanitize_raw_phrase_text(raw: &str) -> String {
    let redacted = crate::redact::redact_secrets(raw).0;
    redacted
        .chars()
        .filter(|&ch| {
            !matches!(
                ch,
                '\u{00AD}'
                    | '\u{061C}'
                    | '\u{200B}'..='\u{200F}'
                    | '\u{202A}'..='\u{202E}'
                    | '\u{2060}'
                    | '\u{2066}'..='\u{2069}'
                    | '\u{FEFF}'
            ) && (!ch.is_control() || ch.is_whitespace())
        })
        .collect()
}

fn ensure_phrase(
    raw_surface: &str,
    entity_type: &str,
    passage: &HippoPassageNode,
    total_passages: usize,
    phrases: &mut Vec<HippoPhraseNode>,
    phrase_idx_by_id: &mut HashMap<String, usize>,
    alias_to_phrase_id: &mut BTreeMap<String, String>,
) -> Option<(String, String)> {
    let sanitized_raw = sanitize_raw_phrase_text(raw_surface);
    let surface = trim_phrase_punctuation(&sanitized_raw);
    if surface.is_empty() {
        return None;
    }

    let canonical = canonicalize_phrase(&surface);
    if !is_valid_canonical_phrase(&canonical) {
        return None;
    }

    if let Some(existing_id) = alias_to_phrase_id.get(&canonical).cloned() {
        if let Some(&idx) = phrase_idx_by_id.get(&existing_id) {
            update_phrase_membership(&mut phrases[idx], &surface, passage, total_passages);
            return Some((existing_id, phrases[idx].surface.clone()));
        }
    }

    let pid = phrase_node_id(&canonical);
    if let Some(&idx) = phrase_idx_by_id.get(&pid) {
        update_phrase_membership(&mut phrases[idx], &surface, passage, total_passages);
        alias_to_phrase_id
            .entry(canonical)
            .or_insert_with(|| pid.clone());
        return Some((pid, phrases[idx].surface.clone()));
    }

    if phrases.len() >= MAX_HIPPO_PHRASES {
        return None;
    }

    let mut namespaces = Vec::new();
    let ns = passage.namespace.trim();
    if !ns.is_empty() {
        namespaces.push(ns.to_string());
    }
    let mut passage_ids = Vec::new();
    let passage_id = passage.id.trim();
    if !passage_id.is_empty() {
        passage_ids.push(passage_id.to_string());
    }

    let doc_freq = passage_ids.len();
    let node = HippoPhraseNode {
        id: pid.clone(),
        surface: surface.clone(),
        canonical: canonical.clone(),
        aliases: vec![surface.clone()],
        entity_type: entity_type.to_string(),
        doc_freq,
        idf_weight: compute_idf(total_passages, doc_freq),
        namespaces,
        passage_ids,
        degree: 0,
    };

    let idx = phrases.len();
    phrases.push(node);
    phrase_idx_by_id.insert(pid.clone(), idx);
    alias_to_phrase_id.insert(canonical, pid.clone());

    let lowered_surface = surface.to_lowercase();
    alias_to_phrase_id
        .entry(lowered_surface)
        .or_insert_with(|| pid.clone());

    Some((pid, surface))
}

fn ensure_sorted_deduped_nonempty(items: &mut Vec<String>) {
    items.retain(|s| !s.trim().is_empty());
    if !items.windows(2).all(|w| w[0] < w[1]) {
        items.sort();
        items.dedup();
    }
}

fn update_phrase_membership(
    phrase: &mut HippoPhraseNode,
    surface: &str,
    passage: &HippoPassageNode,
    total_passages: usize,
) {
    if !surface.is_empty() && !phrase.aliases.iter().any(|a| a == surface) {
        phrase.aliases.push(surface.to_string());
    }
    ensure_sorted_deduped_nonempty(&mut phrase.namespaces);
    let ns = passage.namespace.trim();
    if !ns.is_empty() {
        if let Err(pos) = phrase
            .namespaces
            .binary_search_by(|item| item.as_str().cmp(ns))
        {
            phrase.namespaces.insert(pos, ns.to_string());
        }
    }
    ensure_sorted_deduped_nonempty(&mut phrase.passage_ids);
    let prev_len = phrase.passage_ids.len();
    let pid = passage.id.trim();
    if !pid.is_empty() {
        if let Err(pos) = phrase
            .passage_ids
            .binary_search_by(|item| item.as_str().cmp(pid))
        {
            phrase.passage_ids.insert(pos, pid.to_string());
        }
    }
    if phrase.passage_ids.len() != prev_len || phrase.doc_freq != phrase.passage_ids.len() {
        phrase.doc_freq = phrase.passage_ids.len();
        phrase.idf_weight = compute_idf(total_passages, phrase.doc_freq);
    }
}

fn is_valid_canonical_phrase(canonical: &str) -> bool {
    if canonical.is_empty() || canonical.chars().count() < 2 {
        return false;
    }
    if !canonical.chars().any(|c| c.is_alphanumeric()) {
        return false;
    }
    if EN_STOP_PHRASES.contains(&canonical) || TH_STOP_PHRASES.contains(&canonical) {
        return false;
    }
    true
}

fn normalize_predicate(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_underscore = true;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_uppercase());
            prev_underscore = false;
        } else if (ch.is_whitespace() || matches!(ch, '_' | '-' | '/' | ':')) && !prev_underscore {
            out.push('_');
            prev_underscore = true;
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "RELATED_TO".to_string()
    } else {
        trimmed
    }
}

fn classify_relation_family(predicate: &str) -> &'static str {
    match predicate {
        "MIGRATED_TO"
        | "MIGRATED_FROM"
        | "REPLACED_BY"
        | "REPLACES"
        | "REPLACED"
        | "SUPERSEDES"
        | "SUPERSEDED_BY"
        | "DECIDED"
        | "DECIDED_TO_USE"
        | "CHOSE"
        | "CAUSED"
        | "CAUSES"
        | "CAUSED_BY"
        | "FIXED"
        | "FIXES"
        | "FIXED_BY"
        | "DEPRECATED"
        | "DEPRECATED_BY"
        | "LED_TO"
        | "RESULTED_IN"
        | "TRIGGERED"
        | "RESOLVED" => "causal",
        "DEPENDS_ON"
        | "REQUIRES"
        | "IMPORTS"
        | "CALLS"
        | "LINKS_TO"
        | "EXTENDS"
        | "IMPLEMENTS"
        | "BLOCKED_BY"
        | "BLOCKS"
        | "NEEDS" => "dependency",
        "USES"
        | "BUILT_WITH"
        | "RUNS_ON"
        | "DEPLOYED_ON"
        | "DEPLOYED_TO"
        | "HOSTED_ON"
        | "POWERED_BY"
        | "BACKED_BY"
        | "STORED_IN"
        | "SERVED_BY"
        | "CONFIGURED_WITH"
        | "INTEGRATES_WITH"
        | "WRITTEN_IN" => "runtime_stack",
        "OWNED_BY"
        | "OWNS"
        | "MAINTAINED_BY"
        | "MAINTAINS"
        | "AUTHORED_BY"
        | "AUTHORS"
        | "CREATED_BY"
        | "CREATED"
        | "MANAGED_BY"
        | "MANAGES"
        | "ASSIGNED_TO"
        | "BELONGS_TO"
        | "MEMBER_OF"
        | "PART_OF" => "ownership",
        _ => {
            if predicate.contains("MIGRAT")
                || predicate.contains("REPLAC")
                || predicate.contains("SUPERSED")
                || predicate.contains("DEPRECAT")
                || predicate.contains("DECID")
                || predicate.contains("CAUS")
            {
                "causal"
            } else if predicate.contains("DEPEND")
                || predicate.contains("REQUIR")
                || predicate.contains("IMPORT")
            {
                "dependency"
            } else if predicate.contains("DEPLOY")
                || predicate.contains("RUNS_ON")
                || predicate.contains("BUILT_WITH")
                || predicate.contains("HOSTED")
            {
                "runtime_stack"
            } else if predicate.contains("OWN")
                || predicate.contains("MAINTAIN")
                || predicate.contains("AUTHOR")
                || predicate.contains("MANAG")
            {
                "ownership"
            } else {
                "factual"
            }
        }
    }
}

fn is_superseded_predicate(predicate: &str) -> bool {
    matches!(
        predicate,
        "REPLACED_BY"
            | "SUPERSEDED_BY"
            | "DEPRECATED"
            | "DEPRECATED_BY"
            | "OBSOLETE"
            | "RETIRED"
            | "MIGRATED_FROM"
            | "FORMERLY_USED"
            | "USED_TO_USE"
    ) || predicate.contains("SUPERSEDED")
        || predicate.contains("DEPRECATED")
        || predicate.contains("REPLACED_BY")
        || predicate.contains("OBSOLETE")
}

fn detect_temporal_status(
    passage: &HippoPassageNode,
    predicate: &str,
    evidence: &[String],
) -> &'static str {
    if passage.is_superseded || is_superseded_predicate(predicate) {
        return "superseded";
    }
    for item in evidence {
        let lower = item.to_lowercase();
        if lower.contains("[superseded]")
            || lower.contains("status:superseded")
            || lower.contains("status: superseded")
            || lower.contains("[deprecated]")
            || lower.contains("status:deprecated")
            || lower.contains("status: deprecated")
        {
            return "superseded";
        }
    }
    "active"
}

fn normalize_edge_confidence(weight: f64) -> f64 {
    if !weight.is_finite() || weight <= 0.0 {
        0.5
    } else {
        weight.clamp(0.0, 1.0)
    }
}

fn sha256_hex(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    hex::encode(hasher.finalize())
}

fn deterministic_triple_id(
    subject_id: &str,
    predicate: &str,
    object_id: &str,
    passage_id: &str,
) -> String {
    let digest = sha256_hex(&format!("{subject_id}|{predicate}|{object_id}|{passage_id}"));
    format!("triple:{}", &digest[..16])
}

#[allow(clippy::too_many_arguments)]
fn build_triple(
    subject_id: String,
    subject: String,
    predicate: String,
    object_id: String,
    object: String,
    passage: &HippoPassageNode,
    confidence: f64,
    relation_family: String,
    temporal_status: String,
    valid_from: Option<String>,
    valid_until: Option<String>,
) -> HippoTriple {
    let id = deterministic_triple_id(&subject_id, &predicate, &object_id, &passage.id);
    HippoTriple {
        id,
        subject_id,
        subject,
        predicate,
        object_id,
        object,
        passage_id: passage.id.clone(),
        chunk_id: passage.chunk_id.clone(),
        doc_id: passage.doc_id.clone(),
        namespace: passage.namespace.clone(),
        confidence: (confidence.clamp(0.0, 1.0) * 1_000_000.0).round() / 1_000_000.0,
        relation_family,
        temporal_status,
        valid_from,
        valid_until,
    }
}

fn insert_triple(
    dedup: &mut BTreeMap<(String, String, String, String), HippoTriple>,
    candidate: HippoTriple,
) {
    let key = (
        candidate.subject_id.clone(),
        candidate.predicate.clone(),
        candidate.object_id.clone(),
        candidate.passage_id.clone(),
    );
    match dedup.get_mut(&key) {
        Some(existing) => {
            if candidate.confidence > existing.confidence {
                existing.confidence = candidate.confidence;
            }
            if candidate.temporal_status == "superseded" {
                existing.temporal_status = "superseded".to_string();
                if existing.valid_until.is_none() {
                    existing.valid_until = candidate.valid_until;
                }
            }
            if existing.valid_from.is_none() {
                existing.valid_from = candidate.valid_from;
            }
        }
        None => {
            dedup.insert(key, candidate);
        }
    }
}

fn split_into_clauses(text: &str) -> Vec<String> {
    let mut clauses = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let mut chars = text.char_indices().peekable();

    while let Some((idx, ch)) = chars.next() {
        let is_sentence_break = matches!(ch, '\n' | '\r' | ';' | '!' | '?')
            || (ch == '.'
                && chars
                    .peek()
                    .map(|(_, next)| next.is_whitespace() || matches!(next, ')' | ']' | '"' | '\''))
                    .unwrap_or(true));

        if is_sentence_break {
            let segment = text[start..idx].trim();
            if !segment.is_empty() {
                clauses.push(segment.to_string());
            }
            start = idx + ch.len_utf8();
        }
    }
    if start < bytes.len() {
        let segment = text[start..].trim();
        if !segment.is_empty() {
            clauses.push(segment.to_string());
        }
    }
    clauses
}

fn find_ascii_ci(haystack: &str, needle: &str) -> Option<usize> {
    let n = needle.len();
    if n == 0 || haystack.len() < n {
        return None;
    }
    let h_bytes = haystack.as_bytes();
    let n_bytes = needle.as_bytes();
    for pos in 0..=(h_bytes.len() - n) {
        if haystack.is_char_boundary(pos)
            && haystack.is_char_boundary(pos + n)
            && h_bytes[pos..pos + n].eq_ignore_ascii_case(n_bytes)
        {
            return Some(pos);
        }
    }
    None
}

fn rfind_ascii_ci(haystack: &str, needle: &str) -> Option<usize> {
    let n = needle.len();
    if n == 0 || haystack.len() < n {
        return None;
    }
    let h_bytes = haystack.as_bytes();
    let n_bytes = needle.as_bytes();
    for pos in (0..=(h_bytes.len() - n)).rev() {
        if haystack.is_char_boundary(pos)
            && haystack.is_char_boundary(pos + n)
            && h_bytes[pos..pos + n].eq_ignore_ascii_case(n_bytes)
        {
            return Some(pos);
        }
    }
    None
}

fn clean_subject_span(raw: &str) -> String {
    let mut span = raw.trim();

    // Keep the segment closest to the verb if multiple clauses precede it.
    let mut latest_cut: Option<usize> = None;
    for delim in SUBJECT_CLAUSE_DELIMITERS {
        if let Some(pos) = rfind_ascii_ci(span, delim) {
            let candidate_cut = pos + delim.len();
            latest_cut = Some(latest_cut.map_or(candidate_cut, |cur| cur.max(candidate_cut)));
        }
    }
    if let Some(cut) = latest_cut {
        span = span[cut..].trim();
    }

    let mut owned = strip_leading_noise(span);
    owned = trim_phrase_punctuation(&owned);
    truncate_words_from_right(&owned, MAX_SPAN_WORDS, MAX_SPAN_CHARS)
}

fn clean_object_span(raw: &str) -> String {
    let mut span = raw.trim();

    // Cut trailing rationale or follow-up clauses.
    let mut earliest_cut: Option<usize> = None;
    for marker in OBJECT_STOP_MARKERS {
        if let Some(pos) = find_ascii_ci(span, marker) {
            if pos > 0 {
                earliest_cut = Some(earliest_cut.map_or(pos, |cur| cur.min(pos)));
            }
        }
    }
    if let Some(cut) = earliest_cut {
        span = span[..cut].trim();
    }

    let mut owned = strip_leading_noise(span);
    owned = trim_phrase_punctuation(&owned);
    truncate_words_from_left(&owned, MAX_SPAN_WORDS, MAX_SPAN_CHARS)
}

fn strip_leading_noise(raw: &str) -> String {
    let mut cur = raw.trim();
    loop {
        let mut stripped = false;
        for prefix in LEADING_NOISE_PREFIXES {
            let plen = prefix.len();
            if cur.len() >= plen
                && cur.is_char_boundary(plen)
                && cur.as_bytes()[..plen].eq_ignore_ascii_case(prefix.as_bytes())
            {
                let rest = cur[plen..].trim();
                if !rest.is_empty() {
                    cur = rest;
                    stripped = true;
                    break;
                }
            }
        }
        if !stripped {
            break;
        }
    }
    cur.to_string()
}

fn trim_phrase_punctuation(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches(|c: char| {
        matches!(
            c,
            '.' | ','
                | ';'
                | ':'
                | '!'
                | '?'
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
                | '"'
                | '\''
                | '`'
                | '“'
                | '”'
                | '‘'
                | '’'
                | '•'
                | '*'
                | '-'
        )
    });
    trimmed.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_words_from_right(text: &str, max_words: usize, max_chars: usize) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    let joined = if words.len() > max_words {
        words[words.len() - max_words..].join(" ")
    } else {
        text.to_string()
    };
    if joined.chars().count() <= max_chars {
        return joined;
    }
    let skip = joined.chars().count() - max_chars;
    joined.chars().skip(skip).collect::<String>().trim().to_string()
}

fn truncate_words_from_left(text: &str, max_words: usize, max_chars: usize) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    let joined = if words.len() > max_words {
        words[..max_words].join(" ")
    } else {
        text.to_string()
    };
    if joined.chars().count() <= max_chars {
        return joined;
    }
    joined.chars().take(max_chars).collect::<String>().trim().to_string()
}

fn non_empty_str(s: &str) -> Option<String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::EntityType;

    fn make_passage(
        chunk_id: &str,
        namespace: &str,
        preview: &str,
        is_superseded: bool,
    ) -> HippoPassageNode {
        HippoPassageNode {
            id: passage_node_id(chunk_id),
            chunk_id: chunk_id.to_string(),
            doc_id: format!("doc:{chunk_id}"),
            doc_title: String::new(),
            source_path: None,
            namespace: namespace.to_string(),
            preview: preview.to_string(),
            tokens: Vec::new(),
            token_count: preview.split_whitespace().count(),
            timestamp: Some("2026-04-01T00:00:00Z".to_string()),
            phrase_ids: Vec::new(),
            is_superseded,
        }
    }

    fn make_entity(id: &str, name: &str, entity_type: EntityType) -> GraphEntity {
        GraphEntity {
            id: id.to_string(),
            name: name.to_string(),
            canonical_key: name.to_lowercase(),
            entity_type,
            aliases: Vec::new(),
            description: String::new(),
            namespaces: vec!["default".to_string()],
            source_doc_ids: Vec::new(),
            source_chunk_ids: Vec::new(),
            mention_count: 1,
            degree: 1,
            pagerank: 0.1,
            community_id: None,
            first_seen: "2026-04-01T00:00:00Z".to_string(),
            last_seen: "2026-04-01T00:00:00Z".to_string(),
        }
    }

    #[test]
    fn test_extract_en_syntactic_triples_and_registers_phrases() {
        let passages = vec![
            make_passage(
                "c1",
                "core",
                "PanyaForge migrated from Diesel to SQLx for faster async queries.",
                false,
            ),
            make_passage(
                "c2",
                "core",
                "SearchEngine replaced Lucene with Tantivy. Backend uses Axum and Worker depends on Tokio.",
                false,
            ),
            make_passage("c3", "core", "TeamAlpha decided to use Rust.", false),
        ];

        let kg = KnowledgeGraphSnapshot::default();
        let mut phrases = Vec::new();
        let mut aliases = BTreeMap::new();

        let triples = extract_hippo_triples(&kg, &passages, &mut phrases, &mut aliases);

        assert!(triples.iter().any(|t| {
            t.subject == "PanyaForge"
                && t.predicate == "MIGRATED_TO"
                && t.object == "SQLx"
                && t.relation_family == "causal"
                && t.temporal_status == "active"
        }));
        assert!(triples.iter().any(|t| {
            t.subject == "Diesel"
                && t.predicate == "REPLACED_BY"
                && t.object == "SQLx"
                && t.temporal_status == "superseded"
        }));
        assert!(triples.iter().any(|t| {
            t.subject == "Lucene"
                && t.predicate == "REPLACED_BY"
                && t.object == "Tantivy"
                && t.temporal_status == "superseded"
        }));
        assert!(triples.iter().any(|t| {
            t.subject == "Backend"
                && t.predicate == "USES"
                && t.object == "Axum"
                && t.relation_family == "runtime_stack"
        }));
        assert!(triples.iter().any(|t| {
            t.subject == "Worker"
                && t.predicate == "DEPENDS_ON"
                && t.object == "Tokio"
                && t.relation_family == "dependency"
        }));
        assert!(triples.iter().any(|t| {
            t.subject == "TeamAlpha"
                && t.predicate == "DECIDED_TO_USE"
                && t.object == "Rust"
                && t.relation_family == "causal"
        }));

        // Newly discovered canonical phrases must be registered.
        assert!(aliases.contains_key(&canonicalize_phrase("SQLx")));
        assert!(phrases.iter().any(|p| p.id == phrase_node_id(&canonicalize_phrase("Tokio"))));
    }

    #[test]
    fn test_extract_th_syntactic_triples_and_avoids_compound_false_positives() {
        let passages = vec![
            make_passage(
                "th1",
                "th",
                "ระบบค้นหา ย้ายจาก Elasticsearch ไป Tantivy เพื่อลดหน่วยความจำ",
                false,
            ),
            make_passage("th2", "th", "PanyaForge เปลี่ยนจาก Diesel เป็น SQLx", false),
            make_passage("th3", "th", "Backend ใช้ Axum และ Indexer พึ่งพา Tokio", false),
            make_passage("th4", "th", "ทีมพัฒนา ตัดสินใจเลือก Rust สำหรับระบบหลัก", false),
            make_passage("th5", "th", "ผู้ใช้งานสามารถตรวจสอบค่าใช้จ่ายได้", false),
        ];

        let kg = KnowledgeGraphSnapshot::default();
        let mut phrases = Vec::new();
        let mut aliases = BTreeMap::new();

        let triples = extract_hippo_triples(&kg, &passages, &mut phrases, &mut aliases);

        assert!(triples.iter().any(|t| {
            t.subject == "ระบบค้นหา"
                && t.predicate == "MIGRATED_TO"
                && t.object == "Tantivy"
                && t.temporal_status == "active"
        }));
        assert!(triples.iter().any(|t| {
            t.subject == "PanyaForge"
                && t.predicate == "MIGRATED_TO"
                && t.object == "SQLx"
        }));
        assert!(triples.iter().any(|t| {
            t.subject == "Backend"
                && t.predicate == "USES"
                && t.object == "Axum"
        }));
        assert!(triples.iter().any(|t| {
            t.subject == "Indexer"
                && t.predicate == "DEPENDS_ON"
                && t.object == "Tokio"
        }));
        assert!(triples.iter().any(|t| {
            t.subject == "ทีมพัฒนา"
                && t.predicate == "DECIDED_TO_USE"
                && t.object == "Rust"
        }));

        // `ผู้ใช้งาน` and `ค่าใช้จ่าย` must not emit spurious USES triples.
        assert!(!triples.iter().any(|t| t.chunk_id == "th5"));
    }

    #[test]
    fn test_kg_edge_claim_ingestion_dedup_and_temporal_status() {
        let passages = vec![
            make_passage("c_active", "eng", "Backend uses Axum.", false),
            make_passage("c_old", "eng", "LegacyService uses Flask.", true),
        ];

        let kg = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-04-01T00:00:00Z".to_string(),
            entities: vec![
                make_entity("e_backend", "Backend", EntityType::Project),
                make_entity("e_axum", "Axum", EntityType::Tool),
                make_entity("e_team", "PlatformTeam", EntityType::Organization),
                make_entity("e_legacy", "LegacyService", EntityType::Project),
                make_entity("e_flask", "Flask", EntityType::Tool),
            ],
            edges: vec![
                // Higher-confidence KG edge duplicates syntactic `Backend USES Axum` in c_active.
                GraphEdge {
                    id: "edge1".to_string(),
                    source_id: "e_backend".to_string(),
                    target_id: "e_axum".to_string(),
                    relation: "uses".to_string(),
                    weight: 0.95,
                    evidence: vec!["Backend uses Axum.".to_string()],
                    source_chunk_ids: vec!["c_active".to_string(), "missing_chunk".to_string()],
                    first_seen: "2026-04-01T00:00:00Z".to_string(),
                    last_seen: "2026-04-01T00:00:00Z".to_string(),
                },
                // Ownership edge.
                GraphEdge {
                    id: "edge2".to_string(),
                    source_id: "e_backend".to_string(),
                    target_id: "e_team".to_string(),
                    relation: "owned_by".to_string(),
                    weight: 0.9,
                    evidence: Vec::new(),
                    source_chunk_ids: vec!["c_active".to_string()],
                    first_seen: "2026-04-01T00:00:00Z".to_string(),
                    last_seen: "2026-04-01T00:00:00Z".to_string(),
                },
                // Superseded via predicate on active passage.
                GraphEdge {
                    id: "edge3".to_string(),
                    source_id: "e_flask".to_string(),
                    target_id: "e_axum".to_string(),
                    relation: "REPLACED_BY".to_string(),
                    weight: 0.92,
                    evidence: Vec::new(),
                    source_chunk_ids: vec!["c_active".to_string()],
                    first_seen: "2026-04-01T00:00:00Z".to_string(),
                    last_seen: "2026-04-02T00:00:00Z".to_string(),
                },
            ],
            claims: vec![GraphClaim {
                id: "claim1".to_string(),
                subject_id: "e_legacy".to_string(),
                predicate: "uses".to_string(),
                object_text: "Flask".to_string(),
                confidence: 0.77,
                source_chunk_id: "c_old".to_string(),
                timestamp: "2026-01-15T00:00:00Z".to_string(),
            }],
            communities: Vec::new(),
        };

        let mut phrases = Vec::new();
        let mut aliases = BTreeMap::new();
        let triples = extract_hippo_triples(&kg, &passages, &mut phrases, &mut aliases);

        // Deduplicated Backend USES Axum keeps max confidence (0.95 from KG over 0.80 syntactic).
        let backend_uses_axum: Vec<&HippoTriple> = triples
            .iter()
            .filter(|t| {
                t.subject == "Backend" && t.predicate == "USES" && t.object == "Axum"
            })
            .collect();
        assert_eq!(backend_uses_axum.len(), 1);
        assert!((backend_uses_axum[0].confidence - 0.95).abs() < 1e-9);
        assert_eq!(
            backend_uses_axum[0].id,
            deterministic_triple_id(
                &backend_uses_axum[0].subject_id,
                "USES",
                &backend_uses_axum[0].object_id,
                &passage_node_id("c_active"),
            )
        );
        assert!(backend_uses_axum[0].id.starts_with("triple:"));
        assert_eq!(backend_uses_axum[0].id.len(), "triple:".len() + 16);

        // Ownership classification.
        assert!(triples.iter().any(|t| {
            t.predicate == "OWNED_BY" && t.relation_family == "ownership"
        }));

        // Superseded by predicate.
        assert!(triples.iter().any(|t| {
            t.predicate == "REPLACED_BY" && t.temporal_status == "superseded"
        }));

        // Superseded by anchoring passage `is_superseded`.
        assert!(triples.iter().any(|t| {
            t.chunk_id == "c_old"
                && t.predicate == "USES"
                && t.temporal_status == "superseded"
        }));

        // Deterministic sort by (id, passage_id).
        for pair in triples.windows(2) {
            let lhs = (&pair[0].id, &pair[0].passage_id);
            let rhs = (&pair[1].id, &pair[1].passage_id);
            assert!(lhs <= rhs, "triples must be sorted by (id, passage_id)");
        }
    }
}
