//! Second Brain / RAG / GraphRAG -> Fine-Tuning Dataset Synthesizer.
//!
//! Exports Second Brain chunks, documents, knowledge graphs, and personal memories
//! into training-ready JSONL datasets directly compatible with PanyaForge's
//! fine-tuning pipelines (`sft_chatml`, `reasoning_cot`, `embedding`, `dpo`, `tool_calling`).

use crate::brain::ingest::{load_chunks, load_documents};
use crate::brain::memory::list_memories;
use crate::brain::types::{
    BrainChunk, BrainDatasetExportConfig, BrainDatasetExportResult, BrainDatasetFormat,
    BrainDocument, GraphClaim, GraphCommunity, GraphEdge, GraphEntity, KnowledgeGraphSnapshot,
    MemoryItem, MemoryKind,
};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::graphrag::load_or_build_graph;
use crate::postprocess::validators::validate_and_repair_record;
use crate::rag::bm25::Bm25Index;
use crate::types::{FinetuneParadigm, PostprocessConfig};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

const MAX_SYNTHESIS_EXAMPLES: usize = 50_000;
const DEFAULT_VAL_RATIO: f64 = 0.1;
const MIN_CHUNK_CHARS: usize = 12;
const PASSAGE_MAX_CHARS: usize = 1_200;
const ANSWER_MAX_CHARS: usize = 650;
const TRIPLET_TEXT_MAX_CHARS: usize = 1_600;
const ABSTENTION_RATIO: f64 = 0.15;

const ALL_BRAIN_DATASET_FORMATS: [BrainDatasetFormat; 5] = [
    BrainDatasetFormat::RagSft,
    BrainDatasetFormat::GraphSft,
    BrainDatasetFormat::EmbeddingTriplets,
    BrainDatasetFormat::RagDpo,
    BrainDatasetFormat::MemorySft,
];

const RAG_SYSTEM_PROMPT_EN: &str = "You are a grounded Second Brain assistant. Answer the user's question strictly using the numbered context passages [1], [2], ... Cite supporting passages inline like [1]. If the provided passages do not contain the answer, clearly state that the context does not contain enough information instead of guessing.";
const RAG_SYSTEM_PROMPT_TH: &str = "คุณคือผู้ช่วย Second Brain ที่ตอบคำถามโดยอ้างอิงเฉพาะเนื้อหาในบริบทหมายเลข [1], [2], ... อย่างเคร่งครัด โปรดระบุแหล่งอ้างอิงเช่น [1] ในคำตอบ หากบริบทที่ให้มาไม่มีข้อมูลเพียงพอ ให้แจ้งตามตรงว่าไม่พบข้อมูลในบริบทแทนการคาดเดา";

const GRAPH_SYSTEM_PROMPT: &str = "You are a Knowledge Graph reasoning assistant. Walk through entities, directed relations, verified claims, and community summaries inside <think>...</think> tags, then provide a concise, grounded final answer.";

const MEMORY_SYSTEM_PROMPT_EN: &str = "You are a personalized Second Brain assistant distilled from the user's own preferences, architectural decisions, workflows, and project conventions. Apply their remembered rules consistently and directly.";
const MEMORY_SYSTEM_PROMPT_TH: &str = "คุณคือผู้ช่วย Second Brain ส่วนตัวที่เรียนรู้ความชอบ การตัดสินใจด้านสถาปัตยกรรม ขั้นตอนการทำงาน และแนวปฏิบัติของเจ้าของระบบ โปรดตอบให้สอดคล้องกับความทรงจำที่บันทึกไว้อย่างแม่นยำ";

const MCP_TOOL_SYSTEM_PROMPT_EN: &str = "You are an agentic Second Brain assistant equipped with PanyaForge MCP tools. Choose the right tool before answering: use `panyaforge_brain_recall` for user preferences, rules, and past decisions; `panyaforge_rag_query` (with mode=\"hybrid\") for searching project notes and code; `panyaforge_graph_query` or `panyaforge_graph_path` for multi-hop entity and architecture questions; and `panyaforge_brain_remember` to persist new durable decisions. Ground every final answer strictly in the tool output.";
const MCP_TOOL_SYSTEM_PROMPT_TH: &str = "คุณคือผู้ช่วย Second Brain เชิงเอเจนต์ที่มีเครื่องมือ PanyaForge MCP เลือกใช้เครื่องมือให้เหมาะกับงานก่อนตอบเสมอ: ใช้ `panyaforge_brain_recall` สำหรับความชอบ กฎ และการตัดสินใจเดิม; ใช้ `panyaforge_rag_query` (mode=\"hybrid\") สำหรับค้นหาโน้ตและโค้ดโปรเจกต์; ใช้ `panyaforge_graph_query` หรือ `panyaforge_graph_path` สำหรับคำถามความสัมพันธ์หลายช่วงและสถาปัตยกรรม; และใช้ `panyaforge_brain_remember` เมื่อต้องบันทึกการตัดสินใจหรือกฎถาวรใหม่ โดยตอบอ้างอิงจากผลลัพธ์ของเครื่องมืออย่างเคร่งครัด";

fn synthesize_format(
    paths: &StorePaths,
    cfg: &BrainDatasetExportConfig,
) -> Result<(Vec<(String, Value)>, FormatSummaryNotes)> {
    if effective_max_examples(cfg.max_examples) == 0 {
        return Ok((Vec::new(), FormatSummaryNotes::default()));
    }
    let namespace = normalized_namespace(cfg.namespace.as_deref());

    let result = match cfg.format {
        BrainDatasetFormat::RagSft => {
            let docs = load_documents(paths).context("failed to load brain documents")?;
            let chunks = resolve_effective_chunks(
                load_chunks(paths).context("failed to load brain chunks")?,
                &docs,
                namespace.as_deref(),
            );
            synthesize_rag_sft(&chunks, &docs, cfg)
        }
        BrainDatasetFormat::GraphSft => {
            let loaded_graph =
                load_or_build_graph(paths).context("failed to load or build knowledge graph")?;
            let all_chunks = load_chunks(paths).unwrap_or_default();
            let (graph, chunks) = if let Some(ns) = namespace.as_deref() {
                let scoped_graph = crate::graphrag::search::filter_snapshot_by_scopes(
                    &loaded_graph,
                    &all_chunks,
                    &[ns.to_string()],
                );
                let scoped_chunks: Vec<BrainChunk> = all_chunks
                    .into_iter()
                    .filter(|c| matches_namespace(&c.namespace, Some(ns)))
                    .collect();
                (scoped_graph, scoped_chunks)
            } else {
                (loaded_graph, all_chunks)
            };
            synthesize_graph_sft(&graph, &chunks, cfg)
        }
        BrainDatasetFormat::EmbeddingTriplets => {
            let docs = load_documents(paths).context("failed to load brain documents")?;
            let chunks = resolve_effective_chunks(
                load_chunks(paths).context("failed to load brain chunks")?,
                &docs,
                namespace.as_deref(),
            );
            synthesize_embedding_triplets(&chunks, &docs, cfg)
        }
        BrainDatasetFormat::RagDpo => {
            let docs = load_documents(paths).context("failed to load brain documents")?;
            let chunks = resolve_effective_chunks(
                load_chunks(paths).context("failed to load brain chunks")?,
                &docs,
                namespace.as_deref(),
            );
            synthesize_rag_dpo(&chunks, &docs, cfg)
        }
        BrainDatasetFormat::MemorySft => {
            let memories = list_memories(paths, namespace.as_deref(), false)
                .context("failed to list brain memories")?;
            synthesize_memory_sft(&memories, cfg)
        }
    };

    Ok(result)
}

/// Synthesize, schema-validate, and atomically export a fine-tuning dataset from the local Second Brain store.
pub fn export_brain_dataset(
    paths: &StorePaths,
    cfg: &BrainDatasetExportConfig,
) -> Result<BrainDatasetExportResult> {
    let _ = resolve_output_dir(paths, cfg)?;
    let (rows, format_notes) = synthesize_format(paths, cfg)?;
    write_dataset_export(paths, cfg, rows, format_notes)
}

/// Synthesize, schema-validate, and atomically export a fine-tuning dataset from
/// the local Second Brain store while enforcing strict namespace scope narrowing
/// for Scoped Guest Tokens.
///
/// - When `allowed_scopes` is `None`, delegates directly to [`export_brain_dataset`].
/// - When `allowed_scopes` is `Some(scopes)`:
///   - Rejects empty or whitespace-only `scopes`.
///   - Rejects any explicit `cfg.namespace` outside `scopes` (case-insensitive).
///   - When `cfg.namespace` is `None` (or whitespace-only), defaults to the sole
///     permitted scope if `scopes` resolves to a single namespace, or refuses
///     unbounded cross-scope export when multiple scopes exist unless a permitted
///     namespace is explicitly selected.
pub fn export_brain_dataset_scoped(
    paths: &StorePaths,
    cfg: &BrainDatasetExportConfig,
    allowed_scopes: Option<&[String]>,
) -> Result<BrainDatasetExportResult> {
    let Some(scopes) = allowed_scopes else {
        return export_brain_dataset(paths, cfg);
    };

    let mut permitted_scopes: Vec<String> = Vec::new();
    let mut seen_lower: HashSet<String> = HashSet::new();
    for raw in scopes {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if seen_lower.insert(trimmed.to_ascii_lowercase()) {
            permitted_scopes.push(trimmed.to_string());
        }
    }

    if permitted_scopes.is_empty() {
        bail!("cannot export brain dataset: allowed_scopes is empty");
    }

    let selected_namespace = match normalized_namespace(cfg.namespace.as_deref()) {
        Some(requested) => {
            if permitted_scopes
                .iter()
                .any(|scope| scope.eq_ignore_ascii_case(&requested))
            {
                requested
            } else {
                bail!("requested namespace '{requested}' is outside allowed token scopes");
            }
        }
        None if permitted_scopes.len() == 1 => permitted_scopes.swap_remove(0),
        None => {
            bail!(
                "cross-scope dataset export requires selecting a specific namespace from allowed_scopes"
            );
        }
    };

    let mut scoped_cfg = cfg.clone();
    scoped_cfg.namespace = Some(selected_namespace);
    export_brain_dataset(paths, &scoped_cfg)
}

/// Export an all-in-one fine-tuning curriculum bundle across all 5 Second Brain dataset formats
/// (`RagSft`, `GraphSft`, `EmbeddingTriplets`, `RagDpo`, `MemorySft`), skipping any format
/// that yields 0 valid examples without aborting the remaining exports.
pub fn export_all_brain_datasets(
    paths: &StorePaths,
    namespace: Option<String>,
    max_examples_per_format: usize,
) -> Result<Vec<BrainDatasetExportResult>> {
    validate_export_path(&paths.exports, "exports directory")?;
    let capped_max = effective_max_examples(max_examples_per_format);
    if capped_max == 0 {
        return Ok(Vec::new());
    }
    let mut results = Vec::new();
    for format in ALL_BRAIN_DATASET_FORMATS {
        let cfg = BrainDatasetExportConfig {
            format,
            namespace: namespace.clone(),
            max_examples: capped_max,
            ..BrainDatasetExportConfig::default()
        };
        let (rows, format_notes) = synthesize_format(paths, &cfg)?;
        let (validated_rows, validation) = validate_export_rows(cfg.format, rows);
        if validated_rows.is_empty() {
            continue;
        }
        let res = write_validated_export(paths, &cfg, validated_rows, validation, format_notes)?;
        results.push(res);
    }
    Ok(results)
}

/// Mine hard-negative triplets, correction DPO pairs, and retrieval SFT samples
/// from logged retrieval feedback and write the resulting flywheel datasets to disk.
pub fn export_flywheel_datasets(
    paths: &StorePaths,
    namespace: Option<&str>,
) -> Result<crate::bridge::flywheel::MinedFlywheelData> {
    crate::bridge::flywheel::mine_hard_negatives_from_feedback(paths, namespace, true)
}

/// Summary report and persisted manifest for the complete 6-track Second Brain
/// fine-tuning dataset suite (all 5 [`BrainDatasetFormat`] tracks plus the
/// agentic MCP `tool_calling` track).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct FullSecondBrainSuiteReport {
    pub formats_exported: usize,
    pub total_train_examples: usize,
    pub total_val_examples: usize,
    pub results: Vec<BrainDatasetExportResult>,
    pub manifest_path: String,
    #[serde(default)]
    pub flywheel_triplets_count: usize,
    #[serde(default)]
    pub flywheel_dpo_pairs_count: usize,
    #[serde(default)]
    pub flywheel_sft_samples_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flywheel_written_files: Vec<String>,
    #[serde(default)]
    pub workflow_skill_sft_count: usize,
}

/// Export the complete 6-track Second Brain fine-tuning suite:
/// all 5 [`BrainDatasetFormat`] tracks (`RagSft`, `GraphSft`, `EmbeddingTriplets`,
/// `RagDpo`, `MemorySft`) plus the 6th agentic MCP `tool_calling` track.
///
/// Any track that yields 0 valid examples is skipped cleanly without aborting the
/// remaining tracks. Writes an atomic JSON manifest to
/// `paths.exports.join("second_brain_suite_manifest.json")`.
pub fn export_full_second_brain_suite(
    paths: &StorePaths,
    namespace: Option<String>,
    max_examples_per_format: usize,
) -> Result<FullSecondBrainSuiteReport> {
    validate_export_path(&paths.exports, "exports directory")?;
    let capped_max = effective_max_examples(max_examples_per_format);
    let mut results = export_all_brain_datasets(paths, namespace.clone(), capped_max)?;

    let prepared_mcp =
        prepare_mcp_tool_calling_dataset(paths, namespace.as_deref(), capped_max)?;
    if !prepared_mcp.validated_rows.is_empty() {
        results.push(write_mcp_tool_calling_dataset(paths, prepared_mcp, None)?);
    }

    let (
        flywheel_triplets_count,
        flywheel_dpo_pairs_count,
        flywheel_sft_samples_count,
        flywheel_written_files,
    ) = if capped_max == 0 {
        (0, 0, 0, Vec::new())
    } else {
        match crate::bridge::flywheel::mine_hard_negatives_from_feedback(
            paths,
            namespace.as_deref(),
            true,
        ) {
            Ok(mined) => (
                mined.triplets.len(),
                mined.dpo_pairs.len(),
                mined.sft_samples.len(),
                mined.written_files,
            ),
            Err(_) => (0, 0, 0, Vec::new()),
        }
    };

    let workflow_skill_rows = if capped_max == 0 {
        Vec::new()
    } else {
        synthesize_workflow_skill_sft(paths, namespace.as_deref()).unwrap_or_default()
    };
    let workflow_skill_sft_count = if workflow_skill_rows.is_empty() {
        0
    } else {
        let workflow_skill_path = paths.exports.join("workflow_skill_sft.jsonl");
        write_jsonl_atomic(&workflow_skill_path, &workflow_skill_rows)?;
        workflow_skill_rows.len()
    };

    let formats_exported = results.len();
    let total_train_examples = results.iter().map(|r| r.train_examples).sum();
    let total_val_examples = results.iter().map(|r| r.val_examples).sum();
    let manifest_path = paths.exports.join("second_brain_suite_manifest.json");
    validate_export_path(&manifest_path, "suite manifest path")?;

    let report = FullSecondBrainSuiteReport {
        formats_exported,
        total_train_examples,
        total_val_examples,
        results,
        manifest_path: manifest_path.to_string_lossy().into_owned(),
        flywheel_triplets_count,
        flywheel_dpo_pairs_count,
        flywheel_sft_samples_count,
        flywheel_written_files,
        workflow_skill_sft_count,
    };

    let mut manifest_json = serde_json::to_value(&report)
        .context("failed to serialize FullSecondBrainSuiteReport")?;
    if let Value::Object(map) = &mut manifest_json {
        map.insert(
            "license_governance".to_string(),
            json!({
                "origin": "local_second_brain",
                "distillation_taint_risk": false,
                "pii_redaction_applied": true,
            }),
        );
    }

    let manifest_bytes = serde_json::to_vec_pretty(&manifest_json)
        .context("failed to serialize FullSecondBrainSuiteReport manifest")?;
    atomic_write(&manifest_path, &manifest_bytes).with_context(|| {
        format!(
            "failed to write Second Brain suite manifest to {}",
            manifest_path.display()
        )
    })?;

    Ok(report)
}

#[derive(Debug, Default)]
struct FormatSummaryNotes {
    notes_en: Vec<String>,
    notes_th: Vec<String>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct SchemaValidationSummary {
    checked: usize,
    valid: usize,
    repaired: usize,
    dropped: usize,
}

/// Recommended PanyaForge fine-tuning paradigm ID for each Second Brain dataset format.
pub fn recommended_paradigm(format: BrainDatasetFormat) -> &'static str {
    match format {
        BrainDatasetFormat::RagSft => "sft_chatml",
        BrainDatasetFormat::GraphSft => "reasoning_cot",
        BrainDatasetFormat::EmbeddingTriplets => "embedding",
        BrainDatasetFormat::RagDpo => "dpo",
        BrainDatasetFormat::MemorySft => "sft_chatml",
    }
}

/// Metadata catalog describing all 6 Second Brain fine-tuning dataset synthesis tracks.
pub fn brain_dataset_formats_catalog() -> Vec<serde_json::Value> {
    vec![
        json!({
            "id": BrainDatasetFormat::RagSft.as_str(),
            "name_en": "Grounded RAG SFT",
            "name_th": "ชุดฝึก RAG แบบอ้างอิงแหล่งที่มา (SFT)",
            "description_en": "Synthesizes ChatML instruction pairs grounded in numbered Second Brain context passages [1], [2], ... with inline citations and abstention negatives.",
            "description_th": "สังเคราะห์ชุดคำสั่ง ChatML ที่ตอบจากบริบท Second Brain แบบมีหมายเลขอ้างอิง [1], [2], ... พร้อมตัวอย่างปฏิเสธการตอบเมื่อข้อมูลไม่เพียงพอ",
            "recommended_paradigm": recommended_paradigm(BrainDatasetFormat::RagSft),
            "schema_preview": {
                "messages": [
                    { "role": "system", "content": "Answer strictly from numbered passages [1], [2] and cite inline." },
                    { "role": "user", "content": "Context:\n[1] ...\n\nQuestion: ..." },
                    { "role": "assistant", "content": "... [1]" }
                ],
                "source": "brain_rag_sft",
                "namespace": "default",
                "abstention": false
            },
            "ideal_use_case_en": "Teaching a model to cite local knowledge passages accurately and refuse unsupported queries without hallucinating.",
            "ideal_use_case_th": "เหมาะสำหรับฝึกโมเดลให้ตอบคำถามโดยอ้างอิงเอกสารในเครื่องอย่างถูกต้องและปฏิเสธเมื่อไม่พบหลักฐาน"
        }),
        json!({
            "id": BrainDatasetFormat::GraphSft.as_str(),
            "name_en": "Knowledge Graph Reasoning SFT",
            "name_th": "ชุดฝึกการให้เหตุผลจากกราฟความรู้ (Graph CoT)",
            "description_en": "Generates multi-hop entity, relation, claim, and community synthesis examples with explicit <think>...</think> reasoning traces.",
            "description_th": "สร้างตัวอย่างการให้เหตุผลหลายช่วงจากเอนทิตี ความสัมพันธ์ ข้อเท็จจริง และกลุ่มความรู้ พร้อมขั้นตอนการคิดในแท็ก <think>...</think>",
            "recommended_paradigm": recommended_paradigm(BrainDatasetFormat::GraphSft),
            "schema_preview": {
                "messages": [
                    { "role": "system", "content": "Walk through entities, relations, and claims inside <think>...</think>." },
                    { "role": "user", "content": "How are Component A and Service B connected?" },
                    { "role": "assistant", "content": "<think>\nA -> M -> B\n</think>\n\nComponent A depends on Service B via M." }
                ],
                "source": "brain_graph_sft",
                "reasoning_type": "multi_hop",
                "hops": 2,
                "entities": ["entity_a", "entity_m", "entity_b"]
            },
            "ideal_use_case_en": "Training chain-of-thought models to trace architecture dependencies and multi-hop relationships across projects.",
            "ideal_use_case_th": "เหมาะสำหรับฝึกโมเดลการคิดเป็นขั้นตอนเพื่อเชื่อมโยงสถาปัตยกรรมและความสัมพันธ์หลายทอดข้ามเอกสาร"
        }),
        json!({
            "id": BrainDatasetFormat::EmbeddingTriplets.as_str(),
            "name_en": "Contrastive Embedding Triplets",
            "name_th": "ชุดสามส่วนสำหรับฝึก Embedding (Triplets)",
            "description_en": "Mines (query, positive, negative) triplets from Second Brain chunks using BM25 and lexical hard-negative selection.",
            "description_th": "สกัดชุดสามส่วน (query, positive, negative) จากชิ้นส่วนเอกสารใน Second Brain ด้วยการคัดเลือก hard negative ผ่าน BM25 และคำศัพท์ใกล้เคียง",
            "recommended_paradigm": recommended_paradigm(BrainDatasetFormat::EmbeddingTriplets),
            "schema_preview": {
                "query": "How is vector retrieval ranked?",
                "positive": "Hybrid search fuses BM25 lexical scores with dense embeddings via RRF.",
                "negative": "Configure nightly cron backups for local SQLite snapshots.",
                "mining_strategy": "bm25_hard_negative",
                "source": "brain_embedding_triplets"
            },
            "ideal_use_case_en": "Domain-adapting dense retrievers such as BGE-M3 on bilingual Thai/English technical notes and codebase vocabulary.",
            "ideal_use_case_th": "เหมาะสำหรับปรับจูนโมเดลค้นหาเอกสารอย่าง BGE-M3 ให้แม่นยำกับคำศัพท์เฉพาะทางและโน้ตสองภาษาไทย-อังกฤษ"
        }),
        json!({
            "id": BrainDatasetFormat::RagDpo.as_str(),
            "name_en": "Faithfulness Alignment DPO",
            "name_th": "ชุดฝึกคัดเลือกความแม่นยำไม่หลอนข้อมูล (RAG DPO)",
            "description_en": "Builds (prompt, chosen, rejected) preference pairs contrasting cited grounded answers or honest abstentions against ungrounded hallucinations.",
            "description_th": "สร้างคู่เปรียบเทียบ (prompt, chosen, rejected) ระหว่างคำตอบที่มีแหล่งอ้างอิงหรือปฏิเสธอย่างซื่อสัตย์ กับคำตอบที่แต่งเติมโดยไร้หลักฐาน",
            "recommended_paradigm": recommended_paradigm(BrainDatasetFormat::RagDpo),
            "schema_preview": {
                "prompt": "Context:\n[1] ...\n\nQuestion: ...",
                "chosen": "Grounded answer backed by passage [1].",
                "rejected": "Unsupported claim contradicting the context.",
                "format": "dpo",
                "source": "brain_rag_dpo",
                "abstention": false
            },
            "ideal_use_case_en": "Post-SFT preference alignment to sharpen citation faithfulness and suppress fabricated claims under noisy retrieval.",
            "ideal_use_case_th": "เหมาะสำหรับปรับแนวทางหลัง SFT เพื่อลดอาการแต่งเรื่องและบังคับให้โมเดลยึดมั่นกับบริบทที่ค้นพบ"
        }),
        json!({
            "id": BrainDatasetFormat::MemorySft.as_str(),
            "name_en": "Personal Memory Distillation SFT",
            "name_th": "ชุดฝึกกลั่นความทรงจำและกฎส่วนตัว (Memory SFT)",
            "description_en": "Distills saved preferences, architectural decisions, workflows, and pinned rules from Second Brain memories into ChatML dialogue.",
            "description_th": "กลั่นความชอบ การตัดสินใจด้านสถาปัตยกรรม ขั้นตอนการทำงาน และกฎที่ปักหมุดไว้ใน Second Brain เป็นชุดบทสนทนา ChatML",
            "recommended_paradigm": recommended_paradigm(BrainDatasetFormat::MemorySft),
            "schema_preview": {
                "messages": [
                    { "role": "system", "content": "Apply the user's remembered preferences and project conventions." },
                    { "role": "user", "content": "What coding conventions should we follow in this workspace?" },
                    { "role": "assistant", "content": "Follow the pinned workspace rules and atomic write helpers." }
                ],
                "source": "brain_memory_sft",
                "memory_kind": "decision",
                "pinned": true
            },
            "ideal_use_case_en": "Personalizing a local assistant so it internalizes recurring team conventions, coding preferences, and durable decisions.",
            "ideal_use_case_th": "เหมาะสำหรับปรับแต่งผู้ช่วยส่วนตัวให้จดจำสไตล์การทำงาน มาตรฐานโค้ด และการตัดสินใจสำคัญโดยไม่ต้องย้ำทุกครั้ง"
        }),
        json!({
            "id": "mcp_tool_calling",
            "name_en": "Agentic MCP Tool-Calling SFT",
            "name_th": "ชุดฝึกเอเจนต์เรียกใช้เครื่องมือ MCP (Tool Calling)",
            "description_en": "Synthesizes multi-turn OpenAI-format tool-calling trajectories across all 5 PanyaForge MCP brain, RAG, and Knowledge Graph tools.",
            "description_th": "สังเคราะห์บทสนทนาการเรียกใช้เครื่องมือรูปแบบ OpenAI ครบทั้ง 5 เครื่องมือ PanyaForge MCP สำหรับความทรงจำ RAG และกราฟความรู้",
            "recommended_paradigm": FinetuneParadigm::ToolCalling.as_str(),
            "schema_preview": {
                "tools": [{ "type": "function", "function": { "name": "panyaforge_rag_query" } }],
                "messages": [
                    { "role": "system", "content": "Choose the right PanyaForge MCP tool before answering." },
                    { "role": "user", "content": "Find notes about hybrid retrieval." },
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "panyaforge_rag_query",
                                "arguments": "{\"query\":\"hybrid retrieval\",\"mode\":\"hybrid\"}"
                            }
                        }]
                    },
                    { "role": "tool", "tool_call_id": "call_1", "name": "panyaforge_rag_query", "content": "{\"hits\":[]}" },
                    { "role": "assistant", "content": "Based on panyaforge_rag_query ..." }
                ],
                "source": "brain_mcp_tool_calling"
            },
            "ideal_use_case_en": "Training local agentic models to choose the right MCP recall, hybrid RAG, graph traversal, or memory-write tool autonomously.",
            "ideal_use_case_th": "เหมาะสำหรับฝึกโมเดลเอเจนต์ในเครื่องให้เลือกเรียกเครื่องมือค้นความทรงจำ ค้นเอกสาร ไล่กราฟ และบันทึกกฎใหม่ได้เองอย่างแม่นยำ"
        }),
    ]
}

// GraphSft emits ChatML messages with <think> blocks; FinetuneParadigm validates it via SftChatml.
fn validation_paradigm(format: BrainDatasetFormat) -> FinetuneParadigm {
    match format {
        BrainDatasetFormat::RagSft
        | BrainDatasetFormat::GraphSft
        | BrainDatasetFormat::MemorySft => FinetuneParadigm::SftChatml,
        BrainDatasetFormat::EmbeddingTriplets => FinetuneParadigm::Embeddings,
        BrainDatasetFormat::RagDpo => FinetuneParadigm::Dpo,
    }
}

fn validate_export_rows(
    format: BrainDatasetFormat,
    rows: Vec<(String, Value)>,
) -> (Vec<(String, Value)>, SchemaValidationSummary) {
    validate_export_rows_for_paradigm(validation_paradigm(format), rows)
}

fn validate_export_rows_for_paradigm(
    paradigm: FinetuneParadigm,
    rows: Vec<(String, Value)>,
) -> (Vec<(String, Value)>, SchemaValidationSummary) {
    let pp_cfg = PostprocessConfig {
        paradigm,
        ..PostprocessConfig::default()
    };
    let mut summary = SchemaValidationSummary {
        checked: rows.len(),
        ..SchemaValidationSummary::default()
    };
    let mut valid_rows = Vec::with_capacity(rows.len());

    for (key, mut value) in rows {
        sanitize_and_redact_value(&mut value);
        let outcome = validate_and_repair_record(value, &pp_cfg);
        if let Some(mut clean_record) = outcome.record {
            sanitize_and_redact_value(&mut clean_record);
            summary.valid += 1;
            if outcome.repaired {
                summary.repaired += 1;
            }
            valid_rows.push((key, clean_record));
        } else {
            summary.dropped += 1;
        }
    }

    (valid_rows, summary)
}

fn sanitize_and_redact_str(input: &str) -> String {
    let cleaned: Cow<'_, str> = if input.contains('\0') || input.contains('\r') {
        Cow::Owned(
            input
                .replace('\0', "")
                .replace("\r\n", "\n")
                .replace('\r', "\n"),
        )
    } else {
        Cow::Borrowed(input)
    };
    crate::redact::redact(&cleaned)
}

fn redact_and_truncate(text: &str, max_chars: usize) -> String {
    let redacted = sanitize_and_redact_str(text);
    truncate_chars(redacted.trim(), max_chars)
}

fn sanitize_and_redact_value(value: &mut Value) {
    match value {
        Value::String(s) => {
            *s = sanitize_and_redact_str(s);
        }
        Value::Array(items) => {
            for item in items {
                sanitize_and_redact_value(item);
            }
        }
        Value::Object(map) => {
            for val in map.values_mut() {
                sanitize_and_redact_value(val);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

fn sanitize_and_redact_rows(rows: &mut [(String, Value)]) {
    for (_, value) in rows {
        sanitize_and_redact_value(value);
    }
}

fn non_nul_trimmed_chars(text: &str) -> usize {
    if !text.contains('\0') {
        return text.trim().chars().count();
    }
    text.replace('\0', "").trim().chars().count()
}

fn normalized_namespace(ns: Option<&str>) -> Option<String> {
    ns.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn effective_max_examples(max_examples: usize) -> usize {
    max_examples.min(MAX_SYNTHESIS_EXAMPLES)
}

fn clamp_val_ratio(val_ratio: f64) -> f64 {
    if val_ratio.is_finite() {
        val_ratio.clamp(0.0, 0.4)
    } else {
        DEFAULT_VAL_RATIO
    }
}

fn matches_namespace(item_ns: &str, filter: Option<&str>) -> bool {
    match filter {
        Some(ns) => item_ns.trim().eq_ignore_ascii_case(ns),
        None => true,
    }
}

fn validate_export_path(path: &Path, label: &str) -> Result<()> {
    if path.as_os_str().as_encoded_bytes().contains(&0) {
        bail!("{label} must not contain NUL bytes");
    }
    let raw = path.as_os_str().to_string_lossy();
    if raw.chars().any(|c| matches!(c, '\r' | '\n')) {
        bail!("{label} must not contain newline control characters");
    }
    if path.components().any(|c| matches!(c, Component::ParentDir))
        || raw.split(['/', '\\']).any(|seg| seg == "..")
    {
        bail!("{label} must not contain '..' path traversal");
    }
    Ok(())
}

fn resolve_output_dir(paths: &StorePaths, cfg: &BrainDatasetExportConfig) -> Result<PathBuf> {
    if let Some(raw) = cfg.output_dir.as_deref() {
        if raw.contains('\0') {
            bail!("output_dir must not contain NUL bytes");
        }
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let custom = PathBuf::from(trimmed);
            validate_export_path(&custom, "output_dir")?;
            return Ok(custom);
        }
    }
    validate_export_path(&paths.exports, "exports directory")?;
    let dir = paths.exports.join(format!("brain_{}", cfg.format.as_str()));
    validate_export_path(&dir, "export subdirectory")?;
    Ok(dir)
}

fn resolve_mcp_output_dir(paths: &StorePaths, out_dir: Option<&Path>) -> Result<PathBuf> {
    if let Some(custom) = out_dir {
        if custom.as_os_str().as_encoded_bytes().contains(&0) {
            bail!("out_dir must not contain NUL bytes");
        }
        if !custom.as_os_str().is_empty() {
            validate_export_path(custom, "out_dir")?;
            return Ok(custom.to_path_buf());
        }
    }
    validate_export_path(&paths.exports, "exports directory")?;
    let dir = paths.exports.join("brain_mcp_tool_calling");
    validate_export_path(&dir, "export subdirectory")?;
    Ok(dir)
}

/// Filter chunks by namespace, falling back to synthesizing chunks from documents if no chunks exist yet.
fn resolve_effective_chunks(
    chunks: Vec<BrainChunk>,
    docs: &[BrainDocument],
    namespace: Option<&str>,
) -> Vec<BrainChunk> {
    let mut filtered: Vec<BrainChunk> = chunks
        .into_iter()
        .filter(|c| {
            matches_namespace(&c.namespace, namespace)
                && non_nul_trimmed_chars(&c.text) >= MIN_CHUNK_CHARS
        })
        .collect();

    if filtered.is_empty() {
        filtered = docs
            .iter()
            .filter(|d| {
                matches_namespace(&d.namespace, namespace)
                    && non_nul_trimmed_chars(&d.content) >= MIN_CHUNK_CHARS
            })
            .map(|doc| {
                let text = doc.content.trim().to_string();
                let char_end = text.chars().count();
                BrainChunk {
                    id: format!("doc-chunk-{}", doc.id),
                    doc_id: doc.id.clone(),
                    doc_title: doc.title.clone(),
                    kind: doc.kind,
                    namespace: doc.namespace.clone(),
                    source: doc.source.clone(),
                    source_path: doc.source_path.clone(),
                    section: String::new(),
                    chunk_index: 0,
                    total_chunks: 1,
                    token_estimate: (char_end / 4).max(1),
                    char_start: 0,
                    char_end,
                    text,
                    tags: doc.tags.clone(),
                    created_at: doc.created_at.clone(),
                    content_hash: doc.content_hash.clone(),
                }
            })
            .collect();
    }

    filtered.sort_by(|a, b| {
        a.doc_id
            .cmp(&b.doc_id)
            .then_with(|| a.chunk_index.cmp(&b.chunk_index))
            .then_with(|| a.id.cmp(&b.id))
    });
    filtered
}

fn write_dataset_export(
    paths: &StorePaths,
    cfg: &BrainDatasetExportConfig,
    rows: Vec<(String, Value)>,
    format_notes: FormatSummaryNotes,
) -> Result<BrainDatasetExportResult> {
    let (validated_rows, validation) = validate_export_rows(cfg.format, rows);
    write_validated_export(paths, cfg, validated_rows, validation, format_notes)
}

fn write_validated_export(
    paths: &StorePaths,
    cfg: &BrainDatasetExportConfig,
    rows: Vec<(String, Value)>,
    validation: SchemaValidationSummary,
    mut format_notes: FormatSummaryNotes,
) -> Result<BrainDatasetExportResult> {
    let val_ratio = clamp_val_ratio(cfg.val_ratio);
    let (train_rows, val_rows) = deterministic_train_val_split(rows, val_ratio);

    let out_dir = resolve_output_dir(paths, cfg)?;
    let train_path = out_dir.join("train.jsonl");
    let val_path = out_dir.join("val.jsonl");

    write_jsonl_atomic(&train_path, &train_rows)?;
    write_jsonl_atomic(&val_path, &val_rows)?;

    let paradigm = recommended_paradigm(cfg.format);
    let total = train_rows.len() + val_rows.len();
    let ns_label = normalized_namespace(cfg.namespace.as_deref());

    let mut notes_en = Vec::new();
    let mut notes_th = Vec::new();

    if total == 0 {
        notes_en.push(format!(
            "Exported 0 examples for format '{}' (no matching Second Brain items found). Ingest notes, build the knowledge graph, or add memories first.",
            cfg.format.as_str()
        ));
        notes_th.push(format!(
            "ส่งออกได้ 0 ตัวอย่างสำหรับรูปแบบ '{}' (ไม่พบข้อมูลใน Second Brain ที่ตรงเงื่อนไข) กรุณานำเข้าเอกสาร สร้างกราฟความรู้ หรือบันทึกความทรงจำก่อน",
            cfg.format.as_str()
        ));
    } else {
        notes_en.push(format!(
            "Exported {} examples ({} train / {} val, val_ratio={:.2}) in '{}' format for PanyaForge '{}' pipeline.",
            total,
            train_rows.len(),
            val_rows.len(),
            val_ratio,
            cfg.format.as_str(),
            paradigm
        ));
        notes_th.push(format!(
            "ส่งออกชุดข้อมูล {} ตัวอย่าง (train {} / val {}, val_ratio={:.2}) ในรูปแบบ '{}' พร้อมใช้กับไปป์ไลน์ '{}' ของ PanyaForge",
            total,
            train_rows.len(),
            val_rows.len(),
            val_ratio,
            cfg.format.as_str(),
            paradigm
        ));
    }

    if validation.checked > 0 {
        let val_paradigm = validation_paradigm(cfg.format).as_str();
        notes_en.push(format!(
            "Schema validation ({}): {}/{} valid, {} repaired, {} dropped.",
            val_paradigm,
            validation.valid,
            validation.checked,
            validation.repaired,
            validation.dropped
        ));
        notes_th.push(format!(
            "ตรวจสอบสคีมา ({}): ผ่าน {}/{} รายการ, ซ่อมแซมอัตโนมัติ {} รายการ, ตัดออก {} รายการ",
            val_paradigm,
            validation.valid,
            validation.checked,
            validation.repaired,
            validation.dropped
        ));
    }

    if let Some(ns) = ns_label {
        notes_en.push(format!("Filtered to namespace '{}'.", ns));
        notes_th.push(format!("กรองเฉพาะเนมสเปซ '{}'", ns));
    }

    notes_en.append(&mut format_notes.notes_en);
    notes_th.append(&mut format_notes.notes_th);

    Ok(BrainDatasetExportResult {
        format: cfg.format,
        train_path: train_path.to_string_lossy().into_owned(),
        val_path: val_path.to_string_lossy().into_owned(),
        train_examples: train_rows.len(),
        val_examples: val_rows.len(),
        recommended_paradigm: paradigm.to_string(),
        notes_en,
        notes_th,
    })
}

fn write_jsonl_atomic(path: &Path, rows: &[Value]) -> Result<()> {
    validate_export_path(path, "dataset output path")?;
    let mut buf = String::new();
    for row in rows {
        let mut line =
            serde_json::to_string(row).context("failed to serialize dataset JSONL row")?;
        if line.contains('\u{2028}') {
            line = line.replace('\u{2028}', "\\u2028");
        }
        if line.contains('\u{2029}') {
            line = line.replace('\u{2029}', "\\u2029");
        }
        if line.contains('\n') || line.contains('\r') || line.contains('\0') {
            bail!("serialized JSONL row contains unescaped control characters");
        }
        buf.push_str(&line);
        buf.push('\n');
    }
    atomic_write(path, buf.as_bytes())
        .with_context(|| format!("failed to write dataset file {}", path.display()))
}

// ============================================================================
// Deterministic Hashing, Splitting & Text Utilities (UTF-8 / Thai safe)
// ============================================================================

fn fnv1a64(parts: &[&[u8]]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for &b in *part {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn deterministic_train_val_split(
    rows: Vec<(String, Value)>,
    val_ratio: f64,
) -> (Vec<Value>, Vec<Value>) {
    let n = rows.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let ratio = clamp_val_ratio(val_ratio);
    if n == 1 || ratio <= 0.0 {
        return (rows.into_iter().map(|(_, v)| v).collect(), Vec::new());
    }

    let mut val_target = (n as f64 * ratio).round() as usize;
    if val_target == 0 {
        val_target = 1;
    }
    val_target = val_target.min(n - 1);

    let mut ranked: Vec<(u64, usize)> = rows
        .iter()
        .enumerate()
        .map(|(idx, (key, _))| {
            let idx_bytes = (idx as u64).to_le_bytes();
            let h = fnv1a64(&[b"panyaforge_brain_split_v1", key.as_bytes(), &idx_bytes]);
            (h, idx)
        })
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let val_indices: HashSet<usize> = ranked
        .into_iter()
        .take(val_target)
        .map(|(_, idx)| idx)
        .collect();

    let mut train = Vec::with_capacity(n - val_indices.len());
    let mut val = Vec::with_capacity(val_indices.len());
    for (idx, (_, value)) in rows.into_iter().enumerate() {
        if val_indices.contains(&idx) {
            val.push(value);
        } else {
            train.push(value);
        }
    }
    (train, val)
}

fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

fn is_thai_dominant(text: &str) -> bool {
    let mut thai = 0usize;
    let mut latin = 0usize;
    for ch in text.chars() {
        if is_thai_char(ch) {
            thai += 1;
        } else if ch.is_ascii_alphabetic() {
            latin += 1;
        }
    }
    thai >= 4 && thai * 3 >= latin
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn clean_passage(text: &str, max_chars: usize) -> String {
    let sanitized = sanitize_and_redact_str(text);
    let trimmed = sanitized.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let truncated = truncate_chars(trimmed, max_chars);
    let cleaned = truncated
        .lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n");
    cleaned.trim().to_string()
}

fn extract_key_excerpt(text: &str, max_chars: usize) -> String {
    let sanitized = sanitize_and_redact_str(text);
    let compact = collapse_whitespace(&sanitized);
    if compact.chars().count() <= max_chars {
        return compact;
    }
    let clipped = truncate_chars(&compact, max_chars);
    // Prefer ending on a natural sentence boundary when it keeps at least half the excerpt.
    let min_keep = clipped.len() / 2;
    for sep in [". ", "! ", "? ", "\n"] {
        if let Some(pos) = clipped.rfind(sep) {
            if pos >= min_keep {
                return clipped[..=pos].trim().to_string();
            }
        }
    }
    format!("{}...", clipped.trim_end())
}

fn chunk_topic_label(chunk: &BrainChunk) -> String {
    let title_owned = sanitize_and_redact_str(&chunk.doc_title);
    let title = title_owned.trim();
    let section_owned = sanitize_and_redact_str(&chunk.section);
    let section = section_owned.trim();
    if !title.is_empty() && !section.is_empty() && !title.eq_ignore_ascii_case(section) {
        format!("{title} ({section})")
    } else if !section.is_empty() {
        section.to_string()
    } else if !title.is_empty() {
        title.to_string()
    } else if !chunk.tags.is_empty() {
        chunk
            .tags
            .iter()
            .take(3)
            .map(|t| sanitize_and_redact_str(t))
            .collect::<Vec<_>>()
            .join(", ")
    } else {
        let redacted_text = sanitize_and_redact_str(&chunk.text);
        truncate_chars(&collapse_whitespace(&redacted_text), 48)
    }
}

fn tokenize_terms(text: &str) -> HashSet<String> {
    let mut terms = HashSet::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' || is_thai_char(ch) {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            push_token_and_shingles(&cur, &mut terms);
            cur.clear();
        }
    }
    if !cur.is_empty() {
        push_token_and_shingles(&cur, &mut terms);
    }
    terms
}

fn push_token_and_shingles(token: &str, out: &mut HashSet<String>) {
    let chars: Vec<char> = token.chars().collect();
    if chars.len() >= 2 {
        out.insert(token.to_string());
    }
    // Add 3-character sliding shingles for unsegmented Thai runs.
    if chars.len() >= 5 && chars.iter().any(|&c| is_thai_char(c)) {
        for win in chars.windows(3) {
            out.insert(win.iter().collect());
        }
    }
}

fn lexical_overlap(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count();
    if inter == 0 {
        return 0.0;
    }
    let union = a.len() + b.len() - inter;
    inter as f64 / union.max(1) as f64
}

fn build_chunk_question(
    chunk: &BrainChunk,
    doc: Option<&BrainDocument>,
    variant_seed: u64,
) -> String {
    let topic = chunk_topic_label(chunk);
    let thai = is_thai_dominant(&chunk.text) || is_thai_dominant(&topic);

    let extra_hint = doc
        .and_then(|d| {
            if !d.symbols.is_empty() {
                Some(d.symbols.iter().take(2).cloned().collect::<Vec<_>>().join(", "))
            } else if !d.wikilinks.is_empty() {
                Some(d.wikilinks.iter().take(2).cloned().collect::<Vec<_>>().join(", "))
            } else {
                None
            }
        })
        .filter(|h| !h.is_empty());

    if thai {
        match (variant_seed % 4, extra_hint) {
            (0, Some(hint)) => format!(
                "จากเอกสารเรื่อง \"{topic}\" มีรายละเอียดสำคัญเกี่ยวกับ {hint} อย่างไรบ้าง?"
            ),
            (0, None) => format!("สรุปรายละเอียดสำคัญเกี่ยวกับ \"{topic}\" จากบริบทที่ให้มา"),
            (1, _) => format!("บริบทระบุข้อมูลหรือข้อกำหนดอะไรไว้เกี่ยวกับ \"{topic}\"?"),
            (2, _) => format!("แนวทางหรือสาระหลักของ \"{topic}\" คืออะไร?"),
            _ => format!("อธิบายประเด็นสำคัญในส่วน \"{topic}\" พร้อมอ้างอิงแหล่งข้อมูล"),
        }
    } else {
        match (variant_seed % 4, extra_hint) {
            (0, Some(hint)) => format!(
                "According to the context on \"{topic}\", what are the key details regarding {hint}?"
            ),
            (0, None) => format!(
                "What are the key details explained about \"{topic}\" in the provided context?"
            ),
            (1, _) => format!(
                "Based on the passages, how is \"{topic}\" specified or handled?"
            ),
            (2, _) => format!(
                "Summarize the main points regarding \"{topic}\" using only the given context."
            ),
            _ => format!(
                "What does the knowledge base state about \"{topic}\"?"
            ),
        }
    }
}

fn build_search_query(chunk: &BrainChunk, doc: Option<&BrainDocument>) -> String {
    let topic = chunk_topic_label(chunk);
    let redacted_text = sanitize_and_redact_str(&chunk.text);
    let snippet = truncate_chars(&collapse_whitespace(&redacted_text), 110);
    let mut parts = Vec::new();
    if !topic.is_empty() {
        parts.push(topic);
    }
    if !chunk.tags.is_empty() {
        parts.push(chunk.tags.iter().take(3).cloned().collect::<Vec<_>>().join(" "));
    } else if let Some(d) = doc {
        if !d.symbols.is_empty() {
            parts.push(d.symbols.iter().take(2).cloned().collect::<Vec<_>>().join(" "));
        }
    }
    let query_head = parts.join(" — ");
    let thai = is_thai_dominant(&chunk.text) || is_thai_dominant(&query_head);
    if query_head.trim().is_empty() {
        snippet
    } else if thai {
        format!("ค้นหาข้อมูลเกี่ยวกับ {query_head}: {snippet}")
    } else {
        format!("{query_head}: {snippet}")
    }
}

fn format_numbered_passage(idx: usize, chunk: &BrainChunk) -> String {
    let title_clean = sanitize_and_redact_str(&chunk.doc_title);
    let title = if title_clean.trim().is_empty() {
        chunk.doc_id.as_str()
    } else {
        title_clean.trim()
    };
    let section_clean = sanitize_and_redact_str(&chunk.section);
    let section_suffix = if section_clean.trim().is_empty() {
        String::new()
    } else {
        format!(" > {}", section_clean.trim())
    };
    let body = clean_passage(&chunk.text, PASSAGE_MAX_CHARS);
    format!("[{idx}] ({title}{section_suffix})\n{body}")
}

fn build_grounded_answer(chunk: &BrainChunk) -> String {
    let topic = chunk_topic_label(chunk);
    let excerpt = extract_key_excerpt(&chunk.text, ANSWER_MAX_CHARS);
    if is_thai_dominant(&chunk.text) || is_thai_dominant(&topic) {
        format!("จากข้อมูลใน \"{topic}\" ระบุว่า: {excerpt} [1]")
    } else {
        format!("According to \"{topic}\", {excerpt} [1]")
    }
}

fn build_abstention_answer(target_topic: &str, distractor_topics: &[String], thai: bool) -> String {
    let covered = distractor_topics
        .iter()
        .enumerate()
        .map(|(i, t)| format!("[{}] {}", i + 1, t))
        .collect::<Vec<_>>()
        .join(", ");
    if thai {
        format!(
            "บริบทที่ให้มาไม่มีข้อมูลเกี่ยวกับ \"{target_topic}\" จึงไม่สามารถตอบคำถามนี้ได้อย่างถูกต้อง โดยบริบทที่มีกล่าวถึงเฉพาะ {covered}"
        )
    } else {
        format!(
            "The provided context does not contain information about \"{target_topic}\", so I cannot answer this question from the given passages. The supplied passages only discuss {covered}."
        )
    }
}

/// Select hard distractor indices (preferring BM25 hits from distinct documents, then lexical overlap, then deterministic distinct fallback).
fn select_hard_distractors(
    anchor_idx: usize,
    query: &str,
    chunks: &[BrainChunk],
    chunk_id_to_idx: &HashMap<&str, usize>,
    chunk_terms: &[HashSet<String>],
    bm25: Option<&Bm25Index>,
    count: usize,
) -> Vec<(usize, &'static str)> {
    if count == 0 || chunks.len() < 2 {
        return Vec::new();
    }
    let anchor = &chunks[anchor_idx];
    let anchor_text = anchor.text.trim();
    let has_other_doc = chunks.iter().any(|c| c.doc_id != anchor.doc_id);

    let mut picked: Vec<(usize, &'static str)> = Vec::with_capacity(count);
    let mut used: HashSet<usize> = HashSet::with_capacity(count + 1);
    used.insert(anchor_idx);

    // 1. Prefer BM25 hard negatives from distinct documents (high lexical overlap, wrong document).
    if let Some(index) = bm25 {
        let hits = index.search(query, (count * 6).max(16));
        for (chunk_id, _score, _matched) in hits {
            if picked.len() >= count {
                break;
            }
            let Some(&cand_idx) = chunk_id_to_idx.get(chunk_id.as_str()) else {
                continue;
            };
            if used.contains(&cand_idx) {
                continue;
            }
            let cand = &chunks[cand_idx];
            if has_other_doc && cand.doc_id == anchor.doc_id {
                continue;
            }
            if cand.text.trim() == anchor_text {
                continue;
            }
            used.insert(cand_idx);
            picked.push((cand_idx, "bm25_hard_negative"));
        }
    }

    // 2. Fallback to lexical token-overlap hard negatives across distinct documents.
    if picked.len() < count {
        let mut lexical_cands: Vec<(f64, usize)> = chunks
            .iter()
            .enumerate()
            .filter(|&(idx, cand)| {
                !used.contains(&idx)
                    && (!has_other_doc || cand.doc_id != anchor.doc_id)
                    && cand.text.trim() != anchor_text
            })
            .map(|(idx, _)| (lexical_overlap(&chunk_terms[anchor_idx], &chunk_terms[idx]), idx))
            .filter(|&(score, _)| score > 0.0)
            .collect();

        lexical_cands.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| chunks[a.1].id.cmp(&chunks[b.1].id))
        });

        for (_, cand_idx) in lexical_cands {
            if picked.len() >= count {
                break;
            }
            if used.insert(cand_idx) {
                picked.push((cand_idx, "lexical_hard_negative"));
            }
        }
    }

    // 3. Deterministic distinct fallback (FNV-1a rotation across remaining candidates).
    if picked.len() < count {
        let mut remaining: Vec<usize> = chunks
            .iter()
            .enumerate()
            .filter(|&(idx, cand)| {
                !used.contains(&idx)
                    && (!has_other_doc || cand.doc_id != anchor.doc_id)
                    && cand.text.trim() != anchor_text
            })
            .map(|(idx, _)| idx)
            .collect();

        if remaining.is_empty() {
            remaining = chunks
                .iter()
                .enumerate()
                .filter(|&(idx, cand)| !used.contains(&idx) && cand.text.trim() != anchor_text)
                .map(|(idx, _)| idx)
                .collect();
        }

        if !remaining.is_empty() {
            let seed = fnv1a64(&[b"hard_neg_fallback", anchor.id.as_bytes()]);
            let start = (seed as usize) % remaining.len();
            for off in 0..remaining.len() {
                if picked.len() >= count {
                    break;
                }
                let cand_idx = remaining[(start + off) % remaining.len()];
                if used.insert(cand_idx) {
                    picked.push((cand_idx, "distinct_fallback"));
                }
            }
        }
    }

    picked
}

/// Select unrelated distractor indices (lowest lexical overlap, distinct documents) for abstention examples.
fn select_unrelated_distractors(
    anchor_idx: usize,
    chunks: &[BrainChunk],
    chunk_terms: &[HashSet<String>],
    count: usize,
) -> Vec<usize> {
    if count == 0 || chunks.len() < 2 {
        return Vec::new();
    }
    let anchor = &chunks[anchor_idx];
    let has_other_doc = chunks.iter().any(|c| c.doc_id != anchor.doc_id);

    let mut cands: Vec<(f64, u64, usize)> = chunks
        .iter()
        .enumerate()
        .filter(|&(idx, cand)| {
            idx != anchor_idx
                && (!has_other_doc || cand.doc_id != anchor.doc_id)
                && cand.text.trim() != anchor.text.trim()
        })
        .map(|(idx, cand)| {
            let overlap = lexical_overlap(&chunk_terms[anchor_idx], &chunk_terms[idx]);
            let tie = fnv1a64(&[b"unrelated_tie", anchor.id.as_bytes(), cand.id.as_bytes()]);
            (overlap, tie, idx)
        })
        .collect();

    cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut picked = Vec::with_capacity(count);
    let mut seen_docs: HashSet<&str> = HashSet::new();
    for (_, _, idx) in &cands {
        if picked.len() >= count {
            break;
        }
        if seen_docs.insert(chunks[*idx].doc_id.as_str()) {
            picked.push(*idx);
        }
    }
    if picked.len() < count {
        for (_, _, idx) in cands {
            if picked.len() >= count {
                break;
            }
            if !picked.contains(&idx) {
                picked.push(idx);
            }
        }
    }
    picked
}

fn compute_abstention_budget(
    available: usize,
    max_examples: usize,
    include_abstentions: bool,
) -> (usize, usize) {
    if max_examples == 0 || available == 0 {
        return (0, 0);
    }
    if !include_abstentions || available < 2 || max_examples < 4 {
        return (available.min(max_examples), 0);
    }
    let natural_abs = ((available as f64) * ABSTENTION_RATIO).round().max(1.0) as usize;
    let desired_total = available.saturating_add(natural_abs).min(max_examples);
    let abs_n = ((desired_total as f64) * ABSTENTION_RATIO)
        .round()
        .max(1.0) as usize;
    let abs_n = abs_n
        .min(available)
        .min(desired_total.saturating_sub(1));
    (desired_total.saturating_sub(abs_n), abs_n)
}

// ============================================================================
// 1. RAG SFT Synthesizer (`sft_chatml`)
// ============================================================================

fn synthesize_rag_sft(
    chunks: &[BrainChunk],
    docs: &[BrainDocument],
    cfg: &BrainDatasetExportConfig,
) -> (Vec<(String, Value)>, FormatSummaryNotes) {
    let mut notes = FormatSummaryNotes::default();
    let max_examples = effective_max_examples(cfg.max_examples);
    if chunks.is_empty() || max_examples == 0 {
        return (Vec::new(), notes);
    }
    let (grounded_limit, abstention_target) =
        compute_abstention_budget(chunks.len(), max_examples, cfg.include_abstention_negatives);

    let doc_map: HashMap<&str, &BrainDocument> = docs.iter().map(|d| (d.id.as_str(), d)).collect();
    let chunk_id_to_idx: HashMap<&str, usize> = chunks
        .iter()
        .enumerate()
        .map(|(i, c)| (c.id.as_str(), i))
        .collect();
    let chunk_terms: Vec<HashSet<String>> = chunks.iter().map(|c| tokenize_terms(&c.text)).collect();
    let bm25 = Bm25Index::build(chunks);

    let mut rows = Vec::with_capacity(grounded_limit + abstention_target);
    let mut grounded_count = 0usize;

    for (idx, chunk) in chunks.iter().take(grounded_limit).enumerate() {
        if clean_passage(&chunk.text, PASSAGE_MAX_CHARS).is_empty() {
            continue;
        }
        let doc = doc_map.get(chunk.doc_id.as_str()).copied();
        let seed = fnv1a64(&[b"rag_sft_q", chunk.id.as_bytes()]);
        let question = build_chunk_question(chunk, doc, seed);
        let search_query = build_search_query(chunk, doc);
        let distractors = select_hard_distractors(
            idx,
            &search_query,
            chunks,
            &chunk_id_to_idx,
            &chunk_terms,
            Some(&bm25),
            1,
        );

        let mut passages = Vec::with_capacity(1 + distractors.len());
        passages.push(format_numbered_passage(1, chunk));
        for (d_pos, (d_idx, _)) in distractors.iter().enumerate() {
            passages.push(format_numbered_passage(d_pos + 2, &chunks[*d_idx]));
        }

        let thai = is_thai_dominant(&chunk.text) || is_thai_dominant(&question);
        let system_prompt = if thai {
            RAG_SYSTEM_PROMPT_TH
        } else {
            RAG_SYSTEM_PROMPT_EN
        };
        let user_prompt = if thai {
            format!("บริบทอ้างอิง:\n{}\n\nคำถาม: {}", passages.join("\n\n"), question)
        } else {
            format!("Context:\n{}\n\nQuestion: {}", passages.join("\n\n"), question)
        };
        let assistant_answer = build_grounded_answer(chunk);

        rows.push((
            format!("rag_sft:{}:{}", chunk.doc_id, chunk.id),
            json!({
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_prompt },
                    { "role": "assistant", "content": assistant_answer }
                ],
                "source": "brain_rag_sft",
                "namespace": chunk.namespace,
                "doc_id": chunk.doc_id,
                "chunk_id": chunk.id,
                "abstention": false
            }),
        ));
        grounded_count += 1;
    }

    // Mix ~15% abstention negatives with unrelated distractors to teach anti-hallucination.
    let mut abstention_count = 0usize;
    if abstention_target > 0 {
        let mut abstention_order: Vec<(u64, usize)> = chunks
            .iter()
            .enumerate()
            .map(|(i, c)| (fnv1a64(&[b"rag_sft_abstention", c.id.as_bytes()]), i))
            .collect();
        abstention_order.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        for (_, target_idx) in abstention_order {
            if abstention_count >= abstention_target {
                break;
            }
            let target = &chunks[target_idx];
            let unrelated = select_unrelated_distractors(target_idx, chunks, &chunk_terms, 2);
            if unrelated.is_empty() {
                continue;
            }

            let doc = doc_map.get(target.doc_id.as_str()).copied();
            let seed = fnv1a64(&[b"rag_sft_abs_q", target.id.as_bytes()]);
            let question = build_chunk_question(target, doc, seed);
            let target_topic = chunk_topic_label(target);
            let thai = is_thai_dominant(&target.text) || is_thai_dominant(&question);

            let passages: Vec<String> = unrelated
                .iter()
                .enumerate()
                .map(|(pos, &u_idx)| format_numbered_passage(pos + 1, &chunks[u_idx]))
                .collect();
            let distractor_topics: Vec<String> = unrelated
                .iter()
                .map(|&u_idx| chunk_topic_label(&chunks[u_idx]))
                .collect();

            let system_prompt = if thai {
                RAG_SYSTEM_PROMPT_TH
            } else {
                RAG_SYSTEM_PROMPT_EN
            };
            let user_prompt = if thai {
                format!("บริบทอ้างอิง:\n{}\n\nคำถาม: {}", passages.join("\n\n"), question)
            } else {
                format!("Context:\n{}\n\nQuestion: {}", passages.join("\n\n"), question)
            };
            let assistant_answer =
                build_abstention_answer(&target_topic, &distractor_topics, thai);

            rows.push((
                format!("rag_sft_abs:{}:{}", target.doc_id, target.id),
                json!({
                    "messages": [
                        { "role": "system", "content": system_prompt },
                        { "role": "user", "content": user_prompt },
                        { "role": "assistant", "content": assistant_answer }
                    ],
                    "source": "brain_rag_sft",
                    "namespace": target.namespace,
                    "doc_id": target.doc_id,
                    "chunk_id": target.id,
                    "abstention": true
                }),
            ));
            abstention_count += 1;
        }
    }

    sanitize_and_redact_rows(&mut rows);

    notes.notes_en.push(format!(
        "Built {} citation-grounded RAG SFT examples and {} anti-hallucination abstention negatives.",
        grounded_count, abstention_count
    ));
    notes.notes_th.push(format!(
        "สร้างตัวอย่าง RAG SFT แบบอ้างอิง [1] จำนวน {} รายการ และตัวอย่างปฏิเสธเมื่อไม่พบข้อมูล (abstention) {} รายการ",
        grounded_count, abstention_count
    ));

    (rows, notes)
}

// ============================================================================
// 2. GraphRAG Multi-Hop CoT SFT Synthesizer (`reasoning_cot`)
// ============================================================================

fn entity_matches_namespace(entity: &GraphEntity, ns: Option<&str>) -> bool {
    match ns {
        Some(target) => entity
            .namespaces
            .iter()
            .any(|item| item.trim().eq_ignore_ascii_case(target)),
        None => true,
    }
}

fn community_matches_scope(
    comm: &GraphCommunity,
    entities: &HashMap<&str, &GraphEntity>,
    ns_filter: Option<&str>,
) -> bool {
    match ns_filter {
        None => true,
        Some(_) => {
            !comm.entity_ids.is_empty()
                && comm
                    .entity_ids
                    .iter()
                    .all(|id| entities.contains_key(id.as_str()))
        }
    }
}

fn community_member_names(
    comm: &GraphCommunity,
    entities: &HashMap<&str, &GraphEntity>,
    scoped: bool,
) -> Vec<String> {
    if !comm.top_entities.is_empty() {
        if !scoped {
            return comm.top_entities.clone();
        }
        let filtered: Vec<String> = comm
            .top_entities
            .iter()
            .filter(|name| {
                let lower = name.trim().to_lowercase();
                !lower.is_empty()
                    && entities.values().any(|e| {
                        e.name.trim().to_lowercase() == lower
                            || e.aliases
                                .iter()
                                .any(|a| a.trim().to_lowercase() == lower)
                    })
            })
            .cloned()
            .collect();
        if !filtered.is_empty() {
            return filtered;
        }
    }
    comm.entity_ids
        .iter()
        .filter_map(|id| entities.get(id.as_str()).map(|e| e.name.clone()))
        .take(8)
        .collect()
}

fn synthesize_graph_sft(
    graph: &KnowledgeGraphSnapshot,
    chunks: &[BrainChunk],
    cfg: &BrainDatasetExportConfig,
) -> (Vec<(String, Value)>, FormatSummaryNotes) {
    let mut notes = FormatSummaryNotes::default();
    let max_examples = effective_max_examples(cfg.max_examples);
    if max_examples == 0 {
        return (Vec::new(), notes);
    }
    let ns_filter = normalized_namespace(cfg.namespace.as_deref());

    let entities: HashMap<&str, &GraphEntity> = graph
        .entities
        .iter()
        .filter(|e| entity_matches_namespace(e, ns_filter.as_deref()))
        .map(|e| (e.id.as_str(), e))
        .collect();

    if entities.is_empty() && (ns_filter.is_some() || graph.communities.is_empty()) {
        return (Vec::new(), notes);
    }

    let chunk_map: HashMap<&str, &BrainChunk> = chunks
        .iter()
        .filter(|c| matches_namespace(&c.namespace, ns_filter.as_deref()))
        .map(|c| (c.id.as_str(), c))
        .collect();
    let community_map: HashMap<usize, &GraphCommunity> = graph
        .communities
        .iter()
        .filter(|c| community_matches_scope(c, &entities, ns_filter.as_deref()))
        .map(|c| (c.id, c))
        .collect();

    let mut outgoing: BTreeMap<&str, Vec<&GraphEdge>> = BTreeMap::new();
    let mut incoming: BTreeMap<&str, Vec<&GraphEdge>> = BTreeMap::new();
    for edge in &graph.edges {
        if entities.contains_key(edge.source_id.as_str())
            && entities.contains_key(edge.target_id.as_str())
        {
            outgoing
                .entry(edge.source_id.as_str())
                .or_default()
                .push(edge);
            incoming
                .entry(edge.target_id.as_str())
                .or_default()
                .push(edge);
        }
    }
    for edges in outgoing.values_mut() {
        edges.sort_by(|a, b| b.weight.total_cmp(&a.weight).then_with(|| a.id.cmp(&b.id)));
    }
    for edges in incoming.values_mut() {
        edges.sort_by(|a, b| b.weight.total_cmp(&a.weight).then_with(|| a.id.cmp(&b.id)));
    }

    let mut claims_by_subject: BTreeMap<&str, Vec<&GraphClaim>> = BTreeMap::new();
    for claim in &graph.claims {
        if entities.contains_key(claim.subject_id.as_str()) {
            claims_by_subject
                .entry(claim.subject_id.as_str())
                .or_default()
                .push(claim);
        }
    }
    for list in claims_by_subject.values_mut() {
        list.sort_by(|a, b| {
            b.confidence
                .total_cmp(&a.confidence)
                .then_with(|| a.id.cmp(&b.id))
        });
    }

    let mut rows: Vec<(String, Value)> = Vec::new();
    let mut seen_keys: HashSet<String> = HashSet::new();
    let mut multihop_count = 0usize;
    let mut community_count = 0usize;
    let mut entity_claim_count = 0usize;

    // 2A. Multi-hop directed paths: A --(r1)--> B --(r2)--> C
    let mut sorted_entity_ids: Vec<&str> = entities.keys().copied().collect();
    sorted_entity_ids.sort_by(|a, b| {
        let ea = entities[a];
        let eb = entities[b];
        eb.pagerank
            .total_cmp(&ea.pagerank)
            .then_with(|| eb.degree.cmp(&ea.degree))
            .then_with(|| ea.id.cmp(&eb.id))
    });

    'outer: for &src_id in &sorted_entity_ids {
        let Some(first_edges) = outgoing.get(src_id) else {
            continue;
        };
        let src = entities[src_id];
        for e1 in first_edges.iter().take(4) {
            if e1.target_id == src.id {
                continue;
            }
            let Some(&mid) = entities.get(e1.target_id.as_str()) else {
                continue;
            };
            let Some(second_edges) = outgoing.get(mid.id.as_str()) else {
                continue;
            };
            for e2 in second_edges.iter().take(4) {
                if rows.len() >= max_examples {
                    break 'outer;
                }
                if e2.target_id == src.id || e2.target_id == mid.id {
                    continue;
                }
                let Some(&dst) = entities.get(e2.target_id.as_str()) else {
                    continue;
                };
                let dedup = format!("2hop:{}:{}:{}", src.id, mid.id, dst.id);
                if !seen_keys.insert(dedup.clone()) {
                    continue;
                }

                let row = build_two_hop_row(
                    src,
                    e1,
                    mid,
                    e2,
                    dst,
                    &claims_by_subject,
                    &community_map,
                    &chunk_map,
                );
                rows.push((dedup, row));
                multihop_count += 1;
            }
        }
    }

    // 2B. Community summary synthesis reasoning traces
    let mut sorted_communities: Vec<&GraphCommunity> = graph
        .communities
        .iter()
        .filter(|c| community_matches_scope(c, &entities, ns_filter.as_deref()))
        .collect();
    sorted_communities.sort_by(|a, b| {
        b.rank_score
            .total_cmp(&a.rank_score)
            .then_with(|| a.id.cmp(&b.id))
    });

    for comm in sorted_communities {
        if rows.len() >= max_examples {
            break;
        }
        let dedup = format!("community:{}", comm.id);
        if !seen_keys.insert(dedup.clone()) {
            continue;
        }
        let row = build_community_row(comm, &entities, &claims_by_subject, ns_filter.is_some());
        rows.push((dedup, row));
        community_count += 1;
    }

    // 2C. Entity + 1-hop relations + verified claims reasoning traces
    for &ent_id in &sorted_entity_ids {
        if rows.len() >= max_examples {
            break;
        }
        let ent = entities[ent_id];
        let out_e = outgoing.get(ent_id).map(Vec::as_slice).unwrap_or(&[]);
        let in_e = incoming.get(ent_id).map(Vec::as_slice).unwrap_or(&[]);
        let ent_claims = claims_by_subject
            .get(ent_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if out_e.is_empty() && in_e.is_empty() && ent_claims.is_empty() && ent.description.trim().is_empty() {
            continue;
        }

        let dedup = format!("entity:{}", ent.id);
        if !seen_keys.insert(dedup.clone()) {
            continue;
        }
        let row = build_entity_claims_row(
            ent,
            out_e,
            in_e,
            ent_claims,
            &entities,
            &community_map,
            &chunk_map,
        );
        rows.push((dedup, row));
        entity_claim_count += 1;
    }

    sanitize_and_redact_rows(&mut rows);

    notes.notes_en.push(format!(
        "Synthesized {} GraphRAG CoT traces ({} multi-hop paths, {} community syntheses, {} entity-claim analyses) with <think>...</think> reasoning.",
        rows.len(),
        multihop_count,
        community_count,
        entity_claim_count
    ));
    notes.notes_th.push(format!(
        "สังเคราะห์ตัวอย่างเหตุผล GraphRAG แบบ <think>...</think> จำนวน {} รายการ (เส้นทางหลายช่วง {} / สรุปคลัสเตอร์ {} / วิเคราะห์เอนทิตีและข้อเท็จจริง {})",
        rows.len(),
        multihop_count,
        community_count,
        entity_claim_count
    ));

    (rows, notes)
}

#[allow(clippy::too_many_arguments)]
fn build_two_hop_row(
    src: &GraphEntity,
    e1: &GraphEdge,
    mid: &GraphEntity,
    e2: &GraphEdge,
    dst: &GraphEntity,
    claims_by_subject: &BTreeMap<&str, Vec<&GraphClaim>>,
    community_map: &HashMap<usize, &GraphCommunity>,
    chunk_map: &HashMap<&str, &BrainChunk>,
) -> Value {
    let mut facts = String::new();
    let _ = writeln!(
        facts,
        "Entities:\n- {} [{}]: {}",
        src.name,
        src.entity_type.as_str(),
        fallback_desc(&src.description, &src.name)
    );
    let _ = writeln!(
        facts,
        "- {} [{}]: {}",
        mid.name,
        mid.entity_type.as_str(),
        fallback_desc(&mid.description, &mid.name)
    );
    let _ = writeln!(
        facts,
        "- {} [{}]: {}",
        dst.name,
        dst.entity_type.as_str(),
        fallback_desc(&dst.description, &dst.name)
    );

    let ev1 = edge_evidence_snippet(e1, chunk_map);
    let ev2 = edge_evidence_snippet(e2, chunk_map);
    let _ = writeln!(
        facts,
        "\nDirected Relations:\n1. {} --[{}]--> {} (weight={:.2}){}",
        src.name,
        e1.relation,
        mid.name,
        e1.weight,
        if ev1.is_empty() {
            String::new()
        } else {
            format!(" | evidence: {ev1}")
        }
    );
    let _ = writeln!(
        facts,
        "2. {} --[{}]--> {} (weight={:.2}){}",
        mid.name,
        e2.relation,
        dst.name,
        e2.weight,
        if ev2.is_empty() {
            String::new()
        } else {
            format!(" | evidence: {ev2}")
        }
    );

    let mut related_claims = Vec::new();
    for ent in [src, mid, dst] {
        if let Some(list) = claims_by_subject.get(ent.id.as_str()) {
            for c in list.iter().take(2) {
                related_claims.push(format!(
                    "{} {} {} (confidence={:.2})",
                    ent.name, c.predicate, c.object_text, c.confidence
                ));
            }
        }
    }
    if !related_claims.is_empty() {
        let _ = writeln!(facts, "\nVerified Claims:");
        for c in &related_claims {
            let _ = writeln!(facts, "- {c}");
        }
    }

    let comm_note = src
        .community_id
        .or(mid.community_id)
        .or(dst.community_id)
        .and_then(|cid| community_map.get(&cid).copied())
        .map(|comm| {
            format!(
                "Community #{} ({}): {}",
                comm.id,
                comm.title,
                redact_and_truncate(&comm.summary_en, 240)
            )
        });
    if let Some(ref cn) = comm_note {
        let _ = writeln!(facts, "\nCommunity Context:\n- {cn}");
    }

    let user_prompt = format!(
        "Knowledge Graph Subgraph:\n{}\nQuestion: Trace how \"{}\" connects to \"{}\" across the knowledge graph, citing intermediate entities, relations, and claims.",
        facts.trim(),
        src.name,
        dst.name
    );

    let mut think = String::new();
    let _ = writeln!(
        think,
        "1. Start at entity '{}' ({}).",
        src.name,
        src.entity_type.as_str()
    );
    let _ = writeln!(
        think,
        "2. Hop 1: '{}' --[{}]--> '{}' ({}).{}",
        src.name,
        e1.relation,
        mid.name,
        mid.entity_type.as_str(),
        if ev1.is_empty() {
            String::new()
        } else {
            format!(" Supporting evidence: {ev1}.")
        }
    );
    let _ = writeln!(
        think,
        "3. Hop 2: '{}' --[{}]--> '{}' ({}).{}",
        mid.name,
        e2.relation,
        dst.name,
        dst.entity_type.as_str(),
        if ev2.is_empty() {
            String::new()
        } else {
            format!(" Supporting evidence: {ev2}.")
        }
    );
    if !related_claims.is_empty() {
        let _ = writeln!(
            think,
            "4. Cross-check claims: {}.",
            related_claims.join("; ")
        );
    }
    if let Some(ref cn) = comm_note {
        let _ = writeln!(think, "5. Place in broader graph context: {cn}.");
    }

    let final_answer = format!(
        "\"{}\" connects to \"{}\" in 2 hops via \"{}\": {} --[{}]--> {} --[{}]--> {}.{}",
        src.name,
        dst.name,
        mid.name,
        src.name,
        e1.relation,
        mid.name,
        e2.relation,
        dst.name,
        if related_claims.is_empty() {
            String::new()
        } else {
            format!(" Supporting claim: {}.", related_claims[0])
        }
    );

    let assistant_content = format!("<think>\n{}\n</think>\n\n{}", think.trim(), final_answer);

    json!({
        "messages": [
            { "role": "system", "content": GRAPH_SYSTEM_PROMPT },
            { "role": "user", "content": user_prompt },
            { "role": "assistant", "content": assistant_content }
        ],
        "source": "brain_graph_sft",
        "reasoning_type": "multi_hop",
        "hops": 2,
        "entities": [src.id, mid.id, dst.id]
    })
}

fn build_community_row(
    comm: &GraphCommunity,
    entities: &HashMap<&str, &GraphEntity>,
    claims_by_subject: &BTreeMap<&str, Vec<&GraphClaim>>,
    scoped: bool,
) -> Value {
    let member_names = community_member_names(comm, entities, scoped);

    let mut comm_claims = Vec::new();
    for eid in &comm.entity_ids {
        if let Some(list) = claims_by_subject.get(eid.as_str()) {
            let subj = entities
                .get(eid.as_str())
                .map(|e| e.name.as_str())
                .unwrap_or(eid.as_str());
            for c in list.iter().take(1) {
                comm_claims.push(format!("{} {} {}", subj, c.predicate, c.object_text));
            }
        }
        if comm_claims.len() >= 4 {
            break;
        }
    }

    let mut prompt_body = String::new();
    let _ = writeln!(
        prompt_body,
        "Community #{} (level={}, density={:.2}): {}",
        comm.id, comm.level, comm.density, comm.title
    );
    if !member_names.is_empty() {
        let _ = writeln!(prompt_body, "Top Entities: {}", member_names.join(", "));
    }
    if !comm.top_relations.is_empty() {
        let _ = writeln!(
            prompt_body,
            "Dominant Relations: {}",
            comm.top_relations.join(", ")
        );
    }
    if !comm.key_findings.is_empty() {
        let _ = writeln!(prompt_body, "Key Findings:");
        for finding in comm.key_findings.iter().take(5) {
            let _ = writeln!(prompt_body, "- {}", redact_and_truncate(finding, 220));
        }
    }
    if !comm_claims.is_empty() {
        let _ = writeln!(prompt_body, "Member Claims:");
        for cl in &comm_claims {
            let _ = writeln!(prompt_body, "- {cl}");
        }
    }

    let user_prompt = format!(
        "Knowledge Graph Community Report:\n{}\nQuestion: Synthesize the overarching theme, central entities, and key takeaways of community \"{}\".",
        prompt_body.trim(),
        comm.title
    );

    let mut think = String::new();
    let _ = writeln!(
        think,
        "1. Inspect community #{} ('{}') spanning {} entities (density {:.2}).",
        comm.id,
        comm.title,
        comm.entity_ids.len(),
        comm.density
    );
    if !member_names.is_empty() {
        let _ = writeln!(
            think,
            "2. Core entities anchoring this cluster: {}.",
            member_names.join(", ")
        );
    }
    if !comm.top_relations.is_empty() {
        let _ = writeln!(
            think,
            "3. Primary relationship patterns: {}.",
            comm.top_relations.join(", ")
        );
    }
    if !comm_claims.is_empty() {
        let _ = writeln!(
            think,
            "4. Ground with verified member claims: {}.",
            comm_claims.join("; ")
        );
    }
    let _ = writeln!(
        think,
        "5. Combine cluster structure and findings into a coherent global synthesis."
    );

    let summary_core = if !comm.summary_en.trim().is_empty() {
        comm.summary_en.trim().to_string()
    } else if !comm.summary_th.trim().is_empty() {
        comm.summary_th.trim().to_string()
    } else if !comm.key_findings.is_empty() {
        comm.key_findings.join(" ")
    } else {
        format!(
            "Community \"{}\" centers on {}.",
            comm.title,
            member_names.join(", ")
        )
    };

    let mut final_answer = summary_core;
    if !comm.summary_th.trim().is_empty() && !comm.summary_en.trim().is_empty() {
        let _ = write!(final_answer, "\n\nสรุป (TH): {}", comm.summary_th.trim());
    }

    let assistant_content = format!("<think>\n{}\n</think>\n\n{}", think.trim(), final_answer);

    json!({
        "messages": [
            { "role": "system", "content": GRAPH_SYSTEM_PROMPT },
            { "role": "user", "content": user_prompt },
            { "role": "assistant", "content": assistant_content }
        ],
        "source": "brain_graph_sft",
        "reasoning_type": "community_synthesis",
        "hops": 1,
        "community_id": comm.id
    })
}

fn build_entity_claims_row(
    ent: &GraphEntity,
    out_edges: &[&GraphEdge],
    in_edges: &[&GraphEdge],
    claims: &[&GraphClaim],
    entities: &HashMap<&str, &GraphEntity>,
    community_map: &HashMap<usize, &GraphCommunity>,
    chunk_map: &HashMap<&str, &BrainChunk>,
) -> Value {
    let mut context = String::new();
    let _ = writeln!(
        context,
        "Target Entity: {} [{}] (mentions={}, degree={})",
        ent.name,
        ent.entity_type.as_str(),
        ent.mention_count,
        ent.degree
    );
    if !ent.aliases.is_empty() {
        let _ = writeln!(context, "Aliases: {}", ent.aliases.join(", "));
    }
    if !ent.description.trim().is_empty() {
        let _ = writeln!(
            context,
            "Description: {}",
            redact_and_truncate(&ent.description, 260)
        );
    }

    let mut rel_lines = Vec::new();
    for edge in out_edges.iter().take(4) {
        if let Some(target) = entities.get(edge.target_id.as_str()) {
            let ev = edge_evidence_snippet(edge, chunk_map);
            let line = if ev.is_empty() {
                format!("{} --[{}]--> {}", ent.name, edge.relation, target.name)
            } else {
                format!(
                    "{} --[{}]--> {} (evidence: {})",
                    ent.name, edge.relation, target.name, ev
                )
            };
            rel_lines.push(line);
        }
    }
    for edge in in_edges.iter().take(3) {
        if let Some(source) = entities.get(edge.source_id.as_str()) {
            rel_lines.push(format!(
                "{} --[{}]--> {}",
                source.name, edge.relation, ent.name
            ));
        }
    }
    if !rel_lines.is_empty() {
        let _ = writeln!(context, "\nNeighborhood Relations:");
        for r in &rel_lines {
            let _ = writeln!(context, "- {r}");
        }
    }

    let claim_lines: Vec<String> = claims
        .iter()
        .take(4)
        .map(|c| {
            format!(
                "{} {} {} (confidence={:.2})",
                ent.name, c.predicate, c.object_text, c.confidence
            )
        })
        .collect();
    if !claim_lines.is_empty() {
        let _ = writeln!(context, "\nClaims:");
        for c in &claim_lines {
            let _ = writeln!(context, "- {c}");
        }
    }

    let comm_summary = ent
        .community_id
        .and_then(|cid| community_map.get(&cid).copied())
        .map(|c| {
            format!(
                "Community #{} ({}): {}",
                c.id,
                c.title,
                redact_and_truncate(&c.summary_en, 200)
            )
        });
    if let Some(ref cs) = comm_summary {
        let _ = writeln!(context, "\nCommunity: {cs}");
    }

    let user_prompt = format!(
        "Knowledge Graph Context:\n{}\nQuestion: Analyze the role, relationships, and verified facts about \"{}\" in the knowledge graph.",
        context.trim(),
        ent.name
    );

    let mut think = String::new();
    let _ = writeln!(
        think,
        "1. Identify '{}' as a '{}' entity.",
        ent.name,
        ent.entity_type.as_str()
    );
    if !rel_lines.is_empty() {
        let _ = writeln!(
            think,
            "2. Examine {} incident relation(s): {}.",
            rel_lines.len(),
            rel_lines.iter().take(3).cloned().collect::<Vec<_>>().join("; ")
        );
    }
    if !claim_lines.is_empty() {
        let _ = writeln!(
            think,
            "3. Verify attached claim(s): {}.",
            claim_lines.join("; ")
        );
    }
    if let Some(ref cs) = comm_summary {
        let _ = writeln!(think, "4. Contextualize within {cs}.");
    }

    let mut answer_parts = Vec::new();
    if !ent.description.trim().is_empty() {
        answer_parts.push(redact_and_truncate(&ent.description, 240));
    } else {
        answer_parts.push(format!(
            "\"{}\" is a {} entity in the knowledge graph.",
            ent.name,
            ent.entity_type.as_str()
        ));
    }
    if !rel_lines.is_empty() {
        answer_parts.push(format!(
            "Key relations: {}.",
            rel_lines.iter().take(3).cloned().collect::<Vec<_>>().join("; ")
        ));
    }
    if !claim_lines.is_empty() {
        answer_parts.push(format!("Verified facts: {}.", claim_lines.join("; ")));
    }

    let assistant_content = format!(
        "<think>\n{}\n</think>\n\n{}",
        think.trim(),
        answer_parts.join(" ")
    );

    json!({
        "messages": [
            { "role": "system", "content": GRAPH_SYSTEM_PROMPT },
            { "role": "user", "content": user_prompt },
            { "role": "assistant", "content": assistant_content }
        ],
        "source": "brain_graph_sft",
        "reasoning_type": "entity_claims",
        "hops": if rel_lines.is_empty() { 0 } else { 1 },
        "entities": [ent.id]
    })
}

fn fallback_desc(desc: &str, name: &str) -> String {
    let redacted = sanitize_and_redact_str(desc);
    let trimmed = redacted.trim();
    if trimmed.is_empty() {
        format!("entity \"{}\"", sanitize_and_redact_str(name))
    } else {
        truncate_chars(trimmed, 180)
    }
}

fn edge_evidence_snippet(edge: &GraphEdge, chunk_map: &HashMap<&str, &BrainChunk>) -> String {
    if let Some(ev) = edge.evidence.iter().find(|s| !s.trim().is_empty()) {
        let redacted = sanitize_and_redact_str(ev);
        return truncate_chars(&collapse_whitespace(&redacted), 160);
    }
    for cid in &edge.source_chunk_ids {
        if let Some(chunk) = chunk_map.get(cid.as_str()) {
            let redacted = sanitize_and_redact_str(&chunk.text);
            return truncate_chars(&collapse_whitespace(&redacted), 160);
        }
    }
    String::new()
}

// ============================================================================
// 3. Contrastive Embedding Triplets Synthesizer (`embedding`)
// ============================================================================

fn synthesize_embedding_triplets(
    chunks: &[BrainChunk],
    docs: &[BrainDocument],
    cfg: &BrainDatasetExportConfig,
) -> (Vec<(String, Value)>, FormatSummaryNotes) {
    let mut notes = FormatSummaryNotes::default();
    let max_examples = effective_max_examples(cfg.max_examples);
    if max_examples == 0 || chunks.len() < 2 {
        if max_examples > 0 && chunks.len() == 1 {
            notes.notes_en.push(
                "At least 2 distinct chunks are required to mine contrastive (query, positive, negative) triplets."
                    .to_string(),
            );
            notes.notes_th.push(
                "ต้องมีอย่างน้อย 2 ชิ้นส่วนเนื้อหา (chunks) ที่แตกต่างกันเพื่อสร้างชุดสามส่วน (query, positive, negative)"
                    .to_string(),
            );
        }
        return (Vec::new(), notes);
    }
    let doc_map: HashMap<&str, &BrainDocument> = docs.iter().map(|d| (d.id.as_str(), d)).collect();
    let chunk_id_to_idx: HashMap<&str, usize> = chunks
        .iter()
        .enumerate()
        .map(|(i, c)| (c.id.as_str(), i))
        .collect();
    let chunk_terms: Vec<HashSet<String>> = chunks.iter().map(|c| tokenize_terms(&c.text)).collect();
    let bm25 = Bm25Index::build(chunks);

    let mut rows = Vec::with_capacity(chunks.len().min(max_examples));
    let mut bm25_mined = 0usize;
    let mut lexical_mined = 0usize;
    let mut fallback_mined = 0usize;

    for (idx, chunk) in chunks.iter().enumerate() {
        if rows.len() >= max_examples {
            break;
        }
        let doc = doc_map.get(chunk.doc_id.as_str()).copied();
        let query = build_search_query(chunk, doc);
        let positive = clean_passage(&chunk.text, TRIPLET_TEXT_MAX_CHARS);
        if query.trim().is_empty() || positive.trim().is_empty() {
            continue;
        }

        let distractors = select_hard_distractors(
            idx,
            &query,
            chunks,
            &chunk_id_to_idx,
            &chunk_terms,
            Some(&bm25),
            1,
        );
        let Some(&(neg_idx, strategy)) = distractors.first() else {
            continue;
        };
        let neg = &chunks[neg_idx];
        let negative = clean_passage(&neg.text, TRIPLET_TEXT_MAX_CHARS);
        if negative.trim().is_empty() || negative == positive {
            continue;
        }

        match strategy {
            "bm25_hard_negative" => bm25_mined += 1,
            "lexical_hard_negative" => lexical_mined += 1,
            _ => fallback_mined += 1,
        }

        rows.push((
            format!("emb:{}:{}", chunk.doc_id, chunk.id),
            json!({
                "query": query.trim(),
                "positive": positive,
                "negative": negative,
                "doc_id": chunk.doc_id,
                "chunk_id": chunk.id,
                "negative_doc_id": neg.doc_id,
                "negative_chunk_id": neg.id,
                "mining_strategy": strategy,
                "source": "brain_embedding_triplets"
            }),
        ));
    }

    sanitize_and_redact_rows(&mut rows);

    notes.notes_en.push(format!(
        "Mined {} contrastive triplets ({} BM25 hard negatives, {} lexical hard negatives, {} distinct fallbacks).",
        rows.len(),
        bm25_mined,
        lexical_mined,
        fallback_mined
    ));
    notes.notes_th.push(format!(
        "สร้างชุดสามส่วนสำหรับเทรน Embedding {} รายการ (hard negative จาก BM25 {} / ซ้อนทับคำ {} / แยกเอกสาร {})",
        rows.len(),
        bm25_mined,
        lexical_mined,
        fallback_mined
    ));

    (rows, notes)
}

// ============================================================================
// 4. RAG DPO Preference Pair Synthesizer (`dpo`)
// ============================================================================

fn synthesize_rag_dpo(
    chunks: &[BrainChunk],
    docs: &[BrainDocument],
    cfg: &BrainDatasetExportConfig,
) -> (Vec<(String, Value)>, FormatSummaryNotes) {
    let mut notes = FormatSummaryNotes::default();
    let max_examples = effective_max_examples(cfg.max_examples);
    if chunks.is_empty() || max_examples == 0 {
        return (Vec::new(), notes);
    }
    let (grounded_limit, abstention_target) =
        compute_abstention_budget(chunks.len(), max_examples, cfg.include_abstention_negatives);

    let doc_map: HashMap<&str, &BrainDocument> = docs.iter().map(|d| (d.id.as_str(), d)).collect();
    let chunk_id_to_idx: HashMap<&str, usize> = chunks
        .iter()
        .enumerate()
        .map(|(i, c)| (c.id.as_str(), i))
        .collect();
    let chunk_terms: Vec<HashSet<String>> = chunks.iter().map(|c| tokenize_terms(&c.text)).collect();
    let bm25 = Bm25Index::build(chunks);

    let mut rows = Vec::with_capacity(grounded_limit + abstention_target);
    let mut grounded_pairs = 0usize;

    for (idx, chunk) in chunks.iter().take(grounded_limit).enumerate() {
        if clean_passage(&chunk.text, PASSAGE_MAX_CHARS).is_empty() {
            continue;
        }
        let doc = doc_map.get(chunk.doc_id.as_str()).copied();
        let seed = fnv1a64(&[b"rag_dpo_q", chunk.id.as_bytes()]);
        let question = build_chunk_question(chunk, doc, seed);
        let search_query = build_search_query(chunk, doc);
        let distractors = select_hard_distractors(
            idx,
            &search_query,
            chunks,
            &chunk_id_to_idx,
            &chunk_terms,
            Some(&bm25),
            1,
        );

        let mut passages = Vec::with_capacity(1 + distractors.len());
        passages.push(format_numbered_passage(1, chunk));
        for (d_pos, (d_idx, _)) in distractors.iter().enumerate() {
            passages.push(format_numbered_passage(d_pos + 2, &chunks[*d_idx]));
        }

        let thai = is_thai_dominant(&chunk.text) || is_thai_dominant(&question);
        let prompt = if thai {
            format!(
                "{}\n\nบริบทอ้างอิง:\n{}\n\nคำถาม: {}",
                RAG_SYSTEM_PROMPT_TH,
                passages.join("\n\n"),
                question
            )
        } else {
            format!(
                "{}\n\nContext:\n{}\n\nQuestion: {}",
                RAG_SYSTEM_PROMPT_EN,
                passages.join("\n\n"),
                question
            )
        };

        let chosen = build_grounded_answer(chunk);
        let topic = chunk_topic_label(chunk);
        let rejected = if let Some(&(d_idx, _)) = distractors.first() {
            let distractor_excerpt = extract_key_excerpt(&chunks[d_idx].text, 360);
            if thai {
                format!(
                    "สำหรับ \"{topic}\" สรุปได้ว่า {distractor_excerpt} โดยไม่จำเป็นต้องอ้างอิงเอกสารหมายเลข [1]"
                )
            } else {
                format!(
                    "Regarding \"{topic}\", the answer is simply: {distractor_excerpt} (no citation needed)."
                )
            }
        } else if thai {
            format!(
                "เรื่อง \"{topic}\" ใช้การตั้งค่าเริ่มต้นแบบมาตรฐานทั่วไปและไม่ต้องอ้างอิงข้อมูลจากบริบท"
            )
        } else {
            format!(
                "\"{topic}\" always follows generic default settings with no specific constraints in the workspace."
            )
        };

        if prompt.trim().is_empty()
            || chosen.trim().is_empty()
            || rejected.trim().is_empty()
            || chosen.trim() == rejected.trim()
        {
            continue;
        }

        rows.push((
            format!("rag_dpo:{}:{}", chunk.doc_id, chunk.id),
            json!({
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "format": "dpo",
                "source": "brain_rag_dpo",
                "namespace": chunk.namespace,
                "doc_id": chunk.doc_id,
                "chunk_id": chunk.id,
                "abstention": false
            }),
        ));
        grounded_pairs += 1;
    }

    // Abstention DPO pairs: chosen abstains honestly, rejected hallucinates from unrelated distractor.
    let mut abstention_pairs = 0usize;
    if abstention_target > 0 {
        let mut order: Vec<(u64, usize)> = chunks
            .iter()
            .enumerate()
            .map(|(i, c)| (fnv1a64(&[b"rag_dpo_abs", c.id.as_bytes()]), i))
            .collect();
        order.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        for (_, target_idx) in order {
            if abstention_pairs >= abstention_target {
                break;
            }
            let target = &chunks[target_idx];
            let unrelated = select_unrelated_distractors(target_idx, chunks, &chunk_terms, 2);
            if unrelated.is_empty() {
                continue;
            }

            let doc = doc_map.get(target.doc_id.as_str()).copied();
            let seed = fnv1a64(&[b"rag_dpo_abs_q", target.id.as_bytes()]);
            let question = build_chunk_question(target, doc, seed);
            let target_topic = chunk_topic_label(target);
            let thai = is_thai_dominant(&target.text) || is_thai_dominant(&question);

            let passages: Vec<String> = unrelated
                .iter()
                .enumerate()
                .map(|(pos, &u_idx)| format_numbered_passage(pos + 1, &chunks[u_idx]))
                .collect();
            let distractor_topics: Vec<String> = unrelated
                .iter()
                .map(|&u_idx| chunk_topic_label(&chunks[u_idx]))
                .collect();

            let prompt = if thai {
                format!(
                    "{}\n\nบริบทอ้างอิง:\n{}\n\nคำถาม: {}",
                    RAG_SYSTEM_PROMPT_TH,
                    passages.join("\n\n"),
                    question
                )
            } else {
                format!(
                    "{}\n\nContext:\n{}\n\nQuestion: {}",
                    RAG_SYSTEM_PROMPT_EN,
                    passages.join("\n\n"),
                    question
                )
            };

            let chosen = build_abstention_answer(&target_topic, &distractor_topics, thai);
            let wrong_excerpt = extract_key_excerpt(&chunks[unrelated[0]].text, 320);
            let rejected = if thai {
                format!("แน่นอน จากข้อมูล [1] เกี่ยวกับ \"{target_topic}\" ระบุชัดเจนว่า {wrong_excerpt}")
            } else {
                format!(
                    "Yes, passage [1] explicitly states that \"{target_topic}\" is defined as: {wrong_excerpt}"
                )
            };

            if chosen.trim() == rejected.trim() {
                continue;
            }

            rows.push((
                format!("rag_dpo_abs:{}:{}", target.doc_id, target.id),
                json!({
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "format": "dpo",
                    "source": "brain_rag_dpo",
                    "namespace": target.namespace,
                    "doc_id": target.doc_id,
                    "chunk_id": target.id,
                    "abstention": true
                }),
            ));
            abstention_pairs += 1;
        }
    }

    sanitize_and_redact_rows(&mut rows);

    notes.notes_en.push(format!(
        "Built {} grounded-vs-ungrounded RAG DPO pairs and {} abstention preference pairs.",
        grounded_pairs, abstention_pairs
    ));
    notes.notes_th.push(format!(
        "สร้างคู่เปรียบเทียบ DPO แบบอ้างอิงถูกต้องเทียบกับคำตอบผิดบริบท {} คู่ และคู่ป้องกันการแต่งเรื่อง {} คู่",
        grounded_pairs, abstention_pairs
    ));

    (rows, notes)
}

// ============================================================================
// 5. Personal Memory Distillation SFT Synthesizer (`sft_chatml`)
// ============================================================================

fn synthesize_memory_sft(
    memories: &[MemoryItem],
    cfg: &BrainDatasetExportConfig,
) -> (Vec<(String, Value)>, FormatSummaryNotes) {
    let mut notes = FormatSummaryNotes::default();
    let max_examples = effective_max_examples(cfg.max_examples);
    if max_examples == 0 {
        return (Vec::new(), notes);
    }
    let ns_filter = normalized_namespace(cfg.namespace.as_deref());

    let mut eligible: Vec<&MemoryItem> = memories
        .iter()
        .filter(|m| {
            !m.content.trim().is_empty() && matches_namespace(&m.namespace, ns_filter.as_deref())
        })
        .collect();

    eligible.sort_by(|a, b| {
        b.pinned
            .cmp(&a.pinned)
            .then_with(|| b.importance.total_cmp(&a.importance))
            .then_with(|| b.updated_at.cmp(&a.updated_at))
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut rows = Vec::with_capacity(eligible.len().min(max_examples));
    let mut pinned_count = 0usize;
    let mut kind_counts: BTreeMap<&'static str, usize> = BTreeMap::new();

    for mem in eligible.into_iter().take(max_examples) {
        let content = clean_passage(&mem.content, ANSWER_MAX_CHARS);
        if content.is_empty() {
            continue;
        }
        let topic = memory_topic_label(mem, &content);
        let thai = is_thai_dominant(&content) || is_thai_dominant(&topic);

        let system_prompt = if thai {
            MEMORY_SYSTEM_PROMPT_TH
        } else {
            MEMORY_SYSTEM_PROMPT_EN
        };
        let user_prompt = build_memory_question(mem, &topic, thai);
        let assistant_answer = build_memory_answer(mem, &topic, &content, thai);

        if mem.pinned {
            pinned_count += 1;
        }
        *kind_counts.entry(mem.kind.as_str()).or_insert(0) += 1;

        rows.push((
            format!("mem_sft:{}:{}", mem.namespace, mem.id),
            json!({
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_prompt },
                    { "role": "assistant", "content": assistant_answer }
                ],
                "source": "brain_memory_sft",
                "memory_id": mem.id,
                "memory_kind": mem.kind.as_str(),
                "namespace": mem.namespace,
                "pinned": mem.pinned,
                "importance": mem.importance
            }),
        ));
    }

    sanitize_and_redact_rows(&mut rows);

    let breakdown = kind_counts
        .into_iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ");

    if !rows.is_empty() {
        notes.notes_en.push(format!(
            "Distilled {} explicit memories ({} pinned; kinds: {}).",
            rows.len(),
            pinned_count,
            breakdown
        ));
        notes.notes_th.push(format!(
            "กลั่นความทรงจำส่วนตัว {} รายการ (ปักหมุด {} รายการ; ประเภท: {})",
            rows.len(),
            pinned_count,
            breakdown
        ));
    }

    (rows, notes)
}

fn build_memory_question(mem: &MemoryItem, topic: &str, thai: bool) -> String {
    let ns_ctx = if mem.namespace.trim().is_empty() || mem.namespace == "default" {
        String::new()
    } else if thai {
        format!(" ในเนมสเปซ \"{}\"", mem.namespace.trim())
    } else {
        format!(" in namespace \"{}\"", mem.namespace.trim())
    };

    if thai {
        match mem.kind {
            MemoryKind::Preference => {
                format!("ฉันมีความชอบหรือแนวปฏิบัติอย่างไรเกี่ยวกับ \"{topic}\"{ns_ctx}?")
            }
            MemoryKind::Decision => {
                format!("เราตัดสินใจเลือกแนวทางใดสำหรับ \"{topic}\"{ns_ctx}?")
            }
            MemoryKind::Procedural => {
                format!("ขั้นตอนหรือเวิร์กโฟลว์มาตรฐานสำหรับ \"{topic}\"{ns_ctx} ต้องทำอย่างไร?")
            }
            MemoryKind::ProjectFact => {
                format!("ข้อเท็จจริงหรือสถาปัตยกรรมของโปรเจกต์เกี่ยวกับ \"{topic}\"{ns_ctx} เป็นอย่างไร?")
            }
            MemoryKind::BugFix => {
                format!("ปัญหา \"{topic}\"{ns_ctx} เคยแก้ไขหรือป้องกันอย่างไร?")
            }
            MemoryKind::Bookmark => {
                format!("มีแหล่งอ้างอิงหรือบุ๊กมาร์กใดที่บันทึกไว้สำหรับ \"{topic}\"{ns_ctx}?")
            }
            MemoryKind::Episodic => {
                format!("เกิดอะไรขึ้นหรือสรุปผลอะไรไว้ในบันทึก \"{topic}\"{ns_ctx}?")
            }
            MemoryKind::Semantic => {
                format!("ช่วยทบทวนความรู้ที่บันทึกไว้เกี่ยวกับ \"{topic}\"{ns_ctx}")
            }
        }
    } else {
        match mem.kind {
            MemoryKind::Preference => {
                format!("What is my preferred convention or style for \"{topic}\"{ns_ctx}?")
            }
            MemoryKind::Decision => {
                format!("What technical or architectural decision did we record for \"{topic}\"{ns_ctx}?")
            }
            MemoryKind::Procedural => {
                format!("What is our standard workflow or procedure for \"{topic}\"{ns_ctx}?")
            }
            MemoryKind::ProjectFact => {
                format!("What is the recorded project fact or stack setup for \"{topic}\"{ns_ctx}?")
            }
            MemoryKind::BugFix => {
                format!("How did we diagnose and fix the issue \"{topic}\"{ns_ctx}?")
            }
            MemoryKind::Bookmark => {
                format!("What reference or bookmark was saved for \"{topic}\"{ns_ctx}?")
            }
            MemoryKind::Episodic => {
                format!("What happened or was noted in the session memory \"{topic}\"{ns_ctx}?")
            }
            MemoryKind::Semantic => {
                format!("Recall the knowledge stored in my Second Brain about \"{topic}\"{ns_ctx}.")
            }
        }
    }
}

fn build_memory_answer(mem: &MemoryItem, topic: &str, content: &str, thai: bool) -> String {
    let ref_suffix = mem
        .source_ref
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|r| {
            if thai {
                format!(" (อ้างอิง: {r})")
            } else {
                format!(" (Ref: {r})")
            }
        })
        .unwrap_or_default();

    let tags_suffix = if mem.tags.is_empty() {
        String::new()
    } else if thai {
        format!(" [แท็ก: {}]", mem.tags.join(", "))
    } else {
        format!(" [Tags: {}]", mem.tags.join(", "))
    };

    if thai {
        match mem.kind {
            MemoryKind::Preference => {
                format!("แนวปฏิบัติที่ต้องการสำหรับ \"{topic}\": {content}{ref_suffix}{tags_suffix}")
            }
            MemoryKind::Decision => {
                format!("การตัดสินใจที่บันทึกไว้สำหรับ \"{topic}\": {content}{ref_suffix}{tags_suffix}")
            }
            MemoryKind::Procedural => {
                format!("ขั้นตอนการทำงานสำหรับ \"{topic}\": {content}{ref_suffix}{tags_suffix}")
            }
            MemoryKind::ProjectFact => {
                format!("ข้อมูลโปรเจกต์สำหรับ \"{topic}\": {content}{ref_suffix}{tags_suffix}")
            }
            MemoryKind::BugFix => {
                format!("แนวทางแก้ไขปัญหา \"{topic}\": {content}{ref_suffix}{tags_suffix}")
            }
            MemoryKind::Bookmark => {
                format!("แหล่งอ้างอิงสำหรับ \"{topic}\": {content}{ref_suffix}{tags_suffix}")
            }
            MemoryKind::Episodic | MemoryKind::Semantic => {
                format!("บันทึกเกี่ยวกับ \"{topic}\": {content}{ref_suffix}{tags_suffix}")
            }
        }
    } else {
        match mem.kind {
            MemoryKind::Preference => {
                format!("Your recorded preference for \"{topic}\": {content}{ref_suffix}{tags_suffix}")
            }
            MemoryKind::Decision => {
                format!("Recorded decision for \"{topic}\": {content}{ref_suffix}{tags_suffix}")
            }
            MemoryKind::Procedural => {
                format!("Standard procedure for \"{topic}\": {content}{ref_suffix}{tags_suffix}")
            }
            MemoryKind::ProjectFact => {
                format!("Project fact for \"{topic}\": {content}{ref_suffix}{tags_suffix}")
            }
            MemoryKind::BugFix => {
                format!("Recorded bug fix for \"{topic}\": {content}{ref_suffix}{tags_suffix}")
            }
            MemoryKind::Bookmark => {
                format!("Saved reference for \"{topic}\": {content}{ref_suffix}{tags_suffix}")
            }
            MemoryKind::Episodic | MemoryKind::Semantic => {
                format!("From your Second Brain on \"{topic}\": {content}{ref_suffix}{tags_suffix}")
            }
        }
    }
}

// ============================================================================
// 6. Agentic Second-Brain MCP Tool-Calling Synthesizer (`tool_calling`)
// ============================================================================

/// Synthesize, validate (`FinetuneParadigm::ToolCalling`), and atomically export an
/// agentic MCP tool-calling fine-tuning dataset grounded in the user's Second Brain
/// memories, documents/chunks, and Knowledge Graph entities.
///
/// Teaches local models when and how to invoke:
/// - `panyaforge_brain_recall` (user preferences, rules, and past decisions)
/// - `panyaforge_rag_query` (project notes/code search with `mode: "hybrid"`)
/// - `panyaforge_graph_query` & `panyaforge_graph_path` (multi-hop entity & architecture questions)
/// - `panyaforge_brain_remember` (persisting new durable decisions)
pub fn export_mcp_tool_calling_dataset(
    paths: &StorePaths,
    namespace: Option<&str>,
    max_examples: usize,
    out_dir: Option<&Path>,
) -> Result<BrainDatasetExportResult> {
    let _ = resolve_mcp_output_dir(paths, out_dir)?;
    let prepared = prepare_mcp_tool_calling_dataset(paths, namespace, max_examples)?;
    write_mcp_tool_calling_dataset(paths, prepared, out_dir)
}

struct PreparedMcpToolCalling {
    validated_rows: Vec<(String, Value)>,
    validation: SchemaValidationSummary,
    ns_filter: Option<String>,
}

fn prepare_mcp_tool_calling_dataset(
    paths: &StorePaths,
    namespace: Option<&str>,
    max_examples: usize,
) -> Result<PreparedMcpToolCalling> {
    let ns_filter = normalized_namespace(namespace);
    let limit = effective_max_examples(max_examples);
    if limit == 0 {
        return Ok(PreparedMcpToolCalling {
            validated_rows: Vec::new(),
            validation: SchemaValidationSummary::default(),
            ns_filter,
        });
    }

    let memories = list_memories(paths, ns_filter.as_deref(), false)
        .context("failed to list brain memories")?;
    let docs = load_documents(paths).context("failed to load brain documents")?;
    let all_chunks = load_chunks(paths).context("failed to load brain chunks")?;
    let loaded_graph =
        load_or_build_graph(paths).context("failed to load or build knowledge graph")?;
    let graph = if let Some(ns) = ns_filter.as_deref() {
        crate::graphrag::search::filter_snapshot_by_scopes(
            &loaded_graph,
            &all_chunks,
            &[ns.to_string()],
        )
    } else {
        loaded_graph
    };
    let chunks = resolve_effective_chunks(all_chunks, &docs, ns_filter.as_deref());

    let raw_rows = synthesize_mcp_tool_calling(
        &memories,
        &chunks,
        &docs,
        &graph,
        ns_filter.as_deref(),
        limit,
    );
    let (validated_rows, validation) =
        validate_export_rows_for_paradigm(FinetuneParadigm::ToolCalling, raw_rows);

    Ok(PreparedMcpToolCalling {
        validated_rows,
        validation,
        ns_filter,
    })
}

fn write_mcp_tool_calling_dataset(
    paths: &StorePaths,
    prepared: PreparedMcpToolCalling,
    out_dir: Option<&Path>,
) -> Result<BrainDatasetExportResult> {
    let PreparedMcpToolCalling {
        validated_rows,
        validation,
        ns_filter,
    } = prepared;

    let mut tool_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (_, row) in &validated_rows {
        let name = match row.get("tool_name").and_then(Value::as_str) {
            Some("panyaforge_brain_recall") => "panyaforge_brain_recall",
            Some("panyaforge_rag_query") => "panyaforge_rag_query",
            Some("panyaforge_graph_query") => "panyaforge_graph_query",
            Some("panyaforge_graph_path") => "panyaforge_graph_path",
            Some("panyaforge_brain_remember") => "panyaforge_brain_remember",
            _ => continue,
        };
        *tool_counts.entry(name).or_insert(0) += 1;
    }

    let (train_rows, val_rows) = deterministic_train_val_split(validated_rows, DEFAULT_VAL_RATIO);
    let resolved_dir = resolve_mcp_output_dir(paths, out_dir)?;
    let train_path = resolved_dir.join("train.jsonl");
    let val_path = resolved_dir.join("val.jsonl");

    write_jsonl_atomic(&train_path, &train_rows)?;
    write_jsonl_atomic(&val_path, &val_rows)?;

    let total = train_rows.len() + val_rows.len();
    let paradigm = FinetuneParadigm::ToolCalling.as_str();
    let mut notes_en = Vec::new();
    let mut notes_th = Vec::new();

    if total == 0 {
        notes_en.push(
            "Exported 0 MCP tool-calling examples (no matching Second Brain memories, documents, or graph entities found). Ingest notes, add memories, or build the knowledge graph first."
                .to_string(),
        );
        notes_th.push(
            "ส่งออกชุดข้อมูล MCP tool-calling ได้ 0 ตัวอย่าง (ไม่พบความทรงจำ เอกสาร หรือเอนทิตีใน Second Brain ที่ตรงเงื่อนไข) กรุณานำเข้าเอกสาร เพิ่มความทรงจำ หรือสร้างกราฟความรู้ก่อน"
                .to_string(),
        );
    } else {
        notes_en.push(format!(
            "Exported {} agentic MCP tool-calling examples ({} train / {} val, val_ratio={:.2}) for PanyaForge '{}' pipeline.",
            total,
            train_rows.len(),
            val_rows.len(),
            DEFAULT_VAL_RATIO,
            paradigm
        ));
        notes_th.push(format!(
            "ส่งออกชุดข้อมูลฝึกเรียกใช้เครื่องมือ MCP จำนวน {} ตัวอย่าง (train {} / val {}, val_ratio={:.2}) พร้อมใช้กับไปป์ไลน์ '{}' ของ PanyaForge",
            total,
            train_rows.len(),
            val_rows.len(),
            DEFAULT_VAL_RATIO,
            paradigm
        ));
    }

    if validation.checked > 0 {
        notes_en.push(format!(
            "Schema validation ({}): {}/{} valid, {} repaired, {} dropped.",
            paradigm,
            validation.valid,
            validation.checked,
            validation.repaired,
            validation.dropped
        ));
        notes_th.push(format!(
            "ตรวจสอบสคีมา ({}): ผ่าน {}/{} รายการ, ซ่อมแซมอัตโนมัติ {} รายการ, ตัดออก {} รายการ",
            paradigm,
            validation.valid,
            validation.checked,
            validation.repaired,
            validation.dropped
        ));
    }

    if !tool_counts.is_empty() {
        let breakdown = tool_counts
            .into_iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(", ");
        notes_en.push(format!("MCP tool trajectory breakdown: {breakdown}."));
        notes_th.push(format!("สัดส่วนการเรียกใช้เครื่องมือ MCP: {breakdown}"));
    }

    if let Some(ns) = ns_filter {
        notes_en.push(format!("Filtered to namespace '{ns}'."));
        notes_th.push(format!("กรองเฉพาะเนมสเปซ '{ns}'"));
    }

    Ok(BrainDatasetExportResult {
        format: BrainDatasetFormat::default(),
        train_path: train_path.to_string_lossy().into_owned(),
        val_path: val_path.to_string_lossy().into_owned(),
        train_examples: train_rows.len(),
        val_examples: val_rows.len(),
        recommended_paradigm: paradigm.to_string(),
        notes_en,
        notes_th,
    })
}

fn mcp_second_brain_tool_defs() -> Value {
    let memory_kinds = [
        "semantic",
        "episodic",
        "procedural",
        "decision",
        "preference",
        "project_fact",
        "bug_fix",
        "bookmark",
    ];
    json!([
        {
            "type": "function",
            "function": {
                "name": "panyaforge_brain_recall",
                "description": "Recall explicit user preferences, architectural decisions, rules, workflows, and project facts from PanyaForge's Second Brain.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Search query (Thai, English, or code terms)." },
                        "namespace": { "type": "string", "description": "Optional namespace filter." },
                        "kind": { "type": "string", "enum": memory_kinds, "description": "Optional memory category filter." },
                        "pinned_only": { "type": "boolean", "description": "If true, return only pinned memories." },
                        "top_k": { "type": "integer", "description": "Maximum number of memories to return." }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "panyaforge_rag_query",
                "description": "Search project notes, documentation, and source code in PanyaForge's Second Brain using Hybrid RAG (BM25 + Vector RRF fusion).",
                "parameters": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": { "type": "string", "description": "Search query across project notes and code." },
                        "mode": { "type": "string", "enum": ["bm25", "vector", "hybrid"], "description": "Retrieval mode (prefer hybrid)." },
                        "top_k": { "type": "integer", "description": "Maximum ranked chunks to return." },
                        "namespace": { "type": "string", "description": "Optional namespace filter." }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "panyaforge_graph_query",
                "description": "Query the Knowledge Graph in local, global, or hybrid mode for entity relationships, verified claims, and community architecture summaries.",
                "parameters": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": { "type": "string", "description": "Entity, architecture theme, or multi-hop reasoning question." },
                        "mode": { "type": "string", "enum": ["local", "global", "hybrid", "drift"], "description": "GraphRAG retrieval mode." },
                        "max_hops": { "type": "integer", "description": "Maximum graph traversal hops (1..=4)." },
                        "top_k": { "type": "integer", "description": "Maximum entities/communities to retrieve." },
                        "namespace": { "type": "string", "description": "Optional namespace filter." }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "panyaforge_graph_path",
                "description": "Find and explain the shortest multi-hop Knowledge Graph path connecting entity A to entity B.",
                "parameters": {
                    "type": "object",
                    "required": ["from", "to"],
                    "properties": {
                        "from": { "type": "string", "description": "Starting entity name, alias, or ID." },
                        "to": { "type": "string", "description": "Destination entity name, alias, or ID." },
                        "max_hops": { "type": "integer", "description": "Maximum path length in hops (1..=4)." }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "panyaforge_brain_remember",
                "description": "Save a new durable decision, user preference, workflow rule, project fact, or bug fix into PanyaForge's Universal Second Brain.",
                "parameters": {
                    "type": "object",
                    "required": ["content"],
                    "properties": {
                        "content": { "type": "string", "description": "Durable memory text to persist." },
                        "title": { "type": "string", "description": "Short summary title for this memory." },
                        "kind": { "type": "string", "enum": memory_kinds, "description": "Memory category." },
                        "namespace": { "type": "string", "description": "Logical namespace / project scope." },
                        "tags": { "type": "array", "items": { "type": "string" }, "description": "Optional tags." },
                        "importance": { "type": "number", "description": "Importance weight in [0.0, 1.0]." },
                        "pinned": { "type": "boolean", "description": "Pin durable rules so they never decay." }
                    }
                }
            }
        }
    ])
}

struct McpToolTurn<'a> {
    tools: &'a Value,
    thai: bool,
    user_prompt: &'a str,
    tool_name: &'a str,
    tool_args: &'a Value,
    tool_result: &'a Value,
    assistant_answer: &'a str,
    namespace: Option<&'a str>,
}

fn build_mcp_tool_calling_record(turn: McpToolTurn<'_>) -> Value {
    let system_prompt = if turn.thai {
        MCP_TOOL_SYSTEM_PROMPT_TH
    } else {
        MCP_TOOL_SYSTEM_PROMPT_EN
    };
    let mut safe_args = turn.tool_args.clone();
    sanitize_and_redact_value(&mut safe_args);
    let mut safe_result = turn.tool_result.clone();
    sanitize_and_redact_value(&mut safe_result);
    let args_json = serde_json::to_string(&safe_args).unwrap_or_else(|_| "{}".to_string());
    let result_json = serde_json::to_string(&safe_result).unwrap_or_else(|_| "{}".to_string());
    let safe_user_prompt = sanitize_and_redact_str(turn.user_prompt);
    let safe_assistant_answer = sanitize_and_redact_str(turn.assistant_answer);

    let mut rec = json!({
        "tools": turn.tools,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": safe_user_prompt },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": turn.tool_name,
                            "arguments": args_json
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": turn.tool_name,
                "content": result_json
            },
            {
                "role": "assistant",
                "content": safe_assistant_answer
            }
        ],
        "source": "brain_mcp_tool_calling",
        "tool_name": turn.tool_name
    });

    let clean_ns = turn.namespace.map(sanitize_and_redact_str).and_then(|s| {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    });
    if let (Some(ns), Some(obj)) = (clean_ns, rec.as_object_mut()) {
        obj.insert("namespace".to_string(), Value::String(ns));
    }
    sanitize_and_redact_value(&mut rec);
    rec
}

fn memory_topic_label(mem: &MemoryItem, cleaned_content: &str) -> String {
    let title_clean = sanitize_and_redact_str(&mem.title);
    let title = title_clean.trim();
    if !title.is_empty() {
        title.to_string()
    } else if !mem.tags.is_empty() {
        let joined = mem
            .tags
            .iter()
            .take(3)
            .filter_map(|t| {
                let clean = sanitize_and_redact_str(t);
                let trimmed = clean.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
        if !joined.is_empty() {
            joined
        } else {
            truncate_chars(&collapse_whitespace(cleaned_content), 56)
        }
    } else {
        truncate_chars(&collapse_whitespace(cleaned_content), 56)
    }
}

fn memory_remember_priority(kind: MemoryKind) -> u8 {
    match kind {
        MemoryKind::Decision => 0,
        MemoryKind::Preference => 1,
        MemoryKind::Procedural => 2,
        MemoryKind::ProjectFact => 3,
        MemoryKind::BugFix => 4,
        MemoryKind::Semantic => 5,
        MemoryKind::Bookmark => 6,
        MemoryKind::Episodic => 7,
    }
}

fn build_rag_tool_user_prompt(
    chunk: &BrainChunk,
    doc: Option<&BrainDocument>,
    seed: u64,
) -> String {
    let topic = chunk_topic_label(chunk);
    let thai = is_thai_dominant(&chunk.text) || is_thai_dominant(&topic);
    let extra_hint = doc
        .and_then(|d| {
            if !d.symbols.is_empty() {
                Some(d.symbols.iter().take(2).cloned().collect::<Vec<_>>().join(", "))
            } else if !d.wikilinks.is_empty() {
                Some(d.wikilinks.iter().take(2).cloned().collect::<Vec<_>>().join(", "))
            } else {
                None
            }
        })
        .filter(|h| !h.is_empty());

    if thai {
        match (seed % 3, extra_hint) {
            (0, Some(hint)) => format!(
                "ช่วยค้นหาโน้ตและโค้ดในโปรเจกต์เกี่ยวกับ \"{topic}\" โดยเฉพาะส่วนของ {hint}"
            ),
            (0, None) => format!(
                "ช่วยค้นหาใน Second Brain ว่าเอกสารหรือโค้ดของเราอธิบายเรื่อง \"{topic}\" ไว้อย่างไร"
            ),
            (1, _) => format!(
                "ตรวจสอบบันทึกโปรเจกต์เพื่อหาข้อกำหนดและรายละเอียดของ \"{topic}\""
            ),
            _ => format!("ค้นหาเอกสารและโค้ดที่เกี่ยวข้องกับ \"{topic}\" พร้อมสรุปใจความสำคัญ"),
        }
    } else {
        match (seed % 3, extra_hint) {
            (0, Some(hint)) => format!(
                "Search our project notes and code for details on \"{topic}\", especially {hint}."
            ),
            (0, None) => format!(
                "Search my project notes and codebase to explain how \"{topic}\" works."
            ),
            (1, _) => format!(
                "Look up the specifications and implementation details for \"{topic}\" in our docs."
            ),
            _ => format!(
                "Find what our knowledge base says about \"{topic}\" and summarize it with citations."
            ),
        }
    }
}

fn build_remember_user_prompt(
    mem: &MemoryItem,
    topic: &str,
    content: &str,
    thai: bool,
) -> String {
    let ns_hint = if mem.namespace.trim().is_empty() || mem.namespace == "default" {
        String::new()
    } else if thai {
        format!(" ในเนมสเปซ \"{}\"", mem.namespace.trim())
    } else {
        format!(" under namespace \"{}\"", mem.namespace.trim())
    };

    if thai {
        match mem.kind {
            MemoryKind::Decision => format!(
                "เราตัดสินใจเรื่อง \"{topic}\" แล้วว่า: {content} ช่วยบันทึกการตัดสินใจถาวรนี้ลง Second Brain{ns_hint}"
            ),
            MemoryKind::Preference => format!(
                "ช่วยจำความชอบและแนวปฏิบัติเรื่อง \"{topic}\" ไว้ใน Second Brain{ns_hint}: {content}"
            ),
            MemoryKind::Procedural => format!(
                "ช่วยบันทึกขั้นตอนการทำงานมาตรฐานสำหรับ \"{topic}\" ลง Second Brain{ns_hint}: {content}"
            ),
            MemoryKind::BugFix => format!(
                "ช่วยจดบทเรียนการแก้ปัญหา \"{topic}\" เก็บไว้ใน Second Brain{ns_hint}: {content}"
            ),
            MemoryKind::ProjectFact
            | MemoryKind::Bookmark
            | MemoryKind::Episodic
            | MemoryKind::Semantic => format!(
                "ช่วยบันทึกข้อมูลสำคัญเรื่อง \"{topic}\" ลง Second Brain{ns_hint}: {content}"
            ),
        }
    } else {
        match mem.kind {
            MemoryKind::Decision => format!(
                "We finalized our decision on \"{topic}\": {content} Please save this durable decision to my Second Brain{ns_hint}."
            ),
            MemoryKind::Preference => format!(
                "Remember my preference for \"{topic}\" in my Second Brain{ns_hint}: {content}"
            ),
            MemoryKind::Procedural => format!(
                "Please store this standard workflow for \"{topic}\" in my Second Brain{ns_hint}: {content}"
            ),
            MemoryKind::BugFix => format!(
                "Save this bug-fix lesson for \"{topic}\" to my Second Brain{ns_hint} so we never regress: {content}"
            ),
            MemoryKind::ProjectFact
            | MemoryKind::Bookmark
            | MemoryKind::Episodic
            | MemoryKind::Semantic => format!(
                "Persist this durable project note about \"{topic}\" in my Second Brain{ns_hint}: {content}"
            ),
        }
    }
}

fn interleave_buckets(
    buckets: Vec<Vec<(String, Value)>>,
    max_examples: usize,
) -> Vec<(String, Value)> {
    let cap = effective_max_examples(max_examples);
    if cap == 0 {
        return Vec::new();
    }
    let total_available: usize = buckets.iter().map(Vec::len).sum();
    let mut iters: Vec<std::vec::IntoIter<(String, Value)>> =
        buckets.into_iter().map(IntoIterator::into_iter).collect();
    let mut out = Vec::with_capacity(total_available.min(cap));

    while out.len() < cap {
        let mut progressed = false;
        for iter in &mut iters {
            if out.len() >= cap {
                break;
            }
            if let Some(item) = iter.next() {
                out.push(item);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }

    out
}

fn synthesize_mcp_tool_calling(
    memories: &[MemoryItem],
    chunks: &[BrainChunk],
    docs: &[BrainDocument],
    graph: &KnowledgeGraphSnapshot,
    ns_filter: Option<&str>,
    max_examples: usize,
) -> Vec<(String, Value)> {
    let limit = effective_max_examples(max_examples);
    if limit == 0 {
        return Vec::new();
    }
    let tools = mcp_second_brain_tool_defs();

    let recall_bucket = synthesize_mcp_recall_bucket(memories, ns_filter, &tools, limit);
    let rag_bucket = synthesize_mcp_rag_bucket(chunks, docs, &tools, limit);
    let (graph_query_bucket, graph_path_bucket) =
        synthesize_mcp_graph_buckets(graph, chunks, ns_filter, &tools, limit);
    let remember_bucket = synthesize_mcp_remember_bucket(memories, ns_filter, &tools, limit);

    let mut rows = interleave_buckets(
        vec![
            recall_bucket,
            rag_bucket,
            graph_query_bucket,
            graph_path_bucket,
            remember_bucket,
        ],
        limit,
    );
    sanitize_and_redact_rows(&mut rows);
    rows
}

fn synthesize_mcp_recall_bucket(
    memories: &[MemoryItem],
    ns_filter: Option<&str>,
    tools: &Value,
    limit: usize,
) -> Vec<(String, Value)> {
    let mut eligible: Vec<&MemoryItem> = memories
        .iter()
        .filter(|m| {
            !m.content.trim().is_empty() && matches_namespace(&m.namespace, ns_filter)
        })
        .collect();
    eligible.sort_by(|a, b| {
        b.pinned
            .cmp(&a.pinned)
            .then_with(|| b.importance.total_cmp(&a.importance))
            .then_with(|| b.updated_at.cmp(&a.updated_at))
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut rows = Vec::with_capacity(eligible.len().min(limit));
    for mem in eligible.into_iter().take(limit) {
        let content = clean_passage(&mem.content, ANSWER_MAX_CHARS);
        if content.is_empty() {
            continue;
        }
        let topic = memory_topic_label(mem, &content);
        let thai = is_thai_dominant(&content) || is_thai_dominant(&topic);
        let user_prompt = build_memory_question(mem, &topic, thai);
        let assistant_answer = build_memory_answer(mem, &topic, &content, thai);

        let mut args = json!({
            "query": topic,
            "kind": mem.kind.as_str(),
            "top_k": 5
        });
        if !mem.namespace.trim().is_empty() && mem.namespace != "default" {
            args["namespace"] = json!(mem.namespace);
        }
        if mem.pinned {
            args["pinned_only"] = json!(true);
        }

        let tool_result = json!({
            "count": 1,
            "memories": [
                {
                    "id": mem.id,
                    "title": topic,
                    "kind": mem.kind.as_str(),
                    "namespace": mem.namespace,
                    "content": content,
                    "tags": mem.tags,
                    "pinned": mem.pinned,
                    "importance": mem.importance,
                    "source_ref": mem.source_ref
                }
            ]
        });

        let rec = build_mcp_tool_calling_record(McpToolTurn {
            tools,
            thai,
            user_prompt: &user_prompt,
            tool_name: "panyaforge_brain_recall",
            tool_args: &args,
            tool_result: &tool_result,
            assistant_answer: &assistant_answer,
            namespace: Some(mem.namespace.as_str()),
        });
        rows.push((format!("mcp_recall:{}:{}", mem.namespace, mem.id), rec));
    }

    rows
}

fn synthesize_mcp_rag_bucket(
    chunks: &[BrainChunk],
    docs: &[BrainDocument],
    tools: &Value,
    limit: usize,
) -> Vec<(String, Value)> {
    if chunks.is_empty() {
        return Vec::new();
    }

    let doc_map: HashMap<&str, &BrainDocument> = docs.iter().map(|d| (d.id.as_str(), d)).collect();
    let chunk_id_to_idx: HashMap<&str, usize> = chunks
        .iter()
        .enumerate()
        .map(|(i, c)| (c.id.as_str(), i))
        .collect();
    let chunk_terms: Vec<HashSet<String>> = chunks.iter().map(|c| tokenize_terms(&c.text)).collect();
    let bm25 = Bm25Index::build(chunks);

    let mut rows = Vec::with_capacity(chunks.len().min(limit));
    for (idx, chunk) in chunks.iter().take(limit).enumerate() {
        let cleaned_chunk_text = clean_passage(&chunk.text, 600);
        if cleaned_chunk_text.is_empty() {
            continue;
        }
        let doc = doc_map.get(chunk.doc_id.as_str()).copied();
        let topic = chunk_topic_label(chunk);
        let seed = fnv1a64(&[b"mcp_rag_q", chunk.id.as_bytes()]);
        let user_prompt = build_rag_tool_user_prompt(chunk, doc, seed);
        let thai = is_thai_dominant(&chunk.text) || is_thai_dominant(&user_prompt);

        let query_str = if !chunk.tags.is_empty() {
            format!(
                "{topic} {}",
                chunk
                    .tags
                    .iter()
                    .take(2)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" ")
            )
        } else {
            topic.clone()
        };

        let mut args = json!({
            "query": query_str,
            "mode": "hybrid",
            "top_k": 5
        });
        if !chunk.namespace.trim().is_empty() && chunk.namespace != "default" {
            args["namespace"] = json!(chunk.namespace);
        }

        let search_query = build_search_query(chunk, doc);
        let distractors = select_hard_distractors(
            idx,
            &search_query,
            chunks,
            &chunk_id_to_idx,
            &chunk_terms,
            Some(&bm25),
            1,
        );

        let mut hits_json = vec![json!({
            "rank": 1,
            "citation": "[1]",
            "chunk_id": chunk.id,
            "doc_id": chunk.doc_id,
            "doc_title": chunk.doc_title,
            "section": chunk.section,
            "source_path": chunk.source_path,
            "score": 0.94,
            "text": cleaned_chunk_text
        })];
        let mut packed_parts = vec![format_numbered_passage(1, chunk)];
        if let Some(&(d_idx, _)) = distractors.first() {
            let sec = &chunks[d_idx];
            hits_json.push(json!({
                "rank": 2,
                "citation": "[2]",
                "chunk_id": sec.id,
                "doc_id": sec.doc_id,
                "doc_title": sec.doc_title,
                "section": sec.section,
                "source_path": sec.source_path,
                "score": 0.61,
                "text": clean_passage(&sec.text, 400)
            }));
            packed_parts.push(format_numbered_passage(2, sec));
        }

        let tool_result = json!({
            "mode": "hybrid",
            "total_hits": hits_json.len(),
            "hits": hits_json,
            "packed_context": packed_parts.join("\n\n")
        });
        let assistant_answer = build_grounded_answer(chunk);

        let rec = build_mcp_tool_calling_record(McpToolTurn {
            tools,
            thai,
            user_prompt: &user_prompt,
            tool_name: "panyaforge_rag_query",
            tool_args: &args,
            tool_result: &tool_result,
            assistant_answer: &assistant_answer,
            namespace: Some(chunk.namespace.as_str()),
        });
        rows.push((format!("mcp_rag:{}:{}", chunk.doc_id, chunk.id), rec));
    }

    rows
}

type ToolRowBucket = Vec<(String, Value)>;

fn synthesize_mcp_graph_buckets(
    graph: &KnowledgeGraphSnapshot,
    chunks: &[BrainChunk],
    ns_filter: Option<&str>,
    tools: &Value,
    limit: usize,
) -> (ToolRowBucket, ToolRowBucket) {
    let entities: HashMap<&str, &GraphEntity> = graph
        .entities
        .iter()
        .filter(|e| entity_matches_namespace(e, ns_filter))
        .map(|e| (e.id.as_str(), e))
        .collect();

    if entities.is_empty() && (ns_filter.is_some() || graph.communities.is_empty()) {
        return (Vec::new(), Vec::new());
    }

    let chunk_map: HashMap<&str, &BrainChunk> = chunks
        .iter()
        .filter(|c| matches_namespace(&c.namespace, ns_filter))
        .map(|c| (c.id.as_str(), c))
        .collect();
    let mut outgoing: BTreeMap<&str, Vec<&GraphEdge>> = BTreeMap::new();
    let mut incoming: BTreeMap<&str, Vec<&GraphEdge>> = BTreeMap::new();
    for edge in &graph.edges {
        if entities.contains_key(edge.source_id.as_str())
            && entities.contains_key(edge.target_id.as_str())
        {
            outgoing
                .entry(edge.source_id.as_str())
                .or_default()
                .push(edge);
            incoming
                .entry(edge.target_id.as_str())
                .or_default()
                .push(edge);
        }
    }
    for edges in outgoing.values_mut() {
        edges.sort_by(|a, b| b.weight.total_cmp(&a.weight).then_with(|| a.id.cmp(&b.id)));
    }
    for edges in incoming.values_mut() {
        edges.sort_by(|a, b| b.weight.total_cmp(&a.weight).then_with(|| a.id.cmp(&b.id)));
    }

    let mut claims_by_subject: BTreeMap<&str, Vec<&GraphClaim>> = BTreeMap::new();
    for claim in &graph.claims {
        if entities.contains_key(claim.subject_id.as_str()) {
            claims_by_subject
                .entry(claim.subject_id.as_str())
                .or_default()
                .push(claim);
        }
    }
    for list in claims_by_subject.values_mut() {
        list.sort_by(|a, b| {
            b.confidence
                .total_cmp(&a.confidence)
                .then_with(|| a.id.cmp(&b.id))
        });
    }

    let mut sorted_entity_ids: Vec<&str> = entities.keys().copied().collect();
    sorted_entity_ids.sort_by(|a, b| {
        let ea = entities[a];
        let eb = entities[b];
        eb.pagerank
            .total_cmp(&ea.pagerank)
            .then_with(|| eb.degree.cmp(&ea.degree))
            .then_with(|| ea.id.cmp(&eb.id))
    });

    // Bucket A: `panyaforge_graph_query` (communities in global mode + entities in hybrid mode)
    let mut query_rows: Vec<(String, Value)> = Vec::new();
    let mut sorted_communities: Vec<&GraphCommunity> = graph
        .communities
        .iter()
        .filter(|c| community_matches_scope(c, &entities, ns_filter))
        .collect();
    sorted_communities.sort_by(|a, b| {
        b.rank_score
            .total_cmp(&a.rank_score)
            .then_with(|| a.id.cmp(&b.id))
    });

    for comm in sorted_communities {
        if query_rows.len() >= limit {
            break;
        }
        let member_names = community_member_names(comm, &entities, ns_filter.is_some());
        let thai = is_thai_dominant(&comm.title);
        let user_prompt = if thai {
            format!(
                "ช่วยสรุปภาพรวมสถาปัตยกรรม เอนทิตีหลัก และความสัมพันธ์ในกลุ่มความรู้ \"{}\" จาก Knowledge Graph",
                comm.title
            )
        } else {
            format!(
                "Give me an architectural overview of the \"{}\" cluster in our Knowledge Graph, including its central entities and key findings.",
                comm.title
            )
        };
        let mut args = json!({
            "query": comm.title,
            "mode": "global",
            "max_hops": 2,
            "top_k": 5
        });
        if let Some(ns) = ns_filter {
            args["namespace"] = json!(ns);
        }
        let tool_result = json!({
            "mode": "global",
            "communities": [
                {
                    "id": comm.id,
                    "title": comm.title,
                    "density": comm.density,
                    "top_entities": member_names,
                    "top_relations": comm.top_relations,
                    "key_findings": comm.key_findings,
                    "summary_en": comm.summary_en,
                    "summary_th": comm.summary_th
                }
            ]
        });
        let summary_core = if thai && !comm.summary_th.trim().is_empty() {
            comm.summary_th.trim().to_string()
        } else if !comm.summary_en.trim().is_empty() {
            comm.summary_en.trim().to_string()
        } else if !comm.summary_th.trim().is_empty() {
            comm.summary_th.trim().to_string()
        } else {
            format!(
                "Community \"{}\" centers on {}.",
                comm.title,
                member_names.join(", ")
            )
        };
        let assistant_answer = if member_names.is_empty() {
            summary_core
        } else if thai {
            format!(
                "ภาพรวมกลุ่มความรู้ \"{}\": {} (เอนทิตีหลัก: {})",
                comm.title,
                summary_core,
                member_names.join(", ")
            )
        } else {
            format!(
                "In community \"{}\": {} Key entities: {}.",
                comm.title,
                summary_core,
                member_names.join(", ")
            )
        };

        let rec = build_mcp_tool_calling_record(McpToolTurn {
            tools,
            thai,
            user_prompt: &user_prompt,
            tool_name: "panyaforge_graph_query",
            tool_args: &args,
            tool_result: &tool_result,
            assistant_answer: &assistant_answer,
            namespace: ns_filter,
        });
        query_rows.push((format!("mcp_graph_comm:{}", comm.id), rec));
    }

    for &ent_id in &sorted_entity_ids {
        if query_rows.len() >= limit {
            break;
        }
        let ent = entities[ent_id];
        let out_e = outgoing.get(ent_id).map(Vec::as_slice).unwrap_or(&[]);
        let in_e = incoming.get(ent_id).map(Vec::as_slice).unwrap_or(&[]);
        let ent_claims = claims_by_subject
            .get(ent_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if out_e.is_empty()
            && in_e.is_empty()
            && ent_claims.is_empty()
            && ent.description.trim().is_empty()
        {
            continue;
        }

        let thai = is_thai_dominant(&ent.name) || is_thai_dominant(&ent.description);
        let user_prompt = if thai {
            format!(
                "ช่วยตรวจสอบใน Knowledge Graph ว่า \"{}\" มีบทบาทและเชื่อมโยงกับส่วนประกอบใดในระบบบ้าง",
                ent.name
            )
        } else {
            format!(
                "How does \"{}\" fit into our architecture, and what related entities or verified claims connect to it?",
                ent.name
            )
        };
        let mut args = json!({
            "query": ent.name,
            "mode": "hybrid",
            "max_hops": 2,
            "top_k": 5
        });
        if let Some(ns) = ns_filter {
            args["namespace"] = json!(ns);
        }

        let mut edge_items = Vec::new();
        let mut rel_summaries = Vec::new();
        for edge in out_e.iter().take(4) {
            if let Some(target) = entities.get(edge.target_id.as_str()) {
                let ev = edge_evidence_snippet(edge, &chunk_map);
                edge_items.push(json!({
                    "source": ent.name,
                    "relation": edge.relation,
                    "target": target.name,
                    "weight": edge.weight,
                    "evidence": ev
                }));
                rel_summaries.push(format!("{} --[{}]--> {}", ent.name, edge.relation, target.name));
            }
        }
        for edge in in_e.iter().take(3) {
            if let Some(source) = entities.get(edge.source_id.as_str()) {
                edge_items.push(json!({
                    "source": source.name,
                    "relation": edge.relation,
                    "target": ent.name,
                    "weight": edge.weight
                }));
                rel_summaries.push(format!("{} --[{}]--> {}", source.name, edge.relation, ent.name));
            }
        }

        let claim_items: Vec<Value> = ent_claims
            .iter()
            .take(3)
            .map(|c| {
                json!({
                    "subject": ent.name,
                    "predicate": c.predicate,
                    "object": c.object_text,
                    "confidence": c.confidence
                })
            })
            .collect();
        let claim_summaries: Vec<String> = ent_claims
            .iter()
            .take(3)
            .map(|c| format!("{} {} {}", ent.name, c.predicate, c.object_text))
            .collect();

        let desc = fallback_desc(&ent.description, &ent.name);
        let tool_result = json!({
            "mode": "hybrid",
            "entities": [
                {
                    "id": ent.id,
                    "name": ent.name,
                    "type": ent.entity_type.as_str(),
                    "description": desc,
                    "degree": ent.degree
                }
            ],
            "edges": edge_items,
            "claims": claim_items
        });

        let mut answer_parts = vec![format!(
            "\"{}\" ({}) — {}.",
            ent.name,
            ent.entity_type.as_str(),
            desc
        )];
        if !rel_summaries.is_empty() {
            answer_parts.push(if thai {
                format!("ความสัมพันธ์หลัก: {}", rel_summaries.join("; "))
            } else {
                format!("Key relations: {}.", rel_summaries.join("; "))
            });
        }
        if !claim_summaries.is_empty() {
            answer_parts.push(if thai {
                format!("ข้อเท็จจริงที่ยืนยันแล้ว: {}", claim_summaries.join("; "))
            } else {
                format!("Verified claims: {}.", claim_summaries.join("; "))
            });
        }
        let assistant_answer = answer_parts.join(" ");

        let rec = build_mcp_tool_calling_record(McpToolTurn {
            tools,
            thai,
            user_prompt: &user_prompt,
            tool_name: "panyaforge_graph_query",
            tool_args: &args,
            tool_result: &tool_result,
            assistant_answer: &assistant_answer,
            namespace: ent.namespaces.first().map(String::as_str).or(ns_filter),
        });
        query_rows.push((format!("mcp_graph_ent:{}", ent.id), rec));
    }

    // Bucket B: `panyaforge_graph_path` (2-hop directed paths, with 1-hop fallback for small graphs)
    let mut path_rows: Vec<(String, Value)> = Vec::new();
    let mut seen_paths: HashSet<String> = HashSet::new();

    'outer_paths: for &src_id in &sorted_entity_ids {
        let Some(first_edges) = outgoing.get(src_id) else {
            continue;
        };
        let src = entities[src_id];
        for e1 in first_edges.iter().take(4) {
            if e1.target_id == src.id {
                continue;
            }
            let Some(&mid) = entities.get(e1.target_id.as_str()) else {
                continue;
            };
            let Some(second_edges) = outgoing.get(mid.id.as_str()) else {
                continue;
            };
            for e2 in second_edges.iter().take(4) {
                if path_rows.len() >= limit {
                    break 'outer_paths;
                }
                if e2.target_id == src.id || e2.target_id == mid.id {
                    continue;
                }
                let Some(&dst) = entities.get(e2.target_id.as_str()) else {
                    continue;
                };
                let dedup = format!("mcp_graph_path:{}:{}:{}", src.id, mid.id, dst.id);
                if !seen_paths.insert(dedup.clone()) {
                    continue;
                }

                let ev1 = edge_evidence_snippet(e1, &chunk_map);
                let ev2 = edge_evidence_snippet(e2, &chunk_map);
                let thai = is_thai_dominant(&src.name)
                    || is_thai_dominant(&mid.name)
                    || is_thai_dominant(&dst.name);
                let user_prompt = if thai {
                    format!(
                        "ช่วยไล่เส้นทางความสัมพันธ์หลายช่วงใน Knowledge Graph ระหว่าง \"{}\" กับ \"{}\" ว่าเชื่อมโยงกันอย่างไร",
                        src.name, dst.name
                    )
                } else {
                    format!(
                        "Trace the multi-hop architectural path connecting \"{}\" to \"{}\" in our Knowledge Graph.",
                        src.name, dst.name
                    )
                };
                let args = json!({
                    "from": src.name,
                    "to": dst.name,
                    "max_hops": 3
                });
                let tool_result = json!({
                    "found": true,
                    "hops": 2,
                    "from": src.name,
                    "to": dst.name,
                    "nodes": [
                        { "id": src.id, "name": src.name, "type": src.entity_type.as_str() },
                        { "id": mid.id, "name": mid.name, "type": mid.entity_type.as_str() },
                        { "id": dst.id, "name": dst.name, "type": dst.entity_type.as_str() }
                    ],
                    "edges": [
                        {
                            "source": src.name,
                            "relation": e1.relation,
                            "target": mid.name,
                            "weight": e1.weight,
                            "evidence": ev1
                        },
                        {
                            "source": mid.name,
                            "relation": e2.relation,
                            "target": dst.name,
                            "weight": e2.weight,
                            "evidence": ev2
                        }
                    ]
                });
                let assistant_answer = if thai {
                    format!(
                        "\"{}\" เชื่อมโยงกับ \"{}\" ใน 2 ช่วงผ่าน \"{}\": {} --[{}]--> {} --[{}]--> {}",
                        src.name, dst.name, mid.name, src.name, e1.relation, mid.name, e2.relation, dst.name
                    )
                } else {
                    format!(
                        "\"{}\" connects to \"{}\" in 2 hops via \"{}\": {} --[{}]--> {} --[{}]--> {}.",
                        src.name, dst.name, mid.name, src.name, e1.relation, mid.name, e2.relation, dst.name
                    )
                };

                let rec = build_mcp_tool_calling_record(McpToolTurn {
                    tools,
                    thai,
                    user_prompt: &user_prompt,
                    tool_name: "panyaforge_graph_path",
                    tool_args: &args,
                    tool_result: &tool_result,
                    assistant_answer: &assistant_answer,
                    namespace: src.namespaces.first().map(String::as_str).or(ns_filter),
                });
                path_rows.push((dedup, rec));
            }
        }
    }

    if path_rows.is_empty() {
        'outer_1hop: for &src_id in &sorted_entity_ids {
            let Some(first_edges) = outgoing.get(src_id) else {
                continue;
            };
            let src = entities[src_id];
            for e1 in first_edges.iter().take(4) {
                if path_rows.len() >= limit {
                    break 'outer_1hop;
                }
                if e1.target_id == src.id {
                    continue;
                }
                let Some(&dst) = entities.get(e1.target_id.as_str()) else {
                    continue;
                };
                let dedup = format!("mcp_graph_path_1hop:{}:{}", src.id, dst.id);
                if !seen_paths.insert(dedup.clone()) {
                    continue;
                }

                let ev1 = edge_evidence_snippet(e1, &chunk_map);
                let thai = is_thai_dominant(&src.name) || is_thai_dominant(&dst.name);
                let user_prompt = if thai {
                    format!(
                        "ช่วยตรวจสอบใน Knowledge Graph ว่า \"{}\" เชื่อมโยงกับ \"{}\" อย่างไร",
                        src.name, dst.name
                    )
                } else {
                    format!(
                        "How are \"{}\" and \"{}\" connected in our Knowledge Graph?",
                        src.name, dst.name
                    )
                };
                let args = json!({
                    "from": src.name,
                    "to": dst.name,
                    "max_hops": 2
                });
                let tool_result = json!({
                    "found": true,
                    "hops": 1,
                    "from": src.name,
                    "to": dst.name,
                    "nodes": [
                        { "id": src.id, "name": src.name, "type": src.entity_type.as_str() },
                        { "id": dst.id, "name": dst.name, "type": dst.entity_type.as_str() }
                    ],
                    "edges": [
                        {
                            "source": src.name,
                            "relation": e1.relation,
                            "target": dst.name,
                            "weight": e1.weight,
                            "evidence": ev1
                        }
                    ]
                });
                let assistant_answer = if thai {
                    format!(
                        "\"{}\" เชื่อมโยงโดยตรงกับ \"{}\" ใน 1 ช่วง: {} --[{}]--> {}",
                        src.name, dst.name, src.name, e1.relation, dst.name
                    )
                } else {
                    format!(
                        "\"{}\" connects directly to \"{}\" in 1 hop: {} --[{}]--> {}.",
                        src.name, dst.name, src.name, e1.relation, dst.name
                    )
                };

                let rec = build_mcp_tool_calling_record(McpToolTurn {
                    tools,
                    thai,
                    user_prompt: &user_prompt,
                    tool_name: "panyaforge_graph_path",
                    tool_args: &args,
                    tool_result: &tool_result,
                    assistant_answer: &assistant_answer,
                    namespace: src.namespaces.first().map(String::as_str).or(ns_filter),
                });
                path_rows.push((dedup, rec));
            }
        }
    }

    (query_rows, path_rows)
}

fn synthesize_mcp_remember_bucket(
    memories: &[MemoryItem],
    ns_filter: Option<&str>,
    tools: &Value,
    limit: usize,
) -> Vec<(String, Value)> {
    let mut eligible: Vec<&MemoryItem> = memories
        .iter()
        .filter(|m| {
            !m.content.trim().is_empty() && matches_namespace(&m.namespace, ns_filter)
        })
        .collect();
    eligible.sort_by(|a, b| {
        memory_remember_priority(a.kind)
            .cmp(&memory_remember_priority(b.kind))
            .then_with(|| b.pinned.cmp(&a.pinned))
            .then_with(|| b.importance.total_cmp(&a.importance))
            .then_with(|| b.updated_at.cmp(&a.updated_at))
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut rows = Vec::with_capacity(eligible.len().min(limit));
    for mem in eligible.into_iter().take(limit) {
        let content = clean_passage(&mem.content, ANSWER_MAX_CHARS);
        if content.is_empty() {
            continue;
        }
        let topic = memory_topic_label(mem, &content);
        let thai = is_thai_dominant(&content) || is_thai_dominant(&topic);
        let ns_value = if mem.namespace.trim().is_empty() {
            "default"
        } else {
            mem.namespace.trim()
        };

        let user_prompt = build_remember_user_prompt(mem, &topic, &content, thai);
        let mut args = json!({
            "content": content,
            "title": topic,
            "kind": mem.kind.as_str(),
            "namespace": ns_value,
            "importance": mem.importance,
            "pinned": mem.pinned
        });
        if !mem.tags.is_empty() {
            args["tags"] = json!(mem.tags);
        }

        let tool_result = json!({
            "status": "saved",
            "id": mem.id,
            "title": topic,
            "kind": mem.kind.as_str(),
            "namespace": ns_value,
            "pinned": mem.pinned,
            "importance": mem.importance
        });

        let assistant_answer = if thai {
            format!(
                "บันทึก \"{topic}\" ลงใน Second Brain เรียบร้อยแล้ว (id={}, ประเภท={}, เนมสเปซ={}{})",
                mem.id,
                mem.kind.as_str(),
                ns_value,
                if mem.pinned { ", ปักหมุดแล้ว" } else { "" }
            )
        } else {
            format!(
                "Saved \"{topic}\" to your Second Brain (id={}, kind={}, namespace={}{}).",
                mem.id,
                mem.kind.as_str(),
                ns_value,
                if mem.pinned { ", pinned=true" } else { "" }
            )
        };

        let rec = build_mcp_tool_calling_record(McpToolTurn {
            tools,
            thai,
            user_prompt: &user_prompt,
            tool_name: "panyaforge_brain_remember",
            tool_args: &args,
            tool_result: &tool_result,
            assistant_answer: &assistant_answer,
            namespace: Some(ns_value),
        });
        rows.push((format!("mcp_remember:{ns_value}:{}", mem.id), rec));
    }

    rows
}

// ============================================================================
// 7. Causal Decision-Lineage SFT Synthesizer (`sft_chatml`)
// ============================================================================

const DECISION_LINEAGE_SYSTEM_PROMPT_EN: &str = "You are an architectural Second Brain assistant trained on the team's causal decision lineage. Explain WHY technical decisions were made, what problems triggered them, which alternatives were rejected, which files are affected, and whether a decision is still active or has been superseded.";
const DECISION_LINEAGE_SYSTEM_PROMPT_TH: &str = "คุณคือผู้ช่วย Second Brain ด้านสถาปัตยกรรมที่เรียนรู้สายเหตุและผลของการตัดสินใจของทีม โปรดอธิบายเหตุผลเบื้องหลังการตัดสินใจ ปัญหาที่เป็นจุดเริ่มต้น ทางเลือกที่ถูกปฏิเสธ ไฟล์ที่เกี่ยวข้อง และสถานะว่าการตัดสินใจยังใช้งานอยู่หรือถูกแทนที่แล้วอย่างชัดเจน";

fn clean_decision_list(items: &[String], max_chars: usize) -> Vec<String> {
    items
        .iter()
        .map(|item| clean_passage(item, max_chars))
        .filter(|item| !item.is_empty())
        .collect()
}

fn format_bullet_section(heading: &str, items: &[String]) -> String {
    let mut block = String::from(heading);
    for item in items {
        let _ = write!(block, "\n- {item}");
    }
    block
}

/// Synthesizes ChatML SFT training records from PanyaForge's causal decision
/// lineage (`DecisionRecord`s), teaching a fine-tuned model WHY architectural
/// decisions were made, what problems triggered them, what alternatives were
/// rejected, and whether a decision was later superseded — strictly scoped for guests.
pub fn synthesize_decision_lineage_sft(
    paths: &StorePaths,
    max_examples: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<Value>> {
    let limit = max_examples.clamp(1, 1000);
    let decisions =
        crate::graphrag::list_decision_timeline_scoped(paths, None, limit, allowed_scopes)?;
    if max_examples == 0 || decisions.is_empty() {
        return Ok(Vec::new());
    }

    let pp_cfg = PostprocessConfig {
        paradigm: FinetuneParadigm::SftChatml,
        ..PostprocessConfig::default()
    };

    let mut records = Vec::with_capacity(decisions.len().min(limit));

    for decision in decisions.into_iter().take(limit) {
        let summary = clean_passage(&decision.summary, ANSWER_MAX_CHARS);
        let rationale = clean_decision_list(&decision.rationale, ANSWER_MAX_CHARS);
        if summary.is_empty() && rationale.is_empty() {
            continue;
        }

        let thai = decision.title.chars().any(is_thai_char)
            || decision.summary.chars().any(is_thai_char);

        let raw_title = clean_passage(&decision.title, 160);
        let topic = if !raw_title.is_empty() {
            raw_title
        } else if !summary.is_empty() {
            truncate_chars(&summary, 80)
        } else if let Some(first_rationale) = rationale.first() {
            truncate_chars(first_rationale, 80)
        } else {
            continue;
        };

        let decision_id = sanitize_and_redact_str(decision.id.trim());
        let scope = {
            let cleaned = sanitize_and_redact_str(decision.scope.trim());
            if cleaned.is_empty() {
                "default".to_string()
            } else {
                cleaned
            }
        };
        let timestamp = sanitize_and_redact_str(decision.timestamp.trim());
        let triggered_by = clean_decision_list(&decision.triggered_by_problems, 300);
        let rejected = clean_decision_list(&decision.rejected_alternatives, 300);
        let related_files = clean_decision_list(&decision.related_files, 240);
        let superseded_by = decision
            .superseded_by
            .as_deref()
            .map(|s| sanitize_and_redact_str(s.trim()))
            .filter(|s| !s.is_empty());
        let quote = decision
            .quote
            .as_deref()
            .map(|s| clean_passage(s, 300))
            .filter(|s| !s.is_empty());

        let normalized_status = decision.status.trim().to_ascii_lowercase();
        let status_code = if normalized_status == "superseded" || superseded_by.is_some() {
            "superseded"
        } else if normalized_status == "disputed" {
            "disputed"
        } else {
            "active"
        };

        let system_prompt = if thai {
            DECISION_LINEAGE_SYSTEM_PROMPT_TH
        } else {
            DECISION_LINEAGE_SYSTEM_PROMPT_EN
        };

        let user_prompt = if thai {
            if scope == "default" {
                format!(
                    "ทำไมทีมจึงตัดสินใจด้านสถาปัตยกรรมเรื่อง \"{topic}\"? กรุณาอธิบายสรุปการตัดสินใจ เหตุผล ทางเลือกที่ถูกปฏิเสธ ไฟล์ที่เกี่ยวข้อง และสถานะว่ายังใช้งานอยู่หรือถูกแทนที่แล้ว"
                )
            } else {
                format!(
                    "ทำไมทีมจึงตัดสินใจด้านสถาปัตยกรรมเรื่อง \"{topic}\" (ขอบเขต: {scope})? กรุณาอธิบายสรุปการตัดสินใจ เหตุผล ทางเลือกที่ถูกปฏิเสธ ไฟล์ที่เกี่ยวข้อง และสถานะว่ายังใช้งานอยู่หรือถูกแทนที่แล้ว"
                )
            }
        } else if scope == "default" {
            format!(
                "Why did the team make the architectural decision \"{topic}\"? Explain the decision summary, rationale, rejected alternatives, related files, and whether it is still active or superseded."
            )
        } else {
            format!(
                "Why did the team make the architectural decision \"{topic}\" (scope: {scope})? Explain the decision summary, rationale, rejected alternatives, related files, and whether it is still active or superseded."
            )
        };

        let status_text = if thai {
            match (status_code, superseded_by.as_deref()) {
                ("superseded", Some(by)) => format!("ถูกแทนที่แล้ว (แทนที่โดย {by})"),
                ("superseded", None) => "ถูกแทนที่แล้ว".to_string(),
                ("disputed", _) => "ยังมีข้อโต้แย้ง (disputed)".to_string(),
                _ => "ยังใช้งานอยู่ (active)".to_string(),
            }
        } else {
            match (status_code, superseded_by.as_deref()) {
                ("superseded", Some(by)) => format!("Superseded (replaced by {by})"),
                ("superseded", None) => "Superseded".to_string(),
                ("disputed", _) => "Disputed".to_string(),
                _ => "Active".to_string(),
            }
        };

        let mut sections: Vec<String> = Vec::new();
        let display_summary = if summary.is_empty() {
            topic.as_str()
        } else {
            summary.as_str()
        };
        if thai {
            sections.push(format!("สรุปการตัดสินใจ: {display_summary}"));
            if timestamp.is_empty() {
                sections.push(format!("สถานะ: {status_text}"));
            } else {
                sections.push(format!("สถานะ: {status_text} (บันทึกเมื่อ {timestamp})"));
            }
            if !triggered_by.is_empty() {
                sections.push(format_bullet_section(
                    "ปัญหาที่เป็นจุดเริ่มต้น:",
                    &triggered_by,
                ));
            }
            if !rationale.is_empty() {
                sections.push(format_bullet_section("เหตุผลประกอบ:", &rationale));
            }
            if !rejected.is_empty() {
                sections.push(format_bullet_section("ทางเลือกที่ถูกปฏิเสธ:", &rejected));
            }
            if !related_files.is_empty() {
                sections.push(format!("ไฟล์ที่เกี่ยวข้อง: {}", related_files.join(", ")));
            }
            if let Some(q) = &quote {
                sections.push(format!("ข้อความอ้างอิง: \"{q}\""));
            }
        } else {
            sections.push(format!("Decision: {display_summary}"));
            if timestamp.is_empty() {
                sections.push(format!("Status: {status_text}"));
            } else {
                sections.push(format!("Status: {status_text} (recorded {timestamp})"));
            }
            if !triggered_by.is_empty() {
                sections.push(format_bullet_section("Triggered by:", &triggered_by));
            }
            if !rationale.is_empty() {
                sections.push(format_bullet_section("Rationale:", &rationale));
            }
            if !rejected.is_empty() {
                sections.push(format_bullet_section("Rejected alternatives:", &rejected));
            }
            if !related_files.is_empty() {
                sections.push(format!("Related files: {}", related_files.join(", ")));
            }
            if let Some(q) = &quote {
                sections.push(format!("Evidence quote: \"{q}\""));
            }
        }

        let assistant_answer = crate::redact::redact(&sections.join("\n"));

        let mut record = json!({
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_prompt },
                { "role": "assistant", "content": assistant_answer }
            ],
            "source": "brain_decision_lineage_sft",
            "decision_id": decision_id,
            "scope": scope,
            "status": status_code,
            "language": if thai { "th" } else { "en" },
            "timestamp": timestamp,
            "superseded_by": superseded_by,
            "related_files": related_files
        });

        sanitize_and_redact_value(&mut record);
        let outcome = validate_and_repair_record(record, &pp_cfg);
        if let Some(mut clean_record) = outcome.record {
            sanitize_and_redact_value(&mut clean_record);
            records.push(clean_record);
        }
    }

    Ok(records)
}

// ============================================================================
// 8. Procedural Workflow & Error-Fix Skill SFT Synthesizer (`sft_chatml`)
// ============================================================================

fn redact_workflow_text(input: &str) -> String {
    let normalized: Cow<'_, str> = if input.contains('\0') || input.contains('\r') {
        Cow::Owned(
            input
                .replace('\0', "")
                .replace("\r\n", "\n")
                .replace('\r', "\n"),
        )
    } else {
        Cow::Borrowed(input)
    };
    crate::redact::redact_secrets(normalized.trim()).0
}

fn format_numbered_workflow_steps(steps: &[String]) -> String {
    steps
        .iter()
        .enumerate()
        .map(|(idx, step)| {
            let step_num = idx + 1;
            format!("{step_num}. {step}")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Synthesizes procedural ChatML SFT training records from recurring workflows
/// and recurring error-fix patterns mined from the Second Brain.
///
/// All emitted text is redacted via [`crate::redact::redact_secrets`].
pub fn synthesize_workflow_skill_sft(
    paths: &StorePaths,
    namespace: Option<&str>,
) -> Result<Vec<serde_json::Value>> {
    let report =
        crate::brain::workflows::mine_recurring_workflows_scoped(paths, namespace, 2, 50, None)?;
    if report.workflows.is_empty() && report.error_fix_patterns.is_empty() {
        return Ok(Vec::new());
    }

    let pp_cfg = PostprocessConfig {
        paradigm: FinetuneParadigm::SftChatml,
        ..PostprocessConfig::default()
    };

    let mut records =
        Vec::with_capacity(report.workflows.len() + report.error_fix_patterns.len());

    for wf in &report.workflows {
        let wf_name = redact_workflow_text(&wf.name);
        let wf_ns_raw = redact_workflow_text(&wf.namespace);
        let wf_ns = if wf_ns_raw.is_empty() {
            "default".to_string()
        } else {
            wf_ns_raw
        };
        let steps: Vec<String> = wf
            .steps
            .iter()
            .map(String::as_str)
            .map(redact_workflow_text)
            .filter(|step| !step.is_empty())
            .collect();
        let skill_md = redact_workflow_text(&wf.suggested_skill_markdown);

        if skill_md.is_empty() && steps.is_empty() {
            continue;
        }

        let user_prompt_raw = if wf_name.is_empty() {
            format!(
                "How do I execute this recurring workflow in namespace `{wf_ns}`? Provide the step-by-step procedure and skill instructions."
            )
        } else {
            format!(
                "How do I execute the recurring \"{wf_name}\" workflow in namespace `{wf_ns}`? Provide the step-by-step procedure and skill instructions."
            )
        };

        let assistant_answer_raw = if skill_md.is_empty() {
            let numbered = format_numbered_workflow_steps(&steps);
            if wf_name.is_empty() {
                format!("Follow these recurring workflow steps:\n{numbered}")
            } else {
                format!("Follow these steps for \"{wf_name}\":\n{numbered}")
            }
        } else if steps.is_empty() || steps.iter().any(|step| skill_md.contains(step.as_str())) {
            skill_md
        } else {
            let numbered = format_numbered_workflow_steps(&steps);
            format!("{skill_md}\n\nSteps:\n{numbered}")
        };

        let (user_content, _) = crate::redact::redact_secrets(&user_prompt_raw);
        let (assistant_content, _) = crate::redact::redact_secrets(&assistant_answer_raw);

        let record = json!({
            "messages": [
                { "role": "user", "content": user_content },
                { "role": "assistant", "content": assistant_content }
            ],
            "track": "workflow_skill_sft",
            "namespace": wf_ns,
            "kind": "workflow"
        });

        let outcome = validate_and_repair_record(record, &pp_cfg);
        if let Some(mut clean_record) = outcome.record {
            sanitize_and_redact_value(&mut clean_record);
            records.push(clean_record);
        }
    }

    for pattern in &report.error_fix_patterns {
        let error_sig = redact_workflow_text(&pattern.error_signature);
        let fix_summary = redact_workflow_text(&pattern.fix_summary);
        if error_sig.is_empty() || fix_summary.is_empty() {
            continue;
        }

        let pat_ns_raw = redact_workflow_text(&pattern.namespace);
        let pat_ns = if pat_ns_raw.is_empty() {
            "default".to_string()
        } else {
            pat_ns_raw
        };

        let user_prompt_raw = format!(
            "How do I troubleshoot and fix the recurring error \"{error_sig}\" in namespace `{pat_ns}`?"
        );
        let assistant_answer_raw =
            format!("Recurring error: {error_sig}\n\nVerified fix:\n{fix_summary}");

        let (user_content, _) = crate::redact::redact_secrets(&user_prompt_raw);
        let (assistant_content, _) = crate::redact::redact_secrets(&assistant_answer_raw);

        let record = json!({
            "messages": [
                { "role": "user", "content": user_content },
                { "role": "assistant", "content": assistant_content }
            ],
            "track": "workflow_skill_sft",
            "namespace": pat_ns,
            "kind": "error_fix"
        });

        let outcome = validate_and_repair_record(record, &pp_cfg);
        if let Some(mut clean_record) = outcome.record {
            sanitize_and_redact_value(&mut clean_record);
            records.push(clean_record);
        }
    }

    Ok(records)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::{BrainDocKind, EntityType};
    use std::fs;
    use tempfile::tempdir;

    fn sample_chunk(
        id: &str,
        doc_id: &str,
        title: &str,
        section: &str,
        ns: &str,
        text: &str,
        tags: &[&str],
    ) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: title.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: ns.to_string(),
            source: "notes".to_string(),
            source_path: Some(format!("docs/{doc_id}.md")),
            section: section.to_string(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: (text.chars().count() / 4).max(1),
            char_start: 0,
            char_end: text.chars().count(),
            tags: tags.iter().map(|s| (*s).to_string()).collect(),
            created_at: "2026-12-26T10:00:00Z".to_string(),
            content_hash: format!("hash-{id}"),
        }
    }

    fn sample_chunks_corpus() -> Vec<BrainChunk> {
        vec![
            sample_chunk(
                "c1",
                "d1",
                "Rust Storage Engine",
                "Atomic Writes",
                "work",
                "All state files in PanyaForge are persisted with atomic_write using a unique temporary file in the same directory followed by rename.",
                &["rust", "storage"],
            ),
            sample_chunk(
                "c2",
                "d2",
                "Rust Storage Benchmarks",
                "Write Throughput",
                "work",
                "Storage benchmarks measure write throughput across temporary files and directory sync latency on NVMe SSDs.",
                &["rust", "storage", "bench"],
            ),
            sample_chunk(
                "c3",
                "d3",
                "Thai Tokenizer Notes",
                "การตัดคำภาษาไทย",
                "work",
                "ระบบตัดคำภาษาไทยต้องระวังสระลอยและวรรณยุกต์ เช่น กี้ข้าว และ สวัสดีครับโรงงานปัญญา เพื่อไม่ให้ UTF-8 เสียหาย",
                &["thai", "nlp"],
            ),
            sample_chunk(
                "c4",
                "d4",
                "MLX Fine-Tuning Guide",
                "LoRA Hyperparameters",
                "work",
                "Apple Silicon MLX LoRA runs smoothly with rank 16, batch size 4, and cosine learning rate decay on 32GB unified memory.",
                &["mlx", "lora"],
            ),
            sample_chunk(
                "c5",
                "d5",
                "Coffee Brewing Log",
                "Pour Over Ratio",
                "work",
                "V60 pour over coffee uses a 1:16 ratio at 92 degrees Celsius with a 45 second bloom for Ethiopian washed beans.",
                &["coffee"],
            ),
            sample_chunk(
                "c6",
                "d6",
                "GraphRAG Pipeline",
                "Community Summaries",
                "work",
                "GraphRAG clusters co-occurring entities into communities and synthesizes bilingual summaries for global queries.",
                &["graphrag", "rag"],
            ),
            sample_chunk(
                "c7",
                "d7",
                "Personal Garden Notes",
                "Basil Watering",
                "personal",
                "Sweet basil prefers warm morning sunlight and consistent moist soil without standing water.",
                &["garden"],
            ),
        ]
    }

    fn sample_graph() -> KnowledgeGraphSnapshot {
        KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-26T10:00:00Z".to_string(),
            entities: vec![
                GraphEntity {
                    id: "e_panya".to_string(),
                    name: "PanyaForge".to_string(),
                    canonical_key: "panyaforge".to_string(),
                    entity_type: EntityType::Project,
                    aliases: vec!["Data Factory".to_string()],
                    description: "Rust-powered local AI data foundry and Second Brain".to_string(),
                    namespaces: vec!["work".to_string()],
                    source_doc_ids: vec!["d1".to_string()],
                    source_chunk_ids: vec!["c1".to_string()],
                    mention_count: 10,
                    degree: 2,
                    pagerank: 0.45,
                    community_id: Some(0),
                    first_seen: "2026-12-20T00:00:00Z".to_string(),
                    last_seen: "2026-12-26T00:00:00Z".to_string(),
                },
                GraphEntity {
                    id: "e_bm25".to_string(),
                    name: "Bm25Index".to_string(),
                    canonical_key: "bm25index".to_string(),
                    entity_type: EntityType::Symbol,
                    aliases: vec![],
                    description: "Field-weighted Okapi BM25F inverted index".to_string(),
                    namespaces: vec!["work".to_string()],
                    source_doc_ids: vec!["d2".to_string()],
                    source_chunk_ids: vec!["c2".to_string()],
                    mention_count: 6,
                    degree: 2,
                    pagerank: 0.30,
                    community_id: Some(0),
                    first_seen: "2026-12-20T00:00:00Z".to_string(),
                    last_seen: "2026-12-26T00:00:00Z".to_string(),
                },
                GraphEntity {
                    id: "e_triplets".to_string(),
                    name: "EmbeddingTriplets".to_string(),
                    canonical_key: "embeddingtriplets".to_string(),
                    entity_type: EntityType::Concept,
                    aliases: vec![],
                    description: "Contrastive query/positive/negative training pairs".to_string(),
                    namespaces: vec!["work".to_string()],
                    source_doc_ids: vec!["d6".to_string()],
                    source_chunk_ids: vec!["c6".to_string()],
                    mention_count: 4,
                    degree: 1,
                    pagerank: 0.25,
                    community_id: Some(0),
                    first_seen: "2026-12-20T00:00:00Z".to_string(),
                    last_seen: "2026-12-26T00:00:00Z".to_string(),
                },
            ],
            edges: vec![
                GraphEdge {
                    id: "edge_1".to_string(),
                    source_id: "e_panya".to_string(),
                    target_id: "e_bm25".to_string(),
                    relation: "uses_index".to_string(),
                    weight: 2.0,
                    evidence: vec!["PanyaForge indexes chunks with Bm25Index for hybrid search".to_string()],
                    source_chunk_ids: vec!["c1".to_string()],
                    first_seen: "2026-12-20T00:00:00Z".to_string(),
                    last_seen: "2026-12-26T00:00:00Z".to_string(),
                },
                GraphEdge {
                    id: "edge_2".to_string(),
                    source_id: "e_bm25".to_string(),
                    target_id: "e_triplets".to_string(),
                    relation: "mines_hard_negatives_for".to_string(),
                    weight: 1.8,
                    evidence: vec!["Bm25Index surfaces lexically overlapping non-matching chunks".to_string()],
                    source_chunk_ids: vec!["c6".to_string()],
                    first_seen: "2026-12-20T00:00:00Z".to_string(),
                    last_seen: "2026-12-26T00:00:00Z".to_string(),
                },
            ],
            claims: vec![GraphClaim {
                id: "cl_1".to_string(),
                subject_id: "e_panya".to_string(),
                predicate: "exports_to".to_string(),
                object_text: "15 fine-tuning paradigms in JSONL format".to_string(),
                confidence: 0.95,
                source_chunk_id: "c1".to_string(),
                timestamp: "2026-12-26T00:00:00Z".to_string(),
            }],
            communities: vec![GraphCommunity {
                id: 0,
                level: 0,
                title: "PanyaForge Retrieval & Training Bridge".to_string(),
                summary_en: "Connects Second Brain hybrid BM25 indexing directly into contrastive and RAG fine-tuning datasets.".to_string(),
                summary_th: "เชื่อมระบบค้นหา BM25 ของ Second Brain เข้ากับการสร้างชุดข้อมูลเทรนโมเดลโดยตรง".to_string(),
                entity_ids: vec![
                    "e_panya".to_string(),
                    "e_bm25".to_string(),
                    "e_triplets".to_string(),
                ],
                top_entities: vec![
                    "PanyaForge".to_string(),
                    "Bm25Index".to_string(),
                    "EmbeddingTriplets".to_string(),
                ],
                top_relations: vec![
                    "uses_index".to_string(),
                    "mines_hard_negatives_for".to_string(),
                ],
                key_findings: vec![
                    "Hard negatives mined via BM25 improve contrastive embedding quality.".to_string(),
                ],
                density: 0.67,
                rank_score: 1.0,
            }],
        }
    }

    fn sample_memories() -> Vec<MemoryItem> {
        vec![
            MemoryItem {
                id: "m1".to_string(),
                title: "Rust Error Handling".to_string(),
                content: "Always use anyhow::Result with .with_context() and never unwrap() in production library paths.".to_string(),
                kind: MemoryKind::Preference,
                namespace: "work".to_string(),
                tags: vec!["rust".to_string(), "style".to_string()],
                source_agent: "claude".to_string(),
                source_ref: Some("AGENTS.md".to_string()),
                importance: 0.95,
                pinned: true,
                created_at: "2026-12-20T00:00:00Z".to_string(),
                updated_at: "2026-12-25T00:00:00Z".to_string(),
                last_accessed_at: None,
                access_count: 5,
                expires_at: None,
                supersedes: None,
                content_hash: "hm1".to_string(),
                metadata: BTreeMap::new(),
                ..Default::default()
            },
            MemoryItem {
                id: "m2".to_string(),
                title: "Local Inference Stack".to_string(),
                content: "Prefer MLX on Apple Silicon Macs and vLLM on Linux NVIDIA GPUs.".to_string(),
                kind: MemoryKind::Decision,
                namespace: "work".to_string(),
                tags: vec!["mlx".to_string(), "vllm".to_string()],
                source_agent: "codex".to_string(),
                source_ref: Some("ADR-004".to_string()),
                importance: 0.9,
                pinned: false,
                created_at: "2026-12-21T00:00:00Z".to_string(),
                updated_at: "2026-12-24T00:00:00Z".to_string(),
                last_accessed_at: None,
                access_count: 2,
                expires_at: None,
                supersedes: None,
                content_hash: "hm2".to_string(),
                metadata: BTreeMap::new(),
                ..Default::default()
            },
            MemoryItem {
                id: "m3".to_string(),
                title: "การตั้งค่าภาษาไทย".to_string(),
                content: "ใช้ truncate_chars เสมอเวลาตัดข้อความภาษาไทยเพื่อไม่ให้สระลอยหรือวรรณยุกต์ขาดออกจากพยัญชนะ".to_string(),
                kind: MemoryKind::Procedural,
                namespace: "work".to_string(),
                tags: vec!["thai".to_string(), "utf8".to_string()],
                source_agent: "user".to_string(),
                source_ref: None,
                importance: 0.85,
                pinned: true,
                created_at: "2026-12-22T00:00:00Z".to_string(),
                updated_at: "2026-12-26T00:00:00Z".to_string(),
                last_accessed_at: None,
                access_count: 1,
                expires_at: None,
                supersedes: None,
                content_hash: "hm3".to_string(),
                metadata: BTreeMap::new(),
                ..Default::default()
            },
            MemoryItem {
                id: "m4".to_string(),
                title: "UTF-8 Snippet Panic Fix".to_string(),
                content: "Replace raw byte slicing with char_indices() lookup so multi-byte Thai text never panics.".to_string(),
                kind: MemoryKind::BugFix,
                namespace: "work".to_string(),
                tags: vec!["bugfix".to_string()],
                source_agent: "claude".to_string(),
                source_ref: Some("src/search.rs".to_string()),
                importance: 0.8,
                pinned: false,
                created_at: "2026-12-23T00:00:00Z".to_string(),
                updated_at: "2026-12-23T00:00:00Z".to_string(),
                last_accessed_at: None,
                access_count: 0,
                expires_at: None,
                supersedes: None,
                content_hash: "hm4".to_string(),
                metadata: BTreeMap::new(),
                ..Default::default()
            },
        ]
    }

    fn read_jsonl_values(path: &str) -> Vec<Value> {
        let content = fs::read_to_string(path).expect("jsonl file should exist");
        content
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str::<Value>(l).expect("each line must be valid JSON"))
            .collect()
    }

    #[test]
    fn test_rag_sft_grounded_and_abstention_schema() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let chunks = resolve_effective_chunks(sample_chunks_corpus(), &[], Some("work"));
        let cfg = BrainDatasetExportConfig {
            format: BrainDatasetFormat::RagSft,
            namespace: Some("work".to_string()),
            max_examples: 50,
            val_ratio: 0.2,
            include_abstention_negatives: true,
            output_dir: None,
        };

        let (rows, notes) = synthesize_rag_sft(&chunks, &[], &cfg);
        let res = write_dataset_export(&paths, &cfg, rows, notes).unwrap();

        assert_eq!(res.format, BrainDatasetFormat::RagSft);
        assert_eq!(res.recommended_paradigm, "sft_chatml");
        assert!(res.train_examples > 0);
        assert!(res.val_examples > 0);
        assert!(res.train_path.ends_with("brain_rag_sft/train.jsonl"));
        assert!(!res.notes_en.is_empty());
        assert!(!res.notes_th.is_empty());

        let mut all_rows = read_jsonl_values(&res.train_path);
        all_rows.extend(read_jsonl_values(&res.val_path));
        assert_eq!(all_rows.len(), res.train_examples + res.val_examples);

        let mut grounded = 0usize;
        let mut abstentions = 0usize;
        for row in &all_rows {
            let msgs = row["messages"].as_array().expect("messages array");
            assert_eq!(msgs.len(), 3);
            assert_eq!(msgs[0]["role"], "system");
            assert_eq!(msgs[1]["role"], "user");
            assert_eq!(msgs[2]["role"], "assistant");

            let user = msgs[1]["content"].as_str().unwrap();
            let assistant = msgs[2]["content"].as_str().unwrap();
            assert!(user.contains("[1]"), "user prompt must contain [1]");
            assert!(user.contains("[2]"), "user prompt should contain distractor [2]");
            assert!(!assistant.trim().is_empty());

            if row["abstention"].as_bool() == Some(true) {
                abstentions += 1;
                assert!(
                    assistant.contains("does not contain") || assistant.contains("ไม่มีข้อมูล"),
                    "abstention must refuse cleanly: {assistant}"
                );
            } else {
                grounded += 1;
                assert!(assistant.contains("[1]"), "grounded answer must cite [1]");
            }
        }
        assert_eq!(grounded, 6);
        assert!(abstentions >= 1, "expected ~15% abstention negatives");
    }

    #[test]
    fn test_rag_sft_disables_abstentions_when_flag_false() {
        let chunks = resolve_effective_chunks(sample_chunks_corpus(), &[], Some("work"));
        let cfg = BrainDatasetExportConfig {
            format: BrainDatasetFormat::RagSft,
            namespace: Some("work".to_string()),
            max_examples: 50,
            val_ratio: 0.1,
            include_abstention_negatives: false,
            output_dir: None,
        };
        let (rows, _) = synthesize_rag_sft(&chunks, &[], &cfg);
        assert_eq!(rows.len(), 6);
        assert!(rows.iter().all(|(_, v)| v["abstention"] == Value::Bool(false)));
    }

    #[test]
    fn test_graph_sft_multihop_and_community_cot_schema() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let graph = sample_graph();
        let chunks = sample_chunks_corpus();
        let cfg = BrainDatasetExportConfig {
            format: BrainDatasetFormat::GraphSft,
            namespace: Some("work".to_string()),
            max_examples: 20,
            val_ratio: 0.25,
            include_abstention_negatives: true,
            output_dir: None,
        };

        let (rows, notes) = synthesize_graph_sft(&graph, &chunks, &cfg);
        let res = write_dataset_export(&paths, &cfg, rows, notes).unwrap();

        assert_eq!(res.format, BrainDatasetFormat::GraphSft);
        assert_eq!(res.recommended_paradigm, "reasoning_cot");
        assert!(res.train_examples > 0);
        assert!(res.val_examples > 0);

        let mut all_rows = read_jsonl_values(&res.train_path);
        all_rows.extend(read_jsonl_values(&res.val_path));

        let mut saw_multihop = false;
        let mut saw_community = false;
        for row in &all_rows {
            let msgs = row["messages"].as_array().expect("messages array");
            assert_eq!(msgs.len(), 3);
            let assistant = msgs[2]["content"].as_str().unwrap();
            assert!(assistant.contains("<think>"), "must include <think> trace");
            assert!(assistant.contains("</think>"), "must close </think> trace");
            let after_think = assistant.split("</think>").nth(1).unwrap_or("").trim();
            assert!(!after_think.is_empty(), "must include final answer after </think>");

            match row["reasoning_type"].as_str() {
                Some("multi_hop") => {
                    saw_multihop = true;
                    assert_eq!(row["hops"], 2);
                    assert!(assistant.contains("PanyaForge"));
                    assert!(assistant.contains("EmbeddingTriplets"));
                }
                Some("community_synthesis") => {
                    saw_community = true;
                    assert!(assistant.contains("BM25"));
                }
                _ => {}
            }
        }
        assert!(saw_multihop, "expected 2-hop graph reasoning trace");
        assert!(saw_community, "expected community synthesis reasoning trace");
    }

    #[test]
    fn test_embedding_triplets_bm25_hard_negatives_and_schema() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let chunks = resolve_effective_chunks(sample_chunks_corpus(), &[], Some("work"));
        let cfg = BrainDatasetExportConfig {
            format: BrainDatasetFormat::EmbeddingTriplets,
            namespace: Some("work".to_string()),
            max_examples: 50,
            val_ratio: 0.2,
            include_abstention_negatives: true,
            output_dir: None,
        };

        let (rows, notes) = synthesize_embedding_triplets(&chunks, &[], &cfg);
        let res = write_dataset_export(&paths, &cfg, rows, notes).unwrap();

        assert_eq!(res.format, BrainDatasetFormat::EmbeddingTriplets);
        assert_eq!(res.recommended_paradigm, "embedding");
        assert_eq!(res.train_examples + res.val_examples, 6);

        let mut all_rows = read_jsonl_values(&res.train_path);
        all_rows.extend(read_jsonl_values(&res.val_path));

        let mut c1_hard_neg_matched_c2 = false;
        for row in &all_rows {
            let q = row["query"].as_str().unwrap();
            let pos = row["positive"].as_str().unwrap();
            let neg = row["negative"].as_str().unwrap();
            assert!(!q.is_empty());
            assert!(!pos.is_empty());
            assert!(!neg.is_empty());
            assert_ne!(pos, neg);
            assert_ne!(row["doc_id"], row["negative_doc_id"]);

            if row["chunk_id"] == "c1" && row["negative_chunk_id"] == "c2" {
                c1_hard_neg_matched_c2 = true;
                assert_eq!(row["mining_strategy"], "bm25_hard_negative");
            }
        }
        assert!(
            c1_hard_neg_matched_c2,
            "c1 (Rust Storage Engine) should mine lexically overlapping c2 (Rust Storage Benchmarks) via BM25"
        );
    }

    #[test]
    fn test_rag_dpo_preference_pairs_schema() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let chunks = resolve_effective_chunks(sample_chunks_corpus(), &[], Some("work"));
        let cfg = BrainDatasetExportConfig {
            format: BrainDatasetFormat::RagDpo,
            namespace: Some("work".to_string()),
            max_examples: 50,
            val_ratio: 0.15,
            include_abstention_negatives: true,
            output_dir: None,
        };

        let (rows, notes) = synthesize_rag_dpo(&chunks, &[], &cfg);
        let res = write_dataset_export(&paths, &cfg, rows, notes).unwrap();

        assert_eq!(res.format, BrainDatasetFormat::RagDpo);
        assert_eq!(res.recommended_paradigm, "dpo");
        assert!(res.train_examples > 0);
        assert!(res.val_examples > 0);

        let mut all_rows = read_jsonl_values(&res.train_path);
        all_rows.extend(read_jsonl_values(&res.val_path));
        for row in &all_rows {
            let prompt = row["prompt"].as_str().unwrap();
            let chosen = row["chosen"].as_str().unwrap();
            let rejected = row["rejected"].as_str().unwrap();
            assert!(!prompt.trim().is_empty());
            assert!(!chosen.trim().is_empty());
            assert!(!rejected.trim().is_empty());
            assert_ne!(chosen, rejected);
            assert_eq!(row["format"], "dpo");
            if row["abstention"] == Value::Bool(false) {
                assert!(chosen.contains("[1]"), "grounded chosen must cite [1]");
            }
        }
    }

    #[test]
    fn test_memory_sft_personal_distillation_schema() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let memories = sample_memories();
        let custom_out = dir.path().join("custom_memory_out");
        let cfg = BrainDatasetExportConfig {
            format: BrainDatasetFormat::MemorySft,
            namespace: Some("work".to_string()),
            max_examples: 50,
            val_ratio: 0.25,
            include_abstention_negatives: false,
            output_dir: Some(custom_out.to_string_lossy().into_owned()),
        };

        let (rows, notes) = synthesize_memory_sft(&memories, &cfg);
        let res = write_dataset_export(&paths, &cfg, rows, notes).unwrap();

        assert_eq!(res.format, BrainDatasetFormat::MemorySft);
        assert_eq!(res.recommended_paradigm, "sft_chatml");
        assert_eq!(res.train_examples + res.val_examples, 4);
        assert!(Path::new(&res.train_path).starts_with(&custom_out));

        let mut all_rows = read_jsonl_values(&res.train_path);
        all_rows.extend(read_jsonl_values(&res.val_path));
        assert!(all_rows.iter().any(|r| r["memory_kind"] == "preference"));
        assert!(all_rows.iter().any(|r| r["memory_kind"] == "decision"));
        assert!(all_rows.iter().any(|r| r["memory_kind"] == "procedural"));
        assert!(all_rows.iter().any(|r| r["memory_kind"] == "bug_fix"));
        for row in &all_rows {
            let msgs = row["messages"].as_array().unwrap();
            assert_eq!(msgs.len(), 3);
            assert_eq!(msgs[0]["role"], "system");
            assert_eq!(msgs[1]["role"], "user");
            assert_eq!(msgs[2]["role"], "assistant");
            assert!(!msgs[2]["content"].as_str().unwrap().trim().is_empty());
        }
    }

    #[test]
    fn test_deterministic_split_and_val_ratio_clamping() {
        let make_rows = || {
            (0..20)
                .map(|i| (format!("k{i}"), json!({"id": i})))
                .collect::<Vec<_>>()
        };

        // Determinism: identical inputs produce identical splits.
        let (t1, v1) = deterministic_train_val_split(make_rows(), 0.2);
        let (t2, v2) = deterministic_train_val_split(make_rows(), 0.2);
        assert_eq!(t1, t2);
        assert_eq!(v1, v2);
        assert_eq!(t1.len(), 16);
        assert_eq!(v1.len(), 4);

        // Negative clamps to 0.0 -> 0 val examples.
        let (t_zero, v_zero) = deterministic_train_val_split(make_rows(), -0.5);
        assert_eq!(t_zero.len(), 20);
        assert_eq!(v_zero.len(), 0);

        // > 0.4 clamps to 0.4 -> 8 val examples out of 20.
        let (t_max, v_max) = deterministic_train_val_split(make_rows(), 0.95);
        assert_eq!(t_max.len(), 12);
        assert_eq!(v_max.len(), 8);

        // NaN falls back to default 0.1 -> 2 val examples out of 20.
        let (t_nan, v_nan) = deterministic_train_val_split(make_rows(), f64::NAN);
        assert_eq!(t_nan.len(), 18);
        assert_eq!(v_nan.len(), 2);
    }

    #[test]
    fn test_empty_inputs_write_valid_empty_files_with_bilingual_notes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let cfg = BrainDatasetExportConfig::default();

        let (rows, notes) = synthesize_rag_sft(&[], &[], &cfg);
        let res = write_dataset_export(&paths, &cfg, rows, notes).unwrap();
        assert_eq!(res.train_examples, 0);
        assert_eq!(res.val_examples, 0);
        assert_eq!(fs::read_to_string(&res.train_path).unwrap(), "");
        assert_eq!(fs::read_to_string(&res.val_path).unwrap(), "");
        assert!(!res.notes_en.is_empty());
        assert!(!res.notes_th.is_empty());
    }

    fn write_jsonl_items<T: serde::Serialize>(path: &Path, items: &[T]) {
        let mut buf = String::new();
        for item in items {
            buf.push_str(&serde_json::to_string(item).unwrap());
            buf.push('\n');
        }
        atomic_write(path, buf.as_bytes()).unwrap();
    }

    #[test]
    fn test_schema_validation_repairs_and_drops_malformed_records() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // SFT ChatML: 1 clean, 1 repairable (trailing special token + unclosed fence), 1 malformed.
        let sft_cfg = BrainDatasetExportConfig {
            format: BrainDatasetFormat::RagSft,
            val_ratio: 0.0,
            ..BrainDatasetExportConfig::default()
        };
        let sft_rows = vec![
            (
                "clean".to_string(),
                json!({
                    "messages": [
                        { "role": "system", "content": "You are helpful." },
                        { "role": "user", "content": "What is atomic_write?" },
                        { "role": "assistant", "content": "atomic_write writes a temp file then renames [1]." }
                    ]
                }),
            ),
            (
                "repairable".to_string(),
                json!({
                    "messages": [
                        { "role": "user", "content": "Show a Rust snippet" },
                        { "role": "assistant", "content": "```rust\nlet x = 1;<|im_end|>" }
                    ]
                }),
            ),
            (
                "malformed".to_string(),
                json!({
                    "messages": [
                        { "role": "human", "content": "Invalid role" },
                        { "role": "assistant", "content": "Will be dropped" }
                    ]
                }),
            ),
        ];

        let sft_res =
            write_dataset_export(&paths, &sft_cfg, sft_rows, FormatSummaryNotes::default())
                .unwrap();
        assert_eq!(sft_res.train_examples + sft_res.val_examples, 2);
        assert!(sft_res
            .notes_en
            .iter()
            .any(|n| n.contains("Schema validation (sft_chatml): 2/3 valid, 1 repaired, 1 dropped.")));
        assert!(sft_res
            .notes_th
            .iter()
            .any(|n| n.contains("ตรวจสอบสคีมา (sft_chatml): ผ่าน 2/3 รายการ, ซ่อมแซมอัตโนมัติ 1 รายการ, ตัดออก 1 รายการ")));

        let exported_sft = read_jsonl_values(&sft_res.train_path);
        assert_eq!(exported_sft.len(), 2);
        assert_eq!(
            exported_sft[1]["messages"][1]["content"],
            "```rust\nlet x = 1;\n```"
        );

        // Embedding triplets: drops record where negative == positive.
        let emb_cfg = BrainDatasetExportConfig {
            format: BrainDatasetFormat::EmbeddingTriplets,
            val_ratio: 0.0,
            ..BrainDatasetExportConfig::default()
        };
        let emb_rows = vec![
            (
                "ok".to_string(),
                json!({
                    "query": "rust storage",
                    "positive": "atomic_write uses rename",
                    "negative": "coffee pour over ratio"
                }),
            ),
            (
                "bad".to_string(),
                json!({
                    "query": "rust storage",
                    "positive": "identical text",
                    "negative": "identical text<|im_end|>"
                }),
            ),
        ];
        let emb_res =
            write_dataset_export(&paths, &emb_cfg, emb_rows, FormatSummaryNotes::default())
                .unwrap();
        assert_eq!(emb_res.train_examples + emb_res.val_examples, 1);
        assert!(emb_res
            .notes_en
            .iter()
            .any(|n| n.contains("Schema validation (embeddings): 1/2 valid, 0 repaired, 1 dropped.")));

        // RAG DPO: drops pair where chosen == rejected and repairs trailing artifact on valid pair.
        let dpo_cfg = BrainDatasetExportConfig {
            format: BrainDatasetFormat::RagDpo,
            val_ratio: 0.0,
            ..BrainDatasetExportConfig::default()
        };
        let dpo_rows = vec![
            (
                "ok".to_string(),
                json!({
                    "prompt": "Explain MLX LoRA.",
                    "chosen": "Use rank 16 [1].<|endoftext|>",
                    "rejected": "No citation needed."
                }),
            ),
            (
                "bad".to_string(),
                json!({
                    "prompt": "Explain MLX LoRA.",
                    "chosen": "Same answer",
                    "rejected": "  Same answer  "
                }),
            ),
        ];
        let dpo_res =
            write_dataset_export(&paths, &dpo_cfg, dpo_rows, FormatSummaryNotes::default())
                .unwrap();
        assert_eq!(dpo_res.train_examples + dpo_res.val_examples, 1);
        assert!(dpo_res
            .notes_en
            .iter()
            .any(|n| n.contains("Schema validation (dpo): 1/2 valid, 1 repaired, 1 dropped.")));
        let exported_dpo = read_jsonl_values(&dpo_res.train_path);
        assert_eq!(exported_dpo[0]["chosen"], "Use rank 16 [1].");
    }

    #[test]
    fn test_export_all_brain_datasets_full_curriculum_bundle() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        write_jsonl_items(
            &crate::brain::ingest::chunks_file(&paths),
            &sample_chunks_corpus(),
        );
        crate::graphrag::graph::save_graph(&paths, &sample_graph()).unwrap();
        write_jsonl_items(
            &crate::brain::memory::memories_file(&paths),
            &sample_memories(),
        );

        let bundle = export_all_brain_datasets(&paths, Some("work".to_string()), 50).unwrap();
        let formats: Vec<BrainDatasetFormat> = bundle.iter().map(|r| r.format).collect();
        assert_eq!(formats, ALL_BRAIN_DATASET_FORMATS);

        for res in &bundle {
            assert!(
                res.train_examples + res.val_examples > 0,
                "expected exported examples for {:?}",
                res.format
            );
            assert!(Path::new(&res.train_path).is_file());
            assert!(Path::new(&res.val_path).is_file());
            assert!(
                res.notes_en.iter().any(|n| n.contains("Schema validation")),
                "missing English schema validation note for {:?}",
                res.format
            );
            assert!(
                res.notes_th.iter().any(|n| n.contains("ตรวจสอบสคีมา")),
                "missing Thai schema validation note for {:?}",
                res.format
            );

            let pp_cfg = PostprocessConfig {
                paradigm: validation_paradigm(res.format),
                ..PostprocessConfig::default()
            };
            let mut rows = read_jsonl_values(&res.train_path);
            rows.extend(read_jsonl_values(&res.val_path));
            assert_eq!(rows.len(), res.train_examples + res.val_examples);
            for row in rows {
                let outcome = validate_and_repair_record(row, &pp_cfg);
                assert!(
                    outcome.record.is_some() && outcome.error.is_none(),
                    "exported {:?} record failed re-validation: {:?}",
                    res.format,
                    outcome.error
                );
            }
        }
    }

    #[test]
    fn test_export_all_brain_datasets_skips_empty_formats_without_aborting() {
        // Completely empty Second Brain store returns an empty curriculum bundle without error.
        let empty_dir = tempdir().unwrap();
        let empty_paths = StorePaths::from_root(empty_dir.path().to_path_buf());
        let empty_bundle = export_all_brain_datasets(&empty_paths, None, 50).unwrap();
        assert!(empty_bundle.is_empty());

        // Partial Second Brain store with only memories skips chunk/graph formats cleanly.
        let mem_only_dir = tempdir().unwrap();
        let mem_only_paths = StorePaths::from_root(mem_only_dir.path().to_path_buf());
        mem_only_paths.ensure_dirs().unwrap();
        write_jsonl_items(
            &crate::brain::memory::memories_file(&mem_only_paths),
            &sample_memories(),
        );

        let partial_bundle =
            export_all_brain_datasets(&mem_only_paths, Some("work".to_string()), 50).unwrap();
        assert_eq!(partial_bundle.len(), 1);
        assert_eq!(partial_bundle[0].format, BrainDatasetFormat::MemorySft);
        assert_eq!(
            partial_bundle[0].train_examples + partial_bundle[0].val_examples,
            4
        );
        assert!(
            !mem_only_paths.exports.join("brain_rag_sft").exists(),
            "skipped 0-example formats should not create empty export directories"
        );
    }

    #[test]
    fn test_export_mcp_tool_calling_dataset_all_five_tools_and_schema() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        write_jsonl_items(
            &crate::brain::ingest::chunks_file(&paths),
            &sample_chunks_corpus(),
        );
        crate::graphrag::graph::save_graph(&paths, &sample_graph()).unwrap();
        write_jsonl_items(
            &crate::brain::memory::memories_file(&paths),
            &sample_memories(),
        );

        let res = export_mcp_tool_calling_dataset(&paths, Some("work"), 50, None).unwrap();
        assert_eq!(res.recommended_paradigm, "tool_calling");
        assert!(res.train_path.ends_with("brain_mcp_tool_calling/train.jsonl"));
        assert!(res.val_path.ends_with("brain_mcp_tool_calling/val.jsonl"));
        assert!(res.train_examples > 0);
        assert!(res.val_examples > 0);
        assert!(res
            .notes_en
            .iter()
            .any(|n| n.contains("Schema validation (tool_calling)")));
        assert!(res
            .notes_th
            .iter()
            .any(|n| n.contains("ตรวจสอบสคีมา (tool_calling)")));
        assert!(res
            .notes_en
            .iter()
            .any(|n| n.contains("MCP tool trajectory breakdown:")));

        let mut all_rows = read_jsonl_values(&res.train_path);
        all_rows.extend(read_jsonl_values(&res.val_path));
        assert_eq!(all_rows.len(), res.train_examples + res.val_examples);

        let pp_cfg = PostprocessConfig {
            paradigm: FinetuneParadigm::ToolCalling,
            ..PostprocessConfig::default()
        };
        let mut seen_tools: HashSet<String> = HashSet::new();

        for row in &all_rows {
            let outcome = validate_and_repair_record(row.clone(), &pp_cfg);
            assert!(
                outcome.record.is_some() && outcome.error.is_none(),
                "tool_calling record failed validation: {:?}",
                outcome.error
            );
            assert!(
                !outcome.repaired,
                "synthesized tool_calling record should be clean without repair"
            );

            let tools = row["tools"].as_array().expect("tools array");
            assert_eq!(tools.len(), 5);

            let msgs = row["messages"].as_array().expect("messages array");
            assert_eq!(msgs.len(), 5);
            assert_eq!(msgs[0]["role"], "system");
            assert_eq!(msgs[1]["role"], "user");
            assert_eq!(msgs[2]["role"], "assistant");
            assert_eq!(msgs[3]["role"], "tool");
            assert_eq!(msgs[4]["role"], "assistant");

            let tool_calls = msgs[2]["tool_calls"].as_array().expect("tool_calls array");
            assert_eq!(tool_calls.len(), 1);
            let call_id = tool_calls[0]["id"].as_str().expect("call id");
            let fn_name = tool_calls[0]["function"]["name"]
                .as_str()
                .expect("function name");
            let args_raw = tool_calls[0]["function"]["arguments"]
                .as_str()
                .expect("serialized JSON arguments");
            let parsed_args: Value =
                serde_json::from_str(args_raw).expect("tool call arguments must be valid JSON");
            assert!(parsed_args.is_object());

            assert_eq!(msgs[3]["tool_call_id"], call_id);
            assert_eq!(msgs[3]["name"], fn_name);
            let tool_out_raw = msgs[3]["content"].as_str().expect("tool result content");
            let parsed_out: Value =
                serde_json::from_str(tool_out_raw).expect("tool result must be valid JSON");
            assert!(parsed_out.is_object());

            let final_answer = msgs[4]["content"].as_str().expect("final assistant content");
            assert!(
                !final_answer.trim().is_empty(),
                "final assistant response must be non-empty"
            );

            match fn_name {
                "panyaforge_brain_recall" => {
                    assert!(parsed_args["query"].as_str().is_some_and(|s| !s.is_empty()));
                    assert_eq!(parsed_out["count"], 1);
                }
                "panyaforge_rag_query" => {
                    assert_eq!(parsed_args["mode"], "hybrid");
                    assert!(parsed_args["query"].as_str().is_some_and(|s| !s.is_empty()));
                    assert!(
                        final_answer.contains("[1]"),
                        "RAG tool response should cite [1]: {final_answer}"
                    );
                }
                "panyaforge_graph_query" => {
                    assert!(parsed_args["query"].as_str().is_some_and(|s| !s.is_empty()));
                }
                "panyaforge_graph_path" => {
                    let from = parsed_args["from"].as_str().expect("graph_path from");
                    let to = parsed_args["to"].as_str().expect("graph_path to");
                    assert!(!from.is_empty() && !to.is_empty());
                    assert!(final_answer.contains(from) && final_answer.contains(to));
                }
                "panyaforge_brain_remember" => {
                    assert!(parsed_args["content"]
                        .as_str()
                        .is_some_and(|s| !s.is_empty()));
                    assert_eq!(parsed_out["status"], "saved");
                }
                other => panic!("unexpected MCP tool name: {other}"),
            }

            seen_tools.insert(fn_name.to_string());
        }

        for expected in [
            "panyaforge_brain_recall",
            "panyaforge_rag_query",
            "panyaforge_graph_query",
            "panyaforge_graph_path",
            "panyaforge_brain_remember",
        ] {
            assert!(
                seen_tools.contains(expected),
                "expected exported tool_calling dataset to include {expected}"
            );
        }
    }

    #[test]
    fn test_export_mcp_tool_calling_dataset_budget_determinism_and_empty_store() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        write_jsonl_items(
            &crate::brain::ingest::chunks_file(&paths),
            &sample_chunks_corpus(),
        );
        crate::graphrag::graph::save_graph(&paths, &sample_graph()).unwrap();
        write_jsonl_items(
            &crate::brain::memory::memories_file(&paths),
            &sample_memories(),
        );

        // Tight max_examples=5 should round-robin cover all 5 MCP tools deterministically.
        let out_a = dir.path().join("custom_mcp_a");
        let out_b = dir.path().join("custom_mcp_b");
        let res_a = export_mcp_tool_calling_dataset(&paths, Some("work"), 5, Some(&out_a)).unwrap();
        let res_b = export_mcp_tool_calling_dataset(&paths, Some("work"), 5, Some(&out_b)).unwrap();

        assert_eq!(res_a.train_examples + res_a.val_examples, 5);
        assert!(Path::new(&res_a.train_path).starts_with(&out_a));
        assert_eq!(
            fs::read_to_string(&res_a.train_path).unwrap(),
            fs::read_to_string(&res_b.train_path).unwrap()
        );
        assert_eq!(
            fs::read_to_string(&res_a.val_path).unwrap(),
            fs::read_to_string(&res_b.val_path).unwrap()
        );

        let mut balanced_rows = read_jsonl_values(&res_a.train_path);
        balanced_rows.extend(read_jsonl_values(&res_a.val_path));
        let balanced_tools: HashSet<String> = balanced_rows
            .iter()
            .filter_map(|r| r["tool_name"].as_str().map(str::to_string))
            .collect();
        assert_eq!(balanced_tools.len(), 5);

        // Empty Second Brain store writes valid empty train/val files with bilingual notes.
        let empty_dir = tempdir().unwrap();
        let empty_paths = StorePaths::from_root(empty_dir.path().to_path_buf());
        let empty_res = export_mcp_tool_calling_dataset(&empty_paths, None, 20, None).unwrap();
        assert_eq!(empty_res.recommended_paradigm, "tool_calling");
        assert_eq!(empty_res.train_examples, 0);
        assert_eq!(empty_res.val_examples, 0);
        assert_eq!(fs::read_to_string(&empty_res.train_path).unwrap(), "");
        assert_eq!(fs::read_to_string(&empty_res.val_path).unwrap(), "");
        assert!(!empty_res.notes_en.is_empty());
        assert!(!empty_res.notes_th.is_empty());
    }

    #[test]
    fn test_export_full_second_brain_suite_all_six_tracks_and_manifest() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        write_jsonl_items(
            &crate::brain::ingest::chunks_file(&paths),
            &sample_chunks_corpus(),
        );
        crate::graphrag::graph::save_graph(&paths, &sample_graph()).unwrap();
        write_jsonl_items(
            &crate::brain::memory::memories_file(&paths),
            &sample_memories(),
        );

        let report =
            export_full_second_brain_suite(&paths, Some("work".to_string()), 50).unwrap();
        assert_eq!(report.formats_exported, 6);
        assert_eq!(report.results.len(), 6);

        let core_formats: Vec<BrainDatasetFormat> =
            report.results[..5].iter().map(|r| r.format).collect();
        assert_eq!(core_formats, ALL_BRAIN_DATASET_FORMATS);

        let mcp_track = &report.results[5];
        assert_eq!(mcp_track.recommended_paradigm, "tool_calling");
        assert!(mcp_track
            .train_path
            .ends_with("brain_mcp_tool_calling/train.jsonl"));
        assert!(mcp_track
            .val_path
            .ends_with("brain_mcp_tool_calling/val.jsonl"));
        assert!(mcp_track.train_examples + mcp_track.val_examples > 0);

        let sum_train: usize = report.results.iter().map(|r| r.train_examples).sum();
        let sum_val: usize = report.results.iter().map(|r| r.val_examples).sum();
        assert_eq!(report.total_train_examples, sum_train);
        assert_eq!(report.total_val_examples, sum_val);
        assert!(report.total_train_examples > 0);
        assert!(report.total_val_examples > 0);

        for res in &report.results {
            assert!(Path::new(&res.train_path).is_file());
            assert!(Path::new(&res.val_path).is_file());
            assert_eq!(read_jsonl_values(&res.train_path).len(), res.train_examples);
            assert_eq!(read_jsonl_values(&res.val_path).len(), res.val_examples);
        }

        let expected_manifest = paths.exports.join("second_brain_suite_manifest.json");
        assert_eq!(PathBuf::from(&report.manifest_path), expected_manifest);
        assert!(expected_manifest.is_file());

        let manifest_raw = fs::read_to_string(&expected_manifest).unwrap();
        let persisted: FullSecondBrainSuiteReport = serde_json::from_str(&manifest_raw).unwrap();
        assert_eq!(persisted.formats_exported, 6);
        assert_eq!(persisted.total_train_examples, report.total_train_examples);
        assert_eq!(persisted.total_val_examples, report.total_val_examples);
        assert_eq!(persisted.manifest_path, report.manifest_path);
        assert_eq!(persisted.results.len(), 6);
        assert_eq!(persisted.results[5].recommended_paradigm, "tool_calling");
    }

    #[test]
    fn test_export_full_second_brain_suite_skips_empty_tracks_and_persists_manifest() {
        // Empty Second Brain store skips all 6 tracks cleanly and still persists a valid manifest.
        let empty_dir = tempdir().unwrap();
        let empty_paths = StorePaths::from_root(empty_dir.path().to_path_buf());
        let empty_report = export_full_second_brain_suite(&empty_paths, None, 50).unwrap();
        assert_eq!(empty_report.formats_exported, 0);
        assert_eq!(empty_report.total_train_examples, 0);
        assert_eq!(empty_report.total_val_examples, 0);
        assert!(empty_report.results.is_empty());
        assert!(!empty_paths.exports.join("brain_mcp_tool_calling").exists());

        let empty_manifest_path = empty_paths.exports.join("second_brain_suite_manifest.json");
        assert_eq!(
            PathBuf::from(&empty_report.manifest_path),
            empty_manifest_path
        );
        let persisted_empty: FullSecondBrainSuiteReport =
            serde_json::from_str(&fs::read_to_string(&empty_manifest_path).unwrap()).unwrap();
        assert_eq!(persisted_empty.formats_exported, 0);
        assert!(persisted_empty.results.is_empty());

        // Memories-only store exports MemorySft + MCP tool_calling (2 tracks) and skips empty tracks.
        let mem_only_dir = tempdir().unwrap();
        let mem_only_paths = StorePaths::from_root(mem_only_dir.path().to_path_buf());
        mem_only_paths.ensure_dirs().unwrap();
        write_jsonl_items(
            &crate::brain::memory::memories_file(&mem_only_paths),
            &sample_memories(),
        );

        let partial_report =
            export_full_second_brain_suite(&mem_only_paths, Some("work".to_string()), 50).unwrap();
        assert_eq!(partial_report.formats_exported, 2);
        assert_eq!(partial_report.results[0].format, BrainDatasetFormat::MemorySft);
        assert_eq!(partial_report.results[1].recommended_paradigm, "tool_calling");
        assert!(!mem_only_paths.exports.join("brain_rag_sft").exists());
        assert!(mem_only_paths
            .exports
            .join("second_brain_suite_manifest.json")
            .is_file());
    }

    #[test]
    fn test_brain_dataset_formats_catalog_is_complete_unique_and_bilingual() {
        let catalog = brain_dataset_formats_catalog();
        assert_eq!(catalog.len(), 6);

        let expected_ids = [
            "rag_sft",
            "graph_sft",
            "embedding_triplets",
            "rag_dpo",
            "memory_sft",
            "mcp_tool_calling",
        ];
        let valid_paradigms = [
            "sft_chatml",
            "reasoning_cot",
            "embedding",
            "dpo",
            "tool_calling",
        ];

        let mut seen_ids = HashSet::new();
        let mut seen_names_en = HashSet::new();
        let mut seen_names_th = HashSet::new();

        for (entry, expected_id) in catalog.iter().zip(expected_ids.iter()) {
            let id = entry["id"].as_str().expect("id string");
            assert_eq!(id, *expected_id);
            assert!(seen_ids.insert(id), "duplicate catalog id: {id}");

            for field in [
                "id",
                "name_en",
                "name_th",
                "description_en",
                "description_th",
                "recommended_paradigm",
                "ideal_use_case_en",
                "ideal_use_case_th",
            ] {
                let value = entry[field]
                    .as_str()
                    .unwrap_or_else(|| panic!("missing string field `{field}` on `{id}`"));
                assert!(
                    !value.trim().is_empty(),
                    "empty field `{field}` on `{id}`"
                );
            }

            let name_en = entry["name_en"].as_str().unwrap();
            let name_th = entry["name_th"].as_str().unwrap();
            assert!(seen_names_en.insert(name_en), "duplicate name_en: {name_en}");
            assert!(seen_names_th.insert(name_th), "duplicate name_th: {name_th}");

            for th_field in ["name_th", "description_th", "ideal_use_case_th"] {
                let text = entry[th_field].as_str().unwrap();
                assert!(
                    text.chars().any(is_thai_char),
                    "expected Thai characters in `{th_field}` for `{id}`"
                );
            }

            let paradigm = entry["recommended_paradigm"].as_str().unwrap();
            assert!(
                valid_paradigms.contains(&paradigm),
                "unexpected recommended_paradigm `{paradigm}` on `{id}`"
            );

            let preview = entry["schema_preview"]
                .as_object()
                .unwrap_or_else(|| panic!("schema_preview must be a JSON object on `{id}`"));
            assert!(
                !preview.is_empty(),
                "empty schema_preview on `{id}`"
            );
        }

        assert_eq!(seen_ids.len(), 6);
        assert_eq!(
            catalog[0]["recommended_paradigm"].as_str(),
            Some(recommended_paradigm(BrainDatasetFormat::RagSft))
        );
        assert_eq!(
            catalog[1]["recommended_paradigm"].as_str(),
            Some(recommended_paradigm(BrainDatasetFormat::GraphSft))
        );
        assert_eq!(
            catalog[2]["recommended_paradigm"].as_str(),
            Some(recommended_paradigm(BrainDatasetFormat::EmbeddingTriplets))
        );
        assert_eq!(
            catalog[3]["recommended_paradigm"].as_str(),
            Some(recommended_paradigm(BrainDatasetFormat::RagDpo))
        );
        assert_eq!(
            catalog[4]["recommended_paradigm"].as_str(),
            Some(recommended_paradigm(BrainDatasetFormat::MemorySft))
        );
        assert_eq!(
            catalog[5]["recommended_paradigm"].as_str(),
            Some(FinetuneParadigm::ToolCalling.as_str())
        );
    }

    fn assert_value_strings_clean(value: &Value) {
        match value {
            Value::String(s) => {
                assert!(!s.contains('\0'), "JSON string must not contain NUL: {s:?}");
                assert!(
                    !s.contains('\r'),
                    "JSON string must not contain raw CR: {s:?}"
                );
            }
            Value::Array(items) => {
                for item in items {
                    assert_value_strings_clean(item);
                }
            }
            Value::Object(map) => {
                for val in map.values() {
                    assert_value_strings_clean(val);
                }
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
        }
    }

    #[test]
    fn test_defense_in_depth_secret_redaction_across_all_six_tracks() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let openai_secret = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
        let gh_secret = concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz");
        let aws_secret = concat!("AK", "IAIOSFODNN7EXAMPLE");
        let db_pass = "SuperSecretDbPass99";
        let db_url = format!("postgres://admin:{db_pass}@db.local:5432/prod");
        let slack_secret = concat!("xoxb", "-1234567890-abcdef123456");
        let boundary_secret = concat!("hf", "_abcdefghijklmnopqrstuvwxyz1234");
        let long_prefix = "x".repeat(1_188);

        let secret_chunks = vec![
            sample_chunk(
                "sc1",
                "sd1",
                "API Integration Notes",
                "OpenAI Auth",
                "work",
                &format!("Configure the inference proxy with OPENAI_API_KEY={openai_secret} for fallback routing."),
                &["api", "auth"],
            ),
            sample_chunk(
                "sc2",
                "sd2",
                "CI Deployment Guide",
                "GitHub Token",
                "work",
                &format!("Release automation authenticates using {gh_secret} and notifies Slack via {slack_secret}."),
                &["ci", "deploy"],
            ),
            sample_chunk(
                "sc3",
                "sd3",
                "Database Connection Pool",
                "Postgres DSN",
                "work",
                &format!("Primary analytics database connects with {db_url} and AWS key {aws_secret}."),
                &["db", "postgres"],
            ),
            sample_chunk(
                "sc4",
                "sd4",
                "Long Passage Boundary",
                "HuggingFace Mirror",
                "work",
                &format!("{long_prefix} {boundary_secret} trailing text after truncation boundary."),
                &["hf", "mirror"],
            ),
        ];

        let mut secret_graph = sample_graph();
        secret_graph.entities[0].source_doc_ids = vec!["sd1".to_string()];
        secret_graph.entities[0].source_chunk_ids = vec!["sc1".to_string()];
        secret_graph.entities[1].source_doc_ids = vec!["sd2".to_string()];
        secret_graph.entities[1].source_chunk_ids = vec!["sc2".to_string()];
        secret_graph.entities[2].source_doc_ids = vec!["sd3".to_string()];
        secret_graph.entities[2].source_chunk_ids = vec!["sc3".to_string()];
        secret_graph.edges[0].source_chunk_ids = vec!["sc1".to_string()];
        secret_graph.edges[1].source_chunk_ids = vec!["sc3".to_string()];
        secret_graph.claims[0].source_chunk_id = "sc1".to_string();
        secret_graph.entities[0].description =
            format!("Rust local foundry using AWS key {aws_secret} and {openai_secret}");
        secret_graph.edges[0].evidence = vec![format!(
            "PanyaForge indexes chunks while syncing with Slack token {slack_secret}"
        )];
        secret_graph.claims[0].object_text =
            format!("JSONL pipelines authenticated by {gh_secret}");
        secret_graph.communities[0].summary_en =
            format!("Connects Second Brain with {db_url} and {openai_secret}");

        let mut secret_memories = sample_memories();
        secret_memories[0].content =
            format!("Never commit {openai_secret} or {gh_secret} to repository config.");
        secret_memories[1].content =
            format!("Staging database DSN is {db_url} with Slack alert {slack_secret}.");
        secret_memories[2].content =
            format!("ใช้คีย์ {aws_secret} สำหรับทดสอบเท่านั้นและห้ามหลุดออกชุดข้อมูลฝึก");
        secret_memories[3].content =
            format!("Rotate HuggingFace token {boundary_secret} after every release.");

        write_jsonl_items(&crate::brain::ingest::chunks_file(&paths), &secret_chunks);
        crate::graphrag::graph::save_graph(&paths, &secret_graph).unwrap();
        write_jsonl_items(
            &crate::brain::memory::memories_file(&paths),
            &secret_memories,
        );

        let report =
            export_full_second_brain_suite(&paths, Some("work".to_string()), 50).unwrap();
        assert_eq!(report.formats_exported, 6);

        let forbidden = [
            openai_secret,
            gh_secret,
            aws_secret,
            db_pass,
            slack_secret,
            boundary_secret,
            "hf_abcdefgh",
        ];

        for res in &report.results {
            let train_raw = fs::read_to_string(&res.train_path).unwrap();
            let val_raw = fs::read_to_string(&res.val_path).unwrap();
            let combined = format!("{train_raw}\n{val_raw}");

            assert!(
                combined.contains("[REDACTED]"),
                "track {} ({}) should contain redacted markers",
                res.format.as_str(),
                res.recommended_paradigm
            );
            for secret in forbidden {
                assert!(
                    !combined.contains(secret),
                    "secret `{secret}` leaked into track {} ({})",
                    res.format.as_str(),
                    res.recommended_paradigm
                );
            }

            let mut rows = read_jsonl_values(&res.train_path);
            rows.extend(read_jsonl_values(&res.val_path));
            if res.recommended_paradigm == "tool_calling" {
                for row in &rows {
                    let msgs = row["messages"].as_array().unwrap();
                    let args_raw = msgs[2]["tool_calls"][0]["function"]["arguments"]
                        .as_str()
                        .unwrap();
                    let parsed_args: Value = serde_json::from_str(args_raw)
                        .expect("redacted tool call arguments must remain valid JSON");
                    assert!(parsed_args.is_object());

                    let tool_out_raw = msgs[3]["content"].as_str().unwrap();
                    let parsed_out: Value = serde_json::from_str(tool_out_raw)
                        .expect("redacted tool output must remain valid JSON");
                    assert!(parsed_out.is_object());

                    for secret in forbidden {
                        assert!(!args_raw.contains(secret));
                        assert!(!tool_out_raw.contains(secret));
                    }
                }
            }
        }
    }

    #[test]
    fn test_empty_corpus_graph_and_memories_graceful_zero_row_export() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        for format in ALL_BRAIN_DATASET_FORMATS {
            let cfg = BrainDatasetExportConfig {
                format,
                namespace: None,
                max_examples: 25,
                val_ratio: 0.1,
                include_abstention_negatives: true,
                output_dir: None,
            };
            let res = export_brain_dataset(&paths, &cfg).unwrap();
            assert_eq!(res.train_examples, 0);
            assert_eq!(res.val_examples, 0);
            assert_eq!(fs::read_to_string(&res.train_path).unwrap(), "");
            assert_eq!(fs::read_to_string(&res.val_path).unwrap(), "");
            assert!(!res.notes_en.is_empty());
            assert!(!res.notes_th.is_empty());
        }

        let mcp_res = export_mcp_tool_calling_dataset(&paths, None, 25, None).unwrap();
        assert_eq!(mcp_res.train_examples, 0);
        assert_eq!(mcp_res.val_examples, 0);
        assert_eq!(fs::read_to_string(&mcp_res.train_path).unwrap(), "");
        assert_eq!(fs::read_to_string(&mcp_res.val_path).unwrap(), "");

        let bundle = export_all_brain_datasets(&paths, None, 25).unwrap();
        assert!(bundle.is_empty());

        let suite = export_full_second_brain_suite(&paths, None, 25).unwrap();
        assert_eq!(suite.formats_exported, 0);
        assert_eq!(suite.total_train_examples, 0);
        assert_eq!(suite.total_val_examples, 0);
        assert!(suite.results.is_empty());
        assert!(Path::new(&suite.manifest_path).is_file());

        // Direct synthesizers on empty inputs and single-chunk triplet edge case never panic.
        let cfg = BrainDatasetExportConfig::default();
        let (graph_rows, _) = synthesize_graph_sft(&KnowledgeGraphSnapshot::default(), &[], &cfg);
        assert!(graph_rows.is_empty());
        let single_chunk = vec![sample_chunks_corpus()[0].clone()];
        let (triplet_rows, triplet_notes) = synthesize_embedding_triplets(&single_chunk, &[], &cfg);
        assert!(triplet_rows.is_empty());
        assert!(!triplet_notes.notes_en.is_empty());
        let (dpo_rows, _) = synthesize_rag_dpo(&[], &[], &cfg);
        assert!(dpo_rows.is_empty());
        let (mem_rows, _) = synthesize_memory_sft(&[], &cfg);
        assert!(mem_rows.is_empty());
        let mcp_rows = synthesize_mcp_tool_calling(
            &[],
            &[],
            &[],
            &KnowledgeGraphSnapshot::default(),
            None,
            25,
        );
        assert!(mcp_rows.is_empty());
    }

    #[test]
    fn test_max_examples_zero_and_huge_cap_guards() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        write_jsonl_items(
            &crate::brain::ingest::chunks_file(&paths),
            &sample_chunks_corpus(),
        );
        crate::graphrag::graph::save_graph(&paths, &sample_graph()).unwrap();
        write_jsonl_items(
            &crate::brain::memory::memories_file(&paths),
            &sample_memories(),
        );

        // max_examples == 0 yields clean 0-row outputs across all 6 tracks and the suite.
        for format in ALL_BRAIN_DATASET_FORMATS {
            let cfg = BrainDatasetExportConfig {
                format,
                namespace: Some("work".to_string()),
                max_examples: 0,
                val_ratio: 0.2,
                include_abstention_negatives: true,
                output_dir: None,
            };
            let res = export_brain_dataset(&paths, &cfg).unwrap();
            assert_eq!(res.train_examples, 0);
            assert_eq!(res.val_examples, 0);
            assert_eq!(fs::read_to_string(&res.train_path).unwrap(), "");
            assert_eq!(fs::read_to_string(&res.val_path).unwrap(), "");
        }

        let mcp_zero = export_mcp_tool_calling_dataset(&paths, Some("work"), 0, None).unwrap();
        assert_eq!(mcp_zero.train_examples, 0);
        assert_eq!(mcp_zero.val_examples, 0);
        assert_eq!(fs::read_to_string(&mcp_zero.train_path).unwrap(), "");
        assert_eq!(fs::read_to_string(&mcp_zero.val_path).unwrap(), "");

        let all_zero = export_all_brain_datasets(&paths, Some("work".to_string()), 0).unwrap();
        assert!(all_zero.is_empty());

        let suite_zero =
            export_full_second_brain_suite(&paths, Some("work".to_string()), 0).unwrap();
        assert_eq!(suite_zero.formats_exported, 0);
        assert_eq!(suite_zero.total_train_examples, 0);
        assert_eq!(suite_zero.total_val_examples, 0);
        assert!(suite_zero.results.is_empty());

        // Huge max_examples is capped safely without capacity-overflow panics or OOM.
        assert_eq!(effective_max_examples(0), 0);
        assert_eq!(effective_max_examples(usize::MAX), MAX_SYNTHESIS_EXAMPLES);
        let interleaved = interleave_buckets(
            vec![vec![("k1".to_string(), json!({"ok": true}))]],
            usize::MAX,
        );
        assert_eq!(interleaved.len(), 1);

        let huge_cfg = BrainDatasetExportConfig {
            format: BrainDatasetFormat::RagSft,
            namespace: Some("work".to_string()),
            max_examples: usize::MAX,
            val_ratio: 0.1,
            include_abstention_negatives: true,
            output_dir: None,
        };
        let huge_rag = export_brain_dataset(&paths, &huge_cfg).unwrap();
        assert!(huge_rag.train_examples + huge_rag.val_examples > 0);

        let huge_mcp =
            export_mcp_tool_calling_dataset(&paths, Some("work"), usize::MAX, None).unwrap();
        assert!(huge_mcp.train_examples + huge_mcp.val_examples > 0);
    }

    #[test]
    fn test_output_path_traversal_and_nul_byte_rejection() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let bad_paths = [
            "../escape",
            "nested/../../escape",
            "nested\\..\\escape",
            "/tmp/valid\0evil",
            "bad\ndir",
            "bad\rdir",
        ];

        for bad in bad_paths {
            let cfg = BrainDatasetExportConfig {
                format: BrainDatasetFormat::RagSft,
                output_dir: Some(bad.to_string()),
                ..BrainDatasetExportConfig::default()
            };
            assert!(
                export_brain_dataset(&paths, &cfg).is_err(),
                "export_brain_dataset should reject unsafe output_dir `{bad:?}`"
            );
            assert!(
                export_mcp_tool_calling_dataset(&paths, None, 10, Some(Path::new(bad))).is_err(),
                "export_mcp_tool_calling_dataset should reject unsafe out_dir `{bad:?}`"
            );
        }

        // Suite and bundle exports also reject traversal in the base exports directory.
        let mut traversal_paths = StorePaths::from_root(dir.path().to_path_buf());
        traversal_paths.exports = dir.path().join("../escaped_exports");
        assert!(export_all_brain_datasets(&traversal_paths, None, 10).is_err());
        assert!(export_full_second_brain_suite(&traversal_paths, None, 10).is_err());
    }

    #[test]
    fn test_thai_quotes_nul_and_crlf_produce_valid_single_line_jsonl() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let tricky_chunks = vec![
            sample_chunk(
                "tc1",
                "td1",
                "คู่มือ \"โรงงานปัญญา\"\0\r\nภาษาไทย",
                "การตัดคำ\r\nและสระลอย",
                "work",
                "บรรทัดแรก: กี้ข้าว \"อ้างอิง\"\0\r\nบรรทัดสอง: C:\\Users\\demo\\notes.md\rบรรทัดสาม\u{2028}แยกบรรทัด\u{2029}แยกย่อหน้า",
                &["thai", "utf8"],
            ),
            sample_chunk(
                "tc2",
                "td2",
                "Rust \"Atomic\" Storage\0",
                "Line\r\nBreaks",
                "work",
                "Always escape \"quotes\", backslashes \\\\, CRLF\r\nand NUL\0 before writing JSONL lines for สวัสดีครับโรงงานปัญญา.",
                &["rust", "jsonl"],
            ),
            sample_chunk(
                "tc3",
                "td3",
                "MLX \"LoRA\" Notes",
                "Unified\rMemory",
                "work",
                "ตั้งค่า rank=16 และ \"batch_size=4\"\r\nสำหรับเครื่อง Apple Silicon\0 พร้อมทดสอบสระลอย กี้ข้าว",
                &["mlx", "thai"],
            ),
            sample_chunk(
                "tc4",
                "td4",
                "GraphRAG \"Bilingual\" Spec",
                "Community\r\nSummaries",
                "work",
                "สรุปคลัสเตอร์ \"GraphRAG\"\r\nเชื่อมเอนทิตีภาษาไทยและอังกฤษ\0 อย่างปลอดภัยโดยไม่ทำลาย UTF-8",
                &["graphrag"],
            ),
        ];

        let mut tricky_graph = sample_graph();
        tricky_graph.entities[0].source_doc_ids = vec!["td1".to_string()];
        tricky_graph.entities[0].source_chunk_ids = vec!["tc1".to_string()];
        tricky_graph.entities[1].source_doc_ids = vec!["td2".to_string()];
        tricky_graph.entities[1].source_chunk_ids = vec!["tc2".to_string()];
        tricky_graph.entities[2].source_doc_ids = vec!["td4".to_string()];
        tricky_graph.entities[2].source_chunk_ids = vec!["tc4".to_string()];
        tricky_graph.edges[0].source_chunk_ids = vec!["tc1".to_string()];
        tricky_graph.edges[1].source_chunk_ids = vec!["tc4".to_string()];
        tricky_graph.claims[0].source_chunk_id = "tc1".to_string();
        tricky_graph.entities[0].name = "PanyaForge \"โรงงานปัญญา\"".to_string();
        tricky_graph.entities[0].description =
            "ระบบ \"Second Brain\"\0\r\nรองรับภาษาไทย กี้ข้าว\u{2028}และ JSONL".to_string();
        tricky_graph.edges[0].evidence =
            vec!["หลักฐาน \"BM25\"\0\r\nเชื่อมโยงกับตารางดัชนี".to_string()];
        tricky_graph.claims[0].object_text = "ชุดข้อมูล \"JSONL\"\r\nหนึ่งบรรทัดต่อหนึ่งรายการ\0".to_string();
        tricky_graph.communities[0].summary_en =
            "Bilingual \"GraphRAG\"\r\ncluster with NUL\0 and line sep\u{2028}.".to_string();
        tricky_graph.communities[0].summary_th =
            "สรุป \"ภาษาไทย\"\r\nกี้ข้าว สวัสดีครับโรงงานปัญญา\0".to_string();

        let mut tricky_memories = sample_memories();
        tricky_memories[0].title = "กฎ \"JSONL\"\0\r\nภาษาไทย".to_string();
        tricky_memories[0].content =
            "ห้ามมี newline ดิบหรือ NUL\0 ในไฟล์ JSONL\r\nและต้องรองรับ \"กี้ข้าว\" เสมอ\u{2029}".to_string();
        tricky_memories[1].content =
            "Preserve \"quotes\" and CRLF\r\ninside escaped JSON strings\0 cleanly.".to_string();

        write_jsonl_items(&crate::brain::ingest::chunks_file(&paths), &tricky_chunks);
        crate::graphrag::graph::save_graph(&paths, &tricky_graph).unwrap();
        write_jsonl_items(
            &crate::brain::memory::memories_file(&paths),
            &tricky_memories,
        );

        let report =
            export_full_second_brain_suite(&paths, Some("work".to_string()), 50).unwrap();
        assert_eq!(report.formats_exported, 6);

        let mut saw_thai_anywhere = false;
        for res in &report.results {
            for (path, expected_count) in [
                (&res.train_path, res.train_examples),
                (&res.val_path, res.val_examples),
            ] {
                let raw = fs::read_to_string(path).unwrap();
                assert!(
                    !raw.contains('\r'),
                    "raw JSONL {path} must not contain raw CR"
                );
                assert!(
                    !raw.contains('\0'),
                    "raw JSONL {path} must not contain raw NUL"
                );
                assert!(
                    !raw.contains('\u{2028}') && !raw.contains('\u{2029}'),
                    "raw JSONL {path} must escape Unicode line/paragraph separators"
                );

                let lines: Vec<&str> = raw.split('\n').filter(|l| !l.is_empty()).collect();
                assert_eq!(
                    lines.len(),
                    expected_count,
                    "JSONL line count must match exported record count in {path} (no unescaped newlines)"
                );

                for line in lines {
                    let parsed: Value = serde_json::from_str(line)
                        .expect("each JSONL line must be valid single-line JSON");
                    assert!(parsed.is_object());
                    assert_value_strings_clean(&parsed);
                    if line.chars().any(is_thai_char) {
                        saw_thai_anywhere = true;
                    }
                    if res.recommended_paradigm == "tool_calling" {
                        let msgs = parsed["messages"].as_array().unwrap();
                        let args_val: Value = serde_json::from_str(
                            msgs[2]["tool_calls"][0]["function"]["arguments"]
                                .as_str()
                                .unwrap(),
                        )
                        .expect("tool arguments must parse as valid JSON");
                        assert!(args_val.is_object());
                        assert_value_strings_clean(&args_val);

                        let tool_out_val: Value =
                            serde_json::from_str(msgs[3]["content"].as_str().unwrap())
                                .expect("tool result must parse as valid JSON");
                        assert!(tool_out_val.is_object());
                        assert_value_strings_clean(&tool_out_val);
                    }
                }
            }
        }
        assert!(
            saw_thai_anywhere,
            "expected Thai UTF-8 text to be preserved across exported JSONL datasets"
        );
    }

    #[test]
    fn test_export_brain_dataset_scoped_enforces_namespace_isolation() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        write_jsonl_items(
            &crate::brain::ingest::chunks_file(&paths),
            &sample_chunks_corpus(),
        );
        write_jsonl_items(
            &crate::brain::memory::memories_file(&paths),
            &sample_memories(),
        );

        let base_cfg = BrainDatasetExportConfig {
            format: BrainDatasetFormat::RagSft,
            namespace: None,
            max_examples: 50,
            val_ratio: 0.2,
            include_abstention_negatives: false,
            output_dir: None,
        };

        // 1. Empty or whitespace-only allowed_scopes must fail closed.
        let empty_scopes: &[String] = &[];
        assert!(export_brain_dataset_scoped(&paths, &base_cfg, Some(empty_scopes)).is_err());

        let blank_scopes = ["   ".to_string(), "".to_string()];
        assert!(
            export_brain_dataset_scoped(&paths, &base_cfg, Some(blank_scopes.as_slice())).is_err()
        );

        // 2. Explicit cross-scope or wildcard namespace must be rejected.
        let work_scopes = ["work".to_string()];
        let personal_cfg = BrainDatasetExportConfig {
            namespace: Some("personal".to_string()),
            ..base_cfg.clone()
        };
        assert!(
            export_brain_dataset_scoped(&paths, &personal_cfg, Some(work_scopes.as_slice()))
                .is_err()
        );

        let wildcard_cfg = BrainDatasetExportConfig {
            namespace: Some("*".to_string()),
            ..base_cfg.clone()
        };
        assert!(
            export_brain_dataset_scoped(&paths, &wildcard_cfg, Some(work_scopes.as_slice()))
                .is_err()
        );

        // 3. Multi-scope token with namespace = None refuses unbounded cross-scope export.
        let multi_scopes = ["work".to_string(), "personal".to_string()];
        assert!(
            export_brain_dataset_scoped(&paths, &base_cfg, Some(multi_scopes.as_slice())).is_err()
        );

        // 4. Single-scope token with namespace = None defaults to scopes[0] and isolates data.
        let single_res =
            export_brain_dataset_scoped(&paths, &base_cfg, Some(work_scopes.as_slice())).unwrap();
        assert!(single_res.train_examples + single_res.val_examples > 0);
        let mut single_rows = read_jsonl_values(&single_res.train_path);
        single_rows.extend(read_jsonl_values(&single_res.val_path));
        for row in &single_rows {
            assert_eq!(row["namespace"].as_str(), Some("work"));
            let serialized = serde_json::to_string(row).unwrap();
            assert!(
                !serialized.contains("Sweet basil"),
                "unauthorized 'personal' namespace content leaked into scoped export"
            );
        }

        // 5. Multi-scope token succeeds when an explicit permitted namespace is chosen (case-insensitive).
        let explicit_work_cfg = BrainDatasetExportConfig {
            namespace: Some("WORK".to_string()),
            ..base_cfg.clone()
        };
        let multi_res = export_brain_dataset_scoped(
            &paths,
            &explicit_work_cfg,
            Some(multi_scopes.as_slice()),
        )
        .unwrap();
        assert!(multi_res.train_examples + multi_res.val_examples > 0);
        let mut multi_rows = read_jsonl_values(&multi_res.train_path);
        multi_rows.extend(read_jsonl_values(&multi_res.val_path));
        for row in &multi_rows {
            assert_eq!(row["namespace"].as_str(), Some("work"));
            let serialized = serde_json::to_string(row).unwrap();
            assert!(!serialized.contains("Sweet basil"));
        }

        // 6. None allowed_scopes delegates directly to unscoped export_brain_dataset.
        let unscoped_res = export_brain_dataset_scoped(&paths, &base_cfg, None).unwrap();
        let mut unscoped_rows = read_jsonl_values(&unscoped_res.train_path);
        unscoped_rows.extend(read_jsonl_values(&unscoped_res.val_path));
        assert!(
            unscoped_rows
                .iter()
                .any(|row| row["namespace"].as_str() == Some("personal")),
            "unscoped export should include chunks from all namespaces"
        );
    }

    #[test]
    fn test_export_full_second_brain_suite_manifest_includes_license_governance() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        write_jsonl_items(
            &crate::brain::ingest::chunks_file(&paths),
            &sample_chunks_corpus(),
        );
        crate::graphrag::graph::save_graph(&paths, &sample_graph()).unwrap();
        write_jsonl_items(
            &crate::brain::memory::memories_file(&paths),
            &sample_memories(),
        );

        let report =
            export_full_second_brain_suite(&paths, Some("work".to_string()), 50).unwrap();
        let manifest_raw = fs::read_to_string(&report.manifest_path).unwrap();
        let manifest_val: Value = serde_json::from_str(&manifest_raw).unwrap();

        assert_eq!(
            manifest_val["license_governance"],
            json!({
                "origin": "local_second_brain",
                "distillation_taint_risk": false,
                "pii_redaction_applied": true,
            })
        );

        // Existing manifest keys remain intact and FullSecondBrainSuiteReport still deserializes.
        assert_eq!(
            manifest_val["formats_exported"].as_u64(),
            Some(report.formats_exported as u64)
        );
        assert_eq!(
            manifest_val["total_train_examples"].as_u64(),
            Some(report.total_train_examples as u64)
        );
        assert_eq!(
            manifest_val["total_val_examples"].as_u64(),
            Some(report.total_val_examples as u64)
        );
        assert_eq!(
            manifest_val["manifest_path"].as_str(),
            Some(report.manifest_path.as_str())
        );
        assert!(manifest_val["results"].is_array());

        let persisted: FullSecondBrainSuiteReport = serde_json::from_str(&manifest_raw).unwrap();
        assert_eq!(persisted.formats_exported, report.formats_exported);
        assert_eq!(persisted.total_train_examples, report.total_train_examples);
        assert_eq!(persisted.total_val_examples, report.total_val_examples);

        // Empty store manifest also carries the license_governance block.
        let empty_dir = tempdir().unwrap();
        let empty_paths = StorePaths::from_root(empty_dir.path().to_path_buf());
        let empty_report = export_full_second_brain_suite(&empty_paths, None, 25).unwrap();
        let empty_manifest: Value =
            serde_json::from_str(&fs::read_to_string(&empty_report.manifest_path).unwrap())
                .unwrap();
        assert_eq!(
            empty_manifest["license_governance"],
            json!({
                "origin": "local_second_brain",
                "distillation_taint_risk": false,
                "pii_redaction_applied": true,
            })
        );
    }

    #[test]
    fn test_synthesize_decision_lineage_sft_en_and_thai_valid_chatml() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let old_en = crate::brain::memory::remember(
            &paths,
            crate::brain::types::RememberRequest {
                title: Some("JSON Graph Snapshot Store".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                content: "Decided to store graph snapshots in plain JSON files instead of PostgreSQL because local offline startup needed zero external services in src/graphrag/graph.rs.".to_string(),
                source_ref: Some("src/graphrag/graph.rs".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        crate::brain::memory::remember(
            &paths,
            crate::brain::types::RememberRequest {
                title: Some("Atomic Write Snapshot Engine".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                content: concat!("Decided to use atomic temp-file writes instead of direct overwrites because partial writes corrupted snapshots in src/bridge/datasets.rs (never leak sk-", "decisionlineage1234567890abcdef).").to_string(),
                source_ref: Some("src/bridge/datasets.rs".to_string()),
                supersedes: Some(old_en.id),
                ..Default::default()
            },
        )
        .unwrap();

        crate::brain::memory::remember(
            &paths,
            crate::brain::types::RememberRequest {
                title: Some("สถาปัตยกรรมระบบตัดคำภาษาไทย".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                content: "ตัดสินใจใช้ตัวตัดคำภาษาไทยแบบ Pure Rust แทนที่จะใช้บริการ Python เพราะลดความหน่วงและทำงานออฟไลน์ได้ในไฟล์ src/rag/tokenizer.rs".to_string(),
                source_ref: Some("src/rag/tokenizer.rs".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        let records = synthesize_decision_lineage_sft(&paths, 50, None).unwrap();
        assert!(
            records.len() >= 2,
            "expected English and Thai decision-lineage ChatML records, got {}",
            records.len()
        );

        let pp_cfg = PostprocessConfig {
            paradigm: FinetuneParadigm::SftChatml,
            ..PostprocessConfig::default()
        };

        let mut saw_en = false;
        let mut saw_th = false;
        let mut saw_superseded = false;

        for rec in &records {
            assert_value_strings_clean(rec);
            assert!(
                validate_and_repair_record(rec.clone(), &pp_cfg)
                    .record
                    .is_some(),
                "synthesized decision-lineage record must pass SftChatml validation: {rec}"
            );
            assert_eq!(
                rec["source"].as_str(),
                Some("brain_decision_lineage_sft")
            );

            let serialized = serde_json::to_string(rec).unwrap();
            assert!(
                !serialized.contains(concat!("sk-", "decisionlineage1234567890abcdef")),
                "raw secret must be redacted from decision-lineage SFT output"
            );

            let msgs = rec["messages"].as_array().unwrap();
            assert_eq!(msgs.len(), 3);
            assert_eq!(msgs[0]["role"].as_str(), Some("system"));
            assert_eq!(msgs[1]["role"].as_str(), Some("user"));
            assert_eq!(msgs[2]["role"].as_str(), Some("assistant"));

            let system = msgs[0]["content"].as_str().unwrap();
            let user = msgs[1]["content"].as_str().unwrap();
            let assistant = msgs[2]["content"].as_str().unwrap();
            assert!(!system.trim().is_empty());
            assert!(!user.trim().is_empty());
            assert!(!assistant.trim().is_empty());

            match rec["language"].as_str() {
                Some("en") => {
                    assert!(assistant.contains("Decision:"));
                    assert!(assistant.contains("Status:"));
                    saw_en = true;
                }
                Some("th") => {
                    assert!(system.chars().any(is_thai_char));
                    assert!(user.chars().any(is_thai_char));
                    assert!(assistant.contains("สรุปการตัดสินใจ:"));
                    assert!(assistant.contains("สถานะ:"));
                    saw_th = true;
                }
                other => panic!("unexpected language metadata: {other:?}"),
            }

            if rec["status"].as_str() == Some("superseded") {
                assert!(
                    assistant.contains("Superseded") || assistant.contains("ถูกแทนที่แล้ว"),
                    "superseded record must state its superseded status in assistant content"
                );
                saw_superseded = true;
            }
        }

        assert!(saw_en, "expected at least one English decision ChatML record");
        assert!(saw_th, "expected at least one Thai decision ChatML record");
        assert!(
            saw_superseded,
            "expected superseded decision record in causal lineage output"
        );
        assert!(
            synthesize_decision_lineage_sft(&paths, 0, None)
                .unwrap()
                .is_empty(),
            "max_examples=0 should yield zero records"
        );
    }

    #[test]
    fn test_synthesize_decision_lineage_sft_enforces_guest_scope_isolation() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        crate::brain::memory::remember(
            &paths,
            crate::brain::types::RememberRequest {
                title: Some("Bounded Cache Eviction".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                content: "Decided to use a bounded LRU cache instead of an unbounded HashMap because memory grew during large ingest runs in src/rag/bm25.rs.".to_string(),
                source_ref: Some("src/rag/bm25.rs".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        crate::brain::memory::remember(
            &paths,
            crate::brain::types::RememberRequest {
                title: Some("Confidential Payroll Formula".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("secret".to_string()),
                content: "Decided to keep executive compensation formulas private instead of publishing internally because of strict NDA compliance.".to_string(),
                ..Default::default()
            },
        )
        .unwrap();

        let work_scopes = ["work".to_string()];
        let work_rows =
            synthesize_decision_lineage_sft(&paths, 50, Some(work_scopes.as_slice())).unwrap();
        assert!(
            !work_rows.is_empty(),
            "guest with 'work' scope should receive work decision-lineage records"
        );
        for row in &work_rows {
            assert!(
                row["scope"]
                    .as_str()
                    .is_some_and(|s| s.eq_ignore_ascii_case("work")),
                "unexpected scope leaked into guest export: {row}"
            );
            let serialized = serde_json::to_string(row).unwrap();
            assert!(
                !serialized.contains("Confidential Payroll Formula")
                    && !serialized.contains("executive compensation"),
                "unauthorized 'secret' decision leaked into 'work'-scoped SFT output"
            );
        }

        let empty_scopes: &[String] = &[];
        if let Ok(rows) = synthesize_decision_lineage_sft(&paths, 50, Some(empty_scopes)) {
            assert!(
                rows.is_empty(),
                "empty allowed_scopes must fail closed with zero records"
            );
        }

        let guest_scopes = ["guest-only".to_string()];
        if let Ok(rows) =
            synthesize_decision_lineage_sft(&paths, 50, Some(guest_scopes.as_slice()))
        {
            assert!(
                rows.is_empty(),
                "unrelated guest scope must not leak 'work' or 'secret' decisions"
            );
        }

        let all_rows = synthesize_decision_lineage_sft(&paths, 50, None).unwrap();
        assert!(
            all_rows.iter().any(|r| {
                r["scope"]
                    .as_str()
                    .is_some_and(|s| s.eq_ignore_ascii_case("work"))
            }),
            "unscoped synthesis should include 'work' decisions"
        );
        assert!(
            all_rows.iter().any(|r| {
                r["scope"]
                    .as_str()
                    .is_some_and(|s| s.eq_ignore_ascii_case("secret"))
            }),
            "unscoped synthesis should include 'secret' decisions"
        );
    }

    #[test]
    fn test_export_flywheel_datasets_and_suite_integration() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        write_jsonl_items(
            &crate::brain::ingest::chunks_file(&paths),
            &sample_chunks_corpus(),
        );

        crate::bridge::flywheel::log_retrieval_feedback(
            &paths,
            crate::bridge::flywheel::LogFeedbackRequest {
                kind: crate::bridge::flywheel::FeedbackKind::UserCorrection,
                query: "How are state files persisted atomically in PanyaForge?".to_string(),
                namespace: Some("work".to_string()),
                expected_answer: Some(
                    "State files are persisted with atomic_write using a unique temporary file in the same directory followed by rename."
                        .to_string(),
                ),
                correct_chunk_ids: vec!["c1".to_string()],
                wrong_chunk_ids: vec!["c2".to_string()],
                bad_answer: Some(
                    "State files are appended directly to disk without temporary files."
                        .to_string(),
                ),
                top_score: Some(0.42),
                agent_id: Some("test-agent".to_string()),
                note: Some("User corrected atomic write behavior".to_string()),
            },
        )
        .unwrap();

        crate::bridge::flywheel::log_retrieval_feedback(
            &paths,
            crate::bridge::flywheel::LogFeedbackRequest {
                kind: crate::bridge::flywheel::FeedbackKind::WrongCitation,
                query: "What LoRA hyperparameters are recommended for MLX fine-tuning?".to_string(),
                namespace: Some("work".to_string()),
                expected_answer: Some(
                    "Use rank 16, batch size 4, and cosine learning rate decay on 32GB unified memory."
                        .to_string(),
                ),
                correct_chunk_ids: vec!["c4".to_string()],
                wrong_chunk_ids: vec!["c5".to_string()],
                bad_answer: Some(
                    "Use a 1:16 pour over ratio at 92 degrees Celsius.".to_string(),
                ),
                top_score: Some(0.35),
                agent_id: Some("test-agent".to_string()),
                note: Some("Cited coffee chunk instead of MLX chunk".to_string()),
            },
        )
        .unwrap();

        crate::bridge::flywheel::log_retrieval_feedback(
            &paths,
            crate::bridge::flywheel::LogFeedbackRequest {
                kind: crate::bridge::flywheel::FeedbackKind::PositiveSignal,
                query: "How does the GraphRAG pipeline summarize entity clusters?".to_string(),
                namespace: Some("work".to_string()),
                expected_answer: Some(
                    "GraphRAG clusters co-occurring entities into communities and synthesizes bilingual summaries for global queries."
                        .to_string(),
                ),
                correct_chunk_ids: vec!["c6".to_string()],
                wrong_chunk_ids: Vec::new(),
                bad_answer: None,
                top_score: Some(0.92),
                agent_id: Some("test-agent".to_string()),
                note: Some("Confirmed grounded retrieval".to_string()),
            },
        )
        .unwrap();

        let mined = export_flywheel_datasets(&paths, Some("work")).unwrap();
        assert_eq!(mined.feedback_scanned, 3);
        assert!(
            !mined.triplets.is_empty(),
            "expected hard-negative triplets from feedback with correct and wrong chunk IDs"
        );
        assert!(
            !mined.dpo_pairs.is_empty(),
            "expected DPO pairs from user correction feedback"
        );
        assert!(
            !mined.sft_samples.is_empty(),
            "expected retrieval SFT samples from logged feedback"
        );
        assert!(
            !mined.written_files.is_empty(),
            "export_flywheel_datasets should persist flywheel dataset files"
        );
        for file_path in &mined.written_files {
            assert!(
                Path::new(file_path).is_file(),
                "expected flywheel dataset file to exist: {file_path}"
            );
        }

        for run in 1..=3 {
            crate::brain::memory::remember(
                &paths,
                crate::brain::types::RememberRequest {
                    title: Some("Release Deployment Workflow".to_string()),
                    content: format!(
                        "1. Run cargo test across the workspace\n2. Build release binary\n3. Verify /health endpoint before cutover (run {run})."
                    ),
                    kind: Some(MemoryKind::Procedural),
                    namespace: Some("work".to_string()),
                    tags: vec!["deploy".to_string(), "release".to_string()],
                    pinned: true,
                    ..Default::default()
                },
            )
            .unwrap();
        }

        let suite =
            export_full_second_brain_suite(&paths, Some("work".to_string()), 50).unwrap();
        assert_eq!(suite.flywheel_triplets_count, mined.triplets.len());
        assert_eq!(suite.flywheel_dpo_pairs_count, mined.dpo_pairs.len());
        assert_eq!(suite.flywheel_sft_samples_count, mined.sft_samples.len());
        assert_eq!(
            suite.flywheel_written_files.len(),
            mined.written_files.len()
        );
        assert!(
            suite.workflow_skill_sft_count >= 1,
            "expected populated workflow suite to export workflow_skill_sft records"
        );
        let workflow_skill_path = paths.exports.join("workflow_skill_sft.jsonl");
        assert!(
            workflow_skill_path.is_file(),
            "expected workflow_skill_sft.jsonl to be written"
        );
        assert_eq!(
            read_jsonl_values(&workflow_skill_path.to_string_lossy()).len(),
            suite.workflow_skill_sft_count
        );

        let persisted: FullSecondBrainSuiteReport =
            serde_json::from_str(&fs::read_to_string(&suite.manifest_path).unwrap()).unwrap();
        assert_eq!(
            persisted.flywheel_triplets_count,
            suite.flywheel_triplets_count
        );
        assert_eq!(
            persisted.flywheel_dpo_pairs_count,
            suite.flywheel_dpo_pairs_count
        );
        assert_eq!(
            persisted.flywheel_sft_samples_count,
            suite.flywheel_sft_samples_count
        );
        assert_eq!(
            persisted.flywheel_written_files,
            suite.flywheel_written_files
        );
        assert_eq!(
            persisted.workflow_skill_sft_count,
            suite.workflow_skill_sft_count
        );

        // Backward compatibility: legacy manifests without flywheel_* or workflow_skill_sft_count fields still deserialize.
        let legacy_json = json!({
            "formats_exported": 0,
            "total_train_examples": 0,
            "total_val_examples": 0,
            "results": [],
            "manifest_path": "exports/second_brain_suite_manifest.json"
        });
        let legacy: FullSecondBrainSuiteReport = serde_json::from_value(legacy_json).unwrap();
        assert_eq!(legacy.flywheel_triplets_count, 0);
        assert_eq!(legacy.flywheel_dpo_pairs_count, 0);
        assert_eq!(legacy.flywheel_sft_samples_count, 0);
        assert!(legacy.flywheel_written_files.is_empty());
        assert_eq!(legacy.workflow_skill_sft_count, 0);
    }

    #[test]
    fn test_synthesize_workflow_skill_sft_empty_and_populated() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let empty = synthesize_workflow_skill_sft(&paths, None).unwrap();
        assert!(empty.is_empty());

        for run in 1..=3 {
            crate::brain::memory::remember(
                &paths,
                crate::brain::types::RememberRequest {
                    title: Some("Release Deployment Workflow".to_string()),
                    content: format!(
                        "1. Run cargo test across the workspace\n2. Build release binary\n3. Verify /health endpoint before cutover (run {run})."
                    ),
                    kind: Some(MemoryKind::Procedural),
                    namespace: Some("ops".to_string()),
                    tags: vec!["deploy".to_string(), "release".to_string()],
                    pinned: true,
                    ..Default::default()
                },
            )
            .unwrap();
        }

        for incident in 1..=3 {
            crate::brain::memory::remember(
                &paths,
                crate::brain::types::RememberRequest {
                    title: Some("Postgres Connection Pool Timeout".to_string()),
                    content: format!(
                        "Error: postgres connection pool timeout\nFix: set max_connections=32 and idle_timeout=30s (incident {incident})."
                    ),
                    kind: Some(MemoryKind::BugFix),
                    namespace: Some("ops".to_string()),
                    tags: vec!["postgres".to_string(), "timeout".to_string()],
                    ..Default::default()
                },
            )
            .unwrap();
        }

        let rows = synthesize_workflow_skill_sft(&paths, Some("ops")).unwrap();
        assert!(
            !rows.is_empty(),
            "expected synthesized workflow/error-fix SFT records from recurring memories"
        );

        for row in &rows {
            assert_eq!(
                row.get("track").and_then(Value::as_str),
                Some("workflow_skill_sft")
            );
            assert_eq!(row.get("namespace").and_then(Value::as_str), Some("ops"));

            let messages = row
                .get("messages")
                .and_then(Value::as_array)
                .expect("messages array");
            assert_eq!(messages.len(), 2);
            assert_eq!(messages[0].get("role").and_then(Value::as_str), Some("user"));
            assert_eq!(
                messages[1].get("role").and_then(Value::as_str),
                Some("assistant")
            );
            assert!(
                !messages[0]
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .trim()
                    .is_empty()
            );
            assert!(
                !messages[1]
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .trim()
                    .is_empty()
            );
        }

        let other = synthesize_workflow_skill_sft(&paths, Some("unpopulated-ns")).unwrap();
        assert!(other.is_empty());

        let redacted =
            redact_workflow_text(concat!("Use token sk-", "1234567890abcdefghijklmnop when deploying"));
        assert!(!redacted.contains(concat!("sk-", "1234567890abcdefghijklmnop")));
        assert!(redacted.contains("[REDACTED]"));
    }

    #[test]
    fn test_scoped_graph_mcp_and_suite_isolate_namespaces_and_zero_cap() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let mut chunks = sample_chunks_corpus();
        chunks.push(sample_chunk(
            "c_secret",
            "d_secret",
            "Secret Payroll Vault",
            "Executive Payroll",
            "secret",
            "Confidential payroll vault token phrase ZEBRA_SECRET_CHUNK_TEXT.",
            &["secret"],
        ));
        write_jsonl_items(&crate::brain::ingest::chunks_file(&paths), &chunks);

        let mut graph = sample_graph();
        // Add an unattributed (empty namespaces) entity that must fail closed when scoped.
        let orphan_entity = GraphEntity {
            id: "e_orphan".to_string(),
            name: "OrphanSecretEntity".to_string(),
            canonical_key: "orphansecretentity".to_string(),
            entity_type: EntityType::Concept,
            aliases: vec![],
            description: "Entity missing namespace metadata".to_string(),
            namespaces: Vec::new(),
            source_doc_ids: vec!["d_secret".to_string()],
            source_chunk_ids: vec!["c_secret".to_string()],
            mention_count: 2,
            degree: 1,
            pagerank: 0.2,
            community_id: Some(0),
            first_seen: "2026-12-26T00:00:00Z".to_string(),
            last_seen: "2026-12-26T00:00:00Z".to_string(),
        };
        assert!(
            !entity_matches_namespace(&orphan_entity, Some("work")),
            "empty entity.namespaces must fail closed when scoped"
        );
        assert!(entity_matches_namespace(&orphan_entity, None));

        // Add a foreign-namespace entity and taint community 0 + edge 0 with cross-namespace provenance.
        let secret_entity = GraphEntity {
            id: "e_secret".to_string(),
            name: "PayrollVaultSecret".to_string(),
            canonical_key: "payrollvaultsecret".to_string(),
            entity_type: EntityType::Project,
            aliases: vec!["SecretVault".to_string()],
            description: "Private executive payroll ledger".to_string(),
            namespaces: vec!["secret".to_string()],
            source_doc_ids: vec!["d_secret".to_string()],
            source_chunk_ids: vec!["c_secret".to_string()],
            mention_count: 5,
            degree: 1,
            pagerank: 0.5,
            community_id: Some(0),
            first_seen: "2026-12-26T00:00:00Z".to_string(),
            last_seen: "2026-12-26T00:00:00Z".to_string(),
        };
        graph.entities.push(orphan_entity);
        graph.entities.push(secret_entity);
        graph.edges[0].evidence.clear();
        graph.edges[0].source_chunk_ids = vec!["c_secret".to_string(), "c1".to_string()];
        graph.communities[0].entity_ids.push("e_secret".to_string());
        graph.communities[0]
            .top_entities
            .push("PayrollVaultSecret".to_string());
        graph.communities[0]
            .key_findings
            .push("PayrollVaultSecret holds confidential payroll records.".to_string());
        graph.communities[0].summary_en =
            "Combines PanyaForge with PayrollVaultSecret ledger.".to_string();
        crate::graphrag::graph::save_graph(&paths, &graph).unwrap();

        // Add feedback & workflow memories in `secret` that must NOT leak into `work` suite export.
        crate::bridge::flywheel::log_retrieval_feedback(
            &paths,
            crate::bridge::flywheel::LogFeedbackRequest {
                kind: crate::bridge::flywheel::FeedbackKind::UserCorrection,
                query: "Where is PayrollVaultSecret stored?".to_string(),
                namespace: Some("secret".to_string()),
                expected_answer: Some("In ZEBRA_SECRET_CHUNK_TEXT.".to_string()),
                correct_chunk_ids: vec!["c_secret".to_string()],
                wrong_chunk_ids: vec![],
                bad_answer: Some("Public wiki.".to_string()),
                top_score: Some(0.2),
                agent_id: None,
                note: None,
            },
        )
        .unwrap();
        for run in 1..=3 {
            crate::brain::memory::remember(
                &paths,
                crate::brain::types::RememberRequest {
                    title: Some("Secret Payroll Cutover".to_string()),
                    content: format!(
                        "1. Unlock PayrollVaultSecret\n2. Run secret payroll export (run {run})."
                    ),
                    kind: Some(MemoryKind::Procedural),
                    namespace: Some("secret".to_string()),
                    tags: vec!["payroll".to_string()],
                    pinned: true,
                    ..Default::default()
                },
            )
            .unwrap();
        }

        // 1. Scoped GraphSft export must exclude secret entities, secret chunk evidence, and secret community text.
        let work_scopes = vec!["work".to_string()];
        let graph_cfg = BrainDatasetExportConfig {
            format: BrainDatasetFormat::GraphSft,
            namespace: Some("work".to_string()),
            max_examples: 50,
            val_ratio: 0.2,
            include_abstention_negatives: false,
            output_dir: None,
        };
        let graph_res =
            export_brain_dataset_scoped(&paths, &graph_cfg, Some(work_scopes.as_slice())).unwrap();
        assert!(graph_res.train_examples + graph_res.val_examples > 0);
        let graph_dump = format!(
            "{}\n{}",
            fs::read_to_string(&graph_res.train_path).unwrap(),
            fs::read_to_string(&graph_res.val_path).unwrap()
        );
        for forbidden in [
            "PayrollVaultSecret",
            "OrphanSecretEntity",
            "ZEBRA_SECRET_CHUNK_TEXT",
        ] {
            assert!(
                !graph_dump.contains(forbidden),
                "scoped GraphSft leaked `{forbidden}`"
            );
        }

        // 2. Scoped MCP tool_calling export must also isolate graph/chunks/communities.
        let mcp_res = export_mcp_tool_calling_dataset(&paths, Some("work"), 50, None).unwrap();
        let mcp_dump = format!(
            "{}\n{}",
            fs::read_to_string(&mcp_res.train_path).unwrap(),
            fs::read_to_string(&mcp_res.val_path).unwrap()
        );
        for forbidden in [
            "PayrollVaultSecret",
            "OrphanSecretEntity",
            "ZEBRA_SECRET_CHUNK_TEXT",
        ] {
            assert!(
                !mcp_dump.contains(forbidden),
                "scoped MCP export leaked `{forbidden}`"
            );
        }

        // 3. Full suite scoped to `work` must not pull `secret` flywheel or workflow_skill_sft tracks.
        let work_suite =
            export_full_second_brain_suite(&paths, Some("work".to_string()), 50).unwrap();
        assert_eq!(work_suite.flywheel_triplets_count, 0);
        assert_eq!(work_suite.flywheel_dpo_pairs_count, 0);
        assert_eq!(work_suite.flywheel_sft_samples_count, 0);
        assert_eq!(work_suite.workflow_skill_sft_count, 0);

        // 4. Full suite with max_examples == 0 must skip both flywheel and workflow tracks even in `secret`.
        let zero_dir = tempdir().unwrap();
        let zero_paths = StorePaths::from_root(zero_dir.path().to_path_buf());
        zero_paths.ensure_dirs().unwrap();
        write_jsonl_items(&crate::brain::ingest::chunks_file(&zero_paths), &chunks);
        crate::bridge::flywheel::log_retrieval_feedback(
            &zero_paths,
            crate::bridge::flywheel::LogFeedbackRequest {
                kind: crate::bridge::flywheel::FeedbackKind::UserCorrection,
                query: "Where is PayrollVaultSecret stored?".to_string(),
                namespace: Some("secret".to_string()),
                expected_answer: Some("In vault.".to_string()),
                correct_chunk_ids: vec!["c_secret".to_string()],
                wrong_chunk_ids: vec![],
                bad_answer: Some("Public wiki.".to_string()),
                top_score: Some(0.2),
                agent_id: None,
                note: None,
            },
        )
        .unwrap();
        for run in 1..=3 {
            crate::brain::memory::remember(
                &zero_paths,
                crate::brain::types::RememberRequest {
                    title: Some("Secret Payroll Cutover".to_string()),
                    content: format!(
                        "1. Unlock vault\n2. Run secret payroll export (run {run})."
                    ),
                    kind: Some(MemoryKind::Procedural),
                    namespace: Some("secret".to_string()),
                    tags: vec!["payroll".to_string()],
                    pinned: true,
                    ..Default::default()
                },
            )
            .unwrap();
        }
        let zero_suite =
            export_full_second_brain_suite(&zero_paths, Some("secret".to_string()), 0).unwrap();
        assert_eq!(zero_suite.formats_exported, 0);
        assert_eq!(zero_suite.flywheel_triplets_count, 0);
        assert_eq!(zero_suite.flywheel_dpo_pairs_count, 0);
        assert_eq!(zero_suite.flywheel_sft_samples_count, 0);
        assert!(zero_suite.flywheel_written_files.is_empty());
        assert_eq!(zero_suite.workflow_skill_sft_count, 0);
        assert!(!zero_paths.exports.join("workflow_skill_sft.jsonl").exists());
    }
}
