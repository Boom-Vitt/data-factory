use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use serde_json::json;
use std::fs;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::broadcast::error::RecvError;

use panyaforge::brand;
use panyaforge::cli_brain::{
    handle_corpus_command, run_brain_command, run_bridge_command, run_graph_command,
    run_rag_command, BrainCommand, BridgeCommand, CorpusCommand, GraphCommand, RagCommand,
};
use panyaforge::collect;
use panyaforge::config::{self, StorePaths};
use panyaforge::deploy::{self, runner::ServeManager};
use panyaforge::finetune;
use panyaforge::hardware;
use panyaforge::hf::{self, download::DownloadManager, local::list_local_models, HfClient};
use panyaforge::import;
use panyaforge::install;
use panyaforge::mcp;
use panyaforge::media;
use panyaforge::postprocess::{self, eval, modelcard};
use panyaforge::preprocess;
use panyaforge::profile;
use panyaforge::search;
use panyaforge::server;
use panyaforge::sync_readme;
use panyaforge::trainer::JobManager;
use panyaforge::types::{
    DeployConfig, DeployEngine, EvalSample, FinetuneBackend, FinetuneConfig, FinetuneMethod,
    FinetuneParadigm, HfDownloadRequest, HfDownloadStatus, HfDownloadTask, JobStatus,
    PostprocessConfig, PreprocessConfig, ProfileStats,
};
use panyaforge::ui;
use panyaforge::updater::UpdateManager;

#[derive(Parser, Debug)]
#[command(
    name = "panyaforge",
    version,
    about = "PanyaForge (ปัญญาฟอร์จ · โรงงานปัญญา) — Local-First Living AI Second Brain & Model Foundry (GraphRAG, MCP, Fine-Tuning & Serving)"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Args, Debug)]
struct PreprocessArgs {
    /// Disable exact-match deduplication
    #[arg(long)]
    no_dedup_exact: bool,
    /// Disable SimHash near-duplicate deduplication
    #[arg(long)]
    no_dedup_near: bool,
    /// Near-duplicate similarity threshold (0.0..=1.0)
    #[arg(long, default_value_t = 0.90)]
    near_threshold: f64,
    /// Disable PII scrubbing
    #[arg(long)]
    no_pii: bool,
    /// Disable Thai Unicode normalization
    #[arg(long)]
    no_thai_norm: bool,
    /// Language filter: all, th, en, mixed, code
    #[arg(long, default_value = "all")]
    lang: String,
    /// Minimum answer character count
    #[arg(long, default_value_t = 10)]
    min_chars: usize,
    /// Maximum combined prompt+answer character count
    #[arg(long, default_value_t = 32_000)]
    max_chars: usize,
    /// Minimum quality score (0.0..=1.0)
    #[arg(long, default_value_t = 0.25)]
    min_quality: f64,
    /// Maximum tokens per chunk (0 disables chunking)
    #[arg(long, default_value_t = 0)]
    chunk_tokens: usize,
    /// Train split ratio
    #[arg(long, default_value_t = 0.85)]
    train_ratio: f64,
    /// Validation split ratio
    #[arg(long, default_value_t = 0.10)]
    val_ratio: f64,
    /// Test split ratio
    #[arg(long, default_value_t = 0.05)]
    test_ratio: f64,
    /// Deterministic split seed
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Emit report as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct ExportArgs {
    /// Paradigm to export (sft_chatml, dpo, grpo, ..., or "all" for all 15)
    #[arg(long, default_value = "sft_chatml")]
    paradigm: String,
    /// Training backend (mlx, trl, unsloth, llama_factory, axolotl, torchtune, verl, deepspeed, ms_swift)
    #[arg(long, default_value = "mlx")]
    backend: String,
    /// Adaptation method (lora, qlora, dora, full)
    #[arg(long, default_value = "qlora")]
    method: String,
    /// Base model repository ID or local path
    #[arg(long, default_value = "mlx-community/Qwen2.5-7B-Instruct-4bit")]
    base_model: String,
    /// Training epochs
    #[arg(long, default_value_t = 3)]
    epochs: u32,
    /// Learning rate
    #[arg(long, default_value_t = 2e-4)]
    lr: f64,
    /// Per-device batch size
    #[arg(long, default_value_t = 2)]
    batch_size: u32,
    /// Maximum sequence length
    #[arg(long, default_value_t = 4096)]
    max_seq_len: u32,
    /// LoRA rank r
    #[arg(long, default_value_t = 16)]
    lora_r: u32,
    /// Emit export summary as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct FinetuneArgs {
    /// Fine-tuning paradigm
    #[arg(long, default_value = "sft_chatml")]
    paradigm: String,
    /// Adaptation method (lora, qlora, dora, full)
    #[arg(long, default_value = "qlora")]
    method: String,
    /// Training backend
    #[arg(long, default_value = "mlx")]
    backend: String,
    /// Base model repository ID or local path
    #[arg(long, default_value = "mlx-community/Qwen2.5-7B-Instruct-4bit")]
    base_model: String,
    /// Training epochs
    #[arg(long, default_value_t = 3)]
    epochs: u32,
    /// Learning rate
    #[arg(long, default_value_t = 2e-4)]
    lr: f64,
    /// Per-device batch size
    #[arg(long, default_value_t = 2)]
    batch_size: u32,
    /// Gradient accumulation steps
    #[arg(long, default_value_t = 4)]
    grad_accum: u32,
    /// Maximum sequence length
    #[arg(long, default_value_t = 4096)]
    max_seq_len: u32,
    /// LoRA rank r
    #[arg(long, default_value_t = 16)]
    lora_r: u32,
    /// Number of GPUs
    #[arg(long, default_value_t = 1)]
    num_gpus: u32,
    /// Validate setup and print resolved launch command without training
    #[arg(long)]
    dry_run: bool,
}

#[derive(Args, Debug)]
struct DeployArgs {
    /// Serving engine: vllm, sglang, tensorrt_llm, mlx, llama_cpp, ollama, exllama_v2, onnx_genai, openvino
    #[arg(long, default_value = "vllm")]
    engine: String,
    /// Model repo ID or local path
    #[arg(long, default_value = "Qwen/Qwen2.5-7B-Instruct")]
    model: String,
    /// Optional LoRA adapter path
    #[arg(long)]
    adapter: Option<String>,
    /// Served model name exposed on the OpenAI endpoint
    #[arg(long, default_value = "panyaforge-model")]
    name: String,
    /// Target hardware profile (auto, rtx_4090_24g, rtx_5090_32g, apple_silicon, rocm, cpu, ...)
    #[arg(long, default_value = "auto")]
    gpu_profile: String,
    /// Quantization format (auto, fp8, awq, gptq, q4_k_m, 4bit, exl2_4bpw, ...)
    #[arg(long, default_value = "auto")]
    quant: String,
    /// Listening port
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// Tensor parallel size
    #[arg(long, default_value_t = 1)]
    tp: u32,
    /// Maximum context length
    #[arg(long, default_value_t = 8192)]
    max_len: u32,
    /// Do not save generated deployment artifacts to disk
    #[arg(long)]
    no_save: bool,
    /// List all 9 multi-platform serving engines and recommendations for detected hardware
    #[arg(long)]
    list_engines: bool,
    /// Emit deployment plan as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct ServeModelArgs {
    /// Serving engine: vllm, sglang, tensorrt_llm, mlx, llama_cpp, ollama, exllama_v2, onnx_genai, openvino
    #[arg(long, default_value = "vllm")]
    engine: String,
    /// Model repo ID or local path
    #[arg(long, default_value = "Qwen/Qwen2.5-7B-Instruct")]
    model: String,
    /// Optional LoRA adapter path
    #[arg(long)]
    adapter: Option<String>,
    /// Listening port
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// Bind host (loopback by default unless PANYAFORGE_ALLOW_REMOTE_BIND=1)
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Quantization format
    #[arg(long, default_value = "auto")]
    quant: String,
    /// Target hardware profile
    #[arg(long, default_value = "auto")]
    gpu_profile: String,
    /// Print resolved command without starting the model server
    #[arg(long)]
    dry_run: bool,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Collect local AI coding agent transcripts into the store and refresh dashboard
    Collect {
        /// Override home directory used to discover agent transcripts
        #[arg(long, value_name = "DIR")]
        home: Option<PathBuf>,
    },

    /// Import ChatGPT, Claude.ai, ShareGPT, ChatML, Alpaca, or JSONL exports
    Import {
        /// Path to .zip, .json, or .jsonl export file
        #[arg(value_name = "FILE")]
        file: PathBuf,
    },

    /// Index image + ground-truth text manifests for Vision OCR fine-tuning
    Ocr {
        /// Folder containing OCR JSONL manifests and image files
        #[arg(value_name = "FOLDER")]
        folder: PathBuf,
    },

    /// Index audio + transcript datasets for Speech ASR fine-tuning
    Asr {
        /// Folder containing ASR manifests or audio + .txt sidecar pairs
        #[arg(value_name = "FOLDER")]
        folder: PathBuf,
    },

    /// Clean, normalize, redact, deduplicate, and split conversation pairs
    Preprocess(Box<PreprocessArgs>),

    /// Validate, repair, and deduplicate an exported JSONL training dataset
    Postprocess {
        /// Optional input JSONL file (auto-discovers train.jsonl when omitted)
        #[arg(value_name = "FILE")]
        file: Option<PathBuf>,
        /// Target paradigm schema (e.g. sft_chatml, dpo, grpo, router, vision_ocr)
        #[arg(long, default_value = "sft_chatml")]
        paradigm: String,
        /// Chat template profile: chatml, gemma, llama3, mistral, typhoon, deepseek
        #[arg(long, default_value = "chatml")]
        template: String,
        /// Maximum assistant output character length
        #[arg(long, default_value_t = 24_000)]
        max_output_chars: usize,
        /// Disable automatic record repair
        #[arg(long)]
        no_repair: bool,
        /// Balance class frequencies for classification paradigms (router, kto)
        #[arg(long)]
        balance_classes: bool,
        /// Emit report as JSON
        #[arg(long)]
        json: bool,
    },

    /// Evaluate Base vs Tuned model outputs from a JSON samples file
    Eval {
        /// Path to JSON file containing Vec<EvalSample>
        #[arg(value_name = "SAMPLES_JSON")]
        samples_json: PathBuf,
        /// Emit evaluation report as JSON
        #[arg(long)]
        json: bool,
    },

    /// Generate a HuggingFace-compatible bilingual Model Card (README.md)
    ModelCard {
        /// Model name or HuggingFace repo ID
        #[arg(long, default_value = "panyaforge/custom-model")]
        name: String,
        /// Base model identifier
        #[arg(long, default_value = "Qwen/Qwen2.5-7B-Instruct")]
        base: String,
        /// Fine-tuning paradigm used
        #[arg(long, default_value = "sft_chatml")]
        paradigm: String,
        /// Fine-tuning method (lora, qlora, dora, full)
        #[arg(long, default_value = "qlora")]
        method: String,
        /// Number of training rows (auto-detected from latest preprocess report if omitted)
        #[arg(long)]
        train_rows: Option<usize>,
        /// Optional output path (prints to stdout when omitted)
        #[arg(long, value_name = "FILE")]
        out: Option<PathBuf>,
    },

    /// Export training datasets, backend configs, and launch scripts
    Export(Box<ExportArgs>),

    /// Launch and stream a local fine-tuning job
    Finetune(Box<FinetuneArgs>),

    /// Generate multi-platform quantization, serving, and Docker deployment plans
    Deploy(Box<DeployArgs>),

    /// Start a local OpenAI-compatible model server via the serve bridge
    ServeModel(Box<ServeModelArgs>),

    /// Browse, search, inspect, and download HuggingFace Hub models
    Hf {
        #[command(subcommand)]
        command: HfCommands,
    },

    /// Full-text search across collected conversation sessions
    Search {
        /// Search query (supports Thai and English)
        query: String,
        /// Maximum number of hits to return
        #[arg(short = 'n', long, default_value_t = 20)]
        limit: usize,
        /// Filter by source agent (e.g. claude-code, codex, chatgpt)
        #[arg(long, value_name = "AGENT")]
        source: Option<String>,
    },

    /// Launch the interactive PanyaForge local web UI and HTTP/SSE API server
    Serve {
        /// HTTP server bind host (e.g. 127.0.0.1 for local-only, 0.0.0.0 for VPS/LAN)
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// HTTP server port
        #[arg(long, default_value_t = 7860)]
        port: u16,
        /// Do not open a browser window automatically
        #[arg(long)]
        no_open: bool,
    },

    /// Rebuild the static HTML dashboard and print its path
    Show {
        /// Do not open the static dashboard in a browser
        #[arg(long)]
        no_open: bool,
    },

    /// Living AI Second Brain memory vault, evolving skills & multi-source knowledge ingestion
    Brain {
        #[command(subcommand)]
        command: Box<BrainCommand>,
    },

    /// Pure-Rust Hybrid RAG indexing & BM25 + Vector + RRF + MMR retrieval
    Rag {
        #[command(subcommand)]
        command: Box<RagCommand>,
    },

    /// Pure-Rust Knowledge Graph & GraphRAG (Local, Global, Hybrid/DRIFT, Paths, Communities)
    Graph {
        #[command(subcommand)]
        command: Box<GraphCommand>,
    },

    /// Distill PanyaForge Brain & GraphRAG knowledge into Fine-Tuning datasets, RAGAS eval & benchmarks
    Bridge {
        #[command(subcommand)]
        command: Box<BridgeCommand>,
    },

    /// Inspect PanyaForge Thai/multilingual corpus catalog, zero-taint License Gate, and OCR tools
    Corpus {
        #[command(subcommand)]
        command: Box<CorpusCommand>,
    },

    /// Print copy-paste MCP connection snippets for 12 AI clients (Claude, Codex, Cursor, Windsurf, Antigravity, etc.)
    McpConfig {
        /// Optional client filter (e.g. cursor, claude, codex, windsurf, antigravity)
        #[arg(long)]
        client: Option<String>,
        /// Streamable HTTP MCP port for `panyaforge serve`
        #[arg(long, default_value_t = 7860)]
        port: u16,
        /// Emit all MCP configs as JSON
        #[arg(long)]
        json: bool,
    },

    /// Run PanyaForge as a JSON-RPC stdio MCP server
    Mcp,

    /// Connect PanyaForge MCP server to local AI clients (Claude Code, Codex, Gemini CLI, Claude Desktop)
    Install {
        /// Optional client name filters (e.g. claude, codex, gemini, desktop)
        #[arg(value_name = "CLIENT")]
        only: Vec<String>,
        /// Custom MCP server name tag (defaults to "panyaforge")
        #[arg(long)]
        tag: Option<String>,
        /// Also install into extended MCP clients (Cursor, Windsurf, Zed, OpenCode)
        #[arg(long)]
        all_clients: bool,
    },

    /// Inspect store paths, hardware, Python environments, backends, models, MCP clients, and dataset profile
    Doctor {
        /// Emit diagnostics as JSON
        #[arg(long)]
        json: bool,
    },

    /// Check for or install the latest PanyaForge GitHub Release (SHA-256 verified)
    Update {
        /// Only check if a newer release is available without replacing the binary
        #[arg(long)]
        check: bool,
        /// Emit version check or update result as JSON
        #[arg(long)]
        json: bool,
    },

    /// Synchronize README.md and README.en.md with live Pure Rust codebase facts
    SyncReadme {
        /// Check whether README.md and README.en.md are up to date without modifying files
        #[arg(long)]
        check: bool,
        /// Print introspected codebase facts as JSON and exit
        #[arg(long)]
        json: bool,
        /// Print concise repository status summary and exit
        #[arg(long)]
        status: bool,
        /// Repository root path (defaults to current repository root)
        #[arg(long, value_name = "PATH")]
        root: Option<PathBuf>,
    },
}

#[derive(Subcommand, Debug)]
enum HfCommands {
    /// List PanyaForge curated bilingual & multi-platform HuggingFace models
    Catalog {
        /// Emit curated catalog as JSON
        #[arg(long)]
        json: bool,
    },

    /// Search HuggingFace Hub models by keyword, organization, or tag
    Search {
        /// Search query (model name, org, or keyword)
        query: String,
        /// Maximum number of results (1..=50)
        #[arg(long, default_value_t = 15)]
        limit: usize,
        /// Optional HF pipeline/tag filter (e.g. text-generation, gguf, mlx)
        #[arg(long)]
        filter: Option<String>,
        /// Optional HuggingFace access token (falls back to HF_TOKEN env)
        #[arg(long)]
        token: Option<String>,
        /// Emit search results as JSON
        #[arg(long)]
        json: bool,
    },

    /// List files inside a HuggingFace model repository
    Files {
        /// Repository ID (e.g. Qwen/Qwen2.5-7B-Instruct)
        repo_id: String,
        /// Git branch, tag, or commit revision
        #[arg(long, default_value = "main")]
        revision: String,
        /// Optional HuggingFace access token (falls back to HF_TOKEN env)
        #[arg(long)]
        token: Option<String>,
        /// Emit file list as JSON
        #[arg(long)]
        json: bool,
    },

    /// Download a HuggingFace model repository with resumable progress bar
    Download {
        /// Repository ID (e.g. scb10x/typhoon2.1-gemma3-4b)
        repo_id: String,
        /// Git branch, tag, or commit revision
        #[arg(long, default_value = "main")]
        revision: String,
        /// Include file glob pattern(s) (repeatable, e.g. --pattern "*Q4_K_M*.gguf")
        #[arg(long = "pattern", value_name = "GLOB")]
        patterns: Vec<String>,
        /// Optional HuggingFace access token (falls back to HF_TOKEN env)
        #[arg(long)]
        token: Option<String>,
        /// Optional destination subdirectory name inside models/
        #[arg(long)]
        dest: Option<String>,
    },

    /// List local models discovered in PanyaForge, legacy MLX, and HuggingFace cache
    Local {
        /// Emit local model inventory as JSON
        #[arg(long)]
        json: bool,
    },

    /// Delete a PanyaForge-managed downloaded model from models/
    Delete {
        /// Local model directory name inside models/
        name: String,
        /// Confirm permanent deletion of the model directory
        #[arg(long)]
        yes: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let paths = StorePaths::resolve();

    let command = cli.command.unwrap_or(Commands::Serve {
        host: "127.0.0.1".to_string(),
        port: 7860,
        no_open: false,
    });

    match command {
        Commands::Collect { home } => cmd_collect(&paths, home.as_deref()),
        Commands::Import { file } => cmd_import(&paths, &file),
        Commands::Ocr { folder } => cmd_ocr(&paths, &folder),
        Commands::Asr { folder } => cmd_asr(&paths, &folder),
        Commands::Preprocess(args) => {
            let PreprocessArgs {
                no_dedup_exact,
                no_dedup_near,
                near_threshold,
                no_pii,
                no_thai_norm,
                lang,
                min_chars,
                max_chars,
                min_quality,
                chunk_tokens,
                train_ratio,
                val_ratio,
                test_ratio,
                seed,
                json,
            } = *args;
            let cfg = PreprocessConfig {
                dedup_exact: !no_dedup_exact,
                dedup_near: !no_dedup_near,
                near_threshold,
                min_chars,
                max_chars,
                min_quality_score: min_quality,
                normalize_thai: !no_thai_norm,
                scrub_pii: !no_pii,
                language_filter: lang,
                chunk_max_tokens: chunk_tokens,
                train_ratio,
                val_ratio,
                test_ratio,
                seed,
                ..PreprocessConfig::default()
            };
            cmd_preprocess(&paths, &cfg, json)
        }
        Commands::Postprocess {
            file,
            paradigm,
            template,
            max_output_chars,
            no_repair,
            balance_classes,
            json,
        } => {
            let cfg = PostprocessConfig {
                paradigm: parse_paradigm(&paradigm)?,
                chat_template: template,
                max_output_chars,
                balance_classes,
                repair_invalid: !no_repair,
                ..PostprocessConfig::default()
            };
            cmd_postprocess(&paths, file.as_deref(), &cfg, json)
        }
        Commands::Eval { samples_json, json } => cmd_eval(&paths, &samples_json, json),
        Commands::ModelCard {
            name,
            base,
            paradigm,
            method,
            train_rows,
            out,
        } => cmd_model_card(
            &paths,
            &name,
            &base,
            &paradigm,
            &method,
            train_rows,
            out.as_deref(),
        ),
        Commands::Export(args) => {
            let ExportArgs {
                paradigm,
                backend,
                method,
                base_model,
                epochs,
                lr,
                batch_size,
                max_seq_len,
                lora_r,
                json,
            } = *args;
            cmd_export(
                &paths,
                &paradigm,
                &backend,
                &method,
                base_model,
                epochs,
                lr,
                batch_size,
                max_seq_len,
                lora_r,
                json,
            )
        }
        Commands::Finetune(args) => {
            let FinetuneArgs {
                paradigm,
                method,
                backend,
                base_model,
                epochs,
                lr,
                batch_size,
                grad_accum,
                max_seq_len,
                lora_r,
                num_gpus,
                dry_run,
            } = *args;
            let method_enum = parse_method(&method)?;
            let cfg = FinetuneConfig {
                paradigm: parse_paradigm(&paradigm)?,
                method: method_enum,
                backend: parse_backend(&backend)?,
                base_model,
                epochs,
                learning_rate: lr,
                batch_size,
                grad_accum,
                max_seq_len,
                lora_r,
                lora_alpha: lora_r.saturating_mul(2),
                use_4bit: matches!(method_enum, FinetuneMethod::Qlora),
                num_gpus,
                dry_run,
                ..FinetuneConfig::default()
            };
            cmd_finetune(&paths, cfg).await
        }
        Commands::Deploy(args) => {
            let DeployArgs {
                engine,
                model,
                adapter,
                name,
                gpu_profile,
                quant,
                port,
                tp,
                max_len,
                no_save,
                list_engines,
                json,
            } = *args;
            if list_engines {
                cmd_deploy_list_engines(&paths, json)
            } else {
                let cfg = DeployConfig {
                    engine: parse_deploy_engine(&engine)?,
                    model_path: model,
                    adapter_path: adapter,
                    served_model_name: name,
                    quantization: quant,
                    port,
                    tensor_parallel: tp,
                    max_model_len: max_len,
                    gpu_profile,
                    ..DeployConfig::default()
                };
                cmd_deploy(&paths, &cfg, !no_save, json)
            }
        }
        Commands::ServeModel(args) => {
            let ServeModelArgs {
                engine,
                model,
                adapter,
                port,
                host,
                quant,
                gpu_profile,
                dry_run,
            } = *args;
            let cfg = DeployConfig {
                engine: parse_deploy_engine(&engine)?,
                model_path: model,
                adapter_path: adapter,
                host,
                port,
                quantization: quant,
                gpu_profile,
                ..DeployConfig::default()
            };
            cmd_serve_model(&paths, cfg, dry_run).await
        }
        Commands::Hf { command } => cmd_hf(&paths, command).await,
        Commands::Search {
            query,
            limit,
            source,
        } => cmd_search(&paths, &query, limit, source.as_deref()),
        Commands::Serve {
            host,
            port,
            no_open,
        } => cmd_serve(paths, &host, port, no_open).await,
        Commands::Show { no_open } => {
            paths.ensure_dirs()?;
            let open_browser = !no_open && !StorePaths::should_suppress_browser_open();
            let path = ui::show_dashboard(&paths, open_browser)?;
            println!("{}", display_path(&path));
            Ok(())
        }
        Commands::Brain { command } => run_brain_command(&paths, *command),
        Commands::Rag { command } => run_rag_command(&paths, *command).await,
        Commands::Graph { command } => run_graph_command(&paths, *command),
        Commands::Bridge { command } => run_bridge_command(&paths, *command),
        Commands::Corpus { command } => handle_corpus_command(&paths, *command),
        Commands::McpConfig { client, port, json } => cmd_mcp_config(client.as_deref(), port, json),
        Commands::Mcp => {
            paths.ensure_dirs()?;
            mcp::run_mcp_stdio(&paths, |open| ui::show_dashboard(&paths, open))
        }
        Commands::Install {
            only,
            tag,
            all_clients,
        } => {
            let lines = install::install_mcp(&only, None, None, None, tag.as_deref())?;
            let mut failed_lines: Vec<String> = Vec::new();
            for line in &lines {
                println!("{line}");
                if line.contains("failed:") {
                    failed_lines.push(line.clone());
                }
            }
            if all_clients {
                let home = dirs::home_dir()
                    .ok_or_else(|| anyhow!("failed to determine home directory"))?;
                let exe = std::env::current_exe()
                    .context("failed to determine current executable path")?;
                let results = install::install_extended_mcp_clients_with_options(
                    &home,
                    &exe,
                    &only,
                    tag.as_deref(),
                )?;
                for res in results {
                    let status = if res.installed { "ok" } else { "skipped" };
                    println!(
                        "[{status}] {} ({}): {}",
                        res.name,
                        res.config_path.display(),
                        res.message
                    );
                }
            }
            if !failed_lines.is_empty() {
                bail!(
                    "MCP installation failed for {} client(s): {}",
                    failed_lines.len(),
                    failed_lines.join("; ")
                );
            }
            Ok(())
        }
        Commands::Doctor { json } => cmd_doctor(&paths, json),
        Commands::Update { check, json } => cmd_update(check, json).await,
        Commands::SyncReadme {
            check,
            json,
            status,
            root,
        } => sync_readme::run_cli(check, json, status, root.as_deref()),
    }
}

// --- Command Handlers -------------------------------------------------------

fn cmd_mcp_config(client_filter: Option<&str>, port: u16, as_json: bool) -> Result<()> {
    let exe = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "panyaforge".to_string());
    let mut configs = install::generate_mcp_client_configs(&exe, port);
    if let Some(filter) = client_filter.map(str::trim).filter(|s| !s.is_empty()) {
        let needle = filter.to_ascii_lowercase();
        configs.retain(|c| {
            c.client_id.to_ascii_lowercase().contains(&needle)
                || c.name.to_ascii_lowercase().contains(&needle)
        });
    }
    if as_json {
        println!("{}", serde_json::to_string_pretty(&configs)?);
        return Ok(());
    }
    println!(
        "{} — Universal MCP Connection Snippets ({} clients | HTTP: http://127.0.0.1:{}/mcp)\n",
        brand::APP_NAME,
        configs.len(),
        port
    );
    for c in &configs {
        println!(
            "=== {} ({}) [{}] ===",
            c.name, c.client_id, c.config_path_hint
        );
        println!("{}\n", c.snippet);
    }
    Ok(())
}

fn cmd_collect(paths: &StorePaths, home: Option<&Path>) -> Result<()> {
    paths.ensure_dirs()?;
    let stats = collect::collect_all(paths, home)?;

    let mut total_found = 0usize;
    let mut total_updated = 0usize;
    let mut total_messages = 0usize;

    println!("{:<15} {:>8} {:>9} {:>10}", "SOURCE", "FOUND", "UPDATED", "MESSAGES");
    println!("{}", "-".repeat(46));
    for s in &stats {
        total_found += s.sessions_found;
        total_updated += s.sessions_updated;
        total_messages += s.messages_written;
        println!(
            "{:<15} {:>8} {:>9} {:>10}",
            brand::agent_display_name(&s.source),
            s.sessions_found,
            s.sessions_updated,
            s.messages_written
        );
    }
    println!("{}", "-".repeat(46));
    println!(
        "{:<15} {:>8} {:>9} {:>10}",
        "TOTAL", total_found, total_updated, total_messages
    );

    let prof = profile::compute_profile(paths)?;
    let dash = ui::write_static_dashboard(paths)?;
    println!(
        "Profile: {} sessions, {} messages, {} pairs (Thai: {}, tools: {})",
        prof.total_sessions, prof.total_messages, prof.total_pairs, prof.thai, prof.tool_turns
    );
    println!("Dashboard: {}", display_path(&dash));
    Ok(())
}

fn cmd_import(paths: &StorePaths, file: &Path) -> Result<()> {
    paths.ensure_dirs()?;
    let stats = import::import_export(paths, file)?;
    println!(
        "Imported {}/{} conversations ({} messages, format: {})",
        stats.imported_conversations,
        stats.total_conversations,
        stats.messages_written,
        stats.format_detected
    );

    let prof = profile::compute_profile(paths)?;
    let dash = ui::write_static_dashboard(paths)?;
    println!(
        "Profile: {} sessions, {} messages, {} pairs",
        prof.total_sessions, prof.total_messages, prof.total_pairs
    );
    println!("Dashboard: {}", display_path(&dash));
    Ok(())
}

fn cmd_ocr(paths: &StorePaths, folder: &Path) -> Result<()> {
    paths.ensure_dirs()?;
    let stats = media::add_ocr(paths, folder)?;
    println!(
        "Indexed {} OCR pairs (train: {}, val: {}, test: {}, missing skipped: {})",
        stats.total_indexed,
        stats.train_count,
        stats.val_count,
        stats.test_count,
        stats.missing_skipped
    );
    println!("Manifest:  {}", stats.output_path);

    let _prof = profile::compute_profile(paths)?;
    let dash = ui::write_static_dashboard(paths)?;
    println!("Dashboard: {}", display_path(&dash));
    Ok(())
}

fn cmd_asr(paths: &StorePaths, folder: &Path) -> Result<()> {
    paths.ensure_dirs()?;
    let stats = media::add_asr(paths, folder)?;
    println!(
        "Indexed {} ASR pairs (train: {}, val: {}, test: {}, missing skipped: {})",
        stats.total_indexed,
        stats.train_count,
        stats.val_count,
        stats.test_count,
        stats.missing_skipped
    );
    println!("Manifest:  {}", stats.output_path);

    let _prof = profile::compute_profile(paths)?;
    let dash = ui::write_static_dashboard(paths)?;
    println!("Dashboard: {}", display_path(&dash));
    Ok(())
}

fn cmd_preprocess(paths: &StorePaths, cfg: &PreprocessConfig, as_json: bool) -> Result<()> {
    paths.ensure_dirs()?;
    let report = preprocess::run_preprocess(paths, cfg)?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    let train = report.split_counts.get("train").copied().unwrap_or(0);
    let val = report.split_counts.get("val").copied().unwrap_or(0);
    let test = report.split_counts.get("test").copied().unwrap_or(0);

    println!(
        "Preprocess complete: {} -> {} records (train: {train}, val: {val}, test: {test})",
        report.input_records, report.output_records
    );
    println!(
        "Removed: exact_dup={}, near_dup={}, low_quality={}, refusal={}, short={}, long={}, empty={}, harness={}, lang={}",
        report.removed_exact_dup,
        report.removed_near_dup,
        report.removed_low_quality,
        report.removed_refusal,
        report.removed_short,
        report.removed_long,
        report.removed_empty,
        report.removed_harness,
        report.removed_lang
    );
    println!(
        "Sanitized: secrets={}, pii={}, thai_norm={}, chunks_added={}",
        report.secret_redactions,
        report.pii_redactions,
        report.thai_normalizations,
        report.chunks_created
    );
    println!(
        "Quality: avg={:.3}, avg_tokens={:.1}",
        report.avg_quality, report.avg_tokens
    );
    if !report.lang_counts.is_empty() {
        let langs = report
            .lang_counts
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(", ");
        println!("Languages: {langs}");
    }
    println!("Output:    {}", report.output_dir);
    Ok(())
}

fn cmd_postprocess(
    paths: &StorePaths,
    file: Option<&Path>,
    cfg: &PostprocessConfig,
    as_json: bool,
) -> Result<()> {
    paths.ensure_dirs()?;
    let report = postprocess::run_postprocess(paths, file, cfg)?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!(
        "Postprocess complete [{} / template={}]: {} input -> {} valid (repaired={}, dropped={}, dedup={})",
        report.format_checked,
        report.chat_template,
        report.input_rows,
        report.valid_rows,
        report.repaired_rows,
        report.dropped_rows,
        report.dedup_dropped
    );
    println!(
        "Length chars: p50={}, p95={}",
        report.length_p50, report.length_p95
    );
    println!("Output:       {}", report.output_path);
    if !report.errors_sample.is_empty() {
        println!("Sample errors ({}):", report.errors_sample.len());
        for err in report.errors_sample.iter().take(5) {
            println!("  - {err}");
        }
    }
    Ok(())
}

fn cmd_eval(paths: &StorePaths, samples_json: &Path, as_json: bool) -> Result<()> {
    paths.ensure_dirs()?;
    let samples = load_eval_samples(samples_json)?;
    let report = eval::evaluate_outputs(paths, &samples)?;

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    let improved = report
        .per_sample_diffs
        .iter()
        .filter(|d| d.improved)
        .count();

    println!(
        "Evaluation Summary ({} samples, {improved} improved)",
        report.total
    );
    println!(
        "{:<22} {:>10} {:>10} {:>10}",
        "METRIC", "BASE", "TUNED", "DELTA"
    );
    println!("{}", "-".repeat(56));
    print_eval_metric_row("Exact Match", report.exact_match_base, report.exact_match_tuned);
    print_eval_metric_row("Token F1", report.f1_base, report.f1_tuned);
    print_eval_metric_row("ROUGE-L", report.rouge_l_base, report.rouge_l_tuned);
    print_eval_metric_row(
        "JSON Valid Rate",
        report.json_valid_rate_base,
        report.json_valid_rate_tuned,
    );
    print_eval_metric_row(
        "Refusal Rate",
        report.refusal_rate_base,
        report.refusal_rate_tuned,
    );
    println!(
        "Saved report: {}",
        paths.evals.join("latest_eval.json").display()
    );
    Ok(())
}

fn cmd_model_card(
    paths: &StorePaths,
    name: &str,
    base: &str,
    paradigm: &str,
    method: &str,
    train_rows: Option<usize>,
    out: Option<&Path>,
) -> Result<()> {
    let paradigm_enum = parse_paradigm(paradigm)?;
    let method_enum = parse_method(method)?;
    let rows = train_rows.unwrap_or_else(|| {
        preprocess::load_latest_report(paths)
            .and_then(|r| r.split_counts.get("train").copied())
            .unwrap_or(0)
    });
    let latest_eval = eval::load_latest_eval(paths);
    let langs = vec!["th".to_string(), "en".to_string()];

    let input = modelcard::ModelCardInput {
        model_name: name.to_string(),
        base_model: base.to_string(),
        paradigm: paradigm_enum,
        method: method_enum,
        train_rows: rows,
        languages: langs,
        eval: latest_eval,
    };
    let brain_meta = panyaforge::brain::brain_overview(paths).ok().map(|ov| {
        let rag_eval = panyaforge::bridge::eval::load_latest_rag_eval(paths);
        modelcard::BrainProvenanceMeta {
            brain_documents: ov.documents_count,
            brain_chunks: ov.chunks_count,
            graph_entities: ov.graph_entities,
            graph_communities: ov.graph_communities,
            dataset_format: None,
            rag_eval_mrr: rag_eval.as_ref().map(|r| r.mean_mrr),
            rag_eval_faithfulness: rag_eval.as_ref().map(|r| r.mean_faithfulness),
        }
    });
    let card = modelcard::render_model_card_with_brain(&input, brain_meta.as_ref());

    if let Some(out_path) = out {
        config::atomic_write(out_path, card.as_bytes())
            .with_context(|| format!("failed to write model card to {}", out_path.display()))?;
        println!("Saved model card: {}", out_path.display());
    } else {
        print!("{card}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_export(
    paths: &StorePaths,
    paradigm: &str,
    backend: &str,
    method: &str,
    base_model: String,
    epochs: u32,
    lr: f64,
    batch_size: u32,
    max_seq_len: u32,
    lora_r: u32,
    as_json: bool,
) -> Result<()> {
    paths.ensure_dirs()?;
    let backend_enum = parse_backend(backend)?;
    let method_enum = parse_method(method)?;

    let mut cfg = FinetuneConfig {
        paradigm: FinetuneParadigm::SftChatml,
        method: method_enum,
        backend: backend_enum,
        base_model,
        epochs,
        learning_rate: lr,
        batch_size,
        max_seq_len,
        lora_r,
        lora_alpha: lora_r.saturating_mul(2),
        use_4bit: matches!(method_enum, FinetuneMethod::Qlora),
        ..FinetuneConfig::default()
    };

    if paradigm.trim().eq_ignore_ascii_case("all") {
        let results = finetune::export_all_paradigms(paths, &cfg)?;
        if as_json {
            println!("{}", serde_json::to_string_pretty(&results)?);
            return Ok(());
        }

        println!(
            "Exported {} paradigms [backend={}, method={}]:",
            results.len(),
            cfg.backend.as_str(),
            cfg.method.as_str()
        );
        println!(
            "{:<18} {:>7} {:>7} {:>7}  SCRIPT",
            "PARADIGM", "TRAIN", "VAL", "TEST"
        );
        println!("{}", "-".repeat(72));
        for r in &results {
            println!(
                "{:<18} {:>7} {:>7} {:>7}  {}",
                r.paradigm, r.train_count, r.val_count, r.test_count, r.script_path
            );
        }
        return Ok(());
    }

    cfg.paradigm = parse_paradigm(paradigm)?;
    let res = finetune::export_dataset(paths, &cfg)?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }

    println!(
        "Exported {} [backend={}, method={}]",
        res.paradigm, res.backend, res.method
    );
    println!(
        "Splits: train={} ({}), val={} ({}), test={} ({})",
        res.train_count, res.train_path, res.val_count, res.val_path, res.test_count, res.test_path
    );
    println!("Config: {}", res.config_path);
    println!("Script: {}", res.script_path);
    for note in &res.notes {
        println!("Note:   {note}");
    }
    Ok(())
}

async fn cmd_finetune(paths: &StorePaths, cfg: FinetuneConfig) -> Result<()> {
    paths.ensure_dirs()?;
    let manager = JobManager::new();
    let mut rx = manager.subscribe();

    let job = manager.start_job(paths, cfg).await?;
    let job_id = job.id.clone();
    let log_path = PathBuf::from(&job.log_path);

    println!(
        "Started job {} [paradigm={}, backend={}, method={}, dry_run={}]",
        job.id,
        job.config.paradigm.as_str(),
        job.config.backend.as_str(),
        job.config.method.as_str(),
        job.config.dry_run
    );
    println!("Base model: {}", job.config.base_model);
    if let Some(ref out) = job.config.output_dir {
        println!("Output dir: {out}");
    }
    println!("Log file:   {}", job.log_path);

    let mut log_offset = 0u64;
    let mut last_step = 0u64;
    let mut last_status = job.status;
    let mut final_job = job;

    let ctrl_c = tokio::signal::ctrl_c();
    tokio::pin!(ctrl_c);
    let mut cancel_sent = false;

    loop {
        flush_new_log_bytes(&log_path, &mut log_offset);

        if matches!(
            final_job.status,
            JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
        ) {
            break;
        }

        tokio::select! {
            _ = &mut ctrl_c, if !cancel_sent => {
                cancel_sent = true;
                eprintln!("\nCancelling job {job_id}...");
                let _ = manager.cancel_job(&job_id);
            }
            recv = rx.recv() => {
                match recv {
                    Ok(ev) if ev.id == job_id => {
                        flush_new_log_bytes(&log_path, &mut log_offset);
                        if ev.current_step != last_step || ev.status != last_status {
                            if ev.total_steps > 0 {
                                let loss_str = ev
                                    .last_loss
                                    .map(|l| format!(" loss={l:.4}"))
                                    .unwrap_or_default();
                                eprintln!(
                                    "[progress] status={:?} step={}/{} ({:.1}%){loss_str}",
                                    ev.status, ev.current_step, ev.total_steps, ev.progress_pct
                                );
                            }
                            last_step = ev.current_step;
                            last_status = ev.status;
                        }
                        final_job = ev;
                    }
                    Ok(_) => {}
                    Err(RecvError::Lagged(_)) => {
                        if let Some(cur) = manager.get_job(paths, &job_id) {
                            final_job = cur;
                        }
                    }
                    Err(RecvError::Closed) => {
                        if let Some(cur) = manager.get_job(paths, &job_id) {
                            final_job = cur;
                        }
                        break;
                    }
                }
            }
            _ = tokio::time::sleep(Duration::from_millis(250)) => {
                if let Some(cur) = manager.get_job(paths, &job_id) {
                    final_job = cur;
                }
            }
        }
    }

    // Drain any final log output flushed right as the process exited.
    flush_new_log_bytes(&log_path, &mut log_offset);

    match final_job.status {
        JobStatus::Completed => {
            println!("Job {} completed (100%).", final_job.id);
            if let Some(ref out) = final_job.config.output_dir {
                println!("Artifacts: {out}");
            }
            Ok(())
        }
        JobStatus::Cancelled => {
            println!("Job {} cancelled.", final_job.id);
            Ok(())
        }
        JobStatus::Failed => {
            let reason = final_job
                .error
                .unwrap_or_else(|| "unknown error (see log file)".to_string());
            bail!("Job {} failed: {reason}", final_job.id);
        }
        other => {
            println!("Job {} exited loop with status {other:?}.", final_job.id);
            Ok(())
        }
    }
}

fn cmd_deploy_list_engines(paths: &StorePaths, as_json: bool) -> Result<()> {
    let hw = hardware::detect_hardware(paths);
    let engines = deploy::list_deploy_engines(&hw);
    if as_json {
        println!("{}", serde_json::to_string_pretty(&engines)?);
        return Ok(());
    }

    println!(
        "Serving Engines ({}) — Hardware: {}/{} | Primary recommended: {}",
        engines.len(),
        hw.os,
        hw.arch,
        hw.recommended_serve_engine
    );
    println!(
        "{:<14} {:<20} {:<11} {:<9} {:<5} PLATFORMS",
        "ENGINE", "NAME", "RECOMMENDED", "INSTALLED", "LORA"
    );
    println!("{}", "-".repeat(98));
    for item in &engines {
        let id = item
            .get("id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("-");
        let name = item
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("-");
        let recommended = item
            .get("recommended_on_this_machine")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let detected = item
            .get("detected_locally")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let lora = item
            .get("supports_lora_hotload")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let platforms = item
            .get("platforms")
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(serde_json::Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        let rec_status = if id.eq_ignore_ascii_case(&hw.recommended_serve_engine) {
            "primary"
        } else if recommended {
            "yes"
        } else {
            "no"
        };
        let installed = if detected { "yes" } else { "no" };
        let lora_str = if lora { "yes" } else { "no" };
        println!("{id:<14} {name:<20} {rec_status:<11} {installed:<9} {lora_str:<5} {platforms}");
    }
    Ok(())
}

fn cmd_deploy(
    paths: &StorePaths,
    cfg: &DeployConfig,
    save_files: bool,
    as_json: bool,
) -> Result<()> {
    if save_files {
        paths.ensure_dirs()?;
    }
    let hw = hardware::detect_hardware(paths);
    let plan = deploy::plan_deployment(paths, cfg, &hw, save_files)?;

    if as_json {
        println!("{}", serde_json::to_string_pretty(&plan)?);
        return Ok(());
    }

    println!("{} [{}]", plan.title, plan.engine);
    println!("Target hardware: {}", plan.target_hardware);
    println!("Estimated VRAM:  {:.1} GB", plan.estimated_vram_gb);
    println!("OpenAI endpoint: {}", plan.openai_endpoint);

    if !plan.quantize_commands.is_empty() {
        println!("\nQuantization commands:");
        for cmd in &plan.quantize_commands {
            println!("  {cmd}");
        }
    }

    println!("\nServe command:\n  {}", plan.serve_command);

    if let Some(ref docker) = plan.docker_command {
        println!("\nDocker command:\n  {docker}");
    }

    if let Some(ref saved) = plan.saved_dir {
        println!("\nSaved deployment files to: {saved}");
        for rel in plan.config_files.keys() {
            println!("  - {rel}");
        }
    }

    if !plan.notes_en.is_empty() {
        println!("\nNotes:");
        for note in &plan.notes_en {
            println!("  - {note}");
        }
    }
    Ok(())
}

async fn cmd_serve_model(paths: &StorePaths, cfg: DeployConfig, dry_run: bool) -> Result<()> {
    paths.ensure_dirs()?;
    let manager = ServeManager::new();
    let info = manager.start_serve(paths, cfg, dry_run).await?;
    let serve_id = info.id.clone();
    let log_path = PathBuf::from(&info.log_path);

    println!(
        "Started model server {} [engine={}, dry_run={dry_run}]",
        info.id, info.engine
    );
    println!("Model:    {}", info.model_path);
    println!("Endpoint: {}", info.openai_url);
    if let Some(pid) = info.pid {
        println!("PID:      {pid}");
    }
    println!("Log file: {}", info.log_path);
    if !dry_run {
        println!("Press Ctrl+C to stop the model server.");
    }

    let mut log_offset = 0u64;
    let ctrl_c = tokio::signal::ctrl_c();
    tokio::pin!(ctrl_c);
    let mut stop_sent = false;

    let final_info = loop {
        flush_new_log_bytes(&log_path, &mut log_offset);

        let cur = manager
            .list_serves()
            .into_iter()
            .find(|s| s.id == serve_id);
        if let Some(ref s) = cur {
            if matches!(
                s.status,
                JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
            ) {
                break cur;
            }
        } else {
            break None;
        }

        tokio::select! {
            _ = &mut ctrl_c, if !stop_sent => {
                stop_sent = true;
                eprintln!("\nStopping model server {serve_id}...");
                let _ = manager.stop_serve(&serve_id);
            }
            _ = tokio::time::sleep(Duration::from_millis(200)) => {}
        }
    };

    flush_new_log_bytes(&log_path, &mut log_offset);

    if let Some(s) = final_info {
        match s.status {
            JobStatus::Completed => {
                println!("Model server {} exited cleanly.", s.id);
                Ok(())
            }
            JobStatus::Cancelled => {
                println!("Model server {} stopped.", s.id);
                Ok(())
            }
            JobStatus::Failed => {
                let err = s
                    .error
                    .unwrap_or_else(|| "unknown error (see serve log)".to_string());
                bail!("Model server {} failed: {err}", s.id);
            }
            _ => Ok(()),
        }
    } else {
        Ok(())
    }
}

async fn cmd_hf(paths: &StorePaths, sub: HfCommands) -> Result<()> {
    match sub {
        HfCommands::Catalog { json } => {
            let models = brand::curated_hf_models();
            if json {
                println!("{}", serde_json::to_string_pretty(&models)?);
                return Ok(());
            }

            println!("Curated HuggingFace Models ({}):", models.len());
            println!(
                "{:<42} {:<26} {:<8} ENGINES",
                "REPO ID", "SIZE", "GATED"
            );
            println!("{}", "-".repeat(100));
            for m in &models {
                println!(
                    "{:<42} {:<26} {:<8} {}",
                    m.id,
                    m.size_hint,
                    if m.gated { "yes" } else { "no" },
                    m.engines.join(", ")
                );
                if !m.description_en.is_empty() {
                    println!("  EN: {}", m.description_en);
                }
                if !m.description_th.is_empty() {
                    println!("  TH: {}", m.description_th);
                }
            }
            Ok(())
        }
        HfCommands::Search {
            query,
            limit,
            filter,
            token,
            json,
        } => {
            let client = HfClient::new();
            let models = client
                .search_models(&query, limit, filter.as_deref(), token.as_deref())
                .await?;
            if json {
                println!("{}", serde_json::to_string_pretty(&models)?);
                return Ok(());
            }
            if models.is_empty() {
                println!("No HuggingFace models found for {query:?}");
                return Ok(());
            }

            println!(
                "{:<44} {:>10} {:>7} {:<7} ENGINES",
                "REPO ID", "DOWNLOADS", "LIKES", "GATED"
            );
            println!("{}", "-".repeat(96));
            for m in &models {
                println!(
                    "{:<44} {:>10} {:>7} {:<7} {}",
                    m.id,
                    m.downloads,
                    m.likes,
                    if m.gated { "yes" } else { "no" },
                    m.engines.join(",")
                );
            }
            Ok(())
        }
        HfCommands::Files {
            repo_id,
            revision,
            token,
            json,
        } => {
            let client = HfClient::new();
            let files = client
                .list_repo_files(&repo_id, &revision, token.as_deref())
                .await?;
            if json {
                println!("{}", serde_json::to_string_pretty(&files)?);
                return Ok(());
            }

            let total_bytes: u64 = files.iter().map(|f| f.size).sum();
            println!(
                "Files in {repo_id}@{revision} ({} files, {}):",
                files.len(),
                format_bytes(total_bytes)
            );
            for f in &files {
                println!("  {:>10}  {}", format_bytes(f.size), f.path);
            }
            Ok(())
        }
        HfCommands::Download {
            repo_id,
            revision,
            patterns,
            token,
            dest,
        } => {
            paths.ensure_dirs()?;
            let dm = DownloadManager::new();
            let mut rx = dm.subscribe();

            let req = HfDownloadRequest {
                repo_id: repo_id.clone(),
                revision: revision.clone(),
                include_patterns: patterns,
                token,
                dest_subdir: dest,
            };

            let task = dm.start_download(paths, req)?;
            let task_id = task.id.clone();
            println!(
                "Downloading {}@{} -> {}",
                task.repo_id, task.revision, task.dest_dir
            );

            let ctrl_c = tokio::signal::ctrl_c();
            tokio::pin!(ctrl_c);
            let mut cancel_sent = false;
            let mut latest = task;

            loop {
                render_download_progress(&latest);

                if matches!(
                    latest.status,
                    HfDownloadStatus::Completed
                        | HfDownloadStatus::Failed
                        | HfDownloadStatus::Cancelled
                ) {
                    break;
                }

                tokio::select! {
                    _ = &mut ctrl_c, if !cancel_sent => {
                        cancel_sent = true;
                        let _ = dm.cancel_task(&task_id);
                    }
                    recv = rx.recv() => {
                        match recv {
                            Ok(ev) if ev.id == task_id => {
                                latest = ev;
                            }
                            Ok(_) => {}
                            Err(RecvError::Lagged(_)) => {
                                if let Some(cur) = dm.get_task(&task_id) {
                                    latest = cur;
                                }
                            }
                            Err(RecvError::Closed) => {
                                if let Some(cur) = dm.get_task(&task_id) {
                                    latest = cur;
                                }
                                break;
                            }
                        }
                    }
                    _ = tokio::time::sleep(Duration::from_millis(250)) => {
                        if let Some(cur) = dm.get_task(&task_id) {
                            latest = cur;
                        }
                    }
                }
            }

            println!();
            match latest.status {
                HfDownloadStatus::Completed => {
                    println!(
                        "Download complete: {} ({} files, {})",
                        latest.dest_dir,
                        latest.completed_files,
                        format_bytes(latest.bytes_downloaded.max(latest.total_bytes))
                    );
                    Ok(())
                }
                HfDownloadStatus::Cancelled => {
                    println!("Download cancelled (partial files kept for resume).");
                    Ok(())
                }
                HfDownloadStatus::Failed => {
                    let msg = latest
                        .error
                        .unwrap_or_else(|| "unknown download error".to_string());
                    bail!("Download failed: {msg}");
                }
                _ => Ok(()),
            }
        }
        HfCommands::Local { json } => {
            let models = list_local_models(paths);
            if json {
                println!("{}", serde_json::to_string_pretty(&models)?);
                return Ok(());
            }
            if models.is_empty() {
                println!(
                    "No local models found (checked PanyaForge store, legacy MLX, and HuggingFace cache)."
                );
                return Ok(());
            }

            println!(
                "{:<40} {:<13} {:>10} {:>6} {:<11} PATH",
                "REPO ID", "FORMAT", "SIZE", "FILES", "SOURCE"
            );
            println!("{}", "-".repeat(106));
            for m in &models {
                println!(
                    "{:<40} {:<13} {:>10} {:>6} {:<11} {}",
                    m.repo_id,
                    m.format,
                    format_bytes(m.size_bytes),
                    m.file_count,
                    m.source,
                    m.path
                );
            }
            Ok(())
        }
        HfCommands::Delete { name, yes } => {
            if !yes {
                bail!(
                    "refusing to delete local model {name:?} without --yes confirmation; re-run with `panyaforge hf delete {name} --yes`"
                );
            }
            hf::local::delete_local_model(paths, &name)?;
            let deleted_path = paths.models.join(&name);
            println!(
                "Deleted PanyaForge local model '{name}' ({}).",
                display_path(&deleted_path)
            );
            Ok(())
        }
    }
}

async fn cmd_serve(paths: StorePaths, host: &str, port: u16, no_open: bool) -> Result<()> {
    paths.ensure_dirs()?;
    let store_display = paths.root.display().to_string();
    let master_token_set = panyaforge::brain::tokens::master_token_from_env().is_some();
    let active_guest_tokens = panyaforge::brain::tokens::active_guest_tokens_count(&paths);
    let renderer: server::HtmlRenderer = Arc::new(ui::render_live_app);
    let (addr, listener, router) = server::bind_server_host(paths, host, port, renderer)
        .await
        .with_context(|| {
            format!(
                "failed to start PanyaForge web UI on {host}:{port} (try `--port <PORT>` if the port is already in use)"
            )
        })?;

    let browse_url = if addr.ip().is_unspecified() {
        if addr.is_ipv6() {
            format!("http://[::1]:{}", addr.port())
        } else {
            format!("http://127.0.0.1:{}", addr.port())
        }
    } else {
        format!("http://{addr}")
    };
    let auth_enabled = master_token_set || !addr.ip().is_loopback();
    let auth_status = if auth_enabled {
        if active_guest_tokens > 0 {
            format!(
                "enabled (master_token={master_token_set}, {active_guest_tokens} active guest token(s))"
            )
        } else if master_token_set {
            "enabled (master token configured)".to_string()
        } else {
            "enabled (non-loopback bind; set PANYAFORGE_TOKEN or create a guest token)".to_string()
        }
    } else if active_guest_tokens > 0 {
        format!("local-open (loopback; {active_guest_tokens} active guest token(s) accepted)")
    } else {
        "local-open (loopback; set PANYAFORGE_TOKEN to require Bearer auth)".to_string()
    };

    println!(
        "{} ({}) v{}",
        brand::APP_NAME,
        brand::APP_NAME_TH,
        brand::VERSION
    );
    println!("  {}", brand::TAGLINE_EN);
    println!("  Bound address:             {addr}");
    println!("  Local UI / หน้าควบคุมในเครื่อง: {browse_url}");
    println!("  Streamable HTTP MCP:       {browse_url}/mcp (discovery: {browse_url}/mcp/info)");
    println!("  OpenAI RAG/GraphRAG Proxy: {browse_url}/v1/chat/completions");
    println!("  Bearer auth:               {auth_status}");
    println!("  Store / ที่เก็บข้อมูล:          {store_display}");
    println!("  Press Ctrl-C to stop / กด Ctrl-C เพื่อหยุดเซิร์ฟเวอร์");

    let open_browser = !no_open && !StorePaths::should_suppress_browser_open();
    if open_browser {
        if let Err(err) = open::that_detached(&browse_url) {
            eprintln!("note: could not auto-open browser ({err}); open {browse_url} manually");
        }
    }

    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            println!(
                "\nShutting down {} / กำลังปิดเซิร์ฟเวอร์...",
                brand::APP_NAME
            );
        })
        .await
        .context("HTTP server exited with error")?;

    Ok(())
}

fn cmd_search(
    paths: &StorePaths,
    query: &str,
    limit: usize,
    source: Option<&str>,
) -> Result<()> {
    let hits = search::search_store(paths, query, source, limit)?;
    if hits.is_empty() {
        println!("no matches");
        return Ok(());
    }
    for hit in &hits {
        println!("{}", search::format_hit_line(hit));
    }
    Ok(())
}

fn doctor_beyond_paper_json(paths: &StorePaths) -> serde_json::Value {
    let (code_files, code_symbols, code_edges) = panyaforge::brain::code_impact_counts(paths);
    let (fb_events, fw_cycles) = panyaforge::brain::flywheel_counts(paths);
    let (bench_winner, bench_score) = panyaforge::brain::latest_benchmark_summary(paths).map_or(
        (None, None),
        |(winner, score, _)| (Some(winner), Some(score)),
    );
    let workflows_mined =
        panyaforge::brain::workflows::mine_recurring_workflows_scoped(paths, None, 2, 100, None)
            .map_or(0, |r| r.workflows.len());
    let (total_gaps, high_sev) =
        panyaforge::brain::workflows::detect_knowledge_gaps_scoped(paths, None, 100, None)
            .map_or((0, 0), |r| (r.total_gaps, r.high_severity_count));
    let hippo_graph = panyaforge::graphrag::load_hippo_dual_graph(paths)
        .ok()
        .flatten();
    let hippo_dual_graph_built = hippo_graph.is_some();
    let (hippo_phrases, hippo_passages, hippo_triples, hippo_synonym_edges) =
        hippo_graph.as_ref().map_or((0, 0, 0, 0), |g| {
            (
                g.phrases.len(),
                g.passages.len(),
                g.triples.len(),
                g.synonym_edges.len(),
            )
        });

    let synaptic_weights_persisted = panyaforge::graphrag::synaptic_weights_path(paths).is_file();
    let synaptic_tracked_edges = panyaforge::graphrag::load_synaptic_store(paths)
        .ok()
        .flatten()
        .map_or(0, |s| s.edges.len());

    json!({
        "edition": brand::BEYOND_PAPER_EDITION,
        "code_impact_files": code_files,
        "code_impact_symbols": code_symbols,
        "code_impact_edges": code_edges,
        "flywheel_feedback_events": fb_events,
        "flywheel_cycles": fw_cycles,
        "latest_benchmark_winner": bench_winner,
        "latest_benchmark_score": bench_score,
        "workflows_mined": workflows_mined,
        "knowledge_gaps": total_gaps,
        "high_severity_gaps": high_sev,
        "hippo_dual_graph_built": hippo_dual_graph_built,
        "hippo_phrases": hippo_phrases,
        "hippo_passages": hippo_passages,
        "hippo_triples": hippo_triples,
        "hippo_synonym_edges": hippo_synonym_edges,
        "synaptic_weights_persisted": synaptic_weights_persisted,
        "synaptic_tracked_edges": synaptic_tracked_edges,
        "wave2_sufficiency_ready": true,
        "prospective_prefetch_ready": true,
    })
}

fn cmd_doctor(paths: &StorePaths, as_json: bool) -> Result<()> {
    let hw = hardware::detect_hardware(paths);
    let local_models = list_local_models(paths);
    let local_models_bytes = hf::local::total_local_models_bytes(&local_models);
    let mcp_clients = install::detect_installed_clients(None, None);
    let brain = panyaforge::brain::brain_overview(paths).unwrap_or_default();
    let tools_count = mcp::tools_list().as_array().map_or(0, Vec::len);
    let resources_count = panyaforge::mcp_resources::resources_list()
        .get("resources")
        .and_then(serde_json::Value::as_array)
        .map_or(0, Vec::len);
    let prompts_count = panyaforge::mcp_prompts::prompts_list()
        .get("prompts")
        .and_then(serde_json::Value::as_array)
        .map_or(0, Vec::len);
    let excluded_folders = panyaforge::brain::list_excluded_folders(paths).map_or(0, |v| v.len());
    let pending_drafts = panyaforge::brain::list_pending_drafts(paths, None).map_or(0, |v| v.len());
    let active_guest_tokens = panyaforge::brain::tokens::active_guest_tokens_count(paths);
    let master_token_set = panyaforge::brain::tokens::master_token_from_env().is_some();
    let corpus_catalog_available = panyaforge::corpus::resolve_catalog_dir(None)
        .and_then(|dir| panyaforge::corpus::load_catalog_summary(&dir).ok())
        .is_some_and(|summary| summary.available);

    // Strictly read-only: never invoke `load_or_compute_profile`/`compute_profile`
    // here because `compute_profile` persists `profile.json` to disk.
    let prof = if paths.profile_json.is_file() {
        fs::read_to_string(&paths.profile_json)
            .ok()
            .and_then(|raw| serde_json::from_str::<ProfileStats>(&raw).ok())
            .unwrap_or_default()
    } else {
        ProfileStats::default()
    };

    if as_json {
        let gpu_capabilities: Vec<_> = hw
            .gpus
            .iter()
            .map(|g| {
                let arch = hardware::classify_gpu_arch(&g.name, g.compute_capability.as_deref());
                let native_fp8 =
                    hardware::supports_native_fp8(&g.name, g.compute_capability.as_deref());
                json!({
                    "vendor": g.vendor,
                    "name": g.name,
                    "vram_gb": g.vram_gb,
                    "arch": arch,
                    "native_fp8": native_fp8,
                    "compute_capability": g.compute_capability,
                    "driver_or_cuda": g.driver_or_cuda,
                })
            })
            .collect();
        let recommended_train_backend = hw.recommended_train_backend.clone();
        let recommended_serve_engine = hw.recommended_serve_engine.clone();
        let mcp_clients_json: Vec<_> = mcp_clients
            .iter()
            .map(|(name, installed)| json!({ "name": name, "installed": installed }))
            .collect();
        let payload = json!({
            "app_name": brand::APP_NAME,
            "app_name_th": brand::APP_NAME_TH,
            "version": brand::VERSION,
            "store_path": paths.root.display().to_string(),
            "using_legacy_store": paths.using_legacy_store,
            "legacy_mlx_models": paths.legacy_mlx_models.as_ref().map(|p| p.display().to_string()),
            "hardware": hw,
            "gpu_capabilities": gpu_capabilities,
            "recommended_train_backend": recommended_train_backend,
            "recommended_serve_engine": recommended_serve_engine,
            "mcp_clients": mcp_clients_json,
            "mcp_capabilities": {
                "tools": tools_count,
                "resources": resources_count,
                "prompts": prompts_count,
                "http_endpoint": "/mcp",
            },
            "local_models_count": local_models.len(),
            "local_models_bytes": local_models_bytes,
            "profile": prof,
            "second_brain": brain,
            "governance": {
                "excluded_folders": excluded_folders,
                "pending_drafts": pending_drafts,
                "active_guest_tokens": active_guest_tokens,
                "master_token_set": master_token_set,
                "corpus_catalog_available": corpus_catalog_available,
            },
            "beyond_paper": doctor_beyond_paper_json(paths),
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    println!(
        "{} ({}) Doctor — v{}",
        brand::APP_NAME,
        brand::APP_NAME_TH,
        brand::VERSION
    );
    println!("{}", "=".repeat(64));
    println!("Store:          {}", paths.root.display());
    println!(
        "Store mode:     {}",
        if paths.using_legacy_store {
            "compat (existing legacy store path in use)"
        } else {
            "native (~/.panyaforge)"
        }
    );
    if let Some(ref legacy_mlx) = paths.legacy_mlx_models {
        println!("Legacy MLX:     {}", legacy_mlx.display());
    }

    println!(
        "Hardware:       {}/{} | {} CPU cores | {:.1} GB RAM",
        hw.os, hw.arch, hw.cpu_cores, hw.system_ram_gb
    );
    println!(
        "Accelerators:   Apple Silicon={} | NVIDIA RTX={} | AMD ROCm={}",
        hw.is_apple_silicon, hw.has_nvidia_rtx, hw.has_amd_rocm
    );
    if hw.gpus.is_empty() {
        println!("GPUs:           none detected (CPU mode)");
    } else {
        println!("GPUs ({}):", hw.gpus.len());
        for g in &hw.gpus {
            let arch = hardware::classify_gpu_arch(&g.name, g.compute_capability.as_deref());
            let fp8 = if hardware::supports_native_fp8(&g.name, g.compute_capability.as_deref()) {
                "yes"
            } else {
                "no"
            };
            let cap = g.compute_capability.as_deref().unwrap_or("-");
            let drv = g.driver_or_cuda.as_deref().unwrap_or("-");
            println!(
                "  - [{}] {} ({:.1} GB VRAM, arch={arch}, native_fp8={fp8}, cap={cap}, driver={drv})",
                g.vendor, g.name, g.vram_gb
            );
        }
    }

    if hw.detected_python_envs.is_empty() {
        println!("Python envs:    none detected");
    } else {
        println!("Python envs ({}):", hw.detected_python_envs.len());
        for env in &hw.detected_python_envs {
            let mut caps = Vec::new();
            if env.has_mlx {
                caps.push("mlx");
            }
            if env.has_torch {
                caps.push("torch");
            }
            if env.has_vllm {
                caps.push("vllm");
            }
            if env.has_sglang {
                caps.push("sglang");
            }
            if env.has_trtllm {
                caps.push("trtllm");
            }
            if env.has_unsloth {
                caps.push("unsloth");
            }
            if env.has_trl {
                caps.push("trl");
            }
            let cap_str = if caps.is_empty() {
                "base".to_string()
            } else {
                caps.join(",")
            };
            println!("  - {} ({}) [{cap_str}]", env.label, env.path);
        }
    }

    let train_backends = if hw.available_train_backends.is_empty() {
        "none".to_string()
    } else {
        hw.available_train_backends.join(", ")
    };
    let serve_engines = if hw.available_serve_engines.is_empty() {
        "none".to_string()
    } else {
        hw.available_serve_engines.join(", ")
    };
    println!(
        "Train backend:  recommended={} | available: {train_backends}",
        hw.recommended_train_backend
    );
    println!(
        "Serve engine:   recommended={} | available: {serve_engines}",
        hw.recommended_serve_engine
    );

    let installed_mcp_count = mcp_clients.iter().filter(|(_, installed)| *installed).count();
    let mcp_summary = if mcp_clients.is_empty() {
        "none".to_string()
    } else {
        mcp_clients
            .iter()
            .map(|(name, installed)| {
                format!(
                    "{name} ({})",
                    if *installed { "installed" } else { "not found" }
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    println!("MCP clients:    {installed_mcp_count} installed — {mcp_summary}");
    println!(
        "Local models:   {} ({})",
        local_models.len(),
        format_bytes(local_models_bytes)
    );
    println!(
        "Dataset:        {} sessions, {} messages, {} turn pairs (asked={}, thai={}, tools={}, ocr={}+{} test, asr={}+{} test)",
        prof.total_sessions,
        prof.total_messages,
        prof.total_pairs,
        prof.asked,
        prof.thai,
        prof.tool_turns,
        prof.ocr_pairs,
        prof.ocr_test,
        prof.asr_pairs,
        prof.asr_test
    );
    println!(
        "MCP server:     {tools_count} tools, {resources_count} resources, {prompts_count} prompts (stdio + HTTP /mcp)"
    );
    let embed_info = if brain.rag_embedding_provider.is_empty() {
        "not indexed".to_string()
    } else {
        format!(
            "{} ({}d)",
            brain.rag_embedding_provider, brain.rag_embedding_dim
        )
    };
    println!(
        "Second Brain:   {} memories ({} pinned), {} docs, {} chunks, {} namespaces",
        brain.memories_count,
        brain.pinned_memories,
        brain.documents_count,
        brain.chunks_count,
        brain.namespaces.len()
    );
    println!(
        "RAG & GraphRAG: {} indexed chunks (vocab={}, embed={embed_info}) | {} entities, {} edges, {} communities",
        brain.rag_indexed_chunks,
        brain.rag_vocab_size,
        brain.graph_entities,
        brain.graph_edges,
        brain.graph_communities
    );
    println!(
        "Governance:     {excluded_folders} excluded folders, {pending_drafts} pending drafts, {active_guest_tokens} active guest tokens, master_token={}, corpus_catalog={}",
        if master_token_set { "set" } else { "unset" },
        if corpus_catalog_available {
            "available"
        } else {
            "unavailable"
        }
    );
    Ok(())
}

// --- Parsing & Formatting Helpers -------------------------------------------

fn parse_paradigm(raw: &str) -> Result<FinetuneParadigm> {
    FinetuneParadigm::parse_str(raw).ok_or_else(|| {
        let valid = FinetuneParadigm::all()
            .iter()
            .map(|p| p.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        anyhow!("unknown paradigm {raw:?}; valid values: {valid}")
    })
}

fn parse_method(raw: &str) -> Result<FinetuneMethod> {
    FinetuneMethod::parse_str(raw).ok_or_else(|| {
        anyhow!("unknown finetune method {raw:?}; valid values: lora, qlora, dora, full")
    })
}

fn parse_backend(raw: &str) -> Result<FinetuneBackend> {
    FinetuneBackend::parse_str(raw).ok_or_else(|| {
        anyhow!(
            "unknown train backend {raw:?}; valid values: mlx, trl, unsloth, llama_factory, axolotl, torchtune, verl, deepspeed, ms_swift"
        )
    })
}

fn parse_deploy_engine(raw: &str) -> Result<DeployEngine> {
    DeployEngine::parse_str(raw).ok_or_else(|| {
        let valid = DeployEngine::all()
            .iter()
            .map(|e| e.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        anyhow!("unknown deploy engine {raw:?}; valid values: {valid}")
    })
}

fn load_eval_samples(path: &Path) -> Result<Vec<EvalSample>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read eval samples from {}", path.display()))?;
    let trimmed = raw.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    match serde_json::from_str::<Vec<EvalSample>>(trimmed) {
        Ok(samples) => Ok(samples),
        Err(array_err) => {
            let mut rows = Vec::new();
            for line in trimmed.lines() {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                match serde_json::from_str::<EvalSample>(t) {
                    Ok(s) => rows.push(s),
                    Err(_) => {
                        return Err(array_err).with_context(|| {
                            format!(
                                "failed to parse {} as JSON array of EvalSample",
                                path.display()
                            )
                        });
                    }
                }
            }
            Ok(rows)
        }
    }
}

fn print_eval_metric_row(label: &str, base: f64, tuned: f64) {
    let delta_pp = (tuned - base) * 100.0;
    let delta_str = if delta_pp.abs() < 0.05 {
        "0.0%".to_string()
    } else {
        format!("{delta_pp:+.1}%")
    };
    println!(
        "{label:<22} {:>9.1}% {:>9.1}% {delta_str:>10}",
        base * 100.0,
        tuned * 100.0
    );
}

fn flush_new_log_bytes(path: &Path, offset: &mut u64) {
    let Ok(mut file) = fs::File::open(path) else {
        return;
    };
    let Ok(len) = file.metadata().map(|m| m.len()) else {
        return;
    };
    if len <= *offset {
        return;
    }
    if file.seek(SeekFrom::Start(*offset)).is_err() {
        return;
    }
    let mut buf = Vec::new();
    if let Ok(n) = file.read_to_end(&mut buf) {
        if n > 0 {
            *offset += n as u64;
            let text = String::from_utf8_lossy(&buf);
            print!("{text}");
            let _ = io::stdout().flush();
        }
    }
}

fn render_download_progress(task: &HfDownloadTask) {
    let total = task.total_bytes;
    let done = task.bytes_downloaded;
    let width = 24usize;

    let (pct, filled) = if total > 0 {
        let ratio = (done as f64 / total as f64).clamp(0.0, 1.0);
        (ratio * 100.0, (ratio * width as f64).round() as usize)
    } else if task.status == HfDownloadStatus::Completed {
        (100.0, width)
    } else {
        (0.0, 0)
    };

    let bar = format!(
        "{}{}",
        "#".repeat(filled.min(width)),
        "-".repeat(width.saturating_sub(filled.min(width)))
    );

    let speed_str = if task.speed_bps > 0 {
        format!("{}/s", format_bytes(task.speed_bps))
    } else {
        "--".to_string()
    };

    let eta_str = task
        .eta_secs
        .map(format_duration_secs)
        .unwrap_or_else(|| "--:--".to_string());

    let file_label = if task.current_file.is_empty() {
        format!("{:?}", task.status).to_lowercase()
    } else {
        config::truncate_chars(&task.current_file, 36)
    };

    print!(
        "\r\x1b[2K[{bar}] {pct:5.1}%  {} / {}  {speed_str}  ETA {eta_str}  ({}/{}) {file_label}",
        format_bytes(done),
        if total > 0 {
            format_bytes(total)
        } else {
            "?".to_string()
        },
        task.completed_files,
        task.total_files,
    );
    let _ = io::stdout().flush();
}

fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    const TB: f64 = GB * 1024.0;

    let b = bytes as f64;
    if b >= TB {
        format!("{:.2} TB", b / TB)
    } else if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

fn format_duration_secs(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

fn display_path(path: impl AsRef<Path>) -> String {
    path.as_ref().display().to_string()
}

async fn cmd_update(check_only: bool, as_json: bool) -> Result<()> {
    let manager = UpdateManager::new();
    if check_only {
        let info = manager.check_version(true).await;
        if as_json {
            println!("{}", serde_json::to_string_pretty(&info)?);
            return Ok(());
        }
        if info.offline {
            println!(
                "PanyaForge v{} — offline or unable to reach GitHub Releases ({}).",
                info.current_version, info.release_url
            );
            return Ok(());
        }
        let latest = info.latest_version.as_deref().unwrap_or(&info.current_version);
        if info.update_available {
            println!(
                "Update available / มีเวอร์ชันใหม่: v{} -> v{}",
                info.current_version, latest
            );
            println!("  Release: {}", info.release_url);
            if let Some(asset) = &info.asset_name {
                println!("  Asset:   {asset}");
            }
            println!("  Run `panyaforge update` to install (SHA-256 verified).");
        } else {
            println!(
                "PanyaForge v{} is up to date / เป็นเวอร์ชันล่าสุดแล้ว (latest: v{}).",
                info.current_version, latest
            );
        }
        return Ok(());
    }

    let result = manager.perform_self_update().await?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&result)?);
        return Ok(());
    }
    if result.already_up_to_date {
        println!(
            "PanyaForge v{} is already up to date / เป็นเวอร์ชันล่าสุดแล้ว.",
            result.from_version
        );
    } else {
        println!(
            "Updated PanyaForge / อัปเดตสำเร็จ: v{} -> v{}",
            result.from_version, result.to_version
        );
        println!("  Release: {}", result.release_url);
        if result.restart_required {
            println!("  Restart PanyaForge to run the new version / รีสตาร์ต PanyaForge เพื่อเริ่มใช้เวอร์ชันใหม่");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_bare_invocation_defaults_to_serve() {
        let cli = Cli::try_parse_from(["panyaforge"])
            .expect("bare `panyaforge` without subcommand should parse");
        assert!(cli.command.is_none(), "bare invocation should resolve to Serve default");
    }

    #[test]
    fn cli_parses_update_subcommand() {
        let cli = Cli::try_parse_from(["panyaforge", "update"])
            .expect("`panyaforge update` should parse");
        match cli.command.expect("subcommand") {
            Commands::Update { check, json } => {
                assert!(!check);
                assert!(!json);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli_check = Cli::try_parse_from(["panyaforge", "update", "--check", "--json"])
            .expect("`panyaforge update --check --json` should parse");
        match cli_check.command.expect("subcommand") {
            Commands::Update { check, json } => {
                assert!(check);
                assert!(json);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn cli_parses_hf_delete_with_and_without_yes() {
        let without_yes = Cli::try_parse_from(["panyaforge", "hf", "delete", "my-model"])
            .expect("hf delete without --yes should parse");
        match without_yes.command.expect("subcommand") {
            Commands::Hf {
                command: HfCommands::Delete { name, yes },
            } => {
                assert_eq!(name, "my-model");
                assert!(!yes);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let with_yes = Cli::try_parse_from(["panyaforge", "hf", "delete", "my-model", "--yes"])
            .expect("hf delete with --yes should parse");
        match with_yes.command.expect("subcommand") {
            Commands::Hf {
                command: HfCommands::Delete { name, yes },
            } => {
                assert_eq!(name, "my-model");
                assert!(yes);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn cli_parses_deploy_list_engines_without_model() {
        let cli = Cli::try_parse_from(["panyaforge", "deploy", "--list-engines"])
            .expect("deploy --list-engines should parse without --model");
        match cli.command.expect("subcommand") {
            Commands::Deploy(args) => {
                assert!(args.list_engines);
                assert!(!args.json);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli_json = Cli::try_parse_from(["panyaforge", "deploy", "--list-engines", "--json"])
            .expect("deploy --list-engines --json should parse");
        match cli_json.command.expect("subcommand") {
            Commands::Deploy(args) => {
                assert!(args.list_engines);
                assert!(args.json);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn cli_parses_doctor_json_and_serve_flags() {
        let doctor_cli = Cli::try_parse_from(["panyaforge", "doctor", "--json"])
            .expect("doctor --json should parse");
        match doctor_cli.command.expect("subcommand") {
            Commands::Doctor { json } => assert!(json),
            other => panic!("unexpected command: {other:?}"),
        }

        let serve_cli =
            Cli::try_parse_from(["panyaforge", "serve", "--port", "7860", "--no-open"])
                .expect("serve --port 7860 --no-open should parse");
        match serve_cli.command.expect("subcommand") {
            Commands::Serve {
                host,
                port,
                no_open,
            } => {
                assert_eq!(host, "127.0.0.1");
                assert_eq!(port, 7860);
                assert!(no_open);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn cli_parses_serve_custom_host_and_port() {
        let serve_cli = Cli::try_parse_from([
            "panyaforge",
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            "8765",
        ])
        .expect("serve --host 0.0.0.0 --port 8765 should parse");
        match serve_cli.command.expect("subcommand") {
            Commands::Serve {
                host,
                port,
                no_open,
            } => {
                assert_eq!(host, "0.0.0.0");
                assert_eq!(port, 8765);
                assert!(!no_open);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn cli_parses_corpus_overview_json() {
        let corpus_cli = Cli::try_parse_from(["panyaforge", "corpus", "overview", "--json"])
            .expect("corpus overview --json should parse");
        match corpus_cli.command.expect("subcommand") {
            Commands::Corpus { command } => {
                let dbg = format!("{command:?}");
                assert!(
                    dbg.to_ascii_lowercase().contains("overview"),
                    "expected Overview subcommand, got: {dbg}"
                );
                assert!(
                    dbg.contains("json: true"),
                    "expected json: true in parsed command, got: {dbg}"
                );
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn cli_parses_brain_start_json() {
        let start_cli = Cli::try_parse_from(["panyaforge", "brain", "start", "--json"])
            .expect("brain start --json should parse");
        match start_cli.command.expect("subcommand") {
            Commands::Brain { command } => {
                let dbg = format!("{command:?}");
                assert!(
                    dbg.to_ascii_lowercase().contains("start"),
                    "expected Start subcommand, got: {dbg}"
                );
                assert!(
                    dbg.contains("json: true"),
                    "expected json: true in parsed command, got: {dbg}"
                );
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn cli_parses_brain_token_list_json() {
        let token_cli = Cli::try_parse_from([
            "panyaforge",
            "brain",
            "token",
            "--action",
            "list",
            "--json",
        ])
        .expect("brain token --action list --json should parse");
        match token_cli.command.expect("subcommand") {
            Commands::Brain { command } => {
                let dbg = format!("{command:?}");
                let lower = dbg.to_ascii_lowercase();
                assert!(
                    lower.contains("token"),
                    "expected Token subcommand, got: {dbg}"
                );
                assert!(
                    lower.contains("list"),
                    "expected list action in parsed command, got: {dbg}"
                );
                assert!(
                    dbg.contains("json: true"),
                    "expected json: true in parsed command, got: {dbg}"
                );
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn cli_parses_install_with_and_without_all_clients() {
        let default_cli = Cli::try_parse_from(["panyaforge", "install"])
            .expect("install without --all-clients should parse");
        match default_cli.command.expect("subcommand") {
            Commands::Install {
                only,
                tag,
                all_clients,
            } => {
                assert!(only.is_empty());
                assert!(tag.is_none());
                assert!(!all_clients);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let all_cli = Cli::try_parse_from(["panyaforge", "install", "--all-clients"])
            .expect("install --all-clients should parse");
        match all_cli.command.expect("subcommand") {
            Commands::Install {
                only,
                tag,
                all_clients,
            } => {
                assert!(only.is_empty());
                assert!(tag.is_none());
                assert!(all_clients);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn doctor_beyond_paper_json_reports_edition_and_zero_counters_on_empty_store() {
        let dir = tempfile::tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let bp = doctor_beyond_paper_json(&paths);

        assert_eq!(bp["edition"], json!(brand::BEYOND_PAPER_EDITION));
        assert_eq!(bp["code_impact_files"], json!(0));
        assert_eq!(bp["code_impact_symbols"], json!(0));
        assert_eq!(bp["code_impact_edges"], json!(0));
        assert_eq!(bp["flywheel_feedback_events"], json!(0));
        assert_eq!(bp["flywheel_cycles"], json!(0));
        assert!(bp["latest_benchmark_winner"].is_null());
        assert!(bp["latest_benchmark_score"].is_null());
        assert_eq!(bp["workflows_mined"], json!(0));
        assert_eq!(bp["knowledge_gaps"], json!(0));
        assert_eq!(bp["high_severity_gaps"], json!(0));
    }

    #[test]
    fn doctor_beyond_paper_json_reports_hippo_dual_graph_telemetry_read_only() {
        let dir = tempfile::tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let bp_empty = doctor_beyond_paper_json(&paths);
        assert_eq!(bp_empty["hippo_dual_graph_built"], json!(false));
        assert_eq!(bp_empty["hippo_phrases"], json!(0));
        assert_eq!(bp_empty["hippo_passages"], json!(0));
        assert_eq!(bp_empty["hippo_triples"], json!(0));
        assert_eq!(bp_empty["hippo_synonym_edges"], json!(0));
        assert_eq!(bp_empty["synaptic_weights_persisted"], json!(false));
        assert_eq!(bp_empty["synaptic_tracked_edges"], json!(0));
        assert_eq!(bp_empty["wave2_sufficiency_ready"], json!(true));
        assert_eq!(bp_empty["prospective_prefetch_ready"], json!(true));
        assert!(
            !panyaforge::graphrag::hippo_dual_graph_path(&paths).exists(),
            "doctor_beyond_paper_json must remain read-only and not persist hippo_dual_graph.json"
        );
        assert!(
            !panyaforge::graphrag::synaptic_weights_path(&paths).exists(),
            "doctor_beyond_paper_json must remain read-only and not persist synaptic_weights.json"
        );
        assert!(
            !paths.graph.exists(),
            "doctor_beyond_paper_json must not create graph directory on an empty store"
        );

        let graph = panyaforge::graphrag::HippoDualGraph::default();
        panyaforge::graphrag::save_hippo_dual_graph(&paths, &graph)
            .expect("save_hippo_dual_graph should succeed");

        let bp_built = doctor_beyond_paper_json(&paths);
        assert_eq!(bp_built["hippo_dual_graph_built"], json!(true));
        assert_eq!(bp_built["hippo_phrases"], json!(0));
        assert_eq!(bp_built["hippo_passages"], json!(0));
        assert_eq!(bp_built["hippo_triples"], json!(0));
        assert_eq!(bp_built["hippo_synonym_edges"], json!(0));
        assert_eq!(bp_built["synaptic_weights_persisted"], json!(false));
        assert_eq!(bp_built["synaptic_tracked_edges"], json!(0));
        assert_eq!(bp_built["wave2_sufficiency_ready"], json!(true));
        assert_eq!(bp_built["prospective_prefetch_ready"], json!(true));
        assert!(
            !panyaforge::graphrag::synaptic_weights_path(&paths).exists(),
            "doctor_beyond_paper_json must not persist synaptic_weights.json after graph build"
        );

        let mut synaptic_store = panyaforge::graphrag::SynapticWeightStore::default();
        let edge_key = "default|passage:a|passage:b".to_string();
        synaptic_store.edges.insert(
            edge_key.clone(),
            panyaforge::graphrag::SynapticEdgeRecord {
                edge_key,
                node_a: "passage:a".to_string(),
                node_b: "passage:b".to_string(),
                namespace: "default".to_string(),
                multiplier: 1.25,
                ltp_count: 1,
                ltd_count: 0,
                last_updated: "2026-12-27T00:00:00Z".to_string(),
                last_reason: "doctor_test".to_string(),
            },
        );
        panyaforge::graphrag::save_synaptic_store(&paths, &synaptic_store)
            .expect("save_synaptic_store should succeed");

        let bp_synaptic = doctor_beyond_paper_json(&paths);
        assert_eq!(bp_synaptic["synaptic_weights_persisted"], json!(true));
        assert_eq!(bp_synaptic["synaptic_tracked_edges"], json!(1));
        assert_eq!(bp_synaptic["wave2_sufficiency_ready"], json!(true));
        assert_eq!(bp_synaptic["prospective_prefetch_ready"], json!(true));
    }

    #[test]
    fn cmd_doctor_creates_zero_files_when_sessions_exist_without_profile_json() {
        let dir = tempfile::tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let claude_dir = paths.sessions.join("claude");
        fs::create_dir_all(&claude_dir).expect("create sessions/claude dir");
        fs::write(
            claude_dir.join("sample.jsonl"),
            "{\"role\":\"user\",\"content\":\"hello\"}\n",
        )
        .expect("write sample session jsonl");

        fn collect_entries(dir: &Path, out: &mut Vec<PathBuf>) {
            let mut entries: Vec<PathBuf> = fs::read_dir(dir)
                .expect("read_dir")
                .map(|e| e.expect("dir entry").path())
                .collect();
            entries.sort();
            for path in entries {
                out.push(path.clone());
                if path.is_dir() {
                    collect_entries(&path, out);
                }
            }
        }

        let mut before = Vec::new();
        collect_entries(dir.path(), &mut before);
        assert!(!paths.profile_json.exists());

        cmd_doctor(&paths, true).expect("cmd_doctor should succeed");

        assert!(
            !paths.profile_json.exists(),
            "cmd_doctor must not create profile.json when sessions/ exists and profile.json is absent"
        );
        let mut after = Vec::new();
        collect_entries(dir.path(), &mut after);
        assert_eq!(
            after, before,
            "cmd_doctor must create zero files or directories under the store root"
        );
    }

    #[test]
    fn cli_parses_sync_readme_flags() {
        let cli = Cli::try_parse_from([
            "panyaforge",
            "sync-readme",
            "--check",
            "--json",
            "--status",
            "--root",
            "/tmp/panyaforge-repo",
        ])
        .expect("sync-readme flags should parse");
        match cli.command.expect("subcommand") {
            Commands::SyncReadme {
                check,
                json,
                status,
                root,
            } => {
                assert!(check);
                assert!(json);
                assert!(status);
                assert_eq!(root, Some(PathBuf::from("/tmp/panyaforge-repo")));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }
}
