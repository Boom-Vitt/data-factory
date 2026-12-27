use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

use crate::config::atomic_write;
use crate::types::{FinetuneBackend, FinetuneConfig, FinetuneMethod, FinetuneParadigm};

const DEFAULT_LORA_TARGET_MODULES: &[&str] = &[
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
];

#[derive(Debug, Clone)]
struct NormalizedParams {
    base_model: String,
    epochs: u32,
    learning_rate: f64,
    batch_size: u32,
    grad_accum: u32,
    max_seq_len: u32,
    lora_r: u32,
    lora_alpha: u32,
    lora_dropout: f64,
    quant_bits: u8,
    num_gpus: u32,
    is_qlora: bool,
    is_dora: bool,
    is_full: bool,
    dry_run: bool,
}

impl NormalizedParams {
    fn from_config(cfg: &FinetuneConfig) -> Result<Self> {
        let base_model = cfg.base_model.trim().to_string();
        if base_model.is_empty() {
            bail!("FinetuneConfig.base_model must not be empty");
        }
        let lr = if cfg.learning_rate.is_finite() && cfg.learning_rate > 0.0 {
            cfg.learning_rate
        } else {
            2e-4
        };
        let dropout = if cfg.lora_dropout.is_finite() {
            cfg.lora_dropout.clamp(0.0, 0.5)
        } else {
            0.05
        };
        let quant_bits = match cfg.quant_bits {
            4 | 8 => cfg.quant_bits,
            _ => 4,
        };
        let is_qlora = cfg.method == FinetuneMethod::Qlora;
        let is_dora = cfg.method == FinetuneMethod::Dora;
        let is_full = cfg.method == FinetuneMethod::Full;

        Ok(Self {
            base_model,
            epochs: cfg.epochs.max(1),
            learning_rate: lr,
            batch_size: cfg.batch_size.max(1),
            grad_accum: cfg.grad_accum.max(1),
            max_seq_len: cfg.max_seq_len.max(128),
            lora_r: cfg.lora_r.max(1),
            lora_alpha: cfg.lora_alpha.max(1),
            lora_dropout: dropout,
            quant_bits,
            num_gpus: cfg.num_gpus.max(1),
            is_qlora,
            is_dora,
            is_full,
            dry_run: cfg.dry_run,
        })
    }
}

/// Generate validated, copy-ready training config files and an executable `run_train.sh`
/// inside `export_dir` for every `FinetuneBackend` x `FinetuneMethod` x `FinetuneParadigm`.
///
/// Returns `(config_path, script_path, notes)`.
pub fn generate_training_artifacts(
    cfg: &FinetuneConfig,
    export_dir: &Path,
    train_path: &Path,
    val_path: &Path,
    output_dir: &Path,
) -> Result<(PathBuf, PathBuf, Vec<String>)> {
    let params = NormalizedParams::from_config(cfg)?;
    fs::create_dir_all(export_dir).with_context(|| {
        format!(
            "failed to create training export directory {}",
            export_dir.display()
        )
    })?;

    match cfg.backend {
        FinetuneBackend::Mlx => {
            generate_mlx(cfg, &params, export_dir, train_path, val_path, output_dir)
        }
        FinetuneBackend::Trl => {
            generate_trl(cfg, &params, export_dir, train_path, val_path, output_dir)
        }
        FinetuneBackend::Unsloth => {
            generate_unsloth(cfg, &params, export_dir, train_path, val_path, output_dir)
        }
        FinetuneBackend::LlamaFactory => {
            generate_llamafactory(cfg, &params, export_dir, train_path, val_path, output_dir)
        }
        FinetuneBackend::Axolotl => {
            generate_axolotl(cfg, &params, export_dir, train_path, val_path, output_dir)
        }
        FinetuneBackend::Torchtune => {
            generate_torchtune(cfg, &params, export_dir, train_path, val_path, output_dir)
        }
        FinetuneBackend::Verl => {
            generate_verl(cfg, &params, export_dir, train_path, val_path, output_dir)
        }
        FinetuneBackend::DeepSpeed => {
            generate_deepspeed(cfg, &params, export_dir, train_path, val_path, output_dir)
        }
        FinetuneBackend::MsSwift => {
            generate_ms_swift(cfg, &params, export_dir, train_path, val_path, output_dir)
        }
    }
}

// ---------------------------------------------------------------------------
// 1. MLX (Apple Silicon mlx_lm lora)
// ---------------------------------------------------------------------------

fn generate_mlx(
    cfg: &FinetuneConfig,
    p: &NormalizedParams,
    export_dir: &Path,
    train_path: &Path,
    val_path: &Path,
    output_dir: &Path,
) -> Result<(PathBuf, PathBuf, Vec<String>)> {
    let config_path = export_dir.join("mlx_config.yaml");
    let script_path = export_dir.join("run_train.sh");

    let fine_tune_type = match cfg.method {
        FinetuneMethod::Lora | FinetuneMethod::Qlora => "lora",
        FinetuneMethod::Dora => "dora",
        FinetuneMethod::Full => "full",
    };
    let num_layers: i32 = if p.is_full { -1 } else { 16 };
    let iters = estimate_iters(train_path, p.epochs, p.batch_size, p.grad_accum);
    let lora_scale = (p.lora_alpha as f64) / (p.lora_r as f64);
    let adapter_path = output_dir.join("adapters");
    let mask_prompt = !matches!(
        cfg.paradigm,
        FinetuneParadigm::Cpt | FinetuneParadigm::SftCompletions
    );

    let yaml = format!(
        "# Generated by PanyaForge — MLX (Apple Silicon mlx_lm lora)\n\
         # Paradigm: {paradigm} | Method: {method}\n\
         model: {model}\n\
         train: true\n\
         data: {data_dir}\n\
         fine_tune_type: {fine_tune_type}\n\
         num_layers: {num_layers}\n\
         batch_size: {batch_size}\n\
         iters: {iters}\n\
         val_batches: 25\n\
         learning_rate: {lr}\n\
         optimizer: adamw\n\
         steps_per_report: 10\n\
         steps_per_eval: 100\n\
         steps_per_save: 100\n\
         max_seq_length: {max_seq_len}\n\
         grad_checkpoint: true\n\
         grad_accumulation_steps: {grad_accum}\n\
         mask_prompt: {mask_prompt}\n\
         seed: 42\n\
         adapter_path: {adapter_path}\n\
         lora_parameters:\n\
           rank: {lora_r}\n\
           alpha: {lora_alpha}\n\
           scale: {lora_scale:.4}\n\
           dropout: {lora_dropout}\n",
        paradigm = cfg.paradigm.as_str(),
        method = cfg.method.as_str(),
        model = yaml_quote(&p.base_model),
        data_dir = yaml_quote(&path_str(export_dir)),
        fine_tune_type = fine_tune_type,
        num_layers = num_layers,
        batch_size = p.batch_size,
        iters = iters,
        lr = format_lr(p.learning_rate),
        max_seq_len = p.max_seq_len,
        grad_accum = p.grad_accum,
        mask_prompt = mask_prompt,
        adapter_path = yaml_quote(&path_str(&adapter_path)),
        lora_r = p.lora_r,
        lora_alpha = p.lora_alpha,
        lora_scale = lora_scale,
        lora_dropout = p.lora_dropout,
    );
    atomic_write(&config_path, yaml.as_bytes())?;

    let script = format!(
        "#!/usr/bin/env bash\n\
         set -euo pipefail\n\
         \n\
         SCRIPT_DIR=\"$(cd \"$(dirname \"${{BASH_SOURCE[0]}}\")\" && pwd)\"\n\
         PYTHON=\"${{PYTHON:-python3}}\"\n\
         DRY_RUN=\"${{DRY_RUN:-{dry_run}}}\"\n\
         DATA_DIR={data_dir}\n\
         TRAIN_SRC={train_src}\n\
         VAL_SRC={val_src}\n\
         ADAPTER_DIR={adapter_dir}\n\
         CONFIG_FILE=\"$SCRIPT_DIR/mlx_config.yaml\"\n\
         \n\
         mkdir -p \"$ADAPTER_DIR\"\n\
         \n\
         # MLX expects train.jsonl and valid.jsonl inside DATA_DIR.\n\
         if [[ -f \"$TRAIN_SRC\" && ! -e \"$DATA_DIR/train.jsonl\" ]]; then\n\
           ln -sf \"$TRAIN_SRC\" \"$DATA_DIR/train.jsonl\"\n\
         fi\n\
         if [[ -f \"$VAL_SRC\" && ! -e \"$DATA_DIR/valid.jsonl\" ]]; then\n\
           ln -sf \"$VAL_SRC\" \"$DATA_DIR/valid.jsonl\"\n\
         fi\n\
         \n\
         CMD=(\"$PYTHON\" -m mlx_lm lora --config \"$CONFIG_FILE\")\n\
         echo \"[PanyaForge/MLX] Running: ${{CMD[*]}}\"\n\
         if [[ \"$DRY_RUN\" == \"1\" ]]; then\n\
           echo \"[PanyaForge/MLX] DRY_RUN=1 — skipping execution.\"\n\
           exit 0\n\
         fi\n\
         \"${{CMD[@]}}\"\n\
         \n\
         # Optional: fuse LoRA adapters into standalone MLX weights:\n\
         # \"$PYTHON\" -m mlx_lm fuse --model {model} --adapter-path \"$ADAPTER_DIR\" --save-path {fused_dir}\n",
        dry_run = if p.dry_run { "1" } else { "0" },
        data_dir = shell_quote(&path_str(export_dir)),
        train_src = shell_quote(&path_str(train_path)),
        val_src = shell_quote(&path_str(val_path)),
        adapter_dir = shell_quote(&path_str(&adapter_path)),
        model = shell_quote(&p.base_model),
        fused_dir = shell_quote(&path_str(&output_dir.join("fused"))),
    );
    write_executable_script(&script_path, &script)?;

    let mut notes = vec![
        "MLX requires `train.jsonl` and `valid.jsonl` inside the data directory; `run_train.sh` automatically symlinks (or you can copy) `val.jsonl` -> `valid.jsonl` before launching `mlx_lm lora`.".to_string(),
        format!(
            "Apple Silicon MLX configured with fine_tune_type={} (iters={}, rank={}, alpha={}, dropout={}).",
            fine_tune_type, iters, p.lora_r, p.lora_alpha, p.lora_dropout
        ),
    ];
    if p.is_qlora {
        notes.push(
            "For QLoRA on Apple Silicon, use a 4-bit quantized MLX base model (e.g. `mlx-community/*-4bit`) so `mlx_lm lora` trains LoRA adapters on 4-bit weights.".to_string(),
        );
    }
    match cfg.paradigm {
        FinetuneParadigm::VisionOcr => notes.push(
            "Vision/OCR paradigm on Apple Silicon: install `mlx-vlm` (`pip install -U mlx-vlm`) for multimodal LoRA fine-tuning.".to_string(),
        ),
        FinetuneParadigm::SpeechAsr => notes.push(
            "Speech/ASR paradigm on Apple Silicon: consider `mlx-whisper` or `ms-swift` for Whisper/audio fine-tuning.".to_string(),
        ),
        FinetuneParadigm::Dpo
        | FinetuneParadigm::Orpo
        | FinetuneParadigm::Simpo
        | FinetuneParadigm::Kto
        | FinetuneParadigm::Grpo => notes.push(format!(
            "Paradigm `{}` is preference/RL alignment; `mlx_lm lora` natively runs SFT/CPT — for full {} optimization consider TRL, Unsloth, LlamaFactory, or ms-swift.",
            cfg.paradigm.as_str(),
            cfg.paradigm.as_str()
        )),
        _ => {}
    }

    Ok((config_path, script_path, notes))
}

// ---------------------------------------------------------------------------
// 2. HuggingFace TRL (SFT / DPO / ORPO / CPO(SimPO) / KTO / GRPO)
// ---------------------------------------------------------------------------

fn trl_trainer_name(paradigm: FinetuneParadigm) -> &'static str {
    match paradigm {
        FinetuneParadigm::Dpo => "DPOTrainer",
        FinetuneParadigm::Orpo => "ORPOTrainer",
        FinetuneParadigm::Simpo => "CPOTrainer",
        FinetuneParadigm::Kto => "KTOTrainer",
        FinetuneParadigm::Grpo => "GRPOTrainer",
        FinetuneParadigm::SftChatml
        | FinetuneParadigm::SftSharegpt
        | FinetuneParadigm::SftAlpaca
        | FinetuneParadigm::SftCompletions
        | FinetuneParadigm::Cpt
        | FinetuneParadigm::ToolCalling
        | FinetuneParadigm::Router
        | FinetuneParadigm::Embeddings
        | FinetuneParadigm::VisionOcr
        | FinetuneParadigm::SpeechAsr => "SFTTrainer",
    }
}

fn trl_config_class(trainer: &str) -> &'static str {
    match trainer {
        "DPOTrainer" => "DPOConfig",
        "ORPOTrainer" => "ORPOConfig",
        "CPOTrainer" => "CPOConfig",
        "KTOTrainer" => "KTOConfig",
        "GRPOTrainer" => "GRPOConfig",
        _ => "SFTConfig",
    }
}

fn build_peft_json(p: &NormalizedParams) -> Value {
    if p.is_full {
        json!({
            "enabled": false,
            "peft_type": Value::Null,
        })
    } else {
        json!({
            "enabled": true,
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": p.lora_r,
            "lora_alpha": p.lora_alpha,
            "lora_dropout": p.lora_dropout,
            "use_dora": p.is_dora,
            "bias": "none",
            "target_modules": DEFAULT_LORA_TARGET_MODULES,
        })
    }
}

fn build_bnb_quant_json(p: &NormalizedParams) -> Value {
    if p.is_qlora {
        json!({
            "enabled": true,
            "library": "bitsandbytes",
            "load_in_4bit": true,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": "bfloat16",
            "bnb_4bit_use_double_quant": true,
            "quant_bits": p.quant_bits,
        })
    } else {
        json!({
            "enabled": false,
            "library": "bitsandbytes",
            "load_in_4bit": false,
        })
    }
}

fn generate_trl(
    cfg: &FinetuneConfig,
    p: &NormalizedParams,
    export_dir: &Path,
    train_path: &Path,
    val_path: &Path,
    output_dir: &Path,
) -> Result<(PathBuf, PathBuf, Vec<String>)> {
    let config_path = export_dir.join("trl_config.json");
    let script_path = export_dir.join("run_train.sh");
    let trainer = trl_trainer_name(cfg.paradigm);
    let trainer_cfg_cls = trl_config_class(trainer);

    let mut trainer_specific = serde_json::Map::new();
    match cfg.paradigm {
        FinetuneParadigm::Dpo => {
            trainer_specific.insert("beta".to_string(), json!(0.1));
            trainer_specific.insert("loss_type".to_string(), json!("sigmoid"));
            trainer_specific.insert("max_length".to_string(), json!(p.max_seq_len));
        }
        FinetuneParadigm::Orpo => {
            trainer_specific.insert("beta".to_string(), json!(0.1));
            trainer_specific.insert("max_length".to_string(), json!(p.max_seq_len));
        }
        FinetuneParadigm::Simpo => {
            trainer_specific.insert("loss_type".to_string(), json!("simpo"));
            trainer_specific.insert("cpo_alpha".to_string(), json!(0.0));
            trainer_specific.insert("simpo_gamma".to_string(), json!(0.5));
            trainer_specific.insert("beta".to_string(), json!(2.0));
            trainer_specific.insert("max_length".to_string(), json!(p.max_seq_len));
        }
        FinetuneParadigm::Kto => {
            trainer_specific.insert("beta".to_string(), json!(0.1));
            trainer_specific.insert("desirable_weight".to_string(), json!(1.0));
            trainer_specific.insert("undesirable_weight".to_string(), json!(1.0));
            trainer_specific.insert("max_length".to_string(), json!(p.max_seq_len));
        }
        FinetuneParadigm::Grpo => {
            trainer_specific.insert("num_generations".to_string(), json!(4));
            trainer_specific.insert("max_prompt_length".to_string(), json!((p.max_seq_len / 2).max(128)));
            trainer_specific.insert("max_completion_length".to_string(), json!((p.max_seq_len / 2).max(128)));
            trainer_specific.insert("beta".to_string(), json!(0.04));
        }
        _ => {
            trainer_specific.insert("max_length".to_string(), json!(p.max_seq_len));
            trainer_specific.insert("packing".to_string(), json!(matches!(cfg.paradigm, FinetuneParadigm::Cpt)));
        }
    }

    let doc = json!({
        "backend": "trl",
        "trainer": trainer,
        "trainer_config_class": trainer_cfg_cls,
        "paradigm": cfg.paradigm.as_str(),
        "method": cfg.method.as_str(),
        "model_name_or_path": p.base_model,
        "train_file": path_str(train_path),
        "eval_file": path_str(val_path),
        "output_dir": path_str(output_dir),
        "num_gpus": p.num_gpus,
        "bf16": true,
        "fp16": false,
        "peft": build_peft_json(p),
        "quantization": build_bnb_quant_json(p),
        "training_args": {
            "num_train_epochs": p.epochs,
            "per_device_train_batch_size": p.batch_size,
            "per_device_eval_batch_size": p.batch_size,
            "gradient_accumulation_steps": p.grad_accum,
            "learning_rate": p.learning_rate,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.05,
            "weight_decay": 0.01,
            "max_grad_norm": if p.is_qlora { 0.3 } else { 1.0 },
            "bf16": true,
            "fp16": false,
            "gradient_checkpointing": true,
            "gradient_checkpointing_kwargs": {
                "use_reentrant": false
            },
            "optim": if p.is_qlora { "paged_adamw_8bit" } else { "adamw_torch" },
            "logging_steps": 10,
            "eval_strategy": "steps",
            "eval_steps": 100,
            "save_strategy": "steps",
            "save_steps": 100,
            "save_total_limit": 3,
            "report_to": "none",
            "seed": 42,
        },
        "trainer_specific": trainer_specific,
    });
    write_pretty_json(&config_path, &doc)?;

    let launcher = if p.num_gpus > 1 {
        format!("accelerate launch --num_processes {}", p.num_gpus)
    } else {
        "\"$PYTHON\"".to_string()
    };

    let script = format!(
        "#!/usr/bin/env bash\n\
         set -euo pipefail\n\
         \n\
         SCRIPT_DIR=\"$(cd \"$(dirname \"${{BASH_SOURCE[0]}}\")\" && pwd)\"\n\
         PYTHON=\"${{PYTHON:-python3}}\"\n\
         DRY_RUN=\"${{DRY_RUN:-{dry_run}}}\"\n\
         CONFIG_FILE=\"$SCRIPT_DIR/trl_config.json\"\n\
         RUNNER=\"$SCRIPT_DIR/.run_trl_runner.py\"\n\
         \n\
         cat > \"$RUNNER\" <<'PY'\n\
         import json, os, sys\n\
         import torch\n\
         from datasets import load_dataset\n\
         from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig\n\
         import trl\n\
         \n\
         with open(sys.argv[1], 'r', encoding='utf-8') as f:\n\
             cfg = json.load(f)\n\
         \n\
         os.makedirs(cfg['output_dir'], exist_ok=True)\n\
         tokenizer = AutoTokenizer.from_pretrained(cfg['model_name_or_path'], trust_remote_code=True)\n\
         if tokenizer.pad_token is None:\n\
             tokenizer.pad_token = tokenizer.eos_token\n\
         \n\
         model_kwargs = {{'torch_dtype': torch.bfloat16, 'trust_remote_code': True}}\n\
         q = cfg.get('quantization', {{}})\n\
         if q.get('enabled') and q.get('load_in_4bit'):\n\
             model_kwargs['quantization_config'] = BitsAndBytesConfig(\n\
                 load_in_4bit=True,\n\
                 bnb_4bit_quant_type=q.get('bnb_4bit_quant_type', 'nf4'),\n\
                 bnb_4bit_compute_dtype=torch.bfloat16,\n\
                 bnb_4bit_use_double_quant=q.get('bnb_4bit_use_double_quant', True),\n\
             )\n\
             if cfg.get('num_gpus', 1) == 1:\n\
                 model_kwargs['device_map'] = 'auto'\n\
         \n\
         model = AutoModelForCausalLM.from_pretrained(cfg['model_name_or_path'], **model_kwargs)\n\
         if cfg.get('training_args', {{}}).get('gradient_checkpointing'):\n\
             model.config.use_cache = False\n\
         peft_config = None\n\
         p = cfg.get('peft', {{}})\n\
         if p.get('enabled'):\n\
             from peft import LoraConfig\n\
             peft_config = LoraConfig(\n\
                 r=p['r'],\n\
                 lora_alpha=p['lora_alpha'],\n\
                 lora_dropout=p['lora_dropout'],\n\
                 use_dora=p.get('use_dora', False),\n\
                 bias=p.get('bias', 'none'),\n\
                 task_type=p.get('task_type', 'CAUSAL_LM'),\n\
                 target_modules=p['target_modules'],\n\
             )\n\
         \n\
         train_ds = load_dataset('json', data_files=cfg['train_file'], split='train')\n\
         eval_ds = load_dataset('json', data_files=cfg['eval_file'], split='train') if os.path.exists(cfg['eval_file']) and os.path.getsize(cfg['eval_file']) > 0 else None\n\
         \n\
         t_args = dict(cfg['training_args'])\n\
         t_args['output_dir'] = cfg['output_dir']\n\
         t_args.update(cfg.get('trainer_specific', {{}}))\n\
         if eval_ds is None:\n\
             t_args['eval_strategy'] = 'no'\n\
         \n\
         cfg_cls = getattr(trl, cfg['trainer_config_class'])\n\
         trainer_cls = getattr(trl, cfg['trainer'])\n\
         training_args = cfg_cls(**t_args)\n\
         \n\
         kwargs = dict(model=model, args=training_args, train_dataset=train_ds, eval_dataset=eval_ds, processing_class=tokenizer)\n\
         if peft_config is not None:\n\
             kwargs['peft_config'] = peft_config\n\
         if cfg['trainer'] == 'GRPOTrainer':\n\
             def length_reward(completions, **kw):\n\
                 return [1.0 if (c and len(str(c).strip()) > 0) else 0.0 for c in completions]\n\
             kwargs['reward_funcs'] = [length_reward]\n\
         \n\
         trainer = trainer_cls(**kwargs)\n\
         trainer.train()\n\
         trainer.save_model(cfg['output_dir'])\n\
         tokenizer.save_pretrained(cfg['output_dir'])\n\
         PY\n\
         \n\
         mkdir -p {output_dir}\n\
         echo \"[PanyaForge/TRL] Trainer={trainer} Method={method} Config=$CONFIG_FILE\"\n\
         if [[ \"$DRY_RUN\" == \"1\" ]]; then\n\
           echo \"[PanyaForge/TRL] DRY_RUN=1 — skipping execution.\"\n\
           exit 0\n\
         fi\n\
         {launcher} \"$RUNNER\" \"$CONFIG_FILE\"\n",
        dry_run = if p.dry_run { "1" } else { "0" },
        output_dir = shell_quote(&path_str(output_dir)),
        trainer = trainer,
        method = cfg.method.as_str(),
        launcher = launcher,
    );
    write_executable_script(&script_path, &script)?;

    let mut notes = vec![
        format!(
            "TRL selected `{}` (`{}`) with bf16 precision for paradigm `{}`.",
            trainer,
            trainer_cfg_cls,
            cfg.paradigm.as_str()
        ),
        "Requires `pip install -U trl peft transformers datasets accelerate bitsandbytes` on NVIDIA RTX/CUDA GPUs.".to_string(),
    ];
    if p.is_qlora {
        notes.push(
            "QLoRA enabled with bitsandbytes 4-bit NF4 double quantization (`bnb_4bit_compute_dtype=bfloat16`) for NVIDIA RTX VRAM efficiency.".to_string(),
        );
    }
    if cfg.paradigm == FinetuneParadigm::Simpo {
        notes.push(
            "SimPO maps to TRL `CPOTrainer` with `loss_type=\"simpo\"` and `cpo_alpha=0.0`.".to_string(),
        );
    }
    if cfg.paradigm == FinetuneParadigm::Grpo {
        notes.push(
            "GRPOTrainer includes a placeholder `length_reward`; replace it with your task verifier reward function before production RLVR runs.".to_string(),
        );
    }
    if cfg.paradigm == FinetuneParadigm::Embeddings {
        notes.push(
            "For dense retrieval embeddings/rerankers, consider `sentence-transformers` `SentenceTransformerTrainer` with `MultipleNegativesRankingLoss`.".to_string(),
        );
    }

    Ok((config_path, script_path, notes))
}

// ---------------------------------------------------------------------------
// 3. Unsloth (FastLanguageModel / FastVisionModel on NVIDIA RTX)
// ---------------------------------------------------------------------------

fn generate_unsloth(
    cfg: &FinetuneConfig,
    p: &NormalizedParams,
    export_dir: &Path,
    train_path: &Path,
    val_path: &Path,
    output_dir: &Path,
) -> Result<(PathBuf, PathBuf, Vec<String>)> {
    let config_path = export_dir.join("unsloth_config.json");
    let script_path = export_dir.join("run_train.sh");

    let trainer = trl_trainer_name(cfg.paradigm);
    let trainer_cfg_cls = trl_config_class(trainer);
    let model_class = if cfg.paradigm == FinetuneParadigm::VisionOcr {
        "FastVisionModel"
    } else {
        "FastLanguageModel"
    };
    let template = infer_model_template(&p.base_model);

    let doc = json!({
        "backend": "unsloth",
        "model_class": model_class,
        "FastLanguageModel": model_class == "FastLanguageModel",
        "trainer": trainer,
        "trainer_config_class": trainer_cfg_cls,
        "paradigm": cfg.paradigm.as_str(),
        "method": cfg.method.as_str(),
        "model_name": p.base_model,
        "max_seq_length": p.max_seq_len,
        "dtype": Value::Null,
        "load_in_4bit": p.is_qlora,
        "full_finetuning": p.is_full,
        "r": p.lora_r,
        "lora_alpha": p.lora_alpha,
        "lora_dropout": 0.0,
        "requested_lora_dropout": p.lora_dropout,
        "use_dora": p.is_dora,
        "target_modules": DEFAULT_LORA_TARGET_MODULES,
        "use_gradient_checkpointing": "unsloth",
        "chat_template": template,
        "train_file": path_str(train_path),
        "eval_file": path_str(val_path),
        "output_dir": path_str(output_dir),
        "training_args": {
            "num_train_epochs": p.epochs,
            "per_device_train_batch_size": p.batch_size,
            "gradient_accumulation_steps": p.grad_accum,
            "learning_rate": p.learning_rate,
            "lr_scheduler_type": "cosine",
            "warmup_steps": 10,
            "weight_decay": 0.01,
            "max_grad_norm": if p.is_qlora { 0.3 } else { 1.0 },
            "gradient_checkpointing": true,
            "gradient_checkpointing_kwargs": {
                "use_reentrant": false
            },
            "optim": if p.is_qlora { "paged_adamw_8bit" } else { "adamw_torch" },
            "bf16": true,
            "fp16": false,
            "logging_steps": 10,
            "save_steps": 100,
            "seed": 42,
            "report_to": "none",
        },
        "gguf_export_hint": "q4_k_m",
    });
    write_pretty_json(&config_path, &doc)?;

    let script = format!(
        "#!/usr/bin/env bash\n\
         set -euo pipefail\n\
         \n\
         SCRIPT_DIR=\"$(cd \"$(dirname \"${{BASH_SOURCE[0]}}\")\" && pwd)\"\n\
         PYTHON=\"${{PYTHON:-python3}}\"\n\
         DRY_RUN=\"${{DRY_RUN:-{dry_run}}}\"\n\
         CONFIG_FILE=\"$SCRIPT_DIR/unsloth_config.json\"\n\
         RUNNER=\"$SCRIPT_DIR/.run_unsloth_runner.py\"\n\
         \n\
         cat > \"$RUNNER\" <<'PY'\n\
         import json, os, sys\n\
         from datasets import load_dataset\n\
         import unsloth\n\
         from unsloth import FastLanguageModel\n\
         import trl\n\
         \n\
         with open(sys.argv[1], 'r', encoding='utf-8') as f:\n\
             cfg = json.load(f)\n\
         \n\
         os.makedirs(cfg['output_dir'], exist_ok=True)\n\
         loader = getattr(unsloth, cfg.get('model_class', 'FastLanguageModel'), FastLanguageModel)\n\
         model, tokenizer = loader.from_pretrained(\n\
             model_name=cfg['model_name'],\n\
             max_seq_length=cfg['max_seq_length'],\n\
             dtype=cfg['dtype'],\n\
             load_in_4bit=cfg['load_in_4bit'],\n\
             full_finetuning=cfg.get('full_finetuning', False),\n\
         )\n\
         if not cfg.get('full_finetuning', False):\n\
             model = loader.get_peft_model(\n\
                 model,\n\
                 r=cfg['r'],\n\
                 lora_alpha=cfg['lora_alpha'],\n\
                 lora_dropout=cfg.get('lora_dropout', 0.0),\n\
                 target_modules=cfg['target_modules'],\n\
                 bias='none',\n\
                 use_gradient_checkpointing=cfg.get('use_gradient_checkpointing', 'unsloth'),\n\
                 random_state=42,\n\
             )\n\
         \n\
         train_ds = load_dataset('json', data_files=cfg['train_file'], split='train')\n\
         eval_ds = load_dataset('json', data_files=cfg['eval_file'], split='train') if os.path.exists(cfg['eval_file']) and os.path.getsize(cfg['eval_file']) > 0 else None\n\
         t_args = dict(cfg['training_args'])\n\
         t_args['output_dir'] = cfg['output_dir']\n\
         cfg_cls = getattr(trl, cfg['trainer_config_class'])\n\
         trainer_cls = getattr(trl, cfg['trainer'])\n\
         kwargs = dict(model=model, args=cfg_cls(**t_args), train_dataset=train_ds, eval_dataset=eval_ds, processing_class=tokenizer)\n\
         if cfg['trainer'] == 'GRPOTrainer':\n\
             kwargs['reward_funcs'] = [lambda completions, **kw: [1.0 if str(c).strip() else 0.0 for c in completions]]\n\
         trainer = trainer_cls(**kwargs)\n\
         trainer.train()\n\
         model.save_pretrained(cfg['output_dir'])\n\
         tokenizer.save_pretrained(cfg['output_dir'])\n\
         PY\n\
         \n\
         mkdir -p {output_dir}\n\
         echo \"[PanyaForge/Unsloth] ModelClass={model_class} Trainer={trainer} Config=$CONFIG_FILE\"\n\
         if [[ \"$DRY_RUN\" == \"1\" ]]; then\n\
           echo \"[PanyaForge/Unsloth] DRY_RUN=1 — skipping execution.\"\n\
           exit 0\n\
         fi\n\
         \"$PYTHON\" \"$RUNNER\" \"$CONFIG_FILE\"\n",
        dry_run = if p.dry_run { "1" } else { "0" },
        output_dir = shell_quote(&path_str(output_dir)),
        model_class = model_class,
        trainer = trainer,
    );
    write_executable_script(&script_path, &script)?;

    let mut notes = vec![
        format!(
            "Unsloth configured with `{}` + `{}` (`load_in_4bit={}`, `r={}`, `lora_alpha={}`, `max_seq_length={}`).",
            model_class, trainer, p.is_qlora, p.lora_r, p.lora_alpha, p.max_seq_len
        ),
        "Unsloth sets `lora_dropout=0.0` for fused Triton kernel speedup on NVIDIA RTX GPUs (up to 2x faster, ~60% lower VRAM).".to_string(),
    ];
    if p.num_gpus > 1 {
        notes.push(
            "Open-source Unsloth targets single NVIDIA RTX GPU runs; for multi-GPU scaling consider DeepSpeed, LlamaFactory, Axolotl, or verl.".to_string(),
        );
    }

    Ok((config_path, script_path, notes))
}

// ---------------------------------------------------------------------------
// 4. LLaMA-Factory (dataset_info.json + llamafactory_train.yaml)
// ---------------------------------------------------------------------------

fn llamafactory_stage(paradigm: FinetuneParadigm) -> &'static str {
    match paradigm {
        FinetuneParadigm::Cpt => "pt",
        FinetuneParadigm::Dpo | FinetuneParadigm::Simpo => "dpo",
        FinetuneParadigm::Orpo => "orpo",
        FinetuneParadigm::Kto => "kto",
        FinetuneParadigm::SftChatml
        | FinetuneParadigm::SftSharegpt
        | FinetuneParadigm::SftAlpaca
        | FinetuneParadigm::SftCompletions
        | FinetuneParadigm::Grpo
        | FinetuneParadigm::ToolCalling
        | FinetuneParadigm::Router
        | FinetuneParadigm::Embeddings
        | FinetuneParadigm::VisionOcr
        | FinetuneParadigm::SpeechAsr => "sft",
    }
}

fn llamafactory_dataset_entry(paradigm: FinetuneParadigm, file_name: &str) -> Value {
    match paradigm {
        FinetuneParadigm::SftChatml
        | FinetuneParadigm::ToolCalling
        | FinetuneParadigm::Grpo
        | FinetuneParadigm::Router
        | FinetuneParadigm::Embeddings => json!({
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {
                "messages": "messages"
            },
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system"
            }
        }),
        FinetuneParadigm::SftSharegpt => json!({
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {
                "messages": "conversations"
            },
            "tags": {
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt",
                "system_tag": "system"
            }
        }),
        FinetuneParadigm::SftAlpaca => json!({
            "file_name": file_name,
            "formatting": "alpaca",
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output"
            }
        }),
        FinetuneParadigm::SftCompletions => json!({
            "file_name": file_name,
            "formatting": "alpaca",
            "columns": {
                "prompt": "prompt",
                "response": "completion"
            }
        }),
        FinetuneParadigm::Dpo | FinetuneParadigm::Orpo | FinetuneParadigm::Simpo => json!({
            "file_name": file_name,
            "ranking": true,
            "columns": {
                "prompt": "prompt",
                "chosen": "chosen",
                "rejected": "rejected"
            }
        }),
        FinetuneParadigm::Kto => json!({
            "file_name": file_name,
            "columns": {
                "prompt": "prompt",
                "response": "completion",
                "kto_tag": "label"
            }
        }),
        FinetuneParadigm::Cpt => json!({
            "file_name": file_name,
            "columns": {
                "prompt": "text"
            }
        }),
        FinetuneParadigm::VisionOcr => json!({
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {
                "messages": "messages",
                "images": "images"
            },
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system"
            }
        }),
        FinetuneParadigm::SpeechAsr => json!({
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {
                "messages": "messages",
                "audios": "audios"
            },
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system"
            }
        }),
    }
}

fn generate_llamafactory(
    cfg: &FinetuneConfig,
    p: &NormalizedParams,
    export_dir: &Path,
    train_path: &Path,
    val_path: &Path,
    output_dir: &Path,
) -> Result<(PathBuf, PathBuf, Vec<String>)> {
    let dataset_info_path = export_dir.join("dataset_info.json");
    let config_path = export_dir.join("llamafactory_train.yaml");
    let script_path = export_dir.join("run_train.sh");

    let train_file_name = train_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("train.jsonl");
    let val_file_name = val_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("val.jsonl");

    let dataset_info = json!({
        "panyaforge_train": llamafactory_dataset_entry(cfg.paradigm, train_file_name),
        "panyaforge_val": llamafactory_dataset_entry(cfg.paradigm, val_file_name),
    });
    write_pretty_json(&dataset_info_path, &dataset_info)?;

    let stage = llamafactory_stage(cfg.paradigm);
    let finetuning_type = if p.is_full { "full" } else { "lora" };
    let template = infer_model_template(&p.base_model);

    let mut extra_sections = String::new();
    if !p.is_full {
        extra_sections.push_str(&format!(
            "lora_rank: {}\n\
             lora_alpha: {}\n\
             lora_dropout: {}\n\
             lora_target: all\n\
             use_dora: {}\n",
            p.lora_r, p.lora_alpha, p.lora_dropout, p.is_dora
        ));
    }
    if p.is_qlora {
        extra_sections.push_str(&format!(
            "quantization_bit: {}\n\
             quantization_method: bitsandbytes\n\
             double_quantization: true\n",
            p.quant_bits
        ));
    }
    let optim = if p.is_qlora {
        "paged_adamw_8bit"
    } else {
        "adamw_torch"
    };
    match cfg.paradigm {
        FinetuneParadigm::Dpo => {
            extra_sections.push_str("pref_beta: 0.1\npref_loss: sigmoid\n");
        }
        FinetuneParadigm::Orpo => {
            extra_sections.push_str("pref_beta: 0.1\npref_loss: orpo\n");
        }
        FinetuneParadigm::Simpo => {
            extra_sections.push_str("pref_beta: 2.0\npref_loss: simpo\n");
        }
        FinetuneParadigm::Kto => {
            extra_sections.push_str("pref_beta: 0.1\n");
        }
        _ => {}
    }

    let yaml = format!(
        "# Generated by PanyaForge — LLaMA-Factory\n\
         # Paradigm: {paradigm} | Method: {method}\n\
         ### model\n\
         model_name_or_path: {model}\n\
         trust_remote_code: true\n\
         flash_attn: auto\n\
         \n\
         ### method\n\
         stage: {stage}\n\
         do_train: true\n\
         do_eval: true\n\
         finetuning_type: {finetuning_type}\n\
         {extra}\
         \n\
         ### dataset\n\
         dataset_dir: {dataset_dir}\n\
         dataset: panyaforge_train\n\
         eval_dataset: panyaforge_val\n\
         template: {template}\n\
         cutoff_len: {max_seq_len}\n\
         overwrite_cache: true\n\
         preprocessing_num_workers: 4\n\
         \n\
         ### output\n\
         output_dir: {output_dir}\n\
         logging_steps: 10\n\
         save_steps: 100\n\
         plot_loss: true\n\
         overwrite_output_dir: true\n\
         \n\
         ### train\n\
         per_device_train_batch_size: {batch_size}\n\
         per_device_eval_batch_size: {batch_size}\n\
         gradient_accumulation_steps: {grad_accum}\n\
         learning_rate: {lr}\n\
         num_train_epochs: {epochs}.0\n\
         lr_scheduler_type: cosine\n\
         warmup_ratio: 0.05\n\
         bf16: true\n\
         gradient_checkpointing: true\n\
         optim: {optim}\n\
         eval_strategy: steps\n\
         eval_steps: 100\n\
         ddp_timeout: 180000000\n",
        paradigm = cfg.paradigm.as_str(),
        method = cfg.method.as_str(),
        model = yaml_quote(&p.base_model),
        stage = stage,
        finetuning_type = finetuning_type,
        extra = extra_sections,
        dataset_dir = yaml_quote(&path_str(export_dir)),
        template = template,
        max_seq_len = p.max_seq_len,
        output_dir = yaml_quote(&path_str(output_dir)),
        batch_size = p.batch_size,
        grad_accum = p.grad_accum,
        lr = format_lr(p.learning_rate),
        epochs = p.epochs,
        optim = optim,
    );
    atomic_write(&config_path, yaml.as_bytes())?;

    let script = format!(
        "#!/usr/bin/env bash\n\
         set -euo pipefail\n\
         \n\
         SCRIPT_DIR=\"$(cd \"$(dirname \"${{BASH_SOURCE[0]}}\")\" && pwd)\"\n\
         DRY_RUN=\"${{DRY_RUN:-{dry_run}}}\"\n\
         CONFIG_FILE=\"$SCRIPT_DIR/llamafactory_train.yaml\"\n\
         export FORCE_TORCHRUN=1\n\
         export NPROC_PER_NODE=\"${{NPROC_PER_NODE:-{num_gpus}}}\"\n\
         \n\
         mkdir -p {output_dir}\n\
         echo \"[PanyaForge/LLaMA-Factory] stage={stage} template={template} gpus=$NPROC_PER_NODE\"\n\
         if [[ \"$DRY_RUN\" == \"1\" ]]; then\n\
           echo \"[PanyaForge/LLaMA-Factory] DRY_RUN=1 — skipping execution.\"\n\
           exit 0\n\
         fi\n\
         llamafactory-cli train \"$CONFIG_FILE\"\n",
        dry_run = if p.dry_run { "1" } else { "0" },
        num_gpus = p.num_gpus,
        output_dir = shell_quote(&path_str(output_dir)),
        stage = stage,
        template = template,
    );
    write_executable_script(&script_path, &script)?;

    let mut notes = vec![
        format!(
            "Generated both `dataset_info.json` and `llamafactory_train.yaml` (stage=`{}`, finetuning_type=`{}`, template=`{}`).",
            stage, finetuning_type, template
        ),
        "Requires `pip install -U llamafactory` (or `pip install -e '.[torch,metrics,bitsandbytes]'`).".to_string(),
    ];
    if cfg.paradigm == FinetuneParadigm::Orpo {
        notes.push(
            "In LLaMA-Factory >= 0.9, ORPO can also be invoked with `stage: dpo` + `pref_loss: orpo` if your version rejects `stage: orpo`.".to_string(),
        );
    }
    if cfg.paradigm == FinetuneParadigm::Grpo {
        notes.push(
            "LLaMA-Factory runs SFT/DPO/ORPO/KTO/PT natively; for full GRPO/RLVR rollout training consider `verl` or `ms-swift`.".to_string(),
        );
    }

    Ok((config_path, script_path, notes))
}

// ---------------------------------------------------------------------------
// 5. Axolotl (axolotl_config.yml)
// ---------------------------------------------------------------------------

fn axolotl_dataset_type(paradigm: FinetuneParadigm) -> &'static str {
    match paradigm {
        FinetuneParadigm::SftChatml
        | FinetuneParadigm::ToolCalling
        | FinetuneParadigm::Grpo
        | FinetuneParadigm::VisionOcr
        | FinetuneParadigm::SpeechAsr => "chat_template",
        FinetuneParadigm::SftSharegpt => "sharegpt",
        FinetuneParadigm::SftAlpaca
        | FinetuneParadigm::Router
        | FinetuneParadigm::Embeddings => "alpaca",
        FinetuneParadigm::SftCompletions | FinetuneParadigm::Cpt => "completion",
        FinetuneParadigm::Dpo
        | FinetuneParadigm::Orpo
        | FinetuneParadigm::Simpo
        | FinetuneParadigm::Kto => "chat_template.default",
    }
}

fn axolotl_rl_mode(paradigm: FinetuneParadigm) -> Option<&'static str> {
    match paradigm {
        FinetuneParadigm::Dpo => Some("dpo"),
        FinetuneParadigm::Orpo => Some("orpo"),
        FinetuneParadigm::Simpo => Some("simpo"),
        FinetuneParadigm::Kto => Some("kto"),
        FinetuneParadigm::Grpo => Some("grpo"),
        _ => None,
    }
}

fn generate_axolotl(
    cfg: &FinetuneConfig,
    p: &NormalizedParams,
    export_dir: &Path,
    train_path: &Path,
    val_path: &Path,
    output_dir: &Path,
) -> Result<(PathBuf, PathBuf, Vec<String>)> {
    let config_path = export_dir.join("axolotl_config.yml");
    let script_path = export_dir.join("run_train.sh");

    let rl_mode = axolotl_rl_mode(cfg.paradigm);
    let ds_type = axolotl_dataset_type(cfg.paradigm);
    let sample_packing = rl_mode.is_none()
        && !matches!(
            cfg.paradigm,
            FinetuneParadigm::VisionOcr | FinetuneParadigm::SpeechAsr
        );

    let adapter_block = match cfg.method {
        FinetuneMethod::Qlora => format!(
            "adapter: qlora\n\
             lora_r: {}\n\
             lora_alpha: {}\n\
             lora_dropout: {}\n\
             lora_target_linear: true\n",
            p.lora_r, p.lora_alpha, p.lora_dropout
        ),
        FinetuneMethod::Lora => format!(
            "adapter: lora\n\
             lora_r: {}\n\
             lora_alpha: {}\n\
             lora_dropout: {}\n\
             lora_target_linear: true\n",
            p.lora_r, p.lora_alpha, p.lora_dropout
        ),
        FinetuneMethod::Dora => format!(
            "adapter: lora\n\
             peft_use_dora: true\n\
             lora_r: {}\n\
             lora_alpha: {}\n\
             lora_dropout: {}\n\
             lora_target_linear: true\n",
            p.lora_r, p.lora_alpha, p.lora_dropout
        ),
        FinetuneMethod::Full => "# Full fine-tuning (no adapter)\n".to_string(),
    };

    let rl_line = match rl_mode {
        Some(mode) => format!("rl: {}\n", mode),
        None => String::new(),
    };
    let optimizer = if p.is_qlora {
        "paged_adamw_8bit"
    } else {
        "adamw_torch_fused"
    };
    let bnb_block = if p.is_qlora {
        "bnb_config_kwargs:\n  bnb_4bit_quant_type: nf4\n  bnb_4bit_use_double_quant: true\n  bnb_4bit_compute_dtype: bfloat16\n"
    } else {
        ""
    };

    let yaml = format!(
        "# Generated by PanyaForge — Axolotl\n\
         # Paradigm: {paradigm} | Method: {method}\n\
         base_model: {model}\n\
         model_type: AutoModelForCausalLM\n\
         tokenizer_type: AutoTokenizer\n\
         trust_remote_code: true\n\
         \n\
         load_in_8bit: false\n\
         load_in_4bit: {load_in_4bit}\n\
         {bnb_block}\
         strict: false\n\
         \n\
         {rl_line}{adapter_block}\n\
         datasets:\n\
           - path: {train_path}\n\
             ds_type: json\n\
             type: {ds_type}\n\
         test_datasets:\n\
           - path: {val_path}\n\
             ds_type: json\n\
             type: {ds_type}\n\
         \n\
         output_dir: {output_dir}\n\
         sequence_len: {max_seq_len}\n\
         sample_packing: {sample_packing}\n\
         pad_to_sequence_len: true\n\
         \n\
         micro_batch_size: {batch_size}\n\
         gradient_accumulation_steps: {grad_accum}\n\
         num_epochs: {epochs}\n\
         optimizer: {optimizer}\n\
         lr_scheduler: cosine\n\
         learning_rate: {lr}\n\
         warmup_ratio: 0.05\n\
         \n\
         bf16: auto\n\
         fp16: false\n\
         tf32: auto\n\
         gradient_checkpointing: true\n\
         gradient_checkpointing_kwargs:\n\
           use_reentrant: false\n\
         flash_attention: true\n\
         logging_steps: 10\n\
         evals_per_epoch: 2\n\
         saves_per_epoch: 1\n",
        paradigm = cfg.paradigm.as_str(),
        method = cfg.method.as_str(),
        model = yaml_quote(&p.base_model),
        load_in_4bit = p.is_qlora,
        bnb_block = bnb_block,
        rl_line = rl_line,
        adapter_block = adapter_block,
        train_path = yaml_quote(&path_str(train_path)),
        val_path = yaml_quote(&path_str(val_path)),
        ds_type = ds_type,
        output_dir = yaml_quote(&path_str(output_dir)),
        max_seq_len = p.max_seq_len,
        sample_packing = sample_packing,
        batch_size = p.batch_size,
        grad_accum = p.grad_accum,
        epochs = p.epochs,
        optimizer = optimizer,
        lr = format_lr(p.learning_rate),
    );
    atomic_write(&config_path, yaml.as_bytes())?;

    let train_cmd = if p.num_gpus > 1 {
        format!(
            "accelerate launch --num_processes {} -m axolotl.cli.train \"$CONFIG_FILE\"",
            p.num_gpus
        )
    } else {
        "axolotl train \"$CONFIG_FILE\"".to_string()
    };

    let script = format!(
        "#!/usr/bin/env bash\n\
         set -euo pipefail\n\
         \n\
         SCRIPT_DIR=\"$(cd \"$(dirname \"${{BASH_SOURCE[0]}}\")\" && pwd)\"\n\
         DRY_RUN=\"${{DRY_RUN:-{dry_run}}}\"\n\
         CONFIG_FILE=\"$SCRIPT_DIR/axolotl_config.yml\"\n\
         \n\
         mkdir -p {output_dir}\n\
         echo \"[PanyaForge/Axolotl] Config=$CONFIG_FILE GPUs={num_gpus}\"\n\
         if [[ \"$DRY_RUN\" == \"1\" ]]; then\n\
           echo \"[PanyaForge/Axolotl] DRY_RUN=1 — skipping execution.\"\n\
           exit 0\n\
         fi\n\
         {train_cmd}\n",
        dry_run = if p.dry_run { "1" } else { "0" },
        output_dir = shell_quote(&path_str(output_dir)),
        num_gpus = p.num_gpus,
        train_cmd = train_cmd,
    );
    write_executable_script(&script_path, &script)?;

    let notes = vec![
        format!(
            "Axolotl config generated (`load_in_4bit={}`, `sequence_len={}`, `bf16: auto`, `sample_packing={}`).",
            p.is_qlora, p.max_seq_len, sample_packing
        ),
        "Requires `pip install axolotl[flash-attn,deepspeed]` on CUDA GPUs.".to_string(),
    ];

    Ok((config_path, script_path, notes))
}

// ---------------------------------------------------------------------------
// 6. Meta Torchtune (torchtune_config.yaml)
// ---------------------------------------------------------------------------

fn torchtune_recipe(cfg: &FinetuneConfig, num_gpus: u32) -> &'static str {
    let distributed = num_gpus > 1;
    match (cfg.method, cfg.paradigm, distributed) {
        (FinetuneMethod::Full, _, true) => "full_finetune_distributed",
        (FinetuneMethod::Full, _, false) => "full_finetune_single_device",
        (_, FinetuneParadigm::Dpo | FinetuneParadigm::Orpo | FinetuneParadigm::Simpo, true) => {
            "lora_dpo_distributed"
        }
        (_, FinetuneParadigm::Dpo | FinetuneParadigm::Orpo | FinetuneParadigm::Simpo, false) => {
            "lora_dpo_single_device"
        }
        (_, _, true) => "lora_finetune_distributed",
        (_, _, false) => "lora_finetune_single_device",
    }
}

fn torchtune_model_component(
    base_model: &str,
    is_full: bool,
) -> (&'static str, &'static str, &'static str) {
    let lower = base_model.to_ascii_lowercase();
    if lower.contains("qwen") {
        let comp = if is_full {
            "torchtune.models.qwen2_5.qwen2_5_7b_instruct"
        } else {
            "torchtune.models.qwen2_5.lora_qwen2_5_7b_instruct"
        };
        (comp, "torchtune.models.qwen2_5.qwen2_5_tokenizer", "QWEN2")
    } else if lower.contains("gemma") {
        let comp = if is_full {
            "torchtune.models.gemma2.gemma2_9b"
        } else {
            "torchtune.models.gemma2.lora_gemma2_9b"
        };
        (comp, "torchtune.models.gemma2.gemma2_tokenizer", "GEMMA2")
    } else if lower.contains("mistral") {
        let comp = if is_full {
            "torchtune.models.mistral.mistral_7b"
        } else {
            "torchtune.models.mistral.lora_mistral_7b"
        };
        (comp, "torchtune.models.mistral.mistral_tokenizer", "MISTRAL")
    } else {
        let comp = if is_full {
            "torchtune.models.llama3_1.llama3_1_8b"
        } else {
            "torchtune.models.llama3_1.lora_llama3_1_8b"
        };
        (comp, "torchtune.models.llama3.llama3_tokenizer", "LLAMA3")
    }
}

fn generate_torchtune(
    cfg: &FinetuneConfig,
    p: &NormalizedParams,
    export_dir: &Path,
    train_path: &Path,
    val_path: &Path,
    output_dir: &Path,
) -> Result<(PathBuf, PathBuf, Vec<String>)> {
    let config_path = export_dir.join("torchtune_config.yaml");
    let script_path = export_dir.join("run_train.sh");

    let recipe = torchtune_recipe(cfg, p.num_gpus);
    let (model_component, tokenizer_component, model_type) =
        torchtune_model_component(&p.base_model, p.is_full);
    let dataset_component = match cfg.paradigm {
        FinetuneParadigm::Dpo | FinetuneParadigm::Orpo | FinetuneParadigm::Simpo => {
            "torchtune.datasets.preference_dataset"
        }
        FinetuneParadigm::Cpt | FinetuneParadigm::SftCompletions => {
            "torchtune.datasets.text_completion_dataset"
        }
        FinetuneParadigm::SftAlpaca => "torchtune.datasets.instruct_dataset",
        _ => "torchtune.datasets.chat_dataset",
    };

    let model_lora_fields = if p.is_full {
        String::new()
    } else {
        format!(
            "  lora_attn_modules: ['q_proj', 'v_proj', 'k_proj', 'output_proj']\n\
               apply_lora_to_mlp: true\n\
               apply_lora_to_output: false\n\
               lora_rank: {}\n\
               lora_alpha: {}\n\
               lora_dropout: {}\n\
               quantize_base: {}\n",
            p.lora_r, p.lora_alpha, p.lora_dropout, p.is_qlora
        )
    };

    let loss_component = match cfg.paradigm {
        FinetuneParadigm::Dpo | FinetuneParadigm::Orpo | FinetuneParadigm::Simpo => {
            "torchtune.rlhf.loss.DPOLoss"
        }
        _ => "torchtune.modules.loss.CEWithChunkedOutputLoss",
    };

    let optimizer_block = if p.is_qlora {
        format!(
            "  _component_: bitsandbytes.optim.PagedAdamW8bit\n\
               lr: {}\n",
            format_lr(p.learning_rate)
        )
    } else {
        format!(
            "  _component_: torch.optim.AdamW\n\
               fused: true\n\
               weight_decay: 0.01\n\
               lr: {}\n",
            format_lr(p.learning_rate)
        )
    };
    let activation_offloading = p.is_qlora;

    let yaml = format!(
        "# Generated by PanyaForge — Meta torchtune (PyTorch native)\n\
         # Recipe: {recipe} | Paradigm: {paradigm} | Method: {method}\n\
         output_dir: {output_dir}\n\
         \n\
         model:\n\
           _component_: {model_component}\n\
         {model_lora_fields}\
         \n\
         tokenizer:\n\
           _component_: {tokenizer_component}\n\
           path: {base_model}\n\
           max_seq_len: {max_seq_len}\n\
         \n\
         checkpointer:\n\
           _component_: torchtune.training.FullModelHFCheckpointer\n\
           checkpoint_dir: {base_model}\n\
           output_dir: {output_dir}\n\
           model_type: {model_type}\n\
         \n\
         dataset:\n\
           _component_: {dataset_component}\n\
           source: json\n\
           data_files: {train_path}\n\
           split: train\n\
         eval_dataset:\n\
           source: json\n\
           data_files: {val_path}\n\
         \n\
         seed: 42\n\
         shuffle: true\n\
         batch_size: {batch_size}\n\
         epochs: {epochs}\n\
         max_steps_per_epoch: null\n\
         gradient_accumulation_steps: {grad_accum}\n\
         \n\
         optimizer:\n\
         {optimizer_block}\
         \n\
         lr_scheduler:\n\
           _component_: torchtune.training.get_cosine_schedule_with_warmup\n\
           num_warmup_steps: 50\n\
         \n\
         loss:\n\
           _component_: {loss_component}\n\
         \n\
         device: cuda\n\
         dtype: bf16\n\
         enable_activation_checkpointing: true\n\
         enable_activation_offloading: {activation_offloading}\n\
         compile: false\n\
         \n\
         metric_logger:\n\
           _component_: torchtune.training.metric_logging.DiskLogger\n\
           log_dir: {log_dir}\n\
         log_every_n_steps: 10\n",
        recipe = recipe,
        paradigm = cfg.paradigm.as_str(),
        method = cfg.method.as_str(),
        output_dir = yaml_quote(&path_str(output_dir)),
        model_component = model_component,
        model_lora_fields = model_lora_fields,
        tokenizer_component = tokenizer_component,
        base_model = yaml_quote(&p.base_model),
        max_seq_len = p.max_seq_len,
        model_type = model_type,
        dataset_component = dataset_component,
        train_path = yaml_quote(&path_str(train_path)),
        val_path = yaml_quote(&path_str(val_path)),
        batch_size = p.batch_size,
        epochs = p.epochs,
        grad_accum = p.grad_accum,
        optimizer_block = optimizer_block,
        loss_component = loss_component,
        activation_offloading = activation_offloading,
        log_dir = yaml_quote(&path_str(&output_dir.join("logs"))),
    );
    atomic_write(&config_path, yaml.as_bytes())?;

    let tune_cmd = if p.num_gpus > 1 {
        format!(
            "tune run --nproc_per_node {} {} --config \"$CONFIG_FILE\"",
            p.num_gpus, recipe
        )
    } else {
        format!("tune run {} --config \"$CONFIG_FILE\"", recipe)
    };

    let script = format!(
        "#!/usr/bin/env bash\n\
         set -euo pipefail\n\
         \n\
         SCRIPT_DIR=\"$(cd \"$(dirname \"${{BASH_SOURCE[0]}}\")\" && pwd)\"\n\
         DRY_RUN=\"${{DRY_RUN:-{dry_run}}}\"\n\
         CONFIG_FILE=\"$SCRIPT_DIR/torchtune_config.yaml\"\n\
         \n\
         mkdir -p {output_dir}\n\
         echo \"[PanyaForge/torchtune] Recipe={recipe} GPUs={num_gpus} Config=$CONFIG_FILE\"\n\
         if [[ \"$DRY_RUN\" == \"1\" ]]; then\n\
           echo \"[PanyaForge/torchtune] DRY_RUN=1 — skipping execution.\"\n\
           exit 0\n\
         fi\n\
         {tune_cmd}\n",
        dry_run = if p.dry_run { "1" } else { "0" },
        output_dir = shell_quote(&path_str(output_dir)),
        recipe = recipe,
        num_gpus = p.num_gpus,
        tune_cmd = tune_cmd,
    );
    write_executable_script(&script_path, &script)?;

    let mut notes = vec![
        format!(
            "Meta torchtune configured with recipe `{}` (PyTorch native, bf16, `quantize_base={}`).",
            recipe, p.is_qlora
        ),
        "Download HF checkpoint locally via `tune download <repo_id> --output-dir <dir>` and update `checkpointer.checkpoint_dir` / `tokenizer` if needed.".to_string(),
    ];
    if p.is_dora {
        notes.push(
            "DoRA uses LoRA adapters in torchtune; verify `use_dora` support in your installed `torchtune` / `torchao` version.".to_string(),
        );
    }

    Ok((config_path, script_path, notes))
}

// ---------------------------------------------------------------------------
// 7. ByteDance verl / OpenRLHF (verl_grpo.yaml with vLLM/SGLang rollout)
// ---------------------------------------------------------------------------

fn generate_verl(
    cfg: &FinetuneConfig,
    p: &NormalizedParams,
    export_dir: &Path,
    train_path: &Path,
    val_path: &Path,
    output_dir: &Path,
) -> Result<(PathBuf, PathBuf, Vec<String>)> {
    let config_path = export_dir.join("verl_grpo.yaml");
    let script_path = export_dir.join("run_train.sh");

    let train_parquet = export_dir.join("train.parquet");
    let val_parquet = export_dir.join("val.parquet");
    let max_prompt_len = (p.max_seq_len / 2).max(256);
    let max_response_len = (p.max_seq_len / 2).max(256);
    let tp_size = if p.num_gpus >= 4 {
        2
    } else {
        1
    };
    let train_batch = (p.batch_size * p.grad_accum * p.num_gpus).max(8);
    let offload = p.is_qlora || p.num_gpus == 1;
    let gpu_mem_util = if offload { "0.50" } else { "0.60" };

    let lora_section = if p.is_full {
        "    lora_rank: 0\n    lora_alpha: 0\n".to_string()
    } else {
        format!(
            "    lora_rank: {}\n    lora_alpha: {}\n    target_modules: all-linear\n",
            p.lora_r, p.lora_alpha
        )
    };

    let yaml = format!(
        "# Generated by PanyaForge — verl / OpenRLHF GRPO & RLVR\n\
         # Paradigm: {paradigm} | Method: {method} | Rollout engines: vllm | sglang\n\
         algorithm:\n\
           adv_estimator: grpo\n\
           use_kl_in_reward: false\n\
           kl_ctrl:\n\
             type: fixed\n\
             kl_coef: 0.001\n\
         \n\
         data:\n\
           train_files: {train_parquet}\n\
           val_files: {val_parquet}\n\
           source_train_jsonl: {train_jsonl}\n\
           source_val_jsonl: {val_jsonl}\n\
           train_batch_size: {train_batch}\n\
           max_prompt_length: {max_prompt_len}\n\
           max_response_length: {max_response_len}\n\
           filter_overlong_prompts: true\n\
           truncation: error\n\
         \n\
         actor_rollout_ref:\n\
           model:\n\
             path: {model}\n\
             use_remove_padding: true\n\
             enable_gradient_checkpointing: true\n\
         {lora_section}\
           actor:\n\
             strategy: fsdp\n\
             ppo_mini_batch_size: {mini_batch}\n\
             ppo_micro_batch_size_per_gpu: {micro_batch}\n\
             use_kl_loss: true\n\
             kl_loss_coef: 0.001\n\
             kl_loss_type: low_var_kl\n\
             optim:\n\
               lr: {lr}\n\
             fsdp_config:\n\
               param_offload: {offload}\n\
               optimizer_offload: {offload}\n\
           rollout:\n\
             # Rollout engine: vllm (default) or sglang\n\
             # Set ROLLOUT_ENGINE=sglang to use SGLang rollout workers (e.g. ROLLOUT_ENGINE=sglang ./run_train.sh)\n\
             name: ${{ROLLOUT_ENGINE:-vllm}}\n\
             supported_engines: [vllm, sglang]\n\
             tensor_model_parallel_size: {tp_size}\n\
             gpu_memory_utilization: {gpu_mem_util}\n\
             n: 4\n\
             temperature: 0.7\n\
             top_p: 0.95\n\
             load_format: dummy_dtensor\n\
             enforce_eager: false\n\
             free_cache_engine: true\n\
           ref:\n\
             fsdp_config:\n\
               param_offload: true\n\
         \n\
         reward_model:\n\
           enable: false\n\
           reward_manager: naive\n\
           verifier_mode: rlvr_rule_and_format\n\
         \n\
         trainer:\n\
           critic_warmup: 0\n\
           logger: ['console']\n\
           project_name: panyaforge_rlvr\n\
           experiment_name: {exp_name}\n\
           n_gpus_per_node: {num_gpus}\n\
           nnodes: 1\n\
           save_freq: 100\n\
           test_freq: 50\n\
           total_epochs: {epochs}\n\
           default_local_dir: {output_dir}\n",
        paradigm = cfg.paradigm.as_str(),
        method = cfg.method.as_str(),
        train_parquet = yaml_quote(&path_str(&train_parquet)),
        val_parquet = yaml_quote(&path_str(&val_parquet)),
        train_jsonl = yaml_quote(&path_str(train_path)),
        val_jsonl = yaml_quote(&path_str(val_path)),
        train_batch = train_batch,
        max_prompt_len = max_prompt_len,
        max_response_len = max_response_len,
        model = yaml_quote(&p.base_model),
        lora_section = lora_section,
        mini_batch = (p.batch_size * p.num_gpus).max(4),
        micro_batch = p.batch_size,
        lr = format_lr(p.learning_rate),
        offload = offload,
        tp_size = tp_size,
        gpu_mem_util = gpu_mem_util,
        exp_name = yaml_quote(&format!("panyaforge_{}", cfg.paradigm.as_str())),
        num_gpus = p.num_gpus,
        epochs = p.epochs,
        output_dir = yaml_quote(&path_str(output_dir)),
    );
    atomic_write(&config_path, yaml.as_bytes())?;

    let script = format!(
        "#!/usr/bin/env bash\n\
         set -euo pipefail\n\
         \n\
         SCRIPT_DIR=\"$(cd \"$(dirname \"${{BASH_SOURCE[0]}}\")\" && pwd)\"\n\
         PYTHON=\"${{PYTHON:-python3}}\"\n\
         DRY_RUN=\"${{DRY_RUN:-{dry_run}}}\"\n\
         # Choose rollout engine: vllm (default) or ROLLOUT_ENGINE=sglang\n\
         export ROLLOUT_ENGINE=\"${{ROLLOUT_ENGINE:-vllm}}\"\n\
         TRAIN_JSONL={train_jsonl}\n\
         VAL_JSONL={val_jsonl}\n\
         TRAIN_PARQUET={train_parquet}\n\
         VAL_PARQUET={val_parquet}\n\
         \n\
         if [[ \"$ROLLOUT_ENGINE\" != \"vllm\" && \"$ROLLOUT_ENGINE\" != \"sglang\" ]]; then\n\
           echo \"Unsupported ROLLOUT_ENGINE=$ROLLOUT_ENGINE (use 'vllm' or 'sglang')\" >&2\n\
           exit 1\n\
         fi\n\
         \n\
         mkdir -p {output_dir}\n\
         \n\
         # Convert JSONL splits to Parquet for verl if needed.\n\
         if [[ -f \"$TRAIN_JSONL\" && ! -f \"$TRAIN_PARQUET\" ]]; then\n\
           \"$PYTHON\" -c 'import sys, pandas as pd; pd.read_json(sys.argv[1], lines=True).to_parquet(sys.argv[2], index=False)' \"$TRAIN_JSONL\" \"$TRAIN_PARQUET\" || true\n\
         fi\n\
         if [[ -f \"$VAL_JSONL\" && ! -f \"$VAL_PARQUET\" ]]; then\n\
           \"$PYTHON\" -c 'import sys, pandas as pd; pd.read_json(sys.argv[1], lines=True).to_parquet(sys.argv[2], index=False)' \"$VAL_JSONL\" \"$VAL_PARQUET\" || true\n\
         fi\n\
         \n\
         CMD=(\"$PYTHON\" -m verl.trainer.main_ppo \\\n\
           --config-path \"$SCRIPT_DIR\" \\\n\
           --config-name verl_grpo \\\n\
           \"actor_rollout_ref.rollout.name=$ROLLOUT_ENGINE\")\n\
         echo \"[PanyaForge/verl] Rollout=$ROLLOUT_ENGINE GPUs={num_gpus}: ${{CMD[*]}}\"\n\
         if [[ \"$DRY_RUN\" == \"1\" ]]; then\n\
           echo \"[PanyaForge/verl] DRY_RUN=1 — skipping execution.\"\n\
           exit 0\n\
         fi\n\
         \"${{CMD[@]}}\"\n",
        dry_run = if p.dry_run { "1" } else { "0" },
        train_jsonl = shell_quote(&path_str(train_path)),
        val_jsonl = shell_quote(&path_str(val_path)),
        train_parquet = shell_quote(&path_str(&train_parquet)),
        val_parquet = shell_quote(&path_str(&val_parquet)),
        output_dir = shell_quote(&path_str(output_dir)),
        num_gpus = p.num_gpus,
    );
    write_executable_script(&script_path, &script)?;

    let notes = vec![
        "ByteDance `verl` GRPO/RLVR config generated (`verl_grpo.yaml`) with selectable `ROLLOUT_ENGINE=vllm` or `ROLLOUT_ENGINE=sglang`.".to_string(),
        "Set `ROLLOUT_ENGINE=sglang ./run_train.sh` to switch from vLLM to SGLang rollout workers on multi-GPU RTX/H100 clusters.".to_string(),
        "`verl` expects Parquet splits; `run_train.sh` automatically converts `train.jsonl`/`val.jsonl` to Parquet via pandas/pyarrow if absent.".to_string(),
    ];

    Ok((config_path, script_path, notes))
}

// ---------------------------------------------------------------------------
// 8. DeepSpeed (ds_zero3.json + deepspeed_config.json)
// ---------------------------------------------------------------------------

fn generate_deepspeed(
    cfg: &FinetuneConfig,
    p: &NormalizedParams,
    export_dir: &Path,
    train_path: &Path,
    val_path: &Path,
    output_dir: &Path,
) -> Result<(PathBuf, PathBuf, Vec<String>)> {
    let ds_zero_path = export_dir.join("ds_zero3.json");
    let config_path = export_dir.join("deepspeed_config.json");
    let script_path = export_dir.join("run_train.sh");

    let zero_stage: u8 = if p.is_full || (!p.is_qlora && p.num_gpus >= 2) {
        3
    } else {
        2
    };
    let trainer = trl_trainer_name(cfg.paradigm);
    let trainer_cfg_cls = trl_config_class(trainer);

    let zero_optimization = if zero_stage == 3 {
        json!({
            "stage": 3,
            "offload_optimizer": {
                "device": "none",
                "pin_memory": true
            },
            "offload_param": {
                "device": "none",
                "pin_memory": true
            },
            "overlap_comm": true,
            "contiguous_gradients": true,
            "sub_group_size": 1_000_000_000_u64,
            "reduce_bucket_size": "auto",
            "stage3_prefetch_bucket_size": "auto",
            "stage3_param_persistence_threshold": "auto",
            "stage3_max_live_parameters": 1_000_000_000_u64,
            "stage3_max_reuse_distance": 1_000_000_000_u64,
            "stage3_gather_16bit_weights_on_model_save": true
        })
    } else {
        json!({
            "stage": 2,
            "allgather_partitions": true,
            "allgather_bucket_size": 200_000_000_u64,
            "overlap_comm": true,
            "reduce_scatter": true,
            "reduce_bucket_size": 200_000_000_u64,
            "contiguous_gradients": true
        })
    };

    let ds_zero3 = json!({
        "bf16": {
            "enabled": true
        },
        "fp16": {
            "enabled": false
        },
        "zero_optimization": zero_optimization,
        "gradient_accumulation_steps": p.grad_accum,
        "gradient_clipping": 1.0,
        "steps_per_print": 50,
        "train_batch_size": "auto",
        "train_micro_batch_size_per_gpu": p.batch_size,
        "wall_clock_breakdown": false
    });
    write_pretty_json(&ds_zero_path, &ds_zero3)?;

    let ds_master = json!({
        "backend": "deepspeed",
        "deepspeed_config_file": path_str(&ds_zero_path),
        "zero_stage": zero_stage,
        "trainer": trainer,
        "trainer_config_class": trainer_cfg_cls,
        "paradigm": cfg.paradigm.as_str(),
        "method": cfg.method.as_str(),
        "model_name_or_path": p.base_model,
        "train_file": path_str(train_path),
        "eval_file": path_str(val_path),
        "output_dir": path_str(output_dir),
        "num_gpus": p.num_gpus,
        "bf16": true,
        "peft": build_peft_json(p),
        "quantization": build_bnb_quant_json(p),
        "training_args": {
            "num_train_epochs": p.epochs,
            "per_device_train_batch_size": p.batch_size,
            "per_device_eval_batch_size": p.batch_size,
            "gradient_accumulation_steps": p.grad_accum,
            "learning_rate": p.learning_rate,
            "max_length": p.max_seq_len,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.05,
            "weight_decay": 0.01,
            "bf16": true,
            "fp16": false,
            "gradient_checkpointing": true,
            "gradient_checkpointing_kwargs": {
                "use_reentrant": false
            },
            "optim": if p.is_qlora { "paged_adamw_8bit" } else { "adamw_torch" },
            "deepspeed": path_str(&ds_zero_path),
            "logging_steps": 10,
            "save_steps": 100,
            "report_to": "none",
        }
    });
    write_pretty_json(&config_path, &ds_master)?;

    let script = format!(
        "#!/usr/bin/env bash\n\
         set -euo pipefail\n\
         \n\
         SCRIPT_DIR=\"$(cd \"$(dirname \"${{BASH_SOURCE[0]}}\")\" && pwd)\"\n\
         DRY_RUN=\"${{DRY_RUN:-{dry_run}}}\"\n\
         NUM_GPUS=\"${{NUM_GPUS:-{num_gpus}}}\"\n\
         CONFIG_FILE=\"$SCRIPT_DIR/deepspeed_config.json\"\n\
         DS_ZERO_FILE=\"$SCRIPT_DIR/ds_zero3.json\"\n\
         RUNNER=\"$SCRIPT_DIR/.run_deepspeed_runner.py\"\n\
         \n\
         cat > \"$RUNNER\" <<'PY'\n\
         import json, os, sys\n\
         import torch\n\
         from datasets import load_dataset\n\
         from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig\n\
         import trl\n\
         \n\
         with open(sys.argv[1], 'r', encoding='utf-8') as f:\n\
             cfg = json.load(f)\n\
         \n\
         os.makedirs(cfg['output_dir'], exist_ok=True)\n\
         tokenizer = AutoTokenizer.from_pretrained(cfg['model_name_or_path'], trust_remote_code=True)\n\
         if tokenizer.pad_token is None:\n\
             tokenizer.pad_token = tokenizer.eos_token\n\
         \n\
         model_kwargs = {{'torch_dtype': torch.bfloat16, 'trust_remote_code': True}}\n\
         q = cfg.get('quantization', {{}})\n\
         if q.get('enabled') and q.get('load_in_4bit'):\n\
             model_kwargs['quantization_config'] = BitsAndBytesConfig(\n\
                 load_in_4bit=True,\n\
                 bnb_4bit_quant_type='nf4',\n\
                 bnb_4bit_compute_dtype=torch.bfloat16,\n\
                 bnb_4bit_use_double_quant=True,\n\
             )\n\
         model = AutoModelForCausalLM.from_pretrained(cfg['model_name_or_path'], **model_kwargs)\n\
         if cfg.get('training_args', {{}}).get('gradient_checkpointing'):\n\
             model.config.use_cache = False\n\
         \n\
         peft_config = None\n\
         p = cfg.get('peft', {{}})\n\
         if p.get('enabled'):\n\
             from peft import LoraConfig\n\
             peft_config = LoraConfig(\n\
                 r=p['r'], lora_alpha=p['lora_alpha'], lora_dropout=p['lora_dropout'],\n\
                 use_dora=p.get('use_dora', False), bias='none', task_type='CAUSAL_LM',\n\
                 target_modules=p['target_modules'],\n\
             )\n\
         \n\
         train_ds = load_dataset('json', data_files=cfg['train_file'], split='train')\n\
         eval_ds = load_dataset('json', data_files=cfg['eval_file'], split='train') if os.path.exists(cfg['eval_file']) and os.path.getsize(cfg['eval_file']) > 0 else None\n\
         t_args = dict(cfg['training_args'])\n\
         t_args['output_dir'] = cfg['output_dir']\n\
         cfg_cls = getattr(trl, cfg['trainer_config_class'])\n\
         trainer_cls = getattr(trl, cfg['trainer'])\n\
         kwargs = dict(model=model, args=cfg_cls(**t_args), train_dataset=train_ds, eval_dataset=eval_ds, processing_class=tokenizer)\n\
         if peft_config is not None:\n\
             kwargs['peft_config'] = peft_config\n\
         trainer = trainer_cls(**kwargs)\n\
         trainer.train()\n\
         trainer.save_model(cfg['output_dir'])\n\
         PY\n\
         \n\
         mkdir -p {output_dir}\n\
         echo \"[PanyaForge/DeepSpeed] ZeRO-{zero_stage} GPUs=$NUM_GPUS DS=$DS_ZERO_FILE\"\n\
         if [[ \"$DRY_RUN\" == \"1\" ]]; then\n\
           echo \"[PanyaForge/DeepSpeed] DRY_RUN=1 — skipping execution.\"\n\
           exit 0\n\
         fi\n\
         deepspeed --num_gpus=\"$NUM_GPUS\" \"$RUNNER\" \"$CONFIG_FILE\"\n",
        dry_run = if p.dry_run { "1" } else { "0" },
        num_gpus = p.num_gpus,
        output_dir = shell_quote(&path_str(output_dir)),
        zero_stage = zero_stage,
    );
    write_executable_script(&script_path, &script)?;

    let notes = vec![
        format!(
            "Generated both `ds_zero3.json` (ZeRO-{} bf16) and `deepspeed_config.json` for {}-GPU RTX/H100 training.",
            zero_stage, p.num_gpus
        ),
        "Requires `pip install -U deepspeed transformers trl peft accelerate`.".to_string(),
    ];

    Ok((config_path, script_path, notes))
}

// ---------------------------------------------------------------------------
// 9. ModelScope ms-swift (SFT / DPO / GRPO + Vision/OCR + Speech/ASR)
// ---------------------------------------------------------------------------

fn ms_swift_command_and_rlhf(paradigm: FinetuneParadigm) -> (&'static str, Option<&'static str>) {
    match paradigm {
        FinetuneParadigm::Dpo => ("rlhf", Some("dpo")),
        FinetuneParadigm::Orpo => ("rlhf", Some("orpo")),
        FinetuneParadigm::Simpo => ("rlhf", Some("simpo")),
        FinetuneParadigm::Kto => ("rlhf", Some("kto")),
        FinetuneParadigm::Grpo => ("rlhf", Some("grpo")),
        FinetuneParadigm::Cpt => ("pt", None),
        FinetuneParadigm::SftChatml
        | FinetuneParadigm::SftSharegpt
        | FinetuneParadigm::SftAlpaca
        | FinetuneParadigm::SftCompletions
        | FinetuneParadigm::ToolCalling
        | FinetuneParadigm::Router
        | FinetuneParadigm::Embeddings
        | FinetuneParadigm::VisionOcr
        | FinetuneParadigm::SpeechAsr => ("sft", None),
    }
}

fn infer_ms_swift_model_type(
    base_model: &str,
    paradigm: FinetuneParadigm,
) -> Option<&'static str> {
    let lower = base_model.to_ascii_lowercase();
    match paradigm {
        FinetuneParadigm::VisionOcr => {
            if lower.contains("qwen3-vl") || lower.contains("qwen3_vl") {
                Some("qwen3_vl")
            } else if lower.contains("qwen2.5-vl")
                || lower.contains("qwen2_5_vl")
                || lower.contains("qwen2.5_vl")
            {
                Some("qwen2_5_vl")
            } else if lower.contains("qwen2-vl") || lower.contains("qwen2_vl") {
                Some("qwen2_vl")
            } else if lower.contains("internvl2.5") || lower.contains("internvl2_5") {
                Some("internvl2_5")
            } else if lower.contains("internvl") {
                Some("internvl2")
            } else if lower.contains("pixtral") {
                Some("pixtral")
            } else if lower.contains("llava") {
                Some("llava_hf")
            } else if lower.contains("minicpm") {
                Some("minicpmv2_6")
            } else if lower.contains("gemma-3") || lower.contains("gemma3") {
                Some("gemma3_vision")
            } else if lower.contains("llama-3.2") || lower.contains("llama3.2") {
                Some("llama3_2_vision")
            } else if lower.contains("deepseek-vl") || lower.contains("deepseek_vl") {
                Some("deepseek_vl2")
            } else {
                Some("qwen2_5_vl")
            }
        }
        FinetuneParadigm::SpeechAsr => {
            if lower.contains("qwen2.5-omni") || lower.contains("qwen2_5_omni") {
                Some("qwen2_5_omni")
            } else if lower.contains("qwen2-audio") || lower.contains("qwen2_audio") {
                Some("qwen2_audio")
            } else if lower.contains("whisper") {
                Some("whisper")
            } else if lower.contains("minicpm-o") || lower.contains("minicpm_o") {
                Some("minicpmo2_6")
            } else if lower.contains("phi-4") || lower.contains("phi4") {
                Some("phi4_multimodal")
            } else {
                Some("qwen2_audio")
            }
        }
        _ => None,
    }
}

fn generate_ms_swift(
    cfg: &FinetuneConfig,
    p: &NormalizedParams,
    export_dir: &Path,
    train_path: &Path,
    val_path: &Path,
    output_dir: &Path,
) -> Result<(PathBuf, PathBuf, Vec<String>)> {
    let config_path = export_dir.join("ms_swift_config.json");
    let script_path = export_dir.join("run_train.sh");

    let (swift_cmd, rlhf_type) = ms_swift_command_and_rlhf(cfg.paradigm);
    let modality = match cfg.paradigm {
        FinetuneParadigm::VisionOcr => "vision",
        FinetuneParadigm::SpeechAsr => "audio",
        _ => "text",
    };
    let model_type = infer_ms_swift_model_type(&p.base_model, cfg.paradigm);
    let train_type = if p.is_full { "full" } else { "lora" };
    let optim = if p.is_qlora {
        "paged_adamw_8bit"
    } else {
        "adamw_torch"
    };

    let mut multimodal = serde_json::Map::new();
    match cfg.paradigm {
        FinetuneParadigm::VisionOcr => {
            multimodal.insert("freeze_vit".to_string(), json!(false));
            multimodal.insert("freeze_aligner".to_string(), json!(false));
            multimodal.insert("max_pixels".to_string(), json!(1_003_520));
        }
        FinetuneParadigm::SpeechAsr => {
            multimodal.insert("freeze_aligner".to_string(), json!(false));
            multimodal.insert("audio_sampling_rate".to_string(), json!(16_000));
        }
        FinetuneParadigm::Grpo => {
            multimodal.insert("use_vllm".to_string(), json!(true));
            multimodal.insert("vllm_mode".to_string(), json!("colocate"));
            multimodal.insert("num_generations".to_string(), json!(4));
        }
        _ => {}
    }

    let doc = json!({
        "backend": "ms_swift",
        "swift_command": swift_cmd,
        "rlhf_type": rlhf_type,
        "modality": modality,
        "model_type": model_type,
        "paradigm": cfg.paradigm.as_str(),
        "method": cfg.method.as_str(),
        "model": p.base_model,
        "train_type": train_type,
        "use_dora": p.is_dora,
        "quant_bits": if p.is_qlora { json!(p.quant_bits) } else { Value::Null },
        "quant_method": if p.is_qlora { json!("bnb") } else { Value::Null },
        "bnb_4bit_quant_type": if p.is_qlora { json!("nf4") } else { Value::Null },
        "bnb_4bit_compute_dtype": if p.is_qlora { json!("bfloat16") } else { Value::Null },
        "dataset": [path_str(train_path)],
        "val_dataset": [path_str(val_path)],
        "output_dir": path_str(output_dir),
        "torch_dtype": "bfloat16",
        "num_train_epochs": p.epochs,
        "per_device_train_batch_size": p.batch_size,
        "per_device_eval_batch_size": p.batch_size,
        "gradient_accumulation_steps": p.grad_accum,
        "learning_rate": p.learning_rate,
        "max_length": p.max_seq_len,
        "lora_rank": p.lora_r,
        "lora_alpha": p.lora_alpha,
        "lora_dropout": p.lora_dropout,
        "target_modules": "all-linear",
        "gradient_checkpointing": true,
        "optim": optim,
        "warmup_ratio": 0.05,
        "eval_steps": 100,
        "save_steps": 100,
        "logging_steps": 10,
        "num_gpus": p.num_gpus,
        "multimodal_and_rl_options": multimodal,
    });
    write_pretty_json(&config_path, &doc)?;

    let mut extra_flags = Vec::new();
    if let Some(mt) = model_type {
        extra_flags.push(format!("--model_type {}", mt));
    }
    if let Some(rt) = rlhf_type {
        extra_flags.push(format!("--rlhf_type {}", rt));
    }
    extra_flags.push(format!("--optim {}", optim));
    if !p.is_full {
        extra_flags.push(format!("--lora_rank {}", p.lora_r));
        extra_flags.push(format!("--lora_alpha {}", p.lora_alpha));
        extra_flags.push(format!("--lora_dropout {}", p.lora_dropout));
        extra_flags.push("--target_modules all-linear".to_string());
    }
    if p.is_dora {
        extra_flags.push("--use_dora true".to_string());
    }
    if p.is_qlora {
        extra_flags.push(format!("--quant_bits {}", p.quant_bits));
        extra_flags.push("--quant_method bnb".to_string());
        extra_flags.push("--bnb_4bit_quant_type nf4".to_string());
        extra_flags.push("--bnb_4bit_compute_dtype bfloat16".to_string());
    }
    match cfg.paradigm {
        FinetuneParadigm::VisionOcr => {
            extra_flags.push("--freeze_vit false".to_string());
            extra_flags.push("--freeze_aligner false".to_string());
        }
        FinetuneParadigm::SpeechAsr => {
            extra_flags.push("--freeze_aligner false".to_string());
        }
        FinetuneParadigm::Grpo => {
            extra_flags.push("--use_vllm true".to_string());
            extra_flags.push("--num_generations 4".to_string());
        }
        _ => {}
    }

    let env_exports = match cfg.paradigm {
        FinetuneParadigm::VisionOcr => "export MAX_PIXELS=\"${MAX_PIXELS:-1003520}\"\n",
        FinetuneParadigm::SpeechAsr => "export SAMPLING_RATE=\"${SAMPLING_RATE:-16000}\"\n",
        _ => "",
    };

    let extra_block = if extra_flags.is_empty() {
        String::new()
    } else {
        format!("  {} \\\n", extra_flags.join(" \\\n  "))
    };

    let script = format!(
        "#!/usr/bin/env bash\n\
         set -euo pipefail\n\
         \n\
         SCRIPT_DIR=\"$(cd \"$(dirname \"${{BASH_SOURCE[0]}}\")\" && pwd)\"\n\
         DRY_RUN=\"${{DRY_RUN:-{dry_run}}}\"\n\
         export NPROC_PER_NODE=\"${{NPROC_PER_NODE:-{num_gpus}}}\"\n\
         {env_exports}\
         \n\
         mkdir -p {output_dir}\n\
         echo \"[PanyaForge/ms-swift] cmd=swift {swift_cmd} modality={modality} train_type={train_type}\"\n\
         if [[ \"$DRY_RUN\" == \"1\" ]]; then\n\
           echo \"[PanyaForge/ms-swift] DRY_RUN=1 — skipping execution.\"\n\
           exit 0\n\
         fi\n\
         \n\
         swift {swift_cmd} \\\n\
           --model {model} \\\n\
           --train_type {train_type} \\\n\
           --dataset {train_path} \\\n\
           --val_dataset {val_path} \\\n\
           --torch_dtype bfloat16 \\\n\
           --num_train_epochs {epochs} \\\n\
           --per_device_train_batch_size {batch_size} \\\n\
           --per_device_eval_batch_size {batch_size} \\\n\
           --gradient_accumulation_steps {grad_accum} \\\n\
           --learning_rate {lr} \\\n\
           --max_length {max_seq_len} \\\n\
           --gradient_checkpointing true \\\n\
           --warmup_ratio 0.05 \\\n\
           --eval_steps 100 \\\n\
           --save_steps 100 \\\n\
           --logging_steps 10 \\\n\
         {extra_block}  --output_dir {output_dir}\n",
        dry_run = if p.dry_run { "1" } else { "0" },
        num_gpus = p.num_gpus,
        env_exports = env_exports,
        output_dir = shell_quote(&path_str(output_dir)),
        swift_cmd = swift_cmd,
        modality = modality,
        train_type = train_type,
        model = shell_quote(&p.base_model),
        train_path = shell_quote(&path_str(train_path)),
        val_path = shell_quote(&path_str(val_path)),
        epochs = p.epochs,
        batch_size = p.batch_size,
        grad_accum = p.grad_accum,
        lr = format_lr(p.learning_rate),
        max_seq_len = p.max_seq_len,
        extra_block = extra_block,
    );
    write_executable_script(&script_path, &script)?;

    let mut notes = vec![
        format!(
            "ModelScope ms-swift configured (`swift {}`, modality=`{}`, train_type=`{}`, optim=`{}`).",
            swift_cmd, modality, train_type, optim
        ),
        "Requires `pip install -U ms-swift` (supports LLM SFT/DPO/ORPO/SimPO/KTO/GRPO + VLM Vision/OCR + Audio/ASR).".to_string(),
    ];
    if cfg.paradigm == FinetuneParadigm::VisionOcr {
        notes.push(format!(
            "Vision/OCR modality enabled (`--model_type {}`, `freeze_vit=false`, `freeze_aligner=false`, `MAX_PIXELS=1003520`) for Qwen2.5-VL / InternVL / Pixtral OCR fine-tuning.",
            model_type.unwrap_or("qwen2_5_vl")
        ));
    }
    if cfg.paradigm == FinetuneParadigm::SpeechAsr {
        notes.push(format!(
            "Speech/ASR modality enabled (`--model_type {}`, `freeze_aligner=false`, `SAMPLING_RATE=16000`) for Qwen2-Audio / Whisper fine-tuning.",
            model_type.unwrap_or("qwen2_audio")
        ));
    }

    Ok((config_path, script_path, notes))
}

// ---------------------------------------------------------------------------
// Shared Helpers
// ---------------------------------------------------------------------------

/// Infer chat/prompt template identifier from a model repo ID or local path.
pub fn infer_model_template(base_model: &str) -> &'static str {
    let lower = base_model.to_ascii_lowercase();
    if lower.contains("qwen") {
        "qwen"
    } else if lower.contains("gemma") {
        "gemma"
    } else if lower.contains("llama-3")
        || lower.contains("llama3")
        || lower.contains("llama_3")
        || lower.contains("typhoon")
    {
        "llama3"
    } else if lower.contains("mistral") || lower.contains("mixtral") {
        "mistral"
    } else if lower.contains("deepseek") {
        "deepseek"
    } else if lower.contains("phi") {
        "phi"
    } else if lower.contains("internlm") {
        "intern2"
    } else if lower.contains("yi-") || lower.contains("/yi") {
        "yi"
    } else {
        "chatml"
    }
}

fn estimate_iters(train_path: &Path, epochs: u32, batch_size: u32, grad_accum: u32) -> u32 {
    let eff_batch = batch_size.saturating_mul(grad_accum).max(1) as usize;
    if let Ok(raw) = fs::read_to_string(train_path) {
        let count = raw.lines().filter(|l| !l.trim().is_empty()).count();
        if count > 0 {
            let total_steps = count.saturating_mul(epochs as usize).div_ceil(eff_batch);
            return total_steps.clamp(50, 1_000_000) as u32;
        }
    }
    epochs.saturating_mul(300).max(100)
}

fn format_lr(lr: f64) -> String {
    if lr < 1e-2 {
        format!("{:.2e}", lr)
    } else {
        lr.to_string()
    }
}

fn path_str(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn yaml_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn write_pretty_json(path: &Path, value: &Value) -> Result<()> {
    let serialized = serde_json::to_string_pretty(value)
        .with_context(|| format!("failed to serialize JSON for {}", path.display()))?;
    atomic_write(path, format!("{}\n", serialized).as_bytes())
}

fn write_executable_script(path: &Path, content: &str) -> Result<()> {
    atomic_write(path, content.as_bytes())?;
    #[cfg(unix)]
    {
        let mut perms = fs::metadata(path)
            .with_context(|| format!("failed to stat script {}", path.display()))?
            .permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms)
            .with_context(|| format!("failed to chmod +x {}", path.display()))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    const ALL_BACKENDS: &[FinetuneBackend] = &[
        FinetuneBackend::Mlx,
        FinetuneBackend::Trl,
        FinetuneBackend::Unsloth,
        FinetuneBackend::LlamaFactory,
        FinetuneBackend::Axolotl,
        FinetuneBackend::Torchtune,
        FinetuneBackend::Verl,
        FinetuneBackend::DeepSpeed,
        FinetuneBackend::MsSwift,
    ];

    fn make_cfg(
        backend: FinetuneBackend,
        method: FinetuneMethod,
        paradigm: FinetuneParadigm,
        model: &str,
    ) -> FinetuneConfig {
        FinetuneConfig {
            paradigm,
            method,
            backend,
            base_model: model.to_string(),
            epochs: 3,
            learning_rate: 2e-4,
            batch_size: 2,
            grad_accum: 4,
            max_seq_len: 4096,
            lora_r: 16,
            lora_alpha: 32,
            lora_dropout: 0.05,
            quant_bits: 4,
            use_4bit: true,
            num_gpus: 2,
            dry_run: false,
            ..Default::default()
        }
    }

    #[test]
    fn test_all_nine_backends_generate_valid_configs_and_executable_scripts() {
        for &backend in ALL_BACKENDS {
            let tmp = tempdir().unwrap();
            let export_dir = tmp.path().join(backend.as_str());
            let train_path = export_dir.join("train.jsonl");
            let val_path = export_dir.join("val.jsonl");
            let output_dir = tmp.path().join("out").join(backend.as_str());
            fs::create_dir_all(&export_dir).unwrap();
            fs::write(&train_path, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}\n").unwrap();
            fs::write(&val_path, "{\"messages\":[{\"role\":\"user\",\"content\":\"val\"}]}\n").unwrap();

            let cfg = make_cfg(
                backend,
                FinetuneMethod::Qlora,
                FinetuneParadigm::SftChatml,
                "Qwen/Qwen2.5-7B-Instruct",
            );
            let (config_path, script_path, notes) =
                generate_training_artifacts(&cfg, &export_dir, &train_path, &val_path, &output_dir)
                    .unwrap_or_else(|e| panic!("backend {:?} failed: {}", backend, e));

            assert!(config_path.is_file(), "missing config for {:?}", backend);
            assert!(script_path.is_file(), "missing script for {:?}", backend);
            assert_eq!(script_path.file_name().unwrap(), "run_train.sh");
            assert!(!notes.is_empty(), "notes should not be empty for {:?}", backend);

            let cfg_text = fs::read_to_string(&config_path).unwrap();
            let script_text = fs::read_to_string(&script_path).unwrap();
            assert!(!cfg_text.trim().is_empty(), "empty config for {:?}", backend);
            assert!(
                script_text.starts_with("#!/usr/bin/env bash\n"),
                "script missing shebang for {:?}",
                backend
            );

            #[cfg(unix)]
            {
                let mode = fs::metadata(&script_path).unwrap().permissions().mode();
                assert!(
                    mode & 0o111 != 0,
                    "run_train.sh must be executable for {:?}, mode={:o}",
                    backend,
                    mode
                );
            }

            if config_path.extension().and_then(|e| e.to_str()) == Some("json") {
                let parsed: Value = serde_json::from_str(&cfg_text)
                    .unwrap_or_else(|e| panic!("invalid JSON for {:?}: {}", backend, e));
                assert!(parsed.is_object());
            }
        }
    }

    #[test]
    fn test_mlx_config_fields_and_valid_jsonl_note() {
        let tmp = tempdir().unwrap();
        let export_dir = tmp.path().join("mlx");
        let train_path = export_dir.join("train.jsonl");
        let val_path = export_dir.join("val.jsonl");
        let output_dir = tmp.path().join("mlx_out");
        let cfg = make_cfg(
            FinetuneBackend::Mlx,
            FinetuneMethod::Dora,
            FinetuneParadigm::SftChatml,
            "mlx-community/Qwen2.5-7B-Instruct-4bit",
        );

        let (cfg_path, script_path, notes) =
            generate_training_artifacts(&cfg, &export_dir, &train_path, &val_path, &output_dir)
                .unwrap();

        assert_eq!(cfg_path.file_name().unwrap(), "mlx_config.yaml");
        let yaml = fs::read_to_string(&cfg_path).unwrap();
        assert!(yaml.contains("train: true"));
        assert!(yaml.contains("fine_tune_type: dora"));
        assert!(yaml.contains("num_layers: 16"));
        assert!(yaml.contains("lora_parameters:"));
        assert!(yaml.contains("rank: 16"));
        assert!(yaml.contains("alpha: 32"));
        assert!(yaml.contains("dropout: 0.05"));
        assert!(yaml.contains("adapter_path:"));

        let script = fs::read_to_string(&script_path).unwrap();
        assert!(script.contains("valid.jsonl"));
        assert!(script.contains("mlx_lm lora"));
        assert!(notes.iter().any(|n| n.contains("valid.jsonl")));
    }

    #[test]
    fn test_trl_selects_all_trainers_and_bitsandbytes_qlora() {
        let cases = [
            (FinetuneParadigm::SftChatml, "SFTTrainer"),
            (FinetuneParadigm::Dpo, "DPOTrainer"),
            (FinetuneParadigm::Orpo, "ORPOTrainer"),
            (FinetuneParadigm::Simpo, "CPOTrainer"),
            (FinetuneParadigm::Kto, "KTOTrainer"),
            (FinetuneParadigm::Grpo, "GRPOTrainer"),
        ];

        for (paradigm, expected_trainer) in cases {
            let tmp = tempdir().unwrap();
            let cfg = make_cfg(
                FinetuneBackend::Trl,
                FinetuneMethod::Qlora,
                paradigm,
                "meta-llama/Llama-3.1-8B-Instruct",
            );
            let (cfg_path, _, _) = generate_training_artifacts(
                &cfg,
                tmp.path(),
                &tmp.path().join("train.jsonl"),
                &tmp.path().join("val.jsonl"),
                &tmp.path().join("out"),
            )
            .unwrap();
            let v: Value = serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
            assert_eq!(v["trainer"], expected_trainer);
            assert_eq!(v["bf16"], true);
            assert_eq!(v["quantization"]["library"], "bitsandbytes");
            assert_eq!(v["quantization"]["bnb_4bit_quant_type"], "nf4");
            assert_eq!(v["peft"]["enabled"], true);
        }

        // Verify Full disables PEFT and 4-bit quantization
        let tmp = tempdir().unwrap();
        let full_cfg = make_cfg(
            FinetuneBackend::Trl,
            FinetuneMethod::Full,
            FinetuneParadigm::SftChatml,
            "Qwen/Qwen2.5-7B-Instruct",
        );
        let (cfg_path, _, _) = generate_training_artifacts(
            &full_cfg,
            tmp.path(),
            &tmp.path().join("train.jsonl"),
            &tmp.path().join("val.jsonl"),
            &tmp.path().join("out"),
        )
        .unwrap();
        let v: Value = serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(v["peft"]["enabled"], false);
        assert_eq!(v["quantization"]["load_in_4bit"], false);
    }

    #[test]
    fn test_llamafactory_generates_both_files_and_infers_template() {
        assert_eq!(infer_model_template("Qwen/Qwen2.5-7B-Instruct"), "qwen");
        assert_eq!(infer_model_template("google/gemma-2-9b-it"), "gemma");
        assert_eq!(infer_model_template("meta-llama/Meta-Llama-3.1-8B-Instruct"), "llama3");

        let tmp = tempdir().unwrap();
        let cfg = make_cfg(
            FinetuneBackend::LlamaFactory,
            FinetuneMethod::Qlora,
            FinetuneParadigm::Orpo,
            "google/gemma-2-9b-it",
        );
        let (cfg_path, _, _) = generate_training_artifacts(
            &cfg,
            tmp.path(),
            &tmp.path().join("train.jsonl"),
            &tmp.path().join("val.jsonl"),
            &tmp.path().join("out"),
        )
        .unwrap();

        assert_eq!(cfg_path.file_name().unwrap(), "llamafactory_train.yaml");
        let ds_info_path = tmp.path().join("dataset_info.json");
        assert!(ds_info_path.is_file());
        let ds_info: Value =
            serde_json::from_str(&fs::read_to_string(&ds_info_path).unwrap()).unwrap();
        assert_eq!(ds_info["panyaforge_train"]["ranking"], true);

        let yaml = fs::read_to_string(&cfg_path).unwrap();
        assert!(yaml.contains("stage: orpo"));
        assert!(yaml.contains("finetuning_type: lora"));
        assert!(yaml.contains("quantization_bit: 4"));
        assert!(yaml.contains("template: gemma"));
    }

    #[test]
    fn test_axolotl_verl_deepspeed_unsloth_and_ms_swift_specifics() {
        // Axolotl
        let tmp = tempdir().unwrap();
        let ax_cfg = make_cfg(
            FinetuneBackend::Axolotl,
            FinetuneMethod::Qlora,
            FinetuneParadigm::Dpo,
            "Qwen/Qwen2.5-7B-Instruct",
        );
        let (ax_path, _, _) = generate_training_artifacts(
            &ax_cfg,
            tmp.path(),
            &tmp.path().join("train.jsonl"),
            &tmp.path().join("val.jsonl"),
            &tmp.path().join("out"),
        )
        .unwrap();
        assert_eq!(ax_path.file_name().unwrap(), "axolotl_config.yml");
        let ax_yaml = fs::read_to_string(&ax_path).unwrap();
        assert!(ax_yaml.contains("adapter: qlora"));
        assert!(ax_yaml.contains("load_in_4bit: true"));
        assert!(ax_yaml.contains("bf16: auto"));
        assert!(ax_yaml.contains("rl: dpo"));

        // Unsloth
        let tmp_u = tempdir().unwrap();
        let u_cfg = make_cfg(
            FinetuneBackend::Unsloth,
            FinetuneMethod::Qlora,
            FinetuneParadigm::Grpo,
            "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
        );
        let (u_path, _, _) = generate_training_artifacts(
            &u_cfg,
            tmp_u.path(),
            &tmp_u.path().join("train.jsonl"),
            &tmp_u.path().join("val.jsonl"),
            &tmp_u.path().join("out"),
        )
        .unwrap();
        let u_json: Value = serde_json::from_str(&fs::read_to_string(&u_path).unwrap()).unwrap();
        assert_eq!(u_json["model_class"], "FastLanguageModel");
        assert_eq!(u_json["load_in_4bit"], true);
        assert_eq!(u_json["trainer"], "GRPOTrainer");
        assert_eq!(u_json["r"], 16);

        // Torchtune
        let tmp_t = tempdir().unwrap();
        let t_cfg = make_cfg(
            FinetuneBackend::Torchtune,
            FinetuneMethod::Qlora,
            FinetuneParadigm::SftChatml,
            "meta-llama/Meta-Llama-3.1-8B-Instruct",
        );
        let (t_path, t_script, _) = generate_training_artifacts(
            &t_cfg,
            tmp_t.path(),
            &tmp_t.path().join("train.jsonl"),
            &tmp_t.path().join("val.jsonl"),
            &tmp_t.path().join("out"),
        )
        .unwrap();
        assert_eq!(t_path.file_name().unwrap(), "torchtune_config.yaml");
        let t_yaml = fs::read_to_string(&t_path).unwrap();
        assert!(t_yaml.contains("lora_llama3_1_8b"));
        assert!(t_yaml.contains("llama3_tokenizer"));
        assert!(t_yaml.contains("quantize_base: true"));
        let t_sh = fs::read_to_string(&t_script).unwrap();
        assert!(t_sh.contains("tune run --nproc_per_node 2 lora_finetune_distributed"));

        // verl
        let tmp_v = tempdir().unwrap();
        let v_cfg = make_cfg(
            FinetuneBackend::Verl,
            FinetuneMethod::Lora,
            FinetuneParadigm::Grpo,
            "Qwen/Qwen2.5-7B-Instruct",
        );
        let (v_path, v_script, _) = generate_training_artifacts(
            &v_cfg,
            tmp_v.path(),
            &tmp_v.path().join("train.jsonl"),
            &tmp_v.path().join("val.jsonl"),
            &tmp_v.path().join("out"),
        )
        .unwrap();
        assert_eq!(v_path.file_name().unwrap(), "verl_grpo.yaml");
        let v_yaml = fs::read_to_string(&v_path).unwrap();
        assert!(v_yaml.contains("adv_estimator: grpo"));
        assert!(v_yaml.contains("supported_engines: [vllm, sglang]"));
        let v_sh = fs::read_to_string(&v_script).unwrap();
        assert!(v_sh.contains("ROLLOUT_ENGINE"));
        assert!(v_sh.contains("sglang"));

        // DeepSpeed generates BOTH ds_zero3.json and deepspeed_config.json
        let tmp_d = tempdir().unwrap();
        let d_cfg = make_cfg(
            FinetuneBackend::DeepSpeed,
            FinetuneMethod::Full,
            FinetuneParadigm::SftChatml,
            "Qwen/Qwen2.5-7B-Instruct",
        );
        let (d_path, _, _) = generate_training_artifacts(
            &d_cfg,
            tmp_d.path(),
            &tmp_d.path().join("train.jsonl"),
            &tmp_d.path().join("val.jsonl"),
            &tmp_d.path().join("out"),
        )
        .unwrap();
        assert_eq!(d_path.file_name().unwrap(), "deepspeed_config.json");
        let ds_zero3_path = tmp_d.path().join("ds_zero3.json");
        assert!(ds_zero3_path.is_file());
        let z3: Value = serde_json::from_str(&fs::read_to_string(&ds_zero3_path).unwrap()).unwrap();
        assert_eq!(z3["zero_optimization"]["stage"], 3);
        assert_eq!(z3["bf16"]["enabled"], true);

        // ms-swift multimodal VisionOcr & SpeechAsr
        for (paradigm, expected_modality, expected_flag) in [
            (FinetuneParadigm::VisionOcr, "vision", "--freeze_vit false"),
            (FinetuneParadigm::SpeechAsr, "audio", "--freeze_aligner false"),
        ] {
            let tmp_m = tempdir().unwrap();
            let m_cfg = make_cfg(
                FinetuneBackend::MsSwift,
                FinetuneMethod::Qlora,
                paradigm,
                "Qwen/Qwen2.5-VL-7B-Instruct",
            );
            let (m_path, m_script, _) = generate_training_artifacts(
                &m_cfg,
                tmp_m.path(),
                &tmp_m.path().join("train.jsonl"),
                &tmp_m.path().join("val.jsonl"),
                &tmp_m.path().join("out"),
            )
            .unwrap();
            let m_json: Value =
                serde_json::from_str(&fs::read_to_string(&m_path).unwrap()).unwrap();
            assert_eq!(m_json["modality"], expected_modality);
            assert_eq!(m_json["quant_bits"], 4);
            let sh = fs::read_to_string(&m_script).unwrap();
            assert!(sh.contains(expected_flag));
        }
    }

    #[test]
    fn test_rejects_empty_base_model_and_quotes_paths_with_spaces() {
        let tmp = tempdir().unwrap();
        let bad = FinetuneConfig {
            base_model: "   ".to_string(),
            ..Default::default()
        };
        assert!(generate_training_artifacts(
            &bad,
            tmp.path(),
            &tmp.path().join("train.jsonl"),
            &tmp.path().join("val.jsonl"),
            &tmp.path().join("out"),
        )
        .is_err());

        for &backend in ALL_BACKENDS {
            let spaced = tmp.path().join(format!("my {} export dir", backend.as_str()));
            let train = spaced.join("train file.jsonl");
            let val = spaced.join("val file.jsonl");
            let out = spaced.join("out dir");
            let cfg = make_cfg(
                backend,
                FinetuneMethod::Lora,
                FinetuneParadigm::SftChatml,
                "mlx-community/Qwen2.5-7B-Instruct-4bit",
            );
            let (_, script_path, _) =
                generate_training_artifacts(&cfg, &spaced, &train, &val, &out).unwrap();
            let sh = fs::read_to_string(&script_path).unwrap();
            let expected_out = if backend == FinetuneBackend::Mlx {
                shell_quote(&path_str(&out.join("adapters")))
            } else {
                shell_quote(&path_str(&out))
            };
            assert!(
                sh.contains(&expected_out),
                "backend {:?} run_train.sh must shell-quote output path with spaces: {}",
                backend,
                expected_out
            );
            if matches!(
                backend,
                FinetuneBackend::Mlx | FinetuneBackend::Verl | FinetuneBackend::MsSwift
            ) {
                assert!(
                    sh.contains(&shell_quote(&path_str(&train))),
                    "backend {:?} run_train.sh must shell-quote train path with spaces",
                    backend
                );
                assert!(
                    sh.contains(&shell_quote(&path_str(&val))),
                    "backend {:?} run_train.sh must shell-quote val path with spaces",
                    backend
                );
            }
        }
    }

    #[test]
    fn test_rtx_qlora_vram_saving_flags_across_backends() {
        // JSON-based GPU backends: TRL, Unsloth, DeepSpeed
        for backend in [
            FinetuneBackend::Trl,
            FinetuneBackend::Unsloth,
            FinetuneBackend::DeepSpeed,
        ] {
            let tmp_q = tempdir().unwrap();
            let q_cfg = make_cfg(
                backend,
                FinetuneMethod::Qlora,
                FinetuneParadigm::SftChatml,
                "Qwen/Qwen2.5-7B-Instruct",
            );
            let (q_path, _, _) = generate_training_artifacts(
                &q_cfg,
                tmp_q.path(),
                &tmp_q.path().join("train.jsonl"),
                &tmp_q.path().join("val.jsonl"),
                &tmp_q.path().join("out"),
            )
            .unwrap();
            let q_json: Value =
                serde_json::from_str(&fs::read_to_string(&q_path).unwrap()).unwrap();
            assert_eq!(
                q_json["training_args"]["gradient_checkpointing"], true,
                "{:?} QLoRA must enable gradient_checkpointing",
                backend
            );
            assert_eq!(
                q_json["training_args"]["optim"], "paged_adamw_8bit",
                "{:?} QLoRA must use paged_adamw_8bit",
                backend
            );

            let tmp_f = tempdir().unwrap();
            let f_cfg = make_cfg(
                backend,
                FinetuneMethod::Full,
                FinetuneParadigm::SftChatml,
                "Qwen/Qwen2.5-7B-Instruct",
            );
            let (f_path, _, _) = generate_training_artifacts(
                &f_cfg,
                tmp_f.path(),
                &tmp_f.path().join("train.jsonl"),
                &tmp_f.path().join("val.jsonl"),
                &tmp_f.path().join("out"),
            )
            .unwrap();
            let f_json: Value =
                serde_json::from_str(&fs::read_to_string(&f_path).unwrap()).unwrap();
            assert_eq!(
                f_json["training_args"]["gradient_checkpointing"], true,
                "{:?} Full FT must keep gradient_checkpointing enabled",
                backend
            );
            assert_eq!(
                f_json["training_args"]["optim"], "adamw_torch",
                "{:?} Full FT must use adamw_torch",
                backend
            );
        }

        // LLaMA-Factory: gradient_checkpointing: true, flash_attn: auto, paged_adamw_8bit for QLoRA
        let tmp_lf = tempdir().unwrap();
        let lf_cfg = make_cfg(
            FinetuneBackend::LlamaFactory,
            FinetuneMethod::Qlora,
            FinetuneParadigm::SftChatml,
            "Qwen/Qwen2.5-7B-Instruct",
        );
        let (lf_path, _, _) = generate_training_artifacts(
            &lf_cfg,
            tmp_lf.path(),
            &tmp_lf.path().join("train.jsonl"),
            &tmp_lf.path().join("val.jsonl"),
            &tmp_lf.path().join("out"),
        )
        .unwrap();
        let lf_yaml = fs::read_to_string(&lf_path).unwrap();
        assert!(lf_yaml.contains("gradient_checkpointing: true"));
        assert!(lf_yaml.contains("flash_attn: auto"));
        assert!(lf_yaml.contains("optim: paged_adamw_8bit"));
        assert!(lf_yaml.contains("double_quantization: true"));

        // Axolotl: gradient_checkpointing: true, flash_attention: true, optimizer: paged_adamw_8bit
        let tmp_ax = tempdir().unwrap();
        let ax_cfg = make_cfg(
            FinetuneBackend::Axolotl,
            FinetuneMethod::Qlora,
            FinetuneParadigm::SftChatml,
            "Qwen/Qwen2.5-7B-Instruct",
        );
        let (ax_path, _, _) = generate_training_artifacts(
            &ax_cfg,
            tmp_ax.path(),
            &tmp_ax.path().join("train.jsonl"),
            &tmp_ax.path().join("val.jsonl"),
            &tmp_ax.path().join("out"),
        )
        .unwrap();
        let ax_yaml = fs::read_to_string(&ax_path).unwrap();
        assert!(ax_yaml.contains("gradient_checkpointing: true"));
        assert!(ax_yaml.contains("flash_attention: true"));
        assert!(ax_yaml.contains("optimizer: paged_adamw_8bit"));
        assert!(ax_yaml.contains("bnb_4bit_quant_type: nf4"));

        // Torchtune QLoRA: PagedAdamW8bit + activation checkpointing & offloading
        let tmp_tt = tempdir().unwrap();
        let tt_cfg = make_cfg(
            FinetuneBackend::Torchtune,
            FinetuneMethod::Qlora,
            FinetuneParadigm::SftChatml,
            "Qwen/Qwen2.5-7B-Instruct",
        );
        let (tt_path, _, _) = generate_training_artifacts(
            &tt_cfg,
            tmp_tt.path(),
            &tmp_tt.path().join("train.jsonl"),
            &tmp_tt.path().join("val.jsonl"),
            &tmp_tt.path().join("out"),
        )
        .unwrap();
        let tt_yaml = fs::read_to_string(&tt_path).unwrap();
        assert!(tt_yaml.contains("bitsandbytes.optim.PagedAdamW8bit"));
        assert!(tt_yaml.contains("enable_activation_checkpointing: true"));
        assert!(tt_yaml.contains("enable_activation_offloading: true"));
    }

    #[test]
    fn test_verl_grpo_supports_both_vllm_and_sglang_rollout_engines() {
        let tmp = tempdir().unwrap();
        let mut cfg = make_cfg(
            FinetuneBackend::Verl,
            FinetuneMethod::Qlora,
            FinetuneParadigm::Grpo,
            "Qwen/Qwen2.5-7B-Instruct",
        );
        cfg.num_gpus = 1;
        let (cfg_path, script_path, notes) = generate_training_artifacts(
            &cfg,
            tmp.path(),
            &tmp.path().join("train.jsonl"),
            &tmp.path().join("val.jsonl"),
            &tmp.path().join("out"),
        )
        .unwrap();

        let yaml = fs::read_to_string(&cfg_path).unwrap();
        assert!(yaml.contains("name: ${ROLLOUT_ENGINE:-vllm}"));
        assert!(yaml.contains("ROLLOUT_ENGINE=sglang"));
        assert!(yaml.contains("supported_engines: [vllm, sglang]"));
        assert!(yaml.contains("enable_gradient_checkpointing: true"));
        assert!(yaml.contains("param_offload: true"));
        assert!(yaml.contains("optimizer_offload: true"));
        assert!(yaml.contains("gpu_memory_utilization: 0.50"));

        let sh = fs::read_to_string(&script_path).unwrap();
        assert!(sh.contains("export ROLLOUT_ENGINE=\"${ROLLOUT_ENGINE:-vllm}\""));
        assert!(sh.contains("actor_rollout_ref.rollout.name=$ROLLOUT_ENGINE"));
        assert!(sh.contains("sglang"));
        assert!(notes.iter().any(|n| n.contains("ROLLOUT_ENGINE=sglang")));
    }

    #[test]
    fn test_ms_swift_multimodal_model_type_and_flags() {
        // VisionOcr
        let tmp_v = tempdir().unwrap();
        let v_cfg = make_cfg(
            FinetuneBackend::MsSwift,
            FinetuneMethod::Qlora,
            FinetuneParadigm::VisionOcr,
            "Qwen/Qwen2.5-VL-7B-Instruct",
        );
        let (v_path, v_script, _) = generate_training_artifacts(
            &v_cfg,
            tmp_v.path(),
            &tmp_v.path().join("train.jsonl"),
            &tmp_v.path().join("val.jsonl"),
            &tmp_v.path().join("out"),
        )
        .unwrap();
        let v_json: Value = serde_json::from_str(&fs::read_to_string(&v_path).unwrap()).unwrap();
        assert_eq!(v_json["modality"], "vision");
        assert_eq!(v_json["model_type"], "qwen2_5_vl");
        assert_eq!(v_json["optim"], "paged_adamw_8bit");
        let v_sh = fs::read_to_string(&v_script).unwrap();
        assert!(v_sh.contains("--model_type qwen2_5_vl"));
        assert!(v_sh.contains("--freeze_vit false"));
        assert!(v_sh.contains("--freeze_aligner false"));
        assert!(v_sh.contains("--optim paged_adamw_8bit"));
        assert!(v_sh.contains("MAX_PIXELS"));

        // SpeechAsr
        let tmp_a = tempdir().unwrap();
        let a_cfg = make_cfg(
            FinetuneBackend::MsSwift,
            FinetuneMethod::Lora,
            FinetuneParadigm::SpeechAsr,
            "openai/whisper-large-v3",
        );
        let (a_path, a_script, _) = generate_training_artifacts(
            &a_cfg,
            tmp_a.path(),
            &tmp_a.path().join("train.jsonl"),
            &tmp_a.path().join("val.jsonl"),
            &tmp_a.path().join("out"),
        )
        .unwrap();
        let a_json: Value = serde_json::from_str(&fs::read_to_string(&a_path).unwrap()).unwrap();
        assert_eq!(a_json["modality"], "audio");
        assert_eq!(a_json["model_type"], "whisper");
        assert_eq!(a_json["optim"], "adamw_torch");
        let a_sh = fs::read_to_string(&a_script).unwrap();
        assert!(a_sh.contains("--model_type whisper"));
        assert!(a_sh.contains("--freeze_aligner false"));
        assert!(a_sh.contains("SAMPLING_RATE"));

        // Text SFT leaves model_type auto-detected
        let tmp_t = tempdir().unwrap();
        let t_cfg = make_cfg(
            FinetuneBackend::MsSwift,
            FinetuneMethod::Qlora,
            FinetuneParadigm::SftChatml,
            "Qwen/Qwen2.5-7B-Instruct",
        );
        let (t_path, t_script, _) = generate_training_artifacts(
            &t_cfg,
            tmp_t.path(),
            &tmp_t.path().join("train.jsonl"),
            &tmp_t.path().join("val.jsonl"),
            &tmp_t.path().join("out"),
        )
        .unwrap();
        let t_json: Value = serde_json::from_str(&fs::read_to_string(&t_path).unwrap()).unwrap();
        assert!(t_json["model_type"].is_null());
        let t_sh = fs::read_to_string(&t_script).unwrap();
        assert!(!t_sh.contains("--model_type"));
    }
}
