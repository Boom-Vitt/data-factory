/* PanyaForge — Zero-dependency Bilingual (TH/EN) i18n Engine & Core Shared Helpers (window.PF) */
(function (global) {
  'use strict';

  const PF = (global.PF = global.PF || {});
  const STORAGE_KEY = 'panyaforge_lang';
  const BEARER_STORAGE_KEY = 'panyaforge_bearer_token';
  const HTML_ESC_RE = /[&<>"']/g;
  const HTML_ESC_MAP = {
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  };
  const VALID_TOAST_KINDS = new Set(['info', 'success', 'warn', 'warning', 'error']);

  /** Strict HTML escaping for safe DOM interpolation (zero XSS). */
  function esc(str) {
    if (str === null || str === undefined) return '';
    return String(str).replace(HTML_ESC_RE, (ch) => HTML_ESC_MAP[ch]);
  }

  /** Format byte counts into human-readable B / KB / MB / GB / TB. */
  function fmtBytes(bytes) {
    const num = Number(bytes);
    if (!Number.isFinite(num) || num === 0) return '0 B';
    const sign = num < 0 ? '-' : '';
    let value = Math.abs(num);
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    let idx = 0;
    while (value >= 1024 && idx < units.length - 1) {
      value /= 1024;
      idx += 1;
    }
    if (idx === 0) return sign + Math.round(value) + ' B';
    const formatted = value >= 100 ? value.toFixed(0) : value.toFixed(1);
    return sign + formatted + ' ' + units[idx];
  }

  /** Format seconds into concise duration strings: 45s, 3m 12s, 1h 05m. */
  function fmtDuration(secs) {
    const num = Number(secs);
    if (!Number.isFinite(num) || num <= 0) return '0s';
    const total = Math.round(num);
    if (total < 60) return total + 's';
    const hours = Math.floor(total / 3600);
    const mins = Math.floor((total % 3600) / 60);
    const remSecs = total % 60;
    const pad2 = (n) => (n < 10 ? '0' + n : String(n));
    if (hours > 0) return hours + 'h ' + pad2(mins) + 'm';
    return mins + 'm ' + pad2(remSecs) + 's';
  }

  /** Append an auto-dismissing accessible toast to #toast-region. */
  function toast(message, kind) {
    if (typeof document === 'undefined') return null;
    let region = document.getElementById('toast-region');
    if (!region) {
      region = document.createElement('div');
      region.id = 'toast-region';
      region.className = 'toast-region';
      region.setAttribute('aria-live', 'polite');
      region.setAttribute('aria-relevant', 'additions removals');
      if (document.body) document.body.appendChild(region);
      else return null;
    }

    const rawKind = typeof kind === 'string' ? kind.toLowerCase() : 'info';
    const safeKind = VALID_TOAST_KINDS.has(rawKind) ? (rawKind === 'warning' ? 'warn' : rawKind) : 'info';
    const text = message === null || message === undefined ? '' : String(message);

    while (region.children.length >= 5) {
      region.removeChild(region.firstChild);
    }

    const el = document.createElement('div');
    el.className = 'toast toast-' + safeKind;
    el.setAttribute('role', safeKind === 'error' ? 'alert' : 'status');
    el.setAttribute('aria-live', safeKind === 'error' ? 'assertive' : 'polite');

    const msgSpan = document.createElement('span');
    msgSpan.className = 'toast-msg';
    msgSpan.textContent = text;

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'toast-close';
    closeBtn.setAttribute('aria-label', t('btn_close', 'Close'));
    closeBtn.textContent = '×';

    el.appendChild(msgSpan);
    el.appendChild(closeBtn);
    region.appendChild(el);

    let dismissed = false;
    const dismiss = () => {
      if (dismissed) return;
      dismissed = true;
      el.classList.add('toast-leaving');
      setTimeout(() => {
        if (el.parentNode) el.parentNode.removeChild(el);
      }, 220);
    };

    closeBtn.addEventListener('click', dismiss);
    const ttl = safeKind === 'error' ? 6000 : 4200;
    const timer = setTimeout(dismiss, ttl);
    el.addEventListener('mouseenter', () => clearTimeout(timer), { once: true });

    return el;
  }

  /** Read optional Bearer token for remote/VPS sessions from sessionStorage safely. */
  function getBearerToken() {
    try {
      if (typeof sessionStorage === 'undefined') return '';
      const raw = sessionStorage.getItem(BEARER_STORAGE_KEY);
      return typeof raw === 'string' ? raw.trim() : '';
    } catch (_err) {
      return '';
    }
  }

  /** Store or clear optional Bearer token in sessionStorage safely (never logs the token). */
  function setBearerToken(tok) {
    const cleaned = tok === null || tok === undefined ? '' : String(tok).trim();
    try {
      if (typeof sessionStorage === 'undefined') return false;
      if (cleaned) {
        sessionStorage.setItem(BEARER_STORAGE_KEY, cleaned);
      } else {
        sessionStorage.removeItem(BEARER_STORAGE_KEY);
      }
      return true;
    } catch (_err) {
      return false;
    }
  }

  /**
   * Thin fetch wrapper for JSON APIs.
   * Parses JSON, supports custom headers (e.g. X-HF-Token), and throws a clean
   * Error with the server's data.error message on non-2xx responses.
   */
  async function api(path, opts) {
    const options = Object.assign({}, opts || {});
    const headers = new Headers(options.headers || {});
    if (!headers.has('Accept')) {
      headers.set('Accept', 'application/json');
    }
    if (!headers.has('Authorization')) {
      const rawTok = typeof PF.getBearerToken === 'function' ? PF.getBearerToken() : getBearerToken();
      const token = typeof rawTok === 'string' ? rawTok.trim() : '';
      if (token) {
        headers.set('Authorization', 'Bearer ' + token);
      }
    }

    if (
      options.body !== undefined &&
      options.body !== null &&
      typeof options.body === 'object' &&
      !(options.body instanceof FormData) &&
      !(options.body instanceof Blob) &&
      !(options.body instanceof ArrayBuffer) &&
      !(options.body instanceof URLSearchParams) &&
      !ArrayBuffer.isView(options.body)
    ) {
      if (!headers.has('Content-Type')) {
        headers.set('Content-Type', 'application/json');
      }
      options.body = JSON.stringify(options.body);
    } else if (typeof options.body === 'string' && !headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }

    options.headers = headers;

    let res;
    try {
      res = await fetch(path, options);
    } catch (networkErr) {
      const err = new Error(
        networkErr && networkErr.message ? networkErr.message : t('toast_network_error', 'Network request failed')
      );
      err.cause = networkErr;
      err.status = 0;
      throw err;
    }

    let data = null;
    const contentType = (res.headers.get('content-type') || '').toLowerCase();
    const rawText = res.status === 204 ? '' : await res.text();

    if (rawText) {
      if (contentType.includes('application/json') || rawText.trim().startsWith('{') || rawText.trim().startsWith('[')) {
        try {
          data = JSON.parse(rawText);
        } catch (_parseErr) {
          data = { raw: rawText };
        }
      } else {
        data = { raw: rawText };
      }
    }

    if (!res.ok) {
      const serverMsg =
        (data && typeof data === 'object' && (data.error || data.message || data.detail)) ||
        (rawText && rawText.length < 300 ? rawText.trim() : '') ||
        'HTTP ' + res.status + (res.statusText ? ' ' + res.statusText : '');
      const err = new Error(String(serverMsg));
      err.status = res.status;
      err.data = data;
      throw err;
    }

    return data;
  }

  /** Comprehensive bilingual Thai + English dictionary. */
  const DICT = {
    en: {
      // Brand, header & global UI
      app_name: 'PanyaForge',
      app_tagline: 'Local-First Living AI Second Brain & Model Foundry — Capture, Evolve via GraphRAG & MCP, Fine-Tune & Serve',
      lang_label: 'Language',
      lang_en: 'EN',
      lang_th: 'ไทย',
      hw_detecting: 'Detecting local hardware...',
      hw_summary: 'Hardware Profile',
      hw_gpu: 'GPU',
      hw_vram: 'VRAM',
      hw_ram: 'System RAM',
      hw_cpu: 'CPU',
      hw_arch: 'Architecture',
      hw_disk_free: 'Free Disk',
      server_online: 'API Connected',
      server_offline: 'Offline / Static Mode',
      loading: 'Loading...',
      none: 'None',
      yes: 'Yes',
      no: 'No',
      optional: 'Optional',
      required: 'Required',

      // Static mode banner
      static_mode_title: 'Static Preview Mode',
      static_mode_banner: 'Viewing PanyaForge in static preview mode. Start the local PanyaForge server (`panyaforge serve`) to enable live collection, HuggingFace downloads, training, and model serving.',
      static_mode_hint: 'Read-only preview — run the local Rust server for full execution.',
      static_mode_badge: 'Static Mode',

      // Navigation tabs
      tab_factory: 'PanyaForge Studio',
      tab_hf: 'HuggingFace Hub',
      tab_preprocess: 'Pre-Processing',
      tab_finetune: 'Fine-Tuning',
      tab_postprocess: 'Post-Process & Eval',
      tab_deploy: 'Deploy & Serve',
      tab_explore: 'Explore & Search',

      // Action buttons
      btn_collect: 'Collect Data',
      btn_download_hf: 'Download from HuggingFace',
      btn_inspect_files: 'Inspect Files',
      btn_search: 'Search',
      btn_cancel: 'Cancel',
      btn_delete: 'Delete',
      btn_finetune: 'Fine-Tune',
      btn_use_finetune: 'Use for Fine-Tuning',
      btn_use_deploy: 'Use for Deploy',
      btn_run_preprocess: 'Run Pre-Processing',
      btn_export: 'Export',
      btn_export_all: 'Export All',
      btn_launch_train: 'Launch Training',
      btn_run_postprocess: 'Run Post-Processing',
      btn_preview_tpl: 'Preview Chat Template',
      btn_run_eval: 'Run Evaluation',
      btn_gen_mc: 'Generate Model Card',
      btn_copy: 'Copy',
      btn_deploy_plan: 'Build Deploy Plan',
      btn_deploy_serve: 'Launch Server',
      btn_stop: 'Stop',
      btn_import: 'Import Files',
      btn_ocr: 'Run OCR',
      btn_asr: 'Transcribe Audio (ASR)',
      btn_refresh: 'Refresh',
      btn_save: 'Save',
      btn_reset: 'Reset',
      btn_close: 'Close',
      btn_clear: 'Clear',
      btn_apply: 'Apply',
      btn_install: 'Install Runtime',
      btn_verify: 'Verify',
      btn_resume: 'Resume',
      btn_view_logs: 'View Logs',
      btn_test_endpoint: 'Test Endpoint',
      btn_send_prompt: 'Send Prompt',

      // Status chips
      status_idle: 'Idle',
      status_queued: 'Queued',
      status_running: 'Running',
      status_downloading: 'Downloading...',
      status_completed: 'Completed',
      status_done: 'Done',
      status_failed: 'Failed',
      status_error: 'Error',
      status_cancelled: 'Cancelled',
      status_paused: 'Paused',
      status_ready: 'Ready',
      status_serving: 'Serving',
      status_stopped: 'Stopped',
      status_installed: 'Installed',
      status_missing: 'Not Installed',
      status_checking: 'Checking...',
      status_gated: 'Gated Model',
      status_cached: 'Cached Locally',
      status_local: 'Local',
      status_online: 'Online',
      status_offline: 'Offline',

      // Tab 1: PanyaForge Capture & Multimodal Studio
      factory_title: 'PanyaForge Capture & Multimodal Studio',
      factory_subtitle: 'Collect coding agent transcripts, import local documents, extract text with OCR, and transcribe audio with ASR.',
      factory_sources_title: 'Agent & Workspace Sources',
      factory_import_title: 'Document & Dataset Import',
      factory_media_title: 'Multimodal Extraction (OCR & ASR)',
      factory_stats_records: 'Records',
      factory_stats_conversations: 'Conversations',
      factory_stats_tokens: 'Est. Tokens',
      factory_stats_sources: 'Active Sources',
      factory_stats_size: 'Dataset Size',
      factory_redact_pii: 'Auto-redact secrets & PII',
      factory_output_dir: 'Output Directory',
      factory_source_path: 'Source Path or Directory',
      factory_source_path_ph: '/path/to/docs, JSONL, PDF, CSV, or audio files',
      factory_ocr_lang: 'OCR Languages',
      factory_ocr_lang_ph: 'tha+eng',
      factory_asr_model: 'Whisper / ASR Model',
      factory_asr_lang: 'Audio Language',
      factory_recent_runs: 'Recent Collection & Import Runs',

      // Tab 2: HuggingFace Hub
      hf_title: 'Download Models from HuggingFace',
      hf_subtitle: 'Search HuggingFace Hub, inspect safetensors/GGUF/MLX files, and download models straight to your local cache with resumable transfers.',
      hf_search_title: 'Search HuggingFace Hub',
      hf_search_ph: 'Search repo ID or keyword (e.g. Qwen/Qwen2.5-7B-Instruct, Typhoon, Llama-3.2)...',
      hf_repo_label: 'Repository ID',
      hf_repo_ph: 'org/model-name (e.g. Qwen/Qwen2.5-7B-Instruct)',
      hf_revision_label: 'Branch / Revision',
      hf_revision_ph: 'main',
      hf_token_label: 'HF Access Token (for gated/private repos)',
      hf_token_ph: 'hf_xxxxxxxxxxxxxxxxxxxx (sent via X-HF-Token header only)',
      hf_token_hint: 'Never written to disk by default; sent only in the request header.',
      hf_filter_format: 'Format Filter',
      hf_filter_all: 'All Formats',
      hf_filter_gguf: 'GGUF (llama.cpp / Ollama)',
      hf_filter_mlx: 'MLX (Apple Silicon)',
      hf_filter_safetensors: 'Safetensors (vLLM / Training)',
      hf_curated_title: 'Recommended Models for Your Hardware',
      hf_files_title: 'Repository Files',
      hf_files_empty: 'Enter a repo ID and click Inspect Files to browse downloadable artifacts.',
      hf_file_select_all: 'Select All',
      hf_file_selected: 'Selected',
      hf_downloads_title: 'Active Downloads',
      hf_downloading: 'Downloading...',
      hf_downloaded: 'Download Complete',
      hf_local_models: 'Local Models',
      hf_local_empty: 'No local models downloaded yet.',
      hf_speed: 'Speed',
      hf_eta: 'ETA',
      hf_progress: 'Progress',
      hf_size: 'Size',
      hf_likes: 'Likes',
      hf_downloads_count: 'Downloads',
      hf_gated_notice: 'Gated repository — provide a HuggingFace token with granted access.',
      hf_quant_pick: 'Select Quantization / Files',

      // Tab 3: Pre-Processing
      pre_title: 'Dataset Pre-Processing & Curation Pipeline',
      pre_subtitle: 'Clean, deduplicate, redact PII, filter quality, format chat templates, and split datasets into training-ready exports.',
      pre_input_label: 'Input Dataset',
      pre_input_ph: 'Select collected dataset or path...',
      pre_stages_title: 'Pipeline Stages',
      pre_stage_normalize: 'Unicode & Whitespace Normalization',
      pre_stage_redact: 'PII & Secret Redaction',
      pre_stage_dedup_exact: 'Exact Deduplication (SHA-256)',
      pre_stage_dedup_fuzzy: 'Fuzzy MinHash Deduplication',
      pre_stage_quality: 'Quality & Length Filtering',
      pre_stage_lang: 'Language Detection Filter',
      pre_stage_template: 'Chat Template Alignment',
      pre_min_chars: 'Min Characters',
      pre_max_chars: 'Max Characters',
      pre_dedup_threshold: 'Fuzzy Jaccard Threshold',
      pre_lang_filter: 'Keep Languages',
      pre_lang_filter_ph: 'th, en',
      pre_split_train: 'Train Split (%)',
      pre_split_val: 'Validation Split (%)',
      pre_split_test: 'Test Split (%)',
      pre_export_format: 'Export Format',
      pre_fmt_chatml: 'ChatML JSONL',
      pre_fmt_sharegpt: 'ShareGPT JSONL',
      pre_fmt_alpaca: 'Alpaca JSONL',
      pre_fmt_dpo: 'DPO Preference Pairs',
      pre_fmt_raw: 'Raw Text / CPT JSONL',
      pre_fmt_parquet: 'Apache Parquet',
      pre_metrics_before: 'Before',
      pre_metrics_after: 'After',
      pre_metrics_removed: 'Removed',
      pre_metrics_redactions: 'Redactions',
      pre_report_title: 'Pre-Processing Summary',

      // Tab 4: Fine-Tuning
      ft_title: 'Local Fine-Tuning Studio',
      ft_subtitle: 'Configure and launch supervised, preference, reinforcement, or continued pre-training runs tailored to your GPU or Apple Silicon.',
      ft_paradigm_label: 'Training Paradigm',
      ft_paradigm_sft: 'SFT (Supervised Fine-Tuning)',
      ft_paradigm_lora: 'LoRA (Low-Rank Adaptation)',
      ft_paradigm_qlora: 'QLoRA (4-bit Quantized LoRA)',
      ft_paradigm_full: 'Full Parameter Fine-Tuning',
      ft_paradigm_dpo: 'DPO (Direct Preference Optimization)',
      ft_paradigm_orpo: 'ORPO (Odds Ratio Preference Optimization)',
      ft_paradigm_grpo: 'GRPO (Group Relative Policy Optimization)',
      ft_paradigm_kto: 'KTO (Kahneman-Tversky Optimization)',
      ft_paradigm_cpt: 'CPT (Continued Pre-Training)',
      ft_paradigm_distill: 'Knowledge Distillation',
      ft_paradigm_embed: 'Embedding / Reranker Fine-Tuning',
      ft_paradigm_vlm: 'Multimodal / VLM Fine-Tuning',
      ft_backend_label: 'Training Backend',
      ft_backend_auto: 'Auto-Select for Hardware',
      ft_model_label: 'Base Model',
      ft_model_ph: 'Local model path or HuggingFace repo ID',
      ft_dataset_label: 'Training Dataset',
      ft_dataset_ph: 'Path to processed JSONL / Parquet dataset',
      ft_output_label: 'Adapter / Output Name',
      ft_output_ph: 'panya-qwen25-7b-th-lora',
      ft_epochs: 'Epochs',
      ft_batch_size: 'Batch Size',
      ft_grad_accum: 'Gradient Accumulation',
      ft_lr: 'Learning Rate',
      ft_max_seq: 'Max Sequence Length',
      ft_lora_r: 'LoRA Rank (r)',
      ft_lora_alpha: 'LoRA Alpha',
      ft_lora_dropout: 'LoRA Dropout',
      ft_precision: 'Precision / Quantization',
      ft_vram_estimate: 'Estimated VRAM / Memory',
      ft_jobs_title: 'Training Jobs & Live Telemetry',
      ft_loss_label: 'Loss',
      ft_step_label: 'Step',
      ft_tokens_sec: 'Tokens/sec',
      ft_logs_title: 'Training Logs',

      // Tab 5: Post-Processing & Evaluation
      post_title: 'Post-Processing, Quantization & Evaluation',
      post_subtitle: 'Merge LoRA adapters, quantize weights for target runtimes, inspect chat templates, run benchmarks, and generate Model Cards.',
      post_merge_title: 'Adapter Merge & Quantization',
      post_adapter_label: 'LoRA Adapter Path',
      post_adapter_ph: 'Path to trained adapter directory',
      post_base_label: 'Base Model Path',
      post_quant_label: 'Target Quantization',
      post_quant_gguf_q4: 'GGUF Q4_K_M (Balanced)',
      post_quant_gguf_q5: 'GGUF Q5_K_M (Higher Quality)',
      post_quant_gguf_q8: 'GGUF Q8_0 (Near-Lossless)',
      post_quant_mlx_4bit: 'MLX 4-bit (Apple Silicon)',
      post_quant_awq: 'AWQ 4-bit (vLLM / SGLang)',
      post_quant_gptq: 'GPTQ 4-bit',
      post_quant_fp8: 'FP8 (RTX 40/50 / Hopper)',
      post_quant_exl2: 'EXL2 (ExLlamaV2)',
      post_tpl_title: 'Chat Template Preview & Validator',
      post_tpl_system: 'System Prompt',
      post_tpl_user: 'Sample User Message',
      post_tpl_user_ph: 'Explain how LoRA works in Thai and English.',
      post_tpl_rendered: 'Rendered Prompt Tokens',
      post_eval_title: 'Model Evaluation & Benchmarks',
      post_eval_suite: 'Evaluation Suite',
      post_eval_suite_th: 'Thai & Bilingual QA',
      post_eval_suite_code: 'Code & Reasoning',
      post_eval_suite_ppl: 'Perplexity (Validation Set)',
      post_eval_suite_judge: 'LLM-as-a-Judge Rubric',
      post_eval_results: 'Evaluation Scores',
      post_mc_title: 'Model Card Generator',
      post_mc_preview: 'Generated README.md / Model Card',

      // Tab 6: Multi-Platform Deploy & Serve
      deploy_title: 'Multi-Platform Deploy & Local Serving',
      deploy_subtitle: 'Generate optimal serving configs and launch OpenAI-compatible endpoints across NVIDIA RTX, Apple Silicon, CPU, and Edge runtimes.',
      deploy_runtime_label: 'Target Inference Runtime',
      deploy_runtime_vllm: 'vLLM (NVIDIA RTX / CUDA)',
      deploy_runtime_sglang: 'SGLang (High-Throughput CUDA)',
      deploy_runtime_trtllm: 'TensorRT-LLM (NVIDIA FP8/FP4)',
      deploy_runtime_mlx: 'MLX (Apple Silicon Unified Memory)',
      deploy_runtime_llamacpp: 'llama.cpp (Cross-Platform GGUF)',
      deploy_runtime_ollama: 'Ollama (Local Modelfile Server)',
      deploy_runtime_exllamav2: 'ExLlamaV2 (Fast 4-bit EXL2 GPU)',
      deploy_runtime_onnx: 'ONNX Runtime GenAI (DirectML / CPU)',
      deploy_runtime_openvino: 'OpenVINO (Intel CPU / Arc / NPU)',
      deploy_model_label: 'Model to Serve',
      deploy_model_ph: 'Choose a local model or GGUF/MLX path',
      deploy_host_label: 'Bind Host',
      deploy_port_label: 'Port',
      deploy_ctx_label: 'Context Length',
      deploy_tp_label: 'Tensor Parallel',
      deploy_gpu_util_label: 'GPU Memory Utilization',
      deploy_plan_title: 'Deployment Plan & Artifacts',
      deploy_cmd_label: 'Launch Command',
      deploy_docker_label: 'Docker Compose / Modelfile',
      deploy_endpoint_label: 'OpenAI-Compatible Endpoint',
      deploy_active_title: 'Running Model Servers',
      deploy_active_empty: 'No local inference servers are currently running.',
      deploy_playground_title: 'Quick Endpoint Playground',
      deploy_playground_ph: 'Send a test prompt to the active OpenAI-compatible server...',
      deploy_recommended: 'Recommended for your hardware',

      // Tab 7: Explore & Search
      explore_title: 'Dataset Explorer & Full-Text Search',
      explore_subtitle: 'Inspect collected records, search conversations, verify redactions, and audit training examples before fine-tuning.',
      explore_search_ph: 'Search prompts, responses, tool calls, or source tags...',
      explore_filter_source: 'Source',
      explore_filter_all: 'All Sources',
      explore_filter_lang: 'Language',
      explore_results_count: '{count} matching records',
      explore_record_detail: 'Record Inspector',
      explore_raw_json: 'Raw JSON',
      explore_prev: 'Previous',
      explore_next: 'Next',

      // Empty states, confirmations & toasts
      empty_no_data: 'No data available yet.',
      empty_no_models: 'No models found.',
      empty_no_results: 'No matching results.',
      empty_no_jobs: 'No active or past jobs.',
      confirm_delete: 'Are you sure you want to delete this item? This cannot be undone.',
      confirm_cancel: 'Cancel the running job?',
      confirm_stop_server: 'Stop this running inference server?',
      toast_copied: 'Copied to clipboard',
      toast_copy_failed: 'Failed to copy to clipboard',
      toast_saved: 'Saved successfully',
      toast_deleted: 'Deleted successfully',
      toast_cancelled: 'Job cancelled',
      toast_started: 'Job started',
      toast_completed: 'Completed successfully',
      toast_failed: 'Operation failed',
      toast_hf_download_started: 'Started downloading from HuggingFace',
      toast_hf_download_done: 'HuggingFace download complete',
      toast_hf_token_missing: 'This model is gated — enter your HF token first',
      toast_static_readonly: 'Action unavailable in static preview mode. Start the local server first.',
      toast_network_error: 'Could not reach the local PanyaForge API server.',

      // Phase 8 controls: HF catalog quick filters, Pre-Processing presets, Exported datasets & Saved deployments
      hf_cat_all: 'All',
      hf_cat_thai: 'Thai Typhoon',
      hf_cat_rtx: 'RTX AWQ/vLLM',
      hf_cat_mlx: 'Apple MLX',
      hf_cat_gguf: 'GGUF/Ollama',
      hf_cat_multimodal: 'OCR & ASR',
      pp_presets_label: 'Quick Presets',
      pp_preset_thai: 'Thai Strict',
      pp_preset_balanced: 'Balanced',
      pp_preset_fast: 'Fast Minimal',
      ft_exports_title: 'Exported Datasets Summary',
      ft_exports_empty: 'No exported datasets yet. Export a format above to inspect saved splits and configs.',
      exported_datasets_title: 'Exported Datasets',
      exported_datasets_empty: 'No exported datasets yet.',
      deploy_saved_title: 'Saved Deployments',
      deploy_saved_empty: 'No saved deployment plans yet. Generate a plan above to save scripts and configs.',
      saved_deployments_title: 'Saved Deployments',
      saved_deployments_empty: 'No saved deployment plans yet.',

      // Dotted UI keys (web/index.html)
      'header.mode_static': 'Static Snapshot',
      'header.mode_live': 'Live Server',
      'header.tagline': 'Local-First Living AI Second Brain & Model Foundry — GraphRAG, Skills, MCP & Local Fine-Tuning',
      'header.collect_now': 'Collect Now',
      'header.lang_toggle': 'ไทย',
      'header.theme_toggle': 'Theme',
      'banner.static_hint': 'Server offline — run `panyaforge` in Terminal to unlock live Second Brain, MCP, API, and fine-tuning controls.',
      'banner.reconnect_btn': 'Reconnect',

      'tabs.factory': 'PanyaForge Studio',
      'tabs.hf': 'HuggingFace Hub',
      'tabs.preprocess': 'Pre-Processing',
      'tabs.finetune': 'Fine-Tuning',
      'tabs.postprocess': 'Post-Process & Eval',
      'tabs.deploy': 'Deploy & Serve',
      'tabs.explore': 'Explorer',
      'tabs.brain': 'Living Brain & GraphRAG',

      'factory.title': 'PanyaForge Living AI Brain & Foundry',
      'factory.kpi_prefix': 'Your PanyaForge holds',
      'factory.kpi_sessions': 'conversations',
      'factory.kpi_messages': 'messages',
      'factory.kpi_from': 'from',
      'factory.kpi_packed': 'and has packed',
      'factory.kpi_pairs': 'question-and-answer pairs for training.',
      'factory.updated': 'Updated',
      'factory.local_only': 'Everything on this page stays on your computer.',
      'factory.stage_hint': 'Each machine is one AI agent: taller means more messages, a faster belt means a busier agent. Drag the floor to look around.',
      'factory.turn_left': 'Turn left',
      'factory.turn_right': 'Turn right',
      'factory.reset_view': 'Reset view',
      'factory.recs_title': 'What you can train with this data',
      'factory.recs_lead': 'Counted from your own conversations. The bar shows how many examples you have against a sensible minimum. Fine-tuning needs a GPU or Apple Silicon; searching and testing run on CPU.',
      'factory.more_title': 'Add more conversations',
      'factory.more_lead': 'More agents connected to PanyaForge means richer shared memory and training data above.',
      'factory.sources_title': 'What each agent sent in',
      'factory.tbl_agent': 'Agent',
      'factory.tbl_conversations': 'Conversations',
      'factory.tbl_messages': 'Messages',
      'factory.recent_title': 'Latest conversations',
      'factory.tbl_activity': 'Last activity',
      'factory.tbl_started': 'It started with',

      'hf.title': 'HuggingFace Model Hub & Download Center',
      'hf.lead': 'Download Thai & international weights directly into your local foundry cache with resumable transfers, file inspection, and instant Fine-Tune / Deploy handoff.',
      'hf.direct_title': 'Direct Model Download',
      'hf.direct_badge': 'Resumable · Local Cache',
      'hf.repo_label': 'Repository ID',
      'hf.rev_label': 'Revision / Branch',
      'hf.pattern_label': 'File Filter',
      'hf.pattern_all': 'All files',
      'hf.pattern_custom_opt': 'Custom pattern…',
      'hf.pattern_custom_label': 'Custom Pattern',
      'hf.token_label': 'HF Token (gated models)',
      'hf.btn_download': 'Download from HuggingFace',
      'hf.btn_inspect': 'Inspect Files',
      'hf.files_title': 'Repository File Inspector',
      'hf.downloads_title': 'Active Downloads Queue',
      'hf.downloads_empty': 'No active downloads yet.',
      'hf.search_title': 'Search HuggingFace Hub',
      'hf.search_label': 'Search HuggingFace models',
      'hf.filter_label': 'Filter category',
      'hf.filter_all': 'All',
      'hf.btn_search': 'Search',
      'hf.catalog_title': 'Curated Thai & International Models',
      'hf.catalog_badge': 'Typhoon · Qwen · Gemma · Llama · Whisper · BGE',
      'hf.catalog_loading': 'Connect live server to browse curated models.',
      'hf.cat_all': 'All',
      'hf.cat_thai': 'Thai Typhoon',
      'hf.cat_rtx': 'RTX AWQ/vLLM',
      'hf.cat_mlx': 'Apple MLX',
      'hf.cat_gguf': 'GGUF/Ollama',
      'hf.cat_multimodal': 'OCR & ASR',
      'hf.local_title': 'Local Models Inventory',
      'hf.btn_refresh_local': 'Refresh Local',
      'hf.local_col_model': 'Model',
      'hf.local_col_format': 'Format',
      'hf.local_col_size': 'Size',
      'hf.local_col_path': 'Local Path',
      'hf.local_col_actions': 'Actions',
      'hf.local_empty': 'No local models scanned yet.',
      'hf.btn_license_check': 'Check License',

      'pp.title': 'Pre-Processing Studio',
      'pp.lead': 'Clean, deduplicate, normalize Thai & Unicode text, scrub secrets/PII, filter quality, chunk long contexts, and create deterministic train/val/test splits.',
      'pp.config_title': 'Pipeline Configuration',
      'pp.presets_label': 'Quick Presets',
      'pp.preset_thai': 'Thai Strict',
      'pp.preset_balanced': 'Balanced',
      'pp.preset_fast': 'Fast Minimal',
      'pp.group_cleaning': 'Cleaning, Deduplication & Safety',
      'pp.dedup_exact': 'Exact Deduplication',
      'pp.dedup_near': 'Near Deduplication (SimHash/Jaccard)',
      'pp.normalize_unicode': 'Normalize Unicode (NFC)',
      'pp.normalize_thai': 'Normalize Thai (Sara Am / Tone Marks / Zero-Width)',
      'pp.strip_harness': 'Strip Agent Harness / System Wrappers',
      'pp.redact_secrets': 'Redact API Keys & Secrets',
      'pp.scrub_pii': 'Scrub PII (Emails / Phones / IDs)',
      'pp.drop_refusals': 'Drop Boilerplate Refusals',
      'pp.group_thresholds': 'Thresholds, Language & Chunking',
      'pp.near_threshold': 'Near-Dedup Threshold',
      'pp.min_chars': 'Min Characters',
      'pp.max_chars': 'Max Characters',
      'pp.min_quality': 'Min Quality Score',
      'pp.max_rep': 'Max Repetition Ratio',
      'pp.lang_filter': 'Language Filter',
      'pp.lang_all': 'All Languages',
      'pp.lang_th': 'Thai (th)',
      'pp.lang_en': 'English (en)',
      'pp.lang_mixed': 'Mixed Thai + English',
      'pp.lang_code': 'Code-Heavy',
      'pp.chunk_tokens': 'Chunk Max Tokens (0 = off)',
      'pp.group_splits': 'Train / Validation / Test Split',
      'pp.train_ratio': 'Train Ratio',
      'pp.val_ratio': 'Val Ratio',
      'pp.test_ratio': 'Test Ratio',
      'pp.seed': 'Random Seed',
      'pp.btn_run': 'Run Pre-Processing Pipeline',
      'pp.report_title': 'Pre-Processing Report',
      'pp.report_empty': 'Run pre-processing to see retention funnel, redactions, language breakdown, and split counts.',
      'pp.turn_kinds_title': 'Turn-Kind Distribution',
      'pp.btn_turn_kinds': 'Analyze Turn Kinds',

      'ft.title': 'Fine-Tuning Studio',
      'ft.lead': 'Export datasets, generate runnable configs, and launch local training across all 15 paradigms, 4 adaptation methods, and 9 training backends.',
      'ft.hw_detecting': 'Detecting local GPUs, Apple Silicon, and installed Python training environments…',
      'ft.paradigm_title': '1. Training Paradigm (15 Formats)',
      'ft.paradigm_select_label': 'Selected Paradigm',
      'ft.config_title': '2. Method, Backend, Base Model & Hyperparameters',
      'ft.method_label': 'Adaptation Method',
      'ft.backend_label': 'Training Backend',
      'ft.base_model_label': 'Base Model (HF Repo ID or Local Path)',
      'ft.btn_download_base': 'Download HF',
      'ft.epochs': 'Epochs',
      'ft.lr': 'Learning Rate',
      'ft.batch_size': 'Batch Size',
      'ft.grad_accum': 'Grad Accumulation',
      'ft.max_seq_len': 'Max Seq Length',
      'ft.lora_r': 'LoRA Rank (r)',
      'ft.lora_alpha': 'LoRA Alpha',
      'ft.lora_dropout': 'LoRA Dropout',
      'ft.num_gpus': 'GPUs',
      'ft.dry_run': 'Dry Run (generate & verify without training)',
      'ft.btn_export': 'Export Dataset + Config',
      'ft.btn_export_all': 'Export All 15 Formats',
      'ft.btn_launch': 'Launch Training Job',
      'ft.exports_title': 'Exported Datasets Summary',
      'ft.exports_empty': 'No exported datasets yet. Export a format above to inspect saved splits and configs.',
      'ft.jobs_title': 'Training Jobs & Live Logs',
      'ft.jobs_empty': 'No fine-tuning jobs launched yet.',
      'ft.logs_empty': 'Select a job to stream live training logs…',
      'ft.governance_title': 'Governance & License Readiness',
      'ft.btn_governance_refresh': 'Refresh Governance',

      'post.title': 'Post-Processing & Eval Lab',
      'post.lead': 'Validate and auto-repair exported JSONL datasets, preview chat templates, score base vs. fine-tuned outputs, and generate HuggingFace Model Cards.',
      'post.validator_title': 'Dataset Validator & Auto-Repair',
      'post.paradigm_label': 'Paradigm Schema',
      'post.template_label': 'Chat Template',
      'post.input_path_label': 'Input JSONL Path (leave blank for latest export)',
      'post.max_chars_label': 'Max Output Characters',
      'post.strip_artifacts': 'Strip Trailing Artifacts',
      'post.fix_fences': 'Fix Unclosed Code Fences',
      'post.dedup': 'Deduplicate Post-Export',
      'post.repair': 'Auto-Repair Invalid Rows',
      'post.balance': 'Balance Classes',
      'post.btn_run': 'Validate & Repair Dataset',
      'post.tpl_title': 'Chat Template Previewer',
      'post.tpl_select_label': 'Template Family',
      'post.tpl_user_label': 'User Turn',
      'post.tpl_assistant_label': 'Assistant Turn',
      'post.btn_preview_tpl': 'Preview Rendered Prompt',
      'post.eval_title': 'Base vs. Fine-Tuned Eval Scorer',
      'post.eval_input_label': 'Evaluation Samples (JSON Array)',
      'post.btn_run_eval': 'Run Base-vs-Tuned Eval',
      'post.mc_title': 'HuggingFace Model Card Generator',
      'post.mc_name': 'Model Name',
      'post.mc_base': 'Base Model',
      'post.mc_paradigm': 'Paradigm',
      'post.mc_method': 'Method',
      'post.btn_gen_mc': 'Generate README.md',
      'post.btn_copy_mc': 'Copy Markdown',
      'post.mc_output_label': 'Generated Model Card Markdown',

      'deploy.title': 'Multi-Platform Deploy & Serving Hub',
      'deploy.lead': 'Plan VRAM, quantize, generate Docker/compose/launch scripts, and serve OpenAI-compatible endpoints across RTX vLLM, SGLang, TensorRT-LLM, MLX, llama.cpp, Ollama, ExLlamaV2, ONNX, and OpenVINO.',
      'deploy.hw_detecting': 'Detecting local accelerators and recommended inference engines…',
      'deploy.engine_title': '1. Inference Engine',
      'deploy.engine_select_label': 'Selected Engine',
      'deploy.config_title': '2. Model, Hardware Profile & Runtime Flags',
      'deploy.model_path': 'Model Path or HF Repo ID',
      'deploy.adapter_path': 'LoRA Adapter Path (optional)',
      'deploy.served_name': 'Served Model Name',
      'deploy.gpu_profile': 'GPU / Hardware Profile',
      'deploy.quant': 'Quantization',
      'deploy.port': 'Port',
      'deploy.tp': 'Tensor Parallel (GPUs)',
      'deploy.max_len': 'Max Context Length',
      'deploy.gpu_mem': 'GPU Memory Utilization',
      'deploy.enable_lora': 'Enable LoRA Adapter Serving',
      'deploy.enable_prefix_cache': 'Enable Prefix Caching',
      'deploy.enable_tool_call': 'Enable Tool / Function Calling',
      'deploy.dry_run': 'Dry Run (plan only, do not spawn server)',
      'deploy.btn_plan': 'Generate Plan & Save Configs',
      'deploy.btn_serve': 'Start Local Server',
      'deploy.plan_title': 'Deployment Plan, Commands & Config Files',
      'deploy.plan_empty': 'Generate a deployment plan to inspect VRAM estimates, quantization commands, Docker commands, and ready-to-run config files.',
      'deploy.saved_title': 'Saved Deployments',
      'deploy.saved_empty': 'No saved deployment plans yet. Generate a plan above to save scripts and configs.',
      'deploy.serves_title': 'Active Serving Processes & Logs',
      'deploy.serves_empty': 'No active serving processes.',
      'deploy.logs_empty': 'Select an active server process to inspect live output…',

      'explore.title': 'Data Explorer & Ingest',
      'explore.lead': 'Full-text search across every collected conversation, and import ChatGPT/Claude/JSONL exports or OCR/ASR media folders.',
      'explore.search_title': 'Search Collected Conversations',
      'explore.search_label': 'Search query',
      'explore.source_filter_label': 'Filter by agent source',
      'explore.source_all': 'All Sources',
      'explore.btn_search': 'Search',
      'explore.search_empty': 'Enter keywords to search across your local PanyaForge archive.',
      'explore.ingest_title': 'Import Conversations & Multimodal Folders',
      'explore.import_label': 'Import Export File (ChatGPT / Claude / Grok / JSON / ZIP / JSONL)',
      'explore.btn_import': 'Import File',
      'explore.ocr_label': 'Index OCR Image+Text Folder (for Vision/OCR VLM Training)',
      'explore.btn_ocr': 'Index OCR Folder',
      'explore.asr_label': 'Index ASR Audio+Transcript Folder (for Whisper/Speech Training)',
      'explore.btn_asr': 'Index ASR Folder',
      'explore.attachments_title': 'Captured Media Attachments',
      'explore.attach_path_label': 'Local File Path to Capture',
      'explore.btn_attach_capture': 'Capture Attachment',

      'brain.title': 'PanyaForge Living Brain & GraphRAG',
      'brain.subtitle': 'Ask your past chats and notes, save rules once, and share one private memory across all your AI apps.',
      'brain.kpi_memories': 'Memories',
      'brain.kpi_docs': 'Documents',
      'brain.kpi_chunks': 'Chunks',
      'brain.kpi_entities': 'Entities',
      'brain.kpi_edges': 'Relations',
      'brain.kpi_communities': 'Communities',
      'brain.ingest_title': 'Ingest Files, Folders & Repositories',
      'brain.ingest_paths_label': 'Paths to ingest (one per line or comma-separated)',
      'brain.ingest_namespace_label': 'Namespace',
      'brain.btn_ingest': 'Ingest Paths',
      'brain.btn_sync_all': 'Sync All Sources',
      'brain.graph_title': 'Interactive Knowledge Graph & Path Finder',
      'brain.graph_type_label': 'Entity type',
      'brain.graph_filter_type_label': 'Entity type',
      'brain.graph_filter_type_all': 'All Types',
      'brain.graph_community_label': 'Community',
      'brain.graph_filter_community_label': 'Community',
      'brain.graph_filter_community_all': 'All Communities',
      'brain.graph_max_nodes_label': 'Max nodes',
      'brain.btn_graph_refresh': 'Refresh Graph',
      'brain.btn_export_mermaid': 'Export Mermaid',
      'brain.btn_export_graphml': 'Export GraphML',
      'brain.btn_zoom_in': 'Zoom in',
      'brain.btn_zoom_out': 'Zoom out',
      'brain.btn_zoom_reset': 'Reset view',
      'brain.path_from_label': 'From entity',
      'brain.path_to_label': 'To entity',
      'brain.btn_find_path': 'Find Path',
      'brain.communities_title': 'Detected Communities',
      'brain.inspector_empty': 'Click any node in the graph to inspect its properties, edges, and linked documents.',
      'brain.graph_inspector_empty': 'Click any node in the graph to inspect its properties, edges, and linked documents.',
      'brain.rag_title': 'Hybrid RAG & GraphRAG Playground',
      'brain.rag_query_label': 'Query',
      'brain.rag_mode_label': 'Retrieval mode',
      'brain.rag_namespace_label': 'Namespace',
      'brain.rag_topk_label': 'Top-K',
      'brain.rag_budget_label': 'Token budget',
      'brain.btn_rag_run': 'Run Retrieval',
      'brain.btn_copy_context': 'Copy Packed Context',
      'brain.packed_context_label': 'Packed Context (ready for prompt injection)',
      'brain.rag_empty': 'Enter a question to test BM25, Vector, Hybrid, or GraphRAG retrieval against your Second Brain.',
      'brain.memory_title': 'Long-Term Memory Manager',
      'brain.mem_title_label': 'Title',
      'brain.mem_content_label': 'Memory content',
      'brain.mem_kind_label': 'Memory kind',
      'brain.mem_namespace_label': 'Namespace',
      'brain.mem_tags_label': 'Tags (comma-separated)',
      'brain.mem_pinned_label': 'Pin memory (always prioritize in recall)',
      'brain.btn_remember': 'Remember',
      'brain.mem_search_label': 'Search memories',
      'brain.btn_recall': 'Recall',
      'brain.btn_conflicts': 'Check Conflicts',
      'brain.btn_export_md': 'Export Markdown',
      'brain.timeline_title': 'Memory Timeline',
      'brain.mem_empty': 'No memories stored yet. Add a note, decision, or preference above.',
      'brain.bridge_title': 'Knowledge-to-Model Distillation & RAG Evaluation',
      'brain.bridge_synth_legend': 'Distill Fine-Tuning Datasets from PanyaForge Brain',
      'brain.bridge_format_label': 'Dataset format',
      'brain.bridge_namespace_label': 'Namespace',
      'brain.bridge_max_label': 'Max samples',
      'brain.bridge_abstention_label': 'Include abstention / unanswerable examples',
      'brain.btn_bridge_export_mcp': 'Export MCP Tool-Calling SFT',
      'brain.bridge_eval_legend': 'RAGAS-Style Retrieval & Faithfulness Benchmark',
      'brain.btn_bridge_compare_modes': 'Compare All 6 Modes',
      'brain.btn_bridge_export': 'Export Dataset',
      'brain.btn_bridge_export_all': 'Export All Formats',
      'brain.bridge_eval_title': 'Retrieval Quality Benchmark',
      'brain.bridge_eval_mode_label': 'Eval mode',
      'brain.bridge_eval_topk_label': 'Top-K',
      'brain.btn_bridge_eval': 'Run RAG Eval',
      'brain.mcp_title': 'MCP Multi-Platform Serving Hub',
      'brain.mcp_subtitle': 'Connect Claude Desktop, Claude Code, Cursor, Windsurf, Cline, Continue, Codex, OpenCode, or HTTP/SSE clients to your local Second Brain.',
      'brain.mcp_port_label': 'MCP HTTP Port',
      'brain.btn_mcp_refresh': 'Refresh Snippets',
      'brain.btn_copy_snippet': 'Copy Config',
      'brain.mcp_http_label': 'MCP HTTP / SSE Endpoint',
      'brain.copied': 'Copied to clipboard!',
      'brain.btn_backup': 'Backup Brain',
      'brain.graph_search_label': 'Find entity',
      'brain.readiness_title': 'Second Brain Readiness',
      'brain.btn_edit_memory': 'Edit',
      'brain.btn_save_memory': 'Save',
      'brain.btn_cancel': 'Cancel',
      'brain.rag_suggest_label': 'Top corpus terms',
      'brain.btn_send_to_brain': 'Sync to Second Brain',
      'brain.proxy_title': 'OpenAI-Compatible Second Brain RAG/GraphRAG Proxy',

      // Phase 24: Governance & Corpus Catalog
      'gov.title': 'Brain Governance, Privacy & Access Control',
      'gov.subtitle': 'Preview session-start briefings, review auto-learned drafts, audit verbatim quotes, manage excluded folders, issue scoped guest tokens, and sync Markdown vaults.',
      'gov.start_legend': 'Session-Start Briefing (brain_start)',
      'gov.start_task_label': 'Current Task / Goal',
      'gov.start_scope_label': 'Namespace / Scope',
      'gov.btn_start_preview': 'Preview Briefing',
      'gov.btn_copy_system_prompt': 'Copy System Prompt',
      'gov.learn_legend': 'Auto-Learn & Pending Drafts',
      'gov.btn_learn_scan': 'Scan Sessions (Dry Run)',
      'gov.btn_learn_commit': 'Scan & Queue Drafts',
      'gov.btn_drafts_refresh': 'Refresh Drafts',
      'gov.quote_legend': 'Verbatim Quote Verification & Audit',
      'gov.btn_quote_audit': 'Run Quote Audit',
      'gov.exclude_legend': 'Excluded Local Folders (Privacy & Purge)',
      'gov.exclude_path_label': 'Local Folder Path to Exclude',
      'gov.btn_exclude_add': 'Add Exclusion',
      'gov.btn_exclude_purge': 'Exclude & Deep Purge',
      'gov.tokens_legend': 'Scoped Guest Bearer Tokens',
      'gov.token_label_lbl': 'Token Label',
      'gov.token_scopes_lbl': 'Allowed Scopes (comma-separated)',
      'gov.token_rw_lbl': 'Allow Write Access (Read/Write)',
      'gov.token_ttl_lbl': 'TTL (days, 0 = no expiry)',
      'gov.btn_token_create': 'Issue Guest Token',
      'gov.nk_legend': 'Markdown Vault Sync',
      'gov.nk_path_label': 'Markdown Vault Path (Obsidian / .md folder)',
      'gov.btn_nk_ingest': 'Ingest Markdown Vault',
      'gov.btn_nk_export': 'Export Markdown Vault',

      'corpus.title': 'Corpus Catalog & License Gate',
      'corpus.subtitle': 'Browse curated Thai and multilingual open datasets, filter by category or tier, and audit licenses before fine-tuning or RAG ingestion.',
      'corpus.query_label': 'Search Datasets',
      'corpus.category_label': 'Category',
      'corpus.tier_label': 'Quality Tier',
      'corpus.btn_search': 'Search Catalog',
      'corpus.lic_legend': 'Dataset License Gate Check',
      'corpus.lic_dataset_label': 'Dataset Name or Repo ID',
      'corpus.lic_license_label': 'License Identifier (SPDX / Name)',
      'corpus.lic_notes_label': 'License Notes / Terms (optional)',
      'corpus.lic_rag_only_label': 'RAG-Only Usage (do not train model weights)',
      'corpus.btn_lic_check': 'Check License',

      // Phase 31: Beyond-Paper Visual Workbench
      'bp.title': 'Beyond-Paper Visual Workbench',
      'bp.subtitle': 'Bi-Temporal Graph, Multi-Agent Blackboard, Sleep Consolidation, Agentic MaxSim+RAPTOR, Code Blast-Radius & Benchmark Arena — 8 architectures (vs HippoRAG v1/v2/v3)',
      'bp.refresh_all': 'Refresh Beyond-Paper',
      'bp.bitemporal_title': 'Bi-Temporal Time-Travel & Contradictions',
      'bp.as_of_label': 'As-Of Timestamp (RFC3339)',
      'bp.btn_time_travel': 'Query Time-Travel',
      'bp.btn_bitemporal_audit': 'Inspect Contradictions',
      'bp.btn_belief_diff': 'Diff Beliefs',
      'bp.blackboard_title': 'Multi-Agent Blackboard & Live Watcher',
      'bp.bb_topic_placeholder': 'Topic or task...',
      'bp.bb_body_placeholder': 'Finding, hypothesis, or handoff note...',
      'bp.btn_bb_post': 'Post Note',
      'bp.btn_watch_sync': 'Sync Watcher Now',
      'bp.consolidate_title': 'Sleep Consolidation & Procedural Skills',
      'bp.btn_consolidate_dry': 'Preview Consolidation',
      'bp.btn_consolidate_run': 'Run Consolidation',
      'bp.btn_load_skills': 'Load Mined Skills',
      'bp.btn_workflows': 'Mine Workflows',
      'bp.btn_gaps': 'Knowledge Gaps',
      'bp.agentic_title': 'Agentic Multi-Hop & RAPTOR Pyramid',
      'bp.agentic_query_placeholder': 'Ask a multi-hop or comparative question...',
      'bp.btn_agentic_run': 'Run Agentic + MaxSim',
      'bp.btn_raptor_build': 'Build RAPTOR Pyramid',
      'bp.btn_raptor_query': 'Query RAPTOR',
      'bp.btn_verify_answer': 'Verify Citations',
      'bp.code_impact_title': 'Code Blast-Radius & Causal \'Why?\' Engine',
      'bp.code_target_placeholder': 'Symbol or file (e.g. tokens.rs)...',
      'bp.btn_code_build': 'Index Code Graph',
      'bp.btn_code_blast': 'Compute Blast Radius',
      'bp.btn_code_hotspots': 'Hotspots & Cycles',
      'bp.btn_explain_why': 'Explain Why',
      'bp.btn_decisions': 'Decision Timeline',
      'bp.benchmark_title': 'Benchmark Arena — 8 architectures (vs HippoRAG v1/v2/v3) & Flywheel',
      'bp.btn_bench_run': 'Run Benchmark: 8 architectures (vs HippoRAG v1/v2/v3)',
      'bp.btn_bench_latest': 'Load Latest Benchmark',
      'bp.btn_flywheel_run': 'Run Flywheel Cycle',
      'bp.btn_flywheel_ledger': 'Inspect Ledger',
      'bp.status_ready': 'Ready',
      'bp.status_loading': 'Running...',
      'bp.empty_state': 'No results yet. Run an action above.',

      // Phase 48: Neuro-Hippocampal Wave-2, Conductance, CA3 Link Prediction, Plasticity & Prospective Memory
      bpHippoTitle: 'Neuro-Hippocampal Wave-2 & Plasticity Workbench',
      bpHippoDesc: 'Wave-2 Inhibitory Multi-Resolution PPR, Intent-Typed Conductance, CA3 Link Prediction, Hebbian Synaptic Plasticity & Prospective Memory',
      bpHippoQueryPh: 'Query or phrase for Wave-2 PPR, conductance, or link prediction...',
      bpHippoFilePh: 'Current file path (optional, for prospective memory)...',
      bpHippoAsofPh: 'As-Of timestamp RFC3339 (optional, e.g. 2026-12-01T00:00:00Z)',
      bpHippoWave2Btn: 'Run Wave-2 PPR',
      bpHippoConductanceBtn: 'Query Conductance',
      bpHippoPredictBtn: 'Predict CA3 Links',
      bpHippoPlasticityBtn: 'Inspect Plasticity',
      bpHippoProspectiveBtn: 'Prospective Recall',

      // Unified Living AI Brain & Foundry Hero
      'hero.badge_sub': 'Living AI Brain · Foundry',
      'hero.details_link': 'Training & capture details',
      'hero.open_brain': 'Open full brain',
      'hero.pick_note': 'Pick a node',
      'hero.spin_pause': 'Pause spin',
      'hero.spin_resume': 'Spin',
      'hero.brain_reset': 'Reset view',
      'hero.flow_keep': 'You or AI choose what to remember',
      'hero.flow_recall': 'AI recalls knowledge back into work',

      // Phase 58: UX Experience Levels, Quick-Start Flow & Guided Presets
      'ux.easy': 'Simple',
      'ux.guided': 'Guided',
      'ux.pro': 'Pro',
      'ux.unlock_pro': 'Open Pro Studio (Data Factory, GraphRAG, Fine-Tuning & Deploy)',
      'ux.pro_tools_btn': 'Pro Tools',
      'ux.more_tools_summary': 'More tools — Collect Chats, Video to Skill, Models, Fine-Tuning & Deploy',
      'ux.more_tools_hint': 'Switch to Pro mode to access Data Factory, HuggingFace Hub, Fine-Tuning, Deploy, GraphRAG, and HippoRAG v5 benchmarks.',
      'ux.open_pro_btn': 'Switch to Pro Mode',
      'update.btn_default': 'Update',
      'update.checking': 'Checking for updates...',
      'update.updating': 'Updating...',
      'update.restart_banner': 'Update installed — restart PanyaForge to use the new version.',
      'qs.connect_title': 'Connect AI (MCP)',
      'qs.connect_desc': 'Link Claude, Codex, Gemini CLI, or Cursor so every AI shares one memory.',
      'qs.connect_btn': 'Connect AI Now',
      'qs.auto_connect_btn': 'Connect AI (1 Click)',
      'qs.setup_mcp_api_btn': 'MCP & API Settings',
      'brain.mcp_install_all': 'Auto-Connect All Detected AI (1 Click)',
      'brain.mcp_test_btn': 'Test MCP Live',
      'brain.api_test_btn': 'Test API /v1 Live',
      'brain.mcp_cli_tip': 'Auto-connect Claude, Codex, Gemini CLI, Cursor, Windsurf, Antigravity & OpenCode in 1 click, or configure and test your OpenAI-compatible API right here — no manual JSON editing needed.',
      'brain.api_settings_title': 'Local API & Upstream LLM Settings',
      'brain.api_settings_lead': 'Use PanyaForge as an instant OpenAI-compatible endpoint (/v1/chat/completions, /v1/embeddings, /v1/models) backed by your Second Brain.',
      'brain.api_upstream_url_lbl': 'Upstream LLM Base URL (blank = Context-Only, or "auto" / Ollama / LM Studio / OpenAI)',
      'brain.api_upstream_model_lbl': 'Upstream Model Name (optional)',
      'brain.api_default_model_lbl': 'Default Brain Mode',
      'brain.api_key_lbl': 'Upstream API Key (optional, stored 0600 locally)',
      'brain.api_allow_remote_lbl': 'Allow Remote Upstream HTTPS (OpenAI / OpenRouter)',
      'brain.api_save_btn': 'Save API Settings',
      'brain.api_clear_key_btn': 'Clear Saved Key',
      'brain.api_quick_token_btn': 'Create API Key (1 Click)',
      'brain.api_snippets_summary': 'Quick API & CLI Usage Snippets (curl / Python / npx)',
      'qs.ask_title': 'Ask Your Brain',
      'qs.ask_desc': 'Search past chats, notes, and rules in plain Thai or English.',
      'qs.ask_ph': 'Ask anything you told any AI...',
      'qs.ask_btn': 'Ask',
      'qs.remember_title': 'Remember a Rule',
      'qs.remember_desc': 'Tell it once — Claude, Codex, and Gemini all remember automatically.',
      'qs.remember_ph': 'e.g. Always reply in Thai and use pnpm...',
      'qs.remember_btn': 'Save',
      'qs.sync_title': '4. Collect Chats & Local AI Models',
      'qs.sync_desc': 'Pull your existing AI chat history into your local brain or download local models.',
      'qs.collect_btn': 'Collect Chats',
      'qs.models_btn': 'Browse AI Models',
      'qs.video_title': '🎥 5. Video / Transcript → Evolving Skill',
      'qs.video_desc': 'Turn a local video, YouTube URL, or SRT/transcript into a safe, reviewable AI Skill (keyframes stay in memory only).',
      'skill.route_default': 'AI Route: Connected MCP / Local AI · Paxa (paxalabs/paxa-poopeyasr-50m + wayu-ai/wayu-paxa-ocr-zero)',
      'skill.url_lbl': 'Video URL or Path',
      'skill.url_ph': 'Video URL (YouTube/Loom) or local path...',
      'skill.title_lbl': 'Skill Title Hint (optional)',
      'skill.title_ph': 'Optional skill title...',
      'skill.provenance_lbl': 'Provenance',
      'skill.prov_external': 'External Video (Lv.1 [unverified])',
      'skill.prov_sop': 'My SOP (First-Party Lv.2)',
      'skill.file_lbl': 'Local Video (optional, sampled in-browser)',
      'skill.transcript_lbl': 'Transcript / SRT / WebVTT / Notes',
      'skill.transcript_ph': 'Paste transcript, SRT, WebVTT, or workflow notes...',
      'skill.allow_network_lbl': 'Allow network fetch (YouTube captions / remote LLM)',
      'skill.extract_btn': 'Extract Skill Draft',
      'brain.skills_title': 'Evolving Skills & Video-to-Skill Studio',
      'brain.skills_subtitle': 'Convert videos or transcripts into quarantined Lv.0 drafts, review safety flags before promotion, track real execution outcomes, and export SKILL.md without touching disk outside your store.',
      'brain.skills_refresh_drafts': 'Refresh Drafts',
      'brain.skills_refresh_active': 'Refresh Skills',
      'brain.skills_drafts_head': 'Pending Lv.0 Drafts (Quarantined)',
      'brain.skills_active_head': 'Active Evolving Skills',
      'hf.preset_thai': 'Thai Recommended',
      'hf.preset_mac16': 'Mac 16GB Smooth',
      'hf.preset_rtx': 'NVIDIA RTX GPU',
      'hf.preset_ocr': 'OCR & Speech',
      'ft.recipe_thai': 'Recipe: Personal Thai Assistant',
      'ft.recipe_report': 'Recipe: Write Reports in My Style',
      'ft.recipe_rules': 'Recipe: Train on Company Rules & Docs',
      'deploy.auto_desc': 'Not sure which engine fits your Mac or GPU?',
      'deploy.auto_btn': 'Auto-Pick Best Engine',

      // v0.6 Live Telemetry & Self-Heal Panel
      telemetry_title: 'Live Brain Telemetry & Self-Heal',
      telemetry_subtitle: 'Real-time health grade, KV-cache prefix hit rate, MemShift stale repair queue, and falsified dead-end ledger.',
      telemetry_btn_refresh: 'Refresh',
      telemetry_btn_audit: 'Dry-Run Audit',
      telemetry_btn_heal: 'Run Self-Heal',
      telemetry_btn_repair: 'Repair',
      telemetry_btn_repairing: 'Repairing…',
      telemetry_btn_working: 'Working…',
      telemetry_metric_health: 'Health Score',
      telemetry_metric_kv: 'KV-Cache Hit Rate',
      telemetry_metric_stale: 'Stale Memories',
      telemetry_metric_falsified: 'Falsified Dead-Ends',
      telemetry_stale_title: 'MemShift Stale Repair Queue',
      telemetry_falsified_title: 'Falsified Dead-End Ledger',
      telemetry_memories_meta: '{active} / {total} active memories',
      telemetry_kv_meta: '{sessions} active sessions · {tokens} prefix tokens',
      telemetry_issues_meta: '{contradictions} conflicts · {duplicates} dupes · {expired} expired',
      telemetry_providers_online: 'Local embedders: {names}',
      telemetry_providers_none: 'Local embedders: offline',
      telemetry_stale_empty: 'All derived memories are fresh and synchronized.',
      telemetry_falsified_empty: 'No falsified dead-ends recorded.',
      telemetry_upstream_label: 'Upstream context',
      telemetry_dependency_label: 'Dependency',
      telemetry_reason_label: 'Reason',
      telemetry_scope_label: 'Scope',
      telemetry_heal_confirm: 'Run Brain Self-Heal now? This compacts duplicates, prunes expired entries, and compiles skills.',
      telemetry_audit_done: 'Dry-Run Audit · Grade {grade} ({score}/100) · {dupes} duplicates · {expired} expired · {skills} skills',
      telemetry_heal_done: 'Self-Heal Complete · Grade {grade} ({score}/100) · {dupes} duplicates compacted · {expired} expired pruned · {skills} skills compiled',
      telemetry_heal_recommendations: 'Recommendations',
      telemetry_repair_ok: 'Repaired stale memory: {title}',
      telemetry_repair_err: 'Failed to repair memory: {error}',
      telemetry_status_static: 'Static snapshot mode — start local server (`panyaforge`) for live telemetry.',
      telemetry_status_auth: 'Read-only or guest session (HTTP {status}) — telemetry requires authorized access.',
      telemetry_status_offline: 'Telemetry unavailable — local server unreachable or endpoint offline.',
      telemetry_status_error: 'Telemetry request failed: {error}',
      telemetry_untitled: '(Untitled memory)',

      'footer.stored_in': 'Stored in',
    },

    th: {
      // แบรนด์ ส่วนหัว และ UI หลัก
      app_name: 'ปัญญาฟอร์จ · PanyaForge',
      app_tagline: 'สมองที่สอง AI มีชีวิตและโรงงานปั้นโมเดลในเครื่อง — รวมความรู้ สั่งสอนผ่าน GraphRAG & MCP สู่ไฟน์จูนและเสิร์ฟครบวงจร',
      lang_label: 'ภาษา',
      lang_en: 'EN',
      lang_th: 'ไทย',
      hw_detecting: 'กำลังตรวจสอบฮาร์ดแวร์ในเครื่อง...',
      hw_summary: 'โปรไฟล์ฮาร์ดแวร์',
      hw_gpu: 'GPU',
      hw_vram: 'VRAM',
      hw_ram: 'RAM ระบบ',
      hw_cpu: 'CPU',
      hw_arch: 'สถาปัตยกรรม',
      hw_disk_free: 'พื้นที่ดิสก์ว่าง',
      server_online: 'เชื่อมต่อ API แล้ว',
      server_offline: 'ออฟไลน์ / โหมดรายงานคงที่',
      loading: 'กำลังโหลด...',
      none: 'ไม่มี',
      yes: 'ใช่',
      no: 'ไม่',
      optional: 'ไม่บังคับ',
      required: 'จำเป็น',

      // แบนเนอร์โหมดรายงานคงที่
      static_mode_title: 'โหมดรายงานคงที่ (Static Mode)',
      static_mode_banner: 'กำลังดู PanyaForge ในโหมดรายงานคงที่ รันคำสั่ง `panyaforge serve` เพื่อเปิดใช้งานการเก็บข้อมูล ดาวน์โหลดจาก HuggingFace เทรนโมเดล และรันเซิร์ฟเวอร์ AI จริง',
      static_mode_hint: 'โหมดอ่านอย่างเดียว — เปิดเซิร์ฟเวอร์ Rust บนเครื่องเพื่อใช้งานเต็มรูปแบบ',
      static_mode_badge: 'โหมดคงที่',

      // แท็บหลัก
      tab_factory: 'สตูดิโอ PanyaForge',
      tab_hf: 'HuggingFace Hub',
      tab_preprocess: 'เตรียมข้อมูล',
      tab_finetune: 'ไฟน์จูนโมเดล',
      tab_postprocess: 'ตรวจซ่อมและประเมินผล',
      tab_deploy: 'ดีพลอยและรันโมเดล',
      tab_explore: 'สำรวจและนำเข้า',

      // ปุ่มคำสั่ง
      btn_collect: 'เก็บข้อมูล',
      btn_download_hf: 'ดาวน์โหลดจาก HuggingFace',
      btn_inspect_files: 'ตรวจดูไฟล์ในรีโป',
      btn_search: 'ค้นหา',
      btn_cancel: 'ยกเลิก',
      btn_delete: 'ลบ',
      btn_finetune: 'ไฟน์จูนโมเดล',
      btn_use_finetune: 'นำไปไฟน์จูน',
      btn_use_deploy: 'นำไปดีพลอย',
      btn_run_preprocess: 'รันเตรียมข้อมูล',
      btn_export: 'ส่งออกข้อมูล',
      btn_export_all: 'ส่งออกทั้งหมด',
      btn_launch_train: 'เริ่มเทรนโมเดล',
      btn_run_postprocess: 'ตรวจสอบและซ่อมข้อมูล',
      btn_preview_tpl: 'พรีวิว Chat Template',
      btn_run_eval: 'รันการประเมินผล',
      btn_gen_mc: 'สร้าง Model Card',
      btn_copy: 'คัดลอก',
      btn_deploy_plan: 'สร้างแผนดีพลอย',
      btn_deploy_serve: 'เปิดเซิร์ฟเวอร์โมเดล',
      btn_stop: 'หยุดทำงาน',
      btn_import: 'นำเข้าไฟล์',
      btn_ocr: 'ทำดัชนี OCR',
      btn_asr: 'ถอดเสียง ASR',
      btn_refresh: 'รีเฟรช',
      btn_save: 'บันทึก',
      btn_reset: 'รีเซ็ต',
      btn_close: 'ปิด',
      btn_clear: 'ล้างค่า',
      btn_apply: 'นำไปใช้',
      btn_install: 'ติดตั้งรันไทม์',
      btn_verify: 'ตรวจสอบ',
      btn_resume: 'ทำต่อ',
      btn_view_logs: 'ดูล็อก',
      btn_test_endpoint: 'ทดสอบ Endpoint',
      btn_send_prompt: 'ส่งพรอมต์',

      // ชิปสถานะ
      status_idle: 'พร้อมใช้งาน',
      status_queued: 'รอคิว',
      status_running: 'กำลังทำงาน',
      status_downloading: 'กำลังดาวน์โหลด...',
      status_completed: 'เสร็จสมบูรณ์',
      status_done: 'เสร็จแล้ว',
      status_failed: 'ล้มเหลว',
      status_error: 'เกิดข้อผิดพลาด',
      status_cancelled: 'ยกเลิกแล้ว',
      status_paused: 'หยุดชั่วคราว',
      status_ready: 'พร้อมใช้',
      status_serving: 'กำลังให้บริการ',
      status_stopped: 'หยุดแล้ว',
      status_installed: 'ติดตั้งแล้ว',
      status_missing: 'ยังไม่ติดตั้ง',
      status_checking: 'กำลังตรวจสอบ...',
      status_gated: 'โมเดลต้องขอสิทธิ์',
      status_cached: 'อยู่ในเครื่องแล้ว',
      status_local: 'ในเครื่อง',
      status_online: 'ออนไลน์',
      status_offline: 'ออฟไลน์',

      // แท็บ 1: สตูดิโอ PanyaForge
      factory_title: 'PanyaForge การรวบรวมและนำเข้าข้อมูลมัลติโมดอล',
      factory_subtitle: 'รวบรวมบทสนทนาจากเอเจนต์ นำเข้าเอกสารในเครื่อง แปลงภาพ/PDF ด้วย OCR และถอดเสียงด้วย ASR',
      factory_sources_title: 'แหล่งข้อมูลจากเอเจนต์และโปรเจกต์',
      factory_import_title: 'นำเข้าเอกสารและชุดข้อมูล',
      factory_media_title: 'สกัดข้อมูลมัลติโมดอล (OCR และ ASR)',
      factory_stats_records: 'จำนวนเรกคอร์ด',
      factory_stats_conversations: 'บทสนทนา',
      factory_stats_tokens: 'โทเคนโดยประมาณ',
      factory_stats_sources: 'แหล่งข้อมูลที่เปิดใช้',
      factory_stats_size: 'ขนาดชุดข้อมูล',
      factory_redact_pii: 'ปิดบังข้อมูลลับและ PII อัตโนมัติ',
      factory_output_dir: 'โฟลเดอร์ปลายทาง',
      factory_source_path: 'พาธไฟล์หรือโฟลเดอร์ต้นทาง',
      factory_source_path_ph: '/path/to/docs, JSONL, PDF, CSV หรือไฟล์เสียง',
      factory_ocr_lang: 'ภาษาสำหรับ OCR',
      factory_ocr_lang_ph: 'tha+eng',
      factory_asr_model: 'โมเดล Whisper / ASR',
      factory_asr_lang: 'ภาษาของไฟล์เสียง',
      factory_recent_runs: 'ประวัติการเก็บและนำเข้าข้อมูลล่าสุด',

      // แท็บ 2: HuggingFace Hub
      hf_title: 'ดาวน์โหลดโมเดลจาก HuggingFace',
      hf_subtitle: 'ค้นหาโมเดลบน HuggingFace Hub ตรวจดูไฟล์ safetensors/GGUF/MLX และดาวน์โหลดลงเครื่องพร้อมรองรับการโหลดต่อเมื่อสะดุด',
      hf_search_title: 'ค้นหาโมเดลบน HuggingFace Hub',
      hf_search_ph: 'ค้นหาชื่อรีโปหรือคำค้น (เช่น Qwen/Qwen2.5-7B-Instruct, Typhoon, Llama-3.2)...',
      hf_repo_label: 'รหัสรีโป (Repository ID)',
      hf_repo_ph: 'org/model-name (เช่น Qwen/Qwen2.5-7B-Instruct)',
      hf_revision_label: 'แบรนช์ / เวอร์ชัน',
      hf_revision_ph: 'main',
      hf_token_label: 'HF Access Token (สำหรับโมเดลจำกัดสิทธิ์หรือส่วนตัว)',
      hf_token_ph: 'hf_xxxxxxxxxxxxxxxxxxxx (ส่งผ่านเฮดเดอร์ X-HF-Token เท่านั้น)',
      hf_token_hint: 'ไม่บันทึกลงดิสก์โดยค่าเริ่มต้น ส่งไปเฉพาะในเฮดเดอร์คำขอ',
      hf_filter_format: 'กรองตามฟอร์แมต',
      hf_filter_all: 'ทุกฟอร์แมต',
      hf_filter_gguf: 'GGUF (llama.cpp / Ollama)',
      hf_filter_mlx: 'MLX (Apple Silicon)',
      hf_filter_safetensors: 'Safetensors (vLLM / เทรนโมเดล)',
      hf_curated_title: 'โมเดลแนะนำสำหรับสเปกเครื่องของคุณ',
      hf_files_title: 'รายการไฟล์ในรีโป',
      hf_files_empty: 'ระบุรหัสรีโปแล้วกด "ตรวจสอบไฟล์ในรีโป" เพื่อเลือกไฟล์ที่ต้องการดาวน์โหลด',
      hf_file_select_all: 'เลือกทั้งหมด',
      hf_file_selected: 'เลือกแล้ว',
      hf_downloads_title: 'คิวดาวน์โหลดที่กำลังทำงาน',
      hf_downloading: 'กำลังดาวน์โหลด...',
      hf_downloaded: 'ดาวน์โหลดเสร็จแล้ว',
      hf_local_models: 'โมเดลในเครื่อง',
      hf_local_empty: 'ยังไม่มีโมเดลในเครื่อง',
      hf_speed: 'ความเร็ว',
      hf_eta: 'เวลาที่เหลือ',
      hf_progress: 'ความคืบหน้า',
      hf_size: 'ขนาดไฟล์',
      hf_likes: 'ถูกใจ',
      hf_downloads_count: 'ยอดดาวน์โหลด',
      hf_gated_notice: 'โมเดลนี้ต้องขออนุญาตเข้าถึง — กรุณาใส่ HuggingFace Token ที่ได้รับสิทธิ์แล้ว',
      hf_quant_pick: 'เลือกไฟล์ / ระดับ Quantization',

      // แท็บ 3: เตรียมข้อมูล (Pre-Processing)
      pre_title: 'ไปป์ไลน์เตรียมและคัดกรองชุดข้อมูล',
      pre_subtitle: 'ทำความสะอาดข้อความ ลบข้อมูลซ้ำ ปิดบังข้อมูลส่วนบุคคล คัดคุณภาพ จัดฟอร์แมตแชต และแบ่งชุดข้อมูลพร้อมเทรน',
      pre_input_label: 'ชุดข้อมูลต้นทาง',
      pre_input_ph: 'เลือกชุดข้อมูลที่เก็บไว้หรือระบุพาธ...',
      pre_stages_title: 'ขั้นตอนในไปป์ไลน์',
      pre_stage_normalize: 'จัดระเบียบ Unicode และช่องว่าง',
      pre_stage_redact: 'ปิดบังข้อมูลส่วนบุคคล (PII) และคีย์ลับ',
      pre_stage_dedup_exact: 'ลบข้อมูลซ้ำแบบตรงตัว (SHA-256)',
      pre_stage_dedup_fuzzy: 'ลบข้อมูลคล้ายกัน (Fuzzy MinHash)',
      pre_stage_quality: 'กรองคุณภาพและความยาวข้อความ',
      pre_stage_lang: 'กรองตามภาษาที่ตรวจพบ',
      pre_stage_template: 'จัดโครงสร้าง Chat Template',
      pre_min_chars: 'ความยาวขั้นต่ำ (ตัวอักษร)',
      pre_max_chars: 'ความยาวสูงสุด (ตัวอักษร)',
      pre_dedup_threshold: 'ค่าความคล้าย Fuzzy Jaccard',
      pre_lang_filter: 'ภาษาที่เก็บไว้',
      pre_lang_filter_ph: 'th, en',
      pre_split_train: 'สัดส่วนชุดเทรน (%)',
      pre_split_val: 'สัดส่วนชุดตรวจสอบ (%)',
      pre_split_test: 'สัดส่วนชุดทดสอบ (%)',
      pre_export_format: 'รูปแบบไฟล์ส่งออก',
      pre_fmt_chatml: 'ChatML JSONL',
      pre_fmt_sharegpt: 'ShareGPT JSONL',
      pre_fmt_alpaca: 'Alpaca JSONL',
      pre_fmt_dpo: 'คู่เปรียบเทียบ DPO',
      pre_fmt_raw: 'ข้อความดิบ / CPT JSONL',
      pre_fmt_parquet: 'Apache Parquet',
      pre_metrics_before: 'ก่อนประมวลผล',
      pre_metrics_after: 'หลังประมวลผล',
      pre_metrics_removed: 'ตัดออกแล้ว',
      pre_metrics_redactions: 'จุดที่ปิดบัง',
      pre_report_title: 'สรุปผลการเตรียมข้อมูล',

      // แท็บ 4: ไฟน์จูนโมเดล (Fine-Tuning)
      ft_title: 'สตูดิโอไฟน์จูนโมเดลบนเครื่อง',
      ft_subtitle: 'ตั้งค่าและเริ่มการเทรนแบบมีผู้สอน ปรับตามความชอบ เสริมแรง หรือเทรนต่อเนื่องให้เหมาะกับการ์ดจอหรือ Apple Silicon ของคุณ',
      ft_paradigm_label: 'รูปแบบการเทรน (Paradigm)',
      ft_paradigm_sft: 'SFT (Supervised Fine-Tuning)',
      ft_paradigm_lora: 'LoRA (ปรับจูนเมทริกซ์แรงก์ต่ำ)',
      ft_paradigm_qlora: 'QLoRA (LoRA แบบควอนไทซ์ 4-bit)',
      ft_paradigm_full: 'Full Fine-Tuning (เทรนทุกพารามิเตอร์)',
      ft_paradigm_dpo: 'DPO (Direct Preference Optimization)',
      ft_paradigm_orpo: 'ORPO (Odds Ratio Preference Optimization)',
      ft_paradigm_grpo: 'GRPO (Group Relative Policy Optimization)',
      ft_paradigm_kto: 'KTO (Kahneman-Tversky Optimization)',
      ft_paradigm_cpt: 'CPT (Continued Pre-Training)',
      ft_paradigm_distill: 'Knowledge Distillation (กลั่นความรู้โมเดล)',
      ft_paradigm_embed: 'Embedding / Reranker Fine-Tuning',
      ft_paradigm_vlm: 'Multimodal / VLM Fine-Tuning',
      ft_backend_label: 'เอนจินสำหรับเทรน',
      ft_backend_auto: 'เลือกอัตโนมัติตามฮาร์ดแวร์',
      ft_model_label: 'โมเดลตั้งต้น (Base Model)',
      ft_model_ph: 'พาธโมเดลในเครื่อง หรือรหัสรีโป HuggingFace',
      ft_dataset_label: 'ชุดข้อมูลสำหรับเทรน',
      ft_dataset_ph: 'พาธไฟล์ JSONL / Parquet ที่เตรียมไว้แล้ว',
      ft_output_label: 'ชื่ออะแดปเตอร์ / โมเดลปลายทาง',
      ft_output_ph: 'panya-qwen25-7b-th-lora',
      ft_epochs: 'จำนวนรอบ (Epochs)',
      ft_batch_size: 'ขนาดแบตช์ (Batch Size)',
      ft_grad_accum: 'สะสมเกรเดียนต์ (Grad Accum)',
      ft_lr: 'อัตราการเรียนรู้ (Learning Rate)',
      ft_max_seq: 'ความยาวคอนเท็กซ์สูงสุด',
      ft_lora_r: 'LoRA Rank (r)',
      ft_lora_alpha: 'LoRA Alpha',
      ft_lora_dropout: 'LoRA Dropout',
      ft_precision: 'ความละเอียดตัวเลข / Quantization',
      ft_vram_estimate: 'ประเมินการใช้ VRAM / หน่วยความจำ',
      ft_jobs_title: 'งานเทรนและข้อมูลเรียลไทม์',
      ft_loss_label: 'ค่า Loss',
      ft_step_label: 'สเต็ป',
      ft_tokens_sec: 'โทเคน/วินาที',
      ft_logs_title: 'ล็อกการเทรน',

      // แท็บ 5: ปรับแต่งหลังเทรนและประเมินผล
      post_title: 'ปรับแต่งหลังเทรน ควอนไทซ์ และประเมินผลโมเดล',
      post_subtitle: 'รวมอะแดปเตอร์ LoRA บีบอัดน้ำหนักโมเดลให้เหมาะกับรันไทม์ ตรวจ Chat Template รันเบนช์มาร์ก และสร้าง Model Card',
      post_merge_title: 'รวมอะแดปเตอร์และควอนไทซ์โมเดล',
      post_adapter_label: 'พาธอะแดปเตอร์ LoRA',
      post_adapter_ph: 'พาธโฟลเดอร์อะแดปเตอร์ที่เทรนเสร็จแล้ว',
      post_base_label: 'พาธโมเดลตั้งต้น',
      post_quant_label: 'รูปแบบ Quantization เป้าหมาย',
      post_quant_gguf_q4: 'GGUF Q4_K_M (สมดุลขนาดและคุณภาพ)',
      post_quant_gguf_q5: 'GGUF Q5_K_M (คุณภาพสูงขึ้น)',
      post_quant_gguf_q8: 'GGUF Q8_0 (ใกล้เคียงต้นฉบับ)',
      post_quant_mlx_4bit: 'MLX 4-bit (สำหรับ Apple Silicon)',
      post_quant_awq: 'AWQ 4-bit (สำหรับ vLLM / SGLang)',
      post_quant_gptq: 'GPTQ 4-bit',
      post_quant_fp8: 'FP8 (การ์ดจอ RTX 40/50 / Hopper)',
      post_quant_exl2: 'EXL2 (สำหรับ ExLlamaV2)',
      post_tpl_title: 'พรีวิวและตรวจสอบ Chat Template',
      post_tpl_system: 'System Prompt',
      post_tpl_user: 'ข้อความตัวอย่างจากผู้ใช้',
      post_tpl_user_ph: 'อธิบายหลักการทำงานของ LoRA เป็นภาษาไทยและอังกฤษ',
      post_tpl_rendered: 'ผลลัพธ์พรอมต์หลังแปลงเทมเพลต',
      post_eval_title: 'การประเมินผลและเบนช์มาร์ก',
      post_eval_suite: 'ชุดทดสอบประเมินผล',
      post_eval_suite_th: 'ถาม-ตอบภาษาไทยและสองภาษา',
      post_eval_suite_code: 'เขียนโค้ดและการให้เหตุผล',
      post_eval_suite_ppl: 'ค่า Perplexity (ชุดตรวจสอบ)',
      post_eval_suite_judge: 'เกณฑ์ประเมินด้วย LLM-as-a-Judge',
      post_eval_results: 'คะแนนการประเมินผล',
      post_mc_title: 'ตัวช่วยสร้าง Model Card',
      post_mc_preview: 'ตัวอย่างไฟล์ README.md / Model Card',

      // แท็บ 6: ดีพลอยและรันโมเดลหลายแพลตฟอร์ม
      deploy_title: 'ดีพลอยหลายแพลตฟอร์มและรันโมเดลในเครื่อง',
      deploy_subtitle: 'สร้างแผนรันที่เหมาะกับเครื่องและเปิด OpenAI-compatible API ได้ทันทีทั้งบน NVIDIA RTX, Apple Silicon, CPU และ Edge',
      deploy_runtime_label: 'รันไทม์สำหรับรันโมเดล',
      deploy_runtime_vllm: 'vLLM (การ์ดจอ NVIDIA RTX / CUDA)',
      deploy_runtime_sglang: 'SGLang (CUDA ประสิทธิภาพสูง)',
      deploy_runtime_trtllm: 'TensorRT-LLM (NVIDIA FP8/FP4)',
      deploy_runtime_mlx: 'MLX (Apple Silicon Unified Memory)',
      deploy_runtime_llamacpp: 'llama.cpp (GGUF ใช้ได้ทุกแพลตฟอร์ม)',
      deploy_runtime_ollama: 'Ollama (เซิร์ฟเวอร์ในเครื่องพร้อม Modelfile)',
      deploy_runtime_exllamav2: 'ExLlamaV2 (GPU 4-bit EXL2 ความเร็วสูง)',
      deploy_runtime_onnx: 'ONNX Runtime GenAI (DirectML / CPU)',
      deploy_runtime_openvino: 'OpenVINO (Intel CPU / Arc / NPU)',
      deploy_model_label: 'โมเดลที่ต้องการรัน',
      deploy_model_ph: 'เลือกโมเดลในเครื่องหรือระบุพาธ GGUF/MLX',
      deploy_host_label: 'โฮสต์ที่ผูก (Host)',
      deploy_port_label: 'พอร์ต (Port)',
      deploy_ctx_label: 'ความยาวคอนเท็กซ์',
      deploy_tp_label: 'Tensor Parallel',
      deploy_gpu_util_label: 'สัดส่วนการใช้ VRAM',
      deploy_plan_title: 'แผนดีพลอยและไฟล์ตั้งค่า',
      deploy_cmd_label: 'คำสั่งเปิดเซิร์ฟเวอร์',
      deploy_docker_label: 'Docker Compose / Modelfile',
      deploy_endpoint_label: 'ลิงก์ OpenAI-Compatible Endpoint',
      deploy_active_title: 'เซิร์ฟเวอร์โมเดลที่กำลังทำงาน',
      deploy_active_empty: 'ยังไม่มีเซิร์ฟเวอร์รันโมเดลที่เปิดทำงานอยู่ในขณะนี้',
      deploy_playground_title: 'ทดลองส่งพรอมต์ไปยังเซิร์ฟเวอร์',
      deploy_playground_ph: 'พิมพ์ข้อความทดสอบเพื่อส่งไปยังเซิร์ฟเวอร์ OpenAI-compatible...',
      deploy_recommended: 'แนะนำสำหรับฮาร์ดแวร์เครื่องนี้',

      // แท็บ 7: สำรวจและค้นหา
      explore_title: 'สำรวจชุดข้อมูลและค้นหาข้อความเต็ม',
      explore_subtitle: 'ตรวจดูเรกคอร์ดที่เก็บไว้ ค้นหาบทสนทนา ตรวจความถูกต้องของการปิดบัง PII และคัดกรองตัวอย่างก่อนเทรน',
      explore_search_ph: 'ค้นหาพรอมต์ คำตอบ การเรียกเครื่องมือ หรือแท็กแหล่งข้อมูล...',
      explore_filter_source: 'แหล่งข้อมูล',
      explore_filter_all: 'ทุกแหล่งข้อมูล',
      explore_filter_lang: 'ภาษา',
      explore_results_count: 'พบ {count} รายการ',
      explore_record_detail: 'รายละเอียดเรกคอร์ด',
      explore_raw_json: 'ข้อมูล JSON ดิบ',
      explore_prev: 'ก่อนหน้า',
      explore_next: 'ถัดไป',

      // สถานะว่าง ยืนยัน และแจ้งเตือน (Toast)
      empty_no_data: 'ยังไม่มีข้อมูล',
      empty_no_models: 'ไม่พบโมเดล',
      empty_no_results: 'ไม่พบผลลัพธ์ที่ตรงกับเงื่อนไข',
      empty_no_jobs: 'ยังไม่มีงานที่กำลังทำหรือประวัติงาน',
      confirm_delete: 'ยืนยันการลบรายการนี้หรือไม่? การกระทำนี้ไม่สามารถย้อนกลับได้',
      confirm_cancel: 'ต้องการยกเลิกงานที่กำลังทำงานอยู่หรือไม่?',
      confirm_stop_server: 'ต้องการหยุดเซิร์ฟเวอร์รันโมเดลนี้หรือไม่?',
      toast_copied: 'คัดลอกไปยังคลิปบอร์ดแล้ว',
      toast_copy_failed: 'ไม่สามารถคัดลอกไปยังคลิปบอร์ดได้',
      toast_saved: 'บันทึกเรียบร้อยแล้ว',
      toast_deleted: 'ลบรายการเรียบร้อยแล้ว',
      toast_cancelled: 'ยกเลิกงานแล้ว',
      toast_started: 'เริ่มทำงานแล้ว',
      toast_completed: 'ดำเนินการเสร็จสมบูรณ์',
      toast_failed: 'ดำเนินการไม่สำเร็จ',
      toast_hf_download_started: 'เริ่มดาวน์โหลดโมเดลจาก HuggingFace แล้ว',
      toast_hf_download_done: 'ดาวน์โหลดโมเดลจาก HuggingFace เสร็จแล้ว',
      toast_hf_token_missing: 'โมเดลนี้ต้องขอสิทธิ์เข้าถึง กรุณากรอก HF Token ก่อน',
      toast_static_readonly: 'ไม่สามารถสั่งทำงานในโหมดรายงานคงที่ได้ กรุณารัน `panyaforge serve` บนเครื่องก่อน',
      toast_network_error: 'เชื่อมต่อเซิร์ฟเวอร์ PanyaForge API บนเครื่องไม่สำเร็จ',

      // ปุ่มควบคุม Phase 8: ฟิลเตอร์ด่วน HF, พรีเซ็ตเตรียมข้อมูล, ชุดข้อมูลที่ส่งออก และแผนดีพลอยที่บันทึกไว้
      hf_cat_all: 'ทั้งหมด',
      hf_cat_thai: 'ไทย / Typhoon',
      hf_cat_rtx: 'RTX AWQ/vLLM',
      hf_cat_mlx: 'Apple MLX',
      hf_cat_gguf: 'GGUF/Ollama',
      hf_cat_multimodal: 'OCR และ ASR',
      pp_presets_label: 'พรีเซ็ตตั้งค่าด่วน',
      pp_preset_thai: 'ไทยเข้มงวด',
      pp_preset_balanced: 'สมดุล',
      pp_preset_fast: 'คลีนเร็วขั้นต่ำ',
      ft_exports_title: 'สรุปชุดข้อมูลที่ส่งออกแล้ว',
      ft_exports_empty: 'ยังไม่มีชุดข้อมูลที่ส่งออก กดส่งออกฟอร์แมตด้านบนเพื่อดูไฟล์ split และคอนฟิกที่บันทึกไว้',
      exported_datasets_title: 'ชุดข้อมูลที่ส่งออกแล้ว',
      exported_datasets_empty: 'ยังไม่มีชุดข้อมูลที่ส่งออก',
      deploy_saved_title: 'แผนดีพลอยที่บันทึกไว้',
      deploy_saved_empty: 'ยังไม่มีแผนดีพลอยที่บันทึกไว้ กดสร้างแผนด้านบนเพื่อบันทึกสคริปต์และไฟล์คอนฟิก',
      saved_deployments_title: 'แผนดีพลอยที่บันทึกไว้',
      saved_deployments_empty: 'ยังไม่มีแผนดีพลอยที่บันทึกไว้',

      // คีย์แบบจุดสำหรับ UI หลัก (web/index.html)
      'header.mode_static': 'สแนปช็อตคงที่',
      'header.mode_live': 'เซิร์ฟเวอร์ออนไลน์',
      'header.tagline': 'สมองที่สอง AI มีชีวิต & โรงงานปั้นโมเดลในเครื่อง · GraphRAG · Living Cortex Skills · MCP · ไฟน์จูนและเสิร์ฟครบวงจร',
      'header.collect_now': 'เก็บข้อมูลตอนนี้',
      'header.lang_toggle': 'EN',
      'header.theme_toggle': 'ธีม',
      'banner.static_hint': 'ไม่ได้เชื่อมต่อเซิร์ฟเวอร์ — เปิด Terminal แล้วพิมพ์ `panyaforge` จากนั้นกด "เชื่อมต่อใหม่" (ระบบจะต่อให้อัตโนมัติ)',
      'banner.reconnect_btn': 'เชื่อมต่อใหม่',

      'tabs.factory': 'สตูดิโอ PanyaForge',
      'tabs.hf': 'HuggingFace Hub',
      'tabs.preprocess': 'เตรียมข้อมูล',
      'tabs.finetune': 'ไฟน์จูนโมเดล',
      'tabs.postprocess': 'ตรวจซ่อมและประเมินผล',
      'tabs.deploy': 'ดีพลอยและรันโมเดล',
      'tabs.explore': 'สำรวจและนำเข้า',
      'tabs.brain': 'สมอง AI & GraphRAG',

      'factory.title': 'PanyaForge · ปัญญาฟอร์จ — สมอง AI มีชีวิตและโรงงานปั้นโมเดล',
      'factory.kpi_prefix': 'PanyaForge ของคุณมีข้อมูลแล้ว',
      'factory.kpi_sessions': 'บทสนทนา',
      'factory.kpi_messages': 'ข้อความ',
      'factory.kpi_from': 'จาก',
      'factory.kpi_packed': 'และจัดแพ็กแล้ว',
      'factory.kpi_pairs': 'คู่ถาม-ตอบพร้อมสำหรับเทรนโมเดล',
      'factory.updated': 'อัปเดตล่าสุด',
      'factory.local_only': 'ข้อมูลทุกอย่างบนหน้านี้ประมวลผลและเก็บไว้ในเครื่องคุณเท่านั้น',
      'factory.stage_hint': 'เครื่องจักรแต่ละตัวแทน AI เอเจนต์ 1 ตัว: ยิ่งสูงยิ่งมีข้อความเยอะ ยิ่งสายพานเร็วเอเจนต์ยิ่งทำงานถี่ ลากพื้นเพื่อหมุนดูรอบ ๆ ได้',
      'factory.turn_left': 'หมุนซ้าย',
      'factory.turn_right': 'หมุนขวา',
      'factory.reset_view': 'รีเซ็ตมุมกล้อง',
      'factory.recs_title': 'ข้อมูลที่มีตอนนี้เทรนอะไรได้บ้าง',
      'factory.recs_lead': 'นับจากบทสนทนาจริงของคุณ แถบความคืบหน้าเทียบจำนวนตัวอย่างที่มีกับเกณฑ์ขั้นต่ำที่แนะนำ การไฟน์จูนต้องใช้ GPU หรือ Apple Silicon ส่วนการค้นหาและทดสอบรันบน CPU ได้',
      'factory.more_title': 'เพิ่มแหล่งบทสนทนาเข้า PanyaForge',
      'factory.more_lead': 'ยิ่งเชื่อมต่อเอเจนต์มากเท่าไร ความจำร่วมและชุดข้อมูลสำหรับเทรนด้านบนก็ยิ่งครบและหลากหลายมากขึ้น',
      'factory.sources_title': 'ปริมาณข้อมูลจากแต่ละเอเจนต์',
      'factory.tbl_agent': 'เอเจนต์',
      'factory.tbl_conversations': 'บทสนทนา',
      'factory.tbl_messages': 'ข้อความ',
      'factory.recent_title': 'บทสนทนาล่าสุด',
      'factory.tbl_activity': 'ใช้งานล่าสุด',
      'factory.tbl_started': 'ข้อความเริ่มต้น',

      'hf.title': 'HuggingFace Model Hub และศูนย์ดาวน์โหลดโมเดล',
      'hf.lead': 'ดาวน์โหลดโมเดลภาษาไทยและสากลลงแคชในเครื่องโดยตรง รองรับการโหลดต่อเมื่อสะดุด ตรวจไฟล์ในรีโป และส่งต่อไปไฟน์จูนหรือดีพลอยได้ทันที',
      'hf.direct_title': 'ดาวน์โหลดโมเดลโดยตรง',
      'hf.direct_badge': 'โหลดต่อได้ · แคชในเครื่อง',
      'hf.repo_label': 'Repository ID',
      'hf.rev_label': 'Revision / Branch',
      'hf.pattern_label': 'ตัวกรองไฟล์',
      'hf.pattern_all': 'ทุกไฟล์',
      'hf.pattern_custom_opt': 'กำหนดแพตเทิร์นเอง…',
      'hf.pattern_custom_label': 'แพตเทิร์นไฟล์ที่ต้องการ',
      'hf.token_label': 'HF Token (สำหรับโมเดลจำกัดสิทธิ์)',
      'hf.btn_download': 'ดาวน์โหลดโมเดลจาก HuggingFace',
      'hf.btn_inspect': 'ตรวจดูไฟล์ในรีโป',
      'hf.files_title': 'ตัวตรวจดูไฟล์ในรีโป',
      'hf.downloads_title': 'คิวดาวน์โหลดที่กำลังทำงาน',
      'hf.downloads_empty': 'ยังไม่มีงานดาวน์โหลดที่กำลังทำงาน',
      'hf.search_title': 'ค้นหาบน HuggingFace Hub',
      'hf.search_label': 'ค้นหาโมเดล HuggingFace',
      'hf.filter_label': 'กรองหมวดหมู่',
      'hf.filter_all': 'ทั้งหมด',
      'hf.btn_search': 'ค้นหา',
      'hf.catalog_title': 'โมเดลแนะนำภาษาไทยและสากล',
      'hf.catalog_badge': 'Typhoon · Qwen · Gemma · Llama · Whisper · BGE',
      'hf.catalog_loading': 'เชื่อมต่อเซิร์ฟเวอร์ในเครื่องเพื่อดูแคตตาล็อกโมเดลแนะนำ',
      'hf.cat_all': 'ทั้งหมด',
      'hf.cat_thai': 'ไทย / Typhoon',
      'hf.cat_rtx': 'RTX AWQ/vLLM',
      'hf.cat_mlx': 'Apple MLX',
      'hf.cat_gguf': 'GGUF/Ollama',
      'hf.cat_multimodal': 'OCR และ ASR',
      'hf.local_title': 'คลังโมเดลในเครื่อง',
      'hf.btn_refresh_local': 'รีเฟรชรายการในเครื่อง',
      'hf.local_col_model': 'โมเดล',
      'hf.local_col_format': 'ฟอร์แมต',
      'hf.local_col_size': 'ขนาด',
      'hf.local_col_path': 'พาธในเครื่อง',
      'hf.local_col_actions': 'จัดการ',
      'hf.local_empty': 'ยังไม่พบโมเดลในเครื่องที่สแกนไว้',
      'hf.btn_license_check': 'ตรวจสอบไลเซนส์',

      'pp.title': 'สตูดิโอเตรียมข้อมูล (Pre-Processing)',
      'pp.lead': 'ทำความสะอาด ลบข้อมูลซ้ำ จัดมาตรฐานภาษาไทยและ Unicode ปิดบังคีย์ลับ/PII คัดคุณภาพ ตัดแบ่งบริบทยาว และแบ่งชุด Train/Val/Test แบบทำซ้ำผลได้',
      'pp.config_title': 'ตั้งค่าไปป์ไลน์เตรียมข้อมูล',
      'pp.presets_label': 'พรีเซ็ตตั้งค่าด่วน',
      'pp.preset_thai': 'ไทยเข้มงวด',
      'pp.preset_balanced': 'สมดุล',
      'pp.preset_fast': 'คลีนเร็วขั้นต่ำ',
      'pp.group_cleaning': 'การทำความสะอาด ลบข้อมูลซ้ำ และความปลอดภัย',
      'pp.dedup_exact': 'ลบข้อมูลซ้ำแบบตรงตัว (Exact Dedup)',
      'pp.dedup_near': 'ลบข้อมูลใกล้เคียงซ้ำ (SimHash/Jaccard)',
      'pp.normalize_unicode': 'จัดมาตรฐาน Unicode (NFC)',
      'pp.normalize_thai': 'จัดมาตรฐานภาษาไทย (สระอำ / วรรณยุกต์ / Zero-Width)',
      'pp.strip_harness': 'ตัด Agent Harness / System Wrapper ออก',
      'pp.redact_secrets': 'ปิดบัง API Key และความลับ (Secrets)',
      'pp.scrub_pii': 'ลบข้อมูลส่วนบุคคล PII (อีเมล / เบอร์โทร / เลขประจำตัว)',
      'pp.drop_refusals': 'ตัดคำตอบปฏิเสธสำเร็จรูป (Boilerplate Refusals)',
      'pp.group_thresholds': 'เกณฑ์กรอง ภาษา และการแบ่งชังก์',
      'pp.near_threshold': 'เกณฑ์ความคล้าย Near-Dedup',
      'pp.min_chars': 'จำนวนตัวอักษรขั้นต่ำ',
      'pp.max_chars': 'จำนวนตัวอักษรสูงสุด',
      'pp.min_quality': 'คะแนนคุณภาพขั้นต่ำ',
      'pp.max_rep': 'สัดส่วนข้อความซ้ำสูงสุด',
      'pp.lang_filter': 'ตัวกรองภาษา',
      'pp.lang_all': 'ทุกภาษา',
      'pp.lang_th': 'ภาษาไทย (th)',
      'pp.lang_en': 'ภาษาอังกฤษ (en)',
      'pp.lang_mixed': 'ผสมไทย + อังกฤษ',
      'pp.lang_code': 'เน้นโค้ด (Code-Heavy)',
      'pp.chunk_tokens': 'ความยาวชังก์สูงสุดเป็นโทเคน (0 = ปิด)',
      'pp.group_splits': 'แบ่งชุด Train / Validation / Test',
      'pp.train_ratio': 'สัดส่วน Train',
      'pp.val_ratio': 'สัดส่วน Val',
      'pp.test_ratio': 'สัดส่วน Test',
      'pp.seed': 'Random Seed',
      'pp.btn_run': 'รันไปป์ไลน์เตรียมข้อมูล',
      'pp.report_title': 'รายงานผลการเตรียมข้อมูล',
      'pp.report_empty': 'กดรันไปป์ไลน์เตรียมข้อมูลเพื่อดูสัดส่วนข้อมูลที่คงเหลือ จุดปิดบัง PII สัดส่วนภาษา และจำนวนแต่ละ Split',
      'pp.turn_kinds_title': 'การกระจายประเภทเทิร์นบทสนทนา',
      'pp.btn_turn_kinds': 'วิเคราะห์ประเภทเทิร์น',

      'ft.title': 'สตูดิโอไฟน์จูนโมเดล (Fine-Tuning)',
      'ft.lead': 'ส่งออกชุดข้อมูล สร้างคอนฟิกพร้อมรัน และเริ่มเทรนบนเครื่องได้ครบทั้ง 15 รูปแบบ 4 วิธีปรับจูน และ 9 เอนจินเทรน',
      'ft.hw_detecting': 'กำลังตรวจหา GPU, Apple Silicon และสภาพแวดล้อม Python สำหรับเทรนในเครื่อง…',
      'ft.paradigm_title': '1. รูปแบบการเทรน (15 ฟอร์แมต)',
      'ft.paradigm_select_label': 'รูปแบบที่เลือก',
      'ft.config_title': '2. วิธีปรับจูน เอนจิน โมเดลตั้งต้น และไฮเปอร์พารามิเตอร์',
      'ft.method_label': 'วิธีปรับจูน (Adaptation Method)',
      'ft.backend_label': 'เอนจินเทรน (Training Backend)',
      'ft.base_model_label': 'โมเดลตั้งต้น (HF Repo ID หรือพาธในเครื่อง)',
      'ft.btn_download_base': 'ดาวน์โหลด HF',
      'ft.epochs': 'จำนวนรอบ (Epochs)',
      'ft.lr': 'Learning Rate',
      'ft.batch_size': 'Batch Size',
      'ft.grad_accum': 'Grad Accumulation',
      'ft.max_seq_len': 'Max Seq Length',
      'ft.lora_r': 'LoRA Rank (r)',
      'ft.lora_alpha': 'LoRA Alpha',
      'ft.lora_dropout': 'LoRA Dropout',
      'ft.num_gpus': 'จำนวน GPU',
      'ft.dry_run': 'Dry Run (สร้างและตรวจคอนฟิกโดยยังไม่เริ่มเทรน)',
      'ft.btn_export': 'ส่งออกชุดข้อมูล + คอนฟิก',
      'ft.btn_export_all': 'ส่งออกครบทั้ง 15 ฟอร์แมต',
      'ft.btn_launch': 'เริ่มงานเทรนโมเดล',
      'ft.exports_title': 'สรุปชุดข้อมูลที่ส่งออกแล้ว',
      'ft.exports_empty': 'ยังไม่มีชุดข้อมูลที่ส่งออก กดส่งออกฟอร์แมตด้านบนเพื่อดูไฟล์ split และคอนฟิกที่บันทึกไว้',
      'ft.jobs_title': 'งานเทรนและล็อกเรียลไทม์',
      'ft.jobs_empty': 'ยังไม่มีงานไฟน์จูนที่เริ่มทำงาน',
      'ft.logs_empty': 'เลือกงานเทรนเพื่อสตรีมล็อกแบบเรียลไทม์…',
      'ft.governance_title': 'ความพร้อมด้านธรรมาภิบาลและไลเซนส์',
      'ft.btn_governance_refresh': 'รีเฟรชธรรมาภิบาล',

      'post.title': 'แล็บตรวจซ่อมข้อมูลและประเมินผลโมเดล',
      'post.lead': 'ตรวจสอบและซ่อมไฟล์ JSONL ที่ส่งออกอัตโนมัติ พรีวิว Chat Template ให้คะแนนเทียบ Base กับโมเดลที่ไฟน์จูน และสร้าง HuggingFace Model Card',
      'post.validator_title': 'ตรวจสคีมาและซ่อมชุดข้อมูลอัตโนมัติ',
      'post.paradigm_label': 'สคีมารูปแบบการเทรน',
      'post.template_label': 'Chat Template',
      'post.input_path_label': 'พาธไฟล์ JSONL ต้นทาง (เว้นว่างเพื่อใช้ไฟล์ส่งออกล่าสุด)',
      'post.max_chars_label': 'จำนวนตัวอักษรเอาต์พุตสูงสุด',
      'post.strip_artifacts': 'ตัดเศษข้อความท้ายคำตอบ (Trailing Artifacts)',
      'post.fix_fences': 'ซ่อมบล็อกโค้ด ``` ที่เปิดค้างไว้',
      'post.dedup': 'ลบข้อมูลซ้ำหลังส่งออก',
      'post.repair': 'ซ่อมแถวที่โครงสร้างไม่ครบอัตโนมัติ',
      'post.balance': 'ปรับสมดุลคลาสข้อมูล',
      'post.btn_run': 'ตรวจสอบและซ่อมชุดข้อมูล',
      'post.tpl_title': 'ตัวพรีวิว Chat Template',
      'post.tpl_select_label': 'ตระกูลเทมเพลต',
      'post.tpl_user_label': 'ข้อความฝั่งผู้ใช้ (User Turn)',
      'post.tpl_assistant_label': 'คำตอบฝั่งผู้ช่วย (Assistant Turn)',
      'post.btn_preview_tpl': 'พรีวิวพรอมต์ที่เรนเดอร์',
      'post.eval_title': 'เทียบคะแนน Base vs. Fine-Tuned',
      'post.eval_input_label': 'ตัวอย่างประเมินผล (JSON Array)',
      'post.btn_run_eval': 'รันเทียบผล Base vs. Tuned',
      'post.mc_title': 'ตัวสร้าง HuggingFace Model Card',
      'post.mc_name': 'ชื่อโมเดล',
      'post.mc_base': 'โมเดลตั้งต้น',
      'post.mc_paradigm': 'รูปแบบการเทรน',
      'post.mc_method': 'วิธีปรับจูน',
      'post.btn_gen_mc': 'สร้าง README.md',
      'post.btn_copy_mc': 'คัดลอก Markdown',
      'post.mc_output_label': 'โค้ด Markdown ของ Model Card ที่สร้างได้',

      'deploy.title': 'ศูนย์ดีพลอยและรันโมเดลหลายแพลตฟอร์ม',
      'deploy.lead': 'คำนวณ VRAM ควอนไทซ์ สร้างไฟล์ Docker/compose/สคริปต์เปิดเซิร์ฟเวอร์ และเปิด OpenAI-compatible Endpoint ได้ทั้งบน RTX vLLM, SGLang, TensorRT-LLM, MLX, llama.cpp, Ollama, ExLlamaV2, ONNX และ OpenVINO',
      'deploy.hw_detecting': 'กำลังตรวจหาตัวเร่งประมวลผลในเครื่องและเอนจินรันโมเดลที่แนะนำ…',
      'deploy.engine_title': '1. เอนจินรันโมเดล (Inference Engine)',
      'deploy.engine_select_label': 'เอนจินที่เลือก',
      'deploy.config_title': '2. โมเดล โปรไฟล์ฮาร์ดแวร์ และแฟล็กรันไทม์',
      'deploy.model_path': 'พาธโมเดล หรือ HF Repo ID',
      'deploy.adapter_path': 'พาธอะแดปเตอร์ LoRA (ไม่บังคับ)',
      'deploy.served_name': 'ชื่อโมเดลที่ให้บริการ (Served Name)',
      'deploy.gpu_profile': 'โปรไฟล์ GPU / ฮาร์ดแวร์',
      'deploy.quant': 'Quantization',
      'deploy.port': 'พอร์ต (Port)',
      'deploy.tp': 'Tensor Parallel (จำนวน GPU)',
      'deploy.max_len': 'ความยาวคอนเท็กซ์สูงสุด',
      'deploy.gpu_mem': 'สัดส่วนการใช้หน่วยความจำ GPU',
      'deploy.enable_lora': 'เปิดรันอะแดปเตอร์ LoRA',
      'deploy.enable_prefix_cache': 'เปิด Prefix Caching',
      'deploy.enable_tool_call': 'เปิด Tool / Function Calling',
      'deploy.dry_run': 'Dry Run (สร้างแผนอย่างเดียว ยังไม่เปิดเซิร์ฟเวอร์)',
      'deploy.btn_plan': 'สร้างแผนและบันทึกคอนฟิก',
      'deploy.btn_serve': 'เปิดเซิร์ฟเวอร์ในเครื่อง',
      'deploy.plan_title': 'แผนดีพลอย คำสั่งรัน และไฟล์คอนฟิก',
      'deploy.plan_empty': 'กดสร้างแผนดีพลอยเพื่อดูค่าประมาณ VRAM คำสั่งควอนไทซ์ คำสั่ง Docker และไฟล์คอนฟิกพร้อมรัน',
      'deploy.saved_title': 'แผนดีพลอยที่บันทึกไว้',
      'deploy.saved_empty': 'ยังไม่มีแผนดีพลอยที่บันทึกไว้ กดสร้างแผนด้านบนเพื่อบันทึกสคริปต์และไฟล์คอนฟิก',
      'deploy.serves_title': 'เซิร์ฟเวอร์ที่กำลังรันอยู่และล็อก',
      'deploy.serves_empty': 'ยังไม่มีเซิร์ฟเวอร์โมเดลที่กำลังทำงาน',
      'deploy.logs_empty': 'เลือกเซิร์ฟเวอร์ที่กำลังทำงานเพื่อดูล็อกสด…',

      'explore.title': 'สำรวจข้อมูลและนำเข้าชุดข้อมูล',
      'explore.lead': 'ค้นหาข้อความเต็มข้ามทุกบทสนทนาที่เก็บไว้ และนำเข้าไฟล์จาก ChatGPT/Claude/JSONL หรือโฟลเดอร์สื่อ OCR/ASR',
      'explore.search_title': 'ค้นหาในบทสนทนาที่เก็บไว้',
      'explore.search_label': 'คำค้นหา',
      'explore.source_filter_label': 'กรองตามแหล่งเอเจนต์',
      'explore.source_all': 'ทุกแหล่งข้อมูล',
      'explore.btn_search': 'ค้นหา',
      'explore.search_empty': 'พิมพ์คำค้นหาเพื่อสืบค้นในคลังข้อมูล PanyaForge บนเครื่องของคุณ',
      'explore.ingest_title': 'นำเข้าบทสนทนาและโฟลเดอร์มัลติโมดอล',
      'explore.import_label': 'นำเข้าไฟล์ส่งออก (ChatGPT / Claude / Grok / JSON / ZIP / JSONL)',
      'explore.btn_import': 'นำเข้าไฟล์',
      'explore.ocr_label': 'ทำดัชนีโฟลเดอร์ภาพ+ข้อความ OCR (สำหรับเทรน Vision/OCR VLM)',
      'explore.btn_ocr': 'ทำดัชนีโฟลเดอร์ OCR',
      'explore.asr_label': 'ทำดัชนีโฟลเดอร์เสียง+บทถอดความ ASR (สำหรับเทรน Whisper/Speech)',
      'explore.btn_asr': 'ทำดัชนีโฟลเดอร์ ASR',
      'explore.attachments_title': 'ไฟล์แนบสื่อที่จัดเก็บไว้',
      'explore.attach_path_label': 'พาธไฟล์ในเครื่องที่ต้องการจัดเก็บ',
      'explore.btn_attach_capture': 'จัดเก็บไฟล์แนบ',

      'brain.title': 'PanyaForge สมอง AI มีชีวิต & GraphRAG',
      'brain.subtitle': 'ค้นหาแชตเก่าและโน้ต สอนกฎครั้งเดียว แล้วแชร์ความจำส่วนตัวให้ AI ทุกตัวในเครื่องใช้ร่วมกัน',
      'brain.kpi_memories': 'ความจำ',
      'brain.kpi_docs': 'เอกสาร',
      'brain.kpi_chunks': 'ชังก์ข้อมูล',
      'brain.kpi_entities': 'เอนทิตี',
      'brain.kpi_edges': 'ความสัมพันธ์',
      'brain.kpi_communities': 'กลุ่มชุมชน',
      'brain.ingest_title': 'นำเข้าไฟล์ โฟลเดอร์ และโค้ดรีโป',
      'brain.ingest_paths_label': 'พาธที่ต้องการนำเข้า (บรรทัดละพาธ หรือคั่นด้วยจุลภาค)',
      'brain.ingest_namespace_label': 'เนมสเปซ',
      'brain.btn_ingest': 'นำเข้าพาธ',
      'brain.btn_sync_all': 'ซิงก์ทุกแหล่งข้อมูล',
      'brain.graph_title': 'กราฟความรู้แบบโต้ตอบและค้นหาเส้นทาง',
      'brain.graph_type_label': 'ประเภทเอนทิตี',
      'brain.graph_community_label': 'กลุ่มชุมชน',
      'brain.graph_max_nodes_label': 'จำนวนโหนดสูงสุด',
      'brain.btn_graph_refresh': 'รีเฟรชกราฟ',
      'brain.btn_export_mermaid': 'ส่งออก Mermaid',
      'brain.btn_export_graphml': 'ส่งออก GraphML',
      'brain.path_from_label': 'จากเอนทิตี',
      'brain.path_to_label': 'ถึงเอนทิตี',
      'brain.graph_filter_type_label': 'ประเภทเอนทิตี',
      'brain.graph_filter_type_all': 'ทุกประเภท',
      'brain.graph_filter_community_label': 'กลุ่มชุมชน',
      'brain.graph_filter_community_all': 'ทุกกลุ่มชุมชน',
      'brain.btn_zoom_in': 'ซูมเข้า',
      'brain.btn_zoom_out': 'ซูมออก',
      'brain.btn_zoom_reset': 'รีเซ็ตมุมมอง',
      'brain.btn_find_path': 'ค้นหาเส้นทาง',
      'brain.communities_title': 'กลุ่มชุมชนที่ตรวจพบ',
      'brain.inspector_empty': 'คลิกโหนดใดก็ได้บนกราฟเพื่อดูรายละเอียด ความสัมพันธ์ และเอกสารที่เชื่อมโยง',
      'brain.graph_inspector_empty': 'คลิกโหนดใดก็ได้บนกราฟเพื่อดูรายละเอียด ความสัมพันธ์ และเอกสารที่เชื่อมโยง',
      'brain.rag_title': 'สนามทดสอบ Hybrid RAG & GraphRAG',
      'brain.rag_query_label': 'คำถาม / คำค้นหา',
      'brain.rag_mode_label': 'โหมดการสืบค้น',
      'brain.rag_namespace_label': 'เนมสเปซ',
      'brain.rag_topk_label': 'จำนวนผลลัพธ์ (Top-K)',
      'brain.rag_budget_label': 'งบประมาณโทเค็น',
      'brain.btn_rag_run': 'เริ่มสืบค้น',
      'brain.btn_copy_context': 'คัดลอกคอนเท็กซ์ที่แพ็กแล้ว',
      'brain.packed_context_label': 'คอนเท็กซ์ที่แพ็กพร้อมใช้งาน (สำหรับใส่ในพรอมป์)',
      'brain.rag_empty': 'พิมพ์คำถามเพื่อทดสอบการสืบค้นแบบ BM25, Vector, Hybrid หรือ GraphRAG จากสมองที่สองของคุณ',
      'brain.memory_title': 'จัดการความจำระยะยาว',
      'brain.mem_title_label': 'หัวข้อ',
      'brain.mem_content_label': 'เนื้อหาความจำ',
      'brain.mem_kind_label': 'ประเภทความจำ',
      'brain.mem_namespace_label': 'เนมสเปซ',
      'brain.mem_tags_label': 'แท็ก (คั่นด้วยจุลภาค)',
      'brain.mem_pinned_label': 'ปักหมุดความจำ (ให้ความสำคัญสูงสุดเวลาเรียกคืน)',
      'brain.btn_remember': 'บันทึกความจำ',
      'brain.mem_search_label': 'ค้นหาความจำ',
      'brain.btn_recall': 'เรียกคืนความจำ',
      'brain.btn_conflicts': 'ตรวจความจำขัดแย้ง',
      'brain.btn_export_md': 'ส่งออก Markdown',
      'brain.timeline_title': 'ไทม์ไลน์ความจำ',
      'brain.mem_empty': 'ยังไม่มีความจำที่บันทึกไว้ เพิ่มบันทึก การตัดสินใจ หรือความชอบด้านบนได้เลย',
      'brain.bridge_title': 'กลั่นความรู้สู่การเทรนโมเดล & ประเมินผล RAG',
      'brain.bridge_synth_legend': 'กลั่นชุดข้อมูล Fine-Tune จากความรู้ใน PanyaForge',
      'brain.bridge_format_label': 'รูปแบบชุดข้อมูล',
      'brain.bridge_namespace_label': 'เนมสเปซ',
      'brain.bridge_max_label': 'จำนวนตัวอย่างสูงสุด',
      'brain.bridge_abstention_label': 'รวมตัวอย่างคำถามที่ตอบไม่ได้ (Abstention)',
      'brain.btn_bridge_export_mcp': 'ส่งออก MCP Tool-Calling SFT',
      'brain.bridge_eval_legend': 'ทดสอบคุณภาพการสืบค้นและความซื่อตรงต่อบริบท (RAGAS)',
      'brain.btn_bridge_compare_modes': 'เปรียบเทียบทั้ง 6 โหมด',
      'brain.btn_bridge_export': 'ส่งออกชุดข้อมูล',
      'brain.btn_bridge_export_all': 'ส่งออกทุกรูปแบบ',
      'brain.bridge_eval_title': 'ทดสอบคุณภาพการสืบค้น',
      'brain.bridge_eval_mode_label': 'โหมดประเมินผล',
      'brain.bridge_eval_topk_label': 'จำนวนผลลัพธ์ (Top-K)',
      'brain.btn_bridge_eval': 'รันประเมินผล RAG',
      'brain.mcp_title': 'ศูนย์กลางเสิร์ฟ MCP หลายแพลตฟอร์ม',
      'brain.mcp_subtitle': 'เชื่อมต่อ Claude Desktop, Claude Code, Cursor, Windsurf, Cline, Continue, Codex, OpenCode หรือไคลเอนต์ HTTP/SSE เข้ากับสมองที่สองในเครื่องคุณ',
      'brain.mcp_port_label': 'พอร์ต MCP HTTP',
      'brain.btn_mcp_refresh': 'รีเฟรชคอนฟิก',
      'brain.btn_copy_snippet': 'คัดลอกคอนฟิก',
      'brain.mcp_http_label': 'ปลายทาง MCP HTTP / SSE',
      'brain.copied': 'คัดลอกลงคลิปบอร์ดแล้ว!',
      'brain.btn_backup': 'สำรองข้อมูลสมองที่สอง',
      'brain.graph_search_label': 'ค้นหาเอนทิตี',
      'brain.readiness_title': 'ความพร้อมสมองที่สอง',
      'brain.btn_edit_memory': 'แก้ไข',
      'brain.btn_save_memory': 'บันทึก',
      'brain.btn_cancel': 'ยกเลิก',
      'brain.rag_suggest_label': 'คำสำคัญในคลังข้อมูล',
      'brain.btn_send_to_brain': 'ซิงก์เข้าสมองที่สอง',
      'brain.proxy_title': 'พร็อกซี OpenAI-Compatible สำหรับสมองที่สอง (RAG/GraphRAG)',

      // Phase 24: ธรรมาภิบาลและแคตตาล็อกคลังข้อมูล
      'gov.title': 'ธรรมาภิบาลสมองที่สอง ความเป็นส่วนตัว และการควบคุมสิทธิ์',
      'gov.subtitle': 'พรีวิวบรีฟเริ่มต้นเซสชัน ตรวจอนุมัติร่างความจำที่เรียนรู้ใหม่ ตรวจทานการอ้างอิงตรงตัว จัดการโฟลเดอร์ยกเว้น ออกโทเค็นผู้เยี่ยมชมแบบจำกัดขอบเขต และซิงก์คลังโน้ต Markdown',
      'gov.start_legend': 'บรีฟเริ่มต้นเซสชัน (brain_start)',
      'gov.start_task_label': 'งานหรือเป้าหมายปัจจุบัน',
      'gov.start_scope_label': 'เนมสเปซ / ขอบเขต',
      'gov.btn_start_preview': 'พรีวิวบรีฟ',
      'gov.btn_copy_system_prompt': 'คัดลอก System Prompt',
      'gov.learn_legend': 'เรียนรู้อัตโนมัติและร่างความจำรออนุมัติ',
      'gov.btn_learn_scan': 'สแกนบทสนทนา (ทดลอง)',
      'gov.btn_learn_commit': 'สแกนและสร้างร่างรออนุมัติ',
      'gov.btn_drafts_refresh': 'รีเฟรชรายการร่าง',
      'gov.quote_legend': 'ตรวจสอบและตรวจทานการอ้างอิงตรงตัว',
      'gov.btn_quote_audit': 'รันตรวจทานการอ้างอิง',
      'gov.exclude_legend': 'โฟลเดอร์ที่ยกเว้นในเครื่อง (ความเป็นส่วนตัวและล้างข้อมูล)',
      'gov.exclude_path_label': 'พาธโฟลเดอร์ในเครื่องที่ต้องการยกเว้น',
      'gov.btn_exclude_add': 'เพิ่มการยกเว้น',
      'gov.btn_exclude_purge': 'ยกเว้นและล้างข้อมูลเชิงลึก',
      'gov.tokens_legend': 'โทเค็นผู้เยี่ยมชมแบบจำกัดขอบเขต (Bearer Tokens)',
      'gov.token_label_lbl': 'ชื่อกำกับโทเค็น',
      'gov.token_scopes_lbl': 'ขอบเขตที่อนุญาต (คั่นด้วยจุลภาค)',
      'gov.token_rw_lbl': 'อนุญาตสิทธิ์เขียนข้อมูล (อ่าน/เขียน)',
      'gov.token_ttl_lbl': 'อายุการใช้งาน (วัน, 0 = ไม่หมดอายุ)',
      'gov.btn_token_create': 'ออกโทเค็นผู้เยี่ยมชม',
      'gov.nk_legend': 'ซิงก์คลังโน้ต Markdown',
      'gov.nk_path_label': 'พาธโฟลเดอร์คลังโน้ต Markdown (Obsidian / .md)',
      'gov.btn_nk_ingest': 'นำเข้าคลัง Markdown',
      'gov.btn_nk_export': 'ส่งออกเป็น Markdown',

      'corpus.title': 'แคตตาล็อกคลังข้อมูลและตัวตรวจสิทธิ์ไลเซนส์',
      'corpus.subtitle': 'สำรวจชุดข้อมูลเปิดภาษาไทยและหลายภาษา กรองตามหมวดหมู่หรือระดับคุณภาพ และตรวจสิทธิ์ไลเซนส์ก่อนนำไปไฟน์จูนหรือทำ RAG',
      'corpus.query_label': 'ค้นหาชุดข้อมูล',
      'corpus.category_label': 'หมวดหมู่',
      'corpus.tier_label': 'ระดับคุณภาพ (Tier)',
      'corpus.btn_search': 'ค้นหาแคตตาล็อก',
      'corpus.lic_legend': 'ตรวจสอบสิทธิ์ไลเซนส์ชุดข้อมูล',
      'corpus.lic_dataset_label': 'ชื่อชุดข้อมูลหรือ Repository ID',
      'corpus.lic_license_label': 'รหัสหรือชื่อไลเซนส์ (SPDX)',
      'corpus.lic_notes_label': 'หมายเหตุหรือเงื่อนไขไลเซนส์ (ไม่บังคับ)',
      'corpus.lic_rag_only_label': 'ใช้งานเฉพาะ RAG เท่านั้น (ไม่นำไปเทรนน้ำหนักโมเดล)',
      'corpus.btn_lic_check': 'ตรวจสอบไลเซนส์',

      // Phase 31: เวิร์กเบนช์วิจัยล้ำเปเปอร์ (Beyond-Paper)
      'bp.title': 'เวิร์กเบนช์วิจัยล้ำเปเปอร์ (Beyond-Paper)',
      'bp.subtitle': 'กราฟสองมิติเวลา กระดานร่วมหลายเอเจนต์ การตกผลึกความรู้ Agentic MaxSim+RAPTOR รัศมีผลกระทบโค้ด และสนามทดสอบ 8 สถาปัตยกรรม (เทียบ HippoRAG v1/v2/v3)',
      'bp.refresh_all': 'รีเฟรชเวิร์กเบนช์',
      'bp.bitemporal_title': 'กราฟสองมิติเวลาและข้อขัดแย้ง',
      'bp.as_of_label': 'เวลาที่ต้องการย้อนดู (RFC3339)',
      'bp.btn_time_travel': 'ย้อนดูตามเวลา',
      'bp.btn_bitemporal_audit': 'ตรวจข้อขัดแย้ง',
      'bp.btn_belief_diff': 'เทียบการเปลี่ยนแปลงความเชื่อ',
      'bp.blackboard_title': 'กระดานร่วมหลายเอเจนต์และตัวเฝ้าดูไฟล์',
      'bp.bb_topic_placeholder': 'หัวข้อหรืองาน...',
      'bp.bb_body_placeholder': 'ข้อค้นพบ สมมติฐาน หรือข้อความส่งต่อ...',
      'bp.btn_bb_post': 'โพสต์ลงกระดาน',
      'bp.btn_watch_sync': 'ซิงก์ตัวเฝ้าดูทันที',
      'bp.consolidate_title': 'การตกผลึกความรู้และสกิลอัตโนมัติ',
      'bp.btn_consolidate_dry': 'ดูตัวอย่างการตกผลึก',
      'bp.btn_consolidate_run': 'รันการตกผลึกจริง',
      'bp.btn_load_skills': 'โหลดสกิลที่ขุดได้',
      'bp.btn_workflows': 'ขุดเวิร์กโฟลว์ซ้ำ',
      'bp.btn_gaps': 'ตรวจช่องว่างความรู้',
      'bp.agentic_title': 'ค้นหาหลายขั้น Agentic และพีระมิด RAPTOR',
      'bp.agentic_query_placeholder': 'ถามคำถามหลายขั้นหรือเปรียบเทียบ...',
      'bp.btn_agentic_run': 'ค้นหา Agentic + MaxSim',
      'bp.btn_raptor_build': 'สร้างพีระมิด RAPTOR',
      'bp.btn_raptor_query': 'ค้นหา RAPTOR',
      'bp.btn_verify_answer': 'ตรวจคำอ้างอิงและข้อเท็จจริง',
      'bp.code_impact_title': 'รัศมีผลกระทบโค้ดและเหตุผลเบื้องหลังการตัดสินใจ',
      'bp.code_target_placeholder': 'ชื่อฟังก์ชันหรือไฟล์ (เช่น tokens.rs)...',
      'bp.btn_code_build': 'สร้างกราฟโค้ด',
      'bp.btn_code_blast': 'คำนวณรัศมีผลกระทบ',
      'bp.btn_code_hotspots': 'จุดเสี่ยงและวงจรพึ่งพา',
      'bp.btn_explain_why': 'อธิบายเหตุผล (Why?)',
      'bp.btn_decisions': 'ไทม์ไลน์การตัดสินใจ',
      'bp.benchmark_title': 'สนามทดสอบ 8 สถาปัตยกรรม (เทียบ HippoRAG v1/v2/v3) และลูปพัฒนาตัวเอง',
      'bp.btn_bench_run': 'รันทดสอบ 8 สถาปัตยกรรม (เทียบ HippoRAG v1/v2/v3)',
      'bp.btn_bench_latest': 'โหลดผลทดสอบล่าสุด',
      'bp.btn_flywheel_run': 'รันลูป Flywheel',
      'bp.btn_flywheel_ledger': 'ดูบัญชีลูป Flywheel',
      'bp.status_ready': 'พร้อมใช้งาน',
      'bp.status_loading': 'กำลังทำงาน...',
      'bp.empty_state': 'ยังไม่มีผลลัพธ์ กดปุ่มด้านบนเพื่อเริ่มทำงาน',

      // Phase 48: เวิร์กเบนช์ความจำฮิปโปแคมปัส Wave-2 ความนำ การทำนายลิงก์ CA3 ความยืดหยุ่นซินแนปส์ และความจำเชิงคาดการณ์ล่วงหน้า
      bpHippoTitle: 'เวิร์กเบนช์ความจำฮิปโปแคมปัส Wave-2 และความยืดหยุ่นซินแนปส์',
      bpHippoDesc: 'ค้นหาแบบ Wave-2 Inhibitory PPR หลายระดับ ความนำเชิงเจตนา การทำนายลิงก์ CA3 ความยืดหยุ่นซินแนปส์แบบ Hebbian และความจำเชิงคาดการณ์ล่วงหน้า',
      bpHippoQueryPh: 'คำค้นหาหรือวลีสำหรับ Wave-2 PPR ความนำ หรือการทำนายลิงก์...',
      bpHippoFilePh: 'พาธไฟล์ปัจจุบัน (ไม่บังคับ สำหรับความจำเชิงคาดการณ์ล่วงหน้า)...',
      bpHippoAsofPh: 'เวลาอ้างอิง As-Of รูปแบบ RFC3339 (ไม่บังคับ เช่น 2026-12-01T00:00:00Z)',
      bpHippoWave2Btn: 'รัน Wave-2 PPR',
      bpHippoConductanceBtn: 'ค้นหาด้วยความนำ (Conductance)',
      bpHippoPredictBtn: 'ทำนายลิงก์ CA3',
      bpHippoPlasticityBtn: 'ตรวจความยืดหยุ่นซินแนปส์',
      bpHippoProspectiveBtn: 'เรียกคืนเชิงคาดการณ์ล่วงหน้า',

      // ฮีโร่สมอง AI มีชีวิตและโรงงานปัญญา PanyaForge
      'hero.badge_sub': 'ปัญญาฟอร์จ · โรงงานปัญญา',
      'hero.details_link': 'รายละเอียดการเก็บและเทรน',
      'hero.open_brain': 'เปิดสมองเต็มหน้า',
      'hero.pick_note': 'เลือกโน้ต',
      'hero.spin_pause': 'หยุดหมุน',
      'hero.spin_resume': 'หมุนต่อ',
      'hero.brain_reset': 'มุมเริ่มต้น',
      'hero.flow_keep': 'คุณหรือ AI เลือกเรื่องที่ควรจำ',
      'hero.flow_recall': 'AI ค้นความรู้กลับไปใช้ต่อ',

      // Phase 58: ระดับการใช้งาน UX โฟลว์เริ่มต้นด่วน และพรีเซ็ตแนะนำสำหรับมือใหม่
      'ux.easy': 'ง่าย',
      'ux.guided': 'มือใหม่',
      'ux.pro': 'โปร',
      'ux.unlock_pro': 'เปิดโหมดโปร (Data Factory, GraphRAG, เทรนโมเดล และดีพลอย)',
      'ux.pro_tools_btn': 'เครื่องมือโปร',
      'ux.more_tools_summary': 'เครื่องมือเพิ่มเติม — ดึงแชต, วิดีโอเป็นสกิล, โมเดล, เทรน และดีพลอย',
      'ux.more_tools_hint': 'สลับเป็นโหมดโปรเพื่อเปิดใช้งาน Data Factory, HuggingFace Hub, ไฟน์จูนโมเดล, ดีพลอย, GraphRAG และ HippoRAG v5',
      'ux.open_pro_btn': 'เปิดโหมดโปร',
      'update.btn_default': 'อัปเดต',
      'update.checking': 'กำลังตรวจสอบเวอร์ชันใหม่...',
      'update.updating': 'กำลังอัปเดต...',
      'update.restart_banner': 'อัปเดตเสร็จแล้ว — รีสตาร์ต PanyaForge เพื่อใช้งานเวอร์ชันใหม่',
      'qs.connect_title': 'เชื่อม AI (MCP)',
      'qs.connect_desc': 'ต่อ Claude, Codex, Gemini CLI หรือ Cursor ให้ใช้ความจำชุดเดียวกันทันที',
      'qs.connect_btn': 'เริ่มเชื่อมต่อ AI',
      'qs.auto_connect_btn': 'เชื่อม AI (1 คลิก)',
      'qs.setup_mcp_api_btn': 'ตั้งค่า MCP & API',
      'brain.mcp_install_all': 'เชื่อมต่อแอป AI ทั้งหมดในเครื่อง (1 คลิก)',
      'brain.mcp_test_btn': 'ทดสอบ MCP ตอนนี้',
      'brain.api_test_btn': 'ทดสอบ API /v1 ตอนนี้',
      'brain.mcp_cli_tip': 'กดปุ่มเดียวเชื่อม Claude, Codex, Gemini CLI, Cursor, Windsurf, Antigravity และ OpenCode อัตโนมัติ หรือตั้งค่าและทดสอบ OpenAI API ในหน้านี้ได้เลย ไม่ต้องแก้ไฟล์ JSON เอง',
      'brain.api_settings_title': 'ตั้งค่า API ในเครื่อง & เชื่อม LLM (ใช้ได้ทันที)',
      'brain.api_settings_lead': 'ใช้ PanyaForge เป็น OpenAI-compatible API (/v1/chat/completions, /v1/embeddings, /v1/models) พร้อมสมองความจำของคุณได้ทันที',
      'brain.api_upstream_url_lbl': 'Upstream LLM URL (เว้นว่าง = โหมดความจำล้วน หรือใส่ "auto" / Ollama / LM Studio / OpenAI)',
      'brain.api_upstream_model_lbl': 'ชื่อโมเดลปลายทาง (ไม่บังคับ)',
      'brain.api_default_model_lbl': 'โหมดสมองเริ่มต้น',
      'brain.api_key_lbl': 'Upstream API Key (ไม่บังคับ เก็บในเครื่องสิทธิ์ 0600)',
      'brain.api_allow_remote_lbl': 'อนุญาตส่งต่อไปยัง API ภายนอกผ่าน HTTPS (OpenAI / OpenRouter)',
      'brain.api_save_btn': 'บันทึกการตั้งค่า API',
      'brain.api_clear_key_btn': 'ลบ Key ที่บันทึกไว้',
      'brain.api_quick_token_btn': 'สร้าง API Key (1 คลิก)',
      'brain.api_snippets_summary': 'ดูตัวอย่างคำสั่ง API & CLI (curl / npx)',
      'qs.ask_title': 'ถามความจำ AI',
      'qs.ask_desc': 'ค้นหาทุกเรื่องที่เคยคุย โน้ต และกฎที่บันทึกไว้ด้วยภาษาธรรมดา',
      'qs.ask_ph': 'พิมพ์คำถาม เช่น กฎลูกค้า Birch หรือใช้ framework อะไร...',
      'qs.ask_btn': 'ถาม',
      'qs.remember_title': 'จดจำกฎสำคัญ',
      'qs.remember_desc': 'บอกครั้งเดียว AI ทุกค่ายที่เชื่อมไว้จะจำและทำตามทันที',
      'qs.remember_ph': 'เช่น ตอบเป็นภาษาไทยเสมอ และใช้ pnpm แทน npm...',
      'qs.remember_btn': 'บันทึก',
      'qs.sync_title': '4. ดึงแชตเก่า & โหลดโมเดล AI',
      'qs.sync_desc': 'รวมบทสนทนาเก่าจาก AI ในเครื่องเข้าสมอง หรือเลือกโหลดโมเดลฟรีมาใช้งาน',
      'qs.collect_btn': 'ดึงแชตเข้าสมอง',
      'qs.models_btn': 'เลือกโหลดโมเดล',
      'qs.video_title': '🎥 5. วิดีโอ / บทถอดความ → ทักษะ AI (Skill)',
      'qs.video_desc': 'แปลงวิดีโอในเครื่อง ลิงก์ YouTube หรือ SRT/บทถอดความ เป็นทักษะ AI ที่ตรวจสอบความปลอดภัยก่อนใช้งาน (ภาพเฟรมอยู่ในหน่วยความจำเท่านั้น)',
      'skill.route_default': 'เส้นทาง AI: MCP / Local AI ที่เชื่อมไว้ · Paxa (paxalabs/paxa-poopeyasr-50m + wayu-ai/wayu-paxa-ocr-zero)',
      'skill.url_lbl': 'ลิงก์วิดีโอ หรือ พาธไฟล์',
      'skill.url_ph': 'ลิงก์วิดีโอ (YouTube/Loom) หรือพาธไฟล์ในเครื่อง...',
      'skill.title_lbl': 'ชื่อทักษะแนะนำ (ไม่บังคับ)',
      'skill.title_ph': 'ตั้งชื่อทักษะ (ไม่บังคับ)...',
      'skill.provenance_lbl': 'แหล่งที่มา (Provenance)',
      'skill.prov_external': 'วิดีโอภายนอก (Lv.1 [ยังไม่ยืนยัน])',
      'skill.prov_sop': 'SOP ของฉัน (ยืนยันเอง Lv.2)',
      'skill.file_lbl': 'ไฟล์วิดีโอในเครื่อง (ไม่บังคับ, สุ่มภาพในเบราว์เซอร์)',
      'skill.transcript_lbl': 'บทถอดความ / SRT / WebVTT / โน้ตขั้นตอน',
      'skill.transcript_ph': 'วางบทถอดความ SRT, WebVTT หรือขั้นตอนการทำงาน...',
      'skill.allow_network_lbl': 'อนุญาตเชื่อมต่อเน็ต (ดึงคำบรรยาย YouTube / LLM ภายนอก)',
      'skill.extract_btn': 'สกัดร่างทักษะ (Lv.0)',
      'brain.skills_title': 'สตูดิโอทักษะวิวัฒนาการ & แปลงวิดีโอเป็น Skill',
      'brain.skills_subtitle': 'แปลงวิดีโอหรือบทถอดความเข้าเขตกักกัน Lv.0 ตรวจสอบธงความปลอดภัยก่อนอนุมัติ ติดตามผลใช้งานจริง และส่งออก SKILL.md โดยไม่เขียนไฟล์นอกคลัง',
      'brain.skills_refresh_drafts': 'รีเฟรชร่างทักษะ',
      'brain.skills_refresh_active': 'รีเฟรชทักษะที่ใช้งาน',
      'brain.skills_drafts_head': 'ร่างทักษะรออนุมัติ (Lv.0 กักกัน)',
      'brain.skills_active_head': 'ทักษะที่กำลังพัฒนา (Active Skills)',
      'hf.preset_thai': 'ภาษาไทยแนะนำ',
      'hf.preset_mac16': 'Mac 16GB รันลื่น',
      'hf.preset_rtx': 'การ์ดจอ RTX',
      'hf.preset_ocr': 'อ่านภาพ OCR / เสียง',
      'ft.recipe_thai': 'สูตรสำเร็จ: ผู้ช่วยภาษาไทยส่วนตัว',
      'ft.recipe_report': 'สูตรสำเร็จ: เขียนรายงานสไตล์เรา',
      'ft.recipe_rules': 'สูตรสำเร็จ: สอนกฎและเอกสารองค์กร',
      'deploy.auto_desc': 'ไม่แน่ใจว่าเครื่องคุณเหมาะกับ Engine ตัวไหน?',
      'deploy.auto_btn': 'ตรวจสเปกและแนะนำให้อัตโนมัติ',

      // v0.6 มาตรวัดสมองแบบสด & ระบบซ่อมแซมอัตโนมัติ
      telemetry_title: 'มาตรวัดสมองแบบสด & ระบบซ่อมแซมอัตโนมัติ',
      telemetry_subtitle: 'เกรดสุขภาพสมองแบบเรียลไทม์ อัตรา KV-Cache Hit คิวซ่อมความจำล้าสมัย (MemShift) และบันทึกทางตันที่ถูกพิสูจน์แล้ว',
      telemetry_btn_refresh: 'รีเฟรช',
      telemetry_btn_audit: 'ตรวจสุขภาพ (Dry-Run)',
      telemetry_btn_heal: 'รัน Self-Heal',
      telemetry_btn_repair: 'ซ่อมแซม',
      telemetry_btn_repairing: 'กำลังซ่อม…',
      telemetry_btn_working: 'กำลังดำเนินการ…',
      telemetry_metric_health: 'คะแนนสุขภาพ',
      telemetry_metric_kv: 'อัตรา KV-Cache Hit',
      telemetry_metric_stale: 'ความจำล้าสมัย',
      telemetry_metric_falsified: 'ทางตันที่พิสูจน์แล้ว',
      telemetry_stale_title: 'คิวซ่อมความจำล้าสมัย (MemShift)',
      telemetry_falsified_title: 'บันทึกทางตันที่ถูกพิสูจน์แล้ว',
      telemetry_memories_meta: 'ความจำที่ใช้งาน {active} / {total} รายการ',
      telemetry_kv_meta: '{sessions} เซสชัน · {tokens} โทเค็นพรีฟิกซ์',
      telemetry_issues_meta: 'ขัดแย้ง {contradictions} · ซ้ำ {duplicates} · หมดอายุ {expired}',
      telemetry_providers_online: 'ตัวฝังเวกเตอร์ในเครื่อง: {names}',
      telemetry_providers_none: 'ตัวฝังเวกเตอร์ในเครื่อง: ออฟไลน์',
      telemetry_stale_empty: 'ความจำอนุพันธ์ทั้งหมดสดใหม่และตรงกับต้นทางแล้ว',
      telemetry_falsified_empty: 'ยังไม่มีบันทึกทางตันที่ถูกพิสูจน์ว่าผิดพลาด',
      telemetry_upstream_label: 'บริบทต้นทางล่าสุด',
      telemetry_dependency_label: 'การอ้างอิง',
      telemetry_reason_label: 'เหตุผล',
      telemetry_scope_label: 'ขอบเขต',
      telemetry_heal_confirm: 'ยืนยันรัน Brain Self-Heal หรือไม่? ระบบจะบีบอัดความจำซ้ำ ลบรายการหมดอายุ และคอมไพล์ทักษะ',
      telemetry_audit_done: 'ผลตรวจ (Dry-Run) · เกรด {grade} ({score}/100) · ซ้ำ {dupes} · หมดอายุ {expired} · ทักษะ {skills}',
      telemetry_heal_done: 'ซ่อมแซมเสร็จสิ้น · เกรด {grade} ({score}/100) · บีบอัดซ้ำ {dupes} · ลบหมดอายุ {expired} · คอมไพล์ทักษะ {skills}',
      telemetry_heal_recommendations: 'คำแนะนำ',
      telemetry_repair_ok: 'ซ่อมแซมความจำล้าสมัยแล้ว: {title}',
      telemetry_repair_err: 'ซ่อมแซมความจำไม่สำเร็จ: {error}',
      telemetry_status_static: 'โหมดภาพนิ่ง — รันเซิร์ฟเวอร์ในเครื่อง (`panyaforge`) เพื่อดูมาตรวัดแบบสด',
      telemetry_status_auth: 'เซสชันแบบอ่านอย่างเดียวหรือสิทธิ์แขก (HTTP {status}) — ต้องได้รับสิทธิ์เพื่อใช้งานมาตรวัด',
      telemetry_status_offline: 'ไม่สามารถโหลดมาตรวัดได้ — เซิร์ฟเวอร์ออฟไลน์หรือไม่พร้อมใช้งาน',
      telemetry_status_error: 'โหลดมาตรวัดไม่สำเร็จ: {error}',
      telemetry_untitled: '(ความจำไม่มีชื่อ)',

      'footer.stored_in': 'จัดเก็บไว้ที่',
    },
  };

  function detectDefaultLang() {
    try {
      if (typeof localStorage !== 'undefined') {
        const saved = localStorage.getItem(STORAGE_KEY);
        if (saved === 'th' || saved === 'en') return saved;
      }
    } catch (_err) {
      // Ignore storage access errors in restricted/sandboxed contexts.
    }
    try {
      const navLang =
        (typeof navigator !== 'undefined' && (navigator.language || (navigator.languages && navigator.languages[0]))) ||
        '';
      if (String(navLang).toLowerCase().startsWith('th')) return 'th';
    } catch (_err) {
      // Fallback to English if navigator is unavailable.
    }
    return 'en';
  }

  let currentLang = detectDefaultLang();

  function getLang() {
    return currentLang;
  }

  function setLang(lang) {
    const normalized = String(lang || '').toLowerCase() === 'th' ? 'th' : 'en';
    currentLang = normalized;
    PF.lang = currentLang;
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem(STORAGE_KEY, currentLang);
      }
    } catch (_err) {
      // Ignore storage write failures (private mode / quota).
    }
    applyI18n();
    if (typeof window !== 'undefined' && typeof CustomEvent === 'function') {
      try {
        window.dispatchEvent(new CustomEvent('pf:langchange', { detail: { lang: currentLang } }));
      } catch (_err) {
        // Ignore if event dispatch is unavailable.
      }
    }
    return currentLang;
  }

  function toggleLang() {
    return setLang(currentLang === 'th' ? 'en' : 'th');
  }

  /**
   * Translate key using the active language, falling back to English, then fallback, then key.
   * Supports optional {placeholder} interpolation via vars (or if fallback is an object).
   */
  function t(key, fallback, vars) {
    const langTable = DICT[currentLang] || DICT.en;
    let template = langTable[key];
    if (template === undefined) template = DICT.en[key];
    if (template === undefined) {
      template = typeof fallback === 'string' ? fallback : String(key);
    }

    const params = vars && typeof vars === 'object' ? vars : fallback && typeof fallback === 'object' ? fallback : null;
    if (params) {
      return String(template).replace(/\{(\w+)\}/g, (match, name) =>
        Object.prototype.hasOwnProperty.call(params, name) ? String(params[name]) : match
      );
    }
    return String(template);
  }

  /**
   * Apply translations across the DOM (or a scoped container):
   * - [data-i18n]: updates textContent from DICT
   * - [data-i18n-placeholder]: updates input/textarea placeholder
   * - [data-i18n-title]: updates title tooltip
   * - [data-i18n-aria]: updates aria-label
   * - [data-en][data-th]: updates server-rendered bilingual spans/cards
   */
  function applyI18n(root) {
    if (typeof document === 'undefined') return;
    const scope = root && typeof root.querySelectorAll === 'function' ? root : document;

    if (document.documentElement) {
      document.documentElement.lang = currentLang;
    }

    scope.querySelectorAll('[data-i18n]').forEach((el) => {
      const key = el.getAttribute('data-i18n');
      if (key) el.textContent = t(key, el.textContent);
    });

    scope.querySelectorAll('[data-i18n-placeholder]').forEach((el) => {
      const key = el.getAttribute('data-i18n-placeholder');
      if (key && 'placeholder' in el) {
        el.placeholder = t(key, el.placeholder || '');
      }
    });

    scope.querySelectorAll('[data-i18n-title]').forEach((el) => {
      const key = el.getAttribute('data-i18n-title');
      if (key) el.title = t(key, el.title || '');
    });

    scope.querySelectorAll('[data-i18n-aria]').forEach((el) => {
      const key = el.getAttribute('data-i18n-aria');
      if (key) el.setAttribute('aria-label', t(key, el.getAttribute('aria-label') || ''));
    });

    scope.querySelectorAll('[data-en][data-th]').forEach((el) => {
      const val = currentLang === 'th' ? el.getAttribute('data-th') : el.getAttribute('data-en');
      if (val !== null) el.textContent = val;
    });

    scope.querySelectorAll('[data-hf-cat]').forEach((btn) => {
      if (btn.hasAttribute('data-i18n')) return;
      const cat = btn.getAttribute('data-hf-cat');
      if (cat) btn.textContent = t('hf_cat_' + cat, btn.textContent);
    });

    scope.querySelectorAll('[data-lang-btn]').forEach((btn) => {
      const btnLang = btn.getAttribute('data-lang-btn');
      const isActive = btnLang === currentLang;
      btn.classList.toggle('active', isActive);
      btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
    });
  }

  Object.assign(PF, {
    DICT,
    lang: currentLang,
    esc,
    fmtBytes,
    fmtDuration,
    toast,
    getBearerToken,
    setBearerToken,
    api,
    getLang,
    setLang,
    toggleLang,
    t,
    applyI18n,
  });

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', () => applyI18n());
    } else {
      applyI18n();
    }
  }
})(typeof window !== 'undefined' ? window : globalThis);
