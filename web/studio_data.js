/* PanyaForge Studio — Pre-Processing, Post-Processing & Eval Lab, and Data Explorer & Ingest */
(function () {
  'use strict';

  const PF = (window.PF = window.PF || {});

  const AGENT_META = {
    'claude-code': { label: 'Claude Code', color: '#d97757' },
    codex: { label: 'Codex', color: '#10a37f' },
    gemini: { label: 'Gemini CLI', color: '#4285f4' },
    antigravity: { label: 'Antigravity', color: '#7c5cff' },
    cursor: { label: 'Cursor', color: '#38bdf8' },
    windsurf: { label: 'Windsurf', color: '#14b8a6' },
    opencode: { label: 'OpenCode', color: '#f59e0b' },
    chatgpt: { label: 'ChatGPT', color: '#19c37d' },
    'claude-chat': { label: 'Claude Chat', color: '#cc6b49' },
    grok: { label: 'Grok', color: '#94a3b8' },
    cowork: { label: 'Cowork', color: '#ec4899' },
    ollama: { label: 'Ollama', color: '#a3e635' },
  };

  const LANG_LABELS = {
    th: { en: 'Thai (th)', th: 'ภาษาไทย (th)', color: '#f2c200' },
    en: { en: 'English (en)', th: 'ภาษาอังกฤษ (en)', color: '#3b82f6' },
    mixed: { en: 'Mixed TH+EN', th: 'ไทย+อังกฤษ (mixed)', color: '#33a88a' },
    code: { en: 'Code-Heavy', th: 'โค้ดเป็นหลัก (code)', color: '#a855f7' },
    other: { en: 'Other', th: 'อื่นๆ (other)', color: '#64748b' },
  };

  const TURN_KIND_META = {
    asked: { en: 'Asked / User Request (asked)', th: 'คำถาม / คำขอผู้ใช้ (asked)', color: '#3b82f6' },
    user_request: { en: 'User Request (user_request)', th: 'คำขอผู้ใช้ (user_request)', color: '#3b82f6' },
    steer: { en: 'Short Steer (steer)', th: 'สั่งปรับทิศทางสั้น (steer)', color: '#14b8a6' },
    short_steer: { en: 'Short Steer (short_steer)', th: 'สั่งปรับทิศทางสั้น (short_steer)', color: '#14b8a6' },
    correction: { en: 'Correction (correction)', th: 'แก้ไข / ทักท้วง (correction)', color: '#ef4444' },
    agent_brief: { en: 'Agent Brief (agent_brief)', th: 'สรุปงานเอเจนต์ (agent_brief)', color: '#a855f7' },
    agent_to_agent: { en: 'Agent-to-Agent (agent_to_agent)', th: 'เอเจนต์คุยกัน (agent_to_agent)', color: '#ec4899' },
    context_summary: { en: 'Context Summary (context_summary)', th: 'สรุปบริบท (context_summary)', color: '#f59e0b' },
    ocr_call: { en: 'OCR Call (ocr_call)', th: 'เรียกใช้ OCR (ocr_call)', color: '#10b981' },
    tool_noise: { en: 'Tool Noise (tool_noise)', th: 'สัญญาณรบกวนเครื่องมือ (tool_noise)', color: '#64748b' },
  };

  const CONTROL_TOKENS_ESC = [
    '&lt;|im_start|&gt;',
    '&lt;|im_end|&gt;',
    '&lt;|endoftext|&gt;',
    '&lt;bos&gt;',
    '&lt;eos&gt;',
    '&lt;start_of_turn&gt;',
    '&lt;end_of_turn&gt;',
    '&lt;|begin_of_text|&gt;',
    '&lt;|end_of_text|&gt;',
    '&lt;|start_header_id|&gt;',
    '&lt;|end_header_id|&gt;',
    '&lt;|eot_id|&gt;',
    '&lt;|eom_id|&gt;',
    '&lt;s&gt;',
    '&lt;/s&gt;',
    '[INST]',
    '[/INST]',
    '&lt;｜begin▁of▁sentence｜&gt;',
    '&lt;｜end▁of▁sentence｜&gt;',
    '&lt;｜User｜&gt;',
    '&lt;｜Assistant｜&gt;',
  ];

  const state = {
    initialized: false,
    preprocessReport: null,
    preprocessLoading: false,
    turnKinds: null,
    turnKindsLoading: false,
    postprocessReport: null,
    postprocessLoading: false,
    templatePreview: null,
    evalReport: null,
    searchQuery: '',
    searchHits: null,
    ingestResult: null, // { kind: 'import' | 'ocr' | 'asr', stats }
    attachments: null,
    attachmentsLoading: false,
    brainSyncBusy: false,
    flywheelLedger: null,
    flywheelLoading: false,
  };

  // --- Shared Helpers -------------------------------------------------------

  function esc(val) {
    if (typeof PF.esc === 'function') return PF.esc(val == null ? '' : String(val));
    return String(val == null ? '' : val)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function isThai() {
    if (typeof PF.getLang === 'function') return String(PF.getLang()).toLowerCase().startsWith('th');
    if (typeof PF.lang === 'string') return PF.lang.toLowerCase().startsWith('th');
    return String(document.documentElement.lang || '').toLowerCase().startsWith('th');
  }

  function tr(en, th) {
    return isThai() ? th : en;
  }

  function toast(msg, kind) {
    if (typeof PF.toast === 'function') {
      PF.toast(msg, kind || 'info');
    }
  }

  function isLiveMode() {
    if (typeof PF.liveMode === 'boolean') return PF.liveMode;
    if (typeof window.__PF_LIVE_MODE__ === 'boolean') return window.__PF_LIVE_MODE__;
    return true;
  }

  function guardLiveMode() {
    if (!isLiveMode()) {
      toast(
        tr(
          'Action unavailable in static preview mode. Start `panyaforge serve` first.',
          'ไม่สามารถสั่งทำงานในโหมดพรีวิวคงที่ได้ กรุณารัน `panyaforge serve` ก่อน'
        ),
        'warn'
      );
      return false;
    }
    return true;
  }

  async function api(url, opts) {
    if (typeof PF.api === 'function') {
      return PF.api(url, opts);
    }
    const init = Object.assign({}, opts || {});
    const headers = Object.assign({ Accept: 'application/json' }, init.headers || {});
    if (init.body && typeof init.body === 'object' && !(init.body instanceof FormData)) {
      headers['Content-Type'] = 'application/json';
      init.body = JSON.stringify(init.body);
    }
    init.headers = headers;
    const res = await fetch(url, init);
    const text = await res.text();
    let data = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch (_e) {
        data = { raw: text };
      }
    }
    if (!res.ok) {
      throw new Error((data && (data.error || data.message)) || 'HTTP ' + res.status);
    }
    return data;
  }

  function errMsg(err) {
    if (!err) return tr('Unknown error', 'เกิดข้อผิดพลาดที่ไม่ทราบสาเหตุ');
    if (typeof err === 'string') return err;
    return err.message || String(err);
  }

  function fmtInt(n) {
    const v = Number(n);
    if (!Number.isFinite(v)) return '0';
    return Math.round(v).toLocaleString();
  }

  function fmtPct(ratio, digits) {
    const v = Number(ratio);
    if (!Number.isFinite(v)) return '0.0%';
    return (v * 100).toFixed(digits === undefined ? 1 : digits) + '%';
  }

  function fmtNum(n, digits) {
    const v = Number(n);
    if (!Number.isFinite(v)) return '0';
    return v.toFixed(digits === undefined ? 2 : digits);
  }

  function fmtBytes(bytes) {
    const n = Number(bytes);
    if (!Number.isFinite(n) || n <= 0) return '0 B';
    if (n < 1024) return Math.round(n) + ' B';
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' KB';
    if (n < 1024 * 1024 * 1024) return (n / (1024 * 1024)).toFixed(2) + ' MB';
    return (n / (1024 * 1024 * 1024)).toFixed(2) + ' GB';
  }

  function fmtTime(iso) {
    if (!iso) return '';
    try {
      const d = new Date(iso);
      if (Number.isNaN(d.getTime())) return String(iso);
      return d.toLocaleString(isThai() ? 'th-TH' : undefined, {
        year: 'numeric',
        month: 'short',
        day: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
      });
    } catch (_e) {
      return String(iso);
    }
  }

  function readBool(id, fallback) {
    const el = document.getElementById(id);
    return el ? Boolean(el.checked) : Boolean(fallback);
  }

  function readInt(id, fallback, min) {
    const el = document.getElementById(id);
    if (!el) return fallback;
    const parsed = Number.parseInt(String(el.value).trim(), 10);
    if (!Number.isFinite(parsed)) return fallback;
    return min !== undefined ? Math.max(min, parsed) : parsed;
  }

  function readFloat(id, fallback, min, max) {
    const el = document.getElementById(id);
    if (!el) return fallback;
    const parsed = Number.parseFloat(String(el.value).trim());
    if (!Number.isFinite(parsed)) return fallback;
    let out = parsed;
    if (min !== undefined) out = Math.max(min, out);
    if (max !== undefined) out = Math.min(max, out);
    return out;
  }

  function readStr(id, fallback) {
    const el = document.getElementById(id);
    if (!el) return fallback;
    const v = String(el.value == null ? '' : el.value).trim();
    return v || fallback;
  }

  function setFieldValue(id, value) {
    const el = document.getElementById(id);
    if (!el) return;
    if (el.type === 'checkbox') {
      el.checked = Boolean(value);
    } else {
      el.value = String(value);
    }
    try {
      el.dispatchEvent(new Event('change', { bubbles: true }));
    } catch (_e) {
      // Ignore in restricted environments.
    }
  }

  function setBusy(btn, busy, busyLabel) {
    if (!btn) return;
    if (busy) {
      if (!btn.dataset.pfOrigText) {
        btn.dataset.pfOrigText = btn.textContent || '';
      }
      btn.disabled = true;
      btn.setAttribute('aria-busy', 'true');
      if (busyLabel) btn.textContent = busyLabel;
    } else {
      btn.disabled = false;
      btn.removeAttribute('aria-busy');
      if (btn.dataset.pfOrigText !== undefined) {
        btn.textContent = btn.dataset.pfOrigText;
        delete btn.dataset.pfOrigText;
      }
    }
  }

  function refreshOverviewSafe() {
    try {
      if (typeof PF.refreshOverview === 'function') {
        Promise.resolve(PF.refreshOverview()).catch(() => {});
      } else if (typeof PF.loadOverview === 'function') {
        Promise.resolve(PF.loadOverview()).catch(() => {});
      }
    } catch (_e) {
      // Ignore if overview refresh hook is not ready yet.
    }
    try {
      window.dispatchEvent(new CustomEvent('pf:overview-refresh'));
    } catch (_e) {
      // Ignore in restricted environments.
    }
  }

  function agentDisplay(source) {
    const key = String(source || '').trim().toLowerCase();
    const meta = AGENT_META[key];
    return meta || { label: source || 'unknown', color: 'var(--accent)' };
  }

  // --- Scoped Styles --------------------------------------------------------

  function injectScopedStyles() {
    if (document.getElementById('pf-studio-data-styles')) return;
    const style = document.createElement('style');
    style.id = 'pf-studio-data-styles';
    style.textContent = [
      '.pfd-stack{display:flex;flex-direction:column;gap:16px}',
      '.pfd-meta-row{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;font-size:13px;color:var(--dim)}',
      '.pfd-meta-row code{font-family:var(--font-mono);font-size:12px;background:var(--inline-code-bg);padding:2px 6px;border-radius:var(--radius-xs);word-break:break-all}',
      '.pfd-kpi-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(132px,1fr));gap:10px}',
      '.pfd-kpi{background:var(--card-alt);border:1px solid var(--line);border-radius:var(--radius-sm);padding:10px 12px}',
      '.pfd-kpi-label{font-size:12px;color:var(--dim);text-transform:uppercase;letter-spacing:.03em;margin-bottom:4px}',
      '.pfd-kpi-val{font-size:21px;font-weight:700;font-variant-numeric:tabular-nums;color:var(--ink);line-height:1.15}',
      '.pfd-kpi-sub{font-size:12px;color:var(--dim);margin-top:3px}',
      '.pfd-kpi-ok .pfd-kpi-val{color:var(--ok)}',
      '.pfd-kpi-warn .pfd-kpi-val{color:var(--warn)}',
      '.pfd-kpi-bad .pfd-kpi-val{color:var(--bad)}',
      '.pfd-subhead{font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;color:var(--dim);margin:0 0 8px}',
      '.pfd-funnel{display:flex;flex-direction:column;gap:8px;background:var(--card-alt);border:1px solid var(--line);border-radius:var(--radius-sm);padding:12px 14px}',
      '.pfd-funnel-row{display:grid;grid-template-columns:160px minmax(0,1fr) 110px;gap:10px;align-items:center;font-size:13.5px}',
      '.pfd-funnel-track{height:14px;background:var(--line);border-radius:var(--radius-xs);overflow:hidden;position:relative}',
      '.pfd-funnel-fill{height:100%;border-radius:var(--radius-xs);transition:width .25s ease}',
      '.pfd-funnel-num{text-align:right;font-variant-numeric:tabular-nums;font-weight:600;white-space:nowrap}',
      '.pfd-pills{display:flex;flex-wrap:wrap;gap:8px}',
      '.pfd-pill-count{font-variant-numeric:tabular-nums;font-weight:700;margin-left:4px}',
      '.pfd-two-col{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}',
      '.pfd-box{background:var(--card-alt);border:1px solid var(--line);border-radius:var(--radius-sm);padding:12px 14px}',
      '.pfd-bar-list{display:flex;flex-direction:column;gap:8px}',
      '.pfd-bar-item{display:grid;grid-template-columns:124px minmax(0,1fr) 88px;gap:8px;align-items:center;font-size:13px}',
      '.pfd-bar-track{height:10px;background:var(--line);border-radius:var(--radius-xs);overflow:hidden}',
      '.pfd-bar-fill{height:100%;border-radius:var(--radius-xs)}',
      '.pfd-split-bar{display:flex;height:14px;border-radius:var(--radius-xs);overflow:hidden;background:var(--line);margin-bottom:10px}',
      '.pfd-split-seg{height:100%}',
      '.pfd-split-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}',
      '.pfd-split-card{background:var(--card);border:1px solid var(--line);border-radius:var(--radius-xs);padding:8px 10px;text-align:center}',
      '.pfd-split-card strong{display:block;font-size:18px;font-variant-numeric:tabular-nums}',
      '.pfd-split-card span{font-size:12px;color:var(--dim)}',
      '.pfd-err-list{margin:6px 0 0;padding-left:18px;font-family:var(--font-mono);font-size:12.5px;color:var(--bad);display:flex;flex-direction:column;gap:4px}',
      '.pfd-tpl-status{display:block;padding:6px 10px;margin-bottom:10px;border-radius:var(--radius-xs);font-family:var(--font-body);font-size:13px;white-space:normal}',
      '.pfd-tpl-ok{background:var(--ok-soft);border:1px solid var(--ok);color:var(--ok)}',
      '.pfd-tpl-warn{background:var(--warn-soft);border:1px solid var(--warn);color:var(--warn)}',
      '.pfd-ctl-tok{display:inline-block;padding:0 4px;border-radius:2px;background:var(--hazard-soft);color:var(--hazard);font-weight:700}',
      '.pfd-delta{display:inline-flex;align-items:center;padding:2px 8px;border-radius:999px;font-size:12.5px;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap}',
      '.pfd-delta-good{background:var(--ok-soft);color:var(--ok);border:1px solid var(--ok)}',
      '.pfd-delta-bad{background:var(--bad-soft);color:var(--bad);border:1px solid var(--bad)}',
      '.pfd-delta-flat{background:var(--card-alt);color:var(--dim);border:1px solid var(--line)}',
      '.pfd-num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}',
      '.pfd-hit-list{display:flex;flex-direction:column;gap:10px;margin-top:10px}',
      '.pfd-hit{background:var(--card-alt);border:1px solid var(--line);border-left:4px solid var(--hit-c,var(--accent));border-radius:var(--radius-sm);padding:10px 14px}',
      '.pfd-hit-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;font-size:12.5px}',
      '.pfd-hit-meta{display:flex;flex-wrap:wrap;align-items:center;gap:6px}',
      '.pfd-agent-badge{display:inline-flex;align-items:center;gap:6px;padding:2px 8px;border-radius:999px;background:var(--card);border:1px solid var(--line);font-weight:700;font-size:12px;color:var(--ink)}',
      '.pfd-agent-dot{width:8px;height:8px;border-radius:50%;display:inline-block}',
      '.pfd-hit-snippet{margin:0;font-size:14px;line-height:1.55;color:var(--ink);overflow-wrap:anywhere}',
      '.pfd-hl{background:var(--hazard-soft);color:var(--ink);border-bottom:2px solid var(--hazard);padding:0 2px;border-radius:2px}',
      '.pfd-brain-shortcut{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;padding:10px 12px;background:var(--card-alt);border:1px solid var(--line);border-radius:var(--radius-sm)}',
      '.pfd-brain-shortcut-note{font-size:13px;color:var(--dim)}',
      '.pfd-inline-err{background:var(--bad-soft);border:1px solid var(--bad);color:var(--bad);border-radius:var(--radius-sm);padding:10px 12px;font-size:13.5px}',
      '.pfd-tk-row{display:grid;grid-template-columns:190px minmax(0,1fr) 112px;gap:10px;align-items:center;font-size:13px}',
      '.pfd-tk-label{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}',
      '.turn-kind-bar{height:12px;background:var(--line);border-radius:var(--radius-xs);overflow:hidden;position:relative}',
      '.turn-kind-bar-fill{height:100%;border-radius:var(--radius-xs);transition:width .25s ease}',
      '.pfd-att-list{display:flex;flex-direction:column;gap:8px;margin-top:8px}',
      '.pfd-att-item{background:var(--card-alt);border:1px solid var(--line);border-radius:var(--radius-sm);padding:10px 12px;display:flex;flex-direction:column;gap:6px}',
      '.pfd-att-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px}',
      '.pfd-att-name{font-weight:700;font-size:13.5px;color:var(--ink);word-break:break-word}',
      '.pfd-att-meta{display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-size:12px;color:var(--dim)}',
      '.pfd-att-path{font-family:var(--font-mono);font-size:12px;background:var(--inline-code-bg);padding:2px 6px;border-radius:var(--radius-xs);word-break:break-all;display:inline-block}',
      '.pfd-flywheel-badge{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:8px;padding:7px 11px;background:var(--card-alt);border:1px solid var(--line);border-radius:var(--radius-sm);font-size:12.5px;color:var(--dim)}',
      '.pfd-flywheel-badge[hidden]{display:none}',
      '.pfd-flywheel-badge code{font-family:var(--font-mono);font-size:11.5px;background:var(--inline-code-bg);padding:1px 5px;border-radius:var(--radius-xs)}',
      '@media (max-width:640px){.pfd-funnel-row,.pfd-tk-row{grid-template-columns:1fr}.pfd-bar-item{grid-template-columns:96px minmax(0,1fr) 72px}}',
    ].join('');
    document.head.appendChild(style);
  }

  // =========================================================================
  // TAB 3: PRE-PROCESSING STUDIO (#tab-preprocess)
  // =========================================================================

  const PREPROCESS_PRESETS = {
    thai: {
      btnId: 'btn-pp-preset-thai',
      nameEn: 'Thai Strict',
      nameTh: 'ไทยเข้มงวด (Thai Strict)',
      values: {
        'pp-normalize-thai': true,
        'pp-normalize-unicode': true,
        'pp-dedup-exact': true,
        'pp-dedup-near': true,
        'pp-near-threshold': '0.88',
        'pp-scrub-pii': true,
        'pp-redact-secrets': true,
        'pp-drop-refusals': true,
        'pp-min-quality': '0.35',
        'pp-lang-filter': 'th',
      },
    },
    balanced: {
      btnId: 'btn-pp-preset-balanced',
      nameEn: 'Balanced Default',
      nameTh: 'สมดุลมาตรฐาน (Balanced Default)',
      values: {
        'pp-normalize-thai': true,
        'pp-normalize-unicode': true,
        'pp-dedup-exact': true,
        'pp-dedup-near': true,
        'pp-strip-harness': true,
        'pp-redact-secrets': true,
        'pp-scrub-pii': true,
        'pp-drop-refusals': true,
        'pp-near-threshold': '0.90',
        'pp-min-quality': '0.25',
        'pp-lang-filter': 'all',
      },
    },
    fast: {
      btnId: 'btn-pp-preset-fast',
      nameEn: 'Fast Clean',
      nameTh: 'ทำความสะอาดเร็ว (Fast Clean)',
      values: {
        'pp-dedup-exact': true,
        'pp-dedup-near': false,
        'pp-min-quality': '0.15',
        'pp-lang-filter': 'all',
      },
    },
  };

  function applyPreprocessPreset(presetKey) {
    const preset = PREPROCESS_PRESETS[presetKey];
    if (!preset) return;
    const entries = Object.entries(preset.values);
    for (let i = 0; i < entries.length; i += 1) {
      setFieldValue(entries[i][0], entries[i][1]);
    }
    const presetKeys = Object.keys(PREPROCESS_PRESETS);
    for (let i = 0; i < presetKeys.length; i += 1) {
      const key = presetKeys[i];
      const btn = document.getElementById(PREPROCESS_PRESETS[key].btnId);
      if (btn) {
        const isActive = key === presetKey;
        btn.classList.toggle('is-active', isActive);
        btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
      }
    }
    toast(
      tr(
        'Applied preset: ' + preset.nameEn,
        'ใช้ชุดค่าล่วงหน้าแล้ว: ' + preset.nameTh
      ),
      'info'
    );
  }

  function collectPreprocessConfig() {
    return {
      dedup_exact: readBool('pp-dedup-exact', true),
      dedup_near: readBool('pp-dedup-near', true),
      near_threshold: readFloat('pp-near-threshold', 0.9, 0.5, 1.0),
      min_chars: readInt('pp-min-chars', 10, 0),
      max_chars: readInt('pp-max-chars', 32000, 1),
      min_quality_score: readFloat('pp-min-quality', 0.25, 0.0, 1.0),
      normalize_unicode: readBool('pp-normalize-unicode', true),
      normalize_thai: readBool('pp-normalize-thai', true),
      strip_harness: readBool('pp-strip-harness', true),
      redact_secrets: readBool('pp-redact-secrets', true),
      scrub_pii: readBool('pp-scrub-pii', true),
      drop_refusals: readBool('pp-drop-refusals', true),
      max_repetition_ratio: readFloat('pp-max-rep', 0.55, 0.0, 1.0),
      language_filter: readStr('pp-lang-filter', 'all'),
      chunk_max_tokens: readInt('pp-chunk-tokens', 0, 0),
      train_ratio: readFloat('pp-train-ratio', 0.85, 0.0, 1.0),
      val_ratio: readFloat('pp-val-ratio', 0.1, 0.0, 1.0),
      test_ratio: readFloat('pp-test-ratio', 0.05, 0.0, 1.0),
      seed: readInt('pp-seed', 42, 0),
    };
  }

  function renderPreprocessReport(report) {
    const panel = document.getElementById('preprocess-report-panel');
    if (!panel) return;

    if (!report || typeof report.input_records !== 'number') {
      panel.innerHTML =
        '<p class="empty-state">' +
        esc(
          tr(
            'No pre-processing report yet. Choose a preset or adjust settings above, then click "Run Pre-Processing Pipeline" to see retention funnel, redactions, language breakdown, and Train/Val/Test split counts.',
            'ยังไม่มีรายงานการเตรียมข้อมูล เลือกชุดค่าล่วงหน้าหรือปรับตั้งค่าด้านบน แล้วกด "รันเตรียมข้อมูล" เพื่อดูกราฟอัตราคงเหลือ การปิดบังความลับ สัดส่วนภาษา และจำนวน Train/Val/Test'
          )
        ) +
        '</p>';
      return;
    }

    const inputN = Math.max(0, Number(report.input_records) || 0);
    const outputN = Math.max(0, Number(report.output_records) || 0);
    const chunksN = Math.max(0, Number(report.chunks_created) || 0);

    const removals = [
      { key: 'removed_empty', label: tr('Empty', 'ว่างเปล่า'), count: Number(report.removed_empty) || 0 },
      { key: 'removed_harness', label: tr('Harness', 'ห่อหุ้มระบบ'), count: Number(report.removed_harness) || 0 },
      { key: 'removed_short', label: tr('Too Short', 'สั้นเกินไป'), count: Number(report.removed_short) || 0 },
      { key: 'removed_long', label: tr('Too Long', 'ยาวเกินไป'), count: Number(report.removed_long) || 0 },
      { key: 'removed_exact_dup', label: tr('Exact Dup', 'ซ้ำเป๊ะ'), count: Number(report.removed_exact_dup) || 0 },
      { key: 'removed_near_dup', label: tr('Near Dup', 'ซ้ำคล้าย'), count: Number(report.removed_near_dup) || 0 },
      { key: 'removed_low_quality', label: tr('Low Quality', 'คุณภาพต่ำ'), count: Number(report.removed_low_quality) || 0 },
      { key: 'removed_refusal', label: tr('Refusal', 'ปฏิเสธตอบ'), count: Number(report.removed_refusal) || 0 },
      { key: 'removed_lang', label: tr('Lang Filter', 'คัดกรองภาษา'), count: Number(report.removed_lang) || 0 },
    ];

    const removedTotal = removals.reduce((acc, item) => acc + item.count, 0);
    const retentionRatio = inputN > 0 ? Math.min(1, outputN / inputN) : 0;
    const removedRatio = inputN > 0 ? Math.min(1, removedTotal / inputN) : 0;
    const retentionCls = retentionRatio >= 0.6 ? 'pill-ok' : retentionRatio >= 0.25 ? 'pill-warn' : 'pill-bad';

    const funnelRows = [
      {
        label: tr('Raw Input Pairs', 'ข้อมูลดิบนำเข้า'),
        count: inputN,
        pct: inputN > 0 ? 100 : 0,
        color: 'var(--accent)',
        extra: '100%',
      },
      {
        label: tr('Filtered / Deduped', 'คัดออก / ลบซ้ำ'),
        count: removedTotal,
        pct: removedRatio * 100,
        color: 'var(--bad)',
        extra: fmtPct(removedRatio),
      },
      {
        label: tr('Clean Output Records', 'ข้อมูลสะอาดพร้อมเทรน'),
        count: outputN,
        pct: inputN > 0 ? Math.min(100, (outputN / inputN) * 100) : 0,
        color: 'var(--ok)',
        extra: fmtPct(inputN > 0 ? outputN / inputN : 0),
      },
    ];
    if (chunksN > 0) {
      funnelRows.push({
        label: tr('Chunks Created', 'ชิ้นส่วนหลังแบ่ง Chunk'),
        count: chunksN,
        pct: inputN > 0 ? Math.min(100, (chunksN / Math.max(inputN, outputN)) * 100) : 0,
        color: 'var(--hazard)',
        extra: '+' + fmtInt(chunksN),
      });
    }

    const funnelHtml = funnelRows
      .map(
        (row) =>
          '<div class="pfd-funnel-row">' +
          '<span>' + esc(row.label) + '</span>' +
          '<div class="pfd-funnel-track"><div class="pfd-funnel-fill" style="width:' +
          Math.max(row.count > 0 ? 2 : 0, Math.min(100, row.pct)).toFixed(1) +
          '%;background:' + esc(row.color) + '"></div></div>' +
          '<span class="pfd-funnel-num">' + esc(fmtInt(row.count)) + ' <small>(' + esc(row.extra) + ')</small></span>' +
          '</div>'
      )
      .join('');

    const removalPillsHtml = removals
      .map((item) => {
        const cls = item.count > 0 ? 'pill pill-warn' : 'pill pill-dim';
        return (
          '<span class="' + cls + '">' +
          esc(item.label) +
          '<span class="pfd-pill-count">' + esc(fmtInt(item.count)) + '</span>' +
          '</span>'
        );
      })
      .join('');

    // Language distribution bars
    const langCounts = report.lang_counts && typeof report.lang_counts === 'object' ? report.lang_counts : {};
    const langEntries = Object.entries(langCounts)
      .map(([code, cnt]) => [code, Number(cnt) || 0])
      .filter(([, cnt]) => cnt > 0)
      .sort((a, b) => b[1] - a[1]);
    const langTotal = langEntries.reduce((acc, [, cnt]) => acc + cnt, 0) || outputN || 1;

    const langBarsHtml = langEntries.length
      ? '<div class="pfd-bar-list">' +
        langEntries
          .map(([code, cnt]) => {
            const meta = LANG_LABELS[code] || { en: code, th: code, color: 'var(--accent)' };
            const pct = (cnt / langTotal) * 100;
            return (
              '<div class="pfd-bar-item">' +
              '<span>' + esc(isThai() ? meta.th : meta.en) + '</span>' +
              '<div class="pfd-bar-track"><div class="pfd-bar-fill" style="width:' +
              Math.max(2, Math.min(100, pct)).toFixed(1) +
              '%;background:' + esc(meta.color) + '"></div></div>' +
              '<span class="pfd-funnel-num">' + esc(fmtInt(cnt)) + ' (' + esc(pct.toFixed(0)) + '%)</span>' +
              '</div>'
            );
          })
          .join('') +
        '</div>'
      : '<p class="empty-state">' + esc(tr('No language breakdown available.', 'ยังไม่มีข้อมูลการกระจายภาษา')) + '</p>';

    // Train / Val / Test splits
    const splits = report.split_counts && typeof report.split_counts === 'object' ? report.split_counts : {};
    const trainN = Number(splits.train) || 0;
    const valN = Number(splits.val) || 0;
    const testN = Number(splits.test) || 0;
    const splitSum = trainN + valN + testN;
    const trainPct = splitSum > 0 ? (trainN / splitSum) * 100 : 0;
    const valPct = splitSum > 0 ? (valN / splitSum) * 100 : 0;
    const testPct = splitSum > 0 ? (testN / splitSum) * 100 : 0;

    const splitHtml =
      '<div class="pfd-split-bar" aria-label="Train/Val/Test split">' +
      '<div class="pfd-split-seg" style="width:' + trainPct.toFixed(1) + '%;background:var(--ok)" title="Train"></div>' +
      '<div class="pfd-split-seg" style="width:' + valPct.toFixed(1) + '%;background:var(--hazard)" title="Val"></div>' +
      '<div class="pfd-split-seg" style="width:' + testPct.toFixed(1) + '%;background:var(--accent)" title="Test"></div>' +
      '</div>' +
      '<div class="pfd-split-grid">' +
      '<div class="pfd-split-card"><strong>' + esc(fmtInt(trainN)) + '</strong><span>Train (' + esc(trainPct.toFixed(1)) + '%)</span></div>' +
      '<div class="pfd-split-card"><strong>' + esc(fmtInt(valN)) + '</strong><span>Val (' + esc(valPct.toFixed(1)) + '%)</span></div>' +
      '<div class="pfd-split-card"><strong>' + esc(fmtInt(testN)) + '</strong><span>Test (' + esc(testPct.toFixed(1)) + '%)</span></div>' +
      '</div>';

    panel.innerHTML =
      '<div class="pfd-stack">' +
      '<div class="pfd-meta-row">' +
      '<span class="pill ' + retentionCls + '">' +
      esc(tr('Retention', 'อัตราคงเหลือ')) + ': ' + esc(fmtPct(retentionRatio)) +
      ' (' + esc(fmtInt(outputN)) + ' / ' + esc(fmtInt(inputN)) + ')' +
      '</span>' +
      (report.created_at ? '<span>' + esc(fmtTime(report.created_at)) + '</span>' : '') +
      '</div>' +

      '<div>' +
      '<h4 class="pfd-subhead">' + esc(tr('Before / After Retention Funnel', 'กราฟอัตราคงเหลือ (ก่อน / หลังเตรียมข้อมูล)')) + '</h4>' +
      '<div class="pfd-funnel">' + funnelHtml + '</div>' +
      '</div>' +

      '<div class="pfd-kpi-row">' +
      '<div class="pfd-kpi pfd-kpi-ok"><div class="pfd-kpi-label">' + esc(tr('Avg Quality', 'คุณภาพเฉลี่ย')) + '</div><div class="pfd-kpi-val">' + esc(fmtNum(report.avg_quality, 3)) + '</div><div class="pfd-kpi-sub">' + esc(fmtPct(report.avg_quality)) + '</div></div>' +
      '<div class="pfd-kpi"><div class="pfd-kpi-label">' + esc(tr('Avg Est. Tokens', 'โทเค็นเฉลี่ย')) + '</div><div class="pfd-kpi-val">' + esc(fmtInt(report.avg_tokens)) + '</div><div class="pfd-kpi-sub">' + esc(tr('tokens / pair', 'โทเค็น / คู่สนทนา')) + '</div></div>' +
      '<div class="pfd-kpi pfd-kpi-warn"><div class="pfd-kpi-label">' + esc(tr('Secrets Redacted', 'ปิดบังความลับ/คีย์')) + '</div><div class="pfd-kpi-val">' + esc(fmtInt(report.secret_redactions)) + '</div><div class="pfd-kpi-sub">' + esc(tr('API keys & tokens', 'API keys และโทเค็น')) + '</div></div>' +
      '<div class="pfd-kpi pfd-kpi-warn"><div class="pfd-kpi-label">' + esc(tr('PII Scrubbed', 'ปิดบังข้อมูลส่วนบุคคล')) + '</div><div class="pfd-kpi-val">' + esc(fmtInt(report.pii_redactions)) + '</div><div class="pfd-kpi-sub">' + esc(tr('emails / phones / IDs', 'อีเมล / เบอร์ / เลขบัตร')) + '</div></div>' +
      '<div class="pfd-kpi"><div class="pfd-kpi-label">' + esc(tr('Thai Normalized', 'ปรับมาตรฐานภาษาไทย')) + '</div><div class="pfd-kpi-val">' + esc(fmtInt(report.thai_normalizations)) + '</div><div class="pfd-kpi-sub">' + esc(tr('Sara Am & tone fixes', 'แก้สระอำและวรรณยุกต์')) + '</div></div>' +
      '</div>' +

      '<div>' +
      '<h4 class="pfd-subhead">' + esc(tr('Removal Breakdown', 'รายละเอียดรายการที่คัดออก')) + '</h4>' +
      '<div class="pfd-pills">' + removalPillsHtml + '</div>' +
      '</div>' +

      '<div class="pfd-two-col">' +
      '<div class="pfd-box"><h4 class="pfd-subhead">' + esc(tr('Language Distribution', 'สัดส่วนภาษา')) + '</h4>' + langBarsHtml + '</div>' +
      '<div class="pfd-box"><h4 class="pfd-subhead">' + esc(tr('Train / Val / Test Splits', 'การแบ่งชุดข้อมูล Train / Val / Test')) + '</h4>' + splitHtml + '</div>' +
      '</div>' +

      (report.output_dir
        ? '<div class="pfd-meta-row"><span>' + esc(tr('Output directory:', 'โฟลเดอร์ปลายทาง:')) + ' <code>' + esc(report.output_dir) + '</code></span></div>'
        : '') +
      '</div>';
  }

  async function loadPreprocessReport(silent) {
    if (!isLiveMode() || state.preprocessLoading) return;
    state.preprocessLoading = true;
    try {
      const data = await api('/api/preprocess/report');
      if (data && data.report !== null && typeof data.input_records === 'number') {
        state.preprocessReport = data;
      } else {
        state.preprocessReport = null;
      }
      renderPreprocessReport(state.preprocessReport);
    } catch (err) {
      if (!silent) {
        toast(tr('Failed to load pre-processing report: ', 'โหลดรายงานเตรียมข้อมูลไม่สำเร็จ: ') + errMsg(err), 'error');
      }
    } finally {
      state.preprocessLoading = false;
    }
  }

  async function runPreprocess(evt) {
    if (evt && typeof evt.preventDefault === 'function') evt.preventDefault();
    if (!guardLiveMode()) return;

    const cfg = collectPreprocessConfig();
    if (cfg.train_ratio + cfg.val_ratio + cfg.test_ratio <= 0) {
      toast(tr('Split ratios must sum to a positive number.', 'ผลรวมสัดส่วน Train/Val/Test ต้องมากกว่า 0'), 'error');
      return;
    }

    const btn = document.getElementById('btn-run-preprocess');
    setBusy(btn, true, tr('Running Pre-Processing…', 'กำลังเตรียมข้อมูล…'));
    try {
      const report = await api('/api/preprocess', {
        method: 'POST',
        body: cfg,
      });
      state.preprocessReport = report;
      renderPreprocessReport(report);
      toast(
        tr(
          'Pre-processing complete: ' + fmtInt(report.output_records) + ' clean records ready.',
          'เตรียมข้อมูลเสร็จสมบูรณ์: พร้อมใช้งาน ' + fmtInt(report.output_records) + ' รายการ'
        ),
        'success'
      );
      refreshOverviewSafe();
    } catch (err) {
      toast(tr('Pre-processing failed: ', 'เตรียมข้อมูลไม่สำเร็จ: ') + errMsg(err), 'error');
    } finally {
      setBusy(btn, false);
    }
  }

  function renderTurnKinds(data) {
    const panel = document.getElementById('pp-turn-kinds-panel');
    if (!panel) return;

    if (!data || typeof data !== 'object') {
      panel.innerHTML =
        '<p class="empty-state">' +
        esc(
          tr(
            'Click "Analyze Turn Kinds" to inspect the bilingual user turn distribution across collected sessions.',
            'กดปุ่มวิเคราะห์ประเภทเทิร์นเพื่อดูสัดส่วนคำขอของผู้ใช้ (ไทย/อังกฤษ) จากเซสชันที่เก็บไว้'
          )
        ) +
        '</p>';
      return;
    }

    const byKindObj =
      (data.by_kind && typeof data.by_kind === 'object' && data.by_kind) ||
      (data.counts && typeof data.counts === 'object' && data.counts) ||
      {};
    const entries = Object.entries(byKindObj)
      .map(([kind, cnt]) => [String(kind), Math.max(0, Number(cnt) || 0)])
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));

    const sumFromEntries = entries.reduce((acc, [, cnt]) => acc + cnt, 0);
    const totalTurns = Math.max(
      0,
      Number(
        data.total_user_turns != null
          ? data.total_user_turns
          : data.total_turns != null
            ? data.total_turns
            : sumFromEntries
      ) || 0
    );
    const denom = totalTurns > 0 ? totalTurns : sumFromEntries;
    const correctionRatio = Number.isFinite(Number(data.correction_ratio))
      ? Math.max(0, Math.min(1, Number(data.correction_ratio)))
      : denom > 0
        ? (Number(byKindObj.correction) || 0) / denom
        : 0;
    const correctionCls =
      correctionRatio >= 0.35 ? 'pfd-kpi-bad' : correctionRatio >= 0.15 ? 'pfd-kpi-warn' : 'pfd-kpi-ok';

    const barsHtml = entries.length
      ? '<div class="pfd-bar-list">' +
        entries
          .map(([kind, cnt]) => {
            const meta = TURN_KIND_META[kind] || { en: kind, th: kind, color: 'var(--accent)' };
            const label = isThai() ? meta.th : meta.en;
            const pct = denom > 0 ? (cnt / denom) * 100 : 0;
            const widthPct = cnt > 0 ? Math.max(2, Math.min(100, pct)) : 0;
            return (
              '<div class="pfd-tk-row">' +
              '<span class="pfd-tk-label" title="' + esc(label) + '">' + esc(label) + '</span>' +
              '<div class="turn-kind-bar" role="progressbar" aria-label="' +
              esc(label) +
              '" aria-valuenow="' +
              esc(pct.toFixed(1)) +
              '" aria-valuemin="0" aria-valuemax="100">' +
              '<div class="turn-kind-bar-fill" style="width:' +
              esc(widthPct.toFixed(1)) +
              '%;background:' +
              esc(meta.color) +
              '"></div>' +
              '</div>' +
              '<span class="pfd-funnel-num">' +
              esc(fmtInt(cnt)) +
              ' <small>(' +
              esc(pct.toFixed(1)) +
              '%)</small></span>' +
              '</div>'
            );
          })
          .join('') +
        '</div>'
      : '<p class="empty-state">' +
        esc(tr('No turn classifications returned.', 'ไม่พบข้อมูลการจำแนกประเภทเทิร์น')) +
        '</p>';

    const emptyHint =
      totalTurns === 0
        ? '<p class="empty-state">' +
          esc(
            tr(
              '0 user turns found in local sessions. Collect or import sessions first to view turn kind analytics.',
              'ยังไม่พบข้อความผู้ใช้ในเซสชันบนเครื่อง กรุณาเก็บหรือนำเข้าเซสชันก่อนดูการวิเคราะห์ประเภทเทิร์น'
            )
          ) +
          '</p>'
        : '';

    panel.innerHTML =
      '<div class="pfd-stack">' +
      '<div class="pfd-kpi-row">' +
      '<div class="pfd-kpi"><div class="pfd-kpi-label">' +
      esc(tr('Total User Turns', 'จำนวนเทิร์นผู้ใช้ทั้งหมด')) +
      '</div><div class="pfd-kpi-val">' +
      esc(fmtInt(totalTurns)) +
      '</div></div>' +
      '<div class="pfd-kpi ' +
      correctionCls +
      '"><div class="pfd-kpi-label">' +
      esc(tr('Correction Ratio', 'สัดส่วนการแก้ไข/ทักท้วง')) +
      '</div><div class="pfd-kpi-val">' +
      esc(fmtPct(correctionRatio)) +
      '</div></div>' +
      '<div class="pfd-kpi"><div class="pfd-kpi-label">' +
      esc(tr('Turn Categories', 'จำนวนหมวดหมู่เทิร์น')) +
      '</div><div class="pfd-kpi-val">' +
      esc(fmtInt(entries.length)) +
      '</div></div>' +
      '</div>' +
      emptyHint +
      '<div class="pfd-box">' +
      '<h4 class="pfd-subhead">' +
      esc(tr('Bilingual Turn Kind Distribution', 'การกระจายตัวของประเภทเทิร์น (ไทย/อังกฤษ)')) +
      '</h4>' +
      barsHtml +
      '</div>' +
      '</div>';
  }

  async function loadTurnKindsAnalytics(evt) {
    if (evt && typeof evt.preventDefault === 'function') evt.preventDefault();
    if (!guardLiveMode()) return;
    if (state.turnKindsLoading) return;

    state.turnKindsLoading = true;
    const btn = document.getElementById('btn-pp-turn-kinds');
    setBusy(btn, true, tr('Analyzing…', 'กำลังวิเคราะห์…'));
    try {
      const data = await (typeof PF.api === 'function'
        ? PF.api('/api/preprocess/turn-kinds')
        : api('/api/preprocess/turn-kinds'));
      state.turnKinds = data;
      renderTurnKinds(data);
    } catch (err) {
      const msg =
        tr('Turn kind analysis failed: ', 'วิเคราะห์ประเภทเทิร์นไม่สำเร็จ: ') + errMsg(err);
      toast(msg, 'error');
      const panel = document.getElementById('pp-turn-kinds-panel');
      if (panel) panel.innerHTML = '<div class="pfd-inline-err">' + esc(msg) + '</div>';
    } finally {
      state.turnKindsLoading = false;
      setBusy(btn, false);
    }
  }

  // =========================================================================
  // TAB 5: POST-PROCESSING & EVAL LAB (#tab-postprocess)
  // =========================================================================

  function collectPostprocessPayload() {
    const rawPath = readStr('post-input-path', '');
    return {
      input_path: rawPath ? rawPath : null,
      config: {
        paradigm: readStr('post-paradigm', 'sft_chatml'),
        chat_template: readStr('post-template', 'chatml'),
        max_output_chars: readInt('post-max-chars', 24000, 1),
        balance_classes: readBool('post-balance', false),
        strip_trailing_artifacts: readBool('post-strip-artifacts', true),
        fix_code_fences: readBool('post-fix-fences', true),
        dedup_post_export: readBool('post-dedup', true),
        repair_invalid: readBool('post-repair', true),
      },
    };
  }

  function renderPostprocessReport(report) {
    const panel = document.getElementById('postprocess-report-panel');
    if (!panel) return;

    if (!report || typeof report.input_rows !== 'number') {
      panel.innerHTML =
        '<p class="empty-state">' +
        esc(
          tr(
            'Run dataset validation & auto-repair to inspect valid, repaired, dropped, and dedup counts.',
            'กดตรวจสอบและซ่อมแซมชุดข้อมูลเพื่อดูจำนวนรายการที่ผ่าน ซ่อมอัตโนมัติ คัดออก และลบซ้ำ'
          )
        ) +
        '</p>';
      return;
    }

    const errors = Array.isArray(report.errors_sample) ? report.errors_sample : [];
    const errorsHtml = errors.length
      ? '<details open><summary>' +
        esc(tr('Sample Validation Errors (' + errors.length + ')', 'ตัวอย่างข้อผิดพลาดที่พบ (' + errors.length + ')')) +
        '</summary><ul class="pfd-err-list">' +
        errors.map((e) => '<li>' + esc(e) + '</li>').join('') +
        '</ul></details>'
      : '<div class="pfd-pills"><span class="pill pill-ok">' +
        esc(tr('0 validation errors', 'ไม่พบข้อผิดพลาดโครงสร้าง (0 รายการ)')) +
        '</span></div>';

    panel.innerHTML =
      '<div class="pfd-stack">' +
      '<div class="pfd-meta-row">' +
      '<div class="pfd-pills">' +
      '<span class="pill pill-accent">' + esc(tr('Schema', 'รูปแบบ')) + ': ' + esc(report.format_checked || '-') + '</span>' +
      '<span class="pill pill-dim">' + esc(tr('Template', 'เทมเพลต')) + ': ' + esc(report.chat_template || '-') + '</span>' +
      '</div>' +
      (report.created_at ? '<span>' + esc(fmtTime(report.created_at)) + '</span>' : '') +
      '</div>' +

      '<div class="pfd-kpi-row">' +
      '<div class="pfd-kpi"><div class="pfd-kpi-label">' + esc(tr('Input Rows', 'แถวนำเข้า')) + '</div><div class="pfd-kpi-val">' + esc(fmtInt(report.input_rows)) + '</div></div>' +
      '<div class="pfd-kpi pfd-kpi-ok"><div class="pfd-kpi-label">' + esc(tr('Valid Rows', 'ผ่านมาตรฐาน')) + '</div><div class="pfd-kpi-val">' + esc(fmtInt(report.valid_rows)) + '</div></div>' +
      '<div class="pfd-kpi pfd-kpi-warn"><div class="pfd-kpi-label">' + esc(tr('Repaired', 'ซ่อมอัตโนมัติ')) + '</div><div class="pfd-kpi-val">' + esc(fmtInt(report.repaired_rows)) + '</div></div>' +
      '<div class="pfd-kpi pfd-kpi-bad"><div class="pfd-kpi-label">' + esc(tr('Dropped', 'คัดออก')) + '</div><div class="pfd-kpi-val">' + esc(fmtInt(report.dropped_rows)) + '</div></div>' +
      '<div class="pfd-kpi"><div class="pfd-kpi-label">' + esc(tr('Dedup Dropped', 'ลบซ้ำหลังส่งออก')) + '</div><div class="pfd-kpi-val">' + esc(fmtInt(report.dedup_dropped)) + '</div></div>' +
      '<div class="pfd-kpi"><div class="pfd-kpi-label">' + esc(tr('Char Length P50 / P95', 'ความยาวอักษร P50 / P95')) + '</div><div class="pfd-kpi-val">' + esc(fmtInt(report.length_p50)) + ' / ' + esc(fmtInt(report.length_p95)) + '</div><div class="pfd-kpi-sub">' + esc(tr('characters', 'ตัวอักษร')) + '</div></div>' +
      '</div>' +

      (report.output_path
        ? '<div class="pfd-meta-row"><span>' + esc(tr('Output file:', 'ไฟล์ผลลัพธ์:')) + ' <code>' + esc(report.output_path) + '</code></span></div>'
        : '') +

      errorsHtml +
      '</div>';
  }

  async function loadPostprocessReport(silent) {
    if (!isLiveMode() || state.postprocessLoading) return;
    state.postprocessLoading = true;
    try {
      const data = await api('/api/postprocess/report');
      if (data && data.report !== null && typeof data.input_rows === 'number') {
        state.postprocessReport = data;
      } else {
        state.postprocessReport = null;
      }
      renderPostprocessReport(state.postprocessReport);
    } catch (err) {
      if (!silent) {
        toast(tr('Failed to load post-processing report: ', 'โหลดรายงานหลังส่งออกไม่สำเร็จ: ') + errMsg(err), 'error');
      }
    } finally {
      state.postprocessLoading = false;
    }
  }

  // --- Flywheel Dataset Readiness Badge -------------------------------------

  function findReadyFlywheelCycle(entries) {
    if (!Array.isArray(entries)) return null;
    for (let i = 0; i < entries.length; i += 1) {
      const entry = entries[i];
      if (!entry || typeof entry !== 'object' || entry.dry_run) continue;
      const triplets = Math.max(0, Number(entry.triplets_mined) || 0);
      const dpoPairs = Math.max(0, Number(entry.dpo_pairs_mined) || 0);
      if (triplets > 0 || dpoPairs > 0) {
        return entry;
      }
    }
    return null;
  }

  function ensureFlywheelBadgeEl(target) {
    if (target != null) {
      const node = typeof target === 'string' ? document.getElementById(target) : target;
      if (!node || node.nodeType !== 1) return null;
      if (node.id === 'pf-data-flywheel-badge' || node.hasAttribute('data-pf-flywheel-badge')) {
        return node;
      }
      let child = node.querySelector('[data-pf-flywheel-badge]');
      if (!child) {
        child = document.createElement('div');
        child.className = 'pfd-flywheel-badge';
        child.setAttribute('data-pf-flywheel-badge', '1');
        child.setAttribute('role', 'status');
        child.setAttribute('aria-live', 'polite');
        child.hidden = true;
        node.appendChild(child);
      }
      return child;
    }

    const existing = document.getElementById('pf-data-flywheel-badge');
    if (existing) return existing;

    const host =
      document.querySelector('#tab-postprocess .section-head') ||
      document.getElementById('tab-postprocess') ||
      document.querySelector('#tab-preprocess .section-head');
    if (!host) return null;

    const el = document.createElement('div');
    el.id = 'pf-data-flywheel-badge';
    el.className = 'pfd-flywheel-badge';
    el.setAttribute('data-pf-flywheel-badge', '1');
    el.setAttribute('role', 'status');
    el.setAttribute('aria-live', 'polite');
    el.hidden = true;
    host.appendChild(el);
    return el;
  }

  function renderFlywheelBadge(entries, target) {
    const el = ensureFlywheelBadgeEl(target);
    if (!el) return null;

    const ready = findReadyFlywheelCycle(entries);
    if (!ready) {
      el.innerHTML = '';
      el.hidden = true;
      return null;
    }

    const escText = typeof PF.esc === 'function'
      ? (val) => PF.esc(val == null ? '' : String(val))
      : esc;

    const triplets = Math.max(0, Number(ready.triplets_mined) || 0);
    const dpoPairs = Math.max(0, Number(ready.dpo_pairs_mined) || 0);
    const sftSamples = Math.max(0, Number(ready.sft_samples_mined) || 0);
    const gatePassed = ready.regression_gate_passed !== false;
    const pillCls = gatePassed ? 'pill pill-ok' : 'pill pill-warn';
    const badgeTitle = gatePassed
      ? tr('Flywheel Datasets Ready', 'ชุดข้อมูล Flywheel พร้อมไฟน์จูน')
      : tr('Flywheel Mined (Gate Hold)', 'ขุดข้อมูล Flywheel แล้ว (รอผ่านเกณฑ์)');
    const statusNote = gatePassed
      ? tr('ready for fine-tuning', 'พร้อมสำหรับไฟน์จูน')
      : tr('mined datasets awaiting gate review', 'ขุดชุดข้อมูลแล้ว รอตรวจสอบเกณฑ์');

    const parts = [];
    if (triplets > 0) {
      parts.push(
        fmtInt(triplets) +
          ' ' +
          tr('hard-negative triplets', 'triplets เชิงลบยาก')
      );
    }
    if (dpoPairs > 0) {
      parts.push(fmtInt(dpoPairs) + ' ' + tr('DPO pairs', 'คู่ข้อมูล DPO'));
    }
    if (sftSamples > 0) {
      parts.push(fmtInt(sftSamples) + ' SFT');
    }

    const metaBits = [];
    if (ready.cycle_id) {
      metaBits.push('<code>' + escText(ready.cycle_id) + '</code>');
    }
    if (ready.namespace) {
      metaBits.push(
        '<span>' +
          escText(tr('ns:', 'เนมสเปซ:')) +
          ' <code>' +
          escText(ready.namespace) +
          '</code></span>'
      );
    }
    if (ready.timestamp) {
      metaBits.push('<span>' + escText(fmtTime(ready.timestamp)) + '</span>');
    }

    el.innerHTML =
      '<span class="' +
      escText(pillCls) +
      '">' +
      escText(badgeTitle) +
      '</span>' +
      '<span>' +
      escText(parts.join(' · ')) +
      ' — ' +
      escText(statusNote) +
      '</span>' +
      metaBits.join('');
    el.hidden = false;
    return ready;
  }

  async function refreshFlywheelBadge(target) {
    if (!isLiveMode()) {
      renderFlywheelBadge(null, target);
      return null;
    }
    if (state.flywheelLoading) {
      return findReadyFlywheelCycle(state.flywheelLedger);
    }
    state.flywheelLoading = true;
    try {
      const data = await api('/api/bridge/flywheel/ledger');
      const entries =
        data && Array.isArray(data.entries)
          ? data.entries
          : Array.isArray(data)
            ? data
            : [];
      state.flywheelLedger = entries;
      return renderFlywheelBadge(entries, target);
    } catch (_err) {
      state.flywheelLedger = null;
      renderFlywheelBadge(null, target);
      return null;
    } finally {
      state.flywheelLoading = false;
    }
  }

  async function runPostprocess() {
    if (!guardLiveMode()) return;
    const payload = collectPostprocessPayload();
    const btn = document.getElementById('btn-run-postprocess');
    setBusy(btn, true, tr('Validating & Repairing…', 'กำลังตรวจสอบและซ่อมแซม…'));
    try {
      const report = await api('/api/postprocess', {
        method: 'POST',
        body: payload,
      });
      state.postprocessReport = report;
      renderPostprocessReport(report);
      toast(
        tr(
          'Post-processing complete: ' + fmtInt(report.valid_rows) + ' valid rows (' + fmtInt(report.repaired_rows) + ' repaired).',
          'ตรวจสอบเสร็จสิ้น: ผ่าน ' + fmtInt(report.valid_rows) + ' แถว (ซ่อมอัตโนมัติ ' + fmtInt(report.repaired_rows) + ')'
        ),
        'success'
      );
      refreshOverviewSafe();
    } catch (err) {
      toast(tr('Post-processing failed: ', 'ตรวจสอบชุดข้อมูลไม่สำเร็จ: ') + errMsg(err), 'error');
    } finally {
      setBusy(btn, false);
    }
  }

  function highlightEscapedControlTokens(escapedText) {
    let out = escapedText;
    for (let i = 0; i < CONTROL_TOKENS_ESC.length; i += 1) {
      const tok = CONTROL_TOKENS_ESC[i];
      if (out.indexOf(tok) !== -1) {
        out = out.split(tok).join('<span class="pfd-ctl-tok">' + tok + '</span>');
      }
    }
    return out;
  }

  function renderTemplatePreview(res) {
    const out = document.getElementById('tpl-preview-output');
    if (!out) return;
    if (!res) {
      out.textContent = '';
      return;
    }

    const warnings = Array.isArray(res.warnings) ? res.warnings : [];
    const statusHtml = warnings.length
      ? '<span class="pfd-tpl-status pfd-tpl-warn"><strong>' +
        esc(tr('Compliance Warnings (' + warnings.length + '):', 'คำเตือนความสอดคล้องเทมเพลต (' + warnings.length + '):')) +
        '</strong> ' +
        warnings.map((w) => esc(w)).join(' · ') +
        '</span>'
      : '<span class="pfd-tpl-status pfd-tpl-ok">' +
        esc(tr('Template compliance OK (0 warnings) — ' + (res.template || ''), 'ตรวจสอบเทมเพลตผ่านสมบูรณ์ (0 คำเตือน) — ' + (res.template || ''))) +
        '</span>';

    const renderedEsc = highlightEscapedControlTokens(esc(res.rendered || ''));
    out.innerHTML = statusHtml + renderedEsc;
  }

  async function runPreviewTemplate() {
    if (!guardLiveMode()) return;
    const template = readStr('tpl-select', 'chatml');
    const userEl = document.getElementById('tpl-user-input');
    const asstEl = document.getElementById('tpl-assistant-input');
    const userContent = userEl ? String(userEl.value || '') : '';
    const assistantContent = asstEl ? String(asstEl.value || '') : '';

    const btn = document.getElementById('btn-preview-template');
    setBusy(btn, true, tr('Rendering…', 'กำลังสร้างพรีวิว…'));
    try {
      const res = await api('/api/postprocess/preview-template', {
        method: 'POST',
        body: {
          template,
          messages: [
            { role: 'user', content: userContent },
            { role: 'assistant', content: assistantContent },
          ],
        },
      });
      state.templatePreview = res;
      renderTemplatePreview(res);
    } catch (err) {
      toast(tr('Template preview failed: ', 'พรีวิวเทมเพลตไม่สำเร็จ: ') + errMsg(err), 'error');
    } finally {
      setBusy(btn, false);
    }
  }

  function formatDeltaBadge(baseVal, tunedVal, lowerIsBetter) {
    const diff = (Number(tunedVal) || 0) - (Number(baseVal) || 0);
    const eps = 1e-6;
    const pctStr = (diff > eps ? '+' : '') + (diff * 100).toFixed(1) + '%';
    if (Math.abs(diff) <= eps) {
      return '<span class="pfd-delta pfd-delta-flat">0.0%</span>';
    }
    const isGood = lowerIsBetter ? diff < 0 : diff > 0;
    const cls = isGood ? 'pfd-delta pfd-delta-good' : 'pfd-delta pfd-delta-bad';
    return '<span class="' + cls + '">' + esc(pctStr) + '</span>';
  }

  function renderEvalReport(report) {
    const panel = document.getElementById('eval-report-panel');
    if (!panel) return;
    if (!report || typeof report.total !== 'number') {
      panel.innerHTML =
        '<p class="empty-state">' +
        esc(
          tr(
            'No evaluation report yet. Paste or edit Base vs. Fine-Tuned JSON samples above and click "Run Base-vs-Tuned Eval" to compare Exact Match, Token F1, ROUGE-L, JSON validity, and Refusal Rate.',
            'ยังไม่มีรายงานประเมินผล วางหรือแก้ไขตัวอย่าง JSON ด้านบน แล้วกด "ประเมินผล Base เทียบ Tuned" เพื่อเปรียบเทียบ Exact Match, Token F1, ROUGE-L, ความถูกต้อง JSON และอัตราปฏิเสธตอบ'
          )
        ) +
        '</p>';
      return;
    }

    const metrics = [
      {
        name: tr('Exact Match', 'ตรงทุกตัวอักษร (Exact Match)'),
        base: report.exact_match_base,
        tuned: report.exact_match_tuned,
        lowerIsBetter: false,
      },
      {
        name: tr('Thai / EN Token F1', 'คะแนน F1 (ไทย/อังกฤษ)'),
        base: report.f1_base,
        tuned: report.f1_tuned,
        lowerIsBetter: false,
      },
      {
        name: tr('ROUGE-L', 'คะแนน ROUGE-L'),
        base: report.rouge_l_base,
        tuned: report.rouge_l_tuned,
        lowerIsBetter: false,
      },
      {
        name: tr('JSON Validity', 'ความถูกต้อง JSON'),
        base: report.json_valid_rate_base,
        tuned: report.json_valid_rate_tuned,
        lowerIsBetter: false,
      },
      {
        name: tr('Refusal Rate (lower is better)', 'อัตราปฏิเสธตอบ (ยิ่งต่ำยิ่งดี)'),
        base: report.refusal_rate_base,
        tuned: report.refusal_rate_tuned,
        lowerIsBetter: true,
      },
    ];

    const metricRowsHtml = metrics
      .map(
        (m) =>
          '<tr>' +
          '<td><strong>' + esc(m.name) + '</strong></td>' +
          '<td class="pfd-num">' + esc(fmtPct(m.base)) + '</td>' +
          '<td class="pfd-num"><strong>' + esc(fmtPct(m.tuned)) + '</strong></td>' +
          '<td class="pfd-num">' + formatDeltaBadge(m.base, m.tuned, m.lowerIsBetter) + '</td>' +
          '</tr>'
      )
      .join('');

    const diffs = Array.isArray(report.per_sample_diffs) ? report.per_sample_diffs : [];
    const improvedCount = diffs.filter((d) => Boolean(d.improved)).length;

    const diffsHtml = diffs.length
      ? '<div>' +
        '<h4 class="pfd-subhead">' +
        esc(tr('Per-Sample Diffs (' + improvedCount + ' / ' + diffs.length + ' improved)', 'เปรียบเทียบรายตัวอย่าง (ดีขึ้น ' + improvedCount + ' / ' + diffs.length + ')')) +
        '</h4>' +
        '<div class="table-wrap"><table><thead><tr>' +
        '<th>#</th>' +
        '<th>' + esc(tr('Prompt Preview', 'ตัวอย่างพรอมต์')) + '</th>' +
        '<th class="pfd-num">' + esc(tr('F1 (Base → Tuned)', 'F1 (เดิม → ใหม่)')) + '</th>' +
        '<th class="pfd-num">' + esc(tr('ROUGE-L (Base → Tuned)', 'ROUGE-L (เดิม → ใหม่)')) + '</th>' +
        '<th>' + esc(tr('Verdict', 'ผลลัพธ์')) + '</th>' +
        '</tr></thead><tbody>' +
        diffs
          .map((d, idx) => {
            const f1Delta = (Number(d.f1_tuned) || 0) - (Number(d.f1_base) || 0);
            const rougeDelta = (Number(d.rouge_l_tuned) || 0) - (Number(d.rouge_l_base) || 0);
            const verdict = d.improved
              ? '<span class="pill pill-ok">' + esc(tr('Improved', 'ดีขึ้น')) + '</span>'
              : f1Delta < -1e-6 || rougeDelta < -1e-6
              ? '<span class="pill pill-bad">' + esc(tr('Regressed', 'ลดลง')) + '</span>'
              : '<span class="pill pill-dim">' + esc(tr('Same', 'เท่าเดิม')) + '</span>';
            return (
              '<tr>' +
              '<td class="pfd-num">' + esc(String(idx + 1)) + '</td>' +
              '<td class="q">' + esc(d.prompt_preview || '') + '</td>' +
              '<td class="pfd-num">' + esc(fmtPct(d.f1_base)) + ' → <strong>' + esc(fmtPct(d.f1_tuned)) + '</strong> ' + formatDeltaBadge(d.f1_base, d.f1_tuned, false) + '</td>' +
              '<td class="pfd-num">' + esc(fmtPct(d.rouge_l_base)) + ' → <strong>' + esc(fmtPct(d.rouge_l_tuned)) + '</strong> ' + formatDeltaBadge(d.rouge_l_base, d.rouge_l_tuned, false) + '</td>' +
              '<td>' + verdict + '</td>' +
              '</tr>'
            );
          })
          .join('') +
        '</tbody></table></div></div>'
      : '';

    panel.innerHTML =
      '<div class="pfd-stack">' +
      '<div class="pfd-meta-row">' +
      '<span class="pill pill-accent">' +
      esc(tr('Evaluated ' + fmtInt(report.total) + ' samples', 'ประเมินทั้งหมด ' + fmtInt(report.total) + ' ตัวอย่าง')) +
      '</span>' +
      (report.created_at ? '<span>' + esc(fmtTime(report.created_at)) + '</span>' : '') +
      '</div>' +

      '<div class="table-wrap"><table><thead><tr>' +
      '<th>' + esc(tr('Metric', 'ตัวชี้วัด')) + '</th>' +
      '<th class="pfd-num">' + esc(tr('Base Model', 'โมเดลตั้งต้น (Base)')) + '</th>' +
      '<th class="pfd-num">' + esc(tr('Fine-Tuned', 'โมเดลที่ไฟน์จูน (Tuned)')) + '</th>' +
      '<th class="pfd-num">' + esc(tr('Delta (Δ)', 'ส่วนต่าง (Δ)')) + '</th>' +
      '</tr></thead><tbody>' +
      metricRowsHtml +
      '</tbody></table></div>' +

      diffsHtml +
      '</div>';
  }

  async function runEval() {
    if (!guardLiveMode()) return;

    const inputEl = document.getElementById('eval-samples-input');
    const panel = document.getElementById('eval-report-panel');
    const raw = inputEl ? String(inputEl.value || '').trim() : '';

    if (!raw) {
      const msg = tr('Please enter a JSON array of evaluation samples.', 'กรุณากรอกข้อมูล JSON Array ของตัวอย่างประเมินผล');
      toast(msg, 'error');
      if (panel) panel.innerHTML = '<div class="pfd-inline-err">' + esc(msg) + '</div>';
      return;
    }

    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (parseErr) {
      const msg = tr('Invalid JSON in evaluation samples: ', 'รูปแบบ JSON ไม่ถูกต้อง: ') + errMsg(parseErr);
      toast(msg, 'error');
      if (panel) panel.innerHTML = '<div class="pfd-inline-err">' + esc(msg) + '</div>';
      return;
    }

    if (!Array.isArray(parsed) || parsed.length === 0) {
      const msg = tr(
        'Evaluation input must be a non-empty JSON array of {prompt, reference, base_output, tuned_output} objects.',
        'ข้อมูลประเมินผลต้องเป็น JSON Array ที่มีอย่างน้อย 1 รายการ ({prompt, reference, base_output, tuned_output})'
      );
      toast(msg, 'error');
      if (panel) panel.innerHTML = '<div class="pfd-inline-err">' + esc(msg) + '</div>';
      return;
    }

    const samples = [];
    for (let i = 0; i < parsed.length; i += 1) {
      const item = parsed[i];
      if (!item || typeof item !== 'object' || Array.isArray(item)) {
        const msg = tr('Sample #' + (i + 1) + ' must be a JSON object.', 'ตัวอย่างที่ ' + (i + 1) + ' ต้องเป็น JSON Object');
        toast(msg, 'error');
        if (panel) panel.innerHTML = '<div class="pfd-inline-err">' + esc(msg) + '</div>';
        return;
      }
      samples.push({
        prompt: String(item.prompt == null ? '' : item.prompt),
        reference: String(item.reference == null ? '' : item.reference),
        base_output: String(item.base_output == null ? '' : item.base_output),
        tuned_output: String(item.tuned_output == null ? '' : item.tuned_output),
      });
    }

    const btn = document.getElementById('btn-run-eval');
    setBusy(btn, true, tr('Scoring Samples…', 'กำลังประเมินผล…'));
    try {
      const report = await api('/api/postprocess/eval', {
        method: 'POST',
        body: { samples },
      });
      state.evalReport = report;
      renderEvalReport(report);
      toast(
        tr(
          'Evaluation finished on ' + fmtInt(report.total) + ' samples.',
          'ประเมินผลเสร็จสิ้น ' + fmtInt(report.total) + ' ตัวอย่าง'
        ),
        'success'
      );
    } catch (err) {
      toast(tr('Evaluation failed: ', 'การประเมินผลไม่สำเร็จ: ') + errMsg(err), 'error');
    } finally {
      setBusy(btn, false);
    }
  }

  async function runGenerateModelCard() {
    if (!guardLiveMode()) return;

    const modelName = readStr('mc-name', '');
    const baseModel = readStr('mc-base', '');
    const paradigm = readStr('mc-paradigm', 'sft_chatml');
    const method = readStr('mc-method', 'qlora');

    if (!modelName || !baseModel) {
      toast(
        tr('Both Model Name and Base Model are required.', 'กรุณากรอกทั้งชื่อโมเดลและโมเดลตั้งต้น'),
        'error'
      );
      return;
    }

    const btn = document.getElementById('btn-gen-modelcard');
    setBusy(btn, true, tr('Generating…', 'กำลังสร้าง Model Card…'));
    try {
      const res = await api('/api/postprocess/model-card', {
        method: 'POST',
        body: {
          model_name: modelName,
          base_model: baseModel,
          paradigm,
          method,
        },
      });
      const outEl = document.getElementById('mc-output');
      const md = res && typeof res.markdown === 'string' ? res.markdown : '';
      if (outEl) {
        if ('value' in outEl) outEl.value = md;
        else outEl.textContent = md;
      }
      toast(tr('Model Card generated.', 'สร้าง HuggingFace Model Card เรียบร้อยแล้ว'), 'success');
    } catch (err) {
      toast(tr('Model Card generation failed: ', 'สร้าง Model Card ไม่สำเร็จ: ') + errMsg(err), 'error');
    } finally {
      setBusy(btn, false);
    }
  }

  async function copyModelCard() {
    const outEl = document.getElementById('mc-output');
    const text = outEl ? ('value' in outEl ? outEl.value : outEl.textContent || '') : '';
    if (!text.trim()) {
      toast(tr('Generate a Model Card first before copying.', 'กรุณาสร้าง Model Card ก่อนคัดลอก'), 'warn');
      return;
    }
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        await navigator.clipboard.writeText(text);
      } else if (outEl && typeof outEl.select === 'function') {
        outEl.focus();
        outEl.select();
        document.execCommand('copy');
      } else {
        throw new Error('Clipboard API unavailable');
      }
      toast(tr('Model Card copied to clipboard.', 'คัดลอก Model Card ไปยังคลิปบอร์ดแล้ว'), 'success');
    } catch (err) {
      toast(tr('Could not copy to clipboard: ', 'ไม่สามารถคัดลอกได้: ') + errMsg(err), 'error');
    }
  }

  // =========================================================================
  // TAB 7: DATA EXPLORER & INGEST (#tab-explore)
  // =========================================================================

  function highlightSnippetSafe(rawSnippet, rawQuery) {
    const text = String(rawSnippet == null ? '' : rawSnippet);
    const tokens = String(rawQuery || '')
      .trim()
      .split(/\s+/)
      .filter((tok) => tok.length >= 2)
      .slice(0, 8);
    if (!tokens.length || !text) return esc(text);

    const escapedTokens = tokens.map((tok) => tok.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    let re;
    try {
      re = new RegExp('(' + escapedTokens.join('|') + ')', 'gi');
    } catch (_e) {
      return esc(text);
    }

    const parts = text.split(re);
    let html = '';
    for (let i = 0; i < parts.length; i += 1) {
      const part = parts[i];
      if (!part) continue;
      if (i % 2 === 1) {
        html += '<mark class="pfd-hl">' + esc(part) + '</mark>';
      } else {
        html += esc(part);
      }
    }
    return html;
  }

  function renderSearchResults(query, hits) {
    const box = document.getElementById('exp-search-results');
    if (!box) return;

    if (!Array.isArray(hits)) {
      box.innerHTML =
        '<p class="empty-state">' +
        esc(tr('Enter keywords to search across your local PanyaForge archive.', 'พิมพ์คำค้นหาเพื่อค้นหาในคลังข้อมูล PanyaForge ทั้งหมดบนเครื่อง')) +
        '</p>';
      return;
    }

    if (hits.length === 0) {
      box.innerHTML =
        '<p class="empty-state">' +
        esc(tr('No matching records found for "' + query + '".', 'ไม่พบข้อความที่ตรงกับ "' + query + '"')) +
        '</p>';
      return;
    }

    const header =
      '<div class="pfd-meta-row">' +
      '<span class="pill pill-accent">' +
      esc(tr(fmtInt(hits.length) + ' matching records', 'พบ ' + fmtInt(hits.length) + ' รายการ')) +
      '</span>' +
      (query ? '<span>' + esc(tr('Query:', 'คำค้น:')) + ' <code>' + esc(query) + '</code></span>' : '') +
      '</div>';

    const listHtml = hits
      .map((hit) => {
        const agent = agentDisplay(hit.source);
        const role = String(hit.role || 'unknown');
        const roleCls =
          role === 'user' ? 'pill-accent' : role === 'assistant' ? 'pill-ok' : 'pill-dim';
        const scoreVal = Number(hit.score);
        const scoreStr = Number.isFinite(scoreVal) ? scoreVal.toFixed(1) : '0.0';
        return (
          '<article class="pfd-hit" style="--hit-c:' + esc(agent.color) + '">' +
          '<div class="pfd-hit-head">' +
          '<div class="pfd-hit-meta">' +
          '<span class="pfd-agent-badge"><span class="pfd-agent-dot" style="background:' + esc(agent.color) + '"></span>' + esc(agent.label) + '</span>' +
          '<span class="pill ' + roleCls + '">' + esc(role) + '</span>' +
          (hit.session ? '<code>' + esc(hit.session) + '</code>' : '') +
          '</div>' +
          '<div class="pfd-hit-meta">' +
          (hit.ts ? '<span>' + esc(fmtTime(hit.ts)) + '</span>' : '') +
          '<span class="pill pill-hf">' + esc(tr('Score', 'คะแนน')) + ': ' + esc(scoreStr) + '</span>' +
          '</div>' +
          '</div>' +
          '<p class="pfd-hit-snippet">' + highlightSnippetSafe(hit.snippet || '', query) + '</p>' +
          '</article>'
        );
      })
      .join('');

    box.innerHTML = header + '<div class="pfd-hit-list">' + listHtml + '</div>';
  }

  async function runExploreSearch() {
    if (!guardLiveMode()) return;

    const query = readStr('exp-search-input', '');
    const source = readStr('exp-source-filter', '');
    if (!query) {
      toast(tr('Enter a keyword to search.', 'กรุณาพิมพ์คำค้นหาก่อน'), 'warn');
      const inputEl = document.getElementById('exp-search-input');
      if (inputEl) inputEl.focus();
      return;
    }

    const params = new URLSearchParams();
    params.set('q', query);
    if (source) params.set('source', source);
    params.set('limit', '40');

    const btn = document.getElementById('btn-exp-search');
    setBusy(btn, true, tr('Searching…', 'กำลังค้นหา…'));
    try {
      const data = await api('/api/search?' + params.toString());
      const hits = data && Array.isArray(data.hits) ? data.hits : Array.isArray(data) ? data : [];
      state.searchQuery = query;
      state.searchHits = hits;
      renderSearchResults(query, hits);
    } catch (err) {
      toast(tr('Search failed: ', 'ค้นหาไม่สำเร็จ: ') + errMsg(err), 'error');
    } finally {
      setBusy(btn, false);
    }
  }

  function renderSyncBrainShortcutHtml() {
    const busy = Boolean(state.brainSyncBusy);
    const label = busy
      ? tr('Syncing to Second Brain…', 'กำลังซิงก์เข้า Second Brain…')
      : tr('Sync to Second Brain', 'ซิงก์เข้า Second Brain');
    return (
      '<div class="pfd-brain-shortcut">' +
      '<span class="pfd-brain-shortcut-note">' +
      esc(
        tr(
          'Index newly ingested data into Second Brain RAG & Knowledge Graph',
          'จัดดัชนีข้อมูลที่นำเข้าใหม่เข้าสู่ Second Brain RAG และกราฟความรู้'
        )
      ) +
      '</span>' +
      '<button type="button" class="btn btn-sm btn-accent" data-sync-brain-shortcut' +
      (busy ? ' disabled aria-busy="true"' : '') +
      '>' +
      esc(label) +
      '</button>' +
      '</div>'
    );
  }

  async function runSyncToSecondBrain(btn) {
    if (!guardLiveMode()) return;
    if (state.brainSyncBusy) return;

    state.brainSyncBusy = true;
    setBusy(btn, true, tr('Syncing to Second Brain…', 'กำลังซิงก์เข้า Second Brain…'));
    try {
      const resp = await api('/api/brain/ingest', {
        method: 'POST',
        body: {
          include_sessions: true,
          include_memories: true,
          include_ocr_asr: true,
          auto_index_rag: true,
          auto_build_graph: true,
        },
      });
      const report = (resp && resp.report) || {};
      const ragStats = (resp && resp.rag_stats) || null;
      const graphReport = (resp && resp.graph_report) || null;
      const chunksIndexed =
        ragStats && ragStats.chunks_indexed != null
          ? ragStats.chunks_indexed
          : report.chunks_total || 0;
      const entitiesIndexed =
        graphReport && graphReport.entities_count != null
          ? graphReport.entities_count
          : 0;

      toast(
        tr(
          'Synced to Second Brain: ' +
            fmtInt(chunksIndexed) +
            ' chunks & ' +
            fmtInt(entitiesIndexed) +
            ' entities indexed.',
          'ซิงก์เข้า Second Brain สำเร็จ: จัดดัชนี ' +
            fmtInt(chunksIndexed) +
            ' ชิ้นส่วนข้อความ และ ' +
            fmtInt(entitiesIndexed) +
            ' เอนทิตี'
        ),
        'success'
      );
      refreshOverviewSafe();
    } catch (err) {
      toast(
        tr('Second Brain sync failed: ', 'ซิงก์เข้า Second Brain ไม่สำเร็จ: ') + errMsg(err),
        'error'
      );
    } finally {
      state.brainSyncBusy = false;
      if (btn && btn.isConnected) {
        setBusy(btn, false);
      } else if (state.ingestResult) {
        renderIngestStatus(state.ingestResult);
      }
    }
  }

  function renderIngestStatus(result) {
    const panel = document.getElementById('exp-ingest-status');
    if (!panel) return;
    if (!result || !result.stats) {
      panel.innerHTML =
        '<p class="empty-state">' +
        esc(
          tr(
            'Paste a ChatGPT/Claude export file or OCR/ASR folder path above and click Import/Index to add data.',
            'วางพาธไฟล์ส่งออก ChatGPT/Claude หรือโฟลเดอร์ OCR/ASR ด้านบน แล้วกดนำเข้า/จัดทำดัชนีเพื่อเพิ่มข้อมูล'
          )
        ) +
        '</p>';
      return;
    }

    const stats = result.stats;
    if (result.kind === 'import') {
      panel.innerHTML =
        '<div class="pfd-stack">' +
        '<div class="pfd-meta-row">' +
        '<span class="pill pill-ok">' + esc(tr('Conversation Import Complete', 'นำเข้าบทสนทนาสำเร็จ')) + '</span>' +
        '<span class="pill pill-accent">' + esc(tr('Format', 'รูปแบบ')) + ': ' + esc(stats.format_detected || 'unknown') + '</span>' +
        '</div>' +
        '<div class="pfd-kpi-row">' +
        '<div class="pfd-kpi pfd-kpi-ok"><div class="pfd-kpi-label">' + esc(tr('Imported Conversations', 'นำเข้าสำเร็จ')) + '</div><div class="pfd-kpi-val">' + esc(fmtInt(stats.imported_conversations)) + '</div><div class="pfd-kpi-sub">' + esc(tr('of ' + fmtInt(stats.total_conversations) + ' total', 'จากทั้งหมด ' + fmtInt(stats.total_conversations))) + '</div></div>' +
        '<div class="pfd-kpi"><div class="pfd-kpi-label">' + esc(tr('Messages Written', 'ข้อความที่บันทึก')) + '</div><div class="pfd-kpi-val">' + esc(fmtInt(stats.messages_written)) + '</div></div>' +
        '</div>' +
        renderSyncBrainShortcutHtml() +
        '</div>';
      return;
    }

    const isOcr = result.kind === 'ocr';
    const title = isOcr
      ? tr('OCR Dataset Indexed', 'จัดทำดัชนีชุดข้อมูล OCR สำเร็จ')
      : tr('ASR Dataset Indexed', 'จัดทำดัชนีชุดข้อมูล ASR สำเร็จ');

    panel.innerHTML =
      '<div class="pfd-stack">' +
      '<div class="pfd-meta-row">' +
      '<span class="pill pill-ok">' + esc(title) + '</span>' +
      '<span class="pill pill-accent">' + esc(String(stats.kind || result.kind).toUpperCase()) + '</span>' +
      '</div>' +
      '<div class="pfd-kpi-row">' +
      '<div class="pfd-kpi pfd-kpi-ok"><div class="pfd-kpi-label">' + esc(tr('Total Indexed', 'จัดทำดัชนีทั้งหมด')) + '</div><div class="pfd-kpi-val">' + esc(fmtInt(stats.total_indexed)) + '</div></div>' +
      '<div class="pfd-kpi"><div class="pfd-kpi-label">Train</div><div class="pfd-kpi-val">' + esc(fmtInt(stats.train_count)) + '</div></div>' +
      '<div class="pfd-kpi"><div class="pfd-kpi-label">Val</div><div class="pfd-kpi-val">' + esc(fmtInt(stats.val_count)) + '</div></div>' +
      '<div class="pfd-kpi"><div class="pfd-kpi-label">Test</div><div class="pfd-kpi-val">' + esc(fmtInt(stats.test_count)) + '</div></div>' +
      '<div class="pfd-kpi pfd-kpi-warn"><div class="pfd-kpi-label">' + esc(tr('Missing Skipped', 'ข้ามไฟล์ที่หาย')) + '</div><div class="pfd-kpi-val">' + esc(fmtInt(stats.missing_skipped)) + '</div></div>' +
      '</div>' +
      (stats.output_path
        ? '<div class="pfd-meta-row"><span>' + esc(tr('Output manifest:', 'ไฟล์ผลลัพธ์:')) + ' <code>' + esc(stats.output_path) + '</code></span></div>'
        : '') +
      renderSyncBrainShortcutHtml() +
      '</div>';
  }

  async function runImportFile() {
    if (!guardLiveMode()) return;
    const filePath = readStr('exp-import-path', '');
    if (!filePath) {
      toast(tr('Enter a file path to import.', 'กรุณาระบุพาธไฟล์ที่ต้องการนำเข้า'), 'warn');
      return;
    }

    const btn = document.getElementById('btn-exp-import');
    setBusy(btn, true, tr('Importing…', 'กำลังนำเข้า…'));
    try {
      const stats = await api('/api/import', {
        method: 'POST',
        body: { path: filePath },
      });
      state.ingestResult = { kind: 'import', stats };
      renderIngestStatus(state.ingestResult);
      toast(
        tr(
          'Imported ' + fmtInt(stats.imported_conversations) + ' conversations (' + fmtInt(stats.messages_written) + ' messages).',
          'นำเข้าสำเร็จ ' + fmtInt(stats.imported_conversations) + ' บทสนทนา (' + fmtInt(stats.messages_written) + ' ข้อความ)'
        ),
        'success'
      );
      refreshOverviewSafe();
    } catch (err) {
      const msg = tr('Import failed: ', 'นำเข้าไฟล์ไม่สำเร็จ: ') + errMsg(err);
      toast(msg, 'error');
      const panel = document.getElementById('exp-ingest-status');
      if (panel) panel.innerHTML = '<div class="pfd-inline-err">' + esc(msg) + '</div>';
    } finally {
      setBusy(btn, false);
    }
  }

  async function runIndexMedia(kind) {
    if (!guardLiveMode()) return;
    const isOcr = kind === 'ocr';
    const inputId = isOcr ? 'exp-ocr-path' : 'exp-asr-path';
    const btnId = isOcr ? 'btn-exp-ocr' : 'btn-exp-asr';
    const endpoint = isOcr ? '/api/ocr' : '/api/asr';

    const folder = readStr(inputId, '');
    if (!folder) {
      toast(
        isOcr
          ? tr('Enter an OCR dataset folder path.', 'กรุณาระบุโฟลเดอร์ชุดข้อมูล OCR')
          : tr('Enter an ASR audio folder path.', 'กรุณาระบุโฟลเดอร์ชุดข้อมูลเสียง ASR'),
        'warn'
      );
      return;
    }

    const btn = document.getElementById(btnId);
    setBusy(btn, true, tr('Indexing…', 'กำลังจัดทำดัชนี…'));
    try {
      const stats = await api(endpoint, {
        method: 'POST',
        body: { folder },
      });
      state.ingestResult = { kind, stats };
      renderIngestStatus(state.ingestResult);
      toast(
        tr(
          'Indexed ' + fmtInt(stats.total_indexed) + ' ' + kind.toUpperCase() + ' records.',
          'จัดทำดัชนี ' + kind.toUpperCase() + ' สำเร็จ ' + fmtInt(stats.total_indexed) + ' รายการ'
        ),
        'success'
      );
      refreshOverviewSafe();
    } catch (err) {
      const msg = tr(kind.toUpperCase() + ' indexing failed: ', 'จัดทำดัชนี ' + kind.toUpperCase() + ' ไม่สำเร็จ: ') + errMsg(err);
      toast(msg, 'error');
      const panel = document.getElementById('exp-ingest-status');
      if (panel) panel.innerHTML = '<div class="pfd-inline-err">' + esc(msg) + '</div>';
    } finally {
      setBusy(btn, false);
    }
  }

  function renderMediaAttachments(list) {
    const box = document.getElementById('media-attachments-list');
    if (!box) return;

    const attachments = Array.isArray(list) ? list : [];
    if (attachments.length === 0) {
      box.innerHTML =
        '<p class="empty-state">' +
        esc(
          tr(
            'No captured attachments yet. Paste a local image, document, or audio file path above to save it in the vault.',
            'ยังไม่มีไฟล์แนบที่บันทึกไว้ วางพาธไฟล์ภาพ เอกสาร หรือเสียงด้านบนเพื่อเก็บเข้าคลัง'
          )
        ) +
        '</p>';
      return;
    }

    const header =
      '<div class="pfd-meta-row">' +
      '<span class="pill pill-accent">' +
      esc(
        tr(
          fmtInt(attachments.length) + ' captured attachments',
          'ไฟล์แนบที่บันทึกไว้ ' + fmtInt(attachments.length) + ' รายการ'
        )
      ) +
      '</span>' +
      '</div>';

    const itemsHtml = attachments
      .map((att) => {
        const filename = String((att && (att.filename || att.id)) || 'attachment');
        const mime = String((att && att.mime_type) || '');
        const ext = String((att && att.extension) || '');
        const sizeStr = fmtBytes(att && att.size_bytes);
        const shaFull = String((att && att.sha256) || '').trim();
        const shaPrefix = shaFull ? shaFull.slice(0, 12) : '—';
        const storedPath = String((att && att.stored_path) || '');
        const capturedAt = att && att.captured_at ? fmtTime(att.captured_at) : '';
        const sourceSession = String((att && att.source_session) || '').trim();

        return (
          '<article class="pfd-att-item">' +
          '<div class="pfd-att-head">' +
          '<span class="pfd-att-name">' + esc(filename) + '</span>' +
          '<div class="pfd-att-meta">' +
          (mime ? '<span class="pill pill-accent">' + esc(mime) + '</span>' : '') +
          (ext ? '<span class="pill pill-dim">.' + esc(ext) + '</span>' : '') +
          '<span class="pill pill-ok">' + esc(sizeStr) + '</span>' +
          '</div>' +
          '</div>' +
          '<div class="pfd-att-meta">' +
          '<span>' +
          esc(tr('SHA-256:', 'แฮช SHA-256:')) +
          ' <code title="' + esc(shaFull) + '">' + esc(shaPrefix) + '</code></span>' +
          (sourceSession
            ? '<span>' + esc(tr('Session:', 'เซสชัน:')) + ' <code>' + esc(sourceSession) + '</code></span>'
            : '') +
          (capturedAt ? '<span>' + esc(capturedAt) + '</span>' : '') +
          '</div>' +
          (storedPath
            ? '<div class="pfd-att-meta"><span>' +
              esc(tr('Captured path:', 'พาธที่บันทึก:')) +
              '</span> <code class="pfd-att-path">' + esc(storedPath) + '</code></div>'
            : '') +
          '</article>'
        );
      })
      .join('');

    box.innerHTML = header + '<div class="pfd-att-list">' + itemsHtml + '</div>';
  }

  async function loadMediaAttachments(silent) {
    if (!isLiveMode()) return;
    if (silent && state.attachmentsLoading) return;
    state.attachmentsLoading = true;
    try {
      const data = await (typeof PF.api === 'function'
        ? PF.api('/api/media/attachments')
        : api('/api/media/attachments'));
      const list =
        data && Array.isArray(data.attachments)
          ? data.attachments
          : Array.isArray(data)
            ? data
            : [];
      state.attachments = list;
      renderMediaAttachments(list);
    } catch (err) {
      if (!silent) {
        const msg =
          tr('Failed to load attachments: ', 'โหลดรายการไฟล์แนบไม่สำเร็จ: ') + errMsg(err);
        toast(msg, 'error');
        const box = document.getElementById('media-attachments-list');
        if (box) box.innerHTML = '<div class="pfd-inline-err">' + esc(msg) + '</div>';
      }
    } finally {
      state.attachmentsLoading = false;
    }
  }

  async function captureMediaAttachment(evt) {
    if (evt && typeof evt.preventDefault === 'function') evt.preventDefault();
    if (!guardLiveMode()) return;

    const inputEl = document.getElementById('media-attach-path');
    const sourceFile = inputEl ? String(inputEl.value == null ? '' : inputEl.value).trim() : '';
    if (!sourceFile) {
      toast(
        tr('Enter a local file path to capture.', 'กรุณาระบุพาธไฟล์บนเครื่องที่ต้องการบันทึก'),
        'error'
      );
      if (inputEl) inputEl.focus();
      return;
    }

    const btn = document.getElementById('btn-media-attach-capture');
    setBusy(btn, true, tr('Capturing…', 'กำลังบันทึก…'));
    try {
      const opts = {
        method: 'POST',
        body: { source_file: sourceFile },
      };
      const record = await (typeof PF.api === 'function'
        ? PF.api('/api/media/attachments', opts)
        : api('/api/media/attachments', opts));
      const capturedName = (record && record.filename) || sourceFile;
      toast(
        tr(
          'Captured attachment: ' + capturedName,
          'บันทึกไฟล์แนบเข้าคลังสำเร็จ: ' + capturedName
        ),
        'success'
      );
      if (inputEl) inputEl.value = '';
      await loadMediaAttachments(false);
    } catch (err) {
      toast(
        tr('Failed to capture attachment: ', 'บันทึกไฟล์แนบไม่สำเร็จ: ') + errMsg(err),
        'error'
      );
    } finally {
      setBusy(btn, false);
    }
  }

  // --- Tab Activation & Event Wiring ----------------------------------------

  function ensureFriendlyEmptyStates(tabId) {
    if (tabId === 'tab-preprocess') {
      const ppPanel = document.getElementById('preprocess-report-panel');
      if (ppPanel && !state.preprocessReport && (!ppPanel.textContent.trim() || ppPanel.querySelector('.empty-state'))) {
        renderPreprocessReport(null);
      }
      const tkPanel = document.getElementById('pp-turn-kinds-panel');
      if (tkPanel && !state.turnKinds && (!tkPanel.textContent.trim() || tkPanel.querySelector('.empty-state'))) {
        renderTurnKinds(null);
      }
    } else if (tabId === 'tab-explore') {
      const searchBox = document.getElementById('exp-search-results');
      if (searchBox && state.searchHits === null && (!searchBox.textContent.trim() || searchBox.querySelector('.empty-state'))) {
        renderSearchResults('', null);
      }
      const ingestPanel = document.getElementById('exp-ingest-status');
      if (ingestPanel && !state.ingestResult && (!ingestPanel.textContent.trim() || ingestPanel.querySelector('.empty-state'))) {
        renderIngestStatus(null);
      }
      const attBox = document.getElementById('media-attachments-list');
      if (attBox && state.attachments === null && (!attBox.textContent.trim() || attBox.querySelector('.empty-state'))) {
        renderMediaAttachments([]);
      }
    }
  }

  function onTabOpened(tabId) {
    if (tabId === 'tab-preprocess') {
      ensureFriendlyEmptyStates('tab-preprocess');
      loadPreprocessReport(true);
    } else if (tabId === 'tab-postprocess') {
      const evalPanel = document.getElementById('eval-report-panel');
      if (!state.evalReport && (!evalPanel || !evalPanel.querySelector('.pfd-inline-err'))) {
        renderEvalReport(null);
      }
      loadPostprocessReport(true);
      refreshFlywheelBadge();
    } else if (tabId === 'tab-explore') {
      ensureFriendlyEmptyStates('tab-explore');
      loadMediaAttachments(true);
    }
  }

  function wireDomEvents() {
    // Tab 3: Pre-Processing
    const ppForm = document.getElementById('preprocess-form');
    if (ppForm) {
      ppForm.addEventListener('submit', runPreprocess);
    }
    const ppBtn = document.getElementById('btn-run-preprocess');
    if (ppBtn) {
      ppBtn.addEventListener('click', runPreprocess);
    }
    const ppTurnKindsBtn = document.getElementById('btn-pp-turn-kinds');
    if (ppTurnKindsBtn) {
      ppTurnKindsBtn.addEventListener('click', loadTurnKindsAnalytics);
    }
    Object.keys(PREPROCESS_PRESETS).forEach((presetKey) => {
      const presetBtn = document.getElementById(PREPROCESS_PRESETS[presetKey].btnId);
      if (presetBtn) {
        presetBtn.addEventListener('click', (evt) => {
          if (evt && typeof evt.preventDefault === 'function') evt.preventDefault();
          applyPreprocessPreset(presetKey);
        });
      }
    });

    // Tab 5: Post-Processing & Eval Lab
    const postBtn = document.getElementById('btn-run-postprocess');
    if (postBtn) {
      postBtn.addEventListener('click', runPostprocess);
    }
    const tplBtn = document.getElementById('btn-preview-template');
    if (tplBtn) {
      tplBtn.addEventListener('click', runPreviewTemplate);
    }
    const evalBtn = document.getElementById('btn-run-eval');
    if (evalBtn) {
      evalBtn.addEventListener('click', runEval);
    }
    const mcBtn = document.getElementById('btn-gen-modelcard');
    if (mcBtn) {
      mcBtn.addEventListener('click', runGenerateModelCard);
    }
    const mcCopyBtn = document.getElementById('btn-copy-modelcard');
    if (mcCopyBtn) {
      mcCopyBtn.addEventListener('click', copyModelCard);
    }

    // Tab 7: Explorer & Ingest
    const expSearchBtn = document.getElementById('btn-exp-search');
    if (expSearchBtn) {
      expSearchBtn.addEventListener('click', runExploreSearch);
    }
    const expSearchInput = document.getElementById('exp-search-input');
    if (expSearchInput) {
      expSearchInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          runExploreSearch();
        }
      });
    }
    const expSourceFilter = document.getElementById('exp-source-filter');
    if (expSourceFilter) {
      expSourceFilter.addEventListener('change', () => {
        if (readStr('exp-search-input', '')) {
          runExploreSearch();
        }
      });
    }

    const expImportBtn = document.getElementById('btn-exp-import');
    if (expImportBtn) {
      expImportBtn.addEventListener('click', runImportFile);
    }
    const expImportInput = document.getElementById('exp-import-path');
    if (expImportInput) {
      expImportInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          runImportFile();
        }
      });
    }

    const expOcrBtn = document.getElementById('btn-exp-ocr');
    if (expOcrBtn) {
      expOcrBtn.addEventListener('click', () => runIndexMedia('ocr'));
    }
    const expOcrInput = document.getElementById('exp-ocr-path');
    if (expOcrInput) {
      expOcrInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          runIndexMedia('ocr');
        }
      });
    }

    const expAsrBtn = document.getElementById('btn-exp-asr');
    if (expAsrBtn) {
      expAsrBtn.addEventListener('click', () => runIndexMedia('asr'));
    }
    const expAsrInput = document.getElementById('exp-asr-path');
    if (expAsrInput) {
      expAsrInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          runIndexMedia('asr');
        }
      });
    }

    const mediaAttachBtn = document.getElementById('btn-media-attach-capture');
    if (mediaAttachBtn) {
      mediaAttachBtn.addEventListener('click', captureMediaAttachment);
    }
    const mediaAttachInput = document.getElementById('media-attach-path');
    if (mediaAttachInput) {
      mediaAttachInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          captureMediaAttachment();
        }
      });
    }

    const expIngestStatus = document.getElementById('exp-ingest-status');
    if (expIngestStatus) {
      expIngestStatus.addEventListener('click', (evt) => {
        const target = evt && evt.target;
        const btn =
          target && typeof target.closest === 'function'
            ? target.closest('[data-sync-brain-shortcut]')
            : null;
        if (!btn) return;
        evt.preventDefault();
        runSyncToSecondBrain(btn);
      });
    }

    // Tab open triggers (click + custom events + PF.onTab if available)
    const tabPreBtn = document.getElementById('tab-btn-preprocess');
    if (tabPreBtn) tabPreBtn.addEventListener('click', () => onTabOpened('tab-preprocess'));
    const tabPostBtn = document.getElementById('tab-btn-postprocess');
    if (tabPostBtn) tabPostBtn.addEventListener('click', () => onTabOpened('tab-postprocess'));
    const tabExpBtn = document.getElementById('tab-btn-explore');
    if (tabExpBtn) tabExpBtn.addEventListener('click', () => onTabOpened('tab-explore'));

    const handleTabEvent = (evt) => {
      const detail = evt && evt.detail;
      const tabId =
        typeof detail === 'string'
          ? detail
          : detail && (detail.tab || detail.tabId || detail.id);
      if (tabId) onTabOpened(tabId);
    };
    window.addEventListener('pf:tabchange', handleTabEvent);
    document.addEventListener('pf:tabchange', handleTabEvent);
    window.addEventListener('pf:tab', handleTabEvent);
    document.addEventListener('pf:tab', handleTabEvent);

    if (typeof PF.onTab === 'function') {
      PF.onTab('tab-preprocess', () => onTabOpened('tab-preprocess'));
      PF.onTab('tab-postprocess', () => onTabOpened('tab-postprocess'));
      PF.onTab('tab-explore', () => onTabOpened('tab-explore'));
    }

    // Re-render dynamic views cleanly when language toggles
    const handleLangChange = () => {
      renderPreprocessReport(state.preprocessReport);
      renderTurnKinds(state.turnKinds);
      if (state.postprocessReport) renderPostprocessReport(state.postprocessReport);
      if (state.templatePreview) renderTemplatePreview(state.templatePreview);
      const evalPanel = document.getElementById('eval-report-panel');
      if (state.evalReport || !evalPanel || !evalPanel.querySelector('.pfd-inline-err')) {
        renderEvalReport(state.evalReport);
      }
      renderSearchResults(state.searchQuery, state.searchHits);
      renderIngestStatus(state.ingestResult);
      renderMediaAttachments(state.attachments || []);
      if (state.flywheelLedger !== null) renderFlywheelBadge(state.flywheelLedger);
    };
    window.addEventListener('pf:langchange', handleLangChange);
    document.addEventListener('pf:langchange', handleLangChange);

    // If live mode turns on after initial mount, refresh visible tab report
    const handleLiveChange = () => {
      if (!isLiveMode()) return;
      const preTab = document.getElementById('tab-preprocess');
      const postTab = document.getElementById('tab-postprocess');
      const expTab = document.getElementById('tab-explore');
      if (preTab && preTab.classList.contains('active')) loadPreprocessReport(true);
      if (postTab && postTab.classList.contains('active')) {
        loadPostprocessReport(true);
        refreshFlywheelBadge();
      }
      if (expTab && expTab.classList.contains('active')) loadMediaAttachments(true);
    };
    window.addEventListener('pf:livemode', handleLiveChange);
    window.addEventListener('pf:livechange', handleLiveChange);
  }

  function init() {
    if (state.initialized) return;
    state.initialized = true;

    injectScopedStyles();
    wireDomEvents();
    ensureFriendlyEmptyStates('tab-preprocess');
    ensureFriendlyEmptyStates('tab-explore');
    renderEvalReport(state.evalReport);

    // Load immediately if a tab is already active on load
    const preTab = document.getElementById('tab-preprocess');
    if (preTab && preTab.classList.contains('active')) {
      loadPreprocessReport(true);
    }
    const postTab = document.getElementById('tab-postprocess');
    if (postTab && postTab.classList.contains('active')) {
      loadPostprocessReport(true);
      refreshFlywheelBadge();
    }
    const expTab = document.getElementById('tab-explore');
    if ((expTab && expTab.classList.contains('active')) || document.getElementById('media-attachments-list')) {
      loadMediaAttachments(true);
    }
  }

  // Expose public hooks on window.PF
  PF.applyPreprocessPreset = applyPreprocessPreset;
  PF.loadPreprocessReport = loadPreprocessReport;
  PF.runPreprocess = runPreprocess;
  PF.loadTurnKinds = loadTurnKindsAnalytics;
  PF.loadPostprocessReport = loadPostprocessReport;
  PF.runPostprocess = runPostprocess;
  PF.previewChatTemplate = runPreviewTemplate;
  PF.runEval = runEval;
  PF.generateModelCard = runGenerateModelCard;
  PF.runExploreSearch = runExploreSearch;
  PF.loadMediaAttachments = loadMediaAttachments;
  PF.captureMediaAttachment = captureMediaAttachment;
  PF.data = Object.assign(PF.data || {}, {
    refreshFlywheelBadge,
  });

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
