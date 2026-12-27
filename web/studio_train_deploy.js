/* PanyaForge — Fine-Tuning Studio (15 Paradigms) & Multi-Platform Deploy Hub (9 Engines)
 * Powers Tab 4 (#tab-finetune) and Tab 6 (#tab-deploy) via window.PF.
 * Zero external dependencies. Strict XSS safety via PF.esc().
 */
(function (global) {
  'use strict';

  const PF = (global.PF = global.PF || {});

  // ---------------------------------------------------------------------------
  // Core Helpers & Safe Utilities
  // ---------------------------------------------------------------------------

  const FALLBACK_ESC_RE = /[&<>"']/g;
  const FALLBACK_ESC_MAP = {
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  };

  function esc(val) {
    if (PF && typeof PF.esc === 'function') {
      return PF.esc(val);
    }
    if (val === null || val === undefined) return '';
    return String(val).replace(FALLBACK_ESC_RE, (ch) => FALLBACK_ESC_MAP[ch]);
  }

  function getLang() {
    if (PF && typeof PF.getLang === 'function') {
      return PF.getLang() === 'th' ? 'th' : 'en';
    }
    const docLang = (typeof document !== 'undefined' && document.documentElement && document.documentElement.lang) || 'en';
    return docLang.toLowerCase().startsWith('th') ? 'th' : 'en';
  }

  function L(en, th) {
    return getLang() === 'th' ? th : en;
  }

  function isLiveMode() {
    if (PF && typeof PF.liveMode === 'boolean') return PF.liveMode;
    return global.__PF_LIVE_MODE__ !== false;
  }

  function toast(msg, kind) {
    if (PF && typeof PF.toast === 'function') {
      PF.toast(msg, kind || 'info');
    }
  }

  async function api(path, opts) {
    if (PF && typeof PF.api === 'function') {
      return PF.api(path, opts);
    }
    const options = Object.assign({}, opts || {});
    const headers = Object.assign({ Accept: 'application/json' }, options.headers || {});
    if (options.body !== undefined && options.body !== null && typeof options.body === 'object') {
      headers['Content-Type'] = 'application/json';
      options.body = JSON.stringify(options.body);
    }
    options.headers = headers;
    const res = await fetch(path, options);
    const text = res.status === 204 ? '' : await res.text();
    let data = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch (_e) {
        data = { raw: text };
      }
    }
    if (!res.ok) {
      const msg = (data && (data.error || data.message || data.detail)) || 'HTTP ' + res.status;
      throw new Error(String(msg));
    }
    return data;
  }

  function byId(id) {
    return typeof document !== 'undefined' ? document.getElementById(id) : null;
  }

  function intVal(el, fallback, min, max) {
    if (!el) return fallback;
    const n = parseInt(String(el.value).trim(), 10);
    if (!Number.isFinite(n)) return fallback;
    if (min !== undefined && n < min) return min;
    if (max !== undefined && n > max) return max;
    return n;
  }

  function floatVal(el, fallback, min, max) {
    if (!el) return fallback;
    const n = parseFloat(String(el.value).trim());
    if (!Number.isFinite(n)) return fallback;
    if (min !== undefined && n < min) return min;
    if (max !== undefined && n > max) return max;
    return n;
  }

  function switchTab(tabId) {
    const shortId = tabId.replace(/^tab-/, '');
    if (PF && typeof PF.switchTab === 'function') {
      PF.switchTab(tabId);
      const panel = byId(tabId);
      if (panel && !panel.classList.contains('active')) {
        PF.switchTab(shortId);
      }
      return;
    }
    if (PF && typeof PF.activateTab === 'function') {
      PF.activateTab(tabId);
      return;
    }
    const btn =
      document.querySelector('[data-tab="' + tabId + '"]') ||
      document.querySelector('[data-tab="' + shortId + '"]') ||
      document.querySelector('[aria-controls="' + tabId + '"]');
    if (btn && typeof btn.click === 'function') {
      btn.click();
      return;
    }
    document.querySelectorAll('.tab-panel').forEach((panel) => {
      panel.classList.toggle('active', panel.id === tabId);
    });
    document.querySelectorAll('.tab-btn[data-tab]').forEach((tabBtn) => {
      const active = tabBtn.getAttribute('data-tab') === tabId || tabBtn.getAttribute('data-tab') === shortId;
      tabBtn.classList.toggle('active', active);
      tabBtn.setAttribute('aria-selected', active ? 'true' : 'false');
    });
  }

  // Exact-fidelity clipboard registry (avoids HTML attribute escaping issues & inline JS)
  const copyRegistry = new Map();
  let copySeq = 0;

  function resetCopyNamespace(prefix) {
    for (const key of copyRegistry.keys()) {
      if (key.startsWith(prefix)) {
        copyRegistry.delete(key);
      }
    }
  }

  function registerCopy(prefix, text) {
    copySeq += 1;
    const id = prefix + String(copySeq);
    copyRegistry.set(id, text == null ? '' : String(text));
    return id;
  }

  function renderCopyBtn(prefix, text, labelEn, labelTh, extraClass) {
    const id = registerCopy(prefix, text);
    const label = L(labelEn || 'Copy', labelTh || 'คัดลอก');
    const cls = extraClass ? 'btn btn-sm ' + extraClass : 'btn btn-sm copy-btn';
    return '<button type="button" class="' + esc(cls) + '" data-pf-copy="' + esc(id) + '">' + esc(label) + '</button>';
  }

  async function copyToClipboard(text, btnEl) {
    let ok = false;
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        await navigator.clipboard.writeText(text);
        ok = true;
      }
    } catch (_err) {
      ok = false;
    }

    if (!ok) {
      try {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        ta.style.pointerEvents = 'none';
        document.body.appendChild(ta);
        ta.select();
        ok = document.execCommand('copy');
        document.body.removeChild(ta);
      } catch (_fallbackErr) {
        ok = false;
      }
    }

    if (ok) {
      toast(L('Copied to clipboard', 'คัดลอกลงคลิปบอร์ดแล้ว'), 'success');
      if (btnEl) {
        const orig = btnEl.dataset.origLabel || btnEl.textContent;
        btnEl.dataset.origLabel = orig;
        btnEl.textContent = L('Copied!', 'คัดลอกแล้ว!');
        setTimeout(() => {
          btnEl.textContent = btnEl.dataset.origLabel || orig;
        }, 1400);
      }
    } else {
      toast(L('Unable to copy automatically', 'ไม่สามารถคัดลอกอัตโนมัติได้'), 'warn');
    }
  }

  function statusPillHtml(status) {
    const s = String(status || 'unknown').toLowerCase();
    let cls = 'pill pill-dim';
    let label = s;
    if (s === 'running') {
      cls = 'pill pill-run';
      label = L('Running', 'กำลังรัน');
    } else if (s === 'queued') {
      cls = 'pill pill-warn';
      label = L('Queued', 'รอคิว');
    } else if (s === 'completed') {
      cls = 'pill pill-ok';
      label = L('Completed', 'เสร็จสมบูรณ์');
    } else if (s === 'failed') {
      cls = 'pill pill-bad';
      label = L('Failed', 'ล้มเหลว');
    } else if (s === 'cancelled') {
      cls = 'pill pill-dim';
      label = L('Cancelled', 'ยกเลิกแล้ว');
    }
    return '<span class="' + cls + '">' + esc(label) + '</span>';
  }

  function isActiveStatus(status) {
    const s = String(status || '').toLowerCase();
    return s === 'queued' || s === 'running';
  }

  function formatTimestamp(ts) {
    if (!ts) return '';
    try {
      const d = new Date(ts);
      if (Number.isNaN(d.getTime())) return String(ts);
      return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    } catch (_e) {
      return String(ts);
    }
  }

  function formatDateTime(ts) {
    if (!ts) return '';
    try {
      const d = new Date(ts);
      if (Number.isNaN(d.getTime())) return String(ts);
      return d.toLocaleString([], {
        month: 'short',
        day: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
      });
    } catch (_e) {
      return String(ts);
    }
  }

  function normalizeId(val) {
    return String(val || '')
      .trim()
      .toLowerCase()
      .replace(/-/g, '_');
  }

  function selectOptionMatch(selectEl, rawVal) {
    if (!selectEl || !rawVal) return null;
    const raw = String(rawVal).trim();
    const norm = normalizeId(raw);
    const opts = Array.from(selectEl.options || []);
    const matched =
      opts.find((opt) => opt.value === raw) ||
      opts.find((opt) => normalizeId(opt.value) === norm);
    if (matched) {
      selectEl.value = matched.value;
      return matched.value;
    }
    return null;
  }

  function updateTabBadge(elId, activeCount, titleText) {
    const el = byId(elId);
    if (!el) return;
    const count = Math.max(0, Number(activeCount || 0));
    el.textContent = String(count);
    el.classList.toggle('hidden', count === 0);
    el.hidden = count === 0;
    el.dataset.count = String(count);
    if (titleText) {
      el.setAttribute('title', titleText);
      el.setAttribute('aria-label', titleText);
    }
  }

  function renderLogLinesHtml(lines) {
    if (!Array.isArray(lines) || lines.length === 0) {
      return '<span class="log-dim">' + esc(L('No log output yet…', 'ยังไม่มีข้อความล็อก…')) + '</span>';
    }
    return lines
      .map((line) => {
        const text = String(line);
        const lower = text.toLowerCase();
        if (lower.includes('error') || lower.includes('traceback') || lower.includes('failed') || lower.includes('exception')) {
          return '<span class="log-err">' + esc(text) + '</span>';
        }
        if (lower.includes('warn') || lower.includes('caution')) {
          return '<span class="log-warn">' + esc(text) + '</span>';
        }
        if (lower.includes('completed') || lower.includes('ready') || lower.includes('saved') || lower.includes('listening')) {
          return '<span class="log-ok">' + esc(text) + '</span>';
        }
        return esc(text);
      })
      .join('\n');
  }

  function setBusy(btn, busy, busyLabel) {
    if (!btn) return;
    if (busy) {
      if (!btn.dataset.idleText) btn.dataset.idleText = btn.textContent;
      btn.disabled = true;
      btn.setAttribute('aria-busy', 'true');
      if (busyLabel) btn.textContent = busyLabel;
    } else {
      btn.disabled = false;
      btn.removeAttribute('aria-busy');
      if (btn.dataset.idleText) {
        btn.textContent = btn.dataset.idleText;
        delete btn.dataset.idleText;
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Module State
  // ---------------------------------------------------------------------------

  const state = {
    // Tab 4: Fine-Tuning
    ftHardware: null,
    ftParadigms: [],
    ftSelectedParadigm: 'sft_chatml',
    ftBackendTouched: false,
    ftLastExport: null, // { mode: 'single' | 'all', data }
    ftExports: [],
    ftExportsLoaded: false,
    ftGovernanceRecs: [],
    ftGovernanceLoaded: false,
    ftGovernanceLoading: false,
    ftGovernanceError: null,
    ftBrainRec: null,
    ftJobs: [],
    ftSelectedJobId: null,
    ftJobLogs: [],
    ftEventSource: null,
    ftPollTimer: null,
    ftLogTimer: null,

    // Tab 6: Deploy & Serve
    deployAutoRecommendation: null,
    deployHardware: null,
    deployEngines: [],
    deployGpuProfiles: [],
    deployRecommendedOrder: [],
    deploySelectedEngine: 'vllm',
    deployEngineTouched: false,
    deployLastPlan: null,
    deploySaved: [],
    deploySavedLoaded: false,
    deployServes: [],
    deploySelectedServeId: null,
    deployServeLogs: [],
    deployHealthMap: {}, // id -> { healthy: bool, checkedAt: string, url: string }
    deployPollTimer: null,
    deployProxyModel: 'panyaforge-graphrag',
    deployProxyQuery: 'Summarize key facts from my Second Brain',
    deployProxyDryRun: true,
    deployProxyTesting: false,
    deployProxyResult: null,
  };

  // OpenAI-compatible Second Brain virtual proxy models advertised by /v1/models
  const PROXY_VIRTUAL_MODELS = [
    {
      id: 'panyaforge-brain',
      mode: 'hybrid',
      group: 'core',
      badgeEn: 'Hybrid + Memory',
      badgeTh: 'ไฮบริด + ความจำ',
      descEn: 'Second Brain hybrid RAG + persistent memory proxy.',
      descTh: 'พร็อกซี RAG แบบไฮบริดผสานความจำถาวรของ Second Brain',
    },
    {
      id: 'panyaforge-rag',
      mode: 'hybrid',
      group: 'core',
      badgeEn: 'BM25 + Vector',
      badgeTh: 'BM25 + เวกเตอร์',
      descEn: 'Hybrid BM25 full-text + vector semantic RAG proxy.',
      descTh: 'พร็อกซีค้นหาแบบผสม BM25 และเวกเตอร์ความหมาย',
    },
    {
      id: 'panyaforge-graphrag',
      mode: 'graph_hybrid',
      group: 'core',
      badgeEn: 'Graph + DRIFT',
      badgeTh: 'กราฟ + DRIFT',
      descEn: 'Knowledge Graph + DRIFT GraphRAG hybrid proxy.',
      descTh: 'พร็อกซีกราฟความรู้ผสาน DRIFT GraphRAG แบบไฮบริด',
    },
    {
      id: 'panyaforge-graph-local',
      mode: 'graph_local',
      group: 'core',
      badgeEn: 'Graph Local',
      badgeTh: 'กราฟเฉพาะจุด',
      descEn: 'Local entity-neighborhood Knowledge Graph RAG proxy.',
      descTh: 'พร็อกซีกราฟความรู้ระดับเอนทิตีและบริบทรอบข้าง',
    },
    {
      id: 'panyaforge-graph-global',
      mode: 'graph_global',
      group: 'core',
      badgeEn: 'Graph Global',
      badgeTh: 'กราฟภาพรวม',
      descEn: 'Global community-summary Knowledge Graph RAG proxy.',
      descTh: 'พร็อกซีสรุปภาพรวมระดับกลุ่มความรู้จากกราฟ',
    },
    {
      id: 'panyaforge-agentic',
      mode: 'agentic',
      group: 'beyond',
      badgeEn: 'Beyond-Paper · Agentic',
      badgeTh: 'Beyond-Paper · เอเจนติก',
      descEn: 'Agentic multi-hop RAG proxy with MaxSim reranking and RAPTOR synthesis.',
      descTh: 'พร็อกซี Agentic RAG หลายทอดพร้อมจัดอันดับ MaxSim และสังเคราะห์ RAPTOR',
    },
    {
      id: 'panyaforge-raptor',
      mode: 'raptor',
      group: 'beyond',
      badgeEn: 'Beyond-Paper · RAPTOR',
      badgeTh: 'Beyond-Paper · RAPTOR',
      descEn: 'RAPTOR hierarchical multi-resolution summary retrieval proxy.',
      descTh: 'พร็อกซีค้นหาสรุปลำดับชั้นหลายระดับความละเอียดแบบ RAPTOR',
    },
    {
      id: 'panyaforge-architect',
      mode: 'architect',
      group: 'beyond',
      badgeEn: 'Beyond-Paper · Architect',
      badgeTh: 'Beyond-Paper · สถาปนิก',
      descEn: 'Architect causal ADR decision lineage + Agentic multi-hop RAG proxy.',
      descTh: 'พร็อกซีลำดับเหตุผล ADR เชิงสถาปัตยกรรมผสาน Agentic RAG หลายทอด',
    },
    {
      id: 'panyaforge-budget',
      mode: 'budget',
      group: 'beyond',
      badgeEn: 'Beyond-Paper · Budget',
      badgeTh: 'Beyond-Paper · คุมงบโทเคน',
      descEn: 'Budget-aware knapsack token-packing proxy with salience + provenance.',
      descTh: 'พร็อกซีจัดแพ็กบริบทคุมงบโทเคนอัจฉริยะพร้อมความสำคัญและแหล่งอ้างอิง',
    },
    {
      id: 'panyaforge-hippo',
      mode: 'hippo',
      group: 'beyond',
      badgeEn: 'Beyond-Paper · Hippo v5',
      badgeTh: 'Beyond-Paper · ฮิปโปแคมปัส v5',
      descEn: 'Neuro-Hippocampal v5 Wave-2 Inhibitory PPR + Supernodes + CA3 + Hebbian Plasticity proxy.',
      descTh: 'พร็อกซี Neuro-Hippocampal v5 Wave-2 ผสาน Inhibitory PPR, Supernodes, CA3 และ Hebbian Plasticity',
    },
    {
      id: 'panyaforge-prospective',
      mode: 'prospective',
      group: 'beyond',
      badgeEn: 'Beyond-Paper · Prospective',
      badgeTh: 'Beyond-Paper · คาดการณ์บริบทล่วงหน้า',
      descEn: 'Prospective / Anticipatory Next-Hop Context Prefetch proxy: Wave-2 + ADRs + Standing Rules + Code Blast-Radius.',
      descTh: 'พร็อกซีดึงบริบทล่วงหน้าแบบคาดการณ์ (Wave-2 + ADRs + กฎประจำ + รัศมีผลกระทบโค้ด)',
    },
  ];

  // Canonical category ordering and bilingual labels for the 15 Fine-Tuning Paradigms
  const PARADIGM_CATEGORIES = [
    { key: 'SFT', en: 'SFT — Supervised Fine-Tuning', th: 'SFT — การเทรนแบบมีผู้สอน' },
    { key: 'Alignment', en: 'Alignment — Preference Optimization', th: 'Alignment — การปรับจูนความพึงพอใจ' },
    { key: 'RL / Reasoning', en: 'RL / Reasoning — Verifiable Rewards', th: 'RL / Reasoning — การฝึกการให้เหตุผลด้วยรางวัล' },
    { key: 'Pretraining', en: 'Pretraining — Domain Adaptation', th: 'Pretraining — การเทรนต่อยอดความรู้เฉพาะโดเมน' },
    { key: 'Specialized', en: 'Specialized — Agents, Routing & Retrieval', th: 'Specialized — งานเฉพาะทาง (Tool, Router, Embeddings)' },
    { key: 'Multimodal', en: 'Multimodal — Vision OCR & Speech ASR', th: 'Multimodal — ภาพเอกสาร (OCR) และเสียง (ASR)' },
  ];

  function normalizeCategoryKey(cat) {
    const raw = String(cat || '').trim();
    if (!raw) return 'Other';
    const compact = raw.toLowerCase().replace(/\s+/g, '');
    if (compact === 'rl/reasoning') return 'RL / Reasoning';
    for (const def of PARADIGM_CATEGORIES) {
      if (def.key.toLowerCase().replace(/\s+/g, '') === compact) {
        return def.key;
      }
    }
    return raw;
  }

  // ---------------------------------------------------------------------------
  // Hardware Summary Rendering (Shared between Tab 4 & Tab 6)
  // ---------------------------------------------------------------------------

  function renderHardwareBadges(hw) {
    if (!hw) return '';
    const badges = [];

    if (hw.is_apple_silicon) {
      const ram = Number(hw.system_ram_gb || 0).toFixed(0);
      badges.push(
        '<span class="pill pill-ok">Apple Silicon (' + esc(hw.arch || 'arm64') + ') · ' + esc(ram) + ' GB Unified</span>'
      );
    }

    if (Array.isArray(hw.gpus) && hw.gpus.length > 0) {
      hw.gpus.forEach((gpu) => {
        const vram = Number(gpu.vram_gb || 0);
        const vramStr = vram > 0 ? ' · ' + vram.toFixed(1) + ' GB VRAM' : '';
        const ccStr = gpu.compute_capability ? ' · sm_' + String(gpu.compute_capability).replace('.', '') : '';
        const drvStr = gpu.driver_or_cuda ? ' · ' + gpu.driver_or_cuda : '';
        const isNvidia = String(gpu.vendor || '').toLowerCase() === 'nvidia';
        const pillCls = isNvidia ? 'pill pill-ok' : 'pill pill-accent';
        badges.push(
          '<span class="' + pillCls + '">' + esc(gpu.name || gpu.vendor) + esc(vramStr + ccStr + drvStr) + '</span>'
        );
      });
    } else if (!hw.is_apple_silicon) {
      const ram = Number(hw.system_ram_gb || 0).toFixed(0);
      badges.push(
        '<span class="pill pill-dim">CPU · ' +
          esc(hw.cpu_cores || '?') +
          ' cores · ' +
          esc(ram) +
          ' GB RAM (' +
          esc(hw.os || '') +
          '/' +
          esc(hw.arch || '') +
          ')</span>'
      );
    }

    if (hw.has_amd_rocm) {
      badges.push('<span class="pill pill-accent">AMD ROCm</span>');
    }

    return badges.join(' ');
  }

  function renderFinetuneHwBanner() {
    const el = byId('ft-hw-banner');
    if (!el) return;

    const hw = state.ftHardware;
    if (!hw) {
      el.innerHTML =
        '<div class="card-meta">' +
        '<span class="pill pill-dim">' +
        esc(isLiveMode() ? L('Hardware info unavailable', 'ไม่พบข้อมูลฮาร์ดแวร์') : L('Static Mode — run panyaforge serve for live training', 'โหมดรายงานนิ่ง — รัน panyaforge serve เพื่อใช้งานเทรนสด')) +
        '</span>' +
        '</div>';
      return;
    }

    const hwBadges = renderHardwareBadges(hw);
    const recBackend = hw.recommended_train_backend
      ? '<span class="pill pill-hf">' + esc(L('Recommended', 'แนะนำ')) + ': ' + esc(hw.recommended_train_backend) + '</span>'
      : '';

    const availBackends = Array.isArray(hw.available_train_backends) && hw.available_train_backends.length
      ? hw.available_train_backends.map((b) => '<span class="mini-tag">' + esc(b) + '</span>').join(' ')
      : '<span class="mini-tag">' + esc(L('No local train backend detected', 'ยังไม่พบเอนจินเทรนในเครื่อง')) + '</span>';

    const envs = Array.isArray(hw.detected_python_envs) ? hw.detected_python_envs : [];
    let envsHtml = '';
    if (envs.length > 0) {
      const envChips = envs.slice(0, 6).map((env) => {
        const libs = [];
        if (env.has_mlx) libs.push('MLX');
        if (env.has_torch) libs.push('PyTorch');
        if (env.has_unsloth) libs.push('Unsloth');
        if (env.has_trl) libs.push('TRL');
        if (env.has_vllm) libs.push('vLLM');
        if (env.has_sglang) libs.push('SGLang');
        if (env.has_trtllm) libs.push('TRT-LLM');
        const libText = libs.length ? ' [' + libs.join(', ') + ']' : '';
        return (
          '<span class="mini-tag" title="' +
          esc(env.path || '') +
          '">' +
          esc(env.label || env.path || 'python3') +
          esc(libText) +
          '</span>'
        );
      });
      envsHtml =
        '<div class="card-tags" style="margin-top:8px;">' +
        '<span class="card-sub">' +
        esc(L('Python Envs:', 'สภาพแวดล้อม Python:')) +
        '</span> ' +
        envChips.join(' ') +
        '</div>';
    } else {
      envsHtml =
        '<div class="card-tags" style="margin-top:8px;">' +
        '<span class="card-sub">' +
        esc(L('Python Envs:', 'สภาพแวดล้อม Python:')) +
        '</span> <span class="mini-tag">' +
        esc(L('None detected — export configs & scripts still work', 'ยังไม่พบ — ยังส่งออกชุดข้อมูลและสคริปต์ได้')) +
        '</span></div>';
    }

    el.innerHTML =
      '<div class="card-tags">' +
      hwBadges +
      ' ' +
      recBackend +
      '</div>' +
      '<div class="card-tags" style="margin-top:8px;">' +
      '<span class="card-sub">' +
      esc(L('Detected Train Backends:', 'เอนจินเทรนที่พบ:')) +
      '</span> ' +
      availBackends +
      '</div>' +
      envsHtml;
  }

  function renderDeployHwBanner() {
    const el = byId('deploy-hw-banner');
    if (!el) return;

    const hw = state.deployHardware;
    if (!hw) {
      el.innerHTML =
        '<div class="card-meta">' +
        '<span class="pill pill-dim">' +
        esc(isLiveMode() ? L('Hardware info unavailable', 'ไม่พบข้อมูลฮาร์ดแวร์') : L('Static Mode — run panyaforge serve for live serving', 'โหมดรายงานนิ่ง — รัน panyaforge serve เพื่อใช้งานรันโมเดลสด')) +
        '</span>' +
        '</div>';
      return;
    }

    const hwBadges = renderHardwareBadges(hw);
    const engineNameById = new Map(state.deployEngines.map((e) => [e.id, e.name || e.id]));

    const recList =
      state.deployRecommendedOrder.length > 0
        ? state.deployRecommendedOrder
        : state.deployEngines.filter((e) => e.recommended_on_this_machine).map((e) => e.id);

    const recPills = recList
      .slice(0, 6)
      .map((engId, idx) => {
        const label = engineNameById.get(engId) || engId;
        const active = engId === state.deploySelectedEngine;
        const cls = idx === 0 ? 'btn btn-sm btn-primary' : active ? 'btn btn-sm btn-accent' : 'btn btn-sm';
        return (
          '<button type="button" class="' +
          cls +
          '" data-deploy-engine="' +
          esc(engId) +
          '">' +
          (idx === 0 ? '★ ' : '') +
          esc(label) +
          '</button>'
        );
      })
      .join(' ');

    el.innerHTML =
      '<div class="card-tags">' +
      hwBadges +
      '</div>' +
      '<div class="card-tags" style="margin-top:8px;align-items:center;">' +
      '<span class="card-sub">' +
      esc(L('Top Recommended Engines:', 'เอนจินแนะนำสำหรับเครื่องนี้:')) +
      '</span> ' +
      (recPills || '<span class="mini-tag">' + esc(hw.recommended_serve_engine || 'llama_cpp') + '</span>') +
      '</div>';
  }

  // ---------------------------------------------------------------------------
  // TAB 4: FINE-TUNING STUDIO (15 PARADIGMS)
  // ---------------------------------------------------------------------------

  async function loadParadigms() {
    if (state.ftParadigms.length > 0) {
      // Immediate re-render for instant language switch
      renderFinetuneHwBanner();
      renderParadigmGrid();
      renderParadigmInfo();
      if (state.ftLastExport) renderExportResult();
      renderFinetuneJobs();
    }

    if (!isLiveMode()) {
      renderFinetuneHwBanner();
      return;
    }

    try {
      const data = await api('/api/finetune/paradigms');
      const paradigms = Array.isArray(data) ? data : Array.isArray(data && data.paradigms) ? data.paradigms : [];
      state.ftParadigms = paradigms;
      state.ftHardware = (data && (data.hardware || data.hw)) || state.ftHardware;

      if (!state.ftHardware) {
        try {
          state.ftHardware = await api('/api/hardware');
        } catch (_hwErr) {
          // Non-fatal
        }
      }

      // Auto-select hardware-recommended training backend on first load if user hasn't picked one
      const backendSel = byId('ft-backend-select');
      if (
        !state.ftBackendTouched &&
        backendSel &&
        state.ftHardware &&
        state.ftHardware.recommended_train_backend
      ) {
        selectOptionMatch(backendSel, state.ftHardware.recommended_train_backend);
      }

      syncParadigmSelectOptions();
      renderFinetuneHwBanner();
      renderParadigmGrid();
      renderParadigmInfo();
      if (state.ftExportsLoaded) renderFinetuneExports();
    } catch (err) {
      const banner = byId('ft-hw-banner');
      if (banner && !state.ftHardware) {
        banner.innerHTML =
          '<div class="callout callout-warn">' +
          esc(L('Could not load fine-tuning paradigms: ', 'โหลดรายการรูปแบบการเทรนไม่สำเร็จ: ')) +
          esc(err.message) +
          '</div>';
      }
    }
  }

  function syncParadigmSelectOptions() {
    const sel = byId('ft-paradigm-select');
    if (!sel || state.ftParadigms.length === 0) return;

    const current = state.ftSelectedParadigm || sel.value || 'sft_chatml';
    const lang = getLang();
    sel.innerHTML = state.ftParadigms
      .map((p) => {
        const title = lang === 'th' ? p.name_th || p.name_en : p.name_en || p.name_th;
        const selected = p.id === current ? ' selected' : '';
        return (
          '<option value="' +
          esc(p.id) +
          '"' +
          selected +
          '>' +
          esc((p.category || '') + ' — ' + title + ' (' + p.id + ')') +
          '</option>'
        );
      })
      .join('');

    if (state.ftParadigms.some((p) => p.id === current)) {
      sel.value = current;
      state.ftSelectedParadigm = current;
    } else if (state.ftParadigms[0]) {
      sel.value = state.ftParadigms[0].id;
      state.ftSelectedParadigm = state.ftParadigms[0].id;
    }
  }

  function selectParadigm(paradigmId, opts) {
    if (!paradigmId) return;
    const normalized = String(paradigmId).trim().toLowerCase().replace(/-/g, '_');
    const found = state.ftParadigms.find((p) => p.id === normalized);
    const targetId = found ? found.id : normalized;
    state.ftSelectedParadigm = targetId;

    const sel = byId('ft-paradigm-select');
    if (sel && Array.from(sel.options).some((o) => o.value === targetId)) {
      sel.value = targetId;
    }

    const grid = byId('ft-paradigm-grid');
    if (grid) {
      grid.querySelectorAll('[data-paradigm-id]').forEach((card) => {
        const isSel = card.getAttribute('data-paradigm-id') === targetId;
        card.classList.toggle('selected', isSel);
        card.setAttribute('aria-pressed', isSel ? 'true' : 'false');
      });
    }

    renderParadigmInfo();

    if (opts && opts.scrollIntoView) {
      const info = byId('ft-paradigm-info');
      if (info && typeof info.scrollIntoView === 'function') {
        info.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }
  }

  function renderParadigmGrid() {
    const grid = byId('ft-paradigm-grid');
    if (!grid) return;

    if (state.ftParadigms.length === 0) {
      grid.innerHTML =
        '<p class="empty-state">' +
        esc(L('No fine-tuning paradigms loaded yet.', 'ยังไม่มีรายการรูปแบบการเทรน')) +
        '</p>';
      return;
    }

    const grouped = new Map();
    for (const def of PARADIGM_CATEGORIES) {
      grouped.set(def.key, []);
    }
    for (const p of state.ftParadigms) {
      const key = normalizeCategoryKey(p.category);
      if (!grouped.has(key)) grouped.set(key, []);
      grouped.get(key).push(p);
    }

    const lang = getLang();
    const sections = [];

    for (const [catKey, items] of grouped.entries()) {
      if (!items.length) continue;
      const def = PARADIGM_CATEGORIES.find((c) => c.key === catKey);
      const heading = def ? (lang === 'th' ? def.th : def.en) : catKey;

      const cardsHtml = items
        .map((p) => {
          const isSelected = p.id === state.ftSelectedParadigm;
          const name = lang === 'th' ? p.name_th || p.name_en : p.name_en || p.name_th;
          const desc = lang === 'th' ? p.desc_th || p.desc_en : p.desc_en || p.desc_th;
          const methods = Array.isArray(p.recommended_methods) ? p.recommended_methods : [];
          const backends = Array.isArray(p.supported_backends) ? p.supported_backends : [];

          return (
            '<button type="button" class="paradigm-card' +
            (isSelected ? ' selected' : '') +
            '" data-paradigm-id="' +
            esc(p.id) +
            '" aria-pressed="' +
            (isSelected ? 'true' : 'false') +
            '" style="text-align:left;width:100%;display:flex;flex-direction:column;gap:8px;align-items:stretch;">' +
            '<div class="card-head">' +
            '<span class="card-title" style="font-size:15px;">' +
            esc(name) +
            '</span>' +
            '<span class="mini-tag">' +
            esc(p.id) +
            '</span>' +
            '</div>' +
            '<div class="card-desc" style="font-size:13px;">' +
            esc(desc) +
            '</div>' +
            '<div class="card-tags">' +
            methods.slice(0, 3).map((m) => '<span class="mini-tag">' + esc(m) + '</span>').join('') +
            (backends.length
              ? '<span class="mini-tag">' + esc(backends.length + ' ' + L('backends', 'เอนจิน')) + '</span>'
              : '') +
            '</div>' +
            '</button>'
          );
        })
        .join('');

      sections.push(
        '<div class="paradigm-group" style="grid-column:1/-1;margin-bottom:14px;">' +
          '<div class="card-sub" style="margin-bottom:8px;font-weight:700;text-transform:uppercase;letter-spacing:0.04em;">' +
          esc(heading) +
          ' <span class="pill pill-dim">' +
          esc(items.length) +
          '</span></div>' +
          '<div class="card-grid card-grid-3">' +
          cardsHtml +
          '</div>' +
          '</div>'
      );
    }

    grid.innerHTML = sections.join('');
  }

  function renderParadigmInfo() {
    const infoEl = byId('ft-paradigm-info');
    if (!infoEl) return;

    const p = state.ftParadigms.find((item) => item.id === state.ftSelectedParadigm);
    if (!p) {
      infoEl.innerHTML = '';
      return;
    }

    resetCopyNamespace('ft_schema_');
    const lang = getLang();
    const titlePrimary = lang === 'th' ? p.name_th || p.name_en : p.name_en || p.name_th;
    const titleSecondary = lang === 'th' ? p.name_en || '' : p.name_th || '';
    const descEn = p.desc_en || '';
    const descTh = p.desc_th || '';
    const methods = Array.isArray(p.recommended_methods) ? p.recommended_methods : [];
    const backends = Array.isArray(p.supported_backends) ? p.supported_backends : [];

    let schemaJson = '';
    try {
      schemaJson = JSON.stringify(p.schema_example || {}, null, 2);
    } catch (_e) {
      schemaJson = '{}';
    }

    const copyBtn = renderCopyBtn('ft_schema_', schemaJson, 'Copy JSON', 'คัดลอก JSON', 'copy-btn');

    infoEl.innerHTML =
      '<div class="callout callout-hazard" style="margin-top:12px;">' +
      '<div class="card-head" style="margin-bottom:6px;">' +
      '<div>' +
      '<strong>' +
      esc(titlePrimary) +
      '</strong>' +
      (titleSecondary ? ' <span class="card-sub" style="display:inline;">(' + esc(titleSecondary) + ')</span>' : '') +
      '</div>' +
      '<div class="card-tags">' +
      '<span class="pill pill-accent">' +
      esc(p.category || 'SFT') +
      '</span>' +
      '<span class="mini-tag">' +
      esc(p.id) +
      '</span>' +
      '</div>' +
      '</div>' +
      '<p class="card-desc" style="margin:4px 0;">' +
      esc(lang === 'th' ? descTh : descEn) +
      '</p>' +
      (descEn && descTh
        ? '<p class="card-sub" style="margin:2px 0 8px;">' + esc(lang === 'th' ? descEn : descTh) + '</p>'
        : '') +
      '<div class="card-tags" style="margin-bottom:10px;">' +
      '<span class="card-sub">' +
      esc(L('Methods:', 'วิธีปรับจูน:')) +
      '</span> ' +
      methods.map((m) => '<span class="pill pill-dim">' + esc(m) + '</span>').join(' ') +
      ' <span class="card-sub" style="margin-left:8px;">' +
      esc(L('Backends:', 'เอนจินที่รองรับ:')) +
      '</span> ' +
      backends.map((b) => '<span class="mini-tag">' + esc(b) + '</span>').join(' ') +
      '</div>' +
      '<div class="card-sub" style="margin-bottom:4px;font-weight:600;">' +
      esc(L('JSONL Schema Example', 'ตัวอย่างโครงสร้าง JSONL')) +
      '</div>' +
      '<div class="code-block">' +
      copyBtn +
      '<pre><code>' +
      esc(schemaJson) +
      '</code></pre>' +
      '</div>' +
      '</div>';
  }

  function buildFinetuneConfig() {
    const paradigmEl = byId('ft-paradigm-select');
    const methodEl = byId('ft-method-select');
    const backendEl = byId('ft-backend-select');
    const baseModelEl = byId('ft-base-model');
    const quantBitsEl = byId('ft-quant-bits');
    const use4bitEl = byId('ft-use-4bit');

    const method = (methodEl && methodEl.value) || 'qlora';
    const use4bit = use4bitEl ? Boolean(use4bitEl.checked) : method === 'qlora';
    const quantBits = quantBitsEl ? intVal(quantBitsEl, use4bit ? 4 : 16, 2, 16) : use4bit ? 4 : 16;

    return {
      paradigm: (paradigmEl && paradigmEl.value) || state.ftSelectedParadigm || 'sft_chatml',
      method,
      backend: (backendEl && backendEl.value) || 'mlx',
      base_model: ((baseModelEl && baseModelEl.value) || 'mlx-community/Qwen2.5-7B-Instruct-4bit').trim(),
      epochs: intVal(byId('ft-epochs'), 3, 1, 100),
      learning_rate: floatVal(byId('ft-lr'), 0.0002, 1e-8, 1.0),
      batch_size: intVal(byId('ft-batch-size'), 2, 1, 512),
      grad_accum: intVal(byId('ft-grad-accum'), 4, 1, 512),
      max_seq_len: intVal(byId('ft-max-seq-len'), 4096, 128, 131072),
      lora_r: intVal(byId('ft-lora-r'), 16, 1, 512),
      lora_alpha: intVal(byId('ft-lora-alpha'), 32, 1, 1024),
      lora_dropout: floatVal(byId('ft-lora-dropout'), 0.05, 0, 0.9),
      quant_bits: quantBits,
      use_4bit: use4bit,
      num_gpus: intVal(byId('ft-num-gpus'), 1, 1, 64),
      dry_run: Boolean(byId('ft-dry-run') && byId('ft-dry-run').checked),
    };
  }

  async function handleFinetuneExport(exportAll) {
    const btn = byId(exportAll ? 'btn-ft-export-all' : 'btn-ft-export');
    const out = byId('ft-export-result');
    const cfg = buildFinetuneConfig();

    if (!cfg.base_model) {
      toast(L('Please specify a base model repo ID or local path.', 'กรุณาระบุชื่อโมเดลตั้งต้นหรือพาธไฟล์'), 'warn');
      return;
    }

    setBusy(
      btn,
      true,
      exportAll ? L('Exporting all 15 formats…', 'กำลังส่งออกทั้ง 15 รูปแบบ…') : L('Exporting…', 'กำลังส่งออก…')
    );

    try {
      const endpoint = exportAll ? '/api/finetune/export-all' : '/api/finetune/export';
      const data = await api(endpoint, { method: 'POST', body: cfg });
      state.ftLastExport = { mode: exportAll ? 'all' : 'single', data };
      renderExportResult();
      refreshFinetuneExports();
      toast(
        exportAll
          ? L('Exported all 15 fine-tuning formats!', 'ส่งออกชุดข้อมูลครบทั้ง 15 รูปแบบแล้ว!')
          : L('Exported dataset, config & launch script!', 'ส่งออกชุดข้อมูล คอนฟิก และสคริปต์เทรนแล้ว!'),
        'success'
      );
    } catch (err) {
      if (out) {
        out.innerHTML =
          '<div class="callout callout-bad">' +
          esc(L('Export failed: ', 'ส่งออกไม่สำเร็จ: ')) +
          esc(err.message) +
          '</div>';
      }
      toast(L('Export failed: ', 'ส่งออกไม่สำเร็จ: ') + err.message, 'error');
    } finally {
      setBusy(btn, false);
    }
  }

  function renderExportPathRow(label, pathVal) {
    if (!pathVal) return '';
    const copyBtn = renderCopyBtn('ft_exp_', pathVal, 'Copy', 'คัดลอก', 'btn-ghost');
    return (
      '<tr>' +
      '<th style="width:140px;">' +
      esc(label) +
      '</th>' +
      '<td class="q"><code>' +
      esc(pathVal) +
      '</code></td>' +
      '<td style="width:90px;text-align:right;">' +
      copyBtn +
      '</td>' +
      '</tr>'
    );
  }

  function renderExportResult() {
    const out = byId('ft-export-result');
    if (!out || !state.ftLastExport) return;

    resetCopyNamespace('ft_exp_');

    if (state.ftLastExport.mode === 'single') {
      const r = state.ftLastExport.data || {};
      const notes = Array.isArray(r.notes) ? r.notes : [];
      out.innerHTML =
        '<div class="callout callout-ok" style="margin-top:12px;">' +
        '<div class="card-head" style="margin-bottom:10px;">' +
        '<div><strong>' +
        esc(L('Export Ready', 'ส่งออกชุดข้อมูลสำเร็จ')) +
        '</strong></div>' +
        '<div class="card-tags">' +
        '<span class="pill pill-accent">' +
        esc(r.paradigm || '') +
        '</span>' +
        '<span class="pill pill-dim">' +
        esc(r.backend || '') +
        '</span>' +
        '<span class="pill pill-dim">' +
        esc(r.method || '') +
        '</span>' +
        '</div>' +
        '</div>' +
        '<div class="card-tags" style="margin-bottom:10px;">' +
        '<span class="pill pill-ok">' +
        esc(L('Train', 'เทรน')) +
        ': ' +
        esc(r.train_count ?? 0) +
        '</span>' +
        '<span class="pill pill-accent">' +
        esc(L('Val', 'ตรวจสอบ')) +
        ': ' +
        esc(r.val_count ?? 0) +
        '</span>' +
        '<span class="pill pill-dim">' +
        esc(L('Test', 'ทดสอบ')) +
        ': ' +
        esc(r.test_count ?? 0) +
        '</span>' +
        '</div>' +
        '<div class="table-wrap"><table><tbody>' +
        renderExportPathRow(L('Train JSONL', 'ไฟล์ Train'), r.train_path) +
        renderExportPathRow(L('Val JSONL', 'ไฟล์ Val'), r.val_path) +
        renderExportPathRow(L('Test JSONL', 'ไฟล์ Test'), r.test_path) +
        renderExportPathRow(L('Config File', 'ไฟล์คอนฟิก'), r.config_path) +
        renderExportPathRow(L('Launch Script', 'สคริปต์รัน'), r.script_path) +
        '</tbody></table></div>' +
        (notes.length
          ? '<ul class="more" style="margin-top:10px;">' +
            notes.map((n) => '<li>' + esc(n) + '</li>').join('') +
            '</ul>'
          : '') +
        '</div>';
      return;
    }

    // Export All 15 Formats
    const raw = state.ftLastExport.data;
    const results = Array.isArray(raw) ? raw : Array.isArray(raw && raw.results) ? raw.results : [];
    const totalTrain = results.reduce((acc, item) => acc + Number(item.train_count || 0), 0);
    const totalVal = results.reduce((acc, item) => acc + Number(item.val_count || 0), 0);
    const totalTest = results.reduce((acc, item) => acc + Number(item.test_count || 0), 0);

    const rowsHtml = results
      .map((r) => {
        const notesList = Array.isArray(r.notes) ? r.notes : [];
        const copyScript = r.script_path ? renderCopyBtn('ft_exp_', r.script_path, 'Copy Script', 'คัดลอกสคริปต์', 'btn-ghost') : '';
        return (
          '<tr>' +
          '<td><strong>' +
          esc(r.paradigm || '') +
          '</strong><div class="card-sub">' +
          esc((r.backend || '') + ' · ' + (r.method || '')) +
          '</div></td>' +
          '<td class="n">' +
          esc(r.train_count ?? 0) +
          '</td>' +
          '<td class="n">' +
          esc(r.val_count ?? 0) +
          '</td>' +
          '<td class="n">' +
          esc(r.test_count ?? 0) +
          '</td>' +
          '<td class="q">' +
          '<div><code>' +
          esc(r.train_path || '') +
          '</code></div>' +
          (r.config_path ? '<div class="card-sub">cfg: <code>' + esc(r.config_path) + '</code></div>' : '') +
          (r.script_path ? '<div class="card-sub">run: <code>' + esc(r.script_path) + '</code> ' + copyScript + '</div>' : '') +
          (notesList.length
            ? '<div class="card-sub" style="margin-top:4px;">' + esc(notesList.join(' • ')) + '</div>'
            : '') +
          '</td>' +
          '</tr>'
        );
      })
      .join('');

    out.innerHTML =
      '<div class="callout callout-ok" style="margin-top:12px;">' +
      '<div class="card-head" style="margin-bottom:10px;">' +
      '<strong>' +
      esc(L('Exported ' + results.length + ' Fine-Tuning Formats', 'ส่งออกครบ ' + results.length + ' รูปแบบการเทรนแล้ว')) +
      '</strong>' +
      '<div class="card-tags">' +
      '<span class="pill pill-ok">' +
      esc(L('Total Train', 'รวม Train')) +
      ': ' +
      esc(totalTrain) +
      '</span>' +
      '<span class="pill pill-accent">' +
      esc(L('Total Val', 'รวม Val')) +
      ': ' +
      esc(totalVal) +
      '</span>' +
      '<span class="pill pill-dim">' +
      esc(L('Total Test', 'รวม Test')) +
      ': ' +
      esc(totalTest) +
      '</span>' +
      '</div>' +
      '</div>' +
      '<div class="table-wrap"><table>' +
      '<thead><tr>' +
      '<th>' +
      esc(L('Paradigm', 'รูปแบบ')) +
      '</th>' +
      '<th class="n">' +
      esc(L('Train', 'เทรน')) +
      '</th>' +
      '<th class="n">' +
      esc(L('Val', 'ตรวจสอบ')) +
      '</th>' +
      '<th class="n">' +
      esc(L('Test', 'ทดสอบ')) +
      '</th>' +
      '<th>' +
      esc(L('Paths & Notes', 'พาธไฟล์และหมายเหตุ')) +
      '</th>' +
      '</tr></thead>' +
      '<tbody>' +
      rowsHtml +
      '</tbody></table></div>' +
      '</div>';
  }

  // ---------------------------------------------------------------------------
  // Exported Datasets Summary (GET /api/finetune/exports -> #ft-exports-list)
  // ---------------------------------------------------------------------------

  async function refreshFinetuneExports() {
    if (!isLiveMode()) {
      renderFinetuneExports();
      return;
    }
    try {
      const data = await api('/api/finetune/exports');
      const list = Array.isArray(data)
        ? data
        : Array.isArray(data && data.exports)
          ? data.exports
          : [];
      state.ftExports = list;
      state.ftExportsLoaded = true;
      renderFinetuneExports();
    } catch (err) {
      const el = byId('ft-exports-list');
      if (el && !state.ftExportsLoaded) {
        el.innerHTML =
          '<div class="callout callout-warn">' +
          esc(L('Could not load exported datasets: ', 'โหลดรายการชุดข้อมูลที่ส่งออกไม่สำเร็จ: ')) +
          esc(err.message) +
          '</div>';
      }
    }
  }

  function renderFinetuneExports() {
    const el = byId('ft-exports-list');
    if (!el) return;

    resetCopyNamespace('ft_saved_exp_');

    if (!state.ftExports || state.ftExports.length === 0) {
      el.innerHTML =
        '<p class="empty-state">' +
        esc(
          isLiveMode()
            ? L(
                'No exported datasets yet. Export a format above to inspect saved splits, configs, and scripts.',
                'ยังไม่มีชุดข้อมูลที่ส่งออก กดส่งออกด้านบนเพื่อดูจำนวน train/val/test คอนฟิก และสคริปต์รัน'
              )
            : L(
                'Static Mode — run panyaforge serve to inspect exported datasets.',
                'โหมดรายงานนิ่ง — รัน panyaforge serve เพื่อดูรายการชุดข้อมูลที่ส่งออก'
              )
        ) +
        '</p>';
      return;
    }

    const lang = getLang();
    const paradigmMap = new Map(state.ftParadigms.map((p) => [p.id, p]));
    const totalTrain = state.ftExports.reduce((acc, item) => acc + Number(item.train_count || 0), 0);
    const totalVal = state.ftExports.reduce((acc, item) => acc + Number(item.val_count || 0), 0);
    const totalTest = state.ftExports.reduce((acc, item) => acc + Number(item.test_count || 0), 0);

    const rowsHtml = state.ftExports
      .map((item) => {
        const paradigmId = String(item.paradigm || '');
        const pMeta = paradigmMap.get(paradigmId);
        const pName = pMeta
          ? lang === 'th'
            ? pMeta.name_th || pMeta.name_en || paradigmId
            : pMeta.name_en || pMeta.name_th || paradigmId
          : paradigmId;
        const trainCount = Number(item.train_count || 0);
        const valCount = Number(item.val_count || 0);
        const testCount = Number(item.test_count || 0);
        const configFiles = Array.isArray(item.config_files) ? item.config_files : [];
        const scriptFiles = Array.isArray(item.script_files) ? item.script_files : [];
        const copyDirBtn = item.dir
          ? renderCopyBtn('ft_saved_exp_', item.dir, 'Copy Dir', 'คัดลอกพาธ', 'btn-ghost')
          : '';

        const artifactBadges = []
          .concat(
            configFiles.map(
              (f) =>
                '<span class="pill pill-accent" title="' +
                esc(L('Config file', 'ไฟล์คอนฟิก')) +
                '">cfg: ' +
                esc(f) +
                '</span>'
            )
          )
          .concat(
            scriptFiles.map(
              (f) =>
                '<span class="pill pill-ok" title="' +
                esc(L('Launch script', 'สคริปต์รัน')) +
                '">sh: ' +
                esc(f) +
                '</span>'
            )
          );

        if (item.has_valid_mlx) {
          artifactBadges.push(
            '<span class="badge plat-apple" title="' +
              esc(L('MLX valid.jsonl ready', 'พร้อมไฟล์ valid.jsonl สำหรับ MLX')) +
              '">MLX valid.jsonl</span>'
          );
        }

        if (artifactBadges.length === 0) {
          artifactBadges.push(
            '<span class="mini-tag">' + esc(L('JSONL splits', 'ไฟล์ JSONL')) + '</span>'
          );
        }

        return (
          '<tr>' +
          '<td>' +
          '<div><strong>' +
          esc(pName) +
          '</strong></div>' +
          '<div class="card-tags" style="margin-top:4px;">' +
          '<span class="mini-tag">' +
          esc(paradigmId) +
          '</span>' +
          '<button type="button" class="btn btn-sm btn-ghost" data-ft-export-paradigm="' +
          esc(paradigmId) +
          '">' +
          esc(L('Select', 'เลือก')) +
          '</button>' +
          '</div>' +
          '</td>' +
          '<td>' +
          '<div class="card-tags">' +
          '<span class="pill pill-ok">' +
          esc(L('Train', 'เทรน')) +
          ': ' +
          esc(trainCount) +
          '</span>' +
          '<span class="pill pill-accent">' +
          esc(L('Val', 'ตรวจ')) +
          ': ' +
          esc(valCount) +
          '</span>' +
          '<span class="pill pill-dim">' +
          esc(L('Test', 'ทดสอบ')) +
          ': ' +
          esc(testCount) +
          '</span>' +
          '</div>' +
          '</td>' +
          '<td>' +
          '<div class="card-tags">' +
          artifactBadges.join(' ') +
          '</div>' +
          (item.dir
            ? '<div class="card-sub" style="margin-top:6px;"><code>' +
              esc(item.dir) +
              '</code> ' +
              copyDirBtn +
              '</div>'
            : '') +
          '</td>' +
          '</tr>'
        );
      })
      .join('');

    el.innerHTML =
      '<div class="card-head" style="margin-bottom:10px;">' +
      '<div class="card-sub">' +
      esc(
        L(
          state.ftExports.length + ' exported paradigm(s) on disk',
          'พบชุดข้อมูลที่ส่งออกแล้ว ' + state.ftExports.length + ' รูปแบบ'
        )
      ) +
      '</div>' +
      '<div class="card-tags">' +
      '<span class="pill pill-ok">' +
      esc(L('Train', 'เทรน')) +
      ': ' +
      esc(totalTrain) +
      '</span>' +
      '<span class="pill pill-accent">' +
      esc(L('Val', 'ตรวจ')) +
      ': ' +
      esc(totalVal) +
      '</span>' +
      '<span class="pill pill-dim">' +
      esc(L('Test', 'ทดสอบ')) +
      ': ' +
      esc(totalTest) +
      '</span>' +
      '</div>' +
      '</div>' +
      '<div class="table-wrap"><table>' +
      '<thead><tr>' +
      '<th>' +
      esc(L('Paradigm', 'รูปแบบการเทรน')) +
      '</th>' +
      '<th>' +
      esc(L('Splits (Train / Val / Test)', 'จำนวนข้อมูล (Train / Val / Test)')) +
      '</th>' +
      '<th>' +
      esc(L('Configs, Scripts & Folder', 'คอนฟิก สคริปต์ และโฟลเดอร์')) +
      '</th>' +
      '</tr></thead>' +
      '<tbody>' +
      rowsHtml +
      '</tbody></table></div>';
  }

  // ---------------------------------------------------------------------------
  // Fine-Tuning Governance Readiness & Second Brain License Governance
  // (GET /api/finetune/governance & POST /api/finetune/recommend-from-brain)
  // ---------------------------------------------------------------------------

  function governanceStatusPillHtml(status) {
    const s = String(status || '').trim().toLowerCase();
    if (s === 'ready') {
      return '<span class="pill pill-ok">' + esc(L('Ready', 'พร้อมใช้งาน')) + '</span>';
    }
    if (s === 'prep') {
      return '<span class="pill pill-warn">' + esc(L('Review / Prep', 'รอตรวจสอบ')) + '</span>';
    }
    if (s === 'missing') {
      return '<span class="pill pill-bad">' + esc(L('Action Needed', 'ต้องดำเนินการ')) + '</span>';
    }
    return '<span class="pill pill-dim">' + esc(status || L('Info', 'ข้อมูล')) + '</span>';
  }

  function renderLicenseGovernanceBadge(gov, rec) {
    if (!gov || typeof gov !== 'object') return '';

    const origin = String(gov.origin || 'local_second_brain');
    const taintRisk = Boolean(gov.distillation_taint_risk);
    const commercialSafe = Boolean(gov.commercial_safe_default);
    const calloutCls = !taintRisk && commercialSafe ? 'callout callout-ok' : 'callout callout-warn';

    const taintLabel = taintRisk
      ? L('Distillation Taint Risk: true', 'ความเสี่ยงปนเปื้อนการกลั่น: true')
      : L('Zero Taint (distillation_taint_risk: false)', 'ปลอดการปนเปื้อน (distillation_taint_risk: false)');
    const commercialLabel = commercialSafe
      ? L('Commercial-Safe Default: true', 'ปลอดภัยเชิงพาณิชย์เริ่มต้น: true')
      : L('Commercial-Safe Default: false', 'ปลอดภัยเชิงพาณิชย์เริ่มต้น: false');

    const cfg = rec && rec.recommended_config && typeof rec.recommended_config === 'object' ? rec.recommended_config : null;
    const metaParts = [];
    if (rec && rec.format) metaParts.push(L('Format', 'รูปแบบ') + ': ' + String(rec.format));
    if (cfg && cfg.paradigm) metaParts.push(L('Paradigm', 'พาราไดม์') + ': ' + String(cfg.paradigm));
    if (cfg && cfg.backend) metaParts.push(L('Backend', 'เอนจิน') + ': ' + String(cfg.backend));

    return (
      '<div class="' +
      calloutCls +
      '" data-ft-license-governance="true" style="margin-bottom:10px;padding:10px 12px;">' +
      '<div class="card-head" style="margin-bottom:6px;gap:8px;flex-wrap:wrap;">' +
      '<strong>' +
      esc(L('Second Brain License Governance', 'ธรรมาภิบาลไลเซนส์ Second Brain')) +
      '</strong>' +
      '<div class="card-tags">' +
      '<span class="mini-tag">' +
      esc(L('Origin', 'แหล่งที่มา') + ': ' + origin) +
      '</span>' +
      '<span class="pill ' +
      (taintRisk ? 'pill-bad' : 'pill-ok') +
      '">' +
      esc(taintLabel) +
      '</span>' +
      '<span class="pill ' +
      (commercialSafe ? 'pill-ok' : 'pill-warn') +
      '">' +
      esc(commercialLabel) +
      '</span>' +
      '</div>' +
      '</div>' +
      (metaParts.length
        ? '<div class="card-sub">' + esc(metaParts.join(' · ')) + '</div>'
        : '') +
      '</div>'
    );
  }

  async function recommendFinetuneFromBrain(format) {
    if (!isLiveMode()) return null;
    const payload = format ? { format: String(format) } : { format: 'rag_sft' };
    const data = await api('/api/finetune/recommend-from-brain', {
      method: 'POST',
      body: payload,
    });
    if (data && typeof data === 'object') {
      state.ftBrainRec = data;
      renderFinetuneGovernance();
    }
    return data;
  }

  async function refreshFinetuneGovernance(opts) {
    const manual = Boolean(opts && opts.manual);
    const panel = byId('ft-governance-panel');
    if (!panel && !manual) return;

    if (!isLiveMode()) {
      state.ftGovernanceError = null;
      renderFinetuneGovernance();
      return;
    }

    if (state.ftGovernanceLoading) return;
    state.ftGovernanceLoading = true;

    const btn = byId('btn-ft-governance-refresh');
    if (manual) {
      setBusy(btn, true, L('Refreshing…', 'กำลังรีเฟรช…'));
    }

    try {
      const [govRes, recRes] = await Promise.allSettled([
        api('/api/finetune/governance'),
        api('/api/finetune/recommend-from-brain', {
          method: 'POST',
          body: { format: 'rag_sft' },
        }),
      ]);

      if (recRes.status === 'fulfilled' && recRes.value && typeof recRes.value === 'object') {
        state.ftBrainRec = recRes.value;
      }

      if (govRes.status === 'fulfilled') {
        const data = govRes.value;
        const recs = Array.isArray(data)
          ? data
          : Array.isArray(data && data.recommendations)
            ? data.recommendations
            : [];
        state.ftGovernanceRecs = recs;
        state.ftGovernanceLoaded = true;
        state.ftGovernanceError = null;
      } else {
        const err = govRes.reason;
        state.ftGovernanceError = err && err.message ? String(err.message) : String(err || 'Unknown error');
        if (manual) {
          toast(
            L('Could not load governance recommendations: ', 'โหลดคำแนะนำธรรมาภิบาลไม่สำเร็จ: ') +
              state.ftGovernanceError,
            'error'
          );
        }
      }

      renderFinetuneGovernance();
    } finally {
      state.ftGovernanceLoading = false;
      if (manual) {
        setBusy(btn, false);
      }
    }
  }

  function renderFinetuneGovernance() {
    const panel = byId('ft-governance-panel');
    if (!panel) return;

    if (!isLiveMode()) {
      panel.innerHTML =
        '<p class="empty-state">' +
        esc(
          L(
            'Static Mode — run panyaforge serve to inspect fine-tuning governance readiness.',
            'โหมดรายงานนิ่ง — รัน panyaforge serve เพื่อตรวจสอบความพร้อมด้านธรรมาภิบาลการไฟน์จูน'
          )
        ) +
        '</p>';
      return;
    }

    const badgeHtml =
      state.ftBrainRec && state.ftBrainRec.license_governance
        ? renderLicenseGovernanceBadge(state.ftBrainRec.license_governance, state.ftBrainRec)
        : '';

    if (state.ftGovernanceError) {
      panel.innerHTML =
        badgeHtml +
        '<div class="callout callout-warn">' +
        esc(L('Could not load governance recommendations: ', 'โหลดคำแนะนำธรรมาภิบาลไม่สำเร็จ: ')) +
        esc(state.ftGovernanceError) +
        '</div>';
      return;
    }

    if (!state.ftGovernanceLoaded && state.ftGovernanceRecs.length === 0) {
      panel.innerHTML =
        badgeHtml +
        '<p class="empty-state">' +
        esc(L('Checking governance readiness…', 'กำลังตรวจสอบความพร้อมด้านธรรมาภิบาล…')) +
        '</p>';
      return;
    }

    if (state.ftGovernanceRecs.length === 0) {
      panel.innerHTML =
        badgeHtml +
        '<div class="callout callout-ok">' +
        esc(
          L(
            'All governance checks look clean — no pending actions required.',
            'ผ่านการตรวจธรรมาภิบาลครบถ้วน ไม่มีรายการค้างที่ต้องดำเนินการ'
          )
        ) +
        '</div>';
      return;
    }

    const lang = getLang();
    const cardsHtml = state.ftGovernanceRecs
      .map((item) => {
        if (!item || typeof item !== 'object') return '';
        const title =
          lang === 'th'
            ? item.title_th || item.title_en || item.title || item.id || L('Governance Item', 'รายการธรรมาภิบาล')
            : item.title_en || item.title_th || item.title || item.id || L('Governance Item', 'รายการธรรมาภิบาล');
        const what =
          lang === 'th'
            ? item.what_th || item.what_en || item.description || ''
            : item.what_en || item.what_th || item.description || '';
        const next =
          lang === 'th'
            ? item.next_th || item.next_en || item.action || ''
            : item.next_en || item.next_th || item.action || '';
        const category = item.category || 'governance';
        const statusBadge = governanceStatusPillHtml(item.status);

        const metricTags = [];
        if (item.metrics && typeof item.metrics === 'object') {
          Object.keys(item.metrics).forEach((key) => {
            const val = item.metrics[key];
            if (typeof val === 'number' || typeof val === 'boolean') {
              metricTags.push('<span class="mini-tag">' + esc(key + ': ' + String(val)) + '</span>');
            }
          });
        }

        return (
          '<div class="card" style="margin-bottom:10px;padding:12px 14px;">' +
          '<div class="card-head" style="margin-bottom:6px;gap:8px;flex-wrap:wrap;">' +
          '<div>' +
          '<strong>' +
          esc(title) +
          '</strong>' +
          (item.id ? ' <span class="mini-tag">' + esc(item.id) + '</span>' : '') +
          '</div>' +
          '<div class="card-tags">' +
          '<span class="pill pill-accent">' +
          esc(category) +
          '</span>' +
          statusBadge +
          '</div>' +
          '</div>' +
          (what ? '<p class="card-desc" style="margin:4px 0 6px;">' + esc(what) + '</p>' : '') +
          (next
            ? '<div class="card-sub" style="margin-top:4px;"><strong>' +
              esc(L('Next action:', 'ขั้นตอนถัดไป:')) +
              '</strong> ' +
              esc(next) +
              '</div>'
            : '') +
          (metricTags.length
            ? '<div class="card-tags" style="margin-top:8px;">' + metricTags.join(' ') + '</div>'
            : '') +
          '</div>'
        );
      })
      .join('');

    panel.innerHTML = badgeHtml + cardsHtml;
  }

  // ---------------------------------------------------------------------------
  // Fine-Tuning Jobs, Live SSE Stream & Logs
  // ---------------------------------------------------------------------------

  function updateFinetuneJobsBadge() {
    const activeCount = state.ftJobs.filter((j) => isActiveStatus(j.status)).length;
    const title = L(
      activeCount + ' active fine-tuning job(s)',
      'งานเทรนที่กำลังทำงาน ' + activeCount + ' งาน'
    );
    updateTabBadge('badge-ft-jobs', activeCount, title);
  }

  function upsertFinetuneJob(job) {
    if (!job || !job.id) return;
    const idx = state.ftJobs.findIndex((j) => j.id === job.id);
    if (idx >= 0) {
      state.ftJobs[idx] = job;
    } else {
      state.ftJobs.unshift(job);
    }
    state.ftJobs.sort((a, b) => String(b.started_at || '').localeCompare(String(a.started_at || '')));
    updateFinetuneJobsBadge();
  }

  async function refreshFinetuneJobs() {
    if (!isLiveMode()) return;
    try {
      const data = await api('/api/finetune/jobs');
      const jobs = Array.isArray(data) ? data : Array.isArray(data && data.jobs) ? data.jobs : [];
      state.ftJobs = jobs;
      renderFinetuneJobs();
      syncFinetunePolling();
    } catch (_err) {
      // Quietly tolerate transient polling errors
    }
  }

  async function fetchFinetuneJobLogs(jobId) {
    if (!jobId || !isLiveMode()) return;
    state.ftSelectedJobId = jobId;
    renderFinetuneJobs();
    const logEl = byId('ft-job-logs');
    try {
      const data = await api('/api/finetune/jobs/' + encodeURIComponent(jobId) + '/logs?tail=300');
      const lines = Array.isArray(data)
        ? data
        : Array.isArray(data && data.lines)
          ? data.lines
          : Array.isArray(data && data.logs)
            ? data.logs
            : [];
      state.ftJobLogs = lines;
      if (logEl) {
        const atBottom = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 40;
        logEl.innerHTML =
          '<span class="log-ok">[' +
          esc(L('Job Logs', 'ล็อกงานเทรน')) +
          ': ' +
          esc(jobId) +
          ']</span>\n' +
          renderLogLinesHtml(lines);
        if (atBottom) {
          logEl.scrollTop = logEl.scrollHeight;
        }
      }
      syncFinetunePolling();
    } catch (err) {
      if (logEl) {
        logEl.innerHTML = '<span class="log-err">' + esc(L('Failed to load logs: ', 'โหลดล็อกไม่สำเร็จ: ') + err.message) + '</span>';
      }
    }
  }

  async function handleLaunchFinetuneJob() {
    const btn = byId('btn-ft-launch');
    const cfg = buildFinetuneConfig();
    if (!cfg.base_model) {
      toast(L('Please enter a base model before launching training.', 'กรุณาระบุโมเดลตั้งต้นก่อนเริ่มเทรน'), 'warn');
      return;
    }

    setBusy(btn, true, L('Launching…', 'กำลังเริ่มงานเทรน…'));
    try {
      const created = await api('/api/finetune/jobs', { method: 'POST', body: cfg });
      const job = created && created.job ? created.job : created;
      if (job && job.id) {
        upsertFinetuneJob(job);
        state.ftSelectedJobId = job.id;
        renderFinetuneJobs();
        connectFinetuneSse();
        syncFinetunePolling();
        await fetchFinetuneJobLogs(job.id);
        toast(L('Training job started: ', 'เริ่มงานเทรนแล้ว: ') + job.id, 'success');
      } else {
        await refreshFinetuneJobs();
      }
    } catch (err) {
      toast(L('Failed to launch job: ', 'เริ่มงานเทรนไม่สำเร็จ: ') + err.message, 'error');
    } finally {
      setBusy(btn, false);
    }
  }

  async function handleCancelFinetuneJob(jobId) {
    if (!jobId) return;
    try {
      await api('/api/finetune/jobs/' + encodeURIComponent(jobId) + '/cancel', { method: 'POST' });
      toast(L('Cancellation requested for ', 'ส่งคำสั่งยกเลิกงาน ') + jobId, 'warn');
      await refreshFinetuneJobs();
      if (state.ftSelectedJobId === jobId) {
        await fetchFinetuneJobLogs(jobId);
      }
    } catch (err) {
      toast(L('Cancel failed: ', 'ยกเลิกไม่สำเร็จ: ') + err.message, 'error');
    }
  }

  function renderFinetuneJobs() {
    updateFinetuneJobsBadge();
    const listEl = byId('ft-jobs-list');
    if (!listEl) return;

    if (!state.ftJobs || state.ftJobs.length === 0) {
      listEl.innerHTML =
        '<p class="empty-state">' +
        esc(L('No fine-tuning jobs launched yet.', 'ยังไม่มีงานไฟน์จูนที่เริ่มทำงาน')) +
        '</p>';
      return;
    }

    listEl.innerHTML = state.ftJobs
      .map((job) => {
        const cfg = job.config || {};
        const status = String(job.status || 'queued').toLowerCase();
        const active = isActiveStatus(status);
        const pct = Math.max(0, Math.min(100, Number(job.progress_pct || 0)));
        const stepStr =
          job.total_steps && job.total_steps > 0
            ? String(job.current_step || 0) + ' / ' + String(job.total_steps)
            : String(job.current_step || 0);
        const lossStr =
          job.last_loss !== null && job.last_loss !== undefined && Number.isFinite(Number(job.last_loss))
            ? Number(job.last_loss).toFixed(4)
            : '—';
        const fillCls =
          status === 'completed'
            ? 'progress-fill done'
            : status === 'failed'
              ? 'progress-fill error'
              : active && pct === 0
                ? 'progress-fill indeterminate'
                : 'progress-fill';
        const isSelected = job.id === state.ftSelectedJobId;

        return (
          '<div class="card' +
          (isSelected ? ' selected' : '') +
          '" style="margin-bottom:10px;padding:12px 14px;">' +
          '<div class="card-head">' +
          '<div>' +
          '<strong style="font-family:var(--font-mono);font-size:14px;">' +
          esc(job.id) +
          '</strong>' +
          (cfg.dry_run ? ' <span class="pill pill-warn">dry-run</span>' : '') +
          '<div class="card-sub">' +
          esc((cfg.paradigm || 'sft') + ' · ' + (cfg.backend || 'mlx') + ' · ' + (cfg.method || 'qlora')) +
          (cfg.base_model ? ' · <code>' + esc(cfg.base_model) + '</code>' : '') +
          '</div>' +
          '</div>' +
          '<div class="card-tags">' +
          statusPillHtml(status) +
          (job.pid ? '<span class="mini-tag">PID ' + esc(job.pid) + '</span>' : '') +
          '</div>' +
          '</div>' +
          '<div class="progress-wrap" style="margin:10px 0;">' +
          '<div class="progress-head">' +
          '<span>' +
          esc(L('Step', 'สเต็ป')) +
          ': <strong>' +
          esc(stepStr) +
          '</strong> · ' +
          esc(L('Loss', 'ค่า Loss')) +
          ': <strong>' +
          esc(lossStr) +
          '</strong></span>' +
          '<span>' +
          esc(pct.toFixed(1) + '%') +
          (job.started_at ? ' · ' + esc(formatTimestamp(job.started_at)) : '') +
          '</span>' +
          '</div>' +
          '<div class="progress-track"><div class="' +
          fillCls +
          '" style="width:' +
          esc(active && pct === 0 ? '100%' : pct.toFixed(1) + '%') +
          ';"></div></div>' +
          '</div>' +
          (job.error
            ? '<div class="callout callout-bad" style="margin:8px 0;font-size:13px;">' + esc(job.error) + '</div>'
            : '') +
          '<div class="card-actions">' +
          '<div class="card-sub">' +
          (job.log_path ? '<code>' + esc(job.log_path) + '</code>' : '') +
          '</div>' +
          '<div class="card-tags">' +
          '<button type="button" class="btn btn-sm' +
          (isSelected ? ' btn-accent' : '') +
          '" data-ft-action="logs" data-job-id="' +
          esc(job.id) +
          '">' +
          esc(L('View Logs', 'ดูล็อก')) +
          '</button>' +
          (active
            ? '<button type="button" class="btn btn-sm btn-danger" data-ft-action="cancel" data-job-id="' +
              esc(job.id) +
              '">' +
              esc(L('Cancel', 'ยกเลิก')) +
              '</button>'
            : '') +
          '</div>' +
          '</div>' +
          '</div>'
        );
      })
      .join('');
  }

  function connectFinetuneSse() {
    if (!isLiveMode() || typeof EventSource === 'undefined') return;
    if (state.ftEventSource && state.ftEventSource.readyState !== EventSource.CLOSED) {
      return;
    }

    try {
      const es = new EventSource('/api/finetune/jobs/stream');
      const onJobEvent = (evt) => {
        if (!evt || !evt.data) return;
        try {
          const parsed = JSON.parse(evt.data);
          const job = parsed && parsed.job ? parsed.job : parsed;
          if (job && job.id) {
            upsertFinetuneJob(job);
            renderFinetuneJobs();
            if (state.ftSelectedJobId === job.id) {
              fetchFinetuneJobLogs(job.id);
            }
            syncFinetunePolling();
          }
        } catch (_parseErr) {
          // Ignore malformed keepalive frames
        }
      };

      es.onmessage = onJobEvent;
      es.addEventListener('job', onJobEvent);
      es.addEventListener('update', onJobEvent);
      es.onerror = () => {
        // Browser EventSource retries automatically; fallback polling keeps UI fresh
        syncFinetunePolling();
      };
      state.ftEventSource = es;
    } catch (_err) {
      // Fallback polling will handle updates
    }
  }

  function syncFinetunePolling() {
    const hasActive = state.ftJobs.some((j) => isActiveStatus(j.status));
    if (hasActive && !state.ftPollTimer) {
      state.ftPollTimer = setInterval(() => {
        refreshFinetuneJobs();
      }, 2500);
    } else if (!hasActive && state.ftPollTimer) {
      clearInterval(state.ftPollTimer);
      state.ftPollTimer = null;
    }

    const selectedJob = state.ftJobs.find((j) => j.id === state.ftSelectedJobId);
    const shouldPollLogs = Boolean(selectedJob && isActiveStatus(selectedJob.status));
    if (shouldPollLogs && !state.ftLogTimer) {
      state.ftLogTimer = setInterval(() => {
        if (state.ftSelectedJobId) {
          fetchFinetuneJobLogs(state.ftSelectedJobId);
        }
      }, 2200);
    } else if (!shouldPollLogs && state.ftLogTimer) {
      clearInterval(state.ftLogTimer);
      state.ftLogTimer = null;
    }
  }

  // ---------------------------------------------------------------------------
  // TAB 6: MULTI-PLATFORM DEPLOY & SERVING HUB (9 ENGINES)
  // ---------------------------------------------------------------------------

  async function loadDeployEngines() {
    if (state.deployEngines.length > 0) {
      // Immediate re-render on language toggle
      renderDeployHwBanner();
      renderDeployEngineGrid();
      if (state.deployLastPlan) renderDeployPlan(state.deployLastPlan);
      renderDeployServes();
    }

    if (!isLiveMode()) {
      renderDeployHwBanner();
      return;
    }

    try {
      const data = await api('/api/deploy/engines');
      const engines = Array.isArray(data) ? data : Array.isArray(data && data.engines) ? data.engines : [];
      state.deployEngines = engines;
      state.deployGpuProfiles = Array.isArray(data && data.gpu_profiles)
        ? data.gpu_profiles
        : state.deployGpuProfiles;
      state.deployRecommendedOrder = Array.isArray(data && data.recommended_order) ? data.recommended_order : [];
      state.deployHardware = (data && (data.hardware || data.hw)) || state.deployHardware;

      if (!state.deployHardware) {
        try {
          state.deployHardware = await api('/api/hardware');
        } catch (_hwErr) {
          // Non-fatal
        }
      }

      // Auto-select hardware-recommended engine on initial load if user hasn't picked one
      const sel = byId('deploy-engine-select');
      if (!state.deployEngineTouched) {
        const recEngine =
          (state.deployHardware && state.deployHardware.recommended_serve_engine) ||
          state.deployRecommendedOrder[0] ||
          (engines[0] && engines[0].id);
        if (recEngine) {
          const matchedOpt = sel ? selectOptionMatch(sel, recEngine) : null;
          const matchedEng = engines.find((e) => normalizeId(e.id) === normalizeId(recEngine));
          state.deploySelectedEngine = matchedOpt || (matchedEng && matchedEng.id) || recEngine;
        }
      } else if (sel && sel.value) {
        state.deploySelectedEngine = sel.value;
      }

      renderDeployHwBanner();
      renderDeployEngineGrid();
      if (state.deployLastPlan) renderDeployPlan(state.deployLastPlan);
    } catch (err) {
      const banner = byId('deploy-hw-banner');
      if (banner && !state.deployHardware) {
        banner.innerHTML =
          '<div class="callout callout-warn">' +
          esc(L('Could not load deployment engines: ', 'โหลดรายการเอนจินดีพลอยไม่สำเร็จ: ')) +
          esc(err.message) +
          '</div>';
      }
    }
  }

  function selectDeployEngine(engineId, userInitiated) {
    if (!engineId) return;
    if (userInitiated) state.deployEngineTouched = true;
    state.deploySelectedEngine = engineId;

    const sel = byId('deploy-engine-select');
    if (sel && Array.from(sel.options).some((o) => o.value === engineId)) {
      sel.value = engineId;
    }

    const grid = byId('deploy-engine-grid');
    if (grid) {
      grid.querySelectorAll('[data-deploy-engine]').forEach((card) => {
        const isSel = card.getAttribute('data-deploy-engine') === engineId;
        card.classList.toggle('selected', isSel);
        card.setAttribute('aria-pressed', isSel ? 'true' : 'false');
      });
    }

    renderDeployHwBanner();
  }

  function classifyPlatformBadge(platformText, engineId) {
    const p = String(platformText || '').toLowerCase();
    const eng = normalizeId(engineId);
    if (
      p.includes('nvidia') ||
      p.includes('cuda') ||
      p.includes('rtx') ||
      p.includes('hopper') ||
      p.includes('blackwell') ||
      p.includes('ada')
    ) {
      return 'plat-nvidia';
    }
    if (p.includes('apple') || p.includes('macos') || p.includes('metal') || p.includes('silicon') || p.includes('mlx')) {
      return 'plat-apple';
    }
    if (p.includes('rocm') || p.includes('amd') || p.includes('radeon')) {
      return 'plat-rocm';
    }
    if (
      p.includes('intel') ||
      p.includes('openvino') ||
      p.includes('arc') ||
      p.includes('xeon') ||
      p.includes('core ultra') ||
      (eng === 'openvino' && p.includes('npu'))
    ) {
      return 'plat-intel';
    }
    return '';
  }

  function renderEnginePlatformBadges(eng) {
    const platforms = Array.isArray(eng && eng.platforms) ? eng.platforms : [];
    const badges = [];
    let hasPlatClass = false;

    platforms.forEach((plat) => {
      const cls = classifyPlatformBadge(plat, eng && eng.id);
      if (cls) {
        hasPlatClass = true;
        badges.push('<span class="badge ' + cls + '">' + esc(plat) + '</span>');
      } else {
        badges.push('<span class="mini-tag">' + esc(plat) + '</span>');
      }
    });

    if (!hasPlatClass && eng) {
      if (eng.requires_nvidia_cuda) {
        badges.unshift('<span class="badge plat-nvidia">NVIDIA CUDA</span>');
      }
      if (eng.supports_apple_silicon) {
        badges.unshift('<span class="badge plat-apple">Apple Silicon</span>');
      }
      if (eng.supports_rocm) {
        badges.unshift('<span class="badge plat-rocm">AMD ROCm</span>');
      }
      if (normalizeId(eng.id) === 'openvino' || normalizeId(eng.id) === 'onnx_genai') {
        badges.unshift('<span class="badge plat-intel">Intel / CPU</span>');
      }
    }

    return badges.join('');
  }

  function renderDeployEngineGrid() {
    const grid = byId('deploy-engine-grid');
    if (!grid) return;

    if (state.deployEngines.length === 0) {
      grid.innerHTML =
        '<p class="empty-state">' +
        esc(L('No inference engines loaded yet.', 'ยังไม่มีรายการเอนจินสำหรับรันโมเดล')) +
        '</p>';
      return;
    }

    const lang = getLang();
    const cardsHtml = state.deployEngines
      .map((eng) => {
        const isSel = eng.id === state.deploySelectedEngine;
        const quants = Array.isArray(eng.quantizations) ? eng.quantizations : [];
        const desc = lang === 'th' ? eng.best_for_th || eng.best_for_en : eng.best_for_en || eng.best_for_th;

        const installBadge = eng.detected_locally
          ? '<span class="pill pill-ok">' + esc(L('Installed Locally', 'ติดตั้งแล้วในเครื่อง')) + '</span>'
          : '<span class="pill pill-dim">' + esc(L('Not Detected', 'ยังไม่พบในเครื่อง')) + '</span>';

        const loraBadge = eng.supports_lora_hotload
          ? '<span class="pill pill-accent">' + esc(L('LoRA Hot-Load', 'โหลด LoRA ทันที')) + '</span>'
          : '';

        const recBadge = eng.recommended_on_this_machine
          ? '<span class="pill pill-hf">★ ' + esc(L('Recommended', 'แนะนำ')) + '</span>'
          : '';

        return (
          '<button type="button" class="engine-card' +
          (isSel ? ' selected' : '') +
          '" data-deploy-engine="' +
          esc(eng.id) +
          '" aria-pressed="' +
          (isSel ? 'true' : 'false') +
          '" style="text-align:left;width:100%;display:flex;flex-direction:column;gap:8px;align-items:stretch;">' +
          '<div class="card-head">' +
          '<span class="card-title" style="font-size:16px;">' +
          esc(eng.name || eng.id) +
          '</span>' +
          '<span class="mini-tag">' +
          esc(eng.id) +
          '</span>' +
          '</div>' +
          '<div class="card-tags">' +
          recBadge +
          installBadge +
          loraBadge +
          '</div>' +
          '<div class="card-desc" style="font-size:13px;">' +
          esc(desc) +
          '</div>' +
          '<div class="card-tags">' +
          renderEnginePlatformBadges(eng) +
          '</div>' +
          (quants.length
            ? '<div class="card-sub" style="font-size:12px;">' +
              esc(L('Quant:', 'ควอนไทซ์:')) +
              ' ' +
              esc(quants.join(', ')) +
              '</div>'
            : '') +
          '</button>'
        );
      })
      .join('');

    grid.innerHTML = '<div class="card-grid card-grid-3" style="grid-column:1/-1;">' + cardsHtml + '</div>';
  }

  function buildDeployConfig() {
    const engineEl = byId('deploy-engine-select');
    const modelPathEl = byId('deploy-model-path');
    const adapterEl = byId('deploy-adapter-path');
    const servedNameEl = byId('deploy-served-name');
    const quantEl = byId('deploy-quant');
    const hostEl = byId('deploy-host');
    const gpuProfileEl = byId('deploy-gpu-profile');
    const loraEl = byId('deploy-lora');
    const prefixEl = byId('deploy-prefix-cache');
    const toolEl = byId('deploy-tool-call');

    const adapterRaw = adapterEl ? String(adapterEl.value || '').trim() : '';

    return {
      engine: (engineEl && engineEl.value) || state.deploySelectedEngine || 'vllm',
      model_path: ((modelPathEl && modelPathEl.value) || 'Qwen/Qwen2.5-7B-Instruct').trim(),
      adapter_path: adapterRaw ? adapterRaw : null,
      served_model_name: ((servedNameEl && servedNameEl.value) || 'panyaforge-model').trim() || 'panyaforge-model',
      quantization: (quantEl && quantEl.value) || 'auto',
      host: ((hostEl && hostEl.value) || '127.0.0.1').trim() || '127.0.0.1',
      port: intVal(byId('deploy-port'), 8000, 1, 65535),
      tensor_parallel: intVal(byId('deploy-tp'), 1, 1, 64),
      gpu_memory_utilization: floatVal(byId('deploy-gpu-mem'), 0.9, 0.1, 0.99),
      max_model_len: intVal(byId('deploy-max-len'), 8192, 256, 262144),
      gpu_profile: (gpuProfileEl && gpuProfileEl.value) || 'auto',
      enable_lora: loraEl ? Boolean(loraEl.checked) : true,
      enable_prefix_caching: prefixEl ? Boolean(prefixEl.checked) : true,
      enable_tool_calling: toolEl ? Boolean(toolEl.checked) : true,
    };
  }

  async function handleGenerateDeployPlan() {
    const btn = byId('btn-deploy-plan');
    const out = byId('deploy-plan-output');
    const cfg = buildDeployConfig();

    if (!cfg.model_path) {
      toast(L('Please enter a model path or HuggingFace repo ID.', 'กรุณาระบุพาธโมเดลหรือชื่อรีโป HuggingFace'), 'warn');
      return;
    }

    setBusy(btn, true, L('Generating plan…', 'กำลังสร้างแผนและไฟล์คอนฟิก…'));
    try {
      const plan = await api('/api/deploy/plan', {
        method: 'POST',
        body: Object.assign({}, cfg, { save_files: true }),
      });
      state.deployLastPlan = plan;
      renderDeployPlan(plan);
      refreshDeploySaved();
      toast(L('Deployment blueprint generated & configs saved!', 'สร้างแผนดีพลอยและบันทึกไฟล์คอนฟิกแล้ว!'), 'success');
    } catch (err) {
      if (out) {
        out.innerHTML =
          '<div class="callout callout-bad">' +
          esc(L('Plan generation failed: ', 'สร้างแผนดีพลอยไม่สำเร็จ: ')) +
          esc(err.message) +
          '</div>';
      }
      toast(L('Plan generation failed: ', 'สร้างแผนดีพลอยไม่สำเร็จ: ') + err.message, 'error');
    } finally {
      setBusy(btn, false);
    }
  }

  const FALLBACK_PROFILE_VRAM_GB = {
    rtx_3060_12g: 12,
    rtx_3090_24g: 24,
    rtx_4070_12g: 12,
    rtx_4090_24g: 24,
    rtx_5090_32g: 32,
    l40s_48g: 48,
    h100_80g: 80,
  };

  function resolveTargetVramCapacityGb(plan) {
    const targetText = String((plan && plan.target_hardware) || '');
    const tp = intVal(byId('deploy-tp'), 1, 1, 64);

    // 1. Explicit multi-GPU total in target_hardware (e.g. "x2 = 48 GB")
    const totalMatch = targetText.match(/=\s*(\d+(?:\.\d+)?)\s*GB/i);
    if (totalMatch) {
      const val = parseFloat(totalMatch[1]);
      if (Number.isFinite(val) && val > 0) return val;
    }

    // 2. Selected GPU profile from API catalog or known fallback table
    const profileEl = byId('deploy-gpu-profile');
    const profileId = normalizeId((profileEl && profileEl.value) || 'auto');
    if (profileId && profileId !== 'auto' && profileId !== 'cpu') {
      const catEntry = state.deployGpuProfiles.find((p) => normalizeId(p.id) === profileId);
      const perGpu =
        catEntry && Number.isFinite(Number(catEntry.vram_gb)) && Number(catEntry.vram_gb) > 0
          ? Number(catEntry.vram_gb)
          : FALLBACK_PROFILE_VRAM_GB[profileId] || 0;
      if (perGpu > 0) return perGpu * tp;
    }

    // 3. Explicit GB figure in target_hardware (e.g. "RTX 4090 (24 GB VRAM)" or "Unified (36 GB)")
    const singleMatch = targetText.match(/(\d+(?:\.\d+)?)\s*GB/i);
    if (singleMatch) {
      const val = parseFloat(singleMatch[1]);
      if (Number.isFinite(val) && val > 0) {
        return tp > 1 && !/\bx\s*\d+/i.test(targetText) ? val * tp : val;
      }
    }

    // 4. Detected local hardware
    const hw = state.deployHardware;
    if (hw) {
      const gpus = Array.isArray(hw.gpus) ? hw.gpus : [];
      if (profileId === 'apple_silicon' || (profileId === 'auto' && hw.is_apple_silicon)) {
        const appleGpu = gpus.find((g) => String(g.vendor || '').toLowerCase() === 'apple' && Number(g.vram_gb) > 0);
        if (appleGpu) return Number(appleGpu.vram_gb);
        if (Number(hw.system_ram_gb) > 0) return Number(hw.system_ram_gb) * 0.75;
      }
      if (profileId === 'cpu') {
        if (Number(hw.system_ram_gb) > 0) return Number(hw.system_ram_gb) * 0.75;
      }
      const validVrams = gpus
        .map((g) => Number(g.vram_gb || 0))
        .filter((v) => Number.isFinite(v) && v > 0)
        .sort((a, b) => b - a);
      if (validVrams.length > 0) {
        if (tp <= validVrams.length) {
          return validVrams.slice(0, tp).reduce((a, b) => a + b, 0);
        }
        return validVrams[0] * tp;
      }
      if (Number(hw.system_ram_gb) > 0) {
        return Number(hw.system_ram_gb) * 0.75;
      }
    }

    return 0;
  }

  function evaluateVramFit(plan) {
    const est = Number(plan && plan.estimated_vram_gb);
    const hasEst = Number.isFinite(est) && est > 0;
    const cap = resolveTargetVramCapacityGb(plan);
    const notesEn = Array.isArray(plan && plan.notes_en) ? plan.notes_en : [];
    const hasWarning = notesEn.some((n) => /vram warning|exceeds|out of memory|\boom\b/i.test(String(n)));

    let cls = 'vram-fit-ok';
    let barCls = 'progress-fill done';
    let label = L('Fits Comfortably', 'เพียงพอสบาย');
    let pct = null;

    if (hasEst && cap > 0) {
      pct = (est / cap) * 100;
      if (est > cap || pct > 95) {
        cls = 'vram-fit-over';
        barCls = 'progress-fill error';
        label = L('Over VRAM Budget', 'เกินความจุ VRAM');
      } else if (pct > 78 || hasWarning) {
        cls = 'vram-fit-tight';
        barCls = 'progress-fill';
        label = L('Tight VRAM Fit', 'VRAM ค่อนข้างแน่น');
      }
    } else if (hasEst) {
      if (hasWarning || est > 24) {
        cls = 'vram-fit-over';
        barCls = 'progress-fill error';
        label = L('High VRAM Requirement', 'ต้องใช้ VRAM สูง');
      } else if (est > 14) {
        cls = 'vram-fit-tight';
        barCls = 'progress-fill';
        label = L('Tight on 16–24 GB', 'แน่นบนการ์ด 16–24 GB');
      }
    }

    return { cls, barCls, label, est: hasEst ? est : null, cap: cap > 0 ? cap : null, pct };
  }

  function getSelectedProxyModelMeta() {
    const selectedId = String(state.deployProxyModel || 'panyaforge-graphrag').trim();
    return (
      PROXY_VIRTUAL_MODELS.find((m) => m.id === selectedId) ||
      PROXY_VIRTUAL_MODELS.find((m) => m.id === 'panyaforge-graphrag') ||
      PROXY_VIRTUAL_MODELS[0]
    );
  }

  function resolveProxyUpstreamUrl(plan) {
    const rawPlanEndpoint = plan && plan.openai_endpoint ? String(plan.openai_endpoint).trim() : '';
    if (rawPlanEndpoint) return rawPlanEndpoint;
    const activeServe = (state.deployServes || []).find(
      (s) => s && isActiveStatus(s.status) && s.openai_url && String(s.openai_url).trim()
    );
    if (activeServe) return String(activeServe.openai_url).trim();
    const port = intVal(byId('deploy-port'), 8000, 1, 65535);
    return 'http://127.0.0.1:' + String(port) + '/v1';
  }

  function ensureDeployProxyCard() {
    let card = byId('deploy-proxy-card');
    if (card) return card;
    const tab = byId('tab-deploy');
    if (!tab || typeof document === 'undefined') return null;
    card = document.createElement('article');
    card.id = 'deploy-proxy-card';
    card.className = 'card';
    const planOut = byId('deploy-plan-output');
    const planCard = planOut && planOut.closest ? planOut.closest('article.card') : null;
    if (planCard && planCard.parentNode === tab) {
      planCard.insertAdjacentElement('afterend', card);
    } else {
      tab.appendChild(card);
    }
    return card;
  }

  function renderProxyTestResultHtml() {
    const res = state.deployProxyResult;
    if (!res) return '';
    if (!res.ok) {
      return (
        '<div class="callout callout-bad" style="margin-top:8px;">' +
        '<strong>' +
        esc(L('Proxy test failed', 'ทดสอบพร็อกซีไม่สำเร็จ')) +
        ' (' +
        esc(res.model || '') +
        '):</strong> ' +
        esc(res.error || L('Unknown error', 'ข้อผิดพลาดไม่ทราบสาเหตุ')) +
        '</div>'
      );
    }
    const citations = Array.isArray(res.citations) ? res.citations : [];
    const citationHtml =
      citations.length > 0
        ? '<div class="card-tags" style="margin-top:6px;flex-wrap:wrap;">' +
          citations
            .slice(0, 5)
            .map((c, idx) => {
              const title =
                (c && (c.title || c.source_title || c.source_id || c.doc_id || c.path)) ||
                '#' + String(idx + 1);
              const score =
                c && c.score != null && c.score !== '' && Number.isFinite(Number(c.score))
                  ? ' (' + Number(c.score).toFixed(2) + ')'
                  : '';
              return '<span class="mini-tag">' + esc('[' + String(idx + 1) + '] ' + title + score) + '</span>';
            })
            .join('') +
          '</div>'
        : '';

    return (
      '<div class="callout callout-ok" style="margin-top:8px;">' +
      '<div class="card-head" style="margin-bottom:6px;">' +
      '<strong>' +
      esc(L('Proxy Response', 'ผลลัพธ์จากพร็อกซี')) +
      '</strong>' +
      '<div class="card-tags">' +
      '<span class="pill pill-accent">' +
      esc(res.model || '') +
      '</span>' +
      (res.mode ? '<span class="pill pill-ok">' + esc(res.mode) + '</span>' : '') +
      (res.upstreamMode ? '<span class="mini-tag">' + esc(res.upstreamMode) + '</span>' : '') +
      (Number.isFinite(res.chunksIncluded)
        ? '<span class="mini-tag">' +
          esc(String(res.chunksIncluded) + ' ' + L('chunks', 'ชิ้นข้อมูล')) +
          '</span>'
        : '') +
      (Number.isFinite(res.latencyMs)
        ? '<span class="mini-tag">' + esc(String(res.latencyMs) + ' ms') + '</span>'
        : '') +
      '</div>' +
      '</div>' +
      '<pre style="max-height:180px;overflow:auto;white-space:pre-wrap;"><code>' +
      esc(res.content || '') +
      '</code></pre>' +
      citationHtml +
      '</div>'
    );
  }

  function renderRagProxyCard(plan) {
    resetCopyNamespace('deploy_proxy_');
    const upstreamUrl = resolveProxyUpstreamUrl(plan);
    const originBase =
      typeof window !== 'undefined' && window.location && /^https?:$/i.test(window.location.protocol)
        ? window.location.origin
        : 'http://127.0.0.1:7860';
    const proxyEndpoint = originBase + '/v1/chat/completions';
    const proxyBaseUrl = originBase + '/v1';
    const selected = getSelectedProxyModelMeta();
    const modelId = selected.id;
    const queryText = String(state.deployProxyQuery || 'Summarize key facts from my Second Brain').trim() ||
      'Summarize key facts from my Second Brain';

    const payloadJson = JSON.stringify(
      {
        model: modelId,
        upstream_base_url: upstreamUrl,
        messages: [{ role: 'user', content: queryText }],
      },
      null,
      2
    );
    const safeShellPayload = payloadJson.replace(/'/g, "'\\''");
    const curlSnippet =
      'curl -s ' +
      proxyEndpoint +
      ' \\\n' +
      '  -H "Content-Type: application/json" \\\n' +
      "  -d '" +
      safeShellPayload +
      "'";

    const pySnippet =
      'from openai import OpenAI\n\n' +
      'client = OpenAI(base_url="' +
      proxyBaseUrl +
      '", api_key="panyaforge-local")\n' +
      'resp = client.chat.completions.create(\n' +
      '    model=' +
      JSON.stringify(modelId) +
      ',\n' +
      '    messages=[{"role": "user", "content": ' +
      JSON.stringify(queryText) +
      '}],\n' +
      '    extra_body={"upstream_base_url": ' +
      JSON.stringify(upstreamUrl) +
      '},\n' +
      ')\n' +
      'print(resp.choices[0].message.content)';

    const modelPillsHtml = PROXY_VIRTUAL_MODELS.map((m) => {
      const isSelected = m.id === modelId;
      const isBeyond = m.group === 'beyond';
      const btnCls = isSelected
        ? 'btn btn-sm btn-accent'
        : isBeyond
          ? 'btn btn-sm btn-secondary'
          : 'btn btn-sm btn-ghost';
      const titleText = L(m.descEn, m.descTh);
      return (
        '<button type="button" class="' +
        esc(btnCls) +
        '" data-proxy-model="' +
        esc(m.id) +
        '" aria-pressed="' +
        (isSelected ? 'true' : 'false') +
        '" title="' +
        esc(titleText) +
        '">' +
        esc(m.id) +
        (isBeyond ? ' ★' : '') +
        '</button>'
      );
    }).join('');

    const modelOptionsHtml = PROXY_VIRTUAL_MODELS.map((m) => {
      const label = m.id + ' — ' + L(m.badgeEn, m.badgeTh);
      return (
        '<option value="' +
        esc(m.id) +
        '"' +
        (m.id === modelId ? ' selected' : '') +
        '>' +
        esc(label) +
        '</option>'
      );
    }).join('');

    const selectedDesc = L(selected.descEn, selected.descTh);
    const selectedBadge = L(selected.badgeEn, selected.badgeTh);

    return (
      '<div class="card-head" style="margin-bottom:8px;">' +
      '<div>' +
      '<h3>' +
      esc(
        L(
          'OpenAI-Compatible Second Brain Proxy & Virtual Models',
          'พร็อกซี OpenAI-Compatible และโมเดลเสมือนของ Second Brain'
        )
      ) +
      '</h3>' +
      '<div class="card-sub" style="margin-top:2px;">' +
      esc(
        L(
          'Route requests through ' +
            proxyEndpoint +
            ' with standard RAG/GraphRAG or Beyond-Paper virtual models (Agentic, RAPTOR, Architect, Budget, Hippo v5, Prospective).',
          'ส่งคำขอผ่าน ' +
            proxyEndpoint +
            ' ด้วยโมเดลเสมือน RAG/GraphRAG มาตรฐาน หรือโมเดล Beyond-Paper (Agentic, RAPTOR, Architect, Budget, Hippo v5, Prospective)'
        )
      ) +
      '</div>' +
      '</div>' +
      '<div class="card-tags">' +
      '<span class="pill pill-accent">' +
      esc(modelId) +
      '</span>' +
      '<span class="pill ' +
      (selected.group === 'beyond' ? 'pill-ok' : 'pill-dim') +
      '">' +
      esc(selectedBadge) +
      '</span>' +
      '</div>' +
      '</div>' +
      '<div class="callout rag-proxy-card" style="margin-top:6px;">' +
      '<div class="card-tags" role="group" aria-label="' +
      esc(L('Virtual Proxy Models', 'โมเดลพร็อกซีเสมือน')) +
      '" style="flex-wrap:wrap;gap:6px;">' +
      modelPillsHtml +
      '</div>' +
      '<div class="form-grid" style="margin-top:4px;">' +
      '<div class="field">' +
      '<label for="deploy-proxy-model-select">' +
      esc(L('Virtual Proxy Model', 'โมเดลพร็อกซีเสมือน')) +
      '</label>' +
      '<select id="deploy-proxy-model-select">' +
      modelOptionsHtml +
      '</select>' +
      '</div>' +
      '<div class="field field-wide">' +
      '<label for="deploy-proxy-query">' +
      esc(L('Test Prompt (POST /v1/chat/completions)', 'ข้อความทดสอบ (POST /v1/chat/completions)')) +
      '</label>' +
      '<input type="text" id="deploy-proxy-query" value="' +
      esc(queryText) +
      '" placeholder="' +
      esc(L('Ask your Second Brain…', 'ถามความรู้จาก Second Brain…')) +
      '" autocomplete="off">' +
      '</div>' +
      '</div>' +
      '<div class="card-actions" style="margin-top:2px;flex-wrap:wrap;gap:8px;">' +
      '<div class="card-sub">' +
      '<strong>' +
      esc(selected.mode) +
      ':</strong> ' +
      esc(selectedDesc) +
      '</div>' +
      '<div class="card-tags">' +
      '<label class="check-item" for="deploy-proxy-dry-run" style="margin:0;">' +
      '<input type="checkbox" id="deploy-proxy-dry-run"' +
      (state.deployProxyDryRun ? ' checked' : '') +
      '>' +
      '<span>' +
      esc(L('Dry-Run (retrieval only)', 'โหมด Dry-Run (คืนเฉพาะบริบท)')) +
      '</span>' +
      '</label>' +
      '<button type="button" id="btn-deploy-proxy-test" class="btn btn-sm btn-primary"' +
      (state.deployProxyTesting ? ' disabled aria-busy="true"' : '') +
      '>' +
      esc(
        state.deployProxyTesting
          ? L('Testing…', 'กำลังทดสอบ…')
          : L('Test Virtual Model', 'ทดสอบโมเดลเสมือน')
      ) +
      '</button>' +
      renderCopyBtn('deploy_proxy_', curlSnippet, 'Copy curl', 'คัดลอก curl', 'btn-ghost') +
      '</div>' +
      '</div>' +
      renderProxyTestResultHtml() +
      '<div class="code-block" style="margin-top:4px;margin-bottom:4px;">' +
      renderCopyBtn('deploy_proxy_', curlSnippet, 'Copy', 'คัดลอก', 'copy-btn') +
      '<pre><code>' +
      esc(curlSnippet) +
      '</code></pre>' +
      '</div>' +
      '<details style="margin-top:2px;">' +
      '<summary>' +
      esc(L('OpenAI Python SDK snippet', 'ตัวอย่างโค้ด OpenAI Python SDK')) +
      '</summary>' +
      '<div class="code-block" style="margin-top:8px;">' +
      renderCopyBtn('deploy_proxy_', pySnippet, 'Copy SDK', 'คัดลอก SDK', 'copy-btn') +
      '<pre><code>' +
      esc(pySnippet) +
      '</code></pre>' +
      '</div>' +
      '</details>' +
      '</div>'
    );
  }

  function renderRagProxySection(plan) {
    const card = ensureDeployProxyCard();
    if (!card) return;
    card.innerHTML = renderRagProxyCard(plan !== undefined ? plan : state.deployLastPlan);
  }

  function selectProxyVirtualModel(modelId) {
    const target = String(modelId || '').trim();
    const matched = PROXY_VIRTUAL_MODELS.find((m) => m.id === target);
    if (!matched) return;
    state.deployProxyModel = matched.id;
    renderRagProxySection(state.deployLastPlan);
  }

  async function handleTestProxyModel() {
    if (state.deployProxyTesting) return;
    if (!isLiveMode()) {
      toast(
        L(
          'Static Mode — run panyaforge serve to test virtual proxy models live.',
          'โหมดรายงานนิ่ง — รัน panyaforge serve เพื่อทดสอบโมเดลพร็อกซีเสมือนแบบสด'
        ),
        'warn'
      );
      return;
    }

    const queryInput = byId('deploy-proxy-query');
    const dryRunEl = byId('deploy-proxy-dry-run');
    const query =
      ((queryInput && queryInput.value) || state.deployProxyQuery || 'Summarize key facts from my Second Brain').trim() ||
      'Summarize key facts from my Second Brain';
    const dryRun = dryRunEl ? Boolean(dryRunEl.checked) : Boolean(state.deployProxyDryRun);
    const selected = getSelectedProxyModelMeta();
    const upstreamUrl = resolveProxyUpstreamUrl(state.deployLastPlan);

    state.deployProxyQuery = query;
    state.deployProxyDryRun = dryRun;
    state.deployProxyTesting = true;
    renderRagProxySection(state.deployLastPlan);

    try {
      const payload = {
        model: selected.id,
        messages: [{ role: 'user', content: query }],
        dry_run: dryRun,
      };
      if (!dryRun && upstreamUrl) {
        payload.upstream_base_url = upstreamUrl;
      }

      const data = await api('/v1/chat/completions', {
        method: 'POST',
        body: payload,
      });

      const pfCtx = (data && data.panyaforge_context) || {};
      const choiceMsg =
        data &&
        Array.isArray(data.choices) &&
        data.choices[0] &&
        data.choices[0].message &&
        data.choices[0].message.content;

      state.deployProxyResult = {
        ok: true,
        model: (data && data.model) || selected.id,
        mode: pfCtx.mode || pfCtx.retrieved_mode || selected.mode,
        upstreamMode: pfCtx.upstream_mode || (dryRun ? 'dry_run' : 'upstream'),
        latencyMs:
          pfCtx.latency_ms != null && pfCtx.latency_ms !== '' && Number.isFinite(Number(pfCtx.latency_ms))
            ? Number(pfCtx.latency_ms)
            : null,
        chunksIncluded:
          pfCtx.chunks_included != null &&
          pfCtx.chunks_included !== '' &&
          Number.isFinite(Number(pfCtx.chunks_included))
            ? Number(pfCtx.chunks_included)
            : null,
        citations: Array.isArray(pfCtx.citations) ? pfCtx.citations : [],
        content: choiceMsg ? String(choiceMsg) : JSON.stringify(data, null, 2),
      };

      toast(
        L('Virtual proxy responded via ', 'พร็อกซีเสมือนตอบกลับผ่าน ') + state.deployProxyResult.model,
        'success'
      );
    } catch (err) {
      state.deployProxyResult = {
        ok: false,
        model: selected.id,
        error: err && err.message ? String(err.message) : String(err),
      };
      toast(L('Proxy test failed: ', 'ทดสอบพร็อกซีไม่สำเร็จ: ') + state.deployProxyResult.error, 'error');
    } finally {
      state.deployProxyTesting = false;
      renderRagProxySection(state.deployLastPlan);
    }
  }

  function renderDeployPlan(plan) {
    const out = byId('deploy-plan-output');
    if (!out || !plan) return;

    resetCopyNamespace('deploy_plan_');
    const lang = getLang();
    const fit = evaluateVramFit(plan);
    const vramBadgeLabel =
      fit.est !== null
        ? fit.cap !== null
          ? '~' + fit.est.toFixed(1) + ' / ' + fit.cap.toFixed(1) + ' GB VRAM · ' + fit.label
          : '~' + fit.est.toFixed(1) + ' GB VRAM · ' + fit.label
        : 'VRAM N/A';

    const quantCmds = Array.isArray(plan.quantize_commands) ? plan.quantize_commands.filter(Boolean) : [];
    const configEntries =
      plan.config_files && typeof plan.config_files === 'object' ? Object.entries(plan.config_files) : [];
    const notesEn = Array.isArray(plan.notes_en) ? plan.notes_en : [];
    const notesTh = Array.isArray(plan.notes_th) ? plan.notes_th : [];

    // 1. Header with Target Hardware & VRAM Fit colored badge
    let html =
      '<div class="card-head" style="margin-bottom:12px;">' +
      '<div>' +
      '<h4 class="card-title">' +
      esc(plan.title || plan.engine || 'Deployment Blueprint') +
      '</h4>' +
      '</div>' +
      '<div class="card-tags">' +
      '<span class="pill pill-accent">' +
      esc(plan.engine || '') +
      '</span>' +
      '<span class="pill pill-dim">' +
      esc(plan.target_hardware || L('Auto Hardware', 'ฮาร์ดแวร์อัตโนมัติ')) +
      '</span>' +
      '<span class="badge ' +
      esc(fit.cls) +
      '">' +
      esc(vramBadgeLabel) +
      '</span>' +
      '</div>' +
      '</div>';

    // 1b. VRAM Fit utilization bar
    if (fit.est !== null && fit.cap !== null && fit.pct !== null) {
      const clampedPct = Math.max(2, Math.min(100, fit.pct));
      html +=
        '<div class="progress-wrap" style="margin-bottom:14px;">' +
        '<div class="progress-head">' +
        '<span><span class="badge ' +
        esc(fit.cls) +
        '">' +
        esc(fit.label) +
        '</span></span>' +
        '<span>' +
        esc(
          '~' +
            fit.est.toFixed(1) +
            ' GB / ' +
            fit.cap.toFixed(1) +
            ' GB (' +
            Math.round(fit.pct) +
            '%)'
        ) +
        '</span>' +
        '</div>' +
        '<div class="progress-track"><div class="' +
        esc(fit.barCls) +
        '" style="width:' +
        esc(clampedPct.toFixed(1) + '%') +
        ';"></div></div>' +
        '</div>';
    }

    // 2. OpenAI-Compatible API Endpoint URL
    if (plan.openai_endpoint) {
      html +=
        '<div class="callout callout-ok" style="margin-bottom:12px;display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">' +
        '<div>' +
        '<strong>' +
        esc(L('OpenAI-Compatible Endpoint:', 'ปลายทาง OpenAI-Compatible API:')) +
        '</strong> ' +
        '<code>' +
        esc(plan.openai_endpoint) +
        '</code>' +
        '</div>' +
        renderCopyBtn('deploy_plan_', plan.openai_endpoint, 'Copy URL', 'คัดลอก URL', 'btn-ghost') +
        '</div>';
    }

    // 3. Quantization & Build Commands
    if (quantCmds.length > 0) {
      const blocks = quantCmds
        .map(
          (cmd) =>
            '<div class="code-block" style="margin-bottom:8px;">' +
            renderCopyBtn('deploy_plan_', cmd, 'Copy', 'คัดลอก', 'copy-btn') +
            '<pre><code>' +
            esc(cmd) +
            '</code></pre>' +
            '</div>'
        )
        .join('');
      html +=
        '<div style="margin-bottom:14px;">' +
        '<div class="card-head" style="margin-bottom:6px;">' +
        '<strong>' +
        esc(L('Quantization & Build Commands', 'คำสั่งควอนไทซ์และบิลด์โมเดล')) +
        '</strong>' +
        (quantCmds.length > 1
          ? renderCopyBtn('deploy_plan_', quantCmds.join('\n'), 'Copy All', 'คัดลอกทั้งหมด', 'btn-ghost')
          : '') +
        '</div>' +
        blocks +
        '</div>';
    }

    // 4. Serve Command
    if (plan.serve_command) {
      html +=
        '<div style="margin-bottom:14px;">' +
        '<div class="card-sub" style="margin-bottom:6px;font-weight:700;">' +
        esc(L('Serve Command', 'คำสั่งรันเซิร์ฟเวอร์โมเดล')) +
        '</div>' +
        '<div class="code-block">' +
        renderCopyBtn('deploy_plan_', plan.serve_command, 'Copy', 'คัดลอก', 'copy-btn') +
        '<pre><code>' +
        esc(plan.serve_command) +
        '</code></pre>' +
        '</div>' +
        '</div>';
    }

    // 5. Docker Command (RTX --gpus all / NGC TensorRT-LLM / SGLang / vLLM / ROCm)
    if (plan.docker_command) {
      html +=
        '<div style="margin-bottom:14px;">' +
        '<div class="card-sub" style="margin-bottom:6px;font-weight:700;">' +
        esc(L('Docker Command (GPU / NGC / ROCm)', 'คำสั่ง Docker (GPU / NGC / ROCm)')) +
        '</div>' +
        '<div class="code-block">' +
        renderCopyBtn('deploy_plan_', plan.docker_command, 'Copy Docker', 'คัดลอก Docker', 'copy-btn') +
        '<pre><code>' +
        esc(plan.docker_command) +
        '</code></pre>' +
        '</div>' +
        '</div>';
    }

    // 6. Generated Config Files + Saved Directory Path
    if (plan.saved_dir || configEntries.length > 0) {
      html += '<div style="margin-bottom:14px;">';
      html +=
        '<div class="card-head" style="margin-bottom:8px;">' +
        '<strong>' +
        esc(L('Generated Config Files & Launch Scripts', 'ไฟล์คอนฟิกและสคริปต์ที่สร้างขึ้น')) +
        ' (' +
        esc(configEntries.length) +
        ')</strong>' +
        (plan.saved_dir
          ? '<div class="card-tags">' +
            '<span class="mini-tag" title="' +
            esc(plan.saved_dir) +
            '">' +
            esc(L('Saved:', 'บันทึกไว้ที่:')) +
            ' ' +
            esc(plan.saved_dir) +
            '</span>' +
            renderCopyBtn('deploy_plan_', plan.saved_dir, 'Copy Dir', 'คัดลอกพาธ', 'btn-ghost') +
            '</div>'
          : '') +
        '</div>';

      configEntries.forEach(([filename, content], idx) => {
        const openAttr = idx === 0 ? ' open' : '';
        html +=
          '<details' +
          openAttr +
          ' style="margin-bottom:8px;">' +
          '<summary>' +
          '<code>' +
          esc(filename) +
          '</code>' +
          '</summary>' +
          '<div class="code-block" style="margin-top:8px;">' +
          renderCopyBtn('deploy_plan_', content, 'Copy File', 'คัดลอกไฟล์', 'copy-btn') +
          '<pre><code>' +
          esc(content) +
          '</code></pre>' +
          '</div>' +
          '</details>';
      });
      html += '</div>';
    }

    // 7. Bilingual EN/TH Performance Notes
    const primaryNotes = lang === 'th' ? (notesTh.length ? notesTh : notesEn) : notesEn.length ? notesEn : notesTh;
    const secondaryNotes = lang === 'th' ? notesEn : notesTh;

    if (primaryNotes.length > 0 || secondaryNotes.length > 0) {
      html +=
        '<div class="callout" style="margin-top:10px;">' +
        '<strong>' +
        esc(L('Performance & Hardware Notes', 'คำแนะนำประสิทธิภาพและการปรับแต่งฮาร์ดแวร์')) +
        '</strong>';
      if (primaryNotes.length > 0) {
        html +=
          '<ul class="more" style="margin-top:6px;">' +
          primaryNotes.map((n) => '<li>' + esc(n) + '</li>').join('') +
          '</ul>';
      }
      if (secondaryNotes.length > 0 && secondaryNotes !== primaryNotes) {
        html +=
          '<details style="margin-top:8px;">' +
          '<summary>' +
          esc(lang === 'th' ? 'English Notes' : 'คำแนะนำภาษาไทย (TH)') +
          '</summary>' +
          '<ul class="more" style="margin-top:6px;">' +
          secondaryNotes.map((n) => '<li>' + esc(n) + '</li>').join('') +
          '</ul>' +
          '</details>';
      }
      html += '</div>';
    }

    out.innerHTML = html;

    // 8. Refresh OpenAI Proxy & Virtual Models card with this plan's upstream endpoint
    renderRagProxySection(plan);
  }

  // ---------------------------------------------------------------------------
  // Saved Deployment Bundles (GET /api/deploy/saved -> #deploy-saved-list)
  // ---------------------------------------------------------------------------

  const SAVED_ENGINE_PREFIXES = [
    { prefix: 'tensorrt_llm', engine: 'tensorrt_llm', platCls: 'plat-nvidia', platLabel: 'NVIDIA TensorRT-LLM' },
    { prefix: 'llama_cpp', engine: 'llama_cpp', platCls: 'plat-apple', platLabel: 'GGUF Cross-Platform' },
    { prefix: 'exllama_v2', engine: 'exllama_v2', platCls: 'plat-nvidia', platLabel: 'NVIDIA EXL2' },
    { prefix: 'onnx_genai', engine: 'onnx_genai', platCls: 'plat-intel', platLabel: 'ONNX GenAI' },
    { prefix: 'openvino', engine: 'openvino', platCls: 'plat-intel', platLabel: 'Intel OpenVINO' },
    { prefix: 'sglang', engine: 'sglang', platCls: 'plat-nvidia', platLabel: 'SGLang' },
    { prefix: 'ollama', engine: 'ollama', platCls: 'plat-apple', platLabel: 'Ollama' },
    { prefix: 'vllm', engine: 'vllm', platCls: 'plat-nvidia', platLabel: 'vLLM' },
    { prefix: 'mlx', engine: 'mlx', platCls: 'plat-apple', platLabel: 'Apple MLX' },
  ];

  function detectSavedDeploymentEngine(folderName) {
    const lower = String(folderName || '').toLowerCase();
    for (const entry of SAVED_ENGINE_PREFIXES) {
      if (
        lower === entry.prefix ||
        lower.startsWith(entry.prefix + '-') ||
        lower.startsWith(entry.prefix + '_')
      ) {
        return entry;
      }
    }
    return null;
  }

  async function refreshDeploySaved() {
    if (!isLiveMode()) {
      renderDeploySaved();
      return;
    }
    try {
      const data = await api('/api/deploy/saved');
      const list = Array.isArray(data)
        ? data
        : Array.isArray(data && data.deployments)
          ? data.deployments
          : [];
      state.deploySaved = list;
      state.deploySavedLoaded = true;
      renderDeploySaved();
    } catch (err) {
      const el = byId('deploy-saved-list');
      if (el && !state.deploySavedLoaded) {
        el.innerHTML =
          '<div class="callout callout-warn">' +
          esc(L('Could not load saved deployments: ', 'โหลดรายการแผนดีพลอยที่บันทึกไว้ไม่สำเร็จ: ')) +
          esc(err.message) +
          '</div>';
      }
    }
  }

  function renderDeploySaved() {
    const el = byId('deploy-saved-list');
    if (!el) return;

    resetCopyNamespace('deploy_saved_');

    if (!state.deploySaved || state.deploySaved.length === 0) {
      el.innerHTML =
        '<p class="empty-state">' +
        esc(
          isLiveMode()
            ? L(
                'No saved deployment plans yet. Generate a plan above to save Dockerfiles, compose configs, and launch scripts.',
                'ยังไม่มีชุดไฟล์ดีพลอยที่บันทึกไว้ กดสร้างแผนดีพลอยด้านบนเพื่อบันทึกสคริปต์และคอนฟิก'
              )
            : L(
                'Static Mode — run panyaforge serve to browse saved deployment folders.',
                'โหมดรายงานนิ่ง — รัน panyaforge serve เพื่อดูโฟลเดอร์แผนดีพลอยที่บันทึกไว้'
              )
        ) +
        '</p>';
      return;
    }

    el.innerHTML = state.deploySaved
      .map((item) => {
        const name = String(item.name || '');
        const files = Array.isArray(item.files) ? item.files : [];
        const fileCount = Number.isFinite(Number(item.file_count)) ? Number(item.file_count) : files.length;
        const meta = detectSavedDeploymentEngine(name);
        const copyPathBtn = item.path
          ? renderCopyBtn('deploy_saved_', item.path, 'Copy Path', 'คัดลอกพาธ', 'btn-ghost')
          : '';

        const fileBadges = files.map((file) => {
          const lower = String(file || '').toLowerCase();
          if (lower.endsWith('.sh')) {
            return '<span class="pill pill-ok">' + esc(file) + '</span>';
          }
          if (
            lower.endsWith('.yml') ||
            lower.endsWith('.yaml') ||
            lower.includes('dockerfile') ||
            lower.includes('modelfile')
          ) {
            return '<span class="pill pill-accent">' + esc(file) + '</span>';
          }
          return '<span class="mini-tag">' + esc(file) + '</span>';
        });

        return (
          '<div class="card" style="margin-bottom:10px;padding:12px 14px;">' +
          '<div class="card-head">' +
          '<div>' +
          '<strong style="font-family:var(--font-mono);font-size:14px;">' +
          esc(name) +
          '</strong>' +
          (item.path
            ? '<div class="card-sub" style="margin-top:4px;"><code>' +
              esc(item.path) +
              '</code> ' +
              copyPathBtn +
              '</div>'
            : '') +
          '</div>' +
          '<div class="card-tags">' +
          (meta
            ? '<span class="badge ' + esc(meta.platCls) + '">' + esc(meta.engine) + '</span>'
            : '') +
          '<span class="pill pill-dim">' +
          esc(fileCount + ' ' + L(fileCount === 1 ? 'file' : 'files', 'ไฟล์')) +
          '</span>' +
          (item.modified_at
            ? '<span class="mini-tag">' + esc(formatDateTime(item.modified_at)) + '</span>'
            : '') +
          '</div>' +
          '</div>' +
          (fileBadges.length
            ? '<div class="card-tags" style="margin-top:8px;">' + fileBadges.join(' ') + '</div>'
            : '') +
          '</div>'
        );
      })
      .join('');
  }

  // ---------------------------------------------------------------------------
  // Local Serving Process Manager (ServeManager)
  // ---------------------------------------------------------------------------

  function updateDeployServesBadge() {
    const activeCount = state.deployServes.filter((s) => isActiveStatus(s.status)).length;
    const title = L(
      activeCount + ' active serving process(es)',
      'เซิร์ฟเวอร์โมเดลที่กำลังทำงาน ' + activeCount + ' รายการ'
    );
    updateTabBadge('badge-deploy-serves', activeCount, title);
  }

  async function refreshDeployServes() {
    if (!isLiveMode()) return;
    try {
      const data = await api('/api/deploy/serves');
      const serves = Array.isArray(data) ? data : Array.isArray(data && data.serves) ? data.serves : [];
      state.deployServes = serves;
      renderDeployServes();
      syncDeployPolling();
    } catch (_err) {
      // Quietly tolerate transient errors
    }
  }

  async function handleStartDeployServe() {
    const btn = byId('btn-deploy-serve');
    const cfg = buildDeployConfig();
    if (!cfg.model_path) {
      toast(L('Please enter a model path or HF repo ID before starting a server.', 'กรุณาระบุโมเดลก่อนเริ่มเซิร์ฟเวอร์'), 'warn');
      return;
    }
    const dryRun = Boolean(byId('deploy-dry-run') && byId('deploy-dry-run').checked);

    setBusy(btn, true, L('Starting server…', 'กำลังเปิดเซิร์ฟเวอร์…'));
    try {
      const proc = await api('/api/deploy/serve', {
        method: 'POST',
        body: Object.assign({}, cfg, { dry_run: dryRun }),
      });
      await refreshDeployServes();
      if (proc && proc.id) {
        state.deploySelectedServeId = proc.id;
        await fetchDeployServeLogs(proc.id);
        toast(
          L('Local server started: ', 'เปิดเซิร์ฟเวอร์ในเครื่องแล้ว: ') + (proc.openai_url || proc.id),
          'success'
        );
      }
    } catch (err) {
      toast(L('Failed to start server: ', 'เปิดเซิร์ฟเวอร์ไม่สำเร็จ: ') + err.message, 'error');
    } finally {
      setBusy(btn, false);
    }
  }

  async function handleDeployServeHealth(serveId) {
    if (!serveId) return;
    try {
      const res = await api('/api/deploy/serves/' + encodeURIComponent(serveId) + '/health');
      const healthy = Boolean(res && (res.healthy || res.ok));
      state.deployHealthMap[serveId] = {
        healthy,
        checkedAt: formatTimestamp(new Date().toISOString()),
        url: (res && res.openai_url) || '',
      };
      renderDeployServes();
      toast(
        healthy
          ? L('Endpoint is healthy and responding (200 OK)!', 'ปลายทาง API พร้อมใช้งาน (200 OK)!')
          : L('Endpoint not responding yet — check logs.', 'ปลายทาง API ยังไม่ตอบสนอง — โปรดตรวจสอบล็อก'),
        healthy ? 'success' : 'warn'
      );
    } catch (err) {
      state.deployHealthMap[serveId] = {
        healthy: false,
        checkedAt: formatTimestamp(new Date().toISOString()),
        url: '',
      };
      renderDeployServes();
      toast(L('Health check failed: ', 'ตรวจสอบสถานะไม่สำเร็จ: ') + err.message, 'error');
    }
  }

  async function fetchDeployServeLogs(serveId) {
    if (!serveId || !isLiveMode()) return;
    state.deploySelectedServeId = serveId;
    renderDeployServes();
    const logEl = byId('deploy-serve-logs');
    try {
      const data = await api('/api/deploy/serves/' + encodeURIComponent(serveId) + '/logs?tail=250');
      const lines = Array.isArray(data) ? data : Array.isArray(data && data.lines) ? data.lines : [];
      state.deployServeLogs = lines;
      if (logEl) {
        const atBottom = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 40;
        logEl.innerHTML =
          '<span class="log-ok">[' +
          esc(L('Server Logs', 'ล็อกเซิร์ฟเวอร์')) +
          ': ' +
          esc(serveId) +
          ']</span>\n' +
          renderLogLinesHtml(lines);
        if (atBottom) {
          logEl.scrollTop = logEl.scrollHeight;
        }
      }
    } catch (err) {
      if (logEl) {
        logEl.innerHTML =
          '<span class="log-err">' + esc(L('Failed to load server logs: ', 'โหลดล็อกเซิร์ฟเวอร์ไม่สำเร็จ: ') + err.message) + '</span>';
      }
    }
  }

  async function handleStopDeployServe(serveId) {
    if (!serveId) return;
    try {
      await api('/api/deploy/serves/' + encodeURIComponent(serveId) + '/stop', { method: 'POST' });
      toast(L('Stopped server process ', 'หยุดเซิร์ฟเวอร์แล้ว ') + serveId, 'warn');
      await refreshDeployServes();
      if (state.deploySelectedServeId === serveId) {
        await fetchDeployServeLogs(serveId);
      }
    } catch (err) {
      toast(L('Stop failed: ', 'หยุดเซิร์ฟเวอร์ไม่สำเร็จ: ') + err.message, 'error');
    }
  }

  function renderDeployServes() {
    updateDeployServesBadge();
    const listEl = byId('deploy-serves-list');
    if (!listEl) return;

    resetCopyNamespace('deploy_srv_');

    if (!state.deployServes || state.deployServes.length === 0) {
      listEl.innerHTML =
        '<p class="empty-state">' +
        esc(L('No active serving processes.', 'ยังไม่มีเซิร์ฟเวอร์โมเดลที่กำลังทำงาน')) +
        '</p>';
      return;
    }

    listEl.innerHTML = state.deployServes
      .map((srv) => {
        const status = String(srv.status || 'running').toLowerCase();
        const active = isActiveStatus(status);
        const isSelected = srv.id === state.deploySelectedServeId;
        const health = state.deployHealthMap[srv.id];
        const healthPill = health
          ? health.healthy
            ? '<span class="pill pill-ok">' +
              esc(L('Healthy', 'ปกติ')) +
              ' (' +
              esc(health.checkedAt) +
              ')</span>'
            : '<span class="pill pill-warn">' +
              esc(L('Unreachable', 'ยังไม่พร้อม')) +
              ' (' +
              esc(health.checkedAt) +
              ')</span>'
          : '';

        const copyEndpoint = srv.openai_url
          ? renderCopyBtn('deploy_srv_', srv.openai_url, 'Copy URL', 'คัดลอก URL', 'btn-ghost')
          : '';

        return (
          '<div class="card' +
          (isSelected ? ' selected' : '') +
          '" style="margin-bottom:10px;padding:12px 14px;">' +
          '<div class="card-head">' +
          '<div>' +
          '<strong style="font-family:var(--font-mono);font-size:14px;">' +
          esc(srv.id) +
          '</strong> ' +
          '<span class="pill pill-accent">' +
          esc(srv.engine || '') +
          '</span>' +
          '<div class="card-sub" style="margin-top:4px;">' +
          '<code>' +
          esc(srv.model_path || '') +
          '</code>' +
          (srv.started_at ? ' · ' + esc(formatTimestamp(srv.started_at)) : '') +
          '</div>' +
          '</div>' +
          '<div class="card-tags">' +
          statusPillHtml(status) +
          healthPill +
          (srv.pid ? '<span class="mini-tag">PID ' + esc(srv.pid) + '</span>' : '') +
          '</div>' +
          '</div>' +
          (srv.openai_url
            ? '<div class="card-sub" style="margin:8px 0;">' +
              esc(L('Endpoint:', 'ปลายทาง:')) +
              ' <code>' +
              esc(srv.openai_url) +
              '</code> ' +
              copyEndpoint +
              '</div>'
            : '') +
          (srv.error
            ? '<div class="callout callout-bad" style="margin:8px 0;font-size:13px;">' + esc(srv.error) + '</div>'
            : '') +
          '<div class="card-actions">' +
          '<div class="card-sub">' +
          (srv.log_path ? '<code>' + esc(srv.log_path) + '</code>' : '') +
          '</div>' +
          '<div class="card-tags">' +
          '<button type="button" class="btn btn-sm btn-ok" data-serve-action="health" data-serve-id="' +
          esc(srv.id) +
          '">' +
          esc(L('Health Check', 'ตรวจสถานะ API')) +
          '</button>' +
          '<button type="button" class="btn btn-sm' +
          (isSelected ? ' btn-accent' : '') +
          '" data-serve-action="logs" data-serve-id="' +
          esc(srv.id) +
          '">' +
          esc(L('Logs', 'ดูล็อก')) +
          '</button>' +
          (active
            ? '<button type="button" class="btn btn-sm btn-danger" data-serve-action="stop" data-serve-id="' +
              esc(srv.id) +
              '">' +
              esc(L('Stop', 'หยุด')) +
              '</button>'
            : '') +
          '</div>' +
          '</div>' +
          '</div>'
        );
      })
      .join('');
  }

  function syncDeployPolling() {
    const hasActive = state.deployServes.some((s) => isActiveStatus(s.status));
    if (hasActive && !state.deployPollTimer) {
      state.deployPollTimer = setInterval(() => {
        refreshDeployServes();
        if (state.deploySelectedServeId) {
          const sel = state.deployServes.find((s) => s.id === state.deploySelectedServeId);
          if (sel && isActiveStatus(sel.status)) {
            fetchDeployServeLogs(sel.id);
          }
        }
      }, 4000);
    } else if (!hasActive && state.deployPollTimer) {
      clearInterval(state.deployPollTimer);
      state.deployPollTimer = null;
    }
  }

  // ---------------------------------------------------------------------------
  // Cross-Tab Public Bridge Methods on window.PF
  // ---------------------------------------------------------------------------

  PF.selectModelForFinetune = function selectModelForFinetune(model, paradigm) {
    switchTab('tab-finetune');

    const baseModelInput = byId('ft-base-model');
    if (baseModelInput && model) {
      baseModelInput.value = String(model);
      baseModelInput.dispatchEvent(new Event('input', { bubbles: true }));
      baseModelInput.dispatchEvent(new Event('change', { bubbles: true }));
    }

    if (paradigm) {
      selectParadigm(String(paradigm));
    }

    if (baseModelInput && typeof baseModelInput.scrollIntoView === 'function') {
      baseModelInput.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }

    if (model) {
      toast(L('Loaded model into Fine-Tuning Studio: ', 'ส่งโมเดลเข้าสตูดิโอไฟน์จูนแล้ว: ') + model, 'info');
    }
  };

  PF.selectModelForDeploy = function selectModelForDeploy(modelPath) {
    switchTab('tab-deploy');

    const modelInput = byId('deploy-model-path');
    if (modelInput && modelPath) {
      modelInput.value = String(modelPath);
      modelInput.dispatchEvent(new Event('input', { bubbles: true }));
      modelInput.dispatchEvent(new Event('change', { bubbles: true }));
    }

    if (modelInput && typeof modelInput.scrollIntoView === 'function') {
      modelInput.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }

    if (modelPath) {
      toast(L('Loaded model into Deploy Hub: ', 'ส่งโมเดลเข้าหน้าดีพลอยแล้ว: ') + modelPath, 'info');
    }
  };

  PF.renderLicenseGovernanceBadge = renderLicenseGovernanceBadge;
  PF.recommendFinetuneFromBrain = recommendFinetuneFromBrain;
  PF.refreshFinetuneGovernance = refreshFinetuneGovernance;

  // ---------------------------------------------------------------------------
  // Guided Beginner Presets (Phase 63 & 64)
  // ---------------------------------------------------------------------------

  const FT_QUICK_RECIPES = {
    thai_assistant: {
      paradigm: 'sft_chatml',
      fallback: 'sft_chatml',
      toastEn: 'Preset applied: Personal Thai Assistant (SFT ChatML) — ready to train!',
      toastTh: 'ตั้งค่าสูตร ผู้ช่วยภาษาไทยส่วนตัว เรียบร้อย — กดเริ่มเทรนได้เลย!',
    },
    report_writer: {
      paradigm: 'sft_instruction',
      fallback: 'sft_chatml',
      toastEn: 'Preset applied: Report & Summary Writer — ready to train!',
      toastTh: 'ตั้งค่าสูตร นักเขียนรายงานและสรุป เรียบร้อย — กดเริ่มเทรนได้เลย!',
    },
    company_rules: {
      paradigm: 'dpo',
      fallback: 'sft_chatml',
      toastEn: 'Preset applied: Company Rules & Tone (DPO) — ready to train!',
      toastTh: 'ตั้งค่าสูตร กฎเกณฑ์และสไตล์องค์กร (DPO) เรียบร้อย — กดเริ่มเทรนได้เลย!',
    },
  };

  function applyFtQuickRecipe(recipeKey, clickedChip) {
    const key = String(recipeKey || '').trim().toLowerCase();
    const recipe = FT_QUICK_RECIPES[key];
    if (!recipe) return;

    const container = byId('ft-quick-recipes');
    if (container) {
      container.querySelectorAll('button[data-ft-recipe]').forEach((btn) => {
        const isActive = btn === clickedChip;
        btn.classList.toggle('active', isActive);
        btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
      });
    } else if (clickedChip) {
      clickedChip.classList.add('active');
      clickedChip.setAttribute('aria-pressed', 'true');
    }

    const sel = byId('ft-paradigm-select');
    if (sel) {
      const chosen =
        selectOptionMatch(sel, recipe.paradigm) ||
        selectOptionMatch(sel, recipe.fallback);
      if (chosen) {
        try {
          sel.dispatchEvent(new Event('change', { bubbles: true }));
        } catch (_e) {
          selectParadigm(chosen);
        }
      } else {
        selectParadigm(recipe.fallback);
      }
    } else {
      selectParadigm(recipe.paradigm);
    }

    toast(L(recipe.toastEn, recipe.toastTh), 'success');
  }

  function friendlyEngineName(engineId) {
    const norm = normalizeId(engineId);
    const found = state.deployEngines.find((e) => normalizeId(e && (e.id || e.engine)) === norm);
    if (found && (found.name || found.title)) return String(found.name || found.title);
    const labels = {
      mlx: 'MLX-LM (Apple Silicon)',
      vllm: 'vLLM',
      sglang: 'SGLang',
      tensorrt_llm: 'TensorRT-LLM',
      llama_cpp: 'llama.cpp (GGUF)',
      ollama: 'Ollama',
      exllama_v2: 'ExLlamaV2',
      onnx_genai: 'ONNX Runtime GenAI',
      openvino: 'OpenVINO',
    };
    return labels[norm] || String(engineId || 'unknown');
  }

  function buildAutoRecommendReason(engineId, cfg, plan) {
    const notes = getLang() === 'th' ? plan && plan.notes_th : plan && plan.notes_en;
    if (Array.isArray(notes) && notes.length > 0 && String(notes[0] || '').trim()) {
      return String(notes[0]).trim();
    }
    const norm = normalizeId(engineId);
    const hw = (plan && plan.target_hardware) || (cfg && cfg.gpu_profile) || '';
    if (norm === 'mlx') {
      return L(
        'Best fit for Apple Silicon unified memory with fast 4-bit MLX serving.',
        'เหมาะที่สุดสำหรับเครื่อง Apple Silicon รัน MLX 4-bit บนหน่วยความจำรวมได้ลื่นและประหยัดแรม'
      );
    }
    if (norm === 'sglang') {
      return L(
        'Detected high-VRAM NVIDIA GPU — SGLang RadixAttention reuses shared prompt prefixes efficiently.',
        'ตรวจพบการ์ดจอ NVIDIA VRAM สูง — SGLang RadixAttention ช่วยแคชบริบทซ้ำได้เร็วมาก'
      );
    }
    if (norm === 'vllm') {
      return L(
        'Detected GPU acceleration — vLLM provides high-throughput OpenAI-compatible serving.',
        'ตรวจพบการ์ดจอที่รองรับ — vLLM ให้ความเร็วสูงสุดและรองรับ OpenAI API ครบถ้วน'
      );
    }
    if (norm === 'llama_cpp' || norm === 'ollama') {
      return L(
        'Best universal option for CPU or low-VRAM machines using quantized GGUF models.',
        'เหมาะที่สุดสำหรับเครื่องทั่วไปหรือเครื่องที่ไม่มีการ์ดจอแยก โดยใช้โมเดล GGUF แบบบีบอัด'
      );
    }
    return hw
      ? L('Matched to detected hardware: ' + hw, 'เลือกให้ตรงกับฮาร์ดแวร์ที่ตรวจพบ: ' + hw)
      : L('Selected automatically for your local machine.', 'เลือกให้อัตโนมัติให้เหมาะกับเครื่องของคุณ');
  }

  function renderDeployAutoRecommendation(data) {
    const statusEl = byId('deploy-auto-status');
    if (!statusEl || !data) return;

    const cfg = (data && data.recommended_config) || {};
    const plan = (data && data.plan) || {};
    const engineId = String(cfg.engine || plan.engine || '').trim();
    const engineName = friendlyEngineName(engineId);
    const reason = buildAutoRecommendReason(engineId, cfg, plan);
    const vram = Number(plan.estimated_vram_gb);
    const vramPart =
      Number.isFinite(vram) && vram > 0
        ? ' · ~' + vram.toFixed(1) + ' GB ' + L('RAM/VRAM', 'แรม/VRAM')
        : '';
    const quantPart =
      cfg.quantization && cfg.quantization !== 'auto'
        ? ' · ' + String(cfg.quantization)
        : '';

    statusEl.innerHTML =
      '<strong>' +
      esc(L('Recommended: ', 'แนะนำ: ')) +
      esc(engineName) +
      '</strong>' +
      esc(quantPart + vramPart) +
      ' — ' +
      esc(reason);
  }

  async function handleDeployAutoRecommend(btnEl) {
    const statusEl = byId('deploy-auto-status');
    if (!isLiveMode()) {
      const msg = L(
        'Run "panyaforge serve" to auto-detect hardware and recommend an engine.',
        'กรุณารัน "panyaforge serve" เพื่อตรวจสเปกเครื่องและแนะนำเอนจินอัตโนมัติ'
      );
      if (statusEl) statusEl.textContent = msg;
      toast(msg, 'warn');
      return;
    }

    setBusy(btnEl, true, L('Detecting…', 'กำลังตรวจสเปก…'));
    if (statusEl) {
      statusEl.textContent = L(
        'Detecting your hardware and selecting the best engine…',
        'กำลังตรวจสเปกเครื่องและเลือกเอนจินที่เหมาะที่สุด…'
      );
    }

    try {
      const modelInput = byId('deploy-model-path');
      const modelPath = modelInput ? String(modelInput.value || '').trim() : '';
      const qs = modelPath ? '?model_path=' + encodeURIComponent(modelPath) : '';
      const data = await api('/api/deploy/recommend-second-brain' + qs, { method: 'GET' });

      state.deployAutoRecommendation = data;
      renderDeployAutoRecommendation(data);

      const cfg = (data && data.recommended_config) || {};
      const plan = (data && data.plan) || {};
      const engineId = String(cfg.engine || plan.engine || '').trim();
      if (engineId) {
        const sel = byId('deploy-engine-select');
        if (sel) {
          const matched = selectOptionMatch(sel, engineId);
          if (matched) {
            try {
              sel.dispatchEvent(new Event('change', { bubbles: true }));
            } catch (_e) {
              selectDeployEngine(matched, true);
            }
          } else {
            selectDeployEngine(engineId, true);
          }
        } else {
          selectDeployEngine(engineId, true);
        }
        toast(
          L(
            'Selected recommended engine: ' + friendlyEngineName(engineId),
            'เลือกเอนจินแนะนำให้แล้ว: ' + friendlyEngineName(engineId)
          ),
          'success'
        );
      }
    } catch (err) {
      const msg = L('Auto-recommend failed: ', 'แนะนำเอนจินอัตโนมัติไม่สำเร็จ: ') + String((err && err.message) || err);
      if (statusEl) {
        statusEl.textContent = msg;
      }
      toast(msg, 'error');
    } finally {
      setBusy(btnEl, false);
    }
  }

  // ---------------------------------------------------------------------------
  // Event Wiring & Initialization
  // ---------------------------------------------------------------------------

  let initialized = false;

  function wireEvents() {
    // Global delegated copy button handler (Tab 4 + Tab 6)
    document.addEventListener('click', (evt) => {
      const copyBtn = evt.target && evt.target.closest ? evt.target.closest('[data-pf-copy]') : null;
      if (copyBtn) {
        const key = copyBtn.getAttribute('data-pf-copy');
        if (key && copyRegistry.has(key)) {
          copyToClipboard(copyRegistry.get(key), copyBtn);
        }
        return;
      }

      // Tab 4: Beginner quick recipes (#ft-quick-recipes button[data-ft-recipe])
      const ftRecipeBtn =
        evt.target && evt.target.closest
          ? evt.target.closest('#ft-quick-recipes button[data-ft-recipe]')
          : null;
      if (ftRecipeBtn) {
        applyFtQuickRecipe(ftRecipeBtn.getAttribute('data-ft-recipe'), ftRecipeBtn);
        return;
      }

      // Tab 4: Paradigm card click
      const pCard = evt.target && evt.target.closest ? evt.target.closest('#ft-paradigm-grid [data-paradigm-id]') : null;
      if (pCard) {
        selectParadigm(pCard.getAttribute('data-paradigm-id'));
        return;
      }

      // Tab 4: Exported dataset paradigm quick-select button
      const expParBtn =
        evt.target && evt.target.closest
          ? evt.target.closest('#ft-exports-list [data-ft-export-paradigm]')
          : null;
      if (expParBtn) {
        selectParadigm(expParBtn.getAttribute('data-ft-export-paradigm'), { scrollIntoView: true });
        return;
      }

      // Tab 4: Job action buttons (View Logs / Cancel)
      const ftBtn = evt.target && evt.target.closest ? evt.target.closest('#ft-jobs-list [data-ft-action]') : null;
      if (ftBtn) {
        const action = ftBtn.getAttribute('data-ft-action');
        const jobId = ftBtn.getAttribute('data-job-id');
        if (action === 'logs' && jobId) {
          fetchFinetuneJobLogs(jobId);
        } else if (action === 'cancel' && jobId) {
          handleCancelFinetuneJob(jobId);
        }
        return;
      }

      // Tab 6: Beginner Auto-Recommend Engine button
      const autoRecBtn =
        evt.target && evt.target.closest ? evt.target.closest('#deploy-auto-recommend-btn') : null;
      if (autoRecBtn) {
        handleDeployAutoRecommend(autoRecBtn);
        return;
      }

      // Tab 6: Engine card or recommended pill click
      const engEl =
        evt.target && evt.target.closest
          ? evt.target.closest('#deploy-engine-grid [data-deploy-engine], #deploy-hw-banner [data-deploy-engine]')
          : null;
      if (engEl) {
        selectDeployEngine(engEl.getAttribute('data-deploy-engine'), true);
        return;
      }

      // Tab 6: OpenAI Proxy virtual model pill click or Test button
      const proxyModelBtn =
        evt.target && evt.target.closest ? evt.target.closest('#deploy-proxy-card [data-proxy-model]') : null;
      if (proxyModelBtn) {
        selectProxyVirtualModel(proxyModelBtn.getAttribute('data-proxy-model'));
        return;
      }

      const proxyTestBtn =
        evt.target && evt.target.closest ? evt.target.closest('#btn-deploy-proxy-test') : null;
      if (proxyTestBtn) {
        handleTestProxyModel();
        return;
      }

      // Tab 6: Serve action buttons (Health Check / Logs / Stop)
      const srvBtn =
        evt.target && evt.target.closest ? evt.target.closest('#deploy-serves-list [data-serve-action]') : null;
      if (srvBtn) {
        const action = srvBtn.getAttribute('data-serve-action');
        const serveId = srvBtn.getAttribute('data-serve-id');
        if (action === 'health' && serveId) {
          handleDeployServeHealth(serveId);
        } else if (action === 'logs' && serveId) {
          fetchDeployServeLogs(serveId);
        } else if (action === 'stop' && serveId) {
          handleStopDeployServe(serveId);
        }
      }
    });

    // Tab 6: Delegated input/change handlers for OpenAI Proxy virtual model selector & tester
    document.addEventListener('change', (evt) => {
      const target = evt && evt.target;
      if (!target) return;
      if (target.id === 'deploy-proxy-model-select') {
        selectProxyVirtualModel(target.value);
      } else if (target.id === 'deploy-proxy-dry-run') {
        state.deployProxyDryRun = Boolean(target.checked);
      }
    });

    document.addEventListener('input', (evt) => {
      const target = evt && evt.target;
      if (target && target.id === 'deploy-proxy-query') {
        state.deployProxyQuery = String(target.value || '');
      }
    });

    document.addEventListener('keydown', (evt) => {
      const target = evt && evt.target;
      if (target && target.id === 'deploy-proxy-query' && evt.key === 'Enter') {
        evt.preventDefault();
        handleTestProxyModel();
      }
    });

    // Tab 4: Select & button listeners
    const ftParadigmSel = byId('ft-paradigm-select');
    if (ftParadigmSel) {
      ftParadigmSel.addEventListener('change', () => {
        selectParadigm(ftParadigmSel.value);
      });
    }

    const ftBackendSel = byId('ft-backend-select');
    if (ftBackendSel) {
      ftBackendSel.addEventListener('change', () => {
        state.ftBackendTouched = true;
      });
    }

    const btnDownloadBase = byId('btn-ft-download-base');
    if (btnDownloadBase) {
      btnDownloadBase.addEventListener('click', () => {
        const baseModelInput = byId('ft-base-model');
        const modelId = baseModelInput ? String(baseModelInput.value || '').trim() : '';
        if (!modelId) {
          toast(L('Enter a HuggingFace model repo ID first.', 'กรุณากรอกชื่อรีโปโมเดล HuggingFace ก่อน'), 'warn');
          return;
        }
        if (PF && typeof PF.openDownload === 'function') {
          PF.openDownload(modelId);
        } else {
          switchTab('tab-hf');
          toast(
            L('Open HuggingFace Hub to download: ', 'เปิดหน้า HuggingFace Hub เพื่อดาวน์โหลด: ') + modelId,
            'info'
          );
        }
      });
    }

    const btnFtExport = byId('btn-ft-export');
    if (btnFtExport) {
      btnFtExport.addEventListener('click', () => handleFinetuneExport(false));
    }

    const btnFtExportAll = byId('btn-ft-export-all');
    if (btnFtExportAll) {
      btnFtExportAll.addEventListener('click', () => handleFinetuneExport(true));
    }

    const btnFtLaunch = byId('btn-ft-launch');
    if (btnFtLaunch) {
      btnFtLaunch.addEventListener('click', () => handleLaunchFinetuneJob());
    }

    const btnFtGovRefresh = byId('btn-ft-governance-refresh');
    if (btnFtGovRefresh) {
      btnFtGovRefresh.addEventListener('click', () => refreshFinetuneGovernance({ manual: true }));
    }

    // Tab 6: Select & button listeners
    const deployEngineSel = byId('deploy-engine-select');
    if (deployEngineSel) {
      deployEngineSel.addEventListener('change', () => {
        selectDeployEngine(deployEngineSel.value, true);
      });
    }

    const btnDeployPlan = byId('btn-deploy-plan');
    if (btnDeployPlan) {
      btnDeployPlan.addEventListener('click', () => handleGenerateDeployPlan());
    }

    const btnDeployServe = byId('btn-deploy-serve');
    if (btnDeployServe) {
      btnDeployServe.addEventListener('click', () => handleStartDeployServe());
    }

    // Tab open refreshes (click + custom events + PF.onTab if available)
    const lastTabRefresh = {};
    const onTabOpened = (rawTab) => {
      const tabId = String(rawTab || '').trim();
      const canonical =
        tabId === 'tab-finetune' || tabId === 'finetune'
          ? 'tab-finetune'
          : tabId === 'tab-deploy' || tabId === 'deploy'
            ? 'tab-deploy'
            : '';
      if (!canonical) return;
      const now = Date.now();
      if (lastTabRefresh[canonical] && now - lastTabRefresh[canonical] < 150) return;
      lastTabRefresh[canonical] = now;

      if (canonical === 'tab-finetune') {
        if (state.ftParadigms.length === 0) loadParadigms();
        if (!state.ftGovernanceLoaded && !state.ftGovernanceLoading) refreshFinetuneGovernance();
        refreshFinetuneExports();
        refreshFinetuneJobs();
      } else if (canonical === 'tab-deploy') {
        if (state.deployEngines.length === 0) loadDeployEngines();
        if (!byId('deploy-proxy-card')) renderRagProxySection(state.deployLastPlan);
        refreshDeploySaved();
        refreshDeployServes();
      }
    };

    const tabFtBtn = byId('tab-btn-finetune');
    if (tabFtBtn) tabFtBtn.addEventListener('click', () => onTabOpened('tab-finetune'));
    const tabDeployBtn = byId('tab-btn-deploy');
    if (tabDeployBtn) tabDeployBtn.addEventListener('click', () => onTabOpened('tab-deploy'));

    const handleTabEvent = (evt) => {
      const detail = evt && evt.detail;
      const tabId =
        typeof detail === 'string'
          ? detail
          : detail && (detail.tabId || detail.tab || detail.shortId || detail.id);
      if (tabId) onTabOpened(tabId);
    };
    global.addEventListener('pf:tabchange', handleTabEvent);
    document.addEventListener('pf:tabchange', handleTabEvent);
    global.addEventListener('pf:tab', handleTabEvent);
    document.addEventListener('pf:tab', handleTabEvent);

    if (PF && typeof PF.onTab === 'function') {
      PF.onTab('tab-finetune', () => onTabOpened('tab-finetune'));
      PF.onTab('tab-deploy', () => onTabOpened('tab-deploy'));
    }

    // Bilingual refresh on language change
    const handleLangChange = () => {
      loadParadigms();
      loadDeployEngines();
      renderFinetuneExports();
      renderFinetuneGovernance();
      renderDeploySaved();
      if (state.deployAutoRecommendation) {
        renderDeployAutoRecommendation(state.deployAutoRecommendation);
      }
      renderRagProxySection(state.deployLastPlan);
      updateFinetuneJobsBadge();
      updateDeployServesBadge();
    };
    global.addEventListener('pf:langchange', handleLangChange);
    document.addEventListener('pf:langchange', handleLangChange);

    // Refresh when live mode becomes active asynchronously
    const handleLiveChange = () => {
      if (!isLiveMode()) return;
      loadParadigms();
      loadDeployEngines();
      refreshFinetuneExports();
      refreshFinetuneGovernance();
      refreshFinetuneJobs();
      connectFinetuneSse();
      refreshDeploySaved();
      refreshDeployServes();
    };
    global.addEventListener('pf:livemode', handleLiveChange);
    document.addEventListener('pf:livemode', handleLiveChange);
    global.addEventListener('pf:livechange', handleLiveChange);
    document.addEventListener('pf:livechange', handleLiveChange);

    // Clean up SSE & timers on unload
    global.addEventListener('beforeunload', () => {
      if (state.ftEventSource) {
        try {
          state.ftEventSource.close();
        } catch (_e) {
          // Ignore
        }
      }
      if (state.ftPollTimer) clearInterval(state.ftPollTimer);
      if (state.ftLogTimer) clearInterval(state.ftLogTimer);
      if (state.deployPollTimer) clearInterval(state.deployPollTimer);
    });
  }

  function init() {
    if (initialized) return;
    initialized = true;
    wireEvents();

    // Initialize Tab 4 & Tab 6 data
    loadParadigms();
    loadDeployEngines();
    renderRagProxySection(state.deployLastPlan);
    updateFinetuneJobsBadge();
    updateDeployServesBadge();

    if (isLiveMode()) {
      refreshFinetuneExports();
      refreshFinetuneGovernance();
      refreshFinetuneJobs();
      connectFinetuneSse();
      refreshDeploySaved();
      refreshDeployServes();
    } else {
      renderFinetuneExports();
      renderFinetuneGovernance();
      renderDeploySaved();
    }
  }

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', init);
    } else {
      init();
    }
  }
})(typeof window !== 'undefined' ? window : globalThis);
