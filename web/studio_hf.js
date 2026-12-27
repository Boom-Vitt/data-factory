/* PanyaForge Studio — HuggingFace Hub Browser, Downloader & Local Model Inventory */
(function () {
  'use strict';

  const PF = (window.PF = window.PF || {});

  const ACTIVE_STATUSES = new Set(['queued', 'downloading']);
  const POLL_INTERVAL_MS = 2000;
  const SSE_RECONNECT_MS = 3500;
  const DOWNLOAD_DEBOUNCE_MS = 600;

  const ENGINE_LABELS_COMPACT = {
    vllm: 'vLLM',
    sglang: 'SGLang',
    tensorrt_llm: 'TRT',
    'tensorrt-llm': 'TRT',
    trt: 'TRT',
    mlx: 'MLX',
    llama_cpp: 'GGUF',
    'llama-cpp': 'GGUF',
    gguf: 'GGUF',
    ollama: 'Ollama',
    exllama_v2: 'EXL2',
    exl2: 'EXL2',
    onnx_genai: 'ONNX',
    onnx: 'ONNX',
    openvino: 'OpenVINO',
  };

  const ENGINE_LABELS_FULL = {
    vllm: 'vLLM',
    sglang: 'SGLang',
    tensorrt_llm: 'TensorRT-LLM',
    'tensorrt-llm': 'TensorRT-LLM',
    trt: 'TensorRT-LLM',
    mlx: 'MLX',
    llama_cpp: 'llama.cpp',
    'llama-cpp': 'llama.cpp',
    gguf: 'GGUF',
    ollama: 'Ollama',
    exllama_v2: 'ExLlamaV2',
    exl2: 'EXL2',
    onnx_genai: 'ONNX GenAI',
    onnx: 'ONNX',
    openvino: 'OpenVINO',
  };

  const SOURCE_META = {
    panyaforge: { label: 'PanyaForge', cls: 'pill-accent' },
    legacy_mlx: { label: 'Legacy MLX', cls: 'pill-hf' },
    hf_cache: { label: 'HF Cache', cls: 'pill-dim' },
  };

  const state = {
    catalog: [],
    catalogFilter: 'all',
    searchResults: [],
    hasSearched: false,
    localModels: [],
    localRepoSet: new Set(),
    tasks: new Map(),
    inspected: null, // { repoId, revision, files, totalBytes }
    licenseDecision: null,
    eventSource: null,
    sseReconnectTimer: null,
    pollTimer: null,
    pollingInFlight: false,
    inFlightDownloads: new Set(),
    recentDownloadStarts: new Map(),
    initialized: false,
  };

  // --- Shared PF Helpers ---------------------------------------------------

  function isLiveMode() {
    if (typeof PF.liveMode === 'boolean') return PF.liveMode;
    return window.__PF_LIVE_MODE__ === true;
  }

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
    if (typeof PF.lang === 'string') return PF.lang.toLowerCase().startsWith('th');
    return (document.documentElement.lang || '').toLowerCase().startsWith('th');
  }

  function tr(th, en, key) {
    if (key && typeof PF.t === 'function') {
      const translated = PF.t(key);
      if (translated && translated !== key) return translated;
    }
    return isThai() ? th : en;
  }

  function fmtBytes(bytes) {
    const n = Number(bytes);
    if (!Number.isFinite(n) || n < 0) return '0 B';
    if (typeof PF.fmtBytes === 'function') return PF.fmtBytes(n);
    if (n === 0) return '0 B';
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    const i = Math.min(units.length - 1, Math.floor(Math.log(n) / Math.log(1024)));
    const val = n / Math.pow(1024, i);
    return `${val >= 100 || i === 0 ? val.toFixed(0) : val.toFixed(1)} ${units[i]}`;
  }

  function fmtDuration(secs) {
    const n = Number(secs);
    if (!Number.isFinite(n) || n < 0) return '—';
    if (typeof PF.fmtDuration === 'function') return PF.fmtDuration(n);
    const total = Math.round(n);
    if (total < 60) return `${total}s`;
    const m = Math.floor(total / 60);
    const s = total % 60;
    if (m < 60) return `${m}m ${s}s`;
    const h = Math.floor(m / 60);
    return `${h}h ${m % 60}m`;
  }

  function fmtCount(num) {
    const n = Number(num) || 0;
    if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
    if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
    return String(n);
  }

  function fmtSpeed(bps) {
    const n = Number(bps) || 0;
    if (n <= 0) return '—';
    if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB/s`;
    if (n >= 1024) return `${(n / 1024).toFixed(1)} KB/s`;
    return `${Math.round(n)} B/s`;
  }

  function toast(msg, type) {
    if (typeof PF.toast === 'function') PF.toast(msg, type || 'info');
  }

  async function api(path, opts) {
    const options = Object.assign({}, opts || {});
    if (typeof PF.api === 'function') {
      return PF.api(path, options);
    }
    const res = await fetch(path, options);
    const text = await res.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch (_) {
      data = { raw: text };
    }
    if (!res.ok) {
      throw new Error((data && (data.error || data.message)) || text || `HTTP ${res.status}`);
    }
    return data;
  }

  function unwrapList(data, keys) {
    if (Array.isArray(data)) return data;
    if (data && typeof data === 'object') {
      for (const k of keys) {
        if (Array.isArray(data[k])) return data[k];
      }
    }
    return [];
  }

  function extractErrorMessage(err) {
    if (!err) return tr('เกิดข้อผิดพลาดที่ไม่ทราบสาเหตุ', 'Unknown error');
    return typeof err === 'string' ? err : err.message || String(err);
  }

  function normalizeRepoKey(repoId) {
    return String(repoId || '')
      .trim()
      .toLowerCase()
      .replace(/^models--/, '')
      .replace(/--/g, '/');
  }

  function isRepoLocal(repoId) {
    return Boolean(repoId) && state.localRepoSet.has(normalizeRepoKey(repoId));
  }

  // Never persist token to localStorage/sessionStorage.
  function getHfToken() {
    const input = document.getElementById('hf-token-input');
    return input ? String(input.value || '').trim() : '';
  }

  function buildAuthHeaders(extra) {
    const headers = Object.assign({}, extra || {});
    const token = getHfToken();
    if (token) headers['X-HF-Token'] = token;
    return headers;
  }

  function getRevisionInput() {
    const el = document.getElementById('hf-rev-input');
    const rev = el ? String(el.value || '').trim() : '';
    return rev || 'main';
  }

  function parseIncludePatterns() {
    const sel = document.getElementById('hf-pattern-select');
    const custom = document.getElementById('hf-pattern-custom');
    const selVal = sel ? String(sel.value || '').trim() : '';
    const customVal = custom ? String(custom.value || '').trim() : '';

    let raw = '';
    if (selVal === 'custom') {
      raw = customVal;
    } else if (customVal) {
      raw = selVal && selVal !== 'all' ? `${selVal},${customVal}` : customVal;
    } else if (selVal && selVal !== 'all') {
      raw = selVal;
    }
    if (!raw) return [];

    const presets = {
      safetensors: ['*.safetensors'],
      gguf: ['*.gguf'],
      q4_k_m: ['*Q4_K_M*.gguf'],
      'gguf-q4': ['*Q4_K_M*.gguf'],
      q8_0: ['*Q8_0*.gguf'],
      mlx: ['*.safetensors', '*.npz'],
      onnx: ['*.onnx', '*.onnx_data'],
    };
    const preset = presets[raw.toLowerCase()];
    if (preset) return preset.slice();

    return raw
      .split(/[\s,]+/)
      .map((p) => p.trim())
      .filter(Boolean);
  }

  function formatEngineLabel(slug, compact) {
    const key = String(slug || '').trim().toLowerCase();
    return (compact ? ENGINE_LABELS_COMPACT : ENGINE_LABELS_FULL)[key] || String(slug || '').trim();
  }

  function renderEnginePills(engines, compact) {
    if (!Array.isArray(engines) || !engines.length) return '';
    return engines
      .map((eng) => `<span class="pill pill-dim hf-pill-xs">${esc(formatEngineLabel(eng, compact))}</span>`)
      .join('');
  }

  function formatStatusMeta(status) {
    switch (String(status || '').toLowerCase()) {
      case 'queued':
        return { label: tr('รอคิว', 'Queued'), cls: 'pill-dim' };
      case 'downloading':
        return { label: tr('กำลังดาวน์โหลด', 'Downloading'), cls: 'pill-run' };
      case 'completed':
        return { label: tr('เสร็จสมบูรณ์', 'Completed'), cls: 'pill-ok' };
      case 'failed':
        return { label: tr('ล้มเหลว', 'Failed'), cls: 'pill-bad' };
      case 'cancelled':
        return { label: tr('ยกเลิกแล้ว', 'Cancelled'), cls: 'pill-dim' };
      default:
        return { label: String(status || 'unknown'), cls: 'pill-dim' };
    }
  }

  function formatPillClass(fmt) {
    const f = String(fmt || '').toLowerCase();
    if (f.includes('mlx')) return 'pill-accent';
    if (f.includes('gguf') || f.includes('tensorrt') || f.includes('trt')) return 'pill-ok';
    if (f.includes('safetensors')) return 'pill-hf';
    if (f.includes('exl2') || f.includes('onnx') || f.includes('openvino')) return 'pill-warn';
    return 'pill-dim';
  }

  function highlightDownloadsQueue() {
    const container = document.getElementById('hf-downloads-list');
    if (!container) return;
    const target =
      typeof container.closest === 'function'
        ? container.closest('.card, section') || container
        : container;
    if (typeof target.scrollIntoView === 'function') {
      try {
        target.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      } catch (_) {
        try {
          target.scrollIntoView();
        } catch (__) {}
      }
    }
    if (target.classList) {
      target.classList.remove('hf-highlight-pulse');
      void target.offsetWidth;
      target.classList.add('hf-highlight-pulse');
      setTimeout(() => target.classList.remove('hf-highlight-pulse'), 1400);
    }
  }

  function injectScopedStyles() {
    if (document.getElementById('pf-hf-inline-styles')) return;
    const style = document.createElement('style');
    style.id = 'pf-hf-inline-styles';
    style.textContent = `
      .hf-pill-xs{font-size:11px;padding:1px 7px}
      .hf-beyond-paper-badge{font-weight:600}
      .hf-pills-row,.hf-actions-row{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
      .hf-actions-row{margin-top:auto;padding-top:6px;justify-content:flex-end}
      .hf-desc{font-size:13px;line-height:1.45;color:var(--ink);margin:0}
      .hf-dl-item{padding:12px 14px;border-radius:var(--radius-sm,8px);border:1px solid var(--line);background:var(--card-alt);display:flex;flex-direction:column;gap:8px;margin-bottom:10px}
      .hf-dl-item:last-child{margin-bottom:0}
      .hf-error-banner{padding:8px 10px;border-radius:var(--radius-xs,6px);background:var(--bad-soft,rgba(220,38,38,.12));border:1px solid var(--bad,#dc2626);color:var(--ink);font-size:13px;line-height:1.4;word-break:break-word}
      .hf-error-hint{margin-top:4px;font-size:12px;color:var(--dim)}
      .hf-license-banner{margin-top:10px;padding:10px 12px;border-radius:var(--radius-sm,8px);border:1px solid var(--line);background:var(--card-alt);display:flex;flex-direction:column;gap:8px;font-size:13px;line-height:1.45}
      .hf-license-banner.is-free{border-color:var(--ok,#16a34a)}
      .hf-license-banner.is-sharealike{border-color:var(--warn,#d97706)}
      .hf-license-banner.is-quarantined{border-color:var(--bad,#dc2626)}
      .hf-license-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px}
      .hf-license-reason{margin:0;color:var(--ink);font-size:13px;line-height:1.45}
      .hf-license-taint{padding:7px 10px;border-radius:var(--radius-xs,6px);background:var(--bad-soft,rgba(220,38,38,.12));border:1px solid var(--bad,#dc2626);color:var(--ink);font-size:12px;font-weight:600;line-height:1.4}
      :where(.badge-free){background:var(--ok-soft,rgba(22,163,74,.14));color:var(--ok,#16a34a);border:1px solid var(--ok,#16a34a)}
      :where(.badge-sharealike){background:var(--warn-soft,rgba(217,119,6,.14));color:var(--warn,#d97706);border:1px solid var(--warn,#d97706)}
      :where(.badge-quarantined){background:var(--bad-soft,rgba(220,38,38,.14));color:var(--bad,#dc2626);border:1px solid var(--bad,#dc2626)}
      .hf-files-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px}
      .hf-mono-wrap{font-family:var(--font-mono,monospace);overflow-wrap:anywhere;word-break:break-word}
      .hf-copy-btn.is-copied{color:var(--ok,#16a34a);border-color:var(--ok,#16a34a)}
      .progress-fill.is-active{animation:stripe-move .85s linear infinite,pfHfGlow 1.8s ease-in-out infinite}
      .hf-grid-filtering .model-card{animation:pfHfCardIn .2s ease both}
      .hf-highlight-pulse{animation:pfHfPulse 1.3s ease}
      @keyframes pfHfPulse{0%{box-shadow:0 0 0 0 rgba(245,158,11,.65)}70%{box-shadow:0 0 0 10px rgba(245,158,11,0)}100%{box-shadow:0 0 0 0 rgba(245,158,11,0)}}
      @keyframes pfHfGlow{0%,100%{filter:brightness(1)}50%{filter:brightness(1.14)}}
      @keyframes pfHfCardIn{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:translateY(0)}}
      @media (prefers-reduced-motion:reduce){.progress-fill.is-active,.hf-grid-filtering .model-card,.hf-highlight-pulse{animation:none!important}}
    `;
    document.head.appendChild(style);
  }

  async function copyRepoId(repoId, btnEl) {
    const cleanId = String(repoId || '').trim();
    if (!cleanId) return;

    let copied = false;
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        await navigator.clipboard.writeText(cleanId);
        copied = true;
      }
    } catch (_) {
      copied = false;
    }

    if (!copied) {
      try {
        const ta = document.createElement('textarea');
        ta.value = cleanId;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.top = '-9999px';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.focus();
        ta.select();
        copied = document.execCommand('copy');
        document.body.removeChild(ta);
      } catch (_) {
        copied = false;
      }
    }

    if (!copied) {
      toast(tr('คัดลอก Repo ID ไม่สำเร็จ', 'Failed to copy Repo ID'), 'error');
      return;
    }

    toast(tr(`คัดลอก ${cleanId} แล้ว`, `Copied ${cleanId}`), 'success');
    if (btnEl) {
      if (!btnEl.dataset.origLabel) btnEl.dataset.origLabel = btnEl.textContent || '';
      btnEl.classList.add('is-copied');
      btnEl.textContent = `✓ ${tr('คัดลอกแล้ว', 'Copied')}`;
      if (btnEl._copyResetTimer) clearTimeout(btnEl._copyResetTimer);
      btnEl._copyResetTimer = setTimeout(() => {
        btnEl.classList.remove('is-copied');
        if (btnEl.dataset.origLabel) btnEl.textContent = btnEl.dataset.origLabel;
        btnEl._copyResetTimer = null;
      }, 1500);
    }
  }

  // --- 1. Direct Download & Global One-Click Download ----------------------

  function showOfflineDownloadToast() {
    toast(
      tr(
        'รัน "panyaforge serve" เพื่อเริ่มดาวน์โหลดโมเดลจาก HuggingFace',
        'Run "panyaforge serve" to download models from HuggingFace'
      ),
      'warning'
    );
  }

  function buildDownloadKey(repoId, revision, includePatterns) {
    const patterns = Array.isArray(includePatterns) ? includePatterns.slice().sort().join(',') : '';
    return `${normalizeRepoKey(repoId)}@${String(revision || 'main').trim().toLowerCase()}::${patterns}`;
  }

  async function startDownload(opts) {
    if (!isLiveMode()) {
      showOfflineDownloadToast();
      return null;
    }

    const repoId = String((opts && opts.repo_id) || '').trim();
    if (!repoId) {
      toast(
        tr(
          'กรุณาระบุ HuggingFace Repo ID เช่น scb10x/typhoon2.1-gemma3-4b',
          'Please enter a HuggingFace Repo ID (e.g. scb10x/typhoon2.1-gemma3-4b)'
        ),
        'warning'
      );
      const repoInput = document.getElementById('hf-repo-input');
      if (repoInput) repoInput.focus();
      return null;
    }

    const revision = String((opts && opts.revision) || 'main').trim() || 'main';
    const includePatterns = Array.isArray(opts && opts.include_patterns)
      ? opts.include_patterns.filter(Boolean)
      : [];
    const triggerEl = opts && opts.triggerEl ? opts.triggerEl : null;
    const reqKey = buildDownloadKey(repoId, revision, includePatterns);

    // Prevent accidental duplicate POSTs from rapid double-clicks or in-flight calls.
    if (state.inFlightDownloads.has(reqKey)) return null;
    if (triggerEl && triggerEl.dataset && triggerEl.dataset.hfSubmitting === '1') return null;
    const lastStartedAt = state.recentDownloadStarts.get(reqKey) || 0;
    if (lastStartedAt && Date.now() - lastStartedAt < DOWNLOAD_DEBOUNCE_MS) return null;

    const token = getHfToken();

    const payload = {
      repo_id: repoId,
      revision,
      include_patterns: includePatterns,
    };
    if (token) payload.token = token;

    const repoInput = document.getElementById('hf-repo-input');
    if (repoInput && repoInput.value.trim() !== repoId) {
      repoInput.value = repoId;
    }

    state.inFlightDownloads.add(reqKey);
    if (triggerEl) {
      if (triggerEl.dataset) triggerEl.dataset.hfSubmitting = '1';
      triggerEl.disabled = true;
      if (typeof triggerEl.setAttribute === 'function') {
        triggerEl.setAttribute('aria-busy', 'true');
      }
    }

    try {
      const resp = await api('/api/hf/download', {
        method: 'POST',
        headers: buildAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
      });
      state.recentDownloadStarts.set(reqKey, Date.now());
      const task = resp && resp.task ? resp.task : resp;
      if (task && task.id) {
        ingestTask(task, false);
        renderDownloads();
        ensurePollingState();
      } else {
        loadDownloads(false);
      }

      const fileSuffix = includePatterns.length === 1 ? ` (${includePatterns[0]})` : '';
      toast(
        tr(`เริ่มดาวน์โหลด ${repoId}${fileSuffix} แล้ว`, `Started downloading ${repoId}${fileSuffix}`),
        'success'
      );
      highlightDownloadsQueue();
      return task;
    } catch (err) {
      const msg = extractErrorMessage(err);
      const isNetworkErr =
        (err && err.status === 0) || /failed to fetch|networkerror|load failed/i.test(msg);
      if (isNetworkErr) {
        showOfflineDownloadToast();
      } else {
        toast(tr(`เริ่มดาวน์โหลดไม่สำเร็จ: ${msg}`, `Download failed to start: ${msg}`), 'error');
      }
      return null;
    } finally {
      state.inFlightDownloads.delete(reqKey);
      if (triggerEl) {
        if (triggerEl.dataset) delete triggerEl.dataset.hfSubmitting;
        if (typeof triggerEl.removeAttribute === 'function') {
          triggerEl.removeAttribute('aria-busy');
        }
        const liveOnly =
          typeof triggerEl.hasAttribute === 'function' && triggerEl.hasAttribute('data-live-only');
        triggerEl.disabled = liveOnly ? !isLiveMode() : false;
      }
    }
  }

  async function openDownload(repoId, opts) {
    const cleanId = String(repoId || '').trim();
    if (typeof PF.switchTab === 'function') PF.switchTab('tab-hf');

    const repoInput = document.getElementById('hf-repo-input');
    if (repoInput && cleanId) repoInput.value = cleanId;

    const revInput = document.getElementById('hf-rev-input');
    if (revInput && opts && opts.revision) revInput.value = opts.revision;

    highlightDownloadsQueue();

    if (!opts || opts.autoStart !== false) {
      if (!isLiveMode()) {
        showOfflineDownloadToast();
        return null;
      }
      if (cleanId) {
        return startDownload({
          repo_id: cleanId,
          revision: (opts && opts.revision) || getRevisionInput(),
          include_patterns: (opts && opts.include_patterns) || [],
          triggerEl:
            (opts && opts.triggerEl) || document.getElementById('btn-hf-direct-download') || null,
        });
      }
    }
    return null;
  }

  async function inspectFiles(repoIdOverride, revOverride) {
    if (!isLiveMode()) {
      toast(
        tr(
          'รัน "panyaforge serve" เพื่อตรวจสอบไฟล์บน HuggingFace',
          'Run "panyaforge serve" to inspect HuggingFace files'
        ),
        'warning'
      );
      return;
    }

    const repoInput = document.getElementById('hf-repo-input');
    const repoId = String(
      repoIdOverride != null ? repoIdOverride : (repoInput && repoInput.value) || ''
    ).trim();
    const revision = String(revOverride != null ? revOverride : getRevisionInput()).trim() || 'main';

    if (!repoId) {
      toast(tr('กรุณาระบุ Repo ID ก่อนตรวจสอบไฟล์', 'Enter a Repo ID before inspecting files'), 'warning');
      if (repoInput) repoInput.focus();
      return;
    }
    if (repoInput) repoInput.value = repoId;

    const panel = document.getElementById('hf-files-panel');
    const listEl = document.getElementById('hf-files-list');
    if (panel) {
      panel.hidden = false;
      panel.classList.remove('hidden', 'd-none');
      panel.style.display = '';
      try {
        panel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      } catch (_) {}
    }
    if (listEl) {
      listEl.innerHTML = `<p class="empty-state">${esc(
        tr(`กำลังโหลดรายการไฟล์ของ ${repoId}...`, `Loading files for ${repoId}...`)
      )}</p>`;
    }

    try {
      const qs = new URLSearchParams({ repo_id: repoId, revision });
      const data = await api(`/api/hf/files?${qs.toString()}`, {
        method: 'GET',
        headers: buildAuthHeaders(),
      });
      const files = unwrapList(data, ['files', 'items', 'entries']);
      const totalBytes =
        data && typeof data.total_bytes === 'number'
          ? data.total_bytes
          : files.reduce((sum, f) => sum + (Number(f.size) || 0), 0);
      state.inspected = { repoId, revision, files, totalBytes };
      renderInspectedFiles();
    } catch (err) {
      const msg = extractErrorMessage(err);
      if (listEl) {
        const isAuthErr = /401|403|gated|token|auth/i.test(msg);
        listEl.innerHTML = `
          <div class="hf-error-banner">
            <div>${esc(msg)}</div>
            ${
              isAuthErr
                ? `<div class="hf-error-hint">${esc(
                    tr(
                      'โมเดลนี้อาจเป็นแบบ Gated — กรุณายอมรับ License บน HuggingFace แล้วใส่ HF Token ด้านบน',
                      'This repo may be gated — accept its license on HuggingFace and enter an HF Token above.'
                    )
                  )}</div>`
                : ''
            }
          </div>
        `;
      }
      toast(tr(`ตรวจสอบไฟล์ไม่สำเร็จ: ${msg}`, `Failed to inspect files: ${msg}`), 'error');
    }
  }

  function renderInspectedFiles() {
    const listEl = document.getElementById('hf-files-list');
    if (!listEl || !state.inspected) return;

    const { repoId, revision, files, totalBytes } = state.inspected;
    if (!files || !files.length) {
      listEl.innerHTML = `<p class="empty-state">${esc(
        tr('ไม่พบไฟล์ใน Repository นี้', 'No files found in this repository.')
      )}</p>`;
      return;
    }

    const sorted = files.slice().sort((a, b) => (Number(b.size) || 0) - (Number(a.size) || 0));
    const rows = sorted
      .map((f) => {
        const filePath = String(f.path || f.rfilename || '');
        const lower = filePath.toLowerCase();
        let kindPill = '';
        if (lower.endsWith('.gguf')) kindPill = '<span class="pill pill-ok hf-pill-xs">GGUF</span>';
        else if (lower.endsWith('.safetensors')) kindPill = '<span class="pill pill-hf hf-pill-xs">Safetensors</span>';
        else if (lower.endsWith('.onnx')) kindPill = '<span class="pill pill-warn hf-pill-xs">ONNX</span>';
        else if (lower.endsWith('.engine')) kindPill = '<span class="pill pill-ok hf-pill-xs">TRT</span>';

        return `
          <tr>
            <td class="hf-mono-wrap">${esc(filePath)} ${kindPill}</td>
            <td class="n" style="white-space:nowrap">${esc(fmtBytes(f.size || 0))}</td>
            <td style="text-align:right;white-space:nowrap">
              <button type="button" class="btn btn-sm btn-hf"
                data-hf-action="download-single-file"
                data-repo="${esc(repoId)}"
                data-rev="${esc(revision)}"
                data-file="${esc(filePath)}">
                ${esc(tr('โหลดไฟล์นี้', 'Download Only This File'))}
              </button>
            </td>
          </tr>
        `;
      })
      .join('');

    listEl.innerHTML = `
      <div class="hf-files-head">
        <div>
          <strong class="hf-mono-wrap">${esc(repoId)}</strong>
          <span class="card-meta" style="display:inline;margin-left:6px">@ ${esc(revision)} · ${esc(String(files.length))} ${esc(tr('ไฟล์', 'files'))} · ${esc(fmtBytes(totalBytes))}</span>
        </div>
        <div class="hf-pills-row">
          <button type="button" class="btn btn-sm btn-hf"
            data-hf-action="download-repo"
            data-repo="${esc(repoId)}"
            data-rev="${esc(revision)}">
            ${esc(tr('ดาวน์โหลดทั้งหมด', 'Download All Files'))}
          </button>
          <button type="button" class="btn btn-sm btn-secondary" data-hf-action="close-files">
            ${esc(tr('ปิด', 'Close'))}
          </button>
        </div>
      </div>
      <div class="box table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">${esc(tr('ชื่อไฟล์', 'File'))}</th>
              <th scope="col" class="n">${esc(tr('ขนาด', 'Size'))}</th>
              <th scope="col" style="text-align:right">${esc(tr('ดาวน์โหลด', 'Action'))}</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    `;
  }

  function getLicenseTierMeta(tier) {
    switch (String(tier || '').trim().toLowerCase()) {
      case 'free_commercial':
        return {
          cls: 'badge-free',
          bannerCls: 'is-free',
          label: tr('ใช้เชิงพาณิชย์ได้ฟรี', 'Free Commercial'),
        };
      case 'share_alike':
        return {
          cls: 'badge-sharealike',
          bannerCls: 'is-sharealike',
          label: tr('ShareAlike', 'ShareAlike'),
        };
      case 'non_commercial':
        return {
          cls: 'badge-quarantined',
          bannerCls: 'is-quarantined',
          label: tr('ห้ามใช้เชิงพาณิชย์', 'Non-Commercial'),
        };
      case 'rag_only':
        return {
          cls: 'badge-quarantined',
          bannerCls: 'is-quarantined',
          label: tr('RAG เท่านั้น', 'RAG Only'),
        };
      case 'quarantined':
        return {
          cls: 'badge-quarantined',
          bannerCls: 'is-quarantined',
          label: tr('กักกัน (Quarantined)', 'Quarantined'),
        };
      default:
        return {
          cls: 'pill-dim',
          bannerCls: 'is-unknown',
          label: tr('ไม่ทราบสิทธิ์การใช้งาน', 'Unknown'),
        };
    }
  }

  function extractCatalogLicense(model) {
    if (!model || typeof model !== 'object') return '';
    const direct = String(model.license || model.card_license || '').trim();
    if (direct) return direct;
    if (Array.isArray(model.tags)) {
      for (const tag of model.tags) {
        const s = String(tag || '').trim();
        if (/^license:/i.test(s)) {
          const val = s.slice(8).trim();
          if (val) return val;
        }
      }
    }
    return '';
  }

  function classifyLicenseBadgeClass(licenseStr) {
    const s = String(licenseStr || '').trim().toLowerCase();
    if (!s) return 'pill-dim';
    if (
      /non[-_\s]?commercial|\bcc[-_\s]?by[-_\s]?nc\b|\bcc[-_\s]?by[-_\s]?nd\b|research[-_\s]?only|llama|gemma|openrail|rail[-_\s]?m|proprietary|quarantin|no[-_\s]?distill/.test(
        s
      )
    ) {
      return 'badge-quarantined';
    }
    if (/\bcc[-_\s]?by[-_\s]?sa\b|\b(a|l)?gpl\b|\bmpl\b|\bodbl\b|\beupl\b|\bepl\b/.test(s)) {
      return 'badge-sharealike';
    }
    if (
      /\bmit\b|\bapache\b|\bbsd\b|\bcc0\b|\bcc[-_\s]?by\b|unlicense|\bisc\b|public[-_\s]?domain|\bodc[-_\s]?by\b|\bpddl\b|\bzlib\b|\bwtfpl\b/.test(
        s
      )
    ) {
      return 'badge-free';
    }
    return 'pill-dim';
  }

  function renderLicenseBadge() {
    const badgeEl = document.getElementById('hf-license-badge');
    const decision = state.licenseDecision;
    if (!badgeEl || !decision) return;

    badgeEl.hidden = false;
    badgeEl.classList.remove('hidden', 'd-none');
    badgeEl.style.display = '';

    const tierMeta = getLicenseTierMeta(decision.tier);
    const taintRisk = decision.distillation_taint_risk === true;
    const bannerCls = taintRisk ? 'is-quarantined' : tierMeta.bannerCls;
    const normalizedLicense = String(decision.normalized_license || 'unknown').trim() || 'unknown';
    const repoLabel = String(decision.dataset_name || '').trim();
    const allowTrain = decision.allowed_for_training === true;
    const allowRag = decision.allowed_for_rag === true;
    const reason = isThai()
      ? decision.reason_th || decision.reason_en || ''
      : decision.reason_en || decision.reason_th || '';

    const taintHtml = taintRisk
      ? `<div class="hf-license-taint" role="alert">⚠ ${esc(
          tr(
            'คำเตือน Distillation Taint: พบสัญญาณข้อมูลสังเคราะห์หรือข้อห้ามการกลั่นโมเดล — ไม่อนุญาตให้นำไปเทรนน้ำหนักเชิงพาณิชย์',
            'Distillation Taint Risk: Detected synthetic or no-distillation restriction — blocked from commercial weight training.'
          )
        )}</div>`
      : '';

    badgeEl.innerHTML = `
      <div class="hf-license-banner ${esc(bannerCls)}" role="status">
        <div class="hf-license-head">
          <div class="hf-pills-row">
            ${repoLabel ? `<strong class="hf-mono-wrap">${esc(repoLabel)}</strong>` : ''}
            <span class="pill pill-dim hf-pill-xs">${esc(tr('ลิขสิทธิ์', 'License'))}: ${esc(normalizedLicense)}</span>
            <span class="pill ${esc(tierMeta.cls)} hf-pill-xs">${esc(tierMeta.label)}</span>
          </div>
          <div class="hf-pills-row">
            <span class="pill ${allowTrain ? 'pill-ok' : 'pill-bad'} hf-pill-xs">${
              allowTrain
                ? `✓ ${esc(tr('อนุญาตเทรน', 'Training Allowed'))}`
                : `✕ ${esc(tr('ห้ามเทรน', 'Training Blocked'))}`
            }</span>
            <span class="pill ${allowRag ? 'pill-ok' : 'pill-bad'} hf-pill-xs">${
              allowRag
                ? `✓ ${esc(tr('อนุญาต RAG', 'RAG Allowed'))}`
                : `✕ ${esc(tr('ห้าม RAG', 'RAG Blocked'))}`
            }</span>
          </div>
        </div>
        ${taintHtml}
        ${reason ? `<p class="hf-license-reason">${esc(reason)}</p>` : ''}
      </div>
    `;
  }

  async function checkLicense(repoIdOverride, triggerEl) {
    const repoInput = document.getElementById('hf-repo-input');
    const repoId = String(
      repoIdOverride != null ? repoIdOverride : (repoInput && repoInput.value) || ''
    ).trim();

    if (!repoId) {
      toast(
        tr(
          'กรุณาระบุ Repo ID ก่อนตรวจสอบ License',
          'Please enter a Repo ID before checking license'
        ),
        'error'
      );
      if (repoInput) repoInput.focus();
      return null;
    }

    if (!isLiveMode()) {
      toast(
        tr(
          'รัน "panyaforge serve" เพื่อตรวจสอบสิทธิ์การใช้งานโมเดล',
          'Run "panyaforge serve" to check model license safety'
        ),
        'warning'
      );
      return null;
    }

    if (repoInput) repoInput.value = repoId;

    const badgeEl = document.getElementById('hf-license-badge');
    if (badgeEl) {
      badgeEl.hidden = false;
      badgeEl.classList.remove('hidden', 'd-none');
      badgeEl.style.display = '';
      badgeEl.innerHTML = `<p class="empty-state">${esc(
        tr(`กำลังตรวจสอบสิทธิ์การใช้งานของ ${repoId}...`, `Checking license safety for ${repoId}...`)
      )}</p>`;
    }

    if (triggerEl) {
      triggerEl.disabled = true;
      if (typeof triggerEl.setAttribute === 'function') {
        triggerEl.setAttribute('aria-busy', 'true');
      }
    }

    try {
      const payload = { repo_id: repoId };
      const decision =
        typeof PF.api === 'function'
          ? await PF.api('/api/hf/license-check', { method: 'POST', body: payload })
          : await api('/api/hf/license-check', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(payload),
            });
      state.licenseDecision = decision;
      renderLicenseBadge();
      return decision;
    } catch (err) {
      const msg = extractErrorMessage(err);
      state.licenseDecision = null;
      if (badgeEl) {
        badgeEl.innerHTML = `<div class="hf-error-banner">${esc(msg)}</div>`;
      }
      toast(tr(`ตรวจสอบ License ไม่สำเร็จ: ${msg}`, `License check failed: ${msg}`), 'error');
      return null;
    } finally {
      if (triggerEl) {
        if (typeof triggerEl.removeAttribute === 'function') {
          triggerEl.removeAttribute('aria-busy');
        }
        const liveOnly =
          typeof triggerEl.hasAttribute === 'function' && triggerEl.hasAttribute('data-live-only');
        triggerEl.disabled = liveOnly ? !isLiveMode() : false;
      }
    }
  }

  // --- 2. Live HuggingFace Hub Search --------------------------------------

  async function runSearch() {
    if (!isLiveMode()) {
      toast(
        tr(
          'รัน "panyaforge serve" เพื่อค้นหาโมเดลบน HuggingFace',
          'Run "panyaforge serve" to search HuggingFace Hub'
        ),
        'warning'
      );
      return;
    }

    const input = document.getElementById('hf-search-input');
    const filterSel = document.getElementById('hf-filter-select');
    const resultsEl = document.getElementById('hf-search-results');
    const btn = document.getElementById('btn-hf-search');

    const query = input ? String(input.value || '').trim() : '';
    const filterRaw = filterSel ? String(filterSel.value || '').trim() : '';
    const filter = filterRaw && filterRaw !== 'all' ? filterRaw : '';

    state.hasSearched = true;
    if (resultsEl) {
      resultsEl.innerHTML = `<p class="empty-state">${esc(
        tr('กำลังค้นหาโมเดลบน HuggingFace Hub...', 'Searching HuggingFace Hub...')
      )}</p>`;
    }
    if (btn) btn.disabled = true;

    try {
      const qs = new URLSearchParams({ q: query, limit: '18' });
      if (filter) qs.set('filter', filter);

      const data = await api(`/api/hf/search?${qs.toString()}`, {
        method: 'GET',
        headers: buildAuthHeaders(),
      });
      state.searchResults = unwrapList(data, ['models', 'results', 'items']);
      renderSearchResults();
    } catch (err) {
      const msg = extractErrorMessage(err);
      if (resultsEl) resultsEl.innerHTML = `<div class="hf-error-banner">${esc(msg)}</div>`;
      toast(tr(`ค้นหา HuggingFace ไม่สำเร็จ: ${msg}`, `HuggingFace search failed: ${msg}`), 'error');
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function renderSearchResults() {
    const resultsEl = document.getElementById('hf-search-results');
    if (!resultsEl || !state.hasSearched) return;

    if (!state.searchResults.length) {
      resultsEl.innerHTML = `<p class="empty-state">${esc(
        tr('ไม่พบโมเดลที่ตรงกับคำค้นหา ลองเปลี่ยนคำค้นหรือฟิลเตอร์', 'No matching models found. Try another query or filter.')
      )}</p>`;
      return;
    }

    resultsEl.innerHTML = state.searchResults
      .map((m) => {
        const repoId = String(m.id || '');
        const downloaded = Boolean(m.downloaded) || isRepoLocal(repoId);
        const pipeline = m.pipeline_tag ? `<span class="pill pill-dim hf-pill-xs">${esc(m.pipeline_tag)}</span>` : '';
        const beyondPaperPill = renderBeyondPaperRoleBadge(m);
        const gatedPill = m.gated
          ? `<span class="pill pill-warn hf-pill-xs">🔒 ${esc(tr('Gated', 'Gated'))}</span>`
          : '';
        const dlPill = downloaded
          ? `<span class="pill pill-ok hf-pill-xs">✓ ${esc(tr('ดาวน์โหลดแล้ว', 'Downloaded'))}</span>`
          : '';
        const enginesHtml = renderEnginePills(m.engines || [], true);
        const desc = isThai()
          ? m.description_th || m.description_en || ''
          : m.description_en || m.description_th || '';

        return `
          <article class="model-card">
            <div class="card-head">
              <div class="card-title hf-mono-wrap" style="font-size:15px">${esc(repoId)}</div>
              <div class="hf-pills-row">${dlPill}${gatedPill}</div>
            </div>
            <div class="card-meta hf-pills-row">
              <span>⬇ ${esc(fmtCount(m.downloads))}</span>
              <span>♥ ${esc(fmtCount(m.likes))}</span>
              ${beyondPaperPill}
              ${pipeline}
            </div>
            ${desc ? `<p class="hf-desc">${esc(desc)}</p>` : ''}
            ${enginesHtml ? `<div class="hf-pills-row">${enginesHtml}</div>` : ''}
            <div class="hf-actions-row">
              <button type="button" class="btn btn-sm btn-ghost hf-copy-btn"
                data-hf-action="copy-repo"
                data-repo="${esc(repoId)}"
                title="${esc(tr('คัดลอก Repo ID', 'Copy Repo ID'))}"
                aria-label="${esc(tr(`คัดลอก Repo ID ${repoId}`, `Copy Repo ID ${repoId}`))}">
                📋 ${esc(tr('คัดลอก Repo ID', 'Copy Repo ID'))}
              </button>
              <button type="button" class="btn btn-sm btn-secondary"
                data-hf-action="inspect-repo"
                data-repo="${esc(repoId)}">
                ${esc(tr('ดูไฟล์', 'Inspect Files'))}
              </button>
              <button type="button" class="btn btn-sm btn-hf"
                data-hf-action="download-repo"
                data-repo="${esc(repoId)}">
                ⬇ ${esc(tr('ดาวน์โหลด', 'Download'))}
              </button>
            </div>
          </article>
        `;
      })
      .join('');
  }

  // --- 3. Curated Thai & International Models Grid -------------------------

  function matchesCatalogCategory(model, category) {
    const cat = String(category || 'all').trim().toLowerCase();
    if (!cat || cat === 'all') return true;
    if (!model || typeof model !== 'object') return false;

    const id = String(model.id || '').toLowerCase();
    const pipeline = String(model.pipeline_tag || '').toLowerCase();
    const descEn = String(model.description_en || '').toLowerCase();
    const descTh = String(model.description_th || '').toLowerCase();
    const sizeHint = String(model.size_hint || '').toLowerCase();
    const tags = Array.isArray(model.tags) ? model.tags.map((t) => String(t || '').toLowerCase()) : [];
    const engines = Array.isArray(model.engines)
      ? model.engines.map((e) => String(e || '').toLowerCase())
      : [];
    const recFor = Array.isArray(model.recommended_for)
      ? model.recommended_for.map((r) => String(r || '').toLowerCase())
      : [];

    const hasTag = (list) => list.some((k) => tags.includes(k));
    const hasEngine = (list) => list.some((k) => engines.includes(k));
    const hasRec = (list) => list.some((k) => recFor.includes(k));

    switch (cat) {
      case 'thai':
        return (
          hasTag(['thai', 'typhoon']) ||
          /typhoon|scb10x|openthaigpt|wangchan|\bthai\b/.test(id) ||
          /\bthai\b|typhoon/.test(descEn) ||
          /ภาษาไทย|ไต้ฝุ่น|typhoon/.test(descTh)
        );
      case 'thai_preset':
        return (
          hasTag(['thai', 'typhoon', 'qwen', 'gemma']) ||
          /typhoon|scb10x|openthaigpt|wangchan|qwen|gemma|\bthai\b/.test(id) ||
          /\b(thai|typhoon|qwen|gemma)\b/.test(descEn) ||
          /ภาษาไทย|ไต้ฝุ่น|typhoon|qwen|gemma/.test(descTh)
        );
      case 'mac16': {
        const haystack = `${id} ${sizeHint} ${descEn} ${descTh}`;
        const paramMatches = haystack.match(/\b(\d+(?:\.\d+)?)\s*b\b/gi) || [];
        const paramSizes = paramMatches
          .map((tok) => parseFloat(tok))
          .filter((n) => Number.isFinite(n) && n > 0);
        const maxParam = paramSizes.length ? Math.max.apply(null, paramSizes) : null;
        if (maxParam !== null && maxParam > 9) return false;
        const isMlxFriendly =
          hasEngine(['mlx', 'llama_cpp', 'llama-cpp', 'gguf', 'ollama']) ||
          hasTag(['mlx', 'apple-silicon', 'apple_silicon', 'gguf', '4bit', 'q4']) ||
          /\b(mlx|mlx-community|gguf|4bit|q4_k_m)\b/.test(haystack);
        return (maxParam !== null && maxParam <= 9) || isMlxFriendly;
      }
      case 'rtx':
        return (
          hasEngine(['vllm', 'sglang', 'tensorrt_llm', 'tensorrt-llm', 'trt']) ||
          hasTag([
            'rtx',
            'awq',
            'bnb',
            'bitsandbytes',
            'vllm',
            'sglang',
            'tensorrt_llm',
            'tensorrt-llm',
            'cuda',
          ]) ||
          /\b(awq|bnb|bitsandbytes|rtx|vllm|sglang|tensorrt)\b/.test(`${id} ${sizeHint} ${descEn}`)
        );
      case 'mlx':
        return (
          hasEngine(['mlx']) ||
          hasTag(['mlx', 'apple-silicon', 'apple_silicon']) ||
          /\bmlx\b|mlx-community/.test(`${id} ${sizeHint} ${descEn}`)
        );
      case 'gguf':
        return (
          hasEngine(['llama_cpp', 'llama-cpp', 'gguf', 'ollama']) ||
          hasTag(['gguf', 'llama_cpp', 'llama-cpp', 'ollama']) ||
          /\b(gguf|llama\.?cpp|ollama)\b/.test(`${id} ${sizeHint} ${descEn}`)
        );
      case 'multimodal':
        return (
          /image|vision|speech|audio|video|multimodal/.test(pipeline) ||
          hasTag(['ocr', 'asr', 'vlm', 'vision', 'speech', 'audio', 'multimodal']) ||
          hasRec(['vision_ocr', 'speech_asr', 'multimodal']) ||
          /\b(ocr|asr|vlm|vision|speech|whisper|multimodal)\b/.test(`${id} ${descEn}`)
        );
      case 'embeddings':
      case 'rag':
        return (
          pipeline === 'feature-extraction' ||
          pipeline === 'text-ranking' ||
          pipeline === 'sentence-similarity' ||
          Boolean(model.beyond_paper_role && String(model.beyond_paper_role).trim()) ||
          String(model.category || '').toLowerCase() === 'embeddings' ||
          String(model.category || '').toLowerCase() === 'rag' ||
          hasTag(['embeddings', 'embedding', 'rag', 'hybrid-rag', 'reranker', 'retrieval']) ||
          hasRec(['embeddings', 'reranker', 'hybrid_rag', 'rag']) ||
          /\b(bge|e5|nomic-embed|embed|rerank)\b/.test(`${id} ${descEn}`)
        );
      default:
        return (
          hasTag([cat]) ||
          hasEngine([cat]) ||
          String(model.category || '').toLowerCase() === cat ||
          pipeline === cat ||
          id.includes(cat) ||
          descEn.includes(cat) ||
          descTh.includes(cat)
        );
    }
  }

  function ensureEmbeddingTags(model) {
    const entry = Object.assign({}, model);
    entry.id = String(entry.id || entry.repo_id || '').trim();
    const rawTags = Array.isArray(entry.tags) ? entry.tags : [];
    const seenTags = new Set(
      rawTags.map((t) => String(t || '').trim().toLowerCase()).filter(Boolean)
    );
    const tags = rawTags.slice();
    if (!seenTags.has('embeddings')) {
      tags.push('embeddings');
      seenTags.add('embeddings');
    }
    if (!seenTags.has('rag')) {
      tags.push('rag');
      seenTags.add('rag');
    }
    entry.tags = tags;
    if (!entry.category) {
      entry.category = 'embeddings';
    }
    return entry;
  }

  function mergeCatalogModels(baseModels, embeddingModels) {
    const merged = [];
    const indexByKey = new Map();

    for (const item of Array.isArray(baseModels) ? baseModels : []) {
      if (!item || typeof item !== 'object') continue;
      const id = String(item.id || item.repo_id || '').trim();
      if (!id) continue;
      const key = normalizeRepoKey(id);
      if (!key || indexByKey.has(key)) continue;
      const entry = item.id ? item : Object.assign({}, item, { id });
      indexByKey.set(key, merged.length);
      merged.push(entry);
    }

    for (const item of Array.isArray(embeddingModels) ? embeddingModels : []) {
      if (!item || typeof item !== 'object') continue;
      const tagged = ensureEmbeddingTags(item);
      if (!tagged.id) continue;
      const key = normalizeRepoKey(tagged.id);
      if (!key) continue;
      if (indexByKey.has(key)) {
        const idx = indexByKey.get(key);
        const existing = ensureEmbeddingTags(merged[idx]);
        if (!existing.beyond_paper_role && tagged.beyond_paper_role) {
          existing.beyond_paper_role = tagged.beyond_paper_role;
        }
        merged[idx] = existing;
      } else {
        indexByKey.set(key, merged.length);
        merged.push(tagged);
      }
    }

    return merged;
  }

  function ensureEmbeddingsFilterPill() {
    const bar = document.getElementById('hf-catalog-filters');
    if (!bar) return;
    const hasEmbeddings = state.catalog.some((m) => matchesCatalogCategory(m, 'embeddings'));
    if (!hasEmbeddings) return;
    if (bar.querySelector('[data-hf-cat="embeddings"], [data-hf-cat="rag"]')) return;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'filter-pill';
    btn.setAttribute('data-hf-cat', 'embeddings');
    btn.setAttribute('aria-pressed', 'false');
    btn.textContent = tr('Embeddings / RAG', 'Embeddings / RAG');
    bar.appendChild(btn);
    syncCatalogFilterPills();
  }

  function syncCatalogFilterPills() {
    const bar = document.getElementById('hf-catalog-filters');
    if (!bar) return;
    const activeCat = state.catalogFilter || 'all';
    const buttons = bar.querySelectorAll('[data-hf-cat]');
    buttons.forEach((btn) => {
      const cat = String(btn.getAttribute('data-hf-cat') || 'all').trim().toLowerCase() || 'all';
      const isActive = cat === activeCat;
      btn.classList.toggle('is-active', isActive);
      btn.classList.toggle('active', isActive);
      btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
    });
  }

  function clearQuickPresetChips() {
    const bar = document.getElementById('hf-quick-presets');
    if (!bar) return;
    bar.querySelectorAll('button[data-hf-preset]').forEach((btn) => {
      btn.classList.remove('active');
      btn.setAttribute('aria-pressed', 'false');
    });
  }

  function setSearchFilterOptionIfPresent(val) {
    const filterSel = document.getElementById('hf-filter-select');
    if (!filterSel || !filterSel.options) return;
    const target = String(val || '').trim().toLowerCase();
    const matched = Array.from(filterSel.options).find(
      (opt) => String(opt.value || '').trim().toLowerCase() === target
    );
    if (matched) filterSel.value = matched.value;
  }

  function clearPresetManagedSearchInput() {
    const searchInput = document.getElementById('hf-search-input');
    if (searchInput && searchInput.dataset && searchInput.dataset.hfPresetManaged === '1') {
      searchInput.value = '';
      delete searchInput.dataset.hfPresetManaged;
    }
  }

  function applyHfQuickPreset(presetKey, clickedBtn) {
    const bar = document.getElementById('hf-quick-presets');
    const key = String(presetKey || '').trim().toLowerCase();
    if (!key) return;

    const wasActive = Boolean(clickedBtn && clickedBtn.classList.contains('active'));
    if (bar) {
      bar.querySelectorAll('button[data-hf-preset]').forEach((btn) => {
        const isTarget = btn === clickedBtn && !wasActive;
        btn.classList.toggle('active', isTarget);
        btn.setAttribute('aria-pressed', isTarget ? 'true' : 'false');
      });
    } else if (clickedBtn) {
      clickedBtn.classList.toggle('active', !wasActive);
      clickedBtn.setAttribute('aria-pressed', !wasActive ? 'true' : 'false');
    }

    if (wasActive) {
      clearPresetManagedSearchInput();
      setSearchFilterOptionIfPresent('');
      setCatalogFilter('all', { fromQuickPreset: true });
      toast(tr('แสดงโมเดลทั้งหมดแล้ว', 'Showing all curated models'), 'info');
      return;
    }

    const searchInput = document.getElementById('hf-search-input');
    const catalogFilters = document.getElementById('hf-catalog-filters');

    switch (key) {
      case 'thai': {
        if (
          searchInput &&
          (!String(searchInput.value || '').trim() ||
            (searchInput.dataset && searchInput.dataset.hfPresetManaged === '1'))
        ) {
          searchInput.value = 'typhoon';
          if (searchInput.dataset) searchInput.dataset.hfPresetManaged = '1';
        }
        setSearchFilterOptionIfPresent('thai');
        setCatalogFilter('thai_preset', { fromQuickPreset: true });
        toast(
          tr(
            'กรองโมเดลภาษาไทยแนะนำแล้ว',
            'Filtered recommended Thai-capable models (Qwen / Typhoon / Gemma)'
          ),
          'info'
        );
        break;
      }
      case 'mac16': {
        clearPresetManagedSearchInput();
        setSearchFilterOptionIfPresent('mlx');
        setCatalogFilter('mac16', { fromQuickPreset: true });
        toast(
          tr(
            'กรองโมเดลที่รันลื่นบน Mac 16GB แล้ว',
            'Filtered lightweight <= 9B & Apple Silicon MLX models for Mac 16GB'
          ),
          'info'
        );
        break;
      }
      case 'rtx': {
        clearPresetManagedSearchInput();
        setSearchFilterOptionIfPresent('');
        setCatalogFilter('rtx', { fromQuickPreset: true });
        toast(
          tr(
            'กรองโมเดลสำหรับการ์ดจอ RTX (vLLM / BnB / AWQ) แล้ว',
            'Filtered RTX GPU models (vLLM / BnB / AWQ)'
          ),
          'info'
        );
        break;
      }
      case 'ocr_asr': {
        clearPresetManagedSearchInput();
        const ocrChip = catalogFilters
          ? catalogFilters.querySelector(
              '[data-hf-cat="multimodal"], [data-hf-cat="ocr_asr"], [data-hf-cat="ocr"], [data-hf-cat="asr"]'
            )
          : null;
        const targetCat =
          (ocrChip && ocrChip.getAttribute('data-hf-cat')) || 'multimodal';
        setSearchFilterOptionIfPresent('image-text-to-text');
        setCatalogFilter(targetCat, { fromQuickPreset: true });
        toast(
          tr(
            'กรองโมเดล OCR และ ASR (อ่านภาพ/ถอดเสียง) แล้ว',
            'Filtered OCR & ASR multimodal models'
          ),
          'info'
        );
        break;
      }
      default:
        setCatalogFilter(key, { fromQuickPreset: true });
        break;
    }
  }

  function setCatalogFilter(category, opts) {
    const nextCat = String(category || 'all').trim().toLowerCase() || 'all';
    state.catalogFilter = nextCat;
    if (!opts || !opts.fromQuickPreset) {
      clearQuickPresetChips();
    }
    syncCatalogFilterPills();
    renderCatalog(true);
  }

  async function loadCatalog() {
    if (!isLiveMode()) return;
    const grid = document.getElementById('hf-catalog-grid');
    try {
      const [data, embData] = await Promise.all([
        api('/api/hf/catalog', { method: 'GET' }),
        api('/api/hf/embeddings-catalog', { method: 'GET' }).catch(() => null),
      ]);
      const baseModels = unwrapList(data, ['models', 'catalog', 'items']);
      const embeddingModels = embData
        ? unwrapList(embData, ['models', 'embeddings', 'catalog', 'items'])
        : [];
      state.catalog = mergeCatalogModels(baseModels, embeddingModels);
      ensureEmbeddingsFilterPill();
      renderCatalog(false);
      populateModelDatalist();
    } catch (err) {
      if (grid && !state.catalog.length) {
        grid.innerHTML = `<div class="hf-error-banner">${esc(extractErrorMessage(err))}</div>`;
      }
    }
  }

  function renderBeyondPaperRoleBadge(model) {
    const role =
      model && model.beyond_paper_role != null
        ? String(model.beyond_paper_role).trim()
        : '';
    if (!role) return '';
    return `<span class="pill pill-accent hf-pill-xs hf-beyond-paper-badge" title="${esc(
      tr('บทบาทใน Beyond-Paper Retrieval', 'Beyond-Paper retrieval stage')
    )}: ${esc(role)}">${esc(role)}</span>`;
  }

  function renderCatalog(animate) {
    const grid = document.getElementById('hf-catalog-grid');
    if (!grid) return;

    if (!state.catalog.length) {
      if (isLiveMode()) {
        grid.innerHTML = `<p class="empty-state">${esc(
          tr('ไม่มีรายการโมเดลแนะนำ', 'No curated models available.')
        )}</p>`;
      }
      return;
    }

    const activeCat = state.catalogFilter || 'all';
    const filtered = state.catalog.filter((m) => matchesCatalogCategory(m, activeCat));

    if (!filtered.length) {
      grid.innerHTML = `
        <div class="empty-state">
          <p>${esc(
            tr(
              'ไม่พบโมเดลแนะนำในหมวดหมู่นี้',
              'No curated models match this category filter.'
            )
          )}</p>
          <button type="button" class="btn btn-sm btn-secondary" data-hf-action="reset-catalog-filter">
            ${esc(tr('แสดงโมเดลทั้งหมด', 'Show All Models'))}
          </button>
        </div>
      `;
      return;
    }

    grid.innerHTML = filtered
      .map((m) => {
        const repoId = String(m.id || '');
        const downloaded = Boolean(m.downloaded) || isRepoLocal(repoId);
        const desc = isThai()
          ? m.description_th || m.description_en || ''
          : m.description_en || m.description_th || '';
        const sizePill = m.size_hint ? `<span class="pill pill-hf hf-pill-xs">${esc(m.size_hint)}</span>` : '';
        const pipeline = m.pipeline_tag ? `<span class="pill pill-dim hf-pill-xs">${esc(m.pipeline_tag)}</span>` : '';
        const ragPill = matchesCatalogCategory(m, 'embeddings')
          ? `<span class="pill pill-accent hf-pill-xs">RAG</span>`
          : '';
        const beyondPaperPill = renderBeyondPaperRoleBadge(m);
        const gatedPill = m.gated
          ? `<span class="pill pill-warn hf-pill-xs">🔒 ${esc(tr('Gated (HF Token)', 'Gated'))}</span>`
          : '';
        const dlPill = downloaded
          ? `<span class="pill pill-ok hf-pill-xs">✓ ${esc(tr('ดาวน์โหลดแล้ว', 'Downloaded'))}</span>`
          : '';
        const licenseStr = extractCatalogLicense(m);
        const licensePill = licenseStr
          ? `<span class="pill ${esc(classifyLicenseBadgeClass(licenseStr))} hf-pill-xs" title="${esc(
              tr('ลิขสิทธิ์', 'License')
            )}: ${esc(licenseStr)}">⚖ ${esc(licenseStr)}</span>`
          : '';
        const enginesHtml = renderEnginePills(m.engines || [], false);

        return `
          <article class="model-card">
            <div class="card-head">
              <div class="card-title hf-mono-wrap" style="font-size:15px">${esc(repoId)}</div>
              <div class="hf-pills-row">${dlPill}${gatedPill}</div>
            </div>
            <div class="card-meta hf-pills-row">
              ${ragPill}
              ${beyondPaperPill}
              ${sizePill}
              ${pipeline}
              ${licensePill}
            </div>
            ${desc ? `<p class="hf-desc">${esc(desc)}</p>` : ''}
            ${enginesHtml ? `<div class="hf-pills-row">${enginesHtml}</div>` : ''}
            <div class="hf-actions-row">
              <button type="button" class="btn btn-sm btn-ghost hf-copy-btn"
                data-hf-action="copy-repo"
                data-repo="${esc(repoId)}"
                title="${esc(tr('คัดลอก Repo ID', 'Copy Repo ID'))}"
                aria-label="${esc(tr(`คัดลอก Repo ID ${repoId}`, `Copy Repo ID ${repoId}`))}">
                📋 ${esc(tr('คัดลอก Repo ID', 'Copy Repo ID'))}
              </button>
              <button type="button" class="btn btn-sm btn-secondary"
                data-hf-action="inspect-repo"
                data-repo="${esc(repoId)}">
                ${esc(tr('ดูไฟล์', 'Inspect Files'))}
              </button>
              <button type="button" class="btn btn-sm btn-hf"
                data-hf-action="download-repo"
                data-repo="${esc(repoId)}">
                ⬇ ${esc(
                  downloaded
                    ? tr('ดาวน์โหลดจาก HuggingFace อีกครั้ง', 'Re-download from HF')
                    : tr('ดาวน์โหลดจาก HuggingFace', 'Download from HF')
                )}
              </button>
            </div>
          </article>
        `;
      })
      .join('');

    if (animate) {
      grid.classList.remove('hf-grid-filtering');
      void grid.offsetWidth;
      grid.classList.add('hf-grid-filtering');
      if (grid._filterAnimTimer) clearTimeout(grid._filterAnimTimer);
      grid._filterAnimTimer = setTimeout(() => {
        grid.classList.remove('hf-grid-filtering');
        grid._filterAnimTimer = null;
      }, 240);
    }
  }

  // --- 4. Real-Time Download Progress (SSE + 2s Polling Fallback) ----------

  function ingestTask(task, notifyTransitions) {
    if (!task || !task.id) return false;
    const prev = state.tasks.get(task.id);
    const prevStatus = prev ? String(prev.status || '').toLowerCase() : null;
    const nextStatus = String(task.status || '').toLowerCase();

    state.tasks.set(task.id, task);

    if (notifyTransitions && prevStatus && prevStatus !== nextStatus) {
      if (nextStatus === 'completed') {
        toast(
          tr(`ดาวน์โหลด ${task.repo_id} เสร็จสมบูรณ์!`, `Download completed: ${task.repo_id}`),
          'success'
        );
        loadLocalModels();
        loadCatalog();
        return true;
      }
      if (nextStatus === 'failed') {
        const suffix = task.error ? ` — ${task.error}` : '';
        toast(
          tr(`ดาวน์โหลด ${task.repo_id} ล้มเหลว${suffix}`, `Download failed: ${task.repo_id}${suffix}`),
          'error'
        );
      }
    }
    return false;
  }

  function countActiveTasks() {
    let count = 0;
    for (const task of state.tasks.values()) {
      if (ACTIVE_STATUSES.has(String(task.status || '').toLowerCase())) count += 1;
    }
    return count;
  }

  function hasActiveTasks() {
    return countActiveTasks() > 0;
  }

  function updateActiveDownloadBadge() {
    const badge = document.getElementById('badge-hf-active');
    if (!badge) return;

    const isCompactTabBadge =
      badge.classList.contains('tab-badge') || badge.classList.contains('tab-count');

    if (badge.dataset.hideWhenZero === undefined) {
      badge.dataset.hideWhenZero =
        badge.hidden || badge.classList.contains('hidden') || isCompactTabBadge ? '1' : '0';
    }

    const count = countActiveTasks();
    badge.dataset.count = String(count);
    badge.classList.toggle('is-active', count > 0);
    badge.classList.toggle('badge-hf', count > 0);

    if (isCompactTabBadge) {
      const show = count > 0;
      badge.textContent = show ? String(count) : '';
      badge.hidden = !show;
      badge.classList.toggle('hidden', !show);
      badge.style.display = show ? '' : 'none';
      return;
    }

    badge.textContent =
      count > 0
        ? tr(`กำลังดาวน์โหลด ${count} รายการ`, `${count} active`)
        : tr('0 กำลังทำงาน', '0 active');
    if (badge.dataset.hideWhenZero === '1') {
      const show = count > 0;
      badge.hidden = !show;
      badge.classList.toggle('hidden', !show);
      badge.style.display = show ? '' : 'none';
    }
  }

  function schedulePoll() {
    if (state.pollTimer || !hasActiveTasks() || !isLiveMode()) return;
    state.pollTimer = setTimeout(async () => {
      state.pollTimer = null;
      await loadDownloads(true);
      if (hasActiveTasks()) schedulePoll();
    }, POLL_INTERVAL_MS);
  }

  function stopPoll() {
    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
  }

  function ensurePollingState() {
    if (hasActiveTasks() && isLiveMode()) schedulePoll();
    else stopPoll();
  }

  async function loadDownloads(notifyTransitions) {
    if (!isLiveMode() || state.pollingInFlight) return;
    state.pollingInFlight = true;
    try {
      const data = await api('/api/hf/downloads', { method: 'GET' });
      const tasks = unwrapList(data, ['tasks', 'downloads', 'items']);
      let anyCompleted = false;
      for (const task of tasks) {
        if (ingestTask(task, Boolean(notifyTransitions))) anyCompleted = true;
      }
      renderDownloads();
      ensurePollingState();
      if (anyCompleted) renderSearchResults();
    } catch (_) {
      // Preserve current download queue state on transient poll failure.
    } finally {
      state.pollingInFlight = false;
    }
  }

  function handleSsePayload(rawData) {
    if (!rawData) return;
    let parsed;
    try {
      parsed = JSON.parse(rawData);
    } catch (_) {
      return;
    }

    let updated = false;
    let anyCompleted = false;
    const items = Array.isArray(parsed)
      ? parsed
      : parsed && Array.isArray(parsed.tasks)
        ? parsed.tasks
        : parsed && Array.isArray(parsed.downloads)
          ? parsed.downloads
          : [parsed && parsed.task ? parsed.task : parsed];

    for (const item of items) {
      if (item && item.id) {
        if (ingestTask(item, true)) anyCompleted = true;
        updated = true;
      }
    }

    if (updated) {
      renderDownloads();
      ensurePollingState();
      if (anyCompleted) renderSearchResults();
    }
  }

  function disconnectSse() {
    if (state.sseReconnectTimer) {
      clearTimeout(state.sseReconnectTimer);
      state.sseReconnectTimer = null;
    }
    if (state.eventSource) {
      const es = state.eventSource;
      state.eventSource = null;
      try {
        es.onmessage = null;
        es.onerror = null;
        es.close();
      } catch (_) {}
    }
  }

  function syncSseConnection() {
    const ES = window.EventSource;
    if (!isLiveMode() || typeof ES !== 'function') {
      disconnectSse();
      return;
    }
    const ES_CLOSED = typeof ES.CLOSED === 'number' ? ES.CLOSED : 2;
    if (state.eventSource && state.eventSource.readyState !== ES_CLOSED) {
      if (state.sseReconnectTimer) {
        clearTimeout(state.sseReconnectTimer);
        state.sseReconnectTimer = null;
      }
      return;
    }
    disconnectSse();

    try {
      const es = new ES('/api/hf/downloads/stream');
      state.eventSource = es;

      const onSseEvent = (evt) => {
        if (state.eventSource !== es) return;
        handleSsePayload(evt && evt.data);
      };

      es.onmessage = onSseEvent;
      if (typeof es.addEventListener === 'function') {
        es.addEventListener('download', onSseEvent);
        es.addEventListener('progress', onSseEvent);
        es.addEventListener('task', onSseEvent);
      }

      es.onerror = () => {
        if (state.eventSource !== es) return;
        ensurePollingState();
        if (!isLiveMode()) {
          disconnectSse();
          return;
        }
        if (es.readyState === ES_CLOSED) {
          disconnectSse();
          state.sseReconnectTimer = setTimeout(() => {
            state.sseReconnectTimer = null;
            syncSseConnection();
          }, SSE_RECONNECT_MS);
        }
      };
    } catch (_) {
      // Polling fallback continues automatically.
    }
  }

  async function cancelDownload(taskId, btnEl) {
    if (!taskId) return;
    if (!isLiveMode()) {
      showOfflineDownloadToast();
      return;
    }
    if (btnEl) btnEl.disabled = true;
    try {
      const resp = await api(`/api/hf/downloads/${encodeURIComponent(taskId)}/cancel`, {
        method: 'POST',
      });
      const task = resp && resp.task ? resp.task : null;
      if (task && task.id) {
        ingestTask(task, false);
      } else {
        const existing = state.tasks.get(taskId);
        if (existing) {
          state.tasks.set(
            taskId,
            Object.assign({}, existing, { status: 'cancelled', speed_bps: 0, eta_secs: null })
          );
        }
      }
      renderDownloads();
      ensurePollingState();
      toast(tr('ยกเลิกการดาวน์โหลดแล้ว', 'Download cancelled'), 'info');
    } catch (err) {
      if (btnEl) btnEl.disabled = false;
      const msg = extractErrorMessage(err);
      toast(tr(`ยกเลิกไม่สำเร็จ: ${msg}`, `Failed to cancel: ${msg}`), 'error');
    }
  }

  function renderDownloads() {
    updateActiveDownloadBadge();

    const listEl = document.getElementById('hf-downloads-list');
    if (!listEl) return;

    const tasks = Array.from(state.tasks.values()).sort((a, b) => {
      const sa = String(a.started_at || '');
      const sb = String(b.started_at || '');
      if (sb !== sa) return sb.localeCompare(sa);
      return String(b.id || '').localeCompare(String(a.id || ''));
    });

    if (!tasks.length) {
      listEl.innerHTML = `<p class="empty-state">${esc(
        tr(
          'ยังไม่มีคิวดาวน์โหลด — เลือกโมเดลด้านล่างหรือใส่ Repo ID แล้วกดดาวน์โหลดได้เลย',
          'No active downloads yet — pick a curated model below or enter any HuggingFace Repo ID.'
        )
      )}</p>`;
      return;
    }

    listEl.innerHTML = tasks
      .map((t) => {
        const status = String(t.status || 'queued').toLowerCase();
        const meta = formatStatusMeta(status);
        const totalBytes = Number(t.total_bytes) || 0;
        const doneBytes = Number(t.bytes_downloaded) || 0;
        const totalFiles = Number(t.total_files) || 0;
        const doneFiles = Number(t.completed_files) || 0;
        const isActive = ACTIVE_STATUSES.has(status);

        let pct = 0;
        let indeterminate = false;
        if (status === 'completed') pct = 100;
        else if (totalBytes > 0) pct = Math.min(100, Math.max(0, (doneBytes / totalBytes) * 100));
        else if (totalFiles > 0) pct = Math.min(100, Math.max(0, (doneFiles / totalFiles) * 100));
        else if (isActive) indeterminate = true;

        const fillClasses = ['progress-fill'];
        if (status === 'completed') fillClasses.push('done');
        else if (status === 'failed') fillClasses.push('error');
        else if (isActive) {
          fillClasses.push('is-active');
          fillClasses.push(indeterminate ? 'indeterminate' : 'hf');
        }

        const isAuthErr = t.error && /401|403|gated|token|auth/i.test(String(t.error));
        const errorHtml = t.error
          ? `<div class="hf-error-banner">
               <div>${esc(t.error)}</div>
               ${
                 isAuthErr
                   ? `<div class="hf-error-hint">${esc(
                       tr(
                         'คำแนะนำ: โมเดลแบบ Gated ต้องกดยอมรับ License บน HuggingFace และกรอก HF Token ในช่องด้านบนแล้วลองใหม่',
                         'Tip: Gated models require accepting the license on HuggingFace and providing an HF Token above.'
                       )
                     )}</div>`
                   : ''
               }
             </div>`
          : '';

        const actionBtns = isActive
          ? `<button type="button" class="btn btn-sm btn-danger"
               data-hf-action="cancel-download"
               data-task-id="${esc(t.id)}">
               ${esc(tr('ยกเลิก', 'Cancel'))}
             </button>`
          : status === 'completed' && t.dest_dir
            ? `<button type="button" class="btn btn-sm btn-secondary"
                 data-hf-action="use-finetune"
                 data-path="${esc(t.dest_dir)}">
                 ${esc(tr('Fine-Tune', 'Fine-Tune'))}
               </button>
               <button type="button" class="btn btn-sm btn-secondary"
                 data-hf-action="use-deploy"
                 data-path="${esc(t.dest_dir)}">
                 ${esc(tr('Deploy / Serve', 'Deploy / Serve'))}
               </button>`
            : '';

        const fillStyle =
          status === 'cancelled'
            ? `width:${pct.toFixed(1)}%;background-color:var(--dim);background-image:none;animation:none`
            : indeterminate
              ? ''
              : `width:${pct.toFixed(1)}%`;

        return `
          <div class="hf-dl-item" data-task-id="${esc(t.id)}">
            <div class="card-head">
              <div>
                <strong class="hf-mono-wrap">${esc(t.repo_id)}</strong>
                <span class="card-meta" style="display:inline;margin-left:6px">@ ${esc(t.revision || 'main')}</span>
              </div>
              <div class="hf-pills-row">
                <span class="pill ${esc(meta.cls)}">${esc(meta.label)}</span>
                ${actionBtns}
              </div>
            </div>
            <div class="progress-wrap">
              <div class="progress-head">
                <span>
                  <strong>${esc(indeterminate ? '...' : `${pct.toFixed(1)}%`)}</strong>
                  · ${esc(fmtBytes(doneBytes))} / ${esc(totalBytes > 0 ? fmtBytes(totalBytes) : '—')}
                  · ${esc(tr('ไฟล์', 'Files'))} ${esc(String(doneFiles))}/${esc(String(totalFiles))}
                </span>
                <span>
                  ${isActive ? `${esc(fmtSpeed(t.speed_bps))} · ETA ${esc(t.eta_secs != null ? fmtDuration(t.eta_secs) : '—')}` : ''}
                </span>
              </div>
              <div class="progress-track">
                <div class="${fillClasses.join(' ')}" style="${fillStyle}"></div>
              </div>
            </div>
            ${
              t.current_file
                ? `<div class="card-meta hf-mono-wrap">${esc(tr('กำลังโหลด: ', 'Current file: '))}${esc(t.current_file)}</div>`
                : ''
            }
            ${errorHtml}
          </div>
        `;
      })
      .join('');
  }

  // --- 5. Local Models Inventory -------------------------------------------

  async function loadLocalModels() {
    if (!isLiveMode()) return;
    const tbody = document.getElementById('hf-local-tbody');
    try {
      const data = await api('/api/hf/local', { method: 'GET' });
      const models = unwrapList(data, ['models', 'local', 'items']);
      state.localModels = models;
      state.localRepoSet = new Set(
        models.flatMap((m) => [normalizeRepoKey(m.repo_id), normalizeRepoKey(m.name)]).filter(Boolean)
      );
      renderLocalModels();
      renderCatalog();
      if (state.hasSearched) renderSearchResults();
      populateModelDatalist();
    } catch (err) {
      if (tbody) {
        tbody.innerHTML = `<tr><td colspan="5"><div class="hf-error-banner">${esc(extractErrorMessage(err))}</div></td></tr>`;
      }
    }
  }

  function updateLocalSummary() {
    const summaryEl = document.getElementById('hf-local-summary');
    if (!summaryEl) return;
    const count = state.localModels.length;
    const totalBytes = state.localModels.reduce((sum, m) => {
      const n = Number(m && m.size_bytes);
      return sum + (Number.isFinite(n) && n > 0 ? n : 0);
    }, 0);
    const sizeText = typeof PF.fmtBytes === 'function' ? PF.fmtBytes(totalBytes) : fmtBytes(totalBytes);
    summaryEl.textContent = tr(
      `${count} โมเดลในเครื่อง · พื้นที่ใช้รวม ${sizeText}`,
      `${count} local ${count === 1 ? 'model' : 'models'} · ${sizeText} total`
    );
  }

  function renderLocalModels() {
    updateLocalSummary();

    const tbody = document.getElementById('hf-local-tbody');
    if (!tbody) return;

    if (!state.localModels.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="empty-state">${esc(
        tr(
          'ยังไม่พบโมเดลในเครื่อง — ดาวน์โหลดจาก HuggingFace ด้านบนได้เลย',
          'No local models found yet — download one from HuggingFace above.'
        )
      )}</td></tr>`;
      return;
    }

    tbody.innerHTML = state.localModels
      .map((m) => {
        const displayName = m.repo_id || m.name || '';
        const srcMeta = SOURCE_META[String(m.source || '').toLowerCase()] || {
          label: String(m.source || 'Local'),
          cls: 'pill-dim',
        };
        const fmt = m.format || 'Unknown';
        const filesCount = m.file_count != null ? Number(m.file_count) : 0;
        const deleteBtn =
          m.deletable === true
            ? `<button type="button" class="btn btn-sm btn-danger"
                 data-hf-action="delete-local"
                 data-name="${esc(m.name)}"
                 data-label="${esc(displayName)}"
                 data-size="${esc(fmtBytes(m.size_bytes))}">
                 ${esc(tr('ลบ', 'Delete'))}
               </button>`
            : '';

        return `
          <tr>
            <td>
              <div class="hf-mono-wrap" style="font-weight:700">${esc(displayName)}</div>
              <div class="hf-pills-row" style="margin-top:4px">
                <span class="pill ${esc(srcMeta.cls)} hf-pill-xs">${esc(srcMeta.label)}</span>
              </div>
            </td>
            <td><span class="pill ${esc(formatPillClass(fmt))} hf-pill-xs">${esc(fmt)}</span></td>
            <td class="n" style="white-space:nowrap">
              <div>${esc(fmtBytes(m.size_bytes))}</div>
              <div class="card-meta" style="justify-content:flex-end">${esc(String(filesCount))} ${esc(tr('ไฟล์', 'files'))}</div>
            </td>
            <td class="hf-mono-wrap" style="font-size:12px;color:var(--dim)">${esc(m.path || '')}</td>
            <td>
              <div class="hf-pills-row">
                <button type="button" class="btn btn-sm btn-secondary"
                  data-hf-action="use-finetune"
                  data-path="${esc(m.path || '')}">
                  ${esc(tr('Fine-Tune', 'Fine-Tune'))}
                </button>
                <button type="button" class="btn btn-sm btn-secondary"
                  data-hf-action="use-deploy"
                  data-path="${esc(m.path || '')}">
                  ${esc(tr('Deploy / Serve', 'Deploy / Serve'))}
                </button>
                ${deleteBtn}
              </div>
            </td>
          </tr>
        `;
      })
      .join('');
  }

  async function deleteLocalModel(name, label, sizeText, btnEl) {
    if (!name) return;
    if (!isLiveMode()) {
      showOfflineDownloadToast();
      return;
    }
    const confirmed = window.confirm(
      tr(
        `ต้องการลบโมเดล "${label}" (${sizeText}) ออกจากเครื่องใช่หรือไม่? การกระทำนี้ไม่สามารถย้อนกลับได้`,
        `Delete local model "${label}" (${sizeText})? This cannot be undone.`
      )
    );
    if (!confirmed) return;

    if (btnEl) btnEl.disabled = true;
    try {
      await api(`/api/hf/local/${encodeURIComponent(name)}`, { method: 'DELETE' });
      toast(tr(`ลบโมเดล ${label} เรียบร้อยแล้ว`, `Deleted model ${label}`), 'success');
      await loadLocalModels();
    } catch (err) {
      if (btnEl) btnEl.disabled = false;
      const msg = extractErrorMessage(err);
      toast(tr(`ลบโมเดลไม่สำเร็จ: ${msg}`, `Delete failed: ${msg}`), 'error');
    }
  }

  function selectModelForFinetune(modelPath) {
    if (!modelPath) return;
    if (typeof PF.selectModelForFinetune === 'function') {
      PF.selectModelForFinetune(modelPath);
      return;
    }
    if (typeof PF.switchTab === 'function') PF.switchTab('tab-finetune');
    const input = document.getElementById('ft-base-model') || document.getElementById('ft-model-input');
    if (input) {
      input.value = modelPath;
      input.dispatchEvent(new Event('input', { bubbles: true }));
    }
    toast(tr('เลือกโมเดลสำหรับ Fine-Tune แล้ว', 'Selected model for Fine-Tuning'), 'info');
  }

  function selectModelForDeploy(modelPath) {
    if (!modelPath) return;
    if (typeof PF.selectModelForDeploy === 'function') {
      PF.selectModelForDeploy(modelPath);
      return;
    }
    if (typeof PF.switchTab === 'function') PF.switchTab('tab-deploy');
    const input = document.getElementById('deploy-model-path') || document.getElementById('deploy-model-input');
    if (input) {
      input.value = modelPath;
      input.dispatchEvent(new Event('input', { bubbles: true }));
    }
    toast(tr('เลือกโมเดลสำหรับ Deploy / Serve แล้ว', 'Selected model for Deploy / Serve'), 'info');
  }

  function populateModelDatalist() {
    const dl = document.getElementById('ft-model-options');
    if (!dl) return;

    const seen = new Set();
    const frag = document.createDocumentFragment();
    const addOption = (value, label) => {
      const v = String(value || '').trim();
      if (!v || seen.has(v)) return;
      seen.add(v);
      const opt = document.createElement('option');
      opt.value = v;
      if (label) opt.textContent = label;
      frag.appendChild(opt);
    };

    for (const m of state.localModels) {
      if (m.path) addOption(m.path, `${m.repo_id || m.name} [${m.format || 'Local'}]`);
    }
    for (const c of state.catalog) {
      if (c.id) addOption(c.id, `${c.id}${c.size_hint ? ` (${c.size_hint})` : ''}`);
    }

    dl.innerHTML = '';
    dl.appendChild(frag);
  }

  // --- Event Wiring & Delegation -------------------------------------------

  function handleDelegatedClick(evt) {
    const btn = evt.target && evt.target.closest ? evt.target.closest('[data-hf-action]') : null;
    if (!btn) return;
    const action = btn.getAttribute('data-hf-action');
    if (!action) return;

    evt.preventDefault();

    switch (action) {
      case 'download-repo':
        startDownload({
          repo_id: btn.getAttribute('data-repo') || '',
          revision: btn.getAttribute('data-rev') || 'main',
          include_patterns: [],
          triggerEl: btn,
        });
        break;
      case 'inspect-repo':
        inspectFiles(btn.getAttribute('data-repo') || '', btn.getAttribute('data-rev') || 'main');
        break;
      case 'copy-repo':
        copyRepoId(btn.getAttribute('data-repo') || '', btn);
        break;
      case 'reset-catalog-filter':
        setCatalogFilter('all');
        break;
      case 'download-single-file': {
        const filePath = btn.getAttribute('data-file') || '';
        if (filePath) {
          startDownload({
            repo_id: btn.getAttribute('data-repo') || '',
            revision: btn.getAttribute('data-rev') || 'main',
            include_patterns: [filePath],
            triggerEl: btn,
          });
        }
        break;
      }
      case 'close-files': {
        const panel = document.getElementById('hf-files-panel');
        if (panel) panel.hidden = true;
        break;
      }
      case 'cancel-download':
        cancelDownload(btn.getAttribute('data-task-id') || '', btn);
        break;
      case 'use-finetune':
        selectModelForFinetune(btn.getAttribute('data-path') || '');
        break;
      case 'use-deploy':
        selectModelForDeploy(btn.getAttribute('data-path') || '');
        break;
      case 'delete-local':
        deleteLocalModel(
          btn.getAttribute('data-name') || '',
          btn.getAttribute('data-label') || '',
          btn.getAttribute('data-size') || '',
          btn
        );
        break;
      default:
        break;
    }
  }

  function wireDomEvents() {
    const directBtn = document.getElementById('btn-hf-direct-download');
    if (directBtn) {
      directBtn.addEventListener('click', () => {
        const repoInput = document.getElementById('hf-repo-input');
        startDownload({
          repo_id: repoInput ? repoInput.value : '',
          revision: getRevisionInput(),
          include_patterns: parseIncludePatterns(),
          triggerEl: directBtn,
        });
      });
    }

    const repoInput = document.getElementById('hf-repo-input');
    if (repoInput) {
      repoInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          startDownload({
            repo_id: repoInput.value,
            revision: getRevisionInput(),
            include_patterns: parseIncludePatterns(),
            triggerEl: directBtn || null,
          });
        }
      });
    }

    const patternSelect = document.getElementById('hf-pattern-select');
    const patternCustom = document.getElementById('hf-pattern-custom');
    if (patternSelect && patternCustom) {
      patternSelect.addEventListener('change', () => {
        if (patternSelect.value === 'custom') {
          patternCustom.hidden = false;
          patternCustom.style.display = '';
          patternCustom.focus();
        }
      });
    }

    const inspectBtn = document.getElementById('btn-hf-inspect-files');
    if (inspectBtn) inspectBtn.addEventListener('click', () => inspectFiles());

    const licenseCheckBtn = document.getElementById('btn-hf-license-check');
    if (licenseCheckBtn) {
      licenseCheckBtn.addEventListener('click', () => checkLicense(null, licenseCheckBtn));
    }

    const searchBtn = document.getElementById('btn-hf-search');
    if (searchBtn) searchBtn.addEventListener('click', runSearch);

    const searchInput = document.getElementById('hf-search-input');
    if (searchInput) {
      searchInput.addEventListener('input', () => {
        if (searchInput.dataset && searchInput.dataset.hfPresetManaged) {
          delete searchInput.dataset.hfPresetManaged;
        }
      });
      searchInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          runSearch();
        }
      });
    }

    const filterSelect = document.getElementById('hf-filter-select');
    if (filterSelect) {
      filterSelect.addEventListener('change', () => {
        if (
          state.hasSearched ||
          (searchInput && searchInput.value.trim()) ||
          (filterSelect.value && filterSelect.value !== 'all')
        ) {
          runSearch();
        }
      });
    }

    const refreshLocalBtn = document.getElementById('btn-hf-refresh-local');
    if (refreshLocalBtn) {
      refreshLocalBtn.addEventListener('click', async () => {
        if (!isLiveMode()) {
          showOfflineDownloadToast();
          return;
        }
        refreshLocalBtn.disabled = true;
        try {
          await loadLocalModels();
          toast(tr('รีเฟรชรายการโมเดลในเครื่องแล้ว', 'Local models refreshed'), 'info');
        } finally {
          const liveOnly =
            typeof refreshLocalBtn.hasAttribute === 'function' &&
            refreshLocalBtn.hasAttribute('data-live-only');
          refreshLocalBtn.disabled = liveOnly ? !isLiveMode() : false;
        }
      });
    }

    const quickPresets = document.getElementById('hf-quick-presets');
    if (quickPresets) {
      quickPresets.addEventListener('click', (evt) => {
        const chip =
          evt.target && evt.target.closest
            ? evt.target.closest('button[data-hf-preset]')
            : null;
        if (!chip || !quickPresets.contains(chip)) return;
        evt.preventDefault();
        applyHfQuickPreset(chip.getAttribute('data-hf-preset') || '', chip);
      });
    }

    const catalogFilters = document.getElementById('hf-catalog-filters');
    if (catalogFilters) {
      const initialActive = catalogFilters.querySelector(
        '[data-hf-cat].is-active, [data-hf-cat].active, [data-hf-cat][aria-pressed="true"]'
      );
      if (initialActive) {
        state.catalogFilter =
          String(initialActive.getAttribute('data-hf-cat') || 'all').trim().toLowerCase() || 'all';
      }
      syncCatalogFilterPills();
      catalogFilters.addEventListener('click', (evt) => {
        const pill = evt.target && evt.target.closest ? evt.target.closest('[data-hf-cat]') : null;
        if (!pill || !catalogFilters.contains(pill)) return;
        evt.preventDefault();
        setCatalogFilter(pill.getAttribute('data-hf-cat') || 'all');
      });
    }

    const delegatedIds = [
      'hf-search-results',
      'hf-catalog-grid',
      'hf-files-list',
      'hf-downloads-list',
      'hf-local-tbody',
    ];
    for (const id of delegatedIds) {
      const el = document.getElementById(id);
      if (el) el.addEventListener('click', handleDelegatedClick);
    }

    let lastLangEvt = null;
    const handleLangChange = (evt) => {
      if (evt && evt === lastLangEvt) return;
      lastLangEvt = evt;
      loadCatalog();
      renderSearchResults();
      renderDownloads();
      renderLocalModels();
      renderInspectedFiles();
      renderLicenseBadge();
      updateActiveDownloadBadge();
      updateLocalSummary();
    };
    window.addEventListener('pf:langchange', handleLangChange);
    document.addEventListener('pf:langchange', handleLangChange);

    let lastLiveEvt = null;
    const handleLiveChange = (evt) => {
      if (evt && evt === lastLiveEvt) return;
      lastLiveEvt = evt;
      syncSseConnection();
      if (isLiveMode()) {
        loadLocalModels();
        loadCatalog();
        loadDownloads(false);
      } else {
        stopPoll();
      }
    };
    window.addEventListener('pf:livemode', handleLiveChange);
    document.addEventListener('pf:livemode', handleLiveChange);
    window.addEventListener('pf:livechange', handleLiveChange);
    document.addEventListener('pf:livechange', handleLiveChange);

    window.addEventListener('beforeunload', () => {
      disconnectSse();
      stopPoll();
    });
  }

  function init() {
    if (state.initialized) return;
    state.initialized = true;

    injectScopedStyles();
    wireDomEvents();
    updateActiveDownloadBadge();
    updateLocalSummary();

    if (isLiveMode()) {
      loadLocalModels();
      loadCatalog();
      loadDownloads(false);
      syncSseConnection();
    }
  }

  PF.openDownload = openDownload;
  PF.startHfDownload = startDownload;
  PF.inspectHfFiles = inspectFiles;
  PF.checkHfLicense = checkLicense;
  PF.refreshHfLocal = loadLocalModels;
  PF.refreshHfCatalog = loadCatalog;
  PF.refreshHfDownloads = () => loadDownloads(false);
  PF.syncHfStream = syncSseConnection;
  PF.setHfCatalogFilter = setCatalogFilter;

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
