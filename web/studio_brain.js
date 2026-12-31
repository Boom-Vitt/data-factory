/* PanyaForge Studio — Second Brain, Hybrid RAG, Interactive Knowledge Graph (GraphRAG), Bridge & 12-Client MCP Connect Wizard */
(function (global) {
  'use strict';

  const PF = (global.PF = global.PF || {});

  // --- Constants & Color Palettes -------------------------------------------

  const COMMUNITY_PALETTE = [
    '#38bdf8', // sky
    '#a78bfa', // violet
    '#34d399', // emerald
    '#fbbf24', // amber
    '#fb7185', // rose
    '#2dd4bf', // teal
    '#f97316', // orange
    '#60a5fa', // blue
    '#e879f9', // fuchsia
    '#a3e635', // lime
    '#f472b6', // pink
    '#22d3ee', // cyan
  ];

  const ENTITY_TYPE_COLORS = {
    concept: '#38bdf8',
    project: '#a78bfa',
    file: '#60a5fa',
    symbol: '#2dd4bf',
    tool: '#34d399',
    model: '#f59e0b',
    person: '#fb7185',
    decision: '#e879f9',
    bug: '#ef4444',
    tag: '#a3e635',
    organization: '#f97316',
    url: '#22d3ee',
  };

  const GRAPH_MODES = new Set(['graph_local', 'graph_global', 'graph_hybrid']);

  const ALL_BRIDGE_FORMATS = [
    'rag_sft',
    'graph_sft',
    'embedding_triplets',
    'rag_dpo',
    'memory_sft',
  ];

  const MEMORY_KINDS = [
    'semantic',
    'episodic',
    'procedural',
    'decision',
    'preference',
    'project_fact',
    'bug_fix',
    'bookmark',
  ];

  const READINESS_PILL_LABELS = {
    rag_sft: { en: 'RAG SFT', th: 'RAG SFT' },
    graph_sft: { en: 'Graph SFT', th: 'กราฟ SFT' },
    embedding_triplets: { en: 'Embeddings', th: 'เวกเตอร์' },
    memory_sft: { en: 'Memory SFT', th: 'ความจำ SFT' },
    mcp_hub: { en: 'MCP Hub', th: 'ศูนย์ MCP' },
  };

  const MCP_FALLBACK_NOTES = {
    claude_desktop: {
      en: 'Merge into claude_desktop_config.json under mcpServers, then quit and reopen Claude Desktop.',
      th: 'รวมลงใน claude_desktop_config.json ภายใต้ mcpServers แล้วปิดและเปิด Claude Desktop ใหม่',
    },
    claude_code: {
      en: 'Run the CLI command or merge into ~/.claude.json. Use HTTP transport while `panyaforge serve` is running.',
      th: 'รันคำสั่ง CLI หรือรวมลงใน ~/.claude.json ใช้โหมด HTTP ขณะที่ `panyaforge serve` ทำงานอยู่',
    },
    codex: {
      en: 'Append to ~/.codex/config.toml, then start a new Codex session.',
      th: 'เพิ่มต่อท้ายไฟล์ ~/.codex/config.toml แล้วเริ่มเซสชัน Codex ใหม่',
    },
    cursor: {
      en: 'Merge into ~/.cursor/mcp.json (global) or .cursor/mcp.json (workspace), then reload MCP servers.',
      th: 'รวมลงใน ~/.cursor/mcp.json (ทั้งเครื่อง) หรือ .cursor/mcp.json (เฉพาะโปรเจกต์) แล้วรีโหลด MCP',
    },
    windsurf: {
      en: 'Merge into ~/.codeium/windsurf/mcp_config.json, then click Refresh in Cascade MCP settings.',
      th: 'รวมลงใน ~/.codeium/windsurf/mcp_config.json แล้วกด Refresh ในการตั้งค่า MCP ของ Cascade',
    },
    antigravity: {
      en: 'Merge into ~/.gemini/antigravity/mcp_config.json for stdio or Streamable HTTP access.',
      th: 'รวมลงใน ~/.gemini/antigravity/mcp_config.json เพื่อเชื่อมต่อแบบ stdio หรือ Streamable HTTP',
    },
    cline: {
      en: 'Open Cline -> MCP Servers -> Configure MCP Servers and merge panyaforge under mcpServers.',
      th: 'เปิด Cline -> MCP Servers -> Configure MCP Servers แล้วรวม panyaforge ภายใต้ mcpServers',
    },
    roo_code: {
      en: 'Open Roo Code -> MCP Servers -> Edit Global MCP to merge panyaforge into mcp_settings.json.',
      th: 'เปิด Roo Code -> MCP Servers -> Edit Global MCP แล้วรวม panyaforge ลงใน mcp_settings.json',
    },
    zed: {
      en: 'Merge context_servers.panyaforge into ~/.config/zed/settings.json, then enable it in Zed Agent Panel.',
      th: 'รวม context_servers.panyaforge ลงใน ~/.config/zed/settings.json แล้วเปิดใน Agent Panel ของ Zed',
    },
    vscode: {
      en: 'Save to .vscode/mcp.json in your workspace (or user mcp.json) and start panyaforge in Agent mode.',
      th: 'บันทึกที่ .vscode/mcp.json ในโปรเจกต์ (หรือ user mcp.json) แล้วเริ่ม panyaforge ในโหมด Agent',
    },
    vscode_copilot: {
      en: 'Save to .vscode/mcp.json in your workspace (or user mcp.json) and start panyaforge in Copilot Agent mode.',
      th: 'บันทึกที่ .vscode/mcp.json ในโปรเจกต์ (หรือ user mcp.json) แล้วเริ่ม panyaforge ในโหมด Copilot Agent',
    },
    gemini_cli: {
      en: 'Merge into ~/.gemini/settings.json under mcpServers, then restart Gemini CLI.',
      th: 'รวมลงใน ~/.gemini/settings.json ภายใต้ mcpServers แล้วเปิด Gemini CLI ใหม่',
    },
    opencode: {
      en: 'Merge mcp.panyaforge into opencode.json or ~/.config/opencode/opencode.json, then restart OpenCode.',
      th: 'รวม mcp.panyaforge ลงใน opencode.json หรือ ~/.config/opencode/opencode.json แล้วเปิด OpenCode ใหม่',
    },
  };

  // --- Module State ---------------------------------------------------------

  const state = {
    initialized: false,
    loadedOnce: false,
    inFlight: new Set(),
    overview: null,
    readiness: null,
    ingestReport: null,
    // Knowledge Graph state
    graph: {
      nodes: [],
      nodeMap: new Map(),
      edges: [],
      adjacency: new Map(),
      communities: [],
      health: null,
      totalEntities: 0,
      totalEdges: 0,
      totalCommunities: 0,
      truncated: false,
      builtAt: '',
      loading: false,
      rafId: 0,
      snapshotSeq: 0,
      snapshotAbort: null,
      // Interaction & camera
      zoom: 1,
      panX: 0,
      panY: 0,
      width: 640,
      height: 440,
      dpr: 1,
      hoveredId: null,
      selectedId: null,
      activeCommunityId: null,
      searchTerm: '',
      searchResults: [],
      searchTimer: null,
      searchSeq: 0,
      searchAbort: null,
      // Path finder highlight
      pathResult: null,
      pathNodeIds: new Set(),
      pathEdgeKeys: new Set(),
      pathOrder: new Map(),
      pathSeq: 0,
      pathAbort: null,
      // Drag tracking
      dragging: false,
      dragMoved: false,
      dragStartX: 0,
      dragStartY: 0,
      dragPanStartX: 0,
      dragPanStartY: 0,
      lastPointerX: 0,
      lastPointerY: 0,
    },
    // Hybrid RAG / GraphRAG state
    ragResponse: null,
    ragIsGraph: false,
    ragQuerySeq: 0,
    ragQueryAbort: null,
    lastPackedContext: '',
    ragSuggestions: [],
    ragSuggestTimer: null,
    ragSuggestSeq: 0,
    ragSuggestAbort: null,
    // Memory Vault & Timeline state
    memories: [],
    memoryRecallMode: false,
    memoryNamespaces: [],
    memoryConflicts: null,
    editingMemoryId: null,
    quoteVerification: Object.create(null),
    memorySeq: 0,
    memoryAbort: null,
    timeline: [],
    timelineSeq: 0,
    // Bridge state
    bridgeExports: null,
    bridgeEvalReport: null,
    bridgeCompareReport: null,
    // MCP Connect Wizard state
    mcpPayload: null,
    mcpClients: [],
    mcpTransportPref: Object.create(null),
    // v0.3 Evolving Skills & Video-to-Skill state
    skills: [],
    skillNodes: [],
    skillDrafts: [],
    connectedLocalAi: null,
    paxaDefaults: null,
    tier1Tools: null,
    skillKeyframes: Object.create(null),
    // Beyond Paper optional module refresh debounce timer
    beyondPaperRefreshTimer: null,
  };

  // --- Shared Helpers -------------------------------------------------------

  function escapeHtml(val) {
    if (typeof PF.esc === 'function') return PF.esc(val == null ? '' : String(val));
    return String(val == null ? '' : val)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function esc(val) {
    return escapeHtml(val);
  }

  function ownGet(obj, key) {
    if (!obj || typeof obj !== 'object') return undefined;
    return Object.prototype.hasOwnProperty.call(obj, key) ? obj[key] : undefined;
  }

  function errMsg(err) {
    if (!err) return 'Unknown error';
    if (typeof err === 'string') return err;
    if (err.message !== undefined && err.message !== null) return String(err.message);
    return String(err);
  }

  function isAbortError(err) {
    if (!err) return false;
    if (err.name === 'AbortError') return true;
    if (err.cause && err.cause.name === 'AbortError') return true;
    return false;
  }

  function makeAbortController() {
    return typeof AbortController === 'function' ? new AbortController() : null;
  }

  function abortQuietly(ctrl) {
    if (ctrl && typeof ctrl.abort === 'function') {
      try {
        ctrl.abort();
      } catch (_e) {
        // Ignore already-aborted controller errors.
      }
    }
  }

  function isThai() {
    if (typeof PF.getLang === 'function') return String(PF.getLang()).toLowerCase().startsWith('th');
    if (typeof PF.lang === 'string') return PF.lang.toLowerCase().startsWith('th');
    return String((document.documentElement && document.documentElement.lang) || '')
      .toLowerCase()
      .startsWith('th');
  }

  function tr(en, th, key) {
    if (key && typeof PF.t === 'function') {
      const translated = PF.t(key);
      if (translated && translated !== key) return translated;
    }
    return isThai() ? th : en;
  }

  function fmtInt(n) {
    const num = Number(n);
    if (!Number.isFinite(num)) return '0';
    if (typeof PF.fmtInt === 'function') return PF.fmtInt(num);
    return Math.round(num).toLocaleString();
  }

  function fmtFloat(n, digits) {
    const num = Number(n);
    if (!Number.isFinite(num)) return '—';
    return num.toFixed(digits == null ? 3 : digits);
  }

  function fmtPct(n) {
    const num = Number(n);
    if (!Number.isFinite(num)) return '—';
    return (num * 100).toFixed(1) + '%';
  }

  function fmtDate(iso) {
    if (!iso) return '—';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    try {
      return d.toLocaleString(isThai() ? 'th-TH' : 'en-US', {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      });
    } catch (_e) {
      return String(iso).slice(0, 19).replace('T', ' ');
    }
  }

  function toast(msg, kind) {
    if (typeof PF.toast === 'function') {
      PF.toast(msg, kind || 'info');
    }
  }

  function isLiveMode() {
    if (typeof PF.liveMode === 'boolean') return PF.liveMode;
    if (typeof global.__PF_LIVE_MODE__ === 'boolean') return global.__PF_LIVE_MODE__;
    return false;
  }

  function guardLiveMode() {
    if (!isLiveMode()) {
      toast(
        tr(
          'Second Brain live actions require `panyaforge serve`. Currently in static preview mode.',
          'การทำงานแบบเรียลไทม์ของ Second Brain ต้องรัน `panyaforge serve` ขณะนี้อยู่ในโหมดพรีวิวคงที่'
        ),
        'warn'
      );
      return false;
    }
    return true;
  }

  function byId() {
    for (let i = 0; i < arguments.length; i += 1) {
      const el = document.getElementById(arguments[i]);
      if (el) return el;
    }
    return null;
  }

  function setBusy(btn, busy, label) {
    if (!btn) return;
    if (busy) {
      btn.disabled = true;
      btn.setAttribute('aria-busy', 'true');
      if (label) {
        if (btn.dataset.pfOrigText === undefined) btn.dataset.pfOrigText = btn.textContent;
        btn.textContent = label;
      }
    } else {
      btn.disabled = !isLiveMode() && btn.hasAttribute('data-live-only');
      btn.removeAttribute('aria-busy');
      if (btn.dataset.pfOrigText !== undefined) {
        btn.textContent = btn.dataset.pfOrigText;
        delete btn.dataset.pfOrigText;
      }
    }
  }

  async function withBusyLock(lockKey, btn, label, work, peerBtns) {
    const targets = [];
    const pushUnique = (el) => {
      if (el && targets.indexOf(el) === -1) targets.push(el);
    };
    pushUnique(btn);
    if (Array.isArray(peerBtns)) peerBtns.forEach(pushUnique);

    if (
      state.inFlight.has(lockKey) ||
      targets.some((el) => el.getAttribute('aria-busy') === 'true')
    ) {
      return null;
    }

    state.inFlight.add(lockKey);
    setBusy(btn, true, label);
    for (let i = 0; i < targets.length; i += 1) {
      if (targets[i] !== btn) setBusy(targets[i], true);
    }
    try {
      return await work();
    } finally {
      state.inFlight.delete(lockKey);
      for (let i = 0; i < targets.length; i += 1) {
        setBusy(targets[i], false);
      }
    }
  }

  async function apiJson(url, opts) {
    if (typeof PF.apiJson === 'function') return PF.apiJson(url, opts);
    if (typeof PF.api === 'function') return PF.api(url, opts);
    const init = Object.assign({}, opts || {});
    const headers = Object.assign({ Accept: 'application/json' }, init.headers || {});
    if (
      init.body != null &&
      typeof init.body === 'object' &&
      (typeof FormData === 'undefined' || !(init.body instanceof FormData))
    ) {
      headers['Content-Type'] = 'application/json';
      init.body = JSON.stringify(init.body);
    }
    init.headers = headers;
    let res;
    try {
      res = await fetch(url, init);
    } catch (err) {
      if (typeof PF.handleServerDisconnected === 'function' && PF.handleServerDisconnected(err)) {
        err.isNetwork = true;
      }
      throw err;
    }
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
      const msg =
        (data && (data.error || data.message || data.detail)) ||
        (text && text.length < 300 ? text.trim() : '') ||
        'HTTP ' + res.status;
      const err = new Error(String(msg));
      err.status = res.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  async function apiText(url) {
    const res = await fetch(url, {
      headers: { Accept: 'text/plain, application/xml, */*' },
    });
    const text = await res.text();
    if (!res.ok) {
      let msg = text && text.length < 240 ? text.trim() : 'HTTP ' + res.status;
      try {
        const parsed = JSON.parse(text);
        if (parsed && (parsed.error || parsed.message)) {
          msg = String(parsed.error || parsed.message);
        }
      } catch (_e) {
        // Not JSON; keep text error.
      }
      const err = new Error(msg);
      err.status = res.status;
      throw err;
    }
    return text;
  }

  async function copyToClipboard(text, successMsg) {
    const value = String(text || '');
    if (!value) {
      toast(tr('Nothing to copy.', 'ไม่มีข้อความสำหรับคัดลอก'), 'warn');
      return false;
    }
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        await navigator.clipboard.writeText(value);
      } else {
        const ta = document.createElement('textarea');
        ta.value = value;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        ta.style.pointerEvents = 'none';
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
      }
      toast(successMsg || tr('Copied to clipboard.', 'คัดลอกไปยังคลิปบอร์ดแล้ว'), 'success');
      return true;
    } catch (err) {
      toast(
        tr('Copy failed: ', 'คัดลอกไม่สำเร็จ: ') + (err && err.message ? err.message : String(err)),
        'error'
      );
      return false;
    }
  }

  function downloadTextFile(filename, content, mimeType) {
    try {
      const blob = new Blob([content], { type: mimeType || 'text/plain;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      a.style.display = 'none';
      document.body.appendChild(a);
      a.click();
      setTimeout(() => {
        if (a.parentNode) a.parentNode.removeChild(a);
        URL.revokeObjectURL(url);
      }, 150);
      return true;
    } catch (_e) {
      return false;
    }
  }

  function edgeUndirectedKey(a, b) {
    return a < b ? a + '::' + b : b + '::' + a;
  }

  function isLightTheme() {
    const t = document.documentElement && document.documentElement.dataset && document.documentElement.dataset.theme;
    return t === 'light';
  }

  // --- Scoped Styles --------------------------------------------------------

  function injectScopedStyles() {
    if (typeof document === 'undefined' || document.getElementById('pf-studio-brain-styles')) return;
    const styleEl = document.createElement('style');
    styleEl.id = 'pf-studio-brain-styles';
    styleEl.textContent = [
      '.pfb-offline{display:flex;align-items:center;gap:10px;padding:12px 14px;margin-bottom:16px;border-radius:var(--radius-sm,6px);background:var(--warn-soft,rgba(245,158,11,.14));border:1px solid var(--warn,#f59e0b);color:var(--ink,#f8fafc);font-size:13.5px;line-height:1.45}',
      '.pfb-offline code{font-family:var(--font-mono,monospace);background:var(--inline-code-bg,rgba(0,0,0,.22));padding:2px 6px;border-radius:4px}',
      '.pfb-kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:10px;margin-top:8px}',
      '.pfb-kpi{background:var(--card-alt,rgba(255,255,255,.03));border:1px solid var(--line,rgba(148,163,184,.2));border-radius:var(--radius-sm,6px);padding:10px 12px}',
      '.pfb-kpi-label{font-size:11.5px;color:var(--dim,#94a3b8);text-transform:uppercase;letter-spacing:.03em;margin-bottom:4px}',
      '.pfb-kpi-val{font-size:20px;font-weight:700;font-variant-numeric:tabular-nums;line-height:1.2}',
      '.pfb-kpi-sub{font-size:11.5px;color:var(--dim,#94a3b8);margin-top:3px}',
      '.pfb-kpi-ok .pfb-kpi-val{color:var(--ok,#22c55e)}',
      '.pfb-kpi-warn .pfb-kpi-val{color:var(--warn,#f59e0b)}',
      '.pfb-kpi-bad .pfb-kpi-val{color:var(--bad,#ef4444)}',
      '.pfb-tooltip{position:absolute;z-index:20;pointer-events:none;max-width:280px;padding:8px 10px;border-radius:6px;background:rgba(15,23,42,.95);color:#f8fafc;border:1px solid rgba(148,163,184,.35);box-shadow:0 8px 24px rgba(0,0,0,.35);font-size:12.5px;line-height:1.4}',
      '.pfb-tooltip-title{font-weight:700;font-size:13px;margin-bottom:2px;color:#fff}',
      '.pfb-tooltip-meta{color:#cbd5e1;font-size:11.5px;display:flex;flex-wrap:wrap;gap:6px}',
      '.pfb-chip-row{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}',
      '.pfb-chip{display:inline-flex;align-items:center;gap:4px;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid var(--line,rgba(148,163,184,.28));background:var(--card-alt,rgba(255,255,255,.04));color:var(--ink,#f8fafc)}',
      '.pfb-chip-btn{cursor:pointer;transition:border-color .15s,background .15s}',
      '.pfb-chip-btn:hover{border-color:var(--accent,#38bdf8);background:rgba(56,189,248,.14)}',
      '.pfb-chip-dot{width:8px;height:8px;border-radius:50%;display:inline-block;flex-shrink:0}',
      '.pfb-inspector-card{display:flex;flex-direction:column;gap:10px}',
      '.pfb-inspector-head{display:flex;align-items:flex-start;justify-content:space-between;gap:8px;flex-wrap:wrap}',
      '.pfb-inspector-title{font-size:16px;font-weight:700;margin:0;word-break:break-word}',
      '.pfb-inspector-stats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}',
      '.pfb-stat-box{background:var(--card-alt,rgba(255,255,255,.03));border:1px solid var(--line,rgba(148,163,184,.2));border-radius:6px;padding:6px 8px;text-align:center}',
      '.pfb-stat-box strong{display:block;font-size:15px;font-variant-numeric:tabular-nums}',
      '.pfb-stat-box span{font-size:11px;color:var(--dim,#94a3b8)}',
      '.pfb-neighbor-list{display:flex;flex-direction:column;gap:6px;max-height:220px;overflow-y:auto}',
      '.pfb-neighbor-btn{display:flex;align-items:center;justify-content:space-between;gap:8px;width:100%;text-align:left;padding:6px 9px;border-radius:6px;border:1px solid var(--line,rgba(148,163,184,.22));background:var(--card,transparent);color:var(--ink,inherit);cursor:pointer;font-size:12.5px}',
      '.pfb-neighbor-btn:hover{border-color:var(--accent,#38bdf8);background:var(--card-alt,rgba(56,189,248,.08))}',
      '.pfb-comm-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px}',
      '.pfb-comm-card{padding:11px 12px;border-radius:var(--radius-sm,6px);border:1.5px solid var(--line,rgba(148,163,184,.22));border-left:4px solid var(--pfb-c,#38bdf8);background:var(--card-alt,rgba(255,255,255,.03));cursor:pointer;transition:border-color .15s,transform .12s,box-shadow .15s;text-align:left;width:100%;color:var(--ink,inherit)}',
      '.pfb-comm-card:hover{border-color:var(--pfb-c,#38bdf8);transform:translateY(-1px)}',
      '.pfb-comm-card.is-active{border-color:var(--pfb-c,#38bdf8);box-shadow:0 0 0 2px rgba(56,189,248,.22);background:rgba(56,189,248,.09)}',
      '.pfb-comm-title{font-weight:700;font-size:13.5px;margin-bottom:4px;display:flex;align-items:center;justify-content:space-between;gap:6px}',
      '.pfb-comm-summary{font-size:12.5px;color:var(--dim,#94a3b8);line-height:1.45;margin:4px 0 6px}',
      '.pfb-path-box{padding:10px 12px;border-radius:6px;border:1px solid var(--line,rgba(148,163,184,.25));background:var(--card-alt,rgba(255,255,255,.03));font-size:13px;line-height:1.5}',
      '.pfb-path-found{border-left:4px solid #f59e0b}',
      '.pfb-path-miss{border-left:4px solid var(--dim,#64748b)}',
      '.pfb-path-chain{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-top:8px}',
      '.pfb-path-rel{font-size:11.5px;color:#fbbf24;font-family:var(--font-mono,monospace);padding:1px 6px;border-radius:4px;background:rgba(245,158,11,.14)}',
      '.pfb-meta-bar{display:flex;flex-wrap:wrap;align-items:center;gap:8px;font-size:12.5px;color:var(--dim,#94a3b8)}',
      '.pfb-synth-box{padding:12px 14px;border-radius:var(--radius-sm,6px);background:var(--card-alt,rgba(255,255,255,.03));border:1px solid var(--line,rgba(148,163,184,.25));border-left:4px solid var(--accent,#38bdf8);font-size:13.5px;line-height:1.55;white-space:pre-wrap}',
      '.pfb-cite-list{display:flex;flex-direction:column;gap:10px}',
      '.pfb-cite-card{padding:11px 13px;border-radius:var(--radius-sm,6px);background:var(--card-alt,rgba(255,255,255,.03));border:1px solid var(--line,rgba(148,163,184,.22));border-left:4px solid var(--accent,#38bdf8)}',
      '.pfb-cite-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}',
      '.pfb-cite-title{font-weight:700;font-size:13.5px;display:flex;align-items:center;gap:6px;flex-wrap:wrap}',
      '.pfb-cite-id{display:inline-block;padding:1px 6px;border-radius:4px;background:var(--accent,#38bdf8);color:#0f172a;font-family:var(--font-mono,monospace);font-size:11.5px;font-weight:700}',
      '.pfb-cite-body{font-size:13px;line-height:1.5;color:var(--ink,inherit);white-space:pre-wrap;word-break:break-word;margin:0}',
      '.pfb-scores{display:flex;flex-wrap:wrap;gap:5px;font-size:11.5px;font-variant-numeric:tabular-nums}',
      '.pfb-score-pill{padding:2px 6px;border-radius:4px;background:var(--card,rgba(15,23,42,.3));border:1px solid var(--line,rgba(148,163,184,.22))}',
      '.pfb-mem-list,.pfb-timeline-list{display:flex;flex-direction:column;gap:9px}',
      '.pfb-mem-card{padding:11px 13px;border-radius:var(--radius-sm,6px);background:var(--card-alt,rgba(255,255,255,.03));border:1px solid var(--line,rgba(148,163,184,.22))}',
      '.pfb-mem-card.is-pinned{border-left:4px solid #f59e0b}',
      '.pfb-mem-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}',
      '.pfb-mem-actions{display:flex;align-items:center;gap:6px;flex-wrap:wrap}',
      '.pfb-mem-body{font-size:13.5px;line-height:1.5;white-space:pre-wrap;word-break:break-word;margin:0 0 6px}',
      '.pfb-tl-item{position:relative;padding:9px 12px 9px 16px;border-left:3px solid var(--accent,#38bdf8);background:var(--card-alt,rgba(255,255,255,.02));border-radius:0 6px 6px 0}',
      '.pfb-tl-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;font-size:12.5px;margin-bottom:4px}',
      '.pfb-tl-snippet{font-size:13px;color:var(--dim,#94a3b8);line-height:1.45;margin:0;word-break:break-word}',
      '.pfb-export-list{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:10px}',
      '.pfb-export-card{padding:12px;border-radius:var(--radius-sm,6px);background:var(--card-alt,rgba(255,255,255,.03));border:1px solid var(--line,rgba(148,163,184,.24));display:flex;flex-direction:column;gap:7px}',
      '.pfb-path-code{display:block;font-family:var(--font-mono,monospace);font-size:11.5px;padding:5px 7px;border-radius:4px;background:var(--inline-code-bg,rgba(0,0,0,.22));word-break:break-all;margin-top:3px}',
      '.pfb-eval-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px;margin:10px 0}',
      '.pfb-mcp-summary{grid-column:1 / -1;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;padding:10px 13px;border-radius:var(--radius-sm,6px);background:var(--card-alt,rgba(255,255,255,.04));border:1px solid var(--line,rgba(148,163,184,.25));font-size:13px}',
      '.pfb-mcp-card{padding:13px;border-radius:var(--radius-sm,6px);background:var(--card-alt,rgba(255,255,255,.03));border:1px solid var(--line,rgba(148,163,184,.24));display:flex;flex-direction:column;gap:8px;min-width:0}',
      '.pfb-mcp-head{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}',
      '.pfb-mcp-name{font-weight:700;font-size:14.5px;margin:0}',
      '.pfb-mcp-path{font-family:var(--font-mono,monospace);font-size:11.5px;color:var(--dim,#94a3b8);word-break:break-all}',
      '.pfb-mcp-pre{margin:0;padding:10px;border-radius:6px;background:rgba(2,6,23,.72);color:#e2e8f0;border:1px solid rgba(148,163,184,.2);font-family:var(--font-mono,monospace);font-size:12px;line-height:1.45;overflow-x:auto;max-height:210px;white-space:pre}',
      'html[data-theme="light"] .pfb-mcp-pre{background:#0f172a;color:#f1f5f9}',
      '.pfb-mcp-note{font-size:12.5px;color:var(--dim,#94a3b8);line-height:1.45;margin:0}',
      '.pfb-mcp-foot{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-top:auto;padding-top:4px}',
      '.pfb-warn-list{margin:8px 0 0;padding-left:18px;font-size:12.5px;color:var(--warn,#f59e0b)}',
      '.pfb-err{padding:10px 12px;border-radius:6px;background:var(--bad-soft,rgba(239,68,68,.12));border:1px solid var(--bad,#ef4444);color:var(--bad,#ef4444);font-size:13px}',
      '.pfb-muted{color:var(--dim,#94a3b8);font-size:13px}',
      '.pfb-table-wrap{overflow-x:auto;margin-top:10px}',
      '.pfb-table{width:100%;border-collapse:collapse;font-size:12.5px}',
      '.pfb-table th,.pfb-table td{padding:6px 8px;border-bottom:1px solid var(--line,rgba(148,163,184,.18));text-align:left}',
      '.pfb-table th.n,.pfb-table td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}',
      '.pfb-health-bar{display:flex;flex-wrap:wrap;align-items:center;gap:6px 8px;padding:8px 10px;margin:8px 0 10px;border-radius:var(--radius-sm,6px);background:var(--card-alt,rgba(255,255,255,.03));border:1px solid var(--line,rgba(148,163,184,.22));font-size:12px}',
      '.pfb-health-label{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;color:var(--dim,#94a3b8);margin-right:2px}',
      '.pfb-health-ok{border-color:rgba(34,197,94,.45);color:var(--ok,#22c55e)}',
      '.pfb-health-warn{border-color:rgba(245,158,11,.5);color:var(--warn,#f59e0b)}',
      '.pfb-health-sep{width:1px;height:16px;background:var(--line,rgba(148,163,184,.28));margin:0 2px}',
      '.pfb-ok-notice{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:10px 12px;border-radius:6px;background:rgba(34,197,94,.12);border:1px solid var(--ok,#22c55e);color:var(--ok,#22c55e);font-size:13px;font-weight:600}',
      '.pfb-conflict-list{display:flex;flex-direction:column;gap:8px;margin-top:6px}',
      '.pfb-conflict-card{padding:10px 12px;border-radius:var(--radius-sm,6px);background:var(--card-alt,rgba(255,255,255,.03));border:1px solid var(--line,rgba(148,163,184,.24));border-left:4px solid var(--warn,#f59e0b)}',
      '.pfb-conflict-card.is-high{border-left-color:var(--bad,#ef4444)}',
      '.pfb-conflict-pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px;margin-top:8px}',
      '.pfb-conflict-item{padding:7px 9px;border-radius:5px;background:var(--card,rgba(15,23,42,.24));border:1px solid var(--line,rgba(148,163,184,.18));font-size:12.5px;line-height:1.45}',
      '.pfb-conflict-item code{font-family:var(--font-mono,monospace);font-size:11px;color:var(--dim,#94a3b8)}',
      '.pfb-table tr.pfb-row-best{background:rgba(34,197,94,.12)}',
      '.pfb-table tr.pfb-row-best td:first-child{box-shadow:inset 3px 0 0 var(--ok,#22c55e)}',
      '.pfb-best-pill{display:inline-flex;align-items:center;gap:3px;padding:1px 6px;border-radius:999px;background:var(--ok,#22c55e);color:#052e16;font-size:10.5px;font-weight:800;letter-spacing:.02em;margin-left:5px}',
      '.pfb-readiness-strip{display:flex;flex-wrap:wrap;align-items:center;gap:6px 8px;padding:9px 12px;margin:10px 0 14px;border-radius:var(--radius-sm,6px);background:var(--card-alt,rgba(255,255,255,.03));border:1px solid var(--line,rgba(148,163,184,.24));font-size:12px}',
      '.pfb-ready-summary,.pfb-gov-summary{display:inline-flex;align-items:center;gap:6px;flex-wrap:wrap;font-weight:600}',
      '.pfb-quote-badge{font-family:var(--font-mono,monospace);font-size:11px;font-weight:700;letter-spacing:.02em}',
      '.pfb-quote-badge.is-verified{border-color:rgba(34,197,94,.55);background:rgba(34,197,94,.14);color:var(--ok,#22c55e)}',
      '.pfb-quote-badge.is-drift{border-color:rgba(245,158,11,.6);background:rgba(245,158,11,.14);color:var(--warn,#f59e0b)}',
      '.pfb-ready-count{display:inline-flex;align-items:center;gap:4px;padding:2px 7px;border-radius:999px;font-size:11.5px;font-weight:700;font-variant-numeric:tabular-nums;border:1px solid var(--line,rgba(148,163,184,.28))}',
      '.pfb-ready-count.is-ready{border-color:rgba(34,197,94,.5);background:rgba(34,197,94,.12);color:var(--ok,#22c55e)}',
      '.pfb-ready-count.is-prep{border-color:rgba(56,189,248,.5);background:rgba(56,189,248,.12);color:var(--accent,#38bdf8)}',
      '.pfb-ready-count.is-more{border-color:rgba(245,158,11,.5);background:rgba(245,158,11,.12);color:var(--warn,#f59e0b)}',
      '.pfb-ready-pill{display:inline-flex;align-items:center;gap:5px;padding:3px 9px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid var(--line,rgba(148,163,184,.28));background:var(--card,transparent);color:var(--ink,inherit);cursor:pointer;transition:border-color .15s,background .15s}',
      '.pfb-ready-pill:hover{border-color:var(--accent,#38bdf8);background:rgba(56,189,248,.1)}',
      '.pfb-ready-pill small{font-size:11px;font-variant-numeric:tabular-nums;opacity:.85}',
      '.pfb-ready-status-ready{border-color:rgba(34,197,94,.55)}',
      '.pfb-ready-status-ready .pfb-chip-dot{background:var(--ok,#22c55e)}',
      '.pfb-ready-status-prep{border-color:rgba(56,189,248,.55)}',
      '.pfb-ready-status-prep .pfb-chip-dot{background:var(--accent,#38bdf8)}',
      '.pfb-ready-status-more{border-color:rgba(245,158,11,.55)}',
      '.pfb-ready-status-more .pfb-chip-dot{background:var(--warn,#f59e0b)}',
      '.pfb-ready-status-missing{opacity:.78}',
      '.pfb-ready-status-missing .pfb-chip-dot{background:var(--dim,#64748b)}',
      '.pfb-ac-list{display:flex;flex-direction:column;gap:4px;margin-top:6px;padding:6px;border-radius:var(--radius-sm,6px);background:var(--card,rgba(15,23,42,.96));border:1px solid var(--line-strong,rgba(148,163,184,.35));box-shadow:0 8px 20px rgba(0,0,0,.22);max-height:260px;overflow-y:auto}',
      '.pfb-ac-item{display:flex;align-items:center;justify-content:space-between;gap:8px;width:100%;text-align:left;padding:6px 9px;border-radius:5px;border:1px solid transparent;background:transparent;color:var(--ink,inherit);cursor:pointer;font-size:12.5px}',
      '.pfb-ac-item:hover,.pfb-ac-item:focus-visible{border-color:var(--accent,#38bdf8);background:rgba(56,189,248,.12);outline:none}',
      '.pfb-ac-name{display:inline-flex;align-items:center;gap:6px;font-weight:600;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}',
      '.pfb-ac-meta{display:inline-flex;align-items:center;gap:6px;font-size:11.5px;color:var(--dim,#94a3b8);flex-shrink:0;font-variant-numeric:tabular-nums}',
      '.pfb-suggest-row{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-top:6px}',
      '.pfb-suggest-label{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;color:var(--dim,#94a3b8)}',
      '.pfb-rag-pill{font-size:12px;padding:2px 8px}',
      '.pfb-mem-edit-form{margin-top:10px;padding-top:10px;border-top:1px dashed var(--line,rgba(148,163,184,.3));display:flex;flex-direction:column;gap:8px}',
      '.pfb-mem-edit-grid{display:grid;grid-template-columns:minmax(0,1fr) 150px;gap:8px}',
      '.pfb-mem-edit-field{display:flex;flex-direction:column;gap:3px}',
      '.pfb-mem-edit-field label{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.03em;color:var(--dim,#94a3b8)}',
      '.pfb-mem-edit-field input,.pfb-mem-edit-field select,.pfb-mem-edit-field textarea{width:100%;padding:6px 8px;border-radius:5px;border:1px solid var(--line,rgba(148,163,184,.3));background:var(--card,transparent);color:var(--ink,inherit);font:inherit;font-size:13px}',
      '.pfb-mem-edit-actions{display:flex;align-items:center;gap:8px;flex-wrap:wrap}',
    ].join('\n');
    document.head.appendChild(styleEl);
  }

  // --- Offline Notice & Overview KPIs ---------------------------------------

  function renderOfflineNotice() {
    const tab = document.getElementById('tab-brain');
    if (!tab) return;
    let banner = byId('brain-offline-banner', 'brain-offline-notice');
    if (!isLiveMode()) {
      if (!banner) {
        banner = document.createElement('div');
        banner.id = 'brain-offline-banner';
        banner.className = 'pfb-offline';
        banner.setAttribute('role', 'status');
        const head = tab.querySelector('.section-head');
        if (head && head.nextSibling) {
          tab.insertBefore(banner, head.nextSibling);
        } else {
          tab.insertBefore(banner, tab.firstChild);
        }
      }
      banner.hidden = false;
      banner.style.display = '';
      banner.innerHTML =
        '<span>' +
        esc(
          tr(
            'Offline static preview — start the local live server with ',
            'โหมดพรีวิวออฟไลน์ — รันเซิร์ฟเวอร์ในเครื่องด้วยคำสั่ง '
          )
        ) +
        '<code>panyaforge serve</code>' +
        esc(
          tr(
            ' to unlock Second Brain ingest, interactive Knowledge Graph exploration, Hybrid RAG / GraphRAG queries, Cross-AI Memory Vault, Bridge exports, and the 12-client MCP Connect Wizard.',
            ' เพื่อใช้งานการนำเข้า Second Brain, กราฟความรู้แบบโต้ตอบ, ค้นหา Hybrid RAG / GraphRAG, คลังความจำข้าม AI, ส่งออกชุดฝึก และตัวช่วยเชื่อมต่อ MCP ทั้ง 12 แอป'
          )
        ) +
        '</span>';
    } else if (banner) {
      banner.hidden = true;
      banner.style.display = 'none';
    }
  }

  function setKpiText(selectors, value) {
    for (let i = 0; i < selectors.length; i += 1) {
      const nodes = document.querySelectorAll(selectors[i]);
      for (let j = 0; j < nodes.length; j += 1) {
        nodes[j].textContent = value;
      }
    }
  }

  function renderOverview(ov) {
    if (!ov || typeof ov !== 'object') return;
    state.overview = ov;

    setKpiText(['#brain-kpi-docs', '[data-brain-kpi="documents"]'], fmtInt(ov.documents_count));
    setKpiText(['#brain-kpi-chunks', '[data-brain-kpi="chunks"]'], fmtInt(ov.chunks_count || ov.rag_indexed_chunks));
    setKpiText(['#brain-kpi-memories', '[data-brain-kpi="memories"]'], fmtInt(ov.memories_count));
    setKpiText(['#brain-kpi-pinned', '[data-brain-kpi="pinned"]'], fmtInt(ov.pinned_memories));
    setKpiText(['#brain-kpi-entities', '[data-brain-kpi="entities"]'], fmtInt(ov.graph_entities));
    setKpiText(['#brain-kpi-edges', '[data-brain-kpi="edges"]'], fmtInt(ov.graph_edges));
    setKpiText(['#brain-kpi-communities', '[data-brain-kpi="communities"]'], fmtInt(ov.graph_communities));
    setKpiText(
      ['#brain-kpi-vocab', '[data-brain-kpi="vocab"]'],
      fmtInt(ov.rag_vocab_size)
    );
    setKpiText(
      ['#brain-kpi-namespaces', '[data-brain-kpi="namespaces"]'],
      fmtInt(Array.isArray(ov.namespaces) ? ov.namespaces.length : 0)
    );

    const badgeTotal =
      Number(ov.graph_entities || 0) ||
      Number(ov.documents_count || 0) ||
      Number(ov.memories_count || 0);
    const badgeEl = byId('badge-brain-count', 'badge-brain-nodes', 'badge-brain');
    if (badgeEl) {
      if (badgeTotal > 0) {
        badgeEl.textContent = fmtInt(badgeTotal);
        badgeEl.classList.remove('hidden');
      } else {
        badgeEl.textContent = '';
        badgeEl.classList.add('hidden');
      }
    }

    const metaEl = byId('brain-overview-meta', 'brain-status-bar');
    if (metaEl) {
      const parts = [];
      if (ov.rag_embedding_provider) {
        parts.push(
          '<span class="pfb-chip">' +
            esc(tr('Embeddings', 'เวกเตอร์')) +
            ': ' +
            esc(ov.rag_embedding_provider) +
            ' (' +
            esc(fmtInt(ov.rag_embedding_dim || 256)) +
            'd)</span>'
        );
      }
      if (ov.last_indexed_at) {
        parts.push(
          '<span class="pfb-chip">' +
            esc(tr('RAG Indexed', 'จัดดัชนี RAG')) +
            ': ' +
            esc(fmtDate(ov.last_indexed_at)) +
            '</span>'
        );
      }
      if (ov.last_graph_built_at) {
        parts.push(
          '<span class="pfb-chip">' +
            esc(tr('Graph Built', 'สร้างกราฟล่าสุด')) +
            ': ' +
            esc(fmtDate(ov.last_graph_built_at)) +
            '</span>'
        );
      }
      if (Array.isArray(ov.namespaces) && ov.namespaces.length > 0) {
        parts.push(
          '<span class="pfb-chip">' +
            esc(tr('Namespaces', 'เนมสเปซ')) +
            ': ' +
            esc(ov.namespaces.join(', ')) +
            '</span>'
        );
      }
      metaEl.innerHTML = parts.length
        ? '<div class="pfb-chip-row">' + parts.join('') + '</div>'
        : '<span class="pfb-muted">' +
          esc(tr('Ready to ingest local notes, code, and AI sessions.', 'พร้อมนำเข้าบันทึก โค้ด และเซสชัน AI ในเครื่อง')) +
          '</span>';
    }

    renderReadinessStrip();
  }

  function extractGovernanceCounters(ov) {
    if (!ov || typeof ov !== 'object') return null;
    const nested = ov.governance && typeof ov.governance === 'object' ? ov.governance : null;
    const pick = (key) => {
      if (nested && ownGet(nested, key) !== undefined && nested[key] !== null) {
        return Number(nested[key]);
      }
      if (ownGet(ov, key) !== undefined && ov[key] !== null) {
        return Number(ov[key]);
      }
      return null;
    };
    const pending = pick('pending_drafts_count');
    const tokens = pick('active_guest_tokens_count');
    const excluded = pick('excluded_folders_count');
    if (pending === null && tokens === null && excluded === null) return null;
    return {
      pending_drafts_count: Number.isFinite(pending) && pending >= 0 ? pending : 0,
      active_guest_tokens_count: Number.isFinite(tokens) && tokens >= 0 ? tokens : 0,
      excluded_folders_count: Number.isFinite(excluded) && excluded >= 0 ? excluded : 0,
    };
  }

  async function loadOverview() {
    if (!isLiveMode()) {
      renderOfflineNotice();
      return null;
    }
    try {
      const ov = await apiJson('/api/brain/overview');
      renderOverview(ov);
      return ov;
    } catch (_err) {
      return null;
    }
  }

  function readinessStatusLabel(status) {
    const s = String(status || 'missing').toLowerCase();
    if (s === 'ready') return tr('Ready', 'พร้อม');
    if (s === 'prep') return tr('Prep', 'เตรียม');
    if (s === 'more') return tr('More', 'เพิ่ม');
    return tr('Empty', 'ว่าง');
  }

  function renderReadinessStrip() {
    const el = document.getElementById('brain-readiness-strip');
    if (!el) return;
    const data = state.readiness;
    const gov = extractGovernanceCounters(state.overview);
    if (!isLiveMode() || ((!data || typeof data !== 'object') && !gov)) {
      el.innerHTML = '';
      return;
    }

    let readinessHtml = '';
    if (data && typeof data === 'object') {
      const summary = data.summary && typeof data.summary === 'object' ? data.summary : {};
      const recs = Array.isArray(data.recommendations) ? data.recommendations : [];
      const readyCount = Number(summary.ready_count || 0);
      const prepCount = Number(summary.prep_count || 0);
      const moreCount = Number(summary.more_count || 0);

      const countChips = [
        '<span class="pfb-health-label">' + esc(tr('Readiness', 'ความพร้อม')) + '</span>',
        '<span class="pfb-ready-count is-ready">' +
          esc(fmtInt(readyCount)) +
          ' ' +
          esc(tr('Ready', 'พร้อม')) +
          '</span>',
        '<span class="pfb-ready-count is-prep">' +
          esc(fmtInt(prepCount)) +
          ' ' +
          esc(tr('Prep', 'เตรียม')) +
          '</span>',
        '<span class="pfb-ready-count is-more">' +
          esc(fmtInt(moreCount)) +
          ' ' +
          esc(tr('More', 'เพิ่ม')) +
          '</span>',
      ].join('');

      const pills = recs
        .map((rec) => {
          const id = String(rec.id || '');
          const status = String(rec.status || 'missing').toLowerCase();
          const statusClass =
            status === 'ready' || status === 'prep' || status === 'more' ? status : 'missing';
          const labelEntry = ownGet(READINESS_PILL_LABELS, id);
          const shortLabel = labelEntry
            ? isThai()
              ? labelEntry.th
              : labelEntry.en
            : isThai()
              ? rec.title_th || rec.title_en || id
              : rec.title_en || rec.title_th || id;
          const fullTitle = isThai()
            ? rec.title_th || rec.title_en || id
            : rec.title_en || rec.title_th || id;
          const nextHint = isThai()
            ? rec.next_th || rec.next_en || ''
            : rec.next_en || rec.next_th || '';
          const have = Number(rec.have || 0);
          const target = Number(rec.target || 0);
          const ratioText = target > 0 ? fmtInt(have) + '/' + fmtInt(target) : fmtInt(have);
          const tooltip =
            fullTitle +
            ' · ' +
            readinessStatusLabel(status) +
            ' (' +
            ratioText +
            ')' +
            (nextHint ? ' — ' + nextHint : '');
          const actionAttr =
            id === 'mcp_hub'
              ? ' data-readiness-mcp="1"'
              : ' data-readiness-format="' + esc(rec.bridge_format || id) + '"';
          return (
            '<button type="button" class="pfb-ready-pill pfb-ready-status-' +
            esc(statusClass) +
            '"' +
            actionAttr +
            ' title="' +
            esc(tooltip) +
            '">' +
            '<span class="pfb-chip-dot" aria-hidden="true"></span>' +
            '<span>' +
            esc(shortLabel) +
            '</span>' +
            '<small>' +
            esc(readinessStatusLabel(status)) +
            ' ' +
            esc(ratioText) +
            '</small>' +
            '</button>'
          );
        })
        .join('');

      readinessHtml =
        '<div class="pfb-ready-summary">' +
        countChips +
        '</div>' +
        (pills ? '<span class="pfb-health-sep" aria-hidden="true"></span>' + pills : '');
    }

    const govHtml = gov
      ? '<div class="pfb-gov-summary" data-gov-summary="1">' +
        '<span class="pfb-ready-count pfb-gov-pill' +
        (gov.pending_drafts_count > 0 ? ' is-more' : '') +
        '" data-gov-counter="pending_drafts">' +
        esc(tr('Pending Drafts', 'ฉบับร่างรอตรวจ')) +
        ': ' +
        esc(fmtInt(gov.pending_drafts_count)) +
        '</span>' +
        '<span class="pfb-ready-count pfb-gov-pill' +
        (gov.active_guest_tokens_count > 0 ? ' is-prep' : '') +
        '" data-gov-counter="active_guest_tokens">' +
        esc(tr('Guest Tokens', 'โทเค็นแขก')) +
        ': ' +
        esc(fmtInt(gov.active_guest_tokens_count)) +
        '</span>' +
        '<span class="pfb-ready-count pfb-gov-pill' +
        (gov.excluded_folders_count > 0 ? ' is-ready' : '') +
        '" data-gov-counter="excluded_folders">' +
        esc(tr('Excluded', 'โฟลเดอร์ยกเว้น')) +
        ': ' +
        esc(fmtInt(gov.excluded_folders_count)) +
        '</span>' +
        '</div>'
      : '';

    const sections = [];
    if (readinessHtml) sections.push(readinessHtml);
    if (govHtml) sections.push(govHtml);

    el.innerHTML =
      '<div class="pfb-readiness-strip" role="status" aria-live="polite">' +
      sections.join('<span class="pfb-health-sep" aria-hidden="true"></span>') +
      '</div>';
  }

  async function loadReadiness() {
    if (!isLiveMode()) {
      state.readiness = null;
      renderReadinessStrip();
      return null;
    }
    try {
      const data = await apiJson('/api/brain/readiness');
      state.readiness = data;
      renderReadinessStrip();
      return data;
    } catch (_err) {
      return null;
    }
  }

  async function runBrainBackup() {
    if (!guardLiveMode()) return null;
    const btn = document.getElementById('btn-brain-backup');
    return withBusyLock('brain-backup', btn, tr('Backing up…', 'กำลังสำรองข้อมูล…'), async () => {
      try {
        const res = await apiJson('/api/brain/backup', { method: 'POST' });
        const savedPath = String((res && res.path) || '');
        const memCount = Number((res && res.memories) || 0);
        const docCount = Number((res && res.documents) || 0);
        toast(
          tr(
            'Second Brain backup saved (' +
              fmtInt(memCount) +
              ' memories, ' +
              fmtInt(docCount) +
              ' docs): ' +
              savedPath,
            'สำรองข้อมูล Second Brain สำเร็จ (' +
              fmtInt(memCount) +
              ' ความจำ, ' +
              fmtInt(docCount) +
              ' เอกสาร): ' +
              savedPath
          ),
          'success'
        );
        const statusEl = document.getElementById('brain-backup-status');
        if (statusEl) {
          statusEl.innerHTML =
            '<div class="pfb-ok-notice">' +
            '<span>' +
            esc(
              tr(
                'Backup saved (' + fmtInt(memCount) + ' memories, ' + fmtInt(docCount) + ' docs): ',
                'สำรองข้อมูลแล้ว (' + fmtInt(memCount) + ' ความจำ, ' + fmtInt(docCount) + ' เอกสาร): '
              )
            ) +
            '<code>' +
            esc(savedPath) +
            '</code></span>' +
            (savedPath
              ? '<button type="button" class="btn btn-sm btn-secondary" data-copy-text="' +
                esc(savedPath) +
                '">' +
                esc(tr('Copy Path', 'คัดลอกพาธ')) +
                '</button>'
              : '') +
            '</div>';
        }
        return res;
      } catch (err) {
        toast(tr('Backup failed: ', 'สำรองข้อมูลไม่สำเร็จ: ') + err.message, 'error');
        return null;
      }
    });
  }

  // --- Knowledge Graph Normalization & Deterministic Fallback Layout --------

  function parseOptionalFinite(val) {
    if (val === null || val === undefined || val === '') return null;
    const num = Number(val);
    return Number.isFinite(num) ? num : null;
  }

  function computeFallbackClusteredLayout(nodes) {
    const n = nodes.length;
    if (n === 0) return;
    if (n === 1) {
      nodes[0].x = 0.5;
      nodes[0].y = 0.5;
      return;
    }

    const groups = new Map();
    for (let i = 0; i < n; i += 1) {
      const cid = nodes[i].community_id;
      const key = cid === null || cid === undefined || !Number.isFinite(cid) ? 'unclustered' : 'c-' + cid;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(nodes[i]);
    }

    const keys = Array.from(groups.keys()).sort((a, b) => groups.get(b).length - groups.get(a).length);
    const numGroups = keys.length;

    if (numGroups === 1) {
      const arr = groups.get(keys[0]);
      if (arr.length > 24) {
        // Golden-angle sunflower spiral distributes 300-500+ nodes evenly without ring collapse.
        arr.forEach((node, idx) => {
          if (idx === 0) {
            node.x = 0.5;
            node.y = 0.5;
          } else {
            const t = idx / Math.max(1, arr.length - 1);
            const r = 0.08 + 0.36 * Math.sqrt(t);
            const angle = idx * 2.399963229728653;
            node.x = Math.max(0.06, Math.min(0.94, 0.5 + r * Math.cos(angle)));
            node.y = Math.max(0.06, Math.min(0.94, 0.5 + r * Math.sin(angle)));
          }
        });
        return;
      }
      arr.forEach((node, idx) => {
        if (idx === 0) {
          node.x = 0.5;
          node.y = 0.5;
        } else {
          const ring = idx <= 10 ? 0.24 : 0.4;
          const posInRing = idx <= 10 ? idx - 1 : idx - 11;
          const ringCount = idx <= 10 ? Math.min(10, arr.length - 1) : Math.max(1, arr.length - 11);
          const angle = (2 * Math.PI * posInRing) / Math.max(1, ringCount) - Math.PI / 2;
          node.x = Math.max(0.06, Math.min(0.94, 0.5 + ring * Math.cos(angle)));
          node.y = Math.max(0.06, Math.min(0.94, 0.5 + ring * Math.sin(angle)));
        }
      });
      return;
    }

    const macroR = numGroups <= 3 ? 0.24 : 0.3;
    keys.forEach((key, gIdx) => {
      const members = groups.get(key);
      const cAngle = (2 * Math.PI * gIdx) / Math.max(1, numGroups) - Math.PI / 2;
      const cx = 0.5 + macroR * Math.cos(cAngle);
      const cy = 0.5 + macroR * Math.sin(cAngle);
      const localMaxR = Math.max(0.06, Math.min(0.15, (Math.PI * macroR) / (numGroups + 1.4)));
      members.forEach((node, mIdx) => {
        if (mIdx === 0) {
          node.x = Math.max(0.06, Math.min(0.94, cx));
          node.y = Math.max(0.06, Math.min(0.94, cy));
        } else {
          const t = mIdx / Math.max(1, members.length - 1);
          const r = localMaxR * (0.42 + 0.58 * Math.sqrt(t));
          const a = cAngle + mIdx * 2.399963229728653; // golden angle
          node.x = Math.max(0.06, Math.min(0.94, cx + r * Math.cos(a)));
          node.y = Math.max(0.06, Math.min(0.94, cy + r * Math.sin(a)));
        }
      });
    });
  }

  function normalizeGraphSnapshot(data) {
    const rawNodes = Array.isArray(data && data.nodes)
      ? data.nodes
      : Array.isArray(data && data.entities)
        ? data.entities
        : [];
    const rawEdges = Array.isArray(data && data.edges) ? data.edges : [];
    const rawCommunities = Array.isArray(data && data.communities) ? data.communities : [];

    let maxPr = 0;
    let maxDeg = 0;
    for (let i = 0; i < rawNodes.length; i += 1) {
      const raw = rawNodes[i];
      if (!raw || typeof raw !== 'object') continue;
      const pr = Number(raw.pagerank || 0);
      const deg = Number(raw.degree || 0);
      if (Number.isFinite(pr) && pr > maxPr) maxPr = pr;
      if (Number.isFinite(deg) && deg > maxDeg) maxDeg = deg;
    }

    let missingCoords = false;
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    const nodes = [];

    for (let i = 0; i < rawNodes.length; i += 1) {
      const raw = rawNodes[i];
      if (!raw || typeof raw !== 'object') continue;
      const id = String(raw.id || '').trim();
      if (!id) continue;

      const prVal = parseOptionalFinite(raw.pagerank);
      const degVal = parseOptionalFinite(raw.degree);
      const pr = prVal !== null && prVal >= 0 ? prVal : 0;
      const deg = degVal !== null && degVal >= 0 ? degVal : 0;
      const prNorm = maxPr > 0 ? Math.min(1, Math.max(0, pr / maxPr)) : 0;
      const degNorm = maxDeg > 0 ? Math.min(1, Math.max(0, deg / maxDeg)) : 0;
      const score = Math.max(0, 0.65 * prNorm + 0.35 * degNorm);
      const rawRadius = parseOptionalFinite(raw.radius);
      const radius = rawRadius !== null && rawRadius > 0 ? rawRadius : 6 + 14 * Math.sqrt(score);

      const xVal = parseOptionalFinite(raw.x);
      const yVal = parseOptionalFinite(raw.y);
      const hasCoords = xVal !== null && yVal !== null;
      if (!hasCoords) {
        missingCoords = true;
      } else {
        if (xVal < minX) minX = xVal;
        if (xVal > maxX) maxX = xVal;
        if (yVal < minY) minY = yVal;
        if (yVal > maxY) maxY = yVal;
      }

      const cidVal = parseOptionalFinite(raw.community_id);
      const mentionsVal = parseOptionalFinite(raw.mention_count);

      nodes.push({
        id,
        label: String(raw.label || raw.name || raw.canonical_key || id),
        entity_type: String(raw.entity_type || 'concept').toLowerCase(),
        community_id: cidVal,
        pagerank: pr,
        degree: deg,
        mention_count: mentionsVal !== null && mentionsVal >= 0 ? mentionsVal : 0,
        x: hasCoords ? xVal : 0.5,
        y: hasCoords ? yVal : 0.5,
        radius: Math.max(5, Math.min(24, Number.isFinite(radius) ? radius : 8)),
        description: String(raw.description || ''),
        aliases: Array.isArray(raw.aliases) ? raw.aliases.map(String) : [],
        importanceRank: i,
      });
    }

    const collapsedCoords =
      !missingCoords &&
      nodes.length > 1 &&
      maxX - minX < 1e-6 &&
      maxY - minY < 1e-6;
    if ((missingCoords || collapsedCoords) && nodes.length > 0) {
      computeFallbackClusteredLayout(nodes);
    }

    // Final finiteness guarantee for every node coordinate & radius.
    for (let i = 0; i < nodes.length; i += 1) {
      if (!Number.isFinite(nodes[i].x)) nodes[i].x = 0.5;
      if (!Number.isFinite(nodes[i].y)) nodes[i].y = 0.5;
      if (!Number.isFinite(nodes[i].radius) || nodes[i].radius <= 0) nodes[i].radius = 8;
    }

    // Rank nodes by PageRank / degree so dense-graph label capping preserves true hubs.
    const rankedIndices = nodes.map((_, idx) => idx);
    rankedIndices.sort((a, b) => {
      const na = nodes[a];
      const nb = nodes[b];
      if (nb.pagerank !== na.pagerank) return nb.pagerank - na.pagerank;
      return nb.degree - na.degree;
    });
    for (let r = 0; r < rankedIndices.length; r += 1) {
      nodes[rankedIndices[r]].importanceRank = r;
    }

    const nodeMap = new Map();
    const adjacency = new Map();
    nodes.forEach((node) => {
      nodeMap.set(node.id, node);
      adjacency.set(node.id, []);
    });

    const edges = [];
    for (let i = 0; i < rawEdges.length; i += 1) {
      const e = rawEdges[i];
      if (!e || typeof e !== 'object') continue;
      const source = String(e.source || e.source_id || '').trim();
      const target = String(e.target || e.target_id || '').trim();
      if (!source || !target || source === target) continue;
      if (!nodeMap.has(source) || !nodeMap.has(target)) continue;
      const rawWeight = parseOptionalFinite(e.weight);
      const weight = rawWeight !== null && rawWeight > 0 ? rawWeight : 1;
      const edgeObj = {
        id: String(e.id || source + '->' + target + ':' + i),
        source,
        target,
        relation: String(e.relation || 'related_to'),
        weight,
        evidence: Array.isArray(e.evidence) ? e.evidence.map(String) : [],
      };
      edges.push(edgeObj);
      adjacency.get(source).push({ neighborId: target, direction: 'out', edge: edgeObj });
      adjacency.get(target).push({ neighborId: source, direction: 'in', edge: edgeObj });
    }

    // Sort edges by weight descending so dense-graph edge capping retains strongest ties.
    edges.sort((a, b) => b.weight - a.weight);

    const g = state.graph;
    g.nodes = nodes;
    g.nodeMap = nodeMap;
    g.edges = edges;
    g.adjacency = adjacency;
    g.communities = rawCommunities;
    g.health = data && data.health && typeof data.health === 'object' ? data.health : null;
    g.totalEntities = Number((data && data.total_entities) || nodes.length);
    g.totalEdges = Number((data && data.total_edges) || edges.length);
    g.totalCommunities = Number((data && data.total_communities) || rawCommunities.length);
    g.truncated = Boolean(data && data.truncated);
    g.builtAt = String((data && data.built_at) || '');

    if (g.selectedId && !nodeMap.has(g.selectedId)) {
      g.selectedId = null;
    }
    if (g.hoveredId && !nodeMap.has(g.hoveredId)) {
      g.hoveredId = null;
    }
  }

  function communityColor(cid) {
    const num = parseOptionalFinite(cid);
    if (num === null) return '#64748b';
    return COMMUNITY_PALETTE[Math.abs(Math.trunc(num)) % COMMUNITY_PALETTE.length];
  }

  function entityTypeColor(etype) {
    const key = String(etype || '').toLowerCase();
    return ownGet(ENTITY_TYPE_COLORS, key) || '#38bdf8';
  }

  function nodeFillColor(node) {
    const colorModeEl = byId('graph-color-mode', 'brain-graph-color');
    const mode = colorModeEl ? colorModeEl.value : 'community';
    if (mode === 'entity_type') return entityTypeColor(node.entity_type);
    if (node.community_id !== null && node.community_id !== undefined && Number.isFinite(node.community_id)) {
      return communityColor(node.community_id);
    }
    return entityTypeColor(node.entity_type);
  }

  // --- Interactive HTML5 Canvas Knowledge Graph Renderer --------------------

  function clampDpr(raw) {
    const num = Number(raw);
    if (!Number.isFinite(num) || num <= 0) return 1;
    return Math.max(1, Math.min(3, num));
  }

  function safeGraphDims() {
    const g = state.graph;
    const w = Number.isFinite(g.width) && g.width > 0 ? g.width : 640;
    const h = Number.isFinite(g.height) && g.height > 0 ? g.height : 440;
    const zoom = Number.isFinite(g.zoom) && g.zoom > 0 ? g.zoom : 1;
    const panX = Number.isFinite(g.panX) ? g.panX : 0;
    const panY = Number.isFinite(g.panY) ? g.panY : 0;
    return { w, h, zoom, panX, panY };
  }

  function worldToScreen(wx, wy) {
    const d = safeGraphDims();
    const x = Number.isFinite(wx) ? wx : 0.5;
    const y = Number.isFinite(wy) ? wy : 0.5;
    const cx = d.w / 2;
    const cy = d.h / 2;
    const sx = (x * d.w - cx) * d.zoom + cx + d.panX;
    const sy = (y * d.h - cy) * d.zoom + cy + d.panY;
    return [sx, sy];
  }

  function screenToWorld(sx, sy) {
    const d = safeGraphDims();
    const x = Number.isFinite(sx) ? sx : d.w / 2;
    const y = Number.isFinite(sy) ? sy : d.h / 2;
    const cx = d.w / 2;
    const cy = d.h / 2;
    const wx = ((x - cx - d.panX) / d.zoom + cx) / d.w;
    const wy = ((y - cy - d.panY) / d.zoom + cy) / d.h;
    return [wx, wy];
  }

  function resizeGraphCanvas() {
    const canvas = document.getElementById('brain-graph-canvas');
    if (!canvas) return false;
    const rect = canvas.getBoundingClientRect();
    const rawW = Number.isFinite(rect.width) && rect.width > 0 ? rect.width : canvas.clientWidth;
    const rawH = Number.isFinite(rect.height) && rect.height > 0 ? rect.height : canvas.clientHeight;
    if (!Number.isFinite(rawW) || !Number.isFinite(rawH) || rawW <= 0 || rawH <= 0) {
      // Hidden tab / not yet laid out: preserve positive cached dimensions and skip drawing.
      if (!Number.isFinite(state.graph.width) || state.graph.width <= 0) state.graph.width = 640;
      if (!Number.isFinite(state.graph.height) || state.graph.height <= 0) state.graph.height = 440;
      return false;
    }

    const w = Math.max(1, Math.round(rawW));
    const h = Math.max(1, Math.round(rawH));
    const dpr = clampDpr(typeof window !== 'undefined' ? window.devicePixelRatio : 1);

    const g = state.graph;
    const targetW = Math.max(1, Math.round(w * dpr));
    const targetH = Math.max(1, Math.round(h * dpr));
    const changed = g.width !== w || g.height !== h || g.dpr !== dpr;
    g.width = w;
    g.height = h;
    g.dpr = dpr;

    if (changed || canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    return true;
  }

  function hitTestNode(sx, sy) {
    const g = state.graph;
    if (!g.nodes.length || !Number.isFinite(sx) || !Number.isFinite(sy)) return null;
    const d = safeGraphDims();
    const zoomScale = Math.min(1.5, Math.sqrt(d.zoom));
    let best = null;
    let bestDist = Infinity;
    for (let i = g.nodes.length - 1; i >= 0; i -= 1) {
      const node = g.nodes[i];
      const pos = worldToScreen(node.x, node.y);
      const r = Math.max(7, node.radius * zoomScale) + 5;
      const dx = sx - pos[0];
      const dy = sy - pos[1];
      const dist = Math.hypot(dx, dy);
      if (dist <= r && dist < bestDist) {
        best = node;
        bestDist = dist;
      }
    }
    return best;
  }

  function drawRoundedRect(ctx, x, y, w, h, r) {
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
  }

  function scheduleGraphRender() {
    const g = state.graph;
    if (g.rafId) return;
    if (typeof requestAnimationFrame !== 'function') {
      renderGraphCanvas();
      return;
    }
    g.rafId = requestAnimationFrame(() => {
      g.rafId = 0;
      renderGraphCanvas();
    });
  }

  function renderGraphCanvas() {
    const g = state.graph;
    if (g.rafId && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(g.rafId);
      g.rafId = 0;
    }

    const canvas = document.getElementById('brain-graph-canvas');
    if (!canvas) return;
    if (!resizeGraphCanvas()) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dims = safeGraphDims();
    const w = dims.w;
    const h = dims.h;
    const zoom = dims.zoom;
    const panX = dims.panX;
    const panY = dims.panY;
    const zoomScale = Math.min(1.5, Math.sqrt(zoom));

    const light = isLightTheme();
    const bg = light ? '#f8fafc' : '#0b1220';
    const gridColor = light ? 'rgba(15,23,42,0.05)' : 'rgba(148,163,184,0.07)';
    const textInk = light ? '#0f172a' : '#f1f5f9';
    const labelBg = light ? 'rgba(255,255,255,0.9)' : 'rgba(15,23,42,0.86)';
    const labelBorder = light ? 'rgba(15,23,42,0.16)' : 'rgba(148,163,184,0.28)';

    ctx.save();
    ctx.scale(g.dpr, g.dpr);

    // Background
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Subtle coordinate grid
    const step = Math.max(28, 48 * zoom);
    const offsetX = ((panX % step) + step) % step;
    const offsetY = ((panY % step) + step) % step;
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = offsetX; x < w; x += step) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
    }
    for (let y = offsetY; y < h; y += step) {
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
    }
    ctx.stroke();

    const maxMsgWidth = Math.max(80, w - 32);
    if (g.loading) {
      ctx.fillStyle = light ? '#334155' : '#94a3b8';
      ctx.font = '600 14px system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(
        tr('Loading Knowledge Graph…', 'กำลังโหลดกราฟความรู้…'),
        w / 2,
        h / 2,
        maxMsgWidth
      );
      ctx.restore();
      return;
    }

    if (!g.nodes.length) {
      ctx.fillStyle = light ? '#475569' : '#94a3b8';
      ctx.font = '600 14px system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(
        isLiveMode()
          ? tr(
              'No graph entities yet — click "Sync All & Build Graph" to populate your Knowledge Graph.',
              'ยังไม่มีโหนดในกราฟความรู้ — กด "ซิงก์ทั้งหมดและสร้างกราฟ" เพื่อเริ่มต้น'
            )
          : tr(
              'Connect live server (`panyaforge serve`) to explore your interactive Knowledge Graph.',
              'รันเซิร์ฟเวอร์ (`panyaforge serve`) เพื่อสำรวจกราฟความรู้แบบโต้ตอบ'
            ),
        w / 2,
        h / 2,
        maxMsgWidth
      );
      ctx.restore();
      return;
    }

    const focusId = g.hoveredId || g.selectedId;
    const focusNeighbors = new Set();
    if (focusId) {
      focusNeighbors.add(focusId);
      const adj = g.adjacency.get(focusId) || [];
      for (let i = 0; i < adj.length; i += 1) {
        focusNeighbors.add(adj[i].neighborId);
      }
    }

    const hasPath = g.pathNodeIds.size > 0;
    const hasCommFilter = g.activeCommunityId !== null && g.activeCommunityId !== undefined;
    const q = g.searchTerm.trim().toLowerCase();
    const isDenseGraph = g.nodes.length >= 180 || g.edges.length > 250;

    // Pre-compute screen positions once per frame
    const screenPos = new Map();
    for (let i = 0; i < g.nodes.length; i += 1) {
      const n = g.nodes[i];
      screenPos.set(n.id, worldToScreen(n.x, n.y));
    }

    // 1. Draw Edges (viewport-culled, capped on dense zoom-out while keeping path & incident edges)
    const maxBgEdges = !isDenseGraph
      ? g.edges.length
      : zoom < 0.7
        ? 180
        : zoom < 1.15
          ? 350
          : zoom < 1.8
            ? 650
            : 1200;
    let bgEdgesDrawn = 0;
    const edgePad = 36;
    const edgeLabelsToDraw = [];

    for (let i = 0; i < g.edges.length; i += 1) {
      const e = g.edges[i];
      const p1 = screenPos.get(e.source);
      const p2 = screenPos.get(e.target);
      if (!p1 || !p2) continue;

      // Fast bounding-box viewport cull
      if (
        (p1[0] < -edgePad && p2[0] < -edgePad) ||
        (p1[0] > w + edgePad && p2[0] > w + edgePad) ||
        (p1[1] < -edgePad && p2[1] < -edgePad) ||
        (p1[1] > h + edgePad && p2[1] > h + edgePad)
      ) {
        continue;
      }

      const uKey = edgeUndirectedKey(e.source, e.target);
      const isPathEdge = g.pathEdgeKeys.has(uKey);
      const isIncident = Boolean(focusId && (e.source === focusId || e.target === focusId));
      const isPriorityEdge = isPathEdge || isIncident;

      if (!isPriorityEdge) {
        if (bgEdgesDrawn >= maxBgEdges) continue;
        bgEdgesDrawn += 1;
      }

      const srcNode = g.nodeMap.get(e.source);
      const tgtNode = g.nodeMap.get(e.target);
      const inActiveComm =
        !hasCommFilter ||
        (srcNode &&
          srcNode.community_id === g.activeCommunityId &&
          tgtNode &&
          tgtNode.community_id === g.activeCommunityId);

      let alpha = light ? 0.24 : 0.22;
      let stroke = light ? '#64748b' : '#94a3b8';
      let lineW = Math.min(3.5, 0.8 + Math.log1p(e.weight) * 0.75);

      if (isPathEdge) {
        alpha = 0.98;
        stroke = '#f59e0b';
        lineW = Math.max(3.2, lineW + 1.8);
      } else if (isIncident) {
        alpha = 0.82;
        stroke = '#38bdf8';
        lineW = Math.max(2.0, lineW + 0.7);
      } else if (hasPath || (hasCommFilter && !inActiveComm) || (focusId && !isIncident)) {
        alpha = 0.07;
      }

      if (isPathEdge) {
        ctx.save();
        ctx.shadowColor = 'rgba(251, 191, 36, 0.85)';
        ctx.shadowBlur = 12;
      }

      ctx.globalAlpha = alpha;
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineW;
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.stroke();

      // Directed arrowhead near target node boundary (skip non-priority arrows on dense zoom-out)
      const dx = p2[0] - p1[0];
      const dy = p2[1] - p1[1];
      const dist = Math.hypot(dx, dy);
      if (dist > 14 && (isPathEdge || isIncident || (!isDenseGraph && zoom >= 1.15) || zoom >= 1.8)) {
        const tgtR = (tgtNode ? tgtNode.radius : 8) * Math.min(1.45, Math.sqrt(zoom)) + 3;
        const ratio = Math.max(0.1, (dist - tgtR) / dist);
        const ax = p1[0] + dx * ratio;
        const ay = p1[1] + dy * ratio;
        const angle = Math.atan2(dy, dx);
        const arrowLen = isPathEdge ? 10 : 7;
        ctx.fillStyle = stroke;
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(ax - arrowLen * Math.cos(angle - 0.42), ay - arrowLen * Math.sin(angle - 0.42));
        ctx.lineTo(ax - arrowLen * Math.cos(angle + 0.42), ay - arrowLen * Math.sin(angle + 0.42));
        ctx.closePath();
        ctx.fill();
      }

      if (isPathEdge) {
        ctx.restore();
      }

      // Queue edge relation labels for path edges or incident edges when zoomed in
      if ((isPathEdge || (isIncident && zoom >= 1.25)) && e.relation && dist > 48 && edgeLabelsToDraw.length < 24) {
        edgeLabelsToDraw.push({
          mx: (p1[0] + p2[0]) / 2,
          my: (p1[1] + p2[1]) / 2,
          relation: e.relation,
          isPathEdge,
        });
      }
    }

    if (edgeLabelsToDraw.length > 0) {
      ctx.globalAlpha = 0.95;
      ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (let i = 0; i < edgeLabelsToDraw.length; i += 1) {
        const elbl = edgeLabelsToDraw[i];
        const txt = elbl.relation.length > 22 ? elbl.relation.slice(0, 20) + '…' : elbl.relation;
        const tw = ctx.measureText(txt).width;
        drawRoundedRect(ctx, elbl.mx - tw / 2 - 4, elbl.my - 8, tw + 8, 16, 4);
        ctx.fillStyle = elbl.isPathEdge ? 'rgba(245,158,11,0.92)' : labelBg;
        ctx.fill();
        ctx.fillStyle = elbl.isPathEdge ? '#0f172a' : textInk;
        ctx.fillText(txt, elbl.mx, elbl.my);
      }
    }

    // 2. Draw Nodes (viewport-culled, crisp selection/hover/path/search highlights)
    const labelCandidates = [];
    const maxBgLabels = zoom < 0.7 ? 14 : zoom < 1.15 ? 24 : zoom < 1.6 ? 45 : 80;
    const hubThreshold = Math.min(maxBgLabels, Math.max(6, Math.ceil(g.nodes.length * 0.14)));

    for (let i = 0; i < g.nodes.length; i += 1) {
      const node = g.nodes[i];
      const pos = screenPos.get(node.id);
      if (!pos) continue;

      const baseR = node.radius * zoomScale;
      const isSelected = node.id === g.selectedId;
      const isHovered = node.id === g.hoveredId;
      const isPathNode = g.pathNodeIds.has(node.id);
      const drawR = isSelected || isHovered ? baseR + 2.5 : isPathNode ? baseR + 2 : baseR;
      const cullPad = drawR + 24;

      if (pos[0] < -cullPad || pos[0] > w + cullPad || pos[1] < -cullPad || pos[1] > h + cullPad) {
        continue;
      }

      const isSearchHit =
        q.length > 0 &&
        (node.label.toLowerCase().includes(q) ||
          node.aliases.some((a) => a.toLowerCase().includes(q)));
      const inActiveComm = !hasCommFilter || node.community_id === g.activeCommunityId;

      let alpha = 0.94;
      if (hasPath && !isPathNode && !isSelected && !isHovered) alpha = 0.2;
      else if (hasCommFilter && !inActiveComm && !isSelected && !isHovered) alpha = 0.16;
      else if (focusId && !focusNeighbors.has(node.id) && !isPathNode) alpha = 0.25;
      else if (q.length > 0 && !isSearchHit && !isSelected && !isHovered) alpha = 0.22;

      const fill = isPathNode ? '#f59e0b' : nodeFillColor(node);

      ctx.globalAlpha = alpha;

      // Glow halo for path, selected, hovered, or search hit
      if (isPathNode || isSelected || isHovered || isSearchHit) {
        ctx.beginPath();
        ctx.arc(pos[0], pos[1], drawR + 6, 0, Math.PI * 2);
        ctx.fillStyle = isPathNode
          ? 'rgba(251, 191, 36, 0.34)'
          : isSearchHit
            ? 'rgba(52, 211, 153, 0.32)'
            : 'rgba(56, 189, 248, 0.28)';
        ctx.fill();
      }

      // Main node circle
      ctx.beginPath();
      ctx.arc(pos[0], pos[1], drawR, 0, Math.PI * 2);
      ctx.fillStyle = fill;
      ctx.fill();

      // Entity-type ring or selection border
      ctx.lineWidth = isSelected || isPathNode ? 2.8 : isHovered ? 2.2 : 1.3;
      ctx.strokeStyle = isPathNode
        ? '#fef08a'
        : isSelected || isHovered
          ? '#ffffff'
          : light
            ? 'rgba(15,23,42,0.45)'
            : 'rgba(15,23,42,0.85)';
      ctx.stroke();

      // Path step number inside node
      if (isPathNode && g.pathOrder.has(node.id)) {
        ctx.fillStyle = '#0f172a';
        ctx.font = '700 10.5px system-ui, -apple-system, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(g.pathOrder.get(node.id)), pos[0], pos[1] + 0.5);
      }

      const rank = Number.isFinite(node.importanceRank) ? node.importanceRank : i;
      const isPriorityLabel = isHovered || isSelected || isPathNode || isSearchHit;
      const shouldLabel =
        isPriorityLabel ||
        (hasCommFilter && inActiveComm && rank < maxBgLabels) ||
        rank < hubThreshold ||
        (zoom >= 1.45 && rank < maxBgLabels * 2);
      if (shouldLabel && (isPriorityLabel || alpha > 0.3)) {
        labelCandidates.push({
          node,
          x: pos[0],
          y: pos[1] + drawR + 11,
          priority: isHovered ? 4 : isSelected ? 3 : isPathNode ? 2 : isSearchHit ? 2 : 1,
          rank,
        });
      }
    }

    // 3. Draw Labels: select highest-priority non-overlapping labels (hovered/selected always crisp on top)
    labelCandidates.sort((a, b) => {
      if (b.priority !== a.priority) return b.priority - a.priority;
      return a.rank - b.rank;
    });

    ctx.globalAlpha = 1;
    ctx.font = '600 11.5px system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    const placedBoxes = [];
    const labelsToRender = [];
    let bgLabelsPlaced = 0;

    for (let i = 0; i < labelCandidates.length; i += 1) {
      const item = labelCandidates[i];
      const isForced = item.priority >= 3; // hovered or selected always shown crisply
      if (item.priority === 1 && bgLabelsPlaced >= maxBgLabels) continue;

      const raw = item.node.label;
      const text = raw.length > 26 ? raw.slice(0, 24) + '…' : raw;
      const tw = ctx.measureText(text).width;
      const padX = 5;
      const boxW = tw + padX * 2;
      const boxH = 18;
      const bx = item.x - boxW / 2;
      const by = item.y - boxH / 2;

      if (!isForced) {
        let collides = false;
        for (let j = 0; j < placedBoxes.length; j += 1) {
          const b = placedBoxes[j];
          if (bx < b.x + b.w + 3 && bx + boxW + 3 > b.x && by < b.y + b.h + 2 && by + boxH + 2 > b.y) {
            collides = true;
            break;
          }
        }
        if (collides) continue;
      }

      placedBoxes.push({ x: bx, y: by, w: boxW, h: boxH });
      if (item.priority === 1) bgLabelsPlaced += 1;
      labelsToRender.push({ item, text, bx, by, boxW, boxH });
    }

    // Render lowest priority first so hovered/selected labels draw cleanly on top
    for (let i = labelsToRender.length - 1; i >= 0; i -= 1) {
      const entry = labelsToRender[i];
      drawRoundedRect(ctx, entry.bx, entry.by, entry.boxW, entry.boxH, 4);
      ctx.fillStyle = labelBg;
      ctx.fill();
      ctx.strokeStyle = entry.item.priority >= 2 ? '#f59e0b' : labelBorder;
      ctx.lineWidth = entry.item.priority >= 2 ? 1.2 : 0.8;
      ctx.stroke();

      ctx.fillStyle = textInk;
      ctx.fillText(entry.text, entry.item.x, entry.item.y + 0.5);
    }

    ctx.restore();
  }

  function updateGraphStatsBar() {
    const el = byId('graph-stats-bar', 'brain-graph-meta');
    if (!el) return;
    const g = state.graph;
    const parts = [
      tr('Showing ', 'แสดง ') + fmtInt(g.nodes.length) + ' / ' + fmtInt(g.totalEntities) + tr(' entities', ' เอนทิตี'),
      fmtInt(g.edges.length) + tr(' edges', ' เส้นเชื่อม'),
      fmtInt(g.totalCommunities) + tr(' communities', ' ชุมชนความรู้'),
      tr('Zoom ', 'ซูม ') + Math.round(g.zoom * 100) + '%',
    ];
    if (g.activeCommunityId !== null) {
      parts.push(tr('Community #', 'ชุมชน #') + g.activeCommunityId);
    }
    el.textContent = parts.join(' · ');
  }

  function renderGraphHealthBar() {
    const el = document.getElementById('graph-health-bar');
    if (!el) return;
    const h = state.graph.health;
    if (!isLiveMode() || !h || typeof h !== 'object') {
      el.innerHTML = '';
      return;
    }

    const modularity = Number(h.modularity);
    const components = Number(h.connected_components || 0);
    const isolated = Number(h.isolated_entities || 0);
    const avgDeg = Number(h.average_degree);
    const hubs = Array.isArray(h.top_bridges_and_hubs) ? h.top_bridges_and_hubs : [];

    const modClass =
      Number.isFinite(modularity) && modularity >= 0.3
        ? ' pfb-health-ok'
        : Number.isFinite(modularity) && modularity < 0.1 && state.graph.nodes.length > 3
          ? ' pfb-health-warn'
          : '';
    const isoClass = isolated > 0 ? ' pfb-health-warn' : ' pfb-health-ok';

    const badges = [
      '<span class="pfb-health-label">' + esc(tr('Health', 'สุขภาพกราฟ')) + '</span>',
      '<span class="pfb-chip' +
        modClass +
        '" title="' +
        esc(tr('Newman–Girvan community modularity (Q)', 'ค่า Modularity ของชุมชนในกราฟ (Q)')) +
        '">' +
        esc(tr('Modularity', 'โมดูลาริตี')) +
        ': <strong>' +
        esc(fmtFloat(modularity, 3)) +
        '</strong></span>',
      '<span class="pfb-chip">' +
        esc(tr('Components', 'กลุ่มเชื่อมโยง')) +
        ': <strong>' +
        esc(fmtInt(components)) +
        '</strong></span>',
      '<span class="pfb-chip' +
        isoClass +
        '">' +
        esc(tr('Isolated', 'โหนดเดี่ยว')) +
        ': <strong>' +
        esc(fmtInt(isolated)) +
        '</strong></span>',
    ];

    if (Number.isFinite(avgDeg)) {
      badges.push(
        '<span class="pfb-chip">' +
          esc(tr('Avg Deg', 'ดีกรีเฉลี่ย')) +
          ': <strong>' +
          esc(fmtFloat(avgDeg, 2)) +
          '</strong></span>'
      );
    }

    let hubsHtml = '';
    if (hubs.length > 0) {
      const chips = hubs
        .slice(0, 5)
        .map((hub) => {
          const hubId = String(hub.id || '');
          const hubName = String(hub.name || hub.label || hubId);
          const hubType = String(hub.entity_type || 'concept').toLowerCase();
          const role = String(hub.role || 'hub');
          const roleTag =
            role === 'bridge_hub'
              ? tr('bridge·hub', 'สะพาน·ศูนย์กลาง')
              : role === 'bridge'
                ? tr('bridge', 'สะพาน')
                : tr('hub', 'ศูนย์กลาง');
          const tip =
            hubName +
            ' (' +
            hubType +
            ', deg ' +
            fmtInt(hub.degree) +
            ', PR ' +
            fmtFloat(hub.pagerank, 4) +
            ')';
          return (
            '<button type="button" class="pfb-chip pfb-chip-btn" data-graph-jump="' +
            esc(hubId) +
            '" data-graph-jump-name="' +
            esc(hubName) +
            '" title="' +
            esc(tip) +
            '">' +
            '<span class="pfb-chip-dot" style="background:' +
            esc(entityTypeColor(hubType)) +
            '"></span>' +
            '<span>' +
            esc(hubName) +
            '</span>' +
            '<small class="pfb-muted">' +
            esc(roleTag) +
            '</small>' +
            '</button>'
          );
        })
        .join('');
      hubsHtml =
        '<span class="pfb-health-sep" aria-hidden="true"></span>' +
        '<span class="pfb-health-label">' +
        esc(tr('Bridges & Hubs', 'โหนดสะพาน/ศูนย์กลาง')) +
        '</span>' +
        chips;
    }

    el.innerHTML = '<div class="pfb-health-bar">' + badges.join('') + hubsHtml + '</div>';
  }

  function showGraphTooltip(node, clientX, clientY) {
    const canvas = document.getElementById('brain-graph-canvas');
    if (!canvas) return;
    const parent = canvas.parentElement || document.body;
    let tip = document.getElementById('brain-graph-tooltip');
    if (!tip) {
      tip = document.createElement('div');
      tip.id = 'brain-graph-tooltip';
      tip.className = 'pfb-tooltip';
      if (getComputedStyle(parent).position === 'static') {
        parent.style.position = 'relative';
      }
      parent.appendChild(tip);
    }

    if (!node) {
      tip.hidden = true;
      tip.style.display = 'none';
      return;
    }

    const rect = parent.getBoundingClientRect();
    if (!Number.isFinite(rect.width) || !Number.isFinite(rect.height) || rect.width <= 0 || rect.height <= 0) {
      tip.hidden = true;
      tip.style.display = 'none';
      return;
    }
    let left = clientX - rect.left + 14;
    let top = clientY - rect.top + 14;
    if (left + 260 > rect.width) left = Math.max(8, clientX - rect.left - 250);
    if (top + 100 > rect.height) top = Math.max(8, clientY - rect.top - 90);

    tip.style.left = left + 'px';
    tip.style.top = top + 'px';
    tip.hidden = false;
    tip.style.display = 'block';

    tip.innerHTML =
      '<div class="pfb-tooltip-title">' +
      esc(node.label) +
      '</div>' +
      '<div class="pfb-tooltip-meta">' +
      '<span>' + esc(node.entity_type) + '</span>' +
      '<span>PR ' + esc(fmtFloat(node.pagerank, 4)) + '</span>' +
      '<span>deg ' + esc(fmtInt(node.degree)) + '</span>' +
      (node.community_id !== null && Number.isFinite(node.community_id)
        ? '<span>C' + esc(node.community_id) + '</span>'
        : '') +
      '</div>';
  }

  function centerCanvasOnNode(node, minZoom) {
    if (!node || !Number.isFinite(node.x) || !Number.isFinite(node.y)) return;
    const g = state.graph;
    const d = safeGraphDims();
    let nextZoom = d.zoom;
    if (Number.isFinite(minZoom) && minZoom > 0 && nextZoom < minZoom) {
      nextZoom = Math.min(3.0, minZoom);
    }
    g.zoom = nextZoom;
    const cx = d.w / 2;
    const cy = d.h / 2;
    g.panX = -(node.x * d.w - cx) * nextZoom;
    g.panY = -(node.y * d.h - cy) * nextZoom;
    updateGraphStatsBar();
    renderGraphCanvas();
  }

  function focusCommunityOnCanvas(cid) {
    if (!Number.isFinite(cid)) return;
    const g = state.graph;
    if (g.activeCommunityId === cid) {
      g.activeCommunityId = null;
      g.zoom = 1;
      g.panX = 0;
      g.panY = 0;
    } else {
      g.activeCommunityId = cid;
      const members = g.nodes.filter(
        (n) => n.community_id === cid && Number.isFinite(n.x) && Number.isFinite(n.y)
      );
      if (members.length > 0) {
        let sumX = 0;
        let sumY = 0;
        members.forEach((n) => {
          sumX += n.x;
          sumY += n.y;
        });
        const d = safeGraphDims();
        const avgX = sumX / members.length;
        const avgY = sumY / members.length;
        g.zoom = 1.45;
        g.panX = -(avgX * d.w - d.w / 2) * g.zoom;
        g.panY = -(avgY * d.h - d.h / 2) * g.zoom;
      }
    }
    renderCommunitiesList();
    updateGraphStatsBar();
    renderGraphCanvas();
  }

  function renderNodeInspector(node) {
    const box = document.getElementById('graph-node-inspector');
    if (!box) return;
    if (!node) {
      box.innerHTML =
        '<p class="empty-state">' +
        esc(
          tr(
            'Click any node in the Knowledge Graph to inspect its entity type, aliases, PageRank, degree, description, and connected neighbors.',
            'คลิกโหนดใดก็ได้ในกราฟความรู้เพื่อดูประเภท ชื่อเรียกอื่น PageRank ดีกรี คำอธิบาย และโหนดข้างเคียง'
          )
        ) +
        '</p>';
      return;
    }

    const adj = (state.graph.adjacency.get(node.id) || [])
      .slice()
      .sort((a, b) => b.edge.weight - a.edge.weight);

    const aliasesHtml =
      node.aliases && node.aliases.length
        ? '<div class="pfb-chip-row">' +
          node.aliases.map((a) => '<span class="pfb-chip">' + esc(a) + '</span>').join('') +
          '</div>'
        : '';

    const neighborsHtml = adj.length
      ? '<div class="pfb-neighbor-list">' +
        adj
          .slice(0, 24)
          .map((entry) => {
            const nb = state.graph.nodeMap.get(entry.neighborId);
            if (!nb) return '';
            const arrow = entry.direction === 'out' ? '→' : '←';
            return (
              '<button type="button" class="pfb-neighbor-btn" data-graph-jump="' +
              esc(nb.id) +
              '">' +
              '<span><strong>' +
              esc(arrow) +
              ' ' +
              esc(nb.label) +
              '</strong> <small class="pfb-muted">(' +
              esc(entry.edge.relation) +
              ')</small></span>' +
              '<span class="pfb-score-pill">w ' +
              esc(fmtFloat(entry.edge.weight, 1)) +
              '</span>' +
              '</button>'
            );
          })
          .join('') +
        '</div>'
      : '<p class="pfb-muted">' +
        esc(tr('No visible edges in current snapshot.', 'ไม่มีเส้นเชื่อมในมุมมองปัจจุบัน')) +
        '</p>';

    const commBadge =
      node.community_id !== null && Number.isFinite(node.community_id)
        ? '<button type="button" class="pfb-chip pfb-chip-btn" data-graph-comm="' +
          esc(node.community_id) +
          '"><span class="pfb-chip-dot" style="background:' +
          esc(communityColor(node.community_id)) +
          '"></span>' +
          esc(tr('Community #', 'ชุมชน #') + node.community_id) +
          '</button>'
        : '';

    box.innerHTML =
      '<div class="pfb-inspector-card">' +
      '<div class="pfb-inspector-head">' +
      '<h4 class="pfb-inspector-title">' +
      esc(node.label) +
      '</h4>' +
      '<div class="pfb-chip-row">' +
      '<span class="pfb-chip"><span class="pfb-chip-dot" style="background:' +
      esc(entityTypeColor(node.entity_type)) +
      '"></span>' +
      esc(node.entity_type) +
      '</span>' +
      commBadge +
      '</div>' +
      '</div>' +
      '<div class="pfb-inspector-stats">' +
      '<div class="pfb-stat-box"><strong>' +
      esc(fmtFloat(node.pagerank, 4)) +
      '</strong><span>PageRank</span></div>' +
      '<div class="pfb-stat-box"><strong>' +
      esc(fmtInt(node.degree)) +
      '</strong><span>' +
      esc(tr('Degree', 'ดีกรี')) +
      '</span></div>' +
      '<div class="pfb-stat-box"><strong>' +
      esc(fmtInt(node.mention_count)) +
      '</strong><span>' +
      esc(tr('Mentions', 'การกล่าวถึง')) +
      '</span></div>' +
      '</div>' +
      (node.description
        ? '<p class="pfb-mem-body">' + esc(node.description) + '</p>'
        : '<p class="pfb-muted">' +
          esc(tr('No description extracted for this entity yet.', 'ยังไม่มีคำอธิบายสำหรับเอนทิตีนี้')) +
          '</p>') +
      aliasesHtml +
      '<div class="btn-row">' +
      '<button type="button" class="btn btn-sm btn-secondary" data-inspector-path="' +
      esc(node.label) +
      '">' +
      esc(tr('Use in Path Finder', 'ใช้ค้นหาเส้นทาง')) +
      '</button>' +
      '<button type="button" class="btn btn-sm btn-primary" data-inspector-rag="' +
      esc(node.label) +
      '">' +
      esc(tr('Query GraphRAG', 'ถาม GraphRAG')) +
      '</button>' +
      '</div>' +
      '<div><div class="pfb-kpi-label">' +
      esc(tr('Neighbors', 'โหนดข้างเคียง')) +
      ' (' +
      esc(fmtInt(adj.length)) +
      ')</div>' +
      neighborsHtml +
      '</div>' +
      '</div>';
  }

  function syncCommunityFilterOptions(list) {
    const sel = byId('graph-filter-community', 'graph-community-filter', 'brain-graph-community');
    if (!sel) return;
    const prev = String(sel.value || 'all');
    const allLabel = tr('All Communities', 'ทุกชุมชน');
    const opts = ['<option value="all">' + esc(allLabel) + '</option>'];
    let hasPrev = prev === 'all' || prev === '';
    for (const c of list || []) {
      if (!c || typeof c !== 'object') continue;
      const cid = parseOptionalFinite(c.id);
      if (cid === null) continue;
      const val = String(cid);
      if (val === prev) hasPrev = true;
      const title = String(c.title || ('#' + val));
      const count = Array.isArray(c.entity_ids) ? c.entity_ids.length : Number(c.size || 0);
      opts.push(
        '<option value="' + esc(val) + '">#' + esc(val) + ' · ' + esc(title) + ' (' + esc(String(count)) + ')</option>'
      );
    }
    sel.innerHTML = opts.join('');
    sel.value = hasPrev ? prev : 'all';
  }

  function renderCommunitiesList() {
    const list = state.graph.communities || [];
    syncCommunityFilterOptions(list);
    const container = document.getElementById('graph-communities-list');
    if (!container) return;
    if (!list.length) {
      container.innerHTML =
        '<p class="empty-state">' +
        esc(
          tr(
            'No graph communities detected yet. Ingest sources and build the Knowledge Graph to generate community reports.',
            'ยังไม่มีรายงานชุมชนความรู้ กรุณานำเข้าข้อมูลและสร้างกราฟความรู้ก่อน'
          )
        ) +
        '</p>';
      return;
    }

    const activeCid = state.graph.activeCommunityId;
    container.innerHTML =
      '<div class="pfb-comm-grid">' +
      list
        .map((c) => {
          if (!c || typeof c !== 'object') return '';
          const cid = parseOptionalFinite(c.id);
          if (cid === null) return '';
          const color = communityColor(cid);
          const isActive = activeCid === cid;
          const summary = isThai() ? c.summary_th || c.summary_en || '' : c.summary_en || c.summary_th || '';
          const entityCount = Array.isArray(c.entity_ids) ? c.entity_ids.length : 0;
          const topEnts = Array.isArray(c.top_entities) ? c.top_entities.slice(0, 5) : [];
          return (
            '<button type="button" class="pfb-comm-card' +
            (isActive ? ' is-active' : '') +
            '" style="--pfb-c:' +
            esc(color) +
            '" data-comm-card="' +
            esc(cid) +
            '" aria-pressed="' +
            (isActive ? 'true' : 'false') +
            '">' +
            '<div class="pfb-comm-title">' +
            '<span>' +
            esc(c.title || tr('Community #', 'ชุมชน #') + cid) +
            '</span>' +
            '<span class="pfb-score-pill">' +
            esc(fmtInt(entityCount)) +
            ' ' +
            esc(tr('nodes', 'โหนด')) +
            '</span>' +
            '</div>' +
            (summary ? '<div class="pfb-comm-summary">' + esc(summary) + '</div>' : '') +
            '<div class="pfb-chip-row">' +
            topEnts.map((e) => '<span class="pfb-chip">' + esc(e) + '</span>').join('') +
            '</div>' +
            '</button>'
          );
        })
        .join('') +
      '</div>';
  }

  function renderPathResult(res) {
    const box = document.getElementById('graph-path-result');
    if (!box) return;
    if (!res) {
      box.innerHTML = '';
      return;
    }

    const explanation = isThai()
      ? res.explanation_th || res.explanation_en || ''
      : res.explanation_en || res.explanation_th || '';

    if (!res.found) {
      box.innerHTML =
        '<div class="pfb-path-box pfb-path-miss">' +
        '<strong>' +
        esc(tr('No path found', 'ไม่พบเส้นทางเชื่อมโยง')) +
        '</strong> — ' +
        esc(explanation || tr('Try increasing max hops or checking entity names.', 'ลองเพิ่มจำนวนขั้นหรือตรวจสอบชื่อเอนทิตี')) +
        '</div>';
      return;
    }

    const ents = Array.isArray(res.entities) ? res.entities : [];
    const edges = Array.isArray(res.edges) ? res.edges : [];
    const chain = [];
    for (let i = 0; i < ents.length; i += 1) {
      const ent = ents[i];
      chain.push(
        '<button type="button" class="pfb-chip pfb-chip-btn" data-graph-jump="' +
          esc(ent.id) +
          '">' +
          esc((i + 1) + '. ' + (ent.name || ent.label || ent.id)) +
          '</button>'
      );
      if (i < edges.length) {
        chain.push('<span class="pfb-path-rel">→ ' + esc(edges[i].relation || 'link') + ' →</span>');
      }
    }

    box.innerHTML =
      '<div class="pfb-path-box pfb-path-found">' +
      '<div><strong>' +
      esc(tr('Shortest Path', 'เส้นทางที่สั้นที่สุด')) +
      ' (' +
      esc(fmtInt(res.hops)) +
      ' ' +
      esc(tr('hops', 'ขั้น')) +
      '):</strong> ' +
      esc(explanation) +
      '</div>' +
      (chain.length ? '<div class="pfb-path-chain">' + chain.join('') + '</div>' : '') +
      '</div>';
  }

  async function loadGraphSnapshot() {
    if (!isLiveMode()) {
      state.graph.health = null;
      renderGraphHealthBar();
      renderGraphCanvas();
      renderNodeInspector(null);
      renderCommunitiesList();
      return null;
    }

    const maxNodesEl = byId('graph-max-nodes', 'brain-graph-max-nodes');
    const entityTypeEl = byId('graph-entity-type', 'brain-graph-entity-type', 'graph-filter-type');
    const commFilterEl = byId('graph-filter-community', 'graph-community-filter', 'brain-graph-community');

    const params = new URLSearchParams();
    const maxNodes = maxNodesEl && maxNodesEl.value ? parseInt(maxNodesEl.value, 10) : 150;
    if (Number.isFinite(maxNodes) && maxNodes > 0) {
      params.set('max_nodes', String(Math.min(500, Math.max(10, maxNodes))));
    }
    const entityType = entityTypeEl ? String(entityTypeEl.value || '').trim() : '';
    if (entityType && entityType !== 'all') {
      params.set('entity_type', entityType);
    }
    const commVal = commFilterEl ? String(commFilterEl.value || '').trim() : '';
    if (commVal !== '' && commVal !== 'all') {
      params.set('community_id', commVal);
    }

    abortQuietly(state.graph.snapshotAbort);
    const ctrl = makeAbortController();
    state.graph.snapshotAbort = ctrl;
    const seq = ++state.graph.snapshotSeq;

    state.graph.loading = true;
    renderGraphCanvas();

    try {
      const fetchOpts = ctrl ? { signal: ctrl.signal } : undefined;
      const data = await apiJson('/api/graph/snapshot?' + params.toString(), fetchOpts);
      if (seq !== state.graph.snapshotSeq) return null;
      state.graph.loading = false;
      normalizeGraphSnapshot(data);
      renderGraphHealthBar();
      updateGraphStatsBar();
      renderGraphCanvas();
      renderNodeInspector(state.graph.selectedId ? state.graph.nodeMap.get(state.graph.selectedId) : null);
      renderCommunitiesList();
      return data;
    } catch (err) {
      if (seq !== state.graph.snapshotSeq || isAbortError(err)) return null;
      state.graph.loading = false;
      renderGraphCanvas();
      if (!(err && err.isNetwork)) {
        toast(
          tr('Failed to load Knowledge Graph: ', 'โหลดกราฟความรู้ไม่สำเร็จ: ') + errMsg(err),
          'error'
        );
      }
      return null;
    }
  }

  async function runGraphPathFinder() {
    if (!guardLiveMode()) return;
    const fromEl = byId('graph-path-from', 'brain-path-from');
    const toEl = byId('graph-path-to', 'brain-path-to');
    const hopsEl = byId('graph-path-hops', 'brain-path-hops');
    const btn = byId('btn-graph-find-path', 'btn-graph-path');

    const from = fromEl ? fromEl.value.trim() : '';
    const to = toEl ? toEl.value.trim() : '';
    if (!from || !to) {
      toast(
        tr('Enter both start and target entity names to find a path.', 'กรุณาระบุชื่อเอนทิตีต้นทางและปลายทาง'),
        'warn'
      );
      return;
    }

    const hops = hopsEl && hopsEl.value ? Math.min(4, Math.max(1, parseInt(hopsEl.value, 10) || 4)) : 4;
    const params = new URLSearchParams({ from, to, max_hops: String(hops) });

    abortQuietly(state.graph.pathAbort);
    const ctrl = makeAbortController();
    state.graph.pathAbort = ctrl;
    const seq = ++state.graph.pathSeq;
    setBusy(btn, true, tr('Finding…', 'กำลังค้นหา…'));

    try {
      const fetchOpts = ctrl ? { signal: ctrl.signal } : undefined;
      const res = await apiJson('/api/graph/path?' + params.toString(), fetchOpts);
      if (seq !== state.graph.pathSeq) return;
      const g = state.graph;
      g.pathResult = res;
      g.pathNodeIds.clear();
      g.pathEdgeKeys.clear();
      g.pathOrder.clear();

      if (res && res.found && Array.isArray(res.entities)) {
        res.entities.forEach((ent, idx) => {
          g.pathNodeIds.add(ent.id);
          g.pathOrder.set(ent.id, idx + 1);
        });
        if (Array.isArray(res.edges)) {
          res.edges.forEach((edge) => {
            const s = edge.source || edge.source_id;
            const t = edge.target || edge.target_id;
            if (s && t) g.pathEdgeKeys.add(edgeUndirectedKey(s, t));
          });
        }
        // Center camera on midpoint of highlighted path if nodes exist in snapshot
        const visiblePathNodes = res.entities
          .map((e) => g.nodeMap.get(e.id))
          .filter((n) => n && Number.isFinite(n.x) && Number.isFinite(n.y));
        if (visiblePathNodes.length > 0) {
          let sx = 0;
          let sy = 0;
          visiblePathNodes.forEach((n) => {
            sx += n.x;
            sy += n.y;
          });
          const mid = { x: sx / visiblePathNodes.length, y: sy / visiblePathNodes.length };
          centerCanvasOnNode(mid, 1.25);
        }
      }
      renderPathResult(res);
      renderGraphCanvas();
    } catch (err) {
      if (seq !== state.graph.pathSeq || isAbortError(err)) return;
      toast(tr('Path search failed: ', 'ค้นหาเส้นทางไม่สำเร็จ: ') + errMsg(err), 'error');
    } finally {
      if (seq === state.graph.pathSeq) {
        setBusy(btn, false);
      }
    }
  }

  function clearPathHighlight() {
    const g = state.graph;
    abortQuietly(g.pathAbort);
    g.pathAbort = null;
    g.pathSeq += 1;
    g.pathResult = null;
    g.pathNodeIds.clear();
    g.pathEdgeKeys.clear();
    g.pathOrder.clear();
    renderPathResult(null);
    renderGraphCanvas();
  }

  async function exportGraphMermaid() {
    if (!guardLiveMode()) return;
    const btn = document.getElementById('btn-graph-export-mermaid');
    const maxNodesEl = byId('graph-max-nodes', 'brain-graph-max-nodes');
    const maxNodes = maxNodesEl && maxNodesEl.value ? Math.min(120, Math.max(10, parseInt(maxNodesEl.value, 10) || 60)) : 60;
    await withBusyLock('graph-export-mermaid', btn, tr('Exporting…', 'กำลังส่งออก…'), async () => {
      try {
        const text = await apiText('/api/graph/export/mermaid?max_nodes=' + maxNodes);
        downloadTextFile('panyaforge-knowledge-graph.mmd', text, 'text/plain;charset=utf-8');
        await copyToClipboard(
          text,
          tr('Mermaid diagram downloaded & copied to clipboard!', 'ดาวน์โหลดและคัดลอกไดอะแกรม Mermaid แล้ว!')
        );
      } catch (err) {
        toast(tr('Mermaid export failed: ', 'ส่งออก Mermaid ไม่สำเร็จ: ') + err.message, 'error');
      }
    });
  }

  async function exportGraphGraphml() {
    if (!guardLiveMode()) return;
    const btn = document.getElementById('btn-graph-export-graphml');
    await withBusyLock('graph-export-graphml', btn, tr('Exporting…', 'กำลังส่งออก…'), async () => {
      try {
        const xml = await apiText('/api/graph/export/graphml');
        downloadTextFile('panyaforge-knowledge-graph.graphml', xml, 'application/xml;charset=utf-8');
        toast(
          tr('GraphML exported (ready for Gephi, Cytoscape, NetworkX).', 'ส่งออกไฟล์ GraphML สำเร็จ (พร้อมเปิดใน Gephi / Cytoscape / NetworkX)'),
          'success'
        );
      } catch (err) {
        toast(tr('GraphML export failed: ', 'ส่งออก GraphML ไม่สำเร็จ: ') + err.message, 'error');
      }
    });
  }

  function bindGraphCanvasEvents() {
    const canvas = document.getElementById('brain-graph-canvas');
    if (!canvas || canvas.dataset.pfGraphBound === '1') return;
    canvas.dataset.pfGraphBound = '1';
    if (!canvas.hasAttribute('tabindex')) canvas.setAttribute('tabindex', '0');

    const getLocalXY = (evt) => {
      const rect = canvas.getBoundingClientRect();
      if (!Number.isFinite(rect.width) || !Number.isFinite(rect.height) || rect.width <= 0 || rect.height <= 0) {
        return null;
      }
      return [evt.clientX - rect.left, evt.clientY - rect.top];
    };

    canvas.addEventListener('pointerdown', (evt) => {
      if (evt.button !== 0) return;
      const g = state.graph;
      const pos = getLocalXY(evt);
      if (!pos) return;
      g.dragging = true;
      g.dragMoved = false;
      g.dragStartX = pos[0];
      g.dragStartY = pos[1];
      g.dragPanStartX = Number.isFinite(g.panX) ? g.panX : 0;
      g.dragPanStartY = Number.isFinite(g.panY) ? g.panY : 0;
      canvas.style.cursor = 'grabbing';
      if (canvas.setPointerCapture) {
        try {
          canvas.setPointerCapture(evt.pointerId);
        } catch (_e) {
          // Ignore if unsupported.
        }
      }
    });

    canvas.addEventListener('pointermove', (evt) => {
      const g = state.graph;
      const pos = getLocalXY(evt);
      if (!pos) return;
      g.lastPointerX = pos[0];
      g.lastPointerY = pos[1];

      if (g.dragging) {
        const dx = pos[0] - g.dragStartX;
        const dy = pos[1] - g.dragStartY;
        if (Math.hypot(dx, dy) > 4) g.dragMoved = true;
        g.panX = g.dragPanStartX + dx;
        g.panY = g.dragPanStartY + dy;
        showGraphTooltip(null, 0, 0);
        scheduleGraphRender();
        return;
      }

      const hit = hitTestNode(pos[0], pos[1]);
      const hitId = hit ? hit.id : null;
      canvas.style.cursor = hit ? 'pointer' : 'grab';
      showGraphTooltip(hit, evt.clientX, evt.clientY);
      if (hitId !== g.hoveredId) {
        g.hoveredId = hitId;
        scheduleGraphRender();
      }
    });

    const endDrag = (evt) => {
      const g = state.graph;
      if (!g.dragging) return;
      g.dragging = false;
      const pos = getLocalXY(evt);
      if (pos && !g.dragMoved) {
        const hit = hitTestNode(pos[0], pos[1]);
        g.selectedId = hit ? hit.id : null;
        renderNodeInspector(hit || null);
        renderGraphCanvas();
      }
      canvas.style.cursor = g.hoveredId ? 'pointer' : 'grab';
    };

    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);
    canvas.addEventListener('pointerleave', () => {
      state.graph.hoveredId = null;
      showGraphTooltip(null, 0, 0);
      scheduleGraphRender();
    });

    canvas.addEventListener(
      'wheel',
      (evt) => {
        evt.preventDefault();
        const g = state.graph;
        const pos = getLocalXY(evt);
        if (!pos) return;
        const before = screenToWorld(pos[0], pos[1]);
        const factor = evt.deltaY < 0 ? 1.16 : 1 / 1.16;
        const curZoom = Number.isFinite(g.zoom) && g.zoom > 0 ? g.zoom : 1;
        g.zoom = Math.max(0.35, Math.min(5.0, curZoom * factor));
        const after = worldToScreen(before[0], before[1]);
        g.panX = (Number.isFinite(g.panX) ? g.panX : 0) + (pos[0] - after[0]);
        g.panY = (Number.isFinite(g.panY) ? g.panY : 0) + (pos[1] - after[1]);
        updateGraphStatsBar();
        scheduleGraphRender();
      },
      { passive: false }
    );

    canvas.addEventListener('keydown', (evt) => {
      const g = state.graph;
      const panStep = 40;
      if (evt.key === 'ArrowLeft') {
        evt.preventDefault();
        g.panX += panStep;
        renderGraphCanvas();
      } else if (evt.key === 'ArrowRight') {
        evt.preventDefault();
        g.panX -= panStep;
        renderGraphCanvas();
      } else if (evt.key === 'ArrowUp') {
        evt.preventDefault();
        g.panY += panStep;
        renderGraphCanvas();
      } else if (evt.key === 'ArrowDown') {
        evt.preventDefault();
        g.panY -= panStep;
        renderGraphCanvas();
      } else if (evt.key === '+' || evt.key === '=') {
        evt.preventDefault();
        zoomGraph(1.25);
      } else if (evt.key === '-' || evt.key === '_') {
        evt.preventDefault();
        zoomGraph(1 / 1.25);
      } else if (evt.key === '0' || evt.key === 'r' || evt.key === 'R') {
        evt.preventDefault();
        resetGraphView();
      } else if (evt.key === 'Enter') {
        evt.preventDefault();
        if (!g.nodes.length) return;
        const curIdx = g.selectedId ? g.nodes.findIndex((n) => n.id === g.selectedId) : -1;
        const nextNode = g.nodes[(curIdx + 1) % g.nodes.length];
        g.selectedId = nextNode.id;
        renderNodeInspector(nextNode);
        centerCanvasOnNode(nextNode, Math.max(1.2, g.zoom));
      } else if (evt.key === 'Escape') {
        g.selectedId = null;
        g.activeCommunityId = null;
        clearPathHighlight();
        renderNodeInspector(null);
        renderCommunitiesList();
        renderGraphCanvas();
      }
    });

    if (typeof ResizeObserver === 'function') {
      const ro = new ResizeObserver(() => {
        const tab = document.getElementById('tab-brain');
        if (tab && tab.classList.contains('active')) {
          scheduleGraphRender();
        }
      });
      ro.observe(canvas);
    }
  }

  function zoomGraph(factor) {
    const g = state.graph;
    const curZoom = Number.isFinite(g.zoom) && g.zoom > 0 ? g.zoom : 1;
    const safeFactor = Number.isFinite(factor) && factor > 0 ? factor : 1;
    g.zoom = Math.max(0.35, Math.min(5.0, curZoom * safeFactor));
    updateGraphStatsBar();
    renderGraphCanvas();
  }

  function resetGraphView() {
    const g = state.graph;
    g.zoom = 1;
    g.panX = 0;
    g.panY = 0;
    g.activeCommunityId = null;
    updateGraphStatsBar();
    renderCommunitiesList();
    renderGraphCanvas();
  }

  function clearGraphEntitySearchResults() {
    if (state.graph.searchTimer) {
      clearTimeout(state.graph.searchTimer);
      state.graph.searchTimer = null;
    }
    abortQuietly(state.graph.searchAbort);
    state.graph.searchAbort = null;
    state.graph.searchSeq += 1;
    state.graph.searchResults = [];
    const box = document.getElementById('graph-entity-search-results');
    if (box) {
      box.innerHTML = '';
      box.hidden = true;
    }
  }

  function renderGraphEntitySearchResults(results, queryText) {
    const box = document.getElementById('graph-entity-search-results');
    if (!box) return;
    const q = String(queryText || '').trim();
    const list = Array.isArray(results) ? results : [];
    if (!q) {
      box.innerHTML = '';
      box.hidden = true;
      return;
    }
    if (!list.length) {
      box.hidden = false;
      box.innerHTML =
        '<div class="pfb-ac-list"><div class="pfb-muted" style="padding:4px 6px">' +
        esc(tr('No matching entities found.', 'ไม่พบเอนทิตีที่ตรงกัน')) +
        '</div></div>';
      return;
    }

    box.hidden = false;
    box.innerHTML =
      '<div class="pfb-ac-list">' +
      list
        .map((ent) => {
          const id = String(ent.id || '');
          const name = String(ent.name || ent.label || id);
          const etype = String(ent.entity_type || 'concept').toLowerCase();
          const deg = Number(ent.degree || 0);
          const pr = Number(ent.pagerank || 0);
          const cid = ent.community_id === null || ent.community_id === undefined ? null : Number(ent.community_id);
          return (
            '<button type="button" class="pfb-ac-item" role="option" data-graph-ac-id="' +
            esc(id) +
            '" data-graph-ac-name="' +
            esc(name) +
            '">' +
            '<span class="pfb-ac-name">' +
            '<span class="pfb-chip-dot" style="background:' +
            esc(entityTypeColor(etype)) +
            '"></span>' +
            '<span>' +
            esc(name) +
            '</span>' +
            '</span>' +
            '<span class="pfb-ac-meta">' +
            '<span>' +
            esc(etype) +
            '</span>' +
            '<span>deg ' +
            esc(fmtInt(deg)) +
            '</span>' +
            '<span>PR ' +
            esc(fmtFloat(pr, 3)) +
            '</span>' +
            (cid !== null && Number.isFinite(cid) ? '<span>C' + esc(cid) + '</span>' : '') +
            '</span>' +
            '</button>'
          );
        })
        .join('') +
      '</div>';
  }

  function selectAndFocusGraphEntity(entityId, entityName, entityObj) {
    const g = state.graph;
    const idStr = String(entityId || '');
    const nameLower = String(entityName || '').trim().toLowerCase();

    let node = idStr ? g.nodeMap.get(idStr) : null;
    if (!node && nameLower) {
      node = g.nodes.find((n) => n.label.toLowerCase() === nameLower);
    }

    const inputEl = document.getElementById('graph-entity-search');
    if (inputEl && (node ? node.label : entityName)) {
      inputEl.value = node ? node.label : String(entityName);
      g.searchTerm = inputEl.value;
    }
    clearGraphEntitySearchResults();

    if (node) {
      if (g.activeCommunityId !== null && node.community_id !== g.activeCommunityId) {
        g.activeCommunityId = null;
        renderCommunitiesList();
      }
      g.selectedId = node.id;
      renderNodeInspector(node);
      centerCanvasOnNode(node, Math.max(1.5, g.zoom));
      const canvas = document.getElementById('brain-graph-canvas');
      if (canvas && canvas.scrollIntoView) {
        canvas.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
      return true;
    }

    if (entityObj && typeof entityObj === 'object') {
      const fallbackNode = {
        id: idStr || String(entityObj.id || ''),
        label: String(entityObj.name || entityObj.label || entityName || idStr),
        entity_type: String(entityObj.entity_type || 'concept').toLowerCase(),
        community_id:
          entityObj.community_id === null || entityObj.community_id === undefined
            ? null
            : Number(entityObj.community_id),
        pagerank: Number(entityObj.pagerank || 0),
        degree: Number(entityObj.degree || 0),
        mention_count: Number(entityObj.mention_count || 0),
        description: String(entityObj.description || ''),
        aliases: Array.isArray(entityObj.aliases) ? entityObj.aliases.map(String) : [],
      };
      renderNodeInspector(fallbackNode);
      toast(
        tr(
          'Entity inspected — increase Max Nodes or clear filters to center it on the canvas.',
          'แสดงรายละเอียดเอนทิตีแล้ว — เพิ่ม Max Nodes หรือล้างตัวกรองเพื่อแสดงบนกราฟ'
        ),
        'info'
      );
      return false;
    }

    toast(
      tr(
        'Entity is outside the current graph view — increase Max Nodes or clear filters.',
        'เอนทิตีนี้อยู่นอกมุมมองกราฟปัจจุบัน — ลองเพิ่ม Max Nodes หรือล้างตัวกรอง'
      ),
      'info'
    );
    return false;
  }

  function scheduleGraphEntitySearch(rawQuery) {
    const g = state.graph;
    const q = String(rawQuery || '').trim();
    g.searchTerm = String(rawQuery || '');
    scheduleGraphRender();

    if (g.searchTimer) {
      clearTimeout(g.searchTimer);
      g.searchTimer = null;
    }
    abortQuietly(g.searchAbort);
    g.searchAbort = null;

    if (!q) {
      clearGraphEntitySearchResults();
      return;
    }

    if (!isLiveMode()) {
      g.searchSeq += 1;
      const qLower = q.toLowerCase();
      const localMatches = g.nodes
        .filter(
          (n) =>
            n.label.toLowerCase().includes(qLower) ||
            n.aliases.some((a) => a.toLowerCase().includes(qLower))
        )
        .slice(0, 8);
      g.searchResults = localMatches;
      renderGraphEntitySearchResults(localMatches, q);
      return;
    }

    const seq = ++g.searchSeq;
    g.searchTimer = setTimeout(async () => {
      g.searchTimer = null;
      if (seq !== state.graph.searchSeq) return;
      const ctrl = makeAbortController();
      state.graph.searchAbort = ctrl;
      try {
        const fetchOpts = ctrl ? { signal: ctrl.signal } : undefined;
        const data = await apiJson(
          '/api/graph/search?q=' + encodeURIComponent(q) + '&limit=8',
          fetchOpts
        );
        if (seq !== state.graph.searchSeq) return;
        const entities = Array.isArray(data && data.entities) ? data.entities : [];
        state.graph.searchResults = entities;
        renderGraphEntitySearchResults(entities, q);
      } catch (err) {
        if (seq !== state.graph.searchSeq || isAbortError(err)) return;
        clearGraphEntitySearchResults();
      }
    }, 200);
  }

  // --- Ingest & 1-Click Sync ------------------------------------------------

  function parseIngestPaths() {
    const el = document.getElementById('brain-ingest-paths');
    if (!el || !el.value) return [];
    return el.value
      .split(/[\n,]+/)
      .map((s) => s.trim())
      .filter(Boolean);
  }

  function renderIngestReport(resp) {
    const box = byId('brain-ingest-status', 'brain-ingest-report', 'brain-ingest-result');
    if (!box) return;
    if (!resp || !resp.report) {
      box.innerHTML = '';
      return;
    }

    const r = resp.report;
    const rag = resp.rag_stats;
    const gr = resp.graph_report;

    const warningsHtml =
      Array.isArray(r.warnings) && r.warnings.length
        ? '<ul class="pfb-warn-list">' +
          r.warnings.slice(0, 8).map((w) => '<li>' + esc(w) + '</li>').join('') +
          '</ul>'
        : '';

    box.innerHTML =
      '<div class="pfb-kpi-grid">' +
      '<div class="pfb-kpi pfb-kpi-ok"><div class="pfb-kpi-label">' +
      esc(tr('Docs Total', 'เอกสารทั้งหมด')) +
      '</div><div class="pfb-kpi-val">' +
      esc(fmtInt(r.documents_total)) +
      '</div><div class="pfb-kpi-sub">+' +
      esc(fmtInt(r.documents_added)) +
      ' ' +
      esc(tr('new', 'ใหม่')) +
      ' · ' +
      esc(fmtInt(r.documents_updated)) +
      ' ' +
      esc(tr('upd', 'อัปเดต')) +
      '</div></div>' +
      '<div class="pfb-kpi"><div class="pfb-kpi-label">' +
      esc(tr('Chunks', 'ชิ้นส่วนข้อความ')) +
      '</div><div class="pfb-kpi-val">' +
      esc(fmtInt(rag ? rag.chunks_indexed : r.chunks_total)) +
      '</div><div class="pfb-kpi-sub">' +
      esc(rag ? tr('Vocab ', 'คำศัพท์ ') + fmtInt(rag.vocab_size) : tr('Stored', 'จัดเก็บแล้ว')) +
      '</div></div>' +
      '<div class="pfb-kpi"><div class="pfb-kpi-label">' +
      esc(tr('Sources', 'แหล่งข้อมูล')) +
      '</div><div class="pfb-kpi-val">' +
      esc(fmtInt((r.sessions_ingested || 0) + (r.memories_ingested || 0) + (r.files_ingested || 0) + (r.ocr_asr_ingested || 0))) +
      '</div><div class="pfb-kpi-sub">' +
      esc(
        fmtInt(r.sessions_ingested) +
          ' sess · ' +
          fmtInt(r.files_ingested) +
          ' files · ' +
          fmtInt(r.memories_ingested) +
          ' mem'
      ) +
      '</div></div>' +
      (gr
        ? '<div class="pfb-kpi pfb-kpi-ok"><div class="pfb-kpi-label">' +
          esc(tr('Knowledge Graph', 'กราฟความรู้')) +
          '</div><div class="pfb-kpi-val">' +
          esc(fmtInt(gr.entities_count)) +
          '</div><div class="pfb-kpi-sub">' +
          esc(fmtInt(gr.edges_count) + ' edges · ' + fmtInt(gr.communities_count) + ' comm') +
          '</div></div>'
        : '') +
      '<div class="pfb-kpi' +
      (r.pii_redactions > 0 ? ' pfb-kpi-warn' : '') +
      '"><div class="pfb-kpi-label">' +
      esc(tr('PII Redacted', 'ปิดบังข้อมูลส่วนตัว')) +
      '</div><div class="pfb-kpi-val">' +
      esc(fmtInt(r.pii_redactions)) +
      '</div><div class="pfb-kpi-sub">' +
      esc(fmtInt(r.elapsed_ms) + ' ms') +
      '</div></div>' +
      '</div>' +
      warningsHtml;
  }

  async function runBrainIngest(syncAll) {
    if (!guardLiveMode()) return;
    if (state.inFlight.has('brain-ingest')) return;
    const btnIngest = document.getElementById('btn-brain-ingest');
    const btnSyncAll = document.getElementById('btn-brain-sync-all');
    const btn = syncAll ? btnSyncAll : btnIngest;
    const paths = parseIngestPaths();
    const nsEl = byId('brain-ingest-namespace', 'brain-namespace');
    const sessEl = byId('brain-ingest-sessions');
    const memEl = byId('brain-ingest-memories');
    const mediaEl = byId('brain-ingest-ocr-asr', 'brain-ingest-media');
    const piiEl = byId('brain-ingest-redact-pii');
    const forceEl = byId('brain-ingest-force');

    const payload = {
      namespace: (nsEl && nsEl.value.trim()) || 'default',
      paths,
      include_sessions: syncAll ? true : sessEl ? Boolean(sessEl.checked) : true,
      include_memories: syncAll ? true : memEl ? Boolean(memEl.checked) : true,
      include_ocr_asr: syncAll ? true : mediaEl ? Boolean(mediaEl.checked) : true,
      redact_pii: piiEl ? Boolean(piiEl.checked) : true,
      force_reindex: forceEl ? Boolean(forceEl.checked) : false,
      auto_index_rag: true,
      auto_build_graph: true,
    };

    if (!syncAll && paths.length === 0 && !payload.include_sessions && !payload.include_memories && !payload.include_ocr_asr) {
      toast(
        tr('Enter at least one local file/folder path or enable session/memory sync.', 'กรุณาระบุพาธไฟล์/โฟลเดอร์ หรือเปิดซิงก์เซสชัน/ความจำ'),
        'warn'
      );
      return;
    }

    await withBusyLock(
      'brain-ingest',
      btn,
      tr('Syncing & Indexing…', 'กำลังซิงก์และสร้างดัชนี…'),
      async () => {
        try {
          const resp = await apiJson('/api/brain/ingest', { method: 'POST', body: payload });
          state.ingestReport = resp;
          renderIngestReport(resp);
          const r = resp && resp.report ? resp.report : {};
          toast(
            tr(
              'Second Brain synced: ' + fmtInt(r.documents_total) + ' docs, ' + fmtInt(r.chunks_total) + ' chunks.',
              'ซิงก์ Second Brain สำเร็จ: ' + fmtInt(r.documents_total) + ' เอกสาร, ' + fmtInt(r.chunks_total) + ' ชิ้นส่วน'
            ),
            'success'
          );
          await Promise.all([loadOverview(), loadReadiness(), loadGraphSnapshot(), loadMemories(), loadTimeline()]);
          try {
            global.dispatchEvent(new CustomEvent('pf:overview-refresh'));
          } catch (_e) {
            // Ignore in restricted environments.
          }
        } catch (err) {
          const box = byId('brain-ingest-status', 'brain-ingest-report', 'brain-ingest-result');
          if (box) box.innerHTML = '<div class="pfb-err">' + esc(errMsg(err)) + '</div>';
          toast(tr('Ingest failed: ', 'นำเข้าข้อมูลไม่สำเร็จ: ') + errMsg(err), 'error');
        }
      },
      [btnIngest, btnSyncAll]
    );
  }

  // --- Hybrid RAG & GraphRAG Playground -------------------------------------

  function highlightTermsSafe(text, terms) {
    const raw = String(text == null ? '' : text);
    if (!raw || !Array.isArray(terms) || !terms.length) return esc(raw);
    const cleanTerms = terms
      .map((t) => String(t || '').trim())
      .filter((t) => t.length >= 2)
      .slice(0, 10)
      .sort((a, b) => b.length - a.length);
    if (!cleanTerms.length) return esc(raw);
    const escapedRe = cleanTerms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    try {
      const re = new RegExp(escapedRe.join('|'), 'gi');
      let out = '';
      let lastIdx = 0;
      let match;
      while ((match = re.exec(raw)) !== null) {
        if (match[0].length === 0) {
          re.lastIndex += 1;
          continue;
        }
        if (match.index > lastIdx) {
          out += esc(raw.slice(lastIdx, match.index));
        }
        out += '<mark>' + esc(match[0]) + '</mark>';
        lastIdx = match.index + match[0].length;
      }
      if (lastIdx < raw.length) {
        out += esc(raw.slice(lastIdx));
      }
      return out;
    } catch (_e) {
      return esc(raw);
    }
  }

  function renderRagResults(resp, isGraph) {
    const metaEl = document.getElementById('brain-rag-meta');
    const synthEl = document.getElementById('brain-rag-synthesis');
    const resultsEl = document.getElementById('brain-rag-results');
    const packedEl = document.getElementById('brain-rag-packed');

    if (!resp) {
      if (metaEl) metaEl.innerHTML = '';
      if (synthEl) synthEl.innerHTML = '';
      if (resultsEl) {
        resultsEl.innerHTML =
          '<p class="empty-state">' +
          esc(tr('Ask a question to search across your Hybrid RAG index and Knowledge Graph.', 'พิมพ์คำถามเพื่อค้นหาใน Hybrid RAG และกราฟความรู้')) +
          '</p>';
      }
      if (packedEl) {
        if ('value' in packedEl) packedEl.value = '';
        else packedEl.textContent = '';
      }
      state.lastPackedContext = '';
      return;
    }

    const packed = resp.packed_context || {};
    const hits = isGraph
      ? Array.isArray(resp.supporting_chunks)
        ? resp.supporting_chunks
        : []
      : Array.isArray(resp.hits)
        ? resp.hits
        : [];
    state.lastPackedContext = String(packed.text || '');

    if (metaEl) {
      const badges = [
        '<span class="pfb-chip">' + esc(tr('Mode', 'โหมด')) + ': <strong>' + esc(resp.mode || (isGraph ? 'graph_hybrid' : 'hybrid')) + '</strong></span>',
        '<span class="pfb-chip">' + esc(fmtInt(resp.elapsed_ms)) + ' ms</span>',
        '<span class="pfb-chip">' + esc(fmtInt(hits.length)) + ' ' + esc(tr('citations', 'แหล่งอ้างอิง')) + '</span>',
        '<span class="pfb-chip">' +
          esc(tr('Tokens', 'โทเค็น')) +
          ': ' +
          esc(fmtInt(packed.token_estimate || 0)) +
          ' / ' +
          esc(fmtInt(packed.budget_tokens || 2048)) +
          '</span>',
      ];
      if (isGraph) {
        badges.push(
          '<span class="pfb-chip">' +
            esc(fmtInt((resp.matched_entities || []).length)) +
            ' ' +
            esc(tr('entities', 'เอนทิตี')) +
            '</span>'
        );
        badges.push(
          '<span class="pfb-chip">' +
            esc(fmtInt((resp.matched_communities || []).length)) +
            ' ' +
            esc(tr('communities', 'ชุมชน')) +
            '</span>'
        );
      } else if (resp.total_candidates !== undefined) {
        badges.push(
          '<span class="pfb-chip">' +
            esc(fmtInt(resp.total_candidates)) +
            ' ' +
            esc(tr('candidates', 'ผู้สมัคร')) +
            '</span>'
        );
      }
      metaEl.innerHTML = '<div class="pfb-meta-bar">' + badges.join('') + '</div>';
    }

    if (synthEl) {
      if (isGraph) {
        const text = isThai()
          ? resp.synthesis_th || resp.synthesis_en || ''
          : resp.synthesis_en || resp.synthesis_th || '';
        const entChips = Array.isArray(resp.matched_entities) && resp.matched_entities.length
          ? '<div class="pfb-chip-row">' +
            resp.matched_entities
              .slice(0, 12)
              .map(
                (e) =>
                  '<button type="button" class="pfb-chip pfb-chip-btn" data-graph-jump="' +
                  esc(e.id) +
                  '"><span class="pfb-chip-dot" style="background:' +
                  esc(entityTypeColor(e.entity_type)) +
                  '"></span>' +
                  esc(e.name || e.label || e.id) +
                  '</button>'
              )
              .join('') +
            '</div>'
          : '';
        synthEl.innerHTML =
          '<div class="pfb-synth-box">' +
          esc(text || tr('GraphRAG synthesis complete.', 'สรุปผล GraphRAG เสร็จสมบูรณ์')) +
          entChips +
          '</div>';
      } else {
        const summary = hits.length
          ? tr(
              'Retrieved ' +
                fmtInt(hits.length) +
                ' grounded chunks via ' +
                String(resp.mode || 'hybrid').toUpperCase() +
                ' retrieval (' +
                fmtInt(packed.token_estimate || 0) +
                ' est. tokens packed).',
              'ค้นพบชิ้นส่วนข้อความอ้างอิง ' +
                fmtInt(hits.length) +
                ' รายการด้วยโหมด ' +
                String(resp.mode || 'hybrid').toUpperCase() +
                ' (จัดแพ็กบริบทประมาณ ' +
                fmtInt(packed.token_estimate || 0) +
                ' โทเค็น)'
            )
          : tr(
              'No matching chunks found. Try syncing more files or switching to Hybrid / GraphRAG mode.',
              'ไม่พบชิ้นส่วนข้อความที่ตรงกัน ลองซิงก์เอกสารเพิ่มหรือเปลี่ยนเป็นโหมด Hybrid / GraphRAG'
            );
        synthEl.innerHTML = '<div class="pfb-synth-box">' + esc(summary) + '</div>';
      }
    }

    if (resultsEl) {
      if (!hits.length) {
        resultsEl.innerHTML =
          '<p class="empty-state">' +
          esc(tr('No ranked citations returned for this query.', 'ไม่พบแหล่งอ้างอิงสำหรับคำถามนี้')) +
          '</p>';
      } else {
        resultsEl.innerHTML =
          '<div class="pfb-cite-list">' +
          hits
            .map((h, idx) => {
              const chunk = h.chunk || {};
              const citeId = h.citation_id || '[' + (idx + 1) + ']';
              const title = chunk.doc_title || chunk.doc_id || tr('Untitled Document', 'เอกสารไม่มีชื่อ');
              const section = chunk.section ? ' · ' + chunk.section : '';
              const snippetRaw = String(chunk.text || '');
              const snippet = snippetRaw.length > 520 ? snippetRaw.slice(0, 520) + '…' : snippetRaw;
              return (
                '<article class="pfb-cite-card">' +
                '<div class="pfb-cite-head">' +
                '<div class="pfb-cite-title">' +
                '<span class="pfb-cite-id">' +
                esc(citeId) +
                '</span>' +
                '<span>' +
                esc(title) +
                '</span>' +
                (section ? '<span class="pfb-muted">' + esc(section) + '</span>' : '') +
                '</div>' +
                '<div class="pfb-scores">' +
                '<span class="pfb-score-pill"><strong>' +
                esc(fmtFloat(h.score, 4)) +
                '</strong></span>' +
                (Number(h.bm25_score) > 0
                  ? '<span class="pfb-score-pill">BM25 ' + esc(fmtFloat(h.bm25_score, 3)) + '</span>'
                  : '') +
                (Number(h.vector_score) > 0
                  ? '<span class="pfb-score-pill">Vec ' + esc(fmtFloat(h.vector_score, 3)) + '</span>'
                  : '') +
                (Number(h.graph_score) > 0
                  ? '<span class="pfb-score-pill">Graph ' + esc(fmtFloat(h.graph_score, 3)) + '</span>'
                  : '') +
                '</div>' +
                '</div>' +
                '<div class="pfb-chip-row" style="margin-top:0;margin-bottom:6px">' +
                (chunk.source ? '<span class="pfb-chip">' + esc(chunk.source) + '</span>' : '') +
                (chunk.kind ? '<span class="pfb-chip">' + esc(chunk.kind) + '</span>' : '') +
                (chunk.namespace ? '<span class="pfb-chip">ns:' + esc(chunk.namespace) + '</span>' : '') +
                '</div>' +
                '<p class="pfb-cite-body">' +
                highlightTermsSafe(snippet, h.matched_terms) +
                '</p>' +
                '</article>'
              );
            })
            .join('') +
          '</div>';
      }
    }

    if (packedEl) {
      const packedText =
        state.lastPackedContext ||
        tr('(No packed context generated)', '(ยังไม่มีบริบทที่จัดแพ็ก)');
      if ('value' in packedEl) {
        packedEl.value = packedText;
      } else {
        packedEl.textContent = packedText;
      }
    }
  }

  async function runBrainRagQuery() {
    if (!guardLiveMode()) return;
    const queryEl = byId('brain-rag-query', 'brain-query-input');
    const modeEl = byId('brain-rag-mode');
    const topkEl = byId('brain-rag-topk', 'brain-rag-top-k');
    const nsEl = byId('brain-rag-namespace');
    const budgetEl = byId('brain-rag-budget', 'brain-rag-max-tokens');
    const hopsEl = byId('brain-rag-hops');
    const btn = document.getElementById('btn-brain-rag-run');

    const query = queryEl ? queryEl.value.trim() : '';
    if (!query) {
      toast(tr('Enter a query to run Hybrid RAG or GraphRAG.', 'กรุณาพิมพ์คำถามเพื่อค้นหา Hybrid RAG หรือ GraphRAG'), 'warn');
      return;
    }

    const mode = modeEl ? String(modeEl.value || 'hybrid').trim().toLowerCase() : 'hybrid';
    const topK = topkEl && topkEl.value ? Math.min(100, Math.max(1, parseInt(topkEl.value, 10) || 8)) : 8;
    const namespace = nsEl && nsEl.value.trim() ? nsEl.value.trim() : null;
    const maxContextTokens =
      budgetEl && budgetEl.value ? Math.max(256, parseInt(budgetEl.value, 10) || 2048) : 2048;

    const isGraph = GRAPH_MODES.has(mode);
    abortQuietly(state.ragQueryAbort);
    const ctrl = makeAbortController();
    state.ragQueryAbort = ctrl;
    const seq = ++state.ragQuerySeq;

    setBusy(btn, true, tr('Querying…', 'กำลังค้นหา…'));
    try {
      let resp;
      const signalOpt = ctrl ? { signal: ctrl.signal } : {};
      if (isGraph) {
        const graphMode =
          mode === 'graph_local' ? 'local' : mode === 'graph_global' ? 'global' : 'hybrid';
        const maxHops = hopsEl && hopsEl.value ? Math.min(4, Math.max(1, parseInt(hopsEl.value, 10) || 2)) : 2;
        resp = await apiJson(
          '/api/graph/query',
          Object.assign(
            {
              method: 'POST',
              body: {
                query,
                mode: graphMode,
                top_k: topK,
                max_hops: maxHops,
                namespace,
                max_context_tokens: maxContextTokens,
              },
            },
            signalOpt
          )
        );
      } else {
        resp = await apiJson(
          '/api/rag/query',
          Object.assign(
            {
              method: 'POST',
              body: {
                query,
                mode,
                top_k: topK,
                namespace,
                max_context_tokens: maxContextTokens,
              },
            },
            signalOpt
          )
        );
      }
      if (seq !== state.ragQuerySeq) return;
      state.ragResponse = resp;
      state.ragIsGraph = isGraph;
      renderRagResults(resp, isGraph);
    } catch (err) {
      if (seq !== state.ragQuerySeq || isAbortError(err)) return;
      const resultsEl = document.getElementById('brain-rag-results');
      if (resultsEl) resultsEl.innerHTML = '<div class="pfb-err">' + esc(errMsg(err)) + '</div>';
      toast(tr('Query failed: ', 'ค้นหาไม่สำเร็จ: ') + errMsg(err), 'error');
    } finally {
      if (seq === state.ragQuerySeq) {
        state.ragQueryAbort = null;
        setBusy(btn, false);
      }
    }
  }

  function clearRagSuggestPills() {
    if (state.ragSuggestTimer) {
      clearTimeout(state.ragSuggestTimer);
      state.ragSuggestTimer = null;
    }
    abortQuietly(state.ragSuggestAbort);
    state.ragSuggestAbort = null;
    state.ragSuggestSeq += 1;
    state.ragSuggestions = [];
    const box = document.getElementById('brain-rag-suggest-pills');
    if (box) {
      box.innerHTML = '';
      box.hidden = true;
    }
  }

  function renderRagSuggestPills() {
    const box = document.getElementById('brain-rag-suggest-pills');
    if (!box) return;
    const items = Array.isArray(state.ragSuggestions) ? state.ragSuggestions : [];
    if (!isLiveMode() || !items.length) {
      box.innerHTML = '';
      box.hidden = true;
      return;
    }

    box.hidden = false;
    box.innerHTML =
      '<div class="pfb-suggest-row" role="group" aria-label="' +
      esc(tr('Suggested query terms', 'คำค้นหาแนะนำ')) +
      '">' +
      '<span class="pfb-suggest-label">' +
      esc(tr('Suggest', 'แนะนำ')) +
      '</span>' +
      items
        .map((item) => {
          const term = String((item && item.term) || '');
          const df = Number((item && item.doc_freq) || 0);
          if (!term) return '';
          return (
            '<button type="button" class="pfb-chip pfb-chip-btn pfb-rag-pill" data-rag-suggest-term="' +
            esc(term) +
            '">' +
            '<span>' +
            esc(term) +
            '</span>' +
            (df > 0 ? '<small class="pfb-muted">' + esc(fmtInt(df)) + '</small>' : '') +
            '</button>'
          );
        })
        .join('') +
      '</div>';
  }

  function applyRagSuggestTerm(term) {
    const clean = String(term || '').trim();
    if (!clean) return;
    const queryEl = byId('brain-rag-query', 'brain-query-input');
    if (!queryEl) return;

    const raw = String(queryEl.value || '');
    if (!raw.trim()) {
      queryEl.value = clean + ' ';
    } else if (/\s$/.test(raw)) {
      queryEl.value = raw + clean + ' ';
    } else {
      queryEl.value = raw.replace(/\S+$/, clean) + ' ';
    }
    queryEl.focus();
    try {
      const len = queryEl.value.length;
      queryEl.setSelectionRange(len, len);
    } catch (_e) {
      // Ignore unsupported input types.
    }
    clearRagSuggestPills();
  }

  function scheduleRagSuggest(rawInput) {
    if (state.ragSuggestTimer) {
      clearTimeout(state.ragSuggestTimer);
      state.ragSuggestTimer = null;
    }
    abortQuietly(state.ragSuggestAbort);
    state.ragSuggestAbort = null;

    if (!isLiveMode()) {
      clearRagSuggestPills();
      return;
    }

    const raw = String(rawInput || '');
    if (!raw.trim() || /\s$/.test(raw)) {
      clearRagSuggestPills();
      return;
    }

    const tokens = raw.trim().split(/\s+/);
    const prefix = tokens[tokens.length - 1] || '';
    if (!prefix) {
      clearRagSuggestPills();
      return;
    }

    const seq = ++state.ragSuggestSeq;
    state.ragSuggestTimer = setTimeout(async () => {
      state.ragSuggestTimer = null;
      if (seq !== state.ragSuggestSeq) return;
      const ctrl = makeAbortController();
      state.ragSuggestAbort = ctrl;
      try {
        const fetchOpts = ctrl ? { signal: ctrl.signal } : undefined;
        const data = await apiJson(
          '/api/rag/suggest?prefix=' + encodeURIComponent(prefix) + '&limit=8',
          fetchOpts
        );
        if (seq !== state.ragSuggestSeq) return;
        const suggestions = Array.isArray(data && data.suggestions) ? data.suggestions : [];
        state.ragSuggestions = suggestions;
        renderRagSuggestPills();
      } catch (err) {
        if (seq !== state.ragSuggestSeq || isAbortError(err)) return;
        clearRagSuggestPills();
      }
    }, 200);
  }

  // --- Cross-AI Memory Vault & Timeline -------------------------------------

  function renderMemoriesList() {
    const listEl = document.getElementById('brain-mem-list');
    if (!listEl) return;
    const items = state.memories || [];
    if (!items.length) {
      listEl.innerHTML =
        '<p class="empty-state">' +
        esc(
          state.memoryRecallMode
            ? tr('No memories matched your recall query.', 'ไม่พบความจำที่ตรงกับคำค้นหา')
            : tr('No saved memories yet. Add a durable fact, decision, or preference above.', 'ยังไม่มีความจำที่บันทึกไว้ เพิ่มข้อเท็จจริง การตัดสินใจ หรือกฎส่วนตัวด้านบน')
        ) +
        '</p>';
      return;
    }

    listEl.innerHTML =
      '<div class="pfb-mem-list">' +
      items
        .map((entry) => {
          const item = entry && entry.item ? entry.item : entry;
          const score = entry && entry.item ? entry.score : null;
          if (!item || !item.id) return '';
          const tags = Array.isArray(item.tags) ? item.tags : [];
          const isEditing = state.editingMemoryId === item.id;
          const rawQuote =
            item.metadata && typeof item.metadata === 'object' ? ownGet(item.metadata, 'quote') : '';
          const hasQuote = typeof rawQuote === 'string' && rawQuote.trim().length > 0;
          const quoteVer = ownGet(state.quoteVerification, String(item.id));
          let quoteBadgeHtml = '';
          if (quoteVer && typeof quoteVer === 'object') {
            const isVerified = Boolean(quoteVer.verified);
            const badgeText = isVerified ? '[VERIFIED]' : '[DRIFT]';
            const tipParts = [];
            if (quoteVer.match_kind) tipParts.push(String(quoteVer.match_kind));
            if (quoteVer.matched_source) tipParts.push(String(quoteVer.matched_source));
            if (!isVerified && quoteVer.warning) tipParts.push(String(quoteVer.warning));
            quoteBadgeHtml =
              '<span class="pfb-chip pfb-quote-badge ' +
              (isVerified ? 'is-verified' : 'is-drift') +
              '" data-mem-quote-badge="' +
              esc(item.id) +
              '"' +
              (tipParts.length ? ' title="' + esc(tipParts.join(' · ')) + '"' : '') +
              '>' +
              esc(badgeText) +
              '</span>';
          }
          const currentKind = String(item.kind || 'semantic');
          const kindList = MEMORY_KINDS.includes(currentKind)
            ? MEMORY_KINDS
            : [currentKind].concat(MEMORY_KINDS);
          const editFormHtml = isEditing
            ? '<div class="pfb-mem-edit-form" data-mem-edit-form="' +
              esc(item.id) +
              '">' +
              '<div class="pfb-mem-edit-grid">' +
              '<div class="pfb-mem-edit-field">' +
              '<label>' +
              esc(tr('Title', 'หัวข้อ')) +
              '</label>' +
              '<input type="text" data-edit-field="title" value="' +
              esc(item.title || '') +
              '" placeholder="' +
              esc(tr('Optional memory title', 'หัวข้อความจำ (ไม่บังคับ)')) +
              '">' +
              '</div>' +
              '<div class="pfb-mem-edit-field">' +
              '<label>' +
              esc(tr('Kind', 'ประเภท')) +
              '</label>' +
              '<select data-edit-field="kind">' +
              kindList
                .map(
                  (k) =>
                    '<option value="' +
                    esc(k) +
                    '"' +
                    (k === currentKind ? ' selected' : '') +
                    '>' +
                    esc(k) +
                    '</option>'
                )
                .join('') +
              '</select>' +
              '</div>' +
              '</div>' +
              '<div class="pfb-mem-edit-field">' +
              '<label>' +
              esc(tr('Content', 'เนื้อหา')) +
              '</label>' +
              '<textarea rows="3" data-edit-field="content">' +
              esc(item.content || '') +
              '</textarea>' +
              '</div>' +
              '<div class="pfb-mem-edit-field">' +
              '<label>' +
              esc(tr('Tags (comma-separated)', 'แท็ก (คั่นด้วยจุลภาค)')) +
              '</label>' +
              '<input type="text" data-edit-field="tags" value="' +
              esc(tags.join(', ')) +
              '" placeholder="rust, architecture, thai">' +
              '</div>' +
              '<div class="pfb-mem-edit-actions">' +
              '<button type="button" class="btn btn-sm btn-primary" data-mem-save="' +
              esc(item.id) +
              '">' +
              esc(tr('Save', 'บันทึก')) +
              '</button>' +
              '<button type="button" class="btn btn-sm btn-ghost" data-mem-cancel="' +
              esc(item.id) +
              '">' +
              esc(tr('Cancel', 'ยกเลิก')) +
              '</button>' +
              '</div>' +
              '</div>'
            : '';

          return (
            '<article class="pfb-mem-card' +
            (item.pinned ? ' is-pinned' : '') +
            '" data-mem-id="' +
            esc(item.id) +
            '">' +
            '<div class="pfb-mem-head">' +
            '<div class="pfb-chip-row" style="margin-top:0">' +
            (item.pinned
              ? '<span class="pfb-chip" style="border-color:#f59e0b;color:#fbbf24">★ ' +
                esc(tr('Pinned', 'ปักหมุด')) +
                '</span>'
              : '') +
            (item.title ? '<strong>' + esc(item.title) + '</strong>' : '') +
            '<span class="pfb-chip">' +
            esc(currentKind) +
            '</span>' +
            '<span class="pfb-chip">ns:' +
            esc(item.namespace || 'default') +
            '</span>' +
            (item.source_agent
              ? '<span class="pfb-chip">' + esc(item.source_agent) + '</span>'
              : '') +
            (score !== null && Number.isFinite(Number(score))
              ? '<span class="pfb-score-pill">' + esc(tr('score ', 'คะแนน ') + fmtFloat(score, 3)) + '</span>'
              : '') +
            quoteBadgeHtml +
            '</div>' +
            '<div class="pfb-mem-actions">' +
            (hasQuote
              ? '<button type="button" class="btn btn-sm btn-secondary" data-mem-verify-quote="' +
                esc(item.id) +
                '" title="' +
                esc(rawQuote.trim().slice(0, 180)) +
                '">' +
                esc(tr('Verify Quote', 'ตรวจคำอ้างอิง')) +
                '</button>'
              : '') +
            '<button type="button" class="btn btn-sm btn-secondary" data-mem-edit="' +
            esc(item.id) +
            '" aria-expanded="' +
            (isEditing ? 'true' : 'false') +
            '">' +
            esc(isEditing ? tr('Close', 'ปิด') : tr('Edit', 'แก้ไข')) +
            '</button>' +
            '<button type="button" class="btn btn-sm btn-secondary" data-mem-pin="' +
            esc(item.id) +
            '" data-mem-pinned="' +
            (item.pinned ? '1' : '0') +
            '">' +
            esc(item.pinned ? tr('Unpin', 'เลิกปักหมุด') : tr('Pin', 'ปักหมุด')) +
            '</button>' +
            '<button type="button" class="btn btn-sm btn-danger" data-mem-forget="' +
            esc(item.id) +
            '">' +
            esc(tr('Forget', 'ลบ')) +
            '</button>' +
            '</div>' +
            '</div>' +
            '<p class="pfb-mem-body">' +
            esc(item.content || '') +
            '</p>' +
            '<div class="pfb-meta-bar">' +
            '<span>' +
            esc(tr('Importance', 'ความสำคัญ')) +
            ': ' +
            esc(fmtFloat(item.importance, 2)) +
            '</span>' +
            '<span>' +
            esc(fmtDate(item.updated_at || item.created_at)) +
            '</span>' +
            (tags.length
              ? '<span>' + tags.map((t) => '#' + esc(t)).join(' ') + '</span>'
              : '') +
            '</div>' +
            editFormHtml +
            '</article>'
          );
        })
        .join('') +
      '</div>';
  }

  function renderTimelineList() {
    const el = document.getElementById('brain-timeline-list');
    if (!el) return;
    const entries = state.timeline || [];
    if (!entries.length) {
      el.innerHTML =
        '<p class="empty-state">' +
        esc(tr('No timeline events yet. Ingest sources or add a memory to populate your knowledge timeline.', 'ยังไม่มีไทม์ไลน์ความรู้ กรุณานำเข้าข้อมูลหรือบันทึกความจำ')) +
        '</p>';
      return;
    }

    el.innerHTML =
      '<div class="pfb-timeline-list">' +
      entries
        .map((e) => {
          const tags = Array.isArray(e.tags) ? e.tags.slice(0, 5) : [];
          return (
            '<div class="pfb-tl-item">' +
            '<div class="pfb-tl-head">' +
            '<strong>' +
            esc(e.title || e.entry_type || 'event') +
            '</strong>' +
            '<span class="pfb-muted">' +
            esc(fmtDate(e.timestamp)) +
            '</span>' +
            '</div>' +
            '<div class="pfb-chip-row" style="margin-top:0;margin-bottom:5px">' +
            (e.entry_type ? '<span class="pfb-chip">' + esc(e.entry_type) + '</span>' : '') +
            (e.source ? '<span class="pfb-chip">' + esc(e.source) + '</span>' : '') +
            (e.namespace ? '<span class="pfb-chip">ns:' + esc(e.namespace) + '</span>' : '') +
            tags.map((t) => '<span class="pfb-chip">#' + esc(t) + '</span>').join('') +
            '</div>' +
            (e.snippet ? '<p class="pfb-tl-snippet">' + esc(e.snippet) + '</p>' : '') +
            '</div>'
          );
        })
        .join('') +
      '</div>';
  }

  async function loadMemories() {
    if (!isLiveMode()) {
      renderMemoriesList();
      return;
    }
    const nsEl = byId('brain-mem-filter-ns', 'brain-mem-filter-namespace');
    const params = new URLSearchParams();
    if (nsEl && nsEl.value.trim()) params.set('namespace', nsEl.value.trim());
    abortQuietly(state.memoryAbort);
    const ctrl = makeAbortController();
    state.memoryAbort = ctrl;
    const seq = ++state.memorySeq;
    try {
      const fetchOpts = ctrl ? { signal: ctrl.signal } : undefined;
      const data = await apiJson(
        '/api/brain/memories' + (params.toString() ? '?' + params.toString() : ''),
        fetchOpts
      );
      if (seq !== state.memorySeq) return;
      state.memories = Array.isArray(data && data.memories) ? data.memories : [];
      state.memoryNamespaces = Array.isArray(data && data.namespaces) ? data.namespaces : [];
      state.memoryRecallMode = false;
      renderMemoriesList();
    } catch (err) {
      if (seq !== state.memorySeq || isAbortError(err)) return;
      if (!(err && err.isNetwork)) {
        toast(tr('Failed to load memories: ', 'โหลดความจำไม่สำเร็จ: ') + errMsg(err), 'error');
      }
    }
  }

  async function loadTimeline() {
    if (!isLiveMode()) {
      renderTimelineList();
      return;
    }
    const nsEl = byId('brain-mem-filter-ns', 'brain-mem-filter-namespace');
    const params = new URLSearchParams({ limit: '50' });
    if (nsEl && nsEl.value.trim()) params.set('namespace', nsEl.value.trim());
    const seq = ++state.timelineSeq;
    try {
      const data = await apiJson('/api/brain/timeline?' + params.toString());
      if (seq !== state.timelineSeq) return;
      state.timeline = Array.isArray(data && data.entries) ? data.entries : [];
      renderTimelineList();
    } catch (_err) {
      if (seq !== state.timelineSeq) return;
      renderTimelineList();
    }
  }

  async function runRemember() {
    if (!guardLiveMode()) return;
    if (state.inFlight.has('brain-remember')) return;
    const contentEl = byId('brain-mem-content', 'brain-remember-content');
    const titleEl = byId('brain-mem-title', 'brain-remember-title');
    const kindEl = byId('brain-mem-kind', 'brain-remember-kind');
    const nsEl = byId('brain-mem-namespace', 'brain-remember-namespace');
    const tagsEl = byId('brain-mem-tags', 'brain-remember-tags');
    const impEl = byId('brain-mem-importance', 'brain-remember-importance');
    const pinEl = byId('brain-mem-pinned', 'brain-remember-pinned');
    const btn = document.getElementById('btn-brain-remember');

    const content = contentEl ? contentEl.value.trim() : '';
    if (!content) {
      toast(tr('Enter memory content first.', 'กรุณากรอกเนื้อหาความจำก่อน'), 'warn');
      return;
    }

    const tags = tagsEl && tagsEl.value
      ? tagsEl.value.split(',').map((s) => s.trim()).filter(Boolean)
      : [];
    const impVal = impEl && impEl.value !== '' ? parseFloat(impEl.value) : 0.7;

    const payload = {
      content,
      title: titleEl && titleEl.value.trim() ? titleEl.value.trim() : null,
      kind: kindEl && kindEl.value ? kindEl.value : 'semantic',
      namespace: nsEl && nsEl.value.trim() ? nsEl.value.trim() : 'default',
      tags,
      source_agent: 'studio_ui',
      importance: Number.isFinite(impVal) ? Math.max(0, Math.min(1, impVal)) : 0.7,
      pinned: pinEl ? Boolean(pinEl.checked) : false,
    };

    await withBusyLock('brain-remember', btn, tr('Saving…', 'กำลังบันทึก…'), async () => {
      try {
        await apiJson('/api/brain/remember', { method: 'POST', body: payload });
        if (contentEl) contentEl.value = '';
        if (titleEl) titleEl.value = '';
        if (tagsEl) tagsEl.value = '';
        if (pinEl) pinEl.checked = false;
        toast(tr('Memory saved to Second Brain Vault!', 'บันทึกความจำลงคลัง Second Brain แล้ว!'), 'success');
        await Promise.all([loadOverview(), loadReadiness(), loadMemories(), loadTimeline()]);
      } catch (err) {
        toast(tr('Save memory failed: ', 'บันทึกความจำไม่สำเร็จ: ') + err.message, 'error');
      }
    });
  }

  async function runRecallMemories() {
    if (!guardLiveMode()) return;
    const queryEl = byId('brain-mem-query', 'brain-mem-search');
    const nsEl = byId('brain-mem-filter-ns', 'brain-mem-filter-namespace');
    const kindEl = byId('brain-mem-filter-kind');
    const pinOnlyEl = byId('brain-mem-pinned-only');
    const btn = document.getElementById('btn-brain-mem-recall');

    const query = queryEl ? queryEl.value.trim() : '';
    if (!query && !(pinOnlyEl && pinOnlyEl.checked) && !(kindEl && kindEl.value)) {
      setBusy(btn, true, tr('Recalling…', 'กำลังค้นหา…'));
      try {
        await loadMemories();
      } finally {
        setBusy(btn, false);
      }
      return;
    }

    abortQuietly(state.memoryAbort);
    const ctrl = makeAbortController();
    state.memoryAbort = ctrl;
    const seq = ++state.memorySeq;
    setBusy(btn, true, tr('Recalling…', 'กำลังค้นหา…'));
    try {
      const payload = {
        query,
        namespace: nsEl && nsEl.value.trim() ? nsEl.value.trim() : null,
        kind: kindEl && kindEl.value ? kindEl.value : null,
        pinned_only: pinOnlyEl ? Boolean(pinOnlyEl.checked) : false,
        top_k: 25,
      };
      const data = await apiJson(
        '/api/brain/recall',
        Object.assign({ method: 'POST', body: payload }, ctrl ? { signal: ctrl.signal } : {})
      );
      if (seq !== state.memorySeq) return;
      state.memories = Array.isArray(data && data.hits) ? data.hits : [];
      state.memoryRecallMode = true;
      renderMemoriesList();
    } catch (err) {
      if (seq !== state.memorySeq || isAbortError(err)) return;
      toast(tr('Recall failed: ', 'ค้นหาความจำไม่สำเร็จ: ') + errMsg(err), 'error');
    } finally {
      if (seq === state.memorySeq) {
        state.memoryAbort = null;
        setBusy(btn, false);
      }
    }
  }

  async function togglePinMemory(id, currentlyPinned, btn) {
    if (!guardLiveMode()) return;
    await withBusyLock('brain-mem-pin:' + String(id || ''), btn, null, async () => {
      try {
        await apiJson('/api/brain/memories/' + encodeURIComponent(id) + '/pin', {
          method: 'POST',
          body: { pinned: !currentlyPinned },
        });
        toast(
          !currentlyPinned
            ? tr('Memory pinned.', 'ปักหมุดความจำแล้ว')
            : tr('Memory unpinned.', 'เลิกปักหมุดความจำแล้ว'),
          'success'
        );
        await Promise.all([loadOverview(), loadMemories()]);
      } catch (err) {
        toast(tr('Pin update failed: ', 'อัปเดตการปักหมุดไม่สำเร็จ: ') + err.message, 'error');
      }
    });
  }

  async function forgetMemory(id, btn) {
    if (!guardLiveMode()) return;
    await withBusyLock('brain-mem-forget:' + String(id || ''), btn, null, async () => {
      try {
        await apiJson('/api/brain/memories/' + encodeURIComponent(id), { method: 'DELETE' });
        if (state.editingMemoryId === id) state.editingMemoryId = null;
        delete state.quoteVerification[String(id || '')];
        toast(tr('Memory forgotten.', 'ลบความจำออกจากคลังแล้ว'), 'success');
        await Promise.all([loadOverview(), loadReadiness(), loadMemories(), loadTimeline()]);
      } catch (err) {
        toast(tr('Delete memory failed: ', 'ลบความจำไม่สำเร็จ: ') + err.message, 'error');
      }
    });
  }

  async function verifyMemoryQuote(id, btn) {
    if (!guardLiveMode()) return null;
    const target = String(id || '').trim();
    if (!target) return null;
    return withBusyLock(
      'brain-mem-verify-quote:' + target,
      btn,
      tr('Verifying…', 'กำลังตรวจสอบ…'),
      async () => {
        try {
          const res = await apiJson('/api/brain/verify-quote', {
            method: 'POST',
            body: { memory_id: target },
          });
          state.quoteVerification[target] =
            res && typeof res === 'object' ? res : { verified: false };
          renderMemoriesList();
          if (res && res.verified) {
            const src = res.matched_source ? ' (' + String(res.matched_source) + ')' : '';
            toast(
              tr(
                '[VERIFIED] Quote matches source' + src + '.',
                '[VERIFIED] คำอ้างอิงตรงกับแหล่งที่มา' + src
              ),
              'success'
            );
          } else {
            const warn = res && res.warning ? ': ' + String(res.warning) : '';
            toast(
              tr(
                '[DRIFT] Quote could not be verified verbatim against current sources' + warn,
                '[DRIFT] คำอ้างอิงไม่ตรงกับเอกสารต้นฉบับล่าสุด' + warn
              ),
              'warn'
            );
          }
          return res;
        } catch (err) {
          toast(
            tr('Quote verification failed: ', 'ตรวจสอบคำอ้างอิงไม่สำเร็จ: ') + errMsg(err),
            'error'
          );
          return null;
        }
      }
    );
  }

  function cancelMemoryEdit(restoreFocus) {
    const editingId = state.editingMemoryId;
    if (!editingId) return false;
    state.editingMemoryId = null;
    renderMemoriesList();
    if (restoreFocus) {
      const listEl = document.getElementById('brain-mem-list');
      const editBtn = listEl
        ? Array.from(listEl.querySelectorAll('[data-mem-edit]')).find(
            (el) => el.getAttribute('data-mem-edit') === editingId
          )
        : null;
      if (editBtn && editBtn.focus) editBtn.focus();
    }
    return true;
  }

  function toggleEditMemory(id) {
    const target = String(id || '');
    if (!target) return;
    state.editingMemoryId = state.editingMemoryId === target ? null : target;
    renderMemoriesList();
    if (state.editingMemoryId) {
      const listEl = document.getElementById('brain-mem-list');
      const form = listEl
        ? Array.from(listEl.querySelectorAll('[data-mem-edit-form]')).find(
            (el) => el.getAttribute('data-mem-edit-form') === target
          )
        : null;
      const focusEl = form && (form.querySelector('[data-edit-field="content"]') || form.querySelector('[data-edit-field="title"]'));
      if (focusEl && focusEl.focus) focusEl.focus();
    }
  }

  async function saveMemoryEdit(id, saveBtn) {
    if (!guardLiveMode()) return null;
    const target = String(id || '');
    if (!target) return null;
    const lockKey = 'brain-mem-save:' + target;
    if (state.inFlight.has(lockKey)) return null;

    const form =
      (saveBtn && saveBtn.closest && saveBtn.closest('[data-mem-edit-form]')) ||
      (() => {
        const listEl = document.getElementById('brain-mem-list');
        return listEl
          ? Array.from(listEl.querySelectorAll('[data-mem-edit-form]')).find(
              (el) => el.getAttribute('data-mem-edit-form') === target
            )
          : null;
      })();
    if (!form) return null;

    const titleEl = form.querySelector('[data-edit-field="title"]');
    const contentEl = form.querySelector('[data-edit-field="content"]');
    const tagsEl = form.querySelector('[data-edit-field="tags"]');
    const kindEl = form.querySelector('[data-edit-field="kind"]');

    const content = contentEl ? contentEl.value.trim() : '';
    if (!content) {
      toast(tr('Memory content must not be empty.', 'เนื้อหาความจำต้องไม่ว่างเปล่า'), 'warn');
      if (contentEl && contentEl.focus) contentEl.focus();
      return null;
    }

    const title = titleEl ? titleEl.value.trim() : '';
    const tags = tagsEl && tagsEl.value
      ? tagsEl.value
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean)
      : [];
    const kind = kindEl && kindEl.value ? kindEl.value : 'semantic';

    return withBusyLock(lockKey, saveBtn, tr('Saving…', 'กำลังบันทึก…'), async () => {
      try {
        const updated = await apiJson('/api/brain/memories/' + encodeURIComponent(target), {
          method: 'PATCH',
          body: {
            title,
            content,
            tags,
            kind,
          },
        });
        if (updated && updated.id) {
          state.memories = (state.memories || []).map((entry) => {
            if (entry && entry.item && String(entry.item.id || '') === target) {
              return Object.assign({}, entry, { item: updated });
            }
            if (entry && String(entry.id || '') === target) {
              return updated;
            }
            return entry;
          });
        }
        state.editingMemoryId = null;
        renderMemoriesList();
        toast(tr('Memory updated!', 'อัปเดตความจำแล้ว!'), 'success');
        await Promise.all([loadOverview(), loadReadiness(), loadTimeline()]);
        return updated;
      } catch (err) {
        toast(tr('Update memory failed: ', 'อัปเดตความจำไม่สำเร็จ: ') + err.message, 'error');
        return null;
      }
    });
  }

  function findMemoryById(id) {
    const target = String(id || '');
    if (!target) return null;
    const list = state.memories || [];
    for (let i = 0; i < list.length; i += 1) {
      const entry = list[i];
      const item = entry && entry.item ? entry.item : entry;
      if (item && String(item.id || '') === target) return item;
    }
    return null;
  }

  async function exportMemoriesMarkdown() {
    if (!guardLiveMode()) return;
    const btn = document.getElementById('btn-brain-export-md');
    const nsEl = byId('brain-mem-filter-ns', 'brain-mem-filter-namespace');
    const ns = nsEl && nsEl.value.trim() ? nsEl.value.trim() : '';
    const params = new URLSearchParams();
    if (ns) params.set('namespace', ns);
    const url = '/api/brain/memories/markdown' + (params.toString() ? '?' + params.toString() : '');

    await withBusyLock('brain-export-md', btn, tr('Exporting…', 'กำลังส่งออก…'), async () => {
      try {
        const res = await fetch(url, {
          headers: { Accept: 'text/markdown, text/plain, application/json, */*' },
        });
        const raw = await res.text();
        if (!res.ok) {
          let msg = raw && raw.length < 240 ? raw.trim() : 'HTTP ' + res.status;
          try {
            const parsed = JSON.parse(raw);
            if (parsed && (parsed.error || parsed.message)) {
              msg = String(parsed.error || parsed.message);
            }
          } catch (_e) {
            // Plain text error body.
          }
          throw new Error(msg);
        }

        let markdown = raw;
        const ctype = String(res.headers.get('content-type') || '').toLowerCase();
        if (ctype.includes('application/json') || (raw.trim().startsWith('{') && raw.trim().endsWith('}'))) {
          try {
            const parsed = JSON.parse(raw);
            if (parsed && typeof parsed.markdown === 'string') {
              markdown = parsed.markdown;
            }
          } catch (_e) {
            // Treat as raw markdown.
          }
        }

        const safeNs = ns ? ns.replace(/[^a-zA-Z0-9._-]+/g, '-').replace(/^\.+/, '') : '';
        const filename = safeNs ? 'panyaforge-memories-' + safeNs + '.md' : 'panyaforge-memories.md';
        downloadTextFile(filename, markdown, 'text/markdown;charset=utf-8');
        if (markdown.trim()) {
          await copyToClipboard(
            markdown,
            tr(
              'Memories Markdown downloaded (' + filename + ') & copied to clipboard!',
              'ดาวน์โหลดไฟล์ความจำ (' + filename + ') และคัดลอกไปยังคลิปบอร์ดแล้ว!'
            )
          );
        } else {
          toast(
            tr('Exported empty Memories Markdown (' + filename + ').', 'ส่งออกไฟล์ Markdown ว่าง (' + filename + ')'),
            'info'
          );
        }
      } catch (err) {
        toast(
          tr('Markdown export failed: ', 'ส่งออก Markdown ไม่สำเร็จ: ') + err.message,
          'error'
        );
      }
    });
  }

  function renderMemoryConflicts() {
    const panel = document.getElementById('brain-conflicts-panel');
    if (!panel) return;
    if (state.memoryConflicts === null) {
      panel.innerHTML = '';
      return;
    }

    const conflicts = Array.isArray(state.memoryConflicts) ? state.memoryConflicts : [];
    if (!conflicts.length) {
      panel.innerHTML =
        '<div class="pfb-ok-notice">' +
        '<span>✓ ' +
        esc(
          tr(
            'No conflicts found — active memories are consistent.',
            'ไม่พบความขัดแย้ง — ความจำที่ใช้งานอยู่ทั้งหมดสอดคล้องกัน'
          )
        ) +
        '</span>' +
        '<button type="button" class="btn btn-sm btn-ghost" data-conflicts-clear="1">' +
        esc(tr('Dismiss', 'ปิด')) +
        '</button>' +
        '</div>';
      return;
    }

    const renderSide = (label, id, titleFallback, contentFallback) => {
      const mem = findMemoryById(id);
      const title = (mem && mem.title) || titleFallback || '';
      const contentRaw = (mem && mem.content) || contentFallback || '';
      const content = contentRaw.length > 220 ? contentRaw.slice(0, 220) + '…' : contentRaw;
      return (
        '<div class="pfb-conflict-item">' +
        '<div><strong>' +
        esc(label) +
        '</strong>' +
        (title ? ' · ' + esc(title) : '') +
        ' <code>' +
        esc(id) +
        '</code></div>' +
        (content ? '<div style="margin-top:4px">' + esc(content) + '</div>' : '') +
        '</div>'
      );
    };

    panel.innerHTML =
      '<div class="pfb-meta-bar" style="justify-content:space-between">' +
      '<span><strong>' +
      esc(
        tr(
          'Detected ' + fmtInt(conflicts.length) + ' potential memory conflict / near-duplicate pair(s)',
          'พบคู่ความจำที่ซ้ำซ้อนหรืออาจขัดแย้งกันจำนวน ' + fmtInt(conflicts.length) + ' คู่'
        )
      ) +
      '</strong></span>' +
      '<button type="button" class="btn btn-sm btn-ghost" data-conflicts-clear="1">' +
      esc(tr('Dismiss', 'ปิด')) +
      '</button>' +
      '</div>' +
      '<div class="pfb-conflict-list">' +
      conflicts
        .map((c) => {
          const reason = String(c.reason || '');
          const isHigh = /contradict|high|polarity|conflict/i.test(reason);
          return (
            '<article class="pfb-conflict-card' +
            (isHigh ? ' is-high' : '') +
            '">' +
            '<div class="pfb-mem-head" style="margin-bottom:4px">' +
            '<div class="pfb-chip-row" style="margin-top:0">' +
            '<span class="pfb-chip' +
            (isHigh ? '' : ' pfb-health-warn') +
            '"' +
            (isHigh ? ' style="border-color:var(--bad,#ef4444);color:var(--bad,#ef4444)"' : '') +
            '>' +
            esc(isHigh ? tr('Potential Contradiction', 'อาจขัดแย้งกัน') : tr('Near-Duplicate', 'ใกล้เคียง/ซ้ำซ้อน')) +
            '</span>' +
            '<span class="pfb-score-pill">' +
            esc(tr('Similarity ', 'ความคล้าย ') + fmtPct(c.similarity)) +
            '</span>' +
            (c.namespace ? '<span class="pfb-chip">ns:' + esc(c.namespace) + '</span>' : '') +
            '</div>' +
            '</div>' +
            (reason ? '<div class="pfb-muted">' + esc(reason) + '</div>' : '') +
            '<div class="pfb-conflict-pair">' +
            renderSide('A', c.id_a, c.title_a, c.content_a) +
            renderSide('B', c.id_b, c.title_b, c.content_b) +
            '</div>' +
            '</article>'
          );
        })
        .join('') +
      '</div>';
  }

  async function detectMemoryConflicts() {
    if (!guardLiveMode()) return;
    const btn = document.getElementById('btn-brain-conflicts');
    const nsEl = byId('brain-mem-filter-ns', 'brain-mem-filter-namespace');
    const params = new URLSearchParams();
    if (nsEl && nsEl.value.trim()) params.set('namespace', nsEl.value.trim());
    const url = '/api/brain/conflicts' + (params.toString() ? '?' + params.toString() : '');

    await withBusyLock('brain-conflicts', btn, tr('Checking…', 'กำลังตรวจสอบ…'), async () => {
      try {
        const data = await apiJson(url);
        const conflicts = Array.isArray(data)
          ? data
          : Array.isArray(data && data.conflicts)
            ? data.conflicts
            : Array.isArray(data && data.items)
              ? data.items
              : [];
        state.memoryConflicts = conflicts;
        renderMemoryConflicts();
        if (conflicts.length === 0) {
          toast(tr('No memory conflicts found!', 'ไม่พบความจำที่ขัดแย้งกัน!'), 'success');
        } else {
          toast(
            tr(
              'Found ' + fmtInt(conflicts.length) + ' potential memory conflict pair(s).',
              'พบคู่ความจำที่อาจขัดแย้งกัน ' + fmtInt(conflicts.length) + ' คู่'
            ),
            'warn'
          );
        }
      } catch (err) {
        const panel = document.getElementById('brain-conflicts-panel');
        if (panel) panel.innerHTML = '<div class="pfb-err">' + esc(errMsg(err)) + '</div>';
        toast(tr('Conflict check failed: ', 'ตรวจสอบความขัดแย้งไม่สำเร็จ: ') + errMsg(err), 'error');
      }
    });
  }

  // --- Brain -> Fine-Tuning & RAGAS Eval Bridge -----------------------------

  function renderBridgeExports(results) {
    const box = byId('bridge-export-result', 'brain-bridge-export-result');
    if (!box) return;
    const list = Array.isArray(results) ? results : results ? [results] : [];
    if (!list.length) {
      box.innerHTML =
        '<p class="empty-state">' +
        esc(tr('No datasets exported yet. Sync your Second Brain and export a fine-tuning curriculum.', 'ยังไม่มีชุดข้อมูลที่ส่งออก กรุณาซิงก์ Second Brain แล้วกดส่งออก')) +
        '</p>';
      return;
    }

    box.innerHTML =
      '<div class="pfb-export-list">' +
      list
        .map((item) => {
          const notes = isThai()
            ? (Array.isArray(item.notes_th) && item.notes_th.length ? item.notes_th : item.notes_en) || []
            : (Array.isArray(item.notes_en) && item.notes_en.length ? item.notes_en : item.notes_th) || [];
          return (
            '<article class="pfb-export-card">' +
            '<div class="pfb-mcp-head">' +
            '<strong>' +
            esc(item.format || 'dataset') +
            '</strong>' +
            '<span class="pfb-chip">' +
            esc(item.recommended_paradigm || 'sft_chatml') +
            '</span>' +
            '</div>' +
            '<div class="pfb-meta-bar">' +
            '<span>Train: <strong>' +
            esc(fmtInt(item.train_examples)) +
            '</strong></span>' +
            '<span>Val: <strong>' +
            esc(fmtInt(item.val_examples)) +
            '</strong></span>' +
            '</div>' +
            '<div><span class="pfb-kpi-label">Train JSONL</span><code class="pfb-path-code">' +
            esc(item.train_path || '—') +
            '</code></div>' +
            '<div><span class="pfb-kpi-label">Val JSONL</span><code class="pfb-path-code">' +
            esc(item.val_path || '—') +
            '</code></div>' +
            (notes.length
              ? '<ul class="pfb-muted" style="margin:4px 0 0;padding-left:16px">' +
                notes.map((n) => '<li>' + esc(n) + '</li>').join('') +
                '</ul>'
              : '') +
            (item.train_path
              ? '<div class="btn-row"><button type="button" class="btn btn-sm btn-secondary" data-copy-text="' +
                esc(item.train_path) +
                '">' +
                esc(tr('Copy Train Path', 'คัดลอกพาธ Train')) +
                '</button></div>'
              : '') +
            '</article>'
          );
        })
        .join('') +
      '</div>';
  }

  async function runBridgeExport(exportAll) {
    if (!guardLiveMode()) return;
    const fmtEl = byId('bridge-export-format', 'brain-bridge-format');
    const nsEl = byId('bridge-export-namespace', 'brain-bridge-namespace');
    const maxEl = byId('bridge-export-max', 'bridge-max-examples');
    const valEl = byId('bridge-val-ratio');
    const absEl = byId('bridge-export-abstention', 'bridge-abstention');
    const btnExport = document.getElementById('btn-bridge-export');
    const btnExportAll = document.getElementById('btn-bridge-export-all');
    const btnExportMcp = document.getElementById('btn-bridge-export-mcp');
    const btn = exportAll ? btnExportAll : btnExport;

    const namespace = nsEl && nsEl.value.trim() ? nsEl.value.trim() : null;
    const maxExamples = maxEl && maxEl.value ? Math.min(50000, Math.max(1, parseInt(maxEl.value, 10) || 500)) : 500;
    const valRatio = valEl && valEl.value !== '' ? Math.min(0.5, Math.max(0.0, parseFloat(valEl.value) || 0.1)) : 0.1;
    const includeAbstention = absEl ? Boolean(absEl.checked) : true;

    await withBusyLock(
      'bridge-export',
      btn,
      tr('Exporting…', 'กำลังส่งออก…'),
      async () => {
        try {
          let exported;
          if (exportAll) {
            try {
              const resp = await apiJson('/api/bridge/export-all', {
                method: 'POST',
                body: {
                  namespace,
                  max_examples: maxExamples,
                  val_ratio: valRatio,
                  include_abstention_negatives: includeAbstention,
                },
              });
              exported = Array.isArray(resp)
                ? resp
                : Array.isArray(resp && resp.results)
                  ? resp.results
                  : Array.isArray(resp && resp.datasets)
                    ? resp.datasets
                    : resp
                      ? [resp]
                      : [];
            } catch (err) {
              if (err && (err.status === 404 || err.status === 405)) {
                exported = [];
                for (let i = 0; i < ALL_BRIDGE_FORMATS.length; i += 1) {
                  try {
                    const one = await apiJson('/api/bridge/export-dataset', {
                      method: 'POST',
                      body: {
                        format: ALL_BRIDGE_FORMATS[i],
                        namespace,
                        max_examples: maxExamples,
                        val_ratio: valRatio,
                        include_abstention_negatives: includeAbstention,
                      },
                    });
                    if (one && (one.train_examples > 0 || one.val_examples > 0)) {
                      exported.push(one);
                    }
                  } catch (_innerErr) {
                    // Skip empty/unavailable format without aborting the curriculum.
                  }
                }
              } else {
                throw err;
              }
            }
          } else {
            const format = fmtEl && fmtEl.value ? fmtEl.value : 'rag_sft';
            const one = await apiJson('/api/bridge/export-dataset', {
              method: 'POST',
              body: {
                format,
                namespace,
                max_examples: maxExamples,
                val_ratio: valRatio,
                include_abstention_negatives: includeAbstention,
              },
            });
            exported = one ? [one] : [];
          }

          state.bridgeExports = exported;
          renderBridgeExports(exported);
          toast(
            tr(
              'Exported ' + fmtInt(exported.length) + ' fine-tuning dataset(s) from Second Brain!',
              'ส่งออกชุดข้อมูลฝึก ' + fmtInt(exported.length) + ' ชุดจาก Second Brain สำเร็จ!'
            ),
            'success'
          );
        } catch (err) {
          const box = byId('bridge-export-result', 'brain-bridge-export-result');
          if (box) box.innerHTML = '<div class="pfb-err">' + esc(errMsg(err)) + '</div>';
          toast(tr('Dataset export failed: ', 'ส่งออกชุดข้อมูลไม่สำเร็จ: ') + errMsg(err), 'error');
        }
      },
      [btnExport, btnExportAll, btnExportMcp]
    );
  }

  async function runBridgeExportMcpSft() {
    if (!guardLiveMode()) return;
    const nsEl = byId('bridge-export-namespace', 'brain-bridge-namespace');
    const maxEl = byId('bridge-export-max', 'bridge-max-examples');
    const btnExport = document.getElementById('btn-bridge-export');
    const btnExportAll = document.getElementById('btn-bridge-export-all');
    const btn = document.getElementById('btn-bridge-export-mcp');

    const namespace = nsEl && nsEl.value.trim() ? nsEl.value.trim() : null;
    const maxExamples =
      maxEl && maxEl.value ? Math.min(50000, Math.max(1, parseInt(maxEl.value, 10) || 500)) : 500;

    await withBusyLock(
      'bridge-export',
      btn,
      tr('Synthesizing…', 'กำลังสังเคราะห์…'),
      async () => {
        try {
          const resp = await apiJson('/api/bridge/export-mcp-sft', {
            method: 'POST',
            body: {
              namespace,
              max_examples: maxExamples,
            },
          });
          const item = resp && resp.result && typeof resp.result === 'object' ? resp.result : resp;
          const normalized = item
            ? Object.assign(
                {
                  format: 'mcp_tool_calling',
                  recommended_paradigm: 'tool_calling',
                },
                item
              )
            : null;
          const exported = normalized ? [normalized] : [];
          state.bridgeExports = exported;
          renderBridgeExports(exported);
          const total = normalized
            ? Number(normalized.train_examples || 0) + Number(normalized.val_examples || 0)
            : 0;
          toast(
            tr(
              'Synthesized ' + fmtInt(total) + ' MCP tool_calling SFT examples!',
              'สังเคราะห์ชุดข้อมูล MCP tool_calling SFT สำเร็จ ' + fmtInt(total) + ' ตัวอย่าง!'
            ),
            'success'
          );
        } catch (err) {
          const box = byId('bridge-export-result', 'brain-bridge-export-result');
          if (box) box.innerHTML = '<div class="pfb-err">' + esc(errMsg(err)) + '</div>';
          toast(
            tr('MCP Tool-Calling SFT export failed: ', 'ส่งออกชุดข้อมูล MCP Tool-Calling SFT ไม่สำเร็จ: ') +
              errMsg(err),
            'error'
          );
        }
      },
      [btnExport, btnExportAll, btn]
    );
  }

  function scoreClass(val) {
    const num = Number(val);
    if (!Number.isFinite(num)) return '';
    if (num >= 0.75) return ' pfb-kpi-ok';
    if (num >= 0.45) return ' pfb-kpi-warn';
    return ' pfb-kpi-bad';
  }

  function renderBridgeEval(report) {
    const box = byId('bridge-eval-result', 'brain-bridge-eval-result');
    if (!box) return;
    if (!report) {
      box.innerHTML = '';
      return;
    }

    const metrics = [
      { label: 'Recall@k', val: report.mean_recall_at_k },
      { label: 'Precision@k', val: report.mean_precision_at_k },
      { label: 'MRR', val: report.mean_mrr },
      { label: 'NDCG@k', val: report.mean_ndcg_at_k },
      { label: tr('Faithfulness', 'ความซื่อสัตย์ต่อแหล่งอ้างอิง'), val: report.mean_faithfulness },
      { label: tr('Answer Relevance', 'ความตรงคำถาม'), val: report.mean_answer_relevance },
      { label: tr('Citation Accuracy', 'ความแม่นยำการอ้างอิง'), val: report.mean_citation_accuracy },
      { label: tr('Graph Entity Coverage', 'ความครอบคลุมโหนดกราฟ'), val: report.mean_graph_entity_coverage },
    ];

    const cases = Array.isArray(report.cases) ? report.cases : [];
    const tableHtml = cases.length
      ? '<div class="pfb-table-wrap"><table class="pfb-table"><thead><tr>' +
        '<th>' + esc(tr('Eval Query', 'คำถามทดสอบ')) + '</th>' +
        '<th class="n">R@k</th><th class="n">P@k</th><th class="n">MRR</th><th class="n">NDCG</th><th class="n">Faith.</th><th class="n">Graph</th>' +
        '</tr></thead><tbody>' +
        cases
          .slice(0, 20)
          .map(
            (c) =>
              '<tr><td>' +
              esc(c.query) +
              '</td><td class="n">' +
              esc(fmtPct(c.recall_at_k)) +
              '</td><td class="n">' +
              esc(fmtPct(c.precision_at_k)) +
              '</td><td class="n">' +
              esc(fmtPct(c.mrr)) +
              '</td><td class="n">' +
              esc(fmtPct(c.ndcg_at_k)) +
              '</td><td class="n">' +
              esc(fmtPct(c.faithfulness)) +
              '</td><td class="n">' +
              esc(fmtPct(c.graph_entity_coverage)) +
              '</td></tr>'
          )
          .join('') +
        '</tbody></table></div>'
      : '';

    box.innerHTML =
      '<div class="pfb-meta-bar">' +
      '<span class="pfb-chip">' + esc(tr('Mode', 'โหมด')) + ': <strong>' + esc(report.mode || 'hybrid') + '</strong></span>' +
      '<span class="pfb-chip">top_k=' + esc(fmtInt(report.top_k)) + '</span>' +
      '<span class="pfb-chip">' + esc(fmtInt(report.total_cases)) + ' ' + esc(tr('cases', 'เคสทดสอบ')) + '</span>' +
      (report.evaluated_at ? '<span class="pfb-chip">' + esc(fmtDate(report.evaluated_at)) + '</span>' : '') +
      '</div>' +
      '<div class="pfb-eval-grid">' +
      metrics
        .map(
          (m) =>
            '<div class="pfb-kpi' +
            scoreClass(m.val) +
            '"><div class="pfb-kpi-label">' +
            esc(m.label) +
            '</div><div class="pfb-kpi-val">' +
            esc(fmtPct(m.val)) +
            '</div></div>'
        )
        .join('') +
      '</div>' +
      tableHtml;
  }

  async function runBridgeEval() {
    if (!guardLiveMode()) return;
    const modeEl = byId('bridge-eval-mode', 'brain-eval-mode');
    const topkEl = byId('bridge-eval-topk', 'bridge-eval-top-k');
    const casesEl = byId('bridge-eval-cases', 'bridge-eval-max-cases');
    const btn = document.getElementById('btn-bridge-eval');
    const btnCompare = document.getElementById('btn-bridge-compare-modes');

    const payload = {
      mode: modeEl && modeEl.value ? modeEl.value : 'hybrid',
      top_k: topkEl && topkEl.value ? Math.min(100, Math.max(1, parseInt(topkEl.value, 10) || 10)) : 10,
      max_auto_cases: casesEl && casesEl.value ? Math.min(200, Math.max(1, parseInt(casesEl.value, 10) || 10)) : 10,
    };

    await withBusyLock(
      'bridge-eval',
      btn,
      tr('Evaluating…', 'กำลังประเมินผล…'),
      async () => {
        try {
          const report = await apiJson('/api/bridge/eval', { method: 'POST', body: payload });
          state.bridgeEvalReport = report;
          state.bridgeCompareReport = null;
          renderBridgeEval(report);
          toast(
            tr(
              'RAGAS self-eval complete across ' + fmtInt(report.total_cases) + ' cases.',
              'ประเมินผล RAGAS เสร็จสมบูรณ์ทั้งหมด ' + fmtInt(report.total_cases) + ' เคส'
            ),
            'success'
          );
        } catch (err) {
          const box = byId('bridge-eval-result', 'brain-bridge-eval-result');
          if (box) box.innerHTML = '<div class="pfb-err">' + esc(errMsg(err)) + '</div>';
          toast(tr('RAGAS eval failed: ', 'ประเมินผล RAGAS ไม่สำเร็จ: ') + errMsg(err), 'error');
        }
      },
      [btn, btnCompare]
    );
  }

  const RETRIEVAL_MODE_LABELS = {
    bm25: 'BM25',
    vector: 'Vector',
    hybrid: 'Hybrid',
    graph_local: 'Graph Local',
    graph_global: 'Graph Global',
    graph_hybrid: 'Graph Hybrid',
  };

  function retrievalModeLabel(mode) {
    const key = String(mode || '').toLowerCase();
    return ownGet(RETRIEVAL_MODE_LABELS, key) || String(mode || '—');
  }

  function renderBridgeCompareModes(report) {
    const box = byId('bridge-eval-result', 'brain-bridge-eval-result');
    if (!box) return;
    if (!report) {
      box.innerHTML = '';
      return;
    }

    const bestModeRaw = String(report.best_mode || '').toLowerCase();
    const modes = Array.isArray(report.modes) ? report.modes : [];

    if (!modes.length) {
      box.innerHTML =
        '<p class="empty-state">' +
        esc(tr('No retrieval modes returned for comparison.', 'ไม่พบข้อมูลเปรียบเทียบโหมดการค้นหา')) +
        '</p>';
      return;
    }

    const rowsHtml = modes
      .map((m, idx) => {
        const modeKey = String(m.mode || '').toLowerCase();
        const isBest = bestModeRaw ? modeKey === bestModeRaw : idx === 0;
        return (
          '<tr class="' +
          (isBest ? 'pfb-row-best' : '') +
          '">' +
          '<td class="n">' +
          esc(String(idx + 1)) +
          '</td>' +
          '<td><strong>' +
          esc(retrievalModeLabel(modeKey)) +
          '</strong> <small class="pfb-muted">(' +
          esc(modeKey || '—') +
          ')</small>' +
          (isBest
            ? '<span class="pfb-best-pill">★ ' + esc(tr('BEST', 'ดีที่สุด')) + '</span>'
            : '') +
          '</td>' +
          '<td class="n"><strong>' +
          esc(fmtPct(m.composite_score)) +
          '</strong></td>' +
          '<td class="n">' +
          esc(fmtPct(m.mean_recall_at_k)) +
          '</td>' +
          '<td class="n">' +
          esc(fmtPct(m.mean_precision_at_k)) +
          '</td>' +
          '<td class="n">' +
          esc(fmtPct(m.mean_mrr)) +
          '</td>' +
          '<td class="n">' +
          esc(fmtPct(m.mean_ndcg_at_k)) +
          '</td>' +
          '<td class="n">' +
          esc(fmtPct(m.mean_faithfulness)) +
          '</td>' +
          '<td class="n">' +
          esc(fmtPct(m.mean_citation_accuracy)) +
          '</td>' +
          '<td class="n">' +
          esc(fmtPct(m.mean_graph_entity_coverage)) +
          '</td>' +
          '</tr>'
        );
      })
      .join('');

    box.innerHTML =
      '<div class="pfb-meta-bar">' +
      '<span class="pfb-chip pfb-health-ok">★ ' +
      esc(tr('Best Mode', 'โหมดที่ดีที่สุด')) +
      ': <strong>' +
      esc(retrievalModeLabel(bestModeRaw || (modes[0] && modes[0].mode))) +
      '</strong></span>' +
      '<span class="pfb-chip">top_k=' +
      esc(fmtInt(report.top_k)) +
      '</span>' +
      '<span class="pfb-chip">' +
      esc(fmtInt(report.total_cases)) +
      ' ' +
      esc(tr('cases', 'เคสทดสอบ')) +
      '</span>' +
      '<span class="pfb-chip">' +
      esc(fmtInt(modes.length)) +
      ' ' +
      esc(tr('modes compared', 'โหมดที่เปรียบเทียบ')) +
      '</span>' +
      '</div>' +
      '<div class="pfb-table-wrap"><table class="pfb-table"><thead><tr>' +
      '<th class="n">#</th>' +
      '<th>' +
      esc(tr('Retrieval Mode', 'โหมดการค้นหา')) +
      '</th>' +
      '<th class="n">' +
      esc(tr('Composite', 'คะแนนรวม')) +
      '</th>' +
      '<th class="n">R@k</th>' +
      '<th class="n">P@k</th>' +
      '<th class="n">MRR</th>' +
      '<th class="n">NDCG@k</th>' +
      '<th class="n">' +
      esc(tr('Faith.', 'ซื่อสัตย์')) +
      '</th>' +
      '<th class="n">' +
      esc(tr('Cite', 'อ้างอิง')) +
      '</th>' +
      '<th class="n">' +
      esc(tr('Graph', 'กราฟ')) +
      '</th>' +
      '</tr></thead><tbody>' +
      rowsHtml +
      '</tbody></table></div>';
  }

  async function runBridgeCompareModes() {
    if (!guardLiveMode()) return;
    const topkEl = byId('bridge-eval-topk', 'bridge-eval-top-k');
    const casesEl = byId('bridge-eval-cases', 'bridge-eval-max-cases');
    const btnEval = document.getElementById('btn-bridge-eval');
    const btn = document.getElementById('btn-bridge-compare-modes');

    const payload = {
      top_k: topkEl && topkEl.value ? Math.min(100, Math.max(1, parseInt(topkEl.value, 10) || 5)) : 5,
      max_auto_cases:
        casesEl && casesEl.value ? Math.min(200, Math.max(1, parseInt(casesEl.value, 10) || 12)) : 12,
    };

    await withBusyLock(
      'bridge-eval',
      btn,
      tr('Comparing 6 modes…', 'กำลังเปรียบเทียบทั้ง 6 โหมด…'),
      async () => {
        try {
          const report = await apiJson('/api/bridge/compare-modes', { method: 'POST', body: payload });
          state.bridgeCompareReport = report;
          state.bridgeEvalReport = null;
          renderBridgeCompareModes(report);
          toast(
            tr(
              '6-mode comparison complete — best mode: ' + retrievalModeLabel(report && report.best_mode) + '.',
              'เปรียบเทียบครบทั้ง 6 โหมดแล้ว — โหมดที่ดีที่สุดคือ ' +
                retrievalModeLabel(report && report.best_mode)
            ),
            'success'
          );
        } catch (err) {
          const box = byId('bridge-eval-result', 'brain-bridge-eval-result');
          if (box) box.innerHTML = '<div class="pfb-err">' + esc(errMsg(err)) + '</div>';
          toast(
            tr('Mode comparison failed: ', 'เปรียบเทียบโหมดการค้นหาไม่สำเร็จ: ') + errMsg(err),
            'error'
          );
        }
      },
      [btnEval, btn]
    );
  }

  // --- 1-Click Universal 12-Client MCP Connect Wizard -----------------------

  function normalizeMcpClients(payload) {
    const rawList = Array.isArray(payload)
      ? payload
      : Array.isArray(payload && payload.clients)
        ? payload.clients
        : [];
    const binary = String((payload && payload.binary) || 'panyaforge');
    const port = Number((payload && payload.port) || 7860);
    const httpEndpoint = String((payload && payload.http_endpoint) || 'http://127.0.0.1:' + port + '/mcp');

    const normalized = rawList.map((c) => {
      const id = String(c.client_id || c.id || '');
      const fallback = ownGet(MCP_FALLBACK_NOTES, id) || { en: '', th: '' };
      const transports = Array.isArray(c.transports)
        ? c.transports.map(String)
        : c.transport
          ? [String(c.transport)]
          : ['stdio'];
      const stdioSnippet = String(c.stdio_snippet || c.snippet || '');
      const httpSnippet = String(c.http_snippet || '');
      return {
        id,
        name: String(c.name || id),
        transport: String(c.transport || transports.join(' / ')),
        transports,
        configPath: String(c.config_path_hint || c.config_path || ''),
        stdioSnippet,
        httpSnippet,
        cliCommand: c.cli_command ? String(c.cli_command) : '',
        notesEn: String(c.notes_en || fallback.en || ''),
        notesTh: String(c.notes_th || fallback.th || ''),
      };
    });

    // Guarantee Roo Code is included when an 11-client server response is returned
    if (normalized.length > 0 && !normalized.some((c) => c.id === 'roo_code')) {
      const rooStdio = JSON.stringify(
        {
          mcpServers: {
            panyaforge: {
              command: binary,
              args: ['mcp'],
              disabled: false,
              alwaysAllow: [],
            },
          },
        },
        null,
        2
      );
      const rooHttp = JSON.stringify(
        {
          mcpServers: {
            panyaforge: {
              type: 'streamableHttp',
              url: httpEndpoint,
            },
          },
        },
        null,
        2
      );
      const clineIdx = normalized.findIndex((c) => c.id === 'cline');
      const rooEntry = {
        id: 'roo_code',
        name: 'Roo Code',
        transport: 'stdio / http',
        transports: ['stdio', 'http'],
        configPath: 'mcp_settings.json (VS Code Roo Code MCP Servers -> Edit Global MCP)',
        stdioSnippet: rooStdio,
        httpSnippet: rooHttp,
        cliCommand: '',
        notesEn: MCP_FALLBACK_NOTES.roo_code.en,
        notesTh: MCP_FALLBACK_NOTES.roo_code.th,
      };
      if (clineIdx >= 0) normalized.splice(clineIdx + 1, 0, rooEntry);
      else normalized.push(rooEntry);
    }

    return normalized;
  }

  function renderMcpClients() {
    const grid = document.getElementById('mcp-clients-grid');
    if (!grid) return;
    const clients = state.mcpClients || [];
    if (!clients.length) {
      grid.innerHTML =
        '<p class="empty-state">' +
        esc(
          tr(
            'Click "Load 12 AI Client Configs" to generate ready-to-paste MCP snippets for Claude Desktop, Claude Code, Codex, Cursor, Windsurf, Antigravity, Cline, Roo Code, Zed, VS Code, Gemini CLI, and OpenCode.',
            'กด "โหลดคอนฟิก MCP ทั้ง 12 แอป" เพื่อสร้างสคริปต์เชื่อมต่อสำหรับ Claude Desktop, Claude Code, Codex, Cursor, Windsurf, Antigravity, Cline, Roo Code, Zed, VS Code, Gemini CLI และ OpenCode'
          )
        ) +
        '</p>';
      return;
    }

    const payload = state.mcpPayload || {};
    const detectedMap = new Map();
    if (Array.isArray(payload.detected_clients)) {
      payload.detected_clients.forEach((d) => {
        if (d && d.client_id) detectedMap.set(String(d.client_id), d);
      });
    }
    const sortedClients = clients.slice().sort((a, b) => {
      const da = detectedMap.get(a.id);
      const db = detectedMap.get(b.id);
      const scoreA = (da && da.detected ? 2 : 0) + (da && da.auto_installable ? 1 : 0);
      const scoreB = (db && db.detected ? 2 : 0) + (db && db.auto_installable ? 1 : 0);
      return scoreB - scoreA;
    });

    const summaryHtml =
      payload.http_endpoint || payload.openai_proxy_base_url
        ? '<div class="pfb-mcp-summary">' +
          '<div class="pfb-meta-bar">' +
          (payload.http_endpoint
            ? '<span><strong>MCP Streamable HTTP:</strong> <code>' + esc(payload.http_endpoint) + '</code></span>'
            : '') +
          (payload.openai_proxy_base_url
            ? '<span><strong>OpenAI RAG Proxy:</strong> <code>' + esc(payload.openai_proxy_base_url) + '</code></span>'
            : '') +
          '</div>' +
          '<div class="btn-row">' +
          (payload.http_endpoint
            ? '<button type="button" class="btn btn-sm btn-secondary" data-copy-text="' +
              esc(payload.http_endpoint) +
              '">' +
              esc(tr('Copy MCP URL', 'คัดลอก URL MCP')) +
              '</button>'
            : '') +
          (payload.openai_proxy_base_url
            ? '<button type="button" class="btn btn-sm btn-secondary" data-copy-text="' +
              esc(payload.openai_proxy_base_url) +
              '">' +
              esc(tr('Copy Proxy /v1', 'คัดลอก Proxy /v1')) +
              '</button>'
            : '') +
          '</div>' +
          '</div>'
        : '';

    grid.innerHTML =
      summaryHtml +
      sortedClients
        .map((c) => {
          const det = detectedMap.get(c.id);
          const isDetected = Boolean(det && det.detected);
          const canAutoInstall = Boolean(det && det.auto_installable);
          const hasDual = Boolean(c.stdioSnippet && c.httpSnippet);
          const pref = state.mcpTransportPref[c.id] || 'stdio';
          const activeSnippet = hasDual
            ? pref === 'http'
              ? c.httpSnippet
              : c.stdioSnippet
            : c.stdioSnippet || c.httpSnippet || '';
          const note = isThai() ? c.notesTh || c.notesEn : c.notesEn || c.notesTh;

          const toggleHtml = hasDual
            ? '<div class="btn-row">' +
              '<button type="button" class="btn btn-sm ' +
              (pref === 'stdio' ? 'btn-primary' : 'btn-ghost') +
              '" data-mcp-mode="' +
              esc(c.id) +
              '" data-mcp-transport="stdio">stdio</button>' +
              '<button type="button" class="btn btn-sm ' +
              (pref === 'http' ? 'btn-primary' : 'btn-ghost') +
              '" data-mcp-mode="' +
              esc(c.id) +
              '" data-mcp-transport="http">HTTP</button>' +
              '</div>'
            : '';

          const statusPill = isDetected
            ? '<span class="mcp-badge-detected">' + esc(tr('Detected', 'พบในเครื่องนี้')) + '</span>'
            : '<span class="pfb-chip">' + esc(c.transport) + '</span>';

          const autoBtn = canAutoInstall
            ? '<button type="button" class="btn btn-sm btn-primary" data-mcp-install-one="' +
              esc(c.id) +
              '">' +
              esc(tr('Connect 1-Click', 'เชื่อมต่อ 1 คลิก')) +
              '</button>'
            : '';

          return (
            '<article class="pfb-mcp-card' +
            (isDetected ? ' mcp-card-detected' : '') +
            '">' +
            '<div class="pfb-mcp-head">' +
            '<h4 class="pfb-mcp-name">' +
            esc(c.name) +
            '</h4>' +
            statusPill +
            '</div>' +
            (c.configPath ? '<div class="pfb-mcp-path">' + esc(c.configPath) + '</div>' : '') +
            '<div class="pfb-mcp-foot">' +
            autoBtn +
            '<button type="button" class="btn btn-sm btn-secondary" data-mcp-copy="' +
            esc(c.id) +
            '">' +
            esc(tr('Copy Config', 'คัดลอกคอนฟิก')) +
            '</button>' +
            (c.cliCommand
              ? '<button type="button" class="btn btn-sm btn-ghost" data-copy-text="' +
                esc(c.cliCommand) +
                '">' +
                esc(tr('Copy CLI', 'คัดลอก CLI')) +
                '</button>'
              : '') +
            '</div>' +
            '<details class="pf-tech-details mt-sm">' +
            '<summary>' +
            esc(tr('Manual config snippet', 'ดูโค้ดคอนฟิกแบบแมนนวล')) +
            '</summary>' +
            toggleHtml +
            '<pre class="pfb-mcp-pre"><code>' +
            esc(activeSnippet) +
            '</code></pre>' +
            (note ? '<p class="pfb-mcp-note">' + esc(note) + '</p>' : '') +
            '</details>' +
            '</article>'
          );
        })
        .join('');
  }

  function resolveLivePort() {
    const portEl = byId('mcp-wizard-port', 'mcp-port-input', 'brain-mcp-port');
    if (global.location && global.location.port) {
      const locPort = parseInt(global.location.port, 10);
      if (Number.isFinite(locPort) && locPort >= 1 && locPort <= 65535) {
        if (portEl && !portEl.dataset.pfUserEdited) {
          portEl.value = String(locPort);
        }
        if (portEl && portEl.value) {
          const p = parseInt(portEl.value, 10);
          if (Number.isFinite(p) && p >= 1 && p <= 65535) return p;
        }
        return locPort;
      }
    }
    if (portEl && portEl.value) {
      const p = parseInt(portEl.value, 10);
      if (Number.isFinite(p) && p >= 1 && p <= 65535) return p;
    }
    return 7860;
  }

  function renderApiQuickSnippets(port) {
    const box = document.getElementById('api-quick-snippets');
    if (!box) return;
    const base = 'http://127.0.0.1:' + port + '/v1';
    const mcpUrl = 'http://127.0.0.1:' + port + '/mcp';
    const curlCmd =
      'curl -s ' + base + '/chat/completions \\\n' +
      '  -H "Content-Type: application/json" \\\n' +
      '  -d \'{"model":"panyaforge-brain","messages":[{"role":"user","content":"สรุปกฎโปรเจกต์ทั้งหมด"}]}\'';
    const npxCmd =
      '# Install & launch Studio + MCP + API in 1 command\n' +
      'npx github:Boom-Vitt/panyaforge\n\n' +
      '# Or install globally once\n' +
      'npm install -g github:Boom-Vitt/panyaforge && panyaforge\n\n' +
      '# Streamable HTTP MCP Endpoint\n' +
      mcpUrl;
    box.innerHTML =
      '<div class="btn-row">' +
      '<button type="button" class="btn btn-sm btn-secondary" data-copy-text="' + esc(curlCmd) + '">' + esc(tr('Copy curl', 'คัดลอก curl')) + '</button>' +
      '<button type="button" class="btn btn-sm btn-secondary" data-copy-text="' + esc(base) + '">' + esc(tr('Copy Base URL /v1', 'คัดลอก Base URL /v1')) + '</button>' +
      '<button type="button" class="btn btn-sm btn-secondary" data-copy-text="' + esc(mcpUrl) + '">' + esc(tr('Copy MCP URL', 'คัดลอก MCP URL')) + '</button>' +
      '</div>' +
      '<pre class="pfb-mcp-pre mt-sm"><code>' + esc(curlCmd) + '</code></pre>' +
      '<pre class="pfb-mcp-pre mt-sm"><code>' + esc(npxCmd) + '</code></pre>';
  }

  function showMcpLiveStatus(html, kind) {
    const box = document.getElementById('mcp-live-status');
    if (!box) return;
    box.hidden = false;
    box.className = 'mcp-status-box mt-sm' + (kind ? ' mcp-status-' + kind : '');
    box.innerHTML = html;
  }

  async function installMcpClients(clientIds, triggerBtn) {
    if (!guardLiveMode()) return;
    const ids = Array.isArray(clientIds) ? clientIds.filter(Boolean) : [];
    const btn = triggerBtn || document.getElementById('btn-mcp-install-all');
    await withBusyLock('mcp-install', btn, tr('Connecting…', 'กำลังเชื่อมต่อ…'), async () => {
      try {
        const res = await apiJson('/api/mcp/install', {
          method: 'POST',
          body: { clients: ids, all_clients: ids.length === 0 },
        });
        const results = Array.isArray(res.results) ? res.results : [];
        const connected = results.filter((r) => r.installed);
        const failed = results.filter((r) => !r.installed && String(r.message || '').toLowerCase().includes('failed'));
        const listHtml = results
          .map((r) => {
            const icon = r.installed ? '✅' : String(r.message || '').toLowerCase().includes('failed') ? '❌' : '⏭️';
            return '<li><strong>' + icon + ' ' + esc(r.name || r.client_id) + '</strong> — ' + esc(r.message || '') + '</li>';
          })
          .join('');
        const headline = connected.length > 0
          ? tr(
              'Connected ' + connected.length + ' AI app(s)! Restart or open a new session in each app to use PanyaForge MCP.',
              'เชื่อมต่อสำเร็จ ' + connected.length + ' แอป! เปิดแชต/เซสชันใหม่ในแอป AI เพื่อเริ่มใช้ความจำ PanyaForge ได้ทันที'
            )
          : tr(
              'No installed local AI apps needed updates (see details below, or use Streamable HTTP / manual snippet).',
              'ไม่พบแอป AI ที่ต้องติดตั้งเพิ่มในเครื่อง (ดูรายละเอียดด้านล่าง หรือใช้ Streamable HTTP URL ได้ทันที)'
            );
        showMcpLiveStatus(
          '<div><strong>' + esc(headline) + '</strong></div><ul class="mcp-result-list">' + listHtml + '</ul>',
          failed.length > 0 ? 'warn' : 'ok'
        );
        toast(headline, failed.length > 0 ? 'warn' : 'success');
        loadMcpClients();
      } catch (err) {
        showMcpLiveStatus('<div class="pfb-err">' + esc(errMsg(err)) + '</div>', 'err');
        toast(tr('MCP auto-connect failed: ', 'เชื่อมต่อ MCP อัตโนมัติไม่สำเร็จ: ') + errMsg(err), 'error');
      }
    });
  }

  async function testMcpLive() {
    if (!guardLiveMode()) return;
    const btn = document.getElementById('btn-mcp-test-live');
    await withBusyLock('mcp-test', btn, tr('Testing…', 'กำลังทดสอบ…'), async () => {
      try {
        const t0 = performance.now();
        const info = await apiJson('/mcp/info');
        const ms = Math.round(performance.now() - t0);
        const tools = info.toolsCount ?? info.tools_count ?? (Array.isArray(info.tools) ? info.tools.length : 0);
        const resources = info.resourcesCount ?? info.resources_count ?? (Array.isArray(info.resources) ? info.resources.length : 0);
        const prompts = info.promptsCount ?? info.prompts_count ?? (Array.isArray(info.prompts) ? info.prompts.length : 0);
        const epPath = typeof info.endpoint === 'string' && info.endpoint.startsWith('http')
          ? info.endpoint
          : 'http://127.0.0.1:' + resolveLivePort() + (info.endpoint || '/mcp');
        showMcpLiveStatus(
          '<strong>✅ ' +
            esc(tr('MCP Server Online', 'MCP Server ออนไลน์พร้อมใช้งาน')) +
            '</strong> · <code>' + esc(epPath) + '</code> · ' +
            esc(tools + ' Tools · ' + resources + ' Resources · ' + prompts + ' Prompts (' + ms + ' ms)'),
          'ok'
        );
        toast(tr('MCP is live and healthy!', 'MCP พร้อมใช้งานสมบูรณ์!'), 'success');
      } catch (err) {
        showMcpLiveStatus('<div class="pfb-err">' + esc(errMsg(err)) + '</div>', 'err');
        toast(tr('MCP test failed: ', 'ทดสอบ MCP ไม่สำเร็จ: ') + errMsg(err), 'error');
      }
    });
  }

  async function testApiLive() {
    if (!guardLiveMode()) return;
    const btn = document.getElementById('btn-api-test-live');
    await withBusyLock('api-test', btn, tr('Testing…', 'กำลังทดสอบ…'), async () => {
      try {
        const t0 = performance.now();
        const [modelsRes, chatRes] = await Promise.all([
          apiJson('/v1/models'),
          apiJson('/v1/chat/completions', {
            method: 'POST',
            body: {
              model: (document.getElementById('api-default-model') && document.getElementById('api-default-model').value) || 'panyaforge-brain',
              messages: [{ role: 'user', content: 'ping health check' }],
              dry_run: true,
            },
          }),
        ]);
        const ms = Math.round(performance.now() - t0);
        const modelCount = Array.isArray(modelsRes && modelsRes.data) ? modelsRes.data.length : 0;
        const ctxMode = (chatRes && chatRes.panyaforge_context && chatRes.panyaforge_context.upstream_mode) || 'dry_run';
        const base = 'http://127.0.0.1:' + resolveLivePort() + '/v1';
        showMcpLiveStatus(
          '<strong>✅ ' +
            esc(tr('OpenAI-Compatible API Live', 'OpenAI API พร้อมใช้งานทันที')) +
            '</strong> · <code>' + esc(base) + '</code> · ' +
            esc(modelCount + ' models · mode: ' + ctxMode + ' · ' + ms + ' ms'),
          'ok'
        );
        toast(tr('API /v1 responded in ' + ms + ' ms!', 'API /v1 ตอบกลับภายใน ' + ms + ' ms!'), 'success');
      } catch (err) {
        showMcpLiveStatus('<div class="pfb-err">' + esc(errMsg(err)) + '</div>', 'err');
        toast(tr('API test failed: ', 'ทดสอบ API ไม่สำเร็จ: ') + errMsg(err), 'error');
      }
    });
  }

  function renderApiPresets() {
    const box = document.getElementById('api-preset-chips');
    if (!box) return;
    const presets = state.apiPresets || [];
    const currentUrl = ((document.getElementById('api-upstream-url') && document.getElementById('api-upstream-url').value) || '').trim();
    box.innerHTML = presets
      .map((p) => {
        const active = currentUrl === String(p.upstream_base_url || '');
        const lbl = isThai() ? p.label_th || p.label_en : p.label_en || p.label_th;
        return (
          '<button type="button" class="quick-preset-chip' +
          (active ? ' active' : '') +
          '" data-api-preset="' + esc(p.id) + '">' +
          esc(lbl) +
          '</button>'
        );
      })
      .join('');
  }

  async function loadApiSettings() {
    if (!isLiveMode()) return;
    const port = resolveLivePort();
    renderApiQuickSnippets(port);
    try {
      const data = await apiJson('/api/brain/api-settings?port=' + port);
      state.apiPresets = Array.isArray(data.presets) ? data.presets : [];
      const s = data.settings || {};
      const urlEl = document.getElementById('api-upstream-url');
      const modelEl = document.getElementById('api-upstream-model');
      const defEl = document.getElementById('api-default-model');
      const remoteEl = document.getElementById('api-allow-remote');
      const keyBadge = document.getElementById('api-key-saved-badge');
      const v1Badge = document.getElementById('api-v1-endpoint-badge');
      if (urlEl) urlEl.value = s.upstream_base_url || '';
      if (modelEl) modelEl.value = s.upstream_model || '';
      if (defEl && s.default_model) defEl.value = s.default_model;
      if (remoteEl) remoteEl.checked = Boolean(s.allow_remote_upstream);
      if (keyBadge) keyBadge.hidden = !s.has_api_key;
      if (v1Badge && data.openai_base_url) v1Badge.textContent = data.openai_base_url;
      renderApiPresets();
    } catch (_err) {
      // Non-fatal in guest/offline views.
    }
  }

  async function saveApiSettings(clearKey) {
    if (!guardLiveMode()) return;
    const btn = document.getElementById(clearKey ? 'btn-api-clear-key' : 'btn-api-save-settings');
    const statusEl = document.getElementById('api-settings-status');
    const body = {
      upstream_base_url: ((document.getElementById('api-upstream-url') && document.getElementById('api-upstream-url').value) || '').trim(),
      upstream_model: ((document.getElementById('api-upstream-model') && document.getElementById('api-upstream-model').value) || '').trim(),
      default_model: (document.getElementById('api-default-model') && document.getElementById('api-default-model').value) || 'panyaforge-brain',
      allow_remote_upstream: Boolean(document.getElementById('api-allow-remote') && document.getElementById('api-allow-remote').checked),
      clear_api_key: Boolean(clearKey),
    };
    const keyEl = document.getElementById('api-upstream-key');
    if (!clearKey && keyEl && keyEl.value.trim()) {
      body.api_key = keyEl.value.trim();
    }
    await withBusyLock('api-save', btn, tr('Saving…', 'กำลังบันทึก…'), async () => {
      try {
        const res = await apiJson('/api/brain/api-settings', { method: 'POST', body });
        if (keyEl) keyEl.value = '';
        const s = (res && res.settings) || {};
        const keyBadge = document.getElementById('api-key-saved-badge');
        if (keyBadge) keyBadge.hidden = !s.has_api_key;
        const msg = clearKey
          ? tr('Cleared saved upstream API key.', 'ลบ API Key ที่บันทึกไว้แล้ว')
          : tr('API settings saved! Ready to use at /v1 immediately.', 'บันทึกการตั้งค่า API เรียบร้อย พร้อมใช้งานที่ /v1 ทันที!');
        if (statusEl) statusEl.innerHTML = '<span class="mcp-badge-detected">✅ ' + esc(msg) + '</span>';
        renderApiPresets();
        toast(msg, 'success');
      } catch (err) {
        if (statusEl) statusEl.innerHTML = '<div class="pfb-err">' + esc(errMsg(err)) + '</div>';
        toast(tr('Failed to save API settings: ', 'บันทึกการตั้งค่า API ไม่สำเร็จ: ') + errMsg(err), 'error');
      }
    });
  }

  async function quickCreateApiToken() {
    if (!guardLiveMode()) return;
    const btn = document.getElementById('btn-api-quick-token');
    const statusEl = document.getElementById('api-settings-status');
    await withBusyLock('api-quick-token', btn, tr('Creating…', 'กำลังสร้าง…'), async () => {
      try {
        const res = await apiJson('/api/brain/tokens', {
          method: 'POST',
          body: {
            label: 'ui-api-key-' + new Date().toISOString().slice(0, 10),
            allowed_scopes: ['default'],
            ttl_days: 30,
            permission: 'read_write',
          },
        });
        const tok = res && res.plaintext_token ? String(res.plaintext_token) : '';
        if (statusEl && tok) {
          statusEl.innerHTML =
            '<div class="qs-hit-card">' +
            '<div class="qs-hit-head"><strong>🔑 ' + esc(tr('New Local API Key (shown once)', 'API Key ใหม่ (แสดงครั้งเดียว)')) + '</strong>' +
            '<button type="button" class="btn btn-sm btn-primary" data-copy-text="' + esc(tok) + '">' + esc(tr('Copy Key', 'คัดลอก Key')) + '</button></div>' +
            '<code>' + esc(tok) + '</code></div>';
        }
        toast(tr('API Key created!', 'สร้าง API Key เรียบร้อย!'), 'success');
      } catch (err) {
        if (statusEl) statusEl.innerHTML = '<div class="pfb-err">' + esc(errMsg(err)) + '</div>';
        toast(tr('Could not create API Key: ', 'สร้าง API Key ไม่สำเร็จ: ') + errMsg(err), 'error');
      }
    });
  }

  async function loadMcpClients() {
    if (!guardLiveMode()) return;
    const btn = document.getElementById('btn-mcp-load-clients');
    const port = resolveLivePort();
    renderApiQuickSnippets(port);

    await withBusyLock('mcp-clients', btn, tr('Loading…', 'กำลังโหลด…'), async () => {
      try {
        const payload = await apiJson('/api/mcp/clients?port=' + port);
        state.mcpPayload = payload;
        state.mcpClients = normalizeMcpClients(payload);
        const endpointBadge = document.getElementById('mcp-http-endpoint-badge');
        if (endpointBadge && payload && typeof payload.http_endpoint === 'string' && payload.http_endpoint.trim()) {
          endpointBadge.textContent = payload.http_endpoint.trim();
        }
        const v1Badge = document.getElementById('api-v1-endpoint-badge');
        if (v1Badge && payload && typeof payload.openai_proxy_base_url === 'string' && payload.openai_proxy_base_url.trim()) {
          v1Badge.textContent = payload.openai_proxy_base_url.trim();
        }
        renderMcpClients();
      } catch (err) {
        const grid = document.getElementById('mcp-clients-grid');
        if (err && err.isNetwork) {
          if (grid) {
            grid.innerHTML =
              '<p class="empty-state">' +
              esc(tr('Server offline — run `panyaforge` in Terminal and this panel will reload automatically.', 'เซิร์ฟเวอร์ไม่ได้เปิดอยู่ — พิมพ์ `panyaforge` ใน Terminal แล้วหน้านี้จะโหลดให้อัตโนมัติ')) +
              '</p>';
          }
          return;
        }
        if (grid) grid.innerHTML = '<div class="pfb-err">' + esc(errMsg(err)) + '</div>';
        toast(tr('Failed to load MCP clients: ', 'โหลดรายการ MCP Clients ไม่สำเร็จ: ') + errMsg(err), 'error');
      }
    });
  }

  // --- v0.3 Evolving Skills & Video-to-Skill Studio -------------------------

  function isSafeHttpUrl(uri) {
    return /^https?:\/\//i.test(String(uri || '').trim());
  }

  function formatProofChipHtml(pr) {
    const sec = Number(pr && pr.t_sec) || 0;
    const mm = String(Math.floor(sec / 60)).padStart(2, '0');
    const ss = String(sec % 60).padStart(2, '0');
    const frag = '#t=' + mm + ':' + ss;
    const rawUri = String((pr && pr.source_uri) || '').trim();
    const caption = String((pr && pr.caption) || '').trim();
    const shortCap = caption.length > 48 ? caption.slice(0, 48) + '…' : caption;
    const fullUri = rawUri ? (rawUri.includes('#') ? rawUri : rawUri + frag) : frag;
    const label = frag + (shortCap ? ' · ' + shortCap : '');
    if (isSafeHttpUrl(rawUri)) {
      return (
        '<a class="pf-skill-proof-chip" href="' +
        esc(fullUri) +
        '" target="_blank" rel="noopener noreferrer">' +
        esc(label) +
        '</a>'
      );
    }
    return '<span class="pf-skill-proof-chip">' + esc(rawUri ? fullUri : label) + '</span>';
  }

  function formatSkillRouteBadgeText() {
    const paxa = state.paxaDefaults || {};
    const asr = paxa.audio_asr_model || 'paxalabs/paxa-poopeyasr-50m';
    const ocr = paxa.frame_ocr_model || 'wayu-ai/wayu-paxa-ocr-zero';
    const localAi = state.connectedLocalAi;
    if (localAi && localAi.configured) {
      return tr(
        'Connected AI: ' +
          (localAi.provider || 'local') +
          ' (' +
          (localAi.model || 'active') +
          ') · Paxa (' +
          asr +
          ' + ' +
          ocr +
          ')',
        'AI ที่เชื่อมไว้: ' +
          (localAi.provider || 'local') +
          ' (' +
          (localAi.model || 'active') +
          ') · Paxa (' +
          asr +
          ' + ' +
          ocr +
          ')'
      );
    }
    return tr(
      'AI Route: Connected MCP / Local AI · Paxa (' + asr + ' + ' + ocr + ')',
      'เส้นทาง AI: MCP / Local AI ที่เชื่อมไว้ · Paxa (' + asr + ' + ' + ocr + ')'
    );
  }

  function renderSkillRouteBadges() {
    const text = formatSkillRouteBadgeText();
    ['qs-video-route-badge', 'brain-skill-route-badge'].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.textContent = text;
    });
  }

  function seekVideoElement(video, targetSec) {
    return new Promise((resolve) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        video.removeEventListener('seeked', done);
        video.removeEventListener('error', done);
        resolve();
      };
      const timer = setTimeout(done, 1500);
      const finish = () => {
        clearTimeout(timer);
        done();
      };
      video.addEventListener('seeked', finish, { once: true });
      video.addEventListener('error', finish, { once: true });
      try {
        video.currentTime = Math.max(0, targetSec);
      } catch (_err) {
        finish();
      }
    });
  }

  async function sampleVideoKeyframes(file, infoEl) {
    if (!file || typeof document === 'undefined' || typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') {
      return [];
    }
    if (infoEl) {
      infoEl.textContent = tr('Sampling keyframes in browser memory…', 'กำลังสุ่มภาพเฟรมสำคัญในเบราว์เซอร์…');
    }
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    const objectUrl = URL.createObjectURL(file);
    try {
      video.src = objectUrl;
      await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('Video metadata timeout')), 12000);
        video.onloadedmetadata = () => {
          clearTimeout(timer);
          resolve();
        };
        video.onerror = () => {
          clearTimeout(timer);
          reject(new Error('Unsupported video format'));
        };
      });

      const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
      const sampleCount = duration > 0 ? Math.min(18, Math.max(4, Math.ceil(duration / 4))) : 1;
      const candidates = [];
      for (let i = 0; i < sampleCount; i++) {
        candidates.push(sampleCount === 1 ? 0 : (duration * i) / sampleCount);
      }

      const diffW = 64;
      const diffH = 36;
      const diffCanvas = document.createElement('canvas');
      diffCanvas.width = diffW;
      diffCanvas.height = diffH;
      const diffCtx = diffCanvas.getContext('2d', { willReadFrequently: true });

      const vw = Math.max(1, video.videoWidth || 640);
      const vh = Math.max(1, video.videoHeight || 360);
      const scale = Math.min(1, 960 / vw, 540 / vh);
      const outCanvas = document.createElement('canvas');
      outCanvas.width = Math.max(1, Math.round(vw * scale));
      outCanvas.height = Math.max(1, Math.round(vh * scale));
      const outCtx = outCanvas.getContext('2d');

      if (!diffCtx || !outCtx) return [];

      let prevData = null;
      const scored = [];
      for (let i = 0; i < candidates.length; i++) {
        const t = candidates[i];
        await seekVideoElement(video, t);
        diffCtx.drawImage(video, 0, 0, diffW, diffH);
        const cur = diffCtx.getImageData(0, 0, diffW, diffH).data;
        let diff = i === 0 ? 999 : 0;
        if (prevData) {
          let sum = 0;
          for (let p = 0; p < cur.length; p += 4) {
            sum +=
              Math.abs(cur[p] - prevData[p]) +
              Math.abs(cur[p + 1] - prevData[p + 1]) +
              Math.abs(cur[p + 2] - prevData[p + 2]);
          }
          diff = sum / ((cur.length / 4) * 3);
        }
        prevData = new Uint8ClampedArray(cur);
        if (i === 0 || diff >= 12 || scored.length < 2) {
          outCtx.drawImage(video, 0, 0, outCanvas.width, outCanvas.height);
          const dataUrl = outCanvas.toDataURL('image/jpeg', 0.72);
          if (dataUrl && dataUrl.length <= 524288) {
            scored.push({ t_sec: Math.round(t), data_url: dataUrl, diff });
          }
        }
        if (scored.length >= 6 && diff >= 12) break;
      }

      const selected = scored.slice(0, 6).map((item) => ({
        t_sec: item.t_sec,
        data_url: item.data_url,
      }));
      if (infoEl) {
        infoEl.textContent = selected.length
          ? tr(
              'Sampled ' + selected.length + ' keyframes in memory (0 written to disk)',
              'สุ่มภาพ ' + selected.length + ' เฟรมในหน่วยความจำแล้ว (ไม่เขียนลงดิสก์)'
            )
          : tr('No keyframes extracted from video', 'ไม่สามารถสุ่มภาพเฟรมจากวิดีโอได้');
      }
      return selected;
    } catch (err) {
      if (infoEl) {
        infoEl.textContent = tr('Keyframe sampling skipped: ', 'ข้ามการสุ่มภาพ: ') + errMsg(err);
      }
      return [];
    } finally {
      video.removeAttribute('src');
      if (typeof video.load === 'function') {
        try {
          video.load();
        } catch (_e) {
          // Ignore load reset failures.
        }
      }
      URL.revokeObjectURL(objectUrl);
    }
  }

  function renderDraftCardHtml(draft, contextKey) {
    const flags = Array.isArray(draft && draft.safety_flags) ? draft.safety_flags : [];
    const hasFlags = flags.length > 0;
    const steps = Array.isArray(draft && draft.steps) ? draft.steps : [];
    const proofs = Array.isArray(draft && draft.proof_refs) ? draft.proof_refs : [];
    const prov = String((draft && draft.provenance) || 'external_video').toLowerCase();
    const selId = 'pf-draft-prov-' + contextKey + '-' + String(draft.id || '');
    const chkId = 'pf-draft-safety-' + contextKey + '-' + String(draft.id || '');

    return (
      '<article class="pf-skill-item" data-skill-draft-card="' +
      esc(draft.id) +
      '">' +
      '<div class="pf-skill-item-head">' +
      '<strong>' +
      esc(draft.title || draft.id) +
      '</strong>' +
      '<span class="pf-skill-badges">' +
      '<span class="pf-skill-badge">' +
      esc(tr('Lv.0 Quarantined', 'Lv.0 กักกัน')) +
      '</span>' +
      '<span class="pf-skill-badge">' +
      esc(draft.scope || 'default') +
      '</span>' +
      '</span>' +
      '</div>' +
      (hasFlags
        ? '<div class="pf-skill-safety-gate" role="alert">' +
          '<strong>' +
          esc(tr('Safety Gate Triggered — Manual Confirmation Required', 'ตรวจพบธงความปลอดภัย — ต้องยืนยันก่อนอนุมัติ')) +
          '</strong>' +
          '<div>' +
          esc(tr('Matched flags: ', 'ธงที่ตรวจพบ: ')) +
          flags.map((f) => '<code>' + esc(f) + '</code>').join(' ') +
          '</div>' +
          '<label class="pf-skill-check" for="' +
          esc(chkId) +
          '">' +
          '<input type="checkbox" id="' +
          esc(chkId) +
          '" data-skill-confirm-safety="' +
          esc(draft.id) +
          '">' +
          '<span>' +
          esc(
            tr(
              'I reviewed these commands/flags and confirm promoting this draft.',
              'ฉันตรวจสอบคำสั่ง/ธงความปลอดภัยเหล่านี้แล้ว และยืนยันให้อนุมัติร่างทักษะนี้'
            )
          ) +
          '</span>' +
          '</label>' +
          '</div>'
        : '') +
      (steps.length
        ? '<ol class="pf-skill-steps">' +
          steps
            .slice(0, 5)
            .map((s) => '<li>' + esc(s) + '</li>')
            .join('') +
          '</ol>'
        : '') +
      (proofs.length
        ? '<div class="pf-skill-proofs">' + proofs.slice(0, 4).map(formatProofChipHtml).join('') + '</div>'
        : '') +
      '<div class="pf-skill-form-foot">' +
      '<select id="' +
      esc(selId) +
      '" data-skill-draft-prov="' +
      esc(draft.id) +
      '" aria-label="Approval provenance">' +
      '<option value="external_video"' +
      (prov === 'external_video' ? ' selected' : '') +
      '>' +
      esc(tr('External Video (Lv.1 [unverified])', 'วิดีโอภายนอก (Lv.1 [ยังไม่ยืนยัน])')) +
      '</option>' +
      '<option value="first_party_sop"' +
      (prov === 'first_party_sop' ? ' selected' : '') +
      '>' +
      esc(tr('My SOP (First-Party Lv.2)', 'SOP ของฉัน (ยืนยันเอง Lv.2)')) +
      '</option>' +
      '</select>' +
      '<div class="btn-row">' +
      '<button type="button" class="btn btn-primary btn-sm" data-skill-approve="' +
      esc(draft.id) +
      '"' +
      (hasFlags ? ' disabled' : '') +
      '>' +
      esc(tr('Approve & Promote', 'อนุมัติและยกระดับ')) +
      '</button>' +
      '<button type="button" class="btn btn-secondary btn-sm" data-skill-reject="' +
      esc(draft.id) +
      '">' +
      esc(tr('Reject', 'ปฏิเสธ')) +
      '</button>' +
      '</div>' +
      '</div>' +
      '</article>'
    );
  }

  function renderSkillDraftsList() {
    const container = document.getElementById('brain-skill-drafts-list');
    if (!container) return;
    const drafts = Array.isArray(state.skillDrafts) ? state.skillDrafts : [];
    if (!drafts.length) {
      container.innerHTML =
        '<p class="pfb-muted">' +
        esc(tr('No pending Lv.0 drafts in queue.', 'ไม่มีร่างทักษะ Lv.0 รออนุมัติ')) +
        '</p>';
      return;
    }
    container.innerHTML = drafts.map((d) => renderDraftCardHtml(d, 'brain')).join('');
  }

  function renderActiveSkillsList() {
    const container = document.getElementById('brain-skills-list');
    if (!container) return;
    const skills = Array.isArray(state.skills) ? state.skills : [];
    const nodeById = new Map((state.skillNodes || []).map((n) => [n.id, n]));
    const active = skills.filter((s) => {
      const lv = String((s && s.level) || '').toLowerCase();
      return lv !== 'lv0_quarantined' && String((s && s.status) || '').toLowerCase() !== 'quarantined';
    });
    if (!active.length) {
      container.innerHTML =
        '<p class="pfb-muted">' +
        esc(tr('No active skills yet. Extract a video/transcript draft or run consolidation.', 'ยังไม่มีทักษะที่ใช้งาน ลองสกัดจากวิดีโอ/บทถอดความหรือรัน Consolidation')) +
        '</p>';
      return;
    }
    container.innerHTML = active
      .map((skill) => {
        const node = nodeById.get(skill.id) || {};
        const lvStr = String(skill.level || '').toLowerCase();
        const lvNum =
          typeof node.level_num === 'number'
            ? node.level_num
            : lvStr === 'lv3_verified'
              ? 3
              : lvStr === 'lv2_trusted'
                ? 2
                : 1;
        const lvBadge =
          lvNum === 3
            ? tr('Lv.3 Verified', 'Lv.3 ยืนยันจากการใช้งานจริง')
            : lvNum === 2
              ? tr('Lv.2 Trusted', 'Lv.2 เชื่อถือได้')
              : tr('Lv.1 Draft [unverified]', 'Lv.1 ร่าง [ยังไม่ยืนยัน]');
        const prov = String(skill.provenance || node.provenance || 'mined_session').toLowerCase();
        const provLabel =
          prov === 'first_party_sop'
            ? tr('My SOP', 'SOP ของฉัน')
            : prov === 'external_video'
              ? tr('External Video', 'วิดีโอภายนอก')
              : tr('Mined Session', 'สกัดจากแชต');
        const execStats = skill.exec_stats || {};
        const plasticity = Number.isFinite(Number(node.plasticity))
          ? Number(node.plasticity)
          : Number.isFinite(Number(execStats.plasticity))
            ? Number(execStats.plasticity)
            : 1.0;
        const retention = Number.isFinite(Number(node.retention)) ? Number(node.retention) : 1.0;
        const status = String(skill.status || node.status || 'active').toLowerCase();
        const isDisputed = status === 'disputed' || plasticity < 0.85;
        const isStale = Boolean(node.stale_candidate) || retention < 0.45;
        const worked = Number.isFinite(Number(node.worked_count))
          ? Number(node.worked_count)
          : Number(execStats.worked_count) || 0;
        const outdated = Number.isFinite(Number(node.outdated_count))
          ? Number(node.outdated_count)
          : Number(execStats.outdated_count) || 0;
        const proofs = Array.isArray(skill.proof_refs) && skill.proof_refs.length
          ? skill.proof_refs
          : Array.isArray(node.proof_refs)
            ? node.proof_refs
            : [];
        const steps = Array.isArray(skill.steps) ? skill.steps : [];

        return (
          '<article class="pf-skill-item' +
          (isDisputed ? ' is-disputed' : '') +
          (isStale ? ' is-stale' : '') +
          '" data-skill-id="' +
          esc(skill.id) +
          '">' +
          '<div class="pf-skill-item-head">' +
          '<strong>' +
          esc(skill.title || skill.id) +
          '</strong>' +
          '<span class="pf-skill-badges">' +
          '<span class="pf-skill-badge lv-' +
          esc(String(lvNum)) +
          '">' +
          esc(lvBadge) +
          '</span>' +
          '<span class="pf-skill-badge">' +
          esc(provLabel) +
          '</span>' +
          '<span class="pf-skill-badge">' +
          esc(plasticity.toFixed(2) + 'x') +
          '</span>' +
          '<span class="pf-skill-badge">' +
          esc(Math.round(retention * 100) + '%') +
          '</span>' +
          (isStale ? '<span class="pf-skill-badge pf-skill-badge-stale">[stale]</span>' : '') +
          (isDisputed ? '<span class="pf-skill-badge pf-skill-badge-disputed">disputed</span>' : '') +
          '</span>' +
          '</div>' +
          (steps.length
            ? '<ol class="pf-skill-steps">' +
              steps
                .slice(0, 4)
                .map((s) => '<li>' + esc(s) + '</li>')
                .join('') +
              '</ol>'
            : '') +
          (proofs.length
            ? '<div class="pf-skill-proofs">' + proofs.slice(0, 4).map(formatProofChipHtml).join('') + '</div>'
            : '') +
          '<div class="pf-skill-form-foot">' +
          '<span class="pfb-muted">' +
          esc(
            tr(
              'Outcomes: ' + worked + ' worked · ' + outdated + ' outdated',
              'ผลใช้งาน: สำเร็จ ' + worked + ' · ล้าสมัย ' + outdated
            )
          ) +
          '</span>' +
          '<div class="btn-row">' +
          '<button type="button" class="btn btn-secondary btn-sm" data-skill-outcome="worked" data-skill-target="' +
          esc(skill.id) +
          '">✓ ' +
          esc(tr('Worked', 'ใช้ได้ผล')) +
          '</button>' +
          '<button type="button" class="btn btn-secondary btn-sm" data-skill-outcome="outdated" data-skill-target="' +
          esc(skill.id) +
          '">✗ ' +
          esc(tr('Outdated', 'ล้าสมัย')) +
          '</button>' +
          '<button type="button" class="btn btn-secondary btn-sm" data-skill-copy-md="' +
          esc(skill.id) +
          '">' +
          esc(tr('Copy SKILL.md', 'คัดลอก SKILL.md')) +
          '</button>' +
          '<button type="button" class="btn btn-secondary btn-sm" data-skill-download-md="' +
          esc(skill.id) +
          '">' +
          esc(tr('Download SKILL.md', 'ดาวน์โหลด SKILL.md')) +
          '</button>' +
          '</div>' +
          '</div>' +
          '</article>'
        );
      })
      .join('');
  }

  async function loadSkillsStudio() {
    if (!isLiveMode()) return null;
    try {
      const data = await apiJson('/api/brain/skills?include_drafts=true');
      state.skills = Array.isArray(data && data.skills) ? data.skills : [];
      state.skillNodes = Array.isArray(data && data.skill_nodes) ? data.skill_nodes : [];
      state.skillDrafts = Array.isArray(data && data.drafts) ? data.drafts : [];
      state.connectedLocalAi = (data && data.connected_local_ai) || null;
      state.paxaDefaults = (data && data.paxa_defaults) || null;
      state.tier1Tools = (data && data.tier1_tools) || null;
      renderSkillRouteBadges();
      renderSkillDraftsList();
      renderActiveSkillsList();
      return data;
    } catch (err) {
      if (!isAbortError(err)) {
        const listEl = document.getElementById('brain-skills-list');
        if (listEl && !state.skills.length) {
          listEl.innerHTML = '<div class="pfb-err">' + esc(errMsg(err)) + '</div>';
        }
      }
      return null;
    }
  }

  async function submitVideoToSkill(opts) {
    if (!guardLiveMode()) return null;
    const urlEl = document.getElementById(opts.urlId);
    const titleEl = document.getElementById(opts.titleId);
    const provEl = document.getElementById(opts.provId);
    const scopeEl = opts.scopeId ? document.getElementById(opts.scopeId) : null;
    const fileEl = document.getElementById(opts.fileId);
    const transcriptEl = document.getElementById(opts.transcriptId);
    const networkEl = document.getElementById(opts.networkId);
    const infoEl = document.getElementById(opts.infoId);
    const btnEl = document.getElementById(opts.btnId);
    const outEl = document.getElementById(opts.outId);

    const sourceUri = urlEl ? urlEl.value.trim() : '';
    const titleHint = titleEl ? titleEl.value.trim() : '';
    const transcript = transcriptEl ? transcriptEl.value.trim() : '';
    const provenance = provEl ? provEl.value : 'external_video';
    const scope = scopeEl && scopeEl.value.trim() ? scopeEl.value.trim() : 'default';
    const allowNetwork = Boolean(networkEl && networkEl.checked);
    const file = fileEl && fileEl.files && fileEl.files[0] ? fileEl.files[0] : null;

    let keyframes = state.skillKeyframes[opts.fileId] || [];
    if (file && !keyframes.length) {
      keyframes = await sampleVideoKeyframes(file, infoEl);
      state.skillKeyframes[opts.fileId] = keyframes;
    }

    if (!sourceUri && !transcript && !keyframes.length) {
      toast(
        tr(
          'Enter a video URL/path, paste a transcript/SRT, or select a local video file.',
          'กรุณาใส่ลิงก์วิดีโอ วางบทถอดความ/SRT หรือเลือกไฟล์วิดีโอในเครื่อง'
        ),
        'warn'
      );
      return null;
    }

    return withBusyLock('skill-video-' + opts.contextKey, btnEl, tr('Extracting…', 'กำลังสกัด…'), async () => {
      try {
        const res = await apiJson('/api/brain/skills/video', {
          method: 'POST',
          body: {
            source_uri: sourceUri || (file ? file.name : null),
            title_hint: titleHint || null,
            transcript: transcript || null,
            keyframes,
            provenance,
            scope,
            allow_network: allowNetwork,
          },
        });
        if (res && res.connected_local_ai) {
          state.connectedLocalAi = res.connected_local_ai;
          renderSkillRouteBadges();
        }
        const draft = res && res.draft;
        const capNotice = res && res.capabilities && res.capabilities.capability_notice;
        if (outEl) {
          outEl.hidden = false;
          outEl.innerHTML =
            (capNotice
              ? '<div class="pfb-muted" style="margin-bottom:6px">' + esc(capNotice) + '</div>'
              : '') + (draft ? renderDraftCardHtml(draft, opts.contextKey) : '');
        }
        toast(
          tr('Extracted quarantined Lv.0 skill draft!', 'สกัดร่างทักษะ Lv.0 เข้าเขตกักกันสำเร็จ!'),
          'success'
        );
        await loadSkillsStudio();
        return res;
      } catch (err) {
        if (outEl) {
          outEl.hidden = false;
          outEl.innerHTML = '<div class="pfb-err">' + esc(errMsg(err)) + '</div>';
        }
        toast(tr('Video-to-Skill failed: ', 'แปลงวิดีโอเป็นทักษะไม่สำเร็จ: ') + errMsg(err), 'error');
        return null;
      }
    });
  }

  async function approveSkillDraft(draftId, cardRoot, btnEl) {
    if (!guardLiveMode() || !draftId) return null;
    const provSel = cardRoot ? cardRoot.querySelector('[data-skill-draft-prov]') : null;
    const safetyChk = cardRoot ? cardRoot.querySelector('[data-skill-confirm-safety]') : null;
    if (safetyChk && !safetyChk.checked) {
      toast(
        tr(
          'Please check the safety confirmation box before approving this flagged draft.',
          'กรุณาติ๊กยืนยันธงความปลอดภัยก่อนอนุมัติร่างทักษะนี้'
        ),
        'warn'
      );
      return null;
    }
    const provenance = provSel ? provSel.value : 'external_video';
    const confirmSafetyFlags = Boolean(safetyChk && safetyChk.checked);

    return withBusyLock('skill-approve-' + draftId, btnEl, tr('Approving…', 'กำลังอนุมัติ…'), async () => {
      try {
        const res = await apiJson('/api/brain/skills/drafts/' + encodeURIComponent(draftId) + '/approve', {
          method: 'POST',
          body: {
            provenance,
            confirm_safety_flags: confirmSafetyFlags,
          },
        });
        if (typeof CustomEvent === 'function') {
          global.dispatchEvent(
            new CustomEvent('pf:skill-approved', {
              detail: { skill: res && res.skill, skillNode: res && res.skill_node },
            })
          );
        }
        if (cardRoot && cardRoot.closest && (cardRoot.closest('#qs-video-draft-result') || cardRoot.closest('#brain-skill-ingest-status'))) {
          const lvNum = res && res.skill_node ? res.skill_node.level_num : provenance === 'first_party_sop' ? 2 : 1;
          cardRoot.innerHTML =
            '<div class="pfb-ok-notice">' +
            esc(
              tr(
                'Approved & promoted to Lv.' + lvNum + '!',
                'อนุมัติและยกระดับเป็น Lv.' + lvNum + ' แล้ว!'
              )
            ) +
            '</div>';
        }
        toast(tr('Skill approved and promoted!', 'อนุมัติทักษะและอัปเดตสมอง 3 มิติแล้ว!'), 'success');
        await loadSkillsStudio();
        return res;
      } catch (err) {
        toast(tr('Approval failed: ', 'อนุมัติไม่สำเร็จ: ') + errMsg(err), 'error');
        return null;
      }
    });
  }

  async function rejectSkillDraft(draftId, cardRoot, btnEl) {
    if (!guardLiveMode() || !draftId) return null;
    return withBusyLock('skill-reject-' + draftId, btnEl, tr('Rejecting…', 'กำลังปฏิเสธ…'), async () => {
      try {
        await apiJson('/api/brain/skills/drafts/' + encodeURIComponent(draftId) + '/reject', {
          method: 'POST',
          body: {},
        });
        if (cardRoot && cardRoot.closest && (cardRoot.closest('#qs-video-draft-result') || cardRoot.closest('#brain-skill-ingest-status'))) {
          cardRoot.innerHTML = '<div class="pfb-muted">' + esc(tr('Draft rejected.', 'ปฏิเสธร่างทักษะแล้ว')) + '</div>';
        }
        toast(tr('Draft rejected.', 'ปฏิเสธร่างทักษะแล้ว'), 'info');
        await loadSkillsStudio();
        return true;
      } catch (err) {
        toast(tr('Reject failed: ', 'ปฏิเสธไม่สำเร็จ: ') + errMsg(err), 'error');
        return null;
      }
    });
  }

  async function reportSkillOutcome(skillId, outcome, btnEl) {
    if (!guardLiveMode() || !skillId) return null;
    return withBusyLock('skill-outcome-' + skillId, btnEl, null, async () => {
      try {
        const res = await apiJson('/api/brain/skills/' + encodeURIComponent(skillId) + '/outcome', {
          method: 'POST',
          body: { outcome },
        });
        toast(
          outcome === 'worked'
            ? tr('Recorded ✓ Worked — plasticity strengthened.', 'บันทึก ✓ ใช้ได้ผล — เพิ่มค่า Plasticity แล้ว')
            : tr('Recorded ✗ Outdated — plasticity decayed.', 'บันทึก ✗ ล้าสมัย — ลดค่า Plasticity แล้ว'),
          outcome === 'worked' ? 'success' : 'warn'
        );
        await loadSkillsStudio();
        if (typeof PF.refreshHeroBrainData === 'function') {
          PF.refreshHeroBrainData();
        }
        return res;
      } catch (err) {
        toast(tr('Outcome update failed: ', 'อัปเดตผลใช้งานไม่สำเร็จ: ') + errMsg(err), 'error');
        return null;
      }
    });
  }

  async function exportSkillMd(skillId, download, btnEl) {
    if (!guardLiveMode() || !skillId) return null;
    return withBusyLock('skill-export-' + skillId, btnEl, null, async () => {
      try {
        const res = await apiJson('/api/brain/skills/' + encodeURIComponent(skillId) + '/export-md');
        const markdown = String((res && res.markdown) || '');
        if (!markdown) {
          toast(tr('No SKILL.md returned.', 'ไม่พบเนื้อหา SKILL.md'), 'warn');
          return null;
        }
        if (download) {
          downloadTextFile((res && res.filename) || 'SKILL.md', markdown, 'text/markdown;charset=utf-8');
          toast(tr('Downloaded SKILL.md', 'ดาวน์โหลด SKILL.md แล้ว'), 'success');
        } else {
          await copyToClipboard(markdown, tr('Copied SKILL.md to clipboard!', 'คัดลอก SKILL.md แล้ว!'));
        }
        return res;
      } catch (err) {
        toast(tr('Export SKILL.md failed: ', 'ส่งออก SKILL.md ไม่สำเร็จ: ') + errMsg(err), 'error');
        return null;
      }
    });
  }

  function wireSkillsContainerEvents(rootEl) {
    if (!rootEl || rootEl.dataset.pfSkillEventsBound) return;
    rootEl.dataset.pfSkillEventsBound = '1';

    rootEl.addEventListener('change', (evt) => {
      const chk = evt.target && evt.target.closest ? evt.target.closest('[data-skill-confirm-safety]') : null;
      if (!chk) return;
      const card = chk.closest('[data-skill-draft-card]');
      const approveBtn = card ? card.querySelector('[data-skill-approve]') : null;
      if (approveBtn) {
        approveBtn.disabled = !chk.checked;
      }
    });

    rootEl.addEventListener('click', (evt) => {
      const target = evt.target && evt.target.closest ? evt.target.closest('button') : null;
      if (!target) return;

      const approveId = target.getAttribute('data-skill-approve');
      if (approveId) {
        approveSkillDraft(approveId, target.closest('[data-skill-draft-card]'), target);
        return;
      }
      const rejectId = target.getAttribute('data-skill-reject');
      if (rejectId) {
        rejectSkillDraft(rejectId, target.closest('[data-skill-draft-card]'), target);
        return;
      }
      const outcomeVal = target.getAttribute('data-skill-outcome');
      const outcomeTarget = target.getAttribute('data-skill-target');
      if (outcomeVal && outcomeTarget) {
        reportSkillOutcome(outcomeTarget, outcomeVal, target);
        return;
      }
      const copyId = target.getAttribute('data-skill-copy-md');
      if (copyId) {
        exportSkillMd(copyId, false, target);
        return;
      }
      const dlId = target.getAttribute('data-skill-download-md');
      if (dlId) {
        exportSkillMd(dlId, true, target);
      }
    });
  }

  function wireSkillsStudioEvents() {
    const qsFile = document.getElementById('qs-video-file');
    if (qsFile && !qsFile.dataset.pfSkillFileBound) {
      qsFile.dataset.pfSkillFileBound = '1';
      qsFile.addEventListener('change', async () => {
        const f = qsFile.files && qsFile.files[0];
        state.skillKeyframes['qs-video-file'] = f
          ? await sampleVideoKeyframes(f, document.getElementById('qs-video-keyframe-info'))
          : [];
      });
    }

    const brainFile = document.getElementById('brain-skill-file');
    if (brainFile && !brainFile.dataset.pfSkillFileBound) {
      brainFile.dataset.pfSkillFileBound = '1';
      brainFile.addEventListener('change', async () => {
        const f = brainFile.files && brainFile.files[0];
        state.skillKeyframes['brain-skill-file'] = f
          ? await sampleVideoKeyframes(f, document.getElementById('brain-skill-keyframe-info'))
          : [];
      });
    }

    const qsSubmit = document.getElementById('qs-video-submit-btn');
    if (qsSubmit && !qsSubmit.dataset.pfSkillBtnBound) {
      qsSubmit.dataset.pfSkillBtnBound = '1';
      qsSubmit.addEventListener('click', () =>
        submitVideoToSkill({
          contextKey: 'qs',
          urlId: 'qs-video-url',
          titleId: 'qs-video-title',
          provId: 'qs-video-provenance',
          fileId: 'qs-video-file',
          transcriptId: 'qs-video-transcript',
          networkId: 'qs-video-allow-network',
          infoId: 'qs-video-keyframe-info',
          btnId: 'qs-video-submit-btn',
          outId: 'qs-video-draft-result',
        })
      );
    }

    const brainSubmit = document.getElementById('btn-brain-skill-ingest');
    if (brainSubmit && !brainSubmit.dataset.pfSkillBtnBound) {
      brainSubmit.dataset.pfSkillBtnBound = '1';
      brainSubmit.addEventListener('click', () =>
        submitVideoToSkill({
          contextKey: 'brain',
          urlId: 'brain-skill-url',
          titleId: 'brain-skill-title',
          provId: 'brain-skill-provenance',
          scopeId: 'brain-skill-scope',
          fileId: 'brain-skill-file',
          transcriptId: 'brain-skill-transcript',
          networkId: 'brain-skill-allow-network',
          infoId: 'brain-skill-keyframe-info',
          btnId: 'btn-brain-skill-ingest',
          outId: 'brain-skill-ingest-status',
        })
      );
    }

    const refreshDraftsBtn = document.getElementById('btn-brain-skill-drafts-refresh');
    if (refreshDraftsBtn && !refreshDraftsBtn.dataset.pfSkillBtnBound) {
      refreshDraftsBtn.dataset.pfSkillBtnBound = '1';
      refreshDraftsBtn.addEventListener('click', () => {
        if (!guardLiveMode()) return;
        withBusyLock('skill-drafts-refresh', refreshDraftsBtn, null, loadSkillsStudio);
      });
    }

    const refreshSkillsBtn = document.getElementById('btn-brain-skills-refresh');
    if (refreshSkillsBtn && !refreshSkillsBtn.dataset.pfSkillBtnBound) {
      refreshSkillsBtn.dataset.pfSkillBtnBound = '1';
      refreshSkillsBtn.addEventListener('click', () => {
        if (!guardLiveMode()) return;
        withBusyLock('skills-refresh', refreshSkillsBtn, null, loadSkillsStudio);
      });
    }

    wireSkillsContainerEvents(document.getElementById('qs-video-draft-result'));
    wireSkillsContainerEvents(document.getElementById('brain-skills-panel'));
  }

  // --- Tab Activation & Event Wiring ----------------------------------------

  function refreshGovernance() {
    try {
      if (PF.governance && typeof PF.governance.refresh === 'function') PF.governance.refresh();
    } catch (_err) {
      // Governance module refresh is optional and non-fatal.
    }
  }

  function refreshBeyondPaper() {
    if (state.beyondPaperRefreshTimer) {
      clearTimeout(state.beyondPaperRefreshTimer);
    }
    state.beyondPaperRefreshTimer = setTimeout(() => {
      state.beyondPaperRefreshTimer = null;
      try {
        if (PF.beyondPaper && typeof PF.beyondPaper.refresh === 'function') {
          const result = PF.beyondPaper.refresh();
          if (result && typeof result.catch === 'function') {
            result.catch(() => {});
          }
        }
      } catch (_err) {
        // Beyond Paper module refresh is optional and non-fatal.
      }
    }, 120);
  }

  async function refresh() {
    if (!isLiveMode()) {
      renderOfflineNotice();
      return null;
    }
    refreshGovernance();
    refreshBeyondPaper();
    return Promise.all([
      loadOverview(),
      loadReadiness(),
      loadSkillsStudio(),
      loadGraphSnapshot(),
      loadMemories(),
      loadTimeline(),
    ]);
  }

  async function onBrainTabOpened() {
    renderOfflineNotice();
    requestAnimationFrame(() => {
      resizeGraphCanvas();
      renderGraphCanvas();
    });

    if (!isLiveMode()) return;

    refreshGovernance();
    refreshBeyondPaper();

    if (!state.loadedOnce) {
      state.loadedOnce = true;
      await Promise.all([
        loadOverview(),
        loadReadiness(),
        loadSkillsStudio(),
        loadGraphSnapshot(),
        loadMemories(),
        loadTimeline(),
        loadMcpClients(),
        loadApiSettings(),
      ]);
    } else {
      loadOverview();
      loadReadiness();
      loadSkillsStudio();
    }
  }

  function wireDomEvents() {
    wireSkillsStudioEvents();
    // Ingest, Sync & 1-Click Backup
    const btnIngest = document.getElementById('btn-brain-ingest');
    if (btnIngest) btnIngest.addEventListener('click', () => runBrainIngest(false));

    const btnSyncAll = document.getElementById('btn-brain-sync-all');
    if (btnSyncAll) btnSyncAll.addEventListener('click', () => runBrainIngest(true));

    const btnBackup = document.getElementById('btn-brain-backup');
    if (btnBackup) btnBackup.addEventListener('click', runBrainBackup);

    const btnRefresh = byId('btn-brain-refresh');
    if (btnRefresh) {
      btnRefresh.addEventListener('click', () => {
        if (!guardLiveMode()) return;
        withBusyLock('brain-refresh', btnRefresh, null, refresh);
      });
    }

    const btnMcpInstallAll = document.getElementById('btn-mcp-install-all');
    if (btnMcpInstallAll) btnMcpInstallAll.addEventListener('click', () => installMcpClients([], btnMcpInstallAll));

    const btnMcpTest = document.getElementById('btn-mcp-test-live');
    if (btnMcpTest) btnMcpTest.addEventListener('click', testMcpLive);

    const btnApiTest = document.getElementById('btn-api-test-live');
    if (btnApiTest) btnApiTest.addEventListener('click', testApiLive);

    const btnApiSave = document.getElementById('btn-api-save-settings');
    if (btnApiSave) btnApiSave.addEventListener('click', () => saveApiSettings(false));

    const btnApiClear = document.getElementById('btn-api-clear-key');
    if (btnApiClear) btnApiClear.addEventListener('click', () => saveApiSettings(true));

    const btnApiQuickTok = document.getElementById('btn-api-quick-token');
    if (btnApiQuickTok) btnApiQuickTok.addEventListener('click', quickCreateApiToken);

    const portEl = document.getElementById('mcp-wizard-port');
    if (portEl) {
      portEl.addEventListener('input', () => {
        portEl.dataset.pfUserEdited = '1';
      });
    }

    // Graph Explorer controls
    bindGraphCanvasEvents();

    const btnZoomIn = document.getElementById('btn-graph-zoom-in');
    if (btnZoomIn) btnZoomIn.addEventListener('click', () => zoomGraph(1.25));

    const btnZoomOut = document.getElementById('btn-graph-zoom-out');
    if (btnZoomOut) btnZoomOut.addEventListener('click', () => zoomGraph(1 / 1.25));

    const btnZoomReset = document.getElementById('btn-graph-zoom-reset');
    if (btnZoomReset) btnZoomReset.addEventListener('click', resetGraphView);

    const btnMermaid = document.getElementById('btn-graph-export-mermaid');
    if (btnMermaid) btnMermaid.addEventListener('click', exportGraphMermaid);

    const btnGraphml = document.getElementById('btn-graph-export-graphml');
    if (btnGraphml) btnGraphml.addEventListener('click', exportGraphGraphml);

    const btnGraphReload = byId('btn-graph-reload', 'btn-graph-refresh');
    if (btnGraphReload) btnGraphReload.addEventListener('click', loadGraphSnapshot);

    ['graph-max-nodes', 'brain-graph-max-nodes', 'graph-entity-type', 'brain-graph-entity-type', 'graph-filter-type', 'graph-filter-community', 'graph-community-filter', 'brain-graph-community'].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.addEventListener('change', loadGraphSnapshot);
    });

    const colorModeEl = byId('graph-color-mode', 'brain-graph-color');
    if (colorModeEl) colorModeEl.addEventListener('change', renderGraphCanvas);

    const graphEntitySearchEl = document.getElementById('graph-entity-search');
    if (graphEntitySearchEl) {
      graphEntitySearchEl.addEventListener('input', () => {
        scheduleGraphEntitySearch(graphEntitySearchEl.value);
      });
      graphEntitySearchEl.addEventListener('focus', () => {
        if (graphEntitySearchEl.value && graphEntitySearchEl.value.trim()) {
          if (state.graph.searchResults.length > 0) {
            renderGraphEntitySearchResults(state.graph.searchResults, graphEntitySearchEl.value);
          } else {
            scheduleGraphEntitySearch(graphEntitySearchEl.value);
          }
        }
      });
      graphEntitySearchEl.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
          clearGraphEntitySearchResults();
          return;
        }
        if (e.key === 'Enter') {
          e.preventDefault();
          const q = (graphEntitySearchEl.value || '').trim();
          if (!q) return;
          if (state.graph.searchResults.length > 0) {
            const first = state.graph.searchResults[0];
            selectAndFocusGraphEntity(first.id, first.name || first.label || first.id, first);
            return;
          }
          const qLower = q.toLowerCase();
          const match = state.graph.nodes.find(
            (n) => n.label.toLowerCase().includes(qLower) || n.aliases.some((a) => a.toLowerCase().includes(qLower))
          );
          if (match) {
            selectAndFocusGraphEntity(match.id, match.label, match);
          }
        }
      });
      document.addEventListener('click', (evt) => {
        const resEl = document.getElementById('graph-entity-search-results');
        if (!resEl || resEl.hidden) return;
        if (
          evt.target === graphEntitySearchEl ||
          (resEl.contains && resEl.contains(evt.target))
        ) {
          return;
        }
        clearGraphEntitySearchResults();
      });
    }

    const graphSearchEl = byId('graph-search-input', 'brain-graph-search');
    if (graphSearchEl) {
      graphSearchEl.addEventListener('input', () => {
        state.graph.searchTerm = graphSearchEl.value || '';
        renderGraphCanvas();
      });
      graphSearchEl.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          const q = (graphSearchEl.value || '').trim().toLowerCase();
          if (!q) return;
          const match = state.graph.nodes.find(
            (n) => n.label.toLowerCase().includes(q) || n.aliases.some((a) => a.toLowerCase().includes(q))
          );
          if (match) {
            state.graph.selectedId = match.id;
            renderNodeInspector(match);
            centerCanvasOnNode(match, 1.5);
          }
        }
      });
    }

    const btnPath = byId('btn-graph-find-path', 'btn-graph-path');
    if (btnPath) btnPath.addEventListener('click', runGraphPathFinder);

    const btnClearPath = byId('btn-graph-clear-path');
    if (btnClearPath) btnClearPath.addEventListener('click', clearPathHighlight);

    ['graph-path-from', 'graph-path-to', 'brain-path-from', 'brain-path-to'].forEach((id) => {
      const el = document.getElementById(id);
      if (el) {
        el.addEventListener('keydown', (e) => {
          if (e.key === 'Enter') {
            e.preventDefault();
            runGraphPathFinder();
          }
        });
      }
    });

    // Hybrid RAG & GraphRAG Playground
    const btnRagRun = document.getElementById('btn-brain-rag-run');
    if (btnRagRun) btnRagRun.addEventListener('click', runBrainRagQuery);

    const ragQueryEl = byId('brain-rag-query', 'brain-query-input');
    if (ragQueryEl) {
      ragQueryEl.addEventListener('input', () => {
        scheduleRagSuggest(ragQueryEl.value);
      });
      ragQueryEl.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
          clearRagSuggestPills();
          return;
        }
        if (e.key === 'Enter' && (e.ctrlKey || e.metaKey || ragQueryEl.tagName === 'INPUT')) {
          e.preventDefault();
          clearRagSuggestPills();
          runBrainRagQuery();
        }
      });
    }

    const btnCopyContext = document.getElementById('btn-brain-copy-context');
    if (btnCopyContext) {
      btnCopyContext.addEventListener('click', () => {
        const packedEl = document.getElementById('brain-rag-packed');
        const text =
          state.lastPackedContext ||
          (packedEl ? ('value' in packedEl ? packedEl.value : packedEl.textContent) : '');
        copyToClipboard(
          text,
          tr('Packed cited context copied to clipboard!', 'คัดลอกบริบทพร้อมแหล่งอ้างอิงไปยังคลิปบอร์ดแล้ว!')
        );
      });
    }

    // Memory Vault & Timeline
    const btnRemember = document.getElementById('btn-brain-remember');
    if (btnRemember) btnRemember.addEventListener('click', runRemember);

    const btnRecall = document.getElementById('btn-brain-mem-recall');
    if (btnRecall) btnRecall.addEventListener('click', runRecallMemories);

    const memQueryEl = byId('brain-mem-query', 'brain-mem-search');
    if (memQueryEl) {
      memQueryEl.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          runRecallMemories();
        }
      });
    }

    const btnMemRefresh = byId('btn-brain-mem-refresh', 'btn-brain-timeline-refresh');
    if (btnMemRefresh) {
      btnMemRefresh.addEventListener('click', () => {
        if (!guardLiveMode()) return;
        withBusyLock('brain-mem-refresh', btnMemRefresh, null, () =>
          Promise.all([loadMemories(), loadTimeline()])
        );
      });
    }

    const btnExportMd = document.getElementById('btn-brain-export-md');
    if (btnExportMd) btnExportMd.addEventListener('click', exportMemoriesMarkdown);

    const btnConflicts = document.getElementById('btn-brain-conflicts');
    if (btnConflicts) btnConflicts.addEventListener('click', detectMemoryConflicts);

    // Bridge Export & Eval
    const btnBridgeExport = document.getElementById('btn-bridge-export');
    if (btnBridgeExport) btnBridgeExport.addEventListener('click', () => runBridgeExport(false));

    const btnBridgeExportAll = document.getElementById('btn-bridge-export-all');
    if (btnBridgeExportAll) btnBridgeExportAll.addEventListener('click', () => runBridgeExport(true));

    const btnBridgeExportMcp = document.getElementById('btn-bridge-export-mcp');
    if (btnBridgeExportMcp) btnBridgeExportMcp.addEventListener('click', runBridgeExportMcpSft);

    const btnBridgeEval = document.getElementById('btn-bridge-eval');
    if (btnBridgeEval) btnBridgeEval.addEventListener('click', runBridgeEval);

    const btnBridgeCompare = document.getElementById('btn-bridge-compare-modes');
    if (btnBridgeCompare) btnBridgeCompare.addEventListener('click', runBridgeCompareModes);

    // MCP 12-Client Connect Wizard
    const btnMcpLoad = document.getElementById('btn-mcp-load-clients');
    if (btnMcpLoad) btnMcpLoad.addEventListener('click', loadMcpClients);

    // Global Escape handler: dismiss #graph-entity-search-results and cancel active inline memory edit
    document.addEventListener('keydown', (evt) => {
      if (evt.key !== 'Escape') return;
      let handled = false;

      const resEl = document.getElementById('graph-entity-search-results');
      const hasOpenEntityResults = Boolean(
        resEl && (!resEl.hidden || (resEl.innerHTML && resEl.innerHTML.trim() !== ''))
      );
      if (hasOpenEntityResults || state.graph.searchResults.length > 0 || state.graph.searchTimer) {
        const focusInResults = Boolean(
          resEl && document.activeElement && resEl.contains && resEl.contains(document.activeElement)
        );
        clearGraphEntitySearchResults();
        if (focusInResults) {
          const searchInput = document.getElementById('graph-entity-search');
          if (searchInput && searchInput.focus) searchInput.focus();
        }
        handled = true;
      }

      if (state.editingMemoryId) {
        const activeEl = document.activeElement;
        const focusInEditForm = Boolean(
          activeEl && activeEl.closest && activeEl.closest('[data-mem-edit-form]')
        );
        if (cancelMemoryEdit(focusInEditForm)) {
          handled = true;
        }
      }

      if (handled) {
        evt.preventDefault();
      }
    });

    // Delegated click & keyboard handlers inside #tab-brain for dynamic controls
    const brainTab = document.getElementById('tab-brain');
    if (brainTab) {
      brainTab.addEventListener('keydown', (evt) => {
        const editForm = evt.target && evt.target.closest ? evt.target.closest('[data-mem-edit-form]') : null;
        if (!editForm) return;
        const memId = editForm.getAttribute('data-mem-edit-form');
        if (evt.key === 'Escape') {
          evt.preventDefault();
          cancelMemoryEdit(true);
        } else if (evt.key === 'Enter' && (evt.ctrlKey || evt.metaKey)) {
          evt.preventDefault();
          const saveBtn = editForm.querySelector('[data-mem-save]');
          saveMemoryEdit(memId, saveBtn);
        }
      });

      brainTab.addEventListener('click', (evt) => {
        const switchUxBtn =
          evt.target && evt.target.closest ? evt.target.closest('[data-switch-ux-mode]') : null;
        if (switchUxBtn) {
          const nextMode =
            (switchUxBtn.dataset && switchUxBtn.dataset.switchUxMode) ||
            switchUxBtn.getAttribute('data-switch-ux-mode') ||
            '';
          if (nextMode && typeof PF.setUxMode === 'function') {
            PF.setUxMode(nextMode);
          }
          return;
        }

        const target = evt.target && evt.target.closest ? evt.target.closest('button') : null;
        if (!target) return;

        // Live Graph Entity Autocomplete selection
        const acId = target.getAttribute('data-graph-ac-id');
        if (acId !== null) {
          const acName = target.getAttribute('data-graph-ac-name') || '';
          const matchObj = (state.graph.searchResults || []).find((e) => String(e.id || '') === acId) || null;
          selectAndFocusGraphEntity(acId, acName, matchObj);
          return;
        }

        // RAG Prefix Suggest Pill click
        const suggestTerm = target.getAttribute('data-rag-suggest-term');
        if (suggestTerm) {
          applyRagSuggestTerm(suggestTerm);
          return;
        }

        // Readiness Strip pill click -> jump to Bridge format or MCP Wizard
        const readinessFormat = target.getAttribute('data-readiness-format');
        if (readinessFormat) {
          const fmtEl = byId('bridge-export-format', 'brain-bridge-format');
          if (fmtEl) {
            const hasOption = Array.from(fmtEl.options || []).some((o) => o.value === readinessFormat);
            if (hasOption) fmtEl.value = readinessFormat;
            if (fmtEl.scrollIntoView) fmtEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
          }
          return;
        }
        if (target.getAttribute('data-readiness-mcp') === '1') {
          const mcpGrid = document.getElementById('mcp-clients-grid');
          if (mcpGrid && mcpGrid.scrollIntoView) {
            mcpGrid.scrollIntoView({ behavior: 'smooth', block: 'start' });
          }
          return;
        }

        // Jump to node on graph canvas
        const jumpId = target.getAttribute('data-graph-jump');
        if (jumpId) {
          let node = state.graph.nodeMap.get(jumpId);
          if (!node) {
            const jumpName = (target.getAttribute('data-graph-jump-name') || '').trim().toLowerCase();
            if (jumpName) {
              node = state.graph.nodes.find((n) => n.label.toLowerCase() === jumpName);
            }
          }
          if (node) {
            state.graph.selectedId = node.id;
            renderNodeInspector(node);
            centerCanvasOnNode(node, Math.max(1.35, state.graph.zoom));
            const canvas = document.getElementById('brain-graph-canvas');
            if (canvas && canvas.scrollIntoView) {
              canvas.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            }
          } else {
            toast(
              tr(
                'Entity is outside the current graph filter — increase Max Nodes or clear filters.',
                'เอนทิตีนี้อยู่นอกมุมมองตัวกรองปัจจุบัน — ลองเพิ่ม Max Nodes หรือล้างตัวกรอง'
              ),
              'info'
            );
          }
          return;
        }

        // Dismiss memory conflicts panel
        if (target.getAttribute('data-conflicts-clear') === '1') {
          state.memoryConflicts = null;
          renderMemoryConflicts();
          return;
        }

        // Toggle community filter from inspector or community card
        const commAttr = target.getAttribute('data-comm-card') || target.getAttribute('data-graph-comm');
        if (commAttr !== null) {
          const cid = parseInt(commAttr, 10);
          if (Number.isFinite(cid)) focusCommunityOnCanvas(cid);
          return;
        }

        // 1-click "Use in Path Finder"
        const pathName = target.getAttribute('data-inspector-path');
        if (pathName) {
          const fromEl = byId('graph-path-from', 'brain-path-from');
          const toEl = byId('graph-path-to', 'brain-path-to');
          if (fromEl && !fromEl.value.trim()) {
            fromEl.value = pathName;
            toast(
              tr('Set "' + pathName + '" as Path Finder origin.', 'ตั้งค่า "' + pathName + '" เป็นต้นทางแล้ว'),
              'info'
            );
          } else if (toEl && (!fromEl || fromEl.value.trim() !== pathName)) {
            toEl.value = pathName;
            toast(
              tr('Set "' + pathName + '" as Path Finder target.', 'ตั้งค่า "' + pathName + '" เป็นปลายทางแล้ว'),
              'info'
            );
            if (fromEl && fromEl.value.trim()) runGraphPathFinder();
          } else if (fromEl) {
            fromEl.value = pathName;
          }
          return;
        }

        // 1-click "Query GraphRAG"
        const ragEntity = target.getAttribute('data-inspector-rag');
        if (ragEntity) {
          const queryEl = byId('brain-rag-query', 'brain-query-input');
          const modeEl = byId('brain-rag-mode');
          if (queryEl) queryEl.value = ragEntity;
          if (modeEl) modeEl.value = 'graph_hybrid';
          runBrainRagQuery();
          if (queryEl && queryEl.scrollIntoView) {
            queryEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
          }
          return;
        }

        // Memory Verify Quote
        const verifyQuoteId = target.getAttribute('data-mem-verify-quote');
        if (verifyQuoteId) {
          verifyMemoryQuote(verifyQuoteId, target);
          return;
        }

        // Memory Inline Edit toggle / save / cancel
        const editId = target.getAttribute('data-mem-edit');
        if (editId) {
          toggleEditMemory(editId);
          return;
        }

        const saveId = target.getAttribute('data-mem-save');
        if (saveId) {
          saveMemoryEdit(saveId, target);
          return;
        }

        const cancelId = target.getAttribute('data-mem-cancel');
        if (cancelId) {
          cancelMemoryEdit(true);
          return;
        }

        // Memory Pin / Unpin
        const pinId = target.getAttribute('data-mem-pin');
        if (pinId) {
          togglePinMemory(pinId, target.getAttribute('data-mem-pinned') === '1', target);
          return;
        }

        // Memory Forget
        const forgetId = target.getAttribute('data-mem-forget');
        if (forgetId) {
          forgetMemory(forgetId, target);
          return;
        }

        // MCP 1-Click Auto-Install single app
        const installOneId = target.getAttribute('data-mcp-install-one');
        if (installOneId) {
          installMcpClients([installOneId], target);
          return;
        }

        // API Preset chip click
        const apiPresetId = target.getAttribute('data-api-preset');
        if (apiPresetId) {
          const preset = (state.apiPresets || []).find((p) => p.id === apiPresetId);
          if (preset) {
            const urlEl = document.getElementById('api-upstream-url');
            const modelEl = document.getElementById('api-upstream-model');
            const remoteEl = document.getElementById('api-allow-remote');
            if (urlEl) urlEl.value = preset.upstream_base_url || '';
            if (modelEl) modelEl.value = preset.upstream_model || '';
            if (remoteEl) remoteEl.checked = Boolean(preset.allow_remote_upstream);
            renderApiPresets();
          }
          return;
        }

        // MCP transport switch
        const mcpModeId = target.getAttribute('data-mcp-mode');
        if (mcpModeId) {
          const rawTransport = target.getAttribute('data-mcp-transport');
          state.mcpTransportPref[mcpModeId] = rawTransport === 'http' ? 'http' : 'stdio';
          renderMcpClients();
          return;
        }

        // MCP 1-click Copy Config
        const mcpCopyId = target.getAttribute('data-mcp-copy');
        if (mcpCopyId) {
          const client = state.mcpClients.find((c) => c.id === mcpCopyId);
          if (client) {
            const pref = state.mcpTransportPref[client.id] || 'stdio';
            const snippet =
              client.stdioSnippet && client.httpSnippet
                ? pref === 'http'
                  ? client.httpSnippet
                  : client.stdioSnippet
                : client.stdioSnippet || client.httpSnippet || '';
            copyToClipboard(
              snippet,
              tr(client.name + ' MCP config copied!', 'คัดลอกคอนฟิก MCP ของ ' + client.name + ' แล้ว!')
            );
          }
          return;
        }

        // Generic copy button
        const copyVal = target.getAttribute('data-copy-text');
        if (copyVal) {
          copyToClipboard(copyVal);
        }
      });
    }

    // Tab open & global lifecycle events
    const tabBtn = document.getElementById('tab-btn-brain');
    if (tabBtn) tabBtn.addEventListener('click', onBrainTabOpened);

    const handleTabEvent = (evt) => {
      const detail = evt && evt.detail;
      const tabId =
        typeof detail === 'string'
          ? detail
          : detail && (detail.tab || detail.tabId || detail.id);
      if (tabId === 'tab-brain') onBrainTabOpened();
    };
    global.addEventListener('pf:tabchange', handleTabEvent);
    document.addEventListener('pf:tabchange', handleTabEvent);
    global.addEventListener('pf:tab', handleTabEvent);

    if (typeof PF.onTab === 'function') {
      PF.onTab('tab-brain', onBrainTabOpened);
    }

    // Overview & live-mode updates
    const handleOverviewEvent = (evt) => {
      renderOfflineNotice();
      const detail = evt && evt.detail;
      if (detail && detail.overview && detail.overview.brain) {
        renderOverview(detail.overview.brain);
      } else if (isLiveMode()) {
        loadOverview();
      }
    };
    global.addEventListener('pf:overview', handleOverviewEvent);
    document.addEventListener('pf:overview', handleOverviewEvent);

    const handleLiveChange = () => {
      renderOfflineNotice();
      const tab = document.getElementById('tab-brain');
      if (isLiveMode()) {
        loadOverview();
        if (tab && tab.classList.contains('active')) {
          onBrainTabOpened();
        }
      }
    };
    global.addEventListener('pf:livemode', handleLiveChange);
    global.addEventListener('pf:livechange', handleLiveChange);

    // Language toggle re-render
    const handleLangChange = () => {
      renderOfflineNotice();
      if (state.overview) renderOverview(state.overview);
      renderReadinessStrip();
      if (state.ingestReport) renderIngestReport(state.ingestReport);
      renderNodeInspector(state.graph.selectedId ? state.graph.nodeMap.get(state.graph.selectedId) : null);
      renderGraphHealthBar();
      const graphEntitySearchEl = document.getElementById('graph-entity-search');
      if (graphEntitySearchEl && graphEntitySearchEl.value && state.graph.searchResults.length > 0) {
        renderGraphEntitySearchResults(state.graph.searchResults, graphEntitySearchEl.value);
      }
      renderCommunitiesList();
      if (state.graph.pathResult) renderPathResult(state.graph.pathResult);
      if (state.ragResponse) renderRagResults(state.ragResponse, state.ragIsGraph);
      if (state.ragSuggestions.length > 0) renderRagSuggestPills();
      renderMemoriesList();
      if (state.memoryConflicts !== null) renderMemoryConflicts();
      renderTimelineList();
      if (state.bridgeExports) renderBridgeExports(state.bridgeExports);
      if (state.bridgeCompareReport) renderBridgeCompareModes(state.bridgeCompareReport);
      else if (state.bridgeEvalReport) renderBridgeEval(state.bridgeEvalReport);
      renderMcpClients();
      renderApiPresets();
      renderSkillRouteBadges();
      renderSkillDraftsList();
      renderActiveSkillsList();
      updateGraphStatsBar();
      renderGraphCanvas();
    };
    global.addEventListener('pf:langchange', handleLangChange);
    document.addEventListener('pf:langchange', handleLangChange);

    // Auto-reload Second Brain panels when live server reconnects
    global.addEventListener('pf:livemode', (ev) => {
      renderOfflineNotice();
      if (ev && ev.detail && ev.detail.liveMode) {
        state.loadedOnce = false;
        const tab = document.getElementById('tab-brain');
        if (tab && tab.classList.contains('active')) {
          onBrainTabOpened();
        } else {
          loadOverview();
          loadSkillsStudio();
          refreshGovernance();
        }
      }
    });

    // Theme switch canvas redraw
    if (typeof MutationObserver === 'function' && document.documentElement) {
      const mo = new MutationObserver(() => {
        if (!document.getElementById('tab-brain')?.classList.contains('active')) return;
        renderGraphCanvas();
      });
      mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    }
    global.addEventListener('resize', () => {
      const tab = document.getElementById('tab-brain');
      if (tab && tab.classList.contains('active')) renderGraphCanvas();
    });
  }

  function init() {
    if (state.initialized) return;
    state.initialized = true;

    injectScopedStyles();
    wireDomEvents();
    renderOfflineNotice();
    renderNodeInspector(null);
    renderCommunitiesList();
    renderRagResults(null, false);
    renderMcpClients();
    renderSkillRouteBadges();
    renderSkillDraftsList();
    renderActiveSkillsList();

    const brainTab = document.getElementById('tab-brain');
    if (brainTab && brainTab.classList.contains('active')) {
      onBrainTabOpened();
    } else if (isLiveMode()) {
      loadOverview();
      loadSkillsStudio();
      refreshGovernance();
    }
  }

  // Expose public hooks on window.PF
  PF.brain = {
    refresh,
    loadOverview,
    loadReadiness,
    loadSkillsStudio,
    runBrainBackup,
    loadGraphSnapshot,
    selectAndFocusGraphEntity,
    runBrainIngest,
    runBrainRagQuery,
    runGraphPathFinder,
    clearPathHighlight,
    loadMemories,
    toggleEditMemory,
    saveMemoryEdit,
    verifyMemoryQuote,
    exportMemoriesMarkdown,
    detectMemoryConflicts,
    loadTimeline,
    runBridgeExport,
    runBridgeExportMcpSft,
    runBridgeEval,
    runBridgeCompareModes,
    loadMcpClients,
    installMcpClients,
    testMcpLive,
    testApiLive,
    loadApiSettings,
    saveApiSettings,
    renderGraphCanvas,
  };

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', init);
    } else {
      init();
    }
  }
})(typeof window !== 'undefined' ? window : globalThis);
