/* PanyaForge Studio — Beyond-Paper Architecture Controls:
 * Bi-Temporal Time-Travel, Multi-Agent Blackboard & File Watcher,
 * Sleep Consolidation & Procedural Skills, Agentic Multi-Hop & RAPTOR,
 * Code Impact Blast-Radius & Decision Lineage, 8-Architecture Neuro-Hippocampal
 * Benchmark Arena & Flywheel, and Neuro-Hippocampal v5 Workbench.
 */
(function (global) {
  'use strict';

  const PF = (global.PF = global.PF || {});

  // --- Module State ---------------------------------------------------------

  const state = {
    initialized: false,
    inFlight: new Set(),
    summary: null,
    timeTravel: null,
    bitemporal: null,
    beliefDiff: null,
    bitemporalMode: null, // 'time-travel' | 'bitemporal' | 'belief-diff'
    blackboardEntries: [],
    blackboardLoaded: false,
    watchSyncReport: null,
    consolidationReport: null,
    skills: null,
    workflowsReport: null,
    knowledgeGapsReport: null,
    consolidateMode: null, // 'consolidate' | 'skills' | 'workflows' | 'gaps'
    agenticResp: null,
    raptorTree: null,
    raptorQueryResp: null,
    verifyReport: null,
    agenticMode: null, // 'agentic' | 'raptor-build' | 'raptor-query' | 'verify-answer'
    codeImpactIndex: null,
    blastRadius: null,
    codeHotspots: null,
    testRecommendations: null,
    callChain: null,
    whyExplanation: null,
    decisions: null,
    codeImpactMode: null, // 'build' | 'blast' | 'hotspots' | 'recommend-tests' | 'trace' | 'why' | 'decisions'
    benchmarkReport: null,
    flywheelReport: null,
    flywheelLedger: null,
    benchmarkMode: null, // 'benchmark' | 'flywheel-run' | 'flywheel-ledger'
    hippoWave2Resp: null,
    hippoConductanceResp: null,
    hippoPredictResp: null,
    hippoPlasticityResp: null,
    hippoProspectiveResp: null,
    hippoMode: null, // 'wave2' | 'conductance' | 'predict-links' | 'plasticity' | 'prospective'
  };

  // --- Shared Safe Helpers --------------------------------------------------

  function esc(val) {
    if (typeof PF.esc === 'function') return PF.esc(val == null ? '' : String(val));
    return String(val == null ? '' : val)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function safeNum(v, fallback) {
    const n = Number(v);
    if (Number.isFinite(n)) return n;
    const fb = Number(fallback);
    return Number.isFinite(fb) ? fb : 0;
  }

  function isThai() {
    if (typeof PF.getLang === 'function') {
      return String(PF.getLang()).toLowerCase().startsWith('th');
    }
    if (typeof PF.lang === 'string') {
      return PF.lang.toLowerCase().startsWith('th');
    }
    return String((document.documentElement && document.documentElement.lang) || '')
      .toLowerCase()
      .startsWith('th');
  }

  function tr(en, th) {
    return isThai() ? th : en;
  }

  function tKey(key, fallbackEn, fallbackTh) {
    if (key && typeof PF.t === 'function') {
      const translated = PF.t(key);
      if (translated && translated !== key) return translated;
    }
    return tr(fallbackEn, fallbackTh);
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
          'Live server required. Start `panyaforge serve` to use Beyond-Paper controls.',
          'ต้องเชื่อมต่อเซิร์ฟเวอร์แบบสด กรุณารัน `panyaforge serve` เพื่อใช้งานแผงควบคุม Beyond-Paper'
        ),
        'warn'
      );
      return false;
    }
    return true;
  }

  function byId(id) {
    return typeof document !== 'undefined' ? document.getElementById(id) : null;
  }

  function errMsg(err) {
    if (!err) return tr('Unknown error', 'เกิดข้อผิดพลาดที่ไม่ทราบสาเหตุ');
    if (typeof err === 'string') return err;
    if (err.message !== undefined && err.message !== null) return String(err.message);
    return String(err);
  }

  function isAuthForbiddenError(err) {
    if (!err) return false;
    if (err.status === 401 || err.status === 403) return true;
    const msg = errMsg(err).toLowerCase();
    return (
      msg.includes('forbidden') ||
      msg.includes('unauthorized') ||
      msg.includes('admin') ||
      msg.includes('guest token') ||
      msg.includes('allowed scopes')
    );
  }

  function formatFriendlyError(err, actionLabel) {
    const raw = errMsg(err);
    if (isAuthForbiddenError(err)) {
      return tr(
        'Access restricted for ' +
          actionLabel +
          ': Admin or write token required (guest tokens are read-only or scope-limited). Detail: ' +
          raw,
        'จำกัดสิทธิ์สำหรับ ' +
          actionLabel +
          ': ต้องใช้สิทธิ์แอดมินหรือโทเค็นที่มีสิทธิ์เขียน (โทเค็นผู้เยี่ยมชมถูกจำกัดสิทธิ์/ขอบเขต) รายละเอียด: ' +
          raw
      );
    }
    return actionLabel + ': ' + raw;
  }

  function fmtInt(n) {
    const num = Number(n);
    if (!Number.isFinite(num)) return '0';
    if (typeof PF.fmtInt === 'function') return PF.fmtInt(num);
    return Math.round(num).toLocaleString();
  }

  function fmtNum(n, digits) {
    const num = Number(n);
    if (!Number.isFinite(num)) return '0.000';
    return num.toFixed(digits == null ? 3 : digits);
  }

  function fmtPct(n, digits) {
    const num = Number(n);
    if (!Number.isFinite(num)) return '0.0%';
    return (num * 100).toFixed(digits == null ? 1 : digits) + '%';
  }

  function fmtSignedPct(delta) {
    const num = Number(delta);
    if (!Number.isFinite(num)) return '0.0%';
    const pct = (num * 100).toFixed(1);
    return num > 0 ? '+' + pct + '%' : pct + '%';
  }

  function fmtDate(iso) {
    if (!iso) return '—';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    try {
      return d.toLocaleString(isThai() ? 'th-TH' : 'en-US', {
        year: 'numeric',
        month: 'short',
        day: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
      });
    } catch (_err) {
      return String(iso).slice(0, 19).replace('T', ' ');
    }
  }

  function isoDateOffset(daysDelta) {
    const d = new Date(Date.now() + daysDelta * 86400000);
    return d.toISOString().slice(0, 10);
  }

  function setBusy(btn, busy, busyLabel) {
    if (!btn) return;
    if (busy) {
      if (btn.dataset.pfOrigText === undefined) {
        btn.dataset.pfOrigText = btn.textContent || '';
      }
      btn.disabled = true;
      btn.setAttribute('aria-busy', 'true');
      if (busyLabel) btn.textContent = busyLabel;
    } else {
      btn.disabled = !isLiveMode() && btn.hasAttribute('data-live-only');
      btn.removeAttribute('aria-busy');
      if (btn.dataset.pfOrigText !== undefined) {
        btn.textContent = btn.dataset.pfOrigText;
        delete btn.dataset.pfOrigText;
      }
    }
  }

  async function withBusyLock(lockKey, btn, busyLabel, work, peerBtns) {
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
    setBusy(btn, true, busyLabel);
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

  function getBearerToken() {
    if (typeof PF.getBearerToken === 'function') {
      const tok = PF.getBearerToken();
      return typeof tok === 'string' ? tok.trim() : '';
    }
    return '';
  }

  async function apiJson(url, opts) {
    if (typeof PF.api === 'function') return PF.api(url, opts);
    if (typeof PF.fetchJson === 'function') return PF.fetchJson(url, opts);

    const init = Object.assign({ method: 'GET' }, opts || {});
    const headers = Object.assign({ Accept: 'application/json' }, init.headers || {});
    const token = getBearerToken();
    if (token && !headers.Authorization && !headers.authorization) {
      headers.Authorization = 'Bearer ' + token;
    }
    if (
      init.body !== undefined &&
      init.body !== null &&
      typeof init.body === 'object' &&
      (typeof FormData === 'undefined' || !(init.body instanceof FormData))
    ) {
      headers['Content-Type'] = headers['Content-Type'] || 'application/json';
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
      } catch (_err) {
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

  function renderPanelError(panel, err, actionLabel) {
    const friendly = formatFriendlyError(err, actionLabel);
    const forbidden = isAuthForbiddenError(err);
    if (panel) {
      panel.innerHTML =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<span class="' +
        (forbidden ? 'badge-drift' : 'badge-quarantined') +
        '">' +
        esc(forbidden ? tr('RESTRICTED', 'จำกัดสิทธิ์') : tr('ERROR', 'ข้อผิดพลาด')) +
        '</span>' +
        '<span>' +
        esc(friendly) +
        '</span>' +
        '</div></div>';
    }
    toast(friendly, forbidden ? 'warn' : 'error');
  }

  function renderEmptyBox(panel, message) {
    if (!panel) return;
    panel.innerHTML =
      '<div class="gov-item"><div class="token-meta-row"><span>' +
      esc(message) +
      '</span></div></div>';
  }

  function pickTechTrace(obj, fallbackObj) {
    const a = obj && typeof obj === 'object' ? obj : {};
    const b = fallbackObj && typeof fallbackObj === 'object' ? fallbackObj : {};
    const text = isThai()
      ? a.trace_th || b.trace_th || a.trace_en || b.trace_en || ''
      : a.trace_en || b.trace_en || a.trace_th || b.trace_th || '';
    return String(text || '').trim();
  }

  function renderTechDetails(traceText, extraHtml) {
    const text = String(traceText || '').trim();
    const extra = String(extraHtml || '').trim();
    if (!text && !extra) return '';
    return (
      '<details class="pf-tech-details"><summary>Technical Trace / รายละเอียดเชิงเทคนิค</summary>' +
      (text
        ? '<div class="pf-tech-trace-body" style="margin-top:6px;font-size:12px;opacity:0.9;">' +
          esc(text) +
          '</div>'
        : '') +
      extra +
      '</details>'
    );
  }

  function buildQueryString(params) {
    const parts = [];
    const keys = Object.keys(params || {});
    for (let i = 0; i < keys.length; i += 1) {
      const k = keys[i];
      const v = params[k];
      if (v === undefined || v === null || v === '') continue;
      parts.push(encodeURIComponent(k) + '=' + encodeURIComponent(String(v)));
    }
    return parts.length ? '?' + parts.join('&') : '';
  }

  function readInput(id) {
    const el = byId(id);
    if (!el || typeof el.value !== 'string') return '';
    return el.value.trim();
  }

  function statusBadgeHtml(status) {
    const s = String(status || '').toLowerCase();
    let cls = 'badge';
    if (s === 'active' || s === 'passed' || s === 'pass' || s === 'low' || s === 'resolved') {
      cls = 'badge-verified';
    } else if (s === 'superseded' || s === 'medium' || s === 'warning' || s === 'dry_run') {
      cls = 'badge-drift';
    } else if (s === 'disputed' || s === 'high' || s === 'critical' || s === 'failed') {
      cls = 'badge-quarantined';
    }
    return '<span class="' + cls + '">' + esc(status || 'unknown') + '</span>';
  }

  // --- Summary Bar & 3D Factory Bridge --------------------------------------

  function pickNumber(obj, paths) {
    if (!obj || typeof obj !== 'object') return null;
    for (let i = 0; i < paths.length; i += 1) {
      const segs = paths[i].split('.');
      let cur = obj;
      let ok = true;
      for (let j = 0; j < segs.length; j += 1) {
        if (cur && typeof cur === 'object' && segs[j] in cur) {
          cur = cur[segs[j]];
        } else {
          ok = false;
          break;
        }
      }
      if (ok && typeof cur === 'number' && Number.isFinite(cur)) {
        return cur;
      }
    }
    return null;
  }

  function pickString(obj, paths) {
    if (!obj || typeof obj !== 'object') return '';
    for (let i = 0; i < paths.length; i += 1) {
      const segs = paths[i].split('.');
      let cur = obj;
      let ok = true;
      for (let j = 0; j < segs.length; j += 1) {
        if (cur && typeof cur === 'object' && segs[j] in cur) {
          cur = cur[segs[j]];
        } else {
          ok = false;
          break;
        }
      }
      if (ok && typeof cur === 'string' && cur.trim()) {
        return cur.trim();
      }
    }
    return '';
  }

  function renderSummaryBar() {
    const bar = byId('bp-summary-bar');
    if (!bar) return;

    if (!isLiveMode()) {
      bar.innerHTML =
        '<div class="token-meta-row">' +
        '<span class="badge-drift">' +
        esc(tr('OFFLINE', 'ออฟไลน์')) +
        '</span>' +
        '<span>' +
        esc(
          tr(
            'Connect to a live `panyaforge serve` instance to inspect Beyond-Paper subsystems.',
            'เชื่อมต่อกับ `panyaforge serve` เพื่อตรวจสอบระบบ Beyond-Paper แบบเรียลไทม์'
          )
        ) +
        '</span></div>';
      return;
    }

    const rawSummary = state.summary;
    if (!rawSummary || typeof rawSummary !== 'object') {
      bar.innerHTML =
        '<div class="token-meta-row"><span>' +
        esc(tr('Loading Beyond-Paper summary…', 'กำลังโหลดสรุประบบ Beyond-Paper…')) +
        '</span></div>';
      return;
    }

    const s =
      rawSummary.summary && typeof rawSummary.summary === 'object'
        ? rawSummary.summary
        : rawSummary;

    const activeFacts = pickNumber(s, [
      'bitemporal.active_facts',
      'bitemporal_active_facts',
      'active_facts',
      'facts_active',
    ]);
    const disputedFacts = pickNumber(s, [
      'bitemporal.disputed_facts',
      'bitemporal.contradictions',
      'disputed_facts',
      'contradictions',
    ]);
    const bbActive = pickNumber(s, [
      'blackboard_open',
      'blackboard.active_entries',
      'blackboard.active',
      'blackboard.count',
      'blackboard_active',
      'active_blackboard_entries',
      'blackboard_count',
    ]);
    const skillsCount = pickNumber(s, [
      'skills.count',
      'consolidation.skills_count',
      'skills_count',
      'mined_skills',
      'mined_skills_count',
    ]);
    const raptorNodes = pickNumber(s, [
      'raptor_stats.summary_nodes',
      'raptor_stats.total_nodes',
      'raptor_stats.nodes',
      'raptor.nodes',
      'raptor.total_nodes',
      'raptor_nodes',
      'raptor_node_count',
    ]);
    const codeFiles = pickNumber(s, [
      'code_impact.files_indexed',
      'code_impact.files',
      'code_impact_files',
      'code_files',
    ]);
    const decisionsCount = pickNumber(s, [
      'decisions.count',
      'lineage.decisions_count',
      'decisions_count',
    ]);
    const benchScore = pickNumber(s, [
      'latest_benchmark.panyaforge_overall',
      'benchmark.panyaforge_score',
      'benchmark.overall_score',
      'benchmark.top_score',
      'latest_benchmark_score',
      'panyaforge_score',
    ]);
    const flywheelCycles = pickNumber(s, [
      'flywheel.cycles',
      'flywheel.ledger_count',
      'flywheel_cycles',
      'flywheel_count',
    ]);
    const winner = pickString(s, [
      'latest_benchmark.winner',
      'benchmark.winner',
      'benchmark_winner',
      'winner',
    ]);
    const hippoV5 =
      (s && s.hippo_v5 && typeof s.hippo_v5 === 'object' ? s.hippo_v5 : null) ||
      (rawSummary && rawSummary.hippo_v5 && typeof rawSummary.hippo_v5 === 'object'
        ? rawSummary.hippo_v5
        : null);

    const pills = [];
    const addPill = (label, value, highlight) => {
      pills.push(
        '<span class="' +
          (highlight ? 'badge-verified' : 'badge') +
          '">' +
          esc(label) +
          ': <strong>' +
          esc(value) +
          '</strong></span>'
      );
    };

    addPill(
      tr('Facts', 'ข้อเท็จจริง'),
      activeFacts !== null
        ? fmtInt(activeFacts) +
            (disputedFacts ? ' (' + fmtInt(disputedFacts) + ' ' + tr('disputed', 'ขัดแย้ง') + ')' : '')
        : '—',
      activeFacts !== null && activeFacts > 0
    );
    addPill(
      tr('Blackboard', 'กระดานร่วม'),
      bbActive !== null ? fmtInt(bbActive) : fmtInt(state.blackboardEntries.length),
      (bbActive || 0) > 0
    );
    addPill(tr('Skills', 'ทักษะ'), skillsCount !== null ? fmtInt(skillsCount) : '—', (skillsCount || 0) > 0);
    addPill('RAPTOR', raptorNodes !== null ? fmtInt(raptorNodes) + ' ' + tr('nodes', 'โหนด') : '—', (raptorNodes || 0) > 0);
    addPill(
      tr('Code Impact', 'ผลกระทบโค้ด'),
      codeFiles !== null ? fmtInt(codeFiles) + ' ' + tr('files', 'ไฟล์') : '—',
      (codeFiles || 0) > 0
    );
    if (decisionsCount !== null) {
      addPill(tr('Decisions', 'การตัดสินใจ'), fmtInt(decisionsCount), decisionsCount > 0);
    }
    if (flywheelCycles !== null) {
      addPill(tr('Flywheel', 'ฟลายวีล'), fmtInt(flywheelCycles) + ' ' + tr('cycles', 'รอบ'), flywheelCycles > 0);
    }
    if (hippoV5) {
      const trackedEdges = pickNumber(hippoV5, [
        'synaptic_tracked_edges',
        'tracked_synaptic_edges',
        'total_tracked_edges',
        'synaptic_edges',
        'tracked_edges',
        'plasticity.total_tracked_edges',
        'plasticity.tracked_edges',
      ]);
      const wave2Ready =
        typeof hippoV5.wave2_ready === 'boolean'
          ? hippoV5.wave2_ready
          : typeof hippoV5.wave2_enabled === 'boolean'
            ? hippoV5.wave2_enabled
            : typeof hippoV5.prospective_ready === 'boolean'
              ? hippoV5.prospective_ready
              : typeof hippoV5.ready === 'boolean'
                ? hippoV5.ready
                : true;
      const wave2StatusText = pickString(hippoV5, ['wave2_status', 'status']);
      const readyLabel = wave2StatusText
        ? wave2StatusText
        : wave2Ready
          ? tr('Wave-2 Ready', 'Wave-2 พร้อมใช้')
          : tr('Wave-2 Standby', 'Wave-2 รอข้อมูล');
      const hippoSummaryVal =
        (trackedEdges !== null
          ? fmtInt(safeNum(trackedEdges, 0)) + ' ' + tr('synaptic edges', 'ขอบไซแนปส์') + ' · '
          : '') + readyLabel;
      addPill(tr('Hippo v5', 'ฮิปโป v5'), hippoSummaryVal, wave2Ready || safeNum(trackedEdges, 0) > 0);
    }
    if (benchScore !== null) {
      addPill(
        tr('Benchmark', 'เบนช์มาร์ก'),
        fmtNum(benchScore, 3) + (winner ? ' (' + winner + ')' : ''),
        true
      );
    } else if (winner) {
      addPill(tr('Benchmark', 'เบนช์มาร์ก'), winner, true);
    }

    bar.innerHTML = '<div class="token-meta-row">' + pills.join(' ') + '</div>';
  }

  async function loadSummary(opts) {
    const silent = Boolean(opts && opts.silent);
    if (!isLiveMode()) {
      renderSummaryBar();
      return null;
    }
    try {
      const data = await apiJson('/api/brain/beyond-paper/summary');
      state.summary = data;
      renderSummaryBar();
      if (PF.factory3d && typeof PF.factory3d.highlightBeyondPaper === 'function') {
        try {
          PF.factory3d.highlightBeyondPaper(data);
        } catch (_err) {
          // Non-fatal 3D bridge sync error.
        }
      }
      return data;
    } catch (err) {
      if (err && err.isNetwork) {
        renderSummaryBar();
        return null;
      }
      if (!silent) {
        const bar = byId('bp-summary-bar');
        renderPanelError(bar, err, tr('Beyond-Paper Summary', 'สรุประบบ Beyond-Paper'));
      } else {
        renderSummaryBar();
      }
      return null;
    }
  }

  // --- Panel 1: Bi-Temporal Time-Travel & Belief Diff -----------------------

  function renderBitemporalPanel() {
    const out = byId('bp-bitemporal-out');
    if (!out) return;

    if (state.bitemporalMode === 'time-travel' && state.timeTravel) {
      const resp = state.timeTravel;
      const entities = Array.isArray(resp.matched_entities) ? resp.matched_entities : [];
      const edges = Array.isArray(resp.related_edges) ? resp.related_edges : [];
      const chunks = Array.isArray(resp.supporting_chunks) ? resp.supporting_chunks : [];
      const contextText = resp.context || resp.summary || '';

      let html =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('Time-Travel Query Result', 'ผลลัพธ์การสืบค้นย้อนเวลา')) +
        '</strong>' +
        '<div class="token-meta-row">' +
        (resp.as_of
          ? '<span class="badge-verified">' + esc('as_of: ' + resp.as_of) + '</span>'
          : '<span class="badge">' + esc(tr('Current Truth', 'ความจริงปัจจุบัน')) + '</span>') +
        '<span class="badge">' +
        esc(fmtInt(entities.length) + ' ' + tr('entities', 'เอนทิตี')) +
        '</span>' +
        '<span class="badge">' +
        esc(fmtInt(edges.length) + ' ' + tr('edges', 'ความสัมพันธ์')) +
        '</span>' +
        '</div></div>';

      if (contextText) {
        html += '<blockquote class="gov-quote">' + esc(String(contextText).slice(0, 1400)) + '</blockquote>';
      }

      if (entities.length > 0) {
        html +=
          '<div class="token-meta-row">' +
          entities
            .slice(0, 12)
            .map((e) => {
              const label = typeof e === 'string' ? e : (e && (e.name || e.label || e.id)) || '';
              return '<span class="badge">' + esc(label) + '</span>';
            })
            .join(' ') +
          '</div>';
      }

      if (edges.length > 0) {
        html += '<div style="margin-top:8px;">';
        edges.slice(0, 10).forEach((edge) => {
          if (!edge || typeof edge !== 'object') return;
          const src = edge.source || edge.from || '';
          const rel = edge.relation || edge.predicate || edge.label || '->';
          const dst = edge.target || edge.to || '';
          html +=
            '<div class="token-meta-row"><code>' +
            esc(src + ' —[' + rel + ']→ ' + dst) +
            '</code></div>';
        });
        html += '</div>';
      } else if (!contextText && chunks.length === 0) {
        html +=
          '<div class="token-meta-row"><span>' +
          esc(tr('No matching graph facts found for this timestamp.', 'ไม่พบข้อเท็จจริงในกราฟสำหรับช่วงเวลานี้')) +
          '</span></div>';
      }

      html += renderTechDetails(pickTechTrace(resp));
      html += '</div>';
      out.innerHTML = html;
      return;
    }

    if (state.bitemporalMode === 'bitemporal' && state.bitemporal) {
      const a = state.bitemporal;
      const contradictions = Array.isArray(a.contradictions) ? a.contradictions : [];
      const facts = Array.isArray(a.facts) ? a.facts : [];

      let html =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('Bi-Temporal Truth Audit', 'การตรวจสอบข้อเท็จจริงแบบ Bi-Temporal')) +
        '</strong>' +
        '<div class="token-meta-row">' +
        '<span class="badge">' +
        esc(tr('Total', 'ทั้งหมด') + ': ' + fmtInt(a.total_facts)) +
        '</span>' +
        '<span class="badge-verified">' +
        esc(tr('Active', 'ใช้งานอยู่') + ': ' + fmtInt(a.active_facts)) +
        '</span>' +
        '<span class="badge-drift">' +
        esc(tr('Superseded', 'ถูกแทนที่') + ': ' + fmtInt(a.superseded_facts)) +
        '</span>' +
        '<span class="' +
        (a.disputed_facts > 0 ? 'badge-quarantined' : 'badge') +
        '">' +
        esc(tr('Disputed', 'ขัดแย้ง') + ': ' + fmtInt(a.disputed_facts)) +
        '</span>' +
        '</div></div>' +
        '<div class="token-meta-row"><span>' +
        esc(tr('Analyzed:', 'วิเคราะห์เมื่อ:') + ' ' + fmtDate(a.analyzed_at)) +
        '</span></div>' +
        renderTechDetails(pickTechTrace(a)) +
        '</div>';

      if (contradictions.length > 0) {
        contradictions.slice(0, 12).forEach((c) => {
          const exp = isThai() ? c.explanation_th || c.explanation_en : c.explanation_en || c.explanation_th;
          const transition =
            c.older_target || c.newer_target
              ? (c.older_target || '') + ' -> ' + (c.newer_target || '')
              : '';
          html +=
            '<div class="gov-item">' +
            '<div class="gov-item-head">' +
            '<strong>' +
            esc((c.subject || c.entity || tr('Contradiction', 'ความขัดแย้ง')) + (c.predicate ? ' · ' + c.predicate : '')) +
            '</strong>' +
            statusBadgeHtml(c.resolution || 'disputed') +
            '</div>' +
            (transition ? '<div class="token-meta-row"><code>' + esc(transition) + '</code></div>' : '') +
            renderTechDetails(pickTechTrace(c) || exp) +
            '</div>';
        });
      }

      if (facts.length > 0) {
        facts.slice(0, 20).forEach((f) => {
          html +=
            '<div class="gov-item">' +
            '<div class="gov-item-head">' +
            '<strong>' +
            esc((f.subject || f.source || '') + ' —[' + (f.predicate || f.relation || '') + ']→ ' + (f.object || f.target || '')) +
            '</strong>' +
            statusBadgeHtml(f.status || 'active') +
            '</div>' +
            '<div class="token-meta-row">' +
            (f.valid_from ? '<span>' + esc(tr('Valid from:', 'เริ่มมีผล:') + ' ' + fmtDate(f.valid_from)) + '</span>' : '') +
            (f.valid_until ? '<span>' + esc(tr('Until:', 'สิ้นสุด:') + ' ' + fmtDate(f.valid_until)) + '</span>' : '') +
            '</div></div>';
        });
      }

      out.innerHTML = html;
      return;
    }

    if (state.bitemporalMode === 'belief-diff' && state.beliefDiff) {
      const d = state.beliefDiff;
      const added = Array.isArray(d.added_facts) ? d.added_facts : [];
      const superseded = Array.isArray(d.superseded_facts) ? d.superseded_facts : [];
      const summary = isThai() ? d.summary_th || d.summary_en : d.summary_en || d.summary_th;

      let html =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('Belief Diff', 'ความแตกต่างของความเชื่อ') + ': ' + (d.from_iso || '') + ' → ' + (d.to_iso || '')) +
        '</strong>' +
        '<div class="token-meta-row">' +
        '<span class="badge-verified">' +
        esc('+' + fmtInt(added.length) + ' ' + tr('added', 'เพิ่มใหม่')) +
        '</span>' +
        '<span class="badge-drift">' +
        esc('-' + fmtInt(superseded.length) + ' ' + tr('superseded', 'ถูกแทนที่')) +
        '</span>' +
        '<span class="badge">' +
        esc(fmtInt(d.still_active_count) + ' ' + tr('unchanged', 'คงเดิม')) +
        '</span>' +
        '</div></div>' +
        renderTechDetails(pickTechTrace(d) || summary) +
        '</div>';

      added.slice(0, 12).forEach((f) => {
        html +=
          '<div class="gov-item">' +
          '<div class="gov-item-head">' +
          '<span class="badge-verified">' +
          esc(tr('ADDED', 'เพิ่มใหม่')) +
          '</span>' +
          '<strong>' +
          esc((f.subject || f.source || '') + ' —[' + (f.predicate || f.relation || '') + ']→ ' + (f.object || f.target || '')) +
          '</strong></div></div>';
      });
      superseded.slice(0, 12).forEach((f) => {
        html +=
          '<div class="gov-item">' +
          '<div class="gov-item-head">' +
          '<span class="badge-drift">' +
          esc(tr('SUPERSEDED', 'ถูกแทนที่')) +
          '</span>' +
          '<strong>' +
          esc((f.subject || f.source || '') + ' —[' + (f.predicate || f.relation || '') + ']→ ' + (f.object || f.target || '')) +
          '</strong></div></div>';
      });

      out.innerHTML = html;
    }
  }

  async function runTimeTravel(opts) {
    if (!guardLiveMode()) return null;
    const query = (opts && opts.query != null ? String(opts.query) : readInput('bp-time-travel-query')).trim();
    if (!query) {
      toast(tr('Enter a time-travel query first.', 'กรุณากรอกคำค้นหาย้อนเวลาก่อน'), 'warn');
      const inputEl = byId('bp-time-travel-query');
      if (inputEl) inputEl.focus();
      return null;
    }
    const asOfRaw = opts && opts.as_of != null ? String(opts.as_of).trim() : readInput('bp-as-of-input');
    const asOf = asOfRaw && !asOfRaw.includes('..') && !asOfRaw.includes('->') ? asOfRaw : undefined;

    const btn = byId('bp-time-travel-btn');
    return withBusyLock(
      'bp-time-travel',
      btn,
      tr('Querying…', 'กำลังสืบค้น…'),
      async () => {
        try {
          const payload = { query, top_k: (opts && opts.top_k) || 8 };
          if (asOf) payload.as_of = asOf;
          if (opts && opts.mode) payload.mode = opts.mode;
          if (opts && opts.namespace) payload.namespace = opts.namespace;
          const data = await apiJson('/api/graph/time-travel', {
            method: 'POST',
            body: payload,
          });
          state.timeTravel = data;
          state.bitemporalMode = 'time-travel';
          renderBitemporalPanel();
          return data;
        } catch (err) {
          renderPanelError(byId('bp-bitemporal-out'), err, tr('Time-Travel Query', 'การสืบค้นย้อนเวลา'));
          return null;
        }
      },
      [byId('bp-bitemporal-audit-btn'), byId('bp-belief-diff-btn')]
    );
  }

  async function loadBitemporal() {
    if (!guardLiveMode()) return null;
    const btn = byId('bp-bitemporal-audit-btn');
    return withBusyLock(
      'bp-bitemporal',
      btn,
      tr('Auditing…', 'กำลังตรวจสอบ…'),
      async () => {
        try {
          const data = await apiJson('/api/graph/bitemporal');
          state.bitemporal = data;
          state.bitemporalMode = 'bitemporal';
          renderBitemporalPanel();
          return data;
        } catch (err) {
          renderPanelError(byId('bp-bitemporal-out'), err, tr('Bi-Temporal Audit', 'การตรวจสอบ Bi-Temporal'));
          return null;
        }
      },
      [byId('bp-time-travel-btn'), byId('bp-belief-diff-btn')]
    );
  }

  async function loadBeliefDiff(opts) {
    if (!guardLiveMode()) return null;
    let from = opts && opts.from ? String(opts.from).trim() : '';
    let to = opts && opts.to ? String(opts.to).trim() : '';

    if (!from || !to) {
      const raw = readInput('bp-as-of-input');
      if (raw.includes('..')) {
        const parts = raw.split('..');
        from = (parts[0] || '').trim();
        to = (parts[1] || '').trim();
      } else if (raw.includes('->')) {
        const parts = raw.split('->');
        from = (parts[0] || '').trim();
        to = (parts[1] || '').trim();
      } else if (raw) {
        from = raw;
        to = isoDateOffset(0);
      } else {
        from = isoDateOffset(-30);
        to = isoDateOffset(0);
      }
    }

    const btn = byId('bp-belief-diff-btn');
    return withBusyLock(
      'bp-belief-diff',
      btn,
      tr('Diffing…', 'กำลังเปรียบเทียบ…'),
      async () => {
        try {
          const url = '/api/graph/belief-diff' + buildQueryString({ from, to });
          const data = await apiJson(url);
          state.beliefDiff = data;
          state.bitemporalMode = 'belief-diff';
          renderBitemporalPanel();
          return data;
        } catch (err) {
          renderPanelError(byId('bp-bitemporal-out'), err, tr('Belief Diff', 'การเปรียบเทียบความเชื่อ'));
          return null;
        }
      },
      [byId('bp-time-travel-btn'), byId('bp-bitemporal-audit-btn')]
    );
  }

  // --- Panel 2: Multi-Agent Blackboard & File Watcher -----------------------

  function renderBlackboardPanel() {
    const out = byId('bp-blackboard-out');
    if (!out) return;

    let html = '';

    if (state.watchSyncReport) {
      const r = state.watchSyncReport;
      html +=
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('File Watcher Sync Report', 'รายงานการซิงค์ตัวเฝ้าดูไฟล์')) +
        '</strong>' +
        '<span class="badge-verified">' +
        esc(tr('SYNCED', 'ซิงค์แล้ว')) +
        '</span>' +
        '</div>' +
        '<div class="token-meta-row">' +
        '<span class="badge">' +
        esc(tr('Scanned', 'สแกน') + ': ' + fmtInt(r.files_scanned != null ? r.files_scanned : r.scanned)) +
        '</span>' +
        '<span class="badge-verified">' +
        esc(tr('Updated', 'อัปเดต') + ': ' + fmtInt(r.files_ingested != null ? r.files_ingested : (r.updated || 0) + (r.added || 0))) +
        '</span>' +
        (r.files_unchanged != null
          ? '<span class="badge">' + esc(tr('Unchanged', 'ไม่เปลี่ยน') + ': ' + fmtInt(r.files_unchanged)) + '</span>'
          : '') +
        '</div>' +
        renderTechDetails(pickTechTrace(r)) +
        '</div>';
    }

    const entries = Array.isArray(state.blackboardEntries) ? state.blackboardEntries : [];
    if (entries.length === 0) {
      html +=
        '<div class="gov-item"><div class="token-meta-row"><span>' +
        esc(
          state.blackboardLoaded
            ? tr('No active blackboard entries in this scope.', 'ไม่มีรายการบนกระดานร่วมที่ใช้งานอยู่ในขอบเขตนี้')
            : tr('Blackboard ready. Post a finding or click Refresh.', 'กระดานร่วมพร้อมใช้งาน โพสต์ข้อค้นพบหรือกดรีเฟรช')
        ) +
        '</span></div></div>';
      out.innerHTML = html;
      return;
    }

    entries.forEach((entry) => {
      const id = entry.id || '';
      const resolved = Boolean(entry.resolved);
      html +=
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(entry.title || id || tr('Untitled entry', 'รายการไม่มีชื่อ')) +
        '</strong>' +
        '<div class="token-meta-row">' +
        '<span class="badge">' +
        esc(entry.kind || 'finding') +
        '</span>' +
        '<span class="badge">' +
        esc(entry.scope || 'default') +
        '</span>' +
        '<span class="badge">' +
        esc(entry.agent || 'agent') +
        '</span>' +
        (resolved
          ? '<span class="badge-verified">' + esc(tr('Resolved', 'ปิดงานแล้ว')) + '</span>'
          : '<button type="button" class="btn-secondary btn-sm" data-bp-resolve-id="' +
            esc(id) +
            '">' +
            esc(tr('Resolve', 'ปิดรายการ')) +
            '</button>') +
        '</div></div>' +
        (entry.content ? '<div>' + esc(entry.content) + '</div>' : '') +
        '<div class="token-meta-row">' +
        '<span><code>' +
        esc(id) +
        '</code></span>' +
        (entry.expires_at
          ? '<span>' + esc(tr('Expires:', 'หมดอายุ:') + ' ' + fmtDate(entry.expires_at)) + '</span>'
          : '') +
        '</div>' +
        renderTechDetails(pickTechTrace(entry)) +
        '</div>';
    });

    out.innerHTML = html;
  }

  async function loadBlackboard(opts) {
    const silent = Boolean(opts && opts.silent);
    if (!isLiveMode()) {
      renderBlackboardPanel();
      return null;
    }
    const scope = (opts && opts.scope != null ? String(opts.scope) : readInput('bp-bb-namespace')).trim();
    const includeResolved = Boolean(opts && opts.include_resolved);
    try {
      const qs = buildQueryString({
        scope: scope || undefined,
        include_resolved: includeResolved ? 'true' : undefined,
        limit: (opts && opts.limit) || 30,
      });
      const data = await apiJson('/api/brain/blackboard' + qs);
      state.blackboardEntries = Array.isArray(data && data.entries) ? data.entries : [];
      state.blackboardLoaded = true;
      renderBlackboardPanel();
      return data;
    } catch (err) {
      if (!silent) {
        renderPanelError(byId('bp-blackboard-out'), err, tr('Load Blackboard', 'โหลดกระดานร่วม'));
      }
      return null;
    }
  }

  async function postBlackboard(opts) {
    if (!guardLiveMode()) return null;
    const title = (opts && opts.title != null ? String(opts.title) : readInput('bp-bb-topic')).trim();
    const content = (opts && opts.content != null ? String(opts.content) : readInput('bp-bb-body')).trim();
    const scope = (opts && opts.scope != null ? String(opts.scope) : readInput('bp-bb-namespace')).trim();

    if (!title || !content) {
      toast(
        tr('Provide both a topic title and message body to post.', 'กรุณากรอกทั้งหัวข้อและรายละเอียดก่อนโพสต์'),
        'warn'
      );
      return null;
    }

    const btn = byId('bp-bb-post-btn');
    return withBusyLock('bp-bb-post', btn, tr('Posting…', 'กำลังโพสต์…'), async () => {
      try {
        const payload = {
          title,
          content,
          agent: (opts && opts.agent) || 'studio-ui',
          kind: (opts && opts.kind) || 'finding',
        };
        if (scope) payload.scope = scope;
        if (opts && opts.ttl_minutes) payload.ttl_minutes = Number(opts.ttl_minutes);

        const entry = await apiJson('/api/brain/blackboard', {
          method: 'POST',
          body: payload,
        });
        const topicEl = byId('bp-bb-topic');
        const bodyEl = byId('bp-bb-body');
        if (topicEl && !(opts && opts.keepInputs)) topicEl.value = '';
        if (bodyEl && !(opts && opts.keepInputs)) bodyEl.value = '';
        toast(tr('Posted to shared blackboard.', 'โพสต์ไปยังกระดานร่วมแล้ว'), 'success');
        await loadBlackboard({ silent: true });
        loadSummary({ silent: true });
        return entry;
      } catch (err) {
        renderPanelError(byId('bp-blackboard-out'), err, tr('Post Blackboard', 'โพสต์บนกระดานร่วม'));
        return null;
      }
    });
  }

  async function resolveBlackboard(id, opts) {
    if (!guardLiveMode()) return null;
    const cleanId = String(id == null ? '' : id).trim();
    if (!cleanId) return null;

    return withBusyLock('bp-bb-resolve-' + cleanId, null, '', async () => {
      try {
        const url = '/api/brain/blackboard/' + encodeURIComponent(cleanId) + '/resolve';
        const data = await apiJson(url, {
          method: 'POST',
          body: { resolved_by: (opts && opts.resolved_by) || 'studio-ui' },
        });
        toast(tr('Blackboard entry resolved.', 'ปิดรายการบนกระดานร่วมแล้ว'), 'success');
        await loadBlackboard({ silent: true });
        loadSummary({ silent: true });
        return data;
      } catch (err) {
        renderPanelError(byId('bp-blackboard-out'), err, tr('Resolve Blackboard', 'ปิดรายการกระดานร่วม'));
        return null;
      }
    });
  }

  async function syncWatcher(opts) {
    if (!guardLiveMode()) return null;
    const ns = (opts && opts.namespace != null ? String(opts.namespace) : readInput('bp-bb-namespace')).trim();
    const btn = byId('bp-watch-sync-btn');
    return withBusyLock('bp-watch-sync', btn, tr('Syncing…', 'กำลังซิงค์…'), async () => {
      try {
        const body = {};
        if (ns) body.namespace = ns;
        if (opts && Array.isArray(opts.paths)) body.paths = opts.paths;
        const report = await apiJson('/api/brain/watch/sync', {
          method: 'POST',
          body,
        });
        state.watchSyncReport = report;
        renderBlackboardPanel();
        toast(tr('Watcher sync completed.', 'ซิงค์ไฟล์เสร็จสมบูรณ์'), 'success');
        loadSummary({ silent: true });
        return report;
      } catch (err) {
        renderPanelError(byId('bp-blackboard-out'), err, tr('Watcher Sync', 'การซิงค์ตัวเฝ้าดูไฟล์'));
        return null;
      }
    });
  }

  // --- Panel 3: Sleep Consolidation & Procedural Skills ---------------------

  function renderConsolidationPanel() {
    const out = byId('bp-consolidate-out');
    if (!out) return;

    if (state.consolidateMode === 'consolidate' && state.consolidationReport) {
      const r = state.consolidationReport;
      const cards = Array.isArray(r.cards) ? r.cards : [];
      const retentions = Array.isArray(r.retention_scores) ? r.retention_scores : [];
      const staleItems = retentions.filter((x) => x && x.stale_candidate);

      let html =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(
          r.dry_run
            ? tr('Sleep Consolidation (Dry-Run Preview)', 'การรวมความทรงจำ (พรีวิว Dry-Run)')
            : tr('Sleep Consolidation (Committed)', 'การรวมความทรงจำ (บันทึกแล้ว)')
        ) +
        '</strong>' +
        '<div class="token-meta-row">' +
        statusBadgeHtml(r.dry_run ? 'dry_run' : 'active') +
        '<span class="badge">' +
        esc(tr('Memories', 'ความทรงจำ') + ': ' + fmtInt(r.total_active_memories)) +
        '</span>' +
        '<span class="badge">' +
        esc(tr('Clusters', 'กลุ่ม') + ': ' + fmtInt(r.clusters_found)) +
        '</span>' +
        '<span class="badge-verified">' +
        esc(tr('Cards', 'การ์ด') + ': ' + fmtInt(r.cards_created)) +
        '</span>' +
        '<span class="' +
        (r.stale_candidates_count > 0 ? 'badge-drift' : 'badge') +
        '">' +
        esc(tr('Stale', 'ใกล้ล้าสมัย') + ': ' + fmtInt(r.stale_candidates_count)) +
        '</span>' +
        '</div></div>' +
        renderTechDetails(pickTechTrace(r)) +
        '</div>';

      cards.slice(0, 12).forEach((card) => {
        if (!card || typeof card !== 'object') return;
        const sources = Array.isArray(card.source_memory_ids) ? card.source_memory_ids.length : 0;
        html +=
          '<div class="gov-item">' +
          '<div class="gov-item-head">' +
          '<strong>' +
          esc(card.title || tr('Consolidated Card', 'การ์ดที่รวมแล้ว')) +
          '</strong>' +
          '<div class="token-meta-row">' +
          '<span class="badge">' +
          esc(card.namespace || 'default') +
          '</span>' +
          '<span class="badge">' +
          esc(fmtInt(sources) + ' ' + tr('sources', 'ต้นทาง')) +
          '</span>' +
          '<span class="badge-verified">' +
          esc('sim ' + fmtNum(card.avg_similarity, 2)) +
          '</span>' +
          '</div></div>' +
          (card.content ? '<div>' + esc(String(card.content).slice(0, 500)) + '</div>' : '') +
          '</div>';
      });

      if (staleItems.length > 0) {
        html +=
          '<div class="gov-item">' +
          '<div class="gov-item-head"><strong>' +
          esc(tr('Stale Retention Candidates', 'ความทรงจำที่ค่าความจำลดต่ำ')) +
          '</strong></div>' +
          staleItems
            .slice(0, 8)
            .map(
              (item) =>
                '<div class="token-meta-row">' +
                '<span>' +
                esc(item.title || item.memory_id) +
                '</span>' +
                '<span class="badge-drift">' +
                esc('R=' + fmtNum(item.retention, 2) + ' · ' + fmtNum(item.age_days, 1) + 'd') +
                '</span></div>'
            )
            .join('') +
          '</div>';
      } else if (cards.length === 0) {
        html +=
          '<div class="gov-item"><div class="token-meta-row"><span>' +
          esc(tr('No clusters met the consolidation threshold yet.', 'ยังไม่มีกลุ่มความทรงจำที่ถึงเกณฑ์การรวม')) +
          '</span></div></div>';
      }

      out.innerHTML = html;
      return;
    }

    if (state.consolidateMode === 'skills') {
      const skills = Array.isArray(state.skills) ? state.skills : [];
      if (skills.length === 0) {
        renderEmptyBox(
          out,
          tr('No procedural skills mined yet. Add workflow memories and retry.', 'ยังไม่มีทักษะเชิงขั้นตอนที่ขุดพบ')
        );
        return;
      }

      let html = '';
      skills.slice(0, 15).forEach((sk) => {
        const steps = Array.isArray(sk.steps) ? sk.steps : [];
        const pitfalls = Array.isArray(sk.pitfalls) ? sk.pitfalls : [];
        const triggers = Array.isArray(sk.trigger_keywords) ? sk.trigger_keywords : [];

        html +=
          '<div class="gov-item">' +
          '<div class="gov-item-head">' +
          '<strong>' +
          esc(sk.title || sk.id || tr('Skill Playbook', 'คู่มือทักษะ')) +
          '</strong>' +
          '<div class="token-meta-row">' +
          '<span class="badge">' +
          esc(sk.scope || 'default') +
          '</span>' +
          '<span class="badge-verified">' +
          esc(fmtPct(sk.confidence, 0)) +
          '</span>' +
          '</div></div>';

        if (triggers.length > 0) {
          html +=
            '<div class="token-meta-row">' +
            triggers
              .slice(0, 8)
              .map((kw) => '<span class="badge">' + esc(kw) + '</span>')
              .join(' ') +
            '</div>';
        }
        if (steps.length > 0) {
          html +=
            '<ol style="margin:6px 0 4px 18px;padding:0;">' +
            steps
              .slice(0, 6)
              .map((st) => '<li>' + esc(st) + '</li>')
              .join('') +
            '</ol>';
        }
        if (pitfalls.length > 0) {
          html +=
            '<div class="token-meta-row"><span class="badge-drift">' +
            esc(tr('Pitfall:', 'ข้อควรระวัง:')) +
            '</span><span>' +
            esc(pitfalls.slice(0, 2).join(' · ')) +
            '</span></div>';
        }
        html += '</div>';
      });
      out.innerHTML = html;
      return;
    }

    if (state.consolidateMode === 'workflows' && state.workflowsReport) {
      const r = typeof state.workflowsReport === 'object' ? state.workflowsReport : {};
      const workflows = Array.isArray(r.workflows)
        ? r.workflows
        : Array.isArray(r.mined_workflows)
          ? r.mined_workflows
          : Array.isArray(r.pipelines)
            ? r.pipelines
            : Array.isArray(state.workflowsReport)
              ? state.workflowsReport
              : [];
      const errorFixes = Array.isArray(r.error_fixes)
        ? r.error_fixes
        : Array.isArray(r.recurring_error_fixes)
          ? r.recurring_error_fixes
          : Array.isArray(r.error_fix_patterns)
            ? r.error_fix_patterns
            : Array.isArray(r.error_patterns)
              ? r.error_patterns
              : [];

      if (workflows.length === 0 && errorFixes.length === 0) {
        renderEmptyBox(
          out,
          tr(
            'No recurring command pipelines or error-fix patterns mined yet. Record more workflow or bug-fix memories and retry.',
            'ยังไม่พบชุดคำสั่งซ้ำหรือรูปแบบการแก้ข้อผิดพลาดที่ขุดได้ ลองบันทึกความทรงจำเพิ่มเติมแล้วลองใหม่'
          )
        );
        return;
      }

      const scanned = pickNumber(r, [
        'analyzed_memories',
        'memories_analyzed',
        'memories_scanned',
        'total_memories',
      ]);
      let html =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(
          tr(
            'Mined Command Pipelines & Error-Fix Patterns',
            'ชุดคำสั่งซ้ำและรูปแบบการแก้ข้อผิดพลาดที่ขุดพบ'
          )
        ) +
        '</strong>' +
        '<div class="token-meta-row">' +
        '<span class="' +
        (workflows.length > 0 ? 'badge-verified' : 'badge') +
        '">' +
        esc(tr('Pipelines', 'ชุดคำสั่ง') + ': ' + fmtInt(workflows.length)) +
        '</span>' +
        '<span class="' +
        (errorFixes.length > 0 ? 'badge-drift' : 'badge') +
        '">' +
        esc(tr('Error-Fix', 'แก้ข้อผิดพลาด') + ': ' + fmtInt(errorFixes.length)) +
        '</span>' +
        (scanned !== null
          ? '<span class="badge">' + esc(tr('Scanned', 'สแกนแล้ว') + ': ' + fmtInt(scanned)) + '</span>'
          : '') +
        '</div></div>' +
        renderTechDetails(pickTechTrace(r)) +
        '</div>';

      workflows.slice(0, 15).forEach((wf) => {
        if (!wf || typeof wf !== 'object') return;
        const wfTitle =
          wf.title || wf.name || wf.label || wf.id || tr('Command Pipeline', 'ชุดคำสั่งซ้ำ');
        const wfScope = wf.scope || wf.namespace || '';
        const wfCount = pickNumber(wf, ['occurrences', 'frequency', 'count', 'support']);
        const wfConf = pickNumber(wf, ['confidence', 'score']);
        const wfSteps = Array.isArray(wf.commands)
          ? wf.commands
          : Array.isArray(wf.steps)
            ? wf.steps
            : Array.isArray(wf.pipeline)
              ? wf.pipeline
              : typeof wf.pipeline === 'string' && wf.pipeline.trim()
                ? [wf.pipeline.trim()]
                : [];
        const wfTags = Array.isArray(wf.trigger_keywords)
          ? wf.trigger_keywords
          : Array.isArray(wf.triggers)
            ? wf.triggers
            : Array.isArray(wf.tags)
              ? wf.tags
              : Array.isArray(wf.keywords)
                ? wf.keywords
                : [];
        const wfSummary = isThai()
          ? wf.summary_th || wf.summary_en || wf.summary || wf.description || ''
          : wf.summary_en || wf.summary_th || wf.summary || wf.description || '';
        const wfAlias = wf.suggested_alias || wf.suggested_script || wf.automation_hint || '';

        html +=
          '<div class="gov-item">' +
          '<div class="gov-item-head">' +
          '<strong>' +
          esc(wfTitle) +
          '</strong>' +
          '<div class="token-meta-row">' +
          '<span class="badge">' +
          esc(tr('PIPELINE', 'ชุดคำสั่ง')) +
          '</span>' +
          (wfScope ? '<span class="badge">' + esc(wfScope) + '</span>' : '') +
          (wfCount !== null
            ? '<span class="badge-verified">' + esc(fmtInt(wfCount) + 'x') + '</span>'
            : '') +
          (wfConf !== null
            ? '<span class="badge-verified">' + esc(fmtPct(wfConf, 0)) + '</span>'
            : '') +
          '</div></div>';

        if (wfTags.length > 0) {
          html +=
            '<div class="token-meta-row">' +
            wfTags
              .slice(0, 8)
              .map((kw) => '<span class="badge">' + esc(kw) + '</span>')
              .join(' ') +
            '</div>';
        }
        if (wfSteps.length > 0) {
          html +=
            '<ol style="margin:6px 0 4px 18px;padding:0;">' +
            wfSteps
              .slice(0, 10)
              .map((st) => {
                const text =
                  typeof st === 'string'
                    ? st
                    : st && typeof st === 'object'
                      ? st.command || st.step || st.label || ''
                      : String(st == null ? '' : st);
                return '<li><code>' + esc(text) + '</code></li>';
              })
              .join('') +
            '</ol>';
        }
        if (wfSummary || pickTechTrace(wf)) {
          html += renderTechDetails(pickTechTrace(wf) || String(wfSummary).slice(0, 400));
        }
        if (wfAlias) {
          html +=
            '<div class="token-meta-row"><span class="badge">' +
            esc(tr('Suggested:', 'คำแนะนำ:')) +
            '</span><code>' +
            esc(String(wfAlias).slice(0, 240)) +
            '</code></div>';
        }
        html += '</div>';
      });

      errorFixes.slice(0, 15).forEach((ef) => {
        if (!ef || typeof ef !== 'object') return;
        const efError =
          ef.error_signature ||
          ef.error_pattern ||
          ef.symptom ||
          ef.error ||
          ef.title ||
          ef.id ||
          tr('Recurring Error', 'ข้อผิดพลาดที่เกิดซ้ำ');
        const efFix =
          ef.fix || ef.resolution || ef.fix_summary || ef.solution || ef.remediation || '';
        const efSteps = Array.isArray(ef.fix_steps)
          ? ef.fix_steps
          : Array.isArray(ef.steps)
            ? ef.steps
            : Array.isArray(ef.commands)
              ? ef.commands
              : [];
        const efCount = pickNumber(ef, ['occurrences', 'frequency', 'count', 'support']);
        const efConf = pickNumber(ef, ['confidence', 'score']);
        const efScope = ef.scope || ef.namespace || '';

        html +=
          '<div class="gov-item">' +
          '<div class="gov-item-head">' +
          '<strong>' +
          esc(efError) +
          '</strong>' +
          '<div class="token-meta-row">' +
          '<span class="badge-drift">' +
          esc(tr('ERROR-FIX', 'แก้ข้อผิดพลาด')) +
          '</span>' +
          (efScope ? '<span class="badge">' + esc(efScope) + '</span>' : '') +
          (efCount !== null
            ? '<span class="badge-drift">' + esc(fmtInt(efCount) + 'x') + '</span>'
            : '') +
          (efConf !== null
            ? '<span class="badge-verified">' + esc(fmtPct(efConf, 0)) + '</span>'
            : '') +
          '</div></div>';

        if (efFix && typeof efFix === 'string') {
          html +=
            '<div class="token-meta-row"><span class="badge-verified">' +
            esc(tr('Fix:', 'วิธีแก้:')) +
            '</span><span>' +
            esc(efFix.slice(0, 400)) +
            '</span></div>';
        }
        if (efSteps.length > 0) {
          html +=
            '<ol style="margin:6px 0 4px 18px;padding:0;">' +
            efSteps
              .slice(0, 6)
              .map((st) => {
                const text =
                  typeof st === 'string'
                    ? st
                    : st && typeof st === 'object'
                      ? st.command || st.step || st.label || ''
                      : String(st == null ? '' : st);
                return '<li><code>' + esc(text) + '</code></li>';
              })
              .join('') +
            '</ol>';
        }
        html += '</div>';
      });

      out.innerHTML = html;
      return;
    }

    if (state.consolidateMode === 'gaps' && state.knowledgeGapsReport) {
      const r = typeof state.knowledgeGapsReport === 'object' ? state.knowledgeGapsReport : {};
      const gaps = Array.isArray(r.gaps)
        ? r.gaps
        : Array.isArray(r.knowledge_gaps)
          ? r.knowledge_gaps
          : Array.isArray(r.items)
            ? r.items
            : Array.isArray(state.knowledgeGapsReport)
              ? state.knowledgeGapsReport
              : [];

      if (gaps.length === 0) {
        renderEmptyBox(
          out,
          tr(
            'No knowledge gaps detected. Documentation and ADRs look well covered for this scope.',
            'ไม่พบช่องว่างความรู้ เอกสารและ ADR ครอบคลุมดีในขอบเขตนี้'
          )
        );
        return;
      }

      const normalizeSeverity = (val) => {
        const s = String(val || 'low').toLowerCase();
        if (s === 'high' || s === 'critical') return 'high';
        if (s === 'medium' || s === 'moderate' || s === 'warning') return 'medium';
        return 'low';
      };

      let highCount = 0;
      let mediumCount = 0;
      let lowCount = 0;
      gaps.forEach((g) => {
        const sev = normalizeSeverity(g && g.severity);
        if (sev === 'high') highCount += 1;
        else if (sev === 'medium') mediumCount += 1;
        else lowCount += 1;
      });

      const reportSummary = isThai()
        ? r.summary_th || r.summary_en || r.summary || ''
        : r.summary_en || r.summary_th || r.summary || '';

      let html =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('Knowledge Gaps (Missing Docs & ADRs)', 'ช่องว่างความรู้ (เอกสารและ ADR ที่ขาดหาย)')) +
        '</strong>' +
        '<div class="token-meta-row">' +
        '<span class="badge">' +
        esc(tr('Total', 'ทั้งหมด') + ': ' + fmtInt(gaps.length)) +
        '</span>' +
        '<span class="' +
        (highCount > 0 ? 'badge-quarantined' : 'badge') +
        '">' +
        esc(tr('High', 'สูง') + ': ' + fmtInt(highCount)) +
        '</span>' +
        '<span class="' +
        (mediumCount > 0 ? 'badge-drift' : 'badge') +
        '">' +
        esc(tr('Medium', 'กลาง') + ': ' + fmtInt(mediumCount)) +
        '</span>' +
        '<span class="' +
        (lowCount > 0 ? 'badge-verified' : 'badge') +
        '">' +
        esc(tr('Low', 'ต่ำ') + ': ' + fmtInt(lowCount)) +
        '</span>' +
        '</div></div>' +
        renderTechDetails(pickTechTrace(r) || (reportSummary ? String(reportSummary).slice(0, 400) : '')) +
        '</div>';

      gaps.slice(0, 20).forEach((g) => {
        if (!g || typeof g !== 'object') return;
        const sev = normalizeSeverity(g.severity);
        const category = g.category || g.gap_type || g.kind || '';
        const title =
          g.title ||
          g.topic ||
          g.subject ||
          g.target ||
          g.entity ||
          g.file_path ||
          g.id ||
          tr('Knowledge Gap', 'ช่องว่างความรู้');
        const scope = g.scope || g.namespace || '';
        const detail = isThai()
          ? g.description_th ||
            g.reason_th ||
            g.explanation_th ||
            g.description_en ||
            g.reason_en ||
            g.description ||
            g.reason ||
            g.explanation ||
            g.detail ||
            ''
          : g.description_en ||
            g.reason_en ||
            g.explanation_en ||
            g.description_th ||
            g.reason_th ||
            g.description ||
            g.reason ||
            g.explanation ||
            g.detail ||
            '';
        const action = isThai()
          ? g.recommended_action_th ||
            g.suggestion_th ||
            g.recommended_action_en ||
            g.recommended_action ||
            g.suggested_action ||
            g.suggestion ||
            g.action ||
            g.recommended_doc ||
            g.suggested_doc ||
            ''
          : g.recommended_action_en ||
            g.suggestion_en ||
            g.recommended_action_th ||
            g.recommended_action ||
            g.suggested_action ||
            g.suggestion ||
            g.action ||
            g.recommended_doc ||
            g.suggested_doc ||
            '';
        const refs = Array.isArray(g.affected_files)
          ? g.affected_files
          : Array.isArray(g.related_entities)
            ? g.related_entities
            : Array.isArray(g.evidence)
              ? g.evidence
              : Array.isArray(g.references)
                ? g.references
                : [];

        html +=
          '<div class="gov-item">' +
          '<div class="gov-item-head">' +
          '<strong>' +
          esc(title) +
          '</strong>' +
          '<div class="token-meta-row">' +
          statusBadgeHtml(sev) +
          (category
            ? '<span class="badge">' + esc(String(category).replace(/_/g, ' ')) + '</span>'
            : '') +
          (scope ? '<span class="badge">' + esc(scope) + '</span>' : '') +
          '</div></div>';

        if (detail) {
          html += '<div>' + esc(String(detail).slice(0, 450)) + '</div>';
        }
        if (action) {
          html +=
            '<div class="token-meta-row"><span class="badge">' +
            esc(tr('Action:', 'แนะนำ:')) +
            '</span><span>' +
            esc(String(action).slice(0, 320)) +
            '</span></div>';
        }
        if (refs.length > 0) {
          const refHtml = refs
            .slice(0, 6)
            .map((item) => {
              const label =
                typeof item === 'string'
                  ? item
                  : item && typeof item === 'object'
                    ? item.path || item.name || item.title || item.id || ''
                    : String(item == null ? '' : item);
              return label ? '<code>' + esc(label) + '</code>' : '';
            })
            .filter(Boolean)
            .join(' ');
          if (refHtml) {
            html += '<div class="token-meta-row">' + refHtml + '</div>';
          }
        }
        html += '</div>';
      });

      out.innerHTML = html;
    }
  }

  async function runConsolidation(commitOrOpts) {
    if (!guardLiveMode()) return null;
    const isObj = commitOrOpts && typeof commitOrOpts === 'object';
    const commit = isObj ? Boolean(commitOrOpts.commit) : Boolean(commitOrOpts);
    const scope = (isObj && commitOrOpts.scope != null ? String(commitOrOpts.scope) : readInput('bp-bb-namespace')).trim();

    const btn = commit ? byId('bp-consolidate-run-btn') : byId('bp-consolidate-dry-btn');
    const peers = [
      byId('bp-consolidate-dry-btn'),
      byId('bp-consolidate-run-btn'),
      byId('bp-skills-load-btn'),
      byId('bp-workflows-btn'),
      byId('bp-gaps-btn'),
    ];

    return withBusyLock(
      'bp-consolidate',
      btn,
      commit ? tr('Consolidating…', 'กำลังรวมและบันทึก…') : tr('Previewing…', 'กำลังพรีวิว…'),
      async () => {
        try {
          const payload = { commit };
          if (scope) payload.scope = scope;
          if (isObj && commitOrOpts.supersede_fragments) payload.supersede_fragments = true;

          const report = await apiJson('/api/brain/consolidate', {
            method: 'POST',
            body: payload,
          });
          state.consolidationReport = report;
          state.consolidateMode = 'consolidate';
          renderConsolidationPanel();
          toast(
            commit
              ? tr('Sleep consolidation committed.', 'บันทึกการรวมความทรงจำแล้ว')
              : tr('Sleep consolidation preview ready.', 'พรีวิวการรวมความทรงจำพร้อมแล้ว'),
            'success'
          );
          if (commit) loadSummary({ silent: true });
          return report;
        } catch (err) {
          renderPanelError(byId('bp-consolidate-out'), err, tr('Sleep Consolidation', 'การรวมความทรงจำ'));
          return null;
        }
      },
      peers
    );
  }

  async function loadSkills(opts) {
    if (!guardLiveMode()) return null;
    const scope = (opts && opts.scope != null ? String(opts.scope) : readInput('bp-bb-namespace')).trim();
    const btn = byId('bp-skills-load-btn');
    return withBusyLock(
      'bp-skills',
      btn,
      tr('Mining…', 'กำลังขุดทักษะ…'),
      async () => {
        try {
          const qs = buildQueryString({
            scope: scope || undefined,
            save: opts && opts.save ? 'true' : undefined,
          });
          const data = await apiJson('/api/brain/skills' + qs);
          state.skills = Array.isArray(data && data.skills) ? data.skills : [];
          state.consolidateMode = 'skills';
          renderConsolidationPanel();
          return data;
        } catch (err) {
          renderPanelError(byId('bp-consolidate-out'), err, tr('Procedural Skills', 'ทักษะเชิงขั้นตอน'));
          return null;
        }
      },
      [
        byId('bp-consolidate-dry-btn'),
        byId('bp-consolidate-run-btn'),
        byId('bp-workflows-btn'),
        byId('bp-gaps-btn'),
      ]
    );
  }

  async function loadWorkflows(opts) {
    if (!guardLiveMode()) return null;
    const scope = (opts && opts.scope != null ? String(opts.scope) : readInput('bp-bb-namespace')).trim();
    const btn = byId('bp-workflows-btn');
    return withBusyLock(
      'bp-workflows',
      btn,
      tr('Mining…', 'กำลังขุดเวิร์กโฟลว์…'),
      async () => {
        try {
          const qs = buildQueryString({
            scope: scope || undefined,
            min_occurrences: opts && opts.min_occurrences != null ? opts.min_occurrences : undefined,
          });
          const data = await apiJson('/api/brain/workflows' + qs);
          state.workflowsReport = data || {};
          state.consolidateMode = 'workflows';
          renderConsolidationPanel();
          return data;
        } catch (err) {
          renderPanelError(byId('bp-consolidate-out'), err, tr('Workflow Mining', 'การขุดเวิร์กโฟลว์'));
          return null;
        }
      },
      [
        byId('bp-consolidate-dry-btn'),
        byId('bp-consolidate-run-btn'),
        byId('bp-skills-load-btn'),
        byId('bp-gaps-btn'),
      ]
    );
  }

  async function loadKnowledgeGaps(opts) {
    if (!guardLiveMode()) return null;
    const scope = (opts && opts.scope != null ? String(opts.scope) : readInput('bp-bb-namespace')).trim();
    const btn = byId('bp-gaps-btn');
    return withBusyLock(
      'bp-gaps',
      btn,
      tr('Scanning…', 'กำลังตรวจช่องว่าง…'),
      async () => {
        try {
          const qs = buildQueryString({
            scope: scope || undefined,
            limit: opts && opts.limit != null ? opts.limit : undefined,
          });
          const data = await apiJson('/api/brain/knowledge-gaps' + qs);
          state.knowledgeGapsReport = data || {};
          state.consolidateMode = 'gaps';
          renderConsolidationPanel();
          return data;
        } catch (err) {
          renderPanelError(byId('bp-consolidate-out'), err, tr('Knowledge Gaps', 'ช่องว่างความรู้'));
          return null;
        }
      },
      [
        byId('bp-consolidate-dry-btn'),
        byId('bp-consolidate-run-btn'),
        byId('bp-skills-load-btn'),
        byId('bp-workflows-btn'),
      ]
    );
  }

  // --- Panel 4: Agentic Multi-Hop & RAPTOR ----------------------------------

  function verifyStatusBadgeHtml(value) {
    const s = String(value || '').toLowerCase();
    let cls = 'badge';
    if (s === 'verified' || s === 'supported') {
      cls = 'badge-verified';
    } else if (
      s === 'needs_review' ||
      s === 'partially_supported' ||
      s === 'weak' ||
      s === 'unverified'
    ) {
      cls = 'badge-drift';
    } else if (
      s === 'hallucination_risk' ||
      s === 'contradicted' ||
      s === 'unsupported' ||
      s === 'hallucinated' ||
      s === 'refuted'
    ) {
      cls = 'badge-quarantined';
    }
    return '<span class="' + cls + '">' + esc(value || 'unknown') + '</span>';
  }

  function getLastAgenticSnippet() {
    const r = state.agenticResp;
    if (!r || typeof r !== 'object') return '';
    if (r.packed_context && typeof r.packed_context.text === 'string' && r.packed_context.text.trim()) {
      return r.packed_context.text.trim();
    }
    if (typeof r.packed_context === 'string' && r.packed_context.trim()) {
      return r.packed_context.trim();
    }
    if (Array.isArray(r.hits) && r.hits.length > 0) {
      const h = r.hits[0] || {};
      const snippet = h.text || h.snippet || h.content || '';
      if (typeof snippet === 'string' && snippet.trim()) return snippet.trim();
    }
    return '';
  }

  function renderAgenticPanel() {
    const out = byId('bp-agentic-out');
    if (!out) return;

    if (state.agenticMode === 'agentic' && state.agenticResp) {
      const r = state.agenticResp;
      const subQueries = Array.isArray(r.sub_queries) ? r.sub_queries : [];
      const hops = Array.isArray(r.hops) ? r.hops : [];
      const bridges = Array.isArray(r.bridge_terms) ? r.bridge_terms : [];
      const summaries = Array.isArray(r.raptor_summaries) ? r.raptor_summaries : [];
      const hits = Array.isArray(r.hits) ? r.hits : [];

      let html =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('Agentic Multi-Hop Retrieval', 'การค้นหาแบบ Agentic Multi-Hop')) +
        '</strong>' +
        '<div class="token-meta-row">' +
        '<span class="badge-verified">' +
        esc(tr('Confidence', 'ความมั่นใจ') + ': ' + fmtPct(r.confidence, 1)) +
        '</span>' +
        '<span class="badge">' +
        esc(fmtInt(hops.length) + ' ' + tr('hops', 'ฮอป')) +
        '</span>' +
        '<span class="badge">' +
        esc(fmtInt(r.elapsed_ms) + ' ms') +
        '</span>' +
        '</div></div>';

      let agenticTraceExtra = '';
      if (bridges.length > 0) {
        agenticTraceExtra +=
          '<div class="token-meta-row" style="margin-top:6px;"><span>' +
          esc(tr('Bridge terms:', 'คำเชื่อม:')) +
          '</span>' +
          bridges
            .slice(0, 10)
            .map((b) => '<span class="badge">' + esc(b) + '</span>')
            .join(' ') +
          '</div>';
      }

      if (subQueries.length > 0) {
        agenticTraceExtra +=
          '<div class="token-meta-row" style="margin-top:4px;"><span>' +
          esc(tr('Sub-queries:', 'คำถามย่อย:')) +
          '</span> ' +
          subQueries
            .slice(0, 6)
            .map((sq) => {
              const text = typeof sq === 'string' ? sq : (sq && (sq.query || sq.text)) || '';
              return '<code>' + esc(text) + '</code>';
            })
            .join(' · ') +
          '</div>';
      }
      html += renderTechDetails(pickTechTrace(r), agenticTraceExtra);
      html += '</div>';

      if (summaries.length > 0) {
        html +=
          '<div class="gov-item">' +
          '<div class="gov-item-head"><strong>' +
          esc(tr('RAPTOR High-Level Context', 'บริบทสรุประดับสูงจาก RAPTOR')) +
          '</strong></div>' +
          summaries
            .slice(0, 4)
            .map((sm) => '<blockquote class="gov-quote">' + esc(sm) + '</blockquote>')
            .join('') +
          '</div>';
      }

      hits.slice(0, 8).forEach((h, idx) => {
        if (!h || typeof h !== 'object') return;
        const title = h.title || h.source_path || h.doc_id || h.chunk_id || '#' + (idx + 1);
        const snippet = h.text || h.snippet || h.content || '';
        html +=
          '<div class="gov-item">' +
          '<div class="gov-item-head">' +
          '<strong>' +
          esc((idx + 1) + '. ' + title) +
          '</strong>' +
          '<div class="token-meta-row">' +
          (h.namespace ? '<span class="badge">' + esc(h.namespace) + '</span>' : '') +
          '<span class="badge-verified">' +
          esc(fmtNum(h.score, 3)) +
          '</span>' +
          '</div></div>' +
          (snippet ? '<div>' + esc(String(snippet).slice(0, 360)) + '</div>' : '') +
          '</div>';
      });

      if (hits.length === 0 && summaries.length === 0) {
        html +=
          '<div class="gov-item"><div class="token-meta-row"><span>' +
          esc(tr('No matching passages found.', 'ไม่พบข้อความที่ตรงกับคำค้นหา')) +
          '</span></div></div>';
      }

      out.innerHTML = html;
      return;
    }

    if (state.agenticMode === 'raptor-build' && state.raptorTree) {
      const t = state.raptorTree;
      const nodes = Array.isArray(t.nodes) ? t.nodes : [];
      out.innerHTML =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('RAPTOR Pyramid Index Built', 'สร้างพีระมิดสรุป RAPTOR แล้ว')) +
        '</strong>' +
        '<span class="badge-verified">' +
        esc(fmtInt(nodes.length) + ' ' + tr('nodes', 'โหนด')) +
        '</span></div>' +
        '<div class="token-meta-row">' +
        '<span class="badge">' +
        esc(tr('Chunks covered', 'ชิ้นส่วนที่ครอบคลุม') + ': ' + fmtInt(t.total_chunks_covered)) +
        '</span>' +
        '<span class="badge">' +
        esc('L1: ' + fmtInt(t.level1_count)) +
        '</span>' +
        '<span class="badge">' +
        esc('L2: ' + fmtInt(t.level2_count)) +
        '</span>' +
        '<span>' +
        esc(fmtDate(t.built_at)) +
        '</span></div>' +
        renderTechDetails(pickTechTrace(t)) +
        '</div>';
      return;
    }

    if (state.agenticMode === 'raptor-query' && state.raptorQueryResp) {
      const r = state.raptorQueryResp;
      const hits = Array.isArray(r.hits) ? r.hits : [];
      let html =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('RAPTOR Thematic Summary Query', 'ผลการค้นหาสรุปเชิงธีม RAPTOR')) +
        '</strong>' +
        '<div class="token-meta-row">' +
        '<span class="badge">' +
        esc(fmtInt(r.total_nodes_searched) + ' ' + tr('nodes searched', 'โหนดที่ค้นหา')) +
        '</span>' +
        '<span class="badge">' +
        esc(fmtInt(r.elapsed_ms) + ' ms') +
        '</span></div></div>' +
        (r.summary_context ? '<blockquote class="gov-quote">' + esc(String(r.summary_context).slice(0, 1000)) + '</blockquote>' : '') +
        renderTechDetails(pickTechTrace(r)) +
        '</div>';

      hits.slice(0, 8).forEach((hit) => {
        if (!hit || typeof hit !== 'object') return;
        const node = hit.node || {};
        const terms = Array.isArray(hit.matched_terms) ? hit.matched_terms : [];
        html +=
          '<div class="gov-item">' +
          '<div class="gov-item-head">' +
          '<strong>' +
          esc(node.title || node.id || tr('Summary Node', 'โหนดสรุป')) +
          '</strong>' +
          '<div class="token-meta-row">' +
          '<span class="badge">' +
          esc('L' + (node.level != null ? node.level : 1)) +
          '</span>' +
          '<span class="badge-verified">' +
          esc(fmtNum(hit.score, 3)) +
          '</span></div></div>' +
          (node.summary ? '<div>' + esc(String(node.summary).slice(0, 420)) + '</div>' : '') +
          (terms.length
            ? '<div class="token-meta-row">' +
              terms.slice(0, 8).map((tm) => '<span class="badge">' + esc(tm) + '</span>').join(' ') +
              '</div>'
            : '') +
          '</div>';
      });
      out.innerHTML = html;
      return;
    }

    if (state.agenticMode === 'verify-answer' && state.verifyReport) {
      const r = state.verifyReport;
      const claims = Array.isArray(r.claims) ? r.claims : [];
      const verdict = r.verdict || r.overall_verdict || 'needs_review';
      const overallScore =
        r.grounding_score != null
          ? r.grounding_score
          : r.overall_support_score != null
            ? r.overall_support_score
            : r.support_score;

      let html =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('Answer Citation Verification', 'การตรวจสอบการอ้างอิงคำตอบ')) +
        '</strong>' +
        '<div class="token-meta-row">' +
        verifyStatusBadgeHtml(verdict) +
        (overallScore != null
          ? '<span class="badge">' +
            esc(tr('Grounding', 'ความสอดคล้อง') + ': ' + fmtPct(overallScore, 1)) +
            '</span>'
          : '') +
        '<span class="badge">' +
        esc(fmtInt(claims.length) + ' ' + tr('claims', 'ข้ออ้าง')) +
        '</span>' +
        (r.elapsed_ms != null
          ? '<span class="badge">' + esc(fmtInt(r.elapsed_ms) + ' ms') + '</span>'
          : '') +
        '</div></div>' +
        renderTechDetails(pickTechTrace(r) || r.summary) +
        '</div>';

      if (claims.length === 0) {
        html +=
          '<div class="gov-item"><div class="token-meta-row"><span>' +
          esc(tr('No atomic claims extracted from the answer.', 'ไม่พบข้ออ้างย่อยที่แยกได้จากคำตอบ')) +
          '</span></div></div>';
      } else {
        claims.forEach((c, idx) => {
          const claimText = c.claim || c.text || c.statement || '#' + (idx + 1);
          html +=
            '<div class="gov-item">' +
            '<div class="gov-item-head">' +
            '<strong>' +
            esc((idx + 1) + '. ' + claimText) +
            '</strong>' +
            '<div class="token-meta-row">' +
            verifyStatusBadgeHtml(c.status || 'unverified') +
            (c.support_score != null
              ? '<span class="badge">' +
                esc(tr('Support', 'สนับสนุน') + ': ' + fmtPct(c.support_score, 1)) +
                '</span>'
              : '') +
            '</div></div>' +
            (c.contradiction_detail
              ? '<div class="token-meta-row" style="margin-top:4px;">' +
                '<span class="badge-quarantined">' +
                esc(tr('Contradiction', 'ข้อขัดแย้ง')) +
                '</span> ' +
                '<span>' +
                esc(c.contradiction_detail) +
                '</span></div>'
              : '') +
            (c.suggested_fix
              ? '<div class="token-meta-row" style="margin-top:4px;">' +
                '<span class="badge-drift">' +
                esc(tr('Suggested fix', 'คำแนะนำแก้ไข')) +
                '</span> ' +
                '<span>' +
                esc(c.suggested_fix) +
                '</span></div>'
              : '') +
            '</div>';
        });
      }

      out.innerHTML = html;
    }
  }

  async function runAgentic(opts) {
    if (!guardLiveMode()) return null;
    const query = (opts && opts.query != null ? String(opts.query) : readInput('bp-agentic-query')).trim();
    if (!query) {
      toast(tr('Enter a query for Agentic Multi-Hop search.', 'กรุณากรอกคำค้นหาสำหรับ Agentic Multi-Hop'), 'warn');
      const el = byId('bp-agentic-query');
      if (el) el.focus();
      return null;
    }
    const rawHops = opts && opts.max_hops != null ? Number(opts.max_hops) : Number(readInput('bp-agentic-hops') || 2);
    const maxHops = Number.isFinite(rawHops) ? Math.max(1, Math.min(3, Math.round(rawHops))) : 2;

    const btn = byId('bp-agentic-run-btn');
    return withBusyLock(
      'bp-agentic',
      btn,
      tr('Running…', 'กำลังค้นหา…'),
      async () => {
        try {
          const payload = {
            query,
            max_hops: maxHops,
            top_k: (opts && opts.top_k) || 6,
            use_maxsim_rerank: true,
            use_raptor_context: true,
          };
          if (opts && opts.namespace) payload.namespace = opts.namespace;
          const data = await apiJson('/api/rag/agentic', {
            method: 'POST',
            body: payload,
          });
          state.agenticResp = data;
          state.agenticMode = 'agentic';
          renderAgenticPanel();
          return data;
        } catch (err) {
          renderPanelError(byId('bp-agentic-out'), err, tr('Agentic Multi-Hop', 'การค้นหาแบบ Agentic Multi-Hop'));
          return null;
        }
      },
      [byId('bp-raptor-build-btn'), byId('bp-raptor-query-btn'), byId('bp-verify-answer-btn')]
    );
  }

  async function buildRaptor() {
    if (!guardLiveMode()) return null;
    const btn = byId('bp-raptor-build-btn');
    return withBusyLock(
      'bp-raptor-build',
      btn,
      tr('Building…', 'กำลังสร้าง…'),
      async () => {
        try {
          const tree = await apiJson('/api/rag/raptor/build', {
            method: 'POST',
            body: {},
          });
          state.raptorTree = tree;
          state.agenticMode = 'raptor-build';
          renderAgenticPanel();
          toast(tr('RAPTOR pyramid built successfully.', 'สร้างพีระมิด RAPTOR สำเร็จ'), 'success');
          loadSummary({ silent: true });
          return tree;
        } catch (err) {
          renderPanelError(byId('bp-agentic-out'), err, tr('Build RAPTOR', 'สร้างดัชนี RAPTOR'));
          return null;
        }
      },
      [byId('bp-agentic-run-btn'), byId('bp-raptor-query-btn'), byId('bp-verify-answer-btn')]
    );
  }

  async function queryRaptor(opts) {
    if (!guardLiveMode()) return null;
    const query = (opts && opts.query != null ? String(opts.query) : readInput('bp-agentic-query')).trim();
    if (!query) {
      toast(tr('Enter a query for RAPTOR search.', 'กรุณากรอกคำค้นหาสำหรับ RAPTOR'), 'warn');
      const el = byId('bp-agentic-query');
      if (el) el.focus();
      return null;
    }
    const btn = byId('bp-raptor-query-btn');
    return withBusyLock(
      'bp-raptor-query',
      btn,
      tr('Querying…', 'กำลังสืบค้น…'),
      async () => {
        try {
          const payload = { query, top_k: (opts && opts.top_k) || 6 };
          if (opts && opts.namespace) payload.namespace = opts.namespace;
          const resp = await apiJson('/api/rag/raptor/query', {
            method: 'POST',
            body: payload,
          });
          state.raptorQueryResp = resp;
          state.agenticMode = 'raptor-query';
          renderAgenticPanel();
          return resp;
        } catch (err) {
          renderPanelError(byId('bp-agentic-out'), err, tr('RAPTOR Query', 'การค้นหา RAPTOR'));
          return null;
        }
      },
      [byId('bp-agentic-run-btn'), byId('bp-raptor-build-btn'), byId('bp-verify-answer-btn')]
    );
  }

  async function verifyAnswer(answer, query) {
    if (!guardLiveMode()) return null;
    let answerText = '';
    let queryText = '';
    if (answer && typeof answer === 'object') {
      answerText = answer.answer != null ? String(answer.answer).trim() : '';
      queryText = answer.query != null ? String(answer.query).trim() : '';
    } else {
      answerText = answer != null ? String(answer).trim() : '';
      queryText = query != null ? String(query).trim() : '';
    }

    if (!answerText) {
      const inputText = readInput('bp-agentic-query');
      const lastSnippet = getLastAgenticSnippet();
      const lastQuery =
        state.agenticResp && typeof state.agenticResp.query === 'string'
          ? state.agenticResp.query.trim()
          : '';
      if (lastSnippet && (!inputText || inputText === lastQuery)) {
        answerText = lastSnippet;
        if (!queryText) queryText = inputText || lastQuery;
      } else if (inputText) {
        answerText = inputText;
        if (!queryText) queryText = lastQuery || inputText;
      }
    }

    if (!answerText) {
      toast(
        tr(
          'Enter an answer or run an Agentic query before verifying citations.',
          'กรุณากรอกคำตอบหรือรันการค้นหา Agentic ก่อนตรวจสอบการอ้างอิง'
        ),
        'warn'
      );
      const el = byId('bp-agentic-query');
      if (el) el.focus();
      return null;
    }

    const btn = byId('bp-verify-answer-btn');
    return withBusyLock(
      'bp-verify-answer',
      btn,
      tr('Verifying…', 'กำลังตรวจสอบ…'),
      async () => {
        try {
          const payload = { answer: answerText, query: queryText };
          const resp = await apiJson('/api/rag/verify-answer', {
            method: 'POST',
            body: payload,
          });
          state.verifyReport = resp;
          state.agenticMode = 'verify-answer';
          renderAgenticPanel();
          return resp;
        } catch (err) {
          renderPanelError(
            byId('bp-agentic-out'),
            err,
            tr('Verify Citations', 'ตรวจสอบการอ้างอิงคำตอบ')
          );
          return null;
        }
      },
      [byId('bp-agentic-run-btn'), byId('bp-raptor-build-btn'), byId('bp-raptor-query-btn')]
    );
  }

  // --- Panel 5: Code Impact Blast-Radius & Decision Lineage -----------------

  function renderTagList(title, items) {
    if (!Array.isArray(items) || items.length === 0) return '';
    return (
      '<div class="token-meta-row" style="margin-top:4px;"><span>' +
      esc(title) +
      ':</span> ' +
      items
        .slice(0, 12)
        .map((item) => '<code>' + esc(item) + '</code>')
        .join(' ') +
      (items.length > 12 ? ' <span class="badge">+' + esc(fmtInt(items.length - 12)) + '</span>' : '') +
      '</div>'
    );
  }

  function renderCodeImpactPanel() {
    const out = byId('bp-code-impact-out');
    if (!out) return;

    if (state.codeImpactMode === 'build' && state.codeImpactIndex) {
      const idx = state.codeImpactIndex;
      const files = Array.isArray(idx.files_indexed) ? idx.files_indexed.length : 0;
      const symbols = Array.isArray(idx.symbols) ? idx.symbols.length : 0;
      const edges = Array.isArray(idx.edges) ? idx.edges.length : 0;
      const routes = Array.isArray(idx.routes) ? idx.routes.length : 0;
      const mcpTools = Array.isArray(idx.mcp_tools) ? idx.mcp_tools.length : 0;
      out.innerHTML =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('Code Impact Graph Built', 'สร้างกราฟผลกระทบโค้ดแล้ว')) +
        '</strong>' +
        '<span class="badge-verified">' +
        esc(fmtInt(files) + ' ' + tr('files', 'ไฟล์')) +
        '</span></div>' +
        '<div class="token-meta-row">' +
        '<span class="badge">' +
        esc(tr('Symbols', 'สัญลักษณ์') + ': ' + fmtInt(symbols)) +
        '</span>' +
        '<span class="badge">' +
        esc(tr('Edges', 'เส้นเชื่อม') + ': ' + fmtInt(edges)) +
        '</span>' +
        '<span class="badge">' +
        esc(tr('Routes', 'เส้นทาง API') + ': ' + fmtInt(routes)) +
        '</span>' +
        '<span class="badge">' +
        esc('MCP: ' + fmtInt(mcpTools)) +
        '</span>' +
        '<span>' +
        esc(fmtDate(idx.built_at)) +
        '</span></div>' +
        renderTechDetails(pickTechTrace(idx)) +
        '</div>';
      return;
    }

    if (state.codeImpactMode === 'blast' && state.blastRadius) {
      const b = state.blastRadius;
      const summary = isThai() ? b.summary_th || b.summary_en : b.summary_en || b.summary_th;
      out.innerHTML =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('Blast Radius', 'รัศมีผลกระทบ') + ': ' + (b.target || '')) +
        '</strong>' +
        '<div class="token-meta-row">' +
        statusBadgeHtml(b.risk_level || 'low') +
        '<span class="badge">' +
        esc(tr('Hops', 'ฮอป') + ': ' + fmtInt(b.max_hops)) +
        '</span></div></div>' +
        renderTagList(tr('Resolved Files', 'ไฟล์เป้าหมาย'), b.resolved_files) +
        renderTagList(tr('Direct Callers', 'ผู้เรียกโดยตรง'), b.direct_callers) +
        renderTagList(tr('Transitive Files', 'ไฟล์ที่ได้รับผลกระทบ'), b.transitive_impacted_files) +
        renderTagList(tr('Impacted Tests', 'เทสต์ที่เกี่ยวข้อง'), b.impacted_tests) +
        renderTagList(tr('Impacted Routes', 'API ที่ได้รับผลกระทบ'), b.impacted_routes) +
        renderTagList(tr('Impacted MCP Tools', 'เครื่องมือ MCP ที่ได้รับผลกระทบ'), b.impacted_mcp_tools) +
        renderTechDetails(pickTechTrace(b) || summary) +
        '</div>';
      return;
    }

    if (state.codeImpactMode === 'hotspots' && state.codeHotspots) {
      const r = state.codeHotspots;
      const hotspots = Array.isArray(r.hotspots)
        ? r.hotspots
        : Array.isArray(r.top_hotspots)
          ? r.top_hotspots
          : [];
      const cycles = Array.isArray(r.circular_dependencies)
        ? r.circular_dependencies
        : Array.isArray(r.cycles)
          ? r.cycles
          : Array.isArray(r.dependency_cycles)
            ? r.dependency_cycles
            : [];
      const summary = isThai() ? r.summary_th || r.summary_en : r.summary_en || r.summary_th;
      const totalFiles = typeof r.total_files === 'number' ? r.total_files : null;
      const totalEdges = typeof r.total_edges === 'number' ? r.total_edges : null;

      let html =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('Code Hotspots & Circular Dependencies', 'จุดเสี่ยงของโค้ดและการพึ่งพาแบบวนรอบ')) +
        '</strong>' +
        '<div class="token-meta-row">' +
        '<span class="badge">' +
        esc(fmtInt(hotspots.length) + ' ' + tr('hotspots', 'จุดเสี่ยง')) +
        '</span>' +
        '<span class="' +
        (cycles.length > 0 ? 'badge-quarantined' : 'badge-verified') +
        '">' +
        esc(fmtInt(cycles.length) + ' ' + tr('cycles', 'วงจรวนรอบ')) +
        '</span>' +
        (totalFiles !== null
          ? '<span class="badge">' +
            esc(fmtInt(totalFiles) + ' ' + tr('files', 'ไฟล์')) +
            '</span>'
          : '') +
        (totalEdges !== null
          ? '<span class="badge">' +
            esc(fmtInt(totalEdges) + ' ' + tr('edges', 'เส้นเชื่อม')) +
            '</span>'
          : '') +
        '</div></div>' +
        renderTechDetails(pickTechTrace(r) || summary) +
        '</div>';

      if (hotspots.length === 0) {
        html +=
          '<div class="gov-item"><div class="token-meta-row"><span>' +
          esc(tr('No hotspot files detected.', 'ไม่พบไฟล์จุดเสี่ยง')) +
          '</span></div></div>';
      } else {
        hotspots.slice(0, 20).forEach((h, idx) => {
          const item = h && typeof h === 'object' ? h : { file_path: String(h || '') };
          const filePath = item.file_path || item.file || item.path || '';
          const fanIn =
            typeof item.fan_in === 'number'
              ? item.fan_in
              : typeof item.in_degree === 'number'
                ? item.in_degree
                : null;
          const fanOut =
            typeof item.fan_out === 'number'
              ? item.fan_out
              : typeof item.out_degree === 'number'
                ? item.out_degree
                : null;
          const score =
            typeof item.hotspot_score === 'number'
              ? item.hotspot_score
              : typeof item.coupling_score === 'number'
                ? item.coupling_score
                : typeof item.risk_score === 'number'
                  ? item.risk_score
                  : typeof item.score === 'number'
                    ? item.score
                    : null;
          const symCount =
            typeof item.symbol_count === 'number'
              ? item.symbol_count
              : typeof item.symbols === 'number'
                ? item.symbols
                : null;
          const routeCount = typeof item.route_count === 'number' ? item.route_count : null;
          const mcpCount = typeof item.mcp_tool_count === 'number' ? item.mcp_tool_count : null;

          html +=
            '<div class="gov-item">' +
            '<div class="gov-item-head">' +
            '<strong>#' +
            esc(fmtInt(idx + 1)) +
            ' <code>' +
            esc(filePath) +
            '</code></strong>' +
            '<div class="token-meta-row">' +
            (item.risk_level ? statusBadgeHtml(item.risk_level) : '') +
            (score !== null
              ? '<span class="badge-drift">' +
                esc(tr('Score', 'คะแนน') + ': ' + fmtNum(score, 2)) +
                '</span>'
              : '') +
            '</div></div>' +
            '<div class="token-meta-row">' +
            (fanIn !== null
              ? '<span class="badge">' + esc('fan-in: ' + fmtInt(fanIn)) + '</span>'
              : '') +
            (fanOut !== null
              ? '<span class="badge">' + esc('fan-out: ' + fmtInt(fanOut)) + '</span>'
              : '') +
            (symCount !== null
              ? '<span class="badge">' +
                esc(tr('Symbols', 'สัญลักษณ์') + ': ' + fmtInt(symCount)) +
                '</span>'
              : '') +
            (routeCount !== null && routeCount > 0
              ? '<span class="badge">' +
                esc(tr('Routes', 'เส้นทาง API') + ': ' + fmtInt(routeCount)) +
                '</span>'
              : '') +
            (mcpCount !== null && mcpCount > 0
              ? '<span class="badge">' + esc('MCP: ' + fmtInt(mcpCount)) + '</span>'
              : '') +
            '</div></div>';
        });
      }

      if (cycles.length === 0) {
        html +=
          '<div class="gov-item"><div class="gov-item-head">' +
          '<strong>' +
          esc(tr('Circular Dependencies (Tarjan SCC)', 'การพึ่งพาแบบวนรอบ (Tarjan SCC)')) +
          '</strong>' +
          '<span class="badge-verified">' +
          esc(tr('No cycles detected', 'ไม่พบวงจรวนรอบ')) +
          '</span></div></div>';
      } else {
        html +=
          '<div class="gov-item"><div class="gov-item-head">' +
          '<strong>' +
          esc(tr('Circular Dependencies (Tarjan SCC)', 'การพึ่งพาแบบวนรอบ (Tarjan SCC)')) +
          '</strong>' +
          '<span class="badge-quarantined">' +
          esc(fmtInt(cycles.length) + ' ' + tr('SCC cycle(s)', 'วงจร SCC')) +
          '</span></div>';
        cycles.slice(0, 20).forEach((c, idx) => {
          const nodes = Array.isArray(c)
            ? c
            : Array.isArray(c && c.files)
              ? c.files
              : Array.isArray(c && c.nodes)
                ? c.nodes
                : Array.isArray(c && c.cycle)
                  ? c.cycle
                  : [];
          const loopNodes =
            nodes.length > 1 && nodes[0] !== nodes[nodes.length - 1]
              ? nodes.concat([nodes[0]])
              : nodes;
          const chainText = loopNodes.map((n) => String(n)).join(' → ');
          const sev = c && typeof c === 'object' ? c.severity || c.risk_level : '';
          html +=
            '<div class="token-meta-row" style="margin-top:6px;">' +
            '<span class="badge-quarantined">' +
            esc(
              tr('Cycle', 'วงจร') +
                ' #' +
                fmtInt(idx + 1) +
                ' (' +
                fmtInt(nodes.length) +
                ')'
            ) +
            '</span>' +
            (sev ? statusBadgeHtml(sev) : '') +
            '<code>' +
            esc(chainText || '—') +
            '</code></div>';
        });
        html += '</div>';
      }

      out.innerHTML = html;
      return;
    }

    if (state.codeImpactMode === 'recommend-tests' && state.testRecommendations) {
      const rec = state.testRecommendations;
      const tests = Array.isArray(rec.recommended_tests)
        ? rec.recommended_tests
        : Array.isArray(rec.tests)
          ? rec.tests
          : [];
      const changed = Array.isArray(rec.changed_files) ? rec.changed_files : [];
      const summary = isThai() ? rec.summary_th || rec.summary_en : rec.summary_en || rec.summary_th;

      let html =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('Recommended Tests', 'เทสต์ที่แนะนำให้รัน')) +
        '</strong>' +
        '<div class="token-meta-row">' +
        '<span class="badge-verified">' +
        esc(fmtInt(tests.length) + ' ' + tr('tests', 'เทสต์')) +
        '</span>' +
        (typeof rec.max_hops === 'number'
          ? '<span class="badge">' +
            esc(tr('Hops', 'ฮอป') + ': ' + fmtInt(rec.max_hops)) +
            '</span>'
          : '') +
        '</div></div>' +
        renderTagList(tr('Changed Files', 'ไฟล์ที่เปลี่ยนแปลง'), changed) +
        renderTechDetails(pickTechTrace(rec) || summary) +
        '</div>';

      if (tests.length === 0) {
        html +=
          '<div class="gov-item"><div class="token-meta-row"><span>' +
          esc(tr('No affected tests matched the changed files.', 'ไม่พบเทสต์ที่ได้รับผลกระทบจากไฟล์ที่ระบุ')) +
          '</span></div></div>';
      } else {
        tests.slice(0, 25).forEach((t) => {
          const item = t && typeof t === 'object' ? t : { test_file: String(t || '') };
          const testFile = item.test_file || item.file_path || item.file || item.path || '';
          const hops =
            typeof item.min_hops === 'number'
              ? item.min_hops
              : typeof item.hops === 'number'
                ? item.hops
                : typeof item.distance === 'number'
                  ? item.distance
                  : null;
          const score = typeof item.score === 'number' ? item.score : null;
          const priority = item.priority || item.risk_level || '';
          const reasons = Array.isArray(item.triggered_by)
            ? item.triggered_by
            : Array.isArray(item.matched_changed_files)
              ? item.matched_changed_files
              : Array.isArray(item.reasons)
                ? item.reasons
                : [];
          html +=
            '<div class="gov-item">' +
            '<div class="gov-item-head">' +
            '<code>' +
            esc(testFile) +
            '</code>' +
            '<div class="token-meta-row">' +
            (priority ? statusBadgeHtml(priority) : '') +
            (hops !== null
              ? '<span class="badge">' +
                esc(fmtInt(hops) + ' ' + tr('hop(s)', 'ฮอป')) +
                '</span>'
              : '') +
            (score !== null
              ? '<span class="badge">' + esc(fmtNum(score, 2)) + '</span>'
              : '') +
            '</div></div>' +
            (item.reason ? '<div>' + esc(item.reason) + '</div>' : '') +
            renderTagList(tr('Triggered By', 'เชื่อมโยงจาก'), reasons) +
            '</div>';
        });
      }

      out.innerHTML = html;
      return;
    }

    if (state.codeImpactMode === 'trace' && state.callChain) {
      const trc = state.callChain;
      const pathFiles = Array.isArray(trc.path)
        ? trc.path
        : Array.isArray(trc.files)
          ? trc.files
          : Array.isArray(trc.chain)
            ? trc.chain
            : [];
      const steps = Array.isArray(trc.steps)
        ? trc.steps
        : Array.isArray(trc.edges)
          ? trc.edges
          : [];
      const found =
        trc.found !== undefined
          ? Boolean(trc.found)
          : trc.reachable !== undefined
            ? Boolean(trc.reachable)
            : pathFiles.length > 0 || steps.length > 0;
      const summary = isThai() ? trc.summary_th || trc.summary_en : trc.summary_en || trc.summary_th;
      const fromLabel = trc.from || trc.source || '';
      const toLabel = trc.to || trc.target || '';
      const hopCount =
        typeof trc.hops === 'number'
          ? trc.hops
          : typeof trc.hop_count === 'number'
            ? trc.hop_count
            : steps.length > 0
              ? steps.length
              : pathFiles.length > 1
                ? pathFiles.length - 1
                : 0;

      let html =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('Call Chain Trace', 'รอยเส้นทางการเรียกใช้งาน') + ': ' + fromLabel + ' → ' + toLabel) +
        '</strong>' +
        '<div class="token-meta-row">' +
        statusBadgeHtml(found ? 'resolved' : 'warning') +
        '<span class="badge">' +
        esc(fmtInt(hopCount) + ' ' + tr('hop(s)', 'ฮอป')) +
        '</span></div></div>';

      if (pathFiles.length > 0) {
        html +=
          '<div class="token-meta-row" style="margin-top:6px;"><code>' +
          esc(pathFiles.map((p) => String(p)).join(' → ')) +
          '</code></div>';
      }

      let stepsHtml = '';
      if (steps.length > 0) {
        stepsHtml += '<div style="margin-top:6px;">';
        steps.slice(0, 20).forEach((st) => {
          if (typeof st === 'string') {
            stepsHtml += '<div class="token-meta-row"><code>' + esc(st) + '</code></div>';
            return;
          }
          const src = st.from_file || st.from || st.source || '';
          const dst = st.to_file || st.to || st.target || '';
          const rel = st.relation || st.kind || '->';
          const ref = st.symbol_or_ref || st.symbol || '';
          const edgeLabel = ref ? rel + ': ' + ref : rel;
          stepsHtml +=
            '<div class="token-meta-row"><code>' +
            esc(src + ' —[' + edgeLabel + ']→ ' + dst) +
            '</code></div>';
        });
        stepsHtml += '</div>';
      } else if (!found && !summary) {
        html +=
          '<div class="token-meta-row"><span>' +
          esc(tr('No call chain path found within the hop limit.', 'ไม่พบเส้นทางการเรียกใช้งานภายในจำนวนฮอปที่กำหนด')) +
          '</span></div>';
      }

      html += renderTechDetails(pickTechTrace(trc) || summary, stepsHtml);
      html += '</div>';
      out.innerHTML = html;
      return;
    }

    if (state.codeImpactMode === 'why' && state.whyExplanation) {
      const w = state.whyExplanation;
      const answer = isThai() ? w.answer_th || w.answer_en : w.answer_en || w.answer_th;
      const matched = Array.isArray(w.matched_decisions) ? w.matched_decisions : [];
      const chain = Array.isArray(w.causal_chain) ? w.causal_chain : [];

      let html =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('Decision Lineage: Why', 'สายวิวัฒนาการการตัดสินใจ: ทำไม') + ' — ' + (w.topic || '')) +
        '</strong>' +
        '<div class="token-meta-row">' +
        '<span class="badge-verified">' +
        esc(fmtPct(w.confidence, 0)) +
        '</span>' +
        '<span class="badge">' +
        esc(tr('Active', 'ใช้งานอยู่') + ': ' + fmtInt(w.active_count)) +
        '</span>' +
        '<span class="badge-drift">' +
        esc(tr('Superseded', 'ถูกแทนที่') + ': ' + fmtInt(w.superseded_count)) +
        '</span></div></div>' +
        (answer ? '<blockquote class="gov-quote">' + esc(answer) + '</blockquote>' : '') +
        renderTechDetails(pickTechTrace(w)) +
        '</div>';

      matched.slice(0, 8).forEach((dec) => {
        html +=
          '<div class="gov-item">' +
          '<div class="gov-item-head">' +
          '<strong>' +
          esc(dec.title || dec.id || tr('Decision', 'การตัดสินใจ')) +
          '</strong>' +
          '<div class="token-meta-row">' +
          statusBadgeHtml(dec.status || 'active') +
          '<span>' +
          esc(fmtDate(dec.timestamp)) +
          '</span></div></div>' +
          (dec.quote ? '<blockquote class="gov-quote">' + esc(dec.quote) + '</blockquote>' : '') +
          renderTagList(tr('Related Files', 'ไฟล์ที่เกี่ยวข้อง'), dec.related_files) +
          '</div>';
      });

      if (chain.length > 0) {
        html +=
          '<div class="gov-item"><div class="gov-item-head"><strong>' +
          esc(tr('Causal Chain', 'ห่วงโซ่สาเหตุ')) +
          '</strong></div>' +
          chain
            .slice(0, 10)
            .map((lk) => {
              const label = lk.relation || lk.kind || '->';
              const from = lk.from || lk.source || '';
              const to = lk.to || lk.target || lk.detail || '';
              return '<div class="token-meta-row"><code>' + esc(from + ' —[' + label + ']→ ' + to) + '</code></div>';
            })
            .join('') +
          '</div>';
      }

      out.innerHTML = html;
      return;
    }

    if (state.codeImpactMode === 'decisions') {
      const decisions = Array.isArray(state.decisions) ? state.decisions : [];
      if (decisions.length === 0) {
        renderEmptyBox(out, tr('No architectural decisions recorded yet.', 'ยังไม่มีบันทึกการตัดสินใจด้านสถาปัตยกรรม'));
        return;
      }
      out.innerHTML = decisions
        .slice(0, 20)
        .map(
          (dec) =>
            '<div class="gov-item">' +
            '<div class="gov-item-head">' +
            '<strong>' +
            esc(dec.title || dec.id || tr('Decision', 'การตัดสินใจ')) +
            '</strong>' +
            '<div class="token-meta-row">' +
            (dec.namespace ? '<span class="badge">' + esc(dec.namespace) + '</span>' : '') +
            statusBadgeHtml(dec.status || 'active') +
            '<span>' +
            esc(fmtDate(dec.timestamp)) +
            '</span></div></div>' +
            (dec.summary || dec.rationale ? '<div>' + esc(dec.summary || dec.rationale) + '</div>' : '') +
            renderTagList(tr('Files', 'ไฟล์'), dec.related_files) +
            '</div>'
        )
        .join('');
    }
  }

  async function buildCodeImpact(opts) {
    if (!guardLiveMode()) return null;
    const btn = byId('bp-code-build-btn');
    return withBusyLock(
      'bp-code-build',
      btn,
      tr('Indexing…', 'กำลังสร้างดัชนี…'),
      async () => {
        try {
          const payload = {};
          if (opts && opts.repo_dir) payload.repo_dir = String(opts.repo_dir);
          const idx = await apiJson('/api/code/impact/build', {
            method: 'POST',
            body: payload,
          });
          state.codeImpactIndex = idx;
          state.codeImpactMode = 'build';
          renderCodeImpactPanel();
          toast(tr('Code impact graph indexed.', 'สร้างกราฟผลกระทบโค้ดแล้ว'), 'success');
          loadSummary({ silent: true });
          return idx;
        } catch (err) {
          renderPanelError(byId('bp-code-impact-out'), err, tr('Build Code Impact', 'สร้างกราฟผลกระทบโค้ด'));
          return null;
        }
      },
      [
        byId('bp-code-blast-btn'),
        byId('bp-code-hotspots-btn'),
        byId('bp-explain-why-btn'),
        byId('bp-decisions-btn'),
      ]
    );
  }

  async function runBlastRadius(opts) {
    if (!guardLiveMode()) return null;
    const target = (opts && opts.target != null ? String(opts.target) : readInput('bp-code-target')).trim();
    if (!target) {
      toast(tr('Enter a file path or symbol name first.', 'กรุณาระบุชื่อไฟล์หรือชื่อฟังก์ชัน/สัญลักษณ์ก่อน'), 'warn');
      const el = byId('bp-code-target');
      if (el) el.focus();
      return null;
    }
    const btn = byId('bp-code-blast-btn');
    return withBusyLock(
      'bp-code-blast',
      btn,
      tr('Analyzing…', 'กำลังวิเคราะห์…'),
      async () => {
        try {
          const report = await apiJson('/api/code/impact/blast-radius', {
            method: 'POST',
            body: { target, max_hops: (opts && opts.max_hops) || 3 },
          });
          state.blastRadius = report;
          state.codeImpactMode = 'blast';
          renderCodeImpactPanel();
          return report;
        } catch (err) {
          renderPanelError(byId('bp-code-impact-out'), err, tr('Blast Radius', 'วิเคราะห์รัศมีผลกระทบ'));
          return null;
        }
      },
      [
        byId('bp-code-build-btn'),
        byId('bp-code-hotspots-btn'),
        byId('bp-explain-why-btn'),
        byId('bp-decisions-btn'),
      ]
    );
  }

  async function loadCodeHotspots(topK) {
    if (!guardLiveMode()) return null;
    const rawTopK = topK && typeof topK === 'object' ? topK.top_k : topK;
    const parsedTopK = Number(rawTopK);
    const effectiveTopK =
      Number.isFinite(parsedTopK) && parsedTopK > 0 ? Math.floor(parsedTopK) : 15;
    const btn = byId('bp-code-hotspots-btn');
    return withBusyLock(
      'bp-code-hotspots',
      btn,
      tr('Analyzing…', 'กำลังวิเคราะห์…'),
      async () => {
        try {
          const report = await apiJson('/api/code/impact/hotspots', {
            method: 'POST',
            body: { top_k: effectiveTopK },
          });
          state.codeHotspots = report;
          state.codeImpactMode = 'hotspots';
          renderCodeImpactPanel();
          return report;
        } catch (err) {
          renderPanelError(
            byId('bp-code-impact-out'),
            err,
            tr('Code Hotspots & Cycles', 'จุดเสี่ยงและวงจรการพึ่งพา')
          );
          return null;
        }
      },
      [
        byId('bp-code-build-btn'),
        byId('bp-code-blast-btn'),
        byId('bp-explain-why-btn'),
        byId('bp-decisions-btn'),
      ]
    );
  }

  async function recommendTests(changedFiles, maxHops) {
    if (!guardLiveMode()) return null;
    let rawFiles = changedFiles;
    let rawMaxHops = maxHops;
    if (changedFiles && typeof changedFiles === 'object' && !Array.isArray(changedFiles)) {
      rawFiles = changedFiles.changed_files;
      if (rawMaxHops === undefined) rawMaxHops = changedFiles.max_hops;
    }
    let files = [];
    if (Array.isArray(rawFiles)) {
      files = rawFiles.map((f) => String(f || '').trim()).filter(Boolean);
    } else if (typeof rawFiles === 'string') {
      files = rawFiles
        .split(/[\n,]/)
        .map((f) => f.trim())
        .filter(Boolean);
    } else {
      const fallback = readInput('bp-code-target');
      if (fallback) {
        files = fallback
          .split(/[\n,]/)
          .map((f) => f.trim())
          .filter(Boolean);
      }
    }
    if (files.length === 0) {
      toast(
        tr('Provide at least one changed file path first.', 'กรุณาระบุพาธไฟล์ที่เปลี่ยนแปลงอย่างน้อย 1 ไฟล์ก่อน'),
        'warn'
      );
      return null;
    }
    const parsedHops = Number(rawMaxHops);
    const effectiveHops =
      Number.isFinite(parsedHops) && parsedHops > 0 ? Math.floor(parsedHops) : 3;
    return withBusyLock('bp-code-recommend-tests', null, '', async () => {
      try {
        const report = await apiJson('/api/code/impact/recommend-tests', {
          method: 'POST',
          body: { changed_files: files, max_hops: effectiveHops },
        });
        state.testRecommendations = report;
        state.codeImpactMode = 'recommend-tests';
        renderCodeImpactPanel();
        return report;
      } catch (err) {
        renderPanelError(
          byId('bp-code-impact-out'),
          err,
          tr('Recommend Tests', 'แนะนำเทสต์ที่เกี่ยวข้อง')
        );
        return null;
      }
    });
  }

  async function traceCodeCallChain(from, to, maxHops) {
    if (!guardLiveMode()) return null;
    let rawFrom = from;
    let rawTo = to;
    let rawMaxHops = maxHops;
    if (from && typeof from === 'object') {
      rawFrom = from.from;
      rawTo = from.to;
      if (rawMaxHops === undefined) rawMaxHops = from.max_hops;
    }
    const fromVal = String(rawFrom == null ? '' : rawFrom).trim();
    const toVal = String(rawTo == null ? '' : rawTo).trim();
    if (!fromVal || !toVal) {
      toast(
        tr('Provide both source and target files/symbols to trace.', 'กรุณาระบุทั้งต้นทางและปลายทางเพื่อติดตามเส้นทางการเรียก'),
        'warn'
      );
      return null;
    }
    const parsedHops = Number(rawMaxHops);
    const effectiveHops =
      Number.isFinite(parsedHops) && parsedHops > 0 ? Math.floor(parsedHops) : 6;
    return withBusyLock('bp-code-trace', null, '', async () => {
      try {
        const report = await apiJson('/api/code/impact/trace', {
          method: 'POST',
          body: { from: fromVal, to: toVal, max_hops: effectiveHops },
        });
        state.callChain = report;
        state.codeImpactMode = 'trace';
        renderCodeImpactPanel();
        return report;
      } catch (err) {
        renderPanelError(
          byId('bp-code-impact-out'),
          err,
          tr('Trace Call Chain', 'ติดตามเส้นทางการเรียกใช้งาน')
        );
        return null;
      }
    });
  }

  async function explainWhy(opts) {
    if (!guardLiveMode()) return null;
    const topic = (opts && opts.topic != null ? String(opts.topic) : readInput('bp-code-target')).trim();
    if (!topic) {
      toast(tr('Enter a topic or decision question first.', 'กรุณาระบุหัวข้อที่ต้องการถามเหตุผลก่อน'), 'warn');
      const el = byId('bp-code-target');
      if (el) el.focus();
      return null;
    }
    const btn = byId('bp-explain-why-btn');
    return withBusyLock(
      'bp-explain-why',
      btn,
      tr('Explaining…', 'กำลังสืบหาเหตุผล…'),
      async () => {
        try {
          const payload = { topic };
          if (opts && opts.scope) payload.scope = String(opts.scope);
          const data = await apiJson('/api/graph/explain-why', {
            method: 'POST',
            body: payload,
          });
          state.whyExplanation = data;
          state.codeImpactMode = 'why';
          renderCodeImpactPanel();
          return data;
        } catch (err) {
          renderPanelError(byId('bp-code-impact-out'), err, tr('Explain Why', 'อธิบายเหตุผลการตัดสินใจ'));
          return null;
        }
      },
      [
        byId('bp-code-build-btn'),
        byId('bp-code-blast-btn'),
        byId('bp-code-hotspots-btn'),
        byId('bp-decisions-btn'),
      ]
    );
  }

  async function loadDecisions(opts) {
    if (!guardLiveMode()) return null;
    const btn = byId('bp-decisions-btn');
    return withBusyLock(
      'bp-decisions',
      btn,
      tr('Loading…', 'กำลังโหลด…'),
      async () => {
        try {
          const qs = buildQueryString({
            scope: opts && opts.scope ? String(opts.scope) : undefined,
            limit: (opts && opts.limit) || 25,
          });
          const data = await apiJson('/api/graph/decisions' + qs);
          state.decisions = Array.isArray(data && data.decisions) ? data.decisions : [];
          state.codeImpactMode = 'decisions';
          renderCodeImpactPanel();
          return data;
        } catch (err) {
          renderPanelError(byId('bp-code-impact-out'), err, tr('Decisions Timeline', 'ไทม์ไลน์การตัดสินใจ'));
          return null;
        }
      },
      [
        byId('bp-code-build-btn'),
        byId('bp-code-blast-btn'),
        byId('bp-code-hotspots-btn'),
        byId('bp-explain-why-btn'),
      ]
    );
  }

  // --- Panel 6: 8-Architecture Neuro-Hippocampal Benchmark Arena & Flywheel --

  function renderBenchmarkChart() {
    const host = byId('bp-benchmark-chart');
    if (!host) return;

    const chartTitle = tr(
      '8-Architecture Neuro-Hippocampal Benchmark Arena',
      'สนามประลองเบนช์มาร์ก 8 สถาปัตยกรรม (เทียบ HippoRAG v1/v2/v3)'
    );

    const report = state.benchmarkReport;
    const archs = report && Array.isArray(report.architectures) ? report.architectures.slice() : [];
    if (!report || archs.length === 0) {
      host.innerHTML =
        '<div class="gov-item"><div class="gov-item-head"><strong>' +
        esc(chartTitle) +
        '</strong></div><div class="token-meta-row"><span>' +
        esc(
          tr(
            'No benchmark report loaded yet. Click "Run Benchmark" or "Load Latest" to compare all 8 architectures across 7 categories (vs HippoRAG v1/v2/v3*).',
            'ยังไม่มีรายงานเบนช์มาร์ก กด "รันเบนช์มาร์ก" หรือ "โหลดล่าสุด" เพื่อเปรียบเทียบทั้ง 8 สถาปัตยกรรมใน 7 หมวดหมู่ (เทียบ HippoRAG v1/v2/v3*)'
          )
        ) +
        '</span></div></div>';
      return;
    }

    archs.sort((a, b) => safeNum(b && b.overall_score, 0) - safeNum(a && a.overall_score, 0));

    const width = safeNum(740, 740);
    const padX = safeNum(16, 16);
    const labelWidth = safeNum(214, 214);
    const valueWidth = safeNum(116, 116);
    const barTrackX = safeNum(padX + labelWidth, 230);
    const barTrackW = Math.max(40, safeNum(width - barTrackX - valueWidth - padX, 378));
    const headerH = safeNum(70, 70);
    const rowH = safeNum(36, 36);
    const footerH = safeNum(30, 30);
    const height = safeNum(headerH + archs.length * rowH + footerH, 140);

    const vsBm25 = fmtSignedPct(report.panyaforge_vs_bm25_gain);
    const vsHybrid = fmtSignedPct(report.panyaforge_vs_hybrid_gain);
    const vsGraph = fmtSignedPct(report.panyaforge_vs_graphrag_gain);
    const vsHippoV2 = fmtSignedPct(report.panyaforge_vs_hipporag_v2_gain);
    const vsHippoV3 = fmtSignedPct(report.panyaforge_vs_hipporag_v3_gain);

    const subtitleRow1 =
      'vs BM25: ' +
      vsBm25 +
      '  |  vs Hybrid RRF: ' +
      vsHybrid +
      '  |  vs GraphRAG: ' +
      vsGraph;
    const subtitleRow2 =
      'vs HippoRAG v2: ' + vsHippoV2 + '  |  vs HippoRAG v3*: ' + vsHippoV3;

    let rowsSvg = '';
    for (let i = 0; i < archs.length; i += 1) {
      const a = archs[i] && typeof archs[i] === 'object' ? archs[i] : {};
      const archKey = String(a.architecture || '');
      const isFullStack = archKey === 'panyaforge_full_stack';
      const isHippoV2V3 = archKey === 'hipporag_v2' || archKey === 'hipporag_v3_predicted';
      const score = Math.max(0, Math.min(1, safeNum(a.overall_score, 0)));
      const barW = safeNum(Math.max(4, Math.round(score * barTrackW)), 4);
      const y = safeNum(headerH + i * rowH, headerH);
      const barY = safeNum(y + 6, 0);
      const barH = safeNum(22, 22);
      const textY = safeNum(y + 21, 0);
      const scoreX = safeNum(barTrackX + barTrackW + 10, 0);
      const label = (isFullStack ? '★ ' : '') + (a.label || archKey || 'arch');
      const scoreLabel = fmtNum(score, 3) + ' (' + fmtPct(score, 1) + ')';

      const fillRef = isFullStack
        ? 'url(#bp-grad-gold-emerald)'
        : isHippoV2V3
          ? 'url(#bp-grad-cyan)'
          : 'url(#bp-grad-slate)';
      const strokeAttr = isFullStack
        ? ' stroke="#f59e0b" stroke-width="1.25"'
        : isHippoV2V3
          ? ' stroke="#818cf8" stroke-width="0.9"'
          : '';
      const labelColor = isFullStack ? '#f59e0b' : isHippoV2V3 ? '#38bdf8' : 'currentColor';
      const labelWeight = isFullStack ? '700' : isHippoV2V3 ? '600' : '500';
      const scoreColor = isFullStack ? '#10b981' : isHippoV2V3 ? '#818cf8' : 'currentColor';

      rowsSvg +=
        '<g>' +
        '<text x="' +
        safeNum(padX, 16) +
        '" y="' +
        safeNum(textY, 0) +
        '" fill="' +
        esc(labelColor) +
        '" font-size="11.5" font-weight="' +
        esc(labelWeight) +
        '" font-family="system-ui, -apple-system, sans-serif">' +
        esc(label) +
        '</text>' +
        '<rect x="' +
        safeNum(barTrackX, 0) +
        '" y="' +
        safeNum(barY, 0) +
        '" width="' +
        safeNum(barTrackW, 0) +
        '" height="' +
        safeNum(barH, 22) +
        '" rx="6" fill="rgba(148,163,184,0.16)" />' +
        '<rect x="' +
        safeNum(barTrackX, 0) +
        '" y="' +
        safeNum(barY, 0) +
        '" width="' +
        safeNum(barW, 4) +
        '" height="' +
        safeNum(barH, 22) +
        '" rx="6" fill="' +
        esc(fillRef) +
        '"' +
        strokeAttr +
        ' />' +
        '<text x="' +
        safeNum(scoreX, 0) +
        '" y="' +
        safeNum(textY, 0) +
        '" fill="' +
        esc(scoreColor) +
        '" font-size="11.5" font-weight="' +
        esc(isFullStack ? '700' : '600') +
        '" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">' +
        esc(scoreLabel) +
        '</text>' +
        '</g>';
    }

    const footerY = safeNum(height - 10, 0);
    const catCount = Array.isArray(report.category_breakdown) ? report.category_breakdown.length : 0;
    const footerText =
      tr('Archs', 'สถาปัตยกรรม') +
      ': ' +
      fmtInt(archs.length) +
      (catCount > 0 ? '  ·  ' + tr('Categories', 'หมวดหมู่') + ': ' + fmtInt(catCount) : '') +
      '  ·  ' +
      tr('Cases', 'กรณีทดสอบ') +
      ': ' +
      fmtInt(report.total_cases) +
      '  ·  ' +
      tr('Corpus docs', 'เอกสาร') +
      ': ' +
      fmtInt(report.corpus_docs) +
      '  ·  top_k=' +
      fmtInt(report.top_k) +
      '  ·  ' +
      fmtDate(report.timestamp);

    host.innerHTML =
      '<svg viewBox="0 0 ' +
      safeNum(width, 740) +
      ' ' +
      safeNum(height, 140) +
      '" width="100%" role="img" aria-label="' +
      esc(chartTitle) +
      '" style="display:block;max-width:100%;height:auto;border-radius:10px;background:rgba(15,23,42,0.45);border:1px solid rgba(148,163,184,0.2);">' +
      '<defs>' +
      '<linearGradient id="bp-grad-gold-emerald" x1="0%" y1="0%" x2="100%" y2="0%">' +
      '<stop offset="0%" stop-color="#10b981" />' +
      '<stop offset="65%" stop-color="#34d399" />' +
      '<stop offset="100%" stop-color="#f59e0b" />' +
      '</linearGradient>' +
      '<linearGradient id="bp-grad-cyan" x1="0%" y1="0%" x2="100%" y2="0%">' +
      '<stop offset="0%" stop-color="#06b6d4" />' +
      '<stop offset="50%" stop-color="#38bdf8" />' +
      '<stop offset="100%" stop-color="#8b5cf6" />' +
      '</linearGradient>' +
      '<linearGradient id="bp-grad-slate" x1="0%" y1="0%" x2="100%" y2="0%">' +
      '<stop offset="0%" stop-color="#475569" />' +
      '<stop offset="100%" stop-color="#64748b" />' +
      '</linearGradient>' +
      '</defs>' +
      '<text x="' +
      safeNum(padX, 16) +
      '" y="22" fill="currentColor" font-size="13.5" font-weight="700" font-family="system-ui, -apple-system, sans-serif">' +
      esc(chartTitle) +
      '</text>' +
      '<text x="' +
      safeNum(padX, 16) +
      '" y="40" fill="#10b981" font-size="11" font-weight="600" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">' +
      esc(subtitleRow1) +
      '</text>' +
      '<text x="' +
      safeNum(padX, 16) +
      '" y="56" fill="#38bdf8" font-size="11" font-weight="600" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">' +
      esc(subtitleRow2) +
      '</text>' +
      rowsSvg +
      '<text x="' +
      safeNum(padX, 16) +
      '" y="' +
      safeNum(footerY, 0) +
      '" fill="#94a3b8" font-size="10.5" font-family="system-ui, -apple-system, sans-serif">' +
      esc(footerText) +
      '</text>' +
      '</svg>';
  }

  function renderBenchmarkPanel() {
    renderBenchmarkChart();
    const out = byId('bp-benchmark-out');
    if (!out) return;

    if (state.benchmarkMode === 'benchmark' && state.benchmarkReport) {
      const r = state.benchmarkReport;
      const archs = Array.isArray(r.architectures)
        ? r.architectures
            .slice()
            .sort((a, b) => safeNum(b && b.overall_score, 0) - safeNum(a && a.overall_score, 0))
        : [];
      const cats = Array.isArray(r.category_breakdown) ? r.category_breakdown : [];

      let html =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('Benchmark Winner:', 'ผู้ชนะเบนช์มาร์ก:') + ' ' + (r.winner || 'panyaforge_full_stack')) +
        '</strong>' +
        '<div class="token-meta-row">' +
        '<span class="badge-verified">' +
        esc('vs BM25 ' + fmtSignedPct(r.panyaforge_vs_bm25_gain)) +
        '</span>' +
        '<span class="badge-verified">' +
        esc('vs Hybrid RRF ' + fmtSignedPct(r.panyaforge_vs_hybrid_gain)) +
        '</span>' +
        '<span class="badge">' +
        esc('vs GraphRAG ' + fmtSignedPct(r.panyaforge_vs_graphrag_gain)) +
        '</span>' +
        '<span class="badge-verified">' +
        esc('vs HippoRAG v2 ' + fmtSignedPct(r.panyaforge_vs_hipporag_v2_gain)) +
        '</span>' +
        '<span class="badge-verified">' +
        esc('vs HippoRAG v3* ' + fmtSignedPct(r.panyaforge_vs_hipporag_v3_gain)) +
        '</span></div></div></div>';

      if (archs.length > 0) {
        html +=
          '<div class="gov-item" style="overflow-x:auto;">' +
          '<table style="width:100%;border-collapse:collapse;font-size:12px;">' +
          '<thead><tr>' +
          '<th style="text-align:left;padding:4px 6px;">' +
          esc(tr('Architecture (8)', 'สถาปัตยกรรม (8)')) +
          '</th>' +
          '<th style="text-align:right;padding:4px 6px;">Overall</th>' +
          '<th style="text-align:right;padding:4px 6px;">R@5</th>' +
          '<th style="text-align:right;padding:4px 6px;">MRR</th>' +
          '<th style="text-align:right;padding:4px 6px;">Multi-Hop</th>' +
          '<th style="text-align:right;padding:4px 6px;">Temporal</th>' +
          '<th style="text-align:right;padding:4px 6px;">p50 ms</th>' +
          '</tr></thead><tbody>' +
          archs
            .map((a) => {
              const row = a && typeof a === 'object' ? a : {};
              const archKey = String(row.architecture || '');
              const isPf = archKey === 'panyaforge_full_stack';
              const isHippoV2V3 = archKey === 'hipporag_v2' || archKey === 'hipporag_v3_predicted';
              const rowStyle = isPf
                ? 'font-weight:700;'
                : isHippoV2V3
                  ? 'color:#38bdf8;font-weight:600;'
                  : '';
              return (
                '<tr style="' +
                rowStyle +
                '">' +
                '<td style="padding:4px 6px;">' +
                esc((isPf ? '★ ' : '') + (row.label || archKey)) +
                '</td>' +
                '<td style="text-align:right;padding:4px 6px;">' +
                esc(fmtNum(safeNum(row.overall_score, 0), 3)) +
                '</td>' +
                '<td style="text-align:right;padding:4px 6px;">' +
                esc(fmtNum(safeNum(row.recall_at_5, 0), 3)) +
                '</td>' +
                '<td style="text-align:right;padding:4px 6px;">' +
                esc(fmtNum(safeNum(row.mrr, 0), 3)) +
                '</td>' +
                '<td style="text-align:right;padding:4px 6px;">' +
                esc(fmtNum(safeNum(row.multihop_accuracy, 0), 3)) +
                '</td>' +
                '<td style="text-align:right;padding:4px 6px;">' +
                esc(fmtNum(safeNum(row.temporal_freshness_accuracy, 0), 3)) +
                '</td>' +
                '<td style="text-align:right;padding:4px 6px;">' +
                esc(fmtNum(safeNum(row.p50_latency_ms, 0), 1)) +
                '</td></tr>'
              );
            })
            .join('') +
          '</tbody></table></div>';
      }

      if (cats.length > 0) {
        const hasHippoV2 = cats.some(
          (c) => c && typeof c.hipporag_v2 === 'number' && Number.isFinite(c.hipporag_v2)
        );
        const hasHippoV3 = cats.some(
          (c) =>
            c &&
            typeof c.hipporag_v3_predicted === 'number' &&
            Number.isFinite(c.hipporag_v3_predicted)
        );
        const hasHippoV1 = cats.some(
          (c) => c && typeof c.hipporag_ppr === 'number' && Number.isFinite(c.hipporag_ppr)
        );
        const hasGraphRag = cats.some(
          (c) =>
            c && typeof c.graphrag_standard === 'number' && Number.isFinite(c.graphrag_standard)
        );

        html +=
          '<div class="gov-item" style="overflow-x:auto;">' +
          '<div class="gov-item-head"><strong>' +
          esc(
            tr(
              'Category Breakdown (' + cats.length + ' Categories)',
              'คะแนนแยกตามหมวดหมู่ (' + cats.length + ' หมวดหมู่)'
            )
          ) +
          '</strong></div>' +
          '<table style="width:100%;border-collapse:collapse;font-size:12px;">' +
          '<thead><tr>' +
          '<th style="text-align:left;padding:4px 6px;">' +
          esc(tr('Category', 'หมวดหมู่')) +
          '</th>' +
          '<th style="text-align:right;padding:4px 6px;">★ PF</th>' +
          (hasHippoV3
            ? '<th style="text-align:right;padding:4px 6px;color:#38bdf8;">Hippo v3*</th>'
            : '') +
          (hasHippoV2
            ? '<th style="text-align:right;padding:4px 6px;color:#38bdf8;">Hippo v2</th>'
            : '') +
          (hasHippoV1 ? '<th style="text-align:right;padding:4px 6px;">Hippo v1</th>' : '') +
          (hasGraphRag ? '<th style="text-align:right;padding:4px 6px;">GraphRAG</th>' : '') +
          '<th style="text-align:right;padding:4px 6px;">Hybrid</th>' +
          '<th style="text-align:right;padding:4px 6px;">BM25</th>' +
          '</tr></thead><tbody>' +
          cats
            .map((c) => {
              const row = c && typeof c === 'object' ? c : {};
              return (
                '<tr>' +
                '<td style="padding:4px 6px;"><code>' +
                esc(row.category || '') +
                '</code> (' +
                esc(fmtInt(safeNum(row.case_count, 0))) +
                ')</td>' +
                '<td style="text-align:right;padding:4px 6px;font-weight:700;">' +
                esc(fmtNum(safeNum(row.panyaforge_full_stack, 0), 3)) +
                '</td>' +
                (hasHippoV3
                  ? '<td style="text-align:right;padding:4px 6px;color:#38bdf8;">' +
                    esc(fmtNum(safeNum(row.hipporag_v3_predicted, 0), 3)) +
                    '</td>'
                  : '') +
                (hasHippoV2
                  ? '<td style="text-align:right;padding:4px 6px;color:#38bdf8;">' +
                    esc(fmtNum(safeNum(row.hipporag_v2, 0), 3)) +
                    '</td>'
                  : '') +
                (hasHippoV1
                  ? '<td style="text-align:right;padding:4px 6px;">' +
                    esc(fmtNum(safeNum(row.hipporag_ppr, 0), 3)) +
                    '</td>'
                  : '') +
                (hasGraphRag
                  ? '<td style="text-align:right;padding:4px 6px;">' +
                    esc(fmtNum(safeNum(row.graphrag_standard, 0), 3)) +
                    '</td>'
                  : '') +
                '<td style="text-align:right;padding:4px 6px;">' +
                esc(fmtNum(safeNum(row.naive_hybrid_rrf, 0), 3)) +
                '</td>' +
                '<td style="text-align:right;padding:4px 6px;">' +
                esc(fmtNum(safeNum(row.bm25_plain, 0), 3)) +
                '</td></tr>'
              );
            })
            .join('') +
          '</tbody></table></div>';
      }

      out.innerHTML = html;
      return;
    }

    if (state.benchmarkMode === 'flywheel-run' && state.flywheelReport) {
      const rep = state.flywheelReport;
      const entry = rep.entry || rep;
      const passed = Boolean(entry.regression_gate_passed);
      const files = Array.isArray(entry.dataset_files) ? entry.dataset_files : [];
      out.innerHTML =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('Flywheel Cycle', 'รอบฟลายวีล') + ' ' + (entry.cycle_id || '')) +
        '</strong>' +
        '<div class="token-meta-row">' +
        statusBadgeHtml(passed ? 'passed' : 'failed') +
        '<span class="badge">' +
        esc(entry.recommended_action || '—') +
        '</span></div></div>' +
        '<div class="token-meta-row">' +
        '<span class="badge">' +
        esc('Baseline: ' + fmtNum(entry.baseline_overall_score, 3)) +
        '</span>' +
        '<span class="badge-verified">' +
        esc('Candidate: ' + fmtNum(entry.candidate_overall_score, 3)) +
        '</span>' +
        '<span class="' +
        (safeNum(entry.score_delta, 0) >= 0 ? 'badge-verified' : 'badge-quarantined') +
        '">' +
        esc('Δ ' + fmtSignedPct(entry.score_delta)) +
        '</span>' +
        '<span class="badge">' +
        esc('Triplets: ' + fmtInt(entry.triplets_mined)) +
        '</span>' +
        '<span class="badge">' +
        esc('DPO: ' + fmtInt(entry.dpo_pairs_mined)) +
        '</span>' +
        '<span class="badge">' +
        esc('SFT: ' + fmtInt(entry.sft_samples_mined)) +
        '</span></div>' +
        renderTagList(tr('Datasets', 'ไฟล์ชุดข้อมูล'), files) +
        '</div>';
      return;
    }

    if (state.benchmarkMode === 'flywheel-ledger') {
      const entries = Array.isArray(state.flywheelLedger) ? state.flywheelLedger : [];
      if (entries.length === 0) {
        renderEmptyBox(out, tr('No flywheel cycles recorded yet.', 'ยังไม่มีประวัติรอบการทำงานของฟลายวีล'));
        return;
      }
      out.innerHTML = entries
        .slice(0, 20)
        .map((e) => {
          const passed = Boolean(e.regression_gate_passed);
          return (
            '<div class="gov-item">' +
            '<div class="gov-item-head">' +
            '<strong><code>' +
            esc(e.cycle_id || '') +
            '</code></strong>' +
            '<div class="token-meta-row">' +
            statusBadgeHtml(passed ? 'passed' : 'failed') +
            '<span class="badge">' +
            esc(e.recommended_action || '—') +
            '</span>' +
            '<span>' +
            esc(fmtDate(e.timestamp)) +
            '</span></div></div>' +
            '<div class="token-meta-row">' +
            '<span class="badge">' +
            esc('Base ' + fmtNum(e.baseline_overall_score, 3)) +
            '</span>' +
            '<span class="badge-verified">' +
            esc('Cand ' + fmtNum(e.candidate_overall_score, 3)) +
            '</span>' +
            '<span class="badge">' +
            esc('Δ ' + fmtSignedPct(e.score_delta)) +
            '</span>' +
            '<span class="badge">' +
            esc(tr('Feedback', 'ฟีดแบ็ก') + ': ' + fmtInt(e.feedback_count)) +
            '</span></div></div>'
          );
        })
        .join('');
    }
  }

  async function runBenchmark(opts) {
    if (!guardLiveMode()) return null;
    const btn = byId('bp-bench-run-btn');
    return withBusyLock(
      'bp-benchmark',
      btn,
      tr('Benchmarking…', 'กำลังรันเบนช์มาร์ก…'),
      async () => {
        try {
          const payload = {
            top_k: (opts && opts.top_k) || 5,
            save_report: opts && opts.save_report !== undefined ? Boolean(opts.save_report) : true,
            include_case_details: Boolean(opts && opts.include_case_details),
          };
          const data = await apiJson('/api/bridge/benchmark', {
            method: 'POST',
            body: payload,
          });
          state.benchmarkReport = (data && data.report) || data;
          state.benchmarkMode = 'benchmark';
          renderBenchmarkPanel();
          toast(
            tr(
              '8-architecture Neuro-Hippocampal benchmark completed.',
              'รันเบนช์มาร์ก 8 สถาปัตยกรรม (เทียบ HippoRAG v1/v2/v3) เสร็จสมบูรณ์'
            ),
            'success'
          );
          loadSummary({ silent: true });
          return state.benchmarkReport;
        } catch (err) {
          renderPanelError(byId('bp-benchmark-out'), err, tr('Run Benchmark', 'รันเบนช์มาร์ก'));
          return null;
        }
      },
      [byId('bp-bench-latest-btn'), byId('bp-flywheel-run-btn'), byId('bp-flywheel-ledger-btn')]
    );
  }

  async function loadLatestBenchmark(opts) {
    const silent = Boolean(opts && opts.silent);
    if (!isLiveMode()) {
      renderBenchmarkChart();
      return null;
    }
    const btn = silent ? null : byId('bp-bench-latest-btn');
    const work = async () => {
      try {
        const data = await apiJson('/api/bridge/benchmark/latest');
        if (data && data.has_report && data.report) {
          state.benchmarkReport = data.report;
          state.benchmarkMode = 'benchmark';
          renderBenchmarkPanel();
        } else {
          state.benchmarkReport = null;
          renderBenchmarkChart();
          if (!silent) {
            renderEmptyBox(
              byId('bp-benchmark-out'),
              tr('No saved benchmark report yet. Run a benchmark first.', 'ยังไม่มีรายงานเบนช์มาร์กที่บันทึกไว้ กรุณารันก่อน')
            );
          }
        }
        return data;
      } catch (err) {
        if (!silent) {
          renderPanelError(byId('bp-benchmark-out'), err, tr('Load Latest Benchmark', 'โหลดเบนช์มาร์กล่าสุด'));
        }
        return null;
      }
    };
    if (silent) return work();
    return withBusyLock('bp-bench-latest', btn, tr('Loading…', 'กำลังโหลด…'), work, [byId('bp-bench-run-btn')]);
  }

  async function runFlywheel(opts) {
    if (!guardLiveMode()) return null;
    const btn = byId('bp-flywheel-run-btn');
    return withBusyLock(
      'bp-flywheel-run',
      btn,
      tr('Running…', 'กำลังรันฟลายวีล…'),
      async () => {
        try {
          const payload = {
            dry_run: Boolean(opts && opts.dry_run),
          };
          if (opts && opts.namespace) payload.namespace = String(opts.namespace);
          const data = await apiJson('/api/bridge/flywheel/run', {
            method: 'POST',
            body: payload,
          });
          state.flywheelReport = (data && data.report) || data;
          state.benchmarkMode = 'flywheel-run';
          renderBenchmarkPanel();
          toast(tr('Flywheel cycle completed.', 'รันรอบฟลายวีลเสร็จสมบูรณ์'), 'success');
          loadSummary({ silent: true });
          return state.flywheelReport;
        } catch (err) {
          renderPanelError(byId('bp-benchmark-out'), err, tr('Run Flywheel', 'รันฟลายวีล'));
          return null;
        }
      },
      [byId('bp-bench-run-btn'), byId('bp-flywheel-ledger-btn')]
    );
  }

  async function loadFlywheelLedger(opts) {
    if (!guardLiveMode()) return null;
    const btn = byId('bp-flywheel-ledger-btn');
    return withBusyLock(
      'bp-flywheel-ledger',
      btn,
      tr('Loading…', 'กำลังโหลด…'),
      async () => {
        try {
          const qs = buildQueryString({ limit: (opts && opts.limit) || 20 });
          const data = await apiJson('/api/bridge/flywheel/ledger' + qs);
          state.flywheelLedger = Array.isArray(data && data.entries) ? data.entries : [];
          state.benchmarkMode = 'flywheel-ledger';
          renderBenchmarkPanel();
          return data;
        } catch (err) {
          renderPanelError(byId('bp-benchmark-out'), err, tr('Flywheel Ledger', 'บัญชีประวัติฟลายวีล'));
          return null;
        }
      },
      [byId('bp-flywheel-run-btn')]
    );
  }

  // --- Panel 7: Neuro-Hippocampal v5 Workbench ------------------------------

  function renderHippoHitsList(hits, emptyEn, emptyTh) {
    const list = Array.isArray(hits) ? hits : [];
    if (list.length === 0) {
      return (
        '<div class="gov-item"><div class="token-meta-row"><span>' +
        esc(tr(emptyEn, emptyTh)) +
        '</span></div></div>'
      );
    }
    return list
      .slice(0, 12)
      .map((item, idx) => {
        const h = item && typeof item === 'object' ? item : {};
        const rank = safeNum(h.rank, idx + 1);
        const title = h.doc_title || h.doc_id || h.passage_id || ('#' + rank);
        const score = safeNum(h.score, 0);
        const ppr = safeNum(h.ppr_score, 0);
        const ns = h.namespace || '';
        const preview = h.preview || '';
        return (
          '<div class="gov-item">' +
          '<div class="gov-item-head">' +
          '<strong>' +
          esc('#' + fmtInt(rank) + ' ' + title) +
          '</strong>' +
          '<div class="token-meta-row">' +
          '<span class="badge-verified">' +
          esc('score ' + fmtNum(score, 3)) +
          '</span>' +
          '<span class="badge">' +
          esc('PPR ' + fmtNum(ppr, 3)) +
          '</span>' +
          (ns ? '<span class="badge">' + esc(ns) + '</span>' : '') +
          (h.is_superseded
            ? '<span class="badge-drift">' + esc(tr('superseded', 'ถูกแทนที่แล้ว')) + '</span>'
            : '') +
          '</div></div>' +
          (preview
            ? '<div style="margin-top:4px;font-size:12px;opacity:0.9;">' + esc(preview) + '</div>'
            : '') +
          renderTagList(tr('Matched Phrases', 'วลีที่ตรงกัน'), h.matched_phrases) +
          renderTagList(tr('Matched Triples', 'ทริปเปิลที่ตรงกัน'), h.matched_triples) +
          '</div>'
        );
      })
      .join('');
  }

  function renderHippoLatentLinks(links, emptyEn, emptyTh) {
    const list = Array.isArray(links) ? links : [];
    if (list.length === 0) {
      return (
        '<div class="gov-item"><div class="token-meta-row"><span>' +
        esc(tr(emptyEn, emptyTh)) +
        '</span></div></div>'
      );
    }
    return list
      .slice(0, 15)
      .map((item) => {
        const e = item && typeof item === 'object' ? item : {};
        const left = e.surface_a || e.phrase_a || '?';
        const right = e.surface_b || e.phrase_b || '?';
        return (
          '<div class="gov-item">' +
          '<div class="gov-item-head">' +
          '<strong>' +
          esc(left + ' ↔ ' + right) +
          '</strong>' +
          '<div class="token-meta-row">' +
          '<span class="badge-verified">' +
          esc('score ' + fmtNum(safeNum(e.score, 0), 3)) +
          '</span>' +
          '<span class="badge">' +
          esc('AA ' + fmtNum(safeNum(e.adamic_adar, 0), 3)) +
          '</span>' +
          '<span class="badge">' +
          esc('RA ' + fmtNum(safeNum(e.resource_allocation, 0), 3)) +
          '</span>' +
          (e.reason ? '<span class="badge">' + esc(e.reason) + '</span>' : '') +
          '</div></div>' +
          renderTagList(tr('Witnesses', 'พยานร่วม'), e.shared_witnesses) +
          renderTagList(tr('Namespaces', 'เนมสเปซ'), e.namespaces) +
          '</div>'
        );
      })
      .join('');
  }

  function renderWave2Result(resp) {
    const d = (resp && resp.wave2) || resp || {};
    const bef = d.sufficiency_before && typeof d.sufficiency_before === 'object' ? d.sufficiency_before : {};
    const aft = d.sufficiency_after && typeof d.sufficiency_after === 'object' ? d.sufficiency_after : {};
    const trace = pickTechTrace(d);
    const triggered = Boolean(d.wave2_triggered);
    const traceExtra = renderTagList(
      tr('Wave-2 Trigger Reasons', 'เหตุผลที่เรียก Wave-2'),
      bef.trigger_reasons
    );
    return (
      '<div class="gov-item">' +
      '<div class="gov-item-head">' +
      '<strong>' +
      esc(tr('Wave-2 Inhibitory Re-Seeded PPR', 'การค้นหา Wave-2 PPR แบบยับยั้งซ้ำ')) +
      '</strong>' +
      '<div class="token-meta-row">' +
      '<span class="badge">' +
      esc(tr('Intent', 'เจตนา') + ': ' + (d.detected_intent || 'balanced')) +
      '</span>' +
      '<span class="' +
      (triggered ? 'badge-verified' : 'badge') +
      '">' +
      esc(
        triggered
          ? tr('Wave-2 Triggered', 'Wave-2 ทำงานแล้ว')
          : tr('Wave-1 Sufficient', 'Wave-1 เพียงพอแล้ว')
      ) +
      '</span>' +
      '<span class="badge">' +
      esc(tr('Elapsed', 'เวลา') + ': ' + fmtInt(safeNum(d.elapsed_ms, 0)) + ' ms') +
      '</span></div></div>' +
      '<div class="token-meta-row" style="margin-top:4px;">' +
      '<span class="badge">' +
      esc(tr('Wave-1 Hits', 'ผลลัพธ์ Wave-1') + ': ' + fmtInt(safeNum(d.wave1_hits_count, 0))) +
      '</span>' +
      '<span class="badge-verified">' +
      esc(
        tr('Coverage', 'ความครอบคลุม') +
          ': ' +
          fmtPct(safeNum(bef.facet_coverage_ratio, 0), 0) +
          ' → ' +
          fmtPct(safeNum(aft.facet_coverage_ratio, 0), 0)
      ) +
      '</span>' +
      '<span class="badge">' +
      esc(
        tr('Entropy', 'เอนโทรปี') +
          ': ' +
          fmtNum(safeNum(bef.ppr_entropy, 0), 3) +
          ' → ' +
          fmtNum(safeNum(aft.ppr_entropy, 0), 3)
      ) +
      '</span>' +
      '<span class="badge">' +
      esc(tr('Supernodes', 'ซูเปอร์โหนด') + ': ' + fmtInt(safeNum(d.supernodes_used, 0))) +
      '</span>' +
      '<span class="badge">' +
      esc(tr('Latent Bridges', 'สะพานแฝง') + ': ' + fmtInt(safeNum(d.latent_bridges_used, 0))) +
      '</span>' +
      (bef.temporal_conflict_detected || aft.temporal_conflict_detected
        ? '<span class="badge-drift">' +
          esc(tr('Temporal Conflict', 'พบความขัดแย้งตามเวลา')) +
          '</span>'
        : '') +
      '</div>' +
      renderTagList(tr('Newly Discovered', 'ค้นพบใหม่ใน Wave-2'), d.newly_discovered_passages) +
      renderTechDetails(trace, traceExtra) +
      '</div>' +
      renderHippoHitsList(
        d.hits,
        'No Wave-2 passages matched this query.',
        'ไม่พบข้อความที่ตรงกับคำค้นหาใน Wave-2'
      )
    );
  }

  function renderConductanceResult(resp) {
    const d = (resp && resp.conductance) || resp || {};
    const inner = d.response && typeof d.response === 'object' ? d.response : {};
    const prof =
      d.conductance_profile && typeof d.conductance_profile === 'object'
        ? d.conductance_profile
        : {};
    const ps =
      d.pattern_separation && typeof d.pattern_separation === 'object'
        ? d.pattern_separation
        : {};
    const hubs = Array.isArray(ps.inhibited_hubs) ? ps.inhibited_hubs : [];
    const trace = pickTechTrace(inner, d);
    const traceExtra =
      '<div class="token-meta-row" style="margin-top:6px;">' +
      '<span class="badge">' +
      esc('factual ×' + fmtNum(safeNum(prof.factual_mult, 1), 2)) +
      '</span>' +
      '<span class="badge">' +
      esc('causal ×' + fmtNum(safeNum(prof.causal_mult, 1), 2)) +
      '</span>' +
      '<span class="badge">' +
      esc('synonymy ×' + fmtNum(safeNum(prof.synonymy_mult, 1), 2)) +
      '</span>' +
      '<span class="badge">' +
      esc('supernode ×' + fmtNum(safeNum(prof.supernode_mult, 1), 2)) +
      '</span>' +
      '<span class="badge">' +
      esc('latent ×' + fmtNum(safeNum(prof.latent_bridge_mult, 1), 2)) +
      '</span></div>' +
      renderTagList(tr('Intent Cues', 'สัญญาณเจตนา'), d.intent_cues) +
      renderTagList(
        tr('Inhibited Hub Phrases', 'วลีฮับที่ถูกยับยั้ง'),
        hubs.map(
          (hub) =>
            String((hub && (hub.surface || hub.phrase_id)) || '?') +
            ' (deg=' +
            fmtInt(safeNum(hub && hub.degree, 0)) +
            ', ×' +
            fmtNum(safeNum(hub && hub.conductance_factor, 1), 2) +
            ')'
        )
      );

    return (
      '<div class="gov-item">' +
      '<div class="gov-item-head">' +
      '<strong>' +
      esc(
        tr(
          'Typed Bi-Temporal Conductance + Pattern Separation',
          'การนำสัญญาณตามชนิดความสัมพันธ์ + แยกแพตเทิร์น (Dentate Gyrus)'
        )
      ) +
      '</strong>' +
      '<div class="token-meta-row">' +
      '<span class="badge-verified">' +
      esc(
        tr('Intent', 'เจตนา') +
          ': ' +
          (d.detected_intent || 'balanced') +
          ' (' +
          fmtPct(safeNum(d.intent_confidence, 0), 0) +
          ')'
      ) +
      '</span>' +
      (d.as_of ? '<span class="badge">' + esc('as_of ' + d.as_of) + '</span>' : '') +
      '</div></div>' +
      '<div class="token-meta-row" style="margin-top:4px;">' +
      '<span class="badge">' +
      esc(tr('Inhibited Hubs', 'ฮับที่ถูกยับยั้ง') + ': ' + fmtInt(hubs.length)) +
      '</span>' +
      '<span class="badge">' +
      esc(
        tr('Deduplicated', 'ตัดซ้ำ') + ': ' + fmtInt(safeNum(ps.orthogonalized_duplicates, 0))
      ) +
      '</span>' +
      '<span class="badge">' +
      esc(
        tr('Superseded Attenuated', 'ลดน้ำหนักข้อมูลเก่า') +
          ': ' +
          fmtInt(safeNum(ps.superseded_edges_attenuated, 0))
      ) +
      '</span>' +
      '<span class="badge">' +
      esc(
        tr('as_of Filtered', 'กรองตามเวลา') +
          ': ' +
          fmtInt(safeNum(ps.as_of_filtered_passages, 0))
      ) +
      '</span></div>' +
      renderTechDetails(trace, traceExtra) +
      '</div>' +
      renderHippoHitsList(
        inner.hits,
        'No conductance passages matched this query.',
        'ไม่พบข้อความที่ตรงกับคำค้นหาในการนำสัญญาณ'
      )
    );
  }

  function renderPredictLinksResult(resp) {
    const d = (resp && resp.prediction) || resp || {};
    const links = Array.isArray(d.predicted_links) ? d.predicted_links : [];
    const trace = pickTechTrace(d);
    return (
      '<div class="gov-item">' +
      '<div class="gov-item-head">' +
      '<strong>' +
      esc(tr('CA3 Latent Link Prediction', 'การทำนายลิงก์แฝง CA3')) +
      '</strong>' +
      '<div class="token-meta-row">' +
      '<span class="badge">' +
      esc(tr('Target', 'เป้าหมาย') + ': ' + (d.target || tr('Global Graph', 'ทั้งกราฟ'))) +
      '</span>' +
      '<span class="badge-verified">' +
      esc(tr('Predicted', 'ลิงก์ที่ทำนาย') + ': ' + fmtInt(links.length)) +
      '</span>' +
      '<span class="badge">' +
      esc(
        tr('Candidates', 'คู่ที่ประเมิน') +
          ': ' +
          fmtInt(safeNum(d.total_candidates_evaluated, 0))
      ) +
      '</span>' +
      '<span class="badge">' +
      esc(tr('Supernodes', 'ซูเปอร์โหนด') + ': ' + fmtInt(safeNum(d.supernode_count, 0))) +
      '</span>' +
      '<span class="badge">' +
      esc(fmtInt(safeNum(d.elapsed_ms, 0)) + ' ms') +
      '</span></div></div>' +
      renderTechDetails(trace) +
      '</div>' +
      renderHippoLatentLinks(
        links,
        'No latent links predicted for this scope.',
        'ยังไม่พบลิงก์แฝงที่ทำนายได้ในขอบเขตนี้'
      )
    );
  }

  function renderPlasticityResult(resp) {
    const d = (resp && resp.plasticity) || resp || {};
    const trace = pickTechTrace(d);
    const topPot = Array.isArray(d.top_potentiated) ? d.top_potentiated : [];
    const topDep = Array.isArray(d.top_depressed) ? d.top_depressed : [];

    const renderEdgeSection = (title, edges, badgeCls) => {
      if (edges.length === 0) return '';
      return (
        '<div class="gov-item">' +
        '<div class="gov-item-head"><strong>' +
        esc(title) +
        '</strong></div>' +
        edges
          .slice(0, 10)
          .map((item) => {
            const e = item && typeof item === 'object' ? item : {};
            return (
              '<div class="token-meta-row" style="margin-top:4px;">' +
              '<span><code>' +
              esc((e.node_a || '?') + ' ↔ ' + (e.node_b || '?')) +
              '</code></span>' +
              '<span class="' +
              esc(badgeCls) +
              '">' +
              esc('×' + fmtNum(safeNum(e.multiplier, 1), 3)) +
              '</span>' +
              '<span class="badge">' +
              esc(
                'LTP ' +
                  fmtInt(safeNum(e.ltp_count, 0)) +
                  ' / LTD ' +
                  fmtInt(safeNum(e.ltd_count, 0))
              ) +
              '</span>' +
              (e.namespace ? '<span class="badge">' + esc(e.namespace) + '</span>' : '') +
              (e.last_reason ? '<span>' + esc(e.last_reason) + '</span>' : '') +
              '</div>'
            );
          })
          .join('') +
        '</div>'
      );
    };

    return (
      '<div class="gov-item">' +
      '<div class="gov-item-head">' +
      '<strong>' +
      esc(tr('Hebbian Synaptic Plasticity Stats', 'สถิติความยืดหยุ่นไซแนปส์ Hebbian')) +
      '</strong>' +
      '<div class="token-meta-row">' +
      '<span class="badge-verified">' +
      esc(
        tr('Tracked Edges', 'ขอบที่ติดตาม') + ': ' + fmtInt(safeNum(d.total_tracked_edges, 0))
      ) +
      '</span>' +
      '<span class="badge-verified">' +
      esc('LTP ' + fmtInt(safeNum(d.potentiated_edges, 0))) +
      '</span>' +
      '<span class="badge-drift">' +
      esc('LTD ' + fmtInt(safeNum(d.depressed_edges, 0))) +
      '</span>' +
      '<span class="badge">' +
      esc(tr('Neutral', 'ปกติ') + ': ' + fmtInt(safeNum(d.neutral_edges, 0))) +
      '</span></div></div>' +
      '<div class="token-meta-row" style="margin-top:4px;">' +
      '<span class="badge">' +
      esc(
        tr('Multiplier', 'ตัวคูณ') +
          ': ' +
          fmtNum(safeNum(d.mean_multiplier, 1), 3) +
          'x (' +
          fmtNum(safeNum(d.min_multiplier, 1), 2) +
          '–' +
          fmtNum(safeNum(d.max_multiplier, 1), 2) +
          'x)'
      ) +
      '</span>' +
      '<span class="badge">' +
      esc(
        tr('Events', 'เหตุการณ์') +
          ': LTP=' +
          fmtInt(safeNum(d.total_ltp_events, 0)) +
          ' · LTD=' +
          fmtInt(safeNum(d.total_ltd_events, 0)) +
          ' · Decay=' +
          fmtInt(safeNum(d.total_decay_runs, 0))
      ) +
      '</span>' +
      (d.updated_at ? '<span class="badge">' + esc(fmtDate(d.updated_at)) + '</span>' : '') +
      '</div>' +
      renderTechDetails(trace) +
      '</div>' +
      renderEdgeSection(
        tr('Top Potentiated Synapses (LTP)', 'ไซแนปส์ที่เสริมแรงสูงสุด (LTP)'),
        topPot,
        'badge-verified'
      ) +
      renderEdgeSection(
        tr('Top Depressed Synapses (LTD)', 'ไซแนปส์ที่ลดน้ำหนักสูงสุด (LTD)'),
        topDep,
        'badge-drift'
      )
    );
  }

  function renderProspectiveResult(resp) {
    const d = (resp && resp.prospective) || resp || {};
    const brief = isThai()
      ? d.anticipatory_brief_th || d.anticipatory_brief_en || ''
      : d.anticipatory_brief_en || d.anticipatory_brief_th || '';
    const trace = pickTechTrace(d);
    const traceCombined = [trace, brief].filter(Boolean).join('\n');
    const passages = Array.isArray(d.next_hop_passages) ? d.next_hop_passages : [];
    const links = Array.isArray(d.predicted_latent_links) ? d.predicted_latent_links : [];
    const decisions = Array.isArray(d.decision_warnings) ? d.decision_warnings : [];
    const workflows = Array.isArray(d.workflow_and_rule_hints) ? d.workflow_and_rule_hints : [];
    const blast = d.code_blast_hint && typeof d.code_blast_hint === 'object' ? d.code_blast_hint : null;

    let html =
      '<div class="gov-item">' +
      '<div class="gov-item-head">' +
      '<strong>' +
      esc(tr('Prospective Next-Hop Context Prefetch', 'ดึงบริบทล่วงหน้าแบบคาดการณ์ (Prospective)')) +
      '</strong>' +
      '<div class="token-meta-row">' +
      '<span class="badge">' +
      esc(tr('Intent', 'เจตนา') + ': ' + (d.detected_intent || 'balanced')) +
      '</span>' +
      '<span class="' +
      (d.wave2_triggered ? 'badge-verified' : 'badge') +
      '">' +
      esc(
        d.wave2_triggered
          ? tr('Wave-2 Triggered', 'Wave-2 ทำงานแล้ว')
          : tr('Wave-1 Sufficient', 'Wave-1 เพียงพอแล้ว')
      ) +
      '</span>' +
      (d.active_file
        ? '<span class="badge">' + esc(tr('File', 'ไฟล์') + ': ' + d.active_file) + '</span>'
        : '') +
      '<span class="badge">' +
      esc(fmtInt(safeNum(d.elapsed_ms, 0)) + ' ms') +
      '</span></div></div>' +
      '<div class="token-meta-row" style="margin-top:4px;">' +
      '<span class="badge-verified">' +
      esc(tr('Next-Hop Passages', 'ข้อความถัดไป') + ': ' + fmtInt(passages.length)) +
      '</span>' +
      '<span class="badge">' +
      esc(tr('Latent Links', 'ลิงก์แฝง') + ': ' + fmtInt(links.length)) +
      '</span>' +
      '<span class="badge">' +
      esc(tr('Decision Warnings', 'คำเตือนการตัดสินใจ') + ': ' + fmtInt(decisions.length)) +
      '</span>' +
      '<span class="badge">' +
      esc(tr('Workflow Hints', 'คำแนะนำเวิร์กโฟลว์') + ': ' + fmtInt(workflows.length)) +
      '</span></div>' +
      renderTechDetails(traceCombined) +
      '</div>';

    if (blast) {
      html +=
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        esc(tr('Code Blast Hint', 'ขอบเขตผลกระทบโค้ด') + ': ' + (blast.target || '—')) +
        '</strong>' +
        (blast.omitted_for_scope
          ? '<span class="badge-drift">' +
            esc(tr('Omitted for scoped token', 'ซ่อนตามสิทธิ์ขอบเขต')) +
            '</span>'
          : '') +
        '</div>' +
        renderTagList(tr('Direct Dependents', 'ผู้พึ่งพาตรง'), blast.direct_dependents) +
        renderTagList(tr('Transitive Dependents', 'ผู้พึ่งพาต่อเนื่อง'), blast.transitive_dependents) +
        renderTagList(tr('Recommended Tests', 'เทสต์ที่แนะนำ'), blast.recommended_tests) +
        '</div>';
    }

    if (decisions.length > 0) {
      html +=
        '<div class="gov-item">' +
        '<div class="gov-item-head"><strong>' +
        esc(tr('Decision Warnings', 'คำเตือนการตัดสินใจในอดีต')) +
        '</strong></div>' +
        decisions
          .slice(0, 6)
          .map((item) => {
            const w = item && typeof item === 'object' ? item : {};
            return (
              '<div style="margin-top:6px;">' +
              '<div class="token-meta-row"><strong>' +
              esc(w.title || 'Decision') +
              '</strong> ' +
              statusBadgeHtml(w.status || 'active') +
              '</div>' +
              (w.summary ? '<div style="font-size:12px;opacity:0.9;">' + esc(w.summary) + '</div>' : '') +
              renderTagList(tr('Rejected Alternatives', 'ทางเลือกที่ปฏิเสธ'), w.rejected_alternatives) +
              renderTagList(tr('Related Files', 'ไฟล์ที่เกี่ยวข้อง'), w.related_files) +
              '</div>'
            );
          })
          .join('') +
        '</div>';
    }

    if (workflows.length > 0) {
      html +=
        '<div class="gov-item">' +
        '<div class="gov-item-head"><strong>' +
        esc(tr('Workflow & Standing Rule Hints', 'คำแนะนำเวิร์กโฟลว์และกฎประจำ')) +
        '</strong></div>' +
        workflows
          .slice(0, 6)
          .map((item) => {
            const wf = item && typeof item === 'object' ? item : {};
            return (
              '<div style="margin-top:6px;">' +
              '<div class="token-meta-row"><span class="badge">' +
              esc(wf.source_kind || 'rule') +
              '</span><strong>' +
              esc(wf.title || '') +
              '</strong>' +
              (wf.namespace ? '<span class="badge">' + esc(wf.namespace) + '</span>' : '') +
              '</div>' +
              (wf.detail ? '<div style="font-size:12px;opacity:0.9;">' + esc(wf.detail) + '</div>' : '') +
              '</div>'
            );
          })
          .join('') +
        '</div>';
    }

    if (links.length > 0) {
      html += renderHippoLatentLinks(
        links,
        'No latent links predicted.',
        'ไม่พบลิงก์แฝงที่ทำนายได้'
      );
    }

    html += renderHippoHitsList(
      passages,
      'No prospective next-hop passages found.',
      'ไม่พบข้อความถัดไปที่คาดการณ์ไว้'
    );

    return html;
  }

  function renderHippoV5Panel() {
    const out = byId('bp-hippo-out');
    if (!out) return;

    if (state.hippoMode === 'wave2' && state.hippoWave2Resp) {
      out.innerHTML = renderWave2Result(state.hippoWave2Resp);
      return;
    }

    if (state.hippoMode === 'conductance' && state.hippoConductanceResp) {
      out.innerHTML = renderConductanceResult(state.hippoConductanceResp);
      return;
    }

    if (state.hippoMode === 'predict-links' && state.hippoPredictResp) {
      out.innerHTML = renderPredictLinksResult(state.hippoPredictResp);
      return;
    }

    if (state.hippoMode === 'plasticity' && state.hippoPlasticityResp) {
      out.innerHTML = renderPlasticityResult(state.hippoPlasticityResp);
      return;
    }

    if (state.hippoMode === 'prospective' && state.hippoProspectiveResp) {
      out.innerHTML = renderProspectiveResult(state.hippoProspectiveResp);
    }
  }

  function hippoPeerButtons() {
    return [
      byId('bp-hippo-wave2-btn'),
      byId('bp-hippo-conductance-btn'),
      byId('bp-hippo-predict-btn'),
      byId('bp-hippo-plasticity-btn'),
      byId('bp-hippo-prospective-btn'),
    ];
  }

  function readHippoIntentOverride(opts) {
    const raw =
      opts && opts.intent_override !== undefined
        ? String(opts.intent_override || '').trim()
        : readInput('bp-hippo-intent-select');
    if (!raw || raw.toLowerCase() === 'auto') return null;
    return raw;
  }

  function readHippoAsOf(opts) {
    const raw =
      opts && opts.as_of !== undefined
        ? String(opts.as_of || '').trim()
        : readInput('bp-hippo-asof-input');
    return raw || null;
  }

  async function runHippoWave2(opts) {
    if (!guardLiveMode()) return null;
    const query = (
      opts && opts.query != null ? String(opts.query) : readInput('bp-hippo-query-input')
    ).trim();
    if (!query) {
      toast(tr('Enter a Neuro-Hippocampal query first.', 'กรุณากรอกคำค้นหาสำหรับฮิปโปแคมปัส v5 ก่อน'), 'warn');
      const el = byId('bp-hippo-query-input');
      if (el) el.focus();
      return null;
    }
    const btn = byId('bp-hippo-wave2-btn');
    return withBusyLock(
      'bp-hippo-wave2',
      btn,
      tr('Running Wave-2…', 'กำลังรัน Wave-2…'),
      async () => {
        try {
          const payload = {
            query,
            intent_override: readHippoIntentOverride(opts),
            as_of: readHippoAsOf(opts),
            top_k: safeNum(opts && opts.top_k, 6),
          };
          const data = await apiJson('/api/graph/hippo/wave2', {
            method: 'POST',
            body: payload,
          });
          state.hippoWave2Resp = data;
          state.hippoMode = 'wave2';
          renderHippoV5Panel();
          return data;
        } catch (err) {
          renderPanelError(
            byId('bp-hippo-out'),
            err,
            tr('Wave-2 Inhibitory PPR', 'Wave-2 PPR แบบยับยั้งซ้ำ')
          );
          return null;
        }
      },
      hippoPeerButtons()
    );
  }

  async function runHippoConductance(opts) {
    if (!guardLiveMode()) return null;
    const query = (
      opts && opts.query != null ? String(opts.query) : readInput('bp-hippo-query-input')
    ).trim();
    if (!query) {
      toast(tr('Enter a query for conductance PPR first.', 'กรุณากรอกคำค้นหาสำหรับการนำสัญญาณ PPR ก่อน'), 'warn');
      const el = byId('bp-hippo-query-input');
      if (el) el.focus();
      return null;
    }
    const btn = byId('bp-hippo-conductance-btn');
    return withBusyLock(
      'bp-hippo-conductance',
      btn,
      tr('Running Conductance…', 'กำลังคำนวณการนำสัญญาณ…'),
      async () => {
        try {
          const intentOverride = readHippoIntentOverride(opts);
          const payload = {
            query,
            intent_override: intentOverride,
            intent: intentOverride,
            as_of: readHippoAsOf(opts),
            top_k: safeNum(opts && opts.top_k, 6),
          };
          const data = await apiJson('/api/graph/hippo/conductance', {
            method: 'POST',
            body: payload,
          });
          state.hippoConductanceResp = data;
          state.hippoMode = 'conductance';
          renderHippoV5Panel();
          return data;
        } catch (err) {
          renderPanelError(
            byId('bp-hippo-out'),
            err,
            tr('Typed Conductance PPR', 'การนำสัญญาณตามชนิดความสัมพันธ์')
          );
          return null;
        }
      },
      hippoPeerButtons()
    );
  }

  async function runHippoPredictLinks(opts) {
    if (!guardLiveMode()) return null;
    const targetRaw =
      opts && opts.target !== undefined
        ? String(opts.target || '').trim()
        : readInput('bp-hippo-query-input') || readInput('bp-hippo-file-input');
    const btn = byId('bp-hippo-predict-btn');
    return withBusyLock(
      'bp-hippo-predict',
      btn,
      tr('Predicting Links…', 'กำลังทำนายลิงก์แฝง…'),
      async () => {
        try {
          const payload = {
            target: targetRaw || null,
            top_k: safeNum(opts && opts.top_k, 12),
          };
          const data = await apiJson('/api/graph/hippo/predict-links', {
            method: 'POST',
            body: payload,
          });
          state.hippoPredictResp = data;
          state.hippoMode = 'predict-links';
          renderHippoV5Panel();
          return data;
        } catch (err) {
          renderPanelError(
            byId('bp-hippo-out'),
            err,
            tr('CA3 Link Prediction', 'ทำนายลิงก์แฝง CA3')
          );
          return null;
        }
      },
      hippoPeerButtons()
    );
  }

  async function loadHippoPlasticity() {
    if (!guardLiveMode()) return null;
    const btn = byId('bp-hippo-plasticity-btn');
    return withBusyLock(
      'bp-hippo-plasticity',
      btn,
      tr('Loading Plasticity…', 'กำลังโหลดความยืดหยุ่นไซแนปส์…'),
      async () => {
        try {
          const data = await apiJson('/api/graph/hippo/plasticity');
          state.hippoPlasticityResp = data;
          state.hippoMode = 'plasticity';
          renderHippoV5Panel();
          return data;
        } catch (err) {
          renderPanelError(
            byId('bp-hippo-out'),
            err,
            tr('Synaptic Plasticity Stats', 'สถิติความยืดหยุ่นไซแนปส์')
          );
          return null;
        }
      },
      hippoPeerButtons()
    );
  }

  async function runHippoProspective(opts) {
    if (!guardLiveMode()) return null;
    const query = (
      opts && opts.query != null ? String(opts.query) : readInput('bp-hippo-query-input')
    ).trim();
    if (!query) {
      toast(
        tr('Enter a query for prospective next-hop prefetch first.', 'กรุณากรอกคำค้นหาสำหรับดึงบริบทล่วงหน้าก่อน'),
        'warn'
      );
      const el = byId('bp-hippo-query-input');
      if (el) el.focus();
      return null;
    }
    const activeFile = (
      opts && opts.active_file !== undefined
        ? String(opts.active_file || '')
        : readInput('bp-hippo-file-input')
    ).trim();
    const btn = byId('bp-hippo-prospective-btn');
    return withBusyLock(
      'bp-hippo-prospective',
      btn,
      tr('Prefetching…', 'กำลังดึงบริบทล่วงหน้า…'),
      async () => {
        try {
          const payload = {
            query,
            active_file: activeFile || null,
            as_of: readHippoAsOf(opts),
            top_k: safeNum(opts && opts.top_k, 6),
          };
          const data = await apiJson('/api/rag/prospective', {
            method: 'POST',
            body: payload,
          });
          state.hippoProspectiveResp = data;
          state.hippoMode = 'prospective';
          renderHippoV5Panel();
          return data;
        } catch (err) {
          renderPanelError(
            byId('bp-hippo-out'),
            err,
            tr('Prospective Prefetch', 'ดึงบริบทล่วงหน้าแบบคาดการณ์')
          );
          return null;
        }
      },
      hippoPeerButtons()
    );
  }

  // --- Wiring & Lifecycle ---------------------------------------------------

  function bindClick(id, handler) {
    const el = byId(id);
    if (el) el.addEventListener('click', handler);
  }

  function bindEnter(id, handler) {
    const el = byId(id);
    if (!el) return;
    el.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' && !ev.shiftKey) {
        ev.preventDefault();
        handler();
      }
    });
  }

  function rerenderAll() {
    renderSummaryBar();
    renderBitemporalPanel();
    renderBlackboardPanel();
    renderConsolidationPanel();
    renderAgenticPanel();
    renderCodeImpactPanel();
    renderBenchmarkPanel();
    renderHippoV5Panel();
  }

  function wireDomEvents() {
    bindClick('bp-refresh-all-btn', () => {
      refresh();
    });

    // Panel 1: Bi-Temporal
    bindClick('bp-time-travel-btn', () => runTimeTravel());
    bindClick('bp-bitemporal-audit-btn', () => loadBitemporal());
    bindClick('bp-belief-diff-btn', () => loadBeliefDiff());
    bindEnter('bp-time-travel-query', () => runTimeTravel());
    bindEnter('bp-as-of-input', () => runTimeTravel());

    // Panel 2: Blackboard & Watcher
    bindClick('bp-bb-post-btn', () => postBlackboard());
    bindClick('bp-watch-sync-btn', () => syncWatcher());
    bindEnter('bp-bb-topic', () => postBlackboard());

    const bbOut = byId('bp-blackboard-out');
    if (bbOut) {
      bbOut.addEventListener('click', (ev) => {
        const target = ev.target && ev.target.closest ? ev.target.closest('[data-bp-resolve-id]') : null;
        if (!target) return;
        const entryId = target.getAttribute('data-bp-resolve-id');
        if (entryId) resolveBlackboard(entryId);
      });
    }

    // Panel 3: Consolidation & Skills
    bindClick('bp-consolidate-dry-btn', () => runConsolidation(false));
    bindClick('bp-consolidate-run-btn', () => runConsolidation(true));
    bindClick('bp-skills-load-btn', () => loadSkills());
    bindClick('bp-workflows-btn', () => loadWorkflows());
    bindClick('bp-gaps-btn', () => loadKnowledgeGaps());

    // Panel 4: Agentic Multi-Hop & RAPTOR
    bindClick('bp-agentic-run-btn', () => runAgentic());
    bindClick('bp-raptor-build-btn', () => buildRaptor());
    bindClick('bp-raptor-query-btn', () => queryRaptor());
    bindClick('bp-verify-answer-btn', () => verifyAnswer());
    bindEnter('bp-agentic-query', () => runAgentic());

    // Panel 5: Code Impact & Decision Lineage
    bindClick('bp-code-build-btn', () => buildCodeImpact());
    bindClick('bp-code-blast-btn', () => runBlastRadius());
    bindClick('bp-code-hotspots-btn', () => loadCodeHotspots());
    bindClick('bp-explain-why-btn', () => explainWhy());
    bindClick('bp-decisions-btn', () => loadDecisions());
    bindEnter('bp-code-target', () => runBlastRadius());

    // Panel 6: Benchmark & Flywheel
    bindClick('bp-bench-run-btn', () => runBenchmark());
    bindClick('bp-bench-latest-btn', () => loadLatestBenchmark());
    bindClick('bp-flywheel-run-btn', () => runFlywheel());
    bindClick('bp-flywheel-ledger-btn', () => loadFlywheelLedger());

    // Panel 7: Neuro-Hippocampal v5 Workbench
    bindClick('bp-hippo-wave2-btn', () => runHippoWave2());
    bindClick('bp-hippo-conductance-btn', () => runHippoConductance());
    bindClick('bp-hippo-predict-btn', () => runHippoPredictLinks());
    bindClick('bp-hippo-plasticity-btn', () => loadHippoPlasticity());
    bindClick('bp-hippo-prospective-btn', () => runHippoProspective());
    bindEnter('bp-hippo-query-input', () => runHippoWave2());
    bindEnter('bp-hippo-file-input', () => runHippoProspective());
    bindEnter('bp-hippo-asof-input', () => runHippoWave2());

    // Tab, live-mode & language listeners
    if (typeof PF.onTab === 'function') {
      PF.onTab('tab-beyond-paper', () => {
        if (isLiveMode()) refresh();
      });
      PF.onTab('tab-brain', () => {
        if (isLiveMode() && !state.summary) refresh();
      });
    }

    const handleLiveChange = () => {
      if (isLiveMode()) {
        refresh();
      } else {
        rerenderAll();
      }
    };
    global.addEventListener('pf:livemode', handleLiveChange);
    global.addEventListener('pf:livechange', handleLiveChange);

    const handleLangChange = () => {
      rerenderAll();
    };
    global.addEventListener('pf:langchange', handleLangChange);
    document.addEventListener('pf:langchange', handleLangChange);
  }

  function refresh() {
    if (!isLiveMode()) {
      rerenderAll();
      return Promise.resolve();
    }
    const btn = byId('bp-refresh-all-btn');
    return withBusyLock(
      'bp-refresh-all',
      btn,
      tKey('bp_refreshing', 'Refreshing…', 'กำลังรีเฟรช…'),
      () =>
        Promise.allSettled([
          loadSummary({ silent: false }),
          loadBlackboard({ silent: true }),
          loadLatestBenchmark({ silent: true }),
        ])
    );
  }

  function init() {
    if (state.initialized) return;
    state.initialized = true;

    wireDomEvents();
    const bpTab = byId('tab-beyond-paper');
    const brainTab = byId('tab-brain');
    const isActive =
      (bpTab && bpTab.classList.contains('active')) ||
      (brainTab && brainTab.classList.contains('active'));

    if (isLiveMode() && (isActive || byId('bp-summary-bar'))) {
      refresh();
    } else {
      rerenderAll();
    }
  }

  async function exportSyncBundle(opts) {
    const body = opts && typeof opts === 'object' ? opts : {};
    return apiJson('/api/brain/sync-bundle/export', {
      method: 'POST',
      body,
    });
  }

  async function runBudgetPack(opts) {
    const body = opts && typeof opts === 'object' ? opts : {};
    return apiJson('/api/rag/budget-pack', {
      method: 'POST',
      body,
    });
  }

  PF.beyondPaper = {
    init,
    refresh,
    runTimeTravel,
    loadBitemporal,
    loadBeliefDiff,
    loadBlackboard,
    postBlackboard,
    resolveBlackboard,
    syncWatcher,
    runConsolidation,
    loadSkills,
    loadWorkflows,
    loadKnowledgeGaps,
    runAgentic,
    buildRaptor,
    queryRaptor,
    verifyAnswer,
    buildCodeImpact,
    runBlastRadius,
    loadCodeHotspots,
    recommendTests,
    traceCodeCallChain,
    explainWhy,
    loadDecisions,
    runBenchmark,
    loadLatestBenchmark,
    runFlywheel,
    loadFlywheelLedger,
    runHippoWave2,
    runHippoConductance,
    runHippoPredictLinks,
    loadHippoPlasticity,
    runHippoProspective,
    exportSyncBundle,
    runBudgetPack,
  };

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', init);
    } else {
      init();
    }
  }
})(typeof window !== 'undefined' ? window : globalThis);
