/* PanyaForge Studio — Brain Governance, Self-Learning, Quote Audit, Exclusions, Scoped Tokens, Markdown Vault Sync & Corpus License Gate */
(function (global) {
  'use strict';

  const PF = (global.PF = global.PF || {});

  // --- Module State ---------------------------------------------------------

  const state = {
    initialized: false,
    inFlight: new Set(),
    // Card 7: Brain Governance
    startBriefing: null,
    compactSystemPrompt: '',
    learnReport: null,
    learnWasCommit: false,
    drafts: [],
    draftsLoaded: false,
    draftsSeq: 0,
    quoteAudit: null,
    excludedFolders: [],
    excludedLoaded: false,
    excludedSeq: 0,
    lastPurgeReport: null,
    tokens: [],
    activeTokensCount: 0,
    tokensLoaded: false,
    tokensSeq: 0,
    lastCreatedToken: null,
    lastNoseKnows: null, // { mode: 'ingest' | 'export', report }
    // Card 8: Corpus Governance
    corpusOverview: null,
    corpusOverviewSeq: 0,
    corpusCatalog: null,
    corpusCatalogSeq: 0,
    licenseDecision: null,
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
          'Live server required. Start `panyaforge serve` to use Governance controls.',
          'ต้องเชื่อมต่อเซิร์ฟเวอร์แบบสด กรุณารัน `panyaforge serve` เพื่อใช้งานแผงควบคุมธรรมาภิบาล'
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

  function fmtInt(n) {
    const num = Number(n);
    if (!Number.isFinite(num)) return '0';
    if (typeof PF.fmtInt === 'function') return PF.fmtInt(num);
    return Math.round(num).toLocaleString();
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

  function safeHttpUrl(url) {
    const raw = String(url == null ? '' : url).trim();
    if (!raw) return '';
    return /^https?:\/\/[^\s"'<>]+$/i.test(raw) ? raw : '';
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

  async function apiJson(url, opts) {
    if (typeof PF.apiJson === 'function') return PF.apiJson(url, opts);
    if (typeof PF.api === 'function') return PF.api(url, opts);
    const init = Object.assign({ method: 'GET' }, opts || {});
    const headers = Object.assign({ Accept: 'application/json' }, init.headers || {});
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

    const res = await fetch(url, init);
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
      toast(tr('Copy failed: ', 'คัดลอกไม่สำเร็จ: ') + errMsg(err), 'error');
      return false;
    }
  }

  function currentOriginBaseUrl() {
    try {
      const origin = global.location && global.location.origin;
      if (origin && /^https?:\/\//i.test(origin)) return origin;
    } catch (_err) {
      // Ignore restricted location access.
    }
    return undefined;
  }

  function renderPanelError(panel, message) {
    if (!panel) return;
    panel.innerHTML =
      '<div class="gov-item">' +
      '<div class="gov-item-head">' +
      '<span class="badge-quarantined">' + esc(tr('ERROR', 'ข้อผิดพลาด')) + '</span>' +
      '<span>' + esc(message) + '</span>' +
      '</div></div>';
  }

  function quoteVerificationBadgeHtml(quoteVerified) {
    if (quoteVerified === true) {
      return '<span class="badge-verified">[VERIFIED]</span>';
    }
    if (quoteVerified === false) {
      return '<span class="badge-drift">[DRIFT]</span>';
    }
    return '';
  }

  // --- 1. Session-Start Briefing (`POST /api/brain/start`) ------------------

  function collectDriftWarnings(briefing) {
    const warnings = [];
    if (!briefing || typeof briefing !== 'object') return warnings;
    if (Array.isArray(briefing.drift_warnings)) {
      for (let i = 0; i < briefing.drift_warnings.length; i += 1) {
        const w = briefing.drift_warnings[i];
        if (w) warnings.push(String(w));
      }
    }
    const seenIds = new Set();
    const inspectItem = (item) => {
      if (!item || typeof item !== 'object') return;
      if (item.quote_verified !== false) return;
      const key = item.id || item.title || item.content || '';
      if (seenIds.has(key)) return;
      seenIds.add(key);
      const label = item.title || item.id || tr('Unnamed rule', 'กฎไม่ระบุชื่อ');
      warnings.push(
        tr(
          'Quote drift detected on "' + label + '" — verify source before citing.',
          'พบข้อความอ้างอิงคลาดเคลื่อนใน "' + label + '" — กรุณาตรวจสอบต้นฉบับก่อนอ้างอิง'
        )
      );
    };
    if (Array.isArray(briefing.standing_rules)) briefing.standing_rules.forEach(inspectItem);
    if (briefing.top_lesson) inspectItem(briefing.top_lesson);
    if (Array.isArray(briefing.recent_bug_fixes)) briefing.recent_bug_fixes.forEach(inspectItem);
    return warnings;
  }

  function buildFallbackCompactPrompt(briefing) {
    if (!briefing || typeof briefing !== 'object') return '';
    const lines = [];
    lines.push('PANYAFORGE SECOND BRAIN BRIEFING (scope: ' + (briefing.scope || 'default') + ')');
    const drifts = collectDriftWarnings(briefing);
    if (drifts.length > 0) {
      lines.push('WARNING (quote drift): ' + drifts.length + ' unverified item(s) — verify before citing.');
    }
    if (briefing.top_lesson) {
      const l = briefing.top_lesson;
      const tag = l.quote_verified === false ? ' [DRIFT]' : l.quote_verified === true ? ' [VERIFIED]' : '';
      lines.push('LESSON' + tag + ': ' + (l.title || '') + (l.content ? ' — ' + l.content : ''));
    }
    const rules = Array.isArray(briefing.standing_rules) ? briefing.standing_rules : [];
    for (let i = 0; i < rules.length; i += 1) {
      const r = rules[i];
      const tag = r.quote_verified === false ? ' [DRIFT]' : r.quote_verified === true ? ' [VERIFIED]' : '';
      lines.push('RULE' + tag + ': ' + (r.title || '') + (r.content ? ' — ' + r.content : ''));
    }
    const fixes = Array.isArray(briefing.recent_bug_fixes) ? briefing.recent_bug_fixes : [];
    for (let i = 0; i < fixes.length; i += 1) {
      const f = fixes[i];
      lines.push('FIX: ' + (f.title || '') + (f.content ? ' — ' + f.content : ''));
    }
    return lines.join('\n');
  }

  function renderStandingRuleCard(item, roleBadge) {
    if (!item || typeof item !== 'object') return '';
    const title = item.title || item.id || tr('Untitled', 'ไม่มีชื่อ');
    const ns = item.namespace || 'default';
    const content = item.content || '';
    const quote = item.quote || '';
    const source = item.source || '';
    const qBadge = quoteVerificationBadgeHtml(item.quote_verified);
    const pinBadge = item.pinned
      ? '<span class="badge">' + esc(tr('Pinned', 'ปักหมุด')) + '</span>'
      : '';
    const rBadge = roleBadge ? '<span class="badge">' + esc(roleBadge) + '</span>' : '';

    return (
      '<div class="gov-item">' +
      '<div class="gov-item-head">' +
      '<strong>' + esc(title) + '</strong>' +
      '<div class="token-meta-row">' +
      rBadge +
      '<span class="badge">' + esc(ns) + '</span>' +
      pinBadge +
      qBadge +
      '</div>' +
      '</div>' +
      (content ? '<div>' + esc(content) + '</div>' : '') +
      (quote ? '<blockquote class="gov-quote">' + esc(quote) + '</blockquote>' : '') +
      (source
        ? '<div class="token-meta-row"><span>' +
          esc(tr('Source:', 'แหล่งที่มา:')) +
          ' <code>' +
          esc(source) +
          '</code></span></div>'
        : '') +
      '</div>'
    );
  }

  function renderBrainStartBriefing() {
    const panel = byId('brain-gov-start-panel');
    if (!panel) return;
    const data = state.startBriefing;
    if (!data) {
      panel.innerHTML = '';
      return;
    }

    const scope = data.scope || 'default';
    const rules = Array.isArray(data.standing_rules) ? data.standing_rules : [];
    const lesson = data.top_lesson || null;
    const fixes = Array.isArray(data.recent_bug_fixes) ? data.recent_bug_fixes : [];
    const pendingDrafts = Number(data.pending_drafts_count || 0);
    const conflicts = Number(data.conflicts_count || 0);
    const driftWarnings = collectDriftWarnings(data);

    let html = '<div class="gov-list">';

    // Summary header bar
    html +=
      '<div class="gov-item">' +
      '<div class="gov-item-head">' +
      '<strong>' + esc(tr('Session Briefing', 'สรุปเริ่มต้นเซสชัน')) + '</strong>' +
      '<div class="token-meta-row">' +
      '<span class="badge">' + esc(tr('Scope: ', 'ขอบเขต: ') + scope) + '</span>' +
      '<span class="badge">' + esc(tr('Rules: ', 'กฎ: ') + fmtInt(rules.length)) + '</span>' +
      '<span class="badge">' + esc(tr('Pending Drafts: ', 'ร่างรอตรวจ: ') + fmtInt(pendingDrafts)) + '</span>' +
      (conflicts > 0
        ? '<span class="badge-drift">' + esc(tr('Conflicts: ', 'ขัดแย้ง: ') + fmtInt(conflicts)) + '</span>'
        : '') +
      (driftWarnings.length > 0
        ? '<span class="badge-drift">' + esc(tr('Drift Warnings: ', 'เตือนข้อความคลาดเคลื่อน: ') + fmtInt(driftWarnings.length)) + '</span>'
        : '<span class="badge-verified">' + esc(tr('No Quote Drift', 'ไม่พบข้อความคลาดเคลื่อน')) + '</span>') +
      '</div></div>';

    if (data.instructions) {
      html += '<div class="token-meta-row"><span>' + esc(data.instructions) + '</span></div>';
    }
    html += '</div>';

    // Drift warnings block
    if (driftWarnings.length > 0) {
      html +=
        '<div class="token-reveal-box">' +
        '<div class="gov-item-head">' +
        '<strong>' + esc(tr('Quote Drift Warnings', 'คำเตือนข้อความอ้างอิงคลาดเคลื่อน')) + '</strong>' +
        '<span class="badge-drift">[DRIFT]</span>' +
        '</div>' +
        '<div class="gov-list">';
      for (let i = 0; i < driftWarnings.length; i += 1) {
        html += '<div class="token-meta-row"><span>' + esc(driftWarnings[i]) + '</span></div>';
      }
      html += '</div></div>';
    }

    // Relevant Lesson
    if (lesson) {
      html +=
        '<div class="gov-item-head mt-sm"><h4>' +
        esc(tr('Relevant Lesson', 'บทเรียนที่เกี่ยวข้อง')) +
        '</h4></div>' +
        renderStandingRuleCard(lesson, tr('Lesson', 'บทเรียน'));
    }

    // Standing Rules
    html +=
      '<div class="gov-item-head mt-sm"><h4>' +
      esc(tr('Standing Rules', 'กฎประจำขอบเขต')) +
      ' (' + esc(fmtInt(rules.length)) + ')</h4></div>';
    if (rules.length === 0) {
      html +=
        '<p class="empty-state">' +
        esc(tr('No standing rules matched this scope yet.', 'ยังไม่มีกฎประจำสำหรับขอบเขตนี้')) +
        '</p>';
    } else {
      for (let i = 0; i < rules.length; i += 1) {
        html += renderStandingRuleCard(rules[i], tr('Rule', 'กฎ'));
      }
    }

    // Recent Bug Fixes
    if (fixes.length > 0) {
      html +=
        '<div class="gov-item-head mt-sm"><h4>' +
        esc(tr('Recent Bug Fixes', 'การแก้บั๊กล่าสุด')) +
        ' (' + esc(fmtInt(fixes.length)) + ')</h4></div>';
      for (let i = 0; i < fixes.length; i += 1) {
        html += renderStandingRuleCard(fixes[i], tr('Bug Fix', 'แก้บั๊ก'));
      }
    }

    // Compact system prompt preview (collapsible)
    if (state.compactSystemPrompt) {
      html +=
        '<details class="packed-context-details mt-sm">' +
        '<summary>' +
        esc(tr('Compact System Prompt (600-token budget)', 'System Prompt แบบกระชับ (งบ 600 โทเคน)')) +
        '</summary>' +
        '<pre class="code-box">' + esc(state.compactSystemPrompt) + '</pre>' +
        '</details>';
    }

    html += '</div>';
    panel.innerHTML = html;
  }

  async function runBrainStartPreview() {
    if (!guardLiveMode()) return null;
    const btn = byId('btn-brain-start-preview');
    const panel = byId('brain-gov-start-panel');
    const taskEl = byId('brain-start-task-input');
    const scopeEl = byId('brain-start-scope-input');
    const task = taskEl ? String(taskEl.value || '').trim() : '';
    const scope = scopeEl ? String(scopeEl.value || '').trim() : '';

    return withBusyLock(
      'brain-start',
      btn,
      tr('Loading briefing…', 'กำลังโหลดสรุป…'),
      async () => {
        try {
          const body = {
            compact_prompt_tokens: 600,
            lang: isThai() ? 'th' : 'en',
          };
          if (task) body.task = task;
          if (scope) body.scope = scope;

          const data = await apiJson('/api/brain/start', {
            method: 'POST',
            body,
          });
          state.startBriefing = data || null;
          state.compactSystemPrompt =
            (data && typeof data.compact_system_prompt === 'string' && data.compact_system_prompt) ||
            (data && typeof data.rendered_markdown === 'string' && data.rendered_markdown) ||
            buildFallbackCompactPrompt(data);
          renderBrainStartBriefing();
          toast(tr('Session briefing loaded.', 'โหลดสรุปเริ่มต้นเซสชันแล้ว'), 'success');
          return data;
        } catch (err) {
          renderPanelError(panel, errMsg(err));
          toast(tr('Briefing failed: ', 'โหลดสรุปไม่สำเร็จ: ') + errMsg(err), 'error');
          return null;
        }
      }
    );
  }

  async function copyCompactSystemPrompt() {
    if (!state.compactSystemPrompt) {
      if (!isLiveMode()) {
        toast(
          tr('Preview a briefing first to generate the system prompt.', 'กรุณากดดูตัวอย่างสรุปก่อนเพื่อสร้าง System Prompt'),
          'warn'
        );
        return;
      }
      await runBrainStartPreview();
    }
    if (!state.compactSystemPrompt) return;
    await copyToClipboard(
      state.compactSystemPrompt,
      tr('Compact system prompt copied.', 'คัดลอก System Prompt แบบกระชับแล้ว')
    );
  }

  // --- 2. Self-Learning Scan (`POST /api/brain/learn`) & Drafts -------------

  function renderLearnStatus() {
    const panel = byId('brain-learn-status');
    if (!panel) return;
    const report = state.learnReport;
    if (!report) {
      panel.innerHTML = '';
      return;
    }

    const modeBadge = state.learnWasCommit
      ? '<span class="badge-verified">' + esc(tr('COMMITTED', 'บันทึกเป็นร่างแล้ว')) + '</span>'
      : '<span class="badge-free">' + esc(tr('DRY RUN', 'สแกนจำลอง')) + '</span>';

    const total = Number(report.total_candidates || 0);
    const created = Number(report.new_drafts_created || 0);
    const pending = Number(report.pending_drafts_total || 0);
    const skipped = Number(report.skipped_already_seen || 0);
    const preview = Array.isArray(report.candidates_preview) ? report.candidates_preview : [];

    let html =
      '<div class="gov-item">' +
      '<div class="gov-item-head">' +
      '<strong>' + esc(tr('Self-Learning Scan Result', 'ผลสแกนการเรียนรู้จากเซสชัน')) + '</strong>' +
      modeBadge +
      '</div>' +
      '<div class="token-meta-row">' +
      '<span>' + esc(tr('Candidates:', 'ผู้สมัคร:')) + ' <strong>' + esc(fmtInt(total)) + '</strong></span>' +
      '<span>' + esc(tr('New Drafts:', 'ร่างใหม่:')) + ' <strong>' + esc(fmtInt(created)) + '</strong></span>' +
      '<span>' + esc(tr('Pending Total:', 'ร่างรอตรวจทั้งหมด:')) + ' <strong>' + esc(fmtInt(pending)) + '</strong></span>' +
      '<span>' + esc(tr('Already Seen:', 'เคยสแกนแล้ว:')) + ' <strong>' + esc(fmtInt(skipped)) + '</strong></span>' +
      '</div>';

    if (preview.length > 0) {
      html += '<div class="gov-list mt-sm">';
      const maxPreview = Math.min(preview.length, 5);
      for (let i = 0; i < maxPreview; i += 1) {
        const c = preview[i] || {};
        html +=
          '<div class="gov-quote">' +
          '<div class="token-meta-row">' +
          '<span class="badge">' + esc(c.scope || 'default') + '</span>' +
          (c.source ? '<span>' + esc(c.source) + '</span>' : '') +
          '</div>' +
          '<div>' + esc(c.said || '') + '</div>' +
          '</div>';
      }
      html += '</div>';
    }

    html += '</div>';
    panel.innerHTML = html;
  }

  async function runBrainLearn(commit) {
    if (!guardLiveMode()) return null;
    const scanBtn = byId('btn-brain-learn-scan');
    const commitBtn = byId('btn-brain-learn-commit');
    const activeBtn = commit ? commitBtn : scanBtn;
    const panel = byId('brain-learn-status');

    return withBusyLock(
      'brain-learn',
      activeBtn,
      commit ? tr('Queueing drafts…', 'กำลังสร้างร่าง…') : tr('Scanning…', 'กำลังสแกน…'),
      async () => {
        try {
          const data = await apiJson('/api/brain/learn', {
            method: 'POST',
            body: { limit: 20, commit: Boolean(commit) },
          });
          state.learnReport = data || {};
          state.learnWasCommit = Boolean(commit);
          renderLearnStatus();
          toast(
            commit
              ? tr(
                  'Queued ' + fmtInt(data && data.new_drafts_created) + ' new draft(s).',
                  'สร้างร่างใหม่ ' + fmtInt(data && data.new_drafts_created) + ' รายการ'
                )
              : tr(
                  'Found ' + fmtInt(data && data.total_candidates) + ' correction candidate(s).',
                  'พบรายการแก้ไข ' + fmtInt(data && data.total_candidates) + ' รายการ'
                ),
            'success'
          );
          await loadDrafts();
          return data;
        } catch (err) {
          renderPanelError(panel, errMsg(err));
          toast(tr('Learn scan failed: ', 'สแกนไม่สำเร็จ: ') + errMsg(err), 'error');
          return null;
        }
      },
      [scanBtn, commitBtn]
    );
  }

  function renderDraftsList() {
    const container = byId('brain-drafts-list');
    if (!container) return;

    if (!isLiveMode() && !state.draftsLoaded) {
      container.innerHTML =
        '<p class="empty-state">' +
        esc(tr('Connect to live server to review pending learning drafts.', 'เชื่อมต่อเซิร์ฟเวอร์สดเพื่อตรวจสอบร่างการเรียนรู้')) +
        '</p>';
      return;
    }

    const drafts = Array.isArray(state.drafts) ? state.drafts : [];
    if (drafts.length === 0) {
      container.innerHTML =
        '<p class="empty-state">' +
        esc(tr('No pending learning drafts waiting for approval.', 'ไม่มีร่างการเรียนรู้ที่รอการอนุมัติ')) +
        '</p>';
      return;
    }

    let html = '<div class="gov-list">';
    for (let i = 0; i < drafts.length; i += 1) {
      const d = drafts[i] || {};
      const id = String(d.id || '');
      const kind = String(d.kind || 'lesson');
      const scope = String(d.scope || 'default');
      const title = d.title || id || tr('Untitled Draft', 'ร่างไม่มีชื่อ');
      const content = d.content || '';
      const quote = d.quote || '';
      const source = d.source || '';
      const createdAt = d.created_at ? fmtDate(d.created_at) : '';

      html +=
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' + esc(title) + '</strong>' +
        '<div class="token-meta-row">' +
        '<span class="badge-free">' + esc(scope) + '</span>' +
        '<span class="badge">' + esc(kind) + '</span>' +
        (source ? '<span>' + esc(source) + '</span>' : '') +
        (createdAt ? '<span>' + esc(createdAt) + '</span>' : '') +
        '</div>' +
        '</div>' +
        (content ? '<div>' + esc(content) + '</div>' : '') +
        (quote ? '<blockquote class="gov-quote">' + esc(quote) + '</blockquote>' : '') +
        '<div class="gov-actions">' +
        '<button type="button" class="btn btn-primary btn-sm" data-gov-action="approve-draft" data-draft-id="' +
        esc(id) +
        '">' +
        esc(tr('Approve', 'อนุมัติ')) +
        '</button>' +
        '<button type="button" class="btn btn-secondary btn-sm" data-gov-action="reject-draft" data-draft-id="' +
        esc(id) +
        '">' +
        esc(tr('Reject', 'ปฏิเสธ')) +
        '</button>' +
        '</div>' +
        '</div>';
    }
    html += '</div>';
    container.innerHTML = html;
  }

  async function loadDrafts() {
    if (!isLiveMode()) {
      renderDraftsList();
      return [];
    }
    const seq = ++state.draftsSeq;
    const container = byId('brain-drafts-list');
    try {
      const data = await apiJson('/api/brain/drafts', { method: 'GET' });
      if (seq !== state.draftsSeq) return state.drafts;
      state.drafts = Array.isArray(data && data.drafts) ? data.drafts : [];
      state.draftsLoaded = true;
      renderDraftsList();
      return state.drafts;
    } catch (err) {
      if (seq !== state.draftsSeq) return state.drafts;
      renderPanelError(container, errMsg(err));
      return [];
    }
  }

  async function approveDraft(id, btn) {
    if (!guardLiveMode() || !id) return;
    await withBusyLock(
      'draft-approve-' + id,
      btn,
      tr('Approving…', 'กำลังอนุมัติ…'),
      async () => {
        try {
          await apiJson(`/api/brain/drafts/${encodeURIComponent(id)}/approve`, {
            method: 'POST',
            body: {},
          });
          toast(tr('Draft approved and saved to Second Brain.', 'อนุมัติร่างและบันทึกลง Second Brain แล้ว'), 'success');
          await loadDrafts();
          if (PF.brain && typeof PF.brain.loadMemories === 'function') {
            try { PF.brain.loadMemories(); } catch (_e) {}
          }
          if (PF.brain && typeof PF.brain.loadOverview === 'function') {
            try { PF.brain.loadOverview(); } catch (_e) {}
          }
        } catch (err) {
          toast(tr('Approve failed: ', 'อนุมัติไม่สำเร็จ: ') + errMsg(err), 'error');
        }
      }
    );
  }

  async function rejectDraft(id, btn) {
    if (!guardLiveMode() || !id) return;
    await withBusyLock(
      'draft-reject-' + id,
      btn,
      tr('Rejecting…', 'กำลังปฏิเสธ…'),
      async () => {
        try {
          await apiJson(`/api/brain/drafts/${encodeURIComponent(id)}/reject`, {
            method: 'POST',
          });
          toast(tr('Draft rejected.', 'ปฏิเสธร่างแล้ว'), 'info');
          await loadDrafts();
        } catch (err) {
          toast(tr('Reject failed: ', 'ปฏิเสธไม่สำเร็จ: ') + errMsg(err), 'error');
        }
      }
    );
  }

  // --- 3. Quote Verification Audit (`GET /api/brain/quote-audit`) -----------

  function normalizeQuoteAuditRow(entry) {
    if (Array.isArray(entry) && entry.length >= 2) {
      return {
        memoryId: String(entry[0] || ''),
        result: entry[1] && typeof entry[1] === 'object' ? entry[1] : {},
      };
    }
    if (entry && typeof entry === 'object') {
      return {
        memoryId: String(entry.memory_id || entry.id || ''),
        result: entry.result && typeof entry.result === 'object' ? entry.result : entry,
      };
    }
    return { memoryId: '', result: {} };
  }

  function renderQuoteAudit() {
    const panel = byId('brain-quote-audit-panel');
    if (!panel) return;
    const summary = state.quoteAudit;
    if (!summary) {
      panel.innerHTML = '';
      return;
    }

    const total = Number(summary.total_checked || 0);
    const exact = Number(summary.verified_exact || 0);
    const normalized = Number(summary.verified_normalized || 0);
    const drifted = Number(summary.drifted_or_missing || 0);
    const rows = Array.isArray(summary.results) ? summary.results : [];

    let html =
      '<div class="gov-list">' +
      '<div class="gov-item">' +
      '<div class="gov-item-head">' +
      '<strong>' + esc(tr('Quote Verification Audit', 'ผลตรวจสอบคำอ้างอิงเทียบต้นฉบับ')) + '</strong>' +
      '<div class="token-meta-row">' +
      '<span class="badge">' + esc(tr('Checked: ', 'ตรวจแล้ว: ') + fmtInt(total)) + '</span>' +
      '<span class="badge-verified">' + esc(tr('Verified Exact: ', 'ตรงเป๊ะ: ') + fmtInt(exact)) + '</span>' +
      '<span class="badge-free">' + esc(tr('Normalized: ', 'ตรงหลังจัดรูป: ') + fmtInt(normalized)) + '</span>' +
      '<span class="' + (drifted > 0 ? 'badge-drift' : 'badge-verified') + '">' +
      esc(tr('Drifted / Missing: ', 'คลาดเคลื่อน/ไม่พบ: ') + fmtInt(drifted)) +
      '</span>' +
      '</div></div></div>';

    if (rows.length === 0) {
      html +=
        '<p class="empty-state">' +
        esc(tr('No quoted memories found to audit.', 'ไม่พบความจำที่มีคำอ้างอิงสำหรับตรวจสอบ')) +
        '</p>';
    } else {
      html +=
        '<div class="table-wrap">' +
        '<table class="data-table">' +
        '<thead><tr>' +
        '<th>' + esc(tr('Memory ID', 'รหัสความจำ')) + '</th>' +
        '<th>' + esc(tr('Status', 'สถานะ')) + '</th>' +
        '<th>' + esc(tr('Quote', 'คำอ้างอิง')) + '</th>' +
        '<th>' + esc(tr('Source / Warning', 'แหล่งอ้างอิง / คำเตือน')) + '</th>' +
        '</tr></thead><tbody>';

      for (let i = 0; i < rows.length; i += 1) {
        const pair = normalizeQuoteAuditRow(rows[i]);
        const r = pair.result;
        const verified = Boolean(r.verified);
        const kind = String(r.match_kind || (verified ? 'verified' : 'drift'));
        const badgeCls = verified
          ? kind === 'normalized'
            ? 'badge-free'
            : 'badge-verified'
          : 'badge-drift';
        const badgeText = verified
          ? kind === 'normalized'
            ? '[NORMALIZED]'
            : '[VERIFIED]'
          : '[DRIFT]';
        const detail = r.warning
          ? String(r.warning)
          : r.matched_source || r.matched_doc_id || '—';

        html +=
          '<tr>' +
          '<td><code>' + esc(pair.memoryId) + '</code></td>' +
          '<td><span class="' + badgeCls + '">' + esc(badgeText) + '</span></td>' +
          '<td>' + esc(r.quote || '') + '</td>' +
          '<td>' + esc(detail) + '</td>' +
          '</tr>';
      }

      html += '</tbody></table></div>';
    }

    html += '</div>';
    panel.innerHTML = html;
  }

  async function runQuoteAudit() {
    if (!guardLiveMode()) return null;
    const btn = byId('btn-brain-quote-audit');
    const panel = byId('brain-quote-audit-panel');

    return withBusyLock(
      'brain-quote-audit',
      btn,
      tr('Auditing quotes…', 'กำลังตรวจสอบ…'),
      async () => {
        try {
          const data = await apiJson('/api/brain/quote-audit', { method: 'GET' });
          state.quoteAudit = data || {};
          renderQuoteAudit();
          toast(
            tr(
              'Quote audit complete: ' + fmtInt(data && data.total_checked) + ' checked.',
              'ตรวจสอบคำอ้างอิงแล้ว ' + fmtInt(data && data.total_checked) + ' รายการ'
            ),
            (data && Number(data.drifted_or_missing || 0) > 0) ? 'warn' : 'success'
          );
          return data;
        } catch (err) {
          renderPanelError(panel, errMsg(err));
          toast(tr('Quote audit failed: ', 'ตรวจสอบไม่สำเร็จ: ') + errMsg(err), 'error');
          return null;
        }
      }
    );
  }

  // --- 4. Excluded Folders (`GET/POST/DELETE /api/brain/exclude`) -----------

  function renderExcludedList() {
    const container = byId('brain-exclude-list');
    if (!container) return;

    if (!isLiveMode() && !state.excludedLoaded) {
      container.innerHTML =
        '<p class="empty-state">' +
        esc(tr('Connect to live server to view excluded folders.', 'เชื่อมต่อเซิร์ฟเวอร์สดเพื่อดูโฟลเดอร์ที่ยกเว้น')) +
        '</p>';
      return;
    }

    const folders = Array.isArray(state.excludedFolders) ? state.excludedFolders : [];
    let html = '<div class="gov-list">';

    if (state.lastPurgeReport) {
      const rep = state.lastPurgeReport;
      const quoting = Array.isArray(rep.quoting_memories) ? rep.quoting_memories : [];
      html +=
        '<div class="token-reveal-box">' +
        '<div class="gov-item-head">' +
        '<strong>' + esc(tr('Deep Purge Summary', 'สรุปการล้างข้อมูลเชิงลึก')) + '</strong>' +
        '<span class="badge-verified">' + esc(tr('PURGED', 'ล้างข้อมูลแล้ว')) + '</span>' +
        '</div>' +
        '<div class="token-meta-row">' +
        '<code>' + esc(rep.folder || '') + '</code>' +
        '<span>' + esc(tr('Docs:', 'เอกสาร:')) + ' ' + esc(fmtInt(rep.docs_removed)) + '</span>' +
        '<span>' + esc(tr('Chunks:', 'ชังก์:')) + ' ' + esc(fmtInt(rep.chunks_removed)) + '</span>' +
        '<span>' + esc(tr('RAG Evicted:', 'ลบจาก RAG:')) + ' ' + esc(fmtInt(rep.rag_chunks_evicted)) + '</span>' +
        '<span>' + esc(tr('Drafts:', 'ร่าง:')) + ' ' + esc(fmtInt(rep.drafts_removed)) + '</span>' +
        '</div>' +
        (quoting.length > 0
          ? '<div class="token-meta-row"><span class="badge-drift">' +
            esc(
              tr(
                quoting.length + ' memory(ies) still quote this folder: ' + quoting.join(', '),
                'มีความจำ ' + quoting.length + ' รายการที่อ้างอิงโฟลเดอร์นี้: ' + quoting.join(', ')
              )
            ) +
            '</span></div>'
          : '') +
        '</div>';
    }

    if (folders.length === 0) {
      html +=
        '<p class="empty-state">' +
        esc(tr('No excluded folders configured.', 'ยังไม่มีโฟลเดอร์ที่ถูกยกเว้น')) +
        '</p>';
    } else {
      for (let i = 0; i < folders.length; i += 1) {
        const folder = String(folders[i] || '');
        html +=
          '<div class="gov-item">' +
          '<div class="gov-item-head">' +
          '<code>' + esc(folder) + '</code>' +
          '<div class="gov-actions">' +
          '<button type="button" class="btn btn-secondary btn-sm" data-gov-action="remove-exclude" data-exclude-path="' +
          esc(folder) +
          '">' +
          esc(tr('Remove', 'ลบออก')) +
          '</button>' +
          '</div>' +
          '</div>' +
          '</div>';
      }
    }

    html += '</div>';
    container.innerHTML = html;
  }

  async function loadExcluded() {
    if (!isLiveMode()) {
      renderExcludedList();
      return [];
    }
    const seq = ++state.excludedSeq;
    const container = byId('brain-exclude-list');
    try {
      const data = await apiJson('/api/brain/exclude', { method: 'GET' });
      if (seq !== state.excludedSeq) return state.excludedFolders;
      state.excludedFolders = Array.isArray(data && data.folders) ? data.folders : [];
      state.excludedLoaded = true;
      renderExcludedList();
      return state.excludedFolders;
    } catch (err) {
      if (seq !== state.excludedSeq) return state.excludedFolders;
      renderPanelError(container, errMsg(err));
      return [];
    }
  }

  async function addExcludedFolder(purge) {
    if (!guardLiveMode()) return;
    const input = byId('brain-exclude-input');
    const path = input ? String(input.value || '').trim() : '';
    if (!path) {
      toast(tr('Enter a folder path to exclude.', 'กรุณาระบุพาธโฟลเดอร์ที่ต้องการยกเว้น'), 'warn');
      if (input) input.focus();
      return;
    }
    const addBtn = byId('btn-brain-exclude-add');
    const purgeBtn = byId('btn-brain-exclude-purge');
    const activeBtn = purge ? purgeBtn : addBtn;

    await withBusyLock(
      'brain-exclude-add',
      activeBtn,
      purge ? tr('Purging…', 'กำลังล้างข้อมูล…') : tr('Adding…', 'กำลังเพิ่ม…'),
      async () => {
        try {
          const data = await apiJson('/api/brain/exclude', {
            method: 'POST',
            body: { path, purge: Boolean(purge) },
          });
          state.excludedFolders = Array.isArray(data && data.folders)
            ? data.folders
            : state.excludedFolders;
          state.excludedLoaded = true;
          state.lastPurgeReport = purge && data && data.report ? data.report : null;
          if (input) input.value = '';
          renderExcludedList();
          toast(
            purge
              ? tr('Folder excluded and purged from Brain & RAG.', 'ยกเว้นโฟลเดอร์และล้างข้อมูลออกจาก Brain & RAG แล้ว')
              : tr('Folder added to exclusion list.', 'เพิ่มโฟลเดอร์ในรายการยกเว้นแล้ว'),
            'success'
          );
          if (purge) {
            await loadDrafts();
            if (PF.brain && typeof PF.brain.loadOverview === 'function') {
              try { PF.brain.loadOverview(); } catch (_e) {}
            }
          }
        } catch (err) {
          toast(tr('Exclude failed: ', 'ยกเว้นไม่สำเร็จ: ') + errMsg(err), 'error');
        }
      },
      [addBtn, purgeBtn]
    );
  }

  async function removeExcludedFolder(path, btn) {
    if (!guardLiveMode() || !path) return;
    await withBusyLock(
      'brain-exclude-del-' + path,
      btn,
      tr('Removing…', 'กำลังลบ…'),
      async () => {
        try {
          const data = await apiJson(`/api/brain/exclude?path=${encodeURIComponent(path)}`, {
            method: 'DELETE',
          });
          state.excludedFolders = Array.isArray(data && data.folders)
            ? data.folders
            : state.excludedFolders.filter((f) => f !== path);
          state.excludedLoaded = true;
          renderExcludedList();
          toast(tr('Removed folder from exclusion list.', 'ลบโฟลเดอร์ออกจากรายการยกเว้นแล้ว'), 'info');
        } catch (err) {
          toast(tr('Remove exclusion failed: ', 'ลบรายการยกเว้นไม่สำเร็จ: ') + errMsg(err), 'error');
        }
      }
    );
  }

  // --- 5. Scoped Guest Tokens (`/api/brain/tokens`) -------------------------

  function renderCreatedTokenBox() {
    const box = byId('brain-token-created-box');
    if (!box) return;
    const created = state.lastCreatedToken;
    if (!created) {
      box.innerHTML = '';
      return;
    }

    const record = created.record || {};
    const plaintext = String(created.plaintext_token || '');
    const snippet = String(created.vps_snippet || '');
    const title = created.rotated_from
      ? tr('Rotated Guest Token (Shown Once)', 'หมุนเวียนโทเคนแขกสำเร็จ (แสดงครั้งเดียว)')
      : tr('New Guest Token Created (Shown Once)', 'สร้างโทเคนแขกใหม่สำเร็จ (แสดงครั้งเดียว)');
    const scopes = Array.isArray(record.scopes) ? record.scopes.join(', ') : '';
    const perm = String(record.permission || 'read_only');

    box.innerHTML =
      '<div class="token-reveal-box">' +
      '<div class="gov-item-head">' +
      '<strong>' + esc(title) + '</strong>' +
      '<div class="token-meta-row">' +
      '<span class="badge-drift">' + esc(tr('SAVE NOW — CANNOT BE RECOVERED', 'บันทึกทันที — กู้คืนไม่ได้')) + '</span>' +
      '<span class="badge">' + esc(record.label || '') + '</span>' +
      '<span class="badge">' + esc(perm) + '</span>' +
      (scopes ? '<span class="badge-free">' + esc(scopes) + '</span>' : '') +
      '</div>' +
      '</div>' +
      '<code class="token-secret-code">' + esc(plaintext) + '</code>' +
      '<div class="gov-actions">' +
      '<button type="button" class="btn btn-primary btn-sm" data-gov-action="copy-token-secret">' +
      esc(tr('Copy Token', 'คัดลอกโทเคน')) +
      '</button>' +
      (snippet
        ? '<button type="button" class="btn btn-secondary btn-sm" data-gov-action="copy-token-snippet">' +
          esc(tr('Copy VPS / Client Snippet', 'คัดลอกสคริปต์เชื่อมต่อ VPS')) +
          '</button>'
        : '') +
      '<button type="button" class="btn btn-secondary btn-sm" data-gov-action="dismiss-token-box">' +
      esc(tr('Dismiss', 'ปิด')) +
      '</button>' +
      '</div>' +
      (snippet
        ? '<details class="packed-context-details">' +
          '<summary>' + esc(tr('VPS / Remote MCP Client Snippet', 'ตัวอย่างการตั้งค่า VPS / Remote MCP')) + '</summary>' +
          '<pre class="code-box">' + esc(snippet) + '</pre>' +
          '</details>'
        : '') +
      '</div>';
  }

  function renderTokensList() {
    const container = byId('brain-tokens-list');
    if (!container) return;

    if (!isLiveMode() && !state.tokensLoaded) {
      container.innerHTML =
        '<p class="empty-state">' +
        esc(tr('Connect to live server to manage scoped bearer tokens.', 'เชื่อมต่อเซิร์ฟเวอร์สดเพื่อจัดการโทเคนแบบจำกัดสิทธิ์')) +
        '</p>';
      return;
    }

    const tokens = Array.isArray(state.tokens) ? state.tokens : [];
    if (tokens.length === 0) {
      container.innerHTML =
        '<p class="empty-state">' +
        esc(tr('No scoped guest tokens issued yet.', 'ยังไม่มีการออกโทเคนแขกแบบจำกัดสิทธิ์')) +
        '</p>';
      return;
    }

    let html =
      '<div class="token-meta-row">' +
      '<span>' +
      esc(tr('Total: ', 'ทั้งหมด: ') + fmtInt(tokens.length)) +
      ' · ' +
      esc(tr('Active: ', 'ใช้งานได้: ') + fmtInt(state.activeTokensCount)) +
      '</span>' +
      '</div>' +
      '<div class="table-wrap mt-sm">' +
      '<table class="data-table">' +
      '<thead><tr>' +
      '<th>' + esc(tr('Label', 'ป้ายชื่อ')) + '</th>' +
      '<th>' + esc(tr('Prefix', 'คำนำหน้า')) + '</th>' +
      '<th>' + esc(tr('Scopes', 'ขอบเขต')) + '</th>' +
      '<th>' + esc(tr('Access', 'สิทธิ์')) + '</th>' +
      '<th>' + esc(tr('Status', 'สถานะ')) + '</th>' +
      '<th>' + esc(tr('Expires', 'หมดอายุ')) + '</th>' +
      '<th>' + esc(tr('Actions', 'การทำงาน')) + '</th>' +
      '</tr></thead><tbody>';

    for (let i = 0; i < tokens.length; i += 1) {
      const tok = tokens[i] || {};
      const id = String(tok.id || '');
      const revoked = Boolean(tok.revoked);
      const expired = !revoked && tok.expires_at ? Date.parse(tok.expires_at) < Date.now() : false;
      const perm = String(tok.permission || 'read_only');
      const scopes = Array.isArray(tok.scopes) ? tok.scopes : [];

      let statusHtml = '<span class="badge-verified">' + esc(tr('ACTIVE', 'ใช้งานได้')) + '</span>';
      if (revoked) {
        statusHtml = '<span class="badge-quarantined">' + esc(tr('REVOKED', 'เพิกถอนแล้ว')) + '</span>';
      } else if (expired) {
        statusHtml = '<span class="badge-drift">' + esc(tr('EXPIRED', 'หมดอายุ')) + '</span>';
      }

      const permBadge =
        perm === 'read_write'
          ? '<span class="badge-drift">read_write</span>'
          : '<span class="badge-free">read_only</span>';

      const actionsHtml =
        !revoked && !expired
          ? '<div class="gov-actions">' +
            '<button type="button" class="btn btn-secondary btn-sm" data-gov-action="rotate-token" data-token-id="' +
            esc(id) +
            '">' +
            esc(tr('Rotate', 'หมุนเวียน')) +
            '</button>' +
            '<button type="button" class="btn btn-secondary btn-sm" data-gov-action="revoke-token" data-token-id="' +
            esc(id) +
            '">' +
            esc(tr('Revoke', 'เพิกถอน')) +
            '</button>' +
            '</div>'
          : '<span>—</span>';

      html +=
        '<tr>' +
        '<td><strong>' + esc(tok.label || id) + '</strong></td>' +
        '<td><code>' + esc(tok.token_prefix || '—') + '</code></td>' +
        '<td>' +
        (scopes.length > 0
          ? scopes.map((s) => '<span class="badge">' + esc(s) + '</span>').join(' ')
          : '—') +
        '</td>' +
        '<td>' + permBadge + '</td>' +
        '<td>' + statusHtml + '</td>' +
        '<td>' + esc(tok.expires_at ? fmtDate(tok.expires_at) : tr('Never', 'ไม่หมดอายุ')) + '</td>' +
        '<td>' + actionsHtml + '</td>' +
        '</tr>';
    }

    html += '</tbody></table></div>';
    container.innerHTML = html;
  }

  async function loadTokens() {
    if (!isLiveMode()) {
      renderTokensList();
      return [];
    }
    const seq = ++state.tokensSeq;
    const container = byId('brain-tokens-list');
    try {
      const data = await apiJson('/api/brain/tokens', { method: 'GET' });
      if (seq !== state.tokensSeq) return state.tokens;
      state.tokens = Array.isArray(data && data.tokens) ? data.tokens : [];
      state.activeTokensCount = Number((data && data.active_count) || 0);
      state.tokensLoaded = true;
      renderTokensList();
      return state.tokens;
    } catch (err) {
      if (seq !== state.tokensSeq) return state.tokens;
      renderPanelError(container, errMsg(err));
      return [];
    }
  }

  async function createGuestToken() {
    if (!guardLiveMode()) return;
    const labelEl = byId('brain-token-label');
    const scopesEl = byId('brain-token-scopes');
    const rwEl = byId('brain-token-rw');
    const ttlEl = byId('brain-token-ttl');
    const btn = byId('btn-brain-token-create');

    const label = labelEl ? String(labelEl.value || '').trim() : '';
    const scopesRaw = scopesEl ? String(scopesEl.value || '') : '';
    const scopes = scopesRaw
      .split(',')
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
    const readWrite = Boolean(rwEl && rwEl.checked);
    const ttlRaw = ttlEl ? String(ttlEl.value || '').trim() : '';
    const ttlParsed = ttlRaw !== '' ? Number.parseInt(ttlRaw, 10) : NaN;
    const ttlDays = Number.isFinite(ttlParsed) && ttlParsed > 0 ? ttlParsed : null;

    if (!label) {
      toast(tr('Enter a token label.', 'กรุณาระบุป้ายชื่อโทเคน'), 'warn');
      if (labelEl) labelEl.focus();
      return;
    }
    if (scopes.length === 0) {
      toast(tr('Enter at least one scope (e.g. default).', 'กรุณาระบุขอบเขตอย่างน้อย 1 รายการ (เช่น default)'), 'warn');
      if (scopesEl) scopesEl.focus();
      return;
    }

    await withBusyLock(
      'brain-token-create',
      btn,
      tr('Creating token…', 'กำลังสร้างโทเคน…'),
      async () => {
        try {
          const payload = {
            label,
            scopes,
            permission: readWrite ? 'read_write' : 'read_only',
            read_write: readWrite,
          };
          if (ttlDays !== null) payload.ttl_days = ttlDays;
          const baseUrl = currentOriginBaseUrl();
          if (baseUrl) payload.base_url = baseUrl;

          const data = await apiJson('/api/brain/tokens', {
            method: 'POST',
            body: payload,
          });
          state.lastCreatedToken = data || null;
          renderCreatedTokenBox();
          if (labelEl) labelEl.value = '';
          toast(tr('Scoped guest token created. Copy it now!', 'สร้างโทเคนแขกสำเร็จ กรุณาคัดลอกเก็บไว้ทันที'), 'success');
          await loadTokens();
        } catch (err) {
          toast(tr('Token creation failed: ', 'สร้างโทเคนไม่สำเร็จ: ') + errMsg(err), 'error');
        }
      }
    );
  }

  async function rotateGuestToken(id, btn) {
    if (!guardLiveMode() || !id) return;
    await withBusyLock(
      'brain-token-rotate-' + id,
      btn,
      tr('Rotating…', 'กำลังหมุนเวียน…'),
      async () => {
        try {
          const body = {};
          const baseUrl = currentOriginBaseUrl();
          if (baseUrl) body.base_url = baseUrl;
          const data = await apiJson(`/api/brain/tokens/${encodeURIComponent(id)}/rotate`, {
            method: 'POST',
            body,
          });
          state.lastCreatedToken = data || null;
          renderCreatedTokenBox();
          toast(tr('Guest token rotated. Save the new token now!', 'หมุนเวียนโทเคนแขกแล้ว กรุณาบันทึกโทเคนใหม่ทันที'), 'success');
          await loadTokens();
        } catch (err) {
          toast(tr('Rotate failed: ', 'หมุนเวียนโทเคนไม่สำเร็จ: ') + errMsg(err), 'error');
        }
      }
    );
  }

  async function revokeGuestToken(id, btn) {
    if (!guardLiveMode() || !id) return;
    await withBusyLock(
      'brain-token-revoke-' + id,
      btn,
      tr('Revoking…', 'กำลังเพิกถอน…'),
      async () => {
        try {
          await apiJson(`/api/brain/tokens/${encodeURIComponent(id)}/revoke`, {
            method: 'POST',
          });
          toast(tr('Guest token revoked.', 'เพิกถอนโทเคนแขกแล้ว'), 'info');
          await loadTokens();
        } catch (err) {
          toast(tr('Revoke failed: ', 'เพิกถอนโทเคนไม่สำเร็จ: ') + errMsg(err), 'error');
        }
      }
    );
  }

  // --- 6. Markdown Vault Sync (`ingest-noseknows` & `export-noseknows` compat APIs) ----

  function renderNoseKnowsStatus() {
    const panel = byId('brain-noseknows-status');
    if (!panel) return;
    const entry = state.lastNoseKnows;
    if (!entry) {
      panel.innerHTML = '';
      return;
    }

    const r = entry.report || {};
    if (entry.mode === 'ingest') {
      const warnings = Array.isArray(r.warnings) ? r.warnings : [];
      panel.innerHTML =
        '<div class="gov-item">' +
        '<div class="gov-item-head">' +
        '<strong>' + esc(tr('Markdown Vault Ingest Complete', 'นำเข้าคลัง Markdown สำเร็จ')) + '</strong>' +
        '<span class="badge-verified">' + esc(tr('INGESTED', 'นำเข้าแล้ว')) + '</span>' +
        '</div>' +
        '<div class="token-meta-row">' +
        '<span>' + esc(tr('Docs Added:', 'เพิ่มเอกสาร:')) + ' <strong>' + esc(fmtInt(r.documents_added)) + '</strong></span>' +
        '<span>' + esc(tr('Updated:', 'อัปเดต:')) + ' <strong>' + esc(fmtInt(r.documents_updated)) + '</strong></span>' +
        '<span>' + esc(tr('Unchanged:', 'ไม่เปลี่ยนแปลง:')) + ' <strong>' + esc(fmtInt(r.documents_skipped_unchanged)) + '</strong></span>' +
        '<span>' + esc(tr('Chunks:', 'ชังก์:')) + ' <strong>' + esc(fmtInt(r.chunks_total)) + '</strong></span>' +
        '<span>' + esc(tr('PII Redacted:', 'ปิดบังข้อมูลส่วนบุคคล:')) + ' <strong>' + esc(fmtInt(r.pii_redactions)) + '</strong></span>' +
        (r.elapsed_ms !== undefined
          ? '<span>' + esc(fmtInt(r.elapsed_ms) + ' ms') + '</span>'
          : '') +
        '</div>' +
        (warnings.length > 0
          ? '<div class="gov-quote mt-sm">' + esc(warnings.slice(0, 5).join('\n')) + '</div>'
          : '') +
        '</div>';
      return;
    }

    // Export mode
    const outDir = r.out_dir || r.output_dir || r.path || '';
    const metrics = [];
    const pushMetric = (label, val) => {
      if (val !== undefined && val !== null && Number.isFinite(Number(val))) {
        metrics.push('<span>' + esc(label) + ' <strong>' + esc(fmtInt(val)) + '</strong></span>');
      }
    };
    pushMetric(tr('Memories Exported:', 'ส่งออกความจำ:'), r.memories_exported);
    pushMetric(tr('Docs Exported:', 'ส่งออกเอกสาร:'), r.docs_exported !== undefined ? r.docs_exported : r.documents_exported);
    pushMetric(tr('Files Written:', 'ไฟล์ที่เขียน:'), r.files_written);
    pushMetric(tr('Secrets Redacted:', 'ปิดบังความลับ:'), r.secrets_redacted !== undefined ? r.secrets_redacted : r.redactions);

    panel.innerHTML =
      '<div class="gov-item">' +
      '<div class="gov-item-head">' +
      '<strong>' + esc(tr('Markdown Vault Export Complete', 'ส่งออกคลัง Markdown สำเร็จ')) + '</strong>' +
      '<span class="badge-verified">' + esc(tr('EXPORTED', 'ส่งออกแล้ว')) + '</span>' +
      '</div>' +
      '<div class="token-meta-row">' +
      (outDir ? '<code>' + esc(outDir) + '</code>' : '') +
      metrics.join('') +
      '</div>' +
      '</div>';
  }

  async function runNoseKnowsIngest() {
    if (!guardLiveMode()) return;
    const input = byId('brain-noseknows-path');
    const path = input ? String(input.value || '').trim() : '';
    const ingestBtn = byId('btn-brain-ingest-noseknows');
    const exportBtn = byId('btn-brain-export-noseknows');
    const panel = byId('brain-noseknows-status');

    if (!path) {
      toast(tr('Enter a Markdown vault directory path.', 'กรุณาระบุพาธโฟลเดอร์คลัง Markdown'), 'warn');
      if (input) input.focus();
      return;
    }

    await withBusyLock(
      'brain-noseknows',
      ingestBtn,
      tr('Ingesting…', 'กำลังนำเข้า…'),
      async () => {
        try {
          const data = await apiJson('/api/brain/ingest-noseknows', {
            method: 'POST',
            body: { path, redact_pii: true },
          });
          state.lastNoseKnows = { mode: 'ingest', report: data || {} };
          renderNoseKnowsStatus();
          toast(tr('Markdown vault ingested into PanyaForge Brain.', 'นำเข้าคลัง Markdown เข้า PanyaForge แล้ว'), 'success');
          if (PF.brain && typeof PF.brain.loadOverview === 'function') {
            try { PF.brain.loadOverview(); } catch (_e) {}
          }
        } catch (err) {
          renderPanelError(panel, errMsg(err));
          toast(tr('Markdown vault ingest failed: ', 'นำเข้าคลัง Markdown ไม่สำเร็จ: ') + errMsg(err), 'error');
        }
      },
      [ingestBtn, exportBtn]
    );
  }

  async function runNoseKnowsExport() {
    if (!guardLiveMode()) return;
    const input = byId('brain-noseknows-path');
    const outDir = input ? String(input.value || '').trim() : '';
    const ingestBtn = byId('btn-brain-ingest-noseknows');
    const exportBtn = byId('btn-brain-export-noseknows');
    const panel = byId('brain-noseknows-status');

    if (!outDir) {
      toast(tr('Enter an output directory path for Markdown export.', 'กรุณาระบุพาธโฟลเดอร์ปลายทางสำหรับส่งออก Markdown'), 'warn');
      if (input) input.focus();
      return;
    }

    await withBusyLock(
      'brain-noseknows',
      exportBtn,
      tr('Exporting…', 'กำลังส่งออก…'),
      async () => {
        try {
          const data = await apiJson('/api/brain/export-noseknows', {
            method: 'POST',
            body: { out_dir: outDir, include_docs: true, redact_secrets: true },
          });
          state.lastNoseKnows = { mode: 'export', report: data || {} };
          renderNoseKnowsStatus();
          toast(tr('Exported PanyaForge Brain to Markdown vault.', 'ส่งออกความรู้จาก PanyaForge เป็นคลัง Markdown แล้ว'), 'success');
        } catch (err) {
          renderPanelError(panel, errMsg(err));
          toast(tr('Markdown vault export failed: ', 'ส่งออกคลัง Markdown ไม่สำเร็จ: ') + errMsg(err), 'error');
        }
      },
      [ingestBtn, exportBtn]
    );
  }

  // --- 7. Corpus Overview (`GET /api/corpus/overview`) ----------------------

  function renderCorpusOverview() {
    const strip = byId('corpus-overview-strip');
    if (!strip) return;

    const data = state.corpusOverview;
    if (!data) {
      if (!isLiveMode()) {
        strip.innerHTML =
          '<span class="badge">' +
          esc(tr('Corpus overview requires live server', 'สรุปคลังข้อมูลต้องเชื่อมต่อเซิร์ฟเวอร์สด')) +
          '</span>';
      } else {
        strip.innerHTML = '';
      }
      return;
    }

    const available = Boolean(data.available);
    const catalog = data.catalog && typeof data.catalog === 'object' ? data.catalog : {};
    const stats = catalog.stats && typeof catalog.stats === 'object' ? catalog.stats : {};
    const tools = data.tools && typeof data.tools === 'object' ? data.tools : {};
    const categories = catalog.categories && typeof catalog.categories === 'object' ? catalog.categories : {};
    const tiers = catalog.license_tiers && typeof catalog.license_tiers === 'object' ? catalog.license_tiers : {};

    const totalIndexed =
      stats.total_unique_indexed !== undefined
        ? stats.total_unique_indexed
        : catalog.approved_sample_count || 0;
    const approvedSample = catalog.approved_sample_count || 0;
    const catCount = Object.keys(categories).length;
    const toolsReady = Boolean(tools.all_present);

    if (!available) {
      strip.innerHTML =
        '<div class="corpus-overview-strip">' +
        '<div><span class="badge-drift">' + esc(tr('CATALOG UNAVAILABLE', 'ไม่พบแคตตาล็อกในเครื่อง')) + '</span></div>' +
        '<div class="token-meta-row"><span>' +
        esc(tr('Local catalog/ directory not found; License Gate still works offline.', 'ไม่พบโฟลเดอร์ catalog/ ในเครื่อง แต่ License Gate ยังใช้งานได้ปกติ')) +
        '</span></div>' +
        '</div>';
      return;
    }

    const tierKeys = Object.keys(tiers);
    const tierPills = tierKeys
      .slice(0, 4)
      .map((k) => '<span class="badge">' + esc(k) + ': ' + esc(fmtInt(tiers[k])) + '</span>')
      .join(' ');

    strip.innerHTML =
      '<div class="corpus-overview-strip">' +
      '<div><strong>' + esc(fmtInt(totalIndexed)) + '</strong><div class="token-meta-row">' +
      esc(tr('Indexed Datasets', 'ชุดข้อมูลในดัชนี')) + '</div></div>' +
      '<div><strong>' + esc(fmtInt(approvedSample)) + '</strong><div class="token-meta-row">' +
      esc(tr('Approved Catalog', 'อนุมัติในแคตตาล็อก')) + '</div></div>' +
      '<div><strong>' + esc(fmtInt(catCount)) + '</strong><div class="token-meta-row">' +
      esc(tr('Categories', 'หมวดหมู่')) + '</div></div>' +
      '<div><span class="' + (toolsReady ? 'badge-verified' : 'badge-free') + '">' +
      esc(toolsReady ? tr('TOOLS READY', 'เครื่องมือพร้อม') : tr('CATALOG ONLINE', 'แคตตาล็อกพร้อมใช้')) +
      '</span>' +
      (tierPills ? '<div class="token-meta-row mt-sm">' + tierPills + '</div>' : '') +
      '</div>' +
      '</div>';
  }

  async function loadCorpusOverview() {
    if (!isLiveMode()) {
      renderCorpusOverview();
      return null;
    }
    const seq = ++state.corpusOverviewSeq;
    try {
      const data = await apiJson('/api/corpus/overview', { method: 'GET' });
      if (seq !== state.corpusOverviewSeq) return state.corpusOverview;
      state.corpusOverview = data || null;
      renderCorpusOverview();
      return state.corpusOverview;
    } catch (err) {
      if (seq !== state.corpusOverviewSeq) return state.corpusOverview;
      renderPanelError(byId('corpus-overview-strip'), errMsg(err));
      return null;
    }
  }

  // --- 8. Corpus Catalog Search (`GET /api/corpus/catalog`) -----------------

  function corpusTierBadgeClass(tierRaw) {
    const t = String(tierRaw || '').toLowerCase();
    if (t.includes('free_commercial') || t === 'free' || t.includes('permissive')) {
      return 'badge-free tier-free';
    }
    if (t.includes('share') || t.includes('copyleft') || t === 'rag_only') {
      return 'badge-sharealike tier-sharealike';
    }
    if (t.includes('quarantine') || t.includes('restrict') || t.includes('buy') || t.includes('non_commercial')) {
      return 'badge-quarantined tier-quarantined';
    }
    return 'badge';
  }

  function renderCorpusResults() {
    const container = byId('corpus-results-list');
    if (!container) return;

    const payload = state.corpusCatalog;
    if (!payload) {
      container.innerHTML = '';
      return;
    }

    if (payload.available === false) {
      container.innerHTML =
        '<p class="empty-state">' +
        esc(tr('Local catalog/ directory is not present in this workspace.', 'ไม่พบโฟลเดอร์ catalog/ ในพื้นที่ทำงานนี้')) +
        '</p>';
      return;
    }

    const datasets = Array.isArray(payload.datasets) ? payload.datasets : [];
    if (datasets.length === 0) {
      container.innerHTML =
        '<p class="empty-state">' +
        esc(tr('No approved datasets matched your filters.', 'ไม่พบชุดข้อมูลที่ตรงกับตัวกรอง')) +
        '</p>';
      return;
    }

    let html =
      '<div class="token-meta-row">' +
      '<span>' +
      esc(tr('Showing ', 'แสดง ') + fmtInt(datasets.length) + tr(' dataset(s)', ' ชุดข้อมูล')) +
      '</span></div>' +
      '<div class="gov-grid mt-sm">';

    for (let i = 0; i < datasets.length; i += 1) {
      const ds = datasets[i] || {};
      const displayName = ds.name || ds.title || ds.id || tr('Unnamed Dataset', 'ชุดข้อมูลไม่ระบุชื่อ');
      const tier = ds.license_tier || ds.bucket || ds.license || 'unknown';
      const tierCls = corpusTierBadgeClass(tier);
      const safeUrl = safeHttpUrl(ds.url);
      const qScore =
        ds.quality_score !== undefined && ds.quality_score !== null && Number.isFinite(Number(ds.quality_score))
          ? Number(ds.quality_score).toFixed(1)
          : '';

      html +=
        '<div class="corpus-card">' +
        '<div class="gov-item-head">' +
        '<strong>' +
        (safeUrl
          ? '<a href="' + esc(safeUrl) + '" target="_blank" rel="noopener noreferrer">' + esc(displayName) + '</a>'
          : esc(displayName)) +
        '</strong>' +
        '<span class="' + tierCls + '">' + esc(tier) + '</span>' +
        '</div>' +
        '<div class="corpus-card-meta">' +
        (ds.category ? '<span class="badge">' + esc(ds.category) + '</span>' : '') +
        (ds.license ? '<span>' + esc(tr('License: ', 'สัญญาอนุญาต: ') + ds.license) + '</span>' : '') +
        (qScore ? '<span>' + esc(tr('Quality: ', 'คุณภาพ: ') + qScore) + '</span>' : '') +
        (ds.language ? '<span>' + esc(ds.language) + '</span>' : '') +
        (ds.source ? '<span>' + esc(ds.source) + '</span>' : '') +
        '</div>' +
        (ds.notes ? '<div class="gov-quote">' + esc(ds.notes) + '</div>' : '') +
        '<div class="gov-actions">' +
        '<button type="button" class="btn btn-secondary btn-sm" data-gov-action="prefill-license" data-ds-name="' +
        esc(displayName) +
        '" data-ds-license="' +
        esc(ds.license || tier) +
        '" data-ds-notes="' +
        esc(ds.notes || '') +
        '">' +
        esc(tr('Inspect in License Gate', 'ตรวจสอบใน License Gate')) +
        '</button>' +
        '</div>' +
        '</div>';
    }

    html += '</div>';
    container.innerHTML = html;
  }

  async function searchCorpusCatalog() {
    if (!guardLiveMode()) return null;
    const btn = byId('btn-corpus-search');
    const container = byId('corpus-results-list');
    const qEl = byId('corpus-search-query');
    const catEl = byId('corpus-search-category');
    const tierEl = byId('corpus-search-tier');

    const q = qEl ? String(qEl.value || '').trim() : '';
    const category = catEl ? String(catEl.value || '').trim() : '';
    const licenseTier = tierEl ? String(tierEl.value || '').trim() : '';

    return withBusyLock(
      'corpus-catalog-search',
      btn,
      tr('Searching…', 'กำลังค้นหา…'),
      async () => {
        const seq = ++state.corpusCatalogSeq;
        try {
          const params = new URLSearchParams();
          if (q) params.set('q', q);
          if (category) params.set('category', category);
          if (licenseTier) params.set('license_tier', licenseTier);
          params.set('limit', '30');

          const qs = params.toString();
          const data = await apiJson('/api/corpus/catalog' + (qs ? '?' + qs : ''), {
            method: 'GET',
          });
          if (seq !== state.corpusCatalogSeq) return state.corpusCatalog;
          state.corpusCatalog = data || { available: false, datasets: [] };
          renderCorpusResults();
          return state.corpusCatalog;
        } catch (err) {
          if (seq !== state.corpusCatalogSeq) return state.corpusCatalog;
          renderPanelError(container, errMsg(err));
          toast(tr('Catalog search failed: ', 'ค้นหาแคตตาล็อกไม่สำเร็จ: ') + errMsg(err), 'error');
          return null;
        }
      }
    );
  }

  // --- 9. License Gate Check (`POST /api/corpus/license-check`) -------------

  function licenseTierPresentation(tier) {
    switch (String(tier || '').toLowerCase()) {
      case 'free_commercial':
        return { cls: 'badge-free tier-free', label: 'FREE COMMERCIAL' };
      case 'share_alike':
        return { cls: 'badge-sharealike tier-sharealike', label: 'SHARE-ALIKE' };
      case 'rag_only':
        return { cls: 'badge-drift tier-sharealike', label: 'RAG ONLY' };
      case 'non_commercial':
        return { cls: 'badge-quarantined tier-quarantined', label: 'NON-COMMERCIAL' };
      case 'quarantined':
        return { cls: 'badge-quarantined tier-quarantined', label: 'QUARANTINED' };
      default:
        return { cls: 'badge-drift tier-quarantined', label: String(tier || 'UNKNOWN').toUpperCase() };
    }
  }

  function renderLicenseResult() {
    const panel = byId('corpus-lic-result');
    if (!panel) return;
    const d = state.licenseDecision;
    if (!d) {
      panel.innerHTML = '';
      return;
    }

    const tierInfo = licenseTierPresentation(d.tier);
    const trainOk = Boolean(d.allowed_for_training);
    const ragOk = Boolean(d.allowed_for_rag);
    const tainted = Boolean(d.distillation_taint_risk);

    panel.innerHTML =
      '<div class="gov-item">' +
      '<div class="gov-item-head">' +
      '<strong>' + esc(d.dataset_name || '') + '</strong>' +
      '<div class="token-meta-row">' +
      '<span class="' + tierInfo.cls + '">' + esc(tierInfo.label) + '</span>' +
      (d.normalized_license
        ? '<span class="badge"><code>' + esc(d.normalized_license) + '</code></span>'
        : '') +
      '</div>' +
      '</div>' +
      '<div class="token-meta-row">' +
      '<span class="' + (trainOk ? 'badge-verified' : 'badge-quarantined') + '">' +
      esc(tr('Training: ', 'ฝึกโมเดล: ') + (trainOk ? tr('ALLOWED', 'อนุญาต') : tr('BLOCKED', 'ห้ามใช้'))) +
      '</span>' +
      '<span class="' + (ragOk ? 'badge-verified' : 'badge-quarantined') + '">' +
      esc(tr('RAG: ', 'RAG: ') + (ragOk ? tr('ALLOWED', 'อนุญาต') : tr('BLOCKED', 'ห้ามใช้'))) +
      '</span>' +
      '<span class="' + (tainted ? 'badge-quarantined' : 'badge-verified') + '">' +
      esc(tr('Distillation Taint: ', 'ความเสี่ยงกลั่นกรอง: ') + (tainted ? tr('FLAGGED', 'พบความเสี่ยง') : tr('CLEAN', 'ปลอดภัย'))) +
      '</span>' +
      '</div>' +
      (d.reason_en
        ? '<div class="gov-quote"><strong>EN:</strong> ' + esc(d.reason_en) + '</div>'
        : '') +
      (d.reason_th
        ? '<div class="gov-quote"><strong>TH:</strong> ' + esc(d.reason_th) + '</div>'
        : '') +
      '</div>';
  }

  async function runLicenseCheck() {
    if (!guardLiveMode()) return null;
    const dsEl = byId('corpus-lic-dataset');
    const licEl = byId('corpus-lic-license');
    const notesEl = byId('corpus-lic-notes');
    const ragOnlyEl = byId('corpus-lic-rag-only');
    const btn = byId('btn-corpus-lic-check');
    const panel = byId('corpus-lic-result');

    const datasetName = dsEl ? String(dsEl.value || '').trim() : '';
    const license = licEl ? String(licEl.value || '').trim() : '';
    const notes = notesEl ? String(notesEl.value || '').trim() : '';
    const targetUse = ragOnlyEl && ragOnlyEl.checked ? 'rag_only' : 'finetune_weights';

    if (!datasetName) {
      toast(tr('Enter a dataset name or repo ID.', 'กรุณาระบุชื่อชุดข้อมูลหรือ Repo ID'), 'warn');
      if (dsEl) dsEl.focus();
      return null;
    }

    return withBusyLock(
      'corpus-license-check',
      btn,
      tr('Checking…', 'กำลังตรวจสอบ…'),
      async () => {
        try {
          const data = await apiJson('/api/corpus/license-check', {
            method: 'POST',
            body: {
              dataset_name: datasetName,
              license,
              notes: notes || null,
              target_use: targetUse,
            },
          });
          state.licenseDecision = data || null;
          renderLicenseResult();
          toast(
            data && data.distillation_taint_risk
              ? tr('License Gate flagged distillation taint risk!', 'License Gate พบความเสี่ยงการกลั่นกรองข้อมูล!')
              : tr('License Gate check complete.', 'ตรวจสอบ License Gate เสร็จสิ้น'),
            data && (data.distillation_taint_risk || !data.allowed_for_training) ? 'warn' : 'success'
          );
          return data;
        } catch (err) {
          renderPanelError(panel, errMsg(err));
          toast(tr('License check failed: ', 'ตรวจสอบสัญญาอนุญาตไม่สำเร็จ: ') + errMsg(err), 'error');
          return null;
        }
      }
    );
  }

  // --- 10. Governance Recommendation Cards, Status Pills & Workbench Hints --

  const GOVERNANCE_STATUS_META = {
    ready: {
      cls: 'pill pill-ok',
      en: 'Ready',
      th: 'พร้อมใช้งาน',
    },
    prep: {
      cls: 'pill pill-warn',
      en: 'Review / Prep',
      th: 'รอตรวจสอบ',
    },
    action_needed: {
      cls: 'pill pill-bad',
      en: 'Action Needed',
      th: 'ต้องดำเนินการ',
    },
    recommended: {
      cls: 'pill pill-accent',
      en: 'Recommended',
      th: 'แนะนำ',
    },
    missing: {
      cls: 'pill pill-bad',
      en: 'Action Needed',
      th: 'ต้องดำเนินการ',
    },
  };

  const GOVERNANCE_WORKBENCH_HINTS = {
    code_impact_index: {
      hash: '#bp-workbench',
      panelId: 'bp-code-impact-panel',
      en: 'Open Code Impact in Beyond-Paper Workbench',
      th: 'เปิด Code Impact ในเวิร์กเบนช์ Beyond-Paper',
    },
    flywheel_readiness: {
      hash: '#bp-workbench',
      panelId: 'bp-benchmark-panel',
      en: 'Open Retrieval Flywheel in Beyond-Paper Workbench',
      th: 'เปิด Retrieval Flywheel ในเวิร์กเบนช์ Beyond-Paper',
    },
    benchmark_baseline: {
      hash: '#bp-workbench',
      panelId: 'bp-benchmark-panel',
      en: 'Open 6-Arch Benchmark in Beyond-Paper Workbench',
      th: 'เปิดสนามทดสอบ 6 สถาปัตยกรรมในเวิร์กเบนช์ Beyond-Paper',
    },
    raptor_summary_tree: {
      hash: '#bp-workbench',
      panelId: 'bp-agentic-panel',
      en: 'Open RAPTOR Tree in Beyond-Paper Workbench',
      th: 'เปิดพีระมิด RAPTOR ในเวิร์กเบนช์ Beyond-Paper',
    },
  };

  let enhancingFtPanel = false;
  let ftPanelObserver = null;
  let ftPanelEnhanceTimer = null;

  function governanceStatusPillHtml(status) {
    const key = String(status || '').trim().toLowerCase();
    if (Object.prototype.hasOwnProperty.call(GOVERNANCE_STATUS_META, key)) {
      const meta = GOVERNANCE_STATUS_META[key];
      return (
        '<span class="' +
        esc(meta.cls) +
        '" data-gov-status="' +
        esc(key) +
        '">' +
        esc(tr(meta.en, meta.th)) +
        '</span>'
      );
    }
    return '<span class="pill pill-dim">' + esc(status || tr('Info', 'ข้อมูล')) + '</span>';
  }

  function governanceWorkbenchHintHtml(cardId) {
    const id = String(cardId || '').trim();
    if (!id || !Object.prototype.hasOwnProperty.call(GOVERNANCE_WORKBENCH_HINTS, id)) {
      return '';
    }
    const hint = GOVERNANCE_WORKBENCH_HINTS[id];
    return (
      '<a href="' +
      esc(hint.hash) +
      '" class="btn btn-secondary btn-sm gov-workbench-hint" data-gov-action="scroll-bp-workbench" data-bp-card="' +
      esc(id) +
      '" data-bp-panel="' +
      esc(hint.panelId) +
      '">' +
      esc(tr(hint.en, hint.th)) +
      ' &rarr;</a>'
    );
  }

  function scrollToBpWorkbench(panelId) {
    if (typeof PF.switchTab === 'function') {
      try {
        PF.switchTab('tab-brain');
      } catch (_err) {
        // Ignore tab switch errors and still attempt scrolling.
      }
    }
    const doScroll = () => {
      const normalized = panelId ? String(panelId).replace(/^#/, '') : '';
      const target = (normalized && byId(normalized)) || byId('bp-workbench');
      if (target && typeof target.scrollIntoView === 'function') {
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    };
    if (typeof global.requestAnimationFrame === 'function') {
      global.requestAnimationFrame(doScroll);
    } else {
      doScroll();
    }
  }

  function renderGovernanceRecommendationCard(item) {
    if (!item || typeof item !== 'object') return '';
    const cardId = String(item.id || '').trim();
    const title = isThai()
      ? item.title_th || item.title_en || item.title || cardId || tr('Governance Item', 'รายการธรรมาภิบาล')
      : item.title_en || item.title_th || item.title || cardId || tr('Governance Item', 'รายการธรรมาภิบาล');
    const what = isThai()
      ? item.what_th || item.what_en || item.description || ''
      : item.what_en || item.what_th || item.description || '';
    const next = isThai()
      ? item.next_th || item.next_en || item.action || ''
      : item.next_en || item.next_th || item.action || '';
    const category = item.category || 'governance';
    const statusPill = governanceStatusPillHtml(item.status);
    const workbenchHint = governanceWorkbenchHintHtml(cardId);

    const metricTags = [];
    if (item.metrics && typeof item.metrics === 'object') {
      const keys = Object.keys(item.metrics);
      for (let i = 0; i < keys.length; i += 1) {
        const key = keys[i];
        const val = item.metrics[key];
        if (typeof val === 'number' || typeof val === 'boolean' || (typeof val === 'string' && val)) {
          metricTags.push('<span class="mini-tag">' + esc(key + ': ' + String(val)) + '</span>');
        }
      }
    }

    return (
      '<div class="gov-item" data-gov-card-id="' +
      esc(cardId) +
      '">' +
      '<div class="gov-item-head">' +
      '<div>' +
      '<strong>' +
      esc(title) +
      '</strong>' +
      (cardId ? ' <span class="mini-tag">' + esc(cardId) + '</span>' : '') +
      '</div>' +
      '<div class="token-meta-row">' +
      '<span class="pill pill-accent">' +
      esc(category) +
      '</span>' +
      statusPill +
      '</div>' +
      '</div>' +
      (what ? '<div>' + esc(what) + '</div>' : '') +
      (next
        ? '<div class="token-meta-row"><span><strong>' +
          esc(tr('Next action:', 'ขั้นตอนถัดไป:')) +
          '</strong> ' +
          esc(next) +
          '</span></div>'
        : '') +
      (metricTags.length > 0
        ? '<div class="token-meta-row">' + metricTags.join(' ') + '</div>'
        : '') +
      (workbenchHint ? '<div class="gov-actions mt-sm">' + workbenchHint + '</div>' : '') +
      '</div>'
    );
  }

  function enhanceFinetuneGovernancePanel(panel) {
    if (!panel || enhancingFtPanel) return;
    enhancingFtPanel = true;
    if (ftPanelEnhanceTimer) {
      clearTimeout(ftPanelEnhanceTimer);
      ftPanelEnhanceTimer = null;
    }
    if (ftPanelObserver) {
      ftPanelObserver.disconnect();
      ftPanelObserver.takeRecords();
    }
    try {
      const pills = panel.querySelectorAll('.pill');
      for (let i = 0; i < pills.length; i += 1) {
        const pill = pills[i];
        const existingKey = pill.getAttribute('data-gov-status');
        const rawKey = existingKey || String(pill.textContent || '').trim().toLowerCase();
        if (
          (rawKey === 'action_needed' ||
            rawKey === 'recommended' ||
            (existingKey && Object.prototype.hasOwnProperty.call(GOVERNANCE_STATUS_META, existingKey))) &&
          Object.prototype.hasOwnProperty.call(GOVERNANCE_STATUS_META, rawKey)
        ) {
          const meta = GOVERNANCE_STATUS_META[rawKey];
          const nextText = tr(meta.en, meta.th);
          if (pill.className !== meta.cls) {
            pill.className = meta.cls;
          }
          if (pill.getAttribute('data-gov-status') !== rawKey) {
            pill.setAttribute('data-gov-status', rawKey);
          }
          if (pill.textContent !== nextText) {
            pill.textContent = nextText;
          }
        }
      }

      const cards = panel.querySelectorAll('.card');
      for (let i = 0; i < cards.length; i += 1) {
        const card = cards[i];
        const idTag = card.querySelector('.card-head .mini-tag');
        const cardId = idTag ? String(idTag.textContent || '').trim() : '';
        if (!cardId || !Object.prototype.hasOwnProperty.call(GOVERNANCE_WORKBENCH_HINTS, cardId)) {
          continue;
        }
        const hint = GOVERNANCE_WORKBENCH_HINTS[cardId];
        const existingHint = card.querySelector('[data-gov-action="scroll-bp-workbench"]');
        if (existingHint) {
          const nextHintText = tr(hint.en, hint.th) + ' \u2192';
          if (existingHint.textContent !== nextHintText) {
            existingHint.textContent = nextHintText;
          }
        } else {
          const row = document.createElement('div');
          row.className = 'gov-actions mt-sm';
          row.innerHTML = governanceWorkbenchHintHtml(cardId);
          card.appendChild(row);
        }
      }
    } finally {
      enhancingFtPanel = false;
      if (ftPanelObserver) {
        ftPanelObserver.observe(panel, { childList: true, subtree: true });
      }
    }
  }

  function observeFinetuneGovernancePanel() {
    const panel = byId('ft-governance-panel');
    if (!panel) return;
    enhanceFinetuneGovernancePanel(panel);
    if (ftPanelObserver || typeof global.MutationObserver !== 'function') return;
    ftPanelObserver = new global.MutationObserver(() => {
      if (enhancingFtPanel) return;
      if (ftPanelEnhanceTimer) {
        clearTimeout(ftPanelEnhanceTimer);
      }
      ftPanelEnhanceTimer = setTimeout(() => {
        ftPanelEnhanceTimer = null;
        enhanceFinetuneGovernancePanel(panel);
      }, 40);
    });
    ftPanelObserver.observe(panel, { childList: true, subtree: true });
  }

  // --- Event Wiring & Lifecycle ---------------------------------------------

  function bindClick(id, handler) {
    const el = byId(id);
    if (el) el.addEventListener('click', handler);
  }

  function bindEnter(id, handler) {
    const el = byId(id);
    if (!el) return;
    el.addEventListener('keydown', (evt) => {
      if (evt.key === 'Enter') {
        evt.preventDefault();
        handler();
      }
    });
  }

  function wireDomEvents() {
    // Card 7: Brain Start
    bindClick('btn-brain-start-preview', runBrainStartPreview);
    bindClick('btn-brain-copy-sysprompt', copyCompactSystemPrompt);
    bindEnter('brain-start-task-input', runBrainStartPreview);
    bindEnter('brain-start-scope-input', runBrainStartPreview);

    // Card 7: Learn & Drafts
    bindClick('btn-brain-learn-scan', () => runBrainLearn(false));
    bindClick('btn-brain-learn-commit', () => runBrainLearn(true));
    bindClick('btn-brain-drafts-refresh', () => {
      if (guardLiveMode()) loadDrafts();
    });

    const draftsList = byId('brain-drafts-list');
    if (draftsList) {
      draftsList.addEventListener('click', (evt) => {
        const target = evt.target && evt.target.closest ? evt.target.closest('[data-gov-action]') : null;
        if (!target) return;
        const action = target.getAttribute('data-gov-action');
        const draftId = target.getAttribute('data-draft-id') || '';
        if (action === 'approve-draft') approveDraft(draftId, target);
        else if (action === 'reject-draft') rejectDraft(draftId, target);
      });
    }

    // Card 7: Quote Audit
    bindClick('btn-brain-quote-audit', runQuoteAudit);

    // Card 7: Excluded Folders
    bindClick('btn-brain-exclude-add', () => addExcludedFolder(false));
    bindClick('btn-brain-exclude-purge', () => addExcludedFolder(true));
    bindEnter('brain-exclude-input', () => addExcludedFolder(false));

    const excludeList = byId('brain-exclude-list');
    if (excludeList) {
      excludeList.addEventListener('click', (evt) => {
        const target = evt.target && evt.target.closest ? evt.target.closest('[data-gov-action]') : null;
        if (!target) return;
        if (target.getAttribute('data-gov-action') === 'remove-exclude') {
          removeExcludedFolder(target.getAttribute('data-exclude-path') || '', target);
        }
      });
    }

    // Card 7: Scoped Guest Tokens
    bindClick('btn-brain-token-create', createGuestToken);
    bindEnter('brain-token-label', createGuestToken);
    bindEnter('brain-token-scopes', createGuestToken);
    bindEnter('brain-token-ttl', createGuestToken);

    const tokenCreatedBox = byId('brain-token-created-box');
    if (tokenCreatedBox) {
      tokenCreatedBox.addEventListener('click', (evt) => {
        const target = evt.target && evt.target.closest ? evt.target.closest('[data-gov-action]') : null;
        if (!target) return;
        const action = target.getAttribute('data-gov-action');
        if (action === 'copy-token-secret' && state.lastCreatedToken) {
          copyToClipboard(
            state.lastCreatedToken.plaintext_token || '',
            tr('Plaintext token copied.', 'คัดลอกโทเคนแล้ว')
          );
        } else if (action === 'copy-token-snippet' && state.lastCreatedToken) {
          copyToClipboard(
            state.lastCreatedToken.vps_snippet || '',
            tr('VPS snippet copied.', 'คัดลอกสคริปต์เชื่อมต่อ VPS แล้ว')
          );
        } else if (action === 'dismiss-token-box') {
          state.lastCreatedToken = null;
          renderCreatedTokenBox();
        }
      });
    }

    const tokensList = byId('brain-tokens-list');
    if (tokensList) {
      tokensList.addEventListener('click', (evt) => {
        const target = evt.target && evt.target.closest ? evt.target.closest('[data-gov-action]') : null;
        if (!target) return;
        const action = target.getAttribute('data-gov-action');
        const tokenId = target.getAttribute('data-token-id') || '';
        if (action === 'rotate-token') rotateGuestToken(tokenId, target);
        else if (action === 'revoke-token') revokeGuestToken(tokenId, target);
      });
    }

    // Card 7: Markdown Vault Sync
    bindClick('btn-brain-ingest-noseknows', runNoseKnowsIngest);
    bindClick('btn-brain-export-noseknows', runNoseKnowsExport);

    // Card 8: Corpus Catalog & License Gate
    bindClick('btn-corpus-search', searchCorpusCatalog);
    bindEnter('corpus-search-query', searchCorpusCatalog);
    bindEnter('corpus-search-category', searchCorpusCatalog);
    bindEnter('corpus-search-tier', searchCorpusCatalog);

    const corpusResults = byId('corpus-results-list');
    if (corpusResults) {
      corpusResults.addEventListener('click', (evt) => {
        const target = evt.target && evt.target.closest ? evt.target.closest('[data-gov-action]') : null;
        if (!target) return;
        if (target.getAttribute('data-gov-action') === 'prefill-license') {
          const dsEl = byId('corpus-lic-dataset');
          const licEl = byId('corpus-lic-license');
          const notesEl = byId('corpus-lic-notes');
          if (dsEl) dsEl.value = target.getAttribute('data-ds-name') || '';
          if (licEl) licEl.value = target.getAttribute('data-ds-license') || '';
          if (notesEl) notesEl.value = target.getAttribute('data-ds-notes') || '';
          runLicenseCheck();
        }
      });
    }

    bindClick('btn-corpus-lic-check', runLicenseCheck);
    bindEnter('corpus-lic-dataset', runLicenseCheck);
    bindEnter('corpus-lic-license', runLicenseCheck);
    bindEnter('corpus-lic-notes', runLicenseCheck);

    // Governance recommendation cards: status pills & #bp-workbench scroll hints
    observeFinetuneGovernancePanel();
    if (typeof document !== 'undefined') {
      document.addEventListener('click', (evt) => {
        const target =
          evt.target && evt.target.closest
            ? evt.target.closest('[data-gov-action="scroll-bp-workbench"]')
            : null;
        if (!target) return;
        evt.preventDefault();
        scrollToBpWorkbench(target.getAttribute('data-bp-panel') || 'bp-workbench');
      });
    }

    // Tab, live-mode & language listeners
    if (typeof PF.onTab === 'function') {
      PF.onTab('tab-brain', () => {
        if (isLiveMode()) refresh();
      });
    }

    const handleLiveChange = () => {
      if (isLiveMode()) {
        const tab = byId('tab-brain');
        if (tab && tab.classList.contains('active')) {
          refresh();
        } else {
          loadCorpusOverview();
        }
      } else {
        renderDraftsList();
        renderExcludedList();
        renderTokensList();
        renderCorpusOverview();
      }
    };
    global.addEventListener('pf:livemode', handleLiveChange);
    global.addEventListener('pf:livechange', handleLiveChange);

    const handleLangChange = () => {
      if (state.startBriefing) renderBrainStartBriefing();
      if (state.learnReport) renderLearnStatus();
      renderDraftsList();
      if (state.quoteAudit) renderQuoteAudit();
      renderExcludedList();
      if (state.lastCreatedToken) renderCreatedTokenBox();
      renderTokensList();
      if (state.lastNoseKnows) renderNoseKnowsStatus();
      renderCorpusOverview();
      if (state.corpusCatalog) renderCorpusResults();
      if (state.licenseDecision) renderLicenseResult();
      enhanceFinetuneGovernancePanel(byId('ft-governance-panel'));
    };
    global.addEventListener('pf:langchange', handleLangChange);
    document.addEventListener('pf:langchange', handleLangChange);
  }

  function refresh() {
    if (!isLiveMode()) {
      renderDraftsList();
      renderExcludedList();
      renderTokensList();
      renderCorpusOverview();
      return Promise.resolve();
    }
    return Promise.allSettled([
      loadDrafts(),
      loadExcluded(),
      loadTokens(),
      loadCorpusOverview(),
    ]);
  }

  function init() {
    if (state.initialized) return;
    state.initialized = true;

    wireDomEvents();
    const brainTab = byId('tab-brain');
    if (brainTab && brainTab.classList.contains('active')) {
      refresh();
    } else if (isLiveMode()) {
      loadCorpusOverview();
    } else {
      renderDraftsList();
      renderExcludedList();
      renderTokensList();
      renderCorpusOverview();
    }
  }

  PF.governance = {
    init,
    refresh,
    loadDrafts,
    loadExcluded,
    loadTokens,
    loadCorpusOverview,
    governanceStatusPillHtml,
    governanceWorkbenchHintHtml,
    renderGovernanceRecommendationCard,
    scrollToBpWorkbench,
    enhanceFinetuneGovernancePanel,
  };

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', init);
    } else {
      init();
    }
  }
})(typeof window !== 'undefined' ? window : globalThis);
