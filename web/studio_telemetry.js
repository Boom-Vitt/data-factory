/* PanyaForge Studio v0.6 — Live Brain Telemetry, Self-Heal & MemShift Stale Repair Panel */
(function (global) {
  'use strict';

  const PF = (global.PF = global.PF || {});

  const state = {
    initialized: false,
    loadedOnce: false,
    busy: new Set(),
    refreshPromise: null,
    repairingIds: new Set(),
    data: null,
    healState: null, // { dryRun: boolean, report: object }
    status: null, // { kind: 'info'|'warn'|'error', key: string, fallback: string, vars?: object }
  };

  function byId(id) {
    return typeof document !== 'undefined' ? document.getElementById(id) : null;
  }

  function clearChildren(el) {
    if (!el) return;
    while (el.firstChild) {
      el.removeChild(el.firstChild);
    }
  }

  function t(key, fallback, vars) {
    if (typeof PF.t === 'function') {
      return PF.t(key, fallback, vars);
    }
    let text = typeof fallback === 'string' ? fallback : String(key);
    if (vars && typeof vars === 'object') {
      text = text.replace(/\{(\w+)\}/g, (match, name) =>
        Object.prototype.hasOwnProperty.call(vars, name) ? String(vars[name]) : match
      );
    }
    return text;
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

  function safeInt(val, fallback) {
    const n = Number(val);
    if (Number.isFinite(n)) return Math.round(n);
    return Number.isFinite(fallback) ? fallback : 0;
  }

  function fmtInt(val) {
    return safeInt(val, 0).toLocaleString();
  }

  function fmtPercent(ratio) {
    const n = Number(ratio);
    if (!Number.isFinite(n)) return '—';
    const pct = n <= 1 && n >= 0 ? n * 100 : n;
    const clamped = Math.max(0, Math.min(100, pct));
    return clamped.toFixed(1) + '%';
  }

  function errMessage(err) {
    if (!err) return 'Unknown error';
    if (typeof err === 'string') return err;
    if (err.message !== undefined && err.message !== null) return String(err.message);
    return String(err);
  }

  async function apiJson(path, opts) {
    if (typeof PF.api === 'function') {
      return PF.api(path, opts);
    }
    const options = Object.assign({ headers: {} }, opts || {});
    const headers = Object.assign({ Accept: 'application/json' }, options.headers || {});
    if (options.body !== undefined && typeof options.body === 'object' && options.body !== null) {
      headers['Content-Type'] = 'application/json';
      options.body = JSON.stringify(options.body);
    }
    options.headers = headers;
    const res = await fetch(path, options);
    const raw = res.status === 204 ? '' : await res.text();
    let parsed = null;
    if (raw) {
      try {
        parsed = JSON.parse(raw);
      } catch (_parseErr) {
        parsed = { raw };
      }
    }
    if (!res.ok) {
      const msg =
        (parsed && typeof parsed === 'object' && (parsed.error || parsed.message || parsed.detail)) ||
        'HTTP ' + res.status;
      const err = new Error(String(msg));
      err.status = res.status;
      err.data = parsed;
      throw err;
    }
    return parsed;
  }

  function setStatus(kind, key, fallback, vars) {
    if (!key) {
      state.status = null;
    } else {
      state.status = { kind: kind || 'info', key, fallback: fallback || '', vars: vars || null };
    }
    renderStatusBanner();
  }

  function handleRequestError(err) {
    const status = err && typeof err.status === 'number' ? err.status : 0;
    if (status === 401 || status === 403) {
      setStatus(
        'warn',
        'telemetry_status_auth',
        'Read-only or guest session (HTTP {status}) — telemetry requires authorized access.',
        { status }
      );
      return;
    }
    if (status === 0 || status === 404 || status === 502 || status === 503) {
      setStatus(
        'info',
        'telemetry_status_offline',
        'Telemetry unavailable — local server unreachable or endpoint offline.'
      );
      return;
    }
    setStatus('error', 'telemetry_status_error', 'Telemetry request failed: {error}', {
      error: errMessage(err),
    });
  }

  function setActionBusy(opKey, btnId, busy) {
    if (busy) {
      state.busy.add(opKey);
    } else {
      state.busy.delete(opKey);
    }
    const btn = byId(btnId);
    if (!btn) return;
    btn.disabled = busy;
    if (busy) {
      btn.setAttribute('aria-busy', 'true');
      btn.textContent = t('telemetry_btn_working', 'Working…');
    } else {
      btn.removeAttribute('aria-busy');
      const i18nKey = btn.getAttribute('data-i18n');
      if (i18nKey) {
        btn.textContent = t(i18nKey, btn.textContent);
      }
    }
  }

  function renderStatusBanner() {
    const banner = byId('telemetry-status-banner');
    if (!banner) return;
    banner.classList.remove('is-warn', 'is-error');
    if (!state.status) {
      banner.hidden = true;
      banner.textContent = '';
      return;
    }
    banner.hidden = false;
    if (state.status.kind === 'warn') banner.classList.add('is-warn');
    if (state.status.kind === 'error') banner.classList.add('is-error');
    banner.textContent = t(state.status.key, state.status.fallback, state.status.vars);
  }

  function gradeClassFor(grade) {
    const g = String(grade || '').trim().toUpperCase();
    if (g === 'A') return 'telemetry-grade-a';
    if (g === 'B') return 'telemetry-grade-b';
    if (g === 'C') return 'telemetry-grade-c';
    if (g === 'D') return 'telemetry-grade-d';
    if (g === 'F') return 'telemetry-grade-f';
    return 'telemetry-grade-unknown';
  }

  function renderSummary() {
    const data = state.data;
    const scoreEl = byId('telemetry-health-score');
    const gradeEl = byId('telemetry-health-grade');
    const memMetaEl = byId('telemetry-memories-meta');
    const kvHitEl = byId('telemetry-kv-hit');
    const kvMetaEl = byId('telemetry-kv-meta');
    const staleCountEl = byId('telemetry-stale-count');
    const staleCardEl = byId('telemetry-card-stale');
    const issuesMetaEl = byId('telemetry-issues-meta');
    const falsifiedCountEl = byId('telemetry-falsified-count');
    const providersMetaEl = byId('telemetry-providers-meta');

    if (!data) {
      if (scoreEl) scoreEl.textContent = '—';
      if (gradeEl) {
        gradeEl.textContent = '—';
        gradeEl.className = 'telemetry-grade-badge telemetry-grade-unknown';
      }
      if (memMetaEl) memMetaEl.textContent = '—';
      if (kvHitEl) kvHitEl.textContent = '—';
      if (kvMetaEl) kvMetaEl.textContent = '—';
      if (staleCountEl) staleCountEl.textContent = '0';
      if (staleCardEl) staleCardEl.classList.remove('is-warn');
      if (issuesMetaEl) issuesMetaEl.textContent = '—';
      if (falsifiedCountEl) falsifiedCountEl.textContent = '0';
      if (providersMetaEl) providersMetaEl.textContent = '—';
      return;
    }

    const score = safeInt(data.health_score, 0);
    const grade = data.health_grade ? String(data.health_grade).trim().toUpperCase() : '—';
    const activeMem = safeInt(data.active_memories, 0);
    const totalMem = safeInt(data.total_memories, 0);

    if (scoreEl) scoreEl.textContent = score + ' / 100';
    if (gradeEl) {
      gradeEl.textContent = grade;
      gradeEl.className = 'telemetry-grade-badge ' + gradeClassFor(grade);
    }
    if (memMetaEl) {
      memMetaEl.textContent = t('telemetry_memories_meta', '{active} / {total} active memories', {
        active: fmtInt(activeMem),
        total: fmtInt(totalMem),
      });
    }

    const kv = data.kv_cache && typeof data.kv_cache === 'object' ? data.kv_cache : null;
    const sessions = kv ? safeInt(kv.active_sessions, 0) : 0;
    const prefixTokens = kv ? safeInt(kv.total_prefix_tokens, 0) : 0;
    if (kvHitEl) {
      kvHitEl.textContent = kv && kv.avg_hit_ratio !== undefined ? fmtPercent(kv.avg_hit_ratio) : '0.0%';
    }
    if (kvMetaEl) {
      kvMetaEl.textContent = t('telemetry_kv_meta', '{sessions} active sessions · {tokens} prefix tokens', {
        sessions: fmtInt(sessions),
        tokens: fmtInt(prefixTokens),
      });
    }

    const staleItems = Array.isArray(data.stale_items) ? data.stale_items : [];
    const staleCount = data.stale_count !== undefined ? safeInt(data.stale_count, staleItems.length) : staleItems.length;
    if (staleCountEl) staleCountEl.textContent = fmtInt(staleCount);
    if (staleCardEl) staleCardEl.classList.toggle('is-warn', staleCount > 0);
    if (issuesMetaEl) {
      issuesMetaEl.textContent = t(
        'telemetry_issues_meta',
        '{contradictions} conflicts · {duplicates} dupes · {expired} expired',
        {
          contradictions: fmtInt(data.contradictions_count),
          duplicates: fmtInt(data.duplicate_clusters_count),
          expired: fmtInt(data.expired_count),
        }
      );
    }

    const falsifiedItems = Array.isArray(data.falsified_items) ? data.falsified_items : [];
    const falsifiedCount =
      data.falsified_count !== undefined
        ? safeInt(data.falsified_count, falsifiedItems.length)
        : falsifiedItems.length;
    if (falsifiedCountEl) falsifiedCountEl.textContent = fmtInt(falsifiedCount);

    if (providersMetaEl) {
      const providers = Array.isArray(data.local_embedding_providers) ? data.local_embedding_providers : [];
      const availableNames = providers
        .filter((p) => p && p.available && p.name)
        .map((p) => String(p.name));
      if (availableNames.length > 0) {
        providersMetaEl.textContent = t('telemetry_providers_online', 'Local embedders: {names}', {
          names: availableNames.join(', '),
        });
      } else {
        providersMetaEl.textContent = t('telemetry_providers_none', 'Local embedders: offline');
      }
    }
  }

  function renderHealFeedback() {
    const box = byId('telemetry-heal-feedback');
    if (!box) return;
    clearChildren(box);
    box.classList.remove('is-dry-run');

    if (!state.healState || !state.healState.report) {
      box.hidden = true;
      return;
    }

    const dryRun = Boolean(state.healState.dryRun);
    const rep = state.healState.report;
    box.hidden = false;
    if (dryRun) box.classList.add('is-dry-run');

    const summaryEl = document.createElement('div');
    summaryEl.className = 'telemetry-heal-summary';
    const vars = {
      grade: rep.health_grade ? String(rep.health_grade).toUpperCase() : '—',
      score: safeInt(rep.health_score, 0),
      dupes: fmtInt(rep.duplicates_compacted),
      expired: fmtInt(rep.expired_pruned),
      skills: fmtInt(rep.skills_compiled),
    };
    summaryEl.textContent = dryRun
      ? t(
          'telemetry_audit_done',
          'Dry-Run Audit · Grade {grade} ({score}/100) · {dupes} duplicates · {expired} expired · {skills} skills',
          vars
        )
      : t(
          'telemetry_heal_done',
          'Self-Heal Complete · Grade {grade} ({score}/100) · {dupes} duplicates compacted · {expired} expired pruned · {skills} skills compiled',
          vars
        );
    box.appendChild(summaryEl);

    const recs = Array.isArray(rep.recommendations) ? rep.recommendations.filter(Boolean).slice(0, 5) : [];
    if (recs.length > 0) {
      const listEl = document.createElement('ul');
      listEl.className = 'telemetry-heal-recs';
      recs.forEach((rec) => {
        const li = document.createElement('li');
        li.textContent = String(rec);
        listEl.appendChild(li);
      });
      box.appendChild(listEl);
    }
  }

  function renderStaleQueue() {
    const listEl = byId('telemetry-stale-list');
    const badgeEl = byId('telemetry-stale-badge');
    if (!listEl) return;
    clearChildren(listEl);

    const items = state.data && Array.isArray(state.data.stale_items) ? state.data.stale_items : [];
    const badgeCount =
      state.data && state.data.stale_count !== undefined ? safeInt(state.data.stale_count, items.length) : items.length;
    if (badgeEl) badgeEl.textContent = fmtInt(badgeCount);

    if (items.length === 0) {
      const empty = document.createElement('p');
      empty.className = 'telemetry-empty';
      empty.textContent = t('telemetry_stale_empty', 'All derived memories are fresh and synchronized.');
      listEl.appendChild(empty);
      return;
    }

    items.forEach((item) => {
      if (!item || typeof item !== 'object') return;
      const memId = String(item.memory_id || item.id || '').trim();
      const title = item.title ? String(item.title) : t('telemetry_untitled', '(Untitled memory)');
      const scope = item.scope ? String(item.scope) : '';
      const depKey = item.dependency_key ? String(item.dependency_key) : '';
      const reasons = Array.isArray(item.stale_reasons) ? item.stale_reasons.filter(Boolean) : [];
      const snippets = Array.isArray(item.upstream_current_snippets)
        ? item.upstream_current_snippets.filter(Boolean)
        : [];

      const card = document.createElement('div');
      card.className = 'telemetry-item';

      const head = document.createElement('div');
      head.className = 'telemetry-item-head';

      const titleWrap = document.createElement('div');
      titleWrap.className = 'telemetry-item-title-wrap';

      const titleSpan = document.createElement('span');
      titleSpan.className = 'telemetry-item-title';
      titleSpan.textContent = title;
      titleWrap.appendChild(titleSpan);

      if (scope) {
        const pill = document.createElement('span');
        pill.className = 'telemetry-scope-pill';
        pill.textContent = scope;
        titleWrap.appendChild(pill);
      }

      head.appendChild(titleWrap);

      if (memId) {
        const repairBtn = document.createElement('button');
        repairBtn.type = 'button';
        repairBtn.className = 'btn btn-primary btn-sm telemetry-btn telemetry-repair-btn';
        const isRepairing = state.repairingIds.has(memId);
        repairBtn.disabled = isRepairing || !isLiveMode();
        repairBtn.textContent = isRepairing
          ? t('telemetry_btn_repairing', 'Repairing…')
          : t('telemetry_btn_repair', 'Repair');
        repairBtn.addEventListener('click', () => {
          repairStaleMemory(memId, title);
        });
        head.appendChild(repairBtn);
      }

      card.appendChild(head);

      if (depKey) {
        const depEl = document.createElement('div');
        depEl.className = 'telemetry-item-meta';
        depEl.textContent = t('telemetry_dependency_label', 'Dependency') + ': ' + depKey;
        card.appendChild(depEl);
      }

      if (reasons.length > 0) {
        const reasonEl = document.createElement('div');
        reasonEl.className = 'telemetry-reason';
        reasonEl.textContent = reasons.map(String).join(' · ');
        card.appendChild(reasonEl);
      }

      if (snippets.length > 0) {
        const snippetLabel = document.createElement('div');
        snippetLabel.className = 'telemetry-item-meta';
        snippetLabel.textContent = t('telemetry_upstream_label', 'Upstream context') + ':';
        card.appendChild(snippetLabel);

        const pre = document.createElement('pre');
        pre.className = 'telemetry-snippet';
        pre.textContent = String(snippets[0]);
        card.appendChild(pre);
      }

      listEl.appendChild(card);
    });
  }

  function renderFalsifiedLedger() {
    const listEl = byId('telemetry-falsified-list');
    const badgeEl = byId('telemetry-falsified-badge');
    if (!listEl) return;
    clearChildren(listEl);

    const items = state.data && Array.isArray(state.data.falsified_items) ? state.data.falsified_items : [];
    const badgeCount =
      state.data && state.data.falsified_count !== undefined
        ? safeInt(state.data.falsified_count, items.length)
        : items.length;
    if (badgeEl) badgeEl.textContent = fmtInt(badgeCount);

    if (items.length === 0) {
      const empty = document.createElement('p');
      empty.className = 'telemetry-empty';
      empty.textContent = t('telemetry_falsified_empty', 'No falsified dead-ends recorded.');
      listEl.appendChild(empty);
      return;
    }

    items.forEach((item) => {
      if (!item || typeof item !== 'object') return;
      const title = item.title ? String(item.title) : t('telemetry_untitled', '(Untitled memory)');
      const scope = item.scope ? String(item.scope) : '';
      const reason = item.falsified_reason ? String(item.falsified_reason) : '';

      const card = document.createElement('div');
      card.className = 'telemetry-item';

      const head = document.createElement('div');
      head.className = 'telemetry-item-head';

      const titleWrap = document.createElement('div');
      titleWrap.className = 'telemetry-item-title-wrap';

      const titleSpan = document.createElement('span');
      titleSpan.className = 'telemetry-item-title';
      titleSpan.textContent = title;
      titleWrap.appendChild(titleSpan);

      if (scope) {
        const pill = document.createElement('span');
        pill.className = 'telemetry-scope-pill';
        pill.textContent = scope;
        titleWrap.appendChild(pill);
      }

      head.appendChild(titleWrap);
      card.appendChild(head);

      if (reason) {
        const reasonEl = document.createElement('div');
        reasonEl.className = 'telemetry-reason';
        reasonEl.textContent = t('telemetry_reason_label', 'Reason') + ': ' + reason;
        card.appendChild(reasonEl);
      }

      listEl.appendChild(card);
    });
  }

  function render() {
    renderStatusBanner();
    renderSummary();
    renderHealFeedback();
    renderStaleQueue();
    renderFalsifiedLedger();
  }

  async function refresh() {
    if (!isLiveMode()) {
      setStatus(
        'info',
        'telemetry_status_static',
        'Static snapshot mode — start local server (`panyaforge`) for live telemetry.'
      );
      render();
      return null;
    }
    if (state.refreshPromise) return state.refreshPromise;
    setActionBusy('refresh', 'btn-telemetry-refresh', true);
    state.refreshPromise = (async () => {
      try {
        const data = await apiJson('/api/brain/telemetry', { method: 'GET' });
        state.data = data && typeof data === 'object' ? data : null;
        state.loadedOnce = true;
        setStatus(null);
        render();
        return state.data;
      } catch (err) {
        handleRequestError(err);
        render();
        return null;
      } finally {
        state.refreshPromise = null;
        setActionBusy('refresh', 'btn-telemetry-refresh', false);
      }
    })();
    return state.refreshPromise;
  }

  async function runHeal(dryRun) {
    if (!isLiveMode()) {
      setStatus(
        'info',
        'telemetry_status_static',
        'Static snapshot mode — start local server (`panyaforge`) for live telemetry.'
      );
      return null;
    }
    const isDry = Boolean(dryRun);
    if (!isDry && typeof global.confirm === 'function') {
      const ok = global.confirm(
        t(
          'telemetry_heal_confirm',
          'Run Brain Self-Heal now? This compacts duplicates, prunes expired entries, and compiles skills.'
        )
      );
      if (!ok) return null;
    }

    const opKey = isDry ? 'audit' : 'heal';
    const btnId = isDry ? 'btn-telemetry-audit' : 'btn-telemetry-heal';
    if (state.busy.has(opKey)) return null;

    setActionBusy(opKey, btnId, true);
    try {
      const report = await apiJson('/api/brain/heal', {
        method: 'POST',
        body: {
          dry_run: isDry,
          auto_compact_duplicates: true,
          auto_prune_expired: true,
          auto_compile_skills: true,
        },
      });
      state.healState = { dryRun: isDry, report: report && typeof report === 'object' ? report : {} };
      setStatus(null);
      renderHealFeedback();

      const rep = state.healState.report;
      const vars = {
        grade: rep.health_grade ? String(rep.health_grade).toUpperCase() : '—',
        score: safeInt(rep.health_score, 0),
        dupes: fmtInt(rep.duplicates_compacted),
        expired: fmtInt(rep.expired_pruned),
        skills: fmtInt(rep.skills_compiled),
      };
      toast(
        isDry
          ? t(
              'telemetry_audit_done',
              'Dry-Run Audit · Grade {grade} ({score}/100) · {dupes} duplicates · {expired} expired · {skills} skills',
              vars
            )
          : t(
              'telemetry_heal_done',
              'Self-Heal Complete · Grade {grade} ({score}/100) · {dupes} duplicates compacted · {expired} expired pruned · {skills} skills compiled',
              vars
            ),
        isDry ? 'info' : 'success'
      );

      if (!isDry) {
        await refresh();
      }
      return report;
    } catch (err) {
      handleRequestError(err);
      toast(errMessage(err), 'error');
      return null;
    } finally {
      setActionBusy(opKey, btnId, false);
    }
  }

  async function repairStaleMemory(id, title) {
    const cleanId = String(id || '').trim();
    if (!cleanId) return null;
    if (!isLiveMode()) {
      setStatus(
        'info',
        'telemetry_status_static',
        'Static snapshot mode — start local server (`panyaforge`) for live telemetry.'
      );
      return null;
    }
    if (state.repairingIds.has(cleanId)) return null;

    state.repairingIds.add(cleanId);
    renderStaleQueue();
    try {
      const updated = await apiJson(
        '/api/brain/memories/' + encodeURIComponent(cleanId) + '?repair=true&source_agent=web-studio',
        {
          method: 'PATCH',
          body: {},
        }
      );
      toast(
        t('telemetry_repair_ok', 'Repaired stale memory: {title}', {
          title: title || cleanId,
        }),
        'success'
      );
      await refresh();
      return updated;
    } catch (err) {
      handleRequestError(err);
      toast(
        t('telemetry_repair_err', 'Failed to repair memory: {error}', {
          error: errMessage(err),
        }),
        'error'
      );
      return null;
    } finally {
      state.repairingIds.delete(cleanId);
      renderStaleQueue();
    }
  }

  function isProModeActive() {
    if (typeof document === 'undefined' || !document.documentElement) return false;
    return document.documentElement.getAttribute('data-ux-mode') === 'pro';
  }

  function maybeAutoLoad() {
    if (!isLiveMode() || state.loadedOnce) return;
    const brainTab = byId('tab-brain');
    if (brainTab && brainTab.classList.contains('active') && isProModeActive()) {
      refresh();
    }
  }

  function wireEvents() {
    const refreshBtn = byId('btn-telemetry-refresh');
    if (refreshBtn) refreshBtn.addEventListener('click', () => refresh());

    const auditBtn = byId('btn-telemetry-audit');
    if (auditBtn) auditBtn.addEventListener('click', () => runHeal(true));

    const healBtn = byId('btn-telemetry-heal');
    if (healBtn) healBtn.addEventListener('click', () => runHeal(false));

    if (typeof PF.onTab === 'function') {
      PF.onTab('tab-brain', () => {
        if (isLiveMode() && isProModeActive() && !state.loadedOnce) {
          refresh();
        }
      });
    }

    const onLangChange = () => render();
    global.addEventListener('pf:langchange', onLangChange);
    if (typeof document !== 'undefined') {
      document.addEventListener('pf:langchange', onLangChange);
      document.addEventListener('click', (ev) => {
        const target = ev && ev.target && ev.target.closest ? ev.target.closest('[data-ux-mode="pro"], [data-switch-ux-mode="pro"]') : null;
        if (target) {
          setTimeout(() => maybeAutoLoad(), 40);
        }
      });
    }

    const onLiveChange = () => {
      if (isLiveMode()) {
        setStatus(null);
        maybeAutoLoad();
      } else {
        setStatus(
          'info',
          'telemetry_status_static',
          'Static snapshot mode — start local server (`panyaforge`) for live telemetry.'
        );
      }
      render();
    };
    global.addEventListener('pf:livemode', onLiveChange);
    global.addEventListener('pf:livechange', onLiveChange);
  }

  function init() {
    if (state.initialized) return;
    if (!byId('brain-telemetry-panel')) return;
    state.initialized = true;
    wireEvents();
    if (!isLiveMode()) {
      setStatus(
        'info',
        'telemetry_status_static',
        'Static snapshot mode — start local server (`panyaforge`) for live telemetry.'
      );
    }
    render();
    maybeAutoLoad();
  }

  PF.telemetry = {
    init,
    refresh,
    runHeal,
    repairStaleMemory,
    render,
  };

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', init);
    } else {
      init();
    }
  }
})(typeof window !== 'undefined' ? window : globalThis);
