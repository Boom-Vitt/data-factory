/* PanyaForge — 3D Isometric Factory Controller, Tab Router, Theme/Lang Switcher,
 * Live Server Detector & Overview Refresher
 */
(function (global) {
  'use strict';

  const PF = (global.PF = global.PF || {});

  const VIEW_STORAGE_KEY = 'pf_view';
  const THEME_STORAGE_KEY = 'panyaforge_theme';
  const LANG_STORAGE_KEY = 'panyaforge_lang';

  const DEFAULT_RZ = 40;
  const DEFAULT_RX = 58;
  const MIN_RX = 30;
  const MAX_RX = 80;
  const KEY_STEP_RZ = 15;
  const KEY_STEP_RX = 5;
  const DEFAULT_FIT = 960;
  const THEMES = ['auto', 'dark', 'light'];

  const PAINTS = [
    '#2f7d6b',
    '#2b5fa8',
    '#a63f2b',
    '#6a5a9c',
    '#b07a1e',
    '#1f7f8c',
    '#8a3f6b',
    '#55626e',
  ];

  const AGENT_NAMES = {
    'claude-code': 'Claude Code',
    codex: 'Codex',
    gemini: 'Gemini CLI',
    antigravity: 'Antigravity',
    chatgpt: 'ChatGPT',
    'claude-chat': 'Claude chat',
    grok: 'Grok',
    cowork: 'Cowork',
    cursor: 'Cursor',
    opencode: 'OpenCode',
    windsurf: 'Windsurf',
    ollama: 'Ollama',
  };

  let rz = DEFAULT_RZ;
  let rx = DEFAULT_RX;
  let currentTheme = 'auto';
  let activeTabId = 'tab-factory';
  let lastOverview = null;
  let lastCapabilities = null;
  let initialized = false;
  let isCollecting = false;
  let beyondPaperTelemetry = null;
  let beyondPaperPulseTimer = null;

  // --- Safe Helpers (delegate to window.PF from i18n.js when available) ----

  function esc(value) {
    if (typeof PF.esc === 'function') return PF.esc(value);
    if (value === null || value === undefined) return '';
    return String(value).replace(/[&<>"']/g, (ch) => {
      switch (ch) {
        case '&':
          return '&amp;';
        case '<':
          return '&lt;';
        case '>':
          return '&gt;';
        case '"':
          return '&quot;';
        case "'":
          return '&#39;';
        default:
          return ch;
      }
    });
  }

  function getLang() {
    if (typeof PF.getLang === 'function') {
      return PF.getLang() === 'th' ? 'th' : 'en';
    }
    try {
      const saved = global.localStorage && global.localStorage.getItem(LANG_STORAGE_KEY);
      if (saved === 'th' || saved === 'en') return saved;
    } catch (_err) {
      // Ignore storage access failures.
    }
    return document.documentElement && document.documentElement.lang === 'th' ? 'th' : 'en';
  }

  function notify(message, kind) {
    if (typeof PF.toast === 'function') {
      PF.toast(message, kind);
    }
  }

  function fmtInt(value) {
    const n = Number(value);
    if (!Number.isFinite(n)) return '0';
    try {
      return new Intl.NumberFormat(getLang() === 'th' ? 'th-TH' : 'en-US').format(Math.round(n));
    } catch (_err) {
      return String(Math.round(n));
    }
  }

  function agentDisplayName(source) {
    const key = String(source || '').trim().toLowerCase();
    return AGENT_NAMES[key] || String(source || 'Unknown');
  }

  function dispatchEvent(name, detail) {
    if (typeof CustomEvent !== 'function') return;
    try {
      global.dispatchEvent(new CustomEvent(name, { detail }));
    } catch (_err) {
      // Ignore event dispatch issues in non-browser harnesses.
    }
  }

  async function requestJson(url, opts) {
    const options = Object.assign({ method: 'GET' }, opts || {});
    const headers = Object.assign({ Accept: 'application/json' }, options.headers || {});
    if (options.body !== undefined && typeof options.body !== 'string') {
      headers['Content-Type'] = headers['Content-Type'] || 'application/json';
      options.body = JSON.stringify(options.body);
    }
    options.headers = headers;

    const res = await fetch(url, options);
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
      const msg = (data && (data.error || data.message)) || `HTTP ${res.status}`;
      const err = new Error(msg);
      err.status = res.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  // --- 1. 3D Isometric Factory Floor & Relative Timestamps -----------------

  function loadSavedView() {
    try {
      const raw = global.sessionStorage && global.sessionStorage.getItem(VIEW_STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length >= 2) {
        const nextRz = Number(parsed[0]);
        const nextRx = Number(parsed[1]);
        if (Number.isFinite(nextRz)) rz = nextRz;
        if (Number.isFinite(nextRx)) rx = Math.max(MIN_RX, Math.min(MAX_RX, nextRx));
      } else if (parsed && typeof parsed === 'object') {
        const nextRz = Number(parsed.rz);
        const nextRx = Number(parsed.rx);
        if (Number.isFinite(nextRz)) rz = nextRz;
        if (Number.isFinite(nextRx)) rx = Math.max(MIN_RX, Math.min(MAX_RX, nextRx));
      }
    } catch (_err) {
      // Ignore malformed sessionStorage state.
    }
  }

  function applyView() {
    const rootStyle = document.documentElement && document.documentElement.style;
    if (rootStyle) {
      rootStyle.setProperty('--rz', `${rz}deg`);
      rootStyle.setProperty('--rx', `${rx}deg`);
    }
    try {
      if (global.sessionStorage) {
        global.sessionStorage.setItem(VIEW_STORAGE_KEY, JSON.stringify([rz, rx]));
      }
    } catch (_err) {
      // Ignore storage quota/private-mode errors.
    }
  }

  function fitStage() {
    const stage = document.querySelector('.stage');
    if (!stage || !document.documentElement) return;
    const width = stage.clientWidth;
    if (!width || width <= 0) return;
    const rawFit = Number(stage.dataset.fit);
    const fitBase = Number.isFinite(rawFit) && rawFit > 0 ? rawFit : DEFAULT_FIT;
    const scale = Math.min(1, width / fitBase);
    document.documentElement.style.setProperty('--s', String(scale));
  }

  const CLICK_MOVE_THRESHOLD_PX = 6;

  function resolveStageClickTab(target) {
    const el = target && target.nodeType === 3 ? target.parentElement : target;
    if (!el || typeof el.closest !== 'function') return '';
    if (el.closest('.brain-vault, .brain-core, .brain-shard')) {
      return 'tab-brain';
    }
    const tag = el.closest('.tag');
    if (tag) {
      const text = tag.textContent || '';
      if (text.includes('Second Brain')) return 'tab-brain';
      if (text.includes('HF Model Dock')) return 'tab-hf';
      if (text.includes('Serving Bay')) return 'tab-deploy';
    }
    return '';
  }

  function initFactory3D() {
    loadSavedView();
    applyView();
    fitStage();

    const stage = document.querySelector('.stage');
    if (stage && !stage.dataset.pfStageBound) {
      stage.dataset.pfStageBound = '1';

      if (!stage.hasAttribute('tabindex')) {
        stage.setAttribute('tabindex', '0');
      }
      if (!stage.hasAttribute('aria-keyshortcuts')) {
        stage.setAttribute('aria-keyshortcuts', 'ArrowLeft ArrowRight ArrowUp ArrowDown 0 R');
      }

      if (typeof stage.querySelectorAll === 'function') {
        stage.querySelectorAll('.brain-vault, .brain-core, .brain-shard, .tag').forEach((el) => {
          if (resolveStageClickTab(el) && el.style) {
            el.style.cursor = 'pointer';
          }
        });
      }

      stage.addEventListener('pointerdown', (e) => {
        if (e.pointerType === 'mouse' && e.button !== 0) return;
        const downTarget = e.target;
        const startX = e.clientX;
        const startY = e.clientY;
        let lastX = startX;
        let lastY = startY;
        let movedPx = 0;

        try {
          stage.setPointerCapture(e.pointerId);
        } catch (_err) {
          // Pointer capture may fail for synthetic events.
        }

        const isSamePointer = (ev) =>
          e.pointerId === undefined ||
          !ev ||
          ev.pointerId === undefined ||
          ev.pointerId === e.pointerId;

        const onMove = (m) => {
          if (!isSamePointer(m)) return;
          const dx = m.clientX - startX;
          const dy = m.clientY - startY;
          if (Number.isFinite(dx) && Number.isFinite(dy)) {
            movedPx = Math.max(movedPx, Math.hypot(dx, dy));
          }
          rz -= (m.clientX - lastX) * 0.4;
          rx = Math.max(MIN_RX, Math.min(MAX_RX, rx - (m.clientY - lastY) * 0.3));
          lastX = m.clientX;
          lastY = m.clientY;
          applyView();
        };

        const cleanup = () => {
          stage.removeEventListener('pointermove', onMove);
          stage.removeEventListener('pointerup', onUp);
          stage.removeEventListener('pointercancel', onCancel);
        };

        const onUp = (u) => {
          if (!isSamePointer(u)) return;
          cleanup();
          if (
            u &&
            Number.isFinite(u.clientX) &&
            Number.isFinite(u.clientY) &&
            Number.isFinite(startX) &&
            Number.isFinite(startY)
          ) {
            const dx = u.clientX - startX;
            const dy = u.clientY - startY;
            movedPx = Math.max(movedPx, Math.hypot(dx, dy));
          }
          if (movedPx < CLICK_MOVE_THRESHOLD_PX) {
            const targetTab =
              resolveStageClickTab(downTarget) ||
              (u && u.target !== stage ? resolveStageClickTab(u.target) : '');
            if (targetTab) {
              switchTab(targetTab);
            }
          }
        };

        const onCancel = (c) => {
          if (!isSamePointer(c)) return;
          cleanup();
        };

        stage.addEventListener('pointermove', onMove);
        stage.addEventListener('pointerup', onUp);
        stage.addEventListener('pointercancel', onCancel);
      });

      stage.addEventListener('keydown', (e) => {
        if (e.ctrlKey || e.metaKey || e.altKey) return;
        let handled = true;
        switch (e.key) {
          case 'ArrowLeft':
            rz -= KEY_STEP_RZ;
            break;
          case 'ArrowRight':
            rz += KEY_STEP_RZ;
            break;
          case 'ArrowUp':
            rx = Math.min(MAX_RX, rx + KEY_STEP_RX);
            break;
          case 'ArrowDown':
            rx = Math.max(MIN_RX, rx - KEY_STEP_RX);
            break;
          case '0':
          case 'r':
          case 'R':
            rz = DEFAULT_RZ;
            rx = DEFAULT_RX;
            break;
          default:
            handled = false;
            break;
        }
        if (handled) {
          e.preventDefault();
          applyView();
        }
      });
    }

    document.querySelectorAll('.ctl button[data-d]').forEach((btn) => {
      if (btn.dataset.pfCtlBound) return;
      btn.dataset.pfCtlBound = '1';
      btn.addEventListener('click', () => {
        const delta = Number(btn.dataset.d);
        if (Number.isFinite(delta) && delta !== 0) {
          rz += delta;
        } else {
          rz = DEFAULT_RZ;
          rx = DEFAULT_RX;
        }
        applyView();
      });
    });

    global.addEventListener('resize', fitStage);
  }

  function toNonNegInt(value) {
    const n = Number(value);
    return Number.isFinite(n) && n > 0 ? Math.floor(n) : 0;
  }

  function highlightBeyondPaper(stats) {
    if (!initialized || typeof document === 'undefined' || !stats || typeof stats !== 'object') {
      return null;
    }

    const rawScore = stats.latest_benchmark_score;
    const parsedScore =
      rawScore === null || rawScore === undefined || rawScore === '' ? null : Number(rawScore);
    const nextState = {
      blackboard_open: toNonNegInt(stats.blackboard_open),
      skills_count: toNonNegInt(stats.skills_count),
      flywheel_cycles: toNonNegInt(stats.flywheel_cycles),
      latest_benchmark_score:
        parsedScore !== null && Number.isFinite(parsedScore) ? parsedScore : null,
      updated_at: Date.now(),
    };
    beyondPaperTelemetry = nextState;

    const stage =
      typeof document.querySelector === 'function' ? document.querySelector('.stage') : null;
    if (!stage) return nextState;

    if (stage.dataset) {
      stage.dataset.bpBlackboard = String(nextState.blackboard_open);
      stage.dataset.bpSkills = String(nextState.skills_count);
      stage.dataset.bpFlywheel = String(nextState.flywheel_cycles);
      if (nextState.latest_benchmark_score !== null) {
        stage.dataset.bpScore = String(nextState.latest_benchmark_score);
      } else {
        delete stage.dataset.bpScore;
      }
    }

    const hasActivity =
      nextState.blackboard_open > 0 ||
      nextState.skills_count > 0 ||
      nextState.flywheel_cycles > 0 ||
      nextState.latest_benchmark_score !== null;

    if (!hasActivity || activeTabId !== 'tab-factory' || !(stage.clientWidth > 0)) {
      return nextState;
    }

    if (stage.dataset && typeof setTimeout === 'function') {
      stage.dataset.bpPulse = '1';
      if (beyondPaperPulseTimer !== null && typeof clearTimeout === 'function') {
        clearTimeout(beyondPaperPulseTimer);
      }
      beyondPaperPulseTimer = setTimeout(() => {
        beyondPaperPulseTimer = null;
        if (stage.dataset) {
          delete stage.dataset.bpPulse;
        }
      }, 950);
    }

    let reducedMotion = false;
    try {
      const mq =
        typeof global.matchMedia === 'function'
          ? global.matchMedia('(prefers-reduced-motion: reduce)')
          : null;
      reducedMotion = Boolean(mq && mq.matches);
    } catch (_err) {
      reducedMotion = false;
    }
    if (reducedMotion) return nextState;

    const cores =
      typeof stage.querySelectorAll === 'function'
        ? stage.querySelectorAll('.brain-core .t, .brain-vault .t')
        : [];
    const pulseTargets = cores && cores.length > 0 ? cores : [stage];
    pulseTargets.forEach((el) => {
      if (!el || typeof el.animate !== 'function') return;
      try {
        el.animate(
          [
            {
              boxShadow: 'inset 0 0 0 1px var(--accent), 0 0 14px var(--accent-soft)',
              filter: 'brightness(1)',
            },
            {
              boxShadow: 'inset 0 0 0 2px var(--ok), 0 0 28px var(--ok)',
              filter: 'brightness(1.18)',
            },
            {
              boxShadow: 'inset 0 0 0 1px var(--accent), 0 0 14px var(--accent-soft)',
              filter: 'brightness(1)',
            },
          ],
          { duration: 900, easing: 'ease-out' }
        );
      } catch (_err) {
        // Ignore animation failures in headless or restricted runtimes.
      }
    });

    return nextState;
  }

  function parseTimestampToSec(raw) {
    if (raw === null || raw === undefined) return null;
    const str = String(raw).trim();
    if (!str) return null;
    if (/^-?\d+(\.\d+)?$/.test(str)) {
      const num = Number(str);
      if (!Number.isFinite(num)) return null;
      return Math.abs(num) > 1e12 ? num / 1000 : num;
    }
    const ms = Date.parse(str);
    return Number.isFinite(ms) ? ms / 1000 : null;
  }

  function formatRelativeTimes(root) {
    const scope = root && typeof root.querySelectorAll === 'function' ? root : document;
    const lang = getLang();
    const rtf =
      typeof Intl !== 'undefined' && typeof Intl.RelativeTimeFormat === 'function'
        ? new Intl.RelativeTimeFormat(lang, { numeric: 'auto' })
        : null;

    scope.querySelectorAll('[data-t]').forEach((el) => {
      const sec = parseTimestampToSec(el.dataset.t);
      if (sec === null) return;

      if (!el.dataset.tOrig) {
        const fallbackText =
          el.getAttribute('title') ||
          el.textContent.trim() ||
          new Date(sec * 1000).toLocaleString(lang === 'th' ? 'th-TH' : 'en-US');
        el.dataset.tOrig = fallbackText;
      }
      el.title = el.dataset.tOrig;

      if (!rtf) return;

      const diffSec = sec - Date.now() / 1000;
      const absSec = Math.abs(diffSec);

      let value;
      let unit;
      if (absSec < 60) {
        value = diffSec;
        unit = 'second';
      } else if (absSec < 3600) {
        value = diffSec / 60;
        unit = 'minute';
      } else if (absSec < 86400) {
        value = diffSec / 3600;
        unit = 'hour';
      } else if (absSec < 86400 * 30) {
        value = diffSec / 86400;
        unit = 'day';
      } else if (absSec < 86400 * 365) {
        value = diffSec / (86400 * 30);
        unit = 'month';
      } else {
        value = diffSec / (86400 * 365);
        unit = 'year';
      }

      el.textContent = rtf.format(Math.round(value), unit);
    });
  }

  // --- 2. Theme Switcher (#btn-theme-toggle) -------------------------------

  function readSavedTheme() {
    try {
      const saved = global.localStorage && global.localStorage.getItem(THEME_STORAGE_KEY);
      if (THEMES.includes(saved)) return saved;
    } catch (_err) {
      // Ignore storage access errors.
    }
    return 'auto';
  }

  function updateThemeButton() {
    const btn = document.getElementById('btn-theme-toggle');
    if (!btn) return;
    const isTh = getLang() === 'th';
    const labels = isTh
      ? { auto: '◐ อัตโนมัติ', dark: '☾ มืด', light: '☀ สว่าง' }
      : { auto: '◐ Auto', dark: '☾ Dark', light: '☀ Light' };
    const nextTheme = THEMES[(THEMES.indexOf(currentTheme) + 1) % THEMES.length];
    btn.textContent = labels[currentTheme] || labels.auto;
    btn.dataset.theme = currentTheme;
    btn.setAttribute(
      'title',
      isTh
        ? `ธีมปัจจุบัน: ${currentTheme} (คลิกเพื่อสลับเป็น ${nextTheme})`
        : `Current theme: ${currentTheme} (click to switch to ${nextTheme})`
    );
    btn.setAttribute('aria-label', btn.getAttribute('title'));
  }

  function setTheme(theme) {
    const normalized = THEMES.includes(theme) ? theme : 'auto';
    currentTheme = normalized;
    if (document.documentElement) {
      document.documentElement.dataset.theme = normalized;
    }
    try {
      if (global.localStorage) {
        global.localStorage.setItem(THEME_STORAGE_KEY, normalized);
      }
    } catch (_err) {
      // Ignore storage errors.
    }
    updateThemeButton();
    dispatchEvent('pf:themechange', { theme: normalized });
    return normalized;
  }

  function cycleTheme() {
    const idx = THEMES.indexOf(currentTheme);
    const next = THEMES[(idx + 1) % THEMES.length];
    return setTheme(next);
  }

  function initThemeSwitcher() {
    setTheme(readSavedTheme());
    const btn = document.getElementById('btn-theme-toggle');
    if (btn && !btn.dataset.pfThemeBound) {
      btn.dataset.pfThemeBound = '1';
      btn.addEventListener('click', () => {
        cycleTheme();
      });
    }
  }

  // --- 3. Language Toggle (#btn-lang-toggle) -------------------------------

  function updateLangButton() {
    const btn = document.getElementById('btn-lang-toggle');
    if (!btn) return;
    const lang = getLang();
    const isTh = lang === 'th';
    // Show the opposite language as the toggle action label ('EN' when Thai, 'ไทย' when English)
    btn.textContent = isTh ? 'EN' : 'ไทย';
    btn.dataset.lang = lang;
    const tip = isTh ? 'Switch to English' : 'สลับเป็นภาษาไทย';
    btn.setAttribute('title', tip);
    btn.setAttribute('aria-label', tip);
  }

  function handleLanguageChanged() {
    updateLangButton();
    updateThemeButton();
    updateConnBadge();
    formatRelativeTimes(document);
    if (lastOverview) {
      renderOverview(lastOverview);
    }
  }

  function initLangToggle() {
    updateLangButton();

    const btn = document.getElementById('btn-lang-toggle');
    if (btn && !btn.dataset.pfLangBound) {
      btn.dataset.pfLangBound = '1';
      btn.addEventListener('click', () => {
        const nextLang = getLang() === 'th' ? 'en' : 'th';
        let eventSeen = false;
        const detectEvent = () => {
          eventSeen = true;
        };
        global.addEventListener('pf:langchange', detectEvent, { once: true });

        if (typeof PF.setLang === 'function') {
          PF.setLang(nextLang);
        } else {
          try {
            if (global.localStorage) {
              global.localStorage.setItem(LANG_STORAGE_KEY, nextLang);
            }
          } catch (_err) {
            // Ignore storage errors.
          }
          if (document.documentElement) {
            document.documentElement.lang = nextLang;
          }
        }

        global.removeEventListener('pf:langchange', detectEvent);
        if (!eventSeen) {
          dispatchEvent('pf:langchange', { lang: nextLang });
        }
      });
    }

    global.addEventListener('pf:langchange', handleLanguageChanged);
  }

  // --- 4. Tab Navigation (PF.switchTab) ------------------------------------

  function resolveTabId(rawTabId) {
    if (!rawTabId) return '';
    const cleaned = String(rawTabId).trim().replace(/^#/, '');
    if (!cleaned) return '';

    const exact = document.getElementById(cleaned);
    if (exact && exact.classList.contains('tab-panel')) {
      return exact.id;
    }

    const prefixed = cleaned.startsWith('tab-') ? cleaned : `tab-${cleaned}`;
    const byPrefix = document.getElementById(prefixed);
    if (byPrefix && byPrefix.classList.contains('tab-panel')) {
      return byPrefix.id;
    }

    const byData = Array.from(document.querySelectorAll('.tab-panel')).find(
      (panel) => panel.dataset && panel.dataset.tab === cleaned
    );
    if (byData && byData.id) {
      return byData.id;
    }

    return '';
  }

  function switchTab(tabId, opts) {
    const resolved = resolveTabId(tabId);
    if (!resolved) return false;

    const options = opts || {};
    const prevTabId = activeTabId;
    activeTabId = resolved;
    PF.activeTab = resolved;

    const shortId = resolved.replace(/^tab-/, '');

    document.querySelectorAll('.tab-btn').forEach((btn) => {
      const target =
        resolveTabId(btn.dataset.tab || btn.getAttribute('aria-controls') || btn.getAttribute('href')) ||
        btn.dataset.tab;
      const isMatch = target === resolved || target === shortId;
      btn.classList.toggle('active', isMatch);
      btn.setAttribute('aria-selected', isMatch ? 'true' : 'false');
      btn.tabIndex = isMatch ? 0 : -1;
    });

    document.querySelectorAll('.tab-panel').forEach((panel) => {
      const isMatch = panel.id === resolved;
      panel.classList.toggle('active', isMatch);
      panel.hidden = !isMatch;
      panel.style.display = isMatch ? '' : 'none';
    });

    if (options.updateHash !== false) {
      const targetHash = `#${resolved}`;
      if (global.location && global.location.hash !== targetHash) {
        try {
          if (global.history && typeof global.history.replaceState === 'function') {
            global.history.replaceState(null, '', targetHash);
          } else {
            global.location.hash = targetHash;
          }
        } catch (_err) {
          // Ignore restricted history/hash updates (e.g. opaque origins).
        }
      }
    }

    if (resolved === 'tab-factory') {
      if (typeof global.requestAnimationFrame === 'function') {
        global.requestAnimationFrame(fitStage);
      } else {
        fitStage();
      }
    } else if (resolved === 'tab-brain') {
      try {
        if (PF.governance && typeof PF.governance.refresh === 'function') {
          PF.governance.refresh();
        }
      } catch (_err) {
        // Ignore governance refresh failures during tab switch.
      }
    }

    dispatchEvent('pf:tabchange', {
      tabId: resolved,
      shortId,
      prevTabId,
    });

    return true;
  }

  function initTabs() {
    const tabBtns = Array.from(document.querySelectorAll('.tab-btn'));

    tabBtns.forEach((btn) => {
      if (btn.dataset.pfTabBound) return;
      btn.dataset.pfTabBound = '1';

      btn.addEventListener('click', () => {
        const target = btn.dataset.tab || btn.getAttribute('aria-controls');
        if (target) switchTab(target);
      });

      btn.addEventListener('keydown', (e) => {
        if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
        e.preventDefault();
        const idx = tabBtns.indexOf(btn);
        let nextIdx = idx;
        if (e.key === 'ArrowRight') nextIdx = (idx + 1) % tabBtns.length;
        else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + tabBtns.length) % tabBtns.length;
        else if (e.key === 'Home') nextIdx = 0;
        else if (e.key === 'End') nextIdx = tabBtns.length - 1;
        const nextBtn = tabBtns[nextIdx];
        if (nextBtn) {
          nextBtn.focus();
          const target = nextBtn.dataset.tab || nextBtn.getAttribute('aria-controls');
          if (target) switchTab(target);
        }
      });
    });

    global.addEventListener('hashchange', () => {
      const fromHash = resolveTabId(global.location && global.location.hash);
      if (fromHash && fromHash !== activeTabId) {
        switchTab(fromHash, { updateHash: false });
      }
    });

    // Restore initial tab from URL hash if valid, otherwise sync active default tab
    const hashTab = resolveTabId(global.location && global.location.hash);
    if (hashTab) {
      switchTab(hashTab, { updateHash: false });
    } else {
      const activeBtn = document.querySelector('.tab-btn.active');
      const fallbackTab =
        resolveTabId(activeBtn && (activeBtn.dataset.tab || activeBtn.getAttribute('aria-controls'))) ||
        resolveTabId('tab-factory');
      if (fallbackTab) {
        switchTab(fallbackTab, { updateHash: false });
      }
    }
  }

  // --- 5. Live Server Detection, Top-Bar Collect & Overview Refresher ------

  function formatCapabilitiesTooltip(caps, isTh) {
    if (!caps || typeof caps !== 'object') return '';
    const mcp = caps.mcp && typeof caps.mcp === 'object' ? caps.mcp : null;
    const gov = caps.governance && typeof caps.governance === 'object' ? caps.governance : null;
    if (!mcp || !gov) return '';

    const parts = [];
    if (mcp.tools_count !== undefined && Number.isFinite(Number(mcp.tools_count))) {
      parts.push(`${Math.round(Number(mcp.tools_count))} tools`);
    }
    if (mcp.resources_count !== undefined && Number.isFinite(Number(mcp.resources_count))) {
      parts.push(`${Math.round(Number(mcp.resources_count))} resources`);
    }
    if (mcp.prompts_count !== undefined && Number.isFinite(Number(mcp.prompts_count))) {
      parts.push(`${Math.round(Number(mcp.prompts_count))} prompts`);
    }
    if (parts.length === 0) return '';

    if (gov.scoped_guest_tokens !== false) {
      parts.push('Scoped Auth');
    }

    const base = isTh
      ? 'เชื่อมต่อเซิร์ฟเวอร์ PanyaForge ในเครื่องแล้ว'
      : 'Connected to local PanyaForge server';
    return `${base} — MCP: ${parts.join(' · ')}`;
  }

  function updateConnBadge() {
    const badge = document.getElementById('conn-badge');
    if (!badge) return;
    const isLive = PF.liveMode === true;
    const isTh = getLang() === 'th';

    badge.classList.add('badge');
    badge.classList.toggle('badge-live', isLive);
    badge.classList.toggle('badge-static', !isLive);
    badge.classList.toggle('live', isLive);
    badge.classList.toggle('static', !isLive);
    badge.dataset.mode = isLive ? 'live' : 'static';
    badge.setAttribute('data-i18n', isLive ? 'header.mode_live' : 'header.mode_static');
    const trKey = (key, fallback) =>
      typeof PF.t === 'function' ? PF.t(key) || fallback : fallback;
    badge.textContent = isLive
      ? trKey('header.mode_live', 'Live Server')
      : trKey('header.mode_static', 'Static Snapshot');
    const liveTitle =
      (isLive && formatCapabilitiesTooltip(lastCapabilities, isTh)) ||
      (isTh
        ? 'เชื่อมต่อเซิร์ฟเวอร์ PanyaForge ในเครื่องแล้ว'
        : 'Connected to local PanyaForge server');
    badge.setAttribute(
      'title',
      isLive
        ? liveTitle
        : isTh
          ? 'โหมดภาพนิ่ง — รัน `panyaforge serve` เพื่อใช้งานแบบสด'
          : 'Static snapshot — run `panyaforge serve` for live controls'
    );
  }

  async function loadCapabilities() {
    try {
      const caps = await requestJson('/api/capabilities', { method: 'GET' });
      if (caps && typeof caps === 'object') {
        lastCapabilities = caps;
        PF.capabilities = caps;
        if (PF.liveMode === true) {
          updateConnBadge();
        }
      }
      return caps;
    } catch (_err) {
      return null;
    }
  }

  function applyLiveMode(isLive, healthInfo) {
    const live = Boolean(isLive);
    PF.liveMode = live;
    if (!live) {
      lastCapabilities = null;
    }
    if (document.documentElement) {
      document.documentElement.dataset.liveMode = live ? 'true' : 'false';
    }

    updateConnBadge();

    const banner = document.getElementById('static-banner');
    if (banner) {
      banner.hidden = live;
      banner.classList.toggle('hidden', live);
      banner.style.display = live ? 'none' : '';
    }

    const isTh = getLang() === 'th';
    document.querySelectorAll('[data-live-only]').forEach((el) => {
      if (el.id === 'btn-collect-now' && isCollecting) return;
      el.disabled = !live;
      el.setAttribute('aria-disabled', live ? 'false' : 'true');
      if (!live) {
        if (!el.dataset.pfOrigTitle && el.getAttribute('title')) {
          el.dataset.pfOrigTitle = el.getAttribute('title');
        }
        el.setAttribute(
          'title',
          isTh
            ? 'ต้องเปิดเซิร์ฟเวอร์ `panyaforge serve` เพื่อใช้งานปุ่มนี้'
            : 'Requires live server (`panyaforge serve`)'
        );
      } else if (el.dataset.pfOrigTitle) {
        el.setAttribute('title', el.dataset.pfOrigTitle);
      } else {
        el.removeAttribute('title');
      }
    });

    dispatchEvent('pf:livemode', {
      liveMode: live,
      health: healthInfo || null,
    });
  }

  async function detectLiveServer() {
    const canProbe =
      (global.location && global.location.protocol !== 'file:') || Boolean(global.__PF_LIVE_MODE__);

    if (!canProbe) {
      applyLiveMode(false, null);
      return false;
    }

    const controller = typeof AbortController === 'function' ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), 3500) : null;

    try {
      const health = await requestJson('/api/health', {
        method: 'GET',
        signal: controller ? controller.signal : undefined,
      });
      const ok = Boolean(health && health.ok !== false && health.status !== 'error');
      applyLiveMode(ok, health);
      if (ok) {
        refreshOverview().catch(() => {
          // Keep server-rendered overview intact if initial live refresh fails.
        });
        loadCapabilities().catch(() => {
          // Ignore optional capabilities fetch errors.
        });
      }
      return ok;
    } catch (_err) {
      applyLiveMode(false, null);
      return false;
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  function extractCollectTotals(data) {
    if (!data) return { messages: 0, sessions: 0, sources: 0 };
    const list = Array.isArray(data)
      ? data
      : Array.isArray(data.stats)
        ? data.stats
        : Array.isArray(data.results)
          ? data.results
          : null;

    if (list) {
      let messages = 0;
      let sessions = 0;
      let sources = 0;
      for (const item of list) {
        const m = Number(item && (item.messages_written ?? item.messages ?? item.count ?? 0)) || 0;
        const s = Number(item && (item.sessions_updated ?? item.sessions_found ?? item.sessions ?? 0)) || 0;
        messages += m;
        sessions += s;
        if (m > 0 || s > 0) sources += 1;
      }
      return {
        messages: Number(data.total_messages ?? data.messages_written ?? data.collected ?? messages) || messages,
        sessions: Number(data.total_sessions ?? data.sessions_updated ?? sessions) || sessions,
        sources,
      };
    }

    return {
      messages: Number(data.total_messages ?? data.messages_written ?? data.collected ?? data.count ?? 0) || 0,
      sessions: Number(data.total_sessions ?? data.sessions_updated ?? data.sessions_found ?? 0) || 0,
      sources: Number(data.sources_count ?? 0) || 0,
    };
  }

  function initCollectButton() {
    const btn = document.getElementById('btn-collect-now');
    if (!btn || btn.dataset.pfCollectBound) return;
    btn.dataset.pfCollectBound = '1';

    btn.addEventListener('click', async () => {
      const isTh = getLang() === 'th';
      if (PF.liveMode !== true) {
        notify(
          isTh
            ? 'โหมดภาพนิ่งไม่สามารถเก็บข้อมูลได้ กรุณารัน `panyaforge serve`'
            : 'Static snapshot mode: run `panyaforge serve` to collect live data.',
          'warn'
        );
        return;
      }
      if (isCollecting) return;

      isCollecting = true;
      const originalLabel = btn.textContent;
      btn.disabled = true;
      btn.classList.add('loading');
      btn.textContent = isTh ? 'กำลังเก็บข้อมูล...' : 'Collecting...';

      try {
        const res = await requestJson('/api/collect', {
          method: 'POST',
          body: {},
        });
        const totals = extractCollectTotals(res);
        const msg = isTh
          ? `เก็บข้อมูลสำเร็จ: ${fmtInt(totals.messages)} ข้อความใหม่ (${fmtInt(totals.sessions)} เซสชัน)`
          : `Collected ${fmtInt(totals.messages)} new messages (${fmtInt(totals.sessions)} sessions)`;
        notify(msg, 'success');
        await refreshOverview();
      } catch (err) {
        const detail = err && err.message ? err.message : String(err);
        notify(
          isTh ? `เก็บข้อมูลไม่สำเร็จ: ${detail}` : `Collection failed: ${detail}`,
          'error'
        );
      } finally {
        isCollecting = false;
        btn.classList.remove('loading');
        btn.textContent = originalLabel;
        btn.disabled = PF.liveMode !== true;
      }
    });
  }

  function sanitizeRecStatus(status) {
    const s = String(status || '').trim().toLowerCase();
    if (s === 'ready' || s === 'prep' || s === 'more' || s === 'missing' || s === 'no') {
      return s;
    }
    return 'more';
  }

  function statusLabel(status, isTh) {
    const map = isTh
      ? {
          ready: 'พร้อมใช้งาน',
          prep: 'ต้องเตรียมข้อมูล',
          more: 'ต้องการข้อมูลเพิ่ม',
          missing: 'ยังไม่มีข้อมูล',
          no: 'ไม่ต้องเทรน',
        }
      : {
          ready: 'Ready',
          prep: 'Needs prep',
          more: 'Need more data',
          missing: 'Missing data',
          no: 'No training needed',
        };
    return map[status] || status;
  }

  function formatSourcesCount(count, isTh) {
    const n = Number(count) || 0;
    if (isTh) return `${fmtInt(n)} เอเจนต์`;
    return n === 1 ? '1 agent' : `${fmtInt(n)} agents`;
  }

  function setTextIfFound(selectors, value) {
    for (const sel of selectors) {
      document.querySelectorAll(sel).forEach((el) => {
        el.textContent = value;
      });
    }
  }

  function updateTabBadge(id, rawCount) {
    const el = document.getElementById(id);
    if (!el) return;
    const num = Number(rawCount);
    const count = Number.isFinite(num) && num > 0 ? Math.floor(num) : 0;
    const show = count > 0;
    el.textContent = show ? fmtInt(count) : '';
    el.hidden = !show;
    el.classList.toggle('hidden', !show);
    el.style.display = show ? '' : 'none';
  }

  function updateTabBadges(overview) {
    const data = overview && typeof overview === 'object' ? overview : {};
    updateTabBadge('badge-hf-active', data.active_downloads);
    updateTabBadge('badge-ft-jobs', data.active_jobs);
    updateTabBadge('badge-deploy-serves', data.active_serves);

    const brain = data.brain && typeof data.brain === 'object' ? data.brain : null;
    const graphEntities =
      brain && Number.isFinite(Number(brain.graph_entities)) ? Number(brain.graph_entities) : 0;
    const memoriesCount =
      brain && Number.isFinite(Number(brain.memories_count)) ? Number(brain.memories_count) : 0;
    const documentsCount =
      brain && Number.isFinite(Number(brain.documents_count)) ? Number(brain.documents_count) : 0;
    const brainNodes =
      graphEntities > 0
        ? graphEntities
        : Math.max(0, memoriesCount) + Math.max(0, documentsCount);
    updateTabBadge('badge-brain-nodes', brainNodes);
  }

  function renderOverview(data) {
    if (!data || typeof data !== 'object') return;
    lastOverview = data;
    if (typeof document === 'undefined') return;

    const isTh = getLang() === 'th';
    const profile = data.profile && typeof data.profile === 'object' ? data.profile : {};
    const rawAgents = Array.isArray(data.agents)
      ? data.agents
      : Array.isArray(data.sources)
        ? data.sources
        : [];
    const agents = rawAgents.filter((item) => item && typeof item === 'object');
    const recent = (Array.isArray(data.recent) ? data.recent : []).filter(
      (item) => item && typeof item === 'object'
    );
    const rawRecs = Array.isArray(data.recommendations)
      ? data.recommendations
      : Array.isArray(data.recs)
        ? data.recs
        : [];
    const recs = rawRecs.filter((item) => item && typeof item === 'object');

    updateTabBadges(data);

    const totalSessions = Number(data.total_sessions ?? profile.total_sessions ?? 0) || 0;
    const totalMessages = Number(data.total_messages ?? profile.total_messages ?? 0) || 0;
    const totalPairs = Number(data.total_pairs ?? profile.total_pairs ?? 0) || 0;
    const sourcesCount = agents.length;
    const ocrPairs = Number(data.ocr_pairs ?? profile.ocr_pairs ?? 0) || 0;
    const asrPairs = Number(data.asr_pairs ?? profile.asr_pairs ?? 0) || 0;

    // Update KPI summary sentence inside #tab-factory .sub
    const sub = document.querySelector('#tab-factory .sub');
    if (sub) {
      const strongs = sub.querySelectorAll('strong');
      if (strongs.length >= 4) {
        strongs[0].textContent = fmtInt(totalSessions);
        strongs[1].textContent = fmtInt(totalMessages);
        strongs[2].textContent = formatSourcesCount(sourcesCount, isTh);
        strongs[3].textContent = fmtInt(totalPairs);
      }
    }

    // Update optional dedicated KPI elements if present
    setTextIfFound(['#kpi-sessions', '[data-kpi="sessions"]'], fmtInt(totalSessions));
    setTextIfFound(['#kpi-messages', '[data-kpi="messages"]'], fmtInt(totalMessages));
    setTextIfFound(['#kpi-pairs', '[data-kpi="pairs"]'], fmtInt(totalPairs));
    setTextIfFound(['#kpi-sources', '[data-kpi="sources"]'], fmtInt(sourcesCount));
    setTextIfFound(['#kpi-ocr', '[data-kpi="ocr"]'], fmtInt(ocrPairs));
    setTextIfFound(['#kpi-asr', '[data-kpi="asr"]'], fmtInt(asrPairs));

    // Build consistent per-source color palette map
    const colorBySource = Object.create(null);
    agents.forEach((item, idx) => {
      const key = String(item.source || item.name || idx);
      colorBySource[key] = item.color || PAINTS[idx % PAINTS.length];
    });

    // Update #sources-tbody
    const sourcesTbody = document.getElementById('sources-tbody');
    if (sourcesTbody) {
      if (agents.length === 0) {
        sourcesTbody.innerHTML = `<tr><td colspan="4" class="empty-state">${esc(
          isTh ? 'ยังไม่มีข้อมูลจากเอเจนต์' : 'No agent data collected yet.'
        )}</td></tr>`;
      } else {
        const topMessages = agents.reduce(
          (max, a) => Math.max(max, Number(a.messages ?? a.count ?? 0) || 0),
          1
        );
        sourcesTbody.innerHTML = agents
          .map((item, idx) => {
            const sourceKey = String(item.source || item.name || idx);
            const displayName = item.name || agentDisplayName(item.source);
            const sessions = Number(item.sessions ?? 0) || 0;
            const messages = Number(item.messages ?? 0) || 0;
            const color = colorBySource[sourceKey] || PAINTS[idx % PAINTS.length];
            const pct = Math.max(2, Math.min(100, Math.round((messages / topMessages) * 100)));
            return (
              `<tr>` +
              `<td class="a"><i style="--c:${esc(color)}"></i>${esc(displayName)}</td>` +
              `<td class="n">${esc(fmtInt(sessions))}</td>` +
              `<td class="n">${esc(fmtInt(messages))}</td>` +
              `<td class="bar"><i style="width:${pct}%;--c:${esc(color)}"></i></td>` +
              `</tr>`
            );
          })
          .join('');
      }
    }

    // Update #recent-tbody
    const recentTbody = document.getElementById('recent-tbody');
    if (recentTbody) {
      if (recent.length === 0) {
        recentTbody.innerHTML = `<tr><td colspan="3" class="empty-state">${esc(
          isTh ? 'ยังไม่มีบทสนทนาล่าสุด' : 'No recent conversations yet.'
        )}</td></tr>`;
      } else {
        recentTbody.innerHTML = recent
          .map((item, idx) => {
            const sourceKey = String(item.source || '');
            const displayName = item.name || agentDisplayName(sourceKey);
            const color = colorBySource[sourceKey] || PAINTS[idx % PAINTS.length];
            const rawTs = item.mtime ?? item.ts ?? item.timestamp ?? '';
            const sec = parseTimestampToSec(rawTs);
            const tsText =
              sec !== null
                ? new Date(sec * 1000).toLocaleString(isTh ? 'th-TH' : 'en-US')
                : String(rawTs || '—');
            const dataT = sec !== null ? ` data-t="${esc(String(Math.floor(sec)))}"` : '';
            const snippet = item.snippet ?? item.prompt ?? item.text ?? '';
            return (
              `<tr>` +
              `<td class="t"${dataT}>${esc(tsText)}</td>` +
              `<td class="a"><i style="--c:${esc(color)}"></i>${esc(displayName)}</td>` +
              `<td class="q">${esc(snippet)}</td>` +
              `</tr>`
            );
          })
          .join('');
        formatRelativeTimes(recentTbody);
      }
    }

    // Update #recs-list (preserving [data-hf-download] and [data-ft-paradigm] buttons)
    const recsList = document.getElementById('recs-list');
    if (recsList) {
      if (recs.length === 0) {
        recsList.innerHTML = `<li class="empty-state">${esc(
          isTh ? 'ยังไม่มีคำแนะนำการฝึกโมเดล' : 'No training recommendations yet.'
        )}</li>`;
      } else {
        recsList.innerHTML = recs
          .map((rec) => {
            const status = sanitizeRecStatus(rec.status);
            const title = isTh
              ? rec.title_th || rec.title_en || rec.id || ''
              : rec.title_en || rec.title_th || rec.id || '';
            const what = isTh
              ? rec.what_th || rec.what_en || ''
              : rec.what_en || rec.what_th || '';
            const next = isTh
              ? rec.next_th || rec.next_en || ''
              : rec.next_en || rec.next_th || '';
            const have = Number(rec.have ?? 0) || 0;
            const target = Number(rec.target ?? 0) || 0;
            const pct =
              target > 0
                ? Math.max(0, Math.min(100, Math.round((have / target) * 100)))
                : have > 0
                  ? 100
                  : 0;
            const cntText =
              target > 0
                ? `${fmtInt(have)} / ${fmtInt(target)} (${pct}%)`
                : `${fmtInt(have)} ${isTh ? 'รายการ' : 'items'}`;
            const modelLine = [rec.model_label, rec.hf_quant_hint].filter(Boolean).join(' · ');
            const repoId = String(rec.hf_repo_id || '').trim();
            const paradigm = String(rec.paradigm || '').trim();

            const actions = [];
            if (repoId) {
              actions.push(
                `<button type="button" class="btn btn-sm btn-primary" data-hf-download="${esc(
                  repoId
                )}">${esc(isTh ? 'ดาวน์โหลดโมเดล' : 'Download Model')}</button>`
              );
            }
            if (paradigm) {
              actions.push(
                `<button type="button" class="btn btn-sm btn-secondary" data-ft-paradigm="${esc(
                  paradigm
                )}" data-ft-model="${esc(repoId)}">${esc(
                  isTh ? 'เปิดใน Fine-Tune' : 'Fine-Tune'
                )}</button>`
              );
            }
            const actionsHtml =
              actions.length > 0
                ? `<div class="rec-actions row" style="margin-top:10px;gap:8px">${actions.join('')}</div>`
                : '';

            return (
              `<li class="rec s-${esc(status)}" data-rec-id="${esc(rec.id || '')}">` +
              `<div>` +
              `<h3>${esc(title)}</h3>` +
              (what ? `<p>${esc(what)}</p>` : '') +
              (next ? `<p class="next">${esc(next)}</p>` : '') +
              actionsHtml +
              `</div>` +
              `<div>` +
              `<span class="chip">${esc(statusLabel(status, isTh))}</span>` +
              `<div class="meter" role="progressbar" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100"><i style="width:${pct}%"></i></div>` +
              `<p class="cnt">${esc(cntText)}</p>` +
              (modelLine ? `<p class="model">${esc(modelLine)}</p>` : '') +
              `</div>` +
              `</li>`
            );
          })
          .join('');
      }
    }

    dispatchEvent('pf:overview', data);
  }

  async function refreshOverview() {
    const data = await requestJson('/api/overview', { method: 'GET' });
    const overview = data && typeof data === 'object' ? data : {};
    renderOverview(overview);
    return overview;
  }

  // --- 6. Delegated Recommendation Card Actions inside #tab-factory --------

  function initRecDelegation() {
    const factoryPanel = document.getElementById('tab-factory');
    if (!factoryPanel || factoryPanel.dataset.pfRecDelegationBound) return;
    factoryPanel.dataset.pfRecDelegationBound = '1';

    factoryPanel.addEventListener('click', (e) => {
      const target = e.target;
      if (!target || typeof target.closest !== 'function') return;

      const dlBtn = target.closest('[data-hf-download]');
      if (dlBtn && factoryPanel.contains(dlBtn)) {
        const repoId = dlBtn.dataset.hfDownload;
        if (!repoId) return;
        if (typeof PF.openDownload === 'function') {
          PF.openDownload(repoId);
        } else {
          switchTab('tab-hf');
          dispatchEvent('pf:hf-download-request', { repoId });
        }
        return;
      }

      const ftBtn = target.closest('[data-ft-paradigm]');
      if (ftBtn && factoryPanel.contains(ftBtn)) {
        const model = ftBtn.dataset.ftModel || '';
        const paradigm = ftBtn.dataset.ftParadigm || '';
        if (typeof PF.selectModelForFinetune === 'function') {
          PF.selectModelForFinetune(model, paradigm);
        } else {
          switchTab('tab-finetune');
          dispatchEvent('pf:finetune-select', { model, paradigm });
        }
      }
    });
  }

  // --- Bootstrap -----------------------------------------------------------

  function init() {
    if (initialized) return;
    initialized = true;

    initThemeSwitcher();
    initLangToggle();
    initTabs();
    initFactory3D();
    formatRelativeTimes(document);
    initRecDelegation();
    initCollectButton();
    try {
      if (PF.brain && typeof PF.brain.init === 'function') PF.brain.init();
    } catch (_err) {
      // Ignore brain init failures.
    }
    try {
      if (PF.governance && typeof PF.governance.init === 'function') PF.governance.init();
    } catch (_err) {
      // Ignore governance init failures.
    }
    detectLiveServer();
  }

  // Apply persisted theme immediately to minimize flash before DOMContentLoaded
  if (typeof document !== 'undefined' && document.documentElement) {
    currentTheme = readSavedTheme();
    document.documentElement.dataset.theme = currentTheme;
  }

  // Expose public PF controller APIs immediately
  PF.liveMode = Boolean(global.__PF_LIVE_MODE__);
  PF.activeTab = activeTabId;
  PF.switchTab = switchTab;
  PF.refreshOverview = refreshOverview;
  PF.formatRelativeTimes = formatRelativeTimes;
  PF.fitFactoryStage = fitStage;
  PF.highlightBeyondPaper = highlightBeyondPaper;
  PF.factory3d = Object.assign(PF.factory3d || {}, {
    fitStage,
    highlightBeyondPaper,
    getBeyondPaperTelemetry: () =>
      beyondPaperTelemetry ? Object.assign({}, beyondPaperTelemetry) : null,
  });
  PF.getTheme = () => currentTheme;
  PF.setTheme = setTheme;
  PF.cycleTheme = cycleTheme;
  PF.detectLiveServer = detectLiveServer;

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', init);
    } else {
      init();
    }
  }
})(typeof window !== 'undefined' ? window : globalThis);
