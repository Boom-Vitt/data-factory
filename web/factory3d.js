/* PanyaForge — 3D Isometric Factory Controller, Tab Router, Theme/Lang Switcher,
 * Live Server Detector & Overview Refresher
 */
(function (global) {
  'use strict';

  const PF = (global.PF = global.PF || {});

  const VIEW_STORAGE_KEY = 'pf_view';
  const THEME_STORAGE_KEY = 'panyaforge_theme';
  const LANG_STORAGE_KEY = 'panyaforge_lang';
  const UX_MODE_STORAGE_KEY = 'panyaforge_ux_mode';

  const DEFAULT_RZ = 40;
  const DEFAULT_RX = 58;
  const MIN_RX = 30;
  const MAX_RX = 80;
  const KEY_STEP_RZ = 15;
  const KEY_STEP_RX = 5;
  const DEFAULT_FIT = 960;
  const THEMES = ['auto', 'dark', 'light'];
  const UX_MODES = ['easy', 'guided', 'pro'];
  const EASY_HIDDEN_TABS = new Set([
    'tab-hf',
    'tab-preprocess',
    'tab-finetune',
    'tab-postprocess',
    'tab-deploy',
    'tab-explore',
  ]);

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
  let currentTheme = 'dark';
  let currentUxMode = 'easy';
  let activeTabId = 'tab-factory';
  let lastOverview = null;
  let lastCapabilities = null;
  let lastVersionInfo = null;
  let initialized = false;
  let isCollecting = false;
  let isUpdatingSystem = false;
  let beyondPaperTelemetry = null;
  let beyondPaperPulseTimer = null;
  let reconnectTimer = null;
  let lastDisconnectToastMs = 0;

  function isNetworkFetchError(err) {
    if (!err) return false;
    if (err.isNetwork) return true;
    const msg = String(err.message || err || '').toLowerCase();
    return (
      (err.name === 'TypeError' && (msg.includes('fetch') || msg.includes('network') || msg.includes('load failed'))) ||
      msg.includes('failed to fetch') ||
      msg.includes('networkerror') ||
      msg.includes('err_connection_refused') ||
      msg.includes('load failed')
    );
  }

  function stopAutoReconnect() {
    if (reconnectTimer !== null && typeof clearInterval === 'function') {
      clearInterval(reconnectTimer);
      reconnectTimer = null;
    }
  }

  function startAutoReconnect() {
    if (reconnectTimer !== null || typeof setInterval !== 'function') return;
    if (global.location && global.location.protocol === 'file:') return;
    reconnectTimer = setInterval(() => {
      if (typeof document !== 'undefined' && document.hidden) return;
      if (PF.liveMode === true) {
        stopAutoReconnect();
        return;
      }
      detectLiveServer({ silent: true }).then((ok) => {
        if (ok) {
          stopAutoReconnect();
          const isTh = getLang() === 'th';
          notify(
            isTh ? 'เชื่อมต่อเซิร์ฟเวอร์ PanyaForge สำเร็จแล้ว!' : 'Reconnected to PanyaForge server!',
            'success'
          );
        }
      });
    }, 4000);
  }

  function handleServerDisconnected(err) {
    if (!isNetworkFetchError(err)) return false;
    const wasLive = PF.liveMode === true;
    if (wasLive) {
      applyLiveMode(false, null);
    }
    startAutoReconnect();
    const now = Date.now();
    if (now - lastDisconnectToastMs > 15000) {
      lastDisconnectToastMs = now;
      const isTh = getLang() === 'th';
      notify(
        isTh
          ? 'ขาดการเชื่อมต่อเซิร์ฟเวอร์ PanyaForge — เปิด Terminal พิมพ์ `panyaforge` แล้วระบบจะเชื่อมต่อให้อัตโนมัติ'
          : 'PanyaForge server is not running — run `panyaforge` in your terminal and this page will auto-reconnect.',
        'warn'
      );
    }
    return true;
  }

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

    const res = await fetch(url, options).catch((err) => {
      if (isNetworkFetchError(err)) {
        err.isNetwork = true;
        handleServerDisconnected(err);
      }
      throw err;
    });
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
    if (typeof PF.updateHeroFlow === 'function') {
      PF.updateHeroFlow();
    }
  }

  function fitStage() {
    const stage = document.querySelector('.stage');
    if (!stage || !document.documentElement) return;
    const width = stage.clientWidth;
    if (!width || width <= 0) return;
    const rawFit = Number(stage.dataset.fit);
    const fitBase = Number.isFinite(rawFit) && rawFit > 0 ? rawFit : DEFAULT_FIT;
    const scale = Math.max(0.42, Math.min(1, width / fitBase));
    document.documentElement.style.setProperty('--s', String(scale));
    if (typeof PF.updateHeroFlow === 'function') {
      PF.updateHeroFlow();
    }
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
    return 'dark';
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

  // --- 2b. 3-Tier Experience Mode Engine (easy | guided | pro) -------------

  function readSavedUxMode() {
    try {
      const saved = global.localStorage && global.localStorage.getItem(UX_MODE_STORAGE_KEY);
      if (UX_MODES.includes(saved)) return saved;
    } catch (_err) {
      // Ignore storage access failures.
    }
    return 'easy';
  }

  function uxModeHintText(mode) {
    const isTh = getLang() === 'th';
    if (mode === 'easy') {
      return isTh
        ? 'โหมดง่าย — หน้าจอสะอาด โฟกัสเฉพาะหน้าหลัก สมอง AI โมเดล และฝึกโมเดล'
        : 'Easy — clean workspace focused on Home, AI Brain, Models & Train';
    }
    if (mode === 'guided') {
      return isTh
        ? 'โหมดแนะนำ — เพิ่มเครื่องมือเตรียมข้อมูล ประเมินคุณภาพ และนำโมเดลไปใช้งาน'
        : 'Guided — adds data preparation, quality evaluation & deployment';
    }
    return isTh
      ? 'โหมดโปร — แสดงทุกแท็บและเครื่องมือขั้นสูงครบทั้งหมด'
      : 'Pro — all tabs, pipelines & advanced controls visible';
  }

  function updateUxModeUI() {
    const visualMode = currentUxMode === 'guided' ? 'pro' : currentUxMode;
    document.querySelectorAll('#ux-mode-switcher button[data-ux-mode]').forEach((btn) => {
      const isActive = btn.dataset.uxMode === visualMode;
      btn.classList.toggle('active', isActive);
      btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
    });
    const hint = document.getElementById('ux-mode-hint');
    if (hint) {
      hint.textContent = uxModeHintText(currentUxMode);
    }
  }

  function isTabHiddenForUxMode(tabId, mode) {
    if (!tabId || tabId === 'tab-factory') return false;
    const btn =
      document.querySelector(`.tab-btn[data-tab="${tabId}"]`) ||
      document.getElementById(`tab-btn-${tabId.replace(/^tab-/, '')}`);
    if (btn) {
      if (btn.hidden) return true;
      const minMode = btn.dataset && (btn.dataset.uxMin || btn.dataset.uxTier || btn.dataset.uxMode);
      if (minMode === 'pro' && mode !== 'pro') return true;
      if (minMode === 'guided' && mode === 'easy') return true;
      if (btn.classList.contains('ux-pro-only') && mode !== 'pro') return true;
      if (btn.classList.contains('ux-guided-only') && mode === 'easy') return true;
      if (typeof global.getComputedStyle === 'function') {
        try {
          if (global.getComputedStyle(btn).display === 'none') return true;
        } catch (_err) {
          // Ignore computed style failures in headless harnesses.
        }
      }
    }
    if (mode === 'easy' && EASY_HIDDEN_TABS.has(tabId)) return true;
    return false;
  }

  function setUxMode(mode) {
    const normalized = UX_MODES.includes(mode) ? mode : 'easy';
    currentUxMode = normalized;
    if (document.documentElement) {
      document.documentElement.dataset.uxMode = normalized;
    }
    try {
      if (global.localStorage) {
        global.localStorage.setItem(UX_MODE_STORAGE_KEY, normalized);
      }
    } catch (_err) {
      // Ignore storage errors.
    }
    updateUxModeUI();
    if (isTabHiddenForUxMode(activeTabId, normalized)) {
      switchTab('tab-factory');
    } else if (activeTabId === 'tab-factory' && typeof PF.updateHeroFlow === 'function') {
      if (typeof global.requestAnimationFrame === 'function') {
        global.requestAnimationFrame(() => PF.updateHeroFlow());
      } else {
        PF.updateHeroFlow();
      }
    }
    dispatchEvent('pf:uxmodechange', { mode: normalized });
    return normalized;
  }

  function initUxModeSwitcher() {
    const switcher = document.getElementById('ux-mode-switcher');
    if (switcher && !switcher.dataset.pfUxBound) {
      switcher.dataset.pfUxBound = '1';
      switcher.addEventListener('click', (e) => {
        const target =
          e.target && typeof e.target.closest === 'function'
            ? e.target.closest('button[data-ux-mode]')
            : null;
        if (!target || !switcher.contains(target)) return;
        const nextMode = target.dataset.uxMode;
        if (nextMode) setUxMode(nextMode);
      });
    }
    if (document.documentElement && !document.documentElement.dataset.pfSwitchUxBound) {
      document.documentElement.dataset.pfSwitchUxBound = '1';
      document.addEventListener('click', (e) => {
        const trigger =
          e.target && typeof e.target.closest === 'function'
            ? e.target.closest('[data-switch-ux-mode]')
            : null;
        if (!trigger) return;
        const nextMode = trigger.getAttribute('data-switch-ux-mode');
        if (nextMode) setUxMode(nextMode);
      });
    }
    setUxMode(readSavedUxMode());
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
    updateUxModeUI();
    updateConnBadge();
    renderSystemVersionUI(lastVersionInfo);
    formatRelativeTimes(document);
    if (lastOverview) {
      renderOverview(lastOverview);
    }
    if (typeof PF.refreshHeroBrainLabels === 'function') {
      PF.refreshHeroBrainLabels();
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
        const visibleBtns = tabBtns.filter((b) => {
          const tid = resolveTabId(b.dataset.tab || b.getAttribute('aria-controls'));
          return !isTabHiddenForUxMode(tid, currentUxMode);
        });
        const navBtns = visibleBtns.length ? visibleBtns : tabBtns;
        const idx = navBtns.indexOf(btn);
        let nextIdx = idx >= 0 ? idx : 0;
        if (e.key === 'ArrowRight') nextIdx = (nextIdx + 1) % navBtns.length;
        else if (e.key === 'ArrowLeft') nextIdx = (nextIdx - 1 + navBtns.length) % navBtns.length;
        else if (e.key === 'Home') nextIdx = 0;
        else if (e.key === 'End') nextIdx = navBtns.length - 1;
        const nextBtn = navBtns[nextIdx];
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

  async function detectLiveServer(opts) {
    const canProbe =
      (global.location && global.location.protocol !== 'file:') || Boolean(global.__PF_LIVE_MODE__);

    if (!canProbe) {
      applyLiveMode(false, null);
      return false;
    }

    const controller = typeof AbortController === 'function' ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), 5000) : null;

    try {
      const res = await fetch('/api/health', {
        method: 'GET',
        headers: { Accept: 'application/json' },
        signal: controller ? controller.signal : undefined,
      });
      const health = res.ok ? await res.json().catch(() => null) : null;
      const ok = Boolean(res.ok && health && health.ok !== false && health.status !== 'error');
      const wasOffline = PF.liveMode !== true;
      applyLiveMode(ok, health);
      if (ok) {
        stopAutoReconnect();
        refreshOverview().catch(() => {
          // Keep server-rendered overview intact if initial live refresh fails.
        });
        loadCapabilities().catch(() => {
          // Ignore optional capabilities fetch errors.
        });
        checkSystemVersion().catch(() => {
          // Offline or version check failures must never disrupt page load.
        });
        if (wasOffline && opts && opts.manual) {
          const isTh = getLang() === 'th';
          notify(
            isTh ? 'เชื่อมต่อเซิร์ฟเวอร์ PanyaForge แล้ว!' : 'Connected to PanyaForge server!',
            'success'
          );
        }
      } else {
        startAutoReconnect();
      }
      return ok;
    } catch (_err) {
      applyLiveMode(false, null);
      startAutoReconnect();
      if (opts && opts.manual) {
        const isTh = getLang() === 'th';
        notify(
          isTh
            ? 'ยังไม่พบเซิร์ฟเวอร์ — เปิด Terminal พิมพ์ `panyaforge` แล้วลองอีกครั้ง'
            : 'Server still offline — run `panyaforge` in Terminal and try again.',
          'warn'
        );
      }
      return false;
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  function initReconnectButton() {
    const btn = document.getElementById('btn-reconnect-server');
    if (!btn || btn.dataset.pfReconnectBound) return;
    btn.dataset.pfReconnectBound = '1';
    btn.addEventListener('click', async () => {
      const isTh = getLang() === 'th';
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = isTh ? 'กำลังเชื่อมต่อ…' : 'Reconnecting…';
      try {
        await detectLiveServer({ manual: true });
      } finally {
        btn.disabled = false;
        btn.textContent = orig;
      }
    });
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

  // --- 7. Interactive 3D WebGL Neural Brain Hero & SVG Flow Bridge ---------

  function initHeroBrain() {
    const cv = document.getElementById('hero-brain-canvas');
    const namesEl = document.getElementById('hero-brain-names');
    const cardEl = document.getElementById('hero-brain-card');
    const selectEl = document.getElementById('hero-brain-select');
    const spinBtn = document.getElementById('hero-brain-spin');
    const zoomInBtn = document.getElementById('hero-brain-zoom-in');
    const zoomOutBtn = document.getElementById('hero-brain-zoom-out');
    const resetBtn = document.getElementById('hero-brain-reset');
    const closeBtn = document.getElementById('hero-brain-card-close');
    const openFullBtn = document.getElementById('hero-open-brain-btn');
    const countEl = document.getElementById('hero-brain-count');
    const heroWrap = document.getElementById('hero-both');
    if (!cv || !namesEl) return;

    const stillMq =
      typeof global.matchMedia === 'function'
        ? global.matchMedia('(prefers-reduced-motion: reduce)')
        : { matches: false };

    const STARTER_NODES = [
      { id: 'n0', title: 'Dual-Graph PPR', type: 'architecture', desc: 'Bipartite Phrase + Passage + Triple + Synonymy dual-graph with deterministic Recognition Memory.' },
      { id: 'n1', title: 'Wave-2 Inhibitory', type: 'retrieval', desc: 'Iterative evidence-sufficiency second wave suppressing saturated top hits to uncover hop-2 bridges.' },
      { id: 'n2', title: 'Hebbian Plasticity', type: 'memory', desc: 'Soft-bounded BCM/Oja LTP (<=2.20x) and LTD (>=0.25x) with Ebbinghaus homeostatic decay.' },
      { id: 'n3', title: 'Prospective Prefetch', type: 'memory', desc: 'Anticipatory next-hop context brief combining Wave-2, ADRs, standing rules, and blast radius.' },
      { id: 'n4', title: 'CA3 Link Prediction', type: 'graphrag', desc: 'Structural Adamic-Adar, Resource Allocation & Synonym-Triangle latent bridge completion.' },
      { id: 'n5', title: 'Bi-Temporal as_of', type: 'temporal', desc: 'Point-in-time belief rewind inside PPR conductance with supersession restoration.' },
      { id: 'n6', title: 'MCP Hub (62 Tools)', type: 'mcp', desc: 'Universal stdio + Streamable HTTP MCP server for 12 local & 10 remote VPS AI clients.' },
      { id: 'n7', title: 'Claude Code', type: 'agent', desc: 'Connected AI coding agent sharing rules, memories, and transcripts in real time.' },
      { id: 'n8', title: 'Codex', type: 'agent', desc: 'Connected AI engineering agent recalling standing rules and code impact.' },
      { id: 'n9', title: 'Gemini CLI', type: 'agent', desc: 'Connected multimodal AI agent querying Neuro-Hippocampal RAG via MCP.' },
      { id: 'n10', title: 'Standing Rules', type: 'decision', desc: 'Pinned cross-client preferences and architecture decisions enforced automatically.' },
      { id: 'n11', title: 'Fine-Tuning Foundry', type: 'training', desc: '15 paradigms x 9 backends distilling PanyaForge knowledge and skills into local specialized models.' },
    ];
    const STARTER_LINKS = [
      [0, 1], [0, 2], [0, 4], [0, 5], [1, 3], [1, 4], [2, 10], [3, 6],
      [6, 7], [6, 8], [6, 9], [7, 10], [8, 10], [9, 5], [10, 11], [0, 11],
    ];

    // Deterministic anatomical 6-lobe cortical fold cloud (exact spirit of web.py)
    let rngSeed = 20261223;
    const rand = () => {
      rngSeed = (rngSeed + 0x6d2b79f5) | 0;
      let t = Math.imul(rngSeed ^ (rngSeed >>> 15), 1 | rngSeed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };

    const PARTS = [
      { c: [0, 0.1, 0.02], r: [0.6, 0.47, 0.76], n: 980, lobe: 1 },
      { c: [0, 0.03, 0.42], r: [0.5, 0.39, 0.42], n: 380, lobe: 0 },
      { c: [0, 0.05, -0.5], r: [0.47, 0.37, 0.36], n: 300, lobe: 2 },
      { c: [0.4, -0.2, 0.14], r: [0.22, 0.19, 0.44], n: 185, lobe: 3 },
      { c: [-0.4, -0.2, 0.14], r: [0.22, 0.19, 0.44], n: 185, lobe: 3 },
      { c: [0, -0.33, -0.5], r: [0.4, 0.19, 0.26], n: 280, lobe: 4 },
      { c: [0, -0.54, -0.2], r: [0.1, 0.24, 0.1], n: 70, lobe: 5 },
    ];
    const LOBE_COLORS = [
      [1.0, 0.48, 0.1],
      [0.33, 0.6, 1.0],
      [0.22, 0.86, 0.8],
      [0.72, 0.55, 1.0],
      [1.0, 0.8, 0.35],
      [0.85, 0.9, 1.0],
    ];
    const fold = (p) =>
      Math.sin(13 * p[2] + 2.6 * Math.sin(6.5 * p[1] + 3 * p[0]) + 1.8 * Math.sin(9 * p[0] - 4 * p[1]));
    const inside = (p, q) => {
      let s = 0;
      for (let k = 0; k < 3; k++) s += ((p[k] - q.c[k]) / (q.r[k] * 0.97)) ** 2;
      return s < 1;
    };
    const dist2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;

    const cells = [];
    for (const part of PARTS) {
      for (let made = 0, guard = 0; made < part.n && guard < part.n * 60; guard++) {
        const u = rand() * 2 - 1;
        const th = rand() * 6.2832;
        const sr = Math.sqrt(Math.max(0, 1 - u * u));
        const shell = rand() < 0.8 ? 1 : 0.35 + 0.6 * Math.cbrt(rand());
        const p = [
          part.c[0] + part.r[0] * sr * Math.cos(th) * shell,
          part.c[1] + part.r[1] * u * shell,
          part.c[2] + part.r[2] * sr * Math.sin(th) * shell,
        ];
        if (shell === 1 && PARTS.some((q) => q !== part && inside(p, q))) continue;
        if (part.lobe <= 2) {
          if (p[1] > -0.02 && Math.abs(p[0]) < 0.036) continue;
          p[1] -= 0.17 * Math.exp((-p[0] * p[0]) / 0.0072) * Math.max(0, p[1] + 0.1);
          if (p[1] < -0.22) p[1] = -0.22 + (p[1] + 0.22) * 0.4;
        }
        if (shell === 1 && part.lobe <= 3 && Math.abs(fold(p)) < 0.36) continue;
        cells.push({
          p,
          surf: shell === 1,
          lobe: part.lobe > 2 ? part.lobe : p[2] > 0.24 ? 0 : p[2] < -0.36 ? 2 : 1,
        });
        made++;
      }
    }

    // Fast 3D spatial bucket hash (cellSize = 0.17, 27-neighbor lookup -> <2ms)
    const web = [];
    {
      const seen = new Set();
      const N = cells.length;
      const cellSize = 0.17;
      const invCell = 1 / cellSize;
      const buckets = new Map();
      const bucketKey = (gx, gy, gz) => ((gx + 64) << 14) | ((gy + 64) << 7) | (gz + 64);

      for (let i = 0; i < N; i += 2) {
        const p = cells[i].p;
        const bk = bucketKey(
          Math.floor(p[0] * invCell),
          Math.floor(p[1] * invCell),
          Math.floor(p[2] * invCell)
        );
        let list = buckets.get(bk);
        if (!list) {
          list = [];
          buckets.set(bk, list);
        }
        list.push(i);
      }

      for (let i = 0; i < N; i += 2) {
        const p = cells[i].p;
        const gx = Math.floor(p[0] * invCell);
        const gy = Math.floor(p[1] * invCell);
        const gz = Math.floor(p[2] * invCell);
        const best = [];
        for (let dx = -1; dx <= 1; dx++) {
          for (let dy = -1; dy <= 1; dy++) {
            for (let dz = -1; dz <= 1; dz++) {
              const list = buckets.get(bucketKey(gx + dx, gy + dy, gz + dz));
              if (!list) continue;
              for (let m = 0; m < list.length; m++) {
                const j = list[m];
                if (j === i) continue;
                const d = dist2(p, cells[j].p);
                if (d < 0.028) best.push([d, j]);
              }
            }
          }
        }
        best.sort((a, b) => a[0] - b[0]);
        const limit = Math.min(4, best.length);
        for (let k = 0; k < limit; k++) {
          const j = best[k][1];
          const key = (i < j ? i : j) * N + (i < j ? j : i);
          if (!seen.has(key)) {
            seen.add(key);
            web.push([i, j]);
          }
        }
      }
    }

    const surfCells = cells.filter((c) => c.surf && c.lobe < 5);

    let nodes = [];
    let links = [];
    let near = [];
    let deg = [];
    let at = [];
    let nodeLobe = [];
    let lines = [];
    let busyOrder = [];
    let tags = [];
    let bloomUntil = [];
    const bloomById = new Map();
    let pendingBloomSkillId = '';
    let sel = -1;
    let over = -1;
    let drag = null;
    let isLiveGraph = false;

    const getPerfNow = () =>
      typeof performance !== 'undefined' && typeof performance.now === 'function'
        ? performance.now()
        : Date.now();
    const isNodeDisputed = (node) =>
      Boolean(node && (node.status === 'disputed' || (typeof node.plasticity === 'number' && node.plasticity < 0.85)));
    const isNodeStale = (node) =>
      Boolean(node && (node.staleCandidate || (typeof node.retention === 'number' && node.retention < 0.45)));

    const VIEW = { yaw: -1.18, pitch: 0.2, dist: 3.35 };
    let yaw = VIEW.yaw;
    let pitch = VIEW.pitch;
    let dist = VIEW.dist;
    let goal = null;
    let spin = !stillMq.matches;
    let W = 1;
    let H = 1;
    let px = 1;
    let F = [1, 1];
    let M = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    let clock = 0;
    let lastTs = 0;
    let queued = false;

    let gl = null;
    let ctx2d = null;
    let P1 = null;
    let P2 = null;
    let buffers = {};
    let isSoftwareGl = false;
    let slowFrames = 0;
    let frameTimer = null;
    let flowBeads = [];
    const FLOW_SAMPLES = 24;
    const flowCache = {
      toBrainLen: 0,
      toAgentsLen: 0,
      toBrainPts: [],
      toAgentsPts: [],
    };
    let lastBeadAnimateMs = 0;

    const tint = (c, k) => [c[0] * k, c[1] * k, c[2] * k];
    const HOT = [1.0, 0.56, 0.1];
    const WHITE = [0.92, 0.96, 1.0];

    function updateSpinLabel() {
      if (!spinBtn) return;
      const isTh = getLang() === 'th';
      spinBtn.textContent = spin
        ? isTh
          ? 'หยุดหมุน'
          : 'Pause spin'
        : isTh
          ? 'หมุนต่อ'
          : 'Spin';
    }

    function updateHeroCountText(totalEntities, totalEdges, totalCommunities) {
      if (!countEl) return;
      if (!isLiveGraph || !totalEntities) {
        countEl.textContent = '';
        return;
      }
      const isTh = getLang() === 'th';
      countEl.textContent = isTh
        ? ` เชื่อมกับสมองที่มี ${fmtInt(totalEntities)} โหนด, ${fmtInt(totalEdges)} ลิงก์, ${fmtInt(totalCommunities)} กลุ่มความรู้`
        : ` Connected to your AI brain with ${fmtInt(totalEntities)} nodes, ${fmtInt(totalEdges)} links, and ${fmtInt(totalCommunities)} communities.`;
    }

    let lastGraphStats = { entities: 0, edges: 0, communities: 0 };

    function setGraphData(rawNodes, rawLinks, stats) {
      nodes = rawNodes.slice(0, 80);
      links = rawLinks.filter(([a, b]) => a >= 0 && b >= 0 && a < nodes.length && b < nodes.length && a !== b);
      const n = nodes.length;
      const nowPerf = getPerfNow();
      bloomUntil = nodes.map((nd) => {
        const exp = nd && nd.id ? bloomById.get(nd.id) : 0;
        if (exp && exp > nowPerf) return exp;
        if (nd && nd.id && exp) bloomById.delete(nd.id);
        return 0;
      });
      near = nodes.map(() => new Map());
      deg = nodes.map(() => 0);
      for (const [a, b, rel] of links) {
        if (!near[a].has(b)) near[a].set(b, rel || '');
        if (!near[b].has(a)) near[b].set(a, rel || '');
        deg[a]++;
        deg[b]++;
      }

      // Spread nodes evenly over outer cortical surface, linked neighbors close together,
      // and pin skill nodes preferentially to free surfCells spots matching domainLobe (0..=4).
      at = [];
      nodeLobe = [];
      if (n > 0 && surfCells.length > 0) {
        const want = Math.min(surfCells.length, Math.ceil(n * 1.15) + 6);
        const far = surfCells.map(() => 9);
        const spots = [];
        let startIdx = surfCells.findIndex((c) => c.lobe === 1 && c.p[0] > 0.4);
        if (startIdx < 0) startIdx = 0;
        let idx = startIdx;
        while (spots.length < want) {
          spots.push(surfCells[idx]);
          let top = 0;
          for (let j = 0; j < surfCells.length; j++) {
            const d = dist2(surfCells[j].p, surfCells[idx].p);
            if (d < far[j]) far[j] = d;
            if (far[j] > far[top]) top = j;
          }
          idx = top;
        }
        let free = spots.slice();
        const usedSpots = new Set();
        const order = nodes.map((_, i) => i).sort((a, b) => deg[b] - deg[a] || a - b);
        for (const i of order) {
          if (!free.length) free = spots.slice();
          const nd = nodes[i] || {};
          const targetLobe =
            nd.isSkill && Number.isInteger(nd.domainLobe) && nd.domainLobe >= 0 && nd.domainLobe <= 4
              ? nd.domainLobe
              : -1;
          const placedNeighbors = [...near[i].keys()].filter((j) => at[j]);
          let chosen = null;

          let candidateIdxs =
            targetLobe >= 0
              ? free.map((c, cIdx) => (c.lobe === targetLobe ? cIdx : -1)).filter((cIdx) => cIdx >= 0)
              : [];

          if (targetLobe >= 0 && candidateIdxs.length === 0) {
            const lobeCell = surfCells.find((c) => c.lobe === targetLobe && !usedSpots.has(c));
            if (lobeCell) {
              chosen = lobeCell;
            }
          }

          if (!chosen) {
            const pool = candidateIdxs.length > 0 ? candidateIdxs : free.map((_, cIdx) => cIdx);
            let pickIdx = pool[0];
            if (placedNeighbors.length > 0) {
              const q = [0, 0, 0];
              for (const j of placedNeighbors) {
                q[0] += at[j][0] / placedNeighbors.length;
                q[1] += at[j][1] / placedNeighbors.length;
                q[2] += at[j][2] / placedNeighbors.length;
              }
              for (let k = 1; k < pool.length; k++) {
                const cIdx = pool[k];
                if (dist2(free[cIdx].p, q) < dist2(free[pickIdx].p, q)) pickIdx = cIdx;
              }
            }
            chosen = free.splice(pickIdx, 1)[0];
          }
          usedSpots.add(chosen);
          at[i] = chosen.p.map((v) => v * 1.03);
          nodeLobe[i] = chosen.lobe;
        }
      }

      lines = links
        .map(([a, b, _rel, meta]) => [at[a], at[b], a, b, meta || null])
        .filter((l) => l[0] && l[1]);
      busyOrder = nodes
        .map((_, i) => i)
        .sort((a, b) => deg[b] - deg[a] || a - b)
        .slice(0, 48);

      if (selectEl) {
        const isTh = getLang() === 'th';
        selectEl.replaceChildren();
        const defOpt = document.createElement('option');
        defOpt.value = '';
        defOpt.textContent = isTh ? 'เลือกโน้ต' : 'Pick a node';
        selectEl.appendChild(defOpt);
        nodes
          .map((o, i) => [o.title, i])
          .sort((a, b) => String(a[0]).localeCompare(String(b[0]), isTh ? 'th' : 'en'))
          .forEach(([title, i]) => {
            const opt = document.createElement('option');
            opt.value = String(i);
            opt.textContent = title;
            selectEl.appendChild(opt);
          });
      }

      sel = -1;
      over = -1;
      if (cardEl) cardEl.hidden = true;
      lastGraphStats = stats || { entities: n, edges: links.length, communities: 0 };
      updateHeroCountText(lastGraphStats.entities, lastGraphStats.edges, lastGraphStats.communities);
      paintBuffers();
      rebuildLabels();
      wake();
    }

    function initWebGL() {
      try {
        gl = cv.getContext('webgl', { alpha: true, premultipliedAlpha: true, antialias: true });
      } catch (_err) {
        gl = null;
      }
      if (!gl) {
        try {
          ctx2d = cv.getContext('2d');
        } catch (_err) {
          ctx2d = null;
        }
        return;
      }
      // Detect software WebGL (SwiftShader / llvmpipe / headless) so we drop DPR & throttle FPS
      // instead of saturating the main thread and starving clicks/compositor.
      try {
        const dbg = gl.getExtension('WEBGL_debug_renderer_info');
        const rStr = dbg
          ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '')
          : String(gl.getParameter(gl.RENDERER) || '');
        isSoftwareGl = /swiftshader|llvmpipe|softpipe|software|mesa offscreen|basic render/i.test(rStr);
      } catch (_err) {
        isSoftwareGl = false;
      }
      const VERT =
        'attribute vec3 p;attribute vec3 c;attribute float s;uniform mat3 r;uniform vec2 f;uniform float d,px,t;varying vec3 v;' +
        'void main(){vec3 e=r*p;float z=d-e.z;gl_Position=vec4(e.xy*f,0.,z);' +
        'v=c*clamp(.52+e.z*.42,.15,1.)*(.88+.12*sin(t*2.2+p.x*90.+p.y*50.));gl_PointSize=min(s*px*3.2/z,84.*px);}';
      const DOT =
        'precision mediump float;varying vec3 v;void main(){vec2 q=gl_PointCoord*2.-1.;float d=dot(q,q);if(d>1.)discard;' +
        'vec3 c=v*(.85*exp(-d*4.5)+1.15*exp(-d*36.));gl_FragColor=vec4(c,max(c.r,max(c.g,c.b)));}';
      const LINE =
        'precision mediump float;varying vec3 v;void main(){gl_FragColor=vec4(v,max(v.r,max(v.g,v.b)));}';

      const makeProg = (fs) => {
        const prog = gl.createProgram();
        for (const [type, src] of [
          [gl.VERTEX_SHADER, VERT],
          [gl.FRAGMENT_SHADER, fs],
        ]) {
          const sh = gl.createShader(type);
          gl.shaderSource(sh, src);
          gl.compileShader(sh);
          gl.attachShader(prog, sh);
        }
        gl.bindAttribLocation(prog, 0, 'p');
        gl.bindAttribLocation(prog, 1, 'c');
        gl.bindAttribLocation(prog, 2, 's');
        gl.linkProgram(prog);
        if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
          throw new Error(gl.getProgramInfoLog(prog) || 'shader link error');
        }
        prog.u = {};
        for (const u of ['r', 'f', 'd', 'px', 't']) prog.u[u] = gl.getUniformLocation(prog, u);
        return prog;
      };

      try {
        buffers = {};
        P1 = makeProg(DOT);
        P2 = makeProg(LINE);
        gl.disable(gl.DEPTH_TEST);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE);
        gl.clearColor(0, 0, 0, 0);
        fillBuf(
          'cells',
          cells.flatMap((c) => [...c.p, ...tint(LOBE_COLORS[c.lobe], 0.34), 7.5])
        );
        fillBuf(
          'web',
          web.flatMap(([i, j]) => [
            ...cells[i].p,
            ...tint(LOBE_COLORS[cells[i].lobe], 0.095),
            0,
            ...cells[j].p,
            ...tint(LOBE_COLORS[cells[j].lobe], 0.095),
            0,
          ])
        );
      } catch (_err) {
        gl = null;
        try {
          ctx2d = cv.getContext('2d');
        } catch (_e2) {
          ctx2d = null;
        }
      }
    }

    function fillBuf(name, data) {
      if (!gl) return;
      const b = buffers[name] || (buffers[name] = { id: gl.createBuffer(), n: 0 });
      b.n = data.length / 7;
      gl.bindBuffer(gl.ARRAY_BUFFER, b.id);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
    }

    function drawBuf(prog, name, mode) {
      const b = buffers[name];
      if (!gl || !b || !b.n) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, b.id);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 28, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 28, 24);
      gl.drawArrays(mode, 0, b.n);
    }

    function paintBuffers() {
      if (!gl) return;
      const n = nodes.length;
      const crowd = Math.min(1, Math.sqrt(70 / Math.max(n, 1)));
      const thin = Math.min(1, Math.sqrt(90 / Math.max(lines.length, 1)));
      const pts = [];
      const ls = [];
      const mine = sel >= 0 ? near[sel] : null;
      const isLit = (i) => !mine || i === sel || mine.has(i);
      const nowPerf = getPerfNow();

      for (let i = 0; i < n; i++) {
        if (!at[i]) continue;
        const nd = nodes[i] || {};
        const disputed = isNodeDisputed(nd);
        const stale = isNodeStale(nd);
        const bloomRem = bloomUntil[i] > nowPerf ? (bloomUntil[i] - nowPerf) / 2400 : 0;
        const easeOut = bloomRem > 0 ? 1 - Math.pow(1 - bloomRem, 2) : 0;

        const base = LOBE_COLORS[nodeLobe[i] || 1];
        const col =
          i === sel
            ? HOT
            : disputed
              ? [1.0, 0.22, 0.24]
              : base.map((x, k) => x * 0.62 + WHITE[k] * 0.38);

        let mult = isLit(i) ? 1.25 : 0.28;
        let sz = (17 + 7 * Math.sqrt(Math.min(deg[i], 16))) * (0.48 + 0.52 * crowd) * (i === sel ? 1.4 : 1);

        if (stale && i !== sel) {
          mult *= 0.36;
          sz *= 0.78;
        }
        if (easeOut > 0) {
          sz *= 1.0 + 0.8 * easeOut;
          mult *= 1.0 + 0.8 * easeOut;
        }
        pts.push(...at[i], ...tint(col, mult), sz);
      }
      for (const [a, b, i, j, meta] of lines) {
        const lit = mine && (i === sel || j === sel);
        const edgePlasticity = meta && typeof meta.plasticity === 'number' ? meta.plasticity : 1.0;
        const edgeDisputed = Boolean(meta && meta.disputed) || isNodeDisputed(nodes[i]) || isNodeDisputed(nodes[j]);
        const baseEdgeCol = lit ? HOT : edgeDisputed ? [1.0, 0.22, 0.24] : [0.36, 0.62, 1.0];
        let edgeIntensity = lit ? 0.98 : mine ? 0.1 : 0.9 * thin;
        if (edgePlasticity > 1.25 && (!mine || lit)) {
          edgeIntensity *= 1.35;
        }
        const col = tint(baseEdgeCol, edgeIntensity);
        ls.push(...a, ...col, 0, ...b, ...col, 0);
      }
      fillBuf('notes', pts);
      fillBuf('links', ls);
    }

    function project(p) {
      const x = M[0] * p[0] + M[1] * p[1] + M[2] * p[2];
      const y = M[3] * p[0] + M[4] * p[1] + M[5] * p[2];
      const z = M[6] * p[0] + M[7] * p[1] + M[8] * p[2];
      const d = dist - z;
      return [(x * F[0] / d + 1) * W * 0.5, (1 - y * F[1] / d) * H * 0.5, z];
    }

    function rebuildLabels() {
      const ids = [];
      const seen = new Set();
      const push = (i) => {
        if (i >= 0 && i < nodes.length && !seen.has(i)) {
          seen.add(i);
          ids.push(i);
        }
      };
      push(sel);
      push(over);
      if (sel >= 0 && near[sel]) {
        let count = 0;
        for (const j of near[sel].keys()) {
          push(j);
          if (++count >= 8) break;
        }
      } else {
        for (const i of busyOrder) push(i);
      }
      namesEl.replaceChildren();
      tags = ids.map((i) => {
        const el = document.createElement('span');
        el.textContent = nodes[i].title;
        const classes = [];
        if (i === sel || i === over) classes.push('on');
        if (isNodeDisputed(nodes[i])) classes.push('disputed');
        if (classes.length) el.className = classes.join(' ');
        namesEl.appendChild(el);
        return { i, el, w: el.offsetWidth || 90, h: el.offsetHeight || 24 };
      });
    }

    function placeLabels() {
      const used = [];
      let room = sel >= 0 ? 12 : 9;
      for (const t of tags) {
        if (!at[t.i]) continue;
        const [x, y, z] = project(at[t.i]);
        const l = Math.max(6, Math.min(W - t.w - 6, x + 12));
        const top = y - t.h * 0.5;
        const must = t.i === sel || t.i === over;
        const ok =
          must ||
          (room > 0 &&
            z > 0.02 &&
            top > 6 &&
            top + t.h < H - 6 &&
            !used.some(
              (u) => l < u[0] + u[2] + 6 && u[0] < l + t.w + 6 && top < u[1] + u[3] + 4 && u[1] < top + t.h + 4
            ));
        t.el.style.visibility = ok ? 'visible' : 'hidden';
        if (ok) {
          room--;
          used.push([l, top, t.w, t.h]);
          t.el.style.transform = `translate(${l.toFixed(1)}px,${top.toFixed(1)}px)`;
        }
      }
    }

    function chooseNode(idx) {
      sel = idx >= 0 && idx < nodes.length ? idx : -1;
      if (selectEl) selectEl.value = sel >= 0 ? String(sel) : '';
      if (cardEl) {
        if (sel < 0) {
          cardEl.hidden = true;
        } else {
          const node = nodes[sel];
          const titleEl = document.getElementById('hero-brain-card-title');
          const metaEl = document.getElementById('hero-brain-card-meta');
          const descEl = document.getElementById('hero-brain-card-desc');
          const linksEl = document.getElementById('hero-brain-card-links');
          const disputed = isNodeDisputed(node);
          const stale = isNodeStale(node);
          if (titleEl) titleEl.textContent = node.title;
          if (metaEl) {
            metaEl.replaceChildren();
            if (node.isSkill) {
              const lvl =
                node.levelNum === 3
                  ? 'Lv.3 Verified'
                  : node.levelNum === 2
                    ? 'Lv.2 Trusted'
                    : 'Lv.1 Draft';
              const provMap = {
                first_party_sop: 'My SOP',
                external_video: 'External Video',
                mined_session: 'Mined Session',
              };
              const provLabel = provMap[String(node.provenance || '').toLowerCase()] || String(node.provenance || 'Skill');
              const retPct = `${Math.round((Number(node.retention) || 0) * 100)}%`;
              const plastStr = `${(Number(node.plasticity) || 1).toFixed(2)}x`;
              const summaryText = `${lvl} · ${provLabel} · ${plastStr} · ${retPct} · ${node.workedCount || 0}/${node.outdatedCount || 0}${stale ? ' [stale]' : ''}`;
              metaEl.appendChild(document.createTextNode(summaryText));
            } else {
              const baseMeta = node.type ? `${node.type} · ${deg[sel]} links` : `${deg[sel]} links`;
              metaEl.appendChild(document.createTextNode(baseMeta));
            }
            if (disputed) {
              const warnBadge = document.createElement('span');
              warnBadge.className = 'hero-brain-badge-disputed';
              warnBadge.textContent = 'disputed';
              metaEl.appendChild(document.createTextNode(' '));
              metaEl.appendChild(warnBadge);
            }
          }
          if (descEl) descEl.textContent = node.desc || '';
          if (linksEl) {
            linksEl.replaceChildren();
            for (const [j, rel] of near[sel].entries()) {
              const li = document.createElement('li');
              const btn = document.createElement('button');
              btn.type = 'button';
              btn.textContent = rel ? `${nodes[j].title} (${rel})` : nodes[j].title;
              btn.addEventListener('click', () => chooseNode(j));
              li.appendChild(btn);
              linksEl.appendChild(li);
            }
          }
          cardEl.hidden = false;
          if (at[sel]) {
            const p = at[sel];
            goal = {
              yaw: -Math.atan2(p[0], p[2]),
              pitch: Math.max(-1.0, Math.min(1.0, Math.asin(Math.max(-0.95, Math.min(0.95, p[1] / (Math.hypot(p[0], p[1], p[2]) || 1)))))),
              dist: 2.55,
            };
          }
        }
      }
      paintBuffers();
      rebuildLabels();
      wake();
    }

    function sampleFlowPath(pathEl, p1, mx, my, p2, count) {
      let totalLen = 0;
      const pts = [];
      try {
        if (
          pathEl &&
          typeof pathEl.getTotalLength === 'function' &&
          typeof pathEl.getPointAtLength === 'function'
        ) {
          totalLen = pathEl.getTotalLength();
          if (totalLen > 1) {
            for (let s = 0; s < count; s++) {
              const frac = count > 1 ? s / (count - 1) : 0;
              const pt = pathEl.getPointAtLength(frac * totalLen);
              pts.push([pt.x, pt.y]);
            }
            return { len: totalLen, pts };
          }
        }
      } catch (_err) {
        // Fallback to analytical quadratic Bezier sampling in non-browser harnesses.
      }
      for (let s = 0; s < count; s++) {
        const t = count > 1 ? s / (count - 1) : 0;
        const u = 1 - t;
        pts.push([
          u * u * p1[0] + 2 * u * t * mx + t * t * p2[0],
          u * u * p1[1] + 2 * u * t * my + t * t * p2[1],
        ]);
      }
      totalLen = Math.hypot(p2[0] - p1[0], p2[1] - p1[1]);
      return { len: totalLen, pts };
    }

    // Geometry layout only — called on init, resize, tab switch, and applyView() (never per rAF frame)
    function layoutFlowPaths() {
      const svg = document.getElementById('hero-flow-svg');
      const toBrain = document.getElementById('hero-flow-to-brain');
      const toAgents = document.getElementById('hero-flow-to-agents');
      const keepEl = document.getElementById('hero-say-keep');
      const recallEl = document.getElementById('hero-say-recall');
      if (!svg || !heroWrap || !toBrain || !toAgents || !keepEl || !recallEl) return;

      const wrapRect = heroWrap.getBoundingClientRect();
      if (!wrapRect.width || !wrapRect.height) return;
      const cvRect = cv.getBoundingClientRect();
      if (!cvRect.width || !cvRect.height) return;

      const stacked = cvRect.left - wrapRect.left < 40;
      const midOf = (selector, fallbackX, fallbackY) => {
        const el = heroWrap.querySelector(selector);
        if (!el) return [fallbackX, fallbackY];
        const r = el.getBoundingClientRect();
        if (!r.width && !r.height) return [fallbackX, fallbackY];
        return [(r.left + r.right) * 0.5 - wrapRect.left, (r.top + r.bottom) * 0.5 - wrapRect.top];
      };

      const cx = cvRect.left - wrapRect.left + cvRect.width * 0.5;
      const cy = cvRect.top - wrapRect.top + cvRect.height * 0.5;
      const span = Math.min(cvRect.width, cvRect.height) * 0.34;

      const aBase = midOf('.brain-vault, .zone', wrapRect.width * 0.38, wrapRect.height * 0.72);
      const a = stacked
        ? [wrapRect.width * 0.45, Math.min(wrapRect.height * 0.46, aBase[1])]
        : [Math.max(aBase[0] + 64, wrapRect.width * 0.43), Math.min(wrapRect.height - 96, aBase[1] + 22)];
      const b = stacked ? [cx - span * 0.25, cy - span * 0.9] : [cx - span * 0.85, cy + span * 0.35];
      const c = stacked ? [cx + span * 0.55, cy - span * 0.8] : [cx - span * 0.55, cy - span * 0.85];
      const d = midOf('.stage .tag', wrapRect.width * 0.16, wrapRect.height * 0.26);
      d[1] = Math.max(26, d[1] - 18);

      const bend = (p1, p2, sag) => {
        const mx = (p1[0] + p2[0]) * 0.5;
        const my = (p1[1] + p2[1]) * 0.5 + sag;
        return {
          mx,
          my,
          d: `M${p1[0].toFixed(1)} ${p1[1].toFixed(1)} Q${mx.toFixed(1)} ${my.toFixed(1)} ${p2[0].toFixed(1)} ${p2[1].toFixed(1)}`,
          mid: [0.25 * p1[0] + 0.5 * mx + 0.25 * p2[0], 0.25 * p1[1] + 0.5 * my + 0.25 * p2[1]],
        };
      };

      const lowerArc = bend(a, b, stacked ? 18 : 34);
      const upperArc = bend(c, d, stacked ? -22 : -46);
      toBrain.setAttribute('d', lowerArc.d);
      toAgents.setAttribute('d', upperArc.d);

      const brainSample = sampleFlowPath(toBrain, a, lowerArc.mx, lowerArc.my, b, FLOW_SAMPLES);
      const agentsSample = sampleFlowPath(toAgents, c, upperArc.mx, upperArc.my, d, FLOW_SAMPLES);
      flowCache.toBrainLen = brainSample.len;
      flowCache.toBrainPts = brainSample.pts;
      flowCache.toAgentsLen = agentsSample.len;
      flowCache.toAgentsPts = agentsSample.pts;

      const placePill = (el, pt) => {
        const w = el.offsetWidth || 180;
        const h = el.offsetHeight || 32;
        const left = Math.max(12, Math.min(wrapRect.width - w - 12, pt[0] - w * 0.5));
        const top = Math.max(10, Math.min(wrapRect.height - h - 54, pt[1] - h * 0.5));
        el.style.transform = `translate(${left.toFixed(1)}px,${top.toFixed(1)}px)`;
      };
      placePill(keepEl, lowerArc.mid);
      placePill(recallEl, upperArc.mid);

      if (!stillMq.matches && !flowBeads.length) {
        const ns = 'http://www.w3.org/2000/svg';
        for (const [track, color] of [
          ['toBrain', '#ffb020'],
          ['toAgents', '#7fb0ff'],
        ]) {
          for (let k = 0; k < 3; k++) {
            const dot = document.createElementNS(ns, 'circle');
            dot.setAttribute('r', '3.5');
            dot.setAttribute('fill', color);
            svg.appendChild(dot);
            flowBeads.push({ dot, track, phase: k / 3 });
          }
        }
      }
      animateFlowBeads(0, true);
    }

    // Zero DOM geometry reads — cheap linear interpolation over cached path samples (~30fps)
    function animateFlowBeads(now, force) {
      if (stillMq.matches || !flowBeads.length) return;
      if (!force && now && now - lastBeadAnimateMs < 33) return;
      if (now) lastBeadAnimateMs = now;
      for (let i = 0; i < flowBeads.length; i++) {
        const bead = flowBeads[i];
        const pts = bead.track === 'toBrain' ? flowCache.toBrainPts : flowCache.toAgentsPts;
        const len = bead.track === 'toBrain' ? flowCache.toBrainLen : flowCache.toAgentsLen;
        if (len <= 1 || pts.length < 2) continue;
        const raw = (clock * 0.14 + bead.phase) % 1;
        const frac = raw < 0 ? raw + 1 : raw;
        const scaled = frac * (pts.length - 1);
        const idx = Math.floor(scaled);
        const next = idx + 1 < pts.length ? idx + 1 : idx;
        const alpha = scaled - idx;
        const x = pts[idx][0] + (pts[next][0] - pts[idx][0]) * alpha;
        const y = pts[idx][1] + (pts[next][1] - pts[idx][1]) * alpha;
        bead.dot.setAttribute('cx', x.toFixed(1));
        bead.dot.setAttribute('cy', y.toFixed(1));
      }
    }

    function draw2DFallback() {
      if (!ctx2d) return;
      ctx2d.clearRect(0, 0, cv.width, cv.height);
      ctx2d.save();
      ctx2d.scale(px, px);
      for (const c of cells) {
        const [x, y, z] = project(c.p);
        const alpha = Math.max(0.12, Math.min(0.65, 0.32 + z * 0.28));
        const col = LOBE_COLORS[c.lobe];
        ctx2d.fillStyle = `rgba(${Math.round(col[0] * 255)},${Math.round(col[1] * 255)},${Math.round(col[2] * 255)},${alpha.toFixed(2)})`;
        ctx2d.fillRect(x, y, 1.8, 1.8);
      }
      ctx2d.lineWidth = 1;
      ctx2d.strokeStyle = 'rgba(127, 176, 255, 0.35)';
      for (const [a, b] of lines) {
        const p1 = project(a);
        const p2 = project(b);
        ctx2d.beginPath();
        ctx2d.moveTo(p1[0], p1[1]);
        ctx2d.lineTo(p2[0], p2[1]);
        ctx2d.stroke();
      }
      for (let i = 0; i < nodes.length; i++) {
        if (!at[i]) continue;
        const [x, y] = project(at[i]);
        const disputed = isNodeDisputed(nodes[i]);
        const stale = isNodeStale(nodes[i]);
        ctx2d.beginPath();
        ctx2d.arc(x, y, i === sel ? 6 : stale ? 3.2 : 4, 0, Math.PI * 2);
        ctx2d.fillStyle =
          i === sel
            ? '#ffb020'
            : disputed
              ? '#ff383d'
              : stale
                ? 'rgba(219, 234, 254, 0.36)'
                : '#dbeafe';
        ctx2d.fill();
      }
      ctx2d.restore();
    }

    function sizeCanvas() {
      W = cv.clientWidth || 1;
      H = cv.clientHeight || 1;
      px = isSoftwareGl ? 1 : Math.min(global.devicePixelRatio || 1, 2);
      cv.width = Math.round(W * px);
      cv.height = Math.round(H * px);
      const fit = 3.6 * Math.min(1, (W / H) * 0.95);
      F = [fit * (H / W), fit];
      wake();
    }

    function cancelPendingFrame() {
      if (frameTimer !== null && typeof clearTimeout === 'function') {
        clearTimeout(frameTimer);
        frameTimer = null;
      }
    }

    function wake() {
      cancelPendingFrame();
      if (!queued && typeof global.requestAnimationFrame === 'function') {
        queued = true;
        global.requestAnimationFrame(frame);
      }
    }

    function frame(now) {
      queued = false;
      if (activeTabId !== 'tab-factory' || (typeof document !== 'undefined' && document.hidden)) {
        return;
      }
      const frameStart = typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : 0;
      const dt = Math.min(0.05, (now - lastTs) / 1000 || 0);
      lastTs = now;
      if (goal) {
        const k = stillMq.matches ? 1 : 1 - Math.exp(-dt * 6);
        let turn = (goal.yaw - yaw) % 6.2832;
        turn -= 6.2832 * Math.round(turn / 6.2832);
        yaw += turn * k;
        pitch += (goal.pitch - pitch) * k;
        dist += (goal.dist - dist) * k;
        if (Math.abs(turn) + Math.abs(goal.pitch - pitch) + Math.abs(goal.dist - dist) < 0.002) {
          goal = null;
        }
      } else if (spin && sel < 0) {
        yaw += dt * 0.14;
      }
      if (!stillMq.matches) clock += dt;

      const cy = Math.cos(yaw);
      const sy = Math.sin(yaw);
      const cp = Math.cos(pitch);
      const sp = Math.sin(pitch);
      M = [cy, sp * sy, -cp * sy, 0, cp, sp, sy, -sp * cy, cp * cy];

      const perfNow = getPerfNow();
      const hasActiveBloom = bloomUntil.some((exp) => exp > perfNow);
      if (hasActiveBloom) {
        paintBuffers();
      }

      if (gl && !gl.isContextLost()) {
        gl.viewport(0, 0, cv.width, cv.height);
        gl.clear(gl.COLOR_BUFFER_BIT);
        const run = [];
        if (!stillMq.matches && lines.length > 0) {
          const sparkLines = lines.slice().sort((a, b) => {
            const pa = a[4] && typeof a[4].plasticity === 'number' && a[4].plasticity > 1.25 ? 1 : 0;
            const pb = b[4] && typeof b[4].plasticity === 'number' && b[4].plasticity > 1.25 ? 1 : 0;
            return pb - pa;
          });
          const sparkCount = Math.min(sparkLines.length, 90);
          for (let i = 0; i < sparkCount; i++) {
            const l = sparkLines[Math.floor((i * sparkLines.length) / sparkCount)];
            const edgePlasticity = l[4] && typeof l[4].plasticity === 'number' ? l[4].plasticity : 1.0;
            const speedMult = edgePlasticity > 1.25 ? 1.85 : 1.0;
            const k = (clock * (0.16 + (i % 7) * 0.03) * speedMult + i * 0.618) % 1;
            if (sel < 0 || l[2] === sel || l[3] === sel) {
              const sparkCol = edgePlasticity > 1.25 ? [1.0, 0.84, 0.38] : [1.0, 0.68, 0.3];
              run.push(
                l[0][0] + (l[1][0] - l[0][0]) * k,
                l[0][1] + (l[1][1] - l[0][1]) * k,
                l[0][2] + (l[1][2] - l[0][2]) * k,
                ...tint(sparkCol, Math.sin(k * 3.1416) * (edgePlasticity > 1.25 ? 1.25 : 1.0)),
                edgePlasticity > 1.25 ? 10 : 8
              );
            }
          }
        }
        fillBuf('sparks', run);
        for (const [prog, list, mode] of [
          [P2, ['web', 'links'], gl.LINES],
          [P1, ['cells', 'sparks', 'notes'], gl.POINTS],
        ]) {
          gl.useProgram(prog);
          gl.uniformMatrix3fv(prog.u.r, false, M);
          gl.uniform2fv(prog.u.f, F);
          gl.uniform1f(prog.u.d, dist);
          gl.uniform1f(prog.u.px, px);
          gl.uniform1f(prog.u.t, clock);
          for (const bName of list) drawBuf(prog, bName, mode);
        }
      } else {
        draw2DFallback();
      }

      placeLabels();
      animateFlowBeads(now);
      const frameElapsed =
        frameStart && typeof performance !== 'undefined' && typeof performance.now === 'function'
          ? performance.now() - frameStart
          : 0;
      if (frameElapsed > 26) {
        slowFrames = Math.min(10, slowFrames + 1);
      } else if (slowFrames > 0) {
        slowFrames--;
      }
      const keepAnimating =
        activeTabId === 'tab-factory' &&
        !(typeof document !== 'undefined' && document.hidden) &&
        (goal || hasActiveBloom || (!stillMq.matches && (!isSoftwareGl || spin)));
      if (keepAnimating) {
        if (isSoftwareGl || slowFrames >= 2) {
          cancelPendingFrame();
          frameTimer = setTimeout(() => {
            frameTimer = null;
            wake();
          }, isSoftwareGl ? 140 : 65);
        } else {
          wake();
        }
      }
    }

    function pickAtClient(clientX, clientY) {
      const rect = cv.getBoundingClientRect();
      const mx = clientX - rect.left;
      const my = clientY - rect.top;
      let best = -1;
      let bestDist = 26 * 26;
      for (let i = 0; i < nodes.length; i++) {
        if (!at[i]) continue;
        const [x, y] = project(at[i]);
        const d = (x - mx) ** 2 + (y - my) ** 2;
        if (d < bestDist) {
          bestDist = d;
          best = i;
        }
      }
      return best;
    }

    // Pointer orbit & click-to-inspect
    cv.addEventListener('pointerdown', (e) => {
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      goal = null;
      drag = { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY };
      try {
        cv.setPointerCapture(e.pointerId);
      } catch (_err) {
        // Ignore capture failure.
      }
    });
    cv.addEventListener('pointermove', (e) => {
      if (drag) {
        yaw -= (e.clientX - drag.x) * 0.007;
        pitch = Math.max(-1.2, Math.min(1.2, pitch + (e.clientY - drag.y) * 0.007));
        drag.x = e.clientX;
        drag.y = e.clientY;
        wake();
      } else {
        const hit = pickAtClient(e.clientX, e.clientY);
        if (hit !== over) {
          over = hit;
          cv.style.cursor = hit >= 0 ? 'pointer' : 'grab';
          rebuildLabels();
          wake();
        }
      }
    });
    cv.addEventListener('pointerup', (e) => {
      if (!drag) return;
      const moved = Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy);
      drag = null;
      if (moved < 6) {
        const hit = pickAtClient(e.clientX, e.clientY);
        chooseNode(hit === sel ? -1 : hit);
      }
    });
    cv.addEventListener('pointercancel', () => {
      drag = null;
    });
    cv.addEventListener(
      'wheel',
      (e) => {
        if (Math.abs(e.deltaY) < 1) return;
        e.preventDefault();
        goal = null;
        dist = Math.max(1.8, Math.min(5.8, dist + Math.sign(e.deltaY) * 0.22));
        wake();
      },
      { passive: false }
    );
    cv.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      let handled = true;
      if (e.key === 'ArrowLeft') yaw -= 0.2;
      else if (e.key === 'ArrowRight') yaw += 0.2;
      else if (e.key === 'ArrowUp') pitch = Math.min(1.2, pitch + 0.14);
      else if (e.key === 'ArrowDown') pitch = Math.max(-1.2, pitch - 0.14);
      else if (e.key === '+' || e.key === '=') dist = Math.max(1.8, dist - 0.28);
      else if (e.key === '-') dist = Math.min(5.8, dist + 0.28);
      else if (e.key === '0' || e.key === 'r' || e.key === 'R') {
        goal = Object.assign({}, VIEW);
        chooseNode(-1);
      } else {
        handled = false;
      }
      if (handled) {
        e.preventDefault();
        wake();
      }
    });

    if (selectEl) {
      selectEl.addEventListener('change', () => {
        chooseNode(selectEl.value === '' ? -1 : Number(selectEl.value));
      });
    }
    if (spinBtn) {
      spinBtn.addEventListener('click', () => {
        spin = !spin;
        updateSpinLabel();
        wake();
      });
    }
    if (zoomInBtn) {
      zoomInBtn.addEventListener('click', () => {
        goal = null;
        dist = Math.max(1.8, dist - 0.35);
        wake();
      });
    }
    if (zoomOutBtn) {
      zoomOutBtn.addEventListener('click', () => {
        goal = null;
        dist = Math.min(5.8, dist + 0.35);
        wake();
      });
    }
    if (resetBtn) {
      resetBtn.addEventListener('click', () => {
        goal = Object.assign({}, VIEW);
        chooseNode(-1);
      });
    }
    if (closeBtn) {
      closeBtn.addEventListener('click', () => chooseNode(-1));
    }
    if (openFullBtn) {
      openFullBtn.addEventListener('click', () => switchTab('tab-brain'));
    }

    initWebGL();
    updateSpinLabel();
    setGraphData(STARTER_NODES, STARTER_LINKS, { entities: 0, edges: 0, communities: 0 });
    sizeCanvas();
    layoutFlowPaths();

    global.addEventListener('resize', () => {
      sizeCanvas();
      layoutFlowPaths();
    });
    global.addEventListener('pf:tabchange', (ev) => {
      if (ev && ev.detail && ev.detail.tabId === 'tab-factory') {
        fitStage();
        sizeCanvas();
        layoutFlowPaths();
        const nowPerf = getPerfNow();
        if (bloomUntil.some((exp) => exp > nowPerf)) {
          paintBuffers();
          wake();
        }
      } else {
        cancelPendingFrame();
      }
    });
    if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
      document.addEventListener('visibilitychange', () => {
        if (document.hidden) {
          cancelPendingFrame();
        } else if (activeTabId === 'tab-factory') {
          lastTs = 0;
          wake();
        }
      });
    }

    function hydrateHeroBrain() {
      if (!PF.liveMode) return Promise.resolve();
      return Promise.allSettled([
        requestJson('/api/graph/snapshot?max_nodes=60', { method: 'GET' }),
        requestJson('/api/brain/skills', { method: 'GET' }),
      ])
        .then(([snapRes, skillsRes]) => {
          const snap = snapRes.status === 'fulfilled' ? snapRes.value : null;
          const skillsData = skillsRes.status === 'fulfilled' ? skillsRes.value : null;
          const rawSnapNodes = snap && Array.isArray(snap.nodes) ? snap.nodes.slice(0, 60) : [];
          const rawSkillNodes =
            skillsData && Array.isArray(skillsData.skill_nodes)
              ? skillsData.skill_nodes
                  .filter((sk) => {
                    if (!sk || !sk.id) return false;
                    const lvNum = typeof sk.level_num === 'number' ? sk.level_num : 0;
                    const lvStr = String(sk.level || '').toLowerCase();
                    return (
                      lvNum > 0 &&
                      lvStr !== 'lv0_quarantined' &&
                      String(sk.status || '').toLowerCase() !== 'quarantined'
                    );
                  })
                  .slice(0, 20)
              : [];

          if (rawSnapNodes.length === 0 && rawSkillNodes.length === 0) {
            return;
          }

          isLiveGraph = true;
          const idxById = new Map();
          const mappedNodes = [];

          for (const nd of rawSnapNodes) {
            const idx = mappedNodes.length;
            idxById.set(nd.id, idx);
            mappedNodes.push({
              id: nd.id,
              title: nd.label || nd.id,
              type: nd.entity_type || 'concept',
              desc: nd.description || '',
              isSkill: false,
            });
          }

          for (const sk of rawSkillNodes) {
            if (mappedNodes.length >= 80) break;
            const idx = mappedNodes.length;
            const domainLobe = Number.isFinite(Number(sk.domain_lobe))
              ? Math.max(0, Math.min(4, Math.floor(Number(sk.domain_lobe))))
              : 0;
            const plasticity = Number.isFinite(Number(sk.plasticity)) ? Number(sk.plasticity) : 1.0;
            const retention = Number.isFinite(Number(sk.retention)) ? Number(sk.retention) : 1.0;
            const levelNum = Number.isFinite(Number(sk.level_num)) ? Number(sk.level_num) : 1;
            const status = String(sk.status || 'active').toLowerCase();
            const staleCandidate = Boolean(sk.stale_candidate) || retention < 0.45;
            const proofSummary =
              Array.isArray(sk.proof_refs) && sk.proof_refs.length > 0
                ? sk.proof_refs
                    .slice(0, 2)
                    .map((p) => {
                      const sec = Number(p && p.t_sec) || 0;
                      const mm = String(Math.floor(sec / 60)).padStart(2, '0');
                      const ss = String(sec % 60).padStart(2, '0');
                      return p && p.source_uri ? `${p.source_uri}#t=${mm}:${ss}` : `#t=${mm}:${ss}`;
                    })
                    .join(', ')
                : '';
            idxById.set(sk.id, idx);
            idxById.set(`skill:${sk.id}`, idx);
            mappedNodes.push({
              id: sk.id,
              skillId: sk.id,
              title: sk.title || sk.id,
              type: 'skill',
              desc: proofSummary ? `${sk.scope || 'default'} · ${proofSummary}` : sk.scope || 'default',
              isSkill: true,
              domainLobe,
              level: sk.level || '',
              levelNum,
              provenance: sk.provenance || 'mined_session',
              status,
              plasticity,
              retention,
              staleCandidate,
              workedCount: Number(sk.worked_count) || 0,
              outdatedCount: Number(sk.outdated_count) || 0,
              linkedEntityIds: Array.isArray(sk.linked_entity_ids) ? sk.linked_entity_ids : [],
            });
          }

          const mappedLinks = [];
          if (snap && Array.isArray(snap.edges)) {
            for (const ed of snap.edges) {
              const a = idxById.get(ed.source);
              const b = idxById.get(ed.target);
              if (a !== undefined && b !== undefined && a !== b) {
                mappedLinks.push([a, b, ed.relation || '', { plasticity: 1.0, disputed: false, isSkill: false }]);
              }
            }
          }

          for (let i = 0; i < mappedNodes.length; i++) {
            const node = mappedNodes[i];
            if (!node.isSkill || !Array.isArray(node.linkedEntityIds)) continue;
            const edgeDisputed = node.status === 'disputed' || node.plasticity < 0.85;
            for (const entId of node.linkedEntityIds) {
              const targetIdx = idxById.get(entId);
              if (targetIdx !== undefined && targetIdx !== i) {
                mappedLinks.push([
                  i,
                  targetIdx,
                  'skill',
                  { plasticity: node.plasticity, disputed: edgeDisputed, isSkill: true },
                ]);
              }
            }
          }

          setGraphData(mappedNodes, mappedLinks, {
            entities: (snap && snap.total_entities) || rawSnapNodes.length + rawSkillNodes.length,
            edges: (snap && snap.total_edges) || mappedLinks.length,
            communities:
              (snap && snap.total_communities) ||
              (snap && Array.isArray(snap.communities) ? snap.communities.length : 0),
          });

          if (pendingBloomSkillId) {
            const targetIdx = nodes.findIndex(
              (nd) => nd.id === pendingBloomSkillId || nd.skillId === pendingBloomSkillId
            );
            pendingBloomSkillId = '';
            if (targetIdx >= 0) {
              const nowPerf = getPerfNow();
              const expiry = nowPerf + 2400;
              bloomById.set(nodes[targetIdx].id, expiry);
              bloomUntil[targetIdx] = expiry;
              if (!drag && !goal && sel < 0 && at[targetIdx]) {
                const p = at[targetIdx];
                goal = {
                  yaw: -Math.atan2(p[0], p[2]),
                  pitch: Math.max(
                    -1.0,
                    Math.min(
                      1.0,
                      Math.asin(Math.max(-0.95, Math.min(0.95, p[1] / (Math.hypot(p[0], p[1], p[2]) || 1))))
                    )
                  ),
                  dist: Math.min(dist, 2.85),
                };
              }
              paintBuffers();
              rebuildLabels();
              wake();
            }
          }
        })
        .catch(() => {
          // Keep luminous starter constellation when graph/skills have not been built yet.
        });
    }

    global.addEventListener('pf:skill-approved', (ev) => {
      const detail = (ev && ev.detail) || {};
      const skillObj = detail.skillNode || detail.skill || null;
      const skillId = skillObj && skillObj.id ? String(skillObj.id) : '';
      const nowPerf = getPerfNow();
      if (skillId) {
        const expiry = nowPerf + 2400;
        bloomById.set(skillId, expiry);
        pendingBloomSkillId = skillId;
        const existingIdx = nodes.findIndex((nd) => nd.id === skillId || nd.skillId === skillId);
        if (existingIdx >= 0) {
          bloomUntil[existingIdx] = expiry;
          if (!drag && !goal && sel < 0 && at[existingIdx]) {
            const p = at[existingIdx];
            goal = {
              yaw: -Math.atan2(p[0], p[2]),
              pitch: Math.max(
                -1.0,
                Math.min(
                  1.0,
                  Math.asin(Math.max(-0.95, Math.min(0.95, p[1] / (Math.hypot(p[0], p[1], p[2]) || 1))))
                )
              ),
              dist: Math.min(dist, 2.85),
            };
          }
          paintBuffers();
          rebuildLabels();
          wake();
        }
      }
      hydrateHeroBrain();
    });

    global.addEventListener('pf:livemode', (ev) => {
      if (ev && ev.detail && ev.detail.liveMode) {
        hydrateHeroBrain();
      }
    });

    // Hydrate with live Second Brain Knowledge Graph & Evolving Skills when server is running
    if (PF.liveMode) {
      hydrateHeroBrain();
    }

    PF.updateHeroFlow = layoutFlowPaths;
    PF.refreshHeroBrainData = hydrateHeroBrain;
    PF.refreshHeroBrainLabels = () => {
      updateSpinLabel();
      updateHeroCountText(lastGraphStats.entities, lastGraphStats.edges, lastGraphStats.communities);
    };
  }

  // --- 8. Home Quick-Start Bar ("เริ่มใช้งานใน 1 คลิก") --------------------

  function formatQuickScore(rawScore) {
    const score = Number(rawScore);
    if (!Number.isFinite(score) || score <= 0) return '';
    if (score >= 0.05 && score <= 1) return `${Math.round(score * 100)}%`;
    return score.toFixed(3);
  }

  function initHomeQuickStart() {
    // 0) 1-Click Auto-Connect All AI Apps directly from Home
    const autoConnectBtn = document.getElementById('qs-auto-install-mcp-btn');
    const connectStatus = document.getElementById('qs-connect-status');
    if (autoConnectBtn && !autoConnectBtn.dataset.pfQsBound) {
      autoConnectBtn.dataset.pfQsBound = '1';
      autoConnectBtn.addEventListener('click', async () => {
        const isTh = getLang() === 'th';
        if (PF.liveMode !== true) {
          notify(
            isTh ? 'กรุณารัน panyaforge เพื่อเชื่อมต่ออัตโนมัติ' : 'Run panyaforge to auto-connect AI apps',
            'info'
          );
          return;
        }
        const orig = autoConnectBtn.textContent;
        autoConnectBtn.disabled = true;
        autoConnectBtn.textContent = isTh ? 'กำลังเชื่อมต่อ…' : 'Connecting…';
        try {
          const res = await requestJson('/api/mcp/install', {
            method: 'POST',
            body: { clients: [], all_clients: true },
          });
          const results = Array.isArray(res && res.results) ? res.results : [];
          const connected = results.filter((r) => r.installed);
          const names = connected.map((r) => r.name || r.client_id).join(', ');
          const msg = connected.length > 0
            ? (isTh
                ? `เชื่อมต่อสำเร็จ ${connected.length} แอป (${names}) — เปิดแชตใหม่ในแอป AI ได้เลย!`
                : `Connected ${connected.length} AI app(s) (${names}) — open a new session to use!`)
            : (isTh
                ? 'ไม่พบแอป AI ที่ติดตั้งในเครื่อง กด "ตั้งค่า MCP & API" เพื่อคัดลอก URL ได้เลย'
                : 'No local AI apps detected — click "MCP & API Settings" to copy your live MCP/API URL.');
          if (connectStatus) {
            connectStatus.innerHTML = `<span class="mcp-badge-detected">✅ ${esc(msg)}</span>`;
          }
          notify(msg, 'success');
        } catch (err) {
          const errText = (err && err.message) || String(err);
          if (connectStatus) {
            connectStatus.innerHTML = `<span class="qs-status-err">${esc(errText)}</span>`;
          }
          notify(errText, 'error');
        } finally {
          autoConnectBtn.disabled = false;
          autoConnectBtn.textContent = orig;
        }
      });
    }

    // 1) Connect AI button -> switch to Second Brain tab & scroll to MCP setup card
    const connectBtn = document.getElementById('qs-connect-ai-btn');
    if (connectBtn && !connectBtn.dataset.pfQsBound) {
      connectBtn.dataset.pfQsBound = '1';
      connectBtn.addEventListener('click', () => {
        switchTab('tab-brain');
        const scrollToMcp = () => {
          const target =
            document.getElementById('brain-mcp-card') ||
            document.querySelector('.brain-mcp-grid') ||
            document.getElementById('mcp-client-select') ||
            document.querySelector('#tab-brain .brain-mcp-toolbar');
          if (target && typeof target.scrollIntoView === 'function') {
            target.scrollIntoView({ behavior: 'smooth', block: 'center' });
          }
        };
        if (typeof global.requestAnimationFrame === 'function') {
          global.requestAnimationFrame(() => setTimeout(scrollToMcp, 40));
        } else {
          scrollToMcp();
        }
      });
    }

    // 2) Ask AI Brain quick search form -> POST /api/rag/query
    const askForm = document.getElementById('qs-ask-form');
    if (askForm && !askForm.dataset.pfQsBound) {
      askForm.dataset.pfQsBound = '1';
      const askInput = document.getElementById('qs-ask-input');
      const askBtn = document.getElementById('qs-ask-btn');
      const askAnswer = document.getElementById('qs-ask-answer');
      let lastQuery = '';

      if (askAnswer && !askAnswer.dataset.pfQsAnswerBound) {
        askAnswer.dataset.pfQsAnswerBound = '1';
        askAnswer.addEventListener('click', (e) => {
          const openBtn =
            e.target && typeof e.target.closest === 'function'
              ? e.target.closest('[data-qs-open-brain]')
              : null;
          if (!openBtn) return;
          switchTab('tab-brain');
          const brainQueryInput =
            document.getElementById('brain-rag-query') ||
            document.getElementById('brain-query-input');
          if (brainQueryInput && lastQuery) {
            brainQueryInput.value = lastQuery;
          }
        });
      }

      const renderEmptyGuide = () => {
        if (!askAnswer) return;
        const isTh = getLang() === 'th';
        const guide = isTh
          ? 'ยังไม่มีโน้ตในสมอง — กดดึงแชตเก่าหรือเพิ่มกฎด้านข้างได้เลย!'
          : 'No notes in your brain yet — pull past chats or add a rule beside!';
        askAnswer.hidden = false;
        askAnswer.innerHTML = `<div class="qs-answer-empty">${esc(guide)}</div>`;
      };

      askForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const isTh = getLang() === 'th';
        const query = (askInput && askInput.value ? askInput.value : '').trim();
        if (!query) {
          if (askInput && typeof askInput.focus === 'function') askInput.focus();
          return;
        }
        lastQuery = query;

        if (PF.liveMode !== true) {
          renderEmptyGuide();
          return;
        }

        const originalLabel = askBtn ? askBtn.textContent : '';
        if (askBtn) {
          askBtn.disabled = true;
          askBtn.textContent = isTh ? 'กำลังค้นหา...' : 'Searching...';
        }
        if (askAnswer) {
          askAnswer.hidden = false;
          askAnswer.innerHTML = `<div class="qs-answer-loading">${esc(
            isTh ? 'กำลังค้นหาในสมอง AI...' : 'Searching your AI brain...'
          )}</div>`;
        }

        try {
          const resp = await requestJson('/api/rag/query', {
            method: 'POST',
            body: { query, mode: 'hybrid', top_k: 4 },
          });
          const hits = Array.isArray(resp && resp.hits)
            ? resp.hits
            : Array.isArray(resp && resp.results)
              ? resp.results
              : Array.isArray(resp && resp.supporting_chunks)
                ? resp.supporting_chunks
                : [];

          if (!hits.length) {
            renderEmptyGuide();
            return;
          }

          if (askAnswer) {
            const elapsed = Number(resp && resp.elapsed_ms);
            const metaText = isTh
              ? `พบ ${fmtInt(hits.length)} โน้ตที่เกี่ยวข้อง${Number.isFinite(elapsed) ? ` · ${fmtInt(elapsed)} ms` : ''}`
              : `Found ${fmtInt(hits.length)} matching notes${Number.isFinite(elapsed) ? ` · ${fmtInt(elapsed)} ms` : ''}`;
            const cardsHtml = hits
              .slice(0, 4)
              .map((h) => {
                const chunk = (h && h.chunk) || h || {};
                const title =
                  chunk.doc_title ||
                  chunk.title ||
                  chunk.doc_id ||
                  (isTh ? 'โน้ตความจำ' : 'Memory Note');
                const rawText = String(chunk.text || chunk.content || chunk.snippet || '').trim();
                const snippet = rawText.length > 220 ? `${rawText.slice(0, 220)}…` : rawText;
                const scoreText = formatQuickScore(h && h.score);
                const sourceChip = chunk.source || chunk.kind || '';
                return (
                  `<article class="qs-hit-card">` +
                  `<div class="qs-hit-head">` +
                  `<strong class="qs-hit-title">${esc(title)}</strong>` +
                  `<span class="qs-hit-badges">` +
                  (sourceChip ? `<span class="qs-hit-tag">${esc(sourceChip)}</span>` : '') +
                  (scoreText ? `<span class="qs-hit-score">${esc(scoreText)}</span>` : '') +
                  `</span>` +
                  `</div>` +
                  (snippet ? `<p class="qs-hit-snippet">${esc(snippet)}</p>` : '') +
                  `</article>`
                );
              })
              .join('');

            const openAllLabel = isTh ? 'เปิดดูทั้งหมดในสมอง AI' : 'Open all in AI Brain';
            askAnswer.hidden = false;
            askAnswer.innerHTML =
              `<div class="qs-answer-card">` +
              `<div class="qs-answer-meta">${esc(metaText)}</div>` +
              `<div class="qs-hit-list">${cardsHtml}</div>` +
              `<div class="qs-answer-actions">` +
              `<button type="button" class="btn btn-sm" data-qs-open-brain="1">${esc(openAllLabel)}</button>` +
              `</div>` +
              `</div>`;
          }
        } catch (_err) {
          renderEmptyGuide();
        } finally {
          if (askBtn) {
            askBtn.disabled = false;
            askBtn.textContent = originalLabel;
          }
        }
      });
    }

    // 3) Quick Remember standing rule form -> POST /api/brain/remember
    const rememberForm = document.getElementById('qs-remember-form');
    if (rememberForm && !rememberForm.dataset.pfQsBound) {
      rememberForm.dataset.pfQsBound = '1';
      const remInput = document.getElementById('qs-remember-input');
      const remBtn = document.getElementById('qs-remember-btn');
      const remStatus = document.getElementById('qs-remember-status');

      rememberForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const isTh = getLang() === 'th';
        const trimmed = (remInput && remInput.value ? remInput.value : '').trim();
        if (!trimmed) {
          if (remInput && typeof remInput.focus === 'function') remInput.focus();
          return;
        }
        if (PF.liveMode !== true) {
          const msg = isTh
            ? 'โหมดภาพนิ่งไม่สามารถบันทึกกฎได้ กรุณารัน panyaforge serve'
            : 'Static snapshot mode: run panyaforge serve to save rules.';
          if (remStatus) {
            remStatus.hidden = false;
            remStatus.className = 'qs-status qs-status-warn';
            remStatus.textContent = msg;
          }
          notify(msg, 'warn');
          return;
        }

        const originalLabel = remBtn ? remBtn.textContent : '';
        if (remBtn) {
          remBtn.disabled = true;
          remBtn.textContent = isTh ? 'กำลังบันทึก...' : 'Saving...';
        }
        try {
          await requestJson('/api/brain/remember', {
            method: 'POST',
            body: {
              title: trimmed.slice(0, 72),
              content: trimmed,
              kind: 'decision',
              namespace: 'default',
              pinned: true,
              tags: ['standing-rule'],
            },
          });
          if (remInput) remInput.value = '';
          const okMsg = isTh
            ? 'จำไว้แล้ว! AI ทุกตัวที่ต่อ MCP จะรู้กฎนี้ทันที'
            : 'Saved! Every AI connected via MCP now knows this rule.';
          if (remStatus) {
            remStatus.hidden = false;
            remStatus.className = 'qs-status qs-status-ok';
            remStatus.innerHTML = `<span class="badge badge-live">${esc(okMsg)}</span>`;
          }
          notify(okMsg, 'success');
          refreshOverview().catch(() => {
            // Keep current overview if refresh fails.
          });
        } catch (err) {
          const detail = err && err.message ? err.message : String(err);
          const errMsg = isTh ? `บันทึกไม่สำเร็จ: ${detail}` : `Save failed: ${detail}`;
          if (remStatus) {
            remStatus.hidden = false;
            remStatus.className = 'qs-status qs-status-err';
            remStatus.textContent = errMsg;
          }
          notify(errMsg, 'error');
        } finally {
          if (remBtn) {
            remBtn.disabled = false;
            remBtn.textContent = originalLabel;
          }
        }
      });
    }

    // 4) Quick Collect chats button -> click #btn-collect-now or run POST /api/collect
    const qsCollectBtn = document.getElementById('qs-collect-btn');
    if (qsCollectBtn && !qsCollectBtn.dataset.pfQsBound) {
      qsCollectBtn.dataset.pfQsBound = '1';
      qsCollectBtn.addEventListener('click', async () => {
        const isTh = getLang() === 'th';
        const statusEl = document.getElementById('qs-collect-status');
        if (PF.liveMode !== true) {
          const msg = isTh
            ? 'โหมดภาพนิ่งไม่สามารถดึงแชตได้ กรุณารัน panyaforge serve'
            : 'Static snapshot mode: run panyaforge serve to collect live chats.';
          if (statusEl) {
            statusEl.hidden = false;
            statusEl.textContent = msg;
          }
          notify(msg, 'warn');
          return;
        }
        const mainBtn = document.getElementById('btn-collect-now');
        if (mainBtn && !mainBtn.disabled && !statusEl) {
          mainBtn.click();
          return;
        }
        if (isCollecting) return;

        isCollecting = true;
        const originalLabel = qsCollectBtn.textContent;
        qsCollectBtn.disabled = true;
        qsCollectBtn.classList.add('loading');
        qsCollectBtn.textContent = isTh ? 'กำลังดึงแชตเก่า...' : 'Collecting chats...';
        if (statusEl) {
          statusEl.hidden = false;
          statusEl.textContent = isTh ? 'กำลังสแกนและดึงประวัติแชต...' : 'Scanning and collecting chats...';
        }
        try {
          const res = await requestJson('/api/collect', { method: 'POST', body: {} });
          const totals = extractCollectTotals(res);
          const msg = isTh
            ? `ดึงแชตสำเร็จ: ${fmtInt(totals.messages)} ข้อความใหม่ (${fmtInt(totals.sessions)} เซสชัน)`
            : `Collected ${fmtInt(totals.messages)} new messages (${fmtInt(totals.sessions)} sessions)`;
          if (statusEl) {
            statusEl.hidden = false;
            statusEl.textContent = msg;
          }
          notify(msg, 'success');
          await refreshOverview();
        } catch (err) {
          const detail = err && err.message ? err.message : String(err);
          const errMsg = isTh ? `ดึงแชตไม่สำเร็จ: ${detail}` : `Collection failed: ${detail}`;
          if (statusEl) {
            statusEl.hidden = false;
            statusEl.textContent = errMsg;
          }
          notify(errMsg, 'error');
        } finally {
          isCollecting = false;
          qsCollectBtn.classList.remove('loading');
          qsCollectBtn.textContent = originalLabel;
          qsCollectBtn.disabled = false;
        }
      });
    }

    // 5) Open HuggingFace Hub button -> switch to tab-hf
    const openHfBtn = document.getElementById('qs-open-hf-btn');
    if (openHfBtn && !openHfBtn.dataset.pfQsBound) {
      openHfBtn.dataset.pfQsBound = '1';
      openHfBtn.addEventListener('click', () => {
        switchTab('tab-hf');
      });
    }
  }

  // --- 1-Click GitHub Release Self-Updater ---------------------------------

  function isSafeGithubReleaseUrl(url) {
    if (typeof url !== 'string') return false;
    const trimmed = url.trim();
    return /^https:\/\/github\.com\/Boom-Vitt\/panyaforge\/releases(?:\/[^\s<>"']*)?$/.test(trimmed);
  }

  function formatVersionLabel(raw) {
    const clean = String(raw || '').trim().replace(/^v/i, '');
    return clean ? `v${clean}` : '';
  }

  function renderSystemVersionUI(info) {
    const badge = document.getElementById('pf-version-badge');
    const btn = document.getElementById('btn-system-update');
    const statusEl = document.getElementById('pf-update-status');

    const fallbackVer = formatVersionLabel(
      (info && info.current_version) || global.__PF_VERSION__ || ''
    );
    if (badge && fallbackVer) {
      badge.textContent = fallbackVer;
    }

    if (!btn) return;
    const isTh = getLang() === 'th';

    if (
      !info ||
      info.update_available !== true ||
      !info.latest_version ||
      isUpdatingSystem
    ) {
      if (!isUpdatingSystem) {
        btn.hidden = true;
      }
      return;
    }

    const latestLabel = formatVersionLabel(info.latest_version);
    btn.hidden = false;
    btn.disabled = false;
    btn.textContent = isTh ? `อัปเดต ${latestLabel}` : `Update to ${latestLabel}`;

    const notesPreview = String(info.release_notes || '')
      .trim()
      .replace(/\s+/g, ' ')
      .slice(0, 180);
    const tip = notesPreview
      ? `${isTh ? 'เวอร์ชันใหม่' : 'New release'} ${latestLabel}: ${notesPreview}`
      : isTh
        ? `คลิกเพื่ออัปเดต PanyaForge เป็น ${latestLabel} (ตรวจสอบ SHA-256 อัตโนมัติ)`
        : `Click to update PanyaForge to ${latestLabel} (SHA-256 verified)`;
    btn.setAttribute('title', tip);
    btn.setAttribute('aria-label', tip);

    if (statusEl && !statusEl.dataset.pfStickyStatus) {
      statusEl.hidden = true;
    }
  }

  async function checkSystemVersion(opts) {
    if (PF.liveMode !== true) {
      renderSystemVersionUI(null);
      return null;
    }
    const refresh = Boolean(opts && opts.refresh);
    const url = refresh ? '/api/system/version?refresh=true' : '/api/system/version';
    try {
      const info = await requestJson(url, { method: 'GET' });
      if (info && typeof info === 'object') {
        lastVersionInfo = info;
        PF.versionInfo = info;
        renderSystemVersionUI(info);
        return info;
      }
    } catch (_err) {
      // Offline or version check error must never break page load.
    }
    return null;
  }

  async function triggerSystemUpdate() {
    if (isUpdatingSystem) return null;
    const btn = document.getElementById('btn-system-update');
    const statusEl = document.getElementById('pf-update-status');
    const banner = document.getElementById('pf-update-banner');
    const bannerText = document.getElementById('pf-update-banner-text');
    const isTh = getLang() === 'th';

    if (PF.liveMode !== true) {
      const msg = isTh
        ? 'ต้องเปิดเซิร์ฟเวอร์ panyaforge ก่อนจึงจะอัปเดตได้'
        : 'Start the local panyaforge server to self-update.';
      notify(msg, 'warn');
      return null;
    }

    if (lastVersionInfo && lastVersionInfo.can_self_update === false) {
      const safeUrl = isSafeGithubReleaseUrl(lastVersionInfo.release_url)
        ? lastVersionInfo.release_url
        : 'https://github.com/Boom-Vitt/panyaforge/releases';
      if (statusEl) {
        statusEl.hidden = false;
        statusEl.dataset.pfStickyStatus = '1';
        statusEl.className = 'pf-update-status';
        statusEl.innerHTML = isTh
          ? `<a href="${esc(safeUrl)}" target="_blank" rel="noopener noreferrer">ดาวน์โหลดเวอร์ชันใหม่จาก GitHub</a>`
          : `<a href="${esc(safeUrl)}" target="_blank" rel="noopener noreferrer">Download release on GitHub</a>`;
      }
      return null;
    }

    isUpdatingSystem = true;
    const targetLabel =
      lastVersionInfo && lastVersionInfo.latest_version
        ? formatVersionLabel(lastVersionInfo.latest_version)
        : '';

    if (btn) {
      btn.disabled = true;
      btn.textContent = isTh ? 'กำลังอัปเดต…' : 'Updating…';
    }
    if (statusEl) {
      statusEl.hidden = false;
      statusEl.dataset.pfStickyStatus = '1';
      statusEl.className = 'pf-update-status';
      statusEl.textContent = isTh
        ? `กำลังดาวน์โหลดและตรวจ SHA-256 ${targetLabel}…`
        : `Downloading & verifying SHA-256 ${targetLabel}…`;
    }

    try {
      const res = await requestJson('/api/system/update', {
        method: 'POST',
        body: {},
      });
      const fromVer = formatVersionLabel(
        (res && res.from_version) || (lastVersionInfo && lastVersionInfo.current_version) || ''
      );
      const toVer = formatVersionLabel((res && res.to_version) || targetLabel || '');

      if (res && res.already_up_to_date) {
        if (btn) btn.hidden = true;
        if (statusEl) {
          statusEl.hidden = false;
          statusEl.className = 'pf-update-status is-ok';
          statusEl.textContent = isTh ? 'เป็นเวอร์ชันล่าสุดแล้ว' : 'Already up to date';
        }
        return res;
      }

      if (btn) {
        btn.hidden = true;
      }
      if (statusEl) {
        statusEl.hidden = false;
        statusEl.className = 'pf-update-status is-ok';
        statusEl.textContent = isTh
          ? `อัปเดตเป็น ${toVer} แล้ว · รีสตาร์ตเพื่อใช้งาน`
          : `Updated to ${toVer} · Restart required`;
      }
      if (banner && bannerText) {
        banner.hidden = false;
        const msgHtml = isTh
          ? `อัปเดต PanyaForge จาก <strong>${esc(fromVer)}</strong> เป็น <strong>${esc(toVer)}</strong> สำเร็จแล้ว — รีสตาร์ต <code>panyaforge</code> (กด Ctrl-C แล้วรันใหม่) เพื่อเริ่มใช้เวอร์ชันใหม่`
          : `Updated PanyaForge from <strong>${esc(fromVer)}</strong> to <strong>${esc(toVer)}</strong> — restart <code>panyaforge</code> (Ctrl-C then start again) to use the new version.`;
        bannerText.innerHTML = msgHtml;
      }
      notify(
        isTh
          ? `อัปเดตเป็น ${toVer} สำเร็จ! รีสตาร์ต PanyaForge เพื่อเริ่มใช้งาน`
          : `Updated to ${toVer}! Restart PanyaForge to start the new version.`,
        'success'
      );
      if (lastVersionInfo) {
        lastVersionInfo = Object.assign({}, lastVersionInfo, {
          update_available: false,
        });
      }
      return res;
    } catch (err) {
      const detail = err && err.message ? err.message : String(err);
      const errMsg = isTh ? `อัปเดตไม่สำเร็จ: ${detail}` : `Update failed: ${detail}`;
      if (statusEl) {
        statusEl.hidden = false;
        statusEl.dataset.pfStickyStatus = '1';
        statusEl.className = 'pf-update-status is-err';
        statusEl.textContent = errMsg;
        statusEl.setAttribute('title', errMsg);
      }
      notify(errMsg, 'error');
      return null;
    } finally {
      isUpdatingSystem = false;
      if (lastVersionInfo && lastVersionInfo.update_available === true) {
        renderSystemVersionUI(lastVersionInfo);
      }
    }
  }

  function initSystemUpdater() {
    const btn = document.getElementById('btn-system-update');
    if (btn && !btn.dataset.pfUpdateBound) {
      btn.dataset.pfUpdateBound = '1';
      btn.addEventListener('click', () => {
        triggerSystemUpdate();
      });
    }
  }

  // --- Bootstrap -----------------------------------------------------------

  function init() {
    if (initialized) return;
    initialized = true;

    initThemeSwitcher();
    initLangToggle();
    initTabs();
    initUxModeSwitcher();
    initSystemUpdater();
    initFactory3D();
    initHeroBrain();
    formatRelativeTimes(document);
    initRecDelegation();
    initCollectButton();
    initReconnectButton();
    initHomeQuickStart();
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

  // Apply persisted theme & UX mode immediately to minimize flash before DOMContentLoaded
  if (typeof document !== 'undefined' && document.documentElement) {
    currentTheme = readSavedTheme();
    document.documentElement.dataset.theme = currentTheme;
    currentUxMode = readSavedUxMode();
    document.documentElement.dataset.uxMode = currentUxMode;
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
  PF.getUxMode = () => currentUxMode;
  PF.setUxMode = setUxMode;
  PF.detectLiveServer = detectLiveServer;
  PF.checkSystemVersion = checkSystemVersion;
  PF.triggerSystemUpdate = triggerSystemUpdate;
  PF.isNetworkFetchError = isNetworkFetchError;
  PF.handleServerDisconnected = handleServerDisconnected;

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', init);
    } else {
      init();
    }
  }
})(typeof window !== 'undefined' ? window : globalThis);
