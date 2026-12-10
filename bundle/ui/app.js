/* OwO Speak standalone & embedded UI runtime (strict-CSP pure DOM, zero innerHTML). */
(function initOwOSpeakApp() {
  'use strict';

  const POLL_INTERVAL_MS = 500;
  const MAX_LIVE_TURNS = 200;

  const SECTIONS = [
    { id: 'transcript', label: 'Transcript' },
    { id: 'overview', label: 'Overview' },
    { id: 'settings', label: 'Settings' },
    { id: 'permissions', label: 'Permissions' },
  ];

  const SPEAK_TRIGGER_MODES = [
    { value: 'cmd-o-double-tap', label: '⌘O (double-tap)' },
    { value: 'fn-hold-or-double-tap', label: 'Fn (hold or double-tap)' },
    { value: 'pad-talk-key', label: 'OwO Pad talk key' },
    { value: 'custom', label: 'Custom shortcut' },
  ];

  const SPEAK_INPUT_DEVICES = [
    { value: 'default', label: 'System Default Microphone' },
    { value: 'built-in', label: 'Built-in Microphone' },
    { value: 'usb-mic', label: 'USB / External Microphone' },
  ];

  const SPEAK_OUTPUT_DEVICES = [
    { value: 'system-default', label: 'ScreenCaptureKit (System Audio)' },
    { value: 'built-in-out', label: 'Built-in Output' },
    { value: 'external-out', label: 'External Headphones' },
  ];

  const SPEAK_PILL_POSITIONS = [
    { value: 'bottom-center', label: 'Bottom center' },
    { value: 'top-center', label: 'Top center' },
    { value: 'cursor', label: 'Near cursor' },
  ];

  const SPEAK_ASR_MODELS = [
    { value: 'parakeet-tdt-0.6b-ane', label: 'Parakeet TDT 0.6B (ANE)' },
    { value: 'whisper-large-v3-turbo-mlx', label: 'Whisper Large v3 Turbo (Metal)' },
  ];

  const SPEAK_ASR_LANGUAGES = [
    { value: 'en', label: 'English (en)' },
    { value: 'auto', label: 'Auto-detect' },
    { value: 'es', label: 'Spanish (es)' },
    { value: 'fr', label: 'French (fr)' },
    { value: 'de', label: 'German (de)' },
    { value: 'ja', label: 'Japanese (ja)' },
  ];

  const SPEAK_CLEANUP_MODELS = [
    { value: 'qwen3-0.6b', label: 'Qwen3 0.6B' },
    { value: 'qwen3-1.7b', label: 'Qwen3 1.7B' },
  ];

  const SPEAK_PERMISSIONS = [
    {
      id: 'microphone',
      label: 'Microphone Access (Me stream)',
      detail: 'Captures local microphone audio for dictation and Me turns',
      pane: 'x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone',
    },
    {
      id: 'audio_capture',
      label: 'Screen & System Audio Recording (Others)',
      detail: 'Captures remote meeting audio via ScreenCaptureKit',
      pane: 'x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture',
    },
    {
      id: 'accessibility',
      label: 'Accessibility (Global Hotkey)',
      detail: 'Enables global ⌘O double-tap hotkey and transient auto-paste',
      pane: 'x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility',
    },
  ];

  const TCC_LABELS = {
    granted: 'Granted',
    trusted: 'Trusted',
    active_audio_detected: 'Active audio detected',
    denied: 'Denied',
    not_trusted: 'Not trusted',
    tap_unavailable: 'Event tap unavailable',
    silent_zero_detected: 'Silent audio detected',
    not_determined: 'Not requested yet',
    unverified_until_capture: 'Verified on first capture',
    unknown: 'Unknown',
  };

  const MODE_LABELS = {
    idle: 'Idle',
    dictation: 'Dictation active',
    meeting: 'Meeting active',
  };

  const state = {
    section: 'transcript',
    consoleOpen: false,
    consoleLines: ['OwO Speak UI initialized (zero-network local mode).'],
    config: {
      pill: {
        trigger_mode: 'cmd-o-double-tap',
        enabled: true,
        position: 'bottom-center',
      },
      audio: {
        input_device: 'default',
        output_device: 'system-default',
      },
      dictation: {
        auto_paste: true,
      },
      cleanup: {
        enabled: true,
        model: 'qwen3-0.6b',
      },
      asr: {
        model: 'parakeet-tdt-0.6b-ane',
        language: 'en',
      },
      meetings: {
        enabled: true,
        control_socket_enabled: true,
      },
      public_glossary: ['OwO', 'CoreML', 'Parakeet'],
    },
    permissions: {
      microphone: 'granted',
      audio_capture: 'unverified_until_capture',
      accessibility: 'not_trusted',
    },
    live: {
      mode: 'idle',
      recordId: null,
      finals: [],
      partials: new Map(),
      flaggedSeqs: new Set(),
      speakerFilter: 'all',
      flaggedOnly: false,
      autoScroll: true,
      lastSeq: 0,
      pollTimer: null,
      pollInFlight: false,
      pollDisabled: false,
    },
  };

  const refs = {
    nav: null,
    main: null,
    consoleDrawer: null,
    consoleToggleBtn: null,
    productBadge: null,
    transportPill: null,
    modeBadge: null,
    subnavStatus: null,
    sessionTag: null,
    actionButtons: {},
    transcriptViewport: null,
    transcriptEmpty: null,
    transcriptNodes: new Map(),
    jumpBtn: null,
    permPills: new Map(),
    selectInputs: new Map(),
    toggleStatePills: new Map(),
    toggleButtons: new Map(),
    glossaryInput: null,
    socketStatusPill: null,
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function hasLiveBackend() {
    if (!window.OwOUI) return false;
    const mode = window.OwOUI.transport();
    if (mode === 'owo-ui') return true;
    return mode === 'loopback' && Boolean(window.OwOUI.getToken());
  }

  function unwrapRpcPayload(raw) {
    if (!raw || typeof raw !== 'object') return raw;
    if (Array.isArray(raw.content) && raw.content[0] && typeof raw.content[0].text === 'string') {
      try {
        return JSON.parse(raw.content[0].text);
      } catch (_err) {
        return { text: raw.content[0].text };
      }
    }
    return raw;
  }

  function logConsole(line) {
    const ts = new Date().toISOString().slice(11, 19);
    state.consoleLines.push(`[${ts}] ${line}`);
    if (state.consoleLines.length > 100) {
      state.consoleLines.shift();
    }
    renderConsole();
  }

  function humanizeTccStatus(raw) {
    const key = typeof raw === 'string' ? raw.trim().toLowerCase() : 'unknown';
    if (Object.prototype.hasOwnProperty.call(TCC_LABELS, key)) {
      return TCC_LABELS[key];
    }
    if (!key) {
      return 'Unknown';
    }
    const spaced = key.replace(/_/g, ' ');
    return spaced.charAt(0).toUpperCase() + spaced.slice(1);
  }

  function isPermissionHealthy(raw) {
    return raw === 'granted' || raw === 'trusted' || raw === 'active_audio_detected';
  }

  function permissionPillClass(raw) {
    switch (raw) {
      case 'granted':
      case 'trusted':
      case 'active_audio_detected':
        return 'owo-pill owo-pill--happy';
      case 'denied':
      case 'not_trusted':
      case 'tap_unavailable':
      case 'silent_zero_detected':
        return 'owo-pill owo-pill--alert';
      case 'not_determined':
      case 'unverified_until_capture':
        return 'owo-pill owo-pill--working';
      default:
        return 'owo-pill owo-pill--idle';
    }
  }

  function isMeSpeaker(speaker) {
    const s = String(speaker || '').trim().toLowerCase();
    return s === 'me' || s === 'you';
  }

  function speakerDotClass(speaker) {
    const s = String(speaker || '').trim().toLowerCase();
    if (s === 'me' || s === 'you') return 'owo-speaker-dot owo-speaker-dot--me';
    if (s.includes('3') || s === 's3') return 'owo-speaker-dot owo-speaker-dot--s3';
    if (s.includes('4') || s === 's4') return 'owo-speaker-dot owo-speaker-dot--s4';
    return 'owo-speaker-dot owo-speaker-dot--other';
  }

  function formatTranscriptTime(ms) {
    if (typeof ms !== 'number' || !Number.isFinite(ms)) {
      return '00:00';
    }
    const totalSec = Math.max(0, Math.floor(ms / 1000));
    const mins = Math.floor(totalSec / 60);
    const secs = totalSec % 60;
    return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }

  function lookupLabel(options, value, fallback) {
    const found = options.find((item) => item.value === value);
    return found ? found.label : fallback || String(value || '');
  }

  function setConfigPath(key, rawValue) {
    if (key === 'public_glossary') {
      state.config.public_glossary = Array.isArray(rawValue) ? rawValue : [];
      return;
    }
    const parts = key.split('.');
    if (parts.length !== 2) return;
    const [section, field] = parts;
    if (!state.config[section] || typeof state.config[section] !== 'object') {
      state.config[section] = {};
    }
    state.config[section][field] = rawValue;
  }

  function updateSubnavStatus() {
    const badge = refs.subnavStatus;
    if (!badge || !badge.isConnected) return;

    if (state.section === 'permissions') {
      const healthyCount = SPEAK_PERMISSIONS.filter((p) => isPermissionHealthy(state.permissions[p.id])).length;
      const allOk = healthyCount === SPEAK_PERMISSIONS.length;
      badge.className = allOk ? 'owo-pill owo-pill--happy owo-subnav-status' : 'owo-pill owo-pill--working owo-subnav-status';
      badge.textContent = allOk ? 'All Granted' : `${healthyCount}/${SPEAK_PERMISSIONS.length} Granted`;
      return;
    }

    if (state.section === 'settings') {
      badge.className = 'owo-pill owo-pill--idle owo-subnav-status';
      badge.textContent = 'Local ANE / Metal';
      return;
    }

    const active = state.live.mode !== 'idle';
    badge.className = active ? 'owo-pill owo-pill--happy owo-subnav-status' : 'owo-pill owo-pill--idle owo-subnav-status';
    badge.textContent = active ? 'LIVE · LOCAL' : 'IDLE · LOCAL';
  }

  function updateProductBadgeState() {
    if (!refs.productBadge) return;
    const nextState = state.live.mode === 'idle' ? 'idle' : 'working';
    refs.productBadge.setAttribute('data-owo-state', nextState);
  }

  function updateActionButtons() {
    const mode = state.live.mode;
    if (refs.modeBadge && refs.modeBadge.isConnected) {
      refs.modeBadge.textContent = MODE_LABELS[mode] || 'Idle';
      refs.modeBadge.className =
        mode === 'idle' ? 'owo-pill owo-pill--idle' : 'owo-pill owo-pill--happy';
    }
    if (refs.actionButtons.startDictation && refs.actionButtons.startDictation.isConnected) {
      refs.actionButtons.startDictation.disabled = mode !== 'idle';
    }
    if (refs.actionButtons.stopDictation && refs.actionButtons.stopDictation.isConnected) {
      refs.actionButtons.stopDictation.disabled = mode !== 'dictation';
    }
    if (refs.actionButtons.startMeeting && refs.actionButtons.startMeeting.isConnected) {
      refs.actionButtons.startMeeting.disabled = mode !== 'idle';
    }
    if (refs.actionButtons.stopMeeting && refs.actionButtons.stopMeeting.isConnected) {
      refs.actionButtons.stopMeeting.disabled = mode !== 'meeting';
    }
    updateProductBadgeState();
    updateSubnavStatus();
  }

  function updatePermissionBadges() {
    for (const perm of SPEAK_PERMISSIONS) {
      const pill = refs.permPills.get(perm.id);
      if (!pill || !pill.isConnected) continue;
      const raw = state.permissions[perm.id] || 'unknown';
      pill.className = permissionPillClass(raw);
      pill.textContent = humanizeTccStatus(raw);
      pill.setAttribute('data-tcc-raw', raw);
    }
    updateSubnavStatus();
  }

  function syncToggleControl(key, label, value) {
    const pill = refs.toggleStatePills.get(key);
    if (pill && pill.isConnected) {
      pill.className = value ? 'owo-pill owo-pill--happy' : 'owo-pill owo-pill--idle';
      pill.textContent = value ? 'On' : 'Off';
    }
    const btn = refs.toggleButtons.get(key);
    if (btn && btn.isConnected) {
      btn.textContent = value ? 'Disable' : 'Enable';
      btn.setAttribute('aria-pressed', String(value));
      btn.setAttribute('aria-label', `${value ? 'Disable' : 'Enable'} ${label}`);
    }
  }

  async function saveSpeakSetting(key, value, label) {
    if (hasLiveBackend()) {
      try {
        await window.OwOUI.call('/api/config/set', {
          file: 'speak',
          key,
          value: Array.isArray(value) ? JSON.stringify(value) : String(value),
        });
      } catch (err) {
        logConsole(`Failed to save ${label}: ${err.message || err}`);
        if (window.OwOUI) {
          window.OwOUI.toast(`Failed to save ${label}`, 'error', 2600);
        }
        return;
      }
    }
    setConfigPath(key, value);
    if (typeof value === 'boolean') {
      syncToggleControl(key, label, value);
    }
    logConsole(`Saved ${label}`);
    if (window.OwOUI) {
      window.OwOUI.toast(`Saved ${label}`, 'ok', 2000);
    }
  }

  async function triggerSpeakAction(tool, nextMode, label) {
    if (hasLiveBackend()) {
      try {
        const raw = await window.OwOUI.call(`/api/svc/speak/${tool}`, {});
        if (raw && raw.approval_required) {
          logConsole(`${label} requires approval (prompt-user policy).`);
          if (window.OwOUI) {
            window.OwOUI.toast(`${label} staged for approval`, 'warn', 2600);
          }
          return;
        }
        if (raw && (raw.isError === true || raw.is_error === true)) {
          throw new Error(`OwO Speak ${tool} returned an error`);
        }
      } catch (err) {
        logConsole(`Failed ${label}: ${err.message || err}`);
        if (window.OwOUI) {
          window.OwOUI.toast(`Failed: ${label}`, 'error', 2600);
        }
        return;
      }
    }
    state.live.mode = nextMode;
    if (nextMode === 'idle') {
      state.live.partials.clear();
      patchTranscriptNodes();
    }
    updateActionButtons();
    logConsole(`${label} (mode=${state.live.mode})`);
    if (window.OwOUI) {
      window.OwOUI.toast(label, 'ok', 1800);
    }
  }

  async function openPermissionSettings(perm) {
    if (hasLiveBackend()) {
      try {
        await window.OwOUI.call('/api/svc/speak/open_permission_settings', {
          permission: perm.id,
          pane: perm.pane,
        });
        logConsole(`Opened System Settings for ${perm.label}`);
        if (window.OwOUI) {
          window.OwOUI.toast(`Opened ${perm.label} settings`, 'ok', 1800);
        }
        return;
      } catch (err) {
        logConsole(`Open System Settings fallback (${perm.id}): ${err.message || err}`);
      }
    }
    logConsole(`System Settings pane: ${perm.pane}`);
    if (window.OwOUI) {
      window.OwOUI.toast(`Open System Settings → ${perm.label}`, 'ok', 2200);
    }
  }

  function buildTurnNode(turnKey, entry) {
    const turn = el('article', 'owo-transcript-turn');
    turn.setAttribute('data-turn-key', turnKey);
    const isFlagged = state.live.flaggedSeqs.has(entry.seq);
    turn.classList.toggle('is-flagged', isFlagged);

    const head = el('div', 'owo-transcript-turn-head');
    const meta = el('div', 'owo-transcript-turn-meta');

    const speakerWrap = el('span', 'owo-speaker-label');
    const speakerDot = el('span', speakerDotClass(entry.speaker));
    speakerDot.setAttribute('aria-hidden', 'true');
    const speakerName = el('span', 'owo-speaker-name', entry.speaker);
    speakerWrap.appendChild(speakerDot);
    speakerWrap.appendChild(speakerName);

    const livePill = el('span', 'owo-pill owo-pill--thinking', 'live');
    livePill.hidden = Boolean(entry.is_final);

    meta.appendChild(speakerWrap);
    meta.appendChild(livePill);
    head.appendChild(meta);

    const actions = el('div', 'owo-transcript-turn-actions');
    const timeEl = el('span', 'owo-transcript-time', formatTranscriptTime(entry.timestamp_ms));
    actions.appendChild(timeEl);

    const copyBtn = el('button', 'owo-btn owo-btn-ghost owo-btn-sm', 'Copy');
    copyBtn.type = 'button';
    copyBtn.setAttribute('aria-label', `Copy ${entry.speaker} turn`);
    copyBtn.addEventListener('click', () => {
      const currentText = turn._textEl ? turn._textEl.textContent : '';
      const speaker = turn._speakerName ? turn._speakerName.textContent : 'speaker';
      if (!navigator.clipboard || typeof navigator.clipboard.writeText !== 'function') {
        if (window.OwOUI) {
          window.OwOUI.toast('Clipboard unavailable in this context', 'warn', 2000);
        }
        return;
      }
      navigator.clipboard.writeText(currentText || '').then(
        () => {
          if (window.OwOUI) {
            window.OwOUI.toast(`Copied ${speaker} turn`, 'ok', 1600);
          }
        },
        () => {
          if (window.OwOUI) {
            window.OwOUI.toast('Could not copy turn to clipboard', 'error', 2000);
          }
        }
      );
    });

    const flagBtn = el('button', 'owo-btn owo-btn-ghost owo-btn-sm', isFlagged ? 'Flagged' : 'Flag');
    flagBtn.type = 'button';
    flagBtn.setAttribute('aria-pressed', String(isFlagged));
    flagBtn.setAttribute('aria-label', `Flag ${entry.speaker} turn`);
    flagBtn.addEventListener('click', () => {
      const seq = turn._seq;
      const nowFlagged = !state.live.flaggedSeqs.has(seq);
      if (nowFlagged) {
        state.live.flaggedSeqs.add(seq);
      } else {
        state.live.flaggedSeqs.delete(seq);
      }
      turn.classList.toggle('is-flagged', nowFlagged);
      flagBtn.setAttribute('aria-pressed', String(nowFlagged));
      flagBtn.textContent = nowFlagged ? 'Flagged' : 'Flag';
      if (state.live.flaggedOnly && !nowFlagged) {
        patchTranscriptNodes();
      }
    });

    actions.appendChild(copyBtn);
    actions.appendChild(flagBtn);
    head.appendChild(actions);

    const textEl = el('div', 'owo-transcript-text', entry.text);
    turn.appendChild(head);
    turn.appendChild(textEl);

    turn._seq = entry.seq;
    turn._speakerDot = speakerDot;
    turn._speakerName = speakerName;
    turn._timeEl = timeEl;
    turn._livePill = livePill;
    turn._textEl = textEl;
    turn._copyBtn = copyBtn;
    turn._flagBtn = flagBtn;
    return turn;
  }

  function orderedVisibleTurns() {
    const combined = state.live.finals.slice();
    for (const partial of state.live.partials.values()) {
      combined.push(partial);
    }
    combined.sort((a, b) => (a.seq || 0) - (b.seq || 0));

    return combined.filter((item) => {
      if (state.live.speakerFilter === 'me' && !isMeSpeaker(item.speaker)) {
        return false;
      }
      if (state.live.speakerFilter === 'others' && isMeSpeaker(item.speaker)) {
        return false;
      }
      if (state.live.flaggedOnly && !state.live.flaggedSeqs.has(item.seq)) {
        return false;
      }
      return true;
    });
  }

  function patchTranscriptNodes() {
    const viewport = refs.transcriptViewport;
    if (!viewport || !viewport.isConnected) return;

    const entries = orderedVisibleTurns();
    if (refs.transcriptEmpty && refs.transcriptEmpty.isConnected) {
      refs.transcriptEmpty.hidden = entries.length > 0;
    }

    const activeKeys = new Set();
    let prevNode = null;

    for (const entry of entries) {
      const key = entry.is_final ? `final:${entry.seq}` : `partial:${entry.speaker}`;
      activeKeys.add(key);

      let node = refs.transcriptNodes.get(key);
      if (!node) {
        node = buildTurnNode(key, entry);
        refs.transcriptNodes.set(key, node);
      } else {
        node._seq = entry.seq;
        const isFlagged = state.live.flaggedSeqs.has(entry.seq);
        node.classList.toggle('is-flagged', isFlagged);
        node._flagBtn.setAttribute('aria-pressed', String(isFlagged));
        node._flagBtn.textContent = isFlagged ? 'Flagged' : 'Flag';
        if (node._textEl.textContent !== entry.text) {
          node._textEl.textContent = entry.text;
        }
        const nextTime = formatTranscriptTime(entry.timestamp_ms);
        if (node._timeEl.textContent !== nextTime) {
          node._timeEl.textContent = nextTime;
        }
        const nextDotClass = speakerDotClass(entry.speaker);
        if (node._speakerDot.className !== nextDotClass) {
          node._speakerDot.className = nextDotClass;
        }
        if (node._speakerName.textContent !== entry.speaker) {
          node._speakerName.textContent = entry.speaker;
          node._copyBtn.setAttribute('aria-label', `Copy ${entry.speaker} turn`);
          node._flagBtn.setAttribute('aria-label', `Flag ${entry.speaker} turn`);
        }
        node._livePill.hidden = Boolean(entry.is_final);
      }

      const expectedNext = prevNode ? prevNode.nextSibling : viewport.firstChild;
      if (node !== expectedNext) {
        viewport.insertBefore(node, expectedNext);
      }
      prevNode = node;
    }

    for (const [key, node] of refs.transcriptNodes.entries()) {
      if (!activeKeys.has(key)) {
        if (node.parentNode === viewport) {
          viewport.removeChild(node);
        }
        refs.transcriptNodes.delete(key);
      }
    }

    if (state.live.autoScroll) {
      viewport.scrollTop = viewport.scrollHeight;
    }
    if (refs.jumpBtn && refs.jumpBtn.isConnected) {
      const atBottom = viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight <= 24;
      refs.jumpBtn.hidden = state.live.autoScroll || atBottom;
    }
  }

  function applyLiveSnapshot(payload) {
    if (!payload || typeof payload !== 'object') return;
    const nextMode = typeof payload.mode === 'string' ? payload.mode : state.live.mode;
    const hasRecordId = Object.prototype.hasOwnProperty.call(payload, 'record_id');
    const nextRecordId = hasRecordId ? payload.record_id || null : state.live.recordId;
    if (hasRecordId && nextRecordId !== state.live.recordId && (nextRecordId !== null || state.live.recordId !== null)) {
      if (nextRecordId !== null && state.live.recordId !== null) {
        state.live.finals = [];
        state.live.partials.clear();
        state.live.flaggedSeqs.clear();
        state.live.lastSeq = 0;
      }
    }
    state.live.mode = nextMode;
    state.live.recordId = nextRecordId;
    if (refs.sessionTag && refs.sessionTag.isConnected) {
      refs.sessionTag.textContent = nextRecordId ? `${nextRecordId}.owoe` : 'Dual-stream · local';
    }

    const rawEntries = Array.isArray(payload.entries)
      ? payload.entries
      : Array.isArray(payload.turns)
        ? payload.turns
        : [];
    for (const raw of rawEntries) {
      const entry = {
        seq: Number(raw.seq || 0),
        speaker: String(raw.speaker || 'Me'),
        text: String(raw.text || ''),
        timestamp_ms: Number(raw.timestamp_ms || 0),
        is_final: Boolean(raw.is_final),
      };
      if (entry.seq > state.live.lastSeq) {
        state.live.lastSeq = entry.seq;
      }
      if (entry.is_final) {
        state.live.partials.delete(entry.speaker);
        const idx = state.live.finals.findIndex((item) => item.seq === entry.seq);
        if (idx >= 0) {
          state.live.finals[idx] = entry;
        } else {
          state.live.finals.push(entry);
        }
      } else {
        state.live.partials.set(entry.speaker, entry);
      }
    }
    state.live.finals.sort((a, b) => a.seq - b.seq);
    if (state.live.finals.length > MAX_LIVE_TURNS) {
      const evicted = state.live.finals.splice(0, state.live.finals.length - MAX_LIVE_TURNS);
      for (const item of evicted) {
        state.live.flaggedSeqs.delete(item.seq);
      }
    }
    if (nextMode === 'idle') {
      state.live.partials.clear();
    }
    updateActionButtons();
    patchTranscriptNodes();
  }

  function applyPermissionsSnapshot(payload) {
    if (!payload || typeof payload !== 'object') return;
    for (const perm of SPEAK_PERMISSIONS) {
      if (typeof payload[perm.id] === 'string') {
        state.permissions[perm.id] = payload[perm.id];
      }
    }
    updatePermissionBadges();
  }

  function applyConfigSnapshot(cfg) {
    if (!cfg || typeof cfg !== 'object') return;
    if (cfg.pill) Object.assign(state.config.pill, cfg.pill);
    if (cfg.audio) Object.assign(state.config.audio, cfg.audio);
    if (cfg.dictation) Object.assign(state.config.dictation, cfg.dictation);
    if (cfg.cleanup) Object.assign(state.config.cleanup, cfg.cleanup);
    if (cfg.asr) Object.assign(state.config.asr, cfg.asr);
    if (cfg.meetings) Object.assign(state.config.meetings, cfg.meetings);
    if (Array.isArray(cfg.public_glossary)) {
      state.config.public_glossary = cfg.public_glossary.slice();
    }

    const selectValues = {
      'pill.trigger_mode': state.config.pill.trigger_mode,
      'pill.position': state.config.pill.position,
      'audio.input_device': state.config.audio.input_device,
      'audio.output_device': state.config.audio.output_device,
      'cleanup.model': state.config.cleanup.model,
      'asr.model': state.config.asr.model,
      'asr.language': state.config.asr.language,
    };
    for (const [key, val] of Object.entries(selectValues)) {
      const sel = refs.selectInputs.get(key);
      if (sel && sel.isConnected && typeof val === 'string') {
        sel.value = val;
      }
    }
    syncToggleControl('dictation.auto_paste', 'Auto-Paste Dictation', Boolean(state.config.dictation.auto_paste));
    syncToggleControl('pill.enabled', 'Floating Pill Overlay', Boolean(state.config.pill.enabled));
    syncToggleControl('cleanup.enabled', 'Dictation Cleanup', Boolean(state.config.cleanup.enabled));
    syncToggleControl('meetings.enabled', 'Meeting Mode', Boolean(state.config.meetings.enabled));
    if (refs.socketStatusPill && refs.socketStatusPill.isConnected) {
      const enabled = Boolean(state.config.meetings.control_socket_enabled);
      refs.socketStatusPill.className = enabled ? 'owo-pill owo-pill--happy' : 'owo-pill owo-pill--idle';
      refs.socketStatusPill.textContent = enabled ? 'Enabled (0600)' : 'Disabled';
    }
  }

  function renderLiveTranscriptCard() {
    const card = el('article', 'owo-card');
    const head = el('div', 'owo-card-header');
    head.appendChild(el('span', 'owo-section-kicker', 'Live Transcript'));
    const sessionTag = el(
      'span',
      'owo-mono owo-muted',
      state.live.recordId ? `${state.live.recordId}.owoe` : 'Dual-stream · local'
    );
    refs.sessionTag = sessionTag;
    head.appendChild(sessionTag);
    card.appendChild(head);

    const body = el('div', 'owo-card-body');
    const toolbar = el('div', 'owo-transcript-toolbar');

    const streamGroup = el('div', 'owo-transcript-controls-group');
    const modeBadge = el('span', 'owo-pill owo-pill--idle', MODE_LABELS[state.live.mode] || 'Idle');
    refs.modeBadge = modeBadge;
    streamGroup.appendChild(modeBadge);

    const startDict = el('button', 'owo-btn owo-btn-primary owo-btn-sm', 'Dictate');
    startDict.type = 'button';
    startDict.setAttribute('data-speak-action', 'dictation.start');
    startDict.addEventListener('click', () => triggerSpeakAction('start_dictation', 'dictation', 'Started dictation'));

    const stopDict = el('button', 'owo-btn owo-btn-sm', 'Stop');
    stopDict.type = 'button';
    stopDict.setAttribute('data-speak-action', 'dictation.stop');
    stopDict.addEventListener('click', () => triggerSpeakAction('stop_dictation', 'idle', 'Stopped dictation'));

    const startMtg = el('button', 'owo-btn owo-btn-sm', 'Meeting');
    startMtg.type = 'button';
    startMtg.setAttribute('data-speak-action', 'meeting.start');
    startMtg.addEventListener('click', () => triggerSpeakAction('meeting_start', 'meeting', 'Started meeting capture'));

    const stopMtg = el('button', 'owo-btn owo-btn-sm', 'End Meeting');
    stopMtg.type = 'button';
    stopMtg.setAttribute('data-speak-action', 'meeting.stop');
    stopMtg.addEventListener('click', () => triggerSpeakAction('meeting_stop', 'idle', 'Stopped meeting capture'));

    refs.actionButtons = {
      startDictation: startDict,
      stopDictation: stopDict,
      startMeeting: startMtg,
      stopMeeting: stopMtg,
    };

    streamGroup.appendChild(startDict);
    streamGroup.appendChild(stopDict);
    streamGroup.appendChild(startMtg);
    streamGroup.appendChild(stopMtg);

    const filterGroup = el('div', 'owo-transcript-controls-group');
    const speakerFilters = [
      { id: 'all', label: 'All' },
      { id: 'me', label: 'Me' },
      { id: 'others', label: 'Others' },
    ];
    for (const f of speakerFilters) {
      const chip = el('button', 'owo-filter-chip', f.label);
      chip.type = 'button';
      chip.setAttribute('data-speaker-filter', f.id);
      chip.classList.toggle('is-active', state.live.speakerFilter === f.id);
      chip.setAttribute('aria-pressed', String(state.live.speakerFilter === f.id));
      chip.addEventListener('click', () => {
        state.live.speakerFilter = f.id;
        for (const sibling of filterGroup.querySelectorAll('[data-speaker-filter]')) {
          const active = sibling.getAttribute('data-speaker-filter') === f.id;
          sibling.classList.toggle('is-active', active);
          sibling.setAttribute('aria-pressed', String(active));
        }
        patchTranscriptNodes();
      });
      filterGroup.appendChild(chip);
    }

    const filterBtn = el('button', 'owo-filter-chip', 'Flagged');
    filterBtn.type = 'button';
    filterBtn.setAttribute('aria-pressed', String(state.live.flaggedOnly));
    filterBtn.addEventListener('click', () => {
      state.live.flaggedOnly = !state.live.flaggedOnly;
      filterBtn.setAttribute('aria-pressed', String(state.live.flaggedOnly));
      patchTranscriptNodes();
    });
    filterGroup.appendChild(filterBtn);

    const jumpBtn = el('button', 'owo-btn owo-btn-ghost owo-btn-sm', 'Jump to latest');
    jumpBtn.type = 'button';
    jumpBtn.hidden = state.live.autoScroll;
    jumpBtn.addEventListener('click', () => {
      state.live.autoScroll = true;
      if (refs.transcriptViewport) {
        refs.transcriptViewport.scrollTop = refs.transcriptViewport.scrollHeight;
      }
      jumpBtn.hidden = true;
    });
    refs.jumpBtn = jumpBtn;
    filterGroup.appendChild(jumpBtn);

    toolbar.appendChild(streamGroup);
    toolbar.appendChild(filterGroup);
    body.appendChild(toolbar);

    const empty = el('p', 'owo-muted', 'No live transcript turns yet. Press ⌘O twice or start a meeting to stream turns.');
    refs.transcriptEmpty = empty;
    body.appendChild(empty);

    const viewport = el('div', 'owo-transcript-viewport');
    viewport.setAttribute('role', 'log');
    viewport.setAttribute('aria-live', 'polite');
    viewport.setAttribute('aria-label', 'Live transcript');
    viewport.addEventListener('scroll', () => {
      const atBottom = viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight <= 24;
      state.live.autoScroll = atBottom;
      if (refs.jumpBtn) {
        refs.jumpBtn.hidden = atBottom;
      }
    });
    refs.transcriptViewport = viewport;
    refs.transcriptNodes.clear();
    body.appendChild(viewport);
    card.appendChild(body);
    return card;
  }

  function renderOverviewView(stack) {
    const active = state.live.mode !== 'idle';
    const grid = el('div', 'owo-overview-grid');

    const micCard = el('article', 'owo-card');
    const micHead = el('div', 'owo-card-header');
    micHead.appendChild(el('span', 'owo-section-kicker', 'Mic Stream (Me)'));
    micHead.appendChild(el('span', active ? 'owo-pill owo-pill--happy' : 'owo-pill owo-pill--idle', active ? 'Active' : 'Standby'));
    micCard.appendChild(micHead);
    const micBody = el('div', 'owo-card-body');
    const micRow = el('div', 'owo-kv-row');
    micRow.appendChild(el('span', 'owo-kv-key', 'Input'));
    micRow.appendChild(el('span', 'owo-kv-val', lookupLabel(SPEAK_INPUT_DEVICES, state.config.audio.input_device)));
    micBody.appendChild(micRow);
    const micTrack = el('div', 'owo-meter-track');
    const micFill = el('div', 'owo-meter-fill');
    micFill.style.width = active ? '62%' : '12%';
    micTrack.appendChild(micFill);
    micBody.appendChild(micTrack);
    micCard.appendChild(micBody);

    const sysCard = el('article', 'owo-card');
    const sysHead = el('div', 'owo-card-header');
    sysHead.appendChild(el('span', 'owo-section-kicker', 'System Tap (Others)'));
    sysHead.appendChild(
      el(
        'span',
        state.live.mode === 'meeting' ? 'owo-pill owo-pill--thinking' : 'owo-pill owo-pill--idle',
        state.live.mode === 'meeting' ? 'Capturing' : 'Ready'
      )
    );
    sysCard.appendChild(sysHead);
    const sysBody = el('div', 'owo-card-body');
    const sysRow = el('div', 'owo-kv-row');
    sysRow.appendChild(el('span', 'owo-kv-key', 'Source'));
    sysRow.appendChild(el('span', 'owo-kv-val', lookupLabel(SPEAK_OUTPUT_DEVICES, state.config.audio.output_device)));
    sysBody.appendChild(sysRow);
    const sysTrack = el('div', 'owo-meter-track');
    const sysFill = el('div', 'owo-meter-fill owo-meter-fill--system');
    sysFill.style.width = state.live.mode === 'meeting' ? '48%' : '8%';
    sysTrack.appendChild(sysFill);
    sysBody.appendChild(sysTrack);
    sysCard.appendChild(sysBody);

    grid.appendChild(micCard);
    grid.appendChild(sysCard);
    stack.appendChild(grid);

    const engineCard = el('article', 'owo-card');
    const engineHead = el('div', 'owo-card-header');
    engineHead.appendChild(el('span', 'owo-section-kicker', 'Local Speech Engine'));
    engineHead.appendChild(el('span', 'owo-pill owo-pill--happy', 'Apple Silicon · Zero-Network'));
    engineCard.appendChild(engineHead);

    const engineBody = el('div', 'owo-card-body');
    const engineList = el('div', 'owo-status-list');
    const telemetryPairs = [
      ['STT Model', lookupLabel(SPEAK_ASR_MODELS, state.config.asr.model)],
      ['Cleanup LLM', state.config.cleanup.enabled ? `${lookupLabel(SPEAK_CLEANUP_MODELS, state.config.cleanup.model)} (Metal)` : 'Disabled'],
      ['Dictation Hotkey', lookupLabel(SPEAK_TRIGGER_MODES, state.config.pill.trigger_mode)],
      ['Language / Auto-Paste', `${lookupLabel(SPEAK_ASR_LANGUAGES, state.config.asr.language)} · ${state.config.dictation.auto_paste ? 'Auto-Paste On' : 'Manual Paste'}`],
    ];
    for (const [k, v] of telemetryPairs) {
      const row = el('div', 'owo-kv-row');
      row.appendChild(el('span', 'owo-kv-key', k));
      row.appendChild(el('span', 'owo-kv-val', v));
      engineList.appendChild(row);
    }
    engineBody.appendChild(engineList);
    engineCard.appendChild(engineBody);
    stack.appendChild(engineCard);

    const summaryCard = el('article', 'owo-card');
    const summaryHead = el('div', 'owo-card-header');
    summaryHead.appendChild(el('span', 'owo-section-kicker', 'Recent Session'));
    const modeBadge = el('span', 'owo-pill owo-pill--idle', MODE_LABELS[state.live.mode] || 'Idle');
    refs.modeBadge = modeBadge;
    summaryHead.appendChild(modeBadge);
    summaryCard.appendChild(summaryHead);

    const summaryBody = el('div', 'owo-card-body');
    const summaryList = el('div', 'owo-status-list');
    const totalTurns = state.live.finals.length + state.live.partials.size;
    const summaryPairs = [
      ['Session Record', state.live.recordId || 'None active'],
      ['Captured Turns', `${totalTurns} turns (${state.live.flaggedSeqs.size} flagged)`],
      ['Encrypted Vault', 'AES-256-GCM (.owoe · 0600)'],
    ];
    for (const [k, v] of summaryPairs) {
      const row = el('div', 'owo-kv-row');
      row.appendChild(el('span', 'owo-kv-key', k));
      row.appendChild(el('span', 'owo-kv-val', v));
      summaryList.appendChild(row);
    }
    summaryBody.appendChild(summaryList);
    summaryCard.appendChild(summaryBody);
    stack.appendChild(summaryCard);
  }

  function makeSelectRow(id, label, subtitle, key, options, currentValue) {
    const row = el('div', 'owo-status-row');
    const info = el('div', 'owo-stack');
    const labelEl = el('label', 'owo-setting-label', label);
    labelEl.setAttribute('for', id);
    info.appendChild(labelEl);
    info.appendChild(el('span', 'owo-muted', subtitle));
    row.appendChild(info);

    const sel = el('select', 'owo-select');
    sel.id = id;
    sel.setAttribute('aria-label', label);
    sel.setAttribute('data-speak-key', key);
    for (const optDef of options) {
      const opt = document.createElement('option');
      opt.value = optDef.value;
      opt.textContent = optDef.label;
      if (optDef.value === currentValue) {
        opt.selected = true;
      }
      sel.appendChild(opt);
    }
    sel.addEventListener('change', () => {
      saveSpeakSetting(key, sel.value, label);
    });
    refs.selectInputs.set(key, sel);
    row.appendChild(sel);
    return row;
  }

  function makeToggleRow(label, subtitle, key, currentBool) {
    const row = el('div', 'owo-status-row');
    const info = el('div', 'owo-stack');
    info.appendChild(el('strong', '', label));
    info.appendChild(el('span', 'owo-muted', subtitle));
    row.appendChild(info);

    const right = el('div', 'owo-row');
    const pill = el('span', currentBool ? 'owo-pill owo-pill--happy' : 'owo-pill owo-pill--idle', currentBool ? 'On' : 'Off');
    refs.toggleStatePills.set(key, pill);
    right.appendChild(pill);

    const btn = el('button', 'owo-btn owo-btn-sm', currentBool ? 'Disable' : 'Enable');
    btn.type = 'button';
    btn.setAttribute('data-speak-key', key);
    btn.setAttribute('aria-pressed', String(currentBool));
    btn.setAttribute('aria-label', `${currentBool ? 'Disable' : 'Enable'} ${label}`);
    btn.addEventListener('click', () => {
      const parts = key.split('.');
      const nextBool = !(state.config[parts[0]] && state.config[parts[0]][parts[1]]);
      saveSpeakSetting(key, nextBool, label);
    });
    refs.toggleButtons.set(key, btn);
    right.appendChild(btn);
    row.appendChild(right);
    return row;
  }

  function renderSettingsCard() {
    const cfg = state.config;
    const card = el('article', 'owo-card');
    const head = el('div', 'owo-card-header');
    head.appendChild(el('span', 'owo-section-kicker', 'Audio, Dictation & Model Config'));
    head.appendChild(el('span', 'owo-pill owo-pill--happy', '0600 atomic'));
    card.appendChild(head);

    const body = el('div', 'owo-card-body');
    body.appendChild(
      el('p', 'owo-muted', 'Changes write atomically to ~/.config/owo/speak.toml and hot-reload locally.')
    );

    const list = el('div', 'owo-status-list');
    list.appendChild(
      makeSelectRow(
        'speak-trigger-mode',
        'Dictation Shortcut',
        'Global trigger that starts and stops voice dictation (⌘O double-tap default)',
        'pill.trigger_mode',
        SPEAK_TRIGGER_MODES,
        cfg.pill.trigger_mode
      )
    );
    list.appendChild(
      makeSelectRow(
        'speak-input-device',
        'Audio Input Device (Me)',
        'Microphone used for dictation and local speaker capture',
        'audio.input_device',
        SPEAK_INPUT_DEVICES,
        cfg.audio.input_device
      )
    );
    list.appendChild(
      makeSelectRow(
        'speak-output-device',
        'Audio Output / System Tap (Others)',
        'System audio source captured during dual-stream meetings',
        'audio.output_device',
        SPEAK_OUTPUT_DEVICES,
        cfg.audio.output_device
      )
    );
    list.appendChild(
      makeSelectRow(
        'speak-asr-model',
        'STT Model',
        'Local Apple Silicon speech-to-text engine',
        'asr.model',
        SPEAK_ASR_MODELS,
        cfg.asr.model
      )
    );
    list.appendChild(
      makeSelectRow(
        'speak-asr-language',
        'STT Language',
        'Primary recognition language for local transcription',
        'asr.language',
        SPEAK_ASR_LANGUAGES,
        cfg.asr.language
      )
    );
    list.appendChild(
      makeToggleRow(
        'Auto-Paste Dictation',
        'Automatically insert cleaned dictation at the active cursor via transient paste',
        'dictation.auto_paste',
        Boolean(cfg.dictation.auto_paste)
      )
    );
    list.appendChild(
      makeToggleRow(
        'Floating Pill Overlay',
        'Show the floating waveform pill while speaking',
        'pill.enabled',
        Boolean(cfg.pill.enabled)
      )
    );
    list.appendChild(
      makeSelectRow(
        'speak-pill-position',
        'Pill Position',
        'Screen placement for the dictation pill',
        'pill.position',
        SPEAK_PILL_POSITIONS,
        cfg.pill.position
      )
    );
    list.appendChild(
      makeToggleRow(
        'Dictation Cleanup',
        'Run local Metal LLM cleanup on dictated text',
        'cleanup.enabled',
        Boolean(cfg.cleanup.enabled)
      )
    );
    list.appendChild(
      makeSelectRow(
        'speak-cleanup-model',
        'Cleanup Model',
        'Local model used for dictation formatting and cleanup',
        'cleanup.model',
        SPEAK_CLEANUP_MODELS,
        cfg.cleanup.model
      )
    );
    list.appendChild(
      makeToggleRow(
        'Meeting Mode',
        'Enable local dual-stream meeting transcription',
        'meetings.enabled',
        Boolean(cfg.meetings.enabled)
      )
    );

    const glossaryRow = el('div', 'owo-status-row');
    const glossaryInfo = el('div', 'owo-stack');
    const glossaryLabel = el('label', 'owo-setting-label', 'Public Glossary');
    glossaryLabel.setAttribute('for', 'speak-public-glossary');
    glossaryInfo.appendChild(glossaryLabel);
    glossaryInfo.appendChild(el('span', 'owo-muted', 'Comma-separated public terms for speech recognition'));
    glossaryRow.appendChild(glossaryInfo);

    const glossaryForm = el('form', 'owo-glossary-controls');
    const glossaryInput = el('input', 'owo-input');
    glossaryInput.id = 'speak-public-glossary';
    glossaryInput.type = 'text';
    glossaryInput.value = cfg.public_glossary.join(', ');
    glossaryInput.setAttribute('aria-label', 'Public Glossary');
    glossaryInput.setAttribute('data-speak-key', 'public_glossary');
    glossaryInput.setAttribute('placeholder', 'OwO, CoreML, Rust');
    refs.glossaryInput = glossaryInput;

    const glossaryBtn = el('button', 'owo-btn owo-btn-primary owo-btn-sm', 'Save');
    glossaryBtn.type = 'submit';
    glossaryBtn.setAttribute('data-speak-save', 'public_glossary');

    glossaryForm.addEventListener('submit', (evt) => {
      evt.preventDefault();
      const seen = new Set();
      const terms = [];
      for (const raw of String(glossaryInput.value || '').split(/[,\n]/)) {
        const term = raw.trim();
        if (term.length > 0 && !seen.has(term)) {
          seen.add(term);
          terms.push(term);
        }
      }
      saveSpeakSetting('public_glossary', terms, 'Public Glossary');
    });

    glossaryForm.appendChild(glossaryInput);
    glossaryForm.appendChild(glossaryBtn);
    glossaryRow.appendChild(glossaryForm);
    list.appendChild(glossaryRow);

    body.appendChild(list);
    card.appendChild(body);
    return card;
  }

  function renderPermissionsCard() {
    const card = el('article', 'owo-card');
    const head = el('div', 'owo-card-header');
    head.appendChild(el('span', 'owo-section-kicker', 'macOS TCC Permissions'));
    head.appendChild(el('span', 'owo-muted', 'Local privacy checks'));
    card.appendChild(head);

    const body = el('div', 'owo-card-body');
    const list = el('div', 'owo-status-list');
    refs.permPills.clear();

    for (const perm of SPEAK_PERMISSIONS) {
      const row = el('div', 'owo-status-row');
      const info = el('div', 'owo-stack');
      info.appendChild(el('strong', '', perm.label));
      info.appendChild(el('span', 'owo-muted', perm.detail));
      row.appendChild(info);

      const controls = el('div', 'owo-row');
      const raw = state.permissions[perm.id] || 'unknown';
      const pill = el('span', permissionPillClass(raw), humanizeTccStatus(raw));
      pill.setAttribute('data-tcc-id', perm.id);
      pill.setAttribute('data-tcc-raw', raw);
      refs.permPills.set(perm.id, pill);
      controls.appendChild(pill);

      const openBtn = el('button', 'owo-btn owo-btn-ghost owo-btn-sm', 'System Settings');
      openBtn.type = 'button';
      openBtn.setAttribute('data-open-settings', perm.id);
      openBtn.setAttribute('aria-label', `Open System Settings for ${perm.label}`);
      openBtn.addEventListener('click', () => openPermissionSettings(perm));
      controls.appendChild(openBtn);

      row.appendChild(controls);
      list.appendChild(row);
    }

    body.appendChild(list);
    card.appendChild(body);
    return card;
  }

  function renderSocketStatusCollapsible() {
    const details = el('details', 'owo-collapsible');
    const summary = el('summary');
    summary.appendChild(el('span', '', 'Local 0600 AF_UNIX Status'));
    const pill = el(
      'span',
      state.config.meetings.control_socket_enabled ? 'owo-pill owo-pill--happy' : 'owo-pill owo-pill--idle',
      state.config.meetings.control_socket_enabled ? 'Enabled (0600)' : 'Disabled'
    );
    refs.socketStatusPill = pill;
    summary.appendChild(pill);
    details.appendChild(summary);

    const body = el('div', 'owo-collapsible-body');
    body.appendChild(
      el(
        'p',
        'owo-muted',
        'Control socket authenticates local peers via getpeereid() with zero TCP listeners and zero plaintext files on disk.'
      )
    );
    details.appendChild(body);
    return details;
  }

  function switchSection(nextSection, focusSource) {
    state.section = nextSection;
    renderAll();
    if (focusSource === 'tab') {
      const activeTab = refs.main && refs.main.querySelector(`[role="tab"][data-section="${nextSection}"]`);
      if (activeTab) activeTab.focus();
    } else if (focusSource === 'nav') {
      const activeNav = refs.nav && refs.nav.querySelector(`[data-nav-section="${nextSection}"]`);
      if (activeNav) activeNav.focus();
    }
  }

  function renderSidebar() {
    if (!refs.nav) return;
    refs.nav.textContent = '';
    refs.nav.setAttribute('role', 'tablist');
    refs.nav.appendChild(el('div', 'owo-nav-heading', 'OwO Speak'));

    SECTIONS.forEach((sec, idx) => {
      const active = sec.id === state.section;
      const btn = el('button', active ? 'owo-nav-item is-active' : 'owo-nav-item', sec.label);
      btn.type = 'button';
      btn.setAttribute('role', 'tab');
      btn.setAttribute('data-nav-section', sec.id);
      btn.setAttribute('aria-selected', String(active));
      if (active) {
        btn.setAttribute('aria-current', 'page');
      }
      btn.addEventListener('click', () => switchSection(sec.id, 'nav'));
      btn.addEventListener('keydown', (evt) => {
        if (evt.key === 'ArrowRight' || evt.key === 'ArrowLeft') {
          evt.preventDefault();
          const delta = evt.key === 'ArrowRight' ? 1 : -1;
          const next = SECTIONS[(idx + delta + SECTIONS.length) % SECTIONS.length];
          switchSection(next.id, 'nav');
        }
      });
      refs.nav.appendChild(btn);
    });

    const subnavStatus = el('span', 'owo-pill owo-pill--idle owo-subnav-status', 'IDLE · LOCAL');
    refs.subnavStatus = subnavStatus;
    refs.nav.appendChild(subnavStatus);
    updateSubnavStatus();
  }

  function renderSegmentedTabs() {
    const tabs = el('div', 'owo-segmented');
    tabs.setAttribute('role', 'tablist');
    tabs.setAttribute('aria-label', 'OwO Speak views');

    SECTIONS.forEach((item, idx) => {
      const btn = el('button', 'owo-segment', item.label);
      btn.type = 'button';
      btn.setAttribute('role', 'tab');
      btn.setAttribute('data-section', item.id);
      btn.setAttribute('aria-controls', 'owo-main');
      btn.setAttribute('aria-selected', String(state.section === item.id));
      btn.classList.toggle('is-active', state.section === item.id);
      btn.addEventListener('click', () => switchSection(item.id, 'tab'));
      btn.addEventListener('keydown', (evt) => {
        if (evt.key === 'ArrowRight' || evt.key === 'ArrowLeft') {
          evt.preventDefault();
          const delta = evt.key === 'ArrowRight' ? 1 : -1;
          const next = SECTIONS[(idx + delta + SECTIONS.length) % SECTIONS.length];
          switchSection(next.id, 'tab');
        }
      });
      tabs.appendChild(btn);
    });
    return tabs;
  }

  function renderConsole() {
    const drawer = refs.consoleDrawer;
    if (!drawer) return;
    drawer.hidden = !state.consoleOpen;
    if (refs.consoleToggleBtn) {
      refs.consoleToggleBtn.setAttribute('aria-expanded', String(state.consoleOpen));
    }
    if (!state.consoleOpen) return;

    drawer.textContent = '';
    const header = el('div', 'owo-console-header');
    header.appendChild(el('span', '', 'Local Diagnostics Console (Zero-Network)'));
    const clearBtn = el('button', 'owo-btn owo-btn-ghost owo-btn-sm', 'Clear');
    clearBtn.type = 'button';
    clearBtn.addEventListener('click', () => {
      state.consoleLines = [];
      renderConsole();
      const restored = drawer.querySelector('button');
      if (restored) restored.focus();
    });
    header.appendChild(clearBtn);
    drawer.appendChild(header);
    drawer.appendChild(el('pre', 'owo-console-log', state.consoleLines.join('\n') || '(no entries)'));
  }

  function renderAll() {
    refs.modeBadge = null;
    refs.subnavStatus = null;
    refs.sessionTag = null;
    refs.actionButtons = {};
    refs.transcriptViewport = null;
    refs.transcriptEmpty = null;
    refs.transcriptNodes.clear();
    refs.jumpBtn = null;
    refs.permPills.clear();
    refs.selectInputs.clear();
    refs.toggleStatePills.clear();
    refs.toggleButtons.clear();
    refs.glossaryInput = null;
    refs.socketStatusPill = null;

    renderSidebar();
    if (!refs.main) return;
    refs.main.textContent = '';

    const stack = el('div', 'owo-stack');
    stack.appendChild(renderSegmentedTabs());

    if (state.section === 'transcript') {
      stack.appendChild(renderLiveTranscriptCard());
    } else if (state.section === 'overview') {
      renderOverviewView(stack);
    } else if (state.section === 'settings') {
      stack.appendChild(renderSettingsCard());
      stack.appendChild(renderSocketStatusCollapsible());
    } else if (state.section === 'permissions') {
      stack.appendChild(renderPermissionsCard());
    }

    refs.main.appendChild(stack);
    updateActionButtons();
    patchTranscriptNodes();
    renderConsole();
  }

  async function pollSpeakLive() {
    if (!hasLiveBackend() || state.live.pollInFlight || state.live.pollDisabled) {
      return;
    }
    state.live.pollInFlight = true;
    try {
      const raw = await window.OwOUI.call('/api/svc/speak/live_snapshot', {
        after_seq: state.live.lastSeq,
      });
      if (raw && raw.approval_required) {
        state.live.pollDisabled = true;
        return;
      }
      const payload = unwrapRpcPayload(raw);
      if (payload && typeof payload === 'object') {
        applyLiveSnapshot(payload);
      }
    } catch (err) {
      const msg = String(err && err.message ? err.message : err);
      if (msg.includes('401') || msg.includes('403')) {
        state.live.pollDisabled = true;
      }
    } finally {
      state.live.pollInFlight = false;
    }
  }

  function hydrateTokenFromHash() {
    if (!window.OwOUI || !window.location || !window.location.hash) return;
    const params = new URLSearchParams(window.location.hash.replace(/^#/, ''));
    const token = params.get('t');
    if (token) {
      try {
        window.OwOUI.setToken(token);
      } catch (_err) {
        /* Ignore malformed hash tokens; OwOUI.call will fail closed. */
      }
    }
  }

  function boot() {
    refs.nav = document.getElementById('owo-nav');
    refs.main = document.getElementById('owo-main');
    refs.consoleDrawer = document.getElementById('owo-console-drawer');
    refs.consoleToggleBtn = document.getElementById('owo-console-toggle-btn');
    refs.productBadge = document.getElementById('owo-product-badge');
    refs.transportPill = document.getElementById('owo-transport-pill');

    hydrateTokenFromHash();

    if (window.OwOUI && typeof window.OwOUI.syncEmbeddedMode === 'function') {
      window.OwOUI.syncEmbeddedMode();
    }

    const themeSelect = document.getElementById('owo-theme-select');
    const urlTheme = new URLSearchParams(window.location.search).get('theme');
    const initialTheme = urlTheme || (document.documentElement.dataset.owoTheme || 'owo_brass');
    if (window.OwOUI) {
      const applied = window.OwOUI.applyTheme(initialTheme);
      if (themeSelect) {
        themeSelect.value = applied;
        themeSelect.addEventListener('change', () => {
          const next = window.OwOUI.applyTheme(themeSelect.value);
          logConsole(`Switched theme to ${next}`);
          window.OwOUI.toast(`Theme switched to ${next}`, 'ok', 1800);
        });
      }
      if (refs.transportPill) {
        refs.transportPill.textContent = window.OwOUI.transport();
      }
    }

    if (refs.consoleToggleBtn) {
      refs.consoleToggleBtn.addEventListener('click', () => {
        state.consoleOpen = !state.consoleOpen;
        renderConsole();
      });
    }

    const refreshBtn = document.getElementById('owo-refresh-btn');
    if (refreshBtn) {
      refreshBtn.addEventListener('click', () => {
        state.live.pollDisabled = false;
        pollSpeakLive();
        logConsole('Refreshed OwO Speak state');
      });
    }

    const closeBtn = document.getElementById('owo-close-btn');
    if (closeBtn) {
      closeBtn.addEventListener('click', () => {
        window.close();
      });
    }

    renderAll();

    if (state.live.pollTimer) {
      clearInterval(state.live.pollTimer);
    }
    state.live.pollTimer = window.setInterval(pollSpeakLive, POLL_INTERVAL_MS);

    window.OwOSpeakUI = Object.freeze({
      applyLiveSnapshot,
      applyPermissionsSnapshot,
      applyConfigSnapshot,
      getState: () => ({
        section: state.section,
        mode: state.live.mode,
        config: JSON.parse(JSON.stringify(state.config)),
        permissions: Object.assign({}, state.permissions),
        turnCount: state.live.finals.length + state.live.partials.size,
      }),
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
