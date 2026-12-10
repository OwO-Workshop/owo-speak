/* OwO Speak standalone UI runtime (strict-CSP pure DOM, zero innerHTML). */
(function initOwOSpeakApp() {
  'use strict';

  const POLL_INTERVAL_MS = 500;
  const MAX_LIVE_TURNS = 200;

  const SPEAK_TRIGGER_MODES = [
    { value: 'fn-hold-or-double-tap', label: 'Fn (hold or double-tap)' },
    { value: 'pad-talk-key', label: 'OwO Pad talk key' },
    { value: 'custom', label: 'Custom shortcut' },
  ];

  const SPEAK_PILL_POSITIONS = [
    { value: 'bottom-center', label: 'Bottom center' },
    { value: 'top-center', label: 'Top center' },
    { value: 'cursor', label: 'Near cursor' },
  ];

  const SPEAK_ASR_MODELS = [
    { value: 'parakeet-tdt-0.6b-ane', label: 'Parakeet TDT 0.6B (ANE)' },
    { value: 'whisper-large-v3-turbo-mlx', label: 'Whisper Large v3 Turbo (MLX)' },
  ];

  const SPEAK_CLEANUP_MODELS = [
    { value: 'qwen3-0.6b', label: 'Qwen3 0.6B' },
    { value: 'qwen3-1.7b', label: 'Qwen3 1.7B' },
  ];

  const SPEAK_PERMISSIONS = [
    { id: 'microphone', label: 'Microphone' },
    { id: 'accessibility', label: 'Accessibility' },
    { id: 'audio_capture', label: 'System Audio' },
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
    section: 'overview',
    consoleOpen: false,
    consoleLines: ['OwO Speak standalone UI initialized (zero-network local mode).'],
    config: {
      pill: {
        trigger_mode: 'fn-hold-or-double-tap',
        enabled: true,
        position: 'bottom-center',
      },
      cleanup: {
        enabled: true,
        model: 'qwen3-0.6b',
      },
      asr: {
        model: 'parakeet-tdt-0.6b-ane',
      },
      meetings: {
        enabled: true,
        control_socket_enabled: true,
      },
      public_glossary: ['OwO', 'CoreML', 'Parakeet'],
    },
    permissions: {
      microphone: 'granted',
      accessibility: 'not_trusted',
      audio_capture: 'unverified_until_capture',
    },
    live: {
      mode: 'idle',
      recordId: null,
      finals: [],
      partials: new Map(),
      flaggedSeqs: new Set(),
      flaggedOnly: false,
      autoScroll: true,
      lastSeq: 0,
      pollTimer: null,
    },
  };

  const refs = {
    nav: null,
    main: null,
    consoleDrawer: null,
    productBadge: null,
    transportPill: null,
    modeBadge: null,
    actionButtons: {},
    transcriptViewport: null,
    transcriptEmpty: null,
    transcriptNodes: new Map(),
    jumpBtn: null,
    permPills: new Map(),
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

  function speakerPillClass(speaker) {
    const s = String(speaker || '').toLowerCase();
    if (s === 'me' || s === 'you') return 'owo-speaker-pill owo-speaker-pill--me';
    if (s.includes('2') || s === 's2') return 'owo-speaker-pill owo-speaker-pill--s2';
    if (s.includes('3') || s === 's3') return 'owo-speaker-pill owo-speaker-pill--s3';
    if (s.includes('4') || s === 's4') return 'owo-speaker-pill owo-speaker-pill--s4';
    return 'owo-speaker-pill owo-speaker-pill--s1';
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

  function updateProductBadgeState() {
    if (!refs.productBadge) return;
    const nextState = state.live.mode === 'idle' ? 'idle' : 'working';
    refs.productBadge.setAttribute('data-owo-state', nextState);
  }

  function updateActionButtons() {
    const mode = state.live.mode;
    if (refs.modeBadge) {
      refs.modeBadge.textContent = MODE_LABELS[mode] || 'Idle';
      refs.modeBadge.className =
        mode === 'idle' ? 'owo-pill owo-pill--idle' : 'owo-pill owo-pill--working';
    }
    if (refs.actionButtons.startDictation) {
      refs.actionButtons.startDictation.disabled = mode !== 'idle';
    }
    if (refs.actionButtons.stopDictation) {
      refs.actionButtons.stopDictation.disabled = mode !== 'dictation';
    }
    if (refs.actionButtons.startMeeting) {
      refs.actionButtons.startMeeting.disabled = mode !== 'idle';
    }
    if (refs.actionButtons.stopMeeting) {
      refs.actionButtons.stopMeeting.disabled = mode !== 'meeting';
    }
    updateProductBadgeState();
  }

  function updatePermissionBadges() {
    for (const perm of SPEAK_PERMISSIONS) {
      const pill = refs.permPills.get(perm.id);
      if (!pill) continue;
      const raw = state.permissions[perm.id] || 'unknown';
      pill.className = permissionPillClass(raw);
      pill.textContent = humanizeTccStatus(raw);
      pill.setAttribute('data-tcc-raw', raw);
    }
  }

  async function saveSpeakSetting(key, value, label) {
    setConfigPath(key, value);
    if (typeof value === 'boolean') {
      const pill = refs.toggleStatePills.get(key);
      if (pill) {
        pill.className = value ? 'owo-pill owo-pill--happy' : 'owo-pill owo-pill--idle';
        pill.textContent = value ? 'On' : 'Off';
      }
      const btn = refs.toggleButtons.get(key);
      if (btn) {
        btn.textContent = value ? 'Disable' : 'Enable';
        btn.setAttribute('aria-pressed', String(value));
      }
    }
    if (window.OwOUI && window.OwOUI.transport() !== 'offline') {
      try {
        await window.OwOUI.call('/api/config/set', {
          file: 'speak',
          key,
          value: Array.isArray(value) ? JSON.stringify(value) : String(value),
        });
      } catch (err) {
        logConsole(`Local config update (${key}): ${err.message || err}`);
      }
    }
    logConsole(`Saved ${label}`);
    if (window.OwOUI) {
      window.OwOUI.toast(`Saved ${label}`, 'success', 2000);
    }
  }

  async function triggerSpeakAction(action, label) {
    if (action === 'dictation.start') {
      state.live.mode = 'dictation';
    } else if (action === 'meeting.start') {
      state.live.mode = 'meeting';
    } else if (action === 'dictation.stop' || action === 'meeting.stop') {
      state.live.mode = 'idle';
      state.live.partials.clear();
      patchTranscriptNodes();
    }
    updateActionButtons();
    if (window.OwOUI && window.OwOUI.transport() !== 'offline') {
      try {
        await window.OwOUI.call(`/api/svc/speak/${action}`, {});
      } catch (err) {
        logConsole(`RPC ${action} (offline/standalone fallback): ${err.message || err}`);
      }
    }
    logConsole(`${label} (mode=${state.live.mode})`);
    if (window.OwOUI) {
      window.OwOUI.toast(`${label}`, 'info', 1800);
    }
  }

  function buildTurnNode(turnKey, entry) {
    const turn = el('article', 'owo-transcript-turn');
    turn.setAttribute('data-turn-key', turnKey);
    const isFlagged = state.live.flaggedSeqs.has(entry.seq);
    turn.classList.toggle('is-flagged', isFlagged);

    const head = el('div', 'owo-transcript-turn-head');
    const meta = el('div', 'owo-transcript-turn-meta');
    const speakerPill = el('span', speakerPillClass(entry.speaker), entry.speaker);
    const timeEl = el('span', 'owo-transcript-time', formatTranscriptTime(entry.timestamp_ms));
    const livePill = el('span', 'owo-pill owo-pill--thinking', 'live');
    livePill.hidden = Boolean(entry.is_final);
    meta.appendChild(speakerPill);
    meta.appendChild(timeEl);
    meta.appendChild(livePill);
    head.appendChild(meta);

    const actions = el('div', 'owo-transcript-turn-actions');
    const copyBtn = el('button', 'owo-btn owo-btn-ghost owo-btn-sm', 'Copy');
    copyBtn.type = 'button';
    copyBtn.addEventListener('click', () => {
      const currentText = turn._textEl ? turn._textEl.textContent : entry.text;
      if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        navigator.clipboard.writeText(currentText || '').catch(() => {});
      }
      if (window.OwOUI) {
        window.OwOUI.toast(`Copied ${entry.speaker} turn`, 'success', 1600);
      }
    });
    const flagBtn = el('button', 'owo-btn owo-btn-ghost owo-btn-sm', isFlagged ? 'Flagged' : 'Flag');
    flagBtn.type = 'button';
    flagBtn.setAttribute('aria-pressed', String(isFlagged));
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
    turn._speakerPill = speakerPill;
    turn._timeEl = timeEl;
    turn._livePill = livePill;
    turn._textEl = textEl;
    return turn;
  }

  function orderedVisibleTurns() {
    const combined = state.live.finals.slice();
    for (const partial of state.live.partials.values()) {
      combined.push(partial);
    }
    combined.sort((a, b) => (a.seq || 0) - (b.seq || 0));
    if (!state.live.flaggedOnly) {
      return combined;
    }
    return combined.filter((item) => state.live.flaggedSeqs.has(item.seq));
  }

  function patchTranscriptNodes() {
    const viewport = refs.transcriptViewport;
    if (!viewport) return;

    const entries = orderedVisibleTurns();
    if (refs.transcriptEmpty) {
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
        if (node._textEl.textContent !== entry.text) {
          node._textEl.textContent = entry.text;
        }
        const nextTime = formatTranscriptTime(entry.timestamp_ms);
        if (node._timeEl.textContent !== nextTime) {
          node._timeEl.textContent = nextTime;
        }
        const nextSpeakerClass = speakerPillClass(entry.speaker);
        if (node._speakerPill.className !== nextSpeakerClass) {
          node._speakerPill.className = nextSpeakerClass;
        }
        if (node._speakerPill.textContent !== entry.speaker) {
          node._speakerPill.textContent = entry.speaker;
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
  }

  function applyLiveSnapshot(payload) {
    if (!payload || typeof payload !== 'object') return;
    const nextMode = typeof payload.mode === 'string' ? payload.mode : state.live.mode;
    const nextRecordId = payload.record_id || null;
    if (nextRecordId && state.live.recordId && nextRecordId !== state.live.recordId) {
      state.live.finals = [];
      state.live.partials.clear();
      state.live.flaggedSeqs.clear();
      state.live.lastSeq = 0;
    }
    state.live.mode = nextMode;
    state.live.recordId = nextRecordId;

    const turns = Array.isArray(payload.turns) ? payload.turns : [];
    for (const raw of turns) {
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
    if (state.live.finals.length > MAX_LIVE_TURNS) {
      state.live.finals.splice(0, state.live.finals.length - MAX_LIVE_TURNS);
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
    if (cfg.cleanup) Object.assign(state.config.cleanup, cfg.cleanup);
    if (cfg.asr) Object.assign(state.config.asr, cfg.asr);
    if (cfg.meetings) Object.assign(state.config.meetings, cfg.meetings);
    if (Array.isArray(cfg.public_glossary)) {
      state.config.public_glossary = cfg.public_glossary.slice();
    }
  }

  function renderActionsCard() {
    const card = el('article', 'owo-card');
    const head = el('div', 'owo-card-header');
    head.appendChild(el('h2', '', 'Live Actions'));
    const modeBadge = el('span', 'owo-pill owo-pill--idle', MODE_LABELS[state.live.mode] || 'Idle');
    refs.modeBadge = modeBadge;
    head.appendChild(modeBadge);
    card.appendChild(head);

    const body = el('div', 'owo-card-body');
    const row = el('div', 'owo-actions-grid');

    const startDict = el('button', 'owo-btn owo-btn-primary', 'Start Dictation');
    startDict.type = 'button';
    startDict.setAttribute('data-speak-action', 'dictation.start');
    startDict.addEventListener('click', () => triggerSpeakAction('dictation.start', 'Started dictation'));

    const stopDict = el('button', 'owo-btn', 'Stop Dictation');
    stopDict.type = 'button';
    stopDict.setAttribute('data-speak-action', 'dictation.stop');
    stopDict.addEventListener('click', () => triggerSpeakAction('dictation.stop', 'Stopped dictation'));

    const startMtg = el('button', 'owo-btn owo-btn-primary', 'Start Meeting');
    startMtg.type = 'button';
    startMtg.setAttribute('data-speak-action', 'meeting.start');
    startMtg.addEventListener('click', () => triggerSpeakAction('meeting.start', 'Started meeting capture'));

    const stopMtg = el('button', 'owo-btn', 'Stop Meeting');
    stopMtg.type = 'button';
    stopMtg.setAttribute('data-speak-action', 'meeting.stop');
    stopMtg.addEventListener('click', () => triggerSpeakAction('meeting.stop', 'Stopped meeting capture'));

    refs.actionButtons = {
      startDictation: startDict,
      stopDictation: stopDict,
      startMeeting: startMtg,
      stopMeeting: stopMtg,
    };

    row.appendChild(startDict);
    row.appendChild(stopDict);
    row.appendChild(startMtg);
    row.appendChild(stopMtg);
    body.appendChild(row);
    card.appendChild(body);
    updateActionButtons();
    return card;
  }

  function renderLiveTranscriptCard() {
    const card = el('article', 'owo-card');
    const head = el('div', 'owo-card-header');
    head.appendChild(el('h2', '', 'Live Transcript'));
    head.appendChild(el('span', 'owo-mono owo-muted', '500 ms diffed stream'));
    card.appendChild(head);

    const body = el('div', 'owo-card-body');
    const toolbar = el('div', 'owo-transcript-toolbar');

    const filterBtn = el('button', 'owo-btn owo-btn-ghost owo-btn-sm', 'Flagged only');
    filterBtn.type = 'button';
    filterBtn.setAttribute('aria-pressed', String(state.live.flaggedOnly));
    filterBtn.addEventListener('click', () => {
      state.live.flaggedOnly = !state.live.flaggedOnly;
      filterBtn.setAttribute('aria-pressed', String(state.live.flaggedOnly));
      patchTranscriptNodes();
    });

    const jumpBtn = el('button', 'owo-btn owo-btn-ghost owo-btn-sm', 'Jump to latest');
    jumpBtn.type = 'button';
    jumpBtn.hidden = true;
    jumpBtn.addEventListener('click', () => {
      state.live.autoScroll = true;
      if (refs.transcriptViewport) {
        refs.transcriptViewport.scrollTop = refs.transcriptViewport.scrollHeight;
      }
      jumpBtn.hidden = true;
    });
    refs.jumpBtn = jumpBtn;

    toolbar.appendChild(filterBtn);
    toolbar.appendChild(jumpBtn);
    body.appendChild(toolbar);

    const empty = el('p', 'owo-muted', 'No live transcript turns yet. Start dictation or a meeting to stream turns.');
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
    patchTranscriptNodes();
    return card;
  }

  function makeSelectRow(id, label, subtitle, key, options, currentValue) {
    const row = el('div', 'owo-status-row');
    const info = el('div', 'owo-stack');
    const labelEl = el('label', '', label);
    labelEl.setAttribute('for', id);
    labelEl.style.fontWeight = '600';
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
    head.appendChild(el('h2', '', 'OwO Speak Settings'));
    head.appendChild(el('span', 'owo-pill owo-pill--happy', '0600 atomic'));
    card.appendChild(head);

    const body = el('div', 'owo-card-body');
    body.appendChild(
      el('p', 'owo-muted', 'Changes write to ~/.config/owo/speak.toml and hot-reload without interrupting active edits.')
    );

    const list = el('div', 'owo-status-list');
    list.appendChild(
      makeSelectRow(
        'speak-trigger-mode',
        'Dictation Trigger Mode',
        'Shortcut that starts and stops voice dictation',
        'pill.trigger_mode',
        SPEAK_TRIGGER_MODES,
        cfg.pill.trigger_mode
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
      makeSelectRow(
        'speak-asr-model',
        'Speech Recognition Model',
        'Local Apple Silicon speech-to-text engine',
        'asr.model',
        SPEAK_ASR_MODELS,
        cfg.asr.model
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
    const glossaryLabel = el('label', '', 'Public Glossary');
    glossaryLabel.setAttribute('for', 'speak-public-glossary');
    glossaryLabel.style.fontWeight = '600';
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
    head.appendChild(el('h2', '', 'macOS Permissions (TCC)'));
    head.appendChild(el('span', 'owo-muted', 'Local privacy checks'));
    card.appendChild(head);

    const body = el('div', 'owo-card-body');
    const list = el('div', 'owo-status-list');
    refs.permPills.clear();

    for (const perm of SPEAK_PERMISSIONS) {
      const row = el('div', 'owo-status-row');
      const info = el('div', 'owo-stack');
      info.appendChild(el('strong', '', perm.label));
      info.appendChild(el('span', 'owo-muted', `Required for local ${perm.label.toLowerCase()} capture`));
      row.appendChild(info);

      const raw = state.permissions[perm.id] || 'unknown';
      const pill = el('span', permissionPillClass(raw), humanizeTccStatus(raw));
      pill.setAttribute('data-tcc-id', perm.id);
      pill.setAttribute('data-tcc-raw', raw);
      refs.permPills.set(perm.id, pill);
      row.appendChild(pill);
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

  function renderSidebar() {
    if (!refs.nav) return;
    refs.nav.textContent = '';
    refs.nav.appendChild(el('div', 'owo-nav-heading', 'OwO Speak'));

    const sections = [
      { id: 'overview', label: 'Overview' },
      { id: 'transcript', label: 'Live Transcript' },
      { id: 'settings', label: 'Settings' },
      { id: 'permissions', label: 'Permissions' },
    ];
    for (const sec of sections) {
      const btn = el('button', sec.id === state.section ? 'owo-nav-item is-active' : 'owo-nav-item', sec.label);
      btn.type = 'button';
      if (sec.id === state.section) {
        btn.setAttribute('aria-current', 'page');
      }
      btn.addEventListener('click', () => {
        state.section = sec.id;
        renderAll();
      });
      refs.nav.appendChild(btn);
    }
  }

  function renderSegmentedTabs() {
    const tabs = el('div', 'owo-segmented');
    tabs.setAttribute('role', 'tablist');
    tabs.setAttribute('aria-label', 'OwO Speak views');

    const items = [
      { id: 'overview', label: 'Overview' },
      { id: 'transcript', label: 'Live Transcript' },
      { id: 'settings', label: 'Settings' },
      { id: 'permissions', label: 'Permissions' },
    ];
    for (const item of items) {
      const btn = el('button', 'owo-segment', item.label);
      btn.type = 'button';
      btn.setAttribute('role', 'tab');
      btn.setAttribute('aria-selected', String(state.section === item.id));
      btn.classList.toggle('is-active', state.section === item.id);
      btn.addEventListener('click', () => {
        state.section = item.id;
        renderAll();
      });
      tabs.appendChild(btn);
    }
    return tabs;
  }

  function renderConsole() {
    const drawer = refs.consoleDrawer;
    if (!drawer) return;
    drawer.hidden = !state.consoleOpen;
    if (!state.consoleOpen) return;

    drawer.textContent = '';
    const header = el('div', 'owo-console-header');
    header.appendChild(el('span', '', 'Local Diagnostics Console (Zero-Network)'));
    const clearBtn = el('button', 'owo-btn owo-btn-ghost owo-btn-sm', 'Clear');
    clearBtn.type = 'button';
    clearBtn.addEventListener('click', () => {
      state.consoleLines = [];
      renderConsole();
    });
    header.appendChild(clearBtn);
    drawer.appendChild(header);
    drawer.appendChild(el('pre', 'owo-console-log', state.consoleLines.join('\n') || '(no entries)'));
  }

  function renderAll() {
    renderSidebar();
    if (!refs.main) return;
    refs.main.textContent = '';

    const stack = el('div', 'owo-stack');
    stack.appendChild(renderSegmentedTabs());

    if (state.section === 'overview') {
      stack.appendChild(renderActionsCard());
      stack.appendChild(renderLiveTranscriptCard());
      stack.appendChild(renderSettingsCard());
      stack.appendChild(renderPermissionsCard());
      stack.appendChild(renderSocketStatusCollapsible());
    } else if (state.section === 'transcript') {
      stack.appendChild(renderActionsCard());
      stack.appendChild(renderLiveTranscriptCard());
    } else if (state.section === 'settings') {
      stack.appendChild(renderSettingsCard());
      stack.appendChild(renderSocketStatusCollapsible());
    } else if (state.section === 'permissions') {
      stack.appendChild(renderPermissionsCard());
    }

    refs.main.appendChild(stack);
    renderConsole();
  }

  async function pollSpeakLive() {
    if (!window.OwOUI || window.OwOUI.transport() === 'offline') {
      return;
    }
    try {
      const res = await window.OwOUI.call('/api/svc/speak/live.poll', {
        since_seq: state.live.lastSeq,
      });
      if (res && typeof res === 'object') {
        applyLiveSnapshot(res);
      }
    } catch (_err) {
      /* Standalone static server has no live backend; stay silent. */
    }
  }

  function boot() {
    refs.nav = document.getElementById('owo-nav');
    refs.main = document.getElementById('owo-main');
    refs.consoleDrawer = document.getElementById('owo-console-drawer');
    refs.productBadge = document.getElementById('owo-product-badge');
    refs.transportPill = document.getElementById('owo-transport-pill');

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
          window.OwOUI.toast(`Theme switched to ${next}`, 'info', 1800);
        });
      }
      if (refs.transportPill) {
        refs.transportPill.textContent = window.OwOUI.transport();
      }
    }

    const consoleBtn = document.getElementById('owo-console-toggle-btn');
    if (consoleBtn) {
      consoleBtn.addEventListener('click', () => {
        state.consoleOpen = !state.consoleOpen;
        renderConsole();
      });
    }

    const refreshBtn = document.getElementById('owo-refresh-btn');
    if (refreshBtn) {
      refreshBtn.addEventListener('click', () => {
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
