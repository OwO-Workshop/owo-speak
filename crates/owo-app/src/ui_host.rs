//! Thin non-sandboxed, zero-network macOS GUI host (`owo-ui`) for `OwO Speak.app`.
//!
//! Coordinates `NSStatusItem` Menu Bar, floating `OwO Pill` HUD (`SPEAK-10`), `CGEventTap`
//! hotkeys & `AXUIElement` context + transient paste (`SPEAK-09`), and zero-copy 256 KiB
//! `xpc_shmem` dual-channel PCM streaming to the App-Sandboxed `dev.constdecimalserrno.owo-speak.core.xpc`
//! service. Never links networking libraries or `ControlSocketServer`.

use owo_core::{SpeakConfig, disable_core_dumps};
use owo_core_xpc::{
    CoreRequest, CoreResponse, CoreTransport, DualChannelShmemRing, OWO_CORE_XPC_SERVICE_ID,
    XpcClientConnection, XpcCoreClient, XpcPeerAuthPolicy,
};
use owo_macos::{
    AudioCaptureTccStatus, DictationDisplayState, HotkeyConfig, HotkeyStateMachine, HotkeySummary,
    HudConfig, HudStateMachine, MenuBarState, MicrophoneTccStatus, TccPermissionsState, TriggerKey,
    accessibility_status, build_menu_model, check_fn_conflict, status_bar_title,
};

use crate::error::AppResult;

/// Parses a trigger key identifier (`fn`, `globe`, `right-option`, `RightOption`, `cmd+o`, `⌘o`, etc.),
/// ignoring case and ` `, `-`, `_`, `+` separators.
#[must_use]
pub fn parse_trigger_key(raw: &str) -> Option<TriggerKey> {
    let key: String = raw
        .chars()
        .filter(|c| !matches!(c, ' ' | '-' | '_' | '+'))
        .flat_map(char::to_lowercase)
        .collect();
    match key.as_str() {
        "fn" | "globe" => Some(TriggerKey::Fn),
        "rightoption" | "option" => Some(TriggerKey::RightOption),
        "cmdo" | "commando" | "⌘o" => Some(TriggerKey::CommandO),
        _ => None,
    }
}

/// Resolves the active `owo-ui` dictation trigger from `OWO_SPEAK_TRIGGER`, defaulting to `Fn`.
#[must_use]
pub fn resolve_trigger_from_env() -> TriggerKey {
    std::env::var("OWO_SPEAK_TRIGGER")
        .ok()
        .as_deref()
        .and_then(parse_trigger_key)
        .unwrap_or(TriggerKey::Fn)
}

/// Resolves the active dictation trigger enforcing precedence:
/// `OWO_SPEAK_TRIGGER` > `speak.toml [hotkeys].dictation_shortcut` > [`TriggerKey::Fn`].
#[must_use]
pub fn resolve_trigger_with_override(
    env_override: Option<&str>,
    speak_cfg: &SpeakConfig,
) -> TriggerKey {
    env_override
        .and_then(parse_trigger_key)
        .or_else(|| parse_trigger_key(&speak_cfg.hotkeys.dictation_shortcut))
        .unwrap_or(TriggerKey::Fn)
}

/// Immutable runtime configuration for the thin `owo-ui` host.
#[derive(Debug, Clone)]
pub struct UiHostConfig {
    /// Target embedded XPC service identifier.
    pub xpc_service_id: String,
    /// Hotkey state-machine configuration (`Fn`, `RightOption`, or `Cmd+O` hold / double-tap).
    pub hotkey: HotkeyConfig,
    /// Floating `OwO Pill` HUD configuration.
    pub hud: HudConfig,
}

impl UiHostConfig {
    /// Constructs a [`UiHostConfig`] from `speak_cfg`, enforcing trigger precedence
    /// (`OWO_SPEAK_TRIGGER` > `speak.toml [hotkeys].dictation_shortcut` > `TriggerKey::Fn`),
    /// wiring `enable_command_mode = speak_cfg.command.enabled`, and applying HUD settings.
    #[must_use]
    pub fn from_speak_config(speak_cfg: &SpeakConfig) -> Self {
        let env_override = std::env::var("OWO_SPEAK_TRIGGER").ok();
        Self::from_speak_config_with_env(speak_cfg, env_override.as_deref())
    }

    /// Pure, headlessly testable variant of [`Self::from_speak_config`] accepting an explicit
    /// `OWO_SPEAK_TRIGGER` override value without mutating process environment variables.
    #[must_use]
    pub fn from_speak_config_with_env(speak_cfg: &SpeakConfig, env_override: Option<&str>) -> Self {
        Self {
            xpc_service_id: OWO_CORE_XPC_SERVICE_ID.to_owned(),
            hotkey: HotkeyConfig {
                trigger: resolve_trigger_with_override(env_override, speak_cfg),
                enable_command_mode: speak_cfg.command.enabled,
                ..HotkeyConfig::default()
            },
            hud: HudConfig {
                resting_pill_enabled: speak_cfg.hud.resting_pill_enabled,
                ..HudConfig::default()
            },
        }
    }
}

impl Default for UiHostConfig {
    fn default() -> Self {
        Self {
            xpc_service_id: OWO_CORE_XPC_SERVICE_ID.to_owned(),
            hotkey: HotkeyConfig {
                trigger: resolve_trigger_from_env(),
                ..HotkeyConfig::default()
            },
            hud: HudConfig::default(),
        }
    }
}

/// Summary produced by `owo-ui --smoke-check` proving startup hardening, 256 KiB `mmap`
/// `xpc_shmem` allocation, HUD/MenuBar/Hotkey initialization, and zero network usage.
#[derive(Debug, Clone)]
pub struct UiSmokeReport {
    /// Whether `setrlimit(RLIMIT_CORE, 0)` succeeded.
    pub core_dumps_disabled: bool,
    /// Byte size of the allocated `mmap(MAP_SHARED | MAP_ANON)` dual-channel PCM ring.
    pub shmem_ring_bytes: usize,
    /// Rendered Menu Bar title (`o w o`).
    pub status_title: String,
    /// Number of Menu Bar items constructed.
    pub menu_item_count: usize,
    /// Active `OwO Pill` HUD state label.
    pub hud_initial_state: String,
}

/// Thin zero-network UI host state machine bundling Menu Bar, HUD, Hotkeys, and the 256 KiB
/// `mmap` `xpc_shmem` dual-channel PCM ring.
pub struct UiHostController {
    config: UiHostConfig,
    hotkey_sm: HotkeyStateMachine,
    hud_sm: HudStateMachine,
    menu_state: MenuBarState,
    shmem_ring: DualChannelShmemRing,
    core_dumps_disabled: bool,
}

impl UiHostController {
    /// Initializes `owo-ui` with `setrlimit(RLIMIT_CORE, 0)` and a fresh 256 KiB `mmap`
    /// dual-channel PCM ring ready for `xpc_shmem_create`.
    pub fn initialize(config: UiHostConfig) -> AppResult<Self> {
        let core_dumps_disabled = disable_core_dumps().is_ok();
        let shmem_ring = DualChannelShmemRing::allocate_default()?;
        let hotkey_sm = HotkeyStateMachine::new(config.hotkey)?;
        let hud_sm = HudStateMachine::new(config.hud)?;
        let menu_state = MenuBarState {
            dictation: DictationDisplayState::Idle,
            hotkey: HotkeySummary::from_trigger(config.hotkey.trigger, false),
            fn_conflict: check_fn_conflict(config.hotkey.trigger),
            permissions: TccPermissionsState {
                accessibility: accessibility_status(),
                microphone: MicrophoneTccStatus::NotDetermined,
                audio_capture: AudioCaptureTccStatus::UnverifiedUntilCapture,
            },
            ..MenuBarState::default()
        };

        Ok(Self {
            config,
            hotkey_sm,
            hud_sm,
            menu_state,
            shmem_ring,
            core_dumps_disabled,
        })
    }

    /// Produces a deterministic smoke-check report without blocking on the macOS AppKit runloop.
    #[must_use]
    pub fn smoke_report(&self) -> UiSmokeReport {
        let items = build_menu_model(&self.menu_state);
        UiSmokeReport {
            core_dumps_disabled: self.core_dumps_disabled,
            shmem_ring_bytes: self.shmem_ring.mapped_len(),
            status_title: status_bar_title(&self.menu_state),
            menu_item_count: items.len(),
            hud_initial_state: format!("{:?}", self.hud_sm.state()),
        }
    }

    /// Returns a reference to the allocated `mmap` dual-channel PCM ring.
    #[must_use]
    pub fn shmem_ring(&self) -> &DualChannelShmemRing {
        &self.shmem_ring
    }

    /// Returns mutable access to the pure `HotkeyStateMachine`.
    pub fn hotkey_mut(&mut self) -> &mut HotkeyStateMachine {
        &mut self.hotkey_sm
    }

    /// Returns mutable access to the pure `HudStateMachine`.
    pub fn hud_mut(&mut self) -> &mut HudStateMachine {
        &mut self.hud_sm
    }

    /// Connects to the embedded App-Sandboxed `dev.constdecimalserrno.owo-speak.core.xpc`
    /// service using kernel-verified peer code-signing authentication and sends a `Ping`.
    pub fn connect_and_ping_xpc(&self) -> AppResult<CoreResponse> {
        let policy = XpcPeerAuthPolicy::bundle_identifier_pinned(&self.config.xpc_service_id);
        let conn = XpcClientConnection::connect(&self.config.xpc_service_id, &policy)?;
        let mut client = XpcCoreClient::new(conn);
        let resp = client.call(&CoreRequest::Ping)?;
        Ok(resp)
    }

    /// Explicitly volatile-zeroizes the shared PCM ring on session teardown.
    pub fn stop_audio_session(&self) {
        self.shmem_ring.zeroize_payloads();
    }
}
