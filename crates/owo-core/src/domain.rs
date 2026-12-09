//! Canonical domain types for OwO Speak (`GLOSSARY.md`).

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use zeroize::{Zeroize, ZeroizeOnDrop};

use crate::error::{OwoError, OwoResult};

/// Maximum accepted byte size for `speak.toml` before parsing (64 KiB, well above realistic
/// user configs while capping TOML parser allocation against untrusted input).
pub const MAX_CONFIG_BYTES: usize = 64 * 1024;
/// Maximum allowed character count for `selected_text` or `surrounding_context` (1024 chars per
/// prompt-injection surface cap in `docs/research/08-security-privacy.md`).
pub const MAX_CONTEXT_CHARS: usize = 1024;
/// Maximum allowed character count for a dictionary canonical term or alias (128 chars covers
/// long technical identifiers without bloating Phonetic RAG prompts).
pub const MAX_DICTIONARY_TERM_CHARS: usize = 128;
/// Maximum number of phonetic aliases permitted per dictionary entry (16 bounds per-term RAG fanout).
pub const MAX_DICTIONARY_ALIASES: usize = 16;
/// Maximum allowed character count for a snippet trigger phrase (128 chars covers multi-word phrases).
pub const MAX_SNIPPET_TRIGGER_CHARS: usize = 128;
/// Maximum allowed character count for a snippet replacement payload (4096 chars covers boilerplate
/// templates while bounding expansion size).
pub const MAX_SNIPPET_PAYLOAD_CHARS: usize = 4096;
/// Maximum allowed character count for a model identifier string (128 chars covers Hugging Face /
/// local slug IDs safely within filename limits).
pub const MAX_MODEL_ID_CHARS: usize = 128;
/// Maximum allowed character count for hotkey shortcut descriptions (64 chars covers chord labels).
pub const MAX_SHORTCUT_CHARS: usize = 64;
/// Maximum allowed character count for transcript record identifiers (128 chars leaves headroom
/// for `.owot` suffixes and AAD headers within macOS 255-byte filename limits).
pub const MAX_RECORD_ID_CHARS: usize = 128;
/// Maximum allowed character count for bundle identifiers and app display names (256 chars covers
/// reverse-DNS macOS bundle identifiers).
pub const MAX_APP_IDENTIFIER_CHARS: usize = 256;
/// Minimum allowed pre-roll ring buffer duration in milliseconds (100 ms floor avoids clipped onset).
pub const MIN_PRE_ROLL_MS: u32 = 100;
/// Maximum allowed pre-roll ring buffer duration in milliseconds (2000 ms caps wired RAM budget).
pub const MAX_PRE_ROLL_MS: u32 = 2_000;
/// Default pre-roll ring buffer duration in milliseconds (`180 ms` captures soft onset without
/// pulling preceding ambient breath/clicks into the utterance).
pub const DEFAULT_PRE_ROLL_MS: u32 = 180;
/// Minimum allowed VAD inter-clause pause threshold in milliseconds (100 ms avoids mid-word splits).
pub const MIN_VAD_PAUSE_MS: u32 = 100;
/// Maximum allowed VAD inter-clause pause threshold in milliseconds (5000 ms bounds flush latency).
pub const MAX_VAD_PAUSE_MS: u32 = 5_000;
/// Default VAD inter-clause pause threshold in milliseconds (`1_400 ms` avoids mid-sentence splits
/// during natural thinking pauses).
pub const DEFAULT_VAD_PAUSE_MS: u32 = 1_400;

/// Maximum number of per-app style override entries permitted in `[style]` (`64`).
pub const MAX_STYLE_OVERRIDES: usize = 64;
/// Default feedback vault retention period in days (`14`).
pub const DEFAULT_FEEDBACK_RETENTION_DAYS: u16 = 14;
/// Minimum allowed feedback vault retention period in days (`1`).
pub const MIN_FEEDBACK_RETENTION_DAYS: u16 = 1;
/// Maximum allowed feedback vault retention period in days (`365`).
pub const MAX_FEEDBACK_RETENTION_DAYS: u16 = 365;
/// Default maximum number of feedback traces retained (`500`).
pub const DEFAULT_FEEDBACK_MAX_TRACES: usize = 500;
/// Minimum allowed feedback trace cap (`1`).
pub const MIN_FEEDBACK_MAX_TRACES: usize = 1;
/// Maximum allowed feedback trace cap (`10_000`).
pub const MAX_FEEDBACK_MAX_TRACES: usize = 10_000;
/// Default feedback vault disk quota in MiB (`100`).
pub const DEFAULT_FEEDBACK_MAX_DISK_MB: u32 = 100;
/// Minimum allowed feedback vault disk quota in MiB (`1`).
pub const MIN_FEEDBACK_MAX_DISK_MB: u32 = 1;
/// Maximum allowed feedback vault disk quota in MiB (`2_048`).
pub const MAX_FEEDBACK_MAX_DISK_MB: u32 = 2_048;
/// Default repetition threshold before promoting a learned dictionary correction (`2`).
pub const DEFAULT_FEEDBACK_DICT_PROMOTE_THRESHOLD: u8 = 2;
/// Minimum allowed dictionary promotion threshold (`1`).
pub const MIN_FEEDBACK_DICT_PROMOTE_THRESHOLD: u8 = 1;
/// Maximum allowed dictionary promotion threshold (`20`).
pub const MAX_FEEDBACK_DICT_PROMOTE_THRESHOLD: u8 = 20;
/// Maximum number of post-paste AX sample delays permitted (`4`).
pub const MAX_FEEDBACK_SAMPLE_DELAYS: usize = 4;
/// Minimum allowed post-paste AX sample delay in seconds (`1`).
pub const MIN_FEEDBACK_SAMPLE_DELAY_SECS: u16 = 1;
/// Maximum allowed post-paste AX sample delay in seconds (`60`).
pub const MAX_FEEDBACK_SAMPLE_DELAY_SECS: u16 = 60;
/// Maximum number of user-excluded bundle identifiers permitted in `[feedback]` (`64`).
pub const MAX_FEEDBACK_EXCLUDED_BUNDLES: usize = 64;
/// Default meeting detection start debounce duration in seconds (`5`).
pub const DEFAULT_MEETING_START_DEBOUNCE_SECS: u16 = 5;
/// Minimum allowed meeting detection start debounce duration in seconds (`1`).
pub const MIN_MEETING_START_DEBOUNCE_SECS: u16 = 1;
/// Maximum allowed meeting detection start debounce duration in seconds (`60`).
pub const MAX_MEETING_START_DEBOUNCE_SECS: u16 = 60;
/// Default meeting detection stop grace period in seconds (`20`).
pub const DEFAULT_MEETING_STOP_GRACE_SECS: u16 = 20;
/// Minimum allowed meeting detection stop grace period in seconds (`5`).
pub const MIN_MEETING_STOP_GRACE_SECS: u16 = 5;
/// Maximum allowed meeting detection stop grace period in seconds (`300`).
pub const MAX_MEETING_STOP_GRACE_SECS: u16 = 300;
/// Default meeting detection prompt timeout in seconds (`30`).
pub const DEFAULT_MEETING_PROMPT_TIMEOUT_SECS: u16 = 30;
/// Minimum allowed meeting detection prompt timeout in seconds (`5`).
pub const MIN_MEETING_PROMPT_TIMEOUT_SECS: u16 = 5;
/// Maximum allowed meeting detection prompt timeout in seconds (`300`).
pub const MAX_MEETING_PROMPT_TIMEOUT_SECS: u16 = 300;
/// Default per-process dismiss / manual-stop snooze cooldown in seconds (`180`).
pub const DEFAULT_MEETING_DISMISS_COOLDOWN_SECS: u16 = 180;
/// Minimum allowed per-process dismiss / manual-stop snooze cooldown in seconds (`15`).
pub const MIN_MEETING_DISMISS_COOLDOWN_SECS: u16 = 15;
/// Maximum allowed per-process dismiss / manual-stop snooze cooldown in seconds (`3600`).
pub const MAX_MEETING_DISMISS_COOLDOWN_SECS: u16 = 3_600;
/// Maximum number of bundle identifiers permitted in `extra_bundle_ids` or `excluded_bundle_ids` (`64`).
pub const MAX_MEETING_DETECT_BUNDLES: usize = 64;
/// Canonical `speak.toml` configuration schema version (`schemas/v1/speak.schema.json`).
pub const SPEAK_CONFIG_SCHEMA_VERSION: u32 = 1;
/// Maximum allowed character count for `audio.input_device` (`256`).
pub const MAX_INPUT_DEVICE_CHARS: usize = 256;
/// Maximum allowed character count for `camera.upstream_camera_id` (`256`).
pub const MAX_CAMERA_ID_CHARS: usize = 256;
/// Maximum allowed character count for `asr.model_cache_dir` and `vault.vault_dir` (`512`).
pub const MAX_CONFIG_DIR_CHARS: usize = 512;
/// Maximum allowed `earshot` VAD aggressiveness tier (`0..=3`).
pub const MAX_VAD_AGGRESSIVENESS: u8 = 3;
/// Default `earshot` VAD aggressiveness tier (`2`).
pub const DEFAULT_VAD_AGGRESSIVENESS: u8 = 2;
/// Default internal resampled PCM rate in Hz (`16000`).
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 16_000;
/// Minimum allowed `cleanup.max_output_ratio` (`1.0`).
pub const MIN_MAX_OUTPUT_RATIO: f64 = 1.0;
/// Maximum allowed `cleanup.max_output_ratio` (`2.5`).
pub const MAX_MAX_OUTPUT_RATIO: f64 = 2.5;
/// Default `cleanup.max_output_ratio` (`1.4`).
pub const DEFAULT_MAX_OUTPUT_RATIO: f64 = 1.4;
/// Default floating pill waveform refresh rate in Hz (`120`).
pub const DEFAULT_WAVEFORM_FPS: u16 = 120;
/// Maximum allowed `meetings.audio_retention_days` (`365`).
pub const MAX_AUDIO_RETENTION_DAYS: u16 = 365;
/// Maximum number of terms permitted in `public_glossary` (`500`).
pub const MAX_PUBLIC_GLOSSARY_ITEMS: usize = 500;
/// Maximum character count per `public_glossary` term (`128`).
pub const MAX_PUBLIC_GLOSSARY_TERM_CHARS: usize = 128;
/// Default Core Audio input device selector (`"system-default"`).
pub const DEFAULT_INPUT_DEVICE: &str = "system-default";
/// Default BCP-47 language tag for ASR (`"en"`).
pub const DEFAULT_ASR_LANGUAGE: &str = "en";
/// Default local model cache directory (`~/Library/Application Support/owo/speak/models`).
pub const DEFAULT_MODEL_CACHE_DIR: &str = "~/Library/Application Support/owo/speak/models";
/// Default encrypted vault directory (`~/Library/Application Support/owo/speak/vault`).
pub const DEFAULT_VAULT_DIR: &str = "~/Library/Application Support/owo/speak/vault";
/// Canonical encrypted vault envelope format identifier (`"owoe-v1"`).
pub const VAULT_ENVELOPE_FORMAT: &str = "owoe-v1";
/// Canonical encrypted vault AEAD cipher identifier (`"aes-256-gcm"`).
pub const VAULT_CIPHER: &str = "aes-256-gcm";
/// Canonical macOS Keychain accessibility attribute (`"WhenUnlockedThisDeviceOnly"`).
pub const VAULT_KEYCHAIN_ACCESSIBILITY: &str = "WhenUnlockedThisDeviceOnly";
/// Highest ASCII C0 control byte (`0x00..=0x1F`) rejected in paths and identifiers.
pub(crate) const ASCII_CONTROL_MAX: u8 = 0x1F;
/// ASCII DEL byte (`0x7F`) rejected in paths and identifiers.
pub(crate) const ASCII_DEL: u8 = 0x7F;
/// Redaction sentinel emitted by custom `Debug` implementations on sensitive fields.
const REDACTED: &str = "[REDACTED]";

/// Known macOS terminal emulator bundle identifiers subject to newline stripping
/// and default context-read refusal.
const TERMINAL_BUNDLE_IDS: &[&str] = &[
    "com.apple.Terminal",
    "com.googlecode.iterm2",
    "com.mitchellh.ghostty",
    "dev.warp.Warp-Stable",
    "net.kovidgoyal.kitty",
    "org.alacritty",
    "com.github.wez.wezterm",
    "dev.constdecimalserrno.owo-mux",
];

/// Known macOS password manager bundle identifiers denied Accessibility context reads.
const PASSWORD_MANAGER_BUNDLE_IDS: &[&str] = &[
    "com.agilebits.onepassword7",
    "com.1password.1password",
    "com.bitwarden.desktop",
    "org.keepassxc.keepassxc",
    "com.apple.keychainaccess",
    "com.apple.Passwords",
];

/// Global hotkey registration mechanism.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum HotkeyMode {
    /// Carbon `RegisterEventHotKey`: requires neither Input Monitoring nor Accessibility.
    RegisterEventHotKey,
    /// `CGEventTap` mode for bare modifier triggers (e.g. `Fn`, `Fn+Cmd`).
    #[default]
    EventTapOptIn,
}

/// Global hotkey bindings for Dictation, Command, and Meeting modes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HotkeyBinding {
    /// Hotkey backend mode (defaults to `EventTapOptIn` for `Fn` / `Fn+Cmd`).
    pub mode: HotkeyMode,
    /// Shortcut string for Dictation Mode.
    pub dictation_shortcut: String,
    /// Shortcut string for Command Mode.
    pub command_shortcut: String,
    /// Shortcut string for Meeting Mode.
    pub meeting_shortcut: String,
}

impl Default for HotkeyBinding {
    fn default() -> Self {
        Self {
            mode: HotkeyMode::EventTapOptIn,
            dictation_shortcut: "Fn".to_owned(),
            command_shortcut: "Fn+Cmd".to_owned(),
            meeting_shortcut: "Cmd+Shift+M".to_owned(),
        }
    }
}

/// Cleanup aggressiveness level controlling how much the local pipeline edits spoken text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CleanupLevel {
    /// Preserve spoken words verbatim (only control-char hygiene and snippet hydration).
    Verbatim,
    /// Light polish: remove filled pauses and stutters, fix casing and terminal punctuation.
    Light,
    /// Full Wispr-class cleanup (default): disfluencies, self-repairs, ITN, lists, and tone.
    #[default]
    Medium,
}

/// Local cleanup backend selector (strictly zero-network, on-device).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CleanupProvider {
    /// Automatically use local `owo-qwen3-metal` when weights exist, falling back to deterministic.
    #[default]
    Auto,
    /// Require local Apple Silicon Metal `Qwen3-0.6B`/`1.7B` weights.
    LocalQwen3,
    /// Use the zero-weight deterministic offline cleaner without loading LLM weights.
    Deterministic,
}

/// Stylistic tone preset applied to prose profiles and per-app overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StylePreset {
    /// Full capitalization, complete punctuation, and structured paragraphs.
    Formal,
    /// Balanced natural punctuation and contractions (default).
    #[default]
    Casual,
    /// Relaxed chat tone with minimal trailing punctuation and lowercase start on short lines.
    VeryCasual,
    /// Energetic conversational tone permitting exclamation marks where natural.
    Excited,
}

/// Context-aware style presets and per-application overrides (`[style]` in `speak.local.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StyleSettings {
    /// Fallback style preset when no specific category or app override matches.
    pub default_preset: StylePreset,
    /// Style preset for personal messaging apps (Messages, Discord, Telegram, WhatsApp).
    pub personal_chat: StylePreset,
    /// Style preset for work chat apps (Slack, Teams).
    pub work_chat: StylePreset,
    /// Style preset for email clients and webmail compose surfaces.
    pub email: StylePreset,
    /// Explicit bundle-ID -> [`StylePreset`] overrides (at most `MAX_STYLE_OVERRIDES` entries).
    pub per_app_overrides: BTreeMap<String, StylePreset>,
}

impl Default for StyleSettings {
    fn default() -> Self {
        Self {
            default_preset: StylePreset::Casual,
            personal_chat: StylePreset::Casual,
            work_chat: StylePreset::Casual,
            email: StylePreset::Formal,
            per_app_overrides: BTreeMap::new(),
        }
    }
}

/// Dictation Mode runtime settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DictationSettings {
    /// Whether Dictation Mode is enabled.
    pub enabled: bool,
    /// Pre-roll ring buffer duration in milliseconds (`100..=2000`).
    pub pre_roll_ms: u32,
    /// VAD silence pause threshold for progressive clause commit in milliseconds (`100..=5000`).
    pub vad_pause_ms: u32,
    /// Whether local Metal LLM cleanup runs after ASR.
    pub enable_llm_cleanup: bool,
    /// Cleanup aggressiveness level (`verbatim`, `light`, `medium`).
    pub cleanup_level: CleanupLevel,
    /// Local cleanup backend selector (`auto`, `local_qwen3`, `deterministic`).
    pub cleanup_provider: CleanupProvider,
    /// Whether completed pause clauses are formatted progressively on the fly while dictating.
    pub progressive_pause_cleanup: bool,
    /// Opt-in flag enabling `Shift+Return` multiline TUI paste for `AgentPrompt` inside terminals
    /// (fail-closed `false`; raw `\n` is never placed onto a terminal clipboard).
    pub agent_multiline_shift_return: bool,
}

impl Default for DictationSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            pre_roll_ms: DEFAULT_PRE_ROLL_MS,
            vad_pause_ms: DEFAULT_VAD_PAUSE_MS,
            enable_llm_cleanup: true,
            cleanup_level: CleanupLevel::Medium,
            cleanup_provider: CleanupProvider::Auto,
            progressive_pause_cleanup: true,
            agent_multiline_shift_return: false,
        }
    }
}

/// Meeting Mode dual-stream transcription settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MeetingSettings {
    /// Whether Meeting Mode is enabled.
    pub enabled: bool,
    /// Whether remote system audio (`Others`) is captured via Core Audio Process Taps.
    pub capture_system_audio: bool,
    /// Opt-in flag to retain encrypted raw meeting audio on disk (fail-closed `false`).
    pub retain_raw_audio: bool,
}

impl Default for MeetingSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            capture_system_audio: true,
            retain_raw_audio: false,
        }
    }
}

/// Command Mode voice-rewrite settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CommandSettings {
    /// Whether Command Mode is enabled.
    pub enabled: bool,
    /// Opt-in flag permitting Accessibility context reads in Command Mode (fail-closed `false`).
    pub allow_accessibility_context: bool,
}

impl Default for CommandSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            allow_accessibility_context: false,
        }
    }
}

/// Active local model identifiers across the 3-fabric pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelSelection {
    /// Primary ANE ASR model identifier.
    pub asr_model_id: String,
    /// Streaming CTC spotter model identifier.
    pub spotter_model_id: String,
    /// Local Metal GPU cleanup LLM identifier.
    pub cleanup_model_id: String,
    /// Optional path to an FP16/BF16 LoRA adapter (`.safetensors` file or adapter directory
    /// containing `adapters.safetensors` and optional `adapter_config.json`), relative to the
    /// active Qwen3 model bundle or an absolute non-`/tmp` path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora_adapter_path: Option<PathBuf>,
}

impl Default for ModelSelection {
    fn default() -> Self {
        Self {
            asr_model_id: "parakeet-tdt-0.6b-v2".to_owned(),
            spotter_model_id: "parakeet-ctc-110m".to_owned(),
            cleanup_model_id: "qwen3-1.7b".to_owned(),
            lora_adapter_path: None,
        }
    }
}

/// Legacy floating OwO Pill HUD preferences (migrated into `[pill].enabled`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HudSettings {
    /// Keep a condensed `0 Hz / 0 mW` resting capsule visible above the Dock while idle.
    pub resting_pill_enabled: bool,
}

impl Default for HudSettings {
    fn default() -> Self {
        Self {
            resting_pill_enabled: true,
        }
    }
}

/// Automatic dictionary learning mode from observed local post-paste edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DictLearningMode {
    /// Never extract or track dictionary candidates from post-paste edits.
    Off,
    /// Record repeated correction candidates in `dict-candidates.enc` for user review (default).
    #[default]
    Suggest,
    /// Automatically promote candidates meeting `dict_promote_threshold` into `dictionary.owoc`.
    Auto,
}

/// Local-only, fail-closed (OFF by default) dogfood feedback vault settings (`[feedback]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FeedbackSettings {
    /// Master opt-in switch for recording encrypted local feedback traces (fail-closed `false`).
    pub enabled: bool,
    /// Opt-in flag to store `<= 60 s` deflate-compressed PCM16 audio alongside traces (fail-closed `false`).
    pub capture_audio: bool,
    /// Observe local post-paste Accessibility edits when feedback is enabled (`true`).
    pub watch_post_paste_edits: bool,
    /// Bounded post-paste AX sample delays in seconds (`[5, 15]` by default).
    pub edit_sample_delays_secs: Vec<u16>,
    /// Maximum age of stored feedback traces in days (`14` by default).
    pub retention_days: u16,
    /// Maximum number of stored feedback traces (`500` by default).
    pub max_traces: usize,
    /// Maximum on-disk feedback vault size in MiB (`100` by default).
    pub max_disk_mb: u32,
    /// Automatic dictionary learning mode (`off`, `suggest`, `auto`; defaults to `suggest`).
    pub dict_learning: DictLearningMode,
    /// Number of repeated corrections required before a candidate is eligible for promotion (`2`).
    pub dict_promote_threshold: u8,
    /// Additional macOS bundle identifiers excluded from feedback capture and AX edit watching.
    pub excluded_bundles: Vec<String>,
}

impl Default for FeedbackSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            capture_audio: false,
            watch_post_paste_edits: true,
            edit_sample_delays_secs: vec![5, 15],
            retention_days: DEFAULT_FEEDBACK_RETENTION_DAYS,
            max_traces: DEFAULT_FEEDBACK_MAX_TRACES,
            max_disk_mb: DEFAULT_FEEDBACK_MAX_DISK_MB,
            dict_learning: DictLearningMode::Suggest,
            dict_promote_threshold: DEFAULT_FEEDBACK_DICT_PROMOTE_THRESHOLD,
            excluded_bundles: Vec::new(),
        }
    }
}

/// Audio capture and VAD configuration (`[audio]` in `schemas/v1/speak.schema.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AudioConfig {
    /// Preferred Core Audio AUHAL input device UID or `"system-default"`.
    pub input_device: String,
    /// Internal resampled PCM rate produced via Accelerate `vDSP_desamp` (`16000` or `48000`).
    pub sample_rate_hz: u32,
    /// `earshot` VAD sensitivity tier (`0` permissive .. `3` strict).
    pub vad_aggressiveness: u8,
    /// Join macOS audio real-time workgroup via `os_workgroup_join`.
    pub realtime_workgroup: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            input_device: DEFAULT_INPUT_DEVICE.to_owned(),
            sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
            vad_aggressiveness: DEFAULT_VAD_AGGRESSIVENESS,
            realtime_workgroup: true,
        }
    }
}

/// Primary local on-device ASR model identifier (`[asr].model`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum AsrModel {
    /// Apple Neural Engine Parakeet TDT 0.6B (`"parakeet-tdt-0.6b-ane"`).
    #[default]
    #[serde(rename = "parakeet-tdt-0.6b-ane")]
    ParakeetTdt06bAne,
    /// Local MLX Whisper Large v3 Turbo (`"whisper-large-v3-turbo-mlx"`).
    #[serde(rename = "whisper-large-v3-turbo-mlx")]
    WhisperLargeV3TurboMlx,
}

impl AsrModel {
    /// Returns the canonical schema string for this ASR model.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ParakeetTdt06bAne => "parakeet-tdt-0.6b-ane",
            Self::WhisperLargeV3TurboMlx => "whisper-large-v3-turbo-mlx",
        }
    }
}

/// Low-latency streaming partial spotter model identifier (`[asr].spotter_model`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum SpotterModel {
    /// Apple Neural Engine Parakeet 110M CTC spotter (`"parakeet-110m-ctc-ane"`).
    #[default]
    #[serde(rename = "parakeet-110m-ctc-ane")]
    Parakeet110mCtcAne,
    /// Disable streaming spotter (`"none"`).
    #[serde(rename = "none")]
    None,
}

/// CoreML compute fabric preference (`[asr].compute_units`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ComputeUnits {
    /// Keep acoustic inference on CPU + Apple Neural Engine (`"cpuAndNeuralEngine"`).
    #[default]
    #[serde(rename = "cpuAndNeuralEngine")]
    CpuAndNeuralEngine,
    /// Run acoustic inference on CPU + Metal GPU (`"cpuAndGPU"`).
    #[serde(rename = "cpuAndGPU")]
    CpuAndGpu,
}

/// On-device ASR configuration (`[asr]` in `schemas/v1/speak.schema.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AsrConfig {
    /// Primary local on-device ASR model identifier.
    pub model: AsrModel,
    /// Low-latency streaming partial spotter model.
    pub spotter_model: SpotterModel,
    /// CoreML compute fabric preference.
    pub compute_units: ComputeUnits,
    /// BCP-47 language tag (`^[a-z]{2}(-[A-Z]{2})?$`) or `"auto"`.
    pub language: String,
    /// Directory holding local on-device ASR model caches.
    pub model_cache_dir: String,
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self {
            model: AsrModel::ParakeetTdt06bAne,
            spotter_model: SpotterModel::Parakeet110mCtcAne,
            compute_units: ComputeUnits::CpuAndNeuralEngine,
            language: DEFAULT_ASR_LANGUAGE.to_owned(),
            model_cache_dir: DEFAULT_MODEL_CACHE_DIR.to_owned(),
        }
    }
}

/// Local Metal GPU cleanup backend (`[cleanup].backend`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum CleanupBackendKind {
    /// MVP `llama-cpp-2` backend (`"llama-cpp-2"`).
    #[default]
    #[serde(rename = "llama-cpp-2")]
    LlamaCpp2,
    /// Pure-Rust custom MSL backend (`"owo-qwen3-metal"`).
    #[serde(rename = "owo-qwen3-metal")]
    OwoQwen3Metal,
}

/// Local Qwen3 cleanup model identifier (`[cleanup].model`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum CleanupModel {
    /// Qwen3 0.6B (`"qwen3-0.6b"`).
    #[default]
    #[serde(rename = "qwen3-0.6b")]
    Qwen3_06b,
    /// Qwen3 1.7B (`"qwen3-1.7b"`).
    #[serde(rename = "qwen3-1.7b")]
    Qwen3_17b,
}

impl CleanupModel {
    /// Returns the canonical schema string for this cleanup model.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen3_06b => "qwen3-0.6b",
            Self::Qwen3_17b => "qwen3-1.7b",
        }
    }
}

/// Local dictation cleanup configuration (`[cleanup]` in `schemas/v1/speak.schema.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CleanupConfig {
    /// Whether local Metal LLM dictation cleanup is enabled.
    pub enabled: bool,
    /// Local cleanup backend implementation.
    pub backend: CleanupBackendKind,
    /// Local Qwen3 cleanup model identifier.
    pub model: CleanupModel,
    /// Enable Prompt Lookup Decoding for low-latency speculative token acceptance.
    pub prompt_lookup_decoding: bool,
    /// Mandatory 7-layer anti-chatbot guard (schema `const: true`).
    pub anti_chatbot_guard: bool,
    /// Maximum cleaned-text to raw-ASR length ratio before failing closed (`1.0..=2.5`).
    pub max_output_ratio: f64,
}

impl Default for CleanupConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            backend: CleanupBackendKind::LlamaCpp2,
            model: CleanupModel::Qwen3_06b,
            prompt_lookup_decoding: true,
            anti_chatbot_guard: true,
            max_output_ratio: DEFAULT_MAX_OUTPUT_RATIO,
        }
    }
}

/// Floating pill screen placement (`[pill].position`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum PillPosition {
    /// Centered near the top of the active display (`"top-center"`).
    #[serde(rename = "top-center")]
    TopCenter,
    /// Centered above the Dock (`"bottom-center"`).
    #[default]
    #[serde(rename = "bottom-center")]
    BottomCenter,
    /// Positioned near the active cursor (`"cursor"`).
    #[serde(rename = "cursor")]
    Cursor,
}

/// Dictation trigger mechanism (`[pill].trigger_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum TriggerMode {
    /// Hold `Fn` (push-to-talk) or double-tap `Fn` (hands-free lock).
    #[default]
    #[serde(rename = "fn-hold-or-double-tap")]
    FnHoldOrDoubleTap,
    /// OwO Pad unwrapped Talk key (`"pad-talk-key"`).
    #[serde(rename = "pad-talk-key")]
    PadTalkKey,
    /// Custom hotkey binding (`"custom"`).
    #[serde(rename = "custom")]
    Custom,
}

/// Floating OwO Pill overlay configuration (`[pill]` in `schemas/v1/speak.schema.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PillConfig {
    /// Whether the floating pill overlay is enabled.
    pub enabled: bool,
    /// Screen placement for the floating pill.
    pub position: PillPosition,
    /// Metal waveform target refresh rate in Hz (`60` or `120`).
    pub waveform_fps: u16,
    /// Dictation trigger mode.
    pub trigger_mode: TriggerMode,
}

impl Default for PillConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            position: PillPosition::BottomCenter,
            waveform_fps: DEFAULT_WAVEFORM_FPS,
            trigger_mode: TriggerMode::FnHoldOrDoubleTap,
        }
    }
}

/// Dual-stream meeting capture and control socket configuration (`[meetings]` in `schemas/v1/speak.schema.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MeetingsConfig {
    /// Whether Meeting Mode is enabled.
    pub enabled: bool,
    /// Use macOS 15+ Core Audio Process Taps for remote call audio (`Others`).
    pub capture_others_via_process_tap: bool,
    /// Opt-in flag to retain encrypted raw meeting audio on disk (fail-closed `false`).
    pub retain_raw_audio: bool,
    /// Retention period in days for opted-in raw meeting audio (`0..=365`).
    pub audio_retention_days: u16,
    /// Opt-in flag enabling passive read-only transcript feed exposure for OwO Mux
    /// (socket binding itself is controlled by `control_socket_enabled`, default `true` per ADR-0003).
    pub emit_mux_readonly_feed: bool,
    /// Enables the `0600` `getpeereid()`-authenticated `control.sock` Service RPC socket
    /// (default `true` for headless OwO Speak per ADR-0003; set `false` to opt out).
    pub control_socket_enabled: bool,
}

impl Default for MeetingsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            capture_others_via_process_tap: true,
            retain_raw_audio: false,
            audio_retention_days: 0,
            emit_mux_readonly_feed: false,
            control_socket_enabled: true,
        }
    }
}

/// Encrypted AEAD vault coordinates (`[vault]` in `schemas/v1/speak.schema.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VaultConfig {
    /// Encrypted vault directory holding `dictionary.owoe`, `snippets.owoe`, and `transcripts/`.
    pub vault_dir: String,
    /// Mandatory envelope format identifier (`const: "owoe-v1"`).
    pub envelope_format: String,
    /// Mandatory AEAD cipher identifier (`const: "aes-256-gcm"`).
    pub cipher: String,
    /// Mandatory macOS Keychain accessibility attribute (`const: "WhenUnlockedThisDeviceOnly"`).
    pub keychain_accessibility: String,
}

impl Default for VaultConfig {
    fn default() -> Self {
        Self {
            vault_dir: DEFAULT_VAULT_DIR.to_owned(),
            envelope_format: VAULT_ENVELOPE_FORMAT.to_owned(),
            cipher: VAULT_CIPHER.to_owned(),
            keychain_accessibility: VAULT_KEYCHAIN_ACCESSIBILITY.to_owned(),
        }
    }
}

/// Automatic meeting detection mode (`[meeting_detection].mode` in `speak.local.toml`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MeetingAutoDetectMode {
    /// Automatic meeting detection disabled (default, fail-closed).
    #[default]
    Off,
    /// Prompt the user to start Meeting Mode when a meeting is detected.
    Prompt,
    /// Automatically start Meeting Mode when a meeting is detected.
    AutoRecord,
}

/// CoreAudio process-based automatic meeting detection settings (`[meeting_detection]` in `speak.local.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MeetingDetectionSettings {
    /// Automatic meeting detection mode (`off` [default], `prompt`, `auto_record`).
    pub mode: MeetingAutoDetectMode,
    /// Automatically stop an active detected meeting after `stop_grace_secs` of inactivity (`true`).
    pub auto_stop: bool,
    /// Sustained activity duration in seconds before triggering detection (`5`, `1..=60`).
    pub start_debounce_secs: u16,
    /// Inactivity grace period in seconds before auto-stopping (`20`, `5..=300`).
    pub stop_grace_secs: u16,
    /// Prompt visibility timeout in seconds before expiring (`30`, `5..=300`).
    pub prompt_timeout_secs: u16,
    /// Per-`(bundle_id, pid)` snooze duration in seconds after dismiss or manual stop (`180`, `15..=3600`).
    pub dismiss_cooldown_secs: u16,
    /// Additional macOS bundle identifiers treated as dedicated conferencing apps (`<= 64`).
    pub extra_bundle_ids: Vec<String>,
    /// macOS bundle identifiers excluded from automatic meeting detection (`<= 64`).
    pub excluded_bundle_ids: Vec<String>,
}

impl Default for MeetingDetectionSettings {
    fn default() -> Self {
        Self {
            mode: MeetingAutoDetectMode::Off,
            auto_stop: true,
            start_debounce_secs: DEFAULT_MEETING_START_DEBOUNCE_SECS,
            stop_grace_secs: DEFAULT_MEETING_STOP_GRACE_SECS,
            prompt_timeout_secs: DEFAULT_MEETING_PROMPT_TIMEOUT_SECS,
            dismiss_cooldown_secs: DEFAULT_MEETING_DISMISS_COOLDOWN_SECS,
            extra_bundle_ids: Vec::new(),
            excluded_bundle_ids: Vec::new(),
        }
    }
}

/// Non-schema local runtime overrides stored in sibling `speak.local.toml` (`0600`) when customized.
///
/// Kept outside `SpeakConfig`'s serialized TOML/JSON so `~/.config/owo/speak.toml` remains 100%
/// conformant with `.owo-spec/schemas/v1/speak.schema.json` (`additionalProperties: false`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct LocalRuntimeConfig {
    /// Local Dictation Mode fine-tuning parameters.
    pub dictation: DictationSettings,
    /// Command Mode voice-rewrite settings.
    pub command: CommandSettings,
    /// Global hotkey bindings.
    pub hotkeys: HotkeyBinding,
    /// Context-aware style presets and per-application overrides.
    pub style: StyleSettings,
    /// Opt-in, fail-closed local dogfood feedback vault settings.
    pub feedback: FeedbackSettings,
    /// Opt-in, fail-closed automatic meeting detection settings.
    pub meeting_detection: MeetingDetectionSettings,
    /// Optional path to a local LoRA adapter for Qwen3 cleanup.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora_adapter_path: Option<PathBuf>,
    /// Optional absolute directory override for the encrypted Transcript Store (never `/tmp`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transcript_store_dir: Option<PathBuf>,
}

impl LocalRuntimeConfig {
    /// Parses and validates a `LocalRuntimeConfig` from raw TOML bytes with a strict size cap.
    pub fn from_toml_bytes(raw: &[u8]) -> OwoResult<Self> {
        if raw.len() > MAX_CONFIG_BYTES {
            return Err(OwoError::ConfigTooLarge {
                actual_bytes: raw.len(),
                max_bytes: MAX_CONFIG_BYTES,
            });
        }
        let text = std::str::from_utf8(raw).map_err(|err| OwoError::ConfigParse {
            message: format!("invalid UTF-8: {err}"),
        })?;
        Self::from_toml_str(text)
    }

    /// Parses and validates a `LocalRuntimeConfig` from a TOML string with a strict size cap.
    pub fn from_toml_str(raw: &str) -> OwoResult<Self> {
        if raw.len() > MAX_CONFIG_BYTES {
            return Err(OwoError::ConfigTooLarge {
                actual_bytes: raw.len(),
                max_bytes: MAX_CONFIG_BYTES,
            });
        }
        let cfg: Self = toml::from_str(raw).map_err(|err| OwoError::ConfigParse {
            message: err.to_string(),
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all local runtime bounds, identifiers, and path overrides.
    pub fn validate(&self) -> OwoResult<()> {
        if !(MIN_PRE_ROLL_MS..=MAX_PRE_ROLL_MS).contains(&self.dictation.pre_roll_ms) {
            return Err(OwoError::ConfigValidation {
                field: "dictation.pre_roll_ms",
                reason: format!(
                    "value {} must be in {MIN_PRE_ROLL_MS}..={MAX_PRE_ROLL_MS}",
                    self.dictation.pre_roll_ms
                ),
            });
        }
        if !(MIN_VAD_PAUSE_MS..=MAX_VAD_PAUSE_MS).contains(&self.dictation.vad_pause_ms) {
            return Err(OwoError::ConfigValidation {
                field: "dictation.vad_pause_ms",
                reason: format!(
                    "value {} must be in {MIN_VAD_PAUSE_MS}..={MAX_VAD_PAUSE_MS}",
                    self.dictation.vad_pause_ms
                ),
            });
        }

        validate_config_ident(
            "hotkeys.dictation_shortcut",
            &self.hotkeys.dictation_shortcut,
            MAX_SHORTCUT_CHARS,
            false,
        )?;
        validate_config_ident(
            "hotkeys.command_shortcut",
            &self.hotkeys.command_shortcut,
            MAX_SHORTCUT_CHARS,
            false,
        )?;
        validate_config_ident(
            "hotkeys.meeting_shortcut",
            &self.hotkeys.meeting_shortcut,
            MAX_SHORTCUT_CHARS,
            false,
        )?;

        if let Some(adapter_path) = &self.lora_adapter_path {
            validate_config_path_override("lora_adapter_path", adapter_path, false)?;
        }
        if let Some(dir) = &self.transcript_store_dir {
            validate_config_path_override("transcript_store_dir", dir, true)?;
        }

        if self.style.per_app_overrides.len() > MAX_STYLE_OVERRIDES {
            return Err(OwoError::ConfigValidation {
                field: "style.per_app_overrides",
                reason: format!(
                    "override count {} exceeds maximum {MAX_STYLE_OVERRIDES}",
                    self.style.per_app_overrides.len()
                ),
            });
        }
        for bundle_id in self.style.per_app_overrides.keys() {
            validate_config_ident(
                "style.per_app_overrides",
                bundle_id,
                MAX_APP_IDENTIFIER_CHARS,
                true,
            )?;
        }

        self.validate_feedback()?;
        self.validate_meeting_detection()?;
        Ok(())
    }

    fn validate_meeting_detection(&self) -> OwoResult<()> {
        let md = &self.meeting_detection;
        if !(MIN_MEETING_START_DEBOUNCE_SECS..=MAX_MEETING_START_DEBOUNCE_SECS)
            .contains(&md.start_debounce_secs)
        {
            return Err(OwoError::ConfigValidation {
                field: "meeting_detection.start_debounce_secs",
                reason: format!(
                    "value {} must be in {MIN_MEETING_START_DEBOUNCE_SECS}..={MAX_MEETING_START_DEBOUNCE_SECS}",
                    md.start_debounce_secs
                ),
            });
        }
        if !(MIN_MEETING_STOP_GRACE_SECS..=MAX_MEETING_STOP_GRACE_SECS)
            .contains(&md.stop_grace_secs)
        {
            return Err(OwoError::ConfigValidation {
                field: "meeting_detection.stop_grace_secs",
                reason: format!(
                    "value {} must be in {MIN_MEETING_STOP_GRACE_SECS}..={MAX_MEETING_STOP_GRACE_SECS}",
                    md.stop_grace_secs
                ),
            });
        }
        if !(MIN_MEETING_PROMPT_TIMEOUT_SECS..=MAX_MEETING_PROMPT_TIMEOUT_SECS)
            .contains(&md.prompt_timeout_secs)
        {
            return Err(OwoError::ConfigValidation {
                field: "meeting_detection.prompt_timeout_secs",
                reason: format!(
                    "value {} must be in {MIN_MEETING_PROMPT_TIMEOUT_SECS}..={MAX_MEETING_PROMPT_TIMEOUT_SECS}",
                    md.prompt_timeout_secs
                ),
            });
        }
        if !(MIN_MEETING_DISMISS_COOLDOWN_SECS..=MAX_MEETING_DISMISS_COOLDOWN_SECS)
            .contains(&md.dismiss_cooldown_secs)
        {
            return Err(OwoError::ConfigValidation {
                field: "meeting_detection.dismiss_cooldown_secs",
                reason: format!(
                    "value {} must be in {MIN_MEETING_DISMISS_COOLDOWN_SECS}..={MAX_MEETING_DISMISS_COOLDOWN_SECS}",
                    md.dismiss_cooldown_secs
                ),
            });
        }
        if md.extra_bundle_ids.len() > MAX_MEETING_DETECT_BUNDLES {
            return Err(OwoError::ConfigValidation {
                field: "meeting_detection.extra_bundle_ids",
                reason: format!(
                    "bundle count {} exceeds maximum {MAX_MEETING_DETECT_BUNDLES}",
                    md.extra_bundle_ids.len()
                ),
            });
        }
        for bundle_id in &md.extra_bundle_ids {
            validate_config_ident(
                "meeting_detection.extra_bundle_ids",
                bundle_id,
                MAX_APP_IDENTIFIER_CHARS,
                true,
            )?;
        }
        if md.excluded_bundle_ids.len() > MAX_MEETING_DETECT_BUNDLES {
            return Err(OwoError::ConfigValidation {
                field: "meeting_detection.excluded_bundle_ids",
                reason: format!(
                    "bundle count {} exceeds maximum {MAX_MEETING_DETECT_BUNDLES}",
                    md.excluded_bundle_ids.len()
                ),
            });
        }
        for bundle_id in &md.excluded_bundle_ids {
            validate_config_ident(
                "meeting_detection.excluded_bundle_ids",
                bundle_id,
                MAX_APP_IDENTIFIER_CHARS,
                true,
            )?;
        }
        Ok(())
    }

    fn validate_feedback(&self) -> OwoResult<()> {
        let fb = &self.feedback;
        if !(MIN_FEEDBACK_RETENTION_DAYS..=MAX_FEEDBACK_RETENTION_DAYS).contains(&fb.retention_days)
        {
            return Err(OwoError::ConfigValidation {
                field: "feedback.retention_days",
                reason: format!(
                    "value {} must be in {MIN_FEEDBACK_RETENTION_DAYS}..={MAX_FEEDBACK_RETENTION_DAYS}",
                    fb.retention_days
                ),
            });
        }
        if !(MIN_FEEDBACK_MAX_TRACES..=MAX_FEEDBACK_MAX_TRACES).contains(&fb.max_traces) {
            return Err(OwoError::ConfigValidation {
                field: "feedback.max_traces",
                reason: format!(
                    "value {} must be in {MIN_FEEDBACK_MAX_TRACES}..={MAX_FEEDBACK_MAX_TRACES}",
                    fb.max_traces
                ),
            });
        }
        if !(MIN_FEEDBACK_MAX_DISK_MB..=MAX_FEEDBACK_MAX_DISK_MB).contains(&fb.max_disk_mb) {
            return Err(OwoError::ConfigValidation {
                field: "feedback.max_disk_mb",
                reason: format!(
                    "value {} must be in {MIN_FEEDBACK_MAX_DISK_MB}..={MAX_FEEDBACK_MAX_DISK_MB}",
                    fb.max_disk_mb
                ),
            });
        }
        if !(MIN_FEEDBACK_DICT_PROMOTE_THRESHOLD..=MAX_FEEDBACK_DICT_PROMOTE_THRESHOLD)
            .contains(&fb.dict_promote_threshold)
        {
            return Err(OwoError::ConfigValidation {
                field: "feedback.dict_promote_threshold",
                reason: format!(
                    "value {} must be in {MIN_FEEDBACK_DICT_PROMOTE_THRESHOLD}..={MAX_FEEDBACK_DICT_PROMOTE_THRESHOLD}",
                    fb.dict_promote_threshold
                ),
            });
        }
        if fb.edit_sample_delays_secs.len() > MAX_FEEDBACK_SAMPLE_DELAYS {
            return Err(OwoError::ConfigValidation {
                field: "feedback.edit_sample_delays_secs",
                reason: format!(
                    "sample delay count {} exceeds maximum {MAX_FEEDBACK_SAMPLE_DELAYS}",
                    fb.edit_sample_delays_secs.len()
                ),
            });
        }
        let mut prev_delay: Option<u16> = None;
        for &delay in &fb.edit_sample_delays_secs {
            if !(MIN_FEEDBACK_SAMPLE_DELAY_SECS..=MAX_FEEDBACK_SAMPLE_DELAY_SECS).contains(&delay) {
                return Err(OwoError::ConfigValidation {
                    field: "feedback.edit_sample_delays_secs",
                    reason: format!(
                        "delay {delay}s must be in {MIN_FEEDBACK_SAMPLE_DELAY_SECS}..={MAX_FEEDBACK_SAMPLE_DELAY_SECS}"
                    ),
                });
            }
            if prev_delay.is_some_and(|prev| delay <= prev) {
                return Err(OwoError::ConfigValidation {
                    field: "feedback.edit_sample_delays_secs",
                    reason: "sample delays must be strictly increasing".to_owned(),
                });
            }
            prev_delay = Some(delay);
        }
        if fb.excluded_bundles.len() > MAX_FEEDBACK_EXCLUDED_BUNDLES {
            return Err(OwoError::ConfigValidation {
                field: "feedback.excluded_bundles",
                reason: format!(
                    "excluded bundle count {} exceeds maximum {MAX_FEEDBACK_EXCLUDED_BUNDLES}",
                    fb.excluded_bundles.len()
                ),
            });
        }
        for bundle_id in &fb.excluded_bundles {
            validate_config_ident(
                "feedback.excluded_bundles",
                bundle_id,
                MAX_APP_IDENTIFIER_CHARS,
                true,
            )?;
        }
        Ok(())
    }
}

/// Optional virtual camera disclosure overlay settings (`[camera]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct CameraConfig {
    /// Enable publishing live disclosure state (`off` / `dictating` / `recording`) for the
    /// OwO Speak virtual camera extension (default `false`).
    pub enabled: bool,
    /// Optional upstream physical camera `uniqueID` (default `None` to auto-select the default camera).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upstream_camera_id: Option<String>,
}

impl CameraConfig {
    /// Returns `true` when all fields match their defaults (`enabled == false`, `upstream_camera_id == None`).
    #[must_use]
    pub fn is_default(&self) -> bool {
        !self.enabled && self.upstream_camera_id.is_none()
    }
}

/// Top-level user configuration loaded from `~/.config/owo/speak.toml`, aligned 1:1 with
/// `.owo-spec/schemas/v1/speak.schema.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeakConfig {
    /// Configuration schema version (`const: 1`, required).
    pub schema_version: u32,
    /// Audio capture and VAD settings (`[audio]`).
    #[serde(default)]
    pub audio: AudioConfig,
    /// On-device ASR model and compute settings (`[asr]`).
    #[serde(default)]
    pub asr: AsrConfig,
    /// Local Metal LLM dictation cleanup settings (`[cleanup]`).
    #[serde(default)]
    pub cleanup: CleanupConfig,
    /// Floating OwO Pill overlay settings (`[pill]`).
    #[serde(default)]
    pub pill: PillConfig,
    /// Dual-stream meeting capture and control socket settings (`[meetings]`).
    #[serde(default)]
    pub meetings: MeetingsConfig,
    /// Encrypted `.owoe` vault coordinates (`[vault]`).
    #[serde(default)]
    pub vault: VaultConfig,
    /// Optional virtual camera disclosure settings (`[camera]`).
    #[serde(default, skip_serializing_if = "CameraConfig::is_default")]
    pub camera: CameraConfig,
    /// Optional non-secret public technical terms (max 500 unique strings, `<= 128` chars each).
    #[serde(default)]
    pub public_glossary: Vec<String>,
    /// Local-only runtime overrides persisted in sibling `speak.local.toml` when non-default.
    #[serde(skip)]
    pub runtime: LocalRuntimeConfig,
}

impl Default for SpeakConfig {
    fn default() -> Self {
        Self {
            schema_version: SPEAK_CONFIG_SCHEMA_VERSION,
            audio: AudioConfig::default(),
            asr: AsrConfig::default(),
            cleanup: CleanupConfig::default(),
            pill: PillConfig::default(),
            meetings: MeetingsConfig::default(),
            vault: VaultConfig::default(),
            camera: CameraConfig::default(),
            public_glossary: Vec::new(),
            runtime: LocalRuntimeConfig::default(),
        }
    }
}

/// Legacy pre-v1 `speak.toml` layout supported by [`SpeakConfig::migrate_legacy_toml`].
#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct LegacySpeakConfig {
    dictation: DictationSettings,
    meeting: MeetingSettings,
    command: CommandSettings,
    hotkeys: HotkeyBinding,
    models: ModelSelection,
    style: StyleSettings,
    hud: HudSettings,
    feedback: FeedbackSettings,
    transcript_store_dir: Option<PathBuf>,
    mux_control_socket_enabled: bool,
}

impl Default for LegacySpeakConfig {
    fn default() -> Self {
        Self {
            dictation: DictationSettings::default(),
            meeting: MeetingSettings::default(),
            command: CommandSettings::default(),
            hotkeys: HotkeyBinding::default(),
            models: ModelSelection::default(),
            style: StyleSettings::default(),
            hud: HudSettings::default(),
            feedback: FeedbackSettings::default(),
            transcript_store_dir: None,
            mux_control_socket_enabled: true,
        }
    }
}

impl SpeakConfig {
    /// Parses and validates a canonical `SpeakConfig` from raw TOML bytes with a strict size cap.
    ///
    /// Fails with [`OwoError::ConfigTooLarge`] if `raw.len() > MAX_CONFIG_BYTES`,
    /// [`OwoError::ConfigParse`] on invalid UTF-8 or malformed/unknown TOML (including missing
    /// `schema_version`), or [`OwoError::ConfigValidation`] if any schema constraint is violated.
    pub fn from_toml_bytes(raw: &[u8]) -> OwoResult<Self> {
        if raw.len() > MAX_CONFIG_BYTES {
            return Err(OwoError::ConfigTooLarge {
                actual_bytes: raw.len(),
                max_bytes: MAX_CONFIG_BYTES,
            });
        }
        let text = std::str::from_utf8(raw).map_err(|err| OwoError::ConfigParse {
            message: format!("invalid UTF-8: {err}"),
        })?;
        Self::from_toml_str(text)
    }

    /// Parses and validates a canonical `SpeakConfig` from a TOML string with a strict size cap.
    ///
    /// Accepts optional top-level `mux_control_socket_enabled` alongside `schema_version = 1`
    /// and folds it into `meetings.control_socket_enabled` unless `[meetings].control_socket_enabled`
    /// is explicitly set.
    pub fn from_toml_str(raw: &str) -> OwoResult<Self> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct SpeakConfigWire {
            schema_version: u32,
            #[serde(default)]
            audio: AudioConfig,
            #[serde(default)]
            asr: AsrConfig,
            #[serde(default)]
            cleanup: CleanupConfig,
            #[serde(default)]
            pill: PillConfig,
            #[serde(default)]
            meetings: MeetingsConfig,
            #[serde(default)]
            vault: VaultConfig,
            #[serde(default)]
            camera: CameraConfig,
            #[serde(default)]
            public_glossary: Vec<String>,
            #[serde(default)]
            mux_control_socket_enabled: Option<bool>,
        }

        if raw.len() > MAX_CONFIG_BYTES {
            return Err(OwoError::ConfigTooLarge {
                actual_bytes: raw.len(),
                max_bytes: MAX_CONFIG_BYTES,
            });
        }
        let wire: SpeakConfigWire = toml::from_str(raw).map_err(|err| OwoError::ConfigParse {
            message: err.to_string(),
        })?;
        let mut meetings = wire.meetings;
        if let Some(legacy_enabled) = wire.mux_control_socket_enabled {
            let has_canonical = toml::from_str::<toml::Value>(raw)
                .ok()
                .and_then(|v| v.get("meetings")?.get("control_socket_enabled").cloned())
                .is_some();
            if !has_canonical {
                meetings.control_socket_enabled = legacy_enabled;
            }
        }
        let config = Self {
            schema_version: wire.schema_version,
            audio: wire.audio,
            asr: wire.asr,
            cleanup: wire.cleanup,
            pill: wire.pill,
            meetings,
            vault: wire.vault,
            camera: wire.camera,
            public_glossary: wire.public_glossary,
            runtime: LocalRuntimeConfig::default(),
        };
        config.validate()?;
        Ok(config)
    }

    /// Migrates a legacy pre-v1 `speak.toml` into a validated canonical [`SpeakConfig`].
    pub fn migrate_legacy_toml(raw: &str) -> OwoResult<Self> {
        if raw.len() > MAX_CONFIG_BYTES {
            return Err(OwoError::ConfigTooLarge {
                actual_bytes: raw.len(),
                max_bytes: MAX_CONFIG_BYTES,
            });
        }
        let legacy: LegacySpeakConfig =
            toml::from_str(raw).map_err(|err| OwoError::ConfigParse {
                message: err.to_string(),
            })?;
        let mut cfg = Self::default();
        cfg.meetings.enabled = legacy.meeting.enabled;
        cfg.meetings.capture_others_via_process_tap = legacy.meeting.capture_system_audio;
        cfg.meetings.retain_raw_audio = legacy.meeting.retain_raw_audio;
        cfg.meetings.control_socket_enabled = legacy.mux_control_socket_enabled;
        cfg.cleanup.enabled = legacy.dictation.enable_llm_cleanup;
        cfg.cleanup.model = match legacy.models.cleanup_model_id.as_str() {
            "qwen3-1.7b" => CleanupModel::Qwen3_17b,
            _ => CleanupModel::Qwen3_06b,
        };
        cfg.asr.model = match legacy.models.asr_model_id.as_str() {
            "whisper-large-v3-turbo-mlx" => AsrModel::WhisperLargeV3TurboMlx,
            _ => AsrModel::ParakeetTdt06bAne,
        };
        cfg.asr.spotter_model = match legacy.models.spotter_model_id.as_str() {
            "none" => SpotterModel::None,
            _ => SpotterModel::Parakeet110mCtcAne,
        };
        cfg.pill.enabled = legacy.hud.resting_pill_enabled;
        cfg.runtime = LocalRuntimeConfig {
            dictation: legacy.dictation,
            command: legacy.command,
            hotkeys: legacy.hotkeys,
            style: legacy.style,
            feedback: legacy.feedback,
            meeting_detection: MeetingDetectionSettings::default(),
            lora_adapter_path: legacy.models.lora_adapter_path,
            transcript_store_dir: legacy.transcript_store_dir,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all canonical `.owo-spec/schemas/v1/speak.schema.json` constraints and local
    /// runtime bounds on this configuration.
    pub fn validate(&self) -> OwoResult<()> {
        if self.schema_version != SPEAK_CONFIG_SCHEMA_VERSION {
            return Err(OwoError::ConfigValidation {
                field: "schema_version",
                reason: format!(
                    "expected schema_version = {SPEAK_CONFIG_SCHEMA_VERSION}, got {}",
                    self.schema_version
                ),
            });
        }

        validate_config_ident(
            "audio.input_device",
            &self.audio.input_device,
            MAX_INPUT_DEVICE_CHARS,
            false,
        )?;
        if !matches!(self.audio.sample_rate_hz, 16_000 | 48_000) {
            return Err(OwoError::ConfigValidation {
                field: "audio.sample_rate_hz",
                reason: format!("value {} must be 16000 or 48000", self.audio.sample_rate_hz),
            });
        }
        if self.audio.vad_aggressiveness > MAX_VAD_AGGRESSIVENESS {
            return Err(OwoError::ConfigValidation {
                field: "audio.vad_aggressiveness",
                reason: format!(
                    "value {} must be in 0..={MAX_VAD_AGGRESSIVENESS}",
                    self.audio.vad_aggressiveness
                ),
            });
        }

        if !is_valid_language_tag(&self.asr.language) {
            return Err(OwoError::ConfigValidation {
                field: "asr.language",
                reason: format!(
                    "language `{}` must match ^[a-z]{{2}}(-[A-Z]{{2}})?$|^auto$",
                    self.asr.language
                ),
            });
        }
        validate_config_dir_string("asr.model_cache_dir", &self.asr.model_cache_dir)?;

        if !self.cleanup.anti_chatbot_guard {
            return Err(OwoError::ConfigValidation {
                field: "cleanup.anti_chatbot_guard",
                reason: "anti_chatbot_guard is mandatory and must be true".to_owned(),
            });
        }
        if !self.cleanup.max_output_ratio.is_finite()
            || !(MIN_MAX_OUTPUT_RATIO..=MAX_MAX_OUTPUT_RATIO)
                .contains(&self.cleanup.max_output_ratio)
        {
            return Err(OwoError::ConfigValidation {
                field: "cleanup.max_output_ratio",
                reason: format!(
                    "value {} must be finite and in {MIN_MAX_OUTPUT_RATIO}..={MAX_MAX_OUTPUT_RATIO}",
                    self.cleanup.max_output_ratio
                ),
            });
        }

        if !matches!(self.pill.waveform_fps, 60 | 120) {
            return Err(OwoError::ConfigValidation {
                field: "pill.waveform_fps",
                reason: format!("value {} must be 60 or 120", self.pill.waveform_fps),
            });
        }

        if self.meetings.audio_retention_days > MAX_AUDIO_RETENTION_DAYS {
            return Err(OwoError::ConfigValidation {
                field: "meetings.audio_retention_days",
                reason: format!(
                    "value {} must be in 0..={MAX_AUDIO_RETENTION_DAYS}",
                    self.meetings.audio_retention_days
                ),
            });
        }

        validate_config_dir_string("vault.vault_dir", &self.vault.vault_dir)?;
        if self.vault.envelope_format != VAULT_ENVELOPE_FORMAT {
            return Err(OwoError::ConfigValidation {
                field: "vault.envelope_format",
                reason: format!(
                    "expected `{VAULT_ENVELOPE_FORMAT}`, got `{}`",
                    self.vault.envelope_format
                ),
            });
        }
        if self.vault.cipher != VAULT_CIPHER {
            return Err(OwoError::ConfigValidation {
                field: "vault.cipher",
                reason: format!("expected `{VAULT_CIPHER}`, got `{}`", self.vault.cipher),
            });
        }
        if self.vault.keychain_accessibility != VAULT_KEYCHAIN_ACCESSIBILITY {
            return Err(OwoError::ConfigValidation {
                field: "vault.keychain_accessibility",
                reason: format!(
                    "expected `{VAULT_KEYCHAIN_ACCESSIBILITY}`, got `{}`",
                    self.vault.keychain_accessibility
                ),
            });
        }

        if let Some(ref camera_id) = self.camera.upstream_camera_id {
            validate_config_ident(
                "camera.upstream_camera_id",
                camera_id,
                MAX_CAMERA_ID_CHARS,
                false,
            )?;
        }

        if self.public_glossary.len() > MAX_PUBLIC_GLOSSARY_ITEMS {
            return Err(OwoError::ConfigValidation {
                field: "public_glossary",
                reason: format!(
                    "glossary count {} exceeds maximum {MAX_PUBLIC_GLOSSARY_ITEMS}",
                    self.public_glossary.len()
                ),
            });
        }
        let mut seen = HashSet::with_capacity(self.public_glossary.len());
        for term in &self.public_glossary {
            validate_config_ident(
                "public_glossary",
                term,
                MAX_PUBLIC_GLOSSARY_TERM_CHARS,
                false,
            )?;
            if !seen.insert(term.as_str()) {
                return Err(OwoError::ConfigValidation {
                    field: "public_glossary",
                    reason: format!("duplicate public_glossary term `{term}`"),
                });
            }
        }

        self.runtime.validate()?;
        Ok(())
    }
}

/// Personal dictionary entry used by Phonetic RAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DictionaryEntry {
    /// Canonical spelling and casing for the term.
    pub canonical: String,
    /// Optional phonetic aliases that map to the canonical term.
    #[serde(default)]
    pub phonetic_aliases: Vec<String>,
    /// Whether matching preserves exact case sensitivity.
    #[serde(default)]
    pub case_sensitive: bool,
}

impl DictionaryEntry {
    /// Constructs and validates a new [`DictionaryEntry`].
    pub fn new(
        canonical: impl Into<String>,
        phonetic_aliases: Vec<String>,
        case_sensitive: bool,
    ) -> OwoResult<Self> {
        let entry = Self {
            canonical: canonical.into(),
            phonetic_aliases,
            case_sensitive,
        };
        entry.validate()?;
        Ok(entry)
    }

    /// Validates term bounds, alias limits, and absence of control characters.
    pub fn validate(&self) -> OwoResult<()> {
        validate_single_line_text(
            "canonical",
            &self.canonical,
            MAX_DICTIONARY_TERM_CHARS,
            false,
        )?;
        if self.phonetic_aliases.len() > MAX_DICTIONARY_ALIASES {
            return Err(OwoError::InvalidDomainValue {
                field: "phonetic_aliases",
                reason: format!(
                    "alias count {} exceeds maximum {MAX_DICTIONARY_ALIASES}",
                    self.phonetic_aliases.len()
                ),
            });
        }
        for alias in &self.phonetic_aliases {
            validate_single_line_text("phonetic_aliases", alias, MAX_DICTIONARY_TERM_CHARS, false)?;
        }
        Ok(())
    }
}

/// Sentinel Snippet definition mapping a spoken trigger to an exact replacement payload.
///
/// Redacts `payload` in `Debug` output and zeroizes `payload` on drop because personal
/// snippets commonly contain addresses, credentials, or sensitive templates.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnippetEntry {
    /// Spoken trigger phrase matched deterministically before LLM cleanup.
    pub trigger: String,
    /// Exact payload re-hydrated after LLM cleanup.
    pub payload: String,
}

impl SnippetEntry {
    /// Constructs and validates a new [`SnippetEntry`].
    pub fn new(trigger: impl Into<String>, payload: impl Into<String>) -> OwoResult<Self> {
        let entry = Self {
            trigger: trigger.into(),
            payload: payload.into(),
        };
        entry.validate()?;
        Ok(entry)
    }

    /// Validates trigger and payload lengths and rejects control characters in triggers.
    pub fn validate(&self) -> OwoResult<()> {
        validate_single_line_text("trigger", &self.trigger, MAX_SNIPPET_TRIGGER_CHARS, false)?;
        if self.payload.is_empty() {
            return Err(OwoError::InvalidDomainValue {
                field: "payload",
                reason: "payload must not be empty".to_owned(),
            });
        }
        if self.payload.chars().count() > MAX_SNIPPET_PAYLOAD_CHARS {
            return Err(OwoError::InvalidDomainValue {
                field: "payload",
                reason: format!("payload exceeds maximum length of {MAX_SNIPPET_PAYLOAD_CHARS}"),
            });
        }
        validate_multiline_safe_text("payload", &self.payload)?;
        Ok(())
    }
}

impl fmt::Debug for SnippetEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SnippetEntry")
            .field("trigger", &self.trigger)
            .field("payload", &REDACTED)
            .finish()
    }
}

impl Drop for SnippetEntry {
    fn drop(&mut self) {
        self.payload.zeroize();
    }
}

impl ZeroizeOnDrop for SnippetEntry {}

/// Speaker attribution label for a transcript segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerLabel {
    /// Local microphone stream.
    Me,
    /// Remote system or application audio stream.
    Others,
    /// Diarized numeric speaker slot.
    Speaker(u8),
}

/// Session capture mode that produced a transcript record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionMode {
    /// Short-form voice-to-text dictation.
    Dictation,
    /// Long-form dual-channel meeting transcription.
    Meeting,
}

/// Single timestamped utterance segment within a [`TranscriptRecord`].
///
/// Redacts `text` in `Debug` output and zeroizes `text` on drop so decrypted transcript
/// content never leaks into logs or freed heap memory.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranscriptSegment {
    /// Speaker label for this segment.
    pub speaker: SpeakerLabel,
    /// Segment start offset in milliseconds relative to session start.
    pub start_ms: u64,
    /// Segment end offset in milliseconds relative to session start.
    pub end_ms: u64,
    /// Monotonic host clock timestamp in nanoseconds (`CLOCK_UPTIME_RAW` / `mach_continuous_time`).
    pub host_time_ns: u64,
    /// Transcribed text content for this segment.
    pub text: String,
}

impl TranscriptSegment {
    /// Validates timestamp monotonicity (`end_ms >= start_ms`) and text control-char hygiene.
    pub fn validate(&self) -> OwoResult<()> {
        if self.end_ms < self.start_ms {
            return Err(OwoError::InvalidDomainValue {
                field: "end_ms",
                reason: format!(
                    "end_ms ({}) must be greater than or equal to start_ms ({})",
                    self.end_ms, self.start_ms
                ),
            });
        }
        validate_multiline_safe_text("text", &self.text)?;
        Ok(())
    }
}

impl fmt::Debug for TranscriptSegment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranscriptSegment")
            .field("speaker", &self.speaker)
            .field("start_ms", &self.start_ms)
            .field("end_ms", &self.end_ms)
            .field("host_time_ns", &self.host_time_ns)
            .field("text", &REDACTED)
            .finish()
    }
}

impl Drop for TranscriptSegment {
    fn drop(&mut self) {
        self.text.zeroize();
    }
}

impl ZeroizeOnDrop for TranscriptSegment {}

/// Complete local transcript record persisted in the encrypted Transcript Store.
///
/// Inherits redacted `Debug` and drop zeroization from its [`TranscriptSegment`] elements.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranscriptRecord {
    /// Stable record identifier bound into AEAD AAD.
    pub record_id: String,
    /// Session mode that generated this record.
    pub mode: SessionMode,
    /// Wall-clock creation timestamp in Unix epoch milliseconds.
    pub created_at_unix_ms: u64,
    /// Monotonic host timestamp in nanoseconds at session start.
    pub host_time_ns: u64,
    /// Ordered segments in this transcript.
    pub segments: Vec<TranscriptSegment>,
}

impl TranscriptRecord {
    /// Validates the record ID format and every contained segment.
    pub fn validate(&self) -> OwoResult<()> {
        validate_safe_slug("record_id", &self.record_id, MAX_RECORD_ID_CHARS)?;
        for segment in &self.segments {
            segment.validate()?;
        }
        Ok(())
    }
}

impl ZeroizeOnDrop for TranscriptRecord {}

/// Formatting tone profile inferred from the active frontmost application.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ToneProfile {
    /// Conversational messaging apps.
    Casual,
    /// Default clear prose for email and documents.
    #[default]
    Professional,
    /// Code editors, IDEs, and technical issue trackers.
    Technical,
    /// Notes, spreadsheets, and structured forms.
    Structured,
}

/// Frontmost macOS application context snapshot captured before dictation or rewrite.
///
/// Redacts `selected_text` and `surrounding_context` in `Debug` output and zeroizes both
/// fields on drop so scraped window text never leaks into logs or freed heap memory.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppContext {
    /// macOS bundle identifier (e.g. `com.apple.Terminal`).
    pub bundle_id: String,
    /// Human-readable application display name.
    pub app_name: String,
    /// Cleanup tone profile assigned to this application.
    pub tone: ToneProfile,
    /// Optional bounded selected text (`<= 1024` chars).
    pub selected_text: Option<String>,
    /// Optional bounded surrounding window context (`<= 1024` chars).
    pub surrounding_context: Option<String>,
    /// Whether macOS reported `IsSecureEventInputEnabled()` or `AXSecureTextField`.
    pub is_secure_field: bool,
}

impl AppContext {
    /// Constructs and validates an [`AppContext`] enforcing context length caps.
    pub fn new(
        bundle_id: impl Into<String>,
        app_name: impl Into<String>,
        tone: ToneProfile,
        selected_text: Option<String>,
        surrounding_context: Option<String>,
        is_secure_field: bool,
    ) -> OwoResult<Self> {
        let ctx = Self {
            bundle_id: bundle_id.into(),
            app_name: app_name.into(),
            tone,
            selected_text,
            surrounding_context,
            is_secure_field,
        };
        ctx.validate()?;
        Ok(ctx)
    }

    /// Validates identifier hygiene and the `<= 1024` character bounds on context fields.
    pub fn validate(&self) -> OwoResult<()> {
        // Reject leading/trailing whitespace on bundle_id so denylist checks cannot be bypassed.
        validate_single_line_text("bundle_id", &self.bundle_id, MAX_APP_IDENTIFIER_CHARS, true)?;
        validate_single_line_text("app_name", &self.app_name, MAX_APP_IDENTIFIER_CHARS, false)?;

        if let Some(selected) = &self.selected_text {
            validate_bounded_context("selected_text", selected)?;
        }
        if let Some(surrounding) = &self.surrounding_context {
            validate_bounded_context("surrounding_context", surrounding)?;
        }
        Ok(())
    }

    /// Returns `true` when the frontmost app is a known terminal emulator.
    pub fn is_terminal_app(&self) -> bool {
        TERMINAL_BUNDLE_IDS
            .iter()
            .any(|id| id.eq_ignore_ascii_case(&self.bundle_id))
    }

    /// Returns `true` when the frontmost app is a known password manager.
    pub fn is_password_manager(&self) -> bool {
        PASSWORD_MANAGER_BUNDLE_IDS
            .iter()
            .any(|id| id.eq_ignore_ascii_case(&self.bundle_id))
    }

    /// Returns `true` when the focused target is a secure field or password manager.
    pub fn is_sensitive_context(&self) -> bool {
        self.is_secure_field || self.is_password_manager()
    }

    /// Returns `true` when reading surrounding Accessibility context is permitted.
    pub fn allows_context_read(&self) -> bool {
        !self.is_sensitive_context() && !self.is_terminal_app()
    }
}

impl fmt::Debug for AppContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppContext")
            .field("bundle_id", &self.bundle_id)
            .field("app_name", &self.app_name)
            .field("tone", &self.tone)
            .field(
                "selected_text",
                &self.selected_text.as_ref().map(|_| REDACTED),
            )
            .field(
                "surrounding_context",
                &self.surrounding_context.as_ref().map(|_| REDACTED),
            )
            .field("is_secure_field", &self.is_secure_field)
            .finish()
    }
}

impl Drop for AppContext {
    fn drop(&mut self) {
        if let Some(selected) = &mut self.selected_text {
            selected.zeroize();
        }
        if let Some(surrounding) = &mut self.surrounding_context {
            surrounding.zeroize();
        }
    }
}

impl ZeroizeOnDrop for AppContext {}

/// Validates a non-empty, bounded single-line string with no control characters.
/// When `reject_edge_whitespace` is `true`, leading or trailing whitespace is also rejected.
pub(crate) fn validate_single_line_text(
    field: &'static str,
    value: &str,
    max_chars: usize,
    reject_edge_whitespace: bool,
) -> OwoResult<()> {
    if value.trim().is_empty() {
        return Err(OwoError::InvalidDomainValue {
            field,
            reason: "value must not be empty or whitespace-only".to_owned(),
        });
    }
    if reject_edge_whitespace && value.trim() != value {
        return Err(OwoError::InvalidDomainValue {
            field,
            reason: "identifier must not have leading or trailing whitespace".to_owned(),
        });
    }
    if value.chars().count() > max_chars {
        return Err(OwoError::InvalidDomainValue {
            field,
            reason: format!("value exceeds maximum length of {max_chars} characters"),
        });
    }
    if value.chars().any(char::is_control) {
        return Err(OwoError::InvalidDomainValue {
            field,
            reason: "value must not contain control characters".to_owned(),
        });
    }
    Ok(())
}

/// Validates a configuration identifier, mapping errors into [`OwoError::ConfigValidation`].
fn validate_config_ident(
    field: &'static str,
    value: &str,
    max_chars: usize,
    strict_slug: bool,
) -> OwoResult<()> {
    let check = if strict_slug {
        validate_safe_slug(field, value, max_chars)
    } else {
        validate_single_line_text(field, value, max_chars, true)
    };
    check.map_err(|err| match err {
        OwoError::InvalidDomainValue { field, reason } => {
            OwoError::ConfigValidation { field, reason }
        }
        other => other,
    })
}

/// Validates a strict filename-safe ASCII slug (`[A-Za-z0-9._-]`, no leading `.`, no `..`).
fn validate_safe_slug(field: &'static str, value: &str, max_len: usize) -> OwoResult<()> {
    if value.is_empty() || value.len() > max_len {
        return Err(OwoError::InvalidDomainValue {
            field,
            reason: format!("identifier length must be in 1..={max_len}"),
        });
    }
    if value.starts_with('.') || value.contains("..") {
        return Err(OwoError::InvalidDomainValue {
            field,
            reason: "identifier must not start with `.` or contain `..`".to_owned(),
        });
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(OwoError::InvalidDomainValue {
            field,
            reason: "identifier must contain only ASCII alphanumeric, `-`, `_`, or `.` characters"
                .to_owned(),
        });
    }
    Ok(())
}

/// Returns `true` when `lang` matches `^[a-z]{2}(-[A-Z]{2})?$|^auto$`.
fn is_valid_language_tag(lang: &str) -> bool {
    if lang == "auto" {
        return true;
    }
    let bytes = lang.as_bytes();
    match bytes.len() {
        2 => bytes[0].is_ascii_lowercase() && bytes[1].is_ascii_lowercase(),
        5 => {
            bytes[0].is_ascii_lowercase()
                && bytes[1].is_ascii_lowercase()
                && bytes[2] == b'-'
                && bytes[3].is_ascii_uppercase()
                && bytes[4].is_ascii_uppercase()
        }
        _ => false,
    }
}

/// Validates a canonical directory string (`minLength: 1`, `maxLength: 512`, no control chars,
/// no `..`, and no `/tmp` or `/var/tmp` prefix).
fn validate_config_dir_string(field: &'static str, value: &str) -> OwoResult<()> {
    let char_len = value.chars().count();
    if char_len == 0 || char_len > MAX_CONFIG_DIR_CHARS {
        return Err(OwoError::ConfigValidation {
            field,
            reason: format!("directory length {char_len} must be in 1..={MAX_CONFIG_DIR_CHARS}"),
        });
    }
    validate_config_path_override(field, Path::new(value), false)
}

/// Validates an optional filesystem path override inside `SpeakConfig`.
/// Rejects empty/whitespace paths, control chars, `..`, and `/tmp` / `/var/tmp` subtrees;
/// optionally requires an absolute path.
fn validate_config_path_override(
    field: &'static str,
    path: &Path,
    require_absolute: bool,
) -> OwoResult<()> {
    let raw = path.as_os_str().as_encoded_bytes();
    if raw.is_empty() {
        return Err(OwoError::ConfigValidation {
            field,
            reason: "path override must not be empty".to_owned(),
        });
    }
    if raw
        .iter()
        .any(|&b| b <= ASCII_CONTROL_MAX || b == ASCII_DEL)
    {
        return Err(OwoError::ConfigValidation {
            field,
            reason: "path override must not contain NUL or ASCII control bytes".to_owned(),
        });
    }
    if let Some(utf8) = path.to_str() {
        if utf8.trim().is_empty() {
            return Err(OwoError::ConfigValidation {
                field,
                reason: "path override must not be whitespace-only".to_owned(),
            });
        }
        if utf8.chars().any(char::is_control) {
            return Err(OwoError::ConfigValidation {
                field,
                reason: "path override must not contain Unicode control characters".to_owned(),
            });
        }
    }
    if require_absolute && !path.is_absolute() {
        return Err(OwoError::ConfigValidation {
            field,
            reason: "path override must be an absolute path".to_owned(),
        });
    }
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(OwoError::ConfigValidation {
            field,
            reason: "path override must not contain `..` traversal components".to_owned(),
        });
    }
    // Reject `/tmp`, `/private/tmp`, `/var/tmp`, and `/private/var/tmp` per security policy §6.
    if path.starts_with(Path::new("/tmp"))
        || path.starts_with(Path::new("/private/tmp"))
        || path.starts_with(Path::new("/var/tmp"))
        || path.starts_with(Path::new("/private/var/tmp"))
    {
        return Err(OwoError::ConfigValidation {
            field,
            reason: "path override must not point inside /tmp or /var/tmp".to_owned(),
        });
    }
    Ok(())
}

/// Rejects NUL and non-whitespace control characters (permitting `\n`, `\r`, `\t`).
fn validate_multiline_safe_text(field: &'static str, text: &str) -> OwoResult<()> {
    if text
        .chars()
        .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
    {
        return Err(OwoError::InvalidDomainValue {
            field,
            reason: "text must not contain NUL or non-whitespace control characters".to_owned(),
        });
    }
    Ok(())
}

/// Validates bounded context strings (`<= MAX_CONTEXT_CHARS` and no NUL bytes).
fn validate_bounded_context(field: &'static str, text: &str) -> OwoResult<()> {
    if text.chars().count() > MAX_CONTEXT_CHARS {
        return Err(OwoError::InvalidDomainValue {
            field,
            reason: format!("context exceeds maximum length of {MAX_CONTEXT_CHARS} characters"),
        });
    }
    if text.contains('\0') {
        return Err(OwoError::InvalidDomainValue {
            field,
            reason: "context must not contain NUL bytes".to_owned(),
        });
    }
    Ok(())
}
