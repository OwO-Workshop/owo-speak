//! Canonical domain types for OwO Speak (`GLOSSARY.md`).

use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{OwoError, OwoResult};

/// Maximum accepted byte size for `speak.toml` before parsing (64 KiB).
pub const MAX_CONFIG_BYTES: usize = 64 * 1024;
/// Maximum allowed character count for `selected_text` or `surrounding_context`.
pub const MAX_CONTEXT_CHARS: usize = 1024;
/// Maximum allowed character count for a dictionary canonical term or alias.
pub const MAX_DICTIONARY_TERM_CHARS: usize = 128;
/// Maximum number of phonetic aliases permitted per dictionary entry.
pub const MAX_DICTIONARY_ALIASES: usize = 16;
/// Maximum allowed character count for a snippet trigger phrase.
pub const MAX_SNIPPET_TRIGGER_CHARS: usize = 128;
/// Maximum allowed character count for a snippet replacement payload.
pub const MAX_SNIPPET_PAYLOAD_CHARS: usize = 4096;
/// Maximum allowed character count for a model identifier string.
pub const MAX_MODEL_ID_CHARS: usize = 128;
/// Maximum allowed character count for hotkey shortcut descriptions.
pub const MAX_SHORTCUT_CHARS: usize = 64;
/// Maximum allowed character count for transcript record identifiers.
pub const MAX_RECORD_ID_CHARS: usize = 128;
/// Maximum allowed character count for bundle identifiers and app display names.
pub const MAX_APP_IDENTIFIER_CHARS: usize = 256;
/// Minimum allowed pre-roll ring buffer duration in milliseconds.
pub const MIN_PRE_ROLL_MS: u32 = 100;
/// Maximum allowed pre-roll ring buffer duration in milliseconds.
pub const MAX_PRE_ROLL_MS: u32 = 2_000;
/// Default pre-roll ring buffer duration in milliseconds (300-500 ms window).
pub const DEFAULT_PRE_ROLL_MS: u32 = 400;
/// Minimum allowed VAD inter-clause pause threshold in milliseconds.
pub const MIN_VAD_PAUSE_MS: u32 = 100;
/// Maximum allowed VAD inter-clause pause threshold in milliseconds.
pub const MAX_VAD_PAUSE_MS: u32 = 5_000;
/// Default VAD inter-clause pause threshold in milliseconds.
pub const DEFAULT_VAD_PAUSE_MS: u32 = 300;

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
    #[default]
    RegisterEventHotKey,
    /// Explicit opt-in `CGEventTap` mode for bare modifier triggers (e.g. `Fn`).
    EventTapOptIn,
}

/// Global hotkey bindings for Dictation, Command, and Meeting modes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HotkeyBinding {
    /// Hotkey backend mode (defaults to non-Input-Monitoring `RegisterEventHotKey`).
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
            mode: HotkeyMode::RegisterEventHotKey,
            dictation_shortcut: "Cmd+Shift+Space".to_owned(),
            command_shortcut: "Cmd+Shift+K".to_owned(),
            meeting_shortcut: "Cmd+Shift+M".to_owned(),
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
}

impl Default for DictationSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            pre_roll_ms: DEFAULT_PRE_ROLL_MS,
            vad_pause_ms: DEFAULT_VAD_PAUSE_MS,
            enable_llm_cleanup: true,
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
}

impl Default for ModelSelection {
    fn default() -> Self {
        Self {
            asr_model_id: "parakeet-tdt-0.6b-v2".to_owned(),
            spotter_model_id: "parakeet-ctc-110m".to_owned(),
            cleanup_model_id: "qwen3-0.6b-q4-k-m".to_owned(),
        }
    }
}

/// Top-level user configuration loaded from `~/.config/owo/speak.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct SpeakConfig {
    /// Dictation Mode configuration.
    pub dictation: DictationSettings,
    /// Meeting Mode configuration.
    pub meeting: MeetingSettings,
    /// Command Mode configuration.
    pub command: CommandSettings,
    /// Global hotkey configuration.
    pub hotkeys: HotkeyBinding,
    /// Local ASR and cleanup LLM model IDs.
    pub models: ModelSelection,
    /// Optional override for the encrypted Transcript Store directory.
    pub transcript_store_dir: Option<PathBuf>,
    /// Opt-in flag enabling the read-only `control.sock` query socket for OwO Mux (fail-closed `false`).
    pub mux_control_socket_enabled: bool,
}

impl SpeakConfig {
    /// Parses and validates a `SpeakConfig` from raw TOML bytes with a strict size cap.
    ///
    /// Fails with [`OwoError::ConfigTooLarge`] if `raw.len() > MAX_CONFIG_BYTES`,
    /// [`OwoError::ConfigParse`] on invalid UTF-8 or malformed/unknown TOML, or
    /// [`OwoError::ConfigValidation`] if any field violates range or path invariants.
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

    /// Parses and validates a `SpeakConfig` from a TOML string with a strict size cap.
    ///
    /// Fails with [`OwoError::ConfigTooLarge`], [`OwoError::ConfigParse`], or
    /// [`OwoError::ConfigValidation`].
    pub fn from_toml_str(raw: &str) -> OwoResult<Self> {
        if raw.len() > MAX_CONFIG_BYTES {
            return Err(OwoError::ConfigTooLarge {
                actual_bytes: raw.len(),
                max_bytes: MAX_CONFIG_BYTES,
            });
        }
        let config: Self = toml::from_str(raw).map_err(|err| OwoError::ConfigParse {
            message: err.to_string(),
        })?;
        config.validate()?;
        Ok(config)
    }

    /// Validates all numeric ranges, identifier hygiene, and path overrides on this configuration.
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

        validate_config_string(
            "hotkeys.dictation_shortcut",
            &self.hotkeys.dictation_shortcut,
            MAX_SHORTCUT_CHARS,
            false,
        )?;
        validate_config_string(
            "hotkeys.command_shortcut",
            &self.hotkeys.command_shortcut,
            MAX_SHORTCUT_CHARS,
            false,
        )?;
        validate_config_string(
            "hotkeys.meeting_shortcut",
            &self.hotkeys.meeting_shortcut,
            MAX_SHORTCUT_CHARS,
            false,
        )?;

        validate_config_string(
            "models.asr_model_id",
            &self.models.asr_model_id,
            MAX_MODEL_ID_CHARS,
            true,
        )?;
        validate_config_string(
            "models.spotter_model_id",
            &self.models.spotter_model_id,
            MAX_MODEL_ID_CHARS,
            true,
        )?;
        validate_config_string(
            "models.cleanup_model_id",
            &self.models.cleanup_model_id,
            MAX_MODEL_ID_CHARS,
            true,
        )?;

        if let Some(dir) = &self.transcript_store_dir {
            validate_config_dir_override("transcript_store_dir", dir)?;
        }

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
    pub phonetic_aliases: Vec<String>,
    /// Whether matching preserves exact case sensitivity.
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
        validate_domain_single_line("canonical", &self.canonical, MAX_DICTIONARY_TERM_CHARS)?;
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
            validate_domain_single_line("phonetic_aliases", alias, MAX_DICTIONARY_TERM_CHARS)?;
        }
        Ok(())
    }
}

/// Sentinel Snippet definition mapping a spoken trigger to an exact replacement payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
        validate_domain_single_line("trigger", &self.trigger, MAX_SNIPPET_TRIGGER_CHARS)?;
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
        // Reject NUL and non-whitespace control characters in snippet payloads to block
        // ANSI/control injection while permitting multiline prose with `\n`, `\r`, `\t`.
        if self
            .payload
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
        {
            return Err(OwoError::InvalidDomainValue {
                field: "payload",
                reason: "payload must not contain NUL or non-whitespace control characters"
                    .to_owned(),
            });
        }
        Ok(())
    }
}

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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Validates timestamp monotonicity (`end_ms >= start_ms`).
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
        Ok(())
    }
}

/// Complete local transcript record persisted in the encrypted Transcript Store.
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
        validate_record_id(&self.record_id)?;
        for segment in &self.segments {
            segment.validate()?;
        }
        Ok(())
    }
}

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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
        validate_domain_single_line("bundle_id", &self.bundle_id, MAX_APP_IDENTIFIER_CHARS)?;
        validate_domain_single_line("app_name", &self.app_name, MAX_APP_IDENTIFIER_CHARS)?;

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

/// Validates a non-empty, bounded single-line domain string with no control characters.
fn validate_domain_single_line(
    field: &'static str,
    value: &str,
    max_chars: usize,
) -> OwoResult<()> {
    if value.trim().is_empty() {
        return Err(OwoError::InvalidDomainValue {
            field,
            reason: "value must not be empty or whitespace-only".to_owned(),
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

/// Validates a configuration string field, optionally banning path separators and traversal.
fn validate_config_string(
    field: &'static str,
    value: &str,
    max_chars: usize,
    reject_path_chars: bool,
) -> OwoResult<()> {
    if value.trim().is_empty() {
        return Err(OwoError::ConfigValidation {
            field,
            reason: "value must not be empty or whitespace-only".to_owned(),
        });
    }
    if value.chars().count() > max_chars {
        return Err(OwoError::ConfigValidation {
            field,
            reason: format!("value exceeds maximum length of {max_chars} characters"),
        });
    }
    if value.chars().any(char::is_control) {
        return Err(OwoError::ConfigValidation {
            field,
            reason: "value must not contain control characters".to_owned(),
        });
    }
    if reject_path_chars && (value.contains('/') || value.contains('\\') || value.contains("..")) {
        return Err(OwoError::ConfigValidation {
            field,
            reason: "identifier must not contain path separators or traversal sequences".to_owned(),
        });
    }
    Ok(())
}

/// Validates an optional directory path override inside `SpeakConfig`.
fn validate_config_dir_override(field: &'static str, path: &Path) -> OwoResult<()> {
    let raw = path.as_os_str().as_encoded_bytes();
    if raw.is_empty() {
        return Err(OwoError::ConfigValidation {
            field,
            reason: "path override must not be empty".to_owned(),
        });
    }
    if raw.iter().any(|&b| b <= 0x1F || b == 0x7F) {
        return Err(OwoError::ConfigValidation {
            field,
            reason: "path override must not contain NUL or control bytes".to_owned(),
        });
    }
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(OwoError::ConfigValidation {
            field,
            reason: "path override must not contain `..` traversal components".to_owned(),
        });
    }
    Ok(())
}

/// Validates a transcript record identifier so it is safe both for AAD binding and filenames.
fn validate_record_id(record_id: &str) -> OwoResult<()> {
    if record_id.is_empty() || record_id.len() > MAX_RECORD_ID_CHARS {
        return Err(OwoError::InvalidDomainValue {
            field: "record_id",
            reason: format!("record_id length must be in 1..={MAX_RECORD_ID_CHARS}"),
        });
    }
    if record_id.starts_with('.') || record_id.contains("..") {
        return Err(OwoError::InvalidDomainValue {
            field: "record_id",
            reason: "record_id must not start with `.` or contain `..`".to_owned(),
        });
    }
    if !record_id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(OwoError::InvalidDomainValue {
            field: "record_id",
            reason: "record_id must contain only ASCII alphanumeric, `-`, `_`, or `.` characters"
                .to_owned(),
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
