//! Command handlers for `owo-speak` CLI with injectable environment seams for headless tests.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, ErrorKind, IsTerminal, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use owo_asr::{
    AcousticSummary, AsrMetrics, AsrSegment, AsrTranscript, FixtureAsrBackend, HallucinationFilter,
    HallucinationFilterConfig, PreAsrGateDecision,
};
use owo_audio::{EnergySpectralVad, HostTimeBase, TARGET_SAMPLE_RATE_HZ, TransportType};
use owo_core::{
    AppContext, CleanupProvider, DictionaryEntry, KeyProvider, KeychainKeyProvider,
    LocalRuntimeConfig, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE, SnippetEntry, SpeakConfig,
    ToneProfile, atomic_write_private, disable_core_dumps, ensure_private_dir,
    read_bounded_private,
};
use owo_core_xpc::{
    CoreEngine, CoreRequest, CoreResponse, CoreTransport, InProcessCoreTransport,
    LiveCleanupBackend, open_live_cleanup_backend, resolve_live_cleanup_backend,
};
use owo_dictation::{
    DictationPipeline, DictationResult, ExecutionPath, FixedClock, PhoneticEntry, PhoneticIndex,
    PipelineConfig, PreparedTurn, ProfileSignals, RandomSource, STATIC_SYSTEM_PROMPT,
    SnippetEngine,
};
use owo_eval::runner::{
    EvalReport, EvalRunMode, EvalThresholds, GateCheckResult, evaluate_with_mode,
    load_baseline_json,
};
use owo_eval::safety::SafetyConfig;
use owo_eval::schema::{
    EvalCase, EvalMode, PredictionRecord, SafetyClass, StageLatenciesUs, load_dataset_jsonl,
};
use owo_llm::{CleanupBackend, CleanupRequest, DeterministicCleanupBackend};
use owo_macos::{
    AccessibilityStatus, CAMERA_STATE_ENV_VAR, FnConflictStatus, PasteboardBackend,
    RealPasteboardBackend, TransientMarkers, TriggerKey, accessibility_status, check_fn_conflict,
    resolve_camera_state_path,
};
use owo_meeting::{
    FixtureAudioChunk, FixtureMicSource, FixtureTapSource, MeetingConfig, MeetingSession, TapMode,
};
use owo_store::{
    ControlCommandInvokeHandler, ControlErrorBody, ControlPipeRpcRequest, ControlResponse,
    ControlSocketHandle, ControlSocketServer, FeedbackStore, LiveSnapshotProvider,
    MAX_CONTROL_REQUEST_BYTES, RpcResponseSink, ServiceRpcHandler, ServiceRpcRequest,
    ServiceRpcResponse, StoredTranscript, TranscriptStore, default_app_support_dir,
    default_config_dir, default_control_socket_path, default_transcript_store_dir,
    default_vault_dir, load_dictionary, load_snippets, render_transcript_markdown,
    save_dictionary_encrypted, save_snippets_encrypted, validate_non_tmp_dir,
    validate_transcript_id,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use crate::abilities::{DispatchContext, default_approvals_dir, dispatch_speak_command};
use crate::cli::{
    CliCommand, EvalBackendChoice, EvalSuiteFilter, ExportFormat, KeychainPurgeTarget,
};
use crate::error::{AppError, AppResult};
use crate::mcp::{MAX_TRANSCRIPT_WINDOW_BYTES, load_speak_mcp_policy};
use crate::owod_client::{CommandInvokeHandler, OwodClientConfig, OwodClientHandle};
use crate::ui_host::resolve_trigger_with_override;
use crate::wav::read_wav_mono_f32;

/// Narrow clipboard seam so `transcripts copy` can be verified headlessly without mutating
mod dictation_io;
mod doctor;
mod eval;
#[cfg(test)]
mod tests;

use dictation_io::*;
use doctor::*;

pub use dictation_io::{add_dictionary_entry, remove_dictionary_entry};
pub use doctor::build_doctor_report;
pub use eval::{
    LiveEvalOutcome, execute_live_eval, execute_live_eval_detailed, execute_live_eval_with_options,
    run_eval,
};
pub(crate) use eval::{evaluate_single_case, open_eval_cleanup_backend};

/// the developer's macOS pasteboard.
pub trait ClipboardCopier {
    /// Copies `text` to the clipboard using transient/concealed markers.
    fn copy_text(&self, text: &str) -> AppResult<()>;
}

impl<C: ClipboardCopier + ?Sized> ClipboardCopier for &C {
    fn copy_text(&self, text: &str) -> AppResult<()> {
        (**self).copy_text(text)
    }
}

/// Production macOS clipboard copier backed by `owo_macos::RealPasteboardBackend`.
#[derive(Debug, Default)]
pub struct MacOsClipboardCopier;

impl ClipboardCopier for MacOsClipboardCopier {
    /// Writes `text` to the general pasteboard with the default transient markers.
    ///
    /// Fails when the pasteboard write fails.
    fn copy_text(&self, text: &str) -> AppResult<()> {
        let mut pb = RealPasteboardBackend;
        let _ = pb.write_transient_string(text, TransientMarkers::default())?;
        Ok(())
    }
}

/// Configurable filesystem paths for an `owo-speak` CLI invocation.
#[derive(Debug, Clone)]
pub struct AppPaths {
    /// Encrypted transcript store directory (`~/Library/Application Support/owo/speak/vault/transcripts`).
    pub store_dir: PathBuf,
    /// Encrypted vault directory holding `dictionary.owoe` and `snippets.owoe`
    /// (`~/Library/Application Support/owo/speak/vault`).
    pub vocab_dir: PathBuf,
    /// Main non-secret `speak.toml` configuration path (`~/.config/owo/speak.toml`).
    pub config_path: PathBuf,
    /// Local `control.sock` path (`~/Library/Application Support/owo/speak/control.sock`; default-ON per ADR-0003, opt-out via `[meetings] control_socket_enabled = false`).
    pub control_socket_path: PathBuf,
    /// Application support root directory (`~/Library/Application Support/owo/speak`).
    pub app_support_dir: PathBuf,
    /// Sandbox-readable models dir inside the `owo-core.xpc` container (`owo-fetch` default).
    pub models_dir: PathBuf,
}

impl AppPaths {
    /// Resolves canonical macOS OwO Speak paths from `$HOME`.
    ///
    /// `models_dir` honours `OWO_SPEAK_MODELS_DIR`. Fails when `$HOME` is unset for the store
    /// paths, or when both `$HOME` and `OWO_SPEAK_MODELS_DIR` are unset for the models dir.
    pub fn from_default_env() -> AppResult<Self> {
        let app_support_dir = default_app_support_dir()?;
        let store_dir = default_transcript_store_dir()?;
        let vocab_dir = default_vault_dir()?;
        let config_path = default_config_dir()?.join("speak.toml");
        let control_socket_path = default_control_socket_path()?;
        let models_dir = owo_core_xpc::default_models_dir().ok_or_else(|| AppError::Config {
            context: "models dir",
            message: "HOME and OWO_SPEAK_MODELS_DIR are both unset".to_owned(),
        })?;
        Ok(Self {
            store_dir,
            vocab_dir,
            config_path,
            control_socket_path,
            app_support_dir,
            models_dir,
        })
    }

    /// Resolves the isolated encrypted feedback vault directory (`.../owo/speak/feedback`).
    #[must_use]
    pub fn feedback_dir(&self) -> PathBuf {
        self.app_support_dir.join("feedback")
    }

    /// Resolves the camera disclosure state JSON path, honoring `OWO_SPEAK_CAMERA_STATE_PATH`
    /// when set and non-empty, otherwise `<app_support_dir>/camera-state.json`.
    #[must_use]
    pub fn camera_state_path(&self) -> PathBuf {
        resolve_camera_state_path(
            &self.app_support_dir,
            std::env::var_os(CAMERA_STATE_ENV_VAR).as_deref(),
        )
    }

    /// Resolves the parent directory containing `speak.toml` (`~/.config/owo`).
    #[must_use]
    pub fn config_dir(&self) -> PathBuf {
        self.config_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    }
}

/// Injectable execution environment for `owo-speak` CLI subcommands.
pub struct AppEnv<K: KeyProvider, C: ClipboardCopier> {
    /// Resolved application paths.
    pub paths: AppPaths,
    /// AEAD master key provider for transcripts & vocab (`KeychainKeyProvider::default_speak()` in production).
    pub key_provider: K,
    /// Isolated AEAD master key provider for the opt-in feedback vault (`KeychainKeyProvider::default_feedback()` in production).
    pub feedback_key_provider: K,
    /// Clipboard copier for `transcripts copy`.
    pub clipboard: C,
    /// Optional pre-seeded fixture ASR backend for deterministic headless WAV / dogfood-audio tests.
    pub fixture_asr: Option<FixtureAsrBackend>,
}

impl AppEnv<KeychainKeyProvider, MacOsClipboardCopier> {
    /// Constructs the production environment using macOS Data Protection Keychain and AppKit pasteboard.
    pub fn production() -> AppResult<Self> {
        Ok(Self {
            paths: AppPaths::from_default_env()?,
            key_provider: KeychainKeyProvider::default_speak(),
            feedback_key_provider: KeychainKeyProvider::default_feedback(),
            clipboard: MacOsClipboardCopier,
            fixture_asr: None,
        })
    }
}

/// Single diagnostic check emitted by `owo-speak doctor`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorCheck {
    /// Check identifier.
    pub name: String,
    /// Status (`ok`, `warn`, `fail`, `info`).
    pub status: String,
    /// Concise human-readable detail.
    pub detail: String,
}

/// Structured active backend summary emitted by `owo-speak doctor --json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorBackendStatus {
    /// Active local ASR flavor (`"coreml-parakeet-ane"` or `"apple-on-device-speech"`).
    pub asr: String,
    /// Optional explicit reason why CoreML ANE Parakeet was not selected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asr_fallback_reason: Option<String>,
    /// Active local cleanup backend (`"qwen3-metal"` or `"deterministic"`).
    pub cleanup: String,
    /// Optional explicit reason why local Metal Qwen3 cleanup was not selected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleanup_fallback_reason: Option<String>,
    /// Active LoRA adapter path attached to `qwen3-metal`, if configured and loaded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora_adapter: Option<String>,
}

/// Structured output emitted by `owo-speak doctor`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorReport {
    /// Overall pass flag (no `fail` checks).
    pub healthy: bool,
    /// Active local ASR & cleanup backend summary with explicit fallback reasons.
    pub backends: DoctorBackendStatus,
    /// Ordered list of diagnostic checks.
    pub checks: Vec<DoctorCheck>,
}

/// `active-meeting.json` (`0600`): the live CLI meeting `meeting start` opened and
/// `meeting stop` closes. At most one exists at a time.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ActiveMeetingMarker {
    /// Transcript id the meeting will be stored under; `meeting stop <id>` must match it.
    record_id: String,
    /// Optional user-supplied meeting title.
    title: Option<String>,
    /// Wall-clock start time, Unix milliseconds.
    started_at_unix_ms: u64,
    /// Bundle ids for a per-app tap; empty means a global tap that excludes OwO Speak.
    per_app_bundle_ids: Vec<String>,
}

/// Dispatches any parsed [`CliCommand`] and returns stdout text to display to the user.
pub fn dispatch_command<K, C>(cmd: CliCommand, env: &mut AppEnv<K, C>) -> AppResult<String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    match cmd {
        CliCommand::Help => Ok(crate::cli::CLI_HELP.to_owned()),
        CliCommand::Version => Ok(format!("owo-speak {}\n", env!("CARGO_PKG_VERSION"))),
        CliCommand::Dictate {
            input_wav,
            fixture_text,
            record_id,
            no_save,
            daemon,
        } => run_dictate(env, input_wav, fixture_text, record_id, no_save, daemon),
        CliCommand::MeetingStart {
            per_app_bundle_ids,
            title,
            record_id,
            ch0_wav,
            ch1_wav,
        } => run_meeting_start(env, per_app_bundle_ids, title, record_id, ch0_wav, ch1_wav),
        CliCommand::MeetingStop { record_id } => run_meeting_stop(env, record_id),
        CliCommand::TranscriptsList { offset, limit } => run_transcripts_list(env, offset, limit),
        CliCommand::TranscriptsShow { id } => run_transcripts_show(env, &id),
        CliCommand::TranscriptsCopy { id } => run_transcripts_copy(env, &id),
        CliCommand::TranscriptsExport {
            id,
            format,
            out_path,
        } => run_transcripts_export(env, &id, format, out_path),
        CliCommand::SnippetsList => run_snippets_list(env),
        CliCommand::SnippetsAdd { trigger, expansion } => {
            run_snippets_add(env, &trigger, &expansion)
        }
        CliCommand::DictionaryList => run_dictionary_list(env),
        CliCommand::DictionaryAdd {
            term,
            aliases,
            case_sensitive,
        } => run_dictionary_add(env, &term, aliases, case_sensitive),
        CliCommand::DictionaryRemove { term } => run_dictionary_remove(env, &term),
        CliCommand::Eval {
            suite,
            dataset,
            backend,
            baseline,
            compare_last,
            record_history,
            json,
        } => crate::feedback_cli::run_eval_in_env(
            env,
            suite,
            dataset.as_deref(),
            backend,
            baseline.as_deref(),
            compare_last,
            record_history,
            json,
        ),
        CliCommand::Feedback(fb_cmd) => crate::feedback_cli::dispatch_feedback_command(fb_cmd, env),
        CliCommand::Doctor { bundle_path, json } => {
            let report = build_doctor_report(env, bundle_path.as_deref(), None)?;
            if json {
                let text =
                    serde_json::to_string_pretty(&report).map_err(|err| AppError::Config {
                        context: "doctor report json",
                        message: err.to_string(),
                    })?;
                Ok(format!("{text}\n"))
            } else {
                Ok(render_doctor_text(&report))
            }
        }
        CliCommand::Models { subcommand } => Ok(render_models_guidance(subcommand.as_deref())),
        CliCommand::ControlSocketServe => run_control_socket_serve(env),
        CliCommand::UiExport { out_path, theme } => run_ui_export(env, out_path, theme.as_deref()),
        CliCommand::InternalKeychainPurge { target, yes } => {
            run_internal_keychain_purge(env, target, yes)
        }
    }
}

fn run_internal_keychain_purge<K: KeyProvider, C: ClipboardCopier>(
    env: &AppEnv<K, C>,
    target: KeychainPurgeTarget,
    yes: bool,
) -> AppResult<String> {
    if !yes {
        return Err(AppError::CliUsage {
            message: "refusing to delete Keychain key without `--yes`".to_owned(),
        });
    }
    match target {
        KeychainPurgeTarget::Transcript => {
            env.key_provider.delete_key()?;
            Ok("Deleted transcript vault keychain entry.\n".to_owned())
        }
        KeychainPurgeTarget::Feedback => {
            env.feedback_key_provider.delete_key()?;
            Ok("Deleted feedback vault keychain entry.\n".to_owned())
        }
    }
}

/// Sibling filename for non-schema local runtime overrides alongside `speak.toml`.
pub const LOCAL_RUNTIME_CONFIG_FILE: &str = "speak.local.toml";

/// Atomically writes `~/.config/owo/speak.toml` (`0700` dir, `0600` file) after validation,
/// and persists non-default local runtime overrides in sibling `speak.local.toml` (`0600`).
pub fn save_speak_config(config_path: &Path, config: &SpeakConfig) -> AppResult<PathBuf> {
    config.validate()?;
    let parent = config_path.parent().ok_or_else(|| AppError::Config {
        context: "speak.toml",
        message: format!("invalid config path `{}`", config_path.display()),
    })?;
    let file_name = config_path.file_name().ok_or_else(|| AppError::Config {
        context: "speak.toml",
        message: format!("config path `{}` missing filename", config_path.display()),
    })?;
    validate_non_tmp_dir(parent)?;
    let canonical_parent = ensure_private_dir(parent)?;

    let local_path = canonical_parent.join(LOCAL_RUNTIME_CONFIG_FILE);
    let local_meta = match fs::symlink_metadata(&local_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(AppError::Core(owo_core::OwoError::SymlinkRejected {
                    path: local_path,
                }));
            }
            Some(meta)
        }
        Err(err) if err.kind() == ErrorKind::NotFound => None,
        Err(source) => {
            return Err(AppError::Io {
                context: "inspect speak.local.toml",
                source,
            });
        }
    };

    let serialized =
        Zeroizing::new(
            toml::to_string_pretty(config).map_err(|err| AppError::Config {
                context: "speak.toml",
                message: err.to_string(),
            })?,
        );
    let written = atomic_write_private(
        &canonical_parent,
        Path::new(file_name),
        serialized.as_bytes(),
    )?;
    if config.runtime != LocalRuntimeConfig::default() {
        let local_serialized =
            Zeroizing::new(toml::to_string_pretty(&config.runtime).map_err(|err| {
                AppError::Config {
                    context: LOCAL_RUNTIME_CONFIG_FILE,
                    message: err.to_string(),
                }
            })?);
        let _ = atomic_write_private(
            &canonical_parent,
            Path::new(LOCAL_RUNTIME_CONFIG_FILE),
            local_serialized.as_bytes(),
        )?;
    } else if local_meta.is_some() {
        match fs::remove_file(&local_path) {
            Ok(()) => {}
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(source) => {
                return Err(AppError::Io {
                    context: "remove default speak.local.toml",
                    source,
                });
            }
        }
    }
    Ok(written)
}

/// `owo-speak ui-export`: renders the zero-network WebView HTML for the current state.
///
/// With no `out_path` the HTML is returned for stdout. With one, it is written atomically as a
/// `0600` file in a `0700` parent and a one-line receipt is returned. Fails on a path with no
/// parent or filename, a parent under a temp dir, or a snapshot or write error.
fn run_ui_export<K, C>(
    env: &AppEnv<K, C>,
    out_path: Option<PathBuf>,
    theme: Option<&str>,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let html = crate::ui_export::render_ui_export_html(env, theme)?;
    match out_path {
        None => Ok(html),
        Some(dest_file) => {
            let parent = dest_file.parent().ok_or_else(|| AppError::CliUsage {
                message: format!("invalid ui-export path `{}`", dest_file.display()),
            })?;
            let filename = dest_file.file_name().ok_or_else(|| AppError::CliUsage {
                message: format!(
                    "ui-export path `{}` must include a filename",
                    dest_file.display()
                ),
            })?;
            validate_non_tmp_dir(parent)?;
            let canonical_dir = ensure_private_dir(parent)?;
            let written =
                atomic_write_private(&canonical_dir, Path::new(filename), html.as_bytes())?;
            Ok(format!(
                "Exported zero-network OwO Speak WebView to {} (0600)\n",
                written.display()
            ))
        }
    }
}

/// Maximum concurrent in-flight Service RPC requests bridged over the `owo-ui` stdout/stdin pipe.
const MAX_PENDING_PIPE_RPCS: usize = 32;
/// Maximum wait for `owo-ui` to answer a bridged Service RPC (strictly under the 2 s socket timeout).
const PIPE_RPC_TIMEOUT: Duration = Duration::from_millis(1_500);

/// Internal state of [`PipeRpcBridge`] protected by a single mutex so shutdown cannot race with `call()`.
struct PipeRpcState {
    closed: bool,
    pending: HashMap<u64, mpsc::SyncSender<ControlResponse<ServiceRpcResponse>>>,
}

/// Bidirectional JSONL RPC bridge between `owo-speak control-socket serve` and its parent `owo-ui`.
struct PipeRpcBridge {
    next_id: AtomicU64,
    state: Mutex<PipeRpcState>,
}

/// RAII guard cancelling all pending [`PipeRpcBridge`] waiters on any exit path.
struct CancelBridgeOnDrop(Arc<PipeRpcBridge>);

impl Drop for CancelBridgeOnDrop {
    fn drop(&mut self) {
        self.0.cancel_all();
    }
}

impl PipeRpcBridge {
    fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            state: Mutex::new(PipeRpcState {
                closed: false,
                pending: HashMap::new(),
            }),
        }
    }

    /// Sends `request` over stdout as one JSONL [`ControlPipeRpcRequest`] and awaits the matching
    /// [`ControlPipeMessage::RpcResponse`] delivered via [`Self::complete`].
    fn call(&self, request: ServiceRpcRequest) -> Result<ServiceRpcResponse, ControlErrorBody> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::sync_channel(1);
        {
            let mut state = self.state.lock().map_err(|_| ControlErrorBody {
                code: "internal_error".to_owned(),
                message: "control socket RPC bridge lock poisoned".to_owned(),
            })?;
            if state.closed {
                return Err(ControlErrorBody {
                    code: "service_unavailable".to_owned(),
                    message: "OwO Speak desktop runtime is shutting down".to_owned(),
                });
            }
            if state.pending.len() >= MAX_PENDING_PIPE_RPCS {
                return Err(ControlErrorBody {
                    code: "busy".to_owned(),
                    message: format!(
                        "too many concurrent control.sock RPC requests (max {MAX_PENDING_PIPE_RPCS})"
                    ),
                });
            }
            state.pending.insert(id, tx);
        }

        let frame = ControlPipeRpcRequest { id, request };
        let encoded = match serde_json::to_string(&frame) {
            Ok(line) => line,
            Err(err) => {
                self.remove_pending(id);
                return Err(ControlErrorBody {
                    code: "internal_error".to_owned(),
                    message: format!("failed to encode Service RPC pipe frame: {err}"),
                });
            }
        };

        let write_result = {
            let mut stdout = std::io::stdout().lock();
            stdout
                .write_all(encoded.as_bytes())
                .and_then(|()| stdout.write_all(b"\n"))
                .and_then(|()| stdout.flush())
        };
        if let Err(err) = write_result {
            self.remove_pending(id);
            return Err(ControlErrorBody {
                code: "service_unavailable".to_owned(),
                message: format!(
                    "failed to forward Service RPC to OwO Speak desktop runtime: {err}"
                ),
            });
        }

        match rx.recv_timeout(PIPE_RPC_TIMEOUT) {
            Ok(ControlResponse::Ok { data, .. }) => Ok(data),
            Ok(ControlResponse::Err { error, .. }) => Err(error),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                self.remove_pending(id);
                Err(ControlErrorBody {
                    code: "timeout".to_owned(),
                    message: "OwO Speak desktop runtime did not answer Service RPC in time"
                        .to_owned(),
                })
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(ControlErrorBody {
                code: "service_unavailable".to_owned(),
                message: "OwO Speak desktop runtime disconnected before answering Service RPC"
                    .to_owned(),
            }),
        }
    }

    /// Delivers a response received on stdin to the waiting socket handler thread.
    fn complete(&self, id: u64, response: ControlResponse<ServiceRpcResponse>) {
        if let Ok(mut state) = self.state.lock()
            && let Some(tx) = state.pending.remove(&id)
        {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "caller may have already timed out and dropped its receiver"
            )]
            let _ = tx.try_send(response);
        }
    }

    /// Writes a one-way `owod.status` notification (`id: 0`, no reply expected) over stdout so
    /// `owo-ui` suspends standalone `mtime` polling while `owod.sock` is connected.
    fn notify_owod_connection(&self, connected: bool) {
        if let Ok(state) = self.state.lock()
            && state.closed
        {
            return;
        }
        let frame = ControlPipeRpcRequest {
            id: 0,
            request: ServiceRpcRequest::OwodStatus { connected },
        };
        let Ok(encoded) = serde_json::to_string(&frame) else {
            return;
        };
        let mut stdout = std::io::stdout().lock();
        if let Err(err) = stdout
            .write_all(encoded.as_bytes())
            .and_then(|()| stdout.write_all(b"\n"))
            .and_then(|()| stdout.flush())
        {
            eprintln!("owo-speak: failed to notify owo-ui of owod connection state: {err}");
        }
    }

    /// Marks the bridge closed and drops all pending waiters so shutdown never stalls.
    fn cancel_all(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.closed = true;
            state.pending.clear();
        }
    }

    fn remove_pending(&self, id: u64) {
        if let Ok(mut state) = self.state.lock() {
            state.pending.remove(&id);
        }
    }
}

/// `owo-speak control-socket serve`: runs `control.sock` (with the feedback vault and, when
/// piped from `owo-ui`, the bidirectional Service RPC bridge) until stdin EOF.
///
/// Returns a notice without binding anything when `speak.toml` leaves the socket disabled.
/// Lines over `MAX_CONTROL_REQUEST_BYTES` or not UTF-8 are dropped whole; a malformed line is
/// reported on stderr and skipped. Fails on a config, bind or stdin read error.
fn run_control_socket_serve<K, C>(env: &AppEnv<K, C>) -> AppResult<String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let config = load_speak_config(&env.paths.config_path)?;
    let (bridge, rpc_handler, rpc_sink) = if std::io::stdout().is_terminal() {
        (None, None, None)
    } else {
        let bridge = Arc::new(PipeRpcBridge::new());
        let call_bridge = Arc::clone(&bridge);
        let handler: ServiceRpcHandler = Arc::new(move |req| call_bridge.call(req));
        let sink_bridge = Arc::clone(&bridge);
        let sink: RpcResponseSink = Arc::new(move |id, resp| sink_bridge.complete(id, resp));
        (Some(bridge), Some(handler), Some(sink))
    };

    let owod_rpc = rpc_handler.clone();
    let live_snapshot_cell: Arc<OnceLock<LiveSnapshotProvider>> = Arc::new(OnceLock::new());
    let dispatch_with_env = {
        let paths = env.paths.clone();
        let kp = env.key_provider.clone();
        let fb_kp = env.feedback_key_provider.clone();
        let rpc = rpc_handler.clone();
        let live_snapshot_cell = Arc::clone(&live_snapshot_cell);
        Arc::new(
            move |command: &str,
                  arguments: &serde_json::Map<String, serde_json::Value>,
                  approval_token: Option<&str>,
                  live_state: &owo_store::ControlLiveState,
                  enforce_local_policy: bool| {
                let local_env = AppEnv {
                    paths: paths.clone(),
                    key_provider: kp.clone(),
                    feedback_key_provider: fb_kp.clone(),
                    clipboard: MacOsClipboardCopier,
                    fixture_asr: None,
                };
                let theme_paths = owo_macos::ThemePaths::default_paths();
                let local_policy = enforce_local_policy
                    .then(|| load_speak_mcp_policy(&paths.config_dir(), None, None));
                let approvals_dir = enforce_local_policy.then(default_approvals_dir).flatten();
                let max_window = local_policy
                    .as_ref()
                    .map_or(MAX_TRANSCRIPT_WINDOW_BYTES, |p| p.max_window_bytes);
                let ctx = DispatchContext {
                    rpc_handler: rpc.as_ref(),
                    live_state: Some(live_state),
                    live_snapshot: live_snapshot_cell.get(),
                    theme_paths: theme_paths.as_ref(),
                    policy: local_policy.as_ref(),
                    approvals_dir: approvals_dir.as_deref(),
                    max_window_bytes: max_window,
                    now_unix_secs: None,
                };
                dispatch_speak_command(command, arguments, approval_token, &local_env, &ctx)
            },
        )
    };
    let standalone_cmd_handler: ControlCommandInvokeHandler = {
        let dispatch = Arc::clone(&dispatch_with_env);
        Arc::new(move |command, arguments, approval_token, live_state| {
            dispatch(command, arguments, approval_token, live_state, true).map_err(|err| {
                ControlErrorBody {
                    code: err.code.as_str().to_owned(),
                    message: err.message,
                }
            })
        })
    };
    let owod_cmd_handler: CommandInvokeHandler = {
        let dispatch = Arc::clone(&dispatch_with_env);
        Arc::new(move |params, live_state| {
            dispatch(
                &params.command,
                &params.arguments,
                params.approval_token.as_deref(),
                live_state,
                false,
            )
        })
    };
    let Some(handle) = start_control_socket_with_feedback_and_rpc(
        &env.paths,
        &config,
        env.key_provider.clone(),
        env.feedback_key_provider.clone(),
        rpc_handler,
        Some(standalone_cmd_handler),
        rpc_sink,
    )?
    else {
        return Ok(
            "control.sock disabled in speak.toml (set [meetings] control_socket_enabled = true to enable)\n"
                .to_owned(),
        );
    };
    if live_snapshot_cell
        .set(handle.live_snapshot_provider())
        .is_err()
    {
        eprintln!("owo-speak: live_snapshot_cell already initialized");
    }
    let owod_connection_sink = bridge.as_ref().map(|b| {
        let notify_bridge = Arc::clone(b);
        let sink: crate::owod_client::OwodConnectionSink =
            Arc::new(move |connected| notify_bridge.notify_owod_connection(connected));
        sink
    });
    let owod_client = match OwodClientHandle::start(OwodClientConfig {
        direct_socket_path: Some(handle.socket_path().to_path_buf()),
        rpc_handler: owod_rpc,
        command_handler: Some(owod_cmd_handler),
        connection_sink: owod_connection_sink,
        ..OwodClientConfig::default()
    }) {
        Ok(client) => Some(client),
        Err(err) => {
            eprintln!("owo-speak: owod.sock client disabled (standalone mode active): {err}");
            None
        }
    };
    let _cancel_bridge = bridge.map(CancelBridgeOnDrop);

    // Stdin is `owo-ui`'s pipe: EOF ends the session, and dropping `handle` unlinks the socket.
    let mut reader = BufReader::new(std::io::stdin());
    let mut line_buf = Vec::new();
    let max_line_bytes = MAX_CONTROL_REQUEST_BYTES.saturating_add(2);
    loop {
        line_buf.clear();
        let read_res = reader
            .by_ref()
            .take(max_line_bytes as u64)
            .read_until(b'\n', &mut line_buf);
        match read_res {
            Ok(0) => break,
            Ok(_) => {
                if line_buf.len() <= MAX_CONTROL_REQUEST_BYTES
                    && let Ok(text) = std::str::from_utf8(&line_buf)
                {
                    match ControlSocketHandle::parse_pipe_line(text) {
                        Ok(Some(msg)) => {
                            handle.apply_pipe_message(&msg);
                            if let Some(client) = owod_client.as_ref() {
                                client.on_pipe_message(&msg);
                            }
                        }
                        Ok(None) => {}
                        Err(err) => {
                            eprintln!("owo-speak: control.sock live-state line dropped: {err}");
                        }
                    }
                } else {
                    // Skip the rest of an oversized line so the next read starts on a new line.
                    while line_buf.last() != Some(&b'\n') {
                        line_buf.clear();
                        match reader.by_ref().take(4096).read_until(b'\n', &mut line_buf) {
                            Ok(0) | Err(_) => break,
                            Ok(_) => {}
                        }
                    }
                }
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(source) => {
                return Err(AppError::Io {
                    context: "read control.sock live-state pipe",
                    source,
                });
            }
        }
    }
    drop(_cancel_bridge);
    drop(owod_client);
    drop(handle);
    Ok(String::new())
}

/// Loads `~/.config/owo/speak.toml` (canonical `schemas/v1/speak.schema.json`) if present,
/// plus optional sibling `speak.local.toml` runtime overrides, otherwise returns defaults
/// (`meetings.control_socket_enabled = true` for headless OwO Speak per ADR-0003).
///
/// If an existing pre-v1 `speak.toml` (missing `schema_version`) is encountered, migrates it
/// in-memory via [`SpeakConfig::migrate_legacy_toml`] with a deprecation notice on stderr.
pub fn load_speak_config(config_path: &Path) -> AppResult<SpeakConfig> {
    let Some(parent) = config_path.parent() else {
        return Ok(SpeakConfig::default());
    };
    let Some(file_name) = config_path.file_name() else {
        return Ok(SpeakConfig::default());
    };
    validate_non_tmp_dir(parent)?;
    let main_present = match fs::symlink_metadata(config_path) {
        Ok(_) => true,
        Err(err) if err.kind() == ErrorKind::NotFound => false,
        Err(source) => {
            return Err(AppError::Io {
                context: "inspect speak.toml",
                source,
            });
        }
    };
    let mut cfg = if main_present {
        let raw = read_bounded_private(
            parent,
            Path::new(file_name),
            owo_core::MAX_CONFIG_BYTES as u64,
        )?;
        match SpeakConfig::from_toml_bytes(&raw) {
            Ok(cfg) => cfg,
            Err(primary_err) => {
                if let Ok(text) = std::str::from_utf8(&raw)
                    && !text.trim().is_empty()
                    && !text.contains("schema_version")
                    && let Ok(migrated) = SpeakConfig::migrate_legacy_toml(text)
                {
                    eprintln!(
                        "owo-speak: deprecated pre-v1 speak.toml at {}; migrated in-memory to schema_version = 1 (re-save to persist canonical format)",
                        config_path.display()
                    );
                    migrated
                } else {
                    return Err(AppError::Config {
                        context: "speak.toml",
                        message: primary_err.to_string(),
                    });
                }
            }
        }
    } else {
        SpeakConfig::default()
    };

    let local_path = parent.join(LOCAL_RUNTIME_CONFIG_FILE);
    let local_present = match fs::symlink_metadata(&local_path) {
        Ok(_) => true,
        Err(err) if err.kind() == ErrorKind::NotFound => false,
        Err(source) => {
            return Err(AppError::Io {
                context: "inspect speak.local.toml",
                source,
            });
        }
    };
    if local_present {
        let local_raw = read_bounded_private(
            parent,
            Path::new(LOCAL_RUNTIME_CONFIG_FILE),
            owo_core::MAX_CONFIG_BYTES as u64,
        )?;
        cfg.runtime =
            LocalRuntimeConfig::from_toml_bytes(&local_raw).map_err(|err| AppError::Config {
                context: LOCAL_RUNTIME_CONFIG_FILE,
                message: err.to_string(),
            })?;
    }
    cfg.validate()?;
    Ok(cfg)
}

/// Starts the `control.sock` server strictly honoring `speak.toml`
/// (`meetings.control_socket_enabled = true` by default per ADR-0003; `false` opts out).
/// Returns `Ok(None)` when disabled without creating or binding any socket.
pub fn start_opt_in_control_socket<K: KeyProvider + Send + Sync + 'static>(
    paths: &AppPaths,
    config: &SpeakConfig,
    key_provider: K,
) -> AppResult<Option<ControlSocketHandle>> {
    let store = Arc::new(TranscriptStore::open(&paths.store_dir, key_provider)?);
    let server = ControlSocketServer::bind_if_enabled(
        config,
        &paths.control_socket_path,
        store,
        paths.vocab_dir.clone(),
        paths.config_dir(),
    )?;
    Ok(server.map(ControlSocketServer::spawn).transpose()?)
}

/// Starts the `control.sock` v2 server with an attached isolated [`FeedbackStore`] for
/// zero-raw-text `get_feedback_summary` queries.
///
/// Returns `Ok(None)` when disabled in `speak.toml`, binding nothing. A feedback vault that
/// fails to open is reported on stderr and left off; the socket still serves transcripts.
pub fn start_opt_in_control_socket_with_feedback<
    K: KeyProvider + Send + Sync + 'static,
    FK: KeyProvider + Send + Sync + 'static,
>(
    paths: &AppPaths,
    config: &SpeakConfig,
    key_provider: K,
    feedback_key_provider: FK,
) -> AppResult<Option<ControlSocketHandle>> {
    start_control_socket_with_feedback_and_rpc(
        paths,
        config,
        key_provider,
        feedback_key_provider,
        None,
        None,
        None,
    )
}

/// Starts `control.sock` with optional feedback store, live [`ServiceRpcHandler`], standalone
/// [`ControlCommandInvokeHandler`], and [`RpcResponseSink`] for the `owo-ui` stdin/stdout pipe bridge.
fn start_control_socket_with_feedback_and_rpc<
    K: KeyProvider + Send + Sync + 'static,
    FK: KeyProvider + Send + Sync + 'static,
>(
    paths: &AppPaths,
    config: &SpeakConfig,
    key_provider: K,
    feedback_key_provider: FK,
    service_rpc_handler: Option<ServiceRpcHandler>,
    command_invoke_handler: Option<ControlCommandInvokeHandler>,
    rpc_response_sink: Option<RpcResponseSink>,
) -> AppResult<Option<ControlSocketHandle>> {
    let store = Arc::new(TranscriptStore::open(&paths.store_dir, key_provider)?);
    let Some(mut server) = ControlSocketServer::bind_if_enabled(
        config,
        &paths.control_socket_path,
        store,
        paths.vocab_dir.clone(),
        paths.config_dir(),
    )?
    else {
        return Ok(None);
    };
    match FeedbackStore::open(paths.feedback_dir(), feedback_key_provider) {
        Ok(fb_store) => {
            server =
                server.with_feedback_store(Arc::new(fb_store), config.runtime.feedback.enabled);
        }
        Err(err) => {
            eprintln!("owo-speak: feedback vault did not open, feedback summary is off: {err}")
        }
    }
    if let Some(handler) = service_rpc_handler {
        server = server.with_service_rpc_handler(handler);
    }
    if let Some(handler) = command_invoke_handler {
        server = server.with_command_invoke_handler(handler);
    }
    if let Some(sink) = rpc_response_sink {
        server = server.with_rpc_response_sink(sink);
    }
    Ok(Some(server.spawn()?))
}

/// Builds a [`DictationPipeline`] from the user's snippets and dictionary in `paths.vocab_dir`
/// (encrypted copies preferred) and the dictation settings in `speak_config`.
///
/// Fails when the vocab files cannot be read or decrypted, or do not compile.
pub(crate) fn build_dictation_pipeline_with_config<K: KeyProvider>(
    paths: &AppPaths,
    key_provider: &K,
    speak_config: &SpeakConfig,
) -> AppResult<DictationPipeline> {
    let snippets = load_snippets(&paths.vocab_dir, key_provider)?;
    let dictionary = load_dictionary(&paths.vocab_dir, key_provider)?;
    let snippet_engine = SnippetEngine::compile(snippets)?;
    let phonetic_entries: Vec<PhoneticEntry> = dictionary
        .iter()
        .map(PhoneticEntry::from_dictionary_entry)
        .collect();
    let phonetic_index = PhoneticIndex::build(phonetic_entries)?;
    Ok(DictationPipeline::new(
        snippet_engine,
        phonetic_index,
        PipelineConfig::from_speak_config(speak_config),
    ))
}

/// Wall-clock Unix milliseconds; 0 if the clock is before the epoch.
pub(crate) fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}
