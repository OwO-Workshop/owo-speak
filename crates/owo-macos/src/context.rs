//! Screenshot-free `AXUIElement` context extractor (Accessibility-only, zero Screen Recording).
//!
//! Executes all Accessibility IPC off the UI/hotkey thread with a strict 250 ms
//! `AXUIElementSetMessagingTimeout` and a per-PID exponential backoff cache on
//! `kAXErrorCannotComplete` so hung or beachballing apps never stall dictation.

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::mpsc;
use std::thread::{self, JoinHandle};

use owo_core::{AppContext, MAX_CONTEXT_CHARS, SensitiveText, ToneProfile};
use thiserror::Error;

use crate::error::{ContextAbort, MacOsError, MacOsResult};
use crate::macos_sys::match_coding_agent_process_name;
use crate::repo::{
    ActivePaneBeacon, RepoContext, collect_repo_context, decode_file_url,
    default_active_pane_beacon_paths, read_active_pane_beacon,
};
use crate::security::{
    DEFAULT_SURROUNDING_AFTER_CHARS, DEFAULT_SURROUNDING_BEFORE_CHARS, FocusSnapshot,
    SecuritySignals, clamp_surrounding_range, evaluate_security_gate,
    is_electron_or_chromium_bundle, is_terminal_bundle, slice_utf16_window,
};

/// Mandatory per-app Accessibility IPC timeout (`250 ms`).
pub const AX_MESSAGING_TIMEOUT_SECS: f32 = 0.25;
/// Initial per-PID backoff duration after `kAXErrorCannotComplete` (`2 s`).
pub const DEFAULT_BACKOFF_INITIAL_MS: u64 = 2_000;
/// Maximum per-PID backoff ceiling for unresponsive apps (`30 s`).
pub const DEFAULT_BACKOFF_MAX_MS: u64 = 30_000;
/// Bounded queue depth for the dedicated AX background worker thread.
///
/// Each caller blocks on its own reply, so a handful of slots is enough; a full queue makes
/// `ContextWorker::extract_at` block instead of growing memory.
const AX_WORKER_QUEUE_DEPTH: usize = 8;
/// Placeholder printed in place of scraped UI text in `Debug` output.
const REDACTED: &str = "[REDACTED]";

/// Frontmost application metadata retrieved via `NSWorkspace::frontmostApplication()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrontmostApp {
    /// Application bundle identifier (e.g. `com.apple.Notes`).
    pub bundle_id: String,
    /// Localized application display name.
    pub app_name: String,
    /// Process identifier (`pid_t`).
    pub pid: i32,
}

/// Typed Accessibility query error returned by [`SystemContextBackend::query_ax_state`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum AxQueryError {
    /// `kAXErrorCannotComplete` (`-25204`) — target app timed out or is unresponsive.
    #[error("accessibility IPC timed out or app unresponsive (kAXErrorCannotComplete)")]
    CannotComplete,
    /// `kAXErrorAPIDisabled` (`-25211`) — Accessibility permission not granted.
    #[error("accessibility API disabled (kAXErrorAPIDisabled)")]
    ApiDisabled,
    /// `kAXErrorAttributeUnsupported` (`-25205`) or parameterized attribute unsupported.
    #[error("accessibility attribute unsupported")]
    AttributeUnsupported,
    /// Other `AXError` code from macOS ApplicationServices.
    #[error("accessibility query returned AXError({0})")]
    Other(i32),
}

/// Raw Accessibility snapshot returned by [`SystemContextBackend::query_ax_state`].
///
/// All text fields are wrapped in [`SensitiveText`] so scraped UI text never appears in logs
/// and is zeroized on drop.
#[derive(Default)]
pub struct RawAxSnapshot {
    /// Focused window title (`kAXTitleAttribute`).
    pub window_title: Option<SensitiveText>,
    /// Focused document URL (`kAXDocumentAttribute`, e.g. `file:///...`).
    pub document_url: Option<String>,
    /// Active browser hostname extracted from `AXWebArea -> AXURL` (hostname only, never path/query).
    pub browser_host: Option<String>,
    /// Focused element Accessibility role (`kAXRoleAttribute`).
    pub role: Option<String>,
    /// Focused element Accessibility subrole (`kAXSubroleAttribute`).
    pub subrole: Option<String>,
    /// Focused element placeholder value (`kAXPlaceholderValueAttribute`).
    pub placeholder: Option<SensitiveText>,
    /// Currently highlighted text (`kAXSelectedTextAttribute`).
    pub selected_text: Option<SensitiveText>,
    /// Bounded surrounding text from `kAXStringForRangeParameterizedAttribute`.
    pub parameterized_surrounding: Option<SensitiveText>,
    /// Full-value fallback (`kAXValueAttribute`) populated only when parameterized query is unsupported.
    pub full_value_fallback: Option<SensitiveText>,
    /// Caret / selection `(location, length)` from `kAXSelectedTextRangeAttribute`.
    pub selected_range: Option<(usize, usize)>,
    /// Total character count from `kAXNumberOfCharactersAttribute`.
    pub total_chars: Option<usize>,
    /// `CFHash` identity of the focused `AXUIElement` for TOCTOU focus checks.
    pub focused_element_hash: Option<u64>,
    /// `CFHash` identity of the focused `kAXFocusedWindowAttribute` `AXUIElement`.
    pub focused_window_hash: Option<u64>,
    /// Whether `AXManualAccessibility` wake was applied on this query.
    pub electron_wake_applied: bool,
}

impl Clone for RawAxSnapshot {
    /// Deep-copies every field; each [`SensitiveText`] copy is its own zeroizing buffer.
    fn clone(&self) -> Self {
        Self {
            window_title: self.window_title.as_ref().map(clone_sensitive_text),
            document_url: self.document_url.clone(),
            browser_host: self.browser_host.clone(),
            role: self.role.clone(),
            subrole: self.subrole.clone(),
            placeholder: self.placeholder.as_ref().map(clone_sensitive_text),
            selected_text: self.selected_text.as_ref().map(clone_sensitive_text),
            parameterized_surrounding: self
                .parameterized_surrounding
                .as_ref()
                .map(clone_sensitive_text),
            full_value_fallback: self.full_value_fallback.as_ref().map(clone_sensitive_text),
            selected_range: self.selected_range,
            total_chars: self.total_chars,
            focused_element_hash: self.focused_element_hash,
            focused_window_hash: self.focused_window_hash,
            electron_wake_applied: self.electron_wake_applied,
        }
    }
}

impl fmt::Debug for RawAxSnapshot {
    /// Prints scraped text fields and `document_url` as `[REDACTED]` (or `None`); host, role,
    /// ranges and hashes print as-is.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawAxSnapshot")
            .field(
                "window_title",
                &self.window_title.as_ref().map(|_| REDACTED),
            )
            .field(
                "document_url",
                &self.document_url.as_ref().map(|_| REDACTED),
            )
            .field("browser_host", &self.browser_host)
            .field("role", &self.role)
            .field("subrole", &self.subrole)
            .field("placeholder", &self.placeholder.as_ref().map(|_| REDACTED))
            .field(
                "selected_text",
                &self.selected_text.as_ref().map(|_| REDACTED),
            )
            .field(
                "parameterized_surrounding",
                &self.parameterized_surrounding.as_ref().map(|_| REDACTED),
            )
            .field(
                "full_value_fallback",
                &self.full_value_fallback.as_ref().map(|_| REDACTED),
            )
            .field("selected_range", &self.selected_range)
            .field("total_chars", &self.total_chars)
            .field("focused_element_hash", &self.focused_element_hash)
            .field("focused_window_hash", &self.focused_window_hash)
            .field("electron_wake_applied", &self.electron_wake_applied)
            .finish()
    }
}

/// Platform seam (`PROG-038`/`PROG-042`) abstracting macOS `NSWorkspace`, `AXUIElement`,
/// `IsSecureEventInputEnabled`, and `libproc` shell CWD lookup.
pub trait SystemContextBackend {
    /// Returns macOS `IsSecureEventInputEnabled()`.
    fn is_secure_event_input_enabled(&self) -> bool;

    /// Returns the frontmost application metadata via `NSWorkspace` (zero Screen Recording TCC).
    fn frontmost_app(&self) -> MacOsResult<FrontmostApp>;

    /// Queries Accessibility attributes for `pid` with `AXUIElementSetMessagingTimeout(timeout_secs)`.
    ///
    /// `wake_electron` sets `AXManualAccessibility` first so Electron/Chromium apps expose their
    /// tree. Fails with the typed [`AxQueryError`] the AX call returned.
    fn query_ax_state(
        &mut self,
        pid: i32,
        wake_electron: bool,
        timeout_secs: f32,
    ) -> Result<RawAxSnapshot, AxQueryError>;

    /// Walks child processes of `terminal_pid` via `libproc` to discover the active shell CWD.
    ///
    /// Returns `Ok(None)` when no shell child is found.
    fn terminal_shell_cwd(&self, terminal_pid: i32) -> MacOsResult<Option<PathBuf>>;

    /// Detects a known coding-agent child process inside `terminal_pid` via `libproc`.
    ///
    /// Returns the agent's process name, or `Ok(None)` when none runs. The default detects
    /// nothing, so test backends need not implement it.
    fn terminal_coding_agent(&self, _terminal_pid: i32) -> MacOsResult<Option<String>> {
        Ok(None)
    }
}

/// Configuration for [`ContextExtractor`].
#[derive(Debug, Clone)]
pub struct ContextExtractorConfig {
    /// Accessibility IPC timeout in seconds (defaults to `0.25` s); must be finite and in
    /// `(0.0, 2.0]`.
    pub timeout_secs: f32,
    /// Additional user-configured password-manager bundle identifiers to hard-abort on.
    pub extra_denied_bundles: Vec<String>,
    /// Initial per-PID backoff in milliseconds after `kAXErrorCannotComplete`; must be `> 0`.
    pub backoff_initial_ms: u64,
    /// Maximum per-PID backoff ceiling in milliseconds; must be `>= backoff_initial_ms`.
    pub backoff_max_ms: u64,
    /// Whether to collect bounded repo filenames and active-file symbols for Phonetic RAG.
    pub collect_repo_symbols: bool,
    /// Optional explicit path override for OwO Mux's `active-pane.json` focused-pane beacon
    /// (defaults to `~/Library/Application Support/owo/mux/active-pane.json`; strictly optional).
    pub active_pane_beacon_path: Option<PathBuf>,
}

impl Default for ContextExtractorConfig {
    /// 250 ms timeout, 2 s → 30 s backoff, repo symbols on, no extra denied bundles, and the
    /// default beacon search path.
    fn default() -> Self {
        Self {
            timeout_secs: AX_MESSAGING_TIMEOUT_SECS,
            extra_denied_bundles: Vec::new(),
            backoff_initial_ms: DEFAULT_BACKOFF_INITIAL_MS,
            backoff_max_ms: DEFAULT_BACKOFF_MAX_MS,
            collect_repo_symbols: true,
            active_pane_beacon_path: None,
        }
    }
}

impl ContextExtractorConfig {
    /// Validates configuration invariants up front (`PROG-075`).
    ///
    /// Fails with [`MacOsError::InvalidConfig`] when `timeout_secs` is not finite or outside
    /// `(0.0, 2.0]`, or when `backoff_initial_ms` is zero or above `backoff_max_ms`.
    pub fn validate(&self) -> MacOsResult<()> {
        if !self.timeout_secs.is_finite() || self.timeout_secs <= 0.0 || self.timeout_secs > 2.0 {
            return Err(MacOsError::InvalidConfig {
                field: "context.timeout_secs",
                reason: format!("value {} must be in (0.0, 2.0]", self.timeout_secs),
            });
        }
        if self.backoff_initial_ms == 0 || self.backoff_max_ms < self.backoff_initial_ms {
            return Err(MacOsError::InvalidConfig {
                field: "context.backoff_max_ms",
                reason: "backoff_initial_ms must be > 0 and <= backoff_max_ms".to_owned(),
            });
        }
        Ok(())
    }
}

/// Error returned when extracting active application context fails or is aborted for security.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ContextExtractError {
    /// Hard fail-closed abort triggered by secure input, `AXSecureTextField`, or password manager.
    #[error("context extraction aborted by security gate: {0:?}")]
    Aborted(ContextAbort),
    /// Frontmost application metadata could not be queried or failed `AppContext` validation.
    #[error("context extraction failed: {0}")]
    Failed(String),
}

impl From<MacOsError> for ContextExtractError {
    /// Wraps any platform error as [`ContextExtractError::Failed`] with its display text.
    fn from(err: MacOsError) -> Self {
        Self::Failed(err.to_string())
    }
}

/// Extracted local-only application context plus TOCTOU focus snapshot and optional repo symbols.
pub struct ExtractedContext {
    /// Validated `owo-core` [`AppContext`] with bounded `<= 1,024` char context fields.
    pub app_context: AppContext,
    /// Target identity snapshot captured at dictation start for TOCTOU injection verification.
    pub focus_snapshot: FocusSnapshot,
    /// Redacted/zeroizing window title when available.
    pub window_title: Option<SensitiveText>,
    /// Accessibility role of the focused UI element.
    pub role: Option<String>,
    /// Accessibility subrole of the focused UI element.
    pub subrole: Option<String>,
    /// Redacted/zeroizing placeholder text when available.
    pub placeholder: Option<SensitiveText>,
    /// Active browser hostname only (e.g. `mail.google.com`, never path/query).
    pub browser_host: Option<String>,
    /// Up to 64 UTF-16 units immediately preceding the active caret for boundary stitching;
    /// always `None` in a terminal.
    pub cursor_before: Option<SensitiveText>,
    /// Up to 64 UTF-16 units immediately following the caret or selection for boundary
    /// stitching; always `None` in a terminal.
    pub cursor_after: Option<SensitiveText>,
    /// Active repository filenames and de-compounded declaration symbols (if inside a git repo).
    pub repo_context: Option<RepoContext>,
    /// Detected coding-agent child process name when frontmost app is a terminal or OwO Mux
    /// (e.g. `claude`, `codex`, `opencode`, `aider`, `gemini`, `goose`, `amp`, `antigravity-cli`).
    pub active_coding_agent: Option<String>,
    /// `true` when AX IPC was skipped or fell back due to per-PID `kAXErrorCannotComplete` backoff.
    pub degraded_backoff: bool,
}

impl fmt::Debug for ExtractedContext {
    /// Prints caret text as `[REDACTED]` and the repo context only as present/absent;
    /// [`SensitiveText`] fields redact themselves.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExtractedContext")
            .field("app_context", &self.app_context)
            .field("focus_snapshot", &self.focus_snapshot)
            .field("window_title", &self.window_title)
            .field("role", &self.role)
            .field("subrole", &self.subrole)
            .field("placeholder", &self.placeholder)
            .field("browser_host", &self.browser_host)
            .field(
                "cursor_before",
                &self.cursor_before.as_ref().map(|_| REDACTED),
            )
            .field(
                "cursor_after",
                &self.cursor_after.as_ref().map(|_| REDACTED),
            )
            .field("repo_context_present", &self.repo_context.is_some())
            .field("active_coding_agent", &self.active_coding_agent)
            .field("degraded_backoff", &self.degraded_backoff)
            .finish()
    }
}

/// Backoff state for one PID that returned `kAXErrorCannotComplete`.
#[derive(Debug, Clone, Copy)]
struct PidBackoff {
    /// Monotonic ms before which AX IPC to this PID is skipped.
    until_ms: u64,
    /// Delay that produced `until_ms`; the next failure doubles it up to `backoff_max_ms`.
    next_delay_ms: u64,
}

/// Screenshot-free Accessibility context extractor with per-PID backoff and security abort gates.
pub struct ContextExtractor<B: SystemContextBackend> {
    /// Platform seam every system query goes through.
    backend: B,
    /// Validated settings; fixed for the extractor's life.
    config: ContextExtractorConfig,
    /// Hung PIDs and when to try them again; a successful query clears the entry.
    backoff_by_pid: HashMap<i32, PidBackoff>,
}

impl<B: SystemContextBackend> ContextExtractor<B> {
    /// Constructs a validated [`ContextExtractor`] wrapping `backend`.
    ///
    /// Fails with [`MacOsError::InvalidConfig`] when `config` fails
    /// [`ContextExtractorConfig::validate`].
    pub fn new(backend: B, config: ContextExtractorConfig) -> MacOsResult<Self> {
        config.validate()?;
        Ok(Self {
            backend,
            config,
            backoff_by_pid: HashMap::new(),
        })
    }

    /// Returns a shared reference to the underlying backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Extracts local application context at monotonic timestamp `now_ms`, failing closed on
    /// secure inputs, password fields, and password managers.
    ///
    /// The security gate runs before any AX IPC and again with the focused subrole. A PID in
    /// backoff is skipped, and `kAXErrorCannotComplete` starts or doubles its backoff; both set
    /// `degraded_backoff`. Other AX errors yield empty AX fields. Terminals get no scraped text,
    /// but get the coding agent and repo context (from the OwO Mux beacon first, then `libproc`).
    /// Fails with [`ContextExtractError::Aborted`] on a gate hit, or
    /// [`ContextExtractError::Failed`] when the frontmost app query or [`AppContext`]
    /// validation fails.
    pub fn extract_at(&mut self, now_ms: u64) -> Result<ExtractedContext, ContextExtractError> {
        let secure_input = self.backend.is_secure_event_input_enabled();
        let app = self
            .backend
            .frontmost_app()
            .map_err(|err| ContextExtractError::Failed(err.to_string()))?;

        // Fail-closed gate BEFORE any Accessibility IPC (catches SecureEventInput & password managers).
        let pre_signals = SecuritySignals {
            secure_event_input_enabled: secure_input,
            focused_subrole: None,
            bundle_id: app.bundle_id.clone(),
        };
        evaluate_security_gate(&pre_signals, &self.config.extra_denied_bundles)
            .map_err(ContextExtractError::Aborted)?;

        let in_backoff = self
            .backoff_by_pid
            .get(&app.pid)
            .is_some_and(|entry| now_ms < entry.until_ms);

        let (ax_snapshot, degraded_backoff) = if in_backoff {
            (RawAxSnapshot::default(), true)
        } else {
            let wake_electron = is_electron_or_chromium_bundle(&app.bundle_id);
            match self
                .backend
                .query_ax_state(app.pid, wake_electron, self.config.timeout_secs)
            {
                Ok(snapshot) => {
                    self.backoff_by_pid.remove(&app.pid);
                    (snapshot, false)
                }
                Err(AxQueryError::CannotComplete) => {
                    self.record_pid_backoff(app.pid, now_ms);
                    (RawAxSnapshot::default(), true)
                }
                Err(
                    AxQueryError::ApiDisabled
                    | AxQueryError::AttributeUnsupported
                    | AxQueryError::Other(_),
                ) => (RawAxSnapshot::default(), false),
            }
        };

        // Re-check hard security gate with the focused element's AXSubrole.
        let post_signals = SecuritySignals {
            secure_event_input_enabled: secure_input,
            focused_subrole: ax_snapshot.subrole.clone(),
            bundle_id: app.bundle_id.clone(),
        };
        evaluate_security_gate(&post_signals, &self.config.extra_denied_bundles)
            .map_err(ContextExtractError::Aborted)?;

        let is_terminal = is_terminal_bundle(&app.bundle_id);

        // Terminal emulators never have AX text scraped (and never receive silent Cmd+C).
        let (selected_text, surrounding_context, cursor_before, cursor_after) = if is_terminal {
            (None, None, None, None)
        } else {
            let selected = ax_snapshot
                .selected_text
                .as_ref()
                .map(|s| cap_chars(s.expose(), MAX_CONTEXT_CHARS))
                .filter(|s| !s.is_empty());
            let surrounding = extract_bounded_surrounding(&ax_snapshot).filter(|s| !s.is_empty());
            let (before, after) = extract_caret_split(&ax_snapshot);
            (selected, surrounding, before, after)
        };

        let app_context = AppContext::new(
            app.bundle_id.clone(),
            app.app_name,
            ToneProfile::default(),
            selected_text,
            surrounding_context,
            false,
        )
        .map_err(|err| ContextExtractError::Failed(err.to_string()))?;

        let focus_snapshot = FocusSnapshot {
            bundle_id: app.bundle_id.clone(),
            pid: app.pid,
            focused_element_hash: ax_snapshot.focused_element_hash,
            focused_window_hash: ax_snapshot.focused_window_hash,
        };

        let pane_beacon = if is_terminal {
            self.load_optional_pane_beacon(&app.bundle_id, now_ms)
        } else {
            None
        };

        let active_coding_agent = if is_terminal {
            let from_beacon = pane_beacon
                .as_ref()
                .and_then(|b| b.process_name.as_deref())
                .and_then(match_coding_agent_process_name)
                .map(str::to_owned);
            from_beacon
                .or_else(|| {
                    let probe_pid = pane_beacon
                        .as_ref()
                        .and_then(|b| b.pid)
                        .filter(|&p| p > 0)
                        .unwrap_or(app.pid);
                    self.backend.terminal_coding_agent(probe_pid).ok().flatten()
                })
                .or_else(|| {
                    ax_snapshot
                        .window_title
                        .as_ref()
                        .and_then(|t| {
                            crate::macos_sys::match_coding_agent_in_window_title(t.expose())
                        })
                        .map(str::to_owned)
                })
        } else {
            None
        };

        let repo_context = if self.config.collect_repo_symbols {
            self.extract_repo_context(
                is_terminal,
                app.pid,
                ax_snapshot.document_url.as_deref(),
                pane_beacon.as_ref(),
            )
        } else {
            None
        };

        Ok(ExtractedContext {
            app_context,
            focus_snapshot,
            window_title: ax_snapshot.window_title,
            role: ax_snapshot.role,
            subrole: ax_snapshot.subrole,
            placeholder: ax_snapshot.placeholder,
            browser_host: ax_snapshot.browser_host,
            cursor_before,
            cursor_after,
            repo_context,
            active_coding_agent,
            degraded_backoff,
        })
    }

    /// Reads a fresh OwO Mux `active-pane.json` beacon, or `None`.
    ///
    /// An explicit `active_pane_beacon_path` is always read; otherwise the default paths are
    /// tried only when `bundle_id` is OwO Mux. Missing, stale or invalid beacons read as `None`.
    fn load_optional_pane_beacon(
        &self,
        bundle_id: &str,
        now_unix_ms: u64,
    ) -> Option<ActivePaneBeacon> {
        if let Some(ref explicit_path) = self.config.active_pane_beacon_path {
            return read_active_pane_beacon(explicit_path, now_unix_ms);
        }
        if !bundle_id.eq_ignore_ascii_case("dev.constdecimalserrno.owo-mux") {
            return None;
        }
        for candidate in default_active_pane_beacon_paths() {
            if let Some(beacon) = read_active_pane_beacon(&candidate, now_unix_ms) {
                return Some(beacon);
            }
        }
        None
    }

    /// Starts `pid`'s backoff at `backoff_initial_ms`, or doubles its last delay up to
    /// `backoff_max_ms`, and skips it until `now_ms` plus that delay.
    fn record_pid_backoff(&mut self, pid: i32, now_ms: u64) {
        let next_delay_ms =
            self.backoff_by_pid
                .get(&pid)
                .map_or(self.config.backoff_initial_ms, |prev| {
                    // saturating_mul - clamping exponential backoff to backoff_max_ms is intended.
                    prev.next_delay_ms
                        .saturating_mul(2)
                        .min(self.config.backoff_max_ms)
                });
        // saturating_add - clamping backoff expiry avoids overflow near u64::MAX.
        let until_ms = now_ms.saturating_add(next_delay_ms);
        self.backoff_by_pid.insert(
            pid,
            PidBackoff {
                until_ms,
                next_delay_ms,
            },
        );
    }

    /// Finds the repo context for the focused target, or `None`.
    ///
    /// Terminals use the beacon's CWD, then the shell CWD under `pid`; other apps use the
    /// focused document's `file://` URL. Every lookup error reads as `None`.
    fn extract_repo_context(
        &self,
        is_terminal: bool,
        pid: i32,
        document_url: Option<&str>,
        pane_beacon: Option<&ActivePaneBeacon>,
    ) -> Option<RepoContext> {
        if is_terminal {
            if let Some(beacon) = pane_beacon
                && let Ok(Some(ctx)) = collect_repo_context(&beacon.cwd)
            {
                return Some(ctx);
            }
            let cwd = self.backend.terminal_shell_cwd(pid).ok().flatten()?;
            return collect_repo_context(&cwd).ok().flatten();
        }
        let doc_url = document_url?;
        let path = decode_file_url(doc_url).ok()?;
        collect_repo_context(&path).ok().flatten()
    }
}

/// A message to the AX worker thread.
enum WorkerRequest {
    /// Run one extraction and send the result back.
    Extract {
        /// Monotonic timestamp passed to [`ContextExtractor::extract_at`].
        now_ms: u64,
        /// One-slot channel the caller blocks on.
        reply: mpsc::SyncSender<Result<ExtractedContext, ContextExtractError>>,
    },
    /// Leave the worker loop so the thread can be joined.
    Shutdown,
}

/// Dedicated background worker thread (`"owo-macos-ax-worker"`) executing Accessibility IPC
/// off the hotkey and UI threads.
pub struct ContextWorker {
    /// Bounded request queue into the worker.
    tx: mpsc::SyncSender<WorkerRequest>,
    /// Worker handle; taken and joined on drop.
    join: Option<JoinHandle<()>>,
}

impl ContextWorker {
    /// Spawns a dedicated AX background worker owning `extractor`.
    ///
    /// Fails with [`MacOsError::Worker`] when the thread cannot be spawned.
    pub fn spawn<B>(mut extractor: ContextExtractor<B>) -> MacOsResult<Self>
    where
        B: SystemContextBackend + Send + 'static,
    {
        let (tx, rx) = mpsc::sync_channel::<WorkerRequest>(AX_WORKER_QUEUE_DEPTH);
        let join = thread::Builder::new()
            .name("owo-macos-ax-worker".to_owned())
            .spawn(move || {
                while let Ok(request) = rx.recv() {
                    match request {
                        WorkerRequest::Extract { now_ms, reply } => {
                            #[expect(
                                clippy::let_underscore_must_use,
                                reason = "caller gone means nobody awaits this reply; it already saw the recv error"
                            )]
                            let _ = reply.send(extractor.extract_at(now_ms));
                        }
                        WorkerRequest::Shutdown => break,
                    }
                }
            })
            .map_err(|err| MacOsError::Worker {
                worker: "owo-macos-ax-worker",
                reason: err.to_string(),
            })?;
        Ok(Self {
            tx,
            join: Some(join),
        })
    }

    /// Requests a context extraction on the background AX thread and waits for the bounded reply.
    ///
    /// Blocks while the queue is full. Returns the extractor's result, or
    /// [`ContextExtractError::Failed`] when the worker is gone.
    pub fn extract_at(&self, now_ms: u64) -> Result<ExtractedContext, ContextExtractError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.tx
            .send(WorkerRequest::Extract {
                now_ms,
                reply: reply_tx,
            })
            .map_err(|err| ContextExtractError::Failed(format!("AX worker disconnected: {err}")))?;
        reply_rx
            .recv()
            .map_err(|err| ContextExtractError::Failed(format!("AX worker reply failed: {err}")))?
    }
}

impl Drop for ContextWorker {
    /// Asks the worker to stop and joins it; a worker panic is logged to stderr, not raised.
    fn drop(&mut self) {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "send fails only if the worker already exited, which is the goal"
        )]
        let _ = self.tx.send(WorkerRequest::Shutdown);
        if let Some(join) = self.join.take()
            && join.join().is_err()
        {
            eprintln!("owo-macos: AX context worker thread panicked");
        }
    }
}

/// Returns at most `MAX_CONTEXT_CHARS` of text around the selection, or `None` with no text.
///
/// Prefers the parameterized range; otherwise slices the full value around `selected_range`
/// (start of field when unknown). Control characters other than `\n` and `\t` are dropped.
fn extract_bounded_surrounding(snapshot: &RawAxSnapshot) -> Option<String> {
    if let Some(param) = &snapshot.parameterized_surrounding {
        return Some(cap_chars(param.expose(), MAX_CONTEXT_CHARS));
    }
    let full = snapshot.full_value_fallback.as_ref()?;
    let total_u16 = snapshot
        .total_chars
        .unwrap_or_else(|| full.expose().encode_utf16().count());
    let (sel_loc, sel_len) = snapshot.selected_range.unwrap_or((0, 0));
    let range = clamp_surrounding_range(
        sel_loc,
        sel_len,
        total_u16,
        DEFAULT_SURROUNDING_BEFORE_CHARS,
        DEFAULT_SURROUNDING_AFTER_CHARS,
        MAX_CONTEXT_CHARS,
    );
    let sliced = slice_utf16_window(full.expose(), range, MAX_CONTEXT_CHARS);
    Some(cap_chars(sliced.expose(), MAX_CONTEXT_CHARS))
}

/// Maximum UTF-16 units kept on each side of the active caret for spacing/case stitching.
const CARET_STITCH_WINDOW_CHARS: usize = 64;

/// Splits the available AX text window around the active caret into bounded `(before, after)`
/// slices (up to 64 UTF-16 units on each side; the selection itself is in neither).
///
/// Uses the full value when present, else the parameterized window re-anchored to its clamped
/// start. Returns `(None, None)` with no selected range or no text; empty sides are `None`.
/// Lossy: a surrogate pair cut at the edge decodes as `U+FFFD`.
fn extract_caret_split(snapshot: &RawAxSnapshot) -> (Option<SensitiveText>, Option<SensitiveText>) {
    let Some((sel_loc, sel_len)) = snapshot.selected_range else {
        return (None, None);
    };
    if let Some(full) = &snapshot.full_value_fallback {
        let u16_units: Vec<u16> = full.expose().encode_utf16().collect();
        let loc = sel_loc.min(u16_units.len());
        let end = sel_loc.saturating_add(sel_len).min(u16_units.len());
        let before_start = loc.saturating_sub(CARET_STITCH_WINDOW_CHARS);
        let after_end = end
            .saturating_add(CARET_STITCH_WINDOW_CHARS)
            .min(u16_units.len());
        let before = String::from_utf16_lossy(&u16_units[before_start..loc]);
        let after = String::from_utf16_lossy(&u16_units[end..after_end]);
        return (
            (!before.is_empty()).then(|| SensitiveText::new(before)),
            (!after.is_empty()).then(|| SensitiveText::new(after)),
        );
    }
    if let Some(param) = &snapshot.parameterized_surrounding {
        let total = snapshot
            .total_chars
            .unwrap_or_else(|| sel_loc.saturating_add(sel_len));
        let clamped = clamp_surrounding_range(
            sel_loc,
            sel_len,
            total,
            DEFAULT_SURROUNDING_BEFORE_CHARS,
            DEFAULT_SURROUNDING_AFTER_CHARS,
            MAX_CONTEXT_CHARS,
        );
        let u16_units: Vec<u16> = param.expose().encode_utf16().collect();
        let rel_loc = sel_loc
            .saturating_sub(clamped.location)
            .min(u16_units.len());
        let rel_end = rel_loc.saturating_add(sel_len).min(u16_units.len());
        let before_start = rel_loc.saturating_sub(CARET_STITCH_WINDOW_CHARS);
        let after_end = rel_end
            .saturating_add(CARET_STITCH_WINDOW_CHARS)
            .min(u16_units.len());
        let before = String::from_utf16_lossy(&u16_units[before_start..rel_loc]);
        let after = String::from_utf16_lossy(&u16_units[rel_end..after_end]);
        return (
            (!before.is_empty()).then(|| SensitiveText::new(before)),
            (!after.is_empty()).then(|| SensitiveText::new(after)),
        );
    }
    (None, None)
}

/// Drops control characters other than `\n` and `\t`, then keeps the first `max_chars` chars.
fn cap_chars(text: &str, max_chars: usize) -> String {
    text.chars()
        .filter(|ch| !ch.is_control() || matches!(ch, '\n' | '\t'))
        .take(max_chars)
        .collect()
}

/// Copies `text` into a new zeroizing [`SensitiveText`], which has no `Clone` of its own.
fn clone_sensitive_text(text: &SensitiveText) -> SensitiveText {
    SensitiveText::new(text.expose().to_owned())
}
