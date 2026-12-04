//! Opt-in, `getpeereid()`-authenticated read-only Unix domain control socket for OwO Mux.

use std::fmt;
use std::fs::{self, Permissions};
use std::io::{ErrorKind, Read, Write};
use std::net::Shutdown;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use owo_core::{
    KeyProvider, OwoError, PRIVATE_FILE_MODE, SnippetEntry, SpeakConfig, TranscriptRecord,
    ensure_private_dir, validate_safe_subpath,
};
use serde::{Deserialize, Serialize};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::error::{StoreError, StoreResult};
use crate::model::{
    DEFAULT_PAGE_LIMIT, TranscriptAppContext, render_transcript_markdown, validate_non_tmp_dir,
    validate_transcript_id,
};
use crate::store::TranscriptStore;
use crate::vocab::{VocabLoadMode, load_snippets};

/// Protocol schema version advertised by the `status` operation.
pub const CONTROL_PROTOCOL_VERSION: u16 = 1;
/// Strict maximum byte size for a single incoming JSON request frame (16 KiB).
pub const MAX_CONTROL_REQUEST_BYTES: usize = 16 * 1024;
/// Maximum byte size accepted by the thin client when reading a JSON response (16 MiB).
pub const MAX_CONTROL_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
/// Per-connection read and write socket timeout (2 seconds).
pub const CONTROL_SOCKET_IO_TIMEOUT: Duration = Duration::from_secs(2);

/// Redaction sentinel emitted by `Debug` on sensitive response text fields.
const REDACTED: &str = "[REDACTED]";
/// Stack chunk size used for bounded socket reads before zeroization (1 KiB).
const READ_CHUNK_BYTES: usize = 1024;
/// Full 12-bit POSIX permission mask used to verify exact `0600` socket permissions.
const POSIX_MODE_MASK: u32 = 0o7777;
/// Process-wide umask mutex serializing temporary `umask(0o077)` transitions around `bind()`.
static UMASK_LOCK: Mutex<()> = Mutex::new(());

fn default_page_limit() -> usize {
    DEFAULT_PAGE_LIMIT
}

/// Read-only query verbs accepted over `control.sock` (zero mutation or shell verbs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum ControlRequest {
    /// Returns standalone health, encryption flag, and transcript count.
    Status,
    /// Returns a bounded page of decrypted transcript summaries from `index.enc`.
    ListTranscripts {
        /// Zero-based index offset (defaults to `0`).
        #[serde(default)]
        offset: usize,
        /// Page size (`1..=MAX_PAGE_LIMIT`, defaults to [`DEFAULT_PAGE_LIMIT`]).
        #[serde(default = "default_page_limit")]
        limit: usize,
    },
    /// Returns a single decrypted transcript with structured segments and Markdown view.
    GetTranscript {
        /// Validated transcript identifier.
        id: String,
    },
    /// Returns validated Sentinel Snippet entries for OwO Mux display/copy.
    ListSnippets,
}

/// Structured error body returned inside `{ "ok": false, "error": ... }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlErrorBody {
    /// Stable machine-readable error code.
    pub code: String,
    /// Human-readable error diagnostic (never contains secret key material).
    pub message: String,
}

/// Wire envelope returned for every `control.sock` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ControlResponse<T> {
    /// Successful response carrying `data`.
    Ok {
        /// Always `true` for success envelopes.
        ok: bool,
        /// Operation-specific payload.
        data: T,
    },
    /// Structured error response carrying `error`.
    Err {
        /// Always `false` for error envelopes.
        ok: bool,
        /// Machine-readable error details.
        error: ControlErrorBody,
    },
}

/// Response payload for `{ "op": "status" }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatusResponse {
    /// Crate version string.
    pub version: String,
    /// Wire protocol version integer.
    pub protocol_version: u16,
    /// Always `true`: OwO Speak operates 100% standalone.
    pub standalone: bool,
    /// Number of transcripts currently indexed in `index.enc`.
    pub transcript_count: usize,
    /// Always `true`: transcripts and index metadata are AEAD-encrypted at rest.
    pub encrypted: bool,
    /// Maximum `updated_at_unix_ms` across `index.enc` (`0` when store is empty).
    #[serde(default)]
    pub latest_updated_at_unix_ms: u64,
}

/// Response payload for `{ "op": "get_transcript", "id": ... }`.
///
/// Redacts sensitive text fields in `Debug` and zeroizes them on drop.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranscriptViewResponse {
    /// Core transcript record with speaker-labeled segments.
    pub record: TranscriptRecord,
    /// Last-updated timestamp in Unix epoch milliseconds.
    pub updated_at_unix_ms: u64,
    /// Optional transcript title.
    pub title: Option<String>,
    /// Optional frontmost app metadata.
    pub app_context: Option<TranscriptAppContext>,
    /// Clean rendered transcript text.
    pub clean_text: String,
    /// Formatted timestamped Markdown rendering.
    pub markdown: String,
}

impl fmt::Debug for TranscriptViewResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranscriptViewResponse")
            .field("record", &self.record)
            .field("updated_at_unix_ms", &self.updated_at_unix_ms)
            .field("title", &self.title.as_ref().map(|_| REDACTED))
            .field("app_context", &self.app_context)
            .field("clean_text", &REDACTED)
            .field("markdown", &REDACTED)
            .finish()
    }
}

impl Drop for TranscriptViewResponse {
    fn drop(&mut self) {
        if let Some(title) = &mut self.title {
            title.zeroize();
        }
        self.clean_text.zeroize();
        self.markdown.zeroize();
    }
}

impl ZeroizeOnDrop for TranscriptViewResponse {}

/// Response payload for `{ "op": "list_snippets" }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnippetsResponse {
    /// Validated Sentinel Snippet entries.
    pub snippets: Vec<SnippetEntry>,
}

/// Pure effective-UID match check used by [`verify_peer_credentials`].
pub fn check_peer_euid(peer_euid: u32, expected_euid: u32) -> StoreResult<()> {
    if peer_euid != expected_euid {
        return Err(StoreError::PeerUidMismatch {
            peer_euid,
            expected_euid,
        });
    }
    Ok(())
}

/// Verifies via macOS `getpeereid(2)` that the connected Unix socket peer matches `geteuid()`.
pub fn verify_peer_credentials(stream: &UnixStream) -> StoreResult<u32> {
    let mut peer_euid: libc::uid_t = 0;
    let mut peer_egid: libc::gid_t = 0;
    let fd = stream.as_raw_fd();
    // SAFETY: `fd` is a valid open Unix domain socket owned by `stream`; `peer_euid` and
    // `peer_egid` are valid writable stack pointers for `getpeereid(2)`.
    let rc = unsafe { libc::getpeereid(fd, &raw mut peer_euid, &raw mut peer_egid) };
    if rc != 0 {
        let os_err = std::io::Error::last_os_error();
        return Err(StoreError::PeerAuthFailed {
            reason: format!("getpeereid failed: {os_err}"),
        });
    }
    let expected_euid = current_euid();
    check_peer_euid(peer_euid, expected_euid)?;
    Ok(peer_euid)
}

/// Dispatches a single raw JSON request frame against `store` and `config_dir`, returning
/// a newline-terminated JSON response inside a zeroizing buffer.
pub fn handle_raw_request<K: KeyProvider>(
    store: &TranscriptStore<K>,
    config_dir: &Path,
    vocab_mode: VocabLoadMode,
    raw: &[u8],
) -> Zeroizing<Vec<u8>> {
    if raw.len() > MAX_CONTROL_REQUEST_BYTES {
        return encode_error_line(
            "request_too_large",
            format!(
                "request frame size {} exceeds maximum {} bytes",
                raw.len(),
                MAX_CONTROL_REQUEST_BYTES
            ),
        );
    }

    let trimmed = trim_frame_line_endings(raw);
    if trimmed.is_empty() {
        return encode_error_line("invalid_request", "empty request frame".to_owned());
    }

    let request: ControlRequest = match serde_json::from_slice(trimmed) {
        Ok(req) => req,
        Err(err) => {
            return encode_error_line("invalid_request", format!("malformed request: {err}"));
        }
    };

    match request {
        ControlRequest::Status => match store.status_stats() {
            Ok((transcript_count, latest_updated_at_unix_ms)) => encode_ok_line(&StatusResponse {
                version: env!("CARGO_PKG_VERSION").to_owned(),
                protocol_version: CONTROL_PROTOCOL_VERSION,
                standalone: true,
                transcript_count,
                encrypted: true,
                latest_updated_at_unix_ms,
            }),
            Err(err) => encode_store_error_line(&err),
        },
        ControlRequest::ListTranscripts { offset, limit } => match store.list(offset, limit) {
            Ok(page) => encode_ok_line(&page),
            Err(err) => encode_store_error_line(&err),
        },
        ControlRequest::GetTranscript { id } => {
            if let Err(err) = validate_transcript_id(&id) {
                return encode_store_error_line(&err);
            }
            match store.load(&id) {
                Ok(Some(transcript)) => {
                    let markdown = render_transcript_markdown(&transcript);
                    let view = TranscriptViewResponse {
                        record: transcript.record.clone(),
                        updated_at_unix_ms: transcript.updated_at_unix_ms,
                        title: transcript.title.clone(),
                        app_context: transcript.app_context.clone(),
                        clean_text: transcript.clean_text.clone(),
                        markdown: (*markdown).clone(),
                    };
                    encode_ok_line(&view)
                }
                Ok(None) => encode_error_line("not_found", format!("transcript `{id}` not found")),
                Err(err) => encode_store_error_line(&err),
            }
        }
        ControlRequest::ListSnippets => {
            match load_snippets(config_dir, Some(store.key_provider()), vocab_mode) {
                Ok(snippets) => encode_ok_line(&SnippetsResponse { snippets }),
                Err(err) => encode_store_error_line(&err),
            }
        }
    }
}

/// Hardened opt-in Unix domain socket server exposing read-only transcript/snippet queries.
pub struct ControlSocketServer<K: KeyProvider> {
    listener: Option<UnixListener>,
    socket_path: PathBuf,
    store: Arc<TranscriptStore<K>>,
    config_dir: PathBuf,
    vocab_mode: VocabLoadMode,
    owns_socket_file: bool,
}

impl<K: KeyProvider + 'static> ControlSocketServer<K> {
    /// Binds `control.sock` ONLY when `config.mux_control_socket_enabled == true`.
    ///
    /// Returns `Ok(None)` without touching the filesystem when disabled (default).
    pub fn bind_if_enabled(
        config: &SpeakConfig,
        socket_path: impl AsRef<Path>,
        store: Arc<TranscriptStore<K>>,
        config_dir: PathBuf,
        vocab_mode: VocabLoadMode,
    ) -> StoreResult<Option<Self>> {
        if !config.mux_control_socket_enabled {
            return Ok(None);
        }

        let socket_ref = socket_path.as_ref();
        validate_non_tmp_dir(socket_ref)?;

        let parent = socket_ref.parent().ok_or_else(|| {
            StoreError::Core(OwoError::UnsafePath {
                reason: "control socket path must have a parent directory".to_owned(),
            })
        })?;
        let filename = socket_ref.file_name().ok_or_else(|| {
            StoreError::Core(OwoError::UnsafePath {
                reason: "control socket path must end in a filename".to_owned(),
            })
        })?;

        validate_non_tmp_dir(parent)?;
        let canonical_parent = ensure_private_dir(parent)?;
        validate_non_tmp_dir(&canonical_parent)?;

        let canonical_socket_path = validate_safe_subpath(&canonical_parent, Path::new(filename))?;
        remove_stale_socket_if_present(&canonical_socket_path)?;

        let listener = bind_private_unix_listener(&canonical_socket_path)?;

        Ok(Some(Self {
            listener: Some(listener),
            socket_path: canonical_socket_path,
            store,
            config_dir,
            vocab_mode,
            owns_socket_file: true,
        }))
    }

    /// Returns the canonical path of the bound Unix domain socket.
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Accepts, authenticates (`getpeereid()`), and serves one connection synchronously.
    pub fn accept_once(&self) -> StoreResult<()> {
        let listener = self.listener.as_ref().ok_or_else(|| StoreError::Io {
            context: "control socket listener unavailable",
            source: std::io::Error::new(ErrorKind::NotConnected, "listener already consumed"),
        })?;
        let (stream, _) = listener.accept().map_err(|source| StoreError::Io {
            context: "accept control socket connection",
            source,
        })?;
        serve_connection(stream, &self.store, &self.config_dir, self.vocab_mode)
    }

    /// Spawns a background accept loop until [`ControlSocketHandle::shutdown`] is called.
    pub fn spawn(mut self) -> StoreResult<ControlSocketHandle> {
        let listener = self.listener.take().ok_or_else(|| StoreError::Io {
            context: "spawn control socket server",
            source: std::io::Error::new(ErrorKind::NotConnected, "listener already consumed"),
        })?;
        self.owns_socket_file = false;

        let socket_path = self.socket_path.clone();
        let store = Arc::clone(&self.store);
        let config_dir = self.config_dir.clone();
        let vocab_mode = self.vocab_mode;
        let stop_flag = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop_flag);

        let worker = thread::Builder::new()
            .name("owo-control-sock".to_owned())
            .spawn(move || {
                for incoming in listener.incoming() {
                    if worker_stop.load(Ordering::Acquire) {
                        break;
                    }
                    match incoming {
                        Ok(stream) => {
                            let _ = serve_connection(stream, &store, &config_dir, vocab_mode);
                        }
                        Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                        Err(_) => {
                            if worker_stop.load(Ordering::Acquire) {
                                break;
                            }
                        }
                    }
                }
            })
            .map_err(|source| StoreError::Io {
                context: "spawn control socket accept thread",
                source,
            })?;

        Ok(ControlSocketHandle {
            socket_path,
            stop_flag,
            worker: Some(worker),
        })
    }
}

impl<K: KeyProvider> Drop for ControlSocketServer<K> {
    fn drop(&mut self) {
        self.listener = None;
        if self.owns_socket_file {
            remove_socket_file_best_effort(&self.socket_path);
        }
    }
}

/// Handle to a running background [`ControlSocketServer`] thread.
pub struct ControlSocketHandle {
    socket_path: PathBuf,
    stop_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl ControlSocketHandle {
    /// Returns the bound Unix domain socket path.
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Signals the accept loop to stop, joins the worker thread, and removes the socket file.
    pub fn shutdown(mut self) -> StoreResult<()> {
        self.stop_worker()?;
        remove_socket_file_best_effort(&self.socket_path);
        Ok(())
    }

    fn stop_worker(&mut self) -> StoreResult<()> {
        self.stop_flag.store(true, Ordering::Release);
        // Best-effort self-connect unblocks the blocking `accept()` syscall immediately.
        let _ = UnixStream::connect(&self.socket_path);
        if let Some(worker) = self.worker.take() {
            worker.join().map_err(|_| StoreError::LockPoisoned {
                context: "ControlSocketHandle::shutdown join",
            })?;
        }
        Ok(())
    }
}

impl Drop for ControlSocketHandle {
    fn drop(&mut self) {
        let _ = self.stop_worker();
        remove_socket_file_best_effort(&self.socket_path);
    }
}

/// Thin local Unix domain socket client for sending bounded queries to `control.sock`.
pub struct ControlSocketClient;

impl ControlSocketClient {
    /// Sends raw request bytes to `socket_path` and reads a bounded zeroizing response.
    pub fn send_raw(socket_path: &Path, payload: &[u8]) -> StoreResult<Zeroizing<Vec<u8>>> {
        validate_non_tmp_dir(socket_path)?;
        if let Some(parent) = socket_path.parent()
            && !parent.as_os_str().is_empty()
        {
            validate_non_tmp_dir(parent)?;
            if let Ok(canonical_parent) = fs::canonicalize(parent) {
                validate_non_tmp_dir(&canonical_parent)?;
            }
        }
        let meta = fs::symlink_metadata(socket_path).map_err(|source| StoreError::Io {
            context: "inspect control socket path before connect",
            source,
        })?;
        if meta.file_type().is_symlink() {
            return Err(StoreError::Core(OwoError::SymlinkRejected {
                path: socket_path.to_path_buf(),
            }));
        }
        if !meta.file_type().is_socket() {
            return Err(StoreError::Core(OwoError::UnsafePath {
                reason: format!("expected Unix socket at `{}`", socket_path.display()),
            }));
        }

        let mut stream = UnixStream::connect(socket_path).map_err(|source| StoreError::Io {
            context: "connect to control socket",
            source,
        })?;
        stream
            .set_read_timeout(Some(CONTROL_SOCKET_IO_TIMEOUT))
            .map_err(|source| StoreError::Io {
                context: "set control client read timeout",
                source,
            })?;
        stream
            .set_write_timeout(Some(CONTROL_SOCKET_IO_TIMEOUT))
            .map_err(|source| StoreError::Io {
                context: "set control client write timeout",
                source,
            })?;

        stream.write_all(payload).map_err(|source| StoreError::Io {
            context: "write control socket request",
            source,
        })?;
        stream.flush().map_err(|source| StoreError::Io {
            context: "flush control socket request",
            source,
        })?;
        let _ = stream.shutdown(Shutdown::Write);

        let mut response = Zeroizing::new(Vec::new());
        let mut chunk = Zeroizing::new([0_u8; READ_CHUNK_BYTES]);
        loop {
            match stream.read(&mut *chunk) {
                Ok(0) => break,
                Ok(n) => {
                    let next_len = response.len().checked_add(n).ok_or(StoreError::Core(
                        OwoError::ArithmeticOverflow {
                            context: "control socket response length",
                        },
                    ))?;
                    if next_len > MAX_CONTROL_RESPONSE_BYTES {
                        return Err(StoreError::LimitExceeded {
                            field: "control_response",
                            actual: next_len,
                            max: MAX_CONTROL_RESPONSE_BYTES,
                        });
                    }
                    response.extend_from_slice(&chunk[..n]);
                }
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(source) => {
                    return Err(StoreError::Io {
                        context: "read control socket response",
                        source,
                    });
                }
            }
        }
        Ok(response)
    }

    /// Serializes `request` as JSON and returns the raw zeroizing JSON response bytes.
    pub fn request(
        socket_path: &Path,
        request: &ControlRequest,
    ) -> StoreResult<Zeroizing<Vec<u8>>> {
        let mut payload = Zeroizing::new(Vec::with_capacity(256));
        serde_json::to_writer(&mut *payload, request).map_err(|err| StoreError::Serialization {
            context: "control socket request",
            message: err.to_string(),
        })?;
        payload.push(b'\n');
        Self::send_raw(socket_path, &payload)
    }
}

/// RAII guard restoring the previous process umask on drop.
struct UmaskGuard {
    previous: libc::mode_t,
}

impl UmaskGuard {
    fn apply(mask: libc::mode_t) -> Self {
        // SAFETY: `libc::umask` is always safe to call; callers hold `UMASK_LOCK` to serialize
        // process-wide umask updates and restore the prior value deterministically on drop.
        let previous = unsafe { libc::umask(mask) };
        Self { previous }
    }
}

impl Drop for UmaskGuard {
    fn drop(&mut self) {
        // SAFETY: Restores the exact `mode_t` previously returned by `libc::umask`.
        unsafe {
            let _ = libc::umask(self.previous);
        }
    }
}

/// Binds a `0600` Unix domain socket under a serialized `umask(0o077)` and verifies its metadata.
fn bind_private_unix_listener(socket_path: &Path) -> StoreResult<UnixListener> {
    let _umask_lock = UMASK_LOCK.lock().map_err(|_| StoreError::LockPoisoned {
        context: "control socket umask guard",
    })?;
    let _umask_guard = UmaskGuard::apply(0o077);

    let listener = UnixListener::bind(socket_path).map_err(|source| StoreError::Io {
        context: "bind control Unix domain socket",
        source,
    })?;

    if let Err(source) = fs::set_permissions(socket_path, Permissions::from_mode(PRIVATE_FILE_MODE))
    {
        drop(listener);
        remove_socket_file_best_effort(socket_path);
        return Err(StoreError::Io {
            context: "set 0600 permissions on control socket",
            source,
        });
    }

    let meta = fs::symlink_metadata(socket_path).map_err(|source| {
        remove_socket_file_best_effort(socket_path);
        StoreError::Io {
            context: "verify bound control socket metadata",
            source,
        }
    })?;
    let mode = meta.permissions().mode() & POSIX_MODE_MASK;
    if meta.file_type().is_symlink() || !meta.file_type().is_socket() {
        drop(listener);
        return Err(StoreError::Core(OwoError::UnsafePath {
            reason: format!(
                "bound path `{}` is not a non-symlink Unix socket",
                socket_path.display()
            ),
        }));
    }
    if meta.uid() != current_euid() || mode != PRIVATE_FILE_MODE {
        drop(listener);
        remove_socket_file_best_effort(socket_path);
        return Err(StoreError::Core(OwoError::InsecurePermissions {
            path: socket_path.to_path_buf(),
            mode,
        }));
    }

    Ok(listener)
}

/// Removes an existing owned stale socket at `socket_path`, failing closed on symlinks or regular files.
fn remove_stale_socket_if_present(socket_path: &Path) -> StoreResult<()> {
    match fs::symlink_metadata(socket_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(StoreError::Core(OwoError::SymlinkRejected {
                    path: socket_path.to_path_buf(),
                }));
            }
            if !meta.file_type().is_socket() {
                return Err(StoreError::Core(OwoError::UnsafePath {
                    reason: format!(
                        "refusing to overwrite non-socket file at `{}`",
                        socket_path.display()
                    ),
                }));
            }
            if meta.uid() != current_euid() {
                return Err(StoreError::Core(OwoError::InsecurePermissions {
                    path: socket_path.to_path_buf(),
                    mode: meta.permissions().mode() & POSIX_MODE_MASK,
                }));
            }
            fs::remove_file(socket_path).map_err(|source| StoreError::Io {
                context: "remove stale control socket",
                source,
            })?;
            Ok(())
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(source) => Err(StoreError::Io {
            context: "inspect existing control socket path",
            source,
        }),
    }
}

/// Best-effort cleanup removing `socket_path` only when it is a non-symlink Unix socket.
fn remove_socket_file_best_effort(socket_path: &Path) {
    if let Ok(meta) = fs::symlink_metadata(socket_path)
        && !meta.file_type().is_symlink()
        && meta.file_type().is_socket()
    {
        let _ = fs::remove_file(socket_path);
    }
}

/// Authenticates an accepted peer via `getpeereid()` BEFORE reading payload bytes,
/// reads one bounded request frame, and writes the structured JSON response.
fn serve_connection<K: KeyProvider>(
    mut stream: UnixStream,
    store: &TranscriptStore<K>,
    config_dir: &Path,
    vocab_mode: VocabLoadMode,
) -> StoreResult<()> {
    stream
        .set_read_timeout(Some(CONTROL_SOCKET_IO_TIMEOUT))
        .map_err(|source| StoreError::Io {
            context: "set control server read timeout",
            source,
        })?;
    stream
        .set_write_timeout(Some(CONTROL_SOCKET_IO_TIMEOUT))
        .map_err(|source| StoreError::Io {
            context: "set control server write timeout",
            source,
        })?;

    // Mandatory peer authentication BEFORE reading any payload bytes.
    verify_peer_credentials(&stream)?;

    let response = match read_bounded_request_frame(&mut stream) {
        Ok(frame) => handle_raw_request(store, config_dir, vocab_mode, &frame),
        Err(StoreError::RequestTooLarge {
            actual_bytes,
            max_bytes,
        }) => encode_error_line(
            "request_too_large",
            format!("request frame size {actual_bytes} exceeds maximum {max_bytes} bytes"),
        ),
        Err(err) => return Err(err),
    };

    stream
        .write_all(&response)
        .map_err(|source| StoreError::Io {
            context: "write control socket response",
            source,
        })?;
    stream.flush().map_err(|source| StoreError::Io {
        context: "flush control socket response",
        source,
    })?;
    let _ = stream.shutdown(Shutdown::Both);
    Ok(())
}

/// Reads at most `MAX_CONTROL_REQUEST_BYTES` bytes (stopping at `\n` or EOF) into a zeroizing buffer.
fn read_bounded_request_frame(stream: &mut UnixStream) -> StoreResult<Zeroizing<Vec<u8>>> {
    let mut frame = Zeroizing::new(Vec::new());
    let mut chunk = Zeroizing::new([0_u8; READ_CHUNK_BYTES]);

    loop {
        match stream.read(&mut *chunk) {
            Ok(0) => break,
            Ok(n) => {
                let slice = &chunk[..n];
                if let Some(nl_pos) = slice.iter().position(|&b| b == b'\n') {
                    let next_len = frame.len().checked_add(nl_pos).ok_or(StoreError::Core(
                        OwoError::ArithmeticOverflow {
                            context: "control request frame length",
                        },
                    ))?;
                    if next_len > MAX_CONTROL_REQUEST_BYTES {
                        return Err(StoreError::RequestTooLarge {
                            actual_bytes: next_len,
                            max_bytes: MAX_CONTROL_REQUEST_BYTES,
                        });
                    }
                    frame.extend_from_slice(&slice[..nl_pos]);
                    break;
                }
                let next_len = frame.len().checked_add(n).ok_or(StoreError::Core(
                    OwoError::ArithmeticOverflow {
                        context: "control request frame length",
                    },
                ))?;
                if next_len > MAX_CONTROL_REQUEST_BYTES {
                    return Err(StoreError::RequestTooLarge {
                        actual_bytes: next_len,
                        max_bytes: MAX_CONTROL_REQUEST_BYTES,
                    });
                }
                frame.extend_from_slice(slice);
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(source) => {
                return Err(StoreError::Io {
                    context: "read control socket request frame",
                    source,
                });
            }
        }
    }

    Ok(frame)
}

fn trim_frame_line_endings(mut raw: &[u8]) -> &[u8] {
    while let Some((&last, rest)) = raw.split_last() {
        if last == b'\n' || last == b'\r' {
            raw = rest;
        } else {
            break;
        }
    }
    raw
}

fn encode_ok_line<T: Serialize>(data: &T) -> Zeroizing<Vec<u8>> {
    let envelope = ControlResponse::Ok { ok: true, data };
    let mut bytes = Zeroizing::new(Vec::with_capacity(1024));
    match serde_json::to_writer(&mut *bytes, &envelope) {
        Ok(()) => {
            bytes.push(b'\n');
            bytes
        }
        Err(err) => encode_error_line("serialization_error", err.to_string()),
    }
}

fn encode_error_line(code: &str, message: String) -> Zeroizing<Vec<u8>> {
    let envelope: ControlResponse<()> = ControlResponse::Err {
        ok: false,
        error: ControlErrorBody {
            code: code.to_owned(),
            message,
        },
    };
    let mut bytes = serde_json::to_vec(&envelope).unwrap_or_else(|_| {
        b"{\"ok\":false,\"error\":{\"code\":\"internal_error\",\"message\":\"failed to encode error\"}}"
            .to_vec()
    });
    bytes.push(b'\n');
    Zeroizing::new(bytes)
}

fn encode_store_error_line(err: &StoreError) -> Zeroizing<Vec<u8>> {
    let code = match err {
        StoreError::InvalidTranscriptId { .. } => "invalid_transcript_id",
        StoreError::TranscriptNotFound { .. } => "not_found",
        StoreError::InvalidPagination { .. } => "invalid_pagination",
        StoreError::RequestTooLarge { .. } => "request_too_large",
        StoreError::MissingMasterKey => "missing_master_key",
        StoreError::RecordIdMismatch { .. } => "record_id_mismatch",
        StoreError::LimitExceeded { .. } => "limit_exceeded",
        StoreError::Core(
            OwoError::DecryptionFailed
            | OwoError::InvalidEnvelope { .. }
            | OwoError::UnsupportedFormatVersion { .. },
        ) => "crypto_error",
        StoreError::Core(
            OwoError::SymlinkRejected { .. }
            | OwoError::InsecurePermissions { .. }
            | OwoError::UnsafePath { .. }
            | OwoError::PathEscapesRoot { .. },
        ) => "security_error",
        _ => "store_error",
    };
    encode_error_line(code, err.to_string())
}

fn current_euid() -> u32 {
    // SAFETY: `geteuid(2)` takes no arguments, has no preconditions, and never fails.
    unsafe { libc::geteuid() }
}
