//! TDD tests for `owo_store::control_socket` `getpeereid()` + `LOCAL_PEERTOKEN`-authenticated IPC.

use std::fs::{self, Permissions};
use std::io::ErrorKind;
use std::os::unix::fs::{FileTypeExt, PermissionsExt, symlink};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use owo_core::{
    DictionaryEntry, InMemoryKeyProvider, OwoError, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE,
    SessionMode, SnippetEntry, SpeakConfig, SpeakerLabel, ToneProfile, TranscriptRecord,
    TranscriptSegment, atomic_write_private,
};
use owo_store::{
    CONTROL_PROTOCOL_SEMVER, CONTROL_PROTOCOL_VERSION, ControlErrorBody, ControlPipeMessage,
    ControlRequest, ControlResponse, ControlSocketClient, ControlSocketServer,
    DictationActionResponse, DictionaryResponse, MAX_CONTROL_REQUEST_BYTES, MeetingActionResponse,
    PeerCredentials, PermissionOpenSettingsResponse, PermissionRequestAction,
    PermissionRequestResponse, PermissionsStatusResponse, ServicePermissionKind, ServiceRpcRequest,
    ServiceRpcResponse, ServiceSettingsPane, SettingsResponse, SnippetsResponse, StatusResponse,
    StoreError, StoredTranscript, ThemeSetResponse, TranscriptAppContext, TranscriptCopyResponse,
    TranscriptFlagResponse, TranscriptPage, TranscriptStore, TranscriptViewResponse,
    check_peer_audit_token, check_peer_euid, save_dictionary_encrypted, save_snippets_encrypted,
    verify_peer_credentials,
};
use zeroize::Zeroizing;

/// Per-process counter that keeps every [`ShortTestDir`] path unique across parallel tests.
static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Short test directory under the per-user temp dir, so socket paths stay inside macOS's
/// 104-byte `sun_path` limit whatever the length of `CARGO_TARGET_DIR`.
struct ShortTestDir {
    /// The `0700` directory; removed on drop.
    path: PathBuf,
}

impl ShortTestDir {
    /// Creates a fresh `0700` directory `owo-s-<tag>-<pid>-<n>` under `std::env::temp_dir()`,
    /// replacing any leftover from an earlier run. Fails closed when that root is group- or
    /// world-writable (such as `/tmp`), or with the underlying I/O error.
    fn new(tag: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let base = std::env::temp_dir();
        if fs::metadata(&base)?.permissions().mode() & 0o022 != 0 {
            return Err(format!("temp dir {} is group/world-writable", base.display()).into());
        }
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = base.join(format!("owo-s-{tag}-{pid}-{id}"));
        if path.exists() {
            fs::remove_dir_all(&path)?;
        }
        fs::create_dir_all(&path)?;
        fs::set_permissions(&path, Permissions::from_mode(PRIVATE_DIR_MODE))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ShortTestDir {
    fn drop(&mut self) {
        if let Err(err) = fs::set_permissions(&self.path, Permissions::from_mode(0o700))
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "owo-store test: failed to restore permissions on {}: {err}",
                self.path.display()
            );
        }
        if let Err(err) = fs::remove_dir_all(&self.path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "owo-store test: failed to remove {}: {err}",
                self.path.display()
            );
        }
    }
}

/// Tries a read-only query this many times before a timeout fails the test.
const QUERY_ATTEMPTS: usize = 3;

/// Runs `query`, running it again when it fails on the 2 s socket timeout (`WouldBlock`) or
/// `EINTR`, or gets no bytes (the server hit its own timeout and hung up), up to
/// [`QUERY_ATTEMPTS`] times.
///
/// Under memory pressure the process can stall past the timeout, which a protocol test must not
/// read as a wrong answer; every query here is read-only, so a resend is safe. Returns the last
/// result.
fn retry_timeouts(
    mut query: impl FnMut() -> Result<Zeroizing<Vec<u8>>, StoreError>,
) -> Result<Zeroizing<Vec<u8>>, StoreError> {
    let mut attempt = 1;
    loop {
        match query() {
            Err(StoreError::Io { ref source, .. })
                if attempt < QUERY_ATTEMPTS
                    && matches!(
                        source.kind(),
                        ErrorKind::WouldBlock | ErrorKind::Interrupted
                    ) =>
            {
                attempt += 1;
            }
            Ok(ref response) if response.is_empty() && attempt < QUERY_ATTEMPTS => attempt += 1,
            result => return result,
        }
    }
}

/// [`ControlSocketClient::request`] through [`retry_timeouts`].
fn request(path: &Path, req: &ControlRequest) -> Result<Zeroizing<Vec<u8>>, StoreError> {
    retry_timeouts(|| ControlSocketClient::request(path, req))
}

/// [`ControlSocketClient::send_raw`] through [`retry_timeouts`].
fn send_raw(path: &Path, payload: &[u8]) -> Result<Zeroizing<Vec<u8>>, StoreError> {
    retry_timeouts(|| ControlSocketClient::send_raw(path, payload))
}

/// Builds a two-segment meeting transcript `id` created at `ts` ms, titled `title`, in a
/// Terminal app context. Fails if `StoredTranscript::new` rejects the record.
fn sample_transcript(id: &str, ts: u64, title: &str) -> Result<StoredTranscript, StoreError> {
    let record = TranscriptRecord {
        record_id: id.to_owned(),
        mode: SessionMode::Meeting,
        created_at_unix_ms: ts,
        host_time_ns: ts.saturating_mul(1_000_000),
        segments: vec![
            TranscriptSegment {
                speaker: SpeakerLabel::Me,
                start_ms: 500,
                end_ms: 1_500,
                host_time_ns: 500_000_000,
                text: format!("Hello from {id}."),
            },
            TranscriptSegment {
                speaker: SpeakerLabel::Others,
                start_ms: 2_000,
                end_ms: 3_500,
                host_time_ns: 2_000_000_000,
                text: "Copy that.".to_owned(),
            },
        ],
    };
    StoredTranscript::new(
        record,
        ts,
        Some(title.to_owned()),
        Some(TranscriptAppContext {
            bundle_id: "com.apple.Terminal".to_owned(),
            app_name: "Terminal".to_owned(),
            tone: ToneProfile::Technical,
        }),
        format!("Hello from {id}. Copy that."),
    )
}

/// Explicitly opting out (`meetings.control_socket_enabled = false`) leaves the socket off:
/// `bind_if_enabled` returns `None` and creates neither the socket nor its parent dir.
#[test]
fn control_socket_opt_out_binds_nothing() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = ShortTestDir::new("off")?;
    let store = Arc::new(TranscriptStore::open(
        fixture.path().join("t"),
        InMemoryKeyProvider::new(),
    )?);
    let socket_path = fixture.path().join("nope/control.sock");
    let mut cfg = SpeakConfig::default();
    assert!(cfg.meetings.control_socket_enabled);
    cfg.meetings.control_socket_enabled = false;

    let bound = ControlSocketServer::bind_if_enabled(
        &cfg,
        &socket_path,
        store,
        fixture.path().join("vault"),
        fixture.path().join("cfg"),
    )?;
    assert!(bound.is_none());
    assert!(!socket_path.exists());
    assert!(!fixture.path().join("nope").exists());
    Ok(())
}

/// Peer euid checks, then socket path hardening: `/tmp`, a group-writable parent, a symlink
/// and a regular file at the socket path must all fail closed.
#[test]
fn peer_euid_verification_and_socket_hardening() -> Result<(), Box<dyn std::error::Error>> {
    check_peer_euid(501, 501)?;
    assert!(matches!(
        check_peer_euid(502, 501),
        Err(StoreError::PeerUidMismatch {
            peer_euid: 502,
            expected_euid: 501
        })
    ));

    let (a, _b) = UnixStream::pair()?;
    let peer: PeerCredentials = verify_peer_credentials(&a)?;
    // SAFETY: `geteuid` takes no arguments and never fails.
    let expected_uid = unsafe { libc::geteuid() };
    assert_eq!(peer.euid, expected_uid);
    assert_eq!(peer.pid, i32::try_from(std::process::id())?);
    assert_ne!(peer.audit_token, [u32::MAX; 8]);
    assert_ne!(peer.audit_token, [0; 8]);

    let verified = check_peer_audit_token(peer.audit_token, expected_uid)?;
    assert_eq!(verified, peer);

    let other_uid = expected_uid.wrapping_add(1);
    assert!(matches!(
        check_peer_audit_token(peer.audit_token, other_uid),
        Err(StoreError::PeerUidMismatch {
            peer_euid,
            expected_euid,
        }) if peer_euid == expected_uid && expected_euid == other_uid
    ));

    assert!(matches!(
        check_peer_audit_token([u32::MAX; 8], expected_uid),
        Err(StoreError::PeerAuthFailed { .. })
    ));
    assert!(matches!(
        check_peer_audit_token([0; 8], expected_uid),
        Err(StoreError::PeerAuthFailed { .. })
    ));

    /// Word index of the peer PID in XNU's `audit_token_t` (`val[5]`).
    const AUDIT_TOKEN_PID_WORD_INDEX: usize = 5;
    let mut bad_pid_token = peer.audit_token;
    bad_pid_token[AUDIT_TOKEN_PID_WORD_INDEX] = 0;
    assert!(matches!(
        check_peer_audit_token(bad_pid_token, expected_uid),
        Err(StoreError::PeerAuthFailed { .. })
    ));
    bad_pid_token[AUDIT_TOKEN_PID_WORD_INDEX] = (-1_i32) as u32;
    assert!(matches!(
        check_peer_audit_token(bad_pid_token, expected_uid),
        Err(StoreError::PeerAuthFailed { .. })
    ));

    let fixture = ShortTestDir::new("hard")?;
    let store = Arc::new(TranscriptStore::open(
        fixture.path().join("t"),
        InMemoryKeyProvider::new(),
    )?);
    let enabled = SpeakConfig::default();

    assert!(matches!(
        ControlSocketServer::bind_if_enabled(
            &enabled,
            Path::new("/tmp/owo-bad.sock"),
            Arc::clone(&store),
            fixture.path().join("vault"),
            fixture.path().join("cfg"),
        ),
        Err(StoreError::Core(OwoError::UnsafePath { .. }))
    ));

    // 0o720 is group-writable: another user in the group could swap the socket.
    let bad_parent = fixture.path().join("w");
    fs::create_dir(&bad_parent)?;
    fs::set_permissions(&bad_parent, Permissions::from_mode(0o720))?;
    assert!(matches!(
        ControlSocketServer::bind_if_enabled(
            &enabled,
            bad_parent.join("c.sock"),
            Arc::clone(&store),
            fixture.path().join("vault"),
            fixture.path().join("cfg"),
        ),
        Err(StoreError::Core(OwoError::InsecurePermissions {
            mode: 0o720,
            ..
        }))
    ));

    let decoy = fixture.path().join("decoy");
    fs::write(&decoy, b"x")?;
    let sym_sock = fixture.path().join("sym.sock");
    symlink(&decoy, &sym_sock)?;
    assert!(matches!(
        ControlSocketServer::bind_if_enabled(
            &enabled,
            &sym_sock,
            Arc::clone(&store),
            fixture.path().join("vault"),
            fixture.path().join("cfg"),
        ),
        Err(StoreError::Core(OwoError::SymlinkRejected { .. }))
    ));

    // A regular file at the socket path must be rejected, never unlinked.
    let reg_sock = fixture.path().join("reg.sock");
    fs::write(&reg_sock, b"keep-me")?;
    assert!(matches!(
        ControlSocketServer::bind_if_enabled(
            &enabled,
            &reg_sock,
            Arc::clone(&store),
            fixture.path().join("vault"),
            fixture.path().join("cfg"),
        ),
        Err(StoreError::Core(OwoError::UnsafePath { .. }))
    ));
    assert_eq!(fs::read(&reg_sock)?, b"keep-me");

    Ok(())
}

/// A bound `0600` socket answers every v1 read query (status, transcript list and view, snippets,
/// dictionary, settings). Bad ids, mutation verbs, malformed JSON, an oversized request, a missing
/// transcript and a zero page size each get their own error code without wedging the server; a
/// request of exactly `MAX_CONTROL_REQUEST_BYTES` still succeeds. Shutdown, and dropping a
/// one-shot `accept_once` server, both remove the socket file. Every query goes through
/// [`retry_timeouts`], so a machine stall past the 2 s socket timeout is not a failure.
#[test]
fn control_socket_end_to_end_read_only_queries_and_error_handling()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = ShortTestDir::new("e2e")?;
    let store_dir = fixture.path().join("t");
    let cfg_dir = fixture.path().join("c");
    let sock_path = fixture.path().join("c.sock");

    let store = Arc::new(TranscriptStore::open(
        &store_dir,
        InMemoryKeyProvider::new(),
    )?);
    store.save(&sample_transcript("rec-1", 1_000, "First")?)?;
    store.save(&sample_transcript("rec-2", 2_000, "Second")?)?;
    save_snippets_encrypted(
        &cfg_dir,
        store.key_provider(),
        &[SnippetEntry::new(
            "standup link",
            "https://example.invalid/standup",
        )?],
    )?;
    save_dictionary_encrypted(
        &cfg_dir,
        store.key_provider(),
        &[DictionaryEntry::new(
            "CoreML",
            vec!["core ml".to_owned()],
            true,
        )?],
    )?;

    let cfg = SpeakConfig::default();
    let speak_toml_bytes = toml::to_string_pretty(&cfg)?;
    atomic_write_private(
        fixture.path(),
        Path::new("speak.toml"),
        speak_toml_bytes.as_bytes(),
    )?;

    let server = ControlSocketServer::bind_if_enabled(
        &cfg,
        &sock_path,
        Arc::clone(&store),
        cfg_dir,
        fixture.path().to_path_buf(),
    )?
    .ok_or("expected enabled control socket server")?;

    let sock_meta = fs::symlink_metadata(server.socket_path())?;
    assert!(sock_meta.file_type().is_socket());
    assert_eq!(sock_meta.permissions().mode() & 0o777, PRIVATE_FILE_MODE);

    let handle = server.spawn()?;
    let bound_path = handle.socket_path().to_path_buf();

    let raw_status = request(&bound_path, &ControlRequest::Status)?;
    let status_resp: ControlResponse<StatusResponse> = serde_json::from_slice(&raw_status)?;
    assert_eq!(
        status_resp,
        ControlResponse::Ok {
            ok: true,
            data: StatusResponse {
                version: env!("CARGO_PKG_VERSION").to_owned(),
                protocol_version: CONTROL_PROTOCOL_VERSION,
                protocol_semver: Some(CONTROL_PROTOCOL_SEMVER.to_owned()),
                standalone: true,
                transcript_count: 2,
                encrypted: true,
                latest_updated_at_unix_ms: 2_000,
                live_state: None,
                active_profile: None,
                asr_flavor: None,
                cleanup_backend: None,
                active_repo: None,
            }
        }
    );

    let raw_list = request(
        &bound_path,
        &ControlRequest::ListTranscripts {
            offset: 0,
            limit: 1,
        },
    )?;
    let list_resp: ControlResponse<TranscriptPage> = serde_json::from_slice(&raw_list)?;
    match list_resp {
        ControlResponse::Ok { ok: true, data } => {
            assert_eq!(data.total, 2);
            assert_eq!(data.transcripts.len(), 1);
            assert_eq!(data.transcripts[0].id, "rec-2");
        }
        other => return Err(format!("unexpected list_transcripts response: {other:?}").into()),
    }

    let raw_get = request(
        &bound_path,
        &ControlRequest::GetTranscript {
            id: "rec-1".to_owned(),
        },
    )?;
    let get_resp: ControlResponse<TranscriptViewResponse> = serde_json::from_slice(&raw_get)?;
    match get_resp {
        ControlResponse::Ok { ok: true, data } => {
            assert_eq!(data.record.record_id, "rec-1");
            assert_eq!(data.title.as_deref(), Some("First"));
            assert!(data.markdown.contains("[00:00.5] Me: Hello from rec-1."));
            assert!(data.markdown.contains("[00:02.0] Others: Copy that."));
        }
        other => return Err(format!("unexpected get_transcript response: {other:?}").into()),
    }

    let raw_snip = request(&bound_path, &ControlRequest::ListSnippets)?;
    let snip_resp: ControlResponse<SnippetsResponse> = serde_json::from_slice(&raw_snip)?;
    match snip_resp {
        ControlResponse::Ok { ok: true, data } => {
            assert_eq!(data.snippets.len(), 1);
            assert_eq!(data.snippets[0].trigger, "standup link");
            assert_eq!(data.snippets[0].payload, "https://example.invalid/standup");
        }
        other => return Err(format!("unexpected list_snippets response: {other:?}").into()),
    }

    let raw_dict = request(&bound_path, &ControlRequest::ListDictionary)?;
    let dict_resp: ControlResponse<DictionaryResponse> = serde_json::from_slice(&raw_dict)?;
    match dict_resp {
        ControlResponse::Ok { ok: true, data } => {
            assert_eq!(data.entries.len(), 1);
            assert_eq!(data.entries[0].canonical, "CoreML");
            assert_eq!(data.entries[0].phonetic_aliases, vec!["core ml"]);
            assert!(data.entries[0].case_sensitive);
        }
        other => return Err(format!("unexpected list_dictionary response: {other:?}").into()),
    }

    let raw_settings = request(&bound_path, &ControlRequest::GetSettings)?;
    let settings_resp: ControlResponse<SettingsResponse> = serde_json::from_slice(&raw_settings)?;
    match settings_resp {
        ControlResponse::Ok { ok: true, data } => {
            assert_eq!(data.config.schema_version, 1);
            assert!(data.config.meetings.control_socket_enabled);
            assert!(data.config.cleanup.anti_chatbot_guard);
        }
        other => return Err(format!("unexpected get_settings response: {other:?}").into()),
    }

    for bad_id in ["../etc", "a/b", "index", "bad\u{0007}id"] {
        let raw_err = request(
            &bound_path,
            &ControlRequest::GetTranscript {
                id: bad_id.to_owned(),
            },
        )?;
        let err_resp: ControlResponse<serde_json::Value> = serde_json::from_slice(&raw_err)?;
        assert!(
            matches!(
                err_resp,
                ControlResponse::Err {
                    ok: false,
                    ref error
                } if error.code == "invalid_transcript_id"
            ),
            "expected invalid_transcript_id for `{bad_id:?}`, got {err_resp:?}"
        );
    }

    // Strict verb allowlist: disallowed verbs (delete/exec) must fail closed like malformed JSON.
    for bad_payload in [
        br#"{"op":"delete_transcript","id":"rec-1"}"#.as_slice(),
        br#"{"op":"exec","cmd":"id"}"#.as_slice(),
        b"{not valid json".as_slice(),
        b"".as_slice(),
    ] {
        let raw_err = send_raw(&bound_path, bad_payload)?;
        let err_resp: ControlResponse<serde_json::Value> = serde_json::from_slice(&raw_err)?;
        assert!(
            matches!(
                err_resp,
                ControlResponse::Err {
                    ok: false,
                    ref error
                } if error.code == "invalid_request"
            ),
            "expected invalid_request, got {err_resp:?}"
        );
    }

    let prefix = b"{\"op\":\"status\"";
    let suffix = b"}";
    let pad_len = MAX_CONTROL_REQUEST_BYTES - prefix.len() - suffix.len();
    let mut exact_limit = Vec::with_capacity(MAX_CONTROL_REQUEST_BYTES);
    exact_limit.extend_from_slice(prefix);
    exact_limit.resize(prefix.len() + pad_len, b' ');
    exact_limit.extend_from_slice(suffix);
    assert_eq!(exact_limit.len(), MAX_CONTROL_REQUEST_BYTES);
    let raw_exact = send_raw(&bound_path, &exact_limit)?;
    let exact_resp: ControlResponse<StatusResponse> = serde_json::from_slice(&raw_exact)?;
    assert!(matches!(exact_resp, ControlResponse::Ok { ok: true, .. }));

    let oversized = vec![b'x'; MAX_CONTROL_REQUEST_BYTES + 1];
    let raw_big = send_raw(&bound_path, &oversized)?;
    let big_resp: ControlResponse<serde_json::Value> = serde_json::from_slice(&raw_big)?;
    assert!(matches!(
        big_resp,
        ControlResponse::Err {
            ok: false,
            ref error
        } if error.code == "request_too_large"
    ));

    let raw_missing = request(
        &bound_path,
        &ControlRequest::GetTranscript {
            id: "does-not-exist".to_owned(),
        },
    )?;
    let missing_resp: ControlResponse<serde_json::Value> = serde_json::from_slice(&raw_missing)?;
    assert!(matches!(
        missing_resp,
        ControlResponse::Err {
            ok: false,
            ref error
        } if error.code == "not_found"
    ));

    let raw_bad_page = request(
        &bound_path,
        &ControlRequest::ListTranscripts {
            offset: 0,
            limit: 0,
        },
    )?;
    let bad_page_resp: ControlResponse<serde_json::Value> = serde_json::from_slice(&raw_bad_page)?;
    assert!(matches!(
        bad_page_resp,
        ControlResponse::Err {
            ok: false,
            ref error
        } if error.code == "invalid_pagination"
    ));

    // The error probes above must not have wedged the server.
    let raw_after = request(&bound_path, &ControlRequest::Status)?;
    let after_resp: ControlResponse<StatusResponse> = serde_json::from_slice(&raw_after)?;
    assert!(matches!(after_resp, ControlResponse::Ok { ok: true, .. }));

    handle.shutdown()?;
    assert!(!bound_path.exists());

    let sync_sock = fixture.path().join("sync.sock");
    let sync_server = ControlSocketServer::bind_if_enabled(
        &cfg,
        &sync_sock,
        Arc::clone(&store),
        fixture.path().join("c"),
        fixture.path().to_path_buf(),
    )?
    .ok_or("expected sync control socket server")?;
    let sync_bound = sync_server.socket_path().to_path_buf();
    let sync_raw = retry_timeouts(|| {
        let bound = sync_bound.clone();
        let client_thread = std::thread::spawn(move || {
            ControlSocketClient::request(&bound, &ControlRequest::Status)
        });
        let served = sync_server.accept_once();
        let reply = client_thread.join().map_err(|_| StoreError::Io {
            context: "join sync control client thread",
            source: std::io::Error::other("client thread panicked"),
        })??;
        served.map(|()| reply)
    })?;
    let sync_resp: ControlResponse<StatusResponse> = serde_json::from_slice(&sync_raw)?;
    assert!(matches!(sync_resp, ControlResponse::Ok { ok: true, .. }));
    let cleanup_path = sync_server.socket_path().to_path_buf();
    drop(sync_server);
    assert!(!cleanup_path.exists());

    Ok(())
}

/// Protocol v2: a pipe `StateUpdate` shows in `status`, `get_latest_dictation` skips a newer
/// meeting, and the feedback summary gives counts without trace text. Watchers cap at
/// `MAX_WATCH_EVENT_CLIENTS` (the next gets `too_many_clients`), all receive a piped event, and a
/// dropped watcher's slot is reclaimed.
#[test]
fn control_socket_v2_queries_live_state_pipe_and_bounded_watch_events()
-> Result<(), Box<dyn std::error::Error>> {
    use std::io::{BufRead, BufReader};
    use std::time::{Duration, Instant};

    use owo_core::{DictionaryEntry, FeedbackSettings};
    use owo_store::{
        ControlEvent, ControlLiveState, ControlPipeMessage, DictionaryResponse,
        FEEDBACK_SCHEMA_VERSION, FeedbackSecurityContext, FeedbackStore, FeedbackSummaryResponse,
        FeedbackTrace, InjectionOutcomeKind, LatestDictationResponse, MAX_WATCH_EVENT_CLIENTS,
        StageLatenciesMs, save_dictionary_encrypted,
    };

    let fixture = ShortTestDir::new("v2")?;
    let store_dir = fixture.path().join("t");
    let cfg_dir = fixture.path().join("c");
    let fb_dir = fixture.path().join("fb");
    let sock_path = fixture.path().join("v2.sock");

    let store = Arc::new(TranscriptStore::open(
        &store_dir,
        InMemoryKeyProvider::new(),
    )?);
    // An older dictation and a newer meeting: get_latest_dictation must skip the meeting.
    let dict_record = TranscriptRecord {
        record_id: "dict-100".to_owned(),
        mode: SessionMode::Dictation,
        created_at_unix_ms: 1_500,
        host_time_ns: 1_500_000,
        segments: vec![TranscriptSegment {
            speaker: SpeakerLabel::Me,
            start_ms: 0,
            end_ms: 800,
            host_time_ns: 1_500_000,
            text: "Latest dictation payload.".to_owned(),
        }],
    };
    store.save(&StoredTranscript::new(
        dict_record,
        1_500,
        Some("Latest dictation".to_owned()),
        None,
        "Latest dictation payload.",
    )?)?;
    store.save(&sample_transcript("meet-200", 2_500, "Newer meeting")?)?;

    save_dictionary_encrypted(
        &cfg_dir,
        store.key_provider(),
        &[DictionaryEntry::new(
            "CoreAudio",
            vec!["core audio".to_owned()],
            true,
        )?],
    )?;

    // The trace's text carries markers that must never appear in the feedback summary.
    let fb_store = Arc::new(FeedbackStore::open(&fb_dir, InMemoryKeyProvider::new())?);
    let fb_settings = FeedbackSettings {
        enabled: true,
        ..FeedbackSettings::default()
    };
    let trace = FeedbackTrace {
        payload_version: FEEDBACK_SCHEMA_VERSION,
        trace_id: "fb-1".to_owned(),
        created_at_unix_ms: 3_000,
        app_bundle_id: "com.apple.Notes".to_owned(),
        app_name: "Notes".to_owned(),
        raw_asr: "RAW_SECRET_PHRASE_NEVER_IN_SUMMARY".to_owned(),
        progressive_clauses: Vec::new(),
        cleanup_input: None,
        cleanup_output: None,
        final_text: "CLEAN_SECRET_PHRASE_NEVER_IN_SUMMARY".to_owned(),
        execution_path: "llm_accepted".to_owned(),
        guard_violations: Vec::new(),
        latencies_ms: StageLatenciesMs::default(),
        injection_outcome: InjectionOutcomeKind::InsertedDirectAx,
        post_paste: None,
        flagged: true,
        flag_note: None,
        has_audio: false,
        gold_label: None,
        label_tags: Vec::new(),
    };
    fb_store.save_trace(
        &trace,
        &FeedbackSecurityContext {
            is_secure_field: false,
            focused_subrole: None,
            bundle_id: "com.apple.Notes".to_owned(),
            contains_hydrated_snippet: false,
        },
        &fb_settings,
        3_000,
    )?;

    let cfg = SpeakConfig::default();
    let server = ControlSocketServer::bind_if_enabled(
        &cfg,
        &sock_path,
        Arc::clone(&store),
        cfg_dir,
        fixture.path().to_path_buf(),
    )?
    .ok_or("expected enabled server")?
    .with_feedback_store(Arc::clone(&fb_store), true);
    let handle = server.spawn()?;
    let bound_path = handle.socket_path().to_path_buf();

    let pipe_line = serde_json::to_string(&ControlPipeMessage::StateUpdate {
        timestamp_unix_ms: 4_000,
        state: ControlLiveState {
            live_state: Some("listening".to_owned()),
            active_profile: Some("ide_code".to_owned()),
            asr_flavor: Some("coreml-parakeet-ane".to_owned()),
            cleanup_backend: Some("qwen3-metal".to_owned()),
            active_repo: Some("owo-speak".to_owned()),
            ..ControlLiveState::default()
        },
    })?;
    assert!(handle.apply_pipe_line(&pipe_line)?);

    let raw_status = request(&bound_path, &ControlRequest::Status)?;
    let status_resp: ControlResponse<StatusResponse> = serde_json::from_slice(&raw_status)?;
    match status_resp {
        ControlResponse::Ok { ok: true, data } => {
            assert_eq!(data.protocol_version, 2);
            assert_eq!(data.protocol_semver.as_deref(), Some("2.0.0"));
            assert_eq!(data.live_state.as_deref(), Some("listening"));
            assert_eq!(data.active_profile.as_deref(), Some("ide_code"));
            assert_eq!(data.asr_flavor.as_deref(), Some("coreml-parakeet-ane"));
            assert_eq!(data.cleanup_backend.as_deref(), Some("qwen3-metal"));
            assert_eq!(data.active_repo.as_deref(), Some("owo-speak"));
        }
        other => return Err(format!("unexpected status response: {other:?}").into()),
    }

    let raw_latest = request(&bound_path, &ControlRequest::GetLatestDictation)?;
    let latest_resp: ControlResponse<LatestDictationResponse> =
        serde_json::from_slice(&raw_latest)?;
    match latest_resp {
        ControlResponse::Ok { ok: true, data } => {
            let dict = data.dictation.ok_or("expected dictation")?;
            assert_eq!(dict.record.record_id, "dict-100");
            assert_eq!(dict.clean_text, "Latest dictation payload.");
        }
        other => return Err(format!("unexpected get_latest_dictation: {other:?}").into()),
    }

    let raw_dict = request(&bound_path, &ControlRequest::ListDictionary)?;
    let dict_resp: ControlResponse<DictionaryResponse> = serde_json::from_slice(&raw_dict)?;
    match dict_resp {
        ControlResponse::Ok { ok: true, data } => {
            assert_eq!(data.entries.len(), 1);
            assert_eq!(data.entries[0].canonical, "CoreAudio");
        }
        other => return Err(format!("unexpected list_dictionary: {other:?}").into()),
    }

    let raw_fb = request(&bound_path, &ControlRequest::GetFeedbackSummary)?;
    let raw_fb_str = std::str::from_utf8(&raw_fb)?;
    assert!(!raw_fb_str.contains("RAW_SECRET_PHRASE"));
    assert!(!raw_fb_str.contains("CLEAN_SECRET_PHRASE"));
    let fb_resp: ControlResponse<FeedbackSummaryResponse> = serde_json::from_slice(&raw_fb)?;
    match fb_resp {
        ControlResponse::Ok { ok: true, data } => {
            assert!(data.enabled);
            assert_eq!(data.trace_count, 1);
            assert_eq!(data.flagged_count, 1);
            assert_eq!(data.delivery_attempts, 1);
            assert_eq!(data.auto_paste_successes, 1);
        }
        other => return Err(format!("unexpected get_feedback_summary: {other:?}").into()),
    }

    let mut readers = Vec::new();
    for _ in 0..MAX_WATCH_EVENT_CLIENTS {
        let stream = ControlSocketClient::subscribe_events(&bound_path)?;
        let mut reader = BufReader::new(stream);
        let mut first_line = String::new();
        reader.read_line(&mut first_line)?;
        let snap: ControlResponse<ControlEvent> = serde_json::from_str(&first_line)?;
        assert!(matches!(
            snap,
            ControlResponse::Ok {
                ok: true,
                data: ControlEvent::StateChanged { .. }
            }
        ));
        readers.push(reader);
    }

    let fifth = ControlSocketClient::subscribe_events(&bound_path)?;
    let mut fifth_reader = BufReader::new(fifth);
    let mut fifth_line = String::new();
    fifth_reader.read_line(&mut fifth_line)?;
    let fifth_resp: ControlResponse<serde_json::Value> = serde_json::from_str(&fifth_line)?;
    assert!(
        matches!(
            fifth_resp,
            ControlResponse::Err {
                ok: false,
                ref error
            } if error.code == "too_many_clients"
        ),
        "expected too_many_clients for 5th watcher, got {fifth_resp:?}"
    );

    let ev_line = serde_json::to_string(&ControlPipeMessage::Event {
        event: ControlEvent::DictationCommitted {
            timestamp_unix_ms: 5_000,
            record_id: Some("dict-101".to_owned()),
            active_profile: Some("chat".to_owned()),
        },
    })?;
    assert!(handle.apply_pipe_line(&ev_line)?);

    for reader in &mut readers {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let ev: ControlResponse<ControlEvent> = serde_json::from_str(&line)?;
        assert!(matches!(
            ev,
            ControlResponse::Ok {
                ok: true,
                data: ControlEvent::DictationCommitted {
                    timestamp_unix_ms: 5_000,
                    ..
                }
            }
        ));
    }

    let meeting_detected_line = serde_json::to_string(&ControlPipeMessage::Event {
        event: ControlEvent::MeetingDetected {
            timestamp_unix_ms: 5_100,
            bundle_id: "us.zoom.xos".to_owned(),
            app_name: "Zoom".to_owned(),
            active: true,
        },
    })?;
    assert!(handle.apply_pipe_line(&meeting_detected_line)?);

    for reader in &mut readers {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let ev: ControlResponse<ControlEvent> = serde_json::from_str(&line)?;
        assert_eq!(
            ev,
            ControlResponse::Ok {
                ok: true,
                data: ControlEvent::MeetingDetected {
                    timestamp_unix_ms: 5_100,
                    bundle_id: "us.zoom.xos".to_owned(),
                    app_name: "Zoom".to_owned(),
                    active: true,
                },
            }
        );
    }

    drop(readers.pop());
    // The watcher thread frees the slot on its next 50 ms poll, so retry until it does; the
    // 10 s deadline is a hang guard only.
    let deadline = Instant::now() + Duration::from_secs(10);
    let (rep_resp, rep_reader) = loop {
        let mut rep_reader = BufReader::new(ControlSocketClient::subscribe_events(&bound_path)?);
        let mut rep_line = String::new();
        rep_reader.read_line(&mut rep_line)?;
        let rep_resp: ControlResponse<serde_json::Value> = serde_json::from_str(&rep_line)?;
        let slot_still_held = matches!(
            rep_resp,
            ControlResponse::Err { ref error, .. } if error.code == "too_many_clients"
        );
        if !slot_still_held || Instant::now() >= deadline {
            break (rep_resp, rep_reader);
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    assert!(
        matches!(rep_resp, ControlResponse::Ok { ok: true, .. }),
        "dropped watcher's slot was never reclaimed: {rep_resp:?}"
    );

    drop(readers);
    drop(rep_reader);
    handle.shutdown()?;
    assert!(!bound_path.exists());
    Ok(())
}

/// Every Service RPC verb (`dictation.start|stop`, `meeting.start|stop|dismiss_prompt`,
/// `transcript.copy_last`, `transcript.flag_last`, `permissions.status|request|open_settings`) is
/// served over the `0600`
/// `getpeereid()`-authenticated socket, rejects unknown fields/permissions, propagates handler
/// errors, and returns `service_unavailable` when no live runtime is attached.
#[test]
fn control_socket_service_rpc_verbs_end_to_end() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = ShortTestDir::new("rpc")?;
    let store = Arc::new(TranscriptStore::open(
        fixture.path().join("t"),
        InMemoryKeyProvider::new(),
    )?);
    let cfg = SpeakConfig::default();
    assert!(cfg.meetings.control_socket_enabled);

    let unattached_path = fixture.path().join("no-rpc/control.sock");
    let unattached_handle = ControlSocketServer::bind_if_enabled(
        &cfg,
        &unattached_path,
        Arc::clone(&store),
        fixture.path().join("vault"),
        fixture.path().join("cfg"),
    )?
    .ok_or("expected control.sock bound by default")?
    .spawn()?;
    let raw_unavail = request(
        unattached_handle.socket_path(),
        &ControlRequest::DictationStart {
            command_mode: false,
        },
    )?;
    let resp_unavail: ControlResponse<serde_json::Value> = serde_json::from_slice(&raw_unavail)?;
    assert!(matches!(
        resp_unavail,
        ControlResponse::Err { ok: false, ref error } if error.code == "service_unavailable"
    ));
    unattached_handle.shutdown()?;

    let seen_rpc = Arc::new(std::sync::Mutex::new(Vec::<ServiceRpcRequest>::new()));
    let seen_for_handler = Arc::clone(&seen_rpc);
    let seen_sink = Arc::new(std::sync::Mutex::new(Vec::<u64>::new()));
    let seen_for_sink = Arc::clone(&seen_sink);

    let socket_path = fixture.path().join("run/control.sock");
    let server = ControlSocketServer::bind_if_enabled(
        &cfg,
        &socket_path,
        store,
        fixture.path().join("vault"),
        fixture.path().join("cfg"),
    )?
    .ok_or("expected control.sock bound")?
    .with_service_rpc_handler(Arc::new(move |req| {
        seen_for_handler
            .lock()
            .map_err(|_| ControlErrorBody {
                code: "internal_error".to_owned(),
                message: "lock poisoned".to_owned(),
            })?
            .push(req.clone());
        match req {
            ServiceRpcRequest::DictationStart { command_mode } => {
                Ok(ServiceRpcResponse::Dictation(DictationActionResponse {
                    active: true,
                    state: if command_mode {
                        "command_mode".to_owned()
                    } else {
                        "listening".to_owned()
                    },
                }))
            }
            ServiceRpcRequest::DictationStop | ServiceRpcRequest::DictationCancel => {
                Ok(ServiceRpcResponse::Dictation(DictationActionResponse {
                    active: false,
                    state: "idle".to_owned(),
                }))
            }
            ServiceRpcRequest::MeetingStart => {
                Ok(ServiceRpcResponse::Meeting(MeetingActionResponse {
                    active: true,
                    elapsed_secs: 0,
                }))
            }
            ServiceRpcRequest::MeetingStop => {
                Ok(ServiceRpcResponse::Meeting(MeetingActionResponse {
                    active: false,
                    elapsed_secs: 42,
                }))
            }
            ServiceRpcRequest::MeetingDismissPrompt => {
                Ok(ServiceRpcResponse::Meeting(MeetingActionResponse {
                    active: false,
                    elapsed_secs: 0,
                }))
            }
            ServiceRpcRequest::TranscriptCopyLast => {
                Ok(ServiceRpcResponse::TranscriptCopy(TranscriptCopyResponse {
                    copied: true,
                    record_id: Some("dict-1".to_owned()),
                }))
            }
            ServiceRpcRequest::TranscriptFlagLast => Err(ControlErrorBody {
                code: "disabled".to_owned(),
                message: "feedback vault is disabled in speak.toml".to_owned(),
            }),
            ServiceRpcRequest::PermissionsStatus => Ok(ServiceRpcResponse::PermissionsStatus(
                PermissionsStatusResponse {
                    microphone: "granted".to_owned(),
                    accessibility: "not_trusted".to_owned(),
                    audio_capture: "unverified_until_capture".to_owned(),
                },
            )),
            ServiceRpcRequest::PermissionsRequest { permission } => {
                let (action, status) = match permission {
                    ServicePermissionKind::Microphone => {
                        (PermissionRequestAction::AlreadyGranted, "granted")
                    }
                    ServicePermissionKind::Accessibility => {
                        (PermissionRequestAction::Prompted, "not_trusted")
                    }
                    ServicePermissionKind::AudioCapture => (
                        PermissionRequestAction::OpenedSettings,
                        "unverified_until_capture",
                    ),
                };
                Ok(ServiceRpcResponse::PermissionRequest(
                    PermissionRequestResponse {
                        permission,
                        action,
                        status: status.to_owned(),
                    },
                ))
            }
            ServiceRpcRequest::PermissionsOpenSettings { permission } => Ok(
                ServiceRpcResponse::PermissionOpenSettings(PermissionOpenSettingsResponse {
                    permission,
                    opened: true,
                }),
            ),
            ServiceRpcRequest::ThemeSet { preset } => {
                if preset == "nord" {
                    Ok(ServiceRpcResponse::ThemeSet(ThemeSetResponse {
                        preset,
                        applied: true,
                    }))
                } else {
                    Err(ControlErrorBody {
                        code: "invalid_preset".to_owned(),
                        message: format!("unknown theme preset `{preset}`"),
                    })
                }
            }
            ServiceRpcRequest::ConfigReload { file, .. } => Ok(ServiceRpcResponse::ConfigReload(
                owo_store::ConfigReloadResponse {
                    file,
                    reloaded: true,
                },
            )),
            ServiceRpcRequest::UpdateDrain { .. } => Ok(ServiceRpcResponse::UpdateDrain(
                owo_store::UpdateDrainRpcResponse {
                    ready: true,
                    flushed: true,
                    exiting: true,
                    busy_reason: None,
                },
            )),
            ServiceRpcRequest::OwodStatus { connected } => Ok(ServiceRpcResponse::OwodStatus(
                owo_store::OwodStatusResponse { connected },
            )),
            ServiceRpcRequest::LifecycleCloseWindows { .. } => {
                Ok(ServiceRpcResponse::LifecycleCloseWindows(
                    owo_store::LifecycleCloseWindowsRpcResponse {
                        closed_count: 1,
                        hidden: Some(true),
                    },
                ))
            }
            ServiceRpcRequest::LifecycleQuit { .. } => Ok(ServiceRpcResponse::LifecycleQuit(
                owo_store::LifecycleQuitRpcResponse {
                    accepted: true,
                    exiting: true,
                },
            )),
        }
    }))
    .with_rpc_response_sink(Arc::new(move |id, _resp| {
        if let Ok(mut guard) = seen_for_sink.lock() {
            guard.push(id);
        }
    }));

    let handle = server.spawn()?;
    let sock = handle.socket_path().to_path_buf();

    let raw = request(
        &sock,
        &ControlRequest::DictationStart {
            command_mode: false,
        },
    )?;
    let resp: ControlResponse<DictationActionResponse> = serde_json::from_slice(&raw)?;
    assert_eq!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: DictationActionResponse {
                active: true,
                state: "listening".to_owned(),
            },
        }
    );
    let raw = request(
        &sock,
        &ControlRequest::DictationStart { command_mode: true },
    )?;
    let resp: ControlResponse<DictationActionResponse> = serde_json::from_slice(&raw)?;
    assert_eq!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: DictationActionResponse {
                active: true,
                state: "command_mode".to_owned(),
            },
        }
    );
    let raw = request(&sock, &ControlRequest::DictationCancel)?;
    let resp: ControlResponse<DictationActionResponse> = serde_json::from_slice(&raw)?;
    assert_eq!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: DictationActionResponse {
                active: false,
                state: "idle".to_owned(),
            },
        }
    );
    let raw = request(&sock, &ControlRequest::DictationStop)?;
    let resp: ControlResponse<DictationActionResponse> = serde_json::from_slice(&raw)?;
    assert_eq!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: DictationActionResponse {
                active: false,
                state: "idle".to_owned(),
            },
        }
    );

    let raw = request(&sock, &ControlRequest::MeetingStart)?;
    let resp: ControlResponse<MeetingActionResponse> = serde_json::from_slice(&raw)?;
    assert_eq!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: MeetingActionResponse {
                active: true,
                elapsed_secs: 0,
            },
        }
    );
    let raw = request(&sock, &ControlRequest::MeetingStop)?;
    let resp: ControlResponse<MeetingActionResponse> = serde_json::from_slice(&raw)?;
    assert_eq!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: MeetingActionResponse {
                active: false,
                elapsed_secs: 42,
            },
        }
    );
    let raw = request(&sock, &ControlRequest::MeetingDismissPrompt)?;
    let resp: ControlResponse<MeetingActionResponse> = serde_json::from_slice(&raw)?;
    assert_eq!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: MeetingActionResponse {
                active: false,
                elapsed_secs: 0,
            },
        }
    );

    let raw = request(&sock, &ControlRequest::TranscriptCopyLast)?;
    let resp: ControlResponse<TranscriptCopyResponse> = serde_json::from_slice(&raw)?;
    assert_eq!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: TranscriptCopyResponse {
                copied: true,
                record_id: Some("dict-1".to_owned()),
            },
        }
    );
    let raw = request(&sock, &ControlRequest::TranscriptFlagLast)?;
    let resp: ControlResponse<TranscriptFlagResponse> = serde_json::from_slice(&raw)?;
    assert!(matches!(
        resp,
        ControlResponse::Err { ok: false, ref error } if error.code == "disabled"
    ));

    let raw = request(&sock, &ControlRequest::PermissionsStatus)?;
    let resp: ControlResponse<PermissionsStatusResponse> = serde_json::from_slice(&raw)?;
    assert_eq!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: PermissionsStatusResponse {
                microphone: "granted".to_owned(),
                accessibility: "not_trusted".to_owned(),
                audio_capture: "unverified_until_capture".to_owned(),
            },
        }
    );

    let raw = request(
        &sock,
        &ControlRequest::PermissionsRequest {
            permission: ServicePermissionKind::Accessibility,
        },
    )?;
    let resp: ControlResponse<PermissionRequestResponse> = serde_json::from_slice(&raw)?;
    assert_eq!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: PermissionRequestResponse {
                permission: ServicePermissionKind::Accessibility,
                action: PermissionRequestAction::Prompted,
                status: "not_trusted".to_owned(),
            },
        }
    );

    let raw = send_raw(
        &sock,
        b"{\"op\":\"permissions.request\",\"permission\":\"system_audio\"}\n",
    )?;
    let resp: ControlResponse<PermissionRequestResponse> = serde_json::from_slice(&raw)?;
    assert_eq!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: PermissionRequestResponse {
                permission: ServicePermissionKind::AudioCapture,
                action: PermissionRequestAction::OpenedSettings,
                status: "unverified_until_capture".to_owned(),
            },
        }
    );

    let raw = request(
        &sock,
        &ControlRequest::PermissionsOpenSettings {
            permission: ServiceSettingsPane::Keyboard,
        },
    )?;
    let resp: ControlResponse<PermissionOpenSettingsResponse> = serde_json::from_slice(&raw)?;
    assert_eq!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: PermissionOpenSettingsResponse {
                permission: ServiceSettingsPane::Keyboard,
                opened: true,
            },
        }
    );

    let raw = send_raw(
        &sock,
        b"{\"op\":\"permissions.request\",\"permission\":\"screen_recording\"}\n",
    )?;
    let resp: ControlResponse<serde_json::Value> = serde_json::from_slice(&raw)?;
    assert!(matches!(
        resp,
        ControlResponse::Err { ok: false, ref error } if error.code == "invalid_request"
    ));

    let raw = send_raw(&sock, b"{\"op\":\"theme.set\",\"preset\":\"nord\"}\n")?;
    let resp: ControlResponse<ThemeSetResponse> = serde_json::from_slice(&raw)?;
    assert_eq!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ThemeSetResponse {
                preset: "nord".to_owned(),
                applied: true,
            },
        }
    );

    let raw = request(
        &sock,
        &ControlRequest::ThemeSet {
            preset: "unknown_palette".to_owned(),
        },
    )?;
    let resp: ControlResponse<ThemeSetResponse> = serde_json::from_slice(&raw)?;
    assert!(matches!(
        resp,
        ControlResponse::Err { ok: false, ref error } if error.code == "invalid_preset"
    ));

    let raw = send_raw(
        &sock,
        b"{\"op\":\"theme.set\",\"preset\":\"nord\",\"extra\":true}\n",
    )?;
    let resp: ControlResponse<serde_json::Value> = serde_json::from_slice(&raw)?;
    assert!(matches!(
        resp,
        ControlResponse::Err { ok: false, ref error } if error.code == "invalid_request"
    ));

    let pipe_resp = serde_json::to_string(&ControlPipeMessage::RpcResponse {
        id: 7,
        response: ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::Dictation(DictationActionResponse {
                active: true,
                state: "listening".to_owned(),
            }),
        },
    })?;
    assert!(handle.apply_pipe_line(&pipe_resp)?);
    assert_eq!(
        seen_sink.lock().map_err(|_| "lock poisoned")?.as_slice(),
        &[7]
    );
    assert_eq!(seen_rpc.lock().map_err(|_| "lock poisoned")?.len(), 15);

    handle.shutdown()?;
    Ok(())
}

#[test]
fn control_socket_live_snapshot_cursor_polling_and_bounded_ring()
-> Result<(), Box<dyn std::error::Error>> {
    use owo_store::{
        LiveSessionMode, LiveSnapshotResponse, MAX_LIVE_TRANSCRIPT_ENTRIES, format_speaker_label,
    };

    let root = ShortTestDir::new("live")?;
    let store_dir = root.path().join("transcripts");
    let vocab_dir = root.path().join("config/speak");
    let socket_path = root.path().join("app_support/control.sock");
    fs::create_dir_all(&vocab_dir)?;

    let store = Arc::new(TranscriptStore::open(
        &store_dir,
        InMemoryKeyProvider::new(),
    )?);
    let cfg = SpeakConfig::default();
    let server = ControlSocketServer::bind_if_enabled(
        &cfg,
        &socket_path,
        Arc::clone(&store),
        vocab_dir,
        root.path().join("config"),
    )?
    .ok_or("expected control socket to bind")?;
    let handle = server.spawn()?;
    let sock = handle.socket_path().to_path_buf();

    let raw = request(&sock, &ControlRequest::LiveSnapshot { after_seq: 0 })?;
    let idle: ControlResponse<LiveSnapshotResponse> = serde_json::from_slice(&raw)?;
    assert_eq!(
        idle,
        ControlResponse::Ok {
            ok: true,
            data: LiveSnapshotResponse {
                mode: LiveSessionMode::Idle,
                record_id: None,
                latest_seq: 0,
                entries: Vec::new(),
            },
        }
    );

    let start_line = serde_json::to_string(&ControlPipeMessage::LiveSession {
        mode: LiveSessionMode::Meeting,
        record_id: Some("mtg-live-1".to_owned()),
        clear_entries: true,
    })?;
    assert!(handle.apply_pipe_line(&start_line)?);

    for (ts, speaker, text, is_final) in [
        (1000, SpeakerLabel::Me, "Hello team.", true),
        (2000, SpeakerLabel::Speaker(1), "Hi there.", true),
        (3000, SpeakerLabel::Speaker(2), "Checking in.", true),
        (4000, SpeakerLabel::Others, "Sounds good.", true),
    ] {
        let line = serde_json::to_string(&ControlPipeMessage::LiveTranscript {
            timestamp_ms: ts,
            speaker,
            text: text.to_owned(),
            is_final,
        })?;
        assert!(handle.apply_pipe_line(&line)?);
    }

    let raw = send_raw(&sock, b"{\"op\":\"live_snapshot\",\"after_seq\":0}\n")?;
    let ControlResponse::Ok { ok: true, data } =
        serde_json::from_slice::<ControlResponse<LiveSnapshotResponse>>(&raw)?
    else {
        return Err("expected ok live_snapshot response".into());
    };
    assert_eq!(data.mode, LiveSessionMode::Meeting);
    assert_eq!(data.record_id.as_deref(), Some("mtg-live-1"));
    assert_eq!(data.latest_seq, 4);
    assert_eq!(data.entries.len(), 4);
    assert_eq!(
        data.entries[0].speaker,
        format_speaker_label(SpeakerLabel::Me)
    );
    assert_eq!(data.entries[1].speaker, "Speaker 1");
    assert_eq!(data.entries[2].speaker, "Speaker 2");
    assert_eq!(data.entries[3].speaker, "Others");

    let raw = send_raw(&sock, b"{\"op\":\"live.poll\",\"after_seq\":2}\n")?;
    let ControlResponse::Ok { ok: true, data } =
        serde_json::from_slice::<ControlResponse<LiveSnapshotResponse>>(&raw)?
    else {
        return Err("expected ok live.poll response".into());
    };
    assert_eq!(data.entries.len(), 2);
    assert_eq!(data.entries[0].seq, 3);
    assert_eq!(data.entries[1].seq, 4);

    let overflow_count = MAX_LIVE_TRANSCRIPT_ENTRIES + 15;
    for idx in 0..overflow_count {
        let _ = handle.push_live_transcript(
            5000 + idx as u64,
            SpeakerLabel::Speaker(1),
            &format!("turn-{idx}"),
            true,
        );
    }
    let raw = request(&sock, &ControlRequest::LiveSnapshot { after_seq: 0 })?;
    let ControlResponse::Ok { ok: true, data } =
        serde_json::from_slice::<ControlResponse<LiveSnapshotResponse>>(&raw)?
    else {
        return Err("expected ok live.snapshot after ring overflow".into());
    };
    assert_eq!(data.entries.len(), MAX_LIVE_TRANSCRIPT_ENTRIES);
    let expected_latest = 4 + overflow_count as u64;
    assert_eq!(data.latest_seq, expected_latest);
    assert_eq!(
        data.entries.first().map(|e| e.seq),
        Some(expected_latest - MAX_LIVE_TRANSCRIPT_ENTRIES as u64 + 1)
    );
    assert_eq!(data.entries.last().map(|e| e.seq), Some(expected_latest));

    assert_eq!(store.list(0, 10)?.total, 0);

    handle.shutdown()?;
    Ok(())
}

#[test]
fn status_response_serializes_protocol_semver_and_deserializes_legacy_payload()
-> Result<(), Box<dyn std::error::Error>> {
    let status = StatusResponse {
        version: "0.3.2".to_owned(),
        protocol_version: CONTROL_PROTOCOL_VERSION,
        protocol_semver: Some(CONTROL_PROTOCOL_SEMVER.to_owned()),
        standalone: true,
        transcript_count: 3,
        encrypted: true,
        latest_updated_at_unix_ms: 42,
        live_state: None,
        active_profile: None,
        asr_flavor: None,
        cleanup_backend: None,
        active_repo: None,
    };
    let encoded = serde_json::to_value(&status)?;
    assert_eq!(encoded["protocol_version"], 2);
    assert_eq!(encoded["protocol_semver"], "2.0.0");

    let legacy_json = serde_json::json!({
        "version": "0.3.2",
        "protocol_version": 2,
        "standalone": true,
        "transcript_count": 0,
        "encrypted": true,
        "latest_updated_at_unix_ms": 0
    });
    let decoded: StatusResponse = serde_json::from_value(legacy_json)?;
    assert_eq!(decoded.protocol_version, 2);
    assert_eq!(decoded.protocol_semver, None);
    Ok(())
}

#[test]
fn control_socket_lifecycle_close_windows_and_quit_validate_and_dispatch()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = ShortTestDir::new("lc")?;
    let store = Arc::new(TranscriptStore::open(
        fixture.path().join("t"),
        InMemoryKeyProvider::new(),
    )?);
    let cfg = SpeakConfig::default();

    let server = ControlSocketServer::bind_if_enabled(
        &cfg,
        fixture.path().join("run/control.sock"),
        store,
        fixture.path().join("vault"),
        fixture.path().join("cfg"),
    )?
    .ok_or("expected control.sock bound")?
    .with_service_rpc_handler(Arc::new(|req| match req {
        ServiceRpcRequest::LifecycleCloseWindows { .. } => {
            Ok(ServiceRpcResponse::LifecycleCloseWindows(
                owo_store::LifecycleCloseWindowsRpcResponse {
                    closed_count: 1,
                    hidden: Some(true),
                },
            ))
        }
        ServiceRpcRequest::LifecycleQuit { .. } => Ok(ServiceRpcResponse::LifecycleQuit(
            owo_store::LifecycleQuitRpcResponse {
                accepted: true,
                exiting: true,
            },
        )),
        _ => Err(ControlErrorBody {
            code: "unsupported".to_owned(),
            message: "unexpected rpc".to_owned(),
        }),
    }));

    let handle = server.spawn()?;
    let sock = handle.socket_path().to_path_buf();

    let close_raw = request(
        &sock,
        &ControlRequest::LifecycleCloseWindows {
            surface: None,
            all: Some(true),
        },
    )?;
    let ControlResponse::Ok { ok: true, data } = serde_json::from_slice::<
        ControlResponse<owo_store::LifecycleCloseWindowsRpcResponse>,
    >(&close_raw)?
    else {
        return Err("expected ok lifecycle.close_windows response".into());
    };
    assert_eq!(data.closed_count, 1);
    assert_eq!(data.hidden, Some(true));

    let bad_close_raw = request(
        &sock,
        &ControlRequest::LifecycleCloseWindows {
            surface: None,
            all: None,
        },
    )?;
    let ControlResponse::Err { ok: false, error } =
        serde_json::from_slice::<ControlResponse<serde_json::Value>>(&bad_close_raw)?
    else {
        return Err("expected invalid_params error for empty lifecycle.close_windows".into());
    };
    assert_eq!(error.code, "invalid_params");

    let bad_quit_raw = request(
        &sock,
        &ControlRequest::LifecycleQuit {
            reason: None,
            deadline_ms: Some(100),
        },
    )?;
    let ControlResponse::Err { ok: false, error } =
        serde_json::from_slice::<ControlResponse<serde_json::Value>>(&bad_quit_raw)?
    else {
        return Err("expected invalid_params error for out-of-range deadline_ms".into());
    };
    assert_eq!(error.code, "invalid_params");

    let quit_raw = request(
        &sock,
        &ControlRequest::LifecycleQuit {
            reason: Some("standalone_quit".to_owned()),
            deadline_ms: Some(5_000),
        },
    )?;
    let ControlResponse::Ok { ok: true, data } =
        serde_json::from_slice::<ControlResponse<owo_store::LifecycleQuitRpcResponse>>(&quit_raw)?
    else {
        return Err("expected ok lifecycle.quit response".into());
    };
    assert!(data.accepted);
    assert!(data.exiting);

    handle.shutdown()?;
    Ok(())
}
