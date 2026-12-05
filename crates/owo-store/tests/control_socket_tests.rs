//! TDD tests for `owo_store::control_socket` opt-in, `getpeereid()`-authenticated read-only IPC.

use std::fs::{self, Permissions};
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
    CONTROL_PROTOCOL_VERSION, ControlRequest, ControlResponse, ControlSocketClient,
    ControlSocketServer, DictionaryResponse, MAX_CONTROL_REQUEST_BYTES, SettingsResponse,
    SnippetsResponse, StatusResponse, StoreError, StoredTranscript, TranscriptAppContext,
    TranscriptPage, TranscriptStore, TranscriptViewResponse, VocabLoadMode, check_peer_euid,
    save_dictionary_encrypted, save_snippets_encrypted, verify_peer_credentials,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Short test directory under `CARGO_TARGET_TMPDIR` to stay comfortably within macOS's
/// 104-byte Unix domain socket `sun_path` limit while never touching `/tmp`.
struct ShortTestDir {
    path: PathBuf,
}

impl ShortTestDir {
    fn new(tag: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        fs::create_dir_all(&base)?;
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = base.join(format!("s-{tag}-{pid}-{id}"));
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
        let _ = fs::set_permissions(&self.path, Permissions::from_mode(0o700));
        let _ = fs::remove_dir_all(&self.path);
    }
}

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

#[test]
fn control_socket_disabled_by_default_binds_nothing() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = ShortTestDir::new("off")?;
    let store = Arc::new(TranscriptStore::open(
        fixture.path().join("t"),
        InMemoryKeyProvider::new(),
    )?);
    let socket_path = fixture.path().join("nope/control.sock");
    let cfg = SpeakConfig::default();
    assert!(!cfg.mux_control_socket_enabled);

    let bound = ControlSocketServer::bind_if_enabled(
        &cfg,
        &socket_path,
        store,
        fixture.path().join("cfg"),
        VocabLoadMode::EncryptedPreferred,
    )?;
    assert!(bound.is_none());
    assert!(!socket_path.exists());
    assert!(!fixture.path().join("nope").exists());
    Ok(())
}

#[test]
fn peer_euid_verification_and_socket_hardening() -> Result<(), Box<dyn std::error::Error>> {
    // Pure UID comparison checks.
    check_peer_euid(501, 501)?;
    assert!(matches!(
        check_peer_euid(502, 501),
        Err(StoreError::PeerUidMismatch {
            peer_euid: 502,
            expected_euid: 501
        })
    ));

    // Real macOS getpeereid() on an active UnixStream pair succeeds and matches geteuid().
    let (a, _b) = UnixStream::pair()?;
    let peer_uid = verify_peer_credentials(&a)?;
    // SAFETY: `geteuid` takes no arguments and never fails.
    let expected_uid = unsafe { libc::geteuid() };
    assert_eq!(peer_uid, expected_uid);

    // Socket path hardening: symlink, regular file, /tmp, and 0720 parent dir must all fail closed.
    let fixture = ShortTestDir::new("hard")?;
    let store = Arc::new(TranscriptStore::open(
        fixture.path().join("t"),
        InMemoryKeyProvider::new(),
    )?);
    let enabled = SpeakConfig {
        mux_control_socket_enabled: true,
        ..SpeakConfig::default()
    };

    // /tmp rejected.
    assert!(matches!(
        ControlSocketServer::bind_if_enabled(
            &enabled,
            Path::new("/tmp/owo-bad.sock"),
            Arc::clone(&store),
            fixture.path().join("cfg"),
            VocabLoadMode::EncryptedPreferred,
        ),
        Err(StoreError::Core(OwoError::UnsafePath { .. }))
    ));

    // Group-writable parent dir rejected.
    let bad_parent = fixture.path().join("w");
    fs::create_dir(&bad_parent)?;
    fs::set_permissions(&bad_parent, Permissions::from_mode(0o720))?;
    assert!(matches!(
        ControlSocketServer::bind_if_enabled(
            &enabled,
            bad_parent.join("c.sock"),
            Arc::clone(&store),
            fixture.path().join("cfg"),
            VocabLoadMode::EncryptedPreferred,
        ),
        Err(StoreError::Core(OwoError::InsecurePermissions {
            mode: 0o720,
            ..
        }))
    ));

    // Symlink at socket path rejected.
    let decoy = fixture.path().join("decoy");
    fs::write(&decoy, b"x")?;
    let sym_sock = fixture.path().join("sym.sock");
    symlink(&decoy, &sym_sock)?;
    assert!(matches!(
        ControlSocketServer::bind_if_enabled(
            &enabled,
            &sym_sock,
            Arc::clone(&store),
            fixture.path().join("cfg"),
            VocabLoadMode::EncryptedPreferred,
        ),
        Err(StoreError::Core(OwoError::SymlinkRejected { .. }))
    ));

    // Regular file at socket path rejected (never blindly unlinked).
    let reg_sock = fixture.path().join("reg.sock");
    fs::write(&reg_sock, b"keep-me")?;
    assert!(matches!(
        ControlSocketServer::bind_if_enabled(
            &enabled,
            &reg_sock,
            Arc::clone(&store),
            fixture.path().join("cfg"),
            VocabLoadMode::EncryptedPreferred,
        ),
        Err(StoreError::Core(OwoError::UnsafePath { .. }))
    ));
    assert_eq!(fs::read(&reg_sock)?, b"keep-me");

    Ok(())
}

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

    let cfg = SpeakConfig {
        mux_control_socket_enabled: true,
        ..SpeakConfig::default()
    };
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
        VocabLoadMode::EncryptedPreferred,
    )?
    .ok_or("expected enabled control socket server")?;

    // Verify 0600 permissions on actual Unix socket file.
    let sock_meta = fs::symlink_metadata(server.socket_path())?;
    assert!(sock_meta.file_type().is_socket());
    assert_eq!(sock_meta.permissions().mode() & 0o777, PRIVATE_FILE_MODE);

    let handle = server.spawn()?;
    let bound_path = handle.socket_path().to_path_buf();

    // 1. status
    let raw_status = ControlSocketClient::request(&bound_path, &ControlRequest::Status)?;
    let status_resp: ControlResponse<StatusResponse> = serde_json::from_slice(&raw_status)?;
    assert_eq!(
        status_resp,
        ControlResponse::Ok {
            ok: true,
            data: StatusResponse {
                version: env!("CARGO_PKG_VERSION").to_owned(),
                protocol_version: CONTROL_PROTOCOL_VERSION,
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

    // 2. list_transcripts
    let raw_list = ControlSocketClient::request(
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

    // 3. get_transcript
    let raw_get = ControlSocketClient::request(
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

    // 4. list_snippets
    let raw_snip = ControlSocketClient::request(&bound_path, &ControlRequest::ListSnippets)?;
    let snip_resp: ControlResponse<SnippetsResponse> = serde_json::from_slice(&raw_snip)?;
    match snip_resp {
        ControlResponse::Ok { ok: true, data } => {
            assert_eq!(data.snippets.len(), 1);
            assert_eq!(data.snippets[0].trigger, "standup link");
            assert_eq!(data.snippets[0].payload, "https://example.invalid/standup");
        }
        other => return Err(format!("unexpected list_snippets response: {other:?}").into()),
    }

    // 4b. list_dictionary
    let raw_dict = ControlSocketClient::request(&bound_path, &ControlRequest::ListDictionary)?;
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

    // 4c. get_settings
    let raw_settings = ControlSocketClient::request(&bound_path, &ControlRequest::GetSettings)?;
    let settings_resp: ControlResponse<SettingsResponse> = serde_json::from_slice(&raw_settings)?;
    match settings_resp {
        ControlResponse::Ok { ok: true, data } => {
            assert!(data.config.mux_control_socket_enabled);
            assert_eq!(data.config.hotkeys.dictation_shortcut, "Fn");
        }
        other => return Err(format!("unexpected get_settings response: {other:?}").into()),
    }

    // 5. Invalid transcript IDs (.., /, index, control chars) return structured error.
    for bad_id in ["../etc", "a/b", "index", "bad\u{0007}id"] {
        let raw_err = ControlSocketClient::request(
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

    // 6. Unknown / mutation verbs and malformed JSON fail closed cleanly.
    for bad_payload in [
        br#"{"op":"delete_transcript","id":"rec-1"}"#.as_slice(),
        br#"{"op":"exec","cmd":"id"}"#.as_slice(),
        b"{not valid json".as_slice(),
        b"".as_slice(),
    ] {
        let raw_err = ControlSocketClient::send_raw(&bound_path, bad_payload)?;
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

    // 7. Exact boundary (== 16 KiB) passes framing, while 16 KiB + 1 is rejected with request_too_large.
    let prefix = b"{\"op\":\"status\"";
    let suffix = b"}";
    let pad_len = MAX_CONTROL_REQUEST_BYTES - prefix.len() - suffix.len();
    let mut exact_limit = Vec::with_capacity(MAX_CONTROL_REQUEST_BYTES);
    exact_limit.extend_from_slice(prefix);
    exact_limit.resize(prefix.len() + pad_len, b' ');
    exact_limit.extend_from_slice(suffix);
    assert_eq!(exact_limit.len(), MAX_CONTROL_REQUEST_BYTES);
    let raw_exact = ControlSocketClient::send_raw(&bound_path, &exact_limit)?;
    let exact_resp: ControlResponse<StatusResponse> = serde_json::from_slice(&raw_exact)?;
    assert!(matches!(exact_resp, ControlResponse::Ok { ok: true, .. }));

    let oversized = vec![b'x'; MAX_CONTROL_REQUEST_BYTES + 1];
    let raw_big = ControlSocketClient::send_raw(&bound_path, &oversized)?;
    let big_resp: ControlResponse<serde_json::Value> = serde_json::from_slice(&raw_big)?;
    assert!(matches!(
        big_resp,
        ControlResponse::Err {
            ok: false,
            ref error
        } if error.code == "request_too_large"
    ));

    // Missing transcript returns not_found; invalid pagination returns invalid_pagination.
    let raw_missing = ControlSocketClient::request(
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

    let raw_bad_page = ControlSocketClient::request(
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

    // 8. Server stays healthy after all error probes and cleans up socket on shutdown.
    let raw_after = ControlSocketClient::request(&bound_path, &ControlRequest::Status)?;
    let after_resp: ControlResponse<StatusResponse> = serde_json::from_slice(&raw_after)?;
    assert!(matches!(after_resp, ControlResponse::Ok { ok: true, .. }));

    handle.shutdown()?;
    assert!(!bound_path.exists());

    // 9. Synchronous accept_once serves a single authenticated request and cleans up on drop.
    let sync_sock = fixture.path().join("sync.sock");
    let sync_server = ControlSocketServer::bind_if_enabled(
        &cfg,
        &sync_sock,
        Arc::clone(&store),
        fixture.path().join("c"),
        VocabLoadMode::EncryptedPreferred,
    )?
    .ok_or("expected sync control socket server")?;
    let sync_bound = sync_server.socket_path().to_path_buf();
    let client_thread = std::thread::spawn(move || {
        ControlSocketClient::request(&sync_bound, &ControlRequest::Status)
    });
    sync_server.accept_once()?;
    let sync_raw = client_thread
        .join()
        .map_err(|_| "client thread panicked")??;
    let sync_resp: ControlResponse<StatusResponse> = serde_json::from_slice(&sync_raw)?;
    assert!(matches!(sync_resp, ControlResponse::Ok { ok: true, .. }));
    let cleanup_path = sync_server.socket_path().to_path_buf();
    drop(sync_server);
    assert!(!cleanup_path.exists());

    Ok(())
}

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
    // Persist a newer meeting and an older dictation -> get_latest_dictation must pick dictation!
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

    // Persist encrypted personal dictionary.
    save_dictionary_encrypted(
        &cfg_dir,
        store.key_provider(),
        &[DictionaryEntry::new(
            "CoreAudio",
            vec!["core audio".to_owned()],
            true,
        )?],
    )?;

    // Persist one encrypted feedback trace with secret-ish raw text that MUST NOT leak in summary.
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

    let cfg = SpeakConfig {
        mux_control_socket_enabled: true,
        ..SpeakConfig::default()
    };
    let server = ControlSocketServer::bind_if_enabled(
        &cfg,
        &sock_path,
        Arc::clone(&store),
        cfg_dir,
        VocabLoadMode::EncryptedPreferred,
    )?
    .ok_or("expected enabled server")?
    .with_feedback_store(Arc::clone(&fb_store), true);
    let handle = server.spawn()?;
    let bound_path = handle.socket_path().to_path_buf();

    // 1. Apply JSONL stdin-pipe state update and verify extended backwards-compatible `status`.
    let pipe_line = serde_json::to_string(&ControlPipeMessage::StateUpdate {
        timestamp_unix_ms: 4_000,
        state: ControlLiveState {
            live_state: Some("listening".to_owned()),
            active_profile: Some("ide_code".to_owned()),
            asr_flavor: Some("coreml-parakeet-ane".to_owned()),
            cleanup_backend: Some("qwen3-metal".to_owned()),
            active_repo: Some("owo-speak".to_owned()),
        },
    })?;
    assert!(handle.apply_pipe_line(&pipe_line)?);

    let raw_status = ControlSocketClient::request(&bound_path, &ControlRequest::Status)?;
    let status_resp: ControlResponse<StatusResponse> = serde_json::from_slice(&raw_status)?;
    match status_resp {
        ControlResponse::Ok { ok: true, data } => {
            assert_eq!(data.protocol_version, 2);
            assert_eq!(data.live_state.as_deref(), Some("listening"));
            assert_eq!(data.active_profile.as_deref(), Some("ide_code"));
            assert_eq!(data.asr_flavor.as_deref(), Some("coreml-parakeet-ane"));
            assert_eq!(data.cleanup_backend.as_deref(), Some("qwen3-metal"));
            assert_eq!(data.active_repo.as_deref(), Some("owo-speak"));
        }
        other => return Err(format!("unexpected status response: {other:?}").into()),
    }

    // 2. get_latest_dictation returns newest Dictation record (skipping newer Meeting).
    let raw_latest =
        ControlSocketClient::request(&bound_path, &ControlRequest::GetLatestDictation)?;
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

    // 3. list_dictionary returns encrypted dictionary entries.
    let raw_dict = ControlSocketClient::request(&bound_path, &ControlRequest::ListDictionary)?;
    let dict_resp: ControlResponse<DictionaryResponse> = serde_json::from_slice(&raw_dict)?;
    match dict_resp {
        ControlResponse::Ok { ok: true, data } => {
            assert_eq!(data.entries.len(), 1);
            assert_eq!(data.entries[0].canonical, "CoreAudio");
        }
        other => return Err(format!("unexpected list_dictionary: {other:?}").into()),
    }

    // 4. get_feedback_summary returns counts/metrics ONLY (zero raw text).
    let raw_fb = ControlSocketClient::request(&bound_path, &ControlRequest::GetFeedbackSummary)?;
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

    // 5. watch_events: up to MAX_WATCH_EVENT_CLIENTS (4) concurrent subscribers succeed,
    //    receive initial snapshot + live events, and the 5th is rejected with `too_many_clients`.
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

    // 5th concurrent watcher must be rejected immediately with `too_many_clients`.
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

    // Publish an event over the stdin pipe -> all 4 watchers receive it!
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

    // Drop one watcher -> slot is reclaimed so a new client can subscribe cleanly.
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
