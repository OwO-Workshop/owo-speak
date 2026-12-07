//! Entry point for `dev.constdecimalserrno.owo-speak.core.xpc` (App-Sandboxed, zero-network).
//!
//! Immediately disables core dumps (`setrlimit(RLIMIT_CORE, 0)`), initializes the local
//! inference + encrypted storage engine, and enters `xpc_main` authenticating every peer via
//! Mach audit token + Team ID / code-signing requirement strictly BEFORE `xpc_connection_activate`.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

use std::ffi::c_void;
use std::process::ExitCode;
use std::sync::{Mutex, OnceLock};

use zeroize::Zeroizing;

use owo_asr::{AsrBackend, AsrError, AsrRequest, AsrResult, AsrTranscript};
use owo_core::{CleanupProvider, KeychainKeyProvider, SpeakConfig, disable_core_dumps};
use owo_dictation::{DictationPipeline, PhoneticIndex, PipelineConfig, SnippetEngine};
use owo_store::{TranscriptStore, default_transcript_store_dir};

use owo_core_xpc::{
    BackendConfig, CoreEngine, CoreResponse, DualChannelShmemRing, LiveAsrBox, LiveCleanupBackend,
    MAX_XPC_FRAME_BYTES, OWO_CORE_XPC_SERVICE_ID, OWO_UI_BUNDLE_ID, RawXpcObject, Reconfigured,
    XpcPeerAuthPolicy, accept_authenticated_peer, default_models_dir, encode_response,
    extract_event_payload, open_live_asr_backend_for_model, resolve_live_cleanup_backend,
    run_xpc_main, send_reply_payload,
};

/// The engine type `owo-core.xpc` serves: live ASR, live cleanup, Keychain-keyed store.
type LiveEngine = CoreEngine<LiveAsrBox, LiveCleanupBackend, KeychainKeyProvider>;

/// Stand-in ASR when neither Parakeet nor Apple Speech opens: every call fails with the reason,
/// so the XPC still starts and serves cleanup.
struct UnavailableAsr(String);

impl AsrBackend for UnavailableAsr {
    fn transcribe_segment(&mut self, _request: &AsrRequest) -> AsrResult<AsrTranscript> {
        Err(AsrError::BackendUnavailable {
            backend: "live-asr",
            reason: self.0.clone(),
        })
    }

    fn supports_hotwords(&self) -> bool {
        false
    }

    fn backend_name(&self) -> &'static str {
        "unavailable"
    }
}

/// Opens the live ASR + cleanup backends for `config` from the container models dir and logs
/// what is active (and why anything fell back) to stderr.
fn open_backends(config: &BackendConfig) -> Reconfigured<LiveAsrBox, LiveCleanupBackend> {
    let models_dir = default_models_dir().filter(|dir| dir.is_dir());
    let (asr, asr_fallback_reason) =
        match open_live_asr_backend_for_model(models_dir.as_deref(), Some(&config.asr_model_id)) {
            Ok((backend, _, reason)) => (LiveAsrBox(backend), reason),
            Err(err) => {
                let reason = err.to_string();
                (
                    LiveAsrBox(Box::new(UnavailableAsr(reason.clone()))),
                    Some(reason),
                )
            }
        };
    let cleanup = resolve_live_cleanup_backend(
        models_dir.as_deref(),
        config.cleanup_provider,
        &config.cleanup_model_id,
        config.lora_adapter_path.as_deref(),
    );
    let fallback = |reason: &Option<String>| {
        reason
            .as_deref()
            .map(|r| format!(" (fallback: {r})"))
            .unwrap_or_default()
    };
    eprintln!(
        "owo-core-xpc: active asr backend = {}{}",
        asr.backend_name(),
        fallback(&asr_fallback_reason)
    );
    eprintln!(
        "owo-core-xpc: active cleanup backend = {}{}",
        cleanup.label,
        fallback(&cleanup.fallback_reason)
    );
    Reconfigured {
        asr,
        llm: cleanup.backend,
        asr_fallback_reason,
        cleanup_fallback_reason: cleanup.fallback_reason,
    }
}

/// The one engine, set by [`init_engine`] before `xpc_main` starts; the mutex serialises requests.
static ENGINE: OnceLock<Mutex<LiveEngine>> = OnceLock::new();
/// The consumer end of the client's shared-memory PCM ring, replaced whenever a request hands
/// over a new one.
static ACTIVE_SHMEM: OnceLock<Mutex<Option<DualChannelShmemRing>>> = OnceLock::new();

fn main() -> ExitCode {
    let core_dumps_disabled = disable_core_dumps().is_ok();

    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--self-check") {
        println!(
            "{{\"service_id\":\"{OWO_CORE_XPC_SERVICE_ID}\",\"version\":\"{}\",\"core_dumps_disabled\":{core_dumps_disabled},\"zero_network\":true}}",
            env!("CARGO_PKG_VERSION")
        );
        return ExitCode::SUCCESS;
    }

    if let Err(err) = init_engine(core_dumps_disabled) {
        eprintln!("owo-core-xpc initialization failed: {err}");
        return ExitCode::FAILURE;
    }

    // SAFETY: Running on the main thread of `dev.constdecimalserrno.owo-speak.core.xpc`;
    // `handle_incoming_peer` authenticates callers before activating every connection.
    unsafe {
        run_xpc_main(handle_incoming_peer);
    }
}

/// Opens the transcript store and builds the default dictation pipeline and backend config,
/// then stores the reconfigurable engine in [`ENGINE`] and an empty slot in [`ACTIVE_SHMEM`].
///
/// Fails with a message if the store or pipeline cannot open or either static is already set.
fn init_engine(core_dumps_disabled: bool) -> Result<(), String> {
    let store_dir = default_transcript_store_dir().map_err(|err| err.to_string())?;
    let store = TranscriptStore::open(store_dir, KeychainKeyProvider::default_speak())
        .map_err(|e| e.to_string())?;
    let snippets = SnippetEngine::compile(Vec::new()).map_err(|e| e.to_string())?;
    let phonetic = PhoneticIndex::build(Vec::new()).map_err(|e| e.to_string())?;
    let dictation = DictationPipeline::new(snippets, phonetic, PipelineConfig::default());
    let defaults = SpeakConfig::default();
    let config = BackendConfig {
        asr_model_id: defaults.asr.model.as_str().to_owned(),
        cleanup_provider: CleanupProvider::Auto,
        cleanup_model_id: defaults.cleanup.model.as_str().to_owned(),
        lora_adapter_path: None,
    };
    let engine = CoreEngine::reconfigurable(
        config,
        Box::new(open_backends),
        dictation,
        store,
        core_dumps_disabled,
    );
    ENGINE
        .set(Mutex::new(engine))
        .map_err(|_| "core engine already initialized".to_owned())?;
    ACTIVE_SHMEM
        .set(Mutex::new(None))
        .map_err(|_| "shared-memory slot already initialized".to_owned())?;
    Ok(())
}

/// Peer requirement for incoming connections: `OWO_SPEAK_XPC_PEER_REQUIREMENT` as a code-signing
/// requirement when set and non-empty, otherwise the `owo-ui` bundle id.
fn peer_auth_policy() -> XpcPeerAuthPolicy {
    if let Ok(req) = std::env::var("OWO_SPEAK_XPC_PEER_REQUIREMENT") {
        let trimmed = req.trim();
        if !trimmed.is_empty() {
            return XpcPeerAuthPolicy::CodeSigningRequirement {
                requirement: trimmed.to_owned(),
            };
        }
    }
    XpcPeerAuthPolicy::bundle_identifier_pinned(OWO_UI_BUNDLE_ID)
}

/// `xpc_main` peer handler: authenticates `peer` against [`peer_auth_policy`] and activates it
/// with [`handle_peer_event`]. A peer that fails authentication is cancelled, never activated.
///
/// # Safety
/// `peer` must be a fresh inactive `xpc_connection_t` from `xpc_main`.
unsafe extern "C" fn handle_incoming_peer(peer: RawXpcObject) {
    let policy = peer_auth_policy();
    // SAFETY: `peer` is a freshly delivered inactive `xpc_connection_t` from `xpc_main`.
    unsafe {
        accept_authenticated_peer(peer, &policy, handle_peer_event, std::ptr::null_mut());
    }
}

/// Handles one request frame: stashes any shared-memory ring, runs the engine, and replies with
/// the (zeroizing) response bytes. An engine-lock failure or a bad frame gets an error reply.
///
/// Events that are not request dictionaries get no reply.
///
/// # Safety
/// `peer` and `event` must be live XPC objects for the duration of the call.
unsafe extern "C" fn handle_peer_event(peer: RawXpcObject, event: RawXpcObject, _ctx: *mut c_void) {
    // SAFETY: `event` is a live `xpc_object_t` delivered to this event handler.
    let Some(extracted) = (unsafe { extract_event_payload(event, MAX_XPC_FRAME_BYTES) }) else {
        return;
    };

    let reply_bytes = match extracted {
        Ok((req_bytes, maybe_shmem, pcm)) => {
            if let Some((ptr, len)) = maybe_shmem {
                // SAFETY: `extract_event_payload` returned a fresh `xpc_shmem_map` mapping.
                if let Ok(ring) =
                    unsafe { DualChannelShmemRing::from_mapped_region(ptr, len, false) }
                    && let Some(slot) = ACTIVE_SHMEM.get()
                    && let Ok(mut guard) = slot.lock()
                {
                    *guard = Some(ring);
                }
            }
            if let Some(engine_lock) = ENGINE.get()
                && let Ok(mut engine) = engine_lock.lock()
            {
                Zeroizing::new(
                    engine
                        .handle_raw_frame_with_pcm(&req_bytes, pcm.as_ref().map(|p| p.as_slice())),
                )
            } else {
                Zeroizing::new(
                    br#"{"kind":"error","code":"unavailable","message":"core engine unavailable"}"#
                        .to_vec(),
                )
            }
        }
        Err(err) => Zeroizing::new(
            encode_response(&CoreResponse::Error {
                code: "invalid_frame".to_owned(),
                message: err.to_string(),
            })
            .unwrap_or_else(|_| {
                br#"{"kind":"error","code":"invalid_frame","message":"invalid xpc frame"}"#.to_vec()
            }),
        ),
    };

    // SAFETY: `peer` and `event` are valid live XPC objects for the duration of this handler.
    unsafe {
        send_reply_payload(peer, event, &reply_bytes);
    }
}
