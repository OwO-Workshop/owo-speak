//! Entry point for `dev.constdecimalserrno.owo-speak.core.xpc` (App-Sandboxed, zero-network).
//!
//! Immediately disables core dumps (`setrlimit(RLIMIT_CORE, 0)`), initializes the local
//! inference + encrypted storage engine, and enters `xpc_main` authenticating every peer via
//! Mach audit token + Team ID / code-signing requirement strictly BEFORE `xpc_connection_activate`.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

use std::ffi::c_void;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Mutex, OnceLock};

use owo_asr::FixtureAsrBackend;
use owo_core::{CleanupProvider, KeychainKeyProvider, disable_core_dumps};
use owo_dictation::{DictationPipeline, PhoneticIndex, PipelineConfig, SnippetEngine};
use owo_store::{TranscriptStore, default_transcript_store_dir};

use owo_core_xpc::{
    CoreEngine, CoreResponse, DualChannelShmemRing, LiveCleanupBackend, MAX_XPC_FRAME_BYTES,
    OWO_CORE_XPC_SERVICE_ID, OWO_UI_BUNDLE_ID, RawXpcObject, XpcPeerAuthPolicy,
    accept_authenticated_peer, encode_response, extract_event_payload,
    resolve_live_cleanup_backend, run_xpc_main, send_reply_payload,
};

type LiveEngine = CoreEngine<FixtureAsrBackend, LiveCleanupBackend, KeychainKeyProvider>;

static ENGINE: OnceLock<Mutex<LiveEngine>> = OnceLock::new();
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

fn init_engine(core_dumps_disabled: bool) -> Result<(), String> {
    let store_dir = default_transcript_store_dir().map_err(|err| err.to_string())?;
    let store = TranscriptStore::open(store_dir, KeychainKeyProvider::default_speak())
        .map_err(|e| e.to_string())?;
    let snippets = SnippetEngine::compile(Vec::new()).map_err(|e| e.to_string())?;
    let phonetic = PhoneticIndex::build(Vec::new()).map_err(|e| e.to_string())?;
    let dictation = DictationPipeline::new(snippets, phonetic, PipelineConfig::default());
    let models_dir = discover_xpc_models_dir();
    let cleanup = resolve_live_cleanup_backend(
        models_dir.as_deref(),
        CleanupProvider::Auto,
        "qwen3-0.6b",
        None,
    );
    eprintln!(
        "owo-core-xpc: active cleanup backend = {}{}",
        cleanup.label,
        cleanup
            .fallback_reason
            .as_deref()
            .map(|r| format!(" (fallback: {r})"))
            .unwrap_or_default()
    );
    let engine = CoreEngine::new(
        FixtureAsrBackend::new(Vec::new()),
        cleanup.backend,
        dictation,
        store,
        core_dumps_disabled,
    );
    let _ = ENGINE.set(Mutex::new(engine));
    let _ = ACTIVE_SHMEM.set(Mutex::new(None));
    Ok(())
}

fn discover_xpc_models_dir() -> Option<PathBuf> {
    if let Some(override_dir) = std::env::var_os("OWO_SPEAK_MODELS_DIR") {
        let p = PathBuf::from(override_dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let home = PathBuf::from(std::env::var_os("HOME")?);
    let candidates = [
        home.join("Library")
            .join("Containers")
            .join(OWO_CORE_XPC_SERVICE_ID)
            .join("Data")
            .join("Library")
            .join("Application Support")
            .join("owo-speak")
            .join("models"),
        home.join("Library")
            .join("Application Support")
            .join("owo-speak")
            .join("models"),
    ];
    candidates.into_iter().find(|p| p.is_dir())
}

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

unsafe extern "C" fn handle_incoming_peer(peer: RawXpcObject) {
    let policy = peer_auth_policy();
    // SAFETY: `peer` is a freshly delivered inactive `xpc_connection_t` from `xpc_main`.
    unsafe {
        accept_authenticated_peer(peer, &policy, handle_peer_event, std::ptr::null_mut());
    }
}

unsafe extern "C" fn handle_peer_event(peer: RawXpcObject, event: RawXpcObject, _ctx: *mut c_void) {
    // SAFETY: `event` is a live `xpc_object_t` delivered to this event handler.
    let Some(extracted) = (unsafe { extract_event_payload(event, MAX_XPC_FRAME_BYTES) }) else {
        return;
    };

    let reply_bytes = match extracted {
        Ok((req_bytes, maybe_shmem)) => {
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
                engine.handle_raw_frame(&req_bytes)
            } else {
                br#"{"kind":"error","code":"unavailable","message":"core engine unavailable"}"#
                    .to_vec()
            }
        }
        Err(err) => encode_response(&CoreResponse::Error {
            code: "invalid_frame".to_owned(),
            message: err.to_string(),
        })
        .unwrap_or_else(|_| {
            br#"{"kind":"error","code":"invalid_frame","message":"invalid xpc frame"}"#.to_vec()
        }),
    };

    // SAFETY: `peer` and `event` are valid live XPC objects for the duration of this handler.
    unsafe {
        send_reply_payload(peer, event, &reply_bytes);
    }
}
