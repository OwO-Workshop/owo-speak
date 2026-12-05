//! App-Sandboxed zero-network XPC core service (`dev.constdecimalserrno.owo-speak.core.xpc`)
//! and zero-copy 256 KiB `mmap(MAP_SHARED | MAP_ANON)` `xpc_shmem` dual-channel PCM ring
//! for OwO Speak (`aarch64-apple-darwin`, macOS 15/26+ exclusively).

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

/// Core inference & encrypted storage engine and transport seams.
pub mod engine;
/// Typed errors for `owo-core-xpc`.
pub mod error;
/// Live local ASR discovery (CoreML ANE Parakeet TDT, else Apple on-device Speech).
pub mod live_asr;
/// Live local cleanup backend selector (`owo-qwen3-metal` + deterministic fallback).
pub mod live_backend;
/// Bounded, redacted XPC wire request/response protocol.
pub mod protocol;
/// `AsrBackend` / `CleanupBackend` proxies that run inside `owo-core.xpc`.
pub mod remote;
/// Zero-copy 256 KiB dual-channel `mmap` SPSC PCM ring (`Ch0: Me` + `Ch1: Others`).
pub mod shmem;
/// Audited `libxpc` FFI wrapper enforcing peer code-signing auth before activation.
pub mod xpc_ffi;

pub use engine::{
    CoreEngine, CoreTransport, InProcessCoreTransport, ReconfigureHook, Reconfigured, XpcCoreClient,
};
pub use error::{XpcCoreError, XpcCoreResult};
pub use live_asr::{
    LiveAsrBox, LiveAsrFlavor, LiveAsrProbe, approved_model_root_for,
    discover_coreml_parakeet_config, open_live_asr_backend, open_live_asr_backend_for_model,
    probe_live_asr_backend,
};
pub use live_backend::{
    LiveCleanupBackend, LiveCleanupResolution, default_models_dir, discover_qwen3_model_dir,
    is_valid_qwen3_bundle_dir, open_live_cleanup_backend, resolve_live_cleanup_backend,
    xpc_models_dir,
};
pub use protocol::{
    BackendConfig, CleanupLifecycleAction, CleanupTextReply, CoreRequest, CoreResponse,
    DictationReply, MAX_INLINE_PCM_SAMPLES, MAX_XPC_FRAME_BYTES, MAX_XPC_PCM_BYTES, WireCandidate,
    WireHotword, WireRamState, WireSegment, WireTranscript, WireWord, decode_pcm_sidecar,
    decode_request, decode_response, encode_pcm_sidecar, encode_request, encode_response,
};
pub use remote::{CoreBackends, RemoteAsrBackend, RemoteCleanupBackend};
pub use shmem::{
    DUAL_SHMEM_CHANNEL_SAMPLES, DUAL_SHMEM_MIN_BYTES, DualChannelShmemRing, ShmemChannel,
    ShmemMicConsumer, ShmemTapConsumer,
};
pub use xpc_ffi::{
    OWO_CORE_XPC_SERVICE_ID, OWO_UI_BUNDLE_ID, RawXpcEventCallback, RawXpcObject,
    RawXpcPeerCallback, XPC_KEY_PAYLOAD, XPC_KEY_PCM, XPC_KEY_SHMEM, XpcClientConnection,
    XpcPeerAuthPolicy, XpcShmemHandle, accept_authenticated_peer, extract_event_payload,
    run_xpc_main, send_reply_payload,
};
