//! Client proxies that run `owo-asr` / `owo-llm` backend calls inside `owo-core.xpc`.
//!
//! [`RemoteAsrBackend`] and [`RemoteCleanupBackend`] implement the same backend traits as the
//! in-process engines, so `owo-ui` keeps its pipeline and only the ML runtimes cross the wire.
//! The XPC relaunches with default backends after a crash, so after any transport error the
//! next call resends the `Configure` the proxy was set up with.

use owo_asr::{AsrBackend, AsrError, AsrRequest, AsrResult, AsrTranscript};
use owo_dictation::STATIC_SYSTEM_PROMPT;
use owo_llm::{
    CleanupBackend, CleanupRequest, CleanupResponse, CleanupTelemetry, LlmError, LlmResult,
    PrefixHandle, RamState,
};
use zeroize::Zeroizing;

use crate::engine::{CoreTransport, NOT_CONFIGURED};
use crate::error::{XpcCoreError, XpcCoreResult};
use crate::protocol::{
    BackendConfig, CleanupLifecycleAction, CoreRequest, CoreResponse, WireHotword,
    encode_pcm_sidecar,
};

/// Backend identity reported by `owo-core.xpc` in a `Pong`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CoreBackends {
    /// Active ASR backend name.
    pub asr_backend: Option<String>,
    /// Active cleanup backend name.
    pub cleanup_backend: Option<String>,
    /// Why the preferred ASR backend is not the active one.
    pub asr_fallback_reason: Option<String>,
    /// Why the preferred cleanup backend is not the active one.
    pub cleanup_fallback_reason: Option<String>,
    /// Whether the active ASR backend uses hotwords.
    pub asr_supports_hotwords: bool,
}

impl CoreBackends {
    /// Reads the backend fields of a `Pong` reply; any other reply is an error.
    pub fn from_pong(response: &CoreResponse) -> XpcCoreResult<Self> {
        match response {
            CoreResponse::Pong {
                asr_backend,
                cleanup_backend,
                asr_fallback_reason,
                cleanup_fallback_reason,
                asr_supports_hotwords,
                ..
            } => Ok(Self {
                asr_backend: asr_backend.clone(),
                cleanup_backend: cleanup_backend.clone(),
                asr_fallback_reason: asr_fallback_reason.clone(),
                cleanup_fallback_reason: cleanup_fallback_reason.clone(),
                asr_supports_hotwords: *asr_supports_hotwords,
            }),
            other => Err(unexpected("configure", other)),
        }
    }
}

/// Maps a reported backend name to the `&'static str` the backend traits return.
fn static_backend_name(name: Option<&str>) -> &'static str {
    match name {
        Some("coreml-ane-parakeet-tdt") => "coreml-ane-parakeet-tdt",
        Some("apple-speech-macos26") => "apple-speech-macos26",
        Some("fixture-asr") => "fixture-asr",
        Some("qwen3-metal") => "qwen3-metal",
        Some("deterministic") => "deterministic",
        _ => "xpc-remote",
    }
}

/// Codec error for a reply whose variant does not match the request `operation`.
fn unexpected(operation: &'static str, response: &CoreResponse) -> XpcCoreError {
    XpcCoreError::Codec {
        context: operation,
        message: format!("unexpected reply {response:?}"),
    }
}

/// Transport plus the `Configure` it must (re)send before use.
struct RemoteCore<T> {
    /// Transport every request travels over.
    transport: T,
    /// Config re-sent as `Configure` whenever the XPC may have forgotten it.
    config: BackendConfig,
    /// `true` until `config` is acknowledged, and again after a transport error.
    needs_configure: bool,
    /// Backends the XPC reported on the last `Configure`.
    backends: CoreBackends,
}

impl<T: CoreTransport> RemoteCore<T> {
    /// Builds the core and sends `config` as `Configure` straight away; fails if that call does.
    fn connect(transport: T, config: BackendConfig) -> XpcCoreResult<Self> {
        let mut core = Self {
            transport,
            config,
            needs_configure: true,
            backends: CoreBackends::default(),
        };
        core.ensure_configured()?;
        Ok(core)
    }

    /// Sends `Configure` if one is owed and records the backends the XPC reports; no-op otherwise.
    fn ensure_configured(&mut self) -> XpcCoreResult<()> {
        if self.needs_configure {
            let reply = self.send(&CoreRequest::Configure(self.config.clone()), None)?;
            self.backends = CoreBackends::from_pong(&reply)?;
            self.needs_configure = false;
        }
        Ok(())
    }

    /// Sends one request, turning an error reply into [`XpcCoreError::Remote`].
    ///
    /// A transport failure marks the core as needing `Configure` again, since the XPC may have
    /// relaunched.
    fn send(&mut self, request: &CoreRequest, pcm: Option<&[u8]>) -> XpcCoreResult<CoreResponse> {
        match self.transport.call_with_pcm(request, pcm) {
            Ok(CoreResponse::Error { code, message }) => {
                Err(XpcCoreError::Remote { code, message })
            }
            Ok(reply) => Ok(reply),
            Err(err) => {
                if matches!(err, XpcCoreError::Transport { .. }) {
                    self.needs_configure = true;
                }
                Err(err)
            }
        }
    }

    /// Sends `request` after making sure the core is configured.
    ///
    /// If the XPC answers `not_configured`, configures it and retries once.
    fn call(&mut self, request: &CoreRequest, pcm: Option<&[u8]>) -> XpcCoreResult<CoreResponse> {
        self.ensure_configured()?;
        match self.send(request, pcm) {
            // A silently relaunched XPC starts unconfigured: configure it and retry once.
            Err(XpcCoreError::Remote { code, .. }) if code == NOT_CONFIGURED => {
                self.needs_configure = true;
                self.ensure_configured()?;
                self.send(request, pcm)
            }
            other => other,
        }
    }
}

/// [`AsrBackend`] that transcribes inside `owo-core.xpc` (PCM travels as the `owo_pcm` sidecar).
pub struct RemoteAsrBackend<T: CoreTransport> {
    /// Shared configure-and-retry core that owns the transport.
    core: RemoteCore<T>,
}

impl<T: CoreTransport> RemoteAsrBackend<T> {
    /// Sends `config` as `Configure` and returns the proxy plus the backends the XPC reported.
    pub fn connect(transport: T, config: BackendConfig) -> XpcCoreResult<(Self, CoreBackends)> {
        let core = RemoteCore::connect(transport, config)?;
        let backends = core.backends.clone();
        Ok((Self { core }, backends))
    }
}

/// Maps a transport failure to `BackendUnavailable` and any other error to `InferenceFailed`.
fn asr_error(err: XpcCoreError) -> AsrError {
    match err {
        XpcCoreError::Transport { .. } => AsrError::BackendUnavailable {
            backend: "owo-core.xpc",
            reason: err.to_string(),
        },
        other => AsrError::InferenceFailed {
            backend: "owo-core.xpc",
            detail: other.to_string(),
        },
    }
}

impl<T: CoreTransport> AsrBackend for RemoteAsrBackend<T> {
    fn transcribe_segment(&mut self, request: &AsrRequest) -> AsrResult<AsrTranscript> {
        let hotwords = request
            .hotwords()
            .map(|hints| {
                hints
                    .entries()
                    .iter()
                    .map(|entry| WireHotword {
                        term: entry.term().to_owned(),
                        aliases: entry.aliases().map(str::to_owned).collect(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let wire = CoreRequest::TranscribeSegment {
            hotwords,
            language_tag: request.language_tag().map(str::to_owned),
            start_host_time: request.start_host_time(),
            progressive_chunk: request.is_progressive_chunk(),
        };
        let pcm = encode_pcm_sidecar(request.samples_16k());
        match self.core.call(&wire, Some(&pcm)).map_err(asr_error)? {
            CoreResponse::Transcript(transcript) => transcript.to_transcript(),
            other => Err(asr_error(unexpected("transcribe_segment", &other))),
        }
    }

    fn supports_hotwords(&self) -> bool {
        self.core.backends.asr_supports_hotwords
    }

    fn backend_name(&self) -> &'static str {
        static_backend_name(self.core.backends.asr_backend.as_deref())
    }
}

/// [`CleanupBackend`] that runs cleanup inside `owo-core.xpc`. Cleanup telemetry is not carried
/// over the wire, so its `CleanupResponse::telemetry` is all zeros.
pub struct RemoteCleanupBackend<T: CoreTransport> {
    /// Shared configure-and-retry core that owns the transport.
    core: RemoteCore<T>,
    /// Last prompt passed to `warm_static_prefix`, kept so it can be re-sent after a relaunch.
    system_prompt: Option<String>,
    /// RAM state from the last `CleanupAck`.
    ram_state: RamState,
}

impl<T: CoreTransport> RemoteCleanupBackend<T> {
    /// Sends `config` as `Configure` and returns the proxy plus the backends the XPC reported.
    pub fn connect(transport: T, config: BackendConfig) -> XpcCoreResult<(Self, CoreBackends)> {
        let core = RemoteCore::connect(transport, config)?;
        let backends = core.backends.clone();
        Ok((
            Self {
                core,
                system_prompt: None,
                ram_state: RamState::Active,
            },
            backends,
        ))
    }

    /// Sends a cleanup-lifecycle `request` and stores the RAM state the XPC acknowledges; any other
    /// reply is a codec error.
    fn ack(&mut self, request: &CoreRequest) -> LlmResult<()> {
        match self.core.call(request, None).map_err(llm_error)? {
            CoreResponse::CleanupAck { ram_state } => {
                self.ram_state = ram_state.into();
                Ok(())
            }
            other => Err(llm_error(unexpected("cleanup", &other))),
        }
    }

    /// Sends `action` as a `CleanupLifecycle` request and records the acknowledged RAM state.
    fn lifecycle(&mut self, action: CleanupLifecycleAction) -> LlmResult<()> {
        self.ack(&CoreRequest::CleanupLifecycle { action })
    }
}

/// Maps a transport failure to `BackendUnavailable` and any other error to `InferenceFailed`.
fn llm_error(err: XpcCoreError) -> LlmError {
    match err {
        XpcCoreError::Transport { .. } => LlmError::BackendUnavailable {
            reason: err.to_string(),
        },
        other => LlmError::InferenceFailed {
            context: "owo-core.xpc",
            detail: other.to_string(),
        },
    }
}

impl<T: CoreTransport> CleanupBackend for RemoteCleanupBackend<T> {
    fn warm_static_prefix(&mut self, system_prompt: &str) -> LlmResult<PrefixHandle> {
        self.system_prompt = Some(system_prompt.to_owned());
        let request = CoreRequest::CleanupWarm {
            system_prompt: system_prompt.to_owned(),
        };
        match self.core.call(&request, None).map_err(llm_error)? {
            CoreResponse::PrefixWarmed { token_len } => Ok(PrefixHandle { token_len }),
            other => Err(llm_error(unexpected("cleanup_warm", &other))),
        }
    }

    fn truncate_kv(&mut self, keep_tokens: usize) -> LlmResult<()> {
        self.ack(&CoreRequest::CleanupTruncate { keep_tokens })
    }

    fn rewrite_with_pld(&mut self, request: &CleanupRequest) -> LlmResult<CleanupResponse> {
        let wire = CoreRequest::CleanupRewrite {
            system_prompt: self
                .system_prompt
                .clone()
                .unwrap_or_else(|| STATIC_SYSTEM_PROMPT.to_owned()),
            user_turn: request.user_turn().to_owned(),
            transcript: request.raw_asr_transcript().to_owned(),
            phonetic_candidates: request
                .phonetic_candidates()
                .iter()
                .map(Into::into)
                .collect(),
            max_tokens: request.max_tokens(),
        };
        // `CoreRequest` has no `Drop`, so wipe the text copies by hand once sent.
        let result = self.core.call(&wire, None);
        if let CoreRequest::CleanupRewrite {
            mut user_turn,
            mut transcript,
            ..
        } = wire
        {
            zeroize::Zeroize::zeroize(&mut user_turn);
            zeroize::Zeroize::zeroize(&mut transcript);
        }
        match result.map_err(llm_error)? {
            CoreResponse::CleanupText(mut reply) => Ok(CleanupResponse {
                text: Zeroizing::new(std::mem::take(&mut reply.text)),
                telemetry: CleanupTelemetry {
                    prefill_tokens: 0,
                    decode_tokens: 0,
                    forward_steps: 0,
                    pld_accept_rate: 0.0,
                    prefill_ms: 0.0,
                    decode_ms: 0.0,
                },
            }),
            other => Err(llm_error(unexpected("cleanup_rewrite", &other))),
        }
    }

    fn zero_kv_cache(&mut self) -> LlmResult<()> {
        self.ack(&CoreRequest::CleanupZeroKv)
    }

    fn ram_state(&self) -> RamState {
        self.ram_state
    }

    fn enter_standby(&mut self) -> LlmResult<()> {
        self.lifecycle(CleanupLifecycleAction::Standby)
    }

    fn enter_deep_sleep(&mut self) -> LlmResult<()> {
        self.lifecycle(CleanupLifecycleAction::DeepSleep)
    }

    fn ensure_active(&mut self) -> LlmResult<()> {
        self.lifecycle(CleanupLifecycleAction::EnsureActive)
    }

    fn backend_name(&self) -> &'static str {
        static_backend_name(self.core.backends.cleanup_backend.as_deref())
    }
}
