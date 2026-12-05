//! App-Sandboxed zero-network core engine (`CoreEngine`) and transport seam (`CoreTransport`).
//!
//! Orchestrates `owo-audio` DSP/VAD, `owo-asr`, `owo-dictation` (snippets, phonetic RAG,
//! 7-layer anti-chatbot & prompt-injection guard), `owo-llm` `CleanupBackend` (with mandatory
//! post-turn `zero_kv_cache()`), and `owo-store` AEAD encrypted persistence (`*.owot` + `index.enc`).

use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use owo_asr::{AsrBackend, AsrRequest, HotwordEntry, HotwordHints};
use owo_audio::{
    AudioResampler, EnergySpectralVad, HighPassBiquad, TARGET_SAMPLE_RATE_HZ, VAD_FRAME_SAMPLES,
    VadEngine,
};
use owo_core::{
    AppContext, CleanupLevel, KeyProvider, SessionMode, SpeakConfig, SpeakerLabel, StyleSettings,
    TranscriptRecord, TranscriptSegment,
};
use owo_dictation::{
    DictationPipeline, ExecutionPath, PreparedTurn, ProfileSignals, ProfileSignalsOwned,
    STATIC_SYSTEM_PROMPT, stitch_at_caret,
};
use owo_llm::{CleanupBackend, CleanupRequest};
use owo_store::{
    StoredTranscript, TranscriptAppContext, TranscriptStore, render_transcript_markdown,
    validate_transcript_id,
};
use zeroize::Zeroizing;

use crate::error::{XpcCoreError, XpcCoreResult};
use crate::protocol::{
    BackendConfig, CleanupLifecycleAction, CleanupTextReply, CoreRequest, CoreResponse,
    DictationReply, MAX_INLINE_PCM_SAMPLES, MAX_XPC_FRAME_BYTES, WireHotword, WireTranscript,
    decode_pcm_sidecar, decode_request, decode_response, encode_request, encode_response,
};
use crate::xpc_ffi::{OWO_CORE_XPC_SERVICE_ID, XpcClientConnection, XpcShmemHandle};

/// Narrow transport seam between `owo-ui` and `owo-core.xpc`.
///
/// Production macOS `.app` bundles use [`XpcCoreClient`]; headless integration tests and
/// single-process CLI subcommands use [`InProcessCoreTransport`].
pub trait CoreTransport: Send {
    /// Sends a typed [`CoreRequest`] plus an optional `owo_pcm` sidecar (f32 little-endian) and
    /// returns the typed [`CoreResponse`].
    fn call_with_pcm(
        &mut self,
        request: &CoreRequest,
        pcm: Option<&[u8]>,
    ) -> XpcCoreResult<CoreResponse>;

    /// Sends a typed [`CoreRequest`] and returns the typed [`CoreResponse`].
    fn call(&mut self, request: &CoreRequest) -> XpcCoreResult<CoreResponse> {
        self.call_with_pcm(request, None)
    }
}

/// Backends (re)opened by a [`ReconfigureHook`], with why each fell back (if it did).
pub struct Reconfigured<A, L> {
    /// New ASR backend.
    pub asr: A,
    /// New cleanup backend.
    pub llm: L,
    /// Why the preferred ASR backend is not the active one.
    pub asr_fallback_reason: Option<String>,
    /// Why the preferred cleanup backend is not the active one.
    pub cleanup_fallback_reason: Option<String>,
}

/// Reopens live backends for a [`CoreRequest::Configure`] (only called when the config changed).
pub type ReconfigureHook<A, L> = Box<dyn FnMut(&BackendConfig) -> Reconfigured<A, L> + Send>;

/// Core inference & encrypted storage service hosted inside `dev.constdecimalserrno.owo-speak.core.xpc`.
pub struct CoreEngine<A, L, K>
where
    A: AsrBackend,
    L: CleanupBackend,
    K: KeyProvider,
{
    /// Live ASR backend `transcribe_segment` requests run on.
    asr: A,
    /// Cleanup LLM whose KV cache is wiped after every inference turn.
    llm: L,
    /// Deterministic dictation pipeline: snippets, phonetics, guards and the cleanup prompt builder.
    dictation: DictationPipeline,
    /// Encrypted transcript store that dictation turns persist into.
    store: TranscriptStore<K>,
    /// Whether disabling core dumps at launch succeeded; reported in `Pong`.
    core_dumps_disabled: bool,
    /// Count of KV-cache wipes since launch; reported in `Pong`.
    kv_cache_clears: u64,
    /// Token length of the warmed static system prompt, or `None` while the prefix is cold.
    static_prefix_len: Option<usize>,
    /// Why the preferred ASR backend is not the active one; `None` when it is.
    asr_fallback_reason: Option<String>,
    /// Why the preferred cleanup backend is not the active one; `None` when it is.
    cleanup_fallback_reason: Option<String>,
    /// Launch defaults plus the hook that reopens backends on `Configure`; `None` for a fixed engine.
    reconfigure: Option<(BackendConfig, ReconfigureHook<A, L>)>,
    /// `false` until the first `Configure` on a reconfigurable engine; gates every op but `Ping` and `Configure`.
    configured: bool,
}

impl<A, L, K> CoreEngine<A, L, K>
where
    A: AsrBackend,
    L: CleanupBackend,
    K: KeyProvider,
{
    /// Constructs a new [`CoreEngine`] over the injected ASR, Cleanup LLM, Dictation pipeline,
    /// and AEAD-encrypted [`TranscriptStore`].
    pub fn new(
        asr: A,
        llm: L,
        dictation: DictationPipeline,
        store: TranscriptStore<K>,
        core_dumps_disabled: bool,
    ) -> Self {
        Self {
            asr,
            llm,
            dictation,
            store,
            core_dumps_disabled,
            kv_cache_clears: 0,
            static_prefix_len: None,
            asr_fallback_reason: None,
            cleanup_fallback_reason: None,
            reconfigure: None,
            configured: true,
        }
    }

    /// Builds the `owo-core.xpc` engine: `hook` opens the `defaults` backends now (warm start) and
    /// reopens them whenever [`CoreRequest::Configure`] brings a different config. Every op but
    /// `Ping` and `Configure` fails with `not_configured` until the first `Configure`, so a
    /// relaunched XPC never silently serves the defaults instead of the user's config.
    pub fn reconfigurable(
        defaults: BackendConfig,
        mut hook: ReconfigureHook<A, L>,
        dictation: DictationPipeline,
        store: TranscriptStore<K>,
        core_dumps_disabled: bool,
    ) -> Self {
        let opened = hook(&defaults);
        let mut engine = Self::new(
            opened.asr,
            opened.llm,
            dictation,
            store,
            core_dumps_disabled,
        );
        engine.asr_fallback_reason = opened.asr_fallback_reason;
        engine.cleanup_fallback_reason = opened.cleanup_fallback_reason;
        engine.reconfigure = Some((defaults, hook));
        engine.configured = false;
        engine
    }

    /// Fails with [`XpcCoreError::NotConfigured`] unless the engine is configured or `request` is
    /// `Ping` or `Configure`.
    fn check_configured(&self, request: &CoreRequest) -> XpcCoreResult<()> {
        if self.configured || matches!(request, CoreRequest::Ping | CoreRequest::Configure(_)) {
            Ok(())
        } else {
            Err(XpcCoreError::NotConfigured)
        }
    }

    /// Returns the warmed static system-prompt prefix length in tokens (if warm).
    #[must_use]
    pub fn static_prefix_len(&self) -> Option<usize> {
        self.static_prefix_len
    }

    /// Total number of post-turn `CleanupBackend::zero_kv_cache()` wipes executed.
    #[must_use]
    pub fn kv_cache_clears(&self) -> u64 {
        self.kv_cache_clears
    }

    /// Returns a reference to the encrypted [`TranscriptStore`].
    #[must_use]
    pub fn store(&self) -> &TranscriptStore<K> {
        &self.store
    }

    /// Replaces the active [`DictationPipeline`] (e.g. after dictionary/snippet hot-reload).
    pub fn set_dictation_pipeline(&mut self, dictation: DictationPipeline) {
        self.dictation = dictation;
    }

    /// Returns the active ASR backend identifier.
    #[must_use]
    pub fn asr_backend_name(&self) -> &'static str {
        self.asr.backend_name()
    }

    /// Returns the active cleanup backend identifier (`"qwen3-metal"` or `"deterministic"`).
    #[must_use]
    pub fn cleanup_backend_name(&self) -> &'static str {
        self.llm.backend_name()
    }

    /// Returns the active dictation [`CleanupLevel`].
    #[must_use]
    pub fn cleanup_level(&self) -> CleanupLevel {
        self.dictation.config().cleanup_level
    }

    /// Updates the active dictation [`CleanupLevel`] (`Verbatim`, `Light`, or `Medium`).
    pub fn set_cleanup_level(&mut self, cleanup_level: CleanupLevel) {
        self.dictation.set_cleanup_level(cleanup_level);
    }

    /// Returns the active [`StyleSettings`] applied via `apply_style_preset()`.
    #[must_use]
    pub fn style_settings(&self) -> &StyleSettings {
        &self.dictation.config().style
    }

    /// Updates the active [`StyleSettings`] presets and per-app overrides.
    pub fn set_style_settings(&mut self, style: StyleSettings) {
        self.dictation.set_style_settings(style);
    }

    /// Applies `dictation.cleanup_level` and `style` from a validated [`SpeakConfig`].
    pub fn apply_speak_config(&mut self, speak_config: &SpeakConfig) {
        self.dictation.apply_speak_config(speak_config);
    }

    /// Returns the underlying cleanup backend's current [`owo_llm::RamState`].
    #[must_use]
    pub fn ram_state(&self) -> owo_llm::RamState {
        self.llm.ram_state()
    }

    /// Transitions the cleanup backend to [`owo_llm::RamState::Standby`].
    pub fn enter_standby(&mut self) -> XpcCoreResult<()> {
        self.llm.enter_standby()?;
        Ok(())
    }

    /// Transitions the cleanup backend to [`owo_llm::RamState::DeepSleep`] and invalidates the
    /// warmed static KV prefix length so the next turn re-warms cleanly.
    pub fn enter_deep_sleep(&mut self) -> XpcCoreResult<()> {
        self.static_prefix_len = None;
        self.llm.enter_deep_sleep()?;
        Ok(())
    }

    /// Ensures the cleanup backend weights are resident and active before dictation.
    pub fn ensure_active(&mut self) -> XpcCoreResult<()> {
        self.llm.ensure_active()?;
        Ok(())
    }

    /// Persists an already-formatted dictation transcript (e.g. assembled progressively during
    /// VAD pauses) directly into the encrypted [`TranscriptStore`].
    pub fn save_preformatted_dictation(
        &self,
        record_id: &str,
        clean_text: &str,
        app_context: &AppContext,
    ) -> XpcCoreResult<()> {
        validate_transcript_id(record_id)?;
        if clean_text.trim().is_empty() {
            return Ok(());
        }
        let now_ms = now_unix_ms();
        let record = TranscriptRecord {
            record_id: record_id.to_owned(),
            mode: SessionMode::Dictation,
            created_at_unix_ms: now_ms,
            host_time_ns: 0,
            segments: vec![TranscriptSegment {
                speaker: SpeakerLabel::Me,
                start_ms: 0,
                end_ms: 1_000,
                host_time_ns: 0,
                text: clean_text.to_owned(),
            }],
        };
        let stored = StoredTranscript::new(
            record,
            now_ms,
            derive_dictation_title(clean_text),
            Some(TranscriptAppContext {
                bundle_id: app_context.bundle_id.clone(),
                app_name: app_context.app_name.clone(),
                tone: app_context.tone,
            }),
            clean_text,
        )?;
        self.store.save(&stored)?;
        Ok(())
    }

    /// Handles a raw JSON-encoded IPC request frame and returns a bounded JSON reply frame.
    pub fn handle_raw_frame(&mut self, request_bytes: &[u8]) -> Vec<u8> {
        self.handle_raw_frame_with_pcm(request_bytes, None)
    }

    /// Handles a raw request frame plus its optional `owo_pcm` sidecar. The sidecar is required
    /// on `TranscribeSegment` and rejected on every other op (fail closed).
    pub fn handle_raw_frame_with_pcm(
        &mut self,
        request_bytes: &[u8],
        pcm: Option<&[u8]>,
    ) -> Vec<u8> {
        let response = decode_request(request_bytes)
            .and_then(|req| self.check_configured(&req).map(|()| req))
            .and_then(|req| match (req, pcm) {
                (
                    CoreRequest::TranscribeSegment {
                        hotwords,
                        language_tag,
                        start_host_time,
                        progressive_chunk,
                    },
                    Some(pcm),
                ) => self.transcribe_segment(
                    &hotwords,
                    language_tag,
                    start_host_time,
                    progressive_chunk,
                    decode_pcm_sidecar(pcm)?,
                ),
                (CoreRequest::TranscribeSegment { .. }, None) => Err(missing_pcm()),
                (_, Some(_)) => Err(XpcCoreError::InvalidArgument {
                    field: "pcm",
                    reason: "a PCM sidecar is only accepted on transcribe_segment".to_owned(),
                }),
                (req, None) => self.handle_request(req),
            })
            .unwrap_or_else(|err| CoreResponse::Error {
                code: error_code(&err).to_owned(),
                message: err.to_string(),
            });
        encode_response(&response).unwrap_or_else(|_| {
            br#"{"kind":"error","code":"encode_error","message":"failed to encode response"}"#
                .to_vec()
        })
    }

    /// Runs one ASR segment: converts `hotwords` into hints, wraps the samples (taken, leaving the
    /// zeroizing buffer empty) in an [`AsrRequest`], and returns the wire transcript.
    ///
    /// Fails on an invalid hotword or request, or an ASR error.
    fn transcribe_segment(
        &mut self,
        hotwords: &[WireHotword],
        language_tag: Option<String>,
        start_host_time: u64,
        progressive_chunk: bool,
        mut samples: Zeroizing<Vec<f32>>,
    ) -> XpcCoreResult<CoreResponse> {
        let hints = if hotwords.is_empty() {
            None
        } else {
            let entries = hotwords
                .iter()
                .map(|h| HotwordEntry::new(h.term.clone(), h.aliases.clone()))
                .collect::<Result<Vec<_>, _>>()?;
            Some(HotwordHints::new(entries)?)
        };
        let request = AsrRequest::new(
            std::mem::take(&mut *samples),
            hints,
            language_tag,
            start_host_time,
        )?
        .with_progressive_chunk(progressive_chunk);
        let transcript = self.asr.transcribe_segment(&request)?;
        Ok(CoreResponse::Transcript(WireTranscript::from_transcript(
            &transcript,
        )))
    }

    /// Builds the `Pong` reply: service id, version, hardening state, KV-wipe count, active backend
    /// names, fallback reasons and hotword support.
    fn pong(&self) -> CoreResponse {
        CoreResponse::Pong {
            service_id: OWO_CORE_XPC_SERVICE_ID.to_owned(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
            core_dumps_disabled: self.core_dumps_disabled,
            kv_cache_clears: self.kv_cache_clears,
            asr_backend: Some(self.asr.backend_name().to_owned()),
            cleanup_backend: Some(self.llm.backend_name().to_owned()),
            asr_fallback_reason: self.asr_fallback_reason.clone(),
            cleanup_fallback_reason: self.cleanup_fallback_reason.clone(),
            asr_supports_hotwords: self.asr.supports_hotwords(),
        }
    }

    /// Builds the `CleanupAck` reply carrying the cleanup LLM's current RAM state.
    fn cleanup_ack(&self) -> CoreResponse {
        CoreResponse::CleanupAck {
            ram_state: self.llm.ram_state().into(),
        }
    }

    /// Dispatches a typed [`CoreRequest`], wiping LLM KV caches after every inference turn.
    pub fn handle_request(&mut self, request: CoreRequest) -> XpcCoreResult<CoreResponse> {
        self.check_configured(&request)?;
        match request {
            CoreRequest::Ping => Ok(self.pong()),
            CoreRequest::Configure(config) => {
                let Some((applied, hook)) = self.reconfigure.as_mut() else {
                    return Err(XpcCoreError::Unsupported {
                        operation: "configure",
                    });
                };
                if *applied != config {
                    // Drop the old weights first so two model sets are never resident at once.
                    self.static_prefix_len = None;
                    if let Err(err) = self.llm.enter_deep_sleep() {
                        eprintln!("owo-core-xpc: deep sleep before reconfigure failed: {err}");
                    }
                    let next = hook(&config);
                    *applied = config;
                    self.asr = next.asr;
                    self.llm = next.llm;
                    self.asr_fallback_reason = next.asr_fallback_reason;
                    self.cleanup_fallback_reason = next.cleanup_fallback_reason;
                }
                self.configured = true;
                Ok(self.pong())
            }
            CoreRequest::TranscribeSegment { .. } => Err(missing_pcm()),
            CoreRequest::CleanupWarm { system_prompt } => {
                let handle = self.llm.warm_static_prefix(&system_prompt)?;
                self.static_prefix_len = Some(handle.token_len);
                Ok(CoreResponse::PrefixWarmed {
                    token_len: handle.token_len,
                })
            }
            CoreRequest::CleanupRewrite {
                system_prompt,
                user_turn,
                transcript,
                phonetic_candidates,
                max_tokens,
            } => {
                // A relaunched XPC (or one woken from deep sleep) has a cold prefix: warm first.
                if self.static_prefix_len.is_none() {
                    let handle = self.llm.warm_static_prefix(&system_prompt)?;
                    self.static_prefix_len = Some(handle.token_len);
                }
                let (user_turn, transcript) =
                    (Zeroizing::new(user_turn), Zeroizing::new(transcript));
                let request = CleanupRequest::new(user_turn.as_str(), transcript.as_str())
                    .with_phonetic_candidates(phonetic_candidates.iter().map(Into::into).collect());
                let request = match max_tokens {
                    Some(max) => request.with_max_tokens(max),
                    None => request,
                };
                let response = self.llm.rewrite_with_pld(&request)?;
                Ok(CoreResponse::CleanupText(CleanupTextReply {
                    text: response.text.as_str().to_owned(),
                }))
            }
            CoreRequest::CleanupTruncate { keep_tokens } => {
                self.llm.truncate_kv(keep_tokens)?;
                Ok(self.cleanup_ack())
            }
            CoreRequest::CleanupZeroKv => {
                self.static_prefix_len = None;
                self.llm.zero_kv_cache()?;
                Ok(self.cleanup_ack())
            }
            CoreRequest::CleanupLifecycle { action } => {
                match action {
                    CleanupLifecycleAction::Standby => self.enter_standby()?,
                    CleanupLifecycleAction::DeepSleep => self.enter_deep_sleep()?,
                    CleanupLifecycleAction::EnsureActive => self.ensure_active()?,
                }
                Ok(self.cleanup_ack())
            }
            CoreRequest::DictateText {
                record_id,
                raw_asr,
                app_context,
                code_symbols,
                profile_signals,
                cursor_before,
                cursor_after,
                is_command_mode,
                persist,
            } => {
                let raw_zero = Zeroizing::new(raw_asr);
                let reply = self.run_dictation_text_with_context(
                    &record_id,
                    raw_zero.as_str(),
                    &app_context,
                    &profile_signals,
                    cursor_before.as_deref(),
                    cursor_after.as_deref(),
                    &code_symbols,
                    is_command_mode,
                    persist,
                )?;
                Ok(CoreResponse::Dictation(reply))
            }
            CoreRequest::DictatePcm {
                record_id,
                sample_rate_hz,
                pcm_samples,
                app_context,
                code_symbols,
                persist,
            } => {
                let reply = self.run_dictation_pcm(
                    &record_id,
                    sample_rate_hz,
                    pcm_samples,
                    &app_context,
                    &code_symbols,
                    persist,
                )?;
                Ok(CoreResponse::Dictation(reply))
            }
            CoreRequest::ListTranscripts { offset, limit } => {
                let page = self.store.list(offset, limit)?;
                Ok(CoreResponse::TranscriptList {
                    total: page.total,
                    entries: page.transcripts,
                })
            }
            CoreRequest::GetTranscript { id } => {
                validate_transcript_id(&id)?;
                let stored = self.store.load(&id)?.ok_or_else(|| {
                    XpcCoreError::Store(owo_store::StoreError::TranscriptNotFound {
                        id: id.clone(),
                    })
                })?;
                let markdown = render_transcript_markdown(&stored);
                Ok(CoreResponse::TranscriptDetail {
                    id,
                    title: stored.title.clone(),
                    clean_text: stored.clean_text.clone(),
                    markdown: markdown.as_str().to_owned(),
                })
            }
        }
    }

    /// Runs `owo-audio` HPF + resampling + VAD -> `owo-asr` -> `owo-dictation` -> `owo-llm`
    /// -> optional AEAD `owo-store` persistence over mono PCM samples.
    pub fn run_dictation_pcm(
        &mut self,
        record_id: &str,
        sample_rate_hz: u32,
        pcm_samples: Vec<f32>,
        app_context: &AppContext,
        code_symbols: &[String],
        persist: bool,
    ) -> XpcCoreResult<DictationReply> {
        if pcm_samples.is_empty() || pcm_samples.len() > MAX_INLINE_PCM_SAMPLES {
            return Err(XpcCoreError::InvalidArgument {
                field: "pcm_samples",
                reason: format!(
                    "sample count {} must be in 1..={MAX_INLINE_PCM_SAMPLES}",
                    pcm_samples.len()
                ),
            });
        }
        if !(8_000..=192_000).contains(&sample_rate_hz) {
            return Err(XpcCoreError::InvalidArgument {
                field: "sample_rate_hz",
                reason: format!("sample rate {sample_rate_hz} Hz outside 8000..=192000"),
            });
        }

        let mut samples_buf = Zeroizing::new(pcm_samples);
        let mut hpf = HighPassBiquad::new_80hz(sample_rate_hz)?;
        hpf.process_in_place(samples_buf.as_mut_slice())?;

        let samples_16k = if sample_rate_hz == TARGET_SAMPLE_RATE_HZ {
            samples_buf
        } else {
            let mut resampler = AudioResampler::new(sample_rate_hz, samples_buf.len())?;
            let max_out = resampler.max_output_len(samples_buf.len());
            let mut resampled = Zeroizing::new(vec![0.0_f32; max_out]);
            let written = resampler.process(samples_buf.as_slice(), resampled.as_mut_slice())?;
            resampled.truncate(written);
            resampled
        };

        let mut vad = EnergySpectralVad::new();
        let mut voiced_frames = 0_usize;
        let (vad_chunks, _) = samples_16k.as_chunks::<VAD_FRAME_SAMPLES>();
        for chunk in vad_chunks {
            if vad.process_frame(chunk)?.is_speech {
                voiced_frames += 1;
            }
        }
        if voiced_frames == 0 {
            return Ok(DictationReply {
                record_id: record_id.to_owned(),
                clean_text: String::new(),
                execution_path: "silence_gated".to_owned(),
                guard_violation_count: 0,
                persisted: false,
                kv_cache_cleared: false,
                cleanup_input: None,
                cleanup_output: None,
                guard_violations: Vec::new(),
                used_snippet_hydration: false,
                cleanup_latency_ms: 0,
            });
        }

        let asr_req = AsrRequest::new(samples_16k.to_vec(), None, Some("en-US".to_owned()), 0)?;
        let transcript = self.asr.transcribe_segment(&asr_req)?;
        let raw_text = transcript.full_text();
        if raw_text.expose().trim().is_empty() {
            return Ok(DictationReply {
                record_id: record_id.to_owned(),
                clean_text: String::new(),
                execution_path: "asr_empty".to_owned(),
                guard_violation_count: 0,
                persisted: false,
                kv_cache_cleared: false,
                cleanup_input: None,
                cleanup_output: None,
                guard_violations: Vec::new(),
                used_snippet_hydration: false,
                cleanup_latency_ms: 0,
            });
        }

        self.run_dictation_text(
            record_id,
            raw_text.expose(),
            app_context,
            code_symbols,
            false,
            persist,
        )
    }

    /// Runs `owo-dictation` + `owo-llm` (preserving static prefix via `truncate_kv` while clearing
    /// transient user-turn KV slots) + optional `owo-store`.
    pub fn run_dictation_text(
        &mut self,
        record_id: &str,
        raw_asr: &str,
        app_context: &AppContext,
        code_symbols: &[String],
        is_command_mode: bool,
        persist: bool,
    ) -> XpcCoreResult<DictationReply> {
        self.run_dictation_text_with_context(
            record_id,
            raw_asr,
            app_context,
            &ProfileSignalsOwned::default(),
            None,
            None,
            code_symbols,
            is_command_mode,
            persist,
        )
    }

    /// Runs `owo-dictation` + `owo-llm` with full Accessibility [`ProfileSignalsOwned`] and caret
    /// boundary stitching context (`cursor_before`, `cursor_after`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_dictation_text_with_context(
        &mut self,
        record_id: &str,
        raw_asr: &str,
        app_context: &AppContext,
        profile_signals: &ProfileSignalsOwned,
        cursor_before: Option<&str>,
        cursor_after: Option<&str>,
        code_symbols: &[String],
        is_command_mode: bool,
        persist: bool,
    ) -> XpcCoreResult<DictationReply> {
        validate_transcript_id(record_id)?;
        let cleanup_started = Instant::now();
        let borrowed_signals: ProfileSignals<'_> = profile_signals.as_borrowed();
        let prepared = self.dictation.prepare_turn_with_signals(
            raw_asr,
            app_context,
            &borrowed_signals,
            code_symbols,
            is_command_mode,
        )?;

        let (finalized, kv_cache_cleared, cleanup_input, cleanup_output) = match prepared {
            PreparedTurn::Bypassed(utterance) => {
                let (in_text, out_text) = if utterance.used_snippet_hydration {
                    (None, None)
                } else {
                    (
                        Some(raw_asr.to_owned()),
                        Some(utterance.expose_text().to_owned()),
                    )
                };
                (utterance, false, in_text, out_text)
            }
            PreparedTurn::NeedsLlm(turn) => {
                let has_inline_snippets = turn.has_inline_snippets();
                let post_sentinel_input = if has_inline_snippets {
                    None
                } else {
                    Some(turn.post_sentinel_asr_str().to_owned())
                };
                let prefix_len = match self.static_prefix_len {
                    Some(len) => len,
                    None => {
                        let handle = self.llm.warm_static_prefix(STATIC_SYSTEM_PROMPT)?;
                        self.static_prefix_len = Some(handle.token_len);
                        handle.token_len
                    }
                };
                let cleanup_req = CleanupRequest::from_prompt_bundle(&turn.prompt);
                let llm_result = self.llm.rewrite_with_pld(&cleanup_req);
                // Roll back transient user-turn KV slots while keeping the static system prompt
                // prefix warm across Turn 2..N; fall back to full `zero_kv_cache()` if truncation fails.
                let wipe_res = if self.llm.truncate_kv(prefix_len).is_ok() {
                    Ok(())
                } else {
                    self.static_prefix_len = None;
                    self.llm.zero_kv_cache()
                };
                self.kv_cache_clears = self.kv_cache_clears.saturating_add(1);
                wipe_res?;
                let llm_resp = llm_result?;
                let raw_llm_out = if has_inline_snippets {
                    None
                } else {
                    Some(llm_resp.text.as_str().to_owned())
                };
                let finalized = self
                    .dictation
                    .finalize_turn(PreparedTurn::NeedsLlm(turn), llm_resp.text.as_str())?;
                (finalized, true, post_sentinel_input, raw_llm_out)
            }
        };
        let cleanup_latency_ms =
            u64::try_from(cleanup_started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let guard_violations: Vec<String> = finalized
            .violations
            .iter()
            .map(|v| format!("{v:?}"))
            .collect();
        let used_snippet_hydration = finalized.used_snippet_hydration;

        let raw_clean = finalized.expose_text();
        let clean_text = if !is_command_mode && (cursor_before.is_some() || cursor_after.is_some())
        {
            stitch_at_caret(raw_clean, cursor_before, cursor_after)
        } else {
            raw_clean.to_owned()
        };
        if persist && !clean_text.is_empty() {
            let now_ms = now_unix_ms();
            let record = TranscriptRecord {
                record_id: record_id.to_owned(),
                mode: SessionMode::Dictation,
                created_at_unix_ms: now_ms,
                host_time_ns: 0,
                segments: vec![TranscriptSegment {
                    speaker: SpeakerLabel::Me,
                    start_ms: 0,
                    end_ms: 1_000,
                    host_time_ns: 0,
                    text: clean_text.clone(),
                }],
            };
            let stored = StoredTranscript::new(
                record,
                now_ms,
                derive_dictation_title(clean_text.as_str()),
                Some(TranscriptAppContext {
                    bundle_id: app_context.bundle_id.clone(),
                    app_name: app_context.app_name.clone(),
                    tone: app_context.tone,
                }),
                clean_text.as_str(),
            )?;
            self.store.save(&stored)?;
        }

        Ok(DictationReply {
            record_id: record_id.to_owned(),
            clean_text,
            execution_path: execution_path_label(finalized.path).to_owned(),
            guard_violation_count: guard_violations.len(),
            persisted: persist && !finalized.expose_text().is_empty(),
            kv_cache_cleared,
            cleanup_input,
            cleanup_output,
            guard_violations,
            used_snippet_hydration,
            cleanup_latency_ms,
        })
    }
}

/// Real `libxpc` client transport sending bounded requests to `dev.constdecimalserrno.owo-speak.core.xpc`.
pub struct XpcCoreClient {
    /// The live, authenticated connection every request is sent over.
    connection: XpcClientConnection,
}

impl XpcCoreClient {
    /// Wraps an authenticated, activated [`XpcClientConnection`].
    #[must_use]
    pub fn new(connection: XpcClientConnection) -> Self {
        Self { connection }
    }

    /// Sends a [`CoreRequest`] alongside an optional `xpc_shmem_t` dual-channel PCM ring handle.
    pub fn call_with_shmem(
        &mut self,
        request: &CoreRequest,
        shmem: Option<&XpcShmemHandle>,
    ) -> XpcCoreResult<CoreResponse> {
        let req_bytes = Zeroizing::new(encode_request(request)?);
        let reply_bytes =
            self.connection
                .send_request_sync(&req_bytes, shmem, None, MAX_XPC_FRAME_BYTES)?;
        decode_response(&reply_bytes)
    }
}

impl CoreTransport for XpcCoreClient {
    fn call_with_pcm(
        &mut self,
        request: &CoreRequest,
        pcm: Option<&[u8]>,
    ) -> XpcCoreResult<CoreResponse> {
        let req_bytes = Zeroizing::new(encode_request(request)?);
        let reply_bytes =
            self.connection
                .send_request_sync(&req_bytes, None, pcm, MAX_XPC_FRAME_BYTES)?;
        decode_response(&reply_bytes)
    }
}

/// In-process [`CoreTransport`] adapter exercising the exact same wire-frame codec and
/// [`CoreEngine`] dispatch path for headless tests and standalone CLI execution.
pub struct InProcessCoreTransport<A, L, K>
where
    A: AsrBackend,
    L: CleanupBackend,
    K: KeyProvider,
{
    /// The shared engine; the mutex serialises requests like the real XPC's single handler does.
    engine: Arc<Mutex<CoreEngine<A, L, K>>>,
}

impl<A, L, K> InProcessCoreTransport<A, L, K>
where
    A: AsrBackend,
    L: CleanupBackend,
    K: KeyProvider,
{
    /// Wraps a [`CoreEngine`] behind the wire-encoded [`CoreTransport`] seam.
    #[must_use]
    pub fn new(engine: CoreEngine<A, L, K>) -> Self {
        Self {
            engine: Arc::new(Mutex::new(engine)),
        }
    }

    /// Returns a cloned handle to the underlying engine mutex for assertions in tests.
    #[must_use]
    pub fn engine(&self) -> Arc<Mutex<CoreEngine<A, L, K>>> {
        Arc::clone(&self.engine)
    }
}

impl<A, L, K> CoreTransport for InProcessCoreTransport<A, L, K>
where
    A: AsrBackend,
    L: CleanupBackend,
    K: KeyProvider,
{
    fn call_with_pcm(
        &mut self,
        request: &CoreRequest,
        pcm: Option<&[u8]>,
    ) -> XpcCoreResult<CoreResponse> {
        let req_bytes = Zeroizing::new(encode_request(request)?);
        let reply_bytes = Zeroizing::new({
            let mut guard = self.engine.lock().map_err(|_| XpcCoreError::Transport {
                operation: "in_process_lock",
                detail: "core engine mutex poisoned".to_owned(),
            })?;
            guard.handle_raw_frame_with_pcm(&req_bytes, pcm)
        });
        decode_response(&reply_bytes)
    }
}

/// Error code for ops sent to a reconfigurable engine before its first `Configure`.
pub const NOT_CONFIGURED: &str = "not_configured";

/// Error for a `transcribe_segment` request that arrived without its PCM sidecar.
fn missing_pcm() -> XpcCoreError {
    XpcCoreError::InvalidArgument {
        field: "pcm",
        reason: "transcribe_segment requires a PCM sidecar".to_owned(),
    }
}

/// Wire label for an [`ExecutionPath`], stored in dictation replies.
fn execution_path_label(path: ExecutionPath) -> &'static str {
    match path {
        ExecutionPath::StandaloneSnippet => "standalone_snippet",
        ExecutionPath::CleanFastPath => "clean_fast_path",
        ExecutionPath::ProfileBypass => "profile_bypass",
        ExecutionPath::LlmAccepted => "llm_accepted",
        ExecutionPath::GuardFallback => "guard_fallback",
    }
}

/// Stable wire error code for an [`XpcCoreError`]; callers match on these strings.
fn error_code(err: &XpcCoreError) -> &'static str {
    match err {
        XpcCoreError::InvalidArgument { .. } => "invalid_argument",
        XpcCoreError::SharedMemory { .. } => "shmem_error",
        XpcCoreError::Transport { .. } => "transport_error",
        XpcCoreError::FrameTooLarge { .. } => "frame_too_large",
        XpcCoreError::Codec { .. } => "codec_error",
        XpcCoreError::ArithmeticOverflow { .. } => "arithmetic_overflow",
        XpcCoreError::Unsupported { .. } => "unsupported",
        XpcCoreError::NotConfigured => NOT_CONFIGURED,
        XpcCoreError::Remote { .. } => "remote_error",
        XpcCoreError::Core(_) => "core_error",
        XpcCoreError::Audio(_) => "audio_error",
        XpcCoreError::Asr(_) => "asr_error",
        XpcCoreError::Dictation(_) => "dictation_error",
        XpcCoreError::Llm(_) => "llm_error",
        XpcCoreError::Meeting(_) => "meeting_error",
        XpcCoreError::Store(_) => "store_error",
    }
}

/// Maximum character length for an auto-derived single-line dictation title (`<= MAX_TITLE_CHARS`).
const AUTO_DICTATION_TITLE_MAX_CHARS: usize = 72;

/// Derives a sanitized single-line title (~72 chars, word-boundary trimmed) from cleaned dictation
/// text so `list_transcripts` summaries are immediately readable without decrypting `.owot` files.
#[must_use]
pub fn derive_dictation_title(clean_text: &str) -> Option<String> {
    let mut collapsed = String::new();
    let mut prev_ws = false;
    for ch in clean_text.chars() {
        if ch.is_whitespace() {
            if !collapsed.is_empty() && !prev_ws {
                collapsed.push(' ');
                prev_ws = true;
            }
        } else if !ch.is_control() {
            collapsed.push(ch);
            prev_ws = false;
        }
    }
    let trimmed = collapsed.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.chars().count() <= AUTO_DICTATION_TITLE_MAX_CHARS {
        return Some(trimmed.to_owned());
    }

    let cutoff: String = trimmed
        .chars()
        .take(AUTO_DICTATION_TITLE_MAX_CHARS - 1)
        .collect();
    let word_trimmed = match cutoff.rfind(' ') {
        Some(idx) if idx >= AUTO_DICTATION_TITLE_MAX_CHARS / 2 => cutoff[..idx].trim_end(),
        _ => cutoff.trim_end(),
    };
    Some(format!("{word_trimmed}…"))
}

/// Current Unix time in milliseconds; `0` if the clock is before the epoch, `u64::MAX` on overflow.
fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use super::derive_dictation_title;

    #[test]
    fn derive_dictation_title_handles_short_multiline_long_and_empty_text() {
        assert_eq!(derive_dictation_title("   \n\t  "), None);
        assert_eq!(
            derive_dictation_title("Hi Sarah,\n\nThanks for sending the deck."),
            Some("Hi Sarah, Thanks for sending the deck.".to_owned())
        );

        let long = "We need to benchmark the cold start latency across Apple Silicon unified memory before cutting the release tag tomorrow afternoon.";
        let title = derive_dictation_title(long).unwrap_or_default();
        assert!(title.chars().count() <= 72, "title too long: {title}");
        assert!(title.ends_with('…'));
        assert!(title.starts_with("We need to benchmark"));
    }
}
