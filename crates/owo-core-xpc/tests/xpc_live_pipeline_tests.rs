//! Live pipeline over the XPC wire (#107): `TranscribeSegment` + `owo_pcm` sidecar, remote
//! cleanup ops, `Configure`, and the `RemoteAsrBackend` / `RemoteCleanupBackend` proxies, all
//! driven through `InProcessCoreTransport` so they exercise the exact wire codec.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use owo_asr::{
    AsrBackend, AsrRequest, AsrResult, AsrSegment, AsrTranscript, FixtureAsrBackend,
    FixtureResponse, HotwordEntry, HotwordHints, MAX_SEGMENT_SAMPLES, WordSpan,
};
use owo_core::{AppContext, CleanupProvider, InMemoryKeyProvider, ToneProfile};
use owo_core_xpc::{
    BackendConfig, CoreBackends, CoreEngine, CoreRequest, CoreResponse, CoreTransport,
    InProcessCoreTransport, MAX_XPC_PCM_BYTES, ReconfigureHook, Reconfigured, RemoteAsrBackend,
    RemoteCleanupBackend, WireCandidate, XpcCoreError, XpcCoreResult, decode_request,
    decode_response, encode_pcm_sidecar,
};
use owo_dictation::{
    DictationPipeline, PhoneticCategory, PhoneticIndex, PipelineConfig, ProfileSignalsOwned,
    STATIC_SYSTEM_PROMPT, SnippetEngine,
};
use owo_llm::{CleanupBackend, CleanupRequest, DeterministicCleanupBackend, RamState};
use owo_store::TranscriptStore;

type TestResult = Result<(), Box<dyn std::error::Error>>;
type TestEngine<A> = CoreEngine<A, DeterministicCleanupBackend, InMemoryKeyProvider>;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_test_dir(label: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = base.join(format!("owo-xpc-live-{label}-{}-{seq}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn empty_dictation() -> Result<DictationPipeline, Box<dyn std::error::Error>> {
    Ok(DictationPipeline::new(
        SnippetEngine::compile(Vec::new())?,
        PhoneticIndex::build(Vec::new())?,
        PipelineConfig::default(),
    ))
}

fn engine_with<A: AsrBackend>(
    label: &str,
    asr: A,
) -> Result<TestEngine<A>, Box<dyn std::error::Error>> {
    let store = TranscriptStore::open(temp_test_dir(label)?, InMemoryKeyProvider::new())?;
    Ok(CoreEngine::new(
        asr,
        DeterministicCleanupBackend::new(),
        empty_dictation()?,
        store,
        false,
    ))
}

/// The XPC's shape: backends opened by `hook` for `test_config()`, unconfigured until the
/// first `Configure`.
fn reconfigurable<A: AsrBackend>(
    label: &str,
    hook: ReconfigureHook<A, DeterministicCleanupBackend>,
) -> Result<TestEngine<A>, Box<dyn std::error::Error>> {
    let store = TranscriptStore::open(temp_test_dir(label)?, InMemoryKeyProvider::new())?;
    Ok(CoreEngine::reconfigurable(
        test_config(),
        hook,
        empty_dictation()?,
        store,
        false,
    ))
}

fn test_config() -> BackendConfig {
    BackendConfig {
        asr_model_id: "parakeet-tdt-0.6b-v2".to_owned(),
        cleanup_provider: CleanupProvider::Auto,
        cleanup_model_id: "qwen3-1.7b".to_owned(),
        lora_adapter_path: None,
    }
}

/// Reconfigurable engine whose hook counts every (re)open.
fn reconfigurable_engine(
    label: &str,
    reopens: Arc<AtomicUsize>,
) -> Result<TestEngine<FixtureAsrBackend>, Box<dyn std::error::Error>> {
    reconfigurable(
        label,
        Box::new(move |config: &BackendConfig| {
            reopens.fetch_add(1, Ordering::SeqCst);
            Reconfigured {
                asr: FixtureAsrBackend::new(Vec::new()).with_hotwords_support(false),
                llm: DeterministicCleanupBackend::new(),
                asr_fallback_reason: Some(format!("no parakeet for {}", config.asr_model_id)),
                cleanup_fallback_reason: None,
            }
        }),
    )
}

/// Records what reached the ASR backend inside the "XPC" and returns a fixed transcript.
struct RecordingAsr {
    seen: Arc<Mutex<Vec<String>>>,
}

impl AsrBackend for RecordingAsr {
    fn transcribe_segment(&mut self, request: &AsrRequest) -> AsrResult<AsrTranscript> {
        let terms = request
            .hotwords()
            .map(|h| {
                h.entries()
                    .iter()
                    .map(|e| format!("{}={}", e.term(), e.aliases().collect::<Vec<_>>().join("|")))
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .unwrap_or_default();
        if let Ok(mut seen) = self.seen.lock() {
            seen.push(format!(
                "n={} lang={:?} t={} prog={} hot={terms}",
                request.samples_16k().len(),
                request.language_tag(),
                request.start_host_time(),
                request.is_progressive_chunk(),
            ));
        }
        let word = WordSpan::new("Kubernetes", 0, 400, 0.9)?;
        Ok(AsrTranscript {
            segments: vec![AsrSegment::new(
                "deploy Kubernetes",
                0,
                500,
                vec![word],
                0.9,
            )?],
            metrics: owo_asr::AsrMetrics {
                audio_duration_ms: 500,
                inference_ms: 3.0,
                ..owo_asr::AsrMetrics::default()
            },
        })
    }

    fn supports_hotwords(&self) -> bool {
        true
    }

    fn backend_name(&self) -> &'static str {
        "fixture-asr"
    }
}

fn speech_samples(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i % 32) as f32 / 32.0) - 0.5).collect()
}

fn transcribe_request() -> CoreRequest {
    CoreRequest::TranscribeSegment {
        hotwords: Vec::new(),
        language_tag: Some("en-US".to_owned()),
        start_host_time: 0,
        progressive_chunk: false,
    }
}

fn reply_for(
    engine: &mut TestEngine<FixtureAsrBackend>,
    request: &CoreRequest,
    pcm: Option<&[u8]>,
) -> XpcCoreResult<CoreResponse> {
    let bytes = owo_core_xpc::encode_request(request)?;
    decode_response(&engine.handle_raw_frame_with_pcm(&bytes, pcm))
}

fn error_code(resp: &CoreResponse) -> Option<&str> {
    match resp {
        CoreResponse::Error { code, .. } => Some(code.as_str()),
        _ => None,
    }
}

#[test]
fn transcribe_segment_round_trips_through_remote_asr_with_hotwords() -> TestResult {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let hook_seen = Arc::clone(&seen);
    let engine = reconfigurable(
        "asr-roundtrip",
        Box::new(move |_: &BackendConfig| Reconfigured {
            asr: RecordingAsr {
                seen: Arc::clone(&hook_seen),
            },
            llm: DeterministicCleanupBackend::new(),
            asr_fallback_reason: None,
            cleanup_fallback_reason: None,
        }),
    )?;
    let (mut asr, backends) =
        RemoteAsrBackend::connect(InProcessCoreTransport::new(engine), test_config())?;
    assert_eq!(backends.asr_backend.as_deref(), Some("fixture-asr"));
    assert!(backends.asr_supports_hotwords);
    assert!(asr.supports_hotwords());
    assert_eq!(asr.backend_name(), "fixture-asr");

    let hints = HotwordHints::new(vec![HotwordEntry::new(
        "Kubernetes",
        vec!["cooper netties".to_owned()],
    )?])?;
    let request = AsrRequest::new(
        speech_samples(1_600),
        Some(hints),
        Some("en-US".to_owned()),
        42,
    )?
    .with_progressive_chunk(true);
    let transcript = asr.transcribe_segment(&request)?;
    assert_eq!(transcript.full_text().expose(), "deploy Kubernetes");
    assert_eq!(transcript.segments.len(), 1);
    assert_eq!(transcript.total_words(), 1);
    assert_eq!(transcript.metrics.audio_duration_ms, 500);

    let seen = seen.lock().map_err(|_| "poisoned")?.clone();
    assert_eq!(
        seen,
        vec!["n=1600 lang=Some(\"en-US\") t=42 prog=true hot=Kubernetes=cooper netties".to_owned()]
    );
    Ok(())
}

#[test]
fn pcm_sidecar_is_required_bounded_and_only_on_transcribe() -> TestResult {
    let mut engine = engine_with(
        "pcm-bounds",
        FixtureAsrBackend::new(vec![FixtureResponse::Text {
            text: "ok".to_owned(),
            confidence: 0.9,
            delay: None,
        }]),
    )?;
    let req = transcribe_request();

    let missing = reply_for(&mut engine, &req, None)?;
    assert_eq!(error_code(&missing), Some("invalid_argument"));

    let empty = reply_for(&mut engine, &req, Some(&[]))?;
    assert_eq!(error_code(&empty), Some("invalid_argument"));

    let ragged = reply_for(&mut engine, &req, Some(&[0, 0, 0, 0, 1]))?;
    assert_eq!(error_code(&ragged), Some("invalid_argument"));

    let oversize = vec![0_u8; MAX_XPC_PCM_BYTES + 4];
    let too_big = reply_for(&mut engine, &req, Some(&oversize))?;
    assert_eq!(error_code(&too_big), Some("invalid_argument"));
    assert_eq!(MAX_XPC_PCM_BYTES, MAX_SEGMENT_SAMPLES * 4);

    let nan = encode_pcm_sidecar(&[0.1, f32::NAN, 0.2]);
    let nan_reply = reply_for(&mut engine, &req, Some(&nan))?;
    assert_eq!(error_code(&nan_reply), Some("asr_error"));

    let pcm = encode_pcm_sidecar(&speech_samples(800));
    let on_ping = reply_for(&mut engine, &CoreRequest::Ping, Some(&pcm))?;
    assert_eq!(error_code(&on_ping), Some("invalid_argument"));

    match reply_for(&mut engine, &req, Some(&pcm))? {
        CoreResponse::Transcript(t) => assert_eq!(t.to_transcript()?.full_text().expose(), "ok"),
        other => return Err(format!("unexpected transcribe reply: {other:?}").into()),
    }
    Ok(())
}

fn chat_context() -> AppContext {
    AppContext {
        bundle_id: "com.tinyspeck.slackmacgap".to_owned(),
        app_name: "Slack".to_owned(),
        tone: ToneProfile::Casual,
        selected_text: None,
        surrounding_context: None,
        is_secure_field: false,
    }
}

#[test]
fn remote_cleanup_engine_matches_in_process_engine() -> TestResult {
    let inner = reconfigurable_engine("cleanup-inner", Arc::new(AtomicUsize::new(0)))?;
    let transport = InProcessCoreTransport::new(inner);
    let inner_handle = transport.engine();
    let (remote, backends) = RemoteCleanupBackend::connect(transport, test_config())?;
    assert_eq!(backends.cleanup_backend.as_deref(), Some("deterministic"));
    assert_eq!(remote.backend_name(), "deterministic");

    let dictation = || -> Result<DictationPipeline, Box<dyn std::error::Error>> {
        Ok(DictationPipeline::new(
            SnippetEngine::compile(Vec::new())?,
            PhoneticIndex::build(Vec::new())?,
            PipelineConfig::default(),
        ))
    };
    let mut outer = CoreEngine::new(
        FixtureAsrBackend::new(Vec::new()),
        remote,
        dictation()?,
        TranscriptStore::open(temp_test_dir("cleanup-outer")?, InMemoryKeyProvider::new())?,
        false,
    );
    let mut local = engine_with("cleanup-local", FixtureAsrBackend::new(Vec::new()))?;

    for (i, raw) in [
        "um so we should uh deploy tomorrow morning",
        "let us meet at three no wait four",
        "send the report to the team by friday",
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("rec-{i}");
        let ctx = chat_context();
        let signals = ProfileSignalsOwned::default();
        let via_xpc = outer.run_dictation_text_with_context(
            &id,
            raw,
            &ctx,
            &signals,
            None,
            None,
            &[],
            false,
            false,
        )?;
        let in_proc = local.run_dictation_text_with_context(
            &id,
            raw,
            &ctx,
            &signals,
            None,
            None,
            &[],
            false,
            false,
        )?;
        assert_eq!(via_xpc.clean_text, in_proc.clean_text, "input {raw:?}");
        assert_eq!(via_xpc.execution_path, in_proc.execution_path);
    }
    assert!(outer.static_prefix_len().is_some());
    let inner_prefix = inner_handle
        .lock()
        .map_err(|_| "poisoned")?
        .static_prefix_len();
    assert_eq!(inner_prefix, outer.static_prefix_len());
    Ok(())
}

#[test]
fn rewrite_on_never_warmed_engine_warms_first() -> TestResult {
    let mut engine = engine_with("cold-rewrite", FixtureAsrBackend::new(Vec::new()))?;
    assert_eq!(engine.static_prefix_len(), None);
    let reply = engine.handle_request(CoreRequest::CleanupRewrite {
        system_prompt: STATIC_SYSTEM_PROMPT.to_owned(),
        user_turn: "<TRANSCRIPT_1>um hello there</TRANSCRIPT_1>".to_owned(),
        transcript: "um hello there".to_owned(),
        phonetic_candidates: vec![WireCandidate {
            canonical: "Kubernetes".to_owned(),
            category: PhoneticCategory::PersonalVocab,
            score: 0.5,
            matched_ngram: "cooper netties".to_owned(),
            case_sensitive: true,
        }],
        max_tokens: Some(64),
    })?;
    assert!(matches!(reply, CoreResponse::CleanupText(_)));
    assert!(engine.static_prefix_len().is_some());

    match engine.handle_request(CoreRequest::CleanupLifecycle {
        action: owo_core_xpc::CleanupLifecycleAction::DeepSleep,
    })? {
        CoreResponse::CleanupAck { ram_state } => {
            assert_eq!(RamState::from(ram_state), RamState::DeepSleep);
        }
        other => return Err(format!("unexpected lifecycle reply: {other:?}").into()),
    }
    assert_eq!(engine.static_prefix_len(), None);
    Ok(())
}

#[test]
fn configure_reopens_only_on_change_and_pong_reports_fallbacks() -> TestResult {
    let reopens = Arc::new(AtomicUsize::new(0));
    let mut engine = reconfigurable_engine("configure", Arc::clone(&reopens))?;
    // The warm-start open at construction.
    assert_eq!(reopens.load(Ordering::SeqCst), 1);

    let pong = |resp: CoreResponse| -> Result<CoreBackends, Box<dyn std::error::Error>> {
        Ok(CoreBackends::from_pong(&resp)?)
    };
    let same = pong(engine.handle_request(CoreRequest::Configure(test_config()))?)?;
    assert_eq!(reopens.load(Ordering::SeqCst), 1);
    assert_eq!(
        same.asr_fallback_reason.as_deref(),
        Some("no parakeet for parakeet-tdt-0.6b-v2")
    );
    assert!(!same.asr_supports_hotwords);

    let changed = BackendConfig {
        asr_model_id: "parakeet-tdt-0.6b-v3".to_owned(),
        ..test_config()
    };
    let after = pong(engine.handle_request(CoreRequest::Configure(changed.clone()))?)?;
    assert_eq!(reopens.load(Ordering::SeqCst), 2);
    assert_eq!(
        after.asr_fallback_reason.as_deref(),
        Some("no parakeet for parakeet-tdt-0.6b-v3")
    );
    assert_eq!(after.cleanup_fallback_reason, None);

    pong(engine.handle_request(CoreRequest::Configure(changed))?)?;
    assert_eq!(reopens.load(Ordering::SeqCst), 2);

    let mut no_hook = engine_with("configure-nohook", FixtureAsrBackend::new(Vec::new()))?;
    let bytes = owo_core_xpc::encode_request(&CoreRequest::Configure(test_config()))?;
    let reply = decode_response(&no_hook.handle_raw_frame(&bytes))?;
    assert_eq!(error_code(&reply), Some("unsupported"));
    Ok(())
}

fn op_name(request: &CoreRequest) -> String {
    format!("{request:?}")
        .split(['(', ' ', '{'])
        .next()
        .unwrap_or_default()
        .to_owned()
}

/// Wraps a real transport, fails the first non-`Configure` call with a transport error and logs
/// every op sent.
struct FlakyTransport<T> {
    inner: T,
    fail_next: bool,
    ops: Arc<Mutex<Vec<String>>>,
}

impl<T: CoreTransport> CoreTransport for FlakyTransport<T> {
    fn call_with_pcm(
        &mut self,
        request: &CoreRequest,
        pcm: Option<&[u8]>,
    ) -> XpcCoreResult<CoreResponse> {
        let op = op_name(request);
        if let Ok(mut ops) = self.ops.lock() {
            ops.push(op.clone());
        }
        if self.fail_next && op != "CoreRequest::Configure" {
            self.fail_next = false;
            return Err(XpcCoreError::Transport {
                operation: "test",
                detail: "connection interrupted".to_owned(),
            });
        }
        self.inner.call_with_pcm(request, pcm)
    }
}

#[test]
fn remote_backends_resend_configure_after_transport_error() -> TestResult {
    let ops = Arc::new(Mutex::new(Vec::new()));
    let transport = FlakyTransport {
        inner: InProcessCoreTransport::new(reconfigurable_engine(
            "flaky",
            Arc::new(AtomicUsize::new(0)),
        )?),
        fail_next: true,
        ops: Arc::clone(&ops),
    };
    let (mut cleanup, _) = RemoteCleanupBackend::connect(transport, test_config())?;

    assert!(cleanup.warm_static_prefix(STATIC_SYSTEM_PROMPT).is_err());
    cleanup.warm_static_prefix(STATIC_SYSTEM_PROMPT)?;
    let out = cleanup.rewrite_with_pld(&CleanupRequest::new(
        "<TRANSCRIPT_1>um hello there</TRANSCRIPT_1>",
        "um hello there",
    ))?;
    assert!(!out.text.is_empty());
    cleanup.enter_standby()?;
    assert_eq!(cleanup.ram_state(), RamState::Standby);

    let ops = ops.lock().map_err(|_| "poisoned")?.clone();
    assert_eq!(
        ops,
        [
            "CoreRequest::Configure",
            "CoreRequest::CleanupWarm",
            "CoreRequest::Configure",
            "CoreRequest::CleanupWarm",
            "CoreRequest::CleanupRewrite",
            "CoreRequest::CleanupLifecycle",
        ]
    );
    Ok(())
}

#[test]
fn new_ops_reject_unknown_fields_and_redact_text_in_debug() -> TestResult {
    for frame in [
        br#"{"op":"cleanup_zero_kv","x":1}"#.as_slice(),
        br#"{"op":"cleanup_warm","system_prompt":"s","x":1}"#,
        br#"{"op":"cleanup_truncate","keep_tokens":3,"x":1}"#,
        br#"{"op":"transcribe_segment","start_host_time":0,"x":1}"#,
        br#"{"op":"transcribe_segment","start_host_time":0,"hotwords":[{"term":"a","x":1}]}"#,
        br#"{"op":"configure","asr_model_id":"a","cleanup_provider":"auto","cleanup_model_id":"b","x":1}"#,
        br#"{"op":"cleanup_lifecycle","action":"deep_sleep","x":1}"#,
        br#"{"op":"cleanup_rewrite","system_prompt":"s","user_turn":"u","transcript":"t","x":1}"#,
    ] {
        assert!(
            matches!(decode_request(frame), Err(XpcCoreError::Codec { .. })),
            "accepted {}",
            String::from_utf8_lossy(frame)
        );
    }
    assert!(matches!(
        decode_request(br#"{"op":"cleanup_zero_kv"}"#)?,
        CoreRequest::CleanupZeroKv
    ));

    let secret = "my secret dictation";
    let req = CoreRequest::CleanupRewrite {
        system_prompt: "sys".to_owned(),
        user_turn: secret.to_owned(),
        transcript: secret.to_owned(),
        phonetic_candidates: Vec::new(),
        max_tokens: None,
    };
    assert!(!format!("{req:?}").contains(secret));
    let hot = CoreRequest::TranscribeSegment {
        hotwords: vec![owo_core_xpc::WireHotword {
            term: secret.to_owned(),
            aliases: Vec::new(),
        }],
        language_tag: None,
        start_host_time: 0,
        progressive_chunk: false,
    };
    assert!(!format!("{hot:?}").contains(secret));
    let text = CoreResponse::CleanupText(owo_core_xpc::CleanupTextReply {
        text: secret.to_owned(),
    });
    assert!(!format!("{text:?}").contains(secret));
    let wire = owo_core_xpc::WireTranscript::from_transcript(&AsrTranscript {
        segments: vec![AsrSegment::new(secret, 0, 10, Vec::new(), 0.5)?],
        metrics: owo_asr::AsrMetrics::default(),
    });
    assert!(!format!("{:?}", CoreResponse::Transcript(wire)).contains(secret));
    Ok(())
}

#[test]
fn unconfigured_engine_rejects_ops_until_configure() -> TestResult {
    let mut engine = reconfigurable_engine("unconfigured", Arc::new(AtomicUsize::new(0)))?;
    let bytes = owo_core_xpc::encode_request(&CoreRequest::CleanupZeroKv)?;
    let reply = decode_response(&engine.handle_raw_frame(&bytes))?;
    assert_eq!(error_code(&reply), Some("not_configured"));
    let pcm = encode_pcm_sidecar(&speech_samples(800));
    let reply = reply_for(&mut engine, &transcribe_request(), Some(&pcm))?;
    assert_eq!(error_code(&reply), Some("not_configured"));
    assert!(matches!(
        engine.handle_request(CoreRequest::Ping)?,
        CoreResponse::Pong { .. }
    ));

    engine.handle_request(CoreRequest::Configure(test_config()))?;
    assert!(matches!(
        engine.handle_request(CoreRequest::CleanupZeroKv)?,
        CoreResponse::CleanupAck { .. }
    ));
    Ok(())
}

/// Swaps in a fresh (unconfigured) engine before the next call, the way libxpc silently
/// relaunches an idle-killed service; logs every op sent.
struct RelaunchingTransport {
    inner:
        InProcessCoreTransport<FixtureAsrBackend, DeterministicCleanupBackend, InMemoryKeyProvider>,
    relaunch_next: Arc<AtomicBool>,
    ops: Arc<Mutex<Vec<String>>>,
}

impl CoreTransport for RelaunchingTransport {
    fn call_with_pcm(
        &mut self,
        request: &CoreRequest,
        pcm: Option<&[u8]>,
    ) -> XpcCoreResult<CoreResponse> {
        if self.relaunch_next.swap(false, Ordering::SeqCst) {
            let fresh = reconfigurable_engine("relaunched", Arc::new(AtomicUsize::new(0)))
                .map_err(|err| XpcCoreError::Transport {
                    operation: "test relaunch",
                    detail: err.to_string(),
                })?;
            self.inner = InProcessCoreTransport::new(fresh);
        }
        if let Ok(mut ops) = self.ops.lock() {
            ops.push(op_name(request));
        }
        self.inner.call_with_pcm(request, pcm)
    }
}

#[test]
fn proxy_reconfigures_a_silently_relaunched_xpc() -> TestResult {
    let ops = Arc::new(Mutex::new(Vec::new()));
    let relaunch = Arc::new(AtomicBool::new(false));
    let transport = RelaunchingTransport {
        inner: InProcessCoreTransport::new(reconfigurable_engine(
            "relaunch",
            Arc::new(AtomicUsize::new(0)),
        )?),
        relaunch_next: Arc::clone(&relaunch),
        ops: Arc::clone(&ops),
    };
    let (mut cleanup, _) = RemoteCleanupBackend::connect(transport, test_config())?;
    cleanup.warm_static_prefix(STATIC_SYSTEM_PROMPT)?;
    relaunch.store(true, Ordering::SeqCst);
    cleanup.warm_static_prefix(STATIC_SYSTEM_PROMPT)?;

    let ops = ops.lock().map_err(|_| "poisoned")?.clone();
    assert_eq!(
        ops,
        [
            "CoreRequest::Configure",
            "CoreRequest::CleanupWarm",
            "CoreRequest::CleanupWarm",
            "CoreRequest::Configure",
            "CoreRequest::CleanupWarm",
        ]
    );
    Ok(())
}
