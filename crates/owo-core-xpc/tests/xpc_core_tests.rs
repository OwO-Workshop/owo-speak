//! Tests for `owo-core-xpc`: 256 KiB `mmap(MAP_SHARED|MAP_ANON)` dual-channel ring,
//! real `libxpc` `xpc_shmem_create` -> `xpc_shmem_map` round-trip, zeroization on stop/Drop,
//! peer auth policy validation, and `CoreEngine` KV-wipe + encrypted persistence.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use owo_asr::FixtureAsrBackend;
use owo_core::DEFAULT_XPC_MODELS_REL;
use owo_core::{AppContext, InMemoryKeyProvider, SnippetEntry, ToneProfile, disable_core_dumps};
use owo_core_xpc::{
    CoreEngine, CoreRequest, CoreResponse, CoreTransport, DUAL_SHMEM_CHANNEL_SAMPLES,
    DUAL_SHMEM_MIN_BYTES, DualChannelShmemRing, InProcessCoreTransport, MAX_XPC_FRAME_BYTES,
    OWO_CORE_XPC_SERVICE_ID, OWO_UI_BUNDLE_ID, ShmemChannel, XpcCoreError, XpcPeerAuthPolicy,
    decode_request, encode_request, xpc_models_dir,
};
use owo_dictation::{DictationPipeline, PhoneticIndex, PipelineConfig, SnippetEngine};
use owo_llm::DeterministicCleanupBackend;
use owo_store::TranscriptStore;

/// Result of a test that fails with any error.
type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Per-process counter that keeps each `temp_test_dir` unique.
static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

/// Creates a new directory under `CARGO_TARGET_TMPDIR` named after `label`, the pid and
/// `TEST_DIR_SEQ`; fails if it can't be created.
fn temp_test_dir(label: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = base.join(format!("owo-xpc-{label}-{}-{seq}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[test]
fn dual_channel_shmem_ring_is_256k_and_roundtrips_via_real_xpc_shmem() -> TestResult {
    let producer_ring = DualChannelShmemRing::allocate_default()?;
    assert!(producer_ring.mapped_len() >= DUAL_SHMEM_MIN_BYTES);
    assert_eq!(
        producer_ring.channel_capacity_samples(),
        DUAL_SHMEM_CHANNEL_SAMPLES
    );

    let xpc_shmem = producer_ring.create_xpc_shmem()?;
    let mut consumer_ring = DualChannelShmemRing::map_from_xpc_shmem(&xpc_shmem)?;

    let ch0_samples = [0.25_f32, -0.5, 0.75, -0.125];
    let ch1_samples = [-0.1_f32, 0.2, -0.3, 0.4, -0.5];
    assert_eq!(
        producer_ring.push_samples(ShmemChannel::Ch0Me, &ch0_samples, 10_000),
        ch0_samples.len()
    );
    assert_eq!(
        producer_ring.push_samples(ShmemChannel::Ch1Others, &ch1_samples, 20_000),
        ch1_samples.len()
    );

    let mut ch0_out = [0.0_f32; 8];
    let (n0, ht0) = consumer_ring
        .pop_samples(ShmemChannel::Ch0Me, &mut ch0_out)?
        .ok_or("expected Ch0 samples")?;
    assert_eq!(n0, ch0_samples.len());
    assert_eq!(&ch0_out[..n0], &ch0_samples);
    assert_eq!(ht0, 10_000);

    let mut ch1_out = [0.0_f32; 8];
    let (n1, ht1) = consumer_ring
        .pop_samples(ShmemChannel::Ch1Others, &mut ch1_out)?
        .ok_or("expected Ch1 samples")?;
    assert_eq!(n1, ch1_samples.len());
    assert_eq!(&ch1_out[..n1], &ch1_samples);
    assert_eq!(ht1, 20_000);

    assert!(!producer_ring.payload_all_zero());
    producer_ring.zeroize_payloads();
    assert!(producer_ring.payload_all_zero());
    assert!(consumer_ring.payload_all_zero());
    Ok(())
}

#[test]
fn peer_auth_policy_validates_non_empty_and_rejects_nul_or_empty() -> TestResult {
    XpcPeerAuthPolicy::default_team_pinned().validate()?;
    XpcPeerAuthPolicy::bundle_identifier_pinned(OWO_UI_BUNDLE_ID).validate()?;

    let empty_req = XpcPeerAuthPolicy::CodeSigningRequirement {
        requirement: String::new(),
    };
    assert!(matches!(
        empty_req.validate(),
        Err(XpcCoreError::InvalidArgument { .. })
    ));

    let nul_id = XpcPeerAuthPolicy::TeamIdentity {
        signing_identifier: Some("dev.bad\0id".to_owned()),
    };
    assert!(matches!(
        nul_id.validate(),
        Err(XpcCoreError::InvalidArgument { .. })
    ));
    Ok(())
}

#[test]
fn protocol_rejects_oversized_frames_and_unknown_fields() -> TestResult {
    let huge = vec![b' '; MAX_XPC_FRAME_BYTES + 1];
    assert!(matches!(
        decode_request(&huge),
        Err(XpcCoreError::FrameTooLarge { .. })
    ));

    let unknown_field = br#"{"op":"ping","extra":123}"#;
    assert!(matches!(
        decode_request(unknown_field),
        Err(XpcCoreError::Codec { .. })
    ));

    let valid = encode_request(&CoreRequest::Ping)?;
    assert!(matches!(decode_request(&valid)?, CoreRequest::Ping));
    Ok(())
}

#[test]
fn core_engine_wipes_kv_cache_and_persists_encrypted_dictation() -> TestResult {
    let dir = temp_test_dir("engine")?;
    let store_dir = dir.join("transcripts");
    let key_provider = InMemoryKeyProvider::new();
    let store = TranscriptStore::open(&store_dir, key_provider)?;

    let snippets = SnippetEngine::compile(vec![SnippetEntry {
        trigger: "standup link".to_owned(),
        payload: "https://meet.example.invalid/standup".to_owned(),
    }])?;
    let phonetic = PhoneticIndex::build(Vec::new())?;
    let dictation = DictationPipeline::new(snippets, phonetic, PipelineConfig::default());

    let core_dumps_disabled = disable_core_dumps().is_ok();
    let engine = CoreEngine::new(
        FixtureAsrBackend::new(Vec::new()),
        DeterministicCleanupBackend::new(),
        dictation,
        store,
        core_dumps_disabled,
    );
    let mut transport = InProcessCoreTransport::new(engine);

    match transport.call(&CoreRequest::Ping)? {
        CoreResponse::Pong {
            service_id,
            core_dumps_disabled: disabled,
            kv_cache_clears,
            asr_backend,
            cleanup_backend,
            ..
        } => {
            assert_eq!(service_id, OWO_CORE_XPC_SERVICE_ID);
            assert!(disabled);
            assert_eq!(kv_cache_clears, 0);
            assert_eq!(asr_backend.as_deref(), Some("fixture-asr"));
            assert_eq!(cleanup_backend.as_deref(), Some("deterministic"));
        }
        other => return Err(format!("unexpected ping response: {other:?}").into()),
    }

    let app_context = AppContext {
        bundle_id: "com.tinyspeck.slackmacgap".to_owned(),
        app_name: "Slack".to_owned(),
        tone: ToneProfile::Casual,
        selected_text: None,
        surrounding_context: None,
        is_secure_field: false,
    };
    let req = CoreRequest::DictateText {
        record_id: "dict-001".to_owned(),
        raw_asr: "um so send over the standup link actually make it by Tuesday".to_owned(),
        app_context: app_context.clone(),
        code_symbols: Vec::new(),
        profile_signals: Default::default(),
        cursor_before: None,
        cursor_after: None,
        is_command_mode: false,
        persist: true,
    };

    let reply = match transport.call(&req)? {
        CoreResponse::Dictation(r) => r,
        other => return Err(format!("unexpected dictation response: {other:?}").into()),
    };
    assert!(reply.persisted);
    assert!(reply.kv_cache_cleared);
    assert!(
        reply
            .clean_text
            .contains("https://meet.example.invalid/standup")
    );
    // Snippet-hydrated turns must mark `used_snippet_hydration = true` and keep cleanup trace
    // input/output empty so personal snippet payloads never enter feedback traces.
    assert!(reply.used_snippet_hydration);
    assert!(reply.cleanup_input.is_none());
    assert!(reply.cleanup_output.is_none());

    let raw_owoe = std::fs::read(store_dir.join("dict-001.owoe"))?;
    assert!(
        !raw_owoe
            .windows("https://meet.example.invalid/standup".len())
            .any(|w| w == b"https://meet.example.invalid/standup"),
        "ciphertext must not leak plaintext snippet payload"
    );

    match transport.call(&CoreRequest::GetTranscript {
        id: "dict-001".to_owned(),
    })? {
        CoreResponse::TranscriptDetail { clean_text, .. } => {
            assert_eq!(clean_text, reply.clean_text);
        }
        other => return Err(format!("unexpected get transcript response: {other:?}").into()),
    }

    let req2 = CoreRequest::DictateText {
        record_id: "dict-002".to_owned(),
        raw_asr: "um deploy tomorrow morning".to_owned(),
        app_context,
        code_symbols: Vec::new(),
        profile_signals: Box::new(owo_dictation::ProfileSignalsOwned {
            browser_host: Some("mail.google.com".to_owned()),
            ..owo_dictation::ProfileSignalsOwned::default()
        }),
        cursor_before: Some("We should".to_owned()),
        cursor_after: Some("before noon".to_owned()),
        is_command_mode: false,
        persist: false,
    };
    let reply2 = match transport.call(&req2)? {
        CoreResponse::Dictation(r) => r,
        other => return Err(format!("unexpected turn-2 dictation response: {other:?}").into()),
    };
    assert!(reply2.kv_cache_cleared);
    assert!(!reply2.used_snippet_hydration);
    assert!(reply2.cleanup_input.is_some());
    assert!(reply2.cleanup_output.is_some());
    assert!(reply2.guard_violations.is_empty());
    assert!(
        reply2.clean_text.starts_with(" deploy"),
        "expected mid-sentence caret stitch with leading space & lowercase, got {:?}",
        reply2.clean_text
    );
    assert!(
        reply2.clean_text.ends_with(' '),
        "expected trailing space before following word, got {:?}",
        reply2.clean_text
    );

    match transport.call(&CoreRequest::Ping)? {
        CoreResponse::Pong {
            kv_cache_clears, ..
        } => assert_eq!(kv_cache_clears, 2),
        other => return Err(format!("unexpected ping response: {other:?}").into()),
    }

    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn core_engine_honors_cleanup_levels_and_style_presets_end_to_end() -> TestResult {
    use owo_core::{CleanupLevel, SpeakConfig, StylePreset};

    let dir = temp_test_dir("core_cleanup_levels_style")?;
    let store = TranscriptStore::open(&dir, InMemoryKeyProvider::new())?;
    let snippets = SnippetEngine::compile(vec![owo_core::SnippetEntry::new(
        "my email",
        "team@example.com",
    )?])?;
    let phonetic = PhoneticIndex::build(Vec::new())?;
    let dictation = DictationPipeline::new(snippets, phonetic, PipelineConfig::default());
    let mut engine = CoreEngine::new(
        FixtureAsrBackend::new(Vec::new()),
        DeterministicCleanupBackend::new(),
        dictation,
        store,
        disable_core_dumps().is_ok(),
    );

    let chat_ctx = AppContext {
        bundle_id: "com.apple.MobileSMS".to_owned(),
        app_name: "Messages".to_owned(),
        tone: ToneProfile::Casual,
        selected_text: None,
        surrounding_context: None,
        is_secure_field: false,
    };

    engine.set_cleanup_level(CleanupLevel::Verbatim);
    let verbatim = engine.run_dictation_text(
        "rec-verbatim",
        "um I I want to send to my email",
        &chat_ctx,
        &[],
        false,
        false,
    )?;
    assert!(
        verbatim.clean_text == "um I I want to send to team@example.com",
        "verbatim mode should preserve spoken fillers while hydrating inline snippets"
    );
    assert!(!verbatim.kv_cache_cleared);

    let mut light_cfg = SpeakConfig::default();
    light_cfg.runtime.dictation.cleanup_level = CleanupLevel::Light;
    light_cfg.runtime.style.personal_chat = StylePreset::VeryCasual;
    engine.apply_speak_config(&light_cfg);
    let light = engine.run_dictation_text(
        "rec-light",
        "um sounds sounds good",
        &chat_ctx,
        &[],
        false,
        false,
    )?;
    assert!(
        light.clean_text == "sounds good",
        "light cleanup with VeryCasual preset should strip fillers/stutters and drop period"
    );
    assert!(!light.kv_cache_cleared);

    let mut formal_cfg = SpeakConfig::default();
    formal_cfg.runtime.dictation.cleanup_level = CleanupLevel::Medium;
    formal_cfg
        .runtime
        .style
        .per_app_overrides
        .insert("com.apple.MobileSMS".to_owned(), StylePreset::Formal);
    engine.apply_speak_config(&formal_cfg);
    let medium_formal = engine.run_dictation_text(
        "rec-formal",
        "um let us meet at three no wait four",
        &chat_ctx,
        &[],
        false,
        false,
    )?;
    assert!(medium_formal.kv_cache_cleared);
    assert!(
        medium_formal.clean_text.ends_with('.'),
        "Formal override should terminate with punctuation"
    );
    assert!(
        medium_formal
            .clean_text
            .chars()
            .next()
            .is_some_and(char::is_uppercase),
        "Formal override should capitalize opening word"
    );

    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn xpc_models_dir_is_the_same_container_path_inside_and_outside_the_sandbox() {
    let home = Path::new("/h");
    let expected = home.join(
        "Library/Containers/dev.constdecimalserrno.owo-speak.core/Data/Library/Application Support/owo-speak/models",
    );
    assert_eq!(xpc_models_dir(home), expected);

    // Inside the App Sandbox `$HOME` already is the XPC container's `Data` dir.
    let sandboxed_home = home.join("Library/Containers/dev.constdecimalserrno.owo-speak.core/Data");
    assert_eq!(xpc_models_dir(&sandboxed_home), expected);
}

#[test]
fn default_xpc_models_rel_is_the_xpc_container_models_dir() {
    assert!(DEFAULT_XPC_MODELS_REL.contains(OWO_CORE_XPC_SERVICE_ID));
    let home = Path::new("/h");
    assert_eq!(xpc_models_dir(home), home.join(DEFAULT_XPC_MODELS_REL));
}

/// Returns the `<string>` value following `<key>{key}</key>` in plist `xml`, if any.
fn plist_string<'a>(xml: &'a str, key: &str) -> Option<&'a str> {
    let after_key = xml.split_once(&format!("<key>{key}</key>"))?.1;
    let after_open = after_key.split_once("<string>")?.1;
    Some(after_open.split_once("</string>")?.0)
}

#[test]
fn xpc_info_plist_carries_the_apps_speech_recognition_usage_description() -> TestResult {
    let xpc = include_str!("../../../bundle/owo-core-xpc.Info.plist");
    let app = include_str!("../../../bundle/OwO-Speak.Info.plist");
    let key = "NSSpeechRecognitionUsageDescription";
    let app_text = plist_string(app, key).ok_or("app Info.plist lacks the key")?;
    let xpc_text = plist_string(xpc, key).ok_or("owo-core-xpc Info.plist lacks the key")?;
    assert!(!xpc_text.trim().is_empty());
    assert_eq!(xpc_text, app_text);
    Ok(())
}
