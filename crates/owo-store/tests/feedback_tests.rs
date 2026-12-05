//! TDD integration tests for `owo_store::feedback` (`FeedbackStore<K>`):
//! `0700`/`0600` permissions, zero-plaintext AEAD storage, hard security exclusions,
//! `<= 60 s` compressed `.owoa` audio cap, deterministic age/count/disk-quota pruning,
//! isolated Tier-2 crypto-shredding (`purge`), and `dict-candidates.enc` -> `dictionary.owoc`.

use std::fs::{self, Permissions};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use owo_core::{
    DictLearningMode, FeedbackSettings, InMemoryKeyProvider, KeyProvider, PRIVATE_DIR_MODE,
    PRIVATE_FILE_MODE, SessionMode, SpeakerLabel, TranscriptRecord, TranscriptSegment,
};
use owo_dictation::extract_dictionary_candidates;
use owo_store::{
    DICT_CANDIDATES_FILENAME, EVAL_HISTORY_FILENAME, EvalHistoryEntry, FEEDBACK_AUDIO_DIR,
    FEEDBACK_INDEX_FILENAME, FEEDBACK_SCHEMA_VERSION, FEEDBACK_TELEMETRY_FILENAME,
    FEEDBACK_TRACES_DIR, FeedbackExclusionReason, FeedbackSecurityContext, FeedbackStore,
    FeedbackTrace, InjectionOutcomeKind, MAX_FEEDBACK_AUDIO_SECS, PostPasteEditRecord,
    PostPasteOutcomeKind, ProgressiveClauseTrace, SaveTraceOutcome, StageLatenciesMs,
    StoredTranscript, TranscriptStore, VocabLoadMode, load_dictionary,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TestDir {
    path: PathBuf,
}

impl TestDir {
    fn new(label: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        fs::create_dir_all(&base)?;
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = base.join(format!("owo-fb-{label}-{pid}-{id}"));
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

impl Drop for TestDir {
    fn drop(&mut self) {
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

fn sample_trace(id: &str, created_at_unix_ms: u64, raw: &str, clean: &str) -> FeedbackTrace {
    FeedbackTrace {
        payload_version: FEEDBACK_SCHEMA_VERSION,
        trace_id: id.to_owned(),
        created_at_unix_ms,
        app_bundle_id: "com.apple.Notes".to_owned(),
        app_name: "Notes".to_owned(),
        raw_asr: raw.to_owned(),
        progressive_clauses: vec![ProgressiveClauseTrace {
            seq: 1,
            raw_clause: raw.to_owned(),
            formatted_clause: clean.to_owned(),
        }],
        cleanup_input: Some(raw.to_owned()),
        cleanup_output: Some(clean.to_owned()),
        final_text: clean.to_owned(),
        execution_path: "llm_accepted".to_owned(),
        guard_violations: Vec::new(),
        latencies_ms: StageLatenciesMs {
            s0_context_ms: 4,
            s1_audio_ms: 1_200,
            s2_asr_ms: 35,
            s3_cleanup_ms: 48,
            s4_inject_ms: 12,
            total_release_to_paste_ms: 95,
        },
        injection_outcome: InjectionOutcomeKind::InsertedDirectAx,
        post_paste: None,
        flagged: false,
        flag_note: None,
        has_audio: false,
        gold_label: None,
        label_tags: Vec::new(),
    }
}

fn safe_security_ctx() -> FeedbackSecurityContext {
    FeedbackSecurityContext {
        is_secure_field: false,
        focused_subrole: Some("AXTextArea".to_owned()),
        bundle_id: "com.apple.Notes".to_owned(),
        contains_hydrated_snippet: false,
    }
}

#[test]
fn feedback_store_enforces_fail_closed_defaults_permissions_and_zero_plaintext()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("perms")?;
    let store = FeedbackStore::open(dir.path().join("feedback"), InMemoryKeyProvider::new())?;

    // Verify 0700 on root, traces/, and audio/.
    for sub in [
        store.root_dir().to_path_buf(),
        store.root_dir().join(FEEDBACK_TRACES_DIR),
        store.root_dir().join(FEEDBACK_AUDIO_DIR),
    ] {
        let mode = fs::metadata(&sub)?.permissions().mode() & 0o777;
        assert_eq!(mode, PRIVATE_DIR_MODE, "dir {} not 0700", sub.display());
    }

    let secret_phrase = "canary-unique-feedback-phrase-948271";
    let trace = sample_trace("fb-001", 10_000, secret_phrase, secret_phrase);

    // Default FeedbackSettings is OFF -> writes nothing.
    let disabled = store.save_trace(
        &trace,
        &safe_security_ctx(),
        &FeedbackSettings::default(),
        10_000,
    )?;
    assert_eq!(disabled, SaveTraceOutcome::Disabled);
    assert!(store.list_traces()?.is_empty());

    // Opt-in enabled -> encrypts with 0600 permissions and zero plaintext on disk.
    let settings = FeedbackSettings {
        enabled: true,
        ..FeedbackSettings::default()
    };
    let saved = store.save_trace(&trace, &safe_security_ctx(), &settings, 10_000)?;
    assert_eq!(saved, SaveTraceOutcome::Saved);

    let trace_file = store
        .root_dir()
        .join(FEEDBACK_TRACES_DIR)
        .join("fb-001.owof");
    let index_file = store.root_dir().join(FEEDBACK_INDEX_FILENAME);
    let telemetry_file = store.root_dir().join(FEEDBACK_TELEMETRY_FILENAME);
    for file in [&trace_file, &index_file, &telemetry_file] {
        let mode = fs::metadata(file)?.permissions().mode() & 0o777;
        assert_eq!(mode, PRIVATE_FILE_MODE, "file {} not 0600", file.display());
        let raw_bytes = fs::read(file)?;
        assert!(
            !raw_bytes
                .windows(secret_phrase.len())
                .any(|w| w == secret_phrase.as_bytes()),
            "plaintext leaked in {}",
            file.display()
        );
    }

    let loaded = store.load_trace("fb-001")?.ok_or("trace missing")?;
    assert_eq!(loaded, trace);
    assert!(!format!("{loaded:?}").contains(secret_phrase));

    let telemetry = store.load_telemetry()?;
    assert_eq!(telemetry.total_traces_recorded, 1);
    assert_eq!(telemetry.delivery_attempts, 1);
    assert_eq!(telemetry.auto_paste_successes, 1);
    assert_eq!(telemetry.auto_paste_success_rate(), Some(1.0));
    Ok(())
}

#[test]
fn feedback_store_enforces_hard_security_exclusions() -> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("exclusions")?;
    let store = FeedbackStore::open(dir.path().join("feedback"), InMemoryKeyProvider::new())?;
    let settings = FeedbackSettings {
        enabled: true,
        excluded_bundles: vec!["com.example.privateapp".to_owned()],
        ..FeedbackSettings::default()
    };
    let trace = sample_trace("fb-sec", 10_000, "hello", "Hello.");

    // 1. is_secure_field
    let mut ctx = safe_security_ctx();
    ctx.is_secure_field = true;
    assert_eq!(
        store.save_trace(&trace, &ctx, &settings, 10_000)?,
        SaveTraceOutcome::Excluded(FeedbackExclusionReason::SecureField)
    );

    // 2. AXSecureTextField subrole
    let mut ctx = safe_security_ctx();
    ctx.focused_subrole = Some("AXSecureTextField".to_owned());
    assert_eq!(
        store.save_trace(&trace, &ctx, &settings, 10_000)?,
        SaveTraceOutcome::Excluded(FeedbackExclusionReason::SecureField)
    );

    // 3. Password manager bundle
    let mut ctx = safe_security_ctx();
    ctx.bundle_id = "com.1password.1password".to_owned();
    assert_eq!(
        store.save_trace(&trace, &ctx, &settings, 10_000)?,
        SaveTraceOutcome::Excluded(FeedbackExclusionReason::PasswordManager)
    );

    // 4. User-configured excluded_bundles (case-insensitive)
    let mut ctx = safe_security_ctx();
    ctx.bundle_id = "COM.EXAMPLE.PRIVATEAPP".to_owned();
    assert_eq!(
        store.save_trace(&trace, &ctx, &settings, 10_000)?,
        SaveTraceOutcome::Excluded(FeedbackExclusionReason::ExcludedBundle)
    );

    // 5. Hydrated Sentinel Snippet payload
    let mut ctx = safe_security_ctx();
    ctx.contains_hydrated_snippet = true;
    assert_eq!(
        store.save_trace(&trace, &ctx, &settings, 10_000)?,
        SaveTraceOutcome::Excluded(FeedbackExclusionReason::HydratedSnippet)
    );

    assert!(store.list_traces()?.is_empty());
    Ok(())
}

#[test]
fn feedback_store_caps_compressed_audio_at_60s_and_roundtrips()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("audio")?;
    let store = FeedbackStore::open(dir.path().join("feedback"), InMemoryKeyProvider::new())?;
    let trace = sample_trace("fb-aud", 50_000, "testing audio", "Testing audio.");

    // capture_audio = false -> refused.
    let no_audio_cfg = FeedbackSettings {
        enabled: true,
        capture_audio: false,
        ..FeedbackSettings::default()
    };
    store.save_trace(&trace, &safe_security_ctx(), &no_audio_cfg, 50_000)?;
    assert!(!store.save_audio_pcm16("fb-aud", &[100, -100, 200], 16_000, &no_audio_cfg, 50_000)?);

    // capture_audio = true with 65 s of 8 kHz PCM16 -> truncated strictly to 60 s.
    let audio_cfg = FeedbackSettings {
        enabled: true,
        capture_audio: true,
        ..FeedbackSettings::default()
    };
    let sample_rate = 8_000_u32;
    let over_cap_len = (sample_rate as usize) * (MAX_FEEDBACK_AUDIO_SECS + 5);
    let samples: Vec<i16> = (0..over_cap_len)
        .map(|i| ((i % 256) as i16) - 128)
        .collect();
    assert!(store.save_audio_pcm16("fb-aud", &samples, sample_rate, &audio_cfg, 50_000)?);

    let audio_path = store
        .root_dir()
        .join(FEEDBACK_AUDIO_DIR)
        .join("fb-aud.owoa");
    assert_eq!(
        fs::metadata(&audio_path)?.permissions().mode() & 0o777,
        PRIVATE_FILE_MODE
    );

    let (loaded_rate, loaded_samples) = store
        .load_audio_pcm16("fb-aud")?
        .ok_or("audio file missing")?;
    assert_eq!(loaded_rate, sample_rate);
    assert_eq!(
        loaded_samples.len(),
        (sample_rate as usize) * MAX_FEEDBACK_AUDIO_SECS
    );
    assert_eq!(&loaded_samples[..16], &samples[..16]);

    let updated = store.load_trace("fb-aud")?.ok_or("trace missing")?;
    assert!(updated.has_audio);
    Ok(())
}

#[test]
fn feedback_store_prunes_deterministically_by_age_count_and_disk_quota()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("prune")?;
    let store = FeedbackStore::open(dir.path().join("feedback"), InMemoryKeyProvider::new())?;
    let day_ms = 86_400_000_u64;
    let now_ms = 30 * day_ms;

    let settings = FeedbackSettings {
        enabled: true,
        capture_audio: true,
        retention_days: 14,
        max_traces: 3,
        max_disk_mb: 100,
        ..FeedbackSettings::default()
    };

    // Save 5 traces: t1 is 20 days old (expired), t2..t5 are recent.
    let specs = [
        ("t1-old", now_ms - 20 * day_ms),
        ("t2-day5", now_ms - 5 * day_ms),
        ("t3-day4", now_ms - 4 * day_ms),
        ("t4-day2", now_ms - 2 * day_ms),
        ("t5-day1", now_ms - day_ms),
    ];
    for (id, ts) in specs {
        let trace = sample_trace(id, ts, "some dictated sentence", "Some dictated sentence.");
        store.save_trace(&trace, &safe_security_ctx(), &settings, now_ms)?;
    }

    // Retention removes t1-old; max_traces=3 removes t2-day5, leaving t5, t4, t3.
    let listed = store.list_traces()?;
    let ids: Vec<&str> = listed.iter().map(|s| s.trace_id.as_str()).collect();
    assert_eq!(ids, vec!["t5-day1", "t4-day2", "t3-day4"]);
    assert!(store.load_trace("t1-old")?.is_none());
    assert!(store.load_trace("t2-day5")?.is_none());

    // Attach audio to t3-day4 and t4-day2, then prune with tight byte quota -> drops oldest audio first.
    let pcm: Vec<i16> = (0..16_000).map(|i| ((i * 73) % 30_000) as i16).collect();
    store.save_audio_pcm16("t3-day4", &pcm, 16_000, &settings, now_ms)?;
    store.save_audio_pcm16("t4-day2", &pcm, 16_000, &settings, now_ms)?;

    let report = store.prune_with_byte_quota(14, 3, 2_000, now_ms)?;
    assert!(report.audio_removed >= 2);
    assert!(store.load_audio_pcm16("t3-day4")?.is_none());
    assert!(store.load_audio_pcm16("t4-day2")?.is_none());
    Ok(())
}

#[test]
fn feedback_purge_crypto_shreds_isolated_key_without_affecting_transcripts()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("purge")?;

    // Separate key providers mirror KeychainKeyProvider::default_speak() vs ::default_feedback().
    let transcript_kp = InMemoryKeyProvider::new();
    let feedback_kp = InMemoryKeyProvider::new();

    let transcript_store = TranscriptStore::open(dir.path().join("transcripts"), transcript_kp)?;
    let feedback_store = FeedbackStore::open(dir.path().join("feedback"), feedback_kp)?;

    let rec = TranscriptRecord {
        record_id: "tx-keep".to_owned(),
        mode: SessionMode::Dictation,
        created_at_unix_ms: 1_000,
        host_time_ns: 0,
        segments: vec![TranscriptSegment {
            speaker: SpeakerLabel::Me,
            start_ms: 0,
            end_ms: 500,
            host_time_ns: 0,
            text: "Important transcript to preserve.".to_owned(),
        }],
    };
    let stored = StoredTranscript::new(
        rec,
        1_000,
        Some("Keep me".to_owned()),
        None,
        "Important transcript to preserve.",
    )?;
    transcript_store.save(&stored)?;

    let settings = FeedbackSettings {
        enabled: true,
        ..FeedbackSettings::default()
    };
    let trace = sample_trace("fb-shred", 2_000, "dogfood text", "Dogfood text.");
    feedback_store.save_trace(&trace, &safe_security_ctx(), &settings, 2_000)?;
    feedback_store.append_eval_history(EvalHistoryEntry {
        run_at_unix_ms: 2_000,
        suite: "all".to_owned(),
        backend: "deterministic".to_owned(),
        total_cases: 12,
        passed: true,
        word_error_rate: Some(0.02),
        asr_wer: None,
        formatting_match_score: None,
    })?;
    assert_eq!(feedback_store.load_eval_history()?.entries.len(), 1);

    // Purge feedback vault -> deletes feedback key & all files.
    feedback_store.purge()?;
    assert!(feedback_store.key_provider().load_key()?.is_none());
    assert!(feedback_store.list_traces()?.is_empty());
    assert!(
        !feedback_store
            .root_dir()
            .join(FEEDBACK_INDEX_FILENAME)
            .exists()
    );
    assert!(
        !feedback_store
            .root_dir()
            .join(EVAL_HISTORY_FILENAME)
            .exists()
    );

    // Transcript store remains 100% decryptable and unaffected!
    let loaded_tx = transcript_store
        .load("tx-keep")?
        .ok_or("transcript missing after feedback purge")?;
    assert_eq!(loaded_tx.clean_text, "Important transcript to preserve.");
    Ok(())
}

#[test]
fn feedback_flagging_post_paste_and_dict_promotion_persist_encrypted()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("learn")?;
    let feedback_store =
        FeedbackStore::open(dir.path().join("feedback"), InMemoryKeyProvider::new())?;
    let vocab_dir = dir.path().join("vocab");
    let vocab_kp = InMemoryKeyProvider::new();

    let settings = FeedbackSettings {
        enabled: true,
        dict_learning: DictLearningMode::Auto,
        dict_promote_threshold: 2,
        ..FeedbackSettings::default()
    };

    let trace = sample_trace("fb-learn-1", 5_000, "deploy surd now", "Deploy surd now.");
    feedback_store.save_trace(&trace, &safe_security_ctx(), &settings, 5_000)?;

    // Flag latest dictation.
    let flagged_id = feedback_store.flag_latest_trace(Some("wrong crate name".to_owned()))?;
    assert_eq!(flagged_id.as_deref(), Some("fb-learn-1"));

    // Attach post-paste edit.
    assert!(feedback_store.attach_post_paste_edit(
        "fb-learn-1",
        PostPasteEditRecord {
            outcome: PostPasteOutcomeKind::Edited,
            chat_sent: false,
            edited_text: Some("Deploy serde now.".to_owned()),
            observed_after_ms: 5_000,
        },
    )?);

    let reloaded = feedback_store
        .load_trace("fb-learn-1")?
        .ok_or("trace missing")?;
    assert!(reloaded.flagged);
    assert_eq!(reloaded.flag_note.as_deref(), Some("wrong crate name"));
    assert_eq!(
        reloaded.post_paste.as_ref().map(|p| p.outcome),
        Some(PostPasteOutcomeKind::Edited)
    );

    // Feed correction twice -> promotes into dictionary.owoc on 2nd occurrence.
    let corrs = extract_dictionary_candidates("Deploy surd now.", "Deploy serde now.");
    let first = feedback_store
        .record_learned_corrections(&corrs, &settings, &vocab_dir, &vocab_kp, 6_000)?;
    assert!(first.promoted.is_empty());

    let second = feedback_store
        .record_learned_corrections(&corrs, &settings, &vocab_dir, &vocab_kp, 7_000)?;
    assert_eq!(second.promoted.len(), 1);

    let candidates_path = feedback_store.root_dir().join(DICT_CANDIDATES_FILENAME);
    assert_eq!(
        fs::metadata(&candidates_path)?.permissions().mode() & 0o777,
        PRIVATE_FILE_MODE
    );

    let dict = load_dictionary(&vocab_dir, Some(&vocab_kp), VocabLoadMode::EncryptedOnly)?;
    assert_eq!(dict.len(), 1);
    assert_eq!(dict[0].canonical, "serde");
    assert_eq!(dict[0].phonetic_aliases, vec!["surd".to_owned()]);
    Ok(())
}
