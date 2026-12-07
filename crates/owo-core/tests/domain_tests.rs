//! TDD tests for `owo_core::domain` types and fail-closed config validation.

use std::path::PathBuf;

use owo_core::{
    AppContext, DEFAULT_PRE_ROLL_MS, DEFAULT_VAD_PAUSE_MS, DictionaryEntry, HotkeyMode,
    LocalRuntimeConfig, MAX_CONFIG_BYTES, MAX_CONTEXT_CHARS, MAX_DICTIONARY_ALIASES,
    MAX_DICTIONARY_TERM_CHARS, MAX_PRE_ROLL_MS, MAX_SNIPPET_PAYLOAD_CHARS,
    MAX_SNIPPET_TRIGGER_CHARS, MAX_VAD_PAUSE_MS, MIN_PRE_ROLL_MS, MIN_VAD_PAUSE_MS, OwoError,
    SPEAK_CONFIG_SCHEMA_VERSION, SessionMode, SnippetEntry, SpeakConfig, SpeakerLabel, ToneProfile,
    TranscriptRecord, TranscriptSegment,
};
use zeroize::ZeroizeOnDrop;

fn assert_zeroize_on_drop<T: ZeroizeOnDrop>() {}

#[test]
fn speak_config_defaults_fail_closed() -> Result<(), Box<dyn std::error::Error>> {
    let config = SpeakConfig::default();
    assert_eq!(config.schema_version, SPEAK_CONFIG_SCHEMA_VERSION);
    assert!(config.meetings.control_socket_enabled);
    assert!(!config.meetings.retain_raw_audio);
    assert!(!config.meetings.emit_mux_readonly_feed);
    assert!(config.cleanup.anti_chatbot_guard);
    assert!(!config.runtime.command.allow_accessibility_context);
    assert_eq!(config.runtime.hotkeys.mode, HotkeyMode::EventTapOptIn);
    assert_eq!(config.runtime.hotkeys.dictation_shortcut, "Fn");
    assert_eq!(config.runtime.hotkeys.command_shortcut, "Fn+Cmd");
    assert_eq!(config.runtime.dictation.pre_roll_ms, DEFAULT_PRE_ROLL_MS);
    assert_eq!(config.runtime.dictation.vad_pause_ms, DEFAULT_VAD_PAUSE_MS);
    assert!(config.pill.enabled);
    assert!(config.runtime.transcript_store_dir.is_none());
    config.validate()?;
    Ok(())
}

#[test]
fn default_preroll_and_vad_pause_match_tuned_targets() {
    assert_eq!(DEFAULT_PRE_ROLL_MS, 180);
    assert_eq!(DEFAULT_VAD_PAUSE_MS, 1_400);
    let config = SpeakConfig::default();
    assert_eq!(config.runtime.dictation.pre_roll_ms, 180);
    assert_eq!(config.runtime.dictation.vad_pause_ms, 1_400);
}

#[test]
fn speak_config_minimal_toml_yields_fail_closed_defaults() -> Result<(), Box<dyn std::error::Error>>
{
    let config = SpeakConfig::from_toml_str("schema_version = 1\n")?;
    assert_eq!(config, SpeakConfig::default());
    assert!(config.meetings.control_socket_enabled);

    let opted_out = SpeakConfig::from_toml_str(
        "schema_version = 1\n[meetings]\ncontrol_socket_enabled = false\n",
    )?;
    assert!(!opted_out.meetings.control_socket_enabled);
    Ok(())
}

#[test]
fn speak_config_rejects_oversized_toml_before_parsing() {
    let prefix = "schema_version = 1\n";
    let exact_limit = format!("{prefix}{}", " ".repeat(MAX_CONFIG_BYTES - prefix.len()));
    assert!(SpeakConfig::from_toml_str(&exact_limit).is_ok());

    let over_limit = format!(
        "{prefix}{}",
        " ".repeat(MAX_CONFIG_BYTES - prefix.len() + 1)
    );
    let err = SpeakConfig::from_toml_str(&over_limit).err();
    assert!(matches!(
        err,
        Some(OwoError::ConfigTooLarge {
            actual_bytes,
            max_bytes,
        }) if actual_bytes == MAX_CONFIG_BYTES + 1 && max_bytes == MAX_CONFIG_BYTES
    ));
}

#[test]
fn speak_config_rejects_malformed_and_unknown_fields() {
    let malformed = SpeakConfig::from_toml_str("schema_version = [invalid");
    assert!(matches!(malformed, Err(OwoError::ConfigParse { .. })));

    let unknown = SpeakConfig::from_toml_str("schema_version = 1\nunexpected_flag = true\n");
    assert!(matches!(unknown, Err(OwoError::ConfigParse { .. })));
}

#[test]
fn local_runtime_config_validates_numeric_boundaries_both_sides()
-> Result<(), Box<dyn std::error::Error>> {
    let at_min = format!(
        "[dictation]\npre_roll_ms = {MIN_PRE_ROLL_MS}\nvad_pause_ms = {MIN_VAD_PAUSE_MS}\n"
    );
    LocalRuntimeConfig::from_toml_str(&at_min)?;

    let at_max = format!(
        "[dictation]\npre_roll_ms = {MAX_PRE_ROLL_MS}\nvad_pause_ms = {MAX_VAD_PAUSE_MS}\n"
    );
    LocalRuntimeConfig::from_toml_str(&at_max)?;

    let below_min = format!("[dictation]\npre_roll_ms = {}\n", MIN_PRE_ROLL_MS - 1);
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str(&below_min),
        Err(OwoError::ConfigValidation {
            field: "dictation.pre_roll_ms",
            ..
        })
    ));

    let above_max = format!("[dictation]\npre_roll_ms = {}\n", MAX_PRE_ROLL_MS + 1);
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str(&above_max),
        Err(OwoError::ConfigValidation {
            field: "dictation.pre_roll_ms",
            ..
        })
    ));

    let vad_below = format!("[dictation]\nvad_pause_ms = {}\n", MIN_VAD_PAUSE_MS - 1);
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str(&vad_below),
        Err(OwoError::ConfigValidation {
            field: "dictation.vad_pause_ms",
            ..
        })
    ));

    let vad_above = format!("[dictation]\nvad_pause_ms = {}\n", MAX_VAD_PAUSE_MS + 1);
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str(&vad_above),
        Err(OwoError::ConfigValidation {
            field: "dictation.vad_pause_ms",
            ..
        })
    ));
    Ok(())
}

#[test]
fn speak_config_rejects_unsafe_store_dir_tmp_and_bad_vault_dirs() {
    for bad_dir in [
        "../escape/store",
        "relative/store",
        "   ",
        "/tmp/owo-store",
        "/private/tmp/owo-store",
        "/var/data/../escape",
    ] {
        let mut cfg = SpeakConfig::default();
        cfg.runtime.transcript_store_dir = Some(PathBuf::from(bad_dir));
        assert!(matches!(
            cfg.validate(),
            Err(OwoError::ConfigValidation {
                field: "transcript_store_dir",
                ..
            })
        ));
    }

    for bad_vault_dir in [
        "",
        "   ",
        "../escape/vault",
        "/tmp/owo-vault",
        "/private/tmp/owo-vault",
    ] {
        let mut cfg = SpeakConfig::default();
        cfg.vault.vault_dir = bad_vault_dir.to_owned();
        assert!(matches!(
            cfg.validate(),
            Err(OwoError::ConfigValidation {
                field: "vault.vault_dir",
                ..
            })
        ));
    }
}

#[test]
fn dictionary_entry_validates_bounds_defaults_and_control_chars()
-> Result<(), Box<dyn std::error::Error>> {
    let valid = DictionaryEntry::new("OwO Speak", vec!["oh woe speak".to_owned()], true)?;
    assert_eq!(valid.canonical, "OwO Speak");
    assert!(valid.case_sensitive);

    let minimal: DictionaryEntry = toml::from_str("canonical = \"Parakeet\"\n")?;
    minimal.validate()?;
    assert!(minimal.phonetic_aliases.is_empty());
    assert!(!minimal.case_sensitive);

    assert!(matches!(
        DictionaryEntry::new("   ", vec![], false),
        Err(OwoError::InvalidDomainValue {
            field: "canonical",
            ..
        })
    ));

    let too_long = "a".repeat(MAX_DICTIONARY_TERM_CHARS + 1);
    assert!(matches!(
        DictionaryEntry::new(too_long, vec![], false),
        Err(OwoError::InvalidDomainValue {
            field: "canonical",
            ..
        })
    ));

    let exact_aliases = vec!["alias".to_owned(); MAX_DICTIONARY_ALIASES];
    assert!(DictionaryEntry::new("term", exact_aliases, false).is_ok());

    let too_many_aliases = vec!["alias".to_owned(); MAX_DICTIONARY_ALIASES + 1];
    assert!(matches!(
        DictionaryEntry::new("term", too_many_aliases, false),
        Err(OwoError::InvalidDomainValue {
            field: "phonetic_aliases",
            ..
        })
    ));

    assert!(matches!(
        DictionaryEntry::new("bad\nterm", vec![], false),
        Err(OwoError::InvalidDomainValue {
            field: "canonical",
            ..
        })
    ));
    Ok(())
}

#[test]
fn snippet_entry_rejects_control_chars_redacts_debug_and_bounds_lengths()
-> Result<(), Box<dyn std::error::Error>> {
    assert_zeroize_on_drop::<SnippetEntry>();
    let ok = SnippetEntry::new("my email", "secret-payload@example.com\nRegards")?;
    assert_eq!(ok.trigger, "my email");
    let dbg = format!("{ok:?}");
    assert!(dbg.contains("[REDACTED]"));
    assert!(!dbg.contains("secret-payload"));

    assert!(matches!(
        SnippetEntry::new("bad\ntrigger", "payload"),
        Err(OwoError::InvalidDomainValue {
            field: "trigger",
            ..
        })
    ));

    assert!(matches!(
        SnippetEntry::new("bad\0trigger", "payload"),
        Err(OwoError::InvalidDomainValue {
            field: "trigger",
            ..
        })
    ));

    let max_trigger = "t".repeat(MAX_SNIPPET_TRIGGER_CHARS);
    let max_payload = "p".repeat(MAX_SNIPPET_PAYLOAD_CHARS);
    assert!(SnippetEntry::new(max_trigger, max_payload).is_ok());

    let over_trigger = "t".repeat(MAX_SNIPPET_TRIGGER_CHARS + 1);
    assert!(matches!(
        SnippetEntry::new(over_trigger, "ok"),
        Err(OwoError::InvalidDomainValue {
            field: "trigger",
            ..
        })
    ));

    let over_payload = "p".repeat(MAX_SNIPPET_PAYLOAD_CHARS + 1);
    assert!(matches!(
        SnippetEntry::new("ok", over_payload),
        Err(OwoError::InvalidDomainValue {
            field: "payload",
            ..
        })
    ));
    Ok(())
}

#[test]
fn transcript_record_and_segment_validate_timestamps_ids_and_redact_debug()
-> Result<(), Box<dyn std::error::Error>> {
    assert_zeroize_on_drop::<TranscriptSegment>();
    assert_zeroize_on_drop::<TranscriptRecord>();

    let valid_record = TranscriptRecord {
        record_id: "mtg_2026-12-03_001".to_owned(),
        mode: SessionMode::Meeting,
        created_at_unix_ms: 1_796_320_000_000,
        host_time_ns: 42_000_000,
        segments: vec![
            TranscriptSegment {
                speaker: SpeakerLabel::Me,
                start_ms: 0,
                end_ms: 1_250,
                host_time_ns: 42_000_000,
                text: "Confidential meeting remark.".to_owned(),
            },
            TranscriptSegment {
                speaker: SpeakerLabel::Others,
                start_ms: 1_250,
                end_ms: 2_500,
                host_time_ns: 43_250_000,
                text: "Sounds crisp.".to_owned(),
            },
            TranscriptSegment {
                speaker: SpeakerLabel::Speaker(2),
                start_ms: 2_500,
                end_ms: 2_500,
                host_time_ns: 44_500_000,
                text: String::new(),
            },
        ],
    };
    valid_record.validate()?;
    let dbg = format!("{valid_record:?}");
    assert!(dbg.contains("[REDACTED]"));
    assert!(!dbg.contains("Confidential meeting remark"));

    let mut inverted = valid_record.clone();
    inverted.segments[0].start_ms = 2_000;
    inverted.segments[0].end_ms = 1_999;
    assert!(matches!(
        inverted.validate(),
        Err(OwoError::InvalidDomainValue {
            field: "end_ms",
            ..
        })
    ));

    let mut bad_ctrl = valid_record.clone();
    bad_ctrl.segments[0].text = "escape\x1b[31mseq".to_owned();
    assert!(matches!(
        bad_ctrl.validate(),
        Err(OwoError::InvalidDomainValue { field: "text", .. })
    ));

    let mut traversal_id = valid_record;
    traversal_id.record_id = "../evil".to_owned();
    assert!(matches!(
        traversal_id.validate(),
        Err(OwoError::InvalidDomainValue {
            field: "record_id",
            ..
        })
    ));
    Ok(())
}

#[test]
fn app_context_enforces_bounds_redacts_debug_and_blocks_whitespace_bypass()
-> Result<(), Box<dyn std::error::Error>> {
    assert_zeroize_on_drop::<AppContext>();

    let exact_ctx = "x".repeat(MAX_CONTEXT_CHARS);
    let editor = AppContext::new(
        "dev.zed.Zed",
        "Zed",
        ToneProfile::Technical,
        Some(exact_ctx.clone()),
        Some(exact_ctx),
        false,
    )?;
    assert!(!editor.is_terminal_app());
    assert!(!editor.is_password_manager());
    assert!(!editor.is_sensitive_context());
    assert!(editor.allows_context_read());

    let dbg = format!("{editor:?}");
    assert!(dbg.contains("[REDACTED]"));
    assert!(!dbg.contains("xxxx"));

    // Leading/trailing whitespace in bundle_id must be rejected so denylists cannot be bypassed.
    assert!(matches!(
        AppContext::new(
            " com.1password.1password ",
            "1Password",
            ToneProfile::Professional,
            None,
            None,
            false,
        ),
        Err(OwoError::InvalidDomainValue {
            field: "bundle_id",
            ..
        })
    ));

    let over_ctx = "x".repeat(MAX_CONTEXT_CHARS + 1);
    assert!(matches!(
        AppContext::new(
            "dev.zed.Zed",
            "Zed",
            ToneProfile::Technical,
            Some(over_ctx.clone()),
            None,
            false,
        ),
        Err(OwoError::InvalidDomainValue {
            field: "selected_text",
            ..
        })
    ));
    assert!(matches!(
        AppContext::new(
            "dev.zed.Zed",
            "Zed",
            ToneProfile::Technical,
            None,
            Some(over_ctx),
            false,
        ),
        Err(OwoError::InvalidDomainValue {
            field: "surrounding_context",
            ..
        })
    ));

    let terminal = AppContext::new(
        "com.mitchellh.ghostty",
        "Ghostty",
        ToneProfile::Technical,
        None,
        None,
        false,
    )?;
    assert!(terminal.is_terminal_app());
    assert!(!terminal.allows_context_read());

    let password_mgr = AppContext::new(
        "com.1password.1password",
        "1Password",
        ToneProfile::Professional,
        None,
        None,
        false,
    )?;
    assert!(password_mgr.is_password_manager());
    assert!(password_mgr.is_sensitive_context());
    assert!(!password_mgr.allows_context_read());

    let secure_field = AppContext::new(
        "com.apple.Safari",
        "Safari",
        ToneProfile::Casual,
        None,
        None,
        true,
    )?;
    assert!(secure_field.is_sensitive_context());
    assert!(!secure_field.allows_context_read());
    Ok(())
}

#[test]
fn local_runtime_config_parses_cleanup_level_provider_and_style_presets()
-> Result<(), Box<dyn std::error::Error>> {
    use owo_core::{CleanupLevel, CleanupProvider, MAX_STYLE_OVERRIDES, StylePreset};

    let toml_cfg = r#"
        [dictation]
        cleanup_level = "light"
        cleanup_provider = "local_qwen3"
        progressive_pause_cleanup = false

        [style]
        default_preset = "formal"
        personal_chat = "very_casual"
        work_chat = "casual"
        email = "formal"

        [style.per_app_overrides]
        "com.tinyspeck.slackmacgap" = "excited"
        "com.apple.MobileSMS" = "very_casual"
    "#;
    let parsed = LocalRuntimeConfig::from_toml_str(toml_cfg)?;
    assert_eq!(parsed.dictation.cleanup_level, CleanupLevel::Light);
    assert_eq!(
        parsed.dictation.cleanup_provider,
        CleanupProvider::LocalQwen3
    );
    assert!(!parsed.dictation.progressive_pause_cleanup);
    assert_eq!(parsed.style.default_preset, StylePreset::Formal);
    assert_eq!(parsed.style.personal_chat, StylePreset::VeryCasual);
    assert_eq!(
        parsed
            .style
            .per_app_overrides
            .get("com.tinyspeck.slackmacgap")
            .copied(),
        Some(StylePreset::Excited)
    );

    // Exceeding MAX_STYLE_OVERRIDES fails closed.
    let mut too_many = SpeakConfig::default();
    for i in 0..=MAX_STYLE_OVERRIDES {
        too_many
            .runtime
            .style
            .per_app_overrides
            .insert(format!("com.example.app{i}"), StylePreset::Casual);
    }
    assert!(matches!(
        too_many.validate(),
        Err(OwoError::ConfigValidation {
            field: "style.per_app_overrides",
            ..
        })
    ));
    Ok(())
}

#[test]
fn speak_config_pill_enabled_defaults_true_and_round_trips_toml()
-> Result<(), Box<dyn std::error::Error>> {
    let default_cfg = SpeakConfig::from_toml_str("schema_version = 1\n")?;
    assert!(default_cfg.pill.enabled);

    let disabled = SpeakConfig::from_toml_str("schema_version = 1\n[pill]\nenabled = false\n")?;
    assert!(!disabled.pill.enabled);

    let serialized = toml::to_string_pretty(&disabled)?;
    let round_tripped = SpeakConfig::from_toml_str(&serialized)?;
    assert_eq!(round_tripped, disabled);
    assert!(!round_tripped.pill.enabled);

    let unknown_pill_field =
        SpeakConfig::from_toml_str("schema_version = 1\n[pill]\nunknown_option = true\n");
    assert!(matches!(
        unknown_pill_field,
        Err(OwoError::ConfigParse { .. })
    ));
    Ok(())
}

#[test]
fn local_runtime_config_validates_optional_lora_adapter_path()
-> Result<(), Box<dyn std::error::Error>> {
    let default_cfg = LocalRuntimeConfig::from_toml_str("")?;
    assert_eq!(default_cfg.lora_adapter_path, None);

    let rel_cfg = LocalRuntimeConfig::from_toml_str(
        "lora_adapter_path = \"adapters/dictation.safetensors\"\n",
    )?;
    assert_eq!(
        rel_cfg.lora_adapter_path.as_deref(),
        Some(std::path::Path::new("adapters/dictation.safetensors"))
    );

    let abs_cfg = LocalRuntimeConfig::from_toml_str(
        "lora_adapter_path = \"/Library/Application Support/owo-speak/adapters/lora\"\n",
    )?;
    assert_eq!(
        abs_cfg.lora_adapter_path.as_deref(),
        Some(std::path::Path::new(
            "/Library/Application Support/owo-speak/adapters/lora"
        ))
    );

    for bad_toml in [
        "lora_adapter_path = \"\"\n",
        "lora_adapter_path = \"../escape/adapters.safetensors\"\n",
        "lora_adapter_path = \"/tmp/adapters.safetensors\"\n",
        "lora_adapter_path = \"/private/tmp/adapters.safetensors\"\n",
    ] {
        assert!(
            matches!(
                LocalRuntimeConfig::from_toml_str(bad_toml),
                Err(OwoError::ConfigValidation {
                    field: "lora_adapter_path",
                    ..
                })
            ),
            "expected ConfigValidation error for: {bad_toml}"
        );
    }
    Ok(())
}

#[test]
fn local_runtime_config_feedback_defaults_fail_closed_and_round_trip_toml()
-> Result<(), Box<dyn std::error::Error>> {
    use owo_core::{DictLearningMode, FeedbackSettings};

    let default_cfg = LocalRuntimeConfig::from_toml_str("")?;
    assert_eq!(default_cfg.feedback, FeedbackSettings::default());
    assert!(!default_cfg.feedback.enabled);
    assert!(!default_cfg.feedback.capture_audio);
    assert!(default_cfg.feedback.watch_post_paste_edits);
    assert_eq!(default_cfg.feedback.edit_sample_delays_secs, vec![5, 15]);
    assert_eq!(default_cfg.feedback.retention_days, 14);
    assert_eq!(default_cfg.feedback.max_traces, 500);
    assert_eq!(default_cfg.feedback.max_disk_mb, 100);
    assert_eq!(
        default_cfg.feedback.dict_learning,
        DictLearningMode::Suggest
    );
    assert_eq!(default_cfg.feedback.dict_promote_threshold, 2);
    assert!(default_cfg.feedback.excluded_bundles.is_empty());

    let custom_toml = r#"
        [feedback]
        enabled = true
        capture_audio = true
        watch_post_paste_edits = true
        edit_sample_delays_secs = [3, 10, 30]
        retention_days = 7
        max_traces = 250
        max_disk_mb = 50
        dict_learning = "auto"
        dict_promote_threshold = 3
        excluded_bundles = ["com.example.secret", "org.example.private"]
    "#;
    let parsed = LocalRuntimeConfig::from_toml_str(custom_toml)?;
    assert!(parsed.feedback.enabled);
    assert!(parsed.feedback.capture_audio);
    assert_eq!(parsed.feedback.edit_sample_delays_secs, vec![3, 10, 30]);
    assert_eq!(parsed.feedback.retention_days, 7);
    assert_eq!(parsed.feedback.max_traces, 250);
    assert_eq!(parsed.feedback.max_disk_mb, 50);
    assert_eq!(parsed.feedback.dict_learning, DictLearningMode::Auto);
    assert_eq!(parsed.feedback.dict_promote_threshold, 3);
    assert_eq!(
        parsed.feedback.excluded_bundles,
        vec![
            "com.example.secret".to_owned(),
            "org.example.private".to_owned()
        ]
    );

    let serialized = toml::to_string_pretty(&parsed)?;
    let round_tripped = LocalRuntimeConfig::from_toml_str(&serialized)?;
    assert_eq!(round_tripped, parsed);

    // Invalid ranges & non-monotonic sample delays fail closed.
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str("[feedback]\nretention_days = 0\n"),
        Err(OwoError::ConfigValidation {
            field: "feedback.retention_days",
            ..
        })
    ));
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str("[feedback]\nmax_traces = 0\n"),
        Err(OwoError::ConfigValidation {
            field: "feedback.max_traces",
            ..
        })
    ));
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str("[feedback]\nmax_disk_mb = 0\n"),
        Err(OwoError::ConfigValidation {
            field: "feedback.max_disk_mb",
            ..
        })
    ));
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str("[feedback]\ndict_promote_threshold = 0\n"),
        Err(OwoError::ConfigValidation {
            field: "feedback.dict_promote_threshold",
            ..
        })
    ));
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str("[feedback]\nedit_sample_delays_secs = [15, 5]\n"),
        Err(OwoError::ConfigValidation {
            field: "feedback.edit_sample_delays_secs",
            ..
        })
    ));
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str("[feedback]\nedit_sample_delays_secs = [0, 5]\n"),
        Err(OwoError::ConfigValidation {
            field: "feedback.edit_sample_delays_secs",
            ..
        })
    ));
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str("[feedback]\nunknown_key = true\n"),
        Err(OwoError::ConfigParse { .. })
    ));
    Ok(())
}

#[test]
fn local_runtime_config_meeting_detection_defaults_fail_closed_and_validates_bounds()
-> Result<(), Box<dyn std::error::Error>> {
    use owo_core::{
        DEFAULT_MEETING_DISMISS_COOLDOWN_SECS, DEFAULT_MEETING_PROMPT_TIMEOUT_SECS,
        DEFAULT_MEETING_START_DEBOUNCE_SECS, DEFAULT_MEETING_STOP_GRACE_SECS,
        MAX_MEETING_DETECT_BUNDLES, MAX_MEETING_DISMISS_COOLDOWN_SECS,
        MAX_MEETING_PROMPT_TIMEOUT_SECS, MAX_MEETING_START_DEBOUNCE_SECS,
        MAX_MEETING_STOP_GRACE_SECS, MIN_MEETING_DISMISS_COOLDOWN_SECS,
        MIN_MEETING_PROMPT_TIMEOUT_SECS, MIN_MEETING_START_DEBOUNCE_SECS,
        MIN_MEETING_STOP_GRACE_SECS, MeetingAutoDetectMode, MeetingDetectionSettings,
    };

    let default_cfg = LocalRuntimeConfig::from_toml_str("")?;
    assert_eq!(
        default_cfg.meeting_detection,
        MeetingDetectionSettings::default()
    );
    assert_eq!(
        default_cfg.meeting_detection.mode,
        MeetingAutoDetectMode::Off
    );
    assert!(default_cfg.meeting_detection.auto_stop);
    assert_eq!(
        default_cfg.meeting_detection.start_debounce_secs,
        DEFAULT_MEETING_START_DEBOUNCE_SECS
    );
    assert_eq!(
        default_cfg.meeting_detection.stop_grace_secs,
        DEFAULT_MEETING_STOP_GRACE_SECS
    );
    assert_eq!(
        default_cfg.meeting_detection.prompt_timeout_secs,
        DEFAULT_MEETING_PROMPT_TIMEOUT_SECS
    );
    assert_eq!(
        default_cfg.meeting_detection.dismiss_cooldown_secs,
        DEFAULT_MEETING_DISMISS_COOLDOWN_SECS
    );
    assert!(default_cfg.meeting_detection.extra_bundle_ids.is_empty());
    assert!(default_cfg.meeting_detection.excluded_bundle_ids.is_empty());

    let custom_toml = r#"
        [meeting_detection]
        mode = "prompt"
        auto_stop = false
        start_debounce_secs = 8
        stop_grace_secs = 30
        prompt_timeout_secs = 45
        dismiss_cooldown_secs = 240
        extra_bundle_ids = ["com.example.customcall"]
        excluded_bundle_ids = ["com.apple.FaceTime"]
    "#;
    let parsed = LocalRuntimeConfig::from_toml_str(custom_toml)?;
    assert_eq!(parsed.meeting_detection.mode, MeetingAutoDetectMode::Prompt);
    assert!(!parsed.meeting_detection.auto_stop);
    assert_eq!(parsed.meeting_detection.start_debounce_secs, 8);
    assert_eq!(parsed.meeting_detection.stop_grace_secs, 30);
    assert_eq!(parsed.meeting_detection.prompt_timeout_secs, 45);
    assert_eq!(parsed.meeting_detection.dismiss_cooldown_secs, 240);
    assert_eq!(
        parsed.meeting_detection.extra_bundle_ids,
        vec!["com.example.customcall".to_owned()]
    );
    assert_eq!(
        parsed.meeting_detection.excluded_bundle_ids,
        vec!["com.apple.FaceTime".to_owned()]
    );

    let serialized = toml::to_string_pretty(&parsed)?;
    let round_tripped = LocalRuntimeConfig::from_toml_str(&serialized)?;
    assert_eq!(round_tripped, parsed);

    let auto_record =
        LocalRuntimeConfig::from_toml_str("[meeting_detection]\nmode = \"auto_record\"\n")?;
    assert_eq!(
        auto_record.meeting_detection.mode,
        MeetingAutoDetectMode::AutoRecord
    );

    let at_min = format!(
        "[meeting_detection]\n\
         start_debounce_secs = {MIN_MEETING_START_DEBOUNCE_SECS}\n\
         stop_grace_secs = {MIN_MEETING_STOP_GRACE_SECS}\n\
         prompt_timeout_secs = {MIN_MEETING_PROMPT_TIMEOUT_SECS}\n\
         dismiss_cooldown_secs = {MIN_MEETING_DISMISS_COOLDOWN_SECS}\n"
    );
    LocalRuntimeConfig::from_toml_str(&at_min)?;

    let at_max = format!(
        "[meeting_detection]\n\
         start_debounce_secs = {MAX_MEETING_START_DEBOUNCE_SECS}\n\
         stop_grace_secs = {MAX_MEETING_STOP_GRACE_SECS}\n\
         prompt_timeout_secs = {MAX_MEETING_PROMPT_TIMEOUT_SECS}\n\
         dismiss_cooldown_secs = {MAX_MEETING_DISMISS_COOLDOWN_SECS}\n"
    );
    LocalRuntimeConfig::from_toml_str(&at_max)?;

    assert!(matches!(
        LocalRuntimeConfig::from_toml_str("[meeting_detection]\nstart_debounce_secs = 0\n"),
        Err(OwoError::ConfigValidation {
            field: "meeting_detection.start_debounce_secs",
            ..
        })
    ));
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str(&format!(
            "[meeting_detection]\nstart_debounce_secs = {}\n",
            MAX_MEETING_START_DEBOUNCE_SECS + 1
        )),
        Err(OwoError::ConfigValidation {
            field: "meeting_detection.start_debounce_secs",
            ..
        })
    ));
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str("[meeting_detection]\nstop_grace_secs = 4\n"),
        Err(OwoError::ConfigValidation {
            field: "meeting_detection.stop_grace_secs",
            ..
        })
    ));
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str(&format!(
            "[meeting_detection]\nstop_grace_secs = {}\n",
            MAX_MEETING_STOP_GRACE_SECS + 1
        )),
        Err(OwoError::ConfigValidation {
            field: "meeting_detection.stop_grace_secs",
            ..
        })
    ));
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str("[meeting_detection]\nprompt_timeout_secs = 4\n"),
        Err(OwoError::ConfigValidation {
            field: "meeting_detection.prompt_timeout_secs",
            ..
        })
    ));
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str(&format!(
            "[meeting_detection]\nprompt_timeout_secs = {}\n",
            MAX_MEETING_PROMPT_TIMEOUT_SECS + 1
        )),
        Err(OwoError::ConfigValidation {
            field: "meeting_detection.prompt_timeout_secs",
            ..
        })
    ));
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str("[meeting_detection]\ndismiss_cooldown_secs = 14\n"),
        Err(OwoError::ConfigValidation {
            field: "meeting_detection.dismiss_cooldown_secs",
            ..
        })
    ));
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str(&format!(
            "[meeting_detection]\ndismiss_cooldown_secs = {}\n",
            MAX_MEETING_DISMISS_COOLDOWN_SECS + 1
        )),
        Err(OwoError::ConfigValidation {
            field: "meeting_detection.dismiss_cooldown_secs",
            ..
        })
    ));
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str(
            "[meeting_detection]\nextra_bundle_ids = [\"bad bundle id\"]\n"
        ),
        Err(OwoError::ConfigValidation {
            field: "meeting_detection.extra_bundle_ids",
            ..
        })
    ));
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str(
            "[meeting_detection]\nexcluded_bundle_ids = [\"../escape\"]\n"
        ),
        Err(OwoError::ConfigValidation {
            field: "meeting_detection.excluded_bundle_ids",
            ..
        })
    ));

    let too_many_extra = (0..=MAX_MEETING_DETECT_BUNDLES)
        .map(|i| format!("\"com.example.app{i}\""))
        .collect::<Vec<_>>()
        .join(", ");
    assert!(matches!(
        LocalRuntimeConfig::from_toml_str(&format!(
            "[meeting_detection]\nextra_bundle_ids = [{too_many_extra}]\n"
        )),
        Err(OwoError::ConfigValidation {
            field: "meeting_detection.extra_bundle_ids",
            ..
        })
    ));

    assert!(matches!(
        LocalRuntimeConfig::from_toml_str("[meeting_detection]\nunknown_key = true\n"),
        Err(OwoError::ConfigParse { .. })
    ));

    let speak_cfg = SpeakConfig::default();
    let speak_toml = toml::to_string_pretty(&speak_cfg)?;
    assert!(!speak_toml.contains("meeting_detection"));
    Ok(())
}
