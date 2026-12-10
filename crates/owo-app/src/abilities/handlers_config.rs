use super::*;

pub(super) fn cmd_status<K, C>(
    env: &AppEnv<K, C>,
    ctx: &DispatchContext<'_>,
) -> Result<Value, String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let cfg = load_speak_config(&env.paths.config_path).map_err(|e| e.to_string())?;
    let (transcript_count, latest_updated_at_unix_ms) = if env.paths.store_dir.exists() {
        let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())
            .map_err(|e| e.to_string())?;
        store.status_stats().map_err(|e| e.to_string())?
    } else {
        (0, 0)
    };
    let dictionary_count = load_dictionary(&env.paths.vocab_dir, &env.key_provider)
        .map_err(|e| e.to_string())?
        .len();
    let snippet_count = load_snippets(&env.paths.vocab_dir, &env.key_provider)
        .map_err(|e| e.to_string())?
        .len();
    let active_theme = ctx.theme_paths.map(load_unified_theme).unwrap_or_default();
    let policy_tier = ctx.policy.map_or("managed", |p| p.mode.as_str());

    Ok(json!({
        "product": "OwO Speak",
        "version": env!("CARGO_PKG_VERSION"),
        "standalone": true,
        "zero_network_core": true,
        "encrypted_at_rest": true,
        "theme_preset": active_theme.preset_id,
        "live_state": ctx.live_state.and_then(|s| s.live_state.clone()).unwrap_or_else(|| "idle".to_owned()),
        "transcript_count": transcript_count,
        "latest_updated_at_unix_ms": latest_updated_at_unix_ms,
        "dictionary_count": dictionary_count,
        "snippet_count": snippet_count,
        "control_socket_enabled": cfg.meetings.control_socket_enabled,
        "control_socket_present": env.paths.control_socket_path.exists(),
        "feedback_enabled": cfg.runtime.feedback.enabled,
        "mcp_policy_tier": policy_tier
    }))
}

pub(super) fn cmd_health<K, C>(
    env: &AppEnv<K, C>,
    ctx: &DispatchContext<'_>,
) -> Result<Value, String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let cfg = load_speak_config(&env.paths.config_path).map_err(|e| e.to_string())?;
    let live_state = ctx
        .live_state
        .and_then(|s| s.live_state.clone())
        .unwrap_or_else(|| "idle".to_owned());
    Ok(json!({
        "service_id": SPEAK_SERVICE_ID,
        "status": "healthy",
        "version": env!("CARGO_PKG_VERSION"),
        "live_state": live_state,
        "control_socket_enabled": cfg.meetings.control_socket_enabled,
        "control_socket_present": env.paths.control_socket_path.exists(),
        "zero_network_core": true,
        "encrypted_at_rest": true
    }))
}

pub(super) fn cmd_version() -> Value {
    json!({
        "product": "OwO Speak",
        "service_id": SPEAK_SERVICE_ID,
        "version": env!("CARGO_PKG_VERSION"),
        "protocol": owo_ctl::PROTOCOL_NAME,
        "protocol_version": owo_ctl::PROTOCOL_VERSION.major,
        "protocol_semver": owo_ctl::PROTOCOL_VERSION_STR
    })
}

pub(super) fn cmd_doctor<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let bundle_path = args
        .get("bundle_path")
        .and_then(Value::as_str)
        .map(PathBuf::from);
    let report =
        build_doctor_report(env, bundle_path.as_deref(), None).map_err(|e| e.to_string())?;
    serde_json::to_value(&report).map_err(|e| e.to_string())
}

pub(super) fn cmd_models_status<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let mut installed = Vec::new();
    match fs::read_dir(&env.paths.models_dir) {
        Ok(entries) => {
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str()
                    && !name.starts_with('.')
                {
                    installed.push(name.to_owned());
                }
            }
            installed.sort();
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => return Err(format!("failed to read models directory: {err}")),
    }

    Ok(json!({
        "count": installed.len(),
        "models_installed": installed,
        "zero_network_core": true,
        "downloader": "owo-fetch",
        "guidance": "Use isolated zero-TCC `owo-fetch --list` / `owo-fetch --download <model-id>` for model downloads or air-gapped imports."
    }))
}

pub(super) fn cmd_config_get<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let cfg = load_speak_config(&env.paths.config_path).map_err(|e| e.to_string())?;
    serialize_merged_config(&cfg)
}

pub(super) fn serialize_merged_config(cfg: &SpeakConfig) -> Result<Value, String> {
    let mut map = match serde_json::to_value(cfg).map_err(|e| e.to_string())? {
        Value::Object(m) => m,
        _ => return Err("failed to serialize SpeakConfig as JSON object".to_owned()),
    };
    map.insert(
        "camera".to_owned(),
        serde_json::to_value(&cfg.camera).map_err(|e| e.to_string())?,
    );
    map.insert(
        "runtime".to_owned(),
        serde_json::to_value(&cfg.runtime).map_err(|e| e.to_string())?,
    );
    Ok(Value::Object(map))
}

pub(super) fn cmd_config_set<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    if args.is_empty() {
        return Err("at least one non-security config field is required".to_owned());
    }

    let mut cfg = load_speak_config(&env.paths.config_path).map_err(|e| e.to_string())?;
    let mut updated_fields = Vec::new();

    for (key, val) in args {
        match key.as_str() {
            "approval_token" => {}
            "control_socket_enabled"
            | "mux_control_socket_enabled"
            | "emit_mux_readonly_feed"
            | "allow_accessibility_context"
            | "retain_raw_audio"
            | "audio_retention_days"
            | "feedback_enabled"
            | "feedback_capture_audio"
            | "feedback"
            | "vault"
            | "anti_chatbot_guard"
            | "transcript_store_dir" => {
                return Err(format!(
                    "`{key}` is a security-boundary setting; use `owo_speak_security_config_set` / `speak.security_config_set` (requires prompt-user approval)"
                ));
            }
            "input_device" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`input_device` must be a string".to_owned())?;
                cfg.audio.input_device = s.trim().to_owned();
                updated_fields.push(key.clone());
            }
            "sample_rate_hz" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`sample_rate_hz` must be an integer".to_owned())?;
                cfg.audio.sample_rate_hz =
                    u32::try_from(raw).map_err(|_| "`sample_rate_hz` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "vad_aggressiveness" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`vad_aggressiveness` must be an integer".to_owned())?;
                cfg.audio.vad_aggressiveness = u8::try_from(raw)
                    .map_err(|_| "`vad_aggressiveness` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "realtime_workgroup" => {
                cfg.audio.realtime_workgroup = val
                    .as_bool()
                    .ok_or_else(|| "`realtime_workgroup` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "asr_model" => {
                cfg.asr.model = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `asr_model`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "spotter_model" => {
                cfg.asr.spotter_model = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `spotter_model`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "compute_units" => {
                cfg.asr.compute_units = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `compute_units`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "language" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`language` must be a string".to_owned())?;
                cfg.asr.language = s.trim().to_owned();
                updated_fields.push(key.clone());
            }
            "cleanup_backend" => {
                cfg.cleanup.backend = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `cleanup_backend`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "cleanup_model" => {
                cfg.cleanup.model = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `cleanup_model`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "prompt_lookup_decoding" => {
                cfg.cleanup.prompt_lookup_decoding = val
                    .as_bool()
                    .ok_or_else(|| "`prompt_lookup_decoding` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "max_output_ratio" => {
                cfg.cleanup.max_output_ratio = val
                    .as_f64()
                    .ok_or_else(|| "`max_output_ratio` must be a number".to_owned())?;
                updated_fields.push(key.clone());
            }
            "pill_position" => {
                cfg.pill.position = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `pill_position`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "waveform_fps" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`waveform_fps` must be an integer".to_owned())?;
                cfg.pill.waveform_fps =
                    u16::try_from(raw).map_err(|_| "`waveform_fps` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "trigger_mode" => {
                cfg.pill.trigger_mode = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `trigger_mode`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "public_glossary" => {
                cfg.public_glossary = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `public_glossary`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "cleanup_level" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`cleanup_level` must be a string".to_owned())?;
                cfg.runtime.dictation.cleanup_level = parse_cleanup_level(s)?;
                updated_fields.push(key.clone());
            }
            "cleanup_provider" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`cleanup_provider` must be a string".to_owned())?;
                cfg.runtime.dictation.cleanup_provider = parse_cleanup_provider(s)?;
                updated_fields.push(key.clone());
            }
            "enable_llm_cleanup" | "cleanup_enabled" => {
                let enabled = val
                    .as_bool()
                    .ok_or_else(|| format!("`{key}` must be a boolean"))?;
                cfg.cleanup.enabled = enabled;
                cfg.runtime.dictation.enable_llm_cleanup = enabled;
                updated_fields.push(key.clone());
            }
            "progressive_pause_cleanup" => {
                cfg.runtime.dictation.progressive_pause_cleanup = val
                    .as_bool()
                    .ok_or_else(|| "`progressive_pause_cleanup` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "pre_roll_ms" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`pre_roll_ms` must be an integer".to_owned())?;
                cfg.runtime.dictation.pre_roll_ms =
                    u32::try_from(raw).map_err(|_| "`pre_roll_ms` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "vad_pause_ms" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`vad_pause_ms` must be an integer".to_owned())?;
                cfg.runtime.dictation.vad_pause_ms =
                    u32::try_from(raw).map_err(|_| "`vad_pause_ms` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "default_style" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`default_style` must be a string".to_owned())?;
                cfg.runtime.style.default_preset = parse_style_preset(s)?;
                updated_fields.push(key.clone());
            }
            "personal_chat_style" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`personal_chat_style` must be a string".to_owned())?;
                cfg.runtime.style.personal_chat = parse_style_preset(s)?;
                updated_fields.push(key.clone());
            }
            "work_chat_style" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`work_chat_style` must be a string".to_owned())?;
                cfg.runtime.style.work_chat = parse_style_preset(s)?;
                updated_fields.push(key.clone());
            }
            "email_style" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`email_style` must be a string".to_owned())?;
                cfg.runtime.style.email = parse_style_preset(s)?;
                updated_fields.push(key.clone());
            }
            "dictation_shortcut" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`dictation_shortcut` must be a string".to_owned())?;
                cfg.runtime.hotkeys.dictation_shortcut = s.trim().to_owned();
                updated_fields.push(key.clone());
            }
            "command_shortcut" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`command_shortcut` must be a string".to_owned())?;
                cfg.runtime.hotkeys.command_shortcut = s.trim().to_owned();
                updated_fields.push(key.clone());
            }
            "meeting_shortcut" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`meeting_shortcut` must be a string".to_owned())?;
                cfg.runtime.hotkeys.meeting_shortcut = s.trim().to_owned();
                updated_fields.push(key.clone());
            }
            "resting_pill_enabled" | "pill_enabled" => {
                cfg.pill.enabled = val
                    .as_bool()
                    .ok_or_else(|| format!("`{key}` must be a boolean"))?;
                updated_fields.push(key.clone());
            }
            "model_cache_dir" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`model_cache_dir` must be a string".to_owned())?;
                cfg.asr.model_cache_dir = s.trim().to_owned();
                updated_fields.push(key.clone());
            }
            "camera_enabled" => {
                cfg.camera.enabled = val
                    .as_bool()
                    .ok_or_else(|| "`camera_enabled` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "upstream_camera_id" => {
                cfg.camera.upstream_camera_id = match val {
                    Value::Null => None,
                    Value::String(s) => {
                        let trimmed = s.trim();
                        if trimmed.is_empty() {
                            None
                        } else {
                            Some(trimmed.to_owned())
                        }
                    }
                    _ => return Err("`upstream_camera_id` must be a string or null".to_owned()),
                };
                updated_fields.push(key.clone());
            }
            "meetings_enabled" => {
                cfg.meetings.enabled = val
                    .as_bool()
                    .ok_or_else(|| "`meetings_enabled` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "capture_others_via_process_tap" => {
                cfg.meetings.capture_others_via_process_tap = val.as_bool().ok_or_else(|| {
                    "`capture_others_via_process_tap` must be a boolean".to_owned()
                })?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_mode" => {
                cfg.runtime.meeting_detection.mode = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `meeting_detection_mode`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_auto_stop" => {
                cfg.runtime.meeting_detection.auto_stop = val
                    .as_bool()
                    .ok_or_else(|| "`meeting_detection_auto_stop` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_start_debounce_secs" => {
                let raw = val.as_u64().ok_or_else(|| {
                    "`meeting_detection_start_debounce_secs` must be an integer".to_owned()
                })?;
                cfg.runtime.meeting_detection.start_debounce_secs =
                    u16::try_from(raw).map_err(|_| {
                        "`meeting_detection_start_debounce_secs` out of range".to_owned()
                    })?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_stop_grace_secs" => {
                let raw = val.as_u64().ok_or_else(|| {
                    "`meeting_detection_stop_grace_secs` must be an integer".to_owned()
                })?;
                cfg.runtime.meeting_detection.stop_grace_secs = u16::try_from(raw)
                    .map_err(|_| "`meeting_detection_stop_grace_secs` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_prompt_timeout_secs" => {
                let raw = val.as_u64().ok_or_else(|| {
                    "`meeting_detection_prompt_timeout_secs` must be an integer".to_owned()
                })?;
                cfg.runtime.meeting_detection.prompt_timeout_secs =
                    u16::try_from(raw).map_err(|_| {
                        "`meeting_detection_prompt_timeout_secs` out of range".to_owned()
                    })?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_dismiss_cooldown_secs" => {
                let raw = val.as_u64().ok_or_else(|| {
                    "`meeting_detection_dismiss_cooldown_secs` must be an integer".to_owned()
                })?;
                cfg.runtime.meeting_detection.dismiss_cooldown_secs =
                    u16::try_from(raw).map_err(|_| {
                        "`meeting_detection_dismiss_cooldown_secs` out of range".to_owned()
                    })?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_extra_bundle_ids" => {
                cfg.runtime.meeting_detection.extra_bundle_ids =
                    serde_json::from_value(val.clone()).map_err(|err| {
                        format!("invalid `meeting_detection_extra_bundle_ids`: {err}")
                    })?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_excluded_bundle_ids" => {
                cfg.runtime.meeting_detection.excluded_bundle_ids =
                    serde_json::from_value(val.clone()).map_err(|err| {
                        format!("invalid `meeting_detection_excluded_bundle_ids`: {err}")
                    })?;
                updated_fields.push(key.clone());
            }
            "dictation_enabled" => {
                cfg.runtime.dictation.enabled = val
                    .as_bool()
                    .ok_or_else(|| "`dictation_enabled` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "agent_multiline_shift_return" => {
                cfg.runtime.dictation.agent_multiline_shift_return = val
                    .as_bool()
                    .ok_or_else(|| "`agent_multiline_shift_return` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "command_enabled" => {
                cfg.runtime.command.enabled = val
                    .as_bool()
                    .ok_or_else(|| "`command_enabled` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "hotkeys_mode" => {
                let mode: HotkeyMode = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `hotkeys_mode`: {err}"))?;
                cfg.runtime.hotkeys.mode = mode;
                updated_fields.push(key.clone());
            }
            "lora_adapter_path" => {
                cfg.runtime.lora_adapter_path = match val {
                    Value::Null => None,
                    Value::String(s) => {
                        let trimmed = s.trim();
                        if trimmed.is_empty() {
                            None
                        } else {
                            Some(validate_safe_input_path(trimmed, "lora_adapter_path")?)
                        }
                    }
                    _ => return Err("`lora_adapter_path` must be a string or null".to_owned()),
                };
                updated_fields.push(key.clone());
            }
            "per_app_style_overrides" => {
                let map = val
                    .as_object()
                    .ok_or_else(|| "`per_app_style_overrides` must be an object".to_owned())?;
                let mut parsed = BTreeMap::new();
                for (bundle_id, preset_val) in map {
                    let s = preset_val.as_str().ok_or_else(|| {
                        format!("`per_app_style_overrides.{bundle_id}` must be a string")
                    })?;
                    parsed.insert(bundle_id.clone(), parse_style_preset(s)?);
                }
                cfg.runtime.style.per_app_overrides = parsed;
                updated_fields.push(key.clone());
            }
            "feedback_dict_learning" => {
                let mode: DictLearningMode = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `feedback_dict_learning`: {err}"))?;
                cfg.runtime.feedback.dict_learning = mode;
                updated_fields.push(key.clone());
            }
            "feedback_dict_promote_threshold" => {
                let raw = val.as_u64().ok_or_else(|| {
                    "`feedback_dict_promote_threshold` must be an integer".to_owned()
                })?;
                cfg.runtime.feedback.dict_promote_threshold = u8::try_from(raw)
                    .map_err(|_| "`feedback_dict_promote_threshold` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "feedback_watch_post_paste_edits" => {
                cfg.runtime.feedback.watch_post_paste_edits = val.as_bool().ok_or_else(|| {
                    "`feedback_watch_post_paste_edits` must be a boolean".to_owned()
                })?;
                updated_fields.push(key.clone());
            }
            "feedback_edit_sample_delays_secs" => {
                cfg.runtime.feedback.edit_sample_delays_secs = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `feedback_edit_sample_delays_secs`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "feedback_retention_days" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`feedback_retention_days` must be an integer".to_owned())?;
                cfg.runtime.feedback.retention_days = u16::try_from(raw)
                    .map_err(|_| "`feedback_retention_days` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "feedback_max_traces" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`feedback_max_traces` must be an integer".to_owned())?;
                cfg.runtime.feedback.max_traces = usize::try_from(raw)
                    .map_err(|_| "`feedback_max_traces` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "feedback_max_disk_mb" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`feedback_max_disk_mb` must be an integer".to_owned())?;
                cfg.runtime.feedback.max_disk_mb = u32::try_from(raw)
                    .map_err(|_| "`feedback_max_disk_mb` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "feedback_excluded_bundles" => {
                cfg.runtime.feedback.excluded_bundles = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `feedback_excluded_bundles`: {err}"))?;
                updated_fields.push(key.clone());
            }
            other => {
                return Err(format!("unknown or unsupported config field `{other}`"));
            }
        }
    }

    if updated_fields.is_empty() {
        return Err("at least one non-security config field is required".to_owned());
    }

    save_speak_config(&env.paths.config_path, &cfg).map_err(|e| e.to_string())?;
    Ok(json!({
        "status": "updated",
        "updated_fields": updated_fields,
        "config": serialize_merged_config(&cfg)?
    }))
}

pub(super) fn cmd_security_config_set<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let mut cfg = load_speak_config(&env.paths.config_path).map_err(|e| e.to_string())?;
    let mut updated_fields = Vec::new();

    for (key, val) in args {
        match key.as_str() {
            "approval_token" => {}
            "control_socket_enabled" | "mux_control_socket_enabled" => {
                cfg.meetings.control_socket_enabled = val
                    .as_bool()
                    .ok_or_else(|| format!("`{key}` must be a boolean"))?;
                updated_fields.push(key.clone());
            }
            "emit_mux_readonly_feed" => {
                cfg.meetings.emit_mux_readonly_feed = val
                    .as_bool()
                    .ok_or_else(|| "`emit_mux_readonly_feed` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "allow_accessibility_context" => {
                cfg.runtime.command.allow_accessibility_context = val
                    .as_bool()
                    .ok_or_else(|| "`allow_accessibility_context` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "retain_raw_audio" => {
                cfg.meetings.retain_raw_audio = val
                    .as_bool()
                    .ok_or_else(|| "`retain_raw_audio` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "audio_retention_days" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`audio_retention_days` must be an integer".to_owned())?;
                cfg.meetings.audio_retention_days = u16::try_from(raw)
                    .map_err(|_| "`audio_retention_days` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "feedback_enabled" => {
                cfg.runtime.feedback.enabled = val
                    .as_bool()
                    .ok_or_else(|| "`feedback_enabled` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "feedback_capture_audio" => {
                cfg.runtime.feedback.capture_audio = val
                    .as_bool()
                    .ok_or_else(|| "`feedback_capture_audio` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "transcript_store_dir" => {
                cfg.runtime.transcript_store_dir = match val {
                    Value::Null => None,
                    Value::String(s) => {
                        let trimmed = s.trim();
                        if trimmed.is_empty() {
                            None
                        } else {
                            Some(validate_safe_input_path(trimmed, "transcript_store_dir")?)
                        }
                    }
                    _ => return Err("`transcript_store_dir` must be a string or null".to_owned()),
                };
                updated_fields.push(key.clone());
            }
            other => {
                return Err(format!("unknown security config field `{other}`"));
            }
        }
    }

    if updated_fields.is_empty() {
        return Err("at least one security config field must be supplied".to_owned());
    }

    save_speak_config(&env.paths.config_path, &cfg).map_err(|e| e.to_string())?;
    Ok(json!({
        "status": "updated",
        "updated_fields": updated_fields,
        "security": {
            "control_socket_enabled": cfg.meetings.control_socket_enabled,
            "mux_control_socket_enabled": cfg.meetings.control_socket_enabled,
            "emit_mux_readonly_feed": cfg.meetings.emit_mux_readonly_feed,
            "allow_accessibility_context": cfg.runtime.command.allow_accessibility_context,
            "retain_raw_audio": cfg.meetings.retain_raw_audio,
            "audio_retention_days": cfg.meetings.audio_retention_days,
            "feedback_enabled": cfg.runtime.feedback.enabled,
            "feedback_capture_audio": cfg.runtime.feedback.capture_audio,
            "transcript_store_dir": cfg.runtime.transcript_store_dir
        }
    }))
}

pub(super) fn cmd_dictionary_list<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let entries =
        load_dictionary(&env.paths.vocab_dir, &env.key_provider).map_err(|e| e.to_string())?;
    Ok(json!({
        "count": entries.len(),
        "entries": entries
    }))
}

pub(super) fn cmd_dictionary_add<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let canonical = args
        .get("canonical")
        .and_then(Value::as_str)
        .map(str::trim)
        .ok_or_else(|| "`canonical` string is required".to_owned())?;
    let aliases = match args.get("phonetic_aliases") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_str()
                    .map(|s| s.trim().to_owned())
                    .ok_or_else(|| "`phonetic_aliases` items must be strings".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err("`phonetic_aliases` must be an array of strings".to_owned()),
    };
    let case_sensitive = args
        .get("case_sensitive")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let entry =
        DictionaryEntry::new(canonical, aliases, case_sensitive).map_err(|e| e.to_string())?;
    let mut entries =
        load_dictionary(&env.paths.vocab_dir, &env.key_provider).map_err(|e| e.to_string())?;

    if let Some(existing) = entries
        .iter_mut()
        .find(|e| e.canonical.eq_ignore_ascii_case(&entry.canonical))
    {
        *existing = entry.clone();
    } else {
        if entries.len() >= MAX_DICTIONARY_ENTRIES {
            return Err(format!(
                "dictionary entry limit ({MAX_DICTIONARY_ENTRIES}) reached"
            ));
        }
        entries.push(entry.clone());
    }

    let _ = save_dictionary_encrypted(&env.paths.vocab_dir, &env.key_provider, &entries)
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "status": "saved",
        "entry": entry,
        "count": entries.len()
    }))
}

pub(super) fn cmd_dictionary_remove<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let canonical = args
        .get("canonical")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "`canonical` string is required".to_owned())?;
    let mut entries =
        load_dictionary(&env.paths.vocab_dir, &env.key_provider).map_err(|e| e.to_string())?;

    let before = entries.len();
    entries.retain(|e| !e.canonical.eq_ignore_ascii_case(canonical));
    let removed = entries.len() < before;
    if removed {
        let _ = save_dictionary_encrypted(&env.paths.vocab_dir, &env.key_provider, &entries)
            .map_err(|e| e.to_string())?;
    }

    Ok(json!({
        "status": if removed { "removed" } else { "not_found" },
        "canonical": canonical,
        "removed": removed,
        "count": entries.len()
    }))
}

pub(super) fn cmd_snippets_list<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let snippets =
        load_snippets(&env.paths.vocab_dir, &env.key_provider).map_err(|e| e.to_string())?;
    Ok(json!({
        "count": snippets.len(),
        "snippets": snippets
    }))
}

pub(super) fn cmd_snippets_add<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let trigger = args
        .get("trigger")
        .and_then(Value::as_str)
        .map(str::trim)
        .ok_or_else(|| "`trigger` string is required".to_owned())?;
    let payload = args
        .get("payload")
        .or_else(|| args.get("expansion"))
        .and_then(Value::as_str)
        .ok_or_else(|| "`payload` (or `expansion`) string is required".to_owned())?;

    let entry = SnippetEntry::new(trigger, payload).map_err(|e| e.to_string())?;
    let mut entries =
        load_snippets(&env.paths.vocab_dir, &env.key_provider).map_err(|e| e.to_string())?;

    if let Some(existing) = entries
        .iter_mut()
        .find(|s| s.trigger.eq_ignore_ascii_case(&entry.trigger))
    {
        existing.payload.clone_from(&entry.payload);
    } else {
        if entries.len() >= MAX_SNIPPET_ENTRIES {
            return Err(format!("snippet limit ({MAX_SNIPPET_ENTRIES}) reached"));
        }
        entries.push(entry.clone());
    }

    let _ = save_snippets_encrypted(&env.paths.vocab_dir, &env.key_provider, &entries)
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "status": "saved",
        "trigger": entry.trigger,
        "count": entries.len()
    }))
}

pub(super) fn cmd_snippets_remove<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let trigger = args
        .get("trigger")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "`trigger` string is required".to_owned())?;
    let mut entries =
        load_snippets(&env.paths.vocab_dir, &env.key_provider).map_err(|e| e.to_string())?;

    let before = entries.len();
    entries.retain(|s| !s.trigger.eq_ignore_ascii_case(trigger));
    let removed = entries.len() < before;
    if removed {
        let _ = save_snippets_encrypted(&env.paths.vocab_dir, &env.key_provider, &entries)
            .map_err(|e| e.to_string())?;
    }

    Ok(json!({
        "status": if removed { "removed" } else { "not_found" },
        "trigger": trigger,
        "removed": removed,
        "count": entries.len()
    }))
}

pub(super) fn cmd_feedback_summary<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let cfg = load_speak_config(&env.paths.config_path).map_err(|e| e.to_string())?;
    let feedback_dir = env.paths.feedback_dir();
    let (trace_count, telemetry, candidate_count) = if feedback_dir.exists() {
        let store = FeedbackStore::open(&feedback_dir, env.feedback_key_provider.clone())
            .map_err(|e| e.to_string())?;
        let traces = store.list_traces().map_err(|e| e.to_string())?;
        let telemetry = store.load_telemetry().map_err(|e| e.to_string())?;
        let candidates = store.load_dict_candidates().map_err(|e| e.to_string())?;
        (traces.len(), telemetry, candidates.candidates.len())
    } else {
        (0, owo_store::FeedbackTelemetry::default(), 0)
    };

    Ok(json!({
        "enabled": cfg.runtime.feedback.enabled,
        "capture_audio": cfg.runtime.feedback.capture_audio,
        "dict_learning": cfg.runtime.feedback.dict_learning,
        "retention_days": cfg.runtime.feedback.retention_days,
        "trace_count": trace_count,
        "dict_candidate_count": candidate_count,
        "auto_paste_success_rate": telemetry.auto_paste_success_rate(),
        "telemetry": telemetry
    }))
}

pub(super) fn cmd_feedback_purge<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let feedback_dir = env.paths.feedback_dir();
    let store = FeedbackStore::open(&feedback_dir, env.feedback_key_provider.clone())
        .map_err(|e| e.to_string())?;
    store.purge().map_err(|e| e.to_string())?;
    Ok(json!({
        "status": "purged",
        "crypto_shredded": true,
        "normal_transcripts_untouched": true
    }))
}

pub(super) fn cmd_transcripts_list<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let offset = args
        .get("offset")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);
    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(DEFAULT_PAGE_LIMIT);

    if !env.paths.store_dir.exists() {
        return Ok(json!({
            "total": 0,
            "offset": offset,
            "limit": limit,
            "transcripts": []
        }));
    }
    let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())
        .map_err(|e| e.to_string())?;
    let page = store.list(offset, limit).map_err(|e| e.to_string())?;
    serde_json::to_value(&page).map_err(|e| e.to_string())
}

pub(super) fn cmd_transcripts_get<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    max_window_bytes: usize,
) -> Result<Value, String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let id = args
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| "`id` string is required".to_owned())?;
    validate_transcript_id(id).map_err(|e| e.to_string())?;

    let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())
        .map_err(|e| e.to_string())?;
    let transcript = store
        .load(id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("transcript `{id}` not found"))?;

    let rendered = render_transcript_markdown(&transcript);
    let cap = max_window_bytes.clamp(MIN_TRANSCRIPT_WINDOW_BYTES, MAX_TRANSCRIPT_WINDOW_BYTES);
    let (bounded_markdown, truncated) = truncate_utf8_bytes(rendered.as_str(), cap);
    let (bounded_clean, _) = truncate_utf8_bytes(&transcript.clean_text, cap);

    Ok(json!({
        "id": transcript.record.record_id,
        "mode": transcript.record.mode,
        "title": transcript.title,
        "created_at_unix_ms": transcript.record.created_at_unix_ms,
        "updated_at_unix_ms": transcript.updated_at_unix_ms,
        "segment_count": transcript.record.segments.len(),
        "max_window_bytes": cap,
        "truncated": truncated,
        "clean_text": bounded_clean,
        "markdown": bounded_markdown
    }))
}

pub(super) fn cmd_transcripts_export<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    max_window_bytes: usize,
) -> Result<Value, String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let id = args
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| "`id` string is required".to_owned())?;
    validate_transcript_id(id).map_err(|e| e.to_string())?;

    let format = match args
        .get("format")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("markdown")
        .to_ascii_lowercase()
        .as_str()
    {
        "markdown" | "md" => "markdown",
        "json" => "json",
        other => {
            return Err(format!(
                "invalid export format `{other}` (use markdown|json)"
            ));
        }
    };

    let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())
        .map_err(|e| e.to_string())?;
    let transcript = store
        .load(id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("transcript `{id}` not found"))?;

    let payload = if format == "json" {
        serde_json::to_string_pretty(&transcript).map_err(|e| e.to_string())?
    } else {
        render_transcript_markdown(&transcript).as_str().to_owned()
    };

    if let Some(out_str) = args.get("out_path").and_then(Value::as_str) {
        let dest = Path::new(out_str);
        let parent = dest
            .parent()
            .ok_or_else(|| format!("invalid export path `{out_str}`"))?;
        let filename = dest
            .file_name()
            .ok_or_else(|| format!("export path `{out_str}` must include a filename"))?;
        validate_non_tmp_dir(parent).map_err(|e| e.to_string())?;
        let canonical_dir = ensure_private_dir(parent).map_err(|e| e.to_string())?;
        let written = atomic_write_private(&canonical_dir, Path::new(filename), payload.as_bytes())
            .map_err(|e| e.to_string())?;
        return Ok(json!({
            "status": "exported",
            "id": id,
            "format": format,
            "bytes_written": payload.len(),
            "mode": "0600",
            "path": written.display().to_string()
        }));
    }

    let cap = max_window_bytes.clamp(MIN_TRANSCRIPT_WINDOW_BYTES, MAX_TRANSCRIPT_WINDOW_BYTES);
    let (bounded, truncated) = truncate_utf8_bytes(&payload, cap);
    Ok(json!({
        "status": "exported_inline",
        "id": id,
        "format": format,
        "max_window_bytes": cap,
        "truncated": truncated,
        "content": bounded
    }))
}
