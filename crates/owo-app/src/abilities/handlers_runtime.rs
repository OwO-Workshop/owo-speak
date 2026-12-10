use super::*;

pub(super) fn parse_cleanup_level(raw: &str) -> Result<CleanupLevel, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "verbatim" => Ok(CleanupLevel::Verbatim),
        "light" => Ok(CleanupLevel::Light),
        "medium" => Ok(CleanupLevel::Medium),
        other => Err(format!(
            "invalid cleanup_level `{other}` (use verbatim|light|medium)"
        )),
    }
}

pub(super) fn parse_cleanup_provider(raw: &str) -> Result<CleanupProvider, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(CleanupProvider::Auto),
        "local_qwen3" | "qwen3" | "qwen3-metal" => Ok(CleanupProvider::LocalQwen3),
        "deterministic" => Ok(CleanupProvider::Deterministic),
        other => Err(format!(
            "invalid cleanup_provider `{other}` (use auto|local_qwen3|deterministic)"
        )),
    }
}

pub(super) fn parse_style_preset(raw: &str) -> Result<StylePreset, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "formal" => Ok(StylePreset::Formal),
        "casual" => Ok(StylePreset::Casual),
        "very_casual" | "very-casual" => Ok(StylePreset::VeryCasual),
        "excited" => Ok(StylePreset::Excited),
        other => Err(format!(
            "invalid style preset `{other}` (use formal|casual|very_casual|excited)"
        )),
    }
}

pub(super) fn borrowed_mut_env<K, C>(env: &AppEnv<K, C>) -> AppEnv<K, &C>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    AppEnv {
        paths: env.paths.clone(),
        key_provider: env.key_provider.clone(),
        feedback_key_provider: env.feedback_key_provider.clone(),
        clipboard: &env.clipboard,
        fixture_asr: None,
    }
}

pub(super) fn parse_optional_bool(
    args: &Map<String, Value>,
    key: &str,
) -> Result<Option<bool>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("`{key}` must be a boolean")),
    }
}

pub(super) fn parse_optional_string(
    args: &Map<String, Value>,
    key: &str,
) -> Result<Option<String>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err(format!("`{key}` must not be empty"));
            }
            Ok(Some(trimmed.to_owned()))
        }
        Some(_) => Err(format!("`{key}` must be a string")),
    }
}

pub(super) fn validate_safe_input_path(raw: &str, field: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("`{field}` path must not be empty"));
    }
    if trimmed.bytes().any(|b| b == 0) {
        return Err(format!("`{field}` path must not contain NUL bytes"));
    }
    let path = PathBuf::from(trimmed);
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "`{field}` path must not contain `..` traversal components"
        ));
    }
    Ok(path)
}

pub(super) fn validate_model_id(raw: &str) -> Result<&str, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Err("`id` must be 1..=128 characters".to_owned());
    }
    if trimmed.starts_with('-')
        || trimmed.contains("..")
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(
            "`id` must start with an alphanumeric/dot/underscore and contain only ASCII alphanumeric, '-', '_', or '.' characters".to_owned(),
        );
    }
    Ok(trimmed)
}

pub(super) fn cmd_start_dictation<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    ctx: &DispatchContext<'_>,
    max_window_bytes: usize,
) -> Result<Value, ErrorObject>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let input_wav = parse_optional_string(args, "input_wav")
        .map_err(invalid_params_err)?
        .map(|s| validate_safe_input_path(&s, "input_wav"))
        .transpose()
        .map_err(invalid_params_err)?;
    let fixture_text = parse_optional_string(args, "fixture").map_err(invalid_params_err)?;
    let record_id = parse_optional_string(args, "id").map_err(invalid_params_err)?;
    let no_save = parse_optional_bool(args, "no_save")
        .map_err(invalid_params_err)?
        .unwrap_or(false);
    let command_mode = parse_optional_bool(args, "command_mode")
        .map_err(invalid_params_err)?
        .unwrap_or(false);

    if input_wav.is_some() || fixture_text.is_some() {
        if let Some(id) = &record_id {
            validate_transcript_id(id).map_err(|e| invalid_params_err(e.to_string()))?;
        }
        let output = dispatch_command(
            CliCommand::Dictate {
                input_wav,
                fixture_text,
                record_id: record_id.clone(),
                no_save,
                daemon: false,
            },
            &mut borrowed_mut_env(env),
        )
        .map_err(|e| invalid_params_err(e.to_string()))?;
        let (bounded_out, truncated) = truncate_utf8_bytes(output.trim(), max_window_bytes);
        return Ok(json!({
            "active": false,
            "state": "completed",
            "headless": true,
            "saved": !no_save,
            "record_id": record_id,
            "truncated": truncated,
            "text": bounded_out
        }));
    }

    relay_live_rpc(ServiceRpcRequest::DictationStart { command_mode }, ctx)
}

pub(super) fn cmd_meeting_start<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    ctx: &DispatchContext<'_>,
) -> Result<Value, ErrorObject>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let per_app_bundle_ids: Vec<String> = match args.get("per_app") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => {
            if items.len() > 64 {
                return Err(invalid_params_err(
                    "`per_app` cannot exceed 64 bundle IDs".to_owned(),
                ));
            }
            items
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            invalid_params_err(
                                "`per_app` items must be non-empty bundle ID strings".to_owned(),
                            )
                        })
                })
                .collect::<Result<Vec<_>, _>>()?
        }
        Some(_) => {
            return Err(invalid_params_err(
                "`per_app` must be an array of bundle ID strings".to_owned(),
            ));
        }
    };
    let title = parse_optional_string(args, "title").map_err(invalid_params_err)?;
    let record_id = parse_optional_string(args, "id").map_err(invalid_params_err)?;
    let ch0_wav = parse_optional_string(args, "ch0_wav")
        .map_err(invalid_params_err)?
        .map(|s| validate_safe_input_path(&s, "ch0_wav"))
        .transpose()
        .map_err(invalid_params_err)?;
    let ch1_wav = parse_optional_string(args, "ch1_wav")
        .map_err(invalid_params_err)?
        .map(|s| validate_safe_input_path(&s, "ch1_wav"))
        .transpose()
        .map_err(invalid_params_err)?;

    let has_params = !per_app_bundle_ids.is_empty()
        || title.is_some()
        || record_id.is_some()
        || ch0_wav.is_some()
        || ch1_wav.is_some();

    if has_params {
        let check_id = record_id
            .clone()
            .unwrap_or_else(|| "meeting-validate".to_owned());
        validate_transcript_id(&check_id).map_err(|e| invalid_params_err(e.to_string()))?;
        let mut cfg = MeetingConfig::new(check_id);
        if !per_app_bundle_ids.is_empty() {
            cfg.tap_mode = TapMode::PerApp {
                target_bundle_ids: per_app_bundle_ids.clone(),
                enable_macos26_process_restore: true,
            };
        }
        cfg.title = title.clone();
        cfg.validate()
            .map_err(|e| invalid_params_err(e.to_string()))?;
    }

    if ch0_wav.is_some() || ch1_wav.is_some() {
        let output = dispatch_command(
            CliCommand::MeetingStart {
                per_app_bundle_ids,
                title,
                record_id: record_id.clone(),
                ch0_wav,
                ch1_wav,
            },
            &mut borrowed_mut_env(env),
        )
        .map_err(|e| invalid_params_err(e.to_string()))?;
        return Ok(json!({
            "active": false,
            "elapsed_secs": 0,
            "headless": true,
            "record_id": record_id,
            "message": output.trim()
        }));
    }

    if has_params {
        let output = dispatch_command(
            CliCommand::MeetingStart {
                per_app_bundle_ids: per_app_bundle_ids.clone(),
                title: title.clone(),
                record_id: record_id.clone(),
                ch0_wav: None,
                ch1_wav: None,
            },
            &mut borrowed_mut_env(env),
        )
        .map_err(|e| invalid_params_err(e.to_string()))?;
        return Ok(json!({
            "active": true,
            "elapsed_secs": 0,
            "record_id": record_id,
            "title": title,
            "per_app": per_app_bundle_ids,
            "message": output.trim()
        }));
    }

    relay_live_rpc(ServiceRpcRequest::MeetingStart, ctx)
}

pub(super) fn cmd_transcript_copy<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    ctx: &DispatchContext<'_>,
    require_id: bool,
) -> Result<Value, ErrorObject>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let id = parse_optional_string(args, "id").map_err(invalid_params_err)?;
    if require_id && id.is_none() {
        return Err(invalid_params_err(
            "`id` string is required for speak.transcripts_copy".to_owned(),
        ));
    }
    if let Some(id) = id {
        if !require_id
            && let Some(policy) = ctx.policy
            && policy.mode == PolicyTier::PromptUser
        {
            let mut err = ErrorObject::new(
                ErrorCode::ApprovalRequired,
                "Copying a specific transcript by ID requires approval via speak.transcripts_copy.",
            );
            err.data = Some(json_object(build_approval_required_data(
                "speak.transcripts_copy",
                "owo_speak_transcripts_copy",
                args,
                policy,
            )));
            return Err(err);
        }
        validate_transcript_id(&id).map_err(|e| invalid_params_err(e.to_string()))?;
        let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())
            .map_err(|e| internal_err(e.to_string()))?;
        let transcript = store
            .load(&id)
            .map_err(|e| internal_err(e.to_string()))?
            .ok_or_else(|| invalid_params_err(format!("transcript `{id}` not found")))?;
        let text = Zeroizing::new(if transcript.clean_text.is_empty() {
            render_transcript_markdown(&transcript).as_str().to_owned()
        } else {
            transcript.clean_text.clone()
        });
        env.clipboard
            .copy_text(text.as_str())
            .map_err(|e| internal_err(e.to_string()))?;
        return Ok(json!({
            "copied": true,
            "record_id": id
        }));
    }
    relay_live_rpc(ServiceRpcRequest::TranscriptCopyLast, ctx)
}

pub(super) fn cmd_transcript_flag<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    ctx: &DispatchContext<'_>,
) -> Result<Value, ErrorObject>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let id = parse_optional_string(args, "id").map_err(invalid_params_err)?;
    let note = parse_optional_string(args, "note").map_err(invalid_params_err)?;
    if id.is_none() && note.is_none() && ctx.rpc_handler.is_some() {
        return relay_live_rpc(ServiceRpcRequest::TranscriptFlagLast, ctx);
    }
    cmd_feedback_flag(args, env).map_err(invalid_params_err)
}

pub(super) fn cmd_live_snapshot(
    args: &Map<String, Value>,
    ctx: &DispatchContext<'_>,
    max_window_bytes: usize,
) -> Result<Value, ErrorObject> {
    let after_seq = match args.get("after_seq") {
        None | Some(Value::Null) => 0_u64,
        Some(v) => v.as_u64().ok_or_else(|| {
            invalid_params_err("`after_seq` must be a non-negative integer".to_owned())
        })?,
    };
    let mut snapshot = match ctx.live_snapshot {
        Some(provider) => provider(after_seq).map_err(|e| internal_err(e.to_string()))?,
        None => LiveSnapshotResponse {
            mode: LiveSessionMode::Idle,
            record_id: None,
            latest_seq: 0,
            entries: Vec::new(),
        },
    };
    let cap = max_window_bytes;
    let mut used = 0_usize;
    let mut truncated = false;
    let mut kept = Vec::with_capacity(snapshot.entries.len());
    for mut entry in snapshot.entries.drain(..) {
        let len = entry.text.len();
        if used.saturating_add(len) > cap {
            truncated = true;
            if kept.is_empty() {
                let (head, _) = truncate_utf8_bytes(&entry.text, cap);
                entry.text = head.to_owned();
                kept.push(entry);
            }
            break;
        }
        used = used.saturating_add(len);
        kept.push(entry);
    }
    let effective_latest_seq = if truncated {
        kept.last().map_or(after_seq, |e| e.seq)
    } else {
        snapshot.latest_seq
    };
    Ok(json!({
        "mode": snapshot.mode,
        "record_id": snapshot.record_id,
        "latest_seq": effective_latest_seq,
        "max_window_bytes": cap,
        "truncated": truncated,
        "entries": kept
    }))
}

pub(super) fn cmd_get_latest_dictation<K, C>(
    env: &AppEnv<K, C>,
    max_window_bytes: usize,
) -> Result<Value, String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let cap = max_window_bytes;
    if !env.paths.store_dir.exists() {
        return Ok(json!({
            "found": false,
            "max_window_bytes": cap,
            "dictation": Value::Null
        }));
    }
    let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())
        .map_err(|e| e.to_string())?;
    let mut offset = 0_usize;
    loop {
        let page = store
            .list(offset, MAX_PAGE_LIMIT)
            .map_err(|e| e.to_string())?;
        for summary in &page.transcripts {
            if summary.mode == SessionMode::Dictation
                && let Some(transcript) = store.load(&summary.id).map_err(|e| e.to_string())?
            {
                let rendered = render_transcript_markdown(&transcript);
                let (bounded_markdown, truncated) = truncate_utf8_bytes(rendered.as_str(), cap);
                let (bounded_clean, _) = truncate_utf8_bytes(&transcript.clean_text, cap);
                return Ok(json!({
                    "found": true,
                    "max_window_bytes": cap,
                    "truncated": truncated,
                    "dictation": {
                        "id": transcript.record.record_id,
                        "mode": transcript.record.mode,
                        "title": transcript.title,
                        "created_at_unix_ms": transcript.record.created_at_unix_ms,
                        "updated_at_unix_ms": transcript.updated_at_unix_ms,
                        "segment_count": transcript.record.segments.len(),
                        "clean_text": bounded_clean,
                        "markdown": bounded_markdown
                    }
                }));
            }
        }
        offset = offset.saturating_add(page.transcripts.len());
        if page.transcripts.is_empty() || offset >= page.total {
            return Ok(json!({
                "found": false,
                "max_window_bytes": cap,
                "dictation": Value::Null
            }));
        }
    }
}

pub(super) fn resolve_owo_fetch_bin() -> PathBuf {
    if let Some(explicit) = std::env::var_os("OWO_FETCH_BIN")
        && !explicit.is_empty()
    {
        return PathBuf::from(explicit);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("owo-fetch");
        if sibling.is_file() {
            return sibling;
        }
    }
    PathBuf::from("owo-fetch")
}

pub(super) fn run_owo_fetch_json(args: &[String]) -> Result<Value, String> {
    let bin = resolve_owo_fetch_bin();
    let output = Command::new(&bin)
        .args(args)
        .output()
        .map_err(|err| format!("failed to invoke isolated `{}`: {err}", bin.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        let (bounded, _) = truncate_utf8_bytes(detail, 512);
        return Err(if bounded.is_empty() {
            format!("owo-fetch exited with status {}", output.status)
        } else {
            format!("owo-fetch failed: {bounded}")
        });
    }
    if output.stdout.len() > MAX_FRAME_BYTES {
        return Err(format!(
            "owo-fetch output ({} bytes) exceeds {MAX_FRAME_BYTES}-byte cap",
            output.stdout.len()
        ));
    }
    serde_json::from_slice(&output.stdout)
        .map_err(|err| format!("failed to parse owo-fetch JSON output: {err}"))
}

pub(super) fn resolve_models_dest<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<PathBuf, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    match parse_optional_string(args, "dest")? {
        Some(raw) => {
            let p = validate_safe_input_path(&raw, "dest")?;
            validate_non_tmp_dir(&p).map_err(|e| e.to_string())?;
            Ok(p)
        }
        None => Ok(env.paths.models_dir.clone()),
    }
}

pub(super) fn cmd_models_list() -> Result<Value, String> {
    run_owo_fetch_json(&["--list".to_owned(), "--json".to_owned()])
}

pub(super) fn cmd_models_verify<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let dir = match parse_optional_string(args, "dir")? {
        Some(raw) => validate_safe_input_path(&raw, "dir")?,
        None => env.paths.models_dir.clone(),
    };
    run_owo_fetch_json(&[
        "--verify".to_owned(),
        dir.display().to_string(),
        "--json".to_owned(),
    ])
}

pub(super) fn cmd_models_download<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let id_raw = parse_optional_string(args, "id")?
        .ok_or_else(|| "`id` string is required for speak.models_download".to_owned())?;
    let id = validate_model_id(&id_raw)?;
    let dest = resolve_models_dest(args, env)?;
    run_owo_fetch_json(&[
        "--download".to_owned(),
        id.to_owned(),
        "--dest".to_owned(),
        dest.display().to_string(),
        "--json".to_owned(),
    ])
}

pub(super) fn cmd_models_import<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let src_raw = parse_optional_string(args, "source_path")?
        .ok_or_else(|| "`source_path` string is required for speak.models_import".to_owned())?;
    let src = validate_safe_input_path(&src_raw, "source_path")?;
    let id_raw = parse_optional_string(args, "id")?
        .ok_or_else(|| "`id` string is required for speak.models_import".to_owned())?;
    let id = validate_model_id(&id_raw)?;
    let dest = resolve_models_dest(args, env)?;
    let allow_unpinned = parse_optional_bool(args, "allow_unpinned")?.unwrap_or(false);
    let mut cli_args = vec![
        "--import".to_owned(),
        src.display().to_string(),
        "--id".to_owned(),
        id.to_owned(),
        "--dest".to_owned(),
        dest.display().to_string(),
        "--json".to_owned(),
    ];
    if allow_unpinned {
        cli_args.push("--allow-unpinned".to_owned());
    }
    run_owo_fetch_json(&cli_args)
}

pub(super) fn bounded_feedback_json(
    out: &str,
    field: &str,
    raw: bool,
    cap: usize,
    id: Option<&str>,
) -> Result<Value, String> {
    let mut map = Map::new();
    if let Some(id_val) = id {
        map.insert("id".to_owned(), json!(id_val));
    }
    map.insert("redacted".to_owned(), json!(!raw));
    map.insert("max_window_bytes".to_owned(), json!(cap));
    if out.len() <= cap {
        let parsed: Value = serde_json::from_str(out).map_err(|e| e.to_string())?;
        map.insert("truncated".to_owned(), json!(false));
        map.insert(field.to_owned(), parsed);
    } else {
        let (bounded, _) = truncate_utf8_bytes(out, cap);
        map.insert("truncated".to_owned(), json!(true));
        map.insert("content".to_owned(), json!(bounded));
    }
    Ok(Value::Object(map))
}

pub(super) fn cmd_feedback_list<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let limit = match args.get("limit") {
        None | Some(Value::Null) => 50_usize,
        Some(v) => {
            let raw = v
                .as_u64()
                .ok_or_else(|| "`limit` must be an integer".to_owned())?;
            let n = usize::try_from(raw).map_err(|_| "`limit` out of range".to_owned())?;
            if !(1..=500).contains(&n) {
                return Err("`limit` must be in 1..=500".to_owned());
            }
            n
        }
    };
    let flagged_only = parse_optional_bool(args, "flagged_only")?.unwrap_or(false);
    let edited_only = parse_optional_bool(args, "edited_only")?.unwrap_or(false);
    let with_audio_only = parse_optional_bool(args, "with_audio_only")?.unwrap_or(false);
    let out = dispatch_feedback_command(
        FeedbackCommand::List {
            limit,
            flagged_only,
            edited_only,
            with_audio_only,
            json: true,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    let traces: Value = serde_json::from_str(&out).map_err(|e| e.to_string())?;
    let count = traces.as_array().map_or(0, Vec::len);
    Ok(json!({
        "count": count,
        "traces": traces
    }))
}

pub(super) fn cmd_feedback_show<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    max_window_bytes: usize,
) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let id =
        parse_optional_string(args, "id")?.ok_or_else(|| "`id` string is required".to_owned())?;
    validate_transcript_id(&id).map_err(|e| e.to_string())?;
    let raw = parse_optional_bool(args, "raw")?.unwrap_or(false);
    let out = dispatch_feedback_command(
        FeedbackCommand::Show {
            id: id.clone(),
            raw,
            json: true,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    bounded_feedback_json(&out, "trace", raw, max_window_bytes, Some(&id))
}

pub(super) fn cmd_feedback_flag<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let id = parse_optional_string(args, "id")?;
    if let Some(ref id_str) = id {
        validate_transcript_id(id_str).map_err(|e| e.to_string())?;
    }
    let note = parse_optional_string(args, "note")?;
    let out = dispatch_feedback_command(
        FeedbackCommand::Flag {
            id: id.clone(),
            note,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    Ok(json!({
        "flagged": true,
        "trace_id": id,
        "message": out.trim()
    }))
}

pub(super) fn cmd_feedback_label<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let id =
        parse_optional_string(args, "id")?.ok_or_else(|| "`id` string is required".to_owned())?;
    validate_transcript_id(&id).map_err(|e| e.to_string())?;
    let gold = parse_optional_string(args, "gold")?;
    let note = parse_optional_string(args, "note")?;
    let tags: Vec<String> = match args.get("tags") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => {
            if items.len() > 32 {
                return Err("`tags` cannot exceed 32 items".to_owned());
            }
            items
                .iter()
                .map(|v| {
                    let s = v
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| "`tags` items must be non-empty strings".to_owned())?;
                    if s.chars().count() > 64 {
                        return Err("`tags` items cannot exceed 64 characters".to_owned());
                    }
                    Ok(s.to_owned())
                })
                .collect::<Result<Vec<_>, String>>()?
        }
        Some(_) => return Err("`tags` must be an array of strings".to_owned()),
    };
    let out = dispatch_feedback_command(
        FeedbackCommand::Label {
            id: id.clone(),
            gold,
            tags,
            note,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    Ok(json!({
        "status": "labeled",
        "id": id,
        "message": out.trim()
    }))
}

pub(super) fn cmd_feedback_review<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    max_window_bytes: usize,
) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let since = parse_optional_string(args, "since")?.unwrap_or_else(|| "7d".to_owned());
    let raw = parse_optional_bool(args, "raw")?.unwrap_or(false);
    let out = dispatch_feedback_command(
        FeedbackCommand::Review {
            since,
            raw,
            json: true,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    bounded_feedback_json(&out, "review", raw, max_window_bytes, None)
}

pub(super) fn cmd_feedback_clusters<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    max_window_bytes: usize,
) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let since = parse_optional_string(args, "since")?;
    let raw = parse_optional_bool(args, "raw")?.unwrap_or(false);
    let out = dispatch_feedback_command(
        FeedbackCommand::Clusters {
            since,
            raw,
            json: true,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    bounded_feedback_json(&out, "clusters", raw, max_window_bytes, None)
}

pub(super) fn cmd_feedback_export<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    max_window_bytes: usize,
) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let format_str =
        parse_optional_string(args, "format")?.unwrap_or_else(|| "eval-jsonl".to_owned());
    let format = match format_str.to_ascii_lowercase().as_str() {
        "eval-jsonl" => FeedbackExportFormat::EvalJsonl,
        "traces-jsonl" => FeedbackExportFormat::TracesJsonl,
        other => {
            return Err(format!(
                "invalid feedback export format `{other}` (use eval-jsonl|traces-jsonl)"
            ));
        }
    };
    let since = parse_optional_string(args, "since")?;
    let raw = parse_optional_bool(args, "raw")?.unwrap_or(false);
    let out_path = parse_optional_string(args, "out_path")?
        .map(|s| validate_safe_input_path(&s, "out_path"))
        .transpose()?;
    let out = dispatch_feedback_command(
        FeedbackCommand::Export {
            format,
            since,
            out_path: out_path.clone(),
            raw,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    if let Some(dest) = out_path {
        return Ok(json!({
            "status": "exported",
            "format": format_str,
            "path": dest.display().to_string(),
            "message": out.trim()
        }));
    }
    let (bounded, truncated) = truncate_utf8_bytes(&out, max_window_bytes);
    Ok(json!({
        "status": "exported_inline",
        "format": format_str,
        "redacted": !raw,
        "max_window_bytes": max_window_bytes,
        "truncated": truncated,
        "content": bounded
    }))
}

pub(super) fn cmd_feedback_promote<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    max_window_bytes: usize,
) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let id =
        parse_optional_string(args, "id")?.ok_or_else(|| "`id` string is required".to_owned())?;
    validate_transcript_id(&id).map_err(|e| e.to_string())?;
    let sanitize = parse_optional_bool(args, "sanitize")?.unwrap_or(true);
    let out_path = parse_optional_string(args, "out_path")?
        .map(|s| validate_safe_input_path(&s, "out_path"))
        .transpose()?;
    let category = parse_optional_string(args, "category")?;
    let out = dispatch_feedback_command(
        FeedbackCommand::Promote {
            id: id.clone(),
            sanitize,
            out_path: out_path.clone(),
            category,
            json: true,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    if out_path.is_none() && out.len() > max_window_bytes {
        let (bounded, _) = truncate_utf8_bytes(&out, max_window_bytes);
        return Ok(json!({
            "status": "promoted",
            "id": id,
            "max_window_bytes": max_window_bytes,
            "truncated": true,
            "content": bounded
        }));
    }
    if let Ok(parsed) = serde_json::from_str::<Value>(&out) {
        return Ok(json!({
            "status": "promoted",
            "id": id,
            "truncated": false,
            "case": parsed
        }));
    }
    Ok(json!({
        "status": "promoted",
        "id": id,
        "message": out.trim()
    }))
}

pub(super) fn cmd_feedback_prune<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let out = dispatch_feedback_command(
        FeedbackCommand::Prune { json: true },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    serde_json::from_str(&out).map_err(|e| e.to_string())
}

pub(super) fn cmd_dict_suggestions_list<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let out = dispatch_feedback_command(
        FeedbackCommand::DictSuggestions(DictSuggestionsCommand::List { json: true }),
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    let suggestions: Value = serde_json::from_str(&out).map_err(|e| e.to_string())?;
    let count = suggestions.as_array().map_or(0, Vec::len);
    Ok(json!({
        "count": count,
        "suggestions": suggestions
    }))
}

pub(super) fn cmd_dict_suggestions_decision<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    approve: bool,
) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let term = parse_optional_string(args, "term")?
        .ok_or_else(|| "`term` string is required".to_owned())?;
    let sub = if approve {
        DictSuggestionsCommand::Approve { term: term.clone() }
    } else {
        DictSuggestionsCommand::Reject { term: term.clone() }
    };
    let out = dispatch_feedback_command(
        FeedbackCommand::DictSuggestions(sub),
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    Ok(json!({
        "status": if approve { "approved" } else { "rejected" },
        "term": term,
        "message": out.trim()
    }))
}

pub(super) fn cmd_eval<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    ctx: &DispatchContext<'_>,
) -> Result<Value, ErrorObject>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let suite_str = parse_optional_string(args, "suite")
        .map_err(invalid_params_err)?
        .unwrap_or_else(|| "all".to_owned());
    let suite = match suite_str.to_ascii_lowercase().as_str() {
        "all" => EvalSuiteFilter::All,
        "s1" => EvalSuiteFilter::S1,
        "s2" => EvalSuiteFilter::S2,
        "s3" => EvalSuiteFilter::S3,
        "wispr" => EvalSuiteFilter::Wispr,
        "dogfood" => EvalSuiteFilter::Dogfood,
        "dogfood-audio" => EvalSuiteFilter::DogfoodAudio,
        other => {
            return Err(invalid_params_err(format!(
                "invalid eval suite `{other}` (use all|s1|s2|s3|wispr|dogfood|dogfood-audio)"
            )));
        }
    };
    let backend_str = parse_optional_string(args, "backend")
        .map_err(invalid_params_err)?
        .unwrap_or_else(|| "deterministic".to_owned());
    let backend = match backend_str.to_ascii_lowercase().as_str() {
        "auto" => EvalBackendChoice::Auto,
        "qwen3" => EvalBackendChoice::Qwen3,
        "deterministic" => EvalBackendChoice::Deterministic,
        other => {
            return Err(invalid_params_err(format!(
                "invalid eval backend `{other}` (use auto|qwen3|deterministic)"
            )));
        }
    };
    let dataset = parse_optional_string(args, "dataset")
        .map_err(invalid_params_err)?
        .map(|s| validate_safe_input_path(&s, "dataset"))
        .transpose()
        .map_err(invalid_params_err)?;
    let baseline = parse_optional_string(args, "baseline")
        .map_err(invalid_params_err)?
        .map(|s| validate_safe_input_path(&s, "baseline"))
        .transpose()
        .map_err(invalid_params_err)?;
    let compare_last = parse_optional_bool(args, "compare_last")
        .map_err(invalid_params_err)?
        .unwrap_or(false);
    let record_history = parse_optional_bool(args, "record_history")
        .map_err(invalid_params_err)?
        .unwrap_or(false);

    if record_history && ctx.policy.is_some_and(|p| p.mode == PolicyTier::ReadOnly) {
        return Err(ErrorObject::new(
            ErrorCode::PolicyDenied,
            "services.speak.mode is read-only; record_history writes to eval_history.enc are denied",
        ));
    }

    let out = run_eval_in_env(
        &mut borrowed_mut_env(env),
        suite,
        dataset.as_deref(),
        backend,
        baseline.as_deref(),
        compare_last,
        record_history,
        true,
    )
    .map_err(|e| invalid_params_err(e.to_string()))?;
    serde_json::from_str(&out).map_err(|e| internal_err(e.to_string()))
}

pub(super) fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> (&str, bool) {
    if s.len() <= max_bytes {
        return (s, false);
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (&s[..end], true)
}
