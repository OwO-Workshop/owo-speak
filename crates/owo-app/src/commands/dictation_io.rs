use super::*;

/// `owo-speak dictate`: runs one dictation turn through an in-process [`CoreEngine`] with
/// deterministic cleanup and returns the cleaned text.
///
/// `--daemon` only probes the `control.sock` configuration (default-ON per ADR-0003, opt-out via `[meetings] control_socket_enabled = false`) and reports, transcribing nothing. Otherwise
/// the input is a WAV file or fixture ASR text; `env.fixture_asr` is taken if set. The turn is
/// stored encrypted under `record_id` (default `dict-<unix ms>`) unless `no_save`. Fails on a bad
/// id, no input, a WAV decode error, or a core engine error.
pub(super) fn run_dictate<K, C>(
    env: &mut AppEnv<K, C>,
    input_wav: Option<PathBuf>,
    fixture_text: Option<String>,
    record_id: Option<String>,
    no_save: bool,
    daemon: bool,
) -> AppResult<String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let config = load_speak_config(&env.paths.config_path)?;
    if daemon {
        let sock_status = if !config.meetings.control_socket_enabled {
            "disabled in speak.toml (set [meetings] control_socket_enabled = true to enable)"
                .to_owned()
        } else if env.paths.control_socket_path.exists() {
            format!("active at {}", env.paths.control_socket_path.display())
        } else {
            let handle =
                start_opt_in_control_socket(&env.paths, &config, env.key_provider.clone())?;
            let status = if handle.is_some() {
                format!("bound {}", env.paths.control_socket_path.display())
            } else {
                "disabled in speak.toml (set [meetings] control_socket_enabled = true to enable)"
                    .to_owned()
            };
            drop(handle);
            status
        };
        return Ok(format!(
            "owo-speak daemon preflight ready (zero-network core; control.sock: {sock_status})\n"
        ));
    }

    let id = match record_id {
        Some(custom) => {
            validate_transcript_id(&custom)?;
            custom
        }
        None => format!("dict-{}", now_unix_ms()),
    };

    let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())?;
    let pipeline = build_dictation_pipeline_with_config(&env.paths, &env.key_provider, &config)?;
    let asr = env
        .fixture_asr
        .take()
        .unwrap_or_else(|| FixtureAsrBackend::new(Vec::new()));
    let engine = CoreEngine::new(
        asr,
        DeterministicCleanupBackend::new(),
        pipeline,
        store,
        disable_core_dumps().is_ok(),
    );
    let mut transport = InProcessCoreTransport::new(engine);

    let app_context = AppContext {
        bundle_id: "com.apple.Notes".to_owned(),
        app_name: "Notes".to_owned(),
        tone: ToneProfile::Structured,
        selected_text: None,
        surrounding_context: None,
        is_secure_field: false,
    };

    let request = if let Some(wav_path) = input_wav {
        let decoded = read_wav_mono_f32(&wav_path)?;
        CoreRequest::DictatePcm {
            record_id: id,
            sample_rate_hz: decoded.sample_rate_hz,
            pcm_samples: decoded.samples.to_vec(),
            app_context,
            code_symbols: Vec::new(),
            persist: !no_save,
        }
    } else if let Some(raw_text) = fixture_text {
        CoreRequest::DictateText {
            record_id: id,
            raw_asr: raw_text,
            app_context,
            code_symbols: Vec::new(),
            profile_signals: Default::default(),
            cursor_before: None,
            cursor_after: None,
            is_command_mode: false,
            persist: !no_save,
        }
    } else {
        return Err(AppError::CliUsage {
            message: "specify `--input <wav>`, `--fixture <text>`, or `--daemon` (for interactive push-to-talk launch `OwO Speak.app`)"
                .to_owned(),
        });
    };

    match transport.call(&request)? {
        CoreResponse::Dictation(reply) => Ok(format!("{}\n", reply.clean_text)),
        CoreResponse::Error { code, message } => Err(AppError::CliUsage {
            message: format!("core engine error ({code}): {message}"),
        }),
        other => Err(AppError::CliUsage {
            message: format!("unexpected core response: {other:?}"),
        }),
    }
}

/// `owo-speak meeting start`: starts a dual-channel meeting (ch0 = Me, ch1 = Others).
///
/// With `--ch0-wav` or `--ch1-wav` it runs headless: the WAVs feed fixture sources, the session
/// steps 16 times, stops, and its segments are stored encrypted. Without them it only writes the
/// `0600` [`ActiveMeetingMarker`] that `meeting stop` closes. `record_id` defaults to
/// `meeting-<unix ms>`. Fails on a bad id or config, a WAV decode error, or a session or write
/// error.
pub(super) fn run_meeting_start<K, C>(
    env: &mut AppEnv<K, C>,
    per_app_bundle_ids: Vec<String>,
    title: Option<String>,
    record_id: Option<String>,
    ch0_wav: Option<PathBuf>,
    ch1_wav: Option<PathBuf>,
) -> AppResult<String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let id = match record_id {
        Some(custom) => {
            validate_transcript_id(&custom)?;
            custom
        }
        None => format!("meeting-{}", now_unix_ms()),
    };

    let tap_mode = if per_app_bundle_ids.is_empty() {
        TapMode::GlobalExcludeSelf {
            exclude_bundle_ids: Vec::new(),
        }
    } else {
        TapMode::PerApp {
            target_bundle_ids: per_app_bundle_ids.clone(),
            enable_macos26_process_restore: true,
        }
    };

    let mut cfg = MeetingConfig::new(id.clone());
    cfg.tap_mode = tap_mode;
    cfg.title = title.clone();
    cfg.validate()?;

    if ch0_wav.is_some() || ch1_wav.is_some() {
        let (ch0_sr, ch0_samples) = match ch0_wav {
            Some(path) => {
                let d = read_wav_mono_f32(&path)?;
                (d.sample_rate_hz, d.samples.to_vec())
            }
            None => (TARGET_SAMPLE_RATE_HZ, Vec::new()),
        };
        let (ch1_sr, ch1_samples) = match ch1_wav {
            Some(path) => {
                let d = read_wav_mono_f32(&path)?;
                (d.sample_rate_hz, d.samples.to_vec())
            }
            None => (TARGET_SAMPLE_RATE_HZ, Vec::new()),
        };

        let mut ch0_chunks = Vec::new();
        if !ch0_samples.is_empty() {
            ch0_chunks.push(FixtureAudioChunk {
                samples: Zeroizing::new(ch0_samples),
                host_time: 1_000_000_000,
                is_running_output: Some(false),
            });
        }
        let mut ch1_chunks = Vec::new();
        if !ch1_samples.is_empty() {
            ch1_chunks.push(FixtureAudioChunk {
                samples: Zeroizing::new(ch1_samples),
                host_time: 1_500_000_000,
                is_running_output: Some(true),
            });
        }

        let mic = FixtureMicSource::new(ch0_sr, ch0_chunks);
        let tap = FixtureTapSource::new(ch1_sr, ch1_chunks, TransportType::Bluetooth);
        let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())?;
        let asr = env
            .fixture_asr
            .take()
            .unwrap_or_else(|| FixtureAsrBackend::new(Vec::new()));
        let timebase = HostTimeBase::system();
        let mut session = MeetingSession::start(
            cfg,
            mic,
            tap,
            Box::new(EnergySpectralVad::new()),
            Box::new(EnergySpectralVad::new()),
            asr,
            store,
            timebase,
        )?;
        for _ in 0..16 {
            let _ = session.step()?;
        }
        let _ = session.stop()?;
        let stats = session.stats();
        return Ok(format!(
            "Meeting `{id}` completed: {} segments persisted encrypted (zero LLM summaries)\n",
            stats.segments_committed
        ));
    }

    validate_non_tmp_dir(&env.paths.app_support_dir)?;
    let support_dir = ensure_private_dir(&env.paths.app_support_dir)?;
    let marker = ActiveMeetingMarker {
        record_id: id.clone(),
        title,
        started_at_unix_ms: now_unix_ms(),
        per_app_bundle_ids,
    };
    let bytes = serde_json::to_vec_pretty(&marker).map_err(|err| AppError::Config {
        context: "active meeting marker",
        message: err.to_string(),
    })?;
    atomic_write_private(&support_dir, "active-meeting.json", &bytes)?;

    Ok(format!(
        "Meeting `{id}` started (dual-channel Me + Others, encrypted at rest)\n"
    ))
}

/// `owo-speak meeting stop`: closes the live CLI meeting by deleting its [`ActiveMeetingMarker`].
///
/// With `record_id`, it must match the marker's id. Fails when no marker exists, the marker is
/// unreadable or over 64 KiB, the id differs, or the delete fails.
pub(super) fn run_meeting_stop<K, C>(
    env: &AppEnv<K, C>,
    record_id: Option<String>,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let marker_path = env.paths.app_support_dir.join("active-meeting.json");
    if !marker_path.exists() {
        return Err(AppError::CliUsage {
            message: "no active meeting session found".to_owned(),
        });
    }
    let raw = read_bounded_private(
        &env.paths.app_support_dir,
        Path::new("active-meeting.json"),
        64 * 1024,
    )?;
    let marker: ActiveMeetingMarker =
        serde_json::from_slice(&raw).map_err(|err| AppError::Config {
            context: "active meeting marker",
            message: err.to_string(),
        })?;
    if let Some(expected_id) = record_id
        && expected_id != marker.record_id
    {
        return Err(AppError::CliUsage {
            message: format!(
                "active meeting is `{}`, not `{expected_id}`",
                marker.record_id
            ),
        });
    }
    fs::remove_file(&marker_path).map_err(|source| AppError::Io {
        context: "remove active meeting marker",
        source,
    })?;
    Ok(format!("Meeting `{}` stopped.\n", marker.record_id))
}

/// `owo-speak transcripts list`: one tab-separated line per stored transcript in the page
/// (`id`, mode, segment count, title), or a notice when the page is empty.
///
/// Fails when the store cannot open or its index cannot be decrypted.
pub(super) fn run_transcripts_list<K, C>(
    env: &AppEnv<K, C>,
    offset: usize,
    limit: usize,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())?;
    let page = store.list(offset, limit)?;
    if page.transcripts.is_empty() {
        return Ok("No encrypted transcripts stored.\n".to_owned());
    }
    let mut out = String::new();
    for entry in &page.transcripts {
        let title = entry.title.as_deref().unwrap_or("(untitled)");
        out.push_str(&format!(
            "{}\t{:?}\t{} segs\t{}\n",
            entry.id, entry.mode, entry.segment_count, title
        ));
    }
    Ok(out)
}

/// `owo-speak transcripts show`: decrypts transcript `id` and returns it as Markdown.
///
/// Fails on an invalid id, a missing transcript, or a store error.
pub(super) fn run_transcripts_show<K, C>(env: &AppEnv<K, C>, id: &str) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    validate_transcript_id(id)?;
    let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())?;
    let transcript = store
        .load(id)?
        .ok_or_else(|| owo_store::StoreError::TranscriptNotFound { id: id.to_owned() })?;
    let rendered = render_transcript_markdown(&transcript);
    Ok(rendered.as_str().to_owned())
}

/// `owo-speak transcripts copy`: puts transcript `id` on the clipboard as a transient item.
///
/// Copies the cleaned text, or the Markdown rendering when there is none. Fails on an invalid
/// id, a missing transcript, a store error, or a clipboard error.
pub(super) fn run_transcripts_copy<K, C>(env: &AppEnv<K, C>, id: &str) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    validate_transcript_id(id)?;
    let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())?;
    let transcript = store
        .load(id)?
        .ok_or_else(|| owo_store::StoreError::TranscriptNotFound { id: id.to_owned() })?;
    let text = Zeroizing::new(if transcript.clean_text.is_empty() {
        render_transcript_markdown(&transcript).as_str().to_owned()
    } else {
        transcript.clean_text.clone()
    });
    env.clipboard.copy_text(text.as_str())?;
    Ok(format!(
        "Copied transcript `{id}` to clipboard (transient).\n"
    ))
}

/// `owo-speak transcripts export`: renders transcript `id` as Markdown or JSON.
///
/// With no `out_path` the payload is returned for stdout. With one, it is written atomically as
/// a `0600` file in a `0700` parent and a receipt is returned. Fails on an invalid id, a missing
/// transcript, a path with no parent or filename, a parent under a temp dir, or a write error.
pub(super) fn run_transcripts_export<K, C>(
    env: &AppEnv<K, C>,
    id: &str,
    format: ExportFormat,
    out_path: Option<PathBuf>,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    validate_transcript_id(id)?;
    let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())?;
    let transcript = store
        .load(id)?
        .ok_or_else(|| owo_store::StoreError::TranscriptNotFound { id: id.to_owned() })?;

    let payload = render_export_payload(&transcript, format)?;

    match out_path {
        None => Ok(payload.as_str().to_owned()),
        Some(dest_file) => {
            let parent = dest_file.parent().ok_or_else(|| AppError::CliUsage {
                message: format!("invalid export path `{}`", dest_file.display()),
            })?;
            let filename = dest_file.file_name().ok_or_else(|| AppError::CliUsage {
                message: format!(
                    "export path `{}` must include a filename",
                    dest_file.display()
                ),
            })?;
            validate_non_tmp_dir(parent)?;
            let canonical_dir = ensure_private_dir(parent)?;
            let written =
                atomic_write_private(&canonical_dir, Path::new(filename), payload.as_bytes())?;
            Ok(format!("Exported `{id}` to {} (0600)\n", written.display()))
        }
    }
}

/// Renders `transcript` in `format`, in a zeroizing buffer; JSON is pretty-printed with a
/// trailing newline. Fails only if JSON serialization fails.
pub(super) fn render_export_payload(
    transcript: &StoredTranscript,
    format: ExportFormat,
) -> AppResult<Zeroizing<String>> {
    match format {
        ExportFormat::Markdown => Ok(render_transcript_markdown(transcript)),
        ExportFormat::Json => {
            let json =
                serde_json::to_string_pretty(transcript).map_err(|err| AppError::Config {
                    context: "export transcript json",
                    message: err.to_string(),
                })?;
            Ok(Zeroizing::new(format!("{json}\n")))
        }
    }
}

/// `owo-speak snippets list`: one `trigger => expansion` line per snippet in encrypted
/// `snippets.owoe`, or a notice when there are none. Fails when the file cannot be read or decrypted.
pub(super) fn run_snippets_list<K, C>(env: &AppEnv<K, C>) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let snippets = load_snippets(&env.paths.vocab_dir, &env.key_provider)?;
    if snippets.is_empty() {
        return Ok("No snippets configured.\n".to_owned());
    }
    let mut out = String::new();
    for entry in &snippets {
        out.push_str(&format!("{} => {}\n", entry.trigger, entry.payload));
    }
    Ok(out)
}

/// `owo-speak snippets add`: upserts a snippet into encrypted `snippets.owoe` (`0700` dir, `0600` file).
///
/// The trigger is trimmed and matched case-insensitively; a match gets the new expansion.
/// Fails on an invalid entry, a vault dir under a temp dir, more than `MAX_SNIPPET_ENTRIES`
/// snippets, or a read or write error.
pub(super) fn run_snippets_add<K, C>(
    env: &AppEnv<K, C>,
    trigger: &str,
    expansion: &str,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let entry = SnippetEntry {
        trigger: trigger.trim().to_owned(),
        payload: expansion.to_owned(),
    };
    entry.validate()?;

    let mut entries = load_snippets(&env.paths.vocab_dir, &env.key_provider)?;
    if let Some(existing) = entries
        .iter_mut()
        .find(|s| s.trigger.eq_ignore_ascii_case(&entry.trigger))
    {
        existing.payload.clone_from(&entry.payload);
    } else {
        entries.push(entry.clone());
    }

    let path = save_snippets_encrypted(&env.paths.vocab_dir, &env.key_provider, &entries)?;
    Ok(format!(
        "Saved snippet `{}` to {} (0600)\n",
        entry.trigger,
        path.display()
    ))
}

/// Atomically upserts a validated [`DictionaryEntry`] into encrypted `dictionary.owoe`
/// (`0700` dir, `0600` file).
///
/// A term matching an existing one case-insensitively replaces it. Returns the written path.
/// Fails on an invalid entry, a vault dir under a temp dir, more than `MAX_DICTIONARY_ENTRIES`
/// terms, or a read or write error.
pub fn add_dictionary_entry<K: KeyProvider>(
    vocab_dir: &Path,
    key_provider: &K,
    entry: DictionaryEntry,
) -> AppResult<PathBuf> {
    entry.validate()?;
    let mut entries = load_dictionary(vocab_dir, key_provider)?;
    if let Some(existing) = entries
        .iter_mut()
        .find(|e| e.canonical.eq_ignore_ascii_case(&entry.canonical))
    {
        existing.canonical.clone_from(&entry.canonical);
        existing
            .phonetic_aliases
            .clone_from(&entry.phonetic_aliases);
        existing.case_sensitive = entry.case_sensitive;
    } else {
        entries.push(entry);
    }
    let path = save_dictionary_encrypted(vocab_dir, key_provider, &entries)?;
    Ok(path)
}

/// Atomically removes a term (case-insensitive match) from encrypted `dictionary.owoe` (`0600`),
/// returning `true` when an entry was removed.
///
/// Leaves the file untouched when nothing matches. Fails on an empty term, a vault dir under a
/// temp dir, or a read or write error.
pub fn remove_dictionary_entry<K: KeyProvider>(
    vocab_dir: &Path,
    key_provider: &K,
    term: &str,
) -> AppResult<bool> {
    let target = term.trim();
    if target.is_empty() {
        return Err(AppError::CliUsage {
            message: "dictionary term must not be empty".to_owned(),
        });
    }
    let entries = load_dictionary(vocab_dir, key_provider)?;
    let before = entries.len();
    let remaining: Vec<DictionaryEntry> = entries
        .into_iter()
        .filter(|e| !e.canonical.eq_ignore_ascii_case(target))
        .collect();
    if remaining.len() == before {
        return Ok(false);
    }
    let _ = save_dictionary_encrypted(vocab_dir, key_provider, &remaining)?;
    Ok(true)
}

/// `owo-speak dictionary list`: one line per term in encrypted `dictionary.owoe`, with its aliases
/// when it has any, or a notice when there are none. Fails when the file cannot be read or decrypted.
pub(super) fn run_dictionary_list<K, C>(env: &AppEnv<K, C>) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let entries = load_dictionary(&env.paths.vocab_dir, &env.key_provider)?;
    if entries.is_empty() {
        return Ok("No personal dictionary entries configured.\n".to_owned());
    }
    let mut out = String::new();
    for entry in &entries {
        if entry.phonetic_aliases.is_empty() {
            out.push_str(&format!("{}\n", entry.canonical));
        } else {
            out.push_str(&format!(
                "{} (aliases: {})\n",
                entry.canonical,
                entry.phonetic_aliases.join(", ")
            ));
        }
    }
    Ok(out)
}

/// `owo-speak dictionary add`: trims the term and aliases, drops blank aliases, and upserts the
/// entry via [`add_dictionary_entry`]. Fails when the entry is invalid or cannot be saved.
pub(super) fn run_dictionary_add<K, C>(
    env: &AppEnv<K, C>,
    term: &str,
    aliases: Vec<String>,
    case_sensitive: bool,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let cleaned_aliases: Vec<String> = aliases
        .into_iter()
        .map(|a| a.trim().to_owned())
        .filter(|a| !a.is_empty())
        .collect();
    let entry = DictionaryEntry::new(term.trim().to_owned(), cleaned_aliases, case_sensitive)?;
    let path = add_dictionary_entry(&env.paths.vocab_dir, &env.key_provider, entry.clone())?;
    Ok(format!(
        "Saved dictionary term `{}` to {} (0600)\n",
        entry.canonical,
        path.display()
    ))
}

/// `owo-speak dictionary remove`: removes the term via [`remove_dictionary_entry`]; a term that
/// is not there is a notice, not an error.
pub(super) fn run_dictionary_remove<K, C>(env: &AppEnv<K, C>, term: &str) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let removed = remove_dictionary_entry(&env.paths.vocab_dir, &env.key_provider, term)?;
    if removed {
        Ok(format!(
            "Removed dictionary term `{}` from dictionary.owoe (0600)\n",
            term.trim()
        ))
    } else {
        Ok(format!("Dictionary term `{}` not found.\n", term.trim()))
    }
}
