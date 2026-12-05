//! Feature-gated integration tests for `coreml-ane` and `apple-speech-macos26`.

#[cfg(feature = "coreml-ane")]
mod coreml_ane_tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    };

    use owo_asr::{
        ApprovedModelRoot, AsrBackend, AsrError, AsrRequest, AsrResult,
        COREML_COMPUTE_UNITS_CPU_AND_ANE, CoreMlParakeetBackend, CoreMlParakeetConfig,
        CoreMlRuntime, HotwordEntry, HotwordHints, TdtEmittedToken, coreml_sdk_cpu_and_ane_raw,
        decode_tdt_tokens, parse_parakeet_vocab_json,
    };

    /// Per-process counter that keeps every [`TempBundles`] path unique across parallel tests.
    static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    /// Four stub Parakeet `.mlmodelc` dirs (each just a `metadata.json`) under
    /// `CARGO_TARGET_TMPDIR`, laid out like the XPC container's models dir. Removed on drop.
    struct TempBundles {
        /// The `.../Library/Application Support/models` dir holding the bundles.
        root: PathBuf,
    }

    impl TempBundles {
        /// Creates the bundles under `owo-asr-coreml-<label>-<pid>-<n>`. Fails with the
        /// underlying I/O error.
        fn new(label: &str) -> Result<Self, std::io::Error> {
            let id = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
                .join(format!(
                    "owo-asr-coreml-{label}-{}-{id}",
                    std::process::id()
                ))
                .join("Library")
                .join("Application Support")
                .join("models");
            for name in [
                "Preprocessor.mlmodelc",
                "Encoder.mlmodelc",
                "Decoder.mlmodelc",
                "JointDecision.mlmodelc",
            ] {
                let dir = root.join(name);
                fs::create_dir_all(&dir)?;
                fs::write(dir.join("metadata.json"), b"{\"format\":\"mlprogram\"}")?;
            }
            Ok(Self { root })
        }
    }

    impl Drop for TempBundles {
        fn drop(&mut self) {
            if let Some(parent) = self
                .root
                .parent()
                .and_then(Path::parent)
                .and_then(Path::parent)
                && let Err(err) = fs::remove_dir_all(parent)
                && err.kind() != std::io::ErrorKind::NotFound
            {
                eprintln!("owo-asr test: failed to remove {}: {err}", parent.display());
            }
        }
    }

    /// Simulated CoreML runtime that returns canned TDT tokens and fails any overlapping call.
    struct SimCoreMlRuntime {
        /// Raw `MLComputeUnits` value it reports.
        compute_units: i32,
        /// Set while a prediction runs, to catch concurrent access.
        in_flight: Arc<AtomicBool>,
        /// Completed predictions, shared with the test.
        calls: Arc<AtomicUsize>,
        /// Tokens every prediction returns.
        tokens: Vec<TdtEmittedToken>,
    }

    impl CoreMlRuntime for SimCoreMlRuntime {
        fn compute_units_raw(&self) -> i32 {
            self.compute_units
        }

        /// Returns `tokens` and counts the call; fails with `InferenceFailed` if another call is
        /// already in flight.
        fn run_serialized_prediction(
            &mut self,
            _samples_16k: &[f32],
        ) -> AsrResult<Vec<TdtEmittedToken>> {
            let was_busy = self.in_flight.swap(true, Ordering::AcqRel);
            if was_busy {
                return Err(AsrError::InferenceFailed {
                    backend: "sim-coreml",
                    detail: "concurrent CoreML runtime access detected".to_owned(),
                });
            }
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.in_flight.store(false, Ordering::Release);
            Ok(self.tokens.clone())
        }
    }

    #[test]
    fn live_coreml_framework_reports_cpu_and_neural_engine_raw_value_3() {
        assert_eq!(
            coreml_sdk_cpu_and_ane_raw(),
            COREML_COMPUTE_UNITS_CPU_AND_ANE
        );
    }

    #[test]
    fn coreml_backend_validates_bundles_decodes_tdt_and_applies_hotwords()
    -> Result<(), Box<dyn std::error::Error>> {
        let bundles = TempBundles::new("tdt")?;
        let cfg = CoreMlParakeetConfig::new(
            ApprovedModelRoot::XpcContainerLibrary(bundles.root.clone()),
            PathBuf::from("Preprocessor.mlmodelc"),
            PathBuf::from("Encoder.mlmodelc"),
            PathBuf::from("Decoder.mlmodelc"),
            PathBuf::from("JointDecision.mlmodelc"),
            vec![
                "▁hello".to_owned(),
                "▁parakeet".to_owned(),
                "▁engine".to_owned(),
            ],
        );

        let calls = Arc::new(AtomicUsize::new(0));
        let sim = SimCoreMlRuntime {
            compute_units: COREML_COMPUTE_UNITS_CPU_AND_ANE,
            in_flight: Arc::new(AtomicBool::new(false)),
            calls: Arc::clone(&calls),
            tokens: vec![
                TdtEmittedToken {
                    token_id: 0,
                    start_frame: 0,
                    duration_steps: 2,
                    confidence: 0.97,
                },
                TdtEmittedToken {
                    token_id: 1,
                    start_frame: 2,
                    duration_steps: 3,
                    confidence: 0.91,
                },
                TdtEmittedToken {
                    token_id: 2,
                    start_frame: 5,
                    duration_steps: 2,
                    confidence: 0.95,
                },
            ],
        };

        let mut backend = CoreMlParakeetBackend::with_runtime(cfg, Box::new(sim))?;
        // Greedy TDT has no decode-time biasing; hotwords still canonicalize decoded words.
        assert!(!backend.supports_hotwords());
        assert_eq!(backend.backend_name(), "coreml-ane-parakeet-tdt");

        let hotwords = HotwordHints::new(vec![HotwordEntry::new(
            "ParakeetTDT",
            vec!["parakeet".to_owned()],
        )?])?;
        let req = AsrRequest::new(vec![0.1_f32; 16_000], Some(hotwords), None, 0)?;
        let transcript = backend.transcribe_segment(&req)?;

        assert_eq!(transcript.full_text().expose(), "hello ParakeetTDT engine");
        assert_eq!(transcript.total_words(), 3);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[test]
    fn coreml_backend_rejects_wrong_compute_units_and_unsafe_paths()
    -> Result<(), Box<dyn std::error::Error>> {
        let bundles = TempBundles::new("reject")?;
        let cfg = CoreMlParakeetConfig::new(
            ApprovedModelRoot::XpcContainerLibrary(bundles.root.clone()),
            PathBuf::from("Preprocessor.mlmodelc"),
            PathBuf::from("Encoder.mlmodelc"),
            PathBuf::from("Decoder.mlmodelc"),
            PathBuf::from("JointDecision.mlmodelc"),
            vec!["▁ok".to_owned()],
        );

        let bad_runtime = SimCoreMlRuntime {
            compute_units: 0,
            in_flight: Arc::new(AtomicBool::new(false)),
            calls: Arc::new(AtomicUsize::new(0)),
            tokens: Vec::new(),
        };
        let err = CoreMlParakeetBackend::with_runtime(cfg, Box::new(bad_runtime));
        assert!(matches!(err, Err(AsrError::InvalidConfig { .. })));

        let bad_path_cfg = CoreMlParakeetConfig::new(
            ApprovedModelRoot::XpcContainerLibrary(bundles.root.clone()),
            PathBuf::from("../escape.mlmodelc"),
            PathBuf::from("Encoder.mlmodelc"),
            PathBuf::from("Decoder.mlmodelc"),
            PathBuf::from("JointDecision.mlmodelc"),
            vec!["▁ok".to_owned()],
        );
        let good_runtime = SimCoreMlRuntime {
            compute_units: COREML_COMPUTE_UNITS_CPU_AND_ANE,
            in_flight: Arc::new(AtomicBool::new(false)),
            calls: Arc::new(AtomicUsize::new(0)),
            tokens: Vec::new(),
        };
        let err_path = CoreMlParakeetBackend::with_runtime(bad_path_cfg, Box::new(good_runtime));
        assert!(matches!(err_path, Err(AsrError::InvalidModelPath { .. })));
        Ok(())
    }

    #[test]
    fn tdt_word_timing_follows_emitted_start_frames_across_blank_gaps() -> AsrResult<()> {
        let vocab = vec!["▁hi".to_owned(), "▁there".to_owned(), "s".to_owned()];
        // Blanks between tokens advance frames without emitting; timing must use start_frame.
        let tokens = [
            TdtEmittedToken {
                token_id: 0,
                start_frame: 10,
                duration_steps: 2,
                confidence: 0.9,
            },
            TdtEmittedToken {
                token_id: 1,
                start_frame: 30,
                duration_steps: 0,
                confidence: 0.8,
            },
            TdtEmittedToken {
                token_id: 2,
                start_frame: 30,
                duration_steps: 3,
                confidence: 0.7,
            },
            // Blank id (== vocab.len()) is never a word even if a runtime reports it.
            TdtEmittedToken {
                token_id: 3,
                start_frame: 40,
                duration_steps: 1,
                confidence: 0.9,
            },
        ];
        let segments = decode_tdt_tokens(&tokens, &vocab, None, 10_000)?;
        assert_eq!(segments.len(), 1);
        let words = &segments[0].words;
        assert_eq!(segments[0].text.expose(), "hi theres");
        assert_eq!((words[0].start_ms, words[0].end_ms), (800, 960));
        assert_eq!((words[1].start_ms, words[1].end_ms), (2_400, 2_640));
        Ok(())
    }

    #[test]
    fn tdt_lone_word_boundary_piece_starts_the_next_word() -> AsrResult<()> {
        // Parakeet emits a bare `▁` (v2) / ` ` (v3) piece before digits and some subwords.
        let vocab = ["▁at", "▁", "3", "▁no", " ", "ver", "ify"]
            .map(str::to_owned)
            .to_vec();
        let tokens = [0, 1, 2, 3, 4, 5, 6].map(|token_id| TdtEmittedToken {
            token_id,
            start_frame: token_id,
            duration_steps: 1,
            confidence: 0.9,
        });
        let segments = decode_tdt_tokens(&tokens, &vocab, None, 10_000)?;
        assert_eq!(segments[0].text.expose(), "at 3 no verify");
        assert_eq!(segments[0].words.len(), 4);
        Ok(())
    }

    /// Builds a Parakeet vocab JSON object mapping ids `0..entries` to `p<id>`, then `stray`
    /// pieces at the ids after that.
    fn vocab_json(entries: usize, stray: &[&str]) -> String {
        let pieces = (0..entries)
            .map(|i| format!("\"{i}\": \"p{i}\""))
            .chain(
                stray
                    .iter()
                    .enumerate()
                    .map(|(k, piece)| format!("\"{}\" : \"{piece}\"", entries + k)),
            )
            .collect::<Vec<_>>();
        format!("{{{}}}", pieces.join(",\n"))
    }

    #[test]
    fn parakeet_vocab_json_keeps_sentencepiece_ids_and_drops_v2_stray_tail() -> AsrResult<()> {
        // v3: 8192 pieces, blank = 8192.
        assert_eq!(
            parse_parakeet_vocab_json(&vocab_json(8_192, &[]))?.len(),
            8_192
        );
        // v2 FluidAudio JSON: 1024 pieces + 7 stray entries the joint can never emit; blank = 1024.
        let stray = [
            "▁warming",
            "▁global",
            "▁issue",
            "▁stay",
            "▁together",
            "▁bipartisan",
            "▁urge",
        ];
        let v2 = parse_parakeet_vocab_json(&vocab_json(1_024, &stray))?;
        assert_eq!(v2.len(), 1_024);
        assert_eq!(v2[1_023], "p1023");
        Ok(())
    }

    #[test]
    fn parakeet_vocab_json_fails_closed_on_unknown_size_gaps_and_garbage() {
        for bad in [
            vocab_json(1_000, &[]),
            "{\"0\": \"a\", \"2\": \"b\"}".to_owned(),
            "[\"a\"]".to_owned(),
            "{\"x\": \"a\"}".to_owned(),
            "not json".to_owned(),
        ] {
            assert!(
                matches!(
                    parse_parakeet_vocab_json(&bad),
                    Err(AsrError::InvalidConfig { .. })
                ),
                "expected rejection for {bad:.40}"
            );
        }
    }

    /// Real-model smoke test: set `OWO_SPEAK_PARAKEET_TEST_DIR` to an installed
    /// `parakeet-tdt-0.6b-v*.mlmodelc` bundle and `OWO_SPEAK_PARAKEET_TEST_WAV` to a 16 kHz mono
    /// PCM16 WAV with `OWO_SPEAK_PARAKEET_TEST_EXPECT` (lowercase words that must appear).
    #[test]
    fn real_parakeet_bundle_transcribes_when_configured() -> Result<(), Box<dyn std::error::Error>>
    {
        let (Some(dir), Some(wav), Some(expect)) = (
            std::env::var_os("OWO_SPEAK_PARAKEET_TEST_DIR"),
            std::env::var_os("OWO_SPEAK_PARAKEET_TEST_WAV"),
            std::env::var_os("OWO_SPEAK_PARAKEET_TEST_EXPECT"),
        ) else {
            return Ok(());
        };
        let dir = PathBuf::from(dir);
        let vocab_json = fs::read_to_string(dir.join("parakeet_vocab.json"))?;
        let vocab = parse_parakeet_vocab_json(&vocab_json)?;
        let cfg = CoreMlParakeetConfig::new(
            ApprovedModelRoot::SecurityScopedDirectory(dir),
            PathBuf::from("Preprocessor.mlmodelc"),
            PathBuf::from("Encoder.mlmodelc"),
            PathBuf::from("Decoder.mlmodelc"),
            PathBuf::from("JointDecision.mlmodelc"),
            vocab,
        );
        let mut backend = CoreMlParakeetBackend::open(cfg)?;
        let bytes = fs::read(wav)?;
        let data_at = bytes
            .windows(4)
            .position(|w| w == b"data")
            .ok_or("wav has no data chunk")?;
        let pcm = bytes.get(data_at + 8..).ok_or("wav data chunk truncated")?;
        let samples: Vec<f32> = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from(i16::from_le_bytes(*b)) / 32_768.0)
            .collect();
        let transcript = backend.transcribe_segment(&AsrRequest::new(samples, None, None, 0)?)?;
        let text = transcript.full_text().expose().to_lowercase();
        eprintln!(
            "parakeet: `{text}` in {:.1} ms (rtfx {:.1})",
            transcript.metrics.inference_ms, transcript.metrics.rtfx
        );
        for word in expect.to_string_lossy().split_whitespace() {
            assert!(text.contains(word), "missing `{word}` in `{text}`");
        }
        Ok(())
    }
}

#[cfg(feature = "apple-speech-macos26")]
mod apple_speech_tests {
    use std::sync::{Arc, Mutex};

    use owo_asr::{
        AppleSpeechAvailability, AppleSpeechBackend, AppleSpeechConfig, AppleSpeechRuntime,
        AsrBackend, AsrError, AsrRequest, AsrResult, HotwordEntry, HotwordHints,
        MAX_APPLE_CONTEXTUAL_STRINGS,
    };
    use zeroize::Zeroizing;

    /// Simulated Apple Speech runtime that records what it was asked and returns a fixed reply.
    struct SimAppleSpeech {
        /// Availability it reports for every locale.
        availability: AppleSpeechAvailability,
        /// Contextual strings passed on the latest call.
        captured_terms: Arc<Mutex<Vec<String>>>,
        /// `adds_punctuation` from every call, in order.
        captured_adds_punctuation: Arc<Mutex<Vec<bool>>>,
        /// Transcript every call returns.
        reply: String,
    }

    impl AppleSpeechRuntime for SimAppleSpeech {
        fn check_availability(&self, _locale_id: &str) -> AppleSpeechAvailability {
            self.availability
        }

        /// Records `contextual_strings` and `adds_punctuation` (skipped on a poisoned lock),
        /// then returns `reply`.
        fn transcribe_dictation(
            &mut self,
            _locale_id: &str,
            _samples_16k: &[f32],
            contextual_strings: &[String],
            adds_punctuation: bool,
        ) -> AsrResult<Zeroizing<String>> {
            if let Ok(mut guard) = self.captured_terms.lock() {
                *guard = contextual_strings.to_vec();
            }
            if let Ok(mut guard) = self.captured_adds_punctuation.lock() {
                guard.push(adds_punctuation);
            }
            Ok(Zeroizing::new(self.reply.clone()))
        }
    }

    #[test]
    fn apple_speech_fails_closed_on_unsupported_os_and_missing_local_assets() {
        let os_err = AppleSpeechBackend::with_runtime(
            AppleSpeechConfig::default(),
            Box::new(SimAppleSpeech {
                availability: AppleSpeechAvailability::OsUnsupported,
                captured_terms: Arc::new(Mutex::new(Vec::new())),
                captured_adds_punctuation: Arc::new(Mutex::new(Vec::new())),
                reply: String::new(),
            }),
        );
        assert!(matches!(os_err, Err(AsrError::BackendUnavailable { .. })));

        let asset_err = AppleSpeechBackend::with_runtime(
            AppleSpeechConfig::default(),
            Box::new(SimAppleSpeech {
                availability: AppleSpeechAvailability::AssetsMissing,
                captured_terms: Arc::new(Mutex::new(Vec::new())),
                captured_adds_punctuation: Arc::new(Mutex::new(Vec::new())),
                reply: String::new(),
            }),
        );
        assert!(matches!(
            asset_err,
            Err(AsrError::BackendUnavailable { .. })
        ));
    }

    #[test]
    fn apple_speech_caps_contextual_strings_at_100_and_transcribes()
    -> Result<(), Box<dyn std::error::Error>> {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let captured_punct = Arc::new(Mutex::new(Vec::new()));
        let mut backend = AppleSpeechBackend::with_runtime(
            AppleSpeechConfig::default(),
            Box::new(SimAppleSpeech {
                availability: AppleSpeechAvailability::Available,
                captured_terms: Arc::clone(&captured),
                captured_adds_punctuation: Arc::clone(&captured_punct),
                reply: "dictated via macos speech".to_owned(),
            }),
        )?;

        assert!(backend.supports_hotwords());
        assert_eq!(backend.backend_name(), "apple-speech-macos26");

        let mut entries = Vec::new();
        for idx in 0..130 {
            entries.push(HotwordEntry::new(format!("Term{idx}"), Vec::new())?);
        }
        let hotwords = HotwordHints::new(entries)?;
        let req = AsrRequest::new(vec![0.1_f32; 8_000], Some(hotwords.clone()), None, 0)?;
        let transcript = backend.transcribe_segment(&req)?;

        assert_eq!(transcript.full_text().expose(), "dictated via macos speech");
        {
            let terms = captured.lock().map_err(|_| AsrError::WorkerDisconnected)?;
            assert_eq!(terms.len(), MAX_APPLE_CONTEXTUAL_STRINGS);
        }

        // Progressive chunks disable per-chunk auto-punctuation while standalone requests keep it.
        let prog_req = AsrRequest::new(vec![0.1_f32; 8_000], Some(hotwords), None, 0)?
            .with_progressive_chunk(true);
        let _ = backend.transcribe_segment(&prog_req)?;
        let punct_flags = captured_punct
            .lock()
            .map_err(|_| AsrError::WorkerDisconnected)?;
        assert_eq!(*punct_flags, vec![true, false]);
        Ok(())
    }

    #[test]
    fn probe_system_availability_never_panics_and_rejects_bogus_locale() {
        let status = AppleSpeechBackend::probe_system_availability("zz-ZZ");
        assert!(matches!(
            status,
            AppleSpeechAvailability::AssetsMissing | AppleSpeechAvailability::OsUnsupported
        ));
    }

    /// Live smoke test of the real shim: set `OWO_SPEAK_APPLE_SPEECH_LIVE=1` on macOS 26 with
    /// the en-US dictation assets installed. Synthesizes speech with `say`.
    ///
    /// Also asserts Speech logged no `unallocated locales` fault for this process, which it does
    /// when a module's locale was never reserved through `AssetInventory`. Reservations outlive
    /// the process per code-signing identifier, so only a binary re-signed with a fresh
    /// `codesign -i` identifier proves a missing reserve call.
    #[test]
    fn live_apple_speech_transcribes_say_clip_when_enabled()
    -> Result<(), Box<dyn std::error::Error>> {
        if std::env::var_os("OWO_SPEAK_APPLE_SPEECH_LIVE").is_none() {
            return Ok(());
        }
        let wav = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("owo-asr-apple-speech-{}.wav", std::process::id()));
        let status = std::process::Command::new("/usr/bin/say")
            .arg("-o")
            .arg(&wav)
            .args([
                "--data-format=LEI16@16000",
                "The quick brown fox jumps over the lazy dog",
            ])
            .status()?;
        if !status.success() {
            return Err(format!("say failed: {status}").into());
        }
        let bytes = std::fs::read(&wav);
        std::fs::remove_file(&wav)?;
        let bytes = bytes?;
        let data_at = bytes
            .windows(4)
            .position(|w| w == b"data")
            .ok_or("wav has no data chunk")?;
        let pcm = bytes.get(data_at + 8..).ok_or("wav data chunk truncated")?;
        let samples: Vec<f32> = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from(i16::from_le_bytes(*b)) / 32_768.0)
            .collect();

        let mut backend = AppleSpeechBackend::open(AppleSpeechConfig::default())?;
        let transcript = backend.transcribe_segment(&AsrRequest::new(samples, None, None, 0)?)?;
        let text = transcript.full_text().expose().to_lowercase();
        eprintln!("apple-speech: `{text}`");
        for word in ["quick", "fox", "lazy", "dog"] {
            assert!(text.contains(word), "missing `{word}` in `{text}`");
        }

        let predicate = format!(
            "processIdentifier == {} AND eventMessage CONTAINS \"unallocated locales\"",
            std::process::id()
        );
        let log = std::process::Command::new("/usr/bin/log")
            .args(["show", "--last", "5m", "--style", "compact", "--predicate"])
            .arg(&predicate)
            .output()?;
        if !log.status.success() {
            return Err(format!("log show failed: {}", log.status).into());
        }
        let log_text = String::from_utf8_lossy(&log.stdout);
        assert!(
            !log_text.contains("unallocated locales"),
            "Speech warned about an unreserved locale:\n{log_text}"
        );
        Ok(())
    }
}
