//! TDD tests for `owo-store` encrypted Transcript Store, zero-plaintext invariant,
//! tamper/AAD-swap detection, explicit `export_markdown`, and filesystem security.

use std::fs::{self, Permissions};
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use owo_core::{
    InMemoryKeyProvider, KeyProvider, OwoError, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE, SessionMode,
    SpeakerLabel, ToneProfile, TranscriptRecord, TranscriptSegment,
};
use owo_store::{
    INDEX_FILENAME, INDEX_SCHEMA_VERSION, StoreError, StoreIndex, StoredTranscript,
    TranscriptAppContext, TranscriptStore, default_app_support_dir, default_config_dir,
    default_control_socket_path, default_transcript_store_dir, default_vault_dir,
    validate_transcript_id,
};

/// Per-process counter that keeps every [`TestDir`] path unique across parallel tests.
static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Fresh isolated test directory under Cargo's target tmpdir (never `/tmp`).
struct TestDir {
    /// The `0700` directory; removed on drop.
    path: PathBuf,
}

impl TestDir {
    /// Creates a fresh `0700` directory `owo-st-<label>-<pid>-<n>` under `CARGO_TARGET_TMPDIR`,
    /// replacing any leftover from an earlier run. Fails with the underlying I/O error.
    fn new(label: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        fs::create_dir_all(&base)?;
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = base.join(format!("owo-st-{label}-{pid}-{id}"));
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
        if let Err(err) = fs::set_permissions(&self.path, Permissions::from_mode(0o700))
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "owo-store test: failed to restore permissions on {}: {err}",
                self.path.display()
            );
        }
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

/// Builds meeting transcript `id` in a Zoom context, titled `title`, with three segments:
/// `me_text` (Me at 1.2 s), `others_text` (Others at 5.0 s), and a fixed Speaker 2 line at
/// 65.4 s. Fails if `StoredTranscript::new` rejects the record.
fn sample_meeting_transcript(
    id: &str,
    created_ms: u64,
    updated_ms: u64,
    title: &str,
    me_text: &str,
    others_text: &str,
) -> Result<StoredTranscript, StoreError> {
    let record = TranscriptRecord {
        record_id: id.to_owned(),
        mode: SessionMode::Meeting,
        created_at_unix_ms: created_ms,
        host_time_ns: 1_000_000,
        segments: vec![
            TranscriptSegment {
                speaker: SpeakerLabel::Me,
                start_ms: 1_200,
                end_ms: 4_500,
                host_time_ns: 1_200_000_000,
                text: me_text.to_owned(),
            },
            TranscriptSegment {
                speaker: SpeakerLabel::Others,
                start_ms: 5_000,
                end_ms: 9_300,
                host_time_ns: 5_000_000_000,
                text: others_text.to_owned(),
            },
            TranscriptSegment {
                speaker: SpeakerLabel::Speaker(2),
                start_ms: 65_400,
                end_ms: 70_000,
                host_time_ns: 65_400_000_000,
                text: "Confirmed next milestone.".to_owned(),
            },
        ],
    };
    let clean_text = format!("{me_text} {others_text} Confirmed next milestone.");
    StoredTranscript::new(
        record,
        updated_ms,
        Some(title.to_owned()),
        Some(TranscriptAppContext {
            bundle_id: "us.zoom.xos".to_owned(),
            app_name: "Zoom".to_owned(),
            tone: ToneProfile::Professional,
        }),
        clean_text,
    )
}

/// Whether `needle` occurs in `haystack`; an empty `needle` never matches.
fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn zero_plaintext_on_disk_and_permissions_enforced() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = TestDir::new("zero-pt")?;
    let store_dir = fixture.path().join("transcripts");
    let store = TranscriptStore::open(&store_dir, InMemoryKeyProvider::new())?;

    let title_sentinel = "SENTINEL_TITLE_QUARTZ_9812";
    let me_sentinel = "SENTINEL_ME_UTTERANCE_OBSIDIAN_4421";
    let others_sentinel = "SENTINEL_OTHERS_UTTERANCE_VELVET_7739";

    let t1 = sample_meeting_transcript(
        "meeting-2026-01",
        1_700_000_000_000,
        1_700_000_005_000,
        title_sentinel,
        me_sentinel,
        others_sentinel,
    )?;
    store.save(&t1)?;

    let dir_mode = fs::symlink_metadata(store.root_dir())?.permissions().mode() & 0o777;
    assert_eq!(dir_mode, PRIVATE_DIR_MODE);

    let mut filenames = Vec::new();
    for entry in fs::read_dir(store.root_dir())? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let meta = fs::symlink_metadata(entry.path())?;
        assert!(meta.is_file(), "unexpected non-file entry `{name}`");
        let file_mode = meta.permissions().mode() & 0o777;
        assert_eq!(file_mode, PRIVATE_FILE_MODE, "file `{name}` must be 0600");

        let raw = fs::read(entry.path())?;
        assert!(
            !contains_subslice(&raw, title_sentinel.as_bytes()),
            "title sentinel leaked in `{name}`"
        );
        assert!(
            !contains_subslice(&raw, me_sentinel.as_bytes()),
            "Me utterance sentinel leaked in `{name}`"
        );
        assert!(
            !contains_subslice(&raw, others_sentinel.as_bytes()),
            "Others utterance sentinel leaked in `{name}`"
        );
        filenames.push(name);
    }
    filenames.sort();
    assert_eq!(
        filenames,
        vec![INDEX_FILENAME.to_owned(), "meeting-2026-01.owoe".to_owned()],
        "store must contain ONLY encrypted .owoe and index.enc files (no .md or index.json)"
    );

    let loaded = store.load("meeting-2026-01")?;
    assert_eq!(loaded, Some(t1.clone()));
    let debug_str = format!("{loaded:?}");
    assert!(!debug_str.contains(title_sentinel));
    assert!(!debug_str.contains(me_sentinel));
    assert!(!debug_str.contains(others_sentinel));
    assert!(debug_str.contains("[REDACTED]"));

    Ok(())
}

#[test]
fn save_update_list_pagination_and_delete_round_trip() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = TestDir::new("crud")?;
    let store_dir = fixture.path().join("transcripts");
    let store = TranscriptStore::open(&store_dir, InMemoryKeyProvider::new())?;

    assert_eq!(store.transcript_count()?, 0);
    let empty_page = store.list(0, 10)?;
    assert_eq!(empty_page.total, 0);
    assert!(empty_page.transcripts.is_empty());
    assert_eq!(store.load("nonexistent-id")?, None);

    let t1 = sample_meeting_transcript("rec-a", 1000, 1000, "Alpha", "a1", "a2")?;
    let t2 = sample_meeting_transcript("rec-b", 2000, 3000, "Beta", "b1", "b2")?;
    let t3 = sample_meeting_transcript("rec-c", 2500, 2500, "Gamma", "c1", "c2")?;
    store.save(&t1)?;
    store.save(&t2)?;
    store.save(&t3)?;

    assert_eq!(store.transcript_count()?, 3);
    // Sorted by `updated_at`, not `created_at`: rec-b (3000), rec-c (2500), rec-a (1000).
    let page1 = store.list(0, 2)?;
    assert_eq!(page1.total, 3);
    assert_eq!(page1.offset, 0);
    assert_eq!(page1.limit, 2);
    let ids: Vec<&str> = page1.transcripts.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, vec!["rec-b", "rec-c"]);

    let page2 = store.list(2, 2)?;
    assert_eq!(page2.total, 3);
    assert_eq!(page2.transcripts.len(), 1);
    assert_eq!(page2.transcripts[0].id, "rec-a");

    let t1_updated = sample_meeting_transcript("rec-a", 1000, 9000, "Alpha v2", "u1", "u2")?;
    store.save(&t1_updated)?;
    let all = store.list(0, 10)?;
    assert_eq!(all.total, 3);
    assert_eq!(all.transcripts[0].id, "rec-a");
    assert_eq!(all.transcripts[0].title.as_deref(), Some("Alpha v2"));

    assert!(store.delete("rec-c")?);
    assert!(!store.delete("rec-c")?);
    assert_eq!(store.transcript_count()?, 2);
    assert_eq!(store.load("rec-c")?, None);
    assert!(!store.root_dir().join("rec-c.owoe").exists());

    assert!(matches!(
        store.list(0, 0),
        Err(StoreError::InvalidPagination { .. })
    ));
    assert!(matches!(
        store.list(0, 101),
        Err(StoreError::InvalidPagination { .. })
    ));

    Ok(())
}

#[test]
fn tamper_truncation_wrong_key_and_aad_swap_fail_closed() -> Result<(), Box<dyn std::error::Error>>
{
    let fixture = TestDir::new("tamper")?;
    let store_dir = fixture.path().join("transcripts");
    let store = TranscriptStore::open(&store_dir, InMemoryKeyProvider::new())?;

    let t_a = sample_meeting_transcript("alpha-id", 1000, 1000, "A", "hello a", "reply a")?;
    let t_b = sample_meeting_transcript("beta-id", 2000, 2000, "B", "hello b", "reply b")?;
    store.save(&t_a)?;
    store.save(&t_b)?;

    let path_a = store.root_dir().join("alpha-id.owoe");
    let path_b = store.root_dir().join("beta-id.owoe");
    let orig_a = fs::read(&path_a)?;
    let orig_b = fs::read(&path_b)?;

    fs::write(&path_b, &orig_a)?;
    fs::set_permissions(&path_b, Permissions::from_mode(PRIVATE_FILE_MODE))?;
    assert!(matches!(
        store.load("beta-id"),
        Err(StoreError::Core(OwoError::DecryptionFailed))
    ));
    fs::write(&path_b, &orig_b)?;
    fs::set_permissions(&path_b, Permissions::from_mode(PRIVATE_FILE_MODE))?;

    let mut flipped_ct = orig_a.clone();
    flipped_ct[20] ^= 0x01;
    fs::write(&path_a, &flipped_ct)?;
    fs::set_permissions(&path_a, Permissions::from_mode(PRIVATE_FILE_MODE))?;
    assert!(matches!(
        store.load("alpha-id"),
        Err(StoreError::Core(OwoError::DecryptionFailed))
    ));

    let mut flipped_tag = orig_a.clone();
    if let Some(last) = flipped_tag.last_mut() {
        *last ^= 0x80;
    }
    fs::write(&path_a, &flipped_tag)?;
    fs::set_permissions(&path_a, Permissions::from_mode(PRIVATE_FILE_MODE))?;
    assert!(matches!(
        store.load("alpha-id"),
        Err(StoreError::Core(OwoError::DecryptionFailed))
    ));

    fs::write(&path_a, &orig_a[..10])?;
    fs::set_permissions(&path_a, Permissions::from_mode(PRIVATE_FILE_MODE))?;
    assert!(matches!(
        store.load("alpha-id"),
        Err(StoreError::Core(OwoError::InvalidEnvelope { .. }))
    ));

    fs::write(&path_a, &orig_a)?;
    fs::set_permissions(&path_a, Permissions::from_mode(PRIVATE_FILE_MODE))?;

    let empty_kp = InMemoryKeyProvider::new();
    let store_missing_key = TranscriptStore::open(&store_dir, empty_kp)?;
    assert!(matches!(
        store_missing_key.load("alpha-id"),
        Err(StoreError::MissingMasterKey)
    ));
    assert!(matches!(
        store_missing_key.list(0, 10),
        Err(StoreError::MissingMasterKey)
    ));

    let wrong_kp = InMemoryKeyProvider::new();
    let _ = wrong_kp.get_or_create_key()?;
    let store_wrong_key = TranscriptStore::open(&store_dir, wrong_kp)?;
    assert!(matches!(
        store_wrong_key.load("alpha-id"),
        Err(StoreError::Core(OwoError::DecryptionFailed))
    ));
    assert!(matches!(
        store_wrong_key.list(0, 10),
        Err(StoreError::Core(OwoError::DecryptionFailed))
    ));

    let index_path = store.root_dir().join(INDEX_FILENAME);
    let mut index_bytes = fs::read(&index_path)?;
    if let Some(last) = index_bytes.last_mut() {
        *last ^= 0xFF;
    }
    fs::write(&index_path, &index_bytes)?;
    fs::set_permissions(&index_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
    assert!(matches!(
        store.list(0, 10),
        Err(StoreError::Core(OwoError::DecryptionFailed))
    ));

    Ok(())
}

#[test]
fn explicit_export_markdown_writes_0600_and_formats_speakers()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = TestDir::new("export")?;
    let store_dir = fixture.path().join("transcripts");
    let export_dir = fixture.path().join("exports");
    let store = TranscriptStore::open(&store_dir, InMemoryKeyProvider::new())?;

    let transcript = sample_meeting_transcript(
        "standup-01",
        1_700_000_000_000,
        1_700_000_010_000,
        "Weekly Sync",
        "Let us ship SPEAK-03 today.",
        "Sounds good, encryption looks solid.",
    )?;
    store.save(&transcript)?;

    assert!(!export_dir.exists());
    for entry in fs::read_dir(store.root_dir())? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        assert!(!name.ends_with(".md"));
    }

    let exported_path = store.export_markdown("standup-01", &export_dir, "standup-01.md")?;
    let meta = fs::symlink_metadata(&exported_path)?;
    assert_eq!(meta.permissions().mode() & 0o777, PRIVATE_FILE_MODE);
    assert_eq!(
        fs::symlink_metadata(&export_dir)?.permissions().mode() & 0o777,
        PRIVATE_DIR_MODE
    );

    let md = fs::read_to_string(&exported_path)?;
    assert!(md.contains("# Weekly Sync"));
    assert!(md.contains("[00:01.2] Me: Let us ship SPEAK-03 today."));
    assert!(md.contains("[00:05.0] Others: Sounds good, encryption looks solid."));
    assert!(md.contains("[01:05.4] Speaker 2: Confirmed next milestone."));

    let nonexistent_dest = fixture.path().join("should-not-be-created");
    assert!(matches!(
        store.export_markdown("missing-id", &nonexistent_dest, "out.md"),
        Err(StoreError::TranscriptNotFound { .. })
    ));
    assert!(!nonexistent_dest.exists());

    assert!(matches!(
        store.export_markdown("standup-01", &export_dir, "../escape.md"),
        Err(StoreError::Core(OwoError::UnsafePath { .. }))
    ));
    assert!(matches!(
        store.export_markdown("standup-01", Path::new("/tmp/owo-export-test"), "out.md"),
        Err(StoreError::Core(OwoError::UnsafePath { .. }))
    ));

    Ok(())
}

#[test]
fn security_rejects_traversal_reserved_ids_symlinks_tmp_and_insecure_perms()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = TestDir::new("sec")?;

    for bad_id in [
        "",
        "..",
        "../evil",
        "a/b",
        "a\\b",
        ".hidden",
        "bad\0id",
        "bad\nid",
        "index",
        "INDEX",
        "index.enc",
    ] {
        assert!(
            matches!(
                validate_transcript_id(bad_id),
                Err(StoreError::InvalidTranscriptId { .. })
            ),
            "expected invalid transcript id rejection for `{bad_id:?}`"
        );
    }

    assert!(matches!(
        TranscriptStore::open(Path::new("/tmp/owo-store-bad"), InMemoryKeyProvider::new()),
        Err(StoreError::Core(OwoError::UnsafePath { .. }))
    ));
    assert!(matches!(
        TranscriptStore::open(
            Path::new("/private/tmp/owo-store-bad"),
            InMemoryKeyProvider::new()
        ),
        Err(StoreError::Core(OwoError::UnsafePath { .. }))
    ));

    for bad_mode in [0o720_u32, 0o702_u32] {
        let bad_dir = fixture.path().join(format!("dir-{bad_mode:o}"));
        fs::create_dir(&bad_dir)?;
        fs::set_permissions(&bad_dir, Permissions::from_mode(bad_mode))?;
        assert!(matches!(
            TranscriptStore::open(&bad_dir, InMemoryKeyProvider::new()),
            Err(StoreError::Core(OwoError::InsecurePermissions { mode, .. })) if mode == bad_mode
        ));
    }

    let real_dir = fixture.path().join("real-store");
    fs::create_dir(&real_dir)?;
    fs::set_permissions(&real_dir, Permissions::from_mode(PRIVATE_DIR_MODE))?;
    let symlink_dir = fixture.path().join("symlink-store");
    symlink(&real_dir, &symlink_dir)?;
    assert!(matches!(
        TranscriptStore::open(&symlink_dir, InMemoryKeyProvider::new()),
        Err(StoreError::Core(OwoError::SymlinkRejected { .. }))
    ));

    let store = TranscriptStore::open(&real_dir, InMemoryKeyProvider::new())?;
    let decoy = fixture.path().join("decoy.txt");
    fs::write(&decoy, b"decoy")?;
    let evil_owoe = store.root_dir().join("evil-link.owoe");
    symlink(&decoy, &evil_owoe)?;
    assert!(matches!(
        store.load("evil-link"),
        Err(StoreError::Core(OwoError::SymlinkRejected { .. }))
    ));
    let evil_rec = sample_meeting_transcript("evil-link", 1000, 1000, "T", "x", "y")?;
    assert!(matches!(
        store.save(&evil_rec),
        Err(StoreError::Core(OwoError::SymlinkRejected { .. }))
    ));
    assert!(matches!(
        store.delete("evil-link"),
        Err(StoreError::Core(OwoError::SymlinkRejected { .. }))
    ));

    let ok_rec = sample_meeting_transcript("perm-check", 1000, 1000, "T", "x", "y")?;
    store.save(&ok_rec)?;
    let ok_path = store.root_dir().join("perm-check.owoe");
    fs::set_permissions(&ok_path, Permissions::from_mode(0o644))?;
    assert!(matches!(
        store.load("perm-check"),
        Err(StoreError::Core(OwoError::InsecurePermissions {
            mode: 0o644,
            ..
        }))
    ));

    let bad_segments = TranscriptRecord {
        record_id: "non-monotonic".to_owned(),
        mode: SessionMode::Meeting,
        created_at_unix_ms: 1000,
        host_time_ns: 1000,
        segments: vec![
            TranscriptSegment {
                speaker: SpeakerLabel::Me,
                start_ms: 5_000,
                end_ms: 6_000,
                host_time_ns: 5_000_000_000,
                text: "second".to_owned(),
            },
            TranscriptSegment {
                speaker: SpeakerLabel::Others,
                start_ms: 2_000,
                end_ms: 3_000,
                host_time_ns: 6_000_000_000,
                text: "earlier".to_owned(),
            },
        ],
    };
    assert!(matches!(
        StoredTranscript::new(bad_segments, 1000, None, None, "second earlier"),
        Err(StoreError::Core(OwoError::InvalidDomainValue {
            field: "segments.start_ms",
            ..
        }))
    ));

    // Sealed under the `outer-id` AAD, so decryption passes; only the inner id check catches it.
    let mismatched_kp = InMemoryKeyProvider::new();
    let mismatched_store = TranscriptStore::open(fixture.path().join("mismatch"), mismatched_kp)?;
    let inner = sample_meeting_transcript("inner-id", 1000, 1000, "T", "a", "b")?;
    let key = mismatched_store.key_provider().get_or_create_key()?;
    let json = serde_json::to_vec(&inner)?;
    let forged = owo_core::encrypt_record(&key, "outer-id", &json)?;
    owo_core::atomic_write_private(mismatched_store.root_dir(), "outer-id.owoe", &forged)?;
    assert!(matches!(
        mismatched_store.load("outer-id"),
        Err(StoreError::RecordIdMismatch {
            ref expected,
            ref actual,
        }) if expected == "outer-id" && actual == "inner-id"
    ));

    owo_core::atomic_write_private(mismatched_store.root_dir(), "legacy-id.owot", b"OWOTlegacy")?;
    assert!(matches!(
        mismatched_store.load("legacy-id"),
        Err(StoreError::Core(OwoError::InvalidEnvelope { reason })) if reason.contains(".owot")
    ));

    let dup_summary = inner.summary();
    let dup_index = StoreIndex {
        schema_version: INDEX_SCHEMA_VERSION,
        entries: vec![dup_summary.clone(), dup_summary],
    };
    assert!(matches!(
        dup_index.validate(),
        Err(StoreError::Core(OwoError::InvalidDomainValue {
            field: "index.entries",
            ..
        }))
    ));

    assert!(default_app_support_dir()?.ends_with("Library/Application Support/owo/speak"));
    assert!(default_vault_dir()?.ends_with("Library/Application Support/owo/speak/vault"));
    assert!(
        default_transcript_store_dir()?
            .ends_with("Library/Application Support/owo/speak/vault/transcripts")
    );
    assert!(
        default_control_socket_path()?
            .ends_with("Library/Application Support/owo/speak/control.sock")
    );
    assert!(default_config_dir()?.ends_with(".config/owo"));

    Ok(())
}

#[test]
fn encrypted_store_persists_and_exports_multi_speaker_diarized_meeting()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = TestDir::new("diarized-meeting")?;
    let store = TranscriptStore::open(fixture.path(), InMemoryKeyProvider::new())?;

    let record = TranscriptRecord {
        record_id: "meeting-diarized-store".to_owned(),
        mode: SessionMode::Meeting,
        created_at_unix_ms: 1_700_000_000_000,
        host_time_ns: 1_000_000_000,
        segments: vec![
            TranscriptSegment {
                speaker: SpeakerLabel::Me,
                start_ms: 0,
                end_ms: 1_000,
                host_time_ns: 1_000_000_000,
                text: "Let's review the rollout.".to_owned(),
            },
            TranscriptSegment {
                speaker: SpeakerLabel::Speaker(1),
                start_ms: 1_200,
                end_ms: 2_400,
                host_time_ns: 2_200_000_000,
                text: "Audio capture is green.".to_owned(),
            },
            TranscriptSegment {
                speaker: SpeakerLabel::Speaker(2),
                start_ms: 2_600,
                end_ms: 3_800,
                host_time_ns: 3_600_000_000,
                text: "Diarization labels look clean.".to_owned(),
            },
            TranscriptSegment {
                speaker: SpeakerLabel::Speaker(3),
                start_ms: 4_000,
                end_ms: 5_200,
                host_time_ns: 5_000_000_000,
                text: "Ship it.".to_owned(),
            },
        ],
    };

    let stored = StoredTranscript::new(
        record,
        1_700_000_005_000,
        Some("Multi-Speaker Standup".to_owned()),
        None,
        "[00:00] Me: Let's review the rollout.\n[00:01] Speaker 1: Audio capture is green.\n[00:02] Speaker 2: Diarization labels look clean.\n[00:04] Speaker 3: Ship it.",
    )?;
    store.save(&stored)?;

    let loaded = store
        .load("meeting-diarized-store")?
        .ok_or("expected diarized meeting record")?;
    assert_eq!(loaded.record.segments[0].speaker, SpeakerLabel::Me);
    assert_eq!(loaded.record.segments[1].speaker, SpeakerLabel::Speaker(1));
    assert_eq!(loaded.record.segments[2].speaker, SpeakerLabel::Speaker(2));
    assert_eq!(loaded.record.segments[3].speaker, SpeakerLabel::Speaker(3));

    let md = owo_store::render_transcript_markdown(&loaded);
    assert!(
        md.contains("[00:00.0] Me: Let's review the rollout."),
        "{}",
        md.as_str()
    );
    assert!(
        md.contains("[00:01.2] Speaker 1: Audio capture is green."),
        "{}",
        md.as_str()
    );
    assert!(
        md.contains("[00:02.6] Speaker 2: Diarization labels look clean."),
        "{}",
        md.as_str()
    );
    assert!(
        md.contains("[00:04.0] Speaker 3: Ship it."),
        "{}",
        md.as_str()
    );
    Ok(())
}
