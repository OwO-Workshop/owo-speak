//! TDD tests for `owo_store::vocab` encrypted `dictionary.owoe` and `snippets.owoe` vault files.

use std::fs::{self, Permissions};
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use owo_core::{
    DictionaryEntry, ENVELOPE_MAGIC, InMemoryKeyProvider, OwoError, PRIVATE_DIR_MODE,
    PRIVATE_FILE_MODE, SnippetEntry,
};
use owo_store::{
    DICTIONARY_ENCRYPTED_FILENAME, MAX_DICTIONARY_FILE_BYTES, SNIPPETS_ENCRYPTED_FILENAME,
    StoreError, load_dictionary, load_dictionary_encrypted, load_snippets, load_snippets_encrypted,
    save_dictionary_encrypted, save_snippets_encrypted,
};

/// Per-process counter that keeps every [`TestDir`] path unique across parallel tests.
static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Fresh isolated test directory under Cargo's target tmpdir (never `/tmp`).
struct TestDir {
    /// The `0700` directory; removed on drop.
    path: PathBuf,
}

impl TestDir {
    /// Creates a fresh `0700` directory `owo-vc-<label>-<pid>-<n>` under `CARGO_TARGET_TMPDIR`,
    /// replacing any leftover from an earlier run. Fails with the underlying I/O error.
    fn new(label: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        fs::create_dir_all(&base)?;
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = base.join(format!("owo-vc-{label}-{pid}-{id}"));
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

/// Writes `bytes` to `path` and sets it `0600`. Fails with the underlying I/O error.
fn write_private_file(path: &Path, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    fs::write(path, bytes)?;
    fs::set_permissions(path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
    Ok(())
}

#[test]
fn vocab_rejects_oversized_insecure_symlink_legacy_and_tmp_inputs()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = TestDir::new("sec")?;
    let vault = fixture.path().join("vault");
    let kp = InMemoryKeyProvider::new();

    assert!(load_dictionary(&vault, &kp)?.is_empty());
    assert!(load_snippets(&vault, &kp)?.is_empty());

    fs::create_dir(&vault)?;
    fs::set_permissions(&vault, Permissions::from_mode(PRIVATE_DIR_MODE))?;

    assert!(matches!(
        load_dictionary(Path::new("/tmp/owo-vocab-bad"), &kp),
        Err(StoreError::Core(OwoError::UnsafePath { .. }))
    ));

    let oversized = vec![b' '; usize::try_from(MAX_DICTIONARY_FILE_BYTES)? + 1];
    write_private_file(&vault.join(DICTIONARY_ENCRYPTED_FILENAME), &oversized)?;
    assert!(matches!(
        load_dictionary(&vault, &kp),
        Err(StoreError::Core(OwoError::PayloadTooLarge { .. }))
    ));
    fs::remove_file(vault.join(DICTIONARY_ENCRYPTED_FILENAME))?;

    write_private_file(
        &vault.join(DICTIONARY_ENCRYPTED_FILENAME),
        b"not-a-valid-env",
    )?;
    fs::set_permissions(
        vault.join(DICTIONARY_ENCRYPTED_FILENAME),
        Permissions::from_mode(0o644),
    )?;
    assert!(matches!(
        load_dictionary(&vault, &kp),
        Err(StoreError::Core(OwoError::InsecurePermissions {
            mode: 0o644,
            ..
        }))
    ));
    fs::remove_file(vault.join(DICTIONARY_ENCRYPTED_FILENAME))?;

    let target = fixture.path().join("target.owoe");
    write_private_file(&target, b"dummy")?;
    symlink(&target, vault.join(DICTIONARY_ENCRYPTED_FILENAME))?;
    assert!(matches!(
        load_dictionary(&vault, &kp),
        Err(StoreError::Core(OwoError::SymlinkRejected { .. }))
    ));
    fs::remove_file(vault.join(DICTIONARY_ENCRYPTED_FILENAME))?;

    write_private_file(&vault.join("dictionary.owoc"), b"OWOTlegacy")?;
    assert!(matches!(
        load_dictionary(&vault, &kp),
        Err(StoreError::Core(OwoError::InvalidEnvelope { reason })) if reason.contains(".owoc")
    ));
    fs::remove_file(vault.join("dictionary.owoc"))?;

    write_private_file(&vault.join("snippets.owoc"), b"OWOTlegacy")?;
    assert!(matches!(
        load_snippets(&vault, &kp),
        Err(StoreError::Core(OwoError::InvalidEnvelope { reason })) if reason.contains(".owoc")
    ));
    fs::remove_file(vault.join("snippets.owoc"))?;

    // The dir's mode is checked even with no vocab files in it.
    let bad_dir = fixture.path().join("bad-dir");
    fs::create_dir(&bad_dir)?;
    fs::set_permissions(&bad_dir, Permissions::from_mode(0o720))?;
    assert!(matches!(
        load_snippets(&bad_dir, &kp),
        Err(StoreError::Core(OwoError::InsecurePermissions {
            mode: 0o720,
            ..
        }))
    ));

    Ok(())
}

#[test]
fn encrypted_owoe_round_trip_zero_plaintext_tamper_aad_swap_and_missing_key()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = TestDir::new("owoe")?;
    let vault = fixture.path().join("vault");
    let kp = InMemoryKeyProvider::new();

    let dict_entries = vec![DictionaryEntry::new(
        "SENTINEL_TERM_CYPRESS_91",
        vec!["cypress ninety one".to_owned()],
        true,
    )?];
    let snippet_entries = vec![SnippetEntry::new(
        "secret phrase",
        "SENTINEL_SNIPPET_PAYLOAD_7382",
    )?];

    let dict_path = save_dictionary_encrypted(&vault, &kp, &dict_entries)?;
    let snip_path = save_snippets_encrypted(&vault, &kp, &snippet_entries)?;

    assert_eq!(
        dict_path.file_name().and_then(|n| n.to_str()),
        Some("dictionary.owoe")
    );
    assert_eq!(
        snip_path.file_name().and_then(|n| n.to_str()),
        Some("snippets.owoe")
    );
    assert_eq!(
        fs::symlink_metadata(&vault)?.permissions().mode() & 0o777,
        PRIVATE_DIR_MODE
    );
    assert_eq!(
        fs::symlink_metadata(&dict_path)?.permissions().mode() & 0o777,
        PRIVATE_FILE_MODE
    );
    assert_eq!(
        fs::symlink_metadata(&snip_path)?.permissions().mode() & 0o777,
        PRIVATE_FILE_MODE
    );

    let dict_raw = fs::read(&dict_path)?;
    let snip_raw = fs::read(&snip_path)?;
    assert_eq!(&dict_raw[0..4], &ENVELOPE_MAGIC);
    assert_eq!(&snip_raw[0..4], &ENVELOPE_MAGIC);
    assert!(
        !dict_raw
            .windows(b"SENTINEL_TERM_CYPRESS_91".len())
            .any(|w| w == b"SENTINEL_TERM_CYPRESS_91")
    );
    assert!(
        !snip_raw
            .windows(b"SENTINEL_SNIPPET_PAYLOAD_7382".len())
            .any(|w| w == b"SENTINEL_SNIPPET_PAYLOAD_7382")
    );

    assert_eq!(
        load_dictionary_encrypted(&vault, &kp)?,
        Some(dict_entries.clone())
    );
    assert_eq!(
        load_snippets_encrypted(&vault, &kp)?,
        Some(snippet_entries.clone())
    );
    assert_eq!(load_dictionary(&vault, &kp)?, dict_entries);
    assert_eq!(load_snippets(&vault, &kp)?, snippet_entries);

    let empty_kp = InMemoryKeyProvider::new();
    assert!(matches!(
        load_dictionary(&vault, &empty_kp),
        Err(StoreError::MissingMasterKey)
    ));
    assert!(matches!(
        load_snippets(&vault, &empty_kp),
        Err(StoreError::MissingMasterKey)
    ));

    let swapped_dir = fixture.path().join("swap");
    fs::create_dir(&swapped_dir)?;
    fs::set_permissions(&swapped_dir, Permissions::from_mode(PRIVATE_DIR_MODE))?;
    write_private_file(&swapped_dir.join(SNIPPETS_ENCRYPTED_FILENAME), &dict_raw)?;
    assert!(matches!(
        load_snippets_encrypted(&swapped_dir, &kp),
        Err(StoreError::Core(OwoError::DecryptionFailed))
    ));

    let mut tampered = dict_raw;
    if let Some(last) = tampered.last_mut() {
        *last ^= 0x01;
    }
    write_private_file(&swapped_dir.join(DICTIONARY_ENCRYPTED_FILENAME), &tampered)?;
    assert!(matches!(
        load_dictionary_encrypted(&swapped_dir, &kp),
        Err(StoreError::Core(OwoError::DecryptionFailed))
    ));

    Ok(())
}
