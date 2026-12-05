//! TDD tests for `owo_store::vocab` validated plaintext TOML and encrypted `.owoc` loaders.

use std::fs::{self, Permissions};
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use owo_core::{
    DictionaryEntry, InMemoryKeyProvider, OwoError, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE,
    SnippetEntry,
};
use owo_store::{
    DICTIONARY_ENCRYPTED_FILENAME, DICTIONARY_TOML_FILENAME, MAX_DICTIONARY_FILE_BYTES,
    SNIPPETS_ENCRYPTED_FILENAME, SNIPPETS_TOML_FILENAME, StoreError, VocabLoadMode,
    load_dictionary, load_dictionary_encrypted, load_dictionary_toml, load_snippets,
    load_snippets_encrypted, load_snippets_toml, save_dictionary_encrypted,
    save_snippets_encrypted,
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

fn write_private_file(path: &Path, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    fs::write(path, bytes)?;
    fs::set_permissions(path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
    Ok(())
}

#[test]
fn plaintext_dictionary_and_snippets_toml_load_and_validate()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = TestDir::new("toml")?;
    let cfg = fixture.path().join("speak");

    // Missing config directory returns empty vecs cleanly (not an error).
    assert!(load_dictionary_toml(&cfg)?.is_empty());
    assert!(load_snippets_toml(&cfg)?.is_empty());

    fs::create_dir(&cfg)?;
    fs::set_permissions(&cfg, Permissions::from_mode(PRIVATE_DIR_MODE))?;

    write_private_file(
        &cfg.join(DICTIONARY_TOML_FILENAME),
        br#"
[[entries]]
canonical = "CoreML"
phonetic_aliases = ["core ml", "core em ell"]
case_sensitive = true

[[entries]]
canonical = "Parakeet"
"#,
    )?;

    write_private_file(
        &cfg.join(SNIPPETS_TOML_FILENAME),
        br#"
[[snippets]]
trigger = "my work email"
payload = "ops@example.com"

[[snippets]]
trigger = "sig block"
payload = "Best,\nOwO Team"
"#,
    )?;

    let dict = load_dictionary_toml(&cfg)?;
    assert_eq!(dict.len(), 2);
    assert_eq!(dict[0].canonical, "CoreML");
    assert_eq!(dict[0].phonetic_aliases, vec!["core ml", "core em ell"]);
    assert!(dict[0].case_sensitive);
    assert_eq!(dict[1].canonical, "Parakeet");

    let snippets = load_snippets_toml(&cfg)?;
    assert_eq!(snippets.len(), 2);
    assert_eq!(snippets[0].trigger, "my work email");
    assert_eq!(snippets[0].payload, "ops@example.com");
    assert_eq!(snippets[1].trigger, "sig block");

    Ok(())
}

#[test]
fn vocab_rejects_oversized_malformed_insecure_symlink_and_tmp_inputs()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = TestDir::new("sec")?;
    let cfg = fixture.path().join("speak");
    fs::create_dir(&cfg)?;
    fs::set_permissions(&cfg, Permissions::from_mode(PRIVATE_DIR_MODE))?;

    // /tmp rejected.
    assert!(matches!(
        load_dictionary_toml(Path::new("/tmp/owo-vocab-bad")),
        Err(StoreError::Core(OwoError::UnsafePath { .. }))
    ));

    // Malformed / unknown TOML field rejected.
    write_private_file(&cfg.join(DICTIONARY_TOML_FILENAME), b"unknown_key = true\n")?;
    assert!(matches!(
        load_dictionary_toml(&cfg),
        Err(StoreError::Deserialization { .. })
    ));

    // Oversized file (> MAX_DICTIONARY_FILE_BYTES) rejected before parsing.
    let oversized = vec![b' '; usize::try_from(MAX_DICTIONARY_FILE_BYTES)? + 1];
    write_private_file(&cfg.join(DICTIONARY_TOML_FILENAME), &oversized)?;
    assert!(matches!(
        load_dictionary_toml(&cfg),
        Err(StoreError::Core(OwoError::PayloadTooLarge { .. }))
    ));

    // World-readable 0644 file rejected.
    write_private_file(&cfg.join(DICTIONARY_TOML_FILENAME), b"entries = []\n")?;
    fs::set_permissions(
        cfg.join(DICTIONARY_TOML_FILENAME),
        Permissions::from_mode(0o644),
    )?;
    assert!(matches!(
        load_dictionary_toml(&cfg),
        Err(StoreError::Core(OwoError::InsecurePermissions {
            mode: 0o644,
            ..
        }))
    ));
    fs::remove_file(cfg.join(DICTIONARY_TOML_FILENAME))?;

    // Symlink file rejected.
    let target = fixture.path().join("target.toml");
    write_private_file(&target, b"entries = []\n")?;
    symlink(&target, cfg.join(DICTIONARY_TOML_FILENAME))?;
    assert!(matches!(
        load_dictionary_toml(&cfg),
        Err(StoreError::Core(OwoError::SymlinkRejected { .. }))
    ));
    fs::remove_file(cfg.join(DICTIONARY_TOML_FILENAME))?;

    // Group-writable config dir (0720) rejected even when files are absent.
    let bad_dir = fixture.path().join("bad-dir");
    fs::create_dir(&bad_dir)?;
    fs::set_permissions(&bad_dir, Permissions::from_mode(0o720))?;
    assert!(matches!(
        load_snippets_toml(&bad_dir),
        Err(StoreError::Core(OwoError::InsecurePermissions {
            mode: 0o720,
            ..
        }))
    ));

    Ok(())
}

#[test]
fn encrypted_owoc_round_trip_zero_plaintext_tamper_aad_swap_and_modes()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = TestDir::new("owoc")?;
    let cfg = fixture.path().join("speak");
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

    let dict_path = save_dictionary_encrypted(&cfg, &kp, &dict_entries)?;
    let snip_path = save_snippets_encrypted(&cfg, &kp, &snippet_entries)?;

    // Verify 0600 permissions and zero plaintext leaks on disk.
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

    // Encrypted round-trip succeeds.
    assert_eq!(
        load_dictionary_encrypted(&cfg, &kp)?,
        Some(dict_entries.clone())
    );
    assert_eq!(
        load_snippets_encrypted(&cfg, &kp)?,
        Some(snippet_entries.clone())
    );

    // Write different plaintext TOML alongside .owoc to verify VocabLoadMode precedence.
    write_private_file(
        &cfg.join(DICTIONARY_TOML_FILENAME),
        b"[[entries]]\ncanonical = \"PlaintextFallback\"\n",
    )?;
    let preferred = load_dictionary(&cfg, Some(&kp), VocabLoadMode::EncryptedPreferred)?;
    assert_eq!(preferred, dict_entries);

    let plaintext = load_dictionary(&cfg, Some(&kp), VocabLoadMode::PlaintextOnly)?;
    assert_eq!(plaintext.len(), 1);
    assert_eq!(plaintext[0].canonical, "PlaintextFallback");

    let enc_only = load_dictionary(&cfg, Some(&kp), VocabLoadMode::EncryptedOnly)?;
    assert_eq!(enc_only, dict_entries);

    // Missing key provider when .owoc exists fails closed (no silent plaintext downgrade).
    assert!(matches!(
        load_dictionary::<InMemoryKeyProvider>(&cfg, None, VocabLoadMode::EncryptedPreferred),
        Err(StoreError::MissingMasterKey)
    ));
    assert!(matches!(
        load_snippets::<InMemoryKeyProvider>(&cfg, None, VocabLoadMode::EncryptedOnly),
        Err(StoreError::MissingMasterKey)
    ));

    // AAD swap: copying dictionary.owoc onto snippets.owoc must fail decryption.
    let swapped_dir = fixture.path().join("swap");
    fs::create_dir(&swapped_dir)?;
    fs::set_permissions(&swapped_dir, Permissions::from_mode(PRIVATE_DIR_MODE))?;
    write_private_file(&swapped_dir.join(SNIPPETS_ENCRYPTED_FILENAME), &dict_raw)?;
    assert!(matches!(
        load_snippets_encrypted(&swapped_dir, &kp),
        Err(StoreError::Core(OwoError::DecryptionFailed))
    ));

    // Bit-flip tamper on dictionary.owoc fails closed.
    let mut tampered = dict_raw;
    if let Some(last) = tampered.last_mut() {
        *last ^= 0x01;
    }
    write_private_file(&swapped_dir.join(DICTIONARY_ENCRYPTED_FILENAME), &tampered)?;
    assert!(matches!(
        load_dictionary_encrypted(&swapped_dir, &kp),
        Err(StoreError::Core(OwoError::DecryptionFailed))
    ));

    // EncryptedPreferred falls back to plaintext TOML when no .owoc file exists.
    let fallback_dir = fixture.path().join("fallback");
    fs::create_dir(&fallback_dir)?;
    fs::set_permissions(&fallback_dir, Permissions::from_mode(PRIVATE_DIR_MODE))?;
    write_private_file(
        &fallback_dir.join(SNIPPETS_TOML_FILENAME),
        b"[[snippets]]\ntrigger = \"fallback\"\npayload = \"plain-ok\"\n",
    )?;
    let loaded = load_snippets(&fallback_dir, Some(&kp), VocabLoadMode::EncryptedPreferred)?;
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].payload, "plain-ok");

    // EncryptedOnly ignores plaintext TOML when no .owoc file exists.
    let enc_only_empty = load_snippets(&fallback_dir, Some(&kp), VocabLoadMode::EncryptedOnly)?;
    assert!(enc_only_empty.is_empty());

    Ok(())
}
