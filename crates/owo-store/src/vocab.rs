//! Validated bounded loaders and writers for AEAD-encrypted `dictionary.owoe` and `snippets.owoe`
//! under `~/Library/Application Support/owo/speak/vault/`.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use owo_core::{
    DictionaryEntry, KeyProvider, OwoError, SnippetEntry, atomic_write_private, decrypt_record,
    encrypt_record, ensure_private_dir, read_bounded_private, validate_safe_subpath,
};
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use crate::error::{StoreError, StoreResult};
use crate::model::validate_non_tmp_dir;

/// Encrypted-at-rest personal dictionary filename inside `~/Library/Application Support/owo/speak/vault/`.
pub const DICTIONARY_ENCRYPTED_FILENAME: &str = "dictionary.owoe";
/// Encrypted-at-rest Sentinel Snippets filename inside `~/Library/Application Support/owo/speak/vault/`.
pub const SNIPPETS_ENCRYPTED_FILENAME: &str = "snippets.owoe";
/// Legacy encrypted dictionary filename rejected fail-closed.
const LEGACY_DICTIONARY_FILENAME: &str = "dictionary.owoc";
/// Legacy encrypted snippets filename rejected fail-closed.
const LEGACY_SNIPPETS_FILENAME: &str = "snippets.owoc";
/// AEAD AAD identifier for encrypted personal dictionary files.
pub const DICTIONARY_AAD_ID: &str = "vault:dictionary";
/// AEAD AAD identifier for encrypted Sentinel Snippets files.
pub const SNIPPETS_AAD_ID: &str = "vault:snippets";
/// Schema version for encrypted `*.owoe` vocabulary payloads.
pub const VOCAB_ENCRYPTED_SCHEMA_VERSION: u16 = 1;
/// Maximum accepted file size for dictionary files (512 KiB).
pub const MAX_DICTIONARY_FILE_BYTES: u64 = 512 * 1024;
/// Maximum accepted file size for snippets files (512 KiB).
pub const MAX_SNIPPETS_FILE_BYTES: u64 = 512 * 1024;
/// Maximum number of dictionary entries permitted (2,000 entries).
pub const MAX_DICTIONARY_ENTRIES: usize = 2_000;
/// Maximum number of snippet entries permitted (1,000 entries).
pub const MAX_SNIPPET_ENTRIES: usize = 1_000;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EncryptedDictionaryPayload {
    schema_version: u16,
    entries: Vec<DictionaryEntry>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EncryptedSnippetsPayload {
    schema_version: u16,
    snippets: Vec<SnippetEntry>,
}

/// Encrypts and atomically saves personal dictionary entries to `dictionary.owoe` (`0600`).
pub fn save_dictionary_encrypted<K: KeyProvider>(
    vault_dir: &Path,
    key_provider: &K,
    entries: &[DictionaryEntry],
) -> StoreResult<PathBuf> {
    validate_dictionary_entries(entries)?;
    validate_non_tmp_dir(vault_dir)?;
    let canonical_dir = ensure_private_dir(vault_dir)?;
    validate_non_tmp_dir(&canonical_dir)?;

    let payload = EncryptedDictionaryPayload {
        schema_version: VOCAB_ENCRYPTED_SCHEMA_VERSION,
        entries: entries.to_vec(),
    };
    let plaintext =
        Zeroizing::new(
            serde_json::to_vec(&payload).map_err(|err| StoreError::Serialization {
                context: DICTIONARY_ENCRYPTED_FILENAME,
                message: err.to_string(),
            })?,
        );
    let key = key_provider.get_or_create_key()?;
    let envelope = encrypt_record(&key, DICTIONARY_AAD_ID, &plaintext)?;
    if (envelope.len() as u64) > MAX_DICTIONARY_FILE_BYTES {
        return Err(StoreError::LimitExceeded {
            field: DICTIONARY_ENCRYPTED_FILENAME,
            actual: envelope.len(),
            max: usize::try_from(MAX_DICTIONARY_FILE_BYTES).unwrap_or(usize::MAX),
        });
    }
    let written = atomic_write_private(&canonical_dir, DICTIONARY_ENCRYPTED_FILENAME, &envelope)?;
    Ok(written)
}

/// Loads and decrypts `dictionary.owoe` if present, returning `Ok(None)` when absent.
///
/// Fails closed if a legacy `dictionary.owoc` file exists in `vault_dir`.
pub fn load_dictionary_encrypted<K: KeyProvider>(
    vault_dir: &Path,
    key_provider: &K,
) -> StoreResult<Option<Vec<DictionaryEntry>>> {
    let Some(envelope) = read_optional_private_file(
        vault_dir,
        DICTIONARY_ENCRYPTED_FILENAME,
        MAX_DICTIONARY_FILE_BYTES,
    )?
    else {
        reject_legacy_vocab_file(vault_dir, LEGACY_DICTIONARY_FILENAME)?;
        return Ok(None);
    };
    let key = key_provider
        .load_key()?
        .ok_or(StoreError::MissingMasterKey)?;
    let plaintext = decrypt_record(&key, DICTIONARY_AAD_ID, &envelope)?;
    let parsed: EncryptedDictionaryPayload =
        serde_json::from_slice(plaintext.expose()).map_err(|err| StoreError::Deserialization {
            context: DICTIONARY_ENCRYPTED_FILENAME,
            message: err.to_string(),
        })?;
    if parsed.schema_version != VOCAB_ENCRYPTED_SCHEMA_VERSION {
        return Err(StoreError::Core(OwoError::UnsupportedFormatVersion {
            found: parsed.schema_version,
            expected: VOCAB_ENCRYPTED_SCHEMA_VERSION,
        }));
    }
    validate_dictionary_entries(&parsed.entries)?;
    Ok(Some(parsed.entries))
}

/// Encrypts and atomically saves Sentinel Snippet entries to `snippets.owoe` (`0600`).
pub fn save_snippets_encrypted<K: KeyProvider>(
    vault_dir: &Path,
    key_provider: &K,
    entries: &[SnippetEntry],
) -> StoreResult<PathBuf> {
    validate_snippet_entries(entries)?;
    validate_non_tmp_dir(vault_dir)?;
    let canonical_dir = ensure_private_dir(vault_dir)?;
    validate_non_tmp_dir(&canonical_dir)?;

    let payload = EncryptedSnippetsPayload {
        schema_version: VOCAB_ENCRYPTED_SCHEMA_VERSION,
        snippets: entries.to_vec(),
    };
    let plaintext =
        Zeroizing::new(
            serde_json::to_vec(&payload).map_err(|err| StoreError::Serialization {
                context: SNIPPETS_ENCRYPTED_FILENAME,
                message: err.to_string(),
            })?,
        );
    let key = key_provider.get_or_create_key()?;
    let envelope = encrypt_record(&key, SNIPPETS_AAD_ID, &plaintext)?;
    if (envelope.len() as u64) > MAX_SNIPPETS_FILE_BYTES {
        return Err(StoreError::LimitExceeded {
            field: SNIPPETS_ENCRYPTED_FILENAME,
            actual: envelope.len(),
            max: usize::try_from(MAX_SNIPPETS_FILE_BYTES).unwrap_or(usize::MAX),
        });
    }
    let written = atomic_write_private(&canonical_dir, SNIPPETS_ENCRYPTED_FILENAME, &envelope)?;
    Ok(written)
}

/// Loads and decrypts `snippets.owoe` if present, returning `Ok(None)` when absent.
///
/// Fails closed if a legacy `snippets.owoc` file exists in `vault_dir`.
pub fn load_snippets_encrypted<K: KeyProvider>(
    vault_dir: &Path,
    key_provider: &K,
) -> StoreResult<Option<Vec<SnippetEntry>>> {
    let Some(envelope) = read_optional_private_file(
        vault_dir,
        SNIPPETS_ENCRYPTED_FILENAME,
        MAX_SNIPPETS_FILE_BYTES,
    )?
    else {
        reject_legacy_vocab_file(vault_dir, LEGACY_SNIPPETS_FILENAME)?;
        return Ok(None);
    };
    let key = key_provider
        .load_key()?
        .ok_or(StoreError::MissingMasterKey)?;
    let plaintext = decrypt_record(&key, SNIPPETS_AAD_ID, &envelope)?;
    let parsed: EncryptedSnippetsPayload =
        serde_json::from_slice(plaintext.expose()).map_err(|err| StoreError::Deserialization {
            context: SNIPPETS_ENCRYPTED_FILENAME,
            message: err.to_string(),
        })?;
    if parsed.schema_version != VOCAB_ENCRYPTED_SCHEMA_VERSION {
        return Err(StoreError::Core(OwoError::UnsupportedFormatVersion {
            found: parsed.schema_version,
            expected: VOCAB_ENCRYPTED_SCHEMA_VERSION,
        }));
    }
    validate_snippet_entries(&parsed.snippets)?;
    Ok(Some(parsed.snippets))
}

/// Loads personal dictionary entries from encrypted `dictionary.owoe`, returning an empty `Vec`
/// when absent. Fails closed if `dictionary.owoe` exists without a key or if legacy `.owoc` exists.
pub fn load_dictionary<K: KeyProvider>(
    vault_dir: &Path,
    key_provider: &K,
) -> StoreResult<Vec<DictionaryEntry>> {
    Ok(load_dictionary_encrypted(vault_dir, key_provider)?.unwrap_or_default())
}

/// Loads Sentinel Snippet entries from encrypted `snippets.owoe`, returning an empty `Vec`
/// when absent. Fails closed if `snippets.owoe` exists without a key or if legacy `.owoc` exists.
pub fn load_snippets<K: KeyProvider>(
    vault_dir: &Path,
    key_provider: &K,
) -> StoreResult<Vec<SnippetEntry>> {
    Ok(load_snippets_encrypted(vault_dir, key_provider)?.unwrap_or_default())
}

/// Fails closed when a legacy `.owoc` file exists inside `vault_dir`.
fn reject_legacy_vocab_file(vault_dir: &Path, legacy_filename: &str) -> StoreResult<()> {
    match fs::symlink_metadata(vault_dir) {
        Ok(_) => {}
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
        Err(source) => {
            return Err(StoreError::Io {
                context: "inspect vault directory for legacy vocab",
                source,
            });
        }
    }
    let legacy_path = validate_safe_subpath(vault_dir, Path::new(legacy_filename))?;
    if fs::symlink_metadata(&legacy_path).is_ok() {
        return Err(StoreError::Core(OwoError::InvalidEnvelope {
            reason: "legacy .owoc vocabulary file is unsupported; migrate to owoe-v1 AES-256-GCM",
        }));
    }
    Ok(())
}

/// Reads an optional private `0600` file inside `vault_dir` (`0700`, non-symlink, non-`/tmp`),
/// returning `Ok(None)` only when either `vault_dir` or `filename` does not exist.
fn read_optional_private_file(
    vault_dir: &Path,
    filename: &str,
    max_bytes: u64,
) -> StoreResult<Option<Zeroizing<Vec<u8>>>> {
    validate_non_tmp_dir(vault_dir)?;
    match fs::symlink_metadata(vault_dir) {
        Ok(_) => {}
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(StoreError::Io {
                context: "inspect vault directory",
                source,
            });
        }
    }

    match read_bounded_private(vault_dir, Path::new(filename), max_bytes) {
        Ok(bytes) => Ok(Some(Zeroizing::new(bytes))),
        Err(OwoError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => Ok(None),
        Err(err) => Err(StoreError::Core(err)),
    }
}

fn validate_dictionary_entries(entries: &[DictionaryEntry]) -> StoreResult<()> {
    if entries.len() > MAX_DICTIONARY_ENTRIES {
        return Err(StoreError::LimitExceeded {
            field: "dictionary.entries",
            actual: entries.len(),
            max: MAX_DICTIONARY_ENTRIES,
        });
    }
    for entry in entries {
        entry.validate()?;
    }
    Ok(())
}

fn validate_snippet_entries(entries: &[SnippetEntry]) -> StoreResult<()> {
    if entries.len() > MAX_SNIPPET_ENTRIES {
        return Err(StoreError::LimitExceeded {
            field: "snippets",
            actual: entries.len(),
            max: MAX_SNIPPET_ENTRIES,
        });
    }
    for entry in entries {
        entry.validate()?;
    }
    Ok(())
}
