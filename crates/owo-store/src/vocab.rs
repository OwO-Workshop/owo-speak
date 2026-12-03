//! Validated bounded loaders for `dictionary.toml` / `snippets.toml` and encrypted `*.owoc`.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use owo_core::{
    DictionaryEntry, KeyProvider, OwoError, SnippetEntry, atomic_write_private, decrypt_record,
    encrypt_record, ensure_private_dir, read_bounded_private,
};
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use crate::error::{StoreError, StoreResult};
use crate::model::validate_non_tmp_dir;

/// Plaintext personal dictionary filename inside `~/.config/owo/speak/`.
pub const DICTIONARY_TOML_FILENAME: &str = "dictionary.toml";
/// Plaintext Sentinel Snippets filename inside `~/.config/owo/speak/`.
pub const SNIPPETS_TOML_FILENAME: &str = "snippets.toml";
/// Encrypted-at-rest personal dictionary filename inside `~/.config/owo/speak/`.
pub const DICTIONARY_ENCRYPTED_FILENAME: &str = "dictionary.owoc";
/// Encrypted-at-rest Sentinel Snippets filename inside `~/.config/owo/speak/`.
pub const SNIPPETS_ENCRYPTED_FILENAME: &str = "snippets.owoc";
/// AEAD AAD identifier for encrypted personal dictionary files.
pub const DICTIONARY_AAD_ID: &str = "config:dictionary";
/// AEAD AAD identifier for encrypted Sentinel Snippets files.
pub const SNIPPETS_AAD_ID: &str = "config:snippets";
/// Schema version for encrypted `*.owoc` configuration payloads.
pub const VOCAB_ENCRYPTED_SCHEMA_VERSION: u16 = 1;
/// Maximum accepted file size for dictionary files (512 KiB).
pub const MAX_DICTIONARY_FILE_BYTES: u64 = 512 * 1024;
/// Maximum accepted file size for snippets files (512 KiB).
pub const MAX_SNIPPETS_FILE_BYTES: u64 = 512 * 1024;
/// Maximum number of dictionary entries permitted (2,000 entries).
pub const MAX_DICTIONARY_ENTRIES: usize = 2_000;
/// Maximum number of snippet entries permitted (1,000 entries).
pub const MAX_SNIPPET_ENTRIES: usize = 1_000;

/// Selection strategy when both encrypted `*.owoc` and plaintext `*.toml` vocab files may exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VocabLoadMode {
    /// Load only plaintext `dictionary.toml` / `snippets.toml`.
    PlaintextOnly,
    /// Prefer encrypted `*.owoc` when present; fall back to `*.toml` otherwise.
    #[default]
    EncryptedPreferred,
    /// Load only encrypted `*.owoc` files (ignore plaintext `*.toml`).
    EncryptedOnly,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DictionaryTomlFile {
    #[serde(default)]
    entries: Vec<DictionaryEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SnippetsTomlFile {
    #[serde(default)]
    snippets: Vec<SnippetEntry>,
}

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

/// Loads and validates `dictionary.toml` (`[[entries]]`) from `config_dir`.
///
/// Returns an empty `Vec` when `config_dir` or `dictionary.toml` does not exist yet.
pub fn load_dictionary_toml(config_dir: &Path) -> StoreResult<Vec<DictionaryEntry>> {
    let Some(raw) = read_optional_private_file(
        config_dir,
        DICTIONARY_TOML_FILENAME,
        MAX_DICTIONARY_FILE_BYTES,
    )?
    else {
        return Ok(Vec::new());
    };
    let text = std::str::from_utf8(&raw).map_err(|err| StoreError::Deserialization {
        context: DICTIONARY_TOML_FILENAME,
        message: format!("invalid UTF-8: {err}"),
    })?;
    let parsed: DictionaryTomlFile =
        toml::from_str(text).map_err(|err| StoreError::Deserialization {
            context: DICTIONARY_TOML_FILENAME,
            message: err.to_string(),
        })?;
    validate_dictionary_entries(&parsed.entries)?;
    Ok(parsed.entries)
}

/// Loads and validates `snippets.toml` (`[[snippets]]`) from `config_dir`.
///
/// Returns an empty `Vec` when `config_dir` or `snippets.toml` does not exist yet.
pub fn load_snippets_toml(config_dir: &Path) -> StoreResult<Vec<SnippetEntry>> {
    let Some(raw) =
        read_optional_private_file(config_dir, SNIPPETS_TOML_FILENAME, MAX_SNIPPETS_FILE_BYTES)?
    else {
        return Ok(Vec::new());
    };
    let text = std::str::from_utf8(&raw).map_err(|err| StoreError::Deserialization {
        context: SNIPPETS_TOML_FILENAME,
        message: format!("invalid UTF-8: {err}"),
    })?;
    let parsed: SnippetsTomlFile =
        toml::from_str(text).map_err(|err| StoreError::Deserialization {
            context: SNIPPETS_TOML_FILENAME,
            message: err.to_string(),
        })?;
    validate_snippet_entries(&parsed.snippets)?;
    Ok(parsed.snippets)
}

/// Encrypts and atomically saves personal dictionary entries to `dictionary.owoc` (`0600`).
pub fn save_dictionary_encrypted<K: KeyProvider>(
    config_dir: &Path,
    key_provider: &K,
    entries: &[DictionaryEntry],
) -> StoreResult<PathBuf> {
    validate_dictionary_entries(entries)?;
    validate_non_tmp_dir(config_dir)?;
    let canonical_dir = ensure_private_dir(config_dir)?;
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

/// Loads and decrypts `dictionary.owoc` if present, returning `Ok(None)` when absent.
pub fn load_dictionary_encrypted<K: KeyProvider>(
    config_dir: &Path,
    key_provider: &K,
) -> StoreResult<Option<Vec<DictionaryEntry>>> {
    let Some(envelope) = read_optional_private_file(
        config_dir,
        DICTIONARY_ENCRYPTED_FILENAME,
        MAX_DICTIONARY_FILE_BYTES,
    )?
    else {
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

/// Encrypts and atomically saves Sentinel Snippet entries to `snippets.owoc` (`0600`).
pub fn save_snippets_encrypted<K: KeyProvider>(
    config_dir: &Path,
    key_provider: &K,
    entries: &[SnippetEntry],
) -> StoreResult<PathBuf> {
    validate_snippet_entries(entries)?;
    validate_non_tmp_dir(config_dir)?;
    let canonical_dir = ensure_private_dir(config_dir)?;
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

/// Loads and decrypts `snippets.owoc` if present, returning `Ok(None)` when absent.
pub fn load_snippets_encrypted<K: KeyProvider>(
    config_dir: &Path,
    key_provider: &K,
) -> StoreResult<Option<Vec<SnippetEntry>>> {
    let Some(envelope) = read_optional_private_file(
        config_dir,
        SNIPPETS_ENCRYPTED_FILENAME,
        MAX_SNIPPETS_FILE_BYTES,
    )?
    else {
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

/// Loads personal dictionary entries according to `mode`.
pub fn load_dictionary<K: KeyProvider>(
    config_dir: &Path,
    key_provider: Option<&K>,
    mode: VocabLoadMode,
) -> StoreResult<Vec<DictionaryEntry>> {
    match mode {
        VocabLoadMode::PlaintextOnly => load_dictionary_toml(config_dir),
        VocabLoadMode::EncryptedPreferred => {
            if let Some(kp) = key_provider {
                if let Some(entries) = load_dictionary_encrypted(config_dir, kp)? {
                    return Ok(entries);
                }
            } else if read_optional_private_file(
                config_dir,
                DICTIONARY_ENCRYPTED_FILENAME,
                MAX_DICTIONARY_FILE_BYTES,
            )?
            .is_some()
            {
                return Err(StoreError::MissingMasterKey);
            }
            load_dictionary_toml(config_dir)
        }
        VocabLoadMode::EncryptedOnly => {
            let kp = key_provider.ok_or(StoreError::MissingMasterKey)?;
            Ok(load_dictionary_encrypted(config_dir, kp)?.unwrap_or_default())
        }
    }
}

/// Loads Sentinel Snippet entries according to `mode`.
pub fn load_snippets<K: KeyProvider>(
    config_dir: &Path,
    key_provider: Option<&K>,
    mode: VocabLoadMode,
) -> StoreResult<Vec<SnippetEntry>> {
    match mode {
        VocabLoadMode::PlaintextOnly => load_snippets_toml(config_dir),
        VocabLoadMode::EncryptedPreferred => {
            if let Some(kp) = key_provider {
                if let Some(entries) = load_snippets_encrypted(config_dir, kp)? {
                    return Ok(entries);
                }
            } else if read_optional_private_file(
                config_dir,
                SNIPPETS_ENCRYPTED_FILENAME,
                MAX_SNIPPETS_FILE_BYTES,
            )?
            .is_some()
            {
                return Err(StoreError::MissingMasterKey);
            }
            load_snippets_toml(config_dir)
        }
        VocabLoadMode::EncryptedOnly => {
            let kp = key_provider.ok_or(StoreError::MissingMasterKey)?;
            Ok(load_snippets_encrypted(config_dir, kp)?.unwrap_or_default())
        }
    }
}

/// Reads an optional private `0600` file inside `config_dir` (`0700`, non-symlink, non-`/tmp`),
/// returning `Ok(None)` only when either `config_dir` or `filename` does not exist.
fn read_optional_private_file(
    config_dir: &Path,
    filename: &str,
    max_bytes: u64,
) -> StoreResult<Option<Zeroizing<Vec<u8>>>> {
    validate_non_tmp_dir(config_dir)?;
    match fs::symlink_metadata(config_dir) {
        Ok(_) => {}
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(StoreError::Io {
                context: "inspect vocab config directory",
                source,
            });
        }
    }

    match read_bounded_private(config_dir, Path::new(filename), max_bytes) {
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
