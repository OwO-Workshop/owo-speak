//! Encrypted-at-rest local Transcript Store (`*.owoe` + `index.enc`) and explicit manual export.

use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use owo_core::{
    KeyProvider, OwoError, atomic_write_private, decrypt_record, encrypt_record,
    ensure_private_dir, read_bounded_private, validate_safe_subpath,
};
use zeroize::Zeroizing;

use crate::error::{StoreError, StoreResult};
use crate::model::{
    INDEX_AAD_ID, INDEX_FILENAME, MAX_INDEX_FILE_BYTES, MAX_PAGE_LIMIT, MAX_TRANSCRIPT_FILE_BYTES,
    StoreIndex, StoredTranscript, TranscriptPage, TranscriptSummary, render_transcript_markdown,
    transcript_filename, validate_non_tmp_dir, validate_transcript_id,
};

/// Resolves the validated user home directory from `HOME`.
fn validated_home_dir() -> StoreResult<PathBuf> {
    let raw = env::var_os("HOME").ok_or_else(|| StoreError::EnvironmentError {
        var: "HOME",
        reason: "environment variable is unset".to_owned(),
    })?;
    if raw.is_empty() {
        return Err(StoreError::EnvironmentError {
            var: "HOME",
            reason: "environment variable is empty".to_owned(),
        });
    }
    let path = PathBuf::from(raw);
    if !path.is_absolute() {
        return Err(StoreError::EnvironmentError {
            var: "HOME",
            reason: "HOME must be an absolute path".to_owned(),
        });
    }
    validate_non_tmp_dir(&path)?;
    Ok(path)
}

/// Resolves `~/Library/Application Support/owo/speak`.
pub fn default_app_support_dir() -> StoreResult<PathBuf> {
    Ok(validated_home_dir()?
        .join("Library")
        .join("Application Support")
        .join("owo")
        .join("speak"))
}

/// Resolves `~/Library/Application Support/owo/speak/vault`.
pub fn default_vault_dir() -> StoreResult<PathBuf> {
    Ok(default_app_support_dir()?.join("vault"))
}

/// Resolves `~/Library/Application Support/owo/speak/vault/transcripts`.
pub fn default_transcript_store_dir() -> StoreResult<PathBuf> {
    Ok(default_vault_dir()?.join("transcripts"))
}

/// Resolves `~/Library/Application Support/owo/speak/control.sock`.
pub fn default_control_socket_path() -> StoreResult<PathBuf> {
    Ok(default_app_support_dir()?.join("control.sock"))
}

/// Resolves `~/.config/owo` (non-secret declarative configuration directory for `speak.toml`).
pub fn default_config_dir() -> StoreResult<PathBuf> {
    Ok(validated_home_dir()?.join(".config").join("owo"))
}

/// Standalone encrypted-at-rest Transcript Store backed by `owo-core` AEAD and `KeyProvider`.
pub struct TranscriptStore<K: KeyProvider> {
    root_dir: PathBuf,
    key_provider: K,
    io_lock: Mutex<()>,
}

impl<K: KeyProvider> TranscriptStore<K> {
    /// Opens or creates the encrypted store at `root_dir` (`0700`, non-symlink, non-`/tmp`).
    pub fn open(root_dir: impl AsRef<Path>, key_provider: K) -> StoreResult<Self> {
        let root_ref = root_dir.as_ref();
        validate_non_tmp_dir(root_ref)?;
        let canonical_root = ensure_private_dir(root_ref)?;
        validate_non_tmp_dir(&canonical_root)?;
        Ok(Self {
            root_dir: canonical_root,
            key_provider,
            io_lock: Mutex::new(()),
        })
    }

    /// Returns the canonical root directory of this store.
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Returns a reference to the injected [`KeyProvider`].
    pub fn key_provider(&self) -> &K {
        &self.key_provider
    }

    /// Validates, encrypts, and atomically persists `<id>.owoe` and `index.enc`.
    pub fn save(&self, transcript: &StoredTranscript) -> StoreResult<TranscriptSummary> {
        transcript.validate()?;

        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "TranscriptStore::save",
        })?;
        ensure_private_dir(&self.root_dir)?;

        let id = &transcript.record.record_id;
        let filename = transcript_filename(id)?;
        let summary = transcript.summary();

        let mut index = self.load_index_locked()?;
        index.upsert(summary.clone())?;

        let key = self.key_provider.get_or_create_key()?;

        let transcript_plaintext =
            Zeroizing::new(serde_json::to_vec(transcript).map_err(|err| {
                StoreError::Serialization {
                    context: "transcript record",
                    message: err.to_string(),
                }
            })?);
        let transcript_envelope = encrypt_record(&key, id, &transcript_plaintext)?;
        if (transcript_envelope.len() as u64) > MAX_TRANSCRIPT_FILE_BYTES {
            return Err(StoreError::LimitExceeded {
                field: "transcript_envelope",
                actual: transcript_envelope.len(),
                max: usize::try_from(MAX_TRANSCRIPT_FILE_BYTES).unwrap_or(usize::MAX),
            });
        }

        let index_envelope = encrypt_index(&key, &index)?;

        atomic_write_private(&self.root_dir, &filename, &transcript_envelope)?;
        atomic_write_private(&self.root_dir, INDEX_FILENAME, &index_envelope)?;

        Ok(summary)
    }

    /// Loads and authenticates `<id>.owoe`, returning `Ok(None)` when absent.
    ///
    /// Fails closed if a legacy `<id>.owot` record exists in the store directory.
    pub fn load(&self, id: &str) -> StoreResult<Option<StoredTranscript>> {
        validate_transcript_id(id)?;

        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "TranscriptStore::load",
        })?;

        let filename = transcript_filename(id)?;
        let envelope = match read_bounded_private(
            &self.root_dir,
            Path::new(&filename),
            MAX_TRANSCRIPT_FILE_BYTES,
        ) {
            Ok(bytes) => bytes,
            Err(OwoError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => {
                let legacy_name = format!("{id}.owot");
                let legacy_path = validate_safe_subpath(&self.root_dir, Path::new(&legacy_name))?;
                match fs::symlink_metadata(&legacy_path) {
                    Ok(_) => {
                        return Err(StoreError::Core(OwoError::InvalidEnvelope {
                            reason: "legacy .owot transcript is unsupported; migrate to owoe-v1 AES-256-GCM",
                        }));
                    }
                    Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
                    Err(source) => {
                        return Err(StoreError::Io {
                            context: "inspect legacy transcript file",
                            source,
                        });
                    }
                }
            }
            Err(err) => return Err(StoreError::Core(err)),
        };

        let key = self
            .key_provider
            .load_key()?
            .ok_or(StoreError::MissingMasterKey)?;
        let plaintext = decrypt_record(&key, id, &envelope)?;
        let transcript: StoredTranscript =
            serde_json::from_slice(plaintext.expose()).map_err(|err| {
                StoreError::Deserialization {
                    context: "transcript record",
                    message: err.to_string(),
                }
            })?;

        transcript.validate()?;
        if transcript.record.record_id != id {
            return Err(StoreError::RecordIdMismatch {
                expected: id.to_owned(),
                actual: transcript.record.record_id.clone(),
            });
        }

        Ok(Some(transcript))
    }

    /// Removes `<id>.owoe` and updates encrypted `index.enc`, returning `true` if it existed.
    pub fn delete(&self, id: &str) -> StoreResult<bool> {
        validate_transcript_id(id)?;

        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "TranscriptStore::delete",
        })?;
        ensure_private_dir(&self.root_dir)?;

        let filename = transcript_filename(id)?;
        let target_path = validate_safe_subpath(&self.root_dir, Path::new(&filename))?;

        let file_exists = match fs::symlink_metadata(&target_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(StoreError::Core(OwoError::SymlinkRejected {
                        path: target_path,
                    }));
                }
                if !meta.is_file() {
                    return Err(StoreError::Core(OwoError::UnsafePath {
                        reason: format!("expected regular file at `{}`", target_path.display()),
                    }));
                }
                true
            }
            Err(err) if err.kind() == ErrorKind::NotFound => false,
            Err(source) => {
                return Err(StoreError::Io {
                    context: "inspect transcript file before delete",
                    source,
                });
            }
        };

        let mut index = self.load_index_locked()?;
        let removed_from_index = index.remove(id);

        if !file_exists && !removed_from_index {
            return Ok(false);
        }

        let updated_index_envelope = if removed_from_index {
            let key = self
                .key_provider
                .load_key()?
                .ok_or(StoreError::MissingMasterKey)?;
            Some(encrypt_index(&key, &index)?)
        } else {
            None
        };

        if file_exists {
            fs::remove_file(&target_path).map_err(|source| StoreError::Io {
                context: "remove encrypted transcript file",
                source,
            })?;
        }

        if let Some(envelope) = updated_index_envelope {
            atomic_write_private(&self.root_dir, INDEX_FILENAME, &envelope)?;
        }

        Ok(true)
    }

    /// Returns a bounded page of transcript metadata summaries decrypted from `index.enc`.
    pub fn list(&self, offset: usize, limit: usize) -> StoreResult<TranscriptPage> {
        if limit == 0 || limit > MAX_PAGE_LIMIT {
            return Err(StoreError::InvalidPagination {
                reason: format!("limit {limit} must be in 1..={MAX_PAGE_LIMIT}"),
            });
        }

        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "TranscriptStore::list",
        })?;
        let index = self.load_index_locked()?;
        index.page(offset, limit)
    }

    /// Returns the total count of transcripts tracked in `index.enc`.
    pub fn transcript_count(&self) -> StoreResult<usize> {
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "TranscriptStore::transcript_count",
        })?;
        Ok(self.load_index_locked()?.entries.len())
    }

    /// Returns `(transcript_count, latest_updated_at_unix_ms)` from `index.enc` (`0` when empty).
    pub fn status_stats(&self) -> StoreResult<(usize, u64)> {
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "TranscriptStore::status_stats",
        })?;
        let index = self.load_index_locked()?;
        let latest = index
            .entries
            .iter()
            .map(|summary| summary.updated_at_unix_ms)
            .max()
            .unwrap_or(0);
        Ok((index.entries.len(), latest))
    }

    /// Explicitly exports a decrypted transcript as timestamped Markdown (`0600` atomic write).
    ///
    /// Never invoked automatically during `save`, `load`, `list`, or `delete`.
    pub fn export_markdown(
        &self,
        id: &str,
        dest_dir: &Path,
        filename: impl AsRef<Path>,
    ) -> StoreResult<PathBuf> {
        validate_transcript_id(id)?;
        validate_non_tmp_dir(dest_dir)?;

        let transcript = self
            .load(id)?
            .ok_or_else(|| StoreError::TranscriptNotFound { id: id.to_owned() })?;
        let rendered = render_transcript_markdown(&transcript);
        let written = atomic_write_private(dest_dir, filename.as_ref(), rendered.as_bytes())?;
        Ok(written)
    }

    /// Reads and decrypts `index.enc` while `io_lock` is held, returning an empty [`StoreIndex`]
    /// when no index file exists yet.
    fn load_index_locked(&self) -> StoreResult<StoreIndex> {
        let envelope = match read_bounded_private(
            &self.root_dir,
            Path::new(INDEX_FILENAME),
            MAX_INDEX_FILE_BYTES,
        ) {
            Ok(bytes) => bytes,
            Err(OwoError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => {
                return Ok(StoreIndex::default());
            }
            Err(err) => return Err(StoreError::Core(err)),
        };

        let key = self
            .key_provider
            .load_key()?
            .ok_or(StoreError::MissingMasterKey)?;
        let plaintext = decrypt_record(&key, INDEX_AAD_ID, &envelope)?;
        let index: StoreIndex = serde_json::from_slice(plaintext.expose()).map_err(|err| {
            StoreError::Deserialization {
                context: "store index",
                message: err.to_string(),
            }
        })?;
        index.validate()?;
        Ok(index)
    }
}

/// Serializes and encrypts `index` under [`INDEX_AAD_ID`], enforcing [`MAX_INDEX_FILE_BYTES`].
fn encrypt_index(key: &owo_core::MasterKey, index: &StoreIndex) -> StoreResult<Vec<u8>> {
    index.validate()?;
    let plaintext =
        Zeroizing::new(
            serde_json::to_vec(index).map_err(|err| StoreError::Serialization {
                context: "store index",
                message: err.to_string(),
            })?,
        );
    let envelope = encrypt_record(key, INDEX_AAD_ID, &plaintext)?;
    if (envelope.len() as u64) > MAX_INDEX_FILE_BYTES {
        return Err(StoreError::LimitExceeded {
            field: "index_envelope",
            actual: envelope.len(),
            max: usize::try_from(MAX_INDEX_FILE_BYTES).unwrap_or(usize::MAX),
        });
    }
    Ok(envelope)
}
