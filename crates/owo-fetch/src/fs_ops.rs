//! Fail-closed filesystem operations for `owo-fetch`:
//! - RAII `0600` `.part` staging inside an owned `0700` staging directory on the destination
//!   filesystem (never `/tmp`).
//! - Streaming exact `byte_size` enforcement (immediate abort on overrun or short EOF) and
//!   incremental SHA-256 verification.
//! - Safe `.tar` / `.tar.gz` extraction for `.mlmodelc` bundles (rejecting absolute paths, `..`,
//!   symlinks, hardlinks, special files, pickle filenames, file-count bombs, and decompression
//!   ceiling overflows).
//! - Deterministic directory-tree SHA-256 hashing for `.mlmodelc` verification and offline import.
//! - Atomic `rename(2)` installation and parent directory `sync_all()`.

use std::fs::{self, DirBuilder, File, OpenOptions, Permissions};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use flate2::read::GzDecoder;
use owo_core::{OwoError, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE, ensure_private_dir};
use serde::Serialize;
use sha2::{Digest, Sha256};
use tar::{Archive, EntryType};

use crate::error::{FetchError, FetchResult};
use crate::manifest::{ModelEntry, ModelFormat, ModelManifest};
use crate::paths;
use crate::policy;
use crate::transport::{ByteStreamSource, open_verified_download_stream};

/// Hidden staging directory created inside the destination directory (same filesystem, never `/tmp`).
pub const STAGING_DIR_NAME: &str = ".owo-staging";

/// Streaming I/O chunk size (64 KiB) for incremental SHA-256 hashing and file copies.
const STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// Maximum uncompressed archive extraction ceiling when a manifest entry does not specify
/// `extracted_byte_size` (4 GiB covers large `.mlmodelc` bundles while blocking zip bombs).
const DEFAULT_MAX_EXTRACTION_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Maximum total byte size accepted for an explicit `--allow-unpinned` offline import (16 GiB).
const MAX_UNPINNED_IMPORT_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Maximum allowed entry count inside a `.mlmodelc` archive bundle.
const MAX_ARCHIVE_FILES: usize = 4096;

/// Full 12-bit POSIX permission mask (`setuid`/`setgid`/`sticky` + `rwx` bits).
const POSIX_MODE_MASK: u32 = 0o7777;

/// Monotonic counter combined with PID + timestamp and hashed for collision-free staging names.
static STAGING_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Result of a completed `--download` or `--import` operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InstallReport {
    /// Installed model identifier.
    pub model_id: String,
    /// Installed final path inside `<dest>`.
    pub installed_path: PathBuf,
    /// Verified byte count of the installed artifact.
    pub byte_size: u64,
    /// Verified lowercase hex SHA-256 digest of the installed artifact.
    pub sha256: String,
    /// Whether `--allow-unpinned` bypassed manifest digest pinning.
    pub unpinned: bool,
    /// Explicit trust warning emitted when `unpinned` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trust_warning: Option<String>,
}

/// Verification status of a single model entry inside `<dir>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelVerifyStatus {
    /// Artifact is present, permissions are `0700`/`0600`, and size + SHA-256 match the manifest.
    Verified,
    /// Optional model is not installed (not an error).
    MissingOptional,
    /// Required model is missing, or installed artifact failed integrity/security checks.
    Failed,
}

/// Per-model verification entry returned by [`verify_models_dir`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VerifiedModelEntry {
    /// Canonical model identifier.
    pub id: String,
    /// Expected path inside the verified models directory.
    pub path: PathBuf,
    /// Whether the model is optional in the manifest.
    pub optional: bool,
    /// Verification outcome.
    pub status: ModelVerifyStatus,
    /// Observed byte size if present and readable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed_bytes: Option<u64>,
    /// Observed SHA-256 digest if computed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed_sha256: Option<String>,
    /// Failure explanation if `status == Failed`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Summary returned by a successful [`verify_models_dir`] call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VerifyReport {
    /// Canonicalized verified directory path.
    pub directory: PathBuf,
    /// Per-model verification results.
    pub models: Vec<VerifiedModelEntry>,
}

/// RAII drop guard that deletes an uncommitted `.part` file on drop.
///
/// Holds the `.part` path, or `None` once disarmed. A failed delete is logged, not raised.
struct PartFileGuard(Option<PathBuf>);

impl PartFileGuard {
    /// The guarded `.part` path; `None` once disarmed.
    fn path(&self) -> Option<&Path> {
        self.0.as_deref()
    }

    /// Forgets the path so drop deletes nothing; call once the file is renamed into place.
    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for PartFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take()
            && let Err(err) = fs::remove_file(&path)
            && err.kind() != ErrorKind::NotFound
        {
            eprintln!(
                "owo-fetch: failed to remove partial download {}: {err}",
                path.display()
            );
        }
    }
}

/// RAII drop guard that removes the `.owo-staging` root if empty when all inner guards drop.
///
/// Declared before the inner guards so it drops after them. A non-empty or missing root is
/// left alone; any other failure is logged.
struct EmptyStagingRootGuard(PathBuf);

impl Drop for EmptyStagingRootGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir(&self.0)
            && !matches!(
                err.kind(),
                ErrorKind::NotFound | ErrorKind::DirectoryNotEmpty
            )
        {
            eprintln!(
                "owo-fetch: failed to remove staging root {}: {err}",
                self.0.display()
            );
        }
    }
}

/// RAII drop guard that recursively deletes a staged directory on drop.
///
/// Holds the staged path, or `None` once disarmed. A failed delete is logged, not raised.
struct StagingDirGuard(Option<PathBuf>);

impl StagingDirGuard {
    /// The guarded staged directory; `None` once disarmed.
    fn path(&self) -> Option<&Path> {
        self.0.as_deref()
    }

    /// Forgets the path so drop deletes nothing; call once the bundle is renamed into place.
    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for StagingDirGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take()
            && let Err(err) = fs::remove_dir_all(&path)
            && err.kind() != ErrorKind::NotFound
        {
            eprintln!(
                "owo-fetch: failed to remove staged directory {}: {err}",
                path.display()
            );
        }
    }
}

/// Downloads a pinned model from `source`, verifies exact `byte_size` and streaming `SHA-256`
/// inside a `0600` `.part` file on the destination filesystem, safely extracts `.mlmodelc`
/// bundles if applicable, and atomically installs the verified artifact into `dest_dir`.
///
/// An archive is also checked against `extracted_byte_size`/`extracted_sha256` when the
/// manifest pins them, and an existing bundle is replaced atomically. Staged files are removed
/// on any failure. Fails on an unknown model, a non-HTTPS or unsafe URL, a bad destination, a
/// transport error, a size or SHA-256 mismatch, an unsafe archive entry, or a symlink at the
/// install path.
pub fn download_model(
    manifest: &ModelManifest,
    model_id: &str,
    dest_dir: &Path,
    source: &dyn ByteStreamSource,
) -> FetchResult<InstallReport> {
    let entry = manifest.find(model_id)?;
    let validated_url = policy::validate_download_url(&entry.url)?;

    let canonical_dest = paths::prepare_destination_dir(dest_dir)?;
    let staging_root = ensure_staging_root(&canonical_dest)?;
    let _staging_root_guard = EmptyStagingRootGuard(staging_root.clone());
    let mut stream = open_verified_download_stream(source, validated_url.as_str())?;

    let (part_file, mut part_guard) = create_staged_part_file(&staging_root, &entry.id)?;
    let (streamed_bytes, streamed_sha256) = stream_and_verify_exact(
        &mut stream,
        part_file,
        &entry.id,
        Some((entry.byte_size, entry.sha256.as_str())),
        entry.byte_size,
    )?;

    let final_path = canonical_dest.join(entry.installed_name());
    reject_existing_symlink(&final_path)?;

    if entry.is_archive_download() {
        let part_path = part_guard
            .path()
            .ok_or_else(|| FetchError::InvalidDestination {
                reason: "staged .part file missing before extraction".to_owned(),
            })?
            .to_path_buf();
        let is_gzip = validated_url.path().ends_with(".tar.gz");
        let extraction_limit = entry
            .extracted_byte_size
            .unwrap_or(DEFAULT_MAX_EXTRACTION_BYTES);

        let mut bundle_guard = create_staged_dir(&staging_root, &entry.id)?;
        let staged_bundle = bundle_guard
            .path()
            .ok_or_else(|| FetchError::InvalidDestination {
                reason: "staged bundle directory missing".to_owned(),
            })?
            .to_path_buf();

        let allow_coreml_blobs = entry.format == ModelFormat::Mlmodelc;
        extract_verified_archive_with_context(
            &part_path,
            is_gzip,
            &staged_bundle,
            extraction_limit,
            allow_coreml_blobs,
        )?;

        drop(part_guard);
        if entry.format == ModelFormat::MlxBundle {
            validate_mlx_bundle_required_files(&staged_bundle, &entry.id)?;
        }

        let (extracted_bytes, extracted_sha256) =
            hash_directory_tree_with_context(&staged_bundle, true, allow_coreml_blobs)?;
        if let (Some(expected_size), Some(expected_hash)) =
            (entry.extracted_byte_size, entry.extracted_sha256.as_deref())
        {
            if extracted_bytes > expected_size {
                return Err(FetchError::StreamOversized {
                    model_id: entry.id.clone(),
                    expected_bytes: expected_size,
                    observed_bytes: extracted_bytes,
                });
            }
            if extracted_bytes < expected_size {
                return Err(FetchError::StreamTruncated {
                    model_id: entry.id.clone(),
                    expected_bytes: expected_size,
                    observed_bytes: extracted_bytes,
                });
            }
            if extracted_sha256 != expected_hash {
                return Err(FetchError::ChecksumMismatch {
                    model_id: entry.id.clone(),
                    expected_sha256: expected_hash.to_owned(),
                    actual_sha256: extracted_sha256,
                });
            }
        }

        atomic_install_directory(&staged_bundle, &final_path, &staging_root, &canonical_dest)?;
        bundle_guard.disarm();

        Ok(InstallReport {
            model_id: entry.id.clone(),
            installed_path: final_path,
            byte_size: extracted_bytes,
            sha256: extracted_sha256,
            unpinned: false,
            trust_warning: None,
        })
    } else {
        let part_path = part_guard
            .path()
            .ok_or_else(|| FetchError::InvalidDestination {
                reason: "staged .part file missing before rename".to_owned(),
            })?
            .to_path_buf();

        fs::rename(&part_path, &final_path).map_err(|source| FetchError::Io {
            context: "atomic rename of verified model artifact",
            source,
        })?;
        part_guard.disarm();
        sync_directory(&canonical_dest)?;

        Ok(InstallReport {
            model_id: entry.id.clone(),
            installed_path: final_path,
            byte_size: streamed_bytes,
            sha256: streamed_sha256,
            unpinned: false,
            trust_warning: None,
        })
    }
}

/// Imports a model artifact 100% offline from a local file or `.mlmodelc` directory/archive.
///
/// Unconditionally enforces the pickle hard-ban, symlink rejection, and `0700`/`0600` private
/// permissions even when `allow_unpinned` is `true`.
///
/// Pinned imports must match the manifest size and SHA-256 exactly; unpinned ones are capped at
/// 16 GiB and the report carries a trust warning. Fails on an unknown model, a symlinked or
/// wrongly typed source, a pin mismatch, an unsafe bundle entry, or a bad destination.
pub fn import_local_model(
    manifest: &ModelManifest,
    model_id: &str,
    source_path: &Path,
    dest_dir: &Path,
    allow_unpinned: bool,
) -> FetchResult<InstallReport> {
    let entry = manifest.find(model_id)?;
    let normalized_source = paths::strip_trailing_slashes(source_path);

    // `PROG-064`: a banned pickle name fails before anything is opened or created.
    policy::reject_banned_pickle_filename(&normalized_source)?;

    let src_meta = fs::symlink_metadata(&normalized_source).map_err(|source| FetchError::Io {
        context: "inspect offline import source metadata",
        source,
    })?;
    if src_meta.file_type().is_symlink() {
        return Err(FetchError::Core(OwoError::SymlinkRejected {
            path: normalized_source,
        }));
    }

    let canonical_dest = paths::prepare_destination_dir(dest_dir)?;
    let staging_root = ensure_staging_root(&canonical_dest)?;
    let _staging_root_guard = EmptyStagingRootGuard(staging_root.clone());
    let final_path = canonical_dest.join(entry.installed_name());
    reject_existing_symlink(&final_path)?;

    match entry.format {
        ModelFormat::Safetensors | ModelFormat::Gguf => {
            if !src_meta.is_file() {
                return Err(FetchError::InvalidDestination {
                    reason: format!(
                        "import source `{}` must be a regular file for format `{}`",
                        normalized_source.display(),
                        entry.format
                    ),
                });
            }
            let mut src_file = open_regular_file_nofollow(&normalized_source)?;
            let (part_file, mut part_guard) = create_staged_part_file(&staging_root, &entry.id)?;
            let pinned = if allow_unpinned {
                None
            } else {
                Some((entry.byte_size, entry.sha256.as_str()))
            };
            let max_bytes = if allow_unpinned {
                MAX_UNPINNED_IMPORT_BYTES
            } else {
                entry.byte_size
            };

            let (bytes, sha256) =
                stream_and_verify_exact(&mut src_file, part_file, &entry.id, pinned, max_bytes)?;

            let part_path = part_guard
                .path()
                .ok_or_else(|| FetchError::InvalidDestination {
                    reason: "staged import .part file missing".to_owned(),
                })?
                .to_path_buf();
            fs::rename(&part_path, &final_path).map_err(|source| FetchError::Io {
                context: "atomic rename of imported model file",
                source,
            })?;
            part_guard.disarm();
            sync_directory(&canonical_dest)?;

            Ok(build_install_report(
                entry,
                final_path,
                bytes,
                sha256,
                allow_unpinned,
            ))
        }
        ModelFormat::Mlmodelc | ModelFormat::MlxBundle => {
            if src_meta.is_dir() {
                let mut bundle_guard = create_staged_dir(&staging_root, &entry.id)?;
                let staged_bundle = bundle_guard
                    .path()
                    .ok_or_else(|| FetchError::InvalidDestination {
                        reason: "staged import bundle directory missing".to_owned(),
                    })?
                    .to_path_buf();

                let max_bytes = if allow_unpinned {
                    MAX_UNPINNED_IMPORT_BYTES
                } else {
                    entry.expected_installed_pin().0
                };
                let allow_coreml_blobs = entry.format == ModelFormat::Mlmodelc;
                copy_directory_bundle_secure(
                    &normalized_source,
                    &staged_bundle,
                    &entry.id,
                    max_bytes,
                    allow_coreml_blobs,
                )?;
                if entry.format == ModelFormat::MlxBundle {
                    validate_mlx_bundle_required_files(&staged_bundle, &entry.id)?;
                }

                let (bytes, sha256) =
                    hash_directory_tree_with_context(&staged_bundle, true, allow_coreml_blobs)?;
                if !allow_unpinned {
                    let (expected_size, expected_hash) = entry.expected_installed_pin();
                    verify_exact_size_and_hash(
                        &entry.id,
                        bytes,
                        &sha256,
                        expected_size,
                        expected_hash,
                    )?;
                }

                atomic_install_directory(
                    &staged_bundle,
                    &final_path,
                    &staging_root,
                    &canonical_dest,
                )?;
                bundle_guard.disarm();

                Ok(build_install_report(
                    entry,
                    final_path,
                    bytes,
                    sha256,
                    allow_unpinned,
                ))
            } else if src_meta.is_file() {
                let source_name = normalized_source.to_string_lossy();
                let is_gzip = source_name.ends_with(".tar.gz");
                if !is_gzip && !source_name.ends_with(".tar") {
                    return Err(FetchError::InvalidDestination {
                        reason: format!(
                            "mlmodelc import source `{}` must be a .mlmodelc directory, .tar.gz, or .tar archive",
                            normalized_source.display()
                        ),
                    });
                }

                let mut src_file = open_regular_file_nofollow(&normalized_source)?;
                let (part_file, part_guard) = create_staged_part_file(&staging_root, &entry.id)?;
                let pinned = if allow_unpinned {
                    None
                } else {
                    Some((entry.byte_size, entry.sha256.as_str()))
                };
                let max_bytes = if allow_unpinned {
                    MAX_UNPINNED_IMPORT_BYTES
                } else {
                    entry.byte_size
                };
                stream_and_verify_exact(&mut src_file, part_file, &entry.id, pinned, max_bytes)?;

                let part_path = part_guard
                    .path()
                    .ok_or_else(|| FetchError::InvalidDestination {
                        reason: "staged archive .part file missing".to_owned(),
                    })?
                    .to_path_buf();
                let extraction_limit = if allow_unpinned {
                    MAX_UNPINNED_IMPORT_BYTES
                } else {
                    entry
                        .extracted_byte_size
                        .unwrap_or(DEFAULT_MAX_EXTRACTION_BYTES)
                };

                let mut bundle_guard = create_staged_dir(&staging_root, &entry.id)?;
                let staged_bundle = bundle_guard
                    .path()
                    .ok_or_else(|| FetchError::InvalidDestination {
                        reason: "staged archive bundle dir missing".to_owned(),
                    })?
                    .to_path_buf();
                let allow_coreml_blobs = entry.format == ModelFormat::Mlmodelc;
                extract_verified_archive_with_context(
                    &part_path,
                    is_gzip,
                    &staged_bundle,
                    extraction_limit,
                    allow_coreml_blobs,
                )?;
                drop(part_guard);
                if entry.format == ModelFormat::MlxBundle {
                    validate_mlx_bundle_required_files(&staged_bundle, &entry.id)?;
                }

                let (bytes, sha256) =
                    hash_directory_tree_with_context(&staged_bundle, true, allow_coreml_blobs)?;
                if !allow_unpinned
                    && let (Some(expected_size), Some(expected_hash)) =
                        (entry.extracted_byte_size, entry.extracted_sha256.as_deref())
                {
                    verify_exact_size_and_hash(
                        &entry.id,
                        bytes,
                        &sha256,
                        expected_size,
                        expected_hash,
                    )?;
                }

                atomic_install_directory(
                    &staged_bundle,
                    &final_path,
                    &staging_root,
                    &canonical_dest,
                )?;
                bundle_guard.disarm();

                Ok(build_install_report(
                    entry,
                    final_path,
                    bytes,
                    sha256,
                    allow_unpinned,
                ))
            } else {
                Err(FetchError::InvalidDestination {
                    reason: format!(
                        "import source `{}` is neither a regular file nor a directory",
                        source_path.display()
                    ),
                })
            }
        }
    }
}

/// Scans `dir` for installed models, rejecting symlinks, banned pickle files, insecure
/// permissions, size/SHA-256 mismatches, and missing required models.
///
/// Checks every manifest entry and collects every problem before failing, so one run lists them
/// all; a missing optional model is reported but not a failure. Fails with
/// [`FetchError::VerificationFailed`] listing every problem, or on an unreadable `dir`.
pub fn verify_models_dir(manifest: &ModelManifest, dir: &Path) -> FetchResult<VerifyReport> {
    let canonical_dir = paths::validate_existing_models_dir(dir)?;
    let mut failures = Vec::new();

    scan_dir_for_forbidden_entries(&canonical_dir, Path::new(""), &mut failures)?;

    let mut verified_models = Vec::with_capacity(manifest.models.len());
    for entry in &manifest.models {
        let target_path = canonical_dir.join(entry.installed_name());
        match fs::symlink_metadata(&target_path) {
            Err(err) if err.kind() == ErrorKind::NotFound => {
                if entry.optional {
                    verified_models.push(VerifiedModelEntry {
                        id: entry.id.clone(),
                        path: target_path,
                        optional: true,
                        status: ModelVerifyStatus::MissingOptional,
                        observed_bytes: None,
                        observed_sha256: None,
                        detail: None,
                    });
                } else {
                    let msg = format!(
                        "missing required model `{}` at `{}`",
                        entry.id,
                        target_path.display()
                    );
                    failures.push(msg.clone());
                    verified_models.push(VerifiedModelEntry {
                        id: entry.id.clone(),
                        path: target_path,
                        optional: false,
                        status: ModelVerifyStatus::Failed,
                        observed_bytes: None,
                        observed_sha256: None,
                        detail: Some(msg),
                    });
                }
            }
            Err(source) => {
                return Err(FetchError::Io {
                    context: "inspect installed model entry",
                    source,
                });
            }
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    let msg = format!(
                        "model `{}` at `{}` is a forbidden symlink",
                        entry.id,
                        target_path.display()
                    );
                    failures.push(msg.clone());
                    verified_models.push(VerifiedModelEntry {
                        id: entry.id.clone(),
                        path: target_path,
                        optional: entry.optional,
                        status: ModelVerifyStatus::Failed,
                        observed_bytes: None,
                        observed_sha256: None,
                        detail: Some(msg),
                    });
                    continue;
                }

                let (expected_size, expected_hash) = entry.expected_installed_pin();
                let check_result = match entry.format {
                    ModelFormat::Mlmodelc | ModelFormat::MlxBundle => {
                        if !meta.is_dir() {
                            Err(format!(
                                "model `{}` must be a `{}` directory bundle",
                                entry.id, entry.format
                            ))
                        } else {
                            let mode = meta.permissions().mode() & POSIX_MODE_MASK;
                            if mode != PRIVATE_DIR_MODE {
                                Err(format!(
                                    "model `{}` bundle dir has insecure mode {mode:#o} (expected 0o700)",
                                    entry.id
                                ))
                            } else if entry.format == ModelFormat::MlxBundle
                                && let Err(err) =
                                    validate_mlx_bundle_required_files(&target_path, &entry.id)
                            {
                                Err(err.to_string())
                            } else {
                                hash_directory_tree_with_context(
                                    &target_path,
                                    true,
                                    entry.format == ModelFormat::Mlmodelc,
                                )
                                .map_err(|err| err.to_string())
                            }
                        }
                    }
                    ModelFormat::Safetensors | ModelFormat::Gguf => {
                        if !meta.is_file() {
                            Err(format!("model `{}` must be a regular file", entry.id))
                        } else {
                            let mode = meta.permissions().mode() & POSIX_MODE_MASK;
                            if mode != PRIVATE_FILE_MODE {
                                Err(format!(
                                    "model `{}` file has insecure mode {mode:#o} (expected 0o600)",
                                    entry.id
                                ))
                            } else {
                                hash_regular_file(&target_path, expected_size)
                                    .map_err(|err| err.to_string())
                            }
                        }
                    }
                };

                match check_result {
                    Ok((observed_bytes, observed_sha256)) => {
                        if observed_bytes != expected_size {
                            let msg = format!(
                                "model `{}` size mismatch: observed {observed_bytes} bytes != expected {expected_size} bytes",
                                entry.id
                            );
                            failures.push(msg.clone());
                            verified_models.push(VerifiedModelEntry {
                                id: entry.id.clone(),
                                path: target_path,
                                optional: entry.optional,
                                status: ModelVerifyStatus::Failed,
                                observed_bytes: Some(observed_bytes),
                                observed_sha256: Some(observed_sha256),
                                detail: Some(msg),
                            });
                        } else if observed_sha256 != expected_hash {
                            let msg = format!(
                                "model `{}` SHA-256 mismatch: expected {expected_hash}, actual {observed_sha256}",
                                entry.id
                            );
                            failures.push(msg.clone());
                            verified_models.push(VerifiedModelEntry {
                                id: entry.id.clone(),
                                path: target_path,
                                optional: entry.optional,
                                status: ModelVerifyStatus::Failed,
                                observed_bytes: Some(observed_bytes),
                                observed_sha256: Some(observed_sha256),
                                detail: Some(msg),
                            });
                        } else {
                            verified_models.push(VerifiedModelEntry {
                                id: entry.id.clone(),
                                path: target_path,
                                optional: entry.optional,
                                status: ModelVerifyStatus::Verified,
                                observed_bytes: Some(observed_bytes),
                                observed_sha256: Some(observed_sha256),
                                detail: None,
                            });
                        }
                    }
                    Err(msg) => {
                        failures.push(msg.clone());
                        verified_models.push(VerifiedModelEntry {
                            id: entry.id.clone(),
                            path: target_path,
                            optional: entry.optional,
                            status: ModelVerifyStatus::Failed,
                            observed_bytes: None,
                            observed_sha256: None,
                            detail: Some(msg),
                        });
                    }
                }
            }
        }
    }

    if !failures.is_empty() {
        return Err(FetchError::VerificationFailed { failures });
    }

    Ok(VerifyReport {
        directory: canonical_dir,
        models: verified_models,
    })
}

/// Computes a deterministic `(total_bytes, lowercase_sha256_hex)` fingerprint for a directory tree,
/// rejecting symlinks, special files, banned pickle filenames, and (when `enforce_private_perms`)
/// any directory not `0700` or file not `0600`.
///
/// CoreML blob names are allowed only when `root` ends in `.mlmodelc`. Fails as
/// [`hash_directory_tree_with_context`] does.
pub fn hash_directory_tree(root: &Path, enforce_private_perms: bool) -> FetchResult<(u64, String)> {
    let allow_coreml_blobs = root
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mlmodelc"));
    hash_directory_tree_with_context(root, enforce_private_perms, allow_coreml_blobs)
}

/// Computes a deterministic `(total_bytes, lowercase_sha256_hex)` fingerprint with explicit
/// `.mlmodelc` CoreML binary blob context.
///
/// Hashes files in byte order of their `/`-joined relative path, each framed as
/// `F\0<path>\0<len LE>` then its bytes, so renames and moves change the digest. Fails on a
/// forbidden entry, a wrong mode, an I/O error, or a file that changes length mid-hash.
pub fn hash_directory_tree_with_context(
    root: &Path,
    enforce_private_perms: bool,
    allow_coreml_blobs: bool,
) -> FetchResult<(u64, String)> {
    let mut files = Vec::new();
    collect_directory_files(
        root,
        Path::new(""),
        enforce_private_perms,
        allow_coreml_blobs,
        &mut files,
    )?;
    files.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

    let mut hasher = Sha256::new();
    let mut total_bytes = 0_u64;
    let mut buf = [0_u8; STREAM_CHUNK_BYTES];

    for (rel_posix, abs_path) in files {
        let mut file = open_regular_file_nofollow(&abs_path)?;
        let meta = file.metadata().map_err(|source| FetchError::Io {
            context: "fstat bundle file during tree hashing",
            source,
        })?;
        let file_len = meta.len();

        hasher.update(b"F\0");
        hasher.update(rel_posix.as_bytes());
        hasher.update(b"\0");
        hasher.update(file_len.to_le_bytes());

        let mut file_read = 0_u64;
        loop {
            let n = file.read(&mut buf).map_err(|source| FetchError::Io {
                context: "read bundle file during tree hashing",
                source,
            })?;
            if n == 0 {
                break;
            }
            file_read = file_read.checked_add(n as u64).ok_or(
                FetchError::ArchiveExtractionLimitExceeded {
                    limit_bytes: u64::MAX,
                },
            )?;
            hasher.update(&buf[..n]);
        }
        if file_read != file_len {
            return Err(FetchError::Io {
                context: "file length changed concurrently during tree hashing",
                source: std::io::Error::other("concurrent file modification detected"),
            });
        }

        total_bytes = total_bytes.checked_add(file_len).ok_or(
            FetchError::ArchiveExtractionLimitExceeded {
                limit_bytes: u64::MAX,
            },
        )?;
    }

    Ok((total_bytes, encode_lower_hex(&hasher.finalize())))
}

/// Safely extracts a `.tar` or `.tar.gz` archive into an already-created `0700` `target_dir`,
/// enforcing path safety, regular/directory-only entry types, pickle hard-ban, file count ceiling,
/// and streaming uncompressed byte ceiling.
///
/// CoreML blob names stay banned. Returns the uncompressed bytes written; fails as
/// [`extract_verified_archive_with_context`] does.
pub fn extract_verified_archive(
    archive_path: &Path,
    is_gzip: bool,
    target_dir: &Path,
    max_uncompressed_bytes: u64,
) -> FetchResult<u64> {
    extract_verified_archive_with_context(
        archive_path,
        is_gzip,
        target_dir,
        max_uncompressed_bytes,
        false,
    )
}

/// Safely extracts a `.tar` or `.tar.gz` archive with explicit `.mlmodelc` CoreML binary blob
/// allowlist context (`coremldata.bin`, `weight.bin`).
///
/// Returns the uncompressed bytes written. Fails on a symlinked or non-regular archive, or as
/// the tar walk does: an unsafe path, a link or special entry, more than 4096 entries, or
/// more than `max_uncompressed_bytes`. Partial output is left for the caller's guard.
pub fn extract_verified_archive_with_context(
    archive_path: &Path,
    is_gzip: bool,
    target_dir: &Path,
    max_uncompressed_bytes: u64,
    allow_coreml_blobs: bool,
) -> FetchResult<u64> {
    let file = open_regular_file_nofollow(archive_path)?;
    if is_gzip {
        let decoder = GzDecoder::new(file);
        extract_tar_reader(
            decoder,
            target_dir,
            max_uncompressed_bytes,
            allow_coreml_blobs,
        )
    } else {
        extract_tar_reader(file, target_dir, max_uncompressed_bytes, allow_coreml_blobs)
    }
}

/// Unpacks tar entries from `reader` into `target_dir` as `0700` dirs and `0600` files.
///
/// A directory entry for the root `.` is skipped. Returns the total bytes written. Fails on an
/// unsafe or root-targeting file path, a symlink, hardlink, or other entry type, more than
/// [`MAX_ARCHIVE_FILES`] entries, more than `max_uncompressed_bytes`, or an I/O error.
fn extract_tar_reader<R: Read>(
    reader: R,
    target_dir: &Path,
    max_uncompressed_bytes: u64,
    allow_coreml_blobs: bool,
) -> FetchResult<u64> {
    let mut archive = Archive::new(reader);
    let entries = archive.entries().map_err(|source| FetchError::Io {
        context: "read tar archive entries",
        source,
    })?;

    let mut total_uncompressed = 0_u64;
    let mut entry_count = 0_usize;
    let mut buf = [0_u8; STREAM_CHUNK_BYTES];

    for entry_result in entries {
        let mut entry = entry_result.map_err(|source| FetchError::Io {
            context: "decode tar entry header",
            source,
        })?;
        entry_count += 1;
        if entry_count > MAX_ARCHIVE_FILES {
            return Err(FetchError::ArchiveFileCountExceeded {
                max_files: MAX_ARCHIVE_FILES,
            });
        }

        let entry_type = entry.header().entry_type();
        let raw_path = entry
            .path()
            .map_err(|source| FetchError::Io {
                context: "read tar entry path",
                source,
            })?
            .into_owned();

        match entry_type {
            EntryType::Directory => {
                let Some(clean_rel) =
                    policy::validate_archive_entry_path_for_bundle(&raw_path, allow_coreml_blobs)?
                else {
                    continue;
                };
                create_private_subdirs_under(target_dir, &clean_rel)?;
            }
            EntryType::Regular => {
                let Some(clean_rel) =
                    policy::validate_archive_entry_path_for_bundle(&raw_path, allow_coreml_blobs)?
                else {
                    return Err(FetchError::UnsafeArchiveEntry {
                        entry: raw_path.display().to_string(),
                        reason: "regular file entry cannot target archive root `.`".to_owned(),
                    });
                };
                if let Some(parent) = clean_rel.parent()
                    && !parent.as_os_str().is_empty()
                {
                    create_private_subdirs_under(target_dir, parent)?;
                }

                let dest_path = target_dir.join(&clean_rel);
                let mut out_file = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(PRIVATE_FILE_MODE)
                    .custom_flags(libc::O_NOFOLLOW)
                    .open(&dest_path)
                    .map_err(|source| FetchError::Io {
                        context: "create extracted private bundle file",
                        source,
                    })?;
                out_file
                    .set_permissions(Permissions::from_mode(PRIVATE_FILE_MODE))
                    .map_err(|source| FetchError::Io {
                        context: "chmod 0600 on extracted bundle file",
                        source,
                    })?;

                // Count bytes actually read, not the header's size: a lying header is a tar bomb.
                loop {
                    let n = entry.read(&mut buf).map_err(|source| FetchError::Io {
                        context: "read tar entry payload",
                        source,
                    })?;
                    if n == 0 {
                        break;
                    }
                    total_uncompressed = total_uncompressed.checked_add(n as u64).ok_or(
                        FetchError::ArchiveExtractionLimitExceeded {
                            limit_bytes: max_uncompressed_bytes,
                        },
                    )?;
                    if total_uncompressed > max_uncompressed_bytes {
                        return Err(FetchError::ArchiveExtractionLimitExceeded {
                            limit_bytes: max_uncompressed_bytes,
                        });
                    }
                    out_file
                        .write_all(&buf[..n])
                        .map_err(|source| FetchError::Io {
                            context: "write extracted bundle file",
                            source,
                        })?;
                }
                out_file.sync_all().map_err(|source| FetchError::Io {
                    context: "sync extracted bundle file",
                    source,
                })?;
            }
            EntryType::Symlink | EntryType::Link => {
                return Err(FetchError::UnsafeArchiveEntry {
                    entry: raw_path.display().to_string(),
                    reason: "symlinks and hardlinks are forbidden inside model archives".to_owned(),
                });
            }
            other => {
                return Err(FetchError::UnsafeArchiveEntry {
                    entry: raw_path.display().to_string(),
                    reason: format!("unsupported archive entry type `{other:?}`"),
                });
            }
        }
    }

    Ok(total_uncompressed)
}

/// Streams `reader` into `part_file`, hashing as it goes, then fsyncs the file.
///
/// Aborts as soon as more than `max_bytes` arrive. With `pinned`, the final size and SHA-256
/// must match exactly. Returns `(bytes, sha256_hex)`. Fails with `StreamOversized`,
/// `StreamTruncated`, `ChecksumMismatch`, or an I/O error.
fn stream_and_verify_exact<R: Read>(
    reader: &mut R,
    mut part_file: File,
    model_id: &str,
    pinned: Option<(u64, &str)>,
    max_bytes: u64,
) -> FetchResult<(u64, String)> {
    let mut hasher = Sha256::new();
    let mut total_bytes = 0_u64;
    let mut buf = [0_u8; STREAM_CHUNK_BYTES];

    loop {
        let n = reader.read(&mut buf).map_err(|source| FetchError::Io {
            context: "read model byte stream",
            source,
        })?;
        if n == 0 {
            break;
        }
        let next_total =
            total_bytes
                .checked_add(n as u64)
                .ok_or_else(|| FetchError::StreamOversized {
                    model_id: model_id.to_owned(),
                    expected_bytes: max_bytes,
                    observed_bytes: u64::MAX,
                })?;
        if next_total > max_bytes {
            return Err(FetchError::StreamOversized {
                model_id: model_id.to_owned(),
                expected_bytes: max_bytes,
                observed_bytes: next_total,
            });
        }
        part_file
            .write_all(&buf[..n])
            .map_err(|source| FetchError::Io {
                context: "write staged .part model file",
                source,
            })?;
        hasher.update(&buf[..n]);
        total_bytes = next_total;
    }

    let actual_sha256 = encode_lower_hex(&hasher.finalize());
    if let Some((expected_size, expected_hash)) = pinned {
        verify_exact_size_and_hash(
            model_id,
            total_bytes,
            &actual_sha256,
            expected_size,
            expected_hash,
        )?;
    }

    part_file.sync_all().map_err(|source| FetchError::Io {
        context: "sync staged .part model file",
        source,
    })?;

    Ok((total_bytes, actual_sha256))
}

/// Checks an observed size and digest against the pin. Fails with `StreamOversized`,
/// `StreamTruncated`, or `ChecksumMismatch`, checked in that order.
fn verify_exact_size_and_hash(
    model_id: &str,
    observed_bytes: u64,
    actual_sha256: &str,
    expected_bytes: u64,
    expected_sha256: &str,
) -> FetchResult<()> {
    if observed_bytes > expected_bytes {
        return Err(FetchError::StreamOversized {
            model_id: model_id.to_owned(),
            expected_bytes,
            observed_bytes,
        });
    }
    if observed_bytes < expected_bytes {
        return Err(FetchError::StreamTruncated {
            model_id: model_id.to_owned(),
            expected_bytes,
            observed_bytes,
        });
    }
    if actual_sha256 != expected_sha256 {
        return Err(FetchError::ChecksumMismatch {
            model_id: model_id.to_owned(),
            expected_sha256: expected_sha256.to_owned(),
            actual_sha256: actual_sha256.to_owned(),
        });
    }
    Ok(())
}

/// Hashes a regular file opened with `O_NOFOLLOW`, returning `(bytes, sha256_hex)`.
///
/// Fails with `StreamOversized` once the file is longer than `expected_size`, by `fstat` or by
/// bytes read; fails on a symlink, non-regular file, or I/O error. A short file is returned as is.
fn hash_regular_file(path: &Path, expected_size: u64) -> FetchResult<(u64, String)> {
    let mut file = open_regular_file_nofollow(path)?;
    let meta = file.metadata().map_err(|source| FetchError::Io {
        context: "fstat model file during verify",
        source,
    })?;
    if meta.len() > expected_size {
        return Err(FetchError::StreamOversized {
            model_id: path.display().to_string(),
            expected_bytes: expected_size,
            observed_bytes: meta.len(),
        });
    }

    // Cap reads at `expected_size + 1` so concurrently growing/tampered files fail fast.
    let read_cap = expected_size.saturating_add(1);
    let mut hasher = Sha256::new();
    let mut total_bytes = 0_u64;
    let mut buf = [0_u8; STREAM_CHUNK_BYTES];
    loop {
        let n = file.read(&mut buf).map_err(|source| FetchError::Io {
            context: "read model file during verify",
            source,
        })?;
        if n == 0 {
            break;
        }
        total_bytes =
            total_bytes
                .checked_add(n as u64)
                .ok_or_else(|| FetchError::StreamOversized {
                    model_id: path.display().to_string(),
                    expected_bytes: expected_size,
                    observed_bytes: u64::MAX,
                })?;
        if total_bytes >= read_cap {
            return Err(FetchError::StreamOversized {
                model_id: path.display().to_string(),
                expected_bytes: expected_size,
                observed_bytes: total_bytes,
            });
        }
        hasher.update(&buf[..n]);
    }
    Ok((total_bytes, encode_lower_hex(&hasher.finalize())))
}

/// Copies the bundle tree at `src_root` into `staged_dest` as `0700` dirs and `0600` files.
///
/// Returns the total bytes copied. Fails as [`copy_dir_recursive`] does.
fn copy_directory_bundle_secure(
    src_root: &Path,
    staged_dest: &Path,
    model_id: &str,
    max_total_bytes: u64,
    allow_coreml_blobs: bool,
) -> FetchResult<u64> {
    let mut total_bytes = 0_u64;
    let mut file_count = 0_usize;
    copy_dir_recursive(
        src_root,
        Path::new(""),
        staged_dest,
        model_id,
        max_total_bytes,
        allow_coreml_blobs,
        &mut total_bytes,
        &mut file_count,
    )?;
    Ok(total_bytes)
}

/// Copies directory `rel` under `src_root` into `staged_dest`, recursing into subdirectories.
///
/// `total_bytes` and `file_count` run across the whole tree. Fails on a banned pickle name, a
/// symlink or special file, more than [`MAX_ARCHIVE_FILES`] entries, more than
/// `max_total_bytes`, or an I/O error.
#[allow(clippy::too_many_arguments)]
fn copy_dir_recursive(
    src_root: &Path,
    rel: &Path,
    staged_dest: &Path,
    model_id: &str,
    max_total_bytes: u64,
    allow_coreml_blobs: bool,
    total_bytes: &mut u64,
    file_count: &mut usize,
) -> FetchResult<()> {
    let cur_src = if rel.as_os_str().is_empty() {
        src_root.to_path_buf()
    } else {
        src_root.join(rel)
    };

    let entries = fs::read_dir(&cur_src).map_err(|source| FetchError::Io {
        context: "read source .mlmodelc bundle directory",
        source,
    })?;

    let mut buf = [0_u8; STREAM_CHUNK_BYTES];
    for entry_res in entries {
        let entry = entry_res.map_err(|source| FetchError::Io {
            context: "iterate source .mlmodelc bundle entry",
            source,
        })?;
        let name = entry.file_name();
        let entry_rel = rel.join(&name);

        policy::reject_banned_pickle_relative_path_with_context(&entry_rel, allow_coreml_blobs)?;

        let entry_src = entry.path();
        let meta = fs::symlink_metadata(&entry_src).map_err(|source| FetchError::Io {
            context: "inspect source bundle entry metadata",
            source,
        })?;
        if meta.file_type().is_symlink() {
            return Err(FetchError::Core(OwoError::SymlinkRejected {
                path: entry_src,
            }));
        }

        *file_count += 1;
        if *file_count > MAX_ARCHIVE_FILES {
            return Err(FetchError::ArchiveFileCountExceeded {
                max_files: MAX_ARCHIVE_FILES,
            });
        }

        if meta.is_dir() {
            create_private_subdirs_under(staged_dest, &entry_rel)?;
            copy_dir_recursive(
                src_root,
                &entry_rel,
                staged_dest,
                model_id,
                max_total_bytes,
                allow_coreml_blobs,
                total_bytes,
                file_count,
            )?;
        } else if meta.is_file() {
            let mut src_file = open_regular_file_nofollow(&entry_src)?;
            let dest_file_path = staged_dest.join(&entry_rel);
            let mut dst_file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(PRIVATE_FILE_MODE)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&dest_file_path)
                .map_err(|source| FetchError::Io {
                    context: "create staged .mlmodelc bundle file",
                    source,
                })?;
            dst_file
                .set_permissions(Permissions::from_mode(PRIVATE_FILE_MODE))
                .map_err(|source| FetchError::Io {
                    context: "chmod 0600 on staged .mlmodelc bundle file",
                    source,
                })?;

            loop {
                let n = src_file.read(&mut buf).map_err(|source| FetchError::Io {
                    context: "read source .mlmodelc bundle file",
                    source,
                })?;
                if n == 0 {
                    break;
                }
                let next_total = total_bytes.checked_add(n as u64).ok_or_else(|| {
                    FetchError::StreamOversized {
                        model_id: model_id.to_owned(),
                        expected_bytes: max_total_bytes,
                        observed_bytes: u64::MAX,
                    }
                })?;
                if next_total > max_total_bytes {
                    return Err(FetchError::StreamOversized {
                        model_id: model_id.to_owned(),
                        expected_bytes: max_total_bytes,
                        observed_bytes: next_total,
                    });
                }
                *total_bytes = next_total;
                dst_file
                    .write_all(&buf[..n])
                    .map_err(|source| FetchError::Io {
                        context: "write staged .mlmodelc bundle file",
                        source,
                    })?;
            }
            dst_file.sync_all().map_err(|source| FetchError::Io {
                context: "sync staged .mlmodelc bundle file",
                source,
            })?;
        } else {
            return Err(FetchError::Core(OwoError::UnsafePath {
                reason: format!(
                    "special file `{}` is forbidden inside a .mlmodelc bundle",
                    entry_src.display()
                ),
            }));
        }
    }
    Ok(())
}

/// Appends `(relative posix path, absolute path)` for every regular file under `rel` to `out`.
///
/// Fails on a banned pickle name, a symlink or special file, a wrong mode when
/// `enforce_private_perms` (dirs `0700`, files `0600`), or an I/O error.
fn collect_directory_files(
    root: &Path,
    rel: &Path,
    enforce_private_perms: bool,
    allow_coreml_blobs: bool,
    out: &mut Vec<(String, PathBuf)>,
) -> FetchResult<()> {
    let cur = if rel.as_os_str().is_empty() {
        root.to_path_buf()
    } else {
        root.join(rel)
    };

    let entries = fs::read_dir(&cur).map_err(|source| FetchError::Io {
        context: "read bundle directory during tree walk",
        source,
    })?;

    for entry_res in entries {
        let entry = entry_res.map_err(|source| FetchError::Io {
            context: "iterate bundle directory during tree walk",
            source,
        })?;
        let name = entry.file_name();
        let entry_rel = rel.join(&name);
        policy::reject_banned_pickle_relative_path_with_context(&entry_rel, allow_coreml_blobs)?;

        let abs_path = entry.path();
        let meta = fs::symlink_metadata(&abs_path).map_err(|source| FetchError::Io {
            context: "inspect bundle entry metadata during tree walk",
            source,
        })?;
        if meta.file_type().is_symlink() {
            return Err(FetchError::Core(OwoError::SymlinkRejected {
                path: abs_path,
            }));
        }

        let mode = meta.permissions().mode() & POSIX_MODE_MASK;
        if meta.is_dir() {
            if enforce_private_perms && mode != PRIVATE_DIR_MODE {
                return Err(FetchError::Core(OwoError::InsecurePermissions {
                    path: abs_path,
                    mode,
                }));
            }
            collect_directory_files(
                root,
                &entry_rel,
                enforce_private_perms,
                allow_coreml_blobs,
                out,
            )?;
        } else if meta.is_file() {
            if enforce_private_perms && mode != PRIVATE_FILE_MODE {
                return Err(FetchError::Core(OwoError::InsecurePermissions {
                    path: abs_path,
                    mode,
                }));
            }
            let rel_posix = entry_rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push((rel_posix, abs_path));
        } else {
            return Err(FetchError::Core(OwoError::UnsafePath {
                reason: format!(
                    "special file `{}` is forbidden inside model bundle",
                    abs_path.display()
                ),
            }));
        }
    }
    Ok(())
}

/// Walks the tree under `rel`, pushing a message to `failures` for every banned pickle name,
/// symlink, or special file instead of stopping at the first. Symlinks are not followed.
///
/// Fails only on an I/O error.
fn scan_dir_for_forbidden_entries(
    root: &Path,
    rel: &Path,
    failures: &mut Vec<String>,
) -> FetchResult<()> {
    let cur = if rel.as_os_str().is_empty() {
        root.to_path_buf()
    } else {
        root.join(rel)
    };

    let entries = fs::read_dir(&cur).map_err(|source| FetchError::Io {
        context: "scan models directory entries",
        source,
    })?;

    for entry_res in entries {
        let entry = entry_res.map_err(|source| FetchError::Io {
            context: "iterate models directory during verify scan",
            source,
        })?;
        let name = entry.file_name();
        let entry_rel = rel.join(&name);
        let abs_path = entry.path();

        if let Err(err) = policy::reject_banned_pickle_relative_path(&entry_rel) {
            failures.push(err.to_string());
        }

        let meta = fs::symlink_metadata(&abs_path).map_err(|source| FetchError::Io {
            context: "inspect entry metadata during verify scan",
            source,
        })?;
        if meta.file_type().is_symlink() {
            failures.push(format!(
                "forbidden symlink detected at `{}`",
                abs_path.display()
            ));
            continue;
        }
        if meta.is_dir() {
            scan_dir_for_forbidden_entries(root, &entry_rel, failures)?;
        } else if !meta.is_file() {
            failures.push(format!(
                "forbidden non-regular file detected at `{}`",
                abs_path.display()
            ));
        }
    }
    Ok(())
}

/// Creates or validates the `0700` `.owo-staging` dir inside `canonical_dest`.
fn ensure_staging_root(canonical_dest: &Path) -> FetchResult<PathBuf> {
    let staging_root = canonical_dest.join(STAGING_DIR_NAME);
    Ok(ensure_private_dir(&staging_root)?)
}

/// Creates a fresh `0600` `.owo-<model>-<token>.part` in `staging_root` with `O_NOFOLLOW`,
/// returning it with a guard that deletes it on drop.
///
/// Fails when the file exists or cannot be created or chmodded.
fn create_staged_part_file(
    staging_root: &Path,
    model_id: &str,
) -> FetchResult<(File, PartFileGuard)> {
    let token = next_staging_token(model_id);
    let part_path = staging_root.join(format!(".owo-{model_id}-{token}.part"));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(PRIVATE_FILE_MODE)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&part_path)
        .map_err(|source| FetchError::Io {
            context: "create 0600 staged .part file",
            source,
        })?;

    // Guard before the chmod, so a chmod failure still deletes the file.
    let guard = PartFileGuard(Some(part_path));
    file.set_permissions(Permissions::from_mode(PRIVATE_FILE_MODE))
        .map_err(|source| FetchError::Io {
            context: "enforce 0600 permissions on staged .part file",
            source,
        })?;

    Ok((file, guard))
}

/// Creates a fresh `0700` `.owo-<model>-<token>.dir` in `staging_root`, guarded for deletion.
///
/// Fails when it exists or cannot be created or chmodded.
fn create_staged_dir(staging_root: &Path, model_id: &str) -> FetchResult<StagingDirGuard> {
    let token = next_staging_token(model_id);
    let staged_dir = staging_root.join(format!(".owo-{model_id}-{token}.dir"));
    let mut builder = DirBuilder::new();
    builder.mode(PRIVATE_DIR_MODE);
    builder
        .create(&staged_dir)
        .map_err(|source| FetchError::Io {
            context: "create 0700 staged bundle directory",
            source,
        })?;
    let guard = StagingDirGuard(Some(staged_dir.clone()));
    fs::set_permissions(&staged_dir, Permissions::from_mode(PRIVATE_DIR_MODE)).map_err(
        |source| FetchError::Io {
            context: "enforce 0700 permissions on staged bundle directory",
            source,
        },
    )?;
    Ok(guard)
}

/// Creates each missing directory along `rel` under `root` as `0700`, like `mkdir -p`.
///
/// Fails on a symlink or non-directory in the path, or an I/O error.
fn create_private_subdirs_under(root: &Path, rel: &Path) -> FetchResult<()> {
    let mut cur = root.to_path_buf();
    for component in rel.components() {
        cur.push(component.as_os_str());
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(FetchError::Core(OwoError::SymlinkRejected { path: cur }));
                }
                if !meta.is_dir() {
                    return Err(FetchError::Core(OwoError::UnsafePath {
                        reason: format!("expected directory at `{}`", cur.display()),
                    }));
                }
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {
                let mut builder = DirBuilder::new();
                builder.mode(PRIVATE_DIR_MODE);
                builder.create(&cur).map_err(|source| FetchError::Io {
                    context: "create private 0700 bundle subdirectory",
                    source,
                })?;
                fs::set_permissions(&cur, Permissions::from_mode(PRIVATE_DIR_MODE)).map_err(
                    |source| FetchError::Io {
                        context: "enforce 0700 on bundle subdirectory",
                        source,
                    },
                )?;
            }
            Err(source) => {
                return Err(FetchError::Io {
                    context: "inspect bundle subdirectory metadata",
                    source,
                });
            }
        }
    }
    Ok(())
}

/// Atomically installs `staged_bundle` onto `final_path`.
///
/// If an existing directory occupies `final_path`, moves the old directory aside inside
/// `staging_root`, renames `staged_bundle` into place, syncs `canonical_dest`, and removes the
/// backup (rolling back if the second rename fails).
fn atomic_install_directory(
    staged_bundle: &Path,
    final_path: &Path,
    staging_root: &Path,
    canonical_dest: &Path,
) -> FetchResult<()> {
    match fs::symlink_metadata(final_path) {
        Err(err) if err.kind() == ErrorKind::NotFound => {
            fs::rename(staged_bundle, final_path).map_err(|source| FetchError::Io {
                context: "atomic rename of staged .mlmodelc bundle",
                source,
            })?;
            sync_directory(canonical_dest)?;
            Ok(())
        }
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(FetchError::Core(OwoError::SymlinkRejected {
                    path: final_path.to_path_buf(),
                }));
            }
            let backup = staging_root.join(format!(
                ".owo-replace-backup-{}",
                next_staging_token("replace")
            ));
            fs::rename(final_path, &backup).map_err(|source| FetchError::Io {
                context: "move existing bundle aside for atomic replacement",
                source,
            })?;
            if let Err(rename_err) = fs::rename(staged_bundle, final_path) {
                // A failed restore leaves no model at `final_path`, so say where the old one is.
                if let Err(restore_err) = fs::rename(&backup, final_path) {
                    return Err(FetchError::Io {
                        context: "restore previous bundle after failed replacement",
                        source: std::io::Error::new(
                            restore_err.kind(),
                            format!(
                                "{restore_err}; previous bundle left at `{}`; replacement rename failed: {rename_err}",
                                backup.display()
                            ),
                        ),
                    });
                }
                return Err(FetchError::Io {
                    context: "atomic rename of replacement .mlmodelc bundle",
                    source: rename_err,
                });
            }
            // The new bundle is installed; a stale backup only wastes disk, so log, don't fail.
            if let Err(err) = if meta.is_dir() {
                fs::remove_dir_all(&backup)
            } else {
                fs::remove_file(&backup)
            } {
                eprintln!(
                    "owo-fetch: failed to remove replaced bundle backup {}: {err}",
                    backup.display()
                );
            }
            sync_directory(canonical_dest)?;
            Ok(())
        }
        Err(source) => Err(FetchError::Io {
            context: "inspect existing model destination",
            source,
        }),
    }
}

/// Fails with `SymlinkRejected` when `path` is a symlink; an absent path is fine.
fn reject_existing_symlink(path: &Path) -> FetchResult<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Err(FetchError::Core(OwoError::SymlinkRejected {
                path: path.to_path_buf(),
            }))
        }
        Ok(_) => Ok(()),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(source) => Err(FetchError::Io {
            context: "inspect final destination path",
            source,
        }),
    }
}

/// Opens `path` read-only with `O_NOFOLLOW | O_NONBLOCK` and checks it is a regular file.
///
/// `O_NONBLOCK` keeps a FIFO from hanging the open. Fails with `SymlinkRejected` on a symlink,
/// `UnsafePath` on a non-regular file, or an I/O error.
fn open_regular_file_nofollow(path: &Path) -> FetchResult<File> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .map_err(|source| {
            if source.raw_os_error() == Some(libc::ELOOP) {
                FetchError::Core(OwoError::SymlinkRejected {
                    path: path.to_path_buf(),
                })
            } else {
                FetchError::Io {
                    context: "open regular file with O_NOFOLLOW",
                    source,
                }
            }
        })?;
    let meta = file.metadata().map_err(|source| FetchError::Io {
        context: "fstat opened file",
        source,
    })?;
    if !meta.is_file() {
        return Err(FetchError::Core(OwoError::UnsafePath {
            reason: format!("`{}` is not a regular file", path.display()),
        }));
    }
    Ok(file)
}

/// Fsyncs directory `dir` so a rename into it is durable. Fails on an open or sync error.
fn sync_directory(dir: &Path) -> FetchResult<()> {
    let handle = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(dir)
        .map_err(|source| FetchError::Io {
            context: "open destination directory for sync",
            source,
        })?;
    handle.sync_all().map_err(|source| FetchError::Io {
        context: "sync destination directory metadata",
        source,
    })?;
    Ok(())
}

/// A 24-hex-char token unique to this process, call, and instant, for staging names.
///
/// Hashes PID, a counter, wall-clock nanos (`0` if the clock is before 1970), and `label`.
fn next_staging_token(label: &str) -> String {
    let seq = STAGING_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut hasher = Sha256::new();
    hasher.update(std::process::id().to_le_bytes());
    hasher.update(seq.to_le_bytes());
    hasher.update(nanos.to_le_bytes());
    hasher.update(label.as_bytes());
    let digest = hasher.finalize();
    encode_lower_hex(&digest[..12])
}

/// Checks an MLX bundle has `config.json`, `model.safetensors`, and `tokenizer.json` as
/// regular files. Fails with `InvalidDestination` naming the first missing or bad one.
fn validate_mlx_bundle_required_files(bundle_dir: &Path, model_id: &str) -> FetchResult<()> {
    for required in ["config.json", "model.safetensors", "tokenizer.json"] {
        let candidate = bundle_dir.join(required);
        let meta =
            fs::symlink_metadata(&candidate).map_err(|_| FetchError::InvalidDestination {
                reason: format!(
                    "mlx_bundle `{model_id}` is missing required file `{required}` in `{}`",
                    bundle_dir.display()
                ),
            })?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(FetchError::InvalidDestination {
                reason: format!(
                    "mlx_bundle `{model_id}` required entry `{required}` must be a regular file"
                ),
            });
        }
    }
    Ok(())
}

/// Builds an [`InstallReport`]; an `unpinned` import gets a trust warning with its size and digest.
fn build_install_report(
    entry: &ModelEntry,
    installed_path: PathBuf,
    byte_size: u64,
    sha256: String,
    unpinned: bool,
) -> InstallReport {
    let trust_warning = if unpinned {
        Some(format!(
            "WARNING: imported unpinned custom weights for `{}` (--allow-unpinned); manifest SHA-256 verification was bypassed. Observed size={byte_size} bytes, sha256={sha256}. Pickle ban and 0700/0600 permissions were still enforced.",
            entry.id
        ))
    } else {
        None
    };

    InstallReport {
        model_id: entry.id.clone(),
        installed_path,
        byte_size,
        sha256,
        unpinned,
        trust_warning,
    }
}

/// Encodes `bytes` as a lowercase hexadecimal string.
pub(crate) fn encode_lower_hex(bytes: &[u8]) -> String {
    const HEX_CHARS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX_CHARS[usize::from(b >> 4)] as char);
        out.push(HEX_CHARS[usize::from(b & 0x0F)] as char);
    }
    out
}

/// Lowercase hex SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    encode_lower_hex(&digest)
}
