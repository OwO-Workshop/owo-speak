//! Fail-closed filesystem primitives for OwO Speak.

use std::fs::{self, DirBuilder, File, OpenOptions, Permissions};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};

use crate::error::{OwoError, OwoResult};

/// Required POSIX mode for all private OwO Speak directories (`rwx------`).
pub const PRIVATE_DIR_MODE: u32 = 0o700;
/// Required POSIX mode for all private OwO Speak files and sockets (`rw-------`).
pub const PRIVATE_FILE_MODE: u32 = 0o600;
/// Bitmask detecting forbidden group- or world-writable directory permissions.
const FORBIDDEN_GROUP_WORLD_WRITE_MASK: u32 = 0o022;
/// Bitmask detecting any group or world permission bits on private files.
const FORBIDDEN_GROUP_WORLD_ANY_MASK: u32 = 0o077;
/// Random byte count used to generate unguessable temp filenames in owned staging dirs.
const TEMP_TOKEN_BYTES: usize = 16;

/// RAII staging file created at `0600` inside an owned `0700` directory.
/// Dropping before [`StagedPrivateFile::commit`] removes the temporary file so
/// interrupted or failed writes never leave stale artifacts behind.
#[derive(Debug)]
pub struct StagedPrivateFile {
    dir: PathBuf,
    file: Option<File>,
    temp_path: Option<PathBuf>,
}

impl StagedPrivateFile {
    /// Creates a new uniquely named `0600` temp file inside `dir` (never `/tmp`).
    pub fn create(dir: &Path) -> OwoResult<Self> {
        let canonical_dir = ensure_private_dir(dir)?;
        let token = generate_random_hex_token()?;
        let temp_path = canonical_dir.join(format!(".owo-tmp-{token}"));

        // Create exclusively with `O_NOFOLLOW` and mode `0600` inside the owned `0700` dir
        // so symlink races and predictable `/tmp` attacks are impossible.
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(PRIVATE_FILE_MODE)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&temp_path)
            .map_err(|source| OwoError::Io {
                context: "create staged private temp file",
                source,
            })?;

        // Explicitly enforce `0600` on the open fd regardless of process umask.
        file.set_permissions(Permissions::from_mode(PRIVATE_FILE_MODE))
            .map_err(|source| OwoError::Io {
                context: "set 0600 permissions on staged temp file",
                source,
            })?;

        Ok(Self {
            dir: canonical_dir,
            file: Some(file),
            temp_path: Some(temp_path),
        })
    }

    /// Returns the temporary file path while still staged.
    pub fn temp_path(&self) -> Option<&Path> {
        self.temp_path.as_deref()
    }

    /// Writes `bytes`, calls `sync_all()`, and atomically renames onto `filename` in `dir`.
    pub fn commit(mut self, filename: &Path, bytes: &[u8]) -> OwoResult<PathBuf> {
        if filename.components().count() != 1 {
            return Err(OwoError::UnsafePath {
                reason: "atomic write filename must be a single path component".to_owned(),
            });
        }
        let target_path = validate_safe_subpath(&self.dir, filename)?;

        // Refuse to overwrite an existing symlink at the destination.
        match fs::symlink_metadata(&target_path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(OwoError::SymlinkRejected { path: target_path });
            }
            Ok(_) => {}
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(source) => {
                return Err(OwoError::Io {
                    context: "inspect atomic write target",
                    source,
                });
            }
        }

        let mut file = self.file.take().ok_or_else(|| OwoError::UnsafePath {
            reason: "staged private file handle already consumed".to_owned(),
        })?;
        file.write_all(bytes).map_err(|source| OwoError::Io {
            context: "write staged private temp file",
            source,
        })?;
        file.sync_all().map_err(|source| OwoError::Io {
            context: "sync staged private temp file",
            source,
        })?;
        drop(file);

        let temp_path = self
            .temp_path
            .as_ref()
            .ok_or_else(|| OwoError::UnsafePath {
                reason: "staged private temp path missing".to_owned(),
            })?;
        fs::rename(temp_path, &target_path).map_err(|source| OwoError::Io {
            context: "atomic rename of staged private file",
            source,
        })?;

        // Disarm RAII cleanup only after `rename(2)` has atomically published the file.
        self.temp_path = None;

        // Flush parent directory metadata for crash durability on APFS.
        if let Ok(dir_handle) = File::open(&self.dir) {
            let _ = dir_handle.sync_all();
        }

        Ok(target_path)
    }
}

impl Drop for StagedPrivateFile {
    fn drop(&mut self) {
        // Close the file descriptor before unlinking the temporary path.
        drop(self.file.take());
        if let Some(path) = self.temp_path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

/// Ensures `path` exists as a non-symlink directory with mode `0700` owned by the current user.
///
/// Fails closed with [`OwoError::SymlinkRejected`] if `path` is a symlink, or
/// [`OwoError::InsecurePermissions`] if an existing directory is group- or world-writable
/// (`mode & 0o022 != 0`) or owned by another UID.
pub fn ensure_private_dir(path: &Path) -> OwoResult<PathBuf> {
    let raw = path.as_os_str().as_encoded_bytes();
    if raw.is_empty() {
        return Err(OwoError::UnsafePath {
            reason: "directory path must not be empty".to_owned(),
        });
    }
    if raw.contains(&0) {
        return Err(OwoError::UnsafePath {
            reason: "directory path must not contain NUL bytes".to_owned(),
        });
    }

    match fs::symlink_metadata(path) {
        Ok(meta) => {
            verify_existing_private_dir(path, &meta, true)?;
            fs::canonicalize(path).map_err(|source| OwoError::Io {
                context: "canonicalize private directory",
                source,
            })
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            create_missing_private_dirs(path)?;
            let meta = fs::symlink_metadata(path).map_err(|source| OwoError::Io {
                context: "stat created private directory",
                source,
            })?;
            verify_existing_private_dir(path, &meta, true)?;
            fs::canonicalize(path).map_err(|source| OwoError::Io {
                context: "canonicalize created private directory",
                source,
            })
        }
        Err(source) => Err(OwoError::Io {
            context: "inspect private directory metadata",
            source,
        }),
    }
}

/// Validates that relative path `rel` contains no NULs, control chars, `..`, or symlink escapes,
/// and stays strictly contained inside `root`.
pub fn validate_safe_subpath(root: &Path, rel: &Path) -> OwoResult<PathBuf> {
    let raw = rel.as_os_str().as_encoded_bytes();
    if raw.is_empty() {
        return Err(OwoError::UnsafePath {
            reason: "relative subpath must not be empty".to_owned(),
        });
    }
    if raw.iter().any(|&b| b <= 0x1F || b == 0x7F) {
        return Err(OwoError::UnsafePath {
            reason: "relative subpath must not contain NUL or control characters".to_owned(),
        });
    }
    if rel.is_absolute() {
        return Err(OwoError::UnsafePath {
            reason: "subpath must be relative to root".to_owned(),
        });
    }

    let mut normal_parts = Vec::new();
    for component in rel.components() {
        match component {
            Component::Normal(part) => normal_parts.push(part),
            Component::ParentDir => {
                return Err(OwoError::UnsafePath {
                    reason: "subpath must not contain `..` traversal components".to_owned(),
                });
            }
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {
                return Err(OwoError::UnsafePath {
                    reason: "subpath must contain only normal relative path segments".to_owned(),
                });
            }
        }
    }
    if normal_parts.is_empty() {
        return Err(OwoError::UnsafePath {
            reason: "subpath must contain at least one path segment".to_owned(),
        });
    }

    let root_meta = fs::symlink_metadata(root).map_err(|source| OwoError::Io {
        context: "inspect root directory",
        source,
    })?;
    if root_meta.file_type().is_symlink() {
        return Err(OwoError::SymlinkRejected {
            path: root.to_path_buf(),
        });
    }
    if !root_meta.is_dir() {
        return Err(OwoError::UnsafePath {
            reason: "root path is not a directory".to_owned(),
        });
    }

    let canonical_root = fs::canonicalize(root).map_err(|source| OwoError::Io {
        context: "canonicalize root directory",
        source,
    })?;

    // Walk component-by-component to detect intermediate symlinks before canonicalization.
    let mut current = canonical_root.clone();
    let mut existing_prefix = true;
    for part in normal_parts {
        current.push(part);
        if existing_prefix {
            match fs::symlink_metadata(&current) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(OwoError::SymlinkRejected { path: current });
                    }
                    let canonical_cur =
                        fs::canonicalize(&current).map_err(|source| OwoError::Io {
                            context: "canonicalize subpath component",
                            source,
                        })?;
                    if !canonical_cur.starts_with(&canonical_root) {
                        return Err(OwoError::PathEscapesRoot {
                            path: canonical_cur,
                            root: canonical_root,
                        });
                    }
                }
                Err(err) if err.kind() == ErrorKind::NotFound => {
                    existing_prefix = false;
                }
                Err(source) => {
                    return Err(OwoError::Io {
                        context: "inspect subpath component",
                        source,
                    });
                }
            }
        }
    }

    if !current.starts_with(&canonical_root) {
        return Err(OwoError::PathEscapesRoot {
            path: current,
            root: canonical_root,
        });
    }

    Ok(current)
}

/// Atomically writes `bytes` to `filename` inside private `0700` `dir` via a `0600`
/// same-filesystem temp file, `sync_all()`, and `rename(2)`.
pub fn atomic_write_private(
    dir: &Path,
    filename: impl AsRef<Path>,
    bytes: &[u8],
) -> OwoResult<PathBuf> {
    let staged = StagedPrivateFile::create(dir)?;
    staged.commit(filename.as_ref(), bytes)
}

/// Reads a private file at `rel` inside `root`, refusing symlinks and insecure permissions,
/// and enforcing `max_bytes` before allocating the read buffer.
pub fn read_bounded_private(root: &Path, rel: &Path, max_bytes: u64) -> OwoResult<Vec<u8>> {
    let root_meta = fs::symlink_metadata(root).map_err(|source| OwoError::Io {
        context: "inspect private read root",
        source,
    })?;
    verify_existing_private_dir(root, &root_meta, false)?;

    let target_path = validate_safe_subpath(root, rel)?;

    // Open with `O_NOFOLLOW` to close the TOCTOU window between symlink validation and `open`.
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&target_path)
        .map_err(|source| {
            if source.raw_os_error() == Some(libc::ELOOP) {
                OwoError::SymlinkRejected {
                    path: target_path.clone(),
                }
            } else {
                OwoError::Io {
                    context: "open private file for bounded read",
                    source,
                }
            }
        })?;

    // Inspect the open file descriptor (`fstat`) so permission/size checks are race-free.
    let meta = file.metadata().map_err(|source| OwoError::Io {
        context: "fstat private file",
        source,
    })?;
    if !meta.is_file() {
        return Err(OwoError::UnsafePath {
            reason: "target path is not a regular file".to_owned(),
        });
    }

    let mode = meta.permissions().mode() & 0o7777;
    if meta.uid() != current_euid() || (mode & FORBIDDEN_GROUP_WORLD_ANY_MASK) != 0 {
        return Err(OwoError::InsecurePermissions {
            path: target_path,
            mode,
        });
    }

    let file_len = meta.len();
    if file_len > max_bytes {
        return Err(OwoError::PayloadTooLarge {
            actual_bytes: file_len,
            max_bytes,
        });
    }

    let initial_cap = usize::try_from(file_len).map_err(|_| OwoError::PayloadTooLarge {
        actual_bytes: file_len,
        max_bytes,
    })?;
    let read_limit = max_bytes
        .checked_add(1)
        .ok_or(OwoError::ArithmeticOverflow {
            context: "bounded read ceiling",
        })?;

    let mut buf = Vec::with_capacity(initial_cap);
    file.take(read_limit)
        .read_to_end(&mut buf)
        .map_err(|source| OwoError::Io {
            context: "read bounded private file",
            source,
        })?;

    if (buf.len() as u64) > max_bytes {
        return Err(OwoError::PayloadTooLarge {
            actual_bytes: buf.len() as u64,
            max_bytes,
        });
    }

    Ok(buf)
}

/// Validates an existing directory's type, ownership, and POSIX mode.
/// Fails closed if `mode & 0o022 != 0` or owned by another UID; optionally tightens to `0700`.
fn verify_existing_private_dir(
    path: &Path,
    meta: &fs::Metadata,
    tighten_to_0700: bool,
) -> OwoResult<()> {
    if meta.file_type().is_symlink() {
        return Err(OwoError::SymlinkRejected {
            path: path.to_path_buf(),
        });
    }
    if !meta.is_dir() {
        return Err(OwoError::UnsafePath {
            reason: format!("expected directory at `{}`", path.display()),
        });
    }
    let mode = meta.permissions().mode() & 0o7777;
    if meta.uid() != current_euid() || (mode & FORBIDDEN_GROUP_WORLD_WRITE_MASK) != 0 {
        return Err(OwoError::InsecurePermissions {
            path: path.to_path_buf(),
            mode,
        });
    }
    if tighten_to_0700 && mode != PRIVATE_DIR_MODE {
        fs::set_permissions(path, Permissions::from_mode(PRIVATE_DIR_MODE)).map_err(|source| {
            OwoError::Io {
                context: "tighten private directory permissions to 0700",
                source,
            }
        })?;
    }
    Ok(())
}

/// Creates each missing leaf directory component with mode `0700`.
fn create_missing_private_dirs(path: &Path) -> OwoResult<()> {
    let mut missing_stack = Vec::new();
    let mut probe = path;
    while !probe.exists() {
        missing_stack.push(probe.to_path_buf());
        match probe.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => probe = parent,
            _ => break,
        }
    }

    let mut builder = DirBuilder::new();
    builder.mode(PRIVATE_DIR_MODE);

    for dir in missing_stack.into_iter().rev() {
        match builder.create(&dir) {
            Ok(()) => {}
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
            Err(source) => {
                return Err(OwoError::Io {
                    context: "create private 0700 directory",
                    source,
                });
            }
        }
        fs::set_permissions(&dir, Permissions::from_mode(PRIVATE_DIR_MODE)).map_err(|source| {
            OwoError::Io {
                context: "enforce 0700 mode on created directory",
                source,
            }
        })?;
    }
    Ok(())
}

/// Returns the process effective UID via `geteuid(2)`.
fn current_euid() -> u32 {
    // SAFETY: `geteuid` takes no arguments, has no preconditions, and never fails.
    unsafe { libc::geteuid() }
}

/// Generates a 32-character lowercase hexadecimal CSPRNG token for temporary filenames.
fn generate_random_hex_token() -> OwoResult<String> {
    let mut raw = [0_u8; TEMP_TOKEN_BYTES];
    getrandom::fill(&mut raw).map_err(|err| OwoError::RandomGenerationFailed {
        code: err.raw_os_error().unwrap_or(0) as u32,
    })?;
    let mut hex = String::with_capacity(TEMP_TOKEN_BYTES * 2);
    const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
    for byte in raw {
        hex.push(HEX_DIGITS[usize::from(byte >> 4)] as char);
        hex.push(HEX_DIGITS[usize::from(byte & 0x0F)] as char);
    }
    Ok(hex)
}
