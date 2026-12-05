//! Fail-closed filesystem primitives for OwO Speak.

use std::ffi::{CString, OsStr};
use std::fs::{self, DirBuilder, File, OpenOptions, Permissions};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd};
use std::path::{Component, Path, PathBuf};

use crate::crypto::fill_random;
use crate::domain::{ASCII_CONTROL_MAX, ASCII_DEL};
use crate::error::{OwoError, OwoResult};

/// Required POSIX mode for all private OwO Speak directories (`rwx------`).
pub const PRIVATE_DIR_MODE: u32 = 0o700;
/// Required POSIX mode for all private OwO Speak files and sockets (`rw-------`).
pub const PRIVATE_FILE_MODE: u32 = 0o600;
/// Models dir relative to the real `$HOME`, inside the sandboxed `owo-core.xpc` container (the
/// one place it can read and issue `com.apple.aned.read-only` for).
pub const DEFAULT_XPC_MODELS_REL: &str = "Library/Containers/dev.constdecimalserrno.owo-speak.core/Data/Library/Application Support/owo-speak/models";
/// Full 12-bit POSIX permission mask (`setuid`/`setgid`/`sticky` + `rwx` for user/group/other).
const POSIX_MODE_MASK: u32 = 0o7777;
/// Bitmask detecting forbidden group- or world-writable directory permissions (`----w--w-`).
const FORBIDDEN_GROUP_WORLD_WRITE_MASK: u32 = 0o022;
/// Bitmask detecting any group, world, or special (`setuid`/`setgid`/`sticky`) mode bits on files.
const FORBIDDEN_PRIVATE_FILE_BITS: u32 = 0o7077;
/// Random byte count used for unguessable staging temp filenames (128 bits = 32 hex chars).
const TEMP_TOKEN_BYTES: usize = 16;
/// Initial pre-allocation ceiling (64 KiB) for bounded reads to avoid sparse-file OOM spikes.
const INITIAL_READ_CAPACITY_CAP: usize = 64 * 1024;

/// RAII drop guard that removes an uncommitted staging file from disk.
///
/// Holds the temp path while armed and `None` once disarmed; dropping an armed guard unlinks the
/// file and logs (never panics on) any failure other than `NotFound`.
#[derive(Debug)]
struct TempPathGuard(Option<PathBuf>);

impl TempPathGuard {
    /// Path of the pending temp file, or `None` once disarmed.
    fn path(&self) -> Option<&Path> {
        self.0.as_deref()
    }

    /// Stops the guard from deleting the file; called once `rename(2)` has published it.
    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for TempPathGuard {
    /// Unlinks the temp file if still armed; a removal error other than `NotFound` goes to
    /// stderr, since `drop` cannot return it.
    fn drop(&mut self) {
        if let Some(path) = self.0.take()
            && let Err(err) = fs::remove_file(&path)
            && err.kind() != ErrorKind::NotFound
        {
            eprintln!(
                "owo-core: failed to remove temp file {}: {err}",
                path.display()
            );
        }
    }
}

/// RAII staging file created at `0600` inside an owned `0700` directory.
/// Dropping before [`StagedPrivateFile::commit`] closes the handle and removes the temp file
/// so interrupted or failed writes never leave stale artifacts behind.
#[derive(Debug)]
pub struct StagedPrivateFile {
    /// The owned `0700` directory the temp file lives in; `commit` publishes into it.
    dir: PathBuf,
    /// The open staging fd. Declared before `guard` so Rust drops it (closing the fd) before
    /// `guard` unlinks the file.
    file: File,
    /// Removes the temp file on drop unless disarmed.
    guard: TempPathGuard,
}

impl StagedPrivateFile {
    /// Creates a new uniquely named `0600` temp file (`.owo-tmp-<32 hex>`) inside `dir` (never
    /// `/tmp`), creating or tightening `dir` to `0700` first via [`ensure_private_dir`].
    ///
    /// Fails when `dir` is unsafe (see [`ensure_private_dir`]), the CSPRNG fails, or the file
    /// cannot be created or chmodded; a file created before the failure is removed.
    pub fn create(dir: &Path) -> OwoResult<Self> {
        let canonical_dir = ensure_private_dir(dir)?;
        let token = generate_random_hex_token()?;
        let temp_path = canonical_dir.join(format!(".owo-tmp-{token}"));

        // `create_new` + `O_NOFOLLOW` in an owned `0700` dir: blocks symlink races and the
        // predictable-name `/tmp` attack.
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

        // Guard armed before `set_permissions` so its failure cannot leak the temp file.
        let staged = Self {
            dir: canonical_dir,
            file,
            guard: TempPathGuard(Some(temp_path)),
        };

        // `fchmod` on the fd: `mode()` above is masked by the process umask.
        staged
            .file
            .set_permissions(Permissions::from_mode(PRIVATE_FILE_MODE))
            .map_err(|source| OwoError::Io {
                context: "set 0600 permissions on staged temp file",
                source,
            })?;

        Ok(staged)
    }

    /// Returns the temporary file path while still staged (always `Some` before `commit`).
    pub fn temp_path(&self) -> Option<&Path> {
        self.guard.path()
    }

    /// Writes `bytes`, calls `sync_all()`, and atomically renames onto `filename` in `dir`,
    /// then fsyncs `dir`. Returns the published path.
    ///
    /// `filename` must be one normal path component. Fails with [`OwoError::UnsafePath`] or
    /// [`OwoError::SymlinkRejected`] on a bad name or a symlink already at the target, or
    /// [`OwoError::Io`] on a write, sync, or rename error; on any failure before the rename the
    /// temp file is removed and the target is untouched.
    pub fn commit(mut self, filename: &Path, bytes: &[u8]) -> OwoResult<PathBuf> {
        validate_single_filename(filename)?;
        // `validate_safe_subpath` also rejects an existing symlink at `target_path`.
        let target_path = validate_safe_subpath(&self.dir, filename)?;

        self.file.write_all(bytes).map_err(|source| OwoError::Io {
            context: "write staged private temp file",
            source,
        })?;
        self.file.sync_all().map_err(|source| OwoError::Io {
            context: "sync staged private temp file",
            source,
        })?;

        let Self {
            dir,
            file,
            mut guard,
        } = self;
        drop(file);

        let temp_path = guard.path().ok_or_else(|| OwoError::UnsafePath {
            reason: "staged private temp path missing".to_owned(),
        })?;
        fs::rename(temp_path, &target_path).map_err(|source| OwoError::Io {
            context: "atomic rename of staged private file",
            source,
        })?;

        guard.disarm();

        // Fsync the dir so the rename survives a crash on APFS.
        let dir_handle = open_dir_nofollow(&dir)?;
        dir_handle.sync_all().map_err(|source| OwoError::Io {
            context: "sync parent private directory",
            source,
        })?;

        Ok(target_path)
    }
}

/// Ensures `path` exists as a non-symlink directory with mode `0700` owned by the current user.
///
/// Fails closed with [`OwoError::SymlinkRejected`] if `path` (or any created parent component)
/// is a symlink, [`OwoError::UnsafePath`] on traversal/control characters, or
/// [`OwoError::InsecurePermissions`] if an existing directory is group- or world-writable
/// (`mode & 0o022 != 0`) or owned by another UID.
pub fn ensure_private_dir(path: &Path) -> OwoResult<PathBuf> {
    validate_dir_path_lexical(path)?;
    let normalized = strip_trailing_slashes(path);

    match fs::symlink_metadata(&normalized) {
        Ok(_) => {
            let dir_fd = open_dir_nofollow(&normalized)?;
            verify_dir_fd(&normalized, &dir_fd, true)?;
            fs::canonicalize(&normalized).map_err(|source| OwoError::Io {
                context: "canonicalize private directory",
                source,
            })
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            create_missing_private_dirs(&normalized)?;
            let dir_fd = open_dir_nofollow(&normalized)?;
            verify_dir_fd(&normalized, &dir_fd, true)?;
            fs::canonicalize(&normalized).map_err(|source| OwoError::Io {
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
/// and stays strictly contained inside `root`. Returns `canonical(root)/rel`.
///
/// Only the existing prefix of `rel` is checked on disk; components past the first missing one
/// are lexical only. Fails with [`OwoError::UnsafePath`] on a bad `rel`,
/// [`OwoError::SymlinkRejected`] on a symlink `root` or component, [`OwoError::PathEscapesRoot`]
/// if a component resolves outside `root`, or [`OwoError::Io`] on a stat error.
pub fn validate_safe_subpath(root: &Path, rel: &Path) -> OwoResult<PathBuf> {
    let normal_parts = extract_safe_relative_parts(rel)?;
    let normalized_root = strip_trailing_slashes(root);
    let _root_fd = open_dir_nofollow(&normalized_root)?;

    let canonical_root = fs::canonicalize(&normalized_root).map_err(|source| OwoError::Io {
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

    Ok(current)
}

/// Atomically writes `bytes` to `filename` inside private `0700` `dir` via a `0600`
/// same-filesystem temp file, `sync_all()`, and `rename(2)`. Returns the published path.
///
/// Creates `dir` at `0700` if missing. Fails as [`StagedPrivateFile::create`] and
/// [`StagedPrivateFile::commit`] do; a bad `filename` fails before anything touches disk.
pub fn atomic_write_private(
    dir: &Path,
    filename: impl AsRef<Path>,
    bytes: &[u8],
) -> OwoResult<PathBuf> {
    let filename = filename.as_ref();
    // Validate `filename` before any directory creation or staging side effects (`PROG-064`).
    validate_single_filename(filename)?;
    let staged = StagedPrivateFile::create(dir)?;
    staged.commit(filename, bytes)
}

/// Reads a private file at `rel` inside `root`, refusing symlinks, FIFOs, and insecure
/// permissions, and enforcing `max_bytes` before allocating the read buffer.
///
/// Fails with [`OwoError::UnsafePath`] on a bad `rel` or a non-regular file,
/// [`OwoError::SymlinkRejected`] on a symlink anywhere on the path,
/// [`OwoError::InsecurePermissions`] on a writable `root` or a file not owned by the euid or with
/// any group/other/special bit, [`OwoError::PayloadTooLarge`] when the file is (or grows past)
/// `max_bytes`, or [`OwoError::Io`] on an open or read error.
pub fn read_bounded_private(root: &Path, rel: &Path, max_bytes: u64) -> OwoResult<Vec<u8>> {
    let normal_parts = extract_safe_relative_parts(rel)?;
    let normalized_root = strip_trailing_slashes(root);
    let root_fd = open_dir_nofollow(&normalized_root)?;
    verify_dir_fd(&normalized_root, &root_fd, false)?;

    // Open component-by-component with `openat` + `O_NOFOLLOW` + `O_NONBLOCK` so neither
    // intermediate symlink swaps nor FIFO named pipes can bypass validation or hang.
    let (file, resolved_path) =
        open_regular_file_via_openat(&root_fd, &normalized_root, &normal_parts)?;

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

    let mode = meta.permissions().mode() & POSIX_MODE_MASK;
    if meta.uid() != current_euid() || (mode & FORBIDDEN_PRIVATE_FILE_BITS) != 0 {
        return Err(OwoError::InsecurePermissions {
            path: resolved_path,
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

    let initial_cap = usize::try_from(file_len)
        .unwrap_or(INITIAL_READ_CAPACITY_CAP)
        .min(INITIAL_READ_CAPACITY_CAP);
    let mut buf = Vec::with_capacity(initial_cap);

    // Read at most `max_bytes + 1` (saturating at `u64::MAX`) to detect concurrent file growth.
    let read_limit = max_bytes.saturating_add(1);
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

/// Validates a directory path lexically (non-empty, no control bytes/chars, no `..`).
///
/// Fails with [`OwoError::UnsafePath`] naming the first rule broken.
fn validate_dir_path_lexical(path: &Path) -> OwoResult<()> {
    let raw = path.as_os_str().as_encoded_bytes();
    if raw.is_empty() {
        return Err(OwoError::UnsafePath {
            reason: "directory path must not be empty".to_owned(),
        });
    }
    if raw
        .iter()
        .any(|&b| b <= ASCII_CONTROL_MAX || b == ASCII_DEL)
    {
        return Err(OwoError::UnsafePath {
            reason: "directory path must not contain NUL or ASCII control bytes".to_owned(),
        });
    }
    if let Some(utf8) = path.to_str()
        && utf8.chars().any(char::is_control)
    {
        return Err(OwoError::UnsafePath {
            reason: "directory path must not contain Unicode control characters".to_owned(),
        });
    }
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(OwoError::UnsafePath {
            reason: "directory path must not contain `..` traversal components".to_owned(),
        });
    }
    Ok(())
}

/// Validates that `filename` is a single normal relative component safe for atomic writes.
///
/// Fails with [`OwoError::UnsafePath`] otherwise.
fn validate_single_filename(filename: &Path) -> OwoResult<()> {
    let parts = extract_safe_relative_parts(filename)?;
    if parts.len() != 1 {
        return Err(OwoError::UnsafePath {
            reason: "atomic write filename must be a single path component".to_owned(),
        });
    }
    Ok(())
}

/// Extracts strictly normal components from a relative subpath, rejecting control chars,
/// `..`, `.`, and absolute paths.
///
/// Returns at least one component; fails with [`OwoError::UnsafePath`] on an empty or bad path.
fn extract_safe_relative_parts(rel: &Path) -> OwoResult<Vec<&OsStr>> {
    let raw = rel.as_os_str().as_encoded_bytes();
    if raw.is_empty() {
        return Err(OwoError::UnsafePath {
            reason: "relative subpath must not be empty".to_owned(),
        });
    }
    if raw
        .iter()
        .any(|&b| b <= ASCII_CONTROL_MAX || b == ASCII_DEL)
    {
        return Err(OwoError::UnsafePath {
            reason: "relative subpath must not contain NUL or control characters".to_owned(),
        });
    }
    if let Some(utf8) = rel.to_str()
        && utf8.chars().any(char::is_control)
    {
        return Err(OwoError::UnsafePath {
            reason: "relative subpath must not contain Unicode control characters".to_owned(),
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
    Ok(normal_parts)
}

/// Strips trailing `/` bytes (preserving `"/"`) so POSIX `lstat` / `O_NOFOLLOW` cannot be
/// bypassed on macOS by passing a symlink directory with a trailing slash.
fn strip_trailing_slashes(path: &Path) -> PathBuf {
    let bytes = path.as_os_str().as_bytes();
    let mut end = bytes.len();
    while end > 1 && bytes[end - 1] == b'/' {
        end -= 1;
    }
    PathBuf::from(OsStr::from_bytes(&bytes[..end]))
}

/// Opens a directory with `O_RDONLY | O_DIRECTORY | O_NOFOLLOW` to refuse symlinks race-free.
///
/// Fails as [`map_open_dir_error`] classifies the OS error.
fn open_dir_nofollow(path: &Path) -> OwoResult<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(path)
        .map_err(|source| {
            map_open_dir_error(path, source, "open private directory with O_NOFOLLOW")
        })
}

/// Verifies ownership and POSIX mode on an open directory fd (`fstat`), optionally tightening
/// to `0700` via `fchmod` on the same fd (eliminating `lstat -> chmod` TOCTOU races).
///
/// Fails with [`OwoError::UnsafePath`] if the fd is not a directory,
/// [`OwoError::InsecurePermissions`] if it is owned by another UID or group/world-writable, or
/// [`OwoError::Io`] on an `fstat`/`fchmod` error. A `0750`-style dir passes and, with
/// `tighten_to_0700`, is chmodded to `0700`.
fn verify_dir_fd(path: &Path, dir_file: &File, tighten_to_0700: bool) -> OwoResult<()> {
    let meta = dir_file.metadata().map_err(|source| OwoError::Io {
        context: "fstat private directory",
        source,
    })?;
    if !meta.is_dir() {
        return Err(OwoError::UnsafePath {
            reason: format!("expected directory at `{}`", path.display()),
        });
    }
    let mode = meta.permissions().mode() & POSIX_MODE_MASK;
    if meta.uid() != current_euid() || (mode & FORBIDDEN_GROUP_WORLD_WRITE_MASK) != 0 {
        return Err(OwoError::InsecurePermissions {
            path: path.to_path_buf(),
            mode,
        });
    }
    if tighten_to_0700 && mode != PRIVATE_DIR_MODE {
        dir_file
            .set_permissions(Permissions::from_mode(PRIVATE_DIR_MODE))
            .map_err(|source| OwoError::Io {
                context: "tighten private directory permissions to 0700",
                source,
            })?;
    }
    Ok(())
}

/// Creates each missing leaf directory component with mode `0700`, walking via `symlink_metadata`
/// so symlink ancestors are rejected rather than followed, and verifying any raced `AlreadyExists`.
///
/// Fails with [`OwoError::SymlinkRejected`] or [`OwoError::UnsafePath`] on a symlink or
/// non-directory ancestor, [`OwoError::InsecurePermissions`] on an unsafe raced dir, or
/// [`OwoError::Io`]. Directories created before a failure are left in place.
fn create_missing_private_dirs(path: &Path) -> OwoResult<()> {
    let mut missing_stack = Vec::new();
    let mut probe = path;
    loop {
        match fs::symlink_metadata(probe) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(OwoError::SymlinkRejected {
                        path: probe.to_path_buf(),
                    });
                }
                if !meta.is_dir() {
                    return Err(OwoError::UnsafePath {
                        reason: format!("ancestor `{}` is not a directory", probe.display()),
                    });
                }
                break;
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {
                missing_stack.push(probe.to_path_buf());
                match probe.parent() {
                    Some(parent) if !parent.as_os_str().is_empty() => probe = parent,
                    _ => break,
                }
            }
            Err(source) => {
                return Err(OwoError::Io {
                    context: "inspect ancestor directory metadata",
                    source,
                });
            }
        }
    }

    let mut builder = DirBuilder::new();
    builder.mode(PRIVATE_DIR_MODE);

    for dir in missing_stack.into_iter().rev() {
        match builder.create(&dir) {
            Ok(()) => {
                let fd = open_dir_nofollow(&dir)?;
                verify_dir_fd(&dir, &fd, true)?;
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                // Someone raced us: refuse their dir if it is a symlink, foreign, or writable.
                let fd = open_dir_nofollow(&dir)?;
                verify_dir_fd(&dir, &fd, false)?;
            }
            Err(source) => {
                return Err(OwoError::Io {
                    context: "create private 0700 directory",
                    source,
                });
            }
        }
    }
    Ok(())
}

/// Walks `normal_parts` under `root_fd` using `openat(2)` with `O_NOFOLLOW` on every component
/// and `O_NONBLOCK` on the final leaf so neither intermediate symlink swaps nor FIFOs can slip past.
///
/// Returns the open leaf and its lexical path under `root_path` (for error messages). The leaf's
/// type is not checked here; the caller `fstat`s it. Fails as [`map_open_dir_error`] classifies
/// the OS error, or with [`OwoError::UnsafePath`] on empty `normal_parts` or an interior NUL.
fn open_regular_file_via_openat(
    root_fd: &File,
    root_path: &Path,
    normal_parts: &[&OsStr],
) -> OwoResult<(File, PathBuf)> {
    let (leaf, intermediates) = normal_parts
        .split_last()
        .ok_or_else(|| OwoError::UnsafePath {
            reason: "subpath must contain at least one path segment".to_owned(),
        })?;

    let mut current_path = root_path.to_path_buf();
    let mut owned_dir: Option<OwnedFd> = None;

    for part in intermediates {
        current_path.push(part);
        let parent_raw = owned_dir
            .as_ref()
            .map_or_else(|| root_fd.as_raw_fd(), AsRawFd::as_raw_fd);
        let c_part = cstring_from_os_str(part)?;
        // SAFETY: `parent_raw` is an open directory fd owned by `root_fd` or `owned_dir`, and
        // `c_part.as_ptr()` is a valid NUL-terminated single path segment.
        let next_fd = unsafe {
            libc::openat(
                parent_raw,
                c_part.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if next_fd < 0 {
            return Err(map_open_dir_error(
                &current_path,
                std::io::Error::last_os_error(),
                "open intermediate private directory",
            ));
        }
        // SAFETY: `next_fd >= 0` is a freshly opened owned file descriptor returned by `openat`.
        owned_dir = Some(unsafe { OwnedFd::from_raw_fd(next_fd) });
    }

    current_path.push(leaf);
    let parent_raw = owned_dir
        .as_ref()
        .map_or_else(|| root_fd.as_raw_fd(), AsRawFd::as_raw_fd);
    let c_leaf = cstring_from_os_str(leaf)?;
    // SAFETY: `parent_raw` is an open directory fd and `c_leaf.as_ptr()` is a valid NUL-terminated
    // filename. `O_NONBLOCK` prevents blocking if the target is a FIFO before `fstat` rejects it.
    let file_fd = unsafe {
        libc::openat(
            parent_raw,
            c_leaf.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if file_fd < 0 {
        return Err(map_open_dir_error(
            &current_path,
            std::io::Error::last_os_error(),
            "open private file for bounded read",
        ));
    }
    // SAFETY: `file_fd >= 0` is a freshly opened owned file descriptor returned by `openat`.
    let owned_file = unsafe { OwnedFd::from_raw_fd(file_fd) };
    Ok((File::from(owned_file), current_path))
}

/// Converts a single validated `OsStr` path component into a `CString` for `openat(2)`.
///
/// Fails with [`OwoError::UnsafePath`] on an interior NUL.
fn cstring_from_os_str(part: &OsStr) -> OwoResult<CString> {
    CString::new(part.as_bytes()).map_err(|_| OwoError::UnsafePath {
        reason: "path component contains interior NUL byte".to_owned(),
    })
}

/// Maps `open`/`openat` OS errors into typed `OwoError` variants: `ELOOP` and a symlink
/// `ENOTDIR` become [`OwoError::SymlinkRejected`], other `ENOTDIR` [`OwoError::UnsafePath`], the
/// rest [`OwoError::Io`] with `context`.
///
/// On macOS XNU, `O_DIRECTORY | O_NOFOLLOW` on a symlink returns `ENOTDIR` instead of `ELOOP`,
/// so we inspect `symlink_metadata` on `ENOTDIR` to classify symlinks as `SymlinkRejected`.
fn map_open_dir_error(path: &Path, source: std::io::Error, context: &'static str) -> OwoError {
    match source.raw_os_error() {
        Some(libc::ELOOP) => OwoError::SymlinkRejected {
            path: path.to_path_buf(),
        },
        Some(libc::ENOTDIR) => {
            if fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
                OwoError::SymlinkRejected {
                    path: path.to_path_buf(),
                }
            } else {
                OwoError::UnsafePath {
                    reason: format!("expected directory at `{}`", path.display()),
                }
            }
        }
        _ => OwoError::Io { context, source },
    }
}

/// Returns the process effective UID via `geteuid(2)`.
fn current_euid() -> u32 {
    // SAFETY: `geteuid` takes no arguments, has no preconditions, and never fails.
    unsafe { libc::geteuid() }
}

/// Generates a 32-character lowercase hexadecimal CSPRNG token for temporary filenames.
///
/// Fails when the system CSPRNG fails.
fn generate_random_hex_token() -> OwoResult<String> {
    let mut raw = [0_u8; TEMP_TOKEN_BYTES];
    fill_random(&mut raw)?;
    let mut hex = String::with_capacity(TEMP_TOKEN_BYTES * 2);
    /// Lowercase hex alphabet, indexed by nibble.
    const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
    for byte in raw {
        hex.push(HEX_DIGITS[usize::from(byte >> 4)] as char);
        hex.push(HEX_DIGITS[usize::from(byte & 0x0F)] as char);
    }
    Ok(hex)
}
