//! Fail-closed `.mlmodelc` bundle path validator honoring App Sandbox
//! `com.apple.aned.read-only` container root rules, symlink rejection, and anti-pickle checks.

use std::ffi::{CStr, CString, OsStr};
use std::fs;
use std::io::Read;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};

use owo_core::validate_safe_subpath;

use crate::error::{AsrError, AsrResult};

/// Default maximum files permitted inside a precompiled `.mlmodelc` directory.
pub const DEFAULT_MAX_MODEL_FILES: usize = 512;

/// Default maximum directory nesting depth inside a `.mlmodelc` bundle.
pub const DEFAULT_MAX_MODEL_DEPTH: usize = 12;

/// Default maximum total byte size across all files inside a `.mlmodelc` bundle (`4 GiB`).
pub const DEFAULT_MAX_MODEL_TOTAL_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Forbidden temp directory prefixes that violate App Sandbox `com.apple.aned.read-only`
/// and indicate unsafe runtime model compilation.
const FORBIDDEN_TMP_ROOTS: &[&str] = &["/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp"];

/// File extensions belonging to unsafe Python pickle/PyTorch serialization formats.
const FORBIDDEN_PICKLE_EXTENSIONS: &[&str] = &["pkl", "pickle", "pt", "pth", "ckpt"];

/// Known CoreML binary weight/program filenames whose arbitrary raw bytes are not pickled objects.
const COREML_BINARY_BLOB_NAMES: &[&str] = &[
    "coremldata.bin",
    "weight.bin",
    "model.espresso.weights",
    "model.espresso.shape",
];

/// Expected top-level compiled CoreML marker files (at least one must be present).
const EXPECTED_COREML_MARKERS: &[&str] = &["coremldata.bin", "model.mil", "metadata.json"];

/// Approved container root categories readable by `aned` under App Sandbox (`com.apple.aned.read-only`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovedModelRoot {
    /// Precompiled model bundled inside the signed `.app` bundle (`*.app/Contents/Resources/...`).
    AppBundle(PathBuf),
    /// XPC service container `/Library` subtree (`.../Library/...`).
    XpcContainerLibrary(PathBuf),
    /// XPC service container `/Documents` subtree (`.../Documents/...`).
    XpcContainerDocuments(PathBuf),
    /// Shared App Group container (`.../Group Containers/...`).
    AppGroupContainer(PathBuf),
    /// Caller-granted security-scoped directory bookmark root.
    SecurityScopedDirectory(PathBuf),
}

impl ApprovedModelRoot {
    /// Returns the underlying root path.
    #[must_use]
    pub fn path(&self) -> &Path {
        match self {
            Self::AppBundle(p)
            | Self::XpcContainerLibrary(p)
            | Self::XpcContainerDocuments(p)
            | Self::AppGroupContainer(p)
            | Self::SecurityScopedDirectory(p) => p.as_path(),
        }
    }

    fn validate_structure(&self) -> AsrResult<()> {
        let path = self.path();
        if !path.is_absolute() {
            return Err(AsrError::InvalidModelPath {
                reason: "approved model root must be an absolute path".to_owned(),
            });
        }
        let raw_bytes = path.as_os_str().as_bytes();
        if raw_bytes.contains(&0) {
            return Err(AsrError::InvalidModelPath {
                reason: "approved model root contains interior NUL byte".to_owned(),
            });
        }
        if is_forbidden_tmp_path(path) {
            return Err(AsrError::InvalidModelPath {
                reason: "temporary directories (/tmp, /var/tmp) violate com.apple.aned.read-only"
                    .to_owned(),
            });
        }
        if path.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(AsrError::InvalidModelPath {
                reason: "approved model root must not contain `..` traversal".to_owned(),
            });
        }

        match self {
            Self::AppBundle(p) => {
                let has_app_bundle = p.components().any(|c| {
                    matches!(c, Component::Normal(name) if name.to_string_lossy().ends_with(".app"))
                });
                let has_contents = p.components().any(
                    |c| matches!(c, Component::Normal(name) if name == OsStr::new("Contents")),
                );
                if !has_app_bundle || !has_contents {
                    return Err(AsrError::InvalidModelPath {
                        reason: "AppBundle root must reside inside `*.app/Contents/...`".to_owned(),
                    });
                }
            }
            Self::XpcContainerLibrary(p) => {
                let has_library = p
                    .components()
                    .any(|c| matches!(c, Component::Normal(name) if name == OsStr::new("Library")));
                if !has_library {
                    return Err(AsrError::InvalidModelPath {
                        reason: "XpcContainerLibrary root must reside under a `Library` subtree"
                            .to_owned(),
                    });
                }
            }
            Self::XpcContainerDocuments(p) => {
                let has_docs = p.components().any(
                    |c| matches!(c, Component::Normal(name) if name == OsStr::new("Documents")),
                );
                if !has_docs {
                    return Err(AsrError::InvalidModelPath {
                        reason:
                            "XpcContainerDocuments root must reside under a `Documents` subtree"
                                .to_owned(),
                    });
                }
            }
            Self::AppGroupContainer(p) => {
                let has_group = p.components().any(|c| {
                    matches!(c, Component::Normal(name) if name == OsStr::new("Group Containers"))
                });
                if !has_group {
                    return Err(AsrError::InvalidModelPath {
                        reason: "AppGroupContainer root must reside under `Group Containers`"
                            .to_owned(),
                    });
                }
            }
            Self::SecurityScopedDirectory(_) => {}
        }
        Ok(())
    }
}

/// Resource bounds enforced when recursively inspecting a `.mlmodelc` bundle directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelBundleLimits {
    /// Maximum number of files and subdirectories inside the `.mlmodelc` bundle.
    pub max_files: usize,
    /// Maximum nested directory depth inside the `.mlmodelc` bundle.
    pub max_depth: usize,
    /// Maximum cumulative byte size across all regular files in the bundle.
    pub max_total_bytes: u64,
}

impl Default for ModelBundleLimits {
    fn default() -> Self {
        Self {
            max_files: DEFAULT_MAX_MODEL_FILES,
            max_depth: DEFAULT_MAX_MODEL_DEPTH,
            max_total_bytes: DEFAULT_MAX_MODEL_TOTAL_BYTES,
        }
    }
}

/// Verified precompiled `.mlmodelc` bundle metadata returned by [`validate_mlmodelc_bundle`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedModelBundle {
    /// Canonicalized absolute path to the `.mlmodelc` directory inside its approved root.
    pub canonical_path: PathBuf,
    /// Number of regular files inspected inside the bundle.
    pub file_count: usize,
    /// Cumulative byte size of all regular files inside the bundle.
    pub total_bytes: u64,
}

/// Validates and canonicalizes a precompiled `.mlmodelc` directory inside an [`ApprovedModelRoot`].
///
/// Enforces:
/// - App Sandbox `com.apple.aned.read-only` approved root discipline (never `/tmp`)
/// - Precompiled `.mlmodelc` extension only (never uncompiled `.mlpackage` / `.mlmodel`)
/// - Zero `..` path traversal and zero symlinks at any component or nested file (`openat` + `O_NOFOLLOW`)
/// - Bounded file count, directory depth, and total byte size
/// - Rejection of Python pickle weight artifacts and non-regular files (FIFOs/sockets/devices)
pub fn validate_mlmodelc_bundle(
    approved_root: &ApprovedModelRoot,
    relative_bundle_path: &Path,
    limits: &ModelBundleLimits,
) -> AsrResult<ValidatedModelBundle> {
    if limits.max_files == 0 || limits.max_depth == 0 || limits.max_total_bytes == 0 {
        return Err(AsrError::InvalidConfig {
            field: "bundle_limits",
            reason: "max_files, max_depth, and max_total_bytes must all be > 0".to_owned(),
        });
    }

    approved_root.validate_structure()?;

    // Reject symlinked root leaf before calling `validate_safe_subpath`.
    let root_path = approved_root.path();
    let root_meta = fs::symlink_metadata(root_path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            AsrError::ModelNotFound {
                path: root_path.to_path_buf(),
            }
        } else {
            AsrError::InvalidModelPath {
                reason: format!("cannot stat approved root: {err}"),
            }
        }
    })?;
    if root_meta.file_type().is_symlink() || !root_meta.file_type().is_dir() {
        return Err(AsrError::InvalidModelPath {
            reason: "approved model root must be a real directory, not a symlink".to_owned(),
        });
    }

    // Validate relative subpath via owo-core (rejects `..`, absolute paths, NUL/control, symlinks).
    let validated_joined =
        validate_safe_subpath(root_path, relative_bundle_path).map_err(|err| {
            AsrError::InvalidModelPath {
                reason: err.to_string(),
            }
        })?;

    let ext_is_mlmodelc = validated_joined
        .extension()
        .is_some_and(|ext| ext == OsStr::new("mlmodelc"));
    if !ext_is_mlmodelc {
        return Err(AsrError::InvalidModelPath {
            reason: "model bundle must be a precompiled `.mlmodelc` directory (never `.mlpackage` or `.mlmodel`)"
                .to_owned(),
        });
    }

    let canonical_root = fs::canonicalize(root_path).map_err(|err| AsrError::InvalidModelPath {
        reason: format!("failed to canonicalize approved root: {err}"),
    })?;
    if is_forbidden_tmp_path(&canonical_root) {
        return Err(AsrError::InvalidModelPath {
            reason: "canonical approved root resolved into forbidden temp directory".to_owned(),
        });
    }

    let root_fd = open_directory_nofollow(&canonical_root)?;
    let parts: Vec<&OsStr> = relative_bundle_path
        .components()
        .filter_map(|c| match c {
            Component::Normal(part) => Some(part),
            _ => None,
        })
        .collect();
    if parts.is_empty() {
        return Err(AsrError::InvalidModelPath {
            reason: "relative model path must not be empty".to_owned(),
        });
    }

    // Walk every subpath component with `openat(..., O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`.
    let mut current_dir = root_fd;
    let mut joined_path = canonical_root.clone();
    for part in parts {
        joined_path.push(part);
        current_dir = openat_directory_nofollow(current_dir.as_raw_fd(), part, &joined_path)?;
    }

    let canonical_bundle =
        fs::canonicalize(&joined_path).map_err(|err| AsrError::InvalidModelPath {
            reason: format!("failed to canonicalize `.mlmodelc` bundle: {err}"),
        })?;
    if !canonical_bundle.starts_with(&canonical_root) || is_forbidden_tmp_path(&canonical_bundle) {
        return Err(AsrError::InvalidModelPath {
            reason: "canonical `.mlmodelc` bundle escaped approved container root".to_owned(),
        });
    }

    let mut stats = WalkStats::default();
    walk_bundle_dir(&current_dir, 0, limits, &mut stats)?;

    if !stats.has_coreml_marker {
        return Err(AsrError::InvalidModelPath {
            reason: "`.mlmodelc` directory is missing required CoreML artifact (`coremldata.bin`, `model.mil`, or `metadata.json`)"
                .to_owned(),
        });
    }

    Ok(ValidatedModelBundle {
        canonical_path: canonical_bundle,
        file_count: stats.file_count,
        total_bytes: stats.total_bytes,
    })
}

#[derive(Default)]
struct WalkStats {
    entry_count: usize,
    file_count: usize,
    total_bytes: u64,
    has_coreml_marker: bool,
}

fn walk_bundle_dir(
    dir_fd: &OwnedFd,
    depth: usize,
    limits: &ModelBundleLimits,
    stats: &mut WalkStats,
) -> AsrResult<()> {
    if depth > limits.max_depth {
        return Err(AsrError::InvalidModelPath {
            reason: format!(
                "bundle nesting depth {depth} exceeds limit {}",
                limits.max_depth
            ),
        });
    }

    // Duplicate the directory fd because `fdopendir` takes ownership of its fd when `closedir` runs.
    // SAFETY: `dir_fd.as_raw_fd()` is a valid open directory descriptor owned by this scope.
    let dup_fd = unsafe { libc::fcntl(dir_fd.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) };
    if dup_fd < 0 {
        return Err(AsrError::InvalidModelPath {
            reason: format!(
                "failed to duplicate directory fd: {}",
                std::io::Error::last_os_error()
            ),
        });
    }

    // SAFETY: `dup_fd >= 0` is a freshly duplicated directory fd; `fdopendir` takes ownership
    // on success and we close `dup_fd` explicitly if `fdopendir` returns null.
    let dir_ptr = unsafe { libc::fdopendir(dup_fd) };
    if dir_ptr.is_null() {
        let err = std::io::Error::last_os_error();
        // SAFETY: `fdopendir` failed, so `dup_fd` is still owned by us and must be closed.
        unsafe {
            libc::close(dup_fd);
        }
        return Err(AsrError::InvalidModelPath {
            reason: format!("failed to open directory stream: {err}"),
        });
    }

    struct DirGuard(*mut libc::DIR);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            // SAFETY: `self.0` is a non-null `DIR*` returned by `fdopendir`, closed exactly once.
            unsafe {
                libc::closedir(self.0);
            }
        }
    }
    let _guard = DirGuard(dir_ptr);

    loop {
        // SAFETY: `dir_ptr` is a valid open `DIR*` guarded for the lifetime of this function.
        let entry = unsafe { libc::readdir(dir_ptr) };
        if entry.is_null() {
            break;
        }
        // SAFETY: `entry` is non-null and `d_name` is a NUL-terminated C string inside `dirent`.
        let name_cstr = unsafe { CStr::from_ptr((*entry).d_name.as_ptr()) };
        let name_bytes = name_cstr.to_bytes();
        if name_bytes == b"." || name_bytes == b".." {
            continue;
        }

        stats.entry_count =
            stats
                .entry_count
                .checked_add(1)
                .ok_or(AsrError::ArithmeticOverflow {
                    context: "bundle entry count",
                })?;
        if stats.entry_count > limits.max_files {
            return Err(AsrError::InvalidModelPath {
                reason: format!(
                    "bundle entry count {} exceeds limit {}",
                    stats.entry_count, limits.max_files
                ),
            });
        }

        let name_os = OsStr::from_bytes(name_bytes);
        let name_lossy = name_os.to_string_lossy();

        // Check `fstatat(..., AT_SYMLINK_NOFOLLOW)` first to reject symlinks and special nodes.
        // SAFETY: `libc::stat` is a plain C POD struct where all-zero bits are valid before
        // `fstatat` populates its fields.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `dir_fd` is an open directory fd, `name_cstr` is a valid NUL-terminated entry
        // name, and `&mut st` is a valid writable `libc::stat` buffer.
        let stat_rc = unsafe {
            libc::fstatat(
                dir_fd.as_raw_fd(),
                name_cstr.as_ptr(),
                &mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if stat_rc != 0 {
            return Err(AsrError::InvalidModelPath {
                reason: format!(
                    "failed to stat bundle entry `{name_lossy}`: {}",
                    std::io::Error::last_os_error()
                ),
            });
        }

        let mode_type = st.st_mode & libc::S_IFMT;
        if mode_type == libc::S_IFLNK {
            return Err(AsrError::InvalidModelPath {
                reason: format!("symlink rejected inside `.mlmodelc` bundle: `{name_lossy}`"),
            });
        }

        if mode_type == libc::S_IFDIR {
            let child_fd =
                openat_directory_nofollow(dir_fd.as_raw_fd(), name_os, Path::new(name_os))?;
            walk_bundle_dir(&child_fd, depth + 1, limits, stats)?;
            continue;
        }

        if mode_type != libc::S_IFREG {
            return Err(AsrError::InvalidModelPath {
                reason: format!("non-regular file rejected inside `.mlmodelc`: `{name_lossy}`"),
            });
        }

        // Open regular file with `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` and re-verify via `fstat`.
        // SAFETY: `dir_fd` is an open directory fd and `name_cstr` is a NUL-terminated entry name.
        let file_fd = unsafe {
            libc::openat(
                dir_fd.as_raw_fd(),
                name_cstr.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if file_fd < 0 {
            return Err(AsrError::InvalidModelPath {
                reason: format!(
                    "failed to safely open bundle file `{name_lossy}`: {}",
                    std::io::Error::last_os_error()
                ),
            });
        }
        // SAFETY: `file_fd >= 0` is a freshly opened owned file descriptor returned by `openat`.
        let owned_file = unsafe { OwnedFd::from_raw_fd(file_fd) };
        let mut file = fs::File::from(owned_file);
        let file_meta = file.metadata().map_err(|err| AsrError::InvalidModelPath {
            reason: format!("failed to fstat bundle file `{name_lossy}`: {err}"),
        })?;
        if !file_meta.file_type().is_file() {
            return Err(AsrError::InvalidModelPath {
                reason: format!("bundle entry `{name_lossy}` is not a regular file"),
            });
        }

        reject_pickle_artifact(name_os, &mut file)?;

        if depth == 0 && EXPECTED_COREML_MARKERS.contains(&name_lossy.as_ref()) {
            stats.has_coreml_marker = true;
        }

        stats.file_count = stats
            .file_count
            .checked_add(1)
            .ok_or(AsrError::ArithmeticOverflow {
                context: "bundle file count",
            })?;
        stats.total_bytes =
            stats
                .total_bytes
                .checked_add(file_meta.len())
                .ok_or(AsrError::ArithmeticOverflow {
                    context: "bundle total byte size",
                })?;
        if stats.total_bytes > limits.max_total_bytes {
            return Err(AsrError::InvalidModelPath {
                reason: format!(
                    "bundle size {} bytes exceeds limit {} bytes",
                    stats.total_bytes, limits.max_total_bytes
                ),
            });
        }
    }

    Ok(())
}

fn reject_pickle_artifact(file_name: &OsStr, file: &mut fs::File) -> AsrResult<()> {
    let path = Path::new(file_name);
    if let Some(ext) = path.extension().and_then(OsStr::to_str) {
        let lower = ext.to_ascii_lowercase();
        if FORBIDDEN_PICKLE_EXTENSIONS.contains(&lower.as_str()) {
            return Err(AsrError::InvalidModelPath {
                reason: format!(
                    "unsafe pickle artifact rejected inside `.mlmodelc`: `{}`",
                    path.display()
                ),
            });
        }
    }

    let name_str = file_name.to_string_lossy();
    if COREML_BINARY_BLOB_NAMES.contains(&name_str.as_ref()) {
        return Ok(());
    }

    // Inspect first 2 bytes of non-weight files to catch disguised pickle streams (PROTO 2..=5).
    let mut header = [0_u8; 2];
    let n = file
        .read(&mut header)
        .map_err(|err| AsrError::InvalidModelPath {
            reason: format!("failed to inspect bundle file header `{name_str}`: {err}"),
        })?;
    if n == 2 && header[0] == 0x80 && (2..=5).contains(&header[1]) {
        return Err(AsrError::InvalidModelPath {
            reason: format!(
                "disguised Python pickle header rejected inside `.mlmodelc`: `{name_str}`"
            ),
        });
    }
    Ok(())
}

fn open_directory_nofollow(path: &Path) -> AsrResult<OwnedFd> {
    let c_path =
        CString::new(path.as_os_str().as_bytes()).map_err(|_| AsrError::InvalidModelPath {
            reason: "path contains interior NUL byte".to_owned(),
        })?;
    // SAFETY: `c_path.as_ptr()` is a valid NUL-terminated path string.
    let fd = unsafe {
        libc::open(
            c_path.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        return Err(classify_dir_open_error(path, err));
    }
    // SAFETY: `fd >= 0` is a freshly opened owned descriptor returned by `open(2)`.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

fn openat_directory_nofollow(
    parent_fd: libc::c_int,
    part: &OsStr,
    display_path: &Path,
) -> AsrResult<OwnedFd> {
    let c_part = CString::new(part.as_bytes()).map_err(|_| AsrError::InvalidModelPath {
        reason: "path component contains interior NUL byte".to_owned(),
    })?;
    // SAFETY: `parent_fd` is an open directory descriptor and `c_part` is a valid NUL-terminated
    // single path component.
    let fd = unsafe {
        libc::openat(
            parent_fd,
            c_part.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        return Err(classify_dir_open_error(display_path, err));
    }
    // SAFETY: `fd >= 0` is a freshly opened owned descriptor returned by `openat(2)`.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

fn classify_dir_open_error(path: &Path, err: std::io::Error) -> AsrError {
    match err.raw_os_error() {
        Some(libc::ENOENT) => AsrError::ModelNotFound {
            path: path.to_path_buf(),
        },
        Some(libc::ELOOP) => AsrError::InvalidModelPath {
            reason: format!("symlink rejected along model path `{}`", path.display()),
        },
        Some(libc::ENOTDIR) => {
            if fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
                AsrError::InvalidModelPath {
                    reason: format!("symlink rejected along model path `{}`", path.display()),
                }
            } else {
                AsrError::InvalidModelPath {
                    reason: format!("expected directory at `{}`", path.display()),
                }
            }
        }
        _ => AsrError::InvalidModelPath {
            reason: format!("cannot open model directory `{}`: {err}", path.display()),
        },
    }
}

fn is_forbidden_tmp_path(path: &Path) -> bool {
    FORBIDDEN_TMP_ROOTS
        .iter()
        .any(|prefix| path.starts_with(Path::new(prefix)))
}
