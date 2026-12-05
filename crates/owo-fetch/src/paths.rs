//! ANE-sandbox-compatible (`com.apple.aned.read-only`) destination path resolution
//! and fail-closed parent/target directory validation.

use std::ffi::OsStr;
use std::fs;
use std::io::ErrorKind;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Component, Path, PathBuf};

use owo_core::{OwoError, ensure_private_dir};

use crate::error::{FetchError, FetchResult};

/// Canonical bundle identifier of the sandboxed zero-network XPC inference core.
pub const XPC_CORE_BUNDLE_ID: &str = "dev.constdecimalserrno.owo-speak.core";

/// Environment variable overriding the model destination directory directly.
pub const ENV_MODELS_DIR: &str = "OWO_SPEAK_MODELS_DIR";

/// Environment variable specifying an App Group container root (`<group>/models`).
pub const ENV_APP_GROUP_DIR: &str = "OWO_SPEAK_APP_GROUP_DIR";

/// Relative path under `$HOME` for the XPC container's `com.apple.aned.read-only` models dir.
pub use owo_core::DEFAULT_XPC_MODELS_REL;

/// Subdirectory name appended to `OWO_SPEAK_APP_GROUP_DIR`.
pub const APP_GROUP_MODELS_SUBDIR: &str = "models";

/// Full 12-bit POSIX permission mask (`setuid`/`setgid`/`sticky` + `rwx` bits).
const POSIX_MODE_MASK: u32 = 0o7777;

/// Bitmask detecting group- or world-writable directory permissions (`----w--w-`).
const FORBIDDEN_GROUP_WORLD_WRITE_MASK: u32 = 0o022;

/// Environment snapshot seam (`PROG-038`) so destination resolution tests never mutate global env.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PathEnv {
    /// User home directory (`HOME`).
    pub home_dir: Option<PathBuf>,
    /// Explicit override (`OWO_SPEAK_MODELS_DIR`).
    pub models_dir_override: Option<PathBuf>,
    /// App Group container root (`OWO_SPEAK_APP_GROUP_DIR`).
    pub app_group_dir: Option<PathBuf>,
}

impl PathEnv {
    /// Captures the current process environment variables.
    pub fn from_process() -> Self {
        Self {
            home_dir: non_empty_env_path("HOME"),
            models_dir_override: non_empty_env_path(ENV_MODELS_DIR),
            app_group_dir: non_empty_env_path(ENV_APP_GROUP_DIR),
        }
    }
}

/// Which precedence tier produced the resolved destination path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DestinationSource {
    /// Explicit `--dest <dir>` CLI flag.
    CliFlag,
    /// `OWO_SPEAK_MODELS_DIR` environment variable.
    EnvModelsDir,
    /// `OWO_SPEAK_APP_GROUP_DIR/models` environment variable.
    EnvAppGroupDir,
    /// Default XPC container path (`~/Library/Containers/<xpc-id>/Data/Library/...`).
    DefaultXpcContainer,
}

/// Result of resolving a target model destination directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedDestination {
    /// Target models directory path.
    pub path: PathBuf,
    /// Precedence tier that selected this path.
    pub source: DestinationSource,
    /// Non-fatal ANE sandbox warning if `path` sits outside `com.apple.aned.read-only` locations.
    pub ane_sandbox_warning: Option<String>,
}

/// Resolves the target models directory using precedence:
/// `--dest` > `OWO_SPEAK_MODELS_DIR` > `OWO_SPEAK_APP_GROUP_DIR/models` > XPC container default.
///
/// Lexical checks only; nothing is created. Fails with [`FetchError::InvalidDestination`] when
/// no tier applies (`HOME` unset too) or the path is empty, has control chars, or has `..`.
pub fn resolve_destination(
    cli_dest: Option<&Path>,
    env: &PathEnv,
) -> FetchResult<ResolvedDestination> {
    let (path, source) = if let Some(dest) = cli_dest {
        (dest.to_path_buf(), DestinationSource::CliFlag)
    } else if let Some(override_dir) = &env.models_dir_override {
        (override_dir.clone(), DestinationSource::EnvModelsDir)
    } else if let Some(group_dir) = &env.app_group_dir {
        (
            group_dir.join(APP_GROUP_MODELS_SUBDIR),
            DestinationSource::EnvAppGroupDir,
        )
    } else if let Some(home) = &env.home_dir {
        (
            home.join(DEFAULT_XPC_MODELS_REL),
            DestinationSource::DefaultXpcContainer,
        )
    } else {
        return Err(FetchError::InvalidDestination {
            reason: format!(
                "cannot resolve default destination: HOME is unset and neither --dest, {ENV_MODELS_DIR}, nor {ENV_APP_GROUP_DIR} was provided"
            ),
        });
    };

    validate_destination_lexical(&path)?;
    let ane_sandbox_warning = check_ane_sandbox_compatibility(&path, env.home_dir.as_deref());

    Ok(ResolvedDestination {
        path,
        source,
        ane_sandbox_warning,
    })
}

/// Checks whether `path` falls within a macOS `com.apple.aned.read-only` compatible location
/// (`appsandbox-common.sb:454-464`): the `owo-core.xpc` container, a macOS App Group container,
/// or an `.app` application bundle.
///
/// Returns `None` when compatible, or `Some(warning)` explaining the ANE sandbox fallback risk.
pub fn check_ane_sandbox_compatibility(path: &Path, home_dir: Option<&Path>) -> Option<String> {
    if is_inside_app_bundle(path) {
        return None;
    }

    if let Some(home) = home_dir {
        let xpc_data = home
            .join("Library")
            .join("Containers")
            .join(XPC_CORE_BUNDLE_ID)
            .join("Data");
        if path.starts_with(xpc_data.join("Library"))
            || path.starts_with(xpc_data.join("Documents"))
            || path.starts_with(xpc_data.join("tmp"))
        {
            return None;
        }

        let group_containers = home.join("Library").join("Group Containers");
        if path.starts_with(&group_containers) {
            return None;
        }
    }

    Some(format!(
        "warning: destination `{}` is outside the sandboxed XPC container (`~/{DEFAULT_XPC_MODELS_REL}`), macOS Group Containers (`~/Library/Group Containers/`), and `.app` bundle; CoreML ANE (`com.apple.aned.read-only`) may fail or fall back to CPU unless backed by a Security-Scoped Bookmark or App Group entitlement.",
        path.display()
    ))
}

/// Validates that `dest` and its existing parent directory are free of traversal, symlinks,
/// and group/world-writable permissions (`mode & 0o022 != 0`), then creates/tightens `dest`
/// to `0700` owned by the current user via [`owo_core::ensure_private_dir`].
///
/// Returns the canonical path. Fails on the first check that does not hold.
pub fn prepare_destination_dir(dest: &Path) -> FetchResult<PathBuf> {
    validate_destination_lexical(dest)?;
    let normalized = strip_trailing_slashes(dest);
    reject_unsafe_existing_parent(&normalized)?;
    let canonical = ensure_private_dir(&normalized)?;
    Ok(canonical)
}

/// Validates an existing models directory for `--verify` without creating or modifying it.
///
/// Rejects traversal, symlinks (including trailing-slash symlinks on macOS), group/world-writable
/// parents (`mode & 0o022 != 0`), wrong ownership, and insecure permissions (`mode != 0o700`).
///
/// Returns the canonical path; also fails when `dir` is missing or not a directory.
pub fn validate_existing_models_dir(dir: &Path) -> FetchResult<PathBuf> {
    validate_destination_lexical(dir)?;
    let normalized = strip_trailing_slashes(dir);
    reject_unsafe_existing_parent(&normalized)?;

    let meta = fs::symlink_metadata(&normalized).map_err(|source| FetchError::Io {
        context: "inspect models directory metadata",
        source,
    })?;
    if meta.file_type().is_symlink() {
        return Err(FetchError::Core(OwoError::SymlinkRejected {
            path: normalized,
        }));
    }
    if !meta.is_dir() {
        return Err(FetchError::InvalidDestination {
            reason: format!("`{}` is not a directory", dir.display()),
        });
    }

    let mode = meta.permissions().mode() & POSIX_MODE_MASK;
    if mode != owo_core::PRIVATE_DIR_MODE {
        return Err(FetchError::Core(OwoError::InsecurePermissions {
            path: normalized,
            mode,
        }));
    }

    // Re-verify race-free with `O_DIRECTORY | O_NOFOLLOW` + EUID ownership check (no-op on 0700).
    Ok(ensure_private_dir(&normalized)?)
}

/// Strips trailing `/` bytes (preserving `"/"`) so POSIX `lstat` cannot be bypassed on macOS
/// by passing a symlink directory with a trailing slash.
pub(crate) fn strip_trailing_slashes(path: &Path) -> PathBuf {
    let bytes = path.as_os_str().as_bytes();
    let mut end = bytes.len();
    while end > 1 && bytes[end - 1] == b'/' {
        end -= 1;
    }
    PathBuf::from(OsStr::from_bytes(&bytes[..end]))
}

/// Rejects, without touching the filesystem, a destination that is empty, holds control
/// bytes or characters, or has a `..` component, with [`FetchError::InvalidDestination`].
fn validate_destination_lexical(path: &Path) -> FetchResult<()> {
    let raw = path.as_os_str().as_encoded_bytes();
    if raw.is_empty() {
        return Err(FetchError::InvalidDestination {
            reason: "destination path must not be empty".to_owned(),
        });
    }
    if raw.iter().any(|&b| b <= 0x1F || b == 0x7F) {
        return Err(FetchError::InvalidDestination {
            reason: "destination path must not contain NUL or ASCII control bytes".to_owned(),
        });
    }
    if let Some(utf8) = path.to_str()
        && utf8.chars().any(char::is_control)
    {
        return Err(FetchError::InvalidDestination {
            reason: "destination path must not contain Unicode control characters".to_owned(),
        });
    }
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(FetchError::Core(OwoError::UnsafePath {
            reason: "destination path must not contain `..` traversal components".to_owned(),
        }));
    }
    Ok(())
}

/// Inspects the immediate existing parent (or nearest existing ancestor if `dest` does not exist)
/// and fails closed if it is a symlink or group/world-writable (`mode & 0o022 != 0`).
fn reject_unsafe_existing_parent(dest: &Path) -> FetchResult<()> {
    let Some(mut probe) = dest.parent() else {
        return Ok(());
    };
    while !probe.as_os_str().is_empty() {
        match fs::symlink_metadata(probe) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(FetchError::Core(OwoError::SymlinkRejected {
                        path: probe.to_path_buf(),
                    }));
                }
                if !meta.is_dir() {
                    return Err(FetchError::InvalidDestination {
                        reason: format!("parent `{}` is not a directory", probe.display()),
                    });
                }
                let mode = meta.permissions().mode() & POSIX_MODE_MASK;
                if (mode & FORBIDDEN_GROUP_WORLD_WRITE_MASK) != 0 {
                    return Err(FetchError::Core(OwoError::InsecurePermissions {
                        path: probe.to_path_buf(),
                        mode,
                    }));
                }
                return Ok(());
            }
            Err(err) if err.kind() == ErrorKind::NotFound => match probe.parent() {
                Some(parent) => probe = parent,
                None => return Ok(()),
            },
            Err(source) => {
                return Err(FetchError::Io {
                    context: "inspect destination parent directory",
                    source,
                });
            }
        }
    }
    Ok(())
}

/// Whether any component of `path` ends in `.app`.
fn is_inside_app_bundle(path: &Path) -> bool {
    path.components().any(|component| {
        matches!(component, Component::Normal(seg) if seg.to_string_lossy().ends_with(".app"))
    })
}

/// Reads env var `key` as a path, treating unset and empty as `None`.
fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|val| !val.is_empty())
        .map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::Permissions;
    use std::os::unix::fs::symlink;

    /// Creates a fresh `0700` `owo-fetch-paths-<label>-<pid>` under the user temp dir
    /// (`$TMPDIR`, never `/tmp`), clearing any leftover. Fails with the underlying I/O error.
    fn test_temp_root(label: &str) -> FetchResult<PathBuf> {
        let base =
            std::env::temp_dir().join(format!("owo-fetch-paths-{label}-{}", std::process::id()));
        if let Err(source) = fs::remove_dir_all(&base)
            && source.kind() != std::io::ErrorKind::NotFound
        {
            return Err(FetchError::Io {
                context: "clear stale test root",
                source,
            });
        }
        fs::create_dir_all(&base).map_err(|source| FetchError::Io {
            context: "create test root",
            source,
        })?;
        fs::set_permissions(&base, Permissions::from_mode(0o700)).map_err(|source| {
            FetchError::Io {
                context: "chmod test root",
                source,
            }
        })?;
        Ok(base)
    }

    #[test]
    fn resolution_precedence_and_ane_sandbox_warning() -> FetchResult<()> {
        let fake_home = PathBuf::from("/var/empty/home-fixture");
        let xpc_default = fake_home.join(DEFAULT_XPC_MODELS_REL);
        let group_dir = fake_home.join("Library/Group Containers/TEAMID.group.owo.speak");
        let override_dir = fake_home.join("Library/Application Support/owo-speak/models");
        let cli_dir = fake_home.join("Applications/OwO Speak.app/Contents/Resources/models");

        let env_default = PathEnv {
            home_dir: Some(fake_home.clone()),
            models_dir_override: None,
            app_group_dir: None,
        };
        let r1 = resolve_destination(None, &env_default)?;
        assert_eq!(r1.source, DestinationSource::DefaultXpcContainer);
        assert_eq!(r1.path, xpc_default);
        assert!(r1.ane_sandbox_warning.is_none());

        let env_group = PathEnv {
            home_dir: Some(fake_home.clone()),
            models_dir_override: None,
            app_group_dir: Some(group_dir.clone()),
        };
        let r2 = resolve_destination(None, &env_group)?;
        assert_eq!(r2.source, DestinationSource::EnvAppGroupDir);
        assert_eq!(r2.path, group_dir.join("models"));
        assert!(r2.ane_sandbox_warning.is_none());

        let env_override = PathEnv {
            home_dir: Some(fake_home.clone()),
            models_dir_override: Some(override_dir.clone()),
            app_group_dir: Some(group_dir),
        };
        let r3 = resolve_destination(None, &env_override)?;
        assert_eq!(r3.source, DestinationSource::EnvModelsDir);
        assert_eq!(r3.path, override_dir);
        assert!(r3.ane_sandbox_warning.is_some());

        let r4 = resolve_destination(Some(&cli_dir), &env_override)?;
        assert_eq!(r4.source, DestinationSource::CliFlag);
        assert_eq!(r4.path, cli_dir);
        assert!(r4.ane_sandbox_warning.is_none());

        assert!(matches!(
            resolve_destination(Some(Path::new("/var/empty/../escape")), &env_default),
            Err(FetchError::Core(OwoError::UnsafePath { .. }))
        ));

        assert!(matches!(
            resolve_destination(None, &PathEnv::default()),
            Err(FetchError::InvalidDestination { .. })
        ));
        Ok(())
    }

    #[test]
    fn prepare_destination_rejects_group_world_writable_parent_and_symlinks() -> FetchResult<()> {
        let root = test_temp_root("parents")?;

        let writable_group = root.join("group-writable");
        fs::create_dir(&writable_group).map_err(|source| FetchError::Io {
            context: "create group-writable parent",
            source,
        })?;
        fs::set_permissions(&writable_group, Permissions::from_mode(0o775)).map_err(|source| {
            FetchError::Io {
                context: "chmod 0775 parent",
                source,
            }
        })?;
        assert!(matches!(
            prepare_destination_dir(&writable_group.join("models")),
            Err(FetchError::Core(OwoError::InsecurePermissions { .. }))
        ));

        let writable_world = root.join("world-writable");
        fs::create_dir(&writable_world).map_err(|source| FetchError::Io {
            context: "create world-writable parent",
            source,
        })?;
        fs::set_permissions(&writable_world, Permissions::from_mode(0o777)).map_err(|source| {
            FetchError::Io {
                context: "chmod 0777 parent",
                source,
            }
        })?;
        assert!(matches!(
            prepare_destination_dir(&writable_world.join("models")),
            Err(FetchError::Core(OwoError::InsecurePermissions { .. }))
        ));

        let real_dir = root.join("real-dest");
        fs::create_dir(&real_dir).map_err(|source| FetchError::Io {
            context: "create real dest",
            source,
        })?;
        fs::set_permissions(&real_dir, Permissions::from_mode(0o700)).map_err(|source| {
            FetchError::Io {
                context: "chmod real dest",
                source,
            }
        })?;
        let link_dest = root.join("link-dest");
        symlink(&real_dir, &link_dest).map_err(|source| FetchError::Io {
            context: "create symlink dest",
            source,
        })?;
        assert!(matches!(
            prepare_destination_dir(&link_dest),
            Err(FetchError::Core(OwoError::SymlinkRejected { .. }))
        ));

        assert!(matches!(
            prepare_destination_dir(&link_dest.join("models")),
            Err(FetchError::Core(OwoError::SymlinkRejected { .. }))
        ));

        let clean_dest = root.join("clean-parent").join("models");
        let canonical = prepare_destination_dir(&clean_dest)?;
        let mode = fs::symlink_metadata(&canonical)
            .map_err(|source| FetchError::Io {
                context: "stat created dest",
                source,
            })?
            .permissions()
            .mode()
            & POSIX_MODE_MASK;
        assert_eq!(mode, owo_core::PRIVATE_DIR_MODE);

        fs::remove_dir_all(&root).map_err(|source| FetchError::Io {
            context: "remove test root",
            source,
        })?;
        Ok(())
    }
}
