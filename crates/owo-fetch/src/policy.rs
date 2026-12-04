//! Pure security policy primitives for `owo-fetch` (`PROG-099` critical path).
//!
//! This module contains zero filesystem, network, clock, or logging calls.
//! Every URL, redirect target, archive entry path, license identifier, SHA-256 digest,
//! and pickle weight filename decision passes through these pure functions before any
//! I/O effect occurs (`PROG-064`).

use std::path::{Component, Path, PathBuf};

use crate::error::{FetchError, FetchResult};

/// Unconditionally banned executable Python pickle weight extensions (lowercase, without dot).
pub const BANNED_PICKLE_EXTENSIONS: &[&str] = &["pkl", "pickle", "pt", "pth", "ckpt", "bin"];

/// Known precompiled Apple CoreML binary blob filenames permitted strictly inside `.mlmodelc`
/// bundle trees (matching `crates/owo-asr/src/model_path.rs`). Never permitted outside `.mlmodelc`
/// bundles or under archive wrappers (e.g. `coremldata.bin.gz`).
pub const COREML_BINARY_BLOB_NAMES: &[&str] = &["coremldata.bin", "weight.bin"];

/// Trailing wrapper extensions stripped iteratively when scanning for disguised pickle archives
/// such as `weights.pt.gz` or `model.bin.tar.gz`.
const ARCHIVE_WRAPPER_EXTENSIONS: &[&str] = &["gz", "tgz", "tar", "zst", "xz", "bz2"];

/// Exact SHA-256 lowercase hexadecimal digest length in ASCII characters (256 bits / 4 bits).
pub const SHA256_HEX_LEN: usize = 64;

/// Maximum allowed HTTPS redirect hops during a model download.
pub const MAX_REDIRECTS: usize = 5;

/// Allowlisted HTTPS hostnames permitted for model manifest URLs and redirect targets.
pub const ALLOWED_DOWNLOAD_HOSTS: &[&str] = &[
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "huggingface.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "cdn-lfs.hf.co",
    "cdn-lfs-us-1.hf.co",
];

/// OSI-permissive and CC-BY-4.0 SPDX license identifiers permitted in `models.toml`.
pub const ALLOWED_LICENSE_SPDX: &[&str] = &[
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC-BY-4.0",
    "ISC",
];

/// Parsed and policy-validated HTTPS download URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedUrl {
    raw: String,
    host: String,
    path: String,
}

impl ValidatedUrl {
    /// Returns the full validated HTTPS URL string.
    pub fn as_str(&self) -> &str {
        &self.raw
    }

    /// Returns the validated lowercase hostname.
    pub fn host(&self) -> &str {
        &self.host
    }

    /// Returns the URL path portion (starting with `/`, excluding query/fragment).
    pub fn path(&self) -> &str {
        &self.path
    }
}

/// Checks whether a single filename carries an unconditionally banned pickle weight extension,
/// case-insensitively, including underneath common compression/archive wrappers (e.g. `.pt.gz`).
pub fn banned_pickle_extension(filename: &str) -> Option<&'static str> {
    let mut current = filename;
    loop {
        let dot_pos = current.rfind('.')?;
        // Ignore leading-dot names without a separate extension (e.g. `.hidden` unless `.bin` itself).
        let ext = &current[dot_pos + 1..];
        if ext.is_empty() {
            return None;
        }
        let lower_ext = ext.to_ascii_lowercase();
        if let Some(&matched) = BANNED_PICKLE_EXTENSIONS
            .iter()
            .find(|&&banned| banned == lower_ext)
        {
            return Some(matched);
        }
        if ARCHIVE_WRAPPER_EXTENSIONS
            .iter()
            .any(|&wrapper| wrapper == lower_ext)
            && dot_pos > 0
        {
            current = &current[..dot_pos];
            continue;
        }
        return None;
    }
}

/// Rejects a single filename if it carries a banned pickle extension.
pub fn reject_banned_pickle_filename(path: &Path) -> FetchResult<()> {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return Ok(());
    };
    if let Some(ext) = banned_pickle_extension(name) {
        return Err(FetchError::BannedPickleArtifact {
            path: path.to_path_buf(),
            extension: format!(".{ext}"),
        });
    }
    Ok(())
}

/// Returns `true` when `filename` is an exact allowlisted CoreML binary weight/program filename
/// (`coremldata.bin` or `weight.bin`, case-insensitive).
pub fn is_allowed_coreml_binary_blob(filename: &str) -> bool {
    COREML_BINARY_BLOB_NAMES
        .iter()
        .any(|allowed| filename.eq_ignore_ascii_case(allowed))
}

/// Rejects a relative path if any path segment carries a banned pickle extension.
///
/// Allowlisted CoreML binary blobs (`coremldata.bin`, `weight.bin`) are permitted strictly as
/// regular leaf filenames underneath a `.mlmodelc` directory segment; all other `.bin` and pickle
/// artifacts remain unconditionally banned.
pub fn reject_banned_pickle_relative_path(rel: &Path) -> FetchResult<()> {
    reject_banned_pickle_relative_path_with_context(rel, false)
}

/// Rejects a relative path if any segment carries a banned pickle extension, optionally treating
/// the path root as already inside a `.mlmodelc` bundle archive (`allow_coreml_blobs = true`).
pub fn reject_banned_pickle_relative_path_with_context(
    rel: &Path,
    allow_coreml_blobs: bool,
) -> FetchResult<()> {
    let normal_segments: Vec<&std::ffi::OsStr> = rel
        .components()
        .filter_map(|c| match c {
            Component::Normal(segment) => Some(segment),
            _ => None,
        })
        .collect();

    let mut inside_mlmodelc = allow_coreml_blobs;
    let total = normal_segments.len();
    for (idx, segment) in normal_segments.into_iter().enumerate() {
        let segment_str = segment.to_string_lossy();
        let is_leaf = idx + 1 == total;
        if is_leaf && inside_mlmodelc && is_allowed_coreml_binary_blob(&segment_str) {
            continue;
        }
        if let Some(ext) = banned_pickle_extension(&segment_str) {
            return Err(FetchError::BannedPickleArtifact {
                path: rel.to_path_buf(),
                extension: format!(".{ext}"),
            });
        }
        if !is_leaf && segment_str.to_ascii_lowercase().ends_with(".mlmodelc") {
            inside_mlmodelc = true;
        }
    }
    Ok(())
}

/// Returns `true` if `hex` is a valid 64-character lowercase hexadecimal SHA-256 digest.
pub fn is_valid_sha256_hex(hex: &str) -> bool {
    hex.len() == SHA256_HEX_LEN
        && hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Returns `true` if `spdx` is on the permissive OSI / CC-BY-4.0 license allowlist.
pub fn is_allowed_license_spdx(spdx: &str) -> bool {
    ALLOWED_LICENSE_SPDX.contains(&spdx)
}

/// Validates a manifest or runtime HTTPS URL against scheme, host allowlist, port, userinfo,
/// control-character, and pickle-artifact rules.
pub fn validate_download_url(raw_url: &str) -> FetchResult<ValidatedUrl> {
    validate_https_url_inner(raw_url, true)
}

/// Validates a documentation/license `https://` URL (scheme + host + no control chars; any host).
pub fn validate_license_url(raw_url: &str) -> FetchResult<ValidatedUrl> {
    validate_https_url_inner(raw_url, false)
}

/// Resolves an HTTP `Location` redirect header against `current_url` and validates the target
/// against HTTPS-only and allowlisted-host rules.
pub fn resolve_redirect_url(current_url: &str, location: &str) -> FetchResult<ValidatedUrl> {
    let trimmed = location.trim();
    if trimmed.is_empty() {
        return Err(FetchError::DisallowedUrl {
            url: String::new(),
            reason: "redirect Location header must not be empty".to_owned(),
        });
    }
    if trimmed.chars().any(char::is_control) {
        return Err(FetchError::DisallowedUrl {
            url: trimmed.to_owned(),
            reason: "redirect Location contains control characters".to_owned(),
        });
    }

    let resolved = if trimmed.starts_with('/') && !trimmed.starts_with("//") {
        let base = validate_download_url(current_url)?;
        format!("https://{}{}", base.host(), trimmed)
    } else if trimmed.starts_with("//") {
        format!("https:{trimmed}")
    } else {
        trimmed.to_owned()
    };

    validate_download_url(&resolved)
}

/// Validates an archive entry path, stripping optional leading `./` segments while rejecting
/// absolute paths, `..` traversal, control chars, embedded `.`, and banned pickle filenames.
///
/// Returns `Ok(None)` when the entry is literally the archive root `.` (directory header).
pub fn validate_archive_entry_path(raw_path: &Path) -> FetchResult<Option<PathBuf>> {
    validate_archive_entry_path_for_bundle(raw_path, false)
}

/// Validates an archive entry path with explicit `.mlmodelc` bundle context so allowlisted CoreML
/// binary blobs (`coremldata.bin`, `weight.bin`) are permitted inside `.mlmodelc` archives while
/// all pickle and arbitrary `.bin` artifacts remain banned.
pub fn validate_archive_entry_path_for_bundle(
    raw_path: &Path,
    allow_coreml_blobs: bool,
) -> FetchResult<Option<PathBuf>> {
    let raw_bytes = raw_path.as_os_str().as_encoded_bytes();
    if raw_bytes.is_empty() {
        return Err(FetchError::UnsafeArchiveEntry {
            entry: String::new(),
            reason: "archive entry path must not be empty".to_owned(),
        });
    }
    if raw_bytes.iter().any(|&b| b <= 0x1F || b == 0x7F) {
        return Err(FetchError::UnsafeArchiveEntry {
            entry: raw_path.display().to_string(),
            reason: "archive entry path contains NUL or ASCII control bytes".to_owned(),
        });
    }
    if let Some(utf8) = raw_path.to_str()
        && utf8.chars().any(char::is_control)
    {
        return Err(FetchError::UnsafeArchiveEntry {
            entry: utf8.to_owned(),
            reason: "archive entry path contains Unicode control characters".to_owned(),
        });
    }
    if raw_path.is_absolute() {
        return Err(FetchError::UnsafeArchiveEntry {
            entry: raw_path.display().to_string(),
            reason: "archive entry path must be relative".to_owned(),
        });
    }

    let mut clean = PathBuf::new();
    let mut seen_normal = false;
    for component in raw_path.components() {
        match component {
            Component::CurDir if !seen_normal => {
                // Allow leading `./` produced by `tar -C dir -czf out.tar.gz .`.
            }
            Component::Normal(part) => {
                seen_normal = true;
                let part_str = part.to_string_lossy();
                if part_str == ".." || part_str == "." {
                    return Err(FetchError::UnsafeArchiveEntry {
                        entry: raw_path.display().to_string(),
                        reason: "archive entry path contains unsafe relative segment".to_owned(),
                    });
                }
                clean.push(part);
            }
            Component::ParentDir => {
                return Err(FetchError::UnsafeArchiveEntry {
                    entry: raw_path.display().to_string(),
                    reason: "archive entry path must not contain `..` traversal".to_owned(),
                });
            }
            Component::CurDir => {
                return Err(FetchError::UnsafeArchiveEntry {
                    entry: raw_path.display().to_string(),
                    reason: "archive entry path contains non-leading `.` component".to_owned(),
                });
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(FetchError::UnsafeArchiveEntry {
                    entry: raw_path.display().to_string(),
                    reason: "archive entry path must not be absolute or prefixed".to_owned(),
                });
            }
        }
    }

    if clean.as_os_str().is_empty() {
        return Ok(None);
    }

    reject_banned_pickle_relative_path_with_context(&clean, allow_coreml_blobs)?;
    Ok(Some(clean))
}

/// Validates a model identifier against ASCII `[a-z0-9._-]`, length ceiling, and no traversal.
pub fn validate_model_id(id: &str) -> bool {
    if id.is_empty() || id.len() > owo_core::MAX_MODEL_ID_CHARS {
        return false;
    }
    if id.contains("..") || id.starts_with('.') || id.ends_with('.') {
        return false;
    }
    id.bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-'))
}

fn validate_https_url_inner(
    raw_url: &str,
    enforce_download_policy: bool,
) -> FetchResult<ValidatedUrl> {
    if raw_url.is_empty() {
        return Err(FetchError::DisallowedUrl {
            url: String::new(),
            reason: "URL must not be empty".to_owned(),
        });
    }
    if raw_url.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(FetchError::DisallowedUrl {
            url: raw_url.to_owned(),
            reason: "URL must not contain whitespace or control characters".to_owned(),
        });
    }

    let Some(rest) = raw_url.strip_prefix("https://") else {
        return Err(FetchError::DisallowedUrl {
            url: raw_url.to_owned(),
            reason: "only https:// URLs are permitted (plain HTTP and other schemes are banned)"
                .to_owned(),
        });
    };

    let (authority, path_and_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };

    if authority.is_empty() {
        return Err(FetchError::DisallowedUrl {
            url: raw_url.to_owned(),
            reason: "URL authority/host must not be empty".to_owned(),
        });
    }
    if authority.contains('@') {
        return Err(FetchError::DisallowedUrl {
            url: raw_url.to_owned(),
            reason: "URL userinfo (`@`) is forbidden".to_owned(),
        });
    }

    let (host_raw, port_opt) = match authority.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (authority, None),
    };

    if let Some(port) = port_opt
        && port != "443"
    {
        return Err(FetchError::DisallowedUrl {
            url: raw_url.to_owned(),
            reason: format!("non-standard HTTPS port `:{port}` is forbidden"),
        });
    }

    let host = host_raw.to_ascii_lowercase();
    if host.is_empty()
        || host.contains('?')
        || host.contains('#')
        || !host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
    {
        return Err(FetchError::DisallowedUrl {
            url: raw_url.to_owned(),
            reason: "URL host contains invalid characters".to_owned(),
        });
    }

    if enforce_download_policy && !ALLOWED_DOWNLOAD_HOSTS.contains(&host.as_str()) {
        return Err(FetchError::DisallowedUrl {
            url: raw_url.to_owned(),
            reason: format!("host `{host}` is not on the model download allowlist"),
        });
    }

    let path_only = path_and_query
        .split(['?', '#'])
        .next()
        .unwrap_or(path_and_query);

    if enforce_download_policy {
        for segment in path_only.split('/').filter(|s| !s.is_empty()) {
            if let Some(ext) = banned_pickle_extension(segment) {
                return Err(FetchError::BannedPickleArtifact {
                    path: PathBuf::from(path_only),
                    extension: format!(".{ext}"),
                });
            }
        }
    }

    Ok(ValidatedUrl {
        raw: raw_url.to_owned(),
        host,
        path: path_only.to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pickle_extensions_rejected_case_insensitively_and_under_wrappers() {
        for bad in [
            "model.pt",
            "MODEL.PTH",
            "weights.CkPt",
            "pytorch_model.BIN",
            "serialized.pkl",
            "legacy.PICKLE",
            "wrapped.pt.gz",
            "bundle.bin.tar.gz",
            "nested.pth.zst",
        ] {
            assert!(
                banned_pickle_extension(bad).is_some(),
                "expected `{bad}` to be banned"
            );
        }

        for good in [
            "model.safetensors",
            "Qwen3-1.7B-Q4_K_M.gguf",
            "parakeet-tdt-0.6b-v2.mlmodelc.tar.gz",
            "weights.blob",
            "model.mil",
            "manifest.json",
            "no_extension",
        ] {
            assert!(
                banned_pickle_extension(good).is_none(),
                "expected `{good}` to be allowed"
            );
        }
    }

    #[test]
    fn download_url_policy_enforces_https_allowlist_and_pickle_ban() -> FetchResult<()> {
        let ok = validate_download_url(
            "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/model.safetensors",
        )?;
        assert_eq!(ok.host(), "huggingface.co");

        assert!(matches!(
            validate_download_url("http://huggingface.co/Qwen/model.safetensors"),
            Err(FetchError::DisallowedUrl { .. })
        ));
        assert!(matches!(
            validate_download_url("https://evil.example.com/model.safetensors"),
            Err(FetchError::DisallowedUrl { .. })
        ));
        assert!(matches!(
            validate_download_url("https://user@huggingface.co/model.safetensors"),
            Err(FetchError::DisallowedUrl { .. })
        ));
        assert!(matches!(
            validate_download_url("https://huggingface.co:8443/model.safetensors"),
            Err(FetchError::DisallowedUrl { .. })
        ));
        assert!(matches!(
            validate_download_url("https://huggingface.co/repo/pytorch_model.BIN"),
            Err(FetchError::BannedPickleArtifact { .. })
        ));
        Ok(())
    }

    #[test]
    fn redirect_validation_allows_cdn_and_blocks_downgrade_or_unlisted_host() -> FetchResult<()> {
        let base =
            "https://github.com/OwO-Workshop/owo-speak/releases/download/v1/model.mlmodelc.tar.gz";
        let cdn = resolve_redirect_url(
            base,
            "https://objects.githubusercontent.com/github-production-release-asset/model.mlmodelc.tar.gz?sig=abc",
        )?;
        assert_eq!(cdn.host(), "objects.githubusercontent.com");

        let rel = resolve_redirect_url(base, "/OwO-Workshop/owo-speak/releases/v2/model.tar.gz")?;
        assert_eq!(rel.host(), "github.com");

        assert!(matches!(
            resolve_redirect_url(base, "http://objects.githubusercontent.com/file.tar.gz"),
            Err(FetchError::DisallowedUrl { .. })
        ));
        assert!(matches!(
            resolve_redirect_url(base, "https://attacker.invalid/file.tar.gz"),
            Err(FetchError::DisallowedUrl { .. })
        ));
        Ok(())
    }

    #[test]
    fn archive_entry_path_validation_blocks_traversal_absolute_and_pickle() -> FetchResult<()> {
        assert_eq!(validate_archive_entry_path(Path::new("."))?, None);
        assert_eq!(
            validate_archive_entry_path(Path::new("./weights/weight.blob"))?,
            Some(PathBuf::from("weights/weight.blob"))
        );

        assert!(matches!(
            validate_archive_entry_path(Path::new("/etc/passwd")),
            Err(FetchError::UnsafeArchiveEntry { .. })
        ));
        assert!(matches!(
            validate_archive_entry_path(Path::new("../escape.safetensors")),
            Err(FetchError::UnsafeArchiveEntry { .. })
        ));
        assert!(matches!(
            validate_archive_entry_path(Path::new("weights/../../escape")),
            Err(FetchError::UnsafeArchiveEntry { .. })
        ));
        assert!(matches!(
            validate_archive_entry_path(Path::new("weights/model.PT")),
            Err(FetchError::BannedPickleArtifact { .. })
        ));
        Ok(())
    }

    #[test]
    fn coreml_binary_blobs_allowed_strictly_inside_mlmodelc_while_pickle_remains_banned()
    -> FetchResult<()> {
        // Allowed inside explicit `.mlmodelc` archive extraction context.
        assert_eq!(
            validate_archive_entry_path_for_bundle(Path::new("coremldata.bin"), true)?,
            Some(PathBuf::from("coremldata.bin"))
        );
        assert_eq!(
            validate_archive_entry_path_for_bundle(Path::new("weights/weight.bin"), true)?,
            Some(PathBuf::from("weights/weight.bin"))
        );
        assert_eq!(
            validate_archive_entry_path_for_bundle(
                Path::new("encoder.mlmodelc/weights/weight.bin"),
                true
            )?,
            Some(PathBuf::from("encoder.mlmodelc/weights/weight.bin"))
        );

        // Allowed under a `.mlmodelc` directory segment even with default context.
        assert!(
            reject_banned_pickle_relative_path(Path::new(
                "parakeet-tdt-0.6b-v2.mlmodelc/coremldata.bin"
            ))
            .is_ok()
        );
        assert!(
            reject_banned_pickle_relative_path(Path::new(
                "parakeet-tdt-0.6b-v2.mlmodelc/encoder.mlmodelc/weights/weight.bin"
            ))
            .is_ok()
        );

        // Rejected outside `.mlmodelc` (e.g. top-level or inside MLX bundle).
        for disallowed in [
            "coremldata.bin",
            "weights/weight.bin",
            "qwen3-0.6b/coremldata.bin",
            "qwen3-0.6b/weight.bin",
        ] {
            assert!(
                matches!(
                    reject_banned_pickle_relative_path(Path::new(disallowed)),
                    Err(FetchError::BannedPickleArtifact { .. })
                ),
                "expected `{disallowed}` outside .mlmodelc to be rejected"
            );
        }

        // Non-allowlisted `.bin`, pickle extensions, disguised wrappers, and `.bin` directories
        // remain unconditionally banned even inside `.mlmodelc`.
        for banned_even_in_mlmodelc in [
            "pytorch_model.bin",
            "weights/pytorch_model.bin",
            "model.pkl",
            "weights/evil.pickle",
            "weights/checkpoint.pt",
            "weights/adapter.pth",
            "weights/model.ckpt",
            "coremldata.bin.gz",
            "coremldata.bin/nested.txt",
        ] {
            assert!(
                matches!(
                    validate_archive_entry_path_for_bundle(
                        Path::new(banned_even_in_mlmodelc),
                        true
                    ),
                    Err(FetchError::BannedPickleArtifact { .. })
                ),
                "expected `{banned_even_in_mlmodelc}` to stay banned inside .mlmodelc"
            );
        }
        Ok(())
    }

    #[test]
    fn critical_path_policy_module_stays_pure_without_io_imports() -> Result<(), std::io::Error> {
        // PROG-099 isolation guard: policy.rs must never perform I/O, networking, or clock calls.
        let source = include_str!("policy.rs");
        let code_before_tests = source.split("#[cfg(test)]").next().unwrap_or(source);
        for forbidden in [
            "std::fs",
            "std::net",
            "std::process",
            "std::env",
            "std::time",
            "ureq",
            "rustls",
        ] {
            assert!(
                !code_before_tests.contains(forbidden),
                "policy.rs critical path must not import or reference `{forbidden}`"
            );
        }
        Ok(())
    }
}
