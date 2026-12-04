//! Safe active-repository and declaration-symbol extraction for `SPEAK-05` Phonetic RAG biasing.
//!
//! Resolves `file://` URLs from native editors or canonical shell CWDs from `libproc`, walks
//! upward to `.git` with strict symlink/traversal bounds, and de-compounds symbols via
//! `owo_dictation::decompound_identifier` (`RULE-027`).

use std::collections::HashSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

use owo_dictation::decompound_identifier;
use serde::{Deserialize, Serialize};

use crate::error::{MacOsError, MacOsResult};

/// Maximum parent directories walked upward while locating `.git`.
pub const MAX_GIT_WALK_DEPTH: usize = 32;
/// Maximum number of repository filenames collected for contextual biasing.
pub const MAX_REPO_FILENAMES: usize = 256;
/// Maximum directory depth scanned under the repository root.
pub const MAX_REPO_SCAN_DEPTH: usize = 5;
/// Maximum number of declaration symbols extracted from an active source file.
pub const MAX_EXTRACTED_SYMBOLS: usize = 256;
/// Maximum active source file size read for symbol extraction (`256 KiB`).
pub const MAX_ACTIVE_FILE_BYTES: u64 = 256 * 1024;
/// Maximum character length for a single extracted symbol identifier.
const MAX_SYMBOL_IDENT_CHARS: usize = 128;

/// Directory names skipped during repository filename collection.
const SKIPPED_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".build",
    "dist",
    "build",
    ".venv",
    "__pycache__",
];

/// Keywords immediately followed by a declaration identifier across Rust, Swift, TS/JS, Python, and Go.
const DECLARATION_KEYWORDS: &[&str] = &[
    "fn",
    "struct",
    "enum",
    "trait",
    "type",
    "const",
    "static",
    "mod",
    "class",
    "interface",
    "protocol",
    "def",
    "func",
    "function",
];

/// Maximum number of recent source files scanned when `active_path` is a terminal directory.
const MAX_TERMINAL_RECENT_FILES: usize = 4;

/// Source file extensions eligible for terminal recent-file symbol extraction.
const RECENT_SOURCE_EXTENSIONS: &[&str] = &["rs", "swift", "ts", "tsx", "js", "py", "go", "metal"];

/// Extracted code symbol paired with its de-compounded spoken aliases for Phonetic RAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoSymbol {
    /// Original identifier casing (e.g. `HotkeyStateMachine`).
    pub canonical: String,
    /// De-compounded spoken phrase aliases from `owo_dictation::decompound_identifier`.
    pub spoken_aliases: Vec<String>,
}

/// Bounded local repository metadata extracted from an active editor file or terminal shell CWD.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoContext {
    /// Canonical path of the discovered repository root containing `.git`.
    pub repo_root: PathBuf,
    /// Bounded repository filenames (stems + filenames) for contextual biasing.
    pub filenames: Vec<String>,
    /// Bounded de-compounded declaration symbols from the active source file (if any).
    pub symbols: Vec<RepoSymbol>,
}

/// Decodes a local `file://` URL (such as `kAXDocumentAttribute`) into a validated absolute
/// [`PathBuf`], rejecting remote schemes, NUL/control bytes, and `..` traversal segments.
pub fn decode_file_url(url: &str) -> MacOsResult<PathBuf> {
    let rest = url
        .strip_prefix("file://")
        .ok_or_else(|| MacOsError::UnsafePath {
            context: "decode_file_url",
            reason: "URL must use the local `file://` scheme".to_owned(),
        })?;
    let path_part = if let Some(after_localhost) = rest.strip_prefix("localhost/") {
        format!("/{after_localhost}")
    } else if rest.starts_with('/') {
        rest.to_owned()
    } else {
        return Err(MacOsError::UnsafePath {
            context: "decode_file_url",
            reason: "URL must refer to a local absolute path".to_owned(),
        });
    };

    let decoded_bytes = percent_decode_bytes(path_part.as_bytes())?;
    let decoded = String::from_utf8(decoded_bytes).map_err(|err| MacOsError::UnsafePath {
        context: "decode_file_url",
        reason: format!("percent-decoded path is not valid UTF-8: {err}"),
    })?;
    validate_clean_absolute_path(&decoded, "decode_file_url")
}

/// Validates that a raw filesystem path is absolute and free of control bytes or `..` traversal.
pub fn validate_clean_absolute_path(raw: &str, context: &'static str) -> MacOsResult<PathBuf> {
    if raw.is_empty() || raw.bytes().any(|b| b <= 0x1F || b == 0x7F) {
        return Err(MacOsError::UnsafePath {
            context,
            reason: "path is empty or contains NUL/control bytes".to_owned(),
        });
    }
    let path = PathBuf::from(raw);
    if !path.is_absolute() {
        return Err(MacOsError::UnsafePath {
            context,
            reason: "path must be absolute".to_owned(),
        });
    }
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(MacOsError::UnsafePath {
            context,
            reason: "path must not contain `..` traversal components".to_owned(),
        });
    }
    Ok(path)
}

/// Canonicalizes `start` safely and walks upward at most [`MAX_GIT_WALK_DEPTH`] levels to locate
/// a `.git` directory or gitdir file.
pub fn find_git_repo_root(start: &Path) -> MacOsResult<Option<PathBuf>> {
    let canonical = fs::canonicalize(start).map_err(|source| MacOsError::Io {
        context: "canonicalize start path",
        source,
    })?;
    let mut current = if canonical.is_file() {
        canonical
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or(canonical)
    } else {
        canonical
    };

    for _ in 0..MAX_GIT_WALK_DEPTH {
        if current.join(".git").exists() {
            return Ok(Some(current));
        }
        let Some(parent) = current.parent() else {
            break;
        };
        if parent == current {
            break;
        }
        current = parent.to_path_buf();
    }
    Ok(None)
}

/// Collects bounded repository filenames and (when `active_path` is a regular file inside the repo)
/// active-file declaration symbols de-compounded for Phonetic RAG biasing.
pub fn collect_repo_context(active_path: &Path) -> MacOsResult<Option<RepoContext>> {
    let canonical_active = fs::canonicalize(active_path).map_err(|source| MacOsError::Io {
        context: "canonicalize active path",
        source,
    })?;
    let Some(repo_root) = find_git_repo_root(&canonical_active)? else {
        return Ok(None);
    };

    // Guard against symlink escapes pointing outside the discovered repository root.
    if !canonical_active.starts_with(&repo_root) {
        return Err(MacOsError::UnsafePath {
            context: "collect_repo_context",
            reason: "canonical active path escaped repository root".to_owned(),
        });
    }

    let mut filenames = Vec::new();
    let mut seen_names = HashSet::new();
    collect_bounded_filenames(&repo_root, &repo_root, 0, &mut filenames, &mut seen_names);

    let symbols = if canonical_active.is_file() {
        read_active_file_symbols(&canonical_active)?
    } else {
        collect_recent_repo_symbols(&repo_root)
    };

    Ok(Some(RepoContext {
        repo_root,
        filenames,
        symbols,
    }))
}

/// Visibility and modifier prefixes permitted before a declaration keyword at line start.
const LEADING_DECL_PREFIXES: &[&str] = &[
    "pub",
    "async",
    "unsafe",
    "extern",
    "export",
    "default",
    "public",
    "private",
    "internal",
    "fileprivate",
    "open",
    "final",
    "static",
    "abstract",
    "declare",
];

/// Extracts bounded declaration identifiers from `source` and de-compounds each on
/// camelCase, snake_case, and kebab-case boundaries via `owo_dictation::decompound_identifier`.
pub fn extract_declaration_symbols(source: &str, max_symbols: usize) -> Vec<RepoSymbol> {
    let cap = max_symbols.min(MAX_EXTRACTED_SYMBOLS);
    let mut seen = HashSet::new();
    let mut out = Vec::new();

    for line in source.lines() {
        if out.len() >= cap {
            break;
        }
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") || trimmed.starts_with('#') || trimmed.starts_with("/*") {
            continue;
        }
        let mut iter = trimmed.split_whitespace();
        let mut decl_keyword_found = false;
        for word in iter.by_ref() {
            if DECLARATION_KEYWORDS.contains(&word) {
                decl_keyword_found = true;
                break;
            }
            if !is_leading_decl_prefix(word) {
                break;
            }
        }
        if decl_keyword_found && let Some(raw_next) = iter.next() {
            let ident = extract_leading_identifier(raw_next);
            if ident.len() >= 2
                && ident.len() <= MAX_SYMBOL_IDENT_CHARS
                && seen.insert(ident.to_owned())
            {
                let spoken_aliases = decompound_identifier(ident);
                out.push(RepoSymbol {
                    canonical: ident.to_owned(),
                    spoken_aliases,
                });
            }
        }
    }

    out
}

fn is_leading_decl_prefix(word: &str) -> bool {
    LEADING_DECL_PREFIXES.contains(&word) || word.starts_with("pub(")
}

fn read_active_file_symbols(path: &Path) -> MacOsResult<Vec<RepoSymbol>> {
    let meta = fs::metadata(path).map_err(|source| MacOsError::Io {
        context: "stat active source file",
        source,
    })?;
    if meta.len() > MAX_ACTIVE_FILE_BYTES {
        return Ok(Vec::new());
    }
    let bytes = fs::read(path).map_err(|source| MacOsError::Io {
        context: "read active source file",
        source,
    })?;
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return Ok(Vec::new());
    };
    Ok(extract_declaration_symbols(text, MAX_EXTRACTED_SYMBOLS))
}

/// Scans up to [`MAX_TERMINAL_RECENT_FILES`] most-recently-modified source files in `repo_root`
/// (skipping symlinks and `SKIPPED_DIRS`) to populate code symbols for terminal sessions.
fn collect_recent_repo_symbols(repo_root: &Path) -> Vec<RepoSymbol> {
    let mut candidates: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
    collect_recent_source_paths(repo_root, repo_root, 0, &mut candidates);
    candidates.sort_by_key(|a| std::cmp::Reverse(a.0));

    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for (_, path) in candidates.into_iter().take(MAX_TERMINAL_RECENT_FILES) {
        if out.len() >= MAX_EXTRACTED_SYMBOLS {
            break;
        }
        if let Ok(file_syms) = read_active_file_symbols(&path) {
            for sym in file_syms {
                if out.len() >= MAX_EXTRACTED_SYMBOLS {
                    break;
                }
                if seen.insert(sym.canonical.clone()) {
                    out.push(sym);
                }
            }
        }
    }
    out
}

fn collect_recent_source_paths(
    repo_root: &Path,
    dir: &Path,
    depth: usize,
    out: &mut Vec<(std::time::SystemTime, PathBuf)>,
) {
    if depth > MAX_REPO_SCAN_DEPTH || out.len() >= MAX_REPO_FILENAMES {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if out.len() >= MAX_REPO_FILENAMES {
            break;
        }
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if SKIPPED_DIRS.contains(&name_str) {
            continue;
        }
        let path = entry.path();
        if !path.starts_with(repo_root) {
            continue;
        }
        if file_type.is_dir() {
            collect_recent_source_paths(repo_root, &path, depth + 1, out);
        } else if file_type.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| RECENT_SOURCE_EXTENSIONS.contains(&ext))
            && let Ok(meta) = entry.metadata()
            && meta.len() <= MAX_ACTIVE_FILE_BYTES
            && let Ok(modified) = meta.modified()
        {
            out.push((modified, path));
        }
    }
}

fn collect_bounded_filenames(
    repo_root: &Path,
    dir: &Path,
    depth: usize,
    out: &mut Vec<String>,
    seen: &mut HashSet<String>,
) {
    if depth > MAX_REPO_SCAN_DEPTH || out.len() >= MAX_REPO_FILENAMES {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        if out.len() >= MAX_REPO_FILENAMES {
            break;
        }
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        // Never follow symlinks while walking repository trees.
        if file_type.is_symlink() {
            continue;
        }
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        if SKIPPED_DIRS.contains(&name_str) {
            continue;
        }
        let entry_path = entry.path();
        if !entry_path.starts_with(repo_root) {
            continue;
        }

        if file_type.is_dir() {
            collect_bounded_filenames(repo_root, &entry_path, depth + 1, out, seen);
        } else if file_type.is_file() && seen.insert(name_str.to_owned()) {
            out.push(name_str.to_owned());
        }
    }
}

fn extract_leading_identifier(token: &str) -> &str {
    let end = token
        .char_indices()
        .take_while(|&(idx, ch)| {
            if idx == 0 {
                ch.is_ascii_alphabetic() || ch == '_'
            } else {
                ch.is_ascii_alphanumeric() || ch == '_'
            }
        })
        .last()
        .map_or(0, |(idx, ch)| idx + ch.len_utf8());
    &token[..end]
}

fn percent_decode_bytes(input: &[u8]) -> MacOsResult<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0usize;
    while i < input.len() {
        if input[i] == b'%' {
            if i + 2 >= input.len() {
                return Err(MacOsError::UnsafePath {
                    context: "percent_decode_bytes",
                    reason: "truncated percent-encoding sequence".to_owned(),
                });
            }
            let hi = decode_hex_nibble(input[i + 1])?;
            let lo = decode_hex_nibble(input[i + 2])?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(input[i]);
            i += 1;
        }
    }
    Ok(out)
}

fn decode_hex_nibble(byte: u8) -> MacOsResult<u8> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(MacOsError::UnsafePath {
            context: "percent_decode_bytes",
            reason: "invalid hex digit in percent-encoded path".to_owned(),
        }),
    }
}
