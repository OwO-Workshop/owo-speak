//! Safe active-repository and declaration-symbol extraction for `SPEAK-05` Phonetic RAG biasing.
//!
//! Resolves `file://` URLs from native editors or canonical shell CWDs from `libproc`, walks
//! upward to `.git` with strict symlink/traversal bounds, and de-compounds symbols via
//! `owo_dictation::decompound_identifier` (`RULE-027`).

use std::collections::{BTreeSet, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};
use std::time::UNIX_EPOCH;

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
/// Maximum byte size read from `.git/HEAD` or `.git` gitdir files (`4 KiB`).
const MAX_GIT_HEAD_BYTES: u64 = 4 * 1024;
/// Maximum number of workspace crates/packages collected under `crates/` and `packages/`.
pub const MAX_WORKSPACE_PACKAGES: usize = 64;
/// Maximum number of repo slash commands collected under `.claude/commands/`.
pub const MAX_REPO_SLASH_COMMANDS: usize = 64;
/// Maximum accepted age (strictly `< 15s`) for the optional OwO Mux `active-pane.json` beacon.
pub const ACTIVE_PANE_MAX_AGE_SECS: u64 = 15;
/// Maximum accepted file size for `active-pane.json` (`8 KiB`).
pub const MAX_ACTIVE_PANE_BYTES: u64 = 8 * 1024;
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
    /// Repository directory basename (e.g. `owo-speak`) for `{{repo}}` snippets.
    #[serde(default)]
    pub repo_name: Option<String>,
    /// Active source file path relative to `repo_root` (when dictating inside a file) for `{{active_file}}`.
    #[serde(default)]
    pub active_file: Option<String>,
    /// Current git branch from `.git/HEAD` (or 8-char detached SHA) for `{{branch}}` & hotwords.
    #[serde(default)]
    pub git_branch: Option<String>,
    /// Workspace crate and package names discovered under `crates/` and `packages/`.
    #[serde(default)]
    pub workspace_packages: Vec<String>,
    /// Repo-local slash commands discovered under `.claude/commands/*.md` (without leading `/`).
    #[serde(default)]
    pub slash_commands: Vec<String>,
    /// Bounded repository filenames (stems + filenames) for contextual biasing.
    pub filenames: Vec<String>,
    /// Bounded de-compounded declaration symbols from the active source file (if any).
    pub symbols: Vec<RepoSymbol>,
}

impl RepoContext {
    /// Priority-ranks personal dictionary terms and live repository intelligence cleanly within
    /// `budget` (e.g. 100-term `HotwordHints` cap):
    /// 1. Personal dictionary terms (explicit user vocabulary)
    /// 2. Live repo intelligence: git branch, workspace crates/packages, repo slash commands
    /// 3. Active/recent declaration symbols
    /// 4. Repository filenames
    #[must_use]
    pub fn ranked_hotword_terms(
        &self,
        personal_dictionary: &[String],
        budget: usize,
    ) -> Vec<String> {
        if budget == 0 {
            return Vec::new();
        }
        let mut seen = BTreeSet::new();
        let mut out = Vec::with_capacity(budget.min(128));

        let mut push_term = |raw: &str| {
            if out.len() >= budget {
                return;
            }
            let trimmed = raw.trim();
            if trimmed.len() < 2 || trimmed.len() > 64 || trimmed.chars().any(char::is_control) {
                return;
            }
            if seen.insert(trimmed.to_ascii_lowercase()) {
                out.push(trimmed.to_owned());
            }
        };

        // Tier 1: Personal dictionary terms always win budget first.
        for term in personal_dictionary {
            push_term(term);
        }

        // Tier 2: Live repo branch, workspace crates/packages, and repo slash commands.
        if let Some(branch) = self.git_branch.as_deref() {
            push_term(branch);
            for part in branch.split(['/', '-', '_']) {
                if part.len() >= 3 && !part.bytes().all(|b| b.is_ascii_digit()) {
                    push_term(part);
                }
            }
        }
        for pkg in &self.workspace_packages {
            push_term(pkg);
        }
        for cmd in &self.slash_commands {
            push_term(&format!("/{cmd}"));
            push_term(cmd);
        }

        // Tier 3: Active / recent source declaration symbols.
        for sym in &self.symbols {
            push_term(&sym.canonical);
        }

        // Tier 4: Repository filenames fill remaining slots up to `budget`.
        for fname in &self.filenames {
            push_term(fname);
        }

        out
    }
}

/// Optional focused-pane beacon written by OwO Mux (`active-pane.json`, mode `0600`, age `< 15s`)
/// to resolve multi-pane terminal CWD ambiguity while keeping OwO Speak 100% standalone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActivePaneBeacon {
    /// Canonical working directory of the currently focused terminal pane.
    pub cwd: PathBuf,
    /// Optional foreground child PID running inside the focused pane.
    #[serde(default)]
    pub pid: Option<i32>,
    /// Optional foreground process name running inside the focused pane (e.g. `claude`).
    #[serde(default)]
    pub process_name: Option<String>,
    /// Optional wall-clock Unix epoch timestamp in milliseconds when the beacon was written.
    #[serde(default)]
    pub updated_at_unix_ms: Option<u64>,
}

/// Returns candidate default paths for OwO Mux's optional `active-pane.json` beacon.
#[must_use]
pub fn default_active_pane_beacon_paths() -> Vec<PathBuf> {
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        return Vec::new();
    };
    let app_support = home.join("Library").join("Application Support");
    vec![
        app_support.join("owo").join("mux").join("active-pane.json"),
        app_support.join("owo-mux").join("active-pane.json"),
    ]
}

/// Reads and validates an optional `active-pane.json` focused-pane beacon in fail-closed mode.
///
/// Rejects symlinks (`O_NOFOLLOW`), non-regular files, files not owned by the current effective
/// UID, permissions looser than `0600`, files larger than [`MAX_ACTIVE_PANE_BYTES`], stale files
/// with age `>= 15s`, malformed JSON, and non-absolute or `..`-containing `cwd` paths.
#[must_use]
pub fn read_active_pane_beacon(path: &Path, now_unix_ms: u64) -> Option<ActivePaneBeacon> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() {
        return None;
    }

    // SAFETY: `libc::geteuid()` takes no arguments and is always safe to call.
    let current_uid = unsafe { libc::geteuid() };
    if meta.uid() != current_uid {
        return None;
    }
    if (meta.mode() & 0o777) != 0o600 {
        return None;
    }
    if meta.len() == 0 || meta.len() > MAX_ACTIVE_PANE_BYTES {
        return None;
    }

    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.take(MAX_ACTIVE_PANE_BYTES + 1)
        .read_to_end(&mut buf)
        .ok()?;
    if buf.is_empty() || (buf.len() as u64) > MAX_ACTIVE_PANE_BYTES {
        return None;
    }

    let mut beacon: ActivePaneBeacon = serde_json::from_slice(&buf).ok()?;
    let max_age_ms = ACTIVE_PANE_MAX_AGE_SECS * 1_000;
    let beacon_ts_ms = match beacon.updated_at_unix_ms {
        Some(ts) => ts,
        None => meta
            .modified()
            .ok()?
            .duration_since(UNIX_EPOCH)
            .ok()?
            .as_millis()
            .try_into()
            .ok()?,
    };
    if now_unix_ms >= beacon_ts_ms {
        if now_unix_ms - beacon_ts_ms >= max_age_ms {
            return None;
        }
    } else if beacon_ts_ms - now_unix_ms > 5_000 {
        return None;
    }

    let raw_cwd = beacon.cwd.to_str()?;
    beacon.cwd = validate_clean_absolute_path(raw_cwd, "read_active_pane_beacon").ok()?;
    Some(beacon)
}

/// Parses a `.git/HEAD` file payload into a branch name (e.g. `main`, `const/issue-57`)
/// or an 8-character lowercase detached HEAD SHA.
#[must_use]
pub fn parse_git_head(content: &str) -> Option<String> {
    let line = content.lines().next()?.trim();
    if line.is_empty() || line.chars().any(char::is_control) {
        return None;
    }
    if let Some(branch) = line.strip_prefix("ref: refs/heads/") {
        let trimmed = branch.trim();
        return (!trimmed.is_empty() && trimmed.len() <= 128).then(|| trimmed.to_owned());
    }
    if let Some(reference) = line.strip_prefix("ref: ") {
        let trimmed = reference.trim().trim_start_matches("refs/");
        return (!trimmed.is_empty() && trimmed.len() <= 128).then(|| trimmed.to_owned());
    }
    if (7..=64).contains(&line.len()) && line.bytes().all(|b| b.is_ascii_hexdigit()) {
        let short_len = line.len().min(8);
        return Some(line[..short_len].to_ascii_lowercase());
    }
    None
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

    let repo_name = repo_root
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_owned);
    let active_file = if canonical_active.is_file() {
        canonical_active
            .strip_prefix(&repo_root)
            .ok()
            .and_then(|rel| rel.to_str())
            .map(str::to_owned)
    } else {
        None
    };
    let git_branch = read_git_branch(&repo_root);
    let workspace_packages = collect_workspace_packages(&repo_root);
    let slash_commands = collect_repo_slash_commands(&repo_root);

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
        repo_name,
        active_file,
        git_branch,
        workspace_packages,
        slash_commands,
        filenames,
        symbols,
    }))
}

/// Reads the current git branch or detached short SHA from `<repo_root>/.git/HEAD`,
/// supporting both standard `.git/` directories and git worktree `.git` gitdir pointer files.
fn read_git_branch(repo_root: &Path) -> Option<String> {
    let dot_git = repo_root.join(".git");
    let meta = fs::symlink_metadata(&dot_git).ok()?;
    if meta.file_type().is_symlink() {
        return None;
    }

    let head_path = if meta.is_dir() {
        dot_git.join("HEAD")
    } else if meta.is_file() {
        if meta.len() > MAX_GIT_HEAD_BYTES {
            return None;
        }
        let pointer = fs::read_to_string(&dot_git).ok()?;
        let raw_gitdir = pointer
            .lines()
            .next()?
            .trim()
            .strip_prefix("gitdir:")?
            .trim();
        if raw_gitdir.is_empty() || raw_gitdir.bytes().any(|b| b <= 0x1F || b == 0x7F) {
            return None;
        }
        let gitdir_path = PathBuf::from(raw_gitdir);
        let resolved = if gitdir_path.is_absolute() {
            gitdir_path
        } else {
            repo_root.join(gitdir_path)
        };
        resolved.join("HEAD")
    } else {
        return None;
    };

    let head_meta = fs::symlink_metadata(&head_path).ok()?;
    if !head_meta.is_file() || head_meta.len() > MAX_GIT_HEAD_BYTES {
        return None;
    }
    let content = fs::read_to_string(&head_path).ok()?;
    parse_git_head(&content)
}

/// Collects sorted workspace crate/package names from `<repo_root>/crates/` and `<repo_root>/packages/`.
fn collect_workspace_packages(repo_root: &Path) -> Vec<String> {
    let mut names = BTreeSet::new();
    for subdir in ["crates", "packages"] {
        let dir = repo_root.join(subdir);
        let Ok(meta) = fs::symlink_metadata(&dir) else {
            continue;
        };
        if !meta.is_dir() || meta.file_type().is_symlink() {
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if names.len() >= MAX_WORKSPACE_PACKAGES {
                break;
            }
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_dir() || ft.is_symlink() {
                continue;
            }
            let file_name = entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            if name_str.starts_with('.') || SKIPPED_DIRS.contains(&name_str) {
                continue;
            }
            names.insert(name_str.to_owned());
        }
    }
    names.into_iter().take(MAX_WORKSPACE_PACKAGES).collect()
}

/// Collects repo-local slash commands from `<repo_root>/.claude/commands/*.md` (sorted stems).
fn collect_repo_slash_commands(repo_root: &Path) -> Vec<String> {
    let commands_dir = repo_root.join(".claude").join("commands");
    let Ok(meta) = fs::symlink_metadata(&commands_dir) else {
        return Vec::new();
    };
    if !meta.is_dir() || meta.file_type().is_symlink() {
        return Vec::new();
    }
    let Ok(entries) = fs::read_dir(&commands_dir) else {
        return Vec::new();
    };
    let mut commands = BTreeSet::new();
    for entry in entries.flatten() {
        if commands.len() >= MAX_REPO_SLASH_COMMANDS {
            break;
        }
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_file() || ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if !path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
        {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if stem.is_empty()
            || stem.eq_ignore_ascii_case("readme")
            || stem.len() > 64
            || !stem
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b':'))
        {
            continue;
        }
        commands.insert(stem.to_owned());
    }
    commands.into_iter().take(MAX_REPO_SLASH_COMMANDS).collect()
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
