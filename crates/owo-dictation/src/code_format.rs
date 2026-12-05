//! Pure-Rust Developer & Code Mode formatter for `IdeCode`, `AgentPrompt`, and `Terminal` profiles.
//!
//! Deterministically normalizes spoken CLI flags (`dash dash workspace` -> `--workspace`),
//! relative/home paths (`dot slash src slash main dot rs` -> `./src/main.rs`), spoken slash
//! commands (`slash plan` -> `/plan`, `slash compact` -> `/compact`, plus repo-discovered commands),
//! explicit spoken casing directives (`camel case foo bar` -> `fooBar`, `snake case foo bar` ->
//! `foo_bar`), `@filename` mentions grounded in active repository filenames, and canonical acronyms.

use crate::profiles::AppProfile;

/// Built-in coding-agent slash commands normalized deterministically from `"slash <cmd>"`.
pub const BUILTIN_SLASH_COMMANDS: &[&str] = &[
    "plan", "compact", "goal", "help", "clear", "init", "review", "status", "diff", "cost",
    "model", "memory", "config", "doctor", "login", "logout", "bug", "pr", "commit", "test", "fix",
    "explain", "refactor", "grill-me", "boost", "learn", "teamwork", "schedule", "browser",
    "swarm", "reset", "undo", "exit", "quit",
];

/// Canonical developer acronym and product spellings normalized in `IdeCode` / `Terminal` modes.
const TECH_ACRONYMS: &[(&str, &str)] = &[
    ("api", "API"),
    ("apis", "APIs"),
    ("json", "JSON"),
    ("sql", "SQL"),
    ("http", "HTTP"),
    ("https", "HTTPS"),
    ("grpc", "gRPC"),
    ("graphql", "GraphQL"),
    ("postgresql", "PostgreSQL"),
    ("postgres", "Postgres"),
    ("typescript", "TypeScript"),
    ("javascript", "JavaScript"),
    ("github", "GitHub"),
    ("gitlab", "GitLab"),
    ("uuid", "UUID"),
    ("oauth", "OAuth"),
    ("jwt", "JWT"),
    ("html", "HTML"),
    ("css", "CSS"),
    ("yaml", "YAML"),
    ("toml", "TOML"),
    ("cli", "CLI"),
    ("sdk", "SDK"),
    ("ide", "IDE"),
    ("cpu", "CPU"),
    ("gpu", "GPU"),
    ("ane", "ANE"),
    ("llm", "LLM"),
    ("simd", "SIMD"),
    ("tcp", "TCP"),
    ("udp", "UDP"),
    ("dns", "DNS"),
    ("tls", "TLS"),
    ("ssh", "SSH"),
    ("url", "URL"),
    ("urls", "URLs"),
    ("uri", "URI"),
    ("ios", "iOS"),
    ("macos", "macOS"),
    ("xcode", "Xcode"),
    ("coreml", "CoreML"),
    ("swiftui", "SwiftUI"),
    ("appkit", "AppKit"),
    ("objc", "ObjC"),
];

/// Clause-boundary words that terminate an explicit spoken casing directive (`camel case ...`).
const CASING_STOP_WORDS: &[&str] = &[
    "and", "or", "with", "to", "from", "in", "on", "for", "of", "the", "a", "an", "is", "are",
    "was", "were", "that", "which", "then", "into", "as", "by", "at",
];

/// Common code file extensions recognized when resolving spoken paths and `@filename` mentions.
pub(crate) const CODE_EXTENSIONS: &[&str] = &[
    "rs", "ts", "tsx", "js", "jsx", "py", "go", "swift", "metal", "md", "toml", "json", "yaml",
    "yml", "sh", "sql", "c", "h", "cpp", "hpp", "html", "css", "txt",
];

/// Applies deterministic developer formatting to `text` when `profile` is `IdeCode`,
/// `AgentPrompt`, or `Terminal`, preserving `«SNIP_N»` sentinels verbatim and never inventing
/// ungrounded filenames.
///
/// Any `/command` entries inside `code_symbols` are automatically treated as repo-discovered
/// slash commands alongside [`BUILTIN_SLASH_COMMANDS`].
#[must_use]
pub fn format_code_mode(
    text: &str,
    profile: AppProfile,
    repo_filenames: &[String],
    code_symbols: &[String],
) -> String {
    let repo_commands: Vec<String> = code_symbols
        .iter()
        .filter_map(|s| s.trim().strip_prefix('/'))
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    format_code_mode_with_commands(text, profile, repo_filenames, code_symbols, &repo_commands)
}

/// Applies deterministic developer formatting with explicit repo-discovered slash commands
/// (e.g. stems from `.claude/commands/*.md`).
#[must_use]
pub fn format_code_mode_with_commands(
    text: &str,
    profile: AppProfile,
    repo_filenames: &[String],
    _code_symbols: &[String],
    repo_slash_commands: &[String],
) -> String {
    if !matches!(
        profile,
        AppProfile::IdeCode | AppProfile::Terminal | AppProfile::AgentPrompt
    ) || text.is_empty()
    {
        return text.to_owned();
    }

    text.split('\n')
        .map(|line| format_code_line(line, profile, repo_filenames, repo_slash_commands))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Formats one line token by token, trying at each token, in this order: a casing directive
/// (`camel case foo bar` -> `fooBar`), a CLI flag (`dash dash workspace` -> `--workspace`), a
/// spoken path (`dot slash src slash main dot rs` -> `./src/main.rs`), a slash command (`slash
/// plan` -> `/plan`), an `@filename` mention grounded in `repo_filenames` (`IdeCode` and
/// `AgentPrompt` only), and last acronym casing (`api` -> `API`). `«SNIP_N»` sentinels pass
/// through. Returns the tokens joined by single spaces; a blank line becomes empty.
fn format_code_line(
    line: &str,
    profile: AppProfile,
    repo_filenames: &[String],
    repo_slash_commands: &[String],
) -> String {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.is_empty() {
        return String::new();
    }

    let mut out: Vec<String> = Vec::with_capacity(tokens.len());
    let mut i = 0usize;

    while i < tokens.len() {
        let tok = tokens[i];
        if is_sentinel(tok) {
            out.push(tok.to_owned());
            i += 1;
            continue;
        }

        if let Some((ident, consumed)) = try_parse_casing_directive(&tokens[i..]) {
            out.push(ident);
            i += consumed;
            continue;
        }

        if let Some((flag, consumed)) = try_parse_cli_flag(&tokens[i..]) {
            out.push(flag);
            i += consumed;
            continue;
        }

        if let Some((path, consumed)) = try_parse_spoken_path(&tokens[i..]) {
            out.push(path);
            i += consumed;
            continue;
        }

        if let Some((cmd, consumed)) = try_parse_slash_command(&tokens[i..], repo_slash_commands) {
            out.push(cmd);
            i += consumed;
            continue;
        }

        if matches!(profile, AppProfile::IdeCode | AppProfile::AgentPrompt)
            && !repo_filenames.is_empty()
            && let Some((mention, consumed)) = try_parse_at_filename(&tokens[i..], repo_filenames)
        {
            out.push(mention);
            i += consumed;
            continue;
        }

        // In `Terminal`, token 0 is the CLI binary, so acronym casing would rename the command.
        if matches!(profile, AppProfile::IdeCode | AppProfile::AgentPrompt) || i > 0 {
            out.push(apply_tech_acronym(tok));
        } else {
            out.push(tok.to_owned());
        }
        i += 1;
    }

    out.join(" ")
}

/// Identifier casing named by a spoken directive (`camel case`, `snake case`, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CasingStyle {
    /// `camel case foo bar` -> `fooBar`.
    Camel,
    /// `snake case foo bar` -> `foo_bar`.
    Snake,
    /// `pascal case foo bar` -> `FooBar`.
    Pascal,
    /// `kebab case foo bar` -> `foo-bar`.
    Kebab,
    /// `screaming snake case foo bar` -> `FOO_BAR`.
    ScreamingSnake,
}

/// Parses a casing directive at the start of `tokens` and returns the identifier with any
/// trailing punctuation of its last word, plus the tokens consumed. Takes up to 5 alphanumeric
/// words, stopping at a [`CASING_STOP_WORDS`] word after the first or at a word with trailing
/// punctuation. `None` when no directive leads or no word follows it.
fn try_parse_casing_directive(tokens: &[&str]) -> Option<(String, usize)> {
    if tokens.len() < 3 {
        return None;
    }
    let w0 = clean_alpha_lower(tokens[0]);
    let w1 = clean_alpha_lower(tokens[1]);
    let (style, start_idx) = if w0 == "screaming"
        && w1 == "snake"
        && tokens.get(2).map(|t| clean_alpha_lower(t)).as_deref() == Some("case")
    {
        (CasingStyle::ScreamingSnake, 3)
    } else if w1 == "case" {
        let style = match w0.as_str() {
            "camel" => CasingStyle::Camel,
            "snake" => CasingStyle::Snake,
            "pascal" => CasingStyle::Pascal,
            "kebab" => CasingStyle::Kebab,
            _ => return None,
        };
        (style, 2)
    } else {
        return None;
    };

    let mut words: Vec<String> = Vec::new();
    let mut trailing_punct = String::new();
    let mut idx = start_idx;
    while idx < tokens.len() && words.len() < 5 {
        let raw = tokens[idx];
        let punct = trailing_punct_slice(raw);
        let core = raw[..raw.len() - punct.len()].to_ascii_lowercase();
        if core.is_empty() || !core.bytes().all(|b| b.is_ascii_alphanumeric()) {
            break;
        }
        if !words.is_empty() && CASING_STOP_WORDS.contains(&core.as_str()) {
            break;
        }
        words.push(core);
        idx += 1;
        if !punct.is_empty() {
            trailing_punct = punct.to_owned();
            break;
        }
    }

    if words.is_empty() {
        return None;
    }

    let formatted = match style {
        CasingStyle::Snake => words.join("_"),
        CasingStyle::Kebab => words.join("-"),
        CasingStyle::ScreamingSnake => words
            .iter()
            .map(|w| w.to_ascii_uppercase())
            .collect::<Vec<_>>()
            .join("_"),
        CasingStyle::Pascal => words
            .iter()
            .map(|w| capitalize_ascii(w))
            .collect::<String>(),
        CasingStyle::Camel => {
            let mut out = String::new();
            for (pos, w) in words.iter().enumerate() {
                if pos == 0 {
                    out.push_str(w);
                } else {
                    out.push_str(&capitalize_ascii(w));
                }
            }
            out
        }
    };

    Some((format!("{formatted}{trailing_punct}"), idx))
}

/// Parses a spoken flag at the start of `tokens`: `dash dash <word>` -> `--word` (with `all
/// targets`/`all features` joined as `--all-targets`), `flag <word>` (2+ chars) -> `--word`, or
/// `dash <letter>` -> `-x`. Returns the flag (trailing punctuation kept) and the tokens consumed.
fn try_parse_cli_flag(tokens: &[&str]) -> Option<(String, usize)> {
    let w0 = clean_alpha_lower(tokens[0]);
    if w0 == "dash"
        && tokens.get(1).map(|t| clean_alpha_lower(t)).as_deref() == Some("dash")
        && let Some(flag_tok) = tokens.get(2)
    {
        let punct = trailing_punct_slice(flag_tok);
        let first_part = flag_tok[..flag_tok.len() - punct.len()].to_ascii_lowercase();
        if first_part.is_empty()
            || !first_part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return None;
        }
        if punct.is_empty()
            && first_part == "all"
            && let Some(next) = tokens.get(3)
        {
            let next_p = trailing_punct_slice(next);
            let next_core = next[..next.len() - next_p.len()].to_ascii_lowercase();
            if matches!(next_core.as_str(), "targets" | "features") {
                return Some((format!("--all-{next_core}{next_p}"), 4));
            }
        }
        return Some((format!("--{first_part}{punct}"), 3));
    }

    if w0 == "flag"
        && let Some(flag_tok) = tokens.get(1)
    {
        let punct = trailing_punct_slice(flag_tok);
        let core = flag_tok[..flag_tok.len() - punct.len()].to_ascii_lowercase();
        if core.len() >= 2 && core.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
            return Some((format!("--{core}{punct}"), 2));
        }
    }

    if w0 == "dash"
        && let Some(short_tok) = tokens.get(1)
    {
        let punct = trailing_punct_slice(short_tok);
        let core = &short_tok[..short_tok.len() - punct.len()];
        if core.len() == 1 && core.bytes().all(|b| b.is_ascii_alphabetic()) {
            return Some((format!("-{core}{punct}"), 2));
        }
    }

    None
}

/// Parses a path starting `dot slash` (`./`) or `tilde slash` (`~/`), folding later `slash` and
/// `dot` words into `/` and `.`. A segment must attach to a `/` or `.` and hold only alphanumerics,
/// `_`, `-` or `.`; trailing punctuation ends the path and is kept. `None` without a segment.
fn try_parse_spoken_path(tokens: &[&str]) -> Option<(String, usize)> {
    if tokens.len() < 3 {
        return None;
    }
    let w0 = clean_alpha_lower(tokens[0]);
    let w1 = clean_alpha_lower(tokens[1]);
    let (mut path, mut idx) = if w0 == "dot" && w1 == "slash" {
        ("./".to_owned(), 2)
    } else if w0 == "tilde" && w1 == "slash" {
        ("~/".to_owned(), 2)
    } else {
        return None;
    };

    let mut trailing_punct = String::new();
    let mut added_any = false;
    while idx < tokens.len() {
        let raw = tokens[idx];
        let key = clean_alpha_lower(raw);
        if key == "slash" {
            if !path.ends_with('/') {
                path.push('/');
            }
            idx += 1;
            continue;
        }
        if key == "dot" {
            path.push('.');
            idx += 1;
            continue;
        }
        let attached = path.ends_with('/') || path.ends_with('.');
        if !attached {
            break;
        }
        let punct = trailing_punct_slice(raw);
        let seg = &raw[..raw.len() - punct.len()];
        if seg.is_empty()
            || !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        {
            break;
        }
        path.push_str(seg);
        added_any = true;
        idx += 1;
        if !punct.is_empty() {
            trailing_punct = punct.to_owned();
            break;
        }
    }

    if !added_any {
        return None;
    }
    path.push_str(&trailing_punct);
    Some((path, idx))
}

/// Parses `slash <cmd>` at the start of `tokens`, trying two words first as `w1-w2` or `w1:w2`
/// (`slash grill me` -> `/grill-me`), then one word (`slash plan` -> `/plan`). A command must be
/// builtin or in `repo_slash_commands`. Returns it with trailing punctuation and tokens consumed.
fn try_parse_slash_command(
    tokens: &[&str],
    repo_slash_commands: &[String],
) -> Option<(String, usize)> {
    if tokens.len() < 2 || clean_alpha_lower(tokens[0]) != "slash" {
        return None;
    }
    if tokens.len() >= 3 {
        let p1 = trailing_punct_slice(tokens[1]);
        if p1.is_empty() {
            let w1 = tokens[1].to_ascii_lowercase();
            let p2 = trailing_punct_slice(tokens[2]);
            let w2 = tokens[2][..tokens[2].len() - p2.len()].to_ascii_lowercase();
            if !w1.is_empty() && !w2.is_empty() {
                let candidate_hyphen = format!("{w1}-{w2}");
                if let Some(matched) =
                    find_matching_slash_command(&candidate_hyphen, repo_slash_commands)
                {
                    return Some((format!("/{matched}{p2}"), 3));
                }
                let candidate_colon = format!("{w1}:{w2}");
                if let Some(matched) =
                    find_matching_slash_command(&candidate_colon, repo_slash_commands)
                {
                    return Some((format!("/{matched}{p2}"), 3));
                }
            }
        }
    }

    let raw = tokens[1];
    let punct = trailing_punct_slice(raw);
    let core = raw[..raw.len() - punct.len()].to_ascii_lowercase();
    if let Some(matched) = find_matching_slash_command(&core, repo_slash_commands) {
        return Some((format!("/{matched}{punct}"), 2));
    }
    None
}

/// Returns the builtin or repo command equal to `candidate` ignoring ASCII case, in its own
/// spelling; builtins win. `None` for an empty candidate.
fn find_matching_slash_command(candidate: &str, repo_slash_commands: &[String]) -> Option<String> {
    if candidate.is_empty() {
        return None;
    }
    if let Some(&builtin) = BUILTIN_SLASH_COMMANDS
        .iter()
        .find(|cmd| cmd.eq_ignore_ascii_case(candidate))
    {
        return Some(builtin.to_owned());
    }
    repo_slash_commands.iter().find_map(|raw| {
        let clean = raw.trim().trim_start_matches('/');
        (!clean.is_empty() && clean.eq_ignore_ascii_case(candidate)).then(|| clean.to_owned())
    })
}

/// Parses `at <name words>` into `@<filename>` when the 1 to 4 words after `at` (longest first,
/// spoken `dot <ext>` folded) match a `repo_filenames` entry by alphanumeric key. Never invents a
/// name. Returns the mention with the last word's trailing punctuation and the tokens consumed.
fn try_parse_at_filename(tokens: &[&str], repo_filenames: &[String]) -> Option<(String, usize)> {
    if clean_alpha_lower(tokens[0]) != "at" || tokens.len() < 2 {
        return None;
    }
    let max_span = (tokens.len() - 1).min(4);
    for span in (1..=max_span).rev() {
        let slice = &tokens[1..=span];
        let last_punct = trailing_punct_slice(slice[span - 1]);
        let candidate_key = fold_spoken_filename_key(slice);
        if candidate_key.is_empty() {
            continue;
        }
        if let Some(matched) = repo_filenames
            .iter()
            .find(|fname| normalize_filename_key(fname) == candidate_key)
        {
            return Some((format!("@{matched}{last_punct}"), 1 + span));
        }
    }
    None
}

/// Joins the alphanumerics of each word in `slice` lowercased, folding `dot <ext>` to `<ext>` when
/// the extension is in [`CODE_EXTENSIONS`], so `live app dot rs` keys as `liveapprs`.
fn fold_spoken_filename_key(slice: &[&str]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < slice.len() {
        let raw = slice[i];
        let punct = trailing_punct_slice(raw);
        let core = raw[..raw.len() - punct.len()].to_ascii_lowercase();
        if core == "dot"
            && let Some(ext_raw) = slice.get(i + 1)
        {
            let ext_p = trailing_punct_slice(ext_raw);
            let ext = ext_raw[..ext_raw.len() - ext_p.len()].to_ascii_lowercase();
            if CODE_EXTENSIONS.contains(&ext.as_str()) {
                parts.push(ext);
                i += 2;
                continue;
            }
        }
        let cleaned: String = core.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        if !cleaned.is_empty() {
            parts.push(cleaned);
        }
        i += 1;
    }
    parts.join("")
}

/// Lowercased alphanumerics of `fname` (`live_app.rs` -> `liveapprs`), the key spoken names match.
fn normalize_filename_key(fname: &str) -> String {
    fname
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Replaces `tok`'s alphanumeric core with its [`TECH_ACRONYMS`] spelling when it has one, keeping
/// leading and trailing punctuation; other tokens come back unchanged.
fn apply_tech_acronym(tok: &str) -> String {
    let lead_len = tok
        .bytes()
        .take_while(|b| !b.is_ascii_alphanumeric())
        .count();
    let tail_len = tok
        .bytes()
        .rev()
        .take_while(|b| !b.is_ascii_alphanumeric())
        .count();
    if lead_len + tail_len >= tok.len() {
        return tok.to_owned();
    }
    let core = &tok[lead_len..tok.len() - tail_len];
    let lower = core.to_ascii_lowercase();
    if let Some(&(_, canonical)) = TECH_ACRONYMS.iter().find(|(k, _)| *k == lower) {
        format!(
            "{}{canonical}{}",
            &tok[..lead_len],
            &tok[tok.len() - tail_len..]
        )
    } else {
        tok.to_owned()
    }
}

/// Whether `tok` is a `«...»` sentinel, which must pass through verbatim.
fn is_sentinel(tok: &str) -> bool {
    tok.starts_with('«') && tok.ends_with('»')
}

/// `tok` lowercased, with non-letters trimmed from both ends.
fn clean_alpha_lower(tok: &str) -> String {
    tok.trim_matches(|c: char| !c.is_ascii_alphabetic())
        .to_ascii_lowercase()
}

/// The run of `.`, `,`, `?`, `!`, `;`, `:` at the end of `tok` (empty when none).
fn trailing_punct_slice(tok: &str) -> &str {
    let trimmed = tok.trim_end_matches(['.', ',', '?', '!', ';', ':']);
    &tok[trimmed.len()..]
}

/// `word` with its first char uppercased; empty for an empty word.
fn capitalize_ascii(word: &str) -> String {
    let mut chars = word.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(word.len());
    for up in first.to_uppercase() {
        out.push(up);
    }
    out.push_str(chars.as_str());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flags, paths, casing directives, acronyms and grounded `@filename` mentions format in the
    /// code profiles, and a prose profile (`Chat`) leaves the text untouched.
    #[test]
    fn formats_flags_paths_casing_acronyms_and_at_filenames() {
        let files = vec!["live_app.rs".to_owned(), "Cargo.toml".to_owned()];

        assert_eq!(
            format_code_mode(
                "run cargo test dash dash workspace dash p owo-core",
                AppProfile::Terminal,
                &files,
                &[]
            ),
            "run cargo test --workspace -p owo-core"
        );
        assert_eq!(
            format_code_mode(
                "open dot slash src slash main dot rs and tilde slash dot config",
                AppProfile::IdeCode,
                &files,
                &[]
            ),
            "open ./src/main.rs and ~/.config"
        );
        assert_eq!(
            format_code_mode(
                "rename camel case audio ring buffer to snake case pcm ring",
                AppProfile::IdeCode,
                &files,
                &[]
            ),
            "rename audioRingBuffer to pcm_ring"
        );
        assert_eq!(
            format_code_mode(
                "set screaming snake case max retry count in pascal case voice engine",
                AppProfile::IdeCode,
                &files,
                &[]
            ),
            "set MAX_RETRY_COUNT in VoiceEngine"
        );
        assert_eq!(
            format_code_mode(
                "check at live app dot rs for json api and macos coreml",
                AppProfile::IdeCode,
                &files,
                &[]
            ),
            "check @live_app.rs for JSON API and macOS CoreML"
        );
        assert_eq!(
            format_code_mode("dash dash workspace", AppProfile::Chat, &files, &[]),
            "dash dash workspace"
        );
    }
}
