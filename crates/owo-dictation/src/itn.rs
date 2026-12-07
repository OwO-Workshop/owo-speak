//! Pure-Rust hybrid Inverse Text Normalization (ITN) and conservative spoken punctuation.
//!
//! Tier A (`normalize_itn_pre_llm`) runs deterministically before LLM cleanup (and inside the
//! deterministic offline path) for unambiguous spoken forms: currency, percentages, clock times,
//! decimals/semver, calendar and ISO dates, and spoken URLs/emails. Tier B
//! (`apply_spoken_punctuation`) converts explicit spoken punctuation cues while skipping
//! article-preceded literal mentions (e.g. `"add a comma"`). All `«SNIP_N»` sentinel tokens are
//! preserved verbatim.

/// Month names mapped to canonical capitalized display spelling.
const MONTHS: &[(&str, &str)] = &[
    ("january", "January"),
    ("february", "February"),
    ("march", "March"),
    ("april", "April"),
    ("may", "May"),
    ("june", "June"),
    ("july", "July"),
    ("august", "August"),
    ("september", "September"),
    ("october", "October"),
    ("november", "November"),
    ("december", "December"),
];

/// Articles/determiners that indicate a following punctuation word is literal prose, not a command
/// (e.g. `"add a question mark"`, `"the comma"`).
const LITERAL_PUNCT_PRECEDING: &[&str] = &["a", "an", "the", "this", "that", "every", "one", "no"];

/// Known top-level domains recognized when folding spoken URLs and email addresses.
const KNOWN_TLDS: &[&str] = &[
    "com", "org", "net", "io", "dev", "ai", "edu", "gov", "co", "app", "rs", "sh", "me", "us", "uk",
];

/// Known fenced code-block language identifiers accepted immediately after `"code block"`.
const CODE_BLOCK_LANGUAGES: &[&str] = &[
    "rust",
    "python",
    "typescript",
    "ts",
    "javascript",
    "js",
    "bash",
    "sh",
    "zsh",
    "json",
    "toml",
    "yaml",
    "yml",
    "sql",
    "swift",
    "go",
    "html",
    "css",
    "diff",
    "markdown",
    "md",
    "metal",
];

/// Runs unambiguous Tier-A inverse text normalization while preserving `\n` structure and
/// `«SNIP_N»` sentinels verbatim.
#[must_use]
pub fn normalize_itn_pre_llm(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    text.split('\n')
        .map(normalize_line_itn)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Applies conservative Tier-B spoken punctuation directives (`new paragraph`, `new line`,
/// `comma`, `question mark`, `exclamation mark`, `semicolon`, `open paren`, `close paren`)
/// while skipping literal mentions preceded by articles (`"a comma"`, `"the question mark"`).
#[must_use]
pub fn apply_spoken_punctuation(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let lines: Vec<String> = text.split('\n').map(apply_spoken_punct_line).collect();
    lines.join("\n")
}

/// Runs Tier-A ITN over one line: at each token, tries URL, email, date, ISO date, currency,
/// percent, clock time, decimal/semver, then issue reference, in that order, and keeps the first
/// match.
///
/// Tokens are re-joined with single spaces. Sentinels pass through untouched. Currency, percent,
/// clock and decimal rewrites are skipped right after a leftover number word, so half of a split
/// spoken number never gets rewritten.
fn normalize_line_itn(line: &str) -> String {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.is_empty() {
        return String::new();
    }

    let mut out: Vec<String> = Vec::with_capacity(tokens.len());
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = tokens[i];
        // A number word no parser took (`four` in `four fifty dollars`) keeps the rest of that
        // spoken number as words instead of `four $50`.
        let loose_number = match out.as_slice() {
            [.., before, prev] if clean_alpha_key(prev) == "and" => is_loose_number_word(before),
            [.., prev] => is_loose_number_word(prev),
            [] => false,
        };
        if is_sentinel(tok) {
            out.push(tok.to_owned());
            i += 1;
            continue;
        }

        if let Some((url, consumed)) = try_parse_spoken_url(&tokens[i..]) {
            out.push(url);
            i += consumed;
            continue;
        }

        if let Some((email, consumed)) = try_parse_spoken_email(&tokens[i..]) {
            out.push(email);
            i += consumed;
            continue;
        }

        if let Some((date, consumed)) = try_parse_spoken_date(&tokens[i..]) {
            out.push(date);
            i += consumed;
            continue;
        }

        if let Some((date, consumed)) = try_parse_iso_date(&tokens[i..]) {
            out.push(date);
            i += consumed;
            continue;
        }

        if !loose_number && let Some((money, consumed)) = try_parse_currency(&tokens[i..]) {
            out.push(money);
            i += consumed;
            continue;
        }

        if !loose_number && let Some((pct, consumed)) = try_parse_percentage(&tokens[i..]) {
            out.push(pct);
            i += consumed;
            continue;
        }

        if !loose_number && let Some((time, consumed)) = try_parse_clock_time(&tokens[i..]) {
            out.push(time);
            i += consumed;
            continue;
        }

        if !loose_number && let Some((dec, consumed)) = try_parse_decimal_or_semver(&tokens[i..]) {
            out.push(dec);
            i += consumed;
            continue;
        }

        if let Some((issue_ref, consumed)) = try_parse_issue_ref(&tokens[i..]) {
            out.push(issue_ref);
            i += consumed;
            continue;
        }

        if let Some((q_label, consumed)) = try_parse_q_label(&tokens[i..]) {
            out.push(q_label);
            i += consumed;
            continue;
        }

        out.push(tok.to_owned());
        i += 1;
    }

    out.join(" ")
}

/// Applies Tier-B spoken punctuation to one line: structural cues (`new line`, `new paragraph`,
/// `bullet point`, `numbered item`, `code block` ... `end code block`) and single-word marks.
///
/// Cues right after an article (see [`LITERAL_PUNCT_PRECEDING`]) stay literal. Numbered items
/// count from 1 per line. Sentinels pass through untouched.
fn apply_spoken_punct_line(line: &str) -> String {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.is_empty() {
        return String::new();
    }

    let mut out = String::with_capacity(line.len());
    let mut prev_norm = String::new();
    let mut attach_next = false;
    let mut numbered_item_counter = 0usize;
    let mut in_code_block = false;
    let mut i = 0usize;

    while i < tokens.len() {
        let tok = tokens[i];
        if is_sentinel(tok) {
            push_token(&mut out, tok, &mut attach_next);
            prev_norm.clear();
            i += 1;
            continue;
        }

        let lower = clean_alpha_key(tok);
        let next_lower = tokens.get(i + 1).map(|t| clean_alpha_key(t));
        let prev_is_literal_det = LITERAL_PUNCT_PRECEDING.contains(&prev_norm.as_str());

        if in_code_block
            && lower == "end"
            && next_lower.as_deref() == Some("code")
            && tokens.get(i + 2).map(|t| clean_alpha_key(t)).as_deref() == Some("block")
        {
            trim_trailing_space(&mut out);
            if !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str("```\n");
            in_code_block = false;
            attach_next = true;
            prev_norm.clear();
            i += 3;
            continue;
        }

        if let Some(ref next) = next_lower {
            if lower == "new" && next == "paragraph" && !prev_is_literal_det {
                trim_trailing_space(&mut out);
                out.push_str("\n\n");
                attach_next = true;
                prev_norm.clear();
                i += 2;
                continue;
            }
            if lower == "new" && next == "line" && !prev_is_literal_det {
                trim_trailing_space(&mut out);
                out.push('\n');
                attach_next = true;
                prev_norm.clear();
                i += 2;
                continue;
            }
            if lower == "bullet" && next == "point" && !prev_is_literal_det {
                trim_trailing_space(&mut out);
                if !out.is_empty() && !out.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str("- ");
                attach_next = true;
                prev_norm.clear();
                i += 2;
                continue;
            }
            if lower == "numbered" && next == "item" && !prev_is_literal_det {
                numbered_item_counter = numbered_item_counter.saturating_add(1);
                trim_trailing_space(&mut out);
                if !out.is_empty() && !out.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str(&format!("{numbered_item_counter}. "));
                attach_next = true;
                prev_norm.clear();
                i += 2;
                continue;
            }
            if lower == "code" && next == "block" && !prev_is_literal_det {
                trim_trailing_space(&mut out);
                if in_code_block {
                    if !out.ends_with('\n') {
                        out.push('\n');
                    }
                    out.push_str("```");
                    in_code_block = false;
                    attach_next = false;
                    prev_norm.clear();
                    i += 2;
                } else {
                    if !out.is_empty() && !out.ends_with('\n') {
                        out.push('\n');
                    }
                    let mut consumed = 2usize;
                    let lang = tokens
                        .get(i + 2)
                        .filter(|_| i + 3 < tokens.len())
                        .map(|t| clean_alpha_key(t))
                        .filter(|k| CODE_BLOCK_LANGUAGES.contains(&k.as_str()));
                    out.push_str("```");
                    if let Some(ref lang_tag) = lang {
                        out.push_str(lang_tag);
                        consumed = 3;
                    }
                    out.push('\n');
                    in_code_block = true;
                    attach_next = true;
                    prev_norm.clear();
                    i += consumed;
                }
                continue;
            }
            if !prev_is_literal_det && !out.is_empty() {
                if lower == "question" && next == "mark" {
                    append_attached_punct(&mut out, '?');
                    prev_norm.clear();
                    i += 2;
                    continue;
                }
                if lower == "exclamation" && (next == "mark" || next == "point") {
                    append_attached_punct(&mut out, '!');
                    prev_norm.clear();
                    i += 2;
                    continue;
                }
                if lower == "open" && (next == "paren" || next == "parenthesis") {
                    push_token(&mut out, "(", &mut attach_next);
                    attach_next = true;
                    prev_norm.clear();
                    i += 2;
                    continue;
                }
                if lower == "close" && (next == "paren" || next == "parenthesis") {
                    append_attached_punct(&mut out, ')');
                    prev_norm.clear();
                    i += 2;
                    continue;
                }
            }
        }

        if lower == "newline" && !prev_is_literal_det {
            trim_trailing_space(&mut out);
            out.push('\n');
            attach_next = true;
            prev_norm.clear();
            i += 1;
            continue;
        }
        if !prev_is_literal_det && !out.is_empty() && tok.eq_ignore_ascii_case("comma") {
            append_attached_punct(&mut out, ',');
            prev_norm.clear();
            i += 1;
            continue;
        }
        if !prev_is_literal_det && !out.is_empty() && tok.eq_ignore_ascii_case("semicolon") {
            append_attached_punct(&mut out, ';');
            prev_norm.clear();
            i += 1;
            continue;
        }

        push_token(&mut out, tok, &mut attach_next);
        prev_norm = lower;
        i += 1;
    }

    if in_code_block {
        trim_trailing_space(&mut out);
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("```");
    }

    out
}

/// Appends `tok` to `out`, with a space first unless `out` is empty, ends in a newline, or
/// `attach_next` is set. Clears `attach_next`.
fn push_token(out: &mut String, tok: &str, attach_next: &mut bool) {
    if !out.is_empty() && !*attach_next && !out.ends_with('\n') {
        out.push(' ');
    }
    out.push_str(tok);
    *attach_next = false;
}

/// Removes trailing spaces (not newlines) from `out`.
fn trim_trailing_space(out: &mut String) {
    while out.ends_with(' ') {
        out.pop();
    }
}

/// Attaches `ch` to the end of `out` with no space before it, unless `out` already ends in `ch`.
fn append_attached_punct(out: &mut String, ch: char) {
    trim_trailing_space(out);
    if !out.ends_with(ch) {
        out.push(ch);
    }
}

/// Parses a spoken URL at the start of `tokens`: `https colon slash slash example dot com
/// slash docs` -> `https://example.com/docs`.
///
/// Needs `http`/`https`, then `colon` and/or `slash slash`, then a host with at least one `dot`.
/// Returns the URL (lowercased, trailing sentence punctuation kept) and the tokens consumed, or
/// `None` when the tokens are not a URL.
fn try_parse_spoken_url(tokens: &[&str]) -> Option<(String, usize)> {
    let first = clean_alpha_key(tokens[0]);
    if first != "https" && first != "http" {
        return None;
    }
    let mut idx = 1usize;
    if tokens.get(idx).map(|t| clean_alpha_key(t)).as_deref() == Some("colon") {
        idx += 1;
    }
    if tokens.get(idx).map(|t| clean_alpha_key(t)).as_deref() == Some("slash")
        && tokens.get(idx + 1).map(|t| clean_alpha_key(t)).as_deref() == Some("slash")
    {
        idx += 2;
    } else if idx == 1 {
        // Bare `http`/`https` with neither `colon` nor `slash slash` is prose
        // (`"https is required"`), not a URL.
        return None;
    }

    let mut host_parts: Vec<String> = Vec::new();
    let mut saw_dot = false;
    let mut url = format!("{first}://");
    let mut in_path = false;
    let mut trailing_punct = String::new();

    while idx < tokens.len() {
        let raw = tokens[idx];
        let key = clean_alnum_url_key(raw);
        if key.is_empty() {
            break;
        }
        if key == "dot" {
            if !in_path {
                saw_dot = true;
            }
            if !url.ends_with('.') && !url.ends_with('/') {
                url.push('.');
            }
            idx += 1;
            continue;
        }
        if key == "slash" {
            in_path = true;
            if !url.ends_with('/') {
                url.push('/');
            }
            idx += 1;
            continue;
        }
        if key == "dash" || key == "hyphen" {
            url.push('-');
            idx += 1;
            continue;
        }
        // A plain word not glued on by `://`, `.`, `/` or `-` is prose again, so the URL ends.
        let attached_sep =
            url.ends_with("://") || url.ends_with('.') || url.ends_with('/') || url.ends_with('-');
        if !attached_sep {
            break;
        }
        let punct = trailing_sentence_punct(raw);
        let clean_seg = raw.trim_end_matches(['.', ',', '?', '!', ';', ':']);
        if !in_path {
            host_parts.push(clean_seg.to_ascii_lowercase());
        }
        url.push_str(&clean_seg.to_ascii_lowercase());
        idx += 1;
        if !punct.is_empty() {
            trailing_punct = punct.to_owned();
            break;
        }
    }

    if !saw_dot || host_parts.len() < 2 {
        return None;
    }
    url.push_str(&trailing_punct);
    Some((url, idx))
}

/// Parses a spoken email at the start of `tokens`: `<local> [dot <local2>] at <domain> dot
/// <tld>` -> `local.local2@domain.tld`.
///
/// The TLD must be in [`KNOWN_TLDS`]. Returns the address (lowercased, trailing sentence
/// punctuation kept) and the tokens consumed, or `None`.
fn try_parse_spoken_email(tokens: &[&str]) -> Option<(String, usize)> {
    if tokens.len() < 5 {
        return None;
    }
    let mut local = String::new();
    let mut idx = 0usize;

    let first =
        tokens[0].trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-');
    if first.is_empty()
        || !first
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return None;
    }
    local.push_str(&first.to_ascii_lowercase());
    idx += 1;

    if tokens.get(idx).map(|t| clean_alpha_key(t)).as_deref() == Some("dot")
        && let Some(part2) = tokens.get(idx + 1)
    {
        let clean2 =
            part2.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-');
        if !clean2.is_empty() {
            local.push('.');
            local.push_str(&clean2.to_ascii_lowercase());
            idx += 2;
        }
    }

    if tokens.get(idx).map(|t| clean_alpha_key(t)).as_deref() != Some("at") {
        return None;
    }
    idx += 1;

    let domain_label = tokens.get(idx)?;
    let dom_clean = domain_label.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-');
    if dom_clean.is_empty() {
        return None;
    }
    idx += 1;

    if tokens.get(idx).map(|t| clean_alpha_key(t)).as_deref() != Some("dot") {
        return None;
    }
    idx += 1;

    let tld_raw = tokens.get(idx)?;
    let tld_punct = trailing_sentence_punct(tld_raw);
    let tld_clean = tld_raw
        .trim_end_matches(['.', ',', '?', '!', ';', ':'])
        .to_ascii_lowercase();
    if !KNOWN_TLDS.contains(&tld_clean.as_str()) {
        return None;
    }
    idx += 1;

    Some((
        format!(
            "{local}@{}.{tld_clean}{tld_punct}",
            dom_clean.to_ascii_lowercase()
        ),
        idx,
    ))
}

/// Parses a spoken date at the start of `tokens`: `march fifth` -> `March 5`, `may twenty first
/// twenty twenty six` -> `May 21, 2026`.
///
/// The day must be 1..=31. The year is read only when no sentence punctuation follows the day.
/// Returns the date and the tokens consumed, or `None`.
fn try_parse_spoken_date(tokens: &[&str]) -> Option<(String, usize)> {
    let first = clean_alpha_key(tokens[0]);
    let (_, month_name) = MONTHS.iter().find(|(k, _)| *k == first)?;
    if tokens.len() < 2 {
        return None;
    }

    let (day, day_consumed, day_punct) = parse_spoken_ordinal_day(&tokens[1..])?;
    if !(1..=31).contains(&day) {
        return None;
    }
    let mut consumed = 1 + day_consumed;

    if day_punct.is_empty()
        && let Some((year, yr_consumed, yr_punct)) = parse_spoken_year(&tokens[consumed..])
    {
        consumed += yr_consumed;
        return Some((format!("{month_name} {day}, {year}{yr_punct}"), consumed));
    }

    Some((format!("{month_name} {day}{day_punct}"), consumed))
}

/// Parses a spoken ISO date at the start of `tokens`: `twenty twenty six dash zero six dash zero
/// one` -> `2026-06-01`.
///
/// Month and day must be 1..=12 and 1..=31; a single digit may lead with `zero` or `oh`. Only
/// the last word may carry sentence punctuation. Returns the date (that punctuation kept) and the
/// tokens consumed, or `None`.
fn try_parse_iso_date(tokens: &[&str]) -> Option<(String, usize)> {
    let (year, mut idx, year_punct) = parse_spoken_year(tokens)?;
    if !year_punct.is_empty() {
        return None;
    }
    let mut parts = [0u64; 2];
    for (part, max) in parts.iter_mut().zip([12, 31]) {
        let dash = tokens.get(idx)?;
        if clean_alpha_key(dash) != "dash" || !trailing_sentence_punct(dash).is_empty() {
            return None;
        }
        idx += 1;
        let zero_led = matches!(clean_alpha_key(tokens.get(idx)?).as_str(), "zero" | "oh");
        if zero_led {
            idx += 1;
        }
        let (val, consumed) = parse_cardinal_number(tokens.get(idx..)?)?;
        if !(1..=max).contains(&val) || (zero_led && val > 9) {
            return None;
        }
        *part = val;
        idx += consumed;
    }
    let (last, inner) = tokens[..idx].split_last()?;
    if inner.iter().any(|t| !trailing_sentence_punct(t).is_empty()) {
        return None;
    }
    let punct = trailing_sentence_punct(last);
    Some((
        format!("{year}-{:02}-{:02}{punct}", parts[0], parts[1]),
        idx,
    ))
}

/// Parses spoken money at the start of `tokens`: `two point five million dollars` -> `$2.5
/// million`, `three dollars and fifty cents` -> `$3.50`, `five dollars` -> `$5`, `fifty cents`
/// -> `$0.50`.
///
/// Cents must be under 100. Returns the amount and the tokens consumed, or `None`.
fn try_parse_currency(tokens: &[&str]) -> Option<(String, usize)> {
    if let Some((dec_str, dec_consumed, _)) = parse_number_or_decimal(tokens)
        && let Some(scale_tok) = tokens.get(dec_consumed)
    {
        let scale_key = clean_alpha_key(scale_tok);
        if matches!(scale_key.as_str(), "thousand" | "million" | "billion")
            && let Some(unit_tok) = tokens.get(dec_consumed + 1)
            && matches!(clean_alpha_key(unit_tok).as_str(), "dollar" | "dollars")
        {
            let punct = trailing_sentence_punct(unit_tok);
            return Some((format!("${dec_str} {scale_key}{punct}"), dec_consumed + 2));
        }
    }

    let (amount, num_consumed) = parse_cardinal_number(tokens)?;
    let unit_tok = tokens.get(num_consumed)?;
    let unit_key = clean_alpha_key(unit_tok);

    if matches!(unit_key.as_str(), "dollar" | "dollars") {
        let unit_punct = trailing_sentence_punct(unit_tok);
        let mut idx = num_consumed + 1;
        if unit_punct.is_empty() {
            let mut cents_start = idx;
            if tokens
                .get(cents_start)
                .map(|t| clean_alpha_key(t))
                .as_deref()
                == Some("and")
            {
                cents_start += 1;
            }
            if let Some((cents, c_consumed)) = parse_cardinal_number(&tokens[cents_start..])
                && cents < 100
                && let Some(cent_unit) = tokens.get(cents_start + c_consumed)
                && matches!(clean_alpha_key(cent_unit).as_str(), "cent" | "cents")
            {
                let punct = trailing_sentence_punct(cent_unit);
                idx = cents_start + c_consumed + 1;
                return Some((format!("${amount}.{cents:02}{punct}"), idx));
            }
        }
        return Some((format!("${amount}{unit_punct}"), idx));
    }

    if matches!(unit_key.as_str(), "cent" | "cents") && amount < 100 {
        let punct = trailing_sentence_punct(unit_tok);
        return Some((format!("$0.{amount:02}{punct}"), num_consumed + 1));
    }

    None
}

/// Parses `<number> percent` at the start of `tokens`: `ninety nine point nine percent` ->
/// `99.9%`, `5 percent` -> `5%`.
///
/// Returns `None` when sentence punctuation sits between the number and `percent`.
fn try_parse_percentage(tokens: &[&str]) -> Option<(String, usize)> {
    let (num_str, consumed, num_punct) = parse_number_or_decimal(tokens)?;
    if !num_punct.is_empty() {
        return None;
    }
    let next = tokens.get(consumed)?;
    if clean_alpha_key(next) != "percent" {
        return None;
    }
    let punct = trailing_sentence_punct(next);
    Some((format!("{num_str}%{punct}"), consumed + 1))
}

/// Parses a spoken clock time at the start of `tokens`: `nine o'clock` -> `9:00`, `ten oh five
/// pm` (or `ten zero five pm`) -> `10:05 PM`, `three thirty pm` -> `3:30 PM`.
///
/// The hour must be 1..=12, and every form but `o'clock` needs an AM/PM word. Returns the time
/// and the tokens consumed, or `None`.
fn try_parse_clock_time(tokens: &[&str]) -> Option<(String, usize)> {
    let (hour, h_consumed) = parse_hour_token(tokens[0])?;
    if !(1..=12).contains(&hour) {
        return None;
    }
    let mut idx = h_consumed;

    if let Some(next) = tokens.get(idx) {
        let nk = next
            .trim_end_matches(['.', ',', '?', '!', ';', ':'])
            .to_ascii_lowercase();
        if nk == "o'clock" || nk == "oclock" {
            let punct = trailing_sentence_punct(next);
            return Some((format!("{hour}:00{punct}"), idx + 1));
        }
    }

    let mut minutes: Option<u64> = None;
    if idx < tokens.len() {
        if matches!(clean_alpha_key(tokens[idx]).as_str(), "oh" | "zero")
            && let Some(m_tok) = tokens.get(idx + 1)
            && let Some(m_val) = small_cardinal(clean_alpha_key(m_tok).as_str())
            && (1..=9).contains(&m_val)
        {
            minutes = Some(m_val);
            idx += 2;
        } else if let Some((m_val, m_consumed)) = parse_minute_number(&tokens[idx..]) {
            minutes = Some(m_val);
            idx += m_consumed;
        }
    }

    // Require AM/PM suffix for spoken clock times (avoid converting `"three cats"` or `"four ten"`
    // without time cues).
    let meridiem_tok = tokens.get(idx)?;
    let (meridiem, punct) = parse_meridiem(meridiem_tok)?;
    idx += 1;

    let min_val = minutes.unwrap_or(0);
    Some((format!("{hour}:{min_val:02} {meridiem}{punct}"), idx))
}

/// Parses a spoken decimal or dotted version at the start of `tokens`: `three point one four`
/// -> `3.14`, `two point one point zero` -> `2.1.0`.
///
/// Needs at least one `point`. After each `point` it reads a run of single digits, or else one
/// digit token or one cardinal. Returns the text (trailing sentence punctuation kept) and the
/// tokens consumed, or `None`.
fn try_parse_decimal_or_semver(tokens: &[&str]) -> Option<(String, usize)> {
    let (first_num, mut idx) = parse_single_numeric_component(tokens)?;
    if tokens.get(idx).map(|t| clean_alpha_key(t)).as_deref() != Some("point") {
        return None;
    }

    let mut out = first_num;
    let mut saw_point = false;
    let mut trailing_punct = String::new();

    while tokens.get(idx).map(|t| clean_alpha_key(t)).as_deref() == Some("point") {
        let after_point = &tokens[idx + 1..];
        if after_point.is_empty() {
            break;
        }
        let mut frac = String::new();
        let mut frac_consumed = 0usize;
        while let Some(tok) = after_point.get(frac_consumed) {
            let key = clean_alnum_key(tok);
            if let Some(d) = single_digit_word(&key) {
                frac.push(d);
                frac_consumed += 1;
                let p = trailing_sentence_punct(tok);
                if !p.is_empty() {
                    trailing_punct = p.to_owned();
                    break;
                }
            } else if frac_consumed == 0
                && !key.is_empty()
                && key.chars().all(|c| c.is_ascii_digit())
            {
                frac.push_str(&key);
                frac_consumed = 1;
                trailing_punct = trailing_sentence_punct(tok).to_owned();
                break;
            } else if frac_consumed == 0
                && let Some((val, c)) = parse_cardinal_number(after_point)
            {
                frac.push_str(&val.to_string());
                frac_consumed = c;
                trailing_punct = trailing_sentence_punct(after_point[c - 1]).to_owned();
                break;
            } else {
                break;
            }
        }
        if frac.is_empty() {
            break;
        }
        saw_point = true;
        out.push('.');
        out.push_str(&frac);
        idx += 1 + frac_consumed;
        if !trailing_punct.is_empty() {
            break;
        }
    }

    if !saw_point {
        return None;
    }
    out.push_str(&trailing_punct);
    Some((out, idx))
}

/// Parses spoken issue/PR numbers (`"hash 51"` -> `"#51"`, `"hash fifty one"` -> `"#51"`),
/// strictly requiring a positive numeric token immediately following `"hash"` so prose such as
/// `"hash collisions"` is untouched. Returns `None` when another number word follows the parsed
/// number (`"hash four fifty"`), so a split number never becomes a wrong reference.
fn try_parse_issue_ref(tokens: &[&str]) -> Option<(String, usize)> {
    if tokens.len() < 2 || clean_alpha_key(tokens[0]) != "hash" {
        return None;
    }
    let second = tokens[1];
    let second_punct = trailing_sentence_punct(second);
    let second_core = &second[..second.len() - second_punct.len()];
    if !second_core.is_empty()
        && second_core.len() <= 6
        && second_core.bytes().all(|b| b.is_ascii_digit())
    {
        return Some((format!("#{second_core}{second_punct}"), 2));
    }
    if let Some((num, consumed)) = parse_cardinal_number(&tokens[1..])
        && (1..=999_999).contains(&num)
        && !tokens
            .get(1 + consumed)
            .is_some_and(|t| is_loose_number_word(t))
    {
        let punct = trailing_sentence_punct(tokens[consumed]);
        return Some((format!("#{num}{punct}"), 1 + consumed));
    }
    None
}

/// Parses spoken Q-label pairs (`"Q one"` .. `"Q twenty"` or `"Q 1"` .. `"Q 20"` -> `"Q1"` ..
/// `"Q20"`), preserving trailing sentence punctuation on the number token. Skips `"q"` with
/// trailing punctuation (`"Q. one"`), delimited numbers (`"Q (one)"`), split trailing numbers
/// (`"Q four fifty."`), and number phrases followed by decimal/currency/percent cues.
fn try_parse_q_label(tokens: &[&str]) -> Option<(String, usize)> {
    if tokens.len() < 2 || !tokens[0].eq_ignore_ascii_case("q") {
        return None;
    }
    let second = tokens[1];
    if !second
        .bytes()
        .next()
        .is_some_and(|b| b.is_ascii_alphanumeric())
    {
        return None;
    }
    let blocks_q_label = |next_tok: &str| {
        let key = clean_alnum_key(next_tok);
        is_spoken_number_word(&key)
            || matches!(
                key.as_str(),
                "hundred"
                    | "thousand"
                    | "point"
                    | "percent"
                    | "dollar"
                    | "dollars"
                    | "cent"
                    | "cents"
            )
    };
    let second_punct = trailing_sentence_punct(second);
    let second_core = &second[..second.len() - second_punct.len()];
    if !second_core.is_empty()
        && second_core.len() <= 2
        && second_core.bytes().all(|b| b.is_ascii_digit())
        && let Ok(num) = second_core.parse::<u64>()
        && (1..=20).contains(&num)
        && (!second_punct.is_empty() || !tokens.get(2).is_some_and(|t| blocks_q_label(t)))
    {
        return Some((format!("Q{num}{second_punct}"), 2));
    }
    if let Some((num, consumed)) = parse_cardinal_number(&tokens[1..])
        && (1..=20).contains(&num)
    {
        let punct = trailing_sentence_punct(tokens[consumed]);
        if !punct.is_empty() || !tokens.get(1 + consumed).is_some_and(|t| blocks_q_label(t)) {
            return Some((format!("Q{num}{punct}"), 1 + consumed));
        }
    }
    None
}

/// Reads a decimal, a spoken cardinal, or a digit token at the start of `tokens`.
///
/// Returns the number text without trailing punctuation, the tokens consumed, and that
/// punctuation separately, or `None`.
fn parse_number_or_decimal(tokens: &[&str]) -> Option<(String, usize, String)> {
    if let Some((dec, consumed)) = try_parse_decimal_or_semver(tokens) {
        let punct = trailing_sentence_punct(&dec).to_owned();
        let clean = dec[..dec.len() - punct.len()].to_owned();
        return Some((clean, consumed, punct));
    }
    if let Some((num, consumed)) = parse_cardinal_number(tokens) {
        let punct = trailing_sentence_punct(tokens[consumed - 1]).to_owned();
        return Some((num.to_string(), consumed, punct));
    }
    if let Some(first) = tokens.first() {
        let punct = trailing_sentence_punct(first);
        let stripped = &first[..first.len() - punct.len()];
        if !stripped.is_empty()
            && stripped.bytes().all(|b| b.is_ascii_digit() || b == b'.')
            && stripped.bytes().any(|b| b.is_ascii_digit())
        {
            return Some((stripped.to_owned(), 1, punct.to_owned()));
        }
    }
    None
}

/// Reads one digit token, or else one spoken cardinal, at the start of `tokens`. Returns its
/// digits and the tokens consumed, or `None`.
fn parse_single_numeric_component(tokens: &[&str]) -> Option<(String, usize)> {
    let first = tokens.first()?;
    let key = clean_alnum_key(first);
    if !key.is_empty() && key.chars().all(|c| c.is_ascii_digit()) {
        return Some((key, 1));
    }
    let (val, consumed) = parse_cardinal_number(tokens)?;
    Some((val.to_string(), consumed))
}

/// Reads a spoken cardinal at the start of `tokens`: `one thousand two hundred fifty` -> 1250.
///
/// Stops at the first word that can't extend the number (see [`extends_spoken_number`]), so
/// `four fifty` reads as 4 with one token consumed, and `zero` never grows (`zero five` is 0).
/// `and` joins only right after `hundred`/`thousand` (see [`joins_after_scale`]), and a scale word
/// never multiplies a number already past it (`one hundred and two hundred` stops). Returns the
/// value and the tokens consumed, or `None` when no number word leads or the value overflows
/// `u64`.
fn parse_cardinal_number(tokens: &[&str]) -> Option<(u64, usize)> {
    let mut total: u64 = 0;
    let mut current: u64 = 0;
    let mut consumed = 0usize;

    for (i, tok) in tokens.iter().enumerate() {
        let key = clean_alpha_key(tok);
        if let Some(val) = small_cardinal(&key) {
            if consumed > 0
                && ((total == 0 && current == 0) || !extends_spoken_number(current, val))
            {
                break;
            }
            current = current.checked_add(val)?;
            consumed += 1;
        } else if key == "and"
            && consumed > 0
            && trailing_sentence_punct(tok).is_empty()
            && joins_after_scale(
                tokens[i - 1],
                tokens.get(i + 1).copied(),
                tokens.get(i + 2).copied(),
            )
        {
            consumed += 1;
        } else if key == "hundred" && consumed > 0 && (1..100).contains(&current) {
            current = current.checked_mul(100)?;
            consumed += 1;
        } else if key == "thousand" && consumed > 0 && current > 0 && total == 0 {
            total = current.checked_mul(1_000)?;
            current = 0;
            consumed += 1;
        } else {
            break;
        }
    }

    if consumed == 0 {
        None
    } else {
        Some((total.checked_add(current)?, consumed))
    }
}

/// Whether number word `val` continues a spoken number whose running value is `current`.
///
/// Only a clean slot (`0`, or right after `hundred` / `thousand`) or a bare tens word followed by
/// a unit may grow, so `four fifty` and `nineteen ninety` split instead of adding to 54 / 109.
pub(crate) fn extends_spoken_number(current: u64, val: u64) -> bool {
    let rem = current % 100;
    rem == 0 || (rem >= 20 && rem.is_multiple_of(10) && val < 10)
}

/// Whether an `and` between `prev` and `next` continues a spoken number: `one hundred and fifty`.
///
/// Only after `hundred`/`thousand` with no sentence punctuation, and only before a nonzero
/// number word that `after` doesn't scale, so `one hundred and dollars` stops at `hundred` and
/// `one hundred and two hundred` reads as two numbers.
pub(crate) fn joins_after_scale(prev: &str, next: Option<&str>, after: Option<&str>) -> bool {
    let scales = |t: &str| matches!(clean_alpha_key(t).as_str(), "hundred" | "thousand");
    trailing_sentence_punct(prev).is_empty()
        && scales(prev)
        && next.is_some_and(|n| small_cardinal(&clean_alpha_key(n)).is_some_and(|v| v > 0))
        && !after.is_some_and(|a| scales(a) || clean_alpha_key(a) == "million")
}

/// Whether lowercased `word` is number data: a spoken number word (`zero` through `ninety`,
/// `oh`) or a digit token.
#[must_use]
pub fn is_spoken_number_word(word: &str) -> bool {
    small_cardinal(word).is_some()
        || word == "oh"
        || (!word.is_empty() && word.bytes().all(|b| b.is_ascii_digit()))
}

/// Whether `tok` is a spoken or digit number word with no sentence punctuation after it.
fn is_loose_number_word(tok: &str) -> bool {
    let key = clean_alnum_key(tok);
    trailing_sentence_punct(tok).is_empty()
        && (small_cardinal(&key).is_some()
            || matches!(key.as_str(), "hundred" | "thousand" | "oh")
            || (!key.is_empty() && key.bytes().all(|b| b.is_ascii_digit())))
}

/// Reads an hour from one digit token or one spoken cardinal word, unchecked for range.
fn parse_hour_token(tok: &str) -> Option<(u64, usize)> {
    let key = clean_alnum_key(tok);
    if let Ok(n) = key.parse::<u64>() {
        return Some((n, 1));
    }
    small_cardinal(&key).map(|n| (n, 1))
}

/// Reads minutes at the start of `tokens`: a digit token under 60, or a spoken cardinal in
/// 10..60. Returns the value and the tokens consumed, or `None`.
fn parse_minute_number(tokens: &[&str]) -> Option<(u64, usize)> {
    let first = tokens.first()?;
    let key = clean_alnum_key(first);
    if let Ok(n) = key.parse::<u64>()
        && n < 60
    {
        return Some((n, 1));
    }
    let (val, consumed) = parse_cardinal_number(tokens)?;
    if (10..60).contains(&val) {
        Some((val, consumed))
    } else {
        None
    }
}

/// Reads `am`/`pm` (with or without dots) from one token. Returns `AM`/`PM` and any trailing
/// sentence punctuation, or `None`.
fn parse_meridiem(tok: &str) -> Option<(&'static str, String)> {
    let trimmed = tok.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower == "am" || lower == "a.m" || lower == "a.m." {
        return Some(("AM", String::new()));
    }
    if lower == "pm" || lower == "p.m" || lower == "p.m." {
        return Some(("PM", String::new()));
    }
    let punct = trailing_sentence_punct(trimmed);
    let base = &lower[..lower.len() - punct.len()];
    match base {
        "am" | "a.m" | "a.m." => Some(("AM", punct.to_owned())),
        "pm" | "p.m" | "p.m." => Some(("PM", punct.to_owned())),
        _ => None,
    }
}

/// Reads an ordinal day at the start of `tokens`: `fifth` -> 5, `twenty first`..`thirty
/// ninth` -> 21..39 (the caller range-checks).
///
/// Returns the day, the tokens consumed, and trailing sentence punctuation, or `None`.
fn parse_spoken_ordinal_day(tokens: &[&str]) -> Option<(u64, usize, String)> {
    let first = clean_alpha_key(tokens[0]);
    if (first == "twenty" || first == "thirty")
        && let Some(second_tok) = tokens.get(1)
    {
        let base = if first == "twenty" { 20 } else { 30 };
        let second = clean_alpha_key(second_tok);
        if let Some(unit) = simple_ordinal(&second)
            && (1..=9).contains(&unit)
        {
            return Some((
                base + unit,
                2,
                trailing_sentence_punct(second_tok).to_owned(),
            ));
        }
    }
    if let Some(val) = simple_ordinal(&first) {
        return Some((val, 1, trailing_sentence_punct(tokens[0]).to_owned()));
    }
    None
}

/// Reads a year at the start of `tokens`: a 4-digit token in 1900..=2099, or `nineteen` /
/// `twenty` plus a cardinal under 100 (`twenty twenty six` -> 2026).
///
/// Returns the year, the tokens consumed, and trailing sentence punctuation, or `None`.
fn parse_spoken_year(tokens: &[&str]) -> Option<(u64, usize, String)> {
    if tokens.is_empty() {
        return None;
    }
    let first_key = clean_alnum_key(tokens[0]);
    if first_key.len() == 4
        && let Ok(yr) = first_key.parse::<u64>()
        && (1900..=2099).contains(&yr)
    {
        return Some((yr, 1, trailing_sentence_punct(tokens[0]).to_owned()));
    }
    if tokens.len() >= 2 {
        let century = match clean_alpha_key(tokens[0]).as_str() {
            "nineteen" => 1900,
            "twenty" => 2000,
            _ => return None,
        };
        if let Some((rem, consumed)) = parse_cardinal_number(&tokens[1..])
            && rem < 100
        {
            let punct = trailing_sentence_punct(tokens[consumed]).to_owned();
            return Some((century + rem, 1 + consumed, punct));
        }
    }
    None
}

/// Maps `first`..`twentieth` and `thirtieth` to their values.
fn simple_ordinal(word: &str) -> Option<u64> {
    match word {
        "first" => Some(1),
        "second" => Some(2),
        "third" => Some(3),
        "fourth" => Some(4),
        "fifth" => Some(5),
        "sixth" => Some(6),
        "seventh" => Some(7),
        "eighth" => Some(8),
        "ninth" => Some(9),
        "tenth" => Some(10),
        "eleventh" => Some(11),
        "twelfth" => Some(12),
        "thirteenth" => Some(13),
        "fourteenth" => Some(14),
        "fifteenth" => Some(15),
        "sixteenth" => Some(16),
        "seventeenth" => Some(17),
        "eighteenth" => Some(18),
        "nineteenth" => Some(19),
        "twentieth" => Some(20),
        "thirtieth" => Some(30),
        _ => None,
    }
}

/// Maps `zero`/`oh`..`nine` to a digit character.
fn single_digit_word(word: &str) -> Option<char> {
    match word {
        "zero" | "oh" => Some('0'),
        "one" => Some('1'),
        "two" => Some('2'),
        "three" => Some('3'),
        "four" => Some('4'),
        "five" => Some('5'),
        "six" => Some('6'),
        "seven" => Some('7'),
        "eight" => Some('8'),
        "nine" => Some('9'),
        _ => None,
    }
}

/// Maps `zero`..`nineteen` and the tens words `twenty`..`ninety` to their values.
fn small_cardinal(word: &str) -> Option<u64> {
    match word {
        "zero" => Some(0),
        "one" => Some(1),
        "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "thirteen" => Some(13),
        "fourteen" => Some(14),
        "fifteen" => Some(15),
        "sixteen" => Some(16),
        "seventeen" => Some(17),
        "eighteen" => Some(18),
        "nineteen" => Some(19),
        "twenty" => Some(20),
        "thirty" => Some(30),
        "forty" => Some(40),
        "fifty" => Some(50),
        "sixty" => Some(60),
        "seventy" => Some(70),
        "eighty" => Some(80),
        "ninety" => Some(90),
        _ => None,
    }
}

/// Whether `tok` is a `«SNIP_N»` snippet sentinel that every pass must leave untouched.
fn is_sentinel(tok: &str) -> bool {
    tok.starts_with('«') && tok.ends_with('»')
}

/// Lowercases `tok` after trimming non-letters from both ends.
fn clean_alpha_key(tok: &str) -> String {
    tok.trim_matches(|c: char| !c.is_ascii_alphabetic())
        .to_ascii_lowercase()
}

/// Lowercases `tok` after trimming non-alphanumerics from both ends.
fn clean_alnum_key(tok: &str) -> String {
    tok.trim_matches(|c: char| !c.is_ascii_alphanumeric())
        .to_ascii_lowercase()
}

/// Lowercases `tok` after trimming everything but alphanumerics, `-` and `_` from both ends.
fn clean_alnum_url_key(tok: &str) -> String {
    tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_')
        .to_ascii_lowercase()
}

/// Returns the run of `. , ? ! ; :` at the end of `tok` (empty if none).
fn trailing_sentence_punct(tok: &str) -> &str {
    let trimmed = tok.trim_end_matches(['.', ',', '?', '!', ';', ':']);
    &tok[trimmed.len()..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_currency_percent_time_dates_decimals_and_urls() {
        assert_eq!(
            normalize_itn_pre_llm("it costs three dollars and fifty cents"),
            "it costs $3.50"
        );
        assert_eq!(
            normalize_itn_pre_llm("raised two point five million dollars"),
            "raised $2.5 million"
        );
        assert_eq!(
            normalize_itn_pre_llm("confidence is ninety nine point nine percent"),
            "confidence is 99.9%"
        );
        assert_eq!(
            normalize_itn_pre_llm("meet at four thirty pm or nine am"),
            "meet at 4:30 PM or 9:00 AM"
        );
        assert_eq!(
            normalize_itn_pre_llm("release version two point one point zero"),
            "release version 2.1.0"
        );
        assert_eq!(
            normalize_itn_pre_llm("shipped on december fourth twenty twenty six"),
            "shipped on December 4, 2026"
        );
        assert_eq!(
            normalize_itn_pre_llm("email alice dot smith at example dot com"),
            "email alice.smith@example.com"
        );
        assert_eq!(
            normalize_itn_pre_llm("visit https colon slash slash example dot com slash docs"),
            "visit https://example.com/docs"
        );
        assert_eq!(
            normalize_itn_pre_llm("send «SNIP_0» at three pm"),
            "send «SNIP_0» at 3:00 PM"
        );
    }

    #[test]
    fn spoken_number_compounds_never_concatenate() {
        // Issue #115: `four fifty` is $4.50 or $450, never $54; ambiguous money stays spoken.
        assert_eq!(
            normalize_itn_pre_llm("it was four fifty dollars"),
            "it was four fifty dollars"
        );
        assert_eq!(
            normalize_itn_pre_llm("four dollars and fifty cents"),
            "$4.50"
        );
        assert_eq!(normalize_itn_pre_llm("one hundred fifty dollars"), "$150");
        assert_eq!(normalize_itn_pre_llm("four hundred fifty dollars"), "$450");
        assert_eq!(
            normalize_itn_pre_llm("two thousand twenty six dollars"),
            "$2026"
        );
        assert_eq!(normalize_itn_pre_llm("fifty five dollars"), "$55");
        assert_eq!(
            normalize_itn_pre_llm("four fifty percent"),
            "four fifty percent"
        );
        // Times: `four fifty` reads as a clock time only with a meridiem cue.
        assert_eq!(
            normalize_itn_pre_llm("meet at four fifty pm"),
            "meet at 4:50 PM"
        );
        assert_eq!(
            normalize_itn_pre_llm("meet at four fifty"),
            "meet at four fifty"
        );
        assert_eq!(
            normalize_itn_pre_llm("born march fifth nineteen ninety nine"),
            "born March 5, 1999"
        );
        assert_eq!(
            normalize_itn_pre_llm("nineteen ninety dollars"),
            "nineteen ninety dollars"
        );
        assert_eq!(
            normalize_itn_pre_llm("call five five five one two one two"),
            "call five five five one two one two"
        );
        assert_eq!(normalize_itn_pre_llm("room one oh one"), "room one oh one");
        assert_eq!(normalize_itn_pre_llm("at one oh one pm"), "at 1:01 PM");
        // Leftovers of a split number never start a new rewrite mid-number.
        assert_eq!(
            normalize_itn_pre_llm("four hundred and four fifty dollars"),
            "four hundred and four fifty dollars"
        );
        assert_eq!(normalize_itn_pre_llm("4 fifty dollars"), "4 fifty dollars");
        assert_eq!(
            normalize_itn_pre_llm("at four ten oh five pm"),
            "at four ten oh five pm"
        );
        assert_eq!(
            normalize_itn_pre_llm("close hash four fifty"),
            "close hash four fifty"
        );
        assert_eq!(normalize_itn_pre_llm("and five dollars"), "and $5");
    }

    #[test]
    fn hundred_and_joins_and_zero_never_leads_a_number() {
        assert_eq!(
            normalize_itn_pre_llm("one hundred and fifty dollars"),
            "$150"
        );
        assert_eq!(
            normalize_itn_pre_llm("three hundred and five dollars"),
            "$305"
        );
        assert_eq!(
            normalize_itn_pre_llm("two thousand and twenty six dollars"),
            "$2026"
        );
        assert_eq!(
            normalize_itn_pre_llm("one hundred and dollars"),
            "one hundred and dollars"
        );
        assert_eq!(
            normalize_itn_pre_llm("zero five dollars"),
            "zero five dollars"
        );
        assert_eq!(normalize_itn_pre_llm("zero dollars"), "$0");
        assert_eq!(normalize_itn_pre_llm("zero point five percent"), "0.5%");
        assert_eq!(normalize_itn_pre_llm("at ten zero five pm"), "at 10:05 PM");
        assert_eq!(
            normalize_itn_pre_llm("before twenty twenty six dash zero six dash zero one."),
            "before 2026-06-01."
        );
        assert_eq!(
            normalize_itn_pre_llm("twenty twenty six dash twelve dash thirty one"),
            "2026-12-31"
        );
        assert_eq!(
            normalize_itn_pre_llm("twenty twenty six dash thirteen dash one"),
            "twenty twenty six dash thirteen dash one"
        );
        assert_eq!(
            normalize_itn_pre_llm("twenty twenty six dash zero twelve dash one"),
            "twenty twenty six dash zero twelve dash one"
        );
        assert_eq!(
            normalize_itn_pre_llm("twenty twenty six dash zero six dash twenty. five came"),
            "twenty twenty six dash zero six dash twenty. five came"
        );
        assert_eq!(
            normalize_itn_pre_llm("between one hundred and two hundred dollars"),
            "between one hundred and two hundred dollars"
        );
        assert_eq!(
            normalize_itn_pre_llm("one thousand and two thousand dollars"),
            "one thousand and two thousand dollars"
        );
        assert_eq!(
            normalize_itn_pre_llm("zero hundred dollars"),
            "zero hundred dollars"
        );
        assert_eq!(
            normalize_itn_pre_llm("one hundred and. fifty dollars"),
            "one hundred and. fifty dollars"
        );
    }

    #[test]
    fn spoken_punctuation_skips_literal_article_mentions() {
        assert_eq!(
            apply_spoken_punctuation("hello comma how are you question mark"),
            "hello, how are you?"
        );
        assert_eq!(
            apply_spoken_punctuation("first line new line second line new paragraph third"),
            "first line\nsecond line\n\nthird"
        );
        assert_eq!(
            apply_spoken_punctuation("remember to add a comma and a question mark"),
            "remember to add a comma and a question mark"
        );
    }

    #[test]
    fn normalizes_spoken_q_labels_narrowly() {
        assert_eq!(normalize_itn_pre_llm("check Q five"), "check Q5");
        assert_eq!(
            normalize_itn_pre_llm("q one, q twelve, and Q twenty:"),
            "Q1, Q12, and Q20:"
        );
        assert_eq!(
            normalize_itn_pre_llm("review Q 5 and q 14."),
            "review Q5 and Q14."
        );
        assert_eq!(normalize_itn_pre_llm("Q one Q two"), "Q1 Q2");
        assert_eq!(
            normalize_itn_pre_llm("Q twenty one is out of range"),
            "Q twenty one is out of range"
        );
        assert_eq!(normalize_itn_pre_llm("Q zero stays"), "Q zero stays");
        assert_eq!(normalize_itn_pre_llm("Q. one stays"), "Q. one stays");
        assert_eq!(
            normalize_itn_pre_llm("Q four fifty stays"),
            "Q four fifty stays"
        );
        assert_eq!(normalize_itn_pre_llm("Q four fifty."), "Q four fifty.");
        assert_eq!(
            normalize_itn_pre_llm("one Q one, two Q two"),
            "one Q1, two Q2"
        );
        assert_eq!(normalize_itn_pre_llm("Q one point five"), "Q 1.5");
        assert_eq!(
            normalize_itn_pre_llm("Q five dollars and Q five percent"),
            "Q $5 and Q 5%"
        );
        assert_eq!(normalize_itn_pre_llm("Q (one) stays"), "Q (one) stays");
        assert_eq!(normalize_itn_pre_llm("cue five stays"), "cue five stays");
    }
}
