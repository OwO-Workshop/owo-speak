//! Pure-Rust hybrid Inverse Text Normalization (ITN) and conservative spoken punctuation.
//!
//! Tier A (`normalize_itn_pre_llm`) runs deterministically before LLM cleanup (and inside the
//! deterministic offline path) for unambiguous spoken forms: currency, percentages, clock times,
//! decimals/semver, calendar dates, and spoken URLs/emails. Tier B (`apply_spoken_punctuation`)
//! converts explicit spoken punctuation cues while skipping article-preceded literal mentions
//! (e.g. `"add a comma"`). All `«SNIP_N»` sentinel tokens are preserved verbatim.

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

        // 1. Spoken URL: `https colon slash slash example dot com [slash path...]`
        if let Some((url, consumed)) = try_parse_spoken_url(&tokens[i..]) {
            out.push(url);
            i += consumed;
            continue;
        }

        // 2. Spoken Email: `alice [dot smith] at example dot com`
        if let Some((email, consumed)) = try_parse_spoken_email(&tokens[i..]) {
            out.push(email);
            i += consumed;
            continue;
        }

        // 3. Calendar Date: `march fifth [twenty twenty six]` / `may twenty first`
        if let Some((date, consumed)) = try_parse_spoken_date(&tokens[i..]) {
            out.push(date);
            i += consumed;
            continue;
        }

        // 4. Currency: `three dollars and fifty cents`, `two point five million dollars`, `five dollars`, `fifty cents`
        if !loose_number && let Some((money, consumed)) = try_parse_currency(&tokens[i..]) {
            out.push(money);
            i += consumed;
            continue;
        }

        // 5. Percentage: `twenty five percent`, `ninety nine point nine percent`, `5 percent`
        if !loose_number && let Some((pct, consumed)) = try_parse_percentage(&tokens[i..]) {
            out.push(pct);
            i += consumed;
            continue;
        }

        // 6. Clock Time: `three thirty pm`, `nine am`, `nine o'clock`, `ten oh five pm`
        if !loose_number && let Some((time, consumed)) = try_parse_clock_time(&tokens[i..]) {
            out.push(time);
            i += consumed;
            continue;
        }

        // 7. Decimal / Semver: `two point one point zero` -> `2.1.0`, `three point one four` -> `3.14`
        if !loose_number && let Some((dec, consumed)) = try_parse_decimal_or_semver(&tokens[i..]) {
            out.push(dec);
            i += consumed;
            continue;
        }

        // 8. Issue / PR reference: `hash 51` -> `#51`, `hash fifty one` -> `#51`.
        if let Some((issue_ref, consumed)) = try_parse_issue_ref(&tokens[i..]) {
            out.push(issue_ref);
            i += consumed;
            continue;
        }

        out.push(tok.to_owned());
        i += 1;
    }

    out.join(" ")
}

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

        // Three-word structural directive: `"end code block"` closes an open fenced code block.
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

        // Two-word structural / punctuation directives.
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

        // Single-word conservative directives.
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

fn push_token(out: &mut String, tok: &str, attach_next: &mut bool) {
    if !out.is_empty() && !*attach_next && !out.ends_with('\n') {
        out.push(' ');
    }
    out.push_str(tok);
    *attach_next = false;
}

fn trim_trailing_space(out: &mut String) {
    while out.ends_with(' ') {
        out.pop();
    }
}

fn append_attached_punct(out: &mut String, ch: char) {
    trim_trailing_space(out);
    if !out.ends_with(ch) {
        out.push(ch);
    }
}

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
        // Require explicit `colon slash slash` or `slash slash` after `http`/`https` so normal
        // prose like `"https is required"` is untouched.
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
        // Stop once we have a valid host with dot and encounter a regular space-separated word
        // that is neither preceded by `.` / `/` / `-` nor followed by `dot` / `slash`.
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

fn try_parse_spoken_email(tokens: &[&str]) -> Option<(String, usize)> {
    // Pattern: `<local_part> [dot <local_part2>] at <domain> dot <tld>`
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

    // Optional `dot <part>` inside local part (e.g. `alice dot smith at ...`).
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

    // Optional spoken 4-digit year (e.g. `twenty twenty six` -> `2026`, `nineteen ninety nine` -> `1999`).
    if day_punct.is_empty()
        && let Some((year, yr_consumed, yr_punct)) = parse_spoken_year(&tokens[consumed..])
    {
        consumed += yr_consumed;
        return Some((format!("{month_name} {day}, {year}{yr_punct}"), consumed));
    }

    Some((format!("{month_name} {day}{day_punct}"), consumed))
}

fn try_parse_currency(tokens: &[&str]) -> Option<(String, usize)> {
    // 1. Scale phrase: `two point five million dollars` -> `$2.5 million`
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

    // 2. Integer dollars (+ optional `and <N> cents`) or standalone `<N> cents`.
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

fn try_parse_clock_time(tokens: &[&str]) -> Option<(String, usize)> {
    let (hour, h_consumed) = parse_hour_token(tokens[0])?;
    if !(1..=12).contains(&hour) {
        return None;
    }
    let mut idx = h_consumed;

    // `nine o'clock` -> `9:00`
    if let Some(next) = tokens.get(idx) {
        let nk = next
            .trim_end_matches(['.', ',', '?', '!', ';', ':'])
            .to_ascii_lowercase();
        if nk == "o'clock" || nk == "oclock" {
            let punct = trailing_sentence_punct(next);
            return Some((format!("{hour}:00{punct}"), idx + 1));
        }
    }

    // Optional minutes: `oh five`, `thirty`, `forty five`, `15`
    let mut minutes: Option<u64> = None;
    if idx < tokens.len() {
        if clean_alpha_key(tokens[idx]) == "oh"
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

fn try_parse_decimal_or_semver(tokens: &[&str]) -> Option<(String, usize)> {
    // Must contain at least one `point` between numeric components (`two point one point zero`).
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
        // After `point`, either read consecutive single digits (`one four` -> `14`) or a single
        // cardinal/digit component (`zero` -> `0`, `14` -> `14`).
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
/// `"hash collisions"` is untouched.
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

fn parse_single_numeric_component(tokens: &[&str]) -> Option<(String, usize)> {
    let first = tokens.first()?;
    let key = clean_alnum_key(first);
    if !key.is_empty() && key.chars().all(|c| c.is_ascii_digit()) {
        return Some((key, 1));
    }
    let (val, consumed) = parse_cardinal_number(tokens)?;
    Some((val.to_string(), consumed))
}

fn parse_cardinal_number(tokens: &[&str]) -> Option<(u64, usize)> {
    let mut total: u64 = 0;
    let mut current: u64 = 0;
    let mut consumed = 0usize;

    for tok in tokens {
        let key = clean_alpha_key(tok);
        if let Some(val) = small_cardinal(&key) {
            if consumed > 0 && !extends_spoken_number(current, val) {
                break;
            }
            current = current.checked_add(val)?;
            consumed += 1;
        } else if key == "hundred" && consumed > 0 {
            let base = if current == 0 { 1 } else { current };
            current = base.checked_mul(100)?;
            consumed += 1;
        } else if key == "thousand" && consumed > 0 {
            let base = if current == 0 { 1 } else { current };
            total = total.checked_add(base.checked_mul(1_000)?)?;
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

/// Whether `tok` is a spoken or digit number word with no sentence punctuation after it.
fn is_loose_number_word(tok: &str) -> bool {
    let key = clean_alnum_key(tok);
    trailing_sentence_punct(tok).is_empty()
        && (small_cardinal(&key).is_some()
            || matches!(key.as_str(), "hundred" | "thousand" | "oh")
            || (!key.is_empty() && key.bytes().all(|b| b.is_ascii_digit())))
}

fn parse_hour_token(tok: &str) -> Option<(u64, usize)> {
    let key = clean_alnum_key(tok);
    if let Ok(n) = key.parse::<u64>() {
        return Some((n, 1));
    }
    small_cardinal(&key).map(|n| (n, 1))
}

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

fn parse_spoken_ordinal_day(tokens: &[&str]) -> Option<(u64, usize, String)> {
    let first = clean_alpha_key(tokens[0]);
    // Compound ordinals: `twenty first`..`thirty first`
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

fn parse_spoken_year(tokens: &[&str]) -> Option<(u64, usize, String)> {
    // Handles `"twenty twenty six"` -> `2026`, `"nineteen ninety nine"` -> `1999`, `"2026"`.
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

fn is_sentinel(tok: &str) -> bool {
    tok.starts_with('«') && tok.ends_with('»')
}

fn clean_alpha_key(tok: &str) -> String {
    tok.trim_matches(|c: char| !c.is_ascii_alphabetic())
        .to_ascii_lowercase()
}

fn clean_alnum_key(tok: &str) -> String {
    tok.trim_matches(|c: char| !c.is_ascii_alphanumeric())
        .to_ascii_lowercase()
}

fn clean_alnum_url_key(tok: &str) -> String {
    tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_')
        .to_ascii_lowercase()
}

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
        // Sentinels untouched.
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
        // Years: `nineteen ninety` is never 109.
        assert_eq!(
            normalize_itn_pre_llm("born march fifth nineteen ninety nine"),
            "born March 5, 1999"
        );
        assert_eq!(
            normalize_itn_pre_llm("nineteen ninety dollars"),
            "nineteen ninety dollars"
        );
        // Phone-like digit runs and `one oh one` stay as spoken digits.
        assert_eq!(
            normalize_itn_pre_llm("call five five five one two one two"),
            "call five five five one two one two"
        );
        assert_eq!(normalize_itn_pre_llm("room one oh one"), "room one oh one");
        assert_eq!(normalize_itn_pre_llm("at one oh one pm"), "at 1:01 PM");
        // Leftovers of a split number never start a new rewrite mid-number.
        assert_eq!(
            normalize_itn_pre_llm("one hundred and fifty dollars"),
            "one hundred and fifty dollars"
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
}
