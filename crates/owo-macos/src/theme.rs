//! Standalone-first Unified OwO Theme Loader (`~/.config/owo/owo.toml` +
//! optional `.owo-spec/themes/themes.json` + optional `~/.config/owo/mux.toml` fallback)
//! with canonical [`OwOTokens`] fallback and zero-restart `mtime` hot-reload.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::SystemTime;

use crate::hud::{HudState, HudTheme, OwOColor, OwOTokens, blend_tint};

/// Maximum accepted byte size for `owo.toml` / `mux.toml` theme reads (`64 KiB`); a larger
/// file is ignored, so a hostile or runaway config cannot balloon memory on every poll.
pub const MAX_THEME_CONFIG_BYTES: usize = 64 * 1024;
/// Maximum accepted byte size for `.owo-spec/themes/themes.json` catalog reads (`256 KiB`); a
/// larger file is ignored.
pub const MAX_THEME_CATALOG_BYTES: usize = 256 * 1024;

/// Default canonical preset identifier matching `.owo-spec/themes/themes.json` (`defaultPreset`).
pub const DEFAULT_THEME_PRESET: &str = "owo_brass";

/// Canonical shared OwO Line themes catalog embedded at compile time from
/// `.owo-spec/themes/themes.json` so `OwO Speak.app` renders all 9 OwO Line themes
/// even when launched outside the repository.
pub const EMBEDDED_THEMES_JSON: &str = include_str!("../../../.owo-spec/themes/themes.json");

/// All 9 canonical OwO Line shared theme preset identifiers from `.owo-spec/themes/themes.json`.
///
/// A hand copy of the catalog's ids; a parity test fails when the two drift.
pub const SHARED_THEME_PRESETS: &[&str] = &[
    "owo_brass",
    "midnight",
    "nord",
    "gruvbox",
    "catppuccin",
    "tokyo_night",
    "monochrome_dark",
    "slate_light",
    "monochrome_light",
];

/// Resolved OwO Line color palette applied to the floating OwO Pill HUD and Metal waveform.
///
/// Defaults verbatim to canonical [`OwOTokens`] (`.owo-spec/tokens/tokens.json`) so OwO Speak
/// works 100% standalone with zero dependency on OwO Mux or synced theme files.
#[derive(Debug, Clone, PartialEq)]
pub struct UnifiedTheme {
    /// Active theme preset identifier as the catalog spells it (e.g. `"owo_brass"`,
    /// `"midnight"`, `"high-contrast"`).
    pub preset_id: String,
    /// Capsule primary surface (default: [`OwOTokens::ANODIZED`] `#101113`).
    pub surface: OwOColor,
    /// Recessed surface for pressed controls (default: [`OwOTokens::RECESSED`] `#121417`).
    pub recessed: OwOColor,
    /// Milled surface for cancel button resting fill (default: [`OwOTokens::MILLED`] `#17191D`).
    pub milled: OwOColor,
    /// Elevated surface for commit button fill (default: [`OwOTokens::ELEVATED`] `#1F2228`).
    pub elevated: OwOColor,
    /// Primary ink for waveform highlights and commit glyph (default: [`OwOTokens::WARM_INK`] `#ECEAE4`).
    pub ink: OwOColor,
    /// Muted ink for cancel glyph (default: [`OwOTokens::MUTED`] `#8C8F96`).
    pub muted: OwOColor,
    /// Brand / resting accent (default: [`OwOTokens::SATIN_BRASS`] `#C8A86B`).
    pub accent: OwOColor,
    /// Explicit accent color override from `[theme]` (`accent` / `accent_hex`), when supplied.
    ///
    /// Also copied into `accent`; kept apart so the resting, listening and meeting states can
    /// use it in place of their own accents.
    pub custom_accent_override: Option<OwOColor>,
    /// Default 1 pt capsule hairline border (default: opaque `#262930`).
    pub border: OwOColor,
    /// Listening waveform accent (default: [`OwOTokens::TELEMETRY_CYAN`] `#39C5CF`).
    pub listening_accent: OwOColor,
    /// Command Mode waveform/border accent (default: [`OwOTokens::SATIN_BRASS`] `#C8A86B`).
    pub command_accent: OwOColor,
    /// Processing waveform accent (default: [`OwOTokens::WORKING_AMBER`] `#E3B341`).
    pub processing_accent: OwOColor,
    /// Commit flash accent (default: [`OwOTokens::STATUS_GREEN`] `#56D364`).
    pub committed_accent: OwOColor,
    /// Error alert accent (default: [`OwOTokens::ALERT_CORAL`] `#FF6A5C`).
    pub error_accent: OwOColor,
    /// Sleeping state accent (default: [`OwOTokens::SLEEPING_INDIGO`] `#282A5C`).
    pub sleeping_accent: OwOColor,
}

impl Default for UnifiedTheme {
    /// [`UnifiedTheme::owo_brass`].
    fn default() -> Self {
        Self::owo_brass()
    }
}

impl UnifiedTheme {
    /// Canonical OwO Brass palette matching `.owo-spec/themes/themes.json` (`owo_brass`)
    /// and `.owo-spec/tokens/tokens.json` verbatim.
    pub fn owo_brass() -> Self {
        Self {
            preset_id: DEFAULT_THEME_PRESET.to_owned(),
            surface: OwOTokens::ANODIZED,
            recessed: OwOTokens::RECESSED,
            milled: OwOTokens::MILLED,
            elevated: OwOTokens::ELEVATED,
            ink: OwOTokens::WARM_INK,
            muted: OwOTokens::MUTED,
            accent: OwOTokens::SATIN_BRASS,
            custom_accent_override: None,
            border: OwOColor::rgb(38, 41, 48),
            listening_accent: OwOTokens::TELEMETRY_CYAN,
            command_accent: OwOTokens::SATIN_BRASS,
            processing_accent: OwOTokens::WORKING_AMBER,
            committed_accent: OwOTokens::STATUS_GREEN,
            error_accent: OwOTokens::ALERT_CORAL,
            sleeping_accent: OwOTokens::SLEEPING_INDIGO,
        }
    }

    /// Resolves any of the 9 canonical OwO Line presets (plus aliases) from the embedded
    /// `.owo-spec/themes/themes.json` catalog, or legacy fallback presets (`anodized-brass`,
    /// `high-contrast`), when no external `themes.json` override is supplied.
    ///
    /// Keys match case-insensitively with `_` and `-` equal. Returns `None` for an unknown
    /// preset.
    pub fn builtin_preset(preset: &str) -> Option<Self> {
        if let Some(catalog) = embedded_themes_catalog()
            && let Some(found) = lookup_catalog_preset(catalog, preset)
        {
            return Some(found);
        }
        let normalized = normalize_preset_key(preset);
        match normalized.as_str() {
            "owo-brass" | "anodized-brass" => Some(Self::owo_brass()),
            "high-contrast" => Some(Self {
                preset_id: "high-contrast".to_owned(),
                surface: OwOColor::rgb(0, 0, 0),
                recessed: OwOColor::rgb(10, 10, 10),
                milled: OwOColor::rgb(18, 18, 18),
                elevated: OwOColor::rgb(34, 34, 34),
                ink: OwOColor::rgb(255, 255, 255),
                muted: OwOColor::rgb(208, 208, 208),
                accent: OwOTokens::BRASS_HIGHLIGHT,
                border: OwOColor::rgba(255, 255, 255, 0.45),
                ..Self::owo_brass()
            }),
            _ => None,
        }
    }

    /// Projects this resolved [`UnifiedTheme`] onto the per-state [`HudTheme`] consumed by
    /// [`crate::hud::OwOPillWindow`] and [`crate::metal_waveform::MetalWaveformRenderer`].
    ///
    /// Each state picks its accent, border and glass tint; `custom_accent_override` replaces
    /// the accent only for resting, listening and meeting recording. Surfaces and glyphs come
    /// straight from the theme.
    pub fn hud_theme_for_state(&self, state: HudState) -> HudTheme {
        let (accent, border, glass_tint) = match state {
            HudState::Hidden => (
                OwOTokens::IDLE_VIOLET,
                self.border,
                self.surface.with_alpha(0.92),
            ),
            HudState::Resting => (
                self.custom_accent_override.unwrap_or(self.accent),
                self.border,
                self.surface.with_alpha(0.92),
            ),
            HudState::Starting => (
                OwOTokens::STARLIGHT,
                OwOTokens::STARLIGHT.with_alpha(0.42),
                blend_tint(self.surface, OwOTokens::STARLIGHT, 0.06, 0.92),
            ),
            HudState::Listening => {
                let accent = self.custom_accent_override.unwrap_or(self.listening_accent);
                (
                    accent,
                    self.border,
                    blend_tint(self.surface, accent, 0.05, 0.92),
                )
            }
            HudState::CommandListening => (
                self.command_accent,
                self.command_accent.with_alpha(0.65),
                blend_tint(self.surface, self.command_accent, 0.09, 0.93),
            ),
            HudState::Processing => (
                self.processing_accent,
                self.accent.with_alpha(0.34),
                blend_tint(self.surface, self.processing_accent, 0.07, 0.92),
            ),
            HudState::MeetingRecording => {
                let accent = self.custom_accent_override.unwrap_or(self.listening_accent);
                (
                    accent,
                    self.accent.with_alpha(0.55),
                    blend_tint(self.surface, accent, 0.08, 0.93),
                )
            }
            HudState::MeetingDetected => (
                self.accent,
                self.accent.with_alpha(0.55),
                blend_tint(self.surface, self.accent, 0.08, 0.92),
            ),
            HudState::Committed => (
                self.committed_accent,
                self.committed_accent.with_alpha(0.55),
                blend_tint(self.surface, self.committed_accent, 0.10, 0.92),
            ),
            HudState::Error => (
                self.error_accent,
                self.error_accent.with_alpha(0.65),
                blend_tint(self.surface, self.error_accent, 0.10, 0.93),
            ),
            HudState::Sleeping => (
                self.sleeping_accent,
                OwOTokens::IDLE_VIOLET.with_alpha(0.32),
                blend_tint(self.surface, self.sleeping_accent, 0.14, 0.88),
            ),
        };

        HudTheme {
            surface: self.surface,
            glass_tint,
            accent,
            secondary_ink: self.ink,
            border,
            cancel_surface: self.milled,
            cancel_surface_pressed: self.recessed,
            cancel_glyph: self.muted,
            cancel_glyph_muted: self.muted,
            commit_surface: self.elevated,
            commit_glyph: self.ink,
        }
    }
}

/// Filesystem paths consulted by [`load_unified_theme`] and [`ThemeWatcher`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThemePaths {
    /// Primary shared OwO hub configuration (`~/.config/owo/owo.toml`).
    pub owo_toml: PathBuf,
    /// Optional fallback OwO Mux configuration (`~/.config/owo/mux.toml`).
    pub mux_toml: Option<PathBuf>,
    /// Optional synced `.owo-spec/themes/themes.json` preset catalog.
    pub themes_json: Option<PathBuf>,
}

impl ThemePaths {
    /// Constructs standard paths rooted at `home` (`~/.config/owo/{owo,mux}.toml`).
    pub fn from_home(home: &Path, themes_json: Option<PathBuf>) -> Self {
        let cfg_dir = home.join(".config").join("owo");
        Self {
            owo_toml: cfg_dir.join("owo.toml"),
            mux_toml: Some(cfg_dir.join("mux.toml")),
            themes_json,
        }
    }

    /// Resolves canonical macOS paths from `$HOME`, discovering an optional synced `themes.json`
    /// from `OWO_SPEAK_THEMES_JSON`, the app bundle `Resources/themes.json`, or `.owo-spec/themes/themes.json`.
    ///
    /// Returns `None` when `$HOME` is unset.
    pub fn default_paths() -> Option<Self> {
        let home = PathBuf::from(std::env::var_os("HOME")?);
        let themes_json = discover_themes_json_path();
        Some(Self::from_home(&home, themes_json))
    }
}

/// First existing file of: `$OWO_SPEAK_THEMES_JSON`, `<bundle>/Contents/Resources/themes.json`
/// next to the running executable, `./.owo-spec/themes/themes.json`; else `None`.
fn discover_themes_json_path() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("OWO_SPEAK_THEMES_JSON") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(macos_dir) = exe.parent()
        && let Some(contents_dir) = macos_dir.parent()
    {
        let bundled = contents_dir.join("Resources").join("themes.json");
        if bundled.is_file() {
            return Some(bundled);
        }
    }
    let spec_local = PathBuf::from(".owo-spec/themes/themes.json");
    if spec_local.is_file() {
        return Some(spec_local);
    }
    None
}

/// Parses `#RGB`, `#RRGGBB`, `#RRGGBBAA`, or `rgba(r, g, b, a)` into an [`OwOColor`].
///
/// Fails closed (`None`) on malformed, non-ASCII, or out-of-range inputs with zero panics.
/// Also accepts `rgb(r, g, b)`; function names are case-insensitive, surrounding whitespace is
/// trimmed, and input over 64 bytes is rejected.
pub fn parse_color_spec(raw: &str) -> Option<OwOColor> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return None;
    }

    if let Some(hex) = trimmed.strip_prefix('#') {
        return parse_hex_digits(hex);
    }

    let lower = trimmed.to_ascii_lowercase();
    if let Some(inner) = lower
        .strip_prefix("rgba(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let mut parts = inner.split(',').map(str::trim);
        let r: u8 = parts.next()?.parse().ok()?;
        let g: u8 = parts.next()?.parse().ok()?;
        let b: u8 = parts.next()?.parse().ok()?;
        let a: f32 = parts.next()?.parse().ok()?;
        if parts.next().is_some() || !a.is_finite() || !(0.0..=1.0).contains(&a) {
            return None;
        }
        return Some(OwOColor::rgba(r, g, b, a));
    }

    if let Some(inner) = lower.strip_prefix("rgb(").and_then(|s| s.strip_suffix(')')) {
        let mut parts = inner.split(',').map(str::trim);
        let r: u8 = parts.next()?.parse().ok()?;
        let g: u8 = parts.next()?.parse().ok()?;
        let b: u8 = parts.next()?.parse().ok()?;
        if parts.next().is_some() {
            return None;
        }
        return Some(OwOColor::rgb(r, g, b));
    }

    None
}

/// Parses the digits after `#`: 3 (each nibble doubled), 6, or 8 (alpha last, `/ 255`) hex
/// digits; any other length or a non-hex digit gives `None`.
fn parse_hex_digits(hex: &str) -> Option<OwOColor> {
    let bytes = hex.as_bytes();
    match bytes.len() {
        3 => {
            let r = parse_hex_nibble(bytes[0])?;
            let g = parse_hex_nibble(bytes[1])?;
            let b = parse_hex_nibble(bytes[2])?;
            Some(OwOColor::rgb(r * 17, g * 17, b * 17))
        }
        6 => {
            let r = parse_hex_byte(bytes[0], bytes[1])?;
            let g = parse_hex_byte(bytes[2], bytes[3])?;
            let b = parse_hex_byte(bytes[4], bytes[5])?;
            Some(OwOColor::rgb(r, g, b))
        }
        8 => {
            let r = parse_hex_byte(bytes[0], bytes[1])?;
            let g = parse_hex_byte(bytes[2], bytes[3])?;
            let b = parse_hex_byte(bytes[4], bytes[5])?;
            let a = parse_hex_byte(bytes[6], bytes[7])?;
            Some(OwOColor::rgba(r, g, b, f32::from(a) / 255.0))
        }
        _ => None,
    }
}

/// One ASCII hex digit, either case, to `0..=15`.
fn parse_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Two ASCII hex digits, high first, to one byte.
fn parse_hex_byte(hi: u8, lo: u8) -> Option<u8> {
    Some((parse_hex_nibble(hi)? << 4) | parse_hex_nibble(lo)?)
}

/// Trimmed, ASCII-lowercased, with `_` as `-`, so `Tokyo_Night` and `tokyo-night` match.
fn normalize_preset_key(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace('_', "-")
}

/// Extracted `[theme]` specification from `owo.toml` (or fallback `mux.toml`).
///
/// Every field is `None` when its key is absent or its color does not parse.
#[derive(Debug, Default)]
struct ParsedThemeSpec {
    /// Requested preset id, raw.
    preset: Option<String>,
    /// Overrides [`UnifiedTheme::surface`].
    surface: Option<OwOColor>,
    /// Overrides [`UnifiedTheme::recessed`].
    recessed: Option<OwOColor>,
    /// Overrides [`UnifiedTheme::milled`].
    milled: Option<OwOColor>,
    /// Overrides [`UnifiedTheme::elevated`].
    elevated: Option<OwOColor>,
    /// Overrides [`UnifiedTheme::ink`].
    ink: Option<OwOColor>,
    /// Overrides [`UnifiedTheme::muted`].
    muted: Option<OwOColor>,
    /// Overrides [`UnifiedTheme::accent`] and sets the custom accent override.
    accent: Option<OwOColor>,
    /// Overrides [`UnifiedTheme::border`].
    border: Option<OwOColor>,
}

impl ParsedThemeSpec {
    /// `true` when no field is set, so the file falls through to `mux.toml`.
    fn is_empty(&self) -> bool {
        self.preset.is_none()
            && self.surface.is_none()
            && self.recessed.is_none()
            && self.milled.is_none()
            && self.elevated.is_none()
            && self.ink.is_none()
            && self.muted.is_none()
            && self.accent.is_none()
            && self.border.is_none()
    }

    /// Takes every field `other` sets; fields it leaves `None` keep their value.
    fn overlay(&mut self, other: Self) {
        if other.preset.is_some() {
            self.preset = other.preset;
        }
        if other.surface.is_some() {
            self.surface = other.surface;
        }
        if other.recessed.is_some() {
            self.recessed = other.recessed;
        }
        if other.milled.is_some() {
            self.milled = other.milled;
        }
        if other.elevated.is_some() {
            self.elevated = other.elevated;
        }
        if other.ink.is_some() {
            self.ink = other.ink;
        }
        if other.muted.is_some() {
            self.muted = other.muted;
        }
        if other.accent.is_some() {
            self.accent = other.accent;
        }
        if other.border.is_some() {
            self.border = other.border;
        }
    }
}

/// Loads and resolves [`UnifiedTheme`] from `paths`, failing closed gracefully to canonical
/// [`OwOTokens`] (`UnifiedTheme::default()`) on missing, malformed, or oversized files.
///
/// `mux.toml` is read only when `owo.toml` yields no theme settings; the two never merge.
/// An unreadable catalog falls back to the embedded one.
pub fn load_unified_theme(paths: &ThemePaths) -> UnifiedTheme {
    let spec = read_theme_spec_from_toml(&paths.owo_toml)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            paths
                .mux_toml
                .as_deref()
                .and_then(read_theme_spec_from_toml)
                .filter(|s| !s.is_empty())
        });

    let catalog = paths
        .themes_json
        .as_deref()
        .and_then(read_themes_catalog_json);

    resolve_unified_theme(spec.as_ref(), catalog.as_ref())
}

/// Resolves `preset` against the configured `themes.json` catalog or
/// [`UnifiedTheme::builtin_preset`], returning `None` for unknown or oversized presets.
///
/// When `paths` is supplied, any explicit color overrides from `owo.toml` (or fallback
/// `mux.toml`) are applied on top of the resolved preset without letting the file's
/// `preset` field override the requested `preset`.
pub fn resolve_theme_for_preset(paths: Option<&ThemePaths>, preset: &str) -> Option<UnifiedTheme> {
    let trimmed = preset.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return None;
    }

    let catalog = paths
        .and_then(|p| p.themes_json.as_deref())
        .and_then(read_themes_catalog_json);

    let mut theme = catalog
        .as_ref()
        .and_then(|json| lookup_catalog_preset(json, trimmed))
        .or_else(|| UnifiedTheme::builtin_preset(trimmed))?;

    if let Some(p) = paths {
        let spec = read_theme_spec_from_toml(&p.owo_toml)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                p.mux_toml
                    .as_deref()
                    .and_then(read_theme_spec_from_toml)
                    .filter(|s| !s.is_empty())
            });
        if let Some(s) = spec.as_ref() {
            apply_spec_color_overrides(&mut theme, s);
        }
    }

    Some(theme)
}

/// Applies explicit color overrides from `spec` onto `theme`.
fn apply_spec_color_overrides(theme: &mut UnifiedTheme, spec: &ParsedThemeSpec) {
    if let Some(surface) = spec.surface {
        theme.surface = surface;
    }
    if let Some(recessed) = spec.recessed {
        theme.recessed = recessed;
    }
    if let Some(milled) = spec.milled {
        theme.milled = milled;
    }
    if let Some(elevated) = spec.elevated {
        theme.elevated = elevated;
    }
    if let Some(ink) = spec.ink {
        theme.ink = ink;
    }
    if let Some(muted) = spec.muted {
        theme.muted = muted;
    }
    if let Some(accent) = spec.accent {
        theme.accent = accent;
        theme.custom_accent_override = Some(accent);
    }
    if let Some(border) = spec.border {
        theme.border = border;
    }
}

/// Picks the base theme, then applies `spec`'s color overrides.
///
/// The base is `spec`'s preset from `catalog`, then the embedded catalog or built-ins, else
/// OwO Brass; a preset over 64 bytes is ignored. With no preset, the base is the catalog's
/// default preset, else OwO Brass.
fn resolve_unified_theme(
    spec: Option<&ParsedThemeSpec>,
    catalog: Option<&serde_json::Value>,
) -> UnifiedTheme {
    let requested_preset = spec
        .and_then(|s| s.preset.as_deref())
        .map(normalize_preset_key)
        .filter(|s| !s.is_empty() && s.len() <= 64);

    let mut theme = if let Some(preset) = requested_preset.as_deref() {
        catalog
            .and_then(|json| lookup_catalog_preset(json, preset))
            .or_else(|| UnifiedTheme::builtin_preset(preset))
            .unwrap_or_else(UnifiedTheme::owo_brass)
    } else {
        catalog
            .and_then(|json| lookup_catalog_preset(json, DEFAULT_THEME_PRESET))
            .unwrap_or_else(UnifiedTheme::owo_brass)
    };

    if let Some(s) = spec {
        apply_spec_color_overrides(&mut theme, s);
    }

    theme
}

/// Reads `path` as UTF-8 when it is a regular file of at most `max_bytes`, else `None`.
///
/// The read is capped at `max_bytes + 1` too, so a file that grows after the size check is
/// still rejected.
fn read_bounded_utf8(path: &Path, max_bytes: usize) -> Option<String> {
    let file = File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() > max_bytes as u64 {
        return None;
    }
    let mut limited = file.take((max_bytes as u64).saturating_add(1));
    let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0).min(max_bytes));
    limited.read_to_end(&mut buf).ok()?;
    if buf.len() > max_bytes {
        return None;
    }
    String::from_utf8(buf).ok()
}

/// Reads `[theme]` from a TOML config, overlaid by `[profiles.<active_profile>.theme]`.
///
/// Returns `None` when the file is unreadable, oversized or not a TOML table; a file without
/// theme keys gives an empty spec.
fn read_theme_spec_from_toml(path: &Path) -> Option<ParsedThemeSpec> {
    let raw = read_bounded_utf8(path, MAX_THEME_CONFIG_BYTES)?;
    let root: toml::Value = toml::from_str(&raw).ok()?;
    let root_table = root.as_table()?;

    let mut combined = ParsedThemeSpec::default();
    if let Some(theme_tbl) = root_table.get("theme").and_then(toml::Value::as_table) {
        combined.overlay(parse_toml_theme_table(theme_tbl));
    }

    if let Some(active_profile) = root_table
        .get("active_profile")
        .and_then(toml::Value::as_str)
        && let Some(profile_theme) = root_table
            .get("profiles")
            .and_then(toml::Value::as_table)
            .and_then(|profiles| profiles.get(active_profile))
            .and_then(toml::Value::as_table)
            .and_then(|profile| profile.get("theme"))
            .and_then(toml::Value::as_table)
    {
        combined.overlay(parse_toml_theme_table(profile_theme));
    }

    Some(combined)
}

/// Reads `preset` and each color (`<name>` or `<name>_hex`) from a theme table, then overlays
/// the optional `colors` and `overrides` sub-tables in that order.
fn parse_toml_theme_table(tbl: &toml::map::Map<String, toml::Value>) -> ParsedThemeSpec {
    let mut spec = ParsedThemeSpec {
        preset: tbl
            .get("preset")
            .and_then(toml::Value::as_str)
            .map(ToOwned::to_owned),
        surface: toml_color_from_keys(tbl, &["surface", "surface_hex"]),
        recessed: toml_color_from_keys(tbl, &["recessed", "recessed_hex"]),
        milled: toml_color_from_keys(tbl, &["milled", "milled_hex"]),
        elevated: toml_color_from_keys(tbl, &["elevated", "elevated_hex"]),
        ink: toml_color_from_keys(tbl, &["ink", "ink_hex"]),
        muted: toml_color_from_keys(tbl, &["muted", "muted_hex"]),
        accent: toml_color_from_keys(tbl, &["accent", "accent_hex"]),
        border: toml_color_from_keys(tbl, &["border", "border_hex"]),
    };

    for subkey in ["colors", "overrides"] {
        if let Some(sub) = tbl.get(subkey).and_then(toml::Value::as_table) {
            spec.overlay(ParsedThemeSpec {
                preset: None,
                surface: toml_color_from_keys(sub, &["surface", "surface_hex"]),
                recessed: toml_color_from_keys(sub, &["recessed", "recessed_hex"]),
                milled: toml_color_from_keys(sub, &["milled", "milled_hex"]),
                elevated: toml_color_from_keys(sub, &["elevated", "elevated_hex"]),
                ink: toml_color_from_keys(sub, &["ink", "ink_hex"]),
                muted: toml_color_from_keys(sub, &["muted", "muted_hex"]),
                accent: toml_color_from_keys(sub, &["accent", "accent_hex"]),
                border: toml_color_from_keys(sub, &["border", "border_hex"]),
            });
        }
    }

    spec
}

/// First of `keys` whose string value parses as a color; unparsable values are skipped.
fn toml_color_from_keys(
    tbl: &toml::map::Map<String, toml::Value>,
    keys: &[&str],
) -> Option<OwOColor> {
    for key in keys {
        if let Some(raw) = tbl.get(*key).and_then(toml::Value::as_str)
            && let Some(color) = parse_color_spec(raw)
        {
            return Some(color);
        }
    }
    None
}

/// [`EMBEDDED_THEMES_JSON`] parsed once per process; `None` if it does not parse.
fn embedded_themes_catalog() -> Option<&'static serde_json::Value> {
    static CATALOG: OnceLock<Option<serde_json::Value>> = OnceLock::new();
    CATALOG
        .get_or_init(|| serde_json::from_str(EMBEDDED_THEMES_JSON).ok())
        .as_ref()
}

/// Reads and parses an external `themes.json`; `None` when unreadable, oversized or invalid.
fn read_themes_catalog_json(path: &Path) -> Option<serde_json::Value> {
    let raw = read_bounded_utf8(path, MAX_THEME_CATALOG_BYTES)?;
    serde_json::from_str(&raw).ok()
}

/// Finds `preset_key` in a catalog and builds its theme, or `None`.
///
/// Accepts three shapes, tried in order: `{"themes": map|array}`, `{"presets": map|array}`,
/// and a top-level map of preset id to entry.
fn lookup_catalog_preset(catalog: &serde_json::Value, preset_key: &str) -> Option<UnifiedTheme> {
    let target = normalize_preset_key(preset_key);

    for container_key in ["themes", "presets"] {
        if let Some(container) = catalog.get(container_key)
            && let Some((resolved_id, found)) = find_preset_in_container(container, &target)
        {
            return Some(parse_json_theme_entry(&resolved_id, found));
        }
    }

    if let Some((resolved_id, found)) = find_preset_in_container(catalog, &target) {
        return Some(parse_json_theme_entry(&resolved_id, found));
    }

    None
}

/// Finds the entry for normalized key `target` in a map or array of presets.
///
/// A map matches on its key (object values only); an array matches an item's `id`, `slug` or
/// `name`, or any of its `aliases`. Returns the entry with its canonical id: its `id` field if
/// non-empty, else the map key or `target`.
fn find_preset_in_container<'a>(
    container: &'a serde_json::Value,
    target: &str,
) -> Option<(String, &'a serde_json::Value)> {
    if let Some(map) = container.as_object() {
        for (k, v) in map {
            if normalize_preset_key(k) == target && v.is_object() {
                let canonical_id = v
                    .get("id")
                    .and_then(serde_json::Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map_or_else(|| k.clone(), ToOwned::to_owned);
                return Some((canonical_id, v));
            }
        }
    } else if let Some(arr) = container.as_array() {
        for item in arr {
            let id = item
                .get("id")
                .or_else(|| item.get("slug"))
                .or_else(|| item.get("name"))
                .and_then(serde_json::Value::as_str);
            let matched_id = id.is_some_and(|id_str| normalize_preset_key(id_str) == target);
            let matched_alias = item
                .get("aliases")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|aliases| {
                    aliases.iter().any(|alias| {
                        alias
                            .as_str()
                            .is_some_and(|s| normalize_preset_key(s) == target)
                    })
                });
            if matched_id || matched_alias {
                let canonical_id = id
                    .filter(|s| !s.is_empty())
                    .map_or_else(|| target.to_owned(), ToOwned::to_owned);
                return Some((canonical_id, item));
            }
        }
    }
    None
}

/// Builds a theme from a catalog entry on an OwO Brass base.
///
/// Color layers apply in order `tokens`, `colors`, then the entry itself, so later layers win.
fn parse_json_theme_entry(preset_id: &str, entry: &serde_json::Value) -> UnifiedTheme {
    let mut theme = UnifiedTheme::owo_brass();
    theme.preset_id = preset_id.to_owned();

    let layers: [Option<&serde_json::Value>; 3] =
        [entry.get("tokens"), entry.get("colors"), Some(entry)];

    for layer in layers.into_iter().flatten() {
        apply_json_color_layer(&mut theme, layer);
    }

    theme
}

/// Sets each theme color that `node` names, under any of its OwO Speak, OwO Mux or
/// token-file key spellings; colors it does not name are left alone.
fn apply_json_color_layer(theme: &mut UnifiedTheme, node: &serde_json::Value) {
    if let Some(c) = json_color(node, &["surface", "bg_window", "background", "bg"])
        .or_else(|| json_nested_color(node, "surfaces", "anodized"))
    {
        theme.surface = c;
    }
    if let Some(c) = json_color(node, &["recessed", "bg_surface"])
        .or_else(|| json_nested_color(node, "surfaces", "recessed"))
    {
        theme.recessed = c;
    }
    if let Some(c) = json_color(node, &["milled", "bg_panel"])
        .or_else(|| json_nested_color(node, "surfaces", "milled"))
    {
        theme.milled = c;
    }
    if let Some(c) = json_color(node, &["elevated", "bg_surface_active", "bg_surface_hover"])
        .or_else(|| json_nested_color(node, "surfaces", "elevated"))
    {
        theme.elevated = c;
    }
    if let Some(c) = json_color(node, &["ink", "text_primary", "foreground", "fg", "text"])
        .or_else(|| json_nested_color(node, "ink", "primary"))
    {
        theme.ink = c;
    }
    if let Some(c) = json_color(node, &["muted", "text_muted", "ink_muted"])
        .or_else(|| json_nested_color(node, "ink", "muted"))
    {
        theme.muted = c;
    }
    if let Some(c) = json_color(node, &["accent", "accent_primary", "brand", "primary"])
        .or_else(|| json_nested_color(node, "brand", "brass"))
    {
        theme.accent = c;
    }
    if let Some(c) = json_color(node, &["border", "border_subtle", "hairline"])
        .or_else(|| json_nested_color(node, "borders", "hairlineStrong"))
        .or_else(|| json_nested_color(node, "borders", "hairline"))
    {
        theme.border = c;
    }
    if let Some(c) = json_color(node, &["listening", "thinking"])
        .or_else(|| json_nested_color(node, "states", "thinking"))
    {
        theme.listening_accent = c;
    }
    if let Some(c) = json_color(node, &["command", "command_accent"]) {
        theme.command_accent = c;
    }
    if let Some(c) = json_color(node, &["processing", "working", "status_attention"])
        .or_else(|| json_nested_color(node, "states", "working"))
    {
        theme.processing_accent = c;
    }
    if let Some(c) = json_color(node, &["committed", "happy", "success", "status_running"])
        .or_else(|| json_nested_color(node, "states", "happy"))
    {
        theme.committed_accent = c;
    }
    if let Some(c) = json_color(node, &["error", "alert", "status_error"])
        .or_else(|| json_nested_color(node, "states", "alert"))
    {
        theme.error_accent = c;
    }
    if let Some(c) =
        json_color(node, &["sleeping"]).or_else(|| json_nested_color(node, "states", "sleeping"))
    {
        theme.sleeping_accent = c;
    }
}

/// First of `keys` in `node` whose value is a color (see [`extract_json_color_value`]).
fn json_color(node: &serde_json::Value, keys: &[&str]) -> Option<OwOColor> {
    for key in keys {
        if let Some(val) = node.get(*key)
            && let Some(c) = extract_json_color_value(val)
        {
            return Some(c);
        }
    }
    None
}

/// The color at `node[group][key]`, or `None`.
fn json_nested_color(node: &serde_json::Value, group: &str, key: &str) -> Option<OwOColor> {
    let val = node.get(group)?.get(key)?;
    extract_json_color_value(val)
}

/// A color from a string value or an object's `hex` string; `None` otherwise.
fn extract_json_color_value(val: &serde_json::Value) -> Option<OwOColor> {
    if let Some(s) = val.as_str() {
        return parse_color_spec(s);
    }
    if let Some(hex) = val.get("hex").and_then(serde_json::Value::as_str) {
        return parse_color_spec(hex);
    }
    None
}

/// Change detector for one file: mtime plus length, both `None` when it is not a regular file.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct FileStamp {
    /// Last modification time, when the filesystem reports one.
    modified: Option<SystemTime>,
    /// Byte length; catches length-changing rewrites within one mtime tick.
    len: Option<u64>,
}

impl FileStamp {
    /// Stats `path`; a missing path or non-file gives the empty stamp.
    fn capture(path: &Path) -> Self {
        match std::fs::metadata(path) {
            Ok(meta) if meta.is_file() => Self {
                modified: meta.modified().ok(),
                len: Some(meta.len()),
            },
            _ => Self::default(),
        }
    }
}

/// [`FileStamp`]s of every file the theme is loaded from; any difference triggers a reload.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct ThemeStamp {
    /// Stamp of `owo.toml`.
    owo_toml: FileStamp,
    /// Stamp of `mux.toml`; empty when not configured.
    mux_toml: FileStamp,
    /// Stamp of the external `themes.json`; empty when not configured.
    themes_json: FileStamp,
}

impl ThemeStamp {
    /// Stamps every configured path.
    fn capture(paths: &ThemePaths) -> Self {
        Self {
            owo_toml: FileStamp::capture(&paths.owo_toml),
            mux_toml: paths
                .mux_toml
                .as_deref()
                .map_or_else(FileStamp::default, FileStamp::capture),
            themes_json: paths
                .themes_json
                .as_deref()
                .map_or_else(FileStamp::default, FileStamp::capture),
        }
    }
}

/// Lightweight `mtime`-based theme watcher that hot-reloads [`UnifiedTheme`] whenever
/// `~/.config/owo/owo.toml` (or optional `mux.toml` / `themes.json`) changes on disk.
#[derive(Debug, Clone)]
pub struct ThemeWatcher {
    /// Files watched and loaded.
    paths: ThemePaths,
    /// Stamps at the last load.
    stamp: ThemeStamp,
    /// Theme from the last load.
    current: UnifiedTheme,
}

impl ThemeWatcher {
    /// Loads the initial [`UnifiedTheme`] and snapshots file timestamps for hot-reload detection.
    pub fn new(paths: ThemePaths) -> Self {
        let stamp = ThemeStamp::capture(&paths);
        let current = load_unified_theme(&paths);
        Self {
            paths,
            stamp,
            current,
        }
    }

    /// Returns the currently resolved [`UnifiedTheme`].
    pub const fn current(&self) -> &UnifiedTheme {
        &self.current
    }

    /// Returns the watched [`ThemePaths`].
    pub const fn paths(&self) -> &ThemePaths {
        &self.paths
    }

    /// Applies a theme pushed via live RPC (`theme.set`), updating `current` and re-capturing
    /// file stamps so the next 500 ms [`Self::poll_reload`] neither reverts nor double-applies
    /// while still detecting subsequent external edits to `owo.toml`.
    pub fn set_current(&mut self, theme: UnifiedTheme) {
        self.stamp = ThemeStamp::capture(&self.paths);
        self.current = theme;
    }

    /// Checks file metadata (`mtime` + byte size); reloads only on change and returns
    /// `Some(&UnifiedTheme)` if the resolved palette changed.
    ///
    /// Never fails: a broken file resolves to the fallback theme like any other load.
    pub fn poll_reload(&mut self) -> Option<&UnifiedTheme> {
        let next_stamp = ThemeStamp::capture(&self.paths);
        if next_stamp == self.stamp {
            return None;
        }
        self.stamp = next_stamp;
        let reloaded = load_unified_theme(&self.paths);
        if reloaded != self.current {
            self.current = reloaded;
            Some(&self.current)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    /// Per-process counter that keeps parallel tests' scratch dirs apart.
    static THEME_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    /// Creates a unique scratch dir `owo-theme-test-<label>-<pid>-<seq>` under
    /// `$CARGO_TARGET_DIR`, else the workspace `target/`. Fails if it cannot be created.
    fn fresh_dir(label: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .and_then(Path::parent)
                    .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")))
                    .join("target")
            });
        let seq = THEME_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!(
            "owo-theme-test-{label}-{}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    #[test]
    fn parse_color_spec_supports_hex_and_rgba_and_fails_closed() {
        assert_eq!(parse_color_spec("#101113"), Some(OwOTokens::ANODIZED));
        assert_eq!(parse_color_spec(" #c8a86b "), Some(OwOTokens::SATIN_BRASS));
        assert_eq!(parse_color_spec("#fff"), Some(OwOColor::rgb(255, 255, 255)));
        let with_alpha = parse_color_spec("#C8A86B80");
        assert!(matches!(
            with_alpha,
            Some(c) if c.r == 200 && c.g == 168 && c.b == 107 && (c.a - 128.0 / 255.0).abs() < 1e-4
        ));
        assert_eq!(
            parse_color_spec("rgba(255, 255, 255, 0.16)"),
            Some(OwOTokens::HAIRLINE_STRONG)
        );
        assert_eq!(
            parse_color_spec("rgb(57, 197, 207)"),
            Some(OwOTokens::TELEMETRY_CYAN)
        );

        for bad in [
            "",
            "101113",
            "#12",
            "#12345",
            "#GGGGGG",
            "rgba(300, 0, 0, 1.0)",
            "rgba(0, 0, 0, 1.5)",
            "rgba(0, 0, 0, NaN)",
            "rgb(1, 2)",
        ] {
            assert_eq!(parse_color_spec(bad), None, "expected None for `{bad}`");
        }
    }

    #[test]
    fn standalone_missing_files_fall_back_to_canonical_owo_tokens()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = fresh_dir("missing")?;
        let paths = ThemePaths {
            owo_toml: dir.join("owo.toml"),
            mux_toml: Some(dir.join("mux.toml")),
            themes_json: Some(dir.join("themes.json")),
        };

        let resolved = load_unified_theme(&paths);
        assert_eq!(resolved, UnifiedTheme::owo_brass());
        assert_eq!(resolved.preset_id, "owo_brass");
        assert_eq!(resolved.surface, OwOTokens::ANODIZED);
        assert_eq!(resolved.ink, OwOTokens::WARM_INK);
        assert_eq!(resolved.accent, OwOTokens::SATIN_BRASS);
        assert_eq!(resolved.border, OwOColor::rgb(38, 41, 48));

        let cmd_hud = resolved.hud_theme_for_state(HudState::CommandListening);
        assert_eq!(cmd_hud.accent, OwOTokens::SATIN_BRASS);
        assert_eq!(cmd_hud.border.to_hex(), OwOTokens::SATIN_BRASS.to_hex());

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn embedded_themes_json_parity_covers_all_9_shared_presets_and_aliases()
    -> Result<(), Box<dyn std::error::Error>> {
        let catalog: serde_json::Value = serde_json::from_str(EMBEDDED_THEMES_JSON)?;
        let presets = catalog
            .get("presets")
            .and_then(serde_json::Value::as_array)
            .ok_or("missing presets array in embedded .owo-spec/themes/themes.json")?;
        assert_eq!(
            presets.len(),
            SHARED_THEME_PRESETS.len(),
            "expected all 9 shared OwO Line theme presets"
        );

        let dir = fresh_dir("parity")?;
        for entry in presets {
            let id = entry
                .get("id")
                .and_then(serde_json::Value::as_str)
                .ok_or("preset missing id")?;
            assert!(
                SHARED_THEME_PRESETS.contains(&id),
                "unexpected preset id `{id}` in themes.json"
            );

            let colors = entry
                .get("colors")
                .and_then(serde_json::Value::as_object)
                .ok_or("preset missing colors")?;
            let states = entry
                .get("states")
                .and_then(serde_json::Value::as_object)
                .ok_or("preset missing states")?;

            // Load purely from embedded catalog (themes_json: None) via ~/.config/owo/owo.toml.
            let owo_toml = dir.join(format!("{id}.toml"));
            fs::write(&owo_toml, format!("[theme]\npreset = \"{id}\"\n"))?;
            let resolved = load_unified_theme(&ThemePaths {
                owo_toml,
                mux_toml: None,
                themes_json: None,
            });

            assert_eq!(resolved.preset_id, id);
            assert_eq!(
                resolved.surface,
                parse_color_spec(colors["bg_window"].as_str().ok_or("bg_window")?)
                    .ok_or("parse bg_window")?,
                "surface mismatch for {id}"
            );
            assert_eq!(
                resolved.recessed,
                parse_color_spec(colors["bg_surface"].as_str().ok_or("bg_surface")?)
                    .ok_or("parse bg_surface")?,
                "recessed mismatch for {id}"
            );
            assert_eq!(
                resolved.milled,
                parse_color_spec(colors["bg_panel"].as_str().ok_or("bg_panel")?)
                    .ok_or("parse bg_panel")?,
                "milled mismatch for {id}"
            );
            assert_eq!(
                resolved.elevated,
                parse_color_spec(
                    colors["bg_surface_active"]
                        .as_str()
                        .ok_or("bg_surface_active")?
                )
                .ok_or("parse bg_surface_active")?,
                "elevated mismatch for {id}"
            );
            assert_eq!(
                resolved.ink,
                parse_color_spec(colors["text_primary"].as_str().ok_or("text_primary")?)
                    .ok_or("parse text_primary")?,
                "ink mismatch for {id}"
            );
            assert_eq!(
                resolved.muted,
                parse_color_spec(colors["text_muted"].as_str().ok_or("text_muted")?)
                    .ok_or("parse text_muted")?,
                "muted mismatch for {id}"
            );
            assert_eq!(
                resolved.accent,
                parse_color_spec(colors["accent_primary"].as_str().ok_or("accent_primary")?)
                    .ok_or("parse accent_primary")?,
                "accent mismatch for {id}"
            );
            assert_eq!(
                resolved.border,
                parse_color_spec(colors["border_subtle"].as_str().ok_or("border_subtle")?)
                    .ok_or("parse border_subtle")?,
                "border mismatch for {id}"
            );
            assert_eq!(
                resolved.listening_accent,
                parse_color_spec(states["thinking"]["hex"].as_str().ok_or("thinking")?)
                    .ok_or("parse thinking")?,
                "listening_accent mismatch for {id}"
            );
            assert_eq!(
                resolved.processing_accent,
                parse_color_spec(states["working"]["hex"].as_str().ok_or("working")?)
                    .ok_or("parse working")?,
                "processing_accent mismatch for {id}"
            );
            assert_eq!(
                resolved.committed_accent,
                parse_color_spec(states["happy"]["hex"].as_str().ok_or("happy")?)
                    .ok_or("parse happy")?,
                "committed_accent mismatch for {id}"
            );
            assert_eq!(
                resolved.error_accent,
                parse_color_spec(states["alert"]["hex"].as_str().ok_or("alert")?)
                    .ok_or("parse alert")?,
                "error_accent mismatch for {id}"
            );
            assert_eq!(
                resolved.sleeping_accent,
                parse_color_spec(states["sleeping"]["hex"].as_str().ok_or("sleeping")?)
                    .ok_or("parse sleeping")?,
                "sleeping_accent mismatch for {id}"
            );

            if let Some(aliases) = entry.get("aliases").and_then(serde_json::Value::as_array) {
                for alias in aliases {
                    let alias_str = alias.as_str().ok_or("alias must be string")?;
                    let via_alias = UnifiedTheme::builtin_preset(alias_str)
                        .ok_or_else(|| format!("alias `{alias_str}` failed to resolve"))?;
                    assert_eq!(
                        via_alias, resolved,
                        "alias `{alias_str}` diverged from canonical preset `{id}`"
                    );
                }
            }
        }

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn loads_preset_from_themes_json_and_applies_owo_toml_hex_overrides()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = fresh_dir("catalog")?;
        let themes_json = dir.join("themes.json");
        let owo_toml = dir.join("owo.toml");

        fs::write(
            &themes_json,
            r##"{
  "themes": {
    "catppuccin-mocha": {
      "surface": "#1E1E2E",
      "milled": "#181825",
      "elevated": "#313244",
      "ink": "#CDD6F4",
      "muted": "#A6ADC8",
      "accent": "#89B4FA",
      "border": "rgba(137, 180, 250, 0.35)"
    }
  }
}"##,
        )?;
        fs::write(
            &owo_toml,
            r##"
schema_version = 1
active_profile = "focus"

[theme]
preset = "catppuccin-mocha"
surface = "#11111B"

[profiles.focus.theme]
accent_hex = "#F5C2E7"
border = "#CBA6F7"
"##,
        )?;

        let paths = ThemePaths {
            owo_toml,
            mux_toml: None,
            themes_json: Some(themes_json),
        };
        let resolved = load_unified_theme(&paths);
        assert_eq!(resolved.preset_id, "catppuccin-mocha");
        // Overridden by [theme].surface
        assert_eq!(resolved.surface, OwOColor::rgb(0x11, 0x11, 0x1B));
        // Inherited from themes.json preset
        assert_eq!(resolved.ink, OwOColor::rgb(0xCD, 0xD6, 0xF4));
        assert_eq!(resolved.elevated, OwOColor::rgb(0x31, 0x32, 0x44));
        // Overridden by active profile overlay
        assert_eq!(resolved.accent, OwOColor::rgb(0xF5, 0xC2, 0xE7));
        assert_eq!(resolved.border, OwOColor::rgb(0xCB, 0xA6, 0xF7));

        let listening = resolved.hud_theme_for_state(HudState::Listening);
        assert_eq!(listening.surface, OwOColor::rgb(0x11, 0x11, 0x1B));
        assert_eq!(listening.accent, OwOColor::rgb(0xF5, 0xC2, 0xE7));
        assert_eq!(listening.secondary_ink, OwOColor::rgb(0xCD, 0xD6, 0xF4));
        assert_eq!(listening.border, OwOColor::rgb(0xCB, 0xA6, 0xF7));

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn supports_array_themes_json_builtin_presets_and_mux_toml_fallback()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = fresh_dir("fallback")?;
        let mux_toml = dir.join("mux.toml");
        let themes_json = dir.join("themes.json");

        fs::write(
            &themes_json,
            r##"{
  "presets": [
    {
      "id": "nord-custom",
      "colors": {
        "surface": "#2E3440",
        "ink": "#ECEFF4",
        "accent": "#88C0D0",
        "border": "#4C566A"
      }
    }
  ]
}"##,
        )?;
        fs::write(
            &mux_toml,
            r##"
[theme]
preset = "nord_custom"
"##,
        )?;

        let paths = ThemePaths {
            owo_toml: dir.join("absent-owo.toml"),
            mux_toml: Some(mux_toml),
            themes_json: Some(themes_json),
        };
        let resolved = load_unified_theme(&paths);
        assert_eq!(resolved.preset_id, "nord-custom");
        assert_eq!(resolved.surface, OwOColor::rgb(0x2E, 0x34, 0x40));
        assert_eq!(resolved.ink, OwOColor::rgb(0xEC, 0xEF, 0xF4));

        // Embedded canonical midnight preset from `.owo-spec/themes/themes.json` when external themes.json is absent.
        let midnight_toml = dir.join("midnight.toml");
        fs::write(&midnight_toml, "[theme]\npreset = \"midnight\"\n")?;
        let midnight = load_unified_theme(&ThemePaths {
            owo_toml: midnight_toml,
            mux_toml: None,
            themes_json: None,
        });
        assert_eq!(midnight.preset_id, "midnight");
        assert_eq!(midnight.surface, OwOColor::rgb(0x0B, 0x0E, 0x14));
        assert_eq!(midnight.accent, OwOColor::rgb(0x3B, 0x82, 0xF6));

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn malformed_and_oversized_theme_files_fail_closed_to_owo_tokens()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = fresh_dir("malformed")?;
        let bad_toml = dir.join("owo.toml");
        let bad_json = dir.join("themes.json");
        fs::write(&bad_toml, "[theme\nbroken = [1, 2")?;
        fs::write(&bad_json, "{ not valid json")?;

        let paths = ThemePaths {
            owo_toml: bad_toml.clone(),
            mux_toml: None,
            themes_json: Some(bad_json),
        };
        assert_eq!(load_unified_theme(&paths), UnifiedTheme::owo_brass());

        let oversized = format!(
            "[theme]\npreset = \"midnight\"\n# {}\n",
            "x".repeat(MAX_THEME_CONFIG_BYTES + 128)
        );
        fs::write(&bad_toml, oversized)?;
        assert_eq!(load_unified_theme(&paths), UnifiedTheme::owo_brass());

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn theme_watcher_hot_reloads_on_owo_toml_changes_and_deletion()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = fresh_dir("watch")?;
        let owo_toml = dir.join("owo.toml");

        let paths = ThemePaths {
            owo_toml: owo_toml.clone(),
            mux_toml: None,
            themes_json: None,
        };
        let mut watcher = ThemeWatcher::new(paths);
        assert_eq!(watcher.current(), &UnifiedTheme::owo_brass());
        assert!(watcher.poll_reload().is_none());

        fs::write(
            &owo_toml,
            "[theme]\npreset = \"midnight\"\nink = \"#F0F4FF\"\n",
        )?;
        let reloaded = watcher
            .poll_reload()
            .ok_or("expected reload after owo.toml creation")?;
        assert_eq!(reloaded.preset_id, "midnight");
        assert_eq!(reloaded.ink, OwOColor::rgb(0xF0, 0xF4, 0xFF));

        assert!(watcher.poll_reload().is_none());

        // Modify owo.toml (different content length ensures stamp change even within same second).
        fs::write(
            &owo_toml,
            "[theme]\npreset = \"high-contrast\"\naccent = \"#39C5CF\"\n# updated\n",
        )?;
        let updated = watcher
            .poll_reload()
            .ok_or("expected reload after owo.toml update")?;
        assert_eq!(updated.preset_id, "high-contrast");
        assert_eq!(updated.accent, OwOTokens::TELEMETRY_CYAN);

        fs::remove_file(&owo_toml)?;
        let reverted = watcher
            .poll_reload()
            .ok_or("expected reload after owo.toml removal")?;
        assert_eq!(reverted, &UnifiedTheme::owo_brass());

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn resolve_theme_for_preset_validates_and_honors_owo_toml_color_overrides()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = fresh_dir("preset-rpc")?;
        let owo_toml = dir.join("owo.toml");
        fs::write(
            &owo_toml,
            "[theme]\npreset = \"midnight\"\naccent = \"#39C5CF\"\n",
        )?;
        let paths = ThemePaths {
            owo_toml,
            mux_toml: None,
            themes_json: None,
        };

        // Unknown, empty, and oversized presets must fail closed with None.
        assert!(resolve_theme_for_preset(Some(&paths), "").is_none());
        assert!(resolve_theme_for_preset(Some(&paths), "   ").is_none());
        assert!(resolve_theme_for_preset(Some(&paths), "unknown_palette").is_none());
        assert!(resolve_theme_for_preset(Some(&paths), &"a".repeat(65)).is_none());

        // Valid preset uses requested base (nord) rather than owo.toml's old preset (midnight),
        // while preserving explicit color overrides from owo.toml.
        let resolved = resolve_theme_for_preset(Some(&paths), "nord")
            .ok_or("expected nord preset to resolve")?;
        let expected_nord = UnifiedTheme::builtin_preset("nord").ok_or("expected builtin nord")?;
        assert_eq!(resolved.preset_id, expected_nord.preset_id);
        assert_eq!(resolved.surface, expected_nord.surface);
        assert_eq!(resolved.accent, OwOTokens::TELEMETRY_CYAN);
        assert_eq!(
            resolved.custom_accent_override,
            Some(OwOTokens::TELEMETRY_CYAN)
        );

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn theme_watcher_set_current_avoids_revert_and_double_apply_while_keeping_fallback()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = fresh_dir("watch-rpc")?;
        let owo_toml = dir.join("owo.toml");
        fs::write(&owo_toml, "[theme]\npreset = \"owo_brass\"\n")?;

        let paths = ThemePaths {
            owo_toml: owo_toml.clone(),
            mux_toml: None,
            themes_json: None,
        };
        let mut watcher = ThemeWatcher::new(paths);
        assert_eq!(watcher.current().preset_id, "owo_brass");

        // Push nord via live RPC before owo.toml changes: next poll must not revert.
        let nord = UnifiedTheme::builtin_preset("nord").ok_or("expected builtin nord")?;
        watcher.set_current(nord.clone());
        assert_eq!(watcher.current(), &nord);
        assert!(watcher.poll_reload().is_none());

        // Writing matching nord to owo.toml must not double-apply.
        fs::write(&owo_toml, "[theme]\npreset = \"nord\"\n# flushed\n")?;
        assert!(watcher.poll_reload().is_none());

        // Subsequent external edit to a different preset still triggers fallback hot-reload.
        fs::write(
            &owo_toml,
            "[theme]\npreset = \"midnight\"\n# external edit\n",
        )?;
        let reloaded = watcher
            .poll_reload()
            .ok_or("expected fallback reload on external owo.toml edit")?;
        assert_eq!(reloaded.preset_id, "midnight");

        fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
