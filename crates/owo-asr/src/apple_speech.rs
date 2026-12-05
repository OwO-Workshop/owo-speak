//! Feature-gated (`--features apple-speech-macos26`) zero-download fallback wrapping
//! macOS 26 `SpeechAnalyzer` + `DictationTranscriber` with `AnalysisContext.contextualStrings`.
//!
//! Fails closed with [`AsrError::BackendUnavailable`] on macOS `< 26.0` or when local OS
//! locale assets are not already installed (never initiates silent background downloads).

use std::ffi::{CString, c_char, c_float};
use std::time::Instant;

use owo_audio::rms_safe;
use zeroize::Zeroizing;

use crate::error::{AsrError, AsrResult};
use crate::filter::DEFAULT_MIN_RMS_FLOOR;
use crate::types::{AsrBackend, AsrMetrics, AsrRequest, AsrSegment, AsrTranscript, WordSpan};

/// Maximum number of contextual hotword terms supported by Apple `DictationTranscriber`
/// via `AnalysisContext.contextualStrings[.general]`.
pub const MAX_APPLE_CONTEXTUAL_STRINGS: usize = 100;

/// Maximum UTF-8 transcript byte capacity returned across the Swift FFI boundary per segment.
const MAX_FFI_TRANSCRIPT_BYTES: usize = 64 * 1024;

/// Error buffer capacity passed across Swift FFI boundary.
const FFI_ERR_BUF_LEN: usize = 512;

/// Status code returned by `owo_apple_speech_*` Swift shim functions.
const STATUS_OK: i32 = 0;
const STATUS_OS_UNSUPPORTED: i32 = 1;
const STATUS_ASSET_MISSING: i32 = 2;

/// Availability status of macOS 26 `DictationTranscriber` for a requested locale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppleSpeechAvailability {
    /// Running on macOS 26+ and the requested locale's on-device assets are already installed.
    Available,
    /// Running on macOS `< 26.0` (or built against an older macOS SDK).
    OsUnsupported,
    /// Local OS speech assets for the requested locale are not installed.
    AssetsMissing,
}

/// Validated configuration for [`AppleSpeechBackend`].
#[derive(Debug, Clone)]
pub struct AppleSpeechConfig {
    /// BCP-47 locale identifier (default `"en-US"`).
    pub locale_id: String,
    /// Maximum contextual strings forwarded to `AnalysisContext.contextualStrings` (`1..=100`).
    pub max_contextual_strings: usize,
}

impl Default for AppleSpeechConfig {
    fn default() -> Self {
        Self {
            locale_id: "en-US".to_owned(),
            max_contextual_strings: MAX_APPLE_CONTEXTUAL_STRINGS,
        }
    }
}

impl AppleSpeechConfig {
    /// Validates configuration invariants before initializing the backend (`PROG-075`).
    pub fn validate(&self) -> AsrResult<()> {
        let trimmed = self.locale_id.trim();
        if trimmed.is_empty()
            || trimmed.len() > 32
            || !trimmed
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(AsrError::InvalidConfig {
                field: "locale_id",
                reason: "must be a valid ASCII BCP-47 locale tag".to_owned(),
            });
        }
        if self.max_contextual_strings == 0
            || self.max_contextual_strings > MAX_APPLE_CONTEXTUAL_STRINGS
        {
            return Err(AsrError::InvalidConfig {
                field: "max_contextual_strings",
                reason: format!(
                    "must be in 1..={MAX_APPLE_CONTEXTUAL_STRINGS}, got {}",
                    self.max_contextual_strings
                ),
            });
        }
        Ok(())
    }
}

/// Runtime seam abstracting macOS 26 `SpeechAnalyzer` + `DictationTranscriber` (`PROG-042`).
pub trait AppleSpeechRuntime: Send {
    /// Checks whether macOS 26 and local assets for `locale_id` are available (read-only).
    fn check_availability(&self, locale_id: &str) -> AppleSpeechAvailability;

    /// Runs `DictationTranscriber` with bounded `AnalysisContext.contextualStrings` (`<= 100`).
    fn transcribe_dictation(
        &mut self,
        locale_id: &str,
        samples_16k: &[f32],
        contextual_strings: &[String],
        adds_punctuation: bool,
    ) -> AsrResult<Zeroizing<String>>;
}

/// Optional zero-download macOS 26 `DictationTranscriber` [`AsrBackend`] fallback.
pub struct AppleSpeechBackend {
    config: AppleSpeechConfig,
    runtime: Box<dyn AppleSpeechRuntime>,
}

impl AppleSpeechBackend {
    /// Creates an [`AppleSpeechBackend`] backed by the live macOS 26 Swift shim.
    ///
    /// Fails closed immediately with [`AsrError::BackendUnavailable`] when running on
    /// macOS `< 26.0` or when local locale assets are not already installed.
    pub fn open(config: AppleSpeechConfig) -> AsrResult<Self> {
        Self::with_runtime(config, Box::new(SwiftAppleSpeechRuntime))
    }

    /// Creates an [`AppleSpeechBackend`] backed by a custom [`AppleSpeechRuntime`] seam
    /// (used for headless CI testing of OS-version and missing-asset failure modes).
    pub fn with_runtime(
        config: AppleSpeechConfig,
        runtime: Box<dyn AppleSpeechRuntime>,
    ) -> AsrResult<Self> {
        config.validate()?;
        match runtime.check_availability(&config.locale_id) {
            AppleSpeechAvailability::Available => Ok(Self { config, runtime }),
            AppleSpeechAvailability::OsUnsupported => Err(AsrError::BackendUnavailable {
                backend: "apple-speech-macos26",
                reason: "macOS 26.0+ DictationTranscriber is not available on this OS".to_owned(),
            }),
            AppleSpeechAvailability::AssetsMissing => Err(AsrError::BackendUnavailable {
                backend: "apple-speech-macos26",
                reason: format!(
                    "local DictationTranscriber assets are not installed for locale `{}`",
                    config.locale_id
                ),
            }),
        }
    }

    /// Queries the live OS/SDK availability status for `locale_id` without downloading assets.
    #[must_use]
    pub fn probe_system_availability(locale_id: &str) -> AppleSpeechAvailability {
        SwiftAppleSpeechRuntime.check_availability(locale_id)
    }
}

impl AsrBackend for AppleSpeechBackend {
    fn transcribe_segment(&mut self, request: &AsrRequest) -> AsrResult<AsrTranscript> {
        let duration_ms = request.duration_ms();
        let locale = request
            .language_tag()
            .unwrap_or(self.config.locale_id.as_str());
        let contextual_strings = request.hotwords().map_or_else(Vec::new, |hints| {
            hints.flattened_terms(self.config.max_contextual_strings)
        });

        let start = Instant::now();
        let raw_text = self.runtime.transcribe_dictation(
            locale,
            request.samples_16k(),
            &contextual_strings,
            !request.is_progressive_chunk(),
        )?;
        let inference_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let rtfx = AsrMetrics::compute_rtfx(duration_ms, inference_ms);

        let trimmed = raw_text.trim();
        if trimmed.is_empty() && rms_safe(request.samples_16k()) >= DEFAULT_MIN_RMS_FLOOR {
            return Err(AsrError::InferenceFailed {
                backend: "apple-speech-macos26",
                detail: "Apple Speech returned no text for non-silent audio".to_owned(),
            });
        }
        if trimmed.is_empty() {
            return Ok(AsrTranscript::empty(AsrMetrics {
                audio_duration_ms: duration_ms,
                inference_ms,
                rtfx,
                clauses_dispatched: 1,
                clauses_suppressed: 0,
                finalize_ms: 0.0,
                diagnostic_flags: Vec::new(),
            }));
        }

        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let count = tokens.len() as u64;
        let mut words = Vec::with_capacity(tokens.len());
        for (idx, word) in tokens.iter().enumerate() {
            let i = idx as u64;
            let w_start = (duration_ms.saturating_mul(i)) / count;
            let w_end = (duration_ms.saturating_mul(i + 1)) / count;
            words.push(WordSpan::new(*word, w_start, w_end.max(w_start), 0.90)?);
        }

        let segment = AsrSegment::new(trimmed, 0, duration_ms, words, 0.90)?;
        Ok(AsrTranscript {
            segments: vec![segment],
            metrics: AsrMetrics {
                audio_duration_ms: duration_ms,
                inference_ms,
                rtfx,
                clauses_dispatched: 1,
                clauses_suppressed: 0,
                finalize_ms: 0.0,
                diagnostic_flags: Vec::new(),
            },
        })
    }

    fn supports_hotwords(&self) -> bool {
        true
    }

    fn backend_name(&self) -> &'static str {
        "apple-speech-macos26"
    }
}

/// Live Swift FFI runtime invoking `@available(macOS 26.0, *)` `DictationTranscriber`.
struct SwiftAppleSpeechRuntime;

impl AppleSpeechRuntime for SwiftAppleSpeechRuntime {
    fn check_availability(&self, locale_id: &str) -> AppleSpeechAvailability {
        let Ok(locale_c) = CString::new(locale_id) else {
            return AppleSpeechAvailability::AssetsMissing;
        };
        // SAFETY: `locale_c.as_ptr()` is a valid NUL-terminated C string for this synchronous call.
        match unsafe { owo_apple_speech_is_available(locale_c.as_ptr()) } {
            STATUS_OK => AppleSpeechAvailability::Available,
            STATUS_OS_UNSUPPORTED => AppleSpeechAvailability::OsUnsupported,
            _ => AppleSpeechAvailability::AssetsMissing,
        }
    }

    fn transcribe_dictation(
        &mut self,
        locale_id: &str,
        samples_16k: &[f32],
        contextual_strings: &[String],
        adds_punctuation: bool,
    ) -> AsrResult<Zeroizing<String>> {
        let locale_c = CString::new(locale_id).map_err(|_| AsrError::InvalidConfig {
            field: "locale_id",
            reason: "locale contains interior NUL byte".to_owned(),
        })?;

        let mut c_terms: Vec<CString> =
            Vec::with_capacity(contextual_strings.len().min(MAX_APPLE_CONTEXTUAL_STRINGS));
        for term in contextual_strings.iter().take(MAX_APPLE_CONTEXTUAL_STRINGS) {
            if let Ok(c_str) = CString::new(term.as_str()) {
                c_terms.push(c_str);
            }
        }
        let term_ptrs: Vec<*const c_char> = c_terms.iter().map(|c| c.as_ptr()).collect();
        let terms_ptr = if term_ptrs.is_empty() {
            std::ptr::null()
        } else {
            term_ptrs.as_ptr()
        };

        let mut out_buf = Zeroizing::new(vec![0_u8; MAX_FFI_TRANSCRIPT_BYTES]);
        let mut out_len: usize = 0;
        let mut err_buf = [0_u8; FFI_ERR_BUF_LEN];

        // SAFETY: All input CStrings, pointer arrays, PCM slice, and output buffers stay live
        // and valid across this synchronous FFI call without aliasing.
        let rc = unsafe {
            owo_apple_speech_transcribe(
                locale_c.as_ptr(),
                samples_16k.as_ptr(),
                samples_16k.len(),
                terms_ptr,
                term_ptrs.len(),
                i32::from(adds_punctuation),
                out_buf.as_mut_ptr(),
                out_buf.len(),
                &mut out_len,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };

        match rc {
            STATUS_OK => {
                let len = out_len.min(out_buf.len());
                let text = String::from_utf8_lossy(&out_buf[..len]).into_owned();
                Ok(Zeroizing::new(text))
            }
            STATUS_OS_UNSUPPORTED | STATUS_ASSET_MISSING => Err(AsrError::BackendUnavailable {
                backend: "apple-speech-macos26",
                reason: read_c_err_buf(&err_buf),
            }),
            _ => Err(AsrError::InferenceFailed {
                backend: "apple-speech-macos26",
                detail: read_c_err_buf(&err_buf),
            }),
        }
    }
}

fn read_c_err_buf(buf: &[u8]) -> String {
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let msg = String::from_utf8_lossy(&buf[..nul_pos]).trim().to_owned();
    if msg.is_empty() {
        "apple-speech shim returned unspecified error".to_owned()
    } else {
        msg
    }
}

// SAFETY: Signatures match the `@_cdecl` entry points compiled in `swift/apple_speech_shim.swift`
// and statically linked by `build.rs` when feature `apple-speech-macos26` is enabled.
unsafe extern "C" {
    fn owo_apple_speech_is_available(locale_cstr: *const c_char) -> i32;

    fn owo_apple_speech_transcribe(
        locale_cstr: *const c_char,
        samples_ptr: *const c_float,
        sample_count: usize,
        hotwords_ptr: *const *const c_char,
        hotwords_count: usize,
        adds_punctuation: i32,
        out_text_buf: *mut u8,
        out_text_cap: usize,
        out_text_len: *mut usize,
        err_buf: *mut u8,
        err_buf_len: usize,
    ) -> i32;
}
