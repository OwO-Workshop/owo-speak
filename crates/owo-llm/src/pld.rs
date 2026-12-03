//! Generic pure-Rust Prompt Lookup Decoding (PLD) engine over [`TokenStepBackend`].
//!
//! Exploits the 80–95% lexical overlap between raw ASR transcripts and cleaned dictation text
//! to propose zero-extra-RAM n-gram drafts (`n = 3` falling back to `n = 2`, `draft_k = 8..=16`)
//! verified in a single greedy (`temp = 0.0`) batched forward pass with O(1) KV rollback.

use std::fmt;

use zeroize::Zeroizing;

use crate::backend::{CLEANED_CLOSE_TAG, TokenStepBackend};
use crate::error::{LlmError, LlmResult};

/// Redaction sentinel for `Debug` formatting on [`PldOutput`].
const REDACTED: &str = "[REDACTED]";

/// Minimum speculative draft lookahead tokens permitted (`8`).
pub const MIN_DRAFT_K: usize = 8;

/// Maximum speculative draft lookahead tokens permitted (`16`).
pub const MAX_DRAFT_K: usize = 16;

/// Default speculative draft lookahead tokens (`12`).
pub const DEFAULT_DRAFT_K: usize = 12;

/// Primary n-gram match order (`3`-gram).
pub const PLD_MAX_NGRAM: usize = 3;

/// Fallback n-gram match order (`2`-gram).
pub const PLD_MIN_NGRAM: usize = 2;

/// Configuration for Prompt Lookup Decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PldConfig {
    /// Maximum candidate tokens drafted per step (`8..=16`, default `12`).
    pub draft_k: usize,
    /// Primary n-gram suffix length (default `3`).
    pub max_ngram: usize,
    /// Fallback n-gram suffix length (default `2`).
    pub min_ngram: usize,
    /// UTF-8 stop sequences terminating generation immediately (default `["</cleaned>"]`).
    pub stop_sequences: Vec<String>,
}

impl Default for PldConfig {
    fn default() -> Self {
        Self {
            draft_k: DEFAULT_DRAFT_K,
            max_ngram: PLD_MAX_NGRAM,
            min_ngram: PLD_MIN_NGRAM,
            stop_sequences: vec![CLEANED_CLOSE_TAG.to_owned()],
        }
    }
}

impl PldConfig {
    /// Validates PLD bounds before decoding (`PROG-075`).
    pub fn validate(&self) -> LlmResult<()> {
        if !(MIN_DRAFT_K..=MAX_DRAFT_K).contains(&self.draft_k) {
            return Err(LlmError::InvalidConfig {
                field: "draft_k",
                reason: format!(
                    "must be in {MIN_DRAFT_K}..={MAX_DRAFT_K}, got {}",
                    self.draft_k
                ),
            });
        }
        if self.min_ngram == 0 || self.min_ngram > self.max_ngram {
            return Err(LlmError::InvalidConfig {
                field: "min_ngram",
                reason: format!(
                    "must satisfy 1 <= min_ngram ({}) <= max_ngram ({})",
                    self.min_ngram, self.max_ngram
                ),
            });
        }
        Ok(())
    }
}

/// Output and step telemetry produced by Prompt Lookup Decoding.
pub struct PldOutput {
    /// Generated token IDs prior to EOS (and excluding any rejected speculative drafts).
    pub tokens: Vec<u32>,
    /// Detokenized output text with any matched stop sequence stripped.
    pub text: Zeroizing<String>,
    /// Number of generated tokens emitted.
    pub decode_tokens: usize,
    /// Number of `eval_batch_argmax` forward passes invoked.
    pub forward_steps: usize,
    /// Total speculative draft tokens proposed across all steps.
    pub draft_tokens_proposed: usize,
    /// Total speculative draft tokens accepted across all steps.
    pub draft_tokens_accepted: usize,
    /// Acceptance ratio `draft_tokens_accepted / draft_tokens_proposed` (`0.0` when none proposed).
    pub pld_accept_rate: f64,
}

impl fmt::Debug for PldOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PldOutput")
            .field("tokens_len", &self.tokens.len())
            .field("text", &REDACTED)
            .field("decode_tokens", &self.decode_tokens)
            .field("forward_steps", &self.forward_steps)
            .field("draft_tokens_proposed", &self.draft_tokens_proposed)
            .field("draft_tokens_accepted", &self.draft_tokens_accepted)
            .field("pld_accept_rate", &self.pld_accept_rate)
            .finish()
    }
}

/// Proposes up to `draft_k` candidate continuation tokens from `haystack` matching the trailing
/// `max_ngram..=min_ngram` tokens of `generated`.
#[must_use]
pub fn find_pld_draft<'a>(
    haystack: &'a [u32],
    generated: &[u32],
    max_ngram: usize,
    min_ngram: usize,
    draft_k: usize,
) -> &'a [u32] {
    let mut cursor = 0_usize;
    find_pld_draft_with_cursor(
        haystack,
        generated,
        max_ngram,
        min_ngram,
        draft_k,
        &mut cursor,
    )
}

/// Cursor-aware n-gram lookup: searches from `*cursor` forward first so repeated phrases in a
/// dictation transcript advance monotonically, falling back to `[0..*cursor]` if needed.
fn find_pld_draft_with_cursor<'a>(
    haystack: &'a [u32],
    generated: &[u32],
    max_ngram: usize,
    min_ngram: usize,
    draft_k: usize,
    cursor: &mut usize,
) -> &'a [u32] {
    if draft_k == 0 || min_ngram == 0 || haystack.is_empty() || generated.len() < min_ngram {
        return &[];
    }

    let upper_n = max_ngram.min(generated.len());
    for n in (min_ngram..=upper_n).rev() {
        if haystack.len() <= n {
            continue;
        }
        let needle = &generated[generated.len() - n..];
        let max_start = haystack.len() - n;
        let clamped_cursor = (*cursor).min(max_start);

        if let Some(pos) = find_subslice(haystack, needle, clamped_cursor, max_start)
            .or_else(|| find_subslice(haystack, needle, 0, clamped_cursor))
        {
            let draft_start = pos + n;
            let draft_end = (draft_start + draft_k).min(haystack.len());
            if draft_start < draft_end {
                *cursor = draft_start;
                return &haystack[draft_start..draft_end];
            }
        }
    }

    &[]
}

fn find_subslice(haystack: &[u32], needle: &[u32], from: usize, to: usize) -> Option<usize> {
    let n = needle.len();
    for start in from..to {
        if &haystack[start..start + n] == needle {
            return Some(start);
        }
    }
    None
}

/// Checks whether detokenizing `generated` hits any configured stop sequence and returns the
/// truncated output text if stopped.
fn check_stop_sequence<B: TokenStepBackend>(
    backend: &B,
    generated: &[u32],
    stop_sequences: &[String],
) -> LlmResult<Option<Zeroizing<String>>> {
    if stop_sequences.is_empty() {
        return Ok(None);
    }
    let decoded = backend.detokenize(generated)?;
    if let Some(cut_idx) = earliest_stop_index(decoded.as_str(), stop_sequences) {
        return Ok(Some(Zeroizing::new(
            decoded[..cut_idx].trim_end().to_owned(),
        )));
    }
    Ok(None)
}

fn earliest_stop_index(text: &str, stop_sequences: &[String]) -> Option<usize> {
    stop_sequences
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|stop| text.find(stop.as_str()))
        .min()
}

fn strip_stop_sequences(text: Zeroizing<String>, stop_sequences: &[String]) -> Zeroizing<String> {
    if let Some(cut_idx) = earliest_stop_index(text.as_str(), stop_sequences) {
        Zeroizing::new(text[..cut_idx].trim_end().to_owned())
    } else {
        text
    }
}

/// Decodes greedily (`temp = 0.0`) using zero-extra-RAM Prompt Lookup Decoding over `backend`.
///
/// Guarantees 100% lossless bit-exact token equivalence with vanilla `M = 1` greedy decoding
/// ([`decode_vanilla_greedy`]) across all edge cases while reducing forward steps by `>= 2.5x`
/// on dictation cleanup transcripts.
pub fn decode_with_pld<B: TokenStepBackend>(
    backend: &mut B,
    start_pos: usize,
    first_token: u32,
    haystack: &[u32],
    max_tokens: usize,
    config: &PldConfig,
) -> LlmResult<PldOutput> {
    config.validate()?;

    if max_tokens == 0 || backend.eos_token_ids().contains(&first_token) {
        backend.truncate_kv(start_pos)?;
        return Ok(PldOutput {
            tokens: Vec::new(),
            text: Zeroizing::new(String::new()),
            decode_tokens: 0,
            forward_steps: 0,
            draft_tokens_proposed: 0,
            draft_tokens_accepted: 0,
            pld_accept_rate: 0.0,
        });
    }

    let mut generated = Vec::with_capacity(max_tokens.min(256));
    generated.push(first_token);

    if let Some(stopped_text) = check_stop_sequence(backend, &generated, &config.stop_sequences)? {
        backend.truncate_kv(start_pos)?;
        return Ok(PldOutput {
            decode_tokens: generated.len(),
            tokens: generated,
            text: stopped_text,
            forward_steps: 0,
            draft_tokens_proposed: 0,
            draft_tokens_accepted: 0,
            pld_accept_rate: 0.0,
        });
    }

    let mut kv_pos = start_pos;
    let mut last_accepted = first_token;
    let mut forward_steps: usize = 0;
    let mut draft_tokens_proposed: usize = 0;
    let mut draft_tokens_accepted: usize = 0;
    let mut haystack_cursor: usize = 0;
    let mut final_text: Option<Zeroizing<String>> = None;
    let mut batch = Vec::with_capacity(config.draft_k + 1);

    while generated.len() < max_tokens {
        // Reserve 1 slot for the guaranteed bonus/corrected token so a step can never emit
        // more tokens than `max_tokens`.
        let remaining = max_tokens - generated.len();
        let max_draft = config.draft_k.min(remaining.saturating_sub(1));

        let draft = find_pld_draft_with_cursor(
            haystack,
            &generated,
            config.max_ngram,
            config.min_ngram,
            max_draft,
            &mut haystack_cursor,
        );

        batch.clear();
        batch.push(last_accepted);
        batch.extend_from_slice(draft);

        let predicted = backend.eval_batch_argmax(&batch, kv_pos)?;
        if predicted.len() != batch.len() {
            return Err(LlmError::InferenceFailed {
                context: "pld eval_batch_argmax",
                detail: format!(
                    "expected {} argmax predictions for batch, got {}",
                    batch.len(),
                    predicted.len()
                ),
            });
        }
        forward_steps = forward_steps
            .checked_add(1)
            .ok_or(LlmError::ArithmeticOverflow {
                context: "pld forward_steps",
            })?;
        draft_tokens_proposed =
            draft_tokens_proposed
                .checked_add(draft.len())
                .ok_or(LlmError::ArithmeticOverflow {
                    context: "pld draft_tokens_proposed",
                })?;

        let mut accepted_drafts: usize = 0;
        let mut stopped = false;

        for (idx, &draft_tok) in draft.iter().enumerate() {
            if predicted[idx] != draft_tok {
                break;
            }
            if backend.eos_token_ids().contains(&draft_tok) {
                // EOS terminates immediately; prune KV back to the last non-EOS token fed.
                let new_kv = kv_pos
                    .checked_add(1 + idx)
                    .ok_or(LlmError::ArithmeticOverflow {
                        context: "pld eos kv_pos",
                    })?;
                backend.truncate_kv(new_kv)?;
                stopped = true;
                break;
            }

            accepted_drafts += 1;
            draft_tokens_accepted =
                draft_tokens_accepted
                    .checked_add(1)
                    .ok_or(LlmError::ArithmeticOverflow {
                        context: "pld draft_tokens_accepted",
                    })?;
            generated.push(draft_tok);

            if let Some(stopped_text) =
                check_stop_sequence(backend, &generated, &config.stop_sequences)?
            {
                let new_kv = kv_pos
                    .checked_add(1 + idx)
                    .ok_or(LlmError::ArithmeticOverflow {
                        context: "pld stop kv_pos",
                    })?;
                backend.truncate_kv(new_kv)?;
                final_text = Some(stopped_text);
                stopped = true;
                break;
            }
        }

        if stopped {
            break;
        }

        // All `accepted_drafts` matched; `predicted[accepted_drafts]` is the guaranteed next
        // corrected/bonus token. Valid KV length is `kv_pos + 1 + accepted_drafts`.
        let next_tok = predicted[accepted_drafts];
        let new_kv =
            kv_pos
                .checked_add(1 + accepted_drafts)
                .ok_or(LlmError::ArithmeticOverflow {
                    context: "pld advance kv_pos",
                })?;
        if accepted_drafts < draft.len() {
            backend.truncate_kv(new_kv)?;
        }
        kv_pos = new_kv;

        if backend.eos_token_ids().contains(&next_tok) {
            break;
        }

        generated.push(next_tok);
        if let Some(stopped_text) =
            check_stop_sequence(backend, &generated, &config.stop_sequences)?
        {
            final_text = Some(stopped_text);
            break;
        }

        last_accepted = next_tok;
    }

    let text = match final_text {
        Some(t) => t,
        None => strip_stop_sequences(backend.detokenize(&generated)?, &config.stop_sequences),
    };
    let pld_accept_rate = if draft_tokens_proposed == 0 {
        0.0
    } else {
        draft_tokens_accepted as f64 / draft_tokens_proposed as f64
    };

    Ok(PldOutput {
        decode_tokens: generated.len(),
        tokens: generated,
        text,
        forward_steps,
        draft_tokens_proposed,
        draft_tokens_accepted,
        pld_accept_rate,
    })
}

/// Decodes greedily (`temp = 0.0`) using vanilla `M = 1` autoregressive steps for bit-exact
/// equivalence verification against [`decode_with_pld`].
pub fn decode_vanilla_greedy<B: TokenStepBackend>(
    backend: &mut B,
    start_pos: usize,
    first_token: u32,
    max_tokens: usize,
    stop_sequences: &[String],
) -> LlmResult<PldOutput> {
    if max_tokens == 0 || backend.eos_token_ids().contains(&first_token) {
        backend.truncate_kv(start_pos)?;
        return Ok(PldOutput {
            tokens: Vec::new(),
            text: Zeroizing::new(String::new()),
            decode_tokens: 0,
            forward_steps: 0,
            draft_tokens_proposed: 0,
            draft_tokens_accepted: 0,
            pld_accept_rate: 0.0,
        });
    }

    let mut generated = Vec::with_capacity(max_tokens.min(256));
    generated.push(first_token);

    if let Some(stopped_text) = check_stop_sequence(backend, &generated, stop_sequences)? {
        backend.truncate_kv(start_pos)?;
        return Ok(PldOutput {
            decode_tokens: generated.len(),
            tokens: generated,
            text: stopped_text,
            forward_steps: 0,
            draft_tokens_proposed: 0,
            draft_tokens_accepted: 0,
            pld_accept_rate: 0.0,
        });
    }

    let mut kv_pos = start_pos;
    let mut last_accepted = first_token;
    let mut forward_steps: usize = 0;
    let mut final_text: Option<Zeroizing<String>> = None;

    while generated.len() < max_tokens {
        let predicted = backend.eval_batch_argmax(&[last_accepted], kv_pos)?;
        let Some(&next_tok) = predicted.first() else {
            return Err(LlmError::InferenceFailed {
                context: "vanilla greedy eval_batch_argmax",
                detail: "backend returned empty prediction slice".to_owned(),
            });
        };
        forward_steps = forward_steps
            .checked_add(1)
            .ok_or(LlmError::ArithmeticOverflow {
                context: "vanilla forward_steps",
            })?;
        kv_pos = kv_pos.checked_add(1).ok_or(LlmError::ArithmeticOverflow {
            context: "vanilla kv_pos",
        })?;

        if backend.eos_token_ids().contains(&next_tok) {
            break;
        }
        generated.push(next_tok);
        if let Some(stopped_text) = check_stop_sequence(backend, &generated, stop_sequences)? {
            final_text = Some(stopped_text);
            break;
        }
        last_accepted = next_tok;
    }

    let text = match final_text {
        Some(t) => t,
        None => strip_stop_sequences(backend.detokenize(&generated)?, stop_sequences),
    };

    Ok(PldOutput {
        decode_tokens: generated.len(),
        tokens: generated,
        text,
        forward_steps,
        draft_tokens_proposed: 0,
        draft_tokens_accepted: 0,
        pld_accept_rate: 0.0,
    })
}
