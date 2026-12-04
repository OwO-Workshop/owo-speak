//! Bounded, zero-dependency WAV reader and writer (`PCM 16-bit` & `IEEE float 32-bit`)
//! for headless `owo-speak dictate --input <wav>` and E2E integration tests.

use std::fs::{self, OpenOptions};
use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use zeroize::Zeroizing;

use crate::error::{AppError, AppResult};

/// Hard cap on WAV input file size (`32 MiB`) to prevent unbounded RAM allocation.
pub const MAX_WAV_BYTES: u64 = 32 * 1024 * 1024;

/// Decoded mono `f32` PCM buffer with zeroization on drop.
pub struct DecodedWav {
    /// Sample rate in Hz (`8_000..=192_000`).
    pub sample_rate_hz: u32,
    /// Mono normalized `f32` PCM samples (`-1.0..=1.0`), zeroized on drop.
    pub samples: Zeroizing<Vec<f32>>,
}

/// Reads and validates a bounded RIFF/WAVE file (16-bit integer PCM or 32-bit IEEE float),
/// downmixing multi-channel streams to mono `f32`. Refuses symlinks via `O_NOFOLLOW`.
pub fn read_wav_mono_f32(path: &Path) -> AppResult<DecodedWav> {
    let meta = fs::symlink_metadata(path).map_err(|source| AppError::Io {
        context: "stat wav input",
        source,
    })?;
    if meta.file_type().is_symlink() {
        return Err(AppError::InvalidWav {
            path: path.to_path_buf(),
            reason: "symlinks are rejected for audio input".to_owned(),
        });
    }
    if !meta.is_file() {
        return Err(AppError::InvalidWav {
            path: path.to_path_buf(),
            reason: "input path is not a regular file".to_owned(),
        });
    }
    if meta.len() > MAX_WAV_BYTES {
        return Err(AppError::InvalidWav {
            path: path.to_path_buf(),
            reason: format!("file size {} exceeds cap {MAX_WAV_BYTES}", meta.len()),
        });
    }

    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .map_err(|source| AppError::Io {
            context: "open wav input",
            source,
        })?;
    let mut raw = Zeroizing::new(Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0)));
    file.by_ref()
        .take(MAX_WAV_BYTES.saturating_add(1))
        .read_to_end(&mut raw)
        .map_err(|source| AppError::Io {
            context: "read wav input",
            source,
        })?;
    if (raw.len() as u64) > MAX_WAV_BYTES {
        return Err(AppError::InvalidWav {
            path: path.to_path_buf(),
            reason: format!("read size {} exceeds cap {MAX_WAV_BYTES}", raw.len()),
        });
    }

    decode_wav_bytes(path, &raw)
}

/// Decodes RIFF/WAVE bytes into mono `f32` samples.
pub fn decode_wav_bytes(path: &Path, bytes: &[u8]) -> AppResult<DecodedWav> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(AppError::InvalidWav {
            path: path.to_path_buf(),
            reason: "missing RIFF/WAVE header".to_owned(),
        });
    }

    let mut offset = 12_usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: Option<u16> = None;
    let mut sample_rate_hz: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    while offset.saturating_add(8) <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let payload_start = offset + 8;
        let payload_end =
            payload_start
                .checked_add(chunk_size)
                .ok_or_else(|| AppError::InvalidWav {
                    path: path.to_path_buf(),
                    reason: "chunk length overflow".to_owned(),
                })?;
        if payload_end > bytes.len() {
            return Err(AppError::InvalidWav {
                path: path.to_path_buf(),
                reason: "truncated RIFF chunk".to_owned(),
            });
        }
        let payload = &bytes[payload_start..payload_end];
        if chunk_id == b"fmt " {
            if payload.len() < 16 {
                return Err(AppError::InvalidWav {
                    path: path.to_path_buf(),
                    reason: "fmt chunk shorter than 16 bytes".to_owned(),
                });
            }
            audio_format = Some(u16::from_le_bytes([payload[0], payload[1]]));
            channels = Some(u16::from_le_bytes([payload[2], payload[3]]));
            sample_rate_hz = Some(u32::from_le_bytes([
                payload[4], payload[5], payload[6], payload[7],
            ]));
            bits_per_sample = Some(u16::from_le_bytes([payload[14], payload[15]]));
        } else if chunk_id == b"data" {
            data_slice = Some(payload);
        }
        // RIFF chunks are word-aligned (padded to even byte count).
        let padded = chunk_size.saturating_add(chunk_size % 2);
        offset = payload_start.saturating_add(padded);
    }

    let fmt = audio_format.ok_or_else(|| AppError::InvalidWav {
        path: path.to_path_buf(),
        reason: "missing fmt chunk".to_owned(),
    })?;
    let ch = channels.unwrap_or(0) as usize;
    let sr = sample_rate_hz.unwrap_or(0);
    let bps = bits_per_sample.unwrap_or(0);
    let data = data_slice.ok_or_else(|| AppError::InvalidWav {
        path: path.to_path_buf(),
        reason: "missing data chunk".to_owned(),
    })?;

    if ch == 0 || ch > 8 {
        return Err(AppError::InvalidWav {
            path: path.to_path_buf(),
            reason: format!("unsupported channel count {ch}"),
        });
    }
    if !(8_000..=192_000).contains(&sr) {
        return Err(AppError::InvalidWav {
            path: path.to_path_buf(),
            reason: format!("sample rate {sr} Hz outside 8000..=192000"),
        });
    }

    let mut samples = Zeroizing::new(Vec::new());
    match (fmt, bps) {
        (1, 16) => {
            let bytes_per_frame = ch * 2;
            if !data.len().is_multiple_of(bytes_per_frame) {
                return Err(AppError::InvalidWav {
                    path: path.to_path_buf(),
                    reason: "data chunk not aligned to 16-bit frame size".to_owned(),
                });
            }
            let frame_count = data.len() / bytes_per_frame;
            samples.reserve(frame_count);
            let inv_ch = 1.0_f32 / (ch as f32);
            for frame in data.chunks_exact(bytes_per_frame) {
                let mut sum = 0.0_f32;
                let (word_chunks, _) = frame.as_chunks::<2>();
                for s in word_chunks {
                    let v = i16::from_le_bytes(*s);
                    sum += f32::from(v) / 32_768.0_f32;
                }
                samples.push(sum * inv_ch);
            }
        }
        (3, 32) => {
            let bytes_per_frame = ch * 4;
            if !data.len().is_multiple_of(bytes_per_frame) {
                return Err(AppError::InvalidWav {
                    path: path.to_path_buf(),
                    reason: "data chunk not aligned to 32-bit float frame size".to_owned(),
                });
            }
            let frame_count = data.len() / bytes_per_frame;
            samples.reserve(frame_count);
            let inv_ch = 1.0_f32 / (ch as f32);
            for frame in data.chunks_exact(bytes_per_frame) {
                let mut sum = 0.0_f32;
                let (float_chunks, _) = frame.as_chunks::<4>();
                for s in float_chunks {
                    let v = f32::from_le_bytes(*s);
                    if !v.is_finite() {
                        return Err(AppError::InvalidWav {
                            path: path.to_path_buf(),
                            reason: "WAV contains non-finite float sample".to_owned(),
                        });
                    }
                    sum += v;
                }
                samples.push(sum * inv_ch);
            }
        }
        _ => {
            return Err(AppError::InvalidWav {
                path: path.to_path_buf(),
                reason: format!("unsupported WAV encoding (format={fmt}, bits={bps})"),
            });
        }
    }

    if samples.is_empty() {
        return Err(AppError::InvalidWav {
            path: path.to_path_buf(),
            reason: "WAV contains zero PCM samples".to_owned(),
        });
    }

    Ok(DecodedWav {
        sample_rate_hz: sr,
        samples,
    })
}

/// Encodes mono `f32` samples as a standard 16-bit mono PCM RIFF/WAVE byte buffer.
pub fn encode_wav_pcm16(sample_rate_hz: u32, samples: &[f32]) -> AppResult<Vec<u8>> {
    if !(8_000..=192_000).contains(&sample_rate_hz) {
        return Err(AppError::CliUsage {
            message: format!("invalid WAV sample rate {sample_rate_hz}"),
        });
    }
    let data_bytes = samples
        .len()
        .checked_mul(2)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| AppError::CliUsage {
            message: "WAV data size overflow".to_owned(),
        })?;
    let riff_size = data_bytes
        .checked_add(36)
        .ok_or_else(|| AppError::CliUsage {
            message: "WAV RIFF size overflow".to_owned(),
        })?;
    let byte_rate = sample_rate_hz.saturating_mul(2);

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1_u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes()); // block align
    out.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32_767.0_f32).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    Ok(out)
}
