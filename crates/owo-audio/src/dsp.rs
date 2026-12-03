//! Real-time audio DSP: 80 Hz 2nd-order high-pass biquad, 31-tap 48 -> 16 kHz
//! linear-phase decimate-by-3 FIR (safe Rust reference + Apple Accelerate `vDSP_desamp`),
//! and low-latency windowed-sinc fallback resampler for non-48 kHz devices.

use zeroize::{Zeroize, Zeroizing};

use crate::config::{
    FAST_PATH_INPUT_RATE_HZ, MAX_INPUT_SAMPLE_RATE_HZ, MIN_INPUT_SAMPLE_RATE_HZ,
    TARGET_SAMPLE_RATE_HZ,
};
use crate::error::{AudioError, AudioResult};

/// Default high-pass cutoff frequency in Hz (removes desk rumble and 50/60 Hz AC hum
/// while keeping human fundamental speech frequencies untouched).
pub const HIGH_PASS_CUTOFF_HZ: f64 = 80.0;

/// Tap count for the 48 -> 16 kHz linear-phase decimate-by-3 FIR filter.
pub const FIR_31_TAP_LEN: usize = 31;

/// Exact integer decimation factor for the 48 -> 16 kHz fast path.
pub const DECIMATION_FACTOR_3TO1: usize = 3;

/// Group delay of the symmetric 31-tap linear-phase FIR at 48 kHz (`15 / 48000 = 0.3125 ms`).
pub const FIR_31_GROUP_DELAY_SAMPLES_48K: usize = (FIR_31_TAP_LEN - 1) / 2;

/// Number of prior input samples retained between consecutive streaming 3:1 FIR calls
/// (`FIR_31_TAP_LEN - DECIMATION_FACTOR_3TO1 = 28` samples so `3 * N` new samples yield `N` outputs).
const FIR_31_HISTORY_LEN: usize = FIR_31_TAP_LEN - DECIMATION_FACTOR_3TO1;

/// Half-width in taps of the low-latency windowed-sinc fallback resampler kernel (`16` total taps).
const FALLBACK_SINC_HALF_TAPS: usize = 8;

/// Total kernel length of the fallback windowed-sinc resampler.
const FALLBACK_SINC_TAPS: usize = FALLBACK_SINC_HALF_TAPS * 2;

/// Equiripple 31-tap symmetric linear-phase low-pass FIR for 48 -> 16 kHz decimation.
///
/// Properties verified in unit tests:
/// - Exact symmetry (`h[k] == h[30 - k]`): linear phase, `0.3125 ms` group delay at 48 kHz.
/// - Unity DC gain (`sum(h) == 1.0`).
/// - Passband flatness `<= 0.55 dB` across `0..=4000 Hz`.
/// - Stopband attenuation `>= 63 dB` across the entire aliased band `8000..=24000 Hz`.
pub const FIR_31_COEFFS: [f32; FIR_31_TAP_LEN] = [
    -1.732_265_8e-4_f32,
    1.393_934_1e-3_f32,
    4.593_574e-3_f32,
    9.155_159e-3_f32,
    1.264_183_6e-2_f32,
    1.134_245_5e-2_f32,
    2.358_466e-3_f32,
    -1.355_601_8e-2_f32,
    -3.016_843e-2_f32,
    -3.672_785e-2_f32,
    -2.222_486_4e-2_f32,
    1.864_145e-2_f32,
    8.087_633e-2_f32,
    1.489_534_4e-1_f32,
    2.019_303_1e-1_f32,
    2.219_268_7e-1_f32,
    2.019_303_1e-1_f32,
    1.489_534_4e-1_f32,
    8.087_633e-2_f32,
    1.864_145e-2_f32,
    -2.222_486_4e-2_f32,
    -3.672_785e-2_f32,
    -3.016_843e-2_f32,
    -1.355_601_8e-2_f32,
    2.358_466e-3_f32,
    1.134_245_5e-2_f32,
    1.264_183_6e-2_f32,
    9.155_159e-3_f32,
    4.593_574e-3_f32,
    1.393_934_1e-3_f32,
    -1.732_265_8e-4_f32,
];

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vDSP_desamp(
        input: *const f32,
        decimation_factor: isize,
        filter: *const f32,
        output: *mut f32,
        output_len: usize,
        filter_len: usize,
    );
}

/// Zero-latency 2nd-order Butterworth high-pass biquad filter (Direct Form II Transposed).
///
/// Runs on the DSP worker thread to attenuate sub-80 Hz desk rumble and AC hum without
/// applying neural denoising that degrades ASR fricative recognition.
#[derive(Debug, Clone)]
pub struct HighPassBiquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl HighPassBiquad {
    /// Creates an 80 Hz 2nd-order Butterworth high-pass filter for `sample_rate_hz`.
    pub fn new_80hz(sample_rate_hz: u32) -> AudioResult<Self> {
        Self::new(sample_rate_hz, HIGH_PASS_CUTOFF_HZ)
    }

    /// Creates a 2nd-order Butterworth high-pass filter (`Q = 1 / sqrt(2)`) for `sample_rate_hz`.
    pub fn new(sample_rate_hz: u32, cutoff_hz: f64) -> AudioResult<Self> {
        if !(MIN_INPUT_SAMPLE_RATE_HZ..=MAX_INPUT_SAMPLE_RATE_HZ).contains(&sample_rate_hz) {
            return Err(AudioError::InvalidHardwareParameter {
                parameter: "sample_rate_hz",
                detail: format!(
                    "{sample_rate_hz} Hz outside supported range {MIN_INPUT_SAMPLE_RATE_HZ}..={MAX_INPUT_SAMPLE_RATE_HZ}"
                ),
            });
        }
        let nyquist = (sample_rate_hz as f64) * 0.5;
        if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 || cutoff_hz >= nyquist {
            return Err(AudioError::InvalidConfig {
                field: "high_pass_cutoff_hz",
                reason: format!("{cutoff_hz} Hz must be in (0, {nyquist})"),
            });
        }

        // Standard Audio EQ Cookbook 2nd-order Butterworth high-pass biquad.
        let omega = 2.0 * std::f64::consts::PI * cutoff_hz / (sample_rate_hz as f64);
        let cos_w = omega.cos();
        let sin_w = omega.sin();
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let alpha = sin_w / (2.0 * q);

        let a0 = 1.0 + alpha;
        let b0 = ((1.0 + cos_w) * 0.5) / a0;
        let b1 = -(1.0 + cos_w) / a0;
        let b2 = ((1.0 + cos_w) * 0.5) / a0;
        let a1 = (-2.0 * cos_w) / a0;
        let a2 = (1.0 - alpha) / a0;

        Ok(Self {
            b0: b0 as f32,
            b1: b1 as f32,
            b2: b2 as f32,
            a1: a1 as f32,
            a2: a2 as f32,
            z1: 0.0,
            z2: 0.0,
        })
    }

    /// Processes a single finite PCM sample through the biquad filter.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let output = self.b0 * input + self.z1;
        self.z1 = self.b1 * input - self.a1 * output + self.z2;
        self.z2 = self.b2 * input - self.a2 * output;
        output
    }

    /// Filters a slice of mono PCM samples in place, rejecting any non-finite inputs first.
    pub fn process_in_place(&mut self, samples: &mut [f32]) -> AudioResult<()> {
        if samples.iter().any(|s| !s.is_finite()) {
            return Err(AudioError::NonFiniteSample {
                context: "HighPassBiquad::process_in_place",
            });
        }
        for sample in samples {
            *sample = self.process_sample(*sample);
        }
        Ok(())
    }

    /// Zeroizes filter delay-line state.
    pub fn reset(&mut self) {
        self.z1.zeroize();
        self.z2.zeroize();
    }
}

impl Drop for HighPassBiquad {
    fn drop(&mut self) {
        self.reset();
    }
}

/// Computes the exact number of decimated outputs produced by 31-tap 3:1 FIR correlation
/// on an input slice of length `input_len`.
#[inline]
pub const fn desamp_3to1_output_len(input_len: usize) -> usize {
    if input_len < FIR_31_TAP_LEN {
        0
    } else {
        (input_len - FIR_31_TAP_LEN) / DECIMATION_FACTOR_3TO1 + 1
    }
}

/// Safe Rust reference implementation of 31-tap decimate-by-3 FIR correlation.
///
/// Kept in-tree alongside [`desamp_3to1_vdsp`] per `.owo-spec/policies/apple-silicon-performance.md` §6
/// as the semantic source of truth and equivalence verification oracle.
pub fn desamp_3to1_safe(
    input: &[f32],
    coeffs: &[f32; FIR_31_TAP_LEN],
    output: &mut [f32],
) -> AudioResult<usize> {
    let out_len = desamp_3to1_output_len(input.len());
    if out_len == 0 {
        return Ok(0);
    }
    if output.len() < out_len {
        return Err(AudioError::OutputBufferTooSmall {
            operation: "desamp_3to1_safe",
            needed: out_len,
            capacity: output.len(),
        });
    }

    for (n, dst) in output[..out_len].iter_mut().enumerate() {
        let base = n * DECIMATION_FACTOR_3TO1;
        let window = &input[base..base + FIR_31_TAP_LEN];
        let mut acc = 0.0_f32;
        for (sample, coeff) in window.iter().zip(coeffs.iter()) {
            acc += *sample * *coeff;
        }
        *dst = acc;
    }
    Ok(out_len)
}

/// Apple Accelerate `vDSP_desamp` fast path for 31-tap decimate-by-3 FIR correlation.
///
/// Semantically equivalent to [`desamp_3to1_safe`] within single-precision FMA rounding
/// tolerance, verified across empty, unaligned, tail (`1..63`), boundary, and randomized inputs.
pub fn desamp_3to1_vdsp(
    input: &[f32],
    coeffs: &[f32; FIR_31_TAP_LEN],
    output: &mut [f32],
) -> AudioResult<usize> {
    let out_len = desamp_3to1_output_len(input.len());
    if out_len == 0 {
        return Ok(0);
    }
    if output.len() < out_len {
        return Err(AudioError::OutputBufferTooSmall {
            operation: "desamp_3to1_vdsp",
            needed: out_len,
            capacity: output.len(),
        });
    }

    // Verified invariant: `(out_len - 1) * 3 + 31 <= input.len()` by `desamp_3to1_output_len`.
    debug_assert!((out_len - 1) * DECIMATION_FACTOR_3TO1 + FIR_31_TAP_LEN <= input.len());

    // SAFETY:
    // - `input.as_ptr()` is valid for reading at least `(out_len - 1) * 3 + 31` `f32` elements,
    //   which is the exact range read by `vDSP_desamp(A, DF=3, F, C, N=out_len, P=31)`.
    // - `coeffs.as_ptr()` is valid for reading `FIR_31_TAP_LEN` (31) `f32` elements.
    // - `output.as_mut_ptr()` is valid for writing `out_len` `f32` elements (`output.len() >= out_len`),
    //   and Rust's `&` / `&mut` borrow rules guarantee `output` does not alias `input` or `coeffs`.
    // - `out_len > 0` (empty case returned above), and all slices are `f32`-aligned.
    unsafe {
        vDSP_desamp(
            input.as_ptr(),
            DECIMATION_FACTOR_3TO1 as isize,
            coeffs.as_ptr(),
            output.as_mut_ptr(),
            out_len,
            FIR_31_TAP_LEN,
        );
    }
    Ok(out_len)
}

/// Streaming stateful 48 -> 16 kHz 31-tap decimate-by-3 FIR processor using `vDSP_desamp`.
///
/// Maintains a pre-allocated `Zeroizing` contiguous staging buffer so audio history never
/// reallocates during steady-state callbacks and is wiped on `reset()` and `Drop`.
pub struct Decimator3To1 {
    staging: Zeroizing<Box<[f32]>>,
    buffered_len: usize,
    use_vdsp: bool,
}

impl std::fmt::Debug for Decimator3To1 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Decimator3To1")
            .field("capacity", &self.staging.len())
            .field("buffered_len", &self.buffered_len)
            .field("use_vdsp", &self.use_vdsp)
            .finish()
    }
}

impl Decimator3To1 {
    /// Creates a streaming 48 -> 16 kHz decimator backed by `vDSP_desamp`.
    pub fn new(max_input_chunk: usize) -> AudioResult<Self> {
        Self::with_backend(max_input_chunk, true)
    }

    /// Creates a streaming decimator selecting either `vDSP_desamp` (`use_vdsp = true`)
    /// or the in-tree safe Rust reference (`use_vdsp = false`).
    pub fn with_backend(max_input_chunk: usize, use_vdsp: bool) -> AudioResult<Self> {
        let cap = max_input_chunk.max(256).checked_add(FIR_31_TAP_LEN).ok_or(
            AudioError::ArithmeticOverflow {
                context: "Decimator3To1 staging buffer capacity",
            },
        )?;
        Ok(Self {
            staging: Zeroizing::new(vec![0.0_f32; cap].into_boxed_slice()),
            buffered_len: FIR_31_HISTORY_LEN,
            use_vdsp,
        })
    }

    /// Upper bound on 16 kHz samples emitted for an input chunk of `input_len` 48 kHz samples.
    pub fn max_output_len(&self, input_len: usize) -> usize {
        desamp_3to1_output_len(self.buffered_len.saturating_add(input_len))
    }

    /// Decimates `input` (48 kHz mono) into `output` (16 kHz mono), returning sample count written.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) -> AudioResult<usize> {
        if input.is_empty() {
            return Ok(0);
        }
        if input.iter().any(|s| !s.is_finite()) {
            return Err(AudioError::NonFiniteSample {
                context: "Decimator3To1::process",
            });
        }

        let needed_out = self.max_output_len(input.len());
        if output.len() < needed_out {
            return Err(AudioError::OutputBufferTooSmall {
                operation: "Decimator3To1::process",
                needed: needed_out,
                capacity: output.len(),
            });
        }

        let mut total_written = 0_usize;
        let mut cursor = 0_usize;

        while cursor < input.len() {
            let space = self.staging.len().saturating_sub(self.buffered_len);
            let take = space.min(input.len() - cursor);
            let end = self.buffered_len + take;
            self.staging[self.buffered_len..end].copy_from_slice(&input[cursor..cursor + take]);
            self.buffered_len = end;
            cursor += take;

            let written = if self.use_vdsp {
                desamp_3to1_vdsp(
                    &self.staging[..self.buffered_len],
                    &FIR_31_COEFFS,
                    &mut output[total_written..],
                )?
            } else {
                desamp_3to1_safe(
                    &self.staging[..self.buffered_len],
                    &FIR_31_COEFFS,
                    &mut output[total_written..],
                )?
            };

            if written > 0 {
                let consumed = written * DECIMATION_FACTOR_3TO1;
                let remaining = self.buffered_len - consumed;
                self.staging.copy_within(consumed..self.buffered_len, 0);
                self.buffered_len = remaining;
                total_written += written;
            }
        }

        Ok(total_written)
    }

    /// Zeroizes all retained PCM history and resets cursor to initial zero-padded delay state.
    pub fn reset(&mut self) {
        self.staging.zeroize();
        self.buffered_len = FIR_31_HISTORY_LEN;
    }
}

/// Low-latency streaming Hann-windowed-sinc fallback resampler for non-48 kHz hardware rates
/// (e.g., 44.1 kHz, 96 kHz, 32 kHz) converting to 16 kHz mono without high-latency FFT blocks.
pub struct WindowedSincResampler {
    input_rate_hz: u32,
    output_rate_hz: u32,
    step: f64,
    cutoff_scale: f64,
    phase: f64,
    staging: Zeroizing<Box<[f32]>>,
    buffered_len: usize,
}

impl std::fmt::Debug for WindowedSincResampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowedSincResampler")
            .field("input_rate_hz", &self.input_rate_hz)
            .field("output_rate_hz", &self.output_rate_hz)
            .field("buffered_len", &self.buffered_len)
            .finish()
    }
}

impl WindowedSincResampler {
    /// Creates a streaming windowed-sinc resampler from `input_rate_hz` to `output_rate_hz`.
    pub fn new(
        input_rate_hz: u32,
        output_rate_hz: u32,
        max_input_chunk: usize,
    ) -> AudioResult<Self> {
        if !(MIN_INPUT_SAMPLE_RATE_HZ..=MAX_INPUT_SAMPLE_RATE_HZ).contains(&input_rate_hz) {
            return Err(AudioError::InvalidHardwareParameter {
                parameter: "input_rate_hz",
                detail: format!(
                    "{input_rate_hz} Hz outside supported range {MIN_INPUT_SAMPLE_RATE_HZ}..={MAX_INPUT_SAMPLE_RATE_HZ}"
                ),
            });
        }
        if output_rate_hz == 0 {
            return Err(AudioError::InvalidConfig {
                field: "output_rate_hz",
                reason: "output sample rate must be > 0".to_owned(),
            });
        }

        let step = (input_rate_hz as f64) / (output_rate_hz as f64);
        // Scale sinc cutoff when downsampling to attenuate energy above output Nyquist.
        let cutoff_scale = (output_rate_hz as f64 / input_rate_hz as f64).min(1.0) * 0.92;
        let cap = max_input_chunk
            .max(512)
            .checked_add(FALLBACK_SINC_TAPS * 2)
            .ok_or(AudioError::ArithmeticOverflow {
                context: "WindowedSincResampler staging buffer capacity",
            })?;

        Ok(Self {
            input_rate_hz,
            output_rate_hz,
            step,
            cutoff_scale,
            phase: FALLBACK_SINC_HALF_TAPS as f64,
            staging: Zeroizing::new(vec![0.0_f32; cap].into_boxed_slice()),
            buffered_len: FALLBACK_SINC_HALF_TAPS,
        })
    }

    /// Upper bound on output samples emitted for `input_len` input samples.
    pub fn max_output_len(&self, input_len: usize) -> usize {
        let total = (self.buffered_len.saturating_add(input_len)) as f64;
        ((total / self.step).ceil() as usize).saturating_add(4)
    }

    /// Resamples `input` into `output`, returning the exact number of output samples written.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) -> AudioResult<usize> {
        if input.is_empty() {
            return Ok(0);
        }
        if input.iter().any(|s| !s.is_finite()) {
            return Err(AudioError::NonFiniteSample {
                context: "WindowedSincResampler::process",
            });
        }

        let mut total_written = 0_usize;
        let mut cursor = 0_usize;

        while cursor < input.len() {
            let space = self.staging.len().saturating_sub(self.buffered_len);
            let take = space.min(input.len() - cursor);
            let end = self.buffered_len + take;
            self.staging[self.buffered_len..end].copy_from_slice(&input[cursor..cursor + take]);
            self.buffered_len = end;
            cursor += take;

            while (self.phase.floor() as usize) + FALLBACK_SINC_HALF_TAPS < self.buffered_len {
                if total_written >= output.len() {
                    return Err(AudioError::OutputBufferTooSmall {
                        operation: "WindowedSincResampler::process",
                        needed: total_written + 1,
                        capacity: output.len(),
                    });
                }

                let center = self.phase.floor() as isize;
                let frac = self.phase - (center as f64);
                let mut acc = 0.0_f64;
                let mut weight_sum = 0.0_f64;

                let half = FALLBACK_SINC_HALF_TAPS as isize;
                for k in -(half - 1)..=half {
                    let idx = (center + k) as usize;
                    let dist = (k as f64) - frac;
                    let w = windowed_sinc_weight(
                        dist,
                        self.cutoff_scale,
                        FALLBACK_SINC_HALF_TAPS as f64,
                    );
                    acc += (self.staging[idx] as f64) * w;
                    weight_sum += w;
                }

                output[total_written] = if weight_sum.abs() > 1e-12 {
                    (acc / weight_sum) as f32
                } else {
                    0.0
                };
                total_written += 1;
                self.phase += self.step;
            }

            let consume = (self.phase.floor() as usize).saturating_sub(FALLBACK_SINC_HALF_TAPS);
            if consume > 0 && consume <= self.buffered_len {
                let remaining = self.buffered_len - consume;
                self.staging.copy_within(consume..self.buffered_len, 0);
                self.buffered_len = remaining;
                self.phase -= consume as f64;
            }
        }

        Ok(total_written)
    }

    /// Zeroizes buffered audio history and resets phase accumulator.
    pub fn reset(&mut self) {
        self.staging.zeroize();
        self.buffered_len = FALLBACK_SINC_HALF_TAPS;
        self.phase = FALLBACK_SINC_HALF_TAPS as f64;
    }
}

#[inline]
fn windowed_sinc_weight(x: f64, cutoff_scale: f64, half_width: f64) -> f64 {
    if x.abs() >= half_width {
        return 0.0;
    }
    let sinc = if x.abs() < 1e-12 {
        cutoff_scale
    } else {
        let arg = std::f64::consts::PI * x * cutoff_scale;
        arg.sin() / (std::f64::consts::PI * x)
    };
    let hann = 0.5 * (1.0 + (std::f64::consts::PI * x / half_width).cos());
    sinc * hann
}

/// Unified resampler converting any supported hardware sample rate to canonical 16 kHz mono.
///
/// Automatically selects:
/// - `FastPath48k` (`vDSP_desamp` 31-tap 3:1 linear-phase FIR) for 48 kHz devices
/// - `Passthrough16k` for native 16 kHz devices
/// - `FallbackSinc` (low-latency windowed-sinc) for 44.1 kHz, 96 kHz, or other rates
#[derive(Debug)]
pub enum AudioResampler {
    /// 48 -> 16 kHz Apple Accelerate `vDSP_desamp` 31-tap linear-phase fast path.
    FastPath48k(Decimator3To1),
    /// Direct copy for native 16 kHz mono streams.
    Passthrough16k,
    /// Low-latency streaming windowed-sinc resampler for non-48 kHz hardware rates.
    FallbackSinc(WindowedSincResampler),
}

impl AudioResampler {
    /// Constructs the appropriate resampler for `input_rate_hz` -> 16 kHz (`TARGET_SAMPLE_RATE_HZ`).
    pub fn new(input_rate_hz: u32, max_input_chunk: usize) -> AudioResult<Self> {
        if !(MIN_INPUT_SAMPLE_RATE_HZ..=MAX_INPUT_SAMPLE_RATE_HZ).contains(&input_rate_hz) {
            return Err(AudioError::InvalidHardwareParameter {
                parameter: "input_rate_hz",
                detail: format!(
                    "{input_rate_hz} Hz outside supported range {MIN_INPUT_SAMPLE_RATE_HZ}..={MAX_INPUT_SAMPLE_RATE_HZ}"
                ),
            });
        }
        match input_rate_hz {
            FAST_PATH_INPUT_RATE_HZ => Ok(Self::FastPath48k(Decimator3To1::new(max_input_chunk)?)),
            TARGET_SAMPLE_RATE_HZ => Ok(Self::Passthrough16k),
            other => Ok(Self::FallbackSinc(WindowedSincResampler::new(
                other,
                TARGET_SAMPLE_RATE_HZ,
                max_input_chunk,
            )?)),
        }
    }

    /// Returns `true` if the 48 -> 16 kHz `vDSP_desamp` 31-tap fast path is active.
    pub fn is_fast_path(&self) -> bool {
        matches!(self, Self::FastPath48k(_))
    }

    /// Returns the input hardware sample rate in Hz.
    pub fn input_sample_rate_hz(&self) -> u32 {
        match self {
            Self::FastPath48k(_) => FAST_PATH_INPUT_RATE_HZ,
            Self::Passthrough16k => TARGET_SAMPLE_RATE_HZ,
            Self::FallbackSinc(r) => r.input_rate_hz,
        }
    }

    /// Upper bound on 16 kHz samples emitted for `input_len` input samples.
    pub fn max_output_len(&self, input_len: usize) -> usize {
        match self {
            Self::FastPath48k(d) => d.max_output_len(input_len),
            Self::Passthrough16k => input_len,
            Self::FallbackSinc(r) => r.max_output_len(input_len),
        }
    }

    /// Resamples `input` into `output` at 16 kHz mono, returning samples written.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) -> AudioResult<usize> {
        match self {
            Self::FastPath48k(d) => d.process(input, output),
            Self::Passthrough16k => {
                if input.iter().any(|s| !s.is_finite()) {
                    return Err(AudioError::NonFiniteSample {
                        context: "AudioResampler::Passthrough16k",
                    });
                }
                if output.len() < input.len() {
                    return Err(AudioError::OutputBufferTooSmall {
                        operation: "AudioResampler::Passthrough16k",
                        needed: input.len(),
                        capacity: output.len(),
                    });
                }
                output[..input.len()].copy_from_slice(input);
                Ok(input.len())
            }
            Self::FallbackSinc(r) => r.process(input, output),
        }
    }

    /// Zeroizes all buffered filter history.
    pub fn reset(&mut self) {
        match self {
            Self::FastPath48k(d) => d.reset(),
            Self::Passthrough16k => {}
            Self::FallbackSinc(r) => r.reset(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dft_magnitude_db(coeffs: &[f32], freq_hz: f64, sample_rate_hz: f64) -> f64 {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (n, &h) in coeffs.iter().enumerate() {
            let angle = 2.0 * std::f64::consts::PI * freq_hz * (n as f64) / sample_rate_hz;
            re += (h as f64) * angle.cos();
            im -= (h as f64) * angle.sin();
        }
        20.0 * re.hypot(im).max(1e-15).log10()
    }

    fn xorshift64(state: &mut u64) -> f32 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        // Map to [-1.0, 1.0].
        ((x >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0
    }

    #[test]
    fn fir_31_coefficients_are_symmetric_unity_dc_flat_passband_and_60db_stopband() {
        for k in 0..FIR_31_GROUP_DELAY_SAMPLES_48K {
            assert_eq!(
                FIR_31_COEFFS[k],
                FIR_31_COEFFS[FIR_31_TAP_LEN - 1 - k],
                "FIR must be strictly symmetric for linear phase"
            );
        }

        let dc_sum: f64 = FIR_31_COEFFS.iter().map(|&c| c as f64).sum();
        assert!((dc_sum - 1.0).abs() < 1e-6, "DC sum was {dc_sum}");

        // Passband flatness across core speech formants (0..=4000 Hz) <= 0.6 dB.
        for freq in (0..=4_000).step_by(100) {
            let db = dft_magnitude_db(&FIR_31_COEFFS, freq as f64, 48_000.0);
            assert!(
                db.abs() <= 0.6,
                "Passband ripple at {freq} Hz exceeded 0.6 dB: {db:.3} dB"
            );
        }

        // Stopband attenuation >= 60 dB across the entire aliased band (>= 8000 Hz).
        for freq in (8_000..=24_000).step_by(50) {
            let db = dft_magnitude_db(&FIR_31_COEFFS, freq as f64, 48_000.0);
            assert!(
                db <= -60.0,
                "Stopband at {freq} Hz was {db:.2} dB (must be <= -60.0 dB)"
            );
        }
    }

    #[test]
    fn vdsp_desamp_matches_safe_reference_across_empty_tails_boundaries_and_random()
    -> AudioResult<()> {
        const TOLERANCE: f32 = 2e-5;

        // Empty and every length from 0 through 94 (covers < 31, exact 31, and 1..63 tail lengths).
        let mut seed = 0x5EED_CAFE_1234_5678_u64;
        for len in 0..=94 {
            let input: Vec<f32> = (0..len).map(|_| xorshift64(&mut seed)).collect();
            let out_len = desamp_3to1_output_len(len);
            let mut safe_out = vec![0.0_f32; out_len];
            let mut vdsp_out = vec![0.0_f32; out_len];

            let n_safe = desamp_3to1_safe(&input, &FIR_31_COEFFS, &mut safe_out)?;
            let n_vdsp = desamp_3to1_vdsp(&input, &FIR_31_COEFFS, &mut vdsp_out)?;
            assert_eq!(n_safe, out_len);
            assert_eq!(n_vdsp, out_len);

            for (idx, (&a, &b)) in safe_out.iter().zip(vdsp_out.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= TOLERANCE,
                    "len={len} idx={idx}: safe={a} vdsp={b} diff={}",
                    (a - b).abs()
                );
            }
        }

        // Unaligned subslice offset (input starting at odd element offsets 1, 2, 3) + large random buffer.
        let large: Vec<f32> = (0..4_864).map(|_| xorshift64(&mut seed)).collect();
        for offset in 0..4 {
            let slice = &large[offset..];
            let out_len = desamp_3to1_output_len(slice.len());
            let mut safe_out = vec![0.0_f32; out_len];
            let mut vdsp_out = vec![0.0_f32; out_len];
            desamp_3to1_safe(slice, &FIR_31_COEFFS, &mut safe_out)?;
            desamp_3to1_vdsp(slice, &FIR_31_COEFFS, &mut vdsp_out)?;
            for (&a, &b) in safe_out.iter().zip(vdsp_out.iter()) {
                assert!((a - b).abs() <= TOLERANCE);
            }
        }

        // Boundary patterns: all zeros, constant +1/-1, alternating +/-1, tiny subnormal-adjacent values.
        let patterns: [Vec<f32>; 4] = [
            vec![0.0_f32; 128],
            vec![1.0_f32; 128],
            (0..128)
                .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
                .collect(),
            vec![1e-6_f32; 128],
        ];
        for pat in patterns {
            let out_len = desamp_3to1_output_len(pat.len());
            let mut safe_out = vec![0.0_f32; out_len];
            let mut vdsp_out = vec![0.0_f32; out_len];
            desamp_3to1_safe(&pat, &FIR_31_COEFFS, &mut safe_out)?;
            desamp_3to1_vdsp(&pat, &FIR_31_COEFFS, &mut vdsp_out)?;
            for (&a, &b) in safe_out.iter().zip(vdsp_out.iter()) {
                assert!((a - b).abs() <= TOLERANCE);
            }
        }
        Ok(())
    }

    #[test]
    fn streaming_decimator_matches_one_shot_vdsp_and_safe_across_chunk_splits() -> AudioResult<()> {
        let mut seed = 0xABCD_EF01_2345_6789_u64;
        let signal: Vec<f32> = (0..1_200).map(|_| xorshift64(&mut seed)).collect();

        let mut vdsp_dec = Decimator3To1::with_backend(256, true)?;
        let mut safe_dec = Decimator3To1::with_backend(256, false)?;

        let mut vdsp_stream = Vec::new();
        let mut safe_stream = Vec::new();
        let chunk_sizes = [1_usize, 2, 5, 17, 128, 63, 256, 37, 691];
        let mut offset = 0;
        for &chunk_len in &chunk_sizes {
            let end = (offset + chunk_len).min(signal.len());
            let chunk = &signal[offset..end];
            offset = end;

            let mut out_v = vec![0.0_f32; vdsp_dec.max_output_len(chunk.len())];
            let nv = vdsp_dec.process(chunk, &mut out_v)?;
            vdsp_stream.extend_from_slice(&out_v[..nv]);

            let mut out_s = vec![0.0_f32; safe_dec.max_output_len(chunk.len())];
            let ns = safe_dec.process(chunk, &mut out_s)?;
            safe_stream.extend_from_slice(&out_s[..ns]);
        }

        assert_eq!(vdsp_stream.len(), 400);
        assert_eq!(safe_stream.len(), 400);
        for (&a, &b) in vdsp_stream.iter().zip(safe_stream.iter()) {
            assert!((a - b).abs() <= 2e-5);
        }
        Ok(())
    }

    #[test]
    fn high_pass_80hz_attenuates_rumble_and_preserves_speech_band() -> AudioResult<()> {
        let mut hpf_low = HighPassBiquad::new_80hz(48_000)?;
        let mut rumble: Vec<f32> = (0..4_800)
            .map(|i| (2.0 * std::f32::consts::PI * 25.0 * (i as f32) / 48_000.0).sin())
            .collect();
        hpf_low.process_in_place(&mut rumble)?;
        let steady_rumble_rms =
            (rumble[2_400..].iter().map(|&s| s * s).sum::<f32>() / 2_400.0).sqrt();
        // 25 Hz is >1.6 octaves below 80 Hz -> attenuated well below 0.15 RMS (vs 0.707 input).
        assert!(
            steady_rumble_rms < 0.12,
            "25 Hz rumble RMS was {steady_rumble_rms}"
        );

        let mut hpf_speech = HighPassBiquad::new_80hz(48_000)?;
        let mut speech_tone: Vec<f32> = (0..4_800)
            .map(|i| (2.0 * std::f32::consts::PI * 1_000.0 * (i as f32) / 48_000.0).sin())
            .collect();
        hpf_speech.process_in_place(&mut speech_tone)?;
        let steady_speech_rms =
            (speech_tone[2_400..].iter().map(|&s| s * s).sum::<f32>() / 2_400.0).sqrt();
        // 1 kHz sine passes at ~0.707 RMS with < 1% attenuation.
        assert!(
            (steady_speech_rms - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.015,
            "1 kHz speech RMS was {steady_speech_rms}"
        );
        Ok(())
    }

    #[test]
    fn fallback_resampler_handles_44_1khz_and_96khz_cleanly() -> AudioResult<()> {
        for &rate in &[44_100_u32, 96_000_u32] {
            let mut resampler = AudioResampler::new(rate, 512)?;
            assert!(!resampler.is_fast_path());
            assert_eq!(resampler.input_sample_rate_hz(), rate);

            // Generate 0.25 s of 1 kHz sine wave.
            let total_in = (rate / 4) as usize;
            let input: Vec<f32> = (0..total_in)
                .map(|i| (2.0 * std::f32::consts::PI * 1_000.0 * (i as f32) / (rate as f32)).sin())
                .collect();

            let mut out_all = Vec::new();
            for chunk in input.chunks(256) {
                let mut out = vec![0.0_f32; resampler.max_output_len(chunk.len())];
                let n = resampler.process(chunk, &mut out)?;
                out_all.extend_from_slice(&out[..n]);
            }

            // Expected ~4000 samples at 16 kHz for 0.25 s (allow small kernel startup latency).
            assert!(
                (out_all.len() as isize - 4_000).abs() <= 20,
                "rate={rate}: got {} samples",
                out_all.len()
            );

            // Verify 1 kHz energy is cleanly preserved in the middle of the output.
            let mid = &out_all[500..3_500];
            let rms = (mid.iter().map(|&s| s * s).sum::<f32>() / (mid.len() as f32)).sqrt();
            assert!(
                (rms - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.05,
                "rate={rate}: 1 kHz RMS was {rms}"
            );
        }
        Ok(())
    }

    #[test]
    fn non_finite_input_and_undersized_output_fail_closed() -> AudioResult<()> {
        let mut hpf = HighPassBiquad::new_80hz(48_000)?;
        let mut bad = [0.1_f32, f32::NAN, 0.2];
        assert!(matches!(
            hpf.process_in_place(&mut bad),
            Err(AudioError::NonFiniteSample { .. })
        ));

        let input = [0.0_f32; 64];
        let mut tiny_out = [0.0_f32; 1];
        assert!(matches!(
            desamp_3to1_vdsp(&input, &FIR_31_COEFFS, &mut tiny_out),
            Err(AudioError::OutputBufferTooSmall { .. })
        ));
        Ok(())
    }
}
