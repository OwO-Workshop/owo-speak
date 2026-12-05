//! Two-tier lock-free audio handoff (`rtrb` SPSC) and worker-owned 500 ms
//! `Zeroizing` Pre-Roll Ring (`Zeroizing<Box<[f32; 8000]>>`) with `mHostTime` continuity.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use owo_core::SensitivePcm;
use rtrb::{Consumer, Producer, RingBuffer};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::config::TARGET_SAMPLE_RATE_HZ;
use crate::error::{AudioError, AudioResult};

/// Fixed 500 ms capacity at 16 kHz mono (`8000` `f32` samples = `32 KiB` fixed allocation).
pub const PRE_ROLL_CAPACITY_SAMPLES: usize = 8_000;

/// Maximum pre-roll window in milliseconds (`500 ms`).
pub const PRE_ROLL_MAX_MS: u16 = 500;

/// Minimum pre-roll snapshot window in milliseconds (`1 ms`).
pub const PRE_ROLL_MIN_MS: u16 = 1;

/// Default capacity for the parallel `mHostTime` anchor ring alongside the Tier-1 SPSC PCM ring.
const ANCHOR_RING_CAPACITY: usize = 256;

/// Nanoseconds per second for Mach host-time conversion.
const NANOS_PER_SEC: u128 = 1_000_000_000;

/// C layout of Mach's `mach_timebase_info_data_t`, filled by [`mach_timebase_info`].
#[repr(C)]
struct MachTimebaseInfo {
    /// Tick-to-nanosecond numerator.
    numer: u32,
    /// Tick-to-nanosecond denominator.
    denom: u32,
}

#[link(name = "System", kind = "framework")]
unsafe extern "C" {
    /// Writes the Mach tick timebase into `info`; returns `0` (`KERN_SUCCESS`) on success.
    fn mach_timebase_info(info: *mut MachTimebaseInfo) -> i32;
}

/// Mach monotonic timebase ratio (`nanos = ticks * numer / denom`) for `mHostTime` interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostTimeBase {
    /// Numerator from `mach_timebase_info`.
    pub numer: u32,
    /// Denominator from `mach_timebase_info` (always non-zero).
    pub denom: u32,
}

impl HostTimeBase {
    /// Apple Silicon 24 MHz counter timebase (`125 / 3` ns per tick).
    pub const APPLE_SILICON_24MHZ: Self = Self {
        numer: 125,
        denom: 3,
    };

    /// 1:1 nanosecond timebase useful for deterministic unit tests.
    pub const NANOS_1TO1: Self = Self { numer: 1, denom: 1 };

    /// Queries the live macOS `mach_timebase_info` kernel ratio.
    ///
    /// Falls back to [`Self::APPLE_SILICON_24MHZ`] if the call fails or returns a zero term.
    pub fn system() -> Self {
        let mut info = MachTimebaseInfo { numer: 0, denom: 0 };
        // SAFETY: `info` is a valid, aligned stack local written by the macOS Mach syscall.
        let rc = unsafe { mach_timebase_info(&raw mut info) };
        if rc == 0 && info.numer > 0 && info.denom > 0 {
            Self {
                numer: info.numer,
                denom: info.denom,
            }
        } else {
            Self::APPLE_SILICON_24MHZ
        }
    }

    /// Converts a sample duration at `sample_rate_hz` into Mach `mHostTime` ticks (rounded to nearest).
    ///
    /// Computes `samples * 1e9 * denom / (sample_rate_hz * numer)` in `u128`. Fails with
    /// [`AudioError::InvalidHardwareParameter`] on a zero rate or timebase term, and
    /// [`AudioError::ArithmeticOverflow`] when the result does not fit `u64`.
    pub fn samples_to_ticks(self, samples: u64, sample_rate_hz: u32) -> AudioResult<u64> {
        if sample_rate_hz == 0 || self.numer == 0 || self.denom == 0 {
            return Err(AudioError::InvalidHardwareParameter {
                parameter: "HostTimeBase",
                detail: "sample rate and Mach timebase must be non-zero".to_owned(),
            });
        }
        let num = (samples as u128)
            .checked_mul(NANOS_PER_SEC)
            .and_then(|v| v.checked_mul(self.denom as u128))
            .ok_or(AudioError::ArithmeticOverflow {
                context: "HostTimeBase::samples_to_ticks numerator",
            })?;
        let den = (sample_rate_hz as u128)
            .checked_mul(self.numer as u128)
            .ok_or(AudioError::ArithmeticOverflow {
                context: "HostTimeBase::samples_to_ticks denominator",
            })?;
        let ticks = (num + (den / 2)) / den;
        u64::try_from(ticks).map_err(|_| AudioError::ArithmeticOverflow {
            context: "HostTimeBase::samples_to_ticks u64 conversion",
        })
    }

    /// Converts Mach `mHostTime` ticks into monotonic nanoseconds.
    ///
    /// Fails with [`AudioError::InvalidHardwareParameter`] on a zero denominator, and
    /// [`AudioError::ArithmeticOverflow`] when the result does not fit `u64`.
    pub fn ticks_to_nanos(self, ticks: u64) -> AudioResult<u64> {
        if self.denom == 0 {
            return Err(AudioError::InvalidHardwareParameter {
                parameter: "HostTimeBase::denom",
                detail: "timebase denominator must be non-zero".to_owned(),
            });
        }
        let nanos = (ticks as u128).checked_mul(self.numer as u128).ok_or(
            AudioError::ArithmeticOverflow {
                context: "HostTimeBase::ticks_to_nanos",
            },
        )? / (self.denom as u128);
        u64::try_from(nanos).map_err(|_| AudioError::ArithmeticOverflow {
            context: "HostTimeBase::ticks_to_nanos u64 conversion",
        })
    }
}

/// Monotonic `mHostTime` anchor paired with a cumulative Tier-1 sample stream index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostTimeAnchor {
    /// Cumulative mono sample index at the start of the CoreAudio callback buffer.
    pub sample_index: u64,
    /// Raw CoreAudio `AudioTimeStamp::mHostTime` in Mach ticks.
    pub host_time: u64,
}

/// Shared lock-free telemetry counters for Tier-1 SPSC transfer health.
#[derive(Debug, Default)]
pub struct TransferStats {
    /// Samples the producer could not fit in the ring.
    dropped_samples: AtomicU64,
    /// Host-time anchors the producer could not fit in the anchor ring.
    dropped_anchors: AtomicU64,
    /// Samples the producer wrote into the ring.
    pushed_samples: AtomicU64,
}

impl TransferStats {
    /// Total PCM samples dropped when the DSP worker fell behind the IOProc.
    pub fn dropped_samples(&self) -> u64 {
        self.dropped_samples.load(Ordering::Relaxed)
    }

    /// Total `mHostTime` anchors dropped when the anchor ring was full.
    pub fn dropped_anchors(&self) -> u64 {
        self.dropped_anchors.load(Ordering::Relaxed)
    }

    /// Total PCM samples accepted into the Tier-1 SPSC ring.
    pub fn pushed_samples(&self) -> u64 {
        self.pushed_samples.load(Ordering::Relaxed)
    }
}

/// Tier-1 wait-free SPSC producer owned strictly by the real-time audio capture callback.
pub struct AudioTransferProducer {
    /// Write half of the mono PCM ring.
    pcm: Producer<f32>,
    /// Write half of the anchor ring: one anchor per chunk that wrote any samples.
    anchors: Producer<HostTimeAnchor>,
    /// Counters shared with the consumer.
    stats: Arc<TransferStats>,
    /// Stream index the next written sample gets; dropped samples do not advance it.
    next_sample_index: u64,
}

impl AudioTransferProducer {
    /// Pushes a mono PCM chunk and its `mHostTime` anchor wait-free with zero allocations.
    ///
    /// Returns the number of samples written; the ring keeps the head of the chunk and drops its
    /// tail. Dropped samples add to [`TransferStats::dropped_samples`]. The anchor is pushed only
    /// when at least one sample was written; a full anchor ring adds to
    /// [`TransferStats::dropped_anchors`] instead.
    pub fn push_chunk(&mut self, samples: &[f32], host_time: u64) -> usize {
        self.push_with(samples.len(), host_time, |i| samples[i])
    }

    /// Like [`Self::push_chunk`], but sample `i` of the `len`-sample chunk is `sample_at(i)`, so
    /// callers can transform (e.g. downmix) straight into the ring without a scratch buffer.
    ///
    /// `sample_at` is called once for each `i` in `0..written`, in order, and never for dropped
    /// samples.
    pub fn push_with(
        &mut self,
        len: usize,
        host_time: u64,
        sample_at: impl Fn(usize) -> f32,
    ) -> usize {
        if len == 0 {
            return 0;
        }

        let start_index = self.next_sample_index;
        let available = self.pcm.slots();
        let to_write = available.min(len);
        let dropped = len - to_write;

        if to_write > 0
            && let Ok(mut chunk) = self.pcm.write_chunk_uninit(to_write)
        {
            let (first, second) = chunk.as_mut_slices();
            let first_len = first.len();
            for (i, dst) in first.iter_mut().enumerate() {
                dst.write(sample_at(i));
            }
            for (i, dst) in second.iter_mut().enumerate() {
                dst.write(sample_at(first_len + i));
            }
            // SAFETY: Every element across `first` and `second` (`first.len() + second.len() == to_write`)
            // was initialized above before committing `to_write` slots to the SPSC ring.
            unsafe {
                chunk.commit_all();
            }

            self.next_sample_index = self.next_sample_index.wrapping_add(to_write as u64);
            self.stats
                .pushed_samples
                .fetch_add(to_write as u64, Ordering::Relaxed);

            if self
                .anchors
                .push(HostTimeAnchor {
                    sample_index: start_index,
                    host_time,
                })
                .is_err()
            {
                self.stats.dropped_anchors.fetch_add(1, Ordering::Relaxed);
            }
        }

        if dropped > 0 {
            self.stats
                .dropped_samples
                .fetch_add(dropped as u64, Ordering::Relaxed);
        }

        to_write
    }

    /// Adds `samples` the caller could not push at all to [`TransferStats::dropped_samples`].
    pub(crate) fn count_dropped(&self, samples: usize) {
        self.stats
            .dropped_samples
            .fetch_add(samples as u64, Ordering::Relaxed);
    }

    /// Returns a handle to the shared lock-free transfer counters.
    pub fn stats(&self) -> Arc<TransferStats> {
        Arc::clone(&self.stats)
    }
}

/// Tier-1 wait-free SPSC consumer owned by the off-RT DSP worker thread.
pub struct AudioTransferConsumer {
    /// Read half of the mono PCM ring.
    pcm: Consumer<f32>,
    /// Read half of the anchor ring.
    anchors: Consumer<HostTimeAnchor>,
    /// Counters shared with the producer.
    stats: Arc<TransferStats>,
    /// Samples popped so far; the stream index of the next sample to pop.
    consumed_samples: u64,
    /// Newest anchor at or before the end of the last popped chunk; `None` until one arrives.
    latest_anchor: Option<HostTimeAnchor>,
}

impl AudioTransferConsumer {
    /// Drains up to `dst.len()` mono PCM samples wait-free and returns `(count, latest_anchor)`.
    ///
    /// Pops every anchor whose `sample_index` is at or before the end of the drained chunk, so
    /// `latest_anchor` is the one to interpolate this chunk's start time from.
    pub fn pop_chunk(&mut self, dst: &mut [f32]) -> (usize, Option<HostTimeAnchor>) {
        let available = self.pcm.slots();
        let to_read = available.min(dst.len());
        if to_read == 0 {
            return (0, self.latest_anchor);
        }

        let mut read = 0_usize;
        if let Ok(chunk) = self.pcm.read_chunk(to_read) {
            let (first, second) = chunk.as_slices();
            let first_len = first.len();
            dst[..first_len].copy_from_slice(first);
            dst[first_len..first_len + second.len()].copy_from_slice(second);
            read = first_len + second.len();
            chunk.commit_all();
        }

        let chunk_end_index = self.consumed_samples.wrapping_add(read as u64);
        while let Ok(peek) = self.anchors.peek() {
            if peek.sample_index <= chunk_end_index {
                if let Ok(anchor) = self.anchors.pop() {
                    self.latest_anchor = Some(anchor);
                }
            } else {
                break;
            }
        }
        self.consumed_samples = chunk_end_index;
        (read, self.latest_anchor)
    }

    /// Returns the total number of samples popped by this consumer so far.
    pub fn consumed_samples(&self) -> u64 {
        self.consumed_samples
    }

    /// Returns a handle to the shared lock-free transfer counters.
    pub fn stats(&self) -> Arc<TransferStats> {
        Arc::clone(&self.stats)
    }

    /// Returns `true` when the producer half has been dropped (ordered teardown check).
    pub fn is_abandoned(&self) -> bool {
        self.pcm.is_abandoned()
    }
}

/// Factory constructing a paired Tier-1 lock-free [`AudioTransferProducer`] and [`AudioTransferConsumer`].
pub struct AudioTransferRing;

impl AudioTransferRing {
    /// Allocates a pre-sized wait-free SPSC PCM ring + `mHostTime` anchor ring.
    pub fn channel(capacity_samples: usize) -> (AudioTransferProducer, AudioTransferConsumer) {
        let (pcm_tx, pcm_rx) = RingBuffer::<f32>::new(capacity_samples);
        let (anc_tx, anc_rx) = RingBuffer::<HostTimeAnchor>::new(ANCHOR_RING_CAPACITY);
        let stats = Arc::new(TransferStats::default());
        (
            AudioTransferProducer {
                pcm: pcm_tx,
                anchors: anc_tx,
                stats: Arc::clone(&stats),
                next_sample_index: 0,
            },
            AudioTransferConsumer {
                pcm: pcm_rx,
                anchors: anc_rx,
                stats,
                consumed_samples: 0,
                latest_anchor: None,
            },
        )
    }
}

/// Chronological audio onset snapshot returned by [`PreRollRing::snapshot_preroll`].
pub struct PreRollSnapshot {
    /// Chronological 16 kHz mono PCM samples wrapped in a zeroizing, redacted container.
    pub samples: SensitivePcm,
    /// Interpolated Mach `mHostTime` timestamp corresponding to `samples[0]`.
    pub start_host_time: u64,
    /// Sample rate of `samples` in Hz (`16_000`).
    pub sample_rate_hz: u32,
}

impl std::fmt::Debug for PreRollSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreRollSnapshot")
            .field("sample_count", &self.samples.len())
            .field("start_host_time", &self.start_host_time)
            .field("sample_rate_hz", &self.sample_rate_hz)
            .finish()
    }
}

/// Fixed 32 KiB heap-allocated PCM backing array implementing `Zeroize` so `Zeroizing`
/// wipes every slot on reset and `Drop` without ever reallocating or placing 32 KiB on the stack.
struct PreRollBacking(Box<[f32; PRE_ROLL_CAPACITY_SAMPLES]>);

impl Zeroize for PreRollBacking {
    fn zeroize(&mut self) {
        self.0.as_mut_slice().zeroize();
    }
}

/// Tier-2 worker-owned 500 ms rolling circular buffer at 16 kHz mono.
///
/// Backed by a fixed `Box<[f32; 8000]>` wrapped in `Zeroizing` (`32 KiB`, zero `Vec`
/// reallocation ghost copies) and explicitly zeroized on `reset()` and `Drop`.
pub struct PreRollRing {
    /// Circular PCM storage, wiped on reset and drop.
    samples: Zeroizing<PreRollBacking>,
    /// Slot the next sample is written to.
    write_pos: usize,
    /// Valid samples held (`0..=8000`).
    filled: usize,
    /// `mHostTime` just past the newest sample; `None` before the first push.
    latest_end_host_time: Option<u64>,
    /// Converts sample counts to host-time ticks.
    timebase: HostTimeBase,
}

impl std::fmt::Debug for PreRollRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreRollRing")
            .field("capacity", &PRE_ROLL_CAPACITY_SAMPLES)
            .field("filled", &self.filled)
            .field("write_pos", &self.write_pos)
            .field("latest_end_host_time", &self.latest_end_host_time)
            .finish()
    }
}

impl PreRollRing {
    /// Allocates a zeroed 500 ms (`8000` samples @ 16 kHz) pre-roll ring with system Mach timebase.
    pub fn new() -> Self {
        Self::with_timebase(HostTimeBase::system())
    }

    /// Allocates a zeroed 500 ms pre-roll ring with an explicit [`HostTimeBase`] (for deterministic tests).
    pub fn with_timebase(timebase: HostTimeBase) -> Self {
        // Heap-allocate via `vec![0.0; 8000]` -> `Box<[f32; 8000]>` without 32 KiB on the stack.
        let boxed_slice = vec![0.0_f32; PRE_ROLL_CAPACITY_SAMPLES].into_boxed_slice();
        let boxed_array: Box<[f32; PRE_ROLL_CAPACITY_SAMPLES]> = match boxed_slice.try_into() {
            Ok(arr) => arr,
            Err(_) => unreachable!("vec length is statically PRE_ROLL_CAPACITY_SAMPLES"),
        };

        Self {
            samples: Zeroizing::new(PreRollBacking(boxed_array)),
            write_pos: 0,
            filled: 0,
            latest_end_host_time: None,
            timebase,
        }
    }

    /// Returns the number of valid 16 kHz mono samples currently buffered (`0..=8000`).
    pub fn len(&self) -> usize {
        self.filled
    }

    /// Returns `true` when no samples are buffered.
    pub fn is_empty(&self) -> bool {
        self.filled == 0
    }

    /// Appends chronological 16 kHz mono samples stamped with the `mHostTime` of `samples[0]`.
    ///
    /// Overwrites the oldest samples once full. Fails with [`AudioError::NonFiniteSample`] on a
    /// NaN or infinite sample (nothing is written), or when the tick conversion fails.
    pub fn push_samples(&mut self, samples: &[f32], chunk_start_host_time: u64) -> AudioResult<()> {
        if samples.is_empty() {
            return Ok(());
        }
        if samples.iter().any(|s| !s.is_finite()) {
            return Err(AudioError::NonFiniteSample {
                context: "PreRollRing::push_samples",
            });
        }

        // If caller pushes more than 500 ms in one shot, keep only the newest 8000 samples.
        let (effective_slice, skipped) = if samples.len() > PRE_ROLL_CAPACITY_SAMPLES {
            let skip = samples.len() - PRE_ROLL_CAPACITY_SAMPLES;
            (&samples[skip..], skip as u64)
        } else {
            (samples, 0_u64)
        };

        let first_len = (PRE_ROLL_CAPACITY_SAMPLES - self.write_pos).min(effective_slice.len());
        self.samples.0[self.write_pos..self.write_pos + first_len]
            .copy_from_slice(&effective_slice[..first_len]);
        let rem = effective_slice.len() - first_len;
        if rem > 0 {
            self.samples.0[..rem].copy_from_slice(&effective_slice[first_len..]);
        }

        self.write_pos = (self.write_pos + effective_slice.len()) % PRE_ROLL_CAPACITY_SAMPLES;
        self.filled = (self.filled + effective_slice.len()).min(PRE_ROLL_CAPACITY_SAMPLES);

        let total_delta_ticks = self.timebase.samples_to_ticks(
            skipped.saturating_add(effective_slice.len() as u64),
            TARGET_SAMPLE_RATE_HZ,
        )?;
        self.latest_end_host_time = Some(chunk_start_host_time.saturating_add(total_delta_ticks));
        Ok(())
    }

    /// Returns up to `duration_ms` (`1..=500 ms`) of chronological pre-roll PCM samples
    /// plus the interpolated `mHostTime` of the first returned sample.
    ///
    /// Fails with [`AudioError::InvalidPreRollDuration`] outside `1..=500 ms`, or when the copy
    /// or tick conversion fails.
    pub fn snapshot_preroll(&self, duration_ms: u16) -> AudioResult<PreRollSnapshot> {
        if !(PRE_ROLL_MIN_MS..=PRE_ROLL_MAX_MS).contains(&duration_ms) {
            return Err(AudioError::InvalidPreRollDuration {
                requested_ms: duration_ms,
                min_ms: PRE_ROLL_MIN_MS,
                max_ms: PRE_ROLL_MAX_MS,
            });
        }

        let requested_samples = ((duration_ms as usize) * (TARGET_SAMPLE_RATE_HZ as usize)) / 1_000;
        let count = requested_samples.min(self.filled);

        let mut out = SensitivePcm::with_capacity(count);
        if count == 0 {
            return Ok(PreRollSnapshot {
                samples: out,
                start_host_time: self.latest_end_host_time.unwrap_or(0),
                sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
            });
        }

        let start_idx =
            (self.write_pos + PRE_ROLL_CAPACITY_SAMPLES - count) % PRE_ROLL_CAPACITY_SAMPLES;
        let first_len = (PRE_ROLL_CAPACITY_SAMPLES - start_idx).min(count);
        out.extend_from_slice(&self.samples.0[start_idx..start_idx + first_len])?;
        if first_len < count {
            out.extend_from_slice(&self.samples.0[..count - first_len])?;
        }

        let span_ticks = self
            .timebase
            .samples_to_ticks(count as u64, TARGET_SAMPLE_RATE_HZ)?;
        let start_host_time = self
            .latest_end_host_time
            .unwrap_or(0)
            .saturating_sub(span_ticks);

        Ok(PreRollSnapshot {
            samples: out,
            start_host_time,
            sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
        })
    }

    /// Explicitly zeroizes all 8000 PCM slots and resets ring cursors and timestamp state.
    pub fn reset(&mut self) {
        self.samples.zeroize();
        self.write_pos = 0;
        self.filled = 0;
        self.latest_end_host_time = None;
    }

    /// Exposes the raw ring storage for internal memory-zeroization tests only.
    #[cfg(test)]
    pub(crate) fn raw_backing_for_test(&self) -> &[f32; PRE_ROLL_CAPACITY_SAMPLES] {
        &self.samples.0
    }
}

impl Default for PreRollRing {
    fn default() -> Self {
        Self::new()
    }
}

impl ZeroizeOnDrop for PreRollRing {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_with_wraps_the_ring_in_order_and_counts_overflow() {
        let (mut tx, mut rx) = AudioTransferRing::channel(16);
        assert_eq!(tx.push_with(12, 1_000, |_| 9.0), 12);
        let mut drained = [0.0_f32; 8];
        assert_eq!(rx.pop_chunk(&mut drained).0, 8);

        assert_eq!(tx.push_with(14, 2_000, |i| i as f32), 12);
        assert_eq!(tx.stats().dropped_samples(), 2);

        let mut out = [0.0_f32; 16];
        let (read, anchor) = rx.pop_chunk(&mut out);
        assert_eq!(read, 16);
        let wrapped: Vec<f32> = (0..12).map(|i| i as f32).collect();
        assert_eq!(&out[..4], &[9.0; 4]);
        assert_eq!(&out[4..16], wrapped.as_slice());
        assert_eq!(
            anchor,
            Some(HostTimeAnchor {
                sample_index: 12,
                host_time: 2_000,
            })
        );
    }

    #[test]
    fn transfer_ring_preserves_samples_anchors_and_tracks_overruns_lock_free() {
        let (mut tx, mut rx) = AudioTransferRing::channel(16);
        let stats = tx.stats();

        let pushed1 = tx.push_chunk(&[1.0, 2.0, 3.0, 4.0], 1_000);
        assert_eq!(pushed1, 4);
        assert_eq!(stats.pushed_samples(), 4);
        assert_eq!(stats.dropped_samples(), 0);

        let big = [0.5_f32; 20];
        let pushed2 = tx.push_chunk(&big, 2_000);
        assert_eq!(pushed2, 12);
        assert_eq!(stats.dropped_samples(), 8);

        let mut out = [0.0_f32; 16];
        let (read, anchor) = rx.pop_chunk(&mut out);
        assert_eq!(read, 16);
        assert_eq!(&out[..4], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(anchor.map(|a| a.host_time), Some(2_000));
        assert!(!rx.is_abandoned());

        drop(tx);
        assert!(rx.is_abandoned());
    }

    #[test]
    fn preroll_ring_wraparound_preserves_chronological_order_and_host_time_continuity()
    -> AudioResult<()> {
        let tb = HostTimeBase::NANOS_1TO1;
        let mut ring = PreRollRing::with_timebase(tb);

        // 12,000 samples into the 8,000-sample ring forces a full wrap-around.
        let base_host_time: u64 = 10_000_000_000;
        let chunk_samples = 200_usize;
        let chunk_ns = tb.samples_to_ticks(chunk_samples as u64, TARGET_SAMPLE_RATE_HZ)?;

        for chunk_idx in 0..60_u64 {
            let start_val = (chunk_idx * chunk_samples as u64) as usize;
            let chunk: Vec<f32> = (0..chunk_samples).map(|i| (start_val + i) as f32).collect();
            ring.push_samples(&chunk, base_host_time + chunk_idx * chunk_ns)?;
        }

        assert_eq!(ring.len(), PRE_ROLL_CAPACITY_SAMPLES);

        let snap = ring.snapshot_preroll(400)?;
        assert_eq!(snap.sample_rate_hz, TARGET_SAMPLE_RATE_HZ);
        assert_eq!(snap.samples.len(), 6_400);
        for (i, &val) in snap.samples.expose().iter().enumerate() {
            assert_eq!(val, (5_600 + i) as f32);
        }

        let expected_start = base_host_time + tb.samples_to_ticks(5_600, TARGET_SAMPLE_RATE_HZ)?;
        assert_eq!(snap.start_host_time, expected_start);

        let full = ring.snapshot_preroll(500)?;
        assert_eq!(full.samples.len(), 8_000);
        assert_eq!(full.samples.expose()[0], 4_000.0);
        assert_eq!(full.samples.expose()[7_999], 11_999.0);
        let expected_full_start =
            base_host_time + tb.samples_to_ticks(4_000, TARGET_SAMPLE_RATE_HZ)?;
        assert_eq!(full.start_host_time, expected_full_start);
        Ok(())
    }

    #[test]
    fn preroll_ring_apple_silicon_24mhz_timebase_interpolation_is_exact() -> AudioResult<()> {
        let tb = HostTimeBase::APPLE_SILICON_24MHZ;
        let mut ring = PreRollRing::with_timebase(tb);
        let chunk = vec![0.25_f32; 8_000];
        ring.push_samples(&chunk, 100_000_000)?;
        let snap = ring.snapshot_preroll(500)?;
        assert_eq!(snap.start_host_time, 100_000_000);
        // 250 ms at 24 MHz is 6,000,000 ticks.
        let half = ring.snapshot_preroll(250)?;
        assert_eq!(half.start_host_time, 106_000_000);
        Ok(())
    }

    #[test]
    fn preroll_ring_reset_zeroizes_entire_32kib_backing_array() -> AudioResult<()> {
        let mut ring = PreRollRing::with_timebase(HostTimeBase::NANOS_1TO1);
        let data = vec![0.42_f32; PRE_ROLL_CAPACITY_SAMPLES];
        ring.push_samples(&data, 5_000)?;
        assert!(ring.raw_backing_for_test().iter().all(|&s| s == 0.42));

        ring.reset();
        assert!(ring.is_empty());
        assert!(
            ring.raw_backing_for_test()
                .iter()
                .all(|&s| s.to_bits() == 0),
            "every slot in PreRollRing must be bit-zeroized on reset"
        );
        Ok(())
    }

    #[test]
    fn preroll_ring_implements_zeroize_on_drop_and_wipes_on_drop() {
        fn assert_zeroize_on_drop<T: ZeroizeOnDrop>() {}
        assert_zeroize_on_drop::<PreRollRing>();

        let wiped = Arc::new(AtomicU64::new(0));
        /// Zeroize probe that counts how often its backing ends fully wiped.
        struct DropProbe {
            /// Storage the probe wipes.
            backing: PreRollBacking,
            /// Wipes that left every slot zero.
            wiped: Arc<AtomicU64>,
        }
        impl Zeroize for DropProbe {
            fn zeroize(&mut self) {
                self.backing.zeroize();
                let non_zero = self.backing.0.iter().filter(|s| s.to_bits() != 0).count() as u64;
                if non_zero == 0 {
                    self.wiped.fetch_add(1, Ordering::SeqCst);
                }
            }
        }

        {
            let boxed_slice = vec![0.77_f32; PRE_ROLL_CAPACITY_SAMPLES].into_boxed_slice();
            let arr: Box<[f32; PRE_ROLL_CAPACITY_SAMPLES]> = match boxed_slice.try_into() {
                Ok(a) => a,
                Err(_) => unreachable!("fixed length"),
            };
            let _guarded = Zeroizing::new(DropProbe {
                backing: PreRollBacking(arr),
                wiped: Arc::clone(&wiped),
            });
        }
        assert_eq!(wiped.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn preroll_ring_rejects_invalid_durations_and_non_finite_samples() {
        let mut ring = PreRollRing::with_timebase(HostTimeBase::NANOS_1TO1);
        assert!(matches!(
            ring.snapshot_preroll(0),
            Err(AudioError::InvalidPreRollDuration {
                requested_ms: 0,
                ..
            })
        ));
        assert!(matches!(
            ring.snapshot_preroll(501),
            Err(AudioError::InvalidPreRollDuration {
                requested_ms: 501,
                ..
            })
        ));
        assert!(matches!(
            ring.push_samples(&[0.0, f32::INFINITY], 100),
            Err(AudioError::NonFiniteSample { .. })
        ));
    }
}
