//! Zero-copy 256 KiB dual-channel `mmap(MAP_SHARED | MAP_ANON)` SPSC PCM ring
//! shared once over `xpc_shmem_create` -> `xpc_shmem_map` between `owo-ui` and `owo-core.xpc`.
//!
//! Layout guarantees:
//! - Strictly allocated via `mmap(..., PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0)`
//!   (never `malloc()`, per `MacOSX.sdk/usr/include/xpc/xpc.h:1093`).
//! - Holds two independent 2-second 16 kHz mono `f32` rings (`Ch0: Me` + `Ch1: Others`,
//!   `2 × 32,000 × 4 B = 256,000 B`) plus cache-line-aligned atomic head/tail indices and
//!   `mHostTime` anchor metadata inside a single page-aligned `>= 256 KiB` mapping.
//! - Volatile-zeroizes the entire shared mapping before `munmap` on session stop or `Drop`.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use owo_audio::{HostTimeAnchor, HostTimeBase, TARGET_SAMPLE_RATE_HZ, TransportType};
use owo_meeting::{AudioTapSource, MeetingError, MeetingResult, MicAudioSource};

use crate::error::{XpcCoreError, XpcCoreResult};
use crate::xpc_ffi::XpcShmemHandle;

/// Default per-channel sample capacity: `2 seconds @ 16 kHz` = `32,000` `f32` samples (`128,000` B).
/// Both channels together hold `64,000` `f32` samples (`256,000` B) inside a page-aligned `>= 256 KiB` mapping.
pub const DUAL_SHMEM_CHANNEL_SAMPLES: usize = 32_000;

/// Minimum total page-aligned size of the dual-channel shared-memory region (`256 KiB`).
pub const DUAL_SHMEM_MIN_BYTES: usize = 256 * 1024;

/// Number of `mHostTime` anchor ring slots per channel.
const ANCHOR_SLOTS: usize = 32;

/// Magic header (`"OWO2"`).
const DUAL_SHMEM_MAGIC: u32 = 0x4F57_4F32;

/// Layout schema version.
const DUAL_SHMEM_VERSION: u32 = 1;

/// Logical audio channel within [`DualChannelShmemRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShmemChannel {
    /// Local microphone stream (`Me`).
    Ch0Me = 0,
    /// System/application Core Audio Process Tap stream (`Others`).
    Ch1Others = 1,
}

#[repr(C)]
struct AnchorSlot {
    sample_index: AtomicU64,
    host_time: AtomicU64,
}

impl AnchorSlot {
    const fn zeroed() -> Self {
        Self {
            sample_index: AtomicU64::new(0),
            host_time: AtomicU64::new(0),
        }
    }
}

#[repr(C, align(64))]
struct ChannelHeader {
    sample_rate_hz: u32,
    _pad: u32,
    capacity_samples: usize,
    write_pos: AtomicUsize,
    read_pos: AtomicUsize,
    anchor_write_pos: AtomicUsize,
    anchor_read_pos: AtomicUsize,
    dropped_samples: AtomicU64,
    anchors: [AnchorSlot; ANCHOR_SLOTS],
}

impl ChannelHeader {
    fn new(sample_rate_hz: u32, capacity_samples: usize) -> Self {
        Self {
            sample_rate_hz,
            _pad: 0,
            capacity_samples,
            write_pos: AtomicUsize::new(0),
            read_pos: AtomicUsize::new(0),
            anchor_write_pos: AtomicUsize::new(0),
            anchor_read_pos: AtomicUsize::new(0),
            dropped_samples: AtomicU64::new(0),
            anchors: [const { AnchorSlot::zeroed() }; ANCHOR_SLOTS],
        }
    }
}

#[repr(C, align(64))]
struct DualRingHeader {
    magic: u32,
    version: u32,
    total_mapped_bytes: usize,
    channel_capacity_samples: usize,
    ch0_offset_bytes: usize,
    ch1_offset_bytes: usize,
    channels: [ChannelHeader; 2],
}

/// Page-aligned anonymous `mmap(MAP_SHARED | MAP_ANON)` dual-channel (`Ch0: Me` + `Ch1: Others`)
/// SPSC PCM ring designed for zero-copy `xpc_shmem_create` -> `xpc_shmem_map` transport.
pub struct DualChannelShmemRing {
    base_ptr: NonNull<u8>,
    mapped_len: usize,
    channel_capacity_samples: usize,
    ch0_offset_bytes: usize,
    ch1_offset_bytes: usize,
    timebase: HostTimeBase,
    latest_anchors: [Option<HostTimeAnchor>; 2],
    zeroize_on_drop: bool,
    closed: bool,
}

// SAFETY: Cross-thread/cross-process access to the mapped shared memory uses strictly
// Acquire/Release SPSC atomics in `ChannelHeader`; teardown calls `munmap` once in `Drop`.
unsafe impl Send for DualChannelShmemRing {}

impl DualChannelShmemRing {
    /// Allocates a new default dual-channel 16 kHz ring (`2 × 32,000 f32`, page-aligned `>= 256 KiB`)
    /// backed strictly by `mmap(MAP_SHARED | MAP_ANON)`.
    pub fn allocate_default() -> XpcCoreResult<Self> {
        Self::allocate(
            DUAL_SHMEM_CHANNEL_SAMPLES,
            TARGET_SAMPLE_RATE_HZ,
            TARGET_SAMPLE_RATE_HZ,
        )
    }

    /// Allocates a dual-channel `mmap(MAP_SHARED | MAP_ANON)` ring with explicit per-channel rates.
    pub fn allocate(
        channel_capacity_samples: usize,
        ch0_sample_rate_hz: u32,
        ch1_sample_rate_hz: u32,
    ) -> XpcCoreResult<Self> {
        if channel_capacity_samples == 0 || channel_capacity_samples > 480_000 {
            return Err(XpcCoreError::InvalidArgument {
                field: "channel_capacity_samples",
                reason: format!("must be in 1..=480000, got {channel_capacity_samples}"),
            });
        }
        if ch0_sample_rate_hz == 0 || ch1_sample_rate_hz == 0 {
            return Err(XpcCoreError::InvalidArgument {
                field: "sample_rate_hz",
                reason: "channel sample rates must be non-zero".to_owned(),
            });
        }

        let page_size = system_page_size();
        let header_bytes = size_of::<DualRingHeader>()
            .checked_next_multiple_of(64)
            .ok_or(XpcCoreError::ArithmeticOverflow {
                context: "dual shmem header alignment",
            })?;
        let single_ch_bytes = channel_capacity_samples
            .checked_mul(size_of::<f32>())
            .ok_or(XpcCoreError::ArithmeticOverflow {
                context: "dual shmem channel byte size",
            })?;
        let ch0_offset_bytes = header_bytes;
        let ch1_offset_bytes = ch0_offset_bytes
            .checked_add(single_ch_bytes)
            .and_then(|v| v.checked_next_multiple_of(64))
            .ok_or(XpcCoreError::ArithmeticOverflow {
                context: "dual shmem ch1 offset",
            })?;
        let total_unaligned = ch1_offset_bytes
            .checked_add(single_ch_bytes)
            .ok_or(XpcCoreError::ArithmeticOverflow {
                context: "dual shmem total byte size",
            })?
            .max(DUAL_SHMEM_MIN_BYTES);
        let mapped_len = total_unaligned.checked_next_multiple_of(page_size).ok_or(
            XpcCoreError::ArithmeticOverflow {
                context: "dual shmem page alignment",
            },
        )?;

        // SAFETY: Anonymous shared-memory `mmap` per `xpc/xpc.h` (`MAP_SHARED | MAP_ANON`);
        // return pointer is checked against `MAP_FAILED` and null before any dereference.
        let raw_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mapped_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if raw_ptr == libc::MAP_FAILED {
            return Err(XpcCoreError::SharedMemory {
                operation: "mmap(MAP_SHARED|MAP_ANON)",
                detail: std::io::Error::last_os_error().to_string(),
            });
        }
        let base_ptr =
            NonNull::new(raw_ptr.cast::<u8>()).ok_or_else(|| XpcCoreError::SharedMemory {
                operation: "mmap",
                detail: "mmap returned null pointer".to_owned(),
            })?;

        // SAFETY: `base_ptr` is page-aligned (`>= 4096 >= align_of::<DualRingHeader>()`) and
        // `mapped_len >= ch1_offset_bytes + single_ch_bytes >= size_of::<DualRingHeader>()`.
        unsafe {
            let header_ptr = base_ptr.as_ptr().cast::<DualRingHeader>();
            header_ptr.write(DualRingHeader {
                magic: DUAL_SHMEM_MAGIC,
                version: DUAL_SHMEM_VERSION,
                total_mapped_bytes: mapped_len,
                channel_capacity_samples,
                ch0_offset_bytes,
                ch1_offset_bytes,
                channels: [
                    ChannelHeader::new(ch0_sample_rate_hz, channel_capacity_samples),
                    ChannelHeader::new(ch1_sample_rate_hz, channel_capacity_samples),
                ],
            });
        }

        Ok(Self {
            base_ptr,
            mapped_len,
            channel_capacity_samples,
            ch0_offset_bytes,
            ch1_offset_bytes,
            timebase: HostTimeBase::system(),
            latest_anchors: [None, None],
            zeroize_on_drop: true,
            closed: false,
        })
    }

    /// Creates a real macOS `libxpc` `xpc_shmem_t` object referencing this `mmap` region.
    pub fn create_xpc_shmem(&self) -> XpcCoreResult<XpcShmemHandle> {
        let (ptr, len) = self.as_xpc_shmem_region();
        // SAFETY: `ptr` and `len` originate from our live `mmap(MAP_SHARED | MAP_ANON)` mapping.
        unsafe { XpcShmemHandle::create_from_mmap(ptr, len) }
    }

    /// Maps a received `xpc_shmem_t` handle into this process via `xpc_shmem_map` and validates
    /// its magic, schema version, and byte bounds fail-closed.
    pub fn map_from_xpc_shmem(shmem: &XpcShmemHandle) -> XpcCoreResult<Self> {
        let (ptr, mapped_len) = shmem.map_into_current_process()?;
        // SAFETY: `xpc_shmem_map` returned a valid non-null mapping of `mapped_len` bytes that
        // must be released via `munmap(ptr, mapped_len)`.
        unsafe { Self::from_mapped_region(ptr, mapped_len, false) }
    }

    /// Attaches to an already-mapped shared-memory region (from `xpc_shmem_map`), validating
    /// all header invariants before reading or writing any sample slot.
    ///
    /// # Safety
    /// `base_ptr` must be a valid writable page-aligned mapping of at least `mapped_len` bytes
    /// that can be unmapped via `munmap(base_ptr, mapped_len)` when dropped.
    pub unsafe fn from_mapped_region(
        base_ptr: NonNull<u8>,
        mapped_len: usize,
        zeroize_on_drop: bool,
    ) -> XpcCoreResult<Self> {
        if mapped_len < size_of::<DualRingHeader>() {
            // SAFETY: Caller guaranteed `base_ptr` / `mapped_len` is a valid mapping to unmap.
            unsafe {
                let _ = libc::munmap(base_ptr.as_ptr().cast::<c_void>(), mapped_len);
            }
            return Err(XpcCoreError::SharedMemory {
                operation: "validate_mapped_region",
                detail: format!(
                    "mapped length {mapped_len} smaller than header ({})",
                    size_of::<DualRingHeader>()
                ),
            });
        }

        // SAFETY: `mapped_len >= size_of::<DualRingHeader>()` and page-aligned.
        let header = unsafe { &*(base_ptr.as_ptr().cast::<DualRingHeader>()) };
        let cap = header.channel_capacity_samples;
        let f32_align = std::mem::align_of::<f32>();
        let valid = if let Some(single_bytes) = cap.checked_mul(size_of::<f32>())
            && let Some(ch0_end) = header.ch0_offset_bytes.checked_add(single_bytes)
            && let Some(ch1_end) = header.ch1_offset_bytes.checked_add(single_bytes)
        {
            header.magic == DUAL_SHMEM_MAGIC
                && header.version == DUAL_SHMEM_VERSION
                && cap > 0
                && cap <= 480_000
                && header.ch0_offset_bytes >= size_of::<DualRingHeader>()
                && header.ch0_offset_bytes.is_multiple_of(f32_align)
                && header.ch1_offset_bytes >= ch0_end
                && header.ch1_offset_bytes.is_multiple_of(f32_align)
                && ch1_end <= mapped_len
                && header.channels[0].sample_rate_hz > 0
                && header.channels[1].sample_rate_hz > 0
        } else {
            false
        };

        if !valid {
            // SAFETY: Caller guaranteed `base_ptr` / `mapped_len` is a valid mapping to unmap.
            unsafe {
                let _ = libc::munmap(base_ptr.as_ptr().cast::<c_void>(), mapped_len);
            }
            return Err(XpcCoreError::SharedMemory {
                operation: "validate_mapped_region",
                detail: "invalid dual-channel shmem header magic, version, or bounds".to_owned(),
            });
        }

        Ok(Self {
            base_ptr,
            mapped_len,
            channel_capacity_samples: cap,
            ch0_offset_bytes: header.ch0_offset_bytes,
            ch1_offset_bytes: header.ch1_offset_bytes,
            timebase: HostTimeBase::system(),
            latest_anchors: [None, None],
            zeroize_on_drop,
            closed: false,
        })
    }

    /// Raw page-aligned base pointer and byte length suitable for `xpc_shmem_create`.
    #[must_use]
    pub fn as_xpc_shmem_region(&self) -> (*mut c_void, usize) {
        (self.base_ptr.as_ptr().cast::<c_void>(), self.mapped_len)
    }

    /// Total mapped byte length (always page-aligned and `>= 256 KiB`).
    #[must_use]
    pub fn mapped_len(&self) -> usize {
        self.mapped_len
    }

    /// Per-channel capacity in `f32` PCM samples.
    #[must_use]
    pub fn channel_capacity_samples(&self) -> usize {
        self.channel_capacity_samples
    }

    /// Configured sample rate in Hz for `channel`.
    #[must_use]
    pub fn sample_rate_hz(&self, channel: ShmemChannel) -> u32 {
        self.header().channels[channel as usize].sample_rate_hz
    }

    /// Total samples dropped on `channel` due to consumer backpressure.
    #[must_use]
    pub fn dropped_samples(&self, channel: ShmemChannel) -> u64 {
        self.header().channels[channel as usize]
            .dropped_samples
            .load(Ordering::Relaxed)
    }

    /// Wait-free SPSC producer write of mono `f32` PCM samples and their `mHostTime` anchor.
    pub fn push_samples(&self, channel: ShmemChannel, samples: &[f32], host_time: u64) -> usize {
        if samples.is_empty() || self.closed {
            return 0;
        }
        let ch = &self.header().channels[channel as usize];
        let cap = self.channel_capacity_samples;
        let write_pos = ch.write_pos.load(Ordering::Relaxed);
        let read_pos = ch.read_pos.load(Ordering::Acquire);
        let used = write_pos.wrapping_sub(read_pos);
        let free = cap.saturating_sub(used);
        let to_write = free.min(samples.len());
        let dropped = samples.len() - to_write;
        if dropped > 0 {
            ch.dropped_samples
                .fetch_add(dropped as u64, Ordering::Relaxed);
        }
        if to_write == 0 {
            return 0;
        }

        let payload = self.channel_payload_ptr(channel);
        for (i, &sample) in samples[..to_write].iter().enumerate() {
            let slot = write_pos.wrapping_add(i) % cap;
            // SAFETY: `slot < self.channel_capacity_samples` and SPSC producer exclusively owns
            // `[write_pos, write_pos + to_write)` until `write_pos` is released below.
            unsafe {
                payload.add(slot).write(sample);
            }
        }

        let aw = ch.anchor_write_pos.load(Ordering::Relaxed);
        let ar = ch.anchor_read_pos.load(Ordering::Acquire);
        if aw.wrapping_sub(ar) < ANCHOR_SLOTS {
            let anchor = &ch.anchors[aw % ANCHOR_SLOTS];
            anchor
                .sample_index
                .store(write_pos as u64, Ordering::Relaxed);
            anchor.host_time.store(host_time, Ordering::Relaxed);
            ch.anchor_write_pos
                .store(aw.wrapping_add(1), Ordering::Release);
        }

        ch.write_pos
            .store(write_pos.wrapping_add(to_write), Ordering::Release);
        to_write
    }

    /// Wait-free SPSC consumer read draining up to `dst.len()` mono `f32` samples and returning
    /// `(samples_read, start_host_time)`.
    pub fn pop_samples(
        &mut self,
        channel: ShmemChannel,
        dst: &mut [f32],
    ) -> XpcCoreResult<Option<(usize, u64)>> {
        if dst.is_empty() || self.closed {
            return Ok(None);
        }
        let header = self.header();
        if header.magic != DUAL_SHMEM_MAGIC || header.version != DUAL_SHMEM_VERSION {
            return Err(XpcCoreError::SharedMemory {
                operation: "pop_samples",
                detail: "corrupted dual-channel shmem header".to_owned(),
            });
        }

        let ch_idx = channel as usize;
        let ch = &header.channels[ch_idx];
        // Use immutable validated capacity to prevent TOCTOU divide-by-zero from peer mutation.
        let cap = self.channel_capacity_samples;
        let sample_rate_hz = ch.sample_rate_hz;
        let read_pos = ch.read_pos.load(Ordering::Relaxed);
        let write_pos = ch.write_pos.load(Ordering::Acquire);
        let available = write_pos.wrapping_sub(read_pos).min(cap);
        let to_read = available.min(dst.len());
        if to_read == 0 {
            return Ok(None);
        }

        let payload = self.channel_payload_ptr(channel);
        for (i, out_slot) in dst[..to_read].iter_mut().enumerate() {
            let slot = read_pos.wrapping_add(i) % cap;
            // SAFETY: `slot < self.channel_capacity_samples` and producer released these samples.
            *out_slot = unsafe { payload.add(slot).read() };
        }

        let chunk_end = read_pos.wrapping_add(to_read);
        let mut ar = ch.anchor_read_pos.load(Ordering::Relaxed);
        let aw = ch.anchor_write_pos.load(Ordering::Acquire);
        let mut latest_anchor = self.latest_anchors[ch_idx];
        while ar != aw {
            let slot = &ch.anchors[ar % ANCHOR_SLOTS];
            let sample_index = slot.sample_index.load(Ordering::Relaxed);
            if sample_index < (chunk_end as u64) {
                latest_anchor = Some(HostTimeAnchor {
                    sample_index,
                    host_time: slot.host_time.load(Ordering::Relaxed),
                });
                ar = ar.wrapping_add(1);
            } else {
                break;
            }
        }
        ch.anchor_read_pos.store(ar, Ordering::Release);
        ch.read_pos.store(chunk_end, Ordering::Release);
        self.latest_anchors[ch_idx] = latest_anchor;

        let start_ht = interpolate_host_time(
            read_pos as u64,
            latest_anchor,
            sample_rate_hz,
            self.timebase,
        )?;
        Ok(Some((to_read, start_ht)))
    }

    /// Volatile-zeroizes both PCM sample payloads immediately (safe to call on session stop).
    pub fn zeroize_payloads(&self) {
        if self.closed {
            return;
        }
        for channel in [ShmemChannel::Ch0Me, ShmemChannel::Ch1Others] {
            let payload = self.channel_payload_ptr(channel);
            for i in 0..self.channel_capacity_samples {
                // SAFETY: `i < self.channel_capacity_samples` within our valid `mmap` region.
                unsafe {
                    std::ptr::write_volatile(payload.add(i), 0.0_f32);
                }
            }
        }
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
    }

    /// Returns a slice of raw PCM payload bytes for inspection in zeroization tests.
    #[must_use]
    pub fn payload_all_zero(&self) -> bool {
        if self.closed {
            return true;
        }
        for channel in [ShmemChannel::Ch0Me, ShmemChannel::Ch1Others] {
            let payload = self.channel_payload_ptr(channel);
            for i in 0..self.channel_capacity_samples {
                // SAFETY: `i < self.channel_capacity_samples` within our valid `mmap` region.
                let val = unsafe { std::ptr::read_volatile(payload.add(i)) };
                if val.to_bits() != 0 {
                    return false;
                }
            }
        }
        true
    }

    fn header(&self) -> &DualRingHeader {
        // SAFETY: `base_ptr` is page-aligned and validated to hold `DualRingHeader` for lifetime.
        unsafe { &*(self.base_ptr.as_ptr().cast::<DualRingHeader>()) }
    }

    fn channel_payload_ptr(&self, channel: ShmemChannel) -> *mut f32 {
        let offset = match channel {
            ShmemChannel::Ch0Me => self.ch0_offset_bytes,
            ShmemChannel::Ch1Others => self.ch1_offset_bytes,
        };
        // SAFETY: `offset + channel_capacity_samples * size_of::<f32>() <= self.mapped_len`
        // and `offset` is 64-byte aligned (`>= align_of::<f32>()`).
        unsafe { self.base_ptr.as_ptr().add(offset).cast::<f32>() }
    }
}

impl Drop for DualChannelShmemRing {
    fn drop(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        if self.zeroize_on_drop {
            for i in 0..self.mapped_len {
                // SAFETY: `i < self.mapped_len` within writable owned `mmap` region.
                unsafe {
                    std::ptr::write_volatile(self.base_ptr.as_ptr().add(i), 0);
                }
            }
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
        }
        // SAFETY: `base_ptr` and `mapped_len` were returned by `mmap` or `xpc_shmem_map`.
        unsafe {
            let _ = libc::munmap(self.base_ptr.as_ptr().cast::<c_void>(), self.mapped_len);
        }
    }
}

/// Adapter exposing `Ch0 (Me)` of a mapped [`DualChannelShmemRing`] as an `owo-meeting` [`MicAudioSource`].
pub struct ShmemMicConsumer {
    ring: DualChannelShmemRing,
}

impl ShmemMicConsumer {
    /// Wraps a mapped [`DualChannelShmemRing`] to drain `Ch0 (Me)`.
    #[must_use]
    pub fn new(ring: DualChannelShmemRing) -> Self {
        Self { ring }
    }
}

impl MicAudioSource for ShmemMicConsumer {
    fn sample_rate_hz(&self) -> u32 {
        self.ring.sample_rate_hz(ShmemChannel::Ch0Me)
    }

    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>> {
        self.ring
            .pop_samples(ShmemChannel::Ch0Me, dst)
            .map_err(|err| MeetingError::SharedMemory {
                operation: "ShmemMicConsumer::drain_chunk",
                detail: err.to_string(),
            })
    }

    fn dropped_samples(&self) -> u64 {
        self.ring.dropped_samples(ShmemChannel::Ch0Me)
    }

    fn stop(&mut self) -> MeetingResult<()> {
        self.ring.zeroize_payloads();
        Ok(())
    }
}

/// Adapter exposing `Ch1 (Others)` of a mapped [`DualChannelShmemRing`] as an `owo-meeting` [`AudioTapSource`].
pub struct ShmemTapConsumer {
    ring: DualChannelShmemRing,
    running_output: Arc<AtomicBool>,
    output_transport: TransportType,
}

impl ShmemTapConsumer {
    /// Wraps a mapped [`DualChannelShmemRing`] to drain `Ch1 (Others)`.
    #[must_use]
    pub fn new(
        ring: DualChannelShmemRing,
        running_output: Arc<AtomicBool>,
        output_transport: TransportType,
    ) -> Self {
        Self {
            ring,
            running_output,
            output_transport,
        }
    }
}

impl AudioTapSource for ShmemTapConsumer {
    fn sample_rate_hz(&self) -> u32 {
        self.ring.sample_rate_hz(ShmemChannel::Ch1Others)
    }

    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>> {
        self.ring
            .pop_samples(ShmemChannel::Ch1Others, dst)
            .map_err(|err| MeetingError::SharedMemory {
                operation: "ShmemTapConsumer::drain_chunk",
                detail: err.to_string(),
            })
    }

    fn any_tapped_process_running_output(&self) -> MeetingResult<bool> {
        Ok(self.running_output.load(Ordering::Acquire))
    }

    fn active_output_transport(&self) -> MeetingResult<TransportType> {
        Ok(self.output_transport)
    }

    fn dropped_samples(&self) -> u64 {
        self.ring.dropped_samples(ShmemChannel::Ch1Others)
    }

    fn stop(&mut self) -> MeetingResult<()> {
        self.ring.zeroize_payloads();
        Ok(())
    }
}

fn system_page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a pure read-only POSIX query.
    let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if raw > 0 { raw as usize } else { 16_384 }
}

fn interpolate_host_time(
    sample_index: u64,
    anchor: Option<HostTimeAnchor>,
    sample_rate_hz: u32,
    timebase: HostTimeBase,
) -> XpcCoreResult<u64> {
    let Some(anchor) = anchor else {
        return Ok(0);
    };
    if sample_index >= anchor.sample_index {
        let delta = sample_index - anchor.sample_index;
        let ticks = timebase.samples_to_ticks(delta, sample_rate_hz)?;
        Ok(anchor.host_time.saturating_add(ticks))
    } else {
        let delta = anchor.sample_index - sample_index;
        let ticks = timebase.samples_to_ticks(delta, sample_rate_hz)?;
        Ok(anchor.host_time.saturating_sub(ticks))
    }
}
