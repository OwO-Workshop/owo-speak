//! Native macOS Core Audio Process Tap (`Ch1: Others`), tap-only private Aggregate Device,
//! raw HAL IOProc -> `rtrb` SPSC ring, deterministic reverse-order teardown, narrow
//! [`AudioTapSource`] / [`MicAudioSource`] trait seams, and page-aligned `mmap` SPSC
//! shared-memory ring ([`ShmemAudioRing`]) for zero-copy `owo-ui` -> `owo-core.xpc` handoff.
//!
//! Security & Apple Silicon invariants:
//! - Requires ONLY `kTCCServiceAudioCapture` (`NSAudioCaptureUsageDescription`) for `Ch1`
//!   and `kTCCServiceMicrophone` (`NSMicrophoneUsageDescription`) for `Ch0`. Never uses
//!   Screen Recording (`kTCCServiceScreenCapture`), ScreenCaptureKit, or virtual drivers.
//! - Tap-only private Aggregate Device (`private = 1`, `stacked = 0`, `tapautostart = 0`,
//!   sub-tap `drift = 1` + `kAudioAggregateDriftCompensationHighQuality`) NEVER contains
//!   `kAudioAggregateDeviceSubDeviceListKey` — `Ch0` (mic) and `Ch1` (tap) stay strictly
//!   independent streams synchronized by Apple Silicon `AudioTimeStamp::mHostTime`.

use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use objc2::rc::Retained;
use objc2::{AnyThread, sel};
use objc2_core_audio::{
    AudioDeviceCreateIOProcID, AudioDeviceDestroyIOProcID, AudioDeviceIOProcID, AudioDeviceStart,
    AudioDeviceStop, AudioGetCurrentHostTime, AudioHardwareCreateAggregateDevice,
    AudioHardwareCreateProcessTap, AudioHardwareDestroyAggregateDevice,
    AudioHardwareDestroyProcessTap, AudioObjectGetPropertyData, AudioObjectGetPropertyDataSize,
    AudioObjectID, AudioObjectPropertyAddress, CATapDescription, CATapMuteBehavior,
    kAudioAggregateDeviceIsPrivateKey, kAudioAggregateDeviceIsStackedKey,
    kAudioAggregateDeviceNameKey, kAudioAggregateDeviceTapAutoStartKey,
    kAudioAggregateDeviceTapListKey, kAudioAggregateDeviceUIDKey,
    kAudioAggregateDriftCompensationHighQuality, kAudioDevicePropertyTransportType,
    kAudioHardwarePropertyDefaultOutputDevice, kAudioHardwarePropertyProcessObjectList,
    kAudioHardwarePropertyTranslatePIDToProcessObject, kAudioObjectPropertyElementMain,
    kAudioObjectPropertyScopeGlobal, kAudioObjectSystemObject, kAudioObjectUnknown,
    kAudioProcessPropertyBundleID, kAudioProcessPropertyIsRunningOutput,
    kAudioSubTapDriftCompensationKey, kAudioSubTapDriftCompensationQualityKey, kAudioSubTapUIDKey,
    kAudioTapPropertyFormat, kAudioTapPropertyUID,
};
use objc2_core_audio_types::{AudioBufferList, AudioStreamBasicDescription, AudioTimeStamp};
use objc2_core_foundation::{CFArray, CFDictionary, CFNumber, CFRetained, CFString, CFType};
use objc2_foundation::{NSArray, NSNumber, NSObjectProtocol, NSString, NSUUID};
use owo_audio::{
    AudioTransferConsumer, AudioTransferProducer, AudioTransferRing,
    DEFAULT_TRANSFER_RING_CAPACITY, TransportType, extract_host_time,
};
use zeroize::Zeroizing;

use crate::config::TapMode;
use crate::error::{MeetingError, MeetingResult};

/// CoreAudio `kAudioHardwareNoError` status (`0`).
const AUDIO_NO_ERROR: i32 = 0;

/// CoreFoundation UTF-8 string encoding (`kCFStringEncodingUTF8`).
const CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

/// Maximum `AudioBuffer` slices inspected inside a single HAL IOProc callback.
const MAX_IO_BUFFERS: usize = 16;

/// Default page-aligned shared-memory ring sample capacity (`2 s` @ `16 kHz` = `32,000` `f32` = 128 KiB).
pub const DEFAULT_SHMEM_RING_SAMPLES: usize = 32_000;

/// Hard cap on `ShmemAudioRing` capacity (`10 s` @ `48 kHz` = `480,000` `f32`).
pub const MAX_SHMEM_RING_SAMPLES: usize = 480_000;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringGetCString(
        the_string: *const c_void,
        buffer: *mut libc::c_char,
        buffer_size: isize,
        encoding: u32,
    ) -> u8;
    fn CFRelease(cf: *const c_void);
}

/// Narrow privilege-boundary seam for `Ch1 (Others)` system/app audio capture.
///
/// Production builds implement this either directly via [`CoreAudioProcessTap`] (inside
/// `owo-ui`, guaranteeing clean `kTCCServiceAudioCapture` attribution against
/// `OwO Speak.app/Contents/Info.plist`) or via [`ShmemAudioRing`] (`xpc_shmem` zero-copy
/// consumer inside App-Sandboxed zero-network `owo-core.xpc`). Headless CI tests drive
/// deterministic [`FixtureTapSource`] streams without audio hardware.
pub trait AudioTapSource: Send {
    /// Native sample rate in Hz of PCM delivered by [`Self::drain_chunk`].
    fn sample_rate_hz(&self) -> u32;

    /// Drains up to `dst.len()` mono `f32` samples and returns `Ok(Some((count, start_host_time)))`
    /// when audio is available, or `Ok(None)` when currently empty/drained.
    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>>;

    /// Reports whether at least one tapped process currently reports
    /// `kAudioProcessPropertyIsRunningOutput == 1` (used by [`crate::TapPermissionMonitor`]).
    fn any_tapped_process_running_output(&self) -> MeetingResult<bool>;

    /// Reports the active macOS default output device [`TransportType`] (e.g., `BuiltIn` vs
    /// `Bluetooth` AirPods) so built-in speaker bleed suppression auto-engages or bypasses.
    fn active_output_transport(&self) -> MeetingResult<TransportType>;

    /// Stops the tap cleanly in deterministic reverse order and releases OS resources.
    fn stop(&mut self) -> MeetingResult<()>;
}

/// Narrow seam for `Ch0 (Me)` local microphone capture, strictly independent of `Ch1`.
///
/// Production builds back this with `owo-audio`'s AUHAL `AudioTransferConsumer` (preserving
/// the AirPods A2DP guard and independent USB mic hot-swap); headless CI tests drive
/// deterministic [`FixtureMicSource`] streams.
pub trait MicAudioSource: Send {
    /// Native sample rate in Hz of PCM delivered by [`Self::drain_chunk`].
    fn sample_rate_hz(&self) -> u32;

    /// Drains up to `dst.len()` mono `f32` samples and returns `Ok(Some((count, start_host_time)))`.
    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>>;

    /// Stops microphone capture and wipes any transfer scratch state.
    fn stop(&mut self) -> MeetingResult<()>;
}

/// Snapshot of a CoreAudio audio-producing process discovered via `kAudioHardwarePropertyProcessObjectList`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioProcessInfo {
    /// CoreAudio process `AudioObjectID`.
    pub object_id: AudioObjectID,
    /// macOS bundle identifier (`kAudioProcessPropertyBundleID`), if present.
    pub bundle_id: Option<String>,
    /// Whether `kAudioProcessPropertyIsRunningOutput` currently reports non-zero.
    pub is_running_output: bool,
}

/// Verified parameters of the tap-only private Aggregate Device created for `Ch1 (Others)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TapAggregateDeviceSpec {
    /// Human-readable aggregate device name (`"name"`).
    pub name: String,
    /// Unique aggregate device UID (`"uid"`).
    pub uid: String,
    /// Process tap UID attached under `"taps"` (`kAudioSubTapUIDKey`).
    pub tap_uid: String,
    /// Always `1` (`kAudioAggregateDeviceIsPrivateKey`): invisible in Audio MIDI Setup.
    pub is_private: i32,
    /// Always `0` (`kAudioAggregateDeviceIsStackedKey`).
    pub is_stacked: i32,
    /// Always `0` (`kAudioAggregateDeviceTapAutoStartKey`) so IOProc ticks from `t = 0`.
    pub tap_auto_start: i32,
    /// Always `1` (`kAudioSubTapDriftCompensationKey`).
    pub sub_tap_drift_compensation: i32,
    /// Always `kAudioAggregateDriftCompensationHighQuality` (`0x60`).
    pub sub_tap_drift_quality: i32,
}

impl TapAggregateDeviceSpec {
    /// Builds the canonical tap-only private Aggregate Device specification for `tap_uid`.
    pub fn for_tap_uid(
        name: impl Into<String>,
        uid: impl Into<String>,
        tap_uid: impl Into<String>,
    ) -> MeetingResult<Self> {
        let name = name.into();
        let uid = uid.into();
        let tap_uid = tap_uid.into();
        if name.trim().is_empty() || uid.trim().is_empty() || tap_uid.trim().is_empty() {
            return Err(MeetingError::InvalidConfig {
                field: "TapAggregateDeviceSpec",
                reason: "name, uid, and tap_uid must be non-empty".to_owned(),
            });
        }
        Ok(Self {
            name,
            uid,
            tap_uid,
            is_private: 1,
            is_stacked: 0,
            tap_auto_start: 0,
            sub_tap_drift_compensation: 1,
            sub_tap_drift_quality: kAudioAggregateDriftCompensationHighQuality as i32,
        })
    }

    /// Materializes the CoreFoundation `CFDictionary` passed to `AudioHardwareCreateAggregateDevice`.
    ///
    /// Explicitly omits `kAudioAggregateDeviceSubDeviceListKey` so physical microphones and
    /// process taps are never combined into a single Aggregate Device.
    pub fn to_cf_dictionary(&self) -> CFRetained<CFDictionary> {
        let sub_tap_uid_key = cf_str_from_cstr(kAudioSubTapUIDKey);
        let sub_tap_drift_key = cf_str_from_cstr(kAudioSubTapDriftCompensationKey);
        let sub_tap_quality_key = cf_str_from_cstr(kAudioSubTapDriftCompensationQualityKey);

        let sub_tap_uid_val = CFString::from_str(&self.tap_uid);
        let sub_tap_drift_val = CFNumber::new_i32(self.sub_tap_drift_compensation);
        let sub_tap_quality_val = CFNumber::new_i32(self.sub_tap_drift_quality);

        let sub_tap_dict: CFRetained<CFDictionary<CFString, CFType>> = CFDictionary::from_slices(
            &[&sub_tap_uid_key, &sub_tap_drift_key, &sub_tap_quality_key],
            &[
                sub_tap_uid_val.as_ref(),
                sub_tap_drift_val.as_ref(),
                sub_tap_quality_val.as_ref(),
            ],
        );
        let tap_list: CFRetained<CFArray<CFType>> = CFArray::from_objects(&[sub_tap_dict.as_ref()]);

        let name_key = cf_str_from_cstr(kAudioAggregateDeviceNameKey);
        let uid_key = cf_str_from_cstr(kAudioAggregateDeviceUIDKey);
        let private_key = cf_str_from_cstr(kAudioAggregateDeviceIsPrivateKey);
        let stacked_key = cf_str_from_cstr(kAudioAggregateDeviceIsStackedKey);
        let auto_start_key = cf_str_from_cstr(kAudioAggregateDeviceTapAutoStartKey);
        let tap_list_key = cf_str_from_cstr(kAudioAggregateDeviceTapListKey);

        let name_val = CFString::from_str(&self.name);
        let uid_val = CFString::from_str(&self.uid);
        let private_val = CFNumber::new_i32(self.is_private);
        let stacked_val = CFNumber::new_i32(self.is_stacked);
        let auto_start_val = CFNumber::new_i32(self.tap_auto_start);

        let dict: CFRetained<CFDictionary<CFString, CFType>> = CFDictionary::from_slices(
            &[
                &name_key,
                &uid_key,
                &private_key,
                &stacked_key,
                &auto_start_key,
                &tap_list_key,
            ],
            &[
                name_val.as_ref(),
                uid_val.as_ref(),
                private_val.as_ref(),
                stacked_val.as_ref(),
                auto_start_val.as_ref(),
                tap_list.as_ref(),
            ],
        );

        // SAFETY: Erasing generic parameters `<CFString, CFType>` to untyped `CFDictionary`
        // preserves the exact CoreFoundation runtime `CFDictionaryRef` object.
        unsafe { CFRetained::cast_unchecked::<CFDictionary>(dict) }
    }
}

/// Deterministic Core Audio Process Tap teardown steps, executed strictly in reverse creation order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapTeardownStep {
    /// Step 1: `AudioDeviceStop(aggregate_device_id, io_proc_id)`.
    StopDevice,
    /// Step 2: `AudioDeviceDestroyIOProcID(aggregate_device_id, io_proc_id)`.
    DestroyIoProc,
    /// Step 3: `AudioHardwareDestroyAggregateDevice(aggregate_device_id)`.
    DestroyAggregateDevice,
    /// Step 4: `AudioHardwareDestroyProcessTap(tap_id)`.
    DestroyProcessTap,
}

/// Low-level teardown operations seam so unit tests can verify exact reverse-order teardown
/// on normal `stop()`, `Drop`, and partial initialization failure without live CoreAudio hardware.
pub trait TapTeardownOps: Send {
    /// Stops HAL IOProc delivery (`AudioDeviceStop`).
    fn stop_device(&mut self, aggregate_device_id: AudioObjectID) -> MeetingResult<()>;
    /// Unregisters the HAL IOProc (`AudioDeviceDestroyIOProcID`).
    fn destroy_io_proc(&mut self, aggregate_device_id: AudioObjectID) -> MeetingResult<()>;
    /// Destroys the private tap-only Aggregate Device (`AudioHardwareDestroyAggregateDevice`).
    fn destroy_aggregate_device(&mut self, aggregate_device_id: AudioObjectID)
    -> MeetingResult<()>;
    /// Destroys the Core Audio Process Tap (`AudioHardwareDestroyProcessTap`).
    fn destroy_process_tap(&mut self, tap_id: AudioObjectID) -> MeetingResult<()>;
}

/// RAII lifecycle guard guaranteeing strict reverse-order teardown:
/// `AudioDeviceStop` -> `AudioDeviceDestroyIOProcID` ->
/// `AudioHardwareDestroyAggregateDevice` -> `AudioHardwareDestroyProcessTap`.
pub struct TapLifecycleGuard<O: TapTeardownOps> {
    ops: O,
    tap_id: Option<AudioObjectID>,
    aggregate_device_id: Option<AudioObjectID>,
    io_proc_registered: bool,
    device_started: bool,
}

impl<O: TapTeardownOps> TapLifecycleGuard<O> {
    /// Creates an empty lifecycle guard prior to resource creation.
    pub fn new(ops: O) -> Self {
        Self {
            ops,
            tap_id: None,
            aggregate_device_id: None,
            io_proc_registered: false,
            device_started: false,
        }
    }

    /// Records successful creation of `tap_id`.
    pub fn set_tap_id(&mut self, tap_id: AudioObjectID) {
        self.tap_id = Some(tap_id);
    }

    /// Records successful creation of `aggregate_device_id`.
    pub fn set_aggregate_device_id(&mut self, aggregate_device_id: AudioObjectID) {
        self.aggregate_device_id = Some(aggregate_device_id);
    }

    /// Records successful registration of the HAL IOProc.
    pub fn set_io_proc_registered(&mut self) {
        self.io_proc_registered = true;
    }

    /// Records successful `AudioDeviceStart`.
    pub fn set_device_started(&mut self) {
        self.device_started = true;
    }

    /// Returns a shared reference to the underlying ops implementation.
    pub fn ops(&self) -> &O {
        &self.ops
    }

    /// Returns a mutable reference to the underlying ops implementation.
    pub fn ops_mut(&mut self) -> &mut O {
        &mut self.ops
    }

    /// Executes deterministic reverse-order teardown, collecting the first error (if any)
    /// while still completing every remaining cleanup step so no CoreAudio object leaks.
    pub fn teardown(&mut self) -> MeetingResult<()> {
        let mut first_err: Option<MeetingError> = None;

        if self.device_started {
            self.device_started = false;
            if let Some(dev_id) = self.aggregate_device_id
                && let Err(err) = self.ops.stop_device(dev_id)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }

        if self.io_proc_registered {
            self.io_proc_registered = false;
            if let Some(dev_id) = self.aggregate_device_id
                && let Err(err) = self.ops.destroy_io_proc(dev_id)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }

        if let Some(dev_id) = self.aggregate_device_id.take()
            && let Err(err) = self.ops.destroy_aggregate_device(dev_id)
            && first_err.is_none()
        {
            first_err = Some(err);
        }

        if let Some(tap_id) = self.tap_id.take()
            && let Err(err) = self.ops.destroy_process_tap(tap_id)
            && first_err.is_none()
        {
            first_err = Some(err);
        }

        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

impl<O: TapTeardownOps> Drop for TapLifecycleGuard<O> {
    fn drop(&mut self) {
        let _ = self.teardown();
    }
}

/// Real CoreAudio HAL teardown ops owning the raw `AudioDeviceIOProcID` and heap-pinned
/// `TapIoProcContext` pointer reclaimed strictly AFTER `AudioDeviceStop` + `AudioDeviceDestroyIOProcID`.
struct CoreAudioTapOps {
    io_proc_id: Option<AudioDeviceIOProcID>,
    io_context_ptr: *mut TapIoProcContext,
}

// SAFETY: `CoreAudioTapOps` owns the unique `TapIoProcContext` allocation and only dereferences
// or reclaims `io_context_ptr` on the owning thread strictly after `AudioDeviceStop` and
// `AudioDeviceDestroyIOProcID` have synchronized with CoreAudio's RT thread.
unsafe impl Send for CoreAudioTapOps {}

impl CoreAudioTapOps {
    fn reclaim_io_context(&mut self) {
        if !self.io_context_ptr.is_null() {
            // SAFETY: `self.io_context_ptr` came from `Box::into_raw` in `CoreAudioProcessTap::open`
            // and is reclaimed strictly after `AudioDeviceStop` + `AudioDeviceDestroyIOProcID`
            // (or if `AudioDeviceCreateIOProcID` failed before registration).
            let mut boxed = unsafe { Box::from_raw(self.io_context_ptr) };
            self.io_context_ptr = std::ptr::null_mut();
            boxed.stopped.store(true, Ordering::Release);
            // Explicitly wipe scratch slice inside `rt` before drop.
            boxed.rt.get_mut().scratch.iter_mut().for_each(|s| *s = 0.0);
        }
    }
}

impl TapTeardownOps for CoreAudioTapOps {
    fn stop_device(&mut self, aggregate_device_id: AudioObjectID) -> MeetingResult<()> {
        if !self.io_context_ptr.is_null() {
            // SAFETY: `io_context_ptr` remains valid until `destroy_io_proc` completes.
            unsafe {
                (*self.io_context_ptr)
                    .stopped
                    .store(true, Ordering::Release);
            }
        }
        if let Some(proc_id) = self.io_proc_id {
            // SAFETY: `aggregate_device_id` and `proc_id` are live handles created by
            // `AudioHardwareCreateAggregateDevice` and `AudioDeviceCreateIOProcID`.
            let status = unsafe { AudioDeviceStop(aggregate_device_id, proc_id) };
            if status != AUDIO_NO_ERROR {
                return Err(MeetingError::CoreAudio {
                    operation: "AudioDeviceStop",
                    status,
                });
            }
        }
        Ok(())
    }

    fn destroy_io_proc(&mut self, aggregate_device_id: AudioObjectID) -> MeetingResult<()> {
        let mut res = Ok(());
        if let Some(proc_id) = self.io_proc_id.take() {
            // SAFETY: `AudioDeviceStop` has already returned, and `proc_id` matches the exact
            // `AudioDeviceIOProcID` registered on `aggregate_device_id`.
            let status = unsafe { AudioDeviceDestroyIOProcID(aggregate_device_id, proc_id) };
            if status != AUDIO_NO_ERROR {
                res = Err(MeetingError::CoreAudio {
                    operation: "AudioDeviceDestroyIOProcID",
                    status,
                });
            }
        }
        self.reclaim_io_context();
        res
    }

    fn destroy_aggregate_device(
        &mut self,
        aggregate_device_id: AudioObjectID,
    ) -> MeetingResult<()> {
        // Reclaim context in case `AudioDeviceCreateIOProcID` failed before `io_proc_registered`.
        self.reclaim_io_context();
        // SAFETY: `aggregate_device_id` was created by `AudioHardwareCreateAggregateDevice`
        // and all IOProcs on it have been stopped and destroyed.
        let status = unsafe { AudioHardwareDestroyAggregateDevice(aggregate_device_id) };
        if status != AUDIO_NO_ERROR {
            return Err(MeetingError::CoreAudio {
                operation: "AudioHardwareDestroyAggregateDevice",
                status,
            });
        }
        Ok(())
    }

    fn destroy_process_tap(&mut self, tap_id: AudioObjectID) -> MeetingResult<()> {
        self.reclaim_io_context();
        // SAFETY: `tap_id` was created by `AudioHardwareCreateProcessTap` and the aggregate
        // device referencing it has already been destroyed.
        let status = unsafe { AudioHardwareDestroyProcessTap(tap_id) };
        if status != AUDIO_NO_ERROR {
            return Err(MeetingError::CoreAudio {
                operation: "AudioHardwareDestroyProcessTap",
                status,
            });
        }
        Ok(())
    }
}

/// RT-thread-exclusive state accessed strictly inside [`tap_hal_io_proc`].
struct TapIoProcRtState {
    producer: AudioTransferProducer,
    scratch: Zeroizing<Box<[f32]>>,
}

/// Heap-pinned context passed as `in_client_data` to `AudioDeviceCreateIOProcID`.
struct TapIoProcContext {
    rt: UnsafeCell<TapIoProcRtState>,
    synthesized_host_times: AtomicU64,
    stopped: AtomicBool,
}

/// Wait-free HAL IOProc callback receiving mono `f32` tap samples + `in_input_time.mHostTime`
/// and pushing them into the `rtrb` SPSC ring with zero heap allocations, locks, or logging.
unsafe extern "C-unwind" fn tap_hal_io_proc(
    _in_device: AudioObjectID,
    _in_now: NonNull<AudioTimeStamp>,
    in_input_data: NonNull<AudioBufferList>,
    in_input_time: NonNull<AudioTimeStamp>,
    _out_output_data: NonNull<AudioBufferList>,
    _in_output_time: NonNull<AudioTimeStamp>,
    in_client_data: *mut c_void,
) -> i32 {
    if in_client_data.is_null() {
        return AUDIO_NO_ERROR;
    }
    // SAFETY: `in_client_data` is a valid non-null `*mut TapIoProcContext` kept alive until
    // strictly after `AudioDeviceStop` + `AudioDeviceDestroyIOProcID`.
    let ctx = unsafe { &*(in_client_data as *const TapIoProcContext) };
    if ctx.stopped.load(Ordering::Acquire) {
        return AUDIO_NO_ERROR;
    }

    // SAFETY: `in_input_time` is guaranteed non-null and initialized by CoreAudio HAL.
    let ts = unsafe { in_input_time.as_ref() };
    let (host_time, valid) = extract_host_time(ts.mFlags, ts.mHostTime, || {
        // SAFETY: `AudioGetCurrentHostTime` is a pure lock-free Mach counter read.
        unsafe { AudioGetCurrentHostTime() }
    });
    if !valid {
        ctx.synthesized_host_times.fetch_add(1, Ordering::Relaxed);
    }

    // SAFETY: `in_input_data` points to an initialized CoreAudio `AudioBufferList`.
    let abl = unsafe { in_input_data.as_ref() };
    let num_buffers = (abl.mNumberBuffers as usize).min(MAX_IO_BUFFERS);
    if num_buffers == 0 {
        return AUDIO_NO_ERROR;
    }

    // SAFETY: `AudioBufferList` has trailing variable-length array `mBuffers[num_buffers]`.
    let buffers = unsafe { std::slice::from_raw_parts(abl.mBuffers.as_ptr(), num_buffers) };
    let first = &buffers[0];
    if first.mData.is_null() || first.mDataByteSize == 0 {
        return AUDIO_NO_ERROR;
    }

    let float_count = (first.mDataByteSize as usize) / size_of::<f32>();
    let channels = (first.mNumberChannels as usize).max(1);
    if float_count == 0 {
        return AUDIO_NO_ERROR;
    }

    // SAFETY: CoreAudio guarantees `first.mData` points to `first.mDataByteSize` readable bytes
    // of 32-bit float PCM for the duration of this IOProc callback.
    let raw_samples = unsafe { std::slice::from_raw_parts(first.mData as *const f32, float_count) };

    // SAFETY: CoreAudio invokes a single HAL IOProc thread at a time per device, and the
    // supervisor thread never accesses `ctx.rt` until after `AudioDeviceDestroyIOProcID`.
    let rt = unsafe { &mut *ctx.rt.get() };

    if channels == 1 {
        let _ = rt.producer.push_chunk(raw_samples, host_time);
    } else {
        // Fallback downmix if macOS delivers interleaved multi-channel PCM despite mono tap request.
        let frame_count = (float_count / channels).min(rt.scratch.len());
        let inv = 1.0_f32 / (channels as f32);
        for (frame_idx, dst) in rt.scratch[..frame_count].iter_mut().enumerate() {
            let base = frame_idx * channels;
            let sum: f32 = raw_samples[base..base + channels].iter().copied().sum();
            *dst = sum * inv;
        }
        let _ = rt
            .producer
            .push_chunk(&rt.scratch[..frame_count], host_time);
    }

    AUDIO_NO_ERROR
}

/// Live Apple Silicon Core Audio Process Tap (`Ch1: Others`) backed by a private tap-only
/// Aggregate Device, raw HAL IOProc, and wait-free `rtrb` SPSC ring.
pub struct CoreAudioProcessTap {
    guard: TapLifecycleGuard<CoreAudioTapOps>,
    consumer: AudioTransferConsumer,
    sample_rate_hz: u32,
    tap_mode: TapMode,
    self_process_object: Option<AudioObjectID>,
}

impl CoreAudioProcessTap {
    /// Opens and starts a native macOS Core Audio Process Tap configured by `tap_mode`.
    ///
    /// Configures `CATapDescription` (mono, `privateTap = true`, `CATapUnmuted`), creates
    /// a tap-only private Aggregate Device (`private = 1`, `stacked = 0`, `tapautostart = 0`,
    /// high-quality drift compensation), and starts a raw HAL IOProc into an `rtrb` SPSC ring.
    pub fn open(tap_mode: TapMode) -> MeetingResult<Self> {
        tap_mode.validate()?;

        let self_pid = std::process::id() as i32;
        let self_process_object = translate_pid_to_process_object(self_pid).ok();
        let description = build_catap_description(&tap_mode, self_process_object)?;

        let mut guard = TapLifecycleGuard::new(CoreAudioTapOps {
            io_proc_id: None,
            io_context_ptr: std::ptr::null_mut(),
        });

        let mut tap_id: AudioObjectID = kAudioObjectUnknown;
        // SAFETY: `&description` is a valid initialized `CATapDescription`; `&mut tap_id` is a
        // valid writable stack local.
        let status = unsafe { AudioHardwareCreateProcessTap(Some(&description), &raw mut tap_id) };
        if status != AUDIO_NO_ERROR || tap_id == kAudioObjectUnknown {
            return Err(MeetingError::CoreAudio {
                operation: "AudioHardwareCreateProcessTap",
                status,
            });
        }
        guard.set_tap_id(tap_id);

        let tap_uid = query_tap_uid(tap_id)?;
        let tap_format = query_tap_format(tap_id)?;
        let sample_rate_hz = if tap_format.mSampleRate.is_finite() && tap_format.mSampleRate > 0.0 {
            tap_format.mSampleRate.round() as u32
        } else {
            48_000
        };

        let agg_uuid = NSUUID::UUID().UUIDString().to_string();
        let agg_spec = TapAggregateDeviceSpec::for_tap_uid(
            "OwO Speak Process Tap",
            format!("dev.constdecimalserrno.owo-speak.tap.{agg_uuid}"),
            tap_uid,
        )?;
        let agg_dict = agg_spec.to_cf_dictionary();

        let mut agg_dev_id: AudioObjectID = kAudioObjectUnknown;
        // SAFETY: `agg_dict` is a valid CoreFoundation `CFDictionary` built with CoreAudio's
        // aggregate device schema; `agg_dev_id` is a valid non-null stack pointer.
        let status = unsafe {
            AudioHardwareCreateAggregateDevice(&agg_dict, NonNull::from(&mut agg_dev_id))
        };
        if status != AUDIO_NO_ERROR || agg_dev_id == kAudioObjectUnknown {
            return Err(MeetingError::CoreAudio {
                operation: "AudioHardwareCreateAggregateDevice",
                status,
            });
        }
        guard.set_aggregate_device_id(agg_dev_id);

        let (producer, consumer) = AudioTransferRing::channel(DEFAULT_TRANSFER_RING_CAPACITY);
        let io_ctx = Box::new(TapIoProcContext {
            rt: UnsafeCell::new(TapIoProcRtState {
                producer,
                scratch: Zeroizing::new(vec![0.0_f32; 4_096].into_boxed_slice()),
            }),
            synthesized_host_times: AtomicU64::new(0),
            stopped: AtomicBool::new(false),
        });
        let io_ctx_ptr = Box::into_raw(io_ctx);
        guard.ops_mut().io_context_ptr = io_ctx_ptr;

        let mut io_proc_id: AudioDeviceIOProcID = None;
        // SAFETY: `tap_hal_io_proc` adheres to the `AudioDeviceIOProc` ABI and only accesses
        // `io_ctx_ptr`, which remains valid until `TapLifecycleGuard` calls `AudioDeviceStop`
        // and `AudioDeviceDestroyIOProcID`.
        let status = unsafe {
            AudioDeviceCreateIOProcID(
                agg_dev_id,
                Some(tap_hal_io_proc),
                io_ctx_ptr.cast::<c_void>(),
                NonNull::from(&mut io_proc_id),
            )
        };
        if status != AUDIO_NO_ERROR || io_proc_id.is_none() {
            return Err(MeetingError::CoreAudio {
                operation: "AudioDeviceCreateIOProcID",
                status,
            });
        }
        guard.ops_mut().io_proc_id = Some(io_proc_id);
        guard.set_io_proc_registered();

        // SAFETY: `agg_dev_id` and `io_proc_id` are valid registered handles.
        let status = unsafe { AudioDeviceStart(agg_dev_id, io_proc_id) };
        if status != AUDIO_NO_ERROR {
            return Err(MeetingError::CoreAudio {
                operation: "AudioDeviceStart",
                status,
            });
        }
        guard.set_device_started();

        Ok(Self {
            guard,
            consumer,
            sample_rate_hz,
            tap_mode,
            self_process_object,
        })
    }
}

impl AudioTapSource for CoreAudioProcessTap {
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>> {
        if dst.is_empty() {
            return Ok(None);
        }
        let (read, anchor) = self.consumer.pop_chunk(dst);
        if read == 0 {
            return Ok(None);
        }
        let host_time = anchor.map_or_else(
            || {
                // SAFETY: Pure monotonic Mach counter read.
                unsafe { AudioGetCurrentHostTime() }
            },
            |anchor| anchor.host_time,
        );
        Ok(Some((read, host_time)))
    }

    fn any_tapped_process_running_output(&self) -> MeetingResult<bool> {
        let processes = list_audio_processes()?;
        Ok(any_matching_process_running_output(
            &processes,
            &self.tap_mode,
            self.self_process_object,
        ))
    }

    fn active_output_transport(&self) -> MeetingResult<TransportType> {
        query_default_output_transport()
    }

    fn stop(&mut self) -> MeetingResult<()> {
        self.guard.teardown()
    }
}

/// Pure predicate checking whether any process targeted by `tap_mode` currently reports
/// `kAudioProcessPropertyIsRunningOutput == 1`.
#[must_use]
pub fn any_matching_process_running_output(
    processes: &[AudioProcessInfo],
    tap_mode: &TapMode,
    self_process_object: Option<AudioObjectID>,
) -> bool {
    processes.iter().any(|proc_info| {
        if !proc_info.is_running_output {
            return false;
        }
        if self_process_object == Some(proc_info.object_id) {
            return false;
        }
        match tap_mode {
            TapMode::GlobalExcludeSelf { exclude_bundle_ids } => {
                if let Some(bid) = &proc_info.bundle_id {
                    !exclude_bundle_ids
                        .iter()
                        .any(|excluded| excluded.eq_ignore_ascii_case(bid))
                } else {
                    true
                }
            }
            TapMode::PerApp {
                target_bundle_ids, ..
            } => proc_info.bundle_id.as_deref().is_some_and(|bid| {
                target_bundle_ids
                    .iter()
                    .any(|target| target.eq_ignore_ascii_case(bid))
            }),
        }
    })
}

/// Builds a configured `CATapDescription` for `tap_mode` without activating system capture.
///
/// - `GlobalExcludeSelf`: uses `initMonoGlobalTapButExcludeProcesses:` with self's process
///   object ID (plus any excluded bundle IDs' process object IDs).
/// - `PerApp`: resolves matching process object IDs for `initMonoMixdownOfProcesses:` and,
///   when running on macOS 26+ (verified via `respondsToSelector:`), also sets `bundleIDs`
///   and `processRestoreEnabled`.
/// - Always configures `privateTap = true`, `muteBehavior = CATapMuteBehavior::Unmuted`,
///   and assigns a unique name + UUID.
pub fn build_catap_description(
    tap_mode: &TapMode,
    self_process_object: Option<AudioObjectID>,
) -> MeetingResult<Retained<CATapDescription>> {
    tap_mode.validate()?;

    let processes = list_audio_processes().unwrap_or_default();

    let desc = match tap_mode {
        TapMode::GlobalExcludeSelf { exclude_bundle_ids } => {
            let mut exclude_ids: Vec<AudioObjectID> = Vec::new();
            if let Some(self_id) = self_process_object {
                exclude_ids.push(self_id);
            }
            for proc_info in &processes {
                if let Some(bid) = &proc_info.bundle_id
                    && exclude_bundle_ids
                        .iter()
                        .any(|ex| ex.eq_ignore_ascii_case(bid))
                    && !exclude_ids.contains(&proc_info.object_id)
                {
                    exclude_ids.push(proc_info.object_id);
                }
            }
            let ns_numbers: Vec<Retained<NSNumber>> =
                exclude_ids.into_iter().map(NSNumber::new_u32).collect();
            let ns_array = NSArray::from_retained_slice(&ns_numbers);
            // SAFETY: `CATapDescription::alloc()` returns a freshly allocated instance and
            // `initMonoGlobalTapButExcludeProcesses:` is the documented macOS 14.2+ designated initializer.
            unsafe {
                CATapDescription::initMonoGlobalTapButExcludeProcesses(
                    CATapDescription::alloc(),
                    &ns_array,
                )
            }
        }
        TapMode::PerApp {
            target_bundle_ids,
            enable_macos26_process_restore,
        } => {
            let matching_ids: Vec<Retained<NSNumber>> = processes
                .iter()
                .filter(|proc_info| {
                    proc_info.bundle_id.as_deref().is_some_and(|bid| {
                        target_bundle_ids
                            .iter()
                            .any(|target| target.eq_ignore_ascii_case(bid))
                    })
                })
                .map(|proc_info| NSNumber::new_u32(proc_info.object_id))
                .collect();
            let ns_array = NSArray::from_retained_slice(&matching_ids);
            // SAFETY: `initMonoMixdownOfProcesses:` is a documented macOS 14.2+ initializer
            // accepting an `NSArray<NSNumber *>` of CoreAudio process `AudioObjectID`s.
            let desc = unsafe {
                CATapDescription::initMonoMixdownOfProcesses(CATapDescription::alloc(), &ns_array)
            };

            // macOS 26.0+ native bundle-ID targeting & auto-restore behind runtime selector checks.
            let ns_bundle_ids: Vec<Retained<NSString>> = target_bundle_ids
                .iter()
                .map(|id| NSString::from_str(id))
                .collect();
            let ns_bundle_array = NSArray::from_retained_slice(&ns_bundle_ids);
            // SAFETY: Guarded by `respondsToSelector:` so macOS 14/15 never sends an unrecognized selector.
            unsafe {
                if desc.respondsToSelector(sel!(setBundleIDs:)) {
                    desc.setBundleIDs(&ns_bundle_array);
                }
                if desc.respondsToSelector(sel!(setProcessRestoreEnabled:)) {
                    desc.setProcessRestoreEnabled(*enable_macos26_process_restore);
                }
            }
            desc
        }
    };

    let name = NSString::from_str("OwO Speak Others Tap");
    let uuid = NSUUID::UUID();
    // SAFETY: `desc` is a valid retained `CATapDescription` object; all setters are standard
    // macOS 14.2+ properties (`privateTap`, `muteBehavior`, `name`, `UUID`).
    unsafe {
        desc.setPrivate(true);
        desc.setMuteBehavior(CATapMuteBehavior::Unmuted);
        desc.setName(&name);
        desc.setUUID(&uuid);
    }

    Ok(desc)
}

/// Translates a POSIX `pid` into its CoreAudio process `AudioObjectID` via
/// `kAudioHardwarePropertyTranslatePIDToProcessObject`.
pub fn translate_pid_to_process_object(pid: i32) -> MeetingResult<AudioObjectID> {
    let address = AudioObjectPropertyAddress {
        mSelector: kAudioHardwarePropertyTranslatePIDToProcessObject,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain,
    };
    let mut process_object: AudioObjectID = kAudioObjectUnknown;
    let mut out_size = size_of::<AudioObjectID>() as u32;
    let pid_val = pid;

    // SAFETY: `address`, `pid_val`, `out_size`, and `process_object` are valid stack locals
    // matching `kAudioHardwarePropertyTranslatePIDToProcessObject`'s `pid_t` qualifier and
    // `AudioObjectID` output layout.
    let status = unsafe {
        AudioObjectGetPropertyData(
            kAudioObjectSystemObject as AudioObjectID,
            NonNull::from(&address),
            size_of::<i32>() as u32,
            (&raw const pid_val).cast::<c_void>(),
            NonNull::from(&mut out_size),
            NonNull::from(&mut process_object).cast::<c_void>(),
        )
    };
    if status != AUDIO_NO_ERROR || process_object == kAudioObjectUnknown {
        return Err(MeetingError::CoreAudio {
            operation: "kAudioHardwarePropertyTranslatePIDToProcessObject",
            status,
        });
    }
    Ok(process_object)
}

/// Enumerates CoreAudio audio-client processes (`kAudioHardwarePropertyProcessObjectList`),
/// reading each process's bundle ID (`kAudioProcessPropertyBundleID`) and active output flag
/// (`kAudioProcessPropertyIsRunningOutput`).
pub fn list_audio_processes() -> MeetingResult<Vec<AudioProcessInfo>> {
    let address = AudioObjectPropertyAddress {
        mSelector: kAudioHardwarePropertyProcessObjectList,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain,
    };
    let mut bytes_size: u32 = 0;
    // SAFETY: `address` and `bytes_size` are valid stack locals; CoreAudio writes the byte
    // size of the `AudioObjectID` process array.
    let status = unsafe {
        AudioObjectGetPropertyDataSize(
            kAudioObjectSystemObject as AudioObjectID,
            NonNull::from(&address),
            0,
            std::ptr::null(),
            NonNull::from(&mut bytes_size),
        )
    };
    if status != AUDIO_NO_ERROR {
        return Err(MeetingError::CoreAudio {
            operation: "AudioObjectGetPropertyDataSize(ProcessObjectList)",
            status,
        });
    }
    let count = (bytes_size as usize) / size_of::<AudioObjectID>();
    if count == 0 {
        return Ok(Vec::new());
    }

    let mut object_ids = vec![kAudioObjectUnknown; count];
    // SAFETY: `object_ids` has capacity for `bytes_size` bytes (`count * size_of::<AudioObjectID>()`).
    let status = unsafe {
        AudioObjectGetPropertyData(
            kAudioObjectSystemObject as AudioObjectID,
            NonNull::from(&address),
            0,
            std::ptr::null(),
            NonNull::from(&mut bytes_size),
            NonNull::new(object_ids.as_mut_ptr().cast::<c_void>()).ok_or(
                MeetingError::CoreAudio {
                    operation: "ProcessObjectList null buffer",
                    status: -1,
                },
            )?,
        )
    };
    if status != AUDIO_NO_ERROR {
        return Err(MeetingError::CoreAudio {
            operation: "AudioObjectGetPropertyData(ProcessObjectList)",
            status,
        });
    }

    let actual_count = ((bytes_size as usize) / size_of::<AudioObjectID>()).min(object_ids.len());
    let mut out = Vec::with_capacity(actual_count);
    for &object_id in &object_ids[..actual_count] {
        if object_id == kAudioObjectUnknown {
            continue;
        }
        let bundle_id = query_cf_string_property(object_id, kAudioProcessPropertyBundleID);
        let is_running_output = query_u32_property(object_id, kAudioProcessPropertyIsRunningOutput)
            .is_some_and(|v| v != 0);
        out.push(AudioProcessInfo {
            object_id,
            bundle_id,
            is_running_output,
        });
    }
    Ok(out)
}

/// Queries the active macOS default output device's [`TransportType`] (`kAudioHardwarePropertyDefaultOutputDevice`
/// + `kAudioDevicePropertyTransportType`).
pub fn query_default_output_transport() -> MeetingResult<TransportType> {
    let output_dev_id = query_u32_property(
        kAudioObjectSystemObject as AudioObjectID,
        kAudioHardwarePropertyDefaultOutputDevice,
    )
    .ok_or(MeetingError::CoreAudio {
        operation: "kAudioHardwarePropertyDefaultOutputDevice",
        status: -1,
    })?;
    let raw_transport = query_u32_property(output_dev_id, kAudioDevicePropertyTransportType)
        .ok_or(MeetingError::CoreAudio {
            operation: "kAudioDevicePropertyTransportType(default output)",
            status: -1,
        })?;
    Ok(TransportType::from_raw(raw_transport))
}

fn query_tap_uid(tap_id: AudioObjectID) -> MeetingResult<String> {
    query_cf_string_property(tap_id, kAudioTapPropertyUID).ok_or(MeetingError::CoreAudio {
        operation: "kAudioTapPropertyUID",
        status: -1,
    })
}

fn query_tap_format(tap_id: AudioObjectID) -> MeetingResult<AudioStreamBasicDescription> {
    let address = AudioObjectPropertyAddress {
        mSelector: kAudioTapPropertyFormat,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain,
    };
    let mut format = AudioStreamBasicDescription {
        mSampleRate: 0.0,
        mFormatID: 0,
        mFormatFlags: 0,
        mBytesPerPacket: 0,
        mFramesPerPacket: 0,
        mBytesPerFrame: 0,
        mChannelsPerFrame: 0,
        mBitsPerChannel: 0,
        mReserved: 0,
    };
    let mut size = size_of::<AudioStreamBasicDescription>() as u32;
    // SAFETY: `address`, `size`, and `format` are valid stack locals matching `kAudioTapPropertyFormat`.
    let status = unsafe {
        AudioObjectGetPropertyData(
            tap_id,
            NonNull::from(&address),
            0,
            std::ptr::null(),
            NonNull::from(&mut size),
            NonNull::from(&mut format).cast::<c_void>(),
        )
    };
    if status != AUDIO_NO_ERROR {
        return Err(MeetingError::CoreAudio {
            operation: "kAudioTapPropertyFormat",
            status,
        });
    }
    Ok(format)
}

fn query_u32_property(object_id: AudioObjectID, selector: u32) -> Option<u32> {
    let address = AudioObjectPropertyAddress {
        mSelector: selector,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain,
    };
    let mut value: u32 = 0;
    let mut size = size_of::<u32>() as u32;
    // SAFETY: `address`, `size`, and `value` are valid stack locals matching a `UInt32` property.
    let status = unsafe {
        AudioObjectGetPropertyData(
            object_id,
            NonNull::from(&address),
            0,
            std::ptr::null(),
            NonNull::from(&mut size),
            NonNull::from(&mut value).cast::<c_void>(),
        )
    };
    if status == AUDIO_NO_ERROR {
        Some(value)
    } else {
        None
    }
}

fn query_cf_string_property(object_id: AudioObjectID, selector: u32) -> Option<String> {
    let address = AudioObjectPropertyAddress {
        mSelector: selector,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain,
    };
    let mut cf_str: *const c_void = std::ptr::null();
    let mut size = size_of::<*const c_void>() as u32;
    // SAFETY: `address`, `size`, and `cf_str` are valid stack locals; CoreAudio writes a retained
    // `CFStringRef` into `cf_str` on `AUDIO_NO_ERROR`, which we always `CFRelease` below.
    let status = unsafe {
        AudioObjectGetPropertyData(
            object_id,
            NonNull::from(&address),
            0,
            std::ptr::null(),
            NonNull::from(&mut size),
            NonNull::from(&mut cf_str).cast::<c_void>(),
        )
    };
    if status != AUDIO_NO_ERROR || cf_str.is_null() {
        return None;
    }

    let mut c_buf = [0_i8; 512];
    // SAFETY: `cf_str` is a retained non-null `CFStringRef`; `c_buf` is a writable 512-byte
    // stack buffer; `CFRelease` is called unconditionally before returning.
    let ok = unsafe {
        let converted = CFStringGetCString(
            cf_str,
            c_buf.as_mut_ptr(),
            c_buf.len() as isize,
            CF_STRING_ENCODING_UTF8,
        );
        CFRelease(cf_str);
        converted != 0
    };
    if !ok {
        return None;
    }

    // SAFETY: `CFStringGetCString` guarantees NUL termination inside `c_buf` when non-zero.
    let c_str = unsafe { std::ffi::CStr::from_ptr(c_buf.as_ptr()) };
    let owned = c_str.to_string_lossy().into_owned();
    if owned.is_empty() { None } else { Some(owned) }
}

fn cf_str_from_cstr(cstr: &std::ffi::CStr) -> CFRetained<CFString> {
    CFString::from_str(&cstr.to_string_lossy())
}

// ============================================================================
// Page-aligned `mmap` (`MAP_SHARED | MAP_ANON`) SPSC ring for `xpc_shmem` handoff
// ============================================================================

/// Shared-memory SPSC header residing at byte offset `0` of a page-aligned `mmap` region
/// passed via `xpc_shmem_create` / `xpc_shmem_map` between `owo-ui` and `owo-core.xpc`.
#[repr(C, align(64))]
struct ShmemRingHeader {
    magic: u32,
    version: u32,
    sample_rate_hz: u32,
    _reserved: u32,
    capacity_samples: usize,
    write_pos: AtomicUsize,
    read_pos: AtomicUsize,
    latest_host_time: AtomicU64,
    dropped_samples: AtomicU64,
}

const SHMEM_RING_MAGIC: u32 = 0x4F57_4F53; // "OWOS"
const SHMEM_RING_VERSION: u32 = 1;

/// Page-aligned anonymous `mmap` (`MAP_SHARED | MAP_ANON`) SPSC ring buffer designed for
/// zero-copy `xpc_shmem_create(ptr, byte_len)` transport from `owo-ui` to `owo-core.xpc`.
///
/// Per `MacOSX.sdk/usr/include/xpc/xpc.h:1093`, `xpc_shmem_create` requires page-aligned
/// `mmap(MAP_SHARED | MAP_ANON)` memory (never `malloc`). All samples and headers are
/// explicitly zeroized in RAM before `munmap` on `Drop`.
pub struct ShmemAudioRing {
    base_ptr: NonNull<u8>,
    mapped_len: usize,
    capacity_samples: usize,
    sample_rate_hz: u32,
    is_running_output: Arc<AtomicBool>,
    output_transport: TransportType,
}

// SAFETY: `ShmemAudioRing` owns its `mmap` region exclusively (or exposes wait-free atomic
// SPSC indices) and cleans up deterministically via `munmap` on `Drop`.
unsafe impl Send for ShmemAudioRing {}

impl ShmemAudioRing {
    /// Allocates a page-aligned `MAP_SHARED | MAP_ANON` shared-memory ring holding
    /// `capacity_samples` mono `f32` PCM samples at `sample_rate_hz`.
    pub fn new(
        capacity_samples: usize,
        sample_rate_hz: u32,
        output_transport: TransportType,
    ) -> MeetingResult<Self> {
        if capacity_samples == 0 || capacity_samples > MAX_SHMEM_RING_SAMPLES {
            return Err(MeetingError::InvalidConfig {
                field: "ShmemAudioRing::capacity_samples",
                reason: format!(
                    "capacity {capacity_samples} must be in 1..={MAX_SHMEM_RING_SAMPLES}"
                ),
            });
        }
        if sample_rate_hz == 0 {
            return Err(MeetingError::InvalidConfig {
                field: "ShmemAudioRing::sample_rate_hz",
                reason: "sample_rate_hz must be non-zero".to_owned(),
            });
        }

        // SAFETY: `sysconf(_SC_PAGESIZE)` is a pure read-only POSIX query.
        let raw_page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_size = if raw_page > 0 {
            raw_page as usize
        } else {
            16_384 // Apple Silicon default 16 KiB VM page
        };

        let header_bytes = size_of::<ShmemRingHeader>();
        let payload_bytes = capacity_samples.checked_mul(size_of::<f32>()).ok_or(
            MeetingError::ArithmeticOverflow {
                context: "ShmemAudioRing payload_bytes",
            },
        )?;
        let total_unaligned =
            header_bytes
                .checked_add(payload_bytes)
                .ok_or(MeetingError::ArithmeticOverflow {
                    context: "ShmemAudioRing total_unaligned",
                })?;
        let mapped_len = total_unaligned
            .checked_add(page_size - 1)
            .map(|n| (n / page_size) * page_size)
            .ok_or(MeetingError::ArithmeticOverflow {
                context: "ShmemAudioRing page align",
            })?;

        // SAFETY: Standard anonymous shared-memory `mmap` suitable for `xpc_shmem_create`;
        // checked immediately against `MAP_FAILED` and null before dereferencing.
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
        if raw_ptr == libc::MAP_FAILED || raw_ptr.is_null() {
            return Err(MeetingError::SharedMemory {
                operation: "mmap",
                detail: std::io::Error::last_os_error().to_string(),
            });
        }

        let base_ptr =
            NonNull::new(raw_ptr.cast::<u8>()).ok_or_else(|| MeetingError::SharedMemory {
                operation: "mmap",
                detail: "mmap returned null pointer".to_owned(),
            })?;

        // SAFETY: `base_ptr` is page-aligned (alignment >= 4096 >= align_of::<ShmemRingHeader>())
        // and `mapped_len >= size_of::<ShmemRingHeader>() + payload_bytes`.
        unsafe {
            let header = base_ptr.as_ptr().cast::<ShmemRingHeader>();
            header.write(ShmemRingHeader {
                magic: SHMEM_RING_MAGIC,
                version: SHMEM_RING_VERSION,
                sample_rate_hz,
                _reserved: 0,
                capacity_samples,
                write_pos: AtomicUsize::new(0),
                read_pos: AtomicUsize::new(0),
                latest_host_time: AtomicU64::new(0),
                dropped_samples: AtomicU64::new(0),
            });
        }

        Ok(Self {
            base_ptr,
            mapped_len,
            capacity_samples,
            sample_rate_hz,
            is_running_output: Arc::new(AtomicBool::new(false)),
            output_transport,
        })
    }

    /// Raw page-aligned base pointer and byte length for passing to `xpc_shmem_create(ptr, len)`.
    #[must_use]
    pub fn as_xpc_shmem_region(&self) -> (*mut c_void, usize) {
        (self.base_ptr.as_ptr().cast::<c_void>(), self.mapped_len)
    }

    /// Returns the shared handle controlling the `any_tapped_process_running_output` flag.
    #[must_use]
    pub fn running_output_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.is_running_output)
    }

    /// Writes mono `f32` samples and their `mHostTime` anchor into the SPSC shared-memory ring
    /// wait-free, returning the number of samples written.
    pub fn push_chunk(&self, samples: &[f32], host_time: u64) -> usize {
        if samples.is_empty() {
            return 0;
        }
        let header = self.header();
        let cap = self.capacity_samples;
        let write_pos = header.write_pos.load(Ordering::Relaxed);
        let read_pos = header.read_pos.load(Ordering::Acquire);
        let used = write_pos.wrapping_sub(read_pos);
        let free = cap.saturating_sub(used);
        let to_write = free.min(samples.len());
        let dropped = samples.len() - to_write;
        if dropped > 0 {
            header
                .dropped_samples
                .fetch_add(dropped as u64, Ordering::Relaxed);
        }
        if to_write == 0 {
            return 0;
        }

        let payload = self.payload_ptr();
        for (i, &sample) in samples[..to_write].iter().enumerate() {
            let slot = (write_pos.wrapping_add(i)) % cap;
            // SAFETY: `slot < self.capacity_samples` and SPSC producer exclusively writes
            // slots in `[write_pos, write_pos + to_write)` before releasing `write_pos`.
            unsafe {
                payload.add(slot).write(sample);
            }
        }
        header.latest_host_time.store(host_time, Ordering::Relaxed);
        header
            .write_pos
            .store(write_pos.wrapping_add(to_write), Ordering::Release);
        to_write
    }

    /// Drains up to `dst.len()` samples from the shared-memory ring, returning `(count, host_time)`.
    pub fn pop_chunk(&self, dst: &mut [f32]) -> Option<(usize, u64)> {
        if dst.is_empty() {
            return None;
        }
        let header = self.header();
        let cap = self.capacity_samples;
        let read_pos = header.read_pos.load(Ordering::Relaxed);
        let write_pos = header.write_pos.load(Ordering::Acquire);
        let available = write_pos.wrapping_sub(read_pos).min(cap);
        let to_read = available.min(dst.len());
        if to_read == 0 {
            return None;
        }

        let host_time = header.latest_host_time.load(Ordering::Relaxed);
        let payload = self.payload_ptr();
        for (i, out_slot) in dst[..to_read].iter_mut().enumerate() {
            let slot = (read_pos.wrapping_add(i)) % cap;
            // SAFETY: `slot < self.capacity_samples` and producer released these slots via `write_pos`.
            *out_slot = unsafe { payload.add(slot).read() };
        }
        header
            .read_pos
            .store(read_pos.wrapping_add(to_read), Ordering::Release);
        Some((to_read, host_time))
    }

    /// Total overflow samples dropped when consumer lagged producer.
    #[must_use]
    pub fn dropped_samples(&self) -> u64 {
        self.header().dropped_samples.load(Ordering::Relaxed)
    }

    /// Volatile-zeroes the entire mapped PCM payload and header in RAM.
    pub fn wipe_ram(&mut self) {
        // SAFETY: `self.base_ptr` is uniquely owned across `mapped_len` bytes of read/write RAM.
        unsafe {
            let slice = std::slice::from_raw_parts_mut(self.base_ptr.as_ptr(), self.mapped_len);
            for byte in slice {
                std::ptr::write_volatile(byte, 0);
            }
        }
    }

    #[inline]
    fn header(&self) -> &ShmemRingHeader {
        // SAFETY: `base_ptr` is page-aligned and initialized with a valid `ShmemRingHeader`.
        unsafe { &*self.base_ptr.as_ptr().cast::<ShmemRingHeader>() }
    }

    #[inline]
    fn payload_ptr(&self) -> *mut f32 {
        // SAFETY: `ShmemRingHeader` is 64-byte aligned (`align(64)`), so `base_ptr + size_of::<ShmemRingHeader>()`
        // is 64-byte aligned (>= 4-byte `f32` alignment) and within `mapped_len`.
        unsafe {
            self.base_ptr
                .as_ptr()
                .add(size_of::<ShmemRingHeader>())
                .cast::<f32>()
        }
    }
}

impl AudioTapSource for ShmemAudioRing {
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>> {
        Ok(self.pop_chunk(dst))
    }

    fn any_tapped_process_running_output(&self) -> MeetingResult<bool> {
        Ok(self.is_running_output.load(Ordering::Acquire))
    }

    fn active_output_transport(&self) -> MeetingResult<TransportType> {
        Ok(self.output_transport)
    }

    fn stop(&mut self) -> MeetingResult<()> {
        self.wipe_ram();
        Ok(())
    }
}

impl Drop for ShmemAudioRing {
    fn drop(&mut self) {
        self.wipe_ram();
        // SAFETY: `self.base_ptr` and `self.mapped_len` are the exact pointer and length
        // returned by `libc::mmap` in `ShmemAudioRing::new`.
        unsafe {
            let _ = libc::munmap(self.base_ptr.as_ptr().cast::<c_void>(), self.mapped_len);
        }
    }
}

// ============================================================================
// Headless deterministic fixtures for CI testing without audio hardware
// ============================================================================

/// Scripted PCM chunk carrying mono `f32` samples, `mHostTime` anchor, and optional output state.
#[derive(Clone)]
pub struct FixtureAudioChunk {
    /// Mono PCM samples at the fixture's sample rate.
    pub samples: Zeroizing<Vec<f32>>,
    /// Raw Mach `mHostTime` anchor of the first sample in `samples`.
    pub host_time: u64,
    /// Optional override for `kAudioProcessPropertyIsRunningOutput` during this chunk (`Ch1`).
    pub is_running_output: Option<bool>,
}

impl FixtureAudioChunk {
    /// Creates a scripted chunk with `samples` and `host_time`.
    #[must_use]
    pub fn new(samples: Vec<f32>, host_time: u64) -> Self {
        Self {
            samples: Zeroizing::new(samples),
            host_time,
            is_running_output: None,
        }
    }

    /// Sets the simulated `kAudioProcessPropertyIsRunningOutput` state for this chunk.
    #[must_use]
    pub fn with_running_output(mut self, running: bool) -> Self {
        self.is_running_output = Some(running);
        self
    }
}

/// Deterministic headless [`AudioTapSource`] for CI tests without CoreAudio hardware.
pub struct FixtureTapSource {
    sample_rate_hz: u32,
    chunks: VecDeque<FixtureAudioChunk>,
    running_output: bool,
    output_transport: TransportType,
    stopped: bool,
}

impl FixtureTapSource {
    /// Creates a headless `Ch1 (Others)` fixture tap source.
    #[must_use]
    pub fn new(
        sample_rate_hz: u32,
        chunks: impl IntoIterator<Item = FixtureAudioChunk>,
        output_transport: TransportType,
    ) -> Self {
        Self {
            sample_rate_hz,
            chunks: chunks.into_iter().collect(),
            running_output: false,
            output_transport,
            stopped: false,
        }
    }

    /// Sets initial `kAudioProcessPropertyIsRunningOutput` state.
    #[must_use]
    pub fn with_running_output(mut self, running: bool) -> Self {
        self.running_output = running;
        self
    }

    /// Returns `true` if [`AudioTapSource::stop`] was called.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }
}

impl AudioTapSource for FixtureTapSource {
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>> {
        let Some(mut front) = self.chunks.pop_front() else {
            return Ok(None);
        };
        if let Some(running) = front.is_running_output {
            self.running_output = running;
        }
        let n = front.samples.len().min(dst.len());
        dst[..n].copy_from_slice(&front.samples[..n]);
        let ht = front.host_time;
        if n < front.samples.len() {
            let remainder = front.samples[n..].to_vec();
            front.samples = Zeroizing::new(remainder);
            self.chunks.push_front(front);
        }
        Ok(Some((n, ht)))
    }

    fn any_tapped_process_running_output(&self) -> MeetingResult<bool> {
        Ok(self.running_output)
    }

    fn active_output_transport(&self) -> MeetingResult<TransportType> {
        Ok(self.output_transport)
    }

    fn stop(&mut self) -> MeetingResult<()> {
        self.stopped = true;
        self.chunks.clear();
        Ok(())
    }
}

/// Deterministic headless [`MicAudioSource`] for `Ch0 (Me)` CI tests without mic hardware.
pub struct FixtureMicSource {
    sample_rate_hz: u32,
    chunks: VecDeque<FixtureAudioChunk>,
    stopped: bool,
}

impl FixtureMicSource {
    /// Creates a headless `Ch0 (Me)` fixture microphone source.
    #[must_use]
    pub fn new(sample_rate_hz: u32, chunks: impl IntoIterator<Item = FixtureAudioChunk>) -> Self {
        Self {
            sample_rate_hz,
            chunks: chunks.into_iter().collect(),
            stopped: false,
        }
    }

    /// Returns `true` if [`MicAudioSource::stop`] was called.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }
}

impl MicAudioSource for FixtureMicSource {
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>> {
        let Some(mut front) = self.chunks.pop_front() else {
            return Ok(None);
        };
        let n = front.samples.len().min(dst.len());
        dst[..n].copy_from_slice(&front.samples[..n]);
        let ht = front.host_time;
        if n < front.samples.len() {
            let remainder = front.samples[n..].to_vec();
            front.samples = Zeroizing::new(remainder);
            self.chunks.push_front(front);
        }
        Ok(Some((n, ht)))
    }

    fn stop(&mut self) -> MeetingResult<()> {
        self.stopped = true;
        self.chunks.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    #[derive(Clone, Default)]
    struct RecordingTapOps {
        steps: Arc<Mutex<Vec<TapTeardownStep>>>,
        fail_on: Option<TapTeardownStep>,
    }

    impl TapTeardownOps for RecordingTapOps {
        fn stop_device(&mut self, _dev: AudioObjectID) -> MeetingResult<()> {
            if let Ok(mut log) = self.steps.lock() {
                log.push(TapTeardownStep::StopDevice);
            }
            if self.fail_on == Some(TapTeardownStep::StopDevice) {
                return Err(MeetingError::CoreAudio {
                    operation: "AudioDeviceStop",
                    status: -1,
                });
            }
            Ok(())
        }

        fn destroy_io_proc(&mut self, _dev: AudioObjectID) -> MeetingResult<()> {
            if let Ok(mut log) = self.steps.lock() {
                log.push(TapTeardownStep::DestroyIoProc);
            }
            Ok(())
        }

        fn destroy_aggregate_device(&mut self, _dev: AudioObjectID) -> MeetingResult<()> {
            if let Ok(mut log) = self.steps.lock() {
                log.push(TapTeardownStep::DestroyAggregateDevice);
            }
            Ok(())
        }

        fn destroy_process_tap(&mut self, _tap: AudioObjectID) -> MeetingResult<()> {
            if let Ok(mut log) = self.steps.lock() {
                log.push(TapTeardownStep::DestroyProcessTap);
            }
            Ok(())
        }
    }

    #[test]
    fn lifecycle_guard_tears_down_in_exact_reverse_order_on_stop_drop_and_partial_init()
    -> MeetingResult<()> {
        // 1. Full started tap -> Drop runs exact 4-step reverse teardown.
        let steps = Arc::new(Mutex::new(Vec::new()));
        {
            let mut guard = TapLifecycleGuard::new(RecordingTapOps {
                steps: Arc::clone(&steps),
                fail_on: None,
            });
            guard.set_tap_id(10);
            guard.set_aggregate_device_id(20);
            guard.set_io_proc_registered();
            guard.set_device_started();
        }
        let recorded = steps
            .lock()
            .map_err(|_| MeetingError::LockPoisoned { context: "test" })?
            .clone();
        assert_eq!(
            recorded,
            vec![
                TapTeardownStep::StopDevice,
                TapTeardownStep::DestroyIoProc,
                TapTeardownStep::DestroyAggregateDevice,
                TapTeardownStep::DestroyProcessTap,
            ]
        );

        // 2. Partial init (failed before IOProc registration) -> only destroys aggregate + tap.
        let partial_steps = Arc::new(Mutex::new(Vec::new()));
        {
            let mut guard = TapLifecycleGuard::new(RecordingTapOps {
                steps: Arc::clone(&partial_steps),
                fail_on: None,
            });
            guard.set_tap_id(10);
            guard.set_aggregate_device_id(20);
        }
        let recorded_partial = partial_steps
            .lock()
            .map_err(|_| MeetingError::LockPoisoned { context: "test" })?
            .clone();
        assert_eq!(
            recorded_partial,
            vec![
                TapTeardownStep::DestroyAggregateDevice,
                TapTeardownStep::DestroyProcessTap,
            ]
        );

        // 3. Even if `AudioDeviceStop` returns an error, all remaining cleanup steps still run!
        let err_steps = Arc::new(Mutex::new(Vec::new()));
        let mut guard = TapLifecycleGuard::new(RecordingTapOps {
            steps: Arc::clone(&err_steps),
            fail_on: Some(TapTeardownStep::StopDevice),
        });
        guard.set_tap_id(10);
        guard.set_aggregate_device_id(20);
        guard.set_io_proc_registered();
        guard.set_device_started();
        assert!(guard.teardown().is_err());
        let recorded_err = err_steps
            .lock()
            .map_err(|_| MeetingError::LockPoisoned { context: "test" })?
            .clone();
        assert_eq!(
            recorded_err,
            vec![
                TapTeardownStep::StopDevice,
                TapTeardownStep::DestroyIoProc,
                TapTeardownStep::DestroyAggregateDevice,
                TapTeardownStep::DestroyProcessTap,
            ]
        );
        Ok(())
    }

    #[test]
    fn aggregate_device_spec_enforces_tap_only_private_no_subdevices_high_quality_drift()
    -> MeetingResult<()> {
        let spec = TapAggregateDeviceSpec::for_tap_uid(
            "OwO Speak Process Tap",
            "dev.constdecimalserrno.owo-speak.tap.test-uid",
            "tap-uid-1234",
        )?;
        assert_eq!(spec.is_private, 1);
        assert_eq!(spec.is_stacked, 0);
        assert_eq!(spec.tap_auto_start, 0);
        assert_eq!(spec.sub_tap_drift_compensation, 1);
        assert_eq!(
            spec.sub_tap_drift_quality,
            kAudioAggregateDriftCompensationHighQuality as i32
        );

        // Materialize real CoreFoundation CFDictionary on macOS and verify entry count == 6
        // (name, uid, private, stacked, tapautostart, taps — explicitly NO subdevices).
        let cf_dict = spec.to_cf_dictionary();
        assert_eq!(cf_dict.count(), 6);
        Ok(())
    }

    #[test]
    fn catap_description_configures_mono_private_unmuted_global_exclude_self() -> MeetingResult<()>
    {
        let desc = build_catap_description(&TapMode::default(), Some(42))?;
        // SAFETY: Reading standard macOS 14.2+ `CATapDescription` getters on our retained object.
        unsafe {
            assert!(desc.isMono());
            assert!(desc.isPrivate());
            assert!(desc.isExclusive());
            assert_eq!(desc.isMuted(), CATapMuteBehavior::Unmuted);
            assert_eq!(desc.processes().count(), 1);
        }

        // Per-App mode configures non-exclusive mono mixdown + macOS 26 bundleIDs when available.
        let per_app_mode = TapMode::PerApp {
            target_bundle_ids: vec![
                "us.zoom.xos".to_owned(),
                "com.tinyspeck.slackmacgap".to_owned(),
            ],
            enable_macos26_process_restore: true,
        };
        let per_app_desc = build_catap_description(&per_app_mode, Some(42))?;
        // SAFETY: Standard macOS 14.2+ `CATapDescription` getters; macOS 26 getters guarded by `respondsToSelector:`.
        unsafe {
            assert!(per_app_desc.isMono());
            assert!(per_app_desc.isPrivate());
            assert!(!per_app_desc.isExclusive());
            assert_eq!(per_app_desc.isMuted(), CATapMuteBehavior::Unmuted);
            if per_app_desc.respondsToSelector(sel!(bundleIDs)) {
                assert_eq!(per_app_desc.bundleIDs().count(), 2);
            }
            if per_app_desc.respondsToSelector(sel!(isProcessRestoreEnabled)) {
                assert!(per_app_desc.isProcessRestoreEnabled());
            }
        }
        Ok(())
    }

    #[test]
    fn shmem_audio_ring_round_trips_pcm_and_host_time_with_page_alignment() -> MeetingResult<()> {
        let mut ring = ShmemAudioRing::new(1_024, 16_000, TransportType::BuiltIn)?;
        let (ptr, len) = ring.as_xpc_shmem_region();
        assert!(!ptr.is_null());
        assert_eq!(
            (ptr as usize) % 4_096,
            0,
            "xpc_shmem region must be page-aligned"
        );
        assert!(len >= 1_024 * size_of::<f32>() + size_of::<ShmemRingHeader>());

        let input: Vec<f32> = (0..256).map(|i| (i as f32) * 0.001).collect();
        assert_eq!(ring.push_chunk(&input, 987_654_321), 256);

        let mut output = vec![0.0_f32; 256];
        let popped = ring.drain_chunk(&mut output)?;
        assert_eq!(popped, Some((256, 987_654_321)));
        assert_eq!(output, input);
        assert_eq!(ring.dropped_samples(), 0);

        ring.stop()?;
        assert_eq!(ring.drain_chunk(&mut output)?, None);
        Ok(())
    }

    #[test]
    fn process_running_output_matcher_respects_exclude_self_and_per_app_filters() {
        let procs = vec![
            AudioProcessInfo {
                object_id: 100,
                bundle_id: Some("dev.constdecimalserrno.owo-speak".to_owned()),
                is_running_output: true,
            },
            AudioProcessInfo {
                object_id: 200,
                bundle_id: Some("com.spotify.client".to_owned()),
                is_running_output: true,
            },
            AudioProcessInfo {
                object_id: 300,
                bundle_id: Some("us.zoom.xos".to_owned()),
                is_running_output: false,
            },
        ];

        // GlobalExcludeSelf excluding Spotify: self (100) is excluded, Spotify (200) is excluded,
        // Zoom (300) is silent -> returns false.
        let mode_excl = TapMode::GlobalExcludeSelf {
            exclude_bundle_ids: vec!["com.spotify.client".to_owned()],
        };
        assert!(!any_matching_process_running_output(
            &procs,
            &mode_excl,
            Some(100)
        ));

        // GlobalExcludeSelf with no extra exclusions: Spotify (200) is outputting -> returns true.
        assert!(any_matching_process_running_output(
            &procs,
            &TapMode::default(),
            Some(100)
        ));

        // PerApp targeting Zoom: Zoom is not outputting -> returns false.
        let mode_zoom = TapMode::PerApp {
            target_bundle_ids: vec!["us.zoom.xos".to_owned()],
            enable_macos26_process_restore: true,
        };
        assert!(!any_matching_process_running_output(
            &procs,
            &mode_zoom,
            Some(100)
        ));
    }
}
