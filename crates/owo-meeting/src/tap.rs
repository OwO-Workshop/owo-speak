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
use std::mem::{align_of, size_of};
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
    kAudioProcessPropertyBundleID, kAudioProcessPropertyIsRunningInput,
    kAudioProcessPropertyIsRunningOutput, kAudioProcessPropertyPID,
    kAudioSubTapDriftCompensationKey, kAudioSubTapDriftCompensationQualityKey, kAudioSubTapUIDKey,
    kAudioTapPropertyFormat, kAudioTapPropertyUID,
};
use objc2_core_audio_types::{
    AudioBufferList, AudioStreamBasicDescription, AudioTimeStamp, kAudioFormatFlagIsFloat,
    kAudioFormatLinearPCM,
};
use objc2_core_foundation::{CFArray, CFDictionary, CFNumber, CFRetained, CFString, CFType};
use objc2_foundation::{NSArray, NSNumber, NSObjectProtocol, NSString, NSUUID};
use owo_audio::{
    AudioTransferConsumer, AudioTransferProducer, AudioTransferRing,
    DEFAULT_TRANSFER_RING_CAPACITY, HostTimeAnchor, HostTimeBase, TransportType, extract_host_time,
};
use zeroize::Zeroizing;

use crate::config::TapMode;
use crate::error::{MeetingError, MeetingResult};

/// CoreAudio `kAudioHardwareNoError` status (`0`).
const AUDIO_NO_ERROR: i32 = 0;

/// CoreFoundation UTF-8 string encoding (`kCFStringEncodingUTF8`).
const CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

/// Default page-aligned shared-memory ring sample capacity (`2 s` @ `16 kHz` = `32,000` `f32` = 128 KiB).
pub const DEFAULT_SHMEM_RING_SAMPLES: usize = 32_000;

/// Hard cap on `ShmemAudioRing` capacity (`10 s` @ `48 kHz` = `480,000` `f32`).
pub const MAX_SHMEM_RING_SAMPLES: usize = 480_000;

/// Fixed SPSC host-time anchor ring slots embedded inside [`ShmemRingHeader`].
///
/// One anchor per pushed chunk; when the ring is full a chunk's anchor is skipped and the
/// consumer interpolates from the last one it saw.
const SHMEM_ANCHOR_SLOTS: usize = 32;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    /// Copies `the_string` into `buffer` as a NUL-terminated C string in `encoding`; returns
    /// non-zero on success, zero if it does not fit or cannot be converted.
    fn CFStringGetCString(
        the_string: *const c_void,
        buffer: *mut libc::c_char,
        buffer_size: isize,
        encoding: u32,
    ) -> u8;
    /// Releases one retain on a CoreFoundation object.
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

    /// Total samples the producer dropped because the ring was full; `0` for sources that
    /// cannot drop.
    fn dropped_samples(&self) -> u64 {
        0
    }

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

    /// Total samples the microphone producer dropped because its ring was full; `0` for sources
    /// that cannot drop.
    fn dropped_samples(&self) -> u64 {
        0
    }

    /// Stops microphone capture and wipes any transfer scratch state.
    fn stop(&mut self) -> MeetingResult<()>;
}

/// Snapshot of a CoreAudio audio-producing process discovered via `kAudioHardwarePropertyProcessObjectList`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioProcessInfo {
    /// CoreAudio process `AudioObjectID`.
    pub object_id: AudioObjectID,
    /// POSIX process identifier (`kAudioProcessPropertyPID`), or `0` if unavailable.
    pub pid: i32,
    /// macOS bundle identifier (`kAudioProcessPropertyBundleID`), if present.
    pub bundle_id: Option<String>,
    /// Whether `kAudioProcessPropertyIsRunningInput` currently reports non-zero.
    pub is_running_input: bool,
    /// Whether `kAudioProcessPropertyIsRunningOutput` currently reports non-zero.
    pub is_running_output: bool,
}

/// Verified immutable parameters of the tap-only private Aggregate Device created for `Ch1 (Others)`.
#[derive(Debug, Clone, PartialEq, Eq)]
///
/// Fields are private and fixed by [`Self::for_tap_uid`], so no other shape can be built.
pub struct TapAggregateDeviceSpec {
    /// Human-readable device name (`kAudioAggregateDeviceNameKey`).
    name: String,
    /// Unique device UID (`kAudioAggregateDeviceUIDKey`).
    uid: String,
    /// UID of the process tap that is the device's only member.
    tap_uid: String,
    /// `kAudioAggregateDeviceIsPrivateKey`: always `1`, so the device is hidden from other apps.
    is_private: i32,
    /// `kAudioAggregateDeviceIsStackedKey`: always `0`.
    is_stacked: i32,
    /// `kAudioAggregateDeviceTapAutoStartKey`: always `0`.
    tap_auto_start: i32,
    /// `kAudioSubTapDriftCompensationKey`: always `1`.
    sub_tap_drift_compensation: i32,
    /// `kAudioSubTapDriftCompensationQualityKey`: always high quality.
    sub_tap_drift_quality: i32,
}

impl TapAggregateDeviceSpec {
    /// Builds the canonical tap-only private Aggregate Device specification for `tap_uid`.
    ///
    /// Fails with [`MeetingError::InvalidConfig`] when any of the three strings is blank.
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

    /// Always `1` (`kAudioAggregateDeviceIsPrivateKey`).
    #[must_use]
    pub const fn is_private(&self) -> i32 {
        self.is_private
    }

    /// Always `0` (`kAudioAggregateDeviceIsStackedKey`).
    #[must_use]
    pub const fn is_stacked(&self) -> i32 {
        self.is_stacked
    }

    /// Always `0` (`kAudioAggregateDeviceTapAutoStartKey`) so IOProc ticks from `t = 0`.
    #[must_use]
    pub const fn tap_auto_start(&self) -> i32 {
        self.tap_auto_start
    }

    /// Always `1` (`kAudioSubTapDriftCompensationKey`).
    #[must_use]
    pub const fn sub_tap_drift_compensation(&self) -> i32 {
        self.sub_tap_drift_compensation
    }

    /// Always `kAudioAggregateDriftCompensationHighQuality` (`0x60`).
    #[must_use]
    pub const fn sub_tap_drift_quality(&self) -> i32 {
        self.sub_tap_drift_quality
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

        // SAFETY: The type parameters are compile-time only; `CFDictionary<CFString, CFType>` and
        // `CFDictionary` are the same `CFDictionaryRef` at runtime, so the cast keeps the object.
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
///
/// Only the steps whose resource was recorded as created run, so a partial `open` unwinds
/// exactly what it built. Drop tears down too, logging (not returning) any error.
pub struct TapLifecycleGuard<O: TapTeardownOps> {
    /// The teardown calls, real or recording.
    ops: O,
    /// The created process tap, if any; taken on teardown.
    tap_id: Option<AudioObjectID>,
    /// The created aggregate device, if any; taken on teardown.
    aggregate_device_id: Option<AudioObjectID>,
    /// Whether an IOProc is registered on the aggregate device.
    io_proc_registered: bool,
    /// Whether `AudioDeviceStart` succeeded.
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

    /// Returns a mutable reference to the underlying ops implementation.
    pub fn ops_mut(&mut self) -> &mut O {
        &mut self.ops
    }

    /// Executes deterministic reverse-order teardown, collecting the first error (if any)
    /// while still completing every remaining cleanup step so no CoreAudio object leaks.
    ///
    /// Each step's state is cleared before it runs, so a second call is a no-op even after an
    /// error. Returns the first step's error.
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
    /// Runs [`TapLifecycleGuard::teardown`]; an error goes to stderr, since `drop` cannot return it.
    fn drop(&mut self) {
        if let Err(err) = self.teardown() {
            eprintln!("owo-meeting: system audio tap teardown failed on drop: {err}");
        }
    }
}

/// Real CoreAudio HAL teardown ops owning the raw `AudioDeviceIOProcID` and heap-pinned
/// `TapIoProcContext` pointer reclaimed strictly AFTER `AudioDeviceDestroyIOProcID` succeeds.
struct CoreAudioTapOps {
    /// The registered IOProc handle; taken by `destroy_io_proc`.
    io_proc_id: Option<AudioDeviceIOProcID>,
    /// `Box::into_raw` of the IOProc's context, or null once reclaimed (or before `open` sets it).
    io_context_ptr: *mut TapIoProcContext,
    /// `true` while CoreAudio may still hold a registered IOProc pointing to `io_context_ptr`.
    /// Cleared only when `AudioDeviceDestroyIOProcID` returns `AUDIO_NO_ERROR`, preventing RT UAF.
    io_proc_live: bool,
}

// SAFETY: `CoreAudioTapOps` owns the unique `TapIoProcContext` allocation and only reclaims
// `io_context_ptr` on the owning thread strictly when `!self.io_proc_live`.
unsafe impl Send for CoreAudioTapOps {}

impl CoreAudioTapOps {
    /// Frees the IOProc context and nulls the pointer, but only once no IOProc can still run
    /// on it; otherwise does nothing (the context leaks rather than risk a use-after-free).
    fn reclaim_io_context_if_detached(&mut self) {
        if !self.io_proc_live && !self.io_context_ptr.is_null() {
            // SAFETY: `self.io_context_ptr` came from `Box::into_raw` in `CoreAudioProcessTap::open`
            // and `!self.io_proc_live` guarantees either `AudioDeviceCreateIOProcID` never succeeded
            // or `AudioDeviceDestroyIOProcID` returned `AUDIO_NO_ERROR` so CoreAudio's RT thread
            // cannot invoke `tap_hal_io_proc` again. The pointer is nulled right after, so it is
            // freed once.
            let _ = unsafe { Box::from_raw(self.io_context_ptr) };
            self.io_context_ptr = std::ptr::null_mut();
        }
    }
}

impl TapTeardownOps for CoreAudioTapOps {
    /// Sets the context's `stopped` flag (so a late IOProc call pushes nothing), then
    /// `AudioDeviceStop`. Fails with [`MeetingError::CoreAudio`] on a non-zero status.
    fn stop_device(&mut self, aggregate_device_id: AudioObjectID) -> MeetingResult<()> {
        if !self.io_context_ptr.is_null() {
            // SAFETY: a non-null `io_context_ptr` has not been reclaimed (reclaiming nulls it), so
            // it points to the live `Box` from `open`; `stopped` is atomic, so the IOProc reading
            // it concurrently is fine.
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

    /// `AudioDeviceDestroyIOProcID`, then frees the context if that succeeded.
    ///
    /// Fails with [`MeetingError::CoreAudio`] on a non-zero status, leaking the context on purpose.
    fn destroy_io_proc(&mut self, aggregate_device_id: AudioObjectID) -> MeetingResult<()> {
        let mut res = Ok(());
        if let Some(proc_id) = self.io_proc_id.take() {
            // SAFETY: `proc_id` matches the exact `AudioDeviceIOProcID` registered on `aggregate_device_id`.
            let status = unsafe { AudioDeviceDestroyIOProcID(aggregate_device_id, proc_id) };
            if status == AUDIO_NO_ERROR {
                self.io_proc_live = false;
            } else {
                // Keep `io_proc_live = true` so `io_context_ptr` is intentionally leaked rather
                // than risking a real-time thread Use-After-Free if CoreAudio still invokes it.
                res = Err(MeetingError::CoreAudio {
                    operation: "AudioDeviceDestroyIOProcID",
                    status,
                });
            }
        }
        self.reclaim_io_context_if_detached();
        res
    }

    /// Frees the context if detached, then `AudioHardwareDestroyAggregateDevice`.
    ///
    /// Fails with [`MeetingError::CoreAudio`] on a non-zero status.
    fn destroy_aggregate_device(
        &mut self,
        aggregate_device_id: AudioObjectID,
    ) -> MeetingResult<()> {
        self.reclaim_io_context_if_detached();
        // SAFETY: `aggregate_device_id` was created by `AudioHardwareCreateAggregateDevice`.
        let status = unsafe { AudioHardwareDestroyAggregateDevice(aggregate_device_id) };
        if status != AUDIO_NO_ERROR {
            return Err(MeetingError::CoreAudio {
                operation: "AudioHardwareDestroyAggregateDevice",
                status,
            });
        }
        Ok(())
    }

    /// Frees the context if detached, then `AudioHardwareDestroyProcessTap`.
    ///
    /// Fails with [`MeetingError::CoreAudio`] on a non-zero status.
    fn destroy_process_tap(&mut self, tap_id: AudioObjectID) -> MeetingResult<()> {
        self.reclaim_io_context_if_detached();
        // SAFETY: `tap_id` was created by `AudioHardwareCreateProcessTap`; the guard runs this step
        // after the aggregate-device step, so nothing still routes audio through the tap.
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
    /// Producer half of the ring the consumer drains in `drain_chunk`.
    producer: AudioTransferProducer,
}

/// Heap-pinned context passed as `in_client_data` to `AudioDeviceCreateIOProcID`.
struct TapIoProcContext {
    /// State only the IOProc thread touches while the IOProc is registered.
    rt: UnsafeCell<TapIoProcRtState>,
    /// Set by `stop_device` before `AudioDeviceStop`; the IOProc returns at once when set.
    stopped: AtomicBool,
}

/// Wait-free HAL IOProc callback receiving mono `f32` tap samples + `in_input_time.mHostTime`
/// and pushing them into the `rtrb` SPSC ring with zero heap allocations, locks, or logging.
///
/// Always returns `kAudioHardwareNoError`. Multichannel buffers are averaged to mono. A null
/// context, a stopped flag, or an empty, null, or misaligned buffer is skipped. Samples the full
/// ring cannot take are dropped and counted; [`AudioTapSource::dropped_samples`] reports them.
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
    // strictly after `AudioDeviceDestroyIOProcID` returns `AUDIO_NO_ERROR`.
    let ctx = unsafe { &*(in_client_data as *const TapIoProcContext) };
    if ctx.stopped.load(Ordering::Acquire) {
        return AUDIO_NO_ERROR;
    }

    // SAFETY: `in_input_time` is guaranteed non-null and initialized by CoreAudio HAL.
    let ts = unsafe { in_input_time.as_ref() };
    let (host_time, _) = extract_host_time(ts.mFlags, ts.mHostTime, || {
        // SAFETY: `AudioGetCurrentHostTime` is a pure lock-free Mach counter read.
        unsafe { AudioGetCurrentHostTime() }
    });

    // SAFETY: `in_input_data` points to an initialized CoreAudio `AudioBufferList`; we only
    // access `mBuffers[0]` (within the struct's declared 1-element field, avoiding VLA provenance UB).
    let abl = unsafe { in_input_data.as_ref() };
    if abl.mNumberBuffers == 0 {
        return AUDIO_NO_ERROR;
    }
    let first = &abl.mBuffers[0];
    if first.mData.is_null()
        || first.mDataByteSize == 0
        || !(first.mData as usize).is_multiple_of(align_of::<f32>())
    {
        return AUDIO_NO_ERROR;
    }

    let float_count = (first.mDataByteSize as usize) / size_of::<f32>();
    let channels = (first.mNumberChannels as usize).max(1);
    if float_count == 0 {
        return AUDIO_NO_ERROR;
    }

    // SAFETY: `CoreAudioProcessTap::open` validated 32-bit float Linear PCM, `first.mData` is
    // non-null and `align_of::<f32>()`-aligned, and CoreAudio guarantees `first.mDataByteSize`
    // readable bytes for the duration of this IOProc callback.
    let raw_samples = unsafe { std::slice::from_raw_parts(first.mData as *const f32, float_count) };

    // SAFETY: CoreAudio invokes a single HAL IOProc thread at a time per device, and the
    // supervisor thread never accesses `ctx.rt` until after `AudioDeviceDestroyIOProcID` succeeds.
    let rt = unsafe { &mut *ctx.rt.get() };

    if channels == 1 {
        rt.producer.push_chunk(raw_samples, host_time);
    } else {
        let inv = 1.0_f32 / (channels as f32);
        rt.producer
            .push_with(float_count / channels, host_time, |frame_idx| {
                let base = frame_idx * channels;
                raw_samples[base..base + channels].iter().sum::<f32>() * inv
            });
    }

    AUDIO_NO_ERROR
}

/// Live Apple Silicon Core Audio Process Tap (`Ch1: Others`) backed by a private tap-only
/// Aggregate Device, raw HAL IOProc, and wait-free `rtrb` SPSC ring.
///
/// Dropping it tears everything down in reverse order (see [`TapLifecycleGuard`]).
pub struct CoreAudioProcessTap {
    /// Owns the tap, aggregate device, and IOProc; tears them down on stop or drop.
    guard: TapLifecycleGuard<CoreAudioTapOps>,
    /// Consumer half of the IOProc's ring.
    consumer: AudioTransferConsumer,
    /// Tap's native sample rate, read once from `kAudioTapPropertyFormat` at open.
    sample_rate_hz: u32,
    /// Converts sample offsets to `mHostTime` ticks for chunk timestamps.
    timebase: HostTimeBase,
    /// Which processes are tapped; reused to filter the running-output check.
    tap_mode: TapMode,
    /// This process's CoreAudio object, excluded from the tap and the running-output check;
    /// `None` if the PID lookup failed.
    self_process_object: Option<AudioObjectID>,
}

impl CoreAudioProcessTap {
    /// Opens and starts a native macOS Core Audio Process Tap configured by `tap_mode`.
    ///
    /// Configures `CATapDescription` (mono, `privateTap = true`, `CATapUnmuted`), validates
    /// 32-bit float Linear PCM tap format, creates a tap-only private Aggregate Device
    /// (`private = 1`, `stacked = 0`, `tapautostart = 0`, high-quality drift compensation),
    /// and starts a raw HAL IOProc into an `rtrb` SPSC ring.
    ///
    /// Fails with [`MeetingError::InvalidConfig`] on a bad `tap_mode`, or
    /// [`MeetingError::CoreAudio`] when any CoreAudio step fails or the tap format is not 32-bit
    /// float Linear PCM; everything created before the failure is torn down.
    pub fn open(tap_mode: TapMode) -> MeetingResult<Self> {
        tap_mode.validate()?;

        let self_pid = std::process::id() as i32;
        let self_process_object = translate_pid_to_process_object(self_pid).ok();
        let description = build_catap_description(&tap_mode, self_process_object)?;

        let mut guard = TapLifecycleGuard::new(CoreAudioTapOps {
            io_proc_id: None,
            io_context_ptr: std::ptr::null_mut(),
            io_proc_live: false,
        });

        let mut tap_id: AudioObjectID = kAudioObjectUnknown;
        // SAFETY: `description` is a valid initialized `CATapDescription`; `tap_id` is a valid
        // writable stack local.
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
        validate_tap_pcm_format(&tap_format)?;
        let sample_rate_hz = tap_format.mSampleRate.round() as u32;

        let agg_uuid = NSUUID::UUID().UUIDString().to_string();
        let agg_spec = TapAggregateDeviceSpec::for_tap_uid(
            "OwO Speak Process Tap",
            format!("dev.constdecimalserrno.owo-speak.tap.{agg_uuid}"),
            tap_uid,
        )?;
        let agg_dict = agg_spec.to_cf_dictionary();

        let mut agg_dev_id: AudioObjectID = kAudioObjectUnknown;
        // SAFETY: `agg_dict` is a valid `CFDictionary` built with CoreAudio's aggregate device
        // schema; `agg_dev_id` is a valid writable stack local.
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
            rt: UnsafeCell::new(TapIoProcRtState { producer }),
            stopped: AtomicBool::new(false),
        });
        let io_ctx_ptr = Box::into_raw(io_ctx);
        guard.ops_mut().io_context_ptr = io_ctx_ptr;

        let mut io_proc_id: AudioDeviceIOProcID = None;
        // SAFETY: `tap_hal_io_proc` has the `AudioDeviceIOProc` ABI and only touches
        // `io_ctx_ptr`, which the guard's ops free only after `AudioDeviceDestroyIOProcID`
        // succeeds.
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
        guard.ops_mut().io_proc_live = true;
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
            timebase: HostTimeBase::system(),
            tap_mode,
            self_process_object,
        })
    }
}

impl AudioTapSource for CoreAudioProcessTap {
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Pops up to `dst.len()` samples; the start time is interpolated from the ring's latest
    /// host-time anchor. Fails when the tick conversion overflows.
    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>> {
        if dst.is_empty() {
            return Ok(None);
        }
        let chunk_start_index = self.consumer.consumed_samples();
        let (read, anchor) = self.consumer.pop_chunk(dst);
        if read == 0 {
            return Ok(None);
        }
        let host_time = interpolate_chunk_start_host_time(
            chunk_start_index,
            anchor,
            self.sample_rate_hz,
            self.timebase,
        )?;
        Ok(Some((read, host_time)))
    }

    /// Re-lists CoreAudio processes and applies [`any_matching_process_running_output`].
    ///
    /// Fails when the process list cannot be read.
    fn any_tapped_process_running_output(&self) -> MeetingResult<bool> {
        let processes = list_audio_processes()?;
        Ok(any_matching_process_running_output(
            &processes,
            &self.tap_mode,
            self.self_process_object,
        ))
    }

    /// Queries the live default output device; see [`query_default_output_transport`].
    fn active_output_transport(&self) -> MeetingResult<TransportType> {
        query_default_output_transport()
    }

    /// Reads the IOProc ring's overflow counter.
    fn dropped_samples(&self) -> u64 {
        self.consumer.stats().dropped_samples()
    }

    /// Tears the tap down in reverse order; see [`TapLifecycleGuard::teardown`].
    fn stop(&mut self) -> MeetingResult<()> {
        self.guard.teardown()
    }
}

/// Interpolates the exact `mHostTime` of `chunk_start_index` from an observed [`HostTimeAnchor`].
///
/// Works on either side of the anchor (saturating). With no anchor yet, returns the current
/// host time. Fails when the tick conversion overflows.
fn interpolate_chunk_start_host_time(
    chunk_start_index: u64,
    anchor: Option<HostTimeAnchor>,
    sample_rate_hz: u32,
    timebase: HostTimeBase,
) -> MeetingResult<u64> {
    let Some(anchor) = anchor else {
        // SAFETY: `AudioGetCurrentHostTime` takes no arguments and only reads the Mach clock.
        return Ok(unsafe { AudioGetCurrentHostTime() });
    };
    if chunk_start_index >= anchor.sample_index {
        let delta_samples = chunk_start_index - anchor.sample_index;
        let delta_ticks = timebase.samples_to_ticks(delta_samples, sample_rate_hz)?;
        Ok(anchor.host_time.saturating_add(delta_ticks))
    } else {
        let delta_samples = anchor.sample_index - chunk_start_index;
        let delta_ticks = timebase.samples_to_ticks(delta_samples, sample_rate_hz)?;
        Ok(anchor.host_time.saturating_sub(delta_ticks))
    }
}

/// Validates that CoreAudio's tap stream format is 32-bit float Linear PCM at a valid sample rate.
///
/// The rate must be finite and in 8-192 kHz. Fails with [`MeetingError::CoreAudio`] status `-50`
/// (`kAudio_ParamError`), since the IOProc reads the buffer as `f32` and would misread anything else.
fn validate_tap_pcm_format(format: &AudioStreamBasicDescription) -> MeetingResult<()> {
    let is_lpcm = format.mFormatID == kAudioFormatLinearPCM;
    let is_float = (format.mFormatFlags & kAudioFormatFlagIsFloat) != 0;
    let is_32bit = format.mBitsPerChannel == 32;
    let valid_rate = format.mSampleRate.is_finite()
        && format.mSampleRate >= 8_000.0
        && format.mSampleRate <= 192_000.0;
    if !is_lpcm || !is_float || !is_32bit || !valid_rate {
        return Err(MeetingError::CoreAudio {
            operation: "validate_tap_pcm_format(expected 32-bit float Linear PCM)",
            status: -50,
        });
    }
    Ok(())
}

/// Pure predicate checking whether any process targeted by `tap_mode` currently reports
/// `kAudioProcessPropertyIsRunningOutput == 1`.
///
/// `self_process_object` never counts. Global mode counts any process not in
/// `exclude_bundle_ids` (one with no bundle id counts); per-app mode counts only processes whose
/// bundle id is a target. Bundle ids compare ASCII case-insensitively.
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
///
/// Per-app mode taps only processes running now. Fails with [`MeetingError::InvalidConfig`] on a
/// bad `tap_mode`, or [`MeetingError::CoreAudio`] when the process list is needed and unreadable.
pub fn build_catap_description(
    tap_mode: &TapMode,
    self_process_object: Option<AudioObjectID>,
) -> MeetingResult<Retained<CATapDescription>> {
    tap_mode.validate()?;

    let desc = match tap_mode {
        TapMode::GlobalExcludeSelf { exclude_bundle_ids } => {
            let mut exclude_ids: Vec<AudioObjectID> = Vec::new();
            if let Some(self_id) = self_process_object {
                exclude_ids.push(self_id);
            }
            if !exclude_bundle_ids.is_empty() {
                let processes = list_audio_processes()?;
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
            let processes = list_audio_processes()?;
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

            // SAFETY: Guarded by `respondsToSelector:` so macOS 14/15 never sends an unrecognized selector.
            unsafe {
                if desc.respondsToSelector(sel!(setBundleIDs:)) {
                    let ns_bundle_ids: Vec<Retained<NSString>> = target_bundle_ids
                        .iter()
                        .map(|id| NSString::from_str(id))
                        .collect();
                    let ns_bundle_array = NSArray::from_retained_slice(&ns_bundle_ids);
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
///
/// Fails with [`MeetingError::CoreAudio`] on a non-zero status or when the PID has no audio
/// process object.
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
/// reading each process's PID (`kAudioProcessPropertyPID`), bundle ID
/// (`kAudioProcessPropertyBundleID`), active input flag (`kAudioProcessPropertyIsRunningInput`),
/// and active output flag (`kAudioProcessPropertyIsRunningOutput`).
///
/// A process whose PID, bundle id, input flag, or output flag cannot be read gets `0` / `None` /
/// `false`. Fails with [`MeetingError::CoreAudio`] when the list itself cannot be read.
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

    // Clamp `bytes_size` to the exact allocated byte length (`count * 4`) so CoreAudio can never
    // write past `object_ids` even if `AudioObjectGetPropertyDataSize` returned a non-multiple of 4.
    bytes_size = (count * size_of::<AudioObjectID>()) as u32;
    let mut object_ids = vec![kAudioObjectUnknown; count];
    let buf_ptr =
        NonNull::new(object_ids.as_mut_ptr().cast::<c_void>()).ok_or(MeetingError::CoreAudio {
            operation: "ProcessObjectList null buffer",
            status: -1,
        })?;
    // SAFETY: `object_ids` holds exactly `bytes_size` bytes (`count * size_of::<AudioObjectID>()`),
    // and CoreAudio writes at most `bytes_size`.
    let status = unsafe {
        AudioObjectGetPropertyData(
            kAudioObjectSystemObject as AudioObjectID,
            NonNull::from(&address),
            0,
            std::ptr::null(),
            NonNull::from(&mut bytes_size),
            buf_ptr,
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
        let pid = query_u32_property(object_id, kAudioProcessPropertyPID)
            .and_then(|v| i32::try_from(v).ok())
            .filter(|&p| p > 0)
            .unwrap_or(0);
        let bundle_id = query_cf_string_property(object_id, kAudioProcessPropertyBundleID);
        let is_running_input = query_u32_property(object_id, kAudioProcessPropertyIsRunningInput)
            .is_some_and(|v| v != 0);
        let is_running_output = query_u32_property(object_id, kAudioProcessPropertyIsRunningOutput)
            .is_some_and(|v| v != 0);
        out.push(AudioProcessInfo {
            object_id,
            pid,
            bundle_id,
            is_running_input,
            is_running_output,
        });
    }
    Ok(out)
}

/// Queries the active macOS default output device's [`TransportType`] (`kAudioHardwarePropertyDefaultOutputDevice`
/// + `kAudioDevicePropertyTransportType`).
///
/// Fails with [`MeetingError::CoreAudio`] status `-1` when either property cannot be read.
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

/// Reads the tap's `kAudioTapPropertyUID`, needed to list it in the aggregate device.
///
/// Fails with [`MeetingError::CoreAudio`] status `-1` when it cannot be read or is empty.
fn query_tap_uid(tap_id: AudioObjectID) -> MeetingResult<String> {
    query_cf_string_property(tap_id, kAudioTapPropertyUID).ok_or(MeetingError::CoreAudio {
        operation: "kAudioTapPropertyUID",
        status: -1,
    })
}

/// Reads the tap's stream format (`kAudioTapPropertyFormat`), unvalidated.
///
/// Fails with [`MeetingError::CoreAudio`] on a non-zero status.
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

/// Reads a global-scope `UInt32` property of `object_id`; `None` on any non-zero status.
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

/// Reads a global-scope `CFString` property of `object_id` as UTF-8, releasing the CF string.
///
/// `None` on a non-zero status, a null or empty string, or a string over 511 UTF-8 bytes.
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

/// Converts a CoreAudio C-string key constant to a `CFString` (lossy on invalid UTF-8).
fn cf_str_from_cstr(cstr: &std::ffi::CStr) -> CFRetained<CFString> {
    CFString::from_str(&cstr.to_string_lossy())
}

/// Atomic `(sample_index, host_time)` anchor slot inside [`ShmemRingHeader`].
#[repr(C)]
struct ShmemAnchorSlot {
    /// Ring write position (absolute sample count) of the chunk's first sample.
    sample_index: AtomicU64,
    /// `mHostTime` of that sample.
    host_time: AtomicU64,
}

impl ShmemAnchorSlot {
    /// An all-zero slot, for initializing the header's array in a `const` block.
    const fn zeroed() -> Self {
        Self {
            sample_index: AtomicU64::new(0),
            host_time: AtomicU64::new(0),
        }
    }
}

/// Shared-memory SPSC header residing at byte offset `0` of a page-aligned `mmap` region
/// passed via `xpc_shmem_create` / `xpc_shmem_map` between `owo-ui` and `owo-core.xpc`.
#[repr(C, align(64))]
///
/// `align(64)` keeps the payload after it 64-byte aligned. Positions are free-running counters
/// (wrapping); slot index is `pos % capacity`.
struct ShmemRingHeader {
    /// [`SHMEM_RING_MAGIC`]; checked on every pop.
    magic: u32,
    /// [`SHMEM_RING_VERSION`]; checked on every pop.
    version: u32,
    /// PCM sample rate, for the peer.
    sample_rate_hz: u32,
    /// Padding, always `0`.
    _reserved: u32,
    /// Payload length in `f32` samples; the consumer clamps it to its own copy.
    capacity_samples: usize,
    /// Producer cursor, published with `Release` after the samples are written.
    write_pos: AtomicUsize,
    /// Consumer cursor, published with `Release` after the samples are read.
    read_pos: AtomicUsize,
    /// Producer cursor into `anchors`.
    anchor_write_pos: AtomicUsize,
    /// Consumer cursor into `anchors`.
    anchor_read_pos: AtomicUsize,
    /// Samples the producer dropped because the ring was full.
    dropped_samples: AtomicU64,
    /// Host-time anchors, one per pushed chunk.
    anchors: [ShmemAnchorSlot; SHMEM_ANCHOR_SLOTS],
}

/// Header magic, ASCII `"OWOS"`: a pop on memory that is not an initialized ring fails.
const SHMEM_RING_MAGIC: u32 = 0x4F57_4F53;
/// Header layout version; bump it when [`ShmemRingHeader`] changes.
const SHMEM_RING_VERSION: u32 = 1;

/// Page-aligned anonymous `mmap` (`MAP_SHARED | MAP_ANON`) SPSC ring buffer designed for
/// zero-copy `xpc_shmem_create(ptr, byte_len)` transport from `owo-ui` to `owo-core.xpc`.
///
/// Per `MacOSX.sdk/usr/include/xpc/xpc.h:1093`, `xpc_shmem_create` requires page-aligned
/// `mmap(MAP_SHARED | MAP_ANON)` memory (never `malloc`). Payload slots are volatile-zeroed
/// via raw pointers on `stop()`, and the entire mapping is volatile-zeroed before `munmap` on `Drop`.
pub struct ShmemAudioRing {
    /// Start of the `mmap`ed region: header, then payload.
    base_ptr: NonNull<u8>,
    /// Mapped length, a whole number of pages; passed to `munmap`.
    mapped_len: usize,
    /// Payload length in samples. A local copy, so a peer rewriting the header cannot make
    /// indexing run past the mapping.
    capacity_samples: usize,
    /// PCM sample rate.
    sample_rate_hz: u32,
    /// Converts sample offsets to `mHostTime` ticks.
    timebase: HostTimeBase,
    /// Newest anchor consumed so far, kept so chunks without a fresh anchor still get a time.
    latest_anchor: Option<HostTimeAnchor>,
    /// Running-output flag the producer side sets via [`Self::running_output_flag`].
    is_running_output: Arc<AtomicBool>,
    /// Output transport fixed at construction; the ring cannot query the device.
    output_transport: TransportType,
}

// SAFETY: The mapping is owned by this value (not tied to the creating thread), and the shared
// cursors are atomics with acquire/release ordering, so moving it to another thread is sound.
unsafe impl Send for ShmemAudioRing {}

impl ShmemAudioRing {
    /// Allocates a page-aligned `MAP_SHARED | MAP_ANON` shared-memory ring holding
    /// `capacity_samples` mono `f32` PCM samples at `sample_rate_hz`.
    ///
    /// Fails with [`MeetingError::InvalidConfig`] when `capacity_samples` is outside
    /// `1..=MAX_SHMEM_RING_SAMPLES` or the rate is `0`, [`MeetingError::ArithmeticOverflow`] on a
    /// size overflow, or [`MeetingError::SharedMemory`] when `mmap` fails.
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
            // `sysconf` failed: fall back to the Apple Silicon 16 KiB page.
            16_384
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
        let mapped_len = total_unaligned.checked_next_multiple_of(page_size).ok_or(
            MeetingError::ArithmeticOverflow {
                context: "ShmemAudioRing page align",
            },
        )?;

        // SAFETY: An anonymous mapping with a null hint touches no existing memory; the result is
        // checked against `MAP_FAILED` and null before any use.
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

        // SAFETY: `base_ptr` is page-aligned (>= 4096 >= `align_of::<ShmemRingHeader>()`), writable,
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
                anchor_write_pos: AtomicUsize::new(0),
                anchor_read_pos: AtomicUsize::new(0),
                dropped_samples: AtomicU64::new(0),
                anchors: [const { ShmemAnchorSlot::zeroed() }; SHMEM_ANCHOR_SLOTS],
            });
        }

        Ok(Self {
            base_ptr,
            mapped_len,
            capacity_samples,
            sample_rate_hz,
            timebase: HostTimeBase::system(),
            latest_anchor: None,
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

    /// Writes mono `f32` samples and their sample-indexed `mHostTime` anchor into the SPSC
    /// shared-memory ring wait-free, returning the number of samples written.
    ///
    /// Writes as many as fit and drops the rest, adding them to `dropped_samples`. Must only be
    /// called from one producer at a time.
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

        // A full anchor ring skips this anchor; the consumer interpolates from its last one.
        let aw = header.anchor_write_pos.load(Ordering::Relaxed);
        let ar = header.anchor_read_pos.load(Ordering::Acquire);
        if aw.wrapping_sub(ar) < SHMEM_ANCHOR_SLOTS {
            let slot = &header.anchors[aw % SHMEM_ANCHOR_SLOTS];
            slot.sample_index.store(write_pos as u64, Ordering::Relaxed);
            slot.host_time.store(host_time, Ordering::Relaxed);
            header
                .anchor_write_pos
                .store(aw.wrapping_add(1), Ordering::Release);
        }

        header
            .write_pos
            .store(write_pos.wrapping_add(to_write), Ordering::Release);
        to_write
    }

    /// Drains up to `dst.len()` samples from the shared-memory ring, returning `(count, start_host_time)`.
    ///
    /// Returns `Ok(None)` when empty. Consumes every anchor that starts inside the chunk and
    /// interpolates the start time from the newest. Fails with [`MeetingError::SharedMemory`] on
    /// a bad header magic or version, or when the tick conversion overflows.
    pub fn pop_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>> {
        if dst.is_empty() {
            return Ok(None);
        }
        let header = self.header();
        if header.magic != SHMEM_RING_MAGIC || header.version != SHMEM_RING_VERSION {
            return Err(MeetingError::SharedMemory {
                operation: "pop_chunk",
                detail: "invalid shared-memory header magic or version".to_owned(),
            });
        }
        let cap = header.capacity_samples.min(self.capacity_samples);
        let read_pos = header.read_pos.load(Ordering::Relaxed);
        let write_pos = header.write_pos.load(Ordering::Acquire);
        let available = write_pos.wrapping_sub(read_pos).min(cap);
        let to_read = available.min(dst.len());
        if to_read == 0 {
            return Ok(None);
        }

        let payload = self.payload_ptr();
        for (i, out_slot) in dst[..to_read].iter_mut().enumerate() {
            let slot = (read_pos.wrapping_add(i)) % cap;
            // SAFETY: `slot < cap <= self.capacity_samples`, inside the mapping, and the producer
            // released these slots via `write_pos` (acquired above).
            *out_slot = unsafe { payload.add(slot).read() };
        }

        let chunk_end = read_pos.wrapping_add(to_read);
        let mut ar = header.anchor_read_pos.load(Ordering::Relaxed);
        let aw = header.anchor_write_pos.load(Ordering::Acquire);
        let mut latest_anchor = self.latest_anchor;
        while ar != aw {
            let slot = &header.anchors[ar % SHMEM_ANCHOR_SLOTS];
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
        header.anchor_read_pos.store(ar, Ordering::Release);
        header.read_pos.store(chunk_end, Ordering::Release);
        self.latest_anchor = latest_anchor;

        let start_ht = interpolate_chunk_start_host_time(
            read_pos as u64,
            self.latest_anchor,
            self.sample_rate_hz,
            self.timebase,
        )?;
        Ok(Some((to_read, start_ht)))
    }

    /// Total overflow samples dropped when consumer lagged producer.
    #[must_use]
    pub fn dropped_samples(&self) -> u64 {
        self.header().dropped_samples.load(Ordering::Relaxed)
    }

    /// Volatile-zeroes all PCM payload slots via raw pointer (never aliasing the atomic header)
    /// and resets SPSC read/write cursors cleanly while preserving header metadata.
    pub fn wipe_payload(&mut self) {
        let header = self.header();
        header.write_pos.store(0, Ordering::Release);
        header.read_pos.store(0, Ordering::Release);
        header.anchor_write_pos.store(0, Ordering::Release);
        header.anchor_read_pos.store(0, Ordering::Release);
        self.latest_anchor = None;

        let payload = self.payload_ptr();
        for idx in 0..self.capacity_samples {
            // SAFETY: `idx < self.capacity_samples`; raw `write_volatile` avoids creating a
            // `&mut` reference over memory that may be mapped in a peer XPC process.
            unsafe {
                std::ptr::write_volatile(payload.add(idx), 0.0_f32);
            }
        }
    }

    /// The ring header at the start of the mapping.
    #[inline]
    fn header(&self) -> &ShmemRingHeader {
        // SAFETY: `base_ptr` is page-aligned, `new` wrote a valid `ShmemRingHeader` there, and the
        // mapping lives as long as `self`; every mutable field is atomic, so `&` is enough.
        unsafe { &*self.base_ptr.as_ptr().cast::<ShmemRingHeader>() }
    }

    /// Pointer to payload slot `0`, right after the header.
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

    /// See [`ShmemAudioRing::pop_chunk`].
    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>> {
        self.pop_chunk(dst)
    }

    /// Returns the flag the producer side last set; never fails.
    fn any_tapped_process_running_output(&self) -> MeetingResult<bool> {
        Ok(self.is_running_output.load(Ordering::Acquire))
    }

    /// Returns the transport given at construction; never fails.
    fn active_output_transport(&self) -> MeetingResult<TransportType> {
        Ok(self.output_transport)
    }

    /// See [`ShmemAudioRing::dropped_samples`].
    fn dropped_samples(&self) -> u64 {
        ShmemAudioRing::dropped_samples(self)
    }

    /// Zeroes the payload and resets the cursors; the mapping stays until drop. Never fails.
    fn stop(&mut self) -> MeetingResult<()> {
        self.wipe_payload();
        Ok(())
    }
}

impl Drop for ShmemAudioRing {
    /// Zeroes payload and header, then `munmap`s; a `munmap` failure is logged.
    fn drop(&mut self) {
        self.wipe_payload();
        // The header too: a peer that still maps the region keeps the pages after our `munmap`.
        let base = self.base_ptr.as_ptr();
        for offset in 0..size_of::<ShmemRingHeader>() {
            // SAFETY: `offset < size_of::<ShmemRingHeader>() <= self.mapped_len`.
            unsafe {
                std::ptr::write_volatile(base.add(offset), 0);
            }
        }
        // SAFETY: `self.base_ptr` and `self.mapped_len` are the exact pointer and length
        // returned by `libc::mmap` in `ShmemAudioRing::new`.
        let rc = unsafe { libc::munmap(self.base_ptr.as_ptr().cast::<c_void>(), self.mapped_len) };
        if rc != 0 {
            eprintln!(
                "owo-meeting: munmap of the shared audio ring failed: {}",
                std::io::Error::last_os_error()
            );
        }
    }
}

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

/// Shared drain logic for [`FixtureTapSource`] and [`FixtureMicSource`], advancing `host_time`
/// cleanly whenever a chunk is split across multiple `dst` reads.
///
/// Returns one chunk (or the part that fits) per call, `Ok(None)` once empty. A chunk's
/// `is_running_output` override is applied to `running_output` when it is drained. Fails when
/// the tick conversion overflows.
fn drain_fixture_chunks(
    chunks: &mut VecDeque<FixtureAudioChunk>,
    dst: &mut [f32],
    sample_rate_hz: u32,
    timebase: HostTimeBase,
    running_output: Option<&mut bool>,
) -> MeetingResult<Option<(usize, u64)>> {
    if dst.is_empty() {
        return Ok(None);
    }
    let Some(mut front) = chunks.pop_front() else {
        return Ok(None);
    };
    if let (Some(flag), Some(running)) = (running_output, front.is_running_output) {
        *flag = running;
    }
    let n = front.samples.len().min(dst.len());
    dst[..n].copy_from_slice(&front.samples[..n]);
    let ht = front.host_time;
    if n < front.samples.len() {
        let advance_ticks = timebase.samples_to_ticks(n as u64, sample_rate_hz)?;
        let remainder = front.samples[n..].to_vec();
        front.samples = Zeroizing::new(remainder);
        front.host_time = ht.saturating_add(advance_ticks);
        chunks.push_front(front);
    }
    Ok(Some((n, ht)))
}

/// Deterministic headless [`AudioTapSource`] for CI tests without CoreAudio hardware.
pub struct FixtureTapSource {
    /// Reported sample rate; also used to advance split-chunk host times.
    sample_rate_hz: u32,
    /// Fixed 24 MHz Apple Silicon timebase, so tests are deterministic.
    timebase: HostTimeBase,
    /// Scripted chunks still to drain.
    chunks: VecDeque<FixtureAudioChunk>,
    /// Current running-output state; chunks may override it as they drain.
    running_output: bool,
    /// Fixed output transport.
    output_transport: TransportType,
    /// Simulated dropped sample count reported by [`AudioTapSource::dropped_samples`].
    dropped_samples: u64,
    /// Set by `stop`.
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
            timebase: HostTimeBase::APPLE_SILICON_24MHZ,
            chunks: chunks.into_iter().collect(),
            running_output: false,
            output_transport,
            dropped_samples: 0,
            stopped: false,
        }
    }

    /// Sets initial `kAudioProcessPropertyIsRunningOutput` state.
    #[must_use]
    pub fn with_running_output(mut self, running: bool) -> Self {
        self.running_output = running;
        self
    }

    /// Sets a simulated ring-overflow dropped sample count for testing drop reporting.
    #[must_use]
    pub fn with_dropped_samples(mut self, dropped_samples: u64) -> Self {
        self.dropped_samples = dropped_samples;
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

    /// Drains the next scripted chunk (split to fit `dst`), applying its running-output override.
    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>> {
        drain_fixture_chunks(
            &mut self.chunks,
            dst,
            self.sample_rate_hz,
            self.timebase,
            Some(&mut self.running_output),
        )
    }

    /// Returns the current scripted running-output state; never fails.
    fn any_tapped_process_running_output(&self) -> MeetingResult<bool> {
        Ok(self.running_output)
    }

    /// Returns the fixed transport; never fails.
    fn active_output_transport(&self) -> MeetingResult<TransportType> {
        Ok(self.output_transport)
    }

    fn dropped_samples(&self) -> u64 {
        self.dropped_samples
    }

    /// Marks stopped and discards undrained chunks; never fails.
    fn stop(&mut self) -> MeetingResult<()> {
        self.stopped = true;
        self.chunks.clear();
        Ok(())
    }
}

/// Deterministic headless [`MicAudioSource`] for `Ch0 (Me)` CI tests without mic hardware.
pub struct FixtureMicSource {
    /// Reported sample rate; also used to advance split-chunk host times.
    sample_rate_hz: u32,
    /// Fixed 24 MHz Apple Silicon timebase, so tests are deterministic.
    timebase: HostTimeBase,
    /// Scripted chunks still to drain.
    chunks: VecDeque<FixtureAudioChunk>,
    /// Simulated dropped sample count reported by [`MicAudioSource::dropped_samples`].
    dropped_samples: u64,
    /// Set by `stop`.
    stopped: bool,
}

impl FixtureMicSource {
    /// Creates a headless `Ch0 (Me)` fixture microphone source.
    #[must_use]
    pub fn new(sample_rate_hz: u32, chunks: impl IntoIterator<Item = FixtureAudioChunk>) -> Self {
        Self {
            sample_rate_hz,
            timebase: HostTimeBase::APPLE_SILICON_24MHZ,
            chunks: chunks.into_iter().collect(),
            dropped_samples: 0,
            stopped: false,
        }
    }

    /// Sets a simulated ring-overflow dropped sample count for testing drop reporting.
    #[must_use]
    pub fn with_dropped_samples(mut self, dropped_samples: u64) -> Self {
        self.dropped_samples = dropped_samples;
        self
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

    /// Drains the next scripted chunk (split to fit `dst`); running-output overrides are ignored.
    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>> {
        drain_fixture_chunks(
            &mut self.chunks,
            dst,
            self.sample_rate_hz,
            self.timebase,
            None,
        )
    }

    fn dropped_samples(&self) -> u64 {
        self.dropped_samples
    }

    /// Marks stopped and discards undrained chunks; never fails.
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

    /// [`TapTeardownOps`] fake that logs each step it is asked to run.
    #[derive(Clone, Default)]
    struct RecordingTapOps {
        /// Steps run so far, in order; shared so the test can read it after the guard drops.
        steps: Arc<Mutex<Vec<TapTeardownStep>>>,
        /// Step that returns an error after logging; only `StopDevice` is honoured.
        fail_on: Option<TapTeardownStep>,
    }

    impl TapTeardownOps for RecordingTapOps {
        /// Logs `StopDevice`; fails if `fail_on` names it.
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

        /// Logs `DestroyIoProc`; never fails.
        fn destroy_io_proc(&mut self, _dev: AudioObjectID) -> MeetingResult<()> {
            if let Ok(mut log) = self.steps.lock() {
                log.push(TapTeardownStep::DestroyIoProc);
            }
            Ok(())
        }

        /// Logs `DestroyAggregateDevice`; never fails.
        fn destroy_aggregate_device(&mut self, _dev: AudioObjectID) -> MeetingResult<()> {
            if let Ok(mut log) = self.steps.lock() {
                log.push(TapTeardownStep::DestroyAggregateDevice);
            }
            Ok(())
        }

        /// Logs `DestroyProcessTap`; never fails.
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
        assert_eq!(spec.is_private(), 1);
        assert_eq!(spec.is_stacked(), 0);
        assert_eq!(spec.tap_auto_start(), 0);
        assert_eq!(spec.sub_tap_drift_compensation(), 1);
        assert_eq!(
            spec.sub_tap_drift_quality(),
            kAudioAggregateDriftCompensationHighQuality as i32
        );

        let cf_dict = spec.to_cf_dictionary();
        assert_eq!(cf_dict.count(), 6);
        Ok(())
    }

    #[test]
    fn catap_description_configures_mono_private_unmuted_global_exclude_self() -> MeetingResult<()>
    {
        let desc = build_catap_description(&TapMode::default(), Some(42))?;
        // SAFETY: `desc` is a live retained `CATapDescription`; these getters exist on macOS 14.2+.
        unsafe {
            assert!(desc.isMono());
            assert!(desc.isPrivate());
            assert!(desc.isExclusive());
            assert_eq!(desc.isMuted(), CATapMuteBehavior::Unmuted);
            assert_eq!(desc.processes().count(), 1);
        }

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
    fn io_proc_downmixes_every_frame_of_a_multichannel_buffer_past_the_scratch_size() {
        use objc2_core_audio_types::{
            AudioBuffer, AudioTimeStampFlags, SMPTETime, SMPTETimeFlags, SMPTETimeType,
        };

        const FRAMES: usize = 5_000;
        const HOST_TIME: u64 = 7_000_000;
        let (producer, mut consumer) = AudioTransferRing::channel(DEFAULT_TRANSFER_RING_CAPACITY);
        let ctx = TapIoProcContext {
            rt: UnsafeCell::new(TapIoProcRtState { producer }),
            stopped: AtomicBool::new(false),
        };
        let mut interleaved: Vec<f32> = (0..FRAMES)
            .flat_map(|i| [i as f32, i as f32 + 2.0])
            .collect();
        let abl = AudioBufferList {
            mNumberBuffers: 1,
            mBuffers: [AudioBuffer {
                mNumberChannels: 2,
                mDataByteSize: (interleaved.len() * size_of::<f32>()) as u32,
                mData: interleaved.as_mut_ptr().cast::<c_void>(),
            }],
        };
        let ts = AudioTimeStamp {
            mSampleTime: 0.0,
            mHostTime: HOST_TIME,
            mRateScalar: 1.0,
            mWordClockTime: 0,
            mSMPTETime: SMPTETime {
                mSubframes: 0,
                mSubframeDivisor: 0,
                mCounter: 0,
                mType: SMPTETimeType(0),
                mFlags: SMPTETimeFlags(0),
                mHours: 0,
                mMinutes: 0,
                mSeconds: 0,
                mFrames: 0,
            },
            mFlags: AudioTimeStampFlags::HostTimeValid,
            mReserved: 0,
        };
        let mut out_abl = abl;

        // SAFETY: every pointer is a live local that outlives the call, and only this call touches `ctx`.
        let status = unsafe {
            tap_hal_io_proc(
                0,
                NonNull::from(&ts),
                NonNull::from(&abl),
                NonNull::from(&ts),
                NonNull::from(&mut out_abl),
                NonNull::from(&ts),
                (&raw const ctx).cast_mut().cast::<c_void>(),
            )
        };
        assert_eq!(status, AUDIO_NO_ERROR);

        let mut out = vec![0.0_f32; FRAMES + 1];
        let (read, anchor) = consumer.pop_chunk(&mut out);
        assert_eq!(
            read, FRAMES,
            "every frame past the 4,096-frame scratch must arrive"
        );
        let mono_mean_of_i_and_i_plus_2: Vec<f32> = (0..FRAMES).map(|i| i as f32 + 1.0).collect();
        assert_eq!(&out[..FRAMES], mono_mean_of_i_and_i_plus_2.as_slice());
        assert_eq!(
            anchor,
            Some(HostTimeAnchor {
                sample_index: 0,
                host_time: HOST_TIME,
            })
        );
        assert_eq!(consumer.stats().dropped_samples(), 0);
    }

    #[test]
    fn shmem_audio_ring_round_trips_pcm_and_per_chunk_host_times_with_page_alignment()
    -> MeetingResult<()> {
        let mut ring = ShmemAudioRing::new(1_024, 16_000, TransportType::BuiltIn)?;
        let (ptr, len) = ring.as_xpc_shmem_region();
        assert!(!ptr.is_null());
        assert!(
            (ptr as usize).is_multiple_of(4_096),
            "xpc_shmem region must be page-aligned"
        );
        assert!(len >= 1_024 * size_of::<f32>() + size_of::<ShmemRingHeader>());

        let chunk1: Vec<f32> = (0..256).map(|i| (i as f32) * 0.001).collect();
        let chunk2: Vec<f32> = (0..256).map(|i| 0.5 + (i as f32) * 0.001).collect();
        assert_eq!(ring.push_chunk(&chunk1, 100_000_000), 256);
        assert_eq!(ring.push_chunk(&chunk2, 200_000_000), 256);

        let mut out1 = vec![0.0_f32; 256];
        let mut out2 = vec![0.0_f32; 256];
        assert_eq!(ring.drain_chunk(&mut out1)?, Some((256, 100_000_000)));
        assert_eq!(out1, chunk1);
        assert_eq!(ring.drain_chunk(&mut out2)?, Some((256, 200_000_000)));
        assert_eq!(out2, chunk2);
        assert_eq!(ring.dropped_samples(), 0);

        // `None`, not an error: `stop` must leave the header magic and version intact.
        ring.stop()?;
        assert_eq!(ring.drain_chunk(&mut out1)?, None);
        Ok(())
    }

    #[test]
    fn process_running_output_matcher_respects_exclude_self_and_per_app_filters() {
        let procs = vec![
            AudioProcessInfo {
                object_id: 100,
                pid: 1001,
                bundle_id: Some("dev.constdecimalserrno.owo-speak".to_owned()),
                is_running_input: true,
                is_running_output: true,
            },
            AudioProcessInfo {
                object_id: 200,
                pid: 1002,
                bundle_id: Some("com.spotify.client".to_owned()),
                is_running_input: false,
                is_running_output: true,
            },
            AudioProcessInfo {
                object_id: 300,
                pid: 1003,
                bundle_id: Some("us.zoom.xos".to_owned()),
                is_running_input: false,
                is_running_output: false,
            },
        ];

        let mode_excl = TapMode::GlobalExcludeSelf {
            exclude_bundle_ids: vec!["com.spotify.client".to_owned()],
        };
        assert!(!any_matching_process_running_output(
            &procs,
            &mode_excl,
            Some(100)
        ));

        assert!(any_matching_process_running_output(
            &procs,
            &TapMode::default(),
            Some(100)
        ));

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
