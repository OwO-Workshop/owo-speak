//! Direct Apple Silicon CoreAudio AUHAL input capture (`kAudioUnitSubType_HALOutput`),
//! hardware buffer frame negotiation (`128`/`256`), raw `mHostTime` capture, CoreAudio
//! property listeners, and ordered hard-RT teardown.
//!
//! Explicitly guarantees `kAudioUnitSubType_VoiceProcessingIO` is never instantiated so
//! macOS never ducks system audio, colors speech spectra, or forces AirPods out of A2DP.

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use objc2_audio_toolbox::{
    AURenderCallbackStruct, AudioComponentDescription, AudioComponentFindNext,
    AudioComponentInstanceDispose, AudioComponentInstanceNew, AudioOutputUnitStart,
    AudioOutputUnitStop, AudioUnit, AudioUnitGetProperty, AudioUnitInitialize, AudioUnitRender,
    AudioUnitRenderActionFlags, AudioUnitSetProperty, AudioUnitUninitialize,
    kAudioOutputUnitProperty_CurrentDevice, kAudioOutputUnitProperty_EnableIO,
    kAudioOutputUnitProperty_SetInputCallback, kAudioUnitManufacturer_Apple,
    kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitProperty_StreamFormat,
    kAudioUnitScope_Global, kAudioUnitScope_Input, kAudioUnitScope_Output,
    kAudioUnitSubType_HALOutput, kAudioUnitType_Output,
};
use objc2_core_audio::{
    AudioGetCurrentHostTime, AudioObjectAddPropertyListener, AudioObjectGetPropertyData,
    AudioObjectID, AudioObjectPropertyAddress, AudioObjectRemovePropertyListener,
    AudioObjectSetPropertyData, kAudioDevicePropertyBufferFrameSize,
    kAudioDevicePropertyDeviceIsAlive, kAudioDevicePropertyNominalSampleRate,
    kAudioHardwarePropertyDefaultInputDevice, kAudioHardwarePropertyDevices,
    kAudioObjectPropertyElementMain, kAudioObjectPropertyScopeGlobal, kAudioObjectSystemObject,
};
use objc2_core_audio_types::{
    AudioBuffer, AudioBufferList, AudioStreamBasicDescription, AudioTimeStamp, AudioTimeStampFlags,
    kAudioFormatFlagIsFloat, kAudioFormatFlagIsNonInterleaved, kAudioFormatFlagIsPacked,
    kAudioFormatLinearPCM,
};
use zeroize::{Zeroize, Zeroizing};

use crate::config::{
    AudioConfig, MAX_INPUT_SAMPLE_RATE_HZ, MIN_INPUT_SAMPLE_RATE_HZ, RequestedBufferFrames,
};
use crate::device::{AUDIO_NO_ERROR, AudioDeviceInfo, RouteEvent, RouteEventBus};
use crate::error::{AudioError, AudioResult};
use crate::preroll::AudioTransferProducer;

/// CoreAudio AUHAL input bus index (element 1 = microphone input).
pub const AUHAL_INPUT_BUS: u32 = 1;

/// CoreAudio AUHAL output bus index (element 0 = speaker output, explicitly disabled).
pub const AUHAL_OUTPUT_BUS: u32 = 0;

/// Verified hardware stream parameters negotiated when opening an AUHAL capture stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrantedHardwareFormat {
    /// CoreAudio `AudioDeviceID` bound to the AUHAL unit.
    pub device_id: u32,
    /// Buffer frame size requested by OwO Speak (`128` or `256`).
    pub requested_buffer_frames: RequestedBufferFrames,
    /// Actual hardware buffer frame size granted by CoreAudio after verification.
    pub granted_buffer_frames: u32,
    /// Configured `kAudioUnitProperty_MaximumFramesPerSlice` bound.
    pub max_frames_per_slice: u32,
    /// Native device sample rate in Hz (e.g., `48_000`, `44_100`, `96_000`).
    pub sample_rate_hz: u32,
    /// Hardware input channel count exposed by the bound device.
    pub hardware_channels: u32,
}

/// Returns the canonical AUHAL `AudioComponentDescription` (`kAudioUnitSubType_HALOutput`).
pub const fn auhal_component_description() -> AudioComponentDescription {
    AudioComponentDescription {
        componentType: kAudioUnitType_Output,
        componentSubType: kAudioUnitSubType_HALOutput,
        componentManufacturer: kAudioUnitManufacturer_Apple,
        componentFlags: 0,
        componentFlagsMask: 0,
    }
}

/// Validates CoreAudio's `AudioTimeStamp::mFlags` for `kAudioTimeStampHostTimeValid` and
/// returns `(host_time, was_hardware_valid)`.
#[inline]
pub fn extract_host_time(
    flags: AudioTimeStampFlags,
    raw_host_time: u64,
    fallback_now: impl FnOnce() -> u64,
) -> (u64, bool) {
    if flags.contains(AudioTimeStampFlags::HostTimeValid) && raw_host_time != 0 {
        (raw_host_time, true)
    } else {
        (fallback_now(), false)
    }
}

/// Seam representing an active audio capture stream (`PROG-038`).
pub trait CaptureStream: Send {
    /// Returns the verified hardware format negotiated for this capture stream.
    fn granted_format(&self) -> GrantedHardwareFormat;

    /// Returns the number of IOProc callbacks that observed an invalid `mHostTime` flag.
    fn synthesized_host_time_count(&self) -> u64;

    /// Stops capture cleanly in strict order (stopping RT thread before releasing resources).
    fn stop(&mut self) -> AudioResult<()>;
}

/// Factory seam creating [`CaptureStream`] instances (real AUHAL or headless mock).
pub trait CaptureFactory: Send + Sync {
    /// Opens and starts a capture stream bound to `device`, pushing mono PCM into `producer`
    /// and forwarding hardware route changes into `route_bus`.
    fn open_stream(
        &self,
        device: &AudioDeviceInfo,
        config: &AudioConfig,
        producer: AudioTransferProducer,
        route_bus: Arc<RouteEventBus>,
    ) -> AudioResult<Box<dyn CaptureStream>>;
}

/// Production Apple Silicon CoreAudio AUHAL capture factory.
#[derive(Debug, Default, Clone, Copy)]
pub struct AuhalCaptureFactory;

impl CaptureFactory for AuhalCaptureFactory {
    fn open_stream(
        &self,
        device: &AudioDeviceInfo,
        config: &AudioConfig,
        producer: AudioTransferProducer,
        route_bus: Arc<RouteEventBus>,
    ) -> AudioResult<Box<dyn CaptureStream>> {
        let stream = AuhalStream::open(device, config, producer, route_bus)?;
        Ok(Box::new(stream))
    }
}

/// RT-thread-exclusive mutable state accessed only by CoreAudio's single IOProc thread
/// while the AUHAL unit is running, and reclaimed on the supervisor thread strictly after
/// `AudioOutputUnitStop` + `AudioComponentInstanceDispose`.
struct IoProcRtState {
    producer: AudioTransferProducer,
    scratch: Zeroizing<Box<[f32]>>,
}

/// Hard-RT IOProc context owned via raw pointer (`Box::into_raw` / `Box::from_raw`) by
/// [`AuhalStream`] to avoid `Box` `noalias` retagging while CoreAudio's RT thread holds
/// `inputProcRefCon`.
///
/// Zero heap allocations, zero locks, and zero logging occur inside [`auhal_input_callback`].
struct IoProcContext {
    unit: AudioUnit,
    rt: UnsafeCell<IoProcRtState>,
    synthesized_host_times: AtomicU64,
    render_errors: AtomicU64,
    stopped: AtomicBool,
}

struct RegisteredListener {
    object_id: AudioObjectID,
    address: AudioObjectPropertyAddress,
}

/// RAII guard unregistering all CoreAudio `AudioObjectAddPropertyListener` callbacks before
/// releasing the `Arc<RouteEventBus>` whose pointer was passed as `in_client_data`.
struct RouteListenerGuard {
    bus: Arc<RouteEventBus>,
    listeners: Vec<RegisteredListener>,
}

impl RouteListenerGuard {
    fn install(device_id: AudioObjectID, bus: Arc<RouteEventBus>) -> AudioResult<Self> {
        let mut guard = Self {
            bus,
            listeners: Vec::with_capacity(5),
        };

        let specs: [(AudioObjectID, u32); 5] = [
            (
                kAudioObjectSystemObject as AudioObjectID,
                kAudioHardwarePropertyDefaultInputDevice,
            ),
            (
                kAudioObjectSystemObject as AudioObjectID,
                kAudioHardwarePropertyDevices,
            ),
            (device_id, kAudioDevicePropertyNominalSampleRate),
            (device_id, kAudioDevicePropertyBufferFrameSize),
            (device_id, kAudioDevicePropertyDeviceIsAlive),
        ];

        let client_data = Arc::as_ptr(&guard.bus) as *mut c_void;
        for (object_id, selector) in specs {
            let address = AudioObjectPropertyAddress {
                mSelector: selector,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain,
            };
            // SAFETY: `address` is a valid aligned `AudioObjectPropertyAddress`; `client_data`
            // points to the `RouteEventBus` kept alive by `guard.bus` until every listener is
            // explicitly removed in `RouteListenerGuard::drop`.
            let status = unsafe {
                AudioObjectAddPropertyListener(
                    object_id,
                    NonNull::from(&address),
                    Some(coreaudio_property_listener),
                    client_data,
                )
            };
            if status != AUDIO_NO_ERROR {
                return Err(AudioError::CoreAudio {
                    operation: "AudioObjectAddPropertyListener",
                    status,
                });
            }
            guard
                .listeners
                .push(RegisteredListener { object_id, address });
        }

        Ok(guard)
    }
}

impl Drop for RouteListenerGuard {
    fn drop(&mut self) {
        let client_data = Arc::as_ptr(&self.bus) as *mut c_void;
        for entry in &self.listeners {
            // SAFETY: Each `(object_id, address, coreaudio_property_listener, client_data)` tuple
            // matches the exact registration made in `RouteListenerGuard::install` and `self.bus`
            // remains alive until after this loop finishes.
            let status = unsafe {
                AudioObjectRemovePropertyListener(
                    entry.object_id,
                    NonNull::from(&entry.address),
                    Some(coreaudio_property_listener),
                    client_data,
                )
            };
            if status != 0 {
                eprintln!(
                    "owo-audio: AudioObjectRemovePropertyListener failed for object {}: OSStatus {status}",
                    entry.object_id
                );
            }
        }
    }
}

/// CoreAudio property listener forwarding route changes lock-free to [`RouteEventBus`].
///
/// Strictly wait-free: performs only atomic `fetch_or` operations and never mutates AUHAL
/// synchronously inside CoreAudio's HAL notification callback.
unsafe extern "C-unwind" fn coreaudio_property_listener(
    _object_id: AudioObjectID,
    number_addresses: u32,
    addresses: NonNull<AudioObjectPropertyAddress>,
    client_data: *mut c_void,
) -> i32 {
    if client_data.is_null() || number_addresses == 0 {
        return AUDIO_NO_ERROR;
    }
    // SAFETY: `client_data` is the live `RouteEventBus` pointer registered by `RouteListenerGuard`,
    // and CoreAudio guarantees `addresses` points to `number_addresses` valid property addresses.
    let bus = unsafe { &*(client_data as *const RouteEventBus) };
    // SAFETY: `addresses` is valid for `number_addresses as usize` elements per CoreAudio ABI.
    let slice =
        unsafe { std::slice::from_raw_parts(addresses.as_ptr(), number_addresses as usize) };

    for addr in slice {
        let event = match addr.mSelector {
            x if x == kAudioHardwarePropertyDefaultInputDevice => {
                Some(RouteEvent::DefaultInputDeviceChanged)
            }
            x if x == kAudioHardwarePropertyDevices => Some(RouteEvent::DevicesChanged),
            x if x == kAudioDevicePropertyNominalSampleRate => {
                Some(RouteEvent::NominalSampleRateChanged)
            }
            x if x == kAudioDevicePropertyBufferFrameSize => {
                Some(RouteEvent::BufferFrameSizeChanged)
            }
            x if x == kAudioDevicePropertyDeviceIsAlive => Some(RouteEvent::DeviceIsAliveChanged),
            _ => None,
        };
        if let Some(ev) = event {
            bus.signal(ev);
        }
    }
    AUDIO_NO_ERROR
}

/// Hard-RT CoreAudio AUHAL input callback.
///
/// Enforces real-time discipline: zero heap allocations, zero locks/mutexes, zero logging.
unsafe extern "C-unwind" fn auhal_input_callback(
    in_ref_con: NonNull<c_void>,
    io_action_flags: NonNull<AudioUnitRenderActionFlags>,
    in_time_stamp: NonNull<AudioTimeStamp>,
    in_bus_number: u32,
    in_number_frames: u32,
    _io_data: *mut AudioBufferList,
) -> i32 {
    // SAFETY: `in_ref_con` points to the heap-allocated `IoProcContext` owned via raw pointer by
    // `AuhalStream` until strictly after `AudioOutputUnitStop` + `AudioComponentInstanceDispose`.
    // Using a shared `&IoProcContext` avoids aliasing with main-thread atomic reads/writes.
    let ctx = unsafe { &*(in_ref_con.as_ptr() as *const IoProcContext) };
    if ctx.stopped.load(Ordering::Acquire) {
        return AUDIO_NO_ERROR;
    }

    // SAFETY: CoreAudio invokes the IOProc serially on a single RT thread while started, and the
    // supervisor thread never touches `ctx.rt` until after `AudioOutputUnitStop` returns.
    let rt = unsafe { &mut *ctx.rt.get() };

    let frames = in_number_frames as usize;
    if frames == 0 || frames > rt.scratch.len() {
        ctx.render_errors.fetch_add(1, Ordering::Relaxed);
        return AUDIO_NO_ERROR;
    }

    let byte_len = match u32::try_from(frames.saturating_mul(size_of::<f32>())) {
        Ok(bytes) => bytes,
        Err(_) => {
            ctx.render_errors.fetch_add(1, Ordering::Relaxed);
            return AUDIO_NO_ERROR;
        }
    };

    let mut buffer_list = AudioBufferList {
        mNumberBuffers: 1,
        mBuffers: [AudioBuffer {
            mNumberChannels: 1,
            mDataByteSize: byte_len,
            mData: rt.scratch.as_mut_ptr().cast::<c_void>(),
        }],
    };

    // SAFETY:
    // - `ctx.unit` is the initialized, started AUHAL AudioUnit.
    // - `buffer_list` describes one valid writable `f32` buffer of `byte_len` bytes inside
    //   `rt.scratch` (`frames <= rt.scratch.len()`).
    // - `io_action_flags` and `in_time_stamp` are the non-null pointers provided by CoreAudio.
    let status = unsafe {
        AudioUnitRender(
            ctx.unit,
            io_action_flags.as_ptr(),
            in_time_stamp,
            in_bus_number,
            in_number_frames,
            NonNull::from(&mut buffer_list),
        )
    };
    if status != AUDIO_NO_ERROR {
        ctx.render_errors.fetch_add(1, Ordering::Relaxed);
        return status;
    }

    // SAFETY: `in_time_stamp` is a valid `AudioTimeStamp` pointer provided by CoreAudio.
    let ts = unsafe { *in_time_stamp.as_ptr() };
    let (host_time, valid) = extract_host_time(ts.mFlags, ts.mHostTime, || {
        // SAFETY: `AudioGetCurrentHostTime` is a lock-free Mach clock read.
        unsafe { AudioGetCurrentHostTime() }
    });
    if !valid {
        ctx.synthesized_host_times.fetch_add(1, Ordering::Relaxed);
    }

    rt.producer.push_chunk(&rt.scratch[..frames], host_time);
    AUDIO_NO_ERROR
}

/// Live macOS CoreAudio AUHAL input stream with ordered RT teardown.
pub struct AuhalStream {
    unit: Option<AudioUnit>,
    initialized: bool,
    running: bool,
    granted: GrantedHardwareFormat,
    listeners: Option<RouteListenerGuard>,
    // Raw pointer from `Box::into_raw`; reclaimed via `Box::from_raw` strictly AFTER
    // `AudioOutputUnitStop` + `AudioComponentInstanceDispose` so moving `AuhalStream`
    // never retags unique `Box` ownership while the RT thread is active.
    io_ctx: *mut IoProcContext,
    final_synthesized_host_times: u64,
}

// SAFETY: `AuhalStream` owns its `AudioUnit` exclusively and controls lifecycle transitions
// sequentially from the off-RT supervisor thread; the RT thread only accesses `io_ctx` while
// `running == true` and stops completely before `io_ctx` is dropped or moved.
unsafe impl Send for AuhalStream {}

impl AuhalStream {
    /// Opens, configures, verifies, and starts a direct CoreAudio AUHAL input stream.
    pub fn open(
        device: &AudioDeviceInfo,
        config: &AudioConfig,
        producer: AudioTransferProducer,
        route_bus: Arc<RouteEventBus>,
    ) -> AudioResult<Self> {
        config.validate()?;

        // 1. Negotiate hardware buffer frame size (128 or 256) and verify the granted value.
        let granted_buffer_frames = negotiate_buffer_frame_size(
            device.id,
            config.buffer_frames,
            config.max_frames_per_slice,
        )?;

        // 2. Instantiate `kAudioUnitSubType_HALOutput` (never `VoiceProcessingIO`).
        let mut desc = auhal_component_description();
        // SAFETY: `desc` is a valid initialized `AudioComponentDescription`; null `in_component`
        // requests the first matching Apple HALOutput component.
        let component =
            unsafe { AudioComponentFindNext(std::ptr::null_mut(), NonNull::from(&mut desc)) };
        if component.is_null() {
            return Err(AudioError::AudioComponentNotFound);
        }

        let mut unit: AudioUnit = std::ptr::null_mut();
        // SAFETY: `component` is non-null; `unit` is a valid stack pointer receiving the new instance.
        let new_status = unsafe { AudioComponentInstanceNew(component, NonNull::from(&mut unit)) };
        if new_status != AUDIO_NO_ERROR || unit.is_null() {
            return Err(AudioError::CoreAudio {
                operation: "AudioComponentInstanceNew(HALOutput)",
                status: new_status,
            });
        }

        // Wrap `unit` in an incomplete `AuhalStream` immediately so any error path cleans up
        // via ordered Drop teardown without leaking the AudioUnit or `io_ctx`.
        let scratch =
            Zeroizing::new(vec![0.0_f32; config.max_frames_per_slice as usize].into_boxed_slice());
        let io_ctx = Box::into_raw(Box::new(IoProcContext {
            unit,
            rt: UnsafeCell::new(IoProcRtState { producer, scratch }),
            synthesized_host_times: AtomicU64::new(0),
            render_errors: AtomicU64::new(0),
            stopped: AtomicBool::new(false),
        }));

        let mut stream = Self {
            unit: Some(unit),
            initialized: false,
            running: false,
            granted: GrantedHardwareFormat {
                device_id: device.id,
                requested_buffer_frames: config.buffer_frames,
                granted_buffer_frames,
                max_frames_per_slice: config.max_frames_per_slice,
                sample_rate_hz: device.nominal_sample_rate_hz,
                hardware_channels: device.input_channels,
            },
            listeners: None,
            io_ctx,
            final_synthesized_host_times: 0,
        };

        // 3. Enable input on bus 1, disable output on bus 0.
        set_unit_property(
            unit,
            kAudioOutputUnitProperty_EnableIO,
            kAudioUnitScope_Input,
            AUHAL_INPUT_BUS,
            &1_u32,
            "EnableIO(Input, bus 1)",
        )?;
        set_unit_property(
            unit,
            kAudioOutputUnitProperty_EnableIO,
            kAudioUnitScope_Output,
            AUHAL_OUTPUT_BUS,
            &0_u32,
            "EnableIO(Output, bus 0)",
        )?;

        // 4. Bind the selected AudioObjectID (CoreAudio device ID).
        let dev_id: AudioObjectID = device.id;
        set_unit_property(
            unit,
            kAudioOutputUnitProperty_CurrentDevice,
            kAudioUnitScope_Global,
            AUHAL_OUTPUT_BUS,
            &dev_id,
            "CurrentDevice",
        )?;

        // 5. Query native hardware input stream format (bus 1, input scope).
        let hw_asbd = get_unit_stream_format(unit, kAudioUnitScope_Input, AUHAL_INPUT_BUS)?;
        if !hw_asbd.mSampleRate.is_finite()
            || hw_asbd.mSampleRate < (MIN_INPUT_SAMPLE_RATE_HZ as f64)
            || hw_asbd.mSampleRate > (MAX_INPUT_SAMPLE_RATE_HZ as f64)
        {
            return Err(AudioError::InvalidHardwareParameter {
                parameter: "mSampleRate",
                detail: format!("unsupported hardware sample rate: {}", hw_asbd.mSampleRate),
            });
        }
        if hw_asbd.mChannelsPerFrame == 0 {
            return Err(AudioError::InvalidHardwareParameter {
                parameter: "mChannelsPerFrame",
                detail: "device reported 0 input channels".to_owned(),
            });
        }

        // 6. Configure client mono `f32` non-interleaved format at native device sample rate
        //    (bus 1, output scope) so CoreAudio never inserts hidden OS resampling latency.
        let client_asbd = AudioStreamBasicDescription {
            mSampleRate: hw_asbd.mSampleRate,
            mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsFloat
                | kAudioFormatFlagIsPacked
                | kAudioFormatFlagIsNonInterleaved,
            mBytesPerPacket: size_of::<f32>() as u32,
            mFramesPerPacket: 1,
            mBytesPerFrame: size_of::<f32>() as u32,
            mChannelsPerFrame: 1,
            mBitsPerChannel: 32,
            mReserved: 0,
        };
        set_unit_property(
            unit,
            kAudioUnitProperty_StreamFormat,
            kAudioUnitScope_Output,
            AUHAL_INPUT_BUS,
            &client_asbd,
            "StreamFormat(Output, bus 1)",
        )?;

        // 7. Set `kAudioUnitProperty_MaximumFramesPerSlice`.
        set_unit_property(
            unit,
            kAudioUnitProperty_MaximumFramesPerSlice,
            kAudioUnitScope_Global,
            AUHAL_OUTPUT_BUS,
            &config.max_frames_per_slice,
            "MaximumFramesPerSlice",
        )?;

        stream.granted.sample_rate_hz = hw_asbd.mSampleRate.round() as u32;
        stream.granted.hardware_channels = hw_asbd.mChannelsPerFrame;

        // 8. Register hard-RT input callback pointing to the heap-stable `io_ctx`.
        let cb = AURenderCallbackStruct {
            inputProc: Some(auhal_input_callback),
            inputProcRefCon: stream.io_ctx.cast::<c_void>(),
        };
        set_unit_property(
            unit,
            kAudioOutputUnitProperty_SetInputCallback,
            kAudioUnitScope_Global,
            AUHAL_OUTPUT_BUS,
            &cb,
            "SetInputCallback",
        )?;

        // 9. Initialize AUHAL unit.
        // SAFETY: `unit` is a valid configured AUHAL AudioUnit instance.
        let init_status = unsafe { AudioUnitInitialize(unit) };
        if init_status != AUDIO_NO_ERROR {
            return Err(AudioError::CoreAudio {
                operation: "AudioUnitInitialize",
                status: init_status,
            });
        }
        stream.initialized = true;

        // 10. Install CoreAudio property listeners for hot-swap and stream changes.
        stream.listeners = Some(RouteListenerGuard::install(device.id, route_bus)?);

        // 11. Start real-time AUHAL capture.
        // SAFETY: `unit` is initialized with a valid `io_ctx` pointer kept alive until teardown.
        let start_status = unsafe { AudioOutputUnitStart(unit) };
        if start_status != AUDIO_NO_ERROR {
            return Err(AudioError::CoreAudio {
                operation: "AudioOutputUnitStart",
                status: start_status,
            });
        }
        stream.running = true;

        Ok(stream)
    }

    fn teardown(&mut self) -> AudioResult<()> {
        // 1. Unregister CoreAudio property listeners first so no route callback fires mid-teardown.
        self.listeners.take();

        let mut first_err: Option<AudioError> = None;

        // 2. Signal stop via shared atomic ref before stopping and disposing the AudioUnit.
        if !self.io_ctx.is_null() {
            // SAFETY: `self.io_ctx` remains alive until step 3 below; shared access to `stopped`
            // does not alias the RT thread's exclusive `rt` `UnsafeCell`.
            unsafe {
                (*self.io_ctx).stopped.store(true, Ordering::Release);
            }
        }
        if let Some(unit) = self.unit.take() {
            if self.running {
                // SAFETY: `unit` is a valid started AUHAL AudioUnit.
                let stop_status = unsafe { AudioOutputUnitStop(unit) };
                self.running = false;
                if stop_status != AUDIO_NO_ERROR && first_err.is_none() {
                    first_err = Some(AudioError::CoreAudio {
                        operation: "AudioOutputUnitStop",
                        status: stop_status,
                    });
                }
            }
            if self.initialized {
                // SAFETY: `unit` is stopped and valid.
                let uninit_status = unsafe { AudioUnitUninitialize(unit) };
                self.initialized = false;
                if uninit_status != AUDIO_NO_ERROR && first_err.is_none() {
                    first_err = Some(AudioError::CoreAudio {
                        operation: "AudioUnitUninitialize",
                        status: uninit_status,
                    });
                }
            }
            // SAFETY: `unit` is stopped and uninitialized; disposing releases CoreAudio resources
            // synchronously before `io_ctx` (and its `rtrb` producer / scratch buffer) is reclaimed.
            let dispose_status = unsafe { AudioComponentInstanceDispose(unit) };
            if dispose_status != AUDIO_NO_ERROR && first_err.is_none() {
                first_err = Some(AudioError::CoreAudio {
                    operation: "AudioComponentInstanceDispose",
                    status: dispose_status,
                });
            }
        }

        // 3. Reclaim and zeroize `io_ctx` strictly after the RT thread is guaranteed stopped.
        if !self.io_ctx.is_null() {
            let ptr = std::mem::replace(&mut self.io_ctx, std::ptr::null_mut());
            // SAFETY: `ptr` was created with `Box::into_raw`, CoreAudio's RT thread has been
            // synchronously stopped and disposed above, and `self.io_ctx` is now null so this
            // reclamation executes at most once.
            let mut ctx = unsafe { Box::from_raw(ptr) };
            self.final_synthesized_host_times = ctx.synthesized_host_times.load(Ordering::Relaxed);
            ctx.rt.get_mut().scratch.zeroize();
        }

        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

impl CaptureStream for AuhalStream {
    fn granted_format(&self) -> GrantedHardwareFormat {
        self.granted
    }

    fn synthesized_host_time_count(&self) -> u64 {
        if self.io_ctx.is_null() {
            self.final_synthesized_host_times
        } else {
            // SAFETY: `self.io_ctx` is non-null and live while `self` is borrowed; shared atomic
            // load does not alias the RT thread's `rt` `UnsafeCell`.
            unsafe {
                (*self.io_ctx)
                    .synthesized_host_times
                    .load(Ordering::Relaxed)
            }
        }
    }

    fn stop(&mut self) -> AudioResult<()> {
        self.teardown()
    }
}

impl Drop for AuhalStream {
    fn drop(&mut self) {
        if let Err(err) = self.teardown() {
            eprintln!("owo-audio: failed to tear down AUHAL stream on drop: {err}");
        }
    }
}

fn negotiate_buffer_frame_size(
    device_id: AudioObjectID,
    requested: RequestedBufferFrames,
    max_frames_per_slice: u32,
) -> AudioResult<u32> {
    let address = AudioObjectPropertyAddress {
        mSelector: kAudioDevicePropertyBufferFrameSize,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain,
    };
    let mut desired = requested.as_u32();
    // SAFETY: `address` and `desired` are valid stack locals matching `u32` property schema.
    // Some virtual/locked devices expose a read-only buffer frame size; we always verify
    // the actual granted frame size below via `AudioObjectGetPropertyData` and fail closed
    // if querying fails or returns a frame size outside `1..=max_frames_per_slice`.
    let _set_status = unsafe {
        AudioObjectSetPropertyData(
            device_id,
            NonNull::from(&address),
            0,
            std::ptr::null(),
            size_of::<u32>() as u32,
            NonNull::from(&mut desired).cast::<c_void>(),
        )
    };

    let mut granted: u32 = 0;
    let mut size = size_of::<u32>() as u32;
    // SAFETY: `address`, `size`, and `granted` are valid aligned stack locals.
    let get_status = unsafe {
        AudioObjectGetPropertyData(
            device_id,
            NonNull::from(&address),
            0,
            std::ptr::null(),
            NonNull::from(&mut size),
            NonNull::from(&mut granted).cast::<c_void>(),
        )
    };
    if get_status != AUDIO_NO_ERROR {
        return Err(AudioError::CoreAudio {
            operation: "AudioObjectGetPropertyData(BufferFrameSize)",
            status: get_status,
        });
    }
    if granted == 0 || granted > max_frames_per_slice {
        return Err(AudioError::InvalidHardwareParameter {
            parameter: "BufferFrameSize",
            detail: format!("granted {granted} frames outside 1..={max_frames_per_slice}"),
        });
    }
    Ok(granted)
}

fn set_unit_property<T>(
    unit: AudioUnit,
    property_id: u32,
    scope: u32,
    element: u32,
    value: &T,
    operation: &'static str,
) -> AudioResult<()> {
    // SAFETY: `unit` is a valid AudioUnit; `value` points to `size_of::<T>()` initialized bytes
    // matching the CoreAudio property schema for `property_id`.
    let status = unsafe {
        AudioUnitSetProperty(
            unit,
            property_id,
            scope,
            element,
            (value as *const T).cast::<c_void>(),
            size_of::<T>() as u32,
        )
    };
    if status != AUDIO_NO_ERROR {
        return Err(AudioError::CoreAudio { operation, status });
    }
    Ok(())
}

fn get_unit_stream_format(
    unit: AudioUnit,
    scope: u32,
    element: u32,
) -> AudioResult<AudioStreamBasicDescription> {
    let mut asbd = AudioStreamBasicDescription {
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
    // SAFETY: `unit` is a valid AudioUnit; `asbd` and `size` are valid aligned stack locals.
    let status = unsafe {
        AudioUnitGetProperty(
            unit,
            kAudioUnitProperty_StreamFormat,
            scope,
            element,
            NonNull::from(&mut asbd).cast::<c_void>(),
            NonNull::from(&mut size),
        )
    };
    if status != AUDIO_NO_ERROR {
        return Err(AudioError::CoreAudio {
            operation: "AudioUnitGetProperty(StreamFormat)",
            status,
        });
    }
    Ok(asbd)
}

#[cfg(test)]
mod tests {
    use objc2_audio_toolbox::kAudioUnitSubType_VoiceProcessingIO;

    use super::*;

    #[test]
    fn auhal_component_is_strictly_hal_output_and_never_voice_processing_io() {
        let desc = auhal_component_description();
        assert_eq!(desc.componentType, kAudioUnitType_Output);
        assert_eq!(desc.componentSubType, kAudioUnitSubType_HALOutput);
        assert_ne!(desc.componentSubType, kAudioUnitSubType_VoiceProcessingIO);
        assert_eq!(desc.componentManufacturer, kAudioUnitManufacturer_Apple);
    }

    #[test]
    fn extract_host_time_validates_flag_and_synthesizes_monotonic_fallback_when_absent() {
        let (ts_valid, hw_valid) = extract_host_time(
            AudioTimeStampFlags::HostTimeValid | AudioTimeStampFlags::SampleTimeValid,
            987_654_321,
            || 111,
        );
        assert_eq!(ts_valid, 987_654_321);
        assert!(hw_valid);

        let (ts_missing, hw_missing) =
            extract_host_time(AudioTimeStampFlags::SampleTimeValid, 987_654_321, || 222);
        assert_eq!(ts_missing, 222);
        assert!(!hw_missing);

        let (ts_zero, hw_zero) = extract_host_time(AudioTimeStampFlags::HostTimeValid, 0, || 333);
        assert_eq!(ts_zero, 333);
        assert!(!hw_zero);
    }
}
