//! CoreAudio device enumeration, Bluetooth/AirPods A2DP transport guard,
//! and lock-free route-change event bus.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use objc2_core_audio::{
    AudioObjectGetPropertyData, AudioObjectGetPropertyDataSize, AudioObjectID,
    AudioObjectPropertyAddress, kAudioDevicePropertyDeviceIsAlive,
    kAudioDevicePropertyNominalSampleRate, kAudioDevicePropertyStreamConfiguration,
    kAudioDevicePropertyTransportType, kAudioDeviceTransportTypeAggregate,
    kAudioDeviceTransportTypeBluetooth, kAudioDeviceTransportTypeBluetoothLE,
    kAudioDeviceTransportTypeBuiltIn, kAudioDeviceTransportTypePCI,
    kAudioDeviceTransportTypeThunderbolt, kAudioDeviceTransportTypeUSB,
    kAudioDeviceTransportTypeVirtual, kAudioHardwarePropertyDefaultInputDevice,
    kAudioHardwarePropertyDevices, kAudioObjectPropertyElementMain, kAudioObjectPropertyName,
    kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyScopeInput, kAudioObjectSystemObject,
    kAudioObjectUnknown,
};
use objc2_core_audio_types::AudioBufferList;

use crate::config::BluetoothPolicy;
use crate::error::{AudioError, AudioResult};

/// CoreAudio `kAudioHardwareNoError` status code (`0`).
pub(crate) const AUDIO_NO_ERROR: i32 = 0;

/// CoreAudio device transport type decoded from `kAudioDevicePropertyTransportType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportType {
    /// Built-in Mac microphone (`'bltn'`).
    BuiltIn,
    /// Wired USB microphone or audio interface (`'usb '`).
    Usb,
    /// Classic Bluetooth HFP/A2DP audio device (`'blue'`).
    Bluetooth,
    /// Bluetooth Low Energy audio device (`'blea'`).
    BluetoothLe,
    /// Thunderbolt audio interface (`'thun'`).
    Thunderbolt,
    /// PCIe audio interface (`'pci '`).
    Pci,
    /// CoreAudio Aggregate Device (`'grup'`).
    Aggregate,
    /// Virtual audio driver (e.g., loopback/CI virtual device, `'virt'`).
    Virtual,
    /// Any other CoreAudio FourCC transport type value.
    Other(u32),
}

impl TransportType {
    /// Decodes a raw CoreAudio `kAudioDevicePropertyTransportType` `u32` FourCC.
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            x if x == kAudioDeviceTransportTypeBuiltIn => Self::BuiltIn,
            x if x == kAudioDeviceTransportTypeUSB => Self::Usb,
            x if x == kAudioDeviceTransportTypeBluetooth => Self::Bluetooth,
            x if x == kAudioDeviceTransportTypeBluetoothLE => Self::BluetoothLe,
            x if x == kAudioDeviceTransportTypeThunderbolt => Self::Thunderbolt,
            x if x == kAudioDeviceTransportTypePCI => Self::Pci,
            x if x == kAudioDeviceTransportTypeAggregate => Self::Aggregate,
            x if x == kAudioDeviceTransportTypeVirtual => Self::Virtual,
            other => Self::Other(other),
        }
    }

    /// Returns `true` for Bluetooth or Bluetooth LE devices whose mic capture would
    /// force macOS to tear down stereo A2DP playback into mono HFP/SCO.
    pub const fn is_bluetooth(self) -> bool {
        matches!(self, Self::Bluetooth | Self::BluetoothLe)
    }

    /// Priority rank when choosing a non-Bluetooth fallback microphone (lower is better).
    const fn fallback_rank(self) -> u8 {
        match self {
            Self::BuiltIn => 0,
            Self::Usb => 1,
            Self::Thunderbolt => 2,
            Self::Pci => 3,
            Self::Aggregate => 4,
            Self::Virtual => 5,
            Self::Other(_) => 6,
            Self::Bluetooth | Self::BluetoothLe => u8::MAX,
        }
    }
}

/// Snapshot of a CoreAudio input device's immutable routing attributes.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioDeviceInfo {
    /// CoreAudio `AudioDeviceID`.
    pub id: u32,
    /// Human-readable device name (`kAudioObjectPropertyName`).
    pub name: String,
    /// Hardware transport type (`kAudioDevicePropertyTransportType`).
    pub transport: TransportType,
    /// Nominal hardware sample rate in Hz (`kAudioDevicePropertyNominalSampleRate`).
    pub nominal_sample_rate_hz: u32,
    /// Total input channel count across all input streams.
    pub input_channels: u32,
    /// Whether `kAudioDevicePropertyDeviceIsAlive` reported non-zero.
    pub is_alive: bool,
}

/// Explains why [`select_input_device`] chose a specific device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceSelectionReason {
    /// System default input device was already a non-Bluetooth live input.
    SystemDefault,
    /// System default was Bluetooth/BluetoothLE and `allow_bluetooth_mic` is `false`;
    /// automatically pinned to a built-in/wired input to keep AirPods A2DP stereo intact.
    BluetoothGuardFallback,
    /// System default was Bluetooth/BluetoothLE and `allow_bluetooth_mic` was explicitly enabled.
    BluetoothExplicitlyAllowed,
    /// System default device was unavailable or lacked input channels; selected best live input.
    BestAvailableFallback,
}

/// Result of applying the Bluetooth/A2DP guard and input selection policy.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceSelection {
    /// Chosen input device.
    pub device: AudioDeviceInfo,
    /// Why this device was selected.
    pub reason: DeviceSelectionReason,
    /// Non-empty when a Bluetooth default input was bypassed to protect A2DP output.
    pub bypassed_bluetooth_device: Option<String>,
}

/// Pure device-selection policy enforcing the Bluetooth/AirPods A2DP guard.
///
/// Inspects the system default input device's [`TransportType`]. When it is
/// [`TransportType::Bluetooth`] or [`TransportType::BluetoothLe`] and
/// `policy.allow_bluetooth_mic` is `false`, automatically selects the best
/// available live non-Bluetooth input (`BuiltIn` -> `Usb` -> `Thunderbolt` ->
/// `Pci` -> `Aggregate` -> `Virtual`) instead of degrading AirPods A2DP to HFP.
pub fn select_input_device(
    devices: &[AudioDeviceInfo],
    default_device_id: Option<u32>,
    policy: &BluetoothPolicy,
) -> AudioResult<DeviceSelection> {
    let default_dev = default_device_id.and_then(|id| {
        devices
            .iter()
            .find(|dev| dev.id == id && dev.is_alive && dev.input_channels > 0)
    });

    if let Some(dev) = default_dev {
        if !dev.transport.is_bluetooth() {
            return Ok(DeviceSelection {
                device: dev.clone(),
                reason: DeviceSelectionReason::SystemDefault,
                bypassed_bluetooth_device: None,
            });
        }
        if policy.allow_bluetooth_mic {
            return Ok(DeviceSelection {
                device: dev.clone(),
                reason: DeviceSelectionReason::BluetoothExplicitlyAllowed,
                bypassed_bluetooth_device: None,
            });
        }

        // Default is Bluetooth and override is disabled: pin to best non-Bluetooth input.
        if let Some(fallback) = best_non_bluetooth_input(devices) {
            return Ok(DeviceSelection {
                device: fallback.clone(),
                reason: DeviceSelectionReason::BluetoothGuardFallback,
                bypassed_bluetooth_device: Some(dev.name.clone()),
            });
        }

        return Err(AudioError::BluetoothCaptureBlocked {
            device_name: dev.name.clone(),
        });
    }

    // No usable default input device: choose best live input respecting Bluetooth policy.
    if let Some(fallback) = best_non_bluetooth_input(devices) {
        return Ok(DeviceSelection {
            device: fallback.clone(),
            reason: DeviceSelectionReason::BestAvailableFallback,
            bypassed_bluetooth_device: None,
        });
    }

    if policy.allow_bluetooth_mic
        && let Some(bt) = devices
            .iter()
            .find(|dev| dev.is_alive && dev.input_channels > 0 && dev.transport.is_bluetooth())
    {
        return Ok(DeviceSelection {
            device: bt.clone(),
            reason: DeviceSelectionReason::BluetoothExplicitlyAllowed,
            bypassed_bluetooth_device: None,
        });
    }

    if let Some(bt) = devices
        .iter()
        .find(|dev| dev.is_alive && dev.input_channels > 0 && dev.transport.is_bluetooth())
    {
        return Err(AudioError::BluetoothCaptureBlocked {
            device_name: bt.name.clone(),
        });
    }

    Err(AudioError::NoInputDevice)
}

fn best_non_bluetooth_input(devices: &[AudioDeviceInfo]) -> Option<&AudioDeviceInfo> {
    devices
        .iter()
        .filter(|dev| dev.is_alive && dev.input_channels > 0 && !dev.transport.is_bluetooth())
        .min_by_key(|dev| (dev.transport.fallback_rank(), dev.id))
}

/// CoreAudio route and hardware change events forwarded off-RT to the audio supervisor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteEvent {
    /// `kAudioHardwarePropertyDefaultInputDevice` changed on `kAudioObjectSystemObject`.
    DefaultInputDeviceChanged,
    /// `kAudioHardwarePropertyDevices` changed (hot-plug or unplug).
    DevicesChanged,
    /// `kAudioDevicePropertyNominalSampleRate` changed on the active capture device.
    NominalSampleRateChanged,
    /// `kAudioDevicePropertyBufferFrameSize` changed on the active capture device.
    BufferFrameSizeChanged,
    /// `kAudioDevicePropertyDeviceIsAlive` fired on the active capture device.
    DeviceIsAliveChanged,
}

impl RouteEvent {
    const BIT_DEFAULT_INPUT: u32 = 1 << 0;
    const BIT_DEVICES: u32 = 1 << 1;
    const BIT_SAMPLE_RATE: u32 = 1 << 2;
    const BIT_BUFFER_FRAMES: u32 = 1 << 3;
    const BIT_DEVICE_ALIVE: u32 = 1 << 4;

    const ALL_ORDERED: [(u32, Self); 5] = [
        (Self::BIT_DEVICE_ALIVE, Self::DeviceIsAliveChanged),
        (Self::BIT_DEFAULT_INPUT, Self::DefaultInputDeviceChanged),
        (Self::BIT_DEVICES, Self::DevicesChanged),
        (Self::BIT_SAMPLE_RATE, Self::NominalSampleRateChanged),
        (Self::BIT_BUFFER_FRAMES, Self::BufferFrameSizeChanged),
    ];

    const fn bit(self) -> u32 {
        match self {
            Self::DefaultInputDeviceChanged => Self::BIT_DEFAULT_INPUT,
            Self::DevicesChanged => Self::BIT_DEVICES,
            Self::NominalSampleRateChanged => Self::BIT_SAMPLE_RATE,
            Self::BufferFrameSizeChanged => Self::BIT_BUFFER_FRAMES,
            Self::DeviceIsAliveChanged => Self::BIT_DEVICE_ALIVE,
        }
    }
}

/// Wait-free, MPSC-safe, zero-allocation event bus for CoreAudio property listeners.
///
/// CoreAudio dispatches `AudioObjectAddPropertyListener` callbacks on arbitrary
/// `coreaudiod` HAL threads. Recording events via an atomic bitmask is lock-free,
/// multi-producer safe, never allocates, and never drops an event class.
#[derive(Debug, Default)]
pub struct RouteEventBus {
    pending_bits: AtomicU32,
    total_signals: AtomicU64,
}

impl RouteEventBus {
    /// Creates an empty route event bus.
    pub const fn new() -> Self {
        Self {
            pending_bits: AtomicU32::new(0),
            total_signals: AtomicU64::new(0),
        }
    }

    /// Signals a route change from any thread (real-time and HAL-callback safe).
    pub fn signal(&self, event: RouteEvent) {
        self.pending_bits.fetch_or(event.bit(), Ordering::Release);
        self.total_signals.fetch_add(1, Ordering::Relaxed);
    }

    /// Returns `true` if at least one unconsumed route event is pending.
    pub fn has_pending(&self) -> bool {
        self.pending_bits.load(Ordering::Acquire) != 0
    }

    /// Atomically drains all pending event classes into a fixed-order list.
    pub fn drain_events(&self) -> Vec<RouteEvent> {
        let bits = self.pending_bits.swap(0, Ordering::AcqRel);
        if bits == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(RouteEvent::ALL_ORDERED.len());
        for (mask, event) in RouteEvent::ALL_ORDERED {
            if (bits & mask) != 0 {
                out.push(event);
            }
        }
        out
    }

    /// Total number of raw listener notifications recorded since creation.
    pub fn total_signals(&self) -> u64 {
        self.total_signals.load(Ordering::Relaxed)
    }
}

/// Seam abstracting CoreAudio device enumeration for headless testing (`PROG-038`).
pub trait AudioHardwareBackend: Send + Sync {
    /// Returns the system default input `AudioDeviceID`, or `None` if unknown/absent.
    fn default_input_device_id(&self) -> AudioResult<Option<u32>>;

    /// Enumerates all known CoreAudio devices with their input capabilities.
    fn list_devices(&self) -> AudioResult<Vec<AudioDeviceInfo>>;
}

/// Real macOS CoreAudio hardware backend querying `kAudioObjectSystemObject`.
#[derive(Debug, Default, Clone, Copy)]
pub struct CoreAudioHardware;

impl AudioHardwareBackend for CoreAudioHardware {
    fn default_input_device_id(&self) -> AudioResult<Option<u32>> {
        let address = AudioObjectPropertyAddress {
            mSelector: kAudioHardwarePropertyDefaultInputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain,
        };
        let mut device_id: AudioObjectID = kAudioObjectUnknown;
        let mut size = size_of::<AudioObjectID>() as u32;
        // SAFETY: `address`, `size`, and `device_id` are valid, aligned stack values
        // matching CoreAudio's `AudioDeviceID` property schema for `kAudioHardwarePropertyDefaultInputDevice`.
        let status = unsafe {
            AudioObjectGetPropertyData(
                kAudioObjectSystemObject as AudioObjectID,
                NonNull::from(&address),
                0,
                std::ptr::null(),
                NonNull::from(&mut size),
                NonNull::from(&mut device_id).cast::<c_void>(),
            )
        };
        if status != AUDIO_NO_ERROR {
            return Err(AudioError::CoreAudio {
                operation: "AudioObjectGetPropertyData(DefaultInputDevice)",
                status,
            });
        }
        if device_id == kAudioObjectUnknown {
            Ok(None)
        } else {
            Ok(Some(device_id))
        }
    }

    fn list_devices(&self) -> AudioResult<Vec<AudioDeviceInfo>> {
        let address = AudioObjectPropertyAddress {
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain,
        };
        let mut byte_size: u32 = 0;
        // SAFETY: `address` and `byte_size` are valid stack locals; CoreAudio writes
        // the byte length of the `AudioDeviceID` array into `byte_size`.
        let size_status = unsafe {
            AudioObjectGetPropertyDataSize(
                kAudioObjectSystemObject as AudioObjectID,
                NonNull::from(&address),
                0,
                std::ptr::null(),
                NonNull::from(&mut byte_size),
            )
        };
        if size_status != AUDIO_NO_ERROR {
            return Err(AudioError::CoreAudio {
                operation: "AudioObjectGetPropertyDataSize(Devices)",
                status: size_status,
            });
        }
        let count = (byte_size as usize) / size_of::<AudioObjectID>();
        if count == 0 {
            return Ok(Vec::new());
        }

        let mut ids: Vec<AudioObjectID> = vec![0; count];
        let mut actual_size = byte_size;
        let Some(ids_ptr) = NonNull::new(ids.as_mut_ptr()) else {
            return Ok(Vec::new());
        };
        // SAFETY: `ids` has capacity `count * size_of::<AudioDeviceID>() == actual_size`
        // bytes and is properly aligned for `AudioDeviceID` (`u32`).
        let data_status = unsafe {
            AudioObjectGetPropertyData(
                kAudioObjectSystemObject as AudioObjectID,
                NonNull::from(&address),
                0,
                std::ptr::null(),
                NonNull::from(&mut actual_size),
                ids_ptr.cast::<c_void>(),
            )
        };
        if data_status != AUDIO_NO_ERROR {
            return Err(AudioError::CoreAudio {
                operation: "AudioObjectGetPropertyData(Devices)",
                status: data_status,
            });
        }
        let filled = (actual_size as usize) / size_of::<AudioObjectID>();
        ids.truncate(filled);

        let mut result = Vec::with_capacity(ids.len());
        for id in ids {
            if let Ok(info) = query_device_info(id) {
                result.push(info);
            }
        }
        Ok(result)
    }
}

fn query_device_info(device_id: AudioObjectID) -> AudioResult<AudioDeviceInfo> {
    let transport_raw = query_u32_property(
        device_id,
        kAudioDevicePropertyTransportType,
        kAudioObjectPropertyScopeGlobal,
    )
    .unwrap_or(0);
    let alive_raw = query_u32_property(
        device_id,
        kAudioDevicePropertyDeviceIsAlive,
        kAudioObjectPropertyScopeGlobal,
    )
    .unwrap_or(0);
    let sample_rate_f64 = query_f64_property(
        device_id,
        kAudioDevicePropertyNominalSampleRate,
        kAudioObjectPropertyScopeGlobal,
    )
    .unwrap_or(0.0);
    let nominal_sample_rate_hz = if sample_rate_f64.is_finite()
        && sample_rate_f64 >= 0.0
        && sample_rate_f64 <= u32::MAX as f64
    {
        sample_rate_f64.round() as u32
    } else {
        0
    };
    let input_channels = query_input_channel_count(device_id).unwrap_or(0);
    let name = query_device_name(device_id).unwrap_or_else(|| format!("AudioDevice({device_id})"));

    Ok(AudioDeviceInfo {
        id: device_id,
        name,
        transport: TransportType::from_raw(transport_raw),
        nominal_sample_rate_hz,
        input_channels,
        is_alive: alive_raw != 0,
    })
}

fn query_u32_property(object_id: AudioObjectID, selector: u32, scope: u32) -> AudioResult<u32> {
    let address = AudioObjectPropertyAddress {
        mSelector: selector,
        mScope: scope,
        mElement: kAudioObjectPropertyElementMain,
    };
    let mut value: u32 = 0;
    let mut size = size_of::<u32>() as u32;
    // SAFETY: `address`, `size`, and `value` are valid aligned stack locals matching `u32` property size.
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
    if status != AUDIO_NO_ERROR {
        return Err(AudioError::CoreAudio {
            operation: "AudioObjectGetPropertyData(u32)",
            status,
        });
    }
    Ok(value)
}

fn query_f64_property(object_id: AudioObjectID, selector: u32, scope: u32) -> AudioResult<f64> {
    let address = AudioObjectPropertyAddress {
        mSelector: selector,
        mScope: scope,
        mElement: kAudioObjectPropertyElementMain,
    };
    let mut value: f64 = 0.0;
    let mut size = size_of::<f64>() as u32;
    // SAFETY: `address`, `size`, and `value` are valid aligned stack locals matching `f64` property size.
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
    if status != AUDIO_NO_ERROR {
        return Err(AudioError::CoreAudio {
            operation: "AudioObjectGetPropertyData(f64)",
            status,
        });
    }
    Ok(value)
}

fn query_input_channel_count(device_id: AudioObjectID) -> AudioResult<u32> {
    let address = AudioObjectPropertyAddress {
        mSelector: kAudioDevicePropertyStreamConfiguration,
        mScope: kAudioObjectPropertyScopeInput,
        mElement: kAudioObjectPropertyElementMain,
    };
    let mut byte_size: u32 = 0;
    // SAFETY: `address` and `byte_size` are valid aligned stack locals.
    let size_status = unsafe {
        AudioObjectGetPropertyDataSize(
            device_id,
            NonNull::from(&address),
            0,
            std::ptr::null(),
            NonNull::from(&mut byte_size),
        )
    };
    if size_status != AUDIO_NO_ERROR || (byte_size as usize) < size_of::<AudioBufferList>() {
        return Ok(0);
    }

    // Allocate aligned `u64` backing storage so the pointer satisfies `AudioBufferList` alignment.
    let words = (byte_size as usize).div_ceil(size_of::<u64>());
    let mut raw_buf = vec![0_u64; words];
    let mut actual_size = byte_size;
    let Some(buf_ptr) = NonNull::new(raw_buf.as_mut_ptr()) else {
        return Ok(0);
    };
    // SAFETY: `raw_buf` is 8-byte aligned (>= align_of::<AudioBufferList>()) and at least `actual_size` bytes.
    let status = unsafe {
        AudioObjectGetPropertyData(
            device_id,
            NonNull::from(&address),
            0,
            std::ptr::null(),
            NonNull::from(&mut actual_size),
            buf_ptr.cast::<c_void>(),
        )
    };
    if status != AUDIO_NO_ERROR || (actual_size as usize) < size_of::<AudioBufferList>() {
        return Ok(0);
    }

    // SAFETY: CoreAudio populated a valid `AudioBufferList` header and `mNumberBuffers` entries
    // within `actual_size` bytes inside `raw_buf`. We bound `mNumberBuffers` against `actual_size`.
    let channels = unsafe {
        let abl = &*buf_ptr.as_ptr().cast::<AudioBufferList>();
        let header_offset = std::mem::offset_of!(AudioBufferList, mBuffers);
        let max_buffers = (actual_size as usize).saturating_sub(header_offset)
            / size_of::<objc2_core_audio_types::AudioBuffer>();
        let num_buffers = (abl.mNumberBuffers as usize).min(max_buffers);
        let buffers_ptr = abl.mBuffers.as_ptr();
        let mut total: u32 = 0;
        for idx in 0..num_buffers {
            total = total.saturating_add((*buffers_ptr.add(idx)).mNumberChannels);
        }
        total
    };
    Ok(channels)
}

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

const CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

fn query_device_name(device_id: AudioObjectID) -> Option<String> {
    let address = AudioObjectPropertyAddress {
        mSelector: kAudioObjectPropertyName,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain,
    };
    let mut cf_name: *const c_void = std::ptr::null();
    let mut size = size_of::<*const c_void>() as u32;
    // SAFETY: `address`, `size`, and `cf_name` are valid stack locals; CoreAudio writes a retained
    // `CFStringRef` into `cf_name` on success (`AUDIO_NO_ERROR`), which we release below.
    let status = unsafe {
        AudioObjectGetPropertyData(
            device_id,
            NonNull::from(&address),
            0,
            std::ptr::null(),
            NonNull::from(&mut size),
            NonNull::from(&mut cf_name).cast::<c_void>(),
        )
    };
    if status != AUDIO_NO_ERROR || cf_name.is_null() {
        return None;
    }

    let mut c_buf = [0_i8; 256];
    // SAFETY: `cf_name` is a non-null `CFStringRef` retained by CoreAudio; `c_buf` is a writable
    // 256-byte buffer; we always call `CFRelease(cf_name)` before returning.
    let ok = unsafe {
        let converted = CFStringGetCString(
            cf_name,
            c_buf.as_mut_ptr(),
            c_buf.len() as isize,
            CF_STRING_ENCODING_UTF8,
        );
        CFRelease(cf_name);
        converted != 0
    };
    if !ok {
        return None;
    }

    // SAFETY: `CFStringGetCString` guarantees NUL-termination inside `c_buf` when returning non-zero.
    let c_str = unsafe { std::ffi::CStr::from_ptr(c_buf.as_ptr()) };
    Some(c_str.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev(id: u32, name: &str, transport: TransportType, channels: u32) -> AudioDeviceInfo {
        AudioDeviceInfo {
            id,
            name: name.to_string(),
            transport,
            nominal_sample_rate_hz: 48_000,
            input_channels: channels,
            is_alive: true,
        }
    }

    #[test]
    fn bluetooth_default_is_bypassed_for_builtin_or_usb_by_default() -> AudioResult<()> {
        let devices = vec![
            dev(10, "AirPods Pro", TransportType::Bluetooth, 1),
            dev(20, "USB Studio Mic", TransportType::Usb, 2),
            dev(30, "MacBook Built-in Mic", TransportType::BuiltIn, 1),
        ];
        let selection = select_input_device(&devices, Some(10), &BluetoothPolicy::default())?;
        assert_eq!(selection.device.id, 30);
        assert_eq!(
            selection.reason,
            DeviceSelectionReason::BluetoothGuardFallback
        );
        assert_eq!(
            selection.bypassed_bluetooth_device.as_deref(),
            Some("AirPods Pro")
        );
        Ok(())
    }

    #[test]
    fn bluetooth_le_default_falls_back_to_usb_when_no_builtin_present() -> AudioResult<()> {
        let devices = vec![
            dev(11, "BT LE Headset", TransportType::BluetoothLe, 1),
            dev(22, "Wired USB Mic", TransportType::Usb, 1),
        ];
        let selection = select_input_device(&devices, Some(11), &BluetoothPolicy::default())?;
        assert_eq!(selection.device.id, 22);
        assert_eq!(
            selection.reason,
            DeviceSelectionReason::BluetoothGuardFallback
        );
        Ok(())
    }

    #[test]
    fn bluetooth_only_fails_closed_unless_explicitly_allowed() -> AudioResult<()> {
        let devices = vec![dev(10, "AirPods Max", TransportType::Bluetooth, 1)];
        let blocked = select_input_device(&devices, Some(10), &BluetoothPolicy::default());
        assert!(matches!(
            blocked,
            Err(AudioError::BluetoothCaptureBlocked { ref device_name })
                if device_name == "AirPods Max"
        ));

        let allowed = select_input_device(
            &devices,
            Some(10),
            &BluetoothPolicy {
                allow_bluetooth_mic: true,
            },
        )?;
        assert_eq!(allowed.device.id, 10);
        assert_eq!(
            allowed.reason,
            DeviceSelectionReason::BluetoothExplicitlyAllowed
        );
        Ok(())
    }

    #[test]
    fn wired_default_is_preserved_without_override() -> AudioResult<()> {
        let devices = vec![
            dev(20, "USB Condenser", TransportType::Usb, 1),
            dev(30, "Built-in Mic", TransportType::BuiltIn, 1),
        ];
        let selection = select_input_device(&devices, Some(20), &BluetoothPolicy::default())?;
        assert_eq!(selection.device.id, 20);
        assert_eq!(selection.reason, DeviceSelectionReason::SystemDefault);
        assert!(selection.bypassed_bluetooth_device.is_none());
        Ok(())
    }

    #[test]
    fn dead_or_output_only_devices_are_ignored() {
        let mut dead = dev(1, "Dead Mic", TransportType::BuiltIn, 1);
        dead.is_alive = false;
        let output_only = dev(2, "Speakers", TransportType::BuiltIn, 0);
        let err = select_input_device(&[dead, output_only], Some(1), &BluetoothPolicy::default());
        assert!(matches!(err, Err(AudioError::NoInputDevice)));
    }

    #[test]
    fn transport_type_decodes_coreaudio_fourccs() {
        assert_eq!(
            TransportType::from_raw(kAudioDeviceTransportTypeBuiltIn),
            TransportType::BuiltIn
        );
        assert_eq!(
            TransportType::from_raw(kAudioDeviceTransportTypeUSB),
            TransportType::Usb
        );
        assert_eq!(
            TransportType::from_raw(kAudioDeviceTransportTypeBluetooth),
            TransportType::Bluetooth
        );
        assert_eq!(
            TransportType::from_raw(kAudioDeviceTransportTypeBluetoothLE),
            TransportType::BluetoothLe
        );
        assert!(TransportType::Bluetooth.is_bluetooth());
        assert!(TransportType::BluetoothLe.is_bluetooth());
        assert!(!TransportType::BuiltIn.is_bluetooth());
    }

    #[test]
    fn route_event_bus_coalesces_distinct_events_lock_free() {
        let bus = RouteEventBus::new();
        assert!(!bus.has_pending());
        bus.signal(RouteEvent::NominalSampleRateChanged);
        bus.signal(RouteEvent::DefaultInputDeviceChanged);
        bus.signal(RouteEvent::NominalSampleRateChanged);
        assert!(bus.has_pending());
        assert_eq!(bus.total_signals(), 3);

        let drained = bus.drain_events();
        assert_eq!(
            drained,
            vec![
                RouteEvent::DefaultInputDeviceChanged,
                RouteEvent::NominalSampleRateChanged
            ]
        );
        assert!(!bus.has_pending());
        assert!(bus.drain_events().is_empty());
    }
}
