//! Typed domain errors for `owo-audio`.

use owo_core::OwoError;

/// Result alias using [`AudioError`].
pub type AudioResult<T> = Result<T, AudioError>;

/// Typed error covering audio configuration, CoreAudio HAL/AUHAL operations,
/// Bluetooth policy enforcement, RT workgroups, DSP/resampling, pre-roll, and VAD.
#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    /// Audio configuration parameter failed validation.
    #[error("invalid audio configuration field `{field}`: {reason}")]
    InvalidConfig {
        /// Name of the invalid configuration field.
        field: &'static str,
        /// Explanation of why the configuration value was rejected.
        reason: String,
    },

    /// No eligible input audio device is currently available.
    #[error("no eligible audio input device available")]
    NoInputDevice,

    /// Default input is Bluetooth/BluetoothLE and `allow_bluetooth_mic` is false,
    /// with no wired or built-in fallback microphone present.
    #[error(
        "bluetooth microphone `{device_name}` blocked to preserve A2DP output and no built-in/USB fallback is available"
    )]
    BluetoothCaptureBlocked {
        /// Display name of the blocked Bluetooth input device.
        device_name: String,
    },

    /// CoreAudio or AudioToolbox API call returned a non-zero `OSStatus`.
    #[error("CoreAudio `{operation}` failed with OSStatus {status}")]
    CoreAudio {
        /// Static description of the failing CoreAudio operation.
        operation: &'static str,
        /// Platform `OSStatus` error code returned by CoreAudio / AudioToolbox.
        status: i32,
    },

    /// Requested AudioComponent (`kAudioUnitSubType_HALOutput`) could not be found.
    #[error("CoreAudio HALOutput component not found")]
    AudioComponentNotFound,

    /// Hardware returned an invalid or unsupported stream parameter (e.g., 0 Hz or 0 frames).
    #[error("invalid hardware audio parameter `{parameter}`: {detail}")]
    InvalidHardwareParameter {
        /// Parameter name returned by CoreAudio.
        parameter: &'static str,
        /// Description of the invalid value.
        detail: String,
    },

    /// Operating system rejected a Mach `os_workgroup_join` call.
    #[error("os_workgroup_join failed with errno {errno}")]
    WorkgroupJoinFailed {
        /// POSIX errno returned by `os_workgroup_join`.
        errno: i32,
    },

    /// Frame slice passed to a VAD engine or DSP kernel did not match the required length.
    #[error("invalid frame length: expected {expected} samples, got {actual}")]
    InvalidFrameLength {
        /// Required frame length in samples.
        expected: usize,
        /// Actual slice length provided by the caller.
        actual: usize,
    },

    /// Caller supplied a NaN or infinite floating-point sample.
    #[error("non-finite audio sample detected during {context}")]
    NonFiniteSample {
        /// Processing stage where the non-finite sample was rejected.
        context: &'static str,
    },

    /// Requested pre-roll duration fell outside the ring's supported window.
    #[error("pre-roll duration {requested_ms} ms out of range ({min_ms}..={max_ms} ms)")]
    InvalidPreRollDuration {
        /// Duration requested by the caller in milliseconds.
        requested_ms: u16,
        /// Minimum allowed duration in milliseconds.
        min_ms: u16,
        /// Maximum allowed duration in milliseconds.
        max_ms: u16,
    },

    /// Output slice passed to a DSP or resampling kernel was too small.
    #[error("output buffer too small for {operation}: need {needed}, capacity {capacity}")]
    OutputBufferTooSmall {
        /// Kernel or stage requiring output capacity.
        operation: &'static str,
        /// Required output sample count.
        needed: usize,
        /// Caller-provided output slice length.
        capacity: usize,
    },

    /// Checked integer arithmetic overflowed in audio sample/timestamp calculations.
    #[error("arithmetic overflow during {context}")]
    ArithmeticOverflow {
        /// Static description of the overflowing calculation.
        context: &'static str,
    },

    /// Underlying `owo-core` domain or memory hygiene error.
    #[error(transparent)]
    Core(#[from] OwoError),
}
