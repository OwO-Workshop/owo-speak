//! Apple Silicon P-core real-time workgroup integration (`kAudioDevicePropertyIOThreadOSWorkgroup`).
//!
//! Queries the HAL I/O thread's `os_workgroup_t` from the active capture device and joins
//! the DSP/VAD worker thread via an RAII `!Send` guard (`os_workgroup_join` / `os_workgroup_leave`)
//! so XNU co-schedules the worker with `coreaudiod` P-core deadlines instead of stranding it
//! on E-cores under thermal/CPU load.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::mem::size_of;
use std::ptr::NonNull;

use objc2_core_audio::{
    AudioObjectGetPropertyData, AudioObjectID, AudioObjectPropertyAddress,
    kAudioDevicePropertyIOThreadOSWorkgroup, kAudioObjectPropertyElementMain,
    kAudioObjectPropertyScopeGlobal,
};

use crate::device::AUDIO_NO_ERROR;
use crate::error::{AudioError, AudioResult};

/// LP64 opaque join-token byte length verified in macOS SDK `usr/include/os/workgroup_base.h`.
const OS_WORKGROUP_JOIN_TOKEN_OPAQUE_LEN: usize = 36;

/// Opaque Mach `os_workgroup_join_token_s` layout for `aarch64-apple-darwin` (`__LP64__`).
#[repr(C)]
#[derive(Clone, Copy)]
struct OsWorkgroupJoinToken {
    sig: u32,
    opaque: [u8; OS_WORKGROUP_JOIN_TOKEN_OPAQUE_LEN],
}

impl Default for OsWorkgroupJoinToken {
    fn default() -> Self {
        Self {
            sig: 0,
            opaque: [0; OS_WORKGROUP_JOIN_TOKEN_OPAQUE_LEN],
        }
    }
}

#[link(name = "System", kind = "framework")]
unsafe extern "C" {
    fn os_workgroup_join(wg: *mut c_void, token_out: *mut OsWorkgroupJoinToken) -> libc::c_int;
    fn os_workgroup_leave(wg: *mut c_void, token: *mut OsWorkgroupJoinToken);
    fn os_release(object: *mut c_void);
}

/// Reason a capture device could not supply an Apple Silicon HAL I/O workgroup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkgroupUnavailableReason {
    /// Device returned a CoreAudio status indicating `'oswg'` is unsupported (common on
    /// virtual, aggregate, or headless CI audio devices).
    PropertyUnsupported {
        /// CoreAudio `OSStatus` returned when querying `kAudioDevicePropertyIOThreadOSWorkgroup`.
        status: i32,
    },
    /// CoreAudio returned a null `os_workgroup_t` handle.
    NullHandle,
}

/// Outcome of attempting to join a device's HAL I/O RT workgroup.
#[derive(Debug)]
pub enum WorkgroupStatus {
    /// Current worker thread is actively joined; leaving happens automatically on drop.
    Joined(WorkgroupJoinGuard),
    /// Device does not expose an RT workgroup; worker continues safely without joining.
    Unavailable(WorkgroupUnavailableReason),
}

impl WorkgroupStatus {
    /// Returns `true` when the worker thread successfully joined an OS workgroup.
    pub fn is_joined(&self) -> bool {
        matches!(self, Self::Joined(_))
    }
}

/// Internal vtable allowing real Mach `os_workgroup` calls and deterministic headless tests.
trait WorkgroupRelease: std::fmt::Debug {
    fn leave_and_release(&mut self);
}

struct MachWorkgroupHandle {
    wg: NonNull<c_void>,
    token: OsWorkgroupJoinToken,
    left: bool,
}

impl std::fmt::Debug for MachWorkgroupHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MachWorkgroupHandle")
            .field("left", &self.left)
            .finish()
    }
}

impl WorkgroupRelease for MachWorkgroupHandle {
    fn leave_and_release(&mut self) {
        if self.left {
            return;
        }
        self.left = true;
        // SAFETY: `self.wg` is a valid retained `os_workgroup_t` obtained from CoreAudio,
        // `self.token` was populated by a successful `os_workgroup_join` on this exact thread
        // (enforced by `!Send` on `WorkgroupJoinGuard`), and we release the retained handle
        // with `os_release` immediately after leaving.
        unsafe {
            os_workgroup_leave(self.wg.as_ptr(), &raw mut self.token);
            os_release(self.wg.as_ptr());
        }
    }
}

/// RAII guard representing membership of the current thread in an audio I/O `os_workgroup`.
///
/// Intentionally `!Send` and `!Sync`: Apple's `os_workgroup_leave` contract requires the
/// exact thread that called `os_workgroup_join` to leave before exiting.
#[derive(Debug)]
pub struct WorkgroupJoinGuard {
    inner: Box<dyn WorkgroupRelease>,
    _not_send_or_sync: PhantomData<*const ()>,
}

impl Drop for WorkgroupJoinGuard {
    fn drop(&mut self) {
        self.inner.leave_and_release();
    }
}

/// Seam abstracting `kAudioDevicePropertyIOThreadOSWorkgroup` lookup and join (`PROG-038`).
pub trait WorkgroupOps: Send + Sync {
    /// Attempts to query and join the HAL I/O workgroup for `device_id` on the calling thread.
    ///
    /// Returns `Ok(WorkgroupStatus::Unavailable(_))` when a virtual/headless device does not
    /// expose `'oswg'`, and `Err(AudioError::WorkgroupJoinFailed)` only when a valid workgroup
    /// exists but `os_workgroup_join` fails with a non-zero errno.
    fn join_device_workgroup(&self, device_id: u32) -> AudioResult<WorkgroupStatus>;
}

/// Real Apple Silicon CoreAudio + Mach `os_workgroup` implementation.
#[derive(Debug, Default, Clone, Copy)]
pub struct MachWorkgroupOps;

impl WorkgroupOps for MachWorkgroupOps {
    fn join_device_workgroup(&self, device_id: u32) -> AudioResult<WorkgroupStatus> {
        let address = AudioObjectPropertyAddress {
            mSelector: kAudioDevicePropertyIOThreadOSWorkgroup,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain,
        };
        let mut raw_wg: *mut c_void = std::ptr::null_mut();
        let mut size = size_of::<*mut c_void>() as u32;

        // SAFETY: `address`, `size`, and `raw_wg` are valid aligned stack locals matching
        // `kAudioDevicePropertyIOThreadOSWorkgroup` (`os_workgroup_t` pointer). On success,
        // CoreAudio returns a retained `os_workgroup_t` that we own and release via `os_release`.
        let status = unsafe {
            AudioObjectGetPropertyData(
                device_id as AudioObjectID,
                NonNull::from(&address),
                0,
                std::ptr::null(),
                NonNull::from(&mut size),
                NonNull::from(&mut raw_wg).cast::<c_void>(),
            )
        };
        if status != AUDIO_NO_ERROR {
            return Ok(WorkgroupStatus::Unavailable(
                WorkgroupUnavailableReason::PropertyUnsupported { status },
            ));
        }

        let Some(wg) = NonNull::new(raw_wg) else {
            return Ok(WorkgroupStatus::Unavailable(
                WorkgroupUnavailableReason::NullHandle,
            ));
        };

        let mut token = OsWorkgroupJoinToken::default();
        // SAFETY: `wg` is a valid non-null `os_workgroup_t` returned by CoreAudio and `token`
        // is a properly sized, aligned LP64 `os_workgroup_join_token_s` on the stack.
        let rc = unsafe { os_workgroup_join(wg.as_ptr(), &raw mut token) };
        if rc != 0 {
            // SAFETY: Join failed, so we must still release the retained `os_workgroup_t` handle.
            unsafe { os_release(wg.as_ptr()) };
            return Err(AudioError::WorkgroupJoinFailed { errno: rc });
        }

        Ok(WorkgroupStatus::Joined(WorkgroupJoinGuard {
            inner: Box::new(MachWorkgroupHandle {
                wg,
                token,
                left: false,
            }),
            _not_send_or_sync: PhantomData,
        }))
    }
}

/// Constructs a synthetic `WorkgroupJoinGuard` for headless unit/integration tests.
#[cfg(test)]
pub(crate) fn mock_joined_guard(
    leave_counter: std::sync::Arc<std::sync::atomic::AtomicUsize>,
) -> WorkgroupJoinGuard {
    #[derive(Debug)]
    struct MockRelease {
        counter: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        left: bool,
    }
    impl WorkgroupRelease for MockRelease {
        fn leave_and_release(&mut self) {
            if !self.left {
                self.left = true;
                self.counter
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }
    }
    WorkgroupJoinGuard {
        inner: Box::new(MockRelease {
            counter: leave_counter,
            left: false,
        }),
        _not_send_or_sync: PhantomData,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    struct StubWorkgroupOps {
        mode: StubMode,
        leaves: Arc<AtomicUsize>,
    }

    enum StubMode {
        JoinSuccess,
        Unsupported(i32),
        JoinError(i32),
    }

    impl WorkgroupOps for StubWorkgroupOps {
        fn join_device_workgroup(&self, _device_id: u32) -> AudioResult<WorkgroupStatus> {
            match self.mode {
                StubMode::JoinSuccess => Ok(WorkgroupStatus::Joined(mock_joined_guard(
                    Arc::clone(&self.leaves),
                ))),
                StubMode::Unsupported(status) => Ok(WorkgroupStatus::Unavailable(
                    WorkgroupUnavailableReason::PropertyUnsupported { status },
                )),
                StubMode::JoinError(errno) => Err(AudioError::WorkgroupJoinFailed { errno }),
            }
        }
    }

    #[test]
    fn join_token_matches_apple_lp64_abi_size() {
        assert_eq!(size_of::<OsWorkgroupJoinToken>(), 40);
    }

    #[test]
    fn raii_guard_leaves_workgroup_exactly_once_on_drop() -> AudioResult<()> {
        let leaves = Arc::new(AtomicUsize::new(0));
        let ops = StubWorkgroupOps {
            mode: StubMode::JoinSuccess,
            leaves: Arc::clone(&leaves),
        };
        {
            let status = ops.join_device_workgroup(42)?;
            assert!(status.is_joined());
            assert_eq!(leaves.load(Ordering::SeqCst), 0);
        }
        assert_eq!(leaves.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[test]
    fn unavailable_device_workgroup_degrades_gracefully() -> AudioResult<()> {
        let ops = StubWorkgroupOps {
            mode: StubMode::Unsupported(0x7768_6F3F), // 'who?'
            leaves: Arc::new(AtomicUsize::new(0)),
        };
        let status = ops.join_device_workgroup(99)?;
        assert!(!status.is_joined());
        assert!(matches!(
            status,
            WorkgroupStatus::Unavailable(WorkgroupUnavailableReason::PropertyUnsupported {
                status: 0x7768_6F3F
            })
        ));
        Ok(())
    }

    #[test]
    fn join_errno_surfaces_typed_error() {
        let ops = StubWorkgroupOps {
            mode: StubMode::JoinError(libc::EALREADY),
            leaves: Arc::new(AtomicUsize::new(0)),
        };
        let err = ops.join_device_workgroup(7);
        assert!(matches!(
            err,
            Err(AudioError::WorkgroupJoinFailed { errno }) if errno == libc::EALREADY
        ));
    }

    #[test]
    fn mach_workgroup_unknown_device_degrades_cleanly_without_panicking() -> AudioResult<()> {
        // Device ID 0 (`kAudioObjectUnknown`) never exposes an OS workgroup; verify
        // real FFI returns `Unavailable` gracefully on headless CI runners.
        let status = MachWorkgroupOps.join_device_workgroup(0)?;
        assert!(!status.is_joined());
        Ok(())
    }
}
