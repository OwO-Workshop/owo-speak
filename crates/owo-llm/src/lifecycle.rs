//! 3-state 16 GB Apple Silicon RAM lifecycle coordinator wired to macOS
//! `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`, 16 KB-aligned `MADV_DONTNEED`, Metal purgeable
//! state hooks, and `QOS_CLASS_USER_INITIATED` speech-overlapped async reload.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use dispatch2::{
    _dispatch_source_type_memorypressure, DispatchObject, DispatchQoS, DispatchQueue,
    DispatchQueueAttr, DispatchRetained, DispatchSource, GlobalQueueIdentifier,
    dispatch_source_memorypressure_flags_t, dispatch_source_type_t,
};

use crate::backend::{CleanupBackend, RamState};
use crate::error::{LlmError, LlmResult};

/// Apple Silicon virtual memory page size (`16,384` bytes = 16 KiB).
///
/// `madvise` works in whole pages; 4 KiB rounding would split Apple Silicon pages.
pub const APPLE_SILICON_PAGE_SIZE: usize = 16_384;

/// Default idle threshold before transitioning `Active -> Standby` (`90` seconds).
///
/// Long enough to span pauses between dictations, so back-to-back turns never reload.
pub const DEFAULT_STANDBY_IDLE_MS: u64 = 90_000;

/// Default idle threshold before transitioning `Standby -> DeepSleep` (`5` minutes).
///
/// After this long idle the weights are dropped entirely and the next turn pays a full reload.
pub const DEFAULT_DEEP_SLEEP_IDLE_MS: u64 = 300_000;

/// Label for the dedicated serial GCD queue handling kernel memory-pressure notifications.
///
/// Reverse-DNS under the app bundle id so the queue is identifiable in Instruments and crash logs.
const MEMORY_PRESSURE_QUEUE_LABEL: &str = "dev.constdecimalserrno.owo-speak.memory-pressure";

/// macOS kernel memory-pressure level delivered by `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MemoryPressureLevel {
    /// Normal memory pressure (`DISPATCH_MEMORYPRESSURE_NORMAL`).
    Normal = 0,
    /// Warning memory pressure (`DISPATCH_MEMORYPRESSURE_WARN`).
    Warning = 1,
    /// Critical memory pressure (`DISPATCH_MEMORYPRESSURE_CRITICAL`).
    Critical = 2,
}

/// Apple Metal resource purgeability state mirror (`MTLPurgeableState`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalPurgeableState {
    /// Preserve current purgeable state.
    KeepCurrent,
    /// Pin buffer pages in unified memory (`Active`).
    NonVolatile,
    /// Mark pages reclaimable by macOS without swap (`Standby`).
    Volatile,
    /// Discard backing pages (`DeepSleep`).
    Empty,
}

/// Configuration thresholds for 3-state RAM lifecycle transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LifecycleConfig {
    /// Milliseconds of idle time before entering [`RamState::Standby`] (default `90_000`).
    pub standby_after_ms: u64,
    /// Milliseconds of idle time before entering [`RamState::DeepSleep`] (default `300_000`).
    pub deep_sleep_after_ms: u64,
}

impl Default for LifecycleConfig {
    /// [`DEFAULT_STANDBY_IDLE_MS`] and [`DEFAULT_DEEP_SLEEP_IDLE_MS`]; always passes
    /// [`LifecycleConfig::validate`].
    fn default() -> Self {
        Self {
            standby_after_ms: DEFAULT_STANDBY_IDLE_MS,
            deep_sleep_after_ms: DEFAULT_DEEP_SLEEP_IDLE_MS,
        }
    }
}

impl LifecycleConfig {
    /// Validates threshold ordering (`0 < standby_after_ms < deep_sleep_after_ms`).
    ///
    /// Fails with [`LlmError::InvalidConfig`] (`lifecycle_thresholds`) when the order breaks.
    pub fn validate(&self) -> LlmResult<()> {
        if self.standby_after_ms == 0 || self.standby_after_ms >= self.deep_sleep_after_ms {
            return Err(LlmError::InvalidConfig {
                field: "lifecycle_thresholds",
                reason: format!(
                    "expected 0 < standby_after_ms ({}) < deep_sleep_after_ms ({})",
                    self.standby_after_ms, self.deep_sleep_after_ms
                ),
            });
        }
        Ok(())
    }
}

/// Injectable monotonic millisecond clock seam for deterministic lifecycle testing.
pub trait LifecycleClock: Send + Sync {
    /// Returns current monotonic timestamp in milliseconds.
    fn now_ms(&self) -> u64;
}

/// Production monotonic clock backed by `std::time::Instant`.
#[derive(Debug)]
pub struct SystemLifecycleClock {
    /// Instant `now_ms` counts from; set once at construction.
    origin: std::time::Instant,
}

impl Default for SystemLifecycleClock {
    /// Same as [`SystemLifecycleClock::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl SystemLifecycleClock {
    /// Creates a new monotonic clock anchored at the current instant.
    #[must_use]
    pub fn new() -> Self {
        Self {
            origin: std::time::Instant::now(),
        }
    }
}

impl LifecycleClock for SystemLifecycleClock {
    /// Milliseconds since construction, saturating at `u64::MAX`.
    fn now_ms(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

/// Validated `mmap`-backed weight region descriptor eligible for 16 KB-aligned `MADV_DONTNEED`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MappedWeightRegion {
    /// Base address of the mapping, stored as an integer so the descriptor is `Send + Sync`.
    addr: usize,
    /// Mapping length in bytes; may be unaligned, `align_madvise_range` rounds inward.
    len: usize,
}

impl MappedWeightRegion {
    /// Constructs a weight region descriptor from a valid `mmap` base pointer and byte length.
    ///
    /// Stores the pair as given; nothing is validated or touched here.
    ///
    /// # Safety
    /// Caller guarantees `[ptr, ptr + len)` is a valid, mapped read-only weight allocation
    /// that outlives any [`MemoryAdviceHook::advise_dontneed_region`] call on this descriptor.
    #[must_use]
    pub unsafe fn from_raw_parts(ptr: NonNull<u8>, len: usize) -> Self {
        Self {
            addr: ptr.as_ptr() as usize,
            len,
        }
    }

    /// Returns the base address of the mapped region.
    #[must_use]
    pub fn addr(&self) -> usize {
        self.addr
    }

    /// Returns the byte length of the mapped region.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the region spans zero bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Computes the maximal interior 16 KB (`16,384`-byte) page-aligned `(aligned_addr, aligned_len)`
/// strictly contained within `[addr, addr + len)`.
///
/// Rounding inward guarantees `madvise(MADV_DONTNEED)` never touches unrelated neighboring
/// allocations sharing boundary pages. Returns `None` if the interval overflows or contains no
/// complete 16 KB page.
#[must_use]
pub fn align_madvise_range(addr: usize, len: usize) -> Option<(usize, usize)> {
    let page_mask = APPLE_SILICON_PAGE_SIZE - 1;
    let end = addr.checked_add(len)?;
    let aligned_start = addr.checked_add(page_mask)? & !page_mask;
    let aligned_end = end & !page_mask;
    if aligned_end <= aligned_start {
        return None;
    }
    Some((aligned_start, aligned_end - aligned_start))
}

/// Seam for applying OS page advice (`MADV_DONTNEED`) and Metal purgeable state transitions.
pub trait MemoryAdviceHook: Send + Sync {
    /// Advises the kernel that pages in `region` may be reclaimed without swap.
    ///
    /// Returns `Ok(false)` when `region` holds no whole page to advise; fails when the OS call
    /// fails.
    fn advise_dontneed_region(&self, region: MappedWeightRegion) -> LlmResult<bool>;

    /// Updates the Metal resource purgeability state for GPU weight/scratch buffers.
    ///
    /// Fails when the hook cannot apply `state`.
    fn set_metal_purgeable(&self, state: MetalPurgeableState) -> LlmResult<()>;
}

/// Production macOS memory-advice hook using 16 KB-aligned `libc::madvise(..., MADV_DONTNEED)`.
#[derive(Debug, Default, Clone, Copy)]
pub struct OsMemoryAdvice;

impl MemoryAdviceHook for OsMemoryAdvice {
    /// `madvise(MADV_DONTNEED)` on the whole 16 KB pages inside `region`.
    ///
    /// Returns `Ok(false)` without a syscall when no whole page fits; fails with
    /// [`LlmError::MemoryAdviceFailed`] carrying `errno` when `madvise` fails.
    fn advise_dontneed_region(&self, region: MappedWeightRegion) -> LlmResult<bool> {
        let Some((aligned_addr, aligned_len)) = align_madvise_range(region.addr(), region.len())
        else {
            return Ok(false);
        };
        // SAFETY: `MappedWeightRegion::from_raw_parts` guarantees `[region.addr(), region.addr() +
        // region.len())` is a valid, mapped read-only weight region for the duration of this call.
        // `align_madvise_range` restricts `(aligned_addr, aligned_len)` strictly to complete
        // 16 KB Apple Silicon pages contained within that region, so `MADV_DONTNEED` cannot affect
        // adjacent allocations.
        let rc = unsafe {
            libc::madvise(
                aligned_addr as *mut c_void,
                aligned_len,
                libc::MADV_DONTNEED,
            )
        };
        if rc != 0 {
            return Err(LlmError::MemoryAdviceFailed {
                context: "madvise(MADV_DONTNEED)",
                source: std::io::Error::last_os_error(),
            });
        }
        Ok(true)
    }

    /// No-op that always succeeds: this hook owns no Metal buffers. The Metal backend sets
    /// purgeability on its own weight buffer in its `enter_standby` / `ensure_active`.
    fn set_metal_purgeable(&self, _state: MetalPurgeableState) -> LlmResult<()> {
        Ok(())
    }
}

/// Seam for dispatching speech-overlapped background wake reloads on `on_hotkey_down()`.
pub trait ReloadDispatcher: Send + Sync {
    /// Schedules `task` to run asynchronously (production: `QOS_CLASS_USER_INITIATED` GCD queue).
    ///
    /// Must not run `task` inline while the caller holds the backend lock; the task locks it.
    fn dispatch_reload(&self, task: Box<dyn FnOnce() + Send + 'static>);
}

impl<T: ReloadDispatcher> ReloadDispatcher for Arc<T> {
    /// Forwards to the shared dispatcher, so tests can keep a handle to inspect it.
    fn dispatch_reload(&self, task: Box<dyn FnOnce() + Send + 'static>) {
        (**self).dispatch_reload(task);
    }
}

/// Production dispatcher backed by Apple Grand Central Dispatch at `QOS_CLASS_USER_INITIATED`.
#[derive(Debug, Default, Clone, Copy)]
pub struct GcdUserInitiatedDispatcher;

impl ReloadDispatcher for GcdUserInitiatedDispatcher {
    /// Queues `task` on the global `UserInitiated` concurrent queue and returns at once.
    fn dispatch_reload(&self, task: Box<dyn FnOnce() + Send + 'static>) {
        let queue = DispatchQueue::global_queue(GlobalQueueIdentifier::QualityOfService(
            DispatchQoS::UserInitiated,
        ));
        queue.exec_async(task);
    }
}

/// Decodes raw `dispatch_source_memorypressure_flags_t` bits into a [`MemoryPressureLevel`],
/// prioritizing the highest severity when macOS coalesces multiple flags (`Critical > Warning > Normal`).
///
/// Returns `None` when none of the three flags is set.
#[must_use]
pub fn decode_pressure_flags(raw_flags: usize) -> Option<MemoryPressureLevel> {
    let critical =
        dispatch_source_memorypressure_flags_t::DISPATCH_MEMORYPRESSURE_CRITICAL.0 as usize;
    let warn = dispatch_source_memorypressure_flags_t::DISPATCH_MEMORYPRESSURE_WARN.0 as usize;
    let normal = dispatch_source_memorypressure_flags_t::DISPATCH_MEMORYPRESSURE_NORMAL.0 as usize;

    if (raw_flags & critical) != 0 {
        Some(MemoryPressureLevel::Critical)
    } else if (raw_flags & warn) != 0 {
        Some(MemoryPressureLevel::Warning)
    } else if (raw_flags & normal) != 0 {
        Some(MemoryPressureLevel::Normal)
    } else {
        None
    }
}

/// Heap context handed to the dispatch source; owned by the source from `start` until
/// `memory_pressure_cancel_handler` frees it.
struct PressureCallbackContext {
    /// The source that owns this context, read for its pressure flags; valid while handlers run.
    source_ptr: NonNull<DispatchSource>,
    /// User callback run once per decoded pressure event.
    callback: Box<dyn Fn(MemoryPressureLevel) + Send + Sync>,
}

/// GCD event handler invoked on the dedicated serial queue when macOS delivers a
/// `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` notification.
///
/// Decodes the flags and runs the callback; ignores a null context or unknown flags. A callback
/// panic is caught and logged to stderr.
extern "C" fn memory_pressure_event_handler(ctx_raw: *mut c_void) {
    if ctx_raw.is_null() {
        return;
    }
    // SAFETY: `ctx_raw` was installed via `set_context` from `Box::into_raw` and is not freed
    // until `memory_pressure_cancel_handler` executes on this same serial queue after cancellation.
    // While this event handler runs, libdispatch guarantees the source object is retained and live.
    let ctx = unsafe { &*(ctx_raw as *const PressureCallbackContext) };
    // SAFETY: `ctx.source_ptr` points to the live `DispatchSource` currently executing this handler.
    let raw_flags = unsafe { ctx.source_ptr.as_ref().data() };
    if let Some(level) = decode_pressure_flags(raw_flags) {
        // Prevent any Rust panic from unwinding across the `extern "C"` GCD boundary.
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (ctx.callback)(level);
        }))
        .is_err()
        {
            eprintln!(
                "owo-llm: memory pressure callback panicked; panic contained at GCD boundary"
            );
        }
    }
}

/// GCD cancel handler invoked exactly once after `DispatchSource::cancel` completes and no
/// further event handler invocations can occur.
///
/// Frees the [`PressureCallbackContext`]; ignores a null context.
extern "C" fn memory_pressure_cancel_handler(ctx_raw: *mut c_void) {
    if ctx_raw.is_null() {
        return;
    }
    // SAFETY: `ctx_raw` originated from `Box::into_raw(Box::new(PressureCallbackContext { .. }))`.
    // libdispatch guarantees the cancel handler runs strictly once after all event handlers on
    // this source have finished, making reclaiming and dropping the boxed context sound.
    let _reclaimed = unsafe { Box::from_raw(ctx_raw as *mut PressureCallbackContext) };
}

/// Event-driven macOS `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` monitor handle.
///
/// Cancels the underlying dispatch source on drop; zero polling threads or sleep loops.
pub struct MemoryPressureMonitor {
    /// The live memory-pressure source; cancelled on drop.
    source: DispatchRetained<DispatchSource>,
    /// Serial queue the handlers run on, retained for the monitor's lifetime.
    _queue: DispatchRetained<DispatchQueue>,
}

// SAFETY: `DispatchSource` and `DispatchQueue` are thread-safe reference-counted GCD objects,
// and cancellation in `Drop` is thread-safe per libdispatch contracts.
unsafe impl Send for MemoryPressureMonitor {}
// SAFETY: `MemoryPressureMonitor` exposes no `&self` mutation; GCD objects are internally synchronized.
unsafe impl Sync for MemoryPressureMonitor {}

impl MemoryPressureMonitor {
    /// Starts an event-driven macOS memory-pressure dispatch source invoking `callback`
    /// whenever the kernel emits `NORMAL`, `WARN`, or `CRITICAL`.
    ///
    /// `callback` runs on a private serial queue, never concurrently with itself. Always returns
    /// `Ok` today; the `Result` leaves room for a failing source.
    pub fn start<F>(callback: F) -> LlmResult<Self>
    where
        F: Fn(MemoryPressureLevel) + Send + Sync + 'static,
    {
        let queue = DispatchQueue::new(MEMORY_PRESSURE_QUEUE_LABEL, DispatchQueueAttr::SERIAL);
        let mask = (dispatch_source_memorypressure_flags_t::DISPATCH_MEMORYPRESSURE_NORMAL.0
            | dispatch_source_memorypressure_flags_t::DISPATCH_MEMORYPRESSURE_WARN.0
            | dispatch_source_memorypressure_flags_t::DISPATCH_MEMORYPRESSURE_CRITICAL.0)
            as usize;

        // SAFETY: `_dispatch_source_type_memorypressure` is a valid static libdispatch source
        // descriptor symbol linked from libSystem; `handle = 0` is required by Apple's docs for
        // `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`, `mask` selects NORMAL|WARN|CRITICAL, and `queue`
        // is a valid retained serial `DispatchQueue`.
        let source = unsafe {
            let source_type =
                (&raw const _dispatch_source_type_memorypressure) as dispatch_source_type_t;
            DispatchSource::new(source_type, 0, mask, Some(&queue))
        };

        let source_ptr = NonNull::from(&*source);
        let ctx_box = Box::new(PressureCallbackContext {
            source_ptr,
            callback: Box::new(callback),
        });
        let ctx_ptr = Box::into_raw(ctx_box).cast::<c_void>();

        // SAFETY: `ctx_ptr` is a valid heap pointer owned by the dispatch source until
        // `memory_pressure_cancel_handler` reclaims it on drop. Both handlers are set prior to
        // `activate()`, so no event can fire before the context and cancel handler are installed.
        unsafe {
            source.set_context(ctx_ptr);
        }
        source.set_event_handler_f(memory_pressure_event_handler);
        source.set_cancel_handler_f(memory_pressure_cancel_handler);
        source.activate();

        Ok(Self {
            source,
            _queue: queue,
        })
    }
}

impl Drop for MemoryPressureMonitor {
    /// Cancels the source; the cancel handler then frees the callback context.
    fn drop(&mut self) {
        self.source.cancel();
    }
}

/// Clears the coordinator's reload-in-flight flag when the reload task ends, even on panic.
struct ReloadFlagGuard {
    /// The coordinator's `reload_in_flight` flag.
    flag: Arc<AtomicBool>,
}

impl Drop for ReloadFlagGuard {
    /// Stores `false` so the next `on_hotkey_down` can schedule a reload.
    fn drop(&mut self) {
        self.flag.store(false, Ordering::SeqCst);
    }
}

/// Coordinates 3-state (`Active` / `Standby` / `DeepSleep`) unified-memory lifecycle transitions
/// for any [`CleanupBackend`].
///
/// Idle time and pressure only ever step the backend down; only `on_hotkey_down` steps it back
/// up to `Active`.
pub struct MemoryLifecycleCoordinator<B, C, D = GcdUserInitiatedDispatcher>
where
    B: CleanupBackend + 'static,
    C: LifecycleClock,
    D: ReloadDispatcher,
{
    /// The backend whose RAM state is driven; shared with the reload task.
    backend: Arc<Mutex<B>>,
    /// Monotonic clock idle time is measured on.
    clock: Arc<C>,
    /// Page advice and Metal purgeability hook; shared with the reload task.
    advice: Arc<dyn MemoryAdviceHook>,
    /// Runs wake reloads off the caller's thread.
    dispatcher: D,
    /// Validated idle thresholds.
    config: LifecycleConfig,
    /// Weight mappings advised on `Standby`; cleared on `DeepSleep` before weights drop.
    weight_regions: Mutex<Vec<MappedWeightRegion>>,
    /// Clock time of the last dictation activity.
    last_activity_ms: AtomicU64,
    /// Last pressure level seen, as its `MemoryPressureLevel` discriminant.
    last_pressure: AtomicU8,
    /// Set while a wake reload is queued or running, so hotkey bursts schedule only one.
    reload_in_flight: Arc<AtomicBool>,
}

impl<B, C, D> MemoryLifecycleCoordinator<B, C, D>
where
    B: CleanupBackend + 'static,
    C: LifecycleClock,
    D: ReloadDispatcher,
{
    /// Creates a new lifecycle coordinator with explicit clock, advice hook, and reload dispatcher.
    ///
    /// Counts idle time from now, with pressure `Normal`. Fails with
    /// [`LlmError::InvalidConfig`] when `config` does not validate.
    pub fn new(
        backend: Arc<Mutex<B>>,
        clock: Arc<C>,
        advice: Arc<dyn MemoryAdviceHook>,
        dispatcher: D,
        config: LifecycleConfig,
    ) -> LlmResult<Self> {
        config.validate()?;
        let start_ms = clock.now_ms();
        Ok(Self {
            backend,
            clock,
            advice,
            dispatcher,
            config,
            weight_regions: Mutex::new(Vec::new()),
            last_activity_ms: AtomicU64::new(start_ms),
            last_pressure: AtomicU8::new(MemoryPressureLevel::Normal as u8),
            reload_in_flight: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Registers a `mmap`'d weight region to receive 16 KB-aligned `MADV_DONTNEED` on `Standby`.
    ///
    /// Fails with [`LlmError::LockPoisoned`] when the region list lock is poisoned.
    pub fn register_weight_region(&self, region: MappedWeightRegion) -> LlmResult<()> {
        let mut regions = self
            .weight_regions
            .lock()
            .map_err(|_| LlmError::LockPoisoned {
                context: "lifecycle weight_regions",
            })?;
        regions.push(region);
        Ok(())
    }

    /// Clears all registered weight regions (called automatically when entering `DeepSleep`
    /// so `madvise` can never target unmapped weight addresses).
    ///
    /// Fails with [`LlmError::LockPoisoned`] when the region list lock is poisoned.
    pub fn clear_weight_regions(&self) -> LlmResult<()> {
        let mut regions = self
            .weight_regions
            .lock()
            .map_err(|_| LlmError::LockPoisoned {
                context: "lifecycle clear_weight_regions",
            })?;
        regions.clear();
        Ok(())
    }

    /// Returns the backend's current [`RamState`].
    ///
    /// Fails with [`LlmError::LockPoisoned`] when the backend lock is poisoned.
    pub fn ram_state(&self) -> LlmResult<RamState> {
        let guard = self.backend.lock().map_err(|_| LlmError::LockPoisoned {
            context: "lifecycle backend ram_state",
        })?;
        Ok(guard.ram_state())
    }

    /// Returns the most recent macOS memory-pressure level recorded by the coordinator.
    #[must_use]
    pub fn last_pressure_level(&self) -> MemoryPressureLevel {
        match self.last_pressure.load(Ordering::SeqCst) {
            1 => MemoryPressureLevel::Warning,
            2 => MemoryPressureLevel::Critical,
            _ => MemoryPressureLevel::Normal,
        }
    }

    /// Records user dictation activity at the current clock timestamp.
    pub fn record_activity(&self) {
        self.last_activity_ms
            .store(self.clock.now_ms(), Ordering::SeqCst);
    }

    /// Evaluates idle timeouts against the clock and transitions `Active -> Standby -> DeepSleep`.
    ///
    /// Never wakes the backend. Returns the resulting state; fails when a lock is poisoned or a
    /// backend or advice transition fails.
    pub fn poll_idle_transitions(&self) -> LlmResult<RamState> {
        let now = self.clock.now_ms();
        let last = self.last_activity_ms.load(Ordering::SeqCst);
        // saturating_sub - clock jitter or reset clamps elapsed idle duration to 0 ms.
        let idle_ms = now.saturating_sub(last);

        if idle_ms >= self.config.deep_sleep_after_ms {
            self.transition_to_deep_sleep()
        } else if idle_ms >= self.config.standby_after_ms {
            self.transition_to_standby()
        } else {
            self.ram_state()
        }
    }

    /// Applies an event-driven macOS memory-pressure notification immediately.
    ///
    /// Records `level`, then `Warning` steps down to `Standby` and `Critical` to `DeepSleep`;
    /// `Normal` changes nothing. Returns the resulting state; fails as the transitions do.
    pub fn handle_memory_pressure(&self, level: MemoryPressureLevel) -> LlmResult<RamState> {
        self.last_pressure.store(level as u8, Ordering::SeqCst);
        match level {
            MemoryPressureLevel::Normal => self.ram_state(),
            MemoryPressureLevel::Warning => self.transition_to_standby(),
            MemoryPressureLevel::Critical => self.transition_to_deep_sleep(),
        }
    }

    /// Triggered immediately on dictation `hotkey_down` to schedule speech-overlapped reload
    /// from `Standby` or `DeepSleep` back to `Active` on a `QOS_CLASS_USER_INITIATED` worker.
    ///
    /// Returns `true` when an async reload was scheduled, or `false` if already `Active` or a
    /// reload is already in flight. Records activity either way. Reload errors are logged to
    /// stderr, not returned; fails only when the backend lock is poisoned.
    pub fn on_hotkey_down(&self) -> LlmResult<bool> {
        self.record_activity();

        let state = self.ram_state()?;
        if state == RamState::Active {
            return Ok(false);
        }

        if self
            .reload_in_flight
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Ok(false);
        }

        let backend = Arc::clone(&self.backend);
        let advice = Arc::clone(&self.advice);
        let flag_guard = ReloadFlagGuard {
            flag: Arc::clone(&self.reload_in_flight),
        };

        self.dispatcher.dispatch_reload(Box::new(move || {
            let _guard = flag_guard;
            if let Err(err) = advice.set_metal_purgeable(MetalPurgeableState::NonVolatile) {
                eprintln!(
                    "owo-llm: background reload failed to mark Metal buffers non-volatile: {err}"
                );
            }
            match backend.lock() {
                Ok(mut guard) => {
                    if let Err(err) = guard.ensure_active() {
                        eprintln!("owo-llm: background reload failed to reactivate backend: {err}");
                    }
                }
                Err(_) => eprintln!("owo-llm: background reload skipped: backend lock poisoned"),
            }
        }));

        Ok(true)
    }

    /// Attaches a live macOS `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` monitor wired directly into
    /// [`Self::handle_memory_pressure`].
    ///
    /// Holds only a weak reference, so the monitor never keeps the coordinator alive; handling
    /// errors are logged to stderr. Drop the returned monitor to stop it.
    pub fn attach_macos_pressure_monitor(self: &Arc<Self>) -> LlmResult<MemoryPressureMonitor>
    where
        C: 'static,
        D: 'static,
    {
        let weak = Arc::downgrade(self);
        MemoryPressureMonitor::start(move |level| {
            if let Some(coordinator) = weak.upgrade()
                && let Err(err) = coordinator.handle_memory_pressure(level)
            {
                eprintln!("owo-llm: memory pressure handling failed: {err}");
            }
        })
    }

    /// `Active -> Standby`: backend `enter_standby`, `MADV_DONTNEED` on every registered region,
    /// then Metal `Volatile`.
    ///
    /// A no-op returning the current state when already `Standby` or `DeepSleep`. Fails when a
    /// lock is poisoned or the backend or advice hook fails; a later step is then skipped.
    fn transition_to_standby(&self) -> LlmResult<RamState> {
        let mut backend = self.backend.lock().map_err(|_| LlmError::LockPoisoned {
            context: "lifecycle transition_to_standby",
        })?;
        match backend.ram_state() {
            RamState::DeepSleep => return Ok(RamState::DeepSleep),
            RamState::Standby => return Ok(RamState::Standby),
            RamState::Active => {}
        }

        backend.enter_standby()?;
        drop(backend);

        let regions: Vec<MappedWeightRegion> = {
            let guard = self
                .weight_regions
                .lock()
                .map_err(|_| LlmError::LockPoisoned {
                    context: "lifecycle standby weight_regions",
                })?;
            guard.clone()
        };
        for region in regions {
            let _ = self.advice.advise_dontneed_region(region)?;
        }
        self.advice
            .set_metal_purgeable(MetalPurgeableState::Volatile)?;
        Ok(RamState::Standby)
    }

    /// `* -> DeepSleep`: clears the registered regions, backend `enter_deep_sleep`, then Metal
    /// `Empty`.
    ///
    /// A no-op when already `DeepSleep`. Fails when a lock is poisoned or the backend or advice
    /// hook fails; a later step is then skipped.
    fn transition_to_deep_sleep(&self) -> LlmResult<RamState> {
        let mut backend = self.backend.lock().map_err(|_| LlmError::LockPoisoned {
            context: "lifecycle transition_to_deep_sleep",
        })?;
        if backend.ram_state() == RamState::DeepSleep {
            return Ok(RamState::DeepSleep);
        }
        // Clear mapped weight descriptors BEFORE dropping weights so stale addresses can never
        // be passed to `madvise` on any future `Standby` transition.
        self.clear_weight_regions()?;
        backend.enter_deep_sleep()?;
        drop(backend);

        self.advice
            .set_metal_purgeable(MetalPurgeableState::Empty)?;
        Ok(RamState::DeepSleep)
    }
}
