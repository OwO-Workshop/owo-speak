//! Off-RT DSP worker and audio route supervisor wiring Tier-1 `rtrb` SPSC -> 80 Hz HPF ->
//! 48->16 kHz `vDSP_desamp` / fallback resampler -> 500 ms `Zeroizing` Pre-Roll Ring ->
//! `VadEngine` + 120 Hz HUD `MeterRing` + Mach RT workgroup join + hot-swap rebuilds.

use std::sync::Arc;

use zeroize::{Zeroize, Zeroizing};

use crate::auhal::{CaptureFactory, CaptureStream, GrantedHardwareFormat};
use crate::config::{AudioConfig, CaptureMode, TARGET_SAMPLE_RATE_HZ};
use crate::device::{
    AudioHardwareBackend, DeviceSelection, RouteEvent, RouteEventBus, select_input_device,
};
use crate::dsp::{AudioResampler, HighPassBiquad};
use crate::error::AudioResult;
use crate::meter::{MeterAnalyzer, MeterConsumer, MeterProducer, MeterRing};
use crate::preroll::{
    AudioTransferConsumer, AudioTransferRing, HostTimeBase, PreRollRing, PreRollSnapshot,
    TransferStats,
};
use crate::vad::{VadDecision, VadEngine};
use crate::workgroup::{WorkgroupOps, WorkgroupStatus};

/// Maximum input samples drained per `DspWorker::poll_once` iteration (fixed scratch capacity):
/// about 43 ms of 48 kHz audio per poll.
const DSP_POLL_CHUNK_SAMPLES: usize = 2_048;

/// One aligned 16 ms (`vad.frame_samples()`, typically 256-sample) 16 kHz mono audio frame
/// paired with its exact [`VadDecision`] and interpolated start `mHostTime`.
#[derive(Clone)]
pub struct VadAudioFrame {
    /// Chronological 16 kHz mono PCM samples evaluated by [`VadEngine`], zeroized on drop.
    pub samples_16k: Zeroizing<Vec<f32>>,
    /// Exact [`VadDecision`] computed over this frame.
    pub decision: VadDecision,
    /// Interpolated Mach `mHostTime` corresponding to `samples_16k[0]`.
    pub start_host_time: u64,
}

impl std::fmt::Debug for VadAudioFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VadAudioFrame")
            .field("sample_count", &self.samples_16k.len())
            .field("decision", &self.decision)
            .field("start_host_time", &self.start_host_time)
            .finish()
    }
}

/// Summary of one off-RT [`DspWorker::poll_once`] processing pass.
#[derive(Debug, Clone, Default)]
pub struct DspStepReport {
    /// Raw hardware-rate samples drained from Tier-1 `rtrb`.
    pub input_samples_drained: usize,
    /// Canonical 16 kHz mono samples written into the 500 ms Pre-Roll Ring.
    pub output_samples_16k: usize,
    /// VAD decisions emitted for every completed 16 ms (256-sample) frame in this pass.
    pub vad_decisions: Vec<VadDecision>,
    /// Aligned 16 ms `(samples_16k, VadDecision, start_host_time)` frames completed in this pass.
    pub vad_frames: Vec<VadAudioFrame>,
    /// HUD meter frames enqueued this pass; frames dropped on a full ring count in
    /// `MeterStats::dropped_frames` instead.
    pub meter_frames_published: usize,
}

/// Off-RT DSP, pre-roll, VAD, and HUD metering worker processing Tier-1 SPSC audio chunks.
pub struct DspWorker {
    /// Tier-1 SPSC read half fed by the AUHAL RT callback.
    consumer: AudioTransferConsumer,
    /// Hardware sample rate of `consumer`'s PCM, used for host-time interpolation.
    input_sample_rate_hz: u32,
    /// 80 Hz high-pass filter run at the hardware rate before resampling.
    hpf: HighPassBiquad,
    /// Hardware-rate to 16 kHz resampler (`vDSP_desamp` fast path at 48 kHz).
    resampler: AudioResampler,
    /// 500 ms ring of recent 16 kHz samples for 0 ms-wake pre-roll snapshots.
    preroll: PreRollRing,
    /// Voice activity detector fed exact `frame_samples()` windows.
    vad: Box<dyn VadEngine>,
    /// One VAD frame of 16 kHz samples being assembled; zeroized on drop.
    vad_accum: Zeroizing<Box<[f32]>>,
    /// Filled prefix length of `vad_accum`, always `< vad_accum.len()` between polls.
    vad_accum_len: usize,
    /// Loudness, peak and band analyzer for HUD meter frames.
    meter_analyzer: MeterAnalyzer,
    /// Write half of the HUD meter ring.
    meter_producer: MeterProducer,
    /// Hardware-rate scratch for one drained chunk, sized [`DSP_POLL_CHUNK_SAMPLES`].
    input_scratch: Zeroizing<Box<[f32]>>,
    /// 16 kHz resampler output scratch, sized for one full chunk plus headroom.
    output_scratch: Zeroizing<Box<[f32]>>,
    /// Valid prefix of `output_scratch` from the latest poll, for [`Self::last_output_16k`].
    last_output_len: usize,
    /// Mach tick conversion; injectable so tests run on a 1:1 nanosecond clock.
    timebase: HostTimeBase,
    /// Host time just past the last resampled sample; stamps chunks that carry no anchor.
    last_host_time: u64,
    /// Latest VAD speech flag, reused on partial-chunk meter frames.
    last_speech: bool,
}

impl DspWorker {
    /// Creates a [`DspWorker`] bound to `consumer` at `input_sample_rate_hz` with system Mach timebase.
    ///
    /// Fails like [`Self::with_timebase`].
    pub fn new(
        consumer: AudioTransferConsumer,
        input_sample_rate_hz: u32,
        vad: Box<dyn VadEngine>,
        meter_producer: MeterProducer,
    ) -> AudioResult<Self> {
        Self::with_timebase(
            consumer,
            input_sample_rate_hz,
            vad,
            meter_producer,
            HostTimeBase::system(),
        )
    }

    /// Creates a [`DspWorker`] with an explicit [`HostTimeBase`] for deterministic headless tests.
    ///
    /// Allocates every scratch buffer up front so polling never allocates them. Fails when the
    /// HPF or resampler rejects `input_sample_rate_hz`.
    pub fn with_timebase(
        consumer: AudioTransferConsumer,
        input_sample_rate_hz: u32,
        vad: Box<dyn VadEngine>,
        meter_producer: MeterProducer,
        timebase: HostTimeBase,
    ) -> AudioResult<Self> {
        let hpf = HighPassBiquad::new_80hz(input_sample_rate_hz)?;
        let resampler = AudioResampler::new(input_sample_rate_hz, DSP_POLL_CHUNK_SAMPLES)?;
        // Add +16 headroom above initial `max_output_len` to cover worst-case streaming FIR/sinc
        // phase residue across consecutive full `DSP_POLL_CHUNK_SAMPLES` drains (e.g. 2048 % 3 != 0).
        let out_cap = resampler
            .max_output_len(DSP_POLL_CHUNK_SAMPLES)
            .saturating_add(16)
            .max(512);
        let vad_frame_len = vad.frame_samples().max(1);

        Ok(Self {
            consumer,
            input_sample_rate_hz,
            hpf,
            resampler,
            preroll: PreRollRing::with_timebase(timebase),
            vad,
            vad_accum: Zeroizing::new(vec![0.0_f32; vad_frame_len].into_boxed_slice()),
            vad_accum_len: 0,
            meter_analyzer: MeterAnalyzer::new(),
            meter_producer,
            input_scratch: Zeroizing::new(vec![0.0_f32; DSP_POLL_CHUNK_SAMPLES].into_boxed_slice()),
            output_scratch: Zeroizing::new(vec![0.0_f32; out_cap].into_boxed_slice()),
            last_output_len: 0,
            timebase,
            last_host_time: 0,
            last_speech: false,
        })
    }

    /// Attempts to join the active device's Apple Silicon HAL I/O RT workgroup on the calling thread,
    /// returning `ops`' status or error unchanged.
    pub fn join_workgroup(
        &self,
        ops: &dyn WorkgroupOps,
        device_id: u32,
    ) -> AudioResult<WorkgroupStatus> {
        ops.join_device_workgroup(device_id)
    }

    /// Drains one chunk from Tier-1 `rtrb`, runs 80 Hz HPF -> resampler -> Pre-Roll Ring ->
    /// VAD -> HUD meter publishing, returning a summary of processed frames.
    ///
    /// Publishes one meter frame per completed VAD frame, or one partial-preview frame when none
    /// completed. Leftover sub-frame samples stay in `vad_accum` for the next poll. Returns an
    /// empty report when nothing was queued; fails on a DSP, pre-roll, VAD or timebase error,
    /// leaving that chunk partly processed.
    pub fn poll_once(&mut self) -> AudioResult<DspStepReport> {
        let mut report = DspStepReport::default();
        self.last_output_len = 0;
        let (drained, anchor) = self.consumer.pop_chunk(&mut self.input_scratch);
        if drained == 0 {
            return Ok(report);
        }
        report.input_samples_drained = drained;

        let chunk_start_host_time = match anchor {
            Some(anc) => {
                let chunk_start_idx = self
                    .consumer
                    .consumed_samples()
                    .saturating_sub(drained as u64);
                if chunk_start_idx >= anc.sample_index {
                    let delta_samples = chunk_start_idx - anc.sample_index;
                    let delta_ticks = self
                        .timebase
                        .samples_to_ticks(delta_samples, self.input_sample_rate_hz)?;
                    anc.host_time.saturating_add(delta_ticks)
                } else {
                    // A batched drain carries the newest callback's anchor, so the chunk start
                    // can sit before it.
                    let delta_samples = anc.sample_index - chunk_start_idx;
                    let delta_ticks = self
                        .timebase
                        .samples_to_ticks(delta_samples, self.input_sample_rate_hz)?;
                    anc.host_time.saturating_sub(delta_ticks)
                }
            }
            None => self.last_host_time,
        };

        let in_slice = &mut self.input_scratch[..drained];
        self.hpf.process_in_place(in_slice)?;

        let out_count = self.resampler.process(in_slice, &mut self.output_scratch)?;
        self.last_output_len = out_count;
        report.output_samples_16k = out_count;

        if out_count == 0 {
            return Ok(report);
        }

        let out_16k = &self.output_scratch[..out_count];
        self.preroll.push_samples(out_16k, chunk_start_host_time)?;

        let out_span_ticks = self
            .timebase
            .samples_to_ticks(out_count as u64, TARGET_SAMPLE_RATE_HZ)?;
        self.last_host_time = chunk_start_host_time.saturating_add(out_span_ticks);

        let frame_len = self.vad_accum.len();
        let mut offset = 0_usize;
        while offset < out_16k.len() {
            let need = frame_len - self.vad_accum_len;
            let take = need.min(out_16k.len() - offset);
            self.vad_accum[self.vad_accum_len..self.vad_accum_len + take]
                .copy_from_slice(&out_16k[offset..offset + take]);
            self.vad_accum_len += take;
            offset += take;

            if self.vad_accum_len == frame_len {
                let decision = self.vad.process_frame(&self.vad_accum)?;
                self.last_speech = decision.is_speech;
                report.vad_decisions.push(decision);

                let frame_end_ticks = self
                    .timebase
                    .samples_to_ticks(offset as u64, TARGET_SAMPLE_RATE_HZ)?;
                let frame_end_host_time = chunk_start_host_time.saturating_add(frame_end_ticks);
                let frame_span_ticks = self
                    .timebase
                    .samples_to_ticks(frame_len as u64, TARGET_SAMPLE_RATE_HZ)?;
                let frame_start_host_time = frame_end_host_time.saturating_sub(frame_span_ticks);

                report.vad_frames.push(VadAudioFrame {
                    samples_16k: Zeroizing::new(self.vad_accum.to_vec()),
                    decision,
                    start_host_time: frame_start_host_time,
                });

                let meter_frame = self.meter_analyzer.analyze(
                    &self.vad_accum,
                    frame_end_host_time,
                    decision.is_speech,
                );
                if self.meter_producer.publish(meter_frame) {
                    report.meter_frames_published += 1;
                }

                self.vad_accum.zeroize();
                self.vad_accum_len = 0;
            }
        }

        // If sub-frame samples arrived without completing a 256-sample VAD frame, still publish
        // a responsive 120 Hz HUD update so the Metal waveform stays smooth on 128-frame callbacks.
        if report.vad_decisions.is_empty() {
            let meter_frame =
                self.meter_analyzer
                    .analyze_partial(out_16k, self.last_host_time, self.last_speech);
            if self.meter_producer.publish(meter_frame) {
                report.meter_frames_published += 1;
            }
        }

        Ok(report)
    }

    /// Snapshots `duration_ms` (`1..=500 ms`) of chronological pre-roll PCM + interpolated `mHostTime`;
    /// fails as [`PreRollRing::snapshot_preroll`] does.
    pub fn snapshot_preroll(&self, duration_ms: u16) -> AudioResult<PreRollSnapshot> {
        self.preroll.snapshot_preroll(duration_ms)
    }

    /// Returns the drop and push counters of the transfer ring this worker drains.
    pub fn transfer_stats(&self) -> Arc<TransferStats> {
        self.consumer.stats()
    }

    /// Returns `true` when the active resampler uses the 48 -> 16 kHz `vDSP_desamp` fast path.
    pub fn is_fast_path_48k(&self) -> bool {
        self.resampler.is_fast_path()
    }

    /// Returns the number of 16 kHz mono samples currently buffered in the 500 ms pre-roll ring.
    pub fn preroll_len(&self) -> usize {
        self.preroll.len()
    }

    /// Returns the resampled 16 kHz mono samples produced by the most recent [`Self::poll_once`] call.
    pub fn last_output_16k(&self) -> &[f32] {
        &self.output_scratch[..self.last_output_len]
    }

    /// Returns the latest monotonic `mHostTime` cursor observed by the DSP worker.
    pub fn last_host_time(&self) -> u64 {
        self.last_host_time
    }

    /// Returns the number of trailing 16 kHz samples currently buffered inside `vad_accum`
    /// awaiting completion of the next 16 ms (`vad.frame_samples()`) VAD frame.
    pub fn pending_vad_samples(&self) -> usize {
        self.vad_accum_len
    }

    /// Zeroizes any buffered sub-frame samples in `vad_accum` without wiping `PreRollRing`.
    ///
    /// Called immediately after taking a `PreRollSnapshot` at dictation start so samples already
    /// included in the pre-roll snapshot are never emitted a second time by the next poll.
    pub fn clear_vad_accum(&mut self) {
        self.vad_accum.zeroize();
        self.vad_accum_len = 0;
    }

    /// Flushes any trailing `< vad.frame_samples()` samples held in `vad_accum` at utterance end.
    ///
    /// Evaluates [`VadEngine::process_frame`] on a zero-padded full frame so the detector runs
    /// cleanly, emits the exact unpadded trailing samples paired with that [`VadDecision`], and
    /// zeroizes `vad_accum`. Returns `Ok(None)` when no partial tail is buffered.
    pub fn flush_vad_tail(&mut self) -> AudioResult<Option<VadAudioFrame>> {
        if self.vad_accum_len == 0 {
            return Ok(None);
        }
        let tail_len = self.vad_accum_len;
        for slot in &mut self.vad_accum[tail_len..] {
            *slot = 0.0;
        }
        let decision = self.vad.process_frame(&self.vad_accum)?;
        self.last_speech = decision.is_speech;
        let samples_16k = Zeroizing::new(self.vad_accum[..tail_len].to_vec());
        let span_ticks = self
            .timebase
            .samples_to_ticks(tail_len as u64, TARGET_SAMPLE_RATE_HZ)?;
        let start_host_time = self.last_host_time.saturating_sub(span_ticks);

        self.vad_accum.zeroize();
        self.vad_accum_len = 0;

        Ok(Some(VadAudioFrame {
            samples_16k,
            decision,
            start_host_time,
        }))
    }

    /// Zeroizes all PCM buffers (pre-roll ring, VAD accumulator, scratch buffers) and resets
    /// DSP, VAD and meter state. Keeps `last_host_time`.
    pub fn reset(&mut self) {
        self.preroll.reset();
        self.hpf.reset();
        self.resampler.reset();
        self.vad.reset();
        self.vad_accum.zeroize();
        self.vad_accum_len = 0;
        self.input_scratch.zeroize();
        self.output_scratch.zeroize();
        self.last_output_len = 0;
        self.meter_analyzer.reset();
        self.last_speech = false;
    }
}

/// Active pipeline session handle returned when [`AudioSupervisor`] opens or rebuilds capture.
pub struct ActivePipelineSession {
    /// Device selection decision (including any Bluetooth/A2DP guard fallback info).
    pub selection: DeviceSelection,
    /// Verified hardware buffer/sample-rate parameters negotiated by AUHAL.
    pub granted_format: GrantedHardwareFormat,
    /// Tier-1 SPSC consumer ready to construct or rebind a [`DspWorker`].
    pub transfer_consumer: AudioTransferConsumer,
    /// 120 Hz HUD meter consumer for the `OwO Pill` Metal renderer.
    pub meter_consumer: MeterConsumer,
    /// 120 Hz HUD meter producer passed into [`DspWorker`].
    pub meter_producer: MeterProducer,
}

impl std::fmt::Debug for ActivePipelineSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActivePipelineSession")
            .field("selection", &self.selection)
            .field("granted_format", &self.granted_format)
            .finish()
    }
}

/// Outcome of processing pending CoreAudio route changes in [`AudioSupervisor::handle_route_events`].
#[derive(Debug)]
pub enum RouteHandlingOutcome {
    /// No route events were pending on the lock-free bus.
    Idle,
    /// Events were drained while capture was intentionally dormant (`OnDemand` privacy mode).
    DeferredWhileDormant(Vec<RouteEvent>),
    /// Active stream was torn down and cleanly rebuilt for the updated device/format.
    Rebuilt {
        /// Route events that triggered the rebuild.
        events: Vec<RouteEvent>,
        /// New active pipeline session with freshly bound SPSC + HUD rings.
        session: Box<ActivePipelineSession>,
    },
}

/// Off-RT audio supervisor managing `AlwaysWarm` vs `OnDemand` lifecycle, Bluetooth/A2DP
/// device pinning, ordered AUHAL teardown, and lock-free route-change rebuilds.
pub struct AudioSupervisor<H: AudioHardwareBackend, F: CaptureFactory> {
    /// Validated capture settings (mode, Bluetooth policy, ring capacities).
    config: AudioConfig,
    /// Device enumeration backend.
    hardware: H,
    /// Opens AUHAL capture streams.
    factory: F,
    /// Route-change events posted by CoreAudio listeners.
    route_bus: Arc<RouteEventBus>,
    /// Running capture stream; `None` while dormant.
    active_stream: Option<Box<dyn CaptureStream>>,
    /// Device the running stream captures from; `None` exactly when `active_stream` is.
    active_selection: Option<DeviceSelection>,
    /// Between [`Self::begin_dictation`] and [`Self::end_dictation`]/[`Self::stop`]; decides
    /// whether `OnDemand` route changes rebuild.
    dictation_active: bool,
}

impl<H: AudioHardwareBackend, F: CaptureFactory> AudioSupervisor<H, F> {
    /// Constructs a validated off-RT [`AudioSupervisor`] without starting capture yet; fails when
    /// `config` fails validation.
    pub fn new(config: AudioConfig, hardware: H, factory: F) -> AudioResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            hardware,
            factory,
            route_bus: Arc::new(RouteEventBus::new()),
            active_stream: None,
            active_selection: None,
            dictation_active: false,
        })
    }

    /// Returns a shared handle to the lock-free [`RouteEventBus`] fed by CoreAudio listeners.
    pub fn route_bus(&self) -> Arc<RouteEventBus> {
        Arc::clone(&self.route_bus)
    }

    /// Returns `true` when an AUHAL capture stream is currently running.
    pub fn is_capturing(&self) -> bool {
        self.active_stream.is_some()
    }

    /// Returns the currently selected input device, if capture is active.
    pub fn active_selection(&self) -> Option<&DeviceSelection> {
        self.active_selection.as_ref()
    }

    /// Starts the supervisor according to [`CaptureMode`]:
    /// - `AlwaysWarm`: opens AUHAL immediately for 0 ms wake and live 500 ms Pre-Roll Ring.
    /// - `OnDemand`: stays dormant (no macOS orange mic dot) until [`Self::begin_dictation`].
    ///
    /// Fails when device selection or opening the stream fails.
    pub fn start(&mut self) -> AudioResult<Option<ActivePipelineSession>> {
        match self.config.capture_mode {
            CaptureMode::AlwaysWarm => Ok(Some(self.open_capture_session()?)),
            CaptureMode::OnDemand => Ok(None),
        }
    }

    /// Called on dictation hotkey press.
    ///
    /// In `AlwaysWarm` mode, capture is already hot (returns `Ok(None)` so caller immediately
    /// calls `worker.snapshot_preroll(...)` with 0 ms wake). In `OnDemand` privacy mode, starts
    /// AUHAL on demand and returns the new [`ActivePipelineSession`]. Marks dictation active
    /// even when opening fails.
    pub fn begin_dictation(&mut self) -> AudioResult<Option<ActivePipelineSession>> {
        self.dictation_active = true;
        if self.active_stream.is_some() {
            return Ok(None);
        }
        Ok(Some(self.open_capture_session()?))
    }

    /// Called on dictation stop.
    ///
    /// In `AlwaysWarm` mode, keeps AUHAL warm for the next utterance. In `OnDemand` privacy mode,
    /// tears down AUHAL cleanly so macOS extinguishes the orange microphone indicator. Fails when
    /// the stream fails to stop.
    pub fn end_dictation(&mut self) -> AudioResult<()> {
        self.dictation_active = false;
        if self.config.capture_mode == CaptureMode::OnDemand {
            self.stop_active_stream()?;
        }
        Ok(())
    }

    /// Stops any active capture stream in strict order (RT thread stopped before buffers drop).
    pub fn stop(&mut self) -> AudioResult<()> {
        self.dictation_active = false;
        self.stop_active_stream()
    }

    /// Drains pending lock-free CoreAudio [`RouteEvent`]s off-RT, tearing down any existing
    /// AUHAL stream cleanly before rebuilding on the newly selected input device/format.
    ///
    /// Rebuilds only when capture should be running (`AlwaysWarm` with a live stream, or
    /// `OnDemand` mid-dictation); otherwise returns the drained events as deferred. Fails when
    /// teardown, device selection or reopening fails, leaving capture stopped.
    pub fn handle_route_events(&mut self) -> AudioResult<RouteHandlingOutcome> {
        let events = self.route_bus.drain_events();
        if events.is_empty() {
            return Ok(RouteHandlingOutcome::Idle);
        }

        let should_run = match self.config.capture_mode {
            CaptureMode::AlwaysWarm => self.active_stream.is_some(),
            CaptureMode::OnDemand => self.dictation_active,
        };
        if !should_run {
            return Ok(RouteHandlingOutcome::DeferredWhileDormant(events));
        }

        // Ordered teardown strictly precedes opening the replacement AUHAL stream.
        self.stop_active_stream()?;
        let session = self.open_capture_session()?;
        Ok(RouteHandlingOutcome::Rebuilt {
            events,
            session: Box::new(session),
        })
    }

    /// Picks the input device from the current default and device list under the configured
    /// Bluetooth policy; fails when the hardware query or selection fails.
    fn select_current_device(&self) -> AudioResult<DeviceSelection> {
        let default_id = self.hardware.default_input_device_id()?;
        let devices = self.hardware.list_devices()?;
        select_input_device(&devices, default_id, &self.config.bluetooth_policy)
    }

    /// Stops any running stream, then opens a new one on the selected device with fresh transfer
    /// and meter rings, recording it as active. On failure no stream is left running.
    fn open_capture_session(&mut self) -> AudioResult<ActivePipelineSession> {
        self.stop_active_stream()?;

        let selection = self.select_current_device()?;
        let (producer, transfer_consumer) =
            AudioTransferRing::channel(self.config.transfer_ring_capacity);
        let (meter_producer, meter_consumer) = MeterRing::channel(self.config.meter_ring_capacity);

        let stream = self.factory.open_stream(
            &selection.device,
            &self.config,
            producer,
            Arc::clone(&self.route_bus),
        )?;
        let granted_format = stream.granted_format();

        self.active_stream = Some(stream);
        self.active_selection = Some(selection.clone());

        Ok(ActivePipelineSession {
            selection,
            granted_format,
            transfer_consumer,
            meter_consumer,
            meter_producer,
        })
    }

    /// Takes and stops the running stream, if any, clearing the active selection first; fails
    /// when the stream's stop fails (the stream is dropped either way).
    fn stop_active_stream(&mut self) -> AudioResult<()> {
        self.active_selection = None;
        if let Some(mut stream) = self.active_stream.take() {
            stream.stop()?;
        }
        Ok(())
    }
}

impl<H: AudioHardwareBackend, F: CaptureFactory> Drop for AudioSupervisor<H, F> {
    fn drop(&mut self) {
        if let Err(err) = self.stop_active_stream() {
            eprintln!("owo-audio: failed to stop capture stream on drop: {err}");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::device::{AudioDeviceInfo, DeviceSelectionReason, TransportType};
    use crate::error::AudioError;
    use crate::preroll::AudioTransferProducer;
    use crate::vad::{EarshotVad, EnergySpectralVad};

    /// Fake device backend whose default device and device list a test can swap mid-run.
    #[derive(Clone)]
    struct MockHardware {
        /// `(default_input_device_id, devices)`, shared with clones so `set` reaches the supervisor.
        state: Arc<Mutex<(Option<u32>, Vec<AudioDeviceInfo>)>>,
    }

    impl MockHardware {
        fn new(default_id: Option<u32>, devices: Vec<AudioDeviceInfo>) -> Self {
            Self {
                state: Arc::new(Mutex::new((default_id, devices))),
            }
        }

        /// Replaces the default device and device list; fails only on a poisoned mutex.
        fn set(&self, default_id: Option<u32>, devices: Vec<AudioDeviceInfo>) -> AudioResult<()> {
            let mut guard = self.state.lock().map_err(|_| AudioError::InvalidConfig {
                field: "mock_hardware",
                reason: "mutex poisoned".to_owned(),
            })?;
            *guard = (default_id, devices);
            Ok(())
        }
    }

    impl AudioHardwareBackend for MockHardware {
        fn default_input_device_id(&self) -> AudioResult<Option<u32>> {
            let guard = self.state.lock().map_err(|_| AudioError::InvalidConfig {
                field: "mock_hardware",
                reason: "mutex poisoned".to_owned(),
            })?;
            Ok(guard.0)
        }

        fn list_devices(&self) -> AudioResult<Vec<AudioDeviceInfo>> {
            let guard = self.state.lock().map_err(|_| AudioError::InvalidConfig {
                field: "mock_hardware",
                reason: "mutex poisoned".to_owned(),
            })?;
            Ok(guard.1.clone())
        }
    }

    /// Fake capture stream that holds the transfer producer until stopped.
    struct MockStream {
        /// Format reported by `granted_format`.
        granted: GrantedHardwareFormat,
        /// Held like the RT callback holds it; dropped on stop so the consumer sees abandonment.
        producer: Option<AudioTransferProducer>,
        /// Shared count of first-time stops, read by tests.
        stops: Arc<AtomicUsize>,
        /// Makes `stop` idempotent so `Drop` does not count a second stop.
        stopped: bool,
    }

    impl CaptureStream for MockStream {
        fn granted_format(&self) -> GrantedHardwareFormat {
            self.granted
        }

        fn synthesized_host_time_count(&self) -> u64 {
            0
        }

        fn stop(&mut self) -> AudioResult<()> {
            if !self.stopped {
                self.stopped = true;
                // Ordered teardown: drop producer when stream stops, proving RT producer ends
                // before consumer teardown.
                self.producer.take();
                self.stops.fetch_add(1, Ordering::SeqCst);
            }
            Ok(())
        }
    }

    impl Drop for MockStream {
        fn drop(&mut self) {
            if let Err(err) = self.stop() {
                eprintln!("owo-audio: mock stream stop failed on drop: {err}");
            }
        }
    }

    /// Fake stream factory counting opens and stops.
    struct MockFactory {
        /// Shared count of `open_stream` calls.
        opens: Arc<AtomicUsize>,
        /// Shared stop counter handed to every stream it opens.
        stops: Arc<AtomicUsize>,
        /// Latest producer kept back from the stream when `detach_producer` is set.
        last_producer: Arc<Mutex<Option<AudioTransferProducer>>>,
        /// Gives the test the producer instead of the stream, so it can push samples itself.
        detach_producer: bool,
    }

    impl MockFactory {
        fn new(detach_producer: bool) -> Self {
            Self {
                opens: Arc::new(AtomicUsize::new(0)),
                stops: Arc::new(AtomicUsize::new(0)),
                last_producer: Arc::new(Mutex::new(None)),
                detach_producer,
            }
        }

        /// Takes the detached producer; `None` when none was kept or the mutex is poisoned.
        fn take_producer(&self) -> Option<AudioTransferProducer> {
            self.last_producer.lock().ok().and_then(|mut g| g.take())
        }
    }

    impl CaptureFactory for MockFactory {
        fn open_stream(
            &self,
            device: &AudioDeviceInfo,
            config: &AudioConfig,
            producer: AudioTransferProducer,
            _route_bus: Arc<RouteEventBus>,
        ) -> AudioResult<Box<dyn CaptureStream>> {
            self.opens.fetch_add(1, Ordering::SeqCst);
            let stream_producer = if self.detach_producer {
                if let Ok(mut g) = self.last_producer.lock() {
                    *g = Some(producer);
                }
                None
            } else {
                Some(producer)
            };

            Ok(Box::new(MockStream {
                granted: GrantedHardwareFormat {
                    device_id: device.id,
                    requested_buffer_frames: config.buffer_frames,
                    granted_buffer_frames: config.buffer_frames.as_u32(),
                    max_frames_per_slice: config.max_frames_per_slice,
                    sample_rate_hz: device.nominal_sample_rate_hz,
                    hardware_channels: device.input_channels,
                },
                producer: stream_producer,
                stops: Arc::clone(&self.stops),
                stopped: false,
            }))
        }
    }

    /// Live, mono test device.
    fn device(id: u32, name: &str, transport: TransportType, rate: u32) -> AudioDeviceInfo {
        AudioDeviceInfo {
            id,
            name: name.to_owned(),
            transport,
            nominal_sample_rate_hz: rate,
            input_channels: 1,
            is_alive: true,
        }
    }

    #[test]
    fn end_to_end_48khz_pipeline_runs_hpf_vdsp_preroll_vad_and_hud_meter_headlessly()
    -> AudioResult<()> {
        let tb = HostTimeBase::NANOS_1TO1;
        let (mut tx, rx) = AudioTransferRing::channel(8_192);
        let (meter_tx, mut meter_rx) = MeterRing::channel(64);
        let mut worker =
            DspWorker::with_timebase(rx, 48_000, Box::new(EarshotVad::new()), meter_tx, tb)?;
        assert!(worker.is_fast_path_48k());

        let total_samples = 28_800_usize;
        let start_host = 50_000_000_000_u64;
        let mut speech_frames = 0_usize;
        let mut total_meter_frames = 0_usize;

        for chunk_idx in 0..(total_samples / 128) {
            let sample_offset = chunk_idx * 128;
            let chunk: Vec<f32> = (0..128)
                .map(|i| {
                    let n = sample_offset + i;
                    let t = n as f32 / 48_000.0;
                    let rumble = 0.12 * (2.0 * std::f32::consts::PI * 50.0 * t).sin();
                    let speech = if t >= 0.20 {
                        let f0 = 135.0_f32;
                        let mut acc = 0.0_f32;
                        for h in 1..=20 {
                            let freq = f0 * (h as f32);
                            let g1 = (-((freq - 520.0) / 140.0).powi(2)).exp();
                            let g2 = 0.75 * (-((freq - 1_350.0) / 220.0).powi(2)).exp();
                            acc += (g1 + g2) / (h as f32).sqrt()
                                * (2.0 * std::f32::consts::PI * freq * t).sin();
                        }
                        acc * 0.25
                    } else {
                        0.0
                    };
                    (rumble + speech).clamp(-0.95, 0.95)
                })
                .collect();

            let chunk_ts = start_host + tb.samples_to_ticks(sample_offset as u64, 48_000)?;
            tx.push_chunk(&chunk, chunk_ts);

            let report = worker.poll_once()?;
            speech_frames += report.vad_decisions.iter().filter(|d| d.is_speech).count();
            total_meter_frames += report.meter_frames_published;
        }

        // Pre-roll ring filled to full 500 ms (8000 samples @ 16 kHz).
        assert_eq!(worker.preroll_len(), 8_000);
        let snap = worker.snapshot_preroll(400)?;
        assert_eq!(snap.samples.len(), 6_400);
        assert!(snap.start_host_time > start_host);
        assert!(
            speech_frames >= 8,
            "expected EarshotVad speech detections, got {speech_frames}"
        );
        assert!(total_meter_frames > 0);
        assert!(meter_rx.drain_latest().is_some());

        worker.reset();
        assert_eq!(worker.preroll_len(), 0);
        Ok(())
    }

    #[test]
    fn supervisor_enforces_on_demand_privacy_mode_and_always_warm_mode() -> AudioResult<()> {
        let hw = MockHardware::new(
            Some(1),
            vec![device(1, "Built-in Mic", TransportType::BuiltIn, 48_000)],
        );

        let on_demand_cfg = AudioConfig {
            capture_mode: CaptureMode::OnDemand,
            ..AudioConfig::default()
        };
        let factory = MockFactory::new(false);
        let opens = Arc::clone(&factory.opens);
        let stops = Arc::clone(&factory.stops);
        let mut sup = AudioSupervisor::new(on_demand_cfg, hw.clone(), factory)?;

        assert!(sup.start()?.is_none());
        assert!(!sup.is_capturing());
        assert_eq!(opens.load(Ordering::SeqCst), 0);

        let session = sup.begin_dictation()?;
        assert!(session.is_some());
        assert!(sup.is_capturing());
        assert_eq!(opens.load(Ordering::SeqCst), 1);

        sup.end_dictation()?;
        assert!(!sup.is_capturing());
        assert_eq!(stops.load(Ordering::SeqCst), 1);

        let warm_factory = MockFactory::new(false);
        let warm_opens = Arc::clone(&warm_factory.opens);
        let warm_stops = Arc::clone(&warm_factory.stops);
        let mut warm_sup = AudioSupervisor::new(AudioConfig::default(), hw, warm_factory)?;
        assert!(warm_sup.start()?.is_some());
        assert!(warm_sup.is_capturing());
        assert!(warm_sup.begin_dictation()?.is_none());
        warm_sup.end_dictation()?;
        assert!(warm_sup.is_capturing());
        assert_eq!(warm_opens.load(Ordering::SeqCst), 1);
        assert_eq!(warm_stops.load(Ordering::SeqCst), 0);
        warm_sup.stop()?;
        assert_eq!(warm_stops.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[test]
    fn supervisor_handles_hot_swap_bluetooth_plug_and_sample_rate_change_off_rt() -> AudioResult<()>
    {
        let hw = MockHardware::new(
            Some(1),
            vec![device(1, "Built-in Mic", TransportType::BuiltIn, 48_000)],
        );
        let factory = MockFactory::new(false);
        let opens = Arc::clone(&factory.opens);
        let stops = Arc::clone(&factory.stops);
        let mut sup = AudioSupervisor::new(AudioConfig::default(), hw.clone(), factory)?;

        let initial = sup.start()?;
        assert!(initial.is_some());
        assert_eq!(opens.load(Ordering::SeqCst), 1);

        hw.set(
            Some(99),
            vec![
                device(99, "AirPods Pro", TransportType::Bluetooth, 16_000),
                device(2, "USB Studio Mic", TransportType::Usb, 44_100),
            ],
        )?;
        sup.route_bus()
            .signal(RouteEvent::DefaultInputDeviceChanged);
        sup.route_bus().signal(RouteEvent::NominalSampleRateChanged);

        let outcome = sup.handle_route_events()?;
        match outcome {
            RouteHandlingOutcome::Rebuilt { events, session } => {
                assert_eq!(events.len(), 2);
                assert_eq!(stops.load(Ordering::SeqCst), 1);
                assert_eq!(opens.load(Ordering::SeqCst), 2);
                assert_eq!(session.selection.device.id, 2);
                assert_eq!(
                    session.selection.reason,
                    DeviceSelectionReason::BluetoothGuardFallback
                );
                assert_eq!(session.granted_format.sample_rate_hz, 44_100);

                let worker = DspWorker::with_timebase(
                    session.transfer_consumer,
                    session.granted_format.sample_rate_hz,
                    Box::new(EnergySpectralVad::new()),
                    session.meter_producer,
                    HostTimeBase::NANOS_1TO1,
                )?;
                assert!(!worker.is_fast_path_48k());
            }
            other => {
                return Err(AudioError::InvalidConfig {
                    field: "route_outcome",
                    reason: format!("expected Rebuilt outcome, got {other:?}"),
                });
            }
        }
        Ok(())
    }

    #[test]
    fn ordered_teardown_stops_stream_producer_before_consumer_drops() -> AudioResult<()> {
        let hw = MockHardware::new(
            Some(1),
            vec![device(1, "Built-in Mic", TransportType::BuiltIn, 48_000)],
        );
        let factory = MockFactory::new(false);
        let mut sup = AudioSupervisor::new(AudioConfig::default(), hw, factory)?;
        let session = sup.start()?.ok_or(AudioError::NoInputDevice)?;
        assert!(!session.transfer_consumer.is_abandoned());

        sup.stop()?;
        assert!(session.transfer_consumer.is_abandoned());
        Ok(())
    }

    #[test]
    fn detached_mock_factory_helper_delivers_samples_to_worker() -> AudioResult<()> {
        let hw = MockHardware::new(
            Some(1),
            vec![device(1, "Built-in Mic", TransportType::BuiltIn, 48_000)],
        );
        let factory = MockFactory::new(true);
        let mut sup = AudioSupervisor::new(AudioConfig::default(), hw, factory)?;
        let session = sup.start()?.ok_or(AudioError::NoInputDevice)?;
        let mut producer = sup
            .factory
            .take_producer()
            .ok_or(AudioError::NoInputDevice)?;
        let mut worker = DspWorker::with_timebase(
            session.transfer_consumer,
            session.granted_format.sample_rate_hz,
            Box::new(EnergySpectralVad::new()),
            session.meter_producer,
            HostTimeBase::NANOS_1TO1,
        )?;
        producer.push_chunk(&[0.0_f32; 300], 1_000);
        let report = worker.poll_once()?;
        assert_eq!(report.input_samples_drained, 300);
        assert_eq!(report.output_samples_16k, 100);
        Ok(())
    }

    #[test]
    fn batched_multi_callback_drain_interpolates_host_time_backwards_accurately() -> AudioResult<()>
    {
        let tb = HostTimeBase::NANOS_1TO1;
        let (mut tx, rx) = AudioTransferRing::channel(4_096);
        let (meter_tx, _meter_rx) = MeterRing::channel(16);
        let mut worker =
            DspWorker::with_timebase(rx, 48_000, Box::new(EnergySpectralVad::new()), meter_tx, tb)?;

        // Push 3 consecutive 480-sample (10 ms @ 48 kHz) callbacks BEFORE polling once so
        // `pop_chunk` drains all 1440 samples with the latest anchor at sample_index = 960.
        let t0: u64 = 100_000_000;
        let step_ns = tb.samples_to_ticks(480, 48_000)?;
        tx.push_chunk(&[0.0_f32; 480], t0);
        tx.push_chunk(&[0.0_f32; 480], t0 + step_ns);
        tx.push_chunk(&[0.0_f32; 480], t0 + 2 * step_ns);

        let report = worker.poll_once()?;
        assert_eq!(report.input_samples_drained, 1_440);
        assert_eq!(report.output_samples_16k, 480);

        // Pre-roll snapshot of all 30 ms must start at `t0`, NOT shifted forward to `t0 + 20 ms`.
        let snap = worker.snapshot_preroll(30)?;
        assert_eq!(snap.samples.len(), 480);
        assert_eq!(snap.start_host_time, t0);
        Ok(())
    }

    #[test]
    fn poll_once_emits_aligned_16ms_vad_frames_across_8ms_polls_and_flushes_tail() -> AudioResult<()>
    {
        /// Fake VAD replaying `decisions` in order, then non-speech; asserts 256-sample frames.
        struct SequenceVad {
            /// Scripted decisions, one per frame.
            decisions: Vec<VadDecision>,
            /// Next decision to return; `reset` rewinds it.
            idx: usize,
        }
        impl VadEngine for SequenceVad {
            fn process_frame(&mut self, frame: &[f32]) -> AudioResult<VadDecision> {
                assert_eq!(frame.len(), 256);
                let dec = self
                    .decisions
                    .get(self.idx)
                    .copied()
                    .unwrap_or(VadDecision {
                        is_speech: false,
                        probability: 0.0,
                    });
                self.idx += 1;
                Ok(dec)
            }
            fn frame_samples(&self) -> usize {
                256
            }
            fn reset(&mut self) {
                self.idx = 0;
            }
        }

        let tb = HostTimeBase::NANOS_1TO1;
        let (mut tx, rx) =
            AudioTransferRing::channel(crate::config::DEFAULT_TRANSFER_RING_CAPACITY);
        let (meter_tx, _meter_rx) = MeterRing::channel(32);
        let expected_decisions = vec![
            VadDecision {
                is_speech: false,
                probability: 0.12,
            },
            VadDecision {
                is_speech: true,
                probability: 0.88,
            },
            VadDecision {
                is_speech: false,
                probability: 0.09,
            },
            VadDecision {
                is_speech: true,
                probability: 0.77,
            },
        ];
        let mut worker = DspWorker::with_timebase(
            rx,
            48_000,
            Box::new(SequenceVad {
                decisions: expected_decisions.clone(),
                idx: 0,
            }),
            meter_tx,
            tb,
        )?;

        let t0: u64 = 1_000_000_000;
        let ms8_ticks = tb.samples_to_ticks(384, 48_000)?;

        tx.push_chunk(&[0.1_f32; 384], t0);
        let r1 = worker.poll_once()?;
        assert_eq!(r1.output_samples_16k, 128);
        assert!(r1.vad_frames.is_empty());
        assert!(r1.vad_decisions.is_empty());
        assert_eq!(worker.pending_vad_samples(), 128);

        tx.push_chunk(&[0.2_f32; 384], t0 + ms8_ticks);
        let r2 = worker.poll_once()?;
        assert_eq!(r2.output_samples_16k, 128);
        assert_eq!(r2.vad_frames.len(), 1);
        assert_eq!(r2.vad_frames[0].samples_16k.len(), 256);
        assert_eq!(r2.vad_frames[0].decision, expected_decisions[0]);
        assert_eq!(r2.vad_frames[0].start_host_time, t0);
        assert_eq!(worker.pending_vad_samples(), 0);

        // Two frames complete in one poll: both must come back, not only the `.last()` one.
        tx.push_chunk(&[0.3_f32; 1_920], t0 + 2 * ms8_ticks);
        let r3 = worker.poll_once()?;
        assert_eq!(r3.output_samples_16k, 640);
        assert_eq!(r3.vad_frames.len(), 2);
        assert_eq!(r3.vad_frames[0].samples_16k.len(), 256);
        assert_eq!(r3.vad_frames[0].decision, expected_decisions[1]);
        assert_eq!(r3.vad_frames[0].start_host_time, t0 + 2 * ms8_ticks);
        assert_eq!(r3.vad_frames[1].samples_16k.len(), 256);
        assert_eq!(r3.vad_frames[1].decision, expected_decisions[2]);
        assert_eq!(r3.vad_frames[1].start_host_time, t0 + 4 * ms8_ticks);
        assert_eq!(worker.pending_vad_samples(), 128);

        let tail = worker
            .flush_vad_tail()?
            .ok_or(AudioError::InvalidFrameLength {
                expected: 128,
                actual: 0,
            })?;
        assert_eq!(tail.samples_16k.len(), 128);
        assert_eq!(tail.decision, expected_decisions[3]);
        assert_eq!(tail.start_host_time, t0 + 6 * ms8_ticks);
        assert_eq!(worker.pending_vad_samples(), 0);
        assert!(worker.flush_vad_tail()?.is_none());
        Ok(())
    }
}
