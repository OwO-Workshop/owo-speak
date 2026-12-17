import AVFoundation
import Foundation
@testable import OwoSpeakCore
import XCTest

final class AudioWarmupAndBufferPaddingTests: XCTestCase {

    // MARK: - 1. Leading & Trailing Silence Padding Around ASR Chunks

    func testAppleOnDeviceASREnginePadChunkWithSilenceDefaultsAndEdgeCases() {
        XCTAssertEqual(AppleOnDeviceASREngine.defaultLeadingSilenceSeconds, 0.10, accuracy: 0.0001)
        XCTAssertEqual(AppleOnDeviceASREngine.defaultTrailingSilenceSeconds, 0.25, accuracy: 0.0001)

        // 16 kHz: 100 ms leading = 1_600 zeros, 250 ms trailing = 4_000 zeros.
        let payload16k: [Float] = [0.25, -0.5, 0.75, -0.125]
        let padded16k = AppleOnDeviceASREngine.padChunkWithSilence(samples: payload16k, sampleRateHz: 16_000)
        XCTAssertEqual(padded16k.count, 1_600 + payload16k.count + 4_000)
        XCTAssertTrue(padded16k.prefix(1_600).allSatisfy { $0 == 0.0 })
        XCTAssertEqual(Array(padded16k[1_600..<(1_600 + payload16k.count)]), payload16k)
        XCTAssertTrue(padded16k.suffix(4_000).allSatisfy { $0 == 0.0 })

        // 48 kHz: 100 ms leading = 4_800 zeros, 250 ms trailing = 12_000 zeros.
        let payload48k: [Float] = [0.4, -0.4, 0.2]
        let padded48k = AppleOnDeviceASREngine.padChunkWithSilence(samples: payload48k, sampleRateHz: 48_000)
        XCTAssertEqual(padded48k.count, 4_800 + payload48k.count + 12_000)
        XCTAssertTrue(padded48k.prefix(4_800).allSatisfy { $0 == 0.0 })
        XCTAssertEqual(Array(padded48k[4_800..<(4_800 + payload48k.count)]), payload48k)
        XCTAssertTrue(padded48k.suffix(12_000).allSatisfy { $0 == 0.0 })

        // Edge cases: empty samples, non-positive sample rate, and invalid/non-positive durations fail safely.
        XCTAssertTrue(AppleOnDeviceASREngine.padChunkWithSilence(samples: [], sampleRateHz: 16_000).isEmpty)
        XCTAssertEqual(AppleOnDeviceASREngine.padChunkWithSilence(samples: payload16k, sampleRateHz: 0), payload16k)
        XCTAssertEqual(AppleOnDeviceASREngine.padChunkWithSilence(samples: payload16k, sampleRateHz: -16_000), payload16k)
        XCTAssertEqual(
            AppleOnDeviceASREngine.padChunkWithSilence(
                samples: payload16k,
                sampleRateHz: 16_000,
                leadingSilenceSeconds: -1.0,
                trailingSilenceSeconds: .nan
            ),
            payload16k
        )
        XCTAssertEqual(
            AppleOnDeviceASREngine.padChunkWithSilence(
                samples: payload16k,
                sampleRateHz: 16_000,
                leadingSilenceSeconds: .infinity,
                trailingSilenceSeconds: 0.0
            ),
            payload16k
        )
    }

    func testAppleOnDeviceASREngineStreamPaddedChunkBuffersPreservesLeadingPayloadTrailing() throws {
        let sampleRate = 16_000
        let sliceFrames = 1_000
        let payload = (0..<640).map { Float(sin(Double($0) * 0.13) * 0.4) }

        var emittedBuffers: [AVAudioPCMBuffer] = []
        try AppleOnDeviceASREngine.streamPaddedChunkBuffers(
            chunk: payload,
            sampleRateHz: sampleRate,
            sliceFrames: sliceFrames
        ) { buffer in
            emittedBuffers.append(buffer)
        }

        // Expected total: 1_600 leading + 640 payload + 4_000 trailing = 6_240 samples -> 7 buffers of <= 1_000 frames.
        XCTAssertEqual(emittedBuffers.count, 7)
        var flattened: [Float] = []
        for buf in emittedBuffers {
            XCTAssertLessThanOrEqual(Int(buf.frameLength), sliceFrames)
            XCTAssertEqual(Int(buf.format.sampleRate), sampleRate)
            XCTAssertEqual(buf.format.channelCount, 1)
            let ptr = try XCTUnwrap(buf.floatChannelData?[0])
            flattened.append(contentsOf: UnsafeBufferPointer(start: ptr, count: Int(buf.frameLength)))
        }

        XCTAssertEqual(flattened.count, 1_600 + payload.count + 4_000)
        XCTAssertTrue(flattened.prefix(1_600).allSatisfy { $0 == 0.0 })
        for idx in 0..<payload.count {
            XCTAssertEqual(flattened[1_600 + idx], payload[idx], accuracy: 1e-6)
        }
        XCTAssertTrue(flattened.suffix(4_000).allSatisfy { $0 == 0.0 })
    }

    // MARK: - 2. AVAudioEngineCaptureSource Pre-Warm, Reuse, & Flush Ordering (Zero OS Mic TCC)

    func testAVAudioEngineCaptureSourcePrewarmReusesWarmEngineAndResetsOnConfigChange() throws {
        let driver = MockAudioCaptureEngineDriver(sampleRateHz: 48_000)
        let source = AVAudioEngineCaptureSource(driver: driver, stopFlushGraceSeconds: 0.01)

        // Action-time TCC invariant: init() must NOT touch hardware or prepare an engine.
        XCTAssertEqual(driver.events, [])
        XCTAssertEqual(source.lastCapturedSampleRateHz, 16_000)

        // Explicit prewarm() prepares the engine once and caches sample rate; repeated prewarm() is idempotent.
        source.prewarm()
        source.prewarm()
        XCTAssertEqual(driver.prepareCount, 1)
        XCTAssertEqual(source.lastCapturedSampleRateHz, 48_000)

        // First capture reuses the already-prepared engine without recreating it.
        try source.startCapture { _ in }
        XCTAssertEqual(driver.startCount, 1)
        XCTAssertEqual(driver.resetCount, 0)
        driver.emitTap(samples: [0.1, 0.2, 0.3], sampleRateHz: 48_000)
        let first = source.stopCapture()
        XCTAssertEqual(first, [0.1, 0.2, 0.3])

        // Second capture reuses the warm engine kept prepared after stopCapture().
        try source.startCapture { _ in }
        XCTAssertEqual(driver.startCount, 2)
        XCTAssertEqual(driver.resetCount, 0)
        driver.emitTap(samples: [0.4, 0.5], sampleRateHz: 48_000)
        let second = source.stopCapture()
        XCTAssertEqual(second, [0.4, 0.5])

        // Simulated hardware config change invalidates the cached warm engine so next start rebuilds cleanly.
        driver.simulateConfigurationChange()
        XCTAssertEqual(driver.resetCount, 1)
        try source.startCapture { _ in }
        XCTAssertEqual(driver.startCount, 3)
        _ = source.stopCapture()
    }

    func testAVAudioEngineCaptureSourceStopCaptureFlushesInFlightTapBuffersAndOrdersStopBeforeRemoveTap() throws {
        let driver = MockAudioCaptureEngineDriver(sampleRateHz: 16_000)
        let source = AVAudioEngineCaptureSource(driver: driver, stopFlushGraceSeconds: 0.15)

        let deliveredFrames = LockedFrameCounter()
        try source.startCapture { frame in
            deliveredFrames.increment(samplesCount: frame.samples.count)
        }

        // Initial speech samples arrive before stopCapture().
        driver.emitTap(samples: [0.1, 0.2, 0.3], sampleRateHz: 16_000)

        // Simulate an in-flight CoreAudio tap buffer arriving ~15 ms after stopCapture() begins,
        // while the tap is still active inside the bounded trailing flush window.
        DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.015) {
            driver.emitTap(samples: [0.4, 0.5, 0.6], sampleRateHz: 16_000)
        }

        let captured = source.stopCapture()
        XCTAssertEqual(captured, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "in-flight trailing tap buffer must be flushed before stopCapture returns")
        XCTAssertEqual(deliveredFrames.totalSamples, 6)

        // Verify stopEngine ran strictly BEFORE removeTap, and prepareEngine kept the engine warm afterward.
        let stopIndex = try XCTUnwrap(driver.events.firstIndex(of: "stopEngine"))
        let removeTapIndex = try XCTUnwrap(driver.events.firstIndex(of: "removeTap"))
        let postPrepareIndex = try XCTUnwrap(driver.events.lastIndex(of: "prepareEngine"))
        XCTAssertLessThan(stopIndex, removeTapIndex, "AVAudioEngine.stop() must run before removeTap(onBus: 0)")
        XCTAssertLessThan(removeTapIndex, postPrepareIndex, "engine should be re-prepared after removing tap")

        // Stale tap emission after stopCapture() must NOT leak into the next session.
        driver.emitStaleTapIfCaptured(samples: [0.99, 0.99], sampleRateHz: 16_000)
        try source.startCapture { _ in }
        driver.emitTap(samples: [0.7], sampleRateHz: 16_000)
        let nextCaptured = source.stopCapture()
        XCTAssertEqual(nextCaptured, [0.7])
    }

    func testAVAudioEngineCaptureSourceDiscardCaptureSkipsFlushGraceDelay() throws {
        let driver = MockAudioCaptureEngineDriver(sampleRateHz: 16_000)
        // Use a large flush grace window to prove discardCapture() does NOT sleep for it.
        let source = AVAudioEngineCaptureSource(driver: driver, stopFlushGraceSeconds: 1.50)

        try source.startCapture { _ in }
        driver.emitTap(samples: [0.25, -0.25], sampleRateHz: 16_000)

        let startNs = DispatchTime.now().uptimeNanoseconds
        source.discardCapture()
        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - startNs) / 1_000_000.0

        XCTAssertLessThan(elapsedMs, 500.0, "discardCapture() must not block on the trailing flush grace window")
        XCTAssertFalse(driver.isRunning)

        // Next session starts clean with zero leftover discarded samples.
        try source.startCapture { _ in }
        driver.emitTap(samples: [0.8], sampleRateHz: 16_000)
        XCTAssertEqual(source.stopCapture(), [0.8])
    }

    // MARK: - 3. SpeakController Overlapped Startup & Fail-Closed Rollback

    func testSpeakControllerOverlapsHardMuteAndCaptureStartupAndPreservesLeadingAudio() throws {
        let tmpRoot = makeTempDir("overlap-startup")
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        let clock = ManualSpeakClock(initialMs: 1_000)
        // Deterministic two-way rendezvous barrier: both acquireOverlayLease and startCapture must
        // enter concurrently to cross-signal each other (serial execution would time out and fail).
        let hardMuteEntered = DispatchSemaphore(value: 0)
        let captureEntered = DispatchSemaphore(value: 0)
        let broker = DelayedOverlayBroker(
            acquireDelayMs: 0,
            onAcquire: {
                hardMuteEntered.signal()
                return captureEntered.wait(timeout: .now() + 2.0) == .success
            }
        )
        let coordinator = HardMuteCoordinator(broker: broker, clock: clock, config: try OverlayLeaseConfig())
        let vault = try SpeakVault(rootDirectory: tmpRoot, encrypt: false, keyStore: InMemoryKeyStore())
        let audio = DelayedRecordingAudioCaptureSource(
            startDelayMs: 0,
            leadingSamplesOnStart: [0.3, -0.3, 0.35, -0.35],
            sampleRateHz: 48_000,
            onStart: {
                captureEntered.signal()
                return hardMuteEntered.wait(timeout: .now() + 2.0) == .success
            }
        )
        let spyASR = RecordingSamplesASREngine()
        let states = LockedStateList()
        let controller = SpeakController(
            vault: vault,
            hardMute: coordinator,
            audioSource: audio,
            asrEngine: spyASR,
            clock: clock
        )
        controller.onStateChange = { states.append($0) }

        let lease = try controller.startDictation(activeTarget: "Editor")

        XCTAssertEqual(lease.tier, 3)
        XCTAssertTrue(coordinator.snapshot.isMuted)
        XCTAssertTrue(audio.isCapturing)
        XCTAssertTrue(broker.didOverlapWithCapture, "hardMute.enterListening and audioSource.startCapture must overlap concurrently")
        XCTAssertTrue(audio.didOverlapWithHardMute, "audioSource.startCapture and hardMute.enterListening must overlap concurrently")
        XCTAssertEqual(states.items.count, 1)
        XCTAssertTrue(states.items[0].isListening)

        audio.appendSamples([0.4, -0.4])
        let rec = try controller.stopDictation()
        XCTAssertEqual(rec.text, "captured")
        // Leading samples emitted during overlap + subsequent samples must all reach ASR with the 48 kHz rate.
        XCTAssertEqual(spyASR.capturedSamples, [0.3, -0.3, 0.35, -0.35, 0.4, -0.4])
        XCTAssertEqual(spyASR.capturedSampleRateHz, 48_000)
    }

    func testSpeakControllerOverlappedStartupFailsClosedOnHardMuteOrCaptureFailure() throws {
        let tmpRoot = makeTempDir("overlap-failclosed")
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        let clock = ManualSpeakClock(initialMs: 1_000)
        let vault = try SpeakVault(rootDirectory: tmpRoot, encrypt: false, keyStore: InMemoryKeyStore())

        // 1. hardMute.enterListening fails after audioSource.startCapture succeeded -> discardCapture() rolls back mic immediately.
        let failingBroker = DelayedOverlayBroker(acquireDelayMs: 40, failMuxMute: true)
        let coordinator1 = HardMuteCoordinator(broker: failingBroker, clock: clock, config: try OverlayLeaseConfig())
        let audio1 = DelayedRecordingAudioCaptureSource(
            startDelayMs: 10,
            leadingSamplesOnStart: [0.5, 0.5],
            sampleRateHz: 16_000
        )
        let controller1 = SpeakController(
            vault: vault,
            hardMute: coordinator1,
            audioSource: audio1,
            asrEngine: RecordingSamplesASREngine(),
            clock: clock
        )

        XCTAssertThrowsError(try controller1.startDictation(activeTarget: "Editor"))
        XCTAssertFalse(audio1.isCapturing, "audio capture must be stopped/discarded when hardMute fails")
        XCTAssertEqual(audio1.discardCount, 1, "rollback must use discardCapture() to stop without flush delay")
        XCTAssertFalse(coordinator1.snapshot.isMuted)
        XCTAssertNil(failingBroker.activeLeaseID)
        if case .error(let code, _) = controller1.currentState {
            XCTAssertEqual(code, .hardMuteUnavailable)
        } else {
            XCTFail("expected .hardMuteUnavailable, got \(controller1.currentState)")
        }

        // 2. audioSource.startCapture fails after hardMute.enterListening succeeded -> hardMute rolls back lease & mute.
        let okBroker = DelayedOverlayBroker(acquireDelayMs: 10, failMuxMute: false)
        let coordinator2 = HardMuteCoordinator(broker: okBroker, clock: clock, config: try OverlayLeaseConfig())
        let failingAudio = DelayedRecordingAudioCaptureSource(
            startDelayMs: 40,
            leadingSamplesOnStart: [],
            sampleRateHz: 16_000,
            failStart: true
        )
        let controller2 = SpeakController(
            vault: vault,
            hardMute: coordinator2,
            audioSource: failingAudio,
            asrEngine: RecordingSamplesASREngine(),
            clock: clock
        )

        XCTAssertThrowsError(try controller2.startDictation(activeTarget: "Editor"))
        XCTAssertFalse(failingAudio.isCapturing)
        XCTAssertFalse(coordinator2.snapshot.isMuted, "hardMute lease and mute must roll back when capture fails")
        XCTAssertNil(okBroker.activeLeaseID)
        if case .error(let code, _) = controller2.currentState {
            XCTAssertEqual(code, .audioCaptureFailed)
        } else {
            XCTFail("expected .audioCaptureFailed, got \(controller2.currentState)")
        }
    }

    // MARK: - Helpers

    private func makeTempDir(_ prefix: String) -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
    }
}

private final class MockAudioCaptureEngineDriver: AudioCaptureEngineDriver, @unchecked Sendable {
    private let lock = NSLock()
    private let sampleRateHz: Int
    private var prepared = false
    private var running = false
    private var activeTap: (@Sendable ([Float], Int) -> Void)?
    private var lastCapturedTap: (@Sendable ([Float], Int) -> Void)?
    private var onConfigChange: (@Sendable () -> Void)?
    private var _events: [String] = []
    private var _prepareCount = 0
    private var _startCount = 0
    private var _resetCount = 0

    init(sampleRateHz: Int) {
        self.sampleRateHz = sampleRateHz
    }

    var events: [String] { lock.withLock { _events } }
    var prepareCount: Int { lock.withLock { _prepareCount } }
    var startCount: Int { lock.withLock { _startCount } }
    var resetCount: Int { lock.withLock { _resetCount } }
    var isRunning: Bool { lock.withLock { running } }

    func setConfigurationChangeHandler(_ handler: @escaping @Sendable () -> Void) {
        lock.withLock { onConfigChange = handler }
    }

    func prepare() throws -> Int {
        lock.withLock {
            if !prepared {
                prepared = true
                _prepareCount += 1
                _events.append("prepareEngine")
            }
            return sampleRateHz
        }
    }

    func start(onBuffer: @escaping @Sendable ([Float], Int) -> Void) throws -> Int {
        lock.withLock {
            if !prepared {
                prepared = true
                _prepareCount += 1
                _events.append("prepareEngine")
            }
            running = true
            activeTap = onBuffer
            lastCapturedTap = onBuffer
            _startCount += 1
            _events.append("startEngine")
            return sampleRateHz
        }
    }

    func stopAndKeepWarm() {
        lock.withLock {
            running = false
            _events.append("stopEngine")
            activeTap = nil
            _events.append("removeTap")
            prepared = true
            _events.append("prepareEngine")
        }
    }

    func reset() {
        lock.withLock {
            running = false
            prepared = false
            activeTap = nil
            _resetCount += 1
            _events.append("resetEngine")
        }
    }

    func emitTap(samples: [Float], sampleRateHz: Int) {
        let tap = lock.withLock { activeTap }
        tap?(samples, sampleRateHz)
    }

    func emitStaleTapIfCaptured(samples: [Float], sampleRateHz: Int) {
        let tap = lock.withLock { lastCapturedTap }
        tap?(samples, sampleRateHz)
    }

    func simulateConfigurationChange() {
        let cb = lock.withLock { onConfigChange }
        cb?()
    }
}

private final class LockedFrameCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    var totalSamples: Int { lock.withLock { count } }
    func increment(samplesCount: Int) { lock.withLock { count += samplesCount } }
}

private final class LockedStateList: @unchecked Sendable {
    private let lock = NSLock()
    private var states: [SpeakState] = []
    var items: [SpeakState] { lock.withLock { states } }
    func append(_ state: SpeakState) { lock.withLock { states.append(state) } }
}

private final class DelayedOverlayBroker: HardwareOverlayBroker, @unchecked Sendable {
    private let lock = NSLock()
    private let acquireDelayMs: Int
    private let failMuxMute: Bool
    private let onAcquire: (@Sendable () -> Bool)?
    private var _activeLeaseID: String?
    private var _muxMuted = false
    private var _hwMuted = false
    private var _didOverlapWithCapture = false

    init(acquireDelayMs: Int, failMuxMute: Bool = false, onAcquire: (@Sendable () -> Bool)? = nil) {
        self.acquireDelayMs = acquireDelayMs
        self.failMuxMute = failMuxMute
        self.onAcquire = onAcquire
    }

    var activeLeaseID: String? { lock.withLock { _activeLeaseID } }
    var didOverlapWithCapture: Bool { lock.withLock { _didOverlapWithCapture } }

    func acquireOverlayLease(
        config: OverlayLeaseConfig,
        title: String,
        activeTarget: String?,
        nowMs: UInt64,
        context: CallContext?
    ) throws -> ActiveOverlayLease {
        if let onAcquire {
            let overlapped = onAcquire()
            lock.withLock { _didOverlapWithCapture = overlapped }
        }
        if acquireDelayMs > 0 {
            Thread.sleep(forTimeInterval: Double(acquireDelayMs) / 1000.0)
        }
        let lease = ActiveOverlayLease(
            leaseId: "delayed-lease-\(nowMs)",
            tier: config.tier,
            layer: config.layer,
            audioPolicy: config.audioPolicy,
            acquiredAtMs: nowMs,
            ttlMs: config.ttlMs
        )
        lock.withLock { _activeLeaseID = lease.leaseId }
        return lease
    }

    func renewOverlayLease(
        leaseId: String,
        config: OverlayLeaseConfig,
        nowMs: UInt64,
        context: CallContext?
    ) throws -> ActiveOverlayLease {
        ActiveOverlayLease(
            leaseId: leaseId,
            tier: config.tier,
            layer: config.layer,
            audioPolicy: config.audioPolicy,
            acquiredAtMs: nowMs,
            ttlMs: config.ttlMs
        )
    }

    func releaseOverlayLease(leaseId: String, owner: String) throws {
        lock.withLock {
            if _activeLeaseID == leaseId { _activeLeaseID = nil }
        }
    }

    func setMuxHardMute(muted: Bool, reason: String, context: CallContext?) throws {
        if muted && failMuxMute {
            throw HardMuteError.hardMuteEnforcementFailed(target: "mux", reason: "injected mux failure")
        }
        lock.withLock { _muxMuted = muted }
    }

    func setHardwareHardMute(muted: Bool, reason: String, context: CallContext?) throws {
        lock.withLock { _hwMuted = muted }
    }

    func publishAudioMuteState(muted: Bool, reason: String, leaseId: String?) throws {}
}

private final class DelayedRecordingAudioCaptureSource: AudioCaptureSource, @unchecked Sendable {
    private let lock = NSLock()
    private let startDelayMs: Int
    private let leadingSamplesOnStart: [Float]
    private let sampleRateHz: Int
    private let failStart: Bool
    private let onStart: (@Sendable () -> Bool)?
    private var active = false
    private var samples: [Float] = []
    private var handler: (@Sendable (AudioFrame) -> Void)?
    private var _discardCount = 0
    private var _didOverlapWithHardMute = false

    init(
        startDelayMs: Int,
        leadingSamplesOnStart: [Float],
        sampleRateHz: Int,
        failStart: Bool = false,
        onStart: (@Sendable () -> Bool)? = nil
    ) {
        self.startDelayMs = startDelayMs
        self.leadingSamplesOnStart = leadingSamplesOnStart
        self.sampleRateHz = sampleRateHz
        self.failStart = failStart
        self.onStart = onStart
    }

    var isCapturing: Bool { lock.withLock { active } }
    var discardCount: Int { lock.withLock { _discardCount } }
    var didOverlapWithHardMute: Bool { lock.withLock { _didOverlapWithHardMute } }
    var lastCapturedSampleRateHz: Int { sampleRateHz }

    func startCapture(onFrame: @escaping @Sendable (AudioFrame) -> Void) throws {
        if let onStart {
            let overlapped = onStart()
            lock.withLock { _didOverlapWithHardMute = overlapped }
        }
        if startDelayMs > 0 {
            Thread.sleep(forTimeInterval: Double(startDelayMs) / 1000.0)
        }
        if failStart {
            throw AudioCaptureError.noInputDevice
        }
        lock.withLock {
            active = true
            handler = onFrame
            samples = leadingSamplesOnStart
        }
        if !leadingSamplesOnStart.isEmpty {
            onFrame(AudioFrame(samples: leadingSamplesOnStart, sampleRateHz: sampleRateHz))
        }
    }

    func appendSamples(_ more: [Float]) {
        let cb: (@Sendable (AudioFrame) -> Void)? = lock.withLock {
            guard active else { return nil }
            samples.append(contentsOf: more)
            return handler
        }
        cb?(AudioFrame(samples: more, sampleRateHz: sampleRateHz))
    }

    func stopCapture() -> [Float] {
        lock.withLock {
            active = false
            handler = nil
            let out = samples
            samples.removeAll(keepingCapacity: false)
            return out
        }
    }

    func discardCapture() {
        lock.withLock {
            _discardCount += 1
            active = false
            handler = nil
            samples.removeAll(keepingCapacity: false)
        }
    }
}

private final class RecordingSamplesASREngine: ASREngine, @unchecked Sendable {
    let computeUnitsName = "mockANE"
    private let lock = NSLock()
    private var _samples: [Float] = []
    private var _sampleRateHz = 0

    var capturedSamples: [Float] { lock.withLock { _samples } }
    var capturedSampleRateHz: Int { lock.withLock { _sampleRateHz } }

    func transcribe(samples: [Float], sampleRateHz: Int, language: String) throws -> TranscriptionResult {
        lock.withLock {
            _samples = samples
            _sampleRateHz = sampleRateHz
        }
        return TranscriptionResult(text: "captured", language: language, computeUnits: computeUnitsName)
    }
}
