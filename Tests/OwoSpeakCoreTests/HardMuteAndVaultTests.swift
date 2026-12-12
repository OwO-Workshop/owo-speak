import Darwin
import Foundation
import OwoSpeakCore
import OwoSpeakXPC
import XCTest

final class HardMuteAndVaultTests: XCTestCase {
    func testTier3OverlayLeaseAndFailClosedHardMuteLifecycle() throws {
        XCTAssertThrowsError(try OverlayLeaseConfig(ttlMs: 0))
        XCTAssertThrowsError(try OverlayLeaseConfig(ttlMs: 60_001))
        let cfg = try OverlayLeaseConfig(ttlMs: 30_000, renewAheadMs: 5_000)

        let clock = ManualSpeakClock(initialMs: 10_000)
        let broker = MockHardwareOverlayBroker()
        let coordinator = HardMuteCoordinator(broker: broker, clock: clock, config: cfg)

        let tmpRoot = makeTempDir("vault-hm")
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        let vault = try SpeakVault(rootDirectory: tmpRoot, encrypt: false, keyStore: InMemoryKeyStore())
        let audio = FixtureAudioCaptureSource()
        let xpc = SpeakXPCClient(mode: .inProcess(SpeakXPCWorker(engine: try CoreMLANEASREngine())))
        let controller = SpeakController(
            vault: vault,
            hardMute: coordinator,
            audioSource: audio,
            asrEngine: xpc,
            clock: clock
        )

        let lease = try controller.startDictation(activeTarget: "OwO Mux")
        XCTAssertEqual(lease.tier, 3)
        XCTAssertEqual(lease.layer, "overlay")
        XCTAssertEqual(lease.audioPolicy, "Mute")
        XCTAssertLessThanOrEqual(lease.ttlMs, 60_000)
        XCTAssertTrue(coordinator.snapshot.isMuted)
        XCTAssertTrue(broker.state.muxMuted)
        XCTAssertTrue(broker.state.hwMuted)
        XCTAssertEqual(broker.state.activeLeaseID, lease.leaseId)
        XCTAssertTrue(audio.isCapturing)

        clock.advance(byMs: 26_000)
        try controller.tick()
        XCTAssertEqual(broker.state.renewCount, 1)
        XCTAssertTrue(coordinator.snapshot.isMuted)

        let samples = (0..<1_600).map { Float(sin(Double($0) * 0.15) * 0.4) }
        audio.feed(frame: AudioFrame(samples: samples, sampleRateHz: 16_000))
        let rec = try controller.stopDictation()
        XCTAssertFalse(rec.text.isEmpty)
        XCTAssertFalse(coordinator.snapshot.isMuted)
        XCTAssertFalse(broker.state.muxMuted)
        XCTAssertFalse(broker.state.hwMuted)
        XCTAssertNil(broker.state.activeLeaseID)
        XCTAssertEqual(controller.currentState, .done(charCount: rec.text.count, inserted: true))
    }

    func testHardMuteFailsClosedOnMuxMuteFailureRenewalFailureAndNegativeWireTTL() throws {
        // 1. Fail closed on negative ttl_ms wire reply (no Swift trap!).
        let negTransport = StubOwoCtlTransport(reply: [
            "lease_id": .string("lease-neg"),
            "ttl_ms": .int(-1),
        ])
        let wireBroker = OwoCtlHardwareOverlayBroker(transport: negTransport)
        XCTAssertThrowsError(try wireBroker.acquireOverlayLease(
            config: try OverlayLeaseConfig(),
            title: "Listening",
            activeTarget: nil,
            nowMs: 1_000
        ))

        // 2. Fail closed on missing lease_id.
        let emptyIDTransport = StubOwoCtlTransport(reply: ["ttl_ms": .int(10_000)])
        XCTAssertThrowsError(try OwoCtlHardwareOverlayBroker(transport: emptyIDTransport).acquireOverlayLease(
            config: try OverlayLeaseConfig(),
            title: "Listening",
            activeTarget: nil,
            nowMs: 1_000
        ))

        // 3. Fail closed when Mux mute fails: mic NEVER opens and partial HW lease/mute roll back.
        let clock = ManualSpeakClock(initialMs: 1_000)
        let broker = MockHardwareOverlayBroker()
        broker.failMuxMute = true

        let coordinator = HardMuteCoordinator(broker: broker, clock: clock, config: try OverlayLeaseConfig())
        let tmpRoot = makeTempDir("vault-failclosed")
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        let vault = try SpeakVault(rootDirectory: tmpRoot, encrypt: false, keyStore: InMemoryKeyStore())
        let audio = FixtureAudioCaptureSource()
        let controller = SpeakController(
            vault: vault,
            hardMute: coordinator,
            audioSource: audio,
            asrEngine: try CoreMLANEASREngine(),
            clock: clock
        )

        XCTAssertThrowsError(try controller.startDictation(activeTarget: "Editor"))
        XCTAssertFalse(audio.isCapturing)
        XCTAssertFalse(coordinator.snapshot.isMuted)
        XCTAssertFalse(broker.state.hwMuted)
        XCTAssertFalse(broker.state.muxMuted)
        XCTAssertNil(broker.state.activeLeaseID)
        if case .error(let code, _) = controller.currentState {
            XCTAssertEqual(code, .hardMuteUnavailable)
        } else {
            XCTFail("expected hardMuteUnavailable error state, got \(controller.currentState)")
        }

        // 4. Lease renewal failure during tick() stops capture, releases mute, and enters `.error(.overlayLeaseInvalid)`.
        broker.failMuxMute = false
        broker.failRenew = true
        _ = try controller.startDictation(activeTarget: "Editor")
        clock.advance(byMs: 28_000)
        XCTAssertThrowsError(try controller.tick())
        XCTAssertFalse(audio.isCapturing)
        XCTAssertFalse(coordinator.snapshot.isMuted)
        if case .error(let code, _) = controller.currentState {
            XCTAssertEqual(code, .overlayLeaseInvalid)
        } else {
            XCTFail("expected overlayLeaseInvalid error state, got \(controller.currentState)")
        }
    }

    func testHardMuteReleasesOnDeinit() throws {
        let clock = ManualSpeakClock(initialMs: 1_000)
        let broker = MockHardwareOverlayBroker()
        do {
            let coordinator = HardMuteCoordinator(broker: broker, clock: clock, config: try OverlayLeaseConfig())
            _ = try coordinator.enterListening(activeTarget: "Terminal")
            XCTAssertTrue(broker.state.muxMuted)
            XCTAssertTrue(broker.state.hwMuted)
            XCTAssertNotNil(broker.state.activeLeaseID)
        }
        XCTAssertFalse(broker.state.muxMuted)
        XCTAssertFalse(broker.state.hwMuted)
        XCTAssertNil(broker.state.activeLeaseID)
    }

    func testOptInOwoeVaultEncryptDecryptTamperBrokenSymlinkAnd0600Permissions() throws {
        let tmpRoot = makeTempDir("vault-owoe")
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        let keyStore = InMemoryKeyStore()

        let vault = try SpeakVault(rootDirectory: tmpRoot, encrypt: false, keyStore: keyStore)
        XCTAssertFalse(vault.isEncryptionEnabled)
        let plainRec = SpeakRecord(
            id: "rec-plain-1",
            kind: .dictation,
            text: "Hello local Apple Silicon dictation",
            createdAtMs: 1_000,
            durationMs: 420
        )
        let plainURL = try vault.writeRecord(plainRec)
        XCTAssertEqual(plainURL.pathExtension, "json")
        XCTAssertEqual(filePermissions(plainURL.path), 0o600)
        XCTAssertEqual(filePermissions(plainURL.deletingLastPathComponent().path), 0o700)
        XCTAssertEqual(try vault.readRecord(id: "rec-plain-1", kind: .dictation), plainRec)

        vault.setEncryptionEnabled(true)
        let secretRec = SpeakRecord(
            id: "rec-secret-1",
            kind: .dictation,
            text: "Confidential encrypted dictation payload",
            createdAtMs: 2_000,
            durationMs: 850
        )
        let owoeURL = try vault.writeRecord(secretRec)
        XCTAssertEqual(owoeURL.pathExtension, "owoe")
        XCTAssertEqual(filePermissions(owoeURL.path), 0o600)

        let rawEnvelope = try Data(contentsOf: owoeURL)
        XCTAssertEqual(rawEnvelope.prefix(4), Data("OWOE".utf8))
        XCTAssertFalse(String(decoding: rawEnvelope, as: UTF8.self).contains("Confidential"))
        XCTAssertEqual(try vault.readRecord(id: "rec-secret-1", kind: .dictation), secretRec)

        // Tamper rejection across header, nonce, ciphertext, and tag bytes.
        let key = try XCTUnwrap(try keyStore.loadMasterKey())
        for flipIdx in [4, 6, 10, 22, rawEnvelope.count - 1] {
            var tampered = rawEnvelope
            tampered[flipIdx] ^= 0x01
            XCTAssertThrowsError(
                try OwoeCipher.decrypt(envelope: tampered, recordID: "dictation:rec-secret-1", keyData: key),
                "expected tamper rejection at byte \(flipIdx)"
            )
        }

        // Wrong record_id AAD mismatch MUST fail closed.
        XCTAssertThrowsError(
            try OwoeCipher.decrypt(envelope: rawEnvelope, recordID: "dictation:other-id", keyData: key)
        ) { err in
            XCTAssertEqual(err as? OwoeVaultError, .authenticationFailed)
        }

        // Legacy OWOT magic MUST fail closed.
        var legacy = rawEnvelope
        legacy.replaceSubrange(0..<4, with: Data("OWOT".utf8))
        XCTAssertThrowsError(
            try OwoeCipher.decrypt(envelope: legacy, recordID: "dictation:rec-secret-1", keyData: key)
        ) { err in
            XCTAssertEqual(err as? OwoeVaultError, .legacyOWOTFormatRejected)
        }

        // Broken symlink in vault MUST fail closed with symlinkRefused (not recordNotFound).
        let brokenLink = owoeURL.deletingLastPathComponent().appendingPathComponent("broken-link.owoe")
        try FileManager.default.createSymbolicLink(atPath: brokenLink.path, withDestinationPath: "/nonexistent/target")
        XCTAssertThrowsError(try vault.readRecord(id: "broken-link", kind: .dictation)) { err in
            guard case OwoeVaultError.symlinkRefused = err else {
                return XCTFail("expected symlinkRefused for broken symlink, got \(err)")
            }
        }
        // listRecords must surface symlink/tamper failures instead of silently skipping them.
        XCTAssertThrowsError(try vault.listRecords(kind: .dictation))

        // Path traversal ID MUST fail closed.
        XCTAssertThrowsError(try vault.readRecord(id: "../escape", kind: .dictation))
    }

    func testWavParserHandlesNonZeroDataSliceAndNaNSamples() throws {
        let wav = WavFixtureLoader.encodePCM16(samples: [0.25, -0.5, Float.nan, 0.4], sampleRateHz: 16_000)
        var prefixed = Data([0xAA, 0xBB, 0xCC, 0xDD])
        prefixed.append(wav)
        let slice = prefixed.dropFirst(4)
        XCTAssertEqual(slice.startIndex, 4)

        let frame = try WavFixtureLoader.parse(data: slice)
        XCTAssertEqual(frame.sampleRateHz, 16_000)
        XCTAssertEqual(frame.samples.count, 4)
        XCTAssertTrue(frame.rmsBands.allSatisfy(\.isFinite))
    }

    func testMeetingAndXPCServiceCallRoundTrip() throws {
        let tmpRoot = makeTempDir("vault-meeting")
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        let clock = ManualSpeakClock(initialMs: 5_000)
        let broker = MockHardwareOverlayBroker()
        let coordinator = HardMuteCoordinator(broker: broker, clock: clock, config: try OverlayLeaseConfig())
        let vault = try SpeakVault(rootDirectory: tmpRoot, encrypt: true, keyStore: InMemoryKeyStore())
        let audio = FixtureAudioCaptureSource()
        let worker = SpeakXPCWorker(engine: try CoreMLANEASREngine(computeMode: .cpuAndNeuralEngine))
        let xpc = SpeakXPCClient(mode: .inProcess(worker))

        let health = try xpc.healthCheck()
        XCTAssertTrue(health.ok)
        XCTAssertEqual(health.computeUnits, "cpuAndNeuralEngine")

        let controller = SpeakController(
            vault: vault,
            hardMute: coordinator,
            audioSource: audio,
            asrEngine: xpc,
            clock: clock
        )

        let started = try controller.handleServiceCall(command: "speak.meeting_start", arguments: ["title": .string("Standup")])
        let mtgID = try XCTUnwrap(started["id"]?.stringValue)
        XCTAssertTrue(coordinator.snapshot.isMuted)

        let pcm = (0..<1_600).map { Float(sin(Double($0) * 0.2) * 0.5) }
        audio.feed(frame: AudioFrame(samples: pcm, sampleRateHz: 16_000))
        clock.advance(byMs: 1_200)

        let stopped = try controller.handleServiceCall(command: "speak.meeting_stop", arguments: [:])
        XCTAssertEqual(stopped["id"]?.stringValue, mtgID)
        XCTAssertFalse(coordinator.snapshot.isMuted)

        let read = try controller.handleServiceCall(command: "speak.meeting_read", arguments: ["id": .string(mtgID)])
        XCTAssertEqual(read["active_target"]?.stringValue, "Standup")

        // Cancelling an active meeting clears activeMeeting cleanly.
        _ = try controller.handleServiceCall(command: "speak.meeting_start", arguments: ["title": .string("CancelMe")])
        _ = try controller.handleServiceCall(command: "speak.dictation_cancel", arguments: [:])
        let status = try controller.handleServiceCall(command: "speak.meeting_status", arguments: [:])
        XCTAssertEqual(status["active"]?.boolValue, false)
    }

    private func makeTempDir(_ prefix: String) -> URL {
        URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("\(prefix)-\(UUID().uuidString.prefix(8))", isDirectory: true)
    }

    private func filePermissions(_ path: String) -> mode_t {
        var st = Darwin.stat()
        XCTAssertEqual(Darwin.lstat(path, &st), 0)
        return st.st_mode & 0o777
    }
}

private final class StubOwoCtlTransport: OwoCtlTransport {
    let reply: [String: JSONValue]
    init(reply: [String: JSONValue]) { self.reply = reply }
    func sendRequest(method: String, params: [String: JSONValue]) throws -> [String: JSONValue] { reply }
}

final class MockHardwareOverlayBroker: HardwareOverlayBroker, @unchecked Sendable {
    struct State: Sendable {
        var activeLeaseID: String?
        var muxMuted = false
        var hwMuted = false
        var renewCount = 0
        var lastPublishedMuted: Bool?
    }

    private let lock = NSLock()
    private var _state = State()
    var failLease = false
    var failRenew = false
    var failMuxMute = false
    var failHWMute = false

    var state: State {
        lock.withLock { _state }
    }

    func acquireOverlayLease(
        config: OverlayLeaseConfig,
        title: String,
        activeTarget: String?,
        nowMs: UInt64,
        context: CallContext?
    ) throws -> ActiveOverlayLease {
        if failLease {
            throw HardMuteError.leaseAcquisitionFailed("injected failure")
        }
        let lease = ActiveOverlayLease(
            leaseId: "mock-lease-\(nowMs)",
            tier: config.tier,
            layer: config.layer,
            audioPolicy: config.audioPolicy,
            acquiredAtMs: nowMs,
            ttlMs: config.ttlMs
        )
        lock.withLock { _state.activeLeaseID = lease.leaseId }
        return lease
    }

    func renewOverlayLease(
        leaseId: String,
        config: OverlayLeaseConfig,
        nowMs: UInt64,
        context: CallContext?
    ) throws -> ActiveOverlayLease {
        if failRenew {
            throw HardMuteError.leaseAcquisitionFailed("injected renew failure")
        }
        lock.withLock { _state.renewCount += 1 }
        return ActiveOverlayLease(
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
            if _state.activeLeaseID == leaseId {
                _state.activeLeaseID = nil
            }
        }
    }

    func setMuxHardMute(muted: Bool, reason: String, context: CallContext?) throws {
        if muted && failMuxMute {
            throw HardMuteError.hardMuteEnforcementFailed(target: "mux", reason: "injected failure")
        }
        lock.withLock { _state.muxMuted = muted }
    }

    func setHardwareHardMute(muted: Bool, reason: String, context: CallContext?) throws {
        if muted && failHWMute {
            throw HardMuteError.hardMuteEnforcementFailed(target: "hw", reason: "injected failure")
        }
        lock.withLock { _state.hwMuted = muted }
    }

    func publishAudioMuteState(muted: Bool, reason: String, leaseId: String?) throws {
        lock.withLock { _state.lastPublishedMuted = muted }
    }
}
