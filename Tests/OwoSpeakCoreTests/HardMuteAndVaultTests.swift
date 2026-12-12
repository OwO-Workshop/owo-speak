import Darwin
import Foundation
import OwoSpeakCore
import OwoSpeakXPC
import XCTest

final class HardMuteAndVaultTests: XCTestCase {
    func testTier3OverlayLeaseAndFailClosedHardMuteLifecycle() throws {
        // Reject invalid TTL (> 60_000 or 0).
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

        // Enter Listening -> acquires Tier 3 overlay lease (ttl <= 60_000, Mute) and hard-mutes Mux + HW.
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

        // Advance near TTL expiry and verify lease renewal.
        clock.advance(byMs: 26_000)
        try controller.tick()
        XCTAssertEqual(broker.state.renewCount, 1)
        XCTAssertTrue(coordinator.snapshot.isMuted)

        // Feed synthetic speech audio and stop -> releases lease + unmutes Mux & HW cleanly.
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

    func testHardMuteFailsClosedWhenMuxMuteOrLeaseFails() throws {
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

        // Must fail closed: mic NEVER opens, partial HW lease & HW mute are rolled back!
        XCTAssertThrowsError(try controller.startDictation(activeTarget: "Editor"))
        XCTAssertFalse(audio.isCapturing)
        XCTAssertFalse(coordinator.snapshot.isMuted)
        XCTAssertFalse(broker.state.hwMuted)
        XCTAssertFalse(broker.state.muxMuted)
        XCTAssertNil(broker.state.activeLeaseID)
        if case .error(let code, _) = controller.currentState {
            XCTAssertEqual(code, .hardMuteUnavailable)
        } else {
            XCTFail("expected error state, got \(controller.currentState)")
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
        // Coordinator dropped -> RAII deinit must have released Tier 3 lease & unmuted Mux + HW.
        XCTAssertFalse(broker.state.muxMuted)
        XCTAssertFalse(broker.state.hwMuted)
        XCTAssertNil(broker.state.activeLeaseID)
    }

    func testOptInOwoeVaultEncryptDecryptTamperAnd0600Permissions() throws {
        let tmpRoot = makeTempDir("vault-owoe")
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        let keyStore = InMemoryKeyStore()

        // 1. Default speak.encrypt = false -> plaintext JSON with 0600 permissions inside 0700 dir.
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

        // 2. Opt-in speak.encrypt = true -> .owoe AES-256-GCM authenticated container with 0600 permissions.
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

        // 3. Tamper rejection: flipping any byte in header, nonce, ciphertext, or tag MUST fail closed.
        let key = try XCTUnwrap(try keyStore.loadMasterKey())
        for flipIdx in [4, 6, 10, 22, rawEnvelope.count - 1] {
            var tampered = rawEnvelope
            tampered[flipIdx] ^= 0x01
            XCTAssertThrowsError(
                try OwoeCipher.decrypt(envelope: tampered, recordID: "dictation:rec-secret-1", keyData: key),
                "expected tamper rejection at byte \(flipIdx)"
            )
        }

        // 4. Wrong record_id AAD mismatch MUST fail closed.
        XCTAssertThrowsError(
            try OwoeCipher.decrypt(envelope: rawEnvelope, recordID: "dictation:other-id", keyData: key)
        ) { err in
            XCTAssertEqual(err as? OwoeVaultError, .authenticationFailed)
        }

        // 5. Legacy OWOT magic MUST fail closed.
        var legacy = rawEnvelope
        legacy.replaceSubrange(0..<4, with: Data("OWOT".utf8))
        XCTAssertThrowsError(
            try OwoeCipher.decrypt(envelope: legacy, recordID: "dictation:rec-secret-1", keyData: key)
        ) { err in
            XCTAssertEqual(err as? OwoeVaultError, .legacyOWOTFormatRejected)
        }

        // 6. Path traversal ID MUST fail closed.
        XCTAssertThrowsError(try vault.readRecord(id: "../escape", kind: .dictation))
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

        let started = try controller.handleServiceCall(command: "meeting.start", arguments: ["title": .string("Standup")])
        let mtgID = try XCTUnwrap(started["id"]?.stringValue)
        XCTAssertTrue(coordinator.snapshot.isMuted)

        let pcm = (0..<1_600).map { Float(sin(Double($0) * 0.2) * 0.5) }
        audio.feed(frame: AudioFrame(samples: pcm, sampleRateHz: 16_000))
        clock.advance(byMs: 1_200)

        let stopped = try controller.handleServiceCall(command: "meeting.stop", arguments: [:])
        XCTAssertEqual(stopped["id"]?.stringValue, mtgID)
        XCTAssertFalse(coordinator.snapshot.isMuted)

        let read = try controller.handleServiceCall(command: "meeting.read", arguments: ["id": .string(mtgID)])
        XCTAssertEqual(read["active_target"]?.stringValue, "Standup")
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
    var failMuxMute = false
    var failHWMute = false

    var state: State {
        lock.withLock { _state }
    }

    func acquireOverlayLease(
        config: OverlayLeaseConfig,
        title: String,
        activeTarget: String?,
        nowMs: UInt64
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

    func renewOverlayLease(leaseId: String, config: OverlayLeaseConfig, nowMs: UInt64) throws -> ActiveOverlayLease {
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

    func setMuxHardMute(muted: Bool, reason: String) throws {
        if muted && failMuxMute {
            throw HardMuteError.hardMuteEnforcementFailed(target: "mux", reason: "injected failure")
        }
        lock.withLock { _state.muxMuted = muted }
    }

    func setHardwareHardMute(muted: Bool, reason: String) throws {
        if muted && failHWMute {
            throw HardMuteError.hardMuteEnforcementFailed(target: "hw", reason: "injected failure")
        }
        lock.withLock { _state.hwMuted = muted }
    }

    func publishAudioMuteState(muted: Bool, reason: String, leaseId: String?) throws {
        lock.withLock { _state.lastPublishedMuted = muted }
    }
}
