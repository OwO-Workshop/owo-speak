import Foundation
import Testing
@testable import OwOCameraCore

@Suite("CameraStateTests")
struct CameraStateTests {
    @Test("Decodes valid schema_version 1 payload and ignores unknown fields")
    func decodeValidPayload() throws {
        let json = """
        {
          "schema_version": 1,
          "state": "recording",
          "updated_unix_ms": 1750000000000,
          "ttl_ms": 5000,
          "pid": 4242,
          "upstream_camera_id": "builtin-camera-1",
          "transcript": "must-be-ignored"
        }
        """
        let payload = try CameraStateEvaluator.decode(data: Data(json.utf8))
        #expect(payload.schemaVersion == 1)
        #expect(payload.state == .recording)
        #expect(payload.updatedUnixMs == 1_750_000_000_000)
        #expect(payload.ttlMs == 5_000)
        #expect(payload.pid == 4242)
        #expect(payload.upstreamCameraId == "builtin-camera-1")
    }

    @Test("Rejects unsupported schema version and negative TTL")
    func rejectInvalidSchemaAndTTL() {
        let badSchema = """
        {"schema_version":2,"state":"dictating","updated_unix_ms":1750000000000,"ttl_ms":5000,"pid":100}
        """
        #expect(throws: CameraStateError.unsupportedSchemaVersion(2)) {
            try CameraStateEvaluator.decode(data: Data(badSchema.utf8))
        }

        let badTTL = """
        {"schema_version":1,"state":"dictating","updated_unix_ms":1750000000000,"ttl_ms":-1,"pid":100}
        """
        #expect(throws: CameraStateError.negativeTTL(-1)) {
            try CameraStateEvaluator.decode(data: Data(badTTL.utf8))
        }

        let badTimestamp = """
        {"schema_version":1,"state":"dictating","updated_unix_ms":-5,"ttl_ms":5000,"pid":100}
        """
        #expect(throws: CameraStateError.negativeTimestamp(-5)) {
            try CameraStateEvaluator.decode(data: Data(badTimestamp.utf8))
        }
    }

    @Test("Extreme negative updatedUnixMs does not overflow during evaluate")
    func extremeTimestampDoesNotOverflow() {
        let payload = CameraStatePayload(
            schemaVersion: 1,
            state: .recording,
            updatedUnixMs: Int64.min,
            ttlMs: 5_000,
            pid: 4242,
            upstreamCameraId: nil
        )
        let deadResult = CameraStateEvaluator.evaluate(
            payload: payload,
            nowUnixMs: 1_750_000_000_000,
            isProcessAlive: { _ in false }
        )
        #expect(deadResult == .off)

        let aliveResult = CameraStateEvaluator.evaluate(
            payload: payload,
            nowUnixMs: 1_750_000_000_000,
            isProcessAlive: { _ in true }
        )
        #expect(aliveResult == .recording)
    }

    @Test("Recording always takes precedence over dictating and off")
    func statePrecedence() {
        #expect(DisclosureState.off < DisclosureState.dictating)
        #expect(DisclosureState.dictating < DisclosureState.recording)
        #expect(DisclosureState.resolvePrecedence([.off, .dictating]) == .dictating)
        #expect(DisclosureState.resolvePrecedence([.dictating, .recording]) == .recording)
        #expect(DisclosureState.resolvePrecedence([.recording, .dictating, .off]) == .recording)
        #expect(DisclosureState.resolvePrecedence([]) == .off)
        #expect(DisclosureState.off.badgeTitle == nil)
        #expect(DisclosureState.dictating.badgeTitle == "Dictating")
        #expect(DisclosureState.recording.badgeTitle == "Recording")
    }

    @Test("Fresh TTL keeps active state without consulting process liveness")
    func freshTTLActive() {
        let payload = CameraStatePayload(
            schemaVersion: 1,
            state: .dictating,
            updatedUnixMs: 1_750_000_000_000,
            ttlMs: 5_000,
            pid: 99999,
            upstreamCameraId: nil
        )
        let state = CameraStateEvaluator.evaluate(
            payload: payload,
            nowUnixMs: 1_750_000_004_999,
            isProcessAlive: { _ in false }
        )
        #expect(state == .dictating)
    }

    @Test("Stale TTL with dead PID reverts to off; alive PID fails closed")
    func staleTTLDeadVsAlivePID() {
        let dictatingPayload = CameraStatePayload(
            schemaVersion: 1,
            state: .dictating,
            updatedUnixMs: 1_750_000_000_000,
            ttlMs: 5_000,
            pid: 4242,
            upstreamCameraId: nil
        )
        let recordingPayload = CameraStatePayload(
            schemaVersion: 1,
            state: .recording,
            updatedUnixMs: 1_750_000_000_000,
            ttlMs: 5_000,
            pid: 4242,
            upstreamCameraId: nil
        )
        let expiredNow: Int64 = 1_750_000_005_001

        let deadDictating = CameraStateEvaluator.evaluate(
            payload: dictatingPayload,
            nowUnixMs: expiredNow,
            isProcessAlive: { _ in false }
        )
        #expect(deadDictating == .off)

        let deadRecording = CameraStateEvaluator.evaluate(
            payload: recordingPayload,
            nowUnixMs: expiredNow,
            isProcessAlive: { _ in false }
        )
        #expect(deadRecording == .off)

        let aliveDictating = CameraStateEvaluator.evaluate(
            payload: dictatingPayload,
            nowUnixMs: expiredNow,
            isProcessAlive: { pid in pid == 4242 }
        )
        #expect(aliveDictating == .dictating)

        let aliveRecording = CameraStateEvaluator.evaluate(
            payload: recordingPayload,
            nowUnixMs: expiredNow,
            isProcessAlive: { pid in pid == 4242 }
        )
        #expect(aliveRecording == .recording)
    }

    @Test("Real OS process liveness check handles current PID and invalid PID")
    func osProcessLiveness() {
        #expect(CameraStateEvaluator.isProcessAlive(pid: getpid()) == true)
        #expect(CameraStateEvaluator.isProcessAlive(pid: 0) == false)
        #expect(CameraStateEvaluator.isProcessAlive(pid: -1) == false)
    }

    @Test("Loads state from App Group fallback when primary file is missing")
    func loadStateFallbackURL() throws {
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("owo-camera-state-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let primaryURL = tempRoot.appendingPathComponent("missing/camera-state.json")
        let fallbackURL = tempRoot.appendingPathComponent("app-group/camera-state.json")
        try FileManager.default.createDirectory(
            at: fallbackURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let json = """
        {"schema_version":1,"state":"recording","updated_unix_ms":1750000000000,"ttl_ms":10000,"pid":1234,"upstream_camera_id":"cam-42"}
        """
        try Data(json.utf8).write(to: fallbackURL)

        let loaded = CameraStateEvaluator.loadState(
            from: [primaryURL, fallbackURL],
            nowUnixMs: 1_750_000_001_000,
            isProcessAlive: { _ in true }
        )
        #expect(loaded.state == .recording)
        #expect(loaded.upstreamCameraId == "cam-42")
    }

    @Test("Active App Group state takes precedence over stale off primary file")
    func activeFallbackBeatsStalePrimary() throws {
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("owo-camera-precedence-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let primaryURL = tempRoot.appendingPathComponent("primary.json")
        let fallbackURL = tempRoot.appendingPathComponent("fallback.json")
        try Data("""
        {"schema_version":1,"state":"off","updated_unix_ms":1750000000000,"ttl_ms":5000,"pid":100}
        """.utf8).write(to: primaryURL)
        try Data("""
        {"schema_version":1,"state":"recording","updated_unix_ms":1750000001000,"ttl_ms":5000,"pid":200,"upstream_camera_id":"cam-9"}
        """.utf8).write(to: fallbackURL)

        let loaded = CameraStateEvaluator.loadState(
            from: [primaryURL, fallbackURL],
            nowUnixMs: 1_750_000_002_000,
            isProcessAlive: { _ in true }
        )
        #expect(loaded.state == .recording)
        #expect(loaded.upstreamCameraId == "cam-9")
    }

    @Test("Missing or malformed state files default safely to off")
    func missingOrMalformedStateDefaultsOff() throws {
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("owo-camera-corrupt-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let corruptURL = tempRoot.appendingPathComponent("corrupt.json")
        try Data("not-valid-json".utf8).write(to: corruptURL)

        let loaded = CameraStateEvaluator.loadState(
            from: [corruptURL, tempRoot.appendingPathComponent("absent.json")],
            nowUnixMs: 1_750_000_001_000,
            isProcessAlive: { _ in true }
        )
        #expect(loaded.state == .off)
        #expect(loaded.upstreamCameraId == nil)
    }

    @Test("DarwinStateObserver receives Darwin notification posts")
    func darwinObserverReceivesPost() {
        let uniqueName = "dev.constdecimalserrno.owo-speak.test.\(UUID().uuidString)"
        let semaphore = DispatchSemaphore(value: 0)
        let observer = DarwinStateObserver(notificationName: uniqueName) {
            semaphore.signal()
        }
        defer { observer.stop() }

        CFNotificationCenterPostNotification(
            CFNotificationCenterGetDarwinNotifyCenter(),
            CFNotificationName(uniqueName as CFString),
            nil,
            nil,
            true
        )

        let received = semaphore.wait(timeout: .now() + 2.0) == .success
        #expect(received == true)
    }
}
