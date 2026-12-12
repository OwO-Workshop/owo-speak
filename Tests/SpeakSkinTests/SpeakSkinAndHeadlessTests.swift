import CryptoKit
import Darwin
import Foundation
import OwoSpeakCore
import SpeakSkin
import XCTest

final class SpeakSkinAndHeadlessTests: XCTestCase {
    func testSpeakSkinDecouplingAndStrictLayoutInvariant() throws {
        let minimal = NativeMinimalSkin()
        let biome = PixelBiomeSkin()
        XCTAssertEqual(minimal.id, .nativeMinimal)
        XCTAssertEqual(minimal.displayMode, "boring")
        XCTAssertFalse(minimal.usesPixelAssets)

        XCTAssertEqual(biome.id, .pixelBiome)
        XCTAssertEqual(biome.displayMode, "fun")
        XCTAssertTrue(biome.usesPixelAssets)

        let layoutA = SpeakSkinLayout()
        let layoutB = SpeakSkinLayout()
        XCTAssertEqual(layoutA.allRects, layoutB.allRects)
        XCTAssertEqual(layoutA.waveformBars.count, 8)
        XCTAssertEqual(
            layoutA.hitTest(x: layoutA.cancelButton.centerX, y: layoutA.cancelButton.centerY)?.id,
            "cancel_button"
        )
    }

    func testNativeMinimalOnlyGuardRuntimeAndEnv() {
        let runtimeGuard = SpeakSkinGuard(runtimeNativeMinimalOnly: true, environment: [:])
        XCTAssertTrue(runtimeGuard.isEnforced)
        XCTAssertEqual(runtimeGuard.resolveSkinID("pixel-biome"), .nativeMinimal)

        let envGuard = SpeakSkinGuard(
            runtimeNativeMinimalOnly: false,
            environment: ["OWO_SPEAK_NATIVE_MINIMAL_ONLY": "1"]
        )
        XCTAssertTrue(envGuard.isEnforced)
        XCTAssertEqual(envGuard.resolveSkinID("pixel-biome"), .nativeMinimal)

        let registry = SpeakSkinRegistry(initialSkin: "pixel-biome", skinGuard: runtimeGuard)
        XCTAssertEqual(registry.currentSkin.id, .nativeMinimal)
        XCTAssertFalse(registry.currentSkin.usesPixelAssets)

        let openGuard = SpeakSkinGuard(runtimeNativeMinimalOnly: false, environment: [:])
        let expected: SpeakSkinID = SpeakSkinGuard.isCompileTimeNativeMinimalOnly ? .nativeMinimal : .pixelBiome
        XCTAssertEqual(openGuard.resolveSkinID("pixel-biome"), expected)
        XCTAssertEqual(openGuard.resolveSkinID("corrupt-or-missing"), .nativeMinimal)
    }

    func testRealOffscreenPNGCapture0600ConfinementPixelCapAndSymlinkRejection() throws {
        let tmpDir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("owo-cap-\(UUID().uuidString.prefix(8))", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let listeningState = SpeakState.listening(
            rmsBands: [0.2, 0.5, 0.85, 0.95, 0.7, 0.45, 0.3, 0.15],
            elapsedMs: 1_500,
            activeTarget: "OwO Mux"
        )

        let minimalCap = try SpeakOffscreenRenderer.capture(
            request: CaptureRequest(surface: "speak", includeLayoutRects: true),
            skin: NativeMinimalSkin(),
            state: listeningState,
            capturesRoot: tmpDir
        )
        XCTAssertEqual(minimalCap.skin, "native-minimal")
        XCTAssertEqual(minimalCap.displayMode, "boring")
        XCTAssertTrue(OwoCtlValidators.isValidSHA256Hex(minimalCap.sha256))
        XCTAssertEqual(minimalCap.layoutRects?.count, 12)

        let pngBytes = try Data(contentsOf: URL(fileURLWithPath: minimalCap.pngPath))
        XCTAssertEqual(pngBytes.prefix(8), Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]))
        XCTAssertTrue(pngBytes.range(of: Data("IEND".utf8)) != nil)
        let computedSHA = SHA256.hash(data: pngBytes).map { String(format: "%02x", $0) }.joined()
        XCTAssertEqual(computedSHA, minimalCap.sha256)
        var st = Darwin.stat()
        XCTAssertEqual(Darwin.lstat(minimalCap.pngPath, &st), 0)
        XCTAssertEqual(st.st_mode & 0o777, 0o600)

        let biomeCap = try SpeakOffscreenRenderer.capture(
            request: CaptureRequest(surface: "speak", includeLayoutRects: true),
            skin: PixelBiomeSkin(),
            state: listeningState,
            capturesRoot: tmpDir
        )
        XCTAssertEqual(biomeCap.skin, "pixel-biome")
        XCTAssertEqual(biomeCap.displayMode, "fun")
        XCTAssertNotEqual(biomeCap.sha256, minimalCap.sha256)
        XCTAssertEqual(biomeCap.layoutRects, minimalCap.layoutRects)

        // Fail-closed: reject `..` traversal, external absolute paths, non-.png extensions, foreign surface, and OOM pixel sizes.
        XCTAssertThrowsError(try SpeakOffscreenRenderer.capture(
            request: CaptureRequest(outPath: "../escape.png"),
            skin: NativeMinimalSkin(),
            state: .idle,
            capturesRoot: tmpDir
        ))
        XCTAssertThrowsError(try SpeakOffscreenRenderer.capture(
            request: CaptureRequest(outPath: "/tmp/outside-captures-root.png"),
            skin: NativeMinimalSkin(),
            state: .idle,
            capturesRoot: tmpDir
        ))
        XCTAssertThrowsError(try SpeakOffscreenRenderer.capture(
            request: CaptureRequest(outPath: "not-a-png.txt"),
            skin: NativeMinimalSkin(),
            state: .idle,
            capturesRoot: tmpDir
        ))
        XCTAssertThrowsError(try SpeakOffscreenRenderer.capture(
            request: CaptureRequest(surface: "mux"),
            skin: NativeMinimalSkin(),
            state: .idle,
            capturesRoot: tmpDir
        ))
        XCTAssertThrowsError(try SpeakOffscreenRenderer.capture(
            request: CaptureRequest(width: 8_192, height: 8_192, scale: 4.0),
            skin: NativeMinimalSkin(),
            state: .idle,
            capturesRoot: tmpDir
        ))

        let linkTarget = tmpDir.appendingPathComponent("real.png")
        let linkPath = tmpDir.appendingPathComponent("evil-link.png")
        try FileManager.default.createSymbolicLink(at: linkPath, withDestinationURL: linkTarget)
        XCTAssertThrowsError(try SpeakOffscreenRenderer.capture(
            request: CaptureRequest(outPath: linkPath.path),
            skin: NativeMinimalSkin(),
            state: .idle,
            capturesRoot: tmpDir
        )) { err in
            guard case OwoCtlError.symlinkRefused = err else {
                return XCTFail("expected symlinkRefused, got \(err)")
            }
        }
    }

    func testHeadlessSpeakInjectWavFixtureClockAndHitTestZeroTCC() throws {
        let tmpDir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("owo-inj-\(UUID().uuidString.prefix(8))", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)

        let samples = (0..<1_600).map { Float(sin(Double($0) * 0.12) * 0.55) }
        let wavData = WavFixtureLoader.encodePCM16(samples: samples, sampleRateHz: 16_000)
        let wavURL = tmpDir.appendingPathComponent("fixture.wav")
        try wavData.write(to: wavURL)

        let clock = ManualSpeakClock(initialMs: 1_000)
        let broker = NoopOverlayBroker()
        let hardMute = HardMuteCoordinator(broker: broker, clock: clock, config: try OverlayLeaseConfig())
        let vault = try SpeakVault(
            rootDirectory: tmpDir.appendingPathComponent("vault", isDirectory: true),
            encrypt: false,
            keyStore: InMemoryKeyStore()
        )
        let audio = FixtureAudioCaptureSource()
        let controller = SpeakController(
            vault: vault,
            hardMute: hardMute,
            audioSource: audio,
            asrEngine: try CoreMLANEASREngine(),
            clock: clock
        )
        let skinRegistry = SpeakSkinRegistry(initialSkin: "native-minimal")
        let injector = SpeakInputInjector(
            controller: controller,
            skinRegistry: skinRegistry,
            fixtureAudio: audio,
            manualClock: clock
        )

        // Reject unknown target_id and foreign surface fail-closed.
        XCTAssertThrowsError(try injector.inject(batch: InjectBatchParams(surface: "mux", events: [.advanceMs(10)])))
        XCTAssertThrowsError(try injector.inject(batch: InjectBatchParams(events: [
            .pointerClick(x: 0, y: 0, button: "left", count: 1, targetId: "nonexistent_target"),
        ])))

        let idleCap = try SpeakOffscreenRenderer.capture(
            request: CaptureRequest(surface: "speak"),
            skin: skinRegistry.currentSkin,
            state: controller.currentState,
            capturesRoot: tmpDir.appendingPathComponent("caps", isDirectory: true)
        )

        let listenReport = try injector.inject(batch: InjectBatchParams(events: [
            .audioFixture(path: wavURL.path),
            .advanceMs(1_500),
        ]))
        XCTAssertEqual(listenReport.state, "listening")
        XCTAssertTrue(listenReport.hardMuted)
        XCTAssertEqual(listenReport.endClockMs, 2_500)

        let listeningCap = try SpeakOffscreenRenderer.capture(
            request: CaptureRequest(surface: "speak"),
            skin: skinRegistry.currentSkin,
            state: controller.currentState,
            capturesRoot: tmpDir.appendingPathComponent("caps", isDirectory: true)
        )
        XCTAssertNotEqual(listeningCap.sha256, idleCap.sha256)

        let cancelReport = try injector.inject(batch: InjectBatchParams(events: [
            .pointerClick(x: 0, y: 0, button: "left", count: 1, targetId: "cancel_button"),
        ]))
        XCTAssertEqual(cancelReport.state, "idle")
        XCTAssertFalse(cancelReport.hardMuted)

        let hwReport = try injector.inject(batch: InjectBatchParams(events: [
            .hardwareKey(keyId: "k1", pressed: true),
            .audioFixture(path: wavURL.path),
            .advanceMs(600),
            .hardwareKey(keyId: "k1", pressed: false),
        ]))
        XCTAssertEqual(hwReport.state, "done")
        XCTAssertFalse(hwReport.hardMuted)
        let savedID = try XCTUnwrap(hwReport.lastRecordID)
        let saved = try vault.readRecord(id: savedID, kind: .dictation)
        XCTAssertFalse(saved.text.isEmpty)
    }

    func testServiceDispatcherOverRealUnixSocket() throws {
        let tmpDir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("owo-disp-\(UUID().uuidString.prefix(8))", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let sockPath = tmpDir.appendingPathComponent("owod.sock").path
        let server = try UnixSocketOwoCtlServer(socketPath: sockPath)
        defer { server.close() }

        let clock = ManualSpeakClock(initialMs: 1_000)
        let hardMute = HardMuteCoordinator(broker: NoopOverlayBroker(), clock: clock, config: try OverlayLeaseConfig())
        let vault = try SpeakVault(
            rootDirectory: tmpDir.appendingPathComponent("vault", isDirectory: true),
            encrypt: false,
            keyStore: InMemoryKeyStore()
        )
        let audio = FixtureAudioCaptureSource()
        let controller = SpeakController(
            vault: vault,
            hardMute: hardMute,
            audioSource: audio,
            asrEngine: try CoreMLANEASREngine(),
            clock: clock
        )
        let skinRegistry = SpeakSkinRegistry(initialSkin: "native-minimal")
        let injector = SpeakInputInjector(
            controller: controller,
            skinRegistry: skinRegistry,
            fixtureAudio: audio,
            manualClock: clock
        )
        let dispatcher = SpeakServiceDispatcher(
            controller: controller,
            skinRegistry: skinRegistry,
            injector: injector,
            capturesRoot: tmpDir.appendingPathComponent("caps", isDirectory: true)
        )

        let peerDone = expectation(description: "peer completed service.call sequence over real Unix socket")
        let peerCapturedPath = LockedStringBox()
        let peerErr = LockedStringBox()

        DispatchQueue.global().async {
            do {
                let (fd, _) = try server.acceptVerified()
                defer { _ = Darwin.close(fd) }

                try UnixSocketFraming.writeEnvelope(fd: fd, envelope: .req(
                    id: 10,
                    method: "service.call",
                    params: [
                        "service_id": .string("speak"),
                        "action": .string("skin_set"),
                        "arguments": .object(["skin": .string("pixel-biome")]),
                    ]
                ))
                let res1 = try UnixSocketFraming.readEnvelope(fd: fd)
                guard case .resOk(let id1, _) = res1, id1 == 10 else {
                    throw OwoCtlError.invalidFrame("skin_set failed")
                }

                try UnixSocketFraming.writeEnvelope(fd: fd, envelope: .req(
                    id: 12,
                    method: "service.call",
                    params: [
                        "service_id": .string("speak"),
                        "action": .string("capture"),
                        "arguments": .object(["include_layout_rects": .bool(true)]),
                    ]
                ))
                let res2 = try UnixSocketFraming.readEnvelope(fd: fd)
                guard case .resOk(let id2, let capObj) = res2, id2 == 12,
                      let pngPath = capObj["png_path"]?.stringValue
                else {
                    throw OwoCtlError.invalidFrame("capture failed")
                }
                peerCapturedPath.set(pngPath)

                try UnixSocketFraming.writeEnvelope(fd: fd, envelope: .ping(tsMs: 999))
                let res3 = try UnixSocketFraming.readEnvelope(fd: fd)
                guard case .pong(let ts) = res3, ts == 999 else {
                    throw OwoCtlError.invalidFrame("pong mismatch")
                }
            } catch {
                peerErr.set(String(describing: error))
            }
            peerDone.fulfill()
        }

        let transport = try UnixSocketOwoCtlTransport(socketPath: sockPath)
        defer { transport.close() }
        try dispatcher.serve(on: transport, maxRequests: 3)

        wait(for: [peerDone], timeout: 5.0)
        XCTAssertNil(peerErr.get())
        let captured = try XCTUnwrap(peerCapturedPath.get())
        XCTAssertTrue(FileManager.default.fileExists(atPath: captured))
    }
}

private final class LockedStringBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value: String?

    func set(_ s: String) { lock.withLock { value = s } }
    func get() -> String? { lock.withLock { value } }
}

private final class NoopOverlayBroker: HardwareOverlayBroker, @unchecked Sendable {
    func acquireOverlayLease(
        config: OverlayLeaseConfig,
        title: String,
        activeTarget: String?,
        nowMs: UInt64,
        context: CallContext?
    ) throws -> ActiveOverlayLease {
        ActiveOverlayLease(
            leaseId: "noop-\(nowMs)",
            tier: config.tier,
            layer: config.layer,
            audioPolicy: config.audioPolicy,
            acquiredAtMs: nowMs,
            ttlMs: config.ttlMs
        )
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

    func releaseOverlayLease(leaseId: String, owner: String) throws {}
    func setMuxHardMute(muted: Bool, reason: String, context: CallContext?) throws {}
    func setHardwareHardMute(muted: Bool, reason: String, context: CallContext?) throws {}
    func publishAudioMuteState(muted: Bool, reason: String, leaseId: String?) throws {}
}
