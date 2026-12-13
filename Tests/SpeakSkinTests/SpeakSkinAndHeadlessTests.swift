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

    func testCLIOptionsParsesWindowAndFlags() throws {
        let defaultOpts = try SpeakCLIOptions.parse(["owo-speak"])
        XCTAssertEqual(defaultOpts.mode, .headless)
        XCTAssertEqual(defaultOpts.skin, "native-minimal")
        XCTAssertEqual(defaultOpts.state, "idle")
        XCTAssertFalse(defaultOpts.nativeMinimalOnly)
        XCTAssertFalse(defaultOpts.useLiveAudio)

        let windowOpts = try SpeakCLIOptions.parse([
            "owo-speak",
            "--window",
            "--skin", "pixel-biome",
            "--native-minimal-only",
            "--live-audio",
        ])
        XCTAssertEqual(windowOpts.mode, .window)
        XCTAssertEqual(windowOpts.skin, "pixel-biome")
        XCTAssertTrue(windowOpts.nativeMinimalOnly)
        XCTAssertTrue(windowOpts.useLiveAudio)

        let captureOpts = try SpeakCLIOptions.parse([
            "owo-speak",
            "--self-capture", "/tmp/pill.png",
            "--state", "listening",
        ])
        XCTAssertEqual(captureOpts.mode, .selfCapture)
        XCTAssertEqual(captureOpts.outPath, "/tmp/pill.png")
        XCTAssertEqual(captureOpts.state, "listening")

        XCTAssertThrowsError(try SpeakCLIOptions.parse(["owo-speak", "--bogus"])) { err in
            guard case SpeakCLIParseError.usage = err else {
                return XCTFail("expected SpeakCLIParseError.usage, got \(err)")
            }
        }
        XCTAssertThrowsError(try SpeakCLIOptions.parse(["owo-speak", "--window", "--skin"])) { err in
            guard case SpeakCLIParseError.usage = err else {
                return XCTFail("expected SpeakCLIParseError.usage, got \(err)")
            }
        }
    }

    @MainActor
    func testPanelHostTopCenterFrameAndLiveTwoWaySync() async throws {
        let layout = SpeakSkinLayout()
        let frame = SpeakPanelHost.topCenterFrame(
            for: layout,
            in: NSRect(x: 100, y: 50, width: 1440, height: 875),
            topMargin: 24
        )
        XCTAssertEqual(frame.origin.x, 660)
        XCTAssertEqual(frame.origin.y, 837)
        XCTAssertEqual(frame.size.width, 320)
        XCTAssertEqual(frame.size.height, 64)

        let clamped = SpeakPanelHost.topCenterFrame(
            for: layout,
            in: NSRect(x: 0, y: 0, width: 400, height: 80),
            topMargin: 24
        )
        XCTAssertEqual(clamped.origin.y, 0)

        let tmpDir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("owo-panel-sync-\(UUID().uuidString.prefix(8))", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)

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
            injector: injector
        )

        let panelHost = SpeakPanelHost(
            skin: skinRegistry.currentSkin,
            layout: layout,
            onCancelTap: {
                controller.cancelDictation()
            },
            onStatusTap: {
                _ = try? controller.toggleDictation(activeTarget: "pill:status_badge")
            }
        )

        let listeningApplied = expectation(description: "panelHost applied listening state")
        let doneApplied = expectation(description: "panelHost applied done state")
        let idleApplied = expectation(description: "panelHost applied idle state")
        let skinApplied = expectation(description: "panelHost applied pixel-biome skin")

        controller.onStateChange = { nextState in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    panelHost.apply(state: controller.currentState)
                    switch nextState {
                    case .listening:
                        listeningApplied.fulfill()
                    case .done:
                        doneApplied.fulfill()
                    case .idle:
                        idleApplied.fulfill()
                    case .transcribing, .error:
                        break
                    }
                }
            }
        }
        dispatcher.onSkinChange = { _ in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    panelHost.apply(skin: skinRegistry.currentSkin)
                    skinApplied.fulfill()
                }
            }
        }

        panelHost.onStatusTap()
        await fulfillment(of: [listeningApplied], timeout: 2.0)
        XCTAssertTrue(panelHost.appliedState.isListening)
        XCTAssertTrue(controller.currentState.isListening)

        _ = try dispatcher.dispatchRequest(
            method: "service.call",
            params: [
                "service_id": .string("speak"),
                "action": .string("skin_set"),
                "arguments": .object(["skin": .string("pixel-biome")]),
            ]
        )
        await fulfillment(of: [skinApplied], timeout: 2.0)
        let expectedSkin: SpeakSkinID = SpeakSkinGuard.isCompileTimeNativeMinimalOnly ? .nativeMinimal : .pixelBiome
        XCTAssertEqual(panelHost.appliedSkinID, expectedSkin)

        panelHost.onCancelTap()
        await fulfillment(of: [idleApplied], timeout: 2.0)
        XCTAssertEqual(panelHost.appliedState, .idle)
        XCTAssertEqual(controller.currentState, .idle)

        // Exercise toggleDictation -> listening -> audio RMS update -> toggleDictation -> done,
        // and verify concurrent audio frame + cancelDictation always converges panelHost to .idle.
        let listeningAgain = expectation(description: "panelHost applied second listening state")
        let rmsUpdated = expectation(description: "panelHost applied live audio RMS bands")
        controller.onStateChange = { nextState in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    panelHost.apply(state: controller.currentState)
                    switch nextState {
                    case .listening(let bands, _, _):
                        if bands.contains(where: { $0 > 0.01 }) {
                            rmsUpdated.fulfill()
                        } else {
                            listeningAgain.fulfill()
                        }
                    case .done:
                        doneApplied.fulfill()
                    case .idle, .transcribing, .error:
                        break
                    }
                }
            }
        }
        panelHost.onStatusTap()
        await fulfillment(of: [listeningAgain], timeout: 2.0)
        audio.feed(frame: AudioFrame(samples: [0.2, 0.4, -0.3, 0.5, 0.2, -0.4, 0.3, 0.6], sampleRateHz: 16_000))
        await fulfillment(of: [rmsUpdated], timeout: 2.0)
        panelHost.onStatusTap()
        await fulfillment(of: [doneApplied], timeout: 2.0)
        if case .done = panelHost.appliedState {
            // expected
        } else {
            XCTFail("expected .done state on panelHost, got \(panelHost.appliedState)")
        }

        let convergedIdle = expectation(description: "panelHost converged to idle after concurrent audio + cancel")
        convergedIdle.assertForOverFulfill = false
        controller.onStateChange = { _ in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    panelHost.apply(state: controller.currentState)
                    if controller.currentState == .idle {
                        convergedIdle.fulfill()
                    }
                }
            }
        }
        try controller.toggleDictation(activeTarget: "pill:race_test")
        audio.feed(frame: AudioFrame(samples: [0.3, 0.5, 0.7, 0.2], sampleRateHz: 16_000))
        controller.cancelDictation()
        await fulfillment(of: [convergedIdle], timeout: 2.0)
        XCTAssertEqual(panelHost.appliedState, .idle)
    }

    func testLiveHotkeyStateMachineHoldToggleShortTapAndCancel() {
        var machine = LiveHotkeyStateMachine(minHoldDurationMs: 180)

        // 1. Right Option hold >= 180ms starts on press and stops on release.
        XCTAssertEqual(
            machine.handleFlagsChanged(keyCode: LiveHotkeyStateMachine.rightOptionKeyCode, modifiers: [.option], nowMs: 1_000),
            .startDictation(trigger: "hotkey:right_option_hold")
        )
        XCTAssertEqual(
            machine.handleFlagsChanged(keyCode: LiveHotkeyStateMachine.rightOptionKeyCode, modifiers: [], nowMs: 1_250),
            .stopDictation
        )

        // 2. Short accidental Right Option tap (< 180ms) cancels cleanly instead of transcribing.
        XCTAssertEqual(
            machine.handleFlagsChanged(keyCode: LiveHotkeyStateMachine.rightOptionKeyCode, modifiers: [.option], nowMs: 2_000),
            .startDictation(trigger: "hotkey:right_option_hold")
        )
        XCTAssertEqual(
            machine.handleFlagsChanged(keyCode: LiveHotkeyStateMachine.rightOptionKeyCode, modifiers: [], nowMs: 2_090),
            .cancelDictation
        )

        // 3. Overlapping Left Option + Right Option release still exits hold cleanly instead of wedging.
        XCTAssertEqual(
            machine.handleFlagsChanged(keyCode: LiveHotkeyStateMachine.rightOptionKeyCode, modifiers: [.option], nowMs: 2_500),
            .startDictation(trigger: "hotkey:right_option_hold")
        )
        XCTAssertEqual(
            machine.handleFlagsChanged(keyCode: 58, modifiers: [], nowMs: 2_800),
            .stopDictation
        )

        // 4. Option+Space toggles start/stop and ignores key repeats or extra modifiers.
        XCTAssertEqual(
            machine.handleKeyDown(keyCode: LiveHotkeyStateMachine.spaceKeyCode, modifiers: [.option, .command], isRepeat: false),
            .none
        )
        XCTAssertEqual(
            machine.handleKeyDown(keyCode: LiveHotkeyStateMachine.spaceKeyCode, modifiers: [.option], isRepeat: false),
            .startDictation(trigger: "hotkey:option_space")
        )
        XCTAssertEqual(
            machine.handleKeyDown(keyCode: LiveHotkeyStateMachine.spaceKeyCode, modifiers: [.option], isRepeat: true),
            .none
        )
        XCTAssertEqual(
            machine.handleKeyDown(keyCode: LiveHotkeyStateMachine.spaceKeyCode, modifiers: [.option], isRepeat: false),
            .stopDictation
        )

        // 5. Right Option + Space chord upgrades hold to hands-free toggle so releasing Right Option keeps listening.
        XCTAssertEqual(
            machine.handleFlagsChanged(keyCode: LiveHotkeyStateMachine.rightOptionKeyCode, modifiers: [.option], nowMs: 4_000),
            .startDictation(trigger: "hotkey:right_option_hold")
        )
        XCTAssertEqual(
            machine.handleKeyDown(keyCode: LiveHotkeyStateMachine.spaceKeyCode, modifiers: [.option], isRepeat: false),
            .none
        )
        XCTAssertEqual(
            machine.handleFlagsChanged(keyCode: LiveHotkeyStateMachine.rightOptionKeyCode, modifiers: [], nowMs: 4_100),
            .none
        )
        XCTAssertEqual(
            machine.handleKeyDown(keyCode: LiveHotkeyStateMachine.spaceKeyCode, modifiers: [.option], isRepeat: false),
            .stopDictation
        )

        // 6. External cancel resets active state cleanly; external pill start lets Option+Space stop it.
        XCTAssertEqual(
            machine.handleKeyDown(keyCode: LiveHotkeyStateMachine.spaceKeyCode, modifiers: [.option], isRepeat: false),
            .startDictation(trigger: "hotkey:option_space")
        )
        machine.reset()
        XCTAssertEqual(
            machine.handleKeyDown(keyCode: LiveHotkeyStateMachine.spaceKeyCode, modifiers: [.option], isRepeat: false),
            .startDictation(trigger: "hotkey:option_space")
        )
        machine.syncExternalState(isListening: false)
        machine.syncExternalState(isListening: true)
        XCTAssertEqual(
            machine.handleKeyDown(keyCode: LiveHotkeyStateMachine.spaceKeyCode, modifiers: [.option], isRepeat: false),
            .stopDictation
        )
    }

    @MainActor
    func testDoneAutoResetSchedulerAndCopiedLabelRendering() {
        var scheduledDelays: [TimeInterval] = []
        var scheduledActions: [@MainActor () -> Void] = []
        var cancelCount = 0

        let scheduler = DoneAutoResetScheduler(delaySeconds: 1.8) { delay, action in
            scheduledDelays.append(delay)
            scheduledActions.append(action)
            return {
                cancelCount += 1
            }
        }

        var resetCount = 0
        scheduler.handleStateChange(.idle) { resetCount += 1 }
        scheduler.handleStateChange(.listening(rmsBands: [], elapsedMs: 100, activeTarget: nil)) { resetCount += 1 }
        XCTAssertFalse(scheduler.hasPendingReset)
        XCTAssertTrue(scheduledDelays.isEmpty)

        scheduler.handleStateChange(.done(charCount: 24, inserted: true)) { resetCount += 1 }
        XCTAssertTrue(scheduler.hasPendingReset)
        XCTAssertEqual(scheduledDelays, [1.8])
        scheduledActions[0]()
        XCTAssertEqual(resetCount, 1)
        XCTAssertFalse(scheduler.hasPendingReset)

        // Entering .done then starting .listening cancels the pending reset (even if stale timer fires).
        scheduler.handleStateChange(.done(charCount: 10, inserted: false)) { resetCount += 1 }
        XCTAssertTrue(scheduler.hasPendingReset)
        scheduler.handleStateChange(.listening(rmsBands: [], elapsedMs: 0, activeTarget: nil)) { resetCount += 1 }
        XCTAssertFalse(scheduler.hasPendingReset)
        XCTAssertGreaterThanOrEqual(cancelCount, 1)
        scheduledActions[1]()
        XCTAssertEqual(resetCount, 1)

        // Copied fallback label appears when inserted == false and charCount > 0.
        let layout = SpeakSkinLayout()
        let minimalCopied = NativeMinimalSkin().renderPrimitives(state: .done(charCount: 12, inserted: false), layout: layout)
        XCTAssertTrue(minimalCopied.contains {
            if case .text(_, _, _, _, let content, _, _, _) = $0 { return content == "Copied!" }
            return false
        })
        let minimalInserted = NativeMinimalSkin().renderPrimitives(state: .done(charCount: 12, inserted: true), layout: layout)
        XCTAssertTrue(minimalInserted.contains {
            if case .text(_, _, _, _, let content, _, _, _) = $0 { return content == "12 chars" }
            return false
        })
        let biomeCopied = PixelBiomeSkin().renderPrimitives(state: .done(charCount: 12, inserted: false), layout: layout)
        XCTAssertTrue(biomeCopied.contains {
            if case .text(_, _, _, _, let content, _, _, _) = $0 { return content == "COPIED!" }
            return false
        })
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
