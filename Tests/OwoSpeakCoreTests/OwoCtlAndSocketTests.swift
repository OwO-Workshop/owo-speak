import Darwin
import Foundation
import OwoSpeakCore
import XCTest

final class OwoCtlAndSocketTests: XCTestCase {
    func testWireCodecRoundTripHighBitUInt64AndFailClosedGuards() throws {
        let highID: UInt64 = UInt64(Int64.max) + 42
        let req = WireEnvelope.req(id: highID, method: "hello", params: ["protocol": .string("owo-ctl")])
        let frame = try OwoCtlCodec.encodeFrame(req)
        XCTAssertEqual(try OwoCtlCodec.decodeFrame(frame), req)

        // Reject negative seq on notify fail-closed.
        XCTAssertThrowsError(try OwoCtlCodec.decodePayload(
            Data("{\"type\":\"notify\",\"method\":\"speak.state\",\"seq\":-5,\"params\":{}}".utf8)
        ))

        // Reject bit 30 (reserved CBOR header) even if masked len is small or large.
        XCTAssertThrowsError(try OwoCtlCodec.validateFrameLength(OwoCtlConstants.cborReservedBit | 32)) { err in
            guard case OwoCtlError.invalidFrame = err else {
                return XCTFail("expected invalidFrame for bit 30, got \(err)")
            }
        }

        // Reject bit 31 (inband binary on JSON control decoder).
        XCTAssertThrowsError(try OwoCtlCodec.validateFrameLength(OwoCtlConstants.inbandFrameBit | 32)) { err in
            guard case OwoCtlError.invalidFrame = err else {
                return XCTFail("expected invalidFrame for bit 31, got \(err)")
            }
        }

        // Reject zero-length and oversized frames.
        XCTAssertThrowsError(try OwoCtlCodec.validateFrameLength(0))
        XCTAssertThrowsError(try OwoCtlCodec.validateFrameLength(UInt32(OwoCtlConstants.maxFrameBytes + 1)))

        // Reject trailing newline.
        XCTAssertThrowsError(try OwoCtlCodec.decodePayload(Data("{\"type\":\"ping\",\"ts_ms\":1}\n".utf8)))

        // Reject JSON depth > 64.
        let deep = Data((String(repeating: "[", count: 65) + String(repeating: "]", count: 65)).utf8)
        XCTAssertThrowsError(try OwoCtlCodec.checkJSONDepth(deep)) { err in
            guard case OwoCtlError.jsonDepthExceeded = err else {
                return XCTFail("expected jsonDepthExceeded, got \(err)")
            }
        }
    }

    func testAbilityManifestV2MCPPrefixAndComponentManifestADR0002Compliance() throws {
        let manifest = SpeakController.buildAbilityManifest()
        // Enforce every registered command carries the `speak.` prefix so `owo mcp` never drops any tool.
        try manifest.validate(forServiceID: OwoCtlConstants.speakServiceID)
        let names = Set(manifest.commands.map(\.name))
        XCTAssertTrue(names.contains("speak.dictation_start"))
        XCTAssertTrue(names.contains("speak.dictation_stop"))
        XCTAssertTrue(names.contains("speak.dictation_list"))
        XCTAssertTrue(names.contains("speak.dictation_read"))
        XCTAssertTrue(names.contains("speak.dictation_write"))
        XCTAssertTrue(names.contains("speak.dictation_delete"))
        XCTAssertTrue(names.contains("speak.meeting_start"))
        XCTAssertTrue(names.contains("speak.meeting_stop"))
        XCTAssertTrue(names.contains("speak.capture"))
        XCTAssertTrue(names.contains("speak.inject"))

        // Verify speak.capture and speak.inject publish non-empty input_schema properties.
        let capSpec = try XCTUnwrap(manifest.commands.first { $0.name == "speak.capture" })
        let capProps = try XCTUnwrap(capSpec.inputSchema["properties"]?.objectValue)
        XCTAssertNotNil(capProps["out_path"])
        XCTAssertNotNil(capProps["include_layout_rects"])

        let injSpec = try XCTUnwrap(manifest.commands.first { $0.name == "speak.inject" })
        let injProps = try XCTUnwrap(injSpec.inputSchema["properties"]?.objectValue)
        XCTAssertNotNil(injProps["events"])

        XCTAssertEqual(manifest.surfaces.first?.surface, "speak")
        XCTAssertEqual(manifest.surfaces.first?.supportsCapture, true)
        XCTAssertEqual(manifest.surfaces.first?.supportsInject, true)

        // Validate owo-component.json in repo root has zero hardcoded personal/prefix paths.
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let componentURL = repoRoot.appendingPathComponent("owo-component.json")
        let raw = try Data(contentsOf: componentURL)
        let text = try XCTUnwrap(String(data: raw, encoding: .utf8))
        XCTAssertFalse(text.contains("/Users/"))
        XCTAssertFalse(text.contains("/Volumes/"))
        XCTAssertFalse(text.contains("/opt/homebrew"))
        XCTAssertFalse(text.contains("direct_socket_path"))
        XCTAssertFalse(text.contains("unix_path"))

        let parsed = try JSONDecoder().decode(JSONValue.self, from: raw)
        let obj = try XCTUnwrap(parsed.objectValue)
        XCTAssertEqual(obj["schema_version"]?.intValue, 2)
        XCTAssertEqual(obj["service_id"]?.stringValue, "speak")
        XCTAssertEqual(obj["display_name"]?.stringValue, "OwO Speak")
        XCTAssertTrue(OwoCtlValidators.isValidServiceID(try XCTUnwrap(obj["service_id"]?.stringValue)))
        let props = try XCTUnwrap(obj["settings_meta"]?.objectValue?["properties"]?.objectValue)
        XCTAssertEqual(props["speak.encrypt"]?.objectValue?["default"]?.boolValue, false)
    }

    func testAll15InjectEventVariantsRoundTrip() throws {
        let events: [InjectEvent] = [
            .keyDown(key: "fn", modifiers: ["cmd"]),
            .keyUp(key: "fn", modifiers: []),
            .keyTap(key: "o", modifiers: ["cmd"], count: 2),
            .keyHold(key: "fn", modifiers: [], durationMs: 500),
            .text("hello"),
            .pointerClick(x: 10, y: 20, button: "left", count: 1, targetId: "cancel_button"),
            .pointerDown(x: 10, y: 20, button: "left", targetId: nil),
            .pointerMove(x: 12, y: 22),
            .pointerUp(x: 12, y: 22, button: "left"),
            .pointerHold(x: 10, y: 20, durationMs: 600, button: "left", targetId: "cancel_button"),
            .scroll(x: 10, y: 20, dx: 0, dy: -5),
            .dropFiles(x: 10, y: 20, paths: ["/tmp/sample.wav"], targetId: nil),
            .audioFixture(path: "/tmp/sample.wav"),
            .hardwareKey(keyId: "k1", pressed: true),
            .advanceMs(250),
        ]
        let batch = InjectBatchParams(surface: "speak", events: events)
        try batch.validate()
        let encoded = try JSONEncoder().encode(batch)
        let decoded = try JSONDecoder().decode(InjectBatchParams.self, from: encoded)
        XCTAssertEqual(decoded, batch)
    }

    func testAuditTokenValidationRejectsZeroAndInvalidTokens() throws {
        XCTAssertThrowsError(try PeerVerifier.validateAuditToken(
            [UInt32](repeating: 0, count: 8),
            expectedEuid: 501,
            expectedEgid: 20,
            expectedPid: 100
        ))
        XCTAssertThrowsError(try PeerVerifier.validateAuditToken(
            PeerVerifier.invalidAuditToken,
            expectedEuid: 501,
            expectedEgid: 20,
            expectedPid: 100
        ))
        var valid = [UInt32](repeating: 0, count: 8)
        valid[PeerVerifier.euidIndex] = 501
        valid[PeerVerifier.egidIndex] = 20
        valid[PeerVerifier.pidIndex] = 4242
        valid[PeerVerifier.pidVersionIndex] = 7
        XCTAssertNoThrow(try PeerVerifier.validateAuditToken(valid, expectedEuid: 501, expectedEgid: 20, expectedPid: 4242))
    }

    func testRealUnixSocketRoundTripOddRequestIDsInterleavedPingAndPermissions() throws {
        let tmpDir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("owo-sp-\(UUID().uuidString.prefix(8))", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let sockPath = tmpDir.appendingPathComponent("owod.sock").path

        let server = try UnixSocketOwoCtlServer(socketPath: sockPath)
        defer { server.close() }

        var dirStat = Darwin.stat()
        XCTAssertEqual(Darwin.lstat(tmpDir.path, &dirStat), 0)
        XCTAssertEqual(dirStat.st_mode & 0o777, 0o700)
        var sockStat = Darwin.stat()
        XCTAssertEqual(Darwin.lstat(sockPath, &sockStat), 0)
        XCTAssertEqual(sockStat.st_mode & 0o777, 0o600)

        let serverDone = expectation(description: "server handled odd-ID hello + register + interleaved ping + state.publish + service.call")
        let serverError = LockedErrorBox()

        DispatchQueue.global().async {
            do {
                let (clientFD, peer) = try server.acceptVerified()
                defer { _ = Darwin.close(clientFD) }
                guard peer.euid == Darwin.geteuid(), peer.pid == ProcessInfo.processInfo.processIdentifier else {
                    throw OwoCtlError.peerAuthFailed("unexpected peer identity")
                }

                // 1. hello (must have odd id == 1)
                let env1 = try UnixSocketFraming.readEnvelope(fd: clientFD)
                guard case .req(let id1, let m1, _) = env1, m1 == "hello", id1 == 1 else {
                    throw OwoCtlError.invalidFrame("expected hello with odd id 1")
                }
                let helloRes: [String: JSONValue] = [
                    "protocol": .string("owo-ctl"),
                    "negotiated_protocol_version": .string("2.0.0"),
                    "daemon_version": .string("2.0.0"),
                    "session_id": .string("ses_0123456789abcdef"),
                    "max_frame_bytes": .int(262_144),
                    "ping_interval_ms": .int(0),
                    "idle_timeout_ms": .int(45_000),
                    "hub_epoch": .int(1),
                ]
                try UnixSocketFraming.writeEnvelope(fd: clientFD, envelope: .resOk(id: id1, result: helloRes))

                // 2. register (must have odd id == 3); inject an interleaved ping before replying!
                let env2 = try UnixSocketFraming.readEnvelope(fd: clientFD)
                guard case .req(let id2, let m2, let p2) = env2, m2 == "register", id2 == 3 else {
                    throw OwoCtlError.invalidFrame("expected register with odd id 3")
                }
                guard p2["service_id"]?.stringValue == "speak" else {
                    throw OwoCtlError.invalidParams("expected service_id=speak")
                }
                try UnixSocketFraming.writeEnvelope(fd: clientFD, envelope: .ping(tsMs: 777))
                let pong = try UnixSocketFraming.readEnvelope(fd: clientFD)
                guard case .pong(let ts) = pong, ts == 777 else {
                    throw OwoCtlError.invalidFrame("expected pong 777 to interleaved ping")
                }
                try UnixSocketFraming.writeEnvelope(fd: clientFD, envelope: .resOk(id: id2, result: [
                    "registered": .bool(true),
                    "service_id": .string("speak"),
                    "registry_rev": .int(1),
                ]))

                // 3. state.publish (odd id == 5)
                let env3 = try UnixSocketFraming.readEnvelope(fd: clientFD)
                guard case .req(let id3, let m3, _) = env3, m3 == "state.publish", id3 == 5 else {
                    throw OwoCtlError.invalidFrame("expected state.publish with odd id 5")
                }
                try UnixSocketFraming.writeEnvelope(fd: clientFD, envelope: .resOk(id: id3, result: ["ok": .bool(true)]))

                // 4. service.call (hw Tier 3 overlay lease, odd id == 7)
                let env4 = try UnixSocketFraming.readEnvelope(fd: clientFD)
                guard case .req(let id4, let m4, let p4) = env4, m4 == "service.call", id4 == 7 else {
                    throw OwoCtlError.invalidFrame("expected service.call with odd id 7")
                }
                guard p4["service_id"]?.stringValue == "hw",
                      p4["action"]?.stringValue == "lease_acquire",
                      let args4 = p4["arguments"]?.objectValue,
                      args4["owner_id"]?.stringValue == "speak",
                      (args4["owner_pid"]?.intValue ?? 0) >= 1,
                      args4["audio_policy"]?.stringValue == "mute"
                else {
                    throw OwoCtlError.invalidParams("unexpected service.call")
                }
                try UnixSocketFraming.writeEnvelope(fd: clientFD, envelope: .resOk(id: id4, result: [
                    "lease_id": .string("lease-real-sock-1"),
                    "tier": .int(3),
                    "tier_name": .string("overlay"),
                    "audio_policy": .string("mute"),
                    "audio_muted": .bool(true),
                    "ttl_ms": .int(30_000),
                ]))
            } catch {
                serverError.set(error)
            }
            serverDone.fulfill()
        }

        let client = try UnixSocketOwoCtlTransport(socketPath: sockPath)
        defer { client.close() }
        XCTAssertEqual(client.peer.euid, Darwin.geteuid())
        XCTAssertEqual(client.peer.pid, ProcessInfo.processInfo.processIdentifier)
        XCTAssertNotEqual(client.peer.auditToken, PeerVerifier.invalidAuditToken)

        let hello = try client.handshakeHello()
        XCTAssertEqual(hello.negotiatedProtocolVersion, "2.0.0")
        XCTAssertEqual(hello.pingIntervalMs, 0)

        let reg = try client.registerService(RegisterParams(abilities: SpeakController.buildAbilityManifest()))
        XCTAssertTrue(reg.registered)
        XCTAssertEqual(reg.serviceId, "speak")

        try client.publishState(StatePublishParams(
            key: "speak.status",
            summaryState: "idle",
            payload: ["state": .string("idle")]
        ))

        let broker = OwoCtlHardwareOverlayBroker(transport: client)
        let lease = try broker.acquireOverlayLease(
            config: try OverlayLeaseConfig(ttlMs: 30_000),
            title: "Listening",
            activeTarget: "OwO Mux",
            nowMs: 1_000
        )
        XCTAssertEqual(lease.leaseId, "lease-real-sock-1")
        XCTAssertEqual(lease.tier, 3)
        XCTAssertEqual(lease.layer, "overlay")
        XCTAssertEqual(lease.audioPolicy, "mute")

        wait(for: [serverDone], timeout: 5.0)
        if let err = serverError.get() {
            XCTFail("server error: \(err)")
        }

        // Fail-closed: insecure 0644 socket permissions and symlink socket must be rejected.
        XCTAssertEqual(Darwin.chmod(sockPath, 0o644), 0)
        XCTAssertThrowsError(try SocketPathResolver.verifySocketFile(sockPath)) { err in
            guard case OwoCtlError.insecurePermissions = err else {
                return XCTFail("expected insecurePermissions, got \(err)")
            }
        }

        let symlinkPath = tmpDir.appendingPathComponent("link.sock").path
        try FileManager.default.createSymbolicLink(atPath: symlinkPath, withDestinationPath: sockPath)
        XCTAssertThrowsError(try SocketPathResolver.verifySocketFile(symlinkPath)) { err in
            guard case OwoCtlError.symlinkRefused = err else {
                return XCTFail("expected symlinkRefused, got \(err)")
            }
        }
    }

    func testConfigGetSubscribeEventsAndLKG0600Persistence() throws {
        let tmpDir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("owo-cfg-\(UUID().uuidString.prefix(8))", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let sockPath = tmpDir.appendingPathComponent("owod.sock").path

        let server = try UnixSocketOwoCtlServer(socketPath: sockPath)
        defer { server.close() }

        let serverDone = expectation(description: "server handled config.get and event.subscribe")
        let serverErr = LockedErrorBox()

        DispatchQueue.global().async {
            do {
                let (fd, _) = try server.acceptVerified()
                defer { _ = Darwin.close(fd) }

                let req1 = try UnixSocketFraming.readEnvelope(fd: fd)
                guard case .req(let id1, let m1, let p1) = req1,
                      m1 == "config.get",
                      p1["file"]?.stringValue == "config"
                else {
                    throw OwoCtlError.invalidFrame("expected config.get file=config")
                }
                try UnixSocketFraming.writeEnvelope(fd: fd, envelope: .resOk(id: id1, result: [
                    "config_rev": .int(7),
                    "file": .string("config"),
                    "config": .object([
                        "speak.skin": .string("pixel-biome"),
                        "speak.encrypt": .bool(true),
                        "speak.compute_units": .string("cpuAndGPU"),
                        "speak.overlay_ttl_ms": .int(15_000),
                        "speak.native_minimal_only": .bool(true),
                    ]),
                ]))

                let req2 = try UnixSocketFraming.readEnvelope(fd: fd)
                guard case .req(let id2, let m2, let p2) = req2,
                      m2 == "event.subscribe",
                      case .array(let topics)? = p2["topics"],
                      topics.compactMap(\.stringValue) == ["config.changed"]
                else {
                    throw OwoCtlError.invalidFrame("expected event.subscribe topics=[config.changed]")
                }
                try UnixSocketFraming.writeEnvelope(fd: fd, envelope: .resOk(id: id2, result: [
                    "subscribed": .array([.string("config.changed")]),
                ]))
            } catch {
                serverErr.set(error)
            }
            serverDone.fulfill()
        }

        let client = try UnixSocketOwoCtlTransport(socketPath: sockPath)
        defer { client.close() }

        let cfg = try client.fetchConfig(file: "config")
        XCTAssertEqual(cfg.skin, "pixel-biome")
        XCTAssertTrue(cfg.encrypt)
        XCTAssertEqual(cfg.computeUnits, "cpuAndGPU")
        XCTAssertEqual(cfg.computeMode, .cpuAndGPU)
        XCTAssertEqual(cfg.overlayTTLMs, 15_000)
        XCTAssertTrue(cfg.nativeMinimalOnly)

        let subRes = try client.subscribeEvents(topics: ["config.changed"])
        XCTAssertNotNil(subRes["subscribed"])

        wait(for: [serverDone], timeout: 5.0)
        if let err = serverErr.get() {
            XCTFail("server error: \(err)")
        }

        // Atomic 0600 LKG save/load and fail-closed symlink + insecure-mode guards.
        let lkgURL = tmpDir.appendingPathComponent("speak-lkg/lkg-config.json")
        XCTAssertNil(try SpeakRuntimeConfig.loadLKG(from: lkgURL))
        try SpeakRuntimeConfig.saveLKG(cfg, to: lkgURL)

        var st = Darwin.stat()
        XCTAssertEqual(Darwin.lstat(lkgURL.path, &st), 0)
        XCTAssertEqual(st.st_mode & 0o777, 0o600)
        XCTAssertEqual(try SpeakRuntimeConfig.loadLKG(from: lkgURL), cfg)

        // Insecure 0644 LKG file must be refused fail-closed.
        XCTAssertEqual(Darwin.chmod(lkgURL.path, 0o644), 0)
        XCTAssertThrowsError(try SpeakRuntimeConfig.loadLKG(from: lkgURL))

        // Symlinked LKG file must be refused fail-closed.
        let linkLKG = tmpDir.appendingPathComponent("speak-lkg/link-lkg.json")
        try FileManager.default.createSymbolicLink(atPath: linkLKG.path, withDestinationPath: lkgURL.path)
        XCTAssertThrowsError(try SpeakRuntimeConfig.loadLKG(from: linkLKG)) { err in
            guard case OwoeVaultError.symlinkRefused = err else {
                return XCTFail("expected symlinkRefused for symlinked LKG, got \(err)")
            }
        }
    }
}

private final class LockedErrorBox: @unchecked Sendable {
    private let lock = NSLock()
    private var error: Error?

    func set(_ err: Error) {
        lock.withLock { error = err }
    }

    func get() -> Error? {
        lock.withLock { error }
    }
}
