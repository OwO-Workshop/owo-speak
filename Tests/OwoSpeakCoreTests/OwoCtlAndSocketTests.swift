import Darwin
import Foundation
import OwoSpeakCore
import XCTest

final class OwoCtlAndSocketTests: XCTestCase {
    func testWireCodecRoundTripAndFailClosedGuards() throws {
        let req = WireEnvelope.req(id: 7, method: "hello", params: ["protocol": .string("owo-ctl")])
        let frame = try OwoCtlCodec.encodeFrame(req)
        XCTAssertEqual(try OwoCtlCodec.decodeFrame(frame), req)

        // Reject bit 30 (reserved CBOR header).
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

    func testAbilityManifestV2AndComponentManifestADR0002Compliance() throws {
        let manifest = SpeakController.buildAbilityManifest()
        try manifest.validate()
        let names = Set(manifest.commands.map(\.name))
        XCTAssertTrue(names.contains("dictation.start"))
        XCTAssertTrue(names.contains("dictation.stop"))
        XCTAssertTrue(names.contains("dictation.list"))
        XCTAssertTrue(names.contains("dictation.read"))
        XCTAssertTrue(names.contains("dictation.write"))
        XCTAssertTrue(names.contains("dictation.delete"))
        XCTAssertTrue(names.contains("meeting.start"))
        XCTAssertTrue(names.contains("meeting.stop"))
        XCTAssertTrue(names.contains("speak.capture"))
        XCTAssertTrue(names.contains("speak.inject"))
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
        XCTAssertTrue(OwoCtlValidators.isValidServiceID(try XCTUnwrap(obj["service_id"]?.stringValue)))
        let props = try XCTUnwrap(obj["settings_meta"]?.objectValue?["properties"]?.objectValue)
        XCTAssertEqual(props["speak.encrypt"]?.objectValue?["default"]?.boolValue, false)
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

    func testRealUnixSocketRoundTripWithLocalPeerTokenAndPermissions() throws {
        let tmpDir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("owo-sp-\(UUID().uuidString.prefix(8))", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let sockPath = tmpDir.appendingPathComponent("owod.sock").path

        let server = try UnixSocketOwoCtlServer(socketPath: sockPath)
        defer { server.close() }

        // Verify 0700 parent dir and 0600 socket file on disk.
        var dirStat = Darwin.stat()
        XCTAssertEqual(Darwin.lstat(tmpDir.path, &dirStat), 0)
        XCTAssertEqual(dirStat.st_mode & 0o777, 0o700)
        var sockStat = Darwin.stat()
        XCTAssertEqual(Darwin.lstat(sockPath, &sockStat), 0)
        XCTAssertEqual(sockStat.st_mode & 0o777, 0o600)

        let serverDone = expectation(description: "server handled hello + register + state.publish + service.call")
        let serverError = LockedErrorBox()

        DispatchQueue.global().async {
            do {
                let (clientFD, peer) = try server.acceptVerified()
                defer { _ = Darwin.close(clientFD) }
                guard peer.euid == Darwin.geteuid(), peer.pid == ProcessInfo.processInfo.processIdentifier else {
                    throw OwoCtlError.peerAuthFailed("unexpected peer identity")
                }

                // 1. hello
                let env1 = try UnixSocketFraming.readEnvelope(fd: clientFD)
                guard case .req(let id1, let m1, _) = env1, m1 == "hello" else {
                    throw OwoCtlError.invalidFrame("expected hello")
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

                // 2. register
                let env2 = try UnixSocketFraming.readEnvelope(fd: clientFD)
                guard case .req(let id2, let m2, let p2) = env2, m2 == "register" else {
                    throw OwoCtlError.invalidFrame("expected register")
                }
                guard p2["service_id"]?.stringValue == "speak" else {
                    throw OwoCtlError.invalidParams("expected service_id=speak")
                }
                try UnixSocketFraming.writeEnvelope(fd: clientFD, envelope: .resOk(id: id2, result: [
                    "registered": .bool(true),
                    "service_id": .string("speak"),
                    "registry_rev": .int(1),
                ]))

                // 3. state.publish
                let env3 = try UnixSocketFraming.readEnvelope(fd: clientFD)
                guard case .req(let id3, let m3, _) = env3, m3 == "state.publish" else {
                    throw OwoCtlError.invalidFrame("expected state.publish")
                }
                try UnixSocketFraming.writeEnvelope(fd: clientFD, envelope: .resOk(id: id3, result: ["ok": .bool(true)]))

                // 4. service.call (hw Tier 3 overlay lease)
                let env4 = try UnixSocketFraming.readEnvelope(fd: clientFD)
                guard case .req(let id4, let m4, let p4) = env4, m4 == "service.call" else {
                    throw OwoCtlError.invalidFrame("expected service.call")
                }
                guard p4["service_id"]?.stringValue == "hw",
                      p4["action"]?.stringValue == "surface_lease_acquire"
                else {
                    throw OwoCtlError.invalidParams("unexpected service.call")
                }
                try UnixSocketFraming.writeEnvelope(fd: clientFD, envelope: .resOk(id: id4, result: [
                    "lease_id": .string("lease-real-sock-1"),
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
            key: "status",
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
        XCTAssertEqual(lease.audioPolicy, "Mute")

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
