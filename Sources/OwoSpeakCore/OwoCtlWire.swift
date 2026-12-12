import Foundation

/// Canonical `owo-ctl` v2 wire constants aligned with `owo-core-v2/crates/owo-ctl`.
public enum OwoCtlConstants {
    public static let protocolName = "owo-ctl"
    public static let protocolVersion = "2.0.0"
    public static let minProtocolVersion = "2.0.0"
    public static let maxSunPathBytes = 103
    public static let maxFrameBytes = 262_144
    public static let minNegotiatedFrameBytes = 4_096
    public static let maxStatePayloadBytes = 4_096
    public static let maxJSONDepth = 64
    public static let frameHeaderLen = 4
    public static let cborReservedBit: UInt32 = 1 << 30
    public static let inbandFrameBit: UInt32 = 1 << 31
    public static let frameLenMask: UInt32 = 0x3FFF_FFFF
    public static let speakServiceID = "speak"
    public static let speakVersion = "2.0.0"
    public static let maxOverlayTTLMs: UInt64 = 60_000
    public static let defaultOverlayTTLMs: UInt64 = 30_000
}

/// Typed `owo-ctl` v2 protocol and transport errors.
public enum OwoCtlError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidFrame(String)
    case frameTooLarge(length: Int, max: Int)
    case jsonDepthExceeded(maxDepth: Int)
    case invalidUTF8
    case invalidParams(String)
    case invalidPath(path: String, reason: String)
    case symlinkRefused(String)
    case insecurePermissions(path: String, mode: UInt32, reason: String)
    case peerAuthFailed(String)
    case peerUIDMismatch(peerUID: UInt32, expectedUID: UInt32)
    case ioError(context: String, code: Int32)
    case remoteError(code: String, message: String)

    public var description: String {
        switch self {
        case .invalidFrame(let msg): return "invalid frame: \(msg)"
        case .frameTooLarge(let len, let max): return "frame length \(len) exceeds max \(max)"
        case .jsonDepthExceeded(let max): return "JSON nesting depth exceeds \(max)"
        case .invalidUTF8: return "invalid UTF-8 wire payload"
        case .invalidParams(let msg): return "invalid params: \(msg)"
        case .invalidPath(let path, let reason): return "invalid path '\(path)': \(reason)"
        case .symlinkRefused(let path): return "symlink refused at '\(path)'"
        case .insecurePermissions(let path, let mode, let reason):
            return "insecure permissions \(String(format: "0%o", mode)) on '\(path)': \(reason)"
        case .peerAuthFailed(let msg): return "peer auth failed: \(msg)"
        case .peerUIDMismatch(let peer, let expected):
            return "peer UID \(peer) does not match expected UID \(expected)"
        case .ioError(let context, let code):
            return "I/O error in \(context): errno=\(code) (\(String(cString: strerror(code))))"
        case .remoteError(let code, let message):
            return "remote error [\(code)]: \(message)"
        }
    }
}

/// Wire validators matching `owo-core-v2/crates/owo-ctl/src/model.rs`.
public enum OwoCtlValidators {
    /// Validates `^[a-z0-9][a-z0-9-]{0,31}$` (bans `_` for MCP namespace safety).
    public static func isValidServiceID(_ s: String) -> Bool {
        let bytes = Array(s.utf8)
        guard !bytes.isEmpty, bytes.count <= 32 else { return false }
        guard isLowerOrDigit(bytes[0]) else { return false }
        return bytes.dropFirst().allSatisfy { isLowerOrDigit($0) || $0 == UInt8(ascii: "-") }
    }

    /// Validates `^[a-z0-9][a-z0-9-]{0,31}\.[a-z][a-z0-9_]{0,63}$`.
    public static func isValidCommandName(_ s: String) -> Bool {
        let parts = s.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 2 else { return false }
        let svc = String(parts[0])
        let action = String(parts[1])
        return isValidServiceID(svc) && action.utf8.count <= 64 && isLowerIdent(action)
    }

    /// Validates `^[a-z][a-z0-9_-]*(\.[a-z][a-z0-9_]*)*$` with length `2..=64`.
    public static func isValidMethodName(_ s: String) -> Bool {
        let count = s.utf8.count
        guard (2...64).contains(count) else { return false }
        let parts = s.split(separator: ".", omittingEmptySubsequences: false)
        guard let first = parts.first else { return false }
        let fb = Array(first.utf8)
        guard !fb.isEmpty, isLower(fb[0]),
              fb.dropFirst().allSatisfy({ isLowerOrDigit($0) || $0 == UInt8(ascii: "_") || $0 == UInt8(ascii: "-") })
        else { return false }
        return parts.dropFirst().allSatisfy { isLowerIdent(String($0)) }
    }

    /// Validates `^[a-z][a-z0-9-]{0,31}(\.[a-z][a-z0-9_]*){1,3}$` (`<= 64` bytes).
    public static func isValidEventTopic(_ s: String) -> Bool {
        let count = s.utf8.count
        guard count >= 3, count <= 64 else { return false }
        let parts = s.split(separator: ".", omittingEmptySubsequences: false)
        guard (2...4).contains(parts.count), let first = parts.first else { return false }
        let fb = Array(first.utf8)
        guard !fb.isEmpty, fb.count <= 32, isLower(fb[0]),
              fb.dropFirst().allSatisfy({ isLowerOrDigit($0) || $0 == UInt8(ascii: "-") })
        else { return false }
        return parts.dropFirst().allSatisfy { isLowerIdent(String($0)) }
    }

    /// Validates `^[a-z0-9][a-z0-9_.-]{0,63}$`.
    public static func isValidStateKey(_ s: String) -> Bool {
        let bytes = Array(s.utf8)
        guard !bytes.isEmpty, bytes.count <= 64, isLowerOrDigit(bytes[0]) else { return false }
        return bytes.dropFirst().allSatisfy {
            isLowerOrDigit($0) || $0 == UInt8(ascii: "_") || $0 == UInt8(ascii: ".") || $0 == UInt8(ascii: "-")
        }
    }

    /// Validates `^[a-z0-9][a-z0-9_-]{0,31}$`.
    public static func isValidSurfaceID(_ s: String) -> Bool {
        let bytes = Array(s.utf8)
        guard !bytes.isEmpty, bytes.count <= 32, isLowerOrDigit(bytes[0]) else { return false }
        return bytes.dropFirst().allSatisfy {
            isLowerOrDigit($0) || $0 == UInt8(ascii: "_") || $0 == UInt8(ascii: "-")
        }
    }

    /// Validates lowercase 64-char hex SHA-256 string.
    public static func isValidSHA256Hex(_ s: String) -> Bool {
        let bytes = Array(s.utf8)
        guard bytes.count == 64 else { return false }
        return bytes.allSatisfy {
            ($0 >= UInt8(ascii: "0") && $0 <= UInt8(ascii: "9"))
                || ($0 >= UInt8(ascii: "a") && $0 <= UInt8(ascii: "f"))
        }
    }

    /// Fail-closed artifact/capture path validation: rejects empty, NUL/control bytes,
    /// `..` path traversal, and remote URL schemes.
    public static func validateSafePath(_ path: String) throws {
        let bytes = Array(path.utf8)
        guard !bytes.isEmpty, bytes.count <= 4096 else {
            throw OwoCtlError.invalidPath(path: path, reason: "path length must be 1..=4096 bytes")
        }
        if bytes.contains(where: { $0 == 0 || $0 < 0x20 || $0 == 0x7F }) {
            throw OwoCtlError.invalidPath(path: path, reason: "path contains NUL or control bytes")
        }
        let lower = path.lowercased()
        if lower.hasPrefix("http://") || lower.hasPrefix("https://") || lower.hasPrefix("file://") {
            throw OwoCtlError.invalidPath(path: path, reason: "URL schemes are forbidden")
        }
        for segment in path.split(separator: "/", omittingEmptySubsequences: false) {
            if segment == ".." {
                throw OwoCtlError.invalidPath(path: path, reason: "disallowed '..' path traversal")
            }
        }
    }

    private static func isLower(_ b: UInt8) -> Bool {
        b >= UInt8(ascii: "a") && b <= UInt8(ascii: "z")
    }

    private static func isLowerOrDigit(_ b: UInt8) -> Bool {
        isLower(b) || (b >= UInt8(ascii: "0") && b <= UInt8(ascii: "9"))
    }

    private static func isLowerIdent(_ s: String) -> Bool {
        let bytes = Array(s.utf8)
        guard !bytes.isEmpty, isLower(bytes[0]) else { return false }
        return bytes.dropFirst().allSatisfy { isLowerOrDigit($0) || $0 == UInt8(ascii: "_") }
    }
}

/// Wire error object inside `res` (`ok: false`) envelopes.
public struct WireErrorObject: Sendable, Equatable, Codable {
    public let code: String
    public let message: String
    public let retryable: Bool?

    public init(code: String, message: String, retryable: Bool? = nil) {
        self.code = code
        self.message = message
        self.retryable = retryable
    }
}

/// Top-level `owo-ctl` v2 wire envelope matching `owo-core-v2/crates/owo-ctl/src/model.rs`.
public enum WireEnvelope: Sendable, Equatable {
    case req(id: UInt64, method: String, params: [String: JSONValue])
    case resOk(id: UInt64, result: [String: JSONValue])
    case resErr(id: UInt64, error: WireErrorObject)
    case notify(method: String, seq: UInt64?, tsMs: UInt64?, params: [String: JSONValue])
    case ping(tsMs: UInt64)
    case pong(tsMs: UInt64)

    public func validate() throws {
        switch self {
        case .req(let id, let method, _):
            guard id >= 1 else {
                throw OwoCtlError.invalidParams("req.id must be >= 1")
            }
            guard OwoCtlValidators.isValidMethodName(method) else {
                throw OwoCtlError.invalidParams("invalid req.method '\(method)'")
            }
        case .resOk(let id, _):
            guard id >= 1 else {
                throw OwoCtlError.invalidParams("res.id must be >= 1")
            }
        case .resErr(let id, let error):
            guard id >= 1 else {
                throw OwoCtlError.invalidParams("res.id must be >= 1")
            }
            guard !error.code.isEmpty, !error.message.isEmpty else {
                throw OwoCtlError.invalidParams("res.error requires non-empty code and message")
            }
        case .notify(let method, _, _, _):
            guard OwoCtlValidators.isValidMethodName(method) else {
                throw OwoCtlError.invalidParams("invalid notify.method '\(method)'")
            }
        case .ping, .pong:
            break
        }
    }

    public func toJSONObject() -> [String: JSONValue] {
        switch self {
        case .req(let id, let method, let params):
            return [
                "type": .string("req"),
                "id": .int(Int64(bitPattern: id)),
                "method": .string(method),
                "params": .object(params),
            ]
        case .resOk(let id, let result):
            return [
                "type": .string("res"),
                "id": .int(Int64(bitPattern: id)),
                "ok": .bool(true),
                "result": .object(result),
            ]
        case .resErr(let id, let error):
            var errObj: [String: JSONValue] = [
                "code": .string(error.code),
                "message": .string(error.message),
            ]
            if let retryable = error.retryable {
                errObj["retryable"] = .bool(retryable)
            }
            return [
                "type": .string("res"),
                "id": .int(Int64(bitPattern: id)),
                "ok": .bool(false),
                "error": .object(errObj),
            ]
        case .notify(let method, let seq, let tsMs, let params):
            var obj: [String: JSONValue] = [
                "type": .string("notify"),
                "method": .string(method),
                "params": .object(params),
            ]
            if let seq { obj["seq"] = .int(Int64(bitPattern: seq)) }
            if let tsMs { obj["ts_ms"] = .int(Int64(bitPattern: tsMs)) }
            return obj
        case .ping(let tsMs):
            return [
                "type": .string("ping"),
                "ts_ms": .int(Int64(bitPattern: tsMs)),
            ]
        case .pong(let tsMs):
            return [
                "type": .string("pong"),
                "ts_ms": .int(Int64(bitPattern: tsMs)),
            ]
        }
    }

    public static func fromJSONObject(_ obj: [String: JSONValue]) throws -> WireEnvelope {
        guard let kind = obj["type"]?.stringValue else {
            throw OwoCtlError.invalidFrame("envelope missing string field 'type'")
        }
        let env: WireEnvelope
        switch kind {
        case "req":
            guard let id = obj["id"]?.intValue, id >= 1,
                  let method = obj["method"]?.stringValue,
                  let params = obj["params"]?.objectValue
            else {
                throw OwoCtlError.invalidFrame("malformed req envelope")
            }
            env = .req(id: UInt64(id), method: method, params: params)
        case "res":
            guard let id = obj["id"]?.intValue, id >= 1,
                  let ok = obj["ok"]?.boolValue
            else {
                throw OwoCtlError.invalidFrame("malformed res envelope")
            }
            if ok {
                guard let result = obj["result"]?.objectValue else {
                    throw OwoCtlError.invalidFrame("res ok=true missing result object")
                }
                env = .resOk(id: UInt64(id), result: result)
            } else {
                guard let errObj = obj["error"]?.objectValue,
                      let code = errObj["code"]?.stringValue,
                      let message = errObj["message"]?.stringValue
                else {
                    throw OwoCtlError.invalidFrame("res ok=false missing valid error object")
                }
                env = .resErr(
                    id: UInt64(id),
                    error: WireErrorObject(code: code, message: message, retryable: errObj["retryable"]?.boolValue)
                )
            }
        case "notify":
            guard let method = obj["method"]?.stringValue,
                  let params = obj["params"]?.objectValue
            else {
                throw OwoCtlError.invalidFrame("malformed notify envelope")
            }
            let seq = obj["seq"]?.intValue.flatMap { $0 >= 0 ? UInt64($0) : nil }
            let tsMs = obj["ts_ms"]?.intValue.flatMap { $0 >= 0 ? UInt64($0) : nil }
            env = .notify(method: method, seq: seq, tsMs: tsMs, params: params)
        case "ping":
            guard let ts = obj["ts_ms"]?.intValue, ts >= 0 else {
                throw OwoCtlError.invalidFrame("ping missing ts_ms")
            }
            env = .ping(tsMs: UInt64(ts))
        case "pong":
            guard let ts = obj["ts_ms"]?.intValue, ts >= 0 else {
                throw OwoCtlError.invalidFrame("pong missing ts_ms")
            }
            env = .pong(tsMs: UInt64(ts))
        default:
            throw OwoCtlError.invalidFrame("unknown envelope type '\(kind)'")
        }
        try env.validate()
        return env
    }
}

/// Sans-IO `u32 BE` length-prefixed UTF-8 JSON codec matching `owo-ctl/src/codec.rs`.
public enum OwoCtlCodec {
    /// Iterative O(n) JSON nesting depth check outside string literals.
    public static func checkJSONDepth(_ raw: Data, maxDepth: Int = OwoCtlConstants.maxJSONDepth) throws {
        var depth = 0
        var inString = false
        var escaped = false

        for byte in raw {
            if inString {
                if escaped {
                    escaped = false
                } else if byte == UInt8(ascii: "\\") {
                    escaped = true
                } else if byte == UInt8(ascii: "\"") {
                    inString = false
                }
                continue
            }
            switch byte {
            case UInt8(ascii: "\""):
                inString = true
            case UInt8(ascii: "{"), UInt8(ascii: "["):
                depth += 1
                if depth > maxDepth {
                    throw OwoCtlError.jsonDepthExceeded(maxDepth: maxDepth)
                }
            case UInt8(ascii: "}"), UInt8(ascii: "]"):
                if depth > 0 { depth -= 1 }
            default:
                break
            }
        }
    }

    /// Validates a 4-byte `u32 BE` JSON control frame header before allocating payload storage.
    public static func validateFrameLength(
        _ declaredWord: UInt32,
        maxFrameBytes: Int = OwoCtlConstants.maxFrameBytes
    ) throws -> Int {
        let cap = min(maxFrameBytes, OwoCtlConstants.maxFrameBytes)
        let maskedLen = Int(declaredWord & OwoCtlConstants.frameLenMask)
        if maskedLen > cap {
            throw OwoCtlError.frameTooLarge(length: Int(declaredWord), max: cap)
        }
        if (declaredWord & OwoCtlConstants.cborReservedBit) != 0 {
            throw OwoCtlError.invalidFrame("reserved CBOR frame header bit 30 is set")
        }
        if (declaredWord & OwoCtlConstants.inbandFrameBit) != 0 {
            throw OwoCtlError.invalidFrame("unexpected inband binary frame (bit 31 = 1) on JSON control decoder")
        }
        if maskedLen == 0 {
            throw OwoCtlError.invalidFrame("zero-length frame is forbidden")
        }
        return maskedLen
    }

    public static func encodeFrame(
        _ envelope: WireEnvelope,
        maxFrameBytes: Int = OwoCtlConstants.maxFrameBytes
    ) throws -> Data {
        try envelope.validate()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let payload = try encoder.encode(JSONValue.object(envelope.toJSONObject()))
        let cap = min(maxFrameBytes, OwoCtlConstants.maxFrameBytes)
        guard !payload.isEmpty else {
            throw OwoCtlError.invalidFrame("serialized envelope cannot be empty")
        }
        guard payload.count <= cap else {
            throw OwoCtlError.frameTooLarge(length: payload.count, max: cap)
        }
        var lenBE = UInt32(payload.count).bigEndian
        var frame = Data(capacity: OwoCtlConstants.frameHeaderLen + payload.count)
        withUnsafeBytes(of: &lenBE) { frame.append(contentsOf: $0) }
        frame.append(payload)
        return frame
    }

    public static func decodePayload(_ payload: Data) throws -> WireEnvelope {
        guard !payload.isEmpty else {
            throw OwoCtlError.invalidFrame("zero-length payload is forbidden")
        }
        if let last = payload.last, last == UInt8(ascii: "\n") || last == UInt8(ascii: "\r") {
            throw OwoCtlError.invalidFrame("trailing CR/LF is forbidden on wire frames")
        }
        guard String(data: payload, encoding: .utf8) != nil else {
            throw OwoCtlError.invalidUTF8
        }
        try checkJSONDepth(payload, maxDepth: OwoCtlConstants.maxJSONDepth)
        let decoded: JSONValue
        do {
            decoded = try JSONDecoder().decode(JSONValue.self, from: payload)
        } catch {
            throw OwoCtlError.invalidFrame("malformed JSON envelope: \(error)")
        }
        guard case .object(let obj) = decoded else {
            throw OwoCtlError.invalidFrame("envelope must be a JSON object")
        }
        return try WireEnvelope.fromJSONObject(obj)
    }

    public static func decodeFrame(
        _ frameBytes: Data,
        maxFrameBytes: Int = OwoCtlConstants.maxFrameBytes
    ) throws -> WireEnvelope {
        guard frameBytes.count >= OwoCtlConstants.frameHeaderLen else {
            throw OwoCtlError.invalidFrame("frame shorter than 4-byte length prefix")
        }
        let b0 = UInt32(frameBytes[frameBytes.startIndex]) << 24
        let b1 = UInt32(frameBytes[frameBytes.startIndex + 1]) << 16
        let b2 = UInt32(frameBytes[frameBytes.startIndex + 2]) << 8
        let b3 = UInt32(frameBytes[frameBytes.startIndex + 3])
        let word = b0 | b1 | b2 | b3
        let expectedLen = try validateFrameLength(word, maxFrameBytes: maxFrameBytes)
        let payload = frameBytes.dropFirst(OwoCtlConstants.frameHeaderLen)
        guard payload.count == expectedLen else {
            throw OwoCtlError.invalidFrame("declared length \(expectedLen) does not match payload length \(payload.count)")
        }
        return try decodePayload(Data(payload))
    }
}

// MARK: - Protocol DTOs (matching owo-ctl/src/model.rs)

public enum PeerRole: String, Sendable, Equatable, Codable {
    case product
    case client
}

public struct ClientIdentity: Sendable, Equatable, Codable {
    public let serviceId: String?
    public let pid: UInt32
    public let version: String
    public let instanceId: String

    enum CodingKeys: String, CodingKey {
        case serviceId = "service_id"
        case pid
        case version
        case instanceId = "instance_id"
    }

    public init(serviceId: String?, pid: UInt32, version: String, instanceId: String) {
        self.serviceId = serviceId
        self.pid = pid
        self.version = version
        self.instanceId = instanceId
    }
}

public struct HelloParams: Sendable, Equatable, Codable {
    public let protocolName: String
    public let protocolVersion: String
    public let minProtocolVersion: String
    public let maxFrameBytes: UInt32
    public let role: PeerRole
    public let client: ClientIdentity
    public let capabilities: [String]
    public let features: [String]

    enum CodingKeys: String, CodingKey {
        case protocolName = "protocol"
        case protocolVersion = "protocol_version"
        case minProtocolVersion = "min_protocol_version"
        case maxFrameBytes = "max_frame_bytes"
        case role
        case client
        case capabilities
        case features
    }

    public init(
        serviceId: String = OwoCtlConstants.speakServiceID,
        pid: UInt32 = UInt32(ProcessInfo.processInfo.processIdentifier),
        version: String = OwoCtlConstants.speakVersion,
        instanceId: String = UUID().uuidString.lowercased(),
        capabilities: [String] = ["commands", "events", "state", "ui_surface"],
        features: [String] = ["rpc_cancel"]
    ) {
        self.protocolName = OwoCtlConstants.protocolName
        self.protocolVersion = OwoCtlConstants.protocolVersion
        self.minProtocolVersion = OwoCtlConstants.minProtocolVersion
        self.maxFrameBytes = UInt32(OwoCtlConstants.maxFrameBytes)
        self.role = .product
        self.client = ClientIdentity(serviceId: serviceId, pid: pid, version: version, instanceId: instanceId)
        self.capabilities = capabilities
        self.features = features
    }
}

public struct HelloResult: Sendable, Equatable, Codable {
    public let protocolName: String
    public let negotiatedProtocolVersion: String
    public let daemonVersion: String
    public let sessionId: String
    public let maxFrameBytes: UInt32
    public let pingIntervalMs: UInt64
    public let idleTimeoutMs: UInt64
    public let hubEpoch: UInt64?

    enum CodingKeys: String, CodingKey {
        case protocolName = "protocol"
        case negotiatedProtocolVersion = "negotiated_protocol_version"
        case daemonVersion = "daemon_version"
        case sessionId = "session_id"
        case maxFrameBytes = "max_frame_bytes"
        case pingIntervalMs = "ping_interval_ms"
        case idleTimeoutMs = "idle_timeout_ms"
        case hubEpoch = "hub_epoch"
    }
}

public struct CommandSpec: Sendable, Equatable, Codable {
    public let name: String
    public let description: String
    public let inputSchema: [String: JSONValue]
    public let outputSchema: [String: JSONValue]
    public let riskTier: String
    public let requiresApproval: Bool
    public let idempotent: Bool

    enum CodingKeys: String, CodingKey {
        case name
        case description
        case inputSchema = "input_schema"
        case outputSchema = "output_schema"
        case riskTier = "risk_tier"
        case requiresApproval = "requires_approval"
        case idempotent
    }

    public init(
        name: String,
        description: String,
        inputSchema: [String: JSONValue] = ["type": .string("object"), "additionalProperties": .bool(false), "properties": .object([:])],
        outputSchema: [String: JSONValue] = ["type": .string("object"), "properties": .object([:])],
        riskTier: String = "write",
        requiresApproval: Bool = false,
        idempotent: Bool = false
    ) {
        self.name = name
        self.description = description
        self.inputSchema = inputSchema
        self.outputSchema = outputSchema
        self.riskTier = riskTier
        self.requiresApproval = requiresApproval
        self.idempotent = idempotent
    }
}

public struct EventSpec: Sendable, Equatable, Codable {
    public let topic: String
    public let description: String

    public init(topic: String, description: String) {
        self.topic = topic
        self.description = description
    }
}

public struct SurfaceSpec: Sendable, Equatable, Codable {
    public let surface: String
    public let path: String?
    public let title: String
    public let description: String
    public let supportsCapture: Bool
    public let supportsInject: Bool

    enum CodingKeys: String, CodingKey {
        case surface
        case path
        case title
        case description
        case supportsCapture = "supports_capture"
        case supportsInject = "supports_inject"
    }

    public init(
        surface: String,
        path: String? = nil,
        title: String,
        description: String,
        supportsCapture: Bool = true,
        supportsInject: Bool = true
    ) {
        self.surface = surface
        self.path = path
        self.title = title
        self.description = description
        self.supportsCapture = supportsCapture
        self.supportsInject = supportsInject
    }
}

public struct MacroLayerTrigger: Sendable, Equatable, Codable {
    public let serviceId: String
    public let key: String
    public let summaryState: String?

    enum CodingKeys: String, CodingKey {
        case serviceId = "service_id"
        case key
        case summaryState = "summary_state"
    }

    public init(serviceId: String, key: String, summaryState: String? = nil) {
        self.serviceId = serviceId
        self.key = key
        self.summaryState = summaryState
    }
}

public struct MacroLayerSpec: Sendable, Equatable, Codable {
    public let layerId: String
    public let whenState: MacroLayerTrigger
    public let ttlMs: UInt64?

    enum CodingKeys: String, CodingKey {
        case layerId = "layer_id"
        case whenState = "when_state"
        case ttlMs = "ttl_ms"
    }

    public init(layerId: String, whenState: MacroLayerTrigger, ttlMs: UInt64? = nil) {
        self.layerId = layerId
        self.whenState = whenState
        self.ttlMs = ttlMs
    }
}

public struct AbilityManifest: Sendable, Equatable, Codable {
    public let commands: [CommandSpec]
    public let events: [EventSpec]
    public let surfaces: [SurfaceSpec]
    public let macroLayers: [MacroLayerSpec]

    enum CodingKeys: String, CodingKey {
        case commands
        case events
        case surfaces
        case macroLayers = "macro_layers"
    }

    public init(
        commands: [CommandSpec],
        events: [EventSpec],
        surfaces: [SurfaceSpec],
        macroLayers: [MacroLayerSpec]
    ) {
        self.commands = commands
        self.events = events
        self.surfaces = surfaces
        self.macroLayers = macroLayers
    }

    public func validate() throws {
        guard commands.count <= 256 else {
            throw OwoCtlError.invalidParams("abilities.commands exceeds 256")
        }
        for cmd in commands {
            guard OwoCtlValidators.isValidCommandName(cmd.name) else {
                throw OwoCtlError.invalidParams("invalid command name '\(cmd.name)'")
            }
            guard !cmd.description.isEmpty, cmd.description.count <= 512 else {
                throw OwoCtlError.invalidParams("invalid command description for '\(cmd.name)'")
            }
        }
        for ev in events {
            guard OwoCtlValidators.isValidEventTopic(ev.topic) else {
                throw OwoCtlError.invalidParams("invalid event topic '\(ev.topic)'")
            }
        }
        for surf in surfaces {
            guard OwoCtlValidators.isValidSurfaceID(surf.surface) else {
                throw OwoCtlError.invalidParams("invalid surface id '\(surf.surface)'")
            }
        }
        for layer in macroLayers {
            guard OwoCtlValidators.isValidStateKey(layer.layerId),
                  OwoCtlValidators.isValidServiceID(layer.whenState.serviceId),
                  OwoCtlValidators.isValidStateKey(layer.whenState.key)
            else {
                throw OwoCtlError.invalidParams("invalid macro_layer '\(layer.layerId)'")
            }
            if let ttl = layer.ttlMs, !(1...3_600_000).contains(ttl) {
                throw OwoCtlError.invalidParams("invalid macro_layer ttl_ms \(ttl)")
            }
        }
    }
}

public struct RegisterParams: Sendable, Equatable, Codable {
    public let serviceId: String
    public let version: String
    public let pid: UInt32
    public let hostId: String?
    public let capabilities: [String]
    public let abilities: AbilityManifest

    enum CodingKeys: String, CodingKey {
        case serviceId = "service_id"
        case version
        case pid
        case hostId = "host_id"
        case capabilities
        case abilities
    }

    public init(
        serviceId: String = OwoCtlConstants.speakServiceID,
        version: String = OwoCtlConstants.speakVersion,
        pid: UInt32 = UInt32(ProcessInfo.processInfo.processIdentifier),
        hostId: String? = "local",
        capabilities: [String] = ["commands", "events", "state", "ui_surface"],
        abilities: AbilityManifest
    ) {
        self.serviceId = serviceId
        self.version = version
        self.pid = pid
        self.hostId = hostId
        self.capabilities = capabilities
        self.abilities = abilities
    }

    public func validate() throws {
        guard OwoCtlValidators.isValidServiceID(serviceId) else {
            throw OwoCtlError.invalidParams("invalid service_id '\(serviceId)'")
        }
        guard pid >= 1 else {
            throw OwoCtlError.invalidParams("register.pid must be >= 1")
        }
        try abilities.validate()
    }
}

public struct RegisterResult: Sendable, Equatable, Codable {
    public let registered: Bool
    public let serviceId: String
    public let registryRev: UInt64

    enum CodingKeys: String, CodingKey {
        case registered
        case serviceId = "service_id"
        case registryRev = "registry_rev"
    }
}

public struct StatePublishParams: Sendable, Equatable, Codable {
    public let serviceId: String
    public let key: String
    public let summaryState: String?
    public let payload: [String: JSONValue]
    public let hostId: String?

    enum CodingKeys: String, CodingKey {
        case serviceId = "service_id"
        case key
        case summaryState = "summary_state"
        case payload
        case hostId = "host_id"
    }

    public init(
        serviceId: String = OwoCtlConstants.speakServiceID,
        key: String,
        summaryState: String? = nil,
        payload: [String: JSONValue],
        hostId: String? = "local"
    ) {
        self.serviceId = serviceId
        self.key = key
        self.summaryState = summaryState
        self.payload = payload
        self.hostId = hostId
    }

    public func validate() throws {
        guard OwoCtlValidators.isValidServiceID(serviceId) else {
            throw OwoCtlError.invalidParams("invalid service_id '\(serviceId)'")
        }
        guard OwoCtlValidators.isValidStateKey(key) else {
            throw OwoCtlError.invalidParams("invalid state key '\(key)'")
        }
        let encoded = try JSONEncoder().encode(payload)
        if encoded.count > OwoCtlConstants.maxStatePayloadBytes {
            throw OwoCtlError.frameTooLarge(length: encoded.count, max: OwoCtlConstants.maxStatePayloadBytes)
        }
    }
}

public struct ServiceCallParams: Sendable, Equatable, Codable {
    public let serviceId: String
    public let action: String
    public let arguments: [String: JSONValue]
    public let timeoutMs: UInt64?
    public let callStack: [String]?

    enum CodingKeys: String, CodingKey {
        case serviceId = "service_id"
        case action
        case arguments
        case timeoutMs = "timeout_ms"
        case callStack = "call_stack"
    }

    public init(
        serviceId: String,
        action: String,
        arguments: [String: JSONValue] = [:],
        timeoutMs: UInt64? = 2_000,
        callStack: [String]? = nil
    ) {
        self.serviceId = serviceId
        self.action = action
        self.arguments = arguments
        self.timeoutMs = timeoutMs
        self.callStack = callStack
    }
}

// MARK: - Headless Render & Input Parity DTOs (`CHARTER.md` §9)

public struct LayoutRect: Sendable, Equatable, Codable {
    public let id: String
    public let x: Double
    public let y: Double
    public let width: Double
    public let height: Double
    public let kind: String?

    public init(id: String, x: Double, y: Double, width: Double, height: Double, kind: String? = nil) {
        self.id = id
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.kind = kind
    }

    public func contains(x px: Double, y py: Double) -> Bool {
        px >= x && px <= (x + width) && py >= y && py <= (y + height)
    }

    public var centerX: Double { x + width / 2.0 }
    public var centerY: Double { y + height / 2.0 }
}

public struct CaptureRequest: Sendable, Equatable, Codable {
    public let surface: String?
    public let outPath: String?
    public let width: UInt32?
    public let height: UInt32?
    public let scale: Double?
    public let includeLayoutRects: Bool
    public let hostId: String?

    enum CodingKeys: String, CodingKey {
        case surface
        case outPath = "out_path"
        case width
        case height
        case scale
        case includeLayoutRects = "include_layout_rects"
        case includeLayoutAlias = "include_layout"
        case hostId = "host_id"
    }

    public init(
        surface: String? = "speak",
        outPath: String? = nil,
        width: UInt32? = nil,
        height: UInt32? = nil,
        scale: Double? = nil,
        includeLayoutRects: Bool = false,
        hostId: String? = nil
    ) {
        self.surface = surface
        self.outPath = outPath
        self.width = width
        self.height = height
        self.scale = scale
        self.includeLayoutRects = includeLayoutRects
        self.hostId = hostId
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        surface = try c.decodeIfPresent(String.self, forKey: .surface)
        outPath = try c.decodeIfPresent(String.self, forKey: .outPath)
        width = try c.decodeIfPresent(UInt32.self, forKey: .width)
        height = try c.decodeIfPresent(UInt32.self, forKey: .height)
        scale = try c.decodeIfPresent(Double.self, forKey: .scale)
        let primary = try c.decodeIfPresent(Bool.self, forKey: .includeLayoutRects)
        let alias = try c.decodeIfPresent(Bool.self, forKey: .includeLayoutAlias)
        includeLayoutRects = primary ?? alias ?? false
        hostId = try c.decodeIfPresent(String.self, forKey: .hostId)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(surface, forKey: .surface)
        try c.encodeIfPresent(outPath, forKey: .outPath)
        try c.encodeIfPresent(width, forKey: .width)
        try c.encodeIfPresent(height, forKey: .height)
        try c.encodeIfPresent(scale, forKey: .scale)
        if includeLayoutRects {
            try c.encode(includeLayoutRects, forKey: .includeLayoutRects)
        }
        try c.encodeIfPresent(hostId, forKey: .hostId)
    }

    public func validate() throws {
        if let surface, !OwoCtlValidators.isValidSurfaceID(surface) {
            throw OwoCtlError.invalidParams("invalid surface id '\(surface)'")
        }
        if let outPath {
            try OwoCtlValidators.validateSafePath(outPath)
        }
        if let width, !(1...16_384).contains(width) {
            throw OwoCtlError.invalidParams("capture width \(width) outside 1..=16384")
        }
        if let height, !(1...16_384).contains(height) {
            throw OwoCtlError.invalidParams("capture height \(height) outside 1..=16384")
        }
        if let scale, !scale.isFinite || scale <= 0.0 || scale > 8.0 {
            throw OwoCtlError.invalidParams("capture scale \(scale) outside (0.0, 8.0]")
        }
    }
}

public struct CaptureResult: Sendable, Equatable, Codable {
    public let pngPath: String
    public let width: UInt32
    public let height: UInt32
    public let scale: Double
    public let sha256: String
    public let skin: String
    public let displayMode: String
    public let renderMs: UInt64
    public let layoutRects: [LayoutRect]?

    enum CodingKeys: String, CodingKey {
        case pngPath = "png_path"
        case width
        case height
        case scale
        case sha256
        case skin
        case displayMode = "display_mode"
        case renderMs = "render_ms"
        case layoutRects = "layout_rects"
    }

    public init(
        pngPath: String,
        width: UInt32,
        height: UInt32,
        scale: Double,
        sha256: String,
        skin: String,
        displayMode: String,
        renderMs: UInt64,
        layoutRects: [LayoutRect]?
    ) {
        self.pngPath = pngPath
        self.width = width
        self.height = height
        self.scale = scale
        self.sha256 = sha256
        self.skin = skin
        self.displayMode = displayMode
        self.renderMs = renderMs
        self.layoutRects = layoutRects
    }
}

/// In-process UI/audio/clock input event matching `owo-ctl/src/model.rs` `InjectEvent`.
public enum InjectEvent: Sendable, Equatable, Codable {
    case keyDown(key: String, modifiers: [String])
    case keyUp(key: String, modifiers: [String])
    case keyTap(key: String, modifiers: [String], count: UInt8)
    case keyHold(key: String, modifiers: [String], durationMs: UInt64)
    case text(String)
    case pointerClick(x: Double, y: Double, button: String?, count: UInt8, targetId: String?)
    case audioFixture(path: String)
    case hardwareKey(keyId: String, pressed: Bool)
    case advanceMs(UInt64)

    enum CodingKeys: String, CodingKey {
        case kind, key, modifiers, count
        case durationMs = "duration_ms"
        case text, x, y, button
        case targetId = "target_id"
        case path
        case keyId = "key_id"
        case pressed, ms
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try c.decode(String.self, forKey: .kind)
        switch kind {
        case "key_down":
            self = .keyDown(
                key: try c.decode(String.self, forKey: .key),
                modifiers: try c.decodeIfPresent([String].self, forKey: .modifiers) ?? []
            )
        case "key_up":
            self = .keyUp(
                key: try c.decode(String.self, forKey: .key),
                modifiers: try c.decodeIfPresent([String].self, forKey: .modifiers) ?? []
            )
        case "key_tap":
            self = .keyTap(
                key: try c.decode(String.self, forKey: .key),
                modifiers: try c.decodeIfPresent([String].self, forKey: .modifiers) ?? [],
                count: try c.decodeIfPresent(UInt8.self, forKey: .count) ?? 1
            )
        case "key_hold":
            self = .keyHold(
                key: try c.decode(String.self, forKey: .key),
                modifiers: try c.decodeIfPresent([String].self, forKey: .modifiers) ?? [],
                durationMs: try c.decode(UInt64.self, forKey: .durationMs)
            )
        case "text":
            self = .text(try c.decode(String.self, forKey: .text))
        case "pointer_click":
            self = .pointerClick(
                x: try c.decode(Double.self, forKey: .x),
                y: try c.decode(Double.self, forKey: .y),
                button: try c.decodeIfPresent(String.self, forKey: .button),
                count: try c.decodeIfPresent(UInt8.self, forKey: .count) ?? 1,
                targetId: try c.decodeIfPresent(String.self, forKey: .targetId)
            )
        case "audio_fixture":
            self = .audioFixture(path: try c.decode(String.self, forKey: .path))
        case "hardware_key":
            self = .hardwareKey(
                keyId: try c.decode(String.self, forKey: .keyId),
                pressed: try c.decode(Bool.self, forKey: .pressed)
            )
        case "advance_ms":
            self = .advanceMs(try c.decode(UInt64.self, forKey: .ms))
        default:
            throw OwoCtlError.invalidParams("unsupported inject event kind '\(kind)'")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .keyDown(let key, let modifiers):
            try c.encode("key_down", forKey: .kind)
            try c.encode(key, forKey: .key)
            if !modifiers.isEmpty { try c.encode(modifiers, forKey: .modifiers) }
        case .keyUp(let key, let modifiers):
            try c.encode("key_up", forKey: .kind)
            try c.encode(key, forKey: .key)
            if !modifiers.isEmpty { try c.encode(modifiers, forKey: .modifiers) }
        case .keyTap(let key, let modifiers, let count):
            try c.encode("key_tap", forKey: .kind)
            try c.encode(key, forKey: .key)
            if !modifiers.isEmpty { try c.encode(modifiers, forKey: .modifiers) }
            try c.encode(count, forKey: .count)
        case .keyHold(let key, let modifiers, let durationMs):
            try c.encode("key_hold", forKey: .kind)
            try c.encode(key, forKey: .key)
            if !modifiers.isEmpty { try c.encode(modifiers, forKey: .modifiers) }
            try c.encode(durationMs, forKey: .durationMs)
        case .text(let value):
            try c.encode("text", forKey: .kind)
            try c.encode(value, forKey: .text)
        case .pointerClick(let x, let y, let button, let count, let targetId):
            try c.encode("pointer_click", forKey: .kind)
            try c.encode(x, forKey: .x)
            try c.encode(y, forKey: .y)
            try c.encodeIfPresent(button, forKey: .button)
            try c.encode(count, forKey: .count)
            try c.encodeIfPresent(targetId, forKey: .targetId)
        case .audioFixture(let path):
            try c.encode("audio_fixture", forKey: .kind)
            try c.encode(path, forKey: .path)
        case .hardwareKey(let keyId, let pressed):
            try c.encode("hardware_key", forKey: .kind)
            try c.encode(keyId, forKey: .keyId)
            try c.encode(pressed, forKey: .pressed)
        case .advanceMs(let ms):
            try c.encode("advance_ms", forKey: .kind)
            try c.encode(ms, forKey: .ms)
        }
    }

    public func validate() throws {
        switch self {
        case .keyDown(let key, _), .keyUp(let key, _):
            guard !key.isEmpty, key.utf8.count <= 64 else {
                throw OwoCtlError.invalidParams("invalid key '\(key)'")
            }
        case .keyTap(let key, _, let count):
            guard !key.isEmpty, key.utf8.count <= 64, (1...16).contains(count) else {
                throw OwoCtlError.invalidParams("invalid key_tap")
            }
        case .keyHold(let key, _, let durationMs):
            guard !key.isEmpty, key.utf8.count <= 64, (1...60_000).contains(durationMs) else {
                throw OwoCtlError.invalidParams("invalid key_hold")
            }
        case .text(let value):
            guard !value.isEmpty, value.utf8.count <= 4_096, !value.utf8.contains(0) else {
                throw OwoCtlError.invalidParams("invalid inject text")
            }
        case .pointerClick(let x, let y, _, let count, _):
            guard x.isFinite, y.isFinite, (1...16).contains(count) else {
                throw OwoCtlError.invalidParams("invalid pointer_click")
            }
        case .audioFixture(let path):
            try OwoCtlValidators.validateSafePath(path)
        case .hardwareKey(let keyId, _):
            guard OwoCtlValidators.isValidStateKey(keyId) else {
                throw OwoCtlError.invalidParams("invalid hardware key_id '\(keyId)'")
            }
        case .advanceMs(let ms):
            guard (1...3_600_000).contains(ms) else {
                throw OwoCtlError.invalidParams("advance_ms \(ms) outside 1..=3600000")
            }
        }
    }
}

public struct InjectBatchParams: Sendable, Equatable, Codable {
    public let surface: String?
    public let events: [InjectEvent]

    public init(surface: String? = "speak", events: [InjectEvent]) {
        self.surface = surface
        self.events = events
    }

    public func validate() throws {
        if let surface, !OwoCtlValidators.isValidSurfaceID(surface) {
            throw OwoCtlError.invalidParams("invalid surface id '\(surface)'")
        }
        guard (1...256).contains(events.count) else {
            throw OwoCtlError.invalidParams("inject events count must be 1..=256")
        }
        for ev in events {
            try ev.validate()
        }
    }
}

/// Cross-surface `AudioCmd` DTO matching `owo-ctl/src/model.rs`.
public struct AudioSetMuteCommand: Sendable, Equatable, Codable {
    public let op: String
    public let muted: Bool
    public let reason: String?

    public init(muted: Bool, reason: String?) {
        self.op = "set_mute"
        self.muted = muted
        self.reason = reason
    }
}
