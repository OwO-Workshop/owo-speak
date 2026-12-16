import Darwin
import Foundation
import OwoCtlSwift

/// Speak-specific path and `0700` directory helpers delegating `owod.sock` checks to `OwoCtlSwift`.
public enum SpeakPathPolicy {
    public static func resolveOWOHome(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        if let explicit = environment["OWO_HOME"], !explicit.isEmpty {
            return URL(fileURLWithPath: explicit, isDirectory: true)
        }
        if let home = environment["HOME"], !home.isEmpty {
            return URL(fileURLWithPath: home, isDirectory: true).appendingPathComponent(".owo", isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".owo", isDirectory: true)
    }

    public static func resolveSocketPath(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        darwinTempDir: String? = OwoCtlSwift.darwinUserTempDir()
    ) throws -> String {
        try OwoCtlSwift.resolveSocketPath(
            envCtlSock: environment["OWO_CTL_SOCK"],
            envRuntimeDir: environment["OWO_RUNTIME_DIR"],
            envOwoHome: environment["OWO_HOME"],
            homeDir: environment["HOME"],
            darwinTempDir: darwinTempDir
        )
    }

    public static func verifySocketFile(_ socketPath: String) throws {
        try refuseSymlinksOnAncestors(socketPath)
        try OwoCtlSwift.verifySocketFile(socketPath)
    }

    /// Refuses user/project symlinks on `path` and all existing ancestors (permitting standard macOS `/tmp` and `/var` root links).
    public static func refuseSymlinksOnAncestors(_ path: String) throws {
        var current = path
        var visited = Set<String>()
        while !current.isEmpty && current != "/" && !visited.contains(current) {
            visited.insert(current)
            var st = Darwin.stat()
            if Darwin.lstat(current, &st) == 0, (st.st_mode & S_IFMT) == S_IFLNK {
                if current != "/tmp" && current != "/var" {
                    throw OwoCtlError.symlinkRefused(current)
                }
            }
            let parent = (current as NSString).deletingLastPathComponent
            if parent == current { break }
            current = parent
        }
    }

    /// Ensures `dirPath` exists as a user-owned, non-symlink `0700` directory via `OwoCtlSwift.ensureSocketDir`.
    public static func ensureSecureDirectory(_ dirPath: String) throws {
        try OwoCtlValidators.validateSafePath(dirPath)
        try refuseSymlinksOnAncestors(dirPath)
        try OwoCtlSwift.ensureSocketDir(dirPath)
    }

    public static func verifySecureDirectory(_ dirPath: String) throws {
        try refuseSymlinksOnAncestors(dirPath)
        try OwoCtlSwift.verifySocketDir(dirPath)
    }

    /// Writes all bytes to an open POSIX file descriptor (handling `EINTR` / short writes).
    public static func writeAllFD(_ fd: Int32, data: Data) throws {
        try data.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            var offset = 0
            while offset < rawBuf.count {
                let written = Darwin.write(fd, base.advanced(by: offset), rawBuf.count - offset)
                if written < 0 {
                    let code = errno
                    if code == EINTR { continue }
                    throw OwoCtlError.ioError(context: "write", code: code, message: String(cString: Darwin.strerror(code)))
                }
                if written == 0 {
                    throw OwoCtlError.ioError(context: "write EOF", code: EPIPE, message: "zero-byte write")
                }
                offset += written
            }
        }
    }
}

/// Injectable RPC seam for `owod.sock` control calls (`service.call`, `state.publish`, `config.get`).
public protocol OwoSpeakRPCTransport: Sendable {
    func sendRequest(method: String, params: [String: JSONValue]) throws -> [String: JSONValue]
}

public extension OwoSpeakRPCTransport {
    /// Fetches raw `config.get` response map so callers can distinguish explicit `owod` keys from defaults.
    func fetchRawConfig(file: String? = "config") throws -> [String: JSONValue] {
        var params: [String: JSONValue] = [:]
        if let file, !file.isEmpty {
            try OwoCtlValidators.validatePrintableField(file, field: "config.file", maxLen: 64)
            params["file"] = .string(file)
        }
        return try sendRequest(method: "config.get", params: params)
    }

    /// Fetches runtime product config from `owod` via `config.get`.
    func fetchConfig(file: String? = "config") throws -> SpeakRuntimeConfig {
        let result = try fetchRawConfig(file: file)
        return SpeakRuntimeConfig.parse(fromConfigResult: result)
    }

    /// Writes `speak.*` config entries to `owod` via `config.set` (must be called on a registered `role=product` session).
    @discardableResult
    func setConfigEntries(_ entries: [SpeakConfigEntry]) throws -> [String: JSONValue] {
        guard !entries.isEmpty else {
            throw OwoCtlError.invalidParams("config.set requires at least one speak.* entry")
        }
        for entry in entries {
            guard entry.key.hasPrefix("speak.") else {
                throw OwoCtlError.invalidParams("role=product may only write speak.* keys (refused '\(entry.key)')")
            }
        }
        let wireEntries: [JSONValue] = entries.map {
            .object(["key": .string($0.key), "value": $0.value])
        }
        return try sendRequest(method: "config.set", params: ["entries": .array(wireEntries)])
    }

    /// Publishes a `StateTable` entry via `state.publish`.
    func publishState(_ params: StatePublishParams) throws {
        try params.validate()
        try OwoCtlValidators.validateOptionalConcreteHostID(params.hostId)
        _ = try sendRequest(method: "state.publish", params: try JSONValue.fromEncodable(params))
    }
}

/// Thread-safe Speak adapter wrapping shared `OwoCtlSwift.OwoCtlClient<Transport>`.
///
/// Delegates `hello` handshake (including cold `launchd` `pid == 1` post-handshake `LOCAL_PEERTOKEN`
/// re-verification, `protocol_version`, `max_frame_bytes`, and `features[]` validation), `service.register`,
/// `events.subscribe`, `service.call`, and `WireCodec` framing directly to `OwoCtlSwift`.
public final class OwoSpeakCtlSession<Transport: OwoCtlTransport>: OwoSpeakRPCTransport, @unchecked Sendable {
    private let ioLock = NSLock()
    private let client: OwoCtlClient<Transport>
    private let rawTransport: Transport
    private var bufferedFrames: [WireFrame] = []

    public init(
        transport: Transport,
        peer: VerifiedPeer,
        authPolicy: PeerAuthPolicy = .clientDefault,
        reverifyPeer: OwoCtlClient<Transport>.PeerReverifyHandler? = nil
    ) {
        self.rawTransport = transport
        self.client = OwoCtlClient(
            transport: transport,
            peer: peer,
            authPolicy: authPolicy,
            reverifyPeer: reverifyPeer
        )
    }

    public init(client: OwoCtlClient<Transport>, transport: Transport) {
        self.client = client
        self.rawTransport = transport
    }

    public var peer: VerifiedPeer {
        ioLock.withLock { client.peer }
    }

    public var isHandshaken: Bool {
        ioLock.withLock { client.isHandshaken }
    }

    public var maxFrameBytes: Int {
        ioLock.withLock { client.maxFrameBytes }
    }

    public var negotiatedFeatures: [String] {
        ioLock.withLock { client.negotiatedFeatures }
    }

    public func handshake(_ params: HelloParams = .speakDefault()) throws -> HelloResult {
        try ioLock.withLock {
            try client.handshake(params)
        }
    }

    public func register(_ params: RegisterParams) throws -> RegisterResult {
        try ioLock.withLock {
            try client.register(params)
        }
    }

    @discardableResult
    public func subscribeEvents(_ params: EventSubscribeParams) throws -> EventSubscribeResult {
        try ioLock.withLock {
            try client.subscribeEvents(params)
        }
    }

    public func callService(_ params: ServiceCallParams) throws -> [String: JSONValue] {
        try ioLock.withLock {
            try client.callService(params)
        }
    }

    public func sendRequest(method: String, params: [String: JSONValue]) throws -> [String: JSONValue] {
        try ioLock.withLock {
            let reqId = client.allocateRequestId()
            try client.sendEnvelope(.req(id: reqId, method: method, params: params))
            // Drain any previously buffered frames from OwoCtlClient into our FIFO before reading.
            let pre = client.drainPendingIncoming()
            if !pre.isEmpty {
                bufferedFrames.append(contentsOf: pre)
            }
            var skipped = 0
            while skipped < 64 {
                let incoming = try client.nextWireFrame()
                switch incoming {
                case .control(.resOk(let id, let result)) where id == reqId:
                    return result
                case .control(.resErr(let id, let errorObj)) where id == reqId:
                    throw OwoCtlError.remoteError(errorObj)
                case .control(.ping(let tsMs)):
                    try client.sendEnvelope(.pong(tsMs: tsMs))
                    skipped += 1
                case .control(.pong):
                    skipped += 1
                case .control(.notify), .control(.req), .inband:
                    bufferedFrames.append(incoming)
                    skipped += 1
                case .control(.resOk(let id, _)), .control(.resErr(let id, _)):
                    throw OwoCtlError.invalidFrame("mismatched response id \(id) (expected \(reqId))")
                }
            }
            throw OwoCtlError.invalidFrame("exceeded interleaved frame limit awaiting '\(method)'")
        }
    }

    public func sendEnvelope(_ envelope: WireEnvelope) throws {
        try ioLock.withLock {
            try client.sendEnvelope(envelope)
        }
    }

    public var hasBufferedIncoming: Bool {
        ioLock.withLock { !bufferedFrames.isEmpty || client.hasBufferedIncoming }
    }

    /// Polls for readability without blocking other threads when `pollIntervalMs > 0` by checking
    /// buffered frames first and polling the underlying transport safely.
    public func waitForNextFrame(timeoutMs: Int32) throws -> WireFrame? {
        if let queued = ioLock.withLock({ () -> WireFrame? in
            if !bufferedFrames.isEmpty {
                return bufferedFrames.removeFirst()
            }
            let clientPending = client.drainPendingIncoming()
            if !clientPending.isEmpty {
                bufferedFrames.append(contentsOf: clientPending)
                return bufferedFrames.removeFirst()
            }
            return nil
        }) {
            return queued
        }

        // Wait for socket readability outside ioLock so concurrent state.publish/outbound RPCs never stall.
        let readable = try rawTransport.pollReadable(timeoutMs: timeoutMs)
        if !readable {
            return nil
        }

        return try ioLock.withLock {
            if !bufferedFrames.isEmpty {
                return bufferedFrames.removeFirst()
            }
            let clientPending = client.drainPendingIncoming()
            if !clientPending.isEmpty {
                bufferedFrames.append(contentsOf: clientPending)
                return bufferedFrames.removeFirst()
            }
            // Re-poll with 0 ms under ioLock in case a concurrent sendRequest already consumed the bytes.
            guard try rawTransport.pollReadable(timeoutMs: 0) else {
                return nil
            }
            return try client.nextWireFrame()
        }
    }

    public func close() {
        ioLock.withLock {
            client.close()
        }
    }
}

public extension OwoSpeakCtlSession where Transport == UnixSocketStream {
    /// Connects to a verified `0600` `AF_UNIX` `owod.sock` via `OwoCtlSwift` with automatic
    /// post-handshake `LOCAL_PEERTOKEN` re-verification on cold `launchd` (`pid == 1`) activation.
    static func connect(
        path: String? = nil,
        timeoutMs: UInt64 = HANDSHAKE_TIMEOUT_MS,
        policy: PeerAuthPolicy = .clientDefault
    ) throws -> OwoSpeakCtlSession<UnixSocketStream> {
        let resolvedPath = try path ?? SpeakPathPolicy.resolveSocketPath()
        try SpeakPathPolicy.refuseSymlinksOnAncestors(resolvedPath)
        let stream = try UnixSocketStream.connect(path: resolvedPath, timeoutMs: timeoutMs, policy: policy)
        let client = OwoCtlClient(
            transport: stream,
            peer: stream.peer,
            authPolicy: policy,
            reverifyPeer: { transport, authPolicy in
                try transport.reverifyPeer(policy: authPolicy)
            }
        )
        return OwoSpeakCtlSession(client: client, transport: stream)
    }

    /// Sends one verified FD with its 4-byte BE `stream_id` tag via Darwin `SCM_RIGHTS`.
    func sendStreamFD(streamID: UInt32, fd: Int32) throws {
        try ioLock.withLock {
            guard rawTransport.fd >= 0 else {
                throw OwoCtlError.ioError(context: "sendStreamFD", code: EBADF, message: "socket is closed")
            }
            try StreamFDTransfer.send(sockFD: rawTransport.fd, streamID: streamID, fd: fd)
        }
    }

    /// Receives one verified FD with its 4-byte BE `stream_id` tag via Darwin `SCM_RIGHTS`.
    func recvStreamFD(expectedKind: SpeakStreamFdKind = .shm) throws -> (streamID: UInt32, fd: OwnedFileDescriptor) {
        try ioLock.withLock {
            guard rawTransport.fd >= 0 else {
                throw OwoCtlError.ioError(context: "recvStreamFD", code: EBADF, message: "socket is closed")
            }
            return try StreamFDTransfer.recv(sockFD: rawTransport.fd, expectedKind: expectedKind)
        }
    }
}
