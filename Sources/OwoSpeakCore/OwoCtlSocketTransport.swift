import Darwin
import Foundation

/// Verified kernel credentials for an `AF_UNIX` peer (`getpeereid` + `LOCAL_PEERPID` + `LOCAL_PEERTOKEN`).
public struct VerifiedPeer: Sendable, Equatable {
    public let euid: UInt32
    public let egid: UInt32
    public let pid: Int32
    public let pidVersion: Int32
    public let auditToken: [UInt32]

    public init(euid: UInt32, egid: UInt32, pid: Int32, pidVersion: Int32, auditToken: [UInt32]) {
        self.euid = euid
        self.egid = egid
        self.pid = pid
        self.pidVersion = pidVersion
        self.auditToken = auditToken
    }
}

/// Fail-closed Darwin kernel peer authentication aligned with `owo-core-v2/crates/owo-ctl/src/peer.rs`.
public enum PeerVerifier {
    public static let invalidAuditToken: [UInt32] = Array(repeating: UInt32.max, count: 8)
    public static let euidIndex = 1
    public static let egidIndex = 2
    public static let pidIndex = 5
    public static let pidVersionIndex = 7

    // Darwin `sys/un.h` constants.
    private static let solLocal: Int32 = 0
    private static let localPeerPID: Int32 = 0x002
    private static let localPeerToken: Int32 = 0x006

    public static func validateAuditToken(
        _ token: [UInt32],
        expectedEuid: UInt32,
        expectedEgid: UInt32?,
        expectedPid: Int32?
    ) throws {
        guard token.count == 8 else {
            throw OwoCtlError.peerAuthFailed("audit_token_t must contain 8 u32 words")
        }
        if token.allSatisfy({ $0 == 0 }) {
            throw OwoCtlError.peerAuthFailed("rejected all-zero LOCAL_PEERTOKEN audit token")
        }
        if token == invalidAuditToken {
            throw OwoCtlError.peerAuthFailed("rejected INVALID_AUDIT_TOKEN ([u32::MAX; 8])")
        }
        let tokenEuid = token[euidIndex]
        if tokenEuid != expectedEuid {
            throw OwoCtlError.peerUIDMismatch(peerUID: tokenEuid, expectedUID: expectedEuid)
        }
        if let expectedEgid, token[egidIndex] != expectedEgid {
            throw OwoCtlError.peerAuthFailed(
                "LOCAL_PEERTOKEN egid \(token[egidIndex]) != getpeereid egid \(expectedEgid)"
            )
        }
        let tokenPid = token[pidIndex]
        if tokenPid == 0 {
            throw OwoCtlError.peerAuthFailed("LOCAL_PEERTOKEN contains zero pid")
        }
        if let expectedPid, expectedPid <= 0 || tokenPid != UInt32(expectedPid) {
            throw OwoCtlError.peerAuthFailed(
                "LOCAL_PEERTOKEN pid \(tokenPid) != LOCAL_PEERPID \(expectedPid)"
            )
        }
    }

    /// Strict peer verification for `AF_UNIX` streams.
    /// Client callers may pass `allowLaunchdActivation: true` on a pre-verified `0600` user socket.
    public static func verifyPeer(fd: Int32, allowLaunchdActivation: Bool) throws -> VerifiedPeer {
        var peerUID: uid_t = 0
        var peerGID: gid_t = 0
        guard Darwin.getpeereid(fd, &peerUID, &peerGID) == 0 else {
            throw OwoCtlError.peerAuthFailed("getpeereid failed: errno=\(errno)")
        }

        let expectedUID = Darwin.geteuid()

        var peerPID: pid_t = 0
        var pidLen = socklen_t(MemoryLayout<pid_t>.size)
        let pidRc = withUnsafeMutablePointer(to: &peerPID) { ptr in
            Darwin.getsockopt(fd, solLocal, localPeerPID, ptr, &pidLen)
        }
        guard pidRc == 0, Int(pidLen) == MemoryLayout<pid_t>.size, peerPID > 0 else {
            throw OwoCtlError.peerAuthFailed("LOCAL_PEERPID failed: rc=\(pidRc) pid=\(peerPID)")
        }

        var token = [UInt32](repeating: 0, count: 8)
        var tokenLen = socklen_t(MemoryLayout<UInt32>.size * 8)
        let tokenRc = token.withUnsafeMutableBytes { buf in
            Darwin.getsockopt(fd, solLocal, localPeerToken, buf.baseAddress, &tokenLen)
        }
        guard tokenRc == 0, Int(tokenLen) == MemoryLayout<UInt32>.size * 8 else {
            throw OwoCtlError.peerAuthFailed("mandatory LOCAL_PEERTOKEN failed: rc=\(tokenRc) len=\(tokenLen)")
        }

        if peerUID == expectedUID {
            try validateAuditToken(
                token,
                expectedEuid: expectedUID,
                expectedEgid: peerGID,
                expectedPid: peerPID
            )
        } else if allowLaunchdActivation, peerUID == 0 {
            if peerPID == 1 {
                // Cold launchd socket activation (SIP-protected PID 1 holding pre-verified 0600 socket).
                try validateAuditToken(token, expectedEuid: 0, expectedEgid: peerGID, expectedPid: 1)
            } else {
                // Warm launchd handoff to user-UID owod.
                try validateAuditToken(token, expectedEuid: expectedUID, expectedEgid: nil, expectedPid: peerPID)
            }
        } else {
            throw OwoCtlError.peerUIDMismatch(peerUID: peerUID, expectedUID: expectedUID)
        }

        return VerifiedPeer(
            euid: token[euidIndex],
            egid: token[egidIndex],
            pid: peerPID,
            pidVersion: Int32(bitPattern: token[pidVersionIndex]),
            auditToken: token
        )
    }
}

/// Deterministic `owod.sock` path resolution and `0700`/`0600` symlink-safe verification.
public enum SocketPathResolver {
    public static let defaultSocketName = "owod.sock"

    public static func validateSocketPath(_ path: String) throws {
        try OwoCtlValidators.validateSafePath(path)
        let byteLen = path.utf8.count
        guard byteLen <= OwoCtlConstants.maxSunPathBytes else {
            throw OwoCtlError.invalidPath(
                path: path,
                reason: "socket path is \(byteLen) bytes, exceeding \(OwoCtlConstants.maxSunPathBytes)-byte sun_path limit"
            )
        }
    }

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
        darwinTempDir: String? = darwinUserTempDir()
    ) throws -> String {
        if let explicit = environment["OWO_CTL_SOCK"], !explicit.isEmpty {
            try validateSocketPath(explicit)
            return explicit
        }

        let primary: String
        if let runtime = environment["OWO_RUNTIME_DIR"], !runtime.isEmpty {
            primary = (runtime as NSString).appendingPathComponent(defaultSocketName)
        } else {
            let root = resolveOWOHome(environment: environment).path
            primary = (((root as NSString)
                .appendingPathComponent("global") as NSString)
                .appendingPathComponent("run") as NSString)
                .appendingPathComponent(defaultSocketName)
        }

        if primary.utf8.count <= OwoCtlConstants.maxSunPathBytes {
            try validateSocketPath(primary)
            return primary
        }

        if let darwinTempDir, !darwinTempDir.isEmpty {
            let fallback = ((darwinTempDir as NSString)
                .appendingPathComponent("owo") as NSString)
                .appendingPathComponent(defaultSocketName)
            try validateSocketPath(fallback)
            return fallback
        }

        throw OwoCtlError.invalidPath(
            path: primary,
            reason: "cannot resolve socket path within \(OwoCtlConstants.maxSunPathBytes) bytes"
        )
    }

    public static func darwinUserTempDir() -> String? {
        let csDarwinUserTempDir: Int32 = 65537
        let needed = Darwin.confstr(csDarwinUserTempDir, nil, 0)
        guard needed > 1, needed <= 4096 else { return nil }
        var buf = [CChar](repeating: 0, count: needed)
        let written = Darwin.confstr(csDarwinUserTempDir, &buf, needed)
        guard written > 1, written <= needed else { return nil }
        let bytes = buf.prefix(written - 1).map { UInt8(bitPattern: $0) }
        return String(bytes: bytes, encoding: .utf8)
    }

    /// Ensures `dirPath` exists as a user-owned, non-symlink `0700` directory.
    public static func ensureSecureDirectory(_ dirPath: String) throws {
        try OwoCtlValidators.validateSafePath(dirPath)
        var st = Darwin.stat()
        if Darwin.lstat(dirPath, &st) != 0 {
            if errno != ENOENT {
                throw OwoCtlError.ioError(context: "lstat \(dirPath)", code: errno)
            }
            try FileManager.default.createDirectory(
                atPath: dirPath,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
        }

        let fd = Darwin.open(dirPath, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            if errno == ELOOP {
                throw OwoCtlError.symlinkRefused(dirPath)
            }
            throw OwoCtlError.ioError(context: "open dir \(dirPath)", code: errno)
        }
        defer { _ = Darwin.close(fd) }

        guard Darwin.fstat(fd, &st) == 0 else {
            throw OwoCtlError.ioError(context: "fstat \(dirPath)", code: errno)
        }
        let expectedUID = Darwin.geteuid()
        let mode = UInt32(st.st_mode & 0o7777)
        guard st.st_uid == expectedUID else {
            throw OwoCtlError.insecurePermissions(
                path: dirPath,
                mode: mode,
                reason: "directory is not owned by current effective user"
            )
        }
        if (mode & 0o077) != 0 {
            guard Darwin.fchmod(fd, 0o700) == 0 else {
                throw OwoCtlError.ioError(context: "fchmod 0700 \(dirPath)", code: errno)
            }
        }
    }

    /// Verifies parent directory (`0700`, non-symlink, user-owned) and socket file (`0600`, `S_IFSOCK`, non-symlink).
    public static func verifySocketFile(_ socketPath: String) throws {
        try validateSocketPath(socketPath)
        let parent = (socketPath as NSString).deletingLastPathComponent
        if !parent.isEmpty {
            try verifySecureDirectory(parent)
        }

        var st = Darwin.stat()
        guard Darwin.lstat(socketPath, &st) == 0 else {
            throw OwoCtlError.ioError(context: "lstat \(socketPath)", code: errno)
        }
        let fileType = st.st_mode & S_IFMT
        if fileType == S_IFLNK {
            throw OwoCtlError.symlinkRefused(socketPath)
        }
        guard fileType == S_IFSOCK else {
            throw OwoCtlError.invalidPath(path: socketPath, reason: "path is not a Unix domain socket")
        }
        let expectedUID = Darwin.geteuid()
        let mode = UInt32(st.st_mode & 0o7777)
        guard st.st_uid == expectedUID else {
            throw OwoCtlError.insecurePermissions(
                path: socketPath,
                mode: mode,
                reason: "socket is not owned by current effective user"
            )
        }
        guard (mode & 0o077) == 0 else {
            throw OwoCtlError.insecurePermissions(
                path: socketPath,
                mode: mode,
                reason: "socket exposes group or world bits (must be 0600)"
            )
        }
    }

    public static func verifySecureDirectory(_ dirPath: String) throws {
        var st = Darwin.stat()
        guard Darwin.lstat(dirPath, &st) == 0 else {
            throw OwoCtlError.ioError(context: "lstat \(dirPath)", code: errno)
        }
        let fileType = st.st_mode & S_IFMT
        if fileType == S_IFLNK {
            throw OwoCtlError.symlinkRefused(dirPath)
        }
        guard fileType == S_IFDIR else {
            throw OwoCtlError.invalidPath(path: dirPath, reason: "path is not a directory")
        }
        let expectedUID = Darwin.geteuid()
        let mode = UInt32(st.st_mode & 0o7777)
        guard st.st_uid == expectedUID else {
            throw OwoCtlError.insecurePermissions(
                path: dirPath,
                mode: mode,
                reason: "directory is not owned by current effective user"
            )
        }
        guard (mode & 0o077) == 0 else {
            throw OwoCtlError.insecurePermissions(
                path: dirPath,
                mode: mode,
                reason: "directory exposes group or world bits (must be 0700)"
            )
        }
    }
}

/// Injectable transport boundary for `owod.sock` RPCs.
public protocol OwoCtlTransport: Sendable {
    func sendRequest(method: String, params: [String: JSONValue]) throws -> [String: JSONValue]
    func sendNotification(method: String, params: [String: JSONValue]) throws
}

/// Low-level `AF_UNIX` framed I/O helpers shared by client and test server.
public enum UnixSocketFraming {
    public static func setNoSigPipe(fd: Int32) throws {
        var on: Int32 = 1
        let rc = Darwin.setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
        guard rc == 0 else {
            throw OwoCtlError.ioError(context: "setsockopt(SO_NOSIGPIPE)", code: errno)
        }
    }

    public static func setTimeouts(fd: Int32, timeoutMs: Int) throws {
        var tv = timeval(tv_sec: timeoutMs / 1000, tv_usec: Int32((timeoutMs % 1000) * 1000))
        let len = socklen_t(MemoryLayout<timeval>.size)
        guard Darwin.setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, len) == 0,
              Darwin.setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, len) == 0
        else {
            throw OwoCtlError.ioError(context: "setsockopt(SO_RCVTIMEO/SO_SNDTIMEO)", code: errno)
        }
    }

    public static func writeAll(fd: Int32, data: Data) throws {
        try data.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            var offset = 0
            while offset < rawBuf.count {
                let written = Darwin.write(fd, base.advanced(by: offset), rawBuf.count - offset)
                if written < 0 {
                    if errno == EINTR { continue }
                    throw OwoCtlError.ioError(context: "write", code: errno)
                }
                if written == 0 {
                    throw OwoCtlError.ioError(context: "write EOF", code: EPIPE)
                }
                offset += written
            }
        }
    }

    public static func readExact(fd: Int32, count: Int) throws -> Data {
        var data = Data(count: count)
        try data.withUnsafeMutableBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            var offset = 0
            while offset < count {
                let n = Darwin.read(fd, base.advanced(by: offset), count - offset)
                if n < 0 {
                    if errno == EINTR { continue }
                    throw OwoCtlError.ioError(context: "read", code: errno)
                }
                if n == 0 {
                    throw OwoCtlError.ioError(context: "read EOF", code: ECONNRESET)
                }
                offset += n
            }
        }
        return data
    }

    public static func writeEnvelope(fd: Int32, envelope: WireEnvelope) throws {
        let frame = try OwoCtlCodec.encodeFrame(envelope)
        try writeAll(fd: fd, data: frame)
    }

    public static func readEnvelope(fd: Int32, maxFrameBytes: Int = OwoCtlConstants.maxFrameBytes) throws -> WireEnvelope {
        let header = try readExact(fd: fd, count: OwoCtlConstants.frameHeaderLen)
        let word = (UInt32(header[0]) << 24)
            | (UInt32(header[1]) << 16)
            | (UInt32(header[2]) << 8)
            | UInt32(header[3])
        let payloadLen = try OwoCtlCodec.validateFrameLength(word, maxFrameBytes: maxFrameBytes)
        let payload = try readExact(fd: fd, count: payloadLen)
        return try OwoCtlCodec.decodePayload(payload)
    }

    public static func makeUnixSockAddr(_ path: String) throws -> (sockaddr_un, socklen_t) {
        try SocketPathResolver.validateSocketPath(path)
        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let pathBytes = Array(path.utf8)
        let maxLen = MemoryLayout.size(ofValue: addr.sun_path) - 1
        guard pathBytes.count <= maxLen else {
            throw OwoCtlError.invalidPath(path: path, reason: "sun_path overflow")
        }
        withUnsafeMutableBytes(of: &addr.sun_path) { buf in
            for (idx, b) in pathBytes.enumerated() {
                buf[idx] = b
            }
            buf[pathBytes.count] = 0
        }
        let len = socklen_t(MemoryLayout<sa_family_t>.size + MemoryLayout<UInt8>.size + pathBytes.count + 1)
        addr.sun_len = UInt8(len)
        return (addr, len)
    }
}

/// Real `0600` `AF_UNIX` client connected to `owod.sock` with mandatory `LOCAL_PEERTOKEN` verification.
public final class UnixSocketOwoCtlTransport: OwoCtlTransport, @unchecked Sendable {
    private let lock = NSLock()
    private var fd: Int32
    private var nextRequestID: UInt64 = 1
    public let peer: VerifiedPeer
    public let socketPath: String

    public init(socketPath: String, timeoutMs: Int = 2_000) throws {
        try SocketPathResolver.verifySocketFile(socketPath)
        let rawFD = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard rawFD >= 0 else {
            throw OwoCtlError.ioError(context: "socket(AF_UNIX)", code: errno)
        }
        do {
            try UnixSocketFraming.setNoSigPipe(fd: rawFD)
            try UnixSocketFraming.setTimeouts(fd: rawFD, timeoutMs: timeoutMs)
            var (addr, addrLen) = try UnixSocketFraming.makeUnixSockAddr(socketPath)
            let connectRc = withUnsafePointer(to: &addr) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                    Darwin.connect(rawFD, sockPtr, addrLen)
                }
            }
            guard connectRc == 0 else {
                throw OwoCtlError.ioError(context: "connect \(socketPath)", code: errno)
            }
            self.peer = try PeerVerifier.verifyPeer(fd: rawFD, allowLaunchdActivation: true)
            self.fd = rawFD
            self.socketPath = socketPath
        } catch {
            _ = Darwin.close(rawFD)
            throw error
        }
    }

    deinit {
        close()
    }

    public func close() {
        lock.lock()
        defer { lock.unlock() }
        if fd >= 0 {
            _ = Darwin.close(fd)
            fd = -1
        }
    }

    public func sendRequest(method: String, params: [String: JSONValue]) throws -> [String: JSONValue] {
        lock.lock()
        defer { lock.unlock() }
        guard fd >= 0 else {
            throw OwoCtlError.ioError(context: "sendRequest on closed socket", code: EBADF)
        }
        let reqID = nextRequestID
        nextRequestID += 1
        try UnixSocketFraming.writeEnvelope(fd: fd, envelope: .req(id: reqID, method: method, params: params))
        let reply = try UnixSocketFraming.readEnvelope(fd: fd)
        switch reply {
        case .resOk(let id, let result):
            guard id == reqID else {
                throw OwoCtlError.invalidFrame("mismatched response id \(id), expected \(reqID)")
            }
            return result
        case .resErr(let id, let error):
            guard id == reqID else {
                throw OwoCtlError.invalidFrame("mismatched error response id \(id), expected \(reqID)")
            }
            throw OwoCtlError.remoteError(code: error.code, message: error.message)
        default:
            throw OwoCtlError.invalidFrame("unexpected envelope while awaiting response to '\(method)'")
        }
    }

    public func sendNotification(method: String, params: [String: JSONValue]) throws {
        lock.lock()
        defer { lock.unlock() }
        guard fd >= 0 else {
            throw OwoCtlError.ioError(context: "sendNotification on closed socket", code: EBADF)
        }
        try UnixSocketFraming.writeEnvelope(
            fd: fd,
            envelope: .notify(method: method, seq: nil, tsMs: nil, params: params)
        )
    }

    public func handshakeHello(_ params: HelloParams = HelloParams()) throws -> HelloResult {
        let obj = try JSONValue.fromEncodable(params)
        let result = try sendRequest(method: "hello", params: obj)
        return try JSONValue.object(result).decode(HelloResult.self)
    }

    public func registerService(_ params: RegisterParams) throws -> RegisterResult {
        try params.validate()
        let obj = try JSONValue.fromEncodable(params)
        let result = try sendRequest(method: "register", params: obj)
        return try JSONValue.object(result).decode(RegisterResult.self)
    }

    public func publishState(_ params: StatePublishParams) throws {
        try params.validate()
        let obj = try JSONValue.fromEncodable(params)
        _ = try sendRequest(method: "state.publish", params: obj)
    }

    public func callService(_ params: ServiceCallParams) throws -> [String: JSONValue] {
        let obj = try JSONValue.fromEncodable(params)
        return try sendRequest(method: "service.call", params: obj)
    }

    public func readEnvelope() throws -> WireEnvelope {
        lock.lock()
        defer { lock.unlock() }
        guard fd >= 0 else {
            throw OwoCtlError.ioError(context: "readEnvelope on closed socket", code: EBADF)
        }
        return try UnixSocketFraming.readEnvelope(fd: fd)
    }

    public func writeEnvelope(_ envelope: WireEnvelope) throws {
        lock.lock()
        defer { lock.unlock() }
        guard fd >= 0 else {
            throw OwoCtlError.ioError(context: "writeEnvelope on closed socket", code: EBADF)
        }
        try UnixSocketFraming.writeEnvelope(fd: fd, envelope: envelope)
    }
}

/// Hardened `0700`/`0600` `AF_UNIX` server listener verifying `LOCAL_PEERTOKEN` on every accepted peer.
/// Used by integration tests and local `owod` peer round-trip verification.
public final class UnixSocketOwoCtlServer: @unchecked Sendable {
    private let lock = NSLock()
    private var listenerFD: Int32
    public let socketPath: String

    public init(socketPath: String) throws {
        try SocketPathResolver.validateSocketPath(socketPath)
        let parent = (socketPath as NSString).deletingLastPathComponent
        if !parent.isEmpty {
            try SocketPathResolver.ensureSecureDirectory(parent)
        }
        var existing = Darwin.stat()
        if Darwin.lstat(socketPath, &existing) == 0 {
            if (existing.st_mode & S_IFMT) == S_IFLNK {
                throw OwoCtlError.symlinkRefused(socketPath)
            }
            _ = Darwin.unlink(socketPath)
        }

        let rawFD = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard rawFD >= 0 else {
            throw OwoCtlError.ioError(context: "socket(AF_UNIX)", code: errno)
        }
        do {
            var (addr, addrLen) = try UnixSocketFraming.makeUnixSockAddr(socketPath)
            let prevMask = Darwin.umask(0o077)
            let bindRc = withUnsafePointer(to: &addr) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                    Darwin.bind(rawFD, sockPtr, addrLen)
                }
            }
            _ = Darwin.umask(prevMask)
            guard bindRc == 0 else {
                throw OwoCtlError.ioError(context: "bind \(socketPath)", code: errno)
            }
            guard Darwin.chmod(socketPath, 0o600) == 0 else {
                throw OwoCtlError.ioError(context: "chmod 0600 \(socketPath)", code: errno)
            }
            guard Darwin.listen(rawFD, 8) == 0 else {
                throw OwoCtlError.ioError(context: "listen \(socketPath)", code: errno)
            }
            try SocketPathResolver.verifySocketFile(socketPath)
            self.listenerFD = rawFD
            self.socketPath = socketPath
        } catch {
            _ = Darwin.close(rawFD)
            throw error
        }
    }

    deinit {
        close()
    }

    public func acceptVerified(timeoutMs: Int = 2_000) throws -> (fd: Int32, peer: VerifiedPeer) {
        let listenFD: Int32 = lock.withLock { listenerFD }
        guard listenFD >= 0 else {
            throw OwoCtlError.ioError(context: "accept on closed listener", code: EBADF)
        }
        let clientFD = Darwin.accept(listenFD, nil, nil)
        guard clientFD >= 0 else {
            throw OwoCtlError.ioError(context: "accept \(socketPath)", code: errno)
        }
        do {
            try UnixSocketFraming.setNoSigPipe(fd: clientFD)
            try UnixSocketFraming.setTimeouts(fd: clientFD, timeoutMs: timeoutMs)
            // Server-side peer verification NEVER permits UID 0 / launchd bypass.
            let peer = try PeerVerifier.verifyPeer(fd: clientFD, allowLaunchdActivation: false)
            return (clientFD, peer)
        } catch {
            _ = Darwin.close(clientFD)
            throw error
        }
    }

    public func close() {
        lock.lock()
        defer { lock.unlock() }
        if listenerFD >= 0 {
            _ = Darwin.close(listenerFD)
            listenerFD = -1
            _ = Darwin.unlink(socketPath)
        }
    }
}
