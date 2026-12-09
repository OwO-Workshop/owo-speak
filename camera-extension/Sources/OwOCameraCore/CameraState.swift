import CoreFoundation
import Darwin
import Foundation

/// Constants shared across OwO Speak Camera IPC, identity, and self-exclusion checks.
public enum CameraConstants {
    public static let extensionBundleIdentifier = "dev.constdecimalserrno.owo-speak.camera-extension"
    public static let virtualCameraName = "OwO Speak Camera"
    public static let darwinNotificationName = "dev.constdecimalserrno.owo-speak.camera-state-changed"
    public static let appGroupIdentifier = "group.dev.constdecimalserrno.owo-speak"
    public static let stateFileName = "camera-state.json"
}

/// Recording disclosure overlay state ordered by strict fail-closed precedence (`recording > dictating > off`).
public enum DisclosureState: String, Codable, Sendable, Equatable, Comparable {
    case off
    case dictating
    case recording

    private var precedenceRank: Int {
        switch self {
        case .off: 0
        case .dictating: 1
        case .recording: 2
        }
    }

    public static func < (lhs: DisclosureState, rhs: DisclosureState) -> Bool {
        lhs.precedenceRank < rhs.precedenceRank
    }

    public static func resolvePrecedence(_ states: [DisclosureState]) -> DisclosureState {
        states.max() ?? .off
    }

    public var badgeTitle: String? {
        switch self {
        case .off: nil
        case .dictating: "Dictating"
        case .recording: "Recording"
        }
    }
}

/// Versioned status-only IPC payload written atomically by OwO Speak.
public struct CameraStatePayload: Codable, Sendable, Equatable {
    public static let supportedSchemaVersion = 1

    public let schemaVersion: Int
    public let state: DisclosureState
    public let updatedUnixMs: Int64
    public let ttlMs: Int64
    public let pid: Int32
    public let upstreamCameraId: String?

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case state
        case updatedUnixMs = "updated_unix_ms"
        case ttlMs = "ttl_ms"
        case pid
        case upstreamCameraId = "upstream_camera_id"
    }

    public init(
        schemaVersion: Int = Self.supportedSchemaVersion,
        state: DisclosureState,
        updatedUnixMs: Int64,
        ttlMs: Int64,
        pid: Int32,
        upstreamCameraId: String?
    ) {
        self.schemaVersion = schemaVersion
        self.state = state
        self.updatedUnixMs = updatedUnixMs
        self.ttlMs = ttlMs
        self.pid = pid
        self.upstreamCameraId = upstreamCameraId
    }
}

/// Errors returned when decoding or validating camera disclosure state payloads.
public enum CameraStateError: Error, Equatable, Sendable {
    case unsupportedSchemaVersion(Int)
    case negativeTTL(Int64)
    case invalidJSON(String)
}

public typealias ProcessLivenessCheck = @Sendable (Int32) -> Bool

/// Decodes and evaluates status-only camera disclosure payloads with fail-closed TTL semantics.
public enum CameraStateEvaluator {
    public static func isProcessAlive(pid: Int32) -> Bool {
        guard pid > 0 else { return false }
        if Darwin.kill(pid, 0) == 0 {
            return true
        }
        return errno == EPERM
    }

    public static func decode(data: Data) throws -> CameraStatePayload {
        let payload: CameraStatePayload
        do {
            payload = try JSONDecoder().decode(CameraStatePayload.self, from: data)
        } catch {
            throw CameraStateError.invalidJSON(String(describing: error))
        }
        guard payload.schemaVersion == CameraStatePayload.supportedSchemaVersion else {
            throw CameraStateError.unsupportedSchemaVersion(payload.schemaVersion)
        }
        guard payload.ttlMs >= 0 else {
            throw CameraStateError.negativeTTL(payload.ttlMs)
        }
        return payload
    }

    public static func evaluate(
        payload: CameraStatePayload,
        nowUnixMs: Int64,
        isProcessAlive: ProcessLivenessCheck = CameraStateEvaluator.isProcessAlive
    ) -> DisclosureState {
        guard payload.state != .off else { return .off }
        if nowUnixMs <= payload.updatedUnixMs {
            return payload.state
        }
        let elapsedMs = nowUnixMs - payload.updatedUnixMs
        if elapsedMs <= payload.ttlMs {
            return payload.state
        }
        return isProcessAlive(payload.pid) ? payload.state : .off
    }

    public static func defaultStateFileURLs(
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser,
        appGroupContainer: URL? = FileManager.default.containerURL(
            forSecurityApplicationGroupIdentifier: CameraConstants.appGroupIdentifier
        )
    ) -> [URL] {
        var urls: [URL] = [
            homeDirectory
                .appendingPathComponent("Library", isDirectory: true)
                .appendingPathComponent("Application Support", isDirectory: true)
                .appendingPathComponent("owo", isDirectory: true)
                .appendingPathComponent("speak", isDirectory: true)
                .appendingPathComponent(CameraConstants.stateFileName, isDirectory: false),
        ]
        if let container = appGroupContainer {
            urls.append(
                container
                    .appendingPathComponent("Library", isDirectory: true)
                    .appendingPathComponent("Application Support", isDirectory: true)
                    .appendingPathComponent("owo", isDirectory: true)
                    .appendingPathComponent("speak", isDirectory: true)
                    .appendingPathComponent(CameraConstants.stateFileName, isDirectory: false)
            )
            urls.append(
                container.appendingPathComponent(CameraConstants.stateFileName, isDirectory: false)
            )
        }
        return urls
    }

    public static func loadState(
        from urls: [URL] = defaultStateFileURLs(),
        nowUnixMs: Int64 = Int64(Date().timeIntervalSince1970 * 1000),
        isProcessAlive: ProcessLivenessCheck = CameraStateEvaluator.isProcessAlive
    ) -> (state: DisclosureState, upstreamCameraId: String?) {
        for url in urls {
            guard let data = try? Data(contentsOf: url) else { continue }
            guard let payload = try? decode(data: data) else { continue }
            let evaluated = evaluate(
                payload: payload,
                nowUnixMs: nowUnixMs,
                isProcessAlive: isProcessAlive
            )
            return (evaluated, payload.upstreamCameraId)
        }
        return (.off, nil)
    }
}

/// Subscribes to the Darwin notification posted whenever camera-state.json changes.
public final class DarwinStateObserver: @unchecked Sendable {
    private let callback: @Sendable () -> Void
    private let notificationName: CFNotificationName
    private var isObserving = false

    public init(
        notificationName: String = CameraConstants.darwinNotificationName,
        onChange: @escaping @Sendable () -> Void
    ) {
        self.notificationName = CFNotificationName(notificationName as CFString)
        self.callback = onChange
        start()
    }

    deinit {
        stop()
    }

    public func start() {
        guard !isObserving else { return }
        isObserving = true
        let observer = Unmanaged.passUnretained(self).toOpaque()
        CFNotificationCenterAddObserver(
            CFNotificationCenterGetDarwinNotifyCenter(),
            observer,
            { _, observerPointer, _, _, _ in
                guard let observerPointer else { return }
                let instance = Unmanaged<DarwinStateObserver>.fromOpaque(observerPointer).takeUnretainedValue()
                instance.callback()
            },
            notificationName.rawValue,
            nil,
            .deliverImmediately
        )
    }

    public func stop() {
        guard isObserving else { return }
        isObserving = false
        let observer = Unmanaged.passUnretained(self).toOpaque()
        CFNotificationCenterRemoveObserver(
            CFNotificationCenterGetDarwinNotifyCenter(),
            observer,
            notificationName,
            nil
        )
    }
}
