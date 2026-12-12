import Darwin
import Foundation

/// Typed error codes emitted by `OwO Speak` state transitions and RPC handlers.
public enum SpeakErrorCode: String, Sendable, Equatable, Codable {
    case invalidStateTransition = "invalid_state_transition"
    case hardMuteUnavailable = "hard_mute_unavailable"
    case overlayLeaseInvalid = "overlay_lease_invalid"
    case audioCaptureFailed = "audio_capture_failed"
    case asrFailed = "asr_failed"
    case vaultFailed = "vault_failed"
    case invalidInput = "invalid_input"
    case xpcUnavailable = "xpc_unavailable"
}

/// Skin-agnostic state machine emitted to `SpeakSkin` renderers (`v2-master.md` §3.2).
public enum SpeakState: Sendable, Equatable {
    case idle
    case listening(rmsBands: [Float], elapsedMs: UInt64, activeTarget: String?)
    case transcribing(progressHint: Float?)
    case done(charCount: Int, inserted: Bool)
    case error(code: SpeakErrorCode, plainMessage: String)

    /// Clamps and normalizes RMS band slices to exactly 8 bands in `[0.0, 1.0]`.
    public static func normalizedBands(_ input: [Float]) -> [Float] {
        var out = [Float](repeating: 0.0, count: 8)
        for idx in 0..<min(8, input.count) {
            let v = input[idx]
            out[idx] = v.isFinite ? min(max(v, 0.0), 1.0) : 0.0
        }
        return out
    }

    public var kindName: String {
        switch self {
        case .idle: return "idle"
        case .listening: return "listening"
        case .transcribing: return "transcribing"
        case .done: return "done"
        case .error: return "error"
        }
    }

    /// Maps `SpeakState` onto `owod` `StateTable` `summary_state`.
    public var summaryState: String {
        switch self {
        case .idle: return "idle"
        case .listening: return "working"
        case .transcribing: return "thinking"
        case .done: return "happy"
        case .error: return "alert"
        }
    }

    public var isListening: Bool {
        if case .listening = self { return true }
        return false
    }

    public func toStatePayload(skin: String, activeMeetingId: String?) -> [String: JSONValue] {
        var payload: [String: JSONValue] = [
            "state": .string(kindName),
            "skin": .string(skin),
        ]
        if let activeMeetingId {
            payload["active_meeting_id"] = .string(activeMeetingId)
        }
        switch self {
        case .idle:
            break
        case .listening(let rmsBands, let elapsedMs, let activeTarget):
            payload["rms_bands"] = .array(Self.normalizedBands(rmsBands).map { .double(Double($0)) })
            payload["elapsed_ms"] = .int(Int64(elapsedMs))
            if let activeTarget {
                payload["active_target"] = .string(activeTarget)
            }
        case .transcribing(let progressHint):
            if let progressHint {
                payload["progress_hint"] = .double(Double(progressHint))
            }
        case .done(let charCount, let inserted):
            payload["char_count"] = .int(Int64(charCount))
            payload["inserted"] = .bool(inserted)
        case .error(let code, let plainMessage):
            payload["error_code"] = .string(code.rawValue)
            payload["plain_message"] = .string(plainMessage)
        }
        return payload
    }
}

/// Injectable monotonic clock seam (`CHARTER.md` §9 & §10.5 `CLOCK_UPTIME_RAW`).
public protocol SpeakClock: Sendable {
    func nowMs() -> UInt64
}

/// Real monotonic clock backed by Darwin `CLOCK_UPTIME_RAW` (sleep/wake resilient).
public struct SystemUptimeClock: SpeakClock {
    public init() {}

    public func nowMs() -> UInt64 {
        let ns = Darwin.clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        return ns / 1_000_000
    }
}

/// Deterministic manual clock for unit tests and `speak.inject` `advance_ms`.
public final class ManualSpeakClock: SpeakClock, @unchecked Sendable {
    private let lock = NSLock()
    private var currentMs: UInt64

    public init(initialMs: UInt64 = 1_000) {
        self.currentMs = initialMs
    }

    public func nowMs() -> UInt64 {
        lock.withLock { currentMs }
    }

    @discardableResult
    public func advance(byMs delta: UInt64) -> UInt64 {
        lock.withLock {
            currentMs = currentMs.addingReportingOverflow(delta).partialValue
            return currentMs
        }
    }
}
