import Darwin
import Foundation
import OwoSpeakCore

/// Parsed CLI options for `owo-speak` (`--headless`, `--window`, `--doctor`, `--manifest`, `--self-capture`).
public struct SpeakCLIOptions: Sendable, Equatable {
    public enum Mode: String, Sendable, Equatable {
        case headless
        case window
        case doctor
        case manifest
        case selfCapture
    }

    public var mode: Mode = .headless
    public var skin: String = "native-minimal"
    public var state: String = "idle"
    public var outPath: String?
    public var nativeMinimalOnly = false
    public var doctorFix = false
    public var useLiveAudio = false

    public init() {}

    public static func parse(_ args: [String]) throws -> SpeakCLIOptions {
        var opts = SpeakCLIOptions()
        var idx = 1
        while idx < args.count {
            let arg = args[idx]
            switch arg {
            case "--headless":
                opts.mode = .headless
            case "--window":
                opts.mode = .window
            case "--doctor":
                opts.mode = .doctor
            case "--fix":
                opts.doctorFix = true
            case "--manifest":
                opts.mode = .manifest
            case "--live-audio":
                opts.useLiveAudio = true
            case "--self-capture":
                opts.mode = .selfCapture
                if idx + 1 < args.count, !args[idx + 1].hasPrefix("--") {
                    idx += 1
                    opts.outPath = args[idx]
                }
            case "--skin":
                guard idx + 1 < args.count, !args[idx + 1].hasPrefix("--") else {
                    throw SpeakCLIParseError.usage("Missing value for --skin")
                }
                idx += 1
                opts.skin = args[idx]
            case "--state":
                guard idx + 1 < args.count, !args[idx + 1].hasPrefix("--") else {
                    throw SpeakCLIParseError.usage("Missing value for --state")
                }
                idx += 1
                opts.state = args[idx]
            case "--native-minimal-only":
                opts.nativeMinimalOnly = true
            default:
                throw SpeakCLIParseError.usage(
                    "Unknown argument '\(arg)'. Expected --headless | --window | --doctor [--fix] | --manifest | --self-capture [path] [--skin <id>] [--state <idle|listening|transcribing|done|error>] [--native-minimal-only] [--live-audio]"
                )
            }
            idx += 1
        }
        return opts
    }
}

public enum SpeakCLIParseError: Error, Sendable, Equatable, CustomStringConvertible {
    case usage(String)

    public var description: String {
        switch self {
        case .usage(let msg): return msg
        }
    }
}

/// Unified `owod` RPC dispatcher combining `SpeakController` (`speak.dictation_*`, `speak.meeting_*`, `speak.status`)
/// with `SpeakSkin` (`speak.capture`, `speak.inject`, `speak.skin_set`) over a single `owod.sock` connection.
public final class SpeakServiceDispatcher: @unchecked Sendable {
    private let callbackLock = NSLock()
    public let controller: SpeakController
    public let skinRegistry: SpeakSkinRegistry
    public let injector: SpeakInputInjector
    public let capturesRoot: URL?
    private var _onSkinChange: (@Sendable (any SpeakSkin) -> Void)?

    public init(
        controller: SpeakController,
        skinRegistry: SpeakSkinRegistry,
        injector: SpeakInputInjector,
        capturesRoot: URL? = nil
    ) {
        self.controller = controller
        self.skinRegistry = skinRegistry
        self.injector = injector
        self.capturesRoot = capturesRoot
    }

    public var onSkinChange: (@Sendable (any SpeakSkin) -> Void)? {
        get { callbackLock.withLock { _onSkinChange } }
        set { callbackLock.withLock { _onSkinChange = newValue } }
    }

    /// Dispatches one incoming `WireEnvelope` and returns an optional response envelope (`nil` for notifications/pongs).
    public func handleEnvelope(_ envelope: WireEnvelope) -> WireEnvelope? {
        switch envelope {
        case .ping(let tsMs):
            return .pong(tsMs: tsMs)
        case .req(let id, let method, let params):
            do {
                let result = try dispatchRequest(method: method, params: params)
                return .resOk(id: id, result: result)
            } catch let ctlErr as OwoCtlError {
                let code: String
                switch ctlErr {
                case .invalidParams, .invalidPath, .symlinkRefused, .invalidFrame:
                    code = "INVALID_PARAMS"
                default:
                    code = "INTERNAL_ERROR"
                }
                return .resErr(id: id, error: WireErrorObject(code: code, message: ctlErr.description, retryable: false))
            } catch let muteErr as HardMuteError {
                return .resErr(id: id, error: WireErrorObject(code: "UNAVAILABLE", message: muteErr.description, retryable: true))
            } catch {
                return .resErr(
                    id: id,
                    error: WireErrorObject(code: "INTERNAL_ERROR", message: String(describing: error), retryable: false)
                )
            }
        case .notify, .resOk, .resErr, .pong:
            return nil
        }
    }

    public func dispatchRequest(method: String, params: [String: JSONValue]) throws -> [String: JSONValue] {
        let commandName: String
        let arguments: [String: JSONValue]
        var callContext: CallContext?

        if method == "service.call" {
            let call = try JSONValue.object(params).decode(ServiceCallParams.self)
            commandName = "\(call.serviceId).\(call.action)"
            arguments = call.arguments
            let stack = (call.callStack ?? []) + (call.callStack?.contains(OwoCtlConstants.speakServiceID) == true ? [] : [OwoCtlConstants.speakServiceID])
            callContext = CallContext(callStack: stack, deadlineUnixMs: call.deadlineUnixMs)
        } else {
            commandName = method
            arguments = params
        }

        switch commandName {
        case "speak.capture":
            let req = try JSONValue.object(arguments).decode(CaptureRequest.self)
            let res = try SpeakOffscreenRenderer.capture(
                request: req,
                skin: skinRegistry.currentSkin,
                state: controller.currentState,
                capturesRoot: capturesRoot
            )
            return try JSONValue.fromEncodable(res)

        case "speak.inject":
            let batch = try JSONValue.object(arguments).decode(InjectBatchParams.self)
            let report = try injector.inject(batch: batch, context: callContext)
            return try JSONValue.fromEncodable(report)

        case "speak.skin_set":
            guard let requested = arguments["skin"]?.stringValue else {
                throw OwoCtlError.invalidParams("speak.skin_set requires string 'skin'")
            }
            let (active, callback) = callbackLock.withLock { () -> (any SpeakSkin, (@Sendable (any SpeakSkin) -> Void)?) in
                let selected = skinRegistry.selectSkin(requested)
                controller.setActiveSkinID(selected.id.rawValue)
                return (selected, _onSkinChange)
            }
            callback?(active)
            return [
                "skin": .string(active.id.rawValue),
                "display_mode": .string(active.displayMode),
                "native_minimal_only": .bool(skinRegistry.skinGuard.isEnforced),
            ]

        default:
            return try controller.handleServiceCall(command: commandName, arguments: arguments, context: callContext)
        }
    }

    /// Runs the `owod.sock` serve loop cleanly across poll/idle intervals until EOF or `maxRequests`.
    public func serve(
        on transport: UnixSocketOwoCtlTransport,
        maxRequests: Int? = nil,
        pollIntervalMs: Int32 = 50,
        onIdleTick: (@Sendable () -> Void)? = nil
    ) throws {
        var handled = 0
        while maxRequests.map({ handled < $0 }) ?? true {
            let readable: Bool
            do {
                readable = try transport.pollReadable(timeoutMs: pollIntervalMs)
            } catch OwoCtlError.ioError(_, let code) where code == ECONNRESET || code == EPIPE || code == EBADF {
                break
            }
            if !readable {
                onIdleTick?()
                continue
            }
            let incoming: WireEnvelope
            do {
                incoming = try transport.readEnvelope()
            } catch OwoCtlError.ioError(_, let code) where code == EAGAIN || code == EWOULDBLOCK {
                onIdleTick?()
                continue
            } catch OwoCtlError.ioError(_, let code) where code == ECONNRESET || code == EPIPE || code == EBADF {
                break
            }
            if let reply = handleEnvelope(incoming) {
                try transport.writeEnvelope(reply)
                handled += 1
            }
            onIdleTick?()
        }
    }
}
