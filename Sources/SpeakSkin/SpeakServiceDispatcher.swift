import Foundation
import OwoSpeakCore

/// Unified `owod` RPC dispatcher combining `SpeakController` (`dictation.*`, `meeting.*`, `speak.status`)
/// with `SpeakSkin` (`speak.capture`, `speak.inject`, `speak.skin_set`) over a single `owod.sock` connection.
public final class SpeakServiceDispatcher: @unchecked Sendable {
    public let controller: SpeakController
    public let skinRegistry: SpeakSkinRegistry
    public let injector: SpeakInputInjector
    public let capturesRoot: URL?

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

    /// Dispatches one incoming `WireEnvelope` and returns an optional response envelope (`nil` for notifications/pongs).
    public func handleEnvelope(_ envelope: WireEnvelope) -> WireEnvelope? {
        switch envelope {
        case .ping(let tsMs):
            return .pong(tsMs: tsMs)
        case .req(let id, let method, let params):
            do {
                let result = try dispatchRequest(method: method, params: params)
                return .resOk(id: id, result: result)
            } catch {
                return .resErr(
                    id: id,
                    error: WireErrorObject(code: "INVALID_PARAMS", message: String(describing: error), retryable: false)
                )
            }
        case .notify, .resOk, .resErr, .pong:
            return nil
        }
    }

    public func dispatchRequest(method: String, params: [String: JSONValue]) throws -> [String: JSONValue] {
        let commandName: String
        let arguments: [String: JSONValue]

        if method == "service.call" {
            let call = try JSONValue.object(params).decode(ServiceCallParams.self)
            commandName = "\(call.serviceId).\(call.action)"
            arguments = call.arguments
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
            let report = try injector.inject(batch: batch)
            return try JSONValue.fromEncodable(report)

        case "speak.skin_set":
            guard let requested = arguments["skin"]?.stringValue else {
                throw OwoCtlError.invalidParams("speak.skin_set requires string 'skin'")
            }
            let active = skinRegistry.selectSkin(requested)
            controller.setActiveSkinID(active.id.rawValue)
            return [
                "skin": .string(active.id.rawValue),
                "display_mode": .string(active.displayMode),
                "native_minimal_only": .bool(skinRegistry.skinGuard.isEnforced),
            ]

        default:
            return try controller.handleServiceCall(command: commandName, arguments: arguments)
        }
    }

    /// Runs the blocking `owod.sock` serve loop until EOF or socket close (`maxRequests` optional for bounded tests).
    public func serve(on transport: UnixSocketOwoCtlTransport, maxRequests: Int? = nil) throws {
        var handled = 0
        while maxRequests == nil || handled < (maxRequests ?? 0) {
            let incoming: WireEnvelope
            do {
                incoming = try transport.readEnvelope()
            } catch OwoCtlError.ioError(_, let code) where code == ECONNRESET || code == EPIPE || code == EBADF {
                break
            }
            if let reply = handleEnvelope(incoming) {
                try transport.writeEnvelope(reply)
            }
            handled += 1
        }
    }
}
