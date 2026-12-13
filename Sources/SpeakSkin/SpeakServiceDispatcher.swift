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
    public var skinWasExplicit = false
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
                opts.skinWasExplicit = true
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
    public let lkgConfigURL: URL?
    private var _configRefresher: (@Sendable () throws -> SpeakRuntimeConfig)?
    private var _onSkinChange: (@Sendable (any SpeakSkin) -> Void)?
    private var _onConfigApplied: (@Sendable (SpeakRuntimeConfig) -> Void)?
    private var _onConfigRefreshError: (@Sendable (any Error) -> Void)?

    public init(
        controller: SpeakController,
        skinRegistry: SpeakSkinRegistry,
        injector: SpeakInputInjector,
        capturesRoot: URL? = nil,
        lkgConfigURL: URL? = nil,
        configRefresher: (@Sendable () throws -> SpeakRuntimeConfig)? = nil
    ) {
        self.controller = controller
        self.skinRegistry = skinRegistry
        self.injector = injector
        self.capturesRoot = capturesRoot
        self.lkgConfigURL = lkgConfigURL
        self._configRefresher = configRefresher
    }

    public var onSkinChange: (@Sendable (any SpeakSkin) -> Void)? {
        get { callbackLock.withLock { _onSkinChange } }
        set { callbackLock.withLock { _onSkinChange = newValue } }
    }

    public var onConfigApplied: (@Sendable (SpeakRuntimeConfig) -> Void)? {
        get { callbackLock.withLock { _onConfigApplied } }
        set { callbackLock.withLock { _onConfigApplied = newValue } }
    }

    public var onConfigRefreshError: (@Sendable (any Error) -> Void)? {
        get { callbackLock.withLock { _onConfigRefreshError } }
        set { callbackLock.withLock { _onConfigRefreshError = newValue } }
    }

    /// Hot-applies a validated `SpeakRuntimeConfig` snapshot to vault, lease TTL, skin registry, and callbacks.
    public func applyRuntimeConfig(_ config: SpeakRuntimeConfig) {
        controller.vault.setEncryptionEnabled(config.encrypt)
        if let leaseCfg = try? OverlayLeaseConfig(ttlMs: config.overlayTTLMs) {
            controller.hardMute.updateLeaseConfig(leaseCfg)
        }
        let (active, skinCallback, configCallback) = callbackLock.withLock {
            () -> (any SpeakSkin, (@Sendable (any SpeakSkin) -> Void)?, (@Sendable (SpeakRuntimeConfig) -> Void)?) in
            _ = skinRegistry.setConfigNativeMinimalOnly(config.nativeMinimalOnly)
            let selected = skinRegistry.selectSkin(config.skin)
            controller.setActiveSkinID(selected.id.rawValue)
            return (selected, _onSkinChange, _onConfigApplied)
        }
        skinCallback?(active)
        configCallback?(config)
    }

    /// Re-fetches `config.get` via the wired refresher, updates `0600` LKG on disk, and hot-applies live.
    @discardableResult
    public func refreshRuntimeConfig() throws -> SpeakRuntimeConfig {
        guard let refresher = callbackLock.withLock({ _configRefresher }) else {
            throw OwoCtlError.invalidParams("no config refresher wired for config.changed reload")
        }
        let fresh = try refresher()
        if let lkgConfigURL {
            try SpeakRuntimeConfig.saveLKG(fresh, to: lkgConfigURL)
        }
        applyRuntimeConfig(fresh)
        return fresh
    }

    public static func isConfigChangedNotification(method: String, params: [String: JSONValue]) -> Bool {
        if method == "config.changed" {
            return true
        }
        if (method == "events.event" || method == "event.emit" || method == "events.emit"),
           params["topic"]?.stringValue == "config.changed" {
            return true
        }
        return false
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
        case .notify(let method, _, _, let params):
            if Self.isConfigChangedNotification(method: method, params: params),
               callbackLock.withLock({ _configRefresher != nil }) {
                do {
                    _ = try refreshRuntimeConfig()
                } catch {
                    let errHandler = callbackLock.withLock { _onConfigRefreshError }
                    errHandler?(error)
                }
            }
            return nil
        case .resOk, .resErr, .pong:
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
                "native_minimal_only": .bool(skinRegistry.isNativeMinimalOnlyEnforced),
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
            let incoming: WireEnvelope?
            do {
                incoming = try transport.readEnvelopeIfReady()
            } catch OwoCtlError.ioError(_, let code) where code == EAGAIN || code == EWOULDBLOCK {
                onIdleTick?()
                continue
            } catch OwoCtlError.ioError(_, let code) where code == ECONNRESET || code == EPIPE || code == EBADF {
                break
            }
            guard let incoming else {
                onIdleTick?()
                continue
            }
            if let reply = handleEnvelope(incoming) {
                try transport.writeEnvelope(reply)
                handled += 1
            }
            onIdleTick?()
        }
    }
}

/// Live or standalone assembled OwO Speak daemon stack.
public struct SpeakDaemonStack: @unchecked Sendable {
    public let inboundTransport: UnixSocketOwoCtlTransport?
    public let outboundTransport: UnixSocketOwoCtlTransport?
    public let hello: HelloResult?
    public let registration: RegisterResult?
    public let initialConfig: SpeakRuntimeConfig
    public let controller: SpeakController
    public let skinRegistry: SpeakSkinRegistry
    public let dispatcher: SpeakServiceDispatcher

    public var isStandalone: Bool { inboundTransport == nil }

    public func close() {
        inboundTransport?.close()
        outboundTransport?.close()
    }
}

/// Bootstraps `OwO Speak` against `owod.sock` (hydrating `config.get`, persisting `0600` LKG, subscribing to
/// `config.changed`, and registering `AbilityManifest` v2) or falls back cleanly to standalone LKG mode when
/// `owod.sock` is absent (`ENOENT`/`ECONNREFUSED`), while staying strictly fail-closed on symlink/mode tampering.
public enum SpeakDaemonBootstrap {
    public static func build(
        options: SpeakCLIOptions,
        socketPath: String? = nil,
        vaultRoot: URL? = nil,
        lkgConfigURL: URL? = nil,
        keyStore: any KeyStore = DataProtectionKeychainKeyStore(),
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundleResourceURL: URL? = Bundle.main.resourceURL,
        wrapASREngine: ((any ASREngine) -> any ASREngine)? = nil
    ) throws -> SpeakDaemonStack {
        let resolvedSockPath = try socketPath ?? SocketPathResolver.resolveSocketPath(environment: environment)
        let resolvedLKGURL = lkgConfigURL
            ?? vaultRoot?.appendingPathComponent("lkg-config.json", isDirectory: false)
            ?? SpeakRuntimeConfig.defaultLKGURL(environment: environment)

        var inboundTransport: UnixSocketOwoCtlTransport?
        var outboundTransport: UnixSocketOwoCtlTransport?
        var hello: HelloResult?
        var registration: RegisterResult?
        let runtimeConfig: SpeakRuntimeConfig

        do {
            let inbound = try UnixSocketOwoCtlTransport(socketPath: resolvedSockPath)
            do {
                let helloRes = try inbound.handshakeHello()

                // Hydrate config and subscribe BEFORE `register` so inbound `service.call` never races startup RPCs.
                let hydratedConfig: SpeakRuntimeConfig
                do {
                    let fetched = try inbound.fetchConfig(file: "config")
                    try SpeakRuntimeConfig.saveLKG(fetched, to: resolvedLKGURL)
                    hydratedConfig = fetched
                } catch OwoCtlError.remoteError {
                    hydratedConfig = try SpeakRuntimeConfig.loadLKG(from: resolvedLKGURL) ?? .defaultConfig
                }
                _ = try? inbound.subscribeEvents(topics: ["config.changed"])

                let manifest = SpeakController.buildAbilityManifest()
                let reg = try inbound.registerService(RegisterParams(abilities: manifest))

                // Dedicated outbound transport keeps `hw.*` and `config.changed` re-fetch RPCs off the inbound serve loop.
                let outbound = try UnixSocketOwoCtlTransport(socketPath: resolvedSockPath)
                do {
                    _ = try outbound.handshakeHello(
                        HelloParams(instanceId: "speak-outbound-\(UUID().uuidString.prefix(8))")
                    )
                } catch {
                    outbound.close()
                    throw error
                }

                inboundTransport = inbound
                outboundTransport = outbound
                hello = helloRes
                registration = reg
                runtimeConfig = hydratedConfig
            } catch {
                inbound.close()
                throw error
            }
        } catch OwoCtlError.ioError(_, let code) where code == ENOENT || code == ECONNREFUSED {
            // Standalone LKG fallback when `owod.sock` does not exist or no listener is active.
            // Symlink and permission violations from `verifySocketFile` are NEVER caught here (fail closed).
            runtimeConfig = try SpeakRuntimeConfig.loadLKG(from: resolvedLKGURL) ?? .defaultConfig
        }

        do {
            let clock = SystemUptimeClock()
            let fixtureAudio = options.useLiveAudio ? nil : FixtureAudioCaptureSource()
            let audioSource: any AudioCaptureSource = options.useLiveAudio
                ? AVAudioEngineCaptureSource()
                : (fixtureAudio ?? FixtureAudioCaptureSource())

            let vault = try SpeakVault(
                rootDirectory: vaultRoot,
                encrypt: runtimeConfig.encrypt,
                keyStore: keyStore
            )
            let broker: any HardwareOverlayBroker
            if let outbound = outboundTransport, let inbound = inboundTransport {
                broker = OwoCtlHardwareOverlayBroker(transport: outbound, stateTransport: inbound)
            } else {
                broker = StandaloneHardwareOverlayBroker()
            }
            let leaseCfg = try OverlayLeaseConfig(ttlMs: runtimeConfig.overlayTTLMs)
            let hardMute = HardMuteCoordinator(broker: broker, clock: clock, config: leaseCfg)

            let coreMLASR: CoreMLANEASREngine?
            let baseASR: any ASREngine
            if options.useLiveAudio {
                coreMLASR = nil
                baseASR = AppleOnDeviceASREngine()
            } else {
                let resolvedModel = CoreMLANEASREngine.resolveInstalledModelURL(
                    environment: environment,
                    bundleResourceURL: bundleResourceURL
                )
                let engine = try CoreMLANEASREngine(
                    computeMode: runtimeConfig.computeMode,
                    modelURL: resolvedModel.url,
                    searchedModelPaths: resolvedModel.searchedPaths
                )
                coreMLASR = engine
                baseASR = engine
            }
            let asrEngine = wrapASREngine?(baseASR) ?? baseASR

            let statePublisher: (@Sendable (StatePublishParams) -> Void)?
            if let inbound = inboundTransport {
                let publishQueue = DispatchQueue(label: "dev.owo-workshop.owo-speak.state-publish")
                statePublisher = { params in
                    publishQueue.async {
                        try? inbound.publishState(params)
                    }
                }
            } else {
                statePublisher = nil
            }

            let controller = SpeakController(
                vault: vault,
                hardMute: hardMute,
                audioSource: audioSource,
                asrEngine: asrEngine,
                clock: clock,
                statePublisher: statePublisher
            )

            let skinGuard = SpeakSkinGuard(runtimeNativeMinimalOnly: options.nativeMinimalOnly, environment: environment)
            let initialSkinName = options.skinWasExplicit ? options.skin : runtimeConfig.skin
            let skinRegistry = SpeakSkinRegistry(initialSkin: initialSkinName, skinGuard: skinGuard)
            _ = skinRegistry.setConfigNativeMinimalOnly(runtimeConfig.nativeMinimalOnly)
            controller.setActiveSkinID(skinRegistry.currentSkin.id.rawValue)

            let injector = SpeakInputInjector(
                controller: controller,
                skinRegistry: skinRegistry,
                fixtureAudio: fixtureAudio
            )
            let refresher: (@Sendable () throws -> SpeakRuntimeConfig)?
            if let outbound = outboundTransport {
                refresher = { try outbound.fetchConfig(file: "config") }
            } else {
                refresher = nil
            }
            let dispatcher = SpeakServiceDispatcher(
                controller: controller,
                skinRegistry: skinRegistry,
                injector: injector,
                lkgConfigURL: resolvedLKGURL,
                configRefresher: refresher
            )
            if let coreMLASR {
                dispatcher.onConfigApplied = { updated in
                    try? coreMLASR.updateComputeMode(updated.computeMode)
                }
            }

            return SpeakDaemonStack(
                inboundTransport: inboundTransport,
                outboundTransport: outboundTransport,
                hello: hello,
                registration: registration,
                initialConfig: runtimeConfig,
                controller: controller,
                skinRegistry: skinRegistry,
                dispatcher: dispatcher
            )
        } catch {
            inboundTransport?.close()
            outboundTransport?.close()
            throw error
        }
    }
}
