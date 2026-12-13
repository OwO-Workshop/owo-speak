import Darwin
import Foundation
import OwoCtlSwift
import OwoSpeakCore
import OwoSpeakXPC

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

/// Unified `owod` RPC dispatcher combining `SpeakController` (`speak.dictation_*`, `speak.meeting_*`, `speak.status`),
/// `SpeakSkin` (`speak.capture`, `speak.inject`, `speak.skin_set`), and `stream.open` (`rms.f32x32.v1` `shm`) over `owod.sock`.
public final class SpeakServiceDispatcher: @unchecked Sendable {
    private let callbackLock = NSLock()
    public let controller: SpeakController
    public let skinRegistry: SpeakSkinRegistry
    public let injector: SpeakInputInjector
    public let capturesRoot: URL?
    public let lkgConfigURL: URL?
    public let shmDirectory: URL
    private var nextStreamID: UInt32 = 1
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
        shmDirectory: URL? = nil,
        configRefresher: (@Sendable () throws -> SpeakRuntimeConfig)? = nil
    ) {
        self.controller = controller
        self.skinRegistry = skinRegistry
        self.injector = injector
        self.capturesRoot = capturesRoot
        self.lkgConfigURL = lkgConfigURL
        self.shmDirectory = shmDirectory ?? controller.vault.rootDirectory.appendingPathComponent("shm", isDirectory: true)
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
        handleEnvelopeWithSideEffect(envelope).reply
    }

    private struct DispatchOutcome {
        let reply: WireEnvelope?
        let pendingStreamFD: (streamID: UInt32, fd: OwnedFileDescriptor)?
    }

    private func handleEnvelopeWithSideEffect(_ envelope: WireEnvelope) -> DispatchOutcome {
        switch envelope {
        case .ping(let tsMs):
            return DispatchOutcome(reply: .pong(tsMs: tsMs), pendingStreamFD: nil)
        case .req(let id, let method, let params):
            if method == "stream.open" {
                do {
                    let (result, streamID, ownedFD) = try openRmsShmStream(params: params)
                    return DispatchOutcome(
                        reply: .resOk(id: id, result: try JSONValue.fromEncodable(result)),
                        pendingStreamFD: (streamID, ownedFD)
                    )
                } catch let ctlErr as OwoCtlError {
                    return DispatchOutcome(
                        reply: .resErr(id: id, error: ErrorObject(code: ctlErr.errorCode, message: ctlErr.description, retryable: false)),
                        pendingStreamFD: nil
                    )
                } catch {
                    return DispatchOutcome(
                        reply: .resErr(id: id, error: ErrorObject(code: .internalError, message: String(describing: error), retryable: false)),
                        pendingStreamFD: nil
                    )
                }
            }
            do {
                let result = try dispatchRequest(method: method, params: params)
                return DispatchOutcome(reply: .resOk(id: id, result: result), pendingStreamFD: nil)
            } catch let ctlErr as OwoCtlError {
                return DispatchOutcome(
                    reply: .resErr(id: id, error: ErrorObject(code: ctlErr.errorCode, message: ctlErr.description, retryable: false)),
                    pendingStreamFD: nil
                )
            } catch let muteErr as HardMuteError {
                return DispatchOutcome(
                    reply: .resErr(id: id, error: ErrorObject(code: .unavailable, message: muteErr.description, retryable: true)),
                    pendingStreamFD: nil
                )
            } catch {
                return DispatchOutcome(
                    reply: .resErr(id: id, error: ErrorObject(code: .internalError, message: String(describing: error), retryable: false)),
                    pendingStreamFD: nil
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
            return DispatchOutcome(reply: nil, pendingStreamFD: nil)
        case .resOk, .resErr, .pong:
            return DispatchOutcome(reply: nil, pendingStreamFD: nil)
        }
    }

    /// Allocates and attaches an unlinked `0600` 4 KiB `rms.f32x32.v1` `shm` slot for `stream.open`.
    public func openRmsShmStream(
        params: [String: JSONValue]
    ) throws -> (result: SpeakStreamOpenResult, streamID: UInt32, fd: OwnedFileDescriptor) {
        let parsed = try SpeakStreamOpenParams.parse(from: params)
        guard parsed.serviceId == OwoCtlConstants.speakServiceID else {
            throw OwoCtlError.invalidParams("stream.open target service_id '\(parsed.serviceId)' does not match 'speak'")
        }
        guard parsed.transports.contains(.shm) else {
            throw OwoCtlError.invalidParams("rms stream requires 'shm' transport")
        }
        guard parsed.format == OwoCtlConstants.rmsShmFormat || parsed.purpose == "rms" || parsed.purpose == OwoCtlConstants.rmsShmFormat else {
            throw OwoCtlError.invalidParams("unsupported speak stream format '\(parsed.format)' (expected '\(OwoCtlConstants.rmsShmFormat)')")
        }
        if let maxBytes = parsed.maxBytes, maxBytes < UInt64(RmsShmSlot.totalBytes) {
            throw OwoCtlError.invalidParams("rms.f32x32.v1 shm requires at least \(RmsShmSlot.totalBytes) bytes")
        }
        let (slot, ownedFD) = try RmsShmSlot.createUnlinked(in: shmDirectory, totalBytes: RmsShmSlot.totalBytes)
        let streamID: UInt32 = callbackLock.withLock {
            let id = nextStreamID
            nextStreamID = (nextStreamID == UInt32.max) ? 1 : (nextStreamID + 1)
            return id
        }
        guard controller.attachRmsShmStream(streamID: streamID, slot: slot) else {
            throw OwoCtlError.invalidParams("maximum concurrent rms.f32x32.v1 shm streams (\(SpeakController.maxAttachedRmsStreams)) reached")
        }
        let res = SpeakStreamOpenResult(
            streamId: streamID,
            transport: .shm,
            kind: "shm",
            fdKind: .shm,
            format: OwoCtlConstants.rmsShmFormat,
            shmBytes: UInt64(slot.mappedBytes)
        )
        return (res, streamID, ownedFD)
    }

    public func dispatchRequest(method: String, params: [String: JSONValue]) throws -> [String: JSONValue] {
        let commandName: String
        let arguments: [String: JSONValue]
        var callContext: CallContext?

        if method == "service.call" {
            let call = try JSONValue.object(params).decode(ServiceCallParams.self)
            commandName = "\(call.serviceId).\(call.action)"
            arguments = call.arguments
            let stack = call.callStack + (call.callStack.contains(OwoCtlConstants.speakServiceID) ? [] : [OwoCtlConstants.speakServiceID])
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
            let batch = try JSONValue.object(arguments).decode(SpeakInjectBatchParams.self)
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
        on session: OwoSpeakCtlSession<UnixSocketStream>,
        maxRequests: Int? = nil,
        pollIntervalMs: Int32 = 50,
        onIdleTick: (@Sendable () -> Void)? = nil
    ) throws {
        var handled = 0
        while maxRequests.map({ handled < $0 }) ?? true {
            let incoming: WireFrame?
            do {
                incoming = try session.waitForNextFrame(timeoutMs: pollIntervalMs)
            } catch OwoCtlError.timeout {
                onIdleTick?()
                continue
            } catch OwoCtlError.ioError(_, let code, _) where code == ECONNRESET || code == EPIPE || code == EBADF {
                break
            } catch OwoCtlError.invalidFrame(let msg) where msg.contains("unexpected EOF") {
                break
            }

            guard let incoming else {
                onIdleTick?()
                continue
            }

            switch incoming {
            case .inband:
                onIdleTick?()
            case .control(let envelope):
                if case .notify(let method, _, _, let params) = envelope, method == "stream.open" {
                    handleIncomingStreamOpenNotify(params: params, on: session)
                    onIdleTick?()
                    continue
                }
                let outcome = handleEnvelopeWithSideEffect(envelope)
                if let reply = outcome.reply {
                    try session.sendEnvelope(reply)
                    if let pending = outcome.pendingStreamFD {
                        try session.sendStreamFD(streamID: pending.streamID, fd: pending.fd.fd)
                    }
                    handled += 1
                }
                onIdleTick?()
            }
        }
    }

    /// Receives a hub-brokered `stream.open` `SCM_RIGHTS` FD from `owod` (matching `owo-buddyd/src/service.rs`).
    private func handleIncomingStreamOpenNotify(
        params: [String: JSONValue],
        on session: OwoSpeakCtlSession<UnixSocketStream>
    ) {
        guard let rawStreamID = params["stream_id"]?.uint64Value,
              let expectedStreamID = UInt32(exactly: rawStreamID)
        else {
            return
        }
        let expectedKind = SpeakStreamFdKind(rawValue: params["fd_kind"]?.stringValue ?? "shm") ?? .shm
        do {
            let (tagStreamID, ownedFD) = try session.recvStreamFD(expectedKind: expectedKind)
            guard tagStreamID == expectedStreamID, expectedKind == .shm else { return }
            let slot = try RmsShmSlot.mapFromFD(ownedFD.fd, writable: true)
            _ = controller.attachRmsShmStream(streamID: expectedStreamID, slot: slot)
        } catch {
            let errHandler = callbackLock.withLock { _onConfigRefreshError }
            errHandler?(error)
        }
    }
}

/// Live or standalone assembled OwO Speak daemon stack.
public struct SpeakDaemonStack: @unchecked Sendable {
    public let inboundSession: OwoSpeakCtlSession<UnixSocketStream>?
    public let outboundSession: OwoSpeakCtlSession<UnixSocketStream>?
    public let hello: HelloResult?
    public let registration: RegisterResult?
    public let initialConfig: SpeakRuntimeConfig
    public let rmsShmSlot: RmsShmSlot
    public let controller: SpeakController
    public let skinRegistry: SpeakSkinRegistry
    public let dispatcher: SpeakServiceDispatcher

    public var isStandalone: Bool { inboundSession == nil }

    public func close() {
        inboundSession?.close()
        outboundSession?.close()
    }
}

/// Bootstraps `OwO Speak` against `owod.sock` (hydrating `config.get`, persisting `0600` LKG, subscribing to
/// `config.changed`, and registering `AbilityManifest` v2 via `OwoCtlSwift`) or falls back cleanly to standalone
/// LKG mode when `owod.sock` is absent (`ENOENT`/`ECONNREFUSED`), while staying strictly fail-closed on
/// symlink/mode tampering.
///
/// Defaults runtime ASR execution to `SpeakXPCClient(mode: .liveXPC(serviceName: ...))` (reserving `.inProcess`
/// strictly for explicit test injection via `asrEngineFactory`).
public enum SpeakDaemonBootstrap {
    public static func build(
        options: SpeakCLIOptions,
        socketPath: String? = nil,
        vaultRoot: URL? = nil,
        lkgConfigURL: URL? = nil,
        keyStore: any KeyStore = DataProtectionKeychainKeyStore(),
        environment: [String: String] = ProcessInfo.processInfo.environment,
        xpcServiceName: String = SpeakXPCClient.defaultServiceName,
        onStatePublishError: (@Sendable (any Error) -> Void)? = nil,
        onStartupWarning: (@Sendable (String) -> Void)? = nil,
        asrEngineFactory: ((SpeakRuntimeConfig) throws -> any ASREngine)? = nil
    ) throws -> SpeakDaemonStack {
        let resolvedSockPath = try socketPath ?? SpeakPathPolicy.resolveSocketPath(environment: environment)
        let resolvedLKGURL = lkgConfigURL
            ?? vaultRoot?.appendingPathComponent("lkg-config.json", isDirectory: false)
            ?? SpeakRuntimeConfig.defaultLKGURL(environment: environment)

        var inboundSession: OwoSpeakCtlSession<UnixSocketStream>?
        var outboundSession: OwoSpeakCtlSession<UnixSocketStream>?
        var hello: HelloResult?
        var registration: RegisterResult?
        let runtimeConfig: SpeakRuntimeConfig

        do {
            let inbound = try OwoSpeakCtlSession<UnixSocketStream>.connect(path: resolvedSockPath)
            do {
                let helloRes = try inbound.handshake(.speakDefault())

                // Hydrate config and subscribe BEFORE `register` so inbound `service.call` never races startup RPCs.
                let hydratedConfig: SpeakRuntimeConfig
                do {
                    let fetched = try inbound.fetchConfig(file: "config")
                    try SpeakRuntimeConfig.saveLKG(fetched, to: resolvedLKGURL)
                    hydratedConfig = fetched
                } catch OwoCtlError.remoteError {
                    hydratedConfig = try SpeakRuntimeConfig.loadLKG(from: resolvedLKGURL) ?? .defaultConfig
                }
                do {
                    _ = try inbound.subscribeEvents(EventSubscribeParams(topics: ["config.changed"]))
                } catch {
                    onStartupWarning?("Warning: owo-speak failed to subscribe to config.changed: \(error)")
                }

                let manifest = SpeakController.buildAbilityManifest()
                let reg = try inbound.register(.speakDefault(abilities: manifest))

                // Dedicated outbound session keeps `hw.*` and `config.changed` re-fetch RPCs off the inbound serve loop.
                let outbound = try OwoSpeakCtlSession<UnixSocketStream>.connect(path: resolvedSockPath)
                do {
                    _ = try outbound.handshake(
                        .speakDefault(instanceId: "speak-outbound-\(UUID().uuidString.prefix(8).lowercased())")
                    )
                } catch {
                    outbound.close()
                    throw error
                }

                inboundSession = inbound
                outboundSession = outbound
                hello = helloRes
                registration = reg
                runtimeConfig = hydratedConfig
            } catch {
                inbound.close()
                throw error
            }
        } catch OwoCtlError.ioError(_, let code, _) where code == ENOENT || code == ECONNREFUSED {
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
            let shmDir = vault.rootDirectory.appendingPathComponent("shm", isDirectory: true)
            let (rmsSlot, _) = try RmsShmSlot.createUnlinked(in: shmDir)

            let broker: any HardwareOverlayBroker
            if let outbound = outboundSession, let inbound = inboundSession {
                broker = OwoCtlHardwareOverlayBroker(transport: outbound, stateTransport: inbound)
            } else {
                broker = StandaloneHardwareOverlayBroker()
            }
            let leaseCfg = try OverlayLeaseConfig(ttlMs: runtimeConfig.overlayTTLMs)
            let hardMute = HardMuteCoordinator(broker: broker, clock: clock, config: leaseCfg)

            // Default runtime CoreML/ANE inference goes over live XPC (`owo-core-xpc`);
            // `.inProcess` is reserved strictly for explicit test injection via `asrEngineFactory`.
            let asrEngine: any ASREngine
            if let asrEngineFactory {
                asrEngine = try asrEngineFactory(runtimeConfig)
            } else if options.useLiveAudio {
                asrEngine = AppleOnDeviceASREngine()
            } else {
                asrEngine = SpeakXPCClient(
                    mode: .liveXPC(serviceName: xpcServiceName),
                    computeUnitsName: runtimeConfig.computeUnits,
                    timeoutSeconds: 5.0
                )
            }

            let statePublisher: (@Sendable (StatePublishParams) -> Void)?
            if let inbound = inboundSession {
                let publishQueue = DispatchQueue(label: "dev.owo-workshop.owo-speak.state-publish")
                statePublisher = { params in
                    publishQueue.async {
                        do {
                            try inbound.publishState(params)
                        } catch {
                            onStatePublishError?(error)
                        }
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
                rmsShmSlot: rmsSlot,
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
            if let outbound = outboundSession {
                refresher = { try outbound.fetchConfig(file: "config") }
            } else {
                refresher = nil
            }
            let dispatcher = SpeakServiceDispatcher(
                controller: controller,
                skinRegistry: skinRegistry,
                injector: injector,
                lkgConfigURL: resolvedLKGURL,
                shmDirectory: shmDir,
                configRefresher: refresher
            )

            return SpeakDaemonStack(
                inboundSession: inboundSession,
                outboundSession: outboundSession,
                hello: hello,
                registration: registration,
                initialConfig: runtimeConfig,
                rmsShmSlot: rmsSlot,
                controller: controller,
                skinRegistry: skinRegistry,
                dispatcher: dispatcher
            )
        } catch {
            inboundSession?.close()
            outboundSession?.close()
            throw error
        }
    }
}
