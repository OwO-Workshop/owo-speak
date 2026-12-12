import Foundation
import OwoSpeakCore
import OwoSpeakXPC
import SpeakSkin

private struct CLIOptions {
    var mode: Mode = .headless
    var skin: String = "native-minimal"
    var state: String = "idle"
    var outPath: String?
    var nativeMinimalOnly = false
    var doctorFix = false
    var useLiveAudio = false

    enum Mode {
        case headless
        case doctor
        case manifest
        case selfCapture
    }
}

private enum CLIParseError: Error, CustomStringConvertible {
    case usage(String)

    var description: String {
        switch self {
        case .usage(let msg): return msg
        }
    }
}

private func parseArgs(_ args: [String]) throws -> CLIOptions {
    var opts = CLIOptions()
    var idx = 1
    while idx < args.count {
        let arg = args[idx]
        switch arg {
        case "--headless":
            opts.mode = .headless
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
                throw CLIParseError.usage("Missing value for --skin")
            }
            idx += 1
            opts.skin = args[idx]
        case "--state":
            guard idx + 1 < args.count, !args[idx + 1].hasPrefix("--") else {
                throw CLIParseError.usage("Missing value for --state")
            }
            idx += 1
            opts.state = args[idx]
        case "--native-minimal-only":
            opts.nativeMinimalOnly = true
        default:
            throw CLIParseError.usage("Unknown argument '\(arg)'. Expected --headless | --doctor [--fix] | --manifest | --self-capture [path] [--skin <id>] [--state <idle|listening|transcribing|done|error>] [--native-minimal-only]")
        }
        idx += 1
    }
    return opts
}

private func runManifest() throws {
    let manifest = SpeakController.buildAbilityManifest()
    try manifest.validate(forServiceID: OwoCtlConstants.speakServiceID)
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(manifest)
    if let text = String(data: data, encoding: .utf8) {
        print(text)
    }
}

private func runDoctor(fix: Bool) {
    let owoHome = SocketPathResolver.resolveOWOHome()
    let speakRoot = owoHome
        .appendingPathComponent("products", isDirectory: true)
        .appendingPathComponent("speak", isDirectory: true)
    var ok = true

    do {
        if fix {
            try SocketPathResolver.ensureSecureDirectory(speakRoot.path)
            print("OK: vault directory repaired/verified (\(speakRoot.path), mode 0700)")
        } else if FileManager.default.fileExists(atPath: speakRoot.path) {
            try SocketPathResolver.verifySecureDirectory(speakRoot.path)
            print("OK: vault directory verified (\(speakRoot.path), mode 0700)")
        } else {
            print("INFO: vault directory not initialized yet (\(speakRoot.path)); run with --fix to create")
        }
    } catch {
        ok = false
        print("Error: vault directory check failed.")
        print("Cause: \(error)")
        print("Fix: Run owo-speak --doctor --fix to create or tighten ~/.owo/products/speak to 0700.")
    }

    do {
        let sockPath = try SocketPathResolver.resolveSocketPath()
        if FileManager.default.fileExists(atPath: sockPath) {
            try SocketPathResolver.verifySocketFile(sockPath)
            print("OK: owod.sock verified (\(sockPath), mode 0600)")
        } else {
            print("INFO: owod.sock not running at \(sockPath) (standalone mode available)")
        }
    } catch {
        ok = false
        print("Error: owod.sock security verification failed.")
        print("Cause: \(error)")
        print("Fix: Restart owod or run owo doctor --fix to restore 0700/0600 permissions.")
    }

    if !ok {
        exit(1)
    }
}

private func runSelfCapture(_ opts: CLIOptions) throws {
    let skinGuard = SpeakSkinGuard(runtimeNativeMinimalOnly: opts.nativeMinimalOnly)
    let registry = SpeakSkinRegistry(initialSkin: opts.skin, skinGuard: skinGuard)
    let sampleState: SpeakState
    switch opts.state {
    case "idle":
        sampleState = .idle
    case "listening":
        sampleState = .listening(
            rmsBands: [0.22, 0.48, 0.76, 0.92, 0.68, 0.54, 0.36, 0.20],
            elapsedMs: 2_400,
            activeTarget: "OwO Mux"
        )
    case "transcribing":
        sampleState = .transcribing(progressHint: 0.65)
    case "done":
        sampleState = .done(charCount: 142, inserted: true)
    case "error":
        sampleState = .error(code: .hardMuteUnavailable, plainMessage: "Tier 3 overlay hard-mute unavailable")
    default:
        throw CLIParseError.usage("Unknown --state '\(opts.state)'")
    }

    let req = CaptureRequest(
        surface: "speak",
        outPath: opts.outPath,
        width: SpeakSkinLayout.canonicalWidth,
        height: SpeakSkinLayout.canonicalHeight,
        scale: 2.0,
        includeLayoutRects: true
    )
    let result = try SpeakOffscreenRenderer.capture(
        request: req,
        skin: registry.currentSkin,
        state: sampleState
    )
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let json = try encoder.encode(result)
    if let text = String(data: json, encoding: .utf8) {
        print(text)
    }
}

private func runHeadlessDaemon(_ opts: CLIOptions) throws {
    // Headless CLI daemon avoids initializing NSApplication/WindowServer so it works cleanly over SSH and LaunchAgents.
    let sockPath = try SocketPathResolver.resolveSocketPath()
    let inboundTransport = try UnixSocketOwoCtlTransport(socketPath: sockPath)
    defer { inboundTransport.close() }
    let hello = try inboundTransport.handshakeHello()
    let manifest = SpeakController.buildAbilityManifest()
    let reg = try inboundTransport.registerService(RegisterParams(abilities: manifest))

    // Dedicated outbound transport prevents blocking/interleaving with the long-lived inbound serve() loop.
    let outboundTransport = try UnixSocketOwoCtlTransport(socketPath: sockPath)
    defer { outboundTransport.close() }
    _ = try outboundTransport.handshakeHello(HelloParams(instanceId: "speak-outbound-\(UUID().uuidString.prefix(8))"))

    let clock = SystemUptimeClock()
    let fixtureAudio = opts.useLiveAudio ? nil : FixtureAudioCaptureSource()
    let audioSource: any AudioCaptureSource = opts.useLiveAudio
        ? AVAudioEngineCaptureSource()
        : (fixtureAudio ?? FixtureAudioCaptureSource())
    let vault = try SpeakVault(encrypt: false)
    let broker = OwoCtlHardwareOverlayBroker(transport: outboundTransport)
    let leaseCfg = try OverlayLeaseConfig()
    let hardMute = HardMuteCoordinator(broker: broker, clock: clock, config: leaseCfg)
    let asr = try CoreMLANEASREngine(computeMode: .cpuAndNeuralEngine)
    let xpcClient = SpeakXPCClient(mode: .inProcess(SpeakXPCWorker(engine: asr)))
    let publishQueue = DispatchQueue(label: "dev.owo-workshop.owo-speak.state-publish")
    let controller = SpeakController(
        vault: vault,
        hardMute: hardMute,
        audioSource: audioSource,
        asrEngine: xpcClient,
        clock: clock,
        statePublisher: { params in
            publishQueue.async {
                try? outboundTransport.publishState(params)
            }
        }
    )

    let skinGuard = SpeakSkinGuard(runtimeNativeMinimalOnly: opts.nativeMinimalOnly)
    let skinRegistry = SpeakSkinRegistry(initialSkin: opts.skin, skinGuard: skinGuard)
    controller.setActiveSkinID(skinRegistry.currentSkin.id.rawValue)

    let injector = SpeakInputInjector(
        controller: controller,
        skinRegistry: skinRegistry,
        fixtureAudio: fixtureAudio
    )
    let dispatcher = SpeakServiceDispatcher(
        controller: controller,
        skinRegistry: skinRegistry,
        injector: injector
    )

    // Disable read timeout before entering long-lived serve loop so idle periods do not disconnect.
    try inboundTransport.setReadTimeoutMs(0)
    print("owo-speak headless connected session=\(hello.sessionId) service=\(reg.serviceId) rev=\(reg.registryRev)")
    try dispatcher.serve(on: inboundTransport)
}

do {
    let opts = try parseArgs(CommandLine.arguments)
    switch opts.mode {
    case .manifest:
        try runManifest()
    case .doctor:
        runDoctor(fix: opts.doctorFix)
    case .selfCapture:
        try runSelfCapture(opts)
    case .headless:
        try runHeadlessDaemon(opts)
    }
} catch let err as CLIParseError {
    FileHandle.standardError.write(Data("Error: \(err)\n".utf8))
    exit(2)
} catch {
    FileHandle.standardError.write(Data("Error: owo-speak failed.\nCause: \(error)\nFix: Check permissions, path arguments, or owod availability.\n".utf8))
    exit(1)
}
