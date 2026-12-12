import AppKit
import Foundation
import OwoSpeakCore
import OwoSpeakXPC
import SpeakSkin

private struct CLIOptions {
    var mode: Mode = .headless
    var skin: String = "native-minimal"
    var state: String = "idle"
    var outPath: String?
    var includeLayout = true
    var nativeMinimalOnly = false

    enum Mode {
        case headless
        case doctor
        case manifest
        case selfCapture
    }
}

private func parseArgs(_ args: [String]) -> CLIOptions {
    var opts = CLIOptions()
    var idx = 1
    while idx < args.count {
        switch args[idx] {
        case "--headless":
            opts.mode = .headless
        case "--doctor":
            opts.mode = .doctor
        case "--manifest":
            opts.mode = .manifest
        case "--self-capture":
            opts.mode = .selfCapture
            if idx + 1 < args.count, !args[idx + 1].hasPrefix("--") {
                idx += 1
                opts.outPath = args[idx]
            }
        case "--skin":
            if idx + 1 < args.count {
                idx += 1
                opts.skin = args[idx]
            }
        case "--state":
            if idx + 1 < args.count {
                idx += 1
                opts.state = args[idx]
            }
        case "--native-minimal-only":
            opts.nativeMinimalOnly = true
        default:
            break
        }
        idx += 1
    }
    return opts
}

private func runManifest() throws {
    let manifest = SpeakController.buildAbilityManifest()
    try manifest.validate()
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(manifest)
    if let text = String(data: data, encoding: .utf8) {
        print(text)
    }
}

private func runDoctor() {
    let owoHome = SocketPathResolver.resolveOWOHome()
    let speakRoot = owoHome
        .appendingPathComponent("products", isDirectory: true)
        .appendingPathComponent("speak", isDirectory: true)
    var ok = true

    do {
        try SocketPathResolver.ensureSecureDirectory(speakRoot.path)
        print("OK: vault directory ready (\(speakRoot.path), mode 0700)")
    } catch {
        ok = false
        print("Error: vault directory check failed.")
        print("Cause: \(error)")
        print("Fix: Ensure ~/.owo/products/speak is a user-owned 0700 directory.")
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
    default:
        sampleState = .idle
    }

    let req = CaptureRequest(
        surface: "speak",
        outPath: opts.outPath,
        width: SpeakSkinLayout.canonicalWidth,
        height: SpeakSkinLayout.canonicalHeight,
        scale: 2.0,
        includeLayoutRects: opts.includeLayout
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

@MainActor
private func runHeadlessDaemon(_ opts: CLIOptions) throws {
    // Prevent Dock icon and focus steal in headless mode (`CHARTER.md` §9).
    let app = NSApplication.shared
    _ = app.setActivationPolicy(.prohibited)

    let sockPath = try SocketPathResolver.resolveSocketPath()
    let transport = try UnixSocketOwoCtlTransport(socketPath: sockPath)
    let hello = try transport.handshakeHello()
    let manifest = SpeakController.buildAbilityManifest()
    let reg = try transport.registerService(RegisterParams(abilities: manifest))

    let clock = SystemUptimeClock()
    let audio = FixtureAudioCaptureSource()
    let vault = try SpeakVault(encrypt: false)
    let broker = OwoCtlHardwareOverlayBroker(transport: transport)
    let leaseCfg = try OverlayLeaseConfig()
    let hardMute = HardMuteCoordinator(broker: broker, clock: clock, config: leaseCfg)
    let asr = try CoreMLANEASREngine(computeMode: .cpuAndNeuralEngine)
    let xpcClient = SpeakXPCClient(mode: .inProcess(SpeakXPCWorker(engine: asr)))
    let controller = SpeakController(
        vault: vault,
        hardMute: hardMute,
        audioSource: audio,
        asrEngine: xpcClient,
        clock: clock,
        statePublisher: { params in
            try? transport.publishState(params)
        }
    )

    let skinGuard = SpeakSkinGuard(runtimeNativeMinimalOnly: opts.nativeMinimalOnly)
    let skinRegistry = SpeakSkinRegistry(initialSkin: opts.skin, skinGuard: skinGuard)
    controller.setActiveSkinID(skinRegistry.currentSkin.id.rawValue)

    let injector = SpeakInputInjector(
        controller: controller,
        skinRegistry: skinRegistry,
        fixtureAudio: audio
    )
    let dispatcher = SpeakServiceDispatcher(
        controller: controller,
        skinRegistry: skinRegistry,
        injector: injector
    )

    print("owo-speak headless connected session=\(hello.sessionId) service=\(reg.serviceId) rev=\(reg.registryRev)")
    try dispatcher.serve(on: transport)
    transport.close()
}

private let opts = parseArgs(CommandLine.arguments)
do {
    switch opts.mode {
    case .manifest:
        try runManifest()
    case .doctor:
        runDoctor()
    case .selfCapture:
        try runSelfCapture(opts)
    case .headless:
        try runHeadlessDaemon(opts)
    }
} catch {
    FileHandle.standardError.write(Data("Error: owo-speak failed.\nCause: \(error)\nFix: Check permissions, path arguments, or owod availability.\n".utf8))
    exit(1)
}
