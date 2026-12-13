import AppKit
import ApplicationServices
@preconcurrency import AVFoundation
import CoreGraphics
import Foundation
import OwoSpeakCore
import OwoSpeakXPC
import SpeakSkin
@preconcurrency import Speech

private struct SpeakDaemonStack {
    let inboundTransport: UnixSocketOwoCtlTransport
    let outboundTransport: UnixSocketOwoCtlTransport
    let hello: HelloResult
    let registration: RegisterResult
    let controller: SpeakController
    let skinRegistry: SpeakSkinRegistry
    let dispatcher: SpeakServiceDispatcher
}

private func buildDaemonStack(_ opts: SpeakCLIOptions) throws -> SpeakDaemonStack {
    let sockPath = try SocketPathResolver.resolveSocketPath()
    let inboundTransport = try UnixSocketOwoCtlTransport(socketPath: sockPath)
    do {
        let hello = try inboundTransport.handshakeHello()
        let manifest = SpeakController.buildAbilityManifest()
        let reg = try inboundTransport.registerService(RegisterParams(abilities: manifest))

        // Dedicated outbound transport prevents blocking/interleaving with the long-lived inbound serve() loop.
        let outboundTransport = try UnixSocketOwoCtlTransport(socketPath: sockPath)
        do {
            _ = try outboundTransport.handshakeHello(HelloParams(instanceId: "speak-outbound-\(UUID().uuidString.prefix(8))"))

            let clock = SystemUptimeClock()
            let fixtureAudio = opts.useLiveAudio ? nil : FixtureAudioCaptureSource()
            let audioSource: any AudioCaptureSource = opts.useLiveAudio
                ? AVAudioEngineCaptureSource()
                : (fixtureAudio ?? FixtureAudioCaptureSource())
            let vault = try SpeakVault(encrypt: false)
            // Route `hw` calls over outboundTransport and `state.publish` over the registered inboundTransport session.
            let broker = OwoCtlHardwareOverlayBroker(transport: outboundTransport, stateTransport: inboundTransport)
            let leaseCfg = try OverlayLeaseConfig()
            let hardMute = HardMuteCoordinator(broker: broker, clock: clock, config: leaseCfg)
            let asr: any ASREngine = opts.useLiveAudio
                ? AppleOnDeviceASREngine()
                : try CoreMLANEASREngine(computeMode: .cpuAndNeuralEngine)
            let xpcClient = SpeakXPCClient(
                mode: .inProcess(SpeakXPCWorker(engine: asr)),
                computeUnitsName: asr.computeUnitsName,
                timeoutSeconds: opts.useLiveAudio ? 15.0 : 5.0
            )
            let publishQueue = DispatchQueue(label: "dev.owo-workshop.owo-speak.state-publish")
            let controller = SpeakController(
                vault: vault,
                hardMute: hardMute,
                audioSource: audioSource,
                asrEngine: xpcClient,
                clock: clock,
                statePublisher: { params in
                    publishQueue.async {
                        try? inboundTransport.publishState(params)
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

            return SpeakDaemonStack(
                inboundTransport: inboundTransport,
                outboundTransport: outboundTransport,
                hello: hello,
                registration: reg,
                controller: controller,
                skinRegistry: skinRegistry,
                dispatcher: dispatcher
            )
        } catch {
            outboundTransport.close()
            throw error
        }
    } catch {
        inboundTransport.close()
        throw error
    }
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

private func runSelfCapture(_ opts: SpeakCLIOptions) throws {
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
        throw SpeakCLIParseError.usage("Unknown --state '\(opts.state)'")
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

private func runHeadlessDaemon(_ opts: SpeakCLIOptions) throws {
    // Headless CLI daemon avoids initializing NSApplication/WindowServer so it works cleanly over SSH and LaunchAgents.
    let stack = try buildDaemonStack(opts)
    defer {
        stack.inboundTransport.close()
        stack.outboundTransport.close()
    }
    print("owo-speak headless connected session=\(stack.hello.sessionId) service=\(stack.registration.serviceId) rev=\(stack.registration.registryRev)")
    try stack.dispatcher.serve(on: stack.inboundTransport, pollIntervalMs: 50) {
        if stack.controller.currentState.isListening {
            try? stack.controller.tick()
        }
    }
}

private final class LockedErrorBox: @unchecked Sendable {
    private let lock = NSLock()
    private var error: (any Error)?

    func set(_ error: any Error) { lock.withLock { self.error = error } }
    func get() -> (any Error)? { lock.withLock { error } }
}

private func logStderr(_ message: String) {
    FileHandle.standardError.write(Data("\(message)\n".utf8))
}

private func requestLiveAudioPermissions() {
    switch AVCaptureDevice.authorizationStatus(for: .audio) {
    case .authorized:
        logStderr("owo-speak live-audio: microphone permission granted")
    case .notDetermined:
        AVCaptureDevice.requestAccess(for: .audio) { granted in
            logStderr(granted
                ? "owo-speak live-audio: microphone permission granted"
                : "Warning: owo-speak microphone permission denied. Enable in System Settings -> Privacy & Security -> Microphone.")
        }
    case .denied, .restricted:
        logStderr("Warning: owo-speak microphone permission denied. Enable in System Settings -> Privacy & Security -> Microphone.")
    @unknown default:
        logStderr("Warning: owo-speak microphone permission status unknown.")
    }

    switch SFSpeechRecognizer.authorizationStatus() {
    case .authorized:
        logStderr("owo-speak live-audio: speech recognition permission granted")
    case .notDetermined:
        SFSpeechRecognizer.requestAuthorization { status in
            logStderr(status == .authorized
                ? "owo-speak live-audio: speech recognition permission granted"
                : "Warning: owo-speak speech recognition not authorized (\(status.rawValue)). Enable in System Settings -> Privacy & Security -> Speech Recognition.")
        }
    case .denied, .restricted:
        logStderr("Warning: owo-speak speech recognition denied. Enable in System Settings -> Privacy & Security -> Speech Recognition.")
    @unknown default:
        logStderr("Warning: owo-speak speech recognition status unknown.")
    }

    if AXIsProcessTrusted() {
        logStderr("owo-speak live-audio: accessibility trusted (auto-paste enabled)")
    } else {
        logStderr("owo-speak live-audio: accessibility not granted (clipboard copy fallback active; enable in System Settings -> Privacy & Security -> Accessibility for auto-paste)")
    }
}

private func synthesizeCmdV() {
    // Use `.privateState` so physically held Option/Shift keys cannot bleed into synthetic Cmd+V.
    guard let source = CGEventSource(stateID: .privateState),
          let keyDown = CGEvent(keyboardEventSource: source, virtualKey: 9, keyDown: true),
          let keyUp = CGEvent(keyboardEventSource: source, virtualKey: 9, keyDown: false)
    else {
        return
    }
    keyDown.flags = .maskCommand
    keyUp.flags = .maskCommand
    keyDown.post(tap: .cghidEventTap)
    keyUp.post(tap: .cghidEventTap)
}

private func deliverTranscriptToClipboardAndApp(_ text: String) -> Bool {
    let canAutoPaste = AXIsProcessTrusted()
    DispatchQueue.main.async {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        guard pasteboard.setString(text, forType: .string) else {
            logStderr("Warning: owo-speak failed to copy transcript to clipboard.")
            return
        }
        if canAutoPaste {
            DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(40)) {
                synthesizeCmdV()
            }
        }
    }
    return canAutoPaste
}

@MainActor
private final class LiveHotkeyCoordinator {
    private var machine = LiveHotkeyStateMachine()
    private var pendingStarts = 0
    private var globalMonitor: Any?
    private var localMonitor: Any?

    func syncState(_ state: SpeakState) {
        switch state {
        case .listening:
            machine.syncExternalState(isListening: true)
        case .idle, .transcribing, .done, .error:
            if pendingStarts == 0 {
                machine.syncExternalState(isListening: false)
            }
        }
    }

    func beginStart() {
        pendingStarts += 1
    }

    func finishStart(isListening: Bool) {
        pendingStarts = max(0, pendingStarts - 1)
        if !isListening && pendingStarts == 0 {
            machine.syncExternalState(isListening: false)
        }
    }

    func installMonitors(
        clock: any SpeakClock,
        onAction: @escaping @MainActor (LiveHotkeyAction) -> Void
    ) {
        globalMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.flagsChanged, .keyDown]) { [weak self] event in
            let type = event.type
            let keyCode = event.keyCode
            let flags = event.modifierFlags
            let isRepeat = (type == .keyDown) ? event.isARepeat : false
            MainActor.assumeIsolated {
                guard let self else { return }
                onAction(self.handleEvent(type: type, keyCode: keyCode, modifiers: flags, isRepeat: isRepeat, nowMs: clock.nowMs()))
            }
        }
        localMonitor = NSEvent.addLocalMonitorForEvents(matching: [.flagsChanged, .keyDown]) { [weak self] event in
            let type = event.type
            let keyCode = event.keyCode
            let flags = event.modifierFlags
            let isRepeat = (type == .keyDown) ? event.isARepeat : false
            let consume = MainActor.assumeIsolated { () -> Bool in
                guard let self else { return false }
                let action = self.handleEvent(type: type, keyCode: keyCode, modifiers: flags, isRepeat: isRepeat, nowMs: clock.nowMs())
                onAction(action)
                return type == .keyDown && action != .none
            }
            return consume ? nil : event
        }
    }

    func removeMonitors() {
        if let token = globalMonitor {
            NSEvent.removeMonitor(token)
            globalMonitor = nil
        }
        if let token = localMonitor {
            NSEvent.removeMonitor(token)
            localMonitor = nil
        }
    }

    private func handleEvent(
        type: NSEvent.EventType,
        keyCode: UInt16,
        modifiers: NSEvent.ModifierFlags,
        isRepeat: Bool,
        nowMs: UInt64
    ) -> LiveHotkeyAction {
        switch type {
        case .flagsChanged:
            return machine.handleFlagsChanged(keyCode: keyCode, modifiers: modifiers, nowMs: nowMs)
        case .keyDown:
            return machine.handleKeyDown(keyCode: keyCode, modifiers: modifiers, isRepeat: isRepeat)
        default:
            return .none
        }
    }
}

private func runWindowDaemon(_ opts: SpeakCLIOptions) throws {
    let stack = try buildDaemonStack(opts)
    let controller = stack.controller
    let dispatcher = stack.dispatcher
    let actionQueue = DispatchQueue(label: "dev.owo-workshop.owo-speak.ui-actions")
    let serveGroup = DispatchGroup()
    let serveError = LockedErrorBox()

    MainActor.assumeIsolated {
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)

        if opts.useLiveAudio {
            requestLiveAudioPermissions()
        }

        let panelHost = SpeakPanelHost(
            skin: stack.skinRegistry.currentSkin,
            onCancelTap: {
                actionQueue.async {
                    controller.cancelDictation()
                }
            },
            onStatusTap: {
                actionQueue.async {
                    do {
                        try controller.toggleDictation(activeTarget: "pill:status_badge")
                    } catch {
                        logStderr("Error: owo-speak panel action failed: \(error)")
                    }
                }
            }
        )

        let doneAutoReset = DoneAutoResetScheduler()
        let hotkeyCoordinator = LiveHotkeyCoordinator()

        let executeHotkeyAction: @MainActor (LiveHotkeyAction) -> Void = { action in
            switch action {
            case .none:
                break
            case .startDictation(let trigger):
                hotkeyCoordinator.beginStart()
                actionQueue.async {
                    do {
                        _ = try controller.startDictation(activeTarget: trigger)
                    } catch {
                        logStderr("Error: owo-speak hotkey start failed: \(error)")
                    }
                    let isListening = controller.currentState.isListening
                    DispatchQueue.main.async {
                        MainActor.assumeIsolated {
                            hotkeyCoordinator.finishStart(isListening: isListening)
                        }
                    }
                }
            case .stopDictation:
                actionQueue.async {
                    do {
                        _ = try controller.stopDictation()
                    } catch {
                        logStderr("Error: owo-speak hotkey stop failed: \(error)")
                    }
                }
            case .cancelDictation:
                actionQueue.async {
                    controller.cancelDictation()
                }
            }
        }

        if opts.useLiveAudio {
            controller.onDictationDelivered = { record in
                deliverTranscriptToClipboardAndApp(record.text)
            }
        }

        // Read the locked current state/skin on MainActor so out-of-order background callbacks converge to latest.
        controller.onStateChange = { [weak controller, weak panelHost] _ in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let controller, let panelHost else { return }
                    let latest = controller.currentState
                    panelHost.apply(state: latest)
                    hotkeyCoordinator.syncState(latest)
                    if opts.useLiveAudio {
                        doneAutoReset.handleStateChange(latest) { [weak controller] in
                            guard let controller else { return }
                            actionQueue.async {
                                controller.resetDoneToIdleIfNeeded()
                            }
                        }
                    }
                }
            }
        }
        dispatcher.onSkinChange = { [weak panelHost] _ in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    panelHost?.apply(skin: stack.skinRegistry.currentSkin)
                }
            }
        }

        if opts.useLiveAudio {
            hotkeyCoordinator.installMonitors(clock: controller.clock, onAction: executeHotkeyAction)
            logStderr("owo-speak live-audio: hotkeys armed (hold Right Option, press Option+Space, or click pill)")
        }

        var didStop = false
        let sigintSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        let sigtermSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)

        let stopApp: @MainActor () -> Void = {
            guard !didStop else { return }
            didStop = true
            doneAutoReset.cancel()
            controller.onStateChange = nil
            controller.onDictationDelivered = nil
            dispatcher.onSkinChange = nil
            hotkeyCoordinator.removeMonitors()
            sigintSource.cancel()
            sigtermSource.cancel()
            panelHost.hide()
            stack.inboundTransport.close()
            if app.isRunning {
                app.stop(nil)
                if let wakeup = NSEvent.otherEvent(
                    with: .applicationDefined,
                    location: .zero,
                    modifierFlags: [],
                    timestamp: 0,
                    windowNumber: 0,
                    context: nil,
                    subtype: 0,
                    data1: 0,
                    data2: 0
                ) {
                    app.postEvent(wakeup, atStart: true)
                }
            }
        }

        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)
        sigintSource.setEventHandler {
            MainActor.assumeIsolated { stopApp() }
        }
        sigtermSource.setEventHandler {
            MainActor.assumeIsolated { stopApp() }
        }
        sigintSource.resume()
        sigtermSource.resume()

        panelHost.show()
        print("owo-speak window connected session=\(stack.hello.sessionId) service=\(stack.registration.serviceId) rev=\(stack.registration.registryRev)")

        serveGroup.enter()
        let serveThread = Thread {
            defer { serveGroup.leave() }
            do {
                try dispatcher.serve(on: stack.inboundTransport, pollIntervalMs: 50) {
                    if controller.currentState.isListening {
                        try? controller.tick()
                    }
                }
            } catch {
                serveError.set(error)
                FileHandle.standardError.write(Data("Error: owo-speak window serve loop exited: \(error)\n".utf8))
            }
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    stopApp()
                }
            }
        }
        serveThread.name = "dev.owo-workshop.owo-speak.serve"
        serveThread.start()

        if !didStop {
            app.run()
        }
        stopApp()
    }

    // Drain serveThread and queued UI actions, then cancel active dictation while outboundTransport is still open.
    serveGroup.wait()
    actionQueue.sync {}
    if controller.currentState.isListening {
        controller.cancelDictation()
    }
    stack.outboundTransport.close()

    if let err = serveError.get() {
        throw err
    }
}

do {
    let opts = try SpeakCLIOptions.parse(CommandLine.arguments)
    switch opts.mode {
    case .manifest:
        try runManifest()
    case .doctor:
        runDoctor(fix: opts.doctorFix)
    case .selfCapture:
        try runSelfCapture(opts)
    case .headless:
        try runHeadlessDaemon(opts)
    case .window:
        try runWindowDaemon(opts)
    }
} catch let err as SpeakCLIParseError {
    FileHandle.standardError.write(Data("Error: \(err)\n".utf8))
    exit(2)
} catch {
    FileHandle.standardError.write(Data("Error: owo-speak failed.\nCause: \(error)\nFix: Check permissions, path arguments, or owod availability.\n".utf8))
    exit(1)
}
