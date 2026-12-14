import AppKit
import ApplicationServices
@preconcurrency import AVFoundation
import CoreGraphics
import Darwin
import Foundation
import OwoCtlSwift
import OwoSpeakCore
import OwoSpeakXPC
import SpeakSkin
@preconcurrency import Speech

private func buildDaemonStack(_ opts: SpeakCLIOptions) throws -> SpeakDaemonStack {
    let stack = try SpeakDaemonBootstrap.build(
        options: opts,
        onStatePublishError: { error in
            logStderr("Warning: owo-speak state.publish failed: \(error)")
        },
        onStartupWarning: { message in
            logStderr(message)
        }
    )
    stack.dispatcher.onConfigRefreshError = { error in
        logStderr("Warning: owo-speak failed to refresh config on config.changed: \(error)")
    }
    return stack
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
    let owoHome = SpeakPathPolicy.resolveOWOHome()
    let speakRoot = owoHome
        .appendingPathComponent("products", isDirectory: true)
        .appendingPathComponent("speak", isDirectory: true)
    var ok = true

    do {
        if fix {
            try SpeakPathPolicy.ensureSecureDirectory(speakRoot.path)
            print("OK: vault directory repaired/verified (\(speakRoot.path), mode 0700)")
        } else if FileManager.default.fileExists(atPath: speakRoot.path) {
            try SpeakPathPolicy.verifySecureDirectory(speakRoot.path)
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
        let sockPath = try SpeakPathPolicy.resolveSocketPath()
        if FileManager.default.fileExists(atPath: sockPath) {
            try SpeakPathPolicy.verifySocketFile(sockPath)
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
    let resolvedSkin = opts.skinWasExplicit
        ? opts.skin
        : (opts.biome != nil ? SpeakSkinID.pixelBiome.rawValue : opts.skin)
    let registry = SpeakSkinRegistry(
        initialSkin: resolvedSkin,
        initialBiome: opts.biome,
        initialPalette: opts.palette,
        skinGuard: skinGuard
    )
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
    let resolvedPillMode: SpeakPillPresentationMode
    if let rawMode = opts.pillMode {
        guard let parsed = SpeakPillPresentationMode.resolve(rawMode) else {
            throw SpeakCLIParseError.usage("Unknown --pill-mode '\(rawMode)'")
        }
        resolvedPillMode = parsed
    } else {
        resolvedPillMode = opts.collapsed ? .minimized : .expanded
    }
    let result = try SpeakOffscreenRenderer.capture(
        request: req,
        skin: registry.currentSkin,
        state: sampleState,
        phaseMs: opts.phaseMs,
        mode: resolvedPillMode
    )
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let json = try encoder.encode(result)
    if let text = String(data: json, encoding: .utf8) {
        print(text)
    }
}

private final class DaemonShutdownGate: @unchecked Sendable {
    private let lock = NSLock()
    private let sem = DispatchSemaphore(value: 0)
    private var stopping = false

    var isStopping: Bool { lock.withLock { stopping } }

    func signalStop() {
        let shouldSignal: Bool = lock.withLock {
            guard !stopping else { return false }
            stopping = true
            return true
        }
        if shouldSignal {
            sem.signal()
        }
    }

    /// Waits up to `delayMs` ms, returning `true` immediately if shutdown was requested.
    func waitOrStopped(delayMs: UInt64) -> Bool {
        if isStopping { return true }
        let clampedMs = Int(min(delayMs, UInt64(Int.max / 2)))
        _ = sem.wait(timeout: .now() + .milliseconds(clampedMs))
        return isStopping
    }
}

/// Runs the `owod` serve + `ReconnectMachine` backoff loop until `shutdownGate` signals stop or a
/// terminal `.securityHalted` host-security violation occurs.
private func runOwodReconnectLoop(
    stack: SpeakDaemonStack,
    modeLabel: String,
    shutdownGate: DaemonShutdownGate,
    onIdleTick: (@Sendable () -> Void)? = nil
) {
    let seed = UInt64(max(1, ProcessInfo.processInfo.processIdentifier)) ^ SpeakWallClock.nowUnixMs()
    var reconnect = ReconnectMachine(seed: seed)

    var pendingDelayMs: UInt64?
    if let inbound = stack.inboundSession, let hello = stack.hello, let reg = stack.registration {
        reconnect.onHandshakeComplete()
        print("owo-speak \(modeLabel) connected session=\(hello.sessionId) service=\(reg.serviceId) rev=\(reg.registryRev)")
        serveUntilDisconnect(stack: stack, inbound: inbound, modeLabel: modeLabel, onIdleTick: onIdleTick)
        stack.detachSessions()
        pendingDelayMs = reconnect.onFailure()
    } else {
        print("owo-speak \(modeLabel) standalone mode (owod.sock unavailable; using LKG config encrypt=\(stack.controller.vault.isEncryptionEnabled) skin=\(stack.skinRegistry.currentSkin.id.rawValue))")
        pendingDelayMs = reconnect.onFailure()
    }

    while !shutdownGate.isStopping {
        guard !reconnect.isSecurityHalted else {
            logStderr("Error: owo-speak \(modeLabel) reconnect halted due to security violation (fail-closed).")
            return
        }
        let delayMs = pendingDelayMs ?? reconnect.onFailure()
        pendingDelayMs = nil
        if shutdownGate.waitOrStopped(delayMs: delayMs) {
            return
        }
        do {
            let conn = try stack.reconnectToOwod(machine: &reconnect)
            if shutdownGate.isStopping {
                stack.detachSessions()
                return
            }
            print("owo-speak \(modeLabel) reconnected session=\(conn.hello.sessionId) service=\(conn.registration.serviceId) rev=\(conn.registration.registryRev)")
            serveUntilDisconnect(stack: stack, inbound: conn.inbound, modeLabel: modeLabel, onIdleTick: onIdleTick)
            stack.detachSessions()
            pendingDelayMs = reconnect.onFailure()
        } catch let err as OwoCtlError {
            if reconnect.isSecurityHalted {
                logStderr("Error: owo-speak \(modeLabel) reconnect halted fail-closed: \(err)")
                return
            }
            if case .waitingBackoff(_, let nextDelay) = reconnect.state {
                pendingDelayMs = nextDelay
            }
            if !shutdownGate.isStopping {
                logStderr("Warning: owo-speak \(modeLabel) reconnect attempt \(reconnect.attempt) failed: \(err)")
            }
        } catch {
            if case .waitingBackoff(_, let nextDelay) = reconnect.state {
                pendingDelayMs = nextDelay
            }
            if !shutdownGate.isStopping {
                logStderr("Warning: owo-speak \(modeLabel) reconnect attempt \(reconnect.attempt) failed: \(error)")
            }
        }
    }
}

private func serveUntilDisconnect(
    stack: SpeakDaemonStack,
    inbound: OwoSpeakCtlSession<UnixSocketStream>,
    modeLabel: String,
    onIdleTick: (@Sendable () -> Void)?
) {
    do {
        try stack.dispatcher.serve(on: inbound, pollIntervalMs: 50, onIdleTick: onIdleTick)
    } catch {
        logStderr("Warning: owo-speak \(modeLabel) serve loop disconnected: \(error)")
    }
}

private func runHeadlessDaemon(_ opts: SpeakCLIOptions) throws {
    // Headless CLI daemon avoids initializing NSApplication/WindowServer so it works cleanly over SSH and LaunchAgents.
    let stack = try buildDaemonStack(opts)
    defer { stack.close() }

    let shutdownGate = DaemonShutdownGate()
    let sigQueue = DispatchQueue(label: "dev.owo-workshop.owo-speak.headless-signals")
    let sigintSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: sigQueue)
    let sigtermSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: sigQueue)
    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    let triggerStop: @Sendable () -> Void = {
        shutdownGate.signalStop()
        stack.inboundSession?.close()
    }
    sigintSource.setEventHandler(handler: triggerStop)
    sigtermSource.setEventHandler(handler: triggerStop)
    sigintSource.resume()
    sigtermSource.resume()
    defer {
        sigintSource.cancel()
        sigtermSource.cancel()
    }

    runOwodReconnectLoop(stack: stack, modeLabel: "headless", shutdownGate: shutdownGate) {
        if stack.controller.currentState.isListening {
            do {
                try stack.controller.tick()
            } catch {
                logStderr("Error: owo-speak headless tick failed: \(error)")
            }
        }
    }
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

private func deliverTranscriptToClipboardAndApp(_ text: String, autoPaste: Bool) -> Bool {
    let shouldAutoPaste = autoPaste && AXIsProcessTrusted()
    DispatchQueue.main.async {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        guard pasteboard.setString(text, forType: .string) else {
            logStderr("Warning: owo-speak failed to copy transcript to clipboard.")
            return
        }
        if shouldAutoPaste {
            DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(40)) {
                synthesizeCmdV()
            }
        }
    }
    return shouldAutoPaste
}

private func makeWindowTickTimer(
    queue: DispatchQueue,
    controller: SpeakController
) -> DispatchSourceTimer {
    SpeakDetachedDispatch.makeRepeatingTimer(on: queue, intervalMs: 50) {
        if controller.currentState.isListening {
            do {
                try controller.tick()
            } catch {
                logStderr("Error: owo-speak window tick failed: \(error)")
            }
        }
    }
}

private func startWindowServeThread(
    stack: SpeakDaemonStack,
    shutdownGate: DaemonShutdownGate,
    serveGroup: DispatchGroup
) {
    serveGroup.enter()
    SpeakDetachedDispatch.startThread(name: "dev.owo-workshop.owo-speak.serve") {
        defer { serveGroup.leave() }
        runOwodReconnectLoop(stack: stack, modeLabel: "window", shutdownGate: shutdownGate)
    }
}

private func enqueueCancelDictation(on queue: DispatchQueue, controller: SpeakController) {
    SpeakDetachedDispatch.async(on: queue) {
        controller.cancelDictation()
    }
}

private func enqueueToggleDictation(
    on queue: DispatchQueue,
    controller: SpeakController,
    language: String,
    activeTarget: String = "pill:status_badge"
) {
    SpeakDetachedDispatch.async(on: queue) {
        do {
            _ = try controller.toggleDictationWithOutcome(activeTarget: activeTarget, language: language)
        } catch {
            logStderr("Error: owo-speak panel action failed: \(error)")
        }
    }
}

private func enqueueToggleMeeting(
    on queue: DispatchQueue,
    controller: SpeakController,
    language: String
) {
    SpeakDetachedDispatch.async(on: queue) {
        do {
            if controller.currentMeeting != nil {
                _ = try controller.stopMeeting()
            } else {
                _ = try controller.startMeeting(title: "Local Meeting", language: language)
            }
        } catch {
            logStderr("Error: owo-speak meeting action failed: \(error)")
        }
    }
}

private func enqueueStartMeetingIfIdle(
    on queue: DispatchQueue,
    controller: SpeakController,
    language: String
) {
    SpeakDetachedDispatch.async(on: queue) {
        guard controller.currentMeeting == nil, !controller.currentState.isListening else { return }
        do {
            _ = try controller.startMeeting(title: "Local Meeting", language: language)
        } catch {
            logStderr("Error: owo-speak pill start meeting failed: \(error)")
        }
    }
}

private func enqueueStartDictationIfIdle(
    on queue: DispatchQueue,
    controller: SpeakController,
    language: String,
    activeTarget: String
) {
    SpeakDetachedDispatch.async(on: queue) {
        guard !controller.currentState.isListening else { return }
        do {
            _ = try controller.startDictation(activeTarget: activeTarget, language: language)
        } catch {
            logStderr("Error: owo-speak pill start dictation failed: \(error)")
        }
    }
}

private func enqueueStartDictation(
    on queue: DispatchQueue,
    controller: SpeakController,
    trigger: String,
    language: String,
    onFinished: @escaping @MainActor @Sendable (Bool) -> Void
) {
    SpeakDetachedDispatch.async(on: queue) {
        do {
            _ = try controller.startDictation(activeTarget: trigger, language: language)
        } catch {
            logStderr("Error: owo-speak hotkey start failed: \(error)")
        }
        let isListening = controller.currentState.isListening
        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                onFinished(isListening)
            }
        }
    }
}

private func enqueueStopDictation(on queue: DispatchQueue, controller: SpeakController) {
    SpeakDetachedDispatch.async(on: queue) {
        do {
            _ = try controller.stopDictation()
        } catch {
            logStderr("Error: owo-speak hotkey stop failed: \(error)")
        }
    }
}

private func enqueueResetDoneToIdle(on queue: DispatchQueue, controller: SpeakController) {
    SpeakDetachedDispatch.async(on: queue) {
        controller.resetDoneToIdleIfNeeded()
    }
}

private func makeDictationDeliveryHandler(dispatcher: SpeakServiceDispatcher) -> @Sendable (SpeakRecord) -> Bool {
    { record in
        deliverTranscriptToClipboardAndApp(record.text, autoPaste: dispatcher.latestConfig.autoPaste)
    }
}

private func runWindowDaemon(_ opts: SpeakCLIOptions) throws {
    let stack = try buildDaemonStack(opts)
    let controller = stack.controller
    let dispatcher = stack.dispatcher
    let actionQueue = DispatchQueue(label: "dev.owo-workshop.owo-speak.ui-actions")
    let serveGroup = DispatchGroup()
    let shutdownGate = DaemonShutdownGate()

    MainActor.assumeIsolated {
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        app.applicationIconImage = SpeakAppIcon.resolveApplicationIcon()

        if opts.useLiveAudio {
            requestLiveAudioPermissions()
        }

        let panelHost = SpeakPanelHost(
            skin: stack.skinRegistry.currentSkin,
            position: SpeakPanelPosition.resolve(stack.initialConfig.panelPosition),
            onCancelTap: {
                enqueueCancelDictation(on: actionQueue, controller: controller)
            },
            onStatusTap: {
                enqueueToggleDictation(
                    on: actionQueue,
                    controller: controller,
                    language: dispatcher.latestConfig.language
                )
            },
            onStartDictation: {
                enqueueStartDictationIfIdle(
                    on: actionQueue,
                    controller: controller,
                    language: dispatcher.latestConfig.language,
                    activeTarget: "pill:hover_dictate"
                )
            },
            onStartMeeting: {
                enqueueStartMeetingIfIdle(
                    on: actionQueue,
                    controller: controller,
                    language: dispatcher.latestConfig.language
                )
            }
        )

        let skinRegistry = stack.skinRegistry
        let cameraBridge = HostCameraBridge(
            skinGuard: skinRegistry.skinGuard,
            onWarning: logStderr
        )
        let pushCameraOverlayState: @Sendable () -> Void = { [weak controller, weak dispatcher, weak cameraBridge] in
            guard let controller, let dispatcher, let cameraBridge else { return }
            let cfg = dispatcher.latestConfig
            let state = CameraOverlayState.from(
                speakState: controller.currentState,
                activeMeeting: controller.currentMeeting,
                enabled: cfg.cameraOverlay,
                skin: skinRegistry.currentSkin.id.rawValue,
                biome: skinRegistry.currentBiome.rawValue,
                palette: skinRegistry.currentPalette.rawValue,
                reduceMotion: skinRegistry.isReduceMotionEnabled,
                nativeMinimalOnly: skinRegistry.isNativeMinimalOnlyEnforced
            )
            cameraBridge.updateOverlayState(state)
        }
        pushCameraOverlayState()

        let studioViewModel = SpeakStudioViewModel(
            vault: controller.vault,
            skin: stack.skinRegistry.currentSkin,
            config: dispatcher.latestConfig,
            isNativeMinimalOnlyEnforced: stack.skinRegistry.isNativeMinimalOnlyEnforced,
            cameraExtensionStatusProvider: {
                cameraBridge.currentExtensionStatus()
            },
            onVaultMutated: {
                SpeakDetachedDispatch.async(on: actionQueue) {
                    controller.republishCurrentState()
                }
            },
            onToggleDictation: {
                enqueueToggleDictation(
                    on: actionQueue,
                    controller: controller,
                    language: dispatcher.latestConfig.language,
                    activeTarget: "studio:dock_dictation"
                )
            },
            onToggleMeeting: {
                enqueueToggleMeeting(
                    on: actionQueue,
                    controller: controller,
                    language: dispatcher.latestConfig.language
                )
            },
            onUpdateSetting: { key, value in
                try dispatcher.applyLocalUserSetting(key: key, value: value)
            },
            onCameraOverlayAction: {
                cameraBridge.handleStudioAction()
            }
        )
        let studioController = SpeakStudioWindowController(viewModel: studioViewModel)
        cameraBridge.onStatusChanged = { [weak studioController] in
            studioController?.refreshCameraExtensionStatus()
        }

        var quitHandler: (@MainActor () -> Void)?
        let statusItemController = SpeakStatusItemController(
            skin: stack.skinRegistry.currentSkin,
            onToggleStudioWindow: {
                studioController.toggle()
            },
            onOpenStudioWindow: {
                studioController.open()
            },
            onToggleDictation: {
                enqueueToggleDictation(
                    on: actionQueue,
                    controller: controller,
                    language: dispatcher.latestConfig.language,
                    activeTarget: "menubar:dictation"
                )
            },
            onToggleMeeting: {
                enqueueToggleMeeting(
                    on: actionQueue,
                    controller: controller,
                    language: dispatcher.latestConfig.language
                )
            },
            onQuit: {
                quitHandler?()
            }
        )

        let doneAutoReset = DoneAutoResetScheduler()
        let hotkeyMonitor = LiveHotkeyMonitor()

        let executeHotkeyAction: @MainActor (LiveHotkeyAction) -> Void = { action in
            switch action {
            case .none:
                break
            case .startDictation(let trigger):
                hotkeyMonitor.beginStart()
                enqueueStartDictation(
                    on: actionQueue,
                    controller: controller,
                    trigger: trigger,
                    language: dispatcher.latestConfig.language
                ) { isListening in
                    hotkeyMonitor.finishStart(isListening: isListening)
                }
            case .stopDictation:
                enqueueStopDictation(on: actionQueue, controller: controller)
            case .cancelDictation:
                enqueueCancelDictation(on: actionQueue, controller: controller)
            }
        }

        if opts.useLiveAudio {
            controller.onDictationDelivered = makeDictationDeliveryHandler(dispatcher: dispatcher)
        }

        // Read the locked current state/skin on MainActor so out-of-order background callbacks converge to latest.
        controller.onStateChange = SpeakDetachedDispatch.bridgeToMainActor { [weak controller, weak panelHost, weak statusItemController, weak studioController] in
            guard let controller else { return }
            let latest = controller.currentState
            let meeting = controller.currentMeeting
            panelHost?.apply(state: latest, isMeetingActive: meeting != nil)
            statusItemController?.apply(state: latest, activeMeeting: meeting)
            studioController?.apply(state: latest, activeMeeting: meeting)
            pushCameraOverlayState()
            hotkeyMonitor.syncState(latest)
            if opts.useLiveAudio {
                doneAutoReset.handleStateChange(latest) { [weak controller] in
                    guard let controller else { return }
                    enqueueResetDoneToIdle(on: actionQueue, controller: controller)
                }
            }
        }
        dispatcher.onSkinChange = SpeakDetachedDispatch.bridgeToMainActor { [weak panelHost, weak statusItemController, weak studioController] in
            let latestSkin = stack.skinRegistry.currentSkin
            panelHost?.apply(skin: latestSkin)
            statusItemController?.apply(skin: latestSkin)
            studioController?.apply(skin: latestSkin)
            pushCameraOverlayState()
        }
        dispatcher.onConfigApplied = SpeakDetachedDispatch.bridgeToMainActor { [weak panelHost, weak studioController] in
            let latestConfig = dispatcher.latestConfig
            if let panelHost {
                let nextPosition = SpeakPanelPosition.resolve(latestConfig.panelPosition)
                if panelHost.appliedPosition != nextPosition {
                    panelHost.applyPosition(nextPosition)
                }
            }
            studioController?.apply(
                config: latestConfig,
                isNativeMinimalOnlyEnforced: stack.skinRegistry.isNativeMinimalOnlyEnforced
            )
            pushCameraOverlayState()
        }
        dispatcher.onPanelOpen = SpeakDetachedDispatch.bridgeToMainActorValue { [weak studioController] tab in
            studioController?.open(tab: tab)
        }
        dispatcher.onPanelClose = SpeakDetachedDispatch.bridgeToMainActor { [weak studioController] in
            studioController?.close()
        }

        if opts.useLiveAudio {
            let usingTap = hotkeyMonitor.start(
                clock: controller.clock,
                onAction: executeHotkeyAction,
                onFallbackWarning: { msg in logStderr(msg) }
            )
            let backend = usingTap ? "CGEventTap" : "NSEvent fallback"
            logStderr("owo-speak live-audio: hotkeys armed via \(backend) (⌘O / double-tap ⌘O, hold Fn, Esc cancel, or click pill)")
        }

        var didStop = false
        let sigintSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        let sigtermSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        let tickTimer = makeWindowTickTimer(queue: actionQueue, controller: controller)

        let stopApp: @MainActor () -> Void = {
            guard !didStop else { return }
            didStop = true
            shutdownGate.signalStop()
            tickTimer.cancel()
            doneAutoReset.cancel()
            controller.onStateChange = nil
            controller.onDictationDelivered = nil
            dispatcher.onSkinChange = nil
            dispatcher.onConfigApplied = nil
            dispatcher.onPanelOpen = nil
            dispatcher.onPanelClose = nil
            cameraBridge.onStatusChanged = nil
            cameraBridge.stop()
            hotkeyMonitor.stop()
            sigintSource.cancel()
            sigtermSource.cancel()
            studioController.close()
            statusItemController.remove()
            panelHost.hide()
            stack.inboundSession?.close()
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
        quitHandler = stopApp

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
        startWindowServeThread(stack: stack, shutdownGate: shutdownGate, serveGroup: serveGroup)

        if !didStop {
            app.run()
        }
        stopApp()
    }

    // Drain serveThread and queued UI actions, then cancel active dictation before closing outbound sessions.
    serveGroup.wait()
    actionQueue.sync {}
    if controller.currentState.isListening {
        controller.cancelDictation()
    }
    stack.close()
}

// Defense-in-depth: ignore SIGPIPE so closed Unix sockets return EPIPE instead of terminating the app.
Darwin.signal(SIGPIPE, SIG_IGN)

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
