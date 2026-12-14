import AppKit
import CoreGraphics
import Darwin
import Foundation
import OwoSpeakCore

/// Smooth exponential attack/release envelope for live 8-band microphone waveform bars.
public struct WaveformBandSmoother: Sendable, Equatable {
    public let attack: Float
    public let release: Float
    public private(set) var bands: [Float]

    public init(attack: Float = 0.55, release: Float = 0.18) {
        self.attack = min(max(attack, 0.01), 1.0)
        self.release = min(max(release, 0.01), 1.0)
        self.bands = [Float](repeating: 0.0, count: 8)
    }

    @discardableResult
    public mutating func step(toward target: [Float]) -> [Float] {
        let normalized = SpeakState.normalizedBands(target)
        for idx in 0..<8 {
            let t = normalized[idx]
            let cur = bands[idx]
            let alpha = t >= cur ? attack : release
            bands[idx] = cur + (t - cur) * alpha
        }
        return bands
    }

    public mutating func snap(to target: [Float]) {
        bands = SpeakState.normalizedBands(target)
    }

    public mutating func reset() {
        bands = [Float](repeating: 0.0, count: 8)
    }
}

/// Owns a main-queue `DispatchSourceTimer` and cancels it automatically on deallocation.
private final class MainAnimationTimerBox: @unchecked Sendable {
    let intervalMs: Int
    private let timer: DispatchSourceTimer

    init(intervalMs: Int, handler: @escaping @MainActor @Sendable () -> Void) {
        self.intervalMs = intervalMs
        self.timer = SpeakDetachedDispatch.makeMainRepeatingTimer(intervalMs: intervalMs, handler: handler)
    }

    func cancel() {
        timer.cancel()
    }

    deinit {
        timer.cancel()
    }
}

/// Adapter A (Live Display): floating non-activating `NSPanel` host bound strictly to `SpeakSkin` + `SpeakState`.
///
/// Zero coupling to ASR, XPC, audio capture, or vault modules — communicates back only via action closures.
@MainActor
public final class SpeakPanelHost {
    public static let activeFrameIntervalMs = 33
    public static let idleFrameIntervalMs = 166

    private let panel: NSPanel
    private let vibrancyView: NSVisualEffectView
    private let canvasView: SpeakSkinCanvasView
    private let layout: SpeakSkinLayout
    private var currentSkin: any SpeakSkin
    private var currentState: SpeakState = .idle
    private var isVisible = false
    private var animationStartNs: UInt64 = Darwin.clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
    private var animationTimer: MainAnimationTimerBox?
    private var waveformSmoother = WaveformBandSmoother()
    private var targetListeningBands: [Float] = [Float](repeating: 0.0, count: 8)

    public var onCancelTap: @MainActor () -> Void
    public var onStatusTap: @MainActor () -> Void

    public var appliedSkinID: SpeakSkinID { currentSkin.id }
    public var appliedState: SpeakState { currentState }
    public var vibrancyFrame: NSRect { vibrancyView.frame }
    public var vibrancyCornerRadius: CGFloat { vibrancyView.layer?.cornerRadius ?? 0.0 }
    public var isAnimationTimerRunning: Bool { animationTimer != nil }
    public var activeAnimationIntervalMs: Int? { animationTimer?.intervalMs }
    public var displayedWaveformBands: [Float] { waveformSmoother.bands }

    /// Computes a cleanly centered frame near the top edge of `visibleFrame` (clamped inside `visibleFrame`).
    public static func topCenterFrame(
        for layout: SpeakSkinLayout,
        in visibleFrame: NSRect,
        topMargin: CGFloat = 24.0
    ) -> NSRect {
        let x = (visibleFrame.midX - layout.width / 2.0).rounded()
        let maxY = visibleFrame.maxY - layout.height
        let minY = visibleFrame.minY
        let y = max(minY, min(maxY, maxY - topMargin)).rounded()
        return NSRect(x: x, y: y, width: layout.width, height: layout.height)
    }

    public init(
        skin: any SpeakSkin,
        layout: SpeakSkinLayout = SpeakSkinLayout(),
        onCancelTap: @escaping @MainActor () -> Void = {},
        onStatusTap: @escaping @MainActor () -> Void = {}
    ) {
        self.currentSkin = skin
        self.layout = layout
        self.onCancelTap = onCancelTap
        self.onStatusTap = onStatusTap

        let localBounds = NSRect(x: 0, y: 0, width: layout.width, height: layout.height)
        let initialFrame: NSRect
        if let visibleFrame = (NSScreen.main ?? NSScreen.screens.first)?.visibleFrame {
            initialFrame = Self.topCenterFrame(for: layout, in: visibleFrame)
        } else {
            initialFrame = localBounds
        }
        let panel = NSPanel(
            contentRect: initialFrame,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: true
        )
        panel.level = .floating
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.isReleasedWhenClosed = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        let pill = layout.pillContainer
        let pillFrame = NSRect(
            x: pill.x,
            y: layout.height - pill.y - pill.height,
            width: pill.width,
            height: pill.height
        )
        let vibrancy = NSVisualEffectView(frame: pillFrame)
        vibrancy.material = .hudWindow
        vibrancy.blendingMode = .behindWindow
        vibrancy.state = .active
        vibrancy.wantsLayer = true
        vibrancy.layer?.cornerRadius = CGFloat(pill.height / 2.0)
        vibrancy.layer?.masksToBounds = true
        vibrancy.appearance = NSAppearance(named: skin.isLightAppearance ? .aqua : .darkAqua)
        vibrancy.isHidden = !skin.prefersVibrancy

        let canvas = SpeakSkinCanvasView(frame: localBounds, layout: layout)
        canvas.wantsLayer = true
        canvas.layer?.backgroundColor = NSColor.clear.cgColor
        canvas.update(skin: skin, state: .idle, phaseMs: 0)

        let root = NSView(frame: localBounds)
        root.wantsLayer = true
        root.addSubview(vibrancy)
        root.addSubview(canvas)
        panel.contentView = root

        self.panel = panel
        self.vibrancyView = vibrancy
        self.canvasView = canvas
        canvas.onCancelTap = { [weak self] in self?.onCancelTap() }
        canvas.onStatusTap = { [weak self] in self?.onStatusTap() }
    }

    public func positionTopCenter(on screen: NSScreen? = NSScreen.main ?? NSScreen.screens.first) {
        guard let visibleFrame = screen?.visibleFrame else { return }
        panel.setFrame(Self.topCenterFrame(for: layout, in: visibleFrame), display: false)
    }

    public func apply(skin: any SpeakSkin) {
        let previousSkinID = currentSkin.id
        let previousVibrancy = currentSkin.prefersVibrancy
        let previousLight = currentSkin.isLightAppearance
        currentSkin = skin
        vibrancyView.isHidden = !skin.prefersVibrancy
        if skin.isLightAppearance != previousLight {
            vibrancyView.appearance = NSAppearance(named: skin.isLightAppearance ? .aqua : .darkAqua)
        }
        if skin.id != previousSkinID || skin.prefersVibrancy != previousVibrancy {
            panel.invalidateShadow()
        }
        if skin.reduceMotion {
            waveformSmoother.snap(to: targetListeningBands)
        }
        syncAnimationTimer()
        redrawCurrentFrame()
    }

    public func apply(state: SpeakState) {
        currentState = state
        if case .listening(let rmsBands, _, _) = state {
            targetListeningBands = SpeakState.normalizedBands(rmsBands)
            if currentSkin.reduceMotion {
                waveformSmoother.snap(to: targetListeningBands)
            } else {
                waveformSmoother.step(toward: targetListeningBands)
            }
        } else {
            targetListeningBands = [Float](repeating: 0.0, count: 8)
            waveformSmoother.reset()
        }
        syncAnimationTimer()
        redrawCurrentFrame()
    }

    public func show() {
        isVisible = true
        animationStartNs = Darwin.clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        panel.orderFrontRegardless()
        syncAnimationTimer()
        redrawCurrentFrame()
    }

    public func hide() {
        isVisible = false
        stopAnimationTimer()
        panel.orderOut(nil)
    }

    private func desiredIntervalMs() -> Int? {
        guard isVisible, !currentSkin.reduceMotion else { return nil }
        switch currentState {
        case .idle:
            return Self.idleFrameIntervalMs
        case .listening, .transcribing, .done, .error:
            return Self.activeFrameIntervalMs
        }
    }

    private func syncAnimationTimer() {
        guard let desired = desiredIntervalMs() else {
            stopAnimationTimer()
            return
        }
        if animationTimer?.intervalMs == desired {
            return
        }
        stopAnimationTimer()
        animationTimer = MainAnimationTimerBox(intervalMs: desired) { [weak self] in
            self?.handleAnimationTick()
        }
    }

    private func stopAnimationTimer() {
        animationTimer?.cancel()
        animationTimer = nil
    }

    private func handleAnimationTick() {
        guard isVisible, !currentSkin.reduceMotion else {
            stopAnimationTimer()
            return
        }
        if case .listening = currentState {
            waveformSmoother.step(toward: targetListeningBands)
        }
        redrawCurrentFrame()
    }

    private func currentPhaseMs() -> UInt64 {
        guard !currentSkin.reduceMotion else { return 0 }
        let nowNs = Darwin.clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        return nowNs >= animationStartNs ? ((nowNs - animationStartNs) / 1_000_000) : 0
    }

    private func renderStateForDisplay() -> SpeakState {
        if case .listening(_, let elapsedMs, let activeTarget) = currentState {
            return .listening(rmsBands: waveformSmoother.bands, elapsedMs: elapsedMs, activeTarget: activeTarget)
        }
        return currentState
    }

    private func redrawCurrentFrame() {
        canvasView.update(skin: currentSkin, state: renderStateForDisplay(), phaseMs: currentPhaseMs())
    }
}

@MainActor
private final class SpeakSkinCanvasView: NSView {
    private let layout: SpeakSkinLayout
    var onCancelTap: @MainActor () -> Void = {}
    var onStatusTap: @MainActor () -> Void = {}
    private var primitives: [SpeakDrawPrimitive] = []

    init(frame: NSRect, layout: SpeakSkinLayout) {
        self.layout = layout
        super.init(frame: frame)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        return nil
    }

    override var isFlipped: Bool { true }

    func update(skin: any SpeakSkin, state: SpeakState, phaseMs: UInt64) {
        self.primitives = skin.renderPrimitives(state: state, layout: layout, phaseMs: phaseMs)
        needsDisplay = true
    }

    override func draw(_ dirtyRect: NSRect) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        SpeakOffscreenRenderer.draw(primitives: primitives, in: ctx)
    }

    override func mouseDown(with event: NSEvent) {
        let pt = convert(event.locationInWindow, from: nil)
        guard let hit = layout.hitTest(x: Double(pt.x), y: Double(pt.y)) else { return }
        if hit.id == "cancel_button" {
            onCancelTap()
        } else if hit.id == "status_badge" || hit.id == "pill_container" {
            onStatusTap()
        }
    }
}

/// Action emitted by `LiveHotkeyStateMachine` for global/local keyboard dictation triggers.
public enum LiveHotkeyAction: Sendable, Equatable {
    case none
    case startDictation(trigger: String)
    case stopDictation
    case cancelDictation
}

/// Decision emitted for a `keyDown` event, pairing the controller action with whether `CGEventTap` must swallow the event.
public struct LiveHotkeyDecision: Sendable, Equatable {
    public let action: LiveHotkeyAction
    public let shouldConsume: Bool

    public init(action: LiveHotkeyAction, shouldConsume: Bool) {
        self.action = action
        self.shouldConsume = shouldConsume
    }
}

/// Pure, testable push-to-talk (`Fn` hold), toggle/double-tap hands-free (`⌘O`), and `Esc` cancel state machine.
public struct LiveHotkeyStateMachine: Sendable, Equatable {
    public static let fnKeyCode: UInt16 = 63
    public static let oKeyCode: UInt16 = 31
    public static let escKeyCode: UInt16 = 53
    public static let defaultMinHoldDurationMs: UInt64 = 180
    public static let defaultDoubleTapWindowMs: UInt64 = 350
    private static let relevantModifiers: NSEvent.ModifierFlags = [.function, .option, .command, .control, .shift]

    private enum Mode: Sendable, Equatable {
        case idle
        case holdFn(pressedAtMs: UInt64)
        case cmdOToggle(startedAtMs: UInt64?, lockedHandsFree: Bool)
    }

    public let minHoldDurationMs: UInt64
    public let doubleTapWindowMs: UInt64
    private var mode: Mode = .idle

    public init(
        minHoldDurationMs: UInt64 = LiveHotkeyStateMachine.defaultMinHoldDurationMs,
        doubleTapWindowMs: UInt64 = LiveHotkeyStateMachine.defaultDoubleTapWindowMs
    ) {
        self.minHoldDurationMs = minHoldDurationMs
        self.doubleTapWindowMs = doubleTapWindowMs
    }

    public var isLockedHandsFree: Bool {
        if case .cmdOToggle(_, let locked) = mode {
            return locked
        }
        return false
    }

    /// Maps `CGEventFlags` onto the `NSEvent.ModifierFlags` bits evaluated by `LiveHotkeyStateMachine`.
    public static func modifierFlags(from cgFlags: CGEventFlags) -> NSEvent.ModifierFlags {
        var flags: NSEvent.ModifierFlags = []
        if cgFlags.contains(.maskCommand) { flags.insert(.command) }
        if cgFlags.contains(.maskShift) { flags.insert(.shift) }
        if cgFlags.contains(.maskAlternate) { flags.insert(.option) }
        if cgFlags.contains(.maskControl) { flags.insert(.control) }
        if cgFlags.contains(.maskSecondaryFn) { flags.insert(.function) }
        return flags
    }

    public mutating func reset() {
        mode = .idle
    }

    public mutating func syncExternalState(isListening: Bool) {
        if isListening {
            if mode == .idle {
                mode = .cmdOToggle(startedAtMs: nil, lockedHandsFree: true)
            }
        } else {
            mode = .idle
        }
    }

    public mutating func handleFlagsChanged(
        keyCode: UInt16,
        modifiers: NSEvent.ModifierFlags,
        nowMs: UInt64
    ) -> LiveHotkeyAction {
        let masked = modifiers.intersection(Self.relevantModifiers)
        // Check `.function` release before keyCode so overlapping modifier events never wedge hold mode.
        if !masked.contains(.function), case .holdFn(let pressedAtMs) = mode {
            mode = .idle
            let heldMs = nowMs >= pressedAtMs ? (nowMs - pressedAtMs) : 0
            return heldMs < minHoldDurationMs ? .cancelDictation : .stopDictation
        }
        guard keyCode == Self.fnKeyCode else { return .none }
        if masked == .function, mode == .idle {
            mode = .holdFn(pressedAtMs: nowMs)
            return .startDictation(trigger: "hotkey:fn_hold")
        }
        return .none
    }

    public mutating func evaluateKeyDown(
        keyCode: UInt16,
        modifiers: NSEvent.ModifierFlags,
        isRepeat: Bool,
        nowMs: UInt64
    ) -> LiveHotkeyDecision {
        let masked = modifiers.intersection(Self.relevantModifiers)

        // Esc cancels active dictation without pasting (only intercepted while listening).
        if keyCode == Self.escKeyCode && masked.isEmpty {
            guard mode != .idle else {
                return LiveHotkeyDecision(action: .none, shouldConsume: false)
            }
            if isRepeat {
                return LiveHotkeyDecision(action: .none, shouldConsume: true)
            }
            mode = .idle
            return LiveHotkeyDecision(action: .cancelDictation, shouldConsume: true)
        }

        // Strict ⌘O interception: plain 'o' and multi-modifier chords (⌘⇧O, ⌘⌥O, etc.) always pass through.
        let isHoldingFn: Bool
        if case .holdFn = mode { isHoldingFn = true } else { isHoldingFn = false }
        let isCmdO = (keyCode == Self.oKeyCode) && (masked == .command || (isHoldingFn && masked == [.command, .function]))
        guard isCmdO else {
            return LiveHotkeyDecision(action: .none, shouldConsume: false)
        }

        // Always swallow ⌘O (including repeats and double-tap lock) so the focused app never triggers File->Open.
        guard !isRepeat else {
            return LiveHotkeyDecision(action: .none, shouldConsume: true)
        }

        switch mode {
        case .idle:
            mode = .cmdOToggle(startedAtMs: nowMs, lockedHandsFree: false)
            return LiveHotkeyDecision(action: .startDictation(trigger: "hotkey:cmd_o"), shouldConsume: true)
        case .holdFn:
            // Promote to hands-free locked toggle so releasing Fn does not cut off dictation.
            mode = .cmdOToggle(startedAtMs: nowMs, lockedHandsFree: true)
            return LiveHotkeyDecision(action: .none, shouldConsume: true)
        case .cmdOToggle(let startedAtMs, let lockedHandsFree):
            // 2nd ⌘O (or 2nd O while holding ⌘) within doubleTapWindowMs locks hands-free instead of immediately stopping.
            if !lockedHandsFree,
               let startMs = startedAtMs,
               nowMs >= startMs,
               (nowMs - startMs) <= doubleTapWindowMs
            {
                mode = .cmdOToggle(startedAtMs: startMs, lockedHandsFree: true)
                return LiveHotkeyDecision(action: .none, shouldConsume: true)
            }
            mode = .idle
            return LiveHotkeyDecision(action: .stopDictation, shouldConsume: true)
        }
    }

    public mutating func handleKeyDown(
        keyCode: UInt16,
        modifiers: NSEvent.ModifierFlags,
        isRepeat: Bool,
        nowMs: UInt64 = 0
    ) -> LiveHotkeyAction {
        evaluateKeyDown(keyCode: keyCode, modifiers: modifiers, isRepeat: isRepeat, nowMs: nowMs).action
    }
}

/// Active global hotkey monitor backed by `CGEventTap` (swallowing `⌘O` and active `Esc` before focused apps see them),
/// with automatic graceful fallback to `NSEvent` global/local monitors when `CGEventTap` cannot be created.
@MainActor
public final class LiveHotkeyMonitor {
    private final class TapCallbackBox {
        weak var monitor: LiveHotkeyMonitor?
        var tapPort: CFMachPort?

        init(monitor: LiveHotkeyMonitor) {
            self.monitor = monitor
        }
    }

    private var machine = LiveHotkeyStateMachine()
    private var pendingStarts = 0
    private var clock: (any SpeakClock)?
    private var onAction: (@MainActor (LiveHotkeyAction) -> Void)?

    private var tapPort: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var retainedBox: Unmanaged<TapCallbackBox>?

    private var globalMonitor: Any?
    private var localMonitor: Any?

    public private(set) var isUsingEventTap = false

    public init() {}

    public func syncState(_ state: SpeakState) {
        switch state {
        case .listening:
            machine.syncExternalState(isListening: true)
        case .idle, .transcribing, .done, .error:
            if pendingStarts == 0 {
                machine.syncExternalState(isListening: false)
            }
        }
    }

    public func beginStart() {
        pendingStarts += 1
    }

    public func finishStart(isListening: Bool) {
        pendingStarts = max(0, pendingStarts - 1)
        if !isListening && pendingStarts == 0 {
            machine.syncExternalState(isListening: false)
        }
    }

    @discardableResult
    public func start(
        clock: any SpeakClock,
        onAction: @escaping @MainActor (LiveHotkeyAction) -> Void,
        onFallbackWarning: ((String) -> Void)? = nil
    ) -> Bool {
        stop()
        self.clock = clock
        self.onAction = onAction

        if installCGEventTap() {
            isUsingEventTap = true
            return true
        }

        isUsingEventTap = false
        onFallbackWarning?(
            "Warning: CGEventTap unavailable (grant Accessibility permission to swallow ⌘O); falling back to NSEvent monitor."
        )
        installNSEventFallbackMonitors()
        return false
    }

    public func stop() {
        if let port = tapPort {
            CGEvent.tapEnable(tap: port, enable: false)
            CFMachPortInvalidate(port)
            tapPort = nil
        }
        if let source = runLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes)
            runLoopSource = nil
        }
        if let boxRef = retainedBox {
            retainedBox = nil
            boxRef.release()
        }
        if let token = globalMonitor {
            NSEvent.removeMonitor(token)
            globalMonitor = nil
        }
        if let token = localMonitor {
            NSEvent.removeMonitor(token)
            localMonitor = nil
        }
        isUsingEventTap = false
        onAction = nil
        clock = nil
    }

    private func installCGEventTap() -> Bool {
        let box = TapCallbackBox(monitor: self)
        let retained = Unmanaged.passRetained(box)
        let mask: CGEventMask = (1 << CGEventType.keyDown.rawValue) | (1 << CGEventType.flagsChanged.rawValue)

        let callback: CGEventTapCallBack = { _, type, event, refcon in
            guard let refcon else { return Unmanaged.passUnretained(event) }
            let box = Unmanaged<TapCallbackBox>.fromOpaque(refcon).takeUnretainedValue()
            if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                if let port = box.tapPort {
                    CGEvent.tapEnable(tap: port, enable: true)
                }
                return Unmanaged.passUnretained(event)
            }
            let rawKeyCode = event.getIntegerValueField(.keyboardEventKeycode)
            guard rawKeyCode >= 0, rawKeyCode <= Int64(UInt16.max) else {
                return Unmanaged.passUnretained(event)
            }
            let keyCode = UInt16(rawKeyCode)
            let modifiers = LiveHotkeyStateMachine.modifierFlags(from: event.flags)
            let isRepeat = (type == .keyDown) ? (event.getIntegerValueField(.keyboardEventAutorepeat) != 0) : false

            let shouldConsume = MainActor.assumeIsolated { () -> Bool in
                guard let monitor = box.monitor else { return false }
                return monitor.handleCGEvent(type: type, keyCode: keyCode, modifiers: modifiers, isRepeat: isRepeat)
            }
            return shouldConsume ? nil : Unmanaged.passUnretained(event)
        }

        // `.defaultTap` is required so returning `nil` swallows ⌘O before focused apps see File->Open.
        guard let port = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .defaultTap,
            eventsOfInterest: mask,
            callback: callback,
            userInfo: retained.toOpaque()
        ) else {
            retained.release()
            return false
        }

        guard let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, port, 0) else {
            CFMachPortInvalidate(port)
            retained.release()
            return false
        }

        box.tapPort = port
        self.tapPort = port
        self.runLoopSource = source
        self.retainedBox = retained

        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        CGEvent.tapEnable(tap: port, enable: true)
        return true
    }

    private func handleCGEvent(
        type: CGEventType,
        keyCode: UInt16,
        modifiers: NSEvent.ModifierFlags,
        isRepeat: Bool
    ) -> Bool {
        switch type {
        case .flagsChanged:
            return dispatchFlagsChanged(keyCode: keyCode, modifiers: modifiers)
        case .keyDown:
            return dispatchKeyDown(keyCode: keyCode, modifiers: modifiers, isRepeat: isRepeat)
        default:
            return false
        }
    }

    private func installNSEventFallbackMonitors() {
        globalMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.flagsChanged, .keyDown]) { [weak self] event in
            let type = event.type
            let keyCode = event.keyCode
            let flags = event.modifierFlags
            let isRepeat = (type == .keyDown) ? event.isARepeat : false
            MainActor.assumeIsolated {
                _ = self?.handleNSEvent(type: type, keyCode: keyCode, modifiers: flags, isRepeat: isRepeat)
            }
        }
        localMonitor = NSEvent.addLocalMonitorForEvents(matching: [.flagsChanged, .keyDown]) { [weak self] event in
            let type = event.type
            let keyCode = event.keyCode
            let flags = event.modifierFlags
            let isRepeat = (type == .keyDown) ? event.isARepeat : false
            let consume = MainActor.assumeIsolated { () -> Bool in
                self?.handleNSEvent(type: type, keyCode: keyCode, modifiers: flags, isRepeat: isRepeat) ?? false
            }
            return consume ? nil : event
        }
    }

    private func handleNSEvent(
        type: NSEvent.EventType,
        keyCode: UInt16,
        modifiers: NSEvent.ModifierFlags,
        isRepeat: Bool
    ) -> Bool {
        switch type {
        case .flagsChanged:
            return dispatchFlagsChanged(keyCode: keyCode, modifiers: modifiers)
        case .keyDown:
            return dispatchKeyDown(keyCode: keyCode, modifiers: modifiers, isRepeat: isRepeat)
        default:
            return false
        }
    }

    private func dispatchFlagsChanged(keyCode: UInt16, modifiers: NSEvent.ModifierFlags) -> Bool {
        guard let clock, let onAction else { return false }
        let action = machine.handleFlagsChanged(keyCode: keyCode, modifiers: modifiers, nowMs: clock.nowMs())
        if action != .none {
            onAction(action)
        }
        return false
    }

    private func dispatchKeyDown(
        keyCode: UInt16,
        modifiers: NSEvent.ModifierFlags,
        isRepeat: Bool
    ) -> Bool {
        guard let clock, let onAction else { return false }
        let decision = machine.evaluateKeyDown(
            keyCode: keyCode,
            modifiers: modifiers,
            isRepeat: isRepeat,
            nowMs: clock.nowMs()
        )
        if decision.action != .none {
            onAction(decision.action)
        }
        return decision.shouldConsume
    }
}

/// Schedules an automatic `.done` -> `.idle` pill reset after `delaySeconds` (~1.8s),
/// cancelling any pending timer whenever a newer state arrives.
@MainActor
public final class DoneAutoResetScheduler {
    public typealias TimerFactory = @MainActor (_ delay: TimeInterval, _ action: @escaping @MainActor () -> Void) -> @MainActor () -> Void

    private let delaySeconds: TimeInterval
    private let scheduleTimer: TimerFactory
    private var generation: UInt64 = 0
    private var cancelPending: (@MainActor () -> Void)?

    public init(
        delaySeconds: TimeInterval = 1.8,
        scheduleTimer: @escaping TimerFactory = DoneAutoResetScheduler.defaultTimerFactory
    ) {
        self.delaySeconds = delaySeconds
        self.scheduleTimer = scheduleTimer
    }

    public var hasPendingReset: Bool {
        cancelPending != nil
    }

    public func handleStateChange(_ state: SpeakState, onReset: @escaping @MainActor () -> Void) {
        cancel()
        guard case .done = state else { return }
        generation &+= 1
        let expectedGeneration = generation
        cancelPending = scheduleTimer(delaySeconds) { [weak self] in
            guard let self, self.generation == expectedGeneration else { return }
            self.cancelPending = nil
            onReset()
        }
    }

    public func cancel() {
        generation &+= 1
        let pending = cancelPending
        cancelPending = nil
        pending?()
    }

    public static func defaultTimerFactory(
        delay: TimeInterval,
        action: @escaping @MainActor () -> Void
    ) -> @MainActor () -> Void {
        let item = DispatchWorkItem {
            MainActor.assumeIsolated {
                action()
            }
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: item)
        return {
            item.cancel()
        }
    }
}

/// Non-isolated dispatch, timer, thread, and callback-bridge helpers so `@MainActor` UI setup
/// never forms `@MainActor`-isolated closures that execute on background queues under Swift 6.
public enum SpeakDetachedDispatch {
    public static func async(
        on queue: DispatchQueue,
        _ work: @escaping @Sendable () -> Void
    ) {
        queue.async(execute: work)
    }

    public static func makeRepeatingTimer(
        on queue: DispatchQueue,
        intervalMs: Int,
        handler: @escaping @Sendable () -> Void
    ) -> DispatchSourceTimer {
        let clampedMs = max(1, intervalMs)
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + .milliseconds(clampedMs), repeating: .milliseconds(clampedMs))
        timer.setEventHandler(handler: handler)
        timer.resume()
        return timer
    }

    @discardableResult
    public static func startThread(
        name: String,
        _ work: @escaping @Sendable () -> Void
    ) -> Thread {
        let thread = Thread {
            work()
        }
        thread.name = name
        thread.start()
        return thread
    }

    public static func makeMainRepeatingTimer(
        intervalMs: Int,
        handler: @escaping @MainActor @Sendable () -> Void
    ) -> DispatchSourceTimer {
        let clampedMs = max(1, intervalMs)
        let timer = DispatchSource.makeTimerSource(queue: .main)
        timer.schedule(deadline: .now() + .milliseconds(clampedMs), repeating: .milliseconds(clampedMs))
        timer.setEventHandler {
            MainActor.assumeIsolated {
                handler()
            }
        }
        timer.resume()
        return timer
    }

    public static func bridgeToMainActor<T>(
        _ onMain: @escaping @MainActor @Sendable () -> Void
    ) -> @Sendable (T) -> Void {
        { _ in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    onMain()
                }
            }
        }
    }
}
