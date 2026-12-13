import AppKit
import Foundation
import OwoSpeakCore

/// Adapter A (Live Display): floating non-activating `NSPanel` host bound strictly to `SpeakSkin` + `SpeakState`.
///
/// Zero coupling to ASR, XPC, audio capture, or vault modules — communicates back only via action closures.
@MainActor
public final class SpeakPanelHost {
    private let panel: NSPanel
    private let vibrancyView: NSVisualEffectView
    private let canvasView: SpeakSkinCanvasView
    private let layout: SpeakSkinLayout
    private var currentSkin: any SpeakSkin
    private var currentState: SpeakState = .idle
    public var onCancelTap: @MainActor () -> Void
    public var onStatusTap: @MainActor () -> Void

    public var appliedSkinID: SpeakSkinID { currentSkin.id }
    public var appliedState: SpeakState { currentState }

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

        let vibrancy = NSVisualEffectView(frame: localBounds)
        vibrancy.material = .hudWindow
        vibrancy.blendingMode = .behindWindow
        vibrancy.state = .active
        vibrancy.wantsLayer = true
        vibrancy.layer?.cornerRadius = 14.0
        vibrancy.isHidden = !skin.prefersVibrancy

        let canvas = SpeakSkinCanvasView(frame: localBounds, layout: layout)
        canvas.update(skin: skin, state: .idle)

        let root = NSView(frame: localBounds)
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
        currentSkin = skin
        vibrancyView.isHidden = !skin.prefersVibrancy
        canvasView.update(skin: skin, state: currentState)
    }

    public func apply(state: SpeakState) {
        currentState = state
        canvasView.update(skin: currentSkin, state: state)
    }

    public func show() {
        panel.orderFrontRegardless()
    }

    public func hide() {
        panel.orderOut(nil)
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

    func update(skin: any SpeakSkin, state: SpeakState) {
        self.primitives = skin.renderPrimitives(state: state, layout: layout)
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

/// Platform-independent modifier mask used by `LiveHotkeyStateMachine` (zero OS TCC in tests).
public struct HotkeyModifiers: OptionSet, Sendable, Equatable {
    public let rawValue: UInt8

    public init(rawValue: UInt8) {
        self.rawValue = rawValue
    }

    public static let option = HotkeyModifiers(rawValue: 1 << 0)
    public static let command = HotkeyModifiers(rawValue: 1 << 1)
    public static let control = HotkeyModifiers(rawValue: 1 << 2)
    public static let shift = HotkeyModifiers(rawValue: 1 << 3)

    public init(eventFlags: NSEvent.ModifierFlags) {
        let relevant = eventFlags.intersection(.deviceIndependentFlagsMask)
        var mask: HotkeyModifiers = []
        if relevant.contains(.option) { mask.insert(.option) }
        if relevant.contains(.command) { mask.insert(.command) }
        if relevant.contains(.control) { mask.insert(.control) }
        if relevant.contains(.shift) { mask.insert(.shift) }
        self = mask
    }
}

/// Action emitted by `LiveHotkeyStateMachine` for global/local keyboard dictation triggers.
public enum LiveHotkeyAction: Sendable, Equatable {
    case none
    case startDictation(trigger: String)
    case stopDictation(trigger: String)
    case cancelDictation(trigger: String)
}

/// Pure, testable push-to-talk (Right Option hold) and hands-free toggle (`Option+Space`) state machine.
public struct LiveHotkeyStateMachine: Sendable, Equatable {
    public static let rightOptionKeyCode: UInt16 = 61
    public static let spaceKeyCode: UInt16 = 49
    public static let defaultMinHoldDurationMs: UInt64 = 180

    private enum Mode: Sendable, Equatable {
        case idle
        case holdRightOption(pressedAtMs: UInt64)
        case handsFreeToggle
    }

    public let minHoldDurationMs: UInt64
    private var mode: Mode = .idle

    public init(minHoldDurationMs: UInt64 = LiveHotkeyStateMachine.defaultMinHoldDurationMs) {
        self.minHoldDurationMs = minHoldDurationMs
    }

    public var isActive: Bool {
        mode != .idle
    }

    public mutating func reset() {
        mode = .idle
    }

    public mutating func syncExternalState(isListening: Bool) {
        if isListening {
            if mode == .idle {
                mode = .handsFreeToggle
            }
        } else {
            mode = .idle
        }
    }

    public mutating func handleFlagsChanged(
        keyCode: UInt16,
        modifiers: HotkeyModifiers,
        nowMs: UInt64
    ) -> LiveHotkeyAction {
        guard keyCode == Self.rightOptionKeyCode else { return .none }
        let optionOnly = modifiers == .option
        if optionOnly {
            guard mode == .idle else { return .none }
            mode = .holdRightOption(pressedAtMs: nowMs)
            return .startDictation(trigger: "hotkey:right_option_hold")
        }
        if !modifiers.contains(.option), case .holdRightOption(let pressedAtMs) = mode {
            mode = .idle
            let heldMs = nowMs >= pressedAtMs ? (nowMs - pressedAtMs) : 0
            if heldMs < minHoldDurationMs {
                return .cancelDictation(trigger: "hotkey:right_option_short_tap")
            }
            return .stopDictation(trigger: "hotkey:right_option_release")
        }
        return .none
    }

    public mutating func handleKeyDown(
        keyCode: UInt16,
        modifiers: HotkeyModifiers,
        isRepeat: Bool,
        nowMs: UInt64
    ) -> LiveHotkeyAction {
        _ = nowMs
        guard !isRepeat, keyCode == Self.spaceKeyCode, modifiers == .option else { return .none }
        switch mode {
        case .idle:
            mode = .handsFreeToggle
            return .startDictation(trigger: "hotkey:option_space")
        case .holdRightOption:
            // Pressing Space while holding Right Option promotes the hold into hands-free toggle mode.
            mode = .handsFreeToggle
            return .none
        case .handsFreeToggle:
            mode = .idle
            return .stopDictation(trigger: "hotkey:option_space")
        }
    }
}

/// Schedules an automatic `.done` -> `.idle` pill reset after `delaySeconds` (~1.8s),
/// cancelling any pending timer whenever a newer state arrives.
@MainActor
public final class DoneAutoResetScheduler {
    public typealias TimerFactory = @MainActor (_ delay: TimeInterval, _ action: @escaping @MainActor () -> Void) -> @MainActor () -> Void

    public static let defaultDelaySeconds: TimeInterval = 1.8

    private let delaySeconds: TimeInterval
    private let scheduleTimer: TimerFactory
    private var generation: UInt64 = 0
    private var cancelPending: (@MainActor () -> Void)?

    public init(
        delaySeconds: TimeInterval = DoneAutoResetScheduler.defaultDelaySeconds,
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
