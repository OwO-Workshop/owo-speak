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
    public var panelFrame: NSRect { panel.frame }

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
        } else if hit.id == "status_badge" {
            onStatusTap()
        }
    }
}
