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

    public init(
        skin: any SpeakSkin,
        layout: SpeakSkinLayout = SpeakSkinLayout(),
        onCancelTap: @escaping @MainActor () -> Void = {},
        onStatusTap: @escaping @MainActor () -> Void = {}
    ) {
        self.currentSkin = skin
        self.layout = layout

        let frame = NSRect(x: 0, y: 0, width: layout.width, height: layout.height)
        let panel = NSPanel(
            contentRect: frame,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: true
        )
        panel.level = .floating
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        let vibrancy = NSVisualEffectView(frame: frame)
        vibrancy.material = .hudWindow
        vibrancy.blendingMode = .behindWindow
        vibrancy.state = .active
        vibrancy.wantsLayer = true
        vibrancy.layer?.cornerRadius = 14.0
        vibrancy.isHidden = !skin.prefersVibrancy

        let canvas = SpeakSkinCanvasView(
            frame: frame,
            layout: layout,
            onCancelTap: onCancelTap,
            onStatusTap: onStatusTap
        )
        canvas.update(skin: skin, state: .idle)

        let root = NSView(frame: frame)
        root.addSubview(vibrancy)
        root.addSubview(canvas)
        panel.contentView = root

        self.panel = panel
        self.vibrancyView = vibrancy
        self.canvasView = canvas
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
    private let onCancelTap: @MainActor () -> Void
    private let onStatusTap: @MainActor () -> Void
    private var primitives: [SpeakDrawPrimitive] = []

    init(
        frame: NSRect,
        layout: SpeakSkinLayout,
        onCancelTap: @escaping @MainActor () -> Void,
        onStatusTap: @escaping @MainActor () -> Void
    ) {
        self.layout = layout
        self.onCancelTap = onCancelTap
        self.onStatusTap = onStatusTap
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
