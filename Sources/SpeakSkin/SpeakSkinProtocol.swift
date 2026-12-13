import Foundation
import OwoSpeakCore

/// Supported built-in `SpeakSkin` identifiers.
public enum SpeakSkinID: String, Sendable, Equatable, Codable, CaseIterable {
    case nativeMinimal = "native-minimal"
    case pixelBiome = "pixel-biome"

    public var displayMode: String {
        switch self {
        case .nativeMinimal: return "boring"
        case .pixelBiome: return "fun"
        }
    }
}

/// Compile-time (`-DNATIVE_MINIMAL_ONLY`) and runtime guard enforcing enterprise Boring-only mode.
public struct SpeakSkinGuard: Sendable, Equatable {
    public let runtimeNativeMinimalOnly: Bool

    public static var isCompileTimeNativeMinimalOnly: Bool {
        #if NATIVE_MINIMAL_ONLY
        return true
        #else
        return false
        #endif
    }

    public init(
        runtimeNativeMinimalOnly: Bool = false,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) {
        let envFlag = environment["OWO_SPEAK_NATIVE_MINIMAL_ONLY"]
        let envEnforced = (envFlag == "1" || envFlag?.lowercased() == "true")
        self.runtimeNativeMinimalOnly = runtimeNativeMinimalOnly || envEnforced
    }

    public var isEnforced: Bool {
        Self.isCompileTimeNativeMinimalOnly || runtimeNativeMinimalOnly
    }

    /// Resolves a requested skin name subject to `NATIVE_MINIMAL_ONLY` and safe fallback rules.
    public func resolveSkinID(_ requested: String?) -> SpeakSkinID {
        if isEnforced {
            return .nativeMinimal
        }
        guard let requested, let parsed = SpeakSkinID(rawValue: requested) else {
            return .nativeMinimal
        }
        return parsed
    }
}

/// 8-bit sRGB color token used by deterministic offscreen and live `SpeakSkin` rendering.
public struct RGBA8Color: Sendable, Equatable {
    public let r: UInt8
    public let g: UInt8
    public let b: UInt8
    public let a: UInt8

    public init(r: UInt8, g: UInt8, b: UInt8, a: UInt8 = 255) {
        self.r = r
        self.g = g
        self.b = b
        self.a = a
    }
}

/// Pure declarative render primitive produced by any `SpeakSkin` (zero side effects, zero arbitrary code).
public enum SpeakDrawPrimitive: Sendable, Equatable {
    case fillRoundedRect(x: Double, y: Double, width: Double, height: Double, radius: Double, color: RGBA8Color)
    case strokeRoundedRect(x: Double, y: Double, width: Double, height: Double, radius: Double, lineWidth: Double, color: RGBA8Color)
    case fillRect(x: Double, y: Double, width: Double, height: Double, color: RGBA8Color)
    case strokeRect(x: Double, y: Double, width: Double, height: Double, lineWidth: Double, color: RGBA8Color)
    case text(x: Double, y: Double, width: Double, height: Double, content: String, fontSize: Double, monospace: Bool, color: RGBA8Color)
}

/// Pure, skin-invariant layout geometry for the `OwO Speak` pill (`v2-master.md` §3.4 Strict Layout Invariant).
///
/// Every skin (`native-minimal`, `pixel-biome`, and custom skins) receives the EXACT same `LayoutRect` bounds
/// and interactive hit-targets so switching skins never shifts controls or hit-tests.
public struct SpeakSkinLayout: Sendable, Equatable {
    public static let canonicalWidth: UInt32 = 320
    public static let canonicalHeight: UInt32 = 64

    public let width: Double
    public let height: Double
    public let pillContainer: LayoutRect
    public let statusBadge: LayoutRect
    public let waveformBars: [LayoutRect]
    public let primaryLabel: LayoutRect
    public let cancelButton: LayoutRect

    public init(width: UInt32 = canonicalWidth, height: UInt32 = canonicalHeight) {
        let w = Double(width)
        let h = Double(height)
        self.width = w
        self.height = h

        let pad: Double = 6.0
        self.pillContainer = LayoutRect(
            id: "pill_container",
            x: pad,
            y: pad,
            width: max(32.0, w - pad * 2.0),
            height: max(24.0, h - pad * 2.0),
            kind: "container"
        )

        let badgeSize: Double = 24.0
        self.statusBadge = LayoutRect(
            id: "status_badge",
            x: pillContainer.x + 12.0,
            y: pillContainer.y + (pillContainer.height - badgeSize) / 2.0,
            width: badgeSize,
            height: badgeSize,
            kind: "indicator"
        )

        let cancelSize: Double = 26.0
        self.cancelButton = LayoutRect(
            id: "cancel_button",
            x: pillContainer.x + pillContainer.width - cancelSize - 10.0,
            y: pillContainer.y + (pillContainer.height - cancelSize) / 2.0,
            width: cancelSize,
            height: cancelSize,
            kind: "button"
        )

        let waveStartX = statusBadge.x + statusBadge.width + 12.0
        let waveBarW: Double = 8.0
        let waveGap: Double = 4.0
        let waveMaxH: Double = max(12.0, pillContainer.height - 20.0)
        var bars: [LayoutRect] = []
        bars.reserveCapacity(8)
        for idx in 0..<8 {
            let bx = waveStartX + Double(idx) * (waveBarW + waveGap)
            bars.append(LayoutRect(
                id: "waveform_bar_\(idx)",
                x: bx,
                y: pillContainer.y + (pillContainer.height - waveMaxH) / 2.0,
                width: waveBarW,
                height: waveMaxH,
                kind: "meter"
            ))
        }
        self.waveformBars = bars

        let labelStartX = waveStartX + 8.0 * (waveBarW + waveGap) + 8.0
        let labelW = max(24.0, cancelButton.x - labelStartX - 8.0)
        self.primaryLabel = LayoutRect(
            id: "primary_label",
            x: labelStartX,
            y: pillContainer.y + (pillContainer.height - 20.0) / 2.0,
            width: labelW,
            height: 20.0,
            kind: "label"
        )
    }

    public var allRects: [LayoutRect] {
        [pillContainer, statusBadge] + waveformBars + [primaryLabel, cancelButton]
    }

    public func rect(forTargetID id: String) -> LayoutRect? {
        allRects.first { $0.id == id }
    }

    /// Hit-tests interactive targets front-to-back (`cancel_button` -> `status_badge` -> `pill_container`).
    public func hitTest(x: Double, y: Double) -> LayoutRect? {
        if cancelButton.contains(x: x, y: y) { return cancelButton }
        if statusBadge.contains(x: x, y: y) { return statusBadge }
        if pillContainer.contains(x: x, y: y) { return pillContainer }
        return nil
    }
}

/// Decoupled presentation boundary for `OwO Speak`'s floating `NSPanel` and offscreen capture renderer.
///
/// Skins consume ONLY `SpeakState` + `SpeakSkinLayout` and NEVER touch ASR, XPC, audio, or vault internals.
public protocol SpeakSkin: Sendable {
    var id: SpeakSkinID { get }
    var displayMode: String { get }
    var usesPixelAssets: Bool { get }
    var prefersVibrancy: Bool { get }
    func renderPrimitives(state: SpeakState, layout: SpeakSkinLayout) -> [SpeakDrawPrimitive]
}

/// Zero-pixel Boring/Enterprise default skin (`v2-master.md` §3.2 `native-minimal`).
public struct NativeMinimalSkin: SpeakSkin {
    public let id: SpeakSkinID = .nativeMinimal
    public let displayMode: String = "boring"
    public let usesPixelAssets: Bool = false
    public let prefersVibrancy: Bool = true

    public init() {}

    public func renderPrimitives(state: SpeakState, layout: SpeakSkinLayout) -> [SpeakDrawPrimitive] {
        let bg = RGBA8Color(r: 28, g: 30, b: 35, a: 238)
        let border = RGBA8Color(r: 86, g: 92, b: 104, a: 255)
        let accent = accentColor(for: state)
        let textCol = RGBA8Color(r: 236, g: 240, b: 246, a: 255)
        let cancelBg = RGBA8Color(r: 52, g: 56, b: 64, a: 255)
        let bands = activeBands(for: state)

        var prims: [SpeakDrawPrimitive] = [
            .fillRoundedRect(
                x: layout.pillContainer.x,
                y: layout.pillContainer.y,
                width: layout.pillContainer.width,
                height: layout.pillContainer.height,
                radius: 14.0,
                color: bg
            ),
            .strokeRoundedRect(
                x: layout.pillContainer.x,
                y: layout.pillContainer.y,
                width: layout.pillContainer.width,
                height: layout.pillContainer.height,
                radius: 14.0,
                lineWidth: 1.0,
                color: border
            ),
            .fillRoundedRect(
                x: layout.statusBadge.x,
                y: layout.statusBadge.y,
                width: layout.statusBadge.width,
                height: layout.statusBadge.height,
                radius: layout.statusBadge.width / 2.0,
                color: accent
            ),
        ]

        for (idx, barRect) in layout.waveformBars.enumerated() {
            let level = Double(bands[idx])
            let barH = max(4.0, barRect.height * max(0.16, level))
            let by = barRect.y + (barRect.height - barH) / 2.0
            prims.append(.fillRoundedRect(
                x: barRect.x,
                y: by,
                width: barRect.width,
                height: barH,
                radius: 3.0,
                color: accent
            ))
        }

        prims.append(.text(
            x: layout.primaryLabel.x,
            y: layout.primaryLabel.y,
            width: layout.primaryLabel.width,
            height: layout.primaryLabel.height,
            content: labelText(for: state),
            fontSize: 12.0,
            monospace: false,
            color: textCol
        ))

        prims.append(.fillRoundedRect(
            x: layout.cancelButton.x,
            y: layout.cancelButton.y,
            width: layout.cancelButton.width,
            height: layout.cancelButton.height,
            radius: 7.0,
            color: cancelBg
        ))
        prims.append(.text(
            x: layout.cancelButton.x,
            y: layout.cancelButton.y + 3.0,
            width: layout.cancelButton.width,
            height: layout.cancelButton.height - 4.0,
            content: "×",
            fontSize: 14.0,
            monospace: false,
            color: textCol
        ))

        return prims
    }

    private func accentColor(for state: SpeakState) -> RGBA8Color {
        switch state {
        case .idle: return RGBA8Color(r: 126, g: 136, b: 152, a: 255)
        case .listening: return RGBA8Color(r: 72, g: 186, b: 142, a: 255)
        case .transcribing: return RGBA8Color(r: 92, g: 156, b: 238, a: 255)
        case .done: return RGBA8Color(r: 102, g: 204, b: 128, a: 255)
        case .error: return RGBA8Color(r: 224, g: 92, b: 92, a: 255)
        }
    }

    private func activeBands(for state: SpeakState) -> [Float] {
        switch state {
        case .listening(let rmsBands, _, _): return SpeakState.normalizedBands(rmsBands)
        case .transcribing: return [0.35, 0.55, 0.70, 0.55, 0.35, 0.55, 0.70, 0.45]
        case .done: return [Float](repeating: 0.25, count: 8)
        case .idle, .error: return [Float](repeating: 0.12, count: 8)
        }
    }

    private func labelText(for state: SpeakState) -> String {
        switch state {
        case .idle: return "Ready"
        case .listening(_, let elapsedMs, _): return String(format: "%.1fs", Double(elapsedMs) / 1000.0)
        case .transcribing: return "Transcribing"
        case .done(let chars, let inserted): return (!inserted && chars > 0) ? "Copied!" : "\(chars) chars"
        case .error(let code, _): return code.rawValue
        }
    }
}

/// Fun `pixel-biome` skin adapter using stepped pixel geometry and square ornaments (`v2-master.md` §3.2).
/// Strictly presentation-only: zero coupling to ASR, XPC, audio capture, or vault modules.
public struct PixelBiomeSkin: SpeakSkin {
    public let id: SpeakSkinID = .pixelBiome
    public let displayMode: String = "fun"
    public let usesPixelAssets: Bool = true
    public let prefersVibrancy: Bool = false

    public init() {}

    public func renderPrimitives(state: SpeakState, layout: SpeakSkinLayout) -> [SpeakDrawPrimitive] {
        let bg = RGBA8Color(r: 22, g: 26, b: 42, a: 250)
        let border = RGBA8Color(r: 122, g: 232, b: 168, a: 255)
        let ornament = RGBA8Color(r: 255, g: 196, b: 92, a: 255)
        let accent = accentColor(for: state)
        let textCol = RGBA8Color(r: 244, g: 248, b: 232, a: 255)
        let cancelBg = RGBA8Color(r: 58, g: 46, b: 78, a: 255)
        let bands = activeBands(for: state)

        var prims: [SpeakDrawPrimitive] = [
            // Square pixel frame (zero smooth curves per Variant #16 pixel-biome).
            .fillRect(
                x: layout.pillContainer.x,
                y: layout.pillContainer.y,
                width: layout.pillContainer.width,
                height: layout.pillContainer.height,
                color: bg
            ),
            .strokeRect(
                x: layout.pillContainer.x,
                y: layout.pillContainer.y,
                width: layout.pillContainer.width,
                height: layout.pillContainer.height,
                lineWidth: 2.0,
                color: border
            ),
            // 4x4 pixel corner ornaments (purely decorative, identical container geometry).
            .fillRect(x: layout.pillContainer.x, y: layout.pillContainer.y, width: 4, height: 4, color: ornament),
            .fillRect(x: layout.pillContainer.x + layout.pillContainer.width - 4, y: layout.pillContainer.y, width: 4, height: 4, color: ornament),
            .fillRect(x: layout.pillContainer.x, y: layout.pillContainer.y + layout.pillContainer.height - 4, width: 4, height: 4, color: ornament),
            .fillRect(x: layout.pillContainer.x + layout.pillContainer.width - 4, y: layout.pillContainer.y + layout.pillContainer.height - 4, width: 4, height: 4, color: ornament),
            // Square mini-buddy status tile inside identical `status_badge` rect.
            .fillRect(
                x: layout.statusBadge.x,
                y: layout.statusBadge.y,
                width: layout.statusBadge.width,
                height: layout.statusBadge.height,
                color: accent
            ),
            .fillRect(x: layout.statusBadge.x + 5, y: layout.statusBadge.y + 7, width: 4, height: 4, color: bg),
            .fillRect(x: layout.statusBadge.x + 15, y: layout.statusBadge.y + 7, width: 4, height: 4, color: bg),
        ]

        // Stepped 4px-quantized pixel waveform bars inside identical `waveform_bar_*` rects.
        for (idx, barRect) in layout.waveformBars.enumerated() {
            let level = Double(bands[idx])
            let rawH = max(4.0, barRect.height * max(0.18, level))
            let steppedH = max(4.0, (rawH / 4.0).rounded() * 4.0)
            let by = barRect.y + (barRect.height - steppedH) / 2.0
            prims.append(.fillRect(
                x: barRect.x,
                y: by,
                width: barRect.width,
                height: steppedH,
                color: accent
            ))
        }

        prims.append(.text(
            x: layout.primaryLabel.x,
            y: layout.primaryLabel.y,
            width: layout.primaryLabel.width,
            height: layout.primaryLabel.height,
            content: labelText(for: state),
            fontSize: 11.0,
            monospace: true,
            color: textCol
        ))

        prims.append(.fillRect(
            x: layout.cancelButton.x,
            y: layout.cancelButton.y,
            width: layout.cancelButton.width,
            height: layout.cancelButton.height,
            color: cancelBg
        ))
        prims.append(.strokeRect(
            x: layout.cancelButton.x,
            y: layout.cancelButton.y,
            width: layout.cancelButton.width,
            height: layout.cancelButton.height,
            lineWidth: 1.0,
            color: ornament
        ))
        prims.append(.text(
            x: layout.cancelButton.x,
            y: layout.cancelButton.y + 3.0,
            width: layout.cancelButton.width,
            height: layout.cancelButton.height - 4.0,
            content: "X",
            fontSize: 12.0,
            monospace: true,
            color: textCol
        ))

        return prims
    }

    private func accentColor(for state: SpeakState) -> RGBA8Color {
        switch state {
        case .idle: return RGBA8Color(r: 138, g: 162, b: 224, a: 255)
        case .listening: return RGBA8Color(r: 122, g: 242, b: 164, a: 255)
        case .transcribing: return RGBA8Color(r: 255, g: 196, b: 92, a: 255)
        case .done: return RGBA8Color(r: 112, g: 236, b: 214, a: 255)
        case .error: return RGBA8Color(r: 248, g: 102, b: 126, a: 255)
        }
    }

    private func activeBands(for state: SpeakState) -> [Float] {
        switch state {
        case .listening(let rmsBands, _, _): return SpeakState.normalizedBands(rmsBands)
        case .transcribing: return [0.4, 0.7, 0.9, 0.7, 0.4, 0.7, 0.9, 0.5]
        case .done: return [Float](repeating: 0.3, count: 8)
        case .idle, .error: return [Float](repeating: 0.15, count: 8)
        }
    }

    private func labelText(for state: SpeakState) -> String {
        switch state {
        case .idle: return "OWO"
        case .listening(_, let elapsedMs, _): return String(format: "REC %.1fs", Double(elapsedMs) / 1000.0)
        case .transcribing: return "ANE..."
        case .done(let chars, let inserted): return (!inserted && chars > 0) ? "COPIED!" : "OK \(chars)c"
        case .error(let code, _): return "ERR \(code.rawValue)"
        }
    }
}

/// Resolves and switches active `SpeakSkin` instances subject to `NATIVE_MINIMAL_ONLY`.
public final class SpeakSkinRegistry: @unchecked Sendable {
    private let lock = NSLock()
    public let skinGuard: SpeakSkinGuard
    private var configNativeMinimalOnly: Bool = false
    private var activeSkinID: SpeakSkinID

    public init(initialSkin: String? = nil, skinGuard: SpeakSkinGuard = SpeakSkinGuard()) {
        self.skinGuard = skinGuard
        self.activeSkinID = skinGuard.resolveSkinID(initialSkin)
    }

    public var isNativeMinimalOnlyEnforced: Bool {
        lock.withLock { skinGuard.isEnforced || configNativeMinimalOnly }
    }

    public var currentSkin: any SpeakSkin {
        let (id, effectiveGuard) = lock.withLock { () -> (SpeakSkinID, SpeakSkinGuard) in
            let g = effectiveGuardLocked()
            return (g.isEnforced ? .nativeMinimal : activeSkinID, g)
        }
        return Self.makeSkin(for: id, skinGuard: effectiveGuard)
    }

    @discardableResult
    public func setConfigNativeMinimalOnly(_ enforced: Bool) -> any SpeakSkin {
        let (id, effectiveGuard) = lock.withLock { () -> (SpeakSkinID, SpeakSkinGuard) in
            configNativeMinimalOnly = enforced
            let g = effectiveGuardLocked()
            if g.isEnforced {
                activeSkinID = .nativeMinimal
            }
            return (activeSkinID, g)
        }
        return Self.makeSkin(for: id, skinGuard: effectiveGuard)
    }

    @discardableResult
    public func selectSkin(_ requested: String) -> any SpeakSkin {
        let (resolved, effectiveGuard) = lock.withLock { () -> (SpeakSkinID, SpeakSkinGuard) in
            let g = effectiveGuardLocked()
            let id = g.resolveSkinID(requested)
            activeSkinID = id
            return (id, g)
        }
        return Self.makeSkin(for: resolved, skinGuard: effectiveGuard)
    }

    private func effectiveGuardLocked() -> SpeakSkinGuard {
        SpeakSkinGuard(runtimeNativeMinimalOnly: skinGuard.runtimeNativeMinimalOnly || configNativeMinimalOnly, environment: [:])
    }

    public static func makeSkin(for id: SpeakSkinID, skinGuard: SpeakSkinGuard = SpeakSkinGuard()) -> any SpeakSkin {
        if skinGuard.isEnforced {
            return NativeMinimalSkin()
        }
        switch id {
        case .nativeMinimal:
            return NativeMinimalSkin()
        case .pixelBiome:
            return PixelBiomeSkin()
        }
    }
}
