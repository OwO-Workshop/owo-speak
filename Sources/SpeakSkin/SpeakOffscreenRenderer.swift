import CoreGraphics
import CoreText
import CryptoKit
import Darwin
import Foundation
import ImageIO
import OwoSpeakCore

/// Adapter B (Headless Offscreen Capture): renders any `SpeakSkin` + `SpeakState` directly to an
/// atomic `0600` PNG with zero `NSWindow`, zero Screen Recording TCC, and zero focus steal.
public enum SpeakOffscreenRenderer {
    public enum CaptureError: Error, Sendable, Equatable, CustomStringConvertible {
        case contextCreationFailed
        case imageCreationFailed
        case pngEncodingFailed
        case invalidOutputPath(String)

        public var description: String {
            switch self {
            case .contextCreationFailed: return "failed to allocate offscreen RGBA8 CGContext"
            case .imageCreationFailed: return "failed to snapshot CGImage from offscreen context"
            case .pngEncodingFailed: return "failed to encode PNG via ImageIO"
            case .invalidOutputPath(let msg): return "invalid capture output path: \(msg)"
            }
        }
    }

    /// Renders `SpeakDrawPrimitive` list into a deterministic CoreGraphics RGBA8 PNG byte buffer.
    public static func renderPNGBytes(
        skin: any SpeakSkin,
        state: SpeakState,
        width: UInt32 = SpeakSkinLayout.canonicalWidth,
        height: UInt32 = SpeakSkinLayout.canonicalHeight,
        scale: Double = 2.0
    ) throws -> (pngData: Data, layout: SpeakSkinLayout, renderMs: UInt64) {
        let startNs = Darwin.clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let layout = SpeakSkinLayout(width: width, height: height)
        let primitives = skin.renderPrimitives(state: state, layout: layout)

        let pixelW = max(1, Int((Double(width) * scale).rounded()))
        let pixelH = max(1, Int((Double(height) * scale).rounded()))

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let ctx = CGContext(
            data: nil,
            width: pixelW,
            height: pixelH,
            bitsPerComponent: 8,
            bytesPerRow: pixelW * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            throw CaptureError.contextCreationFailed
        }

        // Top-left logical coordinate system matching `LayoutRect` (`y` increases downward).
        ctx.translateBy(x: 0.0, y: CGFloat(pixelH))
        ctx.scaleBy(x: CGFloat(scale), y: -CGFloat(scale))
        ctx.clear(CGRect(x: 0, y: 0, width: Double(width), height: Double(height)))

        draw(primitives: primitives, in: ctx)

        guard let cgImage = ctx.makeImage() else {
            throw CaptureError.imageCreationFailed
        }

        let mutableData = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(mutableData, "public.png" as CFString, 1, nil) else {
            throw CaptureError.pngEncodingFailed
        }
        CGImageDestinationAddImage(dest, cgImage, nil)
        guard CGImageDestinationFinalize(dest) else {
            throw CaptureError.pngEncodingFailed
        }

        let endNs = Darwin.clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let elapsedMs = (endNs >= startNs) ? ((endNs - startNs) / 1_000_000) : 0
        return (mutableData as Data, layout, elapsedMs)
    }

    /// Shared primitive rasterizer used by both offscreen PNG capture (Adapter B) and live `NSPanel` (Adapter A).
    public static func draw(primitives: [SpeakDrawPrimitive], in ctx: CGContext) {
        for prim in primitives {
            switch prim {
            case .fillRoundedRect(let x, let y, let w, let h, let radius, let color):
                let rect = CGRect(x: x, y: y, width: w, height: h)
                let path = CGPath(
                    roundedRect: rect,
                    cornerWidth: min(radius, w / 2.0),
                    cornerHeight: min(radius, h / 2.0),
                    transform: nil
                )
                ctx.setFillColor(cgColor(color))
                ctx.addPath(path)
                ctx.fillPath()

            case .strokeRoundedRect(let x, let y, let w, let h, let radius, let lineWidth, let color):
                let rect = CGRect(x: x, y: y, width: w, height: h)
                let path = CGPath(
                    roundedRect: rect,
                    cornerWidth: min(radius, w / 2.0),
                    cornerHeight: min(radius, h / 2.0),
                    transform: nil
                )
                ctx.setStrokeColor(cgColor(color))
                ctx.setLineWidth(lineWidth)
                ctx.addPath(path)
                ctx.strokePath()

            case .fillRect(let x, let y, let w, let h, let color):
                ctx.setFillColor(cgColor(color))
                ctx.fill(CGRect(x: x, y: y, width: w, height: h))

            case .strokeRect(let x, let y, let w, let h, let lineWidth, let color):
                ctx.setStrokeColor(cgColor(color))
                ctx.setLineWidth(lineWidth)
                ctx.stroke(CGRect(x: x, y: y, width: w, height: h))

            case .text(let x, let y, let w, let h, let content, let fontSize, let monospace, let color):
                drawText(
                    content,
                    in: CGRect(x: x, y: y, width: w, height: h),
                    fontSize: fontSize,
                    monospace: monospace,
                    color: color,
                    ctx: ctx
                )
            }
        }
    }

    /// Executes `speak.capture`: validates request & path (zero `..`/symlinks), renders offscreen PNG,
    /// writes atomically with `0600` permissions, and returns `CaptureResult` (`CHARTER.md` §9).
    public static func capture(
        request: CaptureRequest,
        skin: any SpeakSkin,
        state: SpeakState,
        capturesRoot: URL? = nil
    ) throws -> CaptureResult {
        try request.validate()
        let width = request.width ?? SpeakSkinLayout.canonicalWidth
        let height = request.height ?? SpeakSkinLayout.canonicalHeight
        let scale = request.scale ?? 2.0

        let outURL = try resolveSafeOutputURL(requestedPath: request.outPath, capturesRoot: capturesRoot)
        let (pngData, layout, renderMs) = try renderPNGBytes(
            skin: skin,
            state: state,
            width: width,
            height: height,
            scale: scale
        )

        try SpeakVault.atomicWrite0600(data: pngData, to: outURL)
        let digest = SHA256.hash(data: pngData).map { String(format: "%02x", $0) }.joined()

        return CaptureResult(
            pngPath: outURL.path,
            width: width,
            height: height,
            scale: scale,
            sha256: digest,
            skin: skin.id.rawValue,
            displayMode: skin.displayMode,
            renderMs: renderMs,
            layoutRects: request.includeLayoutRects ? layout.allRects : nil
        )
    }

    /// Resolves and validates the capture destination, failing closed on `..` traversal or any symlink component.
    public static func resolveSafeOutputURL(requestedPath: String?, capturesRoot: URL?) throws -> URL {
        let defaultRoot = capturesRoot ?? SocketPathResolver.resolveOWOHome()
            .appendingPathComponent("global", isDirectory: true)
            .appendingPathComponent("captures", isDirectory: true)

        let candidate: URL
        if let requestedPath {
            try OwoCtlValidators.validateSafePath(requestedPath)
            if requestedPath.hasPrefix("/") {
                candidate = URL(fileURLWithPath: requestedPath, isDirectory: false)
            } else {
                candidate = defaultRoot.appendingPathComponent(requestedPath, isDirectory: false)
            }
        } else {
            try SocketPathResolver.ensureSecureDirectory(defaultRoot.path)
            candidate = defaultRoot.appendingPathComponent("speak-\(UUID().uuidString.lowercased()).png", isDirectory: false)
        }

        // Refuse symlinks on the target file and every existing ancestor component in its parent chain.
        try refuseSymlinksOnPathAndExistingAncestors(candidate.path)
        return candidate
    }

    private static func refuseSymlinksOnPathAndExistingAncestors(_ path: String) throws {
        var current = path
        var visited = Set<String>()
        while !current.isEmpty && current != "/" && !visited.contains(current) {
            visited.insert(current)
            var st = Darwin.stat()
            if Darwin.lstat(current, &st) == 0 {
                if (st.st_mode & S_IFMT) == S_IFLNK {
                    // Allow macOS standard system root links (`/var` -> `/private/var`, `/tmp` -> `/private/tmp`)
                    // while strictly refusing user/capture symlinks.
                    if current != "/tmp" && current != "/var" {
                        throw OwoCtlError.symlinkRefused(current)
                    }
                }
            }
            let parent = (current as NSString).deletingLastPathComponent
            if parent == current { break }
            current = parent
        }
    }

    private static func cgColor(_ c: RGBA8Color) -> CGColor {
        CGColor(
            srgbRed: CGFloat(c.r) / 255.0,
            green: CGFloat(c.g) / 255.0,
            blue: CGFloat(c.b) / 255.0,
            alpha: CGFloat(c.a) / 255.0
        )
    }

    private static func drawText(
        _ content: String,
        in rect: CGRect,
        fontSize: Double,
        monospace: Bool,
        color: RGBA8Color,
        ctx: CGContext
    ) {
        let fontName: CFString = (monospace ? "Menlo-Regular" : "HelveticaNeue") as CFString
        let font = CTFontCreateWithName(fontName, CGFloat(fontSize), nil)
        let attrs: [CFString: Any] = [
            kCTFontAttributeName: font,
            kCTForegroundColorAttributeName: cgColor(color),
        ]
        guard let attrStr = CFAttributedStringCreate(nil, content as CFString, attrs as CFDictionary) else {
            return
        }
        let line = CTLineCreateWithAttributedString(attrStr)
        ctx.saveGState()
        // Flip locally so CoreText glyphs render upright in our top-left flipped CGContext.
        ctx.translateBy(x: rect.minX, y: rect.minY + rect.height - 4.0)
        ctx.scaleBy(x: 1.0, y: -1.0)
        ctx.textPosition = .zero
        CTLineDraw(line, ctx)
        ctx.restoreGState()
    }
}
