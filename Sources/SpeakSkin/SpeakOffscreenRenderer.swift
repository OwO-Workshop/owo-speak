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

        public var description: String {
            switch self {
            case .contextCreationFailed: return "failed to allocate offscreen RGBA8 CGContext"
            case .imageCreationFailed: return "failed to snapshot CGImage from offscreen context"
            case .pngEncodingFailed: return "failed to encode PNG via ImageIO"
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
        let pixelW = Int((Double(width) * scale).rounded())
        let pixelH = Int((Double(height) * scale).rounded())
        guard pixelW >= 1, pixelH >= 1,
              pixelW <= OwoCtlConstants.maxCapturePixelDimension,
              pixelH <= OwoCtlConstants.maxCapturePixelDimension,
              pixelW * pixelH <= OwoCtlConstants.maxCaptureTotalPixels
        else {
            throw OwoCtlError.invalidParams("capture pixel dimensions \(pixelW)x\(pixelH) exceed hard memory cap")
        }

        let layout = SpeakSkinLayout(width: width, height: height)
        let primitives = skin.renderPrimitives(state: state, layout: layout)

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

    /// Executes `speak.capture`: validates request & confined `.png` path (zero `..`/symlinks),
    /// renders offscreen PNG, writes atomically with `0600` permissions, and returns `CaptureResult`.
    public static func capture(
        request: CaptureRequest,
        skin: any SpeakSkin,
        state: SpeakState,
        capturesRoot: URL? = nil
    ) throws -> CaptureResult {
        try request.validate(expectedSurface: "speak")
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

        // Parent directory inside `capturesRoot` is already verified 0700; never chmod external directories.
        try SpeakVault.atomicWrite0600(data: pngData, to: outURL, ensureSecureParent: true)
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

    /// Confines capture writes strictly inside `capturesRoot` (`~/.owo/global/captures/`),
    /// enforcing `.png` extension and refusing `..` traversal or any symlink component.
    public static func resolveSafeOutputURL(requestedPath: String?, capturesRoot: URL?) throws -> URL {
        let defaultRoot = (capturesRoot ?? SocketPathResolver.resolveOWOHome()
            .appendingPathComponent("global", isDirectory: true)
            .appendingPathComponent("captures", isDirectory: true))
            .standardizedFileURL
        try SocketPathResolver.ensureSecureDirectory(defaultRoot.path)

        let canonicalRoot = defaultRoot.resolvingSymlinksInPath().path
        let rootPrefix = canonicalRoot.hasSuffix("/") ? canonicalRoot : (canonicalRoot + "/")

        let candidate: URL
        if let requestedPath {
            try OwoCtlValidators.validateSafePath(requestedPath)
            guard requestedPath.lowercased().hasSuffix(".png") else {
                throw OwoCtlError.invalidPath(path: requestedPath, reason: "capture output must end with .png")
            }
            if requestedPath.hasPrefix("/") {
                candidate = URL(fileURLWithPath: requestedPath, isDirectory: false).standardizedFileURL
            } else {
                candidate = defaultRoot.appendingPathComponent(requestedPath, isDirectory: false).standardizedFileURL
            }
        } else {
            candidate = defaultRoot.appendingPathComponent("speak-\(UUID().uuidString.lowercased()).png", isDirectory: false)
        }

        try SocketPathResolver.refuseSymlinksOnAncestors(candidate.path)

        // Ensure candidate stays strictly inside `capturesRoot` (prevents arbitrary file overwrite & chmod).
        let candidateParentCanonical = candidate.deletingLastPathComponent().resolvingSymlinksInPath().path
        let candidateCanonical = (candidateParentCanonical as NSString).appendingPathComponent(candidate.lastPathComponent)
        guard candidateCanonical.hasPrefix(rootPrefix) else {
            throw OwoCtlError.invalidPath(
                path: candidate.path,
                reason: "capture path must reside within captures root '\(canonicalRoot)'"
            )
        }
        return candidate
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
