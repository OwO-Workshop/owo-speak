// Procedural OwO Speak app icon (BRAND-KIT "macOS App Icons" shared chassis + Speak `o w o` face).
//
// Usage: swift bundle/icon/make-icon.swift <output.iconset>
// Writes the ten Apple iconset PNGs; `scripts/make-icon.sh` packs them with `iconutil`.
// Geometry lives on the 1024 grid; 16 px and 32 px get their own pixel-snapped variant.

import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

let anodizedBlack = CGColor(srgbRed: 0x10 / 255, green: 0x11 / 255, blue: 0x13 / 255, alpha: 1)
let satinBrass = CGColor(srgbRed: 0xC8 / 255, green: 0xA8 / 255, blue: 0x6B / 255, alpha: 1)
let idleViolet = CGColor(srgbRed: 0x7C / 255, green: 0x5C / 255, blue: 0xFF / 255, alpha: 1)

struct IconError: Error, CustomStringConvertible {
    let description: String
}

/// n=5 superellipse centred in a `px` canvas, `824/1024` of its side.
func squircle(px: CGFloat, inset: CGFloat = 0) -> CGPath {
    let half = px * 412 / 1024 - inset
    let c = px / 2
    let path = CGMutablePath()
    let steps = 720
    for i in 0..<steps {
        let t = Double(i) / Double(steps) * 2 * .pi
        let (ct, st) = (cos(t), sin(t))
        let x = c + half * CGFloat(copysign(pow(abs(ct), 2.0 / 5.0), ct))
        let y = c + half * CGFloat(copysign(pow(abs(st), 2.0 / 5.0), st))
        if i == 0 { path.move(to: CGPoint(x: x, y: y)) } else { path.addLine(to: CGPoint(x: x, y: y)) }
    }
    path.closeSubpath()
    return path
}

/// The menu-bar template face (`menubar.rs`, 18-unit grid) scaled to `faceWidth` and centred on `center`.
/// Small sizes snap every coordinate to the pixel grid so 1-2 px strokes stay crisp.
/// At 16 px the rings blur into noise, so `dotEyes` fills them as solid pupils instead.
func drawFace(_ ctx: CGContext, center: CGPoint, faceWidth: CGFloat, line: CGFloat, snap: Bool, dotEyes: Bool = false) {
    let k = faceWidth / 15
    let ox = center.x - 9 * k
    let oy = center.y - 8.4 * k
    let s: (CGFloat) -> CGFloat = { v in
        guard snap else { return v }
        // Odd stroke widths centre on half pixels, even widths on whole pixels.
        let off: CGFloat = Int(line) % 2 == 1 ? 0.5 : 0
        return (v - off).rounded() + off
    }
    let p: (CGFloat, CGFloat) -> CGPoint = { x, y in CGPoint(x: s(ox + x * k), y: s(oy + y * k)) }

    ctx.setStrokeColor(idleViolet)
    ctx.setLineWidth(line)
    ctx.setLineCap(.round)
    ctx.setLineJoin(.round)

    let r = max(s(2.2 * k), line)
    for cx in [3.7, 14.3] as [CGFloat] {
        let c = p(cx, 8.4)
        let eye = CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r)
        if dotEyes {
            ctx.setFillColor(idleViolet)
            ctx.fill(eye.insetBy(dx: line / 2, dy: line / 2).integral)
        } else {
            ctx.strokeEllipse(in: eye)
        }
    }
    // The `w` is narrowed 15% around its centre so heavy icon strokes keep clear of the eyes.
    let w: (CGFloat, CGFloat) -> CGPoint = { x, y in p(9 + (x - 9) * 0.85, y) }
    ctx.beginPath()
    ctx.move(to: w(6.8, 9.6))
    ctx.addLine(to: w(7.9, 6.6))
    ctx.addLine(to: w(9.0, 8.6))
    ctx.addLine(to: w(10.1, 6.6))
    ctx.addLine(to: w(11.2, 9.6))
    ctx.strokePath()
}

func render(px: Int) throws -> CGImage {
    let size = CGFloat(px)
    let small = px <= 32
    guard let space = CGColorSpace(name: CGColorSpace.sRGB),
          let ctx = CGContext(
              data: nil, width: px, height: px, bitsPerComponent: 8, bytesPerRow: 0, space: space,
              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
    else { throw IconError(description: "cannot create \(px)px bitmap context") }

    let body = squircle(px: size)
    ctx.addPath(body)
    ctx.setFillColor(anodizedBlack)
    ctx.fillPath()

    if !small {
        // Brass hairline rim: 1 px at @1x sizes, scaling gently so it survives Retina downsampling.
        let rim = max(1, (size / 512).rounded())
        ctx.addPath(squircle(px: size, inset: rim / 2 + size / 256))
        ctx.setStrokeColor(satinBrass.copy(alpha: 0.55) ?? satinBrass)
        ctx.setLineWidth(rim)
        ctx.strokePath()
    }

    // Satin Brass bottom skirt bar, whole-pixel aligned at every size.
    let barW = (size * (small ? 0.5 : 0.36)).rounded()
    let barH = max(1, (size * 14 / 1024).rounded())
    let barY = (size * (small ? 0.22 : 0.235)).rounded()
    let bar = CGRect(x: ((size - barW) / 2).rounded(), y: barY, width: barW, height: barH)
    ctx.addPath(CGPath(roundedRect: bar, cornerWidth: barH / 2, cornerHeight: barH / 2, transform: nil))
    ctx.setFillColor(satinBrass)
    ctx.fillPath()

    let faceCenter = CGPoint(x: size / 2, y: size * 0.545)
    if small {
        drawFace(ctx, center: faceCenter, faceWidth: size * 0.66, line: CGFloat(px / 16), snap: true, dotEyes: px == 16)
    } else {
        ctx.saveGState()
        ctx.addPath(body)
        ctx.clip()
        // Soft violet glow under the face, like the lit pill.
        ctx.setShadow(offset: .zero, blur: size * 0.045, color: idleViolet.copy(alpha: 0.85))
        drawFace(ctx, center: faceCenter, faceWidth: size * 0.56, line: size * 0.036, snap: false)
        ctx.restoreGState()
    }

    guard let image = ctx.makeImage() else { throw IconError(description: "cannot snapshot \(px)px icon") }
    return image
}

func writePNG(_ image: CGImage, to url: URL) throws {
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw IconError(description: "cannot open \(url.path) for writing")
    }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else { throw IconError(description: "cannot write \(url.path)") }
}

let entries: [(name: String, px: Int)] = [
    ("icon_16x16", 16), ("icon_16x16@2x", 32),
    ("icon_32x32", 32), ("icon_32x32@2x", 64),
    ("icon_128x128", 128), ("icon_128x128@2x", 256),
    ("icon_256x256", 256), ("icon_256x256@2x", 512),
    ("icon_512x512", 512), ("icon_512x512@2x", 1024),
]

do {
    let args = CommandLine.arguments
    guard args.count == 2, args[1].hasSuffix(".iconset") else {
        throw IconError(description: "usage: make-icon.swift <output.iconset>")
    }
    let dir = URL(fileURLWithPath: args[1], isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    for entry in entries {
        try writePNG(try render(px: entry.px), to: dir.appendingPathComponent("\(entry.name).png"))
    }
} catch {
    FileHandle.standardError.write(Data("make-icon: \(error)\n".utf8))
    exit(1)
}
