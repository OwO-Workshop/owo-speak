import CoreGraphics
import CoreText
import CoreVideo
import Foundation
import Metal

/// Errors raised by MetalOverlayCompositor initialization or frame compositing.
public enum MetalCompositorError: Error, Sendable {
    case metalDeviceUnavailable
    case commandQueueUnavailable
    case textureCacheCreationFailed(CVReturn)
    case shaderCompilationFailed(String)
    case pipelineCreationFailed(String)
    case invalidPixelBuffer
    case metalTextureCreationFailed
    case commandBufferFailed
}

private struct OverlayUniforms {
    var originX: UInt32
    var originY: UInt32
    var overlayWidth: UInt32
    var overlayHeight: UInt32
}

private let overlayShaderSource = """
#include <metal_stdlib>
using namespace metal;

struct OverlayUniforms {
    uint originX;
    uint originY;
    uint overlayWidth;
    uint overlayHeight;
};

kernel void composite_overlay(
    texture2d<half, access::read> sourceTex [[texture(0)]],
    texture2d<half, access::read> overlayTex [[texture(1)]],
    texture2d<half, access::write> destTex [[texture(2)]],
    constant OverlayUniforms &uniforms [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= destTex.get_width() || gid.y >= destTex.get_height()) {
        return;
    }

    half4 baseColor = sourceTex.read(gid);
    if (gid.x >= uniforms.originX && gid.x < uniforms.originX + uniforms.overlayWidth &&
        gid.y >= uniforms.originY && gid.y < uniforms.originY + uniforms.overlayHeight) {
        uint2 ovCoord = uint2(gid.x - uniforms.originX, gid.y - uniforms.originY);
        half4 ov = overlayTex.read(ovCoord);
        half invAlpha = half(1.0) - ov.a;
        half3 blended = ov.rgb + baseColor.rgb * invAlpha;
        destTex.write(half4(blended, half(1.0)), gid);
        return;
    }

    destTex.write(baseColor, gid);
}
"""

/// Apple Silicon Metal GPU compositor for OwO Speak disclosure badges and disconnected camera cards.
public final class MetalOverlayCompositor: @unchecked Sendable {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let pipelineState: MTLComputePipelineState
    private let textureCache: CVMetalTextureCache
    private let dictatingBadgeTexture: MTLTexture
    private let recordingBadgeTexture: MTLTexture
    private var stagingTexture: MTLTexture?
    private var disconnectedCardCache: (width: Int, height: Int, texture: MTLTexture)?

    public init(device: MTLDevice? = MTLCreateSystemDefaultDevice()) throws {
        guard let device else {
            throw MetalCompositorError.metalDeviceUnavailable
        }
        guard let commandQueue = device.makeCommandQueue() else {
            throw MetalCompositorError.commandQueueUnavailable
        }

        var cache: CVMetalTextureCache?
        let cacheStatus = CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache)
        guard cacheStatus == kCVReturnSuccess, let textureCache = cache else {
            throw MetalCompositorError.textureCacheCreationFailed(cacheStatus)
        }

        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: overlayShaderSource, options: nil)
        } catch {
            throw MetalCompositorError.shaderCompilationFailed(String(describing: error))
        }
        guard let kernel = library.makeFunction(name: "composite_overlay") else {
            throw MetalCompositorError.shaderCompilationFailed("Missing composite_overlay kernel")
        }
        let pipelineState: MTLComputePipelineState
        do {
            pipelineState = try device.makeComputePipelineState(function: kernel)
        } catch {
            throw MetalCompositorError.pipelineCreationFailed(String(describing: error))
        }

        self.device = device
        self.commandQueue = commandQueue
        self.pipelineState = pipelineState
        self.textureCache = textureCache
        self.dictatingBadgeTexture = try Self.makeBadgeTexture(device: device, state: .dictating)
        self.recordingBadgeTexture = try Self.makeBadgeTexture(device: device, state: .recording)
    }

    /// Composites the disclosure overlay directly onto `pixelBuffer` in place.
    /// When `state == .off`, returns immediately without modifying pixels.
    public func compositeInPlace(pixelBuffer: CVPixelBuffer, state: DisclosureState) throws {
        guard state != .off else { return }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        guard width > 0, height > 0 else {
            throw MetalCompositorError.invalidPixelBuffer
        }

        let destTexture = try makeMetalTexture(from: pixelBuffer, width: width, height: height)
        let srcTexture = try ensureStagingTexture(width: width, height: height)

        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            throw MetalCompositorError.commandBufferFailed
        }

        if let blit = commandBuffer.makeBlitCommandEncoder() {
            blit.copy(
                from: destTexture,
                sourceSlice: 0,
                sourceLevel: 0,
                sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                sourceSize: MTLSize(width: width, height: height, depth: 1),
                to: srcTexture,
                destinationSlice: 0,
                destinationLevel: 0,
                destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
            )
            blit.endEncoding()
        }

        try encodeComposite(
            commandBuffer: commandBuffer,
            source: srcTexture,
            destination: destTexture,
            state: state
        )

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if commandBuffer.status == .error {
            throw MetalCompositorError.commandBufferFailed
        }
    }

    /// Composites `source` into `destination`. For `.off`, performs a clean pixel passthrough copy.
    public func composite(
        source: CVPixelBuffer,
        destination: CVPixelBuffer,
        state: DisclosureState
    ) throws {
        let width = CVPixelBufferGetWidth(source)
        let height = CVPixelBufferGetHeight(source)
        guard width > 0, height > 0,
              width == CVPixelBufferGetWidth(destination),
              height == CVPixelBufferGetHeight(destination)
        else {
            throw MetalCompositorError.invalidPixelBuffer
        }

        let srcTexture = try makeMetalTexture(from: source, width: width, height: height)
        let dstTexture = try makeMetalTexture(from: destination, width: width, height: height)
        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            throw MetalCompositorError.commandBufferFailed
        }

        if state == .off {
            if let blit = commandBuffer.makeBlitCommandEncoder() {
                blit.copy(
                    from: srcTexture,
                    sourceSlice: 0,
                    sourceLevel: 0,
                    sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                    sourceSize: MTLSize(width: width, height: height, depth: 1),
                    to: dstTexture,
                    destinationSlice: 0,
                    destinationLevel: 0,
                    destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
                )
                blit.endEncoding()
            }
        } else {
            try encodeComposite(
                commandBuffer: commandBuffer,
                source: srcTexture,
                destination: dstTexture,
                state: state
            )
        }

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if commandBuffer.status == .error {
            throw MetalCompositorError.commandBufferFailed
        }
    }

    /// Renders the static "No Camera" fallback card and composites the active disclosure badge if active.
    public func renderDisconnectedFrame(into destination: CVPixelBuffer, state: DisclosureState) throws {
        let width = CVPixelBufferGetWidth(destination)
        let height = CVPixelBufferGetHeight(destination)
        guard width > 0, height > 0 else {
            throw MetalCompositorError.invalidPixelBuffer
        }

        let cardTexture = try ensureDisconnectedCardTexture(width: width, height: height)
        let dstTexture = try makeMetalTexture(from: destination, width: width, height: height)
        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            throw MetalCompositorError.commandBufferFailed
        }

        if state == .off {
            if let blit = commandBuffer.makeBlitCommandEncoder() {
                blit.copy(
                    from: cardTexture,
                    sourceSlice: 0,
                    sourceLevel: 0,
                    sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                    sourceSize: MTLSize(width: width, height: height, depth: 1),
                    to: dstTexture,
                    destinationSlice: 0,
                    destinationLevel: 0,
                    destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
                )
                blit.endEncoding()
            }
        } else {
            try encodeComposite(
                commandBuffer: commandBuffer,
                source: cardTexture,
                destination: dstTexture,
                state: state
            )
        }

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if commandBuffer.status == .error {
            throw MetalCompositorError.commandBufferFailed
        }
    }

    private func encodeComposite(
        commandBuffer: MTLCommandBuffer,
        source: MTLTexture,
        destination: MTLTexture,
        state: DisclosureState
    ) throws {
        let badgeTexture = (state == .recording) ? recordingBadgeTexture : dictatingBadgeTexture
        let margin = max(16, min(destination.width, destination.height) / 24)
        let originX = max(0, destination.width - badgeTexture.width - margin)
        let originY = min(margin, max(0, destination.height - badgeTexture.height))

        var uniforms = OverlayUniforms(
            originX: UInt32(originX),
            originY: UInt32(originY),
            overlayWidth: UInt32(badgeTexture.width),
            overlayHeight: UInt32(badgeTexture.height)
        )

        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalCompositorError.commandBufferFailed
        }
        encoder.setComputePipelineState(pipelineState)
        encoder.setTexture(source, index: 0)
        encoder.setTexture(badgeTexture, index: 1)
        encoder.setTexture(destination, index: 2)
        encoder.setBytes(&uniforms, length: MemoryLayout<OverlayUniforms>.stride, index: 0)

        let threadWidth = pipelineState.threadExecutionWidth
        let threadHeight = max(1, pipelineState.maxTotalThreadsPerThreadgroup / threadWidth)
        let threadsPerGroup = MTLSize(width: threadWidth, height: threadHeight, depth: 1)
        let threadsPerGrid = MTLSize(width: destination.width, height: destination.height, depth: 1)
        encoder.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: threadsPerGroup)
        encoder.endEncoding()
    }

    private func makeMetalTexture(from pixelBuffer: CVPixelBuffer, width: Int, height: Int) throws -> MTLTexture {
        var cvTexture: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            textureCache,
            pixelBuffer,
            nil,
            .bgra8Unorm,
            width,
            height,
            0,
            &cvTexture
        )
        guard status == kCVReturnSuccess,
              let cvTexture,
              let metalTexture = CVMetalTextureGetTexture(cvTexture)
        else {
            throw MetalCompositorError.metalTextureCreationFailed
        }
        return metalTexture
    }

    private func ensureStagingTexture(width: Int, height: Int) throws -> MTLTexture {
        if let existing = stagingTexture, existing.width == width, existing.height == height {
            return existing
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .private
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            throw MetalCompositorError.metalTextureCreationFailed
        }
        stagingTexture = texture
        return texture
    }

    private func ensureDisconnectedCardTexture(width: Int, height: Int) throws -> MTLTexture {
        if let cached = disconnectedCardCache, cached.width == width, cached.height == height {
            return cached.texture
        }
        let texture = try Self.makeDisconnectedCardTexture(device: device, width: width, height: height)
        disconnectedCardCache = (width, height, texture)
        return texture
    }

    private static func makeBadgeTexture(device: MTLDevice, state: DisclosureState) throws -> MTLTexture {
        let width = 184
        let height = 44
        let bytesPerRow = width * 4
        var pixels = [UInt8](repeating: 0, count: height * bytesPerRow)

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        guard let ctx = CGContext(
            data: &pixels,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            throw MetalCompositorError.metalTextureCreationFailed
        }

        ctx.setAllowsAntialiasing(true)
        ctx.setShouldAntialias(true)

        let pillRect = CGRect(x: 2, y: 2, width: width - 4, height: height - 4)
        let pillPath = CGPath(
            roundedRect: pillRect,
            cornerWidth: pillRect.height / 2,
            cornerHeight: pillRect.height / 2,
            transform: nil
        )

        ctx.saveGState()
        ctx.addPath(pillPath)
        ctx.setFillColor(CGColor(srgbRed: 0.07, green: 0.08, blue: 0.10, alpha: 0.92))
        ctx.fillPath()

        ctx.addPath(pillPath)
        if state == .recording {
            ctx.setStrokeColor(CGColor(srgbRed: 0.94, green: 0.27, blue: 0.27, alpha: 0.95))
        } else {
            ctx.setStrokeColor(CGColor(srgbRed: 0.22, green: 0.74, blue: 0.97, alpha: 0.95))
        }
        ctx.setLineWidth(2.0)
        ctx.strokePath()
        ctx.restoreGState()

        let dotDiameter: CGFloat = 14
        let dotRect = CGRect(
            x: 16,
            y: (CGFloat(height) - dotDiameter) / 2,
            width: dotDiameter,
            height: dotDiameter
        )
        if state == .recording {
            ctx.setFillColor(CGColor(srgbRed: 0.94, green: 0.20, blue: 0.20, alpha: 1.0))
        } else {
            ctx.setFillColor(CGColor(srgbRed: 0.22, green: 0.74, blue: 0.97, alpha: 1.0))
        }
        ctx.fillEllipse(in: dotRect)

        let title = state.badgeTitle ?? ""
        let font = CTFontCreateWithName("HelveticaNeue-Bold" as CFString, 18, nil)
        let attributes: [CFString: Any] = [
            kCTFontAttributeName: font,
            kCTForegroundColorAttributeName: CGColor(srgbRed: 1, green: 1, blue: 1, alpha: 1),
        ]
        if let attrString = CFAttributedStringCreate(kCFAllocatorDefault, title as CFString, attributes as CFDictionary) {
            let line = CTLineCreateWithAttributedString(attrString)
            var ascent: CGFloat = 0
            var descent: CGFloat = 0
            CTLineGetTypographicBounds(line, &ascent, &descent, nil)
            let baselineY = (CGFloat(height) - (ascent + descent)) / 2 + descent
            ctx.textPosition = CGPoint(x: 40, y: baselineY)
            CTLineDraw(line, ctx)
        }

        return try uploadTexture(device: device, pixels: pixels, width: width, height: height, bytesPerRow: bytesPerRow)
    }

    private static func makeDisconnectedCardTexture(
        device: MTLDevice,
        width: Int,
        height: Int
    ) throws -> MTLTexture {
        let bytesPerRow = width * 4
        var pixels = [UInt8](repeating: 0, count: height * bytesPerRow)

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        guard let ctx = CGContext(
            data: &pixels,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            throw MetalCompositorError.metalTextureCreationFailed
        }

        ctx.setFillColor(CGColor(srgbRed: 0.09, green: 0.10, blue: 0.13, alpha: 1.0))
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))

        let title = "No Camera"
        let fontSize = max(24, CGFloat(min(width, height)) * 0.08)
        let titleFont = CTFontCreateWithName("HelveticaNeue-Bold" as CFString, fontSize, nil)
        let titleAttrs: [CFString: Any] = [
            kCTFontAttributeName: titleFont,
            kCTForegroundColorAttributeName: CGColor(srgbRed: 0.92, green: 0.94, blue: 0.97, alpha: 1.0),
        ]
        if let attr = CFAttributedStringCreate(kCFAllocatorDefault, title as CFString, titleAttrs as CFDictionary) {
            let line = CTLineCreateWithAttributedString(attr)
            var ascent: CGFloat = 0
            var descent: CGFloat = 0
            let lineWidth = CTLineGetTypographicBounds(line, &ascent, &descent, nil)
            let x = (CGFloat(width) - CGFloat(lineWidth)) / 2
            let y = (CGFloat(height) - (ascent + descent)) / 2 + descent + 10
            ctx.textPosition = CGPoint(x: x, y: y)
            CTLineDraw(line, ctx)
        }

        let subtitle = CameraConstants.virtualCameraName
        let subFont = CTFontCreateWithName("HelveticaNeue" as CFString, max(14, fontSize * 0.45), nil)
        let subAttrs: [CFString: Any] = [
            kCTFontAttributeName: subFont,
            kCTForegroundColorAttributeName: CGColor(srgbRed: 0.62, green: 0.66, blue: 0.74, alpha: 1.0),
        ]
        if let attr = CFAttributedStringCreate(kCFAllocatorDefault, subtitle as CFString, subAttrs as CFDictionary) {
            let line = CTLineCreateWithAttributedString(attr)
            var ascent: CGFloat = 0
            var descent: CGFloat = 0
            let lineWidth = CTLineGetTypographicBounds(line, &ascent, &descent, nil)
            let x = (CGFloat(width) - CGFloat(lineWidth)) / 2
            let y = (CGFloat(height) / 2) - fontSize * 0.9
            ctx.textPosition = CGPoint(x: x, y: y)
            CTLineDraw(line, ctx)
        }

        return try uploadTexture(device: device, pixels: pixels, width: width, height: height, bytesPerRow: bytesPerRow)
    }

    private static func uploadTexture(
        device: MTLDevice,
        pixels: [UInt8],
        width: Int,
        height: Int,
        bytesPerRow: Int
    ) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            throw MetalCompositorError.metalTextureCreationFailed
        }
        pixels.withUnsafeBytes { rawBuffer in
            guard let baseAddress = rawBuffer.baseAddress else { return }
            texture.replace(
                region: MTLRegionMake2D(0, 0, width, height),
                mipmapLevel: 0,
                withBytes: baseAddress,
                bytesPerRow: bytesPerRow
            )
        }
        return texture
    }
}
