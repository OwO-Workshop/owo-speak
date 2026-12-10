import CoreVideo
import Foundation
import Testing
@testable import OwOCameraCore

@Suite("MetalOverlayCompositorTests")
struct MetalOverlayCompositorTests {
    private func makePixelBuffer(
        width: Int = 640,
        height: Int = 360,
        fillBGRA: (UInt8, UInt8, UInt8, UInt8) = (40, 80, 120, 255)
    ) throws -> CVPixelBuffer {
        var pixelBuffer: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &pixelBuffer
        )
        #expect(status == kCVReturnSuccess)
        let buffer = try #require(pixelBuffer)

        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        let base = try #require(CVPixelBufferGetBaseAddress(buffer)).assumingMemoryBound(to: UInt8.self)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        for y in 0..<height {
            let row = base.advanced(by: y * bytesPerRow)
            for x in 0..<width {
                let offset = x * 4
                row[offset] = fillBGRA.0
                row[offset + 1] = fillBGRA.1
                row[offset + 2] = fillBGRA.2
                row[offset + 3] = fillBGRA.3
            }
        }
        return buffer
    }

    private func readPixels(from buffer: CVPixelBuffer) throws -> [UInt8] {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        let base = try #require(CVPixelBufferGetBaseAddress(buffer)).assumingMemoryBound(to: UInt8.self)
        var result = [UInt8](repeating: 0, count: width * height * 4)
        for y in 0..<height {
            let src = base.advanced(by: y * bytesPerRow)
            let dstStart = y * width * 4
            for i in 0..<(width * 4) {
                result[dstStart + i] = src[i]
            }
        }
        return result
    }

    private func regionPixels(
        _ pixels: [UInt8],
        width: Int,
        xRange: Range<Int>,
        yRange: Range<Int>
    ) -> [UInt8] {
        var out: [UInt8] = []
        out.reserveCapacity(xRange.count * yRange.count * 4)
        for y in yRange {
            for x in xRange {
                let idx = (y * width + x) * 4
                out.append(contentsOf: pixels[idx..<(idx + 4)])
            }
        }
        return out
    }

    @Test("Off state leaves CVPixelBuffer pixels completely untouched")
    func offPassthroughUntouched() throws {
        let compositor = try MetalOverlayCompositor()
        let buffer = try makePixelBuffer()
        let before = try readPixels(from: buffer)

        try compositor.compositeInPlace(pixelBuffer: buffer, state: .off)
        let after = try readPixels(from: buffer)

        #expect(before == after)
    }

    @Test("Dictating and Recording composite distinct high-contrast badges in top-right")
    func dictatingAndRecordingBadgesDistinct() throws {
        let compositor = try MetalOverlayCompositor()
        let width = 640
        let height = 360

        let baselineBuffer = try makePixelBuffer(width: width, height: height)
        let baseline = try readPixels(from: baselineBuffer)

        let dictatingBuffer = try makePixelBuffer(width: width, height: height)
        try compositor.compositeInPlace(pixelBuffer: dictatingBuffer, state: .dictating)
        let dictating = try readPixels(from: dictatingBuffer)

        let recordingBuffer = try makePixelBuffer(width: width, height: height)
        try compositor.compositeInPlace(pixelBuffer: recordingBuffer, state: .recording)
        let recording = try readPixels(from: recordingBuffer)

        let topRightX = (width / 2)..<width
        let topRightY = 0..<(height / 3)
        let bottomLeftX = 0..<(width / 2)
        let bottomLeftY = (height / 2)..<height

        let baseTopRight = regionPixels(baseline, width: width, xRange: topRightX, yRange: topRightY)
        let dictTopRight = regionPixels(dictating, width: width, xRange: topRightX, yRange: topRightY)
        let recTopRight = regionPixels(recording, width: width, xRange: topRightX, yRange: topRightY)

        #expect(dictTopRight != baseTopRight)
        #expect(recTopRight != baseTopRight)
        #expect(dictTopRight != recTopRight)

        let baseBottomLeft = regionPixels(baseline, width: width, xRange: bottomLeftX, yRange: bottomLeftY)
        let dictBottomLeft = regionPixels(dictating, width: width, xRange: bottomLeftX, yRange: bottomLeftY)
        let recBottomLeft = regionPixels(recording, width: width, xRange: bottomLeftX, yRange: bottomLeftY)
        #expect(dictBottomLeft == baseBottomLeft)
        #expect(recBottomLeft == baseBottomLeft)

        var redDominantPixels = 0
        for i in stride(from: 0, to: recTopRight.count, by: 4) {
            let b = Int(recTopRight[i])
            let g = Int(recTopRight[i + 1])
            let r = Int(recTopRight[i + 2])
            if r > 180 && r - b > 80 && r - g > 80 {
                redDominantPixels += 1
            }
        }
        #expect(redDominantPixels > 20)
    }

    @Test("Disconnected fallback renders static No Camera card and composites active badge")
    func disconnectedCardAndActiveBadge() throws {
        let compositor = try MetalOverlayCompositor()
        let width = 640
        let height = 360

        let offCard = try makePixelBuffer(width: width, height: height, fillBGRA: (0, 0, 0, 0))
        try compositor.renderDisconnectedFrame(into: offCard, state: .off)
        let offPixels = try readPixels(from: offCard)

        let recCard = try makePixelBuffer(width: width, height: height, fillBGRA: (0, 0, 0, 0))
        try compositor.renderDisconnectedFrame(into: recCard, state: .recording)
        let recPixels = try readPixels(from: recCard)

        var brightCenterPixels = 0
        let centerX = (width / 4)..<(width * 3 / 4)
        let centerY = (height / 3)..<(height * 2 / 3)
        let centerRegion = regionPixels(offPixels, width: width, xRange: centerX, yRange: centerY)
        for i in stride(from: 0, to: centerRegion.count, by: 4) {
            if centerRegion[i + 2] > 150 && centerRegion[i + 1] > 150 && centerRegion[i] > 150 {
                brightCenterPixels += 1
            }
        }
        #expect(brightCenterPixels > 50)

        let topRightX = (width / 2)..<width
        let topRightY = 0..<(height / 3)
        let offTopRight = regionPixels(offPixels, width: width, xRange: topRightX, yRange: topRightY)
        let recTopRight = regionPixels(recPixels, width: width, xRange: topRightX, yRange: topRightY)
        #expect(offTopRight != recTopRight)

        var upperTitleBright = 0
        var lowerSubBright = 0
        for y in (height / 2 - 40)..<(height / 2) {
            for x in (width / 4)..<(width * 3 / 4) {
                let idx = (y * width + x) * 4
                if offPixels[idx + 2] > 180 && offPixels[idx + 1] > 180 {
                    upperTitleBright += 1
                }
            }
        }
        for y in (height / 2)..<(height / 2 + 60) {
            for x in (width / 4)..<(width * 3 / 4) {
                let idx = (y * width + x) * 4
                if offPixels[idx + 2] > 120 && offPixels[idx + 1] > 120 {
                    lowerSubBright += 1
                }
            }
        }
        #expect(upperTitleBright > 50)
        #expect(lowerSubBright > 20)
    }

    @Test("Source-to-destination composite copies off passthrough cleanly and overlays active state")
    func sourceToDestinationComposite() throws {
        let compositor = try MetalOverlayCompositor()
        let src = try makePixelBuffer(width: 640, height: 360)
        let dstOff = try makePixelBuffer(width: 640, height: 360, fillBGRA: (0, 0, 0, 0))
        let dstRec = try makePixelBuffer(width: 640, height: 360, fillBGRA: (0, 0, 0, 0))

        try compositor.composite(source: src, destination: dstOff, state: .off)
        try compositor.composite(source: src, destination: dstRec, state: .recording)

        let srcPixels = try readPixels(from: src)
        let offPixels = try readPixels(from: dstOff)
        let recPixels = try readPixels(from: dstRec)

        #expect(offPixels == srcPixels)
        #expect(recPixels != srcPixels)
    }
}
