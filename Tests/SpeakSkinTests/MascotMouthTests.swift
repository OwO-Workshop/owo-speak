import XCTest
@testable import SpeakSkin

final class MascotMouthTests: XCTestCase {
    func testListeningMouthShapeMapping() {
        // Silent / quiet (< 0.12) -> closed
        XCTAssertEqual(PixelBiomeSkin.listeningMouthShape(rmsBands: [], reduceMotion: false), .closed)
        XCTAssertEqual(PixelBiomeSkin.listeningMouthShape(rmsBands: [0.0, 0.05, 0.11], reduceMotion: false), .closed)

        // Soft / medium speech (0.12 ..< 0.42) -> medium
        XCTAssertEqual(PixelBiomeSkin.listeningMouthShape(rmsBands: [0.12], reduceMotion: false), .medium)
        XCTAssertEqual(PixelBiomeSkin.listeningMouthShape(rmsBands: [0.05, 0.30, 0.41], reduceMotion: false), .medium)

        // Loud / active speech (>= 0.42) -> wide
        XCTAssertEqual(PixelBiomeSkin.listeningMouthShape(rmsBands: [0.42], reduceMotion: false), .wide)
        XCTAssertEqual(PixelBiomeSkin.listeningMouthShape(rmsBands: [0.1, 0.85, 0.2], reduceMotion: false), .wide)

        // reduceMotion -> steady medium regardless of energy
        XCTAssertEqual(PixelBiomeSkin.listeningMouthShape(rmsBands: [], reduceMotion: true), .medium)
        XCTAssertEqual(PixelBiomeSkin.listeningMouthShape(rmsBands: [0.02], reduceMotion: true), .medium)
        XCTAssertEqual(PixelBiomeSkin.listeningMouthShape(rmsBands: [0.95], reduceMotion: true), .medium)
    }

    func testPixelBiomeSkinRendersWaveformDrivenMouthRects() {
        let layout = SpeakSkinLayout()
        let ox = layout.statusBadge.x + 4.0
        let oy = layout.statusBadge.y + 5.0

        let skin = PixelBiomeSkin(biome: .sakuraShrine, reduceMotion: false)
        let silentPrims = skin.renderPrimitives(
            state: .listening(rmsBands: [0.02, 0.05], elapsedMs: 100, activeTarget: nil),
            layout: layout,
            phaseMs: 160,
            presentation: .full
        )
        let mediumPrims = skin.renderPrimitives(
            state: .listening(rmsBands: [0.25, 0.10], elapsedMs: 100, activeTarget: nil),
            layout: layout,
            phaseMs: 160,
            presentation: .full
        )
        let loudPrims = skin.renderPrimitives(
            state: .listening(rmsBands: [0.10, 0.70], elapsedMs: 100, activeTarget: nil),
            layout: layout,
            phaseMs: 0,
            presentation: .full
        )

        func hasMouthRect(_ prims: [SpeakDrawPrimitive], x: Double, y: Double, w: Double, h: Double) -> Bool {
            prims.contains { prim in
                if case .fillRect(let px, let py, let pw, let ph, _) = prim {
                    return px == x && py == y && pw == w && ph == h
                }
                return false
            }
        }

        // Silent -> 2x1 at (ox + 7, oy + 8) even at phaseMs = 160
        XCTAssertTrue(hasMouthRect(silentPrims, x: ox + 7.0, y: oy + 8.0, w: 2.0, h: 1.0))
        // Medium -> 2x2 at (ox + 7, oy + 8)
        XCTAssertTrue(hasMouthRect(mediumPrims, x: ox + 7.0, y: oy + 8.0, w: 2.0, h: 2.0))
        // Loud -> 4x3 at (ox + 6, oy + 8) even at phaseMs = 0
        XCTAssertTrue(hasMouthRect(loudPrims, x: ox + 6.0, y: oy + 8.0, w: 4.0, h: 3.0))

        // reduceMotion -> steady 2x2 at (ox + 7, oy + 8) even with loud bands
        let reducedSkin = PixelBiomeSkin(biome: .sakuraShrine, reduceMotion: true)
        let reducedPrims = reducedSkin.renderPrimitives(
            state: .listening(rmsBands: [0.95], elapsedMs: 100, activeTarget: nil),
            layout: layout,
            phaseMs: 160,
            presentation: .full
        )
        XCTAssertTrue(hasMouthRect(reducedPrims, x: ox + 7.0, y: oy + 8.0, w: 2.0, h: 2.0))
    }
}
