import Foundation
import OwoSpeakCore
import XCTest

final class TranscriptPostProcessorTests: XCTestCase {

    // MARK: - 1. Function Keys (F1-F24)

    func testNormalizeFunctionKeysPositiveCases() {
        XCTAssertEqual(TranscriptPostProcessor.process("Press F 14 to start"), "Press F14 to start")
        XCTAssertEqual(TranscriptPostProcessor.process("Bind F 14, F 15, and F 16."), "Bind F14, F15, and F16.")
        XCTAssertEqual(TranscriptPostProcessor.process("Hit f 1 through f 24"), "Hit F1 through F24")
        XCTAssertEqual(TranscriptPostProcessor.process("F 12"), "F12")
        XCTAssertEqual(TranscriptPostProcessor.process("F   19"), "F19")
    }

    func testNormalizeFunctionKeysNegativeProseAndBounds() {
        let unchanged = [
            "F 0 is out of bounds",
            "F 25 is out of bounds",
            "F 150 truck",
            "F 01 padded",
            "if 14 people arrive",
            "of 12 items",
            "shelf 3 on the wall",
            "shot at f 1.4 and F 2.8 aperture",
            "F 14th floor",
            "F14 already normalized",
            "line one F\n14 line two",
        ]
        for input in unchanged {
            XCTAssertEqual(
                TranscriptPostProcessor.normalizeFunctionKeys(input),
                input,
                "Function key stage should not modify: \(input)"
            )
        }
    }

    // MARK: - 2. Hardware Tokens

    func testNormalizeHardwareTokensPositiveCases() {
        XCTAssertEqual(TranscriptPostProcessor.process("Flash the ESP 32 board"), "Flash the ESP32 board")
        XCTAssertEqual(TranscriptPostProcessor.process("Using esp 32 s 3 and ESP 32 C3"), "Using ESP32-S3 and ESP32-C3")
        XCTAssertEqual(TranscriptPostProcessor.process("Upgrade ESP 32 C 6 and ESP 8266"), "Upgrade ESP32-C6 and ESP8266")
        XCTAssertEqual(TranscriptPostProcessor.process("Debug STM 32, RP 2040, and RP 2350"), "Debug STM32, RP2040, and RP2350")
        XCTAssertEqual(TranscriptPostProcessor.process("Pair nRF 52 and nrf 52840 over I 2 C"), "Pair nRF52 and nRF52840 over I2C")
        XCTAssertEqual(TranscriptPostProcessor.process("Plug into USB C or RS 232 and RS 485"), "Plug into USB-C or RS-232 and RS-485")
    }

    func testNormalizeHardwareTokensNegativeCases() {
        let unchanged = [
            "I use USB a lot at work",
            "ESP 320 is not a standard chip",
            "myESP 32 identifier",
            "ESP32 already normalized",
            "USB-C already normalized",
            "I2C already normalized",
        ]
        for input in unchanged {
            XCTAssertEqual(
                TranscriptPostProcessor.normalizeHardwareTokens(input),
                input,
                "Hardware token stage should not modify: \(input)"
            )
        }
    }

    // MARK: - 3. Spoken Modifier Chords

    func testNormalizeModifierChordsPositiveCases() {
        XCTAssertEqual(TranscriptPostProcessor.process("command oh"), "Command-O")
        XCTAssertEqual(TranscriptPostProcessor.process("press command oh to open"), "press Command-O to open")
        XCTAssertEqual(TranscriptPostProcessor.process("command o"), "Command-O")
        XCTAssertEqual(TranscriptPostProcessor.process("command space"), "Command-Space")
        XCTAssertEqual(TranscriptPostProcessor.process("Press command space, then type."), "Press Command-Space, then type.")
        XCTAssertEqual(TranscriptPostProcessor.process("control option w"), "Control-Option-W")
        XCTAssertEqual(TranscriptPostProcessor.process("command shift p"), "Command-Shift-P")
        XCTAssertEqual(TranscriptPostProcessor.process("command shift 4"), "Command-Shift-4")
        XCTAssertEqual(TranscriptPostProcessor.process("command option escape"), "Command-Option-Escape")
        XCTAssertEqual(TranscriptPostProcessor.process("control shift i"), "Control-Shift-I")
        XCTAssertEqual(TranscriptPostProcessor.process("command shift a"), "Command-Shift-A")
        XCTAssertEqual(TranscriptPostProcessor.process("command option shift f 16"), "Command-Option-Shift-F16")
        XCTAssertEqual(TranscriptPostProcessor.process("press command f 14"), "press Command-F14")
        XCTAssertEqual(TranscriptPostProcessor.process("hit command c and command v"), "hit Command-C and Command-V")
        XCTAssertEqual(TranscriptPostProcessor.process("use cmd k or ctrl d"), "use Command-K or Control-D")
        XCTAssertEqual(TranscriptPostProcessor.process("use option space and shift tab"), "use Option-Space and Shift-Tab")
        XCTAssertEqual(TranscriptPostProcessor.process("press alt tab and shift enter"), "press Alt-Tab and Shift-Enter")
        XCTAssertEqual(TranscriptPostProcessor.process("command delete and command backspace"), "Command-Delete and Command-Backspace")
        XCTAssertEqual(TranscriptPostProcessor.process("command left arrow and option right arrow"), "Command-Left and Option-Right")
        XCTAssertEqual(TranscriptPostProcessor.process("command double u and command cue"), "Command-W and Command-Q")
        XCTAssertEqual(TranscriptPostProcessor.process("command zee and command zed"), "Command-Z and Command-Z")
        XCTAssertEqual(TranscriptPostProcessor.process("press command a to select all"), "press Command-A to select all")
        XCTAssertEqual(TranscriptPostProcessor.process("select all with command a"), "select all with Command-A")
        XCTAssertEqual(TranscriptPostProcessor.process("use command a, then command c."), "use Command-A, then Command-C.")
        XCTAssertEqual(TranscriptPostProcessor.process("hit command i"), "hit Command-I")
        XCTAssertEqual(TranscriptPostProcessor.process("press option c"), "press Option-C")
        XCTAssertEqual(TranscriptPostProcessor.process("hit shift a"), "hit Shift-A")
    }

    func testNormalizeModifierChordsNegativeProseCases() {
        let unchanged = [
            "run the command in the terminal",
            "give the command a quick test",
            "give the command a name",
            "the command I ran failed",
            "the control I had was limited",
            "we want to control a drone",
            "shift a little to the left",
            "shift left on security testing",
            "that was the only option left",
            "the option I picked works well",
            "choose option A or option B",
            "option C is the fallback",
            "command and control server",
            "the command queue is full",
            "let the command return early",
            "check the command return code",
            "oh, that command worked great",
            "open the command line tool",
            "he lost control 3 times yesterday",
            "took control 5 minutes ago",
            "we need more space for the command",
            "command command a",
            "the control option a user chose",
            "command 1.5 seconds ago",
            "the control panel is open",
            "a shift in focus",
        ]
        for input in unchanged {
            XCTAssertEqual(
                TranscriptPostProcessor.process(input),
                input,
                "Post-processor should not corrupt prose: \(input)"
            )
        }
    }

    // MARK: - 4. Hyphenated Numeric & Spatial Modifiers

    func testNormalizeHyphenatedModifiersPositiveCases() {
        XCTAssertEqual(TranscriptPostProcessor.process("the 3 key pad works"), "the 3-key pad works")
        XCTAssertEqual(TranscriptPostProcessor.process("use a 3 key macro pad"), "use a 3-key macro pad")
        XCTAssertEqual(TranscriptPostProcessor.process("build a 6 key macropad"), "build a 6-key macropad")
        XCTAssertEqual(TranscriptPostProcessor.process("map the 12 key deck"), "map the 12-key deck")
        XCTAssertEqual(TranscriptPostProcessor.process("a 2 key shortcut and 3 key chord"), "a 2-key shortcut and 3-key chord")
        XCTAssertEqual(TranscriptPostProcessor.process("32 bit audio and 64 bit build"), "32-bit audio and 64-bit build")
        XCTAssertEqual(TranscriptPostProcessor.process("32 band RMS and 8 pin header"), "32-band RMS and 8-pin header")
        XCTAssertEqual(TranscriptPostProcessor.process("14 inch display"), "14-inch display")
        XCTAssertEqual(TranscriptPostProcessor.process("in the top right corner"), "in the top-right corner")
        XCTAssertEqual(TranscriptPostProcessor.process("click the top left button"), "click the top-left button")
        XCTAssertEqual(TranscriptPostProcessor.process("the bottom right icon"), "the bottom-right icon")
        XCTAssertEqual(TranscriptPostProcessor.process("open the bottom left menu"), "open the bottom-left menu")
        XCTAssertEqual(TranscriptPostProcessor.process("Top right key"), "Top-right key")
    }

    func testNormalizeHyphenatedModifiersNegativeProseCases() {
        let unchanged = [
            "there are 3 key points to discuss",
            "the 2 key features shipped today",
            "press the 3 key to continue",
            "only 1 bit is set",
            "toggle 1 pin on the board",
            "it uses 1 core to run",
            "move it to the top right.",
            "in the top right of the screen",
            "from top left to bottom right",
            "on top right away",
            "3-key pad already hyphenated",
            "top-right corner already hyphenated",
        ]
        for input in unchanged {
            XCTAssertEqual(
                TranscriptPostProcessor.process(input),
                input,
                "Hyphenated modifier stage should not corrupt prose: \(input)"
            )
        }
    }

    // MARK: - 5. Combined Utterances, Idempotency & Pipeline Composability

    func testCombinedTechnicalUtteranceAndIdempotency() {
        let input = "Bind F 14, F 15, and F 16 on the 3 key pad with an ESP 32 using command oh and control option w in the top right corner."
        let expected = "Bind F14, F15, and F16 on the 3-key pad with an ESP32 using Command-O and Control-Option-W in the top-right corner."
        let once = TranscriptPostProcessor.process(input)
        XCTAssertEqual(once, expected)
        XCTAssertEqual(TranscriptPostProcessor.process(once), expected, "Pipeline must be idempotent")
        XCTAssertEqual(TranscriptPostProcessor.process(""), "")
        XCTAssertEqual(TranscriptPostProcessor.process("   "), "   ")
    }

    func testCustomStageCompositionForFollowUpPipelines() {
        let customStage: TranscriptPostProcessor.Stage = { text, _ in
            text.hasSuffix(".") ? text : "\(text)."
        }
        let result = TranscriptPostProcessor.process(
            "flash ESP 32 with command space",
            stages: TranscriptPostProcessor.defaultStages + [customStage]
        )
        XCTAssertEqual(result, "flash ESP32 with Command-Space.")
    }

    // MARK: - 6. End-to-End SpeakController Integration After expandSnippets()

    func testSpeakControllerRunsPostProcessorAfterSnippetExpansion() throws {
        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("owo-speak-postproc-\(UUID().uuidString.lowercased())", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }

        let clock = ManualSpeakClock(initialMs: 1_000)
        let broker = MockHardwareOverlayBroker()
        let coordinator = HardMuteCoordinator(broker: broker, clock: clock, config: try OverlayLeaseConfig())
        let vault = try SpeakVault(rootDirectory: tmpRoot, encrypt: false, keyStore: InMemoryKeyStore())
        try vault.upsertSnippet(SpeakSnippetRecord(
            id: "snip-board",
            trigger: "my board",
            expansion: "ESP 32 on a 3 key pad",
            enabled: true,
            created_at_ms: 1_000,
            updated_at_ms: 1_000
        ))

        let audio = FixtureAudioCaptureSource()
        let controller = SpeakController(
            vault: vault,
            hardMute: coordinator,
            audioSource: audio,
            asrEngine: FixtureASREngine(
                transcript: "Program my board and press F 14 or command oh in the top right corner"
            ),
            clock: clock
        )

        _ = try controller.startDictation(activeTarget: "Editor")
        let samples = (0..<1_600).map { Float(sin(Double($0) * 0.15) * 0.4) }
        audio.feed(frame: AudioFrame(samples: samples, sampleRateHz: 16_000))
        let rec = try controller.stopDictation()

        let expected = "Program ESP32 on a 3-key pad and press F14 or Command-O in the top-right corner"
        XCTAssertEqual(rec.text, expected)
        let persisted = try vault.readRecord(id: rec.id, kind: .dictation)
        XCTAssertEqual(persisted.text, expected)

        // Meeting transcripts stay verbatim (only dictation runs snippet expansion + post-processing).
        let meetingController = SpeakController(
            vault: vault,
            hardMute: coordinator,
            audioSource: audio,
            asrEngine: FixtureASREngine(transcript: "ESP 32 and F 14 in meeting"),
            clock: clock
        )
        _ = try meetingController.startMeeting(title: "Sync")
        audio.feed(frame: AudioFrame(samples: samples, sampleRateHz: 16_000))
        let meetingRec = try meetingController.stopMeeting()
        XCTAssertEqual(meetingRec.text, "ESP 32 and F 14 in meeting")
    }
}
