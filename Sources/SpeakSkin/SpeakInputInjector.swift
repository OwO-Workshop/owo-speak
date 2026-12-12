import Foundation
import OwoSpeakCore

/// Result summary emitted by `speak.inject` (`CHARTER.md` §9).
public struct SpeakInjectReport: Sendable, Equatable, Codable {
    public let dispatched: [String]
    public let endClockMs: UInt64
    public let state: String
    public let skin: String
    public let hardMuted: Bool
    public let lastRecordID: String?

    enum CodingKeys: String, CodingKey {
        case dispatched
        case endClockMs = "end_clock_ms"
        case state
        case skin
        case hardMuted = "hard_muted"
        case lastRecordID = "last_record_id"
    }
}

/// Strictly in-process input & WAV fixture injector for `speak.inject` (`OwO-Workshop/owo-core-v2#2`).
///
/// Routes keyboard chords, pointer clicks (via `SpeakSkinLayout.hitTest`), WAV audio fixtures,
/// hardware keys, and deterministic clock steps (`advance_ms`) directly through `SpeakController`
/// with zero OS-global `CGEvent` synthesis and zero Accessibility TCC escalation.
public final class SpeakInputInjector: @unchecked Sendable {
    private let controller: SpeakController
    private let skinRegistry: SpeakSkinRegistry
    private let fixtureAudio: FixtureAudioCaptureSource?
    private let manualClock: ManualSpeakClock?
    private let layout: SpeakSkinLayout

    public init(
        controller: SpeakController,
        skinRegistry: SpeakSkinRegistry,
        fixtureAudio: FixtureAudioCaptureSource? = nil,
        manualClock: ManualSpeakClock? = nil,
        layout: SpeakSkinLayout = SpeakSkinLayout()
    ) {
        self.controller = controller
        self.skinRegistry = skinRegistry
        self.fixtureAudio = fixtureAudio
        self.manualClock = manualClock
        self.layout = layout
    }

    public func inject(batch: InjectBatchParams) throws -> SpeakInjectReport {
        try batch.validate()
        var dispatched: [String] = []
        var lastRecordID: String?

        for event in batch.events {
            switch event {
            case .keyDown(let key, _):
                let lower = key.lowercased()
                if lower == "fn" || lower == "talk" {
                    _ = try controller.startDictation(activeTarget: "inject:key_down")
                    dispatched.append("key_down:\(lower)->listening")
                } else {
                    dispatched.append("key_down:\(lower)")
                }

            case .keyUp(let key, _):
                let lower = key.lowercased()
                if (lower == "fn" || lower == "talk"), controller.currentState.isListening {
                    let rec = try controller.stopDictation()
                    lastRecordID = rec.id
                    dispatched.append("key_up:\(lower)->done:\(rec.id)")
                } else {
                    dispatched.append("key_up:\(lower)")
                }

            case .keyTap(let key, let modifiers, let count):
                let lower = key.lowercased()
                let hasCmd = modifiers.contains { $0.lowercased() == "cmd" || $0.lowercased() == "meta" || $0.lowercased() == "command" }
                if lower == "escape" || lower == "esc" {
                    controller.cancelDictation()
                    dispatched.append("key_tap:escape->idle")
                } else if (hasCmd && lower == "o") || lower == "fn" {
                    if controller.currentState.isListening {
                        let rec = try controller.stopDictation()
                        lastRecordID = rec.id
                        dispatched.append("key_tap:\(lower)x\(count)->done:\(rec.id)")
                    } else {
                        _ = try controller.startDictation(activeTarget: "inject:key_tap")
                        dispatched.append("key_tap:\(lower)x\(count)->listening")
                    }
                } else {
                    dispatched.append("key_tap:\(lower)x\(count)")
                }

            case .keyHold(let key, _, let durationMs):
                let lower = key.lowercased()
                if lower == "fn" || lower == "talk" {
                    _ = try controller.startDictation(activeTarget: "inject:key_hold")
                    manualClock?.advance(byMs: durationMs)
                    try controller.tick()
                    dispatched.append("key_hold:\(lower):\(durationMs)ms->listening")
                } else {
                    manualClock?.advance(byMs: durationMs)
                    dispatched.append("key_hold:\(lower):\(durationMs)ms")
                }

            case .text(let value):
                if controller.currentState.isListening {
                    let rec = try controller.stopDictation(overrideText: value)
                    lastRecordID = rec.id
                    dispatched.append("text->done:\(rec.id)")
                } else {
                    dispatched.append("text:ignored_not_listening")
                }

            case .pointerClick(let x, let y, _, _, let targetId):
                let resolvedPoint: (Double, Double)
                if let targetId, let rect = layout.rect(forTargetID: targetId) {
                    resolvedPoint = (rect.centerX, rect.centerY)
                } else {
                    resolvedPoint = (x, y)
                }
                if let hit = layout.hitTest(x: resolvedPoint.0, y: resolvedPoint.1) {
                    if hit.id == "cancel_button" {
                        controller.cancelDictation()
                        dispatched.append("pointer_click:cancel_button->idle")
                    } else if hit.id == "status_badge" {
                        if controller.currentState.isListening {
                            let rec = try controller.stopDictation()
                            lastRecordID = rec.id
                            dispatched.append("pointer_click:status_badge->done:\(rec.id)")
                        } else {
                            _ = try controller.startDictation(activeTarget: "inject:status_badge")
                            dispatched.append("pointer_click:status_badge->listening")
                        }
                    } else {
                        dispatched.append("pointer_click:\(hit.id)")
                    }
                } else {
                    dispatched.append("pointer_click:miss")
                }

            case .audioFixture(let path):
                let frame = try WavFixtureLoader.load(fromPath: path)
                if !controller.currentState.isListening {
                    _ = try controller.startDictation(activeTarget: "inject:audio_fixture")
                }
                fixtureAudio?.feed(frame: frame)
                dispatched.append("audio_fixture:\(frame.samples.count)samples")

            case .hardwareKey(let keyId, let pressed):
                if keyId == "k1" || keyId == "talk" {
                    if pressed {
                        _ = try controller.startDictation(activeTarget: "hw:\(keyId)")
                        dispatched.append("hardware_key:\(keyId):down->listening")
                    } else if controller.currentState.isListening {
                        let rec = try controller.stopDictation()
                        lastRecordID = rec.id
                        dispatched.append("hardware_key:\(keyId):up->done:\(rec.id)")
                    }
                } else {
                    dispatched.append("hardware_key:\(keyId):\(pressed ? "down" : "up")")
                }

            case .advanceMs(let ms):
                manualClock?.advance(byMs: ms)
                try controller.tick()
                dispatched.append("advance_ms:\(ms)")
            }
        }

        return SpeakInjectReport(
            dispatched: dispatched,
            endClockMs: controller.clock.nowMs(),
            state: controller.currentState.kindName,
            skin: skinRegistry.currentSkin.id.rawValue,
            hardMuted: controller.hardMute.snapshot.isMuted,
            lastRecordID: lastRecordID
        )
    }
}
