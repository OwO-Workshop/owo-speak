import Foundation

/// Active meeting transcription session state.
public struct MeetingSession: Sendable, Equatable, Codable {
    public let id: String
    public let title: String
    public let startedAtMs: UInt64
    public var segments: [String]

    public init(id: String, title: String, startedAtMs: UInt64, segments: [String] = []) {
        self.id = id
        self.title = title
        self.startedAtMs = startedAtMs
        self.segments = segments
    }
}

/// Core display-blind `OwO Speak` orchestration controller.
///
/// Owns dictation & meeting state transitions, Tier 3 OLED hard-mute lifecycle,
/// opt-in `.owoe` vault persistence, `AbilityManifest` v2 registration, and `owod` `service.call` dispatch.
public final class SpeakController: @unchecked Sendable {
    private let lock = NSLock()
    public let vault: SpeakVault
    public let hardMute: HardMuteCoordinator
    public let audioSource: any AudioCaptureSource
    public let asrEngine: any ASREngine
    public let clock: any SpeakClock
    private let statePublisher: (@Sendable (StatePublishParams) -> Void)?

    private var state: SpeakState = .idle
    private var listeningStartedAtMs: UInt64?
    private var listeningTarget: String?
    private var listeningLanguage: String = "en"
    private var activeMeeting: MeetingSession?
    private var activeSkinID: String = "native-minimal"
    private var observers: [@Sendable (SpeakState) -> Void] = []

    public init(
        vault: SpeakVault,
        hardMute: HardMuteCoordinator,
        audioSource: any AudioCaptureSource,
        asrEngine: any ASREngine,
        clock: any SpeakClock = SystemUptimeClock(),
        statePublisher: (@Sendable (StatePublishParams) -> Void)? = nil
    ) {
        self.vault = vault
        self.hardMute = hardMute
        self.audioSource = audioSource
        self.asrEngine = asrEngine
        self.clock = clock
        self.statePublisher = statePublisher
    }

    public var currentState: SpeakState {
        lock.withLock { state }
    }

    public var currentSkinID: String {
        lock.withLock { activeSkinID }
    }

    public var currentMeeting: MeetingSession? {
        lock.withLock { activeMeeting }
    }

    public func addStateObserver(_ observer: @escaping @Sendable (SpeakState) -> Void) {
        lock.withLock { observers.append(observer) }
    }

    public func setActiveSkinID(_ skinID: String) {
        let snapshot = lock.withLock { () -> (SpeakState, String, String?) in
            activeSkinID = skinID
            return (state, activeSkinID, activeMeeting?.id)
        }
        publishStateProjection(snapshot.0, skin: snapshot.1, meetingID: snapshot.2)
    }

    /// Builds the canonical `AbilityManifest` v2 exposing `dictation.*`, `meeting.*`, and `speak.*`.
    public static func buildAbilityManifest() -> AbilityManifest {
        let commands: [CommandSpec] = [
            CommandSpec(
                name: "dictation.start",
                description: "Acquire Tier 3 OLED hard-mute and start local CoreML/ANE dictation.",
                inputSchema: [
                    "type": .string("object"),
                    "additionalProperties": .bool(false),
                    "properties": .object([
                        "active_target": .object(["type": .string("string")]),
                        "language": .object(["type": .string("string")]),
                    ]),
                ],
                riskTier: "write"
            ),
            CommandSpec(
                name: "dictation.stop",
                description: "Stop dictation, release Tier 3 hard-mute, transcribe locally, and persist record.",
                riskTier: "write"
            ),
            CommandSpec(
                name: "dictation.cancel",
                description: "Cancel active dictation and release Tier 3 OLED lease and hard-mute.",
                riskTier: "write",
                idempotent: true
            ),
            CommandSpec(
                name: "dictation.list",
                description: "List persisted local dictation transcripts.",
                riskTier: "read_only",
                idempotent: true
            ),
            CommandSpec(
                name: "dictation.read",
                description: "Read a persisted dictation transcript by ID.",
                inputSchema: [
                    "type": .string("object"),
                    "additionalProperties": .bool(false),
                    "required": .array([.string("id")]),
                    "properties": .object(["id": .object(["type": .string("string")])]),
                ],
                riskTier: "read_only",
                idempotent: true
            ),
            CommandSpec(
                name: "dictation.write",
                description: "Write or update a dictation transcript in the local 0600 or .owoe vault.",
                inputSchema: [
                    "type": .string("object"),
                    "additionalProperties": .bool(false),
                    "required": .array([.string("id"), .string("text")]),
                    "properties": .object([
                        "id": .object(["type": .string("string")]),
                        "text": .object(["type": .string("string")]),
                        "language": .object(["type": .string("string")]),
                    ]),
                ],
                riskTier: "write"
            ),
            CommandSpec(
                name: "dictation.delete",
                description: "Delete a persisted dictation transcript by ID.",
                inputSchema: [
                    "type": .string("object"),
                    "additionalProperties": .bool(false),
                    "required": .array([.string("id")]),
                    "properties": .object(["id": .object(["type": .string("string")])]),
                ],
                riskTier: "write"
            ),
            CommandSpec(
                name: "meeting.start",
                description: "Start a local meeting transcription session with Tier 3 hard-mute.",
                inputSchema: [
                    "type": .string("object"),
                    "additionalProperties": .bool(false),
                    "properties": .object([
                        "title": .object(["type": .string("string")]),
                        "language": .object(["type": .string("string")]),
                    ]),
                ],
                riskTier: "write"
            ),
            CommandSpec(
                name: "meeting.stop",
                description: "Stop the active meeting session, transcribe audio, and save meeting transcript.",
                riskTier: "write"
            ),
            CommandSpec(
                name: "meeting.status",
                description: "Return active meeting session metadata and current speak state.",
                riskTier: "read_only",
                idempotent: true
            ),
            CommandSpec(
                name: "meeting.list",
                description: "List persisted meeting transcripts.",
                riskTier: "read_only",
                idempotent: true
            ),
            CommandSpec(
                name: "meeting.read",
                description: "Read a persisted meeting transcript by ID.",
                inputSchema: [
                    "type": .string("object"),
                    "additionalProperties": .bool(false),
                    "required": .array([.string("id")]),
                    "properties": .object(["id": .object(["type": .string("string")])]),
                ],
                riskTier: "read_only",
                idempotent: true
            ),
            CommandSpec(
                name: "speak.status",
                description: "Return current OwO Speak state, active skin, encryption toggle, and mute status.",
                riskTier: "read_only",
                idempotent: true
            ),
            CommandSpec(
                name: "speak.capture",
                description: "Render the active SpeakSkin offscreen to an atomic 0600 PNG without Screen Recording TCC.",
                riskTier: "read_only",
                idempotent: true
            ),
            CommandSpec(
                name: "speak.inject",
                description: "Inject deterministic in-process WAV, key, pointer, and clock events without Accessibility TCC.",
                riskTier: "write"
            ),
            CommandSpec(
                name: "speak.skin_set",
                description: "Switch active SpeakSkin (subject to NATIVE_MINIMAL_ONLY guard).",
                inputSchema: [
                    "type": .string("object"),
                    "additionalProperties": .bool(false),
                    "required": .array([.string("skin")]),
                    "properties": .object(["skin": .object(["type": .string("string")])]),
                ],
                riskTier: "write",
                idempotent: true
            ),
        ]

        let events: [EventSpec] = [
            EventSpec(topic: "speak.state.changed", description: "Emitted when OwO Speak transitions between Idle, Listening, Transcribing, Done, and Error."),
            EventSpec(topic: "speak.audio.muted", description: "Emitted when Listening hard-mute activates or releases across Mux and Hardware."),
        ]

        let surfaces: [SurfaceSpec] = [
            SurfaceSpec(
                surface: "speak",
                path: "pill",
                title: "OwO Speak",
                description: "Floating Apple Silicon dictation overlay pill with pluggable SpeakSkin.",
                supportsCapture: true,
                supportsInject: true
            ),
        ]

        let macroLayers: [MacroLayerSpec] = [
            MacroLayerSpec(
                layerId: "speak.listening",
                whenState: MacroLayerTrigger(serviceId: "speak", key: "status", summaryState: "working"),
                ttlMs: OwoCtlConstants.maxOverlayTTLMs
            ),
        ]

        return AbilityManifest(
            commands: commands,
            events: events,
            surfaces: surfaces,
            macroLayers: macroLayers
        )
    }

    // MARK: - Dictation Lifecycle

    public func startDictation(activeTarget: String? = nil, language: String = "en") throws -> ActiveOverlayLease {
        // 1. Fail-closed Tier 3 OLED overlay lease + Mux/Hardware hard-mute BEFORE opening audio capture.
        let lease: ActiveOverlayLease
        do {
            lease = try hardMute.enterListening(title: "OwO Speak Dictation", activeTarget: activeTarget)
        } catch {
            transition(to: .error(code: .hardMuteUnavailable, plainMessage: String(describing: error)))
            throw error
        }

        let startMs = clock.nowMs()
        lock.withLock {
            listeningStartedAtMs = startMs
            listeningTarget = activeTarget
            listeningLanguage = language
        }

        // 2. Start audio capture; on failure, immediately release Tier 3 lease and hard-mute.
        do {
            try audioSource.startCapture { [weak self] frame in
                self?.onAudioFrame(frame)
            }
        } catch {
            hardMute.exitListening(reason: "dictation.capture_failed")
            lock.withLock { listeningStartedAtMs = nil }
            transition(to: .error(code: .audioCaptureFailed, plainMessage: "Audio capture failed: \(error)"))
            throw error
        }

        transition(to: .listening(rmsBands: [Float](repeating: 0.0, count: 8), elapsedMs: 0, activeTarget: activeTarget))
        return lease
    }

    public func stopDictation(overrideText: String? = nil) throws -> SpeakRecord {
        let samples = audioSource.stopCapture()
        // Release Tier 3 overlay lease and hard-mute as soon as mic capture stops.
        hardMute.exitListening(reason: "dictation.stop")

        let (startMs, target, lang) = lock.withLock { () -> (UInt64, String?, String) in
            let s = listeningStartedAtMs ?? clock.nowMs()
            listeningStartedAtMs = nil
            return (s, listeningTarget, listeningLanguage)
        }

        transition(to: .transcribing(progressHint: 0.5))

        let transcriptText: String
        let resolvedLang: String
        if let overrideText {
            transcriptText = overrideText
            resolvedLang = lang
        } else {
            do {
                let res = try asrEngine.transcribe(samples: samples, sampleRateHz: 16_000, language: lang)
                transcriptText = res.text
                resolvedLang = res.language
            } catch {
                transition(to: .error(code: .asrFailed, plainMessage: "ASR transcription failed: \(error)"))
                throw error
            }
        }

        let nowMs = clock.nowMs()
        let duration = nowMs >= startMs ? (nowMs - startMs) : 0
        let record = SpeakRecord(
            id: "dict-\(nowMs)-\(UUID().uuidString.prefix(8).lowercased())",
            kind: .dictation,
            text: transcriptText,
            createdAtMs: nowMs,
            durationMs: duration,
            language: resolvedLang,
            activeTarget: target
        )
        do {
            try vault.writeRecord(record)
        } catch {
            transition(to: .error(code: .vaultFailed, plainMessage: "Vault write failed: \(error)"))
            throw error
        }

        transition(to: .done(charCount: transcriptText.count, inserted: !transcriptText.isEmpty))
        return record
    }

    public func cancelDictation() {
        _ = audioSource.stopCapture()
        hardMute.exitListening(reason: "dictation.cancel")
        lock.withLock {
            listeningStartedAtMs = nil
            listeningTarget = nil
        }
        transition(to: .idle)
    }

    /// Updates elapsed Listening clock and renews Tier 3 OLED lease if approaching TTL.
    public func tick() throws {
        let listeningInfo = lock.withLock { () -> ([Float], UInt64, String?)? in
            guard case .listening(let bands, _, let target) = state, let start = listeningStartedAtMs else {
                return nil
            }
            let now = clock.nowMs()
            let elapsed = now >= start ? (now - start) : 0
            return (bands, elapsed, target)
        }
        if let info = listeningInfo {
            _ = try hardMute.renewIfNeeded()
            transition(to: .listening(rmsBands: info.0, elapsedMs: info.1, activeTarget: info.2))
        }
    }

    // MARK: - Meeting Lifecycle

    public func startMeeting(title: String = "Local Meeting", language: String = "en") throws -> MeetingSession {
        _ = try startDictation(activeTarget: "meeting:\(title)", language: language)
        let session = MeetingSession(
            id: "mtg-\(clock.nowMs())-\(UUID().uuidString.prefix(8).lowercased())",
            title: title,
            startedAtMs: clock.nowMs()
        )
        lock.withLock { activeMeeting = session }
        return session
    }

    public func stopMeeting(overrideText: String? = nil) throws -> SpeakRecord {
        guard let session = lock.withLock({ activeMeeting }) else {
            throw OwoCtlError.invalidParams("no active meeting session")
        }
        let samples = audioSource.stopCapture()
        hardMute.exitListening(reason: "meeting.stop")

        let lang = lock.withLock { () -> String in
            activeMeeting = nil
            listeningStartedAtMs = nil
            return listeningLanguage
        }

        transition(to: .transcribing(progressHint: 0.5))

        let text: String
        if let overrideText {
            text = overrideText
        } else {
            let res = try asrEngine.transcribe(samples: samples, sampleRateHz: 16_000, language: lang)
            text = res.text
        }
        let nowMs = clock.nowMs()
        let record = SpeakRecord(
            id: session.id,
            kind: .meeting,
            text: text,
            createdAtMs: nowMs,
            durationMs: nowMs >= session.startedAtMs ? (nowMs - session.startedAtMs) : 0,
            language: lang,
            activeTarget: session.title
        )
        try vault.writeRecord(record)
        transition(to: .done(charCount: text.count, inserted: false))
        return record
    }

    // MARK: - Service Call Router (`dictation.*`, `meeting.*`, `speak.*`)

    public func handleServiceCall(command: String, arguments: [String: JSONValue]) throws -> [String: JSONValue] {
        switch command {
        case "dictation.start", "speak.dictation_start":
            let lease = try startDictation(
                activeTarget: arguments["active_target"]?.stringValue,
                language: arguments["language"]?.stringValue ?? "en"
            )
            return [
                "state": .string(currentState.kindName),
                "lease_id": .string(lease.leaseId),
                "ttl_ms": .int(Int64(lease.ttlMs)),
                "audio_policy": .string(lease.audioPolicy),
            ]
        case "dictation.stop", "speak.dictation_stop":
            let rec = try stopDictation(overrideText: arguments["override_text"]?.stringValue)
            return try JSONValue.fromEncodable(rec)
        case "dictation.cancel", "speak.dictation_cancel":
            cancelDictation()
            return ["state": .string(currentState.kindName)]
        case "dictation.list", "speak.dictation_list":
            let recs = try vault.listRecords(kind: .dictation)
            return ["records": .array(try recs.map { .object(try JSONValue.fromEncodable($0)) })]
        case "dictation.read", "speak.dictation_read":
            guard let id = arguments["id"]?.stringValue else {
                throw OwoCtlError.invalidParams("dictation.read requires string 'id'")
            }
            let rec = try vault.readRecord(id: id, kind: .dictation)
            return try JSONValue.fromEncodable(rec)
        case "dictation.write", "speak.dictation_write":
            guard let id = arguments["id"]?.stringValue, let text = arguments["text"]?.stringValue else {
                throw OwoCtlError.invalidParams("dictation.write requires string 'id' and 'text'")
            }
            let rec = SpeakRecord(
                id: id,
                kind: .dictation,
                text: text,
                createdAtMs: clock.nowMs(),
                durationMs: 0,
                language: arguments["language"]?.stringValue ?? "en"
            )
            try vault.writeRecord(rec)
            return try JSONValue.fromEncodable(rec)
        case "dictation.delete", "speak.dictation_delete":
            guard let id = arguments["id"]?.stringValue else {
                throw OwoCtlError.invalidParams("dictation.delete requires string 'id'")
            }
            let deleted = try vault.deleteRecord(id: id, kind: .dictation)
            return ["deleted": .bool(deleted), "id": .string(id)]
        case "meeting.start", "speak.meeting_start":
            let session = try startMeeting(
                title: arguments["title"]?.stringValue ?? "Local Meeting",
                language: arguments["language"]?.stringValue ?? "en"
            )
            return try JSONValue.fromEncodable(session)
        case "meeting.stop", "speak.meeting_stop":
            let rec = try stopMeeting(overrideText: arguments["override_text"]?.stringValue)
            return try JSONValue.fromEncodable(rec)
        case "meeting.status", "speak.meeting_status":
            let active = currentMeeting
            return [
                "active": .bool(active != nil),
                "meeting_id": active.map { .string($0.id) } ?? .null,
                "state": .string(currentState.kindName),
            ]
        case "meeting.list", "speak.meeting_list":
            let recs = try vault.listRecords(kind: .meeting)
            return ["records": .array(try recs.map { .object(try JSONValue.fromEncodable($0)) })]
        case "meeting.read", "speak.meeting_read":
            guard let id = arguments["id"]?.stringValue else {
                throw OwoCtlError.invalidParams("meeting.read requires string 'id'")
            }
            let rec = try vault.readRecord(id: id, kind: .meeting)
            return try JSONValue.fromEncodable(rec)
        case "speak.status":
            let muteSnap = hardMute.snapshot
            return [
                "state": .string(currentState.kindName),
                "skin": .string(currentSkinID),
                "encrypt": .bool(vault.isEncryptionEnabled),
                "hard_muted": .bool(muteSnap.isMuted),
                "overlay_lease_id": muteSnap.activeLease.map { .string($0.leaseId) } ?? .null,
            ]
        default:
            throw OwoCtlError.invalidParams("unsupported command '\(command)'")
        }
    }

    private func onAudioFrame(_ frame: AudioFrame) {
        let next = lock.withLock { () -> SpeakState? in
            guard case .listening(_, _, let target) = state else { return nil }
            let start = listeningStartedAtMs ?? clock.nowMs()
            let now = clock.nowMs()
            let elapsed = now >= start ? (now - start) : 0
            return .listening(
                rmsBands: SpeakState.normalizedBands(frame.rmsBands),
                elapsedMs: elapsed,
                activeTarget: target
            )
        }
        if let next {
            transition(to: next)
        }
    }

    private func transition(to nextState: SpeakState) {
        let (obs, skin, meetingID) = lock.withLock { () -> ([@Sendable (SpeakState) -> Void], String, String?) in
            state = nextState
            return (observers, activeSkinID, activeMeeting?.id)
        }
        for cb in obs {
            cb(nextState)
        }
        publishStateProjection(nextState, skin: skin, meetingID: meetingID)
    }

    private func publishStateProjection(_ nextState: SpeakState, skin: String, meetingID: String?) {
        guard let statePublisher else { return }
        let params = StatePublishParams(
            serviceId: OwoCtlConstants.speakServiceID,
            key: "status",
            summaryState: nextState.summaryState,
            payload: nextState.toStatePayload(skin: skin, activeMeetingId: meetingID)
        )
        statePublisher(params)
    }
}
