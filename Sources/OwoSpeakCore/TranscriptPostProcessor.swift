import Foundation

/// Configuration for deterministic transcript post-processing stages.
///
/// Follow-up post-processing tickets (`#67` disfluencies) extend this value type
/// with opt-in flags while keeping the pipeline pure and zero-network.
public struct TranscriptPostProcessorConfig: Sendable, Equatable {
    /// Opt-in spoken contraction normalization (e.g., `wanna` -> `want to`, `gonna` -> `going to`).
    /// Defaults to `false` so spoken transcripts remain verbatim unless explicitly enabled.
    public var normalizeContractions: Bool

    public init(normalizeContractions: Bool = false) {
        self.normalizeContractions = normalizeContractions
    }
}

/// Pure, deterministic, zero-network (Zone B1) transcript post-processing pipeline.
///
/// Stages compose sequentially over dictation transcripts immediately after
/// `expandSnippets(in:snippets:)` in `SpeakController.finishCaptureSessionLocked`.
public enum TranscriptPostProcessor {
    public typealias Stage = @Sendable (String, TranscriptPostProcessorConfig) -> String

    /// Ordered default post-processing stages.
    /// Token stages (`#63`) run first so canonical hardware tokens, function keys, and modifier chords
    /// are preserved by subsequent contraction, lead-in, capitalization, and punctuation stages (`#65`).
    public static let defaultStages: [Stage] = [
        { text, _ in normalizeFunctionKeys(text) },
        { text, _ in normalizeHardwareTokens(text) },
        { text, _ in normalizeModifierChords(text) },
        { text, _ in normalizeHyphenatedModifiers(text) },
        { text, config in config.normalizeContractions ? normalizeContractions(text) : text },
        { text, _ in formatNoteLeadIns(text) },
        { text, _ in suppressFalseMidSentenceCapitalization(text) },
        { text, _ in restoreTerminalPunctuation(text) },
    ]

    /// Runs all configured post-processing stages in deterministic order.
    public static func process(
        _ text: String,
        config: TranscriptPostProcessorConfig = TranscriptPostProcessorConfig(),
        stages: [Stage] = defaultStages
    ) -> String {
        guard !text.isEmpty else { return text }
        return stages.reduce(text) { current, stage in
            stage(current, config)
        }
    }

    // MARK: - Stage 1: Function Keys (F1-F24)

    /// Normalizes spaced function keys (`F 1` through `F 24`) to canonical `F1`–`F24`,
    /// preserving word boundaries and camera apertures (e.g. `f 1.4`, `F 2.8`).
    public static func normalizeFunctionKeys(_ text: String) -> String {
        guard !text.isEmpty else { return text }
        let segments = tokenize(text)
        var out = ""
        out.reserveCapacity(text.count)
        var i = 0

        while i < segments.count {
            if case .word(let first) = segments[i],
               (first == "F" || first == "f"),
               i + 2 < segments.count,
               case .other(let sep) = segments[i + 1], isHorizontalSpace(sep),
               case .word(let num) = segments[i + 2], isFunctionKeyNumber(num),
               !isFollowedByDecimalFraction(segments, after: i + 2) {
                out.append("F")
                out.append(num)
                i += 3
            } else {
                out.append(segments[i].text)
                i += 1
            }
        }
        return out
    }

    // MARK: - Stage 2: Hardware Tokens

    private static let hardwarePatterns: [([String], String)] = [
        (["esp", "32", "s", "3"], "ESP32-S3"),
        (["esp", "32", "c", "3"], "ESP32-C3"),
        (["esp", "32", "c", "6"], "ESP32-C6"),
        (["esp", "32", "s3"], "ESP32-S3"),
        (["esp", "32", "c3"], "ESP32-C3"),
        (["esp", "32", "c6"], "ESP32-C6"),
        (["esp32", "s", "3"], "ESP32-S3"),
        (["esp32", "c", "3"], "ESP32-C3"),
        (["esp32", "c", "6"], "ESP32-C6"),
        (["esp32", "s3"], "ESP32-S3"),
        (["esp32", "c3"], "ESP32-C3"),
        (["esp32", "c6"], "ESP32-C6"),
        (["esp", "32"], "ESP32"),
        (["esp", "8266"], "ESP8266"),
        (["stm", "32"], "STM32"),
        (["rp", "2040"], "RP2040"),
        (["rp", "2350"], "RP2350"),
        (["nrf", "52840"], "nRF52840"),
        (["nrf", "52"], "nRF52"),
        (["i", "2", "c"], "I2C"),
        (["i2", "c"], "I2C"),
        (["usb", "c"], "USB-C"),
        (["rs", "232"], "RS-232"),
        (["rs", "485"], "RS-485"),
    ]

    /// Normalizes common spaced hardware/embedded tokens (e.g. `ESP 32` -> `ESP32`, `USB C` -> `USB-C`).
    public static func normalizeHardwareTokens(_ text: String) -> String {
        guard !text.isEmpty else { return text }
        let segments = tokenize(text)
        var out = ""
        out.reserveCapacity(text.count)
        var i = 0

        while i < segments.count {
            if case .word = segments[i], let match = matchHardwarePattern(segments, at: i) {
                out.append(match.replacement)
                i = match.nextIndex
            } else {
                out.append(segments[i].text)
                i += 1
            }
        }
        return out
    }

    // MARK: - Stage 3: Spoken Modifier Chords

    private static let modifierMap: [String: String] = [
        "command": "Command",
        "cmd": "Command",
        "control": "Control",
        "ctrl": "Control",
        "option": "Option",
        "alt": "Alt",
        "shift": "Shift",
    ]

    private static let singleWordNamedKeys: [String: String] = [
        "space": "Space",
        "spacebar": "Space",
        "tab": "Tab",
        "enter": "Enter",
        "escape": "Escape",
        "esc": "Escape",
        "delete": "Delete",
        "del": "Delete",
        "backspace": "Backspace",
    ]

    private static let spokenLetterMap: [String: String] = [
        "oh": "O",
        "bee": "B",
        "cee": "C",
        "dee": "D",
        "ef": "F",
        "eff": "F",
        "gee": "G",
        "aitch": "H",
        "jay": "J",
        "kay": "K",
        "el": "L",
        "ell": "L",
        "em": "M",
        "en": "N",
        "pee": "P",
        "cue": "Q",
        "ess": "S",
        "tee": "T",
        "vee": "V",
        "ex": "X",
        "zee": "Z",
        "zed": "Z",
    ]

    private static let shortcutCueWords: Set<String> = [
        "press", "pressing", "hit", "hitting", "tap", "tapping",
        "hold", "holding", "type", "typing", "bind", "binding",
        "map", "mapping", "trigger", "shortcut", "hotkey", "keybind",
        "chord", "use", "using",
    ]

    private static let determinerWords: Set<String> = [
        "the", "a", "an", "this", "that", "my", "your", "our", "their",
        "each", "every", "any", "some",
    ]

    private static let returnProseFollowers: Set<String> = [
        "code", "codes", "value", "values", "status", "type", "types",
        "early", "immediately", "zero", "true", "false", "nil", "null",
        "an", "a", "the", "error", "errors", "output", "result", "results",
    ]

    private static let digitProseFollowers: Set<String> = [
        "time", "times", "minute", "minutes", "second", "seconds",
        "hour", "hours", "day", "days", "week", "weeks", "month", "months",
        "year", "years", "line", "lines", "step", "steps", "percent",
        "px", "ms", "more", "less", "items", "things", "ways",
        "people", "users", "runs", "key", "keys",
    ]

    private static let clauseContinuations: Set<String> = [
        "to", "and", "or", "then",
    ]

    private enum ChordKeyKind {
        case namedKey
        case returnKey
        case spokenLetter
        case singleLetter
        case ambiguousLetter
        case digit
    }

    /// Normalizes spoken keyboard modifier chords (e.g. `command oh` -> `Command-O`,
    /// `command space` -> `Command-Space`, `control option w` -> `Control-Option-W`)
    /// with context guards so ordinary prose remains untouched.
    public static func normalizeModifierChords(_ text: String) -> String {
        guard !text.isEmpty else { return text }
        let segments = tokenize(text)
        var out = ""
        out.reserveCapacity(text.count)
        var i = 0

        while i < segments.count {
            guard case .word(let w) = segments[i], let firstMod = modifierMap[w.lowercased()] else {
                out.append(segments[i].text)
                i += 1
                continue
            }

            // Collect consecutive distinct modifiers separated by horizontal whitespace.
            // If a duplicate modifier appears immediately (e.g. "command command a"), emit
            // the duplicate run verbatim so accidental stutters are not mis-parsed as chords.
            var mods: [String] = [firstMod]
            var seenMods: Set<String> = [firstMod]
            var lastModIndex = i
            var hitDuplicateMod = false

            while lastModIndex + 2 < segments.count,
                  case .other(let sep) = segments[lastModIndex + 1], isHorizontalSpace(sep),
                  case .word(let nextWord) = segments[lastModIndex + 2],
                  let nextMod = modifierMap[nextWord.lowercased()] {
                if seenMods.contains(nextMod) {
                    hitDuplicateMod = true
                    lastModIndex += 2
                    break
                }
                mods.append(nextMod)
                seenMods.insert(nextMod)
                lastModIndex += 2
            }

            if hitDuplicateMod {
                for idx in i...lastModIndex {
                    out.append(segments[idx].text)
                }
                i = lastModIndex + 1
                continue
            }

            if lastModIndex + 2 < segments.count,
               case .other(let keySep) = segments[lastModIndex + 1], isHorizontalSpace(keySep),
               let target = parseChordKey(segments, at: lastModIndex + 2) {
                let prevWord = previousHorizontalWord(segments, before: i)
                let nextWord = nextHorizontalWord(segments, after: target.lastIndex)
                if shouldAcceptChord(mods: mods, keyKind: target.kind, prevWord: prevWord, nextWord: nextWord) {
                    out.append(mods.joined(separator: "-"))
                    out.append("-")
                    out.append(target.canonical)
                    i = target.lastIndex + 1
                    continue
                }
            }

            out.append(segments[i].text)
            i += 1
        }

        return out
    }

    // MARK: - Stage 4: Hyphenated Numeric & Spatial Modifiers

    private static let keyHeadNouns: Set<String> = [
        "pad", "pads", "macropad", "macropads", "macro",
        "keypad", "keypads", "keyboard", "keyboards",
        "deck", "decks", "chord", "chords", "combo", "combos",
        "shortcut", "shortcuts", "sequence", "sequences",
        "layout", "layouts", "cluster", "board", "boards",
        "module", "modules", "strip", "bar",
    ]

    private static let numericHardwareUnits: Set<String> = [
        "bit", "pin", "core", "channel", "band", "port", "button", "knob", "inch",
    ]

    private static let numericUnitStopwords: Set<String> = [
        "of", "to", "in", "on", "at", "for", "from", "with", "by", "or", "and",
        "is", "are", "was", "were", "be", "been", "being", "as", "if",
        "that", "which", "who", "than", "then", "when", "while", "into", "onto",
        "per", "each", "more", "less", "ago", "later", "earlier",
        "left", "right", "up", "down", "out", "off", "over", "under",
        "not", "no", "so", "but", "yet", "now", "here", "there",
        "it", "this", "these", "those", "a", "an", "the",
    ]

    private static let spatialHeadNouns: Set<String> = [
        "corner", "corners", "edge", "edges", "side", "sides",
        "quadrant", "quadrants", "button", "buttons", "key", "keys",
        "pad", "pads", "icon", "icons", "menu", "menus",
        "panel", "panels", "window", "windows", "tab", "tabs",
        "bar", "bars", "badge", "badges", "dot", "dots",
        "area", "region", "section", "slot", "cell", "tile",
        "switch", "switches", "pixel", "pixels", "knob", "dial", "encoder",
        "screen", "display", "overlay", "pill", "banner", "card", "box",
        "header", "footer", "toolbar", "control", "controls", "indicator", "widget",
    ]

    /// Normalizes attributive hyphenated numeric and spatial modifiers (e.g. `3 key pad` -> `3-key pad`,
    /// `32 bit audio` -> `32-bit audio`, `top right corner` -> `top-right corner`) while leaving
    /// non-attributive prose (`3 key points`, `move it to the top right.`) untouched.
    public static func normalizeHyphenatedModifiers(_ text: String) -> String {
        guard !text.isEmpty else { return text }
        let segments = tokenize(text)
        var out = ""
        out.reserveCapacity(text.count)
        var i = 0

        while i < segments.count {
            if i + 4 < segments.count,
               case .word(let first) = segments[i],
               case .other(let sep1) = segments[i + 1], isHorizontalSpace(sep1),
               case .word(let second) = segments[i + 2],
               case .other(let sep2) = segments[i + 3], isHorizontalSpace(sep2),
               case .word(let head) = segments[i + 4] {
                let secondLower = second.lowercased()
                let headLower = head.lowercased()

                // 1. "<N> key <pad|macropad|deck|chord|...>" -> "<N>-key <head>"
                if isPositiveIntegerToken(first), secondLower == "key", keyHeadNouns.contains(headLower) {
                    out.append(first)
                    out.append("-")
                    out.append(second)
                    i += 3
                    continue
                }

                // 2. "<N> <bit|pin|core|band|...> <noun>" -> "<N>-<unit> <noun>"
                if isPositiveIntegerToken(first),
                   numericHardwareUnits.contains(secondLower),
                   head.first?.isLetter == true,
                   !numericUnitStopwords.contains(headLower) {
                    out.append(first)
                    out.append("-")
                    out.append(second)
                    i += 3
                    continue
                }

                // 3. "<top|bottom> <left|right> <corner|button|key|...>" -> "<top|bottom>-<left|right> <head>"
                let firstLower = first.lowercased()
                if (firstLower == "top" || firstLower == "bottom"),
                   (secondLower == "left" || secondLower == "right"),
                   spatialHeadNouns.contains(headLower) {
                    out.append(first)
                    out.append("-")
                    out.append(second)
                    i += 3
                    continue
                }
            }

            out.append(segments[i].text)
            i += 1
        }

        return out
    }

    // MARK: - Stage 5: Opt-In Spoken Contraction Normalization (R-05 / #65)

    private static let informalContractionMap: [String: String] = [
        "wanna": "want to",
        "gonna": "going to",
        "gotta": "got to",
        "kinda": "kind of",
        "sorta": "sort of",
        "outta": "out of",
        "dunno": "don't know",
        "lemme": "let me",
        "gimme": "give me",
        "tryna": "trying to",
        "coulda": "could have",
        "woulda": "would have",
        "shoulda": "should have",
        "musta": "must have",
        "oughta": "ought to",
        "hafta": "have to",
        "betcha": "bet you",
    ]

    /// Expands informal spoken contractions (e.g., `wanna` -> `want to`, `gonna` -> `going to`)
    /// while preserving original casing, standard English contractions (`don't`, `it's`), and identifiers/paths.
    public static func normalizeContractions(_ text: String) -> String {
        guard !text.isEmpty else { return text }
        let segments = tokenize(text)
        var out = ""
        out.reserveCapacity(text.count + 16)

        for i in 0..<segments.count {
            guard case .word(let word) = segments[i],
                  let expansion = informalContractionMap[word.lowercased()],
                  !isAttachedToIdentifierOrPath(segments, wordStart: i, wordEnd: i) else {
                out.append(segments[i].text)
                continue
            }
            out.append(applyWordCase(from: word, to: expansion))
        }
        return out
    }

    // MARK: - Stage 6: Note: and Also note: Lead-Ins (R-05 / #65)

    private static let nonLeadInNoteFollowers: Set<String> = [
        "that", "to", "taking", "pad", "pads", "app", "apps", "card", "cards",
        "book", "books", "worthy", "paper", "sheet", "sheets", "in", "on",
        "at", "of", "for", "from", "about", "with", "by", "as", "or", "and",
    ]

    private static let bareNoteClauseStarters: Set<String> = [
        "this", "these", "those", "we", "it", "you", "they", "there", "here",
        "the", "if", "when", "all", "some", "no", "not", "please", "do", "don",
        "make", "check", "remember", "ensure", "verify", "keep", "use", "only",
        "never", "always", "can", "could", "should", "must", "need", "needs",
    ]

    private static let lowercaseTechnicalIdentifiers: Set<String> = [
        "owod", "xcodebuild", "launchctl", "swiftc", "swiftpm",
    ]

    /// Formats sentence- and line-initial `Note:` and `Also note:` lead-ins consistently,
    /// preserving mid-sentence uses (`Take a note...`) and grammatical clauses (`Note that...`, `Note to self...`).
    public static func formatNoteLeadIns(_ text: String) -> String {
        guard !text.isEmpty else { return text }
        let segments = tokenize(text)
        var out = ""
        out.reserveCapacity(text.count + 8)
        var i = 0
        var atBoundary = true

        while i < segments.count {
            if atBoundary, case .word(let first) = segments[i] {
                let firstLower = first.lowercased()
                var canonicalLead: String?
                var noteWordIndex: Int?

                if firstLower == "also",
                   i + 2 < segments.count,
                   case .other(let midSpace) = segments[i + 1], isHorizontalSpace(midSpace),
                   case .word(let second) = segments[i + 2], second.lowercased() == "note" {
                    canonicalLead = "Also note"
                    noteWordIndex = i + 2
                } else if firstLower == "note" {
                    canonicalLead = "Note"
                    noteWordIndex = i
                }

                if let lead = canonicalLead,
                   let noteIdx = noteWordIndex,
                   noteIdx + 2 < segments.count,
                   case .other(let sep) = segments[noteIdx + 1],
                   case .word(let bodyWord) = segments[noteIdx + 2] {
                    let isAlsoNote = (lead == "Also note")
                    if shouldRewriteNoteLeadIn(
                        sep: sep,
                        bodyWord: bodyWord,
                        isAlsoNote: isAlsoNote
                    ) {
                        out.append(lead)
                        out.append(": ")
                        let formattedBody = shouldCapitalizeAfterNoteLeadIn(
                            bodyWord,
                            at: noteIdx + 2,
                            segments: segments
                        ) ? capitalizeFirstLetter(bodyWord) : bodyWord
                        out.append(formattedBody)
                        i = noteIdx + 3
                        atBoundary = false
                        continue
                    }
                }
            }

            let seg = segments[i]
            out.append(seg.text)
            switch seg {
            case .word:
                atBoundary = false
            case .other(let s):
                if isSentenceOrLineBoundary(
                    s,
                    nextSegment: i + 1 < segments.count ? segments[i + 1] : nil,
                    treatColonAsBoundary: false
                ) {
                    atBoundary = true
                }
            }
            i += 1
        }

        return out
    }

    // MARK: - Stage 7: False Mid-Sentence Capitalization Suppression (R-05 / #65)

    /// Closed-class function words, contractions, and common non-proper clause starters that
    /// Apple `Speech.framework` falsely capitalizes after brief mid-sentence pauses.
    /// Excludes `I`/`I'm`/`I've`/`I'll`/`I'd`, `May` (month), and proper nouns; `a`, `will`, and `no`
    /// use additional contextual guards.
    private static let falseMidSentenceCapitalWords: Set<String> = [
        // Coordinating & subordinating conjunctions
        "and", "but", "or", "nor", "so", "yet", "because", "although", "though",
        "while", "whereas", "unless", "until", "since", "whether", "before",
        "after", "once", "whenever", "wherever", "if", "as", "than", "that",
        // Articles & determiners
        "the", "an", "this", "these", "those", "some", "any", "every", "each",
        "both", "either", "neither", "many", "much", "most", "several", "few",
        "such", "another", "other",
        // Pronouns & possessives (excluding standalone I and I-contractions)
        "you", "your", "yours", "yourself", "he", "him", "his", "himself",
        "she", "her", "hers", "herself", "it", "its", "itself",
        "we", "us", "our", "ours", "ourselves",
        "they", "them", "their", "theirs", "themselves",
        "me", "my", "mine", "myself",
        "who", "whom", "whose", "which", "what", "whatever", "whoever", "whichever",
        "someone", "somebody", "something", "anyone", "anybody", "anything",
        "everyone", "everybody", "everything", "nobody", "nothing",
        // Prepositions
        "in", "on", "at", "to", "for", "of", "with", "without", "by", "from",
        "into", "onto", "about", "above", "across", "against", "along", "among",
        "around", "behind", "below", "beneath", "beside", "between", "beyond",
        "during", "except", "inside", "near", "off", "out", "outside", "over",
        "past", "through", "throughout", "toward", "towards", "under",
        "underneath", "up", "upon", "via", "within",
        // Auxiliaries, modals & contractions (excluding May and context-guarded Will)
        "is", "am", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "having", "do", "does", "did", "doing",
        "would", "shall", "should", "can", "could", "might", "must",
        "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't",
        "don't", "doesn't", "didn't", "won't", "wouldn't", "shouldn't",
        "can't", "cannot", "couldn't", "mightn't", "mustn't",
        "it's", "that's", "there's", "here's", "what's", "who's", "let's",
        "we're", "we've", "we'll", "we'd", "they're", "they've", "they'll", "they'd",
        "you're", "you've", "you'll", "you'd", "he's", "she's", "he'll", "she'll", "he'd", "she'd",
        // Adverbs & pause connectors
        "then", "also", "just", "only", "even", "still", "already", "always",
        "never", "often", "usually", "sometimes", "really", "very", "quite",
        "rather", "pretty", "too", "here", "there", "where", "when", "why",
        "how", "now", "soon", "again", "instead", "otherwise", "however",
        "therefore", "moreover", "furthermore", "meanwhile", "actually",
        "basically", "probably", "definitely", "maybe", "perhaps", "not",
        "please", "especially", "specifically", "currently", "simply",
        "directly", "quickly", "slowly", "finally", "eventually", "immediately",
        "automatically", "manually", "locally", "mostly", "nearly", "almost",
        "roughly", "exactly",
        // High-frequency non-proper clause verbs
        "want", "wanted", "wants", "need", "needed", "needs",
        "make", "makes", "made", "making", "take", "takes", "took", "taking",
        "get", "gets", "got", "getting", "give", "gives", "gave", "giving",
        "use", "uses", "used", "using", "try", "tries", "tried", "trying",
        "keep", "keeps", "kept", "keeping", "check", "checks", "checked", "checking",
        "run", "runs", "ran", "running", "see", "sees", "saw", "seeing",
        "know", "knows", "knew", "think", "thinks", "thought",
        "look", "looks", "looked", "looking", "work", "works", "worked", "working",
        "go", "goes", "went", "going", "come", "comes", "came", "coming",
        "put", "puts", "putting", "set", "sets", "setting", "let", "lets", "letting",
        "add", "adds", "added", "adding", "remove", "removes", "removed", "removing",
        "fix", "fixes", "fixed", "fixing", "build", "builds", "built", "building",
        "test", "tests", "tested", "testing", "start", "starts", "started", "starting",
        "stop", "stops", "stopped", "stopping", "open", "opens", "opened", "opening",
        "close", "closes", "closed", "closing", "send", "sends", "sent", "sending",
        "read", "reads", "reading", "write", "writes", "wrote", "writing",
        "find", "finds", "found", "finding", "show", "shows", "showed", "showing",
        "tell", "tells", "told", "telling", "say", "says", "said", "saying",
        "call", "calls", "called", "calling", "move", "moves", "moved", "moving",
        "click", "clicks", "clicked", "clicking", "press", "presses", "pressed", "pressing",
        "type", "types", "typed", "typing", "verify", "ensure",
    ]

    private static let labelHeadNounsBeforeA: Set<String> = [
        "option", "plan", "grade", "type", "section", "part", "model", "usb",
        "class", "zone", "version", "test", "step", "tier", "phase", "group",
        "team", "node", "port", "pin", "channel", "track", "slot", "column",
        "row", "key", "level", "stage", "case", "item", "point", "line",
        "side", "end", "list", "set", "box", "unit", "file", "tab", "mode",
        "path", "drive", "bank", "card", "block", "field", "value", "series",
        "format", "category", "appendix", "figure", "table", "chart", "room",
        "gate", "terminal", "route", "suite", "floor", "wing",
    ]

    private static let subjectPronounsBeforeWill: Set<String> = [
        "i", "we", "you", "they", "he", "she", "it", "that", "this",
        "there", "who", "what", "which", "everyone", "somebody", "nobody",
    ]

    /// Suppresses pause-induced false mid-sentence capitalization on closed-class words and common
    /// non-proper clause starters while preserving proper nouns, standalone `I`, acronyms,
    /// `camelCase`/`PascalCase`, technical tokens, chords, and paths/identifiers.
    public static func suppressFalseMidSentenceCapitalization(_ text: String) -> String {
        guard !text.isEmpty else { return text }
        let segments = tokenize(text)
        var out = ""
        out.reserveCapacity(text.count)
        var i = 0
        var atBoundary = true

        while i < segments.count {
            guard case .word(let word) = segments[i] else {
                let sep = segments[i].text
                out.append(sep)
                if isSentenceOrLineBoundary(
                    sep,
                    nextSegment: i + 1 < segments.count ? segments[i + 1] : nil,
                    treatColonAsBoundary: true
                ) {
                    atBoundary = true
                }
                i += 1
                continue
            }

            // Treat apostrophe-joined contractions ("It's", "I'm", "Sarah's") as a single unit.
            let hasContractionSuffix: Bool
            let wordEnd: Int
            let fullLower: String
            if i + 2 < segments.count,
               case .other(let apos) = segments[i + 1], (apos == "'" || apos == "\u{2019}"),
               case .word(let suffix) = segments[i + 2] {
                hasContractionSuffix = true
                wordEnd = i + 2
                fullLower = "\(word.lowercased())'\(suffix.lowercased())"
            } else {
                hasContractionSuffix = false
                wordEnd = i
                fullLower = word.lowercased()
            }

            let shouldLowercase: Bool
            if !atBoundary,
               word != "I",
               isStrictTitleCaseWord(word),
               (!hasContractionSuffix || isAllLowercaseASCII(segments[wordEnd].text)),
               !isAttachedToIdentifierOrPath(segments, wordStart: i, wordEnd: wordEnd) {
                if fullLower == "a" {
                    let prevWord = previousHorizontalWord(segments, before: i)
                    let nextWord = nextHorizontalWord(segments, after: wordEnd)
                    shouldLowercase = nextWord != nil && !(prevWord.map { labelHeadNounsBeforeA.contains($0) } ?? false)
                } else if fullLower == "will" {
                    let prevWord = previousHorizontalWord(segments, before: i)
                    shouldLowercase = prevWord.map { subjectPronounsBeforeWill.contains($0) } ?? false
                } else if fullLower == "no" {
                    let nextIsDotOrDigit: Bool = {
                        if wordEnd + 1 < segments.count,
                           case .other(let sep) = segments[wordEnd + 1], sep.hasPrefix(".") {
                            return true
                        }
                        if let nextWord = nextHorizontalWord(segments, after: wordEnd),
                           nextWord.first?.isNumber == true {
                            return true
                        }
                        return false
                    }()
                    shouldLowercase = !nextIsDotOrDigit
                } else {
                    shouldLowercase = falseMidSentenceCapitalWords.contains(fullLower)
                }
            } else {
                shouldLowercase = false
            }

            if shouldLowercase {
                out.append(word.lowercased())
            } else {
                out.append(word)
            }
            if hasContractionSuffix {
                out.append(segments[i + 1].text)
                out.append(segments[i + 2].text)
                i += 3
            } else {
                i += 1
            }
            atBoundary = false
        }

        return out
    }

    // MARK: - Stage 8: Terminal Punctuation Restoration (R-05 / #65)

    private static let directQuestionAuxiliaries: Set<String> = [
        "is", "are", "was", "were", "am", "does", "did", "can", "could",
        "will", "would", "shall", "should", "might", "has", "had",
        "isn't", "aren't", "wasn't", "weren't", "doesn't", "didn't",
        "can't", "couldn't", "won't", "wouldn't", "shouldn't",
        "haven't", "hasn't", "hadn't",
    ]

    private static let doHaveQuestionSubjects: Set<String> = [
        "you", "we", "they", "i", "it", "he", "she", "the", "this", "that",
        "these", "those", "my", "our", "your", "their", "any", "all",
        "people", "users", "tests",
    ]

    private static let whQuestionContractions: Set<String> = [
        "what's", "when's", "where's", "who's", "why's", "how's",
    ]

    private static let whQuestionWords: Set<String> = [
        "what", "when", "where", "who", "whom", "whose", "which", "why", "how",
    ]

    private static let whAuxiliaryFollowers: Set<String> = [
        "is", "are", "was", "were", "do", "does", "did", "can", "could",
        "will", "would", "shall", "should", "have", "has", "had",
        "isn't", "aren't", "wasn't", "weren't", "don't", "doesn't", "didn't",
        "can't", "couldn't", "won't", "wouldn't", "shouldn't",
        "haven't", "hasn't", "hadn't",
    ]

    private static let whDirectQuestionFollowers: Set<String> = [
        "about", "else", "if", "next", "now", "happened", "went", "caused",
        "makes", "takes", "goes", "comes", "means", "gives", "needs", "works",
        "broke", "changed", "failed", "much", "many", "long", "far", "often",
        "fast", "soon", "old", "big", "high", "tall", "deep", "wide", "come",
        "time", "kind", "type", "sort", "color", "version", "port", "branch",
        "file", "model", "one", "ones", "way", "day", "year", "part", "step",
        "key", "shortcut",
    ]

    private static let subjectPronouns: Set<String> = [
        "i", "we", "you", "they", "he", "she", "it",
    ]

    private static let questionLeadInterjections: Set<String> = [
        "hey", "hi", "hello", "ok", "okay", "wait", "well", "so", "actually",
        "sorry", "btw", "excuse me", "by the way", "quick question",
    ]

    private static let questionTagEndings: [String] = [
        ", right", ", isn't it", ", aren't they", ", aren't you",
        ", don't you", ", doesn't it", ", didn't it", ", didn't you",
        ", won't it", ", won't you", ", can't we", ", can't you",
        ", shouldn't we", ", shouldn't it", ", wouldn't it", ", wouldn't you",
        ", correct", ", huh",
    ]

    /// Restores missing terminal `.` or `?` on multi-word dictation utterances without
    /// double-punctuating existing terminal marks or corrupting single tokens, bare chords, or trailing URLs.
    public static func restoreTerminalPunctuation(_ text: String) -> String {
        guard let lastNonWSIdx = text.lastIndex(where: { !$0.isWhitespace }) else {
            return text
        }
        let trimmedEnd = text[...lastNonWSIdx]
        let lastChar = text[lastNonWSIdx]

        if isTerminalPunctuationChar(lastChar) {
            return text
        }
        // Respect closing quotes/parens that already wrap terminal punctuation (e.g. `He said "hello."`).
        if isClosingWrapperChar(lastChar),
           lastNonWSIdx > text.startIndex,
           isTerminalPunctuationChar(text[text.index(before: lastNonWSIdx)]) {
            return text
        }

        let trimmed = trimmedEnd.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return text }

        // Do not append punctuation to bare trailing URLs.
        if let lastToken = trimmed.split(whereSeparator: \.isWhitespace).last {
            let lowerToken = lastToken.lowercased()
            if lowerToken.hasPrefix("http://") || lowerToken.hasPrefix("https://") {
                return text
            }
        }

        let finalSentence = extractFinalSentence(from: trimmed)
        let finalWordCount = finalSentence.split(whereSeparator: \.isWhitespace).count
        // Require >= 2 whitespace-delimited tokens so bare single tokens/shortcuts (`F12`, `ESP32`, `Command-O`) stay unpunctuated.
        guard finalWordCount >= 2 else { return text }

        let mark = isQuestionClause(finalSentence) ? "?" : "."
        let insertAt = text.index(after: lastNonWSIdx)
        var out = String(text[..<insertAt])
        out.append(mark)
        out.append(contentsOf: text[insertAt...])
        return out
    }

    // MARK: - Private Tokenization & Helpers

    private enum Segment {
        case word(String)
        case other(String)

        var text: String {
            switch self {
            case .word(let s), .other(let s): return s
            }
        }
    }

    private static func isWordChar(_ ch: Character) -> Bool {
        ch.isLetter || ch.isNumber || ch == "_"
    }

    private static func isHorizontalSpace(_ s: String) -> Bool {
        !s.isEmpty && s.allSatisfy { $0 == " " || $0 == "\t" }
    }

    private static func tokenize(_ text: String) -> [Segment] {
        var segments: [Segment] = []
        var cursor = text.startIndex
        while cursor < text.endIndex {
            let wordMode = isWordChar(text[cursor])
            var next = text.index(after: cursor)
            while next < text.endIndex && isWordChar(text[next]) == wordMode {
                next = text.index(after: next)
            }
            let slice = String(text[cursor..<next])
            segments.append(wordMode ? .word(slice) : .other(slice))
            cursor = next
        }
        return segments
    }

    private static func isFunctionKeyNumber(_ token: String) -> Bool {
        guard !token.isEmpty, token.first != "0", token.allSatisfy({ $0.isASCII && $0.isNumber }),
              let value = Int(token) else {
            return false
        }
        return (1...24).contains(value)
    }

    private static func isNormalizedFunctionKey(_ token: String) -> String? {
        guard token.count >= 2, let first = token.first, (first == "F" || first == "f") else {
            return nil
        }
        let rest = String(token.dropFirst())
        guard isFunctionKeyNumber(rest) else { return nil }
        return "F\(rest)"
    }

    private static func isFollowedByDecimalFraction(_ segments: [Segment], after index: Int) -> Bool {
        guard index + 2 < segments.count,
              case .other(let dot) = segments[index + 1], dot == ".",
              case .word(let frac) = segments[index + 2],
              let firstChar = frac.first, firstChar.isASCII && firstChar.isNumber else {
            return false
        }
        return true
    }

    private static func isPositiveIntegerToken(_ token: String) -> Bool {
        guard !token.isEmpty, token.count <= 4, token.first != "0" else { return false }
        return token.allSatisfy { $0.isASCII && $0.isNumber }
    }

    private static func matchHardwarePattern(
        _ segments: [Segment],
        at start: Int
    ) -> (replacement: String, nextIndex: Int)? {
        for (words, replacement) in hardwarePatterns {
            let neededEnd = start + (words.count * 2) - 2
            guard neededEnd < segments.count else { continue }
            var matched = true
            for offset in 0..<words.count {
                if offset > 0 {
                    guard case .other(let sep) = segments[start + offset * 2 - 1],
                          isHorizontalSpace(sep) else {
                        matched = false
                        break
                    }
                }
                guard case .word(let actual) = segments[start + offset * 2],
                      actual.lowercased() == words[offset] else {
                    matched = false
                    break
                }
            }
            if matched {
                return (replacement, neededEnd + 1)
            }
        }
        return nil
    }

    private static func parseChordKey(
        _ segments: [Segment],
        at index: Int
    ) -> (canonical: String, kind: ChordKeyKind, lastIndex: Int)? {
        guard index < segments.count, case .word(let first) = segments[index] else {
            return nil
        }
        let lower = first.lowercased()

        // Two-word key targets ("double u", "left/right/up/down arrow", "page up/down").
        if index + 2 < segments.count,
           case .other(let sep) = segments[index + 1], isHorizontalSpace(sep),
           case .word(let second) = segments[index + 2] {
            let secondLower = second.lowercased()
            if lower == "double" && secondLower == "u" {
                return ("W", .spokenLetter, index + 2)
            }
            if secondLower == "arrow" {
                switch lower {
                case "left": return ("Left", .namedKey, index + 2)
                case "right": return ("Right", .namedKey, index + 2)
                case "up": return ("Up", .namedKey, index + 2)
                case "down": return ("Down", .namedKey, index + 2)
                default: break
                }
            }
            if lower == "page" {
                if secondLower == "up" { return ("Page-Up", .namedKey, index + 2) }
                if secondLower == "down" { return ("Page-Down", .namedKey, index + 2) }
            }
        }

        if let named = singleWordNamedKeys[lower] {
            return (named, .namedKey, index)
        }
        if lower == "return" {
            return ("Return", .returnKey, index)
        }
        if let fKey = isNormalizedFunctionKey(first) {
            return (fKey, .namedKey, index)
        }
        if let spoken = spokenLetterMap[lower] {
            return (spoken, .spokenLetter, index)
        }
        if first.count == 1, let ch = first.first, ch.isASCII {
            if ch.isLetter {
                let upper = String(ch).uppercased()
                let kind: ChordKeyKind = (upper == "A" || upper == "I") ? .ambiguousLetter : .singleLetter
                return (upper, kind, index)
            }
            if ch.isNumber, !isFollowedByDecimalFraction(segments, after: index) {
                return (first, .digit, index)
            }
        }
        return nil
    }

    private static func previousHorizontalWord(_ segments: [Segment], before index: Int) -> String? {
        guard index >= 2,
              case .other(let sep) = segments[index - 1], isHorizontalSpace(sep),
              case .word(let prev) = segments[index - 2] else {
            return nil
        }
        return prev.lowercased()
    }

    private static func nextHorizontalWord(_ segments: [Segment], after index: Int) -> String? {
        guard index + 2 < segments.count,
              case .other(let sep) = segments[index + 1], isHorizontalSpace(sep),
              case .word(let next) = segments[index + 2] else {
            return nil
        }
        return next.lowercased()
    }

    private static func shouldAcceptChord(
        mods: [String],
        keyKind: ChordKeyKind,
        prevWord: String?,
        nextWord: String?
    ) -> Bool {
        let hasDeterminer = prevWord.map { determinerWords.contains($0) } ?? false
        if mods.count >= 2 {
            if keyKind == .ambiguousLetter, hasDeterminer, let nextWord, !clauseContinuations.contains(nextWord) {
                return false
            }
            return true
        }
        guard let mod = mods.first else { return false }
        let hasCue = prevWord.map { shortcutCueWords.contains($0) } ?? false

        switch keyKind {
        case .namedKey:
            return true
        case .returnKey:
            if hasDeterminer { return false }
            if let nextWord, returnProseFollowers.contains(nextWord) { return false }
            return true
        case .spokenLetter:
            if mod == "Option" || mod == "Shift" {
                return hasCue
            }
            return true
        case .singleLetter:
            if mod == "Option" || mod == "Shift" {
                return hasCue
            }
            return true
        case .ambiguousLetter:
            if hasDeterminer { return false }
            if mod == "Option" || mod == "Shift" {
                guard hasCue else { return false }
                return nextWord == nil || clauseContinuations.contains(nextWord!)
            }
            if nextWord == nil {
                return true
            }
            return hasCue && clauseContinuations.contains(nextWord!)
        case .digit:
            if let nextWord, digitProseFollowers.contains(nextWord) {
                return false
            }
            if mod == "Control" || mod == "Option" || mod == "Shift" {
                return hasCue
            }
            return true
        }
    }

    // MARK: - Private Helpers for Stages 5-8 (R-05 / #65)

    private static func isStrictTitleCaseWord(_ word: String) -> Bool {
        guard let first = word.first, first.isASCII && first.isUppercase else { return false }
        return word.dropFirst().allSatisfy { $0.isASCII && $0.isLowercase }
    }

    private static func isAllLowercaseASCII(_ word: String) -> Bool {
        !word.isEmpty && word.allSatisfy { $0.isASCII && $0.isLowercase }
    }

    private static func applyWordCase(from source: String, to replacement: String) -> String {
        guard !source.isEmpty else { return replacement }
        let letters = source.filter(\.isLetter)
        if !letters.isEmpty && letters.allSatisfy(\.isUppercase) && letters.count > 1 {
            return replacement.uppercased()
        }
        if source.first?.isUppercase == true {
            return capitalizeFirstLetter(replacement)
        }
        return replacement
    }

    private static func capitalizeFirstLetter(_ text: String) -> String {
        guard let first = text.first else { return text }
        return String(first).uppercased() + text.dropFirst()
    }

    private static func isAttachedToIdentifierOrPath(
        _ segments: [Segment],
        wordStart: Int,
        wordEnd: Int
    ) -> Bool {
        if wordStart > 0, case .other(let left) = segments[wordStart - 1], let last = left.last {
            if "-/\\_.@:#$`'\u{2019}".contains(last) {
                return true
            }
        }
        return isAttachedOnRightToIdentifierOrPath(segments, wordEnd: wordEnd)
    }

    private static func isAttachedOnRightToIdentifierOrPath(
        _ segments: [Segment],
        wordEnd: Int
    ) -> Bool {
        if wordEnd + 1 < segments.count, case .other(let right) = segments[wordEnd + 1], let first = right.first {
            if "-/\\_@`'\u{2019}".contains(first) {
                return true
            }
            if first == ".",
               right.count == 1,
               wordEnd + 2 < segments.count,
               case .word = segments[wordEnd + 2] {
                return true
            }
        }
        return false
    }

    private static func isSentenceOrLineBoundary(
        _ separator: String,
        nextSegment: Segment?,
        treatColonAsBoundary: Bool
    ) -> Bool {
        if separator.contains("\n") || separator.contains("\r") {
            return true
        }
        let endsWithSpace = separator.last?.isWhitespace == true
        if !endsWithSpace && nextSegment != nil {
            // Opening quote immediately after sentence/comma/colon + space (e.g. `He said, "And`).
            if let last = separator.last, (last == "\"" || last == "\u{201C}") {
                let beforeQuote = separator.dropLast().trimmingCharacters(in: .whitespaces)
                if beforeQuote.isEmpty || beforeQuote.last.map({ ".?!,:".contains($0) }) == true {
                    return true
                }
            }
            return false
        }
        for ch in separator {
            if ch == "." || ch == "?" || ch == "!" || ch == "\u{2026}" {
                return true
            }
            if treatColonAsBoundary && ch == ":" {
                return true
            }
        }
        return false
    }

    private static func shouldRewriteNoteLeadIn(
        sep: String,
        bodyWord: String,
        isAlsoNote: Bool
    ) -> Bool {
        guard !sep.contains("\n") && !sep.contains("\r") else { return false }
        let trimmedSep = sep.trimmingCharacters(in: .whitespaces)
        if trimmedSep == ":" || trimmedSep == "," || trimmedSep == "." ||
           trimmedSep == "-" || trimmedSep == "\u{2014}" || trimmedSep == "\u{2013}" {
            return true
        }
        guard isHorizontalSpace(sep) else { return false }
        let lowerBody = bodyWord.lowercased()
        if nonLeadInNoteFollowers.contains(lowerBody) {
            return false
        }
        if isAlsoNote {
            return true
        }
        // Bare `Note <word>`: require a clear clause starter or capitalized pause-split word.
        if bodyWord.first?.isUppercase == true {
            return true
        }
        return bareNoteClauseStarters.contains(lowerBody)
    }

    private static func shouldCapitalizeAfterNoteLeadIn(
        _ word: String,
        at index: Int,
        segments: [Segment]
    ) -> Bool {
        guard isAllLowercaseASCII(word), !lowercaseTechnicalIdentifiers.contains(word) else {
            return false
        }
        var wordEnd = index
        if index + 2 < segments.count,
           case .other(let apos) = segments[index + 1], (apos == "'" || apos == "\u{2019}"),
           case .word(let suffix) = segments[index + 2], isAllLowercaseASCII(suffix) {
            wordEnd = index + 2
        }
        return !isAttachedOnRightToIdentifierOrPath(segments, wordEnd: wordEnd)
    }

    private static func isTerminalPunctuationChar(_ ch: Character) -> Bool {
        ch == "." || ch == "?" || ch == "!" || ch == "\u{2026}" || ch == ":" || ch == ";"
    }

    private static func isClosingWrapperChar(_ ch: Character) -> Bool {
        ch == "\"" || ch == "'" || ch == "\u{201D}" || ch == "\u{2019}" || ch == ")" || ch == "]"
    }

    private static func extractFinalSentence(from trimmed: String) -> String {
        var boundaryAfter: String.Index = trimmed.startIndex
        var idx = trimmed.startIndex
        while idx < trimmed.endIndex {
            let ch = trimmed[idx]
            let next = trimmed.index(after: idx)
            if ch == "\n" || ch == "\r" {
                boundaryAfter = next
            } else if (ch == "." || ch == "?" || ch == "!" || ch == "\u{2026}"),
                      next < trimmed.endIndex,
                      trimmed[next].isWhitespace {
                boundaryAfter = next
            }
            idx = next
        }
        return trimmed[boundaryAfter...].trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func isQuestionClause(_ sentence: String) -> Bool {
        var clause = sentence.trimmingCharacters(in: .whitespacesAndNewlines)
        let lowerClause = clause.lowercased()
        if lowerClause.hasPrefix("also note:") {
            clause = String(clause.dropFirst("also note:".count)).trimmingCharacters(in: .whitespaces)
        } else if lowerClause.hasPrefix("note:") {
            clause = String(clause.dropFirst("note:".count)).trimmingCharacters(in: .whitespaces)
        }
        guard !clause.isEmpty else { return false }

        let normalizedApostrophes = clause.replacingOccurrences(of: "\u{2019}", with: "'")
        let lowerNormalized = normalizedApostrophes.lowercased()

        // 1. Tag questions (", right", ", doesn't it", ", isn't it", etc.).
        for tag in questionTagEndings where lowerNormalized.hasSuffix(tag) {
            return true
        }

        // 2. Strip optional leading interjection before comma ("Hey, how does this work").
        var effectiveClause = lowerNormalized
        if let commaIdx = effectiveClause.firstIndex(of: ",") {
            let lead = effectiveClause[..<commaIdx].trimmingCharacters(in: .whitespaces)
            if questionLeadInterjections.contains(lead) {
                effectiveClause = effectiveClause[effectiveClause.index(after: commaIdx)...]
                    .trimmingCharacters(in: .whitespaces)
            }
        }

        let words = effectiveClause
            .split(whereSeparator: \.isWhitespace)
            .map { $0.trimmingCharacters(in: CharacterSet(charactersIn: ",;:\"'()[]{}")) }
            .filter { !$0.isEmpty }
        guard words.count >= 2 else { return false }

        let first = words[0]
        let second = words[1]

        if directQuestionAuxiliaries.contains(first) {
            return true
        }
        if first == "do" || first == "don't" || first == "have" {
            return doHaveQuestionSubjects.contains(second)
        }
        if first == "may" {
            return second == "i" || second == "we"
        }
        if whQuestionContractions.contains(first) {
            return !effectiveClause.contains(",")
        }
        if whQuestionWords.contains(first) {
            guard !effectiveClause.contains(",") else { return false }
            if first == "who" || first == "whom" || first == "whose" {
                return !subjectPronouns.contains(second)
            }
            if whAuxiliaryFollowers.contains(second) || whDirectQuestionFollowers.contains(second) {
                return true
            }
            if words.count >= 3,
               !subjectPronouns.contains(second),
               whAuxiliaryFollowers.contains(words[2]) {
                return true
            }
        }
        return false
    }
}
