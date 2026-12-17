import Foundation

/// Configuration for deterministic transcript post-processing stages.
///
/// Follow-up post-processing tickets (`#65` punctuation/casing/contractions, `#67` disfluencies)
/// extend this value type with opt-in flags while keeping the pipeline pure and zero-network.
public struct TranscriptPostProcessorConfig: Sendable, Equatable {
    public init() {}
}

/// Pure, deterministic, zero-network (Zone B1) transcript post-processing pipeline.
///
/// Stages compose sequentially over dictation transcripts immediately after
/// `expandSnippets(in:snippets:)` in `SpeakController.finishCaptureSessionLocked`.
public enum TranscriptPostProcessor {
    public typealias Stage = @Sendable (String, TranscriptPostProcessorConfig) -> String

    /// Ordered default post-processing stages.
    public static let defaultStages: [Stage] = [
        { text, _ in normalizeFunctionKeys(text) },
        { text, _ in normalizeHardwareTokens(text) },
        { text, _ in normalizeModifierChords(text) },
        { text, _ in normalizeHyphenatedModifiers(text) },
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
}
