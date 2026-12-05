// Optional macOS 26 zero-download fallback shim (`apple-speech-macos26` feature).
//
// Constraints enforced here:
// - Strictly guarded with `#if OWO_MACOS26_SPEECH_SDK` and `if #available(macOS 26.0, *)`.
// - Uses `DictationTranscriber` (NOT `SpeechTranscriber`) so
//   `AnalysisContext.contextualStrings[.general]` (<= 100 terms) actually biases output.
// - Checks `DictationTranscriber.installedLocales` before analyzing and fails closed when
//   assets are missing (never triggers background network downloads silently).
// - Zero force unwraps or `try!`.

import AVFoundation
import CoreMedia
import Foundation
import Speech

/// FFI status: success; the transcript (possibly empty) is in the output buffer.
private let kSpeechOk: Int32 = 0
/// FFI status: the OS or SDK has no on-device Apple Speech; Rust maps it to `BackendUnavailable`.
private let kSpeechOsUnsupported: Int32 = 1
/// FFI status: locale assets or Speech Recognition permission missing; also `BackendUnavailable`.
private let kSpeechAssetMissing: Int32 = 2
/// FFI status: a null pointer, empty audio or a too-small output buffer was passed, or the PCM
/// buffer could not be allocated.
private let kSpeechInvalidArg: Int32 = 3
/// FFI status: recognition or audio conversion failed or timed out; the message is in `errBuf`.
private let kSpeechInferenceFailed: Int32 = 4
/// Most contextual strings forwarded; mirrors the Rust-side `MAX_APPLE_CONTEXTUAL_STRINGS` cap.
private let kMaxContextualStrings: Int = 100
/// 200 ms of 16 kHz mono silence padded at both segment boundaries, so edge phonemes aren't clipped.
private let kSilencePadSamples: Int = 3_200

/// Returns `samples` with `kSilencePadSamples` zeros added before and after.
private func padSamplesWithSilence(_ samples: [Float]) -> [Float] {
    var padded = [Float](repeating: 0.0, count: samples.count + (kSilencePadSamples * 2))
    padded.replaceSubrange(kSilencePadSamples..<(kSilencePadSamples + samples.count), with: samples)
    return padded
}

/// Copies `text` as NUL-terminated UTF-8 into `buffer`, truncated to `capacity - 1` bytes.
///
/// Returns the bytes written (without the NUL); writes nothing and returns 0 for a null buffer or
/// capacity below 2. Truncation may split a multi-byte character; Rust decodes it lossily.
private func writeUtf8(
    _ text: String,
    buffer: UnsafeMutablePointer<UInt8>?,
    capacity: Int
) -> Int {
    guard let buffer, capacity > 1 else { return 0 }
    let bytes = Array(text.utf8.prefix(capacity - 1))
    for idx in 0..<bytes.count {
        buffer[idx] = bytes[idx]
    }
    buffer[bytes.count] = 0
    return bytes.count
}

/// Lock-guarded box handing one value from a detached task or callback back to the blocked
/// FFI caller thread.
private final class BoxedResult<T>: @unchecked Sendable {
    /// Guards every read and write of `storage`; it's what makes the `@unchecked Sendable` sound.
    private let lock = NSLock()
    /// The latest value set (or the initial one).
    private var storage: T

    /// Boxes `initial` as the value `get` returns until the first `set`.
    init(_ initial: T) {
        self.storage = initial
    }

    /// Replaces the stored value.
    func set(_ value: T) {
        lock.lock()
        storage = value
        lock.unlock()
    }

    /// Returns a copy of the stored value.
    func get() -> T {
        lock.lock()
        let value = storage
        lock.unlock()
        return value
    }
}

#if OWO_MACOS26_SPEECH_SDK
/// Returns the installed `DictationTranscriber` locale matching `identifier` (case-insensitive),
/// else its installed supported equivalent, else nil. Read-only: never downloads assets.
@available(macOS 26.0, *)
private func resolveInstalledLocale(identifier: String) async -> Locale? {
    let requested = Locale(identifier: identifier)
    let installed = await DictationTranscriber.installedLocales
    if let exact = installed.first(where: {
        $0.identifier.lowercased() == requested.identifier.lowercased()
    }) {
        return exact
    }
    if let equiv = await DictationTranscriber.supportedLocale(equivalentTo: requested) {
        if installed.contains(where: {
            $0.identifier.lowercased() == equiv.identifier.lowercased()
        }) {
            return equiv
        }
    }
    return nil
}

/// Transcribes `samples` (16 kHz mono) with `DictationTranscriber` (`.shortDictation`), biased by
/// up to 100 `contextualTerms`.
///
/// Reserves the locale with `AssetInventory.reserve(locale:)` first, as Speech requires of every
/// module's locale. It does so only once the locale is installed, so no asset download starts.
/// shortcut: reservations are never released, so past `AssetInventory.maximumReservedLocales`
/// distinct locales reserve throws and the legacy recognizer takes over; release stale ones
/// if per-app locale switching becomes common.
///
/// Returns `(status, text, error)`: `kSpeechOk` with the joined results (possibly empty),
/// `kSpeechAssetMissing` when the locale isn't installed or can't be reserved (the caller then
/// tries the legacy recognizer), or `kSpeechInvalidArg` / `kSpeechInferenceFailed` with a message.
@available(macOS 26.0, *)
private func runDictationTranscriber(
    localeId: String,
    samples: [Float],
    contextualTerms: [String]
) async -> (Int32, String, String) {
    guard let locale = await resolveInstalledLocale(identifier: localeId) else {
        return (
            kSpeechAssetMissing,
            "",
            "macOS 26 DictationTranscriber local assets are not installed for locale \(localeId)"
        )
    }
    do {
        try await AssetInventory.reserve(locale: locale)
    } catch {
        return (
            kSpeechAssetMissing,
            "",
            "AssetInventory could not reserve locale \(localeId): \(error.localizedDescription)"
        )
    }

    let paddedSamples = padSamplesWithSilence(samples)
    guard let pcmBuffer = make16kMonoBuffer(samples: paddedSamples) else {
        return (kSpeechInvalidArg, "", "failed to allocate 16 kHz mono AVAudioPCMBuffer")
    }
    let sourceFormat = pcmBuffer.format

    let transcriber = DictationTranscriber(locale: locale, preset: .shortDictation)
    let context = AnalysisContext()
    if contextualTerms.isEmpty == false {
        context.contextualStrings[.general] = Array(contextualTerms.prefix(kMaxContextualStrings))
    }

    let analysisBuffer: AVAudioPCMBuffer
    if let bestFormat = await SpeechAnalyzer.bestAvailableAudioFormat(
        compatibleWith: [transcriber],
        considering: sourceFormat
    ), bestFormat != sourceFormat {
        guard let converter = AVAudioConverter(from: sourceFormat, to: bestFormat) else {
            return (kSpeechInferenceFailed, "", "failed to construct AVAudioConverter for DictationTranscriber")
        }
        let ratio = bestFormat.sampleRate / sourceFormat.sampleRate
        let outFrames = AVAudioFrameCount((Double(paddedSamples.count) * ratio).rounded(.up)) + 16
        guard let converted = AVAudioPCMBuffer(pcmFormat: bestFormat, frameCapacity: outFrames) else {
            return (kSpeechInferenceFailed, "", "failed to allocate converted AVAudioPCMBuffer")
        }
        var provided = false
        var convErr: NSError? = nil
        let status = converter.convert(to: converted, error: &convErr) { _, outStatus in
            if provided {
                outStatus.pointee = .endOfStream
                return nil
            }
            provided = true
            outStatus.pointee = .haveData
            return pcmBuffer
        }
        if status == .error || convErr != nil {
            let desc = convErr?.localizedDescription ?? "conversion error"
            return (kSpeechInferenceFailed, "", "AVAudioConverter failed: \(desc)")
        }
        analysisBuffer = converted
    } else {
        analysisBuffer = pcmBuffer
    }

    let (inputStream, inputContinuation) = AsyncStream.makeStream(of: AnalyzerInput.self)
    inputContinuation.yield(AnalyzerInput(buffer: analysisBuffer))
    inputContinuation.finish()

    let analyzer = SpeechAnalyzer(
        inputSequence: inputStream,
        modules: [transcriber],
        analysisContext: context
    )

    do {
        // Drain results concurrently with finalization so neither side can deadlock.
        async let collectedChunks: [String] = {
            var chunks: [String] = []
            // `.shortDictation` emits no volatile results, yet each one reports
            // `resultsFinalizationTime == 0`, so `isFinal` is false; filtering on it drops all text.
            for try await result in transcriber.results {
                let piece = String(result.text.characters)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if piece.isEmpty == false {
                    chunks.append(piece)
                }
            }
            return chunks
        }()
        try await analyzer.finalizeAndFinishThroughEndOfInput()
        let chunks = try await collectedChunks
        return (kSpeechOk, chunks.joined(separator: " "), "")
    } catch {
        await analyzer.cancelAndFinishNow()
        return (
            kSpeechInferenceFailed,
            "",
            "DictationTranscriber analysis failed: \(error.localizedDescription)"
        )
    }
}
#endif

/// Copies `samples` into a new 16 kHz mono float32 buffer; nil if allocation fails.
private func make16kMonoBuffer(samples: [Float]) -> AVAudioPCMBuffer? {
    guard let sourceFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: 16_000.0,
        channels: 1,
        interleaved: false
    ) else {
        return nil
    }
    guard let frameCapacity = AVAudioFrameCount(exactly: samples.count),
          let pcmBuffer = AVAudioPCMBuffer(pcmFormat: sourceFormat, frameCapacity: frameCapacity)
    else {
        return nil
    }
    pcmBuffer.frameLength = frameCapacity
    guard let channelData = pcmBuffer.floatChannelData else {
        return nil
    }
    samples.withUnsafeBufferPointer { src in
        if let base = src.baseAddress {
            channelData[0].update(from: base, count: samples.count)
        }
    }
    return pcmBuffer
}

/// True when an `SFSpeechRecognizer` exists for `localeId` and supports on-device recognition.
private func isLegacyOnDeviceAvailable(localeId: String) -> Bool {
    guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: localeId)) else {
        return false
    }
    return recognizer.supportsOnDeviceRecognition
}

/// Strict on-device `SFSpeechRecognizer` fallback for macOS 15 Sequoia (and macOS 26 when
/// `DictationTranscriber` assets aren't installed). Enforces `supportsOnDeviceRecognition == true`
/// and `requiresOnDeviceRecognition = true` so audio NEVER leaves the Mac.
///
/// Asks for Speech Recognition permission when it's undetermined (waits up to 15 s), then waits
/// up to 12 s for the final result. Returns `(status, text, error)`: `kSpeechOk` with the text,
/// `kSpeechAssetMissing` when unsupported or not authorized, or `kSpeechInferenceFailed` on a
/// recognizer error or timeout.
private func runLegacyOnDeviceSpeechRecognizer(
    localeId: String,
    samples: [Float],
    contextualTerms: [String],
    addsPunctuation: Bool
) -> (Int32, String, String) {
    guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: localeId)) else {
        return (kSpeechAssetMissing, "", "SFSpeechRecognizer unavailable for locale \(localeId)")
    }
    guard recognizer.supportsOnDeviceRecognition else {
        return (
            kSpeechAssetMissing,
            "",
            "on-device SFSpeechRecognizer is not available locally for locale \(localeId)"
        )
    }

    var authStatus = SFSpeechRecognizer.authorizationStatus()
    if authStatus == .notDetermined {
        let authSem = DispatchSemaphore(value: 0)
        let authBox = BoxedResult<SFSpeechRecognizerAuthorizationStatus>(.notDetermined)
        SFSpeechRecognizer.requestAuthorization { status in
            authBox.set(status)
            authSem.signal()
        }
        let _ = authSem.wait(timeout: .now() + .seconds(15))
        authStatus = authBox.get()
    }
    guard authStatus == .authorized else {
        return (
            kSpeechAssetMissing,
            "",
            "macOS Speech Recognition permission not granted (grant in System Settings -> Privacy & Security -> Speech Recognition)"
        )
    }

    let paddedSamples = padSamplesWithSilence(samples)
    guard let pcmBuffer = make16kMonoBuffer(samples: paddedSamples) else {
        return (kSpeechInvalidArg, "", "failed to allocate 16 kHz mono AVAudioPCMBuffer")
    }

    let request = SFSpeechAudioBufferRecognitionRequest()
    request.requiresOnDeviceRecognition = true
    request.shouldReportPartialResults = false
    request.addsPunctuation = addsPunctuation
    request.taskHint = .dictation
    if contextualTerms.isEmpty == false {
        request.contextualStrings = Array(contextualTerms.prefix(kMaxContextualStrings))
    }
    request.append(pcmBuffer)
    request.endAudio()

    let doneSem = DispatchSemaphore(value: 0)
    let outcomeBox = BoxedResult<(Int32, String, String)>((kSpeechInferenceFailed, "", "speech recognition timed out"))
    let finishedBox = BoxedResult<Bool>(false)

    let task = recognizer.recognitionTask(with: request) { result, error in
        if finishedBox.get() {
            return
        }
        if let error {
            finishedBox.set(true)
            outcomeBox.set((kSpeechInferenceFailed, "", "on-device SFSpeechRecognizer failed: \(error.localizedDescription)"))
            doneSem.signal()
            return
        }
        if let result, result.isFinal {
            finishedBox.set(true)
            let text = result.bestTranscription.formattedString.trimmingCharacters(in: .whitespacesAndNewlines)
            outcomeBox.set((kSpeechOk, text, ""))
            doneSem.signal()
        }
    }

    let waitResult = doneSem.wait(timeout: .now() + .seconds(12))
    if waitResult == .timedOut {
        finishedBox.set(true)
        task.cancel()
    }
    return outcomeBox.get()
}

/// Checks whether on-device Apple Speech (`DictationTranscriber` on macOS 26+ or strict on-device
/// `SFSpeechRecognizer` on macOS 15+) is available for `localeCstr` (never downloads assets).
///
/// Returns `kSpeechOk` when either path can run, `kSpeechAssetMissing` when neither can, or
/// `kSpeechInvalidArg` for a null locale. Blocks the calling thread while the async probe runs.
@_cdecl("owo_apple_speech_is_available")
public func owo_apple_speech_is_available(localeCstr: UnsafePointer<CChar>?) -> Int32 {
    guard let localeCstr else { return kSpeechInvalidArg }
    let localeId = String(cString: localeCstr)

    #if OWO_MACOS26_SPEECH_SDK
    if #available(macOS 26.0, *) {
        let semaphore = DispatchSemaphore(value: 0)
        let statusBox = BoxedResult<Int32>(kSpeechAssetMissing)
        Task.detached(priority: .userInitiated) {
            let resolved = await resolveInstalledLocale(identifier: localeId)
            statusBox.set(resolved != nil ? kSpeechOk : kSpeechAssetMissing)
            semaphore.signal()
        }
        semaphore.wait()
        if statusBox.get() == kSpeechOk {
            return kSpeechOk
        }
    }
    #endif

    return isLegacyOnDeviceAvailable(localeId: localeId) ? kSpeechOk : kSpeechAssetMissing
}

/// Transcribes a validated 16 kHz mono PCM segment via macOS 26 `DictationTranscriber` or
/// macOS 15+ strict on-device `SFSpeechRecognizer` (`requiresOnDeviceRecognition = true`).
///
/// Tries `DictationTranscriber` first (which reserves its locale with `AssetInventory`) and falls
/// back to the legacy recognizer only on `kSpeechAssetMissing`. Forwards at most 100 non-empty
/// hotwords. Blocks the calling thread until recognition ends.
///
/// Returns `kSpeechOk` with the NUL-terminated text (truncated to `outTextCap - 1` bytes) in
/// `outTextBuf` and its byte length in `outTextLen`. Otherwise returns the failing status and
/// writes a message to `errBuf`. `kSpeechInvalidArg` covers null pointers, empty audio and
/// `outTextCap` below 2 and leaves `outTextLen` untouched; later failures set it to 0.
@_cdecl("owo_apple_speech_transcribe")
public func owo_apple_speech_transcribe(
    localeCstr: UnsafePointer<CChar>?,
    samplesPtr: UnsafePointer<Float>?,
    sampleCount: Int,
    hotwordsPtr: UnsafePointer<UnsafePointer<CChar>?>?,
    hotwordsCount: Int,
    addsPunctuation: Int32,
    outTextBuf: UnsafeMutablePointer<UInt8>?,
    outTextCap: Int,
    outTextLen: UnsafeMutablePointer<Int>?,
    errBuf: UnsafeMutablePointer<UInt8>?,
    errBufLen: Int
) -> Int32 {
    guard
        let localeCstr,
        let samplesPtr,
        sampleCount > 0,
        let outTextBuf,
        outTextCap > 1,
        let outTextLen
    else {
        let _ = writeUtf8("invalid apple-speech arguments", buffer: errBuf, capacity: errBufLen)
        return kSpeechInvalidArg
    }

    let localeId = String(cString: localeCstr)
    var terms: [String] = []
    if let hotwordsPtr, hotwordsCount > 0 {
        let limit = min(hotwordsCount, kMaxContextualStrings)
        terms.reserveCapacity(limit)
        for idx in 0..<limit {
            if let itemPtr = hotwordsPtr[idx] {
                let term = String(cString: itemPtr)
                if term.isEmpty == false {
                    terms.append(term)
                }
            }
        }
    }

    let samples = Array(UnsafeBufferPointer(start: samplesPtr, count: sampleCount))

    #if OWO_MACOS26_SPEECH_SDK
    if #available(macOS 26.0, *) {
        let semaphore = DispatchSemaphore(value: 0)
        let outcomeBox = BoxedResult<(Int32, String, String)>((kSpeechInferenceFailed, "", ""))
        let capturedTerms = terms
        Task.detached(priority: .userInitiated) {
            let outcome = await runDictationTranscriber(
                localeId: localeId,
                samples: samples,
                contextualTerms: capturedTerms
            )
            outcomeBox.set(outcome)
            semaphore.signal()
        }
        semaphore.wait()
        let (status, text, errMsg) = outcomeBox.get()
        if status == kSpeechOk {
            outTextLen.pointee = writeUtf8(text, buffer: outTextBuf, capacity: outTextCap)
            return kSpeechOk
        }
        if status != kSpeechAssetMissing {
            outTextLen.pointee = 0
            let _ = writeUtf8(errMsg, buffer: errBuf, capacity: errBufLen)
            return status
        }
    }
    #endif

    let (status, text, errMsg) = runLegacyOnDeviceSpeechRecognizer(
        localeId: localeId,
        samples: samples,
        contextualTerms: terms,
        addsPunctuation: addsPunctuation != 0
    )
    if status == kSpeechOk {
        outTextLen.pointee = writeUtf8(text, buffer: outTextBuf, capacity: outTextCap)
        return kSpeechOk
    }
    outTextLen.pointee = 0
    let _ = writeUtf8(errMsg, buffer: errBuf, capacity: errBufLen)
    return status
}
