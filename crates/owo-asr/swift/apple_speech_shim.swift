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

private let kSpeechOk: Int32 = 0
private let kSpeechOsUnsupported: Int32 = 1
private let kSpeechAssetMissing: Int32 = 2
private let kSpeechInvalidArg: Int32 = 3
private let kSpeechInferenceFailed: Int32 = 4
private let kMaxContextualStrings: Int = 100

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

private final class BoxedResult<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: T

    init(_ initial: T) {
        self.storage = initial
    }

    func set(_ value: T) {
        lock.lock()
        storage = value
        lock.unlock()
    }

    func get() -> T {
        lock.lock()
        let value = storage
        lock.unlock()
        return value
    }
}

#if OWO_MACOS26_SPEECH_SDK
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

    guard let sourceFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: 16_000.0,
        channels: 1,
        interleaved: false
    ) else {
        return (kSpeechInferenceFailed, "", "failed to create 16 kHz mono AVAudioFormat")
    }

    guard let frameCapacity = AVAudioFrameCount(exactly: samples.count),
          let pcmBuffer = AVAudioPCMBuffer(pcmFormat: sourceFormat, frameCapacity: frameCapacity)
    else {
        return (kSpeechInvalidArg, "", "failed to allocate AVAudioPCMBuffer for sample count")
    }
    pcmBuffer.frameLength = frameCapacity

    guard let channelData = pcmBuffer.floatChannelData else {
        return (kSpeechInferenceFailed, "", "AVAudioPCMBuffer missing floatChannelData")
    }
    samples.withUnsafeBufferPointer { src in
        if let base = src.baseAddress {
            channelData[0].update(from: base, count: samples.count)
        }
    }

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
        let outFrames = AVAudioFrameCount((Double(samples.count) * ratio).rounded(.up)) + 16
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
            for try await result in transcriber.results {
                if result.isFinal {
                    let piece = String(result.text.characters)
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    if piece.isEmpty == false {
                        chunks.append(piece)
                    }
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

/// Checks whether macOS 26 `DictationTranscriber` is supported on this OS and whether
/// local assets for `localeCstr` are already installed (never downloads assets).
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
        return statusBox.get()
    }
    return kSpeechOsUnsupported
    #else
    let _ = localeId
    return kSpeechOsUnsupported
    #endif
}

/// Transcribes a validated 16 kHz mono PCM segment via macOS 26 `DictationTranscriber`
/// with `AnalysisContext.contextualStrings[.general]` (capped at 100 terms).
@_cdecl("owo_apple_speech_transcribe")
public func owo_apple_speech_transcribe(
    localeCstr: UnsafePointer<CChar>?,
    samplesPtr: UnsafePointer<Float>?,
    sampleCount: Int,
    hotwordsPtr: UnsafePointer<UnsafePointer<CChar>?>?,
    hotwordsCount: Int,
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

    #if OWO_MACOS26_SPEECH_SDK
    if #available(macOS 26.0, *) {
        let samples = Array(UnsafeBufferPointer(start: samplesPtr, count: sampleCount))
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
        outTextLen.pointee = 0
        let _ = writeUtf8(errMsg, buffer: errBuf, capacity: errBufLen)
        return status
    }
    let _ = writeUtf8(
        "apple-speech-macos26 requires macOS 26.0 or newer",
        buffer: errBuf,
        capacity: errBufLen
    )
    outTextLen.pointee = 0
    return kSpeechOsUnsupported
    #else
    let _ = (localeId, samplesPtr, sampleCount, terms)
    let _ = writeUtf8(
        "apple-speech-macos26 compiled against macOS < 26 SDK; backend unavailable",
        buffer: errBuf,
        capacity: errBufLen
    )
    outTextLen.pointee = 0
    return kSpeechOsUnsupported
    #endif
}
