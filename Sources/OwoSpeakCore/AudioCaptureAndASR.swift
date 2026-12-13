@preconcurrency import AVFoundation
import CoreML
import Foundation
@preconcurrency import Speech

/// Audio chunk captured from `AVAudioEngine` or injected via `speak.inject` WAV fixtures.
public struct AudioFrame: Sendable, Equatable {
    public let samples: [Float]
    public let sampleRateHz: Int
    public let rmsBands: [Float]
    public let speechDetected: Bool

    public init(samples: [Float], sampleRateHz: Int = 16_000) {
        self.samples = samples
        self.sampleRateHz = sampleRateHz
        let analysis = VoiceActivityDetector.analyze(samples: samples)
        self.rmsBands = analysis.rmsBands
        self.speechDetected = analysis.speechDetected
    }

    public init(samples: [Float], sampleRateHz: Int, rmsBands: [Float], speechDetected: Bool) {
        self.samples = samples
        self.sampleRateHz = sampleRateHz
        self.rmsBands = SpeakState.normalizedBands(rmsBands)
        self.speechDetected = speechDetected
    }
}

/// Pure energy-based 8-band RMS spectrum & voice activity detector.
public enum VoiceActivityDetector {
    public struct Analysis: Sendable, Equatable {
        public let rmsBands: [Float]
        public let peakRMS: Float
        public let speechDetected: Bool
    }

    public static func analyze(samples: [Float], threshold: Float = 0.015) -> Analysis {
        guard !samples.isEmpty else {
            return Analysis(rmsBands: [Float](repeating: 0.0, count: 8), peakRMS: 0.0, speechDetected: false)
        }
        var bands = [Float](repeating: 0.0, count: 8)
        let chunkSize = max(1, samples.count / 8)
        var peak: Float = 0.0
        for bandIdx in 0..<8 {
            let start = bandIdx * chunkSize
            let end = (bandIdx == 7) ? samples.count : min(samples.count, start + chunkSize)
            guard start < end else { continue }
            var sumSq: Float = 0.0
            for idx in start..<end {
                let raw = samples[idx]
                let s = raw.isFinite ? raw : 0.0
                sumSq += s * s
            }
            let rms = sqrt(sumSq / Float(end - start))
            let clamped = rms.isFinite ? min(max(rms, 0.0), 1.0) : 0.0
            bands[bandIdx] = clamped
            if clamped > peak { peak = clamped }
        }
        return Analysis(rmsBands: bands, peakRMS: peak, speechDetected: peak >= threshold)
    }
}

/// Safe in-process PCM16 / Float32 WAV parser and test fixture encoder (zero mic or OS TCC).
public enum WavFixtureLoader {
    public enum WavError: Error, Sendable, Equatable {
        case invalidHeader(String)
        case unsupportedFormat(String)
    }

    public static let maxFixtureBytes = 32 * 1024 * 1024

    public static func load(fromPath path: String) throws -> AudioFrame {
        try OwoCtlValidators.validateSafePath(path)
        let data = try SpeakVault.safeReadNoFollow(at: URL(fileURLWithPath: path), maxBytes: maxFixtureBytes)
        return try parse(data: data)
    }

    public static func parse(data rawData: Data) throws -> AudioFrame {
        // Normalize non-zero slice indices so chunk slicing is always bounds-safe.
        let data = rawData.startIndex == 0 ? rawData : Data(rawData)
        guard data.count >= 44 else {
            throw WavError.invalidHeader("WAV shorter than 44 bytes")
        }
        guard data.prefix(4) == Data("RIFF".utf8), data.subdata(in: 8..<12) == Data("WAVE".utf8) else {
            throw WavError.invalidHeader("missing RIFF/WAVE header")
        }

        var cursor = 12
        var audioFormat: UInt16 = 0
        var channels: UInt16 = 0
        var sampleRate: UInt32 = 0
        var bitsPerSample: UInt16 = 0
        var pcmBytes: Data?

        while cursor + 8 <= data.count {
            let chunkID = String(data: data.subdata(in: cursor..<(cursor + 4)), encoding: .ascii) ?? ""
            let chunkSize = Int(readUInt32LE(data, at: cursor + 4))
            let bodyStart = cursor + 8
            guard chunkSize >= 0, bodyStart <= data.count, chunkSize <= data.count - bodyStart else {
                throw WavError.invalidHeader("truncated chunk '\(chunkID)'")
            }
            let bodyEnd = bodyStart + chunkSize

            if chunkID == "fmt " {
                guard chunkSize >= 16 else {
                    throw WavError.invalidHeader("fmt chunk shorter than 16 bytes")
                }
                audioFormat = readUInt16LE(data, at: bodyStart)
                channels = readUInt16LE(data, at: bodyStart + 2)
                sampleRate = readUInt32LE(data, at: bodyStart + 4)
                bitsPerSample = readUInt16LE(data, at: bodyStart + 14)
            } else if chunkID == "data" {
                pcmBytes = data.subdata(in: bodyStart..<bodyEnd)
            }

            cursor = bodyEnd + (chunkSize % 2)
        }

        guard let raw = pcmBytes, channels >= 1, channels <= 8, (8_000...384_000).contains(sampleRate) else {
            throw WavError.invalidHeader("missing valid fmt or data chunk")
        }

        let monoSamples: [Float]
        if audioFormat == 1 && bitsPerSample == 16 {
            let frameStride = Int(channels) * 2
            let frameCount = raw.count / frameStride
            var out = [Float]()
            out.reserveCapacity(frameCount)
            for idx in 0..<frameCount {
                let offset = idx * frameStride
                let lo = UInt16(raw[offset])
                let hi = UInt16(raw[offset + 1]) << 8
                let sample = Int16(bitPattern: lo | hi)
                out.append(Float(sample) / 32_768.0)
            }
            monoSamples = out
        } else if audioFormat == 3 && bitsPerSample == 32 {
            let frameStride = Int(channels) * 4
            let frameCount = raw.count / frameStride
            var out = [Float]()
            out.reserveCapacity(frameCount)
            for idx in 0..<frameCount {
                let offset = idx * frameStride
                let f = Float(bitPattern: readUInt32LE(raw, at: offset))
                out.append(f.isFinite ? min(max(f, -1.0), 1.0) : 0.0)
            }
            monoSamples = out
        } else {
            throw WavError.unsupportedFormat("audioFormat=\(audioFormat) bitsPerSample=\(bitsPerSample)")
        }

        return AudioFrame(samples: monoSamples, sampleRateHz: Int(sampleRate))
    }

    /// Encodes mono 16-bit PCM WAV data for deterministic fixtures and tests.
    public static func encodePCM16(samples: [Float], sampleRateHz: Int = 16_000) -> Data {
        let dataSize = UInt32(samples.count * 2)
        let riffSize = UInt32(36) + dataSize
        var out = Data(capacity: 44 + Int(dataSize))
        out.append(Data("RIFF".utf8))
        appendUInt32LE(&out, riffSize)
        out.append(Data("WAVE".utf8))
        out.append(Data("fmt ".utf8))
        appendUInt32LE(&out, 16)
        appendUInt16LE(&out, 1)
        appendUInt16LE(&out, 1)
        appendUInt32LE(&out, UInt32(sampleRateHz))
        appendUInt32LE(&out, UInt32(sampleRateHz * 2))
        appendUInt16LE(&out, 2)
        appendUInt16LE(&out, 16)
        out.append(Data("data".utf8))
        appendUInt32LE(&out, dataSize)
        for sample in samples {
            let finite = sample.isFinite ? sample : 0.0
            let clamped = min(max(finite, -1.0), 1.0)
            let pcm = Int16(clamping: Int(clamped * 32_767.0))
            appendUInt16LE(&out, UInt16(bitPattern: pcm))
        }
        return out
    }

    private static func readUInt16LE(_ data: Data, at offset: Int) -> UInt16 {
        UInt16(data[offset]) | (UInt16(data[offset + 1]) << 8)
    }

    private static func readUInt32LE(_ data: Data, at offset: Int) -> UInt32 {
        UInt32(data[offset])
            | (UInt32(data[offset + 1]) << 8)
            | (UInt32(data[offset + 2]) << 16)
            | (UInt32(data[offset + 3]) << 24)
    }

    private static func appendUInt16LE(_ data: inout Data, _ value: UInt16) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func appendUInt32LE(_ data: inout Data, _ value: UInt32) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }
}

/// Injectable audio capture boundary keeping `AVAudioEngine` strictly at the live macOS edge.
public protocol AudioCaptureSource: Sendable {
    var lastCapturedSampleRateHz: Int { get }
    func startCapture(onFrame: @escaping @Sendable (AudioFrame) -> Void) throws
    func stopCapture() -> [Float]
}

public extension AudioCaptureSource {
    var lastCapturedSampleRateHz: Int { 16_000 }
}

public enum AudioCaptureError: Error, Sendable, Equatable, CustomStringConvertible {
    case noInputDevice

    public var description: String {
        switch self {
        case .noInputDevice:
            return "No active microphone input format available (check System Settings -> Privacy & Security -> Microphone)."
        }
    }
}

/// Live macOS `AVAudioEngine` microphone capture source (only started in live non-headless capture).
public final class AVAudioEngineCaptureSource: AudioCaptureSource, @unchecked Sendable {
    private static let deliveryQueueKey = DispatchSpecificKey<UInt8>()
    private let lock = NSLock()
    private let deliveryQueue: DispatchQueue
    private var engine: AVAudioEngine?
    private var capturedSamples: [Float] = []
    private var _lastCapturedSampleRateHz: Int = 16_000
    private var sessionID: UInt64 = 0

    public init() {
        let queue = DispatchQueue(label: "dev.owo-workshop.owo-speak.audio-delivery")
        queue.setSpecific(key: Self.deliveryQueueKey, value: 1)
        self.deliveryQueue = queue
    }

    deinit {
        _ = stopCapture()
    }

    public var lastCapturedSampleRateHz: Int {
        lock.withLock { _lastCapturedSampleRateHz }
    }

    public func startCapture(onFrame: @escaping @Sendable (AudioFrame) -> Void) throws {
        // Detach any prior engine and bump sessionID so queued delivery blocks from the old session are ignored.
        let (previousEngine, activeSession): (AVAudioEngine?, UInt64) = lock.withLock {
            let prev = engine
            engine = nil
            sessionID &+= 1
            capturedSamples.removeAll(keepingCapacity: true)
            return (prev, sessionID)
        }
        if let previousEngine {
            previousEngine.inputNode.removeTap(onBus: 0)
            previousEngine.stop()
        }

        let audioEngine = AVAudioEngine()
        let input = audioEngine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw AudioCaptureError.noInputDevice
        }
        let sampleRate = Int(format.sampleRate.rounded())
        lock.withLock {
            if sessionID == activeSession {
                _lastCapturedSampleRateHz = sampleRate
            }
        }

        input.installTap(onBus: 0, bufferSize: 1_024, format: format) { [weak self] buffer, _ in
            guard let self, let channelData = buffer.floatChannelData else { return }
            let count = Int(buffer.frameLength)
            guard count > 0 else { return }
            let channelCount = Int(buffer.format.channelCount)
            let samples: [Float]
            if buffer.format.isInterleaved && channelCount > 1 {
                let raw = UnsafeBufferPointer(start: channelData[0], count: count * channelCount)
                var mono = [Float]()
                mono.reserveCapacity(count)
                for idx in 0..<count {
                    mono.append(raw[idx * channelCount])
                }
                samples = mono
            } else {
                samples = Array(UnsafeBufferPointer(start: channelData[0], count: count))
            }
            let bufferRate = buffer.format.sampleRate > 0 ? Int(buffer.format.sampleRate.rounded()) : sampleRate
            // Keep CoreAudio real-time thread lock/I/O-free by handing samples to the serial delivery queue.
            self.deliveryQueue.async {
                let isCurrentSession: Bool = self.lock.withLock {
                    guard self.sessionID == activeSession else { return false }
                    self._lastCapturedSampleRateHz = bufferRate
                    self.capturedSamples.append(contentsOf: samples)
                    return true
                }
                guard isCurrentSession else { return }
                let vad = VoiceActivityDetector.analyze(samples: samples)
                // Visual gain makes normal conversational mic RMS visibly animate the pill without altering PCM sent to ASR.
                let visualBands = vad.rmsBands.map { min(1.0, $0 * 5.0) }
                onFrame(AudioFrame(
                    samples: samples,
                    sampleRateHz: bufferRate,
                    rmsBands: visualBands,
                    speechDetected: vad.speechDetected
                ))
            }
        }
        do {
            try audioEngine.start()
        } catch {
            input.removeTap(onBus: 0)
            throw error
        }
        let installed: Bool = lock.withLock {
            guard sessionID == activeSession else { return false }
            self.engine = audioEngine
            return true
        }
        if !installed {
            audioEngine.inputNode.removeTap(onBus: 0)
            audioEngine.stop()
        }
    }

    public func stopCapture() -> [Float] {
        let (existing, stoppedSession): (AVAudioEngine?, UInt64) = lock.withLock {
            let cur = engine
            engine = nil
            let sid = sessionID
            return (cur, sid)
        }

        if let existing {
            existing.inputNode.removeTap(onBus: 0)
            existing.stop()
        }

        let drainSamples: () -> [Float] = {
            self.lock.withLock {
                // Only harvest samples if a newer startCapture has not already started a fresh session.
                guard self.sessionID == stoppedSession else { return [] }
                self.sessionID &+= 1
                let result = self.capturedSamples
                self.capturedSamples.removeAll(keepingCapacity: false)
                return result
            }
        }
        if DispatchQueue.getSpecific(key: Self.deliveryQueueKey) != nil {
            return drainSamples()
        }
        return deliveryQueue.sync(execute: drainSamples)
    }
}

/// Injectable in-process audio source for headless `speak.inject` and deterministic tests (zero mic TCC).
public final class FixtureAudioCaptureSource: AudioCaptureSource, @unchecked Sendable {
    private let lock = NSLock()
    private var active = false
    private var handler: (@Sendable (AudioFrame) -> Void)?
    private var buffer: [Float] = []
    private var _lastCapturedSampleRateHz: Int = 16_000

    public init() {}

    public var isCapturing: Bool {
        lock.withLock { active }
    }

    public var lastCapturedSampleRateHz: Int {
        lock.withLock { _lastCapturedSampleRateHz }
    }

    public func startCapture(onFrame: @escaping @Sendable (AudioFrame) -> Void) throws {
        lock.lock()
        defer { lock.unlock() }
        active = true
        handler = onFrame
        buffer.removeAll(keepingCapacity: true)
        _lastCapturedSampleRateHz = 16_000
    }

    public func feed(frame: AudioFrame) {
        let cb: (@Sendable (AudioFrame) -> Void)? = lock.withLock {
            guard active else { return nil }
            if frame.sampleRateHz >= 8_000 {
                _lastCapturedSampleRateHz = frame.sampleRateHz
            }
            buffer.append(contentsOf: frame.samples)
            return handler
        }
        cb?(frame)
    }

    public func stopCapture() -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        active = false
        handler = nil
        let out = buffer
        buffer.removeAll(keepingCapacity: false)
        return out
    }
}

/// ASR transcription output produced by CoreML/ANE or XPC worker.
public struct TranscriptionResult: Sendable, Equatable, Codable {
    public let text: String
    public let language: String
    public let computeUnits: String
    public let confidence: Double

    public init(text: String, language: String = "en", computeUnits: String = "cpuAndNeuralEngine", confidence: Double = 1.0) {
        self.text = text
        self.language = language
        self.computeUnits = computeUnits
        self.confidence = confidence
    }
}

/// Injectable ASR inference seam (`CoreML` / Apple Neural Engine or `owo-core.xpc` remote worker).
public protocol ASREngine: Sendable {
    var computeUnitsName: String { get }
    func transcribe(samples: [Float], sampleRateHz: Int, language: String) throws -> TranscriptionResult
}

/// CoreML / ANE (`MLComputeUnits.cpuAndNeuralEngine`) transcription engine.
public final class CoreMLANEASREngine: ASREngine, @unchecked Sendable {
    public enum ComputeMode: String, Sendable, Equatable {
        case cpuAndNeuralEngine
        case cpuAndGPU

        public var mlComputeUnits: MLComputeUnits {
            switch self {
            case .cpuAndNeuralEngine: return .cpuAndNeuralEngine
            case .cpuAndGPU: return .cpuAndGPU
            }
        }
    }

    public let computeMode: ComputeMode
    public let modelURL: URL?
    private let compiledModel: MLModel?

    public var computeUnitsName: String { computeMode.rawValue }

    public init(computeMode: ComputeMode = .cpuAndNeuralEngine, modelURL: URL? = nil) throws {
        self.computeMode = computeMode
        self.modelURL = modelURL
        if let modelURL {
            let config = MLModelConfiguration()
            config.computeUnits = computeMode.mlComputeUnits
            self.compiledModel = try MLModel(contentsOf: modelURL, configuration: config)
        } else {
            self.compiledModel = nil
        }
    }

    public func transcribe(samples: [Float], sampleRateHz: Int, language: String) throws -> TranscriptionResult {
        guard !samples.isEmpty else {
            return TranscriptionResult(text: "", language: language, computeUnits: computeUnitsName, confidence: 1.0)
        }
        let vad = VoiceActivityDetector.analyze(samples: samples)
        if !vad.speechDetected {
            return TranscriptionResult(text: "", language: language, computeUnits: computeUnitsName, confidence: 1.0)
        }
        // shortcut: without bundled .mlmodelc ASR weights in git, return deterministic local summary, wire real feature-provider inference once CoreML weights are bottled.
        _ = compiledModel
        let durationMs = max(1, (samples.count * 1_000) / max(1, sampleRateHz))
        let transcript = "[ane-local:\(durationMs)ms:\(samples.count)samples]"
        return TranscriptionResult(
            text: transcript,
            language: language,
            computeUnits: computeUnitsName,
            confidence: 0.99
        )
    }
}

/// Typed fail-closed errors returned by `AppleOnDeviceASREngine`.
public enum AppleASRError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidSampleRate(Int)
    case notAuthorized(String)
    case onDeviceUnavailable(String)
    case audioBufferCreationFailed
    case recognitionFailed(String)
    case timeout(TimeInterval)

    public var description: String {
        switch self {
        case .invalidSampleRate(let rate):
            return "Invalid audio sample rate \(rate) Hz (expected 8000..=384000)."
        case .notAuthorized(let status):
            return "Speech Recognition permission not granted (\(status)). Enable Speech Recognition in System Settings -> Privacy & Security -> Speech Recognition."
        case .onDeviceUnavailable(let localeID):
            return "On-device speech recognition is unavailable for locale '\(localeID)'. Enable Dictation in System Settings -> Keyboard -> Dictation."
        case .audioBufferCreationFailed:
            return "Failed to allocate AVAudioPCMBuffer for on-device speech recognition."
        case .recognitionFailed(let reason):
            return "On-device speech recognition failed: \(reason)"
        case .timeout(let seconds):
            return "On-device speech recognition timed out after \(String(format: "%.1f", seconds))s."
        }
    }
}

/// Real 100% local on-device Apple `Speech.framework` recognizer (`requiresOnDeviceRecognition = true`).
///
/// Never calls `SFSpeechRecognizer.requestAuthorization` so `swift test` and `--headless` never trigger OS TCC.
public final class AppleOnDeviceASREngine: ASREngine, @unchecked Sendable {
    public let computeUnitsName: String = "appleOnDeviceANE"
    public let timeoutSeconds: TimeInterval

    public init(timeoutSeconds: TimeInterval = 12.0) {
        self.timeoutSeconds = max(1.0, timeoutSeconds)
    }

    /// Converts mono Float32 PCM samples at `sampleRateHz` into an `AVAudioPCMBuffer` (zero OS TCC).
    public static func makePCMBuffer(samples: [Float], sampleRateHz: Int) throws -> AVAudioPCMBuffer {
        guard (8_000...384_000).contains(sampleRateHz) else {
            throw AppleASRError.invalidSampleRate(sampleRateHz)
        }
        guard let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(sampleRateHz),
            channels: 1,
            interleaved: false
        ),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)),
              let dst = buffer.floatChannelData?[0]
        else {
            throw AppleASRError.audioBufferCreationFailed
        }
        buffer.frameLength = AVAudioFrameCount(samples.count)
        for idx in 0..<samples.count {
            let s = samples[idx]
            dst[idx] = s.isFinite ? min(max(s, -1.0), 1.0) : 0.0
        }
        return buffer
    }

    public func transcribe(samples: [Float], sampleRateHz: Int, language: String) throws -> TranscriptionResult {
        guard !samples.isEmpty else {
            return TranscriptionResult(text: "", language: language, computeUnits: computeUnitsName, confidence: 1.0)
        }
        let auth = SFSpeechRecognizer.authorizationStatus()
        guard auth == .authorized else {
            throw AppleASRError.notAuthorized(Self.authorizationStatusName(auth))
        }
        let recognizer = try resolveOnDeviceRecognizer(language: language)
        // Use a dedicated background OperationQueue so Speech callbacks never deadlock OperationQueue.main.
        let callbackQueue = OperationQueue()
        callbackQueue.name = "dev.owo-workshop.owo-speak.speech-asr"
        callbackQueue.maxConcurrentOperationCount = 1
        recognizer.queue = callbackQueue

        let buffer = try Self.makePCMBuffer(samples: samples, sampleRateHz: sampleRateHz)

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = true
        request.shouldReportPartialResults = true
        request.addsPunctuation = true

        let sem = DispatchSemaphore(value: 0)
        let stateBox = AppleRecognitionStateBox()
        let resolvedLocaleID = recognizer.locale.identifier
        let units = computeUnitsName

        let task = recognizer.recognitionTask(with: request) { result, error in
            if let result {
                let text = result.bestTranscription.formattedString.trimmingCharacters(in: .whitespacesAndNewlines)
                let segments = result.bestTranscription.segments
                let avgConfidence: Double
                if segments.isEmpty {
                    avgConfidence = 1.0
                } else {
                    avgConfidence = segments.reduce(0.0) { $0 + Double($1.confidence) } / Double(segments.count)
                }
                stateBox.recordPartial(text: text, confidence: avgConfidence)
                if result.isFinal {
                    if stateBox.finish(.success(TranscriptionResult(
                        text: text,
                        language: resolvedLocaleID,
                        computeUnits: units,
                        confidence: avgConfidence
                    ))) {
                        sem.signal()
                    }
                    return
                }
            }
            if let error {
                let nsErr = error as NSError
                let desc = error.localizedDescription
                // Speech.framework emits code 1110 ("No speech detected") for silent audio; return empty transcript cleanly.
                if nsErr.code == 1110 || desc.lowercased().contains("no speech") {
                    let latest = stateBox.latestSnapshot()
                    if stateBox.finish(.success(TranscriptionResult(
                        text: latest.text,
                        language: resolvedLocaleID,
                        computeUnits: units,
                        confidence: latest.confidence
                    ))) {
                        sem.signal()
                    }
                } else if stateBox.finish(.failure(.recognitionFailed(desc))) {
                    sem.signal()
                }
            }
        }

        // Attach the task before feeding audio and EOF so early final/error callbacks cannot race.
        request.append(buffer)
        request.endAudio()

        let waitResult = withExtendedLifetime((recognizer, request, task, callbackQueue)) {
            sem.wait(timeout: .now() + timeoutSeconds)
        }
        if waitResult == .timedOut {
            let latest = stateBox.latestSnapshot()
            let timeoutOutcome: Result<TranscriptionResult, AppleASRError> = latest.text.isEmpty
                ? .failure(.timeout(timeoutSeconds))
                : .success(TranscriptionResult(
                    text: latest.text,
                    language: resolvedLocaleID,
                    computeUnits: units,
                    confidence: latest.confidence
                ))
            _ = stateBox.finish(timeoutOutcome)
            task.cancel()
        }

        guard let outcome = stateBox.result else {
            throw AppleASRError.recognitionFailed("recognition task ended without producing a result")
        }
        return try outcome.get()
    }

    private func resolveOnDeviceRecognizer(language: String) throws -> SFSpeechRecognizer {
        let trimmed = language.trimmingCharacters(in: .whitespacesAndNewlines)
        var candidates: [Locale] = []
        if trimmed.isEmpty || trimmed.lowercased() == "en" {
            candidates.append(Locale(identifier: "en-US"))
            candidates.append(Locale(identifier: "en"))
        } else {
            candidates.append(Locale(identifier: trimmed))
        }
        candidates.append(Locale.current)

        for locale in candidates {
            if let recognizer = SFSpeechRecognizer(locale: locale),
               recognizer.supportsOnDeviceRecognition,
               recognizer.isAvailable {
                return recognizer
            }
        }
        throw AppleASRError.onDeviceUnavailable(trimmed.isEmpty ? Locale.current.identifier : trimmed)
    }

    private static func authorizationStatusName(_ status: SFSpeechRecognizerAuthorizationStatus) -> String {
        switch status {
        case .notDetermined: return "notDetermined"
        case .denied: return "denied"
        case .restricted: return "restricted"
        case .authorized: return "authorized"
        @unknown default: return "unknown"
        }
    }
}

private final class AppleRecognitionStateBox: @unchecked Sendable {
    private let lock = NSLock()
    private var finished = false
    private var latestText: String = ""
    private var latestConfidence: Double = 1.0
    private var outcome: Result<TranscriptionResult, AppleASRError>?

    func recordPartial(text: String, confidence: Double) {
        lock.withLock {
            if !text.isEmpty {
                latestText = text
                latestConfidence = confidence
            }
        }
    }

    func latestSnapshot() -> (text: String, confidence: Double) {
        lock.withLock { (latestText, latestConfidence) }
    }

    func finish(_ value: Result<TranscriptionResult, AppleASRError>) -> Bool {
        lock.withLock {
            guard !finished else { return false }
            finished = true
            outcome = value
            return true
        }
    }

    var result: Result<TranscriptionResult, AppleASRError>? {
        lock.withLock { outcome }
    }
}
