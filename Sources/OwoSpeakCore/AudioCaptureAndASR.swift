import Accelerate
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
        self.rmsBands = SpeakState.normalizedBands32(rmsBands)
        self.speechDetected = speechDetected
    }
}

/// Pure energy-based 32-band RMS spectrum (`rms.f32x32.v1`) & voice activity detector.
public enum VoiceActivityDetector {
    public static let defaultBandCount = OwoCtlConstants.rmsShmBandCount

    public struct Analysis: Sendable, Equatable {
        public let rmsBands: [Float]
        public let peakRMS: Float
        public let speechDetected: Bool
    }

    public static func analyze(
        samples: [Float],
        threshold: Float = 0.015,
        bandCount: Int = VoiceActivityDetector.defaultBandCount
    ) -> Analysis {
        let count = max(1, bandCount)
        guard !samples.isEmpty else {
            return Analysis(rmsBands: [Float](repeating: 0.0, count: count), peakRMS: 0.0, speechDetected: false)
        }
        var bands = [Float](repeating: 0.0, count: count)
        var peak: Float = 0.0
        let total = samples.count
        for bandIdx in 0..<count {
            let start = (bandIdx * total) / count
            let rawEnd = ((bandIdx + 1) * total) / count
            let end = max(start + 1, rawEnd)
            let clampedStart = min(start, total - 1)
            let clampedEnd = min(end, total)
            guard clampedStart < clampedEnd else { continue }
            var sumSq: Float = 0.0
            for idx in clampedStart..<clampedEnd {
                let raw = samples[idx]
                let s = raw.isFinite ? raw : 0.0
                sumSq += s * s
            }
            let rms = sqrt(sumSq / Float(clampedEnd - clampedStart))
            let clamped = rms.isFinite ? min(max(rms, 0.0), 1.0) : 0.0
            bands[bandIdx] = clamped
            if clamped > peak { peak = clamped }
        }
        return Analysis(rmsBands: bands, peakRMS: peak, speechDetected: peak >= threshold)
    }

    /// Log-spaced voice band edges (Hz) for full-band Parseval FFT energy integration.
    public static let voiceBandEdgesHz: [(low: Double, high: Double)] = [
        (80.0, 180.0),
        (180.0, 320.0),
        (320.0, 550.0),
        (550.0, 950.0),
        (950.0, 1_600.0),
        (1_600.0, 2_500.0),
        (2_500.0, 4_000.0),
        (4_000.0, 7_000.0),
    ]

    private final class FFTSetupBox: @unchecked Sendable {
        let setup: FFTSetup?
        init(log2N: vDSP_Length) {
            self.setup = vDSP_create_fftsetup(log2N, FFTRadix(kFFTRadix2))
        }
        deinit {
            if let setup {
                vDSP_destroy_fftsetup(setup)
            }
        }
    }

    private static let fftLog2N: vDSP_Length = 10
    private static let fftSize: Int = 1_024
    private static let sharedFFTSetup = FFTSetupBox(log2N: fftLog2N)

    /// Extracts 8 voice-range perceptual dB (`-60 dB..-14 dB` -> `0..1`, gamma `0.75`) spectral bands
    /// via full-band Parseval integration on a 1024-point Hann-windowed real FFT (`vDSP_fft_zrip`)
    /// over the latest 1024 samples without altering the caller's PCM samples.
    public static func extractVisualBands8(samples: [Float], sampleRateHz: Int) -> [Float] {
        guard samples.count >= 8, sampleRateHz >= 8_000, let fftSetup = sharedFFTSetup.setup else {
            return [Float](repeating: 0.0, count: 8)
        }

        let n = fftSize
        let halfN = n / 2
        let windowCount = min(samples.count, n)
        let startIdx = samples.count - windowCount
        let invDenom = Float(max(1, windowCount - 1))

        var windowed = [Float](repeating: 0.0, count: n)
        var windowPowerSum: Double = 0.0
        for i in 0..<windowCount {
            let raw = samples[startIdx + i]
            let s = raw.isFinite ? raw : 0.0
            let w = 0.5 * (1.0 - cos((2.0 * Float.pi * Float(i)) / invDenom))
            windowed[i] = s * w
            windowPowerSum += Double(w) * Double(w)
        }
        guard windowPowerSum > 1e-9 else {
            return [Float](repeating: 0.0, count: 8)
        }

        var real = [Float](repeating: 0.0, count: halfN)
        var imag = [Float](repeating: 0.0, count: halfN)
        for j in 0..<halfN {
            real[j] = windowed[2 * j]
            imag[j] = windowed[2 * j + 1]
        }

        var magSq = [Float](repeating: 0.0, count: halfN)
        real.withUnsafeMutableBufferPointer { realBuf in
            imag.withUnsafeMutableBufferPointer { imagBuf in
                guard let realBase = realBuf.baseAddress, let imagBase = imagBuf.baseAddress else { return }
                var split = DSPSplitComplex(realp: realBase, imagp: imagBase)
                vDSP_fft_zrip(fftSetup, &split, 1, fftLog2N, FFTDirection(FFT_FORWARD))
                vDSP_zvmags(&split, 1, &magSq, 1, vDSP_Length(halfN))
            }
        }

        // `vDSP_fft_zrip` scales DFT bins by 2x, so one-sided Parseval RMS-squared per bin k is:
        // `magSq[k] / (2 * N * sum(w^2))`.
        let parsevalScale = 1.0 / (2.0 * Double(n) * windowPowerSum)
        let binHz = Double(sampleRateHz) / Double(n)
        let minDb = -60.0
        let maxDb = -14.0
        let dbSpan = maxDb - minDb

        var out = [Float](repeating: 0.0, count: 8)
        for (bandIdx, range) in voiceBandEdgesHz.enumerated() {
            let loBin = max(1, Int(floor(range.low / binHz)))
            let rawHiBin = Int(floor(range.high / binHz))
            let hiBin = min(halfN, max(loBin + 1, rawHiBin))
            guard loBin < halfN, loBin < hiBin else { continue }

            var bandEnergy = 0.0
            for bin in loBin..<hiBin {
                bandEnergy += Double(magSq[bin]) * parsevalScale
            }
            let bandRMS = sqrt(max(0.0, bandEnergy))
            guard bandRMS > 1e-6 else {
                out[bandIdx] = 0.0
                continue
            }
            // Gentle +0..+6 dB upper-formant tilt compensates natural vocal spectral roll-off.
            let tiltDb = (Double(bandIdx) / 7.0) * 6.0
            let db = 20.0 * log10(bandRMS) + tiltDb
            let normalized = min(max((db - minDb) / dbSpan, 0.0), 1.0)
            let gammaShaped = normalized > 0.0 ? pow(normalized, 0.75) : 0.0
            out[bandIdx] = Float(gammaShaped)
        }
        return out
    }

    /// Expands 8 visual spectral bands into 32 `rms.f32x32.v1` SHM bands (4 slots per bar) so `SpeakState.normalizedBands` recovers them verbatim.
    public static func expandBands8To32(_ bands8: [Float]) -> [Float] {
        var out = [Float](repeating: 0.0, count: defaultBandCount)
        let barCount = min(8, bands8.count)
        for barIdx in 0..<barCount {
            let v = bands8[barIdx]
            let clamped = v.isFinite ? min(max(v, 0.0), 1.0) : 0.0
            let base = barIdx * 4
            for offset in 0..<4 where (base + offset) < out.count {
                out[base + offset] = clamped
            }
        }
        return out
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
                // 8-band voice-range perceptual dB spectrum animates the pill expressively without altering PCM sent to ASR.
                let visualBands8 = VoiceActivityDetector.extractVisualBands8(samples: samples, sampleRateHz: bufferRate)
                let visualBands32 = VoiceActivityDetector.expandBands8To32(visualBands8)
                onFrame(AudioFrame(
                    samples: samples,
                    sampleRateHz: bufferRate,
                    rmsBands: visualBands32,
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

/// Typed fail-closed errors returned by `CoreMLANEASREngine`.
public enum CoreMLASRError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidSampleRate(Int)
    case modelNotLoaded(searchedPaths: [String])
    case unsupportedModelInput(String)
    case unsupportedModelOutput(String)
    case predictionFailed(String)

    public var description: String {
        switch self {
        case .invalidSampleRate(let rate):
            return "Invalid audio sample rate \(rate) Hz (expected 8000..=384000)."
        case .modelNotLoaded(let searched):
            let locations = searched.isEmpty ? "$OWO_HOME/products/speak/models/" : searched.joined(separator: ", ")
            return "No compiled CoreML ASR model (.mlmodelc) loaded. Install weights under \(locations) or use --live-audio."
        case .unsupportedModelInput(let detail):
            return "Unsupported CoreML ASR model input schema: \(detail)"
        case .unsupportedModelOutput(let detail):
            return "Unsupported CoreML ASR model output schema: \(detail)"
        case .predictionFailed(let reason):
            return "CoreML ASR prediction failed: \(reason)"
        }
    }
}

/// Explicit deterministic test/fixture `ASREngine` for weightless CI/headless tests.
public final class FixtureASREngine: ASREngine, @unchecked Sendable {
    public let computeUnitsName: String
    private let transcript: String?

    public init(computeUnitsName: String = "cpuAndNeuralEngine", transcript: String? = nil) {
        self.computeUnitsName = computeUnitsName
        self.transcript = transcript
    }

    public func transcribe(samples: [Float], sampleRateHz: Int, language: String) throws -> TranscriptionResult {
        guard (8_000...384_000).contains(sampleRateHz) else {
            throw CoreMLASRError.invalidSampleRate(sampleRateHz)
        }
        guard !samples.isEmpty else {
            return TranscriptionResult(text: "", language: language, computeUnits: computeUnitsName, confidence: 1.0)
        }
        let vad = VoiceActivityDetector.analyze(samples: samples)
        if !vad.speechDetected {
            return TranscriptionResult(text: "", language: language, computeUnits: computeUnitsName, confidence: 1.0)
        }
        let resolved = transcript ?? "fixture transcript (\(samples.count) samples)"
        return TranscriptionResult(
            text: resolved,
            language: language,
            computeUnits: computeUnitsName,
            confidence: 1.0
        )
    }
}

/// CoreML / ANE (`MLComputeUnits.cpuAndNeuralEngine` / `.cpuAndGPU`) transcription engine.
///
/// Runs real `MLModel.prediction(from:)` when a compiled `.mlmodelc` is installed and fails closed with
/// `CoreMLASRError.modelNotLoaded` when weights are absent (never emitting synthetic stub transcripts).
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

    private let lock = NSLock()
    private var _computeMode: ComputeMode
    public let modelURL: URL?
    public let searchedModelPaths: [String]
    private var compiledModel: MLModel?

    public var computeMode: ComputeMode {
        lock.withLock { _computeMode }
    }

    public var computeUnitsName: String {
        computeMode.rawValue
    }

    public var isModelLoaded: Bool {
        lock.withLock { compiledModel != nil }
    }

    public var activeMLComputeUnits: MLComputeUnits? {
        lock.withLock { compiledModel?.configuration.computeUnits }
    }

    public init(
        computeMode: ComputeMode = .cpuAndNeuralEngine,
        modelURL: URL? = nil,
        searchedModelPaths: [String] = []
    ) throws {
        self._computeMode = computeMode
        self.modelURL = modelURL
        self.searchedModelPaths = searchedModelPaths
        if let modelURL {
            self.compiledModel = try Self.loadCompiledModel(at: modelURL, computeMode: computeMode)
        } else {
            self.compiledModel = nil
        }
    }

    /// Updates `MLComputeUnits` (e.g. on `owod` `config.changed`) and reloads the `.mlmodelc` if loaded.
    public func updateComputeMode(_ mode: ComputeMode) throws {
        let shouldReload: Bool = lock.withLock {
            if _computeMode == mode { return false }
            _computeMode = mode
            return modelURL != nil
        }
        guard shouldReload, let modelURL else { return }
        let reloaded = try Self.loadCompiledModel(at: modelURL, computeMode: mode)
        lock.withLock {
            // Only swap if another concurrent update did not change mode again.
            if _computeMode == mode {
                compiledModel = reloaded
            }
        }
    }

    /// Resolves an installed `.mlmodelc` from `OWO_SPEAK_MODEL_PATH`, app bundle resources, or `$OWO_HOME/products/speak/models/`.
    public static func resolveInstalledModelURL(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundleResourceURL: URL? = Bundle.main.resourceURL
    ) -> (url: URL?, searchedPaths: [String]) {
        var searched: [String] = []
        let preferredNames = ["speak-asr.mlmodelc", "whisper.mlmodelc"]

        if let explicit = environment["OWO_SPEAK_MODEL_PATH"], !explicit.isEmpty {
            searched.append(explicit)
            let url = URL(fileURLWithPath: explicit, isDirectory: true)
            if isVerifiedModelDirectory(url) {
                return (url, searched)
            }
        }

        if let bundleResourceURL {
            searched.append(bundleResourceURL.path)
            if let found = findModel(in: bundleResourceURL, preferredNames: preferredNames) {
                return (found, searched)
            }
        }

        let modelsDir = SpeakPathPolicy.resolveOWOHome(environment: environment)
            .appendingPathComponent("products", isDirectory: true)
            .appendingPathComponent("speak", isDirectory: true)
            .appendingPathComponent("models", isDirectory: true)
        searched.append(modelsDir.path)
        if let found = findModel(in: modelsDir, preferredNames: preferredNames) {
            return (found, searched)
        }

        return (nil, searched)
    }

    public func transcribe(samples: [Float], sampleRateHz: Int, language: String) throws -> TranscriptionResult {
        guard (8_000...384_000).contains(sampleRateHz) else {
            throw CoreMLASRError.invalidSampleRate(sampleRateHz)
        }
        let (mode, model) = lock.withLock { (_computeMode, compiledModel) }
        guard !samples.isEmpty else {
            return TranscriptionResult(text: "", language: language, computeUnits: mode.rawValue, confidence: 1.0)
        }
        let vad = VoiceActivityDetector.analyze(samples: samples)
        if !vad.speechDetected {
            return TranscriptionResult(text: "", language: language, computeUnits: mode.rawValue, confidence: 1.0)
        }
        guard let model else {
            throw CoreMLASRError.modelNotLoaded(searchedPaths: searchedModelPaths)
        }

        let inputProvider = try Self.makeInputFeatureProvider(
            for: model.modelDescription,
            samples: samples,
            sampleRateHz: sampleRateHz,
            language: language
        )
        let output: any MLFeatureProvider
        do {
            output = try model.prediction(from: inputProvider)
        } catch {
            throw CoreMLASRError.predictionFailed(error.localizedDescription)
        }

        let (text, confidence) = try Self.extractTranscript(from: output, description: model.modelDescription)
        return TranscriptionResult(
            text: text,
            language: language,
            computeUnits: mode.rawValue,
            confidence: confidence
        )
    }

    private static func loadCompiledModel(at url: URL, computeMode: ComputeMode) throws -> MLModel {
        try OwoCtlValidators.validateSafePath(url.path)
        try SpeakPathPolicy.refuseSymlinksOnAncestors(url.path)
        let config = MLModelConfiguration()
        config.computeUnits = computeMode.mlComputeUnits
        return try MLModel(contentsOf: url, configuration: config)
    }

    private static func findModel(in directory: URL, preferredNames: [String]) -> URL? {
        guard (try? SpeakPathPolicy.refuseSymlinksOnAncestors(directory.path)) != nil else {
            return nil
        }
        for name in preferredNames {
            let candidate = directory.appendingPathComponent(name, isDirectory: true)
            if isVerifiedModelDirectory(candidate) {
                return candidate
            }
        }
        guard let entries = try? FileManager.default.contentsOfDirectory(atPath: directory.path).sorted() else {
            return nil
        }
        for entry in entries where entry.hasSuffix(".mlmodelc") {
            let candidate = directory.appendingPathComponent(entry, isDirectory: true)
            if isVerifiedModelDirectory(candidate) {
                return candidate
            }
        }
        return nil
    }

    private static func isVerifiedModelDirectory(_ url: URL) -> Bool {
        guard url.pathExtension == "mlmodelc" else { return false }
        guard (try? OwoCtlValidators.validateSafePath(url.path)) != nil else { return false }
        guard (try? SpeakPathPolicy.refuseSymlinksOnAncestors(url.path)) != nil else { return false }
        var st = Darwin.stat()
        guard Darwin.lstat(url.path, &st) == 0 else { return false }
        return (st.st_mode & S_IFMT) == S_IFDIR
    }

    private static func makeInputFeatureProvider(
        for description: MLModelDescription,
        samples: [Float],
        sampleRateHz: Int,
        language: String
    ) throws -> MLDictionaryFeatureProvider {
        var features: [String: MLFeatureValue] = [:]
        let inputs = description.inputDescriptionsByName
        guard !inputs.isEmpty else {
            throw CoreMLASRError.unsupportedModelInput("model declares zero input features")
        }

        for (name, desc) in inputs {
            let lower = name.lowercased()
            switch desc.type {
            case .multiArray:
                let array = try makeAudioMultiArray(constraint: desc.multiArrayConstraint, samples: samples)
                features[name] = MLFeatureValue(multiArray: array)
            case .string:
                features[name] = MLFeatureValue(string: language)
            case .int64:
                let value: Int64 = lower.contains("rate") ? Int64(sampleRateHz) : Int64(samples.count)
                features[name] = MLFeatureValue(int64: value)
            case .double:
                let value: Double = lower.contains("rate") ? Double(sampleRateHz) : Double(samples.count)
                features[name] = MLFeatureValue(double: value)
            default:
                if !desc.isOptional {
                    throw CoreMLASRError.unsupportedModelInput("unsupported required input '\(name)' of type \(desc.type.rawValue)")
                }
            }
        }
        do {
            return try MLDictionaryFeatureProvider(dictionary: features)
        } catch {
            throw CoreMLASRError.unsupportedModelInput(error.localizedDescription)
        }
    }

    private static func makeAudioMultiArray(
        constraint: MLMultiArrayConstraint?,
        samples: [Float]
    ) throws -> MLMultiArray {
        let dataType: MLMultiArrayDataType
        switch constraint?.dataType {
        case .double: dataType = .double
        case .int32: dataType = .int32
        default: dataType = .float32
        }

        let shape: [NSNumber]
        if let rawShape = constraint?.shape, !rawShape.isEmpty {
            shape = rawShape.map { dim in
                dim.intValue > 0 ? dim : NSNumber(value: max(1, samples.count))
            }
        } else {
            shape = [NSNumber(value: max(1, samples.count))]
        }

        let array: MLMultiArray
        do {
            array = try MLMultiArray(shape: shape, dataType: dataType)
        } catch {
            throw CoreMLASRError.unsupportedModelInput("failed to allocate MLMultiArray \(shape): \(error.localizedDescription)")
        }

        let total = array.count
        let copyCount = min(total, samples.count)
        for idx in 0..<total {
            let sample: Float = idx < copyCount
                ? (samples[idx].isFinite ? min(max(samples[idx], -1.0), 1.0) : 0.0)
                : 0.0
            switch dataType {
            case .double:
                array[idx] = NSNumber(value: Double(sample))
            case .int32:
                array[idx] = NSNumber(value: Int32(clamping: Int((sample * 32_767.0).rounded())))
            default:
                array[idx] = NSNumber(value: sample)
            }
        }
        return array
    }

    private static func extractTranscript(
        from output: any MLFeatureProvider,
        description: MLModelDescription
    ) throws -> (text: String, confidence: Double) {
        let confidence: Double = {
            if let conf = output.featureValue(for: "confidence") {
                if conf.type == .double, conf.doubleValue.isFinite {
                    return min(max(conf.doubleValue, 0.0), 1.0)
                }
            }
            return 1.0
        }()

        var candidates: [String] = []
        if let predicted = description.predictedFeatureName {
            candidates.append(predicted)
        }
        candidates.append(contentsOf: ["text", "transcript", "transcription", "output", "tokens"])
        candidates.append(contentsOf: output.featureNames.sorted())

        var seen = Set<String>()
        for key in candidates where seen.insert(key).inserted {
            guard let feature = output.featureValue(for: key) else { continue }
            switch feature.type {
            case .string:
                let text = feature.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
                return (text, confidence)
            case .multiArray:
                guard let arr = feature.multiArrayValue else { continue }
                var scalars: [UnicodeScalar] = []
                scalars.reserveCapacity(arr.count)
                for idx in 0..<arr.count {
                    let code = arr[idx].intValue
                    if code == 0 { break }
                    if let scalar = UnicodeScalar(code), code >= 0x20 {
                        scalars.append(scalar)
                    }
                }
                let decoded = String(String.UnicodeScalarView(scalars)).trimmingCharacters(in: .whitespacesAndNewlines)
                return (decoded, confidence)
            default:
                continue
            }
        }

        throw CoreMLASRError.unsupportedModelOutput("no decodable string or token-array output in \(output.featureNames.sorted())")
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
