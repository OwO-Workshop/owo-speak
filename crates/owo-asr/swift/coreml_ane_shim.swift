// Public CoreML ANE shim for OwO Speak Parakeet TDT 0.6B (`coreml-ane` feature).
//
// Drives the FluidInference CoreML export of NVIDIA Parakeet TDT 0.6B v2/v3 (4 models):
// - `Preprocessor`: audio_signal [1, 240000] + audio_length -> mel [1, 128, 1501] + mel_length
// - `Encoder`: mel + mel_length -> encoder [1, 1024, 188] + encoder_length (one 15 s window)
// - `Decoder`: targets [1, 1] + target_length + h_in/c_in [2, 1, 640] -> decoder [1, 640, 1] + h_out/c_out
// - `JointDecision`: encoder_step [1, 1024, 1] + decoder_step [1, 640, 1] -> token_id, token_prob, duration
//
// Constraints enforced here:
// - Public `CoreML` framework exclusively (zero private `_ANEClient` / `AppleNeuralEngine`).
// - Always configures `MLComputeUnits.cpuAndNeuralEngine` (rawValue == 3) so Metal GPU
//   stays uncontended for LLM cleanup and 120 Hz OwO Pill rendering.
// - Applies `MLOptimizationHints.specializationStrategy = .fastPrediction` on macOS 15+.
// - Loads precompiled `.mlmodelc` bundles directly (never invokes runtime `MLModel.compileModel`).
// - Serializes every transcription on one handle via `NSLock` (decoder LSTM state is per call).
// - Zero force unwraps or `try!`.

import CoreML
import Foundation

private let kStatusOk: Int32 = 0
private let kStatusInvalidArg: Int32 = -1
private let kStatusInferenceFailed: Int32 = -2
private let kStatusBufferTooSmall: Int32 = -3

/// Samples per encoder window (15 s at 16 kHz); the encoder input shape is fixed to this length.
private let kWindowSamples: Int = 240_000
/// Tail of a full window (3 s) searched for the quietest cut point when audio spans windows.
private let kCutSearchSamples: Int = 48_000
/// Energy frame (20 ms) used when searching for the quietest cut point.
private let kCutFrameSamples: Int = 320
/// NeMo greedy TDT `max_symbols` per encoder frame before forcing a frame advance.
private let kMaxSymbolsPerEncoderStep: Int = 10

private final class CoreMlParakeetHandle {
    let preprocessor: MLModel
    let encoder: MLModel
    let decoder: MLModel
    let joint: MLModel
    let ctcSpotter: MLModel?
    let blankId: Int32
    let lock = NSLock()

    init(
        preprocessor: MLModel,
        encoder: MLModel,
        decoder: MLModel,
        joint: MLModel,
        ctcSpotter: MLModel?,
        blankId: Int32
    ) {
        self.preprocessor = preprocessor
        self.encoder = encoder
        self.decoder = decoder
        self.joint = joint
        self.ctcSpotter = ctcSpotter
        self.blankId = blankId
    }
}

private struct DecodedTokenEntry {
    var tokenId: Int32
    var durationSteps: Int32
    var confidence: Float
    var frameIndex: Int
}

private enum ShimDecodeError: Error {
    case bufferTooSmall
    case missingOutput(String)
}

private func writeErrorMessage(
    _ message: String,
    buffer: UnsafeMutablePointer<UInt8>?,
    capacity: Int
) {
    guard let buffer, capacity > 1 else { return }
    let bytes = Array(message.utf8.prefix(capacity - 1))
    for index in 0..<bytes.count {
        buffer[index] = bytes[index]
    }
    buffer[bytes.count] = 0
}

private func makeAneConfiguration(fastPrediction: Bool) -> MLModelConfiguration {
    let config = MLModelConfiguration()
    config.computeUnits = .cpuAndNeuralEngine
    if #available(macOS 15.0, *) {
        var hints = MLOptimizationHints()
        hints.reshapeFrequency = .infrequent
        if fastPrediction {
            hints.specializationStrategy = .fastPrediction
        }
        config.optimizationHints = hints
    }
    return config
}

private func loadPrecompiledModel(at path: String, config: MLModelConfiguration) throws -> MLModel {
    let url = URL(fileURLWithPath: path, isDirectory: true)
    return try MLModel(contentsOf: url, configuration: config)
}

private func int32Tensor(_ shape: [NSNumber], value: Int32) throws -> MLMultiArray {
    let arr = try MLMultiArray(shape: shape, dataType: .int32)
    arr.dataPointer.assumingMemoryBound(to: Int32.self).update(repeating: value, count: arr.count)
    return arr
}

private func multiArrayOutput(_ provider: MLFeatureProvider, _ name: String) throws -> MLMultiArray {
    guard let arr = provider.featureValue(for: name)?.multiArrayValue else {
        throw ShimDecodeError.missingOutput(name)
    }
    return arr
}

private func scalarInt(_ provider: MLFeatureProvider, _ name: String) throws -> Int {
    let arr = try multiArrayOutput(provider, name)
    guard arr.count > 0 else { throw ShimDecodeError.missingOutput(name) }
    return arr[0].intValue
}

/// Recurrent prediction-network state carried across tokens and across 15 s windows.
private struct DecoderState {
    var h: MLMultiArray
    var c: MLMultiArray
    var output: MLMultiArray
}

/// Feeds `token` through the LSTM prediction network, returning its output and next state.
private func stepDecoder(_ model: MLModel, token: Int32, h: MLMultiArray, c: MLMultiArray) throws -> DecoderState {
    let provider = try MLDictionaryFeatureProvider(dictionary: [
        "targets": MLFeatureValue(multiArray: try int32Tensor([1, 1], value: token)),
        "target_length": MLFeatureValue(multiArray: try int32Tensor([1], value: 1)),
        "h_in": MLFeatureValue(multiArray: h),
        "c_in": MLFeatureValue(multiArray: c),
    ])
    let out = try model.prediction(from: provider)
    return DecoderState(
        h: try multiArrayOutput(out, "h_out"),
        c: try multiArrayOutput(out, "c_out"),
        output: try multiArrayOutput(out, "decoder")
    )
}

/// Picks how many samples of `samples[0..<available]` go into the next window: everything if it
/// fits, else a cut at the quietest 20 ms frame in the window's last 3 s so no word is split.
private func windowLength(_ samples: UnsafePointer<Float>, available: Int) -> Int {
    guard available > kWindowSamples else { return available }
    var bestEnd = kWindowSamples
    var bestEnergy = Float.infinity
    var frameEnd = kWindowSamples
    while frameEnd - kCutFrameSamples >= kWindowSamples - kCutSearchSamples {
        var energy: Float = 0
        for idx in (frameEnd - kCutFrameSamples)..<frameEnd {
            energy += samples[idx] * samples[idx]
        }
        if energy < bestEnergy {
            bestEnergy = energy
            bestEnd = frameEnd - kCutFrameSamples / 2
        }
        frameEnd -= kCutFrameSamples
    }
    return bestEnd
}

/// Runs preprocessor + encoder over one zero-padded 15 s window of `count` real samples.
private func encodeWindow(
    handle: CoreMlParakeetHandle,
    samples: UnsafePointer<Float>,
    count: Int
) throws -> (encoder: MLMultiArray, frames: Int, encOut: MLFeatureProvider) {
    let audio = try MLMultiArray(shape: [1, NSNumber(value: kWindowSamples)], dataType: .float32)
    let dst = audio.dataPointer.assumingMemoryBound(to: Float.self)
    dst.update(from: samples, count: count)
    (dst + count).update(repeating: 0, count: kWindowSamples - count)

    let prepOut = try handle.preprocessor.prediction(from: MLDictionaryFeatureProvider(dictionary: [
        "audio_signal": MLFeatureValue(multiArray: audio),
        "audio_length": MLFeatureValue(multiArray: try int32Tensor([1], value: Int32(count))),
    ]))
    let encOut = try handle.encoder.prediction(from: MLDictionaryFeatureProvider(dictionary: [
        "mel": MLFeatureValue(multiArray: try multiArrayOutput(prepOut, "mel")),
        "mel_length": MLFeatureValue(multiArray: try multiArrayOutput(prepOut, "mel_length")),
    ]))
    let encoder = try multiArrayOutput(encOut, "encoder")
    guard encoder.shape.count == 3 else {
        throw ShimDecodeError.missingOutput("encoder [1, D, T]")
    }
    let maxFrames = encoder.shape[2].intValue
    let frames = min(max(try scalarInt(encOut, "encoder_length"), 0), maxFrames)
    return (encoder, frames, encOut)
}

/// NeMo greedy TDT decode over one encoder window, continuing from `state` / `lastToken`.
private func decodeWindow(
    handle: CoreMlParakeetHandle,
    encoder: MLMultiArray,
    frames: Int,
    state: inout DecoderState,
    remainingCapacity: Int
) throws -> [DecodedTokenEntry] {
    let featureDim = encoder.shape[1].intValue
    let dimStride = encoder.strides[1].intValue
    let timeStride = encoder.strides[2].intValue
    let encStep = try MLMultiArray(shape: [1, NSNumber(value: featureDim), 1], dataType: .float32)
    let stepPtr = encStep.dataPointer.assumingMemoryBound(to: Float.self)

    var entries: [DecodedTokenEntry] = []
    var frame = 0
    var symbolsOnFrame = 0
    var loadedFrame = -1

    while frame < frames {
        if loadedFrame != frame {
            for d in 0..<featureDim {
                stepPtr[d] = readFloatValue(encoder, linearIndex: d * dimStride + frame * timeStride)
            }
            loadedFrame = frame
        }
        let out = try handle.joint.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "encoder_step": MLFeatureValue(multiArray: encStep),
            "decoder_step": MLFeatureValue(multiArray: state.output),
        ]))
        let token = Int32(try scalarInt(out, "token_id"))
        let duration = max(try scalarInt(out, "duration"), 0)
        let prob = try multiArrayOutput(out, "token_prob")[0].floatValue

        if token == handle.blankId {
            frame += max(duration, 1)
            symbolsOnFrame = 0
            continue
        }

        if entries.count >= remainingCapacity {
            throw ShimDecodeError.bufferTooSmall
        }
        entries.append(DecodedTokenEntry(
            tokenId: token,
            durationSteps: Int32(duration),
            confidence: prob.isFinite ? min(max(prob, 0), 1) : 0,
            frameIndex: frame
        ))
        state = try stepDecoder(handle.decoder, token: token, h: state.h, c: state.c)

        if duration > 0 {
            frame += duration
            symbolsOnFrame = 0
        } else {
            symbolsOnFrame += 1
            if symbolsOnFrame >= kMaxSymbolsPerEncoderStep {
                frame += 1
                symbolsOnFrame = 0
            }
        }
    }
    return entries
}

private func isLengthKey(_ key: String) -> Bool {
    let lower = key.lowercased()
    return lower.contains("length") || lower.hasSuffix("_len") || lower == "len"
}

private func mapProviderForModel(
    source: MLFeatureProvider,
    targetModel: MLModel
) throws -> MLFeatureProvider {
    let targetInputs = targetModel.modelDescription.inputDescriptionsByName
    if targetInputs.isEmpty {
        return source
    }

    let sourceNames = source.featureNames.sorted()
    var mapped: [String: MLFeatureValue] = [:]

    // 1. Exact feature-name matches take priority.
    for inputName in targetInputs.keys.sorted() {
        if let val = source.featureValue(for: inputName) {
            mapped[inputName] = val
        }
    }

    // 2. Role-based fallback mapping for remaining unmatched inputs (length vs tensor payload).
    let unmatchedInputs = targetInputs.keys.sorted().filter { mapped[$0] == nil }
    if !unmatchedInputs.isEmpty {
        let unusedSources = sourceNames.filter { srcName in
            !mapped.keys.contains(srcName)
        }
        let unusedLengthSources = unusedSources.filter { isLengthKey($0) }
        let unusedDataSources = unusedSources.filter { !isLengthKey($0) }

        var lenIdx = 0
        var dataIdx = 0
        for inputName in unmatchedInputs {
            if isLengthKey(inputName) {
                if lenIdx < unusedLengthSources.count,
                    let val = source.featureValue(for: unusedLengthSources[lenIdx])
                {
                    mapped[inputName] = val
                    lenIdx += 1
                }
            } else if dataIdx < unusedDataSources.count,
                let val = source.featureValue(for: unusedDataSources[dataIdx])
            {
                mapped[inputName] = val
                dataIdx += 1
            }
        }
    }

    if mapped.isEmpty {
        return source
    }
    return try MLDictionaryFeatureProvider(dictionary: mapped)
}

private func readFloatValue(_ array: MLMultiArray, linearIndex: Int) -> Float {
    switch array.dataType {
    case .float32:
        let ptr = array.dataPointer.assumingMemoryBound(to: Float.self)
        return ptr[linearIndex]
    case .double:
        let ptr = array.dataPointer.assumingMemoryBound(to: Double.self)
        return Float(ptr[linearIndex])
    case .int32:
        let ptr = array.dataPointer.assumingMemoryBound(to: Int32.self)
        return Float(ptr[linearIndex])
    default:
        return array[linearIndex].floatValue
    }
}

private func argmaxWithSoftmaxConfidence(
    _ array: MLMultiArray,
    start: Int,
    count: Int
) -> (index: Int, probability: Float) {
    guard count > 0, start >= 0, start + count <= array.count else {
        return (0, 0.0)
    }
    var bestIdx = 0
    var bestVal = -Float.infinity
    for offset in 0..<count {
        let val = readFloatValue(array, linearIndex: start + offset)
        if val > bestVal {
            bestVal = val
            bestIdx = offset
        }
    }
    if !bestVal.isFinite {
        return (bestIdx, 0.0)
    }
    var sumExp: Double = 0.0
    for offset in 0..<count {
        let val = readFloatValue(array, linearIndex: start + offset)
        if val.isFinite {
            sumExp += exp(Double(val - bestVal))
        }
    }
    let prob: Float = sumExp > 0.0 ? Float(1.0 / sumExp) : 0.0
    return (bestIdx, min(max(prob, 0.0), 1.0))
}

private func decodeFrameLogitsGreedy(
    logits: MLMultiArray,
    outCapacity: Int
) throws -> [DecodedTokenEntry] {
    let shape = logits.shape.map { $0.intValue }
    let frames: Int
    let vocabSize: Int
    if shape.count == 3, shape[0] == 1 {
        frames = shape[1]
        vocabSize = shape[2]
    } else if shape.count == 2 {
        frames = shape[0]
        vocabSize = shape[1]
    } else {
        return []
    }
    guard frames > 0, vocabSize > 1 else { return [] }
    let blankId = vocabSize - 1
    var entries: [DecodedTokenEntry] = []
    var prevToken = -1

    for t in 0..<frames {
        let pick = argmaxWithSoftmaxConfidence(logits, start: t * vocabSize, count: vocabSize)
        if pick.index == blankId || pick.index == prevToken {
            prevToken = pick.index
            continue
        }
        if entries.count >= outCapacity {
            throw ShimDecodeError.bufferTooSmall
        }
        entries.append(
            DecodedTokenEntry(
                tokenId: Int32(pick.index),
                durationSteps: 1,
                confidence: pick.probability,
                frameIndex: t
            )
        )
        prevToken = pick.index
    }
    return entries
}

private func applyOptionalCtcSpotter(
    ctcSpotter: MLModel,
    encOut: MLFeatureProvider,
    entries: inout [DecodedTokenEntry],
    outCapacity: Int
) throws {
    let ctcProvider = try mapProviderForModel(source: encOut, targetModel: ctcSpotter)
    let ctcOut = try ctcSpotter.prediction(from: ctcProvider)

    // If TDT produced tokens, fuse per-token CTC confidence boosts when available.
    if !entries.isEmpty {
        if let ctcConf = ctcOut.featureValue(for: "confidences")?.multiArrayValue {
            for idx in 0..<min(entries.count, ctcConf.count) {
                let boosted = min(max(ctcConf[idx].floatValue, 0.0), 1.0)
                if boosted > entries[idx].confidence {
                    entries[idx].confidence = boosted
                }
            }
            return
        }
        if let ctcLogits = (ctcOut.featureValue(for: "ctc_logits")
            ?? ctcOut.featureValue(for: "logits"))?.multiArrayValue
        {
            let shape = ctcLogits.shape.map { $0.intValue }
            let frames: Int
            let vocabSize: Int
            if shape.count == 3, shape[0] == 1 {
                frames = shape[1]
                vocabSize = shape[2]
            } else if shape.count == 2 {
                frames = shape[0]
                vocabSize = shape[1]
            } else {
                return
            }
            guard frames > 0, vocabSize > 0 else { return }
            for idx in 0..<entries.count {
                let tok = Int(entries[idx].tokenId)
                let frame = min(max(entries[idx].frameIndex, 0), frames - 1)
                if tok >= 0 && tok < vocabSize {
                    let rowStart = frame * vocabSize
                    let peak = argmaxWithSoftmaxConfidence(ctcLogits, start: rowStart, count: vocabSize)
                    if peak.index == tok && peak.probability > entries[idx].confidence {
                        entries[idx].confidence = peak.probability
                    }
                }
            }
        }
        return
    }

    // If TDT emitted zero tokens, allow CTC spotter fallback tokens when present.
    if let ctcTokens = ctcOut.featureValue(for: "tokens")?.multiArrayValue {
        let count = ctcTokens.count
        if count > outCapacity {
            throw ShimDecodeError.bufferTooSmall
        }
        let confArray = ctcOut.featureValue(for: "confidences")?.multiArrayValue
        for idx in 0..<count {
            let conf: Float = if let confArray, idx < confArray.count {
                min(max(confArray[idx].floatValue, 0.0), 1.0)
            } else {
                1.0
            }
            entries.append(
                DecodedTokenEntry(
                    tokenId: ctcTokens[idx].int32Value,
                    durationSteps: 1,
                    confidence: conf,
                    frameIndex: idx
                )
            )
        }
    } else if let ctcLogits = (ctcOut.featureValue(for: "ctc_logits")
        ?? ctcOut.featureValue(for: "logits"))?.multiArrayValue
    {
        entries = try decodeFrameLogitsGreedy(logits: ctcLogits, outCapacity: outCapacity)
    }
}

/// Returns the Apple SDK rawValue of `MLComputeUnits.cpuAndNeuralEngine` (expected: `3`).
@_cdecl("owo_coreml_compute_units_cpu_and_ane")
public func owo_coreml_compute_units_cpu_and_ane() -> Int32 {
    return Int32(MLComputeUnits.cpuAndNeuralEngine.rawValue)
}

/// Opens the four precompiled Parakeet TDT `.mlmodelc` bundles configured for `cpuAndNeuralEngine`.
@_cdecl("owo_coreml_parakeet_open")
public func owo_coreml_parakeet_open(
    preprocessorPath: UnsafePointer<CChar>?,
    encoderPath: UnsafePointer<CChar>?,
    decoderPath: UnsafePointer<CChar>?,
    jointPath: UnsafePointer<CChar>?,
    ctcSpotterPath: UnsafePointer<CChar>?,
    blankId: Int32,
    computeUnits: Int32,
    fastPrediction: UInt8,
    errBuf: UnsafeMutablePointer<UInt8>?,
    errBufLen: Int
) -> UnsafeMutableRawPointer? {
    guard computeUnits == Int32(MLComputeUnits.cpuAndNeuralEngine.rawValue) else {
        writeErrorMessage(
            "CoreML computeUnits must equal cpuAndNeuralEngine (3)",
            buffer: errBuf,
            capacity: errBufLen
        )
        return nil
    }

    guard let preprocessorPath, let encoderPath, let decoderPath, let jointPath, blankId > 0 else {
        writeErrorMessage(
            "required .mlmodelc bundle path pointer was null or blank id was not positive",
            buffer: errBuf,
            capacity: errBufLen
        )
        return nil
    }

    let config = makeAneConfiguration(fastPrediction: fastPrediction != 0)
    do {
        let ctcModel: MLModel? = try ctcSpotterPath.map {
            try loadPrecompiledModel(at: String(cString: $0), config: config)
        }
        let handle = CoreMlParakeetHandle(
            preprocessor: try loadPrecompiledModel(at: String(cString: preprocessorPath), config: config),
            encoder: try loadPrecompiledModel(at: String(cString: encoderPath), config: config),
            decoder: try loadPrecompiledModel(at: String(cString: decoderPath), config: config),
            joint: try loadPrecompiledModel(at: String(cString: jointPath), config: config),
            ctcSpotter: ctcModel,
            blankId: blankId
        )
        return Unmanaged.passRetained(handle).toOpaque()
    } catch {
        writeErrorMessage(
            "CoreML precompiled model load failed: \(error.localizedDescription)",
            buffer: errBuf,
            capacity: errBufLen
        )
        return nil
    }
}

/// Runs a serialized CoreML ANE Parakeet TDT inference pass over validated 16 kHz mono PCM.
///
/// Audio longer than one 15 s encoder window is split into consecutive windows; the decoder
/// state and frame offset carry across windows so the transcript stays one token stream.
@_cdecl("owo_coreml_parakeet_transcribe")
public func owo_coreml_parakeet_transcribe(
    rawHandle: UnsafeMutableRawPointer?,
    samplesPtr: UnsafePointer<Float>?,
    sampleCount: Int,
    outTokens: UnsafeMutablePointer<Int32>?,
    outFrames: UnsafeMutablePointer<Int32>?,
    outDurations: UnsafeMutablePointer<Int32>?,
    outConfidences: UnsafeMutablePointer<Float>?,
    outCapacity: Int,
    outLen: UnsafeMutablePointer<Int>?,
    errBuf: UnsafeMutablePointer<UInt8>?,
    errBufLen: Int
) -> Int32 {
    guard
        let rawHandle,
        let samplesPtr,
        sampleCount > 0,
        let outTokens,
        let outFrames,
        let outDurations,
        let outConfidences,
        outCapacity > 0,
        let outLen
    else {
        writeErrorMessage("invalid CoreML transcribe arguments", buffer: errBuf, capacity: errBufLen)
        return kStatusInvalidArg
    }

    let handle = Unmanaged<CoreMlParakeetHandle>.fromOpaque(rawHandle).takeUnretainedValue()
    handle.lock.lock()
    defer { handle.lock.unlock() }

    do {
        // NeMo starts the prediction network from the blank token with zero LSTM state.
        let zeroH = try MLMultiArray(shape: [2, 1, 640], dataType: .float32)
        let zeroC = try MLMultiArray(shape: [2, 1, 640], dataType: .float32)
        zeroH.dataPointer.assumingMemoryBound(to: Float.self).update(repeating: 0, count: zeroH.count)
        zeroC.dataPointer.assumingMemoryBound(to: Float.self).update(repeating: 0, count: zeroC.count)
        var state = try stepDecoder(handle.decoder, token: handle.blankId, h: zeroH, c: zeroC)

        var entries: [DecodedTokenEntry] = []
        var frameOffset = 0
        var windowStart = 0
        while windowStart < sampleCount {
            let count = windowLength(samplesPtr + windowStart, available: sampleCount - windowStart)
            let window = try encodeWindow(handle: handle, samples: samplesPtr + windowStart, count: count)
            var windowEntries = try decodeWindow(
                handle: handle,
                encoder: window.encoder,
                frames: window.frames,
                state: &state,
                remainingCapacity: outCapacity - entries.count
            )
            if let ctcSpotter = handle.ctcSpotter {
                try applyOptionalCtcSpotter(
                    ctcSpotter: ctcSpotter,
                    encOut: window.encOut,
                    entries: &windowEntries,
                    outCapacity: outCapacity - entries.count
                )
            }
            entries += windowEntries.map { entry in
                var shifted = entry
                shifted.frameIndex += frameOffset
                return shifted
            }
            frameOffset += window.frames
            windowStart += count
        }

        if entries.count > outCapacity {
            throw ShimDecodeError.bufferTooSmall
        }
        for (idx, entry) in entries.enumerated() {
            outTokens[idx] = entry.tokenId
            outFrames[idx] = Int32(clamping: entry.frameIndex)
            outDurations[idx] = entry.durationSteps
            outConfidences[idx] = entry.confidence
        }
        outLen.pointee = entries.count
        return kStatusOk
    } catch ShimDecodeError.bufferTooSmall {
        writeErrorMessage(
            "decoded token count exceeds caller output buffer capacity",
            buffer: errBuf,
            capacity: errBufLen
        )
        return kStatusBufferTooSmall
    } catch {
        writeErrorMessage(
            "CoreML ANE inference failed: \(error)",
            buffer: errBuf,
            capacity: errBufLen
        )
        return kStatusInferenceFailed
    }
}

/// Releases a previously opened `CoreMlParakeetHandle`.
@_cdecl("owo_coreml_parakeet_close")
public func owo_coreml_parakeet_close(rawHandle: UnsafeMutableRawPointer?) {
    guard let rawHandle else { return }
    Unmanaged<CoreMlParakeetHandle>.fromOpaque(rawHandle).release()
}
