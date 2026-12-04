// Public CoreML ANE shim for OwO Speak Parakeet TDT 0.6B (`coreml-ane` feature).
//
// Constraints enforced here:
// - Public `CoreML` framework exclusively (zero private `_ANEClient` / `AppleNeuralEngine`).
// - Always configures `MLComputeUnits.cpuAndNeuralEngine` (rawValue == 3) so Metal GPU
//   stays uncontended for LLM cleanup and 120 Hz OwO Pill rendering.
// - Applies `MLOptimizationHints.specializationStrategy = .fastPrediction` on macOS 15+.
// - Loads precompiled `.mlmodelc` bundles directly (never invokes runtime `MLModel.compileModel`).
// - Enforces strict single-writer serialization on stateful `MLState` via `NSLock`.
// - Zero force unwraps or `try!`.

import CoreML
import Foundation

private let kStatusOk: Int32 = 0
private let kStatusInvalidArg: Int32 = -1
private let kStatusInferenceFailed: Int32 = -2
private let kStatusBufferTooSmall: Int32 = -3

private let kDefaultTdtDurationBins: Int = 5
private let kMaxSymbolsPerEncoderStep: Int = 10

private final class CoreMlParakeetHandle {
    let preprocessor: MLModel
    let encoder: MLModel
    let decoderJoint: MLModel
    let ctcSpotter: MLModel?
    let stateLock = NSLock()
    var decoderStateBox: AnyObject?

    init(
        preprocessor: MLModel,
        encoder: MLModel,
        decoderJoint: MLModel,
        ctcSpotter: MLModel?,
        decoderStateBox: AnyObject?
    ) {
        self.preprocessor = preprocessor
        self.encoder = encoder
        self.decoderJoint = decoderJoint
        self.ctcSpotter = ctcSpotter
        self.decoderStateBox = decoderStateBox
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
    case invalidTensorLayout(String)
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

private func makeScalarLengthArray(
    value: Int,
    description: MLFeatureDescription?
) throws -> MLMultiArray {
    let dtype = description?.multiArrayConstraint?.dataType ?? .int32
    let targetShape: [NSNumber]
    if let constraintShape = description?.multiArrayConstraint?.shape, !constraintShape.isEmpty {
        targetShape = constraintShape.map { dim in
            dim.intValue > 0 ? dim : NSNumber(value: 1)
        }
    } else {
        targetShape = [1]
    }
    let arr = try MLMultiArray(shape: targetShape, dataType: dtype)
    if arr.count > 0 {
        arr[0] = NSNumber(value: value)
    }
    return arr
}

private func makeTokenArray(
    tokenId: Int,
    description: MLFeatureDescription?
) throws -> MLMultiArray {
    let dtype = description?.multiArrayConstraint?.dataType ?? .int32
    let targetShape: [NSNumber]
    if let constraintShape = description?.multiArrayConstraint?.shape, !constraintShape.isEmpty {
        targetShape = constraintShape.map { dim in
            dim.intValue > 0 ? dim : NSNumber(value: 1)
        }
    } else {
        targetShape = [1, 1]
    }
    let arr = try MLMultiArray(shape: targetShape, dataType: dtype)
    for idx in 0..<arr.count {
        arr[idx] = NSNumber(value: tokenId)
    }
    return arr
}

private func makeZeroArray(description: MLFeatureDescription) throws -> MLMultiArray {
    let dtype = description.multiArrayConstraint?.dataType ?? .float32
    let rawShape = description.multiArrayConstraint?.shape ?? [1]
    let resolvedShape: [NSNumber] = rawShape.isEmpty
        ? [1]
        : rawShape.map { dim in dim.intValue > 0 ? dim : NSNumber(value: 1) }
    let arr = try MLMultiArray(shape: resolvedShape, dataType: dtype)
    for idx in 0..<arr.count {
        arr[idx] = 0
    }
    return arr
}

private func isLengthKey(_ key: String) -> Bool {
    let lower = key.lowercased()
    return lower.contains("length") || lower.hasSuffix("_len") || lower == "len"
}

private func buildPreprocessorProvider(
    model: MLModel,
    audioArray: MLMultiArray,
    sampleCount: Int
) throws -> MLFeatureProvider {
    let inputs = model.modelDescription.inputDescriptionsByName
    var dict: [String: MLFeatureValue] = [:]

    // Pick audio signal key deterministically (prefer canonical Parakeet names).
    let sortedKeys = inputs.keys.sorted()
    let audioKey: String
    if inputs["audio_signal"] != nil {
        audioKey = "audio_signal"
    } else if inputs["audio"] != nil {
        audioKey = "audio"
    } else if let nonLength = sortedKeys.first(where: { !isLengthKey($0) }) {
        audioKey = nonLength
    } else {
        audioKey = "audio_signal"
    }
    dict[audioKey] = MLFeatureValue(multiArray: audioArray)

    // Populate explicit `audio_length` (or length-named input) whenever the preprocessor declares one.
    let lengthCandidates = ["audio_length", "audio_signal_length", "length"]
    if let matchedLenKey = lengthCandidates.first(where: { inputs[$0] != nil })
        ?? sortedKeys.first(where: { $0 != audioKey && isLengthKey($0) })
    {
        let lenArray = try makeScalarLengthArray(value: sampleCount, description: inputs[matchedLenKey])
        dict[matchedLenKey] = MLFeatureValue(multiArray: lenArray)
    }

    return try MLDictionaryFeatureProvider(dictionary: dict)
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

private func findPrimaryEncoderArray(_ encOut: MLFeatureProvider) -> (name: String, array: MLMultiArray)? {
    let preferredNames = ["encoder_outputs", "encoder_output", "encoder", "encoded"]
    for name in preferredNames {
        if let arr = encOut.featureValue(for: name)?.multiArrayValue {
            return (name, arr)
        }
    }
    for name in encOut.featureNames.sorted() where !isLengthKey(name) {
        if let arr = encOut.featureValue(for: name)?.multiArrayValue {
            return (name, arr)
        }
    }
    return nil
}

private func extractEncoderLength(_ encOut: MLFeatureProvider, defaultFrames: Int) -> Int {
    let lenNames = ["encoder_length", "encoded_length", "encoder_lengths", "length"]
    for name in lenNames {
        if let arr = encOut.featureValue(for: name)?.multiArrayValue, arr.count > 0 {
            let v = arr[0].intValue
            if v > 0 {
                return min(v, defaultFrames)
            }
        }
    }
    return defaultFrames
}

private func sliceEncoderFrame(
    encoderArray: MLMultiArray,
    frameIndex: Int,
    featureDim: Int,
    timeIsLastAxis: Bool,
    targetDescription: MLFeatureDescription?
) throws -> MLMultiArray {
    let targetShape: [NSNumber] = timeIsLastAxis
        ? [1, NSNumber(value: featureDim), 1]
        : [1, 1, NSNumber(value: featureDim)]
    let dtype = targetDescription?.multiArrayConstraint?.dataType ?? .float32
    let frameArray = try MLMultiArray(shape: targetShape, dataType: dtype)
    let strides = encoderArray.strides.map { $0.intValue }

    if encoderArray.shape.count == 3, strides.count == 3 {
        let s1 = strides[1]
        let s2 = strides[2]
        for d in 0..<featureDim {
            let srcIdx = timeIsLastAxis ? (d * s1 + frameIndex * s2) : (frameIndex * s1 + d * s2)
            let val = readFloatValue(encoderArray, linearIndex: srcIdx)
            frameArray[d] = NSNumber(value: val)
        }
    } else if encoderArray.shape.count == 2, strides.count == 2 {
        let s0 = strides[0]
        let s1 = strides[1]
        for d in 0..<featureDim {
            let srcIdx = timeIsLastAxis ? (d * s0 + frameIndex * s1) : (frameIndex * s0 + d * s1)
            let val = readFloatValue(encoderArray, linearIndex: srcIdx)
            frameArray[d] = NSNumber(value: val)
        }
    } else {
        throw ShimDecodeError.invalidTensorLayout("unsupported encoder rank \(encoderArray.shape.count)")
    }
    return frameArray
}

private func decoderExpectsAutoregressiveStep(_ model: MLModel) -> Bool {
    let inputs = model.modelDescription.inputDescriptionsByName
    let targetKeys = ["targets", "target", "decoder_input", "target_tokens", "token"]
    return targetKeys.contains(where: { inputs[$0] != nil })
}

private func runAutoregressiveTdtDecode(
    handle: CoreMlParakeetHandle,
    encOut: MLFeatureProvider,
    outCapacity: Int
) throws -> [DecodedTokenEntry]? {
    guard let (_, encoderArray) = findPrimaryEncoderArray(encOut) else {
        return nil
    }
    let shape = encoderArray.shape.map { $0.intValue }
    let featureDim: Int
    let maxFrames: Int
    let timeIsLastAxis: Bool

    let decInputs = handle.decoderJoint.modelDescription.inputDescriptionsByName
    let encInputKey = ["encoder_step", "encoder_outputs", "encoder_frame", "encoder"]
        .first(where: { decInputs[$0] != nil })
        ?? decInputs.keys.sorted().first(where: { $0.lowercased().contains("enc") && !isLengthKey($0) })
    guard let encInputKey else {
        return nil
    }

    if shape.count == 3 {
        let d1 = shape[1]
        let d2 = shape[2]
        // Infer [1, D, T] vs [1, T, D] from decoder input constraint when available.
        let constraintShape = decInputs[encInputKey]?.multiArrayConstraint?.shape.map { $0.intValue } ?? []
        if constraintShape.count == 3, constraintShape[1] == d1, constraintShape[2] == 1 {
            featureDim = d1
            maxFrames = d2
            timeIsLastAxis = true
        } else if constraintShape.count == 3, constraintShape[2] == d2, constraintShape[1] == 1 {
            featureDim = d2
            maxFrames = d1
            timeIsLastAxis = false
        } else {
            // NeMo/FluidAudio Parakeet CoreML default layout is [1, D=1024, T].
            featureDim = d1
            maxFrames = d2
            timeIsLastAxis = true
        }
    } else if shape.count == 2 {
        featureDim = shape[0]
        maxFrames = shape[1]
        timeIsLastAxis = true
    } else {
        return nil
    }

    let totalFrames = extractEncoderLength(encOut, defaultFrames: maxFrames)
    if totalFrames <= 0 || featureDim <= 0 {
        return []
    }

    guard let targetKey = ["targets", "target", "decoder_input", "target_tokens", "token"]
        .first(where: { decInputs[$0] != nil })
    else {
        return nil
    }
    let targetLenKey = ["target_length", "targets_length", "decoder_length"]
        .first(where: { decInputs[$0] != nil })

    // Initialize explicit recurrent state tensors (e.g. h_in / c_in) when the model is not using MLState.
    let hInKey = ["h_in", "hidden_in", "state_h", "h"].first(where: { decInputs[$0] != nil })
    let cInKey = ["c_in", "cell_in", "state_c", "c"].first(where: { decInputs[$0] != nil })
    var hState: MLMultiArray? = nil
    var cState: MLMultiArray? = nil
    if let hInKey, let desc = decInputs[hInKey] {
        hState = try makeZeroArray(description: desc)
    }
    if let cInKey, let desc = decInputs[cInKey] {
        cState = try makeZeroArray(description: desc)
    }

    var results: [DecodedTokenEntry] = []
    var lastToken = 0
    var frameIdx = 0
    var symbolsOnStep = 0

    while frameIdx < totalFrames {
        let encFrame = try sliceEncoderFrame(
            encoderArray: encoderArray,
            frameIndex: frameIdx,
            featureDim: featureDim,
            timeIsLastAxis: timeIsLastAxis,
            targetDescription: decInputs[encInputKey]
        )

        var stepDict: [String: MLFeatureValue] = [
            encInputKey: MLFeatureValue(multiArray: encFrame),
            targetKey: MLFeatureValue(
                multiArray: try makeTokenArray(tokenId: lastToken, description: decInputs[targetKey])
            ),
        ]
        if let targetLenKey {
            stepDict[targetLenKey] = MLFeatureValue(
                multiArray: try makeScalarLengthArray(value: 1, description: decInputs[targetLenKey])
            )
        }
        if let hInKey, let hState {
            stepDict[hInKey] = MLFeatureValue(multiArray: hState)
        }
        if let cInKey, let cState {
            stepDict[cInKey] = MLFeatureValue(multiArray: cState)
        }

        let stepProvider = try MLDictionaryFeatureProvider(dictionary: stepDict)
        let stepOut: MLFeatureProvider
        if #available(macOS 15.0, *), let state = handle.decoderStateBox as? MLState {
            stepOut = try handle.decoderJoint.prediction(from: stepProvider, using: state)
        } else {
            stepOut = try handle.decoderJoint.prediction(from: stepProvider)
        }

        let tokenId: Int
        let tokenProb: Float
        let durationStep: Int
        let blankId: Int

        if let tokLogits = stepOut.featureValue(for: "token_logits")?.multiArrayValue {
            let vocabCount = tokLogits.count
            blankId = max(vocabCount - 1, 0)
            let picked = argmaxWithSoftmaxConfidence(tokLogits, start: 0, count: vocabCount)
            tokenId = picked.index
            tokenProb = picked.probability
            if let durLogits = stepOut.featureValue(for: "duration_logits")?.multiArrayValue,
                durLogits.count > 0
            {
                let durPick = argmaxWithSoftmaxConfidence(durLogits, start: 0, count: durLogits.count)
                durationStep = durPick.index
            } else {
                durationStep = 1
            }
        } else if let jointLogits = (stepOut.featureValue(for: "logits")
            ?? stepOut.featureValue(for: "joint_logits"))?.multiArrayValue,
            jointLogits.count > kDefaultTdtDurationBins
        {
            let vocabCount = jointLogits.count - kDefaultTdtDurationBins
            blankId = max(vocabCount - 1, 0)
            let picked = argmaxWithSoftmaxConfidence(jointLogits, start: 0, count: vocabCount)
            tokenId = picked.index
            tokenProb = picked.probability
            let durPick = argmaxWithSoftmaxConfidence(
                jointLogits,
                start: vocabCount,
                count: kDefaultTdtDurationBins
            )
            durationStep = durPick.index
        } else {
            // Output schema does not expose step logits; defer to single-shot extraction fallback.
            return nil
        }

        if tokenId == blankId {
            frameIdx += max(1, durationStep)
            symbolsOnStep = 0
            continue
        }

        if results.count >= outCapacity {
            throw ShimDecodeError.bufferTooSmall
        }
        results.append(
            DecodedTokenEntry(
                tokenId: Int32(tokenId),
                durationSteps: Int32(max(1, durationStep)),
                confidence: tokenProb,
                frameIndex: frameIdx
            )
        )
        lastToken = tokenId

        // Commit updated recurrent state only after emitting a non-blank token.
        if let nextH = (stepOut.featureValue(for: "h_out")
            ?? stepOut.featureValue(for: "hidden_out")
            ?? stepOut.featureValue(for: "h_next"))?.multiArrayValue
        {
            hState = nextH
        }
        if let nextC = (stepOut.featureValue(for: "c_out")
            ?? stepOut.featureValue(for: "cell_out")
            ?? stepOut.featureValue(for: "c_next"))?.multiArrayValue
        {
            cState = nextC
        }

        if durationStep > 0 {
            frameIdx += durationStep
            symbolsOnStep = 0
        } else {
            symbolsOnStep += 1
            if symbolsOnStep >= kMaxSymbolsPerEncoderStep {
                frameIdx += 1
                symbolsOnStep = 0
            }
        }
    }

    return results
}

private func runSingleShotDecode(
    handle: CoreMlParakeetHandle,
    encOut: MLFeatureProvider,
    outCapacity: Int
) throws -> [DecodedTokenEntry] {
    let decProvider = try mapProviderForModel(source: encOut, targetModel: handle.decoderJoint)
    let decOut: MLFeatureProvider
    if #available(macOS 15.0, *), let state = handle.decoderStateBox as? MLState {
        decOut = try handle.decoderJoint.prediction(from: decProvider, using: state)
    } else {
        decOut = try handle.decoderJoint.prediction(from: decProvider)
    }

    if let tokenFeature = decOut.featureValue(for: "tokens")?.multiArrayValue {
        let count = tokenFeature.count
        if count > outCapacity {
            throw ShimDecodeError.bufferTooSmall
        }
        let durArray = decOut.featureValue(for: "durations")?.multiArrayValue
        let confArray = decOut.featureValue(for: "confidences")?.multiArrayValue
        var entries: [DecodedTokenEntry] = []
        entries.reserveCapacity(count)
        var cursor = 0
        for idx in 0..<count {
            let tok = tokenFeature[idx].int32Value
            let dur: Int32 = if let durArray, idx < durArray.count {
                max(1, durArray[idx].int32Value)
            } else {
                1
            }
            let conf: Float = if let confArray, idx < confArray.count {
                confArray[idx].floatValue
            } else {
                1.0
            }
            entries.append(
                DecodedTokenEntry(
                    tokenId: tok,
                    durationSteps: dur,
                    confidence: conf,
                    frameIndex: cursor
                )
            )
            cursor += Int(dur)
        }
        return entries
    }

    // Fallback: greedy argmax over frame-level `[1, T, V]` or `[T, V]` logits if present.
    if let logits = (decOut.featureValue(for: "logits")
        ?? decOut.featureValue(for: "token_logits"))?.multiArrayValue
    {
        return try decodeFrameLogitsGreedy(logits: logits, outCapacity: outCapacity)
    }

    return []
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

/// Opens precompiled Parakeet TDT `.mlmodelc` bundles configured for `cpuAndNeuralEngine`.
@_cdecl("owo_coreml_parakeet_open")
public func owo_coreml_parakeet_open(
    preprocessorPath: UnsafePointer<CChar>?,
    encoderPath: UnsafePointer<CChar>?,
    decoderJointPath: UnsafePointer<CChar>?,
    ctcSpotterPath: UnsafePointer<CChar>?,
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

    guard
        let preprocessorPath,
        let encoderPath,
        let decoderJointPath
    else {
        writeErrorMessage(
            "required .mlmodelc bundle path pointer was null",
            buffer: errBuf,
            capacity: errBufLen
        )
        return nil
    }

    let prepStr = String(cString: preprocessorPath)
    let encStr = String(cString: encoderPath)
    let decStr = String(cString: decoderJointPath)
    let config = makeAneConfiguration(fastPrediction: fastPrediction != 0)

    do {
        let prepModel = try loadPrecompiledModel(at: prepStr, config: config)
        let encModel = try loadPrecompiledModel(at: encStr, config: config)
        let decModel = try loadPrecompiledModel(at: decStr, config: config)

        let ctcModel: MLModel?
        if let ctcSpotterPath {
            let ctcStr = String(cString: ctcSpotterPath)
            ctcModel = try loadPrecompiledModel(at: ctcStr, config: config)
        } else {
            ctcModel = nil
        }

        var stateBox: AnyObject? = nil
        if #available(macOS 15.0, *) {
            if decModel.modelDescription.stateDescriptionsByName.isEmpty == false {
                stateBox = decModel.makeState()
            }
        }

        let handle = CoreMlParakeetHandle(
            preprocessor: prepModel,
            encoder: encModel,
            decoderJoint: decModel,
            ctcSpotter: ctcModel,
            decoderStateBox: stateBox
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
@_cdecl("owo_coreml_parakeet_transcribe")
public func owo_coreml_parakeet_transcribe(
    rawHandle: UnsafeMutableRawPointer?,
    samplesPtr: UnsafePointer<Float>?,
    sampleCount: Int,
    outTokens: UnsafeMutablePointer<Int32>?,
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
        let outDurations,
        let outConfidences,
        outCapacity > 0,
        let outLen
    else {
        writeErrorMessage("invalid CoreML transcribe arguments", buffer: errBuf, capacity: errBufLen)
        return kStatusInvalidArg
    }

    let handle = Unmanaged<CoreMlParakeetHandle>.fromOpaque(rawHandle).takeUnretainedValue()
    // Strict single-writer serialization on MLState (Apple MLState.h requirement).
    handle.stateLock.lock()
    defer { handle.stateLock.unlock() }

    do {
        let shape: [NSNumber] = [1, NSNumber(value: sampleCount)]
        let audioArray = try MLMultiArray(shape: shape, dataType: .float32)
        let dstPtr = audioArray.dataPointer.assumingMemoryBound(to: Float.self)
        dstPtr.update(from: samplesPtr, count: sampleCount)

        let prepProvider = try buildPreprocessorProvider(
            model: handle.preprocessor,
            audioArray: audioArray,
            sampleCount: sampleCount
        )
        let prepOut = try handle.preprocessor.prediction(from: prepProvider)

        let encProvider = try mapProviderForModel(source: prepOut, targetModel: handle.encoder)
        let encOut = try handle.encoder.prediction(from: encProvider)

        // Reset stateful decoder MLState at the start of each segment if applicable.
        if #available(macOS 15.0, *),
            handle.decoderJoint.modelDescription.stateDescriptionsByName.isEmpty == false
        {
            handle.decoderStateBox = handle.decoderJoint.makeState()
        }

        var entries: [DecodedTokenEntry]
        if decoderExpectsAutoregressiveStep(handle.decoderJoint),
            let stepped = try runAutoregressiveTdtDecode(
                handle: handle,
                encOut: encOut,
                outCapacity: outCapacity
            )
        {
            entries = stepped
        } else {
            entries = try runSingleShotDecode(
                handle: handle,
                encOut: encOut,
                outCapacity: outCapacity
            )
        }

        if let ctcSpotter = handle.ctcSpotter {
            try applyOptionalCtcSpotter(
                ctcSpotter: ctcSpotter,
                encOut: encOut,
                entries: &entries,
                outCapacity: outCapacity
            )
        }

        if entries.count > outCapacity {
            writeErrorMessage(
                "decoded token count exceeds caller output buffer capacity",
                buffer: errBuf,
                capacity: errBufLen
            )
            return kStatusBufferTooSmall
        }

        for idx in 0..<entries.count {
            outTokens[idx] = entries[idx].tokenId
            outDurations[idx] = entries[idx].durationSteps
            outConfidences[idx] = entries[idx].confidence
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
            "CoreML ANE inference failed: \(error.localizedDescription)",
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
