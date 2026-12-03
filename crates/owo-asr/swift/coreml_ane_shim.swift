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

        let prepInputName = handle.preprocessor.modelDescription.inputDescriptionsByName.keys.first
            ?? "audio_signal"
        let prepProvider = try MLDictionaryFeatureProvider(dictionary: [
            prepInputName: MLFeatureValue(multiArray: audioArray)
        ])
        let prepOut = try handle.preprocessor.prediction(from: prepProvider)

        let encOut = try handle.encoder.prediction(from: prepOut)

        let decOut: MLFeatureProvider
        if #available(macOS 15.0, *), let state = handle.decoderStateBox as? MLState {
            decOut = try handle.decoderJoint.prediction(from: encOut, using: state)
        } else {
            decOut = try handle.decoderJoint.prediction(from: encOut)
        }

        // Extract decoded token / duration / confidence arrays when present in model outputs.
        var written = 0
        if let tokenFeature = decOut.featureValue(for: "tokens")?.multiArrayValue {
            let count = tokenFeature.count
            if count > outCapacity {
                writeErrorMessage(
                    "decoded token count exceeds caller output buffer capacity",
                    buffer: errBuf,
                    capacity: errBufLen
                )
                return kStatusBufferTooSmall
            }
            let durArray = decOut.featureValue(for: "durations")?.multiArrayValue
            let confArray = decOut.featureValue(for: "confidences")?.multiArrayValue
            for idx in 0..<count {
                outTokens[idx] = tokenFeature[idx].int32Value
                if let durArray, idx < durArray.count {
                    outDurations[idx] = durArray[idx].int32Value
                } else {
                    outDurations[idx] = 1
                }
                if let confArray, idx < confArray.count {
                    outConfidences[idx] = confArray[idx].floatValue
                } else {
                    outConfidences[idx] = 1.0
                }
            }
            written = count
        }

        outLen.pointee = written
        return kStatusOk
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
