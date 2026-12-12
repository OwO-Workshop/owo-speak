import Foundation
import OwoSpeakCore
import OwoSpeakXPC

// Entry point for the isolated `owo-core.xpc` CoreML/ANE transcription worker.
do {
    let engine = try CoreMLANEASREngine(computeMode: .cpuAndNeuralEngine)
    let worker = SpeakXPCWorker(engine: engine)
    let delegate = SpeakXPCServiceDelegate(worker: worker)
    let listener = NSXPCListener.service()
    listener.delegate = delegate
    // Keep `delegate` strongly retained because `NSXPCListener.delegate` is weak.
    withExtendedLifetime(delegate) {
        listener.resume()
    }
} catch {
    FileHandle.standardError.write(Data("owo-core-xpc startup failed: \(error)\n".utf8))
    exit(1)
}
