import Foundation
import OwoSpeakCore
import OwoSpeakXPC

// Entry point for the isolated `owo-core.xpc` CoreML/ANE transcription worker.
do {
    let runtimeConfig = (try? SpeakRuntimeConfig.loadLKG()) ?? .defaultConfig
    let resolvedModel = CoreMLANEASREngine.resolveInstalledModelURL()
    let engine = try CoreMLANEASREngine(
        computeMode: runtimeConfig.computeMode,
        modelURL: resolvedModel.url,
        searchedModelPaths: resolvedModel.searchedPaths
    )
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
