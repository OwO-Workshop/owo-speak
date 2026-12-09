import CoreMediaIO
import Foundation

let providerSource = OwOCameraProviderSource(clientQueue: nil)
CMIOExtensionProvider.startService(provider: providerSource.provider)
CFRunLoopRun()
