import Foundation

/// Lightweight description of a discovered video capture device.
public struct CameraDescriptor: Sendable, Equatable {
    public let uniqueID: String
    public let localizedName: String
    public let modelID: String
    public let isSuspended: Bool
    public let isConnected: Bool

    public init(
        uniqueID: String,
        localizedName: String,
        modelID: String,
        isSuspended: Bool,
        isConnected: Bool
    ) {
        self.uniqueID = uniqueID
        self.localizedName = localizedName
        self.modelID = modelID
        self.isSuspended = isSuspended
        self.isConnected = isConnected
    }
}

/// Selects an upstream physical webcam while explicitly excluding OwO Speak Camera to prevent feedback loops.
public enum CameraSelector {
    public static func isSelfCamera(_ device: CameraDescriptor) -> Bool {
        let virtualName = CameraConstants.virtualCameraName
        let bundleID = CameraConstants.extensionBundleIdentifier
        let virtualUUID = CameraConstants.virtualDeviceUUIDString
        if device.localizedName.localizedCaseInsensitiveContains(virtualName) {
            return true
        }
        if device.uniqueID.localizedCaseInsensitiveContains(bundleID)
            || device.uniqueID.localizedCaseInsensitiveContains(virtualUUID)
        {
            return true
        }
        if device.modelID.localizedCaseInsensitiveContains(bundleID)
            || device.modelID.localizedCaseInsensitiveContains(virtualName)
        {
            return true
        }
        return false
    }

    public static func selectUpstream(
        from devices: [CameraDescriptor],
        preferredUniqueID: String?
    ) -> CameraDescriptor? {
        let eligible = devices.filter { device in
            !isSelfCamera(device) && device.isConnected && !device.isSuspended
        }
        if let preferredUniqueID, !preferredUniqueID.isEmpty,
           let preferred = eligible.first(where: { $0.uniqueID == preferredUniqueID })
        {
            return preferred
        }
        return eligible.first
    }
}
