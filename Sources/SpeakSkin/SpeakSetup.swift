import ApplicationServices
@preconcurrency import AVFoundation
import Foundation
import OwoCtlSwift
@preconcurrency import Speech

public enum SpeakSetupTarget: String, Sendable, CaseIterable {
    case microphone, speech, accessibility, camera
    case cameraExtension = "camera_extension"
}

public enum SpeakPermission: String, Sendable {
    case notDetermined = "not_determined"
    case denied, restricted, granted

    public var actionTitle: String? {
        switch self {
        case .notDetermined: return "Allow"
        case .denied: return "Settings"
        case .granted, .restricted: return nil
        }
    }

    var label: String {
        switch self {
        case .notDetermined: return "Not requested"
        case .denied: return "Off"
        case .restricted: return "Restricted"
        case .granted: return "Allowed"
        }
    }
}

public struct SpeakPermissionsSnapshot: Sendable, Hashable {
    public let microphone, speech, accessibility, camera: SpeakPermission
    public var micGranted: Bool { microphone == .granted }
    public var speechGranted: Bool { speech == .granted }
    public var accessibilityTrusted: Bool { accessibility == .granted }
    public var cameraGranted: Bool { camera == .granted }

    public init(microphone: SpeakPermission, speech: SpeakPermission, accessibility: SpeakPermission, camera: SpeakPermission) {
        self.microphone = microphone
        self.speech = speech
        self.accessibility = accessibility
        self.camera = camera
    }

    public init(micGranted: Bool, speechGranted: Bool, accessibilityTrusted: Bool, cameraGranted: Bool = false) {
        self.init(microphone: micGranted ? .granted : .denied, speech: speechGranted ? .granted : .denied,
                  accessibility: accessibilityTrusted ? .granted : .denied, camera: cameraGranted ? .granted : .denied)
    }

    public static func current() -> Self {
        func media(_ type: AVMediaType) -> SpeakPermission {
            switch AVCaptureDevice.authorizationStatus(for: type) {
            case .authorized: return .granted
            case .notDetermined: return .notDetermined
            case .denied: return .denied
            case .restricted: return .restricted
            @unknown default: return .restricted
            }
        }
        let speech: SpeakPermission
        switch SFSpeechRecognizer.authorizationStatus() {
        case .authorized: speech = .granted
        case .notDetermined: speech = .notDetermined
        case .denied: speech = .denied
        case .restricted: speech = .restricted
        @unknown default: speech = .restricted
        }
        return Self(microphone: media(.audio), speech: speech,
                    accessibility: AXIsProcessTrusted() ? .granted : .denied, camera: media(.video))
    }
}

public struct SpeakSetupStatus: Sendable {
    public let permissions: SpeakPermissionsSnapshot
    public let extensionStatus: CameraExtensionStatus
    public let devicePresent, capturing: Bool
    public let subscribers: Int

    public init(permissions: SpeakPermissionsSnapshot, extensionStatus: CameraExtensionStatus,
                devicePresent: Bool = false, capturing: Bool = false, subscribers: Int = 0) {
        self.permissions = permissions
        self.extensionStatus = extensionStatus
        self.devicePresent = devicePresent
        self.capturing = capturing
        self.subscribers = subscribers
    }

    public var cameraReady: Bool { extensionStatus == .active && devicePresent && permissions.cameraGranted }

    func canRequest(_ target: SpeakSetupTarget) -> Bool {
        switch target {
        case .cameraExtension:
            return permissions.cameraGranted && CameraExtensionActivationGuard.canActivate(extensionStatus)
        case .camera: return permissions.camera.actionTitle != nil
        case .speech: return permissions.speech.actionTitle != nil
        case .microphone: return permissions.microphone.actionTitle != nil
        case .accessibility: return permissions.accessibility.actionTitle != nil
        }
    }

    var payload: [String: JSONValue] {
        [
            "extension_status": .string(extensionStatus.rawValue),
            "device_present": .bool(devicePresent),
            "camera_ready": .bool(cameraReady),
            "capturing": .bool(capturing),
            "subscribers": .int(Int64(subscribers)),
            "permissions": .object([
                "camera": .string(permissions.camera.rawValue),
                "microphone": .string(permissions.microphone.rawValue),
                "speech": .string(permissions.speech.rawValue),
                "accessibility": .string(permissions.accessibility.rawValue),
            ]),
            "available_requests": .array(SpeakSetupTarget.allCases.filter(canRequest).map { .string($0.rawValue) }),
        ]
    }
}

/// Only the window owner installs a coordinator. Readiness reads never prompt the user.
public final class SpeakSetupCoordinator: @unchecked Sendable {
    public typealias Perform = @Sendable (SpeakSetupTarget, @escaping @Sendable () -> Void) -> Void
    private let lock = NSLock()
    private var pending: SpeakSetupTarget?
    let status: @Sendable () -> SpeakSetupStatus
    private let perform: Perform

    public init(status: @escaping @Sendable () -> SpeakSetupStatus, perform: @escaping Perform) {
        self.status = status
        self.perform = perform
    }

    var payload: [String: JSONValue] {
        var result = status().payload
        if let pending = lock.withLock({ pending }) {
            result["pending"] = .string(pending.rawValue)
            result["available_requests"] = .array([])
        }
        return result
    }

    func request(_ target: SpeakSetupTarget) throws {
        try lock.withLock {
            guard pending == nil, status().canRequest(target) else {
                throw OwoCtlError.invalidParams("Setup action unavailable. Check speak.camera_status for available requests.")
            }
            pending = target
        }
        perform(target) { [weak self] in
            guard let self else { return }
            self.lock.withLock { self.pending = nil }
        }
    }
}
