import Testing
@testable import OwOCameraCore

@Suite("CameraSelectorTests")
struct CameraSelectorTests {
    private let selfByName = CameraDescriptor(
        uniqueID: "virtual-uuid-1",
        localizedName: "OwO Speak Camera",
        modelID: "OwO Virtual",
        isSuspended: false,
        isConnected: true
    )

    private let selfByBundle = CameraDescriptor(
        uniqueID: "dev.constdecimalserrno.owo-speak.camera-extension:device0",
        localizedName: "Virtual Cam",
        modelID: "Generic",
        isSuspended: false,
        isConnected: true
    )

    private let faceTime = CameraDescriptor(
        uniqueID: "facetime-hd",
        localizedName: "FaceTime HD Camera",
        modelID: "Apple-FaceTime",
        isSuspended: false,
        isConnected: true
    )

    private let usbWebcam = CameraDescriptor(
        uniqueID: "usb-4k-cam",
        localizedName: "USB 4K Webcam",
        modelID: "USB-4K",
        isSuspended: false,
        isConnected: true
    )

    private let suspendedCam = CameraDescriptor(
        uniqueID: "suspended-cam",
        localizedName: "Suspended Webcam",
        modelID: "USB-Old",
        isSuspended: true,
        isConnected: true
    )

    @Test("Excludes OwO Speak virtual camera by name, bundle ID, and device UUID")
    func excludesSelfCamera() {
        let selfByUUID = CameraDescriptor(
            uniqueID: CameraConstants.virtualDeviceUUIDString,
            localizedName: "Renamed Virtual Cam",
            modelID: "Generic",
            isSuspended: false,
            isConnected: true
        )
        #expect(CameraSelector.isSelfCamera(selfByName) == true)
        #expect(CameraSelector.isSelfCamera(selfByBundle) == true)
        #expect(CameraSelector.isSelfCamera(selfByUUID) == true)
        #expect(CameraSelector.isSelfCamera(faceTime) == false)

        let selected = CameraSelector.selectUpstream(
            from: [selfByName, selfByBundle, selfByUUID, faceTime],
            preferredUniqueID: nil
        )
        #expect(selected == faceTime)
    }

    @Test("Honors preferred physical camera ID but refuses self camera override")
    func honorsPreferredPhysicalCamera() {
        let preferred = CameraSelector.selectUpstream(
            from: [selfByName, faceTime, usbWebcam],
            preferredUniqueID: "usb-4k-cam"
        )
        #expect(preferred == usbWebcam)

        let selfOverride = CameraSelector.selectUpstream(
            from: [selfByName, faceTime, usbWebcam],
            preferredUniqueID: selfByName.uniqueID
        )
        #expect(selfOverride == faceTime)
    }

    @Test("Skips suspended/disconnected devices and returns nil when none available")
    func skipsUnavailableDevices() {
        let disconnected = CameraDescriptor(
            uniqueID: "offline-cam",
            localizedName: "Offline Cam",
            modelID: "Offline",
            isSuspended: false,
            isConnected: false
        )
        let noneAvailable = CameraSelector.selectUpstream(
            from: [selfByName, suspendedCam, disconnected],
            preferredUniqueID: nil
        )
        #expect(noneAvailable == nil)
    }
}
