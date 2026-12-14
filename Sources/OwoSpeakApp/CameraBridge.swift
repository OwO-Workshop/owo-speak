import AppKit
@preconcurrency import AVFoundation
@preconcurrency import CoreMedia
@preconcurrency import CoreMediaIO
import CoreVideo
import Foundation
import OwoSpeakCore
import SpeakSkin
@preconcurrency import SystemExtensions

// MARK: - Live Physical Camera Capture Backend (AVCaptureSession)

private final class LiveAVCaptureBackend: NSObject, CameraCaptureBackend, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let sessionQueue = DispatchQueue(label: "dev.owo-workshop.owo-speak.camera-capture")
    private var session: AVCaptureSession?
    private var onFrame: (@Sendable (CVPixelBuffer, UInt64) -> Void)?

    func startCapture(
        excludingDeviceUID: String,
        onFrame: @escaping @Sendable (CVPixelBuffer, UInt64) -> Void
    ) throws {
        guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized else {
            throw CameraBridgeError.cameraPermissionDenied
        }

        try sessionQueue.sync {
            if session?.isRunning == true {
                self.onFrame = onFrame
                return
            }

            let discovery = AVCaptureDevice.DiscoverySession(
                deviceTypes: [.builtInWideAngleCamera, .external, .continuityCamera],
                mediaType: .video,
                position: .unspecified
            )
            let descriptors = discovery.devices.map {
                CameraCaptureDeviceDescriptor(uniqueID: $0.uniqueID, localizedName: $0.localizedName)
            }
            guard let chosen = CameraBridgeController.selectPhysicalCaptureDevice(
                from: descriptors,
                excludingDeviceUID: excludingDeviceUID
            ),
                  let device = discovery.devices.first(where: { $0.uniqueID == chosen.uniqueID })
            else {
                throw CameraBridgeError.noPhysicalCameraAvailable
            }

            let captureSession = AVCaptureSession()
            captureSession.beginConfiguration()
            if captureSession.canSetSessionPreset(.hd1280x720) {
                captureSession.sessionPreset = .hd1280x720
            }

            let input: AVCaptureDeviceInput
            do {
                input = try AVCaptureDeviceInput(device: device)
            } catch {
                captureSession.commitConfiguration()
                throw CameraBridgeError.captureSetupFailed("device input failed: \(error)")
            }
            guard captureSession.canAddInput(input) else {
                captureSession.commitConfiguration()
                throw CameraBridgeError.captureSetupFailed("unable to add physical camera input")
            }
            captureSession.addInput(input)

            let output = AVCaptureVideoDataOutput()
            output.alwaysDiscardsLateVideoFrames = true
            output.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA),
            ]
            output.setSampleBufferDelegate(self, queue: sessionQueue)
            guard captureSession.canAddOutput(output) else {
                captureSession.commitConfiguration()
                throw CameraBridgeError.captureSetupFailed("unable to add video data output")
            }
            captureSession.addOutput(output)
            captureSession.commitConfiguration()

            self.onFrame = onFrame
            self.session = captureSession
            captureSession.startRunning()
        }
    }

    func stopCapture() {
        sessionQueue.sync {
            onFrame = nil
            if let existing = session {
                if existing.isRunning {
                    existing.stopRunning()
                }
                session = nil
            }
        }
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        _ = (output, connection)
        guard let handler = onFrame,
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer)
        else {
            return
        }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let ptsNs: UInt64
        if pts.isValid, pts.seconds.isFinite, pts.seconds >= 0 {
            ptsNs = UInt64(pts.seconds * 1_000_000_000.0)
        } else {
            ptsNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        }
        handler(pixelBuffer, ptsNs)
    }
}

// MARK: - Live CoreMediaIO HAL Sink & Property Backend

private func cmioSinkQueueAlteredNoOp(_ streamID: CMIOStreamID, _ token: UnsafeMutableRawPointer?, _ refCon: UnsafeMutableRawPointer?) {
    _ = (streamID, token, refCon)
}

private final class LiveCMIOSinkBackend: CameraCMIOSinkBackend, @unchecked Sendable {
    private let queue = DispatchQueue(label: "dev.owo-workshop.owo-speak.cmio-sink")
    private let onSubscriberCountChanged: @Sendable (Int) -> Void
    private let onDevicePresenceChanged: @Sendable (Bool) -> Void

    private var deviceID: CMIOObjectID = CMIOObjectID(kCMIOObjectUnknown)
    private var sinkStreamID: CMIOStreamID = CMIOStreamID(kCMIOObjectUnknown)
    private var sinkQueue: CMSimpleQueue?
    private var sinkRunning = false
    private var deviceListenerBlock: CMIOObjectPropertyListenerBlock?
    private var subscriberListenerBlock: CMIOObjectPropertyListenerBlock?

    init(
        onSubscriberCountChanged: @escaping @Sendable (Int) -> Void,
        onDevicePresenceChanged: @escaping @Sendable (Bool) -> Void
    ) {
        self.onSubscriberCountChanged = onSubscriberCountChanged
        self.onDevicePresenceChanged = onDevicePresenceChanged
    }

    func startObserving() {
        queue.async { [weak self] in
            self?.installSystemDeviceListener()
            self?.refreshVirtualDeviceLocked()
        }
    }

    func stopObserving() {
        queue.sync {
            stopSinkLocked()
            removeSubscriberListenerLocked()
            if let block = deviceListenerBlock {
                var addr = CMIOObjectPropertyAddress(
                    mSelector: CMIOObjectPropertySelector(kCMIOHardwarePropertyDevices),
                    mScope: CMIOObjectPropertyScope(kCMIOObjectPropertyScopeGlobal),
                    mElement: CMIOObjectPropertyElement(kCMIOObjectPropertyElementMain)
                )
                CMIOObjectRemovePropertyListenerBlock(CMIOObjectID(kCMIOObjectSystemObject), &addr, queue, block)
                deviceListenerBlock = nil
            }
            deviceID = CMIOObjectID(kCMIOObjectUnknown)
        }
    }

    var isVirtualDevicePresent: Bool {
        queue.sync { deviceID != CMIOObjectID(kCMIOObjectUnknown) }
    }

    func startSinkStream() throws {
        try queue.sync {
            if deviceID == CMIOObjectID(kCMIOObjectUnknown) {
                refreshVirtualDeviceLocked()
            }
            guard deviceID != CMIOObjectID(kCMIOObjectUnknown) else {
                throw CameraBridgeError.virtualDeviceUnavailable
            }
            guard !sinkRunning else { return }

            guard let streamID = findSinkStreamID(for: deviceID) else {
                throw CameraBridgeError.virtualDeviceUnavailable
            }
            var bufferQueue: Unmanaged<CMSimpleQueue>?
            let qStatus = CMIOStreamCopyBufferQueue(streamID, cmioSinkQueueAlteredNoOp, nil, &bufferQueue)
            guard qStatus == noErr, let unwrappedQueue = bufferQueue?.takeRetainedValue() else {
                throw CameraBridgeError.cmioOperationFailed("CMIOStreamCopyBufferQueue", qStatus)
            }
            let startStatus = CMIODeviceStartStream(deviceID, streamID)
            guard startStatus == noErr else {
                throw CameraBridgeError.cmioOperationFailed("CMIODeviceStartStream", startStatus)
            }
            sinkStreamID = streamID
            sinkQueue = unwrappedQueue
            sinkRunning = true
        }
    }

    func stopSinkStream() {
        queue.sync {
            stopSinkLocked()
        }
    }

    func enqueue(pixelBuffer: CVPixelBuffer, presentationTimeNs: UInt64) throws {
        try queue.sync {
            guard sinkRunning, let q = sinkQueue else { return }
            let cap = CMSimpleQueueGetCapacity(q)
            guard cap > 0, CMSimpleQueueGetCount(q) < cap else { return }

            var formatDesc: CMVideoFormatDescription?
            let fmtStatus = CMVideoFormatDescriptionCreateForImageBuffer(
                allocator: kCFAllocatorDefault,
                imageBuffer: pixelBuffer,
                formatDescriptionOut: &formatDesc
            )
            guard fmtStatus == noErr, let format = formatDesc else {
                throw CameraBridgeError.cmioOperationFailed("CMVideoFormatDescriptionCreateForImageBuffer", fmtStatus)
            }

            let clampedPts = CMTimeValue(min(presentationTimeNs, UInt64(Int64.max)))
            var timing = CMSampleTimingInfo(
                duration: CMTime(value: 1, timescale: 30),
                presentationTimeStamp: CMTime(value: clampedPts, timescale: 1_000_000_000),
                decodeTimeStamp: .invalid
            )
            var sampleBuffer: CMSampleBuffer?
            let sbStatus = CMSampleBufferCreateForImageBuffer(
                allocator: kCFAllocatorDefault,
                imageBuffer: pixelBuffer,
                dataReady: true,
                makeDataReadyCallback: nil,
                refcon: nil,
                formatDescription: format,
                sampleTiming: &timing,
                sampleBufferOut: &sampleBuffer
            )
            guard sbStatus == noErr, let sb = sampleBuffer else {
                throw CameraBridgeError.cmioOperationFailed("CMSampleBufferCreateForImageBuffer", sbStatus)
            }

            let retained = Unmanaged.passRetained(sb)
            let enqStatus = CMSimpleQueueEnqueue(q, element: retained.toOpaque())
            if enqStatus != noErr {
                retained.release()
                if enqStatus != kCMSimpleQueueError_QueueIsFull {
                    throw CameraBridgeError.cmioOperationFailed("CMSimpleQueueEnqueue", enqStatus)
                }
            }
        }
    }

    func pushOverlayStateJSON(_ json: String) throws {
        try queue.sync {
            guard deviceID != CMIOObjectID(kCMIOObjectUnknown) else { return }
            var addr = CMIOObjectPropertyAddress(
                mSelector: CameraBridgeConstants.overlayStateFourCC,
                mScope: CMIOObjectPropertyScope(kCMIOObjectPropertyScopeGlobal),
                mElement: CMIOObjectPropertyElement(kCMIOObjectPropertyElementMain)
            )
            guard CMIOObjectHasProperty(deviceID, &addr) else { return }
            var cfString: CFString = json as CFString
            let status = withUnsafePointer(to: &cfString) { ptr in
                CMIOObjectSetPropertyData(
                    deviceID,
                    &addr,
                    0,
                    nil,
                    UInt32(MemoryLayout<CFString>.size),
                    ptr
                )
            }
            if status != noErr {
                throw CameraBridgeError.cmioOperationFailed("CMIOObjectSetPropertyData('owos')", status)
            }
        }
    }

    // MARK: - Private CMIO HAL Helpers

    private func stopSinkLocked() {
        if sinkRunning,
           deviceID != CMIOObjectID(kCMIOObjectUnknown),
           sinkStreamID != CMIOStreamID(kCMIOObjectUnknown) {
            CMIODeviceStopStream(deviceID, sinkStreamID)
            var ignoredQueue: Unmanaged<CMSimpleQueue>?
            CMIOStreamCopyBufferQueue(sinkStreamID, nil, nil, &ignoredQueue)
        }
        sinkRunning = false
        sinkStreamID = CMIOStreamID(kCMIOObjectUnknown)
        sinkQueue = nil
    }

    private func installSystemDeviceListener() {
        guard deviceListenerBlock == nil else { return }
        var addr = CMIOObjectPropertyAddress(
            mSelector: CMIOObjectPropertySelector(kCMIOHardwarePropertyDevices),
            mScope: CMIOObjectPropertyScope(kCMIOObjectPropertyScopeGlobal),
            mElement: CMIOObjectPropertyElement(kCMIOObjectPropertyElementMain)
        )
        let block: CMIOObjectPropertyListenerBlock = { [weak self] _, _ in
            self?.refreshVirtualDeviceLocked()
        }
        if CMIOObjectAddPropertyListenerBlock(CMIOObjectID(kCMIOObjectSystemObject), &addr, queue, block) == noErr {
            deviceListenerBlock = block
        }
    }

    private func refreshVirtualDeviceLocked() {
        let found = locateVirtualDeviceID()
        if found == deviceID {
            if found != CMIOObjectID(kCMIOObjectUnknown) {
                onSubscriberCountChanged(readSubscriberCountLocked(deviceID: found))
            }
            return
        }

        stopSinkLocked()
        removeSubscriberListenerLocked()
        deviceID = found
        let isPresent = (found != CMIOObjectID(kCMIOObjectUnknown))
        onDevicePresenceChanged(isPresent)

        if isPresent {
            installSubscriberListenerLocked(deviceID: found)
            onSubscriberCountChanged(readSubscriberCountLocked(deviceID: found))
        } else {
            onSubscriberCountChanged(0)
        }
    }

    private func installSubscriberListenerLocked(deviceID target: CMIOObjectID) {
        var addr = CMIOObjectPropertyAddress(
            mSelector: CameraBridgeConstants.subscriberCountFourCC,
            mScope: CMIOObjectPropertyScope(kCMIOObjectPropertyScopeGlobal),
            mElement: CMIOObjectPropertyElement(kCMIOObjectPropertyElementMain)
        )
        guard CMIOObjectHasProperty(target, &addr) else { return }
        let block: CMIOObjectPropertyListenerBlock = { [weak self] _, _ in
            guard let self, self.deviceID == target else { return }
            self.onSubscriberCountChanged(self.readSubscriberCountLocked(deviceID: target))
        }
        if CMIOObjectAddPropertyListenerBlock(target, &addr, queue, block) == noErr {
            subscriberListenerBlock = block
        }
    }

    private func removeSubscriberListenerLocked() {
        guard let block = subscriberListenerBlock, deviceID != CMIOObjectID(kCMIOObjectUnknown) else {
            subscriberListenerBlock = nil
            return
        }
        var addr = CMIOObjectPropertyAddress(
            mSelector: CameraBridgeConstants.subscriberCountFourCC,
            mScope: CMIOObjectPropertyScope(kCMIOObjectPropertyScopeGlobal),
            mElement: CMIOObjectPropertyElement(kCMIOObjectPropertyElementMain)
        )
        CMIOObjectRemovePropertyListenerBlock(deviceID, &addr, queue, block)
        subscriberListenerBlock = nil
    }

    private func readSubscriberCountLocked(deviceID target: CMIOObjectID) -> Int {
        var addr = CMIOObjectPropertyAddress(
            mSelector: CameraBridgeConstants.subscriberCountFourCC,
            mScope: CMIOObjectPropertyScope(kCMIOObjectPropertyScopeGlobal),
            mElement: CMIOObjectPropertyElement(kCMIOObjectPropertyElementMain)
        )
        guard CMIOObjectHasProperty(target, &addr) else { return 0 }
        var dataSize: UInt32 = 0
        guard CMIOObjectGetPropertyDataSize(target, &addr, 0, nil, &dataSize) == noErr else { return 0 }
        if dataSize == UInt32(MemoryLayout<UInt32>.size) {
            var count: UInt32 = 0
            var usedSize: UInt32 = 0
            let status = CMIOObjectGetPropertyData(target, &addr, 0, nil, dataSize, &usedSize, &count)
            return status == noErr ? Int(count) : 0
        }
        guard dataSize == UInt32(MemoryLayout<Unmanaged<CFTypeRef>?>.size) else { return 0 }
        var rawValue: Unmanaged<CFTypeRef>?
        var usedSize: UInt32 = 0
        let status = withUnsafeMutablePointer(to: &rawValue) { ptr in
            CMIOObjectGetPropertyData(target, &addr, 0, nil, dataSize, &usedSize, ptr)
        }
        guard status == noErr, let cfValue = rawValue?.takeRetainedValue() else { return 0 }
        if let num = cfValue as? NSNumber {
            return max(0, num.intValue)
        }
        if let str = cfValue as? String, let parsed = Int(str.trimmingCharacters(in: .whitespacesAndNewlines)) {
            return max(0, parsed)
        }
        return 0
    }

    private func locateVirtualDeviceID() -> CMIOObjectID {
        var addr = CMIOObjectPropertyAddress(
            mSelector: CMIOObjectPropertySelector(kCMIOHardwarePropertyDevices),
            mScope: CMIOObjectPropertyScope(kCMIOObjectPropertyScopeGlobal),
            mElement: CMIOObjectPropertyElement(kCMIOObjectPropertyElementMain)
        )
        var dataSize: UInt32 = 0
        guard CMIOObjectGetPropertyDataSize(CMIOObjectID(kCMIOObjectSystemObject), &addr, 0, nil, &dataSize) == noErr,
              dataSize > 0
        else {
            return CMIOObjectID(kCMIOObjectUnknown)
        }
        let count = Int(dataSize) / MemoryLayout<CMIOObjectID>.size
        var devices = [CMIOObjectID](repeating: CMIOObjectID(kCMIOObjectUnknown), count: count)
        var used: UInt32 = 0
        let status = devices.withUnsafeMutableBytes { rawBuf -> OSStatus in
            guard let base = rawBuf.baseAddress else { return OSStatus(kCMIOHardwareBadPropertySizeError) }
            return CMIOObjectGetPropertyData(CMIOObjectID(kCMIOObjectSystemObject), &addr, 0, nil, dataSize, &used, base)
        }
        guard status == noErr else { return CMIOObjectID(kCMIOObjectUnknown) }

        for dev in devices where dev != CMIOObjectID(kCMIOObjectUnknown) {
            if readDeviceUID(dev) == CameraBridgeConstants.virtualDeviceUID {
                return dev
            }
        }
        return CMIOObjectID(kCMIOObjectUnknown)
    }

    private func readDeviceUID(_ dev: CMIOObjectID) -> String? {
        var addr = CMIOObjectPropertyAddress(
            mSelector: CMIOObjectPropertySelector(kCMIODevicePropertyDeviceUID),
            mScope: CMIOObjectPropertyScope(kCMIOObjectPropertyScopeGlobal),
            mElement: CMIOObjectPropertyElement(kCMIOObjectPropertyElementMain)
        )
        var rawUID: Unmanaged<CFString>?
        var used: UInt32 = 0
        let size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        let status = withUnsafeMutablePointer(to: &rawUID) { ptr in
            CMIOObjectGetPropertyData(dev, &addr, 0, nil, size, &used, ptr)
        }
        guard status == noErr, let cfStr = rawUID?.takeRetainedValue() else { return nil }
        return cfStr as String
    }

    private func findSinkStreamID(for dev: CMIOObjectID) -> CMIOStreamID? {
        var addr = CMIOObjectPropertyAddress(
            mSelector: CMIOObjectPropertySelector(kCMIODevicePropertyStreams),
            mScope: CMIOObjectPropertyScope(kCMIOObjectPropertyScopeGlobal),
            mElement: CMIOObjectPropertyElement(kCMIOObjectPropertyElementMain)
        )
        var dataSize: UInt32 = 0
        guard CMIOObjectGetPropertyDataSize(dev, &addr, 0, nil, &dataSize) == noErr, dataSize > 0 else { return nil }
        let count = Int(dataSize) / MemoryLayout<CMIOStreamID>.size
        var streams = [CMIOStreamID](repeating: CMIOStreamID(kCMIOObjectUnknown), count: count)
        var used: UInt32 = 0
        let status = streams.withUnsafeMutableBytes { rawBuf -> OSStatus in
            guard let base = rawBuf.baseAddress else { return OSStatus(kCMIOHardwareBadPropertySizeError) }
            return CMIOObjectGetPropertyData(dev, &addr, 0, nil, dataSize, &used, base)
        }
        guard status == noErr else { return nil }

        for stream in streams {
            var dirAddr = CMIOObjectPropertyAddress(
                mSelector: CMIOObjectPropertySelector(kCMIOStreamPropertyDirection),
                mScope: CMIOObjectPropertyScope(kCMIOObjectPropertyScopeGlobal),
                mElement: CMIOObjectPropertyElement(kCMIOObjectPropertyElementMain)
            )
            var direction: UInt32 = 1 // 1 = input/source, 0 = output/sink in CMIO HAL
            var dirUsed: UInt32 = 0
            let dirStatus = CMIOObjectGetPropertyData(stream, &dirAddr, 0, nil, UInt32(MemoryLayout<UInt32>.size), &dirUsed, &direction)
            if dirStatus == noErr && direction == 0 {
                return stream
            }
        }
        return nil
    }
}

// MARK: - Host Camera Bridge & OSSystemExtensionManager Coordinator

final class HostCameraBridge: NSObject, OSSystemExtensionRequestDelegate, @unchecked Sendable {
    private let stateLock = NSLock()
    private let extensionQueue = DispatchQueue(label: "dev.owo-workshop.owo-speak.sysx-manager")
    private let activationGuard: CameraExtensionActivationGuard
    private let captureBackend: LiveAVCaptureBackend
    private var sinkBackend: LiveCMIOSinkBackend?
    private var bridgeController: CameraBridgeController?
    private let onWarning: (@Sendable (String) -> Void)?

    private var _isExtensionActive = false
    private var _needsUserApproval = false
    private var _onStatusChanged: (@MainActor @Sendable () -> Void)?

    init(
        skinGuard: SpeakSkinGuard,
        activationGuard: CameraExtensionActivationGuard = CameraExtensionActivationGuard(),
        onWarning: (@Sendable (String) -> Void)? = nil
    ) {
        self.activationGuard = activationGuard
        self.captureBackend = LiveAVCaptureBackend()
        self.onWarning = onWarning
        super.init()

        let compositor = CameraOverlayCompositor(skinGuard: skinGuard)
        let sink = LiveCMIOSinkBackend(
            onSubscriberCountChanged: { [weak self] count in
                self?.bridgeController?.updateSubscriberCount(count)
            },
            onDevicePresenceChanged: { [weak self] present in
                self?.setExtensionRuntimeFlags(active: present, needsApproval: present ? false : nil)
                if present {
                    self?.bridgeController?.republishOverlayState()
                }
            }
        )
        self.sinkBackend = sink
        self.bridgeController = CameraBridgeController(
            captureBackend: captureBackend,
            sinkBackend: sink,
            compositor: compositor,
            onWarning: onWarning
        )
        sink.startObserving()
    }

    var onStatusChanged: (@MainActor @Sendable () -> Void)? {
        get { stateLock.withLock { _onStatusChanged } }
        set { stateLock.withLock { _onStatusChanged = newValue } }
    }

    func currentExtensionStatus(bundleURL: URL = Bundle.main.bundleURL) -> CameraExtensionStatus {
        let (active, needsApproval) = stateLock.withLock { (_isExtensionActive, _needsUserApproval) }
        return activationGuard.evaluate(
            bundleURL: bundleURL,
            isExtensionActive: active || (sinkBackend?.isVirtualDevicePresent ?? false),
            needsUserApproval: needsApproval
        )
    }

    func updateOverlayState(_ state: CameraOverlayState) {
        bridgeController?.updateOverlayState(state)
    }

    /// Invoked from Studio Settings (`Enable` / `Approve` action button).
    func handleStudioAction(bundleURL: URL = Bundle.main.bundleURL) {
        let status = currentExtensionStatus(bundleURL: bundleURL)
        switch status {
        case .notInstalled:
            requestCameraPermissionIfNeeded()
            requestActivation(bundleURL: bundleURL)
        case .needsApproval:
            openCameraExtensionApprovalSettings()
        case .unsupportedLocation:
            onWarning?("Warning: OwO Speak Camera Extension requires OwO Speak.app to be installed in /Applications/.")
        case .devBuildNoExtension:
            onWarning?("Warning: OwO Speak Camera Extension is not embedded in this dev build.")
        case .active:
            break
        }
    }

    func requestActivation(bundleURL: URL = Bundle.main.bundleURL) {
        let status = currentExtensionStatus(bundleURL: bundleURL)
        guard CameraExtensionActivationGuard.canActivate(status) else {
            onWarning?("Warning: refusing camera extension activation in status '\(status.rawValue)'.")
            return
        }
        let req = OSSystemExtensionRequest.activationRequest(
            forExtensionWithIdentifier: CameraBridgeConstants.extensionBundleIdentifier,
            queue: extensionQueue
        )
        req.delegate = self
        OSSystemExtensionManager.shared.submitRequest(req)
    }

    func requestDeactivation() {
        let req = OSSystemExtensionRequest.deactivationRequest(
            forExtensionWithIdentifier: CameraBridgeConstants.extensionBundleIdentifier,
            queue: extensionQueue
        )
        req.delegate = self
        OSSystemExtensionManager.shared.submitRequest(req)
    }

    func stop() {
        bridgeController?.shutdown()
        sinkBackend?.stopObserving()
    }

    // MARK: - OSSystemExtensionRequestDelegate

    func request(
        _ request: OSSystemExtensionRequest,
        actionForReplacingExtension existing: OSSystemExtensionProperties,
        withExtension ext: OSSystemExtensionProperties
    ) -> OSSystemExtensionRequest.ReplacementAction {
        _ = (request, existing, ext)
        return .replace
    }

    func requestNeedsUserApproval(_ request: OSSystemExtensionRequest) {
        _ = request
        setExtensionRuntimeFlags(active: false, needsApproval: true)
        onWarning?("owo-speak camera extension awaiting user approval in System Settings -> Login Items & Extensions.")
    }

    func request(_ request: OSSystemExtensionRequest, didFinishWithResult result: OSSystemExtensionRequest.Result) {
        _ = request
        switch result {
        case .completed:
            setExtensionRuntimeFlags(active: true, needsApproval: false)
        case .willCompleteAfterReboot:
            setExtensionRuntimeFlags(active: false, needsApproval: false)
            onWarning?("owo-speak camera extension update will complete after reboot.")
        @unknown default:
            setExtensionRuntimeFlags(active: false, needsApproval: false)
        }
    }

    func request(_ request: OSSystemExtensionRequest, didFailWithError error: any Error) {
        _ = request
        setExtensionRuntimeFlags(active: false, needsApproval: false)
        onWarning?("Warning: owo-speak camera extension request failed: \(error)")
    }

    // MARK: - Helpers

    private func setExtensionRuntimeFlags(active: Bool, needsApproval: Bool?) {
        let callback: (@MainActor @Sendable () -> Void)? = stateLock.withLock {
            _isExtensionActive = active
            if let needsApproval {
                _needsUserApproval = needsApproval
            }
            return _onStatusChanged
        }
        if let callback {
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    callback()
                }
            }
        }
    }

    private func requestCameraPermissionIfNeeded() {
        guard AVCaptureDevice.authorizationStatus(for: .video) == .notDetermined else { return }
        AVCaptureDevice.requestAccess(for: .video) { [weak self] _ in
            guard let callback = self?.onStatusChanged else { return }
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    callback()
                }
            }
        }
    }

    private func openCameraExtensionApprovalSettings() {
        DispatchQueue.main.async {
            if let url = URL(string: "x-apple.systempreferences:com.apple.LoginItems-Settings.extension") {
                NSWorkspace.shared.open(url)
            }
        }
    }
}
