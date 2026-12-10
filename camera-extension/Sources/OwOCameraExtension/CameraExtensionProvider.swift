import AVFoundation
import CoreAudio
import CoreMedia
import CoreMediaIO
import CoreVideo
import Foundation
import os
import OwOCameraCore

private let defaultFrameWidth = 1280
private let defaultFrameHeight = 720
private let defaultFrameRate: Int32 = 30
private let logger = Logger(subsystem: CameraConstants.extensionBundleIdentifier, category: "camera")

/// CMIOExtension stream source advertising a 1280x720 30fps BGRA virtual camera feed.
final class OwOCameraStreamSource: NSObject, CMIOExtensionStreamSource, @unchecked Sendable {
    private(set) var stream: CMIOExtensionStream!
    private weak var deviceSource: OwOCameraDeviceSource?
    private let streamFormat: CMIOExtensionStreamFormat
    private let activeFormatIndexLock = OSAllocatedUnfairLock(initialState: 0)

    init(
        localizedName: String,
        streamID: UUID,
        streamFormat: CMIOExtensionStreamFormat,
        deviceSource: OwOCameraDeviceSource
    ) {
        self.streamFormat = streamFormat
        self.deviceSource = deviceSource
        super.init()
        self.stream = CMIOExtensionStream(
            localizedName: localizedName,
            streamID: streamID,
            direction: .source,
            clockType: .hostTime,
            source: self
        )
    }

    var formats: [CMIOExtensionStreamFormat] {
        [streamFormat]
    }

    var availableProperties: Set<CMIOExtensionProperty> {
        [.streamActiveFormatIndex, .streamFrameDuration]
    }

    func streamProperties(forProperties properties: Set<CMIOExtensionProperty>) throws -> CMIOExtensionStreamProperties {
        let props = CMIOExtensionStreamProperties(dictionary: [:])
        if properties.contains(.streamActiveFormatIndex) {
            props.activeFormatIndex = activeFormatIndexLock.withLock { $0 }
        }
        if properties.contains(.streamFrameDuration) {
            props.frameDuration = CMTime(value: 1, timescale: defaultFrameRate)
        }
        return props
    }

    func setStreamProperties(_ streamProperties: CMIOExtensionStreamProperties) throws {
        if let index = streamProperties.activeFormatIndex, formats.indices.contains(index) {
            activeFormatIndexLock.withLock { $0 = index }
        }
    }

    func authorizedToStartStream(for client: CMIOExtensionClient) -> Bool {
        true
    }

    func startStream() throws {
        deviceSource?.startStreaming()
    }

    func stopStream() throws {
        deviceSource?.stopStreaming()
    }
}

/// CMIOExtension device source managing physical webcam capture, disclosure state IPC, and Metal compositing.
final class OwOCameraDeviceSource: NSObject, CMIOExtensionDeviceSource, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private(set) var device: CMIOExtensionDevice!
    private var streamSource: OwOCameraStreamSource?

    private let workQueue = DispatchQueue(label: "dev.constdecimalserrno.owo-speak.camera.work")
    private let stateFileURLs: [URL]
    private let compositor: MetalOverlayCompositor?
    private var stateObserver: DarwinStateObserver?
    private var deviceObservers: [NSObjectProtocol] = []

    private var cachedPayload: CameraStatePayload?
    private var captureSession: AVCaptureSession?
    private var activeUpstreamID: String?
    private var pixelBufferPool: CVPixelBufferPool?
    private var fallbackTimer: DispatchSourceTimer?
    private var streamingClientCount: Int = 0
    private var lastUpstreamFrameHostTime: UInt64 = 0

    init(localizedName: String) {
        self.stateFileURLs = CameraStateEvaluator.defaultStateFileURLs()
        do {
            self.compositor = try MetalOverlayCompositor()
        } catch {
            logger.error("Failed to initialize MetalOverlayCompositor: \(String(describing: error), privacy: .public)")
            self.compositor = nil
        }
        super.init()

        let deviceID = UUID(uuidString: CameraConstants.virtualDeviceUUIDString) ?? UUID()
        self.device = CMIOExtensionDevice(
            localizedName: localizedName,
            deviceID: deviceID,
            legacyDeviceID: CameraConstants.extensionBundleIdentifier,
            source: self
        )

        var desc: CMVideoFormatDescription?
        let status = CMVideoFormatDescriptionCreate(
            allocator: kCFAllocatorDefault,
            codecType: kCVPixelFormatType_32BGRA,
            width: Int32(defaultFrameWidth),
            height: Int32(defaultFrameHeight),
            extensions: nil,
            formatDescriptionOut: &desc
        )
        if status == noErr, let formatDescription = desc {
            let streamFormat = CMIOExtensionStreamFormat(
                formatDescription: formatDescription,
                maxFrameDuration: CMTime(value: 1, timescale: defaultFrameRate),
                minFrameDuration: CMTime(value: 1, timescale: 60),
                validFrameDurations: nil
            )
            let streamID = UUID(uuidString: CameraConstants.virtualStreamUUIDString) ?? UUID()
            let source = OwOCameraStreamSource(
                localizedName: "\(localizedName) Stream",
                streamID: streamID,
                streamFormat: streamFormat,
                deviceSource: self
            )
            self.streamSource = source
            do {
                try self.device.addStream(source.stream)
            } catch {
                logger.error("Failed to register CMIOExtension stream: \(String(describing: error), privacy: .public)")
            }
        }

        self.pixelBufferPool = Self.makePixelBufferPool(width: defaultFrameWidth, height: defaultFrameHeight)
        workQueue.async { [weak self] in
            self?.refreshDisclosureStateOnWorkQueue()
        }
        self.stateObserver = DarwinStateObserver { [weak self] in
            self?.workQueue.async { [weak self] in
                self?.refreshDisclosureStateOnWorkQueue()
            }
        }

        let center = NotificationCenter.default
        for name in [AVCaptureDevice.wasConnectedNotification, AVCaptureDevice.wasDisconnectedNotification] {
            let token = center.addObserver(forName: name, object: nil, queue: nil) { [weak self] _ in
                self?.workQueue.async { [weak self] in
                    guard let self, self.streamingClientCount > 0 else { return }
                    self.startUpstreamCaptureIfAvailable()
                }
            }
            deviceObservers.append(token)
        }
    }

    deinit {
        for token in deviceObservers {
            NotificationCenter.default.removeObserver(token)
        }
    }

    var availableProperties: Set<CMIOExtensionProperty> {
        [.deviceTransportType, .deviceModel]
    }

    func deviceProperties(forProperties properties: Set<CMIOExtensionProperty>) throws -> CMIOExtensionDeviceProperties {
        let props = CMIOExtensionDeviceProperties(dictionary: [:])
        if properties.contains(.deviceTransportType) {
            props.transportType = Int(kAudioDeviceTransportTypeVirtual)
        }
        if properties.contains(.deviceModel) {
            props.model = CameraConstants.virtualCameraName
        }
        return props
    }

    func setDeviceProperties(_ deviceProperties: CMIOExtensionDeviceProperties) throws {}

    func startStreaming() {
        workQueue.async { [weak self] in
            guard let self else { return }
            self.streamingClientCount += 1
            if self.streamingClientCount == 1 {
                self.refreshDisclosureStateOnWorkQueue()
                self.startUpstreamCaptureIfAvailable()
                self.startFallbackTimer()
            }
        }
    }

    func stopStreaming() {
        workQueue.async { [weak self] in
            guard let self else { return }
            self.streamingClientCount = max(0, self.streamingClientCount - 1)
            if self.streamingClientCount == 0 {
                self.stopFallbackTimer()
                self.stopUpstreamCapture()
            }
        }
    }

    private func refreshDisclosureStateOnWorkQueue() {
        let previousUpstream = cachedPayload?.upstreamCameraId
        cachedPayload = CameraStateEvaluator.loadPayload(from: stateFileURLs)
        let currentUpstream = cachedPayload?.upstreamCameraId

        if previousUpstream != currentUpstream, streamingClientCount > 0 {
            startUpstreamCaptureIfAvailable()
        }
    }

    private func currentDisclosureStateOnWorkQueue() -> DisclosureState {
        guard let payload = cachedPayload else { return .off }
        let nowUnixMs = Int64(Date().timeIntervalSince1970 * 1000)
        return CameraStateEvaluator.evaluate(payload: payload, nowUnixMs: nowUnixMs)
    }

    private func discoverPhysicalCameras() -> [AVCaptureDevice] {
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera, .external],
            mediaType: .video,
            position: .unspecified
        )
        return discovery.devices
    }

    private func startUpstreamCaptureIfAvailable() {
        let devices = discoverPhysicalCameras()
        let descriptors = devices.map { device in
            CameraDescriptor(
                uniqueID: device.uniqueID,
                localizedName: device.localizedName,
                modelID: device.modelID,
                isSuspended: device.isSuspended,
                isConnected: device.isConnected
            )
        }
        let preferred = cachedPayload?.upstreamCameraId
        guard let chosen = CameraSelector.selectUpstream(from: descriptors, preferredUniqueID: preferred),
              let avDevice = devices.first(where: { $0.uniqueID == chosen.uniqueID })
        else {
            stopUpstreamCapture()
            return
        }

        if activeUpstreamID == chosen.uniqueID, captureSession?.isRunning == true {
            return
        }

        stopUpstreamCapture()

        let session = AVCaptureSession()
        session.beginConfiguration()
        session.sessionPreset = .hd1280x720

        guard let input = try? AVCaptureDeviceInput(device: avDevice),
              session.canAddInput(input)
        else {
            session.commitConfiguration()
            return
        }
        session.addInput(input)

        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: workQueue)
        guard session.canAddOutput(output) else {
            session.commitConfiguration()
            return
        }
        session.addOutput(output)
        session.commitConfiguration()

        captureSession = session
        activeUpstreamID = chosen.uniqueID
        session.startRunning()
    }

    private func stopUpstreamCapture() {
        captureSession?.stopRunning()
        captureSession = nil
        activeUpstreamID = nil
    }

    private func startFallbackTimer() {
        stopFallbackTimer()
        let timer = DispatchSource.makeTimerSource(queue: workQueue)
        timer.schedule(deadline: .now() + .milliseconds(500), repeating: .milliseconds(33))
        timer.setEventHandler { [weak self] in
            guard let self, self.streamingClientCount > 0 else { return }
            let now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            let upstreamStale = (now &- self.lastUpstreamFrameHostTime) > 500_000_000
            if self.captureSession == nil || self.captureSession?.isRunning != true || upstreamStale {
                self.emitDisconnectedFrame()
            }
        }
        timer.resume()
        fallbackTimer = timer
    }

    private func stopFallbackTimer() {
        fallbackTimer?.cancel()
        fallbackTimer = nil
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard streamingClientCount > 0,
              let sourceBuffer = CMSampleBufferGetImageBuffer(sampleBuffer)
        else {
            return
        }

        lastUpstreamFrameHostTime = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let disclosureState = currentDisclosureStateOnWorkQueue()

        if disclosureState == .off {
            sendPixelBuffer(sourceBuffer)
            return
        }

        guard let compositor else {
            logger.error("Dropping active-disclosure frame: MetalOverlayCompositor unavailable")
            return
        }

        if let pool = pixelBufferPool, let destBuffer = allocateBuffer(from: pool),
           CVPixelBufferGetWidth(sourceBuffer) == CVPixelBufferGetWidth(destBuffer),
           CVPixelBufferGetHeight(sourceBuffer) == CVPixelBufferGetHeight(destBuffer)
        {
            do {
                try compositor.composite(source: sourceBuffer, destination: destBuffer, state: disclosureState)
                sendPixelBuffer(destBuffer)
                return
            } catch {
                logger.error("Metal composite failed: \(String(describing: error), privacy: .public)")
            }
        }

        do {
            try compositor.compositeInPlace(pixelBuffer: sourceBuffer, state: disclosureState)
            sendPixelBuffer(sourceBuffer)
        } catch {
            logger.error("Dropping active-disclosure frame after in-place composite error: \(String(describing: error), privacy: .public)")
        }
    }

    private func emitDisconnectedFrame() {
        guard let pool = pixelBufferPool,
              let destBuffer = allocateBuffer(from: pool),
              let compositor
        else {
            return
        }
        let state = currentDisclosureStateOnWorkQueue()
        do {
            try compositor.renderDisconnectedFrame(into: destBuffer, state: state)
            sendPixelBuffer(destBuffer)
        } catch {
            logger.error("Failed to render disconnected camera card: \(String(describing: error), privacy: .public)")
        }
    }

    private func sendPixelBuffer(_ pixelBuffer: CVPixelBuffer) {
        var formatDesc: CMVideoFormatDescription?
        let descStatus = CMVideoFormatDescriptionCreateForImageBuffer(
            allocator: kCFAllocatorDefault,
            imageBuffer: pixelBuffer,
            formatDescriptionOut: &formatDesc
        )
        guard descStatus == noErr, let formatDesc else { return }

        let now = CMClockGetTime(CMClockGetHostTimeClock())
        var timing = CMSampleTimingInfo(
            duration: CMTime(value: 1, timescale: defaultFrameRate),
            presentationTimeStamp: now,
            decodeTimeStamp: .invalid
        )
        var sampleBuffer: CMSampleBuffer?
        let sbStatus = CMSampleBufferCreateForImageBuffer(
            allocator: kCFAllocatorDefault,
            imageBuffer: pixelBuffer,
            dataReady: true,
            makeDataReadyCallback: nil,
            refcon: nil,
            formatDescription: formatDesc,
            sampleTiming: &timing,
            sampleBufferOut: &sampleBuffer
        )
        guard sbStatus == noErr, let sampleBuffer else { return }

        let hostTime = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        streamSource?.stream.send(
            sampleBuffer,
            discontinuity: [],
            hostTimeInNanoseconds: hostTime
        )
    }

    private func allocateBuffer(from pool: CVPixelBufferPool) -> CVPixelBuffer? {
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &buffer)
        return status == kCVReturnSuccess ? buffer : nil
    }

    private static func makePixelBufferPool(width: Int, height: Int) -> CVPixelBufferPool? {
        let attributes: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
        ]
        var pool: CVPixelBufferPool?
        let status = CVPixelBufferPoolCreate(
            kCFAllocatorDefault,
            nil,
            attributes as CFDictionary,
            &pool
        )
        return status == kCVReturnSuccess ? pool : nil
    }
}

/// CMIOExtension provider source registering the OwO Speak Camera virtual device.
final class OwOCameraProviderSource: NSObject, CMIOExtensionProviderSource, @unchecked Sendable {
    private(set) var provider: CMIOExtensionProvider!
    private let deviceSource: OwOCameraDeviceSource

    init(clientQueue: DispatchQueue?) {
        self.deviceSource = OwOCameraDeviceSource(localizedName: CameraConstants.virtualCameraName)
        super.init()
        self.provider = CMIOExtensionProvider(source: self, clientQueue: clientQueue)
        do {
            try self.provider.addDevice(deviceSource.device)
        } catch {
            logger.error("Failed to register CMIOExtension device: \(String(describing: error), privacy: .public)")
        }
    }

    func connect(to client: CMIOExtensionClient) throws {}

    func disconnect(from client: CMIOExtensionClient) {}

    var availableProperties: Set<CMIOExtensionProperty> {
        [.providerManufacturer]
    }

    func providerProperties(forProperties properties: Set<CMIOExtensionProperty>) throws -> CMIOExtensionProviderProperties {
        let props = CMIOExtensionProviderProperties(dictionary: [:])
        if properties.contains(.providerManufacturer) {
            props.manufacturer = "OwO Workshop"
        }
        return props
    }

    func setProviderProperties(_ providerProperties: CMIOExtensionProviderProperties) throws {}
}
