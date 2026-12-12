import Foundation

/// Configuration for the Tier 3 `overlay` OLED lease (`CHARTER.md` §6, `ttl_ms <= 60_000`, `audio_policy: Mute`).
public struct OverlayLeaseConfig: Sendable, Equatable {
    public let tier: UInt8
    public let layer: String
    public let owner: String
    public let ttlMs: UInt64
    public let audioPolicy: String
    public let renewAheadMs: UInt64

    public init(
        ttlMs: UInt64 = OwoCtlConstants.defaultOverlayTTLMs,
        owner: String = OwoCtlConstants.speakServiceID,
        renewAheadMs: UInt64 = 5_000
    ) throws {
        guard (1...OwoCtlConstants.maxOverlayTTLMs).contains(ttlMs) else {
            throw HardMuteError.invalidTTL(ttlMs)
        }
        guard OwoCtlValidators.isValidServiceID(owner) else {
            throw HardMuteError.invalidOwner(owner)
        }
        self.tier = 3
        self.layer = "overlay"
        self.owner = owner
        self.ttlMs = ttlMs
        self.audioPolicy = "Mute"
        self.renewAheadMs = min(renewAheadMs, ttlMs / 2)
    }
}

/// Active Tier 3 `overlay` lease handle returned by `owo-hw-broker`.
public struct ActiveOverlayLease: Sendable, Equatable {
    public let leaseId: String
    public let tier: UInt8
    public let layer: String
    public let audioPolicy: String
    public let acquiredAtMs: UInt64
    public let ttlMs: UInt64
    public let expiresAtMs: UInt64

    public init(
        leaseId: String,
        tier: UInt8 = 3,
        layer: String = "overlay",
        audioPolicy: String = "Mute",
        acquiredAtMs: UInt64,
        ttlMs: UInt64
    ) {
        self.leaseId = leaseId
        self.tier = tier
        self.layer = layer
        self.audioPolicy = audioPolicy
        self.acquiredAtMs = acquiredAtMs
        self.ttlMs = ttlMs
        self.expiresAtMs = acquiredAtMs &+ ttlMs
    }
}

/// Errors from Tier 3 OLED overlay lease and fail-closed hard-mute enforcement.
public enum HardMuteError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidTTL(UInt64)
    case invalidOwner(String)
    case leaseAcquisitionFailed(String)
    case hardMuteEnforcementFailed(target: String, reason: String)

    public var description: String {
        switch self {
        case .invalidTTL(let ttl):
            return "Tier 3 overlay lease ttl_ms \(ttl) must be in 1..=\(OwoCtlConstants.maxOverlayTTLMs)"
        case .invalidOwner(let owner):
            return "Invalid Tier 3 overlay lease owner '\(owner)'"
        case .leaseAcquisitionFailed(let reason):
            return "Failed to acquire Tier 3 overlay lease on hw: \(reason)"
        case .hardMuteEnforcementFailed(let target, let reason):
            return "Fail-closed hard-mute failed on \(target): \(reason)"
        }
    }
}

/// Control-plane broker seam for `owo-hw-broker` (`service_id = "hw"`) and `OwO Mux` (`service_id = "mux"`).
public protocol HardwareOverlayBroker: Sendable {
    func acquireOverlayLease(
        config: OverlayLeaseConfig,
        title: String,
        activeTarget: String?,
        nowMs: UInt64
    ) throws -> ActiveOverlayLease

    func renewOverlayLease(
        leaseId: String,
        config: OverlayLeaseConfig,
        nowMs: UInt64
    ) throws -> ActiveOverlayLease

    func releaseOverlayLease(leaseId: String, owner: String) throws

    func setMuxHardMute(muted: Bool, reason: String) throws
    func setHardwareHardMute(muted: Bool, reason: String) throws
    func publishAudioMuteState(muted: Bool, reason: String, leaseId: String?) throws
}

/// Live `owod` implementation routing Tier 3 overlay leases and cross-surface hard-mute strictly through `owod.sock`.
public final class OwoCtlHardwareOverlayBroker: HardwareOverlayBroker {
    private let transport: any OwoCtlTransport

    public init(transport: any OwoCtlTransport) {
        self.transport = transport
    }

    public func acquireOverlayLease(
        config: OverlayLeaseConfig,
        title: String,
        activeTarget: String?,
        nowMs: UInt64
    ) throws -> ActiveOverlayLease {
        var args: [String: JSONValue] = [
            "tier": .int(Int64(config.tier)),
            "layer": .string(config.layer),
            "owner": .string(config.owner),
            "ttl_ms": .int(Int64(config.ttlMs)),
            "audio_policy": .string(config.audioPolicy),
            "title": .string(title),
        ]
        if let activeTarget {
            args["active_target"] = .string(activeTarget)
        }
        let call = ServiceCallParams(serviceId: "hw", action: "surface_lease_acquire", arguments: args)
        let result: [String: JSONValue]
        do {
            result = try transport.sendRequest(method: "service.call", params: try JSONValue.fromEncodable(call))
        } catch {
            throw HardMuteError.leaseAcquisitionFailed(String(describing: error))
        }
        let leaseId = result["lease_id"]?.stringValue ?? "lease-\(config.owner)-\(nowMs)"
        let grantedTTL = result["ttl_ms"]?.intValue.map(UInt64.init) ?? config.ttlMs
        guard (1...OwoCtlConstants.maxOverlayTTLMs).contains(grantedTTL) else {
            throw HardMuteError.invalidTTL(grantedTTL)
        }
        return ActiveOverlayLease(
            leaseId: leaseId,
            tier: config.tier,
            layer: config.layer,
            audioPolicy: config.audioPolicy,
            acquiredAtMs: nowMs,
            ttlMs: grantedTTL
        )
    }

    public func renewOverlayLease(
        leaseId: String,
        config: OverlayLeaseConfig,
        nowMs: UInt64
    ) throws -> ActiveOverlayLease {
        let call = ServiceCallParams(
            serviceId: "hw",
            action: "surface_lease_renew",
            arguments: [
                "lease_id": .string(leaseId),
                "owner": .string(config.owner),
                "ttl_ms": .int(Int64(config.ttlMs)),
                "audio_policy": .string(config.audioPolicy),
            ]
        )
        do {
            _ = try transport.sendRequest(method: "service.call", params: try JSONValue.fromEncodable(call))
        } catch {
            throw HardMuteError.leaseAcquisitionFailed("renew failed: \(error)")
        }
        return ActiveOverlayLease(
            leaseId: leaseId,
            tier: config.tier,
            layer: config.layer,
            audioPolicy: config.audioPolicy,
            acquiredAtMs: nowMs,
            ttlMs: config.ttlMs
        )
    }

    public func releaseOverlayLease(leaseId: String, owner: String) throws {
        let call = ServiceCallParams(
            serviceId: "hw",
            action: "surface_lease_release",
            arguments: [
                "lease_id": .string(leaseId),
                "owner": .string(owner),
            ]
        )
        _ = try transport.sendRequest(method: "service.call", params: try JSONValue.fromEncodable(call))
    }

    public func setMuxHardMute(muted: Bool, reason: String) throws {
        let cmd = AudioSetMuteCommand(muted: muted, reason: reason)
        let call = ServiceCallParams(
            serviceId: "mux",
            action: "audio_cmd",
            arguments: try JSONValue.fromEncodable(cmd)
        )
        do {
            _ = try transport.sendRequest(method: "service.call", params: try JSONValue.fromEncodable(call))
        } catch {
            throw HardMuteError.hardMuteEnforcementFailed(target: "mux", reason: String(describing: error))
        }
    }

    public func setHardwareHardMute(muted: Bool, reason: String) throws {
        let cmd = AudioSetMuteCommand(muted: muted, reason: reason)
        let call = ServiceCallParams(
            serviceId: "hw",
            action: "audio_cmd",
            arguments: try JSONValue.fromEncodable(cmd)
        )
        do {
            _ = try transport.sendRequest(method: "service.call", params: try JSONValue.fromEncodable(call))
        } catch {
            throw HardMuteError.hardMuteEnforcementFailed(target: "hw", reason: String(describing: error))
        }
    }

    public func publishAudioMuteState(muted: Bool, reason: String, leaseId: String?) throws {
        var payload: [String: JSONValue] = [
            "muted": .bool(muted),
            "audio_policy": .string(muted ? "Mute" : "Normal"),
            "reason": .string(reason),
        ]
        if let leaseId {
            payload["overlay_lease_id"] = .string(leaseId)
        }
        let state = StatePublishParams(
            serviceId: OwoCtlConstants.speakServiceID,
            key: "audio_mute",
            summaryState: muted ? "working" : "idle",
            payload: payload
        )
        try state.validate()
        _ = try transport.sendRequest(method: "state.publish", params: try JSONValue.fromEncodable(state))
    }
}

/// Fail-closed Tier 3 OLED overlay & cross-surface hard-mute coordinator.
///
/// Invariant:
/// - `enterListening` acquires the Tier 3 `overlay` lease (`ttl_ms <= 60_000`, `audio_policy: Mute`)
///   and enforces hard-mute on BOTH `OwO Mux` and `OwO Hardware` before returning.
/// - If any step fails, any partially acquired lease or mute is cleanly rolled back and an error is thrown,
///   making unmuted `Listening` unrepresentable.
/// - `exitListening` and `deinit` guarantee idempotent release of the Tier 3 lease and hard-mute.
public final class HardMuteCoordinator: @unchecked Sendable {
    public struct Snapshot: Sendable, Equatable {
        public let isMuted: Bool
        public let activeLease: ActiveOverlayLease?
    }

    private let lock = NSLock()
    private let broker: any HardwareOverlayBroker
    private let clock: any SpeakClock
    private let config: OverlayLeaseConfig
    private var activeLease: ActiveOverlayLease?
    private var muxMuted = false
    private var hwMuted = false

    public init(
        broker: any HardwareOverlayBroker,
        clock: any SpeakClock,
        config: OverlayLeaseConfig
    ) {
        self.broker = broker
        self.clock = clock
        self.config = config
    }

    deinit {
        exitListening(reason: "coordinator.deinit")
    }

    public var snapshot: Snapshot {
        lock.withLock {
            Snapshot(isMuted: muxMuted && hwMuted && activeLease != nil, activeLease: activeLease)
        }
    }

    @discardableResult
    public func enterListening(title: String = "OwO Speak Listening", activeTarget: String?) throws -> ActiveOverlayLease {
        lock.lock()
        defer { lock.unlock() }

        let now = clock.nowMs()
        if let existing = activeLease, muxMuted, hwMuted {
            return existing
        }

        // 1. Acquire Tier 3 OLED overlay lease with `audio_policy: Mute` and `ttl_ms <= 60_000`.
        let lease: ActiveOverlayLease
        do {
            lease = try broker.acquireOverlayLease(
                config: config,
                title: title,
                activeTarget: activeTarget,
                nowMs: now
            )
            guard lease.tier == 3, lease.layer == "overlay", lease.audioPolicy == "Mute",
                  (1...OwoCtlConstants.maxOverlayTTLMs).contains(lease.ttlMs)
            else {
                try? broker.releaseOverlayLease(leaseId: lease.leaseId, owner: config.owner)
                throw HardMuteError.leaseAcquisitionFailed("broker violated Tier 3 overlay / Mute / ttl<=60000 contract")
            }
            activeLease = lease
        } catch {
            rollbackLocked(reason: "speak.listening.lease_rollback")
            throw error
        }

        // 2. Enforce fail-closed hard-mute on OwO Hardware audio sink.
        do {
            try broker.setHardwareHardMute(muted: true, reason: "speak.listening")
            hwMuted = true
        } catch {
            rollbackLocked(reason: "speak.listening.hw_mute_rollback")
            throw error
        }

        // 3. Enforce fail-closed hard-mute on OwO Mux audio sink.
        do {
            try broker.setMuxHardMute(muted: true, reason: "speak.listening")
            muxMuted = true
        } catch {
            rollbackLocked(reason: "speak.listening.mux_mute_rollback")
            throw error
        }

        // 4. Publish immutable StateTable audio_mute projection (fail-closed if publish fails).
        do {
            try broker.publishAudioMuteState(muted: true, reason: "speak.listening", leaseId: lease.leaseId)
        } catch {
            rollbackLocked(reason: "speak.listening.state_publish_rollback")
            throw HardMuteError.hardMuteEnforcementFailed(target: "state_table", reason: String(describing: error))
        }

        return lease
    }

    /// Renews the active Tier 3 overlay lease if within `renewAheadMs` of expiration.
    @discardableResult
    public func renewIfNeeded() throws -> ActiveOverlayLease? {
        lock.lock()
        defer { lock.unlock() }
        guard let lease = activeLease else { return nil }
        let now = clock.nowMs()
        if now + config.renewAheadMs >= lease.expiresAtMs {
            let renewed = try broker.renewOverlayLease(leaseId: lease.leaseId, config: config, nowMs: now)
            activeLease = renewed
            return renewed
        }
        return lease
    }

    /// Releases the Tier 3 overlay lease and clears hard-mute on Mux + Hardware idempotently.
    public func exitListening(reason: String) {
        lock.lock()
        defer { lock.unlock() }
        rollbackLocked(reason: reason)
    }

    private func rollbackLocked(reason: String) {
        let hadAny = (activeLease != nil) || muxMuted || hwMuted
        if muxMuted {
            try? broker.setMuxHardMute(muted: false, reason: reason)
            muxMuted = false
        }
        if hwMuted {
            try? broker.setHardwareHardMute(muted: false, reason: reason)
            hwMuted = false
        }
        if let lease = activeLease {
            try? broker.releaseOverlayLease(leaseId: lease.leaseId, owner: config.owner)
            activeLease = nil
        }
        if hadAny {
            try? broker.publishAudioMuteState(muted: false, reason: reason, leaseId: nil)
        }
    }
}
