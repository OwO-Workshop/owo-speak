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
        let (sum, overflow) = acquiredAtMs.addingReportingOverflow(ttlMs)
        self.expiresAtMs = overflow ? UInt64.max : sum
    }

    public func isValidContract() -> Bool {
        !leaseId.isEmpty
            && tier == 3
            && layer == "overlay"
            && audioPolicy == "Mute"
            && (1...OwoCtlConstants.maxOverlayTTLMs).contains(ttlMs)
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
        nowMs: UInt64,
        context: CallContext?
    ) throws -> ActiveOverlayLease

    func renewOverlayLease(
        leaseId: String,
        config: OverlayLeaseConfig,
        nowMs: UInt64,
        context: CallContext?
    ) throws -> ActiveOverlayLease

    func releaseOverlayLease(leaseId: String, owner: String) throws

    func setMuxHardMute(muted: Bool, reason: String, context: CallContext?) throws
    func setHardwareHardMute(muted: Bool, reason: String, context: CallContext?) throws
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
        nowMs: UInt64,
        context: CallContext? = nil
    ) throws -> ActiveOverlayLease {
        var args: [String: JSONValue] = [
            "tier": .int(Int64(config.tier)),
            "layer": .string(config.layer),
            "owner": .string(config.owner),
            "ttl_ms": JSONValue.fromUInt64(config.ttlMs),
            "audio_policy": .string(config.audioPolicy),
            "title": .string(title),
        ]
        if let activeTarget {
            args["active_target"] = .string(activeTarget)
        }
        let call = ServiceCallParams(
            serviceId: "hw",
            action: "surface_lease_acquire",
            arguments: args,
            callStack: context?.callStack.isEmpty == false ? context?.callStack : nil,
            deadlineUnixMs: context?.deadlineUnixMs
        )
        let result: [String: JSONValue]
        do {
            result = try transport.sendRequest(method: "service.call", params: try JSONValue.fromEncodable(call))
        } catch {
            throw HardMuteError.leaseAcquisitionFailed(String(describing: error))
        }
        return try parseVerifiedLeaseReply(result, expectedLeaseId: nil, config: config, nowMs: nowMs)
    }

    public func renewOverlayLease(
        leaseId: String,
        config: OverlayLeaseConfig,
        nowMs: UInt64,
        context: CallContext? = nil
    ) throws -> ActiveOverlayLease {
        let call = ServiceCallParams(
            serviceId: "hw",
            action: "surface_lease_renew",
            arguments: [
                "lease_id": .string(leaseId),
                "owner": .string(config.owner),
                "ttl_ms": JSONValue.fromUInt64(config.ttlMs),
                "audio_policy": .string(config.audioPolicy),
            ],
            callStack: context?.callStack.isEmpty == false ? context?.callStack : nil,
            deadlineUnixMs: context?.deadlineUnixMs
        )
        let result: [String: JSONValue]
        do {
            result = try transport.sendRequest(method: "service.call", params: try JSONValue.fromEncodable(call))
        } catch {
            throw HardMuteError.leaseAcquisitionFailed("renew failed: \(error)")
        }
        return try parseVerifiedLeaseReply(result, expectedLeaseId: leaseId, config: config, nowMs: nowMs)
    }

    private func parseVerifiedLeaseReply(
        _ result: [String: JSONValue],
        expectedLeaseId: String?,
        config: OverlayLeaseConfig,
        nowMs: UInt64
    ) throws -> ActiveOverlayLease {
        let leaseId: String
        if let returned = result["lease_id"]?.stringValue, !returned.isEmpty {
            if let expectedLeaseId, returned != expectedLeaseId {
                throw HardMuteError.leaseAcquisitionFailed("mismatched renewed lease_id '\(returned)'")
            }
            leaseId = returned
        } else if let expectedLeaseId {
            leaseId = expectedLeaseId
        } else {
            throw HardMuteError.leaseAcquisitionFailed("broker reply missing non-empty lease_id")
        }

        // Fail closed on negative or out-of-range ttl_ms (never trap with unchecked UInt64(Int64)).
        let grantedTTL: UInt64
        if let rawTTL = result["ttl_ms"] {
            guard let unsigned = rawTTL.uint64Value, (1...OwoCtlConstants.maxOverlayTTLMs).contains(unsigned) else {
                throw HardMuteError.leaseAcquisitionFailed("broker returned invalid ttl_ms '\(rawTTL)'")
            }
            grantedTTL = unsigned
        } else {
            grantedTTL = config.ttlMs
        }

        let grantedTier: UInt8
        if let rawTier = result["tier"] {
            guard let t = rawTier.uint64Value, t == 3 else {
                throw HardMuteError.leaseAcquisitionFailed("broker returned non-Tier-3 lease")
            }
            grantedTier = 3
        } else {
            grantedTier = config.tier
        }

        let grantedLayer = result["layer"]?.stringValue ?? config.layer
        let grantedPolicy = result["audio_policy"]?.stringValue ?? config.audioPolicy
        let lease = ActiveOverlayLease(
            leaseId: leaseId,
            tier: grantedTier,
            layer: grantedLayer,
            audioPolicy: grantedPolicy,
            acquiredAtMs: nowMs,
            ttlMs: grantedTTL
        )
        guard lease.isValidContract() else {
            throw HardMuteError.leaseAcquisitionFailed("broker violated Tier 3 overlay / Mute / ttl<=60000 contract")
        }
        return lease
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

    public func setMuxHardMute(muted: Bool, reason: String, context: CallContext? = nil) throws {
        let cmd = try AudioSetMuteCommand(muted: muted, reason: reason)
        let call = ServiceCallParams(
            serviceId: "mux",
            action: "audio_cmd",
            arguments: try JSONValue.fromEncodable(cmd),
            callStack: context?.callStack.isEmpty == false ? context?.callStack : nil,
            deadlineUnixMs: context?.deadlineUnixMs
        )
        do {
            _ = try transport.sendRequest(method: "service.call", params: try JSONValue.fromEncodable(call))
        } catch {
            throw HardMuteError.hardMuteEnforcementFailed(target: "mux", reason: String(describing: error))
        }
    }

    public func setHardwareHardMute(muted: Bool, reason: String, context: CallContext? = nil) throws {
        let cmd = try AudioSetMuteCommand(muted: muted, reason: reason)
        let call = ServiceCallParams(
            serviceId: "hw",
            action: "audio_cmd",
            arguments: try JSONValue.fromEncodable(cmd),
            callStack: context?.callStack.isEmpty == false ? context?.callStack : nil,
            deadlineUnixMs: context?.deadlineUnixMs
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
    public func enterListening(
        title: String = "OwO Speak Listening",
        activeTarget: String?,
        context: CallContext? = nil
    ) throws -> ActiveOverlayLease {
        lock.lock()
        defer { lock.unlock() }

        let now = clock.nowMs()
        if let existing = activeLease, muxMuted, hwMuted, now < existing.expiresAtMs {
            return existing
        }
        if activeLease != nil {
            rollbackLocked(reason: "speak.listening.expired_reacquire")
        }

        let lease: ActiveOverlayLease
        do {
            lease = try broker.acquireOverlayLease(
                config: config,
                title: title,
                activeTarget: activeTarget,
                nowMs: now,
                context: context
            )
            guard lease.isValidContract() else {
                try? broker.releaseOverlayLease(leaseId: lease.leaseId, owner: config.owner)
                throw HardMuteError.leaseAcquisitionFailed("broker violated Tier 3 overlay / Mute / ttl<=60000 contract")
            }
            activeLease = lease
        } catch {
            rollbackLocked(reason: "speak.listening.lease_rollback")
            throw error
        }

        do {
            try broker.setHardwareHardMute(muted: true, reason: "speak.listening", context: context)
            hwMuted = true
        } catch {
            rollbackLocked(reason: "speak.listening.hw_mute_rollback")
            throw error
        }

        do {
            try broker.setMuxHardMute(muted: true, reason: "speak.listening", context: context)
            muxMuted = true
        } catch {
            rollbackLocked(reason: "speak.listening.mux_mute_rollback")
            throw error
        }

        do {
            try broker.publishAudioMuteState(muted: true, reason: "speak.listening", leaseId: lease.leaseId)
        } catch {
            rollbackLocked(reason: "speak.listening.state_publish_rollback")
            throw HardMuteError.hardMuteEnforcementFailed(target: "state_table", reason: String(describing: error))
        }

        return lease
    }

    /// Renews the active Tier 3 overlay lease if within `renewAheadMs` of expiration (overflow-safe).
    /// Fails closed and rolls back hard-mute if renewal fails or violates the Tier 3 contract.
    @discardableResult
    public func renewIfNeeded(context: CallContext? = nil) throws -> ActiveOverlayLease? {
        lock.lock()
        defer { lock.unlock() }
        guard let lease = activeLease else { return nil }
        let now = clock.nowMs()
        let needsRenew = now >= lease.expiresAtMs || (lease.expiresAtMs - now) <= config.renewAheadMs
        guard needsRenew else { return lease }

        do {
            let renewed = try broker.renewOverlayLease(
                leaseId: lease.leaseId,
                config: config,
                nowMs: now,
                context: context
            )
            guard renewed.isValidContract() else {
                throw HardMuteError.leaseAcquisitionFailed("renewed lease violated Tier 3 contract")
            }
            activeLease = renewed
            return renewed
        } catch {
            rollbackLocked(reason: "speak.listening.renew_failed")
            throw error
        }
    }

    public func exitListening(reason: String) {
        lock.lock()
        defer { lock.unlock() }
        rollbackLocked(reason: reason)
    }

    private func rollbackLocked(reason: String) {
        let hadAny = (activeLease != nil) || muxMuted || hwMuted
        if muxMuted {
            try? broker.setMuxHardMute(muted: false, reason: reason, context: nil)
            muxMuted = false
        }
        if hwMuted {
            try? broker.setHardwareHardMute(muted: false, reason: reason, context: nil)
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
