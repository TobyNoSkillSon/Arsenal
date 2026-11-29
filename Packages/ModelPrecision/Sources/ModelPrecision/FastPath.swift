// SPDX-License-Identifier: MIT
// Optimized ("fast") paths for 16-bit runners, the pattern Vella uses for its Optimized Fast mode: a runner keeps its
// stock MLX expressions and adds a faster variant (compiled graphs, fused kernels, other cache layouts). The variant
// serves only after it reproduced stock MLX on this Mac within the precision's tolerance (`FastPathGate`, verdict saved
// per model, weights, GPU, macOS build and revision), and any failure while serving (an MLX error, non-finite output)
// switches the model back to stock for the rest of the process and reruns the request there (`FastPathSwitch`).
import CryptoKit
import Foundation
import Metal
import MLX
import os

/// How close the fast path must stay to stock. Both metrics are computed in float32 over the whole output; the
/// tensors themselves stay in the model's precision.
public struct FastPathTolerance: Sendable, Equatable {
    /// ‖fast − stock‖₂ / ‖stock‖₂.
    public var relativeRMS: Float
    /// max |fast − stock| / max |stock|.
    public var relativeMax: Float
    public init(relativeRMS: Float, relativeMax: Float) { self.relativeRMS = relativeRMS; self.relativeMax = relativeMax }
    /// BF16 carries 8 significant bits (unit roundoff 2⁻⁸ ≈ 3.9e-3); a reordering of the same arithmetic over a deep
    /// network stays well under 1e-2 relative RMS. FP16's 11 bits allow the same bound with more headroom.
    public static let bf16 = FastPathTolerance(relativeRMS: 1e-2, relativeMax: 5e-2)
    public static let fp16 = FastPathTolerance(relativeRMS: 5e-3, relativeMax: 2.5e-2)
    public static func forDType(_ dtype: DType) -> FastPathTolerance { dtype == .float16 ? .fp16 : .bf16 }
}

/// One comparison of a fast output with its stock twin.
public struct FastPathDifference: Sendable, Equatable, CustomStringConvertible {
    public var relativeRMS: Float, relativeMax: Float, finite: Bool, shapesMatch: Bool
    public init(relativeRMS: Float, relativeMax: Float, finite: Bool, shapesMatch: Bool) {
        self.relativeRMS = relativeRMS; self.relativeMax = relativeMax; self.finite = finite; self.shapesMatch = shapesMatch
    }
    public func passes(_ t: FastPathTolerance) -> Bool {
        shapesMatch && finite && relativeRMS.isFinite && relativeMax.isFinite && relativeRMS <= t.relativeRMS && relativeMax <= t.relativeMax
    }
    public var description: String {
        shapesMatch ? String(format: "relative RMS %.2e, relative max %.2e%@", relativeRMS, relativeMax, finite ? "" : ", non-finite") : "shapes differ"
    }

    /// Host arrays (tests, captured outputs).
    public static func of(fast: [Float], stock: [Float]) -> FastPathDifference {
        guard fast.count == stock.count, !stock.isEmpty else { return .init(relativeRMS: .infinity, relativeMax: .infinity, finite: false, shapesMatch: false) }
        var d2: Double = 0, s2: Double = 0, dmax: Double = 0, smax: Double = 0, finite = true
        for (f, s) in zip(fast, stock) {
            if !f.isFinite || !s.isFinite { finite = false; continue }
            let d = Double(f) - Double(s)
            d2 += d * d; s2 += Double(s) * Double(s); dmax = max(dmax, abs(d)); smax = max(smax, abs(Double(s)))
        }
        return .init(relativeRMS: Float((d2 / max(s2, 1e-30)).squareRoot()), relativeMax: Float(dmax / max(smax, 1e-30)), finite: finite, shapesMatch: true)
    }

    /// Device arrays: the metric is reduced in float32 on the GPU (a few scalars come back).
    public static func of(fast: MLXArray, stock: MLXArray) -> FastPathDifference {
        guard fast.shape == stock.shape, stock.size > 0 else { return .init(relativeRMS: .infinity, relativeMax: .infinity, finite: false, shapesMatch: false) }
        let f = fast.asType(.float32), s = stock.asType(.float32), d = f - s
        let finite = logicalAnd(all(isFinite(f)), all(isFinite(s)))
        let d2 = (d * d).sum(), s2 = (s * s).sum(), dmax = abs(d).max(), smax = abs(s).max()
        eval(finite, d2, s2, dmax, smax)
        let floor: Float = 1e-30
        return .init(
            relativeRMS: (d2.item(Float.self) / max(s2.item(Float.self), floor)).squareRoot(),
            relativeMax: dmax.item(Float.self) / max(smax.item(Float.self), floor), finite: finite.item(Bool.self), shapesMatch: true)
    }

    /// The worst of several outputs (each compared on its own).
    public static func worst(_ pairs: [(fast: MLXArray, stock: MLXArray)]) -> FastPathDifference {
        guard !pairs.isEmpty else { return .init(relativeRMS: .infinity, relativeMax: .infinity, finite: false, shapesMatch: false) }
        return pairs.map { of(fast: $0.fast, stock: $0.stock) }.reduce(.init(relativeRMS: 0, relativeMax: 0, finite: true, shapesMatch: true)) {
            .init(
                relativeRMS: max($0.relativeRMS, $1.relativeRMS), relativeMax: max($0.relativeMax, $1.relativeMax), finite: $0.finite && $1.finite,
                shapesMatch: $0.shapesMatch && $1.shapesMatch)
        }
    }
}

/// The one-time check that admits a fast path on this Mac, and its saved verdicts.
///
/// The first Load per (model, precision, weights files, revision, GPU, macOS build) runs the runner's check: the same
/// fixed inputs through stock and through the fast path, compared within the tolerance. A pass is saved as "fast", a
/// failure as "stock" with its reason, and a failed verdict is sticky for that key (as in Vella); a new GPU, macOS
/// build, weights or revision tests again. Verdicts live in `<ARSENAL_SUPPORT_DIR>/FastPath/<family>/<key>.json`;
/// without a support directory (lab runs, tests) they last for the process.
public struct FastPathGate: Sendable {
    public enum Verdict: Equatable, Sendable {
        case fast(String)
        case stock(String)
        public var isFast: Bool { if case .fast = self { return true }; return false }
        public var reason: String {
            switch self {
            case .fast(let r), .stock(let r): return r
            }
        }
    }

    public struct Host: Equatable, Sendable {
        public var gpuName: String, gpuArchitecture: String, osBuild: String
        public init(gpuName: String, gpuArchitecture: String, osBuild: String) {
            self.gpuName = gpuName; self.gpuArchitecture = gpuArchitecture; self.osBuild = osBuild
        }
        public static var current: Host {
            let device = MTLCreateSystemDefaultDevice()
            var length = 0
            sysctlbyname("kern.osversion", nil, &length, nil, 0)
            var build = [CChar](repeating: 0, count: max(length, 1))
            sysctlbyname("kern.osversion", &build, &length, nil, 0)
            return Host(gpuName: device?.name ?? "unavailable", gpuArchitecture: device?.architecture.name ?? "unknown", osBuild: String(cString: build))
        }
    }

    public let family: String
    /// nil: verdicts last for this process only.
    public let storage: URL?
    public let host: Host

    public init(family: String, environment: [String: String] = ProcessInfo.processInfo.environment, host: Host = .current) {
        self.family = family
        storage = environment["ARSENAL_SUPPORT_DIR"].flatMap {
            $0.hasPrefix("/") ? URL(fileURLWithPath: $0).appendingPathComponent("FastPath").appendingPathComponent(family) : nil
        }
        self.host = host
    }
    public init(family: String, storage: URL?, host: Host) { self.family = family; self.storage = storage; self.host = host }

    /// The mlx-swift revision every Arsenal family pins (Package.swift): a new pin changes kernels and graph fusion, so
    /// it is part of every key and requalifies every fast path. Keep in step with the pin.
    public static let mlxRevision = "901941965d82e4a216d4d117231d847d194c563d"

    /// Everything a verdict depends on. Weights count by file name, size and modification time (Arsenal's snapshots
    /// are immutable; hashing gigabytes on every Load would cost more than the check).
    public func key(model: String, precision: String, revision: String, weights: URL?, configuration: String = "") -> String {
        var digest = SHA256()
        func add(_ text: String) { digest.update(data: Data("\(text.utf8.count):\(text)|".utf8)) }
        for part in ["fastpath-1", Self.mlxRevision, family, revision, model, precision, configuration, host.gpuName, host.gpuArchitecture, host.osBuild] { add(part) }
        if let weights {
            add(weights.standardizedFileURL.path)
            let keys: [URLResourceKey] = [.fileSizeKey, .contentModificationDateKey]
            let files = (FileManager.default.enumerator(at: weights, includingPropertiesForKeys: keys)?.allObjects as? [URL]) ?? []
            for file in files.filter({ ["json", "safetensors"].contains($0.pathExtension) }).sorted(by: { $0.path < $1.path }) {
                let values = try? file.resourceValues(forKeys: Set(keys))
                add("\(file.path.dropFirst(weights.path.count)):\(values?.fileSize ?? -1):\(values?.contentModificationDate?.timeIntervalSince1970 ?? 0)")
            }
        }
        return digest.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static let memory = OSAllocatedUnfairLock(initialState: [String: Verdict]())

    public func saved(_ key: String) -> Verdict? {
        if let remembered = Self.memory.withLock({ $0[key] }) { return remembered }
        guard let storage else { return nil }
        guard let data = try? Data(contentsOf: storage.appendingPathComponent(key + ".json")) else { return nil }
        // Anything but a readable "fast" record counts as a failed verdict, never as a pass.
        let record = (try? JSONSerialization.jsonObject(with: data)) as? [String: String]
        let reason = record?["reason"] ?? "The optimized path failed its check against stock MLX on this Mac."
        return record?["status"] == "fast" ? .fast(reason) : .stock(reason)
    }

    public func save(_ verdict: Verdict, key: String, model: String) {
        guard let storage else { Self.memory.withLock { $0[key] = verdict }; return }
        let record = [
            "status": verdict.isFast ? "fast" : "stock", "reason": verdict.reason, "model": model, "family": family,
            "gpu": host.gpuName, "gpu_architecture": host.gpuArchitecture, "os_build": host.osBuild,
            "date": ISO8601DateFormatter().string(from: Date())
        ]
        do {
            try FileManager.default.createDirectory(at: storage, withIntermediateDirectories: true)
            try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys]).write(to: storage.appendingPathComponent(key + ".json"), options: .atomic)
        } catch {} // Unsaved: the check runs again next Load; never a fast path without a verdict.
    }

    /// A check that threw: a numeric mismatch is evidence and sticky, an error may be passing (memory pressure during the
    /// check, a forced drill), so it is never written to disk. A forced failure is not remembered at all; any other
    /// error is remembered for this process only, and the next process checks again.
    func failed(_ error: any Error, key: String) -> Verdict {
        let verdict = Verdict.stock("The optimized path failed its check on this Mac (\(error)); using stock MLX.")
        if !(error is FastPathSwitch.ForcedFailure) { Self.memory.withLock { $0[key] = verdict } }
        return verdict
    }

    /// The saved verdict, or the check now (saved). `check` returns the fast/stock output pairs on the fixed inputs;
    /// a thrown error (an MLX error included, through `withError`) is a failed check.
    public func verdict(
        key: String, model: String, tolerance: FastPathTolerance, check: () throws -> [(fast: MLXArray, stock: MLXArray)]
    ) -> Verdict {
        if let saved = saved(key) { return saved }
        let verdict: Verdict
        do {
            let pairs = try withError { try check() }
            let d = FastPathDifference.worst(pairs)
            verdict =
                d.passes(tolerance)
                ? .fast("The optimized path matched stock MLX on this Mac (\(d)).")
                : .stock("The optimized path differed from stock MLX on this Mac (\(d)); using stock MLX.")
        } catch {
            return failed(error, key: key)
        }
        save(verdict, key: key, model: model)
        return verdict
    }
}

extension FastPathGate {
    /// The saved verdict, or an exact check now (saved): `check` returns whether the fast path reproduced stock exactly
    /// (token IDs, bytes) and a one-line detail. Thrown errors fail the check.
    public func verdict(key: String, model: String, exact check: () throws -> (equal: Bool, detail: String)) -> Verdict {
        if let saved = saved(key) { return saved }
        let verdict: Verdict
        do {
            let result = try withError { try check() }
            verdict =
                result.equal
                ? .fast("The optimized path reproduced stock MLX exactly on this Mac (\(result.detail)).")
                : .stock("The optimized path differed from stock MLX on this Mac (\(result.detail)); using stock MLX.")
        } catch {
            return failed(error, key: key)
        }
        save(verdict, key: key, model: model)
        return verdict
    }
}

/// The serving side: whether the fast path is on, and the automatic fallback when it fails.
public final class FastPathSwitch: @unchecked Sendable {
    private let lock = OSAllocatedUnfairLock(initialState: (enabled: false, reason: "The optimized path is off."))
    /// Forces the fast path to fail (tests and the fallback drill): `ARSENAL_FASTPATH_FAIL=<site>[,<site>…]` or `all`.
    public let site: String
    private let forcedFailure: Bool

    public init(site: String, environment: [String: String] = ProcessInfo.processInfo.environment) {
        self.site = site
        let forced = (environment["ARSENAL_FASTPATH_FAIL"] ?? "").split(separator: ",").map(String.init)
        forcedFailure = forced.contains("all") || forced.contains(site)
    }

    public var enabled: Bool { lock.withLock { $0.enabled } }
    public var reason: String { lock.withLock { $0.reason } }

    public func set(_ verdict: FastPathGate.Verdict) { lock.withLock { $0 = (verdict.isFast, verdict.reason) } }
    public func disable(_ reason: String) { lock.withLock { $0 = (false, reason) } }

    /// Status for the load reply: {"site", "state": "fast"|"stock", "reason"}.
    public var wire: [String: String] { lock.withLock { ["site": site, "state": $0.enabled ? "fast" : "stock", "reason": $0.reason] } }

    public struct ForcedFailure: Error, CustomStringConvertible {
        public let site: String
        public var description: String { "forced failure of the optimized path at \(site) (ARSENAL_FASTPATH_FAIL)" }
    }

    /// Runs `fast` when enabled and falls back to `stock` when it throws or `valid` rejects its result; a fallback
    /// switches the fast path off for the rest of the process. `stock` runs as it would without a fast path.
    /// `fallbackOn` picks the errors that count against the fast path; others (a cancellation, a refused input inside
    /// a long pipeline) are rethrown as they would be from stock. Default: every error.
    public func run<T>(
        fast: () throws -> T, stock: () throws -> T, valid: (T) -> Bool = { _ in true }, fallbackOn: (any Error) -> Bool = { _ in true }
    ) throws -> T {
        guard enabled else { return try stock() }
        do {
            if forcedFailure { throw ForcedFailure(site: site) }
            let result = try withError { try fast() }
            if valid(result) { return result }
            // Blame the fast path only when stock is valid on the same input (an input stock also overflows on is
            // the input's problem, and the fast path stays on).
            let rerun = try stock()
            if valid(rerun) {
                disable("The optimized path produced non-finite values while serving; using stock MLX until the model reloads.")
            }
            return rerun
        } catch {
            guard error is ForcedFailure || fallbackOn(error) else { throw error }
            disable("The optimized path failed while serving (\(error)); using stock MLX until the model reloads.")
        }
        return try stock()
    }

    /// Errors MLX raised (through `withError`) or a forced failure: the usual `fallbackOn` for a fast path that runs
    /// inside a pipeline whose own errors must pass through.
    public static func isMLXError(_ error: any Error) -> Bool { error is MLXError || error is ForcedFailure }

    /// The check's fast arm honours the forced failure too, so a drill also proves the gate rejects it.
    public func checkArm<T>(_ fast: () throws -> T) throws -> T {
        if forcedFailure { throw ForcedFailure(site: site) }
        return try fast()
    }
}

/// true when every element is finite (one scalar comes back).
public func allFinite(_ arrays: MLXArray...) -> Bool {
    arrays.allSatisfy { all(isFinite($0)).item(Bool.self) }
}
